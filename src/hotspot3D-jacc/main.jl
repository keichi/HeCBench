# hotspot3D: 3D thermal simulation of a chip (7-point stencil, ping-pong buffers).
# Ported from hotspot3D-omp (checked against hotspot3D-cuda).
# Usage: julia --project=../jacc-common main.jl <rows/cols> <layers> <iterations> <powerFile> <tempFile> <outputFile>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_PD = 3.0e6
const PRECISION = 0.001  # required precision in degrees
const SPEC_HEAT_SI = 1.75e6
const K_SI = 100
const FACTOR_CHIP = 0.5  # capacitance fitting factor
const WG_SIZE_X = 64
const WG_SIZE_Y = 4

const t_chip = 0.0005f0
const chip_height = 0.016f0
const chip_width = 0.016f0
const amb_temp = 80.0f0

function usage()
    println(stderr, "Usage: main.jl <rows/cols> <layers> <iterations> <powerFile> <tempFile> <outputFile>")
    println(stderr, "\t<rows/cols>  - number of rows/cols in the grid (positive integer)")
    println(stderr, "\t<layers>  - number of layers in the grid (positive integer)")
    println(stderr, "\t<iteration> - number of iterations")
    println(stderr, "\t<powerFile>  - name of the file containing the initial power values of each cell")
    println(stderr, "\t<tempFile>  - name of the file containing the initial temperature values of each cell")
    println(stderr, "\t<outputFile - output file")
    exit(1)
end

fatal(s) = println(stderr, "Error: ", s)

function readinput!(vect, grid_rows, grid_cols, layers, file)
    if !isfile(file)
        fatal("The file was not opened")
    end
    lines = eachline(file)
    it = iterate(lines)
    for i in 0:(grid_rows - 1), j in 0:(grid_cols - 1), k in 0:(layers - 1)
        if it === nothing
            fatal("not enough lines in file")
            return
        end
        val = tryparse(Float32, split(it[1])[1])
        val === nothing && fatal("invalid file format")
        vect[i * grid_cols + j + k * grid_rows * grid_cols + 1] = val
        it = iterate(lines, it[2])
    end
end

function writeoutput(vect, grid_rows, grid_cols, layers, file)
    open(file, "w") do fp
        index = 0
        for i in 0:(grid_rows - 1), j in 0:(grid_cols - 1), k in 0:(layers - 1)
            @printf(fp, "%d\t%g\n", index, vect[i * grid_cols + j + k * grid_rows * grid_cols + 1])
            index += 1
        end
    end
end

@inline stencil(cc, cw, ce, cs, cn, cb, ct, stepDivCap, t2, tW, tE, tS, tN, t1, t3, p) =
    # nvcc contracts this sum into a chain of FMAs
    muladd(ct, amb_temp, muladd(stepDivCap, p, muladd(ct, t3, muladd(cb, t1, muladd(cn, tN,
        muladd(cs, tS, muladd(ce, tE, muladd(cw, tW, cc * t2))))))))

# One (x, y) column of the grid, looping over the layers. Each run of 256 consecutive
# work items covers one 64 x 4 tile, as the original's thread blocks do.
@inline function hotspot3d(idx, tIn, pIn, tOut, numCols::Int32, numRows::Int32, layers::Int32,
                           ce, cw, cn, cs, ct, cb, cc, stepDivCap)
    b, w = divrem((idx - 1) % Int32, Int32(WG_SIZE_X * WG_SIZE_Y))
    by, bx = divrem(b, numCols ÷ Int32(WG_SIZE_X))
    ty, tx = divrem(w, Int32(WG_SIZE_X))
    i = bx * Int32(WG_SIZE_X) + tx
    j = by * Int32(WG_SIZE_Y) + ty
    o = Int32(1)
    c = i + j * numCols + o
    xy = numCols * numRows

    W = i == 0 ? c : c - o
    E = i == numCols - o ? c : c + o
    N = j == 0 ? c : c - numCols
    S = j == numRows - o ? c : c + numCols

    @inbounds temp1 = temp2 = tIn[c]
    @inbounds temp3 = tIn[c + xy]
    @inbounds tOut[c] = stencil(cc, cw, ce, cs, cn, cb, ct, stepDivCap,
                                temp2, tIn[W], tIn[E], tIn[S], tIn[N], temp1, temp3, pIn[c])
    c += xy; W += xy; E += xy; N += xy; S += xy

    for k in o:(layers - Int32(2))
        temp1 = temp2
        temp2 = temp3
        @inbounds temp3 = tIn[c + xy]
        @inbounds tOut[c] = stencil(cc, cw, ce, cs, cn, cb, ct, stepDivCap,
                                    temp2, tIn[W], tIn[E], tIn[S], tIn[N], temp1, temp3, pIn[c])
        c += xy; W += xy; E += xy; N += xy; S += xy
    end
    temp1 = temp2
    temp2 = temp3
    @inbounds tOut[c] = stencil(cc, cw, ce, cs, cn, cb, ct, stepDivCap,
                                temp2, tIn[W], tIn[E], tIn[S], tIn[N], temp1, temp3, pIn[c])
    return nothing
end

function computeTempCPU(pIn, tIn, tOut, nx, ny, nz, Cap, Rx, Ry, Rz, dt, amb_temp, numiter)
    stepDivCap = dt / Cap
    ce = cw = stepDivCap / Rx
    cn = cs = stepDivCap / Ry
    ct = cb = stepDivCap / Rz
    cc = Float32(1.0 - (2.0 * ce + 2.0 * cn + 3.0 * ct))
    i = 0
    while true
        for z in 0:(nz - 1), y in 0:(ny - 1), x in 0:(nx - 1)
            c = x + y * nx + z * nx * ny
            w = x == 0 ? c : c - 1
            e = x == nx - 1 ? c : c + 1
            n = y == 0 ? c : c - nx
            s = y == ny - 1 ? c : c + nx
            b = z == 0 ? c : c - nx * ny
            t = z == nz - 1 ? c : c + nx * ny
            @inbounds tOut[c + 1] = tIn[c + 1] * cc + tIn[n + 1] * cn + tIn[s + 1] * cs + tIn[e + 1] * ce +
                                    tIn[w + 1] * cw + tIn[t + 1] * ct + tIn[b + 1] * cb +
                                    (dt / Cap) * pIn[c + 1] + ct * amb_temp
        end
        tIn, tOut = tOut, tIn
        i += 1
        i < numiter || break
    end
end

function accuracy(arr1, arr2, len)
    err = 0.0f0
    for i in 1:len
        err += (arr1[i] - arr2[i]) * (arr1[i] - arr2[i])
    end
    return Float32(sqrt(err / len))
end

function main(args)
    length(args) != 6 && usage()

    iterations = parse(Int, args[3])
    pfile, tfile, ofile = args[4], args[5], args[6]
    numCols = parse(Int, args[1])
    numRows = parse(Int, args[1])
    layers = parse(Int, args[2])

    # calculating parameters (float variables, double constants as in the original)
    dx = chip_height / numRows
    dy = chip_width / numCols
    dz = t_chip / layers

    Cap = Float32(FACTOR_CHIP * SPEC_HEAT_SI * t_chip * dx * dy)
    Rx = Float32(dy / (2.0 * K_SI * t_chip * dx))
    Ry = Float32(dx / (2.0 * K_SI * t_chip * dy))
    Rz = Float32(dz / (K_SI * dx * dy))

    max_slope = Float32(MAX_PD / (FACTOR_CHIP * t_chip * SPEC_HEAT_SI))
    dt = Float32(PRECISION / max_slope)

    stepDivCap = dt / Cap
    ce = cw = stepDivCap / Rx
    cn = cs = stepDivCap / Ry
    ct = cb = stepDivCap / Rz
    cc = Float32(1.0 - (2.0 * ce + 2.0 * cn + 3.0 * ct))

    size = numCols * numRows * layers
    tIn = zeros(Float32, size)
    pIn = zeros(Float32, size)
    tOut = zeros(Float32, size)

    readinput!(tIn, numRows, numCols, layers, tfile)
    readinput!(pIn, numRows, numCols, layers, pfile)

    tCopy = copy(tIn)

    # JIT warm-up on a small scratch grid (one 64 x 4 tile, two layers)
    let a = JACC.zeros(Float32, 2 * WG_SIZE_X * WG_SIZE_Y), b = JACC.zeros(Float32, 2 * WG_SIZE_X * WG_SIZE_Y)
        JACC.parallel_for(range = WG_SIZE_X * WG_SIZE_Y, f = hotspot3d, threads = WG_SIZE_X * WG_SIZE_Y,
                          shmem_size = 0, sync = true,
                          args = (a, a, b, Int32(WG_SIZE_X), Int32(WG_SIZE_Y), Int32(2),
                                  ce, cw, cn, cs, ct, cb, cc, stepDivCap))
    end

    start = time_ns()

    d_tIn = JACC.array(tIn)
    d_pIn = JACC.array(pIn)
    d_tOut = JACC.zeros(Float32, size)

    # The original launches (numCols/64) x (numRows/4) blocks of 64 x 4 threads.
    ncol = (numCols ÷ WG_SIZE_X) * WG_SIZE_X
    nrow = (numRows ÷ WG_SIZE_Y) * WG_SIZE_Y
    launch(a, b) = JACC.parallel_for(range = ncol * nrow, f = hotspot3d, threads = WG_SIZE_X * WG_SIZE_Y,
                                     shmem_size = 0, sync = false,
                                     args = (a, d_pIn, b, Int32(numCols), Int32(numRows), Int32(layers),
                                             ce, cw, cn, cs, ct, cb, cc, stepDivCap))

    kt = elapsed_ns() do
        for _ in 1:iterations
            launch(d_tIn, d_tOut)
            d_tIn, d_tOut = d_tOut, d_tIn
        end
    end
    @printf("Average kernel execution time %f (us)\n", (kt * 1.0f-3) / iterations)

    # as in the original (and computeTempCPU): d_tIn for an odd number of iterations,
    # otherwise d_tOut, which holds the result of the previous iteration
    d_sel = isodd(iterations) ? d_tIn : d_tOut
    copyto!(tOut, Array(d_sel))
    t = time_ns() - start

    answer = zeros(Float32, size)
    computeTempCPU(pIn, tCopy, answer, numCols, numRows, layers, Cap, Rx, Ry, Rz, dt, amb_temp, iterations)

    acc = accuracy(tOut, answer, numRows * numCols * layers)
    @printf("Device offloading time: %.3f (s)\n", t * 1e-9)
    @printf("Root-mean-square error: %e\n", acc)

    writeoutput(tOut, numRows, numCols, layers, ofile)
end

main(ARGS)
