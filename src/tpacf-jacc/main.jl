# tpacf: two-point angular correlation function (DD, DR, RR histograms with jackknives).
# Ported from tpacf-cuda (no -omp). Usage as -cuda:
#   main.jl -d data -p n -r random_stem -n nrandom -q n -b bins_per_dec -l min -u max [-a] [-j njk] -o out
# ACF kernels: one work item per CUDA thread (x element, 128-row block), the 128 shared
# "row" vectors read from global memory (a read-only cache in CUDA); bin bounds passed as a
# tuple (CUDA: __constant__). histoKernel keeps CUDA's per-thread byte sub-histograms in
# JACC.shared; mergeKernel and the host fold as CUDA.
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUMBINS = 64
const LOG2_GRID_SIZE = 14
const GRID_SIZE = 1 << LOG2_GRID_SIZE
const NUMTHREADS = 128
const MAXNUMBLOCKS = 16384
const MAXBLOCKSEND = 32
const DATAPERBLOCK = NUMTHREADS * 63
const MEMPERBLOCK = NUMTHREADS * NUMBINS

const libm = "libm.so.6"
c_cos(x::Float64) = ccall((:cos, libm), Float64, (Float64,), x)
c_sin(x::Float64) = ccall((:sin, libm), Float64, (Float64,), x)
c_pow(x::Float64, y::Float64) = ccall((:pow, libm), Float64, (Float64, Float64), x, y)
c_log10(x::Float64) = ccall((:log10, libm), Float64, (Float64,), x)

const BB = NTuple{31,Float64}

# Waterfall search: bin 4*(k+1) for the first k from 30 down with temp < bb[k], else 0.
@inline function binof(temp::Float64, bb::BB)
    @nexprs 31 m -> (temp < bb[32 - m] && return UInt32(4 * (32 - m)))
    return UInt32(0)
end

@inline dot3(x1, y1, z1, x2, y2, z2) = fma(z1, z2, fma(y1, y2, x1 * x2))

# One work item per CUDA thread: tx in 0..GRID_SIZE-1, row block byb in 0..127.
@inline function ACFKernel(i, x1, y1, z1, x2, y2, z2, odata, bb::BB)
    tx = (Int32(i) - Int32(1)) & Int32(GRID_SIZE - 1)
    byb = (Int32(i) - Int32(1)) >> LOG2_GRID_SIZE
    by = byb << 7
    @inbounds vx = x2[tx + 1]
    @inbounds vy = y2[tx + 1]
    @inbounds vz = z2[tx + 1]
    base = (by << (LOG2_GRID_SIZE - 2)) + tx
    for ii in Int32(0):Int32(4):Int32(124)
        temp2 = UInt32(0)
        @nexprs 4 jj -> begin
            r = by + ii + Int32(jj - 1) + Int32(1)
            @inbounds temp = dot3(vx, vy, vz, x1[r], y1[r], z1[r])
            temp2 += binof(temp, bb) << (8 * (jj - 1))
        end
        @inbounds odata[base + (ii << (LOG2_GRID_SIZE - 2)) + 1] = temp2
    end
    return nothing
end

@inline function ACFKernelSymm(i, x1, y1, z1, odata, bb::BB)
    tx = (Int32(i) - Int32(1)) & Int32(GRID_SIZE - 1)
    byb = (Int32(i) - Int32(1)) >> LOG2_GRID_SIZE
    bxb = tx >> 7
    t = tx & Int32(127)
    by = byb << 7
    base = (by << (LOG2_GRID_SIZE - 2)) + tx
    if bxb < byb  # all elements above the main diagonal
        for ii in Int32(0):Int32(4):Int32(124)
            @inbounds odata[base + (ii << (LOG2_GRID_SIZE - 2)) + 1] = UInt32(2088533116)
        end
    else
        @inbounds vx = x1[tx + 1]
        @inbounds vy = y1[tx + 1]
        @inbounds vz = z1[tx + 1]
        diag = bxb == byb
        for ii in Int32(0):Int32(4):Int32(124)
            temp2 = UInt32(0)
            @nexprs 4 jj -> begin
                k = ii + Int32(jj - 1)
                if diag && t <= k
                    temp2 += UInt32(124) << (8 * (jj - 1))
                else
                    r = by + k + Int32(1)
                    @inbounds temp = dot3(vx, vy, vz, x1[r], y1[r], z1[r])
                    temp2 += binof(temp, bb) << (8 * (jj - 1))
                end
            end
            @inbounds odata[base + (ii << (LOG2_GRID_SIZE - 2)) + 1] = temp2
        end
    end
    return nothing
end

# Per-block sub-histograms (per-thread byte counters in shared memory, CUDA's bank layout).
@inline function histoKernel(i, g_odata, g_idata, off::Int32, size::Int32, tmpl)
    s = shared_inline(tmpl)  # zeroed, synchronised
    t = (Int32(i) - Int32(1)) % Int32(NUMTHREADS)
    blk = (Int32(i) - Int32(1)) ÷ Int32(NUMTHREADS)
    threadPos = (t & ~Int32(63)) | ((t & Int32(15)) << 2) | ((t & Int32(48)) >> 4)
    gStart = blk * Int32(DATAPERBLOCK)
    blockData = min(size - gStart, Int32(DATAPERBLOCK))
    pos = t
    while pos < blockData
        @inbounds d = g_idata[off + gStart + pos + 1]
        @inbounds s[threadPos + Int32((d >> 2) & 63) * Int32(NUMTHREADS) + 1] += 0x01
        @inbounds s[threadPos + Int32((d >> 10) & 63) * Int32(NUMTHREADS) + 1] += 0x01
        @inbounds s[threadPos + Int32((d >> 18) & 63) * Int32(NUMTHREADS) + 1] += 0x01
        @inbounds s[threadPos + Int32((d >> 26) & 63) * Int32(NUMTHREADS) + 1] += 0x01
        pos += Int32(NUMTHREADS)
    end
    JACC.sync_workgroup()
    if t < NUMBINS
        sum = UInt32(0)
        hStart = t * Int32(NUMTHREADS)
        accum = (t & Int32(15)) * Int32(4)
        for _ in 1:NUMTHREADS
            @inbounds sum += s[hStart + accum + 1]
            accum += Int32(1)
            accum == NUMTHREADS && (accum = Int32(0))
        end
        @inbounds g_odata[blk * Int32(NUMBINS) + t + 1] = sum
    end
    return nothing
end

@inline function mergeKernel(i, d_iodata, numBlocks::Int32)
    size = numBlocks * Int32(NUMBINS)
    gPos = Int32(i) - Int32(1)
    numThreads = Int32(MAXBLOCKSEND * NUMBINS)
    sum = UInt32(0)
    pos = gPos
    while pos < size
        @inbounds sum += d_iodata[pos + 1]
        pos += numThreads
    end
    @inbounds d_iodata[gPos + 1] = sum
    return nothing
end

iDivUp(a, b) = (a % b != 0) ? (a ÷ b + 1) : (a ÷ b)

struct Dev{A,B}
    x1::A
    y1::A
    z1::A
    x2::A
    y2::A
    z2::A
    odata1::B
    histo::B
    h_odata::Vector{UInt32}
    bb::BB
    tmpl::SharedZeros{UInt8,MEMPERBLOCK}
end

# Histogram of num bin assignments packed 4 per word, starting at word offset off.
function GPUHistogram(h_result, hoff, d::Dev, off::Int, num::Int)
    numBlocks = iDivUp(num >> 2, DATAPERBLOCK)
    if numBlocks > MAXNUMBLOCKS
        print("Data set too large for GPU Histogram.")
        return
    end
    JACC.parallel_for(range = numBlocks * NUMTHREADS, f = histoKernel, sync = false,
                      threads = NUMTHREADS, shmem_size = MEMPERBLOCK,
                      args = (d.histo, d.odata1, Int32(off), Int32(num >> 2), d.tmpl))
    endNumBlocks = min(MAXBLOCKSEND, numBlocks)
    if MAXBLOCKSEND < numBlocks
        JACC.parallel_for(range = MAXBLOCKSEND * NUMBINS, f = mergeKernel, sync = false,
                          threads = NUMBINS, shmem_size = 0, args = (d.histo, Int32(numBlocks)))
    end
    h = d.h_odata
    copyto!(h, 1, d.histo, 1, endNumBlocks * NUMBINS)
    for i in 1:endNumBlocks-1, j in 1:NUMBINS
        h[j] += h[i * NUMBINS + j]
    end
    for i in 1:NUMBINS
        h_result[hoff + i] = h[i]
    end
end

function load_tile!(dx, dy, dz, h, i)
    o = i * GRID_SIZE + 1
    copyto!(dx, 1, h[1], o, GRID_SIZE)
    copyto!(dy, 1, h[2], o, GRID_SIZE)
    copyto!(dz, 1, h[3], o, GRID_SIZE)
end

function histo_tile!(histo, sub, d::Dev, jkSizes, i, njk, nBins)
    index = 0
    fill!(sub, 0)
    for k in 0:njk-1
        s = jkSizes[i * njk + k + 1]
        if s != 0
            GPUHistogram(sub, nBins * k, d, index, s * GRID_SIZE)
            index += s * (GRID_SIZE >> 2)
        end
    end
    for k in 1:njk*nBins
        histo[k] += sub[k]
    end
end

const ACF_RANGE = GRID_SIZE * 128

function tileComputeSymm(h, size, njk, jkSizes, nBins, histo, d::Dev)
    sub = zeros(UInt32, njk * nBins)
    nkernels = iDivUp(size, GRID_SIZE)
    for i in 0:nkernels-1
        load_tile!(d.x1, d.y1, d.z1, h, i)
        JACC.parallel_for(range = ACF_RANGE, f = ACFKernelSymm, sync = false, threads = 128,
                          shmem_size = 0, args = (d.x1, d.y1, d.z1, d.odata1, d.bb))
        histo_tile!(histo, sub, d, jkSizes, i, njk, nBins)
        for j in i+1:nkernels-1
            load_tile!(d.x2, d.y2, d.z2, h, j)
            JACC.parallel_for(range = ACF_RANGE, f = ACFKernel, sync = false, threads = 128,
                              shmem_size = 0,
                              args = (d.x1, d.y1, d.z1, d.x2, d.y2, d.z2, d.odata1, d.bb))
            histo_tile!(histo, sub, d, jkSizes, i, njk, nBins)
        end
    end
end

function tileCompute(h1, h2, dataSize, randomSize, njk, jkSizes, nBins, histo, hoff, d::Dev)
    sub = zeros(UInt32, njk * nBins)
    hv = view(histo, hoff+1:hoff+njk*nBins)
    for i in 0:iDivUp(dataSize, GRID_SIZE)-1
        load_tile!(d.x1, d.y1, d.z1, h1, i)
        for j in 0:iDivUp(randomSize, GRID_SIZE)-1
            load_tile!(d.x2, d.y2, d.z2, h2, j)
            JACC.parallel_for(range = ACF_RANGE, f = ACFKernel, sync = false, threads = 128,
                              shmem_size = 0,
                              args = (d.x1, d.y1, d.z1, d.x2, d.y2, d.z2, d.odata1, d.bb))
            histo_tile!(hv, sub, d, jkSizes, i, njk, nBins)
        end
    end
end

const d2r = pi / 180.0  # M_PI/180.0, used as d2r * v

function readdatafile(fname, data, npoints)
    lcount = 0
    f = try
        open(fname, "r")
    catch
        @printf(stderr, "Unable to open data file %s for reading\n", fname)
        return lcount
    end
    while lcount < npoints
        eof(f) && break
        buf = readline(f)
        startswith(buf, "#") && continue
        fs = split(buf)
        ra = parse(Float32, fs[1])
        dec = parse(Float32, fs[2])
        if length(fs) >= 5
            x = parse(Float64, fs[3]); y = parse(Float64, fs[4]); z = parse(Float64, fs[5])
        else
            rarad = d2r * Float64(ra)
            decrad = d2r * Float64(dec)
            cd = c_cos(decrad)
            x = c_cos(rarad) * cd
            y = c_sin(rarad) * cd
            z = c_sin(decrad)
        end
        lcount += 1
        data[1][lcount] = x
        data[2][lcount] = y
        data[3][lcount] = z
    end
    close(f)
    return lcount
end

function init_bins(bins_per_dec, min_angle::Float32, max_angle::Float32, angle_units)
    nbins = floor(Int, bins_per_dec * (c_log10(Float64(max_angle)) - c_log10(Float64(min_angle))))
    binb = zeros(Float64, 31)
    println("\nBin boundaries:")
    println("#  degrees          arcminutes        dot_product")
    binoffset = 30 - nbins
    for k in 0:nbins
        bb = c_pow(10.0, c_log10(Float64(min_angle)) + k * 1.0 / bins_per_dec)
        # cos(bb / ((angle_units) ? 60.0 : 1.0) * M_PI/180.0), the macro expanded
        binb[k + binoffset + 1] = c_cos(bb / (angle_units != 0 ? 60.0 : 1.0) * pi / 180.0)
        @printf("%i %.15f %.15f ", k, angle_units != 0 ? bb / 60.0 : bb, angle_units != 0 ? bb : bb * 60)
        @printf("%.15f\n", binb[k + binoffset + 1])
    end
    for k in 0:binoffset-1
        binb[k + 1] = -5.0
    end
    binb[31] = -5.0
    return binb, nbins
end

function write_results(DD, RRS, DRS, njk, nbins, bins_per_dec, min_angle::Float32, random_count, fname)
    out = open(fname, "w")
    print(out, "boundary DD DRS RRS w ")
    for l in 1:njk
        @printf(out, "DD[%i] DRS[%i] RRS w[%i]  ", l, l, l)
    end
    print(out, "\n")
    lmin = c_log10(Float64(min_angle))
    bb = c_pow(10.0, lmin + 0 * 1.0 / bins_per_dec)
    @printf(out, "<%f %lld %lld %lld -\n", bb, DD[1][1], DRS[1][1], RRS[1][1])
    binoffset = 30 - nbins
    for k in 1:nbins
        bb = c_pow(10.0, lmin + k * 1.0 / bins_per_dec)
        @printf(out, "%f ", bb)
        for l in 0:njk
            c = k + binoffset + 1
            if RRS[1][c] != 0
                norm_dd = Float64(DD[l + 1][c])
                norm_rrs = Float64(RRS[1][c])
                norm_drs = Float64(DRS[l + 1][c])
                w = (random_count * norm_dd - norm_drs) / norm_rrs + 1.0
                @printf(out, "%lld %lld %lld %f ", DD[l + 1][c], DRS[l + 1][c], RRS[1][c], w)
            else
                @printf(out, "%lld %lld %lld - ", DD[l + 1][c], DRS[l + 1][c], RRS[1][c])
            end
        end
        print(out, "\n")
    end
    bb = c_pow(10.0, lmin + nbins * 1.0 / bins_per_dec)
    @printf(out, ">%f %lld %lld %lld\n", bb, DD[1][nbins + 2], DRS[1][nbins + 2], RRS[1][nbins + 2])
    close(out)
end

function calculatejkSizes(njk, ndPoints)
    pointsperjk = ndPoints ÷ njk
    pointsperjk -= pointsperjk % 4
    s = fill(pointsperjk, njk)
    s[njk] = ndPoints - (njk - 1) * pointsperjk
    return s
end

function compileHistograms(DDs, DRs, RRs, njk, random_count)
    DD = [zeros(Int64, NUMBINS) for _ in 0:njk]
    DR = [zeros(Int64, NUMBINS) for _ in 0:njk]
    RR = [zeros(Int64, NUMBINS)]
    for i in 1:NUMBINS
        for k in 0:njk-1
            DD[1][i] += DDs[NUMBINS * k + i]
        end
        for j in 0:random_count-1
            for k in 0:njk-1
                DR[1][i] += DRs[(j * njk + k) * NUMBINS + i]
            end
            RR[1][i] += RRs[j * NUMBINS + i]
        end
    end
    for k in 1:njk, i in 1:NUMBINS
        DD[k + 1][i] = DD[1][i] - DDs[(k - 1) * NUMBINS + i]
        DR[k + 1][i] = DR[1][i]
        for j in 0:random_count-1
            DR[k + 1][i] -= DRs[(j * njk + k - 1) * NUMBINS + i]
        end
    end
    return DD, DR, RR
end

padded(n) = n + ((GRID_SIZE - (n % GRID_SIZE)) % GRID_SIZE)

function doComputeGPU(dataName, randomNames, nr, dataSize, randomSize, njk, jkSizes, nBins,
                      zeroBin, bb::BB)
    DDs = zeros(Int64, nBins * njk)
    DRs = zeros(Int64, nBins * njk * nr)
    # CUDA adds njk sub-histograms at &RRs[nBins*i] (all but the first zero), past the end for
    # the last file: padded here so the zero adds stay in bounds.
    RRs = zeros(Int64, nBins * (nr + njk))
    ndkernels = iDivUp(dataSize, GRID_SIZE)
    nrkernels = iDivUp(randomSize, GRID_SIZE)
    dk = zeros(Int, njk * ndkernels)
    rk = zeros(Int, njk * nrkernels)
    currentjk = 0
    numwritten = 0
    for i in 0:ndkernels-1
        remainder = GRID_SIZE
        while remainder > 0 && currentjk < njk
            if remainder < jkSizes[currentjk + 1] - numwritten
                dk[i * njk + currentjk + 1] += remainder
                numwritten += remainder
                remainder = 0
            else
                remainder -= jkSizes[currentjk + 1] - numwritten
                dk[i * njk + currentjk + 1] += jkSizes[currentjk + 1] - numwritten
                currentjk += 1
                numwritten = 0
            end
        end
    end
    for i in 0:nrkernels-2
        rk[i * njk + 1] += GRID_SIZE
    end
    rk[(nrkernels - 1) * njk + 1] += randomSize % GRID_SIZE == 0 ? GRID_SIZE : randomSize % GRID_SIZE

    dataSizePadded = padded(dataSize)
    randomSizePadded = padded(randomSize)
    h1 = (zeros(Float64, dataSizePadded), zeros(Float64, dataSizePadded), zeros(Float64, dataSizePadded))
    h2 = (zeros(Float64, randomSizePadded), zeros(Float64, randomSizePadded), zeros(Float64, randomSizePadded))

    d = Dev(JACC.array(Float64, GRID_SIZE), JACC.array(Float64, GRID_SIZE), JACC.array(Float64, GRID_SIZE),
            JACC.array(Float64, GRID_SIZE), JACC.array(Float64, GRID_SIZE), JACC.array(Float64, GRID_SIZE),
            JACC.array(UInt32, GRID_SIZE * GRID_SIZE ÷ 4), JACC.array(UInt32, MAXNUMBLOCKS * NUMBINS),
            zeros(UInt32, MAXBLOCKSEND * NUMBINS), bb, SharedZeros{UInt8,MEMPERBLOCK}())

    # Untimed JIT warm-up of every kernel on one zero tile (histogram with the merge path).
    let wz = (zeros(Float64, GRID_SIZE), zeros(Float64, GRID_SIZE), zeros(Float64, GRID_SIZE)),
        wh = zeros(Int64, nBins)
        tileComputeSymm(wz, GRID_SIZE, 1, [GRID_SIZE], nBins, wh, d)
        tileCompute(wz, wz, GRID_SIZE, GRID_SIZE, 1, [GRID_SIZE], nBins, wh, 0, d)
        JACC.synchronize()
    end

    t_fileIO = 0
    t_computeDRS = 0
    t_computeRRS = 0
    t0 = time_ns()
    readdatafile(dataName, h1, dataSize)
    t1 = time_ns()
    tileComputeSymm(h1, dataSize, njk, dk, nBins, DDs, d)
    t2 = time_ns()
    t_fileIO += Int(t1 - t0)
    t_computeDD = Int(t2 - t1)

    for i in 0:nr-1
        fname = @sprintf("%s.%i", randomNames, i + 1)
        t0 = time_ns()
        readdatafile(fname, h2, randomSize)
        t1 = time_ns()
        tileCompute(h1, h2, dataSize, randomSize, njk, dk, nBins, DRs, njk * nBins * i, d)
        t2 = time_ns()
        tileComputeSymm(h2, randomSize, njk, rk, nBins, view(RRs, nBins*i+1:nBins*(i+njk)), d)
        t3 = time_ns()
        t_fileIO += Int(t1 - t0)
        t_computeDRS += Int(t2 - t1)
        t_computeRRS += Int(t3 - t2)
    end

    padfactor = randomSizePadded - randomSize
    for i in 0:nr-1
        RRs[nBins * i + zeroBin + 1] -= padfactor * randomSize
        for j in 0:njk-1
            DRs[nBins * njk * i + nBins * j + zeroBin + 1] -= padfactor * jkSizes[j + 1]
        end
    end
    for i in 0:njk-1
        DDs[nBins * i + zeroBin + 1] -= padfactor * jkSizes[i + 1]
    end

    println("================================================")
    @printf("Time to compute DD: %.4f sec\n", t_computeDD * 1e-9)
    @printf("Time to compute RRS: %.4f sec\n", t_computeRRS * 1e-9)
    @printf("Time to compute DRS: %.4f sec\n", t_computeDRS * 1e-9)
    @printf("Time to load data files: %.4f sec\n", t_fileIO * 1e-9)
    @printf("Time to compute DD, RRS, & DRS: %.4f sec\n", (t_computeDD + t_computeRRS + t_computeDRS) * 1e-9)
    @printf("TOTAL time (DD+RRS+DRS+IO): %.4f sec\n", (t_computeDD + t_computeRRS + t_computeDRS + t_fileIO) * 1e-9)
    println("================================================")
    return DDs, DRs, RRs
end

function usage()
    println("Options: <-d data_file_name> <-p data points count> ")
    println("         <-r rnd_file_name> <-n rnd_count> <-q random points count> ")
    println("         <-o file_name>")
    println("         <-b bins_per_decade> <-l min_angle (degrees)> <-u max angle> [-a] [-j #]")
    exit(0)
end

c_atoi(s) = (m = match(r"^\s*[+-]?\d+", s); m === nothing ? 0 : parse(Int, m.match))
c_atof(s) = (m = match(r"^\s*[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?", s); m === nothing ? 0.0f0 : Float32(parse(Float64, m.match)))

function main(args)
    T0 = time_ns()
    data_name = nothing; random_name = nothing; output_name = nothing
    random_count = 0; ndpoints = 0; nrpoints = 0; bins_per_dec = -1
    min_angle = -1.0f0; max_angle = -1.0f0; angle_units = 0; njk = 0
    # getopt "d:n:r:p:q:o:j:b:l:u:a"; stray non-option arguments are ignored
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "-a"
            angle_units = 1
        elseif length(a) >= 2 && a[1] == '-' && a[2] in "dnrpqojblu"
            v = length(a) > 2 ? a[3:end] : (k += 1; k <= length(args) ? args[k] : usage())
            c = a[2]
            c == 'd' ? (data_name = v) : c == 'r' ? (random_name = v) : c == 'o' ? (output_name = v) :
            c == 'n' ? (random_count = c_atoi(v)) : c == 'j' ? (njk = c_atoi(v)) :
            c == 'p' ? (ndpoints = c_atoi(v)) : c == 'q' ? (nrpoints = c_atoi(v)) :
            c == 'b' ? (bins_per_dec = c_atoi(v)) : c == 'l' ? (min_angle = c_atof(v)) :
            (max_angle = c_atof(v))
        elseif startswith(a, "-")
            usage()
        end
        k += 1
    end
    if data_name === nothing || random_name === nothing || random_count < 0 || output_name === nothing ||
       ndpoints == 0 || nrpoints == 0 || bins_per_dec < 0 || min_angle < 0 || max_angle < 0 ||
       max_angle <= min_angle || njk < 0 || njk == 1
        usage()
    end

    @printf("\ndata file: %s \n", data_name)
    @printf("number of data points: %d\n", ndpoints)
    @printf("random data files: %s.1-%i\n", random_name, random_count)
    @printf("number of random points: %d \n", nrpoints)
    @printf("output file: %s \n", output_name)
    @printf("njk: %i \n", njk)
    @printf("Min angular distance: %f %s\n", min_angle, angle_units != 0 ? "arcmin" : "degrees")
    @printf("Max angular distance: %f %s\n", max_angle, angle_units != 0 ? "arcmin" : "degrees")
    @printf("Bins per dec: %i\n", bins_per_dec)
    nbins = floor(Int, bins_per_dec * (c_log10(Float64(max_angle)) - c_log10(Float64(min_angle))))
    @printf("Total bins  : %i\n\n", nbins)

    ndpoints -= ndpoints % 4
    nrpoints -= nrpoints % 4
    njk < 1 && (njk = 1)
    jksizes = calculatejkSizes(njk, ndpoints)
    binbs, tempnbins = init_bins(bins_per_dec, min_angle, max_angle, angle_units)
    bb = ntuple(i -> binbs[i], Val(31))

    zeroBin = 0
    for i in 0:30  # CUDA loops to 62 but always stops by bound 30 (-5.0)
        if 0.0f0 > binbs[i + 1]
            zeroBin = i
            break
        end
    end

    DDs, DRs, RRs = doComputeGPU(data_name, random_name, random_count, ndpoints, nrpoints, njk,
                                 jksizes, NUMBINS, zeroBin, bb)
    DD, DR, RR = compileHistograms(DDs, DRs, RRs, njk, random_count)

    @printf("DONE! after %f\n", (time_ns() - T0) * 1e-9)
    njk == 1 && (njk = 0)
    write_results(DD, RR, DR, njk, tempnbins, bins_per_dec, min_angle, random_count, output_name)
    return 0
end

main(ARGS)
