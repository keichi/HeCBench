# srad: speckle reducing anisotropic diffusion (Rodinia).
# Ported from srad-omp/-cuda. Usage: julia --project=../jacc-common main.jl <repeat> <lambda> <rows> <cols>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUMBER_THREADS = Int32(256)

# Template JACC.shared copies into shared memory: entries are written before
# they are read, so a constant zero needs no global load.
struct ZeroTemplate <: AbstractVector{Float32} end
Base.size(::ZeroTemplate) = (2 * Int(NUMBER_THREADS),)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = 0.0f0

@inline function extract_kernel(i, Ne::Int32, I)
    ei = (i - 1) % Int32
    if ei < Ne
        @inbounds I[ei + 1] = exp(I[ei + 1] / 255.0f0)
    end
    return nothing
end

@inline function prepare_kernel(i, Ne::Int32, I, sums, sums2)
    ei = (i - 1) % Int32
    if ei < Ne
        @inbounds begin
            sums[ei + 1] = I[ei + 1]
            sums2[ei + 1] = I[ei + 1] * I[ei + 1]
        end
    end
    return nothing
end

# CUDA's reduce kernel with JACC.shared (psum at 1:256, psum2 at 257:512),
# the same tree and remainder order. The last block's remainder reads
# sums[i] unstrided (not sums[i*mul]) as the original does.
@inline function reduce_kernel(i, no::Int32, mul::Int32, nblocks::Int32, sums, sums2, tmpl)
    sh = shared_inline(tmpl)
    T = NUMBER_THREADS
    g = (i - 1) % Int32
    bx = g ÷ T
    tx = g - bx * T
    ei = g
    nf = T - (nblocks * T - no)
    df = Int32(0)
    @inbounds begin
        if ei < no
            sh[tx + 1] = sums[ei * mul + 1]
            sh[T + tx + 1] = sums2[ei * mul + 1]
        end
        JACC.sync_workgroup()
        if nf == T || bx != nblocks - Int32(1)
            k = Int32(2)
            while k <= T
                if (tx + Int32(1)) % k == 0
                    sh[tx + 1] = sh[tx + 1] + sh[tx - k ÷ Int32(2) + 1]
                    sh[T + tx + 1] = sh[T + tx + 1] + sh[T + tx - k ÷ Int32(2) + 1]
                end
                JACC.sync_workgroup()
                k *= Int32(2)
            end
            if tx == T - Int32(1)
                sums[bx * mul * T + 1] = sh[tx + 1]
                sums2[bx * mul * T + 1] = sh[T + tx + 1]
            end
        else
            k = Int32(2)
            while k <= T
                if nf >= k
                    df = k
                end
                k *= Int32(2)
            end
            k = Int32(2)
            while k <= df
                if (tx + Int32(1)) % k == 0 && tx < df
                    sh[tx + 1] = sh[tx + 1] + sh[tx - k ÷ Int32(2) + 1]
                    sh[T + tx + 1] = sh[T + tx + 1] + sh[T + tx - k ÷ Int32(2) + 1]
                end
                JACC.sync_workgroup()
                k *= Int32(2)
            end
            if tx == df - Int32(1)
                for j in (bx * T + df):(bx * T + nf - Int32(1))
                    sh[tx + 1] = sh[tx + 1] + sums[j + 1]
                    sh[T + tx + 1] = sh[T + tx + 1] + sums2[j + 1]
                end
                sums[bx * mul * T + 1] = sh[tx + 1]
                sums2[bx * mul * T + 1] = sh[T + tx + 1]
            end
        end
    end
    return nothing
end

@inline function rowcol(ei::Int32, Nr::Int32)
    row = (ei + Int32(1)) % Nr - Int32(1)
    col = (ei + Int32(1)) ÷ Nr + Int32(1) - Int32(1)
    if (ei + Int32(1)) % Nr == 0
        row = Nr - Int32(1)
        col = col - Int32(1)
    end
    return row, col
end

@inline function srad_kernel(i, Nr::Int32, Ne::Int32, iN, iS, jE, jW, dN, dS, dW, dE,
                             q0sqr::Float32, c, I)
    ei = (i - 1) % Int32
    row, col = rowcol(ei, Nr)
    if ei < Ne
        @inbounds begin
            Jc = I[ei + 1]
            dN_loc = I[iN[row + 1] + Nr * col + 1] - Jc
            dS_loc = I[iS[row + 1] + Nr * col + 1] - Jc
            dW_loc = I[row + Nr * jW[col + 1] + 1] - Jc
            dE_loc = I[row + Nr * jE[col + 1] + 1] - Jc
            G2 = (dN_loc * dN_loc + dS_loc * dS_loc + dW_loc * dW_loc + dE_loc * dE_loc) / (Jc * Jc)
            L = (dN_loc + dS_loc + dW_loc + dE_loc) / Jc
            num = (0.5f0 * G2) - ((1.0f0 / 16.0f0) * (L * L))
            den = 1.0f0 + (0.25f0 * L)
            qsqr = num / (den * den)
            den = (qsqr - q0sqr) / (q0sqr * (1.0f0 + q0sqr))
            c_loc = 1.0f0 / (1.0f0 + den)
            if c_loc < 0
                c_loc = 0.0f0
            elseif c_loc > 1
                c_loc = 1.0f0
            end
            dN[ei + 1] = dN_loc
            dS[ei + 1] = dS_loc
            dW[ei + 1] = dW_loc
            dE[ei + 1] = dE_loc
            c[ei + 1] = c_loc
        end
    end
    return nothing
end

@inline function srad2_kernel(i, lambda::Float32, Nr::Int32, Ne::Int32, iS, jE, dN, dS, dW, dE, c, I)
    ei = (i - 1) % Int32
    row, col = rowcol(ei, Nr)
    if ei < Ne
        @inbounds begin
            cN = c[ei + 1]
            cS = c[iS[row + 1] + Nr * col + 1]
            cW = c[ei + 1]
            cE = c[row + Nr * jE[col + 1] + 1]
            D = cN * dN[ei + 1] + cS * dS[ei + 1] + cW * dW[ei + 1] + cE * dE[ei + 1]
            I[ei + 1] = I[ei + 1] + 0.25f0 * lambda * D
        end
    end
    return nothing
end

@inline function compress_kernel(i, Ne::Int32, I)
    ei = (i - 1) % Int32
    if ei < Ne
        @inbounds I[ei + 1] = log(I[ei + 1]) * 255.0f0
    end
    return nothing
end

struct Bufs{A, B}
    iN::B; iS::B; jE::B; jW::B
    sums::A; sums2::A; dN::A; dS::A; dW::A; dE::A; c::A
end

function compute!(niter, lambda::Float32, Nr::Int32, Ne::Int32, NeROI, nthreads, nblocks, d_I, b::Bufs)
    total = Vector{Float32}(undef, 1)
    total2 = Vector{Float32}(undef, 1)
    for _ in 1:niter
        JACC.parallel_for(range = nthreads, f = prepare_kernel, args = (Ne, d_I, b.sums, b.sums2),
                          sync = false, shmem_size = 0)
        blocks2 = nblocks
        no = Ne
        mul = Int32(1)
        while blocks2 != 0
            JACC.parallel_for(range = Int(blocks2) * Int(NUMBER_THREADS), f = reduce_kernel,
                              threads = Int(NUMBER_THREADS),
                              args = (no, mul, blocks2, b.sums, b.sums2, ZeroTemplate()),
                              sync = false, shmem_size = 4 * 2 * Int(NUMBER_THREADS))
            no = blocks2
            if blocks2 == 1
                blocks2 = Int32(0)
            else
                mul = mul * NUMBER_THREADS
                bx = blocks2 ÷ NUMBER_THREADS
                if blocks2 % NUMBER_THREADS != 0
                    bx = bx + Int32(1)
                end
                blocks2 = bx
            end
        end
        copyto!(total, 1, b.sums, 1, 1)
        copyto!(total2, 1, b.sums2, 1, 1)
        meanROI = total[1] / Float32(NeROI)
        meanROI2 = meanROI * meanROI
        varROI = (total2[1] / Float32(NeROI)) - meanROI2
        q0sqr = varROI / meanROI2
        JACC.parallel_for(range = nthreads, f = srad_kernel,
                          args = (Nr, Ne, b.iN, b.iS, b.jE, b.jW, b.dN, b.dS, b.dW, b.dE, q0sqr, b.c, d_I),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = nthreads, f = srad2_kernel,
                          args = (lambda, Nr, Ne, b.iS, b.jE, b.dN, b.dS, b.dW, b.dE, b.c, d_I),
                          sync = false, shmem_size = 0)
    end
end

function read_graphics(filename, input, rows, cols)
    isfile(filename) || return false
    open(filename, "r") do f
        for _ in 1:3
            readline(f)
        end
        vals = parse.(Int32, split(read(f, String)))
        k = 1
        for i in 0:(rows - 1), j in 0:(cols - 1)   # column major (major = 1)
            input[j * rows + i + 1] = Float32(vals[k])
            k += 1
        end
    end
    return true
end

function write_graphics(filename, input, rows, cols, range)
    io = IOBuffer()
    print(io, "P2\n", cols, " ", rows, "\n", range, "\n")
    for i in 0:(rows - 1)
        for j in 0:(cols - 1)
            print(io, unsafe_trunc(Int32, input[j * rows + i + 1]), " ")
        end
        print(io, "\n")
    end
    write(filename, take!(io))
end

function main(args)
    time = zeros(UInt64, 13)
    time[1] = time_ns()
    time[2] = time_ns()
    if length(args) != 4
        @printf("Usage: %s <repeat> <lambda> <number of rows> <number of columns>\n", PROGRAM_FILE)
        exit(1)
    end
    niter = parse(Int, args[1])
    lambda = Float32(parse(Float64, args[2]))
    Nr = parse(Int32, args[3])
    Nc = parse(Int32, args[4])
    time[3] = time_ns()

    image_ori_rows = 502
    image_ori_cols = 458
    image_ori = Vector{Float32}(undef, image_ori_rows * image_ori_cols)
    input_image_path = "../data/srad/image.pgm"
    if !read_graphics(input_image_path, image_ori, image_ori_rows, image_ori_cols)
        println("The file was not opened for reading")
        @printf("ERROR: failed to read input image at %s\n", input_image_path)
        exit(255)
    end
    time[4] = time_ns()

    Ne = Nr * Nc
    image = Vector{Float32}(undef, Ne)
    # resize (column major)
    j2 = 0
    for j in 0:(Nc - 1)
        j2 >= image_ori_cols && (j2 -= image_ori_cols)
        i2 = 0
        for i in 0:(Nr - 1)
            i2 >= image_ori_rows && (i2 -= image_ori_rows)
            image[j * Nr + i + 1] = image_ori[j2 * image_ori_rows + i2 + 1]
            i2 += 1
        end
        j2 += 1
    end
    time[5] = time_ns()

    NeROI = Int(Nr) * Int(Nc)
    iN = Int32[i - 1 for i in 0:(Nr - 1)]
    iS = Int32[i + 1 for i in 0:(Nr - 1)]
    jW = Int32[j - 1 for j in 0:(Nc - 1)]
    jE = Int32[j + 1 for j in 0:(Nc - 1)]
    iN[1] = 0
    iS[Nr] = Nr - 1
    jW[1] = 0
    jE[Nc] = Nc - 1

    d_I = JACC.array(Float32, Ne)
    b = Bufs(JACC.array(iN), JACC.array(iS), JACC.array(jE), JACC.array(jW),
             (JACC.array(Float32, Ne) for _ in 1:7)...)
    nblocks = Int32(cld(Ne, NUMBER_THREADS))
    nthreads = Int(nblocks) * Int(NUMBER_THREADS)

    # JIT warm-up of every kernel and the timed closures on a scratch image
    scratch = JACC.array(image)
    work(dI, n) = () -> compute!(n, lambda, Nr, Ne, NeROI, nthreads, nblocks, dI, b)
    ext(dI) = () -> JACC.parallel_for(range = nthreads, f = extract_kernel, args = (Ne, dI),
                                      sync = false, shmem_size = 0)
    cmpr(dI) = () -> JACC.parallel_for(range = nthreads, f = compress_kernel, args = (Ne, dI),
                                      sync = false, shmem_size = 0)
    elapsed_ns(ext(scratch))
    elapsed_ns(work(scratch, 1))
    elapsed_ns(cmpr(scratch))
    tmp = tempname()
    write_graphics(tmp, Array(scratch), Nr, Nc, 255)
    rm(tmp; force = true)
    time[6] = time_ns()

    copyto!(d_I, image)
    time[7] = time_ns()

    elapsed_ns(ext(d_I))
    time[8] = time_ns()

    elapsed_ns(work(d_I, niter))
    time[9] = time_ns()

    elapsed_ns(cmpr(d_I))
    time[10] = time_ns()

    copyto!(image, d_I)
    time[11] = time_ns()

    write_graphics("image_out.pgm", image, Nr, Nc, 255)
    time[12] = time_ns()
    time[13] = time_ns()

    println("Time spent in different stages of the application:")
    etime = [Int(time[k + 1] - time[k]) for k in 1:12]
    tot = Int(time[13] - time[1])
    labels = ["SETUP VARIABLES", "READ COMMAND LINE PARAMETERS", "READ IMAGE FROM FILE",
              "RESIZE IMAGE", "GPU DRIVER INIT, CPU/GPU SETUP, MEMORY ALLOCATION",
              "COPY DATA TO CPU->GPU", "EXTRACT IMAGE", "COMPUTE ($niter iterations)",
              "COMPRESS IMAGE", "COPY DATA TO GPU->CPU", "SAVE IMAGE INTO FILE", "FREE MEMORY"]
    for k in 1:12
        @printf("%15.12f s, %15.12f %% : %s\n", etime[k] * 1e-9, etime[k] * 100.0 / tot, labels[k])
    end
    println("Total time:")
    @printf("%.12f s\n", tot * 1e-9)
end

main(ARGS)
