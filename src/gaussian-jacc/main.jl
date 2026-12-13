# gaussian: Gaussian elimination (forward phase on the device, back substitution on the host).
# Ported from gaussian-cuda. Usage: julia --project=../jacc-common main.jl [-s size | -f file] [-q] [-t]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLOCK_SIZE_0 = 256
const BLOCK_SIZE_1_X = Int32(16)
const BLOCK_SIZE_1_Y = Int32(16)

# create both matrix and right hand side, Ke Wang 2013/08/12 11:51:06
function init_matrix(m, size)
    lamda = -0.01f0
    coe = Vector{Float32}(undef, 2 * size - 1)
    for i in 0:(size - 1)
        # 10*exp(lamda*i): float argument, so C++ picks the float overload (glibc expf)
        coe_i = 10.0f0 * ccall((:expf, "libm.so.6"), Float32, (Float32,), lamda * Float32(i))
        coe[size - 1 + i + 1] = coe_i
        coe[size - 1 - i + 1] = coe_i
    end
    for i in 0:(size - 1), j in 0:(size - 1)
        m[i * size + j + 1] = coe[size - 1 - i + j + 1]
    end
end

# reference implementation for verification (the x loop is independent for a given t)
function gaussian_reference(a, b, m, finalVec, size)
    for t in 0:(size - 2)
        for i in 0:(size - 2 - t)
            m[size * (i + t + 1) + t + 1] = a[size * (i + t + 1) + t + 1] / a[size * t + t + 1]
        end
        Threads.@threads for x in 0:(size - 2 - t)
            for y in 0:(size - t - 1)
                a[size * (x + t + 1) + y + t + 1] -= m[size * (x + t + 1) + t + 1] * a[size * t + y + t + 1]
                if y == 0
                    b[x + 1 + t + 1] -= m[size * (x + 1 + t) + (y + t) + 1] * b[t + 1]
                end
            end
        end
    end
    BackSub(a, b, finalVec, size)
end

@inline function fan1(i, a, m, size::Int32, t::Int32)
    globalId = (i - 1) % Int32
    if globalId < size - Int32(1) - t
        @inbounds m[size * (globalId + t + Int32(1)) + t + Int32(1)] =
            a[size * (globalId + t + Int32(1)) + t + Int32(1)] / a[size * t + t + Int32(1)]
    end
    return nothing
end

# 16x16 blocks (globalIdy along threadIdx.x) over a ceil(size/16)^2 grid; each
# run of 256 consecutive work items is one block. nvcc contracts the updates
# into FMAs, hence muladd.
@inline function fan2(i, a, b, m, size::Int32, t::Int32, nbx::Int32)
    blk, r = divrem((i - 1) % Int32, BLOCK_SIZE_1_X * BLOCK_SIZE_1_Y)
    by, bx = divrem(blk, nbx)
    ty, tx = divrem(r, BLOCK_SIZE_1_Y)
    globalIdy = BLOCK_SIZE_1_Y * bx + tx
    globalIdx = BLOCK_SIZE_1_X * by + ty
    o = Int32(1)
    if globalIdx < size - o - t && globalIdy < size - t
        k = size * (globalIdx + o + t) + (globalIdy + t) + o
        @inbounds a[k] = muladd(-m[size * (globalIdx + o + t) + t + o], a[size * t + (globalIdy + t) + o], a[k])

        if globalIdy == Int32(0)
            @inbounds b[globalIdx + o + t + o] =
                muladd(-m[size * (globalIdx + o + t) + (globalIdy + t) + o], b[t + o], b[globalIdx + o + t + o])
        end
    end
    return nothing
end

#------------------------------------------------------
# ForwardSub() -- Forward substitution of Gaussian elimination.
#------------------------------------------------------
function ForwardSub(a, b, m, size, timing)
    gridDim_fan1 = cld(size, BLOCK_SIZE_0)
    nbx = cld(size, Int(BLOCK_SIZE_1_Y))
    nby = cld(size, Int(BLOCK_SIZE_1_X))
    n_fan2 = nbx * nby * Int(BLOCK_SIZE_1_X * BLOCK_SIZE_1_Y)

    d_a = JACC.array(a)
    d_b = JACC.array(b)
    d_m = JACC.array(m)
    s32 = Int32(size)

    time = elapsed_ns() do
        for t in Int32(0):(s32 - Int32(2))
            JACC.parallel_for(range = gridDim_fan1 * BLOCK_SIZE_0, f = fan1, args = (d_a, d_m, s32, t),
                              threads = BLOCK_SIZE_0, shmem_size = 0, sync = false)
            JACC.parallel_for(range = n_fan2, f = fan2, args = (d_a, d_b, d_m, s32, t, Int32(nbx)),
                              threads = Int(BLOCK_SIZE_1_X * BLOCK_SIZE_1_Y), shmem_size = 0, sync = false)
        end
    end
    if timing
        @printf("Total kernel execution time %f (us)\n", time * 1e-3)
    end

    copyto!(a, Array(d_a))
    copyto!(b, Array(d_b))
    copyto!(m, Array(d_m))
end

function parseCommandline(args)
    filename = ""
    q = false
    t = false
    size = -1
    length(args) < 1 && return nothing  # error
    i = 1
    while i <= length(args)
        arg = args[i]
        if startswith(arg, "-") && length(arg) >= 2
            flag = arg[2]
            if flag == 's'  # matrix size
                i += 1
                size = something(tryparse(Int, args[i]), 0)
                @printf("Create a square matrix (%d x %d) internally\n", size, size)
            elseif flag == 'f'  # file name
                i += 1
                filename = args[i]
                @printf("Read file from %s \n", filename)
            elseif flag == 'h'  # help
                return nothing
            elseif flag == 'q'  # quiet
                q = true
            elseif flag == 't'  # timing
                t = true
            end
        end
        i += 1
    end
    return filename, q, t, size
end

function printUsage()
    println("Gaussian Elimination Usage")
    println()
    println("gaussianElimination -f [filename] [-hqt]")
    println()
    println("example:")
    println("\$ ./gaussianElimination matrix4.txt")
    println()
    println("filename     the filename that holds the matrix data")
    println()
    println("-h           Display the help file")
    println("-q           Quiet mode. Suppress all text output.")
    println("-t           Print timing information.")
    println("-s           Specifiy the matrix size when the path to a matrix data file is not set.")
    println()
    println()
    println("Notes: 1. The filename is required as the first parameter.")
    println("       2. If you declare either the device or the platform,")
    println("          you must declare both.\n")
end

function BackSub(a, b, finalVec, size)
    # solve "bottom up"
    for i in 0:(size - 1)
        finalVec[size - i] = b[size - i]
        for j in 0:(i - 1)
            finalVec[size - i] -= a[size * (size - i - 1) + (size - j - 1) + 1] * finalVec[size - j]
        end
        finalVec[size - i] = finalVec[size - i] / a[size * (size - i - 1) + (size - i - 1) + 1]
    end
end

function PrintMat(ary, size, nrow, ncol)
    for i in 0:(nrow - 1)
        for j in 0:(ncol - 1)
            @printf("%8.2e ", ary[size * i + j + 1])
        end
        println()
    end
    println()
end

function PrintAry(ary, ary_size)
    for i in 1:ary_size
        @printf("%.2e ", ary[i])
    end
    print("\n\n")
end

function main(args)
    @printf("Workgroup size of kernel 1 = %d, Workgroup size of kernel 2= %d X %d\n",
            BLOCK_SIZE_0, BLOCK_SIZE_1_X, BLOCK_SIZE_1_Y)

    # parse command line
    parsed = parseCommandline(args)
    if parsed === nothing
        printUsage()
        return
    end
    filename, quiet, timing, size = parsed

    if size < 1
        # fscanf: the size, then the matrix and the vector
        tokens = split(read(filename, String))
        size = parse(Int, tokens[1])
        a = [parse(Float32, tokens[1 + k]) for k in 1:(size * size)]
        b = [parse(Float32, tokens[1 + size * size + k]) for k in 1:size]
    else
        a = Vector{Float32}(undef, size * size)
        init_matrix(a, size)
        b = ones(Float32, size)
    end

    if !quiet
        println("The input matrix a is:")
        PrintMat(a, size, size, size)
        println("The input array b is:")
        PrintAry(b, size)
    end

    # create the solution matrix
    m = zeros(Float32, size * size)  # InitPerRun

    # create a new vector to hold the final answer
    finalVec = Vector{Float32}(undef, size)

    # verification
    a_host = copy(a)
    b_host = copy(b)
    m_host = copy(m)
    finalVec_host = Vector{Float32}(undef, size)

    # Compute the reference on a host
    gaussian_reference(a_host, b_host, m_host, finalVec_host, size)

    # JIT warm-up: the whole forward phase on a small system (not timed)
    let n = 32, aw = Vector{Float32}(undef, n * n)
        init_matrix(aw, n)
        ForwardSub(aw, ones(Float32, n), zeros(Float32, n * n), n, false)
    end

    # Compute the forward phase on a device
    start = time_ns()
    ForwardSub(a, b, m, size, timing)
    stop = time_ns()

    if timing
        @printf("Device offloading time %f (us)\n\n", (stop - start) * 1e-3)
    end

    # Compute the backward phase on a host
    BackSub(a, b, finalVec, size)

    if !quiet
        println("The result of array a is after forwardsub: ")
        PrintMat(a, size, size, size)
        println("The result of array b is after forwardsub: ")
        PrintAry(b, size)
        println("The result of matrix m is after forwardsub: ")
        PrintMat(m, size, size, size)
        println("The solution is: ")
        PrintAry(finalVec, size)
    end

    # verification
    println("Checking the results..")
    ok = true
    for i in 1:size
        if abs(finalVec[i] - finalVec_host[i]) > 1e-3
            ok = false
            @printf("Result mismatch at index %d: %f(device)  %f(host)\n", i - 1, finalVec[i], finalVec_host[i])
        end
    end
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
