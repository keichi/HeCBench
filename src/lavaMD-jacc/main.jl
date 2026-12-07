# lavaMD: particle potential and relocation within a 3D grid of boxes.
# Ported from lavaMD-cuda. Usage: julia --project=../jacc-common main.jl -boxes1d <n>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const fp = Float32
const NUMBER_PAR_PER_BOX = 100
const NUMBER_THREADS = 128

struct FourVector
    v::fp
    x::fp
    y::fp
    z::fp
end

# The CUDA kernel runs one block per home box: it stages the home box's and
# then each neighbour box's particles in shared memory, and thread wtx
# accumulates the forces on home particle wtx directly in d_fv_gpu. JACC has
# no block-shared memory, so here one work item per home particle reads the
# neighbour particles from global memory (the items of one box read the same
# ones, so they come from cache) and keeps its force sums in registers,
# adding in the original's order (boxes, then particles; nvcc's FMA
# contraction is matched with muladd). The box structs become flat arrays:
# the neighbour count and the neighbour box numbers (offset = number * 100).
@inline function md(q, box_nn, box_nei, rv, qv, fv, alpha::fp)
    bx, wtx = divrem((q - 1) % Int32, Int32(NUMBER_PAR_PER_BOX))
    a2 = 2 * alpha * alpha
    first_i = bx * Int32(NUMBER_PAR_PER_BOX)
    @inbounds rA = rv[first_i + wtx + Int32(1)]
    @inbounds f = fv[first_i + wtx + Int32(1)]
    fv_v, fv_x, fv_y, fv_z = f.v, f.x, f.y, f.z
    @inbounds nn = box_nn[bx + Int32(1)]
    for k in Int32(0):nn
        pointer = k == 0 ? bx : (@inbounds box_nei[bx * Int32(26) + k])
        first_j = pointer * Int32(NUMBER_PAR_PER_BOX)
        for j in Int32(0):Int32(NUMBER_PAR_PER_BOX - 1)
            @inbounds rB = rv[first_j + j + Int32(1)]
            @inbounds qB = qv[first_j + j + Int32(1)]
            r2 = rA.v + rB.v - muladd(rA.x, rB.x, muladd(rA.y, rB.y, rA.z * rB.z))
            u2 = a2 * r2
            vij = exp(-u2)
            fs = 2 * vij
            fxij = fs * (rA.x - rB.x)
            fyij = fs * (rA.y - rB.y)
            fzij = fs * (rA.z - rB.z)
            fv_v = muladd(qB, vij, fv_v)
            fv_x = muladd(qB, fxij, fv_x)
            fv_y = muladd(qB, fyij, fv_y)
            fv_z = muladd(qB, fzij, fv_z)
        end
    end
    @inbounds fv[first_i + wtx + Int32(1)] = FourVector(fv_v, fv_x, fv_y, fv_z)
    return nothing
end

isInteger(s) = !isempty(s) && all(c -> '0' <= c <= '9', s)

# Device offloading: allocation, copies in, kernel, copy out, free.
function offload!(fv_cpu, box_nn, box_nei, rv_cpu, qv_cpu, alpha, number_boxes)
    d_box_nn = JACC.array(box_nn)
    d_box_nei = JACC.array(box_nei)
    d_rv_gpu = JACC.array(rv_cpu)
    d_qv_gpu = JACC.array(qv_cpu)
    d_fv_gpu = JACC.array(fv_cpu)
    ktime = elapsed_ns() do
        JACC.parallel_for(range = number_boxes * NUMBER_PAR_PER_BOX, f = md,
                          args = (d_box_nn, d_box_nei, d_rv_gpu, d_qv_gpu, d_fv_gpu, alpha),
                          sync = false, threads = NUMBER_THREADS, shmem_size = 0)
    end
    copyto!(fv_cpu, Array(d_fv_gpu))
    foreach(finalize, (d_box_nn, d_box_nei, d_rv_gpu, d_qv_gpu, d_fv_gpu))
    return ktime
end

function boxes(boxes1d)
    number_boxes = boxes1d^3
    box_nn = zeros(Int32, number_boxes)
    box_nei = zeros(Int32, 26 * number_boxes)
    nh = 0
    for i in 0:(boxes1d - 1), j in 0:(boxes1d - 1), k in 0:(boxes1d - 1)
        nn = 0
        for l in -1:1, m in -1:1, n in -1:1
            if (i + l >= 0 && j + m >= 0 && k + n >= 0 && i + l < boxes1d && j + m < boxes1d &&
                k + n < boxes1d) && !(l == 0 && m == 0 && n == 0)
                box_nei[nh * 26 + nn + 1] = (i + l) * boxes1d * boxes1d + (j + m) * boxes1d + (k + n)
                nn += 1
            end
        end
        box_nn[nh + 1] = nn
        nh += 1
    end
    return box_nn, box_nei
end

function main(args)
    @printf("WG size of kernel = %d \n", NUMBER_THREADS)
    boxes1d = 1
    if length(args) == 2
        cur = 1
        while cur <= length(args)
            if args[cur] == "-boxes1d"
                if isInteger(args[cur + 1])
                    boxes1d = parse(Int, args[cur + 1])
                    cur += 1
                else
                    print("ERROR: Value to -boxes1d argument in not a number\n")
                    return
                end
            else
                print("ERROR: Unknown argument\n")
                return
            end
            cur += 1
        end
        @printf("Configuration used: arch = %d, cores = %d, boxes1d = %d\n", 0, 1, boxes1d)
    else
        print("Provide boxes1d argument, example: -boxes1d 16")
        return
    end

    alpha = fp(0.5)
    number_boxes = boxes1d^3
    space_elem = number_boxes * NUMBER_PAR_PER_BOX
    box_nn, box_nei = boxes(boxes1d)

    g = CRand(2)
    r() = fp((crand(g) % 10 + 1) / 10.0)
    rv_cpu = Vector{FourVector}(undef, space_elem)
    for i in 1:space_elem
        v = r(); x = r(); y = r(); z = r()
        rv_cpu[i] = FourVector(v, x, y, z)
    end
    qv_cpu = [r() for i in 1:space_elem]
    fv_cpu = fill(FourVector(0, 0, 0, 0), space_elem)

    # JIT warm-up on a single box
    w_nn, w_nei = boxes(1)
    offload!(fill(FourVector(0, 0, 0, 0), NUMBER_PAR_PER_BOX), w_nn, w_nei,
             rv_cpu[1:NUMBER_PAR_PER_BOX], qv_cpu[1:NUMBER_PAR_PER_BOX], alpha, 1)

    ktime = 0
    time = elapsed_ns() do
        ktime = offload!(fv_cpu, box_nn, box_nei, rv_cpu, qv_cpu, alpha, number_boxes)
    end
    print("Device offloading time:\n")
    @printf("%.12f s\n", time * 1e-9)
    print("Kernel execution time:\n")
    @printf("%.12f s\n", ktime * 1e-9)

    if get(ENV, "OUTPUT", "") == "yes"  # the original's -DOUTPUT dump
        open("result.txt", "w") do io
            for f in fv_cpu
                @printf(io, "%f, %f, %f, %f\n", f.v, f.x, f.y, f.z)
            end
        end
    end
end

main(ARGS)
