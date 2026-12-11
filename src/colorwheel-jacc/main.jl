# colorwheel: color encoding of flow vectors (Middlebury color wheel).
# Ported from colorwheel-cuda. Usage: julia --project=../jacc-common main.jl <range> <size> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const RY = 15
const YG = 6
const GC = 4
const CB = 11
const BM = 13
const MR = 6
const MAXCOLS = RY + YG + GC + CB + BM + MR

# The color wheel the original rebuilds per call (nvcc folds it to constants): a const tuple.
const CW = let
    cw = NTuple{3, Int32}[]
    for i in 0:RY-1; push!(cw, (255, 255 * i ÷ RY, 0)); end
    for i in 0:YG-1; push!(cw, (255 - 255 * i ÷ YG, 255, 0)); end
    for i in 0:GC-1; push!(cw, (0, 255, 255 * i ÷ GC)); end
    for i in 0:CB-1; push!(cw, (0, 255 - 255 * i ÷ CB, 255)); end
    for i in 0:BM-1; push!(cw, (255 * i ÷ BM, 0, 255)); end
    for i in 0:MR-1; push!(cw, (255, 0, 255 - 255 * i ÷ MR)); end
    Tuple(cw)
end

# Writes the 3 bytes of pixel at 0-based byte offset idx (shared by the kernel and the reference).
@inline function compute_color(fx::Float32, fy::Float32, pix, idx)
    rad = sqrt(fx * fx + fy * fy)
    a = atan(-fy, -fx) / Float32(pi)
    fk = (a + 1.0f0) / 2.0f0 * Float32(MAXCOLS - 1)
    k0 = unsafe_trunc(Int32, fk)
    k1 = (k0 + Int32(1)) % Int32(MAXCOLS)
    f = fk - k0
    c0 = @inbounds CW[k0 + 1]
    c1 = @inbounds CW[k1 + 1]
    Base.Cartesian.@nexprs 3 b -> begin
        col0 = c0[b] / 255.0f0
        col1 = c1[b] / 255.0f0
        col = (1.0f0 - f) * col0 + f * col1
        if rad <= 1
            col = 1.0f0 - rad * (1.0f0 - col)  # increase saturation with radius
        else
            col *= 0.75f0  # out of range
        end
        @inbounds pix[idx + 4 - b] = unsafe_trunc(Int32, 255.0f0 * col) % UInt8  # pix[2 - b] 0-based
    end
    return nothing
end

@inline function color_kernel(i, pix, size::Int32, half_size::Int32, range::Float32, truerange::Float32)
    y, x = Core.Intrinsics.sdiv_int((i - 1) % Int32, size), Core.Intrinsics.srem_int((i - 1) % Int32, size)
    fx = Float32(x) / Float32(half_size) * range - range
    fy = Float32(y) / Float32(half_size) * range - range
    (x == half_size || y == half_size) && return nothing  # make black coordinate axes
    idx = (Int(y) * size + x) * 3
    compute_color(fx / truerange, fy / truerange, pix, idx)
    return nothing
end

launch_color(d_pix, size, half_size, range, truerange) =
    JACC.parallel_for(range = Int(size) * Int(size), f = color_kernel,
                      args = (d_pix, size, half_size, range, truerange), sync = false, shmem_size = 0)

function main(args)
    if length(args) != 3
        @printf("Usage: main.jl <range> <size> <repeat>\n")
        exit(1)
    end
    truerange = Float32(parse(Float64, args[1]))
    size = parse(Int32, args[2])
    repeat = parse(Int32, args[3])

    # make picture slightly bigger to show out-of-range coding
    range = 1.04f0 * truerange
    half_size = size ÷ Int32(2)

    imgSize = Int(size) * size * 3
    pix = zeros(UInt8, imgSize)
    for y in Int32(0):size-Int32(1), x in Int32(0):size-Int32(1)
        fx = Float32(x) / Float32(half_size) * range - range
        fy = Float32(y) / Float32(half_size) * range - range
        (x == half_size || y == half_size) && continue  # make black coordinate axes
        idx = (Int(y) * size + x) * 3
        compute_color(fx / truerange, fy / truerange, pix, idx)
    end

    @printf("Start execution on a device\n")
    d_pix = JACC.zeros(UInt8, imgSize)

    launch_color(d_pix, size, half_size, range, truerange)  # JIT warm-up (idempotent)

    t = elapsed_ns() do
        for _ in 1:repeat
            launch_color(d_pix, size, half_size, range, truerange)
        end
    end
    @printf("Average kernel execution time : %f (ms)\n", Float32(t * 1.0f-6) / repeat)

    res = Array(d_pix)

    # verify with tolerance
    tolerance = 1  # Allow differences up to 1 in each color channel
    fail = false
    max_error = 0
    for i in 1:imgSize
        e = abs(Int(res[i]) - Int(pix[i]))
        if e > tolerance
            fail = true
            max_error = max(max_error, e)
        end
    end
    if fail
        @printf("Verification failed. Maximum error between host and device results: %d\n", max_error)
    else
        @printf("PASS\n")
    end
end

main(ARGS)
