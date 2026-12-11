# conversion: bandwidth of element-wise type conversions between bfloat16,
# half, float, int, char and uchar. Ported from conversion-cuda.
# Usage: julia --project=../jacc-common main.jl NELEMS REPEAT
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# __nv_bfloat16: the upper 16 bits of a Float32
primitive type BF16 16 end
Base.zero(::Type{BF16}) = reinterpret(BF16, 0x0000)
@inline tofloat(x::BF16) = reinterpret(Float32, UInt32(reinterpret(UInt16, x)) << 16)
@inline tofloat(x::Union{Float16, Float32}) = Float32(x)

# static_cast<Td>(src) as CUDA does it: bf16/half go through float, float to
# integer truncates (unsafe_trunc: inputs are in range here), int to int wraps.
const IntT = Union{Int32, Int8, UInt8}
@inline cast(::Type{Td}, x::IntT) where {Td <: IntT} = x % Td
@inline cast(::Type{Td}, x::IntT) where {Td <: Union{Float16, Float32}} = Td(x)
@inline cast(::Type{Td}, x) where {Td <: Union{Float16, Float32}} = Td(tofloat(x))
@inline cast(::Type{Td}, x) where {Td <: IntT} = unsafe_trunc(Int32, tofloat(x)) % Td

@inline function cvt(i, dst, src)
    @inbounds dst[i] = cast(eltype(dst), src[i])
    return nothing
end

function convert_bench(::Type{Td}, ::Type{Ts}, nelems, niters) where {Td, Ts}
    # cudaMalloc'd and never written in the original: zeros here
    src = JACC.zeros(Ts, nelems)
    dst = JACC.array(Td, nelems)

    # Warm-up run
    JACC.parallel_for(range = nelems, f = cvt, args = (dst, src), sync = true, shmem_size = 0)

    t = elapsed_ns() do
        for _ in 1:niters
            JACC.parallel_for(range = nelems, f = cvt, args = (dst, src), sync = false, shmem_size = 0)
        end
    end
    # microseconds, integer-divided by niters as in the original
    time = (t ÷ 1000) ÷ niters / 1.0e6
    size = (sizeof(Td) + sizeof(Ts)) * nelems / 1e9
    @printf("size(GB):%.2f, average time(sec):%f, BW:%f\n", size, time, size / time)

    finalize(src)
    finalize(dst)
end

function main(args)
    if length(args) != 2
        println("Usage: main.jl <number of elements> <repeat>")
        exit(1)
    end
    nelems = parse(Int32, args[1])
    niters = parse(Int32, args[2])

    names = ((BF16, "bfloat16"), (Float16, "half"), (Float32, "float"),
             (Int32, "int"), (Int8, "char"), (UInt8, "uchar"))
    dsts = Dict(BF16 => (Float16, Float32, Int32, Int8, UInt8),
                Float16 => (Float16, Float32, Int32, Int8, UInt8),
                Float32 => (Float32, Float16, Int32, Int8, UInt8),
                Int32 => (Int32, Float32, Float16, Int8, UInt8),
                Int8 => (Int32, Float32, Float16, Int8, UInt8),
                UInt8 => (Int32, Float32, Float16, Int8, UInt8))
    name = Dict(names)
    for (Ts, sname) in names, Td in dsts[Ts]
        println(sname, " -> ", name[Td])
        convert_bench(Td, Ts, Int(nelems), Int(niters))
    end
end

main(ARGS)
