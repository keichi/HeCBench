# bezier-surface: evaluate a Bezier surface from a grid of control points.
# Ported from bezier-surface-omp (checked against bezier-surface-cuda; single precision).
# Usage: julia --project=../jacc-common main.jl [-g <work-group size>] [-f <file>] [-m <N>] [-n <R>]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const FLOAT = Float32

struct XYZ
    x::FLOAT
    y::FLOAT
    z::FLOAT
end

function usage()
    print(stderr,
        "\nUsage:  ./main [options]" *
        "\n" *
        "\nGeneral options:" *
        "\n    -h        help" *
        "\n    -g <G>    # device work-group size (default=256)" *
        "\n" *
        "\n" *
        "\nBenchmark-specific options:" *
        "\n    -f <F>    name of input file with control points (default=input/control.txt)" *
        "\n    -m <N>    input size in both dimensions (default=3)" *
        "\n    -n <R>    output resolution in both dimensions (default=300)" *
        "\n")
end

# getopt-like parsing of "hp:d:i:g:t:w:r:a:f:m:n:"
function parse_params(args)
    p = Dict{Symbol, Any}(:work_group_size => 256,
                          :file_name => joinpath(@__DIR__, "..", "bezier-surface-cuda", "input", "control.txt"),
                          :in_size => 3, :out_size => 300)
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "-h"
            usage(); exit(0)
        elseif length(a) >= 2 && a[1] == '-' && a[2] in "pdigtwrafmn"
            val = length(a) > 2 ? a[3:end] : (i += 1; i <= length(args) ? args[i] : (usage(); exit(0)))
            o = a[2]
            o == 'g' && (p[:work_group_size] = parse(Int, val))
            o == 'f' && (p[:file_name] = val)
            o == 'm' && (p[:in_size] = parse(Int, val))
            o == 'n' && (p[:out_size] = parse(Int, val))
        else
            print(stderr, "\nUnrecognized option!\n"); usage(); exit(0)
        end
        i += 1
    end
    return p
end

function read_input(file_name, in_size_i, in_size_j)
    if !isfile(file_name)
        println("Error opening file")
        exit(-1)
    end
    @printf("Read data from file %s\n", file_name)
    v = XYZ[]
    for line in eachline(file_name)
        t = split(strip(line), ',')
        length(t) == 3 || break
        push!(v, XYZ(parse(FLOAT, t[1]), parse(FLOAT, t[2]), parse(FLOAT, t[3])))
    end
    inp = Vector{XYZ}(undef, (in_size_i + 1) * (in_size_j + 1))
    k = 0
    for i in 0:in_size_i, j in 0:in_size_j
        inp[i * (in_size_j + 1) + j + 1] = v[k + 1]
        k = (k + 1) % 16
    end
    return inp
end

function compare_output(outp, outpCPU, RESOLUTIONI, RESOLUTIONJ)
    sum_delta2 = 0.0
    sum_ref2 = 0.0
    for i in 0:(RESOLUTIONI - 1), j in 0:(RESOLUTIONJ - 1)
        o, r = outp[i * RESOLUTIONJ + j + 1], outpCPU[i * RESOLUTIONJ + j + 1]
        sum_delta2 += abs(o.x - r.x)
        sum_ref2 += abs(r.x)
        sum_delta2 += abs(o.y - r.y)
        sum_ref2 += abs(r.y)
        sum_delta2 += abs(o.z - r.z)
        sum_ref2 += abs(r.z)
    end
    L1norm2 = sum_delta2 / sum_ref2
    if L1norm2 >= 1e-6
        println("Test failed")
        return 1
    end
    return 0
end

# BezierBlend (http://paulbourke.net/geometry/bezier/)
@inline function BezierBlend(k::Int32, mu::FLOAT, n::Int32)
    blend = FLOAT(1)
    nn = n
    kn = k
    nkn = n - k
    while nn >= Int32(1)
        blend *= nn
        nn -= Int32(1)
        if kn > Int32(1)
            blend /= FLOAT(kn)
            kn -= Int32(1)
        end
        if nkn > Int32(1)
            blend /= FLOAT(nkn)
            nkn -= Int32(1)
        end
    end
    if k > Int32(0)
        blend *= mu^FLOAT(k)
    end
    if n - k > Int32(0)
        blend *= (1 - mu)^FLOAT(n - k)
    end
    return blend
end

# One output row (0-based i); shared by BezierGPU and BezierCPU (same code).
@inline function bezier_row(i::Int32, inp, outp, NI::Int32, NJ::Int32, RESOLUTIONI::Int32, RESOLUTIONJ::Int32)
    mui = i / FLOAT(RESOLUTIONI - Int32(1))
    for j in Int32(0):(RESOLUTIONJ - Int32(1))
        muj = j / FLOAT(RESOLUTIONJ - Int32(1))
        ox = oy = oz = FLOAT(0)
        for ki in Int32(0):NI
            bi = BezierBlend(ki, mui, NI)
            for kj in Int32(0):NJ
                bj = BezierBlend(kj, muj, NJ)
                @inbounds c = inp[ki * (NJ + Int32(1)) + kj + Int32(1)]
                ox += c.x * bi * bj
                oy += c.y * bi * bj
                oz += c.z * bi * bj
            end
        end
        @inbounds outp[i * RESOLUTIONJ + j + Int32(1)] = XYZ(ox, oy, oz)
    end
    return nothing
end

BezierGPU(i, inp, outp, NI, NJ, RI, RJ) = bezier_row((i - 1) % Int32, inp, outp, NI, NJ, RI, RJ)

function BezierCPU(inp, outp, NI, NJ, RESOLUTIONI, RESOLUTIONJ)
    # rows are independent
    Threads.@threads for i in Int32(0):(RESOLUTIONI - Int32(1))
        bezier_row(i, inp, outp, NI, NJ, RESOLUTIONI, RESOLUTIONJ)
    end
end

function run(inp, in_size_i, in_size_j, out_size_i, out_size_j, work_group_size)
    I = Int32
    cpu_out = Vector{XYZ}(undef, out_size_i * out_size_j)

    # CPU run
    start = time_ns()
    BezierCPU(inp, cpu_out, I(in_size_i), I(in_size_j), I(out_size_i), I(out_size_j))
    println("host execution time: ", (time_ns() - start) ÷ 1000000, " ms")

    # Device run
    d_in = JACC.array(inp)
    d_out = JACC.array(Vector{XYZ}(undef, out_size_i * out_size_j))
    launch(d_out, ri, rj, sync) =
        JACC.parallel_for(range = Int(ri), f = BezierGPU, threads = work_group_size, shmem_size = 0,
                          sync = sync, args = (d_in, d_out, I(in_size_i), I(in_size_j), I(ri), I(rj)))
    launch(d_out, 2, 2, true)  # JIT warm-up on a 2 x 2 output

    kt = elapsed_ns(() -> launch(d_out, out_size_i, out_size_j, false))
    println("kernel execution time: ", kt ÷ 1000000, " ms")

    gpu_out = Array(d_out)

    # Verify
    status = compare_output(gpu_out, cpu_out, out_size_i, out_size_j)
    println(status == 0 ? "PASS" : "FAIL")
end

function main(args)
    p = parse_params(args)
    in_size = p[:in_size]
    h_in = read_input(p[:file_name], in_size, in_size)
    run(h_in, in_size, in_size, p[:out_size], p[:out_size], p[:work_group_size])
end

main(ARGS)
