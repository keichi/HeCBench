# page-rank: PageRank on a dense random link matrix (map and reduce kernels per iteration).
# Ported from page-rank-omp (kernels as in page-rank-cuda).
# Usage: julia --project=../jacc-common main.jl [-n number of pages] [-i max iterations] [-t threshold] [-q divisor]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const D_FACTOR = 0.85f0
const BLOCK_SIZE = 256

# default values
const max_iter = 1000
const threshold = 1.0f-16

# Row i (1-based); shared by the device kernel and the CPU reference.
@inline function map_row(i, pages, page_ranks, maps, noutlinks, n::Int32)
    @inbounds outbound_rank = page_ranks[i] / Float32(noutlinks[i])
    base = (i - 1) * Int(n)
    for j in 1:Int(n)
        @inbounds maps[base + j] = pages[base + j] * outbound_rank
    end
    return nothing
end

# Column j (1-based)
@inline function reduce_col(j, page_ranks, maps, n::Int32, dif)
    @inbounds old_rank = page_ranks[j]
    new_rank = 0.0f0
    k = j
    for _ in 1:n
        @inbounds new_rank += maps[k]
        k += Int(n)
    end
    new_rank = ((1.0f0 - D_FACTOR) / n) + (D_FACTOR * new_rank)
    @inbounds dif[j] = max(abs(new_rank - old_rank), dif[j])  # fmaxf: no NaN here
    @inbounds page_ranks[j] = new_rank
    return nothing
end

# generates an array of random pages and their links
function random_pages(g, n, noutlinks, divisor)
    pages = zeros(Int32, n * n)  # matrix 1 means link from j->i (unset entries: zero)
    if divisor <= 0
        @printf(stderr, "ERROR: Invalid divisor '%d' for random initialization, divisor should be greater or equal to 1\n", divisor)
        exit(1)
    end
    for i in 0:(n - 1)
        noutlinks[i + 1] = 0
        for j in 0:(n - 1)
            if i != j && (abs(crand(g)) % divisor == 0)
                pages[i * n + j + 1] = 1
                noutlinks[i + 1] += 1
            end
        end
        # the case with no outlinks is avoided
        if noutlinks[i + 1] == 0
            k = 0
            while true
                k = abs(crand(g)) % n
                k == i || break
            end
            pages[i * n + k + 1] = 1
            noutlinks[i + 1] = 1
        end
    end
    return pages
end

maximum_dif(difs) = foldl((m, d) -> d > m ? d : m, difs; init = 0.0f0)

usage() = println(stderr, "Usage: main.jl [-n number of pages] [-i max iterations]" *
                          " [-t threshold] [-q divisor for zero density]")

function main(args)
    n = 1000
    iter = max_iter
    thresh = threshold
    divisor = 2

    # getopt_long("::n:i:t:q:"): options with an argument; other arguments are ignored
    k = 1
    while k <= length(args)
        a = args[k]
        if startswith(a, "-") && length(a) >= 2 && a != "-"
            opt = a[2]
            if opt in ('n', 'i', 't', 'q')
                if length(a) > 2
                    val = a[3:end]
                elseif k < length(args)
                    k += 1
                    val = args[k]
                else
                    usage(); exit(1)
                end
                opt == 'n' && (n = something(tryparse(Int, val), 0))
                opt == 'i' && (iter = something(tryparse(Int, val), 0))
                opt == 't' && (thresh = Float32(something(tryparse(Float64, val), 0.0)))
                opt == 'q' && (divisor = something(tryparse(Int, val), 0))
            else
                usage(); exit(1)
            end
        end
        k += 1
    end

    max_diff = max_diff_ref = 99.0f0
    g = CRand(1)  # the original never calls srand
    noutlinks = zeros(UInt32, n)
    pages = random_pages(g, n, noutlinks, divisor)
    page_ranks = fill(1.0f0 / Float32(n), n)
    maps = zeros(Float32, n * n)
    diffs = zeros(Float32, n)

    n32 = Int32(n)
    d_pages = JACC.array(pages)
    d_page_ranks = JACC.array(page_ranks)
    d_maps = JACC.zeros(Float32, n * n)
    d_noutlinks = JACC.array(noutlinks)
    d_diffs = JACC.zeros(Float32, n)

    block_size = n < BLOCK_SIZE ? n : BLOCK_SIZE
    step!(pr, df) = begin
        JACC.parallel_for(range = n, f = map_row, args = (d_pages, pr, d_maps, d_noutlinks, n32),
                          threads = block_size, shmem_size = 0, sync = false)
        JACC.parallel_for(range = n, f = reduce_col, args = (pr, d_maps, n32, df),
                          threads = block_size, shmem_size = 0, sync = false)
    end
    step!(copy(d_page_ranks), copy(d_diffs))  # JIT warm-up on scratch copies

    ktime = 0.0
    @printf("Threshold: %f\n", thresh)
    t = 1
    while t <= iter && max_diff >= thresh
        ktime += elapsed_ns(() -> step!(d_page_ranks, d_diffs)) * 1e-9
        diffs = Array(d_diffs)
        max_diff = maximum_dif(diffs)
        t += 1
    end

    @printf(stderr, "Max difference %f is reached at iteration %d\n", max_diff, t)
    @printf("\"Options\": \"-n %d -i %d -t %f\". Total kernel execution time: %lf (s)\n",
            n, iter, thresh, ktime)

    fill!(diffs, 0.0f0)
    t = 1
    while t <= iter && max_diff_ref >= thresh
        Threads.@threads for i in 1:n
            map_row(i, pages, page_ranks, maps, noutlinks, n32)
        end
        Threads.@threads for j in 1:n
            reduce_col(j, page_ranks, maps, n32, diffs)
        end
        max_diff_ref = maximum_dif(diffs)
        t += 1
    end
    ok = abs(max_diff - max_diff_ref) < 1.0f-3
    @printf("%s\n", ok ? "PASS" : "FAIL")
end

main(ARGS)
