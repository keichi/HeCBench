# deredundancy: greedy clustering of DNA reads (CD-HIT style word filter + alignment).
# Ported from deredundancy-cuda (-omp has the same kernels).
# Usage: julia --project=../jacc-common main.jl [i inputFile] [o outputFile] [t threshold]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ROW = 3000   # short rowNow[3000], rowPrevious[3000] in kernel_align

# ---------------------------------------------------------------------------
# Kernels

@inline function base_to_number_kernel(i, reads)
    @inbounds c = reads[i]
    v = c == UInt8('A') || c == UInt8('a') ? 0x00 :
        c == UInt8('C') || c == UInt8('c') ? 0x01 :
        c == UInt8('G') || c == UInt8('g') ? 0x02 :
        c == UInt8('T') || c == UInt8('t') || c == UInt8('U') || c == UInt8('u') ? 0x03 : 0x04
    @inbounds reads[i] = v
    return nothing
end

@inline function compress_data_kernel(index, lengths, offsets, reads, compressed, gaps)
    @inbounds begin
        mark = offsets[index] ÷ 16
        round = Int32(0)
        gapCount = Int32(0)
        temp = UInt32(0)
        start = offsets[index]
        stop = start + lengths[index]
        for i in start:(stop - 1)
            base = reads[i + 1]
            if base < 0x04
                temp += UInt32(base) << (((Int32(15) - round) * Int32(2)) & 0x1f)
                round += Int32(1)
                if round == 16
                    compressed[mark + 1] = temp
                    temp = UInt32(0)
                    round = Int32(0)
                    mark += 1
                end
            else
                gapCount += Int32(1)
            end
        end
        compressed[mark + 1] = temp
        gaps[index] = gapCount
    end
    return nothing
end

@inline shiftin(b::NTuple{W, Int32}, v::Int32) where {W} = (Base.tail(b)..., v)

@inline function create_index_kernel(index, ::Val{W}, reads, lengths, offsets, indexs, words,
                                     magicBase) where {W}
    @inbounds begin
        start = offsets[index] % Int32
        stop = start + lengths[index]
        magic0 = magic1 = magic2 = magic3 = Int32(0)
        bases = ntuple(_ -> Int32(4), Val(W))
        wordCount = 0
        for i in start:(stop - Int32(1))
            bases = shiftin(bases, Int32(reads[i + 1]))
            b = bases[W]
            if b == 0
                magic0 += Int32(1)
            elseif b == 1
                magic1 += Int32(1)
            elseif b == 2
                magic2 += Int32(1)
            elseif b == 3
                magic3 += Int32(1)
            end
            indexValue = UInt16(0)
            flag = Int32(0)
            for j in 1:W
                indexValue += ((bases[j] & Int32(3)) << ((W - j) * 2)) % UInt16
                flag += max(bases[j] - Int32(3), Int32(0))
            end
            indexs[i + 1] = flag != 0 ? 0xffff : indexValue
            wordCount += flag != 0 ? 0 : 1
        end
        words[index] = wordCount
        magicBase[(index - 1) * 4 + 1] = magic0
        magicBase[(index - 1) * 4 + 2] = magic1
        magicBase[(index - 1) * 4 + 3] = magic2
        magicBase[(index - 1) * 4 + 4] = magic3
    end
    return nothing
end

@inline function create_cutoff_kernel(index, threshold::Float32, wordLength::Int32, lengths, wordCutoff)
    @inbounds len = lengths[index]
    required = len - wordLength + Int32(1)
    cutoff = unsafe_trunc(Int32, ceil(Float32(len) * (1.0f0 - threshold) * Float32(wordLength)))
    @inbounds wordCutoff[index] = required - cutoff
    return nothing
end

@inline function merge_index_kernel(index, offsets, indexs, orders, words)
    @inbounds begin
        start = offsets[index] % Int32
        stop = start + words[index] % Int32
        basePrevious = indexs[start + 1]
        count = UInt16(1)
        for i in (start + Int32(1)):(stop - Int32(1))
            baseNow = indexs[i + 1]
            if baseNow == basePrevious
                count += UInt16(1)
                orders[i] = 0x0000
            else
                basePrevious = baseNow
                orders[i] = count
                count = UInt16(1)
            end
        end
        orders[stop] = count
    end
    return nothing
end

@inline function update_representative_kernel(_, cluster, representative, counter, readsCount::Int32)
    @inbounds begin
        r = representative[1] + Int32(1)
        while r < readsCount
            if cluster[r + 1] < 0
                cluster[r + 1] = r
                break
            end
            r += Int32(1)
        end
        representative[1] = r
        counter[1] = Int32(0)    # reset the compaction counter for this round
    end
    return nothing
end

# kernel_makeTable / kernel_cleanTable: one work item per word of the
# representative instead of 128*128 grid-stride threads.
@inline function make_table_kernel(i, start::Int32, indexs, orders, table, clean::Bool)
    k = start + (i - 1) % Int32 + Int32(1)
    @inbounds order = orders[k]
    if order != 0
        @inbounds table[indexs[k] + 1] = clean ? 0x0000 : order
    end
    return nothing
end

@inline function magic_kernel(index, threshold::Float32, lengths, magicBase, cluster, representative::Int32)
    @inbounds begin
        cluster[index] >= 0 && return nothing
        o1 = representative * Int32(4)
        o2 = (index - 1) * 4
        magic = min(magicBase[o1 + 1], magicBase[o2 + 1]) + min(magicBase[o1 + 2], magicBase[o2 + 2]) +
                min(magicBase[o1 + 3], magicBase[o2 + 3]) + min(magicBase[o1 + 4], magicBase[o2 + 4])
        len = lengths[index]
        minLength = unsafe_trunc(Int32, ceil(Float32(len) * threshold))
        if magic > minLength
            cluster[index] = Int32(-2)
        end
    end
    return nothing
end

struct ZeroTemplate <: AbstractVector{Int32} end
Base.size(::ZeroTemplate) = (128,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = Int32(0)

# kernel_filter: one 128-work-item group per read, as in CUDA.
@inline function filter_kernel(i, offsets, indexs, orders, words, wordCutoff, cluster, table, tmpl)
    result = shared_inline(tmpl)   # contains a barrier: called before the (group-uniform) returns
    g = (i - 1) % Int32
    gid = g >> 7
    lid = g & Int32(127)
    @inbounds begin
        cluster[gid + 1] != -2 && return nothing
        result[lid + 1] = Int32(0)
        start = offsets[gid + 1] % Int32
        stop = start + words[gid + 1] % Int32
        k = lid + start
        while k < stop
            result[lid + 1] += Int32(min(table[indexs[k + 1] + 1], orders[k + 1]))
            k += Int32(128)
        end
        JACC.sync_workgroup()
        if lid == 0
            for j in 2:128
                result[1] += result[j]
            end
            cluster[gid + 1] = result[1] > wordCutoff[gid + 1] ? Int32(-3) : Int32(-1)
        end
    end
    return nothing
end

# One DP column of 16 query bases against one target base (the 16-step inner loop).
@inline function colstep(P::NTuple{17, Int32}, c0::Int32, queryPack::UInt32, targetBase::UInt32)
    c_0 = c0
    Base.Cartesian.@nexprs 16 m -> begin
        qb_m = (queryPack >> (32 - 2 * m)) & 0x3
        c_m = max(max(P[m] + Int32(qb_m == targetBase), c_{m - 1}), P[m + 1])
    end
    return Base.Cartesian.@ntuple 17 m -> c_{m - 1}
end

# t[k + 1] without a dynamic tuple index (which would put the columns in local memory)
@inline function pick(t::NTuple{17, Int32}, k::Int32)
    v = t[1]
    Base.Cartesian.@nexprs 16 m -> (v = ifelse(k == Int32(m), t[m + 1], v))
    return v
end

@inline rowidx(k, q, n) = k * n + q + Int32(1)

# One "big loop" of kernel_align over the whole target for 16 query bases:
# reads rowIn, writes rowOut. Returns the final score, or -1 if not finished.
# setcol0: only CUDA's first big loop sets columnPrevious[0] per target word.
Base.@propagate_inbounds function big_loop(rowIn, rowOut, setcol0::Bool, q::Int32, n::Int32,
        compressed, queryPack::UInt32, targetOffset::Int32, target32Length::Int32,
        targetLength::Int32, isLast::Bool, queryLength::Int32)
    P = ntuple(_ -> Int32(0), Val(17))   # columnPrevious
    N = P                                # columnNow
    ti = Int32(0)
    for j in Int32(0):(target32Length - Int32(1))
        if setcol0
            P = Base.setindex(P, Int32(rowIn[rowidx(ti, q, n)]), 1)
        end
        targetPack = compressed[targetOffset + j + Int32(1)]
        for kk in Int32(0):Int32(7)
            k = Int32(30) - Int32(4) * kk
            N = colstep(P, Int32(rowIn[rowidx(ti + Int32(1), q, n)]), queryPack, (targetPack >> k) & 0x3)
            ti += Int32(1)
            rowOut[rowidx(ti, q, n)] = N[17] % Int16
            if ti == targetLength
                isLast && return pick(N, queryLength % Int32(16))
                break
            end
            k -= Int32(2)
            P = colstep(N, Int32(rowIn[rowidx(ti + Int32(1), q, n)]), queryPack, (targetPack >> k) & 0x3)
            ti += Int32(1)
            rowOut[rowidx(ti, q, n)] = P[17] % Int16
            if ti == targetLength
                isLast && return pick(P, queryLength % Int32(16))
                break
            end
        end
    end
    return Int32(-1)
end

# Reads that passed the filter (cluster == -3), compacted into a list (any
# order) so that kernel_align's work items and their scratch rows are dense.
@inline function compact_kernel(i, cluster, list, counter)
    @inbounds if cluster[i] == -3
        old = (JACC.@atomic :monotonic counter[1] += Int32(1)) - Int32(1)
        list[old + 1] = (i - 1) % Int32
    end
    return nothing
end

# kernel_align over the compacted list: rowNow/rowPrevious (per-thread local
# arrays in CUDA) are global scratch interleaved by list slot, zeroed over the
# range the item uses.
@inline function align_kernel(p, threshold::Float32, lengths, offsets, compressed, gaps,
                              representative::Int32, cluster, rowA, rowB, n::Int32, list, counter)
    @inbounds begin
        q = (p - 1) % Int32            # slot in the compacted list and in the scratch rows
        q >= counter[1] && return nothing
        query = list[p]
        index = query + Int32(1)
        target = representative
        minLength = unsafe_trunc(Int32, ceil(Float32(lengths[index]) * threshold))
        targetLength = lengths[target + 1] - gaps[target + 1]
        queryLength = lengths[query + 1] - gaps[query + 1]
        target32Length = targetLength ÷ Int32(16) + Int32(1)
        query32Length = queryLength ÷ Int32(16) + Int32(1)
        targetOffset = (offsets[target + 1] ÷ 16) % Int32
        queryOffset = (offsets[query + 1] ÷ 16) % Int32
        # = {0} initialisation; indices above 16*target32Length are never touched
        for k in Int32(0):min(Int32(ROW - 1), Int32(16) * target32Length + Int32(1))
            rowA[rowidx(k, q, n)] = Int16(0)
            rowB[rowidx(k, q, n)] = Int16(0)
        end
        # (shift/jstart/jend of the original are computed but unused: omitted)
        i = Int32(0)
        while i < query32Length
            # first big loop: rowPrevious (A) -> rowNow (B)
            s = big_loop(rowA, rowB, true, q, n, compressed, compressed[queryOffset + i + Int32(1)],
                         targetOffset, target32Length, targetLength, i == query32Length - Int32(1),
                         queryLength)
            if s >= 0
                cluster[index] = s >= minLength ? target : Int32(-1)
                return nothing
            end
            i += Int32(1)
            # second big loop: rowNow (B) -> rowPrevious (A)
            s = big_loop(rowB, rowA, false, q, n, compressed, compressed[queryOffset + i + Int32(1)],
                         targetOffset, target32Length, targetLength, i == query32Length - Int32(1),
                         queryLength)
            if s >= 0
                cluster[index] = s >= minLength ? target : Int32(-1)
                return nothing
            end
            i += Int32(1)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Host

# libstdc++ std::sort (introsort, median-of-3, final insertion sort), 1-based;
# from src/gsplat3d-jacc
function cpp_sort!(v, lt)
    n = length(v)
    n > 1 || return v
    ok = introsort_loop!(v, 1, n + 1, 2 * (64 - leading_zeros(n) - 1), lt)
    # shortcut: no heap-sort fallback when the depth limit runs out; fail instead
    ok || error("cpp_sort!: introsort depth limit reached (heap-sort fallback not implemented)")
    if n > 16
        insertion_sort!(v, 1, 17, lt)
        for i in 17:n
            unguarded_linear_insert!(v, i, lt)
        end
    else
        insertion_sort!(v, 1, n + 1, lt)
    end
    return v
end

function introsort_loop!(v, first, last, depth_limit, lt)
    while last - first > 16
        depth_limit == 0 && return false
        depth_limit -= 1
        mid = first + (last - first) ÷ 2
        a, b, c = first + 1, mid, last - 1
        if lt(v[a], v[b])
            m = lt(v[b], v[c]) ? b : lt(v[a], v[c]) ? c : a
        else
            m = lt(v[a], v[c]) ? a : lt(v[b], v[c]) ? c : b
        end
        v[first], v[m] = v[m], v[first]
        lo, hi = first + 1, last
        while true
            while lt(v[lo], v[first]); lo += 1; end
            hi -= 1
            while lt(v[first], v[hi]); hi -= 1; end
            lo < hi || break
            v[lo], v[hi] = v[hi], v[lo]
            lo += 1
        end
        introsort_loop!(v, lo, last, depth_limit, lt) || return false
        last = lo
    end
    return true
end

function unguarded_linear_insert!(v, last, lt)
    val = v[last]
    nxt = last - 1
    while lt(val, v[nxt])
        v[last] = v[nxt]
        last = nxt
        nxt -= 1
    end
    v[last] = val
end

function insertion_sort!(v, first, last, lt)
    for i in first+1:last-1
        if lt(v[i], v[first])
            val = v[i]
            copyto!(v, first + 1, v, first, i - first)
            v[first] = val
        else
            unguarded_linear_insert!(v, i, lt)
        end
    end
end

function print_usage()
    println("Check the input please.")
    println("a.out i inputFile t threshold")
    exit(0)
end

function check_option(args)
    length(args) % 2 != 0 && print_usage()
    inputFile = "testData.fasta"
    outputFile = "result.fasta"
    threshold = 0.95f0
    for i in 1:2:length(args)
        c = isempty(args[i]) ? '\0' : args[i][1]
        if c == 'i'
            inputFile = args[i + 1]
        elseif c == 'o'
            outputFile = args[i + 1]
        elseif c == 't'
            threshold = Float32(something(tryparse(Float64, args[i + 1]), 0.0))
        else
            print_usage()
        end
    end
    if threshold < 0.8f0 || threshold >= 1
        println("Threshold out of range.")
        exit(0)
    end
    temp = unsafe_trunc(Int32, (threshold * 100.0f0 - 80.0f0) / 5.0f0)
    wordLength = Int32(temp + 4)   # cases 0..3 -> 4..7
    println("input:\t", inputFile)
    println("output:\t", outputFile)
    @printf("threshold:\t%g\n", threshold)
    println("word length:\t", wordLength)
    return inputFile, outputFile, threshold, wordLength
end

# returns (names, datas) sorted as std::sort by descending length, or nothing
function read_file(inputFile)
    if !isfile(inputFile)
        @printf("Failed to open file %s. Exit\n", inputFile)
        return nothing
    end
    names = String[]
    datas = String[]
    open(inputFile) do f
        name = readline(f)
        data = IOBuffer()
        for line in eachline(f)
            if !isempty(line) && line[1] == '>'
                push!(names, name); push!(datas, String(take!(data)))
                name = line
                continue
            end
            print(data, line)
        end
        push!(names, name); push!(datas, String(take!(data)))
    end
    lens = sizeof.(datas)
    perm = collect(1:length(datas))
    cpp_sort!(perm, (a, b) -> lens[a] > lens[b])
    println("reads count:\t", length(perm))
    return names[perm], datas[perm]
end

function device_run(h_lengths::Vector{Int32}, h_offsets::Vector{Int64}, h_reads::Vector{UInt8},
                    threshold::Float32, wordLength::Int32)
    readsCount = length(h_lengths)
    n32 = Int32(readsCount)
    total_length = h_offsets[end]
    h_offsets = copy(h_offsets)

    d_lengths = JACC.array(h_lengths)
    d_offsets = JACC.array(h_offsets)
    d_reads = JACC.array(h_reads)
    JACC.parallel_for(range = Int(total_length), f = base_to_number_kernel, args = (d_reads,),
                      sync = false, shmem_size = 0)

    d_compressed = JACC.array(UInt32, Int(total_length ÷ 16))
    d_gaps = JACC.array(Int32, readsCount)
    JACC.parallel_for(range = readsCount, f = compress_data_kernel,
                      args = (d_lengths, d_offsets, d_reads, d_compressed, d_gaps),
                      threads = 128, sync = false, shmem_size = 0)

    h_indexs = Vector{UInt16}(undef, total_length)
    h_words = Vector{Int64}(undef, readsCount)
    d_indexs = JACC.array(UInt16, Int(total_length))
    d_orders = JACC.array(UInt16, Int(total_length))
    d_words = JACC.array(Int64, readsCount)
    d_magicBase = JACC.array(Int32, readsCount * 4)
    JACC.parallel_for(range = readsCount, f = create_index_kernel,
                      args = (Val(Int(wordLength)), d_reads, d_lengths, d_offsets, d_indexs, d_words, d_magicBase),
                      threads = 128, sync = false, shmem_size = 0)

    d_wordCutoff = JACC.array(Int32, readsCount)
    JACC.parallel_for(range = readsCount, f = create_cutoff_kernel,
                      args = (threshold, wordLength, d_lengths, d_wordCutoff), sync = false, shmem_size = 0)

    copyto!(h_indexs, d_indexs)
    copyto!(h_offsets, d_offsets)
    copyto!(h_words, d_words)
    for i in 1:readsCount
        start = h_offsets[i] % Int32
        len = h_words[i] % Int32
        sort!(view(h_indexs, (start + 1):(start + len)))
    end
    copyto!(d_indexs, h_indexs)

    JACC.parallel_for(range = readsCount, f = merge_index_kernel,
                      args = (d_offsets, d_indexs, d_orders, d_words), threads = 128,
                      sync = false, shmem_size = 0)

    h_cluster = fill(Int32(-1), readsCount)
    d_cluster = JACC.array(h_cluster)
    d_table = JACC.zeros(UInt16, 65536)
    # per-item rowNow/rowPrevious
    d_rowA = JACC.array(Int16, ROW * readsCount)
    d_rowB = JACC.array(Int16, ROW * readsCount)
    d_r = JACC.array(Int32, 1)
    d_counter = JACC.array(Int32, 1)
    d_list = JACC.array(Int32, readsCount)
    h_r = Int32[-1]

    while h_r[1] < readsCount
        # updateRepresentative (CUDA allocates its 1-int buffer each time)
        copyto!(d_r, h_r)
        JACC.parallel_for(range = 1, f = update_representative_kernel, args = (d_cluster, d_r, d_counter, n32),
                          sync = false, shmem_size = 0)
        copyto!(h_r, d_r)
        r = h_r[1]
        r >= readsCount - 1 && break

        start = h_offsets[r + 1] % Int32
        nw = Int(h_words[r + 1])
        nw > 0 && JACC.parallel_for(range = nw, f = make_table_kernel,
                                    args = (start, d_indexs, d_orders, d_table, false),
                                    sync = false, shmem_size = 0)
        JACC.parallel_for(range = readsCount, f = magic_kernel,
                          args = (threshold, d_lengths, d_magicBase, d_cluster, r),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = readsCount * 128, f = filter_kernel, threads = 128,
                          args = (d_offsets, d_indexs, d_orders, d_words, d_wordCutoff, d_cluster,
                                  d_table, ZeroTemplate()),
                          sync = false, shmem_size = 4 * 128)
        JACC.parallel_for(range = readsCount, f = compact_kernel, args = (d_cluster, d_list, d_counter),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = readsCount, f = align_kernel, threads = 128,
                          args = (threshold, d_lengths, d_offsets, d_compressed, d_gaps, r, d_cluster,
                                  d_rowA, d_rowB, n32, d_list, d_counter),
                          sync = false, shmem_size = 0)
        nw > 0 && JACC.parallel_for(range = nw, f = make_table_kernel,
                                    args = (start, d_indexs, d_orders, d_table, true),
                                    sync = false, shmem_size = 0)
    end
    copyto!(h_cluster, d_cluster)
    return h_cluster
end

function main(args)
    inputFile, outputFile, threshold, wordLength = check_option(args)
    rd = read_file(inputFile)
    rd === nothing && exit(1)
    names, datas = rd
    readsCount = length(datas)
    h_lengths = Int32[sizeof(d) for d in datas]
    h_offsets = zeros(Int64, readsCount + 1)
    for i in 1:readsCount
        h_offsets[i + 1] = h_offsets[i] + h_lengths[i] ÷ 16 * 16 + 16
    end
    # rows of the alignment must fit the original's short[3000]
    @assert maximum(h_lengths; init = Int32(0)) ÷ 16 * 16 + 18 <= ROW
    total_length = h_offsets[end]
    h_reads = zeros(UInt8, total_length)   # malloc'd in C; the padding is never read
    for i in 1:readsCount
        copyto!(h_reads, h_offsets[i] + 1, codeunits(datas[i]), 1, h_lengths[i])
    end

    # JIT warm-up: the same path on the 64 longest reads (untimed)
    k = min(64, readsCount)
    device_run(h_lengths[1:k], h_offsets[1:(k + 1)], h_reads[1:h_offsets[k + 1]], threshold, wordLength)

    t1 = time_ns()
    h_cluster = device_run(h_lengths, h_offsets, h_reads, threshold, wordLength)
    t2 = time_ns()
    total_time = Float64((t2 - t1) ÷ 1000)
    @printf("Device offload time %f secs \n", total_time / 1.0e6)

    s = 0
    open(outputFile, "w") do f
        for i in 1:readsCount
            if h_cluster[i] == i - 1
                println(f, names[i])
                println(f, datas[i])
                s += 1
            end
        end
    end
    println("cluster count: ", s)
end

main(ARGS)
