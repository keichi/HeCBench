# b+tree: Rodinia B+ tree. Builds the tree on the host from a key file, flattens
# it into knodes, then answers batches of point queries (findK, command 'k')
# and range queries (findRangeK, command 'j') on the device; results go to
# output.txt. Ported from b+tree-omp / b+tree-cuda.
# Usage: julia --project=../jacc-common main.jl file <input> command <commands>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const DEFAULT_ORDER = 256
const KN = DEFAULT_ORDER + 1  # keys/indices per knode
const SIZEOF_KNODE = 4 + 4 * KN + 4 * KN + 4 + 4  # C struct knode, 2068 bytes
const SIZEOF_RECORD = 4

# ---------------- host B+ tree (Amittai Aviram's bpt, insertion only) ----------------
mutable struct BNode
    keys::Vector{Int32}   # order - 1 in C; one extra slot for the C code's read past the end
    pointers::Vector{Any} # BNode children, record values (Int32) in leaves, next leaf at order - 1
    parent::Union{Nothing, BNode}
    is_leaf::Bool
    num_keys::Int
end

make_node(order) = BNode(zeros(Int32, order), Vector{Any}(nothing, order), nothing, false, 0)
function make_leaf(order)
    l = make_node(order)
    l.is_leaf = true
    return l
end

cut(len) = len % 2 == 0 ? len ÷ 2 : len ÷ 2 + 1

function find_leaf(root, key)
    c = root
    c === nothing && return c
    while !c.is_leaf
        i = 0
        while i < c.num_keys
            key >= c.keys[i + 1] ? (i += 1) : break
        end
        c = c.pointers[i + 1]::BNode
    end
    return c
end

function find(root, key)
    c = find_leaf(root, key)
    c === nothing && return nothing
    for i in 0:c.num_keys - 1
        c.keys[i + 1] == key && return c.pointers[i + 1]
    end
    return nothing
end

function get_left_index(parent, left)
    li = 0
    while li <= parent.num_keys && parent.pointers[li + 1] !== left
        li += 1
    end
    return li
end

function insert_into_leaf!(leaf, key, ptr)
    ip = 0
    while ip < leaf.num_keys && leaf.keys[ip + 1] < key
        ip += 1
    end
    for i in leaf.num_keys:-1:ip + 1
        leaf.keys[i + 1] = leaf.keys[i]
        leaf.pointers[i + 1] = leaf.pointers[i]
    end
    leaf.keys[ip + 1] = key
    leaf.pointers[ip + 1] = ptr
    leaf.num_keys += 1
    return leaf
end

function insert_into_leaf_after_splitting(root, leaf, key, ptr, order)
    new_leaf = make_leaf(order)
    temp_keys = zeros(Int32, order)
    temp_pointers = Vector{Any}(nothing, order)
    ii = 0
    while leaf.keys[ii + 1] < key && ii < order - 1
        ii += 1
    end
    j = 0
    for i in 0:leaf.num_keys - 1
        j == ii && (j += 1)
        temp_keys[j + 1] = leaf.keys[i + 1]
        temp_pointers[j + 1] = leaf.pointers[i + 1]
        j += 1
    end
    temp_keys[ii + 1] = key
    temp_pointers[ii + 1] = ptr
    leaf.num_keys = 0
    split = cut(order - 1)
    for i in 0:split - 1
        leaf.pointers[i + 1] = temp_pointers[i + 1]
        leaf.keys[i + 1] = temp_keys[i + 1]
        leaf.num_keys += 1
    end
    j = 0
    for i in split:order - 1
        new_leaf.pointers[j + 1] = temp_pointers[i + 1]
        new_leaf.keys[j + 1] = temp_keys[i + 1]
        new_leaf.num_keys += 1
        j += 1
    end
    new_leaf.pointers[order] = leaf.pointers[order]
    leaf.pointers[order] = new_leaf
    for i in leaf.num_keys:order - 2
        leaf.pointers[i + 1] = nothing
    end
    for i in new_leaf.num_keys:order - 2
        new_leaf.pointers[i + 1] = nothing
    end
    new_leaf.parent = leaf.parent
    return insert_into_parent(root, leaf, new_leaf.keys[1], new_leaf, order)
end

function insert_into_node!(n, left_index, key, right)
    for i in n.num_keys:-1:left_index + 1
        n.pointers[i + 2] = n.pointers[i + 1]
        n.keys[i + 1] = n.keys[i]
    end
    n.pointers[left_index + 2] = right
    n.keys[left_index + 1] = key
    n.num_keys += 1
end

function insert_into_node_after_splitting(root, old_node, left_index, key, right, order)
    temp_pointers = Vector{Any}(nothing, order + 1)
    temp_keys = zeros(Int32, order)
    j = 0
    for i in 0:old_node.num_keys
        j == left_index + 1 && (j += 1)
        temp_pointers[j + 1] = old_node.pointers[i + 1]
        j += 1
    end
    j = 0
    for i in 0:old_node.num_keys - 1
        j == left_index && (j += 1)
        temp_keys[j + 1] = old_node.keys[i + 1]
        j += 1
    end
    temp_pointers[left_index + 2] = right
    temp_keys[left_index + 1] = key
    split = cut(order)
    new_node = make_node(order)
    old_node.num_keys = 0
    i = 0
    while i < split - 1
        old_node.pointers[i + 1] = temp_pointers[i + 1]
        old_node.keys[i + 1] = temp_keys[i + 1]
        old_node.num_keys += 1
        i += 1
    end
    old_node.pointers[i + 1] = temp_pointers[i + 1]
    k_prime = temp_keys[split]
    i += 1
    j = 0
    while i < order
        new_node.pointers[j + 1] = temp_pointers[i + 1]
        new_node.keys[j + 1] = temp_keys[i + 1]
        new_node.num_keys += 1
        i += 1
        j += 1
    end
    new_node.pointers[j + 1] = temp_pointers[i + 1]
    new_node.parent = old_node.parent
    for c in 0:new_node.num_keys
        (new_node.pointers[c + 1]::BNode).parent = new_node
    end
    return insert_into_parent(root, old_node, k_prime, new_node, order)
end

function insert_into_parent(root, left, key, right, order)
    parent = left.parent
    parent === nothing && return insert_into_new_root(left, key, right, order)
    left_index = get_left_index(parent, left)
    if parent.num_keys < order - 1
        insert_into_node!(parent, left_index, key, right)
        return root
    end
    return insert_into_node_after_splitting(root, parent, left_index, key, right, order)
end

function insert_into_new_root(left, key, right, order)
    root = make_node(order)
    root.keys[1] = key
    root.pointers[1] = left
    root.pointers[2] = right
    root.num_keys += 1
    left.parent = root
    right.parent = root
    return root
end

function insert(root, key::Int32, value::Int32, order)
    find(root, key) !== nothing && return root
    if root === nothing
        root = make_leaf(order)
        root.keys[1] = key
        root.pointers[1] = value
        root.num_keys += 1
        return root
    end
    leaf = find_leaf(root, key)
    if leaf.num_keys < order - 1
        insert_into_leaf!(leaf, key, value)
        return root
    end
    return insert_into_leaf_after_splitting(root, leaf, key, value, order)
end

function height(root)
    h = 0
    c = root
    while !c.is_leaf
        c = c.pointers[1]::BNode
        h += 1
    end
    return h
end

# Flatten into knodes (struct of arrays: keys and indices, KN per knode).
# Slots the C code leaves unset are zero (malloc of a fresh mmap'd block).
function transform_to_cuda(root, order, size)
    t0 = time_ns()
    krecords = zeros(Int32, size)
    kkeys = Int32[]
    kidx = Int32[]
    queue = BNode[root]
    qhead = 1
    nodeindex = 1
    recordindex = 0
    queueindex = 0
    while qhead <= length(queue)
        n = queue[qhead]
        qhead += 1
        append!(kkeys, zeros(Int32, KN))
        append!(kidx, zeros(Int32, KN))
        b = queueindex * KN
        queueindex += 1
        num_keys = n.num_keys + 2
        kkeys[b + 1] = typemin(Int32)
        kkeys[b + num_keys] = typemax(Int32)
        for i in num_keys:order - 1
            kkeys[b + i + 1] = typemax(Int32)
        end
        if !n.is_leaf
            kidx[b + 1] = nodeindex
            nodeindex += 1
            i = 1
            while i < num_keys - 1
                kkeys[b + i + 1] = n.keys[i]
                push!(queue, n.pointers[i]::BNode)
                kidx[b + i + 1] = nodeindex
                nodeindex += 1
                i += 1
            end
            push!(queue, n.pointers[i]::BNode)
        else
            kidx[b + 1] = 0
            for i in 1:num_keys - 2
                kkeys[b + i + 1] = n.keys[i]
                krecords[recordindex + 1] = n.pointers[i]::Int32
                kidx[b + i + 1] = recordindex
                recordindex += 1
            end
        end
        kidx[b + num_keys] = queueindex
    end
    mem_used = size * SIZEOF_RECORD + nodeindex * SIZEOF_KNODE
    @printf("Tree transformation took %f (s)\n", (time_ns() - t0) * 1e-9)
    return krecords, kkeys, kidx, mem_used, nodeindex
end

# ---------------- device kernels: one block of `order` lanes per query ----------------
@inline function findK(g, height::Int32, kkeys, kidx, knodes_elem::Int32, records,
                       currKnode, offset, keys, ans, nthreads::Int32)
    o = Int32(1)
    t = (g - 1) % Int32
    bid = t ÷ nthreads + o
    thid = t % nthreads
    @inbounds for _ in o:height
        c = currKnode[bid] % Int32
        if kkeys[c * KN + thid + o] <= keys[bid] && kkeys[c * KN + thid + Int32(2)] > keys[bid]
            off = offset[bid] % Int32
            if kidx[off * KN + thid + o] < knodes_elem
                offset[bid] = kidx[off * KN + thid + o]
            end
        end
        JACC.sync_workgroup()
        if thid == 0
            currKnode[bid] = offset[bid]
        end
        JACC.sync_workgroup()
    end
    @inbounds begin
        c = currKnode[bid] % Int32
        if kkeys[c * KN + thid + o] == keys[bid]
            ans[bid] = records[kidx[c * KN + thid + o] + o]
        end
    end
    return nothing
end

@inline function findRangeK(g, height::Int32, kkeys, kidx, knodes_elem::Int32,
                            currKnode, offset, lastKnode, offset_2, start, stop,
                            recstart, reclen, nthreads::Int32)
    o = Int32(1)
    t = (g - 1) % Int32
    bid = t ÷ nthreads + o
    thid = t % nthreads
    @inbounds for _ in o:height
        c = currKnode[bid] % Int32
        if kkeys[c * KN + thid + o] <= start[bid] && kkeys[c * KN + thid + Int32(2)] > start[bid]
            if kidx[c * KN + thid + o] < knodes_elem
                offset[bid] = kidx[c * KN + thid + o]
            end
        end
        l = lastKnode[bid] % Int32
        if kkeys[l * KN + thid + o] <= stop[bid] && kkeys[l * KN + thid + Int32(2)] > stop[bid]
            if kidx[l * KN + thid + o] < knodes_elem
                offset_2[bid] = kidx[l * KN + thid + o]
            end
        end
        JACC.sync_workgroup()
        if thid == 0
            currKnode[bid] = offset[bid]
            lastKnode[bid] = offset_2[bid]
        end
        JACC.sync_workgroup()
    end
    @inbounds begin
        c = currKnode[bid] % Int32
        if kkeys[c * KN + thid + o] == start[bid]
            recstart[bid] = kidx[c * KN + thid + o]
        end
    end
    JACC.sync_workgroup()
    @inbounds begin
        l = lastKnode[bid] % Int32
        if kkeys[l * KN + thid + o] == stop[bid]
            reclen[bid] = kidx[l * KN + thid + o] - recstart[bid] + o
        end
    end
    return nothing
end

function kernel_wrapper(records, kkeys, kidx, knodes_elem, order, maxheight, count,
                        currKnode, offset, keys, ans)
    tpb = order < 256 ? order : 256
    @printf("# of blocks = %d, # of threads/block = %d (ensure that device can handle)\n", count, tpb)
    d_records = JACC.array(records)
    d_keys_k = JACC.array(kkeys)
    d_idx_k = JACC.array(kidx)
    d_curr = JACC.array(currKnode)
    d_off = JACC.array(offset)
    d_keys = JACC.array(keys)
    d_ans = JACC.array(ans)
    run() = JACC.parallel_for(range = count * tpb, f = findK,
        args = (Int32(maxheight), d_keys_k, d_idx_k, Int32(knodes_elem), d_records,
                d_curr, d_off, d_keys, d_ans, Int32(tpb)), sync = false, shmem_size = 0, threads = tpb)
    # JIT warm-up (CUDA's timed launch is cold), then restore the in/out state
    run()
    JACC.synchronize()
    copyto!(d_curr, currKnode); copyto!(d_off, offset); copyto!(d_ans, ans)
    t = elapsed_ns(run)
    @printf("Kernel execution time: %f (us)\n", t * 1e-3)
    copyto!(ans, d_ans)
end

function kernel2_wrapper(kkeys, kidx, knodes_elem, order, maxheight, count, currKnode, offset,
                         lastKnode, offset_2, start, stop, recstart, reclength)
    tpb = order < 256 ? order : 256
    @printf("# of blocks = %d, # of threads/block = %d (ensure that device can handle)\n", count, tpb)
    d_keys_k = JACC.array(kkeys)
    d_idx_k = JACC.array(kidx)
    d_curr = JACC.array(currKnode)
    d_off = JACC.array(offset)
    d_last = JACC.array(lastKnode)
    d_off2 = JACC.array(offset_2)
    d_start = JACC.array(start)
    d_end = JACC.array(stop)
    d_rs = JACC.array(recstart)
    d_rl = JACC.array(reclength)
    run() = JACC.parallel_for(range = count * tpb, f = findRangeK,
        args = (Int32(maxheight), d_keys_k, d_idx_k, Int32(knodes_elem), d_curr, d_off, d_last,
                d_off2, d_start, d_end, d_rs, d_rl, Int32(tpb)), sync = false, shmem_size = 0, threads = tpb)
    run()
    JACC.synchronize()
    copyto!(d_curr, currKnode); copyto!(d_off, offset); copyto!(d_last, lastKnode)
    copyto!(d_off2, offset_2); copyto!(d_rs, recstart); copyto!(d_rl, reclength)
    t = elapsed_ns(run)
    @printf("Kernel execution time: %f (us)\n", t * 1e-3)
    copyto!(recstart, d_rs)
    copyto!(reclength, d_rl)
end

# sscanf(p, "%d"): skip whitespace, optional sign, digits
function scan_int(buf, p)
    while p <= length(buf) && buf[p] in (UInt8(' '), UInt8('\n'), UInt8('\t'), UInt8('\r'))
        p += 1
    end
    neg = false
    if p <= length(buf) && buf[p] in (UInt8('-'), UInt8('+'))
        neg = buf[p] == UInt8('-')
        p += 1
    end
    v = 0
    while p <= length(buf) && UInt8('0') <= buf[p] <= UInt8('9')
        v = 10v + (buf[p] - UInt8('0'))
        p += 1
    end
    return Int32(neg ? -v : v)
end

# the C code's "skip to the next blank" loop
skip_token(buf, p) = (while p <= length(buf) && buf[p] != 32 && buf[p] != UInt8('\n'); p += 1; end; p)

rand_key(g, size) = unsafe_trunc(Int32, Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX) * Float32(size))

function main(args)
    @printf("WG size of kernel 1 & 2  = %d \n", DEFAULT_ORDER)
    @printf("Selecting device %d\n", 0)
    input_file = nothing
    command_file = nothing
    cur = 1
    while cur <= length(args)
        if args[cur] == "file"
            cur + 1 <= length(args) || (println("ERROR: Missing value to -file parameter"); exit(255))
            input_file = args[cur + 1]
            cur += 1
        elseif args[cur] == "command"
            cur + 1 <= length(args) || (println("ERROR: Missing value to command parameter"); exit(255))
            command_file = args[cur + 1]
            cur += 1
        end
        cur += 1
    end
    if input_file === nothing || command_file === nothing
        println("Usage: ./b+tree file input_file command command_list")
    end
    @printf("Input File: %s \n", something(input_file, "(null)"))
    @printf("Command File: %s \n", something(command_file, "(null)"))
    isfile(something(command_file, "")) || (print(stderr, "Command File error"); exit(1))
    buf = read(command_file)
    println("Command Buffer: ")
    print(String(copy(buf)))

    output = "output.txt"
    open(output, "w") do f
        print(f, "******starting******\n")
    end

    order = DEFAULT_ORDER
    root = nothing
    if input_file === nothing
        println("ERROR: Argument -file missing")
        return
    end
    @printf("Getting input from file %s...\n", input_file)
    lines = split(read(input_file, String))
    size = parse(Int, lines[1])
    for s in @view lines[2:end]
        v = parse(Int32, s)
        root = insert(root, v, v, order)
    end

    println("Transforming data to a GPU suitable structure...")
    krecords, kkeys, kidx, mem_used, nodeindex = transform_to_cuda(root, order, size)
    maxheight = height(root)
    rootLoc = size * SIZEOF_RECORD

    p = 1
    println("Waiting for command")
    print("> ")
    while p <= length(buf)
        instruction = Char(buf[p])
        p += 1
        if instruction == 'k'
            count = scan_int(buf, p)
            p = skip_token(buf, p)
            @printf("\n ******command: k count=%d \n", count)
            if count > 65535
                println("ERROR: Number of requested querries should be 65,535 at most. (limited by # of GPU thread blocks)")
                exit(0)
            end
            records_elem = rootLoc ÷ SIZEOF_RECORD
            @printf("records_elem=%d, records_unit_mem=%d, records_mem=%d\n", records_elem, SIZEOF_RECORD, rootLoc)
            knodes_elem = (mem_used - rootLoc) ÷ SIZEOF_KNODE
            knodes_mem = mem_used - rootLoc
            @printf("knodes_elem=%d, knodes_unit_mem=%d, knodes_mem=%d\n", knodes_elem, SIZEOF_KNODE, knodes_mem % Int32)
            currKnode = zeros(Int64, count)
            offset = zeros(Int64, count)
            g = CRand(123)
            keys = Int32[rand_key(g, size) for _ in 1:count]
            ans = fill(Int32(-1), count)
            kernel_wrapper(krecords, kkeys, kidx, knodes_elem, order, maxheight, count,
                           currKnode, offset, keys, ans)
            open(output, "a") do f
                @printf(f, "\n ******command: k count=%d \n", count)
                for i in 1:count
                    @printf(f, "%d    %d\n", i - 1, ans[i])
                end
                print(f, " \n")
            end
        elseif instruction == 'j'
            count = scan_int(buf, p)
            p = skip_token(buf, p)
            rSize = scan_int(buf, p)  # p has not moved: reads count again, as in the original
            p = skip_token(buf, p)
            @printf("\n******command: j count=%d, rSize=%d \n", count, rSize)
            if rSize > size || rSize < 0
                @printf("Search range size is larger than data set size %d.\n", size)
                exit(0)
            end
            knodes_elem = (mem_used - rootLoc) ÷ SIZEOF_KNODE
            knodes_mem = mem_used - rootLoc
            @printf("knodes_elem=%d, knodes_unit_mem=%d, knodes_mem=%d\n", knodes_elem, SIZEOF_KNODE, knodes_mem % Int32)
            currKnode = zeros(Int64, count)
            offset = zeros(Int64, count)
            lastKnode = zeros(Int64, count)
            offset_2 = zeros(Int64, count)
            start = zeros(Int32, count)
            stop = zeros(Int32, count)
            g = CRand(123)
            for i in 1:count
                start[i] = rand_key(g, size)
                stop[i] = start[i] + rSize
                if stop[i] >= size
                    start[i] = start[i] - (stop[i] - size)
                    stop[i] = size - 1
                end
            end
            recstart = zeros(Int32, count)
            reclength = zeros(Int32, count)
            kernel2_wrapper(kkeys, kidx, knodes_elem, order, maxheight, count, currKnode, offset,
                            lastKnode, offset_2, start, stop, recstart, reclength)
            open(output, "a") do f
                @printf(f, "\n******command: j count=%d, rSize=%d \n", count, rSize)
                for i in 1:count
                    @printf(f, "%d    %d    %d\n", i - 1, recstart[i], reclength[i])
                end
                print(f, " \n")
            end
        elseif instruction == 'q'
            exit(0)
        elseif instruction in ('i', 'f', 'p', 'd', 'x', 'l', 't', 'v', 'r')
            # interactive commands that read stdin: not part of the benchmark
            println(stderr, "command '$instruction' (interactive, reads stdin) is not ported")
            exit(1)
        end
        print("> ")
    end
    print("\n")
end

main(ARGS)
