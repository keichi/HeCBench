# snicit: sparse DNN inference (SNICIT, "beyond" networks) that clusters the
# batch's rows around seed rows after a convergence layer and propagates only
# the non-empty deltas. Ported from snicit-cuda.
# Usage: julia -t auto --project=../jacc-common main.jl [-k A|B|C|D] [-p DATA_ROOT]
#        [-n num_input] [-b batch_size] [-t threshold]
# CUDA's managed arrays the host reads (y_star_row, ne_record, rowsY) are
# device arrays copied to and from the host at the same points.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BLK = 1024
const SHN = 1040  # floats of shared memory per block (largest use + a count slot)
const CNT = SHN   # count slot for __syncthreads_count

@inline clamp01(x::Float32) = min(1.0f0, max(0.0f0, x))

@inline function blockpos(gi, bdx::Int32, nthreads::Int32)
    g = Int32(gi - 1)
    b, t = divrem(g, nthreads)
    y, x = divrem(t, bdx)
    return b, t, x, y
end

# block (K, 1024/K)
function dense_input(gi, Y0, W, bias, N::Int32, K::Int32, bdy::Int32, Y1)
    sh = shared_inline(SharedZeros{Float32,SHN}())
    b, t, x, y = blockpos(gi, K, K * bdy)
    y == 0 && @inbounds(sh[x + 1] = bias[x + 1])
    JACC.sync_workgroup()
    i = y
    while i < N
        valY = @inbounds Y0[b * N + i + 1]
        if valY != 0
            JACC.@atomic :monotonic sh[x + 1] += valY * @inbounds(W[i * K + x + 1])
        end
        i += bdy
    end
    JACC.sync_workgroup()
    y == 0 && @inbounds(Y1[b * K + x + 1] = clamp01(sh[x + 1]))
    return nothing
end

# block (1024/K, K); rows rowsY[b] (post) or b (pre)
function sparse_hidden(gi, rowsY, Y0, roffW, colsW, valsW, bias, N::Int32, K::Int32, bdx::Int32,
                       post::Bool, Y1)
    sh = shared_inline(SharedZeros{Float32,SHN}())
    b, tid, x, y = blockpos(gi, bdx, bdx * K)
    rid = post ? @inbounds(rowsY[b + 1]) : b
    tid < K && @inbounds(sh[tid + 1] = post ? 0.0f0 : bias[tid + 1])
    JACC.sync_workgroup()
    i = y
    while i < N
        valY = @inbounds Y0[rid * N + i + 1]
        if valY != 0
            k = @inbounds(roffW[i + 1]) + x
            e = @inbounds roffW[i + 2]
            while k < e
                c = @inbounds colsW[k + 1]
                JACC.@atomic :monotonic sh[c + 1] += valY * @inbounds(valsW[k + 1])
                k += bdx
            end
        end
        i += K
    end
    JACC.sync_workgroup()
    if tid < K
        v = @inbounds sh[tid + 1]
        @inbounds Y1[rid * K + tid + 1] = post ? v : clamp01(v)
    end
    return nothing
end

# block (10, 102)
function dense_output(gi, Y0, W, bias, N::Int32, K::Int32, bdy::Int32, Y1)
    sh = shared_inline(SharedZeros{Float32,SHN}())
    b, t, x, y = blockpos(gi, K, K * bdy)
    y == 0 && @inbounds(sh[x + 1] = bias[x + 1])
    JACC.sync_workgroup()
    i = y
    while i < N
        valY = @inbounds Y0[b * N + i + 1]
        if valY != 0
            JACC.@atomic :monotonic sh[x + 1] += valY * @inbounds(W[i * K + x + 1])
        end
        i += bdy
    end
    JACC.sync_workgroup()
    y == 0 && @inbounds(Y1[b * K + x + 1] = sh[x + 1])
    return nothing
end

# one work item per input (CUDA: one block striding with a shared counter)
function check_acc(i, Y, num_classes::Int32, label, cnt)
    argmax = Int32(0)
    tmpmax = -10000.0f0
    for j in Int32(0):num_classes-Int32(1)
        v = @inbounds Y[(i - 1) * num_classes + j + 1]
        if v > tmpmax
            argmax = j
            tmpmax = v
        end
    end
    argmax == @inbounds(label[i]) && JACC.@atomic :monotonic cnt[1] += Int32(1)
    return nothing
end

# one block (1024/seed, seed)
function y_star_gen(gi, Y0, y_star_row, num_input::Int32, neurons::Int32, seed::Int32)
    sh = shared_inline(SharedZeros{Float32,SHN}())
    bdx = Int32(BLK) ÷ seed
    _, tid, x, y = blockpos(gi, bdx, bdx * seed)
    row_idx = y * num_input ÷ seed
    ns = neurons + seed
    x == 0 && @inbounds(sh[ns + y + 1] = Float32(row_idx))
    JACC.sync_workgroup()
    for i in Int32(0):seed-Int32(1)
        if @inbounds(sh[ns + i + 1]) != -1.0f0   # block-uniform
            tid < neurons && @inbounds(sh[tid + 1] = Y0[neurons * unsafe_trunc(Int32, sh[ns + i + 1]) + tid + 1])
            tid < seed && @inbounds(sh[neurons + tid + 1] = 0.0f0)
            JACC.sync_workgroup()
            if @inbounds(sh[ns + y + 1]) != -1.0f0
                j = x
                while j < neurons
                    if abs(@inbounds(Y0[neurons * row_idx + j + 1]) - @inbounds(sh[j + 1])) > 0.03f0
                        JACC.@atomic :monotonic sh[neurons + y + 1] += 1.0f0
                    end
                    j += bdx
                end
            end
            JACC.sync_workgroup()
            if y != i && @inbounds(sh[neurons + y + 1]) < Float32(neurons) * 0.03f0
                @inbounds sh[ns + y + 1] = -1.0f0
            end
            JACC.sync_workgroup()
        end
    end
    tid < seed && @inbounds(y_star_row[tid + 1] = unsafe_trunc(Int32, sh[ns + tid + 1]))
    return nothing
end

# block (1024/cnt, cnt)
function coarse_cluster(gi, Y0, y_star_row, ne_record, y_star_cnt::Int32, lut, neurons::Int32)
    sh = shared_inline(SharedZeros{Float32,SHN}())
    bdx = Int32(BLK) ÷ y_star_cnt
    b, tid, x, y = blockpos(gi, bdx, bdx * y_star_cnt)
    if @inbounds(lut[b + 1]) == -1     # block-uniform
        tid == 0 && @inbounds(ne_record[b + 1] = true)
        return nothing
    end
    tid < neurons && @inbounds(sh[tid + 1] = Y0[b * neurons + tid + 1])
    tid < y_star_cnt && @inbounds(sh[neurons + tid + 1] = 0.0f0)
    tid == 0 && @inbounds(sh[CNT] = 0.0f0)
    JACC.sync_workgroup()
    srow = @inbounds y_star_row[y + 1]
    i = x
    while i < neurons
        if abs(@inbounds(Y0[neurons * srow + i + 1]) - @inbounds(sh[i + 1])) > 0.04f0
            JACC.@atomic :monotonic sh[neurons + y + 1] += 1.0f0
        end
        i += bdx
    end
    JACC.sync_workgroup()
    if tid == 0
        argmin = Int32(-10)
        min_num = Float32(neurons + 1)
        for k in Int32(0):y_star_cnt-Int32(1)
            c = @inbounds sh[neurons + k + 1]
            if min_num > c
                min_num = c
                argmin = @inbounds y_star_row[k + 1]
            end
        end
        @inbounds lut[b + 1] = argmin
    end
    JACC.sync_workgroup()
    argmin = @inbounds lut[b + 1]
    v = 0.0f0
    if tid < neurons
        d = @inbounds(sh[tid + 1]) - @inbounds(Y0[neurons * argmin + tid + 1])
        abs(d) > 0.04f0 && (v = d)
        @inbounds Y0[b * neurons + tid + 1] = v
    end
    v > 0 && JACC.@atomic :monotonic sh[CNT] += 1.0f0
    JACC.sync_workgroup()
    tid == 0 && @inbounds(ne_record[b + 1] = sh[CNT] != 0)
    return nothing
end

# block neurons
function update_post(gi, rowsY, lut, Y0, bias, neurons::Int32, ne_record, Y1)
    sh = shared_inline(SharedZeros{Float32,SHN}())
    b, tid = divrem(Int32(gi - 1), neurons)
    rid = @inbounds rowsY[b + 1]
    bb = @inbounds bias[tid + 1]
    c = @inbounds lut[rid + 1]
    if c == -1     # block-uniform
        @inbounds Y1[rid * neurons + tid + 1] = clamp01(Y0[rid * neurons + tid + 1] + bb)
        tid == 0 && @inbounds(ne_record[rid + 1] = true)
        return nothing
    end
    tid == 0 && @inbounds(sh[1] = 0.0f0)
    JACC.sync_workgroup()
    wy_centroid = @inbounds Y0[neurons * c + tid + 1]
    wdelta_y = @inbounds Y0[neurons * rid + tid + 1]
    true_diff = clamp01(wy_centroid + bb + wdelta_y) - clamp01(wy_centroid + bb)
    val = abs(true_diff) > 0.05 ? true_diff : 0.0f0
    val != 0 && JACC.@atomic :monotonic sh[1] += 1.0f0
    JACC.sync_workgroup()
    @inbounds Y1[rid * neurons + tid + 1] = val
    tid == 0 && @inbounds(ne_record[rid + 1] = sh[1] != 0)
    return nothing
end

# one work item per element: CUDA stages Y0[b]+Y0[lut[b]] in shared memory
# before the write, and row lut[b] (a seed row) is never written.
function recover(gi, Y0, lut, neurons::Int32)
    b, tid = divrem(Int32(gi - 1), neurons)
    c = @inbounds lut[b + 1]
    c == -1 && return nothing
    @inbounds Y0[b * neurons + tid + 1] += Y0[c * neurons + tid + 1]
    return nothing
end

# ---------------------------------------------------------------- host
readfloats(fn) = [parse(Float32, l) for l in eachline(fn)]

function open_or_die(fn, what)
    isfile(fn) || (println("ERROR: open ", what, " file ", fn); exit(1))
    return fn
end

struct Net
    K::Int32
    L::Int32
    input_size::Int32
    is_cifar::Bool
    d_in_w::Any
    d_in_b::Any
    roff::Vector{Any}
    cols::Vector{Any}
    vals::Vector{Any}
    bias::Vector{Any}
    d_out_w::Any
    d_out_b::Any
end

function read_net(wpath, bpath, K, L, is_cifar)
    input_size = is_cifar ? K : 784
    off = is_cifar ? 1 : 2
    d_in_w = d_in_b = nothing
    if !is_cifar
        d_in_w = JACC.array(readfloats(open_or_die(wpath * "l1-dense.tsv", "weight")))
        d_in_b = JACC.array(readfloats(open_or_die(bpath * "l1-dense.tsv", "bias")))
    end
    roff, cols, vals, bias = Any[], Any[], Any[], Any[]
    for l in 0:L-1
        fn = open_or_die(wpath * "l$(l + off)-sparse.tsv", "weight")
        r = zeros(Int32, K + 1)
        c = Int32[]
        v = Float32[]
        for line in eachline(fn)
            tok = split(line, '\t')
            r[parse(Int, tok[1]) + 2] += 1
            push!(c, parse(Int32, tok[2]))
            push!(v, parse(Float32, tok[3]))
        end
        for i in 1:K
            r[i + 1] += r[i]
        end
        push!(roff, JACC.array(r)); push!(cols, JACC.array(c)); push!(vals, JACC.array(v))
        push!(bias, JACC.array(readfloats(open_or_die(bpath * "l$(l + off)-sparse.tsv", "bias"))))
    end
    d_out_w = JACC.array(readfloats(wpath * "l$(L + off)-dense.tsv"))
    d_out_b = JACC.array(readfloats(bpath * "l$(L + off)-dense.tsv"))
    return Net(K, L, input_size, is_cifar, d_in_w, d_in_b, roff, cols, vals, bias, d_out_w, d_out_b)
end

function read_input(input_path, net::Net, num_input)
    Y = zeros(Float32, net.input_size * num_input)
    labels = zeros(Int32, num_input)
    if !net.is_cifar
        fn = input_path * "t10k-images-idx3-ubyte"
        isfile(fn) || (println("ERROR: MNIST input file open failed"); exit(1))
        raw = read(fn)
        for i in 0:9999, r in 0:net.input_size-1
            Y[i * net.input_size + r + 1] = Float32(Float64(raw[16 + i * net.input_size + r + 1]) / 255.0)
        end
        fn = input_path * "t10k-labels-idx1-ubyte"
        isfile(fn) || (println("ERROR: MNIST result file open failed"); exit(1))
        lr = read(fn)
        for i in 0:9999
            labels[i + 1] = lr[8 + i + 1]
        end
    else
        fn = input_path * "cifar-input.txt"
        isfile(fn) || (println("ERROR: CIFAR-10 input file open failed"); exit(1))
        for (p, l) in enumerate(eachline(fn))
            Y[p] = parse(Float32, l)
        end
        fn = input_path * "cifar-label.bin"
        isfile(fn) || (println("ERROR: CIFAR-10 result file open failed"); exit(1))
        lr = read(fn)
        for i in 0:num_input-1
            labels[i + 1] = reinterpret(Int8, lr[i * 3073 + 1])
        end
    end
    return Y, JACC.array(labels)
end

ms(us) = @sprintf("%g", us / 1000.0)
usec(t0) = (time_ns() - t0) ÷ 1000

function infer(net::Net, Y_input, d_label, num_input, batch, seed_size, threshold, out::IO)
    K, L, isz = net.K, net.L, net.input_size
    NC = Int32(10)
    println(out, "inferring......")
    tic = time_ns()
    sparse_duration = 0.0
    post_duration = 0.0
    d_Yin = JACC.zeros(Float32, batch * isz)
    d_Y = [JACC.zeros(Float32, batch * K), JACC.zeros(Float32, batch * K)]
    d_out_whole = JACC.zeros(Float32, num_input * NC)
    d_out = JACC.zeros(Float32, batch * NC)
    d_ystar = JACC.zeros(Int32, seed_size)
    d_lut = JACC.zeros(Int32, batch)   # managed memory, zero on first touch
    d_ne = JACC.zeros(Bool, batch)
    d_rows = JACC.zeros(Int32, batch)
    sh = SHN * 4
    for round in 0:(num_input ÷ batch)-1
        println(out, "[round ", round, "] begins: ")
        if !net.is_cifar
            copyto!(d_Yin, 1, Y_input, round * batch * isz + 1, batch * isz)
            bdy = Int32(1024 ÷ K)
            JACC.parallel_for(range = batch * K * bdy, f = dense_input,
                              args = (d_Yin, net.d_in_w, net.d_in_b, Int32(isz), K, bdy, d_Y[1]),
                              sync = false, threads = Int(K * bdy), shmem_size = sh)
        else
            copyto!(d_Y[1], 1, Y_input, round * batch * isz + 1, batch * isz)
        end
        JACC.synchronize()
        sparse_tic = time_ns()
        pre_tic = time_ns()
        bdx = Int32(1024 ÷ K)
        for l in 0:threshold-1
            JACC.parallel_for(range = batch * bdx * K, f = sparse_hidden,
                              args = (d_rows, d_Y[l % 2 + 1], net.roff[l + 1], net.cols[l + 1], net.vals[l + 1],
                                      net.bias[l + 1], K, K, bdx, false, d_Y[(l + 1) % 2 + 1]),
                              sync = false, threads = Int(bdx * K), shmem_size = sh)
            JACC.synchronize()
            fill!(d_Y[l % 2 + 1], 0.0f0)
        end
        println(out, "[**pre conv**] ", ms(usec(pre_tic)), "ms")
        cluster_tic = time_ns()
        Yc = d_Y[threshold % 2 + 1]
        Yo = d_Y[(threshold + 1) % 2 + 1]
        JACC.parallel_for(range = BLK, f = y_star_gen, args = (Yc, d_ystar, Int32(batch), K, Int32(seed_size)),
                          sync = false, threads = BLK, shmem_size = sh)
        ystar = Array(d_ystar)
        lut = Array(d_lut)
        cnt = 0
        for i in 1:seed_size
            if ystar[i] != -1
                lut[ystar[i] + 1] = -1
                cnt += 1
                ystar[cnt] = ystar[i]
            end
        end
        copyto!(d_ystar, ystar)
        copyto!(d_lut, lut)
        bx = 1024 ÷ cnt
        JACC.parallel_for(range = batch * bx * cnt, f = coarse_cluster,
                          args = (Yc, d_ystar, d_ne, Int32(cnt), d_lut, K),
                          sync = false, threads = bx * cnt, shmem_size = sh)
        ne = Array(d_ne)
        rows = Int32[i - 1 for i in 1:batch if ne[i]]
        ne_rows = length(rows)
        copyto!(d_rows, 1, rows, 1, ne_rows)
        println(out, "[**cluster-based conversion**] finished in ", ms(usec(cluster_tic)), "ms")
        post_tic = time_ns()
        for l in threshold:L-1
            p_tic = time_ns()
            if ne_rows > 0
                JACC.parallel_for(range = ne_rows * bdx * K, f = sparse_hidden,
                                  args = (d_rows, Yc, net.roff[l + 1], net.cols[l + 1], net.vals[l + 1],
                                          net.bias[l + 1], K, K, bdx, true, Yo),
                                  sync = false, threads = Int(bdx * K), shmem_size = sh)
                JACC.parallel_for(range = ne_rows * K, f = update_post,
                                  args = (d_rows, d_lut, Yo, net.bias[l + 1], K, d_ne, Yc),
                                  sync = false, threads = Int(K), shmem_size = sh)
            end
            ne = Array(d_ne)
            n2 = 0
            for i in 1:ne_rows
                if ne[rows[i] + 1]
                    n2 += 1
                    rows[n2] = rows[i]
                end
            end
            ne_rows = n2
            ne_rows > 0 && copyto!(d_rows, 1, rows, 1, ne_rows)
            fill!(Yo, 0.0f0)
            JACC.synchronize()
            println(out, "[**post convergence**]finished layer ", l, " in ", ms(usec(p_tic)), "ms")
        end
        post_duration = Float64(usec(post_tic))
        println(out, "[**post convergence**]finished in ", ms(post_duration), "ms")
        rec_tic = time_ns()
        JACC.parallel_for(range = batch * K, f = recover, args = (Yc, d_lut, K),
                          sync = false, threads = Int(K), shmem_size = 0)
        JACC.synchronize()
        println(out, "[**recovery**]finished in ", ms(usec(rec_tic)), "ms")
        sparse_duration += usec(sparse_tic)

        bdo = Int32(1024 ÷ NC)
        JACC.parallel_for(range = batch * NC * bdo, f = dense_output,
                          args = (Yc, net.d_out_w, net.d_out_b, K, NC, bdo, d_out),
                          sync = false, threads = Int(NC * bdo), shmem_size = sh)
        JACC.synchronize()
        copyto!(d_out_whole, round * batch * NC + 1, d_out, 1, batch * NC)
    end
    d_cnt = JACC.zeros(Int32, 1)
    JACC.parallel_for(range = num_input, f = check_acc, args = (d_out_whole, NC, d_label, d_cnt),
                      sync = true, shmem_size = 0)
    c = Array(d_cnt)[1]
    println(out, "SNICIT info: accuracy ", @sprintf("%g", 100 * (Float32(c) / Float32(num_input))), "%",
            " runtime ", ms(sparse_duration), "ms",
            " avgpost ", @sprintf("%g", post_duration / (1000 * (L - threshold))), "ms")
    println(out, "[Total] finished inferring in ", ms(usec(tic)), "ms")
end

function main(args)
    benchmark = "A"
    path = joinpath(@__DIR__, "..", "snicit-cuda", "dataset")  # CUDA's default is ../dataset from bin/
    num_input = 10000
    batch = 10000
    seed_size = 128
    threshold = -1
    k = 1
    while k <= length(args)
        a, v = args[k], args[k + 1]
        a in ("-k", "--benchmark") ? (benchmark = v) :
        a in ("-p", "--root_data_path") ? (path = v) :
        a in ("-n", "--num_input") ? (num_input = parse(Int, v)) :
        a in ("-b", "--batch_size") ? (batch = parse(Int, v)) :
        a in ("-t", "--threshold") ? (threshold = parse(Int, v)) : error("unknown option $a")
        k += 2
    end
    cfgs = Dict("A" => ("n128-l18-acc94.94", "MNIST", 128, 18, 0.6, false, 8),
                "B" => ("n256-l18-acc96.88", "MNIST", 256, 18, 0.6, false, 8),
                "C" => ("n256-l12-acc95.61", "MNIST", 256, 12, 0.5, false, 6),
                "D" => ("n256-l12-acc75.86", "CIFAR-10", 256, 12, 0.5, true, 6))
    haskey(cfgs, benchmark) || error("Error benchmark. Please correct your benchmark name")
    net_name, in_name, K, L, _, is_cifar, thr = cfgs[benchmark]
    threshold == -1 && (threshold = thr)
    wpath = path * "/beyond/networks/tsv_weights/" * net_name * "/"
    bpath = path * "/beyond/networks/tsv_biases/" * net_name * "/"
    input_path = path * "/beyond/" * in_name * "/"

    println("Benchmark: ", benchmark)
    println("Constructing SNICIT method......")
    println("preprocessing......")
    t0 = time_ns()
    net = read_net(wpath, bpath, Int32(K), Int32(L), is_cifar)
    Y_input, d_label = read_input(input_path, net, num_input)
    println("finished preprocessing in ", (time_ns() - t0) ÷ 1_000_000, "ms")

    # JIT warm-up, not in the original: a silent full inference
    infer(net, Y_input, d_label, num_input, batch, seed_size, threshold, devnull)
    infer(net, Y_input, d_label, num_input, batch, seed_size, threshold, stdout)
end

main(ARGS)
