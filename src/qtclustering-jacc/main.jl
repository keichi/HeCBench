# qtclustering: quality-threshold clustering of synthetic 2D points (SHOC).
# Ported from qtclustering-omp (output and kernel split as qtclustering-cuda).
# Usage: julia --project=../jacc-common main.jl [--Verbose] [--SaveOutput] [-s SIZE] [--Threshold T]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const THREADSPERBLOCK = 64
const SM_COUNT = 24
const OVR_SBSCR_FACTOR = 24
const GPU_MIN_SATURATION_FACTOR = 32
const INVALID_POINT_MARKER = Int32(-42)
const MAX_WIDTH = 20.0f0
const MAX_HEIGHT = 20.0f0

# The cluster growth (QTC_device, trim) is block-cooperative: 64 work items
# share a per-block Ai_mask and pick the next point with a block argmin, so
# it keeps CUDA's structure with JACC.shared and sync_workgroup.
# Shared Int32 layout: dist bits [0,64), point index [64,128), tmp_pnts
# [128,192), cnt_sh 192, flag_sh 193.
const SH_DIST = 0
const SH_IDX = 64
const SH_TMP = 128
const SH_CNT = 192
const SH_FLAG = 193
const SH_LEN = 194

# libdata.cpp generate_synthetic_data: glibc random() without srandom (seed 1).
frand(g) = Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)

function generate_synthetic_data(threshold::Float32, N::Int)
    g = CRand(1)
    points = Vector{Float32}(undef, 2N)
    min_dim = MAX_WIDTH < MAX_HEIGHT ? MAX_WIDTH : MAX_HEIGHT
    count = 0
    while count < N
        cntr_x = frand(g) * MAX_WIDTH
        cntr_y = frand(g) * MAX_HEIGHT
        R = frand(g) * min_dim / 2
        group_cnt = Int(crand(g) % (N ÷ 30))
        group_cnt > N - count && (group_cnt = N - count)
        while group_cnt > 0
            sign = frand(g) < 0.5 ? -1.0 : 1.0
            r = frand(g) * R
            dx = Float32((2.0 * Float64(frand(g)) - 1.0) * Float64(r))
            dy = Float32(Float64(sqrt(r * r - dx * dx)) * sign)
            x = cntr_x + dx
            (x < 0 || x > MAX_WIDTH) && continue
            y = cntr_y + dy
            (y < 0 || y > MAX_HEIGHT) && continue
            points[2count + 1] = x
            points[2count + 2] = y
            count += 1
            group_cnt -= 1
        end
    end

    threshold_sq = threshold * threshold
    D = 0
    for i in 0:(N - 1)
        delta = 0
        p1_x = points[2i + 1]; p1_y = points[2i + 2]
        for j in 0:(N - 1)
            j == i && continue
            p2_x = points[2j + 1]; p2_y = points[2j + 2]
            dist_sq = (p1_x - p2_x) * (p1_x - p2_x) + (p1_y - p2_y) * (p1_y - p2_y)
            dist_sq < threshold_sq && (delta += 1)
        end
        delta > D && (D = delta)
    end

    dist_mtrx = fill(floatmax(Float32), N * D)
    index_mtrx = fill(Int32(-1), N * D)
    for i in 0:(N - 1)
        delta = 0
        p1_x = points[2i + 1]; p1_y = points[2i + 2]
        for j in 0:(N - 1)
            j == i && continue
            p2_x = points[2j + 1]; p2_y = points[2j + 2]
            dist_sq = (p1_x - p2_x) * (p1_x - p2_x) + (p1_y - p2_y) * (p1_y - p2_y)
            if dist_sq < threshold_sq
                index_mtrx[i * D + delta + 1] = j
                dist_mtrx[i * D + delta + 1] = Float32(sqrt(Float64(dist_sq)))
                delta += 1
            end
        end
    end
    return points, dist_mtrx, index_mtrx, D
end

# single node: (thread_block_count, total_thread_block_count)
function calculate_participants(point_count)
    point_count >= SM_COUNT * OVR_SBSCR_FACTOR && return SM_COUNT * OVR_SBSCR_FACTOR, SM_COUNT * OVR_SBSCR_FACTOR
    return point_count, point_count
end

@inline function degrees_kernel(i, indr, degrees, max_degree::Int32)
    cnt = Int32(0)
    off = (i - 1) % Int32 * max_degree
    for j in Int32(1):max_degree
        @inbounds indr[off + j] >= 0 && (cnt += Int32(1))
    end
    @inbounds degrees[i] = cnt
    return nothing
end

# generate_candidate_cluster_compact_storage for the block whose masks start
# at ai_off (Ai_mask) and dtc_off (dist_to_clust). The original keeps the
# first 12 candidates per lane in registers and marks rejected ones; here each
# step reloads them and re-tests the rejection, which cannot be undone within
# a cluster (Ai_mask and dist_to_clust only grow), so the result is the same.
@inline function generate_cluster(sh, tid::Int32, seed::Int32, Ai_mask, ai_off::Int32, dmat, clustered,
                                  indr, dtc, dtc_off::Int32, point_count::Int32, N0::Int32,
                                  max_degree::Int32, cand_cluster, threshold::Float32)
    T = Int32(THREADSPERBLOCK)
    @inbounds begin
        i = tid
        while i < N0
            Ai_mask[ai_off + i + Int32(1)] = 0x00
            i += T
        end
        i = tid
        while i < max_degree
            dtc[dtc_off + i + Int32(1)] = 0.0f0
            i += T
        end
        cnt = Int32(1)
        if tid == 0
            cand_cluster !== nothing && (cand_cluster[1] = seed)
            Ai_mask[ai_off + seed + Int32(1)] = 0x01
        end
        JACC.sync_workgroup()
        seed_off = seed * max_degree
        latest = seed
        flag = true
        while cnt < point_count && flag
            point_index = Int32(-1)
            min_dist = 3 * threshold
            lic = Int32(0)
            latest_off = latest * max_degree
            slot = tid
            while slot < max_degree
                cand = indr[seed_off + slot + Int32(1)]
                cand < 0 && break
                cur = dtc[dtc_off + slot + Int32(1)]
                if cand != seed && !(cur > threshold || Ai_mask[ai_off + cand + Int32(1)] != 0 ||
                                     clustered[cand + Int32(1)] != 0)
                    dnp = threshold + 1
                    j = lic
                    while j < max_degree
                        t = indr[latest_off + j + Int32(1)]
                        if t > cand || t < 0
                            lic = j
                            break
                        end
                        if t == cand
                            dnp = dmat[latest_off + j + Int32(1)]
                            break
                        end
                        j += Int32(1)
                    end
                    if dnp > cur
                        diameter = dnp
                        dtc[dtc_off + slot + Int32(1)] = diameter
                    else
                        diameter = cur
                    end
                    if diameter < min_dist
                        min_dist = diameter
                        point_index = cand
                    end
                end
                slot += T
            end
            JACC.sync_workgroup()
            # closest_point_reduction
            sh[SH_DIST + tid + 1] = reinterpret(Int32, min_dist)
            sh[SH_IDX + tid + 1] = point_index
            JACC.sync_workgroup()
            if tid == 0
                for j in 1:(THREADSPERBLOCK - 1)
                    dist = reinterpret(Float32, sh[SH_DIST + j + 1])
                    if dist < min_dist || (dist == min_dist && sh[SH_IDX + j + 1] < sh[SH_IDX + 1])
                        min_dist = dist
                        sh[SH_IDX + 1] = sh[SH_IDX + j + 1]
                    end
                end
                min_dist > threshold && (sh[SH_IDX + 1] = Int32(-1))
            end
            JACC.sync_workgroup()
            min_G = sh[SH_IDX + 1]
            if min_G >= 0
                if tid == 0
                    Ai_mask[ai_off + min_G + Int32(1)] = 0x01
                    cand_cluster !== nothing && (cand_cluster[cnt + 1] = min_G)
                end
                latest = min_G
                cnt += Int32(1)
            else
                flag = false
            end
            JACC.sync_workgroup()
        end
        return cnt
    end
end

@inline function qtc_kernel(i, dmat, Ai_mask, clustered, indr, cardnl, ungrpd, dtc, degrees,
                            point_count::Int32, N0::Int32, max_degree::Int32, threshold::Float32,
                            total_tbc::Int32)
    sh = shared_inline(SharedZeros{Int32,SH_LEN}())
    blk, tid = divrem((i - 1) % Int32, Int32(THREADSPERBLOCK))
    max_card = Int32(-1)
    max_card_index = Int32(0)
    k = blk
    @inbounds while k < point_count
        seed = ungrpd[k + Int32(1)]
        degree = degrees[seed + Int32(1)]
        if degree > max_card
            cnt = generate_cluster(sh, tid, seed, Ai_mask, blk * N0, dmat, clustered, indr, dtc,
                                   blk * max_degree, point_count, N0, max_degree, nothing, threshold)
            if cnt > max_card
                max_card = cnt
                max_card_index = seed
            end
        end
        k += total_tbc
    end
    if tid == 0
        @inbounds cardnl[2blk + 1] = max_card
        @inbounds cardnl[2blk + 2] = max_card_index
    end
    return nothing
end

@inline function reduce_card_kernel(i, cardnl, tb_count::Int32)
    max_card = Int32(-1)
    winner = Int32(0)
    @inbounds for k in Int32(0):Int32(2):(2tb_count - Int32(1))
        if cardnl[k + 1] > max_card
            max_card = cardnl[k + 1]
            winner = cardnl[k + 2]
        end
    end
    @inbounds cardnl[1] = max_card
    @inbounds cardnl[2] = winner
    return nothing
end

@inline function trim_kernel(i, seed::Int32, ungrpd, dmat, result, Ai_mask, clustered, indr, dtc,
                             degrees, point_count::Int32, N0::Int32, max_degree::Int32, threshold::Float32)
    sh = shared_inline(SharedZeros{Int32,SH_LEN}())
    T = Int32(THREADSPERBLOCK)
    tid = (i - 1) % Int32
    generate_cluster(sh, tid, seed, Ai_mask, Int32(0), dmat, clustered, indr, dtc, Int32(0),
                     point_count, N0, max_degree, result, threshold)
    @inbounds begin
        if tid == 0
            sh[SH_CNT + 1] = 0
            sh[SH_FLAG + 1] = 0
        end
        JACC.sync_workgroup()
        # Stable removal of the new cluster's points. The original reads and
        # writes ungrpd_pnts_indr without a barrier between (a race across
        # its two warps once points were removed); a barrier is added here.
        k = Int32(0)
        while k < point_count
            active = k + tid < point_count
            pnt = active ? ungrpd[k + tid + Int32(1)] : Int32(0)
            if active
                if Ai_mask[pnt + Int32(1)] == 0x01
                    sh[SH_FLAG + 1] = 1
                    sh[SH_TMP + tid + 1] = INVALID_POINT_MARKER
                else
                    sh[SH_TMP + tid + 1] = pnt
                end
            end
            JACC.sync_workgroup()
            if active && sh[SH_TMP + tid + 1] != INVALID_POINT_MARKER
                ungrpd[sh[SH_CNT + 1] + tid + Int32(1)] = pnt
            end
            JACC.sync_workgroup()
            if tid == 0
                if sh[SH_FLAG + 1] != 0
                    cnt = sh[SH_CNT + 1]
                    j = Int32(0)
                    while j < T && k + j < point_count
                        if sh[SH_TMP + j + 1] != INVALID_POINT_MARKER
                            ungrpd[cnt + Int32(1)] = sh[SH_TMP + j + 1]
                            cnt += Int32(1)
                        end
                        j += Int32(1)
                    end
                    sh[SH_CNT + 1] = cnt
                else
                    sh[SH_CNT + 1] += T
                end
                sh[SH_FLAG + 1] = 0
            end
            JACC.sync_workgroup()
            k += T
        end
    end
    return nothing
end

@inline function update_kernel(i, clustered, Ai_mask)
    @inbounds clustered[i] |= Ai_mask[i]
    return nothing
end

function parse_args(args)
    verbose = false; save = false; size = 1; threshold = 1.0f0
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "--Verbose"
            verbose = true
        elseif a == "--SaveOutput"
            save = true
        elseif a in ("-s", "--size")
            size = parse(Int, args[k += 1])
        elseif a == "--Threshold"
            threshold = parse(Float32, args[k += 1])
        elseif a in ("--PointCount", "-n", "--passes", "-d", "--device")
            k += 1  # PointCount is overridden by --size in the original
        end
        k += 1
    end
    return verbose, save, size, threshold
end

function run_qtc!(st, point_count, max_point_count, max_degree, threshold, verbose, save, pnts,
                  seeds_out, max_iters)
    d_dist, d_indr, d_degrees, d_ungrpd, d_Ai, d_dtc, d_clustered, d_cardnl, d_result = st
    N0 = Int32(max_point_count); md = Int32(max_degree)
    cardinalities = zeros(Int32, 2)
    qtc_time = 0.0; trim_time = 0.0; update_time = 0.0
    iter = 0
    while true
        iter += 1
        tbc, total = calculate_participants(point_count)
        pc = Int32(point_count)
        qtc_time += Float64(elapsed_ns(() -> JACC.parallel_for(
            range = tbc * THREADSPERBLOCK, f = qtc_kernel, threads = THREADSPERBLOCK, sync = false,
            shmem_size = 4 * SH_LEN,
            args = (d_dist, d_Ai, d_clustered, d_indr, d_cardnl, d_ungrpd, d_dtc, d_degrees,
                    pc, N0, md, threshold, Int32(total)))))
        if tbc > 1
            JACC.parallel_for(range = 1, f = reduce_card_kernel, args = (d_cardnl, Int32(tbc)),
                              sync = true, shmem_size = 0)
        end
        copyto!(cardinalities, 1, d_cardnl, 1, 2)
        max_card = Int(cardinalities[1]); winner_index = cardinalities[2]
        if verbose
            println("[0] Cluster Cardinality: $max_card (Node: 0, index: $winner_index)")
        end
        trim_time += Float64(elapsed_ns(() -> JACC.parallel_for(
            range = THREADSPERBLOCK, f = trim_kernel, threads = THREADSPERBLOCK, sync = false,
            shmem_size = 4 * SH_LEN,
            args = (winner_index, d_ungrpd, d_dist, d_result, d_Ai, d_clustered, d_indr, d_dtc,
                    d_degrees, pc, N0, md, threshold))))
        if save
            output = Array(d_result)[1:max_card]
            open("p.$iter", "w") do f
                for k in 1:max_card
                    println(f, @sprintf("%g %g", pnts[2output[k] + 1], pnts[2output[k] + 2]))
                end
            end
            println(seeds_out, @sprintf("%g %g", pnts[2winner_index + 1], pnts[2winner_index + 2]))
        end
        update_time += Float64(elapsed_ns(() -> JACC.parallel_for(
            range = max_point_count, f = update_kernel, sync = false, shmem_size = 0,
            args = (d_clustered, d_Ai))))
        point_count -= max_card
        (max_card > 1 && point_count != 0 && iter < max_iters) || break
    end
    return iter, qtc_time, trim_time, update_time
end

function main(args)
    verbose, save, def_size, threshold = parse_args(args)
    sizes = Dict(1 => 4 * 1024, 2 => 8 * 1024, 3 => 16 * 1024, 4 => 16 * 1024, 5 => 26 * 1024)
    if !haskey(sizes, def_size)
        println(stderr, "unsupported size $def_size given; terminating")
        return
    end
    point_count = sizes[def_size]

    pnts, dist_source, indr_mtrx_host, max_degree = generate_synthetic_data(threshold, point_count)
    @assert max_degree > 0
    thread_block_count, _ = calculate_participants(point_count)

    d_dist = JACC.array(dist_source)
    d_indr = JACC.array(indr_mtrx_host)
    d_degrees = JACC.array(Int32, point_count)
    d_ungrpd = JACC.array(Int32.(0:(point_count - 1)))
    d_Ai = JACC.zeros(UInt8, thread_block_count * point_count)
    d_dtc = JACC.zeros(Float32, thread_block_count * max_degree)
    d_clustered = JACC.zeros(UInt8, point_count)
    d_cardnl = JACC.zeros(Int32, thread_block_count * 2)
    d_result = JACC.zeros(Int32, point_count)
    st = (d_dist, d_indr, d_degrees, d_ungrpd, d_Ai, d_dtc, d_clustered, d_cardnl, d_result)

    JACC.parallel_for(range = point_count, f = degrees_kernel, args = (d_indr, d_degrees, Int32(max_degree)),
                      sync = true, shmem_size = 0)

    # JIT warm-up: one clustering iteration, then restore the state it changed
    run_qtc!(st, point_count, point_count, max_degree, threshold, false, false, pnts, devnull, 1)
    copyto!(d_ungrpd, Int32.(0:(point_count - 1)))
    fill!(d_clustered, 0x00)
    fill!(d_dtc, 0.0f0)

    seeds_out = devnull
    if save
        open("p", "w") do f
            for k in 0:(point_count - 1)
                println(f, @sprintf("%g %g", pnts[2k + 1], pnts[2k + 2]))
            end
        end
        seeds_out = open("p_seeds", "w")
    end

    print("\nInitial ThreadBlockCount: $thread_block_count")
    print(" PointCount: $point_count")
    print(" Max degree: $max_degree\n\n")

    iter, qtc_time, trim_time, update_time =
        run_qtc!(st, point_count, point_count, max_degree, threshold, verbose, save, pnts, seeds_out, typemax(Int))
    save && close(seeds_out)

    println("QTC is complete. Clustering iteration count: $iter")
    print("\nKernel execution time\n")
    s = 1.0f-9  # 1e-9f
    @printf("qtc: %g (s)\n", qtc_time * s)
    @printf("trim: %g (s)\n", trim_time * s)
    @printf("update: %g (s)\n", update_time * s)
    @printf("total: %g (s)\n", (qtc_time + trim_time + update_time) * s)
end

main(ARGS)
