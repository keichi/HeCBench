# floydwarshall2 (ECL-APSP v1.0): all-pairs shortest paths by blocked
# Floyd-Warshall on 64x64 tiles, graph in binary ECL CSR format.
# Ported from floydwarshall2-cuda (no -omp version). The kernels keep CUDA's
# 1024-thread blocks and shared tiles (JACC.shared, sync_workgroup at each
# __syncthreads). The warp shuffles that broadcast column k of a tile row
# (__shfl_sync(ij, k)) become a 64x64 shared column buffer written by the
# owning lanes before a barrier; where CUDA's loop has no barrier (FWrowcol's
# column blocks) one barrier per k is added, and those blocks stage their
# krows rows in shared memory first.
# Usage: julia --project=../jacc-common main.jl <input_graph_name> <repeat>
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ws = Int32(32)        # warp size
const tile = Int32(64)      # tile size
const ThreadsPerBlock = 1024
const INF2 = typemax(Int32) ÷ Int32(2)
const T0 = Int32(0)         # shared offsets: temp / s_kj
const K0 = Int32(4096)      # krow / s_ik
const C0 = Int32(8192)      # column k of the tile rows (replaces __shfl_sync)
const SHN = 3 * 4096
const KB = Int32(8)          # columns per barrier in FWrowcol's column blocks (@nexprs 8)

function readECLgraph(fname)
    fail(msg) = (print(stderr, msg); exit(-1))
    isfile(fname) || fail("ERROR: could not open file $fname\n\n")
    bytes = read(fname)
    nw = length(bytes) ÷ 4
    words = reinterpret(Int32, view(bytes, 1:4*nw))
    (nw < 1 || words[1] < 1) && fail("ERROR: failed to read valid nodes\n\n")
    nodes = words[1]
    (nw < 2 || words[2] < 0) && fail("ERROR: failed to read valid edges\n\n")
    edges = words[2]
    p = 3
    nw - p + 1 < nodes + 1 && fail("ERROR: failed to read neighbor index list\n\n")
    nindex = Vector{Int32}(words[p:p+nodes]); p += nodes + 1
    nindex[1] != 0 && fail("ERROR: neighbor index list always starts at value 0\n")
    nindex[nodes+1] != edges && fail("ERROR: final value in the neighbor index list equals the total number of edges\n")
    for v in 1:nodes
        nindex[v] > nindex[v+1] && fail("ERROR: neighbor index list must contain non-decreasing values\n")
    end
    nw - p + 1 < edges && fail("ERROR: failed to read neighbor list\n\n")
    nlist = Vector{Int32}(words[p:p+edges-1]); p += edges
    for x in nlist
        (x < 0 || x >= nodes) && fail("ERROR: value in neighbor list must be a valide node index\n")
    end
    rest = nw - p + 1
    eweight = if rest == 0
        nothing
    elseif rest < edges
        fail("ERROR: failed to read edge weights\n\n")
    else
        Vector{Int32}(words[p:p+edges-1])
    end
    return nodes, edges, nindex, nlist, eweight
end

# initialize adj matrix
function init1(idx, nodes::Int32, AdjMat, upper::Int32)
    id = (idx - 1) % Int32
    i = id ÷ upper
    if i < upper
        j = id % upper
        @inbounds AdjMat[id+1] = ((i == j) && (i < nodes)) ? Int32(0) : INF2
    end
    return nothing
end

# add edges to adj matrix
function init2(idx, nodes::Int32, nindex, nlist, eweight, AdjMat, upper::Int32)
    i = (idx - 1) % Int32
    if i < nodes
        @inbounds for j in nindex[i+1]:nindex[i+2]-Int32(1)
            nei = nlist[j+1]
            AdjMat[i*upper+nei+1] = eweight[j+1]
        end
    end
    return nothing
end

@inline function lanes(idx)
    t = (idx - 1) % Int32
    tid = t % Int32(ThreadsPerBlock)
    warp_a = tid ÷ ws
    lane_a = tid % ws
    return t ÷ Int32(ThreadsPerBlock), warp_a, warp_a + ws, lane_a, lane_a + ws
end

# column k of rows warp_a / warp_b, written by the lanes owning it (__shfl_sync source)
Base.@propagate_inbounds function put_col!(sh, k, warp_a, warp_b, lane_a, lane_b,
                                           ij_aa, ij_ab, ij_ba, ij_bb)
    if lane_a == k
        sh[C0+k*tile+warp_a+1] = ij_aa
        sh[C0+k*tile+warp_b+1] = ij_ba
    end
    if lane_b == k
        sh[C0+k*tile+warp_a+1] = ij_ab
        sh[C0+k*tile+warp_b+1] = ij_bb
    end
end

# calculate the first tile
function FW0_64(idx, AdjMat, upper::Int32, krows, kcols)
    sh = shared_inline(SharedZeros{Int32,SHN}())
    _, warp_a, warp_b, lane_a, lane_b = lanes(idx)

    idx0_aa = warp_a * upper + lane_a + 1
    idx0_ab = warp_a * upper + lane_b + 1
    idx0_ba = warp_b * upper + lane_a + 1
    idx0_bb = warp_b * upper + lane_b + 1

    idx1_aa = lane_a * tile + warp_a + 1
    idx1_ab = lane_b * tile + warp_a + 1
    idx1_ba = lane_a * tile + warp_b + 1
    idx1_bb = lane_b * tile + warp_b + 1

    idx2_a = lane_a + 1
    idx2_b = lane_b + 1

    @inbounds begin
        ij_aa = AdjMat[idx0_aa]
        ij_ab = AdjMat[idx0_ab]
        ij_ba = AdjMat[idx0_ba]
        ij_bb = AdjMat[idx0_bb]

        for k in Int32(0):tile-Int32(1)
            warp_a == k && (sh[K0+idx2_a] = ij_aa)
            warp_a == k && (sh[K0+idx2_b] = ij_ab)
            warp_b == k && (sh[K0+idx2_a] = ij_ba)
            warp_b == k && (sh[K0+idx2_b] = ij_bb)
            put_col!(sh, k, warp_a, warp_b, lane_a, lane_b, ij_aa, ij_ab, ij_ba, ij_bb)
            JACC.sync_workgroup()

            ik_a = sh[C0+k*tile+warp_a+1]
            ik_b = sh[C0+k*tile+warp_b+1]

            kr_a = sh[K0+idx2_a]
            kr_b = sh[K0+idx2_b]

            ij_aa = min(ij_aa, ik_a + kr_a)
            ij_ab = min(ij_ab, ik_a + kr_b)
            ij_ba = min(ij_ba, ik_b + kr_a)
            ij_bb = min(ij_bb, ik_b + kr_b)

            warp_a == k && (krows[idx0_aa] = ij_aa)
            warp_a == k && (krows[idx0_ab] = ij_ab)
            warp_b == k && (krows[idx0_ba] = ij_ba)
            warp_b == k && (krows[idx0_bb] = ij_bb)

            lane_a == k && (sh[T0+idx1_aa] = ij_aa)
            lane_a == k && (sh[T0+idx1_ba] = ij_ba)
            lane_b == k && (sh[T0+idx1_ab] = ij_ab)
            lane_b == k && (sh[T0+idx1_bb] = ij_bb)

            idx2_a += tile
            idx2_b += tile
        end

        JACC.sync_workgroup()
        kcols[idx0_aa] = sh[T0+warp_a*tile+lane_a+1]
        kcols[idx0_ab] = sh[T0+warp_a*tile+lane_b+1]
        kcols[idx0_ba] = sh[T0+warp_b*tile+lane_a+1]
        kcols[idx0_bb] = sh[T0+warp_b*tile+lane_b+1]
        AdjMat[idx0_aa] = ij_aa
        AdjMat[idx0_ab] = ij_ab
        AdjMat[idx0_ba] = ij_ba
        AdjMat[idx0_bb] = ij_bb
    end
    return nothing
end

# calculate k^th row and col
function FWrowcol_64(idx, AdjMat, upper::Int32, krows, kcols, x::Int32, subm1::Int32)
    sh = shared_inline(SharedZeros{Int32,SHN}())
    y, warp_a, warp_b, lane_a, lane_b = lanes(idx)

    @inbounds if y < subm1
        y >= x && (y += Int32(1))
        i_a = warp_a + x * tile
        i_b = warp_b + x * tile
        j_a = lane_a + y * tile
        j_b = lane_b + y * tile

        idx0_aa = i_a * upper + j_a + 1
        idx0_ab = i_a * upper + j_b + 1
        idx0_ba = i_b * upper + j_a + 1
        idx0_bb = i_b * upper + j_b + 1

        idx1_a = warp_a + 1
        idx1_b = warp_b + 1
        idx2_a = lane_a + 1
        idx2_b = lane_b + 1

        sh[T0+warp_a*tile+lane_a+1] = kcols[i_a*upper+lane_a+x*tile+1]
        sh[T0+warp_a*tile+lane_b+1] = kcols[i_a*upper+lane_b+x*tile+1]
        sh[T0+warp_b*tile+lane_a+1] = kcols[i_b*upper+lane_a+x*tile+1]
        sh[T0+warp_b*tile+lane_b+1] = kcols[i_b*upper+lane_b+x*tile+1]
        JACC.sync_workgroup()

        ij_aa = AdjMat[idx0_aa]
        ij_ab = AdjMat[idx0_ab]
        ij_ba = AdjMat[idx0_ba]
        ij_bb = AdjMat[idx0_bb]

        orig_aa = ij_aa
        orig_ab = ij_ab
        orig_ba = ij_ba
        orig_bb = ij_bb

        for k in Int32(0):tile-Int32(1)
            warp_a == k && (sh[K0+idx2_a] = ij_aa)
            warp_a == k && (sh[K0+idx2_b] = ij_ab)
            warp_b == k && (sh[K0+idx2_a] = ij_ba)
            warp_b == k && (sh[K0+idx2_b] = ij_bb)
            JACC.sync_workgroup()

            ik_a = sh[T0+idx1_a]
            ik_b = sh[T0+idx1_b]
            kr_a = sh[K0+idx2_a]
            kr_b = sh[K0+idx2_b]

            ij_aa = min(ij_aa, ik_a + kr_a)
            ij_ab = min(ij_ab, ik_a + kr_b)
            ij_ba = min(ij_ba, ik_b + kr_a)
            ij_bb = min(ij_bb, ik_b + kr_b)

            warp_a == k && (krows[idx0_aa] = ij_aa)
            warp_a == k && (krows[idx0_ab] = ij_ab)
            warp_b == k && (krows[idx0_ba] = ij_ba)
            warp_b == k && (krows[idx0_bb] = ij_bb)

            idx1_a += tile
            idx1_b += tile
            idx2_a += tile
            idx2_b += tile
        end
        ij_aa != orig_aa && (AdjMat[idx0_aa] = ij_aa)
        ij_ab != orig_ab && (AdjMat[idx0_ab] = ij_ab)
        ij_ba != orig_ba && (AdjMat[idx0_ba] = ij_ba)
        ij_bb != orig_bb && (AdjMat[idx0_bb] = ij_bb)
    else
        y -= subm1
        y >= x && (y += Int32(1))
        i_a = warp_a + y * tile
        i_b = warp_b + y * tile

        j_a = lane_a + x * tile
        j_b = lane_b + x * tile

        idx0_aa = i_a * upper + j_a + 1
        idx0_ab = i_a * upper + j_b + 1
        idx0_ba = i_b * upper + j_a + 1
        idx0_bb = i_b * upper + j_b + 1

        idx1_aa = lane_a * tile + warp_a + 1
        idx1_ab = lane_b * tile + warp_a + 1
        idx1_ba = lane_a * tile + warp_b + 1
        idx1_bb = lane_b * tile + warp_b + 1

        # krows rows x*tile .. x*tile+63 staged in shared memory: with a barrier
        # per k (below), a global load per k left its latency exposed (1.9x)
        sh[K0+warp_a*tile+lane_a+1] = krows[(x*tile+warp_a)*upper+j_a+1]
        sh[K0+warp_a*tile+lane_b+1] = krows[(x*tile+warp_a)*upper+j_b+1]
        sh[K0+warp_b*tile+lane_a+1] = krows[(x*tile+warp_b)*upper+j_a+1]
        sh[K0+warp_b*tile+lane_b+1] = krows[(x*tile+warp_b)*upper+j_b+1]
        idx2_a = lane_a + 1
        idx2_b = lane_b + 1

        ij_aa = AdjMat[idx0_aa]
        ij_ab = AdjMat[idx0_ab]
        ij_ba = AdjMat[idx0_ba]
        ij_bb = AdjMat[idx0_bb]

        orig_aa = ij_aa
        orig_ab = ij_ab
        orig_ba = ij_ba
        orig_bb = ij_bb

        # __shfl_sync(ij, k) within the warp, KB columns per barrier: the owning
        # lanes publish columns kb..kb+KB-1 as they are before step kb, and each
        # lane brings column kb+m up to step kb+m itself with the owners' own
        # min(c, ik + kr) operations (same values; 64 barriers per block were 1.7x)
        for kb in Int32(0):KB:tile-Int32(1)
            if kb <= lane_a < kb + KB
                sh[C0+lane_a*tile+warp_a+1] = ij_aa
                sh[C0+lane_a*tile+warp_b+1] = ij_ba
            end
            if kb <= lane_b < kb + KB
                sh[C0+lane_b*tile+warp_a+1] = ij_ab
                sh[C0+lane_b*tile+warp_b+1] = ij_bb
            end
            JACC.sync_workgroup()
            @nexprs 8 m -> (ca_m = sh[C0+(kb+Int32(m - 1))*tile+warp_a+1];
                            cb_m = sh[C0+(kb+Int32(m - 1))*tile+warp_b+1])
            @nexprs 8 m -> begin
                k = kb + Int32(m - 1)
                ik_a = ca_m
                ik_b = cb_m
                kr_a = sh[K0+idx2_a]
                kr_b = sh[K0+idx2_b]

                ij_aa = min(ij_aa, ik_a + kr_a)
                ij_ab = min(ij_ab, ik_a + kr_b)
                ij_ba = min(ij_ba, ik_b + kr_a)
                ij_bb = min(ij_bb, ik_b + kr_b)

                lane_a == k && (sh[T0+idx1_aa] = ij_aa)
                lane_a == k && (sh[T0+idx1_ba] = ij_ba)
                lane_b == k && (sh[T0+idx1_ab] = ij_ab)
                lane_b == k && (sh[T0+idx1_bb] = ij_bb)

                @nexprs 8 m2 -> if m2 > m
                    ca_m2 = min(ca_m2, ik_a + sh[K0+k*tile+kb+Int32(m2)])
                    cb_m2 = min(cb_m2, ik_b + sh[K0+k*tile+kb+Int32(m2)])
                end

                idx2_a += tile
                idx2_b += tile
            end
        end
        JACC.sync_workgroup()

        kcols[idx0_aa] = sh[T0+warp_a*tile+lane_a+1]
        kcols[idx0_ab] = sh[T0+warp_a*tile+lane_b+1]
        kcols[idx0_ba] = sh[T0+warp_b*tile+lane_a+1]
        kcols[idx0_bb] = sh[T0+warp_b*tile+lane_b+1]

        ij_aa != orig_aa && (AdjMat[idx0_aa] = ij_aa)
        ij_ab != orig_ab && (AdjMat[idx0_ab] = ij_ab)
        ij_ba != orig_ba && (AdjMat[idx0_ba] = ij_ba)
        ij_bb != orig_bb && (AdjMat[idx0_bb] = ij_bb)
    end
    return nothing
end

# calculate the remaining tiles
function FWrem_64(idx, AdjMat, upper::Int32, krows, kcols, x::Int32, subm1::Int32)
    sh = shared_inline(SharedZeros{Int32,SHN}())
    b, warp_a, warp_b, lane_a, lane_b = lanes(idx)
    y = b ÷ subm1
    z = b % subm1
    y >= x && (y += Int32(1))
    z >= x && (z += Int32(1))

    i_a = warp_a + y * tile
    i_b = warp_b + y * tile
    j_a = lane_a + z * tile
    j_b = lane_b + z * tile

    idx0_aa = i_a * upper + j_a + 1
    idx0_ab = i_a * upper + j_b + 1
    idx0_ba = i_b * upper + j_a + 1
    idx0_bb = i_b * upper + j_b + 1

    @inbounds begin
        sh[T0+warp_a*tile+lane_a+1] = krows[(x*tile+warp_a)*upper+j_a+1]
        sh[T0+warp_a*tile+lane_b+1] = krows[(x*tile+warp_a)*upper+j_b+1]
        sh[T0+warp_b*tile+lane_a+1] = krows[(x*tile+warp_b)*upper+j_a+1]
        sh[T0+warp_b*tile+lane_b+1] = krows[(x*tile+warp_b)*upper+j_b+1]

        sh[K0+warp_a*tile+lane_a+1] = kcols[i_a*upper+lane_a+x*tile+1]
        sh[K0+warp_a*tile+lane_b+1] = kcols[i_a*upper+lane_b+x*tile+1]
        sh[K0+warp_b*tile+lane_a+1] = kcols[i_b*upper+lane_a+x*tile+1]
        sh[K0+warp_b*tile+lane_b+1] = kcols[i_b*upper+lane_b+x*tile+1]

        ij_aa = AdjMat[idx0_aa]
        ij_ab = AdjMat[idx0_ab]
        ij_ba = AdjMat[idx0_ba]
        ij_bb = AdjMat[idx0_bb]

        orig_aa = ij_aa
        orig_ab = ij_ab
        orig_ba = ij_ba
        orig_bb = ij_bb

        JACC.sync_workgroup()
        idx1_a = warp_a + 1
        idx1_b = warp_b + 1
        idx2_a = lane_a + 1
        idx2_b = lane_b + 1

        for k in Int32(0):tile-Int32(1)
            sk_a = sh[T0+idx2_a]
            sk_b = sh[T0+idx2_b]

            ij_aa = min(ij_aa, sh[K0+idx1_a] + sk_a)
            ij_ab = min(ij_ab, sh[K0+idx1_a] + sk_b)
            ij_ba = min(ij_ba, sh[K0+idx1_b] + sk_a)
            ij_bb = min(ij_bb, sh[K0+idx1_b] + sk_b)

            idx1_a += tile
            idx1_b += tile
            idx2_a += tile
            idx2_b += tile
        end

        JACC.sync_workgroup()

        if (y == z) && (y == x + Int32(1)) && (x != subm1)  # the diagonal in next iteration
            idx1_aa = lane_a * tile + warp_a + 1
            idx1_ab = lane_b * tile + warp_a + 1
            idx1_ba = lane_a * tile + warp_b + 1
            idx1_bb = lane_b * tile + warp_b + 1

            idx2_a = lane_a + 1
            idx2_b = lane_b + 1

            for k in Int32(0):tile-Int32(1)
                warp_a == k && (sh[T0+idx2_a] = ij_aa)
                warp_a == k && (sh[T0+idx2_b] = ij_ab)
                warp_b == k && (sh[T0+idx2_a] = ij_ba)
                warp_b == k && (sh[T0+idx2_b] = ij_bb)

                put_col!(sh, k, warp_a, warp_b, lane_a, lane_b, ij_aa, ij_ab, ij_ba, ij_bb)

                JACC.sync_workgroup()
                ik_a = sh[C0+k*tile+warp_a+1]
                ik_b = sh[C0+k*tile+warp_b+1]
                sk_a = sh[T0+idx2_a]
                sk_b = sh[T0+idx2_b]

                ij_aa = min(ij_aa, ik_a + sk_a)
                ij_ab = min(ij_ab, ik_a + sk_b)
                ij_ba = min(ij_ba, ik_b + sk_a)
                ij_bb = min(ij_bb, ik_b + sk_b)

                warp_a == k && (krows[idx0_aa] = ij_aa)
                warp_a == k && (krows[idx0_ab] = ij_ab)
                warp_b == k && (krows[idx0_ba] = ij_ba)
                warp_b == k && (krows[idx0_bb] = ij_bb)

                lane_a == k && (sh[K0+idx1_aa] = ij_aa)
                lane_a == k && (sh[K0+idx1_ba] = ij_ba)
                lane_b == k && (sh[K0+idx1_ab] = ij_ab)
                lane_b == k && (sh[K0+idx1_bb] = ij_bb)
                idx2_a += tile
                idx2_b += tile
            end
            JACC.sync_workgroup()

            kcols[idx0_aa] = sh[K0+warp_a*tile+lane_a+1]
            kcols[idx0_ab] = sh[K0+warp_a*tile+lane_b+1]
            kcols[idx0_ba] = sh[K0+warp_b*tile+lane_a+1]
            kcols[idx0_bb] = sh[K0+warp_b*tile+lane_b+1]
        end

        ij_aa != orig_aa && (AdjMat[idx0_aa] = ij_aa)
        ij_ab != orig_ab && (AdjMat[idx0_ab] = ij_ab)
        ij_ba != orig_ba && (AdjMat[idx0_ba] = ij_ba)
        ij_bb != orig_bb && (AdjMat[idx0_bb] = ij_bb)
    end
    return nothing
end

function init!(nodes, upper, d_nindex, d_nlist, d_eweight, d_AdjMat)
    TPB = ThreadsPerBlock
    JACC.parallel_for(range = upper * upper, f = init1, args = (Int32(nodes), d_AdjMat, Int32(upper)),
                      sync = false, threads = TPB, shmem_size = 0)
    JACC.parallel_for(range = nodes, f = init2,
                      args = (Int32(nodes), d_nindex, d_nlist, d_eweight, d_AdjMat, Int32(upper)),
                      sync = false, threads = TPB, shmem_size = 0)
end

function compute!(sub, upper, d_AdjMat, d_krows, d_kcols)
    TPB = ThreadsPerBlock
    subm1 = Int32(sub - 1)
    up = Int32(upper)
    JACC.parallel_for(range = TPB, f = FW0_64, args = (d_AdjMat, up, d_krows, d_kcols),
                      sync = false, threads = TPB, shmem_size = SHN * 4)
    if sub > 1
        for x in Int32(0):Int32(sub - 1)
            JACC.parallel_for(range = 2 * subm1 * TPB, f = FWrowcol_64,
                              args = (d_AdjMat, up, d_krows, d_kcols, x, subm1),
                              sync = false, threads = TPB, shmem_size = SHN * 4)
            JACC.parallel_for(range = subm1 * subm1 * TPB, f = FWrem_64,
                              args = (d_AdjMat, up, d_krows, d_kcols, x, subm1),
                              sync = false, threads = TPB, shmem_size = SHN * 4)
        end
    end
end

function FW_gpu_64(nodes, nindex, nlist, eweight, AdjMat, repeat)
    d_nindex = JACC.array(nindex)
    d_nlist = JACC.array(nlist)
    d_eweight = JACC.array(eweight)

    sub = (nodes + tile - 1) ÷ tile
    upper = sub * tile
    d_AdjMat = JACC.array(Int32, upper * upper)
    d_krows = JACC.zeros(Int32, upper * upper)
    d_kcols = JACC.zeros(Int32, upper * upper)
    @printf("GPU matrix size: %.1f MB\n", sizeof(Int32) * upper * upper / (1024.0 * 1024.0))

    # JIT warm-up (both phases rerun below from a fresh initialization)
    init!(nodes, upper, d_nindex, d_nlist, d_eweight, d_AdjMat)
    compute!(sub, upper, d_AdjMat, d_krows, d_kcols)

    time = elapsed_ns() do
        for _ in 1:repeat
            init!(nodes, upper, d_nindex, d_nlist, d_eweight, d_AdjMat)
        end
    end
    @printf("Average kernel (initialization) time: %10.6f s\n", time * 1e-9 / repeat)

    time = elapsed_ns() do
        for _ in 1:repeat
            compute!(sub, upper, d_AdjMat, d_krows, d_kcols)
        end
    end
    @printf("Average kernel (compute) time: %10.6f s\n", time * 1e-9 / repeat)

    copyto!(AdjMat, d_AdjMat)
end

function FW_cpu(nodes, nindex, nlist, eweight, AdjMat)
    start = time_ns()
    for i in 0:nodes-1, j in 0:nodes-1
        AdjMat[i*nodes+j+1] = (i == j) ? Int32(0) : INF2
    end
    for i in 0:nodes-1
        for j in nindex[i+1]:nindex[i+2]-1
            nei = nlist[j+1]
            AdjMat[i*nodes+nei+1] = eweight[j+1]
        end
    end
    @printf("CPU init time: %10.6f s\n", (time_ns() - start) * 1e-9)

    start = time_ns()
    @inbounds for k in 0:nodes-1
        for i in 0:nodes-1
            for j in 0:nodes-1
                if AdjMat[i*nodes+j+1] > AdjMat[i*nodes+k+1] + AdjMat[k*nodes+j+1]
                    AdjMat[i*nodes+j+1] = AdjMat[i*nodes+k+1] + AdjMat[k*nodes+j+1]
                end
            end
        end
    end
    @printf("CPU comp time: %10.6f s\n", (time_ns() - start) * 1e-9)
end

function main(args)
    @printf("ECL-APSP v1.0 (%s)\n", @__FILE__)
    println("Copyright 2021 Texas State University")
    if length(args) != 2
        print(stderr, "USAGE: main.jl <input_graph_name> <repeat>\n\n")
        return 1
    end

    nodes, edges, nindex, nlist, eweight = readECLgraph(args[1])
    @printf("input: %s\n", args[1])
    @printf("nodes: %d\n", nodes)
    @printf("edges: %d\n", edges)
    repeat = something(tryparse(Int, args[2]), 0)

    if eweight === nothing
        print(stderr, "ERROR: input graph has no edge weights\n\n")
        return 0
    end

    # make all weights positive to avoid negative cycles
    for j in eachindex(eweight)
        eweight[j] < 0 && (eweight[j] = -eweight[j])
    end

    upper_64 = ((nodes + tile - 1) ÷ tile) * tile
    AdjMat1 = Vector{Int32}(undef, upper_64 * upper_64)
    FW_gpu_64(nodes, nindex, nlist, eweight, AdjMat1, repeat)

    AdjMat2 = Vector{Int32}(undef, nodes * nodes)
    FW_cpu(nodes, nindex, nlist, eweight, AdjMat2)

    diffcount = 0
    gn = nodes
    for i in 0:gn-1, j in 0:gn-1
        AdjMat1[i*upper_64+j+1] != AdjMat2[i*nodes+j+1] && (diffcount += 1)
    end
    if diffcount > 0
        @printf("ERROR: results differ in %d places!\n", diffcount)
    else
        println("results match")
    end
    return 0
end

exit(main(ARGS))
