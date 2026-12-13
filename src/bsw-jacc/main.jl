# bsw: batched Smith-Waterman (affine gaps, BLOSUM62) of protein sequence
# pairs, one block per pair, anti-diagonal wavefront with one work item per
# column of the shorter sequence. Ported from bsw-cuda.
# The neighbour exchange CUDA does with __shfl_sync plus per-warp and spill
# shared arrays reads the left neighbour's registers in every case: here each
# work item publishes its registers to shared memory each anti-diagonal. The
# final shuffle max-with-index reduction is replayed in CUDA's tree order by
# work item 0.
# Usage: julia --project=../jacc-common main.jl ref.fasta query.fasta out_file
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ENCOD_MAT_SIZE = 91
const SCORE_MAT_SIZE = 576
const MAXT = 1024
# shared Int16 layout: encoding, scoring, then exchange arrays E, H, prev-prev H
const O_SC = ENCOD_MAT_SIZE
const O_E = O_SC + SCORE_MAT_SIZE
const O_H = O_E + MAXT
const O_PPH = O_H + MAXT
const SHLEN = O_PPH + MAXT

const scores_matrix = Int16[
    4,-1,-2,-2,0,-1,-1,0,-2,-1,-1,-1,-1,-2,-1,1,0,-3,-2,0,-2,-1,0,-4,
    -1,5,0,-2,-3,1,0,-2,0,-3,-2,2,-1,-3,-2,-1,-1,-3,-2,-3,-1,0,-1,-4,
    -2,0,6,1,-3,0,0,0,1,-3,-3,0,-2,-3,-2,1,0,-4,-2,-3,3,0,-1,-4,
    -2,-2,1,6,-3,0,2,-1,-1,-3,-4,-1,-3,-3,-1,0,-1,-4,-3,-3,4,1,-1,-4,
    0,-3,-3,-3,9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-3,-3,-2,-4,
    -1,1,0,0,-3,5,2,-2,0,-3,-2,1,0,-3,-1,0,-1,-2,-1,-2,0,3,-1,-4,
    -1,0,0,2,-4,2,5,-2,0,-3,-3,1,-2,-3,-1,0,-1,-3,-2,-2,1,4,-1,-4,
    0,-2,0,-1,-3,-2,-2,6,-2,-4,-4,-2,-3,-3,-2,0,-2,-2,-3,-3,-1,-2,-1,-4,
    -2,0,1,-1,-3,0,0,-2,8,-3,-3,-1,-2,-1,-2,-1,-2,-2,2,-3,0,0,-1,-4,
    -1,-3,-3,-3,-1,-3,-3,-4,-3,4,2,-3,1,0,-3,-2,-1,-3,-1,3,-3,-3,-1,-4,
    -1,-2,-3,-4,-1,-2,-3,-4,-3,2,4,-2,2,0,-3,-2,-1,-2,-1,1,-4,-3,-1,-4,
    -1,2,0,-1,-3,1,1,-2,-1,-3,-2,5,-1,-3,-1,0,-1,-3,-2,-2,0,1,-1,-4,
    -1,-1,-2,-3,-1,0,-2,-3,-2,1,2,-1,5,0,-2,-1,-1,-1,-1,1,-3,-1,-1,-4,
    -2,-3,-3,-3,-2,-3,-3,-3,-1,0,0,-3,0,6,-4,-2,-2,1,3,-1,-3,-3,-1,-4,
    -1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4,7,-1,-1,-4,-3,-2,-2,-1,-2,-4,
    1,-1,1,0,-1,0,0,0,-1,-2,-2,0,-1,-2,-1,4,1,-3,-2,-2,0,0,0,-4,
    0,-1,0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1,1,5,-2,-2,0,-1,-1,0,-4,
    -3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1,1,-4,-3,-2,11,2,-3,-4,-3,-2,-4,
    -2,-2,-2,-3,-2,-1,-2,-3,2,-1,-1,-2,-1,3,-3,-2,-2,2,7,-1,-3,-2,-1,-4,
    0,-3,-3,-3,-1,-2,-2,-3,-3,3,1,-2,1,-1,-2,-2,0,-3,-1,4,-3,-2,-1,-4,
    -2,-1,3,4,-3,0,1,-1,0,-3,-4,0,-3,-3,-2,0,-1,-4,-3,-3,4,1,-1,-4,
    -1,0,0,1,-3,3,4,-2,0,-3,-3,1,-1,-3,-1,0,-1,-3,-2,-2,1,4,-1,-4,
    0,-1,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-2,0,0,-2,-1,-1,-1,-1,-1,-4,
    -4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,1]  # blosum 62

const encoding_matrix = Int16[
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    23,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,20,4,3,6,
    13,7,8,9,0,11,10,12,2,0,14,5,
    1,15,16,0,19,17,22,18,21]

# One step of warpReduceMax_with_index: lane l takes lane l + o's (v, a, b).
@inline function combine(v, a, b, tv, ta, tb, inverse)
    nv = max(v, tv)
    if nv != v
        return nv, ta, tb
    elseif nv == tv
        if inverse
            tb > b && return nv, ta, tb
        else
            ta < a && return nv, ta, tb
        end
    end
    return nv, a, b
end

# CUDA's shfl_down tree (offsets 16..1) for lane 0 over 32 values in shared
# memory (in place); lanes past the block keep their own value (no-op).
@inline function warp_tree!(sh, base, n, inverse)
    o = Int32(16)
    @inbounds while o > Int32(0)
        for l in Int32(0):(o - Int32(1))
            if l + o < n
                v, a, b = combine(sh[O_E + base + l + 1], sh[O_H + base + l + 1], sh[O_PPH + base + l + 1],
                                  sh[O_E + base + l + o + 1], sh[O_H + base + l + o + 1], sh[O_PPH + base + l + o + 1],
                                  inverse)
                sh[O_E + base + l + 1] = v; sh[O_H + base + l + 1] = a; sh[O_PPH + base + l + 1] = b
            end
        end
        o >>= 1
    end
    return nothing
end

function sequence_aa_kernel(idx, nthreads::Int32, inverse::Bool, seqA_array, seqB_array, prefix_lengthA, prefix_lengthB,
                            seqA_align_begin, seqA_align_end, seqB_align_begin, seqB_align_end, top_scores,
                            startGap::Int16, extendGap::Int16, scoring_matrix, encoding_matrix)
    sh = shared_inline(SharedZeros{Int16, SHLEN}())
    i0 = (idx - 1) % Int32
    block_Id = i0 ÷ nthreads
    t = i0 - block_Id * nthreads
    @inbounds begin
        if block_Id == Int32(0)
            lengthSeqA = (prefix_lengthA[1] % Int32); lengthSeqB = (prefix_lengthB[1] % Int32)
            offA = Int32(0); offB = Int32(0)
        else
            offA = (prefix_lengthA[block_Id] % Int32); offB = (prefix_lengthB[block_Id] % Int32)
            lengthSeqA = (prefix_lengthA[block_Id + 1] % Int32) - offA
            lengthSeqB = (prefix_lengthB[block_Id + 1] % Int32) - offB
        end
        if inverse
            lengthSeqA = Int32(seqA_align_end[block_Id + 1])
            lengthSeqB = Int32(seqB_align_end[block_Id + 1])
        end
        maxSize = max(lengthSeqA, lengthSeqB)
        minSize = min(lengthSeqA, lengthSeqB)

        # the shorter string in registers, the longer one read per anti-diagonal
        myColumnChar = UInt8(0)
        if lengthSeqA < lengthSeqB
            longer_seq = seqB_array; offL = offB
            if t < lengthSeqA
                myColumnChar = inverse ? seqA_array[offA + (lengthSeqA - 1) - t + 1] : seqA_array[offA + t + 1]
            end
        else
            longer_seq = seqA_array; offL = offA
            if t < lengthSeqB
                myColumnChar = inverse ? seqB_array[offB + (lengthSeqB - 1) - t + 1] : seqB_array[offB + t + 1]
            end
        end

        p = t
        while p < SCORE_MAT_SIZE
            sh[O_SC + p + 1] = scoring_matrix[p + 1]
            p += nthreads
        end
        p = t
        while p < ENCOD_MAT_SIZE
            sh[p + 1] = encoding_matrix[p + 1]
            p += nthreads
        end
        JACC.sync_workgroup()

        i = Int32(1)
        thread_max = Int16(0); thread_max_i = Int16(0); thread_max_j = Int16(0)
        curr_H = curr_F = curr_E = Int16(0)
        prev_H = prev_F = prev_E = Int16(0)
        prev_prev_H = prev_prev_F = prev_prev_E = Int16(0)
        valid_ptr = Int32(2) * minSize  # CUDA's is_valid window: valid where minSize <= ptr + t < 2 minSize

        for diag in Int32(0):(lengthSeqA + lengthSeqB - Int32(2))
            valid_ptr -= (diag < minSize || diag >= maxSize) ? Int32(1) : Int32(0)
            prev_H, curr_H, prev_prev_H = curr_H, Int16(0), prev_H
            prev_E, curr_E, prev_prev_E = curr_E, Int16(0), prev_E
            prev_F, curr_F, prev_prev_F = curr_F, Int16(0), prev_F

            sh[O_E + t + 1] = prev_E
            sh[O_H + t + 1] = prev_H
            sh[O_PPH + t + 1] = prev_prev_H
            JACC.sync_workgroup()

            w = valid_ptr + t
            if minSize <= w < Int32(2) * minSize && t < minSize
                fVal = prev_F + extendGap
                hfVal = prev_H + startGap
                if t == Int32(0)
                    eVal = Int16(0); heVal = Int16(0); final_prev_prev_H = Int16(0)
                else
                    eVal = sh[O_E + t] + extendGap
                    heVal = sh[O_H + t] + startGap
                    final_prev_prev_H = sh[O_PPH + t]
                end
                curr_F = (fVal > hfVal) ? fVal : hfVal
                curr_E = (eVal > heVal) ? eVal : heVal

                to_comp = inverse ? longer_seq[offL + maxSize - i + 1] : longer_seq[offL + i]
                mat_index_q = Int32(sh[Int32(to_comp) + 1])
                mat_index_r = Int32(sh[Int32(myColumnChar) + 1])
                add_score = sh[O_SC + mat_index_q * Int32(24) + mat_index_r + 1]
                diag_score = final_prev_prev_H + add_score
                curr_H = max(max(max(diag_score, curr_F), curr_E), Int16(0))

                _i = (inverse ? maxSize - i : i) % Int16
                _j = (inverse ? minSize - t - Int32(1) : t + Int32(1)) % Int16
                keep = thread_max >= curr_H
                thread_max_i = keep ? thread_max_i : _i
                thread_max_j = keep ? thread_max_j : _j
                thread_max = keep ? thread_max : curr_H
                i += Int32(1)
            end
            JACC.sync_workgroup()
        end

        # blockShuffleReduce_with_index
        sh[O_E + t + 1] = thread_max; sh[O_H + t + 1] = thread_max_i; sh[O_PPH + t + 1] = thread_max_j
        JACC.sync_workgroup()
        if t == Int32(0)
            nwarps = (Int32(32) + nthreads - Int32(1)) ÷ Int32(32)
            for w in Int32(0):(nwarps - Int32(1))
                warp_tree!(sh, w * Int32(32), min(Int32(32), nthreads - w * Int32(32)), inverse)
            end
            # second level: lanes < nwarps hold the warp results, the rest (0, -1, -1)
            for w in Int32(1):(nwarps - Int32(1))
                sh[O_E + w + 1] = sh[O_E + w * Int32(32) + 1]
                sh[O_H + w + 1] = sh[O_H + w * Int32(32) + 1]
                sh[O_PPH + w + 1] = sh[O_PPH + w * Int32(32) + 1]
            end
            for l in nwarps:Int32(31)
                sh[O_E + l + 1] = Int16(0); sh[O_H + l + 1] = Int16(-1); sh[O_PPH + l + 1] = Int16(-1)
            end
            warp_tree!(sh, Int32(0), min(Int32(32), nthreads), inverse)
            thread_max = sh[O_E + 1]; thread_max_i = sh[O_H + 1]; thread_max_j = sh[O_PPH + 1]
            if inverse
                if lengthSeqA < lengthSeqB
                    seqB_align_begin[block_Id + 1] = thread_max_i
                    seqA_align_begin[block_Id + 1] = thread_max_j
                else
                    seqA_align_begin[block_Id + 1] = thread_max_i
                    seqB_align_begin[block_Id + 1] = thread_max_j
                end
            else
                if lengthSeqA < lengthSeqB
                    seqB_align_end[block_Id + 1] = thread_max_i
                    seqA_align_end[block_Id + 1] = thread_max_j
                else
                    seqA_align_end[block_Id + 1] = thread_max_i
                    seqB_align_end[block_Id + 1] = thread_max_j
                end
                top_scores[block_Id + 1] = thread_max
            end
        end
    end
    return nothing
end

function read_fasta(path)
    seqs = String[]
    for line in eachline(path)
        (!isempty(line) && line[1] == '>') && continue
        push!(seqs, line)
    end
    return seqs
end

launch_aa!(nblocks, nthreads, inverse, d) =
    JACC.parallel_for(range = nblocks * nthreads, f = sequence_aa_kernel,
                      args = (Int32(nthreads), inverse, d.strA, d.strB, d.offset_ref, d.offset_query,
                              d.ref_start, d.ref_end, d.query_start, d.query_end, d.scores,
                              Int16(-6), Int16(-1), d.scoring, d.encoding),
                      threads = nthreads, sync = false, shmem_size = 2 * SHLEN)

# The timed loop of kernel_driver_aa: fills the h_* result arrays.
function align_all!(h, d, reads, contigs, its, stringsPerIt, leftOvers, maxReadSize, maxContigSize)
    h_offsetA = Vector{UInt32}(undef, stringsPerIt + leftOvers)
    h_offsetB = similar(h_offsetA)
    for perGPUIts in 0:(its - 1)
        first = perGPUIts * stringsPerIt
        blocksLaunched = perGPUIts == its - 1 ? stringsPerIt + leftOvers : stringsPerIt
        sequencesA = @view contigs[first + 1:first + blocksLaunched]
        sequencesB = @view reads[first + 1:first + blocksLaunched]
        running_sum = UInt32(0)
        for k in eachindex(sequencesA)
            running_sum += UInt32(ncodeunits(sequencesA[k])); h_offsetA[k] = running_sum
        end
        running_sum = UInt32(0)
        for k in eachindex(sequencesB)
            running_sum += UInt32(ncodeunits(sequencesB[k])); h_offsetB[k] = running_sum
        end
        h_strA = reduce(vcat, codeunits.(sequencesA))
        h_strB = reduce(vcat, codeunits.(sequencesB))
        copyto!(d.offset_ref, 1, h_offsetA, 1, blocksLaunched)
        copyto!(d.offset_query, 1, h_offsetB, 1, blocksLaunched)
        copyto!(d.strA, 1, h_strA, 1, length(h_strA))
        copyto!(d.strB, 1, h_strB, 1, length(h_strB))

        minSize = min(maxReadSize, maxContigSize)
        totShmem = 3 * (minSize + 1) * 2
        alignmentPad = 4 + (4 - totShmem % 4)
        @printf("Shared memory bytes: %d\n", totShmem + alignmentPad)
        @printf("sequences per stream (CUDA grid size): %d\n", blocksLaunched)
        @printf("minSize (CUDA block size): %d\n", minSize)

        launch_aa!(blocksLaunched, minSize, false, d)
        copyto!(h.ref_end, first + 1, d.ref_end, 1, blocksLaunched)
        copyto!(h.query_end, first + 1, d.query_end, 1, blocksLaunched)
        JACC.synchronize()

        # get_new_min_length
        maxA = 0; maxB = 0
        for k in 1:blocksLaunched
            maxB = max(maxB, Int(h.query_end[first + k]))
            maxA = max(maxA, Int(h.ref_end[first + k]))
        end
        newMin = maxB > maxA ? maxA : maxB

        launch_aa!(blocksLaunched, newMin, true, d)
        copyto!(h.ref_begin, first + 1, d.ref_start, 1, blocksLaunched)
        copyto!(h.query_begin, first + 1, d.query_start, 1, blocksLaunched)
        copyto!(h.top_scores, first + 1, d.scores, 1, blocksLaunched)
    end
    JACC.synchronize()
end

function main(args)
    length(args) == 3 || (println(stderr, "Usage: main.jl ref.fasta query.fasta out_file"); exit(1))
    contigs = read_fasta(args[1])  # G_sequencesA
    reads = read_fasta(args[2])    # G_sequencesB

    maxContigSize = maximum(ncodeunits, contigs)
    maxReadSize = maximum(ncodeunits, reads)
    totalAlignments = length(contigs)

    its = totalAlignments > 20000 ? ceil(Int, Float32(totalAlignments) / 20000) : 1
    leftOvers = totalAlignments % its
    stringsPerIt = totalAlignments ÷ its
    maxAlignments = stringsPerIt + leftOvers

    h = (ref_begin = zeros(Int16, totalAlignments), ref_end = zeros(Int16, totalAlignments),
         query_begin = zeros(Int16, totalAlignments), query_end = zeros(Int16, totalAlignments),
         top_scores = zeros(Int16, totalAlignments))
    d = (ref_start = JACC.array(Int16, maxAlignments), ref_end = JACC.array(Int16, maxAlignments),
         query_start = JACC.array(Int16, maxAlignments), query_end = JACC.array(Int16, maxAlignments),
         scores = JACC.array(Int16, maxAlignments),
         offset_ref = JACC.array(UInt32, maxAlignments), offset_query = JACC.array(UInt32, maxAlignments),
         strA = JACC.array(UInt8, maxContigSize * maxAlignments),
         strB = JACC.array(UInt8, maxReadSize * maxAlignments),
         encoding = JACC.array(encoding_matrix), scoring = JACC.array(scores_matrix))

    println("Number of loop iterations: ", its)

    # JIT warm-up, untimed: the whole loop once (its result lines go to stdout too
    # in CUDA's format; the results are recomputed identically below)
    redirect_stdout(devnull) do
        align_all!(h, d, reads, contigs, its, stringsPerIt, leftOvers, maxReadSize, maxContigSize)
    end
    ns = elapsed_ns(() -> align_all!(h, d, reads, contigs, its, stringsPerIt, leftOvers, maxReadSize, maxContigSize))

    print("Total Alignments:", totalAlignments, "\n",
          "Max Reference Size:", maxContigSize, "\n",
          "Max Query Size:", maxReadSize, "\n")
    @printf("Total loop iteration time (seconds):%g\n", ns * 1e-9)

    open(args[3], "w") do io
        for k in 1:length(reads)
            @printf(io, "%d\t%d\t%d\t%d\t%d\n", h.top_scores[k], h.ref_begin[k], Int(h.ref_end[k]) - 1,
                    h.query_begin[k], Int(h.query_end[k]) - 1)
        end
    end

    total_cells = 0
    for l in 1:length(reads)
        total_cells += ncodeunits(reads[l]) * ncodeunits(contigs[l])
    end
    println("Total Cells:", total_cells)
end

main(ARGS)
