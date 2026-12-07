# epistasis: exhaustive pairwise SNP epistasis detection (K2 score on binarized genotypes).
# Ported from epistasis-cuda (its reference.h CPU check). Usage: julia --project=../jacc-common main.jl <number of samples> <number of SNPs> <repeat>
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const FLT_MAX = floatmax(Float32)

# device version
@inline function gammafunction(n::UInt32)
    n == 0 && return 0.0f0
    return (Float32(n) + 0.5f0) * log(Float32(n)) - (Float32(n) - 1.0f0)
end

# host version (reference.h), with glibc logf/expf
function gamma_ref(n::UInt32)
    n == 0 && return 0.0f0
    logf(x) = ccall(:logf, Float32, (Float32,), x)
    expf(x) = ccall(:expf, Float32, (Float32,), x)
    return (Float32(n) + 0.5f0) * logf(Float32(n)) - (Float32(n) - 1.0f0) * logf(expf(1.0f0))
end

# Contingency counts of SNP pair (i, j) (0-based) for one phenotype; shared by kernel and reference.
@inline function counts(data, i::Int32, j::Int32, num_snp::Int32, PP::Int32, mask::UInt32)
    f0 = f1 = f2 = f3 = f4 = f5 = f6 = f7 = f8 = UInt32(0)
    si = i * Int32(2) + Int32(1)  # SNPi = &data[i * 2]
    sj = j * Int32(2) + Int32(1)
    last = Int32(2) * PP * num_snp - Int32(2) * num_snp
    p = Int32(0)
    while true
        @inbounds a0, a1 = data[si + p], data[si + p + Int32(1)]
        @inbounds b0, b1 = data[sj + p], data[sj + p + Int32(1)]
        di2 = ~(a0 | a1)
        dj2 = ~(b0 | b1)
        if p == last  # remainder
            di2 &= mask
            dj2 &= mask
        end
        f0 += count_ones(a0 & b0) % UInt32
        f1 += count_ones(a0 & b1) % UInt32
        f2 += count_ones(a0 & dj2) % UInt32
        f3 += count_ones(a1 & b0) % UInt32
        f4 += count_ones(a1 & b1) % UInt32
        f5 += count_ones(a1 & dj2) % UInt32
        f6 += count_ones(di2 & b0) % UInt32
        f7 += count_ones(di2 & b1) % UInt32
        f8 += count_ones(di2 & dj2) % UInt32
        p == last && break
        p += Int32(2) * num_snp
    end
    return (f0, f1, f2, f3, f4, f5, f6, f7, f8)
end

@inline function score_pair(gam, data_zeros, data_ones, i::Int32, j::Int32, num_snp::Int32,
                            PP_zeros::Int32, PP_ones::Int32, mask_zeros::UInt32, mask_ones::UInt32)
    ft0 = counts(data_zeros, i, j, num_snp, PP_zeros, mask_zeros)
    ft1 = counts(data_ones, i, j, num_snp, PP_ones, mask_ones)
    score = 0.0f0
    # unrolled: a loop indexing the count tuples spilled them to local memory (1.5x slower)
    @nexprs 9 k -> (score += gam(ft0[k] + ft1[k] + UInt32(1)) - gam(ft0[k]) - gam(ft1[k]))
    score = abs(score)
    score == 0.0f0 && (score = FLT_MAX)
    return score
end

@inline function epi_kernel(t, dev_data_zeros, dev_data_ones, dev_scores, num_snp::Int32,
                            PP_zeros::Int32, PP_ones::Int32, mask_zeros::UInt32, mask_ones::UInt32)
    i, j = divrem((t - 1) % Int32, num_snp)
    if j > i
        @inbounds dev_scores[t] = score_pair(gammafunction, dev_data_zeros, dev_data_ones, i, j, num_snp,
                                             PP_zeros, PP_ones, mask_zeros, mask_ones)
    end
    return nothing
end

function reference(data_zeros, data_ones, scores, num_snp, PP_zeros, PP_ones, mask_zeros, mask_ones)
    Threads.@threads for i in Int32(0):(num_snp - Int32(1))
        for j in (i + Int32(1)):(num_snp - Int32(1))
            scores[i * num_snp + j + 1] = score_pair(gamma_ref, data_zeros, data_ones, i, j, num_snp,
                                                     PP_zeros, PP_ones, mask_zeros, mask_ones)
        end
    end
end

function min_score(scores, nrows, ncols)
    # compute the minimum score on a host
    score = scores[1]
    solution = 0
    for i in 1:(nrows * ncols - 1)
        if score > scores[i + 1]
            score = scores[i + 1]
            solution = i
        end
    end
    return solution
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <number of samples> <number of SNPs> <repeat>")
        exit(1)
    end
    num_pac = parse(Int, args[1])    # #samples
    num_snp = parse(Int, args[2])    # #SNPs
    iteration = parse(Int, args[3])  # #kernel run

    g = CRand(100)
    SNP_Data = Vector{UInt8}(undef, num_pac * num_snp)
    Ph_Data = Vector{UInt8}(undef, num_pac)
    # generate SNPs between 0 and 2
    for i in 0:(num_pac - 1), j in 0:(num_snp - 1)
        SNP_Data[i * num_snp + j + 1] = crand(g) % 3
    end
    # generate phenotype between 0 and 1
    for i in 1:num_pac
        Ph_Data[i] = crand(g) % 2
    end

    # transpose the SNP data
    SNP_Data_trans = Vector{UInt8}(undef, num_pac * num_snp)
    for i in 0:(num_pac - 1), j in 0:(num_snp - 1)
        SNP_Data_trans[j * num_pac + i + 1] = SNP_Data[i * num_snp + j + 1]
    end

    phen_ones = count(==(1), Ph_Data)

    # transform SNP data to a binary format
    PP_zeros = ceil(Int, (1.0 * (num_pac - phen_ones)) / 32.0)
    PP_ones = ceil(Int, (1.0 * phen_ones) / 32.0)

    bin_data_zeros = zeros(UInt32, num_snp * PP_zeros * 2)
    bin_data_ones = zeros(UInt32, num_snp * PP_ones * 2)

    for i in 0:(num_snp - 1)
        x_zeros = -1
        x_ones = -1
        n_zeros = 0
        n_ones = 0
        for j in 0:(num_pac - 1)
            temp = Int(SNP_Data_trans[i * num_pac + j + 1])
            if Ph_Data[j + 1] == 1
                n_ones % 32 == 0 && (x_ones += 1)
                b = i * PP_ones * 2 + x_ones * 2 + 1
                # apply 1 shift left to 2 components
                bin_data_ones[b] <<= 1
                bin_data_ones[b + 1] <<= 1
                # insert '1' in correct component
                if temp == 0 || temp == 1
                    bin_data_ones[b + temp] |= 1
                end
                n_ones += 1
            else
                n_zeros % 32 == 0 && (x_zeros += 1)
                b = i * PP_zeros * 2 + x_zeros * 2 + 1
                bin_data_zeros[b] <<= 1
                bin_data_zeros[b + 1] <<= 1
                if temp == 0 || temp == 1
                    bin_data_zeros[b + temp] |= 1
                end
                n_zeros += 1
            end
        end
    end

    mask_zeros = 0xFFFFFFFF
    for x in (num_pac - phen_ones):(PP_zeros * 32 - 1)
        mask_zeros >>= 1
    end
    mask_ones = 0xFFFFFFFF
    for x in phen_ones:(PP_ones * 32 - 1)
        mask_ones >>= 1
    end

    # transpose the binary data structures
    bin_data_ones_trans = Vector{UInt32}(undef, num_snp * PP_ones * 2)
    for i in 0:(num_snp - 1), j in 0:(PP_ones - 1)
        bin_data_ones_trans[(j * num_snp + i) * 2 + 1] = bin_data_ones[(i * PP_ones + j) * 2 + 1]
        bin_data_ones_trans[(j * num_snp + i) * 2 + 2] = bin_data_ones[(i * PP_ones + j) * 2 + 2]
    end
    bin_data_zeros_trans = Vector{UInt32}(undef, num_snp * PP_zeros * 2)
    for i in 0:(num_snp - 1), j in 0:(PP_zeros - 1)
        bin_data_zeros_trans[(j * num_snp + i) * 2 + 1] = bin_data_zeros[(i * PP_zeros + j) * 2 + 1]
        bin_data_zeros_trans[(j * num_snp + i) * 2 + 2] = bin_data_zeros[(i * PP_zeros + j) * 2 + 2]
    end

    scores = fill(FLT_MAX, num_snp * num_snp)
    scores_ref = fill(FLT_MAX, num_snp * num_snp)

    d_data_zeros = JACC.array(bin_data_zeros_trans)
    d_data_ones = JACC.array(bin_data_ones_trans)
    d_scores = JACC.array(scores)

    # The original launches 64-thread blocks over a padded 2D grid; here one
    # work item per (i, j) of the num_snp x num_snp matrix.
    launch() = JACC.parallel_for(range = num_snp * num_snp, f = epi_kernel,
        args = (d_data_zeros, d_data_ones, d_scores, Int32(num_snp), Int32(PP_zeros), Int32(PP_ones),
                mask_zeros, mask_ones),
        threads = 64, shmem_size = 0, sync = false)

    launch()  # JIT warm-up (idempotent)
    ktime = elapsed_ns() do
        for _ in 1:iteration
            launch()
        end
    end
    @printf("Average kernel execution time: %g (s)\n", Float32(ktime * 1e-9) / iteration)

    copyto!(scores, d_scores)
    p1 = min_score(scores, num_snp, num_snp)

    reference(bin_data_zeros_trans, bin_data_ones_trans, scores_ref, Int32(num_snp),
              Int32(PP_zeros), Int32(PP_ones), mask_zeros, mask_ones)
    p2 = min_score(scores_ref, num_snp, num_snp)

    ok = (p1 == p2) && (abs(scores[p1 + 1] - scores_ref[p2 + 1]) < 1.0f-3)
    println(ok ? "PASS" : "FAIL")
end

main(ARGS)
