# ccs: Condition-dependent Correlation Subgroups biclustering.
# Ported from ccs-omp / ccs-cuda (one work item per base gene k, as CUDA's
# 1-thread blocks). Usage: main.jl -t <thr> -i <input> -o <output> -m <maxbcn> -p <type> -g <overlap> -r <repeat>
# CUDA's per-thread __shared__ arrays: s_genekj/s_geneij only cache `gene`
# (read directly here); s_vect becomes a per-work-item slice of a global array.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const mingene = 10
const minsample = 10
const MAXB = 1000
const C0 = UInt8('0')
const C1 = UInt8('1')

function print_usage()
    print("\n\t\tUsage: ./main\n" *
          "\t\t         -h [display this help message]\n" *
          "\t\t         -t threshold theta in a range 0.0 - 1.0\n" *
          "\t\t         -o output file\n" *
          "\t\t         -i input microarray expression file (processed data)\n" *
          "\t\t         -m optional parameter maximum expected biclusters in a range 1 - number_of_rows_in_input_data_matrix with a default 1000\n" *
          "\t\t         -g optional parameter minimum percentage of gene overlap between merged biclusters in a range 0-100 with a default 100 percent for full overlap\n" *
          "\t\t         -p optional output file format : 0 for standard format, 1 for BiBench bicluster format and default is 0\n")
end

# getmatrixsize: tabs in the header line, then the number of remaining lines
function getmatrixsize(infile)
    open(infile, "r") do io
        D = count(==('\t'), readline(io))
        n = count(_ -> true, eachline(io))
        return n, D
    end
end

# readgene: header tokens, then rows of id + D values; genes sorted by
# decreasing variance with the original's exchange sort (including its
# varn swap repeated D+1 times inside the column loop)
function readgene(infile, n, D)
    toks = split(read(infile, String))
    Hd = String.(toks[1:D+1])
    p = D + 1
    ids = Vector{String}(undef, n)
    indx = collect(0:n-1)
    x = [zeros(Float32, D + 1) for _ in 1:n]
    varn = zeros(Float32, n)
    for i in 1:n
        ids[i] = toks[p += 1]
        average = 0.0f0
        for j in 1:D
            x[i][j] = parse(Float32, toks[p += 1])
            average += x[i][j]
        end
        x[i][D+1] = average / D
        average = 0.0f0
        for j in 1:D
            average += (x[i][D+1] - x[i][j]) * (x[i][D+1] - x[i][j])
        end
        varn[i] = average / D
    end
    for i in 1:n-1, j in i+1:n
        if varn[i] < varn[j]
            ids[i], ids[j] = ids[j], ids[i]
            indx[i], indx[j] = indx[j], indx[i]
            for l in 1:D+1
                x[i][l], x[j][l] = x[j][l], x[i][l]
                varn[i], varn[j] = varn[j], varn[i]
            end
        end
    end
    return Hd, ids, indx, x
end

# ---- device ----

# Loop bodies of compute(); `one` is sample[j] == '1'. Each returns the new accumulators.
struct SumOp end
@inline (::SumOp)(acc, a, b, one) = one ? (acc[1] + a, acc[2]) : (acc[1], acc[2] + a)
struct SqOp
    c::Float32
    c_n::Float32
end
@inline (o::SqOp)(acc, a, b, one) = one ? (acc[1] + (o.c - a) * (o.c - a), acc[2]) :
                                          (acc[1], acc[2] + (o.c_n - a) * (o.c_n - a))
struct CrossOp
    sx::Float32
    sx_n::Float32
    sy::Float32
    sy_n::Float32
end
@inline function (o::CrossOp)(acc, a, b, one)
    if one
        return (acc[1] + (o.sx - a) * (o.sy - b), acc[2] + (o.sy - b) * (o.sy - b), acc[3], acc[4])
    else
        return (acc[1], acc[2], acc[3] + (o.sx_n - a) * (o.sy_n - b), acc[4] + (o.sy_n - b) * (o.sy_n - b))
    end
end

Base.@propagate_inbounds load4(x, o::Int32) = (x[o], x[o+Int32(1)], x[o+Int32(2)], x[o+Int32(3)])

# for j in 1:D: acc = op(acc, gene[ga+j], gene[gb+j], vect[voff+j] == '1'), with
# the loads unrolled by 4 as CUDA's `#pragma unroll 4` (a rolled loop waits on
# each load: 2.4x); the accumulation order is unchanged
@inline function unroll4(op, acc, gene, ga::Int32, gb::Int32, vect, voff::Int32, D::Int32)
    j = Int32(1)
    @inbounds begin
        while j + Int32(3) <= D
            a = load4(gene, ga + j)
            b = load4(gene, gb + j)
            v = load4(vect, voff + j)
            Base.Cartesian.@nexprs 4 t -> (acc = op(acc, a[t], b[t], v[t] == C1))
            j += Int32(4)
        end
        while j <= D
            acc = op(acc, gene[ga+j], gene[gb+j], vect[voff+j] == C1)
            j += Int32(1)
        end
    end
    return acc
end

# compute(): correlation of genes k and i over the samples marked '1' in
# vect[voff+1 .. voff+D] (r) and over the others (n_r)
@inline function compute(vect, voff::Int32, wid::Int32, k::Int32, i::Int32, D::Int32, gene)
    gk = k * (D + Int32(1))
    gi = i * (D + Int32(1))
    sx, sx_n = unroll4(SumOp(), (0.0f0, 0.0f0), gene, gk, gk, vect, voff, D)
    sx /= Float32(wid)
    sx_n /= Float32(D - wid)
    sxx, sxx_n = unroll4(SqOp(sx, sx_n), (0.0f0, 0.0f0), gene, gk, gk, vect, voff, D)
    sxx = sqrt(sxx)
    sxx_n = sqrt(sxx_n)
    sy, sy_n = unroll4(SumOp(), (0.0f0, 0.0f0), gene, gi, gi, vect, voff, D)
    sy /= Float32(wid)
    sy_n /= Float32(D - wid)
    sxy, syy, sxy_n, syy_n = unroll4(CrossOp(sx, sx_n, sy, sy_n), (0.0f0, 0.0f0, 0.0f0, 0.0f0),
                                     gene, gk, gi, vect, voff, D)
    syy = sqrt(syy)
    syy_n = sqrt(syy_n)
    return abs(sxy / (sxx * syy)), abs(sxy_n / (sxx_n * syy_n))
end

@inline function compute_bicluster(kk, gene, n::Int32, maxbcn::Int32, D::Int32, thr::Float32,
                                   maxbc_sample, maxbc_data, maxbc_score, maxbc_datacount,
                                   maxbc_samplecount, tmpbc_sample, tmpbc_data, s_vect)
    k = (kk - 1) % Int32
    k1 = k + Int32(1)
    sv = Int32(3) * D * k  # this work item's s_vect
    tmpbc_datacount = Int32(0)
    tmpbc_samplecount = Int32(0)
    @inbounds begin
        maxbc_score[k1] = 1.0f0
        maxbc_datacount[k1] = Int32(0)
        mean_k = gene[k*(D+Int32(1))+D+Int32(1)]
        for i in k+Int32(1):n-Int32(1)
            mean_i = gene[i*(D+Int32(1))+D+Int32(1)]
            wid_0 = Int32(0); wid_1 = Int32(0); wid_2 = Int32(0)
            for j in Int32(1):D
                genekj = gene[k*(D+Int32(1))+j]
                geneij = gene[i*(D+Int32(1))+j]
                if (genekj - mean_k) >= 0.0f0 && (geneij - mean_i) >= 0.0f0
                    s_vect[sv+j] = C1; s_vect[sv+D+j] = C0; s_vect[sv+Int32(2)*D+j] = C0
                    wid_0 += Int32(1)
                elseif (genekj - mean_k) < 0.0f0 && (geneij - mean_i) < 0.0f0
                    s_vect[sv+j] = C0; s_vect[sv+D+j] = C1; s_vect[sv+Int32(2)*D+j] = C0
                    wid_1 += Int32(1)
                elseif (genekj - mean_k) * (geneij - mean_i) < 0.0f0
                    s_vect[sv+j] = C0; s_vect[sv+D+j] = C0; s_vect[sv+Int32(2)*D+j] = C1
                    wid_2 += Int32(1)
                end
            end
            for vl in Int32(0):Int32(2)
                dif = Int32(0); tot = Int32(0)
                wid = vl == Int32(0) ? wid_0 : vl == Int32(1) ? wid_1 : wid_2
                wid > minsample || continue
                voff = sv + vl * D
                r, n_r = compute(s_vect, voff, wid, k, i, D, gene)
                if r > thr
                    tot += Int32(1)
                    n_r > thr && (dif += Int32(1))
                    for j in Int32(1):D
                        tmpbc_sample[k*D+j] = s_vect[voff+j]
                    end
                    for j in Int32(1):n
                        tmpbc_data[k*n+j] = C0
                    end
                    tmpbc_data[k*n+k1] = C1
                    tmpbc_data[k*n+i+Int32(1)] = C1
                    tmpbc_datacount = Int32(2)
                    tmpbc_samplecount = wid
                    for l in Int32(0):n-Int32(1)  # bicluster augmentation
                        if l != i && l != k
                            t_tot = Int32(0); t_dif = Int32(0)
                            for l_i in Int32(0):n-Int32(1)
                                if tmpbc_data[k*n+l_i+Int32(1)] == C1
                                    r2, n_r2 = compute(s_vect, voff, wid, l, l_i, D, gene)
                                    if r2 > thr
                                        t_tot += Int32(1)
                                    else
                                        t_tot = Int32(0)
                                        break
                                    end
                                    n_r2 > thr && (t_dif += Int32(1))
                                end
                            end
                            if t_tot > Int32(0)
                                tmpbc_data[k*n+l+Int32(1)] = C1
                                tmpbc_datacount += Int32(1)
                                tot += t_tot; dif += t_dif
                            end
                        end
                    end
                    jcc = tot > Int32(0) ? Float32(dif) / Float32(tot) : 1.0f0
                    if jcc < 0.01f0 && maxbc_datacount[k1] < tmpbc_datacount && tmpbc_datacount > mingene
                        maxbc_score[k1] = jcc
                        for j in Int32(1):n
                            maxbc_data[k*n+j] = tmpbc_data[k*n+j]
                        end
                        for j in Int32(1):D
                            maxbc_sample[k*D+j] = tmpbc_sample[k*D+j]
                        end
                        maxbc_datacount[k1] = tmpbc_datacount
                        maxbc_samplecount[k1] = tmpbc_samplecount
                    end
                end
            end
        end
    end
    return nothing
end

# ---- host (pair_cor.c, bicluster_pair_score.c, merge_bicluster.c, print_bicluster.c) ----

mutable struct Bicl
    sample::Vector{UInt8}
    data::Vector{UInt8}
    samplecount::Int32
    datacount::Int32
    score::Float32
end

function comput_r(sample, wid, k, i, D, x)
    sx = 0.0f0; sxx = 0.0f0; sy = 0.0f0; sxy = 0.0f0; syy = 0.0f0
    sx_n = 0.0f0; sxx_n = 0.0f0; sy_n = 0.0f0; sxy_n = 0.0f0; syy_n = 0.0f0
    gk = x[k]; gi = x[i]
    for j in 1:D
        if sample[j] == C1
            sx += gk[j]
        else
            sx_n += gk[j]
        end
    end
    sx /= Float32(wid)
    sx_n /= Float32(D - wid)
    for j in 1:D
        if sample[j] == C1
            sxx += (sx - gk[j]) * (sx - gk[j])
        else
            sxx_n += (sx_n - gk[j]) * (sx_n - gk[j])
        end
    end
    sxx = sqrt(sxx); sxx_n = sqrt(sxx_n)
    for j in 1:D
        if sample[j] == C1
            sy += gi[j]
        else
            sy_n += gi[j]
        end
    end
    sy /= Float32(wid)
    sy_n /= Float32(D - wid)
    for j in 1:D
        if sample[j] == C1
            sxy += (sx - gk[j]) * (sy - gi[j])
            syy += (sy - gi[j]) * (sy - gi[j])
        else
            sxy_n += (sx_n - gk[j]) * (sy_n - gi[j])
            syy_n += (sy_n - gi[j]) * (sy_n - gi[j])
        end
    end
    syy = sqrt(syy); syy_n = sqrt(syy_n)
    return abs(sxy / (sxx * syy)), abs(sxy_n / (sxx_n * syy_n))
end

function between_bicluster_correlation(x, bc, nw, old, n, D, thr::Float64)
    g = [(bc[nw].data[i] == C1 || bc[old].data[i] == C1) ? C1 : C0 for i in 1:n]
    xs = [(bc[nw].sample[i] == C1 || bc[old].sample[i] == C1) ? C1 : C0 for i in 1:D]
    tc = count(==(C1), xs)
    total = 0; mintotal = 0; dif = 0; un = 0
    for i in 1:n
        g[i] == C1 || continue
        for l in i+1:n
            g[l] == C1 || continue
            r, n_r = comput_r(xs, tc, i, l, D, x)
            r > thr && (total += 1)
            n_r > thr && (mintotal += 1)
            (r > thr && n_r > thr) && (dif += 1)
            (r > thr || n_r > thr) && (un += 1)
        end
    end
    score = (un > 0 && total > mintotal) ? Float32(dif) / Float32(un) : 1.0f0
    return Float64(score)
end

function mergebcl(bc, nw, old, n, D, score::Float64)
    for i in 1:n
        if bc[old].data[i] == C1 && bc[nw].data[i] == C0
            bc[nw].data[i] = C1
            bc[nw].datacount += 1
        end
    end
    for i in 1:D
        if bc[old].sample[i] == C1 && bc[nw].sample[i] == C0
            bc[nw].sample[i] = C1
            bc[nw].samplecount += 1
        end
    end
    bc[old].score = 1.0f0
    bc[nw].score = Float32(score)
    @printf("Bicluster %d and %d are merged. New score=%lf ...\n", nw - 1, old - 1, score)
end

function printbicluster(out, x, ids, indx, Hd, n, D, maxbcn, thr::Float64, bc, print_type, overlap::Float32)
    for k in 1:maxbcn
        bc[k].score >= 0.01 && continue
        for kk in k+1:maxbcn
            (bc[kk].score >= 0.01 || k == kk) && continue
            common = 0; uni = 0
            for i in 1:n
                (bc[k].data[i] == C1 && bc[kk].data[i] == C1) && (common += 1)
                (bc[k].data[i] == C1 || bc[kk].data[i] == C1) && (uni += 1)
            end
            observed = Float32(common) / Float32(uni)
            observed = Float32(observed * 100.0)
            score = if observed >= overlap && observed < 100.0
                Float32(between_bicluster_correlation(x, bc, k, kk, n, D, thr))
            elseif observed == 100.0
                bc[k].score
            else
                1.0f0
            end
            score < 0.01 && mergebcl(bc, k, kk, n, D, Float64(score))
        end
    end
    for k in 1:maxbcn
        b = bc[k]
        if b.score < 0.01 && b.datacount > mingene && b.samplecount > minsample
            if print_type == 0
                @printf(out, "%d\t%d\t %f\n", b.datacount, b.samplecount, b.score)
                for i in 1:n
                    b.data[i] == C1 && @printf(out, "%s ", ids[i])
                end
                @printf(out, "\n")
                for j in 1:D
                    b.sample[j] == C1 && @printf(out, "%s ", Hd[j+1])
                end
                @printf(out, "\n")
            else
                for i in 1:n
                    b.data[i] == C1 && @printf(out, "%d ", indx[i])
                end
                @printf(out, "\n")
                for j in 1:D
                    b.sample[j] == C1 && @printf(out, "%d ", j - 1)
                end
                @printf(out, "\n\n")
            end
        end
    end
end

function launch!(gene, n, maxbcn, D, thr, bufs)
    JACC.parallel_for(range = maxbcn, f = compute_bicluster,
                      args = (gene, Int32(n), Int32(maxbcn), Int32(D), thr, bufs...),
                      threads = 1, sync = false, shmem_size = 0)
end

function main(args)
    maxbcn = MAXB; print_type = 0; repeat = 0
    thr = 0.0f0; overlap = 100.0f0
    infile = nothing; outfile = nothing
    errflag = 0
    # getopt("ht:m:r:i:p:o:g:?")
    a = 1
    while a <= length(args)
        arg = args[a]
        if length(arg) >= 2 && arg[1] == '-'
            c = arg[2]
            if c == 'h'
                print_usage(); exit(0)
            elseif c in "tmripog"
                if length(arg) > 2
                    val = arg[3:end]
                elseif a < length(args)
                    val = args[a += 1]
                else
                    @printf("Option -%c requires an operand\n", c); errflag += 1; break
                end
                c == 't' && (thr = Float32(something(tryparse(Float64, val), 0.0)))
                c == 'm' && (maxbcn = something(tryparse(Int, val), 0))
                c == 'r' && (repeat = something(tryparse(Int, val), 0))
                c == 'g' && (overlap = Float32(something(tryparse(Float64, val), 0.0)))
                c == 'p' && (print_type = something(tryparse(Int, val), 0))
                c == 'i' && (infile = val)
                c == 'o' && (outfile = val)
            else
                println(stderr, "Unrecognized option: -", c); errflag += 1
            end
        end
        a += 1
    end

    thr == 0 && println(stderr, "***** WARNING: Threshold Theta (corr coeff) value assumed to be ZERO (0)")
    out = stdout
    if outfile === nothing
        println(stderr, "***** WARNING: Output file assumed to be STDOUT")
    else
        try
            out = open(outfile, "w")
        catch
            println(stderr, "***** ERROR: Unable to open Output file ", outfile)
            errflag += 1
        end
    end
    (thr < 0 || thr > 1) && println(stderr, "***** ERROR: Threshold Theta (corr coeff) must be between 0.0-1.0")
    if infile === nothing
        println(stderr, "***** ERROR: Input file not defined")
        errflag += 1
    elseif !isfile(infile)
        println(stderr, "***** ERROR: Unable to open Input ", infile)
        errflag += 1
    end
    if errflag > 0
        print_usage(); exit(1)
    end

    n, D = getmatrixsize(infile)
    @printf("Number of rows=%d\tNumber of columns=%d\n", n, D)
    maxbcn > n && (maxbcn = n)

    Hd, ids, indx, x = readgene(infile, n, D)

    # device buffers and an untimed JIT warm-up launch, before the
    # original's "Elapsed time" clock starts
    d_gene = JACC.array(Float32, n * (D + 1))
    d_bc_score = JACC.array(Float32, maxbcn)
    d_bc_datacount = JACC.array(Int32, maxbcn)
    d_bc_samplecount = JACC.array(Int32, maxbcn)
    d_bc_sample = JACC.zeros(UInt8, D * maxbcn)
    d_bc_sample_tmp = JACC.zeros(UInt8, D * maxbcn)
    d_bc_data = JACC.zeros(UInt8, n * maxbcn)
    d_bc_data_tmp = JACC.zeros(UInt8, n * maxbcn)
    d_vect = JACC.zeros(UInt8, 3 * D * maxbcn)
    bufs = (d_bc_sample, d_bc_data, d_bc_score, d_bc_datacount, d_bc_samplecount,
            d_bc_sample_tmp, d_bc_data_tmp, d_vect)
    h_gene = reduce(vcat, x)
    copyto!(d_gene, h_gene)
    launch!(d_gene, n, maxbcn, D, thr, bufs)
    JACC.synchronize()

    start = time_ns()
    copyto!(d_gene, h_gene)
    ktime = elapsed_ns() do
        for _ in 1:repeat
            launch!(d_gene, n, maxbcn, D, thr, bufs)
        end
    end
    @printf("Average kernel execution time %f (s)\n", Float32(ktime) * 1.0f-9 / repeat)

    score = Array(d_bc_score)
    datacount = Array(d_bc_datacount)
    samplecount = Array(d_bc_samplecount)
    sample_tmp = Array(d_bc_sample_tmp)
    data_tmp = Array(d_bc_data_tmp)
    # the original copies the *_tmp buffers (last candidate), not maxbc_*
    bicluster = [Bicl(sample_tmp[D*i+1:D*i+D], data_tmp[n*i+1:n*i+n], samplecount[i+1],
                      datacount[i+1], score[i+1]) for i in 0:maxbcn-1]

    printbicluster(out, x, ids, indx, Hd, n, D, maxbcn, Float64(thr), bicluster, print_type, overlap)

    elapsed = Float32(time_ns() - start) * 1.0f-9
    @printf("Elapsed time = %f (s)\n", elapsed)
    print_type == 0 && @printf(out, "\n\nElapsed time = %f s\n", elapsed)
    out === stdout || close(out)
end

main(ARGS)
