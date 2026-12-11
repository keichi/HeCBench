# diamond: tantan low-complexity masking of translated (blastx) query sequences.
# Ported from diamond-cuda (masking.cu). Only the query loading (FASTQ/FASTA,
# optionally gzipped, 6-frame translation) and the masking stage, which holds
# the GPU kernel and the benchmark's check, are ported; the rest of the DIAMOND
# aligner (database, seeding, alignment, output file) is CPU code and is not.
# Usage: julia --project=../jacc-common main.jl blastx -q <reads> [other DIAMOND options, ignored]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const amino_alphabet = "ARNDCQEGHILKMFPSTWYVBJZX*"
const MASK_CHAR = UInt8(23)       # amino_acid_traits mask char
const STOP = UInt8(24)            # from_char('*')
const MSIZE = 64                  # Masking::size
const SEQ_LEN = 33

# ---------------------------------------------------------------------------
# Input: nucleotide_traits ("ACGTN", mask 4, ignore "MRWSYKVHDBX")
function nucleotide_table()
    t = fill(0xff, 256)
    for (i, c) in enumerate("ACGTN")
        t[UInt8(c)+1] = i - 1; t[UInt8(lowercase(c))+1] = i - 1
    end
    for c in "MRWSYKVHDBX"
        t[UInt8(c)+1] = 4; t[UInt8(lowercase(c))+1] = 4
    end
    return t
end

# Line reader over a plain or gzipped file (Input_stream), with one line of putback
mutable struct Lines
    gz::Ptr{Cvoid}
    io::Union{IO, Nothing}
    buf::Vector{UInt8}
    back::Union{String, Nothing}
end
function Lines(path)
    if endswith(path, ".gz")
        f = ccall((:gzopen, "libz.so.1"), Ptr{Cvoid}, (Cstring, Cstring), path, "rb")
        f == C_NULL && error("Error opening file ", path)
        return Lines(f, nothing, Vector{UInt8}(undef, 1 << 20), nothing)
    end
    return Lines(C_NULL, open(path), UInt8[], nothing)
end
function nextline(l::Lines)
    if l.back !== nothing
        s = l.back; l.back = nothing; return s
    end
    l.io !== nothing && return eof(l.io) ? nothing : readline(l.io)
    r = ccall((:gzgets, "libz.so.1"), Ptr{UInt8}, (Ptr{Cvoid}, Ptr{UInt8}, Cint), l.gz, l.buf, length(l.buf))
    r == C_NULL && return nothing
    return chomp(unsafe_string(pointer(l.buf)))
end
function Base.close(l::Lines)
    l.io !== nothing ? close(l.io) : ccall((:gzclose, "libz.so.1"), Cint, (Ptr{Cvoid},), l.gz)
end

# FASTQ_format / FASTA_format::get_seq; calls f(seq) for each record
function read_seqs(f, path)
    nt = nucleotide_table()
    seq = UInt8[]
    function conv!(line)
        for c in codeunits(line)
            v = nt[c+1]
            v == 0xff && error("Invalid character (", Char(c), ") in sequence")
            push!(seq, v)
        end
    end
    src = Lines(path)
    line = nextline(src)
    (line === nothing || isempty(line)) && error("Error detecting input file format. First line seems to be blank.")
    fastq = startswith(line, "@")
    if !fastq && !startswith(line, ">")
        error("Error detecting input file format. First line must begin with '>' (FASTA) or '@' (FASTQ).")
    end
    src.back = line
    while true
        line = nextline(src)
        while line !== nothing && isempty(line); line = nextline(src); end
        line === nothing && break
        empty!(seq)
        if fastq
            startswith(line, "@") || error("FASTQ format error: Missing '@' at record start.")
            conv!(something(nextline(src), ""))
            plus = something(nextline(src), "")
            startswith(plus, "+") || error("FASTQ format error: Missing '+' line in record.")
            nextline(src)
        else
            startswith(line, ">") || error("FASTA format error: Missing '>' at record start.")
            while (line = nextline(src)) !== nothing
                isempty(line) && continue
                if startswith(line, ">")
                    src.back = line; break
                end
                conv!(line)
            end
        end
        f(seq)
    end
    close(src)
end

# Translator::init(1)
function translator_tables()
    code = "FFLLSSSSYY**CC*WLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
    aa(c) = UInt8(findfirst(==(c), amino_alphabet) - 1)
    idx = (2, 1, 3, 0); rev = (3, 2, 1, 0, 4)
    lookup = fill(MASK_CHAR, 5, 5, 5); lookupReverse = fill(MASK_CHAR, 5, 5, 5)
    for i in 0:3, j in 0:3, k in 0:3
        lookup[i+1, j+1, k+1] = aa(code[idx[i+1]*16 + idx[j+1]*4 + idx[k+1] + 1])
        lookupReverse[i+1, j+1, k+1] = aa(code[idx[rev[i+1]+1]*16 + idx[rev[j+1]+1]*4 + idx[rev[k+1]+1] + 1])
    end
    for i in 1:4, j in 1:4
        allequal(lookup[i, j, 1:4]) && (lookup[i, j, 5] = lookup[i, j, 1])
        allequal(lookupReverse[i, j, 1:4]) && (lookupReverse[i, j, 5] = lookupReverse[i, j, 1])
    end
    return lookup, lookupReverse
end

function translate(dna, lookup, lookupReverse)
    L = length(dna)
    aa(pos) = lookup[dna[pos+1]+1, dna[pos+2]+1, dna[pos+3]+1]
    aar(pos) = lookupReverse[dna[pos+3]+1, dna[pos+2]+1, dna[pos+1]+1]
    p = [Vector{UInt8}(undef, d) for d in (L ÷ 3, (L - 1) ÷ 3, (L - 2) ÷ 3, L ÷ 3, (L - 1) ÷ 3, (L - 2) ÷ 3)]
    r = L - 2; pos = 0; i = 1
    while r > 2
        p[1][i] = aa(pos); pos += 1; r -= 1; p[4][i] = aar(r)
        p[2][i] = aa(pos); pos += 1; r -= 1; p[5][i] = aar(r)
        p[3][i] = aa(pos); pos += 1; r -= 1; p[6][i] = aar(r)
        i += 1
    end
    if r > 0
        p[1][i] = aa(pos); pos += 1; r -= 1; p[4][i] = aar(r)
    end
    if r > 0
        p[2][i] = aa(pos); p[5][i] = aar(r)
    end
    return p
end

get_run_len(length) = length < 30 ? 1 : (length < 100 ? 20 : 40)

# load_seqs + push_seq (blastx, both strands): 6 frames per read, stored
# back to back (Sequence_set) with their lengths
function load_queries(path)
    lookup, lookupReverse = translator_tables()
    data = UInt8[]; lens = Int[]
    read_seqs(path) do seq
        isempty(seq) && return
        if length(seq) < 2
            append!(lens, (0, 0, 0, 0, 0, 0))
            return
        end
        proteins = translate(seq, lookup, lookupReverse)
        runLen = get_run_len(length(seq) ÷ 3)
        set = 0
        for i in 0:5
            s = length(proteins[i+1]); p = 0
            # the original reads proteins[i][s] before testing j == s (past the end); test j == s first
            for j in 0:s
                if j == s || proteins[i+1][j+1] == STOP
                    (j - p) >= runLen && (set |= 1 << i)
                    p = j + 1
                end
            end
        end
        for j in 0:5
            pj = proteins[j+1]
            (set & (1 << j)) != 0 ? append!(data, pj) : append!(data, Iterators.repeated(MASK_CHAR, length(pj)))
            push!(lens, length(pj))
        end
    end
    return data, lens
end

# BLOSUM62 scores (25 x 25, alphabet order) from the DIAMOND sources
function blosum62()
    src = read(joinpath(@__DIR__, "..", "diamond-sycl", "src", "blast", "sm_blosum62.c"), String)
    body = match(r"s_Blosum62PSM\[25 \* 25\] = \{(.*?)\};"s, src).captures[1]
    body = replace(body, r"/\*.*?\*/"s => "")
    v = [parse(Int, m.match) for m in eachmatch(r"-?\d+", body)]
    @assert length(v) == 625
    return v
end

# ---------------------------------------------------------------------------
# tantale::maskSequences (CPU reference)
@inline function firstRepeatOffsetProb(probMult::Float64, maxRepeatOffset)
    if probMult < 1 || probMult > 1
        return (1 - probMult) / (1 - probMult^Float64(maxRepeatOffset))
    else
        return 1.0 / maxRepeatOffset
    end
end

function tantale_mask!(seq::AbstractVector{UInt8}, maxRepeatOffset, lrm::Matrix{Float64},
                       repeatProb, repeatEndProb, repeatOffsetProbDecay, maskTable)
    size = length(seq)
    probabilities = Vector{Float32}(undef, size)
    b2b = 1 - repeatProb
    f2f0 = 1 - repeatEndProb
    f2b = repeatEndProb
    b2fGrowth = 1 / repeatOffsetProbDecay
    b2fLast = repeatProb * firstRepeatOffsetProb(b2fGrowth, maxRepeatOffset)
    b2fLast_inv = 1 / b2fLast
    p = b2fLast
    pow_lkp = Vector{Float64}(undef, maxRepeatOffset)
    for i in 1:maxRepeatOffset
        pow_lkp[i] = p
        p *= b2fGrowth
    end
    scaleStepSize = 16
    scaleFactors = Vector{Float64}(undef, size ÷ scaleStepSize)
    fg = zeros(Float64, maxRepeatOffset)

    # calcRepeatProbs
    backgroundProb = 1.0
    for k in 0:size-1
        v0 = seq[k+1]
        k_cap = min(k, maxRepeatOffset)
        pad1 = k_cap - 1; pad2 = maxRepeatOffset - k_cap; pad3 = k - k_cap
        accu = 0.0
        for i in 0:k_cap-1
            idx1 = pad1 - i; idx2 = pad2 + i; idx3 = pad3 + i
            v1 = seq[idx3+1]
            accu += fg[idx1+1]
            fg[idx1+1] = ((f2f0 * fg[idx1+1]) + (backgroundProb * pow_lkp[idx2+1])) * lrm[v0+1, v1+1]
        end
        backgroundProb = (backgroundProb * b2b) + (accu * f2b)
        if k % scaleStepSize == scaleStepSize - 1
            scale = 1 / backgroundProb
            scaleFactors[k ÷ scaleStepSize + 1] = scale
            for i in 1:k_cap
                fg[i] = fg[i] * scale
            end
            backgroundProb = 1.0
        end
        probabilities[k+1] = Float32(backgroundProb)
    end
    accu = 0.0
    for i in 1:maxRepeatOffset
        accu += fg[i]
        fg[i] = f2b
    end
    fTot = backgroundProb * b2b + accu * f2b
    backgroundProb = b2b
    fTot_inv = 1 / fTot
    for k in size-1:-1:0
        nonRepeatProb = probabilities[k+1] * backgroundProb * fTot_inv
        probabilities[k+1] = 1 - Float32(nonRepeatProb)
        k_cap = min(k, maxRepeatOffset)
        if k % scaleStepSize == scaleStepSize - 1
            scale = scaleFactors[k ÷ scaleStepSize + 1]
            for i in 1:k_cap
                fg[i] = fg[i] * scale
            end
            backgroundProb *= scale
        end
        c0 = f2b * backgroundProb
        v0 = seq[k+1]
        accu = 0.0
        for i in 0:k_cap-1
            v1 = seq[k-(i+1)+1]
            f = fg[i+1] * lrm[v0+1, v1+1]
            accu += pow_lkp[k_cap-(i+1)+1] * f
            fg[i+1] = c0 + f2f0 * f
        end
        # k == 0 reads ar_1[maxRepeatOffset], one past the end, in the original (also in the
        # kernel); accu is 0 there, so use 0 for that factor
        p = k > maxRepeatOffset ? 1.0 : (k == 0 ? 0.0 : pow_lkp[maxRepeatOffset-k+1] * b2fLast_inv)
        backgroundProb = (b2b * backgroundProb) + accu * p
    end
    bTot = backgroundProb
    abs(fTot - bTot) > max(fTot, bTot) / 1e6 && print(stderr, "tantan: warning: possible numeric inaccuracy\n")

    # maskProbableLetters
    for i in 1:size
        if probabilities[i] >= 0.5
            seq[i] = maskTable[seq[i]+1]
        end
    end
end

# ---------------------------------------------------------------------------
# maskSequences kernel: one work item per 33-letter sequence. The per-thread
# arrays foregroundProbs[50] and probabilities[33] live in global scratch,
# interleaved by work item; scaleFactors[2] are two scalars; ar_1[] (the same
# for every thread) is computed once on the host with the same products.
@inline function maskSequences(gid, seqs, likelihoodRatioMatrix, maskTable, size::Int32,
        maxRepeatOffset::Int32, b2b::Float64, f2f0::Float64, f2b::Float64, b2fLast_inv::Float64,
        pow_lkp, fg, probabilities, off::Int32, n::Int32)
    g = (gid - 1) % Int32           # item within the batch (scratch index)
    base = (off + g) * Int32(SEQ_LEN)
    @inline seqAt(k) = @inbounds seqs[base + k + 1] % Int32
    @inline fgi(i) = i * n + g + 1
    @inline pri(k) = k * n + g + 1
    # the original indexes the 64-wide matrix with stride `size` (33)
    @inline lrm(v0, v1) = @inbounds likelihoodRatioMatrix[v0 * size + v1 + 1]
    scaleStepSize = Int32(16)
    sf0 = 0.0; sf1 = 0.0

    @inbounds begin
        for i in Int32(0):maxRepeatOffset-Int32(1)
            fg[fgi(i)] = 0.0
        end

        backgroundProb = 1.0
        for k in Int32(0):size-Int32(1)
            v0 = seqAt(k)
            k_cap = k < maxRepeatOffset ? k : maxRepeatOffset
            pad1 = k_cap - Int32(1); pad2 = maxRepeatOffset - k_cap; pad3 = k - k_cap
            accu = 0.0
            for i in Int32(0):k-Int32(1)
                idx1 = pad1 - i; idx2 = pad2 + i; idx3 = pad3 + i
                v1 = seqAt(idx3)
                f = fg[fgi(idx1)]
                accu += f
                fg[fgi(idx1)] = muladd(f2f0, f, backgroundProb * pow_lkp[idx2+1]) * lrm(v0, v1)
            end
            backgroundProb = muladd(backgroundProb, b2b, accu * f2b)
            if k % scaleStepSize == scaleStepSize - Int32(1)
                scale = 1 / backgroundProb
                if k ÷ scaleStepSize == 0
                    sf0 = scale
                else
                    sf1 = scale
                end
                for i in Int32(0):k_cap-Int32(1)
                    fg[fgi(i)] = fg[fgi(i)] * scale
                end
                backgroundProb = 1.0
            end
            probabilities[pri(k)] = Float32(backgroundProb)
        end

        accu = 0.0
        for i in Int32(0):maxRepeatOffset-Int32(1)
            accu += fg[fgi(i)]
            fg[fgi(i)] = f2b
        end
        fTot = muladd(backgroundProb, b2b, accu * f2b)
        backgroundProb = b2b
        fTot_inv = 1 / fTot
        for k in size-Int32(1):Int32(-1):Int32(0)
            nonRepeatProb = Float32(probabilities[pri(k)] * backgroundProb * fTot_inv)
            probabilities[pri(k)] = 1.0f0 - nonRepeatProb
            k_cap = min(k, maxRepeatOffset)
            if k % scaleStepSize == scaleStepSize - Int32(1)
                scale = k ÷ scaleStepSize == 0 ? sf0 : sf1
                for i in Int32(0):k_cap-Int32(1)
                    fg[fgi(i)] = fg[fgi(i)] * scale
                end
                backgroundProb *= scale
            end
            c0 = f2b * backgroundProb
            v0 = seqAt(k)
            accu = 0.0
            for i in Int32(0):k_cap-Int32(1)
                v1 = seqAt(k - (i + Int32(1)))
                f = fg[fgi(i)] * lrm(v0, v1)
                accu = muladd(pow_lkp[k_cap-(i+Int32(1))+1], f, accu)
                fg[fgi(i)] = muladd(f2f0, f, c0)
            end
            p = k > maxRepeatOffset ? 1.0 : (k == Int32(0) ? 0.0 : pow_lkp[maxRepeatOffset-k+1] * b2fLast_inv)
            backgroundProb = muladd(b2b, backgroundProb, accu * p)
        end

        # maskProbableLetters
        for i in Int32(0):size-Int32(1)
            if probabilities[pri(i)] >= 0.5
                seqs[base + i + 1] = maskTable[seqs[base + i + 1] + 1]
            end
        end
    end
    return nothing
end

# Masking::call_opt(Sequence_set&): device part, timed from allocation to copy back.
# The per-item scratch would not fit for all items at once: launch in batches.
const BATCH = 1 << 20

function mask_device!(seqs_device::Vector{UInt8}, seqs_len, probMat_device, mask_table_device)
    size = SEQ_LEN
    maxRepeatOffset = 50
    repeatProb = 0.005
    repeatEndProb = 0.05
    repeatOffsetProbDecay = 0.9
    b2b = 1 - repeatProb
    f2f0 = 1 - repeatEndProb
    f2b = repeatEndProb
    b2fGrowth = 1 / repeatOffsetProbDecay
    b2fLast = repeatProb * firstRepeatOffsetProb(b2fGrowth, maxRepeatOffset)
    b2fLast_inv = 1 / b2fLast
    ar_1 = Vector{Float64}(undef, maxRepeatOffset)
    p = b2fLast
    for i in 1:maxRepeatOffset
        ar_1[i] = p
        p *= b2fGrowth
    end

    d_seqs = JACC.array(seqs_device)
    d_maskTable = JACC.array(mask_table_device[1:size])        # cudaMemcpy of `size` (33) bytes
    d_probMat = JACC.array(probMat_device[1:size*size])        # and of size * size doubles
    d_pow = JACC.array(ar_1)
    nb = min(seqs_len, BATCH)
    d_fg = JACC.array(Float64, maxRepeatOffset * nb)
    d_prob = JACC.array(Float32, size * nb)

    for off in 0:nb:seqs_len-1
        JACC.parallel_for(range = min(nb, seqs_len - off), f = maskSequences,
            args = (d_seqs, d_probMat, d_maskTable, Int32(size), Int32(maxRepeatOffset),
                    b2b, f2f0, f2b, b2fLast_inv, d_pow, d_fg, d_prob, Int32(off), Int32(nb)),
            threads = 128, sync = false, shmem_size = 0)
    end

    copyto!(seqs_device, d_seqs)
    foreach(finalize, (d_seqs, d_maskTable, d_probMat, d_pow, d_fg, d_prob))
end

function main(args)
    qi = findfirst(a -> a == "-q" || a == "--query", args)
    if isempty(args) || args[1] != "blastx" || qi === nothing || qi == length(args)
        println(stderr, "Usage: main.jl blastx -q <query file> [...]  (only the query masking stage is ported)")
        exit(1)
    end
    println(stderr, "note: only DIAMOND's query loading and masking stage is ported; no alignment is run")
    data, lens = load_queries(args[qi+1])
    n = length(lens)
    starts = cumsum(lens) .- lens  # 0-based offset of each sequence

    # Masking::Masking(BLOSUM62, gap open 11, extend 1)
    lambda = 0.267
    scores = blosum62()
    lrm = zeros(Float64, MSIZE, MSIZE)  # entries beyond the alphabet are uninitialised in the original: zero here
    for i in 0:24, j in 0:24
        lrm[i+1, j+1] = exp(lambda * scores[i*25+j+1])
    end
    mask_table_x = fill(MASK_CHAR, MSIZE)

    # mask_seqs: CPU (tantale) in place, 1 thread (-p1)
    full = get(ENV, "DIAMOND_FULLCHECK", "") == "yes"  # scratch diagnostics, not part of the original
    full && (orig = copy(data))
    println("Timing the mask sequences on CPU...")
    t = time_ns()
    for i in 1:n
        tantale_mask!(view(data, starts[i]+1:starts[i]+lens[i]), 50, lrm, 0.005, 0.05, 0.9, mask_table_x)
    end
    @printf("Total time (maskSequences) on the CPU = %g s\n", (time_ns() - t) / 1e9)

    # Masking::call_opt(seqs): the device masks the sequences the CPU pass already masked
    total = length(data)
    @printf("There are %d sequences and the total sequence length is %d\n", n, total)
    # the kernel assumes 33 letters per sequence; pad so shorter sets stay in bounds
    seqs_device = vcat(data, zeros(UInt8, max(0, n * SEQ_LEN - total)))
    probMat_device = vec(permutedims(lrm))  # row-major, stride 64
    mask_table_device = mask_table_x

    # JIT warm-up on a copy of the first sequence
    n > 0 && mask_device!(seqs_device[1:SEQ_LEN], 1, probMat_device, mask_table_device)
    JACC.synchronize()

    println("Timing the mask sequences on device...")
    t = time_ns()
    mask_device!(seqs_device, n, probMat_device, mask_table_device)
    @printf("Total time (maskSequences) on the device = %g s\n", (time_ns() - t) / 1e9)

    println("Verify the sequences...")
    error = 0
    for i in 1:n
        p = starts[i]; len = lens[i]
        # strncmp: compares up to the first NUL byte (letter 'A' is 0)
        same = true
        for j in 1:len
            if seqs_device[p+j] != data[p+j]
                same = false; break
            end
            data[p+j] == 0 && break
        end
        if !same
            @printf("error at i=%d  length=%d\n", i - 1, len)
            print("host=")
            for j in 1:len; @printf("%02d", data[p+j]); end
            print("\ndevice=")
            for j in 1:len; @printf("%02d", seqs_device[(i-1)*33+j]); end
            print("\n")
            error += 1
        end
    end
    error == 0 && println("Success")
    if full
        println(stderr, "full compare mismatches: ", count(i -> seqs_device[i] != data[i], 1:total),
                ", CPU-masked letters: ", count(==(MASK_CHAR), data) - count(==(MASK_CHAR), orig))
    end
end

main(ARGS)
