# gerbil: k-mer counter (Gerbil 1.12). Reads FASTQ (gzip via libz.so.1, as the
# original links zlib), counts canonical k-mers in a GPU hash table and writes
# those occurring at least `-l` times in Gerbil's binary output format.
# Ported from gerbil-cuda. Usage: julia --project=../jacc-common main.jl
#   [-k <k>] [-l <min count>] [-d] [-i] [-g] [-o gerbil|none] <input> <temp> <output>
# (-m, -e, -f, -t are accepted and ignored; <temp> is not used).
#
# Whole application with one GPU stage: ported are the input path (FASTQ
# parse, base coding of SequenceSplitter's baseToByteA, k-mer extraction and
# normalization of KMer<K, B, 8, 1>), the GPU counting (AddKernel's
# linear-probing hash table, here one item per k-mer with an atomic
# compare-and-swap instead of a subwarp per key), the threshold and the output
# (KmcBundle's count byte(s) + (K+3)/4 big-endian k-mer bytes). Not ported:
# stage 1's minimizer/super-mer split into 512 temporary files, the CPU
# hashers and the CPU/GPU work distribution: the port counts every k-mer on
# the GPU in one table, so the output order differs (the k-mer/count set
# is the same). Only k <= 32 (one 64-bit word).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const EMPTY = typemax(UInt64)   # never a k-mer: k <= 32 leaves a k-mer < 2^64 - 1 unless k == 32 and all T

# --- input ---
function readall_gz(path)
    endswith(path, ".gz") || return read(path)
    f = ccall((:gzopen, "libz.so.1"), Ptr{Cvoid}, (Cstring, Cstring), path, "rb")
    f == C_NULL && error("unable to open file '$path'")
    out = UInt8[]; buf = Vector{UInt8}(undef, 1 << 24)
    while true
        n = ccall((:gzread, "libz.so.1"), Cint, (Ptr{Cvoid}, Ptr{UInt8}, Cuint), f, buf, length(buf))
        n < 0 && error("gzread failed on '$path'")
        n == 0 && break
        append!(out, view(buf, 1:n))
    end
    ccall((:gzclose, "libz.so.1"), Cint, (Ptr{Cvoid},), f)
    out
end

# SequenceSplitter's baseToByteA: ACGT/acgt -> 0..3, everything else breaks a k-mer
const BASE = let t = fill(0xff, 256)
    for (c, v) in zip("ACGTacgt", (0, 1, 2, 3, 0, 1, 2, 3)); t[Int(c)+1] = UInt8(v); end
    t
end

# FASTQ records (header, sequence, '+', quality): append the k-mers of each
# sequence (right-aligned 2k-bit codes, canonical = min(forward, reverse
# complement) when `norm`). Returns (reads, bases).
function extract!(kmers, data, k, norm)
    mask = k == 32 ? typemax(UInt64) : (UInt64(1) << (2k)) - 1
    sh = 2 * (k - 1)
    reads = 0; bases = 0
    n = length(data); p = 1
    @inbounds while p <= n
        while p <= n && data[p] != UInt8('@'); p += 1; end   # header
        while p <= n && data[p] != UInt8('\n'); p += 1; end
        p += 1
        p > n && break
        reads += 1
        fw = UInt64(0); rc = UInt64(0); valid = 0
        while p <= n && data[p] != UInt8('\n') && data[p] != UInt8('\r')
            b = BASE[data[p]+1]
            if b < 0x04
                bases += 1
                fw = ((fw << 2) | b) & mask
                rc = (rc >> 2) | (UInt64(3 - b) << sh)
                valid += 1
                valid >= k && push!(kmers, norm ? min(fw, rc) : fw)
            else
                valid = 0
            end
            p += 1
        end
        while p <= n && data[p] != UInt8('\n'); p += 1; end
        p += 1
        while p <= n && data[p] != UInt8('\n'); p += 1; end   # '+' line
        p += 1
        while p <= n && data[p] != UInt8('\n'); p += 1; end   # quality
        p += 1
    end
    reads, bases
end

# --- GPU counting ---
struct CompareSwap
    cmp::UInt64
end
@inline (c::CompareSwap)(old::UInt64, new::UInt64) = old == c.cmp ? new : old

@inline function hash64(x::UInt64)   # splitmix64 finalizer
    x = (x ⊻ (x >> 30)) * 0xbf58476d1ce4e5b9
    x = (x ⊻ (x >> 27)) * 0x94d049bb133111eb
    x ⊻ (x >> 31)
end

@inline function insert_kernel(i, tkeys, tcounts, kmers, capmask)
    @inbounds key = kmers[i]
    slot = hash64(key) & capmask
    while true
        j = Int(slot) + 1
        @inbounds cur = tkeys[j]
        if cur == EMPTY
            cur = (JACC.@atomic :monotonic tkeys[j] CompareSwap(EMPTY) key).first
        end
        if cur == EMPTY || cur == key
            JACC.@atomic :monotonic tcounts[j] += UInt32(1)
            return nothing
        end
        slot = (slot + UInt64(1)) & capmask
    end
end

# --- output (KmcBundle::add) ---
function write_gerbil(path, keys, counts, k)
    nb = (k + 3) >> 2; off = 64 - 2k
    io = IOBuffer()
    @inbounds for i in eachindex(keys)
        c = counts[i]
        if c < 255
            write(io, UInt8(c))
        else
            write(io, 0xff); write(io, htol(UInt32(c)))
        end
        d = keys[i] << off
        for b in 0:nb-1; write(io, UInt8((d >> (56 - 8b)) & 0xff)); end
    end
    bytes = take!(io)
    write(path, bytes)
    length(bytes)
end

function main()
    k = 28; thmin = 3; norm = true; verbose = false; outfmt = "gerbil"
    pos = String[]; i = 1
    while i <= length(ARGS)
        a = ARGS[i]
        if a == "-k"; k = parse(Int, ARGS[i+1]); i += 1
        elseif a == "-l"; thmin = parse(Int, ARGS[i+1]); i += 1
        elseif a in ("-m", "-e", "-f", "-t"); i += 1
        elseif a == "-o"; outfmt = ARGS[i+1]; i += 1
        elseif a == "-d"; norm = false
        elseif a == "-i"; verbose = true
        elseif a in ("-g", "-s", "-v")
        else push!(pos, a)
        end
        i += 1
    end
    length(pos) == 3 || (println("missing parameters\nuse -h for help"); exit(1))
    8 <= k <= 32 || error("only 8 <= k <= 32 is ported")   # shortcut: one UInt64 per k-mer, add a UInt128 path for k <= 64 if needed
    outfmt in ("gerbil", "none") || error("only -o gerbil|none is ported")
    input, temp, output = pos
    # dataset lives in build/data/gerbil (download: see gerbil-cuda/README.md)
    isfile(input) || (input = joinpath(@__DIR__, "..", "..", "build", "data", "gerbil", basename(input)))

    if verbose
        println("______________________________________________")
        println("Gerbil version 1.12 (Julia + JACC.jl port)")
        println("================= PARAMETERS =================")
        @printf("size of k-mers          : %5u\n", k)
        @printf("threshold min           : %5u\n", thmin)
        @printf("normalized kmers        : %5s\n", norm)
        println("input                   :       ", pos[1])
        println("output                  :       ", output)
        println("---------------------------------------------")
    end

    # warm up the GPU stage (JIT) on a tiny input outside the timed stages
    count_kmers(UInt64[1, 2, 2, 3], 1)

    # stage 1: read, parse, extract k-mers (host)
    t0 = time_ns()
    data = readall_gz(input)
    kmers = UInt64[]; sizehint!(kmers, length(data) ÷ 2)
    reads, bases = extract!(kmers, data, k, norm)
    data = nothing
    t1 = time_ns()

    # stage 2: count on the GPU, threshold, write
    okeys, ocounts, ukmers = count_kmers(kmers, thmin)
    outsize = outfmt == "gerbil" ? write_gerbil(output, okeys, ocounts, k) : 0
    t2 = time_ns()

    rt1 = (t1 - t0) * 1e-9; rt2 = (t2 - t1) * 1e-9
    if verbose
        println("================== STAGE 1 ==================")
        @printf("number of reads        : %12u\n", reads)
        @printf("number of bases        : %12u\n", bases)
        @printf("number of k-mers       : %12u\n", length(kmers))
        println("---------------------------------------------")
        println("================== STAGE 2 ==================")
        @printf("kmers (CPU)     : %12u\n", 0)
        @printf("kmers (GPU)     : %12u\n", length(kmers))
        @printf("ukmers (CPU)    : %12u\n", 0)
        @printf("ukmers (GPU)    : %12u\n", ukmers)
        @printf("below th (CPU)  : %12u\n", 0)
        @printf("below th (GPU)  : %12u\n", ukmers - length(okeys))
        @printf("size of output  : %12.3f MB\n", outsize / 1024^2)
        println("---------------------------------------------")
        println("===================================================")
        println("================== S U M M A R Y ==================")
        println("===================================================")
        @printf("time (real) for stage1    :  % 5.3f s\n", rt1)
        @printf("time (real) for stage2    :  % 5.3f s\n", rt2)
        @printf("time (real) total (1 + 2) :  % 5.3f s\n", rt1 + rt2)
        println("---------------------------------------------------")
    end
end

# Count all k-mers in one table (load <= 0.5 for any number of distinct k-mers)
# and return the k-mers with count >= thmin, their counts and the distinct count.
function count_kmers(kmers::Vector{UInt64}, thmin)
    n = length(kmers)
    cap = nextpow(2, max(2n, 64))
    dk = JACC.array(kmers)
    tkeys = JACC.array(fill(EMPTY, cap))
    tcounts = JACC.zeros(UInt32, cap)
    JACC.parallel_for(range = n, f = insert_kernel, args = (tkeys, tcounts, dk, UInt64(cap - 1)), shmem_size = 0)
    ukmers = count(!=(EMPTY), tkeys)
    sel = findall(>=(UInt32(thmin)), tcounts)
    okeys = Array(tkeys[sel]); ocounts = Array(tcounts[sel])
    finalize(dk); finalize(tkeys); finalize(tcounts); finalize(sel)
    okeys, ocounts, ukmers
end

main()
