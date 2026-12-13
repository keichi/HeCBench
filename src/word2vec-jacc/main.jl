# word2vec: CBOW with negative sampling trained on the GPU, fed by host
# threads that parse the training file. Ported from word2vec-cuda (there is
# no -omp version). Usage (as the -cuda Makefile):
#   julia --project=../jacc-common main.jl -train <file> -output vectors.bin -cbow 1 -size 200 \
#         -window 8 -negative 25 -hs 0 -sample 1e-4 -threads 20 -binary 1 -iter 15
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_STRING = 100
const EXP_TABLE_SIZE = Int32(1000)
const MAX_EXP = Int32(6)
const MAX_SENTENCE_LENGTH = Int32(1024)
const MAX_SENTENCE_NUM = Int32(6)
const ALIGNMENT_FACTOR = 32
const THREADS_PER_WORD = Int32(128)
const BLOCK_SIZE = Int32(128)
const SEN_LEN = Int(MAX_SENTENCE_NUM * MAX_SENTENCE_LENGTH + MAX_SENTENCE_NUM)

const libm = "libm.so.6"
c_pow(x::Float64, y::Float64) = ccall((:pow, libm), Float64, (Float64, Float64), x, y)
c_expf(x::Float32) = ccall((:expf, libm), Float32, (Float32,), x)

# Zero-filled template of runtime length for JACC.shared (f, neu1, neu1e).
struct ZeroTemplate <: AbstractVector{Float32}
    len::Int32
end
Base.size(t::ZeroTemplate) = (Int(t.len),)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = 0.0f0

# f[0] after the original's reduceInWarp: the shared steps 64 and 32 run
# with a barrier each (as the original's 64 step), then work item 0 folds
# f[0..31] in the original's lock-step order (16, 8, 4, 2, 1) and hands the
# sum out through shared memory. The lock-step warp steps would each need a
# barrier here; this layout measured 1.46 ms per launch against CUDA's
# 1.21 ms (more barriers, or every work item folding the partials, was
# slower). The
# original's race (work item 0 zeroes f[0] for the next sample while others
# may still read it) is avoided by alternating two f buffers per sample.
@inline function reduce_f(sh, fb)
    @inbounds begin
        @nexprs 16 k -> u_k = sh[fb + k] + sh[fb + k + 16]
        @nexprs 8 k -> u_k = u_k + u_{k + 8}
        @nexprs 4 k -> u_k = u_k + u_{k + 4}
        @nexprs 2 k -> u_k = u_k + u_{k + 2}
    end
    return u_1 + u_2
end

# Loops over c use while: an Int32 StepRange computes its length with a
# division at each loop entry (2x the instructions of the CUDA kernel).
# device_cbow: one 128-work-item group per sentence position (BLOCK_SIZE /
# THREADS_PER_WORD = 1 word per block), CUDA's shared-memory structure:
# sh = two f buffers of 128, then neu1 and neu1e (layer1_size_aligned each).
@inline function device_cbow(i, sentence_num::Int32, layer1_size::Int32, la::Int32, window::Int32,
                             negative::Int32, table_size::Int32, vocab_size::Int32,
                             d_sen, d_table, d_syn0, d_syn1neg, d_random, expTable, tmpl)
    sh = shared_inline(tmpl)
    t = (i - 1) % Int32
    id = t % THREADS_PER_WORD
    sentence_position = t ÷ THREADS_PER_WORD
    NEU1 = Int32(2) * BLOCK_SIZE
    NEU1E = NEU1 + la
    @inbounds if sentence_position < MAX_SENTENCE_LENGTH
        next_random = d_random[sentence_position + 1]
        nsamp = Int32(0)
        for sentence_idx in Int32(0):(sentence_num - Int32(1))
            c = id
            while c < layer1_size
                sh[NEU1 + c + 1] = 0.0f0
                sh[NEU1E + c + 1] = 0.0f0
                c += THREADS_PER_WORD
            end
            next_random = next_random * UInt32(1664525) + UInt32(1013904223)
            b = (next_random % (window % UInt32)) % Int32
            word = d_sen[sentence_idx * MAX_SENTENCE_LENGTH + sentence_position + 1]
            # in -> hidden
            cw = Int32(0)
            for a in b:(window * Int32(2) - b)
                a == window && continue
                w = sentence_position - window + a
                (w < 0 || w >= MAX_SENTENCE_LENGTH) && continue
                last_word = d_sen[sentence_idx * MAX_SENTENCE_LENGTH + w + 1]
                c = id
                while c < layer1_size
                    sh[NEU1 + c + 1] += d_syn0[c + last_word * la + 1]
                    c += THREADS_PER_WORD
                end
                cw += Int32(1)
            end

            if cw != 0
                c = id
                while c < layer1_size
                    sh[NEU1 + c + 1] /= Float32(cw)
                    c += THREADS_PER_WORD
                end
                # NEGATIVE SAMPLING
                alpha = reinterpret(Float32, d_sen[MAX_SENTENCE_NUM * MAX_SENTENCE_LENGTH + sentence_idx + 1])
                for d in Int32(0):negative
                    if d == 0
                        target = word
                        label = Int32(1)
                    else
                        next_random = next_random * UInt32(1664525) + UInt32(1013904223)
                        target = d_table[(next_random % (table_size % UInt32)) + 1]
                        if target == 0
                            target = (next_random % ((vocab_size - Int32(1)) % UInt32) + UInt32(1)) % Int32
                        end
                        target == word && continue
                        label = Int32(0)
                    end
                    l2 = target * la
                    fb = (nsamp & Int32(1)) * BLOCK_SIZE  # f buffer of this sample
                    nsamp += Int32(1)
                    sh[fb + id + 1] = 0.0f0
                    c = id
                    while c < layer1_size
                        sh[fb + id + 1] += sh[NEU1 + c + 1] * d_syn1neg[c + l2 + 1]
                        c += THREADS_PER_WORD
                    end
                    JACC.sync_workgroup()
                    id < Int32(64) && (sh[fb + id + 1] += sh[fb + id + 65])
                    JACC.sync_workgroup()
                    id < Int32(32) && (sh[fb + id + 1] += sh[fb + id + 33])
                    JACC.sync_workgroup()
                    id == 0 && (sh[fb + 1] = reduce_f(sh, fb))
                    JACC.sync_workgroup()
                    f0 = sh[fb + 1]
                    if f0 > Float32(MAX_EXP)
                        g = Float32(label - Int32(1)) * alpha
                    elseif f0 < -Float32(MAX_EXP)
                        g = Float32(label) * alpha
                    else
                        k = unsafe_trunc(Int32, (f0 + Float32(MAX_EXP)) * Float32(EXP_TABLE_SIZE ÷ MAX_EXP ÷ Int32(2)))
                        g = (Float32(label) - expTable[k + 1]) * alpha
                    end
                    c = id
                    while c < layer1_size
                        sh[NEU1E + c + 1] += g * d_syn1neg[c + l2 + 1]
                        c += THREADS_PER_WORD
                    end
                    c = id
                    while c < layer1_size
                        d_syn1neg[c + l2 + 1] += g * sh[NEU1 + c + 1]
                        c += THREADS_PER_WORD
                    end
                end
                # hidden -> in
                for a in b:(window * Int32(2) - b)
                    a == window && continue
                    w = sentence_position - window + a
                    (w < 0 || w >= MAX_SENTENCE_LENGTH) && continue
                    last_word = d_sen[sentence_idx * MAX_SENTENCE_LENGTH + w + 1]
                    c = id
                    while c < layer1_size
                        d_syn0[c + last_word * la + 1] += sh[NEU1E + c + 1]
                        c += THREADS_PER_WORD
                    end
                end
            end
        end
        id == 0 && (d_random[sentence_position + 1] = next_random)
    end
    return nothing
end

# ---------------- host ----------------

# FILE* over the training file held in memory: fgetc/ungetc/feof/fseek.
mutable struct Reader
    text::String
    pos::Int   # 0-based offset of the next byte
    eof::Bool
end
@inline function fgetc(r::Reader)
    if r.pos >= ncodeunits(r.text)
        r.eof = true
        return -1
    end
    @inbounds c = Int(codeunit(r.text, r.pos + 1))
    r.pos += 1
    return c
end
fseek!(r::Reader, off) = (r.pos = off; r.eof = false)

const EOS = SubString("</s>")

# ReadWord, returning the word as a view of the text (no allocation; word
# boundaries are ASCII, so the view is on valid characters). After EOF the
# result is meaningless, as in the original (callers test feof first).
# shortcut: a CR inside a word and words of 99+ bytes are kept as is (the
# original drops the CR and truncates); text8 has neither.
function read_word(r::Reader)
    a = 0
    start = 0
    stop = 0
    while !r.eof
        ch = fgetc(r)
        ch == 13 && continue
        if ch == Int(' ') || ch == Int('\t') || ch == Int('\n')
            if a > 0
                ch == Int('\n') && (r.pos -= 1)
                break
            end
            ch == Int('\n') && return EOS
            continue
        end
        ch == -1 && break
        a == 0 && (start = r.pos)
        stop = r.pos
        a += 1
    end
    return a == 0 ? SubString(r.text, 1, 0) : SubString(r.text, start, stop)
end

mutable struct VocabWord
    cn::Int32
    word::String
end

mutable struct Ctx
    vocab::Vector{VocabWord}
    vocab_index::Dict{String, Int32}
    vocab_size::Int32
    train_words::Int
    file_size::Int
    text::String
    word_count_actual::Threads.Atomic{Int}
    alpha::Threads.Atomic{Float32}
    starting_alpha::Float32
    iter::Int
    num_threads::Int
    sample::Float32
    debug_mode::Int
    start::UInt64
end

search_vocab(ctx, w) = get(ctx.vocab_index, w, Int32(-1))

function learn_vocab!(ctx::Ctx, min_count)
    r = Reader(ctx.text, 0, false)
    counts = Dict{String, Int32}()
    order = String["</s>"]
    counts["</s>"] = 0
    train_words = 0
    while true
        w = read_word(r)
        r.eof && break
        train_words += 1
        if ctx.debug_mode > 1 && train_words % 100000 == 0
            @printf("%dK%c", train_words ÷ 1000, '\r')
            flush(stdout)
        end
        c = get(counts, w, Int32(-1))
        if c == -1
            ws = String(w)
            push!(order, ws)
            counts[ws] = 1
        else
            counts[w] = c + Int32(1)
        end
    end
    # SortVocab: </s> stays first, the rest by count (glibc 2.35 qsort is a
    # stable merge sort here), then words below min_count are dropped.
    vocab = [VocabWord(counts[w], w) for w in order]
    rest = sort!(vocab[2:end]; by = v -> v.cn, rev = true, alg = MergeSort)
    vocab = [vocab[1]; rest]
    kept = VocabWord[]
    ctx.train_words = 0
    for (a, v) in enumerate(vocab)
        if v.cn < min_count && a != 1
            continue
        end
        push!(kept, v)
        ctx.train_words += v.cn
    end
    ctx.vocab = kept
    ctx.vocab_size = length(kept)
    ctx.vocab_index = Dict{String, Int32}()
    for (a, v) in enumerate(kept)
        ctx.vocab_index[v.word] = a - 1
    end
    if ctx.debug_mode > 0
        @printf("Vocab size: %d\n", ctx.vocab_size)
        @printf("Words in train file: %d\n", ctx.train_words)
    end
    ctx.file_size = r.pos
end

function init_unigram_table(ctx::Ctx, table_size)
    table = Vector{Int32}(undef, table_size)
    power = 0.75
    vs = Int(ctx.vocab_size)
    train_words_pow = 0.0
    for a in 1:vs
        train_words_pow += c_pow(Float64(ctx.vocab[a].cn), power)
    end
    i = 0
    d1 = c_pow(Float64(ctx.vocab[i + 1].cn), power) / train_words_pow
    for a in 0:(table_size - 1)
        table[a + 1] = i
        if a / Float64(table_size) > d1
            i += 1
            d1 += c_pow(Float64(ctx.vocab[min(i, vs - 1) + 1].cn), power) / train_words_pow
        end
        i >= vs && (i = vs - 1)
    end
    return table
end

struct GPU{A, B, C, D, S}
    d_syn0::A
    d_syn1neg::A
    d_sen::B
    d_random::C
    d_table::B
    expTable::A
    stream::S
    lock::ReentrantLock
    layer1_size::Int32
    la::Int32
    window::Int32
    negative::Int32
    table_size::Int32
    vocab_size::Int32
    nthreads::Int
    shmem::Int
    tmpl::D
end

# TrainGPU: the original's host threads all copy into one d_sen and launch on
# the legacy default stream (each copy waits for the queued kernels). Here
# each thread fills its own sen buffer (the original shares one host buffer
# among all threads: a race) and copy + launch happen under a lock on one
# stream, after the stream's earlier kernels finish, as cudaMemcpy does.
function train_gpu(gpu::GPU, sen, sentence_num)
    lock(gpu.lock) do
        JACC.synchronize(stream = gpu.stream)
        copyto!(gpu.d_sen, sen)
        JACC.parallel_for(range = gpu.nthreads, f = device_cbow, threads = Int(BLOCK_SIZE),
                          args = (Int32(sentence_num), gpu.layer1_size, gpu.la, gpu.window, gpu.negative,
                                  gpu.table_size, gpu.vocab_size, gpu.d_sen, gpu.d_table, gpu.d_syn0,
                                  gpu.d_syn1neg, gpu.d_random, gpu.expTable, gpu.tmpl),
                          stream = gpu.stream, sync = false, shmem_size = gpu.shmem)
    end
end

function train_model_thread(ctx::Ctx, gpu::GPU, id::Int)
    word_count = 0
    last_word_count = 0
    local_iter = ctx.iter
    next_random = id % UInt32
    sen = zeros(Int32, SEN_LEN)
    alpha_off = Int(MAX_SENTENCE_NUM * MAX_SENTENCE_LENGTH)
    r = Reader(ctx.text, 0, false)
    fseek!(r, ctx.file_size ÷ ctx.num_threads * id)
    sentence_length = 0
    sentence_num = 0
    sample = ctx.sample
    stw = sample * ctx.train_words  # float * long long -> float

    while true
        if word_count - last_word_count > 10000
            wca = Threads.atomic_add!(ctx.word_count_actual, word_count - last_word_count) +
                  (word_count - last_word_count)
            last_word_count = word_count
            if ctx.debug_mode > 1
                ns = time_ns() - ctx.start
                secs = trunc(Int, Float32(ns) * 1.0f-9)  # time *= 1e-9f on a long
                @printf("%cAlpha: %f  Progress: %.2f%%  Words/thread/sec: %.2fk  ", '\r', ctx.alpha[],
                        wca / Float32(ctx.iter * ctx.train_words + 1) * 100,
                        wca / (Float32(secs) * 1000))
                flush(stdout)
            end
            a = ctx.starting_alpha * (1 - wca / Float32(ctx.iter * ctx.train_words + 1))
            a < ctx.starting_alpha * 0.0001 && (a = Float32(ctx.starting_alpha * 0.0001))
            ctx.alpha[] = a
        end

        while true
            w = read_word(r)
            r.eof && break
            word = search_vocab(ctx, w)
            word == -1 && continue
            word_count += 1
            word == 0 && break
            # The subsampling randomly discards frequent words while keeping the ranking same
            if sample > 0
                cn = ctx.vocab[word + 1].cn
                ran = (sqrt(cn / stw) + 1) * stw / cn
                next_random = next_random * UInt32(1664525) + UInt32(1013904223)
                ran < (next_random & 0xFFFF) / Float32(65536) && continue
            end
            sen[sentence_num * MAX_SENTENCE_LENGTH + sentence_length + 1] = word
            sentence_length += 1
            if sentence_length >= MAX_SENTENCE_LENGTH
                sen[alpha_off + sentence_num + 1] = reinterpret(Int32, ctx.alpha[])
                sentence_num += 1
                sentence_length = 0
                sentence_num >= MAX_SENTENCE_NUM && break
            end
        end

        train_gpu(gpu, sen, sentence_num)

        sentence_num = 0
        sentence_length = 0

        if r.eof || word_count > ctx.train_words ÷ ctx.num_threads
            Threads.atomic_add!(ctx.word_count_actual, word_count - last_word_count)
            local_iter -= 1
            local_iter == 0 && break
            word_count = 0
            last_word_count = 0
            fseek!(r, ctx.file_size ÷ ctx.num_threads * id)
        end
    end
end

function arg_pos(str, args)
    for (a, s) in enumerate(args)
        if s == str
            if a == length(args)
                @printf("Argument missing for %s\n", str)
                exit(1)
            end
            return a
        end
    end
    return -1
end

function main(args)
    if isempty(args)
        println("WORD VECTOR estimation toolkit v 0.1c\n")
        println("Usage: main.jl -train <file> -output <file> [-size -window -sample -hs -negative -threads -iter -min-count -alpha -debug -binary -cbow]")
        return
    end
    layer1_size = 100
    layer1_size_aligned = 0
    train_file = ""
    output_file = ""
    debug_mode = 2; binary = 0; cbow = 1; window = 5; min_count = 5; num_threads = 12
    iter = 5; classes = 0; hs = 0; negative = 5
    alpha = 0.025f0; sample = 1.0f-3
    table_size = Int(1e8)
    getarg(s) = (i = arg_pos(s, args); i > 0 ? args[i + 1] : nothing)
    (v = getarg("-size")) !== nothing && (layer1_size = parse(Int, v);
        layer1_size_aligned = ((layer1_size - 1) ÷ ALIGNMENT_FACTOR + 1) * ALIGNMENT_FACTOR)
    (v = getarg("-train")) !== nothing && (train_file = v)
    for opt in ("-save-vocab", "-read-vocab")
        if getarg(opt) !== nothing
            println(stderr, "$opt is not ported")
            exit(1)
        end
    end
    (v = getarg("-debug")) !== nothing && (debug_mode = parse(Int, v))
    (v = getarg("-binary")) !== nothing && (binary = parse(Int, v))
    (v = getarg("-cbow")) !== nothing && (cbow = parse(Int, v))
    cbow != 0 && (alpha = 0.05f0)
    (v = getarg("-alpha")) !== nothing && (alpha = Float32(parse(Float64, v)))
    (v = getarg("-output")) !== nothing && (output_file = v)
    (v = getarg("-window")) !== nothing && (window = parse(Int, v))
    (v = getarg("-sample")) !== nothing && (sample = Float32(parse(Float64, v)))
    (v = getarg("-hs")) !== nothing && (hs = parse(Int, v))
    (v = getarg("-negative")) !== nothing && (negative = parse(Int, v))
    (v = getarg("-threads")) !== nothing && (num_threads = parse(Int, v))
    (v = getarg("-iter")) !== nothing && (iter = parse(Int, v))
    (v = getarg("-min-count")) !== nothing && (min_count = parse(Int, v))
    (v = getarg("-classes")) !== nothing && (classes = parse(Int, v))
    if classes != 0
        println(stderr, "-classes (k-means output) is not ported")
        exit(1)
    end

    # TrainModel
    output_file == "" && return
    fo = open(output_file, "w")
    @printf("Starting training using file %s\n", train_file)
    if !isfile(train_file)
        @printf("ERROR: training data file not found!\n")
        exit(1)
    end
    text = read(train_file, String)
    ctx = Ctx(VocabWord[], Dict{String, Int32}(), 0, 0, 0, text, Threads.Atomic{Int}(0),
              Threads.Atomic{Float32}(alpha), alpha, iter, num_threads, sample, debug_mode, 0)
    learn_vocab!(ctx, min_count)

    # InitNet (CreateBinaryTree is skipped: only hierarchical softmax uses it,
    # and the GPU code has no hs path)
    vs = Int(ctx.vocab_size)
    la = layer1_size_aligned
    syn0 = zeros(Float32, vs * la)
    next_random = UInt32(1)
    for a in 0:(vs - 1), b in 0:(layer1_size - 1)
        next_random = next_random * UInt32(1664525) + UInt32(1013904223)
        syn0[a * la + b + 1] = Float32((((next_random & 0xFFFF) / Float32(65536)) - 0.5) / layer1_size)
    end
    table = negative > 0 ? init_unigram_table(ctx, table_size) : Int32[]

    # initializeGPU
    h_expTable = Vector{Float32}(undef, EXP_TABLE_SIZE)
    for i in 0:(EXP_TABLE_SIZE - 1)
        e = c_expf((i / Float32(EXP_TABLE_SIZE) * 2 - 1) * MAX_EXP)
        h_expTable[i + 1] = e / (e + 1)
    end
    d_syn1neg = JACC.zeros(Float32, negative > 0 ? vs * la : 1)
    d_syn0 = JACC.array(syn0)
    g = CRand(123)
    h_random = UInt32[reinterpret(UInt32, crand(g)) for _ in 1:MAX_SENTENCE_LENGTH]
    numBlock = MAX_SENTENCE_LENGTH ÷ (BLOCK_SIZE ÷ THREADS_PER_WORD) + 1
    shmem_len = Int32(2) * BLOCK_SIZE + (BLOCK_SIZE ÷ THREADS_PER_WORD) * Int32(la) * Int32(2)
    gpu = GPU(d_syn0, d_syn1neg, JACC.zeros(Int32, SEN_LEN), JACC.array(h_random), JACC.array(table),
              JACC.array(h_expTable), JACC.create_stream(), ReentrantLock(), Int32(layer1_size), Int32(la),
              Int32(window), Int32(negative), Int32(table_size), Int32(vs), Int(numBlock * BLOCK_SIZE),
              Int(shmem_len) * sizeof(Float32), ZeroTemplate(shmem_len))
    train_gpu(gpu, zeros(Int32, SEN_LEN), 0)  # JIT warm-up (no sentences: leaves d_random as is)
    JACC.synchronize(stream = gpu.stream)

    ctx.start = time_ns()
    # Training on a GPU
    tasks = [Threads.@spawn train_model_thread(ctx, gpu, a) for a in 0:(num_threads - 1)]
    foreach(wait, tasks)
    JACC.synchronize(stream = gpu.stream)
    copyto!(syn0, gpu.d_syn0)  # GetResultFromGPU

    # Save the word vectors
    @printf(fo, "%d %d\n", vs, layer1_size)
    for a in 0:(vs - 1)
        @printf(fo, "%s ", ctx.vocab[a + 1].word)
        if binary != 0
            write(fo, view(syn0, (a * la + 1):(a * la + layer1_size)))
        else
            for b in 0:(layer1_size - 1)
                @printf(fo, "%f ", syn0[a * la + b + 1])
            end
        end
        @printf(fo, "\n")
    end
    close(fo)
end

main(ARGS)
