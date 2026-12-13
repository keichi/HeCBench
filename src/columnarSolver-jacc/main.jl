# columnarSolver: hill-climbing attack on a columnar transposition cipher, one climber per work item.
# Ported from columnarSolver-omp (checked against columnarSolver-cuda).
# Usage: julia --project=../jacc-common main.jl <path to bigram file>   (e.g. ../columnarSolver-cuda/data)
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const B = 32
const T = 32
const THREADS = B * T
const CLIMBINGS = 150000
const ALPHABET = 26
const totalBigrams = ALPHABET * ALPHABET
const CAP = Float32(999999.0)

const ENCRYPTED_T = "tteohtedanisroudesereguwocubsoitoabbofeiaiutsdheeisatsarsturesuaastniersrotnesctrctxdiwmhcusyenorndasmhaipnnptmaeecspegdeislwoheoiymreeotbsspiatoanihrelhwctftrhpuunhoianunreetrioettatlsnehtbaecpvgtltcirottonesnobeeeireaymrtohaawnwtesssvassirsrhabapnsynntitsittchitoosbtelmlaouitrehhwfeiaandeitciegfreoridhdcsheucrnoihdeoswobaceeaorgndlstigeearsotoetduedininttpedststntefoeaheoesuetvmmiorftuuhsurof"
const ENCRYPTEDLEN = Int32(length(ENCRYPTED_T))
const DECRYPTED_T = "thedistinctionbetweentherouteciphertranspositionandthesubstitutioncipherwherewholewordsaresubstitutedforlettersoftheoriginaltextmustbemadeonthebasisofthewordsactuallyuseditisbettertoconsidersuchamessageasaroutecipherwhenthewordsusedappeartohavesomeconsecutivemeaningbearingonthesituationathandasubstitutioncipherofthisvarietywouldonlybeusedfortransmissionofashortmessageofgreatimportanceandsecrecy"

const KEY_LENGTH = Int32(30)
const SECTION_CONSTANT = ENCRYPTEDLEN ÷ KEY_LENGTH
const NCOL = SECTION_CONSTANT + Int32(1)

const HEUR_THRESHOLD_OP1 = Int32(50)
const HEUR_THRESHOLD_OP2 = Int32(70)
const OP1_HOP = Int32(4)
const OP2_HOP = Int32(2)

# Per-thread local arrays of the original (key, backupKey, shiftHelper,
# columns) live in global scratch interleaved by work item:
# element k of work item idx is at k * THREADS + idx + 1.
const KEY_SLOTS = KEY_LENGTH + Int32(1)  # slot 30: padding, see swapElements

@inline sl(k, idx) = k * Int32(THREADS) + idx + Int32(1)

@inline function LCG_random_float(seed::UInt32)
    m = 0x80000000
    a = UInt32(26757677)
    c = UInt32(1)
    seed = (a * seed + c) % m
    return seed, Float32(seed) / Float32(m)
end

@inline LCG_random_init(seed::UInt32) = (UInt32(26757677) * seed + UInt32(1)) % 0x80000000

@inline function setupKernel(i, state)
    idx = (i - 1) % Int32
    s = idx % UInt32
    for _ in Int32(1):idx
        s = LCG_random_init(s)
    end
    @inbounds state[idx + 1] = s
    return nothing
end

# Positions are in 0..29, except that LCG_random_float returns exactly 1.0f
# for states >= 2^31 - 64, so `r * KEY_LENGTH` can be 30: the original then
# reads and writes key[30], past its local array (undefined behaviour; it
# happens 13 times over the 1024 climbers). Here key has a 31st padding slot
# (zero-initialised) that takes part in swaps only.
@inline function swapElements(key, idx, posLeft::Int32, posRight::Int32)
    if posLeft != posRight
        @inbounds begin
            a = key[sl(posLeft, idx)]
            key[sl(posLeft, idx)] = key[sl(posRight, idx)]
            key[sl(posRight, idx)] = a
        end
    end
    return nothing
end

@inline function swapBlock(key, idx, posLeft::Int32, posRight::Int32, len::Int32)
    for i in Int32(0):(len - Int32(1))
        swapElements(key, idx, (posLeft + i) % KEY_LENGTH, (posRight + i) % KEY_LENGTH)
    end
    return nothing
end

@inline colLength(j::Int32) = ENCRYPTEDLEN ÷ KEY_LENGTH + (j < ENCRYPTEDLEN % KEY_LENGTH ? Int32(1) : Int32(0))

@inline function decrypt(encrypted, key, columns, idx)
    for keyPos in Int32(0):(KEY_LENGTH - Int32(1))
        @inbounds kp = key[sl(keyPos, idx)]
        offset = Int32(0)
        for i in Int32(0):(KEY_LENGTH - Int32(1))
            @inbounds if key[sl(i, idx)] < kp
                offset += colLength(i)
            end
        end
        for j in Int32(0):(colLength(keyPos) - Int32(1))
            @inbounds columns[sl(kp * NCOL + j, idx)] = encrypted[offset + j + Int32(1)]
        end
    end
    return nothing
end

# decrypted[j] of the original, read from the columns on demand
@inline decrypted_at(key, columns, idx, j::Int32) =
    @inbounds columns[sl(key[sl(j % KEY_LENGTH, idx)] * NCOL + j ÷ KEY_LENGTH, idx)]

@inline rnd_int(r::Float32, scale) = unsafe_trunc(Int32, r * Float32(scale))

@inline function decode(i, d_scores, d_encrypted, globalState, d_decrypted, key, backupKey, shiftHelper, columns,
                        climbings::Int32)
    idx = (i - 1) % Int32
    @inbounds localState = globalState[idx + 1]
    bestScore = CAP

    for j in Int32(0):(KEY_LENGTH - Int32(1))
        @inbounds key[sl(j, idx)] = j
    end
    @inbounds key[sl(KEY_LENGTH, idx)] = Int32(0)
    for j in Int32(0):(KEY_LENGTH - Int32(1))
        localState, r = LCG_random_float(localState)
        swapElements(key, idx, j, rnd_int(r, KEY_LENGTH))
    end

    for cycles in Int32(1):climbings
        for j in Int32(0):(KEY_LENGTH - Int32(1))
            @inbounds backupKey[sl(j, idx)] = key[sl(j, idx)]
        end
        tempScore = 0.0f0

        localState, r = LCG_random_float(localState)
        branch = rnd_int(r, 100)

        if branch < HEUR_THRESHOLD_OP1
            j = Int32(0)
            while true  # the bound draws a new random number on every test
                localState, r = LCG_random_float(localState)
                Float32(j) < 1.0f0 + r * Float32(OP1_HOP) || break
                localState, r = LCG_random_float(localState)
                leftLetter = rnd_int(r, KEY_LENGTH)
                localState, r = LCG_random_float(localState)
                rightLetter = rnd_int(r, KEY_LENGTH)
                swapElements(key, idx, leftLetter, rightLetter)
                j += Int32(1)
            end
        elseif branch < HEUR_THRESHOLD_OP2
            j = Int32(0)
            while true
                localState, r = LCG_random_float(localState)
                Float32(j) < 1.0f0 + r * Float32(OP2_HOP) || break
                localState, r = LCG_random_float(localState)
                blockStart = rnd_int(r, KEY_LENGTH)
                localState, r = LCG_random_float(localState)
                blockEnd = rnd_int(r, KEY_LENGTH)
                localState, r = LCG_random_float(localState)
                len = unsafe_trunc(Int32, 1.0f0 + r * Float32(abs(blockStart - blockEnd) - Int32(1)))
                swapBlock(key, idx, blockStart, blockEnd, len)
                j += Int32(1)
            end
        else
            localState, r = LCG_random_float(localState)
            l = unsafe_trunc(Int32, 1.0f0 + r * Float32(KEY_LENGTH - Int32(2)))
            localState, r = LCG_random_float(localState)
            f = rnd_int(r, KEY_LENGTH - Int32(1))
            localState, r = LCG_random_float(localState)
            t = unsafe_trunc(Int32, Float32(f + Int32(1)) + r * Float32(KEY_LENGTH - Int32(2)))
            t = t % KEY_LENGTH

            for j in Int32(0):(KEY_LENGTH - Int32(1))
                @inbounds shiftHelper[sl(j, idx)] = key[sl(j, idx)]
            end
            t0 = (t - f + KEY_LENGTH) % KEY_LENGTH
            n = (t0 + l) % KEY_LENGTH
            for j in Int32(0):(n - Int32(1))
                ff = (f + j) % KEY_LENGTH
                tt = (((t0 + j) % n) + f) % KEY_LENGTH
                @inbounds key[sl(tt, idx)] = shiftHelper[sl(ff, idx)]
            end
        end

        decrypt(d_encrypted, key, columns, idx)

        prev = decrypted_at(key, columns, idx, Int32(0))
        for j in Int32(0):(ENCRYPTEDLEN - Int32(2))
            nxt = decrypted_at(key, columns, idx, j + Int32(1))
            @inbounds tempScore += d_scores[Int32(ALPHABET) * prev + nxt + Int32(1)]
            prev = nxt
        end

        if tempScore < bestScore
            bestScore = tempScore
            # bestLocalDecrypted is written straight to the output row
            for j in Int32(0):(ENCRYPTEDLEN - Int32(1))
                @inbounds d_decrypted[idx * ENCRYPTEDLEN + j + Int32(1)] = decrypted_at(key, columns, idx, j)
            end
        else
            for j in Int32(0):(KEY_LENGTH - Int32(1))
                @inbounds key[sl(j, idx)] = backupKey[sl(j, idx)]
            end
        end
    end
    return nothing
end

function extractBigrams!(scores, filename)
    if !isfile(filename)
        println(stderr, "Failed to open file $filename. Exit")
        return true
    end
    for line in eachline(filename)
        f = split(line)
        length(f) < 2 && break
        bg = f[1]
        v = tryparse(Float32, f[2])
        v === nothing && break
        scores[(bg[1] - 'a') * ALPHABET + (bg[2] - 'a') + 1] = v
    end
    return false
end

function verify(encrMap)
    for j in 1:ENCRYPTEDLEN
        if encrMap[j] + Int32('a') != Int32(DECRYPTED_T[j])
            return false
        end
    end
    return true
end

function candidateScore(decrMsg, scores)
    total = 0.0f0
    for j in 1:(ENCRYPTEDLEN - 1)
        total += scores[ALPHABET * decrMsg[j] + decrMsg[j + 1] + 1]
    end
    return total
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <path to file>\n", PROGRAM_FILE)
        exit(1)
    end
    encryptedMap = Int32[Int32(c) - Int32('a') for c in ENCRYPTED_T]
    scores = zeros(Float32, totalBigrams)
    extractBigrams!(scores, args[1]) && exit(1)

    d_scores = JACC.array(scores)
    d_encrypted = JACC.array(encryptedMap)
    d_decrypted = JACC.zeros(Int32, Int(ENCRYPTEDLEN) * THREADS)
    devStates = JACC.array(UInt32, THREADS)
    key = JACC.zeros(Int32, Int(KEY_SLOTS) * THREADS)
    backupKey = JACC.zeros(Int32, Int(KEY_LENGTH) * THREADS)
    shiftHelper = JACC.zeros(Int32, Int(KEY_LENGTH) * THREADS)
    columns = JACC.zeros(Int32, Int(KEY_LENGTH * NCOL) * THREADS)

    launch_all(climbings) = begin
        JACC.parallel_for(range = THREADS, f = setupKernel, args = (devStates,), sync = false,
                          threads = T, shmem_size = 0)
        JACC.parallel_for(range = THREADS, f = decode,
                          args = (d_scores, d_encrypted, devStates, d_decrypted, key, backupKey, shiftHelper,
                                  columns, Int32(climbings)),
                          sync = false, threads = T, shmem_size = 0)
    end
    # JIT warm-up with one climbing (the timed run overwrites every output row)
    elapsed_ns(() -> launch_all(1))
    fill!(columns, Int32(0))

    time = elapsed_ns(() -> launch_all(CLIMBINGS))
    @printf("Kernel execution time %f (s)\n", Float32(time) * 1.0f-9)

    decrypted = Array(d_decrypted)

    bestCandidate = 0
    bestScore = CAP
    scoreHistory = Vector{Float32}(undef, B * T)
    for j in 0:(THREADS - 1)
        currentScore = candidateScore(view(decrypted, (ENCRYPTEDLEN * j + 1):(ENCRYPTEDLEN * (j + 1))), scores)
        scoreHistory[j + 1] = currentScore
        if currentScore < bestScore
            bestScore = currentScore
            bestCandidate = j
        end
    end

    pass = verify(view(decrypted, (ENCRYPTEDLEN * bestCandidate + 1):(ENCRYPTEDLEN * (bestCandidate + 1))))
    println(pass ? "PASS" : "FAIL")
end

main(ARGS)
