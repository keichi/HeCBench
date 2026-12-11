# snake: SneakySnake pre-alignment filter for DNA read/reference pairs.
# Ported from snake-cuda. Usage: julia --project=../jacc-common main.jl <ReadLength> <file> <#reads> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NBytes = 8

@inline lsr(x::UInt32, sa::Int32) = (sa > Int32(0) && sa < Int32(32)) ? (x >> (sa & Int32(31))) : x
@inline lsl(x::UInt32, sa::Int32) = (sa > Int32(0) && sa < Int32(32)) ? (x << (sa & Int32(31))) : x
@inline set_bit(data::UInt32, y) = data | lsl(UInt32(1), Int32(y))

# device: __clz
@inline clz_dev(x::UInt32) = leading_zeros(x) % Int32

# reference.h's clz: a loop over an int
function clz_ref(x::UInt32)
    x = reinterpret(Int32, x)
    n = Int32(0)
    for _ in 1:32
        x < 0 && break
        n += Int32(1)
        x <<= 1
    end
    return n
end

# Body of sneaky_snake for one read (0-based tid); shared by the kernel and the
# CPU reference, which differ only in the clz function.
@inline function snake_one(clz, tid, F_ReadSeq, F_RefSeq, Ftest_Results, F_ErrorThreshold::Int32)
    @inbounds begin
        b = tid * NBytes
        ReadsPerThread = ntuple(k -> F_ReadSeq[b + k], Val(NBytes))
        RefsPerThread = ntuple(k -> F_RefSeq[b + k], Val(NBytes))
    end
    result = Int32(1)

    CornerCase = UInt32(0)
    localCounter = Int32(0)
    localCounterMax = Int32(0)
    globalCounter = Int32(0)
    Max_leading_zeros = Int32(0)
    AccumulatedErrs = Int32(0)
    ShiftValue = Int32(0)
    j = Int32(0)  # 0-based; tuple access is [j + 1]

    @inbounds while (j < Int32(7)) && (globalCounter < Int32(200))
        RefTmp1 = lsl(RefsPerThread[j+1], ShiftValue)
        RefTmp2 = lsr(RefsPerThread[j+2], Int32(32) - ShiftValue)
        ReadTmp1 = lsl(ReadsPerThread[j+1], ShiftValue)
        ReadTmp2 = lsr(ReadsPerThread[j+2], Int32(32) - ShiftValue)

        ReadCompTmp = ReadTmp1 | ReadTmp2
        RefCompTmp = RefTmp1 | RefTmp2
        DiagonalResult = ReadCompTmp ⊻ RefCompTmp
        localCounterMax = clz(DiagonalResult)

        # Upper diagonals
        for e in Int32(1):F_ErrorThreshold
            CornerCase = UInt32(0)
            if (j == Int32(0)) && ((ShiftValue - Int32(2) * e) < Int32(0))
                ReadTmp1 = lsr(ReadsPerThread[j+1], Int32(2) * e - ShiftValue)
                ReadTmp2 = UInt32(0)
                ReadCompTmp = ReadTmp1 | ReadTmp2
                RefCompTmp = RefTmp1 | RefTmp2
                DiagonalResult = ReadCompTmp ⊻ RefCompTmp
                CornerCase = UInt32(0)
                for Ci in Int32(0):(Int32(2) * e - ShiftValue - Int32(1))
                    CornerCase = set_bit(CornerCase, Int32(31) - Ci)
                end
                DiagonalResult = DiagonalResult | CornerCase
                localCounter = clz(DiagonalResult)
            elseif (ShiftValue - Int32(2) * e) < Int32(0)
                ReadTmp1 = lsl(ReadsPerThread[j], Int32(32) - (Int32(2) * e - ShiftValue))
                ReadTmp2 = lsr(ReadsPerThread[j+1], Int32(2) * e - ShiftValue)
                ReadCompTmp = ReadTmp1 | ReadTmp2
                RefCompTmp = RefTmp1 | RefTmp2
                DiagonalResult = ReadCompTmp ⊻ RefCompTmp
                localCounter = clz(DiagonalResult)
            else
                ReadTmp1 = lsl(ReadsPerThread[j+1], ShiftValue - Int32(2) * e)
                ReadTmp2 = lsr(ReadsPerThread[j+2], Int32(32) - (ShiftValue - Int32(2) * e))
                ReadCompTmp = ReadTmp1 | ReadTmp2
                RefCompTmp = RefTmp1 | RefTmp2
                DiagonalResult = ReadCompTmp ⊻ RefCompTmp
                localCounter = clz(DiagonalResult)
            end
            if localCounter > localCounterMax
                localCounterMax = localCounter
            end
        end

        # Lower diagonals
        for e in Int32(1):F_ErrorThreshold
            CornerCase = UInt32(0)
            if j < Int32(5)
                if (ShiftValue + Int32(2) * e) < Int32(32)
                    ReadTmp1 = lsl(ReadsPerThread[j+1], ShiftValue + Int32(2) * e)
                    ReadTmp2 = lsr(ReadsPerThread[j+2], Int32(32) - (ShiftValue + Int32(2) * e))
                    ReadCompTmp = ReadTmp1 | ReadTmp2
                    RefCompTmp = RefTmp1 | RefTmp2
                    DiagonalResult = ReadCompTmp ⊻ RefCompTmp
                    localCounter = clz(DiagonalResult)
                else
                    s = rem(ShiftValue + Int32(2) * e, Int32(32))
                    ReadTmp1 = lsl(ReadsPerThread[j+2], s)
                    ReadTmp2 = lsr(ReadsPerThread[j+3], Int32(32) - s)
                    ReadCompTmp = ReadTmp1 | ReadTmp2
                    RefCompTmp = RefTmp1 | RefTmp2
                    DiagonalResult = ReadCompTmp ⊻ RefCompTmp
                    localCounter = clz(DiagonalResult)
                end
            else
                ReadTmp1 = lsl(ReadsPerThread[j+1], ShiftValue + Int32(2) * e)
                ReadTmp2 = lsr(ReadsPerThread[j+2], Int32(32) - (ShiftValue + Int32(2) * e))
                ReadCompTmp = ReadTmp1 | ReadTmp2
                RefCompTmp = RefTmp1 | RefTmp2
                DiagonalResult = ReadCompTmp ⊻ RefCompTmp

                CornerCase = UInt32(0)
                if (globalCounter + Int32(32)) > Int32(200)
                    for Ci in (globalCounter + Int32(32) - Int32(200)):(globalCounter + Int32(32) - Int32(200) + Int32(2) * e - Int32(1))
                        CornerCase = set_bit(CornerCase, Ci)
                    end
                elseif (globalCounter + Int32(32)) >= (Int32(200) - Int32(2) * e)
                    for Ci in Int32(0):(Int32(2) * e - Int32(1))
                        CornerCase = set_bit(CornerCase, Ci)
                    end
                end
                DiagonalResult = DiagonalResult | CornerCase
                localCounter = clz(DiagonalResult)
            end
            if localCounter > localCounterMax
                localCounterMax = localCounter
            end
        end

        Max_leading_zeros = Int32(0)

        if (j == Int32(6)) && ((localCounterMax ÷ Int32(2)) * Int32(2) >= Int32(8))
            Max_leading_zeros = Int32(8)
            break
        elseif (localCounterMax ÷ Int32(2) * Int32(2)) > Max_leading_zeros
            Max_leading_zeros = (localCounterMax ÷ Int32(2)) * Int32(2)
        end

        if ((Max_leading_zeros ÷ Int32(2)) < Int32(16)) && (j < Int32(5))
            AccumulatedErrs += Int32(1)
        elseif (j == Int32(6)) && ((Max_leading_zeros ÷ Int32(2)) < Int32(4))
            AccumulatedErrs += Int32(1)
        end

        if AccumulatedErrs > F_ErrorThreshold
            result = Int32(0)
            break
        end

        if ShiftValue + Max_leading_zeros + Int32(2) >= Int32(32)
            j += Int32(1)
        end

        if Max_leading_zeros == Int32(32)
            globalCounter += Max_leading_zeros
        else
            ShiftValue = rem(ShiftValue + Max_leading_zeros + Int32(2), Int32(32))
            globalCounter += Max_leading_zeros + Int32(2)
        end
    end
    @inbounds Ftest_Results[tid+1] = result
    return nothing
end

@inline function sneaky_snake(i, F_ReadSeq, F_RefSeq, Ftest_Results, F_ErrorThreshold)
    snake_one(clz_dev, (i - 1) % Int32, F_ReadSeq, F_RefSeq, Ftest_Results, F_ErrorThreshold)
end

function sneaky_snake_ref(F_ReadSeq, F_RefSeq, Ftest_Results, NumReads, F_ErrorThreshold)
    for tid in Int32(0):Int32(NumReads - 1)
        snake_one(clz_ref, tid, F_ReadSeq, F_RefSeq, Ftest_Results, F_ErrorThreshold)
    end
end

# Packs bases 2 bits each (A=00, C=01, G=10, T=11), MSB first, 8 words per read.
function encode!(seq, p, ReadLength, this_read)
    for j in 0:ReadLength-1
        c = codeunit(p, j + 1)
        w = (j * 2 ÷ 32) + this_read * NBytes + 1
        if c == UInt8('C')
            seq[w] = set_bit(seq[w], 31 - ((j % 16) * 2 + 1))
        elseif c == UInt8('G')
            seq[w] = set_bit(seq[w], 31 - ((j % 16) * 2))
        elseif c == UInt8('T')
            seq[w] = set_bit(seq[w], 31 - ((j % 16) * 2))
            seq[w] = set_bit(seq[w], 31 - ((j % 16) * 2 + 1))
        end
    end
end

function main(args)
    if length(args) != 4
        @printf("Usage: ./%s [ReadLength] [ReadandRefFile] [#reads] [repeat]\n", PROGRAM_FILE)
        exit(-1)
    end
    ReadLength = parse(Int, args[1])
    NumReads = parse(Int, args[3])
    repeat = parse(Int, args[4])

    ReadSeq = zeros(UInt32, NumReads * 8)
    RefSeq = zeros(UInt32, NumReads * 8)
    DFinal_Results = zeros(Int32, NumReads)
    HFinal_Results = zeros(Int32, NumReads)

    if !isfile(args[2])
        @printf("The file %s does not exist or you do not have access permission\n", args[2])
        return
    end
    open(args[2]) do fp
        for this_read in 0:NumReads-1
            line = readline(fp; keep = true)
            for (tokenIndex, p) in enumerate(split(line, '\t'; keepempty = false))
                if tokenIndex == 1
                    encode!(ReadSeq, p, ReadLength, this_read)
                elseif tokenIndex == 2
                    encode!(RefSeq, p, ReadLength, this_read)
                end
            end
        end
    end

    Dev_ReadSeq = JACC.array(ReadSeq)
    Dev_RefSeq = JACC.array(RefSeq)
    Dev_Results = JACC.array(Int32, NumReads)

    launch(th) = JACC.parallel_for(range = NumReads, f = sneaky_snake,
        args = (Dev_ReadSeq, Dev_RefSeq, Dev_Results, Int32(th)),
        sync = false, threads = 256, shmem_size = 0)
    launch(25)  # JIT warm-up
    JACC.synchronize()

    error = false
    for loopPar in 0:25
        F_ErrorThreshold = Int32((loopPar * ReadLength) ÷ 100)
        ns = elapsed_ns() do
            for n in 1:repeat
                launch(F_ErrorThreshold)
            end
        end
        elapsed_time = Float64(ns ÷ 1000)  # duration_cast<microseconds>
        copyto!(DFinal_Results, 1, Dev_Results, 1, NumReads)

        sneaky_snake_ref(ReadSeq, RefSeq, HFinal_Results, NumReads, F_ErrorThreshold)
        error = DFinal_Results != HFinal_Results
        error && break

        D_accepted = count(==(1), DFinal_Results)
        @printf("Error threshold: %2d | Average kernel time (us): %5.4f | Accepted: %10d | Rejected: %10d\n",
                F_ErrorThreshold, elapsed_time / repeat, D_accepted, NumReads - D_accepted)
    end
    @printf("%s\n", error ? "FAIL" : "PASS")
end

main(ARGS)
