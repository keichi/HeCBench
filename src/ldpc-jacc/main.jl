# ldpc: QC-LDPC (WiMAX 802.16e, Z = 96) decoder with normalized min-sum and
# log-SPA check-node rules. Ported from ldpc-cuda (constants, output and the
# two-algorithm structure follow -cuda). Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM_SNR = 1
const snr_array = (3.0f0,)
const MIN_FER = 2000000
const MIN_CODEWORD = 2000
const MAX_ITERATION = 10
const CW = Int32(2)
const MCW = Int32(40)
const MAX_SIM = 500

const Z = Int32(96)
const NON_EMPTY_ELMENT = 7
const BLOCK_SIZE_X = Int32((96 + 32 - 1) ÷ 32 * 32)
const THREADS_PER_BLOCK = BLOCK_SIZE_X * CW
const BLK_ROW = Int32(12)
const BLK_COL = Int32(24)
const BLK_INFO = BLK_ROW
const ROW = Z * BLK_ROW
const COL = Z * BLK_COL
const INFO_LEN = Int(BLK_INFO * Z)
const CODEWORD_LEN = Int(BLK_COL * Z)
const H_COMPACT1_ROW = BLK_ROW
const H_COMPACT1_COL = NON_EMPTY_ELMENT
const H_COMPACT2_ROW = BLK_ROW
const H_COMPACT2_COL = BLK_COL

struct HElement
    x::Int8
    y::Int8
    value::Int8
    valid::Int8
end

# 802.16e base matrix (row-major, as matrix.h)
const h_base = permutedims(Int32[
    -1 94 73 -1 -1 -1 -1 -1 55 83 -1 -1  7  0 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1
    -1 27 -1 -1 -1 22 79  9 -1 -1 -1 12 -1  0  0 -1 -1 -1 -1 -1 -1 -1 -1 -1
    -1 -1 -1 24 22 81 -1 33 -1 -1 -1  0 -1 -1  0  0 -1 -1 -1 -1 -1 -1 -1 -1
    61 -1 47 -1 -1 -1 -1 -1 65 25 -1 -1 -1 -1 -1  0  0 -1 -1 -1 -1 -1 -1 -1
    -1 -1 39 -1 -1 -1 84 -1 -1 41 72 -1 -1 -1 -1 -1  0  0 -1 -1 -1 -1 -1 -1
    -1 -1 -1 -1 46 40 -1 82 -1 -1 -1 79  0 -1 -1 -1 -1  0  0 -1 -1 -1 -1 -1
    -1 -1 95 53 -1 -1 -1 -1 -1 14 18 -1 -1 -1 -1 -1 -1 -1  0  0 -1 -1 -1 -1
    -1 11 73 -1 -1 -1  2 -1 -1 47 -1 -1 -1 -1 -1 -1 -1 -1 -1  0  0 -1 -1 -1
    12 -1 -1 -1 83 24 -1 43 -1 -1 -1 51 -1 -1 -1 -1 -1 -1 -1 -1  0  0 -1 -1
    -1 -1 -1 -1 -1 94 -1 59 -1 -1 70 72 -1 -1 -1 -1 -1 -1 -1 -1 -1  0  0 -1
    -1 -1  7 65 -1 -1 -1 -1 39 49 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1  0  0
    43 -1 -1 -1 -1 66 -1 41 -1 -1 -1 26  7 -1 -1 -1 -1 -1 -1 -1 -1 -1 -1  0])
hb(i, j) = h_base[j+1, i+1]  # h_base[i][j], 0-based

# phi(x) = log1p(2 / (e^x - 1)), argument clamped away from zero (see -cuda)
@inline phi(x::Float32) = log1p(2.0f0 / expm1(max(x, 1.0f-6)))

# Check-node kernels. One work item per CUDA thread of the (BLK_ROW, MCW) grid
# of (BLOCK_SIZE_X, CW) blocks. The shared RCache of ldpc_cnp_kernel is
# private to each thread (indexed by its own iRCacheLine), so it lives in
# registers here (rc_k), like the per-thread phi_q array.
@inline function cnp_kernel(i, llr, dt, R, count1, compact1, ::Val{MinSum}, ::Val{First}) where {MinSum, First}
    i0 = (i - 1) % Int32
    iSubRow = i0 % BLOCK_SIZE_X
    t = i0 ÷ BLOCK_SIZE_X
    iCW = t % CW
    t = t ÷ CW
    iBlkRow = t % BLK_ROW
    iMCW = t ÷ BLK_ROW
    iCurrentCW = iMCW * CW + iCW

    size_llr_CW = COL
    size_R_CW = ROW * BLK_COL

    Q_sign = Int32(0)
    sign = 1.0f0
    rmin1 = 1000.0f0
    rmin2 = 1000.0f0
    idx_min = Int32(0)
    phi_sum = 0.0f0

    @inbounds s = Int32(count1[iBlkRow + 1])
    offsetR = size_R_CW * iCurrentCW + iBlkRow * Z + iSubRow

    # The 1st recursion
    @nexprs 7 k -> begin
        rc_k = 0.0f0
        pq_k = 0.0f0
        if Int32(k - 1) < s
            @inbounds h = compact1[(k - 1) * H_COMPACT1_ROW + iBlkRow + 1]
            iBlkCol = Int32(h.y)
            shift_t = iSubRow + Int32(h.value)
            if shift_t >= Z
                shift_t -= Z
            end
            iCol = iBlkCol * Z + shift_t
            if First
                @inbounds Q = llr[size_llr_CW * iCurrentCW + iCol + 1]
            else
                @inbounds rc_k = R[offsetR + iBlkCol * ROW + 1]
                @inbounds Q = llr[size_llr_CW * iCurrentCW + iCol + 1] - rc_k
            end
            Q_abs = abs(Q)
            sq = Int32(Q < 0.0f0)
            sign = sign * Float32(Int32(1) - sq * Int32(2))
            Q_sign |= sq << Int32(k - 1)
            if MinSum
                if Q_abs < rmin1
                    rmin2 = rmin1
                    rmin1 = Q_abs
                    idx_min = Int32(k - 1)
                elseif Q_abs < rmin2
                    rmin2 = Q_abs
                end
            else
                pq_k = phi(Q_abs)
                phi_sum += pq_k
            end
        end
    end

    # The 2nd recursion
    @nexprs 7 k -> begin
        if Int32(k - 1) < s
            sq2 = Float32(Int32(1) - Int32(2) * ((Q_sign >> Int32(k - 1)) & Int32(1)))
            if MinSum
                R_temp = 0.75f0 * sign * sq2 * (Int32(k - 1) != idx_min ? rmin1 : rmin2)
            else
                R_temp = sign * sq2 * phi(phi_sum - pq_k)
            end
            @inbounds h2 = compact1[(k - 1) * H_COMPACT1_ROW + iBlkRow + 1]
            addr = offsetR + Int32(h2.y) * ROW + 1
            @inbounds dt[addr] = First ? R_temp : R_temp - rc_k
            @inbounds R[addr] = R_temp
        end
    end
    return nothing
end

# Variable-node kernels over the (BLK_COL, MCW) grid; Last makes the hard decision.
@inline function vnp_kernel(i, llr, dt, hd, count2, compact2, ::Val{Last}) where {Last}
    i0 = (i - 1) % Int32
    iSubCol = i0 % BLOCK_SIZE_X
    t = i0 ÷ BLOCK_SIZE_X
    iCW = t % CW
    t = t ÷ CW
    iBlkCol = t % BLK_COL
    iMCW = t ÷ BLK_COL
    iCurrentCW = iMCW * CW + iCW

    size_llr_CW = COL
    size_R_CW = ROW * BLK_COL
    iCol = iBlkCol * Z + iSubCol
    llr_index = size_llr_CW * iCurrentCW + iCol + 1

    @inbounds APP = llr[llr_index]
    offsetDt = size_R_CW * iCurrentCW + iBlkCol * ROW
    @inbounds n = Int32(count2[iBlkCol + 1])
    for k in Int32(0):(n - Int32(1))
        @inbounds h = compact2[k * H_COMPACT2_COL + iBlkCol + 1]
        sf = iSubCol - Int32(h.value)
        if sf < 0
            sf += Z
        end
        iRow = Int32(h.x) * Z + sf
        @inbounds APP = APP + dt[offsetDt + iRow + 1]
    end
    if Last
        @inbounds hd[llr_index] = APP > 0.0f0 ? Int32(0) : Int32(1)
    else
        @inbounds llr[llr_index] = APP
    end
    return nothing
end

function decode_iterations(minsum::Val, dev_llr, dev_dt, dev_R, dev_hd, c1, hc1, c2, hc2)
    n1 = Int(BLK_ROW * MCW * THREADS_PER_BLOCK)
    n2 = Int(BLK_COL * MCW * THREADS_PER_BLOCK)
    tpb = Int(THREADS_PER_BLOCK)
    for ii in 0:(MAX_ITERATION - 1)
        JACC.parallel_for(range = n1, f = cnp_kernel, threads = tpb,
                          args = (dev_llr, dev_dt, dev_R, c1, hc1, minsum, Val(ii == 0)),
                          sync = false, shmem_size = 0)
        JACC.parallel_for(range = n2, f = vnp_kernel, threads = tpb,
                          args = (dev_llr, dev_dt, dev_hd, c2, hc2, Val(ii == MAX_ITERATION - 1)),
                          sync = false, shmem_size = 0)
    end
end

# Decode the block in llr_gpu MAX_SIM times; returns the summed time in ns as a float.
function run_decode(minsum::Val, nsim, dev_llr, dev_dt, dev_R, dev_hd, c1, hc1, c2, hc2, llr_gpu)
    total_time = 0.0f0
    for _ in 1:nsim
        copyto!(dev_llr, llr_gpu)
        t = elapsed_ns() do
            decode_iterations(minsum, dev_llr, dev_dt, dev_R, dev_hd, c1, hc1, c2, hc2)
        end
        total_time += Float32(t)
    end
    return total_time
end

# ---------------- host side (cpu.cpp) ----------------
const libm = "libm.so.6"
logf(x::Float32) = ccall((:logf, libm), Float32, (Float32,), x)
powf(x::Float32, y::Float32) = ccall((:powf, libm), Float32, (Float32, Float32), x, y)

function info_gen!(info_bin, g::CRand, seed)
    srand!(g, seed)
    for i in 1:INFO_LEN
        info_bin[i] = crand(g) % Int32(2)
    end
end

function modulation!(trans, code)
    for i in 1:CODEWORD_LEN
        trans[i] = code[i] == 0 ? 1.0f0 : -1.0f0
    end
end

function awgn!(recv, trans, g::CRand, seed, sigma::Float32)
    srand!(g, seed)
    RM = Float32(HeCBenchJACC.RAND_MAX)
    for i in 1:CODEWORD_LEN
        local u1::Float32, u2::Float32, s::Float32
        while true
            randmum = Float32(crand(g)) / RM
            u1 = randmum * 2.0f0 - 1.0f0
            randmum = Float32(crand(g)) / RM
            u2 = randmum * 2.0f0 - 1.0f0
            s = u1 * u1 + u2 * u2
            s >= 1 || break
        end
        # C++ log/sqrt on a float pick the float overloads (logf, sqrtf)
        noise = u1 * sqrt((-2.0f0 * logf(s)) / s)
        recv[i] = trans[i] + noise * sigma
    end
end

function llr_init!(llr, recv, sigma::Float32)
    for i in 1:CODEWORD_LEN
        llr[i] = (recv[i] * 2) / (sigma * sigma)
    end
end

function error_check(info, hard_decision)
    bit_error_total = 0
    frame_error = 0
    for i in 0:(Int(CW * MCW) - 1)
        bit_error = 0
        for j in 1:INFO_LEN
            if info[i * INFO_LEN + j] != hard_decision[i * CODEWORD_LEN + j]
                bit_error += 1
            end
        end
        bit_error != 0 && (frame_error += 1)
        bit_error_total += bit_error
    end
    return bit_error_total, frame_error
end

function structure_encode!(code, s)
    Zi = Int(Z)
    x = zeros(Int32, Int(BLK_INFO), Zi)  # x[i][k] -> x[i+1, k+1]
    sum_x = zeros(Int32, Zi)
    for i in 0:(Int(BLK_INFO) - 1), j in 0:(Int(BLK_INFO) - 1)
        shift = hb(i, j)
        if shift >= 0
            for k in 0:(Zi - 1)
                sk = (k + shift) % Zi
                jj = j * Zi + sk
                x[i+1, k+1] = (x[i+1, k+1] + s[jj+1]) % 2
            end
        end
    end
    for i in 1:Zi, j in 1:Int(BLK_INFO)
        sum_x[i] = (x[j, i] + sum_x[i]) % 2
    end
    id = INFO_LEN
    p0 = copy(sum_x)
    for i in 1:Zi
        id += 1; code[id] = p0[i]
    end
    shift = hb(0, Int(BLK_INFO))  # 7 for WiMAX, so the original's uninitialised j is never read
    pp = [p0[(i + shift) % Zi + 1] for i in 0:(Zi - 1)]
    prev = [(x[1, i] + pp[i]) % 2 for i in 1:Zi]  # p1
    for i in 1:Zi
        id += 1; code[id] = prev[i]
    end
    for r in 2:11  # p2 .. p11 use x[1] .. x[10]; WiMAX adds p0 into p6
        nxt = [(r == 6 ? prev[i] + x[r, i] + p0[i] : prev[i] + x[r, i]) % 2 for i in 1:Zi]
        for i in 1:Zi
            id += 1; code[id] = nxt[i]
        end
        prev = nxt
    end
    for i in 1:INFO_LEN
        code[i] = s[i]
    end
end

function main()
    print("GPU LDPC Decoder\r\nComputing...\r\n")
    algo_name = ("normalized min-sum", "log-SPA")
    h_element_count1 = Int8[6, 7, 7, 6, 6, 7, 6, 6, 7, 6, 6, 6]
    h_element_count2 = Int8[3, 3, 6, 3, 3, 6, 3, 6, 3, 6, 3, 6, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2]

    empty = HElement(0, 0, -1, 0)
    h_compact1 = fill(empty, H_COMPACT1_COL * Int(H_COMPACT1_ROW))  # [k][i] -> k*ROW + i
    for i in 0:(Int(BLK_ROW) - 1)
        k = 0
        for j in 0:(Int(BLK_COL) - 1)
            if hb(i, j) != -1
                h_compact1[k * Int(H_COMPACT1_ROW) + i + 1] = HElement(i, j, hb(i, j), 1)
                k += 1
            end
        end
    end
    h_compact2 = fill(empty, Int(H_COMPACT2_ROW) * Int(H_COMPACT2_COL))  # [k][j] -> k*COL + j
    for j in 0:(Int(BLK_COL) - 1)
        k = 0
        for i in 0:(Int(BLK_ROW) - 1)
            if hb(i, j) != -1
                h_compact2[k * Int(H_COMPACT2_COL) + j + 1] = HElement(i, j, hb(i, j), 1)
                k += 1
            end
        end
    end

    info_bin = zeros(Int32, INFO_LEN)
    codeword = zeros(Int32, CODEWORD_LEN)
    trans = zeros(Float32, CODEWORD_LEN)
    recv = zeros(Float32, CODEWORD_LEN)
    llr = zeros(Float32, CODEWORD_LEN)
    rate = 0.5f0

    ncw = Int(MCW * CW)
    info_bin_gpu = zeros(Int32, ncw * INFO_LEN)
    hard_decision_gpu = zeros(Int32, ncw * CODEWORD_LEN)
    llr_gpu = zeros(Float32, ncw * CODEWORD_LEN)

    dev_llr = JACC.array(Float32, ncw * CODEWORD_LEN)
    dev_dt = JACC.array(Float32, ncw * Int(ROW * BLK_COL))
    dev_R = JACC.array(Float32, ncw * Int(ROW * BLK_COL))
    dev_hd = JACC.array(Int32, ncw * CODEWORD_LEN)
    dev_hc1 = JACC.array(h_compact1)
    dev_hc2 = JACC.array(h_compact2)
    dev_c1 = JACC.array(h_element_count1)
    dev_c2 = JACC.array(h_element_count2)
    dargs = (dev_llr, dev_dt, dev_R, dev_hd, dev_c1, dev_hc1, dev_c2, dev_hc2)

    # JIT warm-up of both rules (untimed, on whatever llr_gpu holds)
    run_decode(Val(true), 1, dargs..., llr_gpu)
    run_decode(Val(false), 1, dargs..., llr_gpu)

    g = CRand(69012)
    total_frame_error = [0, 0]
    total_bit_error = [0, 0]
    for snri in 1:NUM_SNR
        snr = snr_array[snri]
        sigma = 1.0f0 / sqrt(2.0f0 * rate * powf(10.0f0, snr / 10.0f0))
        total_codeword = 0
        total_frame_error .= 0
        total_bit_error .= 0
        while (total_frame_error[1] <= MIN_FER || total_frame_error[2] <= MIN_FER) &&
              total_codeword <= MIN_CODEWORD
            total_codeword += ncw
            for i in 0:(ncw - 1)
                info_gen!(info_bin, g, crand(g))
                structure_encode!(codeword, info_bin)
                modulation!(trans, codeword)
                awgn!(recv, trans, g, crand(g), sigma)
                llr_init!(llr, recv, sigma)
                copyto!(info_bin_gpu, i * INFO_LEN + 1, info_bin, 1, INFO_LEN)
                copyto!(llr_gpu, i * CODEWORD_LEN + 1, llr, 1, CODEWORD_LEN)
            end
            for algo in 1:2
                total_time = run_decode(Val(algo == 1), MAX_SIM, dargs..., llr_gpu)
                copyto!(hard_decision_gpu, dev_hd)
                be, fe = error_check(info_bin_gpu, hard_decision_gpu)
                total_bit_error[algo] += be
                total_frame_error[algo] += fe
                @printf("\n")
                @printf("Check-node update: %s\n", algo_name[algo])
                @printf("Total kernel execution time: %f (s)\n", total_time * 1.0f-9)
                @printf("# codewords = %d, CW=%d, MCW=%d\n", total_codeword, CW, MCW)
                @printf("total bit error = %d\n", total_bit_error[algo])
                @printf("total frame error = %d\n", total_frame_error[algo])
                @printf("BER = %1.2e, FER = %1.2e\n",
                        Float32(total_bit_error[algo]) / Float32(total_codeword) / Float32(INFO_LEN),
                        Float32(total_frame_error[algo]) / Float32(total_codeword))
            end
        end
    end
end

main()
