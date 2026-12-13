# permutate: IID permutation testing of NIST SP 800-90B. 10,000 shuffles of
# the input, 18 statistical tests per shuffle on the GPU (counters via
# atomics), then the compression test (bzip2) on shuffles on the CPU.
# Ported from permutate-omp (same as -cuda). input_by_user fixes the sample
# size to 8 bits, so only the non-binary kernels are reachable; the binary
# (size == 1) kernels are not ported.
# Usage: julia --project=../jacc-common main.jl <input file>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUMBER_OF_SAMPLES = 1000000
const BLOCK = 10
const THREAD = 250
const LIBBZ2 = "libbz2.so.1.0"  # the original builds its bundled bzip2 1.0.6

# ---- device functions ----
@inline function LCG_random(seed::UInt64)
    # m = 2^63, a = 2806196910506780709, c = 1; the result is truncated to 32 bits
    seed = ((2806196910506780709 % UInt64) * seed + UInt64(1)) % 0x8000000000000000  # m = 2^63
    return seed, seed % UInt32
end

@inline function shuffling_kernel(t, Ndata, data, len::UInt32, N::UInt32)
    tid = UInt64(t - 1)
    seed = UInt64(0)
    @inbounds for i in UInt64(0):UInt64(len)-1
        idx = i * N + tid
        Ndata[idx+1] = data[i+1]
        seed += Ndata[idx+1]
    end
    seed ⊻= tid
    j = UInt64(len) - 1
    @inbounds while j > 0
        seed, r = LCG_random(seed)
        random = UInt64(r) % j
        idx = random * N + tid
        idx2 = j * N + tid
        tmp = Ndata[idx+1]
        Ndata[idx+1] = Ndata[idx2+1]
        Ndata[idx2+1] = tmp
        j -= 1
    end
    return nothing
end

# Excursion test
@inline function dev_test1(mean::Float64, data, len::UInt32, N::UInt32, tid::UInt64)
    mx = 0.0; sum = 0.0
    @inbounds for i in UInt64(0):UInt64(len)-1
        sum += data[i*N+tid+1]
        temp = abs(sum - ((i + 1) * mean))
        mx < temp && (mx = temp)
    end
    return mx
end

# Directional runs, increases/decreases, runs based on the median
@inline function dev_test2_6(out2::Float64, out5::Float64, median::Float64, data, len::UInt32, N::UInt32, tid::UInt64)
    out1 = 1.0; out4 = 1.0
    run1 = UInt32(1); run2 = UInt32(1); pos = UInt32(0)
    @inbounds begin
    f1 = data[tid+1] <= data[N+tid+1]
    fm1 = data[tid+1] >= median
    fm2 = false
    for i in UInt64(1):UInt64(len)-2
        pos += f1
        a = data[i*N+tid+1]; b = data[(i+1)*N+tid+1]
        f2 = a <= b
        fm2 = a >= median
        if f1 == f2
            run1 += UInt32(1)
        else
            out1 += 1
            run1 > out2 && (out2 = Float64(run1))
            run1 = UInt32(1)
        end
        if fm1 == fm2
            run2 += UInt32(1)
        else
            out4 += 1
            run2 > out5 && (out5 = Float64(run2))
            run2 = UInt32(1)
        end
        f1 = f2; fm1 = fm2
    end
    pos += f1
    fm2 = data[(UInt64(len)-1)*N+tid+1] >= median
    end
    if fm1 == fm2
        run2 += UInt32(1)
    else
        out4 += 1
        run2 > out5 && (out5 = Float64(run2))
        run2 = UInt32(1)
    end
    out3 = pos > (len - pos) ? Float64(pos) : Float64(len - pos)
    return out1, out2, out3, out4, out5
end

# Collision test statistics; dups[256] as four 64-bit words
@inline function dev_test7_8(data, len::UInt32, N::UInt32, tid::UInt64)
    i = UInt64(0); j = UInt64(0)
    cnt = UInt32(0); mx = UInt32(0); avg = 0.0
    @inbounds while i + j < len
        d0 = d1 = d2 = d3 = UInt64(0)
        while i + j < len
            v = data[(i+j)*N+tid+1]
            bit = UInt64(1) << (v & 0x3f)
            w = v >> 6
            word = w == 0 ? d0 : w == 1 ? d1 : w == 2 ? d2 : d3
            if word & bit != 0
                avg += j
                j > mx && (mx = j % UInt32)
                cnt += UInt32(1)
                i += j
                j = UInt64(0)
                break
            else
                w == 0 ? (d0 |= bit) : w == 1 ? (d1 |= bit) : w == 2 ? (d2 |= bit) : (d3 |= bit)
                j += 1
            end
        end
        i += 1
    end
    return avg / Float64(cnt), Float64(mx)
end

# Periodicity and covariance tests
@inline function dev_test9_and_14(data, len::UInt32, N::UInt32, tid::UInt64, lag::UInt32)
    temp1 = 0.0; temp2 = 0.0
    @inbounds for i in UInt64(0):UInt64(len - lag)-1
        a = data[i*N+tid+1]; b = data[(i+lag)*N+tid+1]
        a == b && (temp1 += 1)
        temp2 += Int32(a) * Int32(b)
    end
    return temp1, temp2
end

@inline function rank!(counts, k, r, ref)
    if r > ref
        JACC.@atomic :monotonic counts[k+1] += UInt32(1)
    elseif r == ref
        JACC.@atomic :monotonic counts[k+2] += UInt32(1)
    else
        JACC.@atomic :monotonic counts[k+3] += UInt32(1)
    end
end

# Blocks [0, num_block) of CUDA's grid: test 7-8; blocks [num_block, 2 num_block): the rest.
@inline function statistical_tests_kernel(t, counts, results, mean::Float64, median::Float64, Ndata,
                                          len::UInt32, N::UInt32)
    g = UInt64(t - 1)
    @inbounds if g < N
        tid = g
        r1, r2 = dev_test7_8(Ndata, len, N, tid)
        rank!(counts, 18, r1, results[7])
        rank!(counts, 21, r2, results[8])
    else
        tid = g - N
        r1 = dev_test1(mean, Ndata, len, N, tid)
        rank!(counts, 0, Float32(r1), Float32(results[1]))
        r1, r2, r3, r4, r5 = dev_test2_6(0.0, 0.0, median, Ndata, len, N, tid)
        rank!(counts, 3, r1, results[2])
        rank!(counts, 6, r2, results[3])
        rank!(counts, 9, r3, results[4])
        rank!(counts, 12, r4, results[5])
        rank!(counts, 15, r5, results[6])
        lags = (UInt32(1), UInt32(2), UInt32(8), UInt32(16), UInt32(32))
        for l in 1:5
            r1, r2 = dev_test9_and_14(Ndata, len, N, tid, lags[l])
            rank!(counts, 24 + 3 * (l - 1), r1, results[8+l])
            rank!(counts, 39 + 3 * (l - 1), r2, results[13+l])
        end
    end
    return nothing
end

# ---- host statistical tests (statistical_test.cpp) ----
function calculate_statistics(data::Vector{UInt8}, size, len)
    dmean = 0.0
    for i in 1:len
        dmean += data[i]
    end
    dmean /= Float64(len)
    if size == 1
        dmedian = 0.5
    else
        D = sort(data)
        half = len ÷ 2
        dmedian = len % 2 == 0 ? (Int(D[half+1]) + Int(D[half])) / 2.0 : Float64(D[half+1])
    end
    return dmean, dmedian
end

function excursion_test(dmean, data, len)
    mx = 0.0; sum = 0.0
    for i in 0:len-1
        sum += data[i+1]
        temp = abs(sum - (UInt32(i + 1) * dmean))
        mx < temp && (mx = temp)
    end
    return mx
end

function directional_runs_and_number_of_inc_dec(data, len)
    num_runs = UInt32(1); len_runs = UInt32(1); max_len_runs = UInt32(0); pos = UInt32(0)
    flag1 = data[1] <= data[2]
    for i in 1:len-2
        pos += flag1
        flag2 = data[i+1] <= data[i+2]
        if flag1 == flag2
            len_runs += 1
        else
            num_runs += 1
            len_runs > max_len_runs && (max_len_runs = len_runs)
            len_runs = UInt32(1)
        end
        flag1 = flag2
    end
    pos += flag1
    return Float64(num_runs), Float64(max_len_runs), Float64(max(pos, UInt32(len) - pos))
end

function runs_based_on_median(dmedian, data, len)
    num_runs = UInt32(1); len_runs = UInt32(1); max_len_runs = UInt32(0)
    flag1 = data[1] >= dmedian
    for i in 1:len-1
        flag2 = data[i+1] >= dmedian
        if flag1 == flag2
            len_runs += 1
        else
            num_runs += 1
            len_runs > max_len_runs && (max_len_runs = len_runs)
            len_runs = UInt32(1)
        end
        flag1 = flag2
    end
    return Float64(num_runs), Float64(max_len_runs)
end

function collision_test_statistic(data, size, len)
    dups = falses(1 << size)
    i = 0; j = 0; cnt = UInt32(0); mx = UInt32(0); avg = 0.0
    while i + j < len
        fill!(dups, false)
        while i + j < len
            v = data[i+j+1]
            if dups[v+1]
                collision = j
                avg += collision
                collision > mx && (mx = UInt32(collision))
                cnt += 1
                i += j
                j = 0
                break
            else
                dups[v+1] = true
                j += 1
            end
        end
        i += 1
    end
    return avg / Float64(cnt), Float64(mx)
end

function periodicity_covariance_test(data, len, lag)
    t1 = 0.0; t2 = 0.0
    for i in 1:len-lag
        data[i] == data[i+lag] && (t1 += 1)
        t2 += Int(data[i]) * Int(data[i+lag])
    end
    return t1, t2
end

# Builds "%u %u ... %u" of the samples and returns the bzip2 (level 5) size.
function compression(data, len, size, msg::Vector{UInt8}, dest::Vector{UInt8})
    curlen = 0
    for i in 1:len
        v = data[i]
        if v >= 100
            msg[curlen+1] = UInt8('0') + v ÷ 100; curlen += 1
        end
        if v >= 10
            msg[curlen+1] = UInt8('0') + (v ÷ 10) % 10; curlen += 1
        end
        msg[curlen+1] = UInt8('0') + v % 10
        msg[curlen+2] = UInt8(' ')
        curlen += 2
    end
    curlen > 0 && (curlen -= 1)
    dest_len = Ref{Cuint}(ceil(Cuint, 1.01 * curlen) + 600)
    length(dest) < dest_len[] && resize!(dest, dest_len[])
    rc = ccall((:BZ2_bzBuffToBuffCompress, LIBBZ2), Cint,
               (Ptr{UInt8}, Ref{Cuint}, Ptr{UInt8}, Cuint, Cint, Cint, Cint),
               dest, dest_len, msg, curlen, 5, 0, 0)
    return rc == 0 ? Float64(dest_len[]) : 0.0  # BZ_OK
end

function run_tests(dmean, dmedian, data, size, len, msg, dest)
    results = zeros(19)
    # size is always 8 here (input_by_user)
    results[1] = excursion_test(dmean, data, len)
    results[2], results[3], results[4] = directional_runs_and_number_of_inc_dec(data, len)
    results[5], results[6] = runs_based_on_median(dmedian, data, len)
    results[7], results[8] = collision_test_statistic(data, size, len)
    for (l, lag) in enumerate((1, 2, 8, 16, 32))
        results[8+l], results[13+l] = periodicity_covariance_test(data, len, lag)
    end
    results[19] = compression(data, len, size, msg, dest)
    return results
end

# ---- xoshiro256** shuffle (utils.cpp) ----
rotl(x::UInt64, k) = (x << k) | (x >> (64 - k))
function xoshiro256starstar(s::Vector{UInt64})
    result = rotl(s[2] * 5, 7) * 9
    t = s[2] << 17
    s[3] ⊻= s[1]; s[4] ⊻= s[2]; s[2] ⊻= s[3]; s[1] ⊻= s[4]
    s[3] ⊻= t
    s[4] = rotl(s[4], 45)
    return result
end

function seed_state()
    g = CRand(123)
    s = zeros(UInt64, 4)
    for i in 1:4
        s[i] = UInt64(crand(g))
        s[i] = s[i] << 31
        s[i] ⊻= UInt64(crand(g) & 0xFFFFFFFF)
    end
    return s
end

# 64x64 -> 128 multiply as the original writes it, including its slips
# (m[1] takes out[1] twice; t uses 2^32 rather than 2^64).
function mul_parts(x::UInt64, s::UInt64)
    B1 = (x % UInt32, (x >> 32) % UInt32)
    B2 = (s % UInt32, (s >> 32) % UInt32)
    R0 = R1 = R2 = UInt32(0)
    out = zeros(UInt32, 4)
    pre_eps = eps = UInt32(0)
    for k in 0:2, i in 0:1, j in 0:1
        if i + j == k
            UV = UInt64(B1[i+1]) * UInt64(B2[j+1])
            R0 += UV % UInt32
            pre_eps = R0 < UV % UInt32 ? UInt32(1) : UInt32(0)
            R1 += (UV >> 32) % UInt32
            eps = R1 < (UV >> 32) % UInt32 ? UInt32(1) : UInt32(0)
            R1 += pre_eps
            R1 < pre_eps && (eps += 1)
            pre_eps = eps
            R2 += pre_eps
        end
        if i == 1 && j == 1  # end of the k iteration
            out[k+1] = R0; R0 = R1; R1 = R2; R2 = UInt32(0)
        end
    end
    out[4] = R0
    m0 = ((UInt64(out[4]) << 32) & 0xFFFFFFFF00000000) ⊻ (UInt64(out[3]) & 0xFFFFFFFF)
    m1 = ((UInt64(out[2]) << 32) & 0xFFFFFFFF00000000) ⊻ (UInt64(out[2]) & 0xFFFFFFFF)
    return m0, m1
end

function randomRange64(s::UInt64, st)
    x = xoshiro256starstar(st)
    s == typemax(UInt64) && return x
    s += 1
    m0, l = mul_parts(x, s)
    if l < s
        t = (0x0000000100000000 - s) % s
        while l < t
            x = xoshiro256starstar(st)
            m0, l = mul_parts(x, s)
        end
    end
    return m0
end

function FYshuffle!(data, sample_size, st)
    for i in sample_size-1:-1:1
        r = Int(randomRange64(UInt64(i), st))
        data[r+1], data[i+1] = data[i+1], data[r+1]
    end
end

# ---- GPU part (gpu_permutation_testing) ----
num_runtests(counts) = count(t -> (counts[3t+1] + counts[3t+2] > 5) && (counts[3t+2] + counts[3t+3] > 5), 0:17)

function gpu_permutation_testing(counts, results, mean, median, data, size, len, N, num_block, num_thread)
    loop = 10000 ÷ N
    10000 % N != 0 && (loop += 1)
    d_data = JACC.array(data)
    d_Ndata = JACC.array(UInt8, N * len)
    d_results = JACC.array(results[1:18])
    d_cnt = JACC.array(counts[1:54])
    hcnt = zeros(UInt32, 54)

    # JIT warm-up of both kernels on a small problem (scratch arrays)
    wlen = 64
    w_Ndata = JACC.array(UInt8, N * wlen)
    w_cnt = JACC.zeros(UInt32, 54)
    JACC.parallel_for(range = N, f = shuffling_kernel, threads = num_thread,
        args = (w_Ndata, d_data, UInt32(wlen), UInt32(N)), shmem_size = 0)
    JACC.parallel_for(range = 2N, f = statistical_tests_kernel, threads = num_thread,
        args = (w_cnt, d_results, mean, median, w_Ndata, UInt32(wlen), UInt32(N)), shmem_size = 0)
    copyto!(hcnt, w_cnt)
    num_runtests(hcnt)

    num_runtest = 0
    t0 = time_ns()
    for _ in 1:loop
        JACC.parallel_for(range = N, f = shuffling_kernel, threads = num_thread,
            args = (d_Ndata, d_data, UInt32(len), UInt32(N)), sync = false, shmem_size = 0)
        JACC.parallel_for(range = 2N, f = statistical_tests_kernel, threads = num_thread,
            args = (d_cnt, d_results, mean, median, d_Ndata, UInt32(len), UInt32(N)), sync = false, shmem_size = 0)
        copyto!(hcnt, d_cnt)
        num_runtest = num_runtests(hcnt)
        num_runtest == 18 && break
    end
    t = time_ns() - t0
    counts[1:54] .= hcnt
    return num_runtest == 18, Float64(t) * 1e-9
end

function print_original_test_statistics(r)
    println(">---- Origianl test statistics: ")
    @printf("                        Excursion test = %0.4f \n", r[1])
    @printf("            Number of directional runs = %0.0f \n", r[2])
    @printf("            Length of directional runs = %0.0f \n", r[3])
    @printf("    Numbers of increases and decreases = %0.0f \n", r[4])
    @printf("        Number of runs based on median = %0.0f \n", r[5])
    @printf("        Length of runs based on median = %0.0f \n", r[6])
    @printf("      Average collision test statistic = %0.4f \n", r[7])
    @printf("      Maximum collision test statistic = %0.0f \n", r[8])
    @printf("           Periodicity test (lag =  1) = %0.0f \n", r[9])
    @printf("           Periodicity test (lag =  2) = %0.0f \n", r[10])
    @printf("           Periodicity test (lag =  8) = %0.0f \n", r[11])
    @printf("           Periodicity test (lag = 16) = %0.0f \n", r[12])
    @printf("           Periodicity test (lag = 32) = %0.0f \n", r[13])
    @printf("            Covariance test (lag =  1) = %0.0f \n", r[14])
    @printf("            Covariance test (lag =  2) = %0.0f \n", r[15])
    @printf("            Covariance test (lag =  8) = %0.0f \n", r[16])
    @printf("            Covariance test (lag = 16) = %0.0f \n", r[17])
    @printf("            Covariance test (lag = 32) = %0.0f \n", r[18])
    @printf("                      Compression test = %0.0f \n", r[19])
    println(">------------------------------------------------------< \n")
end

function print_counters(counts)
    println(">---- The ranking(count) of the original test statistics: ")
    println("  #Test   Counter 1  Counter 2  Counter 3")
    for i in 0:18
        @printf("    %2d  %7d   %7d   %7d \n", i + 1, counts[3i+1], counts[3i+2], counts[3i+3])
    end
    println(">------------------------------------------------------< \n")
end

function permutation_testing(data, size, len, numparallel, numblock, numthread)
    println("Start the permutation testing. ")
    counts = zeros(UInt32, 57)
    dmean, dmedian = calculate_statistics(data, size, len)
    println("Performing 19 statistical tests on the original data. ")
    msg = Vector{UInt8}(undef, (floor(Int, log10((1 << size) - 1)) + 2) * len)
    dest = UInt8[]
    results = run_tests(dmean, dmedian, data, size, len, msg, dest)
    print_original_test_statistics(results)

    println("Performing 10,000 iterations(shuffling + 18 statistical tests) in parallel on the GPU. ")
    iidchk, gpu_runtime = gpu_permutation_testing(counts, results, dmean, dmedian, data, size, len,
                                                  numparallel, numblock, numthread)
    if iidchk
        println("Performing 10,000 iterations(shuffling + compression test) in serial on the CPU. ")
        st = seed_state()
        iidchk = false
        test_status = true
        shuffled = copy(data)
        for _ in 1:10000
            if test_status
                FYshuffle!(shuffled, len, st)
                comp_result = compression(shuffled, len, size, msg, dest)
                if comp_result > results[19]
                    counts[55] += 1
                elseif comp_result == results[19]
                    counts[56] += 1
                else
                    counts[57] += 1
                end
                (counts[55] + counts[56] > 5 && counts[56] + counts[57] > 5) && (test_status = false)
            else
                iidchk = true
            end
        end
    else
        println("No need to perform 10,000 compression tests on the CPU. ")
    end
    println("End the permutation testing. \n")
    print_counters(counts)
    @printf("Execution time of the permutation testing processed in the GPU : %.3f sec\n", gpu_runtime)
    return iidchk
end

# input_by_user: fixed parameters, file-size checks
function input_by_user(file)
    if !isfile(file)
        println("File open fails. Please re-enter a file path")
        return nothing
    end
    file_size = filesize(file) % UInt32
    if file_size < NUMBER_OF_SAMPLES
        @printf("The size of the file(%d-byte) is smaller than [the_number_of_samples].\n", file_size)
        return nothing
    end
    println("\n[verbose] is off by default.")
    println()
    return 8, NUMBER_OF_SAMPLES, BLOCK * THREAD, BLOCK, THREAD
end

function main(args)
    file = isempty(args) ? "" : args[1]
    p = input_by_user(file)
    p === nothing && exit(1)
    samplesize, len, numparallel, numblock, numthread = p
    mask = UInt8((1 << samplesize) - 1)
    raw = read(file, len)
    data = zeros(UInt8, len)
    data[1:length(raw)] .= raw .& mask
    iidchk = permutation_testing(data, samplesize, len, numparallel, numblock, numthread)
    if iidchk
        println("==> Assume that the noise source outputs are IID! ")
    else
        println("==> Reject the IID assumption! ")
    end
end

main(ARGS)
