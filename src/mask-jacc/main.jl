# mask: sequence, window, upper/lower (diagonal) masking of a batch of matrices.
# Ported from mask-cuda. Usage: julia --project=../jacc-common main.jl <sequence length> <sequence length> <batch size> <repeat>
# The kernels' B < 0 branches are dead code (the original always passes batch_dim >= 1) and are not ported.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const GPU_THREADS = 256

# Masking predicates on (k, j) with aux = seq_lengths / window_centers.
@inline seq_mask(k, j, aux, radius) = @inbounds k >= aux[j + 1]
@inline window_mask(k, j, aux, radius) = @inbounds k < aux[j + 1] - radius || k > aux[j + 1] + radius
@inline upper_mask(k, j, aux, radius) = k > j
@inline lower_mask(k, j, aux, radius) = k < j
@inline upper_diag_mask(k, j, aux, radius) = k >= j
@inline lower_diag_mask(k, j, aux, radius) = k <= j

# C's int / and % without Julia's divide-by-zero/overflow checks (those made
# the kernels 1.35x slower than CUDA); the divisors here are positive.
@inline cdiv(a::Int32, b::Int32) = Core.Intrinsics.sdiv_int(a, b)
@inline crem(a::Int32, b::Int32) = Core.Intrinsics.srem_int(a, b)

# One element (0-based index), shared by the kernels and the CPU references.
@inline function mask_point(pred, index::Int32, N::Int32, M::Int32, in, aux, radius::Int32, fill_val, out)
    k = crem(index, M)
    j = crem(cdiv(index - k, M), N)
    i = cdiv(index - M * j - k, N * M)
    ind = N * M * i + M * j + k + Int32(1)
    @inbounds out[ind] = pred(k, j, aux, radius) ? fill_val : in[ind]
    return nothing
end

@inline mask_kernel(t, pred, N, M, in, aux, radius, fill_val, out) =
    mask_point(pred, (t - 1) % Int32, N, M, in, aux, radius, fill_val, out)

function mask_cpu(pred, N, M, B, in, aux, radius, fill_val, out)
    Threads.@threads for index in Int32(0):(B * N * M - Int32(1))
        mask_point(pred, index, N, M, in, aux, radius, fill_val, out)
    end
end

function print_mask_ratio(h_out, d_out, fill_val, data_size)
    out = Array(d_out)
    error = h_out != out  # memcmp of ints
    cnt_fill = count(==(fill_val), h_out)
    @printf("%s, Mask ratio: %f\n", error ? "FAIL" : "PASS", Float32(cnt_fill) / data_size)
end

function eval_mask(M, N, B, repeat)
    T = Int32
    fill_val = T(-1)
    radius = Int32(M ÷ 4)  # closely related to mask ratio

    batch_dim = B <= 0 ? 1 : B
    @printf("\nM = %d, N = %d, B = %d\n", M, N, batch_dim)

    data_size = N * M * batch_dim
    window_size = N
    seq_len = N

    h_in = Vector{T}(undef, data_size)
    h_out = Vector{T}(undef, data_size)
    h_seq_len = Vector{Int32}(undef, seq_len)
    h_window = Vector{Int32}(undef, window_size)

    g = CRand(123)
    for i in 1:seq_len
        h_seq_len[i] = crand(g) % Int32(M ÷ 2)  # closely related to mask ratio
    end
    for i in 1:window_size
        h_window[i] = crand(g) % Int32(M)
    end
    for i in 1:data_size
        h_in[i] = crand(g) % Int32(M * N)
    end

    d_in = JACC.array(h_in)
    d_out = JACC.zeros(T, data_size)
    d_window = JACC.array(h_window)
    d_seq_len = JACC.array(h_seq_len)

    N32, M32, B32 = Int32(N), Int32(M), Int32(batch_dim)
    for (name, pred, h_aux, d_aux) in (("sequenceMask", seq_mask, h_seq_len, d_seq_len),
                                       ("windowMask", window_mask, h_window, d_window),
                                       ("upperMask", upper_mask, h_seq_len, d_seq_len),
                                       ("lowerMask", lower_mask, h_seq_len, d_seq_len),
                                       ("upperDiagMask", upper_diag_mask, h_seq_len, d_seq_len),
                                       ("lowerDiagMask", lower_diag_mask, h_seq_len, d_seq_len))
        mask_cpu(pred, N32, M32, B32, h_in, h_aux, radius, fill_val, h_out)

        launch() = JACC.parallel_for(range = data_size, f = mask_kernel,
            args = (pred, N32, M32, d_in, d_aux, radius, fill_val, d_out),
            threads = GPU_THREADS, shmem_size = 0, sync = false)
        launch()  # JIT warm-up (idempotent)
        time = elapsed_ns() do
            for _ in 1:repeat
                launch()
            end
        end
        @printf("Average execution time of %s kernel: %f (us)\n", name, (Float32(time) * 1.0f-3) / repeat)
        print_mask_ratio(h_out, d_out, fill_val, data_size)
    end
end

function main(args)
    if length(args) != 4
        println("Usage: main.jl <sequence length> <sequence length> <batch size> <repeat>")
        exit(1)
    end
    M, N, B, repeat = parse.(Int, args)
    eval_mask(M, N, B, repeat)
end

main(ARGS)
