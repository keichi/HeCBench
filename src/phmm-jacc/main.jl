# phmm: pair-HMM forward algorithm, one launch per cell (i, j) of an
# 11 x 40 grid, ping-ponging two forward matrices.
# Ported from phmm-cuda (the -omp version maps the swapped host pointers
# back, a different design).
# Usage: julia --project=../jacc-common main.jl <repeat>
#
# CUDA runs one block per batch entry with one thread per state; both
# threads compute the same two outputs (exchanged through shared memory)
# and write them redundantly. Here one work item per batch entry computes
# both states. The kernel's cur_j == 0 branch is not ported: the host loop
# starts at j = 1, so it never runs.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const x_dim = 11
const y_dim = 40
const batch = 4
const states = 3

# 0-based row-major offsets + 1 of the C arrays
@inline fidx(i, j, b, s) = ((i * Int32(y_dim + 1) + j) * Int32(batch) + b) * Int32(states - 1) + s + Int32(1)
@inline tidx(i, b, s, t) = ((i * Int32(batch) + b) * Int32(states - 1) + s) * Int32(states) + t + Int32(1)
@inline lidx(a, c, b, s) = ((a * Int32(2) + c) * Int32(batch) + b) * Int32(states - 1) + s + Int32(1)

# CUDA passes the four products through shared memory, so nvcc cannot fuse
# them into the sum; `nofma` (OR with a run-time zero) blocks LLVM's fusion
@inline nofma(x::Float64, z::UInt64) = reinterpret(Float64, reinterpret(UInt64, x) | z)

@inline function pair_hmm_forward(w, cur_i::Int32, cur_j::Int32, fin, trans, emis, like, fout, z::UInt64)
    b = (w - 1) % Int32
    @inbounds begin
        m0 = ntuple(Val(2)) do st
            st = Int32(st - 1)
            s0 = 0.0; s1 = 0.0; s2 = 0.0; s3 = 0.0
            for k in Int32(0):Int32(1)
                t0 = trans[tidx(cur_i - Int32(1), b, k, st)]
                t1 = trans[tidx(cur_i, b, k, st)]
                s0 += fin[fidx(cur_i - Int32(1), cur_j - Int32(1), b, k)] * t0
                s1 += fin[fidx(cur_i - Int32(1), cur_j, b, k)] * t0
                s2 += fin[fidx(cur_i, cur_j - Int32(1), b, k)] * t1
                s3 += fin[fidx(cur_i, cur_j, b, k)] * t1
            end
            s0 = nofma(s0 * like[lidx(Int32(0), Int32(0), b, st)], z)
            s1 = nofma(s1 * like[lidx(Int32(0), Int32(1), b, st)], z)
            s2 = nofma(s2 * like[lidx(Int32(1), Int32(0), b, st)], z)
            s3 = nofma(s3 * like[lidx(Int32(1), Int32(1), b, st)], z)
            (s0 + s1 + s2 + s3) * emis[fidx(cur_i, cur_j, b, st)]
        end
        fout[fidx(cur_i, cur_j, b, Int32(0))] = m0[1]
        fout[fidx(cur_i, cur_j, b, Int32(1))] = m0[2]
    end
    return nothing
end

# std::uniform_real_distribution<double>(0, 1) with std::minstd_rand0:
# generate_canonical<double, 53> takes two draws (log2(range) truncates to 30)
function uniform_double(g::MinStdRand0)
    r = 2147483646.0
    u = (Float64(g() - UInt32(1)) + Float64(g() - UInt32(1)) * r) / (r * r)
    u >= 1.0 && (u = prevfloat(1.0))
    return u
end

function sweep(cur, next, trans, emis, like, repeat)
    for _ in 1:repeat, i in Int32(1):Int32(x_dim), j in Int32(1):Int32(y_dim)
        JACC.parallel_for(range = batch, f = pair_hmm_forward,
                          args = (i, j, cur, trans, emis, like, next, zero(UInt64)),
                          sync = false, shmem_size = 0)
        cur, next = next, cur
    end
    return cur
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    repeat = parse(Int, args[1])

    nf = (x_dim + 1) * (y_dim + 1) * batch * (states - 1)
    h_cur_forward = zeros(nf)
    h_emis = zeros(nf)
    h_trans = zeros((x_dim + 1) * (states - 1) * states * batch)
    h_like = zeros(2 * 2 * (states - 1) * batch)
    h_start = zeros(batch * (states - 1))  # only read by the unported cur_j == 0 branch

    rng = MinStdRand0(123)
    for k in 1:nf  # [i][j][b][s] in row-major order
        h_cur_forward[k] = uniform_double(rng)
        h_emis[k] = uniform_double(rng)
    end
    for k in eachindex(h_trans); h_trans[k] = uniform_double(rng); end
    for k in eachindex(h_start); h_start[k] = uniform_double(rng); end
    for k in eachindex(h_like); h_like[k] = uniform_double(rng); end

    d_cur_forward = JACC.array(h_cur_forward)
    d_next_forward = JACC.zeros(Float64, nf)  # cudaMalloc'd and read before written; fresh memory is zero
    d_emis = JACC.array(h_emis)
    d_trans = JACC.array(h_trans)
    d_like = JACC.array(h_like)

    # JIT warm-up on scratch copies (the sweep updates the matrices in place)
    sweep(copy(d_cur_forward), copy(d_next_forward), d_trans, d_emis, d_like, 1)

    res = Ref(d_cur_forward)
    t = elapsed_ns() do
        res[] = sweep(d_cur_forward, d_next_forward, d_trans, d_emis, d_like, repeat)
    end
    @printf("Total execution time %g milliseconds\n", t * 1e-6)

    copyto!(h_cur_forward, res[])
    checkSum = 0.0
    for k in 1:nf
        checkSum += h_cur_forward[k]
    end
    @printf("Checksum %g\n", checkSum)
end

main(ARGS)
