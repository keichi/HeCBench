# match: brute-force matching of two sets of 16K 128-D points, through ten
# gradually optimized kernels (Match1 global memory; Match2-10 shared-memory
# tiles, float4 loads, register blocking). Ported from match-omp/match-cuda;
# output labels follow -cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NPTS = Int32(2048 * 8)
const NDIM = Int32(128)
const ND4 = NDIM ÷ Int32(4)
const M1W = Int32(128)
const M2W = Int32(16)
const M2H = Int32(16)
const M5W = Int32(16)
const M5H = Int32(16)
const M5R = Int32(4)
const M7W = Int32(32)
const M7H = Int32(32)
const M7R = Int32(4)
const NRX = Int32(2)
const NUM = NRX * M7R

const F4 = NTuple{4, VecElement{Float32}}  # float4, 16-byte aligned (vector loads)

# Zero-filled template for JACC.shared: every buffer is written before it is read.
struct ZeroTemplate{T, L} <: AbstractVector{T} end
Base.size(::ZeroTemplate{T, L}) where {T, L} = (L,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate{Float32}, i::Int) = 0.0f0
Base.@propagate_inbounds Base.getindex(::ZeroTemplate{F4}, i::Int) =
    (VecElement(0.0f0), VecElement(0.0f0), VecElement(0.0f0), VecElement(0.0f0))

# score += v1.x*v2.x; score += v1.y*v2.y; ... in the original's order
@inline function dot4(s::Float32, a::F4, b::F4)
    s += a[1].value * b[1].value
    s += a[2].value * b[2].value
    s += a[3].value * b[3].value
    s += a[4].value * b[4].value
    return s
end

# serial execution on a host (outer loop threaded; each p1 is independent)
function MatchC1(h_pts1, h_pts2, h_score, h_index)
    fill!(h_score, 0.0f0)
    Threads.@threads for p1 in 0:(Int(NPTS) - 1)
        for p2 in 0:(Int(NPTS) - 1)
            score = 0.0f0
            for d in 0:(Int(NDIM) - 1)
                @inbounds score += h_pts1[p1 * NDIM + d + 1] * h_pts2[p2 * NDIM + d + 1]
            end
            if score > h_score[p1 + 1]
                h_score[p1 + 1] = score
                h_index[p1 + 1] = p2
            end
        end
    end
end

function CheckMatches(h_index, h_index2)
    ndiff = 0
    for i in 1:Int(NPTS)
        ndiff += h_index[i] != h_index2[i]
    end
    @printf("Number of incorrect matches: %d\n", ndiff)
end

# ---------------- kernels (work item = CUDA thread, tid = tx + bdx*ty) ----------------

@inline function match1(i, d_pts1, d_pts2, d_score, d_index)
    p1 = (i - 1) % Int32
    max_score = 0.0f0
    index = Int32(-1)
    for p2 in Int32(0):(NPTS - Int32(1))
        score = 0.0f0
        for d in Int32(0):(NDIM - Int32(1))
            @inbounds score += d_pts1[p1 * NDIM + d + 1] * d_pts2[p2 * NDIM + d + 1]
        end
        if score > max_score
            max_score = score
            index = p2
        end
    end
    @inbounds d_score[p1 + 1] = max_score
    @inbounds d_index[p1 + 1] = index
    return nothing
end

# Match2 (S1 = NDIM) and Match3 (S1 = NDIM + 1, padded rows): float buffers
# buffer1 [M2W*S1], buffer2 [M2H*NDIM], scores [M2W*M2H] packed in one array.
@inline function match23(i, d_pts1, d_pts2, d_score, d_index, tmpl, ::Val{S1}) where {S1}
    sh = shared_inline(tmpl)
    B2 = M2W * S1
    SC = B2 + M2H * NDIM
    t = (i - 1) % Int32
    tid = t % (M2W * M2H)
    tx = tid % M2W
    ty = tid ÷ M2W
    idx = tx + M2W * ty
    bp1 = M2W * (t ÷ (M2W * M2H))
    @inbounds begin
        if ty < M2W
            for d in tx:M2W:(NDIM - Int32(1)), j in ty:M2H:(M2W - Int32(1))
                sh[j * S1 + d + 1] = d_pts1[(bp1 + j) * NDIM + d + 1]
            end
        end
        JACC.sync_workgroup()

        max_score = 0.0f0
        index = Int32(-1)
        for bp2 in Int32(0):M2H:(NPTS - Int32(1))
            for d in tx:M2W:(NDIM - Int32(1))
                sh[B2 + ty * NDIM + d + 1] = d_pts2[(bp2 + ty) * NDIM + d + 1]
            end
            JACC.sync_workgroup()

            score = 0.0f0
            for d in Int32(0):(NDIM - Int32(1))
                score += sh[tx * S1 + d + 1] * sh[B2 + ty * NDIM + d + 1]
            end
            sh[SC + idx + 1] = score
            JACC.sync_workgroup()

            if ty == 0
                for k in Int32(0):(M2H - Int32(1))
                    if sh[SC + k * M2W + tx + 1] > max_score
                        max_score = sh[SC + k * M2W + tx + 1]
                        index = bp2 + k
                    end
                end
            end
            JACC.sync_workgroup()
        end

        if ty == 0
            d_score[bp1 + tx + 1] = max_score
            d_index[bp1 + tx + 1] = index
        end
    end
    return nothing
end

# Match4: float4 buffers buffer1 [M2W*(ND4+1)], buffer2 [M2H*ND4], then
# scores [M2W*M2H] floats (64 float4 slots).
@inline function match4(i, p1v, p2v, d_score, d_index, tmpl)
    sh = shared_inline(tmpl)
    shf = reinterpret(Float32, sh)
    S1 = ND4 + Int32(1)
    B2 = M2W * S1
    SC = (B2 + M2H * ND4) * Int32(4)  # float offset of scores
    t = (i - 1) % Int32
    tid = t % (M2W * M2H)
    tx = tid % M2W
    ty = tid ÷ M2W
    idx = tx + M2W * ty
    bp1 = M2W * (t ÷ (M2W * M2H))
    @inbounds begin
        if ty < M2W
            for d in tx:M2W:(ND4 - Int32(1)), j in ty:M2H:(M2W - Int32(1))
                sh[j * S1 + d + 1] = p1v[(bp1 + j) * ND4 + d + 1]
            end
        end
        JACC.sync_workgroup()

        max_score = 0.0f0
        index = Int32(-1)
        for bp2 in Int32(0):M2H:(NPTS - Int32(1))
            for d in tx:M2W:(ND4 - Int32(1))
                sh[B2 + ty * ND4 + d + 1] = p2v[(bp2 + ty) * ND4 + d + 1]
            end
            JACC.sync_workgroup()

            score = 0.0f0
            for d in Int32(0):(ND4 - Int32(1))
                score = dot4(score, sh[tx * S1 + d + 1], sh[B2 + ty * ND4 + d + 1])
            end
            shf[SC + idx + 1] = score
            JACC.sync_workgroup()

            if ty == 0
                for k in Int32(0):(M2H - Int32(1))
                    if shf[SC + k * M2W + tx + 1] > max_score
                        max_score = shf[SC + k * M2W + tx + 1]
                        index = bp2 + k
                    end
                end
            end
            JACC.sync_workgroup()
        end

        if ty == 0
            d_score[bp1 + tx + 1] = max_score
            d_index[bp1 + tx + 1] = index
        end
    end
    return nothing
end

# Match5 (scores in shared memory, Six = false) and Match6 (per-thread maxima,
# reduced through buffer1 reused as scores/indices, Six = true).
@inline function match56(i, p1v, p2v, d_score, d_index, tmpl, ::Val{Six}) where {Six}
    sh = shared_inline(tmpl)
    shf = reinterpret(Float32, sh)
    shi = reinterpret(Int32, sh)
    S1 = ND4 + Int32(1)
    B2 = M5W * S1
    SC = (B2 + M5H * ND4) * Int32(4)
    t = (i - 1) % Int32
    tid = t % (M5W * M5H)
    tx = tid % M5W
    ty = tid ÷ M5W
    bp1 = M5W * (t ÷ (M5W * M5H))
    @inbounds begin
        if ty < M5W
            for d in tx:M5W:(ND4 - Int32(1)), j in ty:M5H:(M5W - Int32(1))
                sh[j * S1 + d + 1] = p1v[(bp1 + j) * ND4 + d + 1]
            end
        end
        Six || JACC.sync_workgroup()

        max_score = 0.0f0
        index = Int32(-1)
        for bp2 in Int32(0):M5H:(NPTS - Int32(1))
            for d in tx:M5W:(ND4 - Int32(1))
                sh[B2 + ty * ND4 + d + 1] = p2v[(bp2 + ty) * ND4 + d + 1]
            end
            JACC.sync_workgroup()

            if ty < M5H ÷ M5R
                @nexprs 4 dy -> s_dy = 0.0f0
                for d in Int32(0):(ND4 - Int32(1))
                    v1 = sh[tx * S1 + d + 1]
                    @nexprs 4 dy -> s_dy = dot4(s_dy, v1, sh[(M5R * ty + Int32(dy - 1)) * ND4 + B2 + d + 1])
                end
                if Six
                    @nexprs 4 dy -> begin
                        if s_dy > max_score
                            max_score = s_dy
                            index = bp2 + M5R * ty + Int32(dy - 1)
                        end
                    end
                else
                    @nexprs 4 dy -> (shf[SC + tx + M5W * (M5R * ty + Int32(dy - 1)) + 1] = s_dy)
                end
            end
            JACC.sync_workgroup()

            if !Six
                if ty == 0
                    for k in Int32(0):(M5H - Int32(1))
                        if shf[SC + k * M2W + tx + 1] > max_score
                            max_score = shf[SC + k * M5W + tx + 1]
                            index = bp2 + k
                        end
                    end
                end
                JACC.sync_workgroup()
            end
        end

        if Six
            IX = M5W * M5H ÷ M5R  # indices = (int*)&scores[M5W*M5H/M5R]
            if ty < M5H ÷ M5R
                shf[ty * M5W + tx + 1] = max_score
                shi[IX + ty * M5W + tx + 1] = index
            end
            JACC.sync_workgroup()
            if ty == 0
                max_score = shf[tx + 1]
                index = shi[IX + tx + 1]
                for y in Int32(0):(M5H ÷ M5R - Int32(1))
                    if shf[y * M5W + tx + 1] > max_score
                        max_score = shf[y * M5W + tx + 1]
                        index = shi[IX + y * M5W + tx + 1]
                    end
                end
                d_score[bp1 + tx + 1] = max_score
                d_index[bp1 + tx + 1] = index
            end
        elseif ty == 0
            d_score[bp1 + tx + 1] = max_score
            d_index[bp1 + tx + 1] = index
        end
    end
    return nothing
end

# Final step of Match7-10: per-row maxima through buffer1 reused as
# scores [M7W*M7H/M7R] and indices.
@inline function reduce_rows7(shf, shi, tx, ty, d_score, d_index, bp1)
    IX = M7W * M7H ÷ M7R
    @inbounds if ty == 0
        max_score = shf[tx + 1]
        index = shi[IX + tx + 1]
        for y in Int32(0):(M7H ÷ M7R - Int32(1))
            if shf[y * M7W + tx + 1] > max_score
                max_score = shf[y * M7W + tx + 1]
                index = shi[IX + y * M7W + tx + 1]
            end
        end
        d_score[bp1 + tx + 1] = max_score
        d_index[bp1 + tx + 1] = index
    end
    return nothing
end

# Match7: block (M7W, M7H/M7R), buffer1 [M7W*ND4] with skewed columns,
# buffer2 [M7H*ND4]; each thread scores M7R rows.
@inline function match7(i, p1v, p2v, d_score, d_index, tmpl)
    sh = shared_inline(tmpl)
    shf = reinterpret(Float32, sh)
    shi = reinterpret(Int32, sh)
    NT = M7W * (M7H ÷ M7R)
    B2 = M7W * ND4
    t = (i - 1) % Int32
    tid = t % NT
    tx = tid % M7W
    ty = tid ÷ M7W
    bp1 = M7W * (t ÷ NT)
    @inbounds begin
        for d in tx:M7W:(ND4 - Int32(1)), j in ty:(M7H ÷ M7R):(M7W - Int32(1))
            sh[j * ND4 + (d + j) % ND4 + 1] = p1v[(bp1 + j) * ND4 + d + 1]
        end

        max_score = 0.0f0
        index = Int32(-1)
        for bp2 in Int32(0):M7H:(NPTS - Int32(1))
            for d in tx:M7W:(ND4 - Int32(1)), j in ty:(M7H ÷ M7R):(M7H - Int32(1))
                sh[B2 + j * ND4 + d + 1] = p2v[(bp2 + j) * ND4 + d + 1]
            end
            JACC.sync_workgroup()

            @nexprs 4 dy -> s_dy = 0.0f0
            for d in Int32(0):(ND4 - Int32(1))
                v1 = sh[tx * ND4 + (d + tx) % ND4 + 1]
                @nexprs 4 dy -> s_dy = dot4(s_dy, v1, sh[B2 + (M7R * ty + Int32(dy - 1)) * ND4 + d + 1])
            end
            @nexprs 4 dy -> begin
                if s_dy > max_score
                    max_score = s_dy
                    index = bp2 + M7R * ty + Int32(dy - 1)
                end
            end
            JACC.sync_workgroup()
        end

        shf[ty * M7W + tx + 1] = max_score
        shi[M7W * M7H ÷ M7R + ty * M7W + tx + 1] = index
        JACC.sync_workgroup()
    end
    reduce_rows7(shf, shi, tx, ty, d_score, d_index, bp1)
    return nothing
end

# Match8 (block (M7W, M7H/M7R), only the first M7W*M7H/M7R/NRX threads
# compute) and Match9 (block (M7W, M7H/M7R/NRX), all compute): each thread
# scores M7R rows against NRX points.
@inline function match89(i, p1v, p2v, d_score, d_index, tmpl, ::Val{BY}) where {BY}
    sh = shared_inline(tmpl)
    shf = reinterpret(Float32, sh)
    shi = reinterpret(Int32, sh)
    NT = M7W * BY
    B2 = M7W * ND4
    HX = M7W ÷ NRX
    t = (i - 1) % Int32
    tid = t % NT
    tx = tid % M7W
    ty = tid ÷ M7W
    bp1 = M7W * (t ÷ NT)
    @inbounds begin
        for d in tx:M7W:(ND4 - Int32(1)), j in ty:BY:(M7W - Int32(1))
            sh[j * ND4 + (d + j) % ND4 + 1] = p1v[(bp1 + j) * ND4 + d + 1]
        end

        m_1 = 0.0f0; m_2 = 0.0f0
        x_1 = Int32(-1); x_2 = Int32(-1)
        idx = ty * M7W + tx
        ix = idx % HX
        iy = idx ÷ HX
        active = idx < M7W * M7H ÷ M7R ÷ NRX
        for bp2 in Int32(0):M7H:(NPTS - Int32(1))
            for d in tx:M7W:(ND4 - Int32(1)), j in ty:BY:(M7H - Int32(1))
                sh[B2 + j * ND4 + d + 1] = p2v[(bp2 + j) * ND4 + d + 1]
            end
            JACC.sync_workgroup()

            if active
                @nexprs 4 dy -> @nexprs 2 r -> s_dy_r = 0.0f0
                for d in Int32(0):(ND4 - Int32(1))
                    @nexprs 2 r -> v_r = sh[(HX * Int32(r - 1) + ix) * ND4 + (d + HX * Int32(r - 1) + ix) % ND4 + 1]
                    @nexprs 4 dy -> begin
                        v2 = sh[B2 + (M7R * iy + Int32(dy - 1)) * ND4 + d + 1]
                        @nexprs 2 r -> s_dy_r = dot4(s_dy_r, v_r, v2)
                    end
                end
                @nexprs 4 dy -> @nexprs 2 r -> begin
                    if s_dy_r > m_r
                        m_r = s_dy_r
                        x_r = bp2 + M7R * iy + Int32(dy - 1)
                    end
                end
            end
            JACC.sync_workgroup()
        end

        IX = M7W * M7H ÷ M7R
        if active
            @nexprs 2 r -> begin
                shf[iy * M7W + HX * Int32(r - 1) + ix + 1] = m_r
                shi[IX + iy * M7W + HX * Int32(r - 1) + ix + 1] = x_r
            end
        end
        JACC.sync_workgroup()
    end
    reduce_rows7(shf, shi, tx, ty, d_score, d_index, bp1)
    return nothing
end

# Match10: like Match8 with buffer2 [M7H*NUM] streamed in NUM-float4 slices,
# the next slice prefetched into a register.
@inline function match10(i, p1v, p2v, d_score, d_index, tmpl)
    sh = shared_inline(tmpl)
    shf = reinterpret(Float32, sh)
    shi = reinterpret(Int32, sh)
    BY = M7H ÷ M7R
    NT = M7W * BY
    B2 = M7W * ND4
    HX = M7W ÷ NRX
    t = (i - 1) % Int32
    tid = t % NT
    tx = tid % M7W
    ty = tid ÷ M7W
    bp1 = M7W * (t ÷ NT)
    @inbounds begin
        for d in tx:M7W:(ND4 - Int32(1)), j in ty:BY:(M7W - Int32(1))
            sh[j * ND4 + (d + j) % ND4 + 1] = p1v[(bp1 + j) * ND4 + d + 1]
        end

        m_1 = 0.0f0; m_2 = 0.0f0
        x_1 = Int32(-1); x_2 = Int32(-1)
        idx = ty * M7W + tx
        ix = idx % HX
        iy = idx ÷ HX
        active = idx < M7W * M7H ÷ M7R ÷ NRX
        dl = idx % NUM
        jl = idx ÷ NUM
        for bp2 in Int32(0):M7H:(NPTS - Int32(1))
            @nexprs 4 dy -> @nexprs 2 r -> s_dy_r = 0.0f0
            sh[B2 + jl * NUM + dl + 1] = p2v[(bp2 + jl) * ND4 + dl + 1]
            JACC.sync_workgroup()
            for dp in Int32(0):NUM:(ND4 - Int32(1))
                more = dp < ND4 - NUM
                temp = more ? p2v[(bp2 + jl) * ND4 + dp + dl + NUM + 1] : sh[B2 + 1]
                if active
                    for d in Int32(0):(NUM - Int32(1))
                        @nexprs 2 r -> v_r = sh[((HX * Int32(r - 1) + ix) << 5) + ((dp + d + HX * Int32(r - 1) + ix) & Int32(31)) + 1]
                        @nexprs 4 dy -> begin
                            v2 = sh[B2 + (M7R * iy + Int32(dy - 1)) * NUM + d + 1]
                            @nexprs 2 r -> s_dy_r = dot4(s_dy_r, v_r, v2)
                        end
                    end
                end
                JACC.sync_workgroup()
                if more
                    sh[B2 + jl * NUM + dl + 1] = temp
                    JACC.sync_workgroup()
                end
            end
            @nexprs 4 dy -> @nexprs 2 r -> begin
                if s_dy_r > m_r
                    m_r = s_dy_r
                    x_r = bp2 + M7R * iy + Int32(dy - 1)
                end
            end
            JACC.sync_workgroup()
        end

        IX = M7W * M7H ÷ M7R
        if active
            @nexprs 2 r -> begin
                shf[iy * M7W + HX * Int32(r - 1) + ix + 1] = m_r
                shi[IX + iy * M7W + HX * Int32(r - 1) + ix + 1] = x_r
            end
        end
        JACC.sync_workgroup()
    end
    reduce_rows7(shf, shi, tx, ty, d_score, d_index, bp1)
    return nothing
end

# ---------------- host ----------------

function main(args)
    if length(args) != 1
        @printf("Usage: %s <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    rep = parse(Int, args[1])

    np = Int(NPTS) * Int(NDIM)
    h_pts1 = Vector{Float32}(undef, np)
    h_pts2 = Vector{Float32}(undef, np)
    h_index = zeros(Int32, NPTS)
    h_score = zeros(Float32, NPTS)
    h_index2 = zeros(Int32, NPTS)
    h_score2 = zeros(Float32, NPTS)

    println()
    psize = sizeof(Float32) * Int(NPTS)
    @printf("Data size:   %g MB\n", 2.0 * psize * NDIM / 1024 / 1024)

    d_pts1 = JACC.array(Float32, np)
    d_pts2 = JACC.array(Float32, np)
    d_index = JACC.array(Int32, NPTS)
    d_score = JACC.array(Float32, NPTS)

    g = CRand(1)  # rand() without srand
    RM = Float32(HeCBenchJACC.RAND_MAX)
    for i in 0:(Int(NPTS) - 1)
        sum1 = 0.0f0
        sum2 = 0.0f0
        for d in 1:Int(NDIM)
            v = Float32(crand(g)) / RM
            h_pts1[i * NDIM + d] = v
            sum1 += v
            v = Float32(crand(g)) / RM
            h_pts2[i * NDIM + d] = v
            sum2 += v
        end
        sum1 = Float32(sqrt(Float64(NDIM)) / sum1)
        sum2 = Float32(sqrt(Float64(NDIM)) / sum2)
        for d in 1:Int(NDIM)
            h_pts1[i * NDIM + d] *= sum1
            h_pts2[i * NDIM + d] *= sum2
        end
    end

    t0 = time_ns()
    MatchC1(h_pts1, h_pts2, h_score, h_index)
    delay = (time_ns() - t0) * 1e-6
    @printf("MatchCPU1:   %g ms  %g Gflops\n", delay, 2.0 * NPTS * NPTS * NDIM / delay / 1024 / 1024)

    copyto!(d_pts1, h_pts1)
    copyto!(d_pts2, h_pts2)
    p1v = reinterpret(F4, d_pts1)  # ((float4*)d_pts1)
    p2v = reinterpret(F4, d_pts2)

    flops = 2.0 * NPTS * NPTS * NDIM
    T23(S1) = ZeroTemplate{Float32, Int(M2W * S1 + M2H * NDIM + M2W * M2H)}()
    T4 = ZeroTemplate{F4, Int(M2W * (ND4 + 1) + M2H * ND4 + M2W * M2H ÷ 4)}()  # + scores
    T6 = ZeroTemplate{F4, Int(M5W * (ND4 + 1) + M5H * ND4)}()
    T5 = ZeroTemplate{F4, length(T6) + Int(M5W * M5H ÷ 4)}()                  # + scores
    T7 = ZeroTemplate{F4, Int(M7W * ND4 + M7H * ND4)}()
    T10 = ZeroTemplate{F4, Int(M7W * ND4 + M7H * NUM)}()
    nb2 = Int(NPTS ÷ M2W)
    nb7 = Int(NPTS ÷ M7W)
    kernels = (
        ("MatchGPU1:", match1, Int(M1W), Int(NPTS ÷ M1W), (d_pts1, d_pts2, d_score, d_index)),
        ("MatchGPU2:", match23, 256, nb2, (d_pts1, d_pts2, d_score, d_index, T23(NDIM), Val(NDIM))),
        ("MatchGPU3:", match23, 256, nb2, (d_pts1, d_pts2, d_score, d_index, T23(NDIM + Int32(1)), Val(NDIM + Int32(1)))),
        ("MatchGPU4:", match4, 256, nb2, (p1v, p2v, d_score, d_index, T4)),
        ("MatchGPU5:", match56, 256, nb2, (p1v, p2v, d_score, d_index, T5, Val(false))),
        ("MatchGPU6:", match56, 256, nb2, (p1v, p2v, d_score, d_index, T6, Val(true))),
        ("MatchGPU7:", match7, 256, nb7, (p1v, p2v, d_score, d_index, T7)),
        ("MatchGPU8:", match89, 256, nb7, (p1v, p2v, d_score, d_index, T7, Val(M7H ÷ M7R))),
        ("MatchGPU9:", match89, 128, nb7, (p1v, p2v, d_score, d_index, T7, Val(M7H ÷ M7R ÷ NRX))),
        ("MatchGPU10:", match10, 256, nb7, (p1v, p2v, d_score, d_index, T10)),
    )
    for (label, f, nt, nb, kargs) in kernels
        run_match(label, f, nt, nb, kargs, rep, flops, d_score, d_index, h_index, h_index2, h_score2)
    end
end

shmem_bytes(a::Tuple) = (t = a[end] isa Val ? a[end-1] : a[end];
                         t isa ZeroTemplate ? sizeof(eltype(t)) * length(t) : 0)

function run_match(label, f, nt, nb, kargs, rep, flops, d_score, d_index, h_index, h_index2, h_score2)
    sz = shmem_bytes(kargs)
    reps = Ref(1)
    work = () -> for _ in 1:reps[]
        JACC.parallel_for(range = nt * nb, f = f, threads = nt, args = kargs, sync = false, shmem_size = sz)
    end
    elapsed_ns(work)  # JIT warm-up of the kernel and the timed closure (untimed)
    reps[] = rep
    t = elapsed_ns(work)
    delay = Int(t) * 1e-6 / rep
    @printf("%s   %g ms  %g Gflops\n", label, delay, flops / delay / 1024 / 1024)
    copyto!(h_index2, d_index)
    copyto!(h_score2, d_score)
    CheckMatches(h_index, h_index2)
end

main(ARGS)
