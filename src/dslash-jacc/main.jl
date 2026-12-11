# dslash: MILC improved staggered (Kogut-Susskind) fermion Dslash on a 32^4 lattice.
# Ported from dslash-cuda as built by CMake: PRECISION 2 (double, EPISON 2e-6),
# LDIM 32, -use_fast_math (the Makefile instead sets PRECISION=1, single).
# Usage: julia main.jl <workgroup size>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const Real_ = Float64
const EPISON = 2e-6
const ITERATIONS = 100
const LDIM = 32
const WARMUPS = 1
const VERBOSE = 1
const nx = LDIM; const ny = LDIM; const nz = LDIM; const nt = LDIM
const sites_on_node = LDIM^4
const even_sites_on_node = sites_on_node ÷ 2
# su3_matrix: 3x3 complex = 18 reals, row-major, (real, imag); su3_vector: 3 complex = 6 reals
const MAT = 18
const VEC = 6

# Row i (0-based) of a * b as (real, imag), CMULSUM order. Shared by kernel and reference.
@inline function mat_vec_row(A, ma, i, B, vb)
    xr = zero(eltype(A))
    xi = zero(eltype(A))
    @inbounds for j in 0:2
        ar = A[ma * MAT + 2 * (3 * i + j) + 1]
        ai = A[ma * MAT + 2 * (3 * i + j) + 2]
        br = B[vb * VEC + 2 * j + 1]
        bi = B[vb * VEC + 2 * j + 2]
        xr += ar * br - ai * bi
        xi += ar * bi + ai * br
    end
    return xr, xi
end

# c = a * b (mult_su3_mat_vec) as a 6-tuple
@inline function mat_vec(A, ma, B, vb)
    r0, i0 = mat_vec_row(A, ma, 0, B, vb)
    r1, i1 = mat_vec_row(A, ma, 1, B, vb)
    r2, i2 = mat_vec_row(A, ma, 2, B, vb)
    return (r0, i0, r1, i1, r2, i2)
end

# 4 directions: mult_su3_mat_vec, then 3x mult_su3_mat_vec_sum (c += x)
@inline function mat_vec_4dir(A, s, B, idx)
    @inbounds begin
        c = mat_vec(A, 4 * s, B, idx[4 * s + 1])
        c = map(+, c, mat_vec(A, 4 * s + 1, B, idx[4 * s + 2]))
        c = map(+, c, mat_vec(A, 4 * s + 2, B, idx[4 * s + 3]))
        c = map(+, c, mat_vec(A, 4 * s + 3, B, idx[4 * s + 4]))
    end
    return c
end

@inline function make_back(i, d_fat, d_lng, d_bck, d_bck3, d_fatbck, d_lngbck)
    s = i - 1
    @inbounds for dir in 0:3
        fsrc = 4 * d_bck[4 * s + dir + 1] + dir
        lsrc = 4 * d_bck3[4 * s + dir + 1] + dir
        dst = 4 * s + dir
        for r in 0:2, c in 0:2  # b[r][c] = conj(a[c][r])
            d_fatbck[dst * MAT + 2 * (3 * r + c) + 1] = d_fat[fsrc * MAT + 2 * (3 * c + r) + 1]
            d_fatbck[dst * MAT + 2 * (3 * r + c) + 2] = -d_fat[fsrc * MAT + 2 * (3 * c + r) + 2]
            d_lngbck[dst * MAT + 2 * (3 * r + c) + 1] = d_lng[lsrc * MAT + 2 * (3 * c + r) + 1]
            d_lngbck[dst * MAT + 2 * (3 * r + c) + 2] = -d_lng[lsrc * MAT + 2 * (3 * c + r) + 2]
        end
    end
    return nothing
end

@inline function dslash(i, d_fat, d_lng, d_fatbck, d_lngbck, d_src, d_dst, d_fwd, d_bck, d_fwd3, d_bck3)
    s = i - 1
    @fastmath begin
        d = mat_vec_4dir(d_fat, s, d_src, d_fwd)
        v = mat_vec_4dir(d_lng, s, d_src, d_fwd3)
        d = map(+, d, v)
        v = mat_vec_4dir(d_fatbck, s, d_src, d_bck)
        d = map(-, d, v)
        v = mat_vec_4dir(d_lngbck, s, d_src, d_bck3)
        d = map(-, d, v)
    end
    @inbounds for k in 1:VEC
        d_dst[s * VEC + k] = d[k]
    end
    return nothing
end

function node_index(x, y, z, t)
    xr = (x + nx) % LDIM; yr = (y + ny) % LDIM
    zr = (z + nz) % LDIM; tr = (t + nt) % LDIM
    i = xr + LDIM * (yr + LDIM * (zr + LDIM * tr))
    return (x + y + z + t) % 2 == 0 ? i ÷ 2 : (i + sites_on_node) ÷ 2
end

function set_neighbors(fwd, bck, fwd3, bck3)
    for x in 0:(nx - 1), y in 0:(ny - 1), z in 0:(nz - 1), t in 0:(nt - 1)  # t innermost
        i = node_index(x, y, z, t)
        fwd[4 * i + 1] = node_index(x + 1, y, z, t)
        bck[4 * i + 1] = node_index(x - 1, y, z, t)
        fwd[4 * i + 2] = node_index(x, y + 1, z, t)
        bck[4 * i + 2] = node_index(x, y - 1, z, t)
        fwd[4 * i + 3] = node_index(x, y, z + 1, t)
        bck[4 * i + 3] = node_index(x, y, z - 1, t)
        fwd[4 * i + 4] = node_index(x, y, z, t + 1)
        bck[4 * i + 4] = node_index(x, y, z, t - 1)
        fwd3[4 * i + 1] = node_index(x + 3, y, z, t)
        bck3[4 * i + 1] = node_index(x - 3, y, z, t)
        fwd3[4 * i + 2] = node_index(x, y + 3, z, t)
        bck3[4 * i + 2] = node_index(x, y - 3, z, t)
        fwd3[4 * i + 3] = node_index(x, y, z + 3, t)
        bck3[4 * i + 3] = node_index(x, y, z - 3, t)
        fwd3[4 * i + 4] = node_index(x, y, z, t + 3)
        bck3[4 * i + 4] = node_index(x, y, z, t - 3)
    end
end

# Validation (dslash_fn_field): gathers rebuilt from node_index, not the
# neighbour tables; it uses the device's backward links, as the original does.
function dslash_fn_field(src, dst, fat, lng, fatbck, lngbck)
    fwdsrc = [zeros(Int, sites_on_node) for _ in 1:4]
    bcksrc = [zeros(Int, sites_on_node) for _ in 1:4]
    fwd3src = [zeros(Int, sites_on_node) for _ in 1:4]
    bck3src = [zeros(Int, sites_on_node) for _ in 1:4]
    for x in 0:(nx - 1), y in 0:(ny - 1), z in 0:(nz - 1), t in 0:(nt - 1)
        i = node_index(x, y, z, t) + 1
        fwdsrc[1][i] = node_index(x + 1, y, z, t); bcksrc[1][i] = node_index(x - 1, y, z, t)
        fwdsrc[2][i] = node_index(x, y + 1, z, t); bcksrc[2][i] = node_index(x, y - 1, z, t)
        fwdsrc[3][i] = node_index(x, y, z + 1, t); bcksrc[3][i] = node_index(x, y, z - 1, t)
        fwdsrc[4][i] = node_index(x, y, z, t + 1); bcksrc[4][i] = node_index(x, y, z, t - 1)
        fwd3src[1][i] = node_index(x + 3, y, z, t); bck3src[1][i] = node_index(x - 3, y, z, t)
        fwd3src[2][i] = node_index(x, y + 3, z, t); bck3src[2][i] = node_index(x, y - 3, z, t)
        fwd3src[3][i] = node_index(x, y, z + 3, t); bck3src[3][i] = node_index(x, y, z - 3, t)
        fwd3src[4][i] = node_index(x, y, z, t + 3); bck3src[4][i] = node_index(x, y, z, t - 3)
    end
    four_dir(A, s, srcs) = begin
        c = mat_vec(A, 4 * s, src, srcs[1][s + 1])
        for d in 1:3
            c = map(+, c, mat_vec(A, 4 * s + d, src, srcs[d + 1][s + 1]))
        end
        c
    end
    Threads.@threads for s in 0:(even_sites_on_node - 1)
        d = four_dir(fat, s, fwdsrc)
        d = map(+, d, four_dir(lng, s, fwd3src))
        for k in 1:VEC
            dst[s * VEC + k] = d[k]
        end
    end
    Threads.@threads for s in 0:(even_sites_on_node - 1)
        d = ntuple(k -> dst[s * VEC + k], VEC)
        d = map(-, d, four_dir(fatbck, s, bcksrc))
        d = map(-, d, four_dir(lngbck, s, bck3src))
        for k in 1:VEC
            dst[s * VEC + k] = d[k]
        end
    end
end

function dslash_fn(src, dst, fat, lng, fatbck, lngbck, fwd, bck, fwd3, bck3, iterations, wgsize)
    total_sites = sites_on_node
    total_even_sites = even_sites_on_node
    d_src = JACC.array(src)
    d_fat = JACC.array(fat)
    d_lng = JACC.array(lng)
    d_dst = JACC.array(Real_, total_sites * VEC)
    d_fatbck = JACC.array(Real_, total_sites * 4 * MAT)
    d_lngbck = JACC.array(Real_, total_sites * 4 * MAT)
    d_fwd = JACC.array(fwd)
    d_bck = JACC.array(bck)
    d_fwd3 = JACC.array(fwd3)
    d_bck3 = JACC.array(bck3)

    JACC.parallel_for(range = total_even_sites, f = make_back,
                      args = (d_fat, d_lng, d_bck, d_bck3, d_fatbck, d_lngbck), sync = true, shmem_size = 0)

    if VERBOSE > 0
        println("Running dslash loop")
        println("Setting number of work items to ", total_even_sites)
        println("Setting workgroup size to ", wgsize)
    end
    # The first (warm-up) iteration is untimed, as in the original; it also JIT-compiles.
    tstart = time_ns()
    for iters in 0:(iterations + WARMUPS - 1)
        if iters == WARMUPS
            JACC.synchronize()
            tstart = time_ns()
        end
        JACC.parallel_for(range = total_even_sites, f = dslash,
                          args = (d_fat, d_lng, d_fatbck, d_lngbck, d_src, d_dst, d_fwd, d_bck, d_fwd3, d_bck3),
                          sync = false, threads = wgsize, shmem_size = 0)
        JACC.synchronize()
    end
    ttotal = (time_ns() - tstart) ÷ 1000  # microseconds, as the original's duration_cast

    copyto!(dst, d_dst)
    copyto!(fatbck, d_fatbck)
    copyto!(lngbck, d_lngbck)
    for a in (d_src, d_fat, d_lng, d_dst, d_fatbck, d_lngbck, d_fwd, d_bck, d_fwd3, d_bck3)
        finalize(a)
    end
    return ttotal / 1.0e6
end

fmtg(x) = (s = @sprintf("%g", x); s)

function main(args)
    if length(args) < 1
        println(stderr, "Usage <workgroup size>")
        exit(1)
    end
    workgroup_size = something(tryparse(Int, args[1]), 0)
    iterations = ITERATIONS
    total_sites = sites_on_node

    src = Vector{Real_}(undef, total_sites * VEC)
    dst = zeros(Real_, total_sites * VEC)
    fat = Vector{Real_}(undef, total_sites * 4 * MAT)
    lng = Vector{Real_}(undef, total_sites * 4 * MAT)
    fatbck = zeros(Real_, total_sites * 4 * MAT)
    lngbck = zeros(Real_, total_sites * 4 * MAT)
    fwd = Vector{Int}(undef, total_sites * 4)
    bck = Vector{Int}(undef, total_sites * 4)
    fwd3 = Vector{Int}(undef, total_sites * 4)
    bck3 = Vector{Int}(undef, total_sites * 4)

    set_neighbors(fwd, bck, fwd3, bck3)

    # make_data: the original seeds std::mt19937 from std::random_device (not
    # reproducible), so Julia's RNG stands in; each matrix/vector gets one
    # complex value in all entries, uniform in [-1, 1).
    dis() = Real_(-1.0 + 2.0 * rand())
    for i in 0:(total_sites - 1)
        r = dis(); im_ = dis()
        for k in 0:2
            src[i * VEC + 2k + 1] = r; src[i * VEC + 2k + 2] = im_
        end
        for dir in 0:3
            for A in (fat, lng)
                r = dis(); im_ = dis()
                m = 4 * i + dir
                for e in 0:8
                    A[m * MAT + 2e + 1] = r; A[m * MAT + 2e + 2] = im_
                end
            end
        end
    end

    if VERBOSE > 0
        println("Number of sites = ", LDIM, "^4")
        println("Executing ", iterations, " iterations with ", WARMUPS, " warmups")
        workgroup_size != 0 && println("Threads per group = ", workgroup_size)
    end
    ttotal = dslash_fn(src, dst, fat, lng, fatbck, lngbck, fwd, bck, fwd3, bck3, iterations, workgroup_size)
    VERBOSE > 0 && println("Total execution time = ", fmtg(ttotal), " secs")

    chkdst = zeros(Real_, total_sites * VEC)
    VERBOSE > 0 && println("Validating the result")
    dslash_fn_field(src, chkdst, fat, lng, fatbck, lngbck)
    for i in 0:(even_sites_on_node - 1), k in 0:2
        @assert abs(dst[i * VEC + 2k + 1] - chkdst[i * VEC + 2k + 1]) < EPISON
        @assert abs(dst[i * VEC + 2k + 2] - chkdst[i * VEC + 2k + 2]) < EPISON
    end

    tflop = Float64(iterations) * even_sites_on_node * 1182
    println("Total GFLOP/s = ", fmtg(tflop / ttotal / 1.0e9))
    szmat = MAT * sizeof(Real_); szvec = VEC * sizeof(Real_); szidx = 8
    memory_usage = Float64(even_sites_on_node) * (szmat * 4 * 4 + szvec * 16 + szidx * 16 + szvec)
    println("Total GByte/s (GPU memory) = ", fmtg(iterations * memory_usage / ttotal / 1.0e9))
    if VERBOSE > 0
        memory_allocated = Float64(total_sites) * (szmat * 4 * 4 + szvec * 2 + szidx * 4 * 4)
        println("Total allocation for matrices = ", fmtg(memory_allocated / 1048576.0))
        println("Approximate memory usage = ", fmtg(Sys.maxrss() / 1024.0 / 1024.0))
    end
end

main(ARGS)
