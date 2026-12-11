# multimaterial: cell-centric compact multi-material algorithms (average density,
# pressure, neighbourhood material density), checked against the full-matrix
# CPU version. Ported from multimaterial-cuda as built by CMake (CSR lists, no
# FUSED/LINKED). Usage: julia --project=../jacc-common main.jl [sizex] [sizey] [prob2 prob3 prob4]
# Without the probabilities it reads volfrac.dat (from ../multimaterial-cuda).
import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

crand_d(g) = Float64(crand(g)) / Float64(HeCBenchJACC.RAND_MAX)

function initialise_field_rand(rho, t, p, sizex, sizey, Nmats, prob2, prob3, prob4)
    g = CRand(0)
    prob1 = 1.0 - prob2 - prob3 - prob4
    ncells = sizex * sizey
    q = Nmats ÷ 4
    pick(n) = unsafe_trunc(Int, crand_d(g) * Nmats / 4 + q * (n ÷ (ncells ÷ 4)))
    set!(c, m) = (rho[c * Nmats + m + 1] = 1.0; t[c * Nmats + m + 1] = 1.0; p[c * Nmats + m + 1] = 1.0)
    for n in 0:(ncells - 1)
        i = n % sizex
        j = n ÷ sizex
        c = i + sizex * j
        r = crand_d(g)
        m = pick(n)
        m2 = m3 = 0  # unset in the original where not drawn
        set!(c, m)
        if r >= prob1
            m2 = pick(n)
            while m2 == m
                m2 = pick(n)
            end
            set!(c, m2)
        end
        if r >= 1.0 - prob4 - prob3
            m3 = pick(n)
            while m3 == m && m3 == m2
                m3 = pick(n)
            end
            set!(c, m3)
        end
        if r >= 1.0 - prob4
            m4 = pick(n)
            while m4 == m && m4 == m2 && m4 == m3
                m4 = pick(n)
            end
            set!(c, m4)
        end
    end
end

function initialise_field_file(rho, t, p, Vf, sizex, sizey, Nmats)
    fname = joinpath(@__DIR__, "..", "multimaterial-cuda", "volfrac.dat")
    if !isfile(fname)
        println(stderr, "unable to read volume fractions from file \"volfrac.dat\"")
        exit(-1)
    end
    buf = read(fname)
    pos = 1
    len = length(buf)
    readerr() = (@printf("error in read at line %d\n", @__LINE__); exit(1))
    function token()
        while pos <= len && buf[pos] in (0x20, 0x09, 0x0a, 0x0d, 0x0b, 0x0c)
            pos += 1
        end
        pos > len && readerr()
        s = pos
        while pos <= len && !(buf[pos] in (0x20, 0x09, 0x0a, 0x0d, 0x0b, 0x0c))
            pos += 1
        end
        return s, pos - 1
    end
    s, e = token()
    nmats = parse(Int, String(buf[s:e]))
    if nmats != Nmats
        @printf("Error, invalid Nmats: %d!=%d\n", nmats, Nmats)
        exit(1)
    end
    if sizex % 1000 != 0 || sizey % 1000 != 0
        @printf("size needs to be an integer multiple of 1000x1000: %dx%d\n", sizex, sizey)
        exit(1)
    end
    sx = sizex ÷ 1000
    sy = sizey ÷ 1000
    # The original's second fscanf("%d") fails on "mat0" and leaves nmats as is.
    fill!(Vf, 0.0)
    for m in 1:nmats
        token()  # material names, discarded
    end
    for j in 0:999, i in 0:999, m in 0:(nmats - 1)
        s, e = token()
        # only positive values are used; skip parsing the (many) zeros
        any(b -> 0x31 <= b <= 0x39, view(buf, s:e)) || continue
        volfrac = parse(Float64, String(buf[s:e]))
        if volfrac > 0.0
            for jj in 0:(sy - 1), ii in 0:(sx - 1)
                k = (i * sx + ii + sizex * (j * sy + jj)) * Nmats + m + 1
                Vf[k] = volfrac
                rho[k] = 1.0
                t[k] = 1.0
                p[k] = 1.0
            end
        end
    end
end

# CPU reference (full_matrix_cell_centric); the original's OMP pragmas are not
# enabled in the CUDA build, the threads here run independent rows.
function full_matrix_cell_centric(sizex, sizey, Nmats, Vf, V, rho, rho_ave, p, t, x, y, n, rho_mat_ave)
    Threads.@threads for j in 0:(sizey - 1)
        for i in 0:(sizex - 1)
            ave = 0.0
            for mat in 0:(Nmats - 1)
                k = (i + sizex * j) * Nmats + mat + 1
                if Vf[k] > 0.0
                    ave += rho[k] * Vf[k]
                end
            end
            rho_ave[i + sizex * j + 1] = ave / V[i + sizex * j + 1]
        end
    end
    Threads.@threads for j in 0:(sizey - 1)
        for i in 0:(sizex - 1), mat in 0:(Nmats - 1)
            k = (i + sizex * j) * Nmats + mat + 1
            if Vf[k] > 0.0
                nm = n[mat + 1]
                p[k] = (nm * rho[k] * t[k]) / Vf[k]
            else
                p[k] = 0.0
            end
        end
    end
    Threads.@threads for j in 1:(sizey - 2)
        dsqr = zeros(9)
        for i in 1:(sizex - 2)
            xo = x[i + sizex * j + 1]
            yo = y[i + sizex * j + 1]
            for nj in -1:1, ni in -1:1
                d = 0.0
                xi = x[(i + ni) + sizex * (j + nj) + 1]
                yi = y[(i + ni) + sizex * (j + nj) + 1]
                d += (xo - xi) * (xo - xi)
                d += (yo - yi) * (yo - yi)
                dsqr[(nj + 1) * 3 + (ni + 1) + 1] = d
            end
            for mat in 0:(Nmats - 1)
                if Vf[(i + sizex * j) * Nmats + mat + 1] > 0.0
                    rho_sum = 0.0
                    Nn = 0
                    for nj in -1:1
                        ((j + nj < 0) || (j + nj >= sizey)) && continue
                        for ni in -1:1
                            ((i + ni < 0) || (i + ni >= sizex)) && continue
                            k = ((i + ni) + sizex * (j + nj)) * Nmats + mat + 1
                            if Vf[k] > 0.0
                                rho_sum += rho[k] / dsqr[(nj + 1) * 3 + (ni + 1) + 1]
                                Nn += 1
                            end
                        end
                    end
                    rho_mat_ave[(i + sizex * j) * Nmats + mat + 1] = rho_sum / Nn
                else
                    rho_mat_ave[(i + sizex * j) * Nmats + mat + 1] = 0.0
                end
            end
        end
    end
end

# ---------------------------------------------------------------- device kernels
@inline function ccc_loop1(c, rho_compact, V, rho_ave_compact)
    # pure-cell average; mixed cells are overwritten by ccc_loop1_2
    @inbounds rho_ave_compact[c] = rho_compact[c] / V[c]
    return nothing
end

@inline function ccc_loop1_2(c, rho_compact_list, Vf_compact_list, V, rho_ave_compact,
                             mmc_index, mmc_i, mmc_j, sizex::Int32)
    ave = 0.0
    @inbounds for m in mmc_index[c]:(mmc_index[c + 1] - Int32(1))
        ave += rho_compact_list[m + 1] * Vf_compact_list[m + 1]
    end
    @inbounds k = mmc_i[c] + sizex * mmc_j[c] + Int32(1)
    @inbounds rho_ave_compact[k] = ave / V[k]
    return nothing
end

@inline function ccc_loop2(c, imaterial, rho_compact, t_compact, n, p_compact)
    @inbounds ix = imaterial[c]
    if ix > 0
        # pure cell: no division by Vf (1.0)
        @inbounds p_compact[c] = n[ix] * rho_compact[c] * t_compact[c]
    end
    return nothing
end

@inline function ccc_loop2_2(idx, matids, rho_compact_list, t_compact_list, Vf_compact_list, n, p_compact_list)
    @inbounds nm = n[matids[idx] + 1]
    @inbounds p_compact_list[idx] = (nm * rho_compact_list[idx] * t_compact_list[idx]) / Vf_compact_list[idx]
    return nothing
end

# rho_compact(_list) / dsqr of neighbour cell c if it holds material `mat`
@inline function neighbour(mat, c, d, imaterial, mmc_index, matids, rho_compact, rho_compact_list)
    @inbounds jx = imaterial[c + 1]
    if jx <= 0
        @inbounds for k in mmc_index[-jx + 1]:(mmc_index[-jx + 2] - Int32(1))
            if matids[k + 1] == mat
                return rho_compact_list[k + 1] / d, Int32(1)
            end
        end
        return 0.0, Int32(0)
    else
        return jx - Int32(1) == mat ? (@inbounds(rho_compact[c + 1]) / d, Int32(1)) : (0.0, Int32(0))
    end
end

@inline function ccc_loop3(c, imaterial, matids, rho_compact, rho_compact_list, rho_mat_ave_compact,
                           rho_mat_ave_compact_list, x, y, sizex::Int32, sizey::Int32, mmc_index)
    j, i = divrem((c - 1) % Int32, sizex)
    (i >= sizex - Int32(1) || j >= sizey - Int32(1) || i < Int32(1) || j < Int32(1)) && return nothing
    @inbounds xo = x[c]
    @inbounds yo = y[c]
    # the 9 squared distances (dsqr[9] in the original), in registers
    @nexprs 3 b -> @nexprs 3 a -> begin
        @inbounds xi = x[(i + (a - 2)) + sizex * (j + (b - 2)) + Int32(1)]
        @inbounds yi = y[(i + (a - 2)) + sizex * (j + (b - 2)) + Int32(1)]
        d_b_a = 0.0
        d_b_a += (xo - xi) * (xo - xi)
        d_b_a += (yo - yi) * (yo - yi)
    end
    @inbounds ix = imaterial[c]
    if ix <= 0
        @inbounds for lx in mmc_index[-ix + 1]:(mmc_index[-ix + 2] - Int32(1))
            mat = matids[lx + 1]
            rho_sum = 0.0
            Nn = Int32(0)
            @nexprs 3 b -> @nexprs 3 a -> begin
                v, k = neighbour(mat, (i + (a - 2)) + sizex * (j + (b - 2)), d_b_a,
                                 imaterial, mmc_index, matids, rho_compact, rho_compact_list)
                rho_sum += v
                Nn += k
            end
            rho_mat_ave_compact_list[lx + 1] = rho_sum / Nn
        end
    else
        mat = ix - Int32(1)
        rho_sum = 0.0
        Nn = Int32(0)
        # the original's bounds tests never fail for interior cells
        @nexprs 3 b -> @nexprs 3 a -> begin
            v, k = neighbour(mat, (i + (a - 2)) + sizex * (j + (b - 2)), d_b_a,
                             imaterial, mmc_index, matids, rho_compact, rho_compact_list)
            rho_sum += v
            Nn += k
        end
        @inbounds rho_mat_ave_compact[c] = rho_sum / Nn
    end
    return nothing
end

function compact_cell_centric(sizex, sizey, Nmats, mmc_cells, mm_len, imaterial, matids, mmc_index,
                              mmc_i, mmc_j, x, y, rho_compact, rho_compact_list, rho_mat_ave_compact,
                              rho_mat_ave_compact_list, p_compact, p_compact_list, t_compact,
                              t_compact_list, Vf_compact_list, V, n, rho_ave_compact)
    ncells = sizex * sizey
    d_imaterial = JACC.array(imaterial)
    d_matids = JACC.array(matids[1:mm_len])
    d_mmc_index = JACC.array(mmc_index[1:(mmc_cells + 1)])
    d_mmc_i = JACC.array(mmc_i[1:mmc_cells])
    d_mmc_j = JACC.array(mmc_j[1:mmc_cells])
    d_x = JACC.array(x)
    d_y = JACC.array(y)
    d_rho_compact = JACC.array(rho_compact)
    d_rho_compact_list = JACC.array(rho_compact_list[1:mm_len])
    d_rho_mat_ave_compact = JACC.array(rho_mat_ave_compact)
    d_rho_mat_ave_compact_list = JACC.array(rho_mat_ave_compact_list[1:mm_len])
    d_p_compact = JACC.array(p_compact)
    d_p_compact_list = JACC.array(p_compact_list[1:mm_len])
    d_t_compact = JACC.array(t_compact)
    d_t_compact_list = JACC.array(t_compact_list[1:mm_len])
    d_Vf_compact_list = JACC.array(Vf_compact_list[1:mm_len])
    d_V = JACC.array(V)
    d_n = JACC.array(n)
    d_rho_ave_compact = JACC.array(rho_ave_compact)
    sx, sy = Int32(sizex), Int32(sizey)

    loop1() = begin
        JACC.parallel_for(range = ncells, f = ccc_loop1, args = (d_rho_compact, d_V, d_rho_ave_compact),
                          sync = false, shmem_size = 0)
        mmc_cells > 0 && JACC.parallel_for(range = mmc_cells, f = ccc_loop1_2,
                          args = (d_rho_compact_list, d_Vf_compact_list, d_V, d_rho_ave_compact,
                                  d_mmc_index, d_mmc_i, d_mmc_j, sx),
                          sync = false, shmem_size = 0)
    end
    loop2() = begin
        JACC.parallel_for(range = ncells, f = ccc_loop2,
                          args = (d_imaterial, d_rho_compact, d_t_compact, d_n, d_p_compact),
                          sync = false, shmem_size = 0)
        mm_len > 0 && JACC.parallel_for(range = mm_len, f = ccc_loop2_2,
                          args = (d_matids, d_rho_compact_list, d_t_compact_list, d_Vf_compact_list,
                                  d_n, d_p_compact_list),
                          sync = false, shmem_size = 0)
    end
    loop3() = JACC.parallel_for(range = ncells, f = ccc_loop3,
                          args = (d_imaterial, d_matids, d_rho_compact, d_rho_compact_list,
                                  d_rho_mat_ave_compact, d_rho_mat_ave_compact_list, d_x, d_y, sx, sy,
                                  d_mmc_index),
                          sync = false, shmem_size = 0)

    # JIT warm-up (the kernels only write outputs, so repeating them is
    # harmless); the original's first timed region includes the cold launches.
    loop1(); loop2(); loop3()

    t1 = elapsed_ns(loop1)
    @printf("Compact matrix, cell centric, alg 1: %g msec\n", t1 * 1e-6)
    t2 = elapsed_ns(loop2)
    @printf("Compact matrix, cell centric, alg 2: %g msec\n", t2 * 1e-6)
    t3 = elapsed_ns(loop3)
    @printf("Compact matrix, cell centric, alg 3: %g msec\n", t3 * 1e-6)

    copyto!(rho_mat_ave_compact, d_rho_mat_ave_compact)
    copyto!(rho_mat_ave_compact_list, 1, d_rho_mat_ave_compact_list, 1, mm_len)
    copyto!(p_compact, d_p_compact)
    copyto!(p_compact_list, 1, d_p_compact_list, 1, mm_len)
    copyto!(rho_ave_compact, d_rho_ave_compact)
end

function compact_check_results(sizex, sizey, Nmats, rho_ave, p, rho_mat_ave, rho_ave_compact, imaterial,
                               mmc_index, matids, p_compact_list, rho_mat_ave_compact_list, p_compact,
                               rho_mat_ave_compact)
    print("Checking results of compact representation... ")
    for j in 0:(sizey - 1), i in 0:(sizex - 1)
        c = i + sizex * j
        if abs(rho_ave[c + 1] - rho_ave_compact[c + 1]) > 0.0001
            @printf("1. full matrix and compact cell-centric values are not equal! (%f, %f, %d, %d)\n",
                    rho_ave[c + 1], rho_ave_compact[c + 1], i, j)
            return false
        end
        ix = imaterial[c + 1]
        if ix <= 0
            for lx in mmc_index[-ix + 1]:(mmc_index[-ix + 2] - 1)
                mat = matids[lx + 1]
                if abs(p[c * Nmats + mat + 1] - p_compact_list[lx + 1]) > 0.0001
                    @printf("2. full matrix and compact cell-centric values are not equal! (%f, %f, %d, %d, %d)\n",
                            p[c * Nmats + mat + 1], p_compact_list[lx + 1], i, j, mat)
                    return false
                end
                if abs(rho_mat_ave[c * Nmats + mat + 1] - rho_mat_ave_compact_list[lx + 1]) > 0.0001
                    @printf("3. full matrix and compact cell-centric values are not equal! (%f, %f, %d, %d, %d)\n",
                            rho_mat_ave[c * Nmats + mat + 1], rho_mat_ave_compact_list[lx + 1], i, j, mat)
                    return false
                end
            end
        else
            mat = ix - 1
            if abs(p[c * Nmats + mat + 1] - p_compact[c + 1]) > 0.0001
                @printf("2. full matrix and compact cell-centric values are not equal! (%f, %f, %d, %d, %d)\n",
                        p[c * Nmats + mat + 1], p_compact[c + 1], i, j, mat)
                return false
            end
            if abs(rho_mat_ave[c * Nmats + mat + 1] - rho_mat_ave_compact[c + 1]) > 0.0001
                @printf("3. full matrix and compact cell-centric values are not equal! (%f, %f, %d, %d, %d)\n",
                        rho_mat_ave[c * Nmats + mat + 1], rho_mat_ave_compact[c + 1], i, j, mat)
                return false
            end
        end
    end
    print("All tests passed!\n")
    return true
end

function main(args)
    argc = length(args) + 1
    sizex = argc > 1 ? parse(Int, args[1]) : 1000
    sizey = argc > 2 ? parse(Int, args[2]) : 1000
    ncells = sizex * sizey
    Nmats = 50

    # Full-matrix cell-centric state. The original also fills a material-centric
    # copy (mc.*) that nothing reads afterwards (its use is commented out): not kept.
    rho = zeros(Float64, Nmats * ncells)
    rho_mat_ave = zeros(Float64, Nmats * ncells)
    p = zeros(Float64, Nmats * ncells)
    Vf = zeros(Float64, Nmats * ncells)
    t = zeros(Float64, Nmats * ncells)
    V = Vector{Float64}(undef, ncells)
    x = Vector{Float64}(undef, ncells)
    y = Vector{Float64}(undef, ncells)
    n = ones(Float64, Nmats)  # dummy value
    rho_ave = Vector{Float64}(undef, ncells)

    # cell-centric compact storage (zeros where the original leaves malloc'd
    # memory unset: rho/p/t_compact of mixed cells)
    rho_ave_compact = zeros(Float64, ncells)
    rho_compact = zeros(Float64, ncells)
    rho_mat_ave_compact = zeros(Float64, ncells)
    p_compact = zeros(Float64, ncells)
    t_compact = zeros(Float64, ncells)
    imaterial = Vector{Int32}(undef, ncells)

    mul = ceil(sizex / 1000.0) * ceil(sizey / 1000.0)
    list_size = unsafe_trunc(Int32, mul * 49000 * 2 + 600 * 3 + 400 * 4)
    if argc >= 6
        list_size = unsafe_trunc(Int32, (Float64(Int32(ncells)) * parse(Float64, args[3]) * 2 +
                                         Float64(Int32(ncells)) * parse(Float64, args[4]) * 3 +
                                         Float64(Int32(ncells)) * parse(Float64, args[5]) * 4) * 1.1)
    end
    matids = zeros(Int32, list_size)
    mmc_index = zeros(Int32, list_size)
    mmc_i = zeros(Int32, list_size)
    mmc_j = zeros(Int32, list_size)
    Vf_compact_list = zeros(Float64, list_size)
    rho_compact_list = zeros(Float64, list_size)
    rho_mat_ave_compact_list = zeros(Float64, list_size)
    t_compact_list = zeros(Float64, list_size)
    p_compact_list = zeros(Float64, list_size)

    dx = 1.0 / sizex
    dy = 1.0 / sizey
    for j in 0:(sizey - 1), i in 0:(sizex - 1)
        V[i + j * sizex + 1] = dx * dy
        x[i + j * sizex + 1] = dx * i
        y[i + j * sizex + 1] = dy * j
    end

    if argc >= 6
        initialise_field_rand(rho, t, p, sizex, sizey, Nmats,
                              parse(Float64, args[3]), parse(Float64, args[4]), parse(Float64, args[5]))
    else
        initialise_field_file(rho, t, p, Vf, sizex, sizey, Nmats)
    end

    # Compute fractions and count cells
    cell_counts_by_mat = zeros(Int, 4)
    for j in 0:(sizey - 1), i in 0:(sizex - 1)
        c = i + sizex * j
        count = 0
        for mat in 0:(Nmats - 1)
            count += rho[c * Nmats + mat + 1] != 0.0
        end
        if count == 0
            @printf("Error: no materials in cell %d %d\n", i, j)
            k = c * Nmats + 1 + 1
            rho[k] = 1.0; t[k] = 1.0; p[k] = 1.0; Vf[k] = 1.0
            count = 1
        end
        cell_counts_by_mat[count] += 1
        if argc >= 6  # only if rand - file read has Vf already
            for mat in 0:(Nmats - 1)
                rho[c * Nmats + mat + 1] != 0.0 && (Vf[c * Nmats + mat + 1] = 1.0 / count)
            end
        end
    end
    if cell_counts_by_mat[2] * 2 + cell_counts_by_mat[3] * 3 + cell_counts_by_mat[4] * 4 >= list_size
        print("ERROR: list_size too small\n")
        exit(-1)
    end

    # Copy data from cell-centric full matrix storage to cell-centric compact storage
    imaterial_multi_cell = 0
    mmc_cells = 0
    for j in 0:(sizey - 1), i in 0:(sizex - 1)
        c = i + sizex * j
        mat_indices = (-1, -1, -1, -1)
        mi = Int[]
        for mat in 0:(Nmats - 1)
            rho[c * Nmats + mat + 1] != 0.0 && push!(mi, mat)
        end
        count = length(mi)
        if count == 1
            mat = mi[1]
            rho_compact[c + 1] = rho[c * Nmats + mat + 1]
            p_compact[c + 1] = p[c * Nmats + mat + 1]
            t_compact[c + 1] = t[c * Nmats + mat + 1]
            # NOTE: HACK: we index materials from zero, but zero can be a list index
            imaterial[c + 1] = mat + 1
        else
            imaterial[c + 1] = -mmc_cells
            mmc_index[mmc_cells + 1] = imaterial_multi_cell
            mmc_i[mmc_cells + 1] = i
            mmc_j[mmc_cells + 1] = j
            mmc_cells += 1
            for list_idx in imaterial_multi_cell:(imaterial_multi_cell + count - 1)
                mat = mi[list_idx - imaterial_multi_cell + 1]
                matids[list_idx + 1] = mat
                Vf_compact_list[list_idx + 1] = Vf[c * Nmats + mat + 1]
                rho_compact_list[list_idx + 1] = rho[c * Nmats + mat + 1]
                p_compact_list[list_idx + 1] = p[c * Nmats + mat + 1]
                t_compact_list[list_idx + 1] = t[c * Nmats + mat + 1]
            end
            imaterial_multi_cell += count
        end
    end
    mmc_index[mmc_cells + 1] = imaterial_multi_cell
    mm_len = imaterial_multi_cell

    full_matrix_cell_centric(sizex, sizey, Nmats, Vf, V, rho, rho_ave, p, t, x, y, n, rho_mat_ave)

    compact_cell_centric(sizex, sizey, Nmats, mmc_cells, mm_len, imaterial, matids, mmc_index,
                         mmc_i, mmc_j, x, y, rho_compact, rho_compact_list, rho_mat_ave_compact,
                         rho_mat_ave_compact_list, p_compact, p_compact_list, t_compact,
                         t_compact_list, Vf_compact_list, V, n, rho_ave_compact)

    compact_check_results(sizex, sizey, Nmats, rho_ave, p, rho_mat_ave, rho_ave_compact, imaterial,
                          mmc_index, matids, p_compact_list, rho_mat_ave_compact_list, p_compact,
                          rho_mat_ave_compact)
end

main(ARGS)
