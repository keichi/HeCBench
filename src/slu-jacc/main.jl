# slu: sparse LU factorization (GLU-style, level-scheduled columns) on the GPU.
# Ported from slu-cuda (-omp has the same kernels). Usage: julia --project=../jacc-common main.jl -i <matrix> [-p]
# The NICSLU preprocessing (MC64 + AMD ordering) and the final permutations stay in
# the C library the original links: main.jl builds it once as a shared library from
# slu-cuda/src/nicslu.tar.bz2, slu-cuda/src/preprocess.cpp and nicslu_fields.c.
import JACC
JACC.@init_backend
using Printf
using Libdl
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const TMPMEMNUM = 10353
const Nstreams = 16
const REAL = Float32

# ---------------------------------------------------------------- NICSLU (C library)

function nicslu_lib()
    dir = normpath(joinpath(@__DIR__, "..", "..", "build", "data", "slu"))
    lib = joinpath(dir, "libnicslu.so")
    isfile(lib) && return lib
    mkpath(dir)
    cuda = normpath(joinpath(@__DIR__, "..", "slu-cuda", "src"))
    run(`tar xjf $(joinpath(cuda, "nicslu.tar.bz2")) -C $dir`)
    nic = joinpath(dir, "nicslu")
    srcs = filter(f -> endswith(f, ".c"), readdir(joinpath(nic, "source"); join = true))
    tmp = lib * ".tmp$(getpid())"
    # the CMake build's flags (-O3 -DNDEBUG); preprocess.cpp is C code
    run(`cc -w -O3 -DNDEBUG -fPIC -shared -o $tmp -I$(joinpath(nic, "include")) -I$(joinpath(nic, "util"))
         -I$(joinpath(nic, "source")) $srcs $(joinpath(nic, "util", "nicslu_readfile.c"))
         $(joinpath(@__DIR__, "nicslu_fields.c")) -x c $(joinpath(cuda, "preprocess.cpp")) -lpthread -lm`)
    mv(tmp, lib; force = true)
    return lib
end

const LIB = Ref{Ptr{Cvoid}}(C_NULL)
sym(name) = Libdl.dlsym(LIB[], name)

# ---------------------------------------------------------------- symbolic (host)

mutable struct SymbolicMatrix
    n::Int
    nnz::Int
    num_lev::Int
    sym_c_ptr::Vector{UInt32}
    sym_r_idx::Vector{UInt32}
    csr_r_ptr::Vector{UInt32}
    csr_c_idx::Vector{UInt32}
    csr_diag_ptr::Vector{UInt32}
    val::Vector{REAL}
    l_col_ptr::Vector{UInt32}
    level_idx::Vector{Int32}
    level_ptr::Vector{Int32}
    CCA::Vector{REAL}
end
SymbolicMatrix(n) = SymbolicMatrix(n, 0, 0, UInt32[], UInt32[], UInt32[], UInt32[], UInt32[], REAL[],
                                   UInt32[], Int32[], Int32[], REAL[])

# std::set_union of sorted a[ah+1:ae] and b into out
function set_union!(out, a, ah, ae, b)
    resize!(out, (ae - ah) + length(b))
    i = ah + 1; j = 1; k = 0
    @inbounds while i <= ae && j <= length(b)
        k += 1
        if a[i] < b[j]
            out[k] = a[i]; i += 1
        elseif b[j] < a[i]
            out[k] = b[j]; j += 1
        else
            out[k] = a[i]; i += 1; j += 1
        end
    end
    @inbounds while i <= ae; k += 1; out[k] = a[i]; i += 1; end
    @inbounds while j <= length(b); k += 1; out[k] = b[j]; j += 1; end
    resize!(out, k)
end

function fill_in!(A, ai, ap)
    push!(A.sym_c_ptr, 0)
    tmp1 = UInt32[]; tmp2 = UInt32[]
    for i in 0:A.n-1
        resize!(tmp2, ap[i+2] - ap[i+1])
        copyto!(tmp2, 1, ai, ap[i+1] + 1, ap[i+2] - ap[i+1])
        sort!(tmp2)
        j = 0
        while j < length(tmp2)
            nz_idx = tmp2[j+1]
            nz_idx < i || break
            set_union!(tmp1, A.sym_r_idx, Int(A.l_col_ptr[nz_idx+1]), Int(A.sym_c_ptr[nz_idx+2]), tmp2)
            tmp1, tmp2 = tmp2, tmp1
            j += 1
        end
        for k in 0:length(tmp2)-1
            tmp2[k+1] == i && push!(A.l_col_ptr, k + A.sym_c_ptr[end])
        end
        push!(A.sym_c_ptr, length(tmp2) + A.sym_c_ptr[end])
        append!(A.sym_r_idx, tmp2)
    end
    A.nnz = A.sym_c_ptr[end]
    println("Symbolic nonzero: ", A.nnz)
end

function csr!(A)
    n = A.n
    cnt = zeros(Int, n)
    for j in 1:A.nnz
        cnt[A.sym_r_idx[j]+1] += 1
    end
    A.csr_r_ptr = zeros(UInt32, n + 1)
    for i in 1:n
        A.csr_r_ptr[i+1] = A.csr_r_ptr[i] + cnt[i]
    end
    A.csr_c_idx = Vector{UInt32}(undef, A.nnz)
    A.csr_diag_ptr = Vector{UInt32}(undef, n)
    pos = Int.(A.csr_r_ptr[1:n])
    for i in 0:n-1  # columns in ascending order, as the per-row buffers fill
        for j in A.sym_c_ptr[i+1]+1:A.sym_c_ptr[i+2]
            r = A.sym_r_idx[j]
            pos[r+1] += 1
            A.csr_c_idx[pos[r+1]] = i
            r == i && (A.csr_diag_ptr[r+1] = pos[r+1] - 1)
        end
    end
end

function predictLU!(A, ai, ap, ax)
    A.val = Vector{REAL}(undef, A.nnz)
    for i in 0:A.n-1
        s = ap[i+1] + 1; e = ap[i+2]
        for j in A.sym_c_ptr[i+1]+1:A.sym_c_ptr[i+2]
            r = A.sym_r_idx[j]
            v = REAL(0)
            for k in s:e
                if ai[k] == r
                    v = REAL(ax[k]); break
                end
            end
            A.val[j] = v
        end
    end
end

function leveling!(A)
    n = A.n
    inlevel = Int32[]
    level_size = zeros(Int32, n)
    for i in 0:n-1
        max_lv = Int32(-1)
        for j in A.sym_c_ptr[i+1]:A.l_col_ptr[i+1]-1
            nz_idx = A.sym_r_idx[j+1]
            if A.l_col_ptr[nz_idx+1] + 1 != A.sym_c_ptr[nz_idx+2]
                lv = inlevel[nz_idx+1]
                lv > max_lv && (max_lv = lv)
            end
        end
        for j in A.csr_r_ptr[i+1]:A.csr_diag_ptr[i+1]-1
            lv = inlevel[A.csr_c_idx[j+1]+1]
            lv > max_lv && (max_lv = lv)
        end
        lv = max_lv + Int32(1)
        push!(inlevel, lv)
        level_size[lv+1] += 1
        lv > A.num_lev && (A.num_lev = lv)
    end
    A.num_lev += 1
    A.level_ptr = Int32[0]
    for i in 1:A.num_lev
        push!(A.level_ptr, A.level_ptr[i] + level_size[i])
    end
    A.level_idx = Vector{Int32}(undef, n)
    tlen = copy(A.level_ptr)
    for i in 0:n-1
        A.level_idx[tlen[inlevel[i+1]+1]+1] = i
        tlen[inlevel[i+1]+1] += 1
    end
    println("Number of levels: ", A.num_lev)
end

function ABFTCalculateCCA!(A)
    A.CCA = zeros(REAL, A.n)
    for i in 1:A.n, j in A.sym_c_ptr[i]+1:A.sym_c_ptr[i+1]
        A.CCA[i] += A.val[j]
    end
end

fmt(x) = @sprintf("%g", x)

function ABFTCheckResult(A)
    n = A.n
    CCL = ones(REAL, n)
    for i in 1:n, j in A.l_col_ptr[i]+2:A.sym_c_ptr[i+1]
        CCL[i] += A.val[j]
    end
    CCA_ABFT = zeros(REAL, n)
    for i in 1:n
        CCA_ABFT[i] = 0
        for j in A.sym_c_ptr[i]+1:A.l_col_ptr[i]+1
            CCA_ABFT[i] += CCL[A.sym_r_idx[j]+1] * A.val[j]
        end
    end
    for i in 1:n
        if abs(Float64(CCA_ABFT[i] - A.CCA[i])) > 1e-3
            println(stderr, "Column ", i - 1, ": CCA = ", fmt(A.CCA[i]), ", CCA_ABFT[i] = ", fmt(CCA_ABFT[i]))
            println(stderr, "More to come...")
            return
        end
    end
    println("Results passed ABFT check.")
end

function solve(A, nicslu, rhs)
    n = A.n
    b = Vector{REAL}(undef, n)
    x = Vector{REAL}(undef, n)
    mc64_scale = ccall(sym(:slu_cfgi), Cuint, (Ptr{Cvoid}, Cint), nicslu, 1)
    rp = unsafe_wrap(Array, Ptr{UInt32}(ccall(sym(:slu_ptr), Ptr{Cvoid}, (Ptr{Cvoid}, Cint), nicslu, 0)), n)
    cp = unsafe_wrap(Array, Ptr{UInt32}(ccall(sym(:slu_ptr), Ptr{Cvoid}, (Ptr{Cvoid}, Cint), nicslu, 1)), n)
    piv = unsafe_wrap(Array, Ptr{Int32}(ccall(sym(:slu_ptr), Ptr{Cvoid}, (Ptr{Cvoid}, Cint), nicslu, 2)), n)
    rows = unsafe_wrap(Array, Ptr{Float64}(ccall(sym(:slu_ptr), Ptr{Cvoid}, (Ptr{Cvoid}, Cint), nicslu, 3)), n)
    cols = unsafe_wrap(Array, Ptr{Float64}(ccall(sym(:slu_ptr), Ptr{Cvoid}, (Ptr{Cvoid}, Cint), nicslu, 4)), n)
    for j in 1:n
        p = piv[j]
        b[j] = mc64_scale != 0 ? REAL(Float64(rhs[rp[p+1]+1]) * rows[p+1]) : rhs[rp[p+1]+1]
    end
    for j in 0:n-1, p in A.l_col_ptr[j+1]+2:A.sym_c_ptr[j+2]
        b[A.sym_r_idx[p]+1] -= A.val[p] * b[j+1]
    end
    for jj in n-1:-1:0
        b[jj+1] /= A.val[A.l_col_ptr[jj+1]+1]
        for p in A.sym_c_ptr[jj+1]+1:A.l_col_ptr[jj+1]
            b[A.sym_r_idx[p]+1] -= A.val[p] * b[jj+1]
        end
    end
    for j in 1:n
        x[j] = mc64_scale != 0 ? REAL(Float64(b[cp[j]+1]) * cols[j]) : b[cp[j]+1]
    end
    return x
end

# ---------------------------------------------------------------- numeric (device)

# Column `col`'s entry in row `row` (present: (row, col) is in row's CSR part).
# CUDA broadcasts it through shared memory from the lane that holds it, relying on
# warp lockstep (RL) or a __syncthreads inside a branch (RL_onecol_updateSubmat);
# each lane looks it up instead. No other column of the level updates it.
Base.@propagate_inbounds function find_row(sym_r_idx, lo::UInt32, hi::UInt32, row::UInt32)
    while lo < hi
        mid = lo + (hi - lo) >> 1
        if sym_r_idx[mid+1] < row
            lo = mid + UInt32(1)
        else
            hi = mid
        end
    end
    return lo
end

# update current col: L part divided by the pivot, scattered into tmpMem row `slot`
@inline function factorize_col(tid::Int32, bdim::Int32, currentCol::UInt32, slot::UInt32, sym_c_ptr,
                               sym_r_idx, val, l_col_ptr, tmpMem, n::UInt32, perturb::Bool, pert::Float32)
    @inbounds begin
        diag = l_col_ptr[currentCol+1]
        currentLColSize = sym_c_ptr[currentCol+2] - diag - UInt32(1)
        currentLPos = diag + tid % UInt32 + UInt32(1)
        offset = UInt32(0)
        while currentLColSize > offset
            if tid % UInt32 + offset < currentLColSize
                ridx = sym_r_idx[currentLPos+offset+1]
                if perturb && abs(val[diag+1]) < pert
                    val[diag+1] = pert
                end
                val[currentLPos+offset+1] /= val[diag+1]
                tmpMem[Int(slot * n + ridx)+1] = val[currentLPos+offset+1]
            end
            offset += bdim % UInt32
        end
    end
end

@inline function clear_col(tid::Int32, bdim::Int32, currentCol::UInt32, slot::UInt32, sym_c_ptr,
                           sym_r_idx, l_col_ptr, tmpMem, n::UInt32)
    @inbounds begin
        currentLColSize = sym_c_ptr[currentCol+2] - l_col_ptr[currentCol+1] - UInt32(1)
        currentLPos = l_col_ptr[currentCol+1] + tid % UInt32 + UInt32(1)
        offset = UInt32(0)
        while currentLColSize > offset
            if tid % UInt32 + offset < currentLColSize
                ridx = sym_r_idx[currentLPos+offset+1]
                tmpMem[Int(slot * n + ridx)+1] = 0.0f0
            end
            offset += bdim % UInt32
        end
    end
end

# subtract column currentCol's multipliers times U(currentCol, subCol) from subCol,
# `step` lanes striding over subCol's entries
@inline function update_subcol(lane::UInt32, step::UInt32, subCol::UInt32, currentCol::UInt32,
                               slot::UInt32, sym_c_ptr, sym_r_idx, val, tmpMem, n::UInt32)
    @inbounds begin
        cs = sym_c_ptr[subCol+1]
        len = sym_c_ptr[subCol+2] - cs
        s = 0.0f0
        have = false
        offset = UInt32(0)
        while offset < len
            if lane + offset < len
                e = cs + lane + offset
                ridx = sym_r_idx[e+1]
                if ridx > currentCol
                    if !have
                        s = val[find_row(sym_r_idx, cs, cs + len, currentCol)+1]
                        have = true
                    end
                    JACC.@atomic :monotonic val[e+1] += -(tmpMem[Int(ridx + n * slot)+1] * s)
                end
            end
            offset += step
        end
    end
end

@inline function RL(gi, sym_c_ptr, sym_r_idx, val, l_col_ptr, csr_r_ptr, csr_c_idx, csr_diag_ptr,
                    level_idx, tmpMem, n::UInt32, levelHead::Int32, inLevPos::Int32, bdim::Int32,
                    perturb::Bool, pert::Float32)
    g = (gi - 1) % Int32
    tid = g % bdim
    bid = g ÷ bdim
    wid = tid ÷ Int32(32)
    @inbounds currentCol = level_idx[levelHead+inLevPos+bid+1] % UInt32
    factorize_col(tid, bdim, currentCol, bid % UInt32, sym_c_ptr, sym_r_idx, val, l_col_ptr, tmpMem,
                  n, perturb, pert)
    JACC.sync_workgroup()
    @inbounds begin
        subColPos = csr_diag_ptr[currentCol+1] + wid % UInt32 + UInt32(1)
        subMatSize = csr_r_ptr[currentCol+2] - csr_diag_ptr[currentCol+1] - UInt32(1)
        woffset = UInt32(0)
        while subMatSize > woffset
            if wid % UInt32 + woffset < subMatSize
                subCol = csr_c_idx[subColPos+woffset+1]
                update_subcol((tid % Int32(32)) % UInt32, UInt32(32), subCol, currentCol, bid % UInt32,
                              sym_c_ptr, sym_r_idx, val, tmpMem, n)
            end
            woffset += (bdim ÷ Int32(32)) % UInt32
        end
    end
    JACC.sync_workgroup()
    clear_col(tid, bdim, currentCol, bid % UInt32, sym_c_ptr, sym_r_idx, l_col_ptr, tmpMem, n)
    return nothing
end

@inline RL_onecol_factorizeCurrentCol(gi, sym_c_ptr, sym_r_idx, val, l_col_ptr, currentCol::UInt32,
                                      tmpMem, stream::UInt32, n::UInt32, perturb::Bool, pert::Float32) =
    factorize_col((gi - 1) % Int32, Int32(256), currentCol, stream, sym_c_ptr, sym_r_idx, val, l_col_ptr,
                  tmpMem, n, perturb, pert)

@inline function RL_onecol_updateSubmat(gi, sym_c_ptr, sym_r_idx, val, csr_c_idx, csr_diag_ptr,
                                        currentCol::UInt32, tmpMem, stream::UInt32, n::UInt32)
    g = (gi - 1) % Int32
    bid = g ÷ Int32(256)
    tid = g % Int32(256)
    @inbounds subCol = csr_c_idx[csr_diag_ptr[currentCol+1]+bid%UInt32+UInt32(1)+1]
    update_subcol(tid % UInt32, UInt32(256), subCol, currentCol, stream, sym_c_ptr, sym_r_idx, val, tmpMem, n)
    return nothing
end

@inline RL_onecol_cleartmpMem(gi, sym_c_ptr, sym_r_idx, l_col_ptr, currentCol::UInt32, tmpMem,
                              stream::UInt32, n::UInt32) =
    clear_col((gi - 1) % Int32, Int32(256), currentCol, stream, sym_c_ptr, sym_r_idx, l_col_ptr, tmpMem, n)

struct Dev{U,F,I}
    sym_c_ptr::U; sym_r_idx::U; val::F; l_col_ptr::U; csr_r_ptr::U; csr_c_idx::U; csr_diag_ptr::U
    level_idx::I; tmpMem::F
end

function launch_RL(d::Dev, val, n, restCol, bdim, levelHead, inLevPos, perturb, pert)
    JACC.parallel_for(range = restCol * bdim, f = RL, threads = bdim,
                      args = (d.sym_c_ptr, d.sym_r_idx, val, d.l_col_ptr, d.csr_r_ptr, d.csr_c_idx,
                              d.csr_diag_ptr, d.level_idx, d.tmpMem, UInt32(n), Int32(levelHead),
                              Int32(inLevPos), Int32(bdim), perturb, pert),
                      sync = false, shmem_size = 0)
end

function launch_onecol(d::Dev, val, n, currentCol, subMatSize, j, perturb, pert)
    JACC.parallel_for(range = 256, f = RL_onecol_factorizeCurrentCol, threads = 256,
                      args = (d.sym_c_ptr, d.sym_r_idx, val, d.l_col_ptr, UInt32(currentCol), d.tmpMem,
                              UInt32(j), UInt32(n), perturb, pert),
                      sync = false, shmem_size = 0)
    if subMatSize > 0
        JACC.parallel_for(range = Int(subMatSize) * 256, f = RL_onecol_updateSubmat, threads = 256,
                          args = (d.sym_c_ptr, d.sym_r_idx, val, d.csr_c_idx, d.csr_diag_ptr,
                                  UInt32(currentCol), d.tmpMem, UInt32(j), UInt32(n)),
                          sync = false, shmem_size = 0)
    end
    JACC.parallel_for(range = 256, f = RL_onecol_cleartmpMem, threads = 256,
                      args = (d.sym_c_ptr, d.sym_r_idx, d.l_col_ptr, UInt32(currentCol), d.tmpMem,
                              UInt32(j), UInt32(n)),
                      sync = false, shmem_size = 0)
end

function run_levels(A, d::Dev, val, perturb, pert)
    n = A.n
    for i in 0:A.num_lev-1
        lev_size = Int(A.level_ptr[i+2] - A.level_ptr[i+1])
        if lev_size > Nstreams
            bdim = lev_size > 896 ? 2 * 32 : lev_size > 448 ? 4 * 32 : 256
            j = 0
            while lev_size > 0
                restCol = min(lev_size, TMPMEMNUM)
                launch_RL(d, val, n, restCol, bdim, A.level_ptr[i+1], j * TMPMEMNUM, perturb, pert)
                j += 1
                lev_size -= TMPMEMNUM
            end
        else
            for offset in 0:Nstreams:lev_size-1, j in 0:Nstreams-1
                if j + offset < lev_size
                    currentCol = A.level_idx[A.level_ptr[i+1]+j+offset+1]
                    subMatSize = A.csr_r_ptr[currentCol+2] - A.csr_diag_ptr[currentCol+1] - 1
                    launch_onecol(d, val, n, currentCol, subMatSize, j, perturb, pert)
                end
            end
        end
    end
end

function LUonDevice(A, perturb)
    n = A.n; nnz = A.nnz
    d = Dev(JACC.array(A.sym_c_ptr), JACC.array(A.sym_r_idx), JACC.array(A.val), JACC.array(A.l_col_ptr),
            JACC.array(A.csr_r_ptr), JACC.array(A.csr_c_idx), JACC.array(A.csr_diag_ptr),
            JACC.array(A.level_idx), JACC.zeros(REAL, TMPMEMNUM * n))
    pert = 0.0f0
    if perturb
        norm_A = 0.0f0
        for i in 1:n
            tmp = 0.0f0
            for j in A.sym_c_ptr[i]+1:A.sym_c_ptr[i+1]
                tmp += abs(A.val[j])
            end
            norm_A < tmp && (norm_A = tmp)
        end
        pert = Float32(3.45e-4 * norm_A)
        println("Gaussian elimination with static pivoting (GESP)...")
        println("1-Norm of A matrix is ", fmt(norm_A), ", Perturbation value is ", fmt(pert))
    end

    t = elapsed_ns(() -> run_levels(A, d, d.val, perturb, pert))
    println("Total LU kernel execution time: ", fmt(t * 1e-6), " ms")
    copyto!(A.val, d.val)
    err_find = count(v -> isnan(v) || isinf(v), A.val)
    err_find != 0 && println(stderr, "LU data check: NaN found!!")
    foreach(finalize, (d.sym_c_ptr, d.sym_r_idx, d.val, d.l_col_ptr, d.csr_r_ptr, d.csr_c_idx,
                       d.csr_diag_ptr, d.level_idx, d.tmpMem))
end

# JIT warm-up of every kernel on a dense 2x2 matrix, before any clock starts
function warmup()
    d = Dev(JACC.array(UInt32[0, 2, 4]), JACC.array(UInt32[0, 1, 0, 1]), JACC.array(REAL[4, 1, 1, 4]),
            JACC.array(UInt32[0, 3]), JACC.array(UInt32[0, 2, 4]), JACC.array(UInt32[0, 1, 0, 1]),
            JACC.array(UInt32[0, 3]), JACC.array(Int32[0, 1]), JACC.zeros(REAL, 2))
    launch_onecol(d, d.val, 2, 0, 1, 0, false, 0.0f0)
    launch_RL(d, d.val, 2, 1, 64, 0, 0, false, 0.0f0)
    JACC.synchronize()
end

# ---------------------------------------------------------------- main

function help_message()
    println()
    println("Sparse LU program V3.0")
    println("Usage: ./main -i inputfile")
    println("Additional usage: ./main -i inputfile -p")
    println("-p to enable perturbation")
end

function main(args)
    if length(args) < 2
        help_message(); exit(255)
    end
    matrixName = ""
    PERTURB = false
    i = 1
    while i <= length(args)
        if args[i] == "-i"
            matrixName = args[i+1]; i += 2
        elseif args[i] == "-p"
            PERTURB = true; i += 1
        else
            help_message(); exit(255)
        end
    end
    LIB[] = Libdl.dlopen(nicslu_lib())
    nicslu = Libc.malloc(ccall(sym(:slu_sizeof), Csize_t, ()))
    ax = Ref{Ptr{Float64}}(C_NULL); ai = Ref{Ptr{UInt32}}(C_NULL); ap = Ref{Ptr{UInt32}}(C_NULL)
    err = ccall(sym(:preprocess), Cint, (Cstring, Ptr{Cvoid}, Ref{Ptr{Float64}}, Ref{Ptr{UInt32}},
                                         Ref{Ptr{UInt32}}), matrixName, nicslu, ax, ai, ap)
    Libc.flush_cstdio()
    err != 0 && exit(1)
    n = Int(ccall(sym(:slu_n), Cuint, (Ptr{Cvoid},), nicslu))
    println("Matrix Row: ", n)
    println("Original nonzero: ", ccall(sym(:slu_nnz), Cuint, (Ptr{Cvoid},), nicslu))
    apv = unsafe_wrap(Array, ap[], n + 1)
    nnz0 = Int(apv[n+1])
    aiv = unsafe_wrap(Array, ai[], nnz0)
    axv = unsafe_wrap(Array, ax[], nnz0)

    A = SymbolicMatrix(n)
    t = time_ns(); fill_in!(A, aiv, apv)
    println("Symbolic time: ", fmt((time_ns() - t) * 1e-6), " ms")
    t = time_ns(); csr!(A)
    println("CSR time: ", fmt((time_ns() - t) * 1e-6), " ms")
    t = time_ns(); predictLU!(A, aiv, apv, axv)
    println("PredictLU time: ", fmt((time_ns() - t) * 1e-6), " ms")
    t = time_ns(); leveling!(A)
    println("Leveling time: ", fmt((time_ns() - t) * 1e-6), " ms")
    ABFTCalculateCCA!(A)
    warmup()
    t = time_ns(); LUonDevice(A, PERTURB)
    println("LU device offload time: ", fmt((time_ns() - t) * 1e-6), " ms")
    ABFTCheckResult(A)

    x = solve(A, nicslu, ones(REAL, n))
    open("x.dat", "w") do io
        for xx in x
            @printf(io, "%g\n", Float64(xx))
        end
    end
    return 0
end

main(ARGS)
