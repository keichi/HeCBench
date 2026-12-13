# Port of HeCBench seam-carving (src/seam-carving-cuda) to Julia + JACC.jl.
# Image I/O uses the original's stb_image/stb_image_write (shipped in
# seam-carving-cuda's image tarball), built into build/data/seam-carving/libstbi.so
# on first run. compute_M (trapezoid tiles) and min_reduce keep CUDA's block
# structure with JACC.shared; the cost/setup kernels read global memory directly.
import JACC
JACC.@init_backend
using Printf
using Libdl
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const COMPUTE_M_BLOCKSIZE_X = Int32(128)
const REDUCE_BLOCKSIZE_X = Int32(128)
const REDUCE_ELEMENTS_PER_THREAD = Int32(8)
const APPROX_M_BLOCKSIZE_X = Int32(128)
const INT_MAX = typemax(Int32)

const STANDARD, UPDATE, APPROX = 0, 1, 2

# ---------------------------------------------------------------- stb_image
function stbi_lib()
    dir = normpath(joinpath(@__DIR__, "..", "..", "build", "data", "seam-carving"))
    lib = joinpath(dir, "libstbi.so")
    isfile(lib) && return lib
    mkpath(dir)
    inc = normpath(joinpath(@__DIR__, "..", "seam-carving-cuda"))
    src = "#define STB_IMAGE_IMPLEMENTATION\n#include \"stb_image.h\"\n" *
          "#define STB_IMAGE_WRITE_IMPLEMENTATION\n#include \"stb_image_write.h\"\n"
    tmp = lib * ".tmp$(getpid())"
    run(pipeline(IOBuffer(src), `cc -w -O2 -fPIC -shared -x c -I$inc -o $tmp - -lm`))
    mv(tmp, lib; force = true)
    return lib
end
const LIB = Ref{Ptr{Cvoid}}(C_NULL)
sym(name) = Libdl.dlsym(LIB[], name)

# ---------------------------------------------------------------- pixels
# uchar4 packed into a UInt32: x | y << 8 | z << 16
@inline px_r(p::UInt32) = Int32(p & 0xff)
@inline px_g(p::UInt32) = Int32((p >> 8) & 0xff)
@inline px_b(p::UInt32) = Int32((p >> 16) & 0xff)
const BORDER = UInt32(0)

# left, up, right costs of one pixel from its right (pix1), left (pix2) and upper (pix3) neighbours
@inline function costs(pix1::UInt32, pix2::UInt32, pix3::UInt32)
    p_r = abs(px_r(pix1) - px_r(pix2))
    p_g = abs(px_g(pix1) - px_g(pix2))
    p_b = abs(px_b(pix1) - px_b(pix2))
    left = (p_r + abs(px_r(pix3) - px_r(pix2))) + (p_g + abs(px_g(pix3) - px_g(pix2))) +
           (p_b + abs(px_b(pix3) - px_b(pix2)))
    up = p_r + p_g + p_b
    right = (p_r + abs(px_r(pix3) - px_r(pix1))) + (p_g + abs(px_g(pix3) - px_g(pix1))) +
            (p_b + abs(px_b(pix3) - px_b(pix1)))
    return left % Int16, up % Int16, right % Int16
end

# compute_costs_kernel: its shared tile is only a cache with a zero border
function k_costs(i, pixels, cl, cu, cr, w::Int32, h::Int32, cw::Int32)
    i0 = Int32(i) - Int32(1)
    row = i0 ÷ cw
    column = i0 % cw
    ix = row * w + column
    @inbounds begin
        pix1 = column + Int32(1) < cw ? pixels[ix+2] : BORDER
        pix2 = column > Int32(0) ? pixels[ix] : BORDER
        pix3 = row > Int32(0) ? pixels[ix-w+1] : BORDER
        l, u, r = costs(pix1, pix2, pix3)
        cl[ix+1] = l; cu[ix+1] = u; cr[ix+1] = r
    end
    return nothing
end
compute_costs!(cw, w, h, pixels, cl, cu, cr) = JACC.parallel_for(range = Int(cw) * Int(h), f = k_costs,
    args = (pixels, cl, cu, cr, Int32(w), Int32(h), Int32(cw)), sync = false, shmem_size = 0)

@inline smin(a, b) = a < b ? a : b

function k_M_step1(i, cl, cu, cr, M, w::Int32, h::Int32, cw::Int32, base_row::Int32, nblocks::Int32)
    i0 = Int32(i) - Int32(1)
    tid = i0 % COMPUTE_M_BLOCKSIZE_X
    bid = i0 ÷ COMPUTE_M_BLOCKSIZE_X
    cache = shared_inline(SharedZeros{Int32,256}())
    cur = Int32(0)                    # m_cache offset; the swap buffer is at the other half
    swp = COMPUTE_M_BLOCKSIZE_X
    column = bid * COMPUTE_M_BLOCKSIZE_X + tid
    ix = base_row * w + column
    is_first = bid == Int32(0)
    is_last = bid == nblocks - Int32(1)
    @inbounds begin
        if column < cw
            if base_row == Int32(0)
                left = smin(Int32(cl[ix+1]), smin(Int32(cu[ix+1]), Int32(cr[ix+1])))
                cache[cur+tid+1] = left
                M[ix+1] = left
            else
                cache[cur+tid+1] = M[ix+1]
            end
        end
        JACC.sync_workgroup()
        max_row = base_row + COMPUTE_M_BLOCKSIZE_X ÷ Int32(2)
        row = base_row + Int32(1)
        inc = Int32(1)
        while row < max_row && row < h
            ix = ix + w
            if column < cw && (is_first || inc <= tid) && (is_last || tid < COMPUTE_M_BLOCKSIZE_X - inc)
                left = column > Int32(0) ? cache[cur+tid] + Int32(cl[ix+1]) : INT_MAX
                up = cache[cur+tid+1] + Int32(cu[ix+1])
                right = column < cw - Int32(1) ? cache[cur+tid+2] + Int32(cr[ix+1]) : INT_MAX
                left = smin(left, smin(up, right))
                M[ix+1] = left
                cur, swp = swp, cur
                cache[cur+tid+1] = left
            end
            JACC.sync_workgroup()
            row += Int32(1)
            inc += Int32(1)
        end
    end
    return nothing
end

function k_M_step2(i, cl, cu, cr, M, w::Int32, h::Int32, cw::Int32, base_row::Int32)
    i0 = Int32(i) - Int32(1)
    tid = i0 % COMPUTE_M_BLOCKSIZE_X
    bid = i0 ÷ COMPUTE_M_BLOCKSIZE_X
    half = COMPUTE_M_BLOCKSIZE_X ÷ Int32(2)
    column = bid * COMPUTE_M_BLOCKSIZE_X + tid + half
    prev_ix = base_row * w + column
    max_row = base_row + half
    row = base_row + Int32(1)
    inc = Int32(1)
    @inbounds while row < max_row && row < h
        ix = prev_ix + w
        if column < cw && (half - inc <= tid) && (tid < half + inc)
            left = M[prev_ix] + Int32(cl[ix+1])
            up = M[prev_ix+1] + Int32(cu[ix+1])
            right = column < cw - Int32(1) ? M[prev_ix+2] + Int32(cr[ix+1]) : INT_MAX
            M[ix+1] = smin(left, smin(up, right))
        end
        prev_ix = ix
        JACC.sync_workgroup()
        row += Int32(1)
        inc += Int32(1)
    end
    return nothing
end

# compute_M_kernel_small: one block of current_w (<= 256) work items
function k_M_small(i, cl, cu, cr, M, w::Int32, h::Int32, cw::Int32)
    column = Int32(i) - Int32(1)
    cache = shared_inline(SharedZeros{Int32,512}())
    cur = Int32(0)
    swp = cw
    ix = column
    @inbounds begin
        left = smin(Int32(cl[ix+1]), smin(Int32(cu[ix+1]), Int32(cr[ix+1])))
        M[ix+1] = left
        cache[cur+ix+1] = left
        JACC.sync_workgroup()
        for row in Int32(1):h-Int32(1)
            if column < cw
                ix = ix + w
                left = column > Int32(0) ? cache[cur+column] + Int32(cl[ix+1]) : INT_MAX
                up = cache[cur+column+1] + Int32(cu[ix+1])
                right = column < cw - Int32(1) ? cache[cur+column+2] + Int32(cr[ix+1]) : INT_MAX
                left = smin(left, smin(up, right))
                M[ix+1] = left
                cur, swp = swp, cur
                cache[cur+column+1] = left
            end
            JACC.sync_workgroup()
        end
    end
    return nothing
end

function compute_M!(cw, w, h, M, cl, cu, cr)
    if cw <= 256
        JACC.parallel_for(range = cw, f = k_M_small, args = (cl, cu, cr, M, Int32(w), Int32(h), Int32(cw)),
            threads = cw, sync = false, shmem_size = 512 * 4)
    else
        B = Int(COMPUTE_M_BLOCKSIZE_X)
        nb = (cw - 1) ÷ B + 1
        nb2 = (cw - B - 1) ÷ B + 1
        num_iterations = (h - 1) ÷ (B ÷ 2 - 1) + 1
        base_row = 0
        for _ in 1:num_iterations
            JACC.parallel_for(range = nb * B, f = k_M_step1,
                args = (cl, cu, cr, M, Int32(w), Int32(h), Int32(cw), Int32(base_row), Int32(nb)),
                threads = B, sync = false, shmem_size = 2 * B * 4)
            JACC.parallel_for(range = nb2 * B, f = k_M_step2,
                args = (cl, cu, cr, M, Int32(w), Int32(h), Int32(cw), Int32(base_row)),
                threads = B, sync = false, shmem_size = 0)
            base_row = base_row + B ÷ 2 - 1
        end
    end
end

function k_min_reduce(i, values, idx_in, idx_out, size::Int32, nblocks::Int32)
    i0 = Int32(i) - Int32(1)
    tid = i0 % REDUCE_BLOCKSIZE_X
    bid = i0 ÷ REDUCE_BLOCKSIZE_X
    cache = shared_inline(SharedZeros{Int32,256}())   # values, then indices
    column = bid * REDUCE_BLOCKSIZE_X + tid
    grid_size = nblocks * REDUCE_BLOCKSIZE_X
    min_v = INT_MAX
    min_i = Int32(0)
    @inbounds begin
        for _ in Int32(1):REDUCE_ELEMENTS_PER_THREAD
            if column < size
                new_i = idx_in[column+1]
                new_v = values[new_i+1]
                if new_v < min_v
                    min_i = new_i
                    min_v = new_v
                end
            end
            column = column + grid_size
        end
        cache[tid+1] = min_v
        cache[REDUCE_BLOCKSIZE_X+tid+1] = min_i
        JACC.sync_workgroup()
        k = REDUCE_BLOCKSIZE_X ÷ Int32(2)
        while k > Int32(0)
            if tid < k
                v1 = cache[tid+k+1]; v0 = cache[tid+1]
                i1 = cache[REDUCE_BLOCKSIZE_X+tid+k+1]; i0_ = cache[REDUCE_BLOCKSIZE_X+tid+1]
                if v1 < v0 || (v1 == v0 && i1 < i0_)
                    cache[tid+1] = v1
                    cache[REDUCE_BLOCKSIZE_X+tid+1] = i1
                end
            end
            JACC.sync_workgroup()
            k = k ÷ Int32(2)
        end
        if tid == Int32(0)
            idx_out[bid+1] = cache[REDUCE_BLOCKSIZE_X+1]
        end
    end
    return nothing
end

# reduce_row is an offset into M. The original reduces in place in d_indices,
# where block b's write can race with block 0 reading element b: ping-pong instead.
function find_min_index!(cw, indices_ref, idx, idx2, M, reduce_off)
    copyto!(idx, 1, indices_ref, 1, cw)
    values = view(M, reduce_off+1:length(M))
    B = Int(REDUCE_BLOCKSIZE_X)
    n = cw
    src, dst = idx, idx2
    while true
        nb = (n - 1) ÷ (B * Int(REDUCE_ELEMENTS_PER_THREAD)) + 1
        JACC.parallel_for(range = nb * B, f = k_min_reduce, args = (values, src, dst, Int32(n), Int32(nb)),
            threads = B, sync = false, shmem_size = 2 * B * 4)
        n = nb
        src, dst = dst, src
        nb > 1 || break
    end
    return src  # holds the result at [1]
end

function k_find_seam(i, M, indices, seam, w::Int32, h::Int32, cw::Int32)
    @inbounds begin
        min_index = indices[1]
        seam[h] = min_index
        row = h - Int32(2)
        while row >= Int32(0)
            base_row = row * w
            mid = min_index
            if mid != Int32(0)
                if M[base_row+mid] < M[base_row+min_index+1]
                    min_index = mid - Int32(1)
                end
            end
            # (sic) current_w, not current_w - 1: reads a stale column, as in the original
            if mid != cw
                if M[base_row+mid+2] < M[base_row+min_index+1]
                    min_index = mid + Int32(1)
                end
            end
            seam[row+1] = min_index
            row -= Int32(1)
        end
    end
    return nothing
end
find_seam!(cw, w, h, M, indices, seam) = JACC.parallel_for(range = 1, f = k_find_seam,
    args = (M, indices, seam, Int32(w), Int32(h), Int32(cw)), threads = 1, sync = false, shmem_size = 0)

function k_remove(i, pixels, swap, seam, w::Int32, cw1::Int32)
    i0 = Int32(i) - Int32(1)
    row = i0 ÷ cw1
    column = i0 % cw1
    @inbounds begin
        ix = row * w + column
        swap[ix+1] = column >= seam[row+1] ? pixels[ix+2] : pixels[ix+1]
    end
    return nothing
end
remove_seam!(cw, w, h, pixels, swap, seam) = cw > 1 && JACC.parallel_for(range = (cw - 1) * h, f = k_remove,
    args = (pixels, swap, seam, Int32(w), Int32(cw - 1)), sync = false, shmem_size = 0)

function k_update(i, pixels, cl, cu, cr, sl, su, sr, seam, w::Int32, cw::Int32)
    i0 = Int32(i) - Int32(1)
    cw1 = cw - Int32(1)
    row = i0 ÷ cw1
    column = i0 % cw1
    @inbounds begin
        seam_c = seam[row+1]
        ix = row * w + column
        if column >= seam_c - Int32(2) && column <= seam_c + Int32(1)
            pix1 = column == cw - Int32(2) ? BORDER : pixels[ix+2]
            pix2 = column == Int32(0) ? BORDER : pixels[ix]
            pix3 = row == Int32(0) ? BORDER : pixels[ix-w+1]
            l, u, r = costs(pix1, pix2, pix3)
            sl[ix+1] = l; su[ix+1] = u; sr[ix+1] = r
        elseif column > seam_c + Int32(1)
            sl[ix+1] = cl[ix+2]; su[ix+1] = cu[ix+2]; sr[ix+1] = cr[ix+2]
        else
            sl[ix+1] = cl[ix+1]; su[ix+1] = cu[ix+1]; sr[ix+1] = cr[ix+1]
        end
    end
    return nothing
end
update_costs!(cw, w, h, pixels, c, s, seam) = cw > 1 && JACC.parallel_for(range = (cw - 1) * h, f = k_update,
    args = (pixels, c..., s..., seam, Int32(w), Int32(cw)), sync = false, shmem_size = 0)

# approx_setup_kernel: shared tiles only cache pixels and costs; recomputed from global memory
@inline function cost_at(pixels, w, cw, row, column)
    ix = row * w + column
    @inbounds begin
        pix1 = column + Int32(1) < cw ? pixels[ix+2] : BORDER
        pix2 = column > Int32(0) ? pixels[ix] : BORDER
        pix3 = row > Int32(0) ? pixels[ix-w+1] : BORDER
    end
    return costs(pix1, pix2, pix3)
end

function k_approx_setup(i, pixels, index_map, offset_map, M, w::Int32, cw::Int32)
    i0 = Int32(i) - Int32(1)
    row = i0 ÷ cw               # 0 .. h-2
    column = i0 % cw
    ix = row * w + column
    min_cost = INT_MAX
    map_ix = Int32(0)
    if column > Int32(0)
        min_cost = Int32(cost_at(pixels, w, cw, row + Int32(1), column - Int32(1))[3])
        map_ix = ix + w - Int32(1)
    end
    c = Int32(cost_at(pixels, w, cw, row + Int32(1), column)[2])
    if c < min_cost
        min_cost = c
        map_ix = ix + w
    end
    if column < cw - Int32(1)
        c = Int32(cost_at(pixels, w, cw, row + Int32(1), column + Int32(1))[1])
        if c < min_cost
            min_cost = c
            map_ix = ix + w + Int32(1)
        end
    end
    @inbounds index_map[ix+1] = map_ix
    @inbounds offset_map[ix+1] = map_ix
    @inbounds M[ix+1] = min_cost
    return nothing
end
approx_setup!(cw, w, h, pixels, index_map, offset_map, M) = h > 1 && JACC.parallel_for(range = cw * (h - 1),
    f = k_approx_setup, args = (pixels, index_map, offset_map, M, Int32(w), Int32(cw)), sync = false, shmem_size = 0)

function k_approx_M(i, offset_map, M, w::Int32, h::Int32, cw::Int32, step::Int32, nbx::Int32)
    i0 = Int32(i) - Int32(1)
    by = i0 ÷ (nbx * APPROX_M_BLOCKSIZE_X)
    column = i0 % (nbx * APPROX_M_BLOCKSIZE_X)
    row = by * Int32(2) * step
    next_row = row + step
    ix = row * w + column
    @inbounds if next_row < h - Int32(1) && column < cw
        offset = offset_map[ix+1]
        M[ix+1] += M[offset+1]
        offset_map[ix+1] = offset_map[offset+1]
    end
    return nothing
end

function approx_M!(cw, w, h, offset_map, M)
    B = Int(APPROX_M_BLOCKSIZE_X)
    nbx = (cw - 1) ÷ B + 1
    nby = h ÷ 2
    step = 1
    while nby > 0
        JACC.parallel_for(range = nbx * B * nby, f = k_approx_M,
            args = (offset_map, M, Int32(w), Int32(h), Int32(cw), Int32(step), Int32(nbx)), sync = false, shmem_size = 0)
        nby = nby ÷ 2
        step = step * 2
    end
end

function k_approx_seam(i, index_map, indices, seam, w::Int32, h::Int32)
    @inbounds begin
        ix = indices[1]
        for r in Int32(0):h-Int32(1)
            seam[r+1] = ix - r * w
            ix = index_map[ix+1]
        end
    end
    return nothing
end
approx_seam!(w, h, index_map, indices, seam) = JACC.parallel_for(range = 1, f = k_approx_seam,
    args = (index_map, indices, seam, Int32(w), Int32(h)), threads = 1, sync = false, shmem_size = 0)

# ---------------------------------------------------------------- driver
struct State{AP,AS,AI}
    pixels::Base.RefValue{AP}
    pixels_swap::Base.RefValue{AP}
    c::Base.RefValue{NTuple{3,AS}}
    s::Base.RefValue{NTuple{3,AS}}
    M::AI
    index_map::AI
    offset_map::AI
    indices_ref::AI
    idx::AI
    idx2::AI
    seam::AI
end

function setup(h_pixels::Vector{UInt32}, w, h, mode)
    n = w * h
    sh() = mode != APPROX ? Tuple(JACC.array(Int16, n) for _ in 1:3) : Tuple(JACC.array(Int16, 1) for _ in 1:3)
    State(Ref(JACC.array(h_pixels)), Ref(JACC.array(UInt32, n)), Ref(sh()),
          Ref(mode == UPDATE ? sh() : Tuple(JACC.array(Int16, 1) for _ in 1:3)),
          JACC.array(Int32, n),
          mode == APPROX ? JACC.array(Int32, n) : JACC.array(Int32, 1),
          mode == APPROX ? JACC.array(Int32, n) : JACC.array(Int32, 1),
          JACC.array(Int32.(0:w-1)), JACC.array(Int32, w), JACC.array(Int32, w), JACC.array(Int32, h))
end

function carve!(st::State, w, h, mode, seams_to_remove)
    current_w = w
    reduce_off = mode == APPROX ? 0 : w * (h - 1)
    if mode == UPDATE
        compute_costs!(current_w, w, h, st.pixels[], st.c[]...)
    end
    JACC.synchronize()
    t0 = time_ns()
    for _ in 1:seams_to_remove
        if mode == STANDARD
            compute_costs!(current_w, w, h, st.pixels[], st.c[]...)
        end
        if mode != APPROX
            compute_M!(current_w, w, h, st.M, st.c[]...)
            ind = find_min_index!(current_w, st.indices_ref, st.idx, st.idx2, st.M, reduce_off)
            find_seam!(current_w, w, h, st.M, ind, st.seam)
        else
            approx_setup!(current_w, w, h, st.pixels[], st.index_map, st.offset_map, st.M)
            approx_M!(current_w, w, h, st.offset_map, st.M)
            ind = find_min_index!(current_w, st.indices_ref, st.idx, st.idx2, st.M, reduce_off)
            approx_seam!(w, h, st.index_map, ind, st.seam)
        end
        remove_seam!(current_w, w, h, st.pixels[], st.pixels_swap[], st.seam)
        st.pixels[], st.pixels_swap[] = st.pixels_swap[], st.pixels[]
        if mode == UPDATE
            update_costs!(current_w, w, h, st.pixels[], st.c[], st.s[], st.seam)
            st.c[], st.s[] = st.s[], st.c[]
        end
        current_w -= 1
    end
    JACC.synchronize()
    return time_ns() - t0, current_w
end

function main(args)
    if length(args) < 2
        @printf("Usage: %s <file> <number of seams to remove> [options]\nvalid options:\n-u\tupdate costs instead of recomputing them\n-a\tapproximate computation\n", "main.jl")
        exit(1)
    end
    seams_to_remove = tryparse(Int, args[2])
    if seams_to_remove === nothing
        println("ERROR: can't convert string to number, exiting."); exit(1)
    end
    LIB[] = Libdl.dlopen(stbi_lib())
    wr = Ref{Cint}(0); hr = Ref{Cint}(0); nc = Ref{Cint}(0)
    imgv = ccall(sym(:stbi_load), Ptr{UInt8}, (Cstring, Ref{Cint}, Ref{Cint}, Ref{Cint}, Cint), args[1], wr, hr, nc, 0)
    if imgv == C_NULL
        @printf("ERROR: can't load image \"%s\", exiting.\n", args[1])
        @printf("Reason: %s\n", unsafe_string(ccall(sym(:stbi_failure_reason), Cstring, ())))
        exit(1)
    end
    w, h = Int(wr[]), Int(hr[])
    if nc[] != 3
        println("ERROR: image does not have 3 components (RGB), exiting."); exit(1)
    end
    if seams_to_remove < 0 || seams_to_remove >= w
        println("ERROR: number of seams to remove is invalid, exiting."); exit(1)
    end
    mode = STANDARD
    if length(args) >= 3
        if args[3] == "-u"
            mode = UPDATE; println("update mode selected.")
        elseif args[3] == "-a"
            mode = APPROX; println("approximation mode selected.")
        else
            println("an invalid option was specified and will be ignored. Valid options are: -u, -a.")
        end
    end
    println("Image loaded. Resizing...")
    img = unsafe_wrap(Array, imgv, 3 * w * h)
    h_pixels = [UInt32(img[3k+1]) | UInt32(img[3k+2]) << 8 | UInt32(img[3k+3]) << 16 for k in 0:w*h-1]

    # JIT warm-up on a synthetic 300 x 20 image, crossing the current_w <= 256 path
    let ww = 300, hh = 20
        g = CRand(1)
        wp = [UInt32(crand(g) & 0xffffff) for _ in 1:ww*hh]
        carve!(setup(wp, ww, hh, mode), ww, hh, mode, 50)
    end

    st = setup(h_pixels, w, h, mode)
    t, current_w = carve!(st, w, h, mode, seams_to_remove)
    @printf("Execution time of seam carver kernels: %f (ms)\n", Float32(t) * 1.0f-6)

    copyto!(h_pixels, st.pixels[])
    out = Vector{UInt8}(undef, 3 * current_w * h)
    for r in 0:h-1, j in 0:current_w-1
        p = h_pixels[r*w+j+1]
        o = 3 * r * current_w + 3 * j
        out[o+1] = p % UInt8; out[o+2] = (p >> 8) % UInt8; out[o+3] = (p >> 16) % UInt8
    end
    println("Image resized")
    println("Saving in resized.bmp...")
    success = ccall(sym(:stbi_write_bmp), Cint, (Cstring, Cint, Cint, Cint, Ptr{UInt8}), "resized.bmp", current_w, h, 3, out)
    println(success != 0 ? "Success" : "Failed")
    ccall(sym(:stbi_image_free), Cvoid, (Ptr{UInt8},), imgv)
end

main(ARGS)
