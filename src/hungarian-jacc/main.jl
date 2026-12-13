# hungarian: GPU Hungarian algorithm (linear assignment) on 10 random
# 1000x1000 cost matrices padded to 1024x1024. Ported from hungarian-cuda
# (there is no -omp version). Usage: julia --project=../jacc-common main.jl <output file>
import JACC
JACC.@init_backend
using Printf
using Dates
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const UnsafeAtomics = parentmodule(JACC.var"@atomic").Internal.UnsafeAtomics
const xchg = UnsafeAtomics.right  # atomicExch as the 3-argument @atomic op

const user_n = 1000
const n = Int32(1024)            # 1 << (klog2(user_n) + 1)
const log2_n = Int32(10)
const range_ = 1024              # range of the random matrix (= n)
const n_tests = 10
const n_threads = 64
const row_mask = n - Int32(1)
const max_threads_per_block = 256
const columns_per_block_step_4 = Int32(512)
const n_blocks_step_4 = Int32(2) # max(n / columns_per_block_step_4, 1)
const log2_data_block_size = Int32(19)  # log2_n + klog2(512)
const data_block_size = Int32(1) << log2_data_block_size
const MAX_DATA = typemax(Int32)
const seed = 45345

# The managed scalars of the original, in one small device array.
const ZEROS_SIZE, N_MATCHES, GOTO_5, REPEAT_KERNEL = 1, 2, 3, 4

# Zero-filled template for JACC.shared (the block's shared flags).
struct ZeroTemplate{L} <: AbstractVector{Int32} end
Base.size(::ZeroTemplate{L}) where {L} = (L,)
Base.@propagate_inbounds Base.getindex(::ZeroTemplate, i::Int) = Int32(0)

@inline function init_kernel(i, cover_row, column_of_star_at_row, cover_column, row_of_star_at_column, min_in_cols)
    @inbounds begin
        min_in_cols[i] = MAX_DATA
        cover_row[i] = Int32(0)
        column_of_star_at_row[i] = Int32(-1)
        cover_column[i] = Int32(0)
        row_of_star_at_column[i] = Int32(-1)
    end
    return nothing
end

# Step 1 minima. The original reduces each line in shared memory; min is
# exact in any order. Rows: one work item scans one row (consecutive rows
# load consecutive addresses).
@inline function calc_min_in_rows(i, slack, min_in_rows)
    l = (i - 1) % Int32
    m = MAX_DATA
    for c in Int32(0):(n - Int32(1))
        @inbounds m = min(m, slack[c * n + l + 1])
    end
    @inbounds min_in_rows[i] = m
    return nothing
end

# Columns: 32 lanes per column read consecutive rows (coalesced) and fold
# with an atomic min (min_in_cols is set to MAX_DATA by init_kernel);
# one work item per column was 400 us against CUDA's 16 us.
@inline function calc_min_in_cols(i, slack, min_in_cols)
    i0 = (i - 1) % Int32
    lane = i0 & Int32(31)
    c = i0 >> Int32(5)
    m = MAX_DATA
    for l in lane:Int32(32):(n - Int32(1))
        @inbounds m = min(m, slack[c * n + l + 1])
    end
    @inbounds JACC.@atomic :monotonic min_in_cols[c + 1] min m
    return nothing
end

@inline function step_1_row_sub(i, slack, min_in_rows)
    l = ((i - 1) % Int32) & row_mask
    @inbounds slack[i] = slack[i] - min_in_rows[l + 1]
    return nothing
end

@inline function step_1_col_sub(i, slack, min_in_cols, flags, zeros_size_b)
    i0 = (i - 1) % Int32
    c = i0 >> log2_n
    @inbounds slack[i] = slack[i] - min_in_cols[c + 1]
    i0 == 0 && (@inbounds flags[ZEROS_SIZE] = Int32(0))
    i0 < n_blocks_step_4 && (@inbounds zeros_size_b[i0 + 1] = Int32(0))
    return nothing
end

@inline function compress_matrix(i, slack, flags, zeros_size_b, zeros)
    i0 = (i - 1) % Int32
    @inbounds if slack[i] == Int32(0)
        JACC.@atomic :monotonic flags[ZEROS_SIZE] += Int32(1)
        b = i0 >> log2_data_block_size
        base = i0 & ~(data_block_size - Int32(1))
        j = (JACC.@atomic :monotonic zeros_size_b[b + 1] += Int32(1)) - Int32(1)
        zeros[base + j + 1] = i0
    end
    return nothing
end

# Step 2: one 256-work-item group per data block, CUDA's structure with the
# block's shared flags (sh[1] repeat, sh[2] s_repeat_kernel).
@inline function step_2(i, zeros, zeros_size_b, cover_row, cover_column,
                        row_of_star_at_column, column_of_star_at_row, flags, tmpl)
    sh = shared_inline(tmpl)
    i0 = (i - 1) % Int32
    tid = i0 % Int32(max_threads_per_block)
    b = i0 ÷ Int32(max_threads_per_block)
    while true
        JACC.sync_workgroup()
        tid == 0 && (@inbounds sh[1] = Int32(0))
        JACC.sync_workgroup()
        @inbounds nz = zeros_size_b[b + 1]
        j = tid
        while j < nz
            @inbounds begin
                z = zeros[(b << log2_data_block_size) + j + 1]
                l = z & row_mask
                c = z >> log2_n
                if cover_row[l + 1] == 0 && cover_column[c + 1] == 0
                    # thread tries to get the line
                    if (JACC.@atomic :monotonic cover_row[l + 1] xchg Int32(1)).first == 0
                        # only one thread gets the line
                        if (JACC.@atomic :monotonic cover_column[c + 1] xchg Int32(1)).first == 0
                            row_of_star_at_column[c + 1] = l
                            column_of_star_at_row[l + 1] = c
                        else
                            cover_row[l + 1] = Int32(0)
                            sh[1] = Int32(1)
                            sh[2] = Int32(1)
                        end
                    end
                end
            end
            j += Int32(max_threads_per_block)
        end
        JACC.sync_workgroup()
        @inbounds sh[1] == 0 && break
    end
    @inbounds sh[2] != 0 && (flags[REPEAT_KERNEL] = Int32(1))
    return nothing
end

@inline function step_3ini(i, cover_row, cover_column, flags)
    @inbounds cover_row[i] = Int32(0)
    @inbounds cover_column[i] = Int32(0)
    i == 1 && (@inbounds flags[N_MATCHES] = Int32(0))
    return nothing
end

@inline function step_3(i, row_of_star_at_column, cover_column, flags)
    @inbounds if row_of_star_at_column[i] >= 0
        cover_column[i] = Int32(1)
        JACC.@atomic :monotonic flags[N_MATCHES] += Int32(1)
    end
    return nothing
end

@inline function step_4_init(i, column_of_prime_at_row, row_of_green_at_column)
    @inbounds column_of_prime_at_row[i] = Int32(-1)
    @inbounds row_of_green_at_column[i] = Int32(-1)
    return nothing
end

# Step 4: CUDA's structure (sh[1] s_found, sh[2] s_goto_5, sh[3]
# s_repeat_kernel). The original's volatile cover accesses are relaxed
# atomic loads/stores; its __threadfence is a release store.
@inline function step_4(i, zeros, zeros_size_b, cover_row, cover_column,
                        column_of_star_at_row, column_of_prime_at_row, flags, tmpl)
    sh = shared_inline(tmpl)
    i0 = (i - 1) % Int32
    tid = i0 % Int32(max_threads_per_block)
    b = i0 ÷ Int32(max_threads_per_block)
    while true
        JACC.sync_workgroup()
        tid == 0 && (@inbounds sh[1] = Int32(0))
        JACC.sync_workgroup()
        @inbounds nz = zeros_size_b[b + 1]
        j = tid
        while j < nz
            @inbounds begin
                z = zeros[(b << log2_data_block_size) + j + 1]
                l = z & row_mask
                c = z >> log2_n
                c1 = column_of_star_at_row[l + 1]
                for _ in 1:10
                    if (JACC.@atomic :monotonic cover_column[c + 1]) == 0 &&
                       (JACC.@atomic :monotonic cover_row[l + 1]) == 0
                        sh[1] = Int32(1)
                        sh[3] = Int32(1)
                        column_of_prime_at_row[l + 1] = c
                        if c1 >= 0
                            JACC.@atomic :monotonic cover_row[l + 1] = Int32(1)
                            JACC.@atomic :release cover_column[c1 + 1] = Int32(0)
                        else
                            sh[2] = Int32(1)
                        end
                    end
                end
            end
            j += Int32(max_threads_per_block)
        end
        JACC.sync_workgroup()
        @inbounds (sh[1] != 0 && sh[2] == 0) || break
    end
    @inbounds tid == 0 && sh[3] != 0 && (flags[REPEAT_KERNEL] = Int32(1))
    @inbounds tid == 0 && sh[2] != 0 && (flags[GOTO_5] = Int32(1))
    return nothing
end

@inline function step_5a(i, column_of_prime_at_row, column_of_star_at_row,
                         row_of_star_at_column, row_of_green_at_column)
    i0 = (i - 1) % Int32
    @inbounds begin
        c_Z0 = column_of_prime_at_row[i]
        if c_Z0 >= 0 && column_of_star_at_row[i] < 0
            row_of_green_at_column[c_Z0 + 1] = i0
            while (r_Z0 = row_of_star_at_column[c_Z0 + 1]) >= 0
                c_Z0 = column_of_prime_at_row[r_Z0 + 1]
                row_of_green_at_column[c_Z0 + 1] = r_Z0
            end
        end
    end
    return nothing
end

@inline function step_5b(j, row_of_green_at_column, row_of_star_at_column, column_of_star_at_row)
    j0 = (j - 1) % Int32
    @inbounds begin
        r_Z0 = row_of_green_at_column[j]
        if r_Z0 >= 0 && row_of_star_at_column[j] < 0
            c_Z2 = column_of_star_at_row[r_Z0 + 1]
            column_of_star_at_row[r_Z0 + 1] = j0
            row_of_star_at_column[j] = r_Z0
            while c_Z2 >= 0
                r_Z0 = row_of_green_at_column[c_Z2 + 1]
                c_Z0 = c_Z2
                c_Z2 = column_of_star_at_row[r_Z0 + 1]
                column_of_star_at_row[r_Z0 + 1] = c_Z0
                row_of_star_at_column[c_Z0 + 1] = r_Z0
            end
        end
    end
    return nothing
end

# Step 6 minimum of the uncovered slack. The original's two shared-memory
# reduction kernels become 65536 work items folding 16 strided elements and
# an atomic min into 256 bins (consecutive work items, different bins), then
# one work item folding the bins (and refilling them with MAX_DATA).
const N_RED = Int32(65536)
@inline function min_reduce_kernel1(i, slack, cover_row, cover_column, vect)
    i0 = (i - 1) % Int32
    m = MAX_DATA
    e = i0
    while e < n * n
        l = e & row_mask
        c = e >> log2_n
        @inbounds g = (cover_row[l + 1] == 1 || cover_column[c + 1] == 1) ? MAX_DATA : slack[e + 1]
        m = min(m, g)
        e += N_RED
    end
    m != MAX_DATA && JACC.@atomic :monotonic vect[(i0 & Int32(255)) + 1] min m
    return nothing
end

@inline function min_reduce_kernel2(i, vect, d_min)
    m = MAX_DATA
    for k in 1:256
        @inbounds m = min(m, vect[k])
        @inbounds vect[k] = MAX_DATA
    end
    @inbounds d_min[1] = m
    return nothing
end

@inline function step_6_add_sub(i, slack, cover_row, cover_column, d_min, flags, zeros_size_b)
    i0 = (i - 1) % Int32
    l = i0 & row_mask
    c = i0 >> log2_n
    @inbounds begin
        dm = d_min[1]
        if cover_row[l + 1] == 1 && cover_column[c + 1] == 1
            slack[i] += dm
        end
        if cover_row[l + 1] == 0 && cover_column[c + 1] == 0
            slack[i] -= dm
        end
        i0 == 0 && (flags[ZEROS_SIZE] = Int32(0))
        i0 < n_blocks_step_4 && (zeros_size_b[i0 + 1] = Int32(0))
    end
    return nothing
end

@inline function reset_flags(i, flags)
    @inbounds flags[GOTO_5] = Int32(0)
    @inbounds flags[REPEAT_KERNEL] = Int32(0)
    return nothing
end

struct Dev{A}
    slack::A; min_in_rows::A; min_in_cols::A; zeros::A; zeros_size_b::A
    row_of_star_at_column::A; column_of_star_at_row::A; cover_row::A; cover_column::A
    column_of_prime_at_row::A; row_of_green_at_column::A; vect::A; d_min::A; flags::A
end

launch(f, nn, args...) = JACC.parallel_for(range = Int(nn), f = f, args = args, sync = false, shmem_size = 0)

function read_flags!(h, d)
    copyto!(h, d.flags)
    return h
end

function hungarian!(d::Dev, h)
    nn = Int(n)
    nfull = Int(n) * Int(n)
    tmpl = ZeroTemplate{3}()
    blocked(f, args...) = JACC.parallel_for(range = Int(n_blocks_step_4) * max_threads_per_block, f = f,
                                            threads = max_threads_per_block, args = (args..., tmpl),
                                            sync = false, shmem_size = 3 * sizeof(Int32))
    launch(init_kernel, nn, d.cover_row, d.column_of_star_at_row, d.cover_column, d.row_of_star_at_column, d.min_in_cols)

    # Step 1
    launch(calc_min_in_rows, nn, d.slack, d.min_in_rows)
    launch(step_1_row_sub, nfull, d.slack, d.min_in_rows)
    launch(calc_min_in_cols, 32 * nn, d.slack, d.min_in_cols)
    launch(step_1_col_sub, nfull, d.slack, d.min_in_cols, d.flags, d.zeros_size_b)
    launch(compress_matrix, nfull, d.slack, d.flags, d.zeros_size_b, d.zeros)

    # Step 2
    while true
        launch(reset_flags, 1, d.flags)
        blocked(step_2, d.zeros, d.zeros_size_b, d.cover_row, d.cover_column,
                d.row_of_star_at_column, d.column_of_star_at_row, d.flags)
        read_flags!(h, d)[REPEAT_KERNEL] != 0 || break
    end

    while true  # repeat steps 3 to 6
        launch(step_3ini, nn, d.cover_row, d.cover_column, d.flags)
        launch(step_3, nn, d.row_of_star_at_column, d.cover_column, d.flags)
        read_flags!(h, d)[N_MATCHES] >= n && break

        launch(step_4_init, nn, d.column_of_prime_at_row, d.row_of_green_at_column)
        while true  # repeat steps 4 and 6
            while true  # step 4 loop
                launch(reset_flags, 1, d.flags)
                blocked(step_4, d.zeros, d.zeros_size_b, d.cover_row, d.cover_column,
                        d.column_of_star_at_row, d.column_of_prime_at_row, d.flags)
                read_flags!(h, d)
                (h[REPEAT_KERNEL] != 0 && h[GOTO_5] == 0) || break
            end
            h[GOTO_5] != 0 && break

            # Step 6
            launch(min_reduce_kernel1, N_RED, d.slack, d.cover_row, d.cover_column, d.vect)
            launch(min_reduce_kernel2, 1, d.vect, d.d_min)
            launch(step_6_add_sub, nfull, d.slack, d.cover_row, d.cover_column, d.d_min, d.flags, d.zeros_size_b)
            launch(compress_matrix, nfull, d.slack, d.flags, d.zeros_size_b, d.zeros)
        end

        launch(step_5a, nn, d.column_of_prime_at_row, d.column_of_star_at_row,
               d.row_of_star_at_column, d.row_of_green_at_column)
        launch(step_5b, nn, d.row_of_green_at_column, d.row_of_star_at_column, d.column_of_star_at_row)
    end
end

# ctime() in the C locale: "Sun Dec 13 15:36:33 2026\n"
function c_ctime(t::DateTime)
    days = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    months = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
    @sprintf("%s %s %2d %02d:%02d:%02d %d\n", days[dayofweek(t)], months[month(t)], day(t),
             hour(t), minute(t), second(t), year(t))
end

function main(args)
    if length(args) != 1
        @printf("Usage: %s <output file>\n", PROGRAM_FILE)
        exit(1)
    end
    file = open(args[1], "w")

    @printf(file, "%s\n", c_ctime(now()))
    flush(file)

    total_time = 0

    nfull = Int(n) * Int(n)
    A = typeof(JACC.array(Int32, 1))
    newarr(len) = JACC.array(Int32, len)
    d = Dev{A}(newarr(nfull), newarr(n), newarr(n), newarr(nfull), newarr(n_blocks_step_4),
               newarr(n), newarr(n), newarr(n), newarr(n), newarr(n), newarr(n),
               JACC.array(fill(MAX_DATA, 256)), newarr(1), JACC.zeros(Int32, 4))
    h = zeros(Int32, 4)
    h_cost = Vector{Int32}(undef, nfull)  # h_cost[c][r] -> c*n + r + 1
    h_column_of_star_at_row = Vector{Int32}(undef, n)

    work = () -> hungarian!(d, h)
    generator = MinStdRand0(seed)
    for test in 0:(n_tests - 1)
        @printf(file, "\n\n\n\ntest %d\n", test)
        flush(file)

        for c in 0:(Int(n) - 1), r in 0:(Int(n) - 1)
            if c < user_n && r < user_n
                h_cost[c * Int(n) + r + 1] = uniform_int(generator, 0, range_ - 1)
            else
                h_cost[c * Int(n) + r + 1] = c == r ? Int32(0) : MAX_DATA
            end
        end

        if test == 0  # JIT warm-up on the first matrix (untimed)
            copyto!(d.slack, h_cost)
            elapsed_ns(work)
        end
        copyto!(d.slack, h_cost)

        t = Int(elapsed_ns(work))
        total_time += t
        @printf(file, "Total kernel execution time of the Hungarian algorithm %f (s)\n", Float32(t) * 1.0f-9)
        flush(file)

        copyto!(h_column_of_star_at_row, d.column_of_star_at_row)
        total_cost = Int32(0)
        for r in 0:(Int(n) - 1)
            c = h_column_of_star_at_row[r + 1]
            c >= 0 && (total_cost += h_cost[c * Int(n) + r + 1])
        end
        @printf(file, "Total cost is \t %d \n", total_cost)
    end

    close(file)
    @printf(stderr, "Total kernel time for all test cases %f (s)\n", total_time * 1e-9)
end

main(ARGS)
