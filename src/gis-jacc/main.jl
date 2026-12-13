# gis: grouped index select (forward) and index add (backward) over tables of
# different embedding widths (from FBGEMM's group_index_select_or_add_2d_kernel).
# Ported from gis-cuda. Usage: julia --project=../jacc-common main.jl
#   <tables> <rows/table> <embedding-dim> <selected-rows/table> <repeat> [max-index-run-length]
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const kWarpLanes = Int32(32)
const kForwardSteps = Int32(1)
const kBackwardSteps = Int32(8)

@inline gis_rows_per_warp(dim) = dim < kWarpLanes ? kWarpLanes ÷ dim : Int32(1)
@inline gis_col_chunks(dim) = dim < kWarpLanes ? Int32(1) : (dim + kWarpLanes - Int32(1)) ÷ kWarpLanes

# Map one lane of one logical warp to its table (0-based), dim, column, sub-row,
# rows per warp, first row group and whether it is active.
@inline function gis_locate(worker::Int64, lane::Int32, steps::Int32, worker_offsets, dims, tables::Int32)
    lo = Int32(0)
    hi = tables
    while hi - lo > Int32(1)
        mid = (lo + hi) ÷ Int32(2)
        @inbounds if worker_offsets[mid + Int32(1)] <= worker
            lo = mid
        else
            hi = mid
        end
    end
    @inbounds dim = dims[lo + Int32(1)]
    chunks = gis_col_chunks(dim)
    @inbounds member_worker = worker - worker_offsets[lo + Int32(1)]
    chunk = (member_worker % chunks) % Int32
    first_group = (member_worker ÷ chunks) % Int32 * steps
    rows_per_warp = gis_rows_per_warp(dim)
    if dim < kWarpLanes
        sub_row = lane ÷ dim
        col = lane - sub_row * dim
        active = sub_row < rows_per_warp
    else
        sub_row = Int32(0)
        col = chunk * kWarpLanes + lane
        active = col < dim
    end
    return lo, dim, col, sub_row, rows_per_warp, first_group, active
end

# One work item per CUDA thread: lane (i-1) % 32 of logical warp (i-1) ÷ 32.
@inline function gis_forward(i, input, output, indices, dims, input_offsets, work_offsets,
                             indices_offsets, worker_offsets, tables::Int32, work_rows::Int32)
    thread = Int64(i - 1)
    worker = thread ÷ kWarpLanes
    lane = (thread % kWarpLanes) % Int32
    t, dim, col, sub_row, rpw, first_group, active =
        gis_locate(worker, lane, kForwardSteps, worker_offsets, dims, tables)
    active || return nothing
    @inbounds in0 = input_offsets[t + Int32(1)] + col
    @inbounds out0 = work_offsets[t + Int32(1)] + col
    @inbounds idx0 = indices_offsets[t + Int32(1)]
    for s in Int32(0):(kForwardSteps - Int32(1))
        group = Int64(first_group + s)
        row = group * rpw + sub_row
        row >= work_rows && break
        @inbounds index = Int64(indices[idx0 + row + 1])
        @inbounds output[out0 + row * dim + 1] = input[in0 + index * dim + 1]
    end
    return nothing
end

# A lane sums consecutive contributions to the same destination row in a
# register and adds atomically when the index changes (as the original).
@inline function gis_backward(i, grad_output, input_grad, indices, dims, input_offsets, work_offsets,
                              indices_offsets, worker_offsets, tables::Int32, work_rows::Int32)
    thread = Int64(i - 1)
    worker = thread ÷ kWarpLanes
    lane = (thread % kWarpLanes) % Int32
    t, dim, col, sub_row, rpw, first_group, active =
        gis_locate(worker, lane, kBackwardSteps, worker_offsets, dims, tables)
    active || return nothing
    @inbounds go0 = work_offsets[t + Int32(1)] + col
    @inbounds g0 = input_offsets[t + Int32(1)] + col
    @inbounds idx0 = indices_offsets[t + Int32(1)]
    cached_index = Int64(-1)
    cached_sum = 0.0f0
    for s in Int32(0):(kBackwardSteps - Int32(1))
        group = Int64(first_group + s)
        row = group * rpw + sub_row
        row >= work_rows && break
        @inbounds index = Int64(indices[idx0 + row + 1])
        if index != cached_index
            if cached_index >= 0
                @inbounds JACC.@atomic :monotonic input_grad[g0 + cached_index * dim + 1] += cached_sum
            end
            cached_index = index
            cached_sum = 0.0f0
        end
        @inbounds cached_sum += grad_output[go0 + row * dim + 1]
    end
    if cached_index >= 0
        @inbounds JACC.@atomic :monotonic input_grad[g0 + cached_index * dim + 1] += cached_sum
    end
    return nothing
end

struct GisProblem
    tables::Int
    rows::Int
    work_rows::Int
    dims::Vector{Int32}
    input_offsets::Vector{Int64}
    work_offsets::Vector{Int64}
    indices_offsets::Vector{Int64}
    forward_workers::Vector{Int64}
    backward_workers::Vector{Int64}
    input::Vector{Float32}
    grad_output::Vector{Float32}
    indices::Vector{Int32}
end

function GisProblem(tables, rows, embedding_dim, work_rows, max_run)
    dims = zeros(Int32, tables)
    input_offsets = zeros(Int64, tables + 1)
    work_offsets = zeros(Int64, tables + 1)
    indices_offsets = zeros(Int64, tables + 1)
    forward_workers = zeros(Int64, tables + 1)
    backward_workers = zeros(Int64, tables + 1)
    scale = (8, 3, 1, 12, 2)
    for t in 0:(tables - 1)
        d = max(Int32(1), Int32(embedding_dim) * Int32(scale[t % 5 + 1]) ÷ Int32(8))
        dims[t + 1] = d
        input_offsets[t + 2] = input_offsets[t + 1] + Int64(rows) * d
        work_offsets[t + 2] = work_offsets[t + 1] + Int64(work_rows) * d
        indices_offsets[t + 2] = indices_offsets[t + 1] + work_rows
        groups = (Int64(work_rows) + gis_rows_per_warp(d) - 1) ÷ gis_rows_per_warp(d)
        chunks = gis_col_chunks(d)
        forward_workers[t + 2] = forward_workers[t + 1] + chunks * ((groups + kForwardSteps - 1) ÷ kForwardSteps)
        backward_workers[t + 2] = backward_workers[t + 1] + chunks * ((groups + kBackwardSteps - 1) ÷ kBackwardSteps)
    end
    input = Vector{Float32}(undef, input_offsets[end])
    grad_output = Vector{Float32}(undef, work_offsets[end])
    indices = Vector{Int32}(undef, indices_offsets[end])

    rng = MT19937(12345)
    for k in eachindex(input)
        input[k] = uniform_float(rng, -1.0f0, 1.0f0)
    end
    for k in eachindex(grad_output)
        grad_output[k] = uniform_float(rng, -1.0f0, 1.0f0)
    end
    for t in 0:(tables - 1)
        r = 0
        while r < work_rows
            index = uniform_int(rng, 0, rows - 1)
            run = uniform_int(rng, 1, max_run)
            k = 0
            while k < run && r < work_rows
                indices[indices_offsets[t + 1] + r + 1] = index
                k += 1
                r += 1
            end
        end
    end
    return GisProblem(tables, rows, work_rows, dims, input_offsets, work_offsets, indices_offsets,
                      forward_workers, backward_workers, input, grad_output, indices)
end

function gis_forward_reference(p)
    out = zeros(Float32, p.work_offsets[end])
    for t in 1:p.tables
        dim = p.dims[t]
        for r in 0:(p.work_rows - 1)
            idx = Int64(p.indices[p.indices_offsets[t] + r + 1])
            copyto!(out, p.work_offsets[t] + r * dim + 1, p.input, p.input_offsets[t] + idx * dim + 1, dim)
        end
    end
    return out
end

# Double precision makes the result independent of the atomic order.
function gis_backward_reference(p)
    acc = zeros(Float64, p.input_offsets[end])
    for t in 1:p.tables
        dim = p.dims[t]
        for r in 0:(p.work_rows - 1)
            idx = Int64(p.indices[p.indices_offsets[t] + r + 1])
            src = p.work_offsets[t] + r * dim
            dst = p.input_offsets[t] + idx * dim
            for c in 1:dim
                acc[dst + c] += p.grad_output[src + c]
            end
        end
    end
    return Float32.(acc)
end

function gis_check(actual, expected, atol::Float32, name)
    for i in eachindex(actual)
        if !(abs(actual[i] - expected[i]) <= atol + 1.0f-5 * abs(expected[i]))
            @printf("%s mismatch at %d: %.8f != %.8f\n", name, i - 1, actual[i], expected[i])
            return false
        end
    end
    return true
end

function main(args)
    if length(args) < 5 || length(args) > 6
        println("Usage: main.jl <tables> <rows/table> <embedding-dim> <selected-rows/table> <repeat> [max-index-run-length]")
        exit(1)
    end
    tables, rows, dim, work_rows, repeat = (parse(Int32, a) for a in args[1:5])
    max_run = length(args) == 6 ? parse(Int32, args[6]) : Int32(8)
    if tables <= 0 || rows <= 0 || dim <= 0 || work_rows <= 0 || repeat <= 0 || max_run <= 0
        println("All arguments must be positive.")
        exit(1)
    end
    p = GisProblem(tables, rows, dim, work_rows, max_run)
    @printf("tables=%d rows/table=%d selected rows/table=%d dims=", p.tables, p.rows, p.work_rows)
    println(join(p.dims, ","))
    @printf("forward workers=%d backward workers=%d\n", p.forward_workers[end], p.backward_workers[end])
    expected_forward = gis_forward_reference(p)
    expected_backward = gis_backward_reference(p)

    forward_workers = p.forward_workers[end]
    backward_workers = p.backward_workers[end]

    d_input = JACC.array(p.input)
    d_input_grad = JACC.array(Float32, length(p.input))
    d_grad_output = JACC.array(p.grad_output)
    d_output = JACC.array(Float32, length(p.grad_output))
    d_indices = JACC.array(p.indices)
    d_dims = JACC.array(p.dims)
    d_input_offsets = JACC.array(p.input_offsets)
    d_work_offsets = JACC.array(p.work_offsets)
    d_indices_offsets = JACC.array(p.indices_offsets)
    d_forward_workers = JACC.array(p.forward_workers)
    d_backward_workers = JACC.array(p.backward_workers)
    tables32, work_rows32 = Int32(tables), Int32(work_rows)

    forward() = JACC.parallel_for(range = forward_workers * kWarpLanes, f = gis_forward,
        args = (d_input, d_output, d_indices, d_dims, d_input_offsets, d_work_offsets,
                d_indices_offsets, d_forward_workers, tables32, work_rows32),
        threads = 256, sync = false, shmem_size = 0)
    backward() = JACC.parallel_for(range = backward_workers * kWarpLanes, f = gis_backward,
        args = (d_grad_output, d_input_grad, d_indices, d_dims, d_input_offsets, d_work_offsets,
                d_indices_offsets, d_backward_workers, tables32, work_rows32),
        threads = 256, sync = false, shmem_size = 0)

    forward()
    fill!(d_input_grad, 0.0f0)
    backward()
    actual_forward = Array(d_output)
    actual_backward = Array(d_input_grad)
    valid = gis_check(actual_forward, expected_forward, 0.0f0, "forward") &&
            gis_check(actual_backward, expected_backward, 1.0f-3, "backward")

    t = elapsed_ns() do
        for _ in 1:repeat
            forward()
        end
    end
    @printf("Average execution time of GIS forward: %.3f (us)\n", t * 1e-3 / repeat)

    t = elapsed_ns() do
        for _ in 1:repeat
            backward()
        end
    end
    @printf("Average execution time of GIS backward: %.3f (us)\n", t * 1e-3 / repeat)

    println(valid ? "PASS" : "FAIL")
    valid || exit(1)
end

main(ARGS)
