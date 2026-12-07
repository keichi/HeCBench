import JACC
JACC.@init_backend
using Printf
using Base.Cartesian: @nexprs
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# MACE pipeline (HydraGNN SC26): neighbor-list reconstruction plus four MACE
# interaction layers. Ported from mace-omp; arguments, output and checks follow
# mace-cuda. The cuBLAS SGEMM calls are a register-blocked JACC kernel.

const kChannels = 128
const kSpecies = 118
const kLayers = 4
const kSiluScale = 1.6791767923989418
const kSiluScaleF = Float32(kSiluScale)
const kMaxNeighbors = 20
const kCutoff = 5.0
const kCutoff2 = kCutoff * kCutoff
const kScanBlock = 256

# ---------------------------------------------------------------------------
# Fixture (mace_pipeline.hpp)

struct Tensor
    shape::Vector{UInt64}
    f64::Vector{Float64}
    u64::Vector{UInt64}
end
tsize(t::Tensor) = isempty(t.f64) ? length(t.u64) : length(t.f64)

struct Fixture
    version::UInt32
    tensors::Dict{String,Tensor}
end
at(f::Fixture, name::String) =
    haskey(f.tensors, name) ? f.tensors[name] : error("missing fixture tensor: " * name)
lname(layer, suffix) = "layer$(layer)_" * suffix

function read_scalar(io, ::Type{T}, field) where {T}
    eof(io) && error("truncated fixture field: " * field)
    try
        return read(io, T)
    catch e
        e isa EOFError && error("truncated fixture field: " * field)
        rethrow()
    end
end

function checked_count(shape)
    count = UInt64(1)
    for dim in shape
        dim != 0 && count > typemax(UInt64) ÷ dim && error("fixture tensor dimensions overflow")
        count *= dim
    end
    return Int(count)
end

function read_fixture(path)
    isfile(path) || error("cannot open fixture: " * path)
    open(path) do io
        magic = read(io, 9)
        magic == Vector{UInt8}("MACEPIPE1") || error("invalid MACEPIPE1 fixture")
        version = read_scalar(io, UInt32, "version")
        ntensors = read_scalar(io, UInt32, "tensor count")
        (version == 1 || version == 2) || error("unsupported MACEPIPE1 version")
        tensors = Dict{String,Tensor}()
        for _ in 1:ntensors
            name_size = read_scalar(io, UInt16, "name size")
            rank = read_scalar(io, UInt8, "rank")
            type = read_scalar(io, UInt8, "type")
            (name_size == 0 || rank > 8 || type > 1) && error("invalid tensor header")
            nb = read(io, name_size)
            length(nb) == name_size || error("truncated tensor: " * String(nb))
            name = String(nb)
            shape = [read_scalar(io, UInt64, "dimension") for _ in 1:rank]
            count = checked_count(shape)
            f64 = Float64[]
            u64 = UInt64[]
            try
                if type == 0
                    f64 = Vector{Float64}(undef, count); read!(io, f64)
                else
                    u64 = Vector{UInt64}(undef, count); read!(io, u64)
                end
            catch e
                e isa EOFError && error("truncated tensor: " * name)
                rethrow()
            end
            haskey(tensors, name) && error("duplicate tensor: " * name)
            tensors[name] = Tensor(shape, f64, u64)
        end
        eof(io) || error("trailing fixture bytes")
        f = Fixture(version, tensors)
        if version >= 2
            positions = at(f, "positions"); ptr = at(f, "graph_ptr")
            cells = at(f, "cells"); pbc = at(f, "pbc")
            (length(positions.shape) != 2 || positions.shape[2] != 3 ||
             length(ptr.shape) != 1 || length(ptr.u64) < 2 ||
             ptr.u64[1] != 0 || ptr.u64[end] != positions.shape[1]) &&
                error("invalid MACEPIPE2 graph offsets")
            graphs = UInt64(length(ptr.u64) - 1)
            (cells.shape != [graphs, 3, 3] || pbc.shape != [graphs, 3]) &&
                error("invalid MACEPIPE2 cell/PBC dimensions")
            for i in 2:length(ptr.u64)
                ptr.u64[i] < ptr.u64[i - 1] && error("MACEPIPE2 graph offsets are not monotonic")
            end
            any(>(1), pbc.u64) && error("invalid MACEPIPE2 PBC flag")
        end
        return f
    end
end

# compare() of mace_pipeline.hpp; max follows std::max (NaN never wins)
function compare(got::Vector{Float64}, expected::Vector{Float64}, atol, rtol)
    length(got) == length(expected) || error("checkpoint size mismatch")
    mismatches = 0; max_abs = 0.0; max_rel = 0.0
    for i in eachindex(got)
        absolute = abs(got[i] - expected[i])
        relative = absolute / max(abs(expected[i]), 1.0e-300)
        max_abs = max_abs < absolute ? absolute : max_abs
        max_rel = max_rel < relative ? relative : max_rel
        if !isfinite(got[i]) || absolute > atol + rtol * abs(expected[i])
            mismatches += 1
        end
    end
    return (mismatches, max_abs, max_rel)
end

# ---------------------------------------------------------------------------
# Neighbor search (mace_nlist.hpp). search_atom! is the serial insertion
# reference; the device kernel runs it too (one work item per destination).

struct Candidate
    r2::Float64
    src::Int32
    sx::Int32
    sy::Int32
    sz::Int32
end

@inline function better(a::Candidate, b::Candidate)
    a.r2 != b.r2 && return a.r2 < b.r2
    a.src != b.src && return a.src < b.src
    a.sx != b.sx && return a.sx < b.sx
    a.sy != b.sy && return a.sy < b.sy
    return a.sz < b.sz
end

# best[off + 1 .. off + kMaxNeighbors]; returns the new count
@inline function insert_candidate!(best, off, count::Int32, c::Candidate)
    @inbounds begin
        count == kMaxNeighbors && !better(c, best[off + count]) && return count
        at = min(count, Int32(kMaxNeighbors - 1))
        count < kMaxNeighbors && (count += Int32(1))
        while at > 0 && better(c, best[off + at])
            best[off + at + 1] = best[off + at]
            at -= Int32(1)
        end
        best[off + at + 1] = c
    end
    return count
end

# reference_atom: h = cell, iv = inverse (row-major 3x3), sources [first, last)
@inline function search_atom!(best, off, positions, h::NTuple{9,Float64}, iv::NTuple{9,Float64},
                              px::Bool, py::Bool, pz::Bool, first::Int, last::Int, dst::Int)
    count = Int32(0)
    @inbounds begin
        bx = kCutoff * sqrt(iv[1] * iv[1] + iv[4] * iv[4] + iv[7] * iv[7])
        by = kCutoff * sqrt(iv[2] * iv[2] + iv[5] * iv[5] + iv[8] * iv[8])
        bz = kCutoff * sqrt(iv[3] * iv[3] + iv[6] * iv[6] + iv[9] * iv[9])
        p0 = positions[3dst + 1]; p1 = positions[3dst + 2]; p2 = positions[3dst + 3]
        for src in first:(last - 1)
            x = p0 - positions[3src + 1]
            y = p1 - positions[3src + 2]
            z = p2 - positions[3src + 3]
            fx = x * iv[1] + y * iv[4] + z * iv[7]
            fy = x * iv[2] + y * iv[5] + z * iv[8]
            fz = x * iv[3] + y * iv[6] + z * iv[9]
            # std::nextafter toward -inf / +inf
            lx = px ? unsafe_trunc(Int32, ceil(prevfloat(-fx - bx))) : Int32(0)
            ux = px ? unsafe_trunc(Int32, floor(nextfloat(-fx + bx))) : Int32(0)
            ly = py ? unsafe_trunc(Int32, ceil(prevfloat(-fy - by))) : Int32(0)
            uy = py ? unsafe_trunc(Int32, floor(nextfloat(-fy + by))) : Int32(0)
            lz = pz ? unsafe_trunc(Int32, ceil(prevfloat(-fz - bz))) : Int32(0)
            uz = pz ? unsafe_trunc(Int32, floor(nextfloat(-fz + bz))) : Int32(0)
            for sx in lx:ux, sy in ly:uy, sz in lz:uz
                (src == dst && sx == 0 && sy == 0 && sz == 0) && continue
                dx = x + sx * h[1] + sy * h[4] + sz * h[7]
                dy = y + sx * h[2] + sy * h[5] + sz * h[8]
                dz = z + sx * h[3] + sy * h[6] + sz * h[9]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 <= kCutoff2
                    count = insert_candidate!(best, off, count,
                                              Candidate(r2, Int32(src), sx, sy, sz))
                end
            end
        end
    end
    return count
end

function inverse3x3(a)
    det = a[1] * (a[5] * a[9] - a[6] * a[8]) -
          a[2] * (a[4] * a[9] - a[6] * a[7]) +
          a[3] * (a[4] * a[8] - a[5] * a[7])
    (!isfinite(det) || abs(det) < 1.0e-14) && error("cell is singular or numerically degenerate")
    q = 1.0 / det
    return ((a[5] * a[9] - a[6] * a[8]) * q, (a[3] * a[8] - a[2] * a[9]) * q,
            (a[2] * a[6] - a[3] * a[5]) * q, (a[6] * a[7] - a[4] * a[9]) * q,
            (a[1] * a[9] - a[3] * a[7]) * q, (a[3] * a[4] - a[1] * a[6]) * q,
            (a[4] * a[8] - a[5] * a[7]) * q, (a[2] * a[7] - a[1] * a[8]) * q,
            (a[1] * a[5] - a[2] * a[4]) * q)
end

function cell_inverses(cells::Tensor)
    result = similar(cells.f64)
    for g in 0:(Int(cells.shape[1]) - 1)
        iv = inverse3x3(ntuple(k -> cells.f64[9g + k], 9))
        for k in 1:9
            result[9g + k] = iv[k]
        end
    end
    return result
end

function topology_hash(edges)  # edges: (src, dst, sx, sy, sz) tuples
    hash = UInt64(1469598103934665603)
    for edge in edges, v in edge
        value = v % UInt32
        for index in 0:3
            hash ⊻= (value >> (8 * index)) & 0xff
            hash *= UInt64(1099511628211)
        end
    end
    return hash
end

# ---------------------------------------------------------------------------
# Synthetic production workload (mace_pipeline.hpp, namespace production)

mutable struct LCG
    state::UInt64
    LCG(seed::UInt64) = (r = new(seed); advance!(r); advance!(r); r)
end
advance!(r::LCG) = (r.state = r.state * 0x5851f42d4c957f2d + 0x14057b7ef767814f)
unit!(r::LCG) = (advance!(r); Float64(r.state >> 11) / 9007199254740992.0)

mutable struct Structure
    fractional::Vector{Float64}
    atoms::Int
    side::Float64
end

function sample_fractional(atoms, min_separation, seed::UInt64)
    random = LCG(seed)
    min_squared = min_separation * min_separation
    result = Float64[]
    for _ in 1:atoms
        accepted = false
        attempt = 0
        while attempt < 100000 && !accepted
            x = unit!(random); y = unit!(random); z = unit!(random)
            accepted = true
            for i in 1:3:length(result)
                dx = x - result[i]; dy = y - result[i + 1]; dz = z - result[i + 2]
                dx -= round(dx, RoundNearestTiesAway)
                dy -= round(dy, RoundNearestTiesAway)
                dz -= round(dz, RoundNearestTiesAway)
                if dx * dx + dy * dy + dz * dz < min_squared
                    accepted = false
                    break
                end
            end
            accepted && push!(result, x, y, z)
            attempt += 1
        end
        accepted || error("production workload: could not place atoms at the requested minimum separation")
    end
    return result
end

# neighbors(): shared host reference over one cubic periodic structure
function neighbors(s::Structure, slots::Vector{Candidate}, counts::Vector{Int32})
    positions = s.fractional .* s.side
    cell = (s.side, 0.0, 0.0, 0.0, s.side, 0.0, 0.0, 0.0, s.side)
    inv = inverse3x3(cell)
    total = 0
    for dst in 0:(s.atoms - 1)
        c = search_atom!(slots, dst * kMaxNeighbors, positions, cell, inv, true, true, true,
                         0, s.atoms, dst)
        counts[dst + 1] = c
        total += c
    end
    return total
end

const scratch_slots = Candidate[]
const scratch_counts = Int32[]
function degree(s::Structure)
    resize!(scratch_slots, s.atoms * kMaxNeighbors); resize!(scratch_counts, s.atoms)
    return neighbors(s, scratch_slots, scratch_counts)
end

function fit_uniform_side(structures, target, low, high)
    total(side) = sum(s -> (s.side = side; degree(s)), structures)
    total(low) <= target && return low
    total(high) > target && error("production workload: edge target unreachable within the cell range")
    for _ in 1:60
        middle = 0.5 * (low + high)
        if total(middle) > target
            low = middle
        else
            high = middle
        end
    end
    total(high)
    return high
end

function take_step(s::Structure, limit)
    base = degree(s)
    high = s.side
    low = s.side * 0.75
    probe = Structure(s.fractional, s.atoms, low)
    degree(probe) <= base && return 0
    for _ in 1:60
        middle = 0.5 * (low + high)
        probe.side = middle
        if degree(probe) > base
            low = middle
        else
            high = middle
        end
    end
    probe.side = low
    gained = degree(probe) - base
    gained > limit && return 0
    s.side = low
    return gained
end

function cycle_rows(base::Tensor, rows)
    (isempty(base.shape) || base.shape[1] == 0) && error("production workload: cannot cycle an empty tensor")
    base_rows = Int(base.shape[1])
    width = tsize(base) ÷ base_rows
    shape = copy(base.shape); shape[1] = rows
    src = isempty(base.f64) ? base.u64 : base.f64
    out = similar(src, rows * width)
    for row in 0:(rows - 1)
        copyto!(out, row * width + 1, src, (row % base_rows) * width + 1, width)
    end
    return isempty(base.f64) ? Tensor(shape, Float64[], out) : Tensor(shape, out, UInt64[])
end

function generate(base::Fixture; graphs = 128, nodes = 2726, edges = 45974)
    atoms = fill(nodes ÷ graphs, graphs)
    for g in 1:(nodes % graphs)
        atoms[g] += 1
    end
    average_degree = Float64(edges) / Float64(nodes)
    sphere = 4.0 / 3.0 * 3.14159265358979323846 * kCutoff * kCutoff * kCutoff
    mean_atoms = Float64(nodes) / Float64(graphs)
    estimate = ccall(:cbrt, Float64, (Float64,), sphere * mean_atoms / average_degree)  # glibc cbrt

    structures = [Structure(sample_fractional(atoms[g], 1.2 / estimate,
                                              0x9e3779b97f4a7c15 * UInt64(g)), atoms[g], estimate)
                  for g in 1:graphs]
    fit_uniform_side(structures, edges, 0.25 * estimate, 4.0 * estimate)
    total = sum(degree, structures)
    round_ = 0
    while round_ < 8 && total < edges
        g = 1
        while g <= graphs && total < edges
            total += take_step(structures[g], edges - total)
            g += 1
        end
        round_ += 1
    end

    tensors = Dict{String,Tensor}()
    skip = ("positions", "cells", "pbc", "graph_ptr", "node_batch", "graph_attr",
            "raw_x", "edge_index", "edge_shifts", "edge_attr_raw")
    for (name, t) in base.tensors
        (startswith(name, "expected_") || name in skip) && continue
        tensors[name] = t
    end
    positions = Float64[]; cells = zeros(9graphs); graph_ptr = UInt64[0]; node_batch = UInt64[]
    edge_index = UInt64[]; edge_shifts = Float64[]
    global_edges = NTuple{5,Int32}[]
    base_atom = 0
    for g in 0:(graphs - 1)
        s = structures[g + 1]
        side = s.side
        cells[9g + 1] = side; cells[9g + 5] = side; cells[9g + 9] = side
        append!(positions, s.fractional .* side)
        append!(node_batch, fill(UInt64(g), s.atoms))
        slots = Vector{Candidate}(undef, s.atoms * kMaxNeighbors)
        counts = Vector{Int32}(undef, s.atoms)
        neighbors(s, slots, counts)
        for dst in 0:(s.atoms - 1), j in 1:counts[dst + 1]  # flatten()
            c = slots[dst * kMaxNeighbors + j]
            push!(edge_index, UInt64(base_atom + c.src), UInt64(base_atom + dst))
            push!(edge_shifts, c.sx * side, c.sy * side, c.sz * side)
            push!(global_edges, (Int32(base_atom) + c.src, Int32(base_atom + dst), c.sx, c.sy, c.sz))
        end
        base_atom += s.atoms
        push!(graph_ptr, UInt64(base_atom))
    end
    nedges = length(edge_index) ÷ 2
    U(x...) = UInt64[x...]
    tensors["positions"] = Tensor(U(nodes, 3), positions, UInt64[])
    tensors["cells"] = Tensor(U(graphs, 3, 3), cells, UInt64[])
    tensors["pbc"] = Tensor(U(graphs, 3), Float64[], fill(UInt64(1), 3graphs))
    tensors["graph_ptr"] = Tensor(U(graphs + 1), Float64[], graph_ptr)
    tensors["node_batch"] = Tensor(U(nodes), Float64[], node_batch)
    tensors["edge_index"] = Tensor(U(nedges, 2), Float64[], edge_index)
    tensors["edge_shifts"] = Tensor(U(nedges, 3), edge_shifts, UInt64[])
    tensors["raw_x"] = cycle_rows(at(base, "raw_x"), nodes)
    tensors["graph_attr"] = cycle_rows(at(base, "graph_attr"), graphs)
    fixture = Fixture(max(base.version, UInt32(2)), tensors)
    return (fixture = fixture, graphs = graphs, nodes = nodes, edges = nedges,
            requested_edges = edges, topology_hash = topology_hash(global_edges))
end

# ---------------------------------------------------------------------------
# Device kernels (main.cu). i is the 1-based work item.

@inline h9(a, base) = @inbounds ntuple(k -> a[base + k], Val(9))

@inline function nlist_kernel(i, graph_ptr, node_batch, positions, cells, inverses, pbc, slots, counts)
    @inbounds begin
        dst = i - 1
        graph = Int(node_batch[i])
        h = h9(cells, 9graph)
        iv = h9(inverses, 9graph)
        counts[i] = search_atom!(slots, dst * kMaxNeighbors, positions, h, iv,
                                 pbc[3graph + 1] != 0, pbc[3graph + 2] != 0, pbc[3graph + 3] != 0,
                                 Int(graph_ptr[graph + 1]), Int(graph_ptr[graph + 2]), dst)
    end
    return nothing
end

# Exclusive scan of the neighbor counts (CUDA: hierarchical block scan):
# block totals, then every offset sums the earlier totals and its own block's
# prefix. Exact integer sums, so the result is identical.
@inline function block_total_kernel(b, counts, nodes, totals)
    @inbounds begin
        s = 0
        for k in ((b - 1) * kScanBlock + 1):min(b * kScanBlock, nodes)
            s += Int(counts[k])
        end
        totals[b] = s
    end
    return nothing
end

@inline function offsets_kernel(i, counts, totals, offsets)
    @inbounds begin
        before = i - 1
        full = before ÷ kScanBlock
        s = 0
        for b in 1:full
            s += totals[b]
        end
        for k in (full * kScanBlock + 1):before
            s += Int(counts[k])
        end
        offsets[i] = s
    end
    return nothing
end

@inline function flatten_kernel(i, node_batch, cells, counts, offsets, slots, edges, shifts)
    @inbounds begin
        dst = i - 1
        h = h9(cells, 9 * Int(node_batch[i]))
        for j in 0:(counts[i] - 1)
            c = slots[dst * kMaxNeighbors + j + 1]
            e = offsets[i] + j
            edges[2e + 1] = c.src
            edges[2e + 2] = dst
            shifts[3e + 1] = c.sx * h[1] + c.sy * h[4] + c.sz * h[7]
            shifts[3e + 2] = c.sx * h[2] + c.sy * h[5] + c.sz * h[8]
            shifts[3e + 3] = c.sx * h[3] + c.sy * h[6] + c.sz * h[9]
        end
    end
    return nothing
end

@inline function convert_kernel(i, input, output)
    @inbounds output[i] = Float32(input[i])
    return nothing
end

@inline function one_hot_kernel(i, raw, output)
    @inbounds begin
        n = (i - 1) ÷ kSpecies
        output[i] = (i - 1) % kSpecies == unsafe_trunc(Int, round(raw[n + 1])) - 1 ? 1.0f0 : 0.0f0
    end
    return nothing
end

@inline function embedding_gather_kernel(i, species, matrix, output)
    @inbounds begin
        n, c = divrem(i - 1, kChannels)
        output[i] = matrix[Int(species[n + 1]) * kChannels + c + 1]
    end
    return nothing
end

@inline function edge_kernel(i, positions, edges, shifts, bessel, constants, attributes, features)
    @inbounds begin
        e = i - 1
        sender = edges[2e + 1]; receiver = edges[2e + 2]
        v1 = positions[3receiver + 1] - positions[3sender + 1] + shifts[3e + 1]
        v2 = positions[3receiver + 2] - positions[3sender + 2] + shifts[3e + 2]
        v3 = positions[3receiver + 3] - positions[3sender + 3] + shifts[3e + 3]
        r2 = muladd(v3, v3, muladd(v2, v2, v1 * v1))
        r = sqrt(r2)
        attributes[5e + 1] = r
        attributes[5e + 2] = 1.0f0
        attributes[5e + 3] = sqrt(3.0f0) * v1 / r
        attributes[5e + 4] = sqrt(3.0f0) * v2 / r
        attributes[5e + 5] = sqrt(3.0f0) * v3 / r
        p = constants[3]; rmax = constants[2]
        q = r / rmax
        qp = q^p
        qp1 = qp * q
        qp2 = qp1 * q
        cutoff = r < rmax ?
            1.0f0 - ((p + 1.0f0) * (p + 2.0f0) / 2.0f0) * qp + p * (p + 2.0f0) * qp1 -
            (p * (p + 1.0f0) / 2.0f0) * qp2 : 0.0f0
        pre = constants[1]
        for k in 1:6
            features[6e + k] = pre * sin(bessel[k] * r) / r * cutoff
        end
    end
    return nothing
end

@inline function condition_kernel(i, scalar, batch, graph, weight, bias, result)
    @inbounds begin
        n, out = divrem(i - 1, kChannels)
        sum = bias[out + 1]
        for in in 0:(kChannels - 1)
            sum = muladd(scalar[n * kChannels + in + 1], weight[in * kChannels + out + 1], sum)
        end
        result[i] = muladd(graph[Int(batch[n + 1]) + 1], weight[kChannels * kChannels + out + 1], sum)
    end
    return nothing
end

@inline function combine_kernel(i, scalar, equivariant, input, width)
    @inbounds begin
        n, c = divrem(i - 1, width)
        input[i] = c < 128 ? scalar[n * 128 + c + 1] : equivariant[n * 384 + c - 128 + 1]
    end
    return nothing
end

@inline function fc_input_kernel(i, edge_features, down, edges, current)
    @inbounds begin
        e, c = divrem(i - 1, 262)
        if c < 6
            current[i] = edge_features[6e + c + 1]
        elseif c < 134
            current[i] = down[edges[2e + 1] * 128 + c - 6 + 1]
        else
            current[i] = down[edges[2e + 2] * 128 + c - 134 + 1]
        end
    end
    return nothing
end

@inline function silu_kernel(i, values)
    @inbounds begin
        x = values[i]
        values[i] = kSiluScaleF * x / (1.0f0 + exp(-x))
    end
    return nothing
end

@inline function tensor_product_value(layer, e, o, edges, up, attrs, weights)
    @inbounds begin
        xb = edges[2e + 1] * (layer == 0 ? 128 : 512)   # x = up + xb
        ab = 5e                                         # a = attrs + ab
        wb = e * (layer == 0 ? 384 : 768)               # w = weights + wb
        x(k) = up[xb + k + 1]
        a(k) = attrs[ab + k + 1]
        w(k) = weights[wb + k + 1]
        value = 0.0f0
        if o < 128
            value = x(o) * muladd(w(2o), a(0), w(2o + 1) * a(1)) / sqrt(2.0f0)
        elseif layer != 0 && o < 256
            c = o - 128
            dot = 0.0f0
            for m in 0:2
                dot = muladd(x(128 + 3c + m), a(2 + m), dot)
            end
            value = dot * w(256 + c) / sqrt(3.0f0)
        else
            base = layer == 0 ? 128 : 256
            if o >= base && o < base + 384
                c, m = divrem(o - base, 3)
                value = x(c) * a(2 + m) * w((layer == 0 ? 256 : 384) + c)
            elseif layer != 0 && o >= 640
                c, m = divrem(o - 640, 3)
                value = x(128 + 3c + m) * muladd(w(512 + 2c), a(0), w(513 + 2c) * a(1)) / sqrt(2.0f0)
            end
        end
    end
    return value
end

@inline function tensor_product_kernel(i, layer, edges, up, attrs, weights, messages, width)
    e, o = divrem(i - 1, width)
    @inbounds messages[i] = tensor_product_value(layer, e, o, edges, up, attrs, weights)
    return nothing
end

@inline function aggregate_kernel(i, offsets, messages, output, width)
    @inbounds begin
        n, c = divrem(i - 1, width)
        sum = 0.0f0
        for e in offsets[n + 1]:(offsets[n + 2] - 1)
            sum += messages[e * width + c + 1]
        end
        output[i] = sum
    end
    return nothing
end

@inline function tensor_product_aggregate_kernel(i, layer, edges, offsets, up, attrs, weights, output)
    @inbounds begin
        n, c = divrem(i - 1, kChannels)
        width = layer == 0 ? 512 : 1024
        input_width = layer == 0 ? 128 : 512
        wstride = layer == 0 ? 384 : 768
        vw = layer == 0 ? 256 : 384
        inv_root2 = 0.70710678118654752440f0
        inv_root3 = 0.57735026918962576451f0
        scalar = 0.0f0; contracted = 0.0f0
        v1 = 0.0f0; v2 = 0.0f0; v3 = 0.0f0
        c1 = 0.0f0; c2 = 0.0f0; c3 = 0.0f0
        for e in offsets[n + 1]:(offsets[n + 2] - 1)
            xb = edges[2e + 1] * input_width
            ab = 5e
            wb = e * wstride
            xc = up[xb + c + 1]
            a0 = attrs[ab + 1]; a1 = attrs[ab + 2]
            a2 = attrs[ab + 3]; a3 = attrs[ab + 4]; a4 = attrs[ab + 5]
            scalar = muladd(xc * muladd(weights[wb + 2c + 1], a0, weights[wb + 2c + 2] * a1), inv_root2, scalar)
            vector_scale = xc * weights[wb + vw + c + 1]
            v1 = muladd(vector_scale, a2, v1)
            v2 = muladd(vector_scale, a3, v2)
            v3 = muladd(vector_scale, a4, v3)
            if layer != 0
                y1 = up[xb + 128 + 3c + 1]; y2 = up[xb + 128 + 3c + 2]; y3 = up[xb + 128 + 3c + 3]
                dot = muladd(y3, a4, muladd(y2, a3, y1 * a2))
                contracted = muladd(dot * weights[wb + 256 + c + 1], inv_root3, contracted)
                carry_scale = muladd(weights[wb + 512 + 2c + 1], a0, weights[wb + 513 + 2c + 1] * a1) * inv_root2
                c1 = muladd(y1, carry_scale, c1)
                c2 = muladd(y2, carry_scale, c2)
                c3 = muladd(y3, carry_scale, c3)
            end
        end
        ob = n * width
        output[ob + c + 1] = scalar
        vector_out = layer == 0 ? 128 + 3c : 256 + 3c
        output[ob + vector_out + 1] = v1
        output[ob + vector_out + 2] = v2
        output[ob + vector_out + 3] = v3
        if layer != 0
            output[ob + 128 + c + 1] = contracted
            output[ob + 640 + 3c + 1] = c1
            output[ob + 640 + 3c + 2] = c2
            output[ob + 640 + 3c + 3] = c3
        end
    end
    return nothing
end

@inline function scale_kernel(i, values, constants)
    @inbounds values[i] /= constants[4]
    return nothing
end

@inline function reshape_source(i)
    n, c4 = divrem(i - 1, 512)
    c, m = divrem(c4, 4)
    return m == 0 ? n * 512 + c : n * 512 + 128 + 3c + m - 1
end

@inline function reshape_kernel(i, post, output)
    @inbounds output[i] = post[reshape_source(i) + 1]
    return nothing
end

@inline function scale_reshape_kernel(i, post, output, divisor)
    @inbounds output[i] = post[reshape_source(i) + 1] / divisor
    return nothing
end

@inline function sym_kernel(i, vectors, input, node_species, sw1, sw2, su1, su2, vw1, vw2, vu1, vu2, output)
    @inbounds begin
        width = vectors ? 512 : 128
        n, c = divrem(i - 1, kChannels)
        species = Int(node_species[n + 1])
        xb = (n * kChannels + c) * 4
        @nexprs 4 a -> x_a = input[xb + a]
        w1 = sw1[species * 128 + c + 1]
        w20 = sw2[(species * 2) * 128 + c + 1]
        w21 = sw2[(species * 2 + 1) * 128 + c + 1]
        scalar = 0.0f0
        @nexprs 4 a -> (scalar = muladd(su1[a] * w1, x_a, scalar))
        @nexprs 4 a -> @nexprs 4 b -> begin
            product = x_a * x_b
            scalar = muladd(su2[((a - 1) * 4 + b - 1) * 2 + 1] * w20, product, scalar)
            scalar = muladd(su2[((a - 1) * 4 + b - 1) * 2 + 2] * w21, product, scalar)
        end
        output[n * width + c + 1] = scalar
        if vectors
            vw1c = vw1[species * 128 + c + 1]
            vw20 = vw2[(species * 2) * 128 + c + 1]
            vw21 = vw2[(species * 2 + 1) * 128 + c + 1]
            for m in 0:2
                value = 0.0f0
                @nexprs 4 a -> (value = muladd(vu1[m * 4 + a] * vw1c, x_a, value))
                @nexprs 4 a -> @nexprs 4 b -> begin
                    product = x_a * x_b
                    value = muladd(vu2[((m * 4 + a - 1) * 4 + b - 1) * 2 + 1] * vw20, product, value)
                    value = muladd(vu2[((m * 4 + a - 1) * 4 + b - 1) * 2 + 2] * vw21, product, value)
                end
                output[n * width + 128 + 3c + m + 1] = value
            end
        end
    end
    return nothing
end

@inline function add_kernel(i, left, right)
    @inbounds left[i] += right[i]
    return nothing
end

@inline function split_condition_kernel(i, sized, batch, graph, weight, bias, scalar, equivariant)
    @inbounds begin
        n, out = divrem(i - 1, kChannels)
        sum = bias[out + 1]
        for in in 0:(kChannels - 1)
            sum = muladd(sized[n * 512 + in + 1], weight[in * kChannels + out + 1], sum)
        end
        scalar[i] = muladd(graph[Int(batch[n + 1]) + 1], weight[kChannels * kChannels + out + 1], sum)
        for m in 1:3
            equivariant[n * 384 + 3out + m] = sized[n * 512 + 128 + 3out + m]
        end
    end
    return nothing
end

# GEMM replacing cublasSgemm(N, N, out, rows, in, 1, W, ldA=out, X, ldB=in, 0,
# Y, ldC=out), i.e. row-major Y[rows, out] = X[rows, in] * W[in, out]. No
# shared-memory tiling: each work item computes a TM x TN register block, W
# rows are read as float4 and X as KU-wide vectors along k (KU = 2 when K is
# even, else 1). A warp covers CBS column blocks x 32/CBS row blocks.
# Sweep on the edge MLP shapes: TM=8, KU=2, CBS=8 was best (16/4 tiles and
# float4 X loads were slower).
const TM = 8
const TN = 8
const F4 = NTuple{4,VecElement{Float32}}

for KU in (1, 2)
    fname = Symbol(:matmul_kernel_, KU)
    @eval @inline function $fname(i, xv, w4, y, rows::Int32, K::Int32, N::Int32, NB::Int32, CBS::Int32)
        @inbounds begin
            g, lane = divrem((i - 1) % Int32, Int32(32))
            gr, gc = divrem(g, NB ÷ CBS)
            rbl, cbl = divrem(lane, CBS)
            rb = gr * (Int32(32) ÷ CBS) + rbl
            cb = gc * CBS + cbl
            r0 = rb * Int32(TM)
            c0 = cb * Int32(TN)
            N4 = N >> 2
            KV = K ÷ Int32($KU)
            @nexprs 8 a -> (xo_a = min(r0 + Int32(a - 1), rows - Int32(1)) * KV + Int32(1))
            @nexprs 8 a -> @nexprs 8 b -> (acc_a_b = 0.0f0)
            wo = cb * Int32(2) + Int32(1)
            for kk in Int32(0):(KV - Int32(1))
                @nexprs 8 a -> (xv_a = xv[xo_a + kk])
                @nexprs $KU u -> begin
                    p = w4[wo]; q = w4[wo + Int32(1)]
                    wo += N4
                    wv_1 = p[1].value; wv_2 = p[2].value; wv_3 = p[3].value; wv_4 = p[4].value
                    wv_5 = q[1].value; wv_6 = q[2].value; wv_7 = q[3].value; wv_8 = q[4].value
                    $(KU == 1 ? :(@nexprs 8 a -> (xs_a = xv_a)) : :(@nexprs 8 a -> (xs_a = xv_a[u].value)))
                    @nexprs 8 a -> @nexprs 8 b -> (acc_a_b = muladd(xs_a, wv_b, acc_a_b))
                end
            end
            @nexprs 8 a -> begin
                if r0 + Int32(a - 1) < rows
                    yo = (r0 + Int32(a - 1)) * N + c0
                    @nexprs 8 b -> (y[yo + Int32(b)] = acc_a_b)
                end
            end
        end
        return nothing
    end
end

# Fallback for output widths that are not a multiple of TN (unused by the fixture).
@inline function matmul_simple_kernel(i, x, w, y, K, N)
    @inbounds begin
        row, out = divrem(i - 1, N)
        sum = 0.0f0
        for k in 0:(K - 1)
            sum = muladd(x[row * K + k + 1], w[k * N + out + 1], sum)
        end
        y[i] = sum
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Pipeline

const DF32 = typeof(JACC.array(Float32[0]))
const DF64 = typeof(JACC.array(Float64[0]))
const DU64 = typeof(JACC.array(UInt64[0]))
const DI64 = typeof(JACC.array(Int64[0]))
const DI32 = typeof(JACC.array(Int32[0]))
const DU8 = typeof(JACC.array(UInt8[0]))
const DCand = typeof(JACC.array([Candidate(0.0, 0, 0, 0, 0)]))

launch(n, f, args...; threads = 256) =
    n > 0 && JACC.parallel_for(range = n, f = f, args = args, sync = false,
                               threads = threads, shmem_size = 0)

struct Pipeline
    host::Fixture
    f32::Dict{String,DF32}
    f64::Dict{String,DF64}
    u64::Dict{String,DU64}
    nodes::Int
    edges::Int
    node_attrs::DF32; embedded::DF32; edge_attrs::DF32; edge_features::DF32
    scalar::DF32; equivariant::DF32; input::DF32; up::DF32; down::DF32; skip::DF32
    fc_a::DF32; fc_b::DF32; messages::DF32; aggregate::DF32; post::DF32
    reshaped::DF32; sym::DF32; product::DF32; sized::DF32
    generated_shifts::DF32
    inverses::DF64
    generated_shifts_f64::DF64
    candidates::DCand
    neighbor_counts::DI32
    node_species::DU8
    neighbor_offsets::DI64
    scan_totals::DI64
    generated_edges::DI64
end

function Pipeline(fixture::Fixture)
    fixture.version < 2 && error("JACC combined pipeline requires MACEPIPE1 version 2")
    f32 = Dict{String,DF32}(); f64 = Dict{String,DF64}(); u64 = Dict{String,DU64}()
    for (name, t) in fixture.tensors
        startswith(name, "expected_") && name != "expected_node_attributes" && continue
        name in ("edge_index", "edge_shifts", "edge_attr_raw") && continue  # validation-only
        if !isempty(t.f64)
            f32[name] = JACC.array(Float32.(t.f64))
            name in ("positions", "cells") && (f64[name] = JACC.array(t.f64))
        else
            u64[name] = JACC.array(t.u64)
        end
    end
    nodes = Int(at(fixture, "positions").shape[1])
    edges = Int(at(fixture, "edge_index").shape[1])
    z(n) = JACC.zeros(Float32, n)
    species = Vector{UInt8}(undef, nodes)
    raw_x = at(fixture, "raw_x")
    for n in 1:nodes
        value = round(Int, raw_x.f64[n], RoundNearestTiesAway)  # std::lround
        (value < 1 || value > kSpecies) && error("atomic number outside [1,118]")
        species[n] = UInt8(value - 1)
    end
    nblocks = cld(nodes, kScanBlock)
    return Pipeline(fixture, f32, f64, u64, nodes, edges,
        z(nodes * 118), z(nodes * 128), z(edges * 5), z(edges * 6),
        z(nodes * 128), z(nodes * 384), z(nodes * 512), z(nodes * 512), z(nodes * 128), z(nodes * 512),
        z(edges * 768), z(edges * 768), z(edges * 1024), z(nodes * 1024), z(nodes * 512),
        z(nodes * 512), z(nodes * 512), z(nodes * 512), z(nodes * 512),
        z(edges * 3),
        JACC.array(cell_inverses(at(fixture, "cells"))),
        JACC.zeros(Float64, edges * 3),
        JACC.array(fill(Candidate(0.0, 0, 0, 0, 0), nodes * kMaxNeighbors)),
        JACC.zeros(Int32, nodes),
        JACC.array(species),
        JACC.zeros(Int64, nodes + 1),
        JACC.zeros(Int64, nblocks),
        JACC.zeros(Int64, edges * 2))
end

function reconstruct_neighbors(p::Pipeline)
    # One work item per destination atom (CUDA: one 64-thread block with a
    # shared candidate pool); 64-item blocks spread the atoms over the SMs.
    launch(p.nodes, nlist_kernel, p.u64["graph_ptr"], p.u64["node_batch"], p.f64["positions"],
           p.f64["cells"], p.inverses, p.u64["pbc"], p.candidates, p.neighbor_counts; threads = 64)
    launch(length(p.scan_totals), block_total_kernel, p.neighbor_counts, p.nodes, p.scan_totals)
    launch(p.nodes + 1, offsets_kernel, p.neighbor_counts, p.scan_totals, p.neighbor_offsets)
    launch(p.nodes, flatten_kernel, p.u64["node_batch"], p.f64["cells"], p.neighbor_counts,
           p.neighbor_offsets, p.candidates, p.generated_edges, p.generated_shifts_f64)
    launch(p.edges * 3, convert_kernel, p.generated_shifts_f64, p.generated_shifts)
end

# Edge records (src, dst, sx, sy, sz) in the order flatten_kernel stores them.
function stored_topology(p::Pipeline)
    slots = Array(p.candidates)
    counts = Array(p.neighbor_counts)
    result = NTuple{5,Int32}[]
    for dst in 0:(p.nodes - 1), j in 1:counts[dst + 1]
        c = slots[dst * kMaxNeighbors + j]
        push!(result, (c.src, Int32(dst), c.sx, c.sy, c.sz))
    end
    length(result) == p.edges || error("candidate slot counts disagree with edge total")
    return result
end

function validate_topology(p::Pipeline)
    edges = p.edges
    total = Array(p.neighbor_offsets)[p.nodes + 1]
    total == edges || error("generated edge count mismatch: got $total, expected $edges")
    got_edges = Array(p.generated_edges)
    got_shifts = Array(p.generated_shifts_f64)
    wanted_edges = at(p.host, "edge_index").u64
    wanted_shifts = at(p.host, "edge_shifts").f64
    remap = fill(edges, edges)
    used = falses(edges)
    for g in 0:(edges - 1)
        for c in 0:(edges - 1)
            (used[c + 1] || got_edges[2g + 1] != wanted_edges[2c + 1] ||
             got_edges[2g + 2] != wanted_edges[2c + 2]) && continue
            same = all(m -> abs(got_shifts[3g + m] - wanted_shifts[3c + m]) <= 1.0e-12, 1:3)
            if same
                remap[g + 1] = c
                used[c + 1] = true
                break
            end
        end
        if remap[g + 1] == edges
            closest = Inf
            for c in 0:(edges - 1)
                (got_edges[2g + 1] != wanted_edges[2c + 1] ||
                 got_edges[2g + 2] != wanted_edges[2c + 2]) && continue
                difference = maximum(m -> abs(got_shifts[3g + m] - wanted_shifts[3c + m]), 1:3)
                closest = min(closest, difference)
            end
            error("generated topology/shift validation failed at edge $g (closest shift difference " *
                  @sprintf("%f", closest) * ")")
        end
    end
    stored = stored_topology(p)
    canonical = similar(stored)
    for g in 1:edges
        canonical[remap[g] + 1] = stored[g]
    end
    return (remap = remap, canonical_hash = topology_hash(canonical))
end

function matmul(p::Pipeline, x::DF32, name::String, y::DF32, rows::Int)
    m = at(p.host, name)
    K = Int(m.shape[1]); N = Int(m.shape[2])
    (rows > typemax(Int32) || rows * max(K, N) > typemax(Int32)) && error("GEMM $name exceeds the index type")
    w = p.f32[name]
    if N % TN == 0
        NB = N ÷ TN
        CBS = NB % 8 == 0 ? 8 : NB % 4 == 0 ? 4 : NB % 2 == 0 ? 2 : 1
        groups = cld(cld(rows, TM), 32 ÷ CBS) * (NB ÷ CBS)
        if K % 2 == 0
            launch(groups * 32, matmul_kernel_2, reinterpret(NTuple{2,VecElement{Float32}}, x),
                   reinterpret(F4, w), y, Int32(rows), Int32(K), Int32(N), Int32(NB), Int32(CBS))
        else
            launch(groups * 32, matmul_kernel_1, x, reinterpret(F4, w), y,
                   Int32(rows), Int32(K), Int32(N), Int32(NB), Int32(CBS))
        end
    else
        launch(rows * N, matmul_simple_kernel, x, w, y, K, N)
    end
end

mutable struct Validation
    fixture::Fixture
    edge_remap::Vector{Int}
    atol::Float64
    rtol::Float64
    pass::Bool
    checkpoints::Int
    max_abs::Float64
    max_rel::Float64
end
Validation(f, remap) = Validation(f, remap, 2.0e-4, 2.0e-3, true, 0, 0.0, 0.0)

function check(v::Validation, name::String, device::DF32, count::Int)
    fp32 = Vector{Float32}(undef, count)
    copyto!(fp32, 1, device, 1, count)
    value = Float64.(fp32)
    stored = at(v.fixture, "expected_" * name).f64
    edge_rows = name == "edge_attributes" || name == "edge_features" ||
                (length(name) > 3 && (endswith(name, "_fc") || endswith(name, "_tp")))
    expected = stored
    if edge_rows
        E = length(v.edge_remap)
        width = count ÷ E
        expected = Vector{Float64}(undef, count)
        for e in 0:(E - 1)
            copyto!(expected, e * width + 1, stored, v.edge_remap[e + 1] * width + 1, width)
        end
    end
    mismatches, max_abs, max_rel = compare(value, expected, v.atol, v.rtol)
    v.pass = v.pass && mismatches == 0
    v.max_abs = v.max_abs < max_abs ? max_abs : v.max_abs
    v.max_rel = v.max_rel < max_rel ? max_rel : v.max_rel
    v.checkpoints += 1
    mismatches != 0 && @printf("Checkpoint %s: FAIL (mismatches=%d, max_abs=%e)\n", name, mismatches, max_abs)
end

checkpoint(v, name, b, count) = v === nothing || check(v, name, b, count)

function run!(p::Pipeline, validation::Union{Nothing,Validation} = nothing)
    nodes = p.nodes; edges = p.edges; host = p.host
    if validation !== nothing
        launch(nodes * 118, one_hot_kernel, p.f32["raw_x"], p.node_attrs)
        checkpoint(validation, "node_attributes", p.node_attrs, nodes * 118)
        matmul(p, p.node_attrs, "node_embedding", p.embedded, nodes)
    else
        launch(nodes * 128, embedding_gather_kernel, p.node_species, p.f32["node_embedding"], p.embedded)
    end
    checkpoint(validation, "node_embedding", p.embedded, nodes * 128)

    launch(edges, edge_kernel, p.f32["positions"], p.generated_edges, p.generated_shifts,
           p.f32["bessel_weights"], p.f32["radial_constants"], p.edge_attrs, p.edge_features)
    checkpoint(validation, "edge_attributes", p.edge_attrs, edges * 5)
    checkpoint(validation, "edge_features", p.edge_features, edges * 6)

    launch(nodes * 128, condition_kernel, p.embedded, p.u64["node_batch"], p.f32["graph_attr"],
           p.f32["condition_weight"], p.f32["condition_bias"], p.scalar)

    for layer in 0:3
        prefix = "layer$(layer)_"
        width = layer != 0 ? 512 : 128
        launch(nodes * width, combine_kernel, p.scalar, p.equivariant, p.input, width)
        checkpoint(validation, prefix * "input", p.input, nodes * width)
        matmul(p, p.input, prefix * "linear_up", p.up, nodes)
        matmul(p, p.input, prefix * "linear_down", p.down, nodes)
        matmul(p, p.input, prefix * "linear_skip", p.skip, nodes)
        checkpoint(validation, prefix * "up", p.up, nodes * Int(at(host, prefix * "linear_up").shape[2]))
        checkpoint(validation, prefix * "down", p.down, nodes * 128)
        checkpoint(validation, prefix * "skip", p.skip, nodes * Int(at(host, prefix * "linear_skip").shape[2]))

        launch(edges * 262, fc_input_kernel, p.edge_features, p.down, p.generated_edges, p.fc_a)
        current = p.fc_a
        next = p.fc_b
        current_width = 262
        for stage in 0:3
            name = prefix * "fc$(stage)"
            next_width = Int(at(host, name).shape[2])
            matmul(p, current, name, next, edges)
            stage < 3 && launch(edges * next_width, silu_kernel, next)
            current, next = next, current
            current_width = next_width
        end
        validation === nothing || check(validation, prefix * "fc", current, edges * current_width)
        tp_width = layer == 0 ? 512 : 1024

        if validation !== nothing
            launch(edges * tp_width, tensor_product_kernel, layer, p.generated_edges, p.up,
                   p.edge_attrs, current, p.messages, tp_width)
            checkpoint(validation, prefix * "tp", p.messages, edges * tp_width)
            launch(nodes * tp_width, aggregate_kernel, p.neighbor_offsets, p.messages, p.aggregate, tp_width)
        else
            launch(nodes * kChannels, tensor_product_aggregate_kernel, layer, p.generated_edges,
                   p.neighbor_offsets, p.up, p.edge_attrs, current, p.aggregate)
        end
        checkpoint(validation, prefix * "aggregate", p.aggregate, nodes * tp_width)

        matmul(p, p.aggregate, prefix * "linear_post", p.post, nodes)
        checkpoint(validation, prefix * "post", p.post, nodes * 512)

        if validation !== nothing
            launch(nodes * 512, scale_kernel, p.post, p.f32["radial_constants"])
            launch(nodes * 512, reshape_kernel, p.post, p.reshaped)
        else
            divisor = Float32(at(host, "radial_constants").f64[4])
            launch(nodes * 512, scale_reshape_kernel, p.post, p.reshaped, divisor)
        end
        checkpoint(validation, prefix * "reshape", p.reshaped, nodes * 512)
        vectors = layer < 3

        # layer 3 has no vector weights: pass the scalar ones as unused placeholders
        vp = vectors ? prefix * "vector_" : prefix * "scalar_"
        launch(nodes * kChannels, sym_kernel, vectors, p.reshaped, p.node_species,
               p.f32[prefix * "scalar_w1"], p.f32[prefix * "scalar_w2"],
               p.f32[prefix * "scalar_u1"], p.f32[prefix * "scalar_u2"],
               p.f32[vp * "w1"], p.f32[vp * "w2"], p.f32[vp * "u1"], p.f32[vp * "u2"], p.sym)
        checkpoint(validation, prefix * "sym", p.sym, nodes * (vectors ? 512 : 128))

        matmul(p, p.sym, prefix * "linear_product", p.product, nodes)
        product_width = Int(at(host, prefix * "linear_product").shape[2])
        checkpoint(validation, prefix * "prod_linear", p.product, nodes * product_width)
        launch(nodes * product_width, add_kernel, p.product, p.skip)
        checkpoint(validation, prefix * "product", p.product, nodes * product_width)
        matmul(p, p.product, prefix * "linear_sizing", p.sized, nodes)
        sized_width = Int(at(host, prefix * "linear_sizing").shape[2])
        checkpoint(validation, prefix * "sizing", p.sized, nodes * sized_width)
        if layer < 3
            launch(nodes * kChannels, split_condition_kernel, p.sized, p.u64["node_batch"],
                   p.f32["graph_attr"], p.f32["condition_weight"], p.f32["condition_bias"],
                   p.scalar, p.equivariant)
        end
    end
end

function parse_count(text, name, positive)
    value = tryparse(Int, text)
    (value === nothing || value < (positive ? 1 : 0) || value > typemax(Int32)) && error("invalid " * name)
    return value
end

measure(f, repeat) = elapsed_ns(() -> for _ in 1:repeat; f(); end) / 1.0e6 / repeat

function main(args)
    fixture_path = ""
    warmup = 1; repeat = 3
    i = 1
    function value()
        i += 1
        i > length(args) && error("missing option value")
        return args[i]
    end
    while i <= length(args)
        argument = args[i]
        if argument == "--fixture"
            fixture_path = value()
        elseif argument == "--warmup"
            warmup = parse_count(value(), "--warmup", false)
        elseif argument == "--repeat"
            repeat = parse_count(value(), "--repeat", true)
        elseif argument == "--help" || argument == "-h"
            println("Usage: main.jl --fixture FILE [--warmup N] [--repeat N]")
            return 0
        else
            error("unknown option: " * argument)
        end
        i += 1
    end
    isempty(fixture_path) && error("--fixture is required")
    fixture = read_fixture(fixture_path)
    pipeline = Pipeline(fixture)
    print("MACE combined convolution pipeline\n",
          "Backend: JACC (", JACC.backend, ")\n",  # JACC exposes no device name
          "Precision: FP32 (MACE), FP64 (neighbor geometry)\nNodes: ", pipeline.nodes,
          "\nEdges: ", pipeline.edges,
          "\nLayers: 4\nFinal shape: [", pipeline.nodes, ",128]\n")
    reconstruct_neighbors(pipeline)
    topology = validate_topology(pipeline)
    reordered = count(e -> topology.remap[e] != e - 1, eachindex(topology.remap))
    println("Neighbor topology validation: PASS (", pipeline.edges, " edges, ", reordered,
            " canonical positions differ from capture order, hash=0x",
            string(topology.canonical_hash, base = 16), ")")
    validation = Validation(fixture, topology.remap)
    run!(pipeline, validation)
    JACC.synchronize()
    @printf("Validation: %s (%d checkpoints, max_abs=%e, max_rel=%e)\n",
            validation.pass ? "PASS" : "FAIL", validation.checkpoints, validation.max_abs, validation.max_rel)
    validation.pass || return 2

    # The checkpoints above cover the explicit path; check the fused path too.
    run!(pipeline)
    JACC.synchronize()
    fast = Vector{Float32}(undef, pipeline.nodes * kChannels)
    copyto!(fast, 1, pipeline.sized, 1, length(fast))
    mismatches, fmax_abs, fmax_rel = compare(Float64.(fast), at(fixture, "expected_layer3_sizing").f64,
                                             validation.atol, validation.rtol)
    @printf("Fast-path validation: %s (max_abs=%e, max_rel=%e)\n",
            mismatches == 0 ? "PASS" : "FAIL", fmax_abs, fmax_rel)
    mismatches == 0 || return 2

    # Timed region: synthetic batch at the SC26 dimensions.
    workload = generate(fixture)
    timed = Pipeline(workload.fixture)
    print("\nTimed workload: synthetic production batch (", workload.graphs, " graphs, ",
          workload.nodes, " nodes, ", workload.edges, " edges")
    workload.edges != workload.requested_edges && print(", requested ", workload.requested_edges)
    println(")")
    reconstruct_neighbors(timed)
    built = topology_hash(stored_topology(timed))
    built == workload.topology_hash || error("production topology disagrees with the host reference")
    println("Production topology check: PASS (hash=0x", string(built, base = 16), ")")

    for _ in 1:warmup
        reconstruct_neighbors(timed)
        run!(timed)
    end
    JACC.synchronize()
    nlist_ms = measure(() -> reconstruct_neighbors(timed), repeat)
    convolution_ms = measure(() -> run!(timed), repeat)
    total_ms = nlist_ms + convolution_ms
    @printf("Average neighbor reconstruction time: %.6f ms\n", nlist_ms)
    @printf("Average convolution-only time: %.6f ms\n", convolution_ms)
    @printf("Average total time: %.6f ms\n", total_ms)
    return 0
end

code = try
    main(ARGS)
catch e
    e isa ErrorException || rethrow()
    println(stderr, "Error: ", e.msg)
    1
end
exit(code)
