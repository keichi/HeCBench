# voxelization: point-cloud voxelization (hash-table build, scatter, per-voxel mean).
# Ported from voxelization-cuda. Usage: julia --project=../jacc-common main.jl <data folder/> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const MAX_POINTS_NUM = 300000
const THREADS_FOR_VOXEL = 256

# Params
const min_x_range = -54.0f0
const max_x_range = 54.0f0
const min_y_range = -54.0f0
const max_y_range = 54.0f0
const min_z_range = -5.0f0
const max_z_range = 3.0f0
const pillar_x_size = 0.075f0
const pillar_y_size = 0.075f0
const pillar_z_size = 0.2f0
const max_points_per_voxel = Int32(10)
const max_voxels = UInt32(160000)
const feature_num = Int32(5)
# (int)std::round of the float quotients
const grid_x_size = Int32(round((max_x_range - min_x_range) / pillar_x_size, RoundNearestTiesAway))
const grid_y_size = Int32(round((max_y_range - min_y_range) / pillar_y_size, RoundNearestTiesAway))
const grid_z_size = Int32(round((max_z_range - min_z_range) / pillar_z_size, RoundNearestTiesAway))

const EMPTY = typemax(UInt32)

@inline function hash64(k::UInt64)
    k ⊻= k >> 16
    k *= 0x85ebca6b
    k ⊻= k >> 13
    k *= 0xc2b2ae35
    k ⊻= k >> 16
    return k
end

# atomicCAS as the op of Atomix's 3-argument @atomic
struct CAS
    cmp::UInt32
    val::UInt32
end
@inline (c::CAS)(old, _) = old == c.cmp ? c.val : old

@inline function insertHashTable(key::UInt32, value, hash_size::UInt64, hash_table)
    half = hash_size ÷ UInt64(2)
    slot = (hash64(UInt64(key)) % half) % UInt32
    while true
        @inbounds pre_key = (JACC.@atomic :monotonic hash_table[slot+1] CAS(EMPTY, key) key).first
        if pre_key == EMPTY
            @inbounds n = JACC.@atomic :monotonic value[1] += UInt32(1)
            @inbounds hash_table[(slot + half)%Int+1] = n - UInt32(1)
            break
        elseif pre_key == key
            break
        end
        slot = ((slot + UInt64(1)) % half) % UInt32
    end
    return nothing
end

@inline function lookupHashTable(key::UInt32, hash_size::UInt64, hash_table)
    slot = (hash64(UInt64(key)) % hash_size) % UInt32
    while true
        @inbounds h = hash_table[slot+1]
        if h == key
            return @inbounds hash_table[(slot + hash_size)%Int+1]
        elseif h == EMPTY
            return EMPTY
        else
            slot = ((slot + UInt64(1)) % hash_size) % UInt32
        end
    end
end

@inline vox(p, mn, s) = unsafe_trunc(Int32, floor((p - mn) / s))

@inline function buildHashKernel(i, points, points_size::Int32, hash_table, real_voxel_num)
    point_idx = (i - 1) % Int32
    @inbounds px = points[feature_num*point_idx+1]
    @inbounds py = points[feature_num*point_idx+2]
    @inbounds pz = points[feature_num*point_idx+3]
    voxel_idx = vox(px, min_x_range, pillar_x_size)
    (voxel_idx < 0 || voxel_idx >= grid_x_size) && return nothing
    voxel_idy = vox(py, min_y_range, pillar_y_size)
    (voxel_idy < 0 || voxel_idy >= grid_y_size) && return nothing
    voxel_idz = vox(pz, min_z_range, pillar_z_size)
    (voxel_idz < 0 || voxel_idz >= grid_z_size) && return nothing
    voxel_offset = (voxel_idz * grid_y_size * grid_x_size + voxel_idy * grid_x_size + voxel_idx) % UInt32
    insertHashTable(voxel_offset, real_voxel_num, UInt64(points_size) * UInt64(4), hash_table)
    return nothing
end

@inline function voxelizationKernel(i, points, points_size::Int32, hash_table, num_points_per_voxel,
                                    voxels_temp, voxel_indices)
    point_idx = (i - 1) % Int32
    @inbounds px = points[feature_num*point_idx+1]
    @inbounds py = points[feature_num*point_idx+2]
    @inbounds pz = points[feature_num*point_idx+3]
    if px < min_x_range || px >= max_x_range || py < min_y_range || py >= max_y_range ||
       pz < min_z_range || pz >= max_z_range
        return nothing
    end
    voxel_idx = vox(px, min_x_range, pillar_x_size)
    voxel_idx >= grid_x_size && return nothing
    voxel_idy = vox(py, min_y_range, pillar_y_size)
    voxel_idy >= grid_y_size && return nothing
    voxel_idz = vox(pz, min_z_range, pillar_z_size)
    voxel_idz >= grid_z_size && return nothing
    voxel_offset = (voxel_idz * grid_y_size * grid_x_size + voxel_idy * grid_x_size + voxel_idx) % UInt32
    voxel_id = lookupHashTable(voxel_offset, UInt64(points_size) * UInt64(2), hash_table)
    voxel_id >= max_voxels && return nothing
    @inbounds current_num = (JACC.@atomic :monotonic num_points_per_voxel[voxel_id+1] += UInt32(1)) - UInt32(1)
    if current_num < max_points_per_voxel % UInt32
        dst_offset = voxel_id * UInt32(feature_num * max_points_per_voxel) + current_num * UInt32(feature_num)
        src_offset = point_idx * feature_num
        for f in Int32(0):feature_num-Int32(1)
            @inbounds voxels_temp[dst_offset+f+1] = points[src_offset+f+1]
        end
        @inbounds begin
            voxel_indices[4voxel_id+1] = UInt32(0)
            voxel_indices[4voxel_id+2] = voxel_idx % UInt32
            voxel_indices[4voxel_id+3] = voxel_idy % UInt32
            voxel_indices[4voxel_id+4] = voxel_idz % UInt32
        end
    end
    return nothing
end

@inline function featureExtractionKernel(i, voxels_temp, num_points_per_voxel, voxel_features)
    voxel_idx = (i - 1) % Int32
    # CUDA launches whole blocks with no bound check; it stays inside the buffers
    # for this data (real voxel count < max_voxels - 255): guard the same extent.
    voxel_idx >= max_voxels % Int32 && return nothing
    @inbounds valid_points_num = num_points_per_voxel[voxel_idx+1] % Int32
    if valid_points_num > max_points_per_voxel
        @inbounds num_points_per_voxel[voxel_idx+1] = max_points_per_voxel % UInt32
        valid_points_num = max_points_per_voxel
    end
    offset = voxel_idx * max_points_per_voxel * feature_num
    for f in Int32(0):feature_num-Int32(1)
        @inbounds s = voxels_temp[offset+f+1]
        for p in Int32(0):valid_points_num-Int32(2)
            @inbounds s += voxels_temp[offset+(p+Int32(1))*feature_num+f+1]
        end
        @inbounds voxels_temp[offset+f+1] = s / Float32(valid_points_num)
    end
    for f in Int32(0):feature_num-Int32(1)
        dst_offset = voxel_idx * feature_num
        src_offset = voxel_idx * feature_num * max_points_per_voxel
        @inbounds voxel_features[dst_offset+f+1] = Float16(voxels_temp[src_offset+f+1])
    end
    return nothing
end

function voxelizationLaunch(points, points_size, hash_table, num_points_per_voxel, voxels_temp,
                            voxel_indices, real_voxel_num)
    JACC.parallel_for(range = points_size, f = buildHashKernel,
                      args = (points, Int32(points_size), hash_table, real_voxel_num),
                      sync = false, shmem_size = 0)
    JACC.parallel_for(range = points_size, f = voxelizationKernel,
                      args = (points, Int32(points_size), hash_table, num_points_per_voxel,
                              voxels_temp, voxel_indices),
                      sync = false, shmem_size = 0)
end

featureExtractionLaunch(voxels_temp, num_points_per_voxel, real_voxel_num::Integer, voxel_features) =
    JACC.parallel_for(range = cld(Int(real_voxel_num), THREADS_FOR_VOXEL) * THREADS_FOR_VOXEL,
                      f = featureExtractionKernel,
                      args = (voxels_temp, num_points_per_voxel, voxel_features),
                      sync = false, shmem_size = 0, threads = THREADS_FOR_VOXEL)

function generateVoxels(points, points_size, repeat)
    hash_table_len = MAX_POINTS_NUM * 2 * 2
    voxels_temp_len = Int(max_voxels) * max_points_per_voxel * feature_num
    d_voxel_features = JACC.array(Float16, voxels_temp_len)
    d_voxel_num = JACC.array(UInt32, Int(max_voxels))
    d_voxel_indices = JACC.array(UInt32, Int(max_voxels) * 4)
    d_real_num_voxels = JACC.array(UInt32, 1)
    hash_table = JACC.array(UInt32, hash_table_len)
    voxels_temp = JACC.array(Float32, voxels_temp_len)
    function reset!()
        fill!(d_voxel_num, 0x0); fill!(d_voxel_features, Float16(0))
        fill!(d_voxel_indices, 0x0); fill!(d_real_num_voxels, 0x0)
        fill!(hash_table, 0xffffffff); fill!(voxels_temp, reinterpret(Float32, 0xffffffff))
    end
    # untimed JIT warm-up of both launches, then the buffers are reset as in CUDA
    reset!()
    voxelizationLaunch(points, points_size, hash_table, d_voxel_num, voxels_temp, d_voxel_indices,
                       d_real_num_voxels)
    featureExtractionLaunch(voxels_temp, d_voxel_num, 1, d_voxel_features)
    reset!()
    JACC.synchronize()

    # CUDA reads the clock right after enqueueing (no synchronize): copied
    start = time_ns()
    for _ in 1:repeat
        voxelizationLaunch(points, points_size, hash_table, d_voxel_num, voxels_temp, d_voxel_indices,
                           d_real_num_voxels)
    end
    t = time_ns() - start
    @printf("Average execution time of the voxelization kernel: %f (us)\n", Float32(t * 1.0f-3) / repeat)
    JACC.synchronize()

    h_real_num_voxels = Array(d_real_num_voxels)[1]
    println("valid_num: ", h_real_num_voxels)

    t = elapsed_ns() do
        for _ in 1:repeat
            featureExtractionLaunch(voxels_temp, d_voxel_num, h_real_num_voxels, d_voxel_features)
        end
    end
    @printf("Average execution time of the feature extraction kernel: %f (us)\n", Float32(t * 1.0f-3) / repeat)
    return (; d_voxel_features, d_voxel_num, d_voxel_indices, h_real_num_voxels)
end

# File names in readdir(3) order, as the original lists them (Julia's readdir orders differently).
function readdir_c(path)
    names = String[]
    dir = ccall((:opendir, "libc.so.6"), Ptr{Cvoid}, (Cstring,), path)
    dir == C_NULL && return names
    while true
        ent = ccall((:readdir, "libc.so.6"), Ptr{UInt8}, (Ptr{Cvoid},), dir)
        ent == C_NULL && break
        push!(names, unsafe_string(ent + 19))  # glibc x86_64 struct dirent: d_name at offset 19
    end
    ccall((:closedir, "libc.so.6"), Cint, (Ptr{Cvoid},), dir)
    return names
end

function main(args)
    if length(args) < 2
        print("Usage: \n    ./main data/test/  100\n")
        print("    Run voxelization with data under ./data/test/ for 100 times\n")
        exit(0)
    end
    data_folder = args[1]
    repeat = parse(Int32, args[2])  # atoi
    if !isdir(data_folder)
        println("No such folder: ", data_folder)
        exit(1)
    end
    files = [f[1:end-4] for f in readdir_c(data_folder) if endswith(f, ".bin")]
    println("Number of files: ", length(files))
    d_points = JACC.array(Float32, MAX_POINTS_NUM * feature_num)
    for file in files
        dataFile = data_folder * file * ".bin"
        println("\n<<<<<<<<<<<")
        println("load file: ", dataFile)
        bytes = read(dataFile)
        points_num = length(bytes) ÷ (feature_num * sizeof(Float32))
        println("find points num: ", points_num)
        h = reinterpret(Float32, bytes[1:length(bytes)÷4*4])
        copyto!(d_points, 1, collect(h), 1, length(h))
        generateVoxels(d_points, points_num, repeat)
        println(">>>>>>>>>>>")
    end
    return 0
end

main(ARGS)
