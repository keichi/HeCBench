# s8n: nearest neighbour per octant (1, 2 or 4 per octant) within a radius.
# Ported from s8n-cuda. Usage: julia --project=../jacc-common main.jl <batches> <points> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const sdiv = Core.Intrinsics.sdiv_int
const srem = Core.Intrinsics.srem_int

# k_cube_select (K = 1), k_cube_select_two (K = 2), k_cube_select_four (K = 4):
# one work item per point (the original's block per batch strides over points).
# The per-thread temp_dist[8K] lives in the global scratch `tmp`, interleaved by
# work item (slot s of item t at tmp[s * N + t]).
@inline function cube_select_k(t1, n, radius, xyz, idx_out, tmp, N, ::Val{K}) where {K}
    S = Int32(8K)
    t = (t1 - 1) % Int32
    batch_idx = sdiv(t, n)
    i = srem(t, n)
    xb = batch_idx * n * Int32(3)
    ob = batch_idx * n * S + i * S
    @inbounds begin
        x = xyz[xb+i*3+1]
        y = xyz[xb+i*3+2]
        z = xyz[xb+i*3+3]
        for j in Int32(0):S-Int32(1)
            tmp[j*N+t+1] = radius
            idx_out[ob+j+1] = i  # if not found, just return itself..
        end
        for j in Int32(0):n-Int32(1)
            i == j && continue
            tx = xyz[xb+j*3+1]
            ty = xyz[xb+j*3+2]
            tz = xyz[xb+j*3+3]
            dist = (x - tx) * (x - tx) + (y - ty) * (y - ty) + (z - tz) * (z - tz)
            dist > radius && continue
            temp_idx = Int32(tx > x) * Int32(4K) + Int32(ty > y) * Int32(2K) + Int32(tz > z) * Int32(K)
            flag = false
            for k in Int32(0):Int32(K - 1)
                if dist < tmp[(temp_idx+k)*N+t+1]
                    flag = true
                end
                if flag
                    for kk in Int32(K - 1):Int32(-1):k+Int32(1)
                        idx_out[ob+temp_idx+kk+1] = idx_out[ob+temp_idx+kk]
                        tmp[(temp_idx+kk)*N+t+1] = tmp[(temp_idx+kk-1)*N+t+1]
                    end
                    idx_out[ob+temp_idx+k+1] = j
                    tmp[(temp_idx+k)*N+t+1] = dist
                    break
                end
            end
        end
    end
    return nothing
end

# reference.h: cube_select (K = 1), cube_select_two (K = 2), cube_select_four (K = 4)
function cube_select_ref(b, n, radius, inp, out, K)
    S = 8K
    Threads.@threads for batch_idx in 0:b-1  # batches are independent
        xb = batch_idx * n * 3
        ob = batch_idx * n * S
        temp_dist = Vector{Int32}(undef, S)
        for i in 0:n-1
            x = inp[xb+i*3+1]; y = inp[xb+i*3+2]; z = inp[xb+i*3+3]
            for j in 0:S-1
                temp_dist[j+1] = radius
                out[ob+i*S+j+1] = i
            end
            for j in 0:n-1
                i == j && continue
                tx = inp[xb+j*3+1]; ty = inp[xb+j*3+2]; tz = inp[xb+j*3+3]
                dist = (x - tx) * (x - tx) + (y - ty) * (y - ty) + (z - tz) * (z - tz)
                dist > radius && continue
                temp_idx = (tx > x) * 4K + (ty > y) * 2K + (tz > z) * K
                flag = false
                for k in 0:K-1
                    if dist < temp_dist[temp_idx+k+1]
                        flag = true
                    end
                    if flag
                        for kk in K-1:-1:k+1
                            out[ob+i*S+temp_idx+kk+1] = out[ob+i*S+temp_idx+kk]
                            temp_dist[temp_idx+kk+1] = temp_dist[temp_idx+kk]
                        end
                        out[ob+i*S+temp_idx+k+1] = j
                        temp_dist[temp_idx+k+1] = dist
                        break
                    end
                end
            end
        end
    end
end

function main(args)
    if length(args) != 3
        println("Usage: main.jl <number of batches> <number of points> <repeat>")
        exit(1)
    end
    b = parse(Int, args[1])
    n = parse(Int, args[2])
    repeat = parse(Int, args[3])

    input_size = b * n * 3
    output_size = b * n * 8
    radius = Int32(512)
    N = b * n

    g = MinStdRand0(123)
    h_xyz = Int32[uniform_int(g, -256, 255) for _ in 1:input_size]

    d_xyz = JACC.array(h_xyz)
    d_tmp = JACC.array(Int32, 32 * N)
    error = false
    for (K, name) in ((1, "select"), (2, "select2"), (4, "select4"))
        d_out = JACC.array(Int32, K * output_size)
        launch() = JACC.parallel_for(range = N, f = cube_select_k,
            args = (Int32(n), radius, d_xyz, d_out, d_tmp, Int32(N), Val(K)),
            threads = 512, sync = false, shmem_size = 0)
        launch()  # JIT warm-up (the original times its first launch)
        time = elapsed_ns() do
            for _ in 1:repeat
                launch()
            end
        end
        @printf("Average execution time of %s kernel: %f (us)\n", name, Float32(time) * 1.0f-3 / repeat)

        h_out = Array(d_out)
        r_out = Vector{Int32}(undef, K * output_size)
        cube_select_ref(b, n, radius, h_xyz, r_out, K)
        error |= h_out != r_out
    end
    println(error ? "FAIL" : "PASS")
end

main(ARGS)
