# laplace: 2D Laplace equation, red-black Gauss-Seidel with SOR. Ported from
# laplace-omp (constants from laplace-cuda). Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUM = 1024
const BLOCK_SIZE = 128
const NR = Int32((NUM >> 1) + 2)
const omega = 1.85f0
const NPART = 4096  # partial sums of the residual reduction

function fill_coeffs!(rowmax, colmax, th_cond, dx, dy, width, TN, aP, aW, aE, aS, aN, b)
    for col in 0:colmax-1, row in 0:rowmax-1
        ind = col * rowmax + row + 1
        b[ind] = 0.0f0
        SP = 0.0f0
        if col == 0
            aW[ind] = 0.0f0
            SP = -2.0f0 * th_cond * width * dy / dx
        else
            aW[ind] = th_cond * width * dy / dx
        end
        if col == colmax - 1
            aE[ind] = 0.0f0
            SP = -2.0f0 * th_cond * width * dy / dx
        else
            aE[ind] = th_cond * width * dy / dx
        end
        if row == 0
            aS[ind] = 0.0f0
            SP = -2.0f0 * th_cond * width * dx / dy
        else
            aS[ind] = th_cond * width * dx / dy
        end
        if row == rowmax - 1
            aN[ind] = 0.0f0
            b[ind] = 2.0f0 * th_cond * width * dx * TN / dy
            SP = -2.0f0 * th_cond * width * dx / dy
        else
            aN[ind] = th_cond * width * dx / dy
        end
        aP[ind] = aW[ind] + aE[ind] + aS[ind] + aN[ind] - SP
    end
end

# One color: red (red = true) updates temp_red from temp_black, black the reverse.
# `fma` selects muladd (kernel, as nvcc contracts) or plain arithmetic (reference).
@inline function sor_cell(aP, aW, aE, aS, aN, b, t_other, t_self, row::Int32, col::Int32, red::Bool, fma::Bool)
    ind_self = col * NR + row + Int32(1)
    p = red ? (col & Int32(1)) : ((col + Int32(1)) & Int32(1))
    q = red ? ((col + Int32(1)) & Int32(1)) : (col & Int32(1))
    ind = Int32(2) * row - p - Int32(1) + Int32(NUM) * (col - Int32(1)) + Int32(1)
    @inbounds begin
        temp_old = t_self[ind_self]
        w = t_other[row+(col-Int32(1))*NR+Int32(1)]
        e = t_other[row+(col+Int32(1))*NR+Int32(1)]
        s = t_other[row-p+col*NR+Int32(1)]
        n = t_other[row+q+col*NR+Int32(1)]
        if fma
            res = muladd(aN[ind], n, muladd(aS[ind], s, muladd(aE[ind], e, muladd(aW[ind], w, b[ind]))))
            temp_new = muladd(temp_old, 1.0f0 - omega, omega * (res / aP[ind]))
        else
            res = b[ind] + aW[ind] * w + aE[ind] * e + aS[ind] * s + aN[ind] * n
            temp_new = temp_old * (1.0f0 - omega) + omega * (res / aP[ind])
        end
        t_self[ind_self] = temp_new
    end
    d = temp_new - temp_old
    return ind_self, d * d
end

@inline function sor_kernel(i, aP, aW, aE, aS, aN, b, t_other, t_self, norm_L2, red)
    c, r = divrem((i - 1) % Int32, Int32(NUM ÷ 2))
    ind_self, r2 = sor_cell(aP, aW, aE, aS, aN, b, t_other, t_self, r + Int32(1), c + Int32(1), red, true)
    @inbounds norm_L2[ind_self] = r2
    return nothing
end

# First stage of the residual sum (cub::DeviceReduce::Sum in the CUDA version):
# NPART strided partial sums, finished on the host.
@inline function partial_sum(k, part, a, n::Int32)
    s = 0.0f0
    j = k % Int32
    while j <= n
        @inbounds s += a[j]
        j += Int32(NPART)
    end
    @inbounds part[k] = s
    return nothing
end

function device_sum(d_part, h_part, a, n)
    JACC.parallel_for(range = NPART, f = partial_sum, args = (d_part, a, Int32(n)), shmem_size = 0)
    copyto!(h_part, d_part)
    return sum(h_part)
end

function ref_color(aP, aW, aE, aS, aN, b, t_other, t_self, red)
    colsum = zeros(Float32, NUM)
    Threads.@threads for col in Int32(1):Int32(NUM)
        s = 0.0f0
        for row in Int32(1):Int32(NUM ÷ 2)
            s += sor_cell(aP, aW, aE, aS, aN, b, t_other, t_self, row, col, red, false)[2]
        end
        colsum[col] = s
    end
    return sum(colsum)
end

function main()
    L = 1.0f0
    H = 1.0f0
    width = 0.01f0
    th_cond = 1.0f0
    TN = 1.0f0
    tol = 1.0f-6

    num_rows = (NUM ÷ 2) + 2
    num_cols = NUM + 2
    size_temp = num_rows * num_cols
    size = NUM * NUM
    dx = L / NUM
    dy = H / NUM
    it_max = 1000000

    aP, aW, aE, aS, aN, b = (zeros(Float32, size) for _ in 1:6)
    fill_coeffs!(NUM, NUM, th_cond, dx, dy, width, TN, aP, aW, aE, aS, aN, b)
    temp_red_ref = zeros(Float32, size_temp)
    temp_black_ref = zeros(Float32, size_temp)

    @printf("Problem size: %d x %d \n", NUM, NUM)

    size_norm = size_temp
    bl_norm_L2_d = JACC.zeros(Float32, size_norm)
    aP_d, aW_d, aE_d, aS_d, aN_d, b_d = JACC.array.((aP, aW, aE, aS, aN, b))
    temp_red_d = JACC.zeros(Float32, size_temp)
    temp_black_d = JACC.zeros(Float32, size_temp)
    d_part = JACC.zeros(Float32, NPART)
    h_part = zeros(Float32, NPART)
    n = NUM * NUM ÷ 2

    # JIT warm-up on scratch copies (the solve depends on the state)
    let tr = copy(temp_red_d), tb = copy(temp_black_d), nl = copy(bl_norm_L2_d)
        JACC.parallel_for(range = n, f = sor_kernel, args = (aP_d, aW_d, aE_d, aS_d, aN_d, b_d, tb, tr, nl, true),
                          threads = BLOCK_SIZE * 2, shmem_size = 0)
        JACC.parallel_for(range = n, f = sor_kernel, args = (aP_d, aW_d, aE_d, aS_d, aN_d, b_d, tr, tb, nl, false),
                          threads = BLOCK_SIZE * 2, shmem_size = 0)
        device_sum(d_part, h_part, nl, size_norm)
    end

    iter_ref = Ref(0)
    t = elapsed_ns() do
        iter = 1
        while iter <= it_max
            JACC.parallel_for(range = n, f = sor_kernel,
                              args = (aP_d, aW_d, aE_d, aS_d, aN_d, b_d, temp_black_d, temp_red_d, bl_norm_L2_d, true),
                              sync = false, threads = BLOCK_SIZE * 2, shmem_size = 0)
            norm_L2 = device_sum(d_part, h_part, bl_norm_L2_d, size_norm)
            JACC.parallel_for(range = n, f = sor_kernel,
                              args = (aP_d, aW_d, aE_d, aS_d, aN_d, b_d, temp_red_d, temp_black_d, bl_norm_L2_d, false),
                              sync = false, threads = BLOCK_SIZE * 2, shmem_size = 0)
            norm_L2 += device_sum(d_part, h_part, bl_norm_L2_d, size_norm)
            norm_L2 = sqrt(norm_L2 / Float32(size))
            iter % 1000 == 0 && @printf("%5d, %0.6f\n", iter, norm_L2)
            norm_L2 < tol && break
            iter += 1
        end
        iter_ref[] = iter
    end
    @printf("Total time for %i iterations: %f s\n", iter_ref[], t * 1e-9)

    temp_red = Array(temp_red_d)
    temp_black = Array(temp_black_d)

    # Reference
    count = 0
    for _ in 1:it_max
        norm_L2 = ref_color(aP, aW, aE, aS, aN, b, temp_black_ref, temp_red_ref, true)
        norm_L2 += ref_color(aP, aW, aE, aS, aN, b, temp_red_ref, temp_black_ref, false)
        norm_L2 = sqrt(norm_L2 / Float32(size))
        norm_L2 < tol && break
    end

    open("temperature.dat", "w") do pfile
        @printf(pfile, "#x\ty\ttemp(K)\n")
        for row in 1:NUM, col in 1:NUM
            x_pos = (col - 1) * dx + (dx / 2)
            y_pos = (row - 1) * dy + (dy / 2)
            if (row + col) % 2 == 0
                ind = col * num_rows + (row + (col % 2)) ÷ 2 + 1
                (temp_red[ind] - temp_red_ref[ind]) >= 1.0f-3 && (count += 1)
                @printf(pfile, "%f\t%f\t%f\n", x_pos, y_pos, temp_red[ind])
            else
                ind = col * num_rows + (row + ((col + 1) % 2)) ÷ 2 + 1
                (temp_black[ind] - temp_black_ref[ind]) >= 1.0f-3 && (count += 1)
                @printf(pfile, "%f\t%f\t%f\n", x_pos, y_pos, temp_black[ind])
            end
            col == NUM && @printf(pfile, "\n")
        end
    end
    println(count == 0 ? "PASS" : "FAIL")
end

main()
