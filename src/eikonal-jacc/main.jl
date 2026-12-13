# Ported from eikonal-cuda (no -omp version): Fast Iterative Method for the
# Eikonal equation on 4x4x4 blocks.
# Usage: main.jl [-s SIZE] [-m TYPE] [-i ITER_PER_BLOCK] [-o OUTPUT_NAME] [-v]
# run_solver keeps CUDA's 64-item groups and its 6x6x6 shared tile
# (JACC.shared, nIter in-block sweeps); run_check_neighbor's tile is only a
# cache (one sweep) and reads global memory; run_reduction's in-block AND is
# one work item per tile. The NRRD output (1 GB at -s 512) is written only
# with OUTPUT=yes; the checksum is always printed.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BL = Int32(4)            # BLOCK_LENGTH
const INF = 1e20
const EPS = 1e-16

# get_time_eikonal; sqrtf of a double argument converts it to float (as in CUDA)
# The fma placement copies nvcc's (cuobjdump -sass), which differs between
# run_solver (s*s products hoisted out of the sweep loop) and run_check_neighbor.
@inline function get_time_eikonal(a::Float64, b::Float64, c::Float64, s::Float64, ::Val{solver}) where {solver}
    if a < b; a, b = b, a; end
    if b < c; b, c = c, b; end
    if a < b; a, b = b, a; end
    ret = INF
    if c < INF
        ret = c + s
        if ret > b
            arg1 = solver ? fma(-(b - c), b - c, (2.0 * s) * s) : fma(2.0 * s, s, -((b - c) * (b - c)))
            tmp = ((b + c) + Float64(Base.Math.sqrt_llvm(Float32(arg1)))) * 0.5f0
            if tmp > b
                ret = tmp
            end
            if ret > a
                # 2.0f*(a*(b-a) + b*(c-b) + c*(a-c)) + 3.0f*s*s
                inner = fma(c, a - c, fma(a, b - a, b * (c - b)))
                arg2 = solver ? fma(inner, 2.0, (3.0 * s) * s) : fma(3.0 * s, s, inner + inner)
                tmp = (a + b + c) / 3.0f0 + Float64(Base.Math.sqrt_llvm(Float32(arg2)) / 3.0f0)  # float division
                if tmp > a
                    ret = tmp
                end
            end
        end
    end
    return ret
end

@inline sidx(x, y, z) = x * Int32(36) + y * Int32(6) + z + Int32(1)

function run_solver(i, spd, mask, sol_in, sol_out, con, list, xdim::Int32, ydim::Int32, zdim::Int32, nIter::Int32)
    sh = shared_inline(SharedZeros{Float64,216}())
    t = (i - 1) % Int32
    list_idx = t ÷ Int32(64)
    tIdx = t % Int32(64)
    @inbounds begin
        block_idx = list[list_idx+1] % Int32
        blocksize = Int32(64)
        base_addr = block_idx * blocksize
        xg = xdim ÷ BL
        yg = ydim ÷ BL
        zg = zdim ÷ BL
        bx = block_idx % xg
        tmpIdx = (block_idx - bx) ÷ xg
        by = tmpIdx % yg
        bz = (tmpIdx - by) ÷ yg
        tx = tIdx % BL
        ty = (tIdx ÷ BL) % BL
        tz = tIdx ÷ (BL * BL)
        ix, iy, iz = tx + Int32(1), ty + Int32(1), tz + Int32(1)

        sh[sidx(ix, iy, iz)] = sol_in[base_addr+tIdx+1]
        F = spd[base_addr+tIdx+1]
        if F > 0
            F = 1.0 / F
        end
        isValid = mask[base_addr+tIdx+1]

        if tx == 0
            nb = bx == 0 ? base_addr + tIdx : (block_idx - Int32(1)) * blocksize + tIdx + BL - Int32(1)
            sh[sidx(tx, iy, iz)] = sol_in[nb+1]
        end
        if tx == BL - 1
            nb = bx == xg - 1 ? base_addr + tIdx : (block_idx + Int32(1)) * blocksize + tIdx - (BL - Int32(1))
            sh[sidx(tx + Int32(2), iy, iz)] = sol_in[nb+1]
        end
        if ty == 0
            nb = by == 0 ? base_addr + tIdx : (block_idx - xg) * blocksize + tIdx + (BL - Int32(1)) * BL
            sh[sidx(ix, ty, iz)] = sol_in[nb+1]
        end
        if ty == BL - 1
            nb = by == yg - 1 ? base_addr + tIdx : (block_idx + xg) * blocksize + tIdx - (BL - Int32(1)) * BL
            sh[sidx(ix, ty + Int32(2), iz)] = sol_in[nb+1]
        end
        if tz == 0
            nb = bz == 0 ? base_addr + tIdx : (block_idx - xg * yg) * blocksize + tIdx + (BL - Int32(1)) * BL * BL
            sh[sidx(ix, iy, tz)] = sol_in[nb+1]
        end
        if tz == BL - 1
            nb = bz == zg - 1 ? base_addr + tIdx : (block_idx + xg * yg) * blocksize + tIdx - (BL - Int32(1)) * BL * BL
            sh[sidx(ix, iy, tz + Int32(2))] = sol_in[nb+1]
        end
        JACC.sync_workgroup()

        oldT = newT = 0.0
        for _ in Int32(1):nIter
            oldT = newT = sh[sidx(ix, iy, iz)]
            if isValid
                a = min(sh[sidx(tx, iy, iz)], sh[sidx(tx + Int32(2), iy, iz)])
                b = min(sh[sidx(ix, ty, iz)], sh[sidx(ix, ty + Int32(2), iz)])
                c = min(sh[sidx(ix, iy, tz)], sh[sidx(ix, iy, tz + Int32(2))])
                tmp = get_time_eikonal(a, b, c, F, Val(true))
                newT = min(tmp, oldT)
            end
            JACC.sync_workgroup()
            if isValid
                sh[sidx(ix, iy, iz)] = newT
            end
            JACC.sync_workgroup()
        end
        residue = oldT - newT
        con[base_addr+tIdx+1] = residue < EPS
        sol_out[base_addr+tIdx+1] = newT
    end
    return nothing
end

# run_reduction: AND of the tile's 64 convergence flags (one work item per tile)
function run_reduction(i, con, listVol, list)
    @inbounds begin
        block_idx = list[i] % Int32
        base_addr = block_idx * Int32(64)
        allc = true
        for k in Int32(1):Int32(64)
            allc &= con[base_addr+k]
        end
        listVol[block_idx+1] = !allc
    end
    return nothing
end

function run_check_neighbor(i, spd, mask, sol_in, sol_out, con, list, xdim::Int32, ydim::Int32, zdim::Int32,
                            nActiveBlock::Int32)
    t = (i - 1) % Int32
    list_idx = t ÷ Int32(64)
    tIdx = t % Int32(64)
    @inbounds begin
        block_idx = list[list_idx+1] % Int32
        blocksize = Int32(64)
        base_addr = block_idx * blocksize
        if list_idx < nActiveBlock
            sol_out[base_addr+tIdx+1] = sol_in[base_addr+tIdx+1]
        else
            xg = xdim ÷ BL
            yg = ydim ÷ BL
            zg = zdim ÷ BL
            bx = block_idx % xg
            tmpIdx = (block_idx - bx) ÷ xg
            by = tmpIdx % yg
            bz = (tmpIdx - by) ÷ yg
            tx = tIdx % BL
            ty = (tIdx ÷ BL) % BL
            tz = tIdx ÷ (BL * BL)
            own = sol_in[base_addr+tIdx+1]
            F = spd[base_addr+tIdx+1]
            if F > 0
                F = 1.0 / F
            end
            isValid = mask[base_addr+tIdx+1]
            # the CUDA tile's halo and interior values, read from global memory
            xm = tx == 0 ? sol_in[(bx == 0 ? base_addr + tIdx : (block_idx - Int32(1)) * blocksize + tIdx + BL - Int32(1))+1] :
                 sol_in[base_addr+tIdx]
            xp = tx == BL - 1 ? sol_in[(bx == xg - 1 ? base_addr + tIdx : (block_idx + Int32(1)) * blocksize + tIdx - (BL - Int32(1)))+1] :
                 sol_in[base_addr+tIdx+2]
            ym = ty == 0 ? sol_in[(by == 0 ? base_addr + tIdx : (block_idx - xg) * blocksize + tIdx + (BL - Int32(1)) * BL)+1] :
                 sol_in[base_addr+tIdx-BL+1]
            yp = ty == BL - 1 ? sol_in[(by == yg - 1 ? base_addr + tIdx : (block_idx + xg) * blocksize + tIdx - (BL - Int32(1)) * BL)+1] :
                 sol_in[base_addr+tIdx+BL+1]
            zm = tz == 0 ? sol_in[(bz == 0 ? base_addr + tIdx : (block_idx - xg * yg) * blocksize + tIdx + (BL - Int32(1)) * BL * BL)+1] :
                 sol_in[base_addr+tIdx-BL*BL+1]
            zp = tz == BL - 1 ? sol_in[(bz == zg - 1 ? base_addr + tIdx : (block_idx + xg * yg) * blocksize + tIdx - (BL - Int32(1)) * BL * BL)+1] :
                 sol_in[base_addr+tIdx+BL*BL+1]
            oldT = newT = own
            if isValid
                a = min(xm, xp)
                b = min(ym, yp)
                c = min(zm, zp)
                tmp = get_time_eikonal(a, b, c, F, Val(false))
                newT = min(tmp, oldT)
                sol_out[base_addr+tIdx+1] = newT
            end
            residue = oldT - newT
            con[base_addr+tIdx+1] = residue < EPS
        end
    end
    return nothing
end

sin_c(x::Float64) = ccall((:sin, "libm.so.6"), Float64, (Float64,), x)

# map_generator + set_attribute_mask: speeds in the block-contiguous layout
function make_speed(w, h, d, nx, ny, nz, maptype)
    spd = Vector{Float64}(undef, nx * ny * nz)
    p = 3.141592653589793238462643383
    idx = 1
    for zs in 0:4:nz-1, ys in 0:4:ny-1, xs in 0:4:nx-1
        for z in zs:zs+3, y in ys:ys+3, x in xs:xs+3
            s = 1.0
            # padding voxels (size not a multiple of 4) read past the original's
            # speed vectors; they get speed 1 here
            if maptype == 1 && x < w && y < h && z < d
                s = (6 + 5 * (sin_c((x * p) / w * 2)) * sin_c((y * p) / h * 2) * sin_c((z * p) / d * 2))
            end
            spd[idx] = s
            idx += 1
        end
    end
    return spd
end

# StructuredEikonal::useSeeds with the single seed (0, 0, 0)
function use_seeds(nx, ny, nz, blockNum, verbose)
    verbose && println("Loading seed volume...")
    h_sol = Vector{Float64}(undef, nx * ny * nz)
    h_list = zeros(UInt32, blockNum)
    h_listed = zeros(Bool, blockNum)
    h_listVol = zeros(Bool, blockNum)
    idx = 0
    blk_idx = 0
    nActive = 0
    for zs in 0:4:nz-1, ys in 0:4:ny-1, xs in 0:4:nx-1
        isSeed = false
        for z in zs:zs+3, y in ys:ys+3, x in xs:xs+3
            h_sol[idx+1] = INF
            if x == 0 && y == 0 && z == 0
                h_sol[idx+1] = 0
                isSeed = true
                verbose && @printf("%d is Selected bt source \n", idx)
            end
            idx += 1
        end
        if isSeed
            verbose && @printf("%d,%d,%d is Seed Block \n", zs, ys, xs)
            h_listVol[blk_idx+1] = true
            h_listed[blk_idx+1] = true
            h_list[nActive+1] = blk_idx
            nActive += 1
        end
        blk_idx += 1
    end
    return h_sol, h_list, h_listed, h_listVol, nActive
end

struct Timers
    total::Base.RefValue{Float64}
    solver::Base.RefValue{Float64}
    reduction::Base.RefValue{Float64}
    list::Base.RefValue{Float64}
    list2::Base.RefValue{Float64}
end
Timers() = Timers(Ref(0.0), Ref(0.0), Ref(0.0), Ref(0.0), Ref(0.0))

# runEikonalSolverSimple; returns (nTotalIter, nTotalBlockProcessed)
function run_eikonal(io, d_spd, d_mask, d_sol, t_sol, d_con, d_list, d_listVol,
                     h_list0, h_listed0, h_listVol0, nActive0, xdim, ydim, zdim, nIter, tm::Timers)
    volSize = xdim * ydim * zdim
    blockNum = length(h_list0)
    @printf(io, "# of total voxels : %d\n", volSize)
    @printf(io, "# of total blocks : %d\n", blockNum)
    h_list = copy(h_list0)
    h_listed = copy(h_listed0)
    h_listVol = copy(h_listVol0)
    nActiveBlock = nActive0
    X, Y, Z, NI = Int32(xdim), Int32(ydim), Int32(zdim), Int32(nIter)
    nTotalIter = 0
    nTotalBlockProcessed = UInt32(0)
    nBlkX = xdim ÷ 4
    nBlkY = ydim ÷ 4
    t_total = time_ns()
    while nActiveBlock > 0
        nTotalBlockProcessed += UInt32(nActiveBlock)
        nTotalIter += 1

        t0 = time_ns()
        copyto!(d_list, 1, h_list, 1, nActiveBlock)
        JACC.parallel_for(range = nActiveBlock * 64, f = run_solver,
                          args = (d_spd, d_mask, d_sol, t_sol, d_con, d_list, X, Y, Z, NI),
                          sync = false, threads = 64, shmem_size = 216 * 8)
        JACC.synchronize()
        tm.solver[] += (time_ns() - t0) * 1e-6

        t0 = time_ns()
        JACC.parallel_for(range = nActiveBlock, f = run_reduction, args = (d_con, d_listVol, d_list),
                          sync = false, shmem_size = 0)
        JACC.synchronize()
        tm.reduction[] += (time_ns() - t0) * 1e-6

        t0 = time_ns()
        copyto!(h_listVol, d_listVol)
        nOld = nActiveBlock
        @inbounds for k in 1:nOld
            curr = Int(h_list[k])
            if !h_listVol[curr+1]
                nb1 = curr < nBlkX * nBlkY ? curr : curr - nBlkX * nBlkY
                nb2 = curr + nBlkX * nBlkY >= blockNum ? curr : curr + nBlkX * nBlkY
                nb3 = curr < nBlkX ? curr : curr - nBlkX
                nb4 = curr + nBlkX >= blockNum ? curr : curr + nBlkX
                nb5 = curr % nBlkX == 0 ? curr : curr - 1
                nb6 = (curr + 1) % nBlkX == 0 ? curr : curr + 1
                for c in (nb1, nb2, nb3, nb4, nb5, nb6)
                    if !h_listed[c+1]
                        h_listed[c+1] = true
                        nActiveBlock += 1
                        h_list[nActiveBlock] = c % UInt32
                    end
                end
            end
        end
        tm.list[] += (time_ns() - t0) * 1e-6

        t0 = time_ns()
        copyto!(d_list, 1, h_list, 1, nActiveBlock)
        JACC.parallel_for(range = nActiveBlock * 64, f = run_check_neighbor,
                          args = (d_spd, d_mask, t_sol, d_sol, d_con, d_list, X, Y, Z, Int32(nOld)),
                          sync = false, shmem_size = 0)
        JACC.synchronize()
        tm.solver[] += (time_ns() - t0) * 1e-6

        t0 = time_ns()
        JACC.parallel_for(range = nActiveBlock, f = run_reduction, args = (d_con, d_listVol, d_list),
                          sync = false, shmem_size = 0)
        JACC.synchronize()
        tm.reduction[] += (time_ns() - t0) * 1e-6

        t0 = time_ns()
        nActiveBlock = 0
        copyto!(h_listVol, d_listVol)
        @inbounds for k in 1:blockNum
            if h_listVol[k]
                h_listed[k] = true
                nActiveBlock += 1
                h_list[nActiveBlock] = (k - 1) % UInt32
            else
                h_listed[k] = false
            end
        end
        tm.list2[] += (time_ns() - t0) * 1e-6
    end
    tm.total[] += (time_ns() - t_total) * 1e-6
    return nTotalIter, nTotalBlockProcessed
end

function solve(io, w, h, d, maptype, nIter, verbose)
    nx = w + (4 - w % 4) % 4
    ny = h + (4 - h % 4) % 4
    nz = d + (4 - d % 4) % 4
    verbose && @printf(io, "%d %d %d\n", nx, ny, nz)
    volSize = nx * ny * nz
    blockNum = (nx ÷ 4) * (ny ÷ 4) * (nz ÷ 4)
    d_spd = JACC.array(make_speed(w, h, d, nx, ny, nz, maptype))
    d_mask = JACC.array(ones(Bool, volSize))
    h_sol, h_list, h_listed, h_listVol, nActive = use_seeds(nx, ny, nz, blockNum, verbose)
    d_sol = JACC.array(h_sol)
    t_sol = JACC.array(h_sol)
    d_con = JACC.array(ones(Bool, volSize))
    d_list = JACC.array(h_list)
    d_listVol = JACC.array(h_listVol)
    tm = Timers()
    nTotalIter, nProcessed = run_eikonal(io, d_spd, d_mask, d_sol, t_sol, d_con, d_list, d_listVol,
                                         h_list, h_listed, h_listVol, nActive, nx, ny, nz, nIter, tm)
    @printf(io, "Eikonal solver converged after %d iterations\n", nTotalIter)
    @printf(io, "Total Running Time: %f (sec)\n", Float32(tm.total[]) / 1000)
    @printf(io, "Time for solver : %f (sec)\n", Float32(tm.solver[]) / 1000)
    @printf(io, "Time for reduction : %f (sec)\n", Float32(tm.reduction[]) / 1000)
    @printf(io, "Time for list update-1 (CPU) : %f (sec)\n", Float32(tm.list[]) / 1000)
    @printf(io, "Time for list update-2 (CPU) : %f (sec)\n", Float32(tm.list2[]) / 1000)
    @printf(io, "Total # of blocks processed : %d\n", nProcessed)
    copyto!(h_sol, d_sol)
    return h_sol, nx, ny
end

# get_solution + writeNRRD: checksum over the real-space volume, x fastest
function checksum_and_write(h_sol, w, h, d, nx, ny, name)
    nbx, nby = nx ÷ 4, ny ÷ 4
    out = get(ENV, "OUTPUT", "") == "yes" ? open(name, "w") : nothing
    if out !== nothing
        print(out, "NRRD0001\n# Complete NRRD file format specification at:\n",
              "# http://teem.sourceforge.net/nrrd/format.html\ntype: double\ndimension: 3\n",
              "sizes: $w $h $d\nendian: little\nencoding: raw\n\n")
    end
    checksum = 0.0
    row = Vector{Float64}(undef, w)
    for k in 0:d-1, j in 0:h-1
        for i in 0:w-1
            blockID = ((k >> 2) * nby + (j >> 2)) * nbx + (i >> 2)
            v = h_sol[blockID*64+(k&3)*16+(j&3)*4+(i&3)+1]
            checksum += v
            row[i+1] = v
        end
        out !== nothing && write(out, row)
    end
    out !== nothing && close(out)
    @printf("Checksum = %lf\n", checksum / (d * h * w))
end

function main(args)
    itersPerBlock, size, maptype = 10, 256, 0
    name = "output.nrrd"
    verbose = false
    i = 1
    while i <= length(args)
        a = args[i]
        if a == "--help" || a == "-h"
            println("Usage : main.jl [Options]")
            println("     -s SIZE              Volume size (cubed). [256]")
            println("     -m TYPE              Initialize speeds (constant [0], egg carton [1]).")
            println("     -i ITER_PER_BLOCK    Number of iterations per block. [10]")
            println("     -o OUTPUT_NAME       Name of the output file. [output.nrrd]")
            println("     -v                   Verbose output.")
            return
        end
        a == "-m" && (i += 1; maptype = parse(Int, args[i]))
        args[i] == "-s" && (i += 1; size = parse(Int, args[i]))
        args[i] == "-o" && (i += 1; name = args[i])
        args[i] == "-v" && (verbose = true)
        args[i] == "-i" && (i += 1; itersPerBlock = parse(Int, args[i]))
        i += 1
    end
    solve(devnull, 8, 8, 8, maptype, itersPerBlock, false)  # JIT warm-up on a small volume
    h_sol, nx, ny = solve(stdout, size, size, size, maptype, itersPerBlock, verbose)
    checksum_and_write(h_sol, size, size, size, nx, ny, name)
end

main(ARGS)
