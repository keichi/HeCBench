# bh (ECL-BH v4.5): gravitational n-body simulation with the Barnes-Hut tree
# algorithm. Ported from bh-cuda. Usage: julia main.jl number_of_bodies number_of_timesteps
#
# Differences from the CUDA version (no block cooperation, warps or volatile):
# - float4/float2 arrays are flat Float32 arrays (posMass[4k+1:4k+4]) so that
#   single fields can be read and written atomically (the CUDA code uses volatile).
# - BoundingBoxKernel: per-item min/max, then native Int32 atomic min/max on
#   order-preserving float keys instead of the shared-memory tree; the last item
#   (atomic counter, like the original's atomicInc) builds the root.
# - SummarizationKernel and SortKernel: cells are handed out by an atomic
#   ticket counter in dependency order (children before parents, parents
#   before children) instead of the original's static grid-stride split, and
#   the wait-free pre-passes are dropped; an item spins on its cell until the
#   inputs are ready, then draws the next ticket. A ticket's inputs belong to
#   lower tickets, whose items are already running, so the spin is safe
#   whatever order the items are scheduled in.
# - Spin loops (these two and TreeBuildingKernel's lock) leave the loop only
#   through its condition on a runtime value (next body, next ticket), as the
#   original does, never through a return or a constant flag: LLVM threads
#   those straight to the exit, and then a lane spinning on a wave-mate's cell
#   or lock keeps that lane from ever running (AMD GPUs have no independent
#   thread scheduling; an earlier one-item-per-cell port hung there, and under
#   compute-sanitizer on NVIDIA).
# - ForceCalculationKernel: each work item traverses the tree on its own stack
#   (global scratch; the CUDA code shares one per warp in shared memory). The
#   warp vote __all_sync is evaluated by every item over the 32 bodies of its
#   warp (all_far), so the traversal and the results are the same as CUDA's
#   (the DEBUG=yes output matched the CUDA -DDEBUG build for 1, 300, 5000 and
#   100000 bodies).
# DEBUG=yes prints the original's #ifdef DEBUG output.
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const THREADS = 256
const FACTOR1 = 2
const WARPSIZE = Int32(32)
const MAXDEPTH = Int32(32)

const I1 = Int32(1)
# order-preserving Int32 key of a Float32 (for native atomic min/max)
@inline fkey(f::Float32) = (b = reinterpret(Int32, f); b >= 0 ? b : b ⊻ typemax(Int32))
@inline unkey(b::Int32) = reinterpret(Float32, b >= 0 ? b : b ⊻ typemax(Int32))

#
# compute center and radius
#
@inline function bounding_box(it, nitems, nnodesd, nbodiesd, startd, childd, posMassd,
                              boxd, radiusd, bottomd, stepd, ctrd)
    i = (it - 1) % Int32
    @inbounds begin
        minx = maxx = posMassd[1]
        miny = maxy = posMassd[2]
        minz = maxz = posMassd[3]
        j = i
        while j < nbodiesd
            o = 4 * j
            v = posMassd[o + 1]; minx = min(minx, v); maxx = max(maxx, v)
            v = posMassd[o + 2]; miny = min(miny, v); maxy = max(maxy, v)
            v = posMassd[o + 3]; minz = min(minz, v); maxz = max(maxz, v)
            j += nitems
        end
    end
    JACC.@atomic :monotonic boxd[1] min fkey(minx)
    JACC.@atomic :monotonic boxd[2] min fkey(miny)
    JACC.@atomic :monotonic boxd[3] min fkey(minz)
    JACC.@atomic :monotonic boxd[4] max fkey(maxx)
    JACC.@atomic :monotonic boxd[5] max fkey(maxy)
    JACC.@atomic :monotonic boxd[6] max fkey(maxz)
    if (JACC.@atomic ctrd[1] += I1) == nitems
        # I'm the last item, so combine all results
        minx = unkey(JACC.@atomic :monotonic boxd[1])
        miny = unkey(JACC.@atomic :monotonic boxd[2])
        minz = unkey(JACC.@atomic :monotonic boxd[3])
        maxx = unkey(JACC.@atomic :monotonic boxd[4])
        maxy = unkey(JACC.@atomic :monotonic boxd[5])
        maxz = unkey(JACC.@atomic :monotonic boxd[6])
        @inbounds begin
            for s in 1:3
                boxd[s] = typemax(Int32)
                boxd[s+3] = typemin(Int32)
            end
            ctrd[1] = 0
            val = max(maxx - minx, maxy - miny)
            radiusd[1] = max(val, maxz - minz) * 0.5f0
            k = nnodesd
            bottomd[1] = k
            startd[k+1] = 0
            posMassd[4k+1] = (minx + maxx) * 0.5f0
            posMassd[4k+2] = (miny + maxy) * 0.5f0
            posMassd[4k+3] = (minz + maxz) * 0.5f0
            posMassd[4k+4] = -1.0f0
            for c in 1:8
                childd[8k+c] = -1
            end
            stepd[1] += 1
        end
    end
    return nothing
end

#
# build tree
#
@inline function clear1(it, nbodiesd, childd)
    @inbounds childd[8 * nbodiesd + it] = -1
    return nothing
end

@inline function tree_building(it, nitems, nnodesd, nbodiesd, childd, posMassd, radiusd, bottomd)
    @inbounds begin
        radius = radiusd[1] * 0.5f0
        o = 4 * nnodesd
        rootx, rooty, rootz = posMassd[o+1], posMassd[o+2], posMassd[o+3]
        # Grid-stride over bodies, leaving the loop only through `i < nbodiesd`
        # as the original does (see the note at the top of the file).
        i = (it - 1) % Int32
        newbody = true
        n = j = depth = Int32(0)
        px = py = pz = x = y = z = r = 0.0f0
        while i < nbodiesd
            if newbody
                # new body, so start traversing at root
                newbody = false
                px, py, pz = posMassd[4i+1], posMassd[4i+2], posMassd[4i+3]
                n = nnodesd
                depth = I1
                r = radius
                dx = dy = dz = -r
                j = Int32(0)
                if rootx < px; j = I1; dx = r; end
                if rooty < py; j |= Int32(2); dy = r; end
                if rootz < pz; j |= Int32(4); dz = r; end
                x = rootx + dx
                y = rooty + dy
                z = rootz + dz
            end

            # follow path to leaf cell
            ch = JACC.@atomic :monotonic childd[n*8+j+1]
            while ch >= nbodiesd
                n = ch
                depth += I1
                r *= 0.5f0
                dx = dy = dz = -r
                j = Int32(0)
                if x < px; j = I1; dx = r; end
                if y < py; j |= Int32(2); dy = r; end
                if z < pz; j |= Int32(4); dz = r; end
                x += dx
                y += dy
                z += dz
                ch = JACC.@atomic :monotonic childd[n*8+j+1]
            end

            if ch != -2  # skip if child pointer is locked and try again later
                locked = n*8+j+1
                if ch == -1
                    if atomic_cas!(childd, locked, ch, i) == ch  # if null, just insert the new body
                        i += nitems  # move on to next body
                        newbody = true
                    end
                elseif atomic_cas!(childd, locked, ch, Int32(-2)) == ch  # try to lock
                    patch = Int32(-1)
                    oc = 4 * ch
                    chx, chy, chz = posMassd[oc+1], posMassd[oc+2], posMassd[oc+3]
                    # create new cell(s) and insert the old and new bodies
                    while true
                        depth += I1
                        cell = JACC.@atomic :monotonic bottomd[1] -= I1
                        if patch != -1
                            childd[n*8+j+1] = cell
                        end
                        patch = max(patch, cell)

                        j = Int32(0)
                        if x < chx; j = I1; end
                        if y < chy; j |= Int32(2); end
                        if z < chz; j |= Int32(4); end
                        childd[cell*8+j+1] = ch

                        n = cell
                        r *= 0.5f0
                        dx = dy = dz = -r
                        j = Int32(0)
                        if x < px; j = I1; dx = r; end
                        if y < py; j |= Int32(2); dy = r; end
                        if z < pz; j |= Int32(4); dz = r; end
                        x += dx
                        y += dy
                        z += dz

                        ch = childd[n*8+j+1]
                        ch >= 0 || break  # repeat until the two bodies are different children
                    end
                    childd[n*8+j+1] = i
                    # unlock: publishes the new cells
                    JACC.@atomic childd[locked] = patch
                    i += nitems  # move on to next body
                    newbody = true
                end
            end
        end
    end
    return nothing
end

struct CompareSwap
    cmp::Int32
end
@inline (c::CompareSwap)(old::Int32, new::Int32) = old == c.cmp ? new : old
@inline atomic_cas!(a, i, cmp::Int32, new::Int32) =
    (JACC.@atomic :monotonic a[i] CompareSwap(cmp) new).first

@inline function clear2(it, nnodesd, startd, posMassd, bottomd)
    k = (it - 1) % Int32
    @inbounds if k >= bottomd[1] && k < nnodesd
        posMassd[4k+4] = -1.0f0
        startd[k+1] = -1
    end
    return nothing
end

# Gives the calling item the next ticket (0-based). Tickets 0 .. ncells-1 are
# cells; each of the launch's nitems items ends by drawing one ticket past them,
# and the last of those draws resets the counter for the next launch.
@inline function take_ticket!(ctrd, c, ncells, nitems)
    t = (JACC.@atomic :monotonic ctrd[c] += I1) - I1
    if t == ncells + nitems - I1
        JACC.@atomic :monotonic ctrd[c] = Int32(0)
    end
    return t
end

#
# compute center of mass
#
@inline function summarization(it, nitems, nnodesd, nbodiesd, countd, childd, posMassd, bottomd, ctrd)
    bottom = @inbounds bottomd[1]
    ncells = nnodesd + I1 - bottom
    # cells are taken from the bottom up: a cell's children have lower indices
    t = take_ticket!(ctrd, 2, ncells, nitems)
    @inbounds while t < ncells
        k = bottom + t
        ready = true
        for c in 1:8
            ch = childd[k*8+c]
            if ch >= nbodiesd && (JACC.@atomic :acquire posMassd[4ch+4]) < 0.0f0
                ready = false
            end
        end
        if ready
            # all children are ready
            cm = 0.0f0
            px = 0.0f0
            py = 0.0f0
            pz = 0.0f0
            cnt = Int32(0)
            for c in 1:8
                ch = childd[k*8+c]
                if ch >= 0
                    o = 4ch
                    chx, chy, chz, m = posMassd[o+1], posMassd[o+2], posMassd[o+3], posMassd[o+4]
                    if ch >= nbodiesd  # count bodies (needed later)
                        cnt += countd[ch+1]
                    else
                        cnt += I1
                    end
                    # add child's contribution
                    cm += m
                    px = muladd(chx, m, px)
                    py = muladd(chy, m, py)
                    pz = muladd(chz, m, pz)
                end
            end
            countd[k+1] = cnt
            m = 1.0f0 / cm
            posMassd[4k+1] = px * m
            posMassd[4k+2] = py * m
            posMassd[4k+3] = pz * m
            JACC.@atomic :release posMassd[4k+4] = cm
            t = take_ticket!(ctrd, 2, ncells, nitems)  # move on to next cell
        end
    end
end

#
# sort bodies
#
@inline function sort_kernel(it, nitems, nnodesd, nbodiesd, sortd, countd, startd, childd, bottomd, ctrd)
    bottom = @inbounds bottomd[1]
    ncells = nnodesd + I1 - bottom
    # cells are taken from the root down: a cell's parent has a higher index
    t = take_ticket!(ctrd, 3, ncells, nitems)
    while t < ncells
        k = nnodesd - t
        start = JACC.@atomic :acquire startd[k+1]
        start < 0 && continue
        j = Int32(0)
        @inbounds for i in Int32(0):Int32(7)
            ch = childd[k*8+i+1]
            if ch >= 0
                if i != j
                    # move children to front (needed later for speed)
                    childd[k*8+i+1] = -1
                    childd[k*8+j+1] = ch
                end
                j += I1
                if ch >= nbodiesd
                    # child is a cell
                    JACC.@atomic :release startd[ch+1] = start  # set start ID of child
                    start += countd[ch+1]  # add #bodies in subtree
                else
                    # child is a body
                    sortd[start+1] = ch  # record body in 'sorted' array
                    start += I1
                end
            end
        end
        t = take_ticket!(ctrd, 3, ncells, nitems)  # move on to next cell
    end
    return nothing
end

#
# compute force
#
# __all_sync(0xffffffff, tmp >= dq[depth]) of the CUDA code: the cell is far
# enough away only if it is for every body of the item's warp (the 32
# consecutive sorted bodies; lanes past nbodies have exited). Every item of a
# warp evaluates the same vote, so they all follow the same traversal, as in
# the original (a per-item test was 4x slower: diverged traversals).
# `box` bounds the warp's bodies: its distance to the cell is at most every
# lane's distance (same rounded formula, monotonic), so when the box is far,
# all lanes are, and the 32-lane loop is skipped.
@inline function all_far(sortd, posMassd, nbodiesd, k, pnx, pny, pnz, epssqd, dq, box)
    bminx, bminy, bminz, bmaxx, bmaxy, bmaxz = box
    dx = pnx > bmaxx ? pnx - bmaxx : pnx < bminx ? bminx - pnx : 0.0f0
    dy = pny > bmaxy ? pny - bmaxy : pny < bminy ? bminy - pny : 0.0f0
    dz = pnz > bmaxz ? pnz - bmaxz : pnz < bminz ? bminz - pnz : 0.0f0
    muladd(dx, dx, muladd(dy, dy, muladd(dz, dz, epssqd))) >= dq && return true
    k0 = k - k % WARPSIZE
    @inbounds for kk in k0:min(k0 + WARPSIZE, nbodiesd) - I1
        o = 4 * sortd[kk+1]
        dx = pnx - posMassd[o+1]
        dy = pny - posMassd[o+2]
        dz = pnz - posMassd[o+3]
        muladd(dx, dx, muladd(dy, dy, muladd(dz, dz, epssqd))) >= dq || return false
    end
    return true
end

@inline function warp_box(sortd, posMassd, nbodiesd, k)
    k0 = k - k % WARPSIZE
    o = @inbounds 4 * sortd[k0+1]
    bminx = bmaxx = @inbounds posMassd[o+1]
    bminy = bmaxy = @inbounds posMassd[o+2]
    bminz = bmaxz = @inbounds posMassd[o+3]
    @inbounds for kk in k0+I1:min(k0 + WARPSIZE, nbodiesd) - I1
        o = 4 * sortd[kk+1]
        x, y, z = posMassd[o+1], posMassd[o+2], posMassd[o+3]
        bminx = min(bminx, x); bmaxx = max(bmaxx, x)
        bminy = min(bminy, y); bmaxy = max(bmaxy, y)
        bminz = min(bminz, z); bmaxz = max(bmaxz, z)
    end
    return (bminx, bminy, bminz, bmaxx, bmaxy, bmaxz)
end

@inline function force_calculation(it, nnodesd, nbodiesd, dthfd, itolsqd, epssqd, sortd, childd,
                                   posMassd, veld, accVeld, radiusd, stepd, stackd)
    @inbounds begin
        tmp = radiusd[1] * 2
        dqb = tmp * tmp * itolsqd  # dq[depth] without epssq; scaled by 1/4 per level
        k = (it - 1) % Int32
        i = sortd[k+1]  # get permuted/sorted index
        o = 4i
        pix, piy, piz = posMassd[o+1], posMassd[o+2], posMassd[o+3]
        ax = 0.0f0
        ay = 0.0f0
        az = 0.0f0
        box = warp_box(sortd, posMassd, nbodiesd, k)

        # per-item stack: (pos, node) of level d at stackd[2*(d*nbodies + k) + 1:2]
        sp(d) = 2 * (d * nbodiesd + k)
        depth = Int32(0)
        stackd[sp(depth)+1] = 0
        stackd[sp(depth)+2] = nnodesd * 8
        while true
            # stack is not empty
            pd = stackd[sp(depth)+1]
            nd = stackd[sp(depth)+2]
            while pd < 8
                # node on top of stack has more children to process
                n = childd[nd+pd+1]  # load child pointer
                pd += I1
                if n >= 0
                    on = 4n
                    pnx, pny, pnz, pnw = posMassd[on+1], posMassd[on+2], posMassd[on+3], posMassd[on+4]
                    dx = pnx - pix
                    dy = pny - piy
                    dz = pnz - piz
                    tmp = muladd(dx, dx, muladd(dy, dy, muladd(dz, dz, epssqd)))  # distance squared (plus softening)
                    if n < nbodiesd || (tmp >= dqb + epssqd && all_far(sortd, posMassd, nbodiesd, k, pnx, pny, pnz, epssqd, dqb + epssqd, box))
                        # check if all threads agree that cell is far enough away (or is a body)
                        tmp = @fastmath 1.0f0 / sqrt(tmp)  # rsqrtf
                        tmp = pnw * tmp * tmp * tmp
                        ax = muladd(dx, tmp, ax)
                        ay = muladd(dy, tmp, ay)
                        az = muladd(dz, tmp, az)
                    else
                        # push cell onto stack
                        stackd[sp(depth)+1] = pd
                        stackd[sp(depth)+2] = nd
                        depth += I1
                        dqb *= 0.25f0
                        pd = Int32(0)
                        nd = n * 8
                    end
                else
                    pd = Int32(8)  # early out because all remaining children are also zero
                end
            end
            depth -= I1  # done with this level
            depth >= 0 || break
            dqb *= 4.0f0
        end

        o = 4i
        accx, accy, accz, accw = accVeld[o+1], accVeld[o+2], accVeld[o+3], accVeld[o+4]
        if stepd[1] > 0
            # update velocity
            veld[2i+1] = muladd(ax - accx, dthfd, veld[2i+1])
            veld[2i+2] = muladd(ay - accy, dthfd, veld[2i+2])
            accw = muladd(az - accz, dthfd, accw)
        end
        # save computed acceleration
        accVeld[o+1] = ax
        accVeld[o+2] = ay
        accVeld[o+3] = az
        accVeld[o+4] = accw
    end
    return nothing
end

#
# advance bodies
#
@inline function integration(it, dtimed, dthfd, posMass, veld, accVeld)
    i = (it - 1) % Int32
    @inbounds begin
        o = 4i
        dvelx = accVeld[o+1] * dthfd
        dvely = accVeld[o+2] * dthfd
        dvelz = accVeld[o+3] * dthfd

        velhx = veld[2i+1] + dvelx
        velhy = veld[2i+2] + dvely
        velhz = accVeld[o+4] + dvelz

        posMass[o+1] = muladd(velhx, dtimed, posMass[o+1])
        posMass[o+2] = muladd(velhy, dtimed, posMass[o+2])
        posMass[o+3] = muladd(velhz, dtimed, posMass[o+3])

        veld[2i+1] = velhx + dvelx
        veld[2i+2] = velhy + dvely
        accVeld[o+4] = velhz + dvelz
    end
    return nothing
end

pfor(n, f, args...; threads = THREADS) =
    JACC.parallel_for(range = n, f = f, args = args, sync = false, threads = threads, shmem_size = 0)

function run_steps(timesteps, nnodes, nbodies, blocks, dtime, dthf, itolsq, epssq, d)
    (; child, vel, accVel, count, start, sort, posMass, box, step, bottom, ctr, radius, stack) = d
    nitems1 = Int32(min(nbodies, blocks * FACTOR1 * THREADS))
    for _ in 1:timesteps
        pfor(nitems1, bounding_box, nitems1, nnodes, nbodies, start, child, posMass,
             box, radius, bottom, step, ctr)
        pfor(8 * (nnodes - nbodies), clear1, nbodies, child)
        pfor(nitems1, tree_building, nitems1, nnodes, nbodies, child, posMass, radius, bottom)
        pfor(nnodes, clear2, nnodes, start, posMass, bottom)
        pfor(nitems1, summarization, nitems1, nnodes, nbodies, count, child, posMass, bottom, ctr)
        pfor(nitems1, sort_kernel, nitems1, nnodes, nbodies, sort, count, start, child, bottom, ctr)
        pfor(nbodies, force_calculation, nnodes, nbodies, dthf, itolsq, epssq, sort, child,
             posMass, vel, accVel, radius, step, stack)
        pfor(nbodies, integration, dtime, dthf, posMass, vel, accVel)
    end
end

# random number generator (https://github.com/staceyson/splash2/blob/master/codes/apps/barnes/util.C)
const randx = Ref{Int64}(7)
function drnd()
    lastrand = randx[]
    randx[] = (1103515245 * randx[] + 12345) & 0x7FFFFFFF
    return Float64(lastrand) / 2147483648.0
end

function device_state(nnodes, nbodies, posMass, vel, accVel)
    n1 = nnodes + 1
    pad(h, w) = (a = zeros(Float32, w * n1); a[1:length(h)] .= h; JACC.array(a))
    return (child = JACC.zeros(Int32, 8 * n1), vel = pad(vel, 2), accVel = pad(accVel, 4),
            count = JACC.zeros(Int32, n1), start = JACC.zeros(Int32, n1), sort = JACC.zeros(Int32, n1),
            posMass = pad(posMass, 4),
            box = JACC.array(Int32[typemax(Int32), typemax(Int32), typemax(Int32),
                                   typemin(Int32), typemin(Int32), typemin(Int32)]),
            step = JACC.array(Int32[-1]),  # InitializationKernel
            bottom = JACC.zeros(Int32, 1), ctr = JACC.zeros(Int32, 3), radius = JACC.zeros(Float32, 1),
            stack = JACC.zeros(Int32, 2 * MAXDEPTH * nbodies))
end

function main(args)
    println("ECL-BH v4.5")
    println("Copyright (c) 2010-2020 Texas State University")
    if length(args) != 2
        println(stderr, "\narguments: number_of_bodies number_of_timesteps")
        exit(255)
    end
    nbodies = parse(Int32, args[1])
    if nbodies < 1
        @printf(stderr, "nbodies is too small: %d\n", nbodies)
        exit(255)
    end
    if nbodies > (1 << 30)
        @printf(stderr, "nbodies is too large: %d\n", nbodies)
        exit(255)
    end
    timesteps = parse(Int, args[2])
    if timesteps < 0
        @printf(stderr, "the number of steps should be positive: %d\n", timesteps)
        exit(255)
    end

    # the number of thread blocks may be adjusted for higher performance
    blocks = 24
    nnodes = nbodies * Int32(2)
    if nnodes < 1024 * blocks
        nnodes = Int32(1024 * blocks)
    end
    while (nnodes & (WARPSIZE - 1)) != 0
        nnodes += I1
    end
    nnodes -= I1

    dtime = 0.025f0
    dthf = dtime * 0.5f0
    epssq = Float32(0.05 * 0.05)
    itolsq = Float32(1.0f0 / (0.5 * 0.5))

    @printf("configuration: %d bodies, %d time steps\n", nbodies, timesteps)

    # initialize host memory (https://github.com/staceyson/splash2/blob/master/codes/apps/barnes/code.C)
    posMass = zeros(Float32, 4 * nbodies)
    vel = zeros(Float32, 2 * nbodies)
    accVel = zeros(Float32, 4 * nbodies)
    rsc = (3 * 3.1415926535897932384626433832795) / 16
    vsc = sqrt(1.0 / rsc)
    for i in 0:nbodies-1
        posMass[4i+4] = 1.0f0 / nbodies
        r = 1.0 / sqrt((drnd() * 0.999)^(-2.0 / 3.0) - 1.0)
        local x, y, z, sq
        while true
            x = drnd() * 2.0 - 1.0
            y = drnd() * 2.0 - 1.0
            z = drnd() * 2.0 - 1.0
            sq = x * x + y * y + z * z
            sq > 1.0 || break
        end
        scale = rsc * r / sqrt(sq)
        posMass[4i+1] = x * scale
        posMass[4i+2] = y * scale
        posMass[4i+3] = z * scale

        while true
            x = drnd()
            y = drnd() * 0.1
            y > x * x * (1 - x * x)^3.5 || break
        end
        v = x * sqrt(2.0 / sqrt(1 + r * r))
        while true
            x = drnd() * 2.0 - 1.0
            y = drnd() * 2.0 - 1.0
            z = drnd() * 2.0 - 1.0
            sq = x * x + y * y + z * z
            sq > 1.0 || break
        end
        scale = vsc * v / sqrt(sq)
        vel[2i+1] = x * scale
        vel[2i+2] = y * scale
        accVel[4i+4] = z * scale
    end

    # JIT warm-up: one time step on a scratch copy of the state
    run_steps(1, nnodes, nbodies, blocks, dtime, dthf, itolsq, epssq,
              device_state(nnodes, nbodies, posMass, vel, accVel))
    JACC.synchronize()

    d = device_state(nnodes, nbodies, posMass, vel, accVel)
    runtime = elapsed_ns() do
        run_steps(timesteps, nnodes, nbodies, blocks, dtime, dthf, itolsq, epssq, d)
    end
    @printf("Total kernel execution time: %.4f s\n", runtime * 1e-9)

    if get(ENV, "DEBUG", "") == "yes"  # the original's #ifdef DEBUG output
        accVel = Array(d.accVel); vel = Array(d.vel); posMass = Array(d.posMass)
        for i in 0:nbodies-1
            @printf("%d: %.2e %.2e %.2e\n", i, posMass[4i+1], posMass[4i+2], posMass[4i+3])
            @printf("%d: %.2e %.2e %.2e %.2e\n", i, accVel[4i+1], accVel[4i+2], accVel[4i+3], accVel[4i+4])
            @printf("%d: %.2e %.2e\n", i, vel[2i+1], vel[2i+2])
        end
    end
end

main(ARGS)
