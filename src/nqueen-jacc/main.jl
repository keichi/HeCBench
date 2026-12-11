# nqueen: count N-queens solutions with a backtracking DFS per board prefix.
# Ported from nqueen-cuda. Usage: julia --project=../jacc-common main.jl <size> <initial depth> <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const QUEENS_BLOCK_SIZE = 128
const EMPTY = Int8(-1)

# Host version (early return), as MCstillLegal; board is 0-based via `get(i)`.
function MCstillLegal(board, r)
    for i in 0:r-1
        board[i+1] == board[r+1] && return false
    end
    ld = Int32(board[r+1]); rd = ld
    for i in r-1:-1:0
        ld -= Int32(1); rd += Int32(1)
        (board[i+1] == ld || board[i+1] == rd) && return false
    end
    return true
end

# Device version: the board of item `idx` lives in column-interleaved scratch
# (char vertice[20] per thread in the original; Int32 elements, Int8 was ~2x
# slower): element k at k*n + idx.
@inline function queens_stillLegal(vert, n, idx, r)
    safe = true
    @inbounds br = vert[r * n + idx]
    @inbounds for i in Int32(0):r-Int32(1)
        if vert[i * n + idx] == br
            safe = false
        end
    end
    ld = Int32(br); rd = Int32(br)
    @inbounds for i in r-Int32(1):Int32(-1):Int32(0)
        ld -= Int32(1); rd += Int32(1)
        b = vert[i * n + idx]
        if b == ld || b == rd
            safe = false
        end
    end
    return safe
end

@inline function BP_queens_root_dfs(i, N, depthGlobal, control, board, vert,
                                    vector_of_tree_size, sols)
    n = Int32(length(control))
    idx = i % Int32  # Int32 index math into the scratch board
    N_l = N
    qtd_solutions_thread = UInt64(0)
    tree_size = UInt64(0)
    @inbounds begin
        for i in Int32(0):N_l-Int32(1)
            vert[i * n + idx] = EMPTY
        end
        flag = control[idx]
        for i in Int32(0):depthGlobal-Int32(1)
            vert[i * n + idx] = board[(idx - 1) * 12 + i + 1]
        end
        depth = depthGlobal
        while true
            v = vert[depth * n + idx] + Int8(1)
            vert[depth * n + idx] = v
            bit_test = UInt32(1) << (v & Int8(31))
            if v == N_l
                vert[depth * n + idx] = EMPTY
            elseif (flag & bit_test) == 0 && queens_stillLegal(vert, n, idx, depth)
                tree_size += UInt64(1)
                flag |= UInt32(1) << (v & Int8(31))
                depth += Int32(1)
                if depth == N_l
                    qtd_solutions_thread += UInt64(1)
                else
                    continue  # depth >= depthGlobal holds
                end
            else
                continue
            end
            depth -= Int32(1)
            flag &= ~(UInt32(1) << (vert[depth * n + idx] & Int8(31)))
            depth >= depthGlobal || break
        end
        sols[idx] = qtd_solutions_thread
        vector_of_tree_size[idx] = tree_size
    end
    return nothing
end

function BP_queens_prefixes(size, initialDepth, control, board)
    flag = UInt32(0)
    vertice = fill(EMPTY, 20)
    local_tree = UInt64(0)
    num_sol = UInt64(0)
    nivel = 0
    while true
        vertice[nivel+1] += Int8(1)
        bit_test = UInt32(1) << vertice[nivel+1]
        if vertice[nivel+1] == size
            vertice[nivel+1] = EMPTY
        elseif MCstillLegal(vertice, nivel) && (flag & bit_test) == 0
            flag |= UInt32(1) << vertice[nivel+1]
            nivel += 1
            local_tree += UInt64(1)
            if nivel == initialDepth
                push!(control, flag)
                b = zeros(Int8, 12)
                b[1:initialDepth] .= vertice[1:initialDepth]
                append!(board, b)
                num_sol += UInt64(1)
            else
                continue
            end
        else
            continue
        end
        nivel -= 1
        nivel >= 0 || break  # the original reads vertice[-1] here before leaving
        flag &= ~(UInt32(1) << vertice[nivel+1])
    end
    return num_sol, local_tree
end

function main(args)
    if length(args) != 3
        @printf("Usage: %s <size> <initial depth> <repeat>\n", PROGRAM_FILE)
        exit(1)
    end
    size = parse(Int16, args[1])
    initialDepth = parse(Int32, args[2])
    repeat = parse(Int32, args[3])
    @printf("\n### Initial depth: %d - Size: %d:", initialDepth, size)

    control = UInt32[]
    board = Int8[]
    n_explorers, tree_size = BP_queens_prefixes(size, initialDepth, control, board)
    n = Int(n_explorers)

    vector_of_tree_size_h = zeros(UInt64, n)
    solutions_h = zeros(UInt64, n)
    control_d = JACC.array(control)
    board_d = JACC.array(board)
    vert_d = JACC.array(Int32, n * size)
    vector_of_tree_size_d = JACC.array(UInt64, n)
    sols_d = JACC.array(UInt64, n)

    @printf("\n### Regular BP-DFS search. ###\n")

    launch() = JACC.parallel_for(range = n, f = BP_queens_root_dfs,
        args = (Int32(size), initialDepth, control_d, board_d, vert_d,
                vector_of_tree_size_d, sols_d),
        sync = false, threads = QUEENS_BLOCK_SIZE, shmem_size = 0)
    launch()  # JIT warm-up (the original times the first launch too)
    JACC.synchronize()

    t = elapsed_ns() do
        for i in 1:repeat
            launch()
        end
    end
    @printf("Average kernel execution time: %f (s)\n", (t * 1.0f-9) / repeat)

    copyto!(vector_of_tree_size_h, vector_of_tree_size_d)
    copyto!(solutions_h, sols_d)

    @printf("\nTree size: %llu", tree_size)
    qtd_sols_global = UInt64(0)
    for i in 1:n
        solutions_h[i] > 0 && (qtd_sols_global += solutions_h[i])
        vector_of_tree_size_h[i] > 0 && (tree_size += vector_of_tree_size_h[i])
    end
    @printf("\nNumber of solutions found: %llu \nTree size: %llu\n", qtd_sols_global, tree_size)

    if size == 15 && initialDepth == 7
        if qtd_sols_global == 2279184 && tree_size == 171129071
            println("PASS")
        else
            println("FAIL")
        end
    end
end

main(ARGS)
