# grep: match every line of a file against a regular expression with
# Thompson's NFA simulation, one work item per line.
# Ported from grep-omp / grep-cuda.
# Usage: julia --project=../jacc-common main.jl [-t] [-v] [-p] [-s] -f <file> <pattern>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const ANY = 0x15
const CONCATENATE = 0x1b
const ALTERNATE = 0x04
const QUESTION = 0x02
const STAR = 0x03
const PLUS = 0x01
const PAREN_OPEN = 0x05
const PAREN_CLOSE = 0x06

const Match = Int32(256)
const Split = Int32(257)
const Any = Int32(258)

const BUFFER_SIZE = 8000
const MAXSTATE = 100              # the kernel's __shared__ State s[100]
const MATCH_ID = Int32(127)       # bit of the match state in the state sets
const NSTATE_SLOTS = 128

# ---------------------------------------------------------------------------
# Regex -> postfix -> NFA. The same code runs on the host (checks, -p, -v)
# and in the one-work-item compile kernel. Byte strings are 0-terminated
# arrays; "pointers" are 0-based indices + 1, 0 meaning NULL.

# pre2post / re2post: infix (simplified) to postfix with explicit CONCATENATE.
@inline function pre2post!(re, buf, paren)
    len = Int32(0)
    while re[len + 1] != 0x00
        len += Int32(1)
    end
    len >= BUFFER_SIZE ÷ 2 && return false
    p = Int32(0)
    dst = Int32(0)
    nalt = Int32(0)
    natom = Int32(0)
    r = Int32(0)
    while (ch = re[r + 1]) != 0x00
        if ch == PAREN_OPEN
            if natom > 1
                natom -= Int32(1)
                buf[dst + 1] = CONCATENATE; dst += Int32(1)
            end
            p >= 100 && return false
            paren[2p + 1] = nalt
            paren[2p + 2] = natom
            p += Int32(1)
            nalt = Int32(0)
            natom = Int32(0)
        elseif ch == ALTERNATE
            natom == 0 && return false
            while (natom -= Int32(1)) > 0
                buf[dst + 1] = CONCATENATE; dst += Int32(1)
            end
            nalt += Int32(1)
        elseif ch == PAREN_CLOSE
            p == 0 && return false
            natom == 0 && return false
            while (natom -= Int32(1)) > 0
                buf[dst + 1] = CONCATENATE; dst += Int32(1)
            end
            while nalt > 0
                buf[dst + 1] = ALTERNATE; dst += Int32(1)
                nalt -= Int32(1)
            end
            p -= Int32(1)
            nalt = paren[2p + 1]
            natom = paren[2p + 2]
            natom += Int32(1)
        elseif ch == STAR || ch == PLUS || ch == QUESTION
            natom == 0 && return false
            buf[dst + 1] = ch; dst += Int32(1)
        else
            if natom > 1
                natom -= Int32(1)
                buf[dst + 1] = CONCATENATE; dst += Int32(1)
            end
            buf[dst + 1] = ch; dst += Int32(1)
            natom += Int32(1)
        end
        r += Int32(1)
    end
    p != 0 && return false
    while (natom -= Int32(1)) > 0
        buf[dst + 1] = CONCATENATE; dst += Int32(1)
    end
    while nalt > 0
        buf[dst + 1] = ALTERNATE; dst += Int32(1)
        nalt -= Int32(1)
    end
    buf[dst + 1] = 0x00
    return true
end

# State s (0-based): st_c[s+1]; out in outs[2s+1], out1 in outs[2s+2]. A
# list pointer is slot+1; the slots double as list storage (Ptrlist union).
@inline function pstate!(st_c, outs, n, c, out, out1)
    st_c[n + 1] = c
    outs[2n + 1] = out
    outs[2n + 2] = out1
    return n + Int32(1)       # pointer to the new state; also the new count
end

@inline function ppatch!(outs, l, s)
    while l != 0
        nxt = outs[l]
        outs[l] = s
        l = nxt
    end
end

@inline function pappend!(outs, l1, l2)
    old = l1
    while outs[l1] != 0
        l1 = outs[l1]
    end
    outs[l1] = l2
    return old
end

# ppost2nfa: returns (start pointer, number of states); start 0 on failure
# or when the NFA needs more than MAXSTATE states (the original then writes
# past its shared State array).
@inline function post2nfa!(post, st_c, outs, stack)
    sp = Int32(0)
    n = Int32(0)
    k = Int32(0)
    while (ch = post[k + 1]) != 0x00
        if ch == CONCATENATE
            sp -= Int32(2)
            sp < 0 && return Int32(0), n
            e1s = stack[2sp + 1]; e1o = stack[2sp + 2]
            e2s = stack[2sp + 3]; e2o = stack[2sp + 4]
            ppatch!(outs, e1o, e2s)
            stack[2sp + 1] = e1s; stack[2sp + 2] = e2o
            sp += Int32(1)
        elseif ch == ALTERNATE
            sp -= Int32(2)
            sp < 0 && return Int32(0), n
            e1s = stack[2sp + 1]; e1o = stack[2sp + 2]
            e2s = stack[2sp + 3]; e2o = stack[2sp + 4]
            n >= MAXSTATE && return Int32(0), Int32(-1)
            s = pstate!(st_c, outs, n, Split, e1s, e2s); n = s
            stack[2sp + 1] = s; stack[2sp + 2] = pappend!(outs, e1o, e2o)
            sp += Int32(1)
        elseif ch == QUESTION || ch == STAR || ch == PLUS
            sp -= Int32(1)
            sp < 0 && return Int32(0), n
            es = stack[2sp + 1]; eo = stack[2sp + 2]
            n >= MAXSTATE && return Int32(0), Int32(-1)
            s = pstate!(st_c, outs, n, Split, es, Int32(0)); n = s
            slot1 = 2s              # &s->out1, as a list pointer
            outs[slot1] = Int32(0)
            if ch == QUESTION
                stack[2sp + 1] = s; stack[2sp + 2] = pappend!(outs, eo, slot1)
            elseif ch == STAR
                ppatch!(outs, eo, s)
                stack[2sp + 1] = s; stack[2sp + 2] = slot1
            else
                ppatch!(outs, eo, s)
                stack[2sp + 1] = es; stack[2sp + 2] = slot1
            end
            sp += Int32(1)
        else
            n >= MAXSTATE && return Int32(0), Int32(-1)
            c = ch == ANY ? Any : Int32(reinterpret(Int8, ch))   # C char is signed
            s = pstate!(st_c, outs, n, c, Int32(0), Int32(0)); n = s
            slot0 = 2s - Int32(1)   # &s->out
            outs[slot0] = Int32(0)
            sp >= 1000 && return Int32(0), n
            stack[2sp + 1] = s; stack[2sp + 2] = slot0
            sp += Int32(1)
        end
        k += Int32(1)
    end
    sp -= Int32(1)
    sp < 0 && return Int32(0), n
    sp != 0 && return Int32(0), n
    es = stack[1]; eo = stack[2]
    ppatch!(outs, eo, MATCH_ID + Int32(1))
    return es, n
end

@inline bitof(s) = UInt128(1) << (s & Int32(127))
@inline closure_of(clos, ptr) = ptr == 0 ? UInt128(0) : @inbounds(clos[ptr])

# One work item: the CUDA kernel's per-block NFA build (thread 0 of each
# block), done once. Also folds each state's unlabeled-arrow closure into a
# bit set (what paddstate's DFS adds) for the matcher.
function compile_kernel(i, re, buf, paren, stack, st_c, outs, clos, meta)
    pre2post!(re, buf, paren)     # result ignored, as in the kernel
    start, n = post2nfa!(buf, st_c, outs, stack)
    st_c[MATCH_ID + 1] = Match
    clos[MATCH_ID + 1] = bitof(MATCH_ID)
    n = max(n, Int32(0))
    for s in Int32(0):(n - Int32(1))
        clos[s + 1] = UInt128(0)
    end
    changed = true
    while changed
        changed = false
        for s in Int32(0):(n - Int32(1))
            v = st_c[s + 1] == Split ?
                closure_of(clos, outs[2s + 1]) | closure_of(clos, outs[2s + 2]) : bitof(s)
            if v != clos[s + 1]
                clos[s + 1] = v
                changed = true
            end
        end
    end
    meta[1] = start
    meta[2] = n
    return nothing
end

# panypmatch: the state lists of the original as bit sets (same states,
# without the duplicates the original's lists can hold).
@inline function match_kernel(i, line, table, st_c, outs, clos, meta, result)
    @inbounds begin
        p = table[i] + Int32(1)
        cl = closure_of(clos, meta[1])
        while (b = line[p]) != 0x00
            c = Int32(b)
            nl = UInt128(0)
            m = cl
            while m != 0
                s = trailing_zeros(m) % Int32
                m &= m - UInt128(1)
                sc = st_c[s + 1]
                if sc == c || sc == Any
                    nl |= closure_of(clos, outs[2s + 1])
                end
            end
            cl = nl
            p += Int32(1)
        end
        result[i] = (cl >> 127) % UInt8
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Host side

function usage(progname)
    @printf("Usage: %s [options] [pattern] \n", progname)
    @printf("Program Options:\n")
    @printf("  -v  Visualize the NFA then exit\n")
    @printf("  -p  View postfix expression then exit\n")
    @printf("  -s  View simplified expression then exit\n")
    @printf("  -t  Print timing data\n")
    @printf("  -f <FILE> --file Input file to be matched\n")
    @printf("  -r <FILE> --regex Input file with regexs\n")
    @printf("  -? This message\n")
    @printf("[pattern] required only if -r or --regex is not used\n")
end

# simplifyRe: escapes, '.', operators and [a-b] ranges to the internal codes.
# The original's insertion for \t \n \d \w \s copies 3 bytes past its buffer
# (uninitialised, then processed as regex characters); they are taken as 0.
function simplify_re(complex::Vector{UInt8})
    cre = copy(complex)
    at(k) = 1 <= k + 1 <= length(cre) ? cre[k + 1] : 0x00
    out = UInt8[]
    i = 0
    while i < length(cre)
        ch = cre[i + 1]
        if ch == UInt8('\\')
            e = at(i + 1)
            ins = e == UInt8('t') ? "\t" : e == UInt8('n') ? "\n" : e == UInt8('d') ? "[0-9]" :
                  e == UInt8('w') ? "([a-z]|[A-Z]|_)" : e == UInt8('s') ? "( |\t|\n)" : nothing
            if ins === nothing
                push!(out, e)
                i += 1
            else
                cre = vcat(cre[1:i], codeunits(ins), cre[i + 3:end], zeros(UInt8, 3))
                i -= 1
            end
        elseif ch == UInt8('.')
            push!(out, ANY)
        elseif ch == UInt8('+')
            push!(out, PLUS)
        elseif ch == UInt8('?')
            push!(out, QUESTION)
        elseif ch == UInt8('*')
            push!(out, STAR)
        elseif ch == UInt8('|')
            push!(out, ALTERNATE)
        elseif ch == UInt8('(')
            push!(out, PAREN_OPEN)
        elseif ch == UInt8(')')
            push!(out, PAREN_CLOSE)
        elseif ch == UInt8('[')
            a, b = reinterpret(Int8, at(i + 1)), reinterpret(Int8, at(i + 3))
            if at(i + 4) != UInt8(']') || at(i + 2) != UInt8('-') || a > b || a <= 0x20
                @printf(stderr, "Invalid range at character %d\n", i)
                exit(1)
            end
            push!(out, PAREN_OPEN, UInt8(a))
            for k in (a + 1):b
                push!(out, ALTERNATE, UInt8(k))
            end
            push!(out, PAREN_CLOSE)
            i += 4
        else
            push!(out, ch)
        end
        i += 1
    end
    k = findfirst(==(0x00), out)   # the C string ends at the first 0
    k === nothing || resize!(out, k - 1)
    return push!(out, 0x00)
end

function stringify_regex(re)
    m = Dict(ANY => '.', CONCATENATE => '`', ALTERNATE => '|', QUESTION => '?',
             STAR => '*', PLUS => '+', PAREN_OPEN => '(', PAREN_CLOSE => ')')
    io = IOBuffer()
    for b in re
        b == 0x00 && break
        haskey(m, b) ? print(io, m[b]) : write(io, b)
    end
    return String(take!(io))
end

function re2post(re)
    buf = zeros(UInt8, BUFFER_SIZE)
    pre2post!(re, buf, zeros(Int32, 200)) || return nothing
    return buf
end

function visualize_nfa(post)
    st_c = zeros(Int32, NSTATE_SLOTS)
    outs = zeros(Int32, 2NSTATE_SLOTS)
    start, _ = post2nfa!(post, st_c, outs, zeros(Int32, 2000))
    st_c[MATCH_ID + 1] = Match
    seen = Set{Int32}()
    id(p) = p == 0 ? -1 : p == MATCH_ID + 1 ? 0 : Int(p)    # host ids: 1.., match state 0
    function help(p)
        p == 0 && return
        p in seen && return
        push!(seen, p)
        c = st_c[p]
        data = c == Match ? "Match" : c == Split ? "Split" : c == Any ? "Any" : "Char " * Char(UInt8(c & 0xff))
        o, o1 = p == MATCH_ID + 1 ? (0, 0) : (outs[2p - 1], outs[2p])
        @printf("{ \"id\": \"%d\", \"data\":\"%s\", \"out\":\"%d\", \"out1\":\"%d\" \n},", id(p), data, id(o), id(o1))
        help(o)
        help(o1)
    end
    print("[")
    help(start)
    print("]\n")
end

# getopt_long_only("tvpsf:r:?") with GNU argument permutation: options first,
# then the non-option arguments in order.
function parse_cmdline(args)
    if length(args) + 1 < 3
        usage(PROGRAM_FILE)
        exit(0)
    end
    longs = Dict("help" => '?', "postfix" => 'p', "simplified" => 's', "visualize" => 'v',
                 "file" => 'f', "regex" => 'r', "time" => 't')
    opts = String[]
    rest = String[]
    flags = Dict('v' => 0, 'p' => 0, 't' => 0, 's' => 0)
    fileName = nothing
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "--"
            append!(rest, args[(k + 1):end])
            break
        elseif length(a) >= 2 && a[1] == '-'
            name = lstrip(a, '-')
            name, val = occursin('=', name) ? split(name, '=', limit = 2) : (name, nothing)
            o = haskey(longs, name) ? longs[name] : (length(name) == 1 && name[1] in "tvpsfr?") ? name[1] : '?'
            push!(opts, a)
            if o in "fr" && val === nothing
                k += 1
                k <= length(args) || (usage(PROGRAM_FILE); exit(0))
                val = args[k]
                push!(opts, val)
            end
            if o == 'f'
                fileName = String(val)
            elseif haskey(flags, o)
                flags[o] = 1
            elseif o == '?'
                usage(PROGRAM_FILE)
                exit(0)
            end
        else
            push!(rest, a)
        end
        k += 1
    end
    return ["main"; opts; rest], flags, fileName
end

function check_cmdline(args)
    argv, flags, fileName = parse_cmdline(args)
    regexIndex = 1 + flags['v'] + flags['p'] + flags['t'] + flags['s'] + 2
    if length(argv) <= regexIndex
        usage(PROGRAM_FILE)
        exit(0)
    end
    re = simplify_re(Vector{UInt8}(argv[regexIndex + 1]))
    post = re2post(re)
    if post === nothing
        @printf(stderr, "bad regexp %s\n", argv[regexIndex + 1])
        return argv, 1, flags, fileName       # the original goes on with argv[1]
    end
    _, n = post2nfa!(post, zeros(Int32, NSTATE_SLOTS), zeros(Int32, 2NSTATE_SLOTS), zeros(Int32, 2000))
    if n < 0   # the original would write past its __shared__ State s[100]
        @printf(stderr, "regexp %s needs more than %d NFA states\n", argv[regexIndex + 1], MAXSTATE)
        exit(1)
    end
    if flags['s'] == 1
        @printf("\nSimplified Regex: %s\n", stringify_regex(re))
        exit(0)
    end
    if flags['p'] == 1
        @printf("\nPostfix buffer: %s\n", stringify_regex(post))
        exit(0)
    end
    if flags['v'] == 1
        visualize_nfa(post)
        exit(0)
    end
    return argv, regexIndex, flags, fileName
end

struct Scratch{A, B, C, D}
    buf::A
    paren::B
    stack::B
    st_c::B
    outs::B
    clos::C
    meta::B
    re::D
end

function make_scratch(re)
    Scratch(JACC.zeros(UInt8, BUFFER_SIZE), JACC.zeros(Int32, 200), JACC.zeros(Int32, 2000),
            JACC.zeros(Int32, NSTATE_SLOTS), JACC.zeros(Int32, 2NSTATE_SLOTS),
            JACC.zeros(UInt128, NSTATE_SLOTS), JACC.zeros(Int32, 2), JACC.array(re))
end

function launch_match(sc::Scratch, device_line, device_table, num_lines, device_result)
    JACC.parallel_for(range = 1, f = compile_kernel,
                      args = (sc.re, sc.buf, sc.paren, sc.stack, sc.st_c, sc.outs, sc.clos, sc.meta),
                      sync = false, shmem_size = 0)
    num_lines > 0 &&
        JACC.parallel_for(range = num_lines, f = match_kernel,
                          args = (device_line, device_table, sc.st_c, sc.outs, sc.clos, sc.meta, device_result),
                          sync = false, shmem_size = 0)
end

run_kernel(sc, line, table, n, res) = elapsed_ns(() -> launch_match(sc, line, table, n, res))

function warmup()
    re = simplify_re(Vector{UInt8}("a*"))
    sc = make_scratch(re)
    line = JACC.array(UInt8[0x61, 0x00])
    table = JACC.array(Int32[0])
    res = JACC.array(UInt8, 1)
    run_kernel(sc, line, table, 1, res)
    @assert Array(res)[1] == 1
end

function main(args)
    argv, regexIndex, flags, fileName = check_cmdline(args)
    timerOn = flags['t'] == 1
    if fileName === nothing
        @printf("Enter a file \n")
        exit(0)
    end
    warmup()   # JIT, before the timers start
    if timerOn
        for x in 1:4
            @printf(devnull, "\n%s time %.4f \n", "X", 0.0)
        end
    end

    startTime = time_ns()
    src = read(fileName)
    k = findfirst(==(0x00), src)        # strlen
    k === nothing || resize!(src, k - 1)
    endReadFile = time_ns()

    re = simplify_re(Vector{UInt8}(argv[regexIndex + 1]))
    sc = make_scratch(re)

    len = length(src)
    table = zeros(Int32, len + 1)
    num_lines = 0
    for i in 0:(len - 1)
        if src[i + 1] == UInt8('\n')
            num_lines += 1
            table[num_lines + 1] = i + 1
            src[i + 1] = 0x00
        end
    end
    # (the original's trailing-newline test reads the byte just set to 0: never true)

    device_table = JACC.array(table[1:max(len, 1)])
    device_line = JACC.array(push!(copy(src), 0x00))
    device_result = JACC.array(UInt8, max(num_lines, 1))
    endSetup = time_ns()

    run_kernel(sc, device_line, device_table, num_lines, device_result)
    endKernel = time_ns()

    host_result = zeros(UInt8, num_lines)
    num_lines > 0 && copyto!(host_result, 1, device_result, 1, num_lines)

    if !timerOn
        io = IOBuffer()
        for i in 1:num_lines
            if host_result[i] == 1
                s = table[i] + 1
                e = findnext(==(0x00), src, s)
                e = e === nothing ? len : e - 1
                write(io, view(src, s:e), UInt8('\n'))
            end
        end
        write(stdout, take!(io))
    end
    endTime = time_ns()

    if timerOn
        @printf("\nReadFile time %.4f \n", (endReadFile - startTime) * 1e-9)
        @printf("\nDevice setup time %.4f \n", (endSetup - endReadFile) * 1e-9)
        @printf("\nKernel execution Time %.4f \n", (endKernel - endSetup) * 1e-9)
        @printf("\nTotal time %.4f \n\n", (endTime - startTime) * 1e-9)
    end
    return 0
end

exit(main(ARGS))
