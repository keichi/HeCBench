# extend2: banded Smith-Waterman extension (BWA ksw_extend2), one sequential work item per call.
# Ported from extend2-omp (offload as in extend2-cuda). Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

check(a, b, s) = a != b && @printf("Error: %s %d %d\n", s, a, b)

struct Extend2Dat
    qlen::Int32
    query::Vector{UInt8}
    tlen::Int32
    target::Vector{UInt8}
    m::Int32
    mat::Vector{Int8}  # char mat[25]
    o_del::Int32
    e_del::Int32
    o_ins::Int32
    e_ins::Int32
    w::Int32
    end_bonus::Int32
    zdrop::Int32
    h0::Int32
    qle::Int32
    tle::Int32
    gtle::Int32
    gscore::Int32
    max_off::Int32
    score::Int32
end

function read_data(fn)
    open(fn) do io
        rd() = read(io, Int32)
        qlen = rd(); query = read(io, qlen)
        tlen = rd(); target = read(io, tlen)
        m = rd(); mat = reinterpret(Int8, read(io, 25))
        o_del, e_del, o_ins, e_ins, w, end_bonus, zdrop, h0 = (rd() for _ in 1:8)
        qle, tle, gtle, gscore, max_off, score = (rd() for _ in 1:6)
        Extend2Dat(qlen, query, tlen, target, m, collect(mat), o_del, e_del, o_ins, e_ins, w,
                   end_bonus, zdrop, h0, qle, tle, gtle, gscore, max_off, score)
    end
end

struct eh_t
    h::Int32
    e::Int32
end

# The whole computation runs in one work item, as kernel_extend2<<<1,1>>>.
# out = (qle, tle, gtle, gscore, max_off, score)
@inline function kernel_extend2(_, query, target, mat, eh, qp, out, qlen::Int32, tlen::Int32, m::Int32,
                        o_del::Int32, e_del::Int32, o_ins::Int32, e_ins::Int32, w::Int32,
                        end_bonus::Int32, zdrop::Int32, h0::Int32)
    @inbounds begin
        oe_del = o_del + e_del
        oe_ins = o_ins + e_ins

        # generate the query profile
        i = Int32(0)
        for k in Int32(0):(m - Int32(1)), j in Int32(0):(qlen - Int32(1))
            qp[i + Int32(1)] = mat[k * m + Int32(query[j + Int32(1)]) + Int32(1)]
            i += Int32(1)
        end

        # fill the first row
        eh[1] = eh_t(h0, eh[1].e)
        eh[2] = eh_t(h0 > oe_ins ? h0 - oe_ins : Int32(0), eh[2].e)
        j = Int32(2)
        while j <= qlen && eh[j].h > e_ins
            eh[j + Int32(1)] = eh_t(eh[j].h - e_ins, eh[j + Int32(1)].e)
            j += Int32(1)
        end

        # adjust $w if it is too large
        max = Int32(0)
        for k in Int32(1):(m * m)  # get the max score
            max = max > mat[k] ? max : Int32(mat[k])
        end
        max_ins = unsafe_trunc(Int32, Float32(qlen * max + end_bonus - o_ins) / e_ins + 1.0f0)
        max_ins = max_ins > Int32(1) ? max_ins : Int32(1)
        w = w < max_ins ? w : max_ins
        max_del = unsafe_trunc(Int32, Float32(qlen * max + end_bonus - o_del) / e_del + 1.0f0)
        max_del = max_del > Int32(1) ? max_del : Int32(1)
        w = w < max_del ? w : max_del
        # DP loop
        max = h0; max_i = max_j = Int32(-1); max_ie = Int32(-1); gscore = Int32(-1)
        max_off = Int32(0)
        beg = Int32(0); en = qlen
        i = Int32(0)
        while i < tlen
            f = Int32(0); mm = Int32(0); mj = Int32(-1)
            q = Int32(target[i + Int32(1)]) * qlen  # offset of q in qp

            # apply the band and the constraint (if provided)
            beg < i - w && (beg = i - w)
            en > i + w + Int32(1) && (en = i + w + Int32(1))
            en > qlen && (en = qlen)

            # compute the first column
            if beg == Int32(0)
                h1 = h0 - (o_del + e_del * (i + Int32(1)))
                h1 < Int32(0) && (h1 = Int32(0))
            else
                h1 = Int32(0)
            end

            j = beg
            while j < en
                p = eh[j + Int32(1)]
                M = p.h; e = p.e  # get H(i-1,j-1) and E(i-1,j)
                ph = h1           # set H(i,j-1) for the next row (stored with e below)
                M = M != Int32(0) ? M + Int32(qp[q + j + Int32(1)]) : Int32(0)
                h = M > e ? M : e
                h = h > f ? h : f
                h1 = h
                mj = mm > h ? mj : j
                mm = mm > h ? mm : h
                t = M - oe_del
                t = t > Int32(0) ? t : Int32(0)
                e -= e_del
                e = e > t ? e : t
                eh[j + Int32(1)] = eh_t(ph, e)  # save E(i+1,j) for the next row
                t = M - oe_ins
                t = t > Int32(0) ? t : Int32(0)
                f -= e_ins
                f = f > t ? f : t
                j += Int32(1)
            end
            eh[en + Int32(1)] = eh_t(h1, Int32(0))
            if j == qlen
                max_ie = gscore > h1 ? max_ie : i
                gscore = gscore > h1 ? gscore : h1
            end
            mm == Int32(0) && break
            if mm > max
                max = mm; max_i = i; max_j = mj
                max_off = max_off > abs(mj - i) ? max_off : abs(mj - i)
            elseif zdrop > Int32(0)
                if i - max_i > mj - max_j
                    max - mm - ((i - max_i) - (mj - max_j)) * e_del > zdrop && break
                else
                    max - mm - ((mj - max_j) - (i - max_i)) * e_ins > zdrop && break
                end
            end
            # update beg and end for the next round
            j = beg
            while j < en && eh[j + Int32(1)].h == Int32(0) && eh[j + Int32(1)].e == Int32(0)
                j += Int32(1)
            end
            beg = j
            j = en
            while j >= beg && eh[j + Int32(1)].h == Int32(0) && eh[j + Int32(1)].e == Int32(0)
                j -= Int32(1)
            end
            en = j + Int32(2) < qlen ? j + Int32(2) : qlen
            i += Int32(1)
        end
        out[1] = max_j + Int32(1)
        out[2] = max_i + Int32(1)
        out[3] = max_ie + Int32(1)
        out[4] = gscore
        out[5] = max_off
        out[6] = max
    end
    return nothing
end

# Offload of one problem; returns the time (ns) of allocation, transfers and kernel.
function extend2(d::Extend2Dat)
    eh = fill(eh_t(0, 0), d.qlen + 1)
    qp = zeros(Int8, d.qlen * d.m)

    start = time_ns()
    d_query = JACC.array(d.query)
    d_target = JACC.array(d.target)
    d_mat = JACC.array(d.mat)
    d_eh = JACC.array(eh)
    d_qp = JACC.array(qp)
    d_out = JACC.zeros(Int32, 6)  # qle, tle, gtle, gscore, max_off, score in one buffer
    JACC.parallel_for(range = 1, f = kernel_extend2, threads = 1, shmem_size = 0,
                      args = (d_query, d_target, d_mat, d_eh, d_qp, d_out, d.qlen, d.tlen, d.m,
                              d.o_del, d.e_del, d.o_ins, d.e_ins, d.w, d.end_bonus, d.zdrop, d.h0))
    qle, tle, gtle, gscore, max_off, score = Array(d_out)
    JACC.synchronize()
    time = time_ns() - start

    check(d.qle, qle, "qle")
    check(d.tle, tle, "tle")
    check(d.gtle, gtle, "gtle")
    check(d.gscore, gscore, "gscore")
    check(d.max_off, max_off, "max_off")
    check(d.score, score, "score")
    return Float32(time)
end

const files = [
    "../extend2-sycl/testdata/extend2-qlen102-tlen297-tsc387439.bin",
    "../extend2-sycl/testdata/extend2-qlen30-tlen55-tsc36010.bin",
    "../extend2-sycl/testdata/extend2-qlen10-tlen210-tsc7696.bin",
    "../extend2-sycl/testdata/extend2-qlen44-tlen227-tsc76141.bin",
    "../extend2-sycl/testdata/extend2-qlen110-tlen310-tsc401739.bin",
    "../extend2-sycl/testdata/extend2-qlen55-tlen181-tsc80496.bin",
    "../extend2-sycl/testdata/extend2-qlen112-tlen291-tsc10951304.bin",
    "../extend2-sycl/testdata/extend2-qlen66-tlen226-tsc149708.bin",
    "../extend2-sycl/testdata/extend2-qlen146-tlen346-tsc547625.bin",
    "../extend2-sycl/testdata/extend2-qlen74-tlen251-tsc200148.bin",
    "../extend2-sycl/testdata/extend2-qlen148-tlen291-tsc426764.bin",
    "../extend2-sycl/testdata/extend2-qlen7-tlen207-tsc4823.bin",
    "../extend2-sycl/testdata/extend2-qlen175-tlen375-tsc654888.bin",
    "../extend2-sycl/testdata/extend2-qlen80-tlen280-tsc236327.bin",
    "../extend2-sycl/testdata/extend2-qlen189-tlen373-tsc650936.bin",
    "../extend2-sycl/testdata/extend2-qlen81-tlen281-tsc256607.bin",
    "../extend2-sycl/testdata/extend2-qlen26-tlen212-tsc28860.bin",
]

function main(args)
    if length(args) != 1
        @printf("Usage: main.jl <repeat>\n")
        exit(1)
    end
    repeat = parse(Int, args[1])

    extend2(read_data(files[1]))  # JIT warm-up (untimed)

    time = 0.0f0
    for f in 0:(repeat - 1)
        d = read_data(files[f % 17 + 1])
        time += extend2(d)
    end
    @printf("Average offload time %f (us)\n", (time * 1.0f-3) / repeat)
end

main(ARGS)
