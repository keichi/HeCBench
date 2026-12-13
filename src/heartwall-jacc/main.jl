# Port of HeCBench heartwall (src/heartwall-cuda) to Julia + JACC.jl.
# One block of NUMBER_THREADS work items per tracked point; the kernel's
# phases work in global scratch arrays separated by __syncthreads, kept as
# JACC.sync_workgroup() with threads = NUMBER_THREADS (no shared memory).
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const NUMBER_THREADS = Int32(256)

# ---------------------------------------------------------------- AVI input
# Minimal reader for what avilib's AVI_open_input_file(.., 1) / AVI_read_frame
# do on this file: video chunks listed in idx1 (offsets from file or movi).
struct AVI
    io::IOStream
    width::Int
    height::Int
    pos::Vector{Int}
    len::Vector{Int}
end

function avi_open(path)
    io = open(path, "r")
    rd32(p) = (seek(io, p); Int(read(io, UInt32)))
    tag(p) = (seek(io, p); String(read(io, 4)))
    tag(0) == "RIFF" && tag(8) == "AVI " || error("Error with AVI_open_input_file: not an AVI")
    fsize = filesize(path)
    width = height = 0
    movi_start = 0
    idx = 0
    nidx = 0
    vtag = ""
    # walk the top level and the hdrl list
    function walk(p, stop)
        while p + 8 <= stop
            t = tag(p)
            n = rd32(p + 4)
            if t == "LIST"
                lt = tag(p + 8)
                if lt == "movi"
                    movi_start = p + 12
                else
                    walk(p + 12, p + 8 + n)
                end
            elseif t == "strh" && tag(p + 8) == "vids" && vtag == ""
                vtag = "00d"  # first video stream: "00db"/"00dc"
            elseif t == "strf" && vtag == "00d" && width == 0
                width = rd32(p + 12)
                height = rd32(p + 16)
            elseif t == "idx1"
                idx = p + 8
                nidx = n ÷ 16
            end
            p += 8 + n + (n & 1)
        end
    end
    walk(12, fsize)
    (movi_start > 0 && idx > 0 && width > 0) || error("Error with AVI_open_input_file")
    ents = [(tag(idx + 16k), rd32(idx + 16k + 8), rd32(idx + 16k + 12)) for k in 0:nidx-1]
    vids = [(t, p, l) for (t, p, l) in ents if lowercase(t[1:3]) == vtag]
    t0, p0, l0 = vids[1]
    # avilib's idx_type test: the chunk header at the first offset
    ioff = if tag(p0) == t0 && rd32(p0 + 4) == l0
        8                       # index from start of file
    elseif tag(p0 + movi_start - 4) == t0 && rd32(p0 + movi_start) == l0
        movi_start + 4          # index from start of movi list
    else
        error("shortcut: AVI without a usable idx1 is not supported")
    end
    AVI(io, width, height, [p + ioff for (_, p, _) in vids], [l for (_, _, l) in vids])
end

# get_frame(frames, frame_no, cropped=0, scaled=0, converted=1): flipped,
# column-major Float32 frame (the char -> float conversion + 256 makes bytes unsigned).
function get_frame(a::AVI, frame_no, out::Vector{Float32}, buf::Vector{UInt8})
    seek(a.io, a.pos[frame_no+1])
    read!(a.io, view(buf, 1:a.len[frame_no+1]))
    h, w = a.height, a.width
    @inbounds for i in 0:w-1, j in 0:h-1
        out[i*h+j+1] = Float32(buf[(h - 1 - j) * w + i + 1])
    end
    return out
end

# ---------------------------------------------------------------- params
Base.@kwdef mutable struct Common
    frames_processed::Int32 = 0
    sSize::Int32 = 0
    tSize::Int32 = 0
    maxMove::Int32 = 0
    alpha::Float32 = 0
    no_frames::Int32 = 0
    frame_rows::Int32 = 0
    frame_cols::Int32 = 0
    frame_elem::Int32 = 0
    endoPoints::Int32 = 0
    epiPoints::Int32 = 0
    allPoints::Int32 = 0
    in_rows::Int32 = 0
    in_cols::Int32 = 0
    in_elem::Int32 = 0
    in2_rows::Int32 = 0
    in2_cols::Int32 = 0
    in2_elem::Int32 = 0
    conv_rows::Int32 = 0
    conv_cols::Int32 = 0
    conv_elem::Int32 = 0
    ioffset::Int32 = 0
    joffset::Int32 = 0
    in2_pad_add_rows::Int32 = 0
    in2_pad_add_cols::Int32 = 0
    in2_pad_cumv_rows::Int32 = 0
    in2_pad_cumv_cols::Int32 = 0
    in2_pad_cumv_elem::Int32 = 0
    in2_pad_cumv_sel_rowlow::Int32 = 0
    in2_pad_cumv_sel_rowhig::Int32 = 0
    in2_pad_cumv_sel_collow::Int32 = 0
    in2_pad_cumv_sel_colhig::Int32 = 0
    in2_pad_cumv_sel_rows::Int32 = 0
    in2_pad_cumv_sel_cols::Int32 = 0
    in2_pad_cumv_sel_elem::Int32 = 0
    in2_pad_cumv_sel2_rowlow::Int32 = 0
    in2_pad_cumv_sel2_rowhig::Int32 = 0
    in2_pad_cumv_sel2_collow::Int32 = 0
    in2_pad_cumv_sel2_colhig::Int32 = 0
    in2_sub_cumh_rows::Int32 = 0
    in2_sub_cumh_cols::Int32 = 0
    in2_sub_cumh_elem::Int32 = 0
    in2_sub_cumh_sel_rowlow::Int32 = 0
    in2_sub_cumh_sel_rowhig::Int32 = 0
    in2_sub_cumh_sel_collow::Int32 = 0
    in2_sub_cumh_sel_colhig::Int32 = 0
    in2_sub_cumh_sel_rows::Int32 = 0
    in2_sub_cumh_sel_cols::Int32 = 0
    in2_sub_cumh_sel_elem::Int32 = 0
    in2_sub_cumh_sel2_rowlow::Int32 = 0
    in2_sub_cumh_sel2_rowhig::Int32 = 0
    in2_sub_cumh_sel2_collow::Int32 = 0
    in2_sub_cumh_sel2_colhig::Int32 = 0
    in2_sub2_rows::Int32 = 0
    in2_sub2_cols::Int32 = 0
    in2_sub2_elem::Int32 = 0
    in2_sqr_rows::Int32 = 0
    in2_sqr_cols::Int32 = 0
    in2_sqr_elem::Int32 = 0
    in2_sqr_sub2_elem::Int32 = 0
    in_sqr_rows::Int32 = 0
    in_sqr_cols::Int32 = 0
    in_sqr_elem::Int32 = 0
    tMask_rows::Int32 = 0
    tMask_cols::Int32 = 0
    tMask_elem::Int32 = 0
    mask_rows::Int32 = 0
    mask_cols::Int32 = 0
    mask_elem::Int32 = 0
    mask_conv_rows::Int32 = 0
    mask_conv_cols::Int32 = 0
    mask_conv_elem::Int32 = 0
    mask_conv_ioffset::Int32 = 0
    mask_conv_joffset::Int32 = 0
end

# immutable isbits copy for the kernel
@eval struct CommonK
    $([:($f::$(fieldtype(Common, f))) for f in fieldnames(Common)]...)
end
CommonK(c::Common) = CommonK((getfield(c, f) for f in fieldnames(Common))...)

# ---------------------------------------------------------------- kernel
# (ei+1) % rows - 1, (ei+1) / rows with MATLAB-style wrap, as in the original
@inline function rc(ei::Int32, rows::Int32)
    row = (ei + Int32(1)) % rows - Int32(1)
    col = (ei + Int32(1)) ÷ rows + Int32(1) - Int32(1)
    if (ei + Int32(1)) % rows == Int32(0)
        row = rows - Int32(1)
        col = col - Int32(1)
    end
    return row, col
end

# pad array (rows x cols at offset (add_rows, add_cols)) and vertical cumsum
@inline function pad_cumv!(c, tx, pad, poff, src, soff, srows, scols)
    ei = tx
    while ei < c.in2_pad_cumv_elem
        row, col = rc(ei, c.in2_pad_cumv_rows)
        if row > (c.in2_pad_add_rows - Int32(1)) && row < (c.in2_pad_add_rows + srows) &&
           col > (c.in2_pad_add_cols - Int32(1)) && col < (c.in2_pad_add_cols + scols)
            ori_row = row - c.in2_pad_add_rows
            ori_col = col - c.in2_pad_add_cols
            pad[poff+ei+1] = src[soff+ori_col*srows+ori_row+1]
        else
            pad[poff+ei+1] = 0.0f0
        end
        ei += NUMBER_THREADS
    end
    JACC.sync_workgroup()
    ei = tx
    while ei < c.in2_pad_cumv_cols
        pos_ori = ei * c.in2_pad_cumv_rows
        s = 0.0f0
        position = pos_ori
        while position < pos_ori + c.in2_pad_cumv_rows
            pad[poff+position+1] = pad[poff+position+1] + s
            s = pad[poff+position+1]
            position += Int32(1)
        end
        ei += NUMBER_THREADS
    end
    JACC.sync_workgroup()
end

# the selections, subtractions and horizontal cumsum shared by both cumulative sums;
# result (in2_sub2 shape) goes to dst
@inline function cum_rest!(c, tx, pad, poff, sel, seloff, cumh, cumhoff, csel, cseloff, dst, dstoff)
    ei = tx
    while ei < c.in2_pad_cumv_sel_elem
        row, col = rc(ei, c.in2_pad_cumv_sel_rows)
        ori_row = row + c.in2_pad_cumv_sel_rowlow - Int32(1)
        ori_col = col + c.in2_pad_cumv_sel_collow - Int32(1)
        sel[seloff+ei+1] = pad[poff+ori_col*c.in2_pad_cumv_rows+ori_row+1]
        ei += NUMBER_THREADS
    end
    JACC.sync_workgroup()
    ei = tx
    while ei < c.in2_sub_cumh_elem
        row, col = rc(ei, c.in2_sub_cumh_rows)
        ori_row = row + c.in2_pad_cumv_sel2_rowlow - Int32(1)
        ori_col = col + c.in2_pad_cumv_sel2_collow - Int32(1)
        cumh[cumhoff+ei+1] = pad[poff+ori_col*c.in2_pad_cumv_rows+ori_row+1]
        ei += NUMBER_THREADS
    end
    JACC.sync_workgroup()
    ei = tx
    while ei < c.in2_sub_cumh_elem
        cumh[cumhoff+ei+1] = sel[seloff+ei+1] - cumh[cumhoff+ei+1]
        ei += NUMBER_THREADS
    end
    JACC.sync_workgroup()
    ei = tx
    while ei < c.in2_sub_cumh_rows
        pos_ori = ei
        s = 0.0f0
        position = pos_ori
        while position < pos_ori + c.in2_sub_cumh_elem
            cumh[cumhoff+position+1] = cumh[cumhoff+position+1] + s
            s = cumh[cumhoff+position+1]
            position += c.in2_sub_cumh_rows
        end
        ei += NUMBER_THREADS
    end
    JACC.sync_workgroup()
    ei = tx
    while ei < c.in2_sub_cumh_sel_elem
        row, col = rc(ei, c.in2_sub_cumh_sel_rows)
        ori_row = row + c.in2_sub_cumh_sel_rowlow - Int32(1)
        ori_col = col + c.in2_sub_cumh_sel_collow - Int32(1)
        csel[cseloff+ei+1] = cumh[cumhoff+ori_col*c.in2_sub_cumh_rows+ori_row+1]
        ei += NUMBER_THREADS
    end
    JACC.sync_workgroup()
    ei = tx
    while ei < c.in2_sub2_elem
        row, col = rc(ei, c.in2_sub2_rows)
        ori_row = row + c.in2_sub_cumh_sel2_rowlow - Int32(1)
        ori_col = col + c.in2_sub_cumh_sel2_collow - Int32(1)
        dst[dstoff+ei+1] = cumh[cumhoff+ori_col*c.in2_sub_cumh_rows+ori_row+1]
        ei += NUMBER_THREADS
    end
    JACC.sync_workgroup()
    ei = tx
    while ei < c.in2_sub2_elem
        dst[dstoff+ei+1] = csel[cseloff+ei+1] - dst[dstoff+ei+1]
        ei += NUMBER_THREADS
    end
    JACC.sync_workgroup()
end

function hw_kernel(i, frame_no::Int32, c::CommonK, d_frame, endoRow, endoCol, tEndoRowLoc, tEndoColLoc,
                   epiRow, epiCol, tEpiRowLoc, tEpiColLoc, endoT, epiT, b)
    @inbounds begin
    i0 = Int32(i) - Int32(1)
    bx = i0 ÷ NUMBER_THREADS
    tx = i0 % NUMBER_THREADS
    isendo = bx < c.endoPoints
    pno = isendo ? bx : bx - c.endoPoints
    dRow = isendo ? endoRow : epiRow
    dCol = isendo ? endoCol : epiCol
    tRowLoc = isendo ? tEndoRowLoc : tEpiRowLoc
    tColLoc = isendo ? tEndoColLoc : tEpiColLoc
    d_in = isendo ? endoT : epiT
    inoff = pno * c.in_elem
    in2off = bx * c.in2_elem
    convoff = bx * c.conv_elem
    padoff = bx * c.in2_pad_cumv_elem
    seloff = bx * c.in2_pad_cumv_sel_elem
    cumhoff = bx * c.in2_sub_cumh_elem
    cseloff = bx * c.in2_sub_cumh_sel_elem
    sub2off = bx * c.in2_sub2_elem
    sqroff = bx * c.in2_sqr_elem
    sqrsub2off = bx * c.in2_sqr_sub2_elem
    insqroff = bx * c.in_sqr_elem
    tmaskoff = bx * c.tMask_elem
    mconvoff = bx * c.mask_conv_elem
    modoff = bx * c.in_elem
    psumoff = bx * c.in_cols
    sqpsumoff = bx * c.in_sqr_rows
    pmaxoff = bx * c.mask_conv_rows

    if frame_no == Int32(0)
        if tx == Int32(0)
            pointer = pno * c.no_frames + frame_no
            tRowLoc[pointer+1] = dRow[pno+1]
            tColLoc[pointer+1] = dCol[pno+1]
        end
        ei = tx
        while ei < c.in_elem
            row, col = rc(ei, c.in_rows)
            ori_row = dRow[pno+1] - Int32(25) + row - Int32(1)
            ori_col = dCol[pno+1] - Int32(25) + col - Int32(1)
            d_in[inoff+col*c.in_rows+row+1] = d_frame[ori_col*c.frame_rows+ori_row+1]
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
    end

    if frame_no != Int32(0)
        in2_rowlow = dRow[pno+1] - c.sSize
        in2_collow = dCol[pno+1] - c.sSize
        ei = tx
        while ei < c.in2_elem
            row, col = rc(ei, c.in2_rows)
            ori_row = row + in2_rowlow - Int32(1)
            ori_col = col + in2_collow - Int32(1)
            b.in2[in2off+ei+1] = d_frame[ori_col*c.frame_rows+ori_row+1]
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        ei = tx
        while ei < c.in_elem
            row, col = rc(ei, c.in_rows)
            rot_row = (c.in_rows - Int32(1)) - row
            rot_col = (c.in_rows - Int32(1)) - col
            b.in_mod_temp[modoff+ei+1] = d_in[inoff+rot_col*c.in_rows+rot_row+1]
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        # convolution
        ei = tx
        while ei < c.conv_elem
            ic = (ei + Int32(1)) % c.conv_rows
            jc = (ei + Int32(1)) ÷ c.conv_rows + Int32(1)
            if (ei + Int32(1)) % c.conv_rows == Int32(0)
                ic = c.conv_rows
                jc = jc - Int32(1)
            end
            j = jc + c.joffset
            jp1 = j + Int32(1)
            ja1 = c.in2_cols < jp1 ? jp1 - c.in2_cols : Int32(1)
            ja2 = c.in_cols < j ? c.in_cols : j
            ii = ic + c.ioffset
            ip1 = ii + Int32(1)
            ia1 = c.in2_rows < ip1 ? ip1 - c.in2_rows : Int32(1)
            ia2 = c.in_rows < ii ? c.in_rows : ii
            s = 0.0f0
            for ja in ja1:ja2
                jb = jp1 - ja
                for ia in ia1:ia2
                    ib = ip1 - ia
                    s = s + b.in_mod_temp[modoff+c.in_rows*(ja-Int32(1))+ia] *
                            b.in2[in2off+c.in2_rows*(jb-Int32(1))+ib]
                end
            end
            b.conv[convoff+ei+1] = s
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        # cumulative sum 1
        pad_cumv!(c, tx, b.pad_cumv, padoff, b.in2, in2off, c.in2_rows, c.in2_cols)
        cum_rest!(c, tx, b.pad_cumv, padoff, b.pad_cumv_sel, seloff, b.sub_cumh, cumhoff,
                  b.sub_cumh_sel, cseloff, b.in2_sub2, sub2off)
        # cumulative sum 2
        ei = tx
        while ei < c.in2_sqr_elem
            temp = b.in2[in2off+ei+1]
            b.in2_sqr[sqroff+ei+1] = temp * temp
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        pad_cumv!(c, tx, b.pad_cumv, padoff, b.in2_sqr, sqroff, c.in2_sqr_rows, c.in2_sqr_cols)
        cum_rest!(c, tx, b.pad_cumv, padoff, b.pad_cumv_sel, seloff, b.sub_cumh, cumhoff,
                  b.sub_cumh_sel, cseloff, b.in2_sqr_sub2, sqrsub2off)
        # final
        ei = tx
        while ei < c.in2_sub2_elem
            temp = b.in2_sub2[sub2off+ei+1]
            temp2 = b.in2_sqr_sub2[sqrsub2off+ei+1] - (temp * temp / Float32(c.in_elem))
            if temp2 < 0.0f0
                temp2 = 0.0f0
            end
            b.in2_sqr_sub2[sqrsub2off+ei+1] = Base.Math.sqrt_llvm(temp2)
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        ei = tx
        while ei < c.in_sqr_elem
            temp = d_in[inoff+ei+1]
            b.in_sqr[insqroff+ei+1] = temp * temp
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        ei = tx
        while ei < c.in_cols
            s = 0.0f0
            for k in Int32(0):c.in_rows-Int32(1)
                s = s + d_in[inoff+ei*c.in_rows+k+1]
            end
            b.in_partial_sum[psumoff+ei+1] = s
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        ei = tx
        while ei < c.in_sqr_rows
            s = 0.0f0
            for k in Int32(0):c.in_sqr_cols-Int32(1)
                s = s + b.in_sqr[insqroff+ei+c.in_sqr_rows*k+1]
            end
            b.in_sqr_partial_sum[sqpsumoff+ei+1] = s
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        if tx == Int32(0)
            b.in_final_sum[bx+1] = 0.0f0
            for k in Int32(0):c.in_cols-Int32(1)
                b.in_final_sum[bx+1] = b.in_final_sum[bx+1] + b.in_partial_sum[psumoff+k+1]
            end
        elseif tx == Int32(1)
            b.in_sqr_final_sum[bx+1] = 0.0f0
            for k in Int32(0):c.in_sqr_cols-Int32(1)
                b.in_sqr_final_sum[bx+1] = b.in_sqr_final_sum[bx+1] + b.in_sqr_partial_sum[sqpsumoff+k+1]
            end
        end
        JACC.sync_workgroup()
        if tx == Int32(0)
            mean = b.in_final_sum[bx+1] / Float32(c.in_elem)
            mean_sqr = mean * mean
            variance = (b.in_sqr_final_sum[bx+1] / Float32(c.in_elem)) - mean_sqr
            deviation = Base.Math.sqrt_llvm(variance)
            b.denomT[bx+1] = Base.Math.sqrt_llvm(Float32(c.in_elem - Int32(1))) * deviation
        end
        JACC.sync_workgroup()
        ei = tx
        while ei < c.in2_sub2_elem
            b.in2_sqr_sub2[sqrsub2off+ei+1] = b.in2_sqr_sub2[sqrsub2off+ei+1] * b.denomT[bx+1]
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        ei = tx
        while ei < c.conv_elem
            b.conv[convoff+ei+1] = b.conv[convoff+ei+1] - b.in2_sub2[sub2off+ei+1] * b.in_final_sum[bx+1] / Float32(c.in_elem)
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        ei = tx
        while ei < c.in2_sub2_elem
            b.in2_sqr_sub2[sqrsub2off+ei+1] = b.conv[convoff+ei+1] / b.in2_sqr_sub2[sqrsub2off+ei+1]
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        # template mask
        cent = c.sSize + c.tSize + Int32(1)
        pointer = pno * c.no_frames + frame_no - Int32(1)
        tMask_row = cent + tRowLoc[pointer+1] - dRow[pno+1] - Int32(1)
        tMask_col = cent + tColLoc[pointer+1] - dCol[pno+1] - Int32(1)
        ei = tx
        while ei < c.tMask_elem
            location = tMask_col * c.tMask_rows + tMask_row
            b.tMask[tmaskoff+ei+1] = ei == location ? 1.0f0 : 0.0f0
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        # mask convolution
        ei = tx
        while ei < c.mask_conv_elem
            ic = (ei + Int32(1)) % c.mask_conv_rows
            jc = (ei + Int32(1)) ÷ c.mask_conv_rows + Int32(1)
            if (ei + Int32(1)) % c.mask_conv_rows == Int32(0)
                ic = c.mask_conv_rows
                jc = jc - Int32(1)
            end
            j = jc + c.mask_conv_joffset
            jp1 = j + Int32(1)
            ja1 = c.mask_cols < jp1 ? jp1 - c.mask_cols : Int32(1)
            ja2 = c.tMask_cols < j ? c.tMask_cols : j
            ii = ic + c.mask_conv_ioffset
            ip1 = ii + Int32(1)
            ia1 = c.mask_rows < ip1 ? ip1 - c.mask_rows : Int32(1)
            ia2 = c.tMask_rows < ii ? c.tMask_rows : ii
            s = 0.0f0
            for ja in ja1:ja2
                for ia in ia1:ia2
                    s = s + b.tMask[tmaskoff+c.tMask_rows*(ja-Int32(1))+ia] * 1.0f0
                end
            end
            b.mask_conv[mconvoff+ei+1] = b.in2_sqr_sub2[sqrsub2off+ei+1] * s
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        # per-row maxima; largest_* carry over between rows of one work item as in the original
        largest_value = 0.0f0
        largest_coordinate = Int32(0)
        ei = tx
        while ei < c.mask_conv_rows
            for k in Int32(0):c.mask_conv_cols-Int32(1)
                lcc = ei * c.mask_conv_rows + k
                lvc = abs(b.mask_conv[mconvoff+lcc+1])
                if lvc > largest_value
                    largest_coordinate = lcc
                    largest_value = lvc
                end
            end
            b.par_max_coo[pmaxoff+ei+1] = Float32(largest_coordinate)
            b.par_max_val[pmaxoff+ei+1] = largest_value
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
        if tx == Int32(0)
            fin_max_val = 0.0f0
            fin_max_coo = Int32(0)
            for k in Int32(0):c.mask_conv_rows-Int32(1)
                if b.par_max_val[pmaxoff+k+1] > fin_max_val
                    fin_max_val = b.par_max_val[pmaxoff+k+1]
                    fin_max_coo = unsafe_trunc(Int32, b.par_max_coo[pmaxoff+k+1])
                end
            end
            largest_row = (fin_max_coo + Int32(1)) % c.mask_conv_rows - Int32(1)
            largest_col = (fin_max_coo + Int32(1)) ÷ c.mask_conv_rows
            if (fin_max_coo + Int32(1)) % c.mask_conv_rows == Int32(0)
                largest_row = c.mask_conv_rows - Int32(1)
                largest_col = largest_col - Int32(1)
            end
            largest_row = largest_row + Int32(1)
            largest_col = largest_col + Int32(1)
            offset_row = largest_row - c.in_rows - (c.sSize - c.tSize)
            offset_col = largest_col - c.in_cols - (c.sSize - c.tSize)
            pointer = pno * c.no_frames + frame_no
            tRowLoc[pointer+1] = dRow[pno+1] + offset_row
            tColLoc[pointer+1] = dCol[pno+1] + offset_col
        end
        JACC.sync_workgroup()
    end

    if frame_no != Int32(0) && frame_no % Int32(10) == Int32(0)
        loc_pointer = pno * c.no_frames + frame_no
        # every work item writes the same value, as in the original
        dRow[pno+1] = tRowLoc[loc_pointer+1]
        dCol[pno+1] = tColLoc[loc_pointer+1]
        ei = tx
        while ei < c.in_elem
            row, col = rc(ei, c.in_rows)
            ori_row = dRow[pno+1] - Int32(25) + row - Int32(1)
            ori_col = dCol[pno+1] - Int32(25) + col - Int32(1)
            ori_pointer = ori_col * c.frame_rows + ori_row
            d_in[inoff+ei+1] = c.alpha * d_in[inoff+ei+1] + (1.0f0 - c.alpha) * d_frame[ori_pointer+1]
            ei += NUMBER_THREADS
        end
        JACC.sync_workgroup()
    end
    end
    return nothing
end

# ---------------------------------------------------------------- files
function read_params(fname)
    toks = split(read(fname, String))
    tSize, sSize, maxMove = parse.(Int32, toks[1:3])
    alpha = parse(Float32, toks[4])
    endoPoints, epiPoints = parse.(Int32, toks[5:6])
    vals = parse.(Int32, toks[7:end])
    k = 0
    take(n) = (r = vals[k+1:k+n]; k += n; r)
    endoRow = take(endoPoints); endoCol = take(endoPoints)
    epiRow = take(epiPoints); epiCol = take(epiPoints)
    return tSize, sSize, maxMove, alpha, endoPoints, epiPoints, endoRow, endoCol, epiRow, epiCol
end

function write_data(filename, frameNo, frames_processed, endoPoints, a, b_, epiPoints, a2, b2)
    open(filename, "w") do f
        @printf(f, "Total AVI Frames: %d\n", frameNo)
        @printf(f, "Frames Processed: %d\n", frames_processed)
        @printf(f, "endoPoints: %d\n", endoPoints)
        @printf(f, "epiPoints: %d", epiPoints)
        for j in 0:frames_processed-1
            @printf(f, "\n---Frame %d---", j)
            @printf(f, "\n--endo--\n")
            for i in 0:endoPoints-1; @printf(f, "%d\t", a[j+i*frameNo+1]); end
            @printf(f, "\n")
            for i in 0:endoPoints-1; @printf(f, "%d\t", b_[j+i*frameNo+1]); end
            @printf(f, "\n--epi--\n")
            for i in 0:epiPoints-1; @printf(f, "%d\t", a2[j+i*frameNo+1]); end
            @printf(f, "\n")
            for i in 0:epiPoints-1; @printf(f, "%d\t", b2[j+i*frameNo+1]); end
        end
    end
end

# ---------------------------------------------------------------- driver
function kernel_gpu_wrapper(c::Common, endoRow, endoCol, tEndoRowLoc, tEndoColLoc,
                            epiRow, epiCol, tEpiRowLoc, tEpiColLoc, frames::AVI)
    c.in_rows = c.tSize + 1 + c.tSize
    c.in_cols = c.in_rows
    c.in_elem = c.in_rows * c.in_cols
    d_endoT = JACC.array(Float32, Int(c.in_elem) * c.endoPoints)
    d_epiT = JACC.array(Float32, Int(c.in_elem) * c.epiPoints)
    c.in2_rows = c.sSize + 1 + c.sSize
    c.in2_cols = c.in2_rows
    c.in2_elem = c.in2_rows * c.in2_cols
    c.conv_rows = c.in_rows + c.in2_rows - 1
    c.conv_cols = c.in_cols + c.in2_cols - 1
    c.conv_elem = c.conv_rows * c.conv_cols
    c.ioffset = 0
    c.joffset = 0
    c.in2_pad_add_rows = c.in_rows
    c.in2_pad_add_cols = c.in_cols
    c.in2_pad_cumv_rows = c.in2_rows + 2 * c.in2_pad_add_rows
    c.in2_pad_cumv_cols = c.in2_cols + 2 * c.in2_pad_add_cols
    c.in2_pad_cumv_elem = c.in2_pad_cumv_rows * c.in2_pad_cumv_cols
    c.in2_pad_cumv_sel_rowlow = 1 + c.in_rows
    c.in2_pad_cumv_sel_rowhig = c.in2_pad_cumv_rows - 1
    c.in2_pad_cumv_sel_collow = 1
    c.in2_pad_cumv_sel_colhig = c.in2_pad_cumv_cols
    c.in2_pad_cumv_sel_rows = c.in2_pad_cumv_sel_rowhig - c.in2_pad_cumv_sel_rowlow + 1
    c.in2_pad_cumv_sel_cols = c.in2_pad_cumv_sel_colhig - c.in2_pad_cumv_sel_collow + 1
    c.in2_pad_cumv_sel_elem = c.in2_pad_cumv_sel_rows * c.in2_pad_cumv_sel_cols
    c.in2_pad_cumv_sel2_rowlow = 1
    c.in2_pad_cumv_sel2_rowhig = c.in2_pad_cumv_rows - c.in_rows - 1
    c.in2_pad_cumv_sel2_collow = 1
    c.in2_pad_cumv_sel2_colhig = c.in2_pad_cumv_cols
    c.in2_sub_cumh_rows = c.in2_pad_cumv_sel2_rowhig - c.in2_pad_cumv_sel2_rowlow + 1
    c.in2_sub_cumh_cols = c.in2_pad_cumv_sel2_colhig - c.in2_pad_cumv_sel2_collow + 1
    c.in2_sub_cumh_elem = c.in2_sub_cumh_rows * c.in2_sub_cumh_cols
    c.in2_sub_cumh_sel_rowlow = 1
    c.in2_sub_cumh_sel_rowhig = c.in2_sub_cumh_rows
    c.in2_sub_cumh_sel_collow = 1 + c.in_cols
    c.in2_sub_cumh_sel_colhig = c.in2_sub_cumh_cols - 1
    c.in2_sub_cumh_sel_rows = c.in2_sub_cumh_sel_rowhig - c.in2_sub_cumh_sel_rowlow + 1
    c.in2_sub_cumh_sel_cols = c.in2_sub_cumh_sel_colhig - c.in2_sub_cumh_sel_collow + 1
    c.in2_sub_cumh_sel_elem = c.in2_sub_cumh_sel_rows * c.in2_sub_cumh_sel_cols
    c.in2_sub_cumh_sel2_rowlow = 1
    c.in2_sub_cumh_sel2_rowhig = c.in2_sub_cumh_rows
    c.in2_sub_cumh_sel2_collow = 1
    c.in2_sub_cumh_sel2_colhig = c.in2_sub_cumh_cols - c.in_cols - 1
    c.in2_sub2_rows = c.in2_sub_cumh_sel2_rowhig - c.in2_sub_cumh_sel2_rowlow + 1
    c.in2_sub2_cols = c.in2_sub_cumh_sel2_colhig - c.in2_sub_cumh_sel2_collow + 1
    c.in2_sub2_elem = c.in2_sub2_rows * c.in2_sub2_cols
    c.in2_sqr_rows = c.in2_rows
    c.in2_sqr_cols = c.in2_cols
    c.in2_sqr_elem = c.in2_elem
    c.in2_sqr_sub2_elem = c.in2_sub2_elem
    c.in_sqr_rows = c.in_rows
    c.in_sqr_cols = c.in_cols
    c.in_sqr_elem = c.in_elem
    c.tMask_rows = c.in_rows + (c.sSize + 1 + c.sSize) - 1
    c.tMask_cols = c.tMask_rows
    c.tMask_elem = c.tMask_rows * c.tMask_cols
    c.mask_rows = c.maxMove
    c.mask_cols = c.mask_rows
    c.mask_elem = c.mask_rows * c.mask_cols
    c.mask_conv_rows = c.tMask_rows
    c.mask_conv_cols = c.tMask_cols
    c.mask_conv_elem = c.mask_conv_rows * c.mask_conv_cols
    c.mask_conv_ioffset = (c.mask_rows - 1) ÷ 2
    if (c.mask_rows - 1) % 2 > 0.5
        c.mask_conv_ioffset += 1
    end
    c.mask_conv_joffset = (c.mask_cols - 1) ÷ 2
    if (c.mask_cols - 1) % 2 > 0.5
        c.mask_conv_joffset += 1
    end

    P = Int(c.allPoints)
    arr(n) = JACC.array(Float32, Int(n) * P)
    b = (in2 = arr(c.in2_elem), conv = arr(c.conv_elem), pad_cumv = arr(c.in2_pad_cumv_elem),
         pad_cumv_sel = arr(c.in2_pad_cumv_sel_elem), sub_cumh = arr(c.in2_sub_cumh_elem),
         sub_cumh_sel = arr(c.in2_sub_cumh_sel_elem), in2_sub2 = arr(c.in2_sub2_elem),
         in2_sqr = arr(c.in2_sqr_elem), in2_sqr_sub2 = arr(c.in2_sqr_sub2_elem),
         in_sqr = arr(c.in_sqr_elem), tMask = arr(c.tMask_elem), mask_conv = arr(c.mask_conv_elem),
         in_mod_temp = arr(c.in_elem), in_partial_sum = arr(c.in_cols),
         in_sqr_partial_sum = arr(c.in_sqr_rows), par_max_val = arr(c.mask_conv_rows),
         par_max_coo = arr(c.mask_conv_rows), in_final_sum = arr(1), in_sqr_final_sum = arr(1),
         denomT = arr(1))

    d_endoRow = JACC.array(endoRow); d_endoCol = JACC.array(endoCol)
    d_tEndoRowLoc = JACC.array(tEndoRowLoc); d_tEndoColLoc = JACC.array(tEndoColLoc)
    d_epiRow = JACC.array(epiRow); d_epiCol = JACC.array(epiCol)
    d_tEpiRowLoc = JACC.array(tEpiRowLoc); d_tEpiColLoc = JACC.array(tEpiColLoc)

    print("frame progress: ")
    flush(stdout)

    d_frame = JACC.array(Float32, Int(c.frame_elem))
    frame = Vector{Float32}(undef, c.frame_elem)
    buf = Vector{UInt8}(undef, maximum(frames.len))
    ck = CommonK(c)
    state = (d_endoRow, d_endoCol, d_tEndoRowLoc, d_tEndoColLoc,
             d_epiRow, d_epiCol, d_tEpiRowLoc, d_tEpiColLoc, d_endoT, d_epiT)
    timed(fno, s) = elapsed_ns(() -> JACC.parallel_for(range = Int(c.allPoints) * NUMBER_THREADS,
        f = hw_kernel, args = (Int32(fno), ck, d_frame, s..., b),
        threads = NUMBER_THREADS, sync = false, shmem_size = 0))

    # JIT warm-up on scratch copies of the state the kernel updates
    let s = (JACC.array(endoRow), JACC.array(endoCol), JACC.array(tEndoRowLoc), JACC.array(tEndoColLoc),
             JACC.array(epiRow), JACC.array(epiCol), JACC.array(tEpiRowLoc), JACC.array(tEpiColLoc),
             JACC.array(Float32, length(d_endoT)), JACC.array(Float32, length(d_epiT)))
        get_frame(frames, 0, frame, buf)
        copyto!(d_frame, frame)
        timed(0, s)
        timed(10, s)
    end

    kernel_time = UInt64(0)
    for frame_no in 0:c.frames_processed-1
        get_frame(frames, frame_no, frame, buf)
        copyto!(d_frame, frame)
        kernel_time += timed(frame_no, state)
        @printf("%d ", frame_no)
        flush(stdout)
    end

    copyto!(tEndoRowLoc, d_tEndoRowLoc); copyto!(tEndoColLoc, d_tEndoColLoc)
    copyto!(tEpiRowLoc, d_tEpiRowLoc); copyto!(tEpiColLoc, d_tEpiColLoc)
    println()
    flush(stdout)
    return kernel_time
end

function main(args)
    @printf("Workgroup size of kernel = %d \n", NUMBER_THREADS)
    time0 = time_ns()
    c = Common()
    frames = avi_open(joinpath("..", "data", "heartwall", "test.avi"))
    c.no_frames = length(frames.pos)
    c.frame_rows = frames.height
    c.frame_cols = frames.width
    c.frame_elem = c.frame_rows * c.frame_cols
    time1 = time_ns()
    if length(args) != 1
        println("ERROR: missing argument (number of frames to process) or too many arguments")
        return
    end
    c.frames_processed = parse(Int32, args[1])
    if c.frames_processed < 0 || c.frames_processed > c.no_frames
        @printf("ERROR: %d is an incorrect number of frames specified, select in the range of 0-%d\n",
                c.frames_processed, c.no_frames)
        return
    end
    time2 = time_ns()
    c.tSize, c.sSize, c.maxMove, c.alpha, c.endoPoints, c.epiPoints, endoRow, endoCol, epiRow, epiCol =
        read_params(joinpath("..", "data", "heartwall", "input.txt"))
    c.allPoints = c.endoPoints + c.epiPoints
    # malloc'd in the original; read only where the kernel wrote them
    tEndoRowLoc = zeros(Int32, c.endoPoints * c.no_frames)
    tEndoColLoc = zeros(Int32, c.endoPoints * c.no_frames)
    tEpiRowLoc = zeros(Int32, c.epiPoints * c.no_frames)
    tEpiColLoc = zeros(Int32, c.epiPoints * c.no_frames)
    time3 = time_ns()
    kernelTime = kernel_gpu_wrapper(c, endoRow, endoCol, tEndoRowLoc, tEndoColLoc,
                                    epiRow, epiCol, tEpiRowLoc, tEpiColLoc, frames)
    time4 = time_ns()
    if get(ENV, "OUTPUT", "") == "yes"
        write_data("result.txt", c.no_frames, c.frames_processed, c.endoPoints, tEndoRowLoc, tEndoColLoc,
                   c.epiPoints, tEpiRowLoc, tEpiColLoc)
    end
    time5 = time_ns()
    e1 = Int(time1 - time0); e2 = Int(time2 - time1); e3 = Int(time3 - time2)
    e4 = Int(time4 - time3); e5 = Int(time5 - time4); et = Int(time5 - time0)
    println("Time spent in different stages of the application:")
    @printf("%15.12f s, %15.12f : READ INITIAL VIDEO FRAME\n", e1 * 1e-9, e1 * 100.0 / et)
    @printf("%15.12f s, %15.12f : READ COMMAND LINE PARAMETERS\n", e2 * 1e-9, e2 * 100.0 / et)
    @printf("%15.12f s, %15.12f : READ INPUTS FROM FILE\n", e3 * 1e-9, e3 * 100.0 / et)
    @printf("%15.12f s, %15.12f : GPU ALLOCATION, COPYING, COMPUTATION\n", e4 * 1e-9, e4 * 100.0 / et)
    @printf("%15.12f s, %15.12f : GPU KERNELS\n", kernelTime * 1e-9, kernelTime * 100.0 / et)
    @printf("%15.12f s, %15.12f : FREE MEMORY\n", e5 * 1e-9, e5 * 100.0 / et)
    println("Total time:")
    @printf("%15.12f s\n", et * 1e-9)
end

main(ARGS)
