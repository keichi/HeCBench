import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

include(joinpath(@__DIR__, "kernels.jl"))

# AES forward table TS0 (TS1..TS3 are TS0 rotated right by 8/16/24).
const TS0_H = UInt32[
    0xC66363A5, 0xF87C7C84, 0xEE777799, 0xF67B7B8D, 0xFFF2F20D, 0xD66B6BBD, 0xDE6F6FB1, 0x91C5C554,
    0x60303050, 0x02010103, 0xCE6767A9, 0x562B2B7D, 0xE7FEFE19, 0xB5D7D762, 0x4DABABE6, 0xEC76769A,
    0x8FCACA45, 0x1F82829D, 0x89C9C940, 0xFA7D7D87, 0xEFFAFA15, 0xB25959EB, 0x8E4747C9, 0xFBF0F00B,
    0x41ADADEC, 0xB3D4D467, 0x5FA2A2FD, 0x45AFAFEA, 0x239C9CBF, 0x53A4A4F7, 0xE4727296, 0x9BC0C05B,
    0x75B7B7C2, 0xE1FDFD1C, 0x3D9393AE, 0x4C26266A, 0x6C36365A, 0x7E3F3F41, 0xF5F7F702, 0x83CCCC4F,
    0x6834345C, 0x51A5A5F4, 0xD1E5E534, 0xF9F1F108, 0xE2717193, 0xABD8D873, 0x62313153, 0x2A15153F,
    0x0804040C, 0x95C7C752, 0x46232365, 0x9DC3C35E, 0x30181828, 0x379696A1, 0x0A05050F, 0x2F9A9AB5,
    0x0E070709, 0x24121236, 0x1B80809B, 0xDFE2E23D, 0xCDEBEB26, 0x4E272769, 0x7FB2B2CD, 0xEA75759F,
    0x1209091B, 0x1D83839E, 0x582C2C74, 0x341A1A2E, 0x361B1B2D, 0xDC6E6EB2, 0xB45A5AEE, 0x5BA0A0FB,
    0xA45252F6, 0x763B3B4D, 0xB7D6D661, 0x7DB3B3CE, 0x5229297B, 0xDDE3E33E, 0x5E2F2F71, 0x13848497,
    0xA65353F5, 0xB9D1D168, 0x00000000, 0xC1EDED2C, 0x40202060, 0xE3FCFC1F, 0x79B1B1C8, 0xB65B5BED,
    0xD46A6ABE, 0x8DCBCB46, 0x67BEBED9, 0x7239394B, 0x944A4ADE, 0x984C4CD4, 0xB05858E8, 0x85CFCF4A,
    0xBBD0D06B, 0xC5EFEF2A, 0x4FAAAAE5, 0xEDFBFB16, 0x864343C5, 0x9A4D4DD7, 0x66333355, 0x11858594,
    0x8A4545CF, 0xE9F9F910, 0x04020206, 0xFE7F7F81, 0xA05050F0, 0x783C3C44, 0x259F9FBA, 0x4BA8A8E3,
    0xA25151F3, 0x5DA3A3FE, 0x804040C0, 0x058F8F8A, 0x3F9292AD, 0x219D9DBC, 0x70383848, 0xF1F5F504,
    0x63BCBCDF, 0x77B6B6C1, 0xAFDADA75, 0x42212163, 0x20101030, 0xE5FFFF1A, 0xFDF3F30E, 0xBFD2D26D,
    0x81CDCD4C, 0x180C0C14, 0x26131335, 0xC3ECEC2F, 0xBE5F5FE1, 0x359797A2, 0x884444CC, 0x2E171739,
    0x93C4C457, 0x55A7A7F2, 0xFC7E7E82, 0x7A3D3D47, 0xC86464AC, 0xBA5D5DE7, 0x3219192B, 0xE6737395,
    0xC06060A0, 0x19818198, 0x9E4F4FD1, 0xA3DCDC7F, 0x44222266, 0x542A2A7E, 0x3B9090AB, 0x0B888883,
    0x8C4646CA, 0xC7EEEE29, 0x6BB8B8D3, 0x2814143C, 0xA7DEDE79, 0xBC5E5EE2, 0x160B0B1D, 0xADDBDB76,
    0xDBE0E03B, 0x64323256, 0x743A3A4E, 0x140A0A1E, 0x924949DB, 0x0C06060A, 0x4824246C, 0xB85C5CE4,
    0x9FC2C25D, 0xBDD3D36E, 0x43ACACEF, 0xC46262A6, 0x399191A8, 0x319595A4, 0xD3E4E437, 0xF279798B,
    0xD5E7E732, 0x8BC8C843, 0x6E373759, 0xDA6D6DB7, 0x018D8D8C, 0xB1D5D564, 0x9C4E4ED2, 0x49A9A9E0,
    0xD86C6CB4, 0xAC5656FA, 0xF3F4F407, 0xCFEAEA25, 0xCA6565AF, 0xF47A7A8E, 0x47AEAEE9, 0x10080818,
    0x6FBABAD5, 0xF0787888, 0x4A25256F, 0x5C2E2E72, 0x381C1C24, 0x57A6A6F1, 0x73B4B4C7, 0x97C6C651,
    0xCBE8E823, 0xA1DDDD7C, 0xE874749C, 0x3E1F1F21, 0x964B4BDD, 0x61BDBDDC, 0x0D8B8B86, 0x0F8A8A85,
    0xE0707090, 0x7C3E3E42, 0x71B5B5C4, 0xCC6666AA, 0x904848D8, 0x06030305, 0xF7F6F601, 0x1C0E0E12,
    0xC26161A3, 0x6A35355F, 0xAE5757F9, 0x69B9B9D0, 0x17868691, 0x99C1C158, 0x3A1D1D27, 0x279E9EB9,
    0xD9E1E138, 0xEBF8F813, 0x2B9898B3, 0x22111133, 0xD26969BB, 0xA9D9D970, 0x078E8E89, 0x339494A7,
    0x2D9B9BB6, 0x3C1E1E22, 0x15878792, 0xC9E9E920, 0x87CECE49, 0xAA5555FF, 0x50282878, 0xA5DFDF7A,
    0x038C8C8F, 0x59A1A1F8, 0x09898980, 0x1A0D0D17, 0x65BFBFDA, 0xD7E6E631, 0x844242C6, 0xD06868B8,
    0x824141C3, 0x299999B0, 0x5A2D2D77, 0x1E0F0F11, 0x7BB0B0CB, 0xA85454FC, 0x6DBBBBD6, 0x2C16163A]

# ---- host input parsing (utils.cpp parse_data) ----
hexbytes(s) = UInt8[parse(UInt8, s[i:i+1], base = 16) for i in 1:2:length(s)]

function parse_data(path)
    line = open(path) do f; readline(f); end
    startswith(line, "\$bitlocker\$") || error("Wrong hash format")
    fields = split(line, '\$')          # ["", "bitlocker", "0", "16", salt, iter, "12", nonce, "60", mac+vmk]
    salt  = hexbytes(String(fields[5]))
    nonce = hexbytes(String(fields[8]))
    tail  = hexbytes(String(fields[10]))
    mac   = tail[1:16]
    vmk   = tail[17:17+43]              # 44 bytes (VMK_FULL_SIZE)
    return salt, nonce, vmk, mac
end

leword(b, o) = UInt32(b[o+1]) | (UInt32(b[o+2]) << 8) | (UInt32(b[o+3]) << 16) | (UInt32(b[o+4]) << 24)

# ---- host password reader (utils.cpp read_password) ----
function read_password!(buf_u32::Vector{UInt32}, buf_c::Vector{UInt8}, maxn, lines, pos)
    num = 0
    n = length(lines)
    while pos[] <= n
        this = lines[pos[]]; pos[] += 1
        sz = length(this)
        (sz < 8 || sz > 55) && continue
        # char buffer
        base_c = num * PSWD_NUM_CHAR
        for k in 0:PSWD_NUM_CHAR-1
            buf_c[base_c + k + 1] = 0x00
        end
        for k in 1:sz
            buf_c[base_c + k] = UInt8(codeunit(this, k))
        end
        # 0x80-terminated byte view
        bytes = fill(UInt8(0), sz + 1)
        for k in 1:sz; bytes[k] = UInt8(codeunit(this, k)); end
        bytes[sz + 1] = 0x80
        base_u = num * PSWD_NUM_UINT32
        for k in 0:PSWD_NUM_UINT32-1
            buf_u32[base_u + k + 1] = 0x00000000
        end
        j = 0; k = 0               # k: 0-based into bytes (length sz+1)
        while true
            w = (UInt32(bytes[k + 1]) << 24) & 0xFF000000
            k += 1
            if k <= sz
                w |= (UInt32(bytes[k + 1]) << 8) & 0x0000FF00
            end
            k += 1
            buf_u32[base_u + j + 1] = w
            j += 1
            k <= sz || break
        end
        bl = UInt32(sz * 2) << 3
        wlen = ((bl >> 8) & 0x000000FF) << 8 | (bl & 0x000000FF)
        if sz <= 27
            buf_u32[base_u + 15] = 0xFFFFFFFF
            buf_u32[base_u + 16] = wlen
        else
            buf_u32[base_u + 31] = 0x00000000
            buf_u32[base_u + 32] = wlen
        end
        num += 1
        num >= maxn && break
    end
    return num
end

function main(args)
    input_hash = nothing
    input_dict = nothing
    pass_batch_size = 60000
    ii = 1
    while ii <= length(args)
        a = args[ii]
        if a == "-f"; input_hash = args[ii+1]; ii += 2
        elseif a == "-d"; input_dict = args[ii+1]; ii += 2
        elseif a == "-b"; pass_batch_size = parse(Int, args[ii+1]); ii += 2
        else; ii += 1
        end
    end
    println("\n---------> BitCracker: BitLocker password cracking tool <---------\n")

    salt, nonce, vmk, mac = parse_data(input_hash)
    println("\n\n==================================")
    println("Retrieving Info\n==================================\n")
    @printf("Reading hash file \"%s\"\n", input_hash)

    s0 = UInt32(salt[1]) << 24 | UInt32(salt[2]) << 16 | UInt32(salt[3]) << 8 | UInt32(salt[4])
    s1 = UInt32(salt[5]) << 24 | UInt32(salt[6]) << 16 | UInt32(salt[7]) << 8 | UInt32(salt[8])
    s2 = UInt32(salt[9]) << 24 | UInt32(salt[10]) << 16 | UInt32(salt[11]) << 8 | UInt32(salt[12])
    s3 = UInt32(salt[13]) << 24 | UInt32(salt[14]) << 16 | UInt32(salt[15]) << 8 | UInt32(salt[16])

    # ---- evaluate_w_block ----
    warr = JACC.array(UInt32, NUM_HASH_BLOCKS * HASH_BLOCK_NUM_UINT32)
    scratch = JACC.array(UInt32, 64)
    # JIT warm-up (tiny n into scratch)
    JACC.parallel_for(range = 64, f = w_block_kernel,
                      args = (scratch, s0, s1, s2, s3, Int32(1)), sync = false, shmem_size = 0)
    JACC.synchronize()
    twb = elapsed_ns(() -> JACC.parallel_for(range = NUM_HASH_BLOCKS, f = w_block_kernel,
            args = (warr, s0, s1, s2, s3, Int32(NUM_HASH_BLOCKS)), sync = false, shmem_size = 0))
    @printf("kernel time (w_block) : %g us\n\n", twb * 1e-3)
    finalize(scratch)

    v = Vector{UInt32}(undef, 4)
    copyto!(v, 1, warr, 1, 4)
    v0, v1, v2, v3 = v[1], v[2], v[3], v[4]

    println("================================================")
    println("                  Attack")
    println("================================================")

    # IV setup
    vmkIV = zeros(UInt8, 16); vmkIV[1] = UInt8(16 - 1 - 12 - 1); vmkIV[2:13] = nonce; vmkIV[16] = 1
    macIV = zeros(UInt8, 16); macIV[1] = UInt8(16 - 1 - 12 - 1); macIV[2:13] = nonce; macIV[16] = 0
    cmacIV = zeros(UInt8, 16); cmacIV[1] = 0x3a; cmacIV[2:13] = nonce; cmacIV[16] = 0x2c
    vmkIVw = (leword(vmkIV, 0), leword(vmkIV, 4), leword(vmkIV, 8), leword(vmkIV, 12))
    macIVw = (leword(macIV, 0), leword(macIV, 4), leword(macIV, 8), leword(macIV, 12))
    cmacIVw = (leword(cmacIV, 0), leword(cmacIV, 4), leword(cmacIV, 8), leword(cmacIV, 12))

    vmkKey = ntuple(k -> vmk[k], Val(44))
    macT = ntuple(k -> mac[k], Val(16))

    # AES tables on device
    TS0 = JACC.array(TS0_H)
    TS1 = JACC.array(bitrotate.(TS0_H, -8))
    TS2 = JACC.array(bitrotate.(TS0_H, -16))
    TS3 = JACC.array(bitrotate.(TS0_H, -24))

    println("Type of attack: User Password")
    println("Psw per thread: 1")
    @printf("max_num_pswd_per_read: %d\n", pass_batch_size)
    @printf("Dictionary: %s\n", input_dict)
    println("MAC Comparison (-m): Yes\n")

    lines = readlines(input_dict)
    pos = Ref(1)

    found = JACC.array(fill(Int32(-1), 1))
    d_pswd = JACC.array(UInt32, pass_batch_size * PSWD_NUM_UINT32)

    # JIT warm-up of the attack kernel: 1 password, nblocks = 2
    begin
        wu = JACC.array(fill(UInt32(0), PSWD_NUM_UINT32))
        wf = JACC.array(fill(Int32(-1), 1))
        JACC.parallel_for(range = 1, threads = 128, f = decrypt_kernel,
            args = (wf, Int32(1), Int32(2), vmkKey, macT, vmkIVw, macIVw, cmacIVw,
                    v0, v1, v2, v3, wu, warr, TS0, TS1, TS2, TS3), sync = false, shmem_size = 0)
        JACC.synchronize()
        finalize(wu); finalize(wf)
    end

    h_u32 = Vector{UInt32}(undef, pass_batch_size * PSWD_NUM_UINT32)
    h_char = Vector{UInt8}(undef, pass_batch_size * PSWD_NUM_CHAR)

    total_time = 0.0
    iter = 0
    tot = 0
    match = false
    found_idx = -1
    while true
        iter += 1
        nread = read_password!(h_u32, h_char, pass_batch_size, lines, pos)
        nread <= 0 && break
        @printf("\nIter: %d, num passwords read: %d\n", iter, nread)
        copyto!(d_pswd, 1, h_u32, 1, nread * PSWD_NUM_UINT32)
        JACC.synchronize()
        total_time += elapsed_ns(() -> JACC.parallel_for(range = nread, threads = 128, f = decrypt_kernel,
            args = (found, Int32(nread), Int32(NUM_HASH_BLOCKS), vmkKey, macT, vmkIVw, macIVw, cmacIVw,
                    v0, v1, v2, v3, d_pswd, warr, TS0, TS1, TS2, TS3), sync = false, shmem_size = 0))
        fv = Vector{Int32}(undef, 1); copyto!(fv, 1, found, 1, 1)
        tot += nread
        if fv[1] >= 0
            match = true
            found_idx = Int(fv[1])
            break
        end
        pos[] > length(lines) && break
    end
    @printf("Total kernel time (decrypt_vmk_with_mac): %g s\n\n", total_time * 1e-9)

    println("================================================")
    println("Bitcracker attack completed")
    @printf("Total passwords evaluated: %d\n", tot)
    if match
        buf = IOBuffer()
        for k in 1:PSWD_NUM_CHAR-1
            ch = h_char[found_idx * PSWD_NUM_CHAR + k]
            (ch == 0x80 || ch == 0x00) && break
            write(buf, ch)
        end
        @printf("Password found: %s\n", String(take!(buf)))
    else
        println("Password not found!")
    end
    println("================================================")
end

main(ARGS)
