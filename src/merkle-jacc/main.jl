# merkle: binary Merkle tree over F(2**64 - 2**32 + 1) elements using the
# Rescue Prime merge function. Ported from merkle-cuda.
# Usage: julia --project=../jacc-common main.jl
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

const BENCH_ROUND = 4

const MOD = UInt64(0xffffffff00000001)
const STATE_WIDTH = 12
const RATE_WIDTH = 8
const DIGEST_SIZE = 4
const NUM_ROUNDS = 7
const MAX_UINT = UInt64(0xffffffff)
const U64MAX = typemax(UInt64)

# Rescue Prime constants (rescue_prime.hpp), flat: each ulong4 is 4 entries
const MDS = UInt64[
    2108866337646019936, 11223275256334781131, 2318414738826783588,
    11240468238955543594, 8007389560317667115, 11080831380224887131,
    3922954383102346493, 17194066286743901609, 152620255842323114,
    7203302445933022224, 17781531460838764471, 2306881200,
    3368836954250922620, 5531382716338105518, 7747104620279034727,
    14164487169476525880, 4653455932372793639, 5504123103633670518,
    3376629427948045767, 1687083899297674997, 8324288417826065247,
    17651364087632826504, 15568475755679636039, 4656488262337620150,
    2560535215714666606, 10793518538122219186, 408467828146985886,
    13894393744319723897, 17856013635663093677, 14510101432365346218,
    12175743201430386993, 12012700097100374591, 976880602086740182,
    3187015135043748111, 4630899319883688283, 17674195666610532297,
    10940635879119829731, 9126204055164541072, 13441880452578323624,
    13828699194559433302, 6245685172712904082, 3117562785727957263,
    17389107632996288753, 3643151412418457029, 10484080975961167028,
    4066673631745731889, 8847974898748751041, 9548808324754121113,
    15656099696515372126, 309741777966979967, 16075523529922094036,
    5384192144218250710, 15171244241641106028, 6660319859038124593,
    6595450094003204814, 15330207556174961057, 2687301105226976975,
    15907414358067140389, 2767130804164179683, 8135839249549115549,
    14687393836444508153, 8122848807512458890, 16998154830503301252,
    2904046703764323264, 11170142989407566484, 5448553946207765015,
    9766047029091333225, 3852354853341479440, 14577128274897891003,
    11994931371916133447, 8299269445020599466, 2859592328380146288,
    4920761474064525703, 13379538658122003618, 3169184545474588182,
    15753261541491539618, 622292315133191494, 14052907820095169428,
    5159844729950547044, 17439978194716087321, 9945483003842285313,
    13647273880020281344, 14750994260825376, 12575187259316461486,
    3371852905554824605, 8886257005679683950, 15677115160380392279,
    13242906482047961505, 12149996307978507817, 1427861135554592284,
    4033726302273030373, 14761176804905342155, 11465247508084706095,
    12112647677590318112, 17343938135425110721, 14654483060427620352,
    5421794552262605237, 14201164512563303484, 5290621264363227639,
    1020180205893205576, 14311345105258400438, 7828111500457301560,
    9436759291445548340, 5716067521736967068, 15357555109169671716,
    4131452666376493252, 16785275933585465720, 11180136753375315897,
    10451661389735482801, 12128852772276583847, 10630876800354432923,
    6884824371838330777, 16413552665026570512, 13637837753341196082,
    2558124068257217718, 4327919242598628564, 4236040195908057312,
    2081029262044280559, 2047510589162918469, 6835491236529222042,
    5675273097893923172, 8120839782755215647, 9856415804450870143,
    1960632704307471239, 15279057263127523057, 17999325337309257121,
    72970456904683065, 8899624805082057509, 16980481565524365258,
    6412696708929498357, 13917768671775544479, 5505378218427096880,
    10318314766641004576, 17320192463105632563, 11540812969169097044,
    7270556942018024148, 4755326086930560682, 2193604418377108959,
    11681945506511803967, 8000243866012209465, 6746478642521594042,
    12096331252283646217, 13208137848575217268, 5548519654341606996,
]
const ARK1 = UInt64[
    13917550007135091859, 16002276252647722320, 4729924423368391595,
    10059693067827680263, 9804807372516189948, 15666751576116384237,
    10150587679474953119, 13627942357577414247, 2323786301545403792,
    615170742765998613, 8870655212817778103, 10534167191270683080,
    14572151513649018290, 9445470642301863087, 6565801926598404534,
    12667566692985038975, 7193782419267459720, 11874811971940314298,
    17906868010477466257, 1237247437760523561, 6829882458376718831,
    2140011966759485221, 1624379354686052121, 50954653459374206,
    16288075653722020941, 13294924199301620952, 13370596140726871456,
    611533288599636281, 12865221627554828747, 12269498015480242943,
    8230863118714645896, 13466591048726906480, 10176988631229240256,
    14951460136371189405, 5882405912332577353, 18125144098115032453,
    6076976409066920174, 7466617867456719866, 5509452692963105675,
    14692460717212261752, 12980373618703329746, 1361187191725412610,
    6093955025012408881, 5110883082899748359, 8578179704817414083,
    9311749071195681469, 16965242536774914613, 5747454353875601040,
    13684212076160345083, 19445754899749561, 16618768069125744845,
    278225951958825090, 4997246680116830377, 782614868534172852,
    16423767594935000044, 9990984633405879434, 16757120847103156641,
    2103861168279461168, 16018697163142305052, 6479823382130993799,
    13957683526597936825, 9702819874074407511, 18357323897135139931,
    3029452444431245019, 1809322684009991117, 12459356450895788575,
    11985094908667810946, 12868806590346066108, 7872185587893926881,
    10694372443883124306, 8644995046789277522, 1422920069067375692,
    17619517835351328008, 6173683530634627901, 15061027706054897896,
    4503753322633415655, 11538516425871008333, 12777459872202073891,
    17842814708228807409, 13441695826912633916, 5950710620243434509,
    17040450522225825296, 8787650312632423701, 7431110942091427450,
]
const ARK2 = UInt64[
    7989257206380839449, 8639509123020237648, 6488561830509603695,
    5519169995467998761, 2972173318556248829, 14899875358187389787,
    14160104549881494022, 5969738169680657501, 5116050734813646528,
    12120002089437618419, 17404470791907152876, 2718166276419445724,
    2485377440770793394, 14358936485713564605, 3327012975585973824,
    6001912612374303716, 17419159457659073951, 11810720562576658327,
    14802512641816370470, 751963320628219432, 9410455736958787393,
    16405548341306967018, 6867376949398252373, 13982182448213113532,
    10436926105997283389, 13237521312283579132, 668335841375552722,
    2385521647573044240, 3874694023045931809, 12952434030222726182,
    1972984540857058687, 14000313505684510403, 976377933822676506,
    8407002393718726702, 338785660775650958, 4208211193539481671,
    2284392243703840734, 4500504737691218932, 3976085877224857941,
    2603294837319327956, 5760259105023371034, 2911579958858769248,
    18415938932239013434, 7063156700464743997, 16626114991069403630,
    163485390956217960, 11596043559919659130, 2976841507452846995,
    15090073748392700862, 3496786927732034743, 8646735362535504000,
    2460088694130347125, 3944675034557577794, 14781700518249159275,
    2857749437648203959, 8505429584078195973, 18008150643764164736,
    720176627102578275, 7038653538629322181, 8849746187975356582,
    17427790390280348710, 1159544160012040055, 17946663256456930598,
    6338793524502945410, 17715539080731926288, 4208940652334891422,
    12386490721239135719, 10010817080957769535, 5566101162185411405,
    12520146553271266365, 4972547404153988943, 5597076522138709717,
    18338863478027005376, 115128380230345639, 4427489889653730058,
    10890727269603281956, 7094492770210294530, 7345573238864544283,
    6834103517673002336, 14002814950696095900, 15939230865809555943,
    12717309295554119359, 4130723396860574906, 7706153020203677238,
]

# A Rescue Prime state (three ulong4 in the original) is an NTuple{12, UInt64}.
const State = NTuple{12, UInt64}

@inline mul_hi(a::UInt64, b::UInt64) = ((UInt128(a) * UInt128(b)) >> 64) % UInt64

# One lane of ff_p_vec_mul_
@inline function ff_p_mul(a::UInt64, b::UInt64)
    ab = a * b
    cd = mul_hi(a, b)
    c = cd & MAX_UINT
    d = cd >> 32
    tmp_0 = ab - d
    tmp_2 = ab < d ? MAX_UINT : UInt64(0)  # underflowed
    tmp_3 = tmp_0 - tmp_2
    tmp_4 = (c << 32) - c
    tmp_5 = tmp_3 + tmp_4
    tmp_7 = tmp_3 > U64MAX - tmp_4 ? MAX_UINT : UInt64(0)
    return tmp_5 + tmp_7
end

# ff_p_add and one lane of ff_p_vec_add_ (the same arithmetic)
@inline function ff_p_add(a::UInt64, b::UInt64)
    b_ok = b >= MOD ? b - MOD : b
    tmp_1 = a + b_ok
    tmp_2 = a > U64MAX - b_ok ? MAX_UINT : UInt64(0)
    tmp_3 = tmp_1 + tmp_2
    tmp_4 = tmp_1 > U64MAX - tmp_2 ? MAX_UINT : UInt64(0)
    return tmp_3 + tmp_4
end

@inline vmul(a::State, b::State) = map(ff_p_mul, a, b)
@inline vadd(a::State, b::State) = map(ff_p_add, a, b)

@inline load12(a, off) = @inbounds ntuple(k -> a[off+k], Val(12))

@inline function apply_sbox(s::State)
    s2 = vmul(s, s)
    s4 = vmul(s2, s2)
    s6 = vmul(s2, s4)
    return vmul(s, s6)
end

@inline accumulate_vec4(s, o) = ff_p_add(ff_p_add(s[o+1], s[o+2]), ff_p_add(s[o+3], s[o+4]))

@inline function accumulate_state(s::State)
    v0 = accumulate_vec4(s, 0)
    v1 = accumulate_vec4(s, 4)
    v2 = accumulate_vec4(s, 8)
    return ff_p_add(v2, ff_p_add(v0, v1))
end

@inline function apply_mds(s::State, mds)
    v_0 = accumulate_state(vmul(s, load12(mds, 0)))
    v_1 = accumulate_state(vmul(s, load12(mds, 12)))
    v_2 = accumulate_state(vmul(s, load12(mds, 24)))
    v_3 = accumulate_state(vmul(s, load12(mds, 36)))
    v_4 = accumulate_state(vmul(s, load12(mds, 48)))
    v_5 = accumulate_state(vmul(s, load12(mds, 60)))
    v_6 = accumulate_state(vmul(s, load12(mds, 72)))
    v_7 = accumulate_state(vmul(s, load12(mds, 84)))
    v_8 = accumulate_state(vmul(s, load12(mds, 96)))
    v_9 = accumulate_state(vmul(s, load12(mds, 108)))
    v_10 = accumulate_state(vmul(s, load12(mds, 120)))
    v_11 = accumulate_state(vmul(s, load12(mds, 132)))
    return (v_0, v_1, v_2, v_3, v_4, v_5, v_6, v_7, v_8, v_9, v_10, v_11)
end

@inline function exp_acc(m, base::State, tail::State)
    out = base
    for _ in 1:m
        out = vmul(out, out)
    end
    return vmul(out, tail)
end

@inline function apply_inv_sbox(s::State)
    t1 = vmul(s, s)
    t2 = vmul(t1, t1)
    t3 = exp_acc(3, t2, t2)
    t4 = exp_acc(6, t3, t3)
    t5 = exp_acc(12, t4, t4)
    t6 = exp_acc(6, t5, t3)
    t7 = exp_acc(31, t6, t6)
    scratch = vmul(t7, t7)
    a = vmul(t6, scratch)
    scratch = vmul(a, a)
    a = vmul(scratch, scratch)
    scratch = vmul(t1, t2)
    b = vmul(scratch, s)
    return vmul(a, b)
end

# round r (0-based) uses ark1/ark2 entries 12r+1 .. 12r+12
@inline function apply_permutation_round(s::State, mds, ark1, ark2, r)
    s0 = apply_sbox(s)
    s1 = apply_mds(s0, mds)
    s2 = vadd(s1, load12(ark1, 12 * r))
    s0 = apply_inv_sbox(s2)
    s1 = apply_mds(s0, mds)
    return vadd(s1, load12(ark2, 12 * r))
end

@inline function apply_rescue_permutation(s::State, mds, ark1, ark2)
    for r in 0:NUM_ROUNDS-1
        s = apply_permutation_round(s, mds, ark1, ark2, r)
    end
    return s
end

# in_off/out_off: 0-based element offsets of the input hashes and the output digest
@inline function merge!(inp, in_off, out, out_off, mds, ark1, ark2)
    @inbounds s = (inp[in_off+1], inp[in_off+2], inp[in_off+3], inp[in_off+4],
                   inp[in_off+5], inp[in_off+6], inp[in_off+7], inp[in_off+8],
                   UInt64(0), UInt64(0), UInt64(0), UInt64(RATE_WIDTH))
    s = apply_rescue_permutation(s, mds, ark1, ark2)
    @inbounds for k in 1:4
        out[out_off+k] = s[k]
    end
    return nothing
end

# The input offsets (idx * (DIGEST_SIZE >> 1)) are as in the original: the
# windows of consecutive work items overlap.
@inline function phase0(i, output_offset, leaves, intermediates, mds, ark1, ark2)
    idx = i - 1
    merge!(leaves, idx * (DIGEST_SIZE >> 1), intermediates, (output_offset + idx) * DIGEST_SIZE,
           mds, ark1, ark2)
end

@inline function phase1(i, offset, intermediates, mds, ark1, ark2)
    idx = i - 1
    merge!(intermediates, (offset << 1) * DIGEST_SIZE + idx * (DIGEST_SIZE >> 1),
           intermediates, (offset + idx) * DIGEST_SIZE, mds, ark1, ark2)
end

function merklize_approach_1(leaves, intermediates, leaf_count, wg_size, mds, ark1, ark2)
    # ensure only working with powers of 2 -many leaves
    @assert (leaf_count & (leaf_count - 1)) == 0
    @assert wg_size <= (leaf_count >> 1)
    output_offset = leaf_count >> 1
    # every launch is followed by a device synchronisation, as in the original
    JACC.parallel_for(range = output_offset, f = phase0,
                      args = (output_offset, leaves, intermediates, mds, ark1, ark2),
                      threads = wg_size, shmem_size = 0)
    rounds = trunc(Int, log2(Float64(leaf_count >> 1)))
    for r in 0:rounds-1
        offset = leaf_count >> (r + 2)
        block_size = min(offset, wg_size)
        JACC.parallel_for(range = offset, f = phase1,
                          args = (offset, intermediates, mds, ark1, ark2),
                          threads = block_size, shmem_size = 0)
    end
    JACC.synchronize()
end

# std::uniform_int_distribution<uint64_t>(a, b) with std::mt19937 (libstdc++):
# the range exceeds the engine's, so it combines two draws (upscaling).
function uniform_u64(g::MT19937, a::UInt64, b::UInt64)
    urange = b - a
    uerngrange = UInt64(1) << 32
    while true
        # the inner call has range [0, urange / 2^32] == the engine's range
        tmp = uerngrange * UInt64(g())
        ret = tmp + UInt64(g())
        (ret > urange || ret < tmp) || return ret + a
    end
end

# Returns the elapsed time of merklize_approach_1 in nanoseconds
function benchmark_merklize_approach_1(leaf_count, wg_size; result = nothing)
    gen = MT19937(19937)
    leaves_h = Vector{UInt64}(undef, leaf_count * DIGEST_SIZE)
    for i in eachindex(leaves_h)
        leaves_h[i] = uniform_u64(gen, UInt64(1), MOD)
    end
    leaves_d = JACC.array(leaves_h)
    intermediates_d = JACC.array(UInt64, leaf_count * DIGEST_SIZE)
    mds_d = JACC.array(MDS)
    ark1_d = JACC.array(ARK1)
    ark2_d = JACC.array(ARK2)

    t = time_ns()
    merklize_approach_1(leaves_d, intermediates_d, leaf_count, wg_size, mds_d, ark1_d, ark2_d)
    ts = time_ns() - t

    result === nothing || copyto!(result, Array(intermediates_d))
    for a in (leaves_d, intermediates_d, mds_d, ark1_d, ark2_d)
        finalize(a)
    end
    return ts
end

function main(args)
    print("\nMerklize ( approach 1 ) using Rescue Prime on F(2**64 - 2**32 + 1) elements\n\n")
    @printf("%11s\t\t%15s\n", "leaves", "total")

    benchmark_merklize_approach_1(64, 1 << 5)  # JIT warm-up, untimed

    dim = 1 << 20
    while dim <= 1 << 24
        tm = 0.0
        for _ in 1:BENCH_ROUND
            tm += Float64(benchmark_merklize_approach_1(dim, 1 << 5))
        end
        tm /= BENCH_ROUND
        # time in nanoseconds
        @printf("%11d\t\t%15g ms\n", dim, tm * 1e-6)
        dim <<= 1
    end
    return 0
end

exit(main(ARGS))
