# bonds: fixed-rate bond pricing (yield by a Newton-safe solver, dirty/clean price, accrued
# amount), from QuantLib. Ported from bonds-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# ---- bondsStructs.h ----

const dataType = Float32

const SIMPLE_INTEREST = Int32(0)
const COMPOUNDED_INTEREST = Int32(1)
const CONTINUOUS_INTEREST = Int32(2)
const SIMPLE_THEN_COMPOUNDED_INTEREST = Int32(3)

const ANNUAL_FREQ = Int32(1)
const SEMIANNUAL_FREQ = Int32(2)

const USE_EXACT_DAY = Int32(0)
const USE_SERIAL_NUMS = Int32(1)

const QL_EPSILON_GPU = 0.000000000000000001f0

const COMPUTE_AMOUNT = Int32(-1)

const ACCURACY = 1.0e-8

struct bondsDateStruct
    month::Int32
    day::Int32
    year::Int32
    dateSerialNum::Int32
end

struct bondStruct
    startDate::bondsDateStruct
    maturityDate::bondsDateStruct
    rate::Float32
end

struct intRateStruct
    rate::dataType
    freq::dataType
    comp::Int32
    dayCounter::Int32
end

struct bondsYieldTermStruct
    forward::dataType
    compounding::dataType
    frequency::dataType
    intRate::intRateStruct
    refDate::bondsDateStruct
    calDate::bondsDateStruct
    dayCounter::Int32
end

struct couponStruct
    paymentDate::bondsDateStruct
    accrualStartDate::bondsDateStruct
    accrualEndDate::bondsDateStruct
    amount::dataType
end

# legs: the original's couponStruct pointer (a 9-element local array on the
# device, malloc(numLegs) on the host); a 9-tuple here.
const MAX_LEGS = 9
struct cashFlowsStruct
    legs::NTuple{MAX_LEGS, couponStruct}
    intRate::intRateStruct
    nominal::Int32
    dayCounter::Int32
end

struct irrFinderStruct
    npv::dataType
    dayCounter::Int32
    comp::Int32
    freq::dataType
    includecurrDateFlows::Bool
    currDate::bondsDateStruct
    npvDate::bondsDateStruct
end

# inArgsStruct and resultsStruct are NamedTuples of arrays (so they can be
# passed to a JACC kernel as they are).

# ---- bondsKernelsGpu.cu / bondsKernelsCpu.cu ----
#
# The device and host versions are the same code except that the host one uses
# double literals (e.g. `/ 360.0`, `1.0 / x`) where the device one casts them to
# dataType, and that the device tables stop at 2020. The functions below take
# the literal type R: Float32 for the device kernel, Float64 for the host.

# Host tables (bondsEngine.cu / bondsKernelsCpu.cu): 1900-2200
const YearOffsetCpu = Int32.((
    0, 366, 731, 1096, 1461, 1827, 2192, 2557, 2922, 3288,
    3653, 4018, 4383, 4749, 5114, 5479, 5844, 6210, 6575, 6940,
    7305, 7671, 8036, 8401, 8766, 9132, 9497, 9862, 10227, 10593,
    10958, 11323, 11688, 12054, 12419, 12784, 13149, 13515, 13880, 14245,
    14610, 14976, 15341, 15706, 16071, 16437, 16802, 17167, 17532, 17898,
    18263, 18628, 18993, 19359, 19724, 20089, 20454, 20820, 21185, 21550,
    21915, 22281, 22646, 23011, 23376, 23742, 24107, 24472, 24837, 25203,
    25568, 25933, 26298, 26664, 27029, 27394, 27759, 28125, 28490, 28855,
    29220, 29586, 29951, 30316, 30681, 31047, 31412, 31777, 32142, 32508,
    32873, 33238, 33603, 33969, 34334, 34699, 35064, 35430, 35795, 36160,
    36525, 36891, 37256, 37621, 37986, 38352, 38717, 39082, 39447, 39813,
    40178, 40543, 40908, 41274, 41639, 42004, 42369, 42735, 43100, 43465,
    43830, 44196, 44561, 44926, 45291, 45657, 46022, 46387, 46752, 47118,
    47483, 47848, 48213, 48579, 48944, 49309, 49674, 50040, 50405, 50770,
    51135, 51501, 51866, 52231, 52596, 52962, 53327, 53692, 54057, 54423,
    54788, 55153, 55518, 55884, 56249, 56614, 56979, 57345, 57710, 58075,
    58440, 58806, 59171, 59536, 59901, 60267, 60632, 60997, 61362, 61728,
    62093, 62458, 62823, 63189, 63554, 63919, 64284, 64650, 65015, 65380,
    65745, 66111, 66476, 66841, 67206, 67572, 67937, 68302, 68667, 69033,
    69398, 69763, 70128, 70494, 70859, 71224, 71589, 71955, 72320, 72685,
    73050, 73415, 73780, 74145, 74510, 74876, 75241, 75606, 75971, 76337,
    76702, 77067, 77432, 77798, 78163, 78528, 78893, 79259, 79624, 79989,
    80354, 80720, 81085, 81450, 81815, 82181, 82546, 82911, 83276, 83642,
    84007, 84372, 84737, 85103, 85468, 85833, 86198, 86564, 86929, 87294,
    87659, 88025, 88390, 88755, 89120, 89486, 89851, 90216, 90581, 90947,
    91312, 91677, 92042, 92408, 92773, 93138, 93503, 93869, 94234, 94599,
    94964, 95330, 95695, 96060, 96425, 96791, 97156, 97521, 97886, 98252,
    98617, 98982, 99347, 99713, 100078, 100443, 100808, 101174, 101539, 101904,
    102269, 102635, 103000, 103365, 103730, 104096, 104461, 104826, 105191, 105557,
    105922, 106287, 106652, 107018, 107383, 107748, 108113, 108479, 108844, 109209,
    109574,
))

const YearIsLeapCpu = Bool.((
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    false, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    false,
))

# Device tables (bondsKernelsGpu.cu): 1900-2020 only, and 2019 is 42735 there (the host table has 43465)
const YearOffsetGpu = Int32.((
    0, 366, 731, 1096, 1461, 1827, 2192, 2557, 2922, 3288,
    3653, 4018, 4383, 4749, 5114, 5479, 5844, 6210, 6575, 6940,
    7305, 7671, 8036, 8401, 8766, 9132, 9497, 9862, 10227, 10593,
    10958, 11323, 11688, 12054, 12419, 12784, 13149, 13515, 13880, 14245,
    14610, 14976, 15341, 15706, 16071, 16437, 16802, 17167, 17532, 17898,
    18263, 18628, 18993, 19359, 19724, 20089, 20454, 20820, 21185, 21550,
    21915, 22281, 22646, 23011, 23376, 23742, 24107, 24472, 24837, 25203,
    25568, 25933, 26298, 26664, 27029, 27394, 27759, 28125, 28490, 28855,
    29220, 29586, 29951, 30316, 30681, 31047, 31412, 31777, 32142, 32508,
    32873, 33238, 33603, 33969, 34334, 34699, 35064, 35430, 35795, 36160,
    36525, 36891, 37256, 37621, 37986, 38352, 38717, 39082, 39447, 39813,
    40178, 40543, 40908, 41274, 41639, 42004, 42369, 42735, 43100, 42735,
    43830,
))

const YearIsLeapGpu = Bool.((
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true, false, false, false, true, false, false, false, true, false,
    false, false, true, false, false, false, true, false, false, false,
    true,
))


yearOffsetTable(::Type{Float32}) = YearOffsetGpu
yearOffsetTable(::Type{Float64}) = YearOffsetCpu
yearIsLeapTable(::Type{Float32}) = YearIsLeapGpu
yearIsLeapTable(::Type{Float64}) = YearIsLeapCpu

const MonthLength = Int32.((31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31))
const MonthLeapLength = Int32.((31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31))
const MonthOffset = Int32.((0, 31, 59, 90, 120, 151,     # Jan - Jun
                            181, 212, 243, 273, 304, 334,  # Jun - Dec
                            365))                          # used in dayOfMonth to bracket day
const MonthLeapOffset = Int32.((0, 31, 60, 91, 121, 152,     # Jan - Jun
                                182, 213, 244, 274, 305, 335,  # Jun - Dec
                                366))                          # used in dayOfMonth to bracket day

@inline monthLengthKernel(month::Int32, leapYear::Bool) =
    @inbounds leapYear ? MonthLeapLength[month] : MonthLength[month]

@inline monthOffsetKernel(m::Int32, leapYear::Bool) =
    @inbounds leapYear ? MonthLeapOffset[m] : MonthOffset[m]

# the list of all December 31st in the preceding year
# e.g. for 1901 yearOffset[1] is 366, that is, December 31 1900
@inline yearOffsetKernel(::Type{R}, y::Int32) where {R} = @inbounds yearOffsetTable(R)[y - Int32(1900) + Int32(1)]

@inline isLeapKernel(::Type{R}, y::Int32) where {R} = @inbounds yearIsLeapTable(R)[y - Int32(1900) + Int32(1)]

@inline function intializeDateKernel(::Type{R}, d::Int32, m::Int32, y::Int32) where {R}
    leap = isLeapKernel(R, y)
    offset = monthOffsetKernel(m, leap)
    return bondsDateStruct(m, d, y, d + offset + yearOffsetKernel(R, y))
end

@inline yearFraction(::Type{R}, d1::bondsDateStruct, d2::bondsDateStruct, dayCounter::Int32) where {R} =
    dataType(dayCount(d1, d2, dayCounter) / R(360.0))

@inline function dayCount(d1::bondsDateStruct, d2::bondsDateStruct, dayCounter::Int32)
    if dayCounter == USE_EXACT_DAY
        dd1, dd2 = d1.day, d2.day
        mm1, mm2 = d1.month, d2.month
        yy1, yy2 = d1.year, d2.year

        if dd2 == Int32(31) && dd1 < Int32(30)
            dd2 = Int32(1)
            mm2 += Int32(1)
        end

        return Int32(360) * (yy2 - yy1) + Int32(30) * (mm2 - mm1 - Int32(1)) +
               max(Int32(0), Int32(30) - dd1) + min(Int32(30), dd2)
    else
        return d2.dateSerialNum - d1.dateSerialNum
    end
end

@inline couponNotional() = dataType(100.0)
@inline bondNotional() = dataType(100.0)
@inline fixedRateCouponNominal() = dataType(100.0)

@inline eventHasOccurred(currDate::bondsDateStruct, eventDate::bondsDateStruct) =
    eventDate.dateSerialNum > currDate.dateSerialNum

@inline cashFlowHasOccurred(refDate::bondsDateStruct, eventDate::bondsDateStruct) =
    eventHasOccurred(refDate, eventDate)

@inline function advanceDate(::Type{R}, date::bondsDateStruct, numMonthsAdvance::Int32) where {R}
    d = date.day
    m = date.month + numMonthsAdvance
    y = date.year

    while m > Int32(12)
        m -= Int32(12)
        y += Int32(1)
    end

    while m < Int32(1)
        m += Int32(12)
        y -= Int32(1)
    end

    length = monthLengthKernel(m, isLeapKernel(R, y))
    if d > length
        d = length
    end

    return intializeDateKernel(R, d, m, y)
end

@inline function getNumCashFlows(::Type{R}, inArgs, bondNum::Int32) where {R}
    numCashFlows = Int32(0)

    @inbounds b = inArgs.bond[bondNum + Int32(1)]
    currCashflowDate = b.maturityDate

    while currCashflowDate.dateSerialNum > b.startDate.dateSerialNum
        numCashFlows += Int32(1)
        currCashflowDate = advanceDate(R, currCashflowDate, Int32(-6))
    end

    return numCashFlows + Int32(1)
end

@inline leg(cashFlows::cashFlowsStruct, i::Int32) = @inbounds cashFlows.legs[i + Int32(1)]

@inline getDirtyPrice(::Type{R}, inArgs, bondNum::Int32, cashFlows::cashFlowsStruct, numLegs::Int32) where {R} =
    discountingBondEngineCalculateSettlementValue(R, inArgs, bondNum, cashFlows, numLegs) * dataType(100.0) / bondNotional()

@inline getAccruedAmount(::Type{R}, inArgs, date::bondsDateStruct, bondNum::Int32, cashFlows::cashFlowsStruct, numLegs::Int32) where {R} =
    bondAccruedAmount(R, inArgs, date, bondNum, cashFlows, numLegs)

@inline function discountingBondEngineCalculateSettlementValue(::Type{R}, inArgs, bondNum::Int32,
                                                               cashFlows::cashFlowsStruct, numLegs::Int32) where {R}
    @inbounds currDate = inArgs.currDate[bondNum + Int32(1)]
    @inbounds startDate = inArgs.bond[bondNum + Int32(1)].startDate

    if currDate.dateSerialNum < startDate.dateSerialNum
        currDate = startDate
    end

    # a bond's cashflow on settlement date is never taken into account
    return cashFlowsNpv(R, cashFlows, @inbounds(inArgs.discountCurve[bondNum + Int32(1)]),
                        false, currDate, currDate, numLegs)
end

@inline function bondAccruedAmount(::Type{R}, inArgs, date::bondsDateStruct, bondNum::Int32,
                                   cashFlows::cashFlowsStruct, numLegs::Int32) where {R}
    currentNotional = bondNotional()
    if currentNotional == R(0.0)
        return dataType(0.0)
    end

    return bondFunctionsAccruedAmount(R, inArgs, date, bondNum, cashFlows, numLegs)
end

@inline bondFunctionsAccruedAmount(::Type{R}, inArgs, date::bondsDateStruct, bondNum::Int32,
                                   cashFlows::cashFlowsStruct, numLegs::Int32) where {R} =
    cashFlowsAccruedAmount(R, cashFlows, false, date, numLegs, inArgs, bondNum) * dataType(100.0) / bondNotional()

@inline function cashFlowsAccruedAmount(::Type{R}, cashFlows::cashFlowsStruct, includecurrDateFlows::Bool,
                                        currDate::bondsDateStruct, numLegs::Int32, inArgs, bondNum::Int32) where {R}
    legComputeNum = cashFlowsNextCashFlowNum(cashFlows, currDate, numLegs)

    result = dataType(0.0)

    i = legComputeNum
    while i < numLegs
        result += fixedRateCouponAccruedAmount(R, cashFlows, i, currDate, inArgs, bondNum)
        i += Int32(1)
    end

    return result
end

@inline function fixedRateCouponAccruedAmount(::Type{R}, cashFlows::cashFlowsStruct, numLeg::Int32,
                                              d::bondsDateStruct, inArgs, bondNum::Int32) where {R}
    l = leg(cashFlows, numLeg)
    if d.dateSerialNum <= l.accrualStartDate.dateSerialNum ||
       d.dateSerialNum > @inbounds(inArgs.maturityDate[bondNum + Int32(1)]).dateSerialNum
        return dataType(0.0)
    else
        endDate = l.accrualEndDate
        if d.dateSerialNum < l.accrualEndDate.dateSerialNum
            endDate = d
        end

        return dataType(fixedRateCouponNominal() *
                        (interestRateCompoundFactor(R, cashFlows.intRate, l.accrualStartDate, endDate,
                                                    cashFlows.dayCounter) - R(1.0)))
    end
end

@inline function cashFlowsNpv(::Type{R}, cashFlows::cashFlowsStruct, discountCurve::bondsYieldTermStruct,
                              includecurrDateFlows::Bool, currDate::bondsDateStruct, npvDate::bondsDateStruct,
                              numLegs::Int32) where {R}
    npvDate = currDate

    totalNPV = dataType(0.0)

    for i in Int32(0):(numLegs - Int32(1))
        if !cashFlowHasOccurred(leg(cashFlows, i).paymentDate, currDate)
            totalNPV += fixedRateCouponAmount(R, cashFlows, i) *
                        bondsYieldTermStructureDiscount(R, discountCurve, leg(cashFlows, i).paymentDate)
        end
    end

    return totalNPV / bondsYieldTermStructureDiscount(R, discountCurve, npvDate)
end

@inline function bondsYieldTermStructureDiscount(::Type{R}, ytStruct::bondsYieldTermStruct, t::bondsDateStruct) where {R}
    intRate = intRateStruct(ytStruct.forward, ytStruct.frequency, unsafe_trunc(Int32, ytStruct.compounding),
                            ytStruct.intRate.dayCounter)
    return flatForwardDiscountImpl(R, intRate, yearFraction(R, ytStruct.refDate, t, ytStruct.dayCounter))
end

@inline flatForwardDiscountImpl(::Type{R}, intRate::intRateStruct, t::dataType) where {R} =
    interestRateDiscountFactor(R, intRate, t)

@inline interestRateDiscountFactor(::Type{R}, intRate::intRateStruct, t::dataType) where {R} =
    dataType(R(1.0) / interestRateCompoundFactorTwoArgs(R, intRate, t))

@inline function interestRateCompoundFactorTwoArgs(::Type{R}, intRate::intRateStruct, t::dataType) where {R}
    if intRate.comp == SIMPLE_INTEREST
        return dataType(R(1.0) + intRate.rate * t)
    elseif intRate.comp == COMPOUNDED_INTEREST
        return (dataType(1.0) + intRate.rate / intRate.freq)^(intRate.freq * t)
    elseif intRate.comp == CONTINUOUS_INTEREST
        return exp(intRate.rate * t)
    end
    return dataType(0.0)
end

@inline function fixedRateCouponAmount(::Type{R}, cashFlows::cashFlowsStruct, numLeg::Int32) where {R}
    l = leg(cashFlows, numLeg)
    if l.amount == COMPUTE_AMOUNT
        return dataType(fixedRateCouponNominal() *
                        (interestRateCompoundFactor(R, cashFlows.intRate, l.accrualStartDate, l.accrualEndDate,
                                                    cashFlows.dayCounter) - R(1.0)))
    else
        return l.amount
    end
end

@inline function interestRateCompoundFactor(::Type{R}, intRate::intRateStruct, d1::bondsDateStruct,
                                            d2::bondsDateStruct, dayCounter::Int32) where {R}
    t = yearFraction(R, d1, d2, dayCounter)
    return interestRateCompoundFactorTwoArgs(R, intRate, t)
end

@inline function interestRateImpliedRate(::Type{R}, compound::dataType, comp::Int32, freq::dataType, t::dataType) where {R}
    r = 0.0f0
    if compound == R(1.0)
        r = 0.0f0
    else
        if comp == SIMPLE_INTEREST
            r = dataType((compound - R(1.0)) / t)
        elseif comp == COMPOUNDED_INTEREST
            r = (compound^(1.0f0 / (freq * t)) - 1.0f0) * freq
        end
    end
    return r
end

@inline function cashFlowsNextCashFlow(cashFlows::cashFlowsStruct, currDate::bondsDateStruct, numLegs::Int32)
    for i in Int32(0):(numLegs - Int32(1))
        if !cashFlowHasOccurred(leg(cashFlows, i).paymentDate, currDate)
            return leg(cashFlows, i)
        end
    end
    return leg(cashFlows, numLegs - Int32(1))
end

@inline function cashFlowsNextCashFlowNum(cashFlows::cashFlowsStruct, currDate::bondsDateStruct, numLegs::Int32)
    for i in Int32(0):(numLegs - Int32(1))
        if !cashFlowHasOccurred(leg(cashFlows, i).paymentDate, currDate)
            return i
        end
    end
    return numLegs - Int32(1)
end

@inline function getBondYield(::Type{R}, cleanPrice::dataType, dc::Int32, comp::Int32, freq::dataType,
                              settlement::bondsDateStruct, accuracy::dataType, maxEvaluations::Int32,
                              currInArgs, bondNum::Int32, cashFlows::cashFlowsStruct, numLegs::Int32) where {R}
    currentNotional = bondNotional()

    if currentNotional == R(0.0)
        return dataType(0.0)
    end

    @inbounds startDate = currInArgs.bond[bondNum + Int32(1)].startDate
    if startDate.dateSerialNum > settlement.dateSerialNum
        settlement = startDate
    end

    return getBondFunctionsYield(R, cleanPrice, dc, comp, freq, settlement, accuracy, maxEvaluations,
                                 currInArgs, bondNum, cashFlows, numLegs)
end

@inline function getBondFunctionsYield(::Type{R}, cleanPrice::dataType, dc::Int32, comp::Int32, freq::dataType,
                                       settlement::bondsDateStruct, accuracy::dataType, maxEvaluations::Int32,
                                       currInArgs, bondNum::Int32, cashFlows::cashFlowsStruct, numLegs::Int32) where {R}
    dirtyPrice = cleanPrice + bondFunctionsAccruedAmount(R, currInArgs, settlement, bondNum, cashFlows, numLegs)
    dirtyPrice = dataType(dirtyPrice / (R(100.0) / bondNotional()))

    return getCashFlowsYield(R, cashFlows, dirtyPrice, dc, comp, freq, false, settlement, settlement, numLegs,
                             accuracy, maxEvaluations, dataType(0.05))
end

@inline function getCashFlowsYield(::Type{R}, leg::cashFlowsStruct, npv::dataType, dayCounter::Int32,
                                   compounding::Int32, frequency::dataType, includecurrDateFlows::Bool,
                                   currDate::bondsDateStruct, npvDate::bondsDateStruct, numLegs::Int32,
                                   accuracy::dataType, maxIterations::Int32, guess::dataType) where {R}
    # Brent solver;
    maxEvaluations_ = maxIterations
    objFunction = irrFinderStruct(npv, dayCounter, compounding, frequency, includecurrDateFlows, currDate, npvDate)

    return solverSolve(R, maxEvaluations_, objFunction, accuracy, guess, dataType(guess / R(10.0)), leg, numLegs)
end

# solverStruct is passed by value and updated locally in the original; its
# fields are local variables here.
@inline function solverSolve(::Type{R}, maxEvaluations_::Int32, f::irrFinderStruct, accuracy::dataType,
                             guess::dataType, step::dataType, cashFlows::cashFlowsStruct, numLegs::Int32) where {R}
    # check whether we really want to use epsilon
    accuracy = max(accuracy, QL_EPSILON_GPU)

    growthFactor = dataType(1.6)
    flipflop = Int32(-1)

    root_ = guess
    fxMax_ = fOp(R, f, root_, cashFlows, numLegs)

    # monotonically crescent bias, as in optionValue(volatility)
    if close(fxMax_, dataType(0.0))
        return root_
    elseif close(fxMax_, dataType(0.0))
        xMin_ = root_ - step
        fxMin_ = fOp(R, f, xMin_, cashFlows, numLegs)
        xMax_ = root_
    else
        xMin_ = root_
        fxMin_ = fxMax_
        xMax_ = root_ + step
        fxMax_ = fOp(R, f, xMax_, cashFlows, numLegs)
    end

    evaluationNumber_ = Int32(2)
    while evaluationNumber_ <= maxEvaluations_
        if fxMin_ * fxMax_ <= R(0.0)
            if close(fxMin_, dataType(0.0))
                return xMin_
            end
            if close(fxMax_, dataType(0.0))
                return xMax_
            end
            root_ = dataType((xMax_ + xMin_) / R(2.0))
            return solveImpl(R, maxEvaluations_, evaluationNumber_, root_, xMin_, xMax_, fxMin_,
                             f, accuracy, cashFlows, numLegs)
        end
        if abs(fxMin_) < abs(fxMax_)
            xMin_ = xMin_ + growthFactor * (xMin_ - xMax_)
            fxMin_ = fOp(R, f, xMin_, cashFlows, numLegs)
        elseif abs(fxMin_) > abs(fxMax_)
            xMax_ = xMax_ + growthFactor * (xMax_ - xMin_)
            fxMax_ = fOp(R, f, xMax_, cashFlows, numLegs)
        elseif flipflop == Int32(-1)
            xMin_ = xMin_ + growthFactor * (xMin_ - xMax_)
            fxMin_ = fOp(R, f, xMin_, cashFlows, numLegs)
            evaluationNumber_ += Int32(1)
            flipflop = Int32(1)
        elseif flipflop == Int32(1)
            xMax_ = xMax_ + growthFactor * (xMax_ - xMin_)
            fxMax_ = fOp(R, f, xMax_, cashFlows, numLegs)
            flipflop = Int32(-1)
        end
        evaluationNumber_ += Int32(1)
    end

    return dataType(0.0)
end

@inline function cashFlowsNpvYield(::Type{R}, cashFlows::cashFlowsStruct, y::intRateStruct, includecurrDateFlows::Bool,
                                   currDate::bondsDateStruct, npvDate::bondsDateStruct, numLegs::Int32) where {R}
    npv = dataType(0.0)
    discount = dataType(1.0)
    lastDate = npvDate  # (uninitialized in the original; always set before use)
    first = true

    for i in Int32(0):(numLegs - Int32(1))
        l = leg(cashFlows, i)
        if cashFlowHasOccurred(l.paymentDate, currDate)
            continue
        end

        couponDate = l.paymentDate
        amount = fixedRateCouponAmount(R, cashFlows, i)
        if first
            first = false
            if i > Int32(0)
                lastDate = advanceDate(R, l.paymentDate, Int32(-1) * Int32(6))
            else
                lastDate = l.accrualStartDate
            end
            discount *= interestRateDiscountFactor(R, y, yearFraction(R, npvDate, couponDate, y.dayCounter))
        else
            discount *= interestRateDiscountFactor(R, y, yearFraction(R, lastDate, couponDate, y.dayCounter))
        end

        lastDate = couponDate

        npv += amount * discount
    end

    return npv
end

@inline function fOp(::Type{R}, f::irrFinderStruct, y::dataType, cashFlows::cashFlowsStruct, numLegs::Int32) where {R}
    yield = intRateStruct(y, f.freq, f.comp, f.dayCounter)

    NPV = cashFlowsNpvYield(R, cashFlows, yield, false, f.currDate, f.npvDate, numLegs)

    return f.npv - NPV
end

@inline function fDerivative(::Type{R}, f::irrFinderStruct, y::dataType, cashFlows::cashFlowsStruct, numLegs::Int32) where {R}
    yield = intRateStruct(y, f.freq, f.comp, f.dayCounter)

    return modifiedDuration(R, cashFlows, yield, f.includecurrDateFlows, f.currDate, f.npvDate, numLegs)
end

@inline close(x::dataType, y::dataType) = closeThreeArgs(x, y, Int32(42))

@inline function closeThreeArgs(x::dataType, y::dataType, n::Int32)
    diff = abs(x - y)
    tolerance = n * QL_EPSILON_GPU

    return diff <= tolerance * abs(x) && diff <= tolerance * abs(y)
end

@inline enforceBounds(x::dataType) = x

@inline function solveImpl(::Type{R}, maxEvaluations_::Int32, evaluationNumber_::Int32, root_::dataType,
                           xMin_::dataType, xMax_::dataType, fxMin_::dataType, f::irrFinderStruct,
                           xAccuracy::dataType, cashFlows::cashFlowsStruct, numLegs::Int32) where {R}
    # Orient the search so that f(xl) < 0
    if fxMin_ < R(0.0)
        xl = xMin_
        xh = xMax_
    else
        xh = xMin_
        xl = xMax_
    end

    # the "stepsize before last"
    dxold = xMax_ - xMin_
    # it was dxold=std::fabs(xMax_-xMin_); in Numerical Recipes
    # here (xMax_-xMin_ > 0) is verified in the constructor

    # and the last step
    dx = dxold

    froot = fOp(R, f, root_, cashFlows, numLegs)
    dfroot = fDerivative(R, f, root_, cashFlows, numLegs)

    evaluationNumber_ += Int32(1)

    while evaluationNumber_ <= maxEvaluations_
        # Bisect if (out of range || not decreasing fast enough)
        if (((root_ - xh) * dfroot - froot) * ((root_ - xl) * dfroot - froot) > R(0.0)) ||
           (abs(R(2.0) * froot) > abs(dxold * dfroot))
            dxold = dx
            dx = dataType((xh - xl) / R(2.0))
            root_ = xl + dx
        else
            dxold = dx
            dx = froot / dfroot
            root_ -= dx
        end

        # Convergence criterion
        if abs(dx) < xAccuracy
            return root_
        end
        froot = fOp(R, f, root_, cashFlows, numLegs)
        dfroot = fDerivative(R, f, root_, cashFlows, numLegs)
        evaluationNumber_ += Int32(1)
        if froot < R(0.0)
            xl = root_
        else
            xh = root_
        end
    end

    return root_
end

@inline function modifiedDuration(::Type{R}, cashFlows::cashFlowsStruct, y::intRateStruct, includecurrDateFlows::Bool,
                                  currDate::bondsDateStruct, npvDate::bondsDateStruct, numLegs::Int32) where {R}
    P = dataType(0.0)
    dPdy = dataType(0.0)
    r = y.rate
    N = y.freq
    dc = y.dayCounter

    for i in Int32(0):(numLegs - Int32(1))
        l = leg(cashFlows, i)
        if !cashFlowHasOccurred(l.paymentDate, currDate)
            t = yearFraction(R, npvDate, l.paymentDate, dc)
            c = fixedRateCouponAmount(R, cashFlows, i)
            B = interestRateDiscountFactor(R, y, t)

            P += c * B
            if y.comp == SIMPLE_INTEREST
                dPdy -= c * B * B * t
            end
            if y.comp == COMPOUNDED_INTEREST
                dPdy -= c * t * B / (1 + r / N)
            end
            if y.comp == CONTINUOUS_INTEREST
                dPdy -= c * B * t
            end
            if y.comp == SIMPLE_THEN_COMPOUNDED_INTEREST
                if t <= R(1.0) / N
                    dPdy -= c * B * B * t
                else
                    dPdy -= c * t * B / (dataType(1) + r / N)
                end
            end
        end
    end

    if P == R(0.0)  # no cashflows
        return dataType(0.0)
    end
    return (-1 * dPdy) / P  # reverse derivative sign
end

const EMPTY_DATE = bondsDateStruct(0, 0, 0, 0)
const EMPTY_COUPON = couponStruct(EMPTY_DATE, EMPTY_DATE, EMPTY_DATE, 0.0f0)

# currStartDate, then N - 1 six-month advances of it
@inline date_chain(::Type{R}, d::bondsDateStruct, ::Val{1}) where {R} = (d,)
@inline date_chain(::Type{R}, d::bondsDateStruct, ::Val{N}) where {R, N} =
    (d, date_chain(R, advanceDate(R, d, Int32(6)), Val(N - 1))...)

# Body of the `bonds` kernel (device, R = Float32) and of the loop in
# getBondsResultsCpu (host, R = Float64).
@inline function bond_body(::Type{R}, inArgs, results, bondNum::Int32) where {R}
    numLegs = getNumCashFlows(R, inArgs, bondNum)
    @inbounds b = inArgs.bond[bondNum + Int32(1)]
    @inbounds currDate = inArgs.currDate[bondNum + Int32(1)]

    intRate = intRateStruct(b.rate, ANNUAL_FREQ, SIMPLE_INTEREST, USE_EXACT_DAY)

    currStartDate = advanceDate(R, b.maturityDate, (numLegs - Int32(1)) * Int32(-6))
    # The original fills the legs in a loop, advancing currStartDate/currEndDate
    # by six months each time. Writing a tuple at a run-time index rewrites all
    # of it (1.5x slower kernel), so the dates are computed first and the legs
    # built from them: dates[c + 1] is currStartDate at iteration c (the
    # advances past the last leg are not used; the years stay inside the tables).
    dates = date_chain(R, currStartDate, Val(MAX_LEGS))
    legs = ntuple(Val(MAX_LEGS)) do k
        if k < numLegs
            couponStruct(dates[min(k + 1, MAX_LEGS)], dates[k], dates[min(k + 1, MAX_LEGS)], dataType(COMPUTE_AMOUNT))
        elseif k == numLegs
            couponStruct(b.maturityDate, currDate, currDate, dataType(100.0))
        else
            EMPTY_COUPON
        end
    end

    cashFlows = cashFlowsStruct(legs, intRate, Int32(100), USE_EXACT_DAY)

    fwd = getBondYield(R, @inbounds(inArgs.bondCleanPrice[bondNum + Int32(1)]), USE_EXACT_DAY, COMPOUNDED_INTEREST,
                       dataType(2.0), currDate, dataType(ACCURACY), Int32(100), inArgs, bondNum, cashFlows, numLegs)
    @inbounds results.bondForwardVal[bondNum + Int32(1)] = fwd
    @inbounds dcurve = inArgs.discountCurve[bondNum + Int32(1)]
    @inbounds inArgs.discountCurve[bondNum + Int32(1)] =
        bondsYieldTermStruct(fwd, dcurve.compounding, dcurve.frequency, dcurve.intRate, dcurve.refDate,
                             dcurve.calDate, dcurve.dayCounter)
    dirtyPrice = getDirtyPrice(R, inArgs, bondNum, cashFlows, numLegs)
    accrued = getAccruedAmount(R, inArgs, currDate, bondNum, cashFlows, numLegs)
    @inbounds results.dirtyPrice[bondNum + Int32(1)] = dirtyPrice
    @inbounds results.accruedAmountCurrDate[bondNum + Int32(1)] = accrued
    @inbounds results.cleanPrice[bondNum + Int32(1)] = dirtyPrice - accrued
    return nothing
end

@inline function bonds(i, inArgs, results, n::Int32)
    bondNum = (i - 1) % Int32
    if bondNum < n
        bond_body(Float32, inArgs, results, bondNum)
    end
    return nothing
end

# Returns the kernel time in ns.
function getBondsResultsGpu(inArgsHost, resultsFrom, numBonds)
    inArgs = map(JACC.array, inArgsHost)
    results = map(a -> JACC.array(dataType, length(a)), resultsFrom)

    grid = Int(ceil(Float32(numBonds) / 256.0f0))
    ktime = elapsed_ns() do
        JACC.parallel_for(range = grid * 256, f = bonds, threads = 256, shmem_size = 0, sync = false,
                          args = (inArgs, results, Int32(numBonds)))
    end

    for k in keys(resultsFrom)
        copyto!(resultsFrom[k], results[k])
    end
    foreach(finalize, inArgs)
    foreach(finalize, results)
    return Int(ktime)
end

function getBondsResultsCpu(inArgs, results, totNumRuns)
    for bondNum in Int32(0):Int32(totNumRuns - 1)
        bond_body(Float64, inArgs, results, bondNum)
    end
end

# ---- bondsEngine.cu ----

monthOffsetCpu(m, leapYear) = leapYear ? MonthLeapOffset[m] : MonthOffset[m]
yearOffsetCpu(y) = YearOffsetCpu[y - 1900 + 1]
isLeapCpu(y) = YearIsLeapCpu[y - 1900 + 1]

function intializeDateCpu(d, m, y)
    leap = isLeapCpu(y)
    offset = monthOffsetCpu(m, leap)
    return bondsDateStruct(m, d, y, d + offset + yearOffsetCpu(y))
end

newResults(n) = (dirtyPrice = Vector{dataType}(undef, n), accruedAmountCurrDate = Vector{dataType}(undef, n),
                 cleanPrice = Vector{dataType}(undef, n), bondForwardVal = Vector{dataType}(undef, n))

function runBoundsEngine(repeat)
    # can run multiple times with different number of bonds by uncommenting these lines
    nBondsArray = (1000000,)

    for numTime in 0:0
        numBonds = nBondsArray[numTime + 1]
        @printf("\nNumber of Bonds: %d\n\n", numBonds)

        inArgsHost = (discountCurve = Vector{bondsYieldTermStruct}(undef, numBonds),
                      repoCurve = Vector{bondsYieldTermStruct}(undef, numBonds),
                      currDate = Vector{bondsDateStruct}(undef, numBonds),
                      maturityDate = Vector{bondsDateStruct}(undef, numBonds),
                      bondCleanPrice = Vector{dataType}(undef, numBonds),
                      bond = Vector{bondStruct}(undef, numBonds),
                      dummyStrike = Vector{dataType}(undef, numBonds))

        g = CRand(123)
        noRate = intRateStruct(0, 0, 0, 0)  # never set in the original

        for numBond in 1:numBonds
            repoRate = dataType(0.07)

            repoCompounding = SIMPLE_INTEREST
            repoCompoundFreq = dataType(1)

            # assume a ten year bond- this is irrelevant
            # (gcc evaluates the arguments right to left: year, month, day)
            y = 1999 - (crand(g) % 2); m = crand(g) % 12 + 1; d = crand(g) % 28 + 1
            bondIssueDate = intializeDateCpu(d, m, y)
            y = 2000 + (crand(g) % 2); m = crand(g) % 12 + 1; d = crand(g) % 28 + 1
            bondMaturityDate = intializeDateCpu(d, m, y)

            todaysDate = intializeDateCpu(bondMaturityDate.day - 1, bondMaturityDate.month, bondMaturityDate.year)

            rate = Float32(0.08 + (Float64(Float32(crand(g)) / Float32(HeCBenchJACC.RAND_MAX)) - 0.5) * 0.1)
            bond = bondStruct(bondIssueDate, bondMaturityDate, rate)

            bondCouponFrequency = dataType(2)

            bondCleanPrice = dataType(89.97693786)

            bondCurve = bondsYieldTermStruct(-0.1f0, dataType(COMPOUNDED_INTEREST), bondCouponFrequency, noRate,
                                             todaysDate, todaysDate, USE_EXACT_DAY)

            dummyStrike = dataType(91.5745)

            repoCurve = bondsYieldTermStruct(repoRate, dataType(repoCompounding), repoCompoundFreq, noRate,
                                             todaysDate, todaysDate, USE_SERIAL_NUMS)

            inArgsHost.discountCurve[numBond] = bondCurve
            inArgsHost.repoCurve[numBond] = repoCurve
            inArgsHost.currDate[numBond] = todaysDate
            inArgsHost.maturityDate[numBond] = bondMaturityDate
            inArgsHost.bondCleanPrice[numBond] = bondCleanPrice
            inArgsHost.bond[numBond] = bond
            inArgsHost.dummyStrike[numBond] = dummyStrike
        end
        h = numBonds ÷ 2 + 1
        @printf("Inputs for bond with index %d\n", numBonds ÷ 2)
        @printf("Bond Issue Date: %d-%d-%d\n", inArgsHost.bond[h].startDate.month,
                inArgsHost.bond[h].startDate.day, inArgsHost.bond[h].startDate.year)
        @printf("Bond Maturity Date: %d-%d-%d\n", inArgsHost.bond[h].maturityDate.month,
                inArgsHost.bond[h].maturityDate.day, inArgsHost.bond[h].maturityDate.year)
        @printf("Bond rate: %f\n\n", inArgsHost.bond[h].rate)

        resultsHost = newResults(numBonds)
        resultsFromGpu = newResults(numBonds)

        # JIT warm-up: the whole device part on a few bonds (not timed)
        let w = map(a -> a[1:1024], inArgsHost)
            getBondsResultsGpu(w, newResults(1024), 1024)
        end

        ktimeGpu = 0
        start = time_ns()
        for _ in 1:repeat
            ktimeGpu += getBondsResultsGpu(inArgsHost, resultsFromGpu, numBonds)
        end
        timeGpu = Float64(time_ns() - start)

        println("Run on GPU")
        @printf("Average kernel execution time on GPU: %f (ms)  \n\n", ktimeGpu * 1e-6 / repeat)
        @printf("Average processing time on GPU: %f (ms)  \n\n", timeGpu * 1e-6 / repeat)

        totPrice = 0.0
        for numBond1 in 1:numBonds
            totPrice += resultsFromGpu.dirtyPrice[numBond1]
        end

        @printf("Sum of output dirty prices on GPU: %f\n", totPrice)
        @printf("Outputs on GPU for bond with index %d: \n", numBonds ÷ 2)
        @printf("Dirty Price: %f\n", resultsFromGpu.dirtyPrice[h])
        @printf("Accrued Amount: %f\n", resultsFromGpu.accruedAmountCurrDate[h])
        @printf("Clean Price: %f\n", resultsFromGpu.cleanPrice[h])
        @printf("Bond Forward Val: %f\n\n", resultsFromGpu.bondForwardVal[h])

        # JIT warm-up of the host version on a copy (it updates discountCurve in place)
        getBondsResultsCpu(map(copy, inArgsHost), newResults(numBonds), 1)

        start = time_ns()
        for _ in 1:2
            getBondsResultsCpu(inArgsHost, resultsHost, numBonds)
        end
        timeCpu = Float64(time_ns() - start)

        println("Run on CPU")
        @printf("Average processing time on CPU: %f (ms)  \n\n", timeCpu * 1e-6 / 2)

        totPrice = 0.0
        for numBond1 in 1:numBonds
            totPrice += resultsHost.dirtyPrice[numBond1]
        end
        @printf("Sum of output dirty prices on CPU: %f\n", totPrice)
        @printf("Outputs on CPU for bond with index %d: \n", numBonds ÷ 2)
        @printf("Dirty Price: %f\n", resultsHost.dirtyPrice[h])
        @printf("Accrued Amount: %f\n", resultsHost.accruedAmountCurrDate[h])
        @printf("Clean Price: %f\n", resultsHost.cleanPrice[h])
        @printf("Bond Forward Val: %f\n\n", resultsHost.bondForwardVal[h])

        @printf("Speedup using GPU: %f\n", (timeCpu / 2) / (timeGpu / repeat))
    end
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])
    runBoundsEngine(repeat)
end

main(ARGS)
