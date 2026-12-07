# black-scholes: European option prices with the Black-Scholes analytic engine (from QuantLib).
# Ported from black-scholes-cuda. Usage: julia --project=../jacc-common main.jl <repeat>
import JACC
JACC.@init_backend
using Printf
include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
using .HeCBenchJACC

# ---- blackScholesAnalyticEngineStructs.cuh ----

# define the thread block size
const THREAD_BLOCK_SIZE = 256

struct payoffStruct
    type::Int32
    strike::Float32
end

struct yieldTermStruct
    timeYearFraction::Float32
    forward::Float32
end

struct blackVolStruct
    timeYearFraction::Float32
    volatility::Float32
end

struct blackScholesMertStruct
    x0::Float32
    dividendTS::yieldTermStruct
    riskFreeTS::yieldTermStruct
    blackVolTS::blackVolStruct
end

struct optionStruct
    payoff::payoffStruct
    yearFractionTime::Float32
    pricingEngine::blackScholesMertStruct
end

# The original fills a blackCalcStruct in place; here each init function
# returns the new value. (The unused fields variance, DxDs, DxDstrike, ... are kept.)
struct blackCalcStruct
    strike::Float32
    forward::Float32
    stdDev::Float32
    discount::Float32
    variance::Float32
    d1::Float32
    d2::Float32
    alpha::Float32
    beta::Float32
    DalphaDd1::Float32
    DbetaDd2::Float32
    n_d1::Float32
    cum_d1::Float32
    n_d2::Float32
    cum_d2::Float32
    x::Float32
    DxDs::Float32
    DxDstrike::Float32
end

struct normalDistStruct
    average::Float32
    sigma::Float32
    denominator::Float32
    derNormalizationFactor::Float32
    normalizationFactor::Float32
end

# define into for each type of option
const CALL = Int32(0)
const PUT = Int32(1)

struct optionInputStruct
    type::Int32
    strike::Float32
    spot::Float32
    q::Float32
    r::Float32
    t::Float32
    vol::Float32
    value::Float32
    tol::Float32
end

# ---- errorFunctConsts.cuh ----

const M_1_SQRTPI = Float32(big"0.564189583547756286948")
const M_SQRT_2 = Float32(big"0.7071067811865475244008443621048490392848359376887")
const ERROR_FUNCT_tiny = Float32(big"0.000000000000000000001")
const ERROR_FUNCT_one = Float32(big"1.00000000000000000000e+00")
const ERROR_FUNCT_erx = Float32(big"8.45062911510467529297e-01")
const ERROR_FUNCT_efx = Float32(big"1.28379167095512586316e-01")
const ERROR_FUNCT_efx8 = Float32(big"1.02703333676410069053e+00")
const ERROR_FUNCT_pp0 = Float32(big"1.28379167095512558561e-01")
const ERROR_FUNCT_pp1 = Float32(big"-3.25042107247001499370e-01")
const ERROR_FUNCT_pp2 = Float32(big"-2.84817495755985104766e-02")
const ERROR_FUNCT_pp3 = Float32(big"-5.77027029648944159157e-03")
const ERROR_FUNCT_pp4 = Float32(big"-2.37630166566501626084e-05")
const ERROR_FUNCT_qq1 = Float32(big"3.97917223959155352819e-01")
const ERROR_FUNCT_qq2 = Float32(big"6.50222499887672944485e-02")
const ERROR_FUNCT_qq3 = Float32(big"5.08130628187576562776e-03")
const ERROR_FUNCT_qq4 = Float32(big"1.32494738004321644526e-04")
const ERROR_FUNCT_qq5 = Float32(big"-3.96022827877536812320e-06")
const ERROR_FUNCT_pa0 = Float32(big"-2.36211856075265944077e-03")
const ERROR_FUNCT_pa1 = Float32(big"4.14856118683748331666e-01")
const ERROR_FUNCT_pa2 = Float32(big"-3.72207876035701323847e-01")
const ERROR_FUNCT_pa3 = Float32(big"3.18346619901161753674e-01")
const ERROR_FUNCT_pa4 = Float32(big"-1.10894694282396677476e-01")
const ERROR_FUNCT_pa5 = Float32(big"3.54783043256182359371e-02")
const ERROR_FUNCT_pa6 = Float32(big"-2.16637559486879084300e-03")
const ERROR_FUNCT_qa1 = Float32(big"1.06420880400844228286e-01")
const ERROR_FUNCT_qa2 = Float32(big"5.40397917702171048937e-01")
const ERROR_FUNCT_qa3 = Float32(big"7.18286544141962662868e-02")
const ERROR_FUNCT_qa4 = Float32(big"1.26171219808761642112e-01")
const ERROR_FUNCT_qa5 = Float32(big"1.36370839120290507362e-02")
const ERROR_FUNCT_qa6 = Float32(big"1.19844998467991074170e-02")
const ERROR_FUNCT_ra0 = Float32(big"-9.86494403484714822705e-03")
const ERROR_FUNCT_ra1 = Float32(big"-6.93858572707181764372e-01")
const ERROR_FUNCT_ra2 = Float32(big"-1.05586262253232909814e+01")
const ERROR_FUNCT_ra3 = Float32(big"-6.23753324503260060396e+01")
const ERROR_FUNCT_ra4 = Float32(big"-1.62396669462573470355e+02")
const ERROR_FUNCT_ra5 = Float32(big"-1.84605092906711035994e+02")
const ERROR_FUNCT_ra6 = Float32(big"-8.12874355063065934246e+01")
const ERROR_FUNCT_ra7 = Float32(big"-9.81432934416914548592e+00")
const ERROR_FUNCT_sa1 = Float32(big"1.96512716674392571292e+01")
const ERROR_FUNCT_sa2 = Float32(big"1.37657754143519042600e+02")
const ERROR_FUNCT_sa3 = Float32(big"4.34565877475229228821e+02")
const ERROR_FUNCT_sa4 = Float32(big"6.45387271733267880336e+02")
const ERROR_FUNCT_sa5 = Float32(big"4.29008140027567833386e+02")
const ERROR_FUNCT_sa6 = Float32(big"1.08635005541779435134e+02")
const ERROR_FUNCT_sa7 = Float32(big"6.57024977031928170135e+00")
const ERROR_FUNCT_sa8 = Float32(big"-6.04244152148580987438e-02")
const ERROR_FUNCT_rb0 = Float32(big"-9.86494292470009928597e-03")
const ERROR_FUNCT_rb1 = Float32(big"-7.99283237680523006574e-01")
const ERROR_FUNCT_rb2 = Float32(big"-1.77579549177547519889e+01")
const ERROR_FUNCT_rb3 = Float32(big"-1.60636384855821916062e+02")
const ERROR_FUNCT_rb4 = Float32(big"-6.37566443368389627722e+02")
const ERROR_FUNCT_rb5 = Float32(big"-1.02509513161107724954e+03")
const ERROR_FUNCT_rb6 = Float32(big"-4.83519191608651397019e+02")
const ERROR_FUNCT_sb1 = Float32(big"3.03380607434824582924e+01")
const ERROR_FUNCT_sb2 = Float32(big"3.25792512996573918826e+02")
const ERROR_FUNCT_sb3 = Float32(big"1.53672958608443695994e+03")
const ERROR_FUNCT_sb4 = Float32(big"3.19985821950859553908e+03")
const ERROR_FUNCT_sb5 = Float32(big"2.55305040643316442583e+03")
const ERROR_FUNCT_sb6 = Float32(big"4.74528541206955367215e+02")
const ERROR_FUNCT_sb7 = Float32(big"-2.24409524465858183362e+01")

# ---- blackScholesAnalyticEngineKernels.cu (also the CPU version, which is the same code) ----

# retrieve the compound factor in interestRate
@inline interestRateCompoundFactor(t::Float32, currYieldTermStruct::yieldTermStruct) =
    exp(currYieldTermStruct.forward * t)

# retrieve the discount factor in interestRate
@inline interestRateDiscountFactor(t::Float32, currYieldTermStruct::yieldTermStruct) =
    1.0f0 / interestRateCompoundFactor(t, currYieldTermStruct)

# get the variance of the black volatility function
@inline function getBlackVolBlackVar(volTS::blackVolStruct)
    vol = volTS.volatility
    return vol * vol * volTS.timeYearFraction
end

# get the discount on a dividend yield
@inline getDiscountOnDividendYield(yearFraction::Float32, dividendYieldTermStruct::yieldTermStruct) =
    interestRateDiscountFactor(yearFraction, dividendYieldTermStruct)

# get the discount on the risk free rate
@inline getDiscountOnRiskFreeRate(yearFraction::Float32, riskFreeRateYieldTermStruct::yieldTermStruct) =
    interestRateDiscountFactor(yearFraction, riskFreeRateYieldTermStruct)

# run the error function
@inline function errorFunct(normDist::normalDistStruct, x::Float32)
    ax = abs(x)

    if ax < 0.84375f0
        if ax < 3.7252902984f-09
            if ax < floatmin(Float32) * 16.0f0
                return 0.125f0 * (8.0f0 * x + (ERROR_FUNCT_efx8) * x)  # avoid underflow
            end
            return x + (ERROR_FUNCT_efx) * x
        end
        z = x * x
        r = ERROR_FUNCT_pp0 + z * (ERROR_FUNCT_pp1 + z * (ERROR_FUNCT_pp2 + z * (ERROR_FUNCT_pp3 + z * ERROR_FUNCT_pp4)))
        s = ERROR_FUNCT_one + z * (ERROR_FUNCT_qq1 + z * (ERROR_FUNCT_qq2 + z * (ERROR_FUNCT_qq3 + z * (ERROR_FUNCT_qq4 + z * ERROR_FUNCT_qq5))))
        y = r / s
        return x + x * y
    end
    if ax < 1.25f0
        s = ax - ERROR_FUNCT_one
        P = ERROR_FUNCT_pa0 + s * (ERROR_FUNCT_pa1 + s * (ERROR_FUNCT_pa2 + s * (ERROR_FUNCT_pa3 + s * (ERROR_FUNCT_pa4 + s * (ERROR_FUNCT_pa5 + s * ERROR_FUNCT_pa6)))))
        Q = ERROR_FUNCT_one + s * (ERROR_FUNCT_qa1 + s * (ERROR_FUNCT_qa2 + s * (ERROR_FUNCT_qa3 + s * (ERROR_FUNCT_qa4 + s * (ERROR_FUNCT_qa5 + s * ERROR_FUNCT_qa6)))))
        if x >= 0.0f0
            return ERROR_FUNCT_erx + P / Q
        else
            return -1.0f0 * ERROR_FUNCT_erx - P / Q
        end
    end
    if ax >= 6.0f0
        if x >= 0.0f0
            return ERROR_FUNCT_one - ERROR_FUNCT_tiny
        else
            return ERROR_FUNCT_tiny - ERROR_FUNCT_one
        end
    end

    # Starts to lose accuracy when ax~5
    s = ERROR_FUNCT_one / (ax * ax)

    if ax < 2.85714285714285f0  # |x| < 1/0.35
        R = ERROR_FUNCT_ra0 + s * (ERROR_FUNCT_ra1 + s * (ERROR_FUNCT_ra2 + s * (ERROR_FUNCT_ra3 + s * (ERROR_FUNCT_ra4 + s * (ERROR_FUNCT_ra5 + s * (ERROR_FUNCT_ra6 + s * ERROR_FUNCT_ra7))))))
        S = ERROR_FUNCT_one + s * (ERROR_FUNCT_sa1 + s * (ERROR_FUNCT_sa2 + s * (ERROR_FUNCT_sa3 + s * (ERROR_FUNCT_sa4 + s * (ERROR_FUNCT_sa5 + s * (ERROR_FUNCT_sa6 + s * (ERROR_FUNCT_sa7 + s * ERROR_FUNCT_sa8)))))))
    else  # |x| >= 1/0.35
        R = ERROR_FUNCT_rb0 + s * (ERROR_FUNCT_rb1 + s * (ERROR_FUNCT_rb2 + s * (ERROR_FUNCT_rb3 + s * (ERROR_FUNCT_rb4 + s * (ERROR_FUNCT_rb5 + s * ERROR_FUNCT_rb6)))))
        S = ERROR_FUNCT_one + s * (ERROR_FUNCT_sb1 + s * (ERROR_FUNCT_sb2 + s * (ERROR_FUNCT_sb3 + s * (ERROR_FUNCT_sb4 + s * (ERROR_FUNCT_sb5 + s * (ERROR_FUNCT_sb6 + s * ERROR_FUNCT_sb7))))))
    end

    r = exp(-ax * ax - 0.5625f0 + R / S)
    if x >= 0.0f0
        return ERROR_FUNCT_one - r / ax
    else
        return r / ax - ERROR_FUNCT_one
    end
end

# run the operator function in cumulative normal distribution
@inline function cumNormDistOp(normDist::normalDistStruct, z::Float32)
    z = (z - normDist.average) / normDist.sigma
    return 0.5f0 * (1.0f0 + errorFunct(normDist, z * M_SQRT_2))
end

# run the gaussian function in the normal distribution
@inline function gaussianFunctNormDist(normDist::normalDistStruct, x::Float32)
    deltax = x - normDist.average
    exponent = -(deltax * deltax) / normDist.denominator

    # debian alpha had some strange problem in the very-low range
    return exponent <= -690.0f0 ? 0.0f0 :  # exp(x) < 1.0e-300 anyway
        normDist.normalizationFactor * exp(exponent)
end

# retrieve the derivative in a cumulative normal distribution
@inline function cumNormDistDeriv(normDist::normalDistStruct, x::Float32)
    xn = (x - normDist.average) / normDist.sigma
    return gaussianFunctNormDist(normDist, xn) / normDist.sigma
end

# initialize the cumulative normal distribution structure
@inline function initCumNormDist()
    average = 0.0f0
    sigma = 1.0f0
    normalizationFactor = M_SQRT_2 * M_1_SQRTPI / sigma
    derNormalizationFactor = sigma * sigma
    denominator = 2.0f0 * derNormalizationFactor
    return normalDistStruct(average, sigma, denominator, derNormalizationFactor, normalizationFactor)
end

# initialize variable in the black calculator
@inline function initBlackCalcVars(strike::Float32, forward::Float32, stdDev::Float32, discount::Float32,
                                   variance::Float32, payoff::payoffStruct)
    d1 = log(forward / strike) / stdDev + 0.5f0 * stdDev
    d2 = d1 - stdDev

    # initialize the cumulative normal distribution structure
    currCumNormDist = initCumNormDist()

    cum_d1 = cumNormDistOp(currCumNormDist, d1)
    cum_d2 = cumNormDistOp(currCumNormDist, d2)
    n_d1 = cumNormDistDeriv(currCumNormDist, d1)
    n_d2 = cumNormDistDeriv(currCumNormDist, d2)

    x = payoff.strike
    DxDstrike = 1.0f0

    # the following one will probably disappear as soon as
    # super-share will be properly handled
    DxDs = 0.0f0

    # this part is always executed.
    # in case of plain-vanilla payoffs, it is also the only part
    # which is executed.
    alpha = beta = DalphaDd1 = DbetaDd2 = 0.0f0  # (uninitialized for other types in the original)
    if payoff.type == CALL
        alpha = cum_d1            #  N(d1)
        DalphaDd1 = n_d1          #  n(d1)
        beta = -1.0f0 * cum_d2    # -N(d2)
        DbetaDd2 = -1.0f0 * n_d2  # -n(d2)
    elseif payoff.type == PUT
        alpha = -1.0f0 + cum_d1   # -N(-d1)
        DalphaDd1 = n_d1          #  n( d1)
        beta = 1.0f0 - cum_d2     #  N(-d2)
        DbetaDd2 = -1.0f0 * n_d2  # -n( d2)
    end
    return blackCalcStruct(strike, forward, stdDev, discount, variance, d1, d2, alpha, beta,
                           DalphaDd1, DbetaDd2, n_d1, cum_d1, n_d2, cum_d2, x, DxDs, DxDstrike)
end

# initialize the black calculator
@inline function initBlackCalculator(payoff::payoffStruct, forwardPrice::Float32, stdDev::Float32, riskFreeDiscount::Float32)
    strike = payoff.strike
    forward = forwardPrice
    discount = riskFreeDiscount
    variance = stdDev * stdDev
    return initBlackCalcVars(strike, forward, stdDev, discount, variance, payoff)
end

# retrieve the output resulting value
@inline getResultVal(blackCalculator::blackCalcStruct) =
    blackCalculator.discount * (blackCalculator.forward * blackCalculator.alpha + blackCalculator.x * blackCalculator.beta)

# retrieve the output value for an option (0-based optionNum); getOutValOption and getOutValOptionCpu
@inline function getOutValOption_body(options, outputVals, optionNum, numVals)
    # check if within current options
    if optionNum < numVals
        @inbounds threadOption = options[optionNum + 1]

        currPayoff = payoffStruct(threadOption.type, threadOption.strike)

        qTS = yieldTermStruct(threadOption.t, threadOption.q)
        rTS = yieldTermStruct(threadOption.t, threadOption.r)
        volTS = blackVolStruct(threadOption.t, threadOption.vol)

        stochProcess = blackScholesMertStruct(threadOption.spot, qTS, rTS, volTS)

        currOption = optionStruct(currPayoff, threadOption.t, stochProcess)

        variance = getBlackVolBlackVar(currOption.pricingEngine.blackVolTS)
        dividendDiscount = getDiscountOnDividendYield(currOption.yearFractionTime, currOption.pricingEngine.dividendTS)
        riskFreeDiscount = getDiscountOnRiskFreeRate(currOption.yearFractionTime, currOption.pricingEngine.riskFreeTS)
        spot = currOption.pricingEngine.x0

        forwardPrice = spot * dividendDiscount / riskFreeDiscount

        # initialize the calculator
        blackCalc = initBlackCalculator(currOption.payoff, forwardPrice, sqrt(variance), riskFreeDiscount)

        # retrieve the results values
        resultVal = getResultVal(blackCalc)

        # write the resulting value to global memory
        @inbounds outputVals[optionNum + 1] = resultVal
    end
    return nothing
end

@inline getOutValOption(i, options, outputVals, numVals::Int32) =
    getOutValOption_body(options, outputVals, (i - 1) % Int32, numVals)

getOutValOptionCpu(options, outputVals, optionNum, numVals) =
    getOutValOption_body(options, outputVals, Int32(optionNum), Int32(numVals))

# ---- blackScholesAnalyticEngine.cu ----

const NUM_DIFF_SETTINGS = 37

const SETTINGS = [
    (CALL, 40.00, 42.00, 0.08, 0.04, 0.75, 0.35, 5.0975, 1.0e-4),
    (CALL, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 0.0205, 1.0e-4),
    (CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8734, 1.0e-4),
    (CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 9.9413, 1.0e-4),
    (CALL, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25, 0.3150, 1.0e-4),
    (CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25, 3.1217, 1.0e-4),
    (CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25, 10.3556, 1.0e-4),
    (CALL, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35, 0.9474, 1.0e-4),
    (CALL, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35, 4.3693, 1.0e-4),
    (CALL, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35, 11.1381, 1.0e-4),
    (CALL, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15, 0.8069, 1.0e-4),
    (CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15, 4.0232, 1.0e-4),
    (CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15, 10.5769, 1.0e-4),
    (CALL, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25, 2.7026, 1.0e-4),
    (CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25, 6.6997, 1.0e-4),
    (CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25, 12.7857, 1.0e-4),
    (CALL, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35, 4.9329, 1.0e-4),
    (CALL, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35, 9.3679, 1.0e-4),
    (CALL, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35, 15.3086, 1.0e-4),
    (PUT, 100.00, 90.00, 0.10, 0.10, 0.10, 0.15, 9.9210, 1.0e-4),
    (PUT, 100.00, 100.00, 0.10, 0.10, 0.10, 0.15, 1.8734, 1.0e-4),
    (PUT, 100.00, 110.00, 0.10, 0.10, 0.10, 0.15, 0.0408, 1.0e-4),
    (PUT, 100.00, 90.00, 0.10, 0.10, 0.10, 0.25, 10.2155, 1.0e-4),
    (PUT, 100.00, 100.00, 0.10, 0.10, 0.10, 0.25, 3.1217, 1.0e-4),
    (PUT, 100.00, 110.00, 0.10, 0.10, 0.10, 0.25, 0.4551, 1.0e-4),
    (PUT, 100.00, 90.00, 0.10, 0.10, 0.10, 0.35, 10.8479, 1.0e-4),
    (PUT, 100.00, 100.00, 0.10, 0.10, 0.10, 0.35, 4.3693, 1.0e-4),
    (PUT, 100.00, 110.00, 0.10, 0.10, 0.10, 0.35, 1.2376, 1.0e-4),
    (PUT, 100.00, 90.00, 0.10, 0.10, 0.50, 0.15, 10.3192, 1.0e-4),
    (PUT, 100.00, 100.00, 0.10, 0.10, 0.50, 0.15, 4.0232, 1.0e-4),
    (PUT, 100.00, 110.00, 0.10, 0.10, 0.50, 0.15, 1.0646, 1.0e-4),
    (PUT, 100.00, 90.00, 0.10, 0.10, 0.50, 0.25, 12.2149, 1.0e-4),
    (PUT, 100.00, 100.00, 0.10, 0.10, 0.50, 0.25, 6.6997, 1.0e-4),
    (PUT, 100.00, 110.00, 0.10, 0.10, 0.50, 0.25, 3.2734, 1.0e-4),
    (PUT, 100.00, 90.00, 0.10, 0.10, 0.50, 0.35, 14.4452, 1.0e-4),
    (PUT, 100.00, 100.00, 0.10, 0.10, 0.50, 0.35, 9.3679, 1.0e-4),
    (PUT, 100.00, 110.00, 0.10, 0.10, 0.50, 0.35, 5.7963, 1.0e-4),
]

# Device part: everything between start and end of the original. Returns
# (whole time, kernel time) in ns and fills outputVals.
function runGpu!(outputVals, values, numVals, repeat)
    start = time_ns()

    # declare and allocate the data on the GPU, copy the data from the CPU to the GPU
    optionsGpu = JACC.array(values)
    outputValsGpu = JACC.array(Float32, numVals)

    # setup execution parameters
    grid = (numVals + THREAD_BLOCK_SIZE - 1) ÷ THREAD_BLOCK_SIZE

    ktimeGpu = elapsed_ns() do
        for _ in 1:repeat
            JACC.parallel_for(range = grid * THREAD_BLOCK_SIZE, f = getOutValOption, threads = THREAD_BLOCK_SIZE,
                              shmem_size = 0, sync = false, args = (optionsGpu, outputValsGpu, Int32(numVals)))
        end
    end

    # copy the resulting option values back to the CPU
    copyto!(outputVals, outputValsGpu)

    finalize(optionsGpu)
    finalize(outputValsGpu)

    return Float64(time_ns() - start), Float64(ktimeGpu)
end

# run the black scholes analytic engine on the gpu
function runBlackScholesAnalyticEngine(repeat)
    numberOfSamples = 50000000
    numVals = numberOfSamples

    values = Vector{optionInputStruct}(undef, numVals)
    for numOption in 0:(numVals - 1)
        s = SETTINGS[(numOption % NUM_DIFF_SETTINGS) + 1]
        values[numOption + 1] = optionInputStruct(s[1], Float32.(s[2:end])...)
    end

    # Run GPU code

    # declare and allocate the input and output data on the CPU
    outputVals = Vector{Float32}(undef, numVals)

    @printf("Number of options: %d\n\n", numVals)

    # JIT warm-up: the whole device part on a few options (not timed)
    runGpu!(zeros(Float32, 1024), values[1:1024], 1024, 1)

    mtimeGpu, ktimeGpu = runGpu!(outputVals, values, numVals, repeat)

    println("Run on GPU")
    avg_ktimeGpu = ktimeGpu * 1e-6 / repeat
    @printf("Average kernel execution time on GPU: %f (ms)\n", avg_ktimeGpu)

    mtimeGpu = (mtimeGpu - ktimeGpu) * 1e-6 + avg_ktimeGpu
    @printf("Processing time using GPU %f (ms)\n", mtimeGpu)

    totResult = 0.0f0
    for i in 1:numVals
        totResult += outputVals[i]
    end

    @printf("Summation of output prices on GPU: %f\n", totResult)
    @printf("Output price at index %d on GPU: %f\n\n", numVals ÷ 2, outputVals[numVals ÷ 2 + 1])

    # run on CPU
    getOutValOptionCpu(values, outputVals, 0, numVals)  # JIT warm-up (overwritten below)
    start = time_ns()
    for numOption in 0:(numVals - 1)
        getOutValOptionCpu(values, outputVals, numOption, numVals)
    end
    mtimeCpu = (time_ns() - start) * 1e-6

    println("Run on CPU")
    @printf("Processing time on CPU: %f (ms)\n", mtimeCpu)

    totResult = 0.0f0
    for i in 1:numVals
        totResult += outputVals[i]
    end

    @printf("Summation of output prices on CPU: %f\n", totResult)
    @printf("Output price at index %d on CPU: %f\n\n", numVals ÷ 2, outputVals[numVals ÷ 2 + 1])

    @printf("Speedup on GPU: %f\n", mtimeCpu / mtimeGpu)
end

function main(args)
    if length(args) != 1
        println("Usage: main.jl <repeat>")
        exit(1)
    end
    repeat = parse(Int, args[1])
    runBlackScholesAnalyticEngine(repeat)
end

main(ARGS)
