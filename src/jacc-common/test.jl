# Self-check for HeCBenchJACC's C-compatible RNGs.
# Run: julia --project=src/jacc-common src/jacc-common/test.jl
# Expected values come from glibc rand() and libstdc++ std::mt19937 (gcc 11).
using Test
include(joinpath(@__DIR__, "HeCBenchJACC.jl"))
using .HeCBenchJACC

@testset "CRand (glibc rand)" begin
    g = CRand(1)
    @test crand(g) == 1804289383
    @test crand(g) == 846930886
    for _ in 3:999
        crand(g)
    end
    @test crand(g) == 1143565421  # 1000th value
    g = CRand(123)
    @test crand(g) == 128959393
    @test crand(g) == 1692901013
end

@testset "MT19937 (std::mt19937)" begin
    g = MT19937()  # default seed 5489
    for _ in 1:9999
        g()
    end
    @test g() == 4123659995  # required by the C++ standard
    g = MT19937(42)
    @test g() == 1608637542
    @test g() == 3421126067
    @test uniform_float(MT19937(42), 0.0f0, 1.0f0) == 0.37454012f0
end

@testset "MinStdRand0 (std::default_random_engine)" begin
    g = MinStdRand0(123)
    @test g() == 2067261
    @test g() == 384717275
    @test uniform_float(MinStdRand0(123), -2.0f0, 2.0f0) == -1.99614942f0
end
