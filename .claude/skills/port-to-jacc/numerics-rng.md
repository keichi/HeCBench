# Numerics and C++ RNG details

Read when the original uses a C++ random-number piece beyond the basic list
under Same inputs in SKILL.md (`mt19937_64`, `std::shuffle`,
`std::partial_sort`, `uniform_real_distribution<double>`, `RAND_MAX`,
`drand48`), or one of: directed rounding, bf16 `__hadd2`/`__hmul2`, a half
stored into a `short`, address-dependent code, `erf`/`erfc`.

- [C++ random numbers](#c-random-numbers)
- [Rare numerics](#rare-numerics)

## C++ random numbers

Copy these from existing ports rather than writing new ones:

- `std::mt19937_64` is `MT19937_64` in `src/logic-rewrite-jacc/verify.jl`
  (copy it); `uniform_real_distribution<double>` takes one 64-bit draw
  there. Its `uniform_int_distribution` uses libstdc++'s 128-bit Lemire
  product (local copy in `src/qem-jacc`).
- `std::shuffle` is `cpp_shuffle!` in `src/segment-reduce2-jacc`, with both
  libstdc++ paths: two swaps per draw when n*n fits the engine's range (n <=
  65535 for mt19937), else one `uniform_int(g, 0, i)` per swap.
  present-jacc's copy has only the first.
- `std::partial_sort` is `cpp_partial_sort!` in `src/graphB+-jacc`.
- `uniform_real_distribution<double>` (two draws) is `uniform_double` in
  `src/lci-jacc`; for `minstd_rand0` (also two draws) see `src/phmm-jacc`.
- `RAND_MAX` is not exported: `HeCBenchJACC.RAND_MAX`.
- `drand48`/`srand48`: call libc with `ccall`.

## Rare numerics

- Directed rounding in a CPU reference (`fesetround`, Boost.Interval):
  TwoSum or an `fma` residual, then `nextfloat`/`prevfloat` by its sign,
  with IEEE signed-zero rules (interval: bit-exact with g++).
- bf16 `__hadd2`/`__hmul2` on sm_80+ are single-rounded (`fma.rn.bf16x2`):
  Float32 then bf16 rounds twice for adds; use TwoSum, round to odd into
  Float32, then nearest even (addBiasQKV). Doing such emulation in Float64
  is 1/64 rate on this GPU (12.5x).
- A half stored into a `short` array (flame) converts through
  `__half::operator short()`: truncate to an integer and saturate.
- `JACC.array` buffers are pool suballocations, not `cudaMalloc`-aligned:
  address-dependent code (memtest) works on offsets from `pointer(a)`.
- Base has no `erf`: in kernels copy `erf_f32` from `src/geglu-jacc` (within
  1 ulp of glibc `erff`); host references `ccall` `erff`/`erf` by library
  (see the libm rule under Same semantics in SKILL.md). Double `erfc` for
  kernels: fdlibm's, in `src/mcmd-jacc`.
