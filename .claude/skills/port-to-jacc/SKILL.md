---
name: port-to-jacc
description: Port one HeCBench benchmark to Julia + JACC.jl as src/<name>-jacc/main.jl, verify it against the CUDA build, and record the result in the progress table. Use when asked to port, add or fix a "-jacc" benchmark.
---

# Port a HeCBench benchmark to Julia + JACC.jl

Plan and rationale: `JACC_PORTING_PLAN.md`. Worked examples to copy from:
`src/heat2d-jacc` (simple stencil), `src/stddev-jacc` (atomics),
`src/softmax-jacc` (warp reduction rewritten as launches), `src/nbody-jacc`
(struct arrays, std::mt19937 inputs).

Terms used here and in the reference files: a **work item** is one index of
a `JACC.parallel_for` (it replaces a CUDA thread); a **lane** is a work
item's position within a group of work items that share one output. The
**note** is the `note` column of `progress.csv`; "say so" means say it in
the note. The **lead** is the agent that coordinates porters and owns
`overrides.json`.

Read a reference file only when its situation arises; the list is at the end
([Reference files](#reference-files)).

## Steps

1. **Read the original.** Port from `src/<name>-omp` if it exists, otherwise
   `src/<name>-cuda` (also when -cuda is already split into the same
   kernels, or -omp is a different design or lacks parts: lebesgue-omp has
   only the kernel file). Sections that run on the host in -cuda (amgmk's
   Matvec, Axpy) stay on the host. Read the CUDA version too: the port takes
   the CUDA binary's command-line arguments (the checker passes both the
   same ones) and matches its timing/output lines. **Where -omp and -cuda
   differ** (constants, set of kernels or checks, output text), follow
   -cuda, the version it is compared against, and say so in the note. The
   -omp version can also be plainly wrong where -cuda is right (s3d indexes
   with the wrong loop variable): compare its indexing with -cuda.
2. **Write `src/<name>-jacc/main.jl`** with this header:
   ```julia
   import JACC
   JACC.@init_backend
   using Printf
   include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
   using .HeCBenchJACC
   ```
   One file unless the original is large. Only `JACC`, `Printf`, other
   stdlibs, `AbstractFFTs`, `Adapt` and `AcceleratedKernels` (read
   [vendor-libraries.md](vendor-libraries.md) when the original calls a
   library); do not add packages to `src/jacc-common/Project.toml` without
   asking. Never `using CUDA` in `main.jl`. `ccall` into a system library
   the original links (`libz.so.1` for gzip input, diamond) is fine; name it
   in the note. For a non-system C library shipped in the repo, read Data
   files in [special-cases.md](special-cases.md). Launch form:
   ```julia
   JACC.parallel_for(range = n, f = kernel, args = (...), sync = false, shmem_size = 0)
   ```
   The kernel is `@inline kernel(i, args...)` with a 1-based `i`. Always
   pass `shmem_size = 0` (JACC 1.5.1's default launches with 48 KB of
   dynamic shared memory per block, capping blocks per SM) and, for few or
   long-running work items, `threads = N` with the original's block size. A
   kernel using shared memory (`shared_inline`, read
   [shared-memory-atomics-warp.md](shared-memory-atomics-warp.md) first)
   needs `shmem_size` = its bytes (it is dynamic shared memory; 0 throws a
   KernelException with no message). Use a 1D `range` and `Int32` index
   math. Measured effects of all three, when a port is slow:
   [performance.md](performance.md). `JACC.array(T, n)` is an uninitialised
   device array; `JACC.zeros` adds a memset (see Timing).
3. **Check:** `tools/check_jacc.py <name>` (uses the args in
   `src/jacc-common/overrides.json`, else
   `src/scripts/benchmarks/subset.json`; otherwise `tools/check_jacc.py
   <name> --regex '...' --args ...`, with `--args` last: everything after it
   goes to the program). A regex matching several lines (two kernels, float
   and double) is summed on both sides; match every timed line the original
   prints. Data paths: when the program reads files, read Data files in
   [special-cases.md](special-cases.md) (`../<name>-cuda/<file>`). It must
   print `jacc=PASS`. Investigate if `ratio` > 2.0 (marked `slow`). `cuda=-`
   is expected when the CUDA binary prints no PASS/FAIL (e.g. a check behind
   a Makefile-only `-DVERIFY`). Problems with the reference binary,
   arguments, regex or GPU memory: read [checking.md](checking.md). If
   `ratio` stays > 2.0 after a rerun, read [performance.md](performance.md).
4. **Record** the result in `src/jacc-common/progress.csv`: `status`
   (`verified` once it passes, also when slow; `not-expressible`, see Not
   expressible in [special-cases.md](special-cases.md); otherwise leave
   `todo` and report why), `ratio_vs_cuda`, a short `note` on anything JACC
   could not express, and set `tier_checked=yes` after correcting `tier` if
   the heuristic was wrong (see Tier from keywords under Core rules). Tiers
   are defined in `JACC_PORTING_PLAN.md` section 1: A plain loops, B shared
   memory or atomics, C warp/hardware features, D vendor libraries.
5. **Commit** one benchmark per commit: `src/<name>-jacc` plus its
   `progress.csv` row, message `Port <name> to JACC.jl` and a body with the
   ratio and anything notable. A change that is the same across several
   benchmarks (e.g. one launch option added everywhere) goes in a single
   commit naming them all, with per-benchmark ratios in the body.

If you were given a batch and told other agents work at the same time, read
[parallel-batch.md](parallel-batch.md) before starting: it changes what you
may edit and commit, and what you report.

## Core rules

- **Never weaken verification.** Port the original's check (CPU reference,
  tolerance, PASS/FAIL line) as is. If a tolerance or check must change,
  stop and report why instead of changing it.
- **Same inputs.** Use `CRand(seed)`/`crand(g)` for `srand`/`rand()`,
  `MT19937(seed)` for `std::mt19937`, `MinStdRand0(seed)` for
  `std::default_random_engine`, `uniform_float(g, a, b)` with either engine
  for `uniform_real_distribution<float>`, `d = NormalFloat()`, `d(g)` or
  `d(g, mean, stddev)` for `normal_distribution<float>`, and `uniform_int(g,
  a, b)` for `uniform_int_distribution<int>` (a full 32-bit range overflows
  it; libstdc++ then returns the raw draw: use `g()`, radixsort2). For
  `mt19937_64`, `std::shuffle`, `std::partial_sort`,
  `uniform_real_distribution<double>`, `RAND_MAX` or `drand48`, read
  [numerics-rng.md](numerics-rng.md): copies exist. For other distributions
  add a clone to `HeCBenchJACC` only if it is short; otherwise use Julia's
  RNG when the port's own check is self-contained (CPU reference in the
  port), and say so in the note. Keep the original's generation order (e.g.
  row-major loops). Use `zeros` where the original reads uninitialized
  memory, unless another value is plainly meant (frna's wca: INF on the
  host, never copied): choose by the effect on the result and confirm
  against CUDA's output. Where a data file holds less than the program
  reads, copy what the original's read loop does: `fread` leaves the rest
  unset (zero-fill, mriQ; then also test with a synthetic full input), a
  failing `fscanf` leaves the variable at its last value (myocyte params).
  - C's argument order is unspecified: gcc evaluates `f(rand(), rand())`
    right to left, and nvcc does too in `make_float4(...)` and `T(a, b, c)`
    constructor calls; brace-init is left to right.
  - C `qsort` is not stable: where sort keys can tie, the order may differ
    from Julia's `sort!`; check that the keys are distinct (xsbench).
    `std::sort` with tied keys: replay libstdc++'s introsort (`cpp_sort!` in
    `src/gsplat3d-jacc`, ~2000 ties there, seen only in a checksum).
  - `rand()` in static/global constructors runs before `main`'s `srand`
    (seed 1).
- **Same semantics.** C integer `/` and `%` truncate toward zero (Julia `÷`,
  `%`/`rem`, not `mod`); unsigned and 32-bit arithmetic wraps, so use the
  same width (`UInt32`, `Int32`). Expected values the original computes in C
  `int` may overflow: compute them in wrapping `Int32` like the device
  counter. Rarer cases (directed rounding, bf16 `__hadd2`/`__hmul2`, half
  stored into `short`, address-dependent code, `erf`/`erfc`): read
  [numerics-rng.md](numerics-rng.md) when the original uses them.
  - C's `sqrt`, `pow`, `log` return NaN for out-of-domain inputs; Julia's
    throw `DomainError`, `sqrt` also inside kernels (where `log`, `acos` and
    `^` return NaN). Where inputs can be out of domain, use small helpers
    that return NaN, shared by the kernel and the reference;
    `Base.Math.sqrt_llvm(x)` is C's `sqrt` at no cost (grrt, cfd).
  - Float to narrow integer (implicit `unsigned char` conversions):
    `trunc(UInt8, x)` throws in kernels; use `unsafe_trunc(Int32, x) %
    UInt8`.
  - C `round`/`lround` round ties away from zero: `round(x,
    RoundNearestTiesAway)`.
  - Copy integer and hex constants (LCG multipliers, masks) from the source
    text; do not convert them by hand (henry: a wrong multiplier was caught
    only by comparing CUDA's output).
  - Int literals promote: `2 * x` with `x::UInt32` is Int64 in Julia (C
    keeps unsigned); `0x0` is UInt8. Write `UInt32(2)`, `0x00000000`. C's
    `time * 1e-3f` with an integer `time` is float, not double.
  - `sqrtf(double_expr)` converts the argument to float, and `sqrtf(...) /
    3.0f` is a float division inside a double expression (eikonal).
  - C's `float < int` is a float compare; Julia's `Float32 < Int32` promotes
    to Float64: convert the int to Float32 once (attentionMultiHead 2.4x).
  - Float32 literals are `1.0f-6`; `1e-6f0` parses as `1e-6 * f0` (and hex
    `0x1.0p-24f0` as `0x1.0p-24 * f0`: write `Float32(0x1.0p-24)`; `tid +
    0b` with a variable `b` parses as a binary literal `0b`). A C float
    literal with many digits must round straight to Float32 (`1.28e-01f` is
    `1.28f-1`), not through a Float64 constant. In Float32 code write
    `1.0f0`, not `1.0`, and keep constants Float32 (a Float64 literal
    promotes the whole expression, also a slowdown).
  - Julia's Float32 `exp`/`log` are not glibc's `expf`/`logf` (last-bit
    differences): where host values feed a checksum or an exact check, call
    libm by library: `ccall((:expf, "libm.so.6"), Float32, (Float32,), x)`.
    Never use a bare `ccall(:name, ...)` for libm/libc: Julia 1.8-1.12
    codegen first tries `"i" * name` in libjulia-internal's dependency tree,
    so `sinf` calls libc's `isinf` (returns the argument unchanged) and
    `logb*` calls `ilogb*` (fft, pnpoly had wrong inputs and still passed).
  - `@inbounds` does not reach into `@inline` helpers: mark them
    `Base.@propagate_inbounds` (tsp's helpers kept bounds checks).
  - `>>`/`<<` bind tighter than `%`: `x % Int32 >> 3` is `x % (Int32 >> 3)`;
    parenthesise.
  - Shifts by a run-time count: Julia checks the range (C does not); mask
    the count as C hardware does (`x << (n & 0x1f)`, `& 63` for 64-bit)
    where the original's count is in range (log2: 1.27x -> 1.13x).
  - bf16 (`nv_bfloat16`): store as `UInt16`, widen with
    `reinterpret(Float32, UInt32(x) << 16)`, narrow with round to nearest
    even in integer ops (for GEMMs read BF16 in
    [vendor-libraries.md](vendor-libraries.md)). Never
    `Core.Intrinsics.fptrunc(Core.BFloat16, f)` or BFloat16s.jl in kernels
    (decided): it is `cvt.rn.bf16.f32` on NVPTX but LLVM 18 lowers it to a
    truncation on AMDGPU (gfx90a/gfx942/gfx1100).
  - When host and device code differ only in literal types, keep one code
    path with the literal type as a parameter.
  - 0-based index math becomes `idx + 1` at the array access; keep it close
    to the original so it can be compared line by line.
  - **FMA.** nvcc contracts `a * b + c` into FMA by default, and so does
    device code here (CUDA.jl sets `-nvptx-fma-level=1`; a plain `a[i] *
    b[i] + c[i]` kernel gives `fma.rn.f32`). Host Julia does not contract.
    So `muladd` in kernels is mostly redundant but harmless; keep it where
    it pins the order nvcc chose. Keep the CPU reference as written in the
    original (then the printed GPU-vs-reference differences match CUDA's
    exactly, atan2). To block fusion in a kernel, OR a run-time zero `z`
    into each product: `reinterpret(Float32, reinterpret(UInt32, x) | z)`.
    Do so where the CUDA build has `-fmad=false` (wenofv: 83 elements failed
    without it), where LLVM fuses what nvcc's rolled loop did not (after
    full `@nexprs` unrolling, loopback), and where the port removes a
    shared-memory exchange (values CUDA passes through shared memory are
    never fused with what follows, phmm). **Exception:** if the check
    demands exact equality between kernel and reference, sharing the
    arithmetic is not enough, since only the device contracts: write `fma(a,
    b, c)` explicitly on both sides at the points nvcc contracts, or block
    fusion on the device. Read nvcc's order from `nvcc -ptx` (easier) or
    `cuobjdump -sass`: it does not always contract left to right, and one
    `__device__` helper can be contracted differently in each kernel that
    inlines it (eikonal).
  - **`@fastmath` pitfalls.** It rewrites local variables named like Base
    functions (`inv`, `angle`) into `*_fast` calls ("unsupported call"):
    rename them. Inside it, `isnan` becomes `isnan_fast` and is always
    false: NaN-handling helpers (`fmaxf` clones) change silently; it also
    assumes no Inf/NaN, so code comparing with INF table entries (prna)
    calls `Base.FastMath.exp_fast`/`log_fast` explicitly instead. It is
    lexical: it does not reach into a helper shared with the reference. Pass
    the fast function (`Base.FastMath.exp_fast`) as an argument to the
    shared helper instead, or, when a whole function is fast-math
    (`-use_fast_math`), keep its body in a `quote` and `@eval` it twice: as
    a plain function and wrapped in `@fastmath begin ... end` (svd3x3).
- **Same output.** Keep the timing line text and units identical so the
  regex in `subset.json` matches. Keep printf formats (`@printf`);
  `std::cout` of a float prints like `%g`. Keep the original's verdict words
  (`SUCCESS`, `Success`/`Fail(ure)`, `All tests passed`; the checker reads
  them as PASS/FAIL; others, such as lowercase `pass`/`fail` (crc64),
  `Valid` or `results match`/`results differ` (ECL codes), show as `-`: say
  so in the note). Keep the original's output files (iso2dfd's snapshots)
  unless they are huge; where the original reads a huge output back for a
  printed value (fpdc's compression ratio), compute the value and write the
  file only behind `OUTPUT=yes`. A device-name line can print the JACC
  backend name instead (JACC exposes no device name); say so in the note.
  Dates: C without `setlocale` prints in the C locale, `Libc.strftime` uses
  the user's (Japanese month names): format by hand (lebesgue).
- `__managed__` scalars the host reads between kernels: a small device array
  and `copyto!`; CUDA then pays page migration, which favours the port
  (hungarian): say so. getopt leaves stray non-option arguments in place
  (lanczos's `-d float`): ignore them, do not reject.
- **Asserts.** The CMake Release build defines `NDEBUG`, so `assert()` is
  compiled out of the CUDA binary; the Makefile build keeps it. Port the
  asserts (`@assert`) as in the Makefile build and note any behaviour
  difference this causes against the CMake binary. Other macros that become
  empty under `NDEBUG` can change control flow (bicgstab: `if (verbose)
  PRINT_INFO(x)` then guards the next statement): treat it as a broken
  reference and install a fixed build (see Broken reference in
  [checking.md](checking.md)).
- **All implementations.** If the CUDA binary selects among kernels by an
  argument, port each. If one cannot be expressed, exit 1 with a message on
  stderr naming it, and record it in the note.
- **CPU reference.** Port it serially in the original's loop and summation
  order; `Threads.@threads` only over independent outer iterations (the
  checker runs `julia -t auto`, so this pays off in a heavy reference). The
  reference may call the same Julia helpers as the kernel (needed anyway for
  exact checks), but then a bug in a shared helper goes undetected: name the
  shared helpers in the note ("reference shares f, g with the kernel").
- **Checks behind `#ifdef VERIFY`** (enabled by default in the Makefile) are
  ported as always on. If the Makefile leaves it off (`VERIFY = no`, e.g.
  ace), port it behind the environment variable `VERIFY=yes`, check that it
  passes once, and say so in the note. A `#ifdef DUMP`/`OUTPUT` result dump
  goes behind an environment variable the same way (`OUTPUT=yes`, cfd); use
  it to compare the result with a scratch CUDA build that has the define.
  Where the only result is an output file (grrt, srad; the checker shows
  `jacc=-` and `cuda=-`), compare the files with CUDA's in a scratch script
  and quantify any difference in the note.
- **Build flags matter.** Follow the CUDA build's flags (the benchmark's
  `CMakeLists.txt` `COMPILE_OPTIONS`, and its `-D` defines where they differ
  from the Makefile's, e.g. dslash's PRECISION): `-use_fast_math` means
  `@fastmath` on the whole device functions (aobench: 2-3x without), but it
  changes only single-precision operations: leave FP64 code without it.
  Without it, fast intrinsics (`rsqrtf`, `__expf`) get `@fastmath` on that
  expression only. `@fastmath` pitfalls: see Same semantics. No `-fopenmp`
  means host `#pragma omp` loops run serially (winograd); the CUDA binary's
  own reference can then take far too long under the checker
  (streamPriority: ~30 min at the Makefile args; mdh makes every checker run
  slow): pick smaller args and say so.
- **No stronger verdict than the original.** If the original prints no
  PASS/FAIL (only asserts, or a "max error" line), the port prints none
  either: abort with `exit(1)` where the original asserts. The checker then
  shows `jacc=-`, which is accepted: the status is `verified` once the port
  runs cleanly and its output lines match the original's (timing-only
  microbenchmarks such as dispatch, memcpy).
- **Checks that cannot fail, or barely can**: port them as they are, check
  the port another way in a scratch script, and say so in the note.
  - NaN compares, a verdict printed unconditionally (chemv, tqs, entropy),
    comparisons where most values are Inf on both sides (multimaterial):
    e.g. one repetition, a correct reference.
  - Block/warp exchange checks that only test adjacency: verify the whole
    permutation. Segment sums that are all equal: random run lengths.
    Absolute tolerances above the typical value (softmax-online: 1e-4 vs
    ~2e-5): measure the relative error.
  - Checks that compare two device kernels with each other (pnpoly,
    interleave) cannot catch wrong inputs: compare a printed checksum or
    count with the CUDA output.
  - A reference that shares every helper with the kernel: compare the device
    output with a g++ build of the original's host reference (ntt: all 64K
    values identical).
  - A kernel whose check runs on a buffer an earlier kernel already filled
    (relu impl2, f16max): clear the buffer before it in a scratch run. Fill
    with a large finite value, not NaN: NaN passes `abs(a - b) > tol`.
  - Only a statistical quality metric (mf-sgd's hogwild test RMSE): compare
    it with CUDA's own run-to-run spread, two runs each.
  - A check whose input is already the answer (amgmk's relax starts at its
    fixed point u = 1; sw4ck's printed error rounds to 0 %): run from
    another start, or compare the change the kernel makes with a patched
    scratch CUDA build.
- **Bugs in the original that change results.** Replicate defined behaviour
  (e.g. hotspot3D picks the output buffer by the parity of the iteration
  count). For undefined behaviour (e.g. reading past a buffer, or nqueen's
  host search reading `vertice[-1]` on its last iteration), pick a defined
  equivalent (zero padding), keep the check self-consistent, and say so in
  the note. An out-of-bounds read lands in a neighbouring live array in
  JACC's pool rather than in `cudaMalloc` padding, so it shows as an output
  difference, not a crash (cm). A failure of the original on inputs other
  than the benchmark's own (sptrsv's dense path) goes in the note only.
  Exception: an overrun into another thread's live data (stsg's per-pixel
  scratch) is a race, not padding: read Races in the original in
  [special-cases.md](special-cases.md) (stsg: 0.1% vs 3.5% of pixels
  differing when the race was reproduced rather than padded).
- **Launch-shape arguments** (block size, work-group size; also an internal
  loop over block sizes printing one timed line each, rmsnorm-quant: run the
  same kernels, keep the labels, match all lines) that JACC cannot honour:
  keep the original's validation of them, otherwise ignore them, and say so
  in the note.
- **Tier from keywords is often wrong**: grep for live uses (commented-out
  calls and type-only uses do not count) and read the CMake build (`#ifdef
  CURAND`, `LINK_LIBRARIES`). Only device-wide library calls are D: cub
  block/warp primitives and trivial thrust uses are not (details: Tiering in
  [vendor-libraries.md](vendor-libraries.md)). `__shared__` used only as a
  cache, or `__syncthreads` with no shared data, is tier A (examples:
  [shared-memory-atomics-warp.md](shared-memory-atomics-warp.md)).
- **Grid-stride loops** in the CUDA kernel become one work item per element
  (the port can then beat an oversized CUDA grid; that is fine), unless
  per-thread state carries along the loop (kiss's RNG; a per-thread
  max/argmax whose tie-breaking depends on the stride, hogbom): then keep
  one work item per CUDA thread.

## Julia pitfalls

- Julia's `break` inside `for i in a, j in b` leaves both loops; a C
  inner-loop `break` needs two nested `for` statements.
- `JACC.zeros(T, n)` needs `zero(T)`: for tuple element types (half2) use
  `reinterpret(T, JACC.zeros(UInt8, n * sizeof(T)))`.
- `parallel_for` with `range = 0` throws: guard launches whose size can be
  zero.
- `String(bytes)` takes over the byte vector (leaves it empty).
- A struct of device arrays passed to launches needs typed fields: untyped
  fields make every launch dispatch dynamically (slu).
- `readdir` does not give readdir(3) order: where files are processed in
  directory order, call libc `opendir`/`readdir` (voxelization).
- A user constructor with the default constructor's signature replaces it
  (calling it inside recurses): use an inner constructor with `new`.
- `reinterpret(T, a)` makes a new wrapper each call: never test buffer
  identity with `===` against it; track ping-pong swaps with a flag.
- `copyto!(dev, off, reinterpret(...), off, n)` falls back to scalar
  indexing; `collect` the reinterpreted host array first.
- A variable captured by a closure and reassigned, or a name assigned inside
  a closure that also exists outside it, is shared and boxed (`Core.Box`).
  In kernels this fails to compile ("unsupported dynamic function
  invocation", "allocation of an object with references", `reduce_empty`);
  on the host it is slow (gru2's reference took minutes).
  - `a = ntuple(i -> f(a[i]), Val(N))` reassigns the variable its own
    closure reads (warpsort): assign to a new name.
  - Accumulators and loop variables reassigned in a loop and read in an
    `ntuple` closure (`dT = ntuple(t -> dT[t] + ...)`, `j += bs`, ccs): pass
    them to a helper function as arguments.
  - In a timed closure (`elapsed_ns() do`), a swap (`a, b = b, a`) or a
    captured `::Type{T}` value makes every launch dispatch dynamically (~100
    us a launch, laplace3d): declare the swapped locals inside the closure,
    make `T` a type parameter. A result assigned inside it slows host code
    after it (nonzero's check loop ran >10 min): store it in a `Ref`.
  - Threaded host loops (`Threads.@threads`) that capture reassigned offsets
    (megablocks' reference: 13 min, then a GC segfault): move the body into
    a function taking the offsets.
- `@inbounds begin ... end` does not reach into closures inside it
  (`ntuple(...) do`, `j -> ...`): put `@inbounds` in the closure body
  (rmsnorm-rope kept 30+ bounds-check branches).
- `ntuple` closures and closures defined inside a kernel body can stay real
  calls or spill to local memory: when a kernel is slow, read Registers,
  inlining and unrolling in [performance.md](performance.md).
- `@eval` loops that generate a kernel per constant must interpolate every
  use of the loop variable (a bare name is a non-const global:
  InvalidIRError).
- Scratch checks: `include_string(Main, src, "/abs/path/main.jl")` (the path
  keeps `@__DIR__` right) on main.jl without its `main(ARGS)` call, then
  call its functions; put loops in functions (a global-scope loop over 40M
  elements hung on untyped globals).

## Timing

Run each kernel once untimed first (JIT warm-up), launch with `sync = false`
inside the timed loop and time with `elapsed_ns(() -> ...)`, which
synchronizes before and after. Warm up untimed even when the original times
its first (cold) launch or the regex is a whole-program wall clock (warm up
before the clock starts; JIT compilation would dominate); say so in the
note.

- If the kernel updates data in place and the result depends on the number
  of launches, warm up on a scratch copy.
- If the original already has an untimed warm-up iteration, use that one. If
  its warm-up runs are timed and then skipped (dispatch), keep them and add
  one untimed JIT launch before.
- Fill every input of a warm-up launch with real data: an `undef` host array
  copied to the device gives garbage indices that write out of bounds only
  sometimes (tqs).
- Huge host arrays: `GC.gc()` before the timed region, or a collection
  freeing a previous 8 GB array lands in it (lfib4 +0.5 s a call).
- `JACC.zeros` adds a memset that `cudaMalloc` does not: inside a timed
  region with allocation, use `similar`/uninitialised arrays where the
  original does not zero them.
- A kernel that runs for minutes (feynman-kac: ~10 min per launch): warm up
  with a small launch of the same kernel (sizes as arguments). Run arguments
  that take hours per side: use the smallest count that keeps the work shape
  and report it.
- If the timed region includes allocation and transfers ("device time" of a
  whole call), warm up with a small call (pass sizes as arguments, not
  constants, so the small call compiles the same kernels; but library calls
  pick kernels by size, so warm those at full size: see `mapreduce` and
  cuBLAS in [vendor-libraries.md](vendor-libraries.md)), then time the full
  call. Release device arrays inside it with `finalize(a)`.
- If the original times a region inside each iteration with host work in
  between, sum `elapsed_ns` over the iterations. `elapsed_ns` compiles once
  per closure type: bind the timed work to a named local closure and call
  `elapsed_ns(work)` once untimed (warming up the kernel alone left 3 ms of
  compilation in scatterThrust's first timed call). If the work updates data
  in place, make that call do nothing (a `Ref` repeat count set to 0,
  loopback). `elapsed_ns` returns `UInt64`: convert with `Int(...)` before
  subtracting two timings (scan printed 8e14 %).
- If the original's timer does not synchronize after the work (ring: a
  device-to-device `cudaMemcpy` returns before the copy ends, so CUDA times
  the enqueue), copy its synchronization, not `elapsed_ns` (63x otherwise);
  confirm with nsys. If it measures process CPU time (`getrusage`, slu: ~280
  ms for ~1000 ms of kernels), print wall time and record the nsys
  kernel-total ratio, saying so.
- Host `@printf` inside a timed region: format once during the warm-up too,
  or its compilation lands in the first timed call. For file output put the
  write in a function and call it once on a `tempname()` file during the
  warm-up (`devnull` does not compile the `IOStream` methods; easyWave lost
  190 ms).
- Device to host: `copyto!(host, off, dev, off, n)` avoids the temporary of
  `Array(dev)`.
- If CUDA's first timed region also includes context creation or lazy
  loading (the first `cudaMalloc`, md5hash: ~250 ms; the first cuBLAS GEMM;
  a single cold launch with module loading), the ratio favours the port: say
  so and record the nsys kernel-total ratio too (mmcsf). If the first
  Makefile arguments are so small that lazy loading dominates (shampoo
  0.17x), record a larger run.

## Reference files

All are in this directory. Read one when its situation arises:

- [checking.md](checking.md): the checker prints `time=None`, `cuda=FAIL` or
  an inverted ratio; the CUDA binary is missing, broken, stale, hangs or
  crashes; arguments or the regex need an override; the benchmark runs out
  of GPU memory or must shrink; a run is long, crashes with lost output, or
  throws a kernel exception; the kernels spin-wait on other work items
  (memcheck run).
- [performance.md](performance.md): the ratio is > 2x after a rerun.
  Measuring (noise, nsys, ncu, PTX), launch configuration, indexing,
  registers and inlining, memory access. Measured on JACC 1.5.1 and an RTX
  3060.
- [shared-memory-atomics-warp.md](shared-memory-atomics-warp.md): tiers B
  and C, or any kernel with `__shared__` memory, atomics, block reductions,
  cub block primitives, warp shuffles or votes, or spin-waits between work
  items.
- [vendor-libraries.md](vendor-libraries.md): tier D, or any call into
  cuBLAS, cuSOLVER, cuDNN, cuFFT, cuSPARSE, cuRAND, thrust or cub; BF16
  GEMMs and FP8/TF32/tensor-core modes; deciding whether a cub/thrust use
  makes the benchmark tier D.
- [special-cases.md](special-cases.md): races in the original; data files
  (missing, downloaded, written by a run, shipped C libraries); whole
  applications; generated kernel code; features JACC cannot express
  (`not-expressible`); streams and host threads; multiple GPUs; Chai
  collaborative CPU-GPU benchmarks.
- [numerics-rng.md](numerics-rng.md): the original uses a C++ RNG piece
  beyond the basic list in Same inputs, directed rounding, bf16
  `__hadd2`/`__hmul2`, a half stored into `short`, address-dependent code,
  or `erf`/`erfc`.
- [parallel-batch.md](parallel-batch.md): you are one of several porters
  working at the same time on a batch.
