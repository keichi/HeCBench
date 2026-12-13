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

Read a reference file only when its situation arises; the list is at the
end ([Reference files](#reference-files)).

## Steps

1. **Read the original.** Port from `src/<name>-omp` if it exists, otherwise
   `src/<name>-cuda` (also when -cuda is already split into the same
   kernels, lulesh, or -omp is a different design, myocyte, or lacks parts:
   lebesgue-omp has only the kernel file, f16atomic-omp no bf16). Sections that
   run on the host in -cuda (amgmk's Matvec, Axpy) stay on the host. Read
   the CUDA version too: the port takes the CUDA binary's command-line
   arguments (the checker passes both the same ones) and matches its
   timing/output lines. **Where -omp and -cuda
   differ** (constants, set of kernels or checks, output text), follow
   -cuda, the version it is compared against, and say so in the note. The
   -omp version can also be plainly wrong where -cuda is right (s3d indexes
   with the wrong loop variable, dxtc2 miscounts blocks): compare its
   indexing with -cuda.
2. **Write `src/<name>-jacc/main.jl`** with this header:
   ```julia
   import JACC
   JACC.@init_backend
   using Printf
   include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
   using .HeCBenchJACC
   ```
   One file unless the original is large. Only `JACC`, `Printf`, other
   stdlibs, `AbstractFFTs`, `Adapt` and `AcceleratedKernels` (see
   [vendor-libraries.md](vendor-libraries.md)); do not add packages to `src/jacc-common/Project.toml`
   without asking. Never `using CUDA` in `main.jl`. `ccall` into a system
   library the original links (`libz.so.1` for gzip input, diamond) is
   fine; name it in the note. A non-system C library the original links
   and ships in the repo, used outside the timed region (slu's NICSLU
   preprocessing), may be built from those sources into
   `build/data/<name>/` on first run and loaded with `Libdl`
   (user-approved for slu); say so in the note. Launch form:
   ```julia
   JACC.parallel_for(range = n, f = kernel, args = (...), sync = false, shmem_size = 0)
   ```
   The kernel is `@inline kernel(i, args...)` with a 1-based `i`. Always
   pass `shmem_size = 0` (JACC 1.5.1's default launches with 48 KB of
   dynamic shared memory per block, capping blocks per SM) and, for few or
   long-running work items, `threads = N` with the original's block size.
   A kernel using `JACC.shared` needs `shmem_size` = its bytes (it is
   dynamic shared memory; 0 throws a KernelException with no message).
   Use a 1D `range` and `Int32` index math. Measured effects of all three:
   [performance.md](performance.md). `JACC.array(T, n)` is an uninitialised
   device array (`cudaMalloc`); `JACC.zeros` adds a memset (see Timing).
3. **Check:** `tools/check_jacc.py <name>` (uses the args in
   `src/jacc-common/overrides.json`, else `src/scripts/benchmarks/subset.json`;
   otherwise `tools/check_jacc.py <name> --regex '...' --args ...`, with
   `--args` last: everything after it goes to the program). A regex
   matching several lines (two kernels, float and double) is summed on both
   sides; match every timed line the original prints. Data paths: see Data
   files in [special-cases.md](special-cases.md) (`../<name>-cuda/<file>`).
   It must print `jacc=PASS`. Investigate if
   `ratio` > 2.0 (marked `slow`). `cuda=-` is expected when the CUDA binary
   prints no PASS/FAIL (e.g. a check behind a Makefile-only `-DVERIFY`).
   Problems with the reference binary, arguments, regex or GPU memory: read
   [checking.md](checking.md). If `ratio` stays > 2.0 after a rerun, read
   [performance.md](performance.md).
4. **Record** the result in `src/jacc-common/progress.csv`: `status`
   (`verified` once it passes, also when slow; `not-expressible`, see
   [special-cases.md](special-cases.md);
   otherwise leave `todo` and report why), `ratio_vs_cuda`, a short `note`
   on anything JACC could not express, and set `tier_checked=yes` after
   correcting `tier` if the heuristic was wrong (see Tier from keywords under Core rules). Tiers
   are defined in `JACC_PORTING_PLAN.md` section 1: A plain loops, B shared
   memory or atomics, C warp/hardware features, D vendor libraries.
5. **Commit** one benchmark per commit: `src/<name>-jacc` plus its
   `progress.csv` row, message `Port <name> to JACC.jl` and a body with the
   ratio and anything notable. A change that is the same across several
   benchmarks (e.g. one launch option added everywhere) goes in a single
   commit naming them all, with per-benchmark ratios in the body.

## When one of several parallel porters

If you were given a batch and told other agents work at the same time:

- Read the tier file for your batch's tier before starting: tiers B and
  C, [shared-memory-atomics-warp.md](shared-memory-atomics-warp.md); tier D,
  [vendor-libraries.md](vendor-libraries.md). Tier A needs neither unless
  a benchmark turns out to use shared memory, atomics or a library.
- Touch only `src/<name>-jacc/` for your benchmarks (plus data, see Data
  files in [special-cases.md](special-cases.md)). Do not edit `progress.csv`, `jacc-common/`, the skill, or
  anything else, and do not commit. If a shared helper is missing, write it
  locally in your `main.jl` and say so. Keep scratch files in your own
  subdirectory of the scratch folder, by absolute path (a scratch script
  run from `src/jacc-common` for `--project=.` writes relative paths there).
- Before reporting, make sure none of your background commands is still
  running. Never leave a `tail -f` running. Take PIDs from the backgrounded
  command itself (`$!`), never from `pgrep -f '<pattern>'` (it matches its
  own command line and loops forever; `tail --pid=$(pgrep -f ...)` matches
  its own shell too). Wait on the PID (`timeout N tail --pid=PID -f
  /dev/null`) or on a line in the log. Never `pkill -f` a pattern that
  could match another porter's process. Julia may ignore SIGTERM inside
  threaded loops: kill your own PID with `-9`. Foreground commands move
  to the background after a few minutes: for a long run start one
  backgrounded command with output redirected and wait for its
  notification, rather than piling up `tail --pid` waits. A command the
  harness moved to the background has no `$!`: wait with an until-loop on
  a sentinel line in its log. For runs over ~20 min, start one
  backgrounded command that does the whole run and ends with a sentinel
  line, rather than re-arming waits.
- Scratch checks: `include_string(Main, src, "/abs/path/main.jl")` (the
  path keeps `@__DIR__` right) on main.jl without its `main(ARGS)` call,
  then call its functions; put loops in functions (a global-scope loop
  over 40M elements hung on untyped globals).
- Timings on the shared GPU are noisy (see Measuring in
  [performance.md](performance.md)): use them only to
  spot gross slowdowns (> 2x); the final ratio is measured later, one at
  a time.
- Finish with one line per benchmark:
  `<name> | status | tier (corrected) | ratio | note | args | regex`
  (args and regex when they differ from `subset.json`, and always for a
  benchmark missing from it: args from the -cuda Makefile `run` target, a
  regex you wrote against both outputs; mark a throughput regex; the checker sums every line the regex
  matches; installing a fixed CUDA binary under `build/` as checking.md
  describes is allowed), then a list of anything in this skill that was wrong, missing or
  unclear.

## Core rules

- **Never weaken verification.** Port the original's check (CPU reference,
  tolerance, PASS/FAIL line) as is. If a tolerance or check must change, stop
  and report why instead of changing it.
- **Same inputs.** Use `CRand(seed)`/`crand(g)` for `srand`/`rand()`,
  `MT19937(seed)` for `std::mt19937`, `MinStdRand0(seed)` for
  `std::default_random_engine`, `uniform_float(g, a, b)` with either
  engine for `uniform_real_distribution<float>`, `d = NormalFloat()`,
  `d(g)` or `d(g, mean, stddev)` for `normal_distribution<float>`, and
  `uniform_int(g, a, b)` for `uniform_int_distribution<int>` (a full
  32-bit range overflows it; libstdc++ then returns the raw draw: use
  `g()`, radixsort2). `std::mt19937_64` is `MT19937_64` in
  `src/logic-rewrite-jacc/verify.jl` (copy it); its
  `uniform_int_distribution` uses libstdc++'s 128-bit Lemire product
  (local copy in `src/qem-jacc`). Copy from other ports: `std::shuffle` is
  `cpp_shuffle!` in `src/segment-reduce2-jacc` (both libstdc++ paths: two
  swaps per draw when n*n fits the engine's range, n <= 65535 for mt19937,
  else one `uniform_int(g, 0, i)` per swap; present-jacc's copy has only
  the first); `std::partial_sort` is `cpp_partial_sort!` in
  `src/graphB+-jacc`; `uniform_real_distribution<double>` (two draws) is
  `uniform_double` in `src/lci-jacc` (for `minstd_rand0`, also two
  draws: `src/phmm-jacc`); `mt19937_64`: `src/logic-rewrite-jacc/verify.jl`
  (`uniform_real_distribution<double>` takes one 64-bit draw there);
  `RAND_MAX` is not exported: `HeCBenchJACC.RAND_MAX`; `drand48`/`srand48`: call libc with
  `ccall`. For other distributions add a clone to `HeCBenchJACC` only if it
  is short; otherwise use Julia's RNG when the port's own check is
  self-contained (CPU reference in the port), and say so in the note. Keep
  the original's generation order (e.g. row-major loops). Use `zeros` where
  the original reads uninitialized memory, unless another value is
  plainly meant (frna's wca: INF on the host, never copied): choose by the
  effect on the result and confirm against CUDA's output. Where a data file holds less
  than the program reads, copy what the original's read loop does: `fread`
  leaves the rest unset (zero-fill, mriQ; then also test with a synthetic
  full input), a failing `fscanf` leaves the variable at its last value
  (myocyte params).
  - C's argument order is unspecified: gcc evaluates `f(rand(), rand())`
    right to left, and nvcc does too in `make_float4(...)` and `T(a, b, c)`
    constructor calls; brace-init is left to right.
  - C `qsort` is not stable: where sort keys can tie, the order may differ
    from Julia's `sort!`; check that the keys are distinct (xsbench).
    `std::sort` with tied keys: replay libstdc++'s introsort (`cpp_sort!`
    in `src/gsplat3d-jacc`, ~2000 ties there, seen only in a checksum).
  - `rand()` in static/global constructors runs before `main`'s `srand`
    (seed 1).
- **Same semantics.** C integer `/` and `%` truncate toward zero (Julia `÷`,
  `%`/`rem`, not `mod`); unsigned and 32-bit arithmetic wraps, so use the same
  width (`UInt32`, `Int32`). Expected values the original computes in C
  `int` may overflow: compute them in wrapping `Int32` like the device
  counter.
  - C's `sqrt`, `pow`, `log` return NaN for out-of-domain inputs; Julia's
    throw `DomainError`, `sqrt` also inside kernels (where `log`, `acos`
    and `^` return NaN). Where inputs can be out of domain, use small
    helpers that return NaN, shared by the kernel and the reference;
    `Base.Math.sqrt_llvm(x)` is C's `sqrt` at no cost (grrt, cfd).
  - Float to narrow integer (implicit `unsigned char` conversions):
    `trunc(UInt8, x)` throws in kernels; use `unsafe_trunc(Int32, x) % UInt8`.
  - Directed rounding in a CPU reference (`fesetround`, Boost.Interval):
    TwoSum or an `fma` residual, then `nextfloat`/`prevfloat` by its sign,
    with IEEE signed-zero rules (interval: bit-exact with g++).
  - C `round`/`lround` round ties away from zero:
    `round(x, RoundNearestTiesAway)`.
  - Copy integer and hex constants (LCG multipliers, masks) from the source
    text; do not convert them by hand (henry: a wrong multiplier was caught
    only by comparing CUDA's output).
  - Int literals promote: `2 * x` with `x::UInt32` is Int64 in Julia
    (C keeps unsigned); `0x0` is UInt8. Write `UInt32(2)`, `0x00000000`.
    C's `time * 1e-3f` with an integer `time` is float, not double.
  - `sqrtf(double_expr)` converts the argument to float, and
    `sqrtf(...) / 3.0f` is a float division inside a double expression
    (eikonal).
  - C's `float < int` is a float compare; Julia's `Float32 < Int32`
    promotes to Float64: convert the int to Float32 once
    (attentionMultiHead 2.4x).
  - Float32 literals are `1.0f-6`; `1e-6f0` parses as `1e-6 * f0` (and
    hex `0x1.0p-24f0` as `0x1.0p-24 * f0`: write `Float32(0x1.0p-24)`;
  `tid + 0b` with a variable `b` parses as a binary literal `0b`). A C
    float literal with many digits must round straight to Float32
    (`1.28e-01f` is `1.28f-1`), not through a Float64 constant. In Float32
    code write `1.0f0`, not `1.0`, and keep constants Float32 (a Float64
    literal promotes the whole expression, also a slowdown).
  - Julia's Float32 `exp`/`log` are not glibc's `expf`/`logf` (last-bit
    differences): where host values feed a checksum or an exact check, call
    libm by library: `ccall((:expf, "libm.so.6"), Float32, (Float32,), x)`.
    Never use a bare `ccall(:name, ...)` for libm/libc: Julia 1.8-1.12
    codegen first tries `"i" * name` in libjulia-internal's dependency tree,
    so `sinf` calls libc's `isinf` (returns the argument unchanged) and
    `logb*` calls `ilogb*` (fft, pnpoly had wrong inputs and still passed).
  - Base has no `erf`: in kernels copy `erf_f32` from `src/geglu-jacc`
    (within 1 ulp of glibc `erff`); host references `ccall` `erff`/`erf`.
    Double `erfc` for kernels: fdlibm's, in `src/mcmd-jacc`.
  - `@inbounds` does not reach into `@inline` helpers: mark them
    `Base.@propagate_inbounds` (tsp's helpers kept bounds checks).
  - `>>`/`<<` bind tighter than `%`: `x % Int32 >> 3` is
    `x % (Int32 >> 3)`; parenthesise.
  - `JACC.array` buffers are pool suballocations, not `cudaMalloc`-aligned:
    address-dependent code (memtest) works on offsets from `pointer(a)`.
  - Shifts by a run-time count: Julia checks the range (C does not); mask
    the count as C hardware does (`x << (n & 0x1f)`, `& 63` for 64-bit) where
    the original's count is in range (log2: 1.27x -> 1.13x).
  - bf16 `__hadd2`/`__hmul2` on sm_80+ are single-rounded
    (`fma.rn.bf16x2`): Float32 then bf16 rounds twice for adds; use
    TwoSum, round to odd into Float32, then nearest even (addBiasQKV).
    Doing such emulation in Float64 is 1/64 rate on this GPU (12.5x).
  - bf16 (`nv_bfloat16`): store as `UInt16`, widen with
    `reinterpret(Float32, UInt32(x) << 16)`, narrow with round to nearest
    even in integer ops (GEMMs: see BF16 in [vendor-libraries.md](vendor-libraries.md)).
    Never `Core.Intrinsics.fptrunc(Core.BFloat16, f)` or BFloat16s.jl in
    kernels (decided): it is `cvt.rn.bf16.f32` on NVPTX but LLVM 18 lowers
    it to a truncation on AMDGPU (gfx90a/gfx942/gfx1100).
  - A half stored into a `short` array (flame) converts through
    `__half::operator short()`: truncate to an integer and saturate.
  - When host and device code differ only in literal types, keep one code
    path with the literal type as a parameter.
  - 0-based index math becomes `idx + 1` at the array access; keep it close
    to the original so it can be compared line by line.
  - **FMA.** nvcc contracts `a * b + c` into FMA by default, and so does
    device code here (CUDA.jl sets `-nvptx-fma-level=1`, GPUCompiler
    `fma_contraction=true`; checked: a plain `a[i] * b[i] + c[i]` kernel
    gives `fma.rn.f32`/`fma.rn.f64`). Host Julia does not contract. So
    `muladd` in kernels is mostly redundant but harmless; keep it where it
    pins the order nvcc chose. Keep the CPU reference as written in the
    original (then the printed GPU-vs-reference differences match CUDA's
    exactly, atan2). Where the CUDA build has `-fmad=false` (wenofv), block
    fusion in the kernel: `reinterpret(Float32, reinterpret(UInt32, x) | z)`
    with a run-time zero `z` on each product (83 elements failed without
    it). **Exception:** if the check demands exact equality between kernel
    and reference, sharing the arithmetic is not enough, since only the
    device contracts: write `fma(a, b, c)` explicitly on both sides at the
    points nvcc contracts, or block fusion on the device. To match nvcc's
    contraction bit for bit, read the order from `nvcc -ptx` (easier) or `cuobjdump -sass` (it does
    not always contract left to right, and one `__device__` helper can be
    contracted differently in each kernel that inlines it, eikonal; `a * b * 2` became
    `fma(a, b, a * b)` in cm's index). The reverse also happens: after
    full unrolling (`@nexprs`) LLVM fused a loop-carried product into later
    subtractions where nvcc's rolled loop did not (loopback, ~1 in 2000
    values differed); block it with the same run-time-zero OR. Values CUDA
    passes through shared memory are never fused with what follows: where
    the port removes such an exchange, block fusion there (phmm: 541 of
    3936 values were 1 ulp off).
  - **`@fastmath` pitfalls.** It rewrites local variables named like Base
    functions (`inv`, `angle`) into `*_fast` calls ("unsupported call"):
    rename them. Inside it, `isnan` becomes `isnan_fast` and is always false:
    NaN-handling helpers (`fmaxf` clones) change silently; it also
    assumes no Inf/NaN, so code comparing with INF table entries (prna)
    calls `Base.FastMath.exp_fast`/`log_fast` explicitly instead. It is lexical: it
    does not reach into a helper shared with the reference. Pass the fast
    function (`Base.FastMath.exp_fast`) as an argument to the shared helper
    instead, or, when a whole function is fast-math (`-use_fast_math`), keep
    its body in a `quote` and `@eval` it twice: as a plain function and
    wrapped in `@fastmath begin ... end` (svd3x3).
- **Same output.** Keep the timing line text and units identical so the regex
  in `subset.json` matches. Keep printf formats (`@printf`); `std::cout` of a
  float prints like `%g`. Keep the original's verdict words (`SUCCESS`,
  `Success`/`Fail(ure)`, `All tests passed`; the checker reads them as
  PASS/FAIL; lowercase `pass`/`fail` (crc64), `Valid`, `Pass` (aes), `matches`/`DOESN'T match`
  (recursiveGaussian) and `results match`/`results differ` (ECL codes) show as `-`, say
  so in the note). Keep the original's output files (iso2dfd's snapshots)
  unless they are huge; where the original reads a huge output back for a
  printed value (fpdc's compression ratio), compute the value and write the
  file only behind `OUTPUT=yes`. A device-name line can print the JACC backend name
  instead (JACC exposes no device name); say so in the note. Dates: C
  without `setlocale` prints in the C locale, `Libc.strftime` uses the
  user's (Japanese month names): format by hand (lebesgue).
- `__managed__` scalars the host reads between kernels: a small device
  array and `copyto!`; CUDA then pays page migration, which favours the
  port (hungarian): say so. getopt leaves stray non-option arguments in
  place (lanczos's `-d float`): ignore them, do not reject.
- **Asserts.** The CMake Release build defines `NDEBUG`, so `assert()` is
  compiled out of the CUDA binary; the Makefile build keeps it. Port the
  asserts (`@assert`) as in the Makefile build and note any behaviour
  difference this causes against the CMake binary. Other macros that become
  empty under `NDEBUG` can change control flow (bicgstab: `if (verbose)
  PRINT_INFO(x)` then guards the next statement): treat it as a broken
  reference and install a fixed build (see [checking.md](checking.md)).
- **All implementations.** If the CUDA binary selects among kernels by an
  argument, port each. If one cannot be expressed, exit 1 with a message on
  stderr naming it, and record it in the note.
- **CPU reference.** Port it serially in the original's loop and summation
  order; `Threads.@threads` only over independent outer iterations (the
  checker runs `julia -t auto`, so this pays off in a heavy reference). The
  reference may call the same Julia helpers as the kernel (needed anyway
  for exact checks), but then a bug in a shared helper goes undetected:
  name the shared helpers in the note ("reference shares f, g with the
  kernel").
- **Checks behind `#ifdef VERIFY`** (enabled by default in the Makefile) are
  ported as always on. If the Makefile leaves it off (`VERIFY = no`, e.g.
  ace), port it behind the environment variable `VERIFY=yes`, check that it
  passes once, and say so in the note. A `#ifdef DUMP`/`OUTPUT` result dump
  goes behind an environment variable the same way (`OUTPUT=yes`, cfd);
  use it to compare the result with a scratch CUDA build that has the
  define. Where the only result is an output file (grrt), compare the files
  with CUDA's in a scratch script and quantify any difference in the note.
- **Build flags matter.** Follow the CUDA build's flags (the benchmark's
  `CMakeLists.txt` `COMPILE_OPTIONS`, and its `-D` defines where they differ
  from the Makefile's, e.g. dslash's PRECISION): `-use_fast_math` means
  `@fastmath` on the whole device functions (aobench: 2-3x without), but it
  changes only single-precision operations: leave FP64 code without it.
  Without it, fast intrinsics (`rsqrtf`, `__expf`) get `@fastmath` on that
  expression only. `@fastmath` pitfalls: see Same semantics. No
  `-fopenmp` means host `#pragma omp` loops run serially (winograd); the
  CUDA binary's own reference can then take far too long under the
  checker (streamPriority: ~30 min at the Makefile args): pick smaller
  args and say so.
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
  - A reference that shares every helper with the kernel: compare the
    device output with a g++ build of the original's host reference (ntt:
    all 64K values identical).
  - A kernel whose check runs on a buffer an earlier kernel already filled
    (relu impl2, f16max): clear the buffer before it in a scratch run.
    Fill with a large finite value, not NaN: NaN passes `abs(a - b) > tol`.
  - Only a statistical quality metric (mf-sgd's hogwild test RMSE):
    compare it with CUDA's own run-to-run spread, two runs each.
  - A check whose input is already the answer (amgmk's relax starts at its
    fixed point u = 1; sw4ck's printed error rounds to 0 %): run from
    another start, or compare the change the kernel makes with a patched
    scratch CUDA build.
- **Bugs in the original that change results.** Replicate defined behaviour
  (e.g. hotspot3D picks the output buffer by the parity of the iteration
  count). For undefined behaviour (e.g. reading past a buffer, or nqueen's
  host search reading `vertice[-1]` on its last iteration), pick a
  defined equivalent (zero padding), keep the check self-consistent, and say
  so in the note. An out-of-bounds read lands in a neighbouring live array
  in JACC's pool rather than in `cudaMalloc` padding, so it shows as an
  output difference, not a crash (cm: one past the end, zero-padded). A failure of the original on inputs other than the
  benchmark's own (sptrsv's dense path) goes in the note only. Exception: an overrun into another thread's live data
  (stsg's per-pixel scratch) is a race, not padding: follow the races rule
  in [special-cases.md](special-cases.md) (reproduce the ordering CUDA gives inside a warp, here two launches),
  which stayed much closer to CUDA (0.1% vs 3.5% of pixels differing).
- **Launch-shape arguments** (block size, work-group size; also an internal
  loop over block sizes printing one timed line each, rmsnorm-quant: run
  the same kernels, keep the labels, match all lines) that JACC cannot
  honour: keep the original's validation of them, otherwise ignore them, and
  say so in the note.
- **Tier from keywords is often wrong** (the "hw" tag also fires on
  features -cuda already removed: commented-out `__fadd_rd`, software
  `tex2D_sw`; grep for live uses): read the CMake build too (ising's
  `#ifdef CURAND` and su3's `-DMILC_COMPLEX` turn the library off).
  Commented-out includes and calls (ans, tsne's cufftExec) and type-only
  uses (`thrust::tuple` as a return type, rotary) do not count: grep for
  live calls and check the CMake `LINK_LIBRARIES`. The heuristic puts every
  cub user in D, but only device-wide library calls are D: cub block/warp
  primitives (BlockReduce, BlockScan, load/store, histogram, WarpReduce,
  cg::reduce) are B or C; trivial thrust/cub uses (`transform`, `scatter`,
  BlockAdjacentDifference, local copies of cub-style exchange code with no
  library linked, cub-style BlockLoad/Store with DIRECT algorithms and
  `NullType` TempStorage, blockAccess) become plain JACC kernels, tier A, with no nsys vendor
  check. cuRAND device-API users stay D although the API is header-only.
  `__shared__` used only as a cache (a stencil tile, a staged lookup table:
  stencil1d, quantBnB, a transpose staged then read in another order:
  tensorT; values one thread sums serially, matern; values handed to
  neighbours that can be recomputed, stencil3d; a shared scan whose only
  effect is a windowed min/max, morphology; a read-only table thread 0
  builds per block, grep's NFA, or a per-block broadcast, streamcluster; per-thread private scratch,
  urng) or `__syncthreads` with
  no shared data (wyllie, divergence) is
  tier A: read global memory directly.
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
- A struct of device arrays passed to launches needs typed fields:
  untyped fields make every launch dispatch dynamically (slu).
- `readdir` does not give readdir(3) order: where files are processed in
  directory order, call libc `opendir`/`readdir` (voxelization).
- A user constructor with the default constructor's signature replaces it
  (calling it inside recurses): use an inner constructor with `new`.
- `reinterpret(T, a)` makes a new wrapper each call: never test buffer
  identity with `===` against it; track ping-pong swaps with a flag.
- `copyto!(dev, off, reinterpret(...), off, n)` falls back to scalar
  indexing; `collect` the reinterpreted host array first.
- A name assigned inside a closure that also exists outside it (a `b` in
  an `ntuple` do-block and an outer `b`) is shared and boxed too.
- A variable captured by a closure and reassigned becomes a `Core.Box`:
  - `a = ntuple(i -> f(a[i]), Val(N))` reassigns the variable its own
    closure reads: same failure (warpsort); assign to a new name;
  - inside a kernel (`ntuple(...) do`, comprehensions) it fails to compile
    ("unsupported dynamic function invocation", `reduce_empty`): use a
    differently named local or a helper function;
  - `ntuple(t -> a[j + t], Val(4))` inside a loop that reassigns `j`
    fails the same way (ccs): pass `j` through a helper function;
  - a `::Type{T}` value captured by a timed closure also dispatches
    every launch dynamically (xlqc ~30%): make T a type parameter;
  - in a timed closure (`a, b = b, a` inside `elapsed_ns() do`) every
    launch dispatches dynamically (~100 us, laplace3d): swap locals
    declared inside the closure;
  - a result assigned inside `elapsed_ns() do` slows host code after it
    (nonzero's check loop ran >10 min): store it in a `Ref`;
  - threaded host loops (`Threads.@threads`) that capture reassigned
    offsets (megablocks' reference: 13 min, then a GC segfault): move the
    body into a function taking the offsets.
- `@inbounds begin ... end` does not reach into closures inside it
  (`ntuple(...) do`, `j -> ...`): put `@inbounds` in the closure body
  (rmsnorm-rope kept 30+ bounds-check branches).
- An `ntuple` closure that selects between NTuple values or calls a helper
  with barriers also stays a real call (`call.uni`, `__local_depot` in the
  PTX, hadamard): unroll with `Base.Cartesian.@nexprs`/`@ntuple` and a
  literal count instead.
- A helper closure defined inside a kernel body may not be inlined
  (tonemapping: a real call, 2.3x): make it a top-level `@inline`
  function. `ntuple(m -> f(...), Val(4))` closures calling a helper can
  stay real calls too, passing their struct through local memory (score:
  2x, 65 calls): check the PTX for `call.uni`, unroll by hand.
- Accumulators and loop variables reassigned in a loop (`dT = ntuple(t ->
  dT[t] + ...)`, `j += bs` read inside an `ntuple` closure) are boxed:
  "unsupported dynamic function invocation" or "allocation of an object
  with references" in kernels, minutes-long host references (gru2): pass
  them to a helper function as arguments.
- `@eval` loops that generate a kernel per constant must interpolate every
  use of the loop variable (a bare name is a non-const global:
  InvalidIRError).

## Timing

Run each kernel once untimed first (JIT warm-up), launch with
`sync = false` inside the timed loop and time with `elapsed_ns(() -> ...)`,
which synchronizes before and after. Warm up untimed even when the
original times its first (cold) launch or the regex is a whole-program
wall clock (warm up before the clock starts; JIT compilation would
dominate); say so in the note.

- If the kernel updates data in place and the result depends on the number
  of launches, warm up on a scratch copy.
- If the original already has an untimed warm-up iteration, use that one.
  If its warm-up runs are timed and then skipped (dispatch), keep them and
  add one untimed JIT launch before.
- Fill every input of a warm-up launch with real data: an `undef` host
  array copied to the device gives garbage indices that write out of
  bounds only sometimes (tqs).
- Huge host arrays: `GC.gc()` before the timed region, or a collection
  freeing a previous 8 GB array lands in it (lfib4 +0.5 s a call).
- `JACC.zeros` adds a memset that `cudaMalloc` does not: inside a timed
  region with allocation, use `similar`/uninitialised arrays where the
  original does not zero them.
- A kernel that runs for minutes (feynman-kac: ~10 min per launch): warm
  up with a small launch of the same kernel (sizes as arguments). Run
  arguments that take hours per side: use the smallest count that keeps
  the work shape and report it.
- If the timed region includes allocation and transfers ("device time" of a
  whole call), warm up with a small call (pass sizes as arguments, not
  constants, so the small call compiles the same kernels; but library
  calls pick kernels by size, so warm those at full size: see `mapreduce`
  and cuBLAS in [vendor-libraries.md](vendor-libraries.md)), then time the full call. Release
  device arrays inside it with `finalize(a)`.
- If the original times a region inside each iteration with host work in
  between, sum `elapsed_ns` over the iterations. `elapsed_ns` compiles
  once per closure type: bind the timed work to a named local closure
  and call `elapsed_ns(work)` once untimed (warming up the kernel alone
  left 3 ms of compilation in scatterThrust's first timed call). If the
  work updates data in place, make that call do nothing (a `Ref` repeat
  count set to 0, loopback). `elapsed_ns` returns `UInt64`: convert with
  `Int(...)` before subtracting two timings (scan printed 8e14 %).
- If the original's timer does not synchronize after the work (ring: a
  device-to-device `cudaMemcpy` returns before the copy ends, so CUDA
  times the enqueue), copy its synchronization, not `elapsed_ns`
  (63x otherwise); confirm with nsys. If it measures process CPU time
  (`getrusage`, slu: ~280 ms for ~1000 ms of kernels), print wall time
  and record the nsys kernel-total ratio, saying so.
- Host `@printf` inside a timed region: format once during the warm-up
  too, or its compilation lands in the first timed call. For file output
  put the write in a function and call it once on a `tempname()` file
  during the warm-up (`devnull` does not compile the `IOStream` methods;
  easyWave lost 190 ms).
- Device to host: `copyto!(host, off, dev, off, n)` avoids the temporary
  of `Array(dev)`.
- If CUDA's first timed region also includes context creation (md5hash:
  ~250 ms; any timed region with the first `cudaMalloc`, easyWave
  ~90 ms; cuBLAS lazy loading in the first timed GEMM, pcc; a single cold
  launch with module loading, grep), the ratio favours the port; say so. If the first Makefile arguments are so
  small that lazy loading dominates (shampoo 0.17x), record a larger run.

## Reference files

All are in this directory. Read one when its situation arises:

- [checking.md](checking.md): the checker prints `time=None`, `cuda=FAIL`
  or an inverted ratio; the CUDA binary is missing, broken, stale, hangs or
  crashes; arguments or the regex need an override; the benchmark runs out
  of GPU memory or must shrink; a run is long, crashes with lost output, or
  throws a kernel exception; the kernels spin-wait on other work items
  (memcheck run).
- [performance.md](performance.md): the ratio is > 2x after a rerun.
  Measuring (noise, nsys, ncu, PTX), launch configuration, indexing,
  registers and inlining, memory access. Measured on JACC 1.5.1 and an
  RTX 3060.
- [shared-memory-atomics-warp.md](shared-memory-atomics-warp.md): tiers B and C, or any kernel with `__shared__`
  memory, atomics, block reductions, cub block primitives, warp shuffles
  or votes, or spin-waits between work items.
- [vendor-libraries.md](vendor-libraries.md): tier D, or any call into
  cuBLAS, cuSOLVER, cuDNN, cuFFT, cuSPARSE, cuRAND, thrust or cub; BF16
  GEMMs and FP8/TF32/tensor-core modes.
- [special-cases.md](special-cases.md): races in the original; data files
  (missing, downloaded, written by a run); whole applications; generated
  kernel code; features JACC cannot express (`not-expressible`); streams
  and host threads; multiple GPUs; Chai collaborative CPU-GPU benchmarks.
