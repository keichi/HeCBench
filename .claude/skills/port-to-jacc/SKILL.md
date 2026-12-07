---
name: port-to-jacc
description: Port one HeCBench benchmark to Julia + JACC.jl as src/<name>-jacc/main.jl, verify it against the CUDA build, and record the result in the progress table. Use when asked to port, add or fix a "-jacc" benchmark.
---

# Port a HeCBench benchmark to Julia + JACC.jl

Plan and rationale: `JACC_PORTING_PLAN.md`. Worked examples to copy from:
`src/heat2d-jacc` (simple stencil), `src/stddev-jacc` (atomics),
`src/softmax-jacc` (warp reduction rewritten as launches), `src/nbody-jacc`
(struct arrays, std::mt19937 inputs).

## Steps

1. **Read the original.** Port from `src/<name>-omp` if it exists, otherwise
   `src/<name>-cuda`. Read the CUDA version too: the port must accept the same
   command-line arguments as the CUDA binary (the checker runs both with the
   same arguments), and match its timing/output lines. **Where -omp and -cuda
   differ** (constants, set of kernels or checks, output text), follow
   -cuda, the version it is compared against, and say so in the note.
2. **Write `src/<name>-jacc/main.jl`** with this header:
   ```julia
   import JACC
   JACC.@init_backend
   using Printf
   include(joinpath(@__DIR__, "..", "jacc-common", "HeCBenchJACC.jl"))
   using .HeCBenchJACC
   ```
   One file unless the original is large. Only `JACC`, `Printf` and other
   stdlibs; do not add packages to `src/jacc-common/Project.toml` without asking.
3. **Check:** `tools/check_jacc.py <name>` (uses the args in
   `src/scripts/benchmarks/subset.json`; pass `--args ...` otherwise). It must
   print `jacc=PASS`. Investigate if `ratio` > 2.0 (marked `slow`). Large
   benchmarks run for minutes with no output: give the command a long timeout
   or run it in the background. `cuda=-` is expected when the CUDA binary
   prints no PASS/FAIL (e.g. a check behind a Makefile-only `-DVERIFY`).
   If `time=None` because the regex in `subset.json` does not match the CUDA
   output, keep the CUDA output text and report it (the lead adds the right
   regex to `src/jacc-common/regex.json`; `--regex` tries one out).
4. **Record** the result in `src/jacc-common/progress.csv`: `status`
   (`verified`, `slow`, `blocked`, `skipped`), `ratio_vs_cuda`, a short `note`
   on anything JACC could not express, and set `tier_checked=yes` after
   correcting `tier` if the heuristic was wrong.
5. **Commit** one benchmark per commit: `src/<name>-jacc` plus its
   `progress.csv` row, message `Port <name> to JACC.jl` and a body with the
   ratio and anything notable.

## When one of several parallel porters

If you were given a batch and told other agents work at the same time:

- Touch only `src/<name>-jacc/` for your benchmarks. Do not edit
  `progress.csv`, `jacc-common/`, the skill, or anything else, and do not commit.
  If a shared helper is missing, write it locally in your `main.jl` and say so.
- The GPU is shared, so your timings are noisy: use them only to spot gross
  slowdowns (> 2x). The final ratio is measured later, one at a time.
- Finish with one line per benchmark:
  `<name> | status | tier (corrected) | ratio | note`, then a list of
  anything in this skill that was wrong, missing or unclear.

## Rules

- **Never weaken verification.** Port the original's check (CPU reference,
  tolerance, PASS/FAIL line) as is. If a tolerance or check must change, stop
  and report why instead of changing it.
- **Same inputs.** Use `CRand(seed)`/`crand(g)` for `srand`/`rand()`,
  `MT19937(seed)` for `std::mt19937`, `MinStdRand0(seed)` for
  `std::default_random_engine`, `uniform_float(g, a, b)` with either
  engine for `uniform_real_distribution<float>`, and `d = NormalFloat()`,
  `d(g)` or `d(g, mean, stddev)` for `normal_distribution<float>`, and
  `uniform_int(g, a, b)` for `uniform_int_distribution<int>`. For other
  distributions add a clone to
  `HeCBenchJACC` only if it is short; otherwise use Julia's RNG when the
  port's own check is self-contained (CPU reference in the port), and say so
  in the note. Keep the original's generation order
  (e.g. row-major loops). Use `zeros` where the original reads uninitialized
  memory.
  Beware C's unspecified argument order: gcc evaluates `f(rand(), rand())`
  right to left.
- **Same semantics.** C integer `/` and `%` truncate toward zero (Julia `÷`,
  `%`/`rem`, not `mod`); unsigned and 32-bit arithmetic wraps, so use the same
  width (`UInt32`, `Int32`).
  - C's `sqrt`, `pow`, `log` return NaN for out-of-domain inputs; Julia's
    throw `DomainError`. Where inputs can be out of domain, use small helpers
    that return NaN, shared by the kernel and the reference.
  - Float to narrow integer (implicit `unsigned char` conversions):
    `trunc(UInt8, x)` throws in kernels; use `unsafe_trunc(Int32, x) % UInt8`.
  - Float32 literals are `1.0f-6`; `1e-6f0` parses as `1e-6 * f0`. 0-based index math becomes `idx + 1` at the
  array access; keep it close to the original so it can be compared line by
  line.
- **Same output.** Keep the timing line text and units identical so the regex
  in `subset.json` matches. Keep printf formats (`@printf`); `std::cout` of a
  float prints like `%g`.
- **All implementations.** If the CUDA binary selects among kernels by an
  argument, port each. If one cannot be expressed, exit 1 with a message on
  stderr naming it, and record it in the note.
- **CPU reference.** Port it serially in the original's loop and summation
  order; `Threads.@threads` only over independent outer iterations.
- **Checks behind `#ifdef VERIFY`** (enabled by default in the Makefile) are
  ported as always on.
- **No stronger verdict than the original.** If the original prints no
  PASS/FAIL (only asserts, or a "max error" line), the port prints none
  either: abort with `exit(1)` where the original asserts. The checker then
  shows `jacc=-`, which is accepted.
- **Launch-shape arguments** (block size, work-group size) that JACC cannot
  honour: keep the original's validation of them, otherwise ignore them, and
  say so in the note.
- **Data files.** Arguments with relative paths (`../data/...`,
  `../<name>-cuda/...`) resolve the same from `src/<name>-jacc/`. Files the
  program opens by a fixed name live in `src/<name>-omp/` or `-cuda/`: open
  them with `joinpath(@__DIR__, "..", "<name>-omp", file)`. Missing data comes
  from `dvc pull <path>.dvc`.
- **Grid-stride loops** in the CUDA kernel become one work item per element
  (the port can then beat an oversized CUDA grid; that is fine).
- **Timing.** Run each kernel once before timing (JIT warm-up), launch with
  `sync = false` inside the timed loop and time with `elapsed_ns(() -> ...)`,
  which synchronizes before and after.
  - If the kernel updates data in place and the result depends on the number
    of launches, warm up on a scratch copy.
  - If the original already has an untimed warm-up iteration, use that one.
  - If the timed region includes allocation and transfers ("device time" of a
    whole call), warm up with a small call, then time the full call.
  - If the original times a region inside each iteration with host work in
    between, sum `elapsed_ns` over the iterations.
- **Launch form:** `JACC.parallel_for(range = n, f = kernel, args = (...), sync = false)`;
  the kernel is `kernel(i, args...)` with a 1-based `i`.

## Performance notes (RTX 3060, JACC 1.5.1)

Time-box tuning: when a port is > 2x, try the notes below and at most about
three experiments, then record the ratio and the suspected cause.

- Use a 1D `range` and compute indices with `Int32` (`divrem((i - 1) % Int32, W)`).
  `Int` (64-bit) division and JACC's N-D ranges (`range = (W, H)`) cost ~1.4-2x
  on index-heavy kernels.
- Float32 code: write `1.0f0`, not `1.0`, and keep constants Float32.
- nvcc contracts `a * b + c` into FMA by default; Julia does not. In kernels
  write `muladd(a, b, c)` where the original has such expressions (it matters
  for FP64-bound kernels: goulash went from 1.55x to 1.0x). Keep the CPU
  reference as written in the original. **Exception:** if the check demands
  exact equality, do not use `muladd`; share the arithmetic between the
  kernel and the reference so both round the same way.
- **Always pass `shmem_size = 0`** (unless the kernel uses `JACC.shared`).
  JACC 1.5.1 launches every CUDA kernel with the maximum dynamic shared
  memory per block (48 KB here) otherwise, which caps the blocks per SM and
  shrinks L1. cbsfil (16-thread blocks): 4.8x -> 0.85x; matrix-rotate: 1.75x
  -> 1.02x; perplexity: 2.4x -> 1.36x.
- Few, long-running work items (e.g. `n/2` items each looping over a row):
  JACC's default block is the maximum threads per block, which can leave most
  SMs idle. Pass the original's block size:
  `JACC.parallel_for(...; threads = 256, shmem_size = 0)`.
- Kernels that reuse data through cache in 2D tiles (GEMM-like loops): map
  the 1D index so that each run of 256 consecutive work items covers the
  original block's 2D tile; row-by-row items were 1.7x slower in minkowski.
- nvcc keeps values read through `__restrict__` pointers in registers across
  loop iterations; Julia cannot rule out aliasing. Load into locals once and
  store at the end (adam: 1.61x -> 1.02x).
- nvcc's read-only cache loads (`ld.global.nc`) for `const __restrict__`
  inputs cannot be expressed; expect up to ~1.2x on uncoalesced loops.
- Do not unroll loops by hand to match nvcc's PTX: it made perplexity slower.
- CUDA vector loads (`float4`, `int4`): `reinterpret(NTuple{4, VecElement{Float32}}, view(a, 1:4 * (n ÷ 4)))`
  gives vectorized loads with JACC/CUDA.jl; keep the original's tail loop.
- Closures inside kernels (`ntuple(...) do`, comprehensions) that capture a
  variable which is reassigned elsewhere in the kernel become `Core.Box` and
  fail to compile; use a differently named local or a helper function.
- The GPU switches clock states (about 2x on this machine). Before calling a
  port slow, rerun the checker: it runs the CUDA binary right after the port.
- Where the CUDA code uses fast intrinsics (`rsqrtf`, `__expf`, `--use_fast_math`),
  use `@fastmath` on that expression only.
- Avoid `JACC.shared`: by default JACC reserves the maximum shared memory per
  block, and even with `shmem_size` set the kernel was ~7x slower. Read from
  global memory instead.
- Block shared memory + `__syncthreads` tiling and warp shuffles are not
  expressible. Rewrite: partial results per work item + `JACC.@atomic`
  (stddev), or extra launches with small scratch arrays (softmax impl 1).
  Keep consecutive work items on consecutive addresses (coalescing).
