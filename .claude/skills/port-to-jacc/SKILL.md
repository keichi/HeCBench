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
   same arguments), and match its timing/output lines.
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
   print `jacc=PASS`. Investigate if `ratio` > 2.0 (marked `slow`).
4. **Record** the result in `src/jacc-common/progress.csv`: `status`
   (`verified`, `slow`, `blocked`, `skipped`), `ratio_vs_cuda`, a short `note`
   on anything JACC could not express, and set `tier_checked=yes` after
   correcting `tier` if the heuristic was wrong.

## Rules

- **Never weaken verification.** Port the original's check (CPU reference,
  tolerance, PASS/FAIL line) as is. If a tolerance or check must change, stop
  and report why instead of changing it.
- **Same inputs.** Use `CRand(seed)`/`crand(g)` for `srand`/`rand()` and
  `MT19937(seed)`/`uniform_float(g, a, b)` for `std::mt19937` +
  `uniform_real_distribution<float>`. Keep the original's generation order
  (e.g. row-major loops). Use `zeros` where the original reads uninitialized
  memory.
- **Same output.** Keep the timing line text and units identical so the regex
  in `subset.json` matches. Keep printf formats.
- **Timing.** Run each kernel once before timing (JIT warm-up), launch with
  `sync = false` inside the timed loop and time with `elapsed_ns(() -> ...)`,
  which synchronizes before and after.
- **Launch form:** `JACC.parallel_for(range = n, f = kernel, args = (...), sync = false)`;
  the kernel is `kernel(i, args...)` with a 1-based `i`.

## Performance notes (RTX 3060, JACC 1.5.1)

- Use a 1D `range` and compute indices with `Int32` (`divrem((i - 1) % Int32, W)`).
  `Int` (64-bit) division and JACC's N-D ranges (`range = (W, H)`) cost ~1.4-2x
  on index-heavy kernels.
- Float32 code: write `1.0f0`, not `1.0`, and keep constants Float32.
- Where the CUDA code uses fast intrinsics (`rsqrtf`, `__expf`, `--use_fast_math`),
  use `@fastmath` on that expression only.
- Avoid `JACC.shared`: by default JACC reserves the maximum shared memory per
  block, and even with `shmem_size` set the kernel was ~7x slower. Read from
  global memory instead.
- Block shared memory + `__syncthreads` tiling and warp shuffles are not
  expressible. Rewrite: partial results per work item + `JACC.@atomic`
  (stddev), or extra launches with small scratch arrays (softmax impl 1).
  Keep consecutive work items on consecutive addresses (coalescing).
