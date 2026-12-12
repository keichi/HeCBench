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
   `src/<name>-cuda` (also when -cuda is already split into the same
   kernels, lulesh, or -omp is a different design, myocyte). Sections that
   run on the host in -cuda (amgmk's Matvec, Axpy) stay on the host. Read the CUDA version too: the port must accept the same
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
   One file unless the original is large. Only `JACC`, `Printf`, other
   stdlibs, `AbstractFFTs`, `Adapt` and `AcceleratedKernels` (see Vendor
   libraries); do not add
   packages to `src/jacc-common/Project.toml` without asking. Never
   `using CUDA` in `main.jl`.
   `ccall` into a system library the original links (`libz.so.1` for gzip
   input, diamond) is fine; name it in the note.
   Launch form:
   ```julia
   JACC.parallel_for(range = n, f = kernel, args = (...), sync = false, shmem_size = 0)
   ```
   The kernel is `@inline kernel(i, args...)` with a 1-based `i`. Always
   pass `shmem_size = 0` unless the kernel uses `JACC.shared` (see
   Performance notes). Add `threads = N` (the original's block size) when
   a launch has few items or long-running items (see Launch configuration).
   `JACC.array(T, n)` is an uninitialised device array (`cudaMalloc`);
   `JACC.zeros` adds a memset.
3. **Check:** `tools/check_jacc.py <name>` (uses the args in
   `src/scripts/benchmarks/subset.json`; pass `--args ...` otherwise). It must
   print `jacc=PASS`. Investigate if `ratio` > 2.0 (marked `slow`). Large
   benchmarks run for minutes with no output: run the checker with
   `run_in_background` and wait for its completion notice (a foreground
   command is moved to the background after ~2 min and then loses piped
   output: redirect to a scratch file; `sleep` is blocked). `cuda=-` is expected when the CUDA binary
   prints no PASS/FAIL (e.g. a check behind a Makefile-only `-DVERIFY`).
   No CUDA binary: if `-cuda` has no CMake target (logic-resim), build it
   with the Makefile's flags into `build/cuda-sm80/bin/cuda/<name>` and
   report it; nvc++ OpenMP-offload "-cuda" codes (saxpy-ompt) build with
   `/opt/nvidia/hpc_sdk/Linux_x86_64/24.7` and `-mp=gpu -gpu=cc86`; if the
   original crashes or fails on this toolchain (topk: an unchecked launch
   out of resources prints FAIL), build a copy with the smallest fix and
   CMake's flags, install it as `build/cuda-sm80/bin/cuda/<name>` (keep
   the original as `<name>.orig-cmake`), and say so in the note. The
   installed binary can be stale against `build.ninja`'s defines
   (stencil-tc was built without `-DUSE_CUDNN=1`): check its output lines
   or `ldd`, and rebuild the target. A benchmark with no CMake target (hpl,
   gerbil) gets a scratch build (shims for a missing dev package whose
   runtime `.so` exists, e.g. bzlib.h, boost::filesystem as
   std::filesystem, are fine): report the recipe; the lead times both by
   hand. If the reference's GPU path hangs (gerbil's spin lock), verify
   against its CPU mode's output, record ratio `-`, and say so. If only `-sycl` exists and no SYCL
   compiler is installed (dwt2d), verify against a serial simulation of
   the work-group (phase by phase between barriers). If CMake skips the
   benchmark for a missing system library, or it exists only as a
   Python/PyTorch extension (braycurtis), stop and report it as todo: do
   not install libraries or packages. (stsg: GDAL 3.4 is installed but has
   no CMake config, so CMake still skips it: built by hand with `-lgdal`.)
   If `time=None` because the regex in `subset.json` does not match the CUDA
   output, keep the CUDA output text and report it (the lead adds the right
   regex to `src/jacc-common/overrides.json`; `--regex` tries one out).
   If the arguments in `subset.json` are wrong or missing, use the CUDA
   Makefile's `run` arguments with `--args ...` (`--args` alone means no
   arguments; it must come last, after `--regex`, values may start with
   `-`) and report
   them for `overrides.json` too (if `run` lists several runs, report the
   first and check that the others pass). A benchmark missing from `subset.json`
   has no regex either (`time=None`): pass `--regex` as well, matching both
   outputs, and report it. If the `run` arguments take far too long
   (maxFlops 5000: ~45 min per binary), verify and time with smaller ones
   and report those. A binary that crashes loses its buffered
   stdout: run it under `stdbuf -o0` to see how far it got (also for any
   long run piped to `tail`, which shows nothing until it ends). A kernel
   exception's message can scroll out of `| tail`: grep the output for
   `ERROR`/`Error` rather than reading the last lines. `julia -g2` gives
   kernel exception locations but rebuilds every package's precompile cache
   (~3 min the first time): run it in the background, unpiped.
   If the kernels spin on other items (locks, flags, tickets), also run
   `tools/sanitize_jacc.py OUTDIR --tool memcheck <name>`: it must finish,
   which exposes wave-level deadlocks a plain NVIDIA run hides (bh).
   On the shared GPU, out-of-memory errors (a crash, or `cuda=FAIL`) are
   usually other agents: wait a minute and retry before changing anything
   (also intermittent CUDA-binary crashes such as thrust's
   `cudaErrorInvalidDevice`).
   If the subset arguments do not fit in GPU memory even alone (the CUDA
   binary fails too), verify at the largest arguments that fit, report them
   for `overrides.json`, and say so in the note. If the size is hard-coded
   (no argument shrinks it; lrn, storeKVCache), reduce the constants in
   scratch copies of both the CUDA source and the port, compare full output
   arrays or checksums, and say so in the note (`verified`, ratio `-` if
   nothing can be timed). Correctness-only scratch runs on the shared GPU
   should use small sizes. Between sub-runs that
   allocate large arrays, `GC.gc()` returns the memory to the pool (the pool
   keeps freed memory until exit: a per-call offload port held 11 GB, hpl).
   Original pinned host buffers (`cudaMallocHost`) for timed copies cannot
   be expressed without `using CUDA`: say so.
   Free a device array with `finalize(a)`; `JACC.CUDA` is not defined, so
   catch allocation failures generically (`try ... catch`), not by the
   CUDA.jl error type. The checker runs the port with `julia -t auto`, so
   `Threads.@threads` in a heavy CPU reference pays off.
   The checker sums all matches of the timing regex on each side, so a
   regex that matches several lines (block sizes, FP32 + FP64) compares
   totals; when the port prints fewer such lines than CUDA (a skipped
   section), narrow the regex to the lines both print (mallocFree). The
   regex must have one capture group; for two values on one line use a
   lookahead that matches both (pitch: `(\d+\.\d+)(?= \d| \(us\))`). If the regex captures a throughput (higher is better, e.g. cmp),
   report it: `"higher_is_better": true` in `overrides.json` inverts it;
   until that entry exists the printed ratio is inverted, so report the
   corrected one.
4. **Record** the result in `src/jacc-common/progress.csv`: `status`
   (`verified` once it passes, also when slow; `not-expressible`, see Rules;
   otherwise leave `todo` and report why), `ratio_vs_cuda`, a short `note`
   on anything JACC could not express, and set `tier_checked=yes` after
   correcting `tier` if the heuristic was wrong. Tiers are defined in
   `JACC_PORTING_PLAN.md` section 1: A plain loops, B shared memory or
   atomics, C warp/hardware features, D vendor libraries.
5. **Commit** one benchmark per commit: `src/<name>-jacc` plus its
   `progress.csv` row, message `Port <name> to JACC.jl` and a body with the
   ratio and anything notable. A change that is the same across several
   benchmarks (e.g. one launch option added everywhere) goes in a single
   commit naming them all, with per-benchmark ratios in the body.

## When one of several parallel porters

If you were given a batch and told other agents work at the same time:

- Touch only `src/<name>-jacc/` for your benchmarks. Do not edit
  `progress.csv`, `jacc-common/`, the skill, or anything else, and do not commit.
  If a shared helper is missing, write it locally in your `main.jl` and say so.
  Keep scratch files in your own subdirectory of the scratch folder.
- Before reporting, make sure none of your background commands is still
  running. Never leave a `tail -f` running, and never wait with
  `pgrep -f '<pattern>'`: it matches its own command line and loops forever.
  Take the PID from the backgrounded command itself (`$!`), not from
  `pgrep` (`tail --pid=$(pgrep -f ...)` matches its own shell too). Never
  `pkill -f` a pattern that could match another porter's process. Julia
  may ignore SIGTERM inside threaded loops: kill your own PID with `-9`.
  Wait on the PID (`timeout N tail --pid=PID -f /dev/null`) or on a line
  in the log instead.
- The GPU is shared, so your timings are noisy: use them only to spot gross
  slowdowns (> 2x). The final ratio is measured later, one at a time.
- Finish with one line per benchmark:
  `<name> | status | tier (corrected) | ratio | note | args | regex`
  (args and regex when they differ from `subset.json`; mark a throughput
  regex), then a list of
  anything in this skill that was wrong, missing or unclear.

## Rules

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
  `g()`, radixsort2). For other
  distributions add a clone to `HeCBenchJACC` only if it is short; otherwise
  use Julia's RNG when the port's own check is self-contained (CPU reference
  in the port), and say so in the note. Keep the original's generation order
  (e.g. row-major loops). Use `zeros` where the original reads uninitialized
  memory. Where a data file holds less than the program reads, copy what
  the original's read loop does: `fread` leaves the rest unset (zero-fill,
  mriQ; then also test with a synthetic full input), a failing `fscanf`
  leaves the variable at its last value (myocyte params).
  `std::shuffle`: copy `cpp_shuffle!` from `src/segment-reduce2-jacc`
  (both libstdc++ paths: two swaps per draw when n*n fits the engine's
  range, n <= 65535 for mt19937, else one `uniform_int(g, 0, i)` per swap;
  present-jacc's copy has only the first). `uniform_real_distribution<double>` (two draws): copy
  `uniform_double` from `src/lci-jacc`.
  - C's argument order is unspecified: gcc evaluates `f(rand(), rand())`
    right to left, and nvcc does too in `make_float4(...)` and `T(a, b, c)`
    constructor calls; brace-init is left to right.
  - C `qsort` is not stable: where sort keys can tie, the order may differ
    from Julia's `sort!`; check that the keys are distinct (xsbench).
    `std::sort` with tied keys: replay libstdc++'s introsort (`cpp_sort!`
    in `src/gsplat3d-jacc`, ~2000 ties there, seen only in a checksum).
  - `rand()` in static/global constructors runs before `main`'s `srand`
    (seed 1).
  - `drand48`/`srand48`: call libc with `ccall`.
- **Same semantics.** C integer `/` and `%` truncate toward zero (Julia `÷`,
  `%`/`rem`, not `mod`); unsigned and 32-bit arithmetic wraps, so use the same
  width (`UInt32`, `Int32`).
  - C's `sqrt`, `pow`, `log` return NaN for out-of-domain inputs; Julia's
    throw `DomainError`, `sqrt` also inside kernels (where `log`, `acos`
    and `^` return NaN). Where inputs can be out of domain, use small
    helpers that return NaN, shared by the kernel and the reference;
    `Base.Math.sqrt_llvm(x)` is C's `sqrt` at no cost (grrt, cfd).
  - Float to narrow integer (implicit `unsigned char` conversions):
    `trunc(UInt8, x)` throws in kernels; use `unsafe_trunc(Int32, x) % UInt8`.
  - C `round`/`lround` round ties away from zero:
    `round(x, RoundNearestTiesAway)`.
  - Copy integer and hex constants (LCG multipliers, masks) from the source
    text; do not convert them by hand (henry: a wrong multiplier was caught
    only by comparing CUDA's output).
  - C's `float < int` is a float compare; Julia's `Float32 < Int32`
    promotes to Float64: convert the int to Float32 once
    (attentionMultiHead 2.4x).
  - Float32 literals are `1.0f-6`; `1e-6f0` parses as `1e-6 * f0` (and
    hex `0x1.0p-24f0` as `0x1.0p-24 * f0`: write `Float32(0x1.0p-24)`). A C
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
  - Shifts by a run-time count: Julia checks the range (C does not); mask
    the count as C hardware does (`x << (n & 0x1f)`, `& 63` for 64-bit) where
    the original's count is in range (log2: 1.27x -> 1.13x).
  - bf16 (`nv_bfloat16`): store as `UInt16`, widen with
    `reinterpret(Float32, UInt32(x) << 16)`, narrow with round to nearest even.
  - A half stored into a `short` array (flame) converts through
    `__half::operator short()`: truncate to an integer and saturate.
  - When host and device code differ only in literal types, keep one code
    path with the literal type as a parameter.
  - 0-based index math becomes `idx + 1` at the array access; keep it close
    to the original so it can be compared line by line.
- **Same output.** Keep the timing line text and units identical so the regex
  in `subset.json` matches. Keep printf formats (`@printf`); `std::cout` of a
  float prints like `%g`. Keep the original's verdict words (`SUCCESS`,
  `Success`/`Fail(ure)`, `All tests passed`; the checker reads them as
  PASS/FAIL; lowercase `pass`/`fail` (crc64) and `Valid` show as `-`, say
  so in the note). Keep the
  original's output files (iso2dfd's snapshots) unless they are huge. A
  device-name line can print the JACC backend name instead (JACC exposes no
  device name); say so in the note.
- **Asserts.** The CMake Release build defines `NDEBUG`, so `assert()` is
  compiled out of the CUDA binary; the Makefile build keeps it. Port the
  asserts (`@assert`) as in the Makefile build and note any behaviour
  difference this causes against the CMake binary. Other macros that become
  empty under `NDEBUG` can change control flow (bicgstab: `if (verbose)
  PRINT_INFO(x)` then guards the next statement): treat it as a broken
  CMake reference and install a fixed build (see the toolchain rule).
- **All implementations.** If the CUDA binary selects among kernels by an
  argument, port each. If one cannot be expressed, exit 1 with a message on
  stderr naming it, and record it in the note.
- **CPU reference.** Port it serially in the original's loop and summation
  order; `Threads.@threads` only over independent outer iterations. The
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
- **Lockstep warp code without `__syncthreads`** (ddbp's racy in-warp
  scan): reproduce the lockstep result deterministically, in the same
  addition order, and say so in the note.
- **Build flags matter.** Follow the CUDA build's flags (the benchmark's
  `CMakeLists.txt` `COMPILE_OPTIONS`, and its `-D` defines where they differ
  from the Makefile's, e.g. dslash's PRECISION): `-use_fast_math` means
  `@fastmath` on the whole device functions (aobench: 2-3x without), but it
  changes only single-precision operations: leave FP64 code without it. Without it, fast
  intrinsics (`rsqrtf`, `__expf`) get `@fastmath` on that expression only.
  No `-fopenmp` means host `#pragma omp` loops run serially (winograd).
- **No stronger verdict than the original.** If the original prints no
  PASS/FAIL (only asserts, or a "max error" line), the port prints none
  either: abort with `exit(1)` where the original asserts. The checker then
  shows `jacc=-`, which is accepted: the status is `verified` once the port
  runs cleanly and its output lines match the original's (timing-only
  microbenchmarks such as dispatch, memcpy).
- **Checks that cannot fail** (NaN compares, a verdict printed
  unconditionally, e.g. chemv, tqs, entropy; comparisons where most values
  are Inf on both sides, multimaterial): port them as they are, check
  the port another way in a scratch script (e.g. one repetition, a correct
  reference), and say so in the note. Weak checks too: block/warp exchange
  checks that only test adjacency (verify the whole permutation), segment
  sums that are all equal (random run lengths), absolute tolerances above
  the typical value (softmax-online: 1e-4 vs ~2e-5; measure the relative
  error). The same holds for checks that
  compare two device kernels with each other (pnpoly, interleave): they
  cannot catch wrong inputs, so compare a printed checksum or count with
  the CUDA output. Likewise a kernel whose check runs on a buffer an
  earlier kernel already filled (relu impl2, f16max): clear the buffer
  before it in a scratch run. Likewise a check whose input is already the
  answer (amgmk's relax starts at its fixed point u = 1; sw4ck's printed
  error rounds to 0 %): run from another start, or compare the change the
  kernel makes with a patched scratch CUDA build.
- **Races between blocks that decide the result** (myocyte: two kernels
  write the same slots): try each ordering against CUDA's output, make the
  matching one deterministic, and say so in the note.
- **Launch-shape arguments** (block size, work-group size) that JACC cannot
  honour: keep the original's validation of them, otherwise ignore them, and
  say so in the note.
- **Data files.** Arguments with relative paths (`../data/...`,
  `../<name>-cuda/...`) resolve the same from `src/<name>-jacc/`. Files the
  program opens by a fixed name live in `src/<name>-omp/` or `-cuda/`: open
  them with `joinpath(@__DIR__, "..", "<name>-omp", file)`. Missing data comes
  from `dvc pull <path>.dvc`, then extracting the tarball it fetched (`tar xf`)
  in the same directory; data may sit in a sibling model's directory (e.g.
  `-sycl`). A Makefile `run` argument that is a bare filename in `-cuda`
  (henry, log2) or a subdirectory path (`data/x.raw`, affine) becomes
  `../<name>-cuda/<path>`, which resolves from both directories; report
  that form for `overrides.json`. Output files a run writes (affine's
  `result.raw`, che's `out/`) land in both `-jacc` and `-cuda`: delete them
  afterwards. Porters may do this outside their own directory (data only;
  never commit it). Data downloaded from a URL goes under
  `build/data/<name>/` (argument `../../build/data/<name>/<file>` resolves
  from both `-jacc` and `-cuda`) and is
  reported (datasets made by a sibling C++ generator, si: build it in
  scratch with stubs for unused headers and cxxopts/fmt from
  `build/cuda-sm80/_deps`; ask before anything over ~1 GB, stsg's 1.8 GB of GeoTIFFs;
  dwt2d's rgb.bmp came from the HPC-FAIR rodinia_3.1 mirror); do not write
  into other models' dirs. Outputs written next to
  tracked input data (dxtc2's `.dds`) must be restored with `git checkout`
  after runs.
- **The -omp version can be wrong** where -cuda is right (s3d indexes with
  the wrong loop variable, dxtc2 miscounts blocks): compare its indexing
  with -cuda and follow -cuda.
- **Bugs in the original that change results.** Replicate defined behaviour
  (e.g. hotspot3D picks the output buffer by the parity of the iteration
  count). For undefined behaviour (e.g. reading past a buffer, or nqueen's
  host search reading `vertice[-1]` on its last iteration), pick a
  defined equivalent (zero padding), keep the check self-consistent, and say
  so in the note. Exception: an overrun into another thread's live data
  (stsg's per-pixel scratch) is a race, not padding: follow the races rule
  (reproduce the ordering CUDA gives inside a warp, here two launches),
  which stayed much closer to CUDA (0.1% vs 3.5% of pixels differing).
- **Tier from keywords is often wrong**: read the CMake build too (ising's
  `#ifdef CURAND` and su3's `-DMILC_COMPLEX` turn the library off).
  Commented-out includes and calls (ans, tsne's cufftExec) and type-only
  uses (`thrust::tuple` as a return type, rotary) do not count: grep for
  live calls and check the CMake `LINK_LIBRARIES`.
- Julia's `break` inside `for i in a, j in b` leaves both loops; a C
  inner-loop `break` needs two nested `for` statements.
- Threads that all do identical work and race on identical writes (ans
  phase 2: 128 per block): one item per block. Blocks that read values a
  neighbour block rewrites in the same launch: snapshot them before the
  launch for a deterministic order, and say so.
- **Whole applications with one GPU stage** (diamond: the DIAMOND aligner
  with one masking kernel): port the input path that feeds the kernel, the
  kernel and its check; say on stderr and in the note what is not ported.
  That is `verified` when the check passes and the counts match CUDA. A
  printed result computed by a large host library after the GPU stage
  (kmc: libsvm's cross-validation %) needs that library's path ported; its
  `#ifdef DEBUG` trace behind `DEBUG=yes`, diffed against a `-DDEBUG`
  scratch CUDA build, is far stronger evidence than the one result line.
- **Generated code**: a large set of kernels may be generated from the C
  sources by a script; commit the script in `src/<name>-jacc/` next to the
  generated file. Julia rejects `f (x)`, strip the space. Convert C float
  literals (`-2.f`) before stripping struct fields like `.f`, or they turn
  into integers. Mixed Int32/Int64 expressions widen to Int64: write the
  literals as Int32 (`src/sw4ck-jacc` uses an `i32` literal type).
- **Not expressible in JACC**: mapped/pinned host memory (zerocopy),
  asynchronous copies (overlap), events, `__constant__` memory
  (cmembench), device attributes (clock rate, SM count, pitch alignment).
  An attribute that only sets a size or repetition count is not what is
  measured: fix it to this GPU's value, overridable by an environment
  variable (`SM_COUNT`, pointerchase; `CLOCK_RATE_KHZ`, concurrentKernels;
  pitch fixed at the 512 bytes `cudaMallocPitch` returns here), with a
  `shortcut:` comment. Port what is expressible, mark the benchmark `not-expressible`
  where the missing feature is what the benchmark measures, and say exactly
  what is missing in the note. A not-expressible port keeps the original's
  output labels so the regex matches, and says on stderr what it measures
  instead. `JACC.array`/`finalize` allocate from CUDA.jl's memory pool, not
  `cudaMalloc`/`cudaFree`: a benchmark that times allocation (mallocFree)
  measures the pool. A benchmark that measures launch overhead
  (dispatch, kernelLaunch) is expressible: `verified`, slow if > 2x.
- **Host threads launching** (openmp): one Julia task per host thread; each
  task gets its own CUDA.jl stream. Copy slices with `copyto!` into
  `JACC.array(T, n)`; `JACC.array(view(...))` is slow (1.48x).
- **Multiple GPUs**: `JACC.Async`/`JACC.Multi` give the device count
  (`JACC.Async.ndev()`) and per-device arrays and launches, but no peer
  access or kernels reading another device's memory (p2p: waive as CUDA
  does on one GPU, `not-expressible`).
- **Streams**: `JACC.create_stream()`, `stream = s` in launches,
  `JACC.synchronize(stream = s)`. A cross-stream event dependency becomes a
  host synchronize. `copyto!` ignores JACC streams (default stream,
  synchronous): synchronize the stream that wrote a buffer before copying
  it. `elapsed_ns`/`JACC.synchronize()` wait for the default stream only: a
  timed region with launches on created streams synchronizes each.
- **Collaborative CPU-GPU benchmarks** (Chai: pad, sc, ...) chain blocks
  with spinning global flags, which is not portable. Run the host part
  serially in task order and the device part out of place (gather, or an
  ordered tile-mask scan) from the per-rep host-to-device copy; note it.
- **Grid-stride loops** in the CUDA kernel become one work item per element
  (the port can then beat an oversized CUDA grid; that is fine), unless
  per-thread state carries along the loop (kiss's RNG): then keep one item
  per CUDA thread.
- **GEMM** (cuBLAS/oneMKL): `LinearAlgebra.mul!` (see Vendor libraries);
  it matched cuBLAS in mace. Only where no `mul!` form fits (many tiny
  batched GEMMs): a JACC kernel, 8x8 register block per item, about 50% of
  cuBLAS.
- **Julia pitfalls.**
  - `JACC.zeros(T, n)` needs `zero(T)`: for tuple element types (half2) use
    `reinterpret(T, JACC.zeros(UInt8, n * sizeof(T)))`.
  - `parallel_for` with `range = 0` throws: guard launches whose size can be
    zero.
  - `String(bytes)` takes over the byte vector (leaves it empty).
  - A user constructor with the default constructor's signature replaces it
    (calling it inside recurses): use an inner constructor with `new`.
  - `reinterpret(T, a)` makes a new wrapper each call: never test buffer
    identity with `===` against it; track ping-pong swaps with a flag.
  - `copyto!(dev, off, reinterpret(...), off, n)` falls back to scalar
    indexing; `collect` the reinterpreted host array first.
  - A variable captured by a closure and reassigned becomes a `Core.Box`.
    Inside a kernel (`ntuple(...) do`, comprehensions) it fails to compile
    ("unsupported dynamic function invocation", `reduce_empty`):
    use a differently named local or a helper function. In a timed closure
    (`a, b = b, a` inside `elapsed_ns() do`) every launch dispatches
    dynamically (~100 us, laplace3d): swap locals declared inside the
    closure. A result assigned inside `elapsed_ns() do` is boxed too and
    slows host code after it (nonzero's check loop ran >10 min): store it
    in a `Ref`. Threaded host loops (`Threads.@threads`) that capture
    reassigned offsets box them too (megablocks' reference: 13 min, then
    a GC segfault): move the body into a function taking the offsets.
  - A helper closure defined inside a kernel body may not be inlined
    (tonemapping: a real call, 2.3x): make it a top-level `@inline`
    function.
- **Timing.** Run each kernel once before timing (JIT warm-up), launch with
  `sync = false` inside the timed loop and time with `elapsed_ns(() -> ...)`,
  which synchronizes before and after.
  - If the kernel updates data in place and the result depends on the number
    of launches, warm up on a scratch copy.
  - If the original already has an untimed warm-up iteration, use that one.
    If its warm-up runs are timed and then skipped (dispatch), keep them and
    add one untimed JIT launch before.
  - Fill every input of a warm-up launch with real data: an `undef` host
    array copied to the device gives garbage indices that write out of
    bounds only sometimes (tqs).
  - `JACC.zeros` adds a memset that `cudaMalloc` does not: inside a timed
    region with allocation, use `similar`/uninitialised arrays where the
    original does not zero them.
  - If the timed region includes allocation and transfers ("device time" of a
    whole call), warm up with a small call (pass sizes as arguments, not
    constants, so the small call compiles the same kernels), then time the
    full call. Release device arrays inside it with `finalize(a)`.
  - If the original times a region inside each iteration with host work in
    between, sum `elapsed_ns` over the iterations. `elapsed_ns` compiles
    once per closure type: bind the timed work to a named local closure
    and call `elapsed_ns(work)` once untimed (warming up the kernel alone
    left 3 ms of compilation in scatterThrust's first timed call).
  - If the original's timer does not synchronize after the work (ring: a
    device-to-device `cudaMemcpy` returns before the copy ends, so CUDA
    times the enqueue), copy its synchronization, not `elapsed_ns`
    (63x otherwise); confirm with nsys.
  - Host `@printf` inside a timed region: format once during the warm-up
    too, or its compilation lands in the first timed call. For file output
    put the write in a function and call it once on a `tempname()` file
    during the warm-up (`devnull` does not compile the `IOStream` methods;
    easyWave lost 190 ms).
  - Device to host: `copyto!(host, off, dev, off, n)` avoids the temporary
    of `Array(dev)`.
  - If the regex is a whole-program wall clock, JIT-warm up before the clock
    starts and say so in the note.
  - If the original's timed loop includes the first (cold) launch, still
    warm up untimed (JIT compilation would dominate) and say so in the note.
    If CUDA's first timed region also includes context creation (md5hash:
    ~250 ms; any timed region with the first `cudaMalloc`, easyWave
    ~90 ms; cuBLAS lazy loading in the first timed GEMM, pcc), the ratio
    favours the port; say so. If the first Makefile arguments are so
    small that lazy loading dominates (shampoo 0.17x), record a larger run.

## Performance notes (RTX 3060, JACC 1.5.1)

Time-box tuning: when a port is > 2x, try the notes below and at most about
three experiments, then record the ratio and the suspected cause.

**Measuring.** ncu works here, but its default `--clock-control base`
locks the SM clock (~1.33 GHz) with memory at full speed, which hides
latency-bound gaps (hmm 1.02x there, 1.5x at boost): use
`--clock-control none --cache-control none --launch-skip 50
--launch-count 1`. The GPU switches clock states (about 2x on this machine),
and with several porters on it the checker's ratio swings 2-3x, sometimes
far more (bfs: 17x). Before
calling a port slow, rerun the checker, or compare kernel times only:
`nsys profile --trace=cuda --force-overwrite=true -o <scratch>/x <cmd>`
then `nsys stats -r cuda_gpu_kern_sum --force-export=true
<scratch>/x.nsys-rep` for both binaries (`--force-export` belongs to
`nsys stats`, `--force-overwrite` to `nsys profile`). To inspect generated
code, in a scratch script (not in `main.jl`) add `using CUDA` and wrap a
launch in `CUDA.@device_code_ptx` (or `@device_code_llvm`), or dump all
kernels with `CUDA.@device_code dir="..." main(ARGS)` (it writes `.asm`
files; `include` the port by absolute path and pass it its own
arguments, not the script's `ARGS`; strip the port's trailing
`main(ARGS)` line, e.g. `include_string` of the edited source). `.local`
in the PTX means spills to local memory; `call` means a helper was not
inlined. Large unrolled `@nexprs` nests can spill in ptxas without any
`.local` in the PTX (ludb: 255 registers, 10 KB stack): run `ptxas -v`
on the dumped `.asm`. On a shared GPU short-kernel wall times reflect
switching between processes: check `nvidia-smi --query-compute-apps`
and compare nsys kernel times.

### Launch configuration

- **Always pass `shmem_size = 0`** (unless the kernel uses `JACC.shared`).
  JACC 1.5.1's default (`shmem_size = -1`) launches every CUDA kernel with
  the maximum dynamic shared memory per block (48 KB here), which caps the
  blocks per SM and shrinks L1. cbsfil (16-thread blocks): 4.8x -> 0.85x;
  matrix-rotate: 1.75x -> 1.02x; perplexity: 2.4x -> 1.36x.
- Few, long-running work items (e.g. `n/2` items each looping over a row),
  or small launches (ga: 1024-item batches, 2.95x -> 1.3x):
  JACC's default block is the maximum threads per block, which can leave
  most SMs idle. Pass the original's block size
  (`threads = 256, shmem_size = 0`) and make sure it also gives the
  original block count, or the items pack onto a few SMs (asta 2.3x). In a
  tier-B rewrite with no original block shape, pick `threads` so the
  launch has about 2x the SM count in blocks (bgmv 8.5 -> 5.4 us).
- Launch arguments read from a `Dict{Symbol,Any}` of options, or a
  Union-typed argument (`cond ? reinterpret(V, a) : a`), dispatch
  dynamically (+4 us per launch): bind typed locals first.
- Launch overhead: `JACC.parallel_for` (JACC 1.5.1) is not specialized on
  `f` or the arguments, so each launch dispatches dynamically and allocates:
  3.5-6.3 us per launch vs 1.9 us in CUDA C (CUDA.jl itself matches CUDA C).
  Launch-bound benchmarks (overlay, bspline-vgh, pointwise, inversek2j:
  100000 launches of a 2.7 us kernel, kernel time 1.04x, wall 1.9x) are 1.3-2.2x
  slower for this reason; keep the original's argument layout (do not pack
  arguments into a tuple to work around it) and cite this in the note.
  Exception: more than about 32 launch arguments fail to compile
  (`jl_f__apply_iterate`, wsm5's 34): pack the scalars into one tuple.

### Indexing and arithmetic

- Use a 1D `range` and compute indices with `Int32`
  (`divrem((i - 1) % Int32, W)`). `Int` (64-bit) division and JACC's N-D
  ranges (`range = (W, H)`) cost ~1.4-2x on index-heavy kernels.
- Int32 `÷`, `%`, `divrem` check for zero and overflow; in a hot kernel that
  cost 1.35x (mask). Where the divisor is known nonzero, use
  `Core.Intrinsics.sdiv_int`/`srem_int` (`udiv_int`/`urem_int` unsigned),
  which have C semantics. A run-time divisor inside a ~128-trip per-item
  loop still cost a tiny launch 9 us (moe-align): use a power-of-two mask
  where the original's values allow it (assert it on the host).
- An Int64 accumulator in a loop with an Int32 counter can make LLVM widen
  the counter (64-bit `mul.hi` for `%`/`÷` by constants, 2x slower):
  accumulate Int32 partials in chunks, or check the PTX.
- nvcc contracts `a * b + c` into FMA by default, and so does device code
  here: CUDA.jl sets `-nvptx-fma-level=1` and GPUCompiler compiles with
  `fma_contraction=true` (checked: a plain `a[i] * b[i] + c[i]` kernel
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
  contraction bit for bit, read the order from `cuobjdump -sass` (it does
  not always contract left to right).
- `@fastmath` rewrites local variables named like Base functions (`inv`,
  `angle`) into `*_fast` calls ("unsupported call"): rename them. Float32
  `hypot` computes in Float64 (slow on consumer GPUs).
- `@eval` loops that generate a kernel per constant must interpolate every
  use of the loop variable (a bare name is a non-const global:
  InvalidIRError).
- `@fastmath` is lexical: it does not reach into a helper shared with the
  reference. Pass the fast function (`Base.FastMath.exp_fast`) as an
  argument to the shared helper instead, or, when a whole function is
  fast-math (`-use_fast_math`), keep its body in a `quote` and `@eval` it
  twice: as a plain function and wrapped in `@fastmath begin ... end`
  (svd3x3). Inside `@fastmath`, `isnan` becomes `isnan_fast` and is always
  false: NaN-handling helpers (`fmaxf` clones) change silently.

### Registers, inlining and unrolling

- Mark kernel functions `@inline`, large ones too: a non-inlined kernel body
  is compiled as a real call with its arguments in local memory (extend2).
  Small helpers that return large tuples must be `@inline` too (clink).
  Exception: a large `if`/switch chain of libdevice math (flame's
  variations) inlined everywhere doubled register use; a `@noinline` helper
  taking scalars (not device arrays) was 2x faster. A run-time index into a
  tuple argument, or a device array passed to a `@noinline` function,
  copies every launch argument to local memory (flame 3x): select with
  constant indices (`@nexprs` + `ifelse`) and load array values first.
  `ptxas -v` rejects CUDA.jl's dumped `.asm` (`.version 9.5`): edit the
  version line to 9.1.
- Prefer `Base.Cartesian.@nexprs`/`@ntuple` (index runs 1..N, not C's
  0..N-1) over `ntuple(Val(N)) do`
  blocks, recursive `Val` helpers, and loops that index a tuple with the
  loop variable (`for k in 1:9 ... t[k]`): those can stay real calls or
  spill to local memory (dct8x8 3.2x, f16sp 3x, epistasis 1.5x, pointwise
  8x). Write fixed reduction trees out level by level with `@nexprs`.
  `@nexprs` subscripts must be arithmetic (`v_{j+1}`, not
  `v_{max(j-1,1)}`); pad with extra scalars (`v_0`, `v_{W+1}`) instead.
- Do not unroll loops by hand just to match nvcc's PTX: it made perplexity
  slower. Exceptions: a short fixed-trip loop over constants, which nvcc
  unrolls and constant-folds (inversek2j: 28x until written out with
  constant indices), and a load-latency-bound inner loop with a constant
  trip count, which can gain from a 4x `@nexprs` unroll (meanshift 1.8x;
  measure kernel time before keeping it; nvcc also unrolls run-time trip
  counts 4x, extrema 1.4x; hmm's latency-bound row scan with 8 warps/SM
  needed nvcc's 16x: LLVM's 2x and a hand 8x stayed 1.5x, 16x `@nexprs`
  loads-first reached 1.0x: count the loads per iteration in
  `cuobjdump -sass`), and a constant-trip loop of
  uniform loads with a carried value (pnpoly: 4x `@nexprs`, previous vertex
  kept in registers, `ifelse` instead of a branch, 1.5x).
- Setup that depends only on literals (affine's sin/cos and divisions of
  constants): nvcc folds it at compile time, Julia only partly. Compute it
  once into a module-level `const` with the same function the reference
  uses (affine: 2x).
- A loop that nvcc recognises as one instruction (popcount's pc3
  clear-lowest-bit loop becomes `POPC`) stays a loop in Julia: keep it as
  written, since the benchmark measures that code, and note the gap (2.4x).
- Writing a tuple element at a run-time index rebuilds the whole tuple
  (bonds: 1.48x); compute the values first and build the tuple once. Global
  `const` tuples as lookup tables are fine. `Base.setindex(t, v, i)` with a
  run-time `i` does not compile in kernels; use
  `ntuple(j -> j == i ? v : t[j], Val(N))`. A per-thread C array filled
  until an early exit and then summed backwards (fresnel's `term[36]`):
  `@nexprs` scalars plus a guarded reverse sum keeps the order (recomputing
  the terms was 1.8x). NamedTuples of arrays work as
  kernel arguments (C structs of pointers).
- Per-thread C arrays: `@nexprs` scalars when small and fixed (`float L[80]`
  is not); otherwise a global scratch array interleaved by work item
  (libor), in batches of blocks (an offset argument per launch) if it
  does not fit (fsm's KB-size
  `state[]`). Use 32-bit elements there even for C `char` (nqueen: Int8 2x
  slower); a run-time indexed board packed in a `UInt128` was 5.6x slower.
- With several independent dependency chains per work item, put the stores
  after all the chains (no branches in between) so the compiler can
  interleave them (binomial 1.6x). An item that does the work of several
  CUDA threads should interleave their loads in one loop, not run them one
  after another (f16sp 1.3x).

### Memory access

- nvcc keeps values read through `__restrict__` pointers in registers across
  loop iterations; Julia cannot rule out aliasing. Load into locals once and
  store at the end (adam: 1.61x -> 1.02x).
- nvcc's read-only cache loads (`ld.global.nc`) for `const __restrict__`
  inputs cannot be expressed; expect up to ~1.2x on uncoalesced loops.
- CUDA vector loads (`float4`, `int4`):
  `reinterpret(NTuple{4, VecElement{Float32}}, view(a, 1:4 * (n ÷ 4)))`
  gives vectorized loads with JACC/CUDA.jl; keep the original's tail loop.
- Arrays of a small isbits struct give one wide load per element; separate
  interleaved arrays gave two narrow loads and were 2x slower (extend2).
  `CuDeviceArray` indexing assumes alignment to the element size, so it
  merges the fields of a packed struct into wide accesses; where access
  width is what is measured (aligned-types), load and store with
  `unsafe_load(pointer(a), i, Val(Base.datatype_alignment(T)))`.
- Kernels that reuse data through cache in 2D tiles (GEMM-like loops, and
  plain stencils: sobel 1.54x -> 1.19x): map
  the 1D index so that each run of 256 consecutive work items covers the
  original block's 2D tile; row-by-row items were 1.7x slower in minkowski.
- Originals whose threads march along z through a shared tile (laplace3d,
  fdtd3d): one work item per (x, y, chunk of 8-16 planes), z neighbours in
  registers, in-plane neighbours from global memory. This matched or beat
  CUDA.
- Cooperative tree/level algorithms (PCR, CR): fuse k levels per launch in
  registers, recomputing the neighbour cone with a `Val`-recursive helper;
  cost grows as 3^k, k = 2 was best (tridiagonal).

## Vendor libraries (tier D)

`JACC.array` returns the backend's own array type (`CuArray`, `ROCArray`,
`Array`), so generic Julia calls on it reach the vendor library of each
backend. Prefer them to hand-written kernels where the original calls a
library, and confirm with nsys which kernel ran (vendor names like
`ampere_sgemm_*`, `dot_kernel`, `csrmv`, `vector_fft`; a Julia-named
`gpu_*` kernel means the generic fallback). Say in the note which library
call maps to which Julia call, and that other backends are untested.

- **cuBLAS** via `using LinearAlgebra`: `mul!` (gemm, gemv; gemmEx for
  Float16 into Float32, Int8 into Int32 only when m, n, k are multiples of
  4, else a slow fallback), `dot` (Float16 uses cublasDotEx with FP32
  compute; Float16 x Float16 into Float16 uses FP16 compute, so for FP32
  compute with half output `mul!` into Float32 and convert), `axpy!`,
  `axpby!`, `rmul!` (also on strided views: cuBLAS `*_ref` kernels, ~5.6 us
  a call, about a JACC launch), `transpose!` (geam); `I?amax` as
  `findmax(abs, x)` (GPUArrays, not cuBLAS); Scopy as `copyto!` (a D2D
  memcpy, or a GPUArrays kernel for strided views); trsm as
  `ldiv!(UnitLowerTriangular(view(dA, ...)), view(dB, ...))`, and `mul!`
  on padded-ld views reaches gemm directly (hpl). `mul!(C, transpose(X), X)` with
  the same object twice takes the XᵀX path plus a copytri kernel: pass
  two distinct reshape wrappers of the memory. CUDA.jl's handle sets
  DISALLOW_REDUCED_PRECISION_REDUCTION, which disables split-K for
  fp16/bf16 output on small-output, large-k GEMMs (muon ~1.3x on that
  GEMM; cannot be changed without `using CUDA`). Map a
  column-major cublas call literally:
  `reshape(view(buf, 1:r*c), r, c)` per operand (a contiguous view stays a
  device array), `transpose(...)` for op T, `mul!(C, A, B, α, β)`.
  Float32/Float64 `norm` is GPUArrays' generic reduction, not nrm2.
  `dot`, `sum`, `mapreduce` return host scalars and synchronize: against a
  CUDA loop in device pointer mode (blas-dot) say so in the note. Each
  `mul!`/`dot` call also allocates and copies α and β (~8 us), which
  decides the ratio of small GEMMs (blas-gemm 79x91x83: 13 vs 4 us).
  `transpose!(C, A)` needs two non-aliasing matrices of one element type.
- **cuSOLVER**: `lu!` (getrf), `qr!` (geqrf), `cholesky!(Hermitian(A))`
  (potrf; `check=false` for an unchecked potrf without a devInfo sync;
  small n shows as `getrf_wo_pivot` in nsys; CUDA.jl throws only on
  info < 0, so a positive info, no convergence or not positive definite,
  is silent and an original's `info != 0` check cannot be ported: say
  so), `eigen(Symmetric(A))`/
  `LAPACK.syevd!`; cusolverDn?gesvd is `LAPACK.gesvd!(jobu, jobvt, A)`
  (`svd!` defaults to gesvdj, Jacobi, tgvnn). No batched forms: per-matrix calls on tiny
  matrices are ~8x slower (launches, host syncs); one JACC item per matrix
  matched cuBLAS (gels: Householder QR in a kernel) for tiny matrices; at
  48x48 x 10000 (ludb) it needed an interleaved layout (vectorized 32-byte
  transposes) and multi-column Crout, and stayed 2x; at 707 x 128x128
  (vdi, 0.9x) panel Cholesky in separate diagonal/panel/trailing launches,
  a column-per-item triangular inverse with row tiles, and register-tiled
  GEMMs (a per-matrix vendor loop was 24x slower).
- **cuDNN convolution**: im2col JACC kernel + `mul!` costs ~2x against
  cuDNN's Winograd for 3x3 FP32 (heun); NNlib is not available. A
  single-channel conv (N=C=K=1, stencil-tc) is a plain stencil: a direct
  JACC kernel (cudnnFind picks Winograd, FFT, implicit GEMM or GEMV).
- **No vendor equivalent** (generic portable kernels, AcceleratedKernels):
  `sort!` (AcceleratedKernels picks radix sort for long bit-type arrays
  with the default order, bitonic for short ones: 4-5x CUB, radixsort2),
  `sortperm!` (always merge sort: ~11x CUB radix at 10M Int32 keys, 26 vs
  2.4 ms; remap). sort_by_key is `sortperm!` + gathers (random gathers are
  costly and need ~2.5x thrust's memory: radixsort2's 512M pairs do not
  fit in 12 GB). Sort-bound ports are >= 2x. Segmented sorts (cuSPARSE
  csrsort): one item per short segment with insertion sort beat cuSPARSE;
  `sortperm!` on a composite key for long ones (spsort).
  `accumulate!` (scan), `findall`, `count`, `unique`, `findmin`/`findmax`
  (ties to the lowest index, like thrust/std; thrust::minmax_element
  returns the last maximum). If the benchmark measures thrust/cub itself,
  say the port measures the generic kernel. CUB/thrust are header-only
  templates with no library to call; GPUArrays' sort/scan/findall run
  AcceleratedKernels, which `import AcceleratedKernels as AK` also
  exposes directly (portable across JACC's GPU backends): `AK.select!(dst,
  src, [k]; dims, rev)` (RadixSelect, 8-bit MSD passes with candidate
  compaction) finds per-slice k-th values far faster than hand-written
  4-bit passes (topk: select! 0.4 ms vs 5.3 ms whole call at 3072x3072),
  and `alg = AK.RadixSort(...)` etc. tune `sort!`. Writing a dense
  selection (k >= len/8) through a coalesced Bool mask + `findall` beat
  lane-strided scattered writes 2-3x; for sparse selections the direct
  writes won (topk).
- **`mapreduce`** (`gpu_mapreduce_1d_kernel`) matched cub::DeviceReduce's
  error rate in f16sp. Only ops GPUArrays knows to commute (`+ * min max
  & | xor`, extrema/findmin internals) take this fast path; a custom op
  (tuple with index, struct combine) takes `gpu_ordered_kernel`, 2.7x
  slower. Pack value and index into one orderable integer key and use
  min/max (minmax). For an expensive custom combine (kurtosis), a JACC
  kernel folding strided chunks per item on cub's grid, then `mapreduce`
  over the partials, was as fast as cub and more accurate. `mapreduce`
  with `init` also combines `init` with `init`: guard the op for the
  neutral element (kurtosis: count 0 gave 0/0). Prefer `mapreduce` to
  `JACC.parallel_reduce` for a one-shot reduction replacing a library
  call (174 vs 17 us at 1e6), whose default `init` is Float64 and which
  returns a 1-element array for tuple inits. `mapreduce(f, op, A, B;
  init)` takes several arrays (thrust::inner_product over shifted views,
  wordcount). `sum` of Int32 widens to Int64: `reduce(+, a)` where C
  relies on int wraparound. `reduce`/`accumulate!`/`norm` take other kernel paths
  at small sizes: JIT-warm up at full size (nosync: 860 ms left in the
  timed loop). `findfirst` is an ordered mapreduce (~120 us) and is
  ambiguous for Int8/UInt8 (Base memchr): for many small searches use a
  JACC kernel with an atomic min (mtf, 5x). `maximum!(abs, r, A)` and
  other `mapreducedim` calls replace row/column block reductions (oziMMU).
  `sortperm(view(keys, 1:len))` works on views and is stable (sa). cub
  device-wide primitives with no generic call (RunLengthEncode): a few
  consecutive items per work item; a 32-item bitmask tile per item was
  L1-transaction-bound (rle).
- The progress table's heuristic puts every cub user in D; a benchmark
  whose only "library" is a cub block or warp primitive (BlockReduce,
  WarpReduce, cg::reduce) is B or C. cuBLASLt epilogues (BIAS, RELU,
  GELU_BIAS) become `mul!` + a JACC epilogue kernel, not fused (~2 us per
  GEMM; mlp, qkv). Warm `mul!` on strided views up at a padded
  (non-contiguous) size (sparkler: 1 s compiled in the first timed GEMM).
- Trivial thrust/cub uses (`transform`, `scatter`, block primitives like
  BlockAdjacentDifference, local copies of cub-style exchange code with no
  library linked) become plain JACC kernels: tier A, no nsys vendor check.
  An in-place cub block primitive (load tile, then store) races as
  independent items: use a scratch output (adjacent).
- cub block scan/load/store/reduce/histogram users are B or C, not D.
  BlockScan over a linear recurrence (ssm): segment aggregates, a serial
  scan of the aggregates, then recompute from each segment's incoming
  state. A block histogram with many items per bin and few rows (topk):
  per-lane register counters and one atomic per nonzero bin beat
  partials + fold 3x.
- `cub::BlockReduce`/ArgMax: tier B, lanes write strided partials, then a
  fold launch (softmax-jacc impl 1 pattern; scel, quantVLLM, moe). Each item
  re-folding its row's partials only works for ~32 lanes; with block-size
  lanes (up to 1024) use a separate fold launch (softmax-online). With
  atomics instead of a fold, choose lanes per output from the output count:
  128 lanes on 8192 outputs contended (4.7x), few lanes on 16 outputs were
  latency-bound (bgmv). If the
  block's result updates per-block state its own items read earlier
  (adamw's scales), write it to a ping-pong copy.
- Segmented reduce / `reduce_by_key`: one item per contiguous chunk (about
  a 32-byte sector, adjacent lanes sharing lines), binary search over the
  offsets for the first segment, fold, atomics for segments crossing
  chunks (beat cub on skewed segments, segment-reduce2). Adjacent chunks on
  one long run serialise atomics: interleave chunk groups (segment-reduce).
- `std::async`/host threads become `Threads.@spawn`, which runs on its own
  CUDA.jl task-local stream: synchronize before handing a device array
  written on another task.
- **cuFFT** via `using AbstractFFTs`: `fft`, `plan_fft!`, `plan_rfft` etc.
  on JACC arrays (CPU would need FFTW, not installed). `cufftPlanMany`
  with `inembed = NULL` ignores istride/idist (contiguous batches, tgvnn).
  An out-of-place plan applied as `mul!(y, p, x)` with `y === x` throws:
  use `plan_fft!` for in-place transforms.
- **cuSPARSE** via `using SparseArrays, Adapt`: build a `SparseMatrixCSC`
  on the host, `adapt(Base.typename(typeof(x)).wrapper, S)` with `x` any
  JACC array gives the backend's CSC matrix; `mul!(y, dS, v)` runs SpMV.
  CSR operands: store the transpose as CSC and use `transpose(dS)`
  (csrmv kernel, spmv); row-major dense x sparse SpMM is `mul!(Ct, Bt, dS)`
  (spgemm, which is really SpMM). Indices become Int32 whatever the input.
  Dense to sparse: `sparse(dAt)` (cusparseDenseToSparse, but it redoes the
  analysis every call, ~2x a convert-only loop, spd2s). CSR to CSC:
  `copy(transpose(dS))` (csr2cscEx2, allocates; spgeam). Sparse to
  dense: `W(dS)` with `W` the array type (cusparseSparseToDense, allocates;
  `copyto!(D, dS)` falls back to scalar indexing). Per-column counts:
  `count!(pred, r, A)`. No generic call (hand-written kernels; say the port
  no longer measures cuSPARSE, or `todo` if too large): COO (no COO type:
  groups of 32 items take lane-strided tiles and add row runs with
  atomics; contiguous chunks per item were 4-8x slower), sparse-vector
  `axpby!` (scalar indexing), ILU, sparse triangular solves, SpGEMM
  (spmm: one item per row merging a sorted list, dense accumulator for
  long rows). Triangular solves and ILU: with few levels (spsm, 37) one
  launch per level beat cuSPARSE; with many (bicgstab, 1363) launches cost
  3x, so a sync-free persistent kernel (about SMs x 128 items, rows in
  level order from an atomic ticket, per-row epoch flags read
  `:acquire`/written `:release`, one flat loop consuming only ready
  entries, dependencies walked in the order they become ready; see the
  spin-wait rule and run memcheck by hand while the args are not yet in
  overrides). SuiteSparse matrices: `sparse.tamu.edu/MM/<group>/<name>.tar.gz`
  into `build/data/<name>/`.
  Check with nsys whether the library skips work the call implies
  (Axpby skips the scale when beta == 1) before porting it literally.
  Several sp* benchmarks share `spd2s-cuda/utils.h`'s generator
  (`rand() % i` shuffle, `drand48`): copy it from `src/spaxpby-jacc`. Only
  spaxpby/spd2s's header calls `srand48(123)`; spgemm, spgeam and
  sddmm-batch never seed drand48, so do not call `srand48` there (spgeam's
  CMake uses `../spgeam-sycl/utils.h`: read the CMake build).
- **Batched or grouped GEMM**: a loop of `mul!` over views only when the
  matrices are large (launch count); grouped GEMM with small m but large
  k, n (MoE, blas-groupgemm) qualifies: cuBLAS's grouped call launches one
  kernel per group too. Count the calls: each `mul!` costs ~17 us of host
  time (BF16 ~27 us), so 128 x 256x256 per step was host-bound (3.4 vs
  0.23 ms) and a register-tiled JACC kernel won (trimul). Many tiny ones
  need a JACC kernel (blas-gemmBatched: one item per batch and row).
- **BF16**: `UInt16` storage with own rounding helpers (see the bf16 rule).
  For GEMMs reinterpret the arrays as `Core.BFloat16`: `mul!` reaches
  cublasGemmEx with COMPUTE_32F (gemmEx, megablocks, muon). Its arithmetic
  comes from BFloat16s, which only CUDA.jl loads: CUDA-only, say so.
  FP8/FP4/MX formats, TF32 math modes, tensor cores (WMMA, wgmma), NCCL:
  `not-expressible`; such a port's line times an emulation of the same
  decomposition (scalar FMAs), and the regex takes the comparable plain
  line (stencil-tc's baseline). Check that the CUDA code really selects the mode:
  blas-gemmEx's compute-type switch has no `break`, so every FP32 row runs
  COMPUTE_32F.
- **cuRAND streams**: reproduce the generator in Julia (Philox4x32-10,
  XORWOW with its skip-ahead) when results must match; otherwise a
  self-contained check with Julia RNG and say so. `Random.rand!` on a
  device array is XORWOW with an unspecified layout. Bit-exact Philox
  reference: `src/dropout-jacc` (curand_init's offset becomes
  `STATE = offset & 3` plus a counter skip and shifts curand4's output
  words; skipahead_sequence increments only ctr.z/ctr.w;
  `_curand_uniform` is contracted into an FMA by nvcc). Bit-exact XORWOW
  reference: `src/gibbs-jacc` (curand_init's subsequence skip-ahead as
  2^67-step powers of the 160x160 GF(2) step matrix by repeated squaring
  on the host; Box-Muller returns the sine first and caches the cosine,
  accurate logf/sqrtf, `__sincosf` as `@fastmath sin/cos`). The device API
  is header-only, but keep such benchmarks in D.
- When the library is what the benchmark measures (blas-gemm, sort), the
  ratio compares the vendor library via the Julia wrapper (or the generic
  kernel): say so in the note.

## Atomics, reductions and shared memory (tier B)

- **Shared memory.** Block shared memory + `__syncthreads` tiling and warp
  shuffles: keep `main.jl` portable and restructure without block
  cooperation: partial results per work item + `JACC.@atomic` (stddev),
  extra launches with small global scratch arrays (softmax impl 1), or
  temporal blocking in registers across K steps per launch. Read from
  global memory and keep consecutive work items on consecutive addresses
  (coalescing). Avoid `JACC.shared`: it is not inlined in JACC 1.5.1 and was
  up to ~7x slower than the portable code even with `shmem_size` set; if
  you use it, record the gap in the note.
- `__shared__` arrays that are only private per-thread scratch are not
  really tier B: keep them in registers (`@nexprs` scalars, or bit-packed
  bins in a `UInt128`).
- `JACC.@atomic` is Atomix's `@atomic`. `a[i] += x` returns the **new**
  value. The 3-argument form `JACC.@atomic a[i] f x` accepts any op and
  returns `old => new`: use it for fetch-old and for compare-and-swap (a
  callable struct op that returns `new` when `old == cmp`, else `old`).
  `@atomicreplace`/`@atomicswap` are not reachable through JACC.
- Native: `+ - & | xor` and integer `max`/`min` (Float32/Float16 add too).
  Everything else (Float32 max/min, custom ops, exchange) is a CAS loop.
  Default ordering is seq_cst (`fence.sc.gpu`); CUDA's `atomicAdd` etc. are
  relaxed, so port them as `JACC.@atomic :monotonic ...` (seq_cst cost 2.5x
  in asmooth). Atomics need a whole array element (interleave struct fields
  into a flat array).
- A CUDA CAS loop that applies a function: give that function as the op of
  the 3-argument `@atomic` (Atomix runs the CAS-retry loop itself); a
  CompareSwap op inside an explicit loop nests two loops (atomicCAS 2.3x).
- Float atomic max: read first and skip when not larger (as CUDA codes do),
  then `@atomic max`. Native and fastest: Int32 atomic min/max on the
  order-preserving key `b >= 0 ? b : b ⊻ typemax(Int32)` of the bit pattern
  `b` (any sign).
- nvcc merges same-address `atomicAdd`s within a warp into one; Julia does
  not, so 32 consecutive items adding to one address serialise. Arrange the
  work so consecutive items add to different addresses (all-pairs-distance:
  5x -> 0.83x), or reduce in registers first and add once.
- Grid-split atomic kernels turned into one item per output: few outputs
  with long sums are slow (mnist 105 vs 17 us); sum chunks in registers and
  add atomically, consecutive items on different addresses.
- Shuffle reductions turned into per-item atomics on sparse data (cutoffs):
  skip the atomic when nothing was accumulated (nbnxm 1.95x -> 0.9x).
- Float16 atomic add serialises badly under heavy contention (100x; at
  128-way contention per address it was 1.2x, lut-gemm); accumulate in
  Float32 where the original's result allows it, and note it.
- `JACC.parallel_reduce` allocates, synchronises and copies to the host
  (~150 us per call): never inside timed loops. A block reduction becomes
  one launch where each item adds its partial atomically and the last item
  (atomic counter) finalises, or partials to scratch plus a second launch.
  The summation order changes, so this is only allowed when the check is a
  tolerance.
- If a check is a tolerance against a serial CPU sum and sits near its
  limit (ccsd-trpdrv), make the GPU reduction at least as accurate as the
  original's (several atomic bins rather than one accumulator).
- Expected values the original computes in C `int` may overflow: compute
  them in wrapping `Int32` like the device counter.
- Stream compaction (count, reserve, write): give each item a 32-element
  tile bit mask and place it with `count_ones` of the earlier bits; per-item
  chunks with scattered writes were 7x slower (filter). Plain streaming
  reads with 64 contiguous elements per item thrash L1 (17 GB/s, sort):
  read a tile with uniform loads shared by the tile's items.
- A serial replay of a block's min/argmin tree (strict `<`, pairs
  (i, i+d), d halving) breaks ties by bit-reversed index, not lowest index;
  visit items in bit-reversed order to match (dxtc2).
- A benchmark that measures the vote instructions themselves (vote) is
  `not-expressible`; a lane-only predicate gets hoisted out of its repeat
  loop, so the timing means nothing.
- Warp votes (`__all_sync`/`__any_sync`) that steer a traversal: each item
  evaluates the vote over its warp's 32 inputs, keeping traversals converged
  and results identical (a per-item test diverged, 4x).
- Warp aggregation (`__match_any_sync` + leader + `popc`): each item can
  evaluate its warp's 32 addresses, but that is compute-bound when an address
  costs a division; when the address is an affine/modular function of the
  lane, leader and count have closed forms (atomicAggregate). Say which.
- Atomic loads and stores: `JACC.@atomic :acquire a[i]` (load) and
  `JACC.@atomic :release a[i] = v` (store).
- Spin-waits between work items (persistent-thread kernels, "wait until the
  producer is done", locks): take the work index from an atomic ticket
  counter in dependency order, so no dispatch order can deadlock. A lane
  spinning on a wave-mate also needs the loop to end at a point where the
  whole wave meets: leave the spin loop only through its condition on a
  runtime value (next ticket, next index `i += nitems`), as the CUDA
  grid-stride loops do; never `return`, `break` or a constant `done` flag
  from inside (LLVM threads those straight to the exit), and do the work
  inside the loop, not after it. Otherwise it hangs on AMD (no independent
  thread scheduling) and under compute-sanitizer, although it passes on
  NVIDIA (bh).
