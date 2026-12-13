# Checking: the checker and the reference binary

Read when `tools/check_jacc.py` or the CUDA reference binary does not
behave: missing or broken binaries, `time=None`, argument and regex
overrides, out-of-memory, long or crashing runs.

- [Running](#running)
- [The reference binary](#the-reference-binary)
- [Arguments and regex](#arguments-and-regex)
- [GPU memory and sizes](#gpu-memory-and-sizes)

## Running

The checker runs the port first, then CUDA: where both write the same
fixed output path (cm's Results/), compare outputs from separate runs.
Large benchmarks run for minutes with no output: run the
checker with `run_in_background` and wait for its completion notice (a
foreground command is moved to the background after ~2 min and then loses
piped output: redirect to a scratch file; `sleep` is blocked). A binary
that crashes loses its buffered stdout: run it under `stdbuf -o0` to see
how far it got (also for any long run piped to `tail`, which shows nothing
until it ends). On failure the checker prints the first `ERROR`/`Error`
line; when running by hand grep for it rather than reading `| tail`, where
a kernel exception's message can scroll out. `julia -g2` gives kernel
exception locations but rebuilds every package's precompile cache (~3 min
the first time): run it in the background, unpiped. If the kernels spin on
other work items (locks, flags, tickets), also run `tools/sanitize_jacc.py
OUTDIR --tool memcheck <name>`: it must finish, which exposes wave-level
deadlocks a plain NVIDIA run hides (bh). It reads args only from
`overrides.json`/`subset.json`; for a benchmark in neither, run
`compute-sanitizer --tool memcheck` on the julia command by hand.

To find where a port's values first differ, copy the -cuda sources to
scratch, add a `__device__` debug array the kernel writes intermediates
into, read it back with `cudaMemcpyFromSymbol`, and compare with the same
values from the port (loopback: pinned to one expression in minutes).

## The reference binary

- No CMake target for `-cuda` (logic-resim): build it with the Makefile's
  flags into `build/cuda-sm80/bin/cuda/<name>` and report it (a name
  missing from HECBENCH_POC_BENCHMARKS, mf-sgd, is not in build.ninja: a
  rebuild never restores it, so say so in the note). nvc++
  OpenMP-offload "-cuda" codes (saxpy-ompt) build with
  `/opt/nvidia/hpc_sdk/Linux_x86_64/24.7` and `-mp=gpu -gpu=cc86`. A
  benchmark with no CMake target at all (hpl, gerbil) gets a scratch build
  (shims for a missing dev package whose runtime `.so` exists, e.g.
  bzlib.h, boost::filesystem as std::filesystem, are fine): report the
  recipe; the lead times both by hand.
- **Broken reference:** if the original crashes or fails on this toolchain
  (bm3d: CImg built without PNG support, rebuild with `-Dcimg_use_png
  -lpng`; attentionMultiHeadKVCache: a grid size divided by an SM-count
  quantity is 0 on 28 SMs, SIGFPE, patch with `max(..., 1U)`;
  mpc: persistent kernels sized `SMs*2` with `__launch_bounds__(1024,2)`
  deadlock on sm_86, 1536 threads per SM fit one 1024-thread block: size
  the grid with `cudaOccupancyMaxActiveBlocksPerMultiprocessor`;
  b+tree: `__restrict__` on per-block state one thread writes and others
  read after `__syncthreads` lets nvcc reuse stale loads, no results and
  no sanitizer error; topk: an unchecked launch out of resources prints FAIL; bicgstab, see
  Asserts in SKILL.md), build a copy with the smallest fix and CMake's flags, install
  it as `build/cuda-sm80/bin/cuda/<name>` (keep the original as
  `<name>.orig-cmake`), and say so in the note. If left unfixed (blockScan:
  one of 18 configurations fails its launch), say that its ~0 time is in
  CUDA's sum. compute-sanitizer shows unchecked launch errors.
- **Miscompiled reference:** output that differs from what the source says
  (columnarSolver: row element 0 from the wrong climb): rebuild in scratch
  with `-Xptxas -O0`; if that matches the port, say so in the note.
- The installed binary can be stale against `build.ninja`'s defines
  (stencil-tc was built without `-DUSE_CUDNN=1`): check its output lines
  or `ldd`, and rebuild the target.
- If the reference's GPU path hangs (gerbil's spin lock), verify against
  its CPU mode's output, record ratio `-`, and say so.
- If the reference hangs in one part of a script- or command-driven
  benchmark (logic-rewrite: refactor's factorFromTruth hangs, also on an
  idle GPU), port that part anyway if feasible and check it with the
  benchmark's own verification. Time and compare a reduced command
  sequence that the reference finishes, report it as `overrides.json`
  args, and say so in the note.
- Only `-sycl` exists and no SYCL compiler is installed (dwt2d): verify
  against a serial simulation of the work-group (phase by phase between
  barriers).
- CMake skips the benchmark for a missing system library, or it exists only
  as a Python/PyTorch extension (braycurtis): stop and report it as todo; do
  not install libraries or packages. (stsg: GDAL 3.4 is installed but has
  no CMake config, so CMake still skips it: built by hand with `-lgdal`.)
- On the shared GPU, out-of-memory errors (a crash, or `cuda=FAIL`, with a
  garbage time when the CUDA binary has no error checks: wedford) and
  intermittent CUDA-binary crashes (thrust's `cudaErrorInvalidDevice`) are
  usually other agents: wait a minute and retry before changing anything.

## Arguments and regex

Report anything that differs from `subset.json`
for `overrides.json` (the lead adds it).
- `time=None` because the regex does not match the CUDA output: keep the
  CUDA output text and report it; `--regex` tries one out. A benchmark
  missing from `subset.json` has no regex either: pass `--regex` as well,
  matching both outputs.
- A mode in the `run` arguments too slow to finish in either build (wyllie's
  O(n^2) ordered list at full size): check that mode at a small size and
  measure the others.
- Wrong or missing arguments: use the CUDA Makefile's `run` arguments with
  `--args ...` (`--args` alone means no arguments, which also lets a
  benchmark without arguments take a `--regex`, langford; it must come last, after
  `--regex`; values may start with `-`). If `run` lists several runs,
  report the first and check that the others pass (a second implementation
  selected by an argument, index-shuffle's `split`: check and measure it
  with `--args` and give its ratio in the note). The checker sums
  `re.findall` matches: use non-capturing `(?:...)` for alternations, a
  second group breaks the sum. A benchmark with no arguments: a bare
  `--args` at the end. Outputs written next to the dataset (bmf: timestamped files in
  `build/data/<name>/`) need deleting too, not only those in src/. A
  default data path that resolves only from a subdirectory of -cuda
  (snicit's `bin/`) needs an explicit argument. `^` in a regex needs `(?m)` (CSV lines, wmma). The regex runs on the
  whole output, so it can span lines: `GPU.*\nExecution time` skips a CPU
  line with the same text (qem). A
  CUDA binary that needs `ulimit -s unlimited` (cc's recursive verify, set
  in the Makefile run): run the checker in `(ulimit -s unlimited; ...)`. A runtime feature with no JACC equivalent (graph
  capture time): print 0 on that line and say why on stderr. If they take far too
  long (maxFlops 5000: ~45 min per binary), verify and time with smaller
  ones, or fewer repeats (convolution1D: 10 instead of 1000), and report
  the args. A `run` target that is a test script (grep's `runtests.sh`):
  time one case, compare all the script's cases by hand. A program that
  prints no timing line at all (prna): record the nsys kernel-total
  ratio (no regex) and say so; do not patch the CUDA source. A program
  that prints per-kernel times plus a total: match only the total. A check that
  only prints a deviation (testSNAP): compare it with CUDA's at the same
  arguments and with CUDA's own run-to-run spread. A program that
  needs an environment variable (frna/prna `DATAPATH`): overrides.json has
  no env field, export it before running the checker and say so in the
  note. A program that appends to output files in the current directory
  (lsqt): delete them before each run. Where CUDA's timed region includes
  context creation, record the nsys kernel-total ratio too (mmcsf). Large downloaded inputs go under `build/data/<name>/` even if
  the Makefile path differs (ge-spmm). Where the original prints timed lines of different scope
  (kernel only, and with allocation and copies: lud), match the kernel-only
  line. If the CPU reference prints the same text, anchor the regex on
  what follows the GPU line (mdh: `...\s+GPU Time`). A CUDA binary whose
  serial CPU reference takes minutes (mdh, no `-fopenmp` in CMake) makes
  every checker run slow; plan for it.
- The checker appends stderr after stdout, and the port's stderr has
  `[ Info: CUDA backend loaded`: a last-match regex needs a negative
  lookahead (`(?s)X: ([0-9.]+)(?!.*X:)`), not `\Z`. A throughput regex
  needs `higher_is_better` in `overrides.json` (no CLI flag): report it.
- A benchmark whose only result is an output file shows `jacc=-` and
  `cuda=-`: compare the files (srad, sph, deredundancy).
- The checker sums all matches of the regex on each side, so a regex that
  matches several lines (block sizes, FP32 + FP64) compares totals; when
  the port prints fewer such lines than CUDA (a skipped section), narrow
  the regex to the lines both print (mallocFree). It must have one capture
  group; for two values on one line use a lookahead that matches both
  (pitch: `(\d+\.\d+)(?= \d| \(us\))`).
- A regex that captures a throughput (higher is better, e.g. cmp):
  `"higher_is_better": true` in `overrides.json` inverts it; until that
  entry exists the printed ratio is inverted, so report the corrected one.

## GPU memory and sizes

- Subset arguments that do not fit in GPU memory even alone (the CUDA
  binary fails too): verify at the largest arguments that fit, report them,
  and say so in the note. If the size is hard-coded (no argument shrinks
  it; lrn, storeKVCache), reduce the constants in scratch copies of both
  the CUDA source and the port, compare full output arrays or checksums,
  and say so in the note (`verified`, ratio `-` if nothing can be timed).
- Correctness-only scratch runs on the shared GPU should use small sizes.
- `JACC.array`/`finalize` allocate from CUDA.jl's memory pool, which keeps
  freed memory until exit (a per-call offload port held 11 GB, hpl):
  between sub-runs that allocate large arrays, `GC.gc()` returns it. Free a
  device array with `finalize(a)`. `JACC.CUDA` is not defined, so catch
  allocation failures generically (`try ... catch`), not by the CUDA.jl
  error type.
- Original pinned host buffers (`cudaMallocHost`) for timed copies cannot
  be expressed without `using CUDA`: say so.
