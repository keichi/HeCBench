# Special cases

Read when one of these situations arises; most ports need none of them.

- [Races in the original](#races-in-the-original)
- [Data files](#data-files)
- [Whole applications with one GPU
  stage](#whole-applications-with-one-gpu-stage)
- [Generated code](#generated-code)
- [Not expressible in JACC](#not-expressible-in-jacc)
- [Streams and host threads](#streams-and-host-threads)
- [Multiple GPUs](#multiple-gpus)
- [Collaborative CPU-GPU benchmarks
  (Chai)](#collaborative-cpu-gpu-benchmarks-chai)

## Races in the original

Make them deterministic and say so in the note.

- A race that makes CUDA's own output vary between runs (urng: threads
  overlap in a table): port the evident race-free intent (a commented-out
  index), check it against a g++ host build of the original kernel, and say
  so.

- Races between blocks that decide the result (myocyte: two kernels write
  the same slots): try each ordering against CUDA's output and keep the
  matching one. The order CUDA shows can depend on idle warps (leukocyte:
  warps with no element in a partial virtual block write back early); when
  no simple ordering matches, dump each launch's output from a patched CUDA
  build and compare per element, so race and arithmetic differences show
  separately.
- Lockstep warp code without `__syncthreads` (ddbp's racy in-warp scan):
  reproduce the lockstep result in the same addition order.
- CUDA threads that all do identical work and race on identical writes (ans
  phase 2: 128 per block): one work item per block.
- Blocks that read values a neighbour block rewrites in the same launch:
  snapshot them before the launch.
- Warp code that assumes lockstep and that CUDA itself breaks on sm_86 (egs
  MTGP): compare two CUDA runs first, then dump state per launch from a
  patched CUDA build; keep the intended lockstep behaviour and quantify
  against CUDA's own run-to-run spread.

## Data files

- A non-system C library shipped with the benchmark in the repo and used
  only outside the timed region (slu's NICSLU preprocessing, approved by the
  user; seam-carving's stb_image) may be built from those sources with `cc`
  into `build/data/<name>/lib*.so` on first run and called by `ccall`
  (`Libdl`); say so in the note.
- An output file that is the only result may stay even when huge (frna: 6
  GB); write it with a fast writer, delete it after checking.
- Arguments with relative paths (`../data/...`, `../<name>-cuda/...`)
  resolve the same from `src/<name>-jacc/`. A Makefile `run` argument that
  is a bare filename in `-cuda` (henry, log2) or a subdirectory path
  (`data/x.raw`, affine) becomes `../<name>-cuda/<path>`, which resolves
  from both directories; report that form for `overrides.json`. Files the
  program opens by a fixed name live in `src/<name>-omp/` or `-cuda/`: open
  them with `joinpath(@__DIR__, "..", "<name>-omp", file)`.
- Missing data comes from `dvc pull <path>.dvc`, then extracting the tarball
  it fetched (`tar xf`) in the same directory; data may sit in a sibling
  model's directory (e.g. `-sycl`). A tarball tracked in git
  (`sptrsv-sycl/lp1.mtx.tgz`): extract it in place; never commit the result.
  Extracted data that git does not ignore (lanczos-cuda/data) stays
  untracked.
- Porters may fetch data outside their own directory (never commit it). Data
  downloaded from a URL goes under `build/data/<name>/`, even if the
  Makefile path differs (ge-spmm; argument `../../build/data/<name>/<file>`
  resolves from both `-jacc` and `-cuda`) and is reported (dwt2d's rgb.bmp
  came from the HPC-FAIR rodinia_3.1 mirror; a dead URL often survives as a
  Wayback `id_` snapshot, `web.archive.org/web/<date>id_/<url>`, tpacf); ask
  before anything over ~1 GB downloaded (stsg's 1.8 GB of GeoTIFFs; report
  the extracted size too, cm: 794 MB zip, 2.5 GB); do not write into other
  models' dirs. A fixed cwd-relative path that escapes `src/` (daphne's
  `../../data`) gets an untracked repo-root symlink to `build/data/<name>`
  (never committed). An argument that must be absolute (cm chdirs) goes into
  `overrides.json` as is.
- Data made by a Python generator in `-cuda` (resnet-kernels'
  `data_generator.py`, the Makefile recipe): generate it in place; both
  builds then read the same (unseeded, so new) files.
- Datasets made by a sibling C++ generator (si): build it in scratch with
  stubs for unused headers and cxxopts/fmt from `build/cuda-sm80/_deps`.
- Output files a run writes (affine's `result.raw`, che's `out/`) land in
  both `-jacc` and `-cuda`: delete them afterwards, also those written next
  to the dataset (bmf: timestamped files in `build/data/<name>/`). A program
  that appends to output files in the current directory (lsqt): delete them
  before each run. Outputs written next to tracked input data (dxtc2's
  `.dds`) must be restored with `git checkout`.

## Whole applications with one GPU stage

Several GPU stages linked by host code with no check (leukocyte): the
evidence is a `-DOUTPUT` scratch CUDA build plus a per-launch output dump.
diamond (the DIAMOND aligner with one masking kernel): port the input path
that feeds the kernel, the kernel and its check; say on stderr and in the
note what is not ported. That is `verified` when the check passes and the
counts match CUDA. A printed result computed by a large host library after
the GPU stage (kmc: libsvm's cross-validation %) needs that library's path
ported; its `#ifdef DEBUG` trace behind `DEBUG=yes`, diffed against a
`-DDEBUG` scratch CUDA build, is far stronger evidence than the one result
line. An application with no check (mcmd: only the force stage ported) is
checked against a scratch CUDA build that dumps the kernel output. A CUDA
binary that must run from a subdirectory (mcmd's `cd dataset`) cannot run
under the checker: report it; the lead times both by hand.

## Generated code

Long literal-heavy device functions (xlqc's Rys root tables, zmddft's Spiral
kernels) are generated too: keep typed locals and C's float/double literals.
A large set of kernels may be generated from the C sources by a script;
commit the script in `src/<name>-jacc/` next to the generated file. Julia
rejects `f (x)`, strip the space. Convert C float literals (`-2.f`) before
stripping struct fields like `.f`, or they turn into integers. Mixed
Int32/Int64 expressions widen to Int64: write the literals as Int32
(`src/sw4ck-jacc` uses an `i32` literal type).

## Not expressible in JACC

(A benchmark that exists only as a PyTorch extension is `todo`, not
`not-expressible`: see The reference binary in [checking.md](checking.md).)

Mapped/pinned host memory (zerocopy; also `cudaMallocHost` buffers for timed
copies, which need `using CUDA`), asynchronous copies (overlap), events,
`__constant__` memory (cmembench), device attributes (clock rate, SM count,
pitch alignment), peer access between GPUs (p2p), FP8/FP4/MX math in
hardware (as storage formats with software conversion they are expressible:
f8cast, swiglu-oai), TF32 math modes, `__ldcs`/`__stcs` cache hints
(layernorm ~1.3x), tensor cores (WMMA, wgmma), NCCL, the warp vote or
shuffle instructions themselves (vote, shuffle), the device
`clock()`/`clock64()` counters (clock), and system-scope atomics on memory
host and device share (atomicSystemWide: separate host and device copies
updated concurrently, then merged per operation). A benchmark whose only
tier C feature is a runtime one (graphs, stream priorities, memory pools,
multi-GPU streams) gets the tier of its kernels (simpleMultiDevice,
graphExecution). Device-side async copies (`cp.async`, `cuda::memcpy_async`
with split `arrive`/`wait`, awbarrier) are not expressible either: a
register-prefetch double buffer with block barriers keeps the results;
record it `verified` and say the pipelining the benchmark measures is not
CUDA's. Port what is expressible, mark the benchmark `not-expressible` where
the missing feature is what the benchmark measures, and say exactly what is
missing in the note. A not-expressible port keeps the original's output
labels so the regex matches, and says on stderr what it measures instead
(clock: host-timed launch times `CLOCK_RATE_KHZ` for cycles, `nan` for a
ratio of per-block counters).

- An attribute that only sets a size or repetition count is not what is
  measured: fix it to this GPU's value, overridable by an environment
  variable (`SM_COUNT`, pointerchase; `CLOCK_RATE_KHZ`, concurrentKernels;
  pitch fixed at the 512 bytes `cudaMallocPitch` returns here; free memory
  from `cudaMemGetInfo`, `GPU_FREE_MB`, local-ht), with a `shortcut:`
  comment.
- Pinned host memory with async copies on streams (overlap, base64e, qem):
  where overlap is what the benchmark measures, `not-expressible`; where it
  only feeds the kernel, `verified` with a note. Kernels that read pinned
  host memory directly (`cudaHostGetDevicePointer`, hisparse) where the PCIe
  traffic dominates the timed number: `not-expressible`.
- A benchmark that times allocation (mallocFree) measures CUDA.jl's memory
  pool, not `cudaMalloc`/`cudaFree`. A benchmark that measures launch
  overhead (dispatch, kernelLaunch) is expressible: `verified`, slow if >
  2x.

## Streams and host threads

- `JACC.create_stream()`, `stream = s` in launches, `JACC.synchronize(stream
  = s)`. A cross-stream event dependency becomes a host synchronize.
- A `copyto!` on the default stream is not ordered before a launch on a
  `JACC.create_stream()` stream (CUDA's created streams wait for the legacy
  default stream; CUDA.jl's do not): `JACC.synchronize()` after the copy
  (lfib4: intermittent FAIL). `finalize(s)` destroys a stream.
- `copyto!` ignores JACC streams (default stream, synchronous): synchronize
  the stream that wrote a buffer before copying it.
- `elapsed_ns`/`JACC.synchronize()` wait for the default stream only: a
  timed region with launches on created streams synchronizes each.
- Host threads (OpenMP threads launching, openmp; `std::async`) become one
  Julia task each (`Threads.@spawn`), each with its own CUDA.jl task-local
  stream: synchronize before handing a device array written on another task.
  Copy slices with `copyto!` into `JACC.array(T, n)`;
  `JACC.array(view(...))` is slow (1.48x).

## Multiple GPUs

**MPI and multi-GPU benchmarks are deferred** by decision (a GPU-count
argument whose run value is 1 is fine, logan): leave them `todo` with the
note "MPI benchmark" or "multi-GPU benchmark: left todo by decision". MPI
that is only behind an `#ifdef` the default build leaves off (mcmd, miniFE,
xsbench) does not count. The notes below come from ports made before that
decision; use them when fixing those ports or if the decision changes.

`JACC.Async` (per-device `zeros`, `parallel_for`, `synchronize`) runs
per-GPU slices; its `parallel_for` takes no `threads`/`shmem_size`. H2D
copies are pageable only, about 2x a pinned timed copy (simpleMultiDevice:
kernel 1.00x in nsys, wall 2.2x): record both.

An MPI benchmark (moe-combine) is ported as the single-rank run the CUDA
binary does without `mpirun`; drop the peer rendezvous, say so, and re-tier
if its atomics were only in the multi-rank path.

`JACC.Async`/`JACC.Multi` give the device count (`JACC.Async.ndev()`) and
per-device arrays and launches, but no peer access or kernels reading
another device's memory (p2p: waive as CUDA does on one GPU,
`not-expressible`).

## Collaborative CPU-GPU benchmarks (Chai)

Chai benchmarks (pad, sc, ...) that chain blocks with spinning global flags
are not portable: run the host part serially in task order and the device
part out of place (gather, or an ordered tile-mask scan) on the input copied
to the device at the start of each repetition; note it. Other Chai patterns
port as they are: coarse-grain data partitioning with no flags (ced: run
device then host frames in the original's order) and host/device switching
on frontier size with a persistent ticketed kernel (sssp: `JACC.shared`
block queue). Their timer tables print Allocation, Copy, Kernel and Merge
lines: match the Kernel lines only.
