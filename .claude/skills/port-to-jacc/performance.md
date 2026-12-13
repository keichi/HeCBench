# Performance

Read when a port is > 2x slower than CUDA after a rerun. All numbers here
were measured with **JACC 1.5.1 on an RTX 3060** (sm_86); recheck them after
a JACC upgrade or on other hardware.

- [Measuring](#measuring)
- [Launch configuration](#launch-configuration)
- [Indexing and arithmetic](#indexing-and-arithmetic)
- [Registers, inlining and unrolling](#registers-inlining-and-unrolling)
- [Memory access](#memory-access)

Time-box tuning: when a port is > 2x, try the notes below and at most about
three experiments, then record the ratio and the suspected cause.

## Measuring

- **Noise.** The GPU switches clock states (about 2x on this machine), and
  with several porters on it the checker's ratio swings 2-3x, sometimes far
  more (bfs: 17x); short-kernel wall times reflect switching between
  processes (check `nvidia-smi --query-compute-apps`). Before calling a
  port slow, rerun the checker, or compare kernel times only (nsys kernel
  times also swung 2x under contention, gemv; ncu
  serialises kernels and stayed stable under contention:
  `ncu --metrics gpu__time_duration.sum -k regex:_parallel_for -c 3 <cmd>`
  (every JACC kernel is `_parallel_for_cuda`: select one with
  `--launch-skip`/`--launch-count`, or by the Julia kernel function with
  `--kernel-name-base demangled --kernel-name regex:<name>`; dram counters
  are device-wide, so other processes pollute them);
  for per-kernel tables `nsys export -t sqlite` and query
  CUPTI_ACTIVITY_KIND_KERNEL by grid/block, since every JACC kernel is
  named `_parallel_for_cuda`), e.g.:
  `nsys profile --trace=cuda --force-overwrite=true -o <scratch>/x <cmd>`
  then `nsys stats -r cuda_gpu_kern_sum --force-export=true
  <scratch>/x.nsys-rep` for both binaries (`--force-export` belongs to
  `nsys stats`, `--force-overwrite` to `nsys profile`). Kernel-name
  filters (`--kernel-name`) must match JACC's wrapper
  (`regex:_parallel_for_cuda`), not the port's function: a filter on
  the port's name silently profiles nothing. Benchmarks that synchronise
  often swing most under contention (hungarian's CUDA 0.16 -> 5.6 s;
  match 1.60 shared vs 1.00 idle).
- **ncu** works here, but its default `--clock-control base` locks the SM
  clock (~1.33 GHz) with memory at full speed, which hides latency-bound
  gaps (hmm 1.02x there, 1.5x at boost): use `--clock-control none
  --cache-control none --launch-skip 50 --launch-count 1`.
- **Generated code.** In a scratch script (not in `main.jl`) add
  `using CUDA` and wrap a launch in `CUDA.@device_code_ptx` (or
  `@device_code_llvm`), or dump all kernels with `CUDA.@device_code
  dir="..." main(ARGS)` (it writes `.asm` files; `include` the port by
  absolute path and pass it its own arguments, not the script's `ARGS`;
  strip the port's trailing `main(ARGS)` line, e.g. `include_string` of the
  edited source). `.local` in the PTX means spills to local memory; `call`
  means a helper was not inlined. Large unrolled `@nexprs` nests can spill
  in ptxas without any `.local` in the PTX (ludb: 255 registers, 10 KB
  stack): run `ptxas -v` on the dumped `.asm`, after editing its version
  line from 9.5 to 9.1 (ptxas rejects `.version 9.5`). Count loads per
  iteration in `cuobjdump -sass` of the CUDA binary.

## Launch configuration

- `ntuple` with a count from a type parameter (`Val{WI}`) cannot use
  `@nexprs`: put `@inline` first in each `ntuple(...) do` block or write
  `ntuple(@inline(x -> ...), Val(N))` (otherwise a real call, 4x).
- Checked Int32 `÷`/`%` matter even in 2-3 us kernels (reverse2D 2x):
  `Core.Intrinsics.sdiv_int`/`srem_int` where operands are in range.
- Variable-count 64-bit shifts in hot loops are costly: work on the
  32-bit half that holds the bit (mpc bit transpose 14 -> 8 ms).
- 1024-item blocks fail to launch past 64 registers ("Block register
  count exceeds device limit"); JACC has no maxregs: unroll less, or, when
  the kernel strides by the block size, launch smaller blocks (stiff-ode
  512 -> 256 for 254 registers).
- Warp-per-task kernels in 32-item blocks are capped at 16 blocks per SM
  (33% occupancy on sm_86); with ~2x instructions per emulated shuffle or
  ballot that made btree's insert 2x. Read-only traversals that a warp
  does cooperatively (B-tree search) can be one work item per query:
  exact and 0.4x there.
- Few work items (~8192) under JACC's default block size can leave SMs
  idle (13 of 28, groupnorm): try `threads = 64`.
- **Always pass `shmem_size = 0`** (unless the kernel uses `JACC.shared`).
  JACC 1.5.1's default (`shmem_size = -1`) launches every CUDA kernel with
  the maximum dynamic shared memory per block (48 KB here), which caps the
  blocks per SM and shrinks L1. cbsfil (16-thread blocks): 4.8x -> 0.85x;
  matrix-rotate: 1.75x -> 1.02x; perplexity: 2.4x -> 1.36x.
- Few, long-running work items (e.g. `n/2` work items each looping over a row),
  or small launches (ga: 1024-work-item batches, 2.95x -> 1.3x): JACC's default
  block is the maximum threads per block, which can leave most SMs idle.
  Pass the original's block size (`threads = 256, shmem_size = 0`) and make
  sure it also gives the original block count, or the work items pack onto a
  few SMs (asta 2.3x). In a tier-B rewrite with no original block shape,
  pick `threads` so the launch has about 2x the SM count in blocks (bgmv
  8.5 -> 5.4 us).
- Launch arguments read from a `Dict{Symbol,Any}` of options, or a
  Union-typed argument (`cond ? reinterpret(V, a) : a`), dispatch
  dynamically (+4 us per launch): bind typed locals first.
- Launch overhead: `JACC.parallel_for` (JACC 1.5.1) is not specialized on
  `f` or the arguments, so each launch dispatches dynamically and allocates:
  3.5-6.3 us per launch vs 1.9 us in CUDA C (CUDA.jl itself matches CUDA C).
  Launch-bound benchmarks (overlay, bspline-vgh, pointwise, inversek2j:
  100000 launches of a 2.7 us kernel, kernel time 1.04x, wall 1.9x) are
  1.3-2.2x slower for this reason; keep the original's argument layout (do
  not pack arguments into a tuple to work around it) and cite this in the
  note. Exception: more than about 32 launch arguments fail to compile
  (`jl_f__apply_iterate`, wsm5's 34): pack the scalars into one tuple.

## Indexing and arithmetic

- Use a 1D `range` and compute indices with `Int32`
  (`divrem((i - 1) % Int32, W)`). `Int` (64-bit) division and JACC's N-D
  ranges (`range = (W, H)`) cost ~1.4-2x on index-heavy kernels. Where
  CUDA divides unsigned, `UInt32` `÷`/`%` beat `Int32` (dpid 1.8x -> 1.0x). An
  `Int32` step range in a kernel (`for c in id:STRIDE:n`) computes its
  length with a division at each loop entry (word2vec: 196M vs 124M
  instructions): use a `while` loop.
- `ntuple(f, Val(N))` closures (and `do` blocks) in kernels can spill to
  local memory (gsplat4d preprocess 3.3x); `Base.Cartesian.@ntuple N k ->
  expr` with literal indices gave 1.0x.
- A run-time index into an `NTuple` (`t[k]`) puts the whole tuple in local
  memory (check the PTX for `.local`): select with an `ifelse` loop
  (deredundancy).
- Large per-thread arrays (deredundancy's 2x `short[3000]`) when only a
  sparse subset of work items is active: compact the active ones first
  (atomic counter list, launch over the list, scratch indexed by list
  slot): 4x -> 1.5x.
- Int32 `÷`, `%`, `divrem` check for zero and overflow; in a hot kernel that
  cost 1.35x (mask). Where the divisor is known nonzero, use
  `Core.Intrinsics.sdiv_int`/`srem_int` (`udiv_int`/`urem_int` unsigned),
  which have C semantics. A run-time divisor inside a ~128-trip per-work-item
  loop still cost a tiny launch 9 us (moe-align): use a power-of-two mask
  where the original's values allow it (assert it on the host).
- An Int64 accumulator in a loop with an Int32 counter can make LLVM widen
  the counter (64-bit `mul.hi` for `%`/`÷` by constants, 2x slower):
  accumulate Int32 partials in chunks, or check the PTX.
- FMA contraction, `-fmad=false` and `@fastmath` pitfalls are
  correctness rules: see Same semantics in SKILL.md.
- Float32 `hypot` computes in Float64 (slow on consumer GPUs).

## Registers, inlining and unrolling

- Registers cap occupancy and JACC has no maxregs option (kclique: 136
  registers, 1 block per SM; dropping a block reduction for atomics gave
  126 and 2 blocks; `@noinline` on a big helper made it 174). Check
  `launch__registers_per_thread` in ncu. To find hot SASS in a Julia
  kernel: ncu `--section SourceCounters`, then `ncu -i rep --page source
  --print-source sass --csv` (the CUDA-source view is empty for Julia).

- Mark kernel functions `@inline`, large ones too: a non-inlined kernel body
  is compiled as a real call with its arguments in local memory (extend2).
  Small helpers that return large tuples must be `@inline` too (clink).
  Exception: a large `if`/switch chain of libdevice math (flame's
  variations) inlined everywhere doubled register use; a `@noinline` helper
  taking scalars (not device arrays) was 2x faster. A run-time index into a
  tuple argument, or a device array passed to a `@noinline` function,
  copies every launch argument to local memory (flame 3x): select with
  constant indices (`@nexprs` + `ifelse`) and load array values first.
- Prefer `Base.Cartesian.@nexprs`/`@ntuple` (index runs 1..N, not C's
  0..N-1) over `ntuple(Val(N)) do` blocks, recursive `Val` helpers, and
  loops that index a tuple with the loop variable (`for k in 1:9 ... t[k]`):
  those can stay real calls or spill to local memory (dct8x8 3.2x, f16sp
  3x, epistasis 1.5x, pointwise 8x). Write fixed reduction trees out level
  by level with `@nexprs`. `@nexprs` subscripts must be arithmetic
  (`v_{j+1}`, not `v_{max(j-1,1)}`); pad with extra scalars (`v_0`,
  `v_{W+1}`) instead.
- Do not unroll loops by hand just to match nvcc's PTX: it made perplexity
  slower. Exceptions (measure kernel time before keeping one):
  - a short fixed-trip loop over constants, which nvcc unrolls and
    constant-folds (inversek2j: 28x until written out with constant
    indices);
  - a load-latency-bound inner loop with a constant trip count: a 4x
    `@nexprs` unroll (meanshift 1.8x; nvcc also unrolls run-time trip
    counts 4x, extrema 1.4x); hmm's latency-bound row scan with 8 warps/SM
    needed nvcc's 16x: LLVM's 2x and a hand 8x stayed 1.5x, 16x `@nexprs`
    loads-first reached 1.0x (count the loads per iteration in the SASS);
  - a run-time-bound loop (`#pragma unroll 4` in CUDA) in few long work
    items: Julia leaves it rolled, each iteration waiting on its load; load
    4 at a time through a `Base.@propagate_inbounds` helper, same
    summation order (ccs 2.4x -> 1.4x; tsp, loads first);
  - a constant-trip loop of uniform loads with a carried value (pnpoly: 4x
    `@nexprs`, previous vertex kept in registers, `ifelse` instead of a
    branch, 1.5x).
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
  `ntuple(j -> j == i ? v : t[j], Val(N))`. NamedTuples of arrays work as
  kernel arguments (C structs of pointers).
- Per-thread C arrays, including `__shared__` arrays that are only private
  per-thread scratch (not really tier B): `@nexprs` scalars when small and
  fixed (`float L[80]` is not), or bit-packed bins in a `UInt128`;
  otherwise a global scratch array interleaved by work item (libor), in
  batches of blocks (an offset argument per launch) if it does not fit
  (fsm's KB-size `state[]`). Use 32-bit elements there even for C `char`
  (nqueen: Int8 2x slower); a run-time indexed board packed in a `UInt128`
  was 5.6x slower. One filled until an early exit and then summed
  backwards (fresnel's `term[36]`): `@nexprs` scalars plus a guarded
  reverse sum keeps the order (recomputing the terms was 1.8x).
- With several independent dependency chains per work item, put the stores
  after all the chains (no branches in between) so the compiler can
  interleave them (binomial 1.6x). An work item that does the work of several
  CUDA threads should interleave their loads in one loop, not run them one
  after another (f16sp 1.3x).

## Memory access

- `__constant__` arrays (filter taps): pass them as an `NTuple` argument
  and unroll with `@nexprs`, not a global array (convolutionSeparable
  rows 3.87 -> 3.08 ms); a column stencil wants 2D tiles (32x8,
  `threads = 256`) so vertical neighbours reuse L1 (cols 5.39 -> 2.59 ms).
- Bounds checks in hot loops: wrap whole kernel bodies in `@inbounds`
  (lzss match kernel 4.74 -> 2.60 ms).
- Each work item reading a contiguous run (32 partials, 128 B apart
  between items): vector loads through `reinterpret(NTuple{4,VecElement
  {Float32}}, a)` (f16sp 5.55 -> 1.70 ms). `#pragma unroll 4` in CUDA:
  unroll with `@nexprs`, loads first (sad 26.5 -> 23.1 ms).
- nvcc keeps values read through `__restrict__` pointers in registers across
  loop iterations; Julia cannot rule out aliasing. Load into locals once and
  store at the end (adam: 1.61x -> 1.02x; hexciton's in-place
  `out[i] += ...` in loops 7x until accumulated in locals).
- float4 loads without a second array:
  `reinterpret(NTuple{4,VecElement{Float32}}, a)` on the same buffer.
- Per-thread arrays (`G[7][7]`, CUDA local arrays): a stack array,
  `r = Ref{NTuple{49,T}}()` with `GC.@preserve r` and
  `unsafe_load`/`unsafe_store!` on its pointer (xlqc sp 2.3x -> 0.86x: an
  `NTuple` rebuilt per write spilled 3.2 KB; `Base.setindex` on a large
  tuple fails to compile). Moving data out of registers can change which
  multiply-adds LLVM fuses: recheck exact results, pin with `fma`.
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
  plain stencils: sobel 1.54x -> 1.19x): map the 1D index so that each run
  of 256 consecutive work items covers the original block's 2D tile;
  row-by-row work items were 1.7x slower in minkowski.
- Originals whose threads march along z through a shared tile (laplace3d,
  fdtd3d): one work item per (x, y, chunk of 8-16 planes), z neighbours in
  registers, in-plane neighbours from global memory. This matched or beat
  CUDA.
- Cooperative tree/level algorithms (PCR, CR): fuse k levels per launch in
  registers, recomputing the neighbour cone with a `Val`-recursive helper;
  cost grows as 3^k, k = 2 was best (tridiagonal).
