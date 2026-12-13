# Shared memory, atomics, reductions and warp features (tiers B and C)

Read for a tier B or C benchmark, or any kernel with `__shared__` memory,
atomics, block reductions, cub block primitives, warp shuffles or votes, or
spin-waits between work items. Numbers measured with JACC 1.5.1 on an
RTX 3060. First check the tier A rule in SKILL.md (Tier from keywords):
`__shared__` used only as a cache needs no block cooperation at all (3 of
4 in some batches). `__syncthreads` ordering phases through global memory
(heartwall) is still B.

- [Shared memory](#shared-memory)
- [Transposes](#transposes)
- [Atomics](#atomics)
- [Reductions and cub block primitives](#reductions-and-cub-block-primitives)
- [Warp features](#warp-features)
- [Spin-waits between work items](#spin-waits-between-work-items)

## Shared memory

- **Shared memory.** Block shared memory + `__syncthreads` tiling and warp
  shuffles: keep `main.jl` portable and restructure without block
  cooperation: partial results per work item + `JACC.@atomic` (stddev),
  extra launches with small global scratch arrays (softmax impl 1), or
  temporal blocking in registers across K steps per launch (dependent
  sweeps over a tile, tsa: out-of-place launches each fusing 2 sweeps with
  the neighbour's value recomputed; deeper cones grow 2^k and were 6x
  slower). Read from
  global memory and keep consecutive work items on consecutive addresses
  (coalescing). Where a block cooperates heavily (in-block sorts,
  wavefronts, tiles reused many times, shared atomics), use `JACC.shared`
  with CUDA's structure instead: `threads = blockDim`, a range that is a
  multiple of it, `JACC.sync_workgroup()` at each `__syncthreads`, block-local
  id `(i - 1) % threads`. Measured: split 1.76x -> 1.20x, nw 1.0x (6.7x
  without), tsp 1.35x (1.8x without), shmembench and sosfil at CUDA speed,
  bincount's shared histogram with shared atomics. `JACC.shared(a)` copies
  a template array into each block: for a buffer written before it is
  read, or only zeroed, pass `SharedZeros{T,N}()` from `HeCBenchJACC`
  (an isbits vector of zeros that reads no memory, though the copy still
  stores every element and adds a barrier; older ports define a
  local `ZeroTemplate`; a `JACC.zeros` template made
  bincount 2-7x slower); a per-block buffer CUDA fills with other values
  needs a device template. `JACC.shared` contains a workgroup barrier
  (copy, then sync): every work item of the group must call it before any
  early return. `reinterpret(T, sh)` gives typed views of one shared
  buffer (float4 next to Int32 scratch, match). Every `JACC.shared` call returns memory at
  offset 0, so several arrays alias: pack them into one array and set
  `shmem_size` to its bytes. **Call `shared_inline(tmpl)` from
  `HeCBenchJACC`, never `JACC.shared(tmpl)`**: the 1-argument form
  forwards to `JACC.shared(backend, tmpl)` without inlining it, a real call
  per work item that spills the 32-byte descriptor to local memory
  (matrixT 3x -> 1.07x, softmax-fused 1.9x; ports written before this
  measured up to ~7x and many of the costs below). Record any remaining
  gap in the note. Warp-synchronous code
  inside (volatile shared, no `__syncwarp`) needs explicit barriers (split:
  a two-level scan). Each work item also writes the 32-byte shared-array
  descriptor to local memory, a cost per work item, not per use: for a
  short memory-bound kernel whose shared memory is only a small block
  reduction, a block-ordered global scratch plus a fold launch in CUDA's
  serial order was faster (d2q9-bgk: 26.6 -> 22.8 us). A benchmark that times a shared-memory variant next to a
  global one (tiled vs untiled, smem vs gmem atomics) needs the shared
  variant ported with `JACC.shared`, never the global kernel run in its
  place (histogram 1.61x -> 1.04x; aidw 1.44x -> 1.31x with a 4x unroll;
  meanshift 1.39x, tiled slower than global here but faithful). Private per-thread `__shared__`
  scratch (also all shared memory of 1-thread blocks, ccs) is not tier
  B: treat it as a per-thread C array (`@nexprs`
  scalars, bit-packed bins in a `UInt128`, or a global scratch array
  interleaved by work item). Keep them as 32-bit elements even for C `char`.

## Transposes

- A staged transpose read from global memory directly can be slow for
  8-byte elements (partial-sector writes; bitpermute 8.7x). Give each work
  item a 2x2 block, load and store it with 16-byte vectors
  (`NTuple{2,VecElement{Int64}}`), and pair lanes so one warp store fills
  whole 32-byte sectors (bitpermute: 1.03x).

## Atomics

- **`JACC.@atomic`** is Atomix's `@atomic`. `a[i] += x` returns the **new**
  value. The 3-argument form `JACC.@atomic a[i] f x` accepts any op and
  returns `old => new`: use it for fetch-old and for compare-and-swap (a
  callable struct op that returns `new` when `old == cmp`, else `old`).
  That op always stores, even on a failed compare: where the value never
  returns to `cmp` (a distance leaving INT_MAX, hbc; linearprobing, bh),
  load first and skip the CAS when it differs.
  `@atomicreplace`/`@atomicswap` are not reachable through JACC. Atomic
  loads and stores: `JACC.@atomic :acquire a[i]` (load) and
  `JACC.@atomic :release a[i] = v` (store). Other orderings are spelled
  `:acquire_release` and `:sequentially_consistent` (`:acq_rel` is
  rejected). Put `@inbounds` before the atomic and build its index without
  checked conversions (`reinterpret(Int64, x & mask) + 1`): the bounds and
  InexactError checks cost randomAccess 3.76x -> 0.60x. Atomics need a whole array
  element (interleave struct fields into a flat array).
- Native: `+ - & | xor` and integer `max`/`min` (Float32/Float16 add too).
  On shared memory a 64-bit add is a CAS spin loop on sm_86 (kclique: 43M
  spins per launch): keep shared counters 32-bit as CUDA does.
  Everything else (Float32 max/min, custom ops) is a CAS loop.
  `atomicExch`, `atomicInc`/`atomicDec` are native through
  `parentmodule(JACC.var"@atomic").Internal.UnsafeAtomics` (`right` for
  exchange, `inc_wrap`, `dec_wrap`, as the 3-argument op; Atomix's own dependency, no new package); a CAS loop under
  contention was ~1000x slower (atomicIntrinsics).
- The 3-argument op must be a Base operator (`+`, `max`) or a callable
  struct: a plain user function failed to compile ("unsupported dynamic function invocation"). Parenthesise an
  infix right-hand side: `a[i] & x % T` parses as `(a[i] & x) % T`.
- No packed half2/bfloat162 atomic: update the pair as a UInt32 with a
  packed-add callable-struct op (faster than two Float16 atomics). CUDA's
  sm_86 f16x2 atomic is native, so FP16 stays ~8x slower; bf16x2 is a CAS
  loop in CUDA too (f16atomic).
  Default ordering is seq_cst (`fence.sc.gpu`); CUDA's `atomicAdd` etc. are
  relaxed, so port them as `JACC.@atomic :monotonic ...` (seq_cst cost 2.5x
  in asmooth).
- A CUDA CAS loop that applies a function: give that function as the op of
  the 3-argument `@atomic` (Atomix runs the CAS-retry loop itself); a
  CompareSwap op inside an explicit loop nests two loops (atomicCAS 2.3x).
- Float atomic max: read first and skip when not larger (as CUDA codes do),
  then `@atomic max`. Native and fastest: Int32 atomic min/max on the
  order-preserving key `b >= 0 ? b : b ⊻ typemax(Int32)` of the bit pattern
  `b` (any sign). Values known to be >= 0 order like their raw bits:
  use the bit pattern as the key directly (lebesgue's Int64 max).
- **Contention.** nvcc merges same-address `atomicAdd`s within a warp into
  one; Julia does not, so 32 consecutive work items adding to one address
  serialise. Arrange the work so consecutive work items add to different
  addresses (all-pairs-distance: 5x -> 0.83x), or reduce in registers first
  and add once, unless the contention is what the benchmark measures
  (rfs's one-address atomicAdd: summing first gave 0.02x; one atomic per
  element matched CUDA, 1.03x). Grid-split atomic kernels turned into one work item per output
  are slow when there are few outputs with long sums (mnist 105 vs 17 us):
  sum chunks in registers and add atomically. With atomics instead of a
  fold, choose lanes per output from the output count: 128 lanes on 8192
  outputs contended (4.7x), few lanes on 16 outputs were latency-bound
  (bgmv).
- Shuffle reductions turned into per-work-item atomics on sparse data (cutoffs):
  skip the atomic when nothing was accumulated (nbnxm 1.95x -> 0.9x).
- Float16 atomic add serialises badly under heavy contention (100x; at
  128-way contention per address it was 1.2x, lut-gemm); accumulate in
  Float32 where the original's result allows it, and note it.
## Reductions and cub block primitives

- Block-wise scans (shared-memory Blelloch over independent fixed-size
  blocks): one launch summing one 32-byte chunk per work item, then a
  launch that adds the earlier chunks' sums of its block and scans its
  chunk serially (scan: 1.47x; 128-byte chunks were 7x slower). With many
  chunks per block add a launch of group sums (16 chunks each) instead of
  reading every earlier chunk sum (blockScan: 42 vs 126 ms). Stable
  block-local radix splits: per-segment digit histograms packed in a
  `UInt128`, then a stable scatter (split: 1.76x).

- **Block reductions.** `JACC.parallel_reduce` allocates, synchronises and
  copies to the host (~150 us per call; its default `init` is Float64 and
  it returns a 1-element array for tuple inits): never inside timed loops,
  and for a one-shot reduction replacing a library call prefer `mapreduce`
  (parallel_reduce 174 vs mapreduce 17 us at 1e6). A block reduction
  becomes one launch where each work item adds its partial atomically and the
  last work item (atomic counter) finalises, or partials to scratch plus a
  second launch. The summation order changes, so this is only allowed when
  the check is a tolerance. If that tolerance is against a serial CPU sum
  and sits near its limit (ccsd-trpdrv), make the GPU reduction at least as
  accurate as the original's (several atomic bins rather than one
  accumulator).
- `cub::BlockReduce`/ArgMax: lanes write strided partials, then a fold
  launch (softmax-jacc impl 1 pattern; scel, quantVLLM, moe). Each work item
  re-folding its row's partials only works for ~32 lanes; with block-size
  lanes (up to 1024) use a separate fold launch (softmax-online). If the
  block's result updates per-block state its own work items read earlier
  (adamw's scales), write it to a ping-pong copy.
- Other cub block primitives: an in-place one (load tile, then store) races
  as independent work items: use a scratch output (adjacent). BlockScan over a
  linear recurrence (ssm): segment aggregates, a serial scan of the
  aggregates, then recompute from each segment's incoming state. A block
  histogram with many work items per bin and few rows (topk): per-lane register
  counters and one atomic per nonzero bin beat partials + fold 3x.
- Segmented reduce / `reduce_by_key`: one work item per contiguous chunk (about
  a 32-byte sector, adjacent lanes sharing lines), binary search over the
  offsets for the first segment, fold, atomics for segments crossing
  chunks (beat cub on skewed segments, segment-reduce2). Adjacent chunks on
  one long run serialise atomics: interleave chunk groups (segment-reduce).
- Stream compaction (count, reserve, write): give each work item a 32-element
  tile bit mask and place it with `count_ones` of the earlier bits; per-work-item
  chunks with scattered writes were 7x slower (filter). Plain streaming
  reads with 64 contiguous elements per work item thrash L1 (17 GB/s, sort):
  read a tile with uniform loads shared by the tile's work items.
- A serial replay of a block's min/argmin tree (strict `<`, pairs
  (i, i+d), d halving) breaks ties by bit-reversed index, not lowest index;
  visit work items in bit-reversed order to match (dxtc2).
## Warp features

- **Plain `JACC.shared` costs a non-inlined call per work item** plus a
  local descriptor: a kernel that only stores, syncs and reads back was 5x
  a plain one with many 256-item blocks, and several recipes below were
  chosen to avoid it. Measure with `shared_inline` before preferring
  launches with scratch. A global scratch array exchanged between
  `sync_workgroup` calls is coherent too (b+tree, heartwall). Emulating each
  `shfl_xor` step through two alternating shared buffers, one barrier per
  step, is exact and beat the one-lane fold for many small warps
  (softmax-fused 63 -> 56 us).
  Block reductions built from shuffles (hand-written cub-like code) are
  tier B (rmsnorm-quant precedent).
- **Shuffle reductions, order-exact.** `cg::reduce` on a 32-tile and
  `shfl_xor 16..1` give every lane lane 0's `shfl_down` tree. Either a
  shared tree with strides 16..1 and `sync_workgroup` per step
  (addBiasResidualLayerNorm: faster than a serial 32-value fold by one
  lane) or, where barriers dominate (layernorm block 1024: 14 barriers
  2.24 ms), one barrier and one lane folding the 32 shared values in
  butterfly order (1.54 ms; only for one value per warp and large blocks:
  with 6 values per warp, gru2, it was 2x the per-step tree). Many small
  memory-bound blocks (groupnorm, 1024 x 256): skip `JACC.shared`
  (3.5x); one work item per (warp, k in 0..7) holding lanes k, k+8, k+16,
  k+24 adds them as the tree's first two levels (exact, coalesced), a
  second launch finishes each warp's tree (one work item per whole warp
  thrashed L1, 2.7x). In registers, one work item per group:
  `shfl_tree(t) = shfl_tree(ntuple(k -> t[k] + t[k + N ÷ 2], Val(N ÷ 2)))`
  (wedford); a helper recursing over `Val(2K)` may fail to infer: unroll
  with nested `ntuple` steps.
- **Ballot + popc / warp scan** (bscan): one launch per block writes each
  warp's ballot word and the exclusive scan of warp totals packed as
  `(prefix << 32) | ballot`, a second gives each output
  `popc(ballot & lanemask_lt) + prefix` (JACC.shared version 3.3x).
- One CUDA warp per task with `__syncwarp`, warp-wide tickets and votes
  (rsmt): one JACC block of 32 work items per warp, `__syncwarp` ->
  `sync_workgroup`, ticket broadcast through shared memory (1.13x; one
  serial work item per task was 5.5x). `reinterpret(Int16, sh)` gives
  mixed-width views of a `shared_inline` buffer.
- `__shfl_sync(v, k)` inside a k loop (row-local recurrences,
  floydwarshall2): owning lanes publish KB columns to shared memory per
  barrier and each lane advances them with the owners' own operations
  (64 -> 8 barriers, exact). A per-step barrier also exposes global-load
  latency the original hid: stage those loads in shared memory first.
  When every lane needs the reduced value, the per-step tree beat one
  barrier plus a per-lane fold at block 1024 (rmsnorm-rope).
- Every lane needs a 32-value shuffle-tree result (mf-sgd): one barrier,
  then each lane folds the partials in `__shfl_down` order with 16-byte
  shared loads (`NTuple{4,Float32}`): 1.47x -> 1.07x. A warp-uniform
  random draw lane 0 broadcasts each step can be advanced per lane from
  a register copy of the state (no barrier).
- `view(sh, a:b)` of a shared buffer loses the shared address space
  (generic loads, 3x): use `reinterpret(T, sh)` and offsets. float4
  shared reads with lanes 128 B apart conflict on banks: pad the rows.
  An accumulator tuple indexed at run time in a loop spills to local
  memory: unroll with `@nexprs N h -> if h <= G ... end`.
- Shared memory per block is capped at 48 KB (JACC does not opt in to
  the larger limit; 64 KB fails at launch): split bigger per-block
  buffers (segsort's long pairs bin: within-tile stages in shared,
  cross-tile stages in global). In such a split bitonic sort the
  direction bit `(ix & k)` must use the index within the segment, not
  the global offset (alternate segments sorted descending otherwise).
  Per-size kernels that differ only in a size constant can be one
  kernel with `SharedZeros{T,pad}()` as an argument (segsort, 13 bins).
- Many shuffles/ballots per warp (btree insert): a ring of 4 shared slots,
  lane 0 clearing slot n+2, gives one barrier per primitive; the slot
  counter can be a non-escaping `Ref` in the kernel (no allocation); a
  `Ref` stored in a struct that is passed around was heap-allocated (10x,
  warpsort): there one slot with two barriers per shuffle was faster.
- Warp-cooperative hash insert (`atomicCAS` on a key field +
  `__match_any_sync` + `__syncwarp(mask)`, local-ht): CAS on one word that
  identifies the key and zero the values at table reset, not at claim.
- Ballot inside a shared-memory block (mpc): each lane stores a flag
  byte, one lane packs 8 bytes per load with
  `(w * 0x0102040810204080) >> 56`, ranks from popcounts of the bitmaps.
- Decoupled lookback (a spin on the previous block's offset): count or
  stage, `accumulate!` the block totals, then place (mpc 1.3x).
- A block where only one warp computes (`if (tid < 32)`, lfib4): shrink
  the block to that warp (the 256-item version was 2.2x).
- `__syncthreads_count`/`__syncthreads_or`: a per-round shared atomic
  counter, double-buffered so it can be reset without an extra barrier
  (gsplat4d). A `__syncthreads` inside a loop whose bound depends on the
  thread (`for (i = 0; i + tid < n; ...)`, qtclustering) must become a
  block-uniform loop with an `active` flag under `sync_workgroup`.
- Lanes exchanging values through `__shared__` with no `__syncwarp`,
  relying on lockstep (fpdc's prefix sum), are tier C: replace with
  launches (fpdc: per-value counts as UInt8, then 4 UInt64 loads per lane).

- A benchmark that measures the vote instructions
  themselves (vote) is `not-expressible`; a lane-only predicate gets
  hoisted out of its repeat loop, so the timing means nothing. Warp votes
  (`__all_sync`/`__any_sync`) that steer a traversal: each work item evaluates
  the vote over its warp's 32 inputs, keeping traversals converged and
  results identical (a per-work-item test diverged, 4x). Warp aggregation
  (`__match_any_sync` + leader + `popc`): each work item can evaluate its warp's
  32 addresses, but that is compute-bound when an address costs a
  division; when the address is an affine/modular function of the lane,
  leader and count have closed forms (atomicAggregate). Say which.
## Spin-waits between work items

Persistent-thread kernels, "wait until the producer is done", locks:

- Cooperative-launch grid barrier (`grid.sync()`, index-shuffle): launch
  at most SM-count blocks (all resident), work item 0 of each block does
  `JACC.@atomic :release c[1] += 1`, then an `:acquire` spin whose loop
  ends only on the counter value; check with memcheck. SM count is not
  queryable: fix 28 with an `SM_COUNT` env override (`shortcut:` comment).

- Dynamic ticket schedulers whose result does not depend on order (cc's
  ballot + `__shfl_sync` of an atomic ticket): a static grid-stride
  assignment. The original itself may not keep all blocks resident (gc:
  56 of 84 blocks fit); compare ncu `launch__registers_per_thread`.
- Take the work index from an atomic ticket
  counter in dependency order, so no dispatch order can deadlock.
- A lane
  spinning on a wave-mate also needs the loop to end at a point where the
  whole wave meets: leave the spin loop only through its condition on a
  runtime value (next ticket, next index `i += nitems`), as the CUDA
  grid-stride loops do; never `return`, `break` or a constant `done` flag
  from inside (LLVM threads those straight to the exit), and do the work
  inside the loop, not after it. Otherwise it hangs on AMD (no independent
  thread scheduling) and under compute-sanitizer, although it passes on
  NVIDIA (bh). Check with `tools/sanitize_jacc.py OUTDIR --tool memcheck
  <name>`: it must finish.
