# Vendor libraries (tier D)

Read for a tier D benchmark or any call into cuBLAS, cuSOLVER, cuDNN, cuFFT,
cuSPARSE, cuRAND, thrust or cub. Numbers measured with JACC 1.5.1 on an RTX
3060.

- [Tiering](#tiering): which library uses make a benchmark tier D
- [cuBLAS](#cublas) (also batched and grouped GEMM)
- [cuSOLVER, cuDNN, cuFFT](#cusolver-cudnn-cufft)
- [cuSPARSE](#cusparse)
- [BF16 and reduced-precision modes](#bf16-and-reduced-precision-modes)
- [cuRAND](#curand)
- [thrust and cub](#thrust-and-cub) (sorting; selection, scan, search;
  `mapreduce`)

`JACC.array` returns the backend's own array type (`CuArray`, `ROCArray`,
`Array`), so generic Julia calls on it reach the vendor library of each
backend. Prefer them to hand-written kernels where the original calls a
library, and confirm with nsys which kernel ran (vendor names like
`ampere_sgemm_*`, `dot_kernel`, `csrmv`, `vector_fft`; a Julia-named `gpu_*`
kernel means the generic fallback). Say in the note which library call maps
to which Julia call, that other backends are untested, and, when the library
is what the benchmark measures (blas-gemm, sort, thrust/cub), that the ratio
compares it via the Julia wrapper or a generic kernel.

## Tiering

Only live, device-wide library calls make a benchmark D. Commented-out calls
(ans, tsne's cufftExec), type-only uses (`thrust::tuple` as a return type,
rotary) and libraries the CMake build turns off (ising's `#ifdef CURAND`,
su3's `-DMILC_COMPLEX`) do not count: grep for live calls and check
`LINK_LIBRARIES`. cub block/warp primitives (BlockReduce, BlockScan,
load/store, histogram, WarpReduce, cg::reduce) are B or C: read
[shared-memory-atomics-warp.md](shared-memory-atomics-warp.md). Trivial
thrust/cub uses (`transform`, `scatter`, BlockAdjacentDifference, local
copies of cub-style exchange code with no library linked, BlockLoad/Store
with DIRECT algorithms and `NullType` TempStorage, blockAccess) become plain
JACC kernels, tier A, with no nsys vendor check. cuRAND device-API users
stay D although the API is header-only.

## cuBLAS

- **cuBLAS** via `using LinearAlgebra`: `mul!` (gemm, gemv; gemmEx for
  Float16 into Float32, Int8 into Int32 only when m, n, k are multiples of
  4, else a slow fallback; it matched cuBLAS in mace), `dot` (Float16 uses
  cublasDotEx with FP32 compute; Float16 x Float16 into Float16 uses FP16
  compute, so for FP32 compute with half output `mul!` into Float32 and
  convert), `axpy!`, `axpby!`, `rmul!` (also on strided views: cuBLAS
  `*_ref` kernels, ~5.6 us a call, about a JACC launch), `transpose!` (geam;
  needs two non-aliasing matrices of one element type); `I?amax` as
  `findmax(abs, x)` (GPUArrays, not cuBLAS); Scopy as `copyto!` (a D2D
  memcpy, or a GPUArrays kernel for strided views); trsm as
  `ldiv!(UnitLowerTriangular(view(dA, ...)), view(dB, ...))`, and `mul!` on
  padded-ld views reaches gemm directly (hpl). Float32/Float64 `norm` is
  GPUArrays' generic reduction, not nrm2.
  - Map a column-major cublas call literally: `reshape(view(buf, 1:r*c), r,
    c)` per operand (a contiguous view stays a device array),
    `transpose(...)` for op T, `mul!(C, A, B, α, β)`. `mul!(C, transpose(X),
    X)` with the same object twice takes the XᵀX path plus a copytri kernel:
    pass two distinct reshape wrappers of the memory.
  - CUDA.jl's handle sets DISALLOW_REDUCED_PRECISION_REDUCTION, which
    disables split-K for fp16/bf16 output on small-output, large-k GEMMs
    (muon ~1.3x on that GEMM; cannot be changed without `using CUDA`).
  - `dot`, `sum`, `mapreduce` return host scalars and synchronize: against a
    CUDA loop in device pointer mode (blas-dot) say so in the note. Each
    `mul!`/`dot` call also allocates and copies α and β (~8 us), which
    decides the ratio of small GEMMs (blas-gemm 79x91x83: 13 vs 4 us).
  - Warm `mul!` on strided views up at a padded (non-contiguous) size
    (sparkler: 1 s compiled in the first timed GEMM).
  - cuBLASLt epilogues (BIAS, RELU, GELU_BIAS) become `mul!` + a JACC
    epilogue kernel, not fused (~2 us per GEMM; mlp, qkv).
- **Batched or grouped GEMM**: a loop of `mul!` over views only when the
  matrices are large (launch count); grouped GEMM with small m but large k,
  n (MoE, blas-groupgemm) qualifies: cuBLAS's grouped call launches one
  kernel per group too. Count the calls: each `mul!` costs ~17 us of host
  time (BF16 ~27 us), so 128 x 256x256 per step was host-bound (3.4 vs 0.23
  ms) and a register-tiled JACC kernel won (trimul). Many tiny ones need a
  JACC kernel (blas-gemmBatched: one work item per batch and row). Where no
  `mul!` form fits at all, a JACC GEMM kernel (cuBLAS/oneMKL replacement)
  with an 8x8 register block per work item reaches about 50% of cuBLAS.
## cuSOLVER, cuDNN, cuFFT

- **cuSOLVER**: `lu!` (getrf), `qr!` (geqrf), `cholesky!(Hermitian(A))`
  (potrf; `check=false` for an unchecked potrf without a devInfo sync; small
  n shows as `getrf_wo_pivot` in nsys; CUDA.jl throws only on info < 0, so a
  positive info, no convergence or not positive definite, is silent and an
  original's `info != 0` check cannot be ported: say so),
  `eigen(Symmetric(A))`/`LAPACK.syevd!`; cusolverDn?gesvd is
  `LAPACK.gesvd!(jobu, jobvt, A)` (`svd!` defaults to gesvdj, Jacobi,
  tgvnn). No batched forms: per-matrix calls on tiny matrices are ~8x slower
  (launches, host syncs); one JACC work item per matrix matched cuBLAS
  (gels: Householder QR in a kernel) for tiny matrices. Larger batches need
  more: an interleaved layout and multi-column Crout (ludb, 48x48, stayed
  2x), or separate diagonal/panel/trailing launches with register-tiled
  GEMMs (vdi, 128x128, 0.9x; a per-matrix vendor loop was 24x slower).
- **cuDNN convolution**: im2col JACC kernel + `mul!` costs ~2x against
  cuDNN's Winograd for 3x3 FP32 (heun); NNlib is not available. A
  single-channel conv (N=C=K=1, stencil-tc) is a plain stencil: a direct
  JACC kernel (cudnnFind picks Winograd, FFT, implicit GEMM or GEMV).
- **cuFFT** via `using AbstractFFTs`: `fft`, `plan_fft!`, `plan_rfft` etc.
  on JACC arrays (CPU would need FFTW, not installed). `cufftPlanMany` with
  `inembed = NULL` ignores istride/idist (contiguous batches, tgvnn). An
  out-of-place plan applied as `mul!(y, p, x)` with `y === x` throws: use
  `plan_fft!` for in-place transforms.
## cuSPARSE

- **cuSPARSE** via `using SparseArrays, Adapt`: build a `SparseMatrixCSC` on
  the host, `adapt(Base.typename(typeof(x)).wrapper, S)` with `x` any JACC
  array gives the backend's CSC matrix; `mul!(y, dS, v)` runs SpMV. CSR
  operands: store the transpose as CSC and use `transpose(dS)` (csrmv
  kernel, spmv); row-major dense x sparse SpMM is `mul!(Ct, Bt, dS)`
  (spgemm, which is really SpMM). Indices become Int32 whatever the input.
  Dense to sparse: `sparse(dAt)` (cusparseDenseToSparse, but it redoes the
  analysis every call, ~2x a convert-only loop, spd2s). CSR to CSC:
  `copy(transpose(dS))` (csr2cscEx2, allocates; spgeam). Sparse to dense:
  `W(dS)` with `W` the array type (cusparseSparseToDense, allocates;
  `copyto!(D, dS)` falls back to scalar indexing). Per-column counts:
  `count!(pred, r, A)`. Check with nsys whether the library skips work the
  call implies (Axpby skips the scale when beta == 1) before porting it
  literally.
  - No generic call (hand-written kernels; say the port no longer measures
    cuSPARSE, or `todo` if too large): COO (no COO type: groups of 32 work
    items take lane-strided tiles and add row runs with atomics; contiguous
    chunks per work item were 4-8x slower), sparse-vector `axpby!` (scalar
    indexing), ILU, sparse triangular solves, SpGEMM (spmm: one work item
    per row merging a sorted list, dense accumulator for long rows),
    segmented sorts (csrsort; see sorting).
  - Triangular solves and ILU: with few levels (spsm, 37) one launch per
    level beat cuSPARSE; with many (bicgstab, 1363) launches cost 3x, so a
    sync-free persistent kernel (about SMs x 128 work items, rows in level
    order from an atomic ticket, per-row epoch flags read `:acquire`/written
    `:release`, one flat loop consuming only ready entries, dependencies
    walked in the order they become ready; for the spin-loop exit rule and
    the memcheck run read Spin-waits between work items in
    [shared-memory-atomics-warp.md](shared-memory-atomics-warp.md)).
  - SuiteSparse matrices: `sparse.tamu.edu/MM/<group>/<name>.tar.gz` into
    `build/data/<name>/`.
  - Several sp* benchmarks share `spd2s-cuda/utils.h`'s generator (`rand() %
    i` shuffle, `drand48`): copy it from `src/spaxpby-jacc`. Only
    spaxpby/spd2s's header calls `srand48(123)`; spgemm, spgeam and
    sddmm-batch never seed drand48, so do not call `srand48` there (spgeam's
    CMake uses `../spgeam-sycl/utils.h`: read the CMake build).
## BF16 and reduced-precision modes

- **BF16**: `UInt16` storage with own rounding helpers (see the bf16 rule
  under Same semantics in SKILL.md). For GEMMs reinterpret the arrays as
  `Core.BFloat16`: `mul!` reaches cublasGemmEx with COMPUTE_32F (gemmEx,
  megablocks, muon). Its arithmetic comes from BFloat16s, which only CUDA.jl
  loads: CUDA-only, say so. FP8/FP4/MX math, TF32 math modes, tensor cores
  and NCCL are `not-expressible` (Not expressible in
  [special-cases.md](special-cases.md)); such a port's line times an
  emulation of the same decomposition (scalar FMAs), and the regex takes the
  comparable plain line (stencil-tc's baseline). Check that the CUDA code
  really selects the mode: blas-gemmEx's compute-type switch has no `break`,
  so every FP32 row runs COMPUTE_32F.
## cuRAND

- **cuRAND streams**: reproduce the generator in Julia (Philox4x32-10,
  XORWOW with its skip-ahead) when results must match; otherwise a
  self-contained check with Julia RNG and say so. `Random.rand!` on a device
  array is XORWOW with an unspecified layout. Bit-exact Philox reference:
  `src/dropout-jacc` (curand_init's offset becomes `STATE = offset & 3` plus
  a counter skip and shifts curand4's output words; skipahead_sequence
  increments only ctr.z/ctr.w; `_curand_uniform` is contracted into an FMA
  by nvcc). Bit-exact XORWOW reference: `src/gibbs-jacc` (curand_init's
  subsequence skip-ahead as 2^67-step powers of the 160x160 GF(2) step
  matrix by repeated squaring on the host; Box-Muller returns the sine first
  and caches the cosine, accurate logf/sqrtf, `__sincosf` as `@fastmath
  sin/cos`).
## thrust and cub

- **thrust/cub: sorting.** CUB/thrust are header-only templates with no
  library to call; GPUArrays' sort/scan/findall run AcceleratedKernels,
  which `import AcceleratedKernels as AK` also exposes directly (portable
  across JACC's GPU backends). `sort!` (AcceleratedKernels picks radix sort
  for long bit-type arrays with the default order, bitonic for short ones:
  4-5x CUB, radixsort2; `alg = AK.RadixSort(...)` etc. tune it), `sortperm!`
  (always merge sort: ~11x CUB radix at 10M Int32 keys, 26 vs 2.4 ms;
  remap). sort_by_key is `sortperm!` + gathers (random gathers are costly
  and need ~2.5x thrust's memory: radixsort2's 512M pairs do not fit in 12
  GB). Sort-bound ports are >= 2x. `sortperm(view(keys, 1:len))` works on
  views and is stable (sa). Segmented sorts (cuSPARSE csrsort): one work
  item per short segment with insertion sort beat cuSPARSE; `sortperm!` on a
  composite key for long ones (spsort).
- **thrust/cub: selection, scan, search.** `accumulate!` (scan), `findall`,
  `count`, `unique`, `findmin`/`findmax` (ties to the lowest index, like
  thrust/std; thrust::minmax_element returns the last maximum).
  `AK.select!(dst, src, [k]; dims, rev)` (RadixSelect, 8-bit MSD passes with
  candidate compaction) finds per-slice k-th values far faster than
  hand-written 4-bit passes (topk: select! 0.4 ms vs 5.3 ms whole call at
  3072x3072). Writing a dense selection (k >= len/8) through a coalesced
  Bool mask + `findall` beat lane-strided scattered writes 2-3x; for sparse
  selections the direct writes won (topk). `findfirst` is an ordered
  mapreduce (~120 us) and is ambiguous for Int8/UInt8 (Base memchr): for
  many small searches use a JACC kernel with an atomic min (mtf, 5x). cub
  device-wide primitives with no generic call (RunLengthEncode): a few
  consecutive elements per work item; a 32-element bitmask tile per work
  item was L1-transaction-bound (rle).
- **thrust/cub: `mapreduce`** (`gpu_mapreduce_1d_kernel`) matched
  cub::DeviceReduce's error rate in f16sp. Only ops GPUArrays knows to
  commute (`+ * min max & | xor`, extrema/findmin internals) take this fast
  path; a custom op (tuple with index, struct combine) takes
  `gpu_ordered_kernel`, 2.7x slower. Pack value and index into one orderable
  integer key and use min/max (minmax). For an expensive custom combine
  (kurtosis), a JACC kernel folding strided chunks per work item on cub's
  grid, then `mapreduce` over the partials, was as fast as cub and more
  accurate. `mapreduce` with `init` also combines `init` with `init`: guard
  the op for the neutral element (kurtosis: count 0 gave 0/0). `mapreduce(f,
  op, A, B; init)` takes several arrays (thrust::inner_product over shifted
  views, wordcount). `sum` of Int32 widens to Int64: `reduce(+, a)` where C
  relies on int wraparound. `reduce`/`accumulate!`/`norm` take other kernel
  paths at small sizes: JIT-warm up at full size (nosync: 860 ms left in the
  timed loop). `maximum!(abs, r, A)` and other `mapreducedim` calls replace
  row/column block reductions (oziMMU). Avoid `JACC.parallel_reduce` here
  (see Block reductions in
  [shared-memory-atomics-warp.md](shared-memory-atomics-warp.md)).
