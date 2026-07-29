# Task 33 — GLM-5.2 router-logit GEMM, prefill M4096

## Decision

Task 33 is terminal with **no broad production replacement**.

The selected two-SM CuTe/CUTLASS tactic B is a real CUDA-graph win, but both
tested launch backends regress eager execution. The production default
therefore remains stock SGLang cuBLAS/NVJet. The graph-only result is retained
as a proven optimization lead for a follow-up native/AOT launch task; it is not
promoted by this task because the current profile switch also affects eager
calls.

## Frozen workload and denominator

- Input: contiguous BF16 `x[4096,6144]`.
- Stored weight: contiguous BF16 `weight[256,6144]`.
- Output: newly owned, contiguous FP32 logits `[4096,256]`, stride `(256,1)`.
- Work: 12,884,901,888 FLOPs.
- Stock call: `torch.mm(x, weight.t(), out_dtype=torch.float32)` through the
  frozen SGLang cuBLAS path.
- Stock eager/graph kernel:
  `nvjet_sm100_tss_128x64_64x10_2x2_2cta_h_bz_TNT`.
- Stock graph launch: grid `(128,1,1)`, block `(256,1,1)`, 213,376 bytes
  dynamic shared memory, exactly one kernel node.
- Containing region: router GEMM followed by the unchanged
  `_router_triton_kernel`.

## Candidate portfolio

All candidates use the production A/B swap, so the kernel-visible problem is
`M=256, N=4096, K=6144`. All are two-CTA `tcgen05` kernels with a `(2,1)`
cluster, TMEM accumulation, TMA loads, direct FP32 global stores, no split-K,
no helper kernel, no PDL, and no fallback.

| Tactic | Tile / stages | Untimed eager-kernel diagnostic, candidate vs stock |
| --- | --- | --- |
| A | `64x64x128`, 6 | 20.448 vs 14.911 us |
| B | `64x128x128`, 7 | 12.704 vs 15.073 us |
| C | `128x64x128`, 5 | 15.360 vs 15.105 us |
| D | `128x128x128`, 4 | 18.848 vs 15.200 us |

Only B advanced to formal performance testing. The diagnostic values were not
used as promotion samples.

## Correctness, ABI, graph, and code generation

The final B/TVM-FFI proof passed before timing:

- eight full-shape patterns: random, zero, ramp, alternating sign, small
  finite, large finite, exact tie, and near tie;
- candidate logits are bit-exact with stock for all eight `[4096,256]`
  outputs (`max_abs=0`, `max_ulp=0`);
- sampled rows `0, 1, 2047, 4095` pass the FP64 oracle;
- all TopK IDs and their ordering are exact over all 4,096 rows;
- exact ties preserve lowest-expert-ID ordering;
- TopK weights pass the frozen FP32 tolerance;
- candidate output ownership, dtype, shape, stride, and alignment match the
  stock ABI;
- leaf eager and graph topology is one stock GEMM replaced by one candidate
  GEMM;
- region eager and graph topology is two nodes, with only node zero replaced
  and the router kernel suffix unchanged;
- captures use non-default streams, replay mutated inputs, replay poisoned
  outputs, preserve pointers, and perform no JIT/import/artifact work;
- no fallback or reference delegation occurs.

Binary inspection proves:

- `sm_100a`;
- `tcgen05` PTX with `cta_group::2`;
- `EIATTR_TCGEN05_2CTA_USED` present and the 1-CTA attribute absent;
- `UTMALDG` present and `UTMASTG` absent;
- TMEM/tcgen05 instructions present;
- direct SASS `STG` and an FP32 scalar/global-store path.

The final proof artifact has SHA-256
`f6af38159788d36004879176a828066ecc26247ad055dcbe29eb7229f9cad40a`.

## Fair performance result

Each admitted lane uses three independent series and 50 complete alternating
AB/BA pairs per series. Promotion requires pooled, order-balanced, AB-median,
and BA-median speedups to be finite and at least 1.03 in every series.

| Lane | Pooled | Balanced | AB median | BA median | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| B TVM-FFI leaf eager | 0.337072x | 0.336711x | 0.295553x | 0.383599x | fail |
| B TVM-FFI leaf CUDA graph | 1.113346x | 1.111430x | 1.110108x | 1.112754x | pass |
| B TVM-FFI region CUDA graph | 1.090269x | 1.084358x | 1.084100x | 1.084615x | pass |

All three artifacts pass an independent schema-v2 audit with no errors or
warnings. Eager region timing was stopped by the failed leaf-eager gate.

The driver-launch B candidate showed the same conclusion earlier: strong graph
results but a large eager loss. TVM-FFI and direct Torch-tensor FFI
experiments isolated the remaining issue to host-side allocation, validation,
registration, and launch dispatch rather than GEMM math. The direct
Torch-tensor experiment improved exploratory eager latency but remained below
stock and was reverted.

## Four-B200 topology diagnostic

A locked four-device diagnostic ran one independent production-shaped local
router GEMM per physical B200. Ranks 0, 1, 2, and 3 were all bit-exact with
stock, and each captured exactly one candidate GEMM graph node with the same
tactic-B identity. This operator has no collective or rank-dependent state;
TP8/DP8/EP8 checkpoint-level acceptance remains external because only four
B200s and no GLM-5.2 weight shards are present locally.

## Frozen sources and evidence

- Kernel Harness source: `00f4d6b77071ccbe0c6d21a0aaec05a6aa471eab`
- SGLang source: `a95431cd06f7d8626c3ccd5a270eda80f604834f`
- READY contract digest:
  `3f74a6eeba5f68f232eb5e1e66f8568c7133fe16870f6fe411c9e01a9906ddcc`
- READY file SHA-256:
  `ec2bec334b74129707116b59e66a06eaa1f98430aaf016d05b1b8b0a2d2f0816`
- Leaf eager result SHA-256:
  `6d68d1d04bcbc809fb77b73444799c1b02154fcb2f2ad05accc8961fa8493644`
- Leaf graph result SHA-256:
  `166370b7a2dff220887293aa7e184ed140e6488e5c8091f1decf5c8ef3be416d`
- Region graph result SHA-256:
  `625e873796adedee4c02549c310aa7153c7a282a81d8f296b69f03f91e514bb4`
- MLIR/PTX/CUBIN SHA-256:
  `45fa97b9459be654bf33a4019a1af5dc943e8f101c619c310751f1bd7ae4dacb`,
  `0a15c654b093fbfe9105925f97f7e0d094d487163d788a60b06e8b4185b2fb65`,
  `277a5e87e3c714d8ad98c1f97a81fb43a2985716d38a2d472b038ceadfba0120`.

Production remains fail-closed and default-off. No Task 33 dispatch is
promoted.
