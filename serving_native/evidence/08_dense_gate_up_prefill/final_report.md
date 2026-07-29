# Task 08 final report

## Disposition

**`no-replacement`**

The required genuine CUTLASS 4.2.1 packed-scale two-SM gate-up kernel and the
mandatory two-SM gated-dual-GEMM with exact SwiGLU epilogue were implemented,
built, disassembled, and validated on B200. Both pass exact ABI, correctness,
freshness, nondefault-stream, graph-liveness, two-CTA cluster, two-SM TMEM,
and final-binary gates.

Neither passes the mandatory performance predecessor:

| Required eager lane | Pooled range | Order-balanced range | Result |
| --- | ---: | ---: | --- |
| CUTLASS packed gate-up leaf | 0.429269–0.454791x | 0.428052–0.458335x | fail |
| Production quantizer + CUTLASS apply | 0.515648–0.536099x | 0.496019–0.527444x | fail |
| Gated-dual versus stock GEMM + stock SwiGLU | 0.737638–0.751132x | 0.733339–0.749007x | fail |

Every AB and BA estimator also fails `1.03x`; the independent auditor
recomputed all raw samples and requires the predecessor veto. Under the
staged Task 08 contract, containing-region and overlap performance cannot
rescue a failed leaf/enlarged boundary and therefore were not run.

## What was proved

- The exact inputs are contiguous BF16/FP8 E4M3 tensors with packed int32
  UE8M0 K128 scales of shape `[4096,12]` and stride `[1,4096]`.
- Merged weight rows `[0,2048)` are gate and `[2048,4096)` are up.
- The runtime semantic is unclamped `SiLU(gate) * up`, with stock BF16
  rounding of the two GEMM halves before FP32 activation arithmetic and one
  final BF16 conversion.
- B1 directly writes caller-owned BF16 `[4096,4096]`; it has no scale
  adapter, transpose, workspace, helper, allocation, or output copy.
- B2 reuses the activation stream, holds gate and up in disjoint TMEM
  regions, and directly writes caller-owned BF16 `[4096,2048]`. Its graph
  contains one candidate kernel and no BF16 `[4096,4096]` intermediate or
  activation helper.
- Both candidate graphs have actual cluster `[2,1,1]`. Final PTX/SASS/ELF
  prove `tcgen05.mma.cta_group::2`, `UTCQMMA.2CTA`, group-2 TMEM, TMA and
  required synchronization.
- The fault matrix passes every K128 scale group and packed byte, independent
  gate/up mutations, boundary and tail cases, poisoned output, changed input,
  graph replay, and unchanged downstream quantization/down projection/merge.
- SGLang production initializes DeepGEMM PDL=true. Final stock and candidate
  controls are both true; CUTLASS passes `launch_with_pdl=true` directly.

## Reachability and external limitation

Current source and frozen model metadata resolve TP8/DP8/EP8, DeepEP
low-latency, DeepGEMM, one shared expert of width 2048, and sparse-layer
standalone shared-expert ownership. Layers 0–2 are early dense
`N=24576` and are excluded; routed grouped W13 and fused-shared paths are
excluded. MLA disables prefill CUDA graphs, so production prefill is eager
and graph timing is nonpromotional.

This host has four B200s and cached configuration metadata but no checkpoint
weight shards or eight-GPU allocation. It cannot prove checkpoint-backed
live TP8 execution or the production overlap path. That limitation cannot
upgrade the result because required local performance already fails.

## Production state

No selector, model dispatch, quantizer, stream/event topology, graph node,
down projection, merge, or default was changed. The experimental SGLang
entry point is dedicated and default off; ordinary `fp8_gemm_nt` remains
stock. Production remains off with no rollback action beyond retaining stock.

Implementation source is committed locally at:

- Kernel-Harness `4be148bcab06738877a4f1c1bffc314cd3d7c4ed`;
- SGLang `4024710430a696b93f0d8347a2b484425aa091a7`.

The evidence commit descends from those revisions. No branch was pushed.
