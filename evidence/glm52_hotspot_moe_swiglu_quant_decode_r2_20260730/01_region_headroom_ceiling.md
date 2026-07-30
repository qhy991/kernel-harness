# Round-2 region headroom: measured ceiling of the activation/quant node

CPU audits and one B200 lease (`GPU-30b619de-87f2-1862-0d07-a595da8fe417`,
allocated through `with_hotspot_gpu.sh`).

## Question

Goal-25 built a correct fused SwiGLU + packed-UE8M0 activation/quant kernel that
wins the CUDA-graph **leaf** by 1.51-1.64x, yet the mandatory
`stock W13 -> act/quant -> stock W2` **containing region** stalled at
1.017-1.020x and failed 10/10 candidate lanes. Round-2 is a region rescue with
W13 and W2 frozen stock.

Before building another activation kernel, measure the region's Amdahl ceiling
on the current checkout: **if the activation node cost zero, would the region
clear 1.03?** That number bounds every activation-only identity — Triton, CUDA,
PDL/epilogue repacking, any launch geometry — because none of them can be
cheaper than not running at all.

## Method

`serving_native/moe_swiglu_region_ceiling_probe.py`, one process per bucket:

- reference arm — `W13 -> stock act/quant -> W2`, captured CUDA graph;
- **ceiling arm (control, never a candidate)** — `W13 -> W2`, the activation node
  simply absent. W2 consumes a frozen `down_input`/`down_input_scale` pair
  produced by one genuine stock activation call before capture, so the packed
  ABI is identical and only freshness differs. Its numerics are stale by
  construction, so it can never be promoted; FP8 GEMM latency is operand-value
  independent.

Capture order is itself a systematic effect — a first, unbalanced probe measured
the third capture of the *same* callable running ~0.7% slower than the first. The
recorded run therefore mirrors the harness runner's balanced plan (captures
R, C, C, R with each arm round-robining its two graphs), which recentres the
identity control to within ±0.4%.

Three independent alternating series per bucket, 40 AB/BA pairs each, all four
required estimators recomputed from raw ordered pairs by the CPU-tested
`moe_w2_graph_only_gpu_contract._estimates`.

Frozen semantic mode: `SGLANG_MASKED_GEMM_FAST_ACT=0`,
`SGLANG_OPT_USE_JIT_EP_ACTIVATION=1`, `SGLANG_DEEPGEMM_PDL=1`,
`SGLANG_GLM52_OPT=0`.

## Graph topology (identical in all four buckets)

| Arm | Kernel nodes |
| --- | --- |
| reference | `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` grid `[148,1,1]` → `silu_mul_quant_varlen_kernel<1,1,0,1,0>` grid **`[8192,1,1]`** block `[256,1,1]` → `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` grid `[148,1,1]` |
| ceiling | the same two DeepGEMM nodes, nothing else |

Total graph nodes are 3 and 2 — no copy, memset, or adapter node in either arm.
The stock activation is the PDL-enabled packed-UE8M0 specialization
(`kScaleUE8M0=1, kTransposed=1, kSwizzle=0, kUsePDL=1, kApplySwigluLimit=0`) and
it launches **8192 CTAs for 128/256 live rows**.

## Result — the ceiling fails the gate

`worst` is the minimum of pooled / order-balanced / AB-median / BA-median across
all three series, which is exactly what the plan's gate tests.

| Bucket | region p50 (us) | ceiling p50 (us) | best estimator | **worst estimator** | ≥1.03? |
| --- | ---: | ---: | ---: | ---: | --- |
| M16/em4 | 221.0–224.5 | 215.1–218.0 | 1.030553 | **1.027035** | no |
| M16/em5 | 221.4–225.0 | 215.3–217.5 | 1.035838 | **1.028162** | no |
| M32/em8 | 222.2–225.5 | 216.1–218.8 | 1.033875 | **1.024749** | no |
| M32/em9 | 221.3–224.2 | 214.9–216.6 | 1.035764 | **1.030086** | marginal |

Identity control (two reference captures against each other), all buckets:
pooled/order-balanced in **[0.99745, 1.00406]** — a ±0.4% noise band.

Component decomposition from independently captured single-node graphs
(each carries ~5 us of per-graph replay overhead, so these are upper bounds on
device time): W13 ≈ 139–140 us, activation ≈ 11.9–12.6 us, W2 ≈ 79–81 us.
Subtracting the shared replay overhead reconciles to an in-region activation
cost of **≈ 6.1–7.5 us out of ≈ 221 us, i.e. ~3.1% of the region**.

## What this means

Deleting the activation node outright — the strict upper bound on every
activation-only identity — **fails the required per-series four-estimator 1.03
gate in three of the four required buckets**, and clears it in the fourth by
0.0009x, which sits inside the ±0.4% identity-control band.

Arithmetic: the region is ~221 us and the activation contributes ~7 us. Reaching
1.03 needs ~6.4 us removed, i.e. **≥ ~92% of the activation's in-region cost**.
The best kernel this campaign has ever produced (Goal-25 `cuda_valid_cta`,
2.527 us vs 7.583 us stock) removes ~64%, which is why Goal-25 landed at
1.017-1.020x. Closing the remaining gap would require an activation node costing
≲0.5 us, below the plausible floor for a dependent graph node that must still
read 1.31 MB after one HBM round trip.

Overlap does not escape this bound: a PDL/epilogue-repacking candidate still
occupies a node in the same serial `W13 → act → W2` dependency chain, so its
region time cannot fall below the ceiling arm, which has no activation work at
all.

The only lever that could beat this ceiling is moving the activation *out* of its
own node — a W13-epilogue or W2-prologue fusion that also eliminates the BF16
intermediate. This plan freezes both GEMMs stock for attribution, so that route
is out of scope here and is recorded as the sole remaining direction for any
future round.

## Consequence for this round

Hypothesis (1) — region-tax reduction via launch/grid/epilogue packing — has no
region headroom to recover, so the plan's own stopping rule ("one alternate
Triton/CUDA tile only if (1) shows clear region headroom") forbids a second
identity. One region-oriented identity is still built and measured so the
disposition rests on a measured attempt on this checkout, not on prior evidence
alone.

## Artifacts

- `evidence/ceiling_probe_balanced/ceiling_em{4,5,8,9}.json` — raw ordered
  samples, per-series estimators, graph node identities, provenance.
- `evidence/ceiling_probe/ceiling_em{4,5,8,9}.json` — the earlier unbalanced
  probe, retained because it is what exposed the capture-order effect.
- `evidence/run_ceiling_probe.sh` — exact invocation.
