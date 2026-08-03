# Post-attention norm/router B300 evidence

This directory freezes the production evidence used to define
`post_attn_norm_router_b300_decode`. It is a compute-only boundary before DeepEP:

`o_proj output + residual -> fused_add_rmsnorm -> BF16 router projection -> split-K reduce -> sigmoid/correction/top-8`

## Stock critical boundary

`post-attn-norm-router-stock-characterization-20260803.json` comes from the real
eight-rank fixed-KV production trace at local M=16. It aligns 46 complete graph
replays on every rank and contains 75 sparse-layer contexts per replay, or 27,600
boundary samples. The four stock kernels overlap through PDL:

| component | p50 | p90 |
|---|---:|---:|
| fused add+RMSNorm | 4.544 us | 4.928 us |
| nvjet router projection | 4.544 us | 4.704 us |
| split-K reduction | 2.944 us | 3.168 us |
| router top-k | 3.680 us | 3.808 us |
| complete norm-through-top-k boundary | 12.257 us | 12.800 us |

The median gaps are -0.800, -1.472 and -1.088 us, so summed kernel durations are
not removable latency. A candidate must beat the 12.257 us wall-clock boundary.

`o-proj-norm-stock-characterization-20260803.json` records the preceding
o_proj-to-normalization boundary across all 78 layers. Its p50 is 30.368 us; o_proj
itself is 26.401 us and the fused normalization is 4.544 us, with a -0.640 us gap.

## Rejected accumulation shortcut

`o-proj-residual-accum-numerics-20260803.json` tests the tempting lower-risk path:
use SM100 DeepGEMM TMA reduction-add to accumulate o_proj into the BF16 residual,
then normalize the stored residual. At M=16 the residual is byte-exact, but the
normalized BF16 differs in 20,488/98,304 elements (max abs 0.015625), so the route
is rejected before timing.

The cause is source-proven in FlashInfer 0.6.11.post1
`norm/kernels/fused_add_rmsnorm.py:381-408`: both BF16 inputs are promoted to FP32;
the kernel forms `h` in FP32, stores a separately rounded BF16 residual, and reduces
`h*h` from the unrounded FP32 value. A later RMSNorm that reloads only the BF16
residual cannot reconstruct the normalized output.

## Cooperative-megakernel constraint

`o-proj-launch-resources-20260803.json` records the exact production o_proj launch:
148 CTAs in 74 two-CTA clusters on 148 SMs, with 230,188 bytes dynamic shared memory
per CTA and 74 maximum active clusters. The observed launch is all-resident, but it
is already close to the shared-memory ceiling. A true o_proj-to-RMSNorm megakernel
must carry the pre-round FP32 state and re-prove candidate residency; adding a
grid-wide barrier to the current launch by inspection is unsafe.

The stronger first implementation target is therefore the 12.257 us
post-attention norm/router region. It does not cross DeepEP synchronization and can
delete the FP32 Mx256 logits plus launch/reduction boundaries while still emitting
byte-exact normalized BF16 and residual tensors for the expert branches.

## Harness graph control

`harness-eager-identity-false-win-20260803.json` is the failure that motivated the
task-specific graph lane: a direct-spelled identity candidate falsely won all six
eager shapes at 1.1218x geomean. `harness-graph-identity-balanced-20260803.json`
captures separate R->C and C->R graph banks, checks both captured outputs, and
returns 0 wins, 0 regressions and 6 neutral shapes at 1.0081x geomean. The formal
threshold is 1.03x conservative speedup.

## Megakernel probes

`harness-coop-v1-m1-probe-20260803.json` is a numerically correct 256-CTA
cooperative kernel. Its occupancy assertion passes, but two whole-grid barriers
produce 20.704 us versus 8.672 us stock at M1.

`harness-atomic-v2-best-m1-probe-20260803.json` replaces grid barriers with the
documented last-block reduction pattern: every expert publishes one logit, fences,
and increments a persistent counter; the last CTA performs top-k. It remains a
clear regression at 10.689 versus 8.608 us. The node-level profile
`atomic-v2-graph-nodes-20260803.nsys-rep` contains 100 replays per arm:

| kernel | median |
|---|---:|
| stock dsv3 router GEMM | 1.824 us |
| stock Triton top-k | 2.560 us |
| fused atomic router/top-k | 6.080 us |

`harness-atomic-fast-exp-m1-probe-20260803.json` records the attempted approximate
sigmoid follow-up; it is also rejected. `megakernel-probe-summary-20260803.json`
is the compact machine-readable decision record.

These negative probes predate the Harness source-bundle fix, so their result JSON
hashes name only `candidate.py`; none is promotion-eligible. Current runs freeze
and hash sibling `.cu`/`.cuh`/C++ sources and persist them under
`candidate_bundle/`. `harness-source-bundle-validation-20260803.json` is the
post-fix B300 validation: it freezes three source files, records bundle SHA-256
`02785abf9960d2d31cc1bdaa0d2eca11c463a7dbf96ffccaf1efa5e74f29ac79`,
and passes the result audit without errors or warnings.
