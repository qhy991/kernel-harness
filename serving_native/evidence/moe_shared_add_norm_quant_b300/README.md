# Post-MoE scaled add + next RMSNorm + quant megakernel

This evidence follows the source-proven GLM-5.2 decode dependency upward from
the DeepEP combine output:

`shared expert + 2.5*routed expert -> residual add -> RMSNorm -> FP8 group quant`

The selected DeepGEMM MoE backend does not fold `routed_scaling_factor=2.5` into
top-k weights. Production therefore first materializes
`bf16(shared + 2.5*routed)`. The candidate reproduces that FMA and observable
BF16 round before adding the residual, and returns normalized BF16, updated BF16
residual, FP8 activation and packed column-major UE8M0 scale.

The first Harness result (`20260802T062316Z-f3dfe8`) omitted the routed coefficient
from both candidate and reference. Its reported 1.0326x result is semantically
invalid and superseded. The corrected `S=32768`, `M=1/2/4/8/12/16` run is
`20260802T085016Z-8f09be`; `audit_result.py` reports `OFFICIAL`. All four outputs
are exact on timed and unseen seeds, all six buckets win, geomean speedup is
2.4340x and minimum conservative speedup is 2.4045x.

Production integration exposed a second dependency branch. The FP8 projection
consumes `(fp8, packed_scale)`, while the parallel DSA indexer consumes exact
normalized BF16. The marked aggregate is now split at that branch instead of
being forwarded to both consumers. A launch-only 8xB300 preflight captured all
graph buckets and recorded exactly eight post-MoE selection logs.

The paired production nsys traces use real weights, TP8/DP8/EP8, DeepEP
low-latency, KV=32768, global BS=128/local M=16 and cache hit 0.998. There are 74
complete inter-layer contexts per replay:

| steady graph metric | stock | fused | change |
|---|---:|---:|---:|
| nodes/replay | 3,041 | 2,893 | -148 = 74x2 |
| boundary p50 | 7.008 us | 6.656 us | -0.352 us/layer, 1.0529x |
| boundary p90 | 7.328 us | 6.944 us | lower |
| rank-median full-graph p50 | 26.102 ms | 26.053 ms | -49.155 us, 1.00189x |

The three stock target kernels have p50 durations 2.080 us (scaled BF16 add),
4.224 us (add+RMSNorm) and 1.792 us (quant). Their durations overlap, so the valid
removable-time claim is the 7.008 us first-start-to-last-end span, not their sum.
The fused kernel has p50 6.656 us and p90 6.944 us over 27,824 samples.

The candidate nsys trace contains an every-fourth-replay tail isolated to
`replay_index % 4 == 1`. The unprofiled 40-sample graph-launch trace does not
reproduce a millisecond periodic tail: excluding the first call, host submission
is 22.602 us p50, 24.565 us p90 and 35.757 us p99. This rejects the nsys periodic
tail as a production optimization target; it does not replace device timing.

The final unprofiled five-run serving A/B is neutral:

| label | mean ITL | median ITL | stdev | min | max |
|---|---:|---:|---:|---:|---:|
| stock | 27.706 ms | 27.694 ms | 0.056 ms | 27.647 ms | 27.780 ms |
| fused | 27.754 ms | 27.667 ms | 0.218 ms | 27.631 ms | 28.142 ms |

The median delta is +0.027 ms (+0.10%, 1.0010x), almost exactly the nsys boundary
projection of `74x0.352 us = 26.048 us`, but the mean regresses because of one
slow serving sample. This is a proven device-region win and an end-to-end neutral
result. The candidate remains opt-in/default-off.

Files:

- `harness-summary-20260802.json`: corrected audited six-bucket summary.
- `harness-result-scaled-20260802.json`: raw corrected Harness result copy.
- `nsys-production-paired-scaled-20260802.json`: reusable paired graph comparison.
- `fusion-boundaries-production-{stock,fused}-20260802.json`: dependency-miner reports.
- `unprofiled-replay-trace-fused-20260802.json`: profiler-tail control.
- `e2e-fixed-kv-summary-20260802.{json,md}`: final five-run serving result.

Raw artifacts remain on B300-M2 at:

- `/mnt/b300-shared/home/qinhaiyan/wwxq/Kernel-Harness-moe-swiglu-b300-test/runs/glm52/moe_shared_add_norm_quant_b300_decode/20260802T085016Z-8f09be/`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/shared_add_norm_quant_b300_n5_s32768_final_20260802T0940Z/`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/nsys_post_moe_scaled_{stock,fused}_20260802T10{20,30}Z/`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/decode_graph_replay_post_moe_scaled_fused_20260802T1050Z/`
