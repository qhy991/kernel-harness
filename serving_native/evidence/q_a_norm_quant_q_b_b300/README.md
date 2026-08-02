# GLM-5.2 q_a normalization/quantization producer fusion on B300

This directory records the source proof, isolated Harness gate, production CUDA
Graph traces and fixed-KV serving result for:

`strided q_a view -> RMSNorm -> FP8 group quant -> {q_b DeepGEMM, DSA BF16}`

The source tensor is `qkv_a[:, :2048]`, a non-contiguous H=2048 view with row
stride 2624. The normalized BF16 output is live: it feeds the DSA indexer while
the FP8 value and packed UE8M0 scale feed q_b DeepGEMM. The implementation fuses
the two producers but deliberately leaves both consumers outside the kernel.
A conventional q_b N-tile prologue is invalid because N=16384 would repeat the
same row normalization and quantization for every output tile.

## Isolated production-contract gate

The additive Harness task `q_a_norm_quant_q_b_b300_decode` covers M
`{1,2,4,8,12,16}`, H=2048, physical stride 2624, group size 128 and exact BF16,
FP8 and packed-scale output ABIs. Formal repeat-10 run
`20260802T113305Z-3a9877` is `OFFICIAL`, wins 6/6 shapes, has no regressions and
reports 1.6786x geomean with 1.6608x minimum conservative speedup. Timed and
unseen-seed correctness are exact. See `harness-full-repeat10-20260802.json` and
`harness-audit-20260802.txt`.

This gate proves that the producer kernel is worthwhile and correct in
isolation. It does not prove that changing its launch position preserves useful
q_b/DSA overlap.

## Production dependency and scheduling audit

The stock graph has 78 source-proven instances per replay. Paired nsys analysis
shows that replacing RMSNorm plus quant with the fused producer removes exactly
78 graph nodes. In the final v2 trace, the two-node boundary p50 falls from
4.256 us to 3.936 us (1.0813x, 0.320 us/context), while rank-median full-graph
p50 improves by 108.96 us (about 0.419%). See
`nsys-v2-boundary-paired-20260802.json`.

The first production schedule was a necessary negative experiment. It kept q_b
submission first after deleting the standalone quant launch. Of the 78 layers,
21 produce a new DSA branch and 57 reuse top-k state. In those 21 layers the
heavy q_b kernel moved ahead of DSA, DSA p50 duration grew from 6.048 us to
11.136 us, and the two-branch tail grew from 15.712 us to 17.248 us. The
unprofiled serving median regressed by about 0.20%. See
`nsys-v1-branch-overlap-20260802.json` and `e2e-v1-summary-20260802.json`.

The final v2 schedule submits the DSA indexer first only when the exact fused
producer path is selected, then submits q_b DeepGEMM. This removes the harmful
resource-contention inversion, though the local q_b/DSA branch no longer overlaps
and q_b starts later. The authoritative result is therefore the complete graph
and unprofiled fixed-KV serving A/B, not the local branch duration alone.

## Fixed-KV serving result

The production lane uses real GLM-5.2 FP8 weights, 8xB300, TP8/DP8/EP8,
32K KV cache per request, global BS=128 (local M=16), 240 output tokens and
0.998 measured prefix-cache hit rate. No profiler is attached. The order-balanced
sequence is five stock-before runs, five candidate-v2 runs and five stock-after
runs.

Candidate-v2 median ITL is 27.6208 ms. Stock-before, stock-after and pooled-stock
medians are 27.6921, 27.6492 and 27.6679 ms respectively. The conservative
stock-after comparison is 1.00103x (+0.103%, 28.33 us/token saved); the
conservative mean comparison is 1.00094x (+0.094%, 26.08 us/token saved). The
direction is positive under both run orders, but the gain is small, so the
provider remains opt-in/default-off pending broader replication or removal of
runtime-JIT overhead. Exact samples and statistics are in
`e2e-v2-order-balanced-summary-20260802.json`.

## Reusable conclusions

- Trace dependencies upward from both outputs of a multi-consumer producer;
  adjacency alone is insufficient.
- Reject producer work in an N-tiled GEMM prologue unless once-per-row execution
  is proved.
- After deleting a launch, re-audit the order and overlap of all heavy sibling
  kernels before accepting the fusion.
- Use exact node removal and boundary timing for mechanism proof, then an
  order-balanced, no-profiler fixed-KV A/B for the serving decision.

These conclusions are also stored independently as recipes 51, 52 and 53 so an
agent can execute them one at a time.
