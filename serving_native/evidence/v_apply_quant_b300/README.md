# V-apply BMM + packed quant before o_proj: production no-go

This directory closes the exact GLM-5.2 decode boundary

`BF16 V-apply BMM -> packed group-128 FP8 quant -> o_proj DeepGEMM`

on 8 x B300 with KV=32768, global BS=128 and steady local M=16.

The source path uses BF16 `torch.bmm`, not the similarly named FP8 helper. Its
`out=` argument is already a batch-major view whose parent is the required
`[M,16384]` activation, so there is no intervening transpose/copy kernel to delete.

The W8 fused producer was byte-exact and removed one graph node per layer (78 per
replay), but production nsys measured the true overlapped producer span at
7.296 -> 8.896 us and the producer-through-o_proj boundary at
33.280 -> 34.816 us. W4 reduced threads but worsened that boundary to 37.216 us.
The candidate is therefore a causal local regression and was not promoted to an
unprofiled end-to-end A/B.

The isolated CUDA Graph probe looked neutral (5.088 us stock boundary versus
5.056 us W8), demonstrating that an isolated graph without production PDL and
neighboring work can reverse the conclusion. The earlier Harness JSON reported a
1.2419x geomean `COMPLETE_WIN`, but its own protocol says `NO-CUPTI`; it used an
eager CUDA-event fallback and is retained here specifically as false-positive
evidence. The Harness now makes that timing backend probe-only.

Files:

- `isolated-and-production-summary-20260802.json`: compact causal decision and
  exact contract.
- `nsys-w8-paired-20260802.json`: W8 production graph and local-chain report.
- `nsys-w4-paired-20260802.json`: W4 production graph and per-rank replay report.
- `harness-event-fallback-false-positive-20260802.json`: historical diagnostic
  result that must not be cited as a win.

The full `.nsys-rep` and SQLite files remain on B300 under the source directories
recorded in the JSON rather than being copied into this repository.
