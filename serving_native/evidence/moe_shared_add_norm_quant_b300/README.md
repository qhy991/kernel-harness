# Post-MoE three-input add + next RMSNorm + quant megakernel

This evidence follows the source-proven GLM-5.2 decode dependency upward from
the DeepEP combine output:

`shared expert + routed expert -> residual add -> RMSNorm -> FP8 group quant`

The stock path first materializes `bf16(shared + routed)`.  The candidate keeps
that intermediate BF16 rounding inside one CUDA kernel before adding the residual;
reassociating the three values in FP32 is not equivalent.  It returns every
observable downstream value: normalized BF16 for the DSA indexer, updated BF16
residual, FP8 activation, and the packed column-major UE8M0 scale.

The formal B300 Harness gate used the production decode context marker `S=32768`
and all local CUDA Graph buckets `M=1/2/4/8/12/16`.  Every output is exact,
including packed metadata bytes and a different post-timing seed.  Five shapes
win, none regress, one is neutral, and the geomean speedup is 1.0326x.  The
complete result is `OFFICIAL` under `audit_result.py`.

An adversarial review changed one low packed byte and separately compacted the
M=1 column-major scale view. The byte mutation and wrong stride were both
rejected. This also exposed why layout validation must run on the live candidate:
cloning a degenerate transposed reference tensor may compact its stride.

The process-local node trace removes host-dispatch ambiguity.  At M=16 the stock
CUDA Graph has three nodes and a 5.120 us p50 device span; the candidate has one
node and a 4.480 us p50 span.  The 0.640 us/layer saving agrees in direction and
scale with the Harness's 0.544 us median function saving.  Kernel durations in
the stock graph overlap in the trace, so their sum is diagnostic only and is not
used as the removable-time claim.

This is a region/device win, not an end-to-end result.  A 75-layer projection is
48 us/token (about 0.17% of a 27.7 ms TPOT). Production wiring now preserves the
split shared/routed values across the trivial SCATTERED layer boundary and
landed default-off in SGLang commit `f81935b09`. Unsupported topology, dtype,
phase, graph mode, consumer ABI, or build state materializes the exact stock
BF16 add before continuing. The candidate remains default-off until the
unchanged 8-rank, 32K-KV, global-BS-128/output-240 serving A/B passes.

Files:

- `harness-summary-20260802.json`: audited six-bucket formal result summary.
- `nsys-graph-comparison-20260802.json`: steady CUDA Graph node evidence.

Raw result and profiler artifacts remain on B300-M2 at:

- `/mnt/b300-shared/home/qinhaiyan/wwxq/Kernel-Harness-moe-swiglu-b300-test/runs/glm52/moe_shared_add_norm_quant_b300_decode/20260802T062316Z-f3dfe8/result.json`
- `/mnt/b300-shared/home/qinhaiyan/wwxq/bench_results/moe_shared_add_norm_quant_nsys_20260802/`
