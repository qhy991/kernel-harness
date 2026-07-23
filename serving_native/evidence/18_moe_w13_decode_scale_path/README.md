# Goal 18: fused W13 decode scale path

This directory is the evidence index for the GLM-5.2 B200 fused-W13 decode
campaign. The production boundary is the complete
`DeepEP dispatch -> W13 -> SwiGLU+quant -> W2 -> DeepEP combine` region at
local decode M16 and M32. An isolated grouped-GEMM result is component
evidence only.

## Frozen scope

- Kernel-Harness worktree:
  `/home/qinhaiyan/glm52-goal-runs/18-moe_w13_decode_scale_path/kernel-harness`
- SGLang worktree:
  `/home/qinhaiyan/glm52-goal-runs/18-moe_w13_decode_scale_path/sglang`
- Target: B200/SM100, exact FP8 inputs with packed `torch.int32` UE8M0 scales.
- Production topology: one-node TP8/DP8/EP8.
- Locally available topology: four B200s. Every local EP4 result is diagnostic
  and is never relabeled as EP8.
- Reference policy: `SGLANG_GLM52_OPT=0`, with production PDL enabled before
  input setup and timing.

## Evidence map

- `reachability_and_contract.md`: current SGLang call chain, ABI, geometry, and
  graph/overlap boundary.
- `deepep_stock_build_record.md`: pinned stock DeepEP artifact and import
  provenance used only by the EP4 diagnostic.
- `hypotheses_and_attempts.md`: experiment ledger, including rejected
  non-deployable floors.
- `measurement_status.md`: which required lanes are locally measurable and
  which remain external.
- `ep4_diagnostic.md`: formal four-rank paired timing and full-region Nsys
  sequence/gap analysis, explicitly separated from EP8.
- `final_report.md`: no-replacement disposition, gate matrix, provenance, and
  exact stock-fallback policy.
- `validation.md`: final CPU, checksum, policy, clean-tree, and locked verifier
  results, including the advisory missing run-pointer caveat.
- `model_inventory.md`: configured-root evidence that the exact FP8 checkpoint
  needed for server acceptance is unavailable locally.
- `knowledge_entry.json`: validated draft for the append-only session record;
  it intentionally contains no frozen-task result numbers.
- `ep8_external_acceptance_runbook.md`: exact eight-rank lower-level and server
  acceptance procedure; the lower-level phase alone cannot promote a bucket.
- `raw/`: serialized paired component and EP4 campaign outputs.
- `../../../profile/moe-w13-decode-*20260723a/`: Nsight Systems/Compute
  reports and strict derived analysis.

## Current progress

The clean locked component campaign at `raw/component_20260723a` completed
110/110 manifest rows: 90 paired timing records and 20 graph checks. Its strict
reducer passed with zero errors. The safe registry arm is neutral at the
isolated W13 kernel but regresses both the W13 handoff and full local compute
region. The non-promotable direct-call ceiling improves the handoff by about 5%
but the containing local compute region by only about 2%, below the 3% gate.

The locked profiler campaign completed 10/10 Nsys reports and six exact-symbol
NCU captures. It proves that stock/direct/default/reuse/registry all launch the
same W13 kernel, with no timed pack, layout-conversion, allocation/free, or SM
reconfiguration. NCU identifies a one-wave DeepGEMM kernel at about 83% memory
throughput, limited by TMA/data-arrival and barrier waits rather than scale
work. See
`../../../profile/moe-w13-decode-profile-summary-20260723a/REPORT.md`.

The locked EP4 diagnostic completed 30/30 paired timing rows and two
full-region Nsys reports. Its strict timing and profile reducers both pass
with zero errors. The contract-dropping direct floor reaches `1.035463x` p50
at M16 but has a `0.947457x` p10; M32 reaches only `1.024553x`. The
serving-safe registry regresses to `0.908235x/0.925301x`. Every profiled rank
contains the unchanged seven-kernel dispatch/W13/SwiGLU/W2/combine sequence
with no scale-path work or material overlap.

The final disposition is **no replacement**. No bucket is enabled, SGLang
remains unmodified, and stock `SGLANG_GLM52_OPT=0` remains active. The exact
EP8 graph/overlap and FP8 server acceptance gates remain external and
unchanged.
