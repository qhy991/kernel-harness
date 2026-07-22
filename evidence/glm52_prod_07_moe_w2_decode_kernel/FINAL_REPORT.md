# GLM-5.2 production W2 decode optimization report

Date: 2026-07-22

> **DRAFT — not a completion report.** Paired GPU data and profiler artifacts
> are pending. No production-win or no-replacement disposition is claimed.

## Current outcome

**Disposition: PENDING.** No goal-07 W2 bucket is enabled, and stock
SGLang/DeepGEMM remains active for M16, M32, and every unsupported case. The
host has only four B200 GPUs, so it cannot pass the unchanged TP8/DP8/EP8
production-region and end-to-end gates. See
[`external_validation_blocker.md`](external_validation_blocker.md).

## Established reachability

Current GLM-5.2 source reaches W2 through DeepEP low-latency dispatch, fused W13,
fused SwiGLU plus packed UE8M0 quantization, and
`grouped_gemm_nt_f8f8bf16_masked`, followed by DeepEP combine. The leaf consumes
FP8 activations and weights, packed int32 UE8M0 scales, and writes BF16 output
for E32, slab1024, K2048, N6144.

The plan workloads use `expected_m=4/8` for local M16/M32. Current DeepEP source
adds one full denominator before integer division, producing 5/9 for exactly
divisible EP8 traffic. Explicitly named 5/9 probes preserve that finding without
changing or relabeling the plan's 4/8 workloads. The deterministic masks are
production-ABI test data, not a live EP8 router trace. Full details are in
[`reachability.md`](reachability.md).

Measurements are pinned to an isolated `sgl-deep-gemm==0.1.4.post1` overlay at
upstream commit `edcf77b276965de8f03cdc47c23f01b08bf7c7ab`; the shared venv is
not overwritten. The exact wheel, extension, CUTLASS/fmt submodules, and SM100
device-source hashes are in
[`stock_deep_gemm_provenance.json`](stock_deep_gemm_provenance.json).

## Evidence status

| Deliverable / gate | Status |
|---|---|
| Static current-source call trace and exact packed ABI | complete |
| Separate plan 4/8 and current-source 5/9 workloads | complete |
| Isolated post1 package/source/build provenance | complete |
| CPU overlap/recipe/fallback contract test | passed: 4 cases |
| Real runtime input/config/cache capture | PENDING |
| Three paired stock controls per workload | PENDING |
| Evidence-backed alignment or kernel attempt | PENDING |
| Nsight Systems and Nsight Compute diagnosis | PENDING |
| ptxas/PTX/SASS comparison | PENDING |
| >=3% paired p50 leaf win | PENDING |
| Fresh-input correctness and graph replay | PENDING |
| TP4/DP4/EP4 diagnostic | PENDING; cannot be relabeled |
| TP8/DP8/EP8 full MoE-region and SGLang end-to-end | BLOCKED on this host |
| Final production enablement | none; stock fallback active |

## Known contract boundary

Current Blackwell source disables routed W2 down-GEMM/combine two-stream
overlap, so the exact leaf reaches post1 without overlap arguments. The post1
grouped-masked Python signature nevertheless lacks `enable_overlap`,
`max_block_n`, and `signal`; this environment therefore cannot certify an
overlap-enabled lane. SGLang's CPU contract test verifies that recipe-bearing or
overlap-bearing calls bypass replacement and preserve the stock arguments, SM
scope, and return value. Runtime certification remains required.

## Pending results

| Workload | Stock p50 | Best candidate p50 | Paired p10 / p50 / p90 | Fresh correctness | Decision |
|---|---:|---:|---:|---|---|
| M16, plan `expected_m=4` | PENDING | PENDING | PENDING | PENDING | disabled |
| M16, current source `expected_m=5` | PENDING | PENDING | PENDING | PENDING | disabled |
| M32, plan `expected_m=8` | PENDING | PENDING | PENDING | PENDING | disabled |
| M32, current source `expected_m=9` | PENDING | PENDING | PENDING | PENDING | disabled |

Raw attempts and eventual decisions belong in
[`attempt_ledger.md`](attempt_ledger.md). The exact current and future fail-closed
policy is in [`enable_fallback_policy.md`](enable_fallback_policy.md). No pending
cell may be replaced from a one-off terminal timing or an unpaired run.
