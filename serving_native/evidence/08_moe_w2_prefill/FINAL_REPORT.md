# GLM-5.2 MoE W2 prefill optimization report

Status: local GPU campaigns pending the shared all-four-GPU lock. This document
is not a completion claim until the pending sections are replaced by audited
raw results.

## Outcome and reachability

The goal pivoted from the plan's stale masked-GEMM description to the callable
reached by current SGLang normal-DeepEP prefill. `DeepEPMode.AUTO` selects normal
dispatch for extend batches; `ep_scatter` produces a flat expert-major buffer
and row-wise `int32 m_indices`; W2 calls
`grouped_gemm_nt_f8f8bf16_contig`, which reaches
`deep_gemm.m_grouped_fp8_gemm_nt_contiguous`. The masked path and
`_varlen_deep_gemm_silu_mul_quant` belong to low-latency decode. The complete
source trace is in [reachability.md](reachability.md).

No production replacement is enabled. The generic SGLang wrapper has an
opt-in, keyword-only PSUM control boundary, but every existing production
caller continues to issue the stock call. The exact enable/fallback contract is
in [final_policy.md](final_policy.md).

## Production ABI and evidence tier

The new `moe_w2_grouped_prefill_m4096` workload preserves the normal prefill W2
packed ABI: 32 local experts, K=2048, N=6144, FP8 E4M3 inputs, packed `int32`
UE8M0 scales, BF16 output, 128-row expert alignment, and no recipe override.
It replays one named rank from a deterministic EP8 router-contract fixture.

That fixture is explicitly
`provisional_ep8_router_contract_replay_not_live`. It is not checkpoint-derived
and cannot establish an actual EP8 expert distribution. The live/blocked fields
are separated in [shape_abi_capture_status.md](shape_abi_capture_status.md).

## Attempt

The primary attempt passes `ep_scatter`'s already-produced cumulative expert
endpoints to DeepGEMM's PSUM layout, uses `compiled_dims=nk`, expected M 1024,
and disables output-gap zeroing. It adds no timed pack, allocation, copy,
device-to-host read, or synchronization. Three bounded controls vary the
expected-M hint, gap zeroing, and fixed-M compilation. The full ABI guard is an
untimed, recorded preflight; incompatibility is an error rather than a silent
stock fallback.

Source analysis proves the same 128-row M-tile count for stock and PSUM on every
expert, so any benefit must come from endpoint lookup, validity/epilogue, or
layout traffic rather than fewer tensor-core tiles. See
[tail_schedule_analysis.md](tail_schedule_analysis.md) and
[attempt_ledger.md](attempt_ledger.md).

## Paired W2 result

Pending. Three identity controls and four PSUM variants must be populated only
from the locked JSON files summarized by [paired_w2_table.md](paired_w2_table.md).

## Profiler result

Pending. The same physical B200 campaign will preserve a paired Nsight Systems
trace, stock and PSUM full Nsight Compute reports containing PM sampling and
source counters, the fresh
lineinfo DeepGEMM JIT cache, CLI exports, and `ncu_report` analyses under
`profile/`. The final analysis must cover launch/latency, SOL, memory traffic,
occupancy, scheduler stalls, instruction/source evidence, and PM-sampling tail
behavior.

## Distributed region and end-to-end acceptance

The host has four B200s and no GLM-5.2 checkpoint. EP4 normal dispatch/combine
will be collected as a diagnostic only. Checkpoint-derived EP8 routing, the
eight-rank dispatch-to-combine region, and TP8/DP8/EP8 SGLang prefill remain
external acceptance gates and are never relabeled from EP4 or component data.
See [deepep_region_table.md](deepep_region_table.md),
[end_to_end_table.md](end_to_end_table.md), and
[external_validation_blocker.md](external_validation_blocker.md).

## Validation and provenance

CPU structural checks, the 40-workload serving-native selftest, Python syntax,
shell syntax, fixture replay, SGLang forwarding tests, diff checks, maintainer
review, model-PR history review, and a locked identity smoke pass. The exact
source, package, artifact, import, JIT-cache, and local-commit record is in
[source_build_record.md](source_build_record.md). Locked verifier and GPU
campaign results remain pending.

## Final disposition

Pending local component and profiler evidence. Regardless of a component
result, no candidate can be promoted on this host because the required
eight-rank containing-region and end-to-end gates are unavailable. Stock
contiguous W2 remains active unless a future conforming TP8/DP8/EP8 validation
passes every gate in [final_policy.md](final_policy.md).
