# Measurement and acceptance status

This report intentionally starts without latency values. Populate a field only
from the cited serving-native RESULT_JSON (or, for kernel/API ordering, the
named profiler artifact). Preserve failed and skipped commands in the campaign
manifest instead of deleting them.

## Provenance

| Field | Evidence |
|---|---|
| Campaign directory | pending |
| Manifest | pending |
| Kernel-Harness commit/status | pending `source_provenance` log |
| SGLang commit/status | pending `source_provenance` log |
| B200/CUDA/driver/torch identity | pending `check_env` log and RESULT_JSON provenance |
| DeepGEMM module/version/PDL state | pending RESULT_JSON provenance |
| DeepEP module/extension hash | pending runtime probe, or explicitly unavailable |
| Physical topology | pending `nvidia_smi_topology` log |

## Stock component and handoff baselines

Each cell below must cite three JSON files. Report p50 from `reference`, retain
the raw samples in those files, and do not average trial medians.

| Bucket | W13 | SwiGLU+quant | isolated W2 | timed handoff | Source JSON |
|---|---:|---:|---:|---:|---|
| M16 | pending | pending | pending | pending | pending |
| M32 | pending | pending | pending | pending | pending |

The rows above are the plan-fixed 4/8 catalogue. Current-source
`*_current_source_m5/m9` W2, handoff, and compute-region probes must be reported
separately below; neither set may be silently relabelled as the other.

| Bucket | Source expected_m | isolated W2 | timed handoff | compute region without DeepEP | Source JSON |
|---|---:|---:|---:|---:|---|
| M16 | 5 | pending | pending | pending | pending |
| M32 | 9 | pending | pending | pending | pending |

## Launch/allocator decomposition

| Bucket | CUDA API/allocator observation | kernel sequence | launch/inter-kernel gaps | Profiler artifact |
|---|---|---|---|---|
| M16 | pending | pending | pending | pending |
| M32 | pending | pending | pending | pending |

## EP4 communication diagnostic

Dispatch/combine rows retain `diagnostic_ep4_not_production`; the composed row
retains `diagnostic_ep4_lower_level_eager_no_overlap`. It uses raw buffer calls,
not the production dispatcher split phases or graph adapter, and never
substitutes for EP8 acceptance.

| Bucket | LL dispatch | LL combine | lower-level eager no-overlap composition | Profiler artifacts | Verdict |
|---|---:|---:|---:|---|---|
| M16 | pending or unavailable | pending or unavailable | pending or unavailable | pending or unavailable | EP4 diagnostic only |
| M32 | pending or unavailable | pending or unavailable | pending or unavailable | pending or unavailable | EP4 diagnostic only |

## Candidate comparison

Every row must identify both the shape contract and diagnostic candidate; plan
4/8 and current-source 5/9 results are never merged.

| Contract | Bucket | Candidate | Reference p50 | Candidate p50 | Paired speedup | Correctness/graph | Source JSON |
|---|---|---|---:|---:|---:|---|---|
| plan catalogue 4/8 | M16 | direct launch floor | pending | pending | pending | pending | pending |
| plan catalogue 4/8 | M32 | direct launch floor | pending | pending | pending | pending | pending |
| plan catalogue 4/8 | M16 | output reuse floor | pending | pending | pending | pending | pending |
| plan catalogue 4/8 | M32 | output reuse floor | pending | pending | pending | pending | pending |
| plan catalogue 4/8 | M16 | reached registry integration | pending | pending | pending | pending | pending |
| plan catalogue 4/8 | M32 | reached registry integration | pending | pending | pending | pending | pending |
| current source 5/9 | M16 | direct launch floor | pending | pending | pending | pending | pending |
| current source 5/9 | M32 | direct launch floor | pending | pending | pending | pending | pending |
| current source 5/9 | M16 | output reuse floor | pending | pending | pending | pending | pending |
| current source 5/9 | M32 | output reuse floor | pending | pending | pending | pending | pending |
| current source 5/9 | M16 | reached registry integration | pending | pending | pending | pending | pending |
| current source 5/9 | M32 | reached registry integration | pending | pending | pending | pending | pending |

## Acceptance matrix

| Gate | Local status | Production consequence |
|---|---|---|
| Static reachability and packed-scale ABI | Established; see `reachability_and_contract.md`. | Narrows experiments; does not enable a replacement. |
| Plan 4/8 vs current-source 5/9 expected_m | Divergence established statically; separately named probes added. Current checkout is 5/9. | EP8 deployed-runtime validation remains external; 4/8 stays plan-only. |
| Single-GPU plan/current-source local-shape correctness and paired timing | Pending. | Component evidence only. |
| Hand-off allocation/launch profile | Pending. | Required before source/config optimization. |
| Repeated CUDA-graph capture/replay | Pending. | Failure or absence keeps stock fallback. |
| Production DeepEP decode-graph adapter | Externally blocked with EP8/server lane; raw dispatcher capture is refused. | Local component graph pass cannot promote a bucket. |
| EP4 dispatch/combine diagnostic | Pending or unavailable. | Diagnostic only; cannot be relabelled EP8. |
| Exact EP8 full-region correctness/performance | Externally blocked: host has four GPUs. | Stock fallback remains active. |
| Exact EP8 server end-to-end acceptance | Externally blocked: host has four GPUs. | Stock fallback remains active. |
| Resolved production SBO/overlap state | Source predicts inactive DeepGEMM down-overlap on Blackwell, but the raw EP4 composition does not trace server resolution; installed DeepGEMM also lacks the active-overlap keywords. | Never drop overlap arguments; use stock for any active/unknown state. |

## Final policy

Until every production gate above has citable evidence, the only valid policy
is stock SGLang/DeepGEMM/DeepEP fallback for all production buckets. A local
M16/M32 component win or an EP4 diagnostic may justify an external EP8 rerun;
it may not weaken, bypass, or rename that rerun.
