# Measurement and acceptance status

The locked local campaign completed all 215 fixed manifest rows with zero
failures and zero skips. Its strict reducer passed with zero errors and six
warnings limited to optional graph-profile NVTX GPU-projection CSV column
detection. CUDA-event samples in the schema-3 runner JSON are the latency
authority; Nsight Systems values below are decomposition diagnostics only.

`<campaign>` below means:

```text
/home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/artifacts/moe_w2_decode_pack_launch_20260722_a
```

The authoritative index is `<campaign>/campaign_summary.json` (SHA256
`e1ec90368230b9dd2a5c5f271a4f23e164db757f86b43e50bc2a519cd13bc9e4`).
The fixed manifest is `<campaign>/manifest.tsv` (215/215 rows, SHA256
`d66b5268db5887a15d92cde9cfc658c0aafcb9a2004e72de29767d5c069aa42e`).
Every `{1,2,3}` result reference below denotes the three separately retained
trial JSON files, not an average of trial medians.

## Provenance

| Field | Evidence |
|---|---|
| Campaign | `<campaign>`; 150 schema-3 runner reports, 26 schema-2 graph reports, 30/30 `.nsys-rep` files, and 42 pooled groups |
| Kernel-Harness | clean `eeef4597c86088af28b3f340016a579a15e3f028`, branch `goal/glm52-prod-06-moe_w2_decode_pack_launch`; `<campaign>/logs/source_provenance.log` |
| SGLang | clean `5fefdc10f4462fca3a3358737f25794aaebfc4eb`, same goal branch; `<campaign>/logs/source_provenance.log` |
| Hardware/runtime | four visible NVIDIA B200/SM100 GPUs; Python 3.12.13; torch `2.11.0+cu130`; CUDA 13.0; `<campaign>/logs/check_env.log` and runner provenance |
| DeepGEMM/PDL | installed `deep_gemm` 0.1.4; requested/resolved/setter-called PDL all `true`; package and policy paths are in every applicable runner JSON |
| Native W2 scale ABI | activation data `[32,1024,2048]` FP8; activation scale `[32,1024,4]`, stride `[4096,1,1024]`, `int32`; weight scale `[32,6144,4]`, stride `[24576,1,6144]`, `int32`; `native_packed_int32_ue8m0=true`, `online_w2_scale_adapter_required=false`; `<campaign>/results/moe_w2_handoff_decode_m16_current_source_m5_trial1.json` |
| DeepEP | stock overlay extension SHA256 `3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0`; one-process import probe records four visible devices and device 0 in `<campaign>/runtime_probe.json`; four-rank execution/import evidence is in the EP4 schema-3 records |
| Physical topology | GPUs 0--3 are mutually connected by NV18, one NUMA domain; UUIDs, idle boundary clocks, power, and temperature are in `<campaign>/logs/nvidia_smi_topology.log` and `nvidia_smi_state{,_end}.log` |
| Nsight Systems | 2025.6.3.541; `<campaign>/logs/source_provenance.log` |

The campaign did not separately record a driver-version string. This omission
does not change any measured comparison, but it is disclosed rather than
backfilled from a different time window.

## Stock component and handoff baselines

Values are pooled p50 milliseconds over the raw rank-max CUDA-event samples
from all three trials.

| Bucket | W13 | SwiGLU+quant | isolated W2 | timed handoff | Three-trial source sets |
|---|---:|---:|---:|---:|---|
| M16 | 0.1506 | 0.0345 | 0.0910 | 0.1348 | `results/moe_w13_grouped_decode_m16_trial{1,2,3}.json`; `moe_swiglu_quant_decode_m16_trial{1,2,3}.json`; `moe_w2_grouped_decode_m16_trial{1,2,3}.json`; `moe_w2_handoff_decode_m16_trial{1,2,3}.json` |
| M32 | 0.1506 | 0.0260 | 0.0896 | 0.1314 | matching `*_decode_m32_trial{1,2,3}.json` sets |

Those rows preserve the plan-fixed 4/8 catalogue. The current checkout's
source formula yields 5/9; those probes remain separately named:

| Bucket | Source `expected_m` | isolated W2 | timed handoff | compute region without DeepEP | Three-trial source sets |
|---|---:|---:|---:|---:|---|
| M16 | 5 | 0.0910 | 0.1327 | 0.2626 | `results/moe_w2_grouped_decode_m16_current_source_m5_trial{1,2,3}.json`; `moe_w2_handoff_decode_m16_current_source_m5_trial{1,2,3}.json`; `moe_compute_region_decode_m16_current_source_m5_trial{1,2,3}.json` |
| M32 | 9 | 0.0911 | 0.1241 | 0.2492 | matching `*_decode_m32_current_source_m9_trial{1,2,3}.json` sets |

## Launch and allocator decomposition

All 24 non-graph runner profiles had correlated NVTX sample windows (156 windows
total): 14 single-GPU handoff, four compute-region, and six EP4 profiles. None
contained a CUDA API call whose name begins `cudaMalloc` or `cudaFree`. In the
14 handoff profiles, the timed device sequence is the fused SwiGLU/quant kernel
followed by the SM100 DeepGEMM grouped-W2 kernel; the two-kernel execution sum
stays near 81--82 microseconds across the reported current-source arms. This
rules out those counted runtime-allocation calls in the measured steady state;
it does not claim the absence of `cuMem*` driver calls or host-side allocator
bookkeeping.

The table reports median Nsight window / CUDA API / kernel / positive
inter-kernel-gap time in microseconds for the current-source probes:

| Bucket and arm | Reference | Candidate | Observation | Profiler artifact |
|---|---|---|---|---|
| M16 direct floor | 202.621 / 82.916 / 82.336 / 43.744 | 197.987 / 86.633 / 81.792 / 35.968 | same kernels; lower host/inter-kernel gap, zero counted `cudaMalloc*`/`cudaFree*` calls | `profiles/direct_moe_w2_handoff_decode_m16_current_source_m5.nsys-rep` |
| M32 direct floor | 199.175 / 84.312 / 82.015 / 63.296 | 179.112 / 85.547 / 81.440 / 34.176 | same kernels; lower host/inter-kernel gap, zero counted `cudaMalloc*`/`cudaFree*` calls | `profiles/direct_moe_w2_handoff_decode_m32_current_source_m9.nsys-rep` |
| M16 reached registry | 221.974 / 86.235 / 80.704 / 59.136 | 224.072 / 74.005 / 82.336 / 63.232 | registry arm adds gap and does not change kernel work | `profiles/registry_moe_w2_handoff_decode_m16_current_source_m5.nsys-rep` |
| M32 reached registry | 186.242 / 83.492 / 80.383 / 43.424 | 202.258 / 80.881 / 81.503 / 56.640 | registry arm adds gap and does not change kernel work | `profiles/registry_moe_w2_handoff_decode_m32_current_source_m9.nsys-rep` |

The reuse profiles likewise contain zero counted `cudaMalloc*`/`cudaFree*`
calls and no stable gap reduction: M16 reference/candidate gaps are
41.760/46.464 microseconds and M32
gaps are 43.743/41.792 microseconds. See
`profiles/reuse_moe_w2_handoff_decode_m{16_current_source_m5,32_current_source_m9}.nsys-rep`.

## EP4 communication diagnostic

These are pooled p50 milliseconds from the four-rank diagnostic lane. EP4 uses
64 local experts, expert slab 512, and composed-region `expected_m=3/5`; it is
not the EP8-local 32-expert, slab-1024 contract. These values are not EP8
estimates and carry no production acceptance value.

| Bucket | LL dispatch | LL combine | lower-level eager no-overlap composition | Three-trial/profiler evidence | Verdict |
|---|---:|---:|---:|---|---|
| M16 | 0.0600 | 0.0722 | 0.6014 | `results/ep4_deepep_ll_{dispatch,combine,moe_region}_decode_m16_trial{1,2,3}.json`; matching `profiles/*.nsys-rep` | `diagnostic_ep4_*` only |
| M32 | 0.0556 | 0.0543 | 0.6234 | matching M32 result sets and profiler reports | `diagnostic_ep4_*` only |

All 24 EP4 schema-3 reference records completed. The eight composed-region records
also pass fresh-repeat allclose plus handle, token-count, local-expert, and
packed-scale validation. Dispatch/combine component records do not claim that
fresh-repeat region check. The composed probe uses raw DeepEP buffer calls and
eager no-overlap compute, not the production dispatcher split phases or
`DecodeCudaGraphRunner`.

The 24 records comprise 18 three-trial results plus six profiler-companion
runner JSONs; the eight composed-region records are six trials plus two profiler
companions. M32 combine is noisy (pooled p95 0.8483 ms and trial-1 median
0.2586 ms), so its 0.0543 ms pooled p50 is reported only as a diagnostic
distribution, not a stable communication floor.

## Candidate comparison

Values are pooled p50 milliseconds and paired p50 speedup over 30 alternating
samples. All runner candidate and post-timing fresh-input correctness checks
passed. Applicable five-replay handoff graph checks also passed; they poison
outputs, alternate inputs, and use a fresh stock eager oracle. These remain
single-GPU component results.

The isolated grouped-W2 comparisons are neutral:

| Contract | Bucket | Candidate | Ref | Cand | Paired speedup | Three-trial result set |
|---|---|---|---:|---:|---:|---|
| plan 4/8 | M16 | direct launch | 0.0893 | 0.0902 | 0.9989 | `results/direct_moe_w2_grouped_decode_m16_trial{1,2,3}.json` |
| plan 4/8 | M32 | direct launch | 0.0910 | 0.0902 | 1.0007 | matching M32 files |
| current 5/9 | M16 | direct launch | 0.0893 | 0.0901 | 1.0002 | `results/direct_moe_w2_grouped_decode_m16_current_source_m5_trial{1,2,3}.json` |
| current 5/9 | M32 | direct launch | 0.0898 | 0.0901 | 1.0011 | matching M32/M9 files |
| plan 4/8 | M16 | reached registry | 0.0897 | 0.0892 | 1.0023 | `results/registry_moe_w2_grouped_decode_m16_trial{1,2,3}.json` |
| plan 4/8 | M32 | reached registry | 0.0899 | 0.0898 | 0.9991 | matching M32 files |
| current 5/9 | M16 | reached registry | 0.0894 | 0.0894 | 1.0004 | `results/registry_moe_w2_grouped_decode_m16_current_source_m5_trial{1,2,3}.json` |
| current 5/9 | M32 | reached registry | 0.0911 | 0.0910 | 1.0009 | matching M32/M9 files |

The timed handoff comparisons are:

| Contract | Bucket | Candidate | Ref | Cand | Paired speedup | Decision | Three-trial result set; graph report |
|---|---|---|---:|---:|---:|---|---|
| plan 4/8 | M16 | direct launch floor | 0.1404 | 0.1213 | 1.0902 | useful floor; non-promotable wrapper bypass | `direct_moe_w2_handoff_decode_m16_trial{1,2,3}.json`; `graph_direct_moe_w2_handoff_decode_m16.json` |
| plan 4/8 | M32 | direct launch floor | 0.1340 | 0.1225 | 1.0672 | useful floor; non-promotable wrapper bypass | matching M32 files |
| plan 4/8 | M16 | output reuse floor | 0.1408 | 0.1359 | 1.0091 | below 3%; unsafe lifetime | `reuse_moe_w2_handoff_decode_m16_trial{1,2,3}.json`; `graph_reuse_moe_w2_handoff_decode_m16.json` |
| plan 4/8 | M32 | output reuse floor | 0.1263 | 0.1275 | 1.0135 | below 3%; unsafe lifetime | matching M32 files |
| plan 4/8 | M16 | reached registry integration | 0.1450 | 0.1567 | 0.9017 | reject; slower | `registry_moe_w2_handoff_decode_m16_trial{1,2,3}.json`; `graph_registry_moe_w2_handoff_decode_m16.json` |
| plan 4/8 | M32 | reached registry integration | 0.1344 | 0.1541 | 0.8827 | reject; slower | matching M32 files |
| current 5/9 | M16 | direct launch floor | 0.1285 | 0.1193 | 1.0821 | useful floor; non-promotable wrapper bypass | `direct_moe_w2_handoff_decode_m16_current_source_m5_trial{1,2,3}.json`; matching graph report |
| current 5/9 | M32 | direct launch floor | 0.1272 | 0.1188 | 1.0857 | useful floor; non-promotable wrapper bypass | matching M32/M9 files |
| current 5/9 | M16 | output reuse floor | 0.1412 | 0.1397 | 1.0333 | unsafe; p10 0.9594 and zero counted `cudaMalloc*`/`cudaFree*` calls | `reuse_moe_w2_handoff_decode_m16_current_source_m5_trial{1,2,3}.json`; matching graph report |
| current 5/9 | M32 | output reuse floor | 0.1233 | 0.1217 | 1.0024 | below 3%; unsafe lifetime | matching M32/M9 files |
| current 5/9 | M16 | reached registry integration | 0.1298 | 0.1418 | 0.8942 | reject; slower in all three trials | `registry_moe_w2_handoff_decode_m16_current_source_m5_trial{1,2,3}.json`; matching graph report |
| current 5/9 | M32 | reached registry integration | 0.1311 | 0.1449 | 0.9039 | reject; slower in all three trials | matching M32/M9 files |

The direct candidate deliberately omits the SGLang compile hook, registry and
configuration dispatch, active overlap/recipe handling, and overlap return
contract. It therefore measures a lower bound, not a deployable implementation.
The reached registry arm is the serving-safe configuration attempt: 30 registry
command logs contain 60 emitted hit lines, and the two current-source registry
profiles contain the exact `moe_masked:moe_down_proj:decode:m16|m32` NVTX range.
Its wrapper fails closed for overlap and recipe-bearing calls. Paired speedups
were only 0.8827--0.9039, so no bucket is enabled.

## Acceptance matrix

| Gate | Local status | Production consequence |
|---|---|---|
| Static/runtime reachability and packed-scale ABI | Passed locally: production symbol mapping plus live single-GPU packed FP8/`int32` UE8M0 handoff; no online W2 adapter. | Rejects the synthetic float-scale pack direction. Deployed EP8 reachability still needs the external trace. |
| Plan 4/8 vs current-source 5/9 `expected_m` | Divergence measured under distinct workload names; current checkout is 5/9 by source formula. | External EP8 runtime must resolve the deployed value; neither contract is relabelled. |
| Single-GPU local correctness and paired timing | Passed locally: 150 total schema-3 reports. The 70 candidate-exercising reports (60 three-trial comparisons plus 10 profiler companions) pass candidate and post-timing fresh-input checks; eight EP4 composed-region reports separately pass fresh-repeat validation. | Component evidence only; the remaining stock component records are not described as having candidate/fresh checks. |
| Hand-off allocation/launch profile | Passed locally: 24 correlated non-graph runner profiles, 156 windows, zero CUDA API calls named `cudaMalloc*`/`cudaFree*`; launch/gap overhead identified. Six additional graph profiles carry only the disclosed NVTX projection warning. | Output reuse is rejected; wrapper-bypass floor motivates only future production-owned work. |
| Repeated CUDA-graph capture/replay | All 26 local schema-2 checks passed, five replays each: 20 ordinary graph runs plus six profiler-companion graph runs. | Not the production SGLang decode graph and cannot promote a bucket. |
| ABI/overlap tests | Four mocked SGLang wrapper tests passed for plain-call routing with packed fixtures plus recipe/overlap fallback, signals, and return values. Live packed dtype/layout is separately proved by runner probes. | Any future candidate must keep these fail-closed boundaries. |
| Serving-safe source/config attempt | Reached registry hit and graph checks passed, but paired handoff speedups were 0.8827--0.9039. | Rejected; `SGLANG_GLM52_OPT=0` remains active. |
| EP4 dispatch/combine/composed diagnostic | Completed with 24 schema-3 records and six profiler reports. | Diagnostic only; never EP8 evidence. |
| Production DeepEP decode graph | EP8 production `DecodeCudaGraphRunner` was not exercised on this host; raw DeepEP graph capture was intentionally refused because it is not the production adapter. | Stock fallback required. |
| Exact EP8 overlap/full-region trace and timing | Externally blocked: host exposes only four GPUs. | Stock fallback required; no EP4 extrapolation. |
| Exact EP8 SGLang end-to-end/SLA | Externally blocked: host exposes only four GPUs. | Stock fallback required. |
| Resolved production SBO/TBO/return state | Source mapping and tests preserve the contract; local EP4 composition is deliberately eager/no-overlap. | Unknown or active overlap always selects stock. |

## Final policy

The local disposition is **no replacement**. Use stock
SGLang/DeepGEMM/DeepEP for M16, M32, and every other bucket. Resolve the file
named by `$SGLANG_GLM52_ENV_FILE`, the default
`/home/ubuntu/wwxq/cache/sglang/glm52_opt.env`, and the SGLang-repository
`glm52_opt/runtime.env` to OPT0 (or keep them absent), then keep
`SGLANG_GLM52_OPT=0`; the harness reference explicitly re-pins zero after
`ensure_glm52_env()`. No source candidate or registry bucket is enabled. The
direct-call speedup is not eligible because it drops production contracts, and
the reached fail-closed integration is slower. The unchanged external EP8
runbook remains mandatory before any future promotion; this campaign contains
no EP8, production decode-graph, full-overlap-region, or server end-to-end
evidence.
