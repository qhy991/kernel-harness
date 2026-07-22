# Goal 06 final report

## Disposition

The locally reachable result is **no replacement**. Keep stock
SGLang/DeepGEMM/DeepEP for M16, M32, and every other bucket. Set
`SGLANG_GLM52_OPT=0` after GLM52 side-channel environment resolution. Ensure the
file named by `$SGLANG_GLM52_ENV_FILE`, the default
`/home/ubuntu/wwxq/cache/sglang/glm52_opt.env`, and the SGLang-repository
`glm52_opt/runtime.env` are absent or resolve to OPT0 so none can overwrite it
with an enabled value. No candidate or registry bucket is enabled.

This is not an EP8 production-acceptance claim. The host exposes four B200s, so
the unchanged eight-rank overlap, production decode-graph, five-stage region,
and server end-to-end gates remain externally blocked. The strict campaign
records each of those production-evidence fields as false. EP4 diagnostics are
not relabelled or extrapolated.

## What the campaign established

The single serialized all-GPU-lock campaign completed 215/215 fixed manifest
rows with zero failures or skips. Its strict reducer passed with zero errors:
150 schema-3 runner reports, 26 schema-2 graph reports, 30/30 Nsight Systems
reports, and 42 pooled groups. The six warnings concern only name-column
detection in optional graph-profile NVTX GPU-projection CSVs; all corresponding
schema-2 graph correctness checks pass.

Measured source state was clean Kernel-Harness
`eeef4597c86088af28b3f340016a579a15e3f028` and clean SGLang
`5fefdc10f4462fca3a3358737f25794aaebfc4eb`. Later documentation and knowledge
commits do not change that campaign provenance. The locked environment was four
NVIDIA B200/SM100 GPUs, torch `2.11.0+cu130`, CUDA 13.0, Python 3.12.13,
DeepGEMM 0.1.4 with PDL requested/resolved/set, and the pinned stock DeepEP
extension SHA256
`3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0`.
The driver-version string was not captured and is deliberately not backfilled.

The reached current-source handoff already supplies:

- FP8 activation data `[32,1024,2048]`;
- packed `int32` UE8M0 activation scale `[32,1024,4]`, stride
  `[4096,1,1024]`;
- packed `int32` UE8M0 W2 weight scale `[32,6144,4]`, stride
  `[24576,1,6144]`; and
- `online_w2_scale_adapter_required=false`.

There is no synthetic float-scale pack to remove. The plan 4/8
`expected_m` catalogue and current-source 5/9 formula were kept as distinct
workloads; deployed EP8 resolution remains an external trace requirement.

## Baseline and binding limit

Pooled stock p50 milliseconds over raw samples from three trials are:

| Contract | Bucket | W13 | SwiGLU+quant | isolated W2 | handoff | compute region without DeepEP |
|---|---:|---:|---:|---:|---:|---:|
| plan 4/8 | M16 | 0.1506 | 0.0345 | 0.0910 | 0.1348 | 0.2521 |
| plan 4/8 | M32 | 0.1506 | 0.0260 | 0.0896 | 0.1314 | 0.2541 |
| current 5/9 | M16 | — | — | 0.0910 | 0.1327 | 0.2626 |
| current 5/9 | M32 | — | — | 0.0911 | 0.1241 | 0.2492 |

All 24 non-graph runner profiles correlate 156 NVTX sample windows: 14
single-GPU handoff, four compute-region, and six EP4 profiles. None has a CUDA
API call whose name begins `cudaMalloc` or `cudaFree`. The 14 handoff profiles
show fused SwiGLU/quant followed by the same SM100 DeepGEMM grouped W2 kernel,
with about 81--82 microseconds of two-kernel execution in the reported
current-source arms. The removable-looking floor is host and inter-kernel gap
around that device work, not scale packing or a counted
`cudaMalloc*`/`cudaFree*` call. These exports do not establish the absence of
`cuMem*` driver calls or host-side allocator bookkeeping.

Nsight Compute/PTX/SASS analysis was not opened because no attempt changed the
device kernel: every measured arm reached the same grouped-W2 implementation,
and Nsight Systems directly addressed the launch/allocation hypothesis.

## Attempts and decisions

| Handoff attempt | Plan M16/M32 paired p50 | Current M16/M32 paired p50 | Decision |
|---|---:|---:|---|
| direct DeepGEMM launch floor | 1.0902 / 1.0672 | 1.0821 / 1.0857 | Diagnostic lower bound only. It bypasses the compile hook, registry/configuration policy, overlap, recipes, signals, and return contract. |
| pre-warmed output reuse | 1.0091 / 1.0135 | 1.0333 / 1.0024 | Reject. No counted `cudaMalloc*`/`cudaFree*` call was present, p10 falls below 1, M32 is neutral, and a process-global output is concurrency/stream/graph-instance unsafe. |
| reached fail-closed registry | 0.9017 / 0.8827 | 0.8942 / 0.9039 | Reject. Every handoff trial loses; registry integration adds host/inter-kernel gap without reducing grouped-W2 device work. |

The isolated grouped-W2 arms are neutral in every named contract:

| Isolated W2 arm | Plan M16/M32 | Current M16/M32 |
|---|---:|---:|
| direct | 0.9989 / 1.0007 | 1.0002 / 1.0011 |
| registry | 1.0023 / 0.9991 | 1.0004 / 1.0009 |

The handoff differences therefore come from host/wrapper/gap behavior around
the unchanged device kernel.

The direct floor's trial medians are above 1 for every contract and its local
correctness/graph checks pass, so it is useful evidence that wrapper/launch
headroom exists. It is still not a legal source optimization because it drops
required production behavior. The actual serving-safe configuration attempt
proves 60 hit lines across 30 command logs plus current-source registry NVTX
ranges, passes correctness and local graph replay, and is consistently slower
for the handoff while isolated W2 remains neutral.
That negative result is the binding no-replacement evidence.

All 60 three-trial candidate comparison reports pass candidate correctness and
the post-timing fresh-input check. All 26 local graph checks pass five
poisoned-output, alternating-input replays against a fresh stock eager oracle. They remain local
component graph evidence, not SGLang's production `DecodeCudaGraphRunner`.

## EP4 diagnostic

EP4 uses 64 local experts, slab 512, and composed-region `expected_m=3/5`, not
the EP8-local 32-expert, slab-1024 contract. Its pooled p50 milliseconds are:

| Bucket | dispatch | combine | lower-level eager no-overlap composition |
|---|---:|---:|---:|
| M16 | 0.0600 | 0.0722 | 0.6014 |
| M32 | 0.0556 | 0.0543 | 0.6234 |

All 24 EP4 schema-3 reference records completed: 18 three-trial results and six
profiler-companion runner JSONs. The eight composed-region records (six trials
plus two profiler companions) additionally pass fresh-repeat allclose and
validate handles, token counts, local experts, and packed scales. Raw DeepEP
buffer calls plus eager no-overlap compute do not reproduce the production
dispatcher, graph adapter, or overlap timeline. M32 combine is noisy (pooled
p95 0.8483 ms; trial-1 median 0.2586 ms), so its 0.0543 ms p50 is not treated
as a stable floor.

## Source and test outcome

No production default or operator implementation was enabled. Kernel-Harness
adds exact serving-native workloads, frozen diagnostic candidates, graph and
DeepEP probes, one-lock campaign orchestration, strict reduction, and evidence.
SGLang commit `5fefdc10f` adds mocked tests for plain-call routing with packed
fixtures and fail-closed overlap/recipe/signal/return behavior. All four wrapper
tests pass in the locked campaign. The harness reference calls
`ensure_glm52_env()` and then
re-pins `SGLANG_GLM52_OPT=0`, so a stale side-channel cannot turn its stock arm
into a candidate. A post-campaign CPU check (not campaign provenance) found the
default `/home/ubuntu/wwxq/cache/sglang/glm52_opt.env` and repository
`glm52_opt/runtime.env` absent on this isolated host. Production rollback must
equivalently resolve those paths and any `$SGLANG_GLM52_ENV_FILE` to OPT0 or
absence in addition to exporting OPT0.

The related retired E=8 frozen synthetic task was not used to manufacture a
production result. No frozen-task speedup or shapes-won aggregate is claimed.

The post-evidence CPU integrity suite passes: task and serving-native selftests,
campaign-reducer selftest, knowledge lint/index/distill, Python/shell/JSON
checks, artifact hashes, and both-worktree diff checks. The GPU-capable
repository-wide `verify_harness.py` remains locally unresolved: its earlier
CPU-only invocation failed the CUDA-dependent generated projection, and later
all-GPU-lock retries were refused with exit 75 before the child started. This
is disclosed as a local scheduler validation gap, separate from the unavoidable
EP8 production blocker; it was never bypassed with a bare CUDA invocation.

## External acceptance blocker

An eight-B200 lane must still run `ep8_external_acceptance_runbook.md` and retain:

1. live eight-rank reachability and actual deployed `expected_m`;
2. maximum-rank dispatch/combine baselines and full overlapped five-stage
   Nsight Systems timelines;
3. production streams, events, recipes, `max_block_n`, signals, waits, optional
   overlap return value, and PDL state;
4. repeated production `DecodeCudaGraphRunner` with changing inputs and live
   outputs; and
5. exact full-region and complete-server end-to-end/SLA comparisons.

Until those unchanged gates exist, the only valid production policy is stock
for M16, M32, all other buckets, and every active or unknown overlap state,
with every GLM52 optimization environment source resolved to OPT0.

## Artifact authority

- Campaign directory:
  `/home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/artifacts/moe_w2_decode_pack_launch_20260722_a`
- `manifest.tsv` SHA256:
  `d66b5268db5887a15d92cde9cfc658c0aafcb9a2004e72de29767d5c069aa42e`
- `campaign_summary.json` SHA256:
  `e1ec90368230b9dd2a5c5f271a4f23e164db757f86b43e50bc2a519cd13bc9e4`
- `campaign_summary.md` SHA256:
  `a84e56d9ed2fd39f433e31f55e435d9809b3c0082953174933d263b1909d3ccb`
- `runtime_probe.json` SHA256:
  `9c1c60330f636be6b838f36747e102620988b2ac1f0aceed7bea05131e278fee`
- `results/overlap_abi_check.json` SHA256:
  `d2996d5baa1f34a91c83b90ff814cf9406e6a7bd470e904fd5dd9e05a8082f77`

`measurement_status.md` gives the full paired table and profiler decomposition;
`hypotheses_and_attempts.md` preserves each negative result and rollback point.
