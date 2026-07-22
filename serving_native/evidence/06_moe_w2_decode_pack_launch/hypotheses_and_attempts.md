# Hypotheses and attempts ledger

All measurement verdicts below come from the strict-passing locked campaign at
`/home/qinhaiyan/glm52-goal-runs/06-moe_w2_decode_pack_launch/artifacts/moe_w2_decode_pack_launch_20260722_a`.
Its `campaign_summary.json` pools raw rank-max CUDA-event samples and never
averages trial medians. Nsight Systems values are diagnostic only.

## Hypothesis resolution

| ID | Hypothesis | Result | Evidence and decision |
|---|---|---|---|
| H1 | Remove an online float-scale to packed-UE8M0 adapter before W2. | Rejected locally. | The live handoff probe records FP8 data plus native packed `int32` UE8M0 activation and weight scales and `online_w2_scale_adapter_required=false`; see `results/moe_w2_handoff_decode_m16_current_source_m5_trial1.json`. Do not port a synthetic pack. External EP8 must still confirm the deployed caller. |
| H2 | Python dispatch, allocator activity, and launch gaps dominate tiny W2 rather than FP8 arithmetic. | Partially confirmed: launch/gap overhead exists; counted `cudaMalloc*`/`cudaFree*` calls are not the cause. | Across 24 correlated runner profiles, no measured window contains a CUDA API call whose name begins `cudaMalloc` or `cudaFree`. This does not rule out `cuMem*` or host bookkeeping. Direct-call profiles retain about 81--82 us of kernel work while reducing the M16/M32 median inter-kernel gaps from 43.744/63.296 us to 35.968/34.176 us. The serving-safe registry path instead increases the gaps and loses. |
| H3 | Reusing the W2 output buffer reduces handoff latency. | Rejected. | Pooled paired speedups are 1.0091/1.0135 for plan M16/M32 and 1.0333/1.0024 for current-source M16/M32; current M16 has p10 0.9594. Profiles show zero counted `cudaMalloc*`/`cudaFree*` calls, without ruling out `cuMem*` or host bookkeeping. A process-global output is also unsafe for concurrent requests, streams, and graph instances. |
| H4 | Bypassing the SGLang grouped wrapper saves host time. | Confirmed as a non-promotable diagnostic floor. | Pooled handoff paired speedups are 1.0902/1.0672 (plan) and 1.0821/1.0857 (current source), with all three trial medians above 1 for every contract. The arm omits the compile hook, registry/configuration policy, active overlap and recipes, and overlap return behavior, so it cannot be enabled. |
| H5 | PDL changes the M16/M32 launch floor. | Closed without ablation. | Production already defaults PDL on. Every applicable JSON records requested/resolved/setter-called PDL `true`; disabling it would test a non-production policy. The profiler did not identify a PDL-specific problem. |
| H6 | DeepEP dispatch/combine is a large enough region floor that an isolated W2 change cannot deliver a 3% production-region win. | Measured only as EP4 diagnostic; production verdict unavailable. | EP4 pooled p50 is dispatch/combine/composed eager no-overlap 0.0600/0.0722/0.6014 ms at M16 and 0.0556/0.0543/0.6234 ms at M32. These raw-buffer EP4 probes cannot establish the overlapped EP8 region. |
| H7 | Existing GLM-5.2 MoE registry dispatch is a safe and faster production replacement. | Rejected locally. | Exact registry hits, correctness, and local graph replay pass, but pooled handoff paired speedups are 0.9017/0.8827 (plan) and 0.8942/0.9039 (current source). All 12 handoff trial medians are below 1; isolated grouped W2 remains neutral. The fail-closed wrapper adds gap without reducing device work. |
| H8 | The plan catalogue's `expected_m=4/8` is identical to the current caller. | Rejected by current source; deployed value unresolved. | Current source computes one-row headroom and the separately named probes use 5/9. Both 4/8 and 5/9 were measured without relabelling; an external EP8 runtime trace must resolve deployment. |

## Completed local sequence

1. Captured clean repository SHAs, environment flags, B200 topology and UUIDs,
   stock DeepEP extension hash, DeepGEMM/PDL state, and fixed candidate hashes.
2. Ran three stock trials for W13, fused SwiGLU+quant, isolated W2, the packed
   handoff, and the no-DeepEP compute region at M16/M32. Kept plan 4/8 and
   current-source 5/9 under distinct names.
3. Collected and strictly correlated 30 Nsight Systems reports, including the
   stock, direct, reuse, registry, graph, compute-region, and EP4 lanes.
4. Ran three EP4 dispatch/combine/eager-no-overlap composition trials per bucket
   plus six EP4 profiles. All remain explicitly four-rank diagnostics.
5. Compared each candidate in alternating reference/candidate order, checked
   correctness again on fresh inputs after timing, and ran five-replay local
   CUDA-graph liveness checks.
6. Rejected all production enablement and retained stock because the only
   ≥3% floor drops the ABI and the reached serving-safe arm is slower.

The remaining sequence is external: execute the frozen EP8 runbook against the
actual server launch to resolve `expected_m`, streams, recipes, signals, overlap,
return behavior, production `DecodeCudaGraphRunner`, the full five-stage region,
and end-to-end/SLA. Nothing in the local campaign substitutes for that lane.

## A0 — stock packed handoff baseline

- Status: completed locally; no EP8 claim.
- Plan 4/8 pooled p50: M16 isolated W2 0.0910 ms, handoff 0.1348 ms,
  no-DeepEP compute region 0.2521 ms; M32 0.0896/0.1314/0.2541 ms.
- Current-source 5/9 pooled p50: M16 0.0910/0.1327/0.2626 ms; M32
  0.0911/0.1241/0.2492 ms.
- Exact results: the separately named
  `results/moe_w2_grouped_decode_*_trial{1,2,3}.json`,
  `results/moe_w2_handoff_decode_*_trial{1,2,3}.json`, and
  `results/moe_compute_region_decode_*_trial{1,2,3}.json` sets, enumerated and
  hashed by `campaign_summary.json`.
- Packing result: activation scale `[32,1024,4]`, stride `[4096,1,1024]`,
  `int32`; W2 weight scale `[32,6144,4]`, stride `[24576,1,6144]`,
  `int32`; native UE8M0 true and no online W2 adapter.
- Profile result: none of the 24 correlated non-graph runner profiles contains
  a CUDA API call named `cudaMalloc*` or `cudaFree*`; these comprise 14 handoff,
  four compute-region, and six EP4 profiles. The 14 handoff profiles contain the
  fused SwiGLU/quant then DeepGEMM grouped-W2 sequence. The exports do not cover
  every `cuMem*` form.
- Interpretation: this is a small-launch/host-gap problem, not a missing scale
  pack or a steady-state allocator problem.

## A1 — direct DeepGEMM launch floor

- Exact delta: bypass only the SGLang grouped wrapper after stock compilation
  and warmup, preserving the same packed input tensors and W2 output allocation.
- Candidate SHA256:
  `adf40fbb62acd5c49a26fa4a67889efb0cd1b921ad7373cd2be3017638d50401`.
- Paired pooled p50 (reference/candidate ms, speedup): plan M16
  0.1404/0.1213, 1.0902; plan M32 0.1340/0.1225, 1.0672; current M16
  0.1285/0.1193, 1.0821; current M32 0.1272/0.1188, 1.0857.
- Trial-median speedups: plan M16 1.0644/1.1243/1.1430; plan M32
  1.0759/1.0536/1.0644; current M16 1.0900/1.0860/1.0671; current M32
  1.0879/1.0908/1.0776.
- Correctness/graph: fresh-input correctness passes for every paired result;
  all four direct candidate graph checks pass five poisoned-output replays.
- Profiler: kernel execution is unchanged near 81--82 us; current-source gap
  medians fall from 43.744 to 35.968 us at M16 and 63.296 to 34.176 us at M32.
- Risk and decision: retain as a quantified lower bound only. It deliberately
  drops compile-hook, registry/configuration, active overlap, recipe, and return
  contracts, so it is non-promotable even though its pooled p50 exceeds 3%.
- Rollback: omit the external candidate; no SGLang production default changed.
  Resolve every GLM52 side-channel environment source to OPT0 before relying on
  `SGLANG_GLM52_OPT=0`.

## A2 — W2 output-reuse floor

- Exact delta: reuse one pre-warmed BF16 output while retaining the stock wrapper
  and all current input tensors.
- Candidate SHA256:
  `3115a04adf44db60ab09b8f164b71b25864807023560d4b3d3ad12326cfb9e93`.
- Paired pooled p50: plan M16 1.0091, plan M32 1.0135, current M16 1.0333,
  current M32 1.0024. Trial medians are mixed around 1, and current M16 p10 is
  0.9594.
- Correctness/graph: all four local liveness graph checks pass, but they do not
  make a process-global buffer concurrency-safe.
- Profiler: zero counted `cudaMalloc*`/`cudaFree*` calls in all corresponding
  windows; this does not rule out `cuMem*` or host allocator bookkeeping. M16
  median gap grows from 41.760 to 46.464 us, while M32 changes from 43.743 to
  41.792 us.
- Risk and decision: reject. The reference output allocation incurred no counted
  `cudaMalloc*`/`cudaFree*` call, reuse did not robustly reduce latency, and the
  buffer lifetime is invalid for concurrent batches, streams, and graph
  instances. Host caching-allocator bookkeeping was not ruled out.
- Rollback: omit the external candidate; it was never wired into SGLang. Keep
  side-channel GLM52 environment files absent/disabled or set to OPT0.

## A3 — reached SGLang registry integration

- Exact delta: enable the existing `serving_safe` registry profile for the exact
  `moe_down_proj` decode allowlist and M16/M32 buckets. Reference keeps
  `SGLANG_GLM52_OPT=0`.
- Candidate SHA256:
  `59530cfdd23531524de0152e97c6bc39fc39b54398d461319637dafa60d99109`.
- Reachability: 30 registry command logs contain 60 emitted
  `glm52_opt HIT moe_masked:moe_down_proj:decode:m16|m32` lines. The two
  current-source registry profiles contain matching registry NVTX ranges. The
  wrapper refuses overlap or recipe-bearing calls and preserves the stock return
  value. The root `glm52_opt_hits.json` is last-process state, not the aggregate
  reachability authority.
- Paired pooled p50 (reference/candidate ms, speedup): plan M16
  0.1450/0.1567, 0.9017; plan M32 0.1344/0.1541, 0.8827; current M16
  0.1298/0.1418, 0.8942; current M32 0.1311/0.1449, 0.9039.
- Trial-median speedups: plan M16 0.9086/0.7911/0.9150; plan M32
  0.9193/0.8870/0.8175; current M16 0.8881/0.8823/0.9004; current M32
  0.8892/0.9140/0.9019.
- Correctness/graph: all paired correctness and all four local registry graph
  checks pass.
- Profiler: the fused-quant-plus-W2 two-kernel sum remains about 81--82 us.
  Candidate gap grows
  from 59.136 to 63.232 us at current M16 and 43.424 to 56.640 us at current M32.
- Risk and decision: reject. This is the justified fail-closed configuration
  attempt, and it loses in every handoff contract and every handoff trial while
  isolated W2 remains neutral. No source bucket is enabled; stock remains the
  exact rollback and active policy after all GLM52 side-channel environment
  sources are resolved to OPT0.

## A4 — EP4 communication and composition diagnostic

- Three-trial pooled p50: M16 dispatch 0.0600 ms, combine 0.0722 ms, eager
  no-overlap composition 0.6014 ms; M32 0.0556/0.0543/0.6234 ms.
- M32 combine is noisy: pooled p95 is 0.8483 ms and trial-1 median is
  0.2586 ms. Treat its p50 as a diagnostic distribution, not a stable floor.
- Correctness/provenance: all 24 four-rank schema-3 reference records complete;
  these are 18 three-trial results plus six profiler companions. The eight
  composed-region records (six trials plus two profiler companions) additionally
  pass fresh-repeat allclose and
  validate handles, token counts, local experts, and packed scale contracts.
  Six `.nsys-rep` reports are retained.
- Decision: diagnostic only. Raw buffer calls and eager no-overlap compute do not
  reproduce the production dispatcher, active overlap, graph adapter, or EP8.

## Disposition

No deployable local gain exists. Keep stock SGLang/DeepGEMM/DeepEP for M16,
M32, and every other bucket. Keep the file named by
`$SGLANG_GLM52_ENV_FILE`, the default
`/home/ubuntu/wwxq/cache/sglang/glm52_opt.env`, and the SGLang-repository
`glm52_opt/runtime.env` absent or set to OPT0, then keep
`SGLANG_GLM52_OPT=0`; the campaign's reference arm re-pins zero after
side-channel resolution. The direct-call result
identifies wrapper/launch headroom but is not a valid ABI-preserving source
change; the actual fail-closed integration is slower. External EP8 validation
remains a blocker, not a gate that may be weakened or renamed.
