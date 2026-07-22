# Hypotheses and attempts ledger

This ledger distinguishes source facts, rejected ideas, and measurements still
to run. Add a result only with the exact runner JSON or profiler artifact path;
never replace `pending` with an estimate.

| ID | Hypothesis or attempt | Initial status | Required verdict evidence |
|---|---|---|---|
| H1 | Remove an online float-scale to packed-UE8M0 adapter before W2. | Rejected as a porting direction by the targeted default source path: JIT activation is designed to write packed `int32` UE8M0 directly. This is not yet a live-production proof. | Locked handoff probes must confirm dtype/shape/stride and absence of a timed rescue pack locally; the external EP8 trace must still confirm the deployed path. |
| H2 | Python dispatch, allocator activity, and launch gaps dominate tiny M16/M32 W2 rather than FP8 arithmetic. | Pending locked measurement. | Three component and handoff trials per bucket plus Nsight Systems CUDA API/kernel timelines. |
| H3 | Reusing the W2 output buffer reduces handoff latency. | Diagnostic floor implemented, but non-promotable by construction: one process-global buffer is unsafe for concurrent batches, streams, and graph instances. | Fresh-input correctness, liveness graph check, paired JSON, and profile may quantify the floor only. |
| H4 | Bypassing the SGLang wrapper saves host time. | Diagnostic direct-launch candidate implemented; it deliberately omits registry hooks and cannot preserve active overlap/recipes/return behavior. | Paired JSON/profile may quantify the floor; it cannot be enabled as production code. |
| H5 | PDL changes the M16/M32 launch floor. | Closed as a deployment attempt: production already defaults PDL on, and the harness mirrors production's conditional `set_pdl(True)`. Turning it off would characterize a deliberately non-production policy, not reveal an enablement win. | RESULT_JSON must still record the requested/setter/resolved PDL state. Reopen an off/on ablation only if a locked profile identifies PDL behavior as the reached bottleneck; never call enabling the existing default an optimization. |
| H6 | DeepEP dispatch/combine is a large enough region floor that an isolated W2 change cannot deliver a 3% region win. | Pending diagnostic only. | EP4 M16/M32 dispatch/combine trials and profiles, clearly labelled EP4; production verdict still requires EP8. |
| H7 | Existing GLM-5.2 MoE registry dispatch is a safe production replacement. | Stock fallback retained. Registry dispatch is statically refused for overlap or recipe-bearing calls. | Exact ABI, graph, full-region, and EP8 acceptance are prerequisites to changing policy. |
| H8 | The plan catalogue's `expected_m=4/8` is identical to the current DeepEP-LL caller. | Rejected by current source: its one-row-headroom formula yields 5/9 for the EP8 M16/M32 arithmetic. Both contracts remain separately named. | Runtime EP8 trace is externally required; local campaign measures both single-GPU variants without relabeling either. |

## Measurement sequence

1. Capture environment, worktree, installed-runtime, topology, and DeepEP binary
   provenance under the lock.
2. Run three uncontended stock trials for W13, fused SwiGLU+quant, W2, and the
   SwiGLU+quant-to-W2 handoff at M16 and M32. Preserve both the plan-fixed 4/8
   catalogue and the separately named current-source 5/9 probes.
3. Profile each handoff bucket with Nsight Systems and classify allocation,
   Python/CUDA API, kernel, and inter-kernel gaps.
4. When the pinned DeepEP overlay is present, run three EP4 low-latency
   dispatch/combine and lower-level eager no-overlap MoE-composition trials per
   bucket, then profile them. Treat every result only as a four-rank diagnostic.
5. Admit a source/config candidate only after the profiler identifies a
   removable cause and the candidate preserves the complete ABI. Compare it in
   same-session interleaved paired runs; require at least a 3% p50 improvement,
   correctness, and no enabled-bucket regression.
6. Keep stock fallback active until external EP8 full-region, graph, and server
   end-to-end gates pass.

## Result entries

### A0 — stock packed handoff baseline

- Status: pending locked campaign.
- M16 RESULT_JSON: pending.
- M32 RESULT_JSON: pending.
- Nsight Systems reports: pending.
- Interpretation: pending; do not infer from source alone.

### A1 — direct DeepGEMM launch floor

- Exact delta: bypass only the SGLang grouped wrapper after the stock arm has
  compiled/warmed the same plain packed no-overlap kernel.
- Expected runtime effect: remove Python registry/compatibility/hook dispatch
  around the same grouped-GEMM launch while retaining the handoff allocation;
  any gain is only a wrapper/launch lower bound.
- ABI scope and fallback guard: diagnostic candidate file only; unsupported
  overlap, recipes, hooks, and production dispatch keep stock active.
- Candidate SHA: `adf40fbb62acd5c49a26fa4a67889efb0cd1b921ad7373cd2be3017638d50401`;
  clean-worktree runtime provenance remains pending the locked campaign.
- Paired M16 RESULT_JSON: pending.
- Paired M32 RESULT_JSON: pending.
- Correctness/graph verdict: pending.
- Keep/reject reason: never promotable; retain only if measurements provide a
  useful host-launch floor.
- Rollback point: remove the external candidate from the command; no production
  source or default is changed.

### A2 — W2 output-allocation reuse floor

- Exact delta: reuse only one pre-warmed BF16 W2 output buffer; cache no input
  data and keep the stock wrapper/op context.
- Expected runtime effect: remove one timed W2 `torch.empty`/allocator path
  while preserving fused activation and the grouped-GEMM launch.
- ABI scope and fallback guard: diagnostic candidate file only; unsafe for
  concurrency, independent streams, and graph instances, so stock remains.
- Candidate SHA: `3115a04adf44db60ab09b8f164b71b25864807023560d4b3d3ad12326cfb9e93`;
  clean-worktree runtime provenance remains pending the locked campaign.
- Paired M16/M32 RESULT_JSON: pending.
- Liveness graph verdict: pending.
- Keep/reject reason: never promotable without a serving-owned output lifecycle;
  retain only as an allocation floor.
- Rollback point: remove the external candidate from the command; the
  process-global buffer is never wired into SGLang.

### A3 — reached SGLang registry integration

- Status: pending locked campaign.
- Exact delta: enter the existing SGLang masked-grouped wrapper with the
  `serving_safe` profile, exact `moe_down_proj` allowlist, decode forward
  context, and M16/M32 bucket filter. The paired reference arm remains
  `SGLANG_GLM52_OPT=0`.
- Expected runtime effect: exercise the production registry lookup and its
  packed-int32 `disable_ue8m0_cast=True` DeepGEMM call. This may remove cast
  handling but adds the real lookup/compatibility cost; it is not assumed to
  win.
- ABI scope and fallback guard: the reached wrapper refuses the registry path
  whenever overlap or recipes are present and returns stock DeepGEMM's overlap
  value unchanged. The local arm proves only plain packed single-GPU behavior.
- Reachability proof: every successful candidate log must contain
  `glm52_opt HIT moe_masked:moe_down_proj:decode:m16` or `:m32`, and its nsys
  profile must contain the corresponding registry NVTX range. Silent stock
  fallback is a failed attempt, not a passing comparison.
- Candidate SHA:
  `59530cfdd23531524de0152e97c6bc39fc39b54398d461319637dafa60d99109`;
  clean-worktree runtime provenance remains pending the locked campaign.
- Risk: active/unknown overlap, production graph ownership, and EP8 dispatcher
  streams remain externally unproved, so no local result enables a bucket.
- Paired/graph/profile results: pending.
- Rollback point and current policy: `SGLANG_GLM52_OPT=0` (or removing the
  down-projection allowlist/bucket) immediately selects stock; that remains the
  policy for all production buckets.
