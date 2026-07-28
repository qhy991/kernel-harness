# Pre-GPU review

## Frozen source

- Kernel-Harness Task-27 v6 code:
  `23f2c6782803ec126e3fbf8bffc1fd3da0674960`.
- SGLang graph-only lifecycle:
  `f49d21dc6cf1a459eb7b5a76552be6ac3953726b`.
- SGLang fixed-N/K mechanism parent: `88c3fef15`.
- Historical packed-ABI evidence was audited from
  `10-attn_o_decode_baseline/.../attn-o-decode-packed-baseline-20260723`.
  The old permanent-runner/ContextVar integration and its v1/v2 bundles are
  diagnostic only and are not promotion evidence.
- The v4 attempt is diagnostic only. It stopped before timing because it
  incorrectly treated the undefined pre-replay CUDA Graph output buffer as an
  executed result. It also exposed two DeepGEMM cache-key aliases from
  different raw import paths.
- The v5 attempt is quarantined and diagnostic only. A stale, independent
  Codex goal reused its predictable output path after the original analyzer
  had exited and overwrote part of the bundle. See
  `v5_contamination_postmortem.md`; no v5 file can support promotion.

Both task worktrees must be clean at v6 bundle entry. The v6 runtime record,
every raw result, manifest, summary, and external completion marker bind the
fresh unique run to these repository states.

## Production lifecycle

- The target is the normal
  `Fp8LinearMethod.apply -> packed activation quantization -> stock FP8 GEMM`
  boundary for GLM-5.2 DSA `o_proj`, with local M16/M32, N6144, K16384,
  BF16 input/output, FP8 weight, and packed int32 UE8M0 scales.
- Configuration is marker-only. The permanent eager runner remains the exact
  stock `deepgemm_w8a8_block_fp8_linear_with_fallback` callable.
- Only an eligible full, one-token-per-request decode CUDA Graph capture
  temporarily swaps marked methods to the fixed-N/K callable. Initial capture
  and recapture retain their original `model_capture_mode` semantics.
- A module-wide reentrant lock owns the temporary mutation for the entire
  capture scope. Nested ownership is explicit, foreign/non-stock runners fail
  closed, and normal or exceptional exit restores the exact stock callable.
- `forward_mla`, stock `Fp8LinearMethod.apply`, and the stock DeepGEMM fallback
  are behaviorally unchanged. Unsupported model, topology, mode, shape, dtype,
  layout, build, or ABI takes stock.
- `SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK` defaults to `0`.

## v6 evidence oracle

- Eight independent results are required: leaf/apply × M16/M32 × eager/graph.
  Apply eager is an exact-stock negative-control health lane; only apply graph
  M16/M32 can be promoted.
- Every leaf or graph-promotion series must independently clear 1.03x in all
  four recomputed views: pooled reported median, AB stratum, BA stratum, and
  the order-balanced geometric estimate.
- Apply-eager health must stay inside the multiplicatively symmetric
  `[1/1.03, 1.03]` band in all four views. It is not a directional performance
  gate. Production eager safety is instead proven deterministically by exact
  stock callable identity, zero direct/compiled/post-quant candidate hits,
  exact output, no JIT/cache mutation, and executable-derived apply counts.
- Each discarded warm-up invocation uses the same CUDA-event `_time_one` path
  as retained timing. The no-import/no-JIT/no-cache/no-artifact snapshot is
  taken before warm-up and the single after-state covers warm-up plus retained
  samples. A behavioral regression test mutates an artifact during warm-up and
  proves the real state delta detects it.
- Raw latency, ratio, and aggregate estimates must be finite and positive.
  NaN and infinity fail both the serving-native auditor and Task-27 analyzer.
- CUDA Graph captures are independent and exact: four captures per series,
  leaf has exactly one kernel node, apply has exactly two kernel nodes
  (quantization plus GEMM), and every node's index/type/grid/block/shared
  memory is unchanged between stock and candidate.
- The DeepGEMM replacement parser accepts only the two full signatures emitted
  by the pinned stack: CUDA-driver mangled and Torch-profiler demangled.
  Stock `(0,0,0)` must become `(0,6144,16384)` while representation and every
  non-dimension symbol byte remain identical.
- CUDA stream capture records nodes without executing them, so the undefined
  pre-replay output buffer is never treated as a correctness oracle.
  Correctness requires exact poisoned first replay, mutated-input replay, and
  restored-input replay, with zero live and peak replay allocation deltas.
- Stored audit JSON must equal a fresh `audit_document` recomputation.
  Repository paths are pinned to this Kernel-Harness worktree and its sibling
  SGLang worktree.
- Provenance pins `sgl-deep-gemm==0.1.4`, approved `_C.so` SHA256
  `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`,
  VERSION, canonical raw Python/DeepGEMM import paths, CUDA 13.2.78 nvcc, all
  compiler-signature environment inputs, and source-parsed dynamic/fixed
  DeepGEMM cache source/cubin hashes and keys.
- Every attempt receives an initially empty cache inside its new evidence
  bundle. M16/M32 dynamic and compiled-N/K paths are prewarmed before
  provenance is frozen; the complete cache tree is rehashed after the runtime
  audit, after each child process, and by the final analyzer.
- The driver pins exact SGLang, exact task/cache environment, one scheduler
  lock owner, and a fresh v6 basename. After all preflight checks, it atomically
  consumes the single schema-wide v6 attempt sentinel before it owns the output
  root. It refuses all reuse and makes any attempted bundle read-only.
- Success is represented only by the read-only sibling
  `${TASK27_OUT}.COMPLETE`. It is staged and hash-validated first, then
  published atomically only after recursive read-only finalization succeeds.
  A partial/failed bundle never receives this success marker. These Unix modes
  prevent accidental writes; externally recorded hashes, not `chmod`, provide
  the tamper check.

## CPU gates

- Focused SGLang lifecycle/ABI tests: 34/34.
- Serving-native V2 contract tests: 33/33.
- Task-27 adversarial analyzer/cache tests: 20/20.
- `serving_native/selftest.py`: 42 fixed workloads.
- Exact retained v5 leaf/apply graph records remain compatible with the strict
  role-specific one-node/two-node topology and exact emitted symbol parser.
- Python compilation, targeted Ruff, shell syntax, negative driver probes,
  lock-loser ownership probe, and `git diff --check` pass.
- Independent v6 audits found no remaining P0/P1 after the fixes above.

No Task-27 v6 CUDA command has been run at this review point.

## Release commands

The exact local one-B200 command and the required external TP8/DP8/EP8
checkpoint lane are recorded in `external_validation_runbook.md`. Production
enablement remains off unless the fresh finalized v6 bundle and external
checkpoint lane both pass.
