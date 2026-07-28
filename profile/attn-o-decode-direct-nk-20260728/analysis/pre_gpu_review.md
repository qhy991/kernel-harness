# Pre-GPU review

## Frozen source

- Kernel-Harness graph-only evidence contract:
  `d8a6e069aa7457c43b57b520b680eb86b606d9f0`.
- SGLang graph-only lifecycle: `f49d21dc6`.
- SGLang fixed-N/K mechanism parent: `88c3fef15`.
- Historical packed-ABI evidence was audited from
  `10-attn_o_decode_baseline/.../attn-o-decode-packed-baseline-20260723`.
  The old permanent-runner/ContextVar integration and its v1/v2 bundles are
  diagnostic only and are not promotion evidence.
- The v4 attempt is also diagnostic only. It stopped before timing because it
  incorrectly treated the undefined pre-replay CUDA Graph output buffer as an
  executed result. It additionally exposed two DeepGEMM cache-key aliases from
  different raw import paths; neither v4 cache role is promotion provenance.

Both task worktrees must be clean at bundle entry. The v5 runtime record,
every raw result, and the manifest bind these exact repository states.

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

## Evidence oracle

- Eight independent results are required: leaf/apply × M16/M32 × eager/graph.
  Apply eager is an exact-stock identity control; only apply graph M16/M32 can
  be promoted.
- Every required winning series must be at least 1.03x. Eager apply must be
  non-regressing at 1.00x.
- The v5 oracle recomputes graph node count/types/kernel identities/forbidden
  nodes from raw nodes, JIT cleanliness from raw deltas, comparison truth from
  primitive facts, and both live and peak replay allocation deltas.
- CUDA stream capture records nodes without executing them, so the undefined
  pre-replay output buffer is never treated as a correctness oracle. Correctness
  instead requires exact poisoned first replay, mutated-input replay, and
  restored-input replay.
- Stored audit JSON must equal a fresh `audit_document` recomputation.
- Repository paths are pinned to this Kernel-Harness worktree and its sibling
  SGLang worktree.
- Provenance pins `sgl-deep-gemm==0.1.4`, approved `_C.so` SHA256
  `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`,
  VERSION, canonical raw Python/DeepGEMM import paths, CUDA 13.2.78 nvcc, all
  compiler-signature environment inputs, and source-parsed dynamic/fixed
  DeepGEMM cache source/cubin hashes and keys.
- Every attempt receives an initially empty cache inside its new evidence
  bundle. M16/M32 dynamic and compiled-N/K paths are prewarmed before
  provenance is frozen; the complete cache tree is rehashed after the runtime
  audit, after each of the eight child processes, and by the final analyzer.
- The runtime process proves the inherited scheduler lock and independent
  lock contention, one B200 UUID, task-local caches, non-default capture
  stream, exact route counts, output poison/replay, live-input mutation, and
  pre/post-capture stock eager behavior.

## CPU gates

- Focused SGLang lifecycle/ABI tests: 34/34.
- Serving-native V2 contract tests: 30/30.
- Task-27 adversarial analyzer/cache tests: 15/15.
- `serving_native/selftest.py`: 42 fixed workloads.
- Python compilation, targeted Ruff, shell syntax, and `git diff --check`
  pass.

No Task-27 CUDA command was run for this graph-only revision during review.
The root filesystem has 18 GiB free; the bundle stops below the mandatory
8 GiB floor.

## Release commands

The exact local one-B200 command and the required external TP8/DP8 checkpoint
lane are recorded in `external_validation_runbook.md`. Production enablement
remains off unless the new clean bundle and the external checkpoint lane both
pass.
