# Task 01 pre-GPU driver audit

Date: 2026-07-29 UTC

## Decision

The bounded `a1-compiled-nk-v1` portfolio driver at implementation commit
`9b623c4c7cde0df32575763f5f70e6f37710864d` passed its CPU-only release
gates. It may proceed to creation of a content-addressed READY record and then
one scheduler-leased B200 attempt.

No GPU build, correctness run, timing run, performance claim, or production
promotion has occurred at this checkpoint. The one-attempt sentinel remains
unconsumed.

## Frozen experiment

- Stock and candidate use the same installed `sgl-deep-gemm 0.1.4` tree.
- The only candidate change is DeepGEMM `compiled_dims="nk"` for the
  fused-QKV-A decode GEMM.
- Shapes are exactly `M={16,32}`, `N=2624`, `K=6144`.
- The ABI is packed FP8 E4M3 activations and weights with packed
  UE8M0/per-128 scaling and BF16 output.
- Required boundaries are leaf, SGLang FP8-linear apply, and
  projection/split/two-RMSNorm, each in eager and separate CUDA Graph capture.
- Every timing lane uses three warmups, 50 alternating AB/BA pairs, and three
  independent series.
- A bucket can become an external-acceptance candidate only if every lane is
  correct, finite, stable, and at least `1.03x`; evaluation stops on its first
  losing lane. Production remains default-off.

## Fail-closed evidence

- READY verification, clean source heads, the inherited scheduler-lock FD, and
  the exact lease sentinel are checked before the attempt or GPU query.
- One immutable attempt is claimed atomically. Every failure after the claim
  seals the attempt and any partial bundle as read-only `FAILED`.
- All child process groups have explicit timeouts and are terminated with
  `SIGTERM`, then `SIGKILL` if needed.
- Inherited `DG_*`, `SGLANG_*`, `SGL_DG_*`, `TRITON_*`, `TVM_FFI_*`,
  Python-path, compiler-root, and cache overrides are removed. Exact controlled
  values are injected and recorded for both READY verification and all GPU
  children.
- JIT caches are bundle-local, content-and-mode manifested after preflight, and
  verified before and after every timed lane.
- The generated stock and candidate sources must match the installed
  29-template-argument DeepGEMM ABI. The candidate must differ only in compiled
  `N=2624,K=6144`.
- The GPU preflight requires the exact one-SM configuration, grid
  `[148,1,1]`, block `[256,1,1]`, dynamic shared memory `226092`, a distinct
  compiled-dimension symbol, `tcgen05` one-CTA metadata, TMEM/TMA instructions,
  exact target-only eager substitution, and exact target-only graph
  substitution.
- Twelve stock-vs-stock identity controls must reject a performance win before
  any candidate lane can be considered.

## CPU-only validation

- 11 Task 01 static and fault-injection tests passed, including timeout cleanup,
  missing-lease rejection, preflight failure sealing, post-claim bundle failure
  sealing, environment poisoning, all identity lanes, exact `3/50/3` timing,
  and per-bucket early stop.
- 40 serving-native adversarial contract tests passed.
- 17 paired SGLang fused-QKV-A unit tests passed.
- The serving-native self-test passed all 44 fixed workloads.
- Ruff lint, Python compilation, whitespace validation, knowledge validation,
  task synchronization, and the full harness verifier passed.
- The verifier JSON was 4,741 bytes with SHA256
  `f4b2a4dccb1a5b79ce31d52d3fdd6187b29408d5de7d20ff1250a2d899e858e4`.
  Its only diagnostic was the already-known optional absence of
  `runs/index.jsonl`; strict verification remained successful.

## Next gate

Create READY only from the final clean evidence commit. Launch exactly once
through `/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh`. The GPU
preflight must pass before timing begins; any local winner still requires
checkpoint-backed TP8/DP8/EP8 server acceptance.
