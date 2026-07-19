# KDA-Pilot-Exp: GLM-5.2 q_b_decode — DeepGEMM shared experimental fork

Run a campaign that keeps the frozen Kernel-Harness stock DeepGEMM reference,
while the candidate GEMM runs through the shared `DeepGEMM-GLM52` fork loaded as
`deep_gemm_experimental`.

## Target

- Math: `out[M,16384] = x_fp8[M,2048] @ w_fp8[16384,2048].T`
- Frozen shapes: `M in {16, 32}`.
- Oracle / reference: stock `deep_gemm.fp8_gemm_nt` via `glm52_ops.reference`.
- Candidate GEMM: `deep_gemm_experimental.fp8_gemm_nt` from
  `/home/qinhaiyan/DeepGEMM-GLM52` (strict `sgl-deep-gemm 0.1.4` lineage).
- Starting point: registered fork commit `0b39e972a2b5e3bc196df2a435eb6a4f5310ea75`
  reaches a three-gate median of about 29.3% HBM.
- Hard target for this KDA-Pilot run: **strictly >35%** B200 HBM on both
  shapes (M16 `<12.185966 µs`, M32 `<12.385280 µs`); stretch target 40%.
- The purpose of this campaign is to optimize **DeepGEMM source itself**.
  Candidate-only launch-knob sweeps or pack changes may be diagnostics, but do
  not count as the final optimization unless accompanied by a justified fork
  source change.

## Isolation contract

- Never overwrite `/home/qinhaiyan/Kernel-Harness/.venv/.../site-packages/deep_gemm`.
- Rebuild overlays with `llm/scripts/deepgemm_glm52/build_overlay.sh`.
- Each fork commit gets its own overlay + `DG_JIT_CACHE_DIR`.
- Dual smoke: `llm/scripts/deepgemm_glm52/smoke_dual.py`.
- Do not hijack the running `q_b_decode_hbm25` worktree.

## Optimization strategy

1. Reproduce unmodified-fork parity vs stock on M=16/32, N=16384, K=2048.
2. Keep legal per-call exact UE8M0 scale pack; switch only the GEMM to the fork.
3. Profile SM100 dense FP8 with NCU; edit one mechanism at a time in:
   - `csrc/jit_kernels/heuristics/sm100.hpp`
   - `csrc/jit_kernels/heuristics/config.hpp`
   - `csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp`
   - `deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh`
4. Rebuild overlay after each fork commit; re-run dual smoke + harness gates.
5. Only register shared GLM-5.2 variants after three idle-GPU authoritative gates.
6. Run through KDA-Pilot/Humanize RLCR; do not stop merely because the previous
   25% target is already met. Continue until the new 35% target is met or an
   evidence-backed physical no-go is established.

## Humanize commands

```text
/humanize:gen-plan --input .humanize/kernel-agent/draft.md \
  --output .humanize/kernel-agent/refined-plan.md --direct

/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```
