# KDA-Pilot-Exp: GLM-5.2 moe_up_proj_decode — HBM >=40%

Run a KDA-Pilot + Humanize RLCR campaign on one idle B200 with API billing.

## Target

- Frozen masked grouped FP8 GEMM: E=8, K=6144, N=2048, M={16,32};
  runtime production may fuse gate+up as w13, but this Harness task remains
  the independent up projection.
- Oracle: stock `deep_gemm.fp8_m_grouped_gemm_nt_masked`, f32 block scales.
- Target HBM >=40% on both shapes (equality passes); stretch >=45%.

| M | bytes_hbm | AI | inclusive 40% limit |
|---:|---:|---:|---:|
| 16 | 102,023,168 | 31.57 | `<=31.882240 us` |
| 32 | 103,358,464 | 62.33 | `<=32.299520 us` |

## Starting evidence

- User prior: ~33% HBM.
- Idle GPU 3 baseline (2026-07-20, Harness `7d79e5e`): M16
  47.217 us / 27.01%; M32 47.360 us / 27.28%; stable, calc_diff 0.
- Seed SHA: `2259efd15195f82c9a75e2e66a94c781691342b07a1c4c13c6fc26435ae41822`.
- Same-family moe_down reached ~41% through exact fused per-call UE8M0 pack
  plus `disable_ue8m0_cast=True`; moe_gate campaign is pursuing the same path.

## Required strategy

1. Reproduce three idle baselines.
2. Port the proven exact fused UE8M0 scale pack, including N-row expansion,
   and call masked DeepGEMM with `disable_ue8m0_cast=True`.
3. Keep pack inside CUPTI span and reduce it to one launch; measure pack-only,
   GEMM-only and legal e2e floors.
4. NCU traffic, waves, masked scheduling and scale conversion.
5. If GEMM retains headroom, source optimization is allowed: task-local
   CUDA/CuTe/Triton pack or isolated `/home/qinhaiyan/DeepGEMM-GLM52`
   grouped/masked fork. Stock Harness DeepGEMM remains untouched.
6. One mechanism per attempt with provenance, rollback and attempt DAG.

## Hard rules

- Preserve independent up-projection contract; do not change it into w13.
- Preserve tensors, expected_m=128, masks, scales, byte model, oracle, timing
  and tolerances.
- Stateless: no cached packed scales/weights, mutation, precomputed output,
  timer exploit or fallback target proof.
- Do not hand-roll the main FP8 GEMM absent new NCU evidence.
- TARGET MET requires three idle authoritative gates and both medians >=40%.

## Humanize command

```text
/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```
