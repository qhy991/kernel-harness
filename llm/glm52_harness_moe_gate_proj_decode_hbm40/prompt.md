# KDA-Pilot-Exp: GLM-5.2 moe_gate_proj_decode — HBM >=40%

Run a fresh KDA-Pilot + Humanize RLCR campaign on one idle NVIDIA B200 using
the frozen Kernel-Harness `glm52/moe_gate_proj_decode` contract and API billing.

## Target

- Masked grouped FP8 GEMM: E=8, K=6144, N=2048, M in {16,32}.
- Oracle: stock `deep_gemm.fp8_m_grouped_gemm_nt_masked` with frozen f32
  block scales; eight expert weights (~100.66 MB) dominate decode.
- Target: **HBM >=40% on both shapes**, equality passes; stretch >=45%.

| M | bytes_hbm | AI | inclusive 40% latency limit |
|---:|---:|---:|---:|
| 16 | 102,023,168 | 31.57 | `<=31.882240 us` |
| 32 | 103,358,464 | 62.33 | `<=32.299520 us` |

## Starting evidence

- User prior: ~33% HBM.
- Local idle GPU 3 run, Harness `7d79e5e`: M32 47.168 us / 27.39%;
  M16 was unstable (47.0–146.6 us, 3.12x spread). Reproduce three clean runs.
- Seed SHA: `08a8d67477d6beb4a4d0dd164970df1cc6ad9d73cebf7dff9b3aa5e5ee1fa6a8`.
- Same-family `moe_down_proj_decode_hbm40` reached ~41% using fused exact
  UE8M0 prepack plus `disable_ue8m0_cast=True`; migrate that mechanism first.

## Required strategy

Apply `BL-20260718-deepgemm-ue8m0-prepack`,
`BL-20260718-fused-repack-single-launch`,
`BL-20260718-dont-handroll-fp8-gemm`, and the single-kernel span lesson.

1. Stable idle baseline before speedup claims.
2. Primary path: port the known moe_down winner. Exact per-call f32-to-UE8M0
   pack, including gate N-row expansion, then masked DeepGEMM with
   `disable_ue8m0_cast=True`. Pack remains inside CUPTI device span.
3. Fuse pack into one launch; no eager chain, per-call zeros or host gap.
4. Measure pack-only, GEMM-only, legal e2e floors and NCU actual traffic/waves.
5. If NCU shows remaining GEMM headroom, source changes are allowed:
   task-local CUDA/CuTe/Triton pack or isolated `/home/qinhaiyan/DeepGEMM-GLM52`
   grouped/masked fork. Never overwrite stock Harness DeepGEMM.
6. One mechanism per attempt; preserve fastest correct candidate and rollback.

## Hard rules

- Preserve tensors, `expected_m=128`, masked semantics, scale layout, byte
  model, peak, oracle, timing and tolerance.
- Stateless per call: no cached packed weights/scales, input mutation,
  precomputed output, timer exploit or fallback as target proof.
- Do not hand-roll the main FP8 GEMM unless NCU disproves DeepGEMM as the best
  available path. Production-call virtual speedup is only a campaign mechanism,
  not evidence of a better GEMM.
- TARGET MET requires three authoritative idle-GPU gates and per-shape median
  HBM >=40%.

## Humanize command

```text
/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```
