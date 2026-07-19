# KDA-Pilot-Exp: GLM-5.2 index_q_upproj_decode — strictly >15% HBM

Run a fresh KDA-Pilot + Humanize RLCR campaign on one idle NVIDIA B200 using
the frozen Kernel-Harness `glm52/index_q_upproj_decode` contract and API billing.

## Target

- Math: `out[M,4096] = x_fp8[M,2048] @ w_fp8[4096,2048].T`.
- Baseline/oracle: stock `deep_gemm.fp8_gemm_nt` with float32 block scales.
- Frozen shapes: M in {16,32}.
- Hard target: **strictly >15% B200 HBM utilization on both shapes**.
- Stretch target: >=18%; denominator 8.0 TB/s.

| M | bytes_hbm | AI | strict 15% ceiling | 18% stretch |
|---:|---:|---:|---:|---:|
| 16 | 8,555,520 | 31.38 | `<7.129600000 us` | `<5.941333333 us` |
| 32 | 8,720,384 | 61.57 | `<7.266986667 us` | `<6.055822222 us` |

Equality with 15% misses. A normal Harness WIN is insufficient.

## Starting evidence

- User-provided prior: skinny-M launch/bandwidth bound, about 6% HBM; a custom
  split-K Triton kernel has demonstrated about 2.5x improvement.
- Local 2026-07-19 probe on B200 GPU 3 was timing-unstable:
  M16 27.887 us / 3.83%, M32 25.680 us / 4.24%, with 3.1–5.7x sample spread.
  Treat it as non-authoritative and reproduce three clean idle baselines.
- Seed SHA-256:
  `11edbebb6641d8abfc776785ba52dba68aef0f9d67b81f8db7dc5cf774fd2ff6`.

## Required strategy

Apply `BL-20260716-fused-splitk-reused-semaphore`,
`BL-20260718-fused-repack-single-launch`,
`BL-20260718-dont-handroll-fp8-gemm`,
`BL-20260718-deepgemm-ue8m0-prepack`, and
`BL-20260719-single-kernel-span-floor`.

1. Reproduce a stable idle baseline before using speedup claims.
2. Primary path: reproduce and improve a **single-launch fused split-K Triton**
   kernel for K=2048, N=4096; FP32 partials; fused reduction; reusable
   per-device/per-stream semaphore. Do not add per-call memset/zeros launch.
3. Compare against exact per-call fused UE8M0 packing + packed DeepGEMM, with
   pack-only, GEMM-only diagnostic and legal end-to-end floors.
4. Source-level optimization is allowed when NCU shows headroom:
   - Task-local Triton/CUDA/CuTe split-K, TMA/tcgen05 and shape-specialized
     source under `candidate/`.
   - Isolated `/home/qinhaiyan/DeepGEMM-GLM52` fork via
     `deep_gemm_experimental`, with commit-partitioned overlay/cache.
   - Never overwrite Harness stock `deep_gemm`; reference remains frozen.
5. Use one mechanism per source attempt, keep build provenance/rollback and
   attempt DAG. Preserve fastest correct candidate.

## Hard rules

- Never edit shared Kernel-Harness or change cost/peaks/oracle/timing/tolerance.
- Stateless per call; no cached transformed operands/results, input mutation,
  re-quantization, precomputed outputs, timer or host-side exploits.
- Avoid naive CUDA-core/low-occupancy GEMM as default; custom split-K is allowed
  specifically because same-family evidence shows launch-bound headroom.
- Multi-kernel paths must account for CUPTI device span; fuse pack/reduce and
  avoid host gaps.
- TARGET MET requires three complete authoritative idle-GPU gates and per-shape
  medians strictly above 15%.
- If unreachable, produce reviewed no-go with floors, NCU, best candidate and
  attempt DAG.

## Required artifacts

- `candidate/`, `docs/run_log.md`, `docs/results.md`, `docs/attempt_dag.md`.
- Reproduced split-K implementation and evidence, NCU/nsys, floor breakdown,
  source patches/fork commits, three-gate confirmation and layer acceptance.

## Humanize command

```text
/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```
