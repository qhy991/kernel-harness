# Prefill DSA — drop-in ≥1.15× (refined plan)

## Goal
Optimize `glm52/dsa_prefill_attn` so CUPTI median speedup ≥1.15× on M=1024/2048/4096 vs stock FlashMLA, without Graph regression. Layer share ~27–47%.

## Acceptance
- AC1: Seed hash + idle baseline.
- AC2: Correctness FlashMLA three-layer + calc_diff≤5e-6; stateless.
- AC3: Span floor + NCU stock FlashMLA.
- AC4: ≥1 source attempt (FlashMLA/sgl-kernel fork or task-local CuTe/CUDA).
- AC5: Three-gate CUPTI ≥1.15× all shapes; Graph smoke no regress.
- AC6: Else reviewed no-go with floors/NCU/DAG.

## Path
Upper: single-launch sparse MLA with in-kernel FP32 reduce (fork or local).
Lower: evidenced no-go after floor+NCU+source attempts.
Forbidden: BF16 partial split merge; pure Triton; decode 40% HBM gate.

## Tasks
1 baseline → 2 floor/NCU → 3 analyze → 4 source attempt → 5 gate → 6 iterate → 7 three-gate or no-go.
