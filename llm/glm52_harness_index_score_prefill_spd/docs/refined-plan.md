# Prefill index_score — drop-in ≥1.10× (refined plan)

## Goal
Optimize `glm52/index_score_prefill` (`deep_gemm.fp8_mqa_logits` dense) to ≥1.10× CUPTI on all M, Graph no regress. Layer ~20–28%.

## Acceptance
- AC1: Idle baseline.
- AC2: Correctness + calc_diff≤5e-6; weights already include scales.
- AC3: Span floor + NCU dense MQA logits.
- AC4: DeepGEMM-GLM52 fork and/or task-local CUDA/CuTe.
- AC5: Three-gate ≥1.10×; Graph smoke.
- AC6: Else no-go dossier.

## Forbidden
Decode 82% HBM; UE8M0 pack; paged MQA path; overwrite stock DeepGEMM.

## Tasks
1 baseline → 2 floor/NCU → 3 fork/local source → 4 gate → 5 three-gate or no-go.
