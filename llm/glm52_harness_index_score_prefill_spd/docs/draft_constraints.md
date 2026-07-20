## Mandatory constraints (PREFILL index_score)

- Phase **prefill**; backend **`fp8_mqa_logits`** (dense), not paged.
- Target: CUPTI ≥1.10× all shapes (stretch 1.25×); Graph no regress.
- Do **not** chase decode ≥82% HBM.
- BitLessons: single-kernel-span-floor, latency-util-equivalence.
- Source OK: DeepGEMM-GLM52 fork on dense MQA logits, or task-local CUDA/CuTe.
- Forbidden: UE8M0 pack path; hand-roll FP8 GEMM; overwrite stock DeepGEMM.
- Three idle-GPU gates or reviewed no-go.
