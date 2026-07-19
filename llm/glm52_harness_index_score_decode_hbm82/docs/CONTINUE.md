# CONTINUE — index_score_decode HBM >=82%

Prior session died during plan-compliance bootstrap. Restart RLCR execution.

## Contract
- stock deep_gemm.fp8_paged_mqa_logits(clean_logits=False)
- M16 bytes 142673920 -> <=21.749073171 us; M32 285347840 -> <=43.498146341 us
- Equality at 82% passes.

## Resume path
Follow .humanize/kernel-agent/refined-plan.md and docs/prior_knowledge.md.
First: three idle baselines + span floor, then NCU stock paged MQA, then source
attempts via isolated DeepGEMM-GLM52 fork or task-local CUDA/CuTe.
Do not overwrite Harness stock deep_gemm.
