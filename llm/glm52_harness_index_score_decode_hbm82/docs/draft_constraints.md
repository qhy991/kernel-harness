## Mandatory constraints

- Frozen `glm52/index_score_decode`: paged FP8 MQA logits, M={16,32},
  S=65536, 32 heads, 128 dim, `clean_logits=False`.
- HBM >=82% inclusive on both: M16 `<=21.749073171 us`,
  M32 `<=43.498146341 us`; stretch >=85%.
- Reproduce three idle baselines because local 54/61% differs from user 73%.
- Apply span-floor, latency-util-equivalence and single-launch BitLessons.
- Source-level optimization is explicitly allowed: task-local CUDA/CuTe or
  isolated DeepGEMM-GLM52 paged-MQA fork. Never overwrite stock Harness package.
- NCU first; one mechanism per source attempt; commit-partitioned overlays,
  correctness/timing/provenance/rollback.
- Preserve schedule, page tables, scales folded into weights, clean_logits,
  cost model, oracle, timing and tolerances.
- No cache/input mutation/multi-launch gaps/timer exploit/fallback target proof.
- Three idle gates confirm target; otherwise reviewed no-go with NCU and best
  correct candidate.
