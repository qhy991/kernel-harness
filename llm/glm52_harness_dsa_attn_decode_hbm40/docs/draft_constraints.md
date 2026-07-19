## Mandatory constraints

- Frozen task `glm52/dsa_attn_decode`: BF16 sparse MLA, M={16,32},
  heads=64, d_qk=576, d_v=512, topk=2048, S=65536.
- Strict >40% HBM on both: M16 `<12.533760 us`, M32 `<25.067520 us`;
  equality misses; stretch >=45%.
- Baseline 45.488/46.952 us, 11.02%/21.36% HBM, calc_diff 0.
- Apply `BL-20260716-mla-occupancy-wall`,
  `BL-20260719-single-kernel-span-floor`,
  `BL-20260716-retarget-overwrites-solution`.
- Never edit shared Harness. Source optimization is allowed: task-local
  CUDA/CuTe/FlashMLA and/or isolated FlashMLA/sgl-kernel fork. Do not overwrite
  Harness `.venv`; frozen stock reference stays unchanged.
- Use NCU before source work; one mechanism per source attempt with build
  provenance, correctness, timing and rollback.
- Avoid repeated pure Triton occupancy-wall and duplicate-gather multi-kernel
  directions unless new profiler evidence overturns prior results.
- Stateless per call; no cache/input mutation/timer tricks/fallback target proof.
- Three idle-GPU gates confirm win; otherwise independently reviewed no-go with
  floors, NCU, attempt DAG and best correct candidate.
