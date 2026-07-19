## Mandatory constraints

- Frozen `glm52/index_q_upproj_decode`: M={16,32}, K=2048, N=4096.
- Strict >15% HBM both shapes: M16 `<7.129600000 us`,
  M32 `<7.266986667 us`; equality misses; stretch >=18%.
- Reproduce stable idle baseline; current local probe was timing-unstable.
- User prior (~6%, fused split-K Triton ~2.5x) is a required lead to reproduce.
- Primary source path: single-launch fused split-K Triton with FP32 partials,
  fused reduction and reused semaphore; no per-call memset/zeros.
- Also measure fused exact UE8M0 pack + packed DeepGEMM.
- NCU-gated source options include task-local CUDA/CuTe and isolated
  DeepGEMM-GLM52 fork. Never overwrite stock Harness `.venv`.
- No Harness/cost/oracle/timing edits, cache, input mutation, timer exploits,
  re-quantization or fallback target proof.
- Three idle-GPU gates confirm target; otherwise reviewed no-go with floors,
  NCU, attempt DAG and fastest correct candidate.
