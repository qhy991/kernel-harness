## Mandatory constraints

- Frozen task: `glm52/absorbed_W_UK_decode`, batch=64, K=192, N=512,
  M in {16,32}, per-tensor FP8 scales, BF16 output.
- Hard target is strictly >72% HBM on both shapes: M16 `<1.308444444 us`,
  M32 `<1.524622222 us`; equality misses. Stretch is >=75%.
- Baseline is 4.936/5.168 us and 19.09%/21.24% HBM on idle GPU 3.
- Apply `BL-20260719-single-kernel-span-floor`; measure the same-protocol
  single-kernel floor before broad implementation search.
- Never edit shared Harness. Copy/hash the seed and evaluate task-local
  candidates via `run.sh --candidate`.
- Preserve exact stateless per-call computation; no cached results/transforms,
  input mutation, timer manipulation, or workload/cost-model changes.
- Use NCU evidence before custom SM100 work. If legal headroom remains, test
  swap-AB, persistent 64-head scheduling, CUTLASS/FlashInfer configs, CuTe-DSL,
  and shape-specialized tiles.
- Three idle-GPU gates confirm a target win; otherwise require an independently
  reviewed floor-based no-go and preserve the best correct candidate.
- Produce run log, results, attempt DAG, raw profiling/floor evidence,
  three-gate confirmation, and layer-swap acceptance.
