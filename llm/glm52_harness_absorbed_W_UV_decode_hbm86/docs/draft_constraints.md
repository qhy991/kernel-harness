## Mandatory constraints

- Frozen task: `glm52/absorbed_W_UV_decode`, batch=64, K=512, N=256,
  M in {16,32}, per-tensor FP8 scales, BF16 output.
- Hard target is strictly >86% HBM on both shapes: M16 `<1.371683721 us`,
  M32 `<1.524093023 us`; equality misses. Stretch is >=90%.
- Baseline is 5.408/5.728 us and 21.81%/22.88% HBM on idle GPU 2.
- Apply `BL-20260719-single-kernel-span-floor`; measure the exact-protocol
  single-kernel floor before broad implementation search.
- Never edit shared Harness. Copy/hash seed and evaluate via `run.sh --candidate`.
- Source-level optimization is an allowed and preferred upper path when the
  floor leaves headroom: task-local CUDA/CuTe/CUTLASS BMM and/or an isolated
  fork of `sgl-kernel` / FlashInfer `bmm_fp8` backend. Do not overwrite stock
  Harness `.venv` packages; reference stays frozen `sgl_kernel.bmm_fp8`.
- Preserve stateless per-call computation; no cached results/transforms, input
  mutation, timer manipulation, workload/cost changes or fallback target proof.
- Use NCU evidence before custom SM100 work. If legal headroom remains, test
  swap-AB, persistent 64-head scheduling, CUTLASS/FlashInfer configs, CuTe-DSL,
  shape-specialized tiles, and backend-source edits one mechanism at a time.
- Three idle-GPU gates confirm a target win; otherwise require an independently
  reviewed floor-based no-go and preserve the best correct candidate.
- Produce run log, results, attempt DAG, profiler/floor evidence, three-gate
  confirmation and layer-swap acceptance.
