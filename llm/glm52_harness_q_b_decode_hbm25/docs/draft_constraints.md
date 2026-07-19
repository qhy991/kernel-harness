## Mandatory constraints

- Frozen task: `glm52/q_b_decode`, M=16 and M=32, N=16384, K=2048.
- Hard target is strictly >25% HBM on both shapes: M16 `<17.060352 us`, M32
  `<17.339392 us`. Equality is a miss. Stretch is >=27% on both.
- Never edit the shared Harness tree. Copy and hash the Harness seed, then use
  the task-local candidate with `run.sh --candidate`.
- Maintain exact correctness and stateless per-call execution. No cached
  transformed operands, input mutation, re-quantization, or timer manipulation.
- Apply `BL-20260718-deepgemm-ue8m0-prepack`,
  `BL-20260718-fused-repack-single-launch`,
  `BL-20260718-dont-handroll-fp8-gemm`, and
  `BL-20260719-single-kernel-span-floor`.
- Profile first. Prioritize exact UE8M0 prepack plus packed DeepGEMM and fused
  single-launch scale repacking; measure the prepacked GEMM floor and the
  single-kernel span floor before a custom pack rewrite; do not replace the
  FP8 GEMM without evidence.
- Save and restore all DeepGEMM global launch settings so reference timing is
  uncontaminated.
- Three complete idle-GPU gates confirm the target using per-shape medians.
- Produce candidate, run log, results, attempt DAG, raw profiler evidence,
  three-gate confirmation, and layer-swap acceptance.
