## Mandatory constraints

- Seed the complete proven hbm40 candidate directory; never edit Harness.
- Hard target: both M=16 and M=32 >=43% HBM; stretch >=44%.
- Ceilings: 29.806 us / 30.342 us; median of three idle-GPU gates.
- Apply `BL-20260718-deepgemm-ue8m0-prepack` and
  `BL-20260718-fused-repack-single-launch`.
- Stateless exact per-call pack only; no cached transformed data.
- Require a measured CUDA/CuTe/CuTile pack attempt after NCU/nsys profiling.
- Preserve packed masked DeepGEMM unless evidence supports main-kernel work.
- Produce candidate, run log, results, attempt DAG, raw profiler reports,
  three-run confirmation, and multi-swap layer acceptance.
