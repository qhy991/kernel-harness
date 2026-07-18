## Mandatory constraints

- Seed the complete proven hbm35 candidate directory; never edit Harness.
- Hard target: both M=16 and M=32 >=40% HBM; stretch >=42%.
- Ceilings: 31.611 us / 31.757 us; median of three idle-GPU gates.
- Apply `BL-20260718-fused-repack-single-launch` and
  `BL-20260718-dont-handroll-fp8-gemm`.
- Stateless per-call exact packing only; no persistent transformed data.
- Use NCU/nsys before CUDA/CuTe escalation and preserve raw profiler evidence.
- CUDA/CuTe/CuTile work should first target scale-pack and launch overhead.
- Main GEMM replacement requires a named NCU limitation and roofline case.
- Produce candidate, run log, results, attempt DAG, three-run confirmation, and
  `accept_layer.py` layer-speedup evidence.
