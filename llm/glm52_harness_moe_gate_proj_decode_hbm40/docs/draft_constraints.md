## Mandatory constraints

- Frozen `moe_gate_proj_decode`: E=8, K=6144, N=2048, M={16,32},
  expected_m=128, masked grouped DeepGEMM and f32 block scales.
- HBM >=40% inclusive: M16 <=31.882240 us, M32 <=32.299520 us.
- Reproduce three idle baselines; reject the observed unstable M16 run.
- First port the proven moe_down exact fused UE8M0 pack mechanism.
- Pack is per-call and timed; no cached weight/scale transform.
- Source optimization may use task-local pack/CUDA/CuTe or isolated
  DeepGEMM-GLM52 grouped/masked fork; never overwrite Harness stock.
- One mechanism per attempt with NCU, provenance, rollback and attempt DAG.
- Three idle gates confirm target; otherwise reviewed no-go.
