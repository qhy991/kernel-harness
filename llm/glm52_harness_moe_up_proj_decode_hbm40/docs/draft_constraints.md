## Mandatory constraints

- Frozen independent `moe_up_proj_decode`; do not replace with fused w13.
- E=8, K=6144, N=2048, M={16,32}, expected_m=128.
- HBM >=40% inclusive: <=31.882240 us / <=32.299520 us.
- Three idle baselines, then port proven fused exact UE8M0 pack.
- Pack is per-call and timed; no cross-call transformed-scale cache.
- Task-local source and isolated DeepGEMM fork are allowed; stock is frozen.
- NCU and one mechanism per attempt; provenance, rollback, attempt DAG.
- Three idle gates or reviewed no-go with fastest correct candidate.
