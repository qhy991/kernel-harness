# CONTINUE — moe_up_proj_decode >=40% HBM

Prior RLCR session hit API disconnect / 100% context after task7.
Do NOT restart from scratch. Finalize TARGET MET.

## Already done
- Fused exact UE8M0 pack + disable_ue8m0_cast + deep_gemm.set_pdl(True) save/restore.
- Three final gates on idle GPU exist in docs/attempts/final_gate_{1,2,3}.json:
  median M16 ~30.855 us / 41.33% HBM; M32 ~30.952 us / 41.74% HBM.
  Both clear inclusive 40% limits (31.882240 / 32.299520 us).
- Correctness PASS, calc_diff 0.

## Your job (task8 only)
1. Write docs/results.md, docs/run_log.md, docs/attempt_dag.md with TARGET MET.
2. Ensure candidate/ is the final runnable winner.
3. Commit worktree artifacts.
4. Stop. Do not open new optimization rounds.
