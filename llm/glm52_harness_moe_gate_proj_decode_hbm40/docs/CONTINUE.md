# CONTINUE — moe_gate_proj_decode >=40% HBM  —  ✅ TARGET MET (complete)

Resume session ported the same-family packed-UE8M0 winner and cleared both limits.
Nothing left to do; do NOT open new optimization rounds. See `docs/results.md`.

## Outcome
- M16 30.944 us median / **41.21% HBM** (limit 31.882240 us).
- M32 31.028 us median / **41.64% HBM** (limit 32.299520 us).
- Correctness bit-exact (`calc_diff = 0.0`); four idle-GPU gates all `exit_code 0`.
- Winner: `candidate/{candidate.py,scale_pack.cu}` — fused exact UE8M0 pack (1 CUDA
  launch, N-row-expanded weight scale) + `disable_ue8m0_cast=True` + PDL save/restore.
  Stock oracle frozen; no DeepGEMM source fork (AC-5 pruned — only PDL material, applied).

## Deliverables
- `docs/results.md`, `docs/run_log.md`, `docs/attempt_dag.md`
- `docs/baseline/`, `docs/floors/`, `docs/ncu/`, `docs/attempts/final_gate_{1,2,3,4}.json`
- RLCR `round-0-summary.md` + `goal-tracker.md` updated.

---
## (historical) original resume contract
- Masked grouped FP8, E=8 K=6144 N=2048 M={16,32}, expected_m=128.
- Inclusive 40%: M16 <=31.882240 us, M32 <=32.299520 us.
- Same family as moe_up/moe_down.
- Reference port: `…/moe-up-decode-hbm40-…/candidate` (used).
- Seed SHA `08a8d674…fa6a8` (verified). CUDA_VISIBLE_DEVICES from env (GPU 2). API billing.
