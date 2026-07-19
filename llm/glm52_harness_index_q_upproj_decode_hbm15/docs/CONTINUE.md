# CONTINUE — index_q_upproj_decode >15% HBM

## Status: RESOLVED — reviewed no-go for strict >15% (strong stable WIN)

Round 1 ran task6 (NCU) + task7 (source mechanism). Outcome:

- **Fastest correct candidate = TMA-streamed split-K** (`candidate/candidate.py`).
  Three authoritative repeat=10 idle gates: **M16 7.33us/14.59%, M32 8.44us/12.90%**,
  spread ≤1.015, calc_diff ≤5.3e-10, WIN 3.1x both shapes.
- **Strict >15% NOT met**: M16 1.03x short, M32 1.16x short. Reviewed no-go.
- Round-0 acc-based kernel preserved in `candidate_acc/`.

## Why (grounded, see docs/results.md + run_log.md R1.1–R1.7)

1. NCU: acc kernel was **latency-bound** (long_scoreboard 6.6, DRAM 10%, W read once).
2. TMA async loads fixed the stall (6.6→1.2) and lifted M32 11.2%→12.9%, M16 13.2%→14.6%.
3. TMA kernel is now **occupancy-bound** (0.20 eligible warps/cyc, occ 5%). Every
   lever to add CTAs (SPLIT_K↑, BLOCK_N↓) is measured net-negative; BLOCK_K↑ is
   blocked by a Triton tensor-slice limitation.
4. **Physical floor**: the 2D fp8 tiled read of W *alone* is 7.42us/14.1% — already
   below both 15% targets (7.13/7.27us). Only the flat 1D read (5.10us) clears it,
   and it cannot feed an MMA. `dot_scaled` MXFP8 was 2x slower (rejected).

## If resumed

The result is complete (three gates + NCU + floors + attempt DAG). Only a
hand-tuned CuTe SM100 kernel remains untried, but it would drive the same
TMA/tcgen05 hardware into the same occupancy wall and the same 2D-tiled read floor
(> target) — judged below-ROI. Scripts: `scripts/proto_tma.py` (winner sweep),
`proto_tma_debug.py`, `proto_scaled*.py` (dot_scaled), `flat_sol.py`/`stream_sol.py`
(floors), `ncu_tma.py`/`ncu_driver.py` (profiling), `sweep.py` (acc tuning).
