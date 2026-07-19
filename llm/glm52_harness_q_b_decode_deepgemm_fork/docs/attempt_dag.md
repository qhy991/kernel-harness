# Attempt ledger — DeepGEMM fork q_b

| ID | Change | Evidence | Outcome |
|---|---|---|---|
| A0 | Bootstrap fork at v0.1.4, overlay build, dual loader | smoke_dual PASS; stock path site-packages | keep |
| A1 | Unmodified fork vs stock on q_b inputs | bitwise equal, calc_diff=0 | keep |
| A2 | Candidate = UE8M0 pack + fork `fp8_gemm_nt` | harness WIN ~29% HBM | keep |
| A3 | NCU packed GEMM M16 | DRAM~35%, grid=148, 128 tiles | diagnose |
| A4 | Clamp single-wave `num_sms` to last_wave_util | config shows 128; 3-gate median ~29.3% HBM | **ship** |

No further GEMM rewrites in this round; packing + SMS clamp cleared the >25% gate.
