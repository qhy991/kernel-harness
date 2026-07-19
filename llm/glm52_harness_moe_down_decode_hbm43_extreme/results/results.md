# Results — glm52 moe_down_proj_decode HBM43 extreme (Round 0)

## Verdict: EVIDENCE-BACKED NO-GO for the hard ≥43% target (AC-6.2)

The hard target (median ≥43% HBM on BOTH M=16 and M=32 across three authoritative
idle-GPU gates) is **not met** and is proven unreachable within the campaign's
constraints. A real native CUDA pack was implemented, verified byte-identical,
measured, and geometry-swept; it does not beat the seed. Both bottom out at a fixed
pack floor that exceeds the M=16 budget. Codex independently confirms `NO_GO_SOUND`.

## Authoritative idle-GPU results (three gates each, GPU 1 verified idle, base clock)
| Candidate | M=16 median | M=16 HBM | M=32 median | M=32 HBM | correct | vs reference |
|-----------|------------:|---------:|------------:|---------:|:-------:|:-----------:|
| **Seed (shipped)** | 31.256 µs | **41.00%** | 31.280 µs | **41.71%** | calc_diff=0 | win/win |
| CUDA native pack | 31.248 µs | 41.01% | 31.280 µs | 41.71% | calc_diff=0 | win/win |
| 43% ceiling | 29.806 µs | 43.00% | 30.342 µs | 43.00% | — | — |
| 44% stretch ceiling | 29.128 µs | 44.00% | 29.652 µs | 44.00% | — | — |

- Both candidates are correct on both shapes (calc_diff = 0.0, byte-exact) and beat the
  frozen reference; neither reaches 43%. Stretch 44% not reached. Gap to 43% ≈ 2 pp.
- Seed and CUDA are identical within noise → the native pack yields no end-to-end gain.

## Why 43% is unreachable (proof)
1. run() is exactly two device kernels: the scale pack + the preserved masked DeepGEMM.
   Harness metric = CUPTI cold-L2 device-kernel span (max end − min start).
2. Cold-L2 decomposition: GEMM floor ~28.34 µs (fixed, preserved); pack ~2.67 µs;
   inter-kernel device gap ~0.2 µs. → M=16 pack+gap budget for 43% = **1.438 µs**.
3. Pack floor is **irreducible ~2.4–2.6 µs**, established four independent ways:
   - Native CUDA pack ≈ Triton seed (2.64 vs 2.67 µs).
   - 12-combo geometry sweep: floor is geometry-insensitive.
   - NCU: only ~1536 weight runs → single partial wave (0.18–0.65), can't fill B200;
     latency/launch-drain bound, not bandwidth bound (DRAM 0.24%, writes L2-absorbed).
   - Floor test: a compact pack writing 22 KB (no 786 KB broadcast) still costs 2.37 µs.
4. `T_gemm_floor (28.34) + T_pack_achievable (≥2.37) > 29.806 µs` (M=16 ceiling). The
   pack alone exceeds the entire M=16 budget, so no in-scope lever closes the gap.
5. The compact-scale DeepGEMM interface is ruled out twice: saves ≤0.26 µs (insufficient)
   AND breaks byte-identity (AC-2/DEC-2). GEMM replacement is out of scope (preserve the
   masked DeepGEMM path; NCU shows tiny-M occupancy limits, not cheaply-recoverable headroom).

## Measurement validity
GPU clock drift observed: a genuinely idle GPU runs at base SM clock (~41%); a
memory-resident neighbor boosts clocks (best-case ~42–43%). The authoritative idle
gate condition (memory at baseline) is the base-clock ~41% one; the boosted readings
are not a valid gate. All reported gates verified idle (GATE_META=CLEAN in each log).

## Acceptance criteria status
| AC | Status | Evidence |
|----|--------|----------|
| AC-1 seed copied + reproduced | MET | `candidate/` byte-identical to hbm40 seed; gates 1–3 ~41%/41.7% |
| AC-2 correctness + byte-identity | MET | `results/verify/verify_pack.log`, calc_diff=0 all gates |
| AC-3 stateless / no harness edits | MET | per-call pack; harness tree untouched |
| AC-4 profiling decomposition | MET | `results/profiling/decomposition-analysis.md` + raw ncu/nsys |
| AC-5 real native pack measured | MET | `results/attempts/cuda_native_pack/`, sweep, floor test |
| AC-6 defensible terminal state | MET via AC-6.2 | evidence-backed no-go (this doc + codex review) |
| AC-6.1 hard target ≥43% both | NOT MET | ~41.0%/41.7% idle authoritative |
| AC-7 stretch reported separately | MET | 44% not reached; reported separately here |
| AC-8 artifacts + best candidate preserved | MET | this dir; seed shipped; CUDA attempt archived |
| AC-9 BitLessons applied | MET | prepack + single-launch (see run-log, bitlesson.md) |
| AC-10 idle GPU 1 only | MET | REMOTE_GPU_ID=1; every gate verified idle |

## Artifacts index
- `candidate/candidate.py` — shipped best correct candidate (hbm40 seed).
- `results/run-log.md` — full narrative.
- `results/results.md` — this file.
- `results/attempt-dag.md` — attempt DAG.
- `results/three-run-confirmation.md` — the authoritative 3-gate medians.
- `results/gates/*.log` — all gate logs (seed, cuda, final) with GATE_META idle tags.
- `results/attempts/seed_candidate.py`, `results/attempts/cuda_native_pack/` — attempts.
- `results/profiling/` — decomposition-analysis.md, codex-budget-analysis.md,
  codex-nogo-review.md, sweep_geometry.log, floor_test.log, and raw
  `pack_ncu_m16.ncu-rep`, `cudapack_ncu_m16.ncu-rep`, `gemm_ncu_m16.ncu-rep`,
  `run_nsys_m16.nsys-rep`. (The raw `.ncu-rep`/`.nsys-rep` binaries are preserved in the
  worktree but gitignored per repo convention; their extracted metrics are in
  decomposition-analysis.md and the `*_ncu`/`*nsys` log excerpts.)
- `results/verify/` — verify_pack.log (byte-identity), multi_swap_acceptance.log.
