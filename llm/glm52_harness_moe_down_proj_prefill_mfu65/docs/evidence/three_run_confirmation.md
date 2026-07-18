# Three-Run Authoritative Confirmation — Candidate v1 (per-shape pdl/compiled_dims)

Candidate sha256: 0ae7fe6b737c... (candidate/candidate.py)
All runs: idle GPU 1 (0% util, 0 MiB, no compute procs) verified immediately before each.
Protocol: CUPTI cold-L2 device-kernel median, warmup=3 repeat=10 iters=30, seed=0.

| M | run | cand_us | ref_us | speedup | sp_cons | verdict | MFU |
|---|---|---|---|---|---|---|---|
| 1024 | 1 | 94.37 | 95.73 | 1.014x | 1.013x | WIN | 48.55% |
| 1024 | 2 | 94.37 | 95.79 | 1.015x | 1.011x | WIN | 48.55% |
| 1024 | 3 | 94.45 | 95.89 | 1.015x | 1.003x | WIN | 48.51% |
| 2048 | 1 | 163.59 | 163.70 | 1.001x | 0.997x | neutral | 56.01% |
| 2048 | 2 | 163.64 | 163.74 | 1.001x | 0.999x | neutral | 55.99% |
| 2048 | 3 | 163.69 | 163.76 | 1.000x | 0.999x | neutral | 55.98% |
| 4096 | 1 | 316.15 | 319.37 | 1.010x | 1.007x | WIN | 57.96% |
| 4096 | 2 | 316.71 | 319.28 | 1.008x | 1.003x | WIN | 57.86% |
| 4096 | 3 | 315.44 | 319.65 | 1.013x | 0.991x | neutral | 58.09% |

## Gate outcome (all 3 runs): EXIT 0 — performance_gate MET (>=1 WIN, 0 regressions), VERDICT CORRECT.
- M=1024: robust WIN (3/3), ~1.014x, driven by pdl=True (launch-latency overlap across scale-prep->GEMM).
- M=2048: neutral (3/3), cdims=mnk within noise.
- M=4096: WIN in 2/3, cdims=mnk ~1.01x, conservative margin flickers at the noise band.
- 0 regressions across all 9 shape-runs. calc_diff=0.0 and post-timing correct on every shape/run.

## MFU vs 65% hard target (authoritative medians)
| M | median MFU | 65% target | median latency us | ceiling us | reaches target? |
|---|---|---|---|---|---|
| 1024 | 48.54% | 65% | 94.37 | 70.481 | NO |
| 2048 | 55.99% | 65% | 163.64 | 140.963 | NO |
| 4096 | 57.97% | 65% | 316.15 | 281.926 | NO |

**Classification: PARTIAL WIN** — genuine correct harness win (AC-3, 3-run confirmed),
but no shape reaches >=65% MFU or its latency ceiling (AC-4 not met). Per DEC-1 this is
NOT TARGET MET. The 65% gap (1.34x/1.16x/1.12x on the medians) is far beyond the
measured caller-knob ceiling; the NO-GO on the hard target is grounded by NCU below.
