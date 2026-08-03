# GSM8K 50-example A/B/A quality summary

Classification: **metric_shift_outside_baseline_restart_bracket**.

| arm | correct | total | accuracy | latency (s) | output tok/s |
|---|---:|---:|---:|---:|---:|
| winners_before | 49 | 50 | 98.00% | 10.366 | 539.58 |
| swiglu | 48 | 50 | 96.00% | 7.101 | 725.94 |
| winners_after | 49 | 50 | 98.00% | 7.282 | 722.45 |

- Candidate minus baseline-score midpoint: -2.00 percentage points.
- Baseline self-restart correctness differences: 0/50.
- Before/candidate correctness differences: 1/50.
- Stable-baseline-correct questions regressed by candidate: 1 ([37]).
- Exact response text is diagnostic only; the primary gate is answer accuracy and per-question correctness under the frozen prompt set.
