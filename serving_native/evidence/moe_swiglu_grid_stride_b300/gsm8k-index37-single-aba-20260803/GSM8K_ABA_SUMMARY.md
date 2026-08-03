# GSM8K 1-example A/B/A quality summary

Classification: **exact_metric_match**.

| arm | correct | total | accuracy | latency (s) | output tok/s |
|---|---:|---:|---:|---:|---:|
| winners_before | 1 | 1 | 100.00% | 2.574 | 36.51 |
| swiglu | 1 | 1 | 100.00% | 2.347 | 40.06 |
| winners_after | 1 | 1 | 100.00% | 2.587 | 36.34 |

- Candidate minus baseline-score midpoint: +0.00 percentage points.
- Baseline self-restart correctness differences: 0/1.
- Before/candidate correctness differences: 0/1.
- Stable-baseline-correct questions regressed by candidate: 0 ([]).
- Exact response text is diagnostic only; the primary gate is answer accuracy and per-question correctness under the frozen prompt set.
