# Task 25 performance evidence

## Protocol

All official CUDA work ran through
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh` with task-local Torch,
Triton, TVM-FFI, DeepGEMM, SGLang, and NCU caches.

For every official lane:

- stock and candidate coexist in one process on the same stream and tensors;
- compilation and warmup precede timing;
- three independent alternating series are retained;
- each series contains ten AB/BA pairs with reversed initial order;
- raw samples and order are persisted;
- pooled, order-balanced, AB-median, and BA-median speedups are recomputed;
- all four estimators must be finite and at least `1.03x` in every series;
- a separately run three-series stock-versus-stock control is retained.

The official corpus has 34 result files and 102 timing series: 16 CUDA
candidate lanes, 16 matching identity lanes, and two best-Triton region lanes.
All correctness checks and standalone audits pass, and all timing files record
clean Kernel-Harness and SGLang source provenance.

## CUDA candidate full matrix

`min-series` is the smallest of all required estimators over the three series.

| Boundary | Bucket | Mode | pooled | order-balanced | AB | BA | min-series | Gate |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| leaf | M16/em4 | eager | 0.935138 | 0.942688 | 0.903261 | 0.983836 | 0.857700 | fail |
| leaf | M16/em4 | graph | 1.530214 | 1.498563 | 1.517510 | 1.479853 | 1.420290 | pass |
| leaf | M16/em5 | eager | 0.899195 | 0.920299 | 0.896040 | 0.945216 | 0.888101 | fail |
| leaf | M16/em5 | graph | 1.564655 | 1.572694 | 1.630332 | 1.517094 | 1.351351 | pass |
| leaf | M32/em8 | eager | 0.937220 | 0.962279 | 0.911572 | 1.015806 | 0.904189 | fail |
| leaf | M32/em8 | graph | 1.507158 | 1.559137 | 1.559322 | 1.558952 | 1.219931 | pass |
| leaf | M32/em9 | eager | 0.967850 | 0.960653 | 0.923885 | 0.998884 | 0.887363 | fail |
| leaf | M32/em9 | graph | 1.635220 | 1.584463 | 1.646552 | 1.524715 | 1.515022 | pass |
| region | M16/em4 | eager | 1.015654 | 1.015975 | 1.016880 | 1.015070 | 1.013736 | fail |
| region | M16/em4 | graph | 1.018438 | 1.018088 | 1.018159 | 1.018018 | 1.010620 | fail |
| region | M16/em5 | eager | 1.017515 | 1.017045 | 1.015277 | 1.018817 | 1.010374 | fail |
| region | M16/em5 | graph | 1.017867 | 1.017943 | 1.018015 | 1.017870 | 1.009697 | fail |
| region | M32/em8 | eager | 1.016535 | 1.017976 | 1.018498 | 1.017455 | 1.011395 | fail |
| region | M32/em8 | graph | 1.017651 | 1.016807 | 1.017860 | 1.015755 | 1.008648 | fail |
| region | M32/em9 | eager | 1.020408 | 1.018719 | 1.019223 | 1.018215 | 1.016345 | fail |
| region | M32/em9 | graph | 1.017084 | 1.017796 | 1.018302 | 1.017289 | 1.008788 | fail |

The graph leaf improvement is real: stock launches 8192 CTAs while the
candidate launches 128 or 256. It is nevertheless only one component of a
roughly 231–232 us region. Candidate region medians are 227–228 us, which is
an honest improvement but not the required 3%.

## Best Triton containing-region check

Before the CUDA fallback, `row2048_w8` was tested at M16/em4:

| Mode | pooled | order-balanced | AB | BA | min-series | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| eager | 1.013375 | 1.011677 | 1.013451 | 1.009905 | 1.009492 | fail |
| graph | 1.018008 | 1.018139 | 1.018831 | 1.017448 | 1.014017 | fail |

This correctly triggered the plan's evidence-gated CUDA fallback. The CUDA
fallback's 0.097 us leaf advantage was too small to change the region result.

## Identity controls and timing caveat

Region identity controls are centered near one: aggregate pooled speedups are
`0.996077x` to `1.004564x`, and order-balanced speedups are `0.999793x` to
`1.004071x`. They validate the decisive containing-region comparison.

Fast eager leaf controls are not centered at one (`0.916100x` to `0.957936x`
pooled). The candidate callable performs Python-side dispatch and output
allocation inside the stream-event bracket, whereas the direct reference
call does not traverse the same candidate wrapper. The same asymmetry appears
when that wrapper delegates directly back to stock. Therefore eager leaf
speedups are not promoted, even where kernel profiling shows a faster launch.
CUDA Graph capture removes that host path and its leaf controls are closer to
one, though noisy at microsecond scale.

This caveat cannot reverse the disposition: the required eager and graph
containing-region controls are stable, and every candidate region estimator
remains below 1.03.

## Artifacts and audit

The machine-readable source of truth is:

- `performance_summary.json`
- `performance_series.csv`
- `results/*.json`
- `audits/*.audit.txt`

`performance_summary.json` records:

```text
all_correct = true
all_self_audits_valid = true
all_clean_provenance = true
candidate_region_gates_passed = 0
candidate_region_lane_count = 10
disposition = no-replacement
```
