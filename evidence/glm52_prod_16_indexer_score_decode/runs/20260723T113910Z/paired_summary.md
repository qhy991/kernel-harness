# Paired indexer score/top-k summary

All speedups are medians of same-process interleaved per-pair `reference_ms / candidate_ms` ratios.

| Mode | M | Candidate | Series speedups | Median | Min | 3% in every series | Correct |
|---|---:|---|---|---:|---:|---|---|
| cuda_graph | 16 | cutedsl | 1.019197x, 1.003703x, 1.011231x | 1.011231x | 1.003703x | False | True |
| cuda_graph | 16 | identity | 0.990401x, 0.990377x, 0.980949x | 0.990377x | 0.980949x | False | True |
| cuda_graph | 32 | cutedsl | 0.977756x, 1.040790x, 1.040749x | 1.040749x | 0.977756x | False | True |
| cuda_graph | 32 | identity | 0.960079x, 0.984434x, 0.999203x | 0.984434x | 0.960079x | False | True |
| eager | 16 | cutedsl | 0.819856x, 0.805730x, 0.802370x | 0.805730x | 0.802370x | False | True |
| eager | 16 | identity | 0.987783x, 1.003506x, 1.010671x | 1.003506x | 0.987783x | False | True |
| eager | 32 | cutedsl | 0.798817x, 0.780203x, 0.791694x | 0.791694x | 0.780203x | False | True |
| eager | 32 | identity | 0.990248x, 0.992583x, 0.993987x | 0.992583x | 0.990248x | False | True |
