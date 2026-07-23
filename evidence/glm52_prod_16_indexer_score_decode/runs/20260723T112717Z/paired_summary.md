# Paired indexer score/top-k summary

All speedups are medians of same-process interleaved per-pair `reference_ms / candidate_ms` ratios.

| Mode | M | Candidate | Series speedups | Median | Min | 3% in every series | Correct |
|---|---:|---|---|---:|---:|---|---|
| cuda_graph | 16 | cutedsl | 0.989390x, 0.984760x, 0.994448x | 0.989390x | 0.984760x | False | True |
| cuda_graph | 16 | identity | 0.969026x, 0.954512x, 0.987408x | 0.969026x | 0.954512x | False | True |
| cuda_graph | 32 | cutedsl | 0.991197x, 0.987762x, 0.998347x | 0.991197x | 0.987762x | False | True |
| cuda_graph | 32 | identity | 0.960339x, 0.952906x, 0.949490x | 0.952906x | 0.949490x | False | True |
| eager | 16 | cutedsl | 0.770309x, 0.789141x, 0.808398x | 0.789141x | 0.770309x | False | True |
| eager | 16 | identity | 0.995444x, 0.988467x, 0.988235x | 0.988467x | 0.988235x | False | True |
| eager | 32 | cutedsl | 0.792202x, 0.813303x, 0.757498x | 0.792202x | 0.757498x | False | True |
| eager | 32 | identity | 0.993148x, 0.986669x, 0.995604x | 0.993148x | 0.986669x | False | True |
