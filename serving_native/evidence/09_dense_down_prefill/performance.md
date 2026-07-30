# Task 09 fair performance evidence

## Contract

Every lane used one process, one logical device, one nondefault caller stream,
production PDL initialized once, JIT/build outside timing, three independent
series, 50 pairs per series, and alternating AB/BA order. Each series was
audited independently on pooled, order-balanced, AB-median, and BA-median
speedup. Promotion requires all four values to be finite and at least 1.03.

`results/performance.audit.json` independently reconstructs the estimators from
all 3,000 retained timed samples and rejects malformed ordering, incomplete
pairs, changed counts, non-finite latency, and recorded-estimator tampering.

## A0 identity controls

All twelve A0 boundary series were neutral:

| Boundary | Pooled across series | Order-balanced across series |
| --- | ---: | ---: |
| packed GEMM leaf | `0.993818–1.002726` | `0.993483–1.003567` |
| BF16 quantize plus GEMM apply | `0.992096–1.007938` | `0.994860–1.007179` |
| complete shared MLP | `0.995635–1.001397` | `0.995883–1.001221` |
| local shared/routed merge arithmetic | `1.000331–1.004144` | `0.996901–1.002918` |

All A0 AB and BA medians also remained inside `[0.97,1.03]`. Independent
identity controls around A1 and B1 were neutral as well; the global identity
range across all four estimators was `0.984813–1.023969`.

## A1 fixed DeepGEMM dimensions

| Candidate | Series | pooled | balanced | AB median | BA median |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed NK | 1 | `0.993870` | `0.994262` | `0.986771` | `1.001809` |
| fixed NK | 2 | `0.997345` | `0.999112` | `0.995198` | `1.003041` |
| fixed NK | 3 | `1.005944` | `1.004922` | `0.985824` | `1.024390` |
| fixed MNK | 1 | `0.998811` | `1.010136` | `0.996437` | `1.024024` |
| fixed MNK | 2 | `1.001486` | `1.007711` | `1.001790` | `1.013666` |
| fixed MNK | 3 | `1.008336` | `1.014567` | `1.005422` | `1.023795` |

Both routes are rejected. Fixed M was eligible only because immutable local
M4096 reachability had been proved. No per-call tile/stage mutation followed:
fixed dimensions exposed no stable headroom and the exact stock resource model
did not justify one bounded change.

## B1 two-SM CUTLASS

| Candidate | Series | pooled | balanced | AB median | BA median |
| --- | ---: | ---: | ---: | ---: | ---: |
| overall `256x128x128` | 1 | `0.342558` | `0.337275` | `0.323112` | `0.352058` |
| overall `256x128x128` | 2 | `0.335042` | `0.338917` | `0.320241` | `0.358683` |
| overall `256x128x128` | 3 | `0.344414` | `0.339457` | `0.320594` | `0.359429` |
| overall `256x256x128` | 1 | `0.599699` | `0.606010` | `0.572581` | `0.641390` |
| overall `256x256x128` | 2 | `0.588894` | `0.590889` | `0.554450` | `0.629723` |
| overall `256x256x128` | 3 | `0.607983` | `0.598271` | `0.560737` | `0.638318` |

The authoritative CUDA-event medians were approximately `0.0631–0.0661 ms`
for stock, `0.1921–0.1935 ms` for the narrower B1 variant, and
`0.1054–0.1072 ms` for the wider B1 variant. These values are cited only from
`results/b1.json`; the table above is the promotion decision.

## Nsys critical-path evidence

The same-lock Nsys capture is qualitative because profiling changes timing.
Its projected medians were:

| NVTX range | Instances | Projected median |
| --- | ---: | ---: |
| stock leaf | 6 | `35.232 us` |
| B1 `256x256x128` leaf | 6 | `93.248 us` |
| stock shared MLP plus local merge | 6 | `150.416 us` |
| B1-substituted shared MLP plus local merge | 6 | `216.063 us` |

The region contains the exact stock gate-up/quantization, stock SwiGLU, down
quantization/GEMM, and local shared+routed merge arithmetic. It does not
recreate unavailable checkpoint-backed TP8/DP8/EP8 DeepEP overlap.

The raw capture is `runtime/task09.nsys-rep.gz`; exact artifact hashes and the
uncommitted derived SQLite hash are in `runtime/profiler_manifest.json`.
