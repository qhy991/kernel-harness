# Task-25 SwiGLU fallback-decision profile

## Question and answer

This run answers one bounded question: whether the best correct Triton leaf
leaves enough recoverable kernel latency for a standalone CUDA rewrite to
lift the full W13 → activation → W2 region above 1.03×.

The answer was **only marginally plausible**, so one bounded CUDA fallback was
warranted but a broader CUDA search was not. The best Triton kernel reduced
the ordinary profiler latency from 7.583 µs to 2.624 µs. In the containing
region, stock W13 was about 146 µs and stock W2 about 73.8 µs. Reaching 1.03×
therefore required an activation near 1.6 µs; eliminating activation entirely
would yield only about 1.037×.

The bounded CUDA fallback reused the audited stock kernel body and changed
only its launch grid from the padded `1024 * topk = 8192` CTAs to the
host-known `M * topk = 128/256` routed CTAs. It measured 2.527 µs in the same
ordinary profiler, only 0.097 µs faster than Triton. This closed the fallback
question without introducing a second quantizer or a layout adapter.

## Collection

- GPU: NVIDIA B200, SM100
- Nsight Compute: 2026.1.1
- stock report kernel grid: 8192 blocks × 256 threads
- Triton `row2048_w8` grid: 128 blocks × 256 threads
- full reports: `reports/full_{stock,triton}_m16.ncu-rep`
- source reports: `reports/source_{stock,triton}_m16.ncu-rep`
- analyzer output: `analysis/metrics_key.json`

Every collection command ran through
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh` with Task-25-local
Triton, TVM-FFI, Torch extension, DeepGEMM, and SGLang caches.

## Evidence

Nsight Compute replay overhead changes absolute duration, so the ordinary
same-process profiler is authoritative for latency. NCU is used here for the
bottleneck diagnosis:

| Metric | Stock | Triton row2048_w8 |
| --- | ---: | ---: |
| NCU duration | 9.920 µs | 6.016 µs |
| grid | 8192 | 128 |
| waves/SM | 6.919 | 0.108 |
| registers/thread | 30 | 30 |
| local/stack bytes | 0 / 0 | 0 / 0 |
| achieved occupancy | 71.62% | 13.62% |
| DRAM bytes read | 1,054,720 | 1,056,000 |
| DRAM read peak | 1.39% | 2.31% |
| global-load sectors/request | 6.4 | 12.0 |
| shared instructions | 255,104 | 3,456 |
| long-scoreboard cycles/issue | 0.356 | 5.612 |
| short-scoreboard cycles/issue | 6.821 | 1.362 |

The stock kernel wastes work scanning the device-resident expert counts in
thousands of invalid CTAs and is dominated by shared-memory/short-scoreboard
pressure. The Triton candidate removes that waste, but the resulting grid is
smaller than the 148-SM device. Only 0.20 warps per scheduler were eligible
per cycle, and long-scoreboard stalls accounted for about 42% of the issue
interval. With only 2.31% of peak DRAM bandwidth, this is small-grid memory
latency rather than a bandwidth ceiling.

Source sampling placed Triton's main long-scoreboard samples on the gate and
up loads (`swiglu_quant.py` lines 88–89) and Triton's reduction helper. The
emitted row kernel uses 128-bit gate/up loads, 64-bit FP8 stores, shuffle
reductions, 30 registers, 1024 static shared bytes, and no local spills. The
generated portfolio, CUDA/stock cubins, resource reports, compressed SASS, and
hashes are retained under `generated/`.

## Decision

Build exactly one CUDA fallback that preserves the stock vectorized
load/reduction/packed-store body and launches only live routed CTAs. Do not
search additional vector widths or reduction trees: the measured 0.097 µs
gain is already too small to change the containing-region conclusion.
