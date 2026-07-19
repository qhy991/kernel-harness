# Prior Knowledge — q_b decode >25% HBM campaign

## Baseline

Measured 2026-07-19 on idle NVIDIA B200 GPU 2 with Kernel-Harness commit
`7d79e5e`. The q_b task and harness module were clean; the repository had
unrelated pre-existing changes. Default candidate SHA-256:
`69b7b27d055cf10e384176543e3e106465fc303b09511ac3a9cf17bc45125524`.

| M | candidate us | reference us | HBM utilization | correctness |
|---:|---:|---:|---:|---|
| 16 | 34.216 | 34.121 | 12.47% | PASS, calc_diff 0 |
| 32 | 35.449 | 35.264 | 12.23% | PASS, calc_diff 0 |

The default candidate is the reference `deep_gemm.fp8_gemm_nt` float32-scale
path, so it produces no Harness WIN.

## Target conversion

Kernel-Harness uses 8.0 TB/s B200 HBM peak:

- M16: 34,120,704 B / (0.25 × 8 TB/s) = 17.060352 us.
- M32: 34,678,784 B / (0.25 × 8 TB/s) = 17.339392 us.

Because the requested target is strictly greater than 25%, accepted medians
must be strictly below these values.

## Mechanism hints from completed decode campaigns

- The frozen f32 block scales are power-of-two/UE8M0-compatible; exact packing
  into DeepGEMM's TMA-aligned int32 layout can avoid its slower generic
  float32-scale transform path.
- A fused per-call x/w scale-pack plus packed DeepGEMM produced large
  reference-relative decode wins for related GLM-5.2 projections.
- Small scale-pack kernels can hit a ~2–3 us launch/latency floor on B200
  (`BL-20260719-single-kernel-span-floor`). Measure the prepacked GEMM floor
  and pack budget before investing in a custom pack rewrite.
- Do not hand-roll the main FP8 GEMM by default
  (`BL-20260718-dont-handroll-fp8-gemm`) unless NCU names recoverable GEMM
  headroom after the pack path is exhausted.
- Public DeepGEMM knobs can matter, but must be swept as combinations and all
  global state must be restored before the Harness times its reference.
