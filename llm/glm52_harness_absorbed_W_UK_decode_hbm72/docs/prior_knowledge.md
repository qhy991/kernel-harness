# Prior Knowledge — absorbed_W_UK decode >72% HBM

## Baseline and target

Measured 2026-07-19 on idle NVIDIA B200 GPU 3, Kernel-Harness `7d79e5e`.
The task/harness files were clean; unrelated repository changes pre-existed.
Seed SHA-256:
`149bffbf5fb0aa2fd04465de9b2c05f88b16a82678952585c245e27775b3fd2d`.

| M | candidate us | reference us | HBM utilization | correctness |
|---:|---:|---:|---:|---|
| 16 | 4.936 | 4.936 | 19.09% | PASS, calc_diff 0 |
| 32 | 5.168 | 5.160 | 21.24% | PASS, calc_diff 0 |

At 8.0 TB/s, strict 72% requires:

- M16: 7,536,640 B / (0.72 × 8 TB/s) = 1.308444444 us.
- M32: 8,781,824 B / (0.72 × 8 TB/s) = 1.524622222 us.

These ceilings are below the ~2 us CUPTI cold-L2 single-kernel duration measured
by completed B200 decode campaigns. This is a strong prior, not yet proof for
this task; reproduce it with the same protocol and GPU.

## KernelWiki evidence

- `sources/prs/vllm/PR-27284.md` reports swap-AB optimization for SM100 FP8
  CUTLASS GEMM specifically for M<=64. This task has M=16/32, so inspect it if
  the floor leaves headroom.
- `sources/prs/vllm/PR-19566.md` records further SM100 FP8 CUTLASS tuning.
- `sources/prs/sglang/PR-3056.md` documents SGLang's native FP8 BMM integration.
- `sources/prs/flashinfer/PR-1397.md` adds a CUTLASS FP8 BMM backend, providing
  another implementation/configuration family to compare.

Treat source-reported improvements as mechanism hints only. Final claims require
this task's frozen shapes, correctness contract, and authoritative timer.
