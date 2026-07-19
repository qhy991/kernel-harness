# Run Log — index_q_upproj_decode >15% HBM

All measurements on **NVIDIA B200 GPU 0** (`CUDA_VISIBLE_DEVICES=0`), idle
(0 MiB / 0% at run time), venv `/home/qinhaiyan/Kernel-Harness/.venv`
(torch 2.11.0+cu130, triton 3.6.0, deep_gemm present). Timing = harness CUPTI
cold-L2 device-kernel median. Seed SHA (frozen):
`11edbebb6641d8abfc776785ba52dba68aef0f9d67b81f8db7dc5cf774fd2ff6`.

Strict ceilings (equality misses): M16 `<7.129600 us`, M32 `<7.266987 us`.

## Round 0

### R0.1 — Baseline (AC-1)
Reference seed (`deep_gemm.fp8_gemm_nt`, f32 block scales) via
`evaluate_task.py --repeat 10`:

| M | ref us | HBM % | timing_spread |
|---|--------|-------|---------------|
| 16 | 25.38 | 4.21% | 1.010 |
| 32 | 26.20 | 4.16% | 1.004 |

Stable (spread << 1.25). The earlier prompt.md probe (27.9/25.7us, 3.1–5.7x
spread) was measurement noise on a contended GPU; GPU0 idle is clean. Baseline
confirmed again on every subsequent candidate run (harness times the reference
alongside the candidate): ref stayed 25–27us / ~4.1%.

### R0.2 — Fused split-K Triton, first correct compile (AC-2, AC-3)
`candidate/candidate.py`: transferred the `index_k_proj_decode` mechanism
(single launch, FP32 partials, last-CTA reduction, reused semaphore) generalized
to N=4096 with **N-tiling** and a **per-N-tile** semaphore vector. First bug: a
module global `_GROUP` referenced inside the `@triton.jit` body — Triton forbids
non-constexpr globals; replaced with a literal. Then correct:
repeat=1 probe → M16 10.03us/10.66% (3.4x), M32 11.38us/9.58% (5.3x),
calc_diff ~1e-10.

### R0.3 — Tuning sweep (AC-3, task4)
`scripts/sweep.py` (same CUPTI primitive as the gate). Findings:
- **num_stages barely matters** (2/3/4 ~equal): K-loop is short.
- **SPLIT_K is the main lever**, but it trades occupancy against FP32-partial
  traffic. SPLIT_K=1 is *worst* (~5%/20us): the serial K-loop's dependent
  accumulation starves memory-level parallelism. Split-K helps by breaking that
  dependency chain, not only by adding CTAs.
- **num_warps=4** beats 8 for M=32; **8** slightly better for M=16.
- Best single config **BLOCK_N=64, SPLIT_K=8** (worst-shape 10.99%); with
  per-shape num_warps (M16→8, M32→4) M16 reaches 13.06%.

### R0.4 — Bottleneck isolation
- B200 has **148 SMs, 132.6 MB L2** → the split-K FP32 partial (≤16 MB) is
  L2-resident, so the reduction is *not* the HBM cost. The cost is the W read.
- `scripts/stream_sol.py` (2D fp8 tiled read, no MMA): floor ~7.4us.
- `scripts/flat_sol.py` (flat 128-bit/int32 read): floor **5.08us = 20.6% peak**.
- ⇒ 15% (7.13us) is reachable; the gap is the **fp8 tiled-access + scale-in-loop
  pattern**, addressable with source-level TMA/async-pipelined 128-bit loads.

### R0.5 — Packed DeepGEMM (AC-4)
`get_mn_major_tma_aligned_packed_ue8m0_tensor` + `fp8_gemm_nt(..,
disable_ue8m0_cast=True)` routes to `fp8_fp4_gemm_nt` and asserts on scale layout
in this build. Not pursued further: the packed path is the same launch/occupancy
-bound kernel family (frozen problem statement: production ≈1.6x over ref ⇒
~6.8% HBM), **already dominated** by the split-K candidate (13.2%/11.2%).

### R0.6 — Authoritative gate on committed candidate
`evaluate_task.py --repeat 10` (persisted):

| M | cand us | HBM % | speedup | sp_cons | calc_diff | verdict |
|---|---------|-------|---------|---------|-----------|---------|
| 16 | 8.12 | 13.17% | 3.18x | 3.09x | 7.6e-10 | WIN |
| 32 | 9.74 | 11.19% | 2.72x | 2.64x | 3.8e-10 | WIN |

Harness gate MET (2 wins, 0 regress). Strict >15% target **not yet met**
(need <7.13 / <7.27us).
