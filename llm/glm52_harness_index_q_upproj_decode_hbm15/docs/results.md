# Results — index_q_upproj_decode >15% HBM

## Contract

`out[M,4096] = x_fp8[M,2048] @ w_fp8[4096,2048].T`, per-token f32 block scales
(`x_scale[M,16]`), per-block weight scales (`w_scale[32,16]`), bf16 output.
Reward is memory-bound `bw_util = bytes_hbm / (latency · 8e12)`, so the strict
>15% target is exactly `latency < bytes_hbm / 1.2e12`:

| M | bytes_hbm | strict ceiling | 18% stretch |
|---|-----------|----------------|-------------|
| 16 | 8,555,520 | `<7.129600 us` | `<5.941333 us` |
| 32 | 8,720,384 | `<7.266987 us` | `<6.055822 us` |

## Headline (Round 0, GPU0, repeat=10 authoritative)

| M | baseline us / % | **candidate us / %** | speedup | target | status |
|---|-----------------|----------------------|---------|--------|--------|
| 16 | 25.4 / 4.14% | **8.12 / 13.17%** | 3.18x | <7.13us | WIN, target NOT met |
| 32 | 26.5 / 4.11% | **9.74 / 11.19%** | 2.72x | <7.27us | WIN, target NOT met |

Correctness: `calc_diff` 7.6e-10 / 3.8e-10 (≤ 5e-6), survives post-timing recheck.
Remaining gap: M16 1.14x, **M32 1.34x** (M32 is the binding shape).

## The kernel (`candidate/candidate.py`)

Single-launch fused split-K FP8 GEMM:
- Grid `(N/BLOCK_N, SPLIT_K)`; each CTA accumulates its K-groups into an FP32
  partial for one N-tile.
- `SPLIT_K>1`: the last sibling to arrive at a **per-N-tile** semaphore reduces
  the FP32 partials, writes bf16, and re-arms the semaphore **in place** — one
  kernel, one reduction, **no per-call memset**.
- `SPLIT_K==1` fast path writes directly (no partial), kept for completeness.
- Committed config: `BLOCK_N=64, SPLIT_K=8, num_stages=3`, `num_warps` per shape
  (M16→8, M32→4). All env-overridable for sweeps.

## Why we are at ~12%, not 15% — the bottleneck

The op only has to stream the 8.39 MB weight once (SOL ≈ 1.05us at 8 TB/s), so
15% (7.13us) is 7× SOL and *should* be easy. It is not, for a specific reason:

| Experiment | time | %peak | takeaway |
|-----------|------|-------|----------|
| flat 128-bit read of W (`flat_sol.py`) | 5.08us | 20.6% | true reachable floor; **< 7.13us target** |
| 2D fp8 tiled read, no MMA (`stream_sol.py`) | ~7.4us | ~14% | tiling+fp8 conversion already costs |
| split-K GEMM M16 (best) | 8.12us | 13.2% | + scale-in-loop / MMA dependency |
| split-K GEMM M32 (best) | 9.74us | 11.2% | + 2× partial (still L2-resident) |

- **B200 L2 = 132.6 MB**, so the split-K FP32 partial (≤16 MB) never leaves L2 —
  the reduction is *not* the HBM cost. The cost is reading W.
- The block-scaled accumulation `acc += dot·(sx·sw)` cannot use Triton's fused
  `tl.dot(a,b,acc)`, which hurts load/compute pipelining and leaves W read at
  ~800–1050 GB/s vs the 1650 GB/s flat-read floor.
- ⇒ Closing the gap needs **source-level control of the W read** (128-bit/TMA
  vectorized loads, async multi-stage pipeline, scale promotion à la deep_gemm
  tcgen05) — exactly the AC-5 task-local CUDA/CuTe path.

## Floors / comparisons

- **Reference** (`deep_gemm.fp8_gemm_nt`, f32 scales): 25–26us, ~4.1% — launch/
  occupancy bound at skinny M.
- **Packed DeepGEMM** (int32 ue8m0): structurally the same kernel family;
  frozen problem statement puts production ≈1.6x over ref ⇒ ~6.8% HBM. The
  `disable_ue8m0_cast=True` entry asserts on scale layout in this build. Either
  way it is **dominated** by the split-K candidate — not a path to 15%.

## Next (Round 1+)

1. NCU the committed candidate (task6) to confirm the W-read stall.
2. Implement one source mechanism (task7): task-local CUDA/CuTe SM100 W-streaming
   GEMM with TMA + async pipeline + FP32 scale promotion; or an isolated
   DeepGEMM-GLM52 fork tuned for M∈{16,32}. Per-shape dispatch already wired.
3. Three authoritative idle gates (AC-6) once both ceilings are cleared; else a
   reviewed no-go (AC-7) with these floors, NCU, and the attempt DAG.
