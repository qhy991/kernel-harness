# NCU Evidence — DeepGEMM Masked FP8 Grouped GEMM (Round 0)

Profiler: Nsight Compute 2026.1.1, NVIDIA B200 (SM100/CC 10.0), GPU 1 (idle-checked
before each capture). Kernel: `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` (the masked
grouped GEMM body), profiled in isolation under the same per-shape lossless knobs the
candidate uses. Reports: `docs/ncu/ncu_capture.log` (focused metrics, all 3 shapes) and the `--set full`
M=1024 report — committed as the text export `docs/ncu/masked_gemm_m1024_full_details.txt` (the source
`masked_gemm_m1024_full.ncu-rep` binary is kept locally only, repo-gitignored `*.ncu-rep`).

## Per-shape metrics (focused capture)

| Metric | M=1024 | M=2048 | M=4096 | reading |
|---|---|---|---|---|
| sm__pipe_tensor_cycles_active (% elapsed) | 66.4% | 72.2% | 75.1% | tensor-pipe duty cycle — the dominant limiter |
| sm__pipe_tensor_cycles_active (% active) | 71.8% | 75.9% | 77.6% | " |
| sm__throughput SOL (% elapsed) | 70.9% | 76.6% | 79.9% | overall SM SOL, tensor-dominated |
| dram__throughput | 32.5% | 27.2% | 23.1% | memory is NOT the bottleneck (compute-bound) |
| lts__throughput (L2) | 63.4% | 69.4% | 68.2% | moderate; not binding |
| l1tex__throughput | 54.4% | 57.5% | 58.8% | moderate; not binding |
| launch grid_size / waves_per_SM / occ-limit | 148 / 1 / 1 block | 148 / 1 / 1 | 148 / 1 / 1 | persistent kernel, 1 CTA/SM, smem-limited |
| sm__warps_active (% peak) | 12.5% | 12.5% | 12.5% | low occupancy BY DESIGN (warp-specialized tcgen05) |

### Warp-issue stall breakdown (inst per issue-active; higher = more limiting)

| Stall reason | M=1024 | M=2048 | M=4096 | meaning |
|---|---|---|---|---|
| long_scoreboard | 5.76 | 5.32 | 5.13 | waiting on TMA/global loads landing in smem |
| barrier | 5.00 | 5.17 | 5.31 | mbarrier / named-barrier producer-consumer sync |
| wait | 1.38 | 1.29 | 1.26 | fixed instruction latency |
| short_scoreboard | 0.78 | 0.76 | 0.75 | shared-memory / MIO latency |
| math_pipe_throttle | 0.02 | 0.02 | 0.02 | ~0: the math/tensor pipe is NOT the issue-limiter |

## Full-set section (M=1024)

- Compute (SM) Throughput 71.26% (the section-level bottleneck); Memory 62.57%; DRAM 32.04%.
- Duration 77.60 us (warm, isolated GEMM) vs 94-95 us harness full cold-L2 call.
- Achieved Occupancy 12.51% (8.01 warps/SM), theoretically limited by shared memory
  (1 CTA/SM at ~209 KB) — the warp-specialized tcgen05 design, not a defect.
- Registers/thread 36; Issue Slots Busy 12.20% (low scalar IPC is expected — UMMA does
  the work asynchronously, not via scalar issue).
- NCU's own diagnostic text: "The pipeline is well-utilized, but might become a bottleneck
  if more work is added ... the overall pipeline utilization appears to be caused by
  high-latency operations."

## Interpretation (limiter identification)

1. **Compute-side, tcgen05/TMA pipeline-latency limited (not DRAM-bound).** DRAM 23-32% and L2/L1
   moderate rule out a memory-bandwidth bottleneck. The tensor pipe is active 66-75% of elapsed
   cycles, but this is not "tensor-pipe-bound" in the classic sense (math_pipe_throttle ~0.02 means
   the tensor pipe is never the issue-limiter). The precise diagnosis is tcgen05/TMA
   pipeline-latency limited with intrinsic producer-consumer synchronization idle — compute-side
   rather than bandwidth-bound.
2. **The residual idle is intrinsic pipeline latency, not a fixable hotspot.** The two dominant
   stalls are long_scoreboard (TMA load latency) and barrier (producer-consumer pipeline sync).
   math_pipe_throttle ~0 means the tensor pipe is never the issue-limiter — the math warps are
   *waiting* for data/sync, which is the fundamental cost of hiding K=2048 TMA latency behind an
   8-stage pipeline. The pipeline is already smem-maxed at 1 CTA/SM (209 KB of the 227 KB SM100
   budget, 8 stages), so pipeline depth cannot be increased.
3. **The duty cycle rises monotonically with M (66% -> 72% -> 75%) for the identical kernel.**
   This is the signature of pipeline fill/drain amortization: more output tiles per SM (24 -> 45
   -> 86 scheduler iterations) better amortize the fixed per-tile prologue/epilogue. It is not a
   code defect that a custom kernel could remove; it is the geometry of K=2048 at BLOCK_K=128
   (only 16 K-steps).

## Bearing on the hard 65% target

- Arithmetic ceiling (separate evidence, `recipe_analysis.md` + Codex): removing 100% of the
  recoverable scheduling waste (partial-tail tile rounding 6.25/3.91/1.56% + tail ~2/2/0.1%) caps
  MFU at ~51% / ~58% / ~58% — every shape still below 65%.
- NCU adds the second half: the *kernel body* is tensor-pipe-bound at 66-75% active with the
  idle dominated by irreducible TMA/sync latency on a smem/stage-maxed pipeline. There is no
  dominant fixable stall class for a targeted custom edit to remove.
- A custom CUDA/CuTe kernel would inherit the identical B200 constraints (227 KB smem/SM, TMA
  latency, K=2048 pipeline depth, per-block FP8 dequant, bf16 epilogue) that bound DeepGEMM's
  hand-tuned body. The sibling knob sweep (<=1.01x) and the o_proj_prefill compute-bound NO-GO
  precedent both point the same way.

**Conclusion:** NCU shows no recoverable headroom sufficient to close the 1.12-1.34x gap to 65%.
Per DEC-2 (escalate only where NCU shows recoverable headroom), a custom-kernel escalation is NOT
justified. The evidence-backed outcome is a NO-GO on the hard 65% MFU target, with the genuine,
correct, stateless PARTIAL WIN (exit-0 harness win via lossless per-shape knobs) preserved as the
best correct candidate.
