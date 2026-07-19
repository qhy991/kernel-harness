# Floors + NCU evidence (AC-4)

## Per-kernel NCU decomposition (NVTX-scoped single call, GPU 0)

NCU durations are isolated/replayed (serialized, no cross-kernel overlap, possibly
reduced clocks) — use them for **traffic and SoL ratios**, not as the gate span. The
authoritative e2e span is the CUPTI gate (M16 31.47us / M32 31.52us median).

| shape | kernel | NCU dur | DRAM rd | DRAM wr | mem SoL% | sm SoL% | occ% | grid | waves |
|-------|--------|--------:|--------:|--------:|---------:|--------:|-----:|-----:|------:|
| M16 | fused_pack_grouped_kernel | 5.25us | 227 KB | 322 KB | 4.62 | 7.30 | 54.5 | 1632 | 0.69 |
| M16 | deep_gemm sm100_fp8_fp4_gemm_1d1d | 28.03us | 107.82 MB | 13.01 MB | 56.33 | 19.83 | 12.4 | 148 | 1.0 |
| M32 | fused_pack_grouped_kernel | 5.09us | 228 KB | 347 KB | 4.59 | 7.18 | 53.6 | 1632 | 0.69 |
| M32 | deep_gemm sm100_fp8_fp4_gemm_1d1d | 32.16us | 107.84 MB | 45.33 MB | 62.19 | 23.98 | 12.4 | 148 | 1.0 |

## Interpretation

1. **Pack is negligible.** 549 KB total traffic, 4.6% mem SoL, launch/occupancy-bound
   (0.69 waves, 1632 tiny 128-thread blocks). Its real contribution to the back-to-back
   span is ~1-2us. Fusing to one launch (done) is the right call; there is no material
   floor to recover in the pack. (NCU isolated 5.25us overstates it due to launch
   latency with no following kernel to hide behind.)
2. **GEMM streams the weight once.** DRAM read ~107.8 MB on both shapes == the ~100.66 MB
   `w_fp8` + activations + scales. Confirms weight-streaming, memory-bound (mem SoL
   56-62% >> sm SoL 20-24%). AI is far below the ridge (roofline memory-bound), matching
   the byte model.
3. **GEMM is NOT at the HBM roofline.** mem SoL 56-62% (not ~90-100%). Occupancy is only
   12.4% and the launch is exactly 1 wave over 148 SMs (grid==num_sms). This is the
   headroom: the masked grouped kernel leaves memory throughput on the table, so DeepGEMM
   public launch knobs (num_sms / tc_util / pdl / compiled_dims) are a justified,
   NCU-gated tuning mechanism (AC-5) to widen the thin M16 margin.

## e2e floor (authoritative CUPTI gate span, 3-gate median)

- M16: 31.471 us (40.52% HBM). Pack ~1-2us + GEMM ~29-30us (back-to-back).
- M32: 31.520 us (40.99% HBM).
- Reference (f32 scale path): M16 47.209us / M32 47.368us.
- Packed path speedup ~1.50x; both medians clear the 40% inclusive limits.

## Bytes / roofline (from glm52_ops cost model, verified)

- bytes_hbm: M16 102,023,168; M32 103,358,464. HBM peak 8.0e12 B/s.
- 40% limit latency = bytes/(0.40*8e12): M16 31.882240us, M32 32.299520us.
- Weight term (100.66 MB) dominates and is constant across M.
