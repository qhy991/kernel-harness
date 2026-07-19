# Floors + NCU evidence (AC-4)

## Per-kernel NCU decomposition (NVTX-scoped single post-warmup call, idle GPU 2)

NCU durations are isolated/replayed (serialized, no cross-kernel overlap, possibly
reduced clocks) — use them for **traffic and SoL ratios**, not as the gate span. The
authoritative e2e span is the CUPTI gate (M16 ~30.95 us / M32 ~30.97 us median, below).
Metric set + NVTX method reproduced from the same-family `moe_up` campaign.

| shape | kernel | NCU dur | DRAM rd | DRAM wr | mem SoL% | sm SoL% | occ% | grid | waves |
|-------|--------|--------:|--------:|--------:|---------:|--------:|-----:|-----:|------:|
| M16 | `fused_pack_grouped_kernel` | 5.50 us | 225.5 KB | 0 | 4.45 | 6.94 | 54.8 | 1632 | 0.69 |
| M16 | `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` | 26.21 us | 107.82 MB | 3.86 MB | 55.65 | 25.14 | 12.4 | 148 | 1.0 |
| M32 | `fused_pack_grouped_kernel` | 5.63 us | 225.5 KB | 0 | 4.34 | 6.79 | 53.7 | 1632 | 0.69 |
| M32 | `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` | 26.02 us | 107.82 MB | 3.49 MB | 55.92 | 24.57 | 12.4 | 148 | 1.0 |

Raw: `docs/ncu/ncu_m{16,32}.csv` (driver `docs/ncu/ncu_driver.py`).

## Interpretation

1. **The packed fast kernel is active.** The GEMM is `sm100_fp8_fp4_gemm_1d1d_impl`
   — DeepGEMM's Blackwell packed-UE8M0 kernel, reached via `disable_ue8m0_cast=True`
   on pre-packed int32 scales. This is the SGLang production kernel, not the slow
   f32-scale reference path. (`is_reference_fallback: false` in every gate JSON.)
2. **Pack is negligible.** 225 KB DRAM read, 4.4% mem SoL, launch/occupancy-bound
   (0.69 waves, 1632 tiny 128-thread blocks). Its real contribution to the back-to-back
   span is ~1-2 us. Fusing to one launch (done) is the right call; there is no material
   floor to recover in the pack. (NCU's isolated 5.5 us overstates it — launch latency
   with no following kernel to hide behind.)
3. **GEMM streams the weight once.** DRAM read 107.82 MB on both shapes == the ~100.66 MB
   `w_fp8` + activations (x_fp8 ~6.3 MB) + packed scales. Confirms weight-streaming and
   memory-bound (mem SoL 56% >> sm SoL 25%). AI far below the ridge (562.5) — roofline
   memory-bound, matching the byte model.
4. **GEMM is not at the HBM roofline.** mem SoL ~56% (not ~90-100%), occupancy 12.4%,
   exactly 1 wave over 148 SMs (grid == num_sms). That residual is the same headroom the
   `moe_up` knob cross-product probed: of the public DeepGEMM launch knobs
   (num_sms / tc_util / compiled_dims / pdl), only **PDL** had a material, robust effect,
   and it is already applied (save/restore) in the candidate. Both shapes clear 40%
   comfortably with PDL alone, so no isolated-DeepGEMM source fork (AC-5) is warranted.

## e2e floor (authoritative CUPTI gate span)

- Reference (f32 scale path): M16 46.66 us / 27.33% HBM; M32 46.60 us / 27.72% HBM.
- Candidate (packed path + PDL): M16 ~30.95 us / ~41.2% HBM; M32 ~30.97 us / ~41.7% HBM.
- Packed-path speedup ~1.51x; both medians clear the 40% inclusive limits
  (31.882240 / 32.299520 us). See `docs/attempts/final_gate_{1,2,3}.json`.

## Bytes / roofline (from glm52_ops cost model, verified)

- bytes_hbm: M16 102,023,168; M32 103,358,464. HBM peak 8.0e12 B/s.
- 40% limit latency = bytes/(0.40*8e12): M16 31.882240 us, M32 32.299520 us.
- Weight term (100.66 MB) dominates and is constant across M.

## Note on the crude CUDA-event floor probe

`docs/floors/measure_floors.py` (CUDA-event, self-flushed L2) is retained for
provenance but is **not** authoritative: its per-call event window captures launch
latency and the 256 MB L2-flush tail, inflating the pack to ~7.8 us and the M32 e2e to
~65 us. NCU (per-kernel, above) and the CUPTI harness (e2e span) are the trusted
measurements; the event probe is noted only to explain the discrepancy.
