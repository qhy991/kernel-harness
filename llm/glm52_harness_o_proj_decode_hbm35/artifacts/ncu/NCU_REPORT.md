# NCU Bottleneck Report — GLM-5.2 o_proj decode 35% HBM campaign

Nsight Compute 2026.1.1, B200 GPU id 1, `--profile-from-start off` scoped to one
steady-state `run()` after 30 warmups. **NCU perturbs timing** (isolated kernel replay with
cache flush between passes), so absolute durations here are NOT the authoritative latency —
the authoritative numbers are the CUPTI cold-L2 medians in `docs/results.md`. NCU is used
here only to **classify the bottleneck** (the DRAM% : SM% ratio and the kernel inventory).

Raw per-kernel dumps: `artifacts/ncu/{winner,seed}_M{16,32}.txt`.

## Winner (Direction A: fused packed-UE8M0 repack + `fp8_gemm_nt(compiled_dims='nk')`)

| Shape | Kernel | dur (NCU) | DRAM % peak | SM % peak | occ % | DRAM bytes |
|---|---|--:|--:|--:|--:|--:|
| M=16 | `fused_pack_kernel` (repack) | 5.3us* | 0.09% | 7.0% | 53.5% | 36.9 KB |
| M=16 | `sm100_fp8_fp4_gemm_1d1d_impl` | 26.2us* | **51.97%** | 14.5% | 12.3% | 104.4 MB |
| M=32 | `fused_pack_kernel` (repack) | 5.0us* | 0.12% | 7.3% | 53.7% | ~37 KB |
| M=32 | `sm100_fp8_fp4_gemm_1d1d_impl` | 26.3us* | **52.03%** | 29.0% | 12.4% | ~104 MB |

*NCU-isolated durations, inflated vs CUPTI — see caveat above.

**Classification: DRAM-bandwidth-bound weight stream.** The GEMM kernel runs DRAM at ~52% of
peak sustained while SM/compute sits at 14-29% — the machine is waiting on HBM, exactly as
the roofline predicts (AI≈32 ≪ ridge 562). The repack kernel moves only ~37 KB (0.09% DRAM)
— it is *not* a bandwidth cost; its only real cost in the live pipeline is host launch, which
the single-fused-launch design already minimizes (the CUPTI full-pipeline overhead over the
GEMM is ~2-2.5us). The named floor for this direction is therefore **HBM read bandwidth**:
the DeepGEMM SM100 kernel already extracts ~52% of peak DRAM throughput during its active
window; the ideal read-once byte model over the full CUPTI latency yields the campaign's
~38% bw_util.

## Seed (baseline) — why it misses

| Shape | Kernels (in launch order) | dur (NCU) | DRAM % | SM % | Note |
|---|---|--:|--:|--:|---|
| M=16 | `_float_scale_fp8_gemm_splitk` | 38.4us* | 35.4% | 32.4% | split-K main kernel, only 35% DRAM |
| M=16 | `_reduce_splitk` | 4.7us* | 2.2% | 0.3% | **partial round-trip**: reads fp32 partials, writes bf16 — ~0 useful DRAM, pure overhead |
| M=32 | 5× small transform kernels | 6.9/4.2/6.1/7.9/8.6us* | ≈0-5% | ≈0-5% | reference path's **internal float32→UE8M0 scale cast**, near-zero DRAM |
| M=32 | main `fp8` GEMM | 31.6us* | 43.4% | 28.1% | reference GEMM, 43% DRAM |

**Seed bottleneck, per shape:**
- **M=16 (Triton split-K):** the main kernel reaches only 35% DRAM utilization, and the
  design adds a second `_reduce_splitk` kernel that reads float32 partials and re-writes bf16
  — device traffic the ideal byte model does not count, plus a second launch. This is the
  "split-K partial round-trip" cost the plan named.
- **M=32 (reference fallback):** DeepGEMM's float32-scale path launches ~5 small kernels to
  transform the float32 scales into UE8M0 internally *every call* (near-zero DRAM, pure
  latency) before a main GEMM that itself only reaches 43% DRAM. Direction A removes exactly
  this by pre-packing the scales in one fused kernel and handing the GEMM packed int32 scales.

## Direction ranking implication
The winner already extracts ~52% of peak DRAM in the GEMM and is DRAM-bound with compute
idle — the remaining gap to the 8.0 TB/s roofline would require a custom SM100 weight-stream
kernel (Direction C) with higher sustained DRAM efficiency. That is **not** pursued: the
target (≥35% HBM) is met on both shapes with 2.4-3.1us margin, so escalation is unjustified.
