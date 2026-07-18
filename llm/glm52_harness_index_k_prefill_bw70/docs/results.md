# Results — glm52 index_k_prefill 70% HBM campaign

**Status after Round 0: PARTIAL WIN / IN PROGRESS — not yet TARGET MET.**

- Target: every workload label (M∈{1024,2048,4096}) at **≥70% HBM (≤77.29µs)** per-label
  median across three authoritative gate runs. All labels are the same physical GEMM
  (S=65536, N=128, K=6144); 432,799,936 HBM bytes; 8.0 TB/s peak.
- Best correct candidate (`candidate/candidate.py`, gate exit 0, 3 wins, calc_diff=0
  pre+post on every label): **~93.05µs / ~58.0% HBM** on all labels.
- Gap to target: ~93µs → ≤77.29µs (need ~16µs more; ~1.20x remaining).

## Progress table (single-run gate, GPU 2, CUPTI cold-L2)

| Candidate | M=1024 | M=2048 | M=4096 | HBM% | correctness | gate |
|---|---:|---:|---:|---:|---|---|
| Baseline (reference call) | 99.86 | 100.37 | 100.10 | ~54.0% | PASS (0.0) | exit 1 |
| `compiled_dims="nk"` | 98.78 | 99.11 | 98.93 | ~54.7% | PASS (0.0) | exit 0 |
| `compiled_dims="mnk"` | 98.75 | 99.03 | 98.80 | ~54.7% | PASS (0.0) | exit 0 |
| `mnk`+`pdl` | 97.58 | 97.84 | 97.50 | ~55.4% | PASS (0.0) | exit 0 |
| **`mnk`+`pdl`+scale-prepack (BEST)** | **93.06** | **93.50** | **93.05** | **~58.0%** | **PASS (0.0)** | **exit 0** |

## Root cause (NCU-backed)

The GEMM kernel itself already runs at **~74% HBM (73.2µs)** — above target. DeepGEMM's
per-call f32→ue8m0 scale transform (5 kernels, ~29µs) inflates the timed device-kernel
span (which counts all kernels in `run()`) and pulls total HBM% down to ~55%. Pre-packing
the scales with DeepGEMM's own layout helper (`disable_ue8m0_cast=True`) removed the
torch gather/index kernels and cut scale-prep to ~20µs → ~58% HBM. See
`docs/run_log.md` and `docs/ncu/{mnk_pdl_M1024,prepack_M1024}.ncu-rep`,
`docs/ncu/task7_codex_analysis.md`.

## Path to target (next round)

The visible scale-prep budget to reach ≤77.29µs is only **~4.07µs** (target − GEMM).
The x_scale pack currently runs at 16% DRAM (~10µs for 12.58MB; bandwidth floor ~1.6µs)
and the w-side is ~10µs of overhead on trivial data. A **per-call fused ue8m0 pack
kernel** (Triton/CUDA) that reproduces DeepGEMM's exact mn-major TMA-aligned packed
layout in ≈2-3µs, then `fp8_gemm_nt(..., disable_ue8m0_cast=True)`, is the identified
path. Margin is thin (~76 vs 77.29µs).

**Named no-go bound:** `T_total ≥ T_gemm(≈73µs) + T_scale_pack`. If no legal per-call
scale pack brings visible scale-prep ≤4.07µs, the candidate cannot reach ≤77.29µs under
the frozen harness; the best correct candidate (~93µs / 58%) is preserved either way.

## Rule compliance
- Correctness: all layers pass, calc_diff=0 pre+post on every label.
- Stateless: no caching / persisted operands / input mutation; scale pre-pack is per-call
  and lossless (reproduces DeepGEMM's own f32→ue8m0 cast; calc_diff=0).
- No fake M dispatch: `compiled_dims="mnk"` bakes the genuinely-constant physical
  (65536,128,6144); all labels run the identical kernel.
- Harness tree untouched (index_k_prefill/candidate.py CLEAN); measured only on GPU 2;
  NCU evidence captured before any custom kernel; GPU clocks not locked (DEC-3).

## Three-run authoritative confirmation
NOT yet performed (deferred until a candidate meets the target on a single run). Required
by AC-2/AC-3 before declaring TARGET MET.
