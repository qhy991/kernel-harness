# CONTINUE — q_b_decode DeepGEMM fork strictly >35% HBM

## Status: TARGET MET ✓ (2026-07-19)

Strictly >35% HBM on both frozen decode shapes via ONE new DeepGEMM source
mechanism — device-fused UE8M0 scale pack (`fp8_gemm_nt_fused`, warp-2 producer).

Three idle-GPU CUPTI cold-L2 gates, medians:
- M16: 11.87 µs = 35.93% HBM  (ceiling <12.185966 µs)
- M32: 12.11 µs = 35.80% HBM  (ceiling <12.385280 µs)

Fork commit `4c2c22f47a80edaf75fc4f208435fe418716ff82`. Overlay + JIT cache
partitioned under `overlays/4c2c22f...`. Dual smoke PASS, `calc_diff=0`,
speedup vs stock 2.87×. Stock `deep_gemm` untouched. See `docs/results.md`.

## If continuing (stretch 40% / robustness)

- 40% stretch (M16 <10.66 µs) is out of reach: `gemm_only` alone is ~11.9 µs
  (~35.9%), so no pack change gets there — would need to raise the GEMM's own
  weight-stream BW (NCU: latency/overhead-bound at ~25% of DRAM peak, some
  headroom, but M=16 is per-K-block-overhead dominated). Explore-only.
- To harden margins: the fused SFA path reads x_scale from global per K-group;
  a one-time prologue prefetch into smem could shave a little more.

## Reproduce / re-gate
1. `build_overlay.sh` (fork HEAD = 4c2c22f) → overlay + jit_cache.
2. Dual smoke: `llm/scripts/deepgemm_glm52/smoke_dual.py`.
3. `./run_gates.sh <idle_gpu>` → three gates, HBM% per shape.

Do not overwrite Harness stock deep_gemm. Read docs/results.md.
