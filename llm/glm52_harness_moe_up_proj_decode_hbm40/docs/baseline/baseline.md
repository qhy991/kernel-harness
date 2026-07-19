# Baseline Evidence (AC-1)

## Seed integrity

- Seed file: `/home/qinhaiyan/Kernel-Harness/testbench/tasks/glm52/moe_up_proj_decode/candidate.py`
- sha256 = `2259efd15195f82c9a75e2e66a94c781691342b07a1c4c13c6fc26435ae41822`
- **Matches** the pinned seed hash in `docs/prior_knowledge.md`. ✓

## Environment

- Harness git_sha `7d79e5e`, branch `main`. GPU: NVIDIA B200 (cap 10.0), 191.5 GB.
- torch 2.11.0+cu130, deep_gemm 0.1.4, CUDA 13.0.
- Ran on idle **GPU 3** (`CUDA_VISIBLE_DEVICES=3`; 0% util at start). GPUs 1,2 busy.
- Protocol: CUPTI cold-L2 device-kernel median, warmup=3, repeat=10, iterations=30.

## Three idle baseline sweeps (reference = `deep_gemm.fp8_m_grouped_gemm_nt_masked`, f32 scales)

| run | shape | ref_us | cand_us | ref HBM% | calc_diff | ref stable |
|----:|-------|-------:|--------:|---------:|----------:|:----------:|
| 1 | M16 | 47.215 | 47.336 | 27.010 | 0.0 | yes |
| 1 | M32 | 47.608 | 47.464 | 27.138 | 0.0 | yes* |
| 2 | M16 | 47.209 | 47.184 | 27.014 | 0.0 | yes |
| 2 | M32 | 47.368 | 47.306 | 27.275 | 0.0 | yes |
| 3 | M16 | 47.072 | 47.208 | 27.092 | 0.0 | yes |
| 3 | M32 | 47.319 | 47.200 | 27.304 | 0.0 | yes* |

`*` M32 candidate-vs-reference sample flagged `timing_unstable` in runs 1 & 3 (reference-vs-reference noise); the reference median itself is stable (47.319–47.608us across all three).

## Baseline medians (reference)

- **M16: 47.209 us median (27.01% HBM)** — range 47.072–47.215.
- **M32: 47.368 us median (27.28% HBM)** — range 47.319–47.608.

Consistent with `docs/prior_knowledge.md` (47.217 / 47.360 us; 27.01% / 27.28%).

## Gap to target (HBM >= 40%)

| shape | baseline us | limit us (40%) | speedup needed |
|-------|------------:|---------------:|---------------:|
| M16 | 47.209 | 31.882240 | **1.481x** |
| M32 | 47.368 | 32.299520 | **1.466x** |

Same-family `moe_down` reached ~41% via the exact fused per-call UE8M0 pack +
`disable_ue8m0_cast=True`; this is the primary path (AC-3).

## Frozen problem facts (verified from glm52_ops.py)

- Reference (moe branch): `deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8,x_scale),(w_fp8,w_scale), out, masked_m, expected_m)`. moe path does NOT apply `get_mn_major_tma_aligned_tensor` to x_scale (unlike the plain gemm path).
- Shapes (both M): x_fp8 (8,128,6144) fp8e4m3, x_scale (8,128,48) f32; w_fp8 (8,2048,6144) fp8e4m3, w_scale (8,16,48) f32; out (8,128,2048) bf16; masked_m (8,) int32; expected_m=128.
- masked_m (seed 0): M16 `[14,27,11,19,16,16,11,14]` (sum 128); M32 `[36,39,29,31,33,31,27,30]` (sum 256).
- Scales are already UE8M0-valued f32 (powers of two; built with `use_ue8m0=True`). Candidate must NOT re-quantize/re-seed/rebuild tensors.
- Byte model: M16 102,023,168; M32 103,358,464 (weight w_fp8 100.66 MB dominates, constant across M). limit = bytes/(0.40*8e12).
- Timing span captures ALL device kernels launched inside run() start-to-end (a scale-pack kernel is fully counted; host gaps between kernels count too) → fuse the pack to a single launch.
- Correctness: compares only masked_m valid rows per expert; calc_diff <= 5e-6; out NaN-poisoned before run() and again before timing; post-timing recheck on fresh inputs.
