# Baseline Evidence (AC-1)

## Seed integrity

- Seed file: `/home/qinhaiyan/Kernel-Harness/testbench/tasks/glm52/moe_gate_proj_decode/candidate.py`
- sha256 = `08a8d67477d6beb4a4d0dd164970df1cc6ad9d73cebf7dff9b3aa5e5ee1fa6a8`
- **Matches** the pinned seed hash in `docs/CONTINUE.md` / `docs/refined-plan.md`. ✓

## Environment

- Harness `git_sha 7d79e5e`, branch `main`, dirty. GPU: NVIDIA B200 (cap 10.0), 191.5 GB.
- torch 2.11.0+cu130, deep_gemm 0.1.4, sgl_kernel 0.4.4, CUDA 13.0, python 3.12.13.
- Ran on idle **GPU 2** (`CUDA_VISIBLE_DEVICES=2`; 0% util, 4 MiB used at start).
- Protocol: CUPTI cold-L2 device-kernel median, warmup=3, repeat=10, iterations=30.

## Three idle baseline sweeps (reference = `deep_gemm.fp8_m_grouped_gemm_nt_masked`, f32 scales)

Baseline candidate == the frozen seed (the reference call itself), so `cand ≈ ref`.

| run | shape | ref_us | ref HBM% | calc_diff | timing flag |
|----:|-------|-------:|---------:|----------:|:-----------:|
| 1 | M16 | 46.769 | 27.27 | 0.0 | unstable (2.11x)\* |
| 1 | M32 | 46.840 | 27.58 | 0.0 | stable |
| 2 | M16 | 46.657 | 27.33 | 0.0 | stable |
| 2 | M32 | 46.583 | 27.73 | 0.0 | unstable (1.96x)\* |
| 3 | M16 | 46.608 | 27.36 | 0.0 | unstable (1.60x)\* |
| 3 | M32 | 46.601 | 27.72 | 0.0 | stable |

`*` The `timing_unstable` flag is single-sample cold-L2 noise in the
reference-vs-reference comparison (one occasional slow sample per sweep); it
alternates between shapes across runs and never touches the median. Per AC-1 the
unstable *samples* are discarded — the **reference medians** below are the anchor.

## Baseline medians (reference)

- **M16: 46.657 us median (27.33% HBM)** — range 46.608–46.769 (0.16 us spread).
- **M32: 46.601 us median (27.72% HBM)** — range 46.583–46.840 (0.26 us spread).

Consistent with `docs/prior_knowledge.md` prior (~47 us, ~27% HBM) and with the
same-family `moe_up`/`moe_down` baselines (~47 us / ~27%).

## Gap to target (HBM >= 40%, inclusive)

| shape | baseline us | limit us (40%) | speedup needed |
|-------|------------:|---------------:|---------------:|
| M16 | 46.657 | 31.882240 | **1.463x** |
| M32 | 46.601 | 32.299520 | **1.443x** |

## Frozen problem facts (verified from `glm52_ops.build_inputs`, seed 0)

- Reference (moe branch):
  `deep_gemm.fp8_m_grouped_gemm_nt_masked((x_fp8,x_scale),(w_fp8,w_scale), out, masked_m, expected_m)`.
  The moe path does NOT apply `get_mn_major_tma_aligned_tensor` to x_scale.
- Shapes (both M): `x_fp8 (8,128,6144) fp8e4m3`, `x_scale (8,128,48) f32`;
  `w_fp8 (8,2048,6144) fp8e4m3`, `w_scale (8,16,48) f32`; `out (8,128,2048) bf16`;
  `masked_m (8,) int32`; `expected_m=128`.
- masked_m (seed 0): M16 `[14,27,11,19,16,16,11,14]` (sum 128);
  M32 `[36,39,29,31,33,31,27,30]` (sum 256).
  **Identical to `moe_up`** — the two operators share build_inputs shapes, scales
  and masks, so the `moe_up` winner ports with zero shape changes.
- Scales are already UE8M0-valued f32 (powers of two; built `use_ue8m0=True`).
  Candidate must NOT re-quantize / re-seed / rebuild tensors.
- Byte model: M16 `102,023,168`; M32 `103,358,464` (weight `w_fp8` 100.66 MB
  dominates, ~constant across M). limit = `bytes / (0.40 * 8e12)`.
- Timing span captures ALL device kernels launched inside `run()` start-to-end
  (a scale-pack kernel is fully counted; host gaps between kernels count too) →
  fuse the pack to a single launch.
- Correctness: compares only `masked_m` valid rows per expert; `calc_diff <= 5e-6`;
  `out` NaN-poisoned before run() and again before timing; post-timing recheck.

## Raw artifacts

- `docs/baseline/run_{1,2,3}.json` (clean result JSON), `run_{1,2,3}.log` (full table).
