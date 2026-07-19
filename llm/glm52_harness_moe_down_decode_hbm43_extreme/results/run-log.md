# Run Log — glm52 moe_down_proj_decode HBM43 extreme (Round 0)

GPU: NVIDIA B200 id 1 (idle, `REMOTE_GPU_ID=1 CUDA_VISIBLE_DEVICES=1`).
Toolchain: torch 2.11.0+cu130, triton 3.6.0, deep_gemm 0.1.4, CUDA 13.2, nvcc/ncu/nsys present.
Harness metric: CUPTI cold-L2 device-kernel **span** median (`timing.py`), warmup=3 repeat=10 iters=30.

## Milestone 1 — seed reproduction
- Copied the complete hbm40 seed (`candidate/candidate.py`, byte-identical, SHA verified). ABI `run(inputs)` + `_packable` fallback intact.
- Three idle-GPU gate runs (`results/gates/gate{1,2,3}_seed.log`), both shapes CORRECT, both beat reference:

| Shape | gate1 | gate2 | gate3 | median | HBM% (median) | 43% ceiling |
|------:|------:|------:|------:|-------:|--------------:|------------:|
| M=16 | 31.153 | 31.240 | 31.265 | **31.240 µs** | ~41.0% | 29.806 µs |
| M=32 | 31.136 | 31.208 | 31.281 | **31.208 µs** | ~41.8% | 30.342 µs |

Reproduces published seed (31.31/31.39 µs, 40.93%/41.56%) within noise. Baseline locked.

## Milestone 2 — profiling decomposition (AC-4)
Full analysis: `results/profiling/decomposition-analysis.md`. Raw: `pack_ncu_m16.ncu-rep`, `run_nsys_m16.nsys-rep`, `decompose_cupti.log`, `capture_kernels.log`.
- run() = 2 kernels: `_pack_ue8m0_scales` (pack) + `deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl` (GEMM).
- Cold-L2 span: M=16 pack 2.672 µs + GEMM 28.368 µs + gap 0.224; M=32 pack 2.688 + GEMM 28.320 + gap 0.176.
- GEMM floor fixed (~28.34 µs, 45–46% HBM). Inter-kernel gap negligible (~0.2 µs) → fusing not the lever.
- Pack is latency/wave-quantization-bound: grid 1536×128, waves 0.65, DRAM tput 0.26%, `dram_bytes_write=0` (786 KB `ws` L2-absorbed). Big headroom.
- Budget (GEMM fixed): **M=16 pack+gap ≤ 1.438 µs** (now 2.896) — binding; M=32 ≤ 2.022 µs (now 2.864).

## Milestone 2.5 — Codex budget analysis (AC-4/AC-6, task4 `analyze`)
`results/profiling/codex-budget-analysis.md`. 43% feasible but marginal for M=16; 44% out of reach by pack-shrinking alone. Warp-per-run + int4 broadcast stores; sweep geometry for >1 wave. Decision rule: hard-target only if both shapes meet pack+gap and e2e ceilings across repeated runs; no-go if M16 pack+gap ≥~1.55 µs after sweep. Fallback (if pack stalls): compact (8,48,4) weight-scale interface (DEC-2, only with measured gain + byte-identity).

## Next — native pack (task5), byte-identity + correctness (task6), measure/sweep (task7)

## Milestone 3 — native CUDA pack (AC-5, AC-2, AC-9)
- Implemented `candidate/pack_kernel.cu` (archived at `results/attempts/cuda_native_pack/`): one fused launch — warp-per-run int4 broadcast writer for the weight scale + grid-stride per-element writer for the activation scale; built via `cpp_extension.load` at import (outside timing); `disable_ue8m0_cast=True` preserved.
- **Byte-identity (AC-2)**: CUDA pack `xs`/`ws` are byte-identical to both the seed Triton pack and `deep_gemm.get_mn_major_tma_aligned_packed_ue8m0_tensor` (weight via the broadcast (E,N,kb) layout), both shapes. `results/verify/verify_pack.log`.
- **Correctness**: harness reports CORRECT, calc_diff=0.0, both shapes, incl. post-timing re-check.
- **Multi-swap layer acceptance (AC-8)**: calc_diff=0.0 across 12 layers × 2 shapes. `results/verify/multi_swap_acceptance.log`.

## Milestone 3.5 — geometry sweep + floor proof (AC-5, AC-6)
- 12-combo sweep (tpb∈{64,128,256,512} × split∈{1,2,4}), `results/profiling/sweep_geometry.log`: pack floor is **geometry-insensitive** (~2.59–2.64 µs); split=1 best; none reaches 43%.
- NCU on the CUDA pack: waves 0.18, warps_active 17% — only ~1536 weight runs can't fill B200 (single-partial-wave floor).
- **Floor test** (`results/profiling/floor_test.log`): a compact pack writing only 22 KB (no 786 KB broadcast) STILL measures 2.37 µs (M16) / 2.53 µs (M32) — removing the entire broadcast saves only 0.1–0.26 µs. **The pack floor is fixed launch/drain + cold-scale-read latency, not write volume.**

## Milestone 4 — terminal decision: evidence-backed NO-GO (AC-6.2)
### GPU clock-drift finding (measurement validity)
A genuinely idle GPU (memory at baseline) sits at base SM clock → the op runs ~31.25 µs (~41%). A memory-resident neighbor boosts clocks → best-case ~30.4 µs (~42–43%). The **authoritative idle condition is the base-clock one (~41%)**; boosted readings are not the valid gate condition. All final gates below were taken with GPU 1 verified idle (0 procs, memory at baseline, `results/gates/*_gate*.log` GATE_META=CLEAN).

### Authoritative idle-GPU 3-gate medians (both shapes, both candidates)
| Candidate | M=16 median | M=16 HBM | M=32 median | M=32 HBM | correct |
|-----------|------------:|---------:|------------:|---------:|:-------:|
| Seed (shipped) | 31.256 µs | 41.00% | 31.280 µs | 41.71% | calc_diff=0 |
| CUDA native pack | 31.248 µs | 41.01% | 31.280 µs | 41.71% | calc_diff=0 |

Seed vs CUDA are identical within noise → **the native pack gives no end-to-end gain**. Both are ~2 percentage points below the 43% hard target (ceilings 29.806/30.342 µs). Stretch 44% is further away.

### No-go proof (T_gemm_floor + T_pack_achievable > ceiling)
- Preserved GEMM floor (cold-L2 span): ~28.34 µs. GEMM NCU (M16): waves=1, warps_active 12.4%, ~60% DRAM — tiny-M occupancy/latency-limited; it is DeepGEMM's tuned masked kernel, out of scope to replace, and NCU names no cheaply-recoverable headroom.
- M=16 pack+gap budget for 43% = 1.438 µs. Best achievable pack (any implementation / geometry / even the out-of-scope compact layout) ≥ 2.37 µs → **exceeds the entire budget**, so `T_gemm_floor + T_pack_achievable` (~30.7 µs raw, ~31.25 µs measured idle) cannot meet the 29.806 µs M=16 ceiling.
- The compact-scale DeepGEMM alternative is ruled out twice over: (1) the floor test shows it saves ≤0.26 µs (still ≫ budget), and (2) it would break the byte-identity constraint (AC-2 / DEC-2).
- Codex independently reviewed the evidence: **VERDICT NO_GO_SOUND**, no in-scope lever remains, ship the seed. `results/profiling/codex-nogo-review.md`.

### Outcome
Hard target **NOT met** (AC-6.1 fails: ~41.0%/41.7% vs required ≥43% on both). **Evidence-backed no-go recorded (AC-6.2 satisfied)**. Best correct candidate shipped: the hbm40 seed (`candidate/candidate.py`, byte-identical to the proven seed). BitLessons applied throughout (AC-9): `BL-20260718-deepgemm-ue8m0-prepack` (disable_ue8m0_cast=True preserved), `BL-20260718-fused-repack-single-launch` (both scale packs in one launch).

