# D5b Feasibility & Implementation Roadmap — CuTe-DSL tcgen05 + TMEM

**Status (Round 2):** toolchain **proven working** in this harness venv; full kernel
is a scoped, multi-round effort. This document grounds the roadmap in the *actual*
installed primitives so a future round (or a dedicated effort) can execute it, and
surfaces the invest-vs-accept scope decision.

## 1. Why D5b (recap, measured)
Rounds 0–1 exhausted every Triton lever with saved evidence: the config sweep (52
configs), D4 persistent scheduling, and D5a split-K are all measured-negative. The
shipped kernel is register-capped at 12.5% occupancy (the [64,128] FP32 accumulator is
64 of 244 regs/thread → 2 blocks/SM), which NCU shows as ~67% scheduler "No Eligible"
stalls with SM throughput ~34% — i.e. ~2.7× compute headroom that Triton cannot reach
because the accumulator lives in **registers**. The only lever that breaks the cap is a
**TMEM accumulator** (tensor memory, not registers), which requires the Blackwell
tcgen05 MMA path — available only via CUTLASS/CuTe-DSL, not Triton.

## 2. Toolchain feasibility — PROVEN (Round 2)
- `cutlass` **4.5.2** (CuTe-DSL) imports cleanly in the harness venv; `cutlass.cute`,
  `cutlass.cute.nvgpu.tcgen05`, `cuda.bindings` all present.
- `kda/d5b_probe.py`: a minimal `@cute.jit`/`@cute.kernel` vector-add **compiles and
  runs correctly on device 3** (`D5B_TOOLCHAIN_OK`). Note: the CuTe-DSL device model is
  layout/atom/copy based (`composition`, `make_fragment`, `make_copy_atom`, `copy`,
  `.load()/.store()`), NOT scalar indexing — a naive `g[i]` kernel segfaults.

## 3. Available building blocks (installed, verified)
The pip package ships the scaffolding (examples are NOT bundled — they live in the
CUTLASS repo). Concretely usable:
- **tcgen05 MMA:** `cutlass.cute.nvgpu.tcgen05.MmaF8F6F4Op` (FP8 MMA), `make_umma_smem_desc`.
- **Blockscaled MMA atom:** `utils/blackwell_helpers.py::make_blockscaled_trivial_tiled_mma`
  — builds the tcgen05 block-scaled tiled MMA directly.
- **Scale-factor layouts:** `utils/blockscaled_layout.py` — `BlockScaledBasicChunk`,
  `make_smem_layout_sfa/sfb`, `make_tmem_layout_sfa/sfb`, `tile_atom_to_shape_SF`.
- **SFA/SFB partitioning:** `blackwell_helpers.py` — `partition_fragment_SFA/SFB`,
  `get_layoutSFA_TV`, `get_layoutSFB_TV`, `thrfrg_SFA/SFB`.
- **TMEM:** `utils/tmem_allocator.py`; `blackwell_helpers.py::get_num_tmem_alloc_cols`,
  `compute_acc_tmem_cols_per_stage`.
- **Smem layouts / TMA atoms:** `make_smem_layout_a/b`, `get_smem_layout_atom_ab/epi`,
  `cluster_shape_to_tma_atom_A/B/SFB`, `check_gemm_tma_alignment`.
- **Epilogue:** `get_tmem_load_op`, `get_smem_store_op`, `compute_epilogue_tile_shape`.
- **Pipelines:** `cutlass/pipeline/sm100.py` (TMA/MMA pipelines).
- **Grouped scheduling:** `utils/grouped_gemm_persistent_tile_scheduler.py` — a
  persistent tile scheduler usable for the per-expert grouped/masked dispatch.

## 4. Implementation roadmap (per Codex R1 plan, grounded)
1. **Minimal dense tcgen05 GEMM** (BF16 or FP8, no scaling): TMA A/B → smem (staged),
   `make_trivial_tiled_mma` (MmaF8F6F4Op), TMEM accumulator, sm100 TMA/MMA pipeline,
   TMEM→smem→gmem epilogue. Validate vs a torch reference on one [128,N,K] tile. This
   is the crux milestone — it proves tcgen05+TMEM end-to-end.
2. **Add block scaling:** `make_blockscaled_trivial_tiled_mma` + SFA/SFB smem/tmem
   layouts; feed decoded scales into the MMA. **Key risk / task:** map DeepGEMM's UE8M0
   packed-int32 MN-major scale layout (per-128-K A row scales, 128×128 B block scales)
   onto CUTLASS's `BlockScaledBasicChunk` SFA/SFB atom layout. CUTLASS's native
   block-scaled path assumes a fixed SF vector size (MXFP8 = 32-element blocks); our
   K-block is 128, so either replicate each 128-K scale across 4 sub-blocks or apply the
   scale in a custom accumulation. This conversion is the single biggest correctness risk.
3. **Grouping:** per-expert (E=8) dispatch via the persistent tile scheduler; TMA per
   expert `b[e]`, `a[e]`.
4. **Masking:** read `masked_m` on device; write exactly `[0, ceil(masked_m[e]/128)*128)`
   clamped to Mp; leave skipped rows byte-identical (AC-1.1). Preserve FP8×FP8, FP32
   accumulate, BF16 store.
5. **Dispatch + fallback:** gate D5b by shape metadata only (`out.shape[1]`), enable
   first for Mp=256/M=4096; keep the Triton kernel as always-passing fallback so
   `solution.py` never regresses. No `.item()/.cpu()/.tolist()` on tensor values in `run()`.
6. **Validate:** one-shape correctness (`evaluate.py --max-workloads 1 --no-baseline`),
   full `evaluate.py --repeat 3`, NCU M=4096 (regs/thread, block limits, achieved occ,
   DRAM/SM), `integrate.py`. Promote only if correct AND faster with no shape regressed.

## 5. Effort & uncertainty (honest)
- **Effort:** large, multi-round. Even the step-1 minimal tcgen05 GEMM is ~200–400 lines
  of unfamiliar layout/pipeline API with no bundled example to adapt; steps 2 (scale
  mapping) and 4 (masked grouped write) add substantial complexity.
- **Reward uncertainty:** the baseline is DeepGEMM's *own* mature CUTLASS tcgen05 kernel.
  Our Phase-1 Triton kernel already beats it (1.61× geomean) purely by **lower launch
  overhead** on this tiny problem, not higher compute efficiency. A from-scratch CuTe-DSL
  kernel would need to *both* be correct *and* beat DeepGEMM's tuned kernel — the win
  comes only if the TMEM occupancy gain (latency hiding) outweighs any reintroduced
  setup/TMA overhead. This is plausible (roofline shows ~2.7× headroom) but not assured.

## 6. Scope decision (for the reviewer / user)
This is the inflection the plan's §8 Risk #4 and the Phase-1 methodology analysis both
flagged as a human decision:
- **Option A — invest in D5b:** multi-round CuTe-DSL kernel build; high ceiling
  (potentially ≥1.8× geomean, M=4096 ≥1.4×), high effort, uncertain it beats DeepGEMM.
- **Option B — accept the shipped WIN:** the independent single-launch Triton kernel is a
  drop-in-verified **1.61× geomean** WIN, correct on every shape, with the Triton lever
  space provably exhausted. Ship it as the Phase-2 deliverable.

Recommendation: proceed with D5b step-by-step (toolchain is proven, primitives exist)
**only if** the reviewer wants the higher ceiling and accepts the multi-round effort;
otherwise Option B is a strong, defensible close. Either way, `solution.py` stays the
correct WIN until D5b demonstrably beats it under `evaluate.py --repeat 3`.
