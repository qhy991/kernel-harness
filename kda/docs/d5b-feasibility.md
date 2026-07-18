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
**TMEM accumulator** (tensor memory, not registers), via the Blackwell tcgen05 MMA path.
We pursue that path in CUTLASS/CuTe-DSL because — as a *measured* fact — Triton (3.6.0 in
this venv) placed this kernel's accumulator in registers (NCU: 244 regs/thread), not
TMEM. Triton 3.6+ does carry some Blackwell tcgen05/TMEM lowering infrastructure, but its
`tl.dot` coverage is workload-dependent and it did not use a TMEM accumulator here; a
future round could re-verify whether any Triton path exposes a TMEM accumulator for this
shape before assuming CuTe-DSL is the only option.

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

## 7. Round-3/4 execution findings (kda/d5b_gemm.py — executed, honest)
A concrete single-tile BF16 tcgen05+TMEM GEMM was written and run. **Correction to an
earlier overclaim:** with a *plain* `[M,K]` smem layout, the front-end DID construct the
MMA/TMEM call sequence (`make_trivial_tiled_mma`, `alloc_tmem`, `make_fragment_A/B/C`,
`cute.gemm`, `make_tmem_copy`), but that layout is **rejected at backend legalization**
(`make_umma_smem_desc ... marked illegal`) — so it was never a valid/running kernel. With
the *required swizzled* smem layout (`make_smem_layout_a/b`), compilation stops **earlier**,
before the MMA. So the tcgen05 MMA / TMEM sequence is **not** reached by a valid kernel yet.

**Layered sm100-GEMM requirements, each a specific reproduced boundary:**
1. Plain `[M,K]` smem → backend legalization rejects it (`make_umma_smem_desc illegal`).
2. MMA-partitioned swizzled smem (`make_smem_layout_a`) → cannot be scalar-sliced/filled;
   needs a **TMA** load.
3. **R4 boundary:** `cpasync.make_tiled_tma_atom` requires the smem layout's TOP-LEVEL
   shape to equal the CTA tiler `(128,64)`, but `make_smem_layout_a`'s top-level shape is
   the MMA-partition shape `((128,16),1,...)` → *"expected top-level shape equivalence
   between the SMEM layout and the CTA V-map"*. A correct kernel must build a
   CTA-tile-shaped swizzled TMA smem layout AND physically alias it with the MMA-partition
   view (the production CUTLASS sm100 GEMM does exactly this).
4. **Later (not yet reached):** the epilogue register→gmem store also needs the epi-tile
   loop (`get_tmem_load_op` vectorizes `(128,32)`; `utils/gemm/sm100.py`
   `transform_partitioned_tensor_layout` + `CopyR2GOp`).

**Conclusion:** a correct tcgen05+TMEM tile requires reconstructing the CUTLASS sm100 GEMM
mainloop (CTA-tile-shaped swizzled smem ⇄ MMA-partition alias, TMA load, mbarrier pipeline)
and epilogue — a genuine multi-day build, not a single-round milestone. `kda/d5b_gemm.py`
runs to a self-documenting `D5B_FAILED` (exit 1) at the current boundary (#3).


## 8. Round-5 progress + strategy pivot (DEC-1 = continue D5b)
The user chose Option A (continue the D5b build). R5 progress on `kda/d5b_gemm.py`:
- **Passed the R4 boundary.** The host TMA atoms now build: use `cute.nvgpu.make_tiled_tma_atom_A/_B`
  (MMA-aware; takes `mma_tiler` + `tiled_mma`) with the op from
  `blackwell_helpers.cluster_shape_to_tma_atom_A/_B` — NOT the generic
  `cpasync.make_tiled_tma_atom` (which wants a CTA-tile-shaped smem and fails on the
  MMA-partitioned layout).
- **New boundary (device TMA load):** raw `cpasync.tma_partition(atom, 0, make_layout(1),
  sA_sliced, mA)` fails ("smem and gmem must match in the first rank: ((128,16),1,4) vs
  (128,64)"). The GMEM tile must be partitioned through the MMA first
  (`tCgA = thr_mma.partition_A(gA_mk)`) and loaded via the copy-fn helper.

**Key strategic find:** the venv ships a **complete, working CuTe-DSL sm100 GEMM** —
`quack/gemm_sm100.py` (+ `gemm_base.py`, `copy_utils.py`), which includes a **block-scaled
path** (SFA/SFB) — plus a grouped-GEMM template at
`torch/_inductor/kernel/vendored_templates/cutedsl_grouped_gemm.py`. These are the working
reference kernels that were missing in R2–R4. **D5b strategy going forward:** adapt quack's
mainloop (`tma_get_copy_fn` TMA load → mbarrier pipeline → tcgen05 MMA → TMEM epilogue) and
its block-scaled SFA/SFB handling to this task's shape family + UE8M0 scale mapping + masked
grouped write, rather than hand-crafting from primitives. Independence (AC-2) is preserved:
`quack` is a general CuTe-DSL GEMM library, not DeepGEMM's `fp8_m_grouped_gemm_nt_masked`
entry point. This substantially de-risks the multi-round build.

## 9. Round-6/7/8 progress (executed, quack-guided)
- **R6: device TMA load compiles.** Replaced the raw `cpasync.tma_partition` with quack's
  pattern: `gA_mk = cute.local_tile(mA, cute.select((M,N,K),[0,2]), (0,None))`;
  `tCgA = thr_mma.partition_A(gA_mk)`; `quack.copy_utils.tma_get_copy_fn(tma_a, 0,
  make_layout(1), src=tCgA, dst=sA0, single_stage=True)`. A and B TMA loads compile.
- **R7: MMA operand-affine FIXED, and the tile now COMPILES + LAUNCHES.** The swizzled smem
  must be allocated with its affine base layout and the swizzle passed separately:
  `smem.allocate_tensor(BF16, layout.outer, swizzle=layout.inner)` (quack `gemm_sm100.py`
  line 983), and the layouts must be built INSIDE the kernel from `tiled_mma` (passing
  composed layouts as constexpr kernel args triggers `cute.crd2idx`/`composed_get_inner`
  region-isolation errors). With that, `cute.compile` succeeds and the kernel launches.
- **Current boundary (R7→R8): RUNTIME `cudaErrorLaunchFailure` (719).** compute-sanitizer
  shows an "Unknown Error" inside `_tile_kernel` at thread 64 (not a simple OOB). Cause: the
  probe still hand-rolls the SM100 execution setup, whereas quack uses `pipeline_init_arrive/
  wait`, a `TmemAllocator` + `NamedBarrier` retrieve barrier, and specialized warp roles
  (only the TMA warp issues copies; only the MMA warp waits for TMEM alloc, builds the
  fragments, runs `cute.gemm`, and commits). Next step: adopt that pipeline/TMEM/warp-role
  structure, then add the TMEM→gmem epilogue + a torch correctness check.

## 10. Round-9/10: CRUX CLEARED — working, correctness-verified tcgen05+TMEM tile
- **R9: launch crash → device deadlock (progress).** Adopted quack's full execution setup
  (`cutlass.utils.TmemAllocator` + `pipeline.NamedBarrier(NamedBarrierGemm.TmemPtr, 64)` +
  warp-role gating). The R7/R8 `cudaErrorLaunchFailure` crash disappeared; the kernel launched
  and ran the warp-specialized setup, then **deadlocked** at the hand-rolled raw-mbarrier
  TMA-warp→MMA-warp handshake. Root cause: quack uses `PipelineTmaUmma` producer/consumer
  pipelines with matched phases, not raw `mbarrier_arrive/wait` across warps.
- **R10: deadlock cleared + leak fixed + epilogue + correctness — the D5b crux.**
  1. Replaced the raw `mbar_ld` handshake with `quack.pipeline.PipelineTmaUmma`: TMA warp =
     producer (`producer_acquire` → `producer_get_barrier` → TMA copy into the full barrier →
     `advance`), MMA warp = consumer (`consumer_wait` → `cute.gemm` k-block loop →
     `tcgen05.commit` + `consumer_release` → `advance`), matched `PipelineState` phases. The
     **deadlock is gone.**
  2. That exposed `cudaErrorTensorMemoryLeak` (TMEM allocated, never freed). Fixed with the
     `relinquish_alloc_permit` + `free` lifecycle. `allocate`/`free` must be called **UNGATED**:
     they self-gate the tcgen05 op to warp 0 but track the column count on the shared allocator
     object, so gating `allocate` inside `if warp_idx==0` mutates a reconstructed copy and
     `free()` then asserts `num_columns > 0-allocated`.
  3. Added the **warpgroup-wide (128-thread) TMEM→register→gmem epilogue**:
     `compute_epilogue_tile_shape` → `(128,32)`, `get_tmem_load_op` + `tcgen05.make_tmem_copy`,
     `partition_S(TMEM)` / `partition_D(gmem)`, a `t2r` load (with
     `fence_view_async_tmem_load`) then a register→gmem store. The register fragment MUST be
     sized from `partition_D` (dest/register layout), NOT `partition_S` (the TMEM source view
     carries the 128-lane addressing = 1024 elems/thread). The epilogue is 128-thread because
     the tcgen05 TMEM-load atom spans the 128 TMEM lanes.
  - **Result:** `kda/d5b_gemm.py` now **compiles, launches, runs end-to-end, and matches the
    torch reference** (`torch.allclose`, `max_abs_err ~1e-5`) → prints `D5B_TCGEN05_TMEM_OK`,
    exit 0. The full R3–R10 CuTe-DSL boundary chain is cleared.

**Next (beyond R10):** FP8 inputs + UE8M0→SFA/SFB block-scaling (quack's block-scaled path),
E=8 grouping, 128-row block-granular masked write, shape-gated dispatch behind the Triton
fallback; then `evaluate.py --repeat 3` + NCU + `integrate.py` — promote `solution.py` only on
a reproduced win with no shape regressed. `solution.py` stays the untouched Triton WIN until then.

## 11. Round-11: FP8 (e4m3) block-scaled tcgen05+TMEM tile — WIRED + COMPILES/LAUNCHES; runtime HANG (deeper boundary)
Extended the R10 dense BF16 tile to an FP8 block-scaled tile (`_fp8_tile` / `_fp8_tile_kernel`
in `kda/d5b_gemm.py`), the next building block toward the D5b task path. All the block-scaled
machinery is wired and the full path COMPILES and LAUNCHES, but a fresh (cache-cleared) run
**HANGS at runtime** — a deeper boundary, not yet a correct tile.

- **Block-scaled MMA:** `make_blockscaled_trivial_tiled_mma(a=e4m3, b=e4m3, sf=e8m0,
  sf_vec_size=32, CtaGroup.ONE, (128,128))`.
- **SFA/SFB scale operands:** smem via `blockscaled_layout.make_smem_layout_sfa/sfb`; TMEM via
  `make_tmem_layout_sfa/sfb`, placed at column offsets *after* the accumulator
  (`recast_ptr(acc_ptr + find_tmem_tensor_col_offset(...))`); the TMEM allocation uses
  `get_max_tmem_alloc_cols` so acc+SFA+SFB fit.
- **Loads:** A, B, SFA, SFB are ALL TMA-loaded through ONE `PipelineTmaUmma`
  (`tx_count = A+B+SFA+SFB`; verified = 33792 bytes via `cute.size_in_bytes`). SFA/SFB are then
  copied smem→TMEM with `quack.copy_utils.s2t_get_copy_fn` and set as `tcgen05.Field.SFA/SFB`
  before each K sub-block's `cute.gemm`.
- **UE8M0 128-K → SF_VEC=32 mapping (Codex R10 step 3):** the hardware block-scaled MMA scale
  granularity is `sf_vec_size=32`, while the task uses DeepGEMM 128-K UE8M0 blocks. Reproduce
  128-K scaling by replicating each 128-K exponent across the 4 constituent 32-element sub-blocks
  (KF=128 → KF/SF_VEC=4 scale slots, all filled with the same exponent). Math unchanged.
- **Boundaries cleared this round:** (a) the SF TMA tensor is a rank-3 `(MN, K, L=1)` atom layout
  (`(((32,4),1),((32,4),1),(1,1))`), unlike the flat `(M,K)` A tensor — slice the L mode before
  `local_tile`; (b) TMEM must hold acc + SFA + SFB together (allocate `get_max_tmem_alloc_cols`).
- **REMAINING BOUNDARY (honest):** a fresh (cache-cleared) run **HANGS** at runtime — the
  SF-augmented pipeline/MMA handshake does not complete. `tx_count` is verified correct (33792),
  so the hang is in the SF `s2t`-copy / `Field.SFA/SFB` / block-scaled-MMA synchronization
  (deeper than the R9 dense deadlock). The self-check reports `D5B_FAILED` via the watchdog.
- **CACHE PITFALL (critical testing lesson):** `cute.compile` caches kernels under
  `/tmp/<user>/cutlass_python_cache`. After editing the kernel (e.g. the k-loop) and reverting,
  the cache can serve a STALE kernel, so earlier "`max_abs_err=0.00000`" (correct) and "`31.79`"
  (wrong) numbers were BOTH stale-cache artifacts from intermediate builds. Only a
  cache-cleared compile is trustworthy — and that HANGS. Always `rm -rf
  /tmp/<user>/cutlass_python_cache` before validating a freshly edited CuTe-DSL kernel.

**Next (beyond R11):** first resolve the SF-handshake hang (compare quack's `mma()` SF-copy
ordering + any `tcgen05` fences / SF-copy completion sync); then map DeepGEMM's exact packed
`transform_sf_into_required_layout` SF tensor onto SFA/SFB; E=8 expert grouping; 128-row
block-granular masked write (AC-1.1); shape-gated dispatch behind the Triton fallback in
`solution.py`; then `evaluate.py --repeat 3` + NCU + `integrate.py` — promote `solution.py` only
on a reproduced win with no shape regressed. `solution.py` stays the untouched Triton WIN until then.

## 12. Round-12: FP8 block-scaled hang PINNED to the SF-augmented consumer_wait (bisected)
Applied Codex R11's suggested fix and then bisected the residual hang.

- **Ordering fix (Codex R11 blocking #1), applied:** moved `retrieve_ptr` + `tAcc`/`tCtSFA`/`tCtSFB`
  construction INSIDE the MMA-warp gate (after `wait_for_alloc()`), matching quack (previously they
  ran ungated, so warps 2/3 retrieved before the barrier). Correct hygiene — but the hang PERSISTED
  (fresh, cache-cleared run still hangs to the 600s watchdog).
- **Bisection (env-gated diagnostics `FP8_SKIP_S2T`, `FP8_SKIP_SF_LOAD`; each run cache-cleared):**
  - Skip the SFA/SFB smem→TMEM `s2t` copies + `Field.SFA/SFB` sets (SF still TMA-loaded,
    `tx_count=33792`): **still HANGS** → the hang is NOT the s2t/Field application path.
  - Also skip the SFA/SFB TMA loads and drop `tx_count` to A+B (32768): **RUNS** (numerically wrong
    from the missing scales, but completes in ~50s, no hang).
- **PINNED ROOT CAUSE:** the hang is in the **SF-augmented `consumer_wait`** — the SFA/SFB TMA
  copies do NOT satisfy the pipeline's `expect_tx=33792`. With the SF loads issued and
  `tx_count=33792`, `consumer_wait` blocks forever waiting for SF bytes that never complete the
  full mbarrier; with the SF loads dropped and `tx_count=32768`, the barrier is satisfied by A+B and
  the tile runs. (Consistent secondary signal: the full block-scaled path compiles in ~230s vs
  ~50s without the SF machinery, so the SF handling is both the slow-compile and the hang source.)
- **Likely fixes for next round:** align `tx_count` with the ACTUAL SF TMA transfer bytes (the
  hardcoded `size_in_bytes(SF smem)=512` per operand may not match what the SF atom transfers,
  possibly due to the rank-3 (MN,K,L) atom footprint or the L-slice changing the copy shape); OR
  load SFA/SFB on a SEPARATE mbarrier with their own `expect_tx`; OR reproduce quack's exact SF
  TMA partition/atom setup (it loads SF through the pipeline successfully). Then run the NON-uniform
  per-row/per-block 128-K-replicated correctness test (Codex R11 mainline #2): SF gmem buffer index
  for (row m, K-subblock q) = `16*(m%32) + 4*(m//32) + q` (decoded from the SF atom layout
  `(((32,4),1),((32,4),1),(1,1)):(((16,4),0),((0,1),0),(0,0))`), replicate each 128-K exponent
  across q∈0..3, reference `D = sa[:,None]*(A@B^T)*sb[None,:]`.

No regression: `solution.py` byte-identical; `evaluate.py --repeat 3` WIN (geo 1.6415/1.6588,
min-cons 1.2616/1.2686, above floor). The diagnostic env-flags default OFF (the committed kernel is
the full block-scaled path, which hangs — the honest current state).

## 13. Round-13: FP8 block-scaled hang FIXED (filter_zeros) — tile RUNS & is CORRECTNESS-VERIFIED
The R12-pinned SF-`consumer_wait` hang is resolved, and the FP8 e4m3 block-scaled tile is now a
working, non-uniform-scale-verified building block.

- **Root fix — `filter_zeros=True` on the SFA/SFB `tma_get_copy_fn`** (quack does this): the SF
  layout carries a stride-0 (broadcast) `sf_vec` dimension; without `filter_zeros` the SF TMA copy
  is malformed and never delivers its `expect_tx` bytes → the pipeline `consumer_wait` hangs
  forever (the exact R12 diagnosis). Adding `filter_zeros=True` (matching quack) clears the hang;
  as a bonus the compile dropped from ~230s to ~40-60s (the malformed SF copy was also inflating
  compile time). `tx_count` was NOT the problem and was left at 33792.
- **Codex R12 blocking (separate `tiled_mma_sfb`) — N/A for this shape:** for MF=NF=128 and
  `CtaGroup.ONE`, quack's `mma_inst_shape_mnk_sfb[1] = round_up(128,128) = 128`, so `tiled_mma_sfb`
  and `mma_tiler_sfb` are IDENTICAL to the primary; a separate SFB tiled MMA changes nothing here.
  (It only differs for N>128 or 2-CTA.) So the real fix was `filter_zeros`, not a separate SFB MMA.
- **Retrieve-ordering fix (R12, kept):** `retrieve_ptr` + acc/SFA/SFB TMEM tensors are built inside
  the MMA-warp gate after `wait_for_alloc` (quack ordering) — correct hygiene, retained.
- **NON-uniform correctness (Codex R11/R12 mainline gap) — DONE:** `_check_fp8_blockscaled` now
  uses distinct per-row A exponents ({0.5,1,2,4}) and per-row B exponents ({0.5,1,2}), each 128-K
  logical exponent replicated across the 4 hardware SF_VEC(32) sub-blocks. SF gmem buffer index for
  (row r, K-subblock q) = `16*(r%32) + 4*(r//32) + q` (decoded from the SF atom layout, now
  empirically confirmed). Reference `D[m,n] = sa[m]*sb[n]*(A[m,:]@B[n,:])`. Result: `torch.allclose`,
  `max_abs_err ~0` → the UE8M0 128-K→4×32 SFA/SFB mapping is numerically verified (a uniform-scale
  pass could not prove this).

**Result:** `kda/d5b_gemm.py` → `D5B_FP8_BLOCKSCALED_OK` (non-uniform verified); `dense` mode →
`D5B_TCGEN05_TMEM_OK`. Diagnostic env-flags (`FP8_SKIP_S2T`, `FP8_SKIP_SF_LOAD`) retained (default
OFF) as R12-R13 bisection scaffolding. No regression: `solution.py` byte-identical; `evaluate.py
--repeat 3` WIN (geo 1.6366, min-cons 1.2568, above floor).

**Next (beyond R13):** map DeepGEMM's exact packed `transform_sf_into_required_layout` SF tensor
onto SFA/SFB (this round used self-constructed e8m0 scales in the CUTLASS atom layout); E=8 expert
grouping; 128-row block-granular masked write (AC-1.1); shape-gated dispatch behind the Triton
fallback in `solution.py`; then `evaluate.py --repeat 3` + NCU + `integrate.py` — promote
`solution.py` only on a reproduced win with no shape regressed. `solution.py` stays the untouched
Triton WIN until then.

## 14. Round-14: task-scale mapping — real packed UE8M0 scales -> CUTLASS SFA/SFB, verified
The verified block-scaled tile now consumes the task's REAL packed scale tensors (not
self-constructed ones), for a 128x128x128 subproblem.

- **Task scale format (from reference.py + solution.py):** `a_s = per_token_cast_to_fp8(a,
  use_ue8m0=True)` (per-token, 1x128), `b_s = per_block_cast_to_fp8(b, use_ue8m0=True)` (per-block,
  128x128), both passed through `deep_gemm.transform_sf_into_required_layout(..., recipe=(1,128,128))`
  -> packed int32 tensors of shape `(E, MN, ceil(K/128/4))`, MN-major, four UE8M0 exponent bytes per
  int32 lane. The shipped Triton kernel decodes them in-kernel:
  `byte=(packed[0,r,kb//4]>>8*(kb%4))&0xFF; scale=bitcast((byte<<23) as f32)=2^(byte-127)`.
- **Mapping (R14 `_check_fp8_taskscale`):** generate a 128x128x128 subproblem exactly as
  reference.py does; decode the REAL packed `a_s`/`b_s` to logical per-(row,128-K) scales with the
  same byte decode (verified to match the pre-transform logical scales bit-for-bit); replicate each
  128-K exponent across the 4 `SF_VEC`(32) sub-blocks into the CUTLASS SFA/SFB flat layout via the
  decoded index `16*(r%32)+4*(r//32)+q`; run the tile; compare to
  `D[m,n]=sa[m]*sb[n]*(a_fp8@b_fp8^T)`.
- **Result:** `D5B_FP8_TASKSCALE_OK` — `torch.allclose`, `max_abs_err ~0`. The task's real
  packed-scale -> CUTLASS SFA/SFB mapping is numerically verified for one subproblem. (`unpack_ue8m0_from_int`
  is an AC-2-allowed data-layout helper; the probe uses an equivalent explicit byte decode.)
- Note: `unpack_ue8m0_from_int(a_s.contiguous())` tripped a "stride(-1) must be 1" error on the
  transformed tensor (the size-1 lane dim keeps a non-unit stride); the explicit per-lane byte
  decode avoids it and mirrors the production kernel.

**Result markers:** `kda/d5b_gemm.py` -> `D5B_FP8_BLOCKSCALED_OK` (synthetic non-uniform) +
`D5B_FP8_TASKSCALE_OK` (real packed scales); `dense` -> `D5B_TCGEN05_TMEM_OK`. No regression:
`solution.py` byte-identical; `evaluate.py --repeat 3` WIN (geo 1.6114, min-cons 1.2313; baseline-
denominator noise on the unchanged kernel).

**Next (beyond R14):** lift from one 128x128x128 subproblem to the task shape — E=8 expert grouping,
the K=6144 (48 x 128-K-block) mainloop, N=2048, Mp in {128,256}, device-side `masked_m` 128-row
block-granular write (AC-1.1), BF16 output; then a shape-gated D5b dispatch behind the Triton
fallback in `solution.py`; then `evaluate.py --repeat 3` + NCU + `integrate.py` — promote only on a
reproduced win with no shape regressed. `solution.py` stays the untouched Triton WIN until then.

## 15. Round-15: single-expert full-shape GEMM (K=6144, N=2048, Mp=128) — pipelined K-mainloop, verified
Lifted the verified single-tile kernel to a single-expert full-shape block-scaled GEMM
(`_fp8_expert` / `_fp8_expert_kernel`).

- **K-mainloop (the crux new capability):** a multi-stage `PipelineTmaUmma` (NSTAGE=3) over the 48
  128-K tiles. Producer TMA-loads A/B/SFA/SFB per K-tile into rotating smem stages
  (`copy_A(kt, stage, tma_bar_ptr=...)`); the consumer, per tile, `s2t`-copies that stage's SFA/SFB
  into TMEM and MMAs the 4 SF_VEC sub-blocks (per-128-K `Field.SFA/SFB`) into ONE TMEM accumulator
  with ACCUMULATE across all 48 tiles, then `consumer_release` (frees the stage); one
  `tcgen05.commit(mbar_mma)` + wait after the loop signals the epilogue.
- **N=2048:** `grid.x = 16` n-tiles; each CTA computes one (128,128) output tile
  (`gB`/`gSFB`/`gD` indexed by `blockIdx.x`), F32 epilogue store per n-tile.
- **Full-K CUTLASS SFA/SFB gmem index maps** (decoded from `tile_atom_to_shape_SF` for the full
  K/N): `SFA[r,kb,j] = 16*(r%32)+4*(r//32)+512*kb+j`;
  `SFB[n,kb,j] = 16*(n%32)+4*((n//32)%4)+24576*(n//128)+512*kb+j` (j over the 4 SF_VEC sub-blocks
  of each 128-K block). Built vectorized in torch from the task's decoded real scales.
- **Result:** `_check_fp8_expert` generates one expert's `a` (128×6144), `b` (2048×6144) as
  `reference.py` does, decodes+maps the real packed `a_s`/`b_s`, runs the kernel, and matches a torch
  reference that scales each 128-K block independently (`sum_kb sa[:,kb]·(a_blk@b_blk^T)·sb[:,kb]`).
  `torch.allclose`, `max_abs_err ~0` → `D5B_FP8_EXPERT_OK` (worked on the first attempt). The full
  default self-check (`D5B_FP8_BLOCKSCALED_OK` + `D5B_FP8_TASKSCALE_OK` + `D5B_FP8_EXPERT_OK`) passes
  in ~45s.

No regression: `solution.py` byte-identical; `evaluate.py --repeat 3` WIN (geo 1.6115, min-cons
1.2396; baseline-denominator noise on the unchanged kernel).

**Next (beyond R15):** E=8 expert grouping (grid over experts, per-expert A/B/SFA/SFB + `out`);
device-side `masked_m` 128-row block-granular write (AC-1.1) + Mp=256 handling; BF16 output contract;
then a shape-gated D5b dispatch behind the Triton fallback in `solution.py`; then `evaluate.py
--repeat 3` + NCU + `integrate.py` — promote only on a reproduced win with no shape regressed.
`solution.py` stays the untouched Triton WIN until then.

## 16. Round-16: E=8 grouped GEMM + BF16 output — task-shaped (no masking yet), verified
Extended `_fp8_expert` to the task's E=8 grouping and BF16 output contract.

- **BF16 output (Codex R15 blocking #1):** the t2r copy loads the F32 TMEM accumulator (tcgen05.ld
  needs equal bit width), registers are converted F32→BF16 via `TensorSSA.to(BF16)`, then stored to
  a BF16 output. (Direct F32→BF16 in the t2r copy or `autovec_copy` fails: "copy only supports
  equal source and destination element type bit width".)
- **E=8 grouping (Codex R15 blocking #2, part 1):** grid `(NNT, E) = (16, 8)`; each CTA selects
  expert `e = blockIdx.y` by slicing the batched tensors, which are passed in `(M/N, K, L=E)` order
  (quack's mkl convention; per-expert slice = `mA[None, None, e]`). Host passes A/B as
  `permute(1,2,0)` views (K stride-1 for TMA, E as the batch stride) and out as `(Mp, N, E)` BF16.
- **E-grouped CUTLASS SF gmem index maps** (L=E stride = per-expert SF size, decoded from
  `tile_atom_to_shape_SF((MN, K, E), sf_vec)`): `SFA[e,r,kb,j] = 24576*e + 16*(r%32)+4*(r//32)+512*kb+j`;
  `SFB[e,n,kb,j] = 393216*e + 16*(n%32)+4*((n//32)%4)+24576*(n//128)+512*kb+j`.
- **Result:** `_check_fp8_grouped` generates all 8 experts as `reference.py` does (per-expert
  `per_token/per_block_cast` + stacked `transform_sf_into_required_layout`, `num_groups=8`),
  decodes+maps the real packed scales, runs the grouped kernel, and matches a BF16-rounded
  per-128-K-block-scaled reference (`torch.allclose`, `max_abs_err ~0.0156` = BF16 granularity, at
  the task's tolerance) → `D5B_FP8_GROUPED_OK`. Full default self-check (`D5B_FP8_BLOCKSCALED_OK` +
  `D5B_FP8_TASKSCALE_OK` + `D5B_FP8_GROUPED_OK`) passes in ~48s.

No regression: `solution.py` byte-identical; `evaluate.py --repeat 3` WIN (geo 1.6319, min-cons
1.2638, above floor).

**Next (beyond R16):** device-side `masked_m` 128-row block-granular write (AC-1.1) — compute
`row_limit = min(Mp, ceil(masked_m[e]/128)*128)` on device, write only those row blocks, leave
skipped blocks byte-identical; Mp=256 for M=4096; then a shape-gated D5b dispatch behind the Triton
fallback in `solution.py`; then `evaluate.py --repeat 3` + NCU + `integrate.py` — promote only on a
reproduced win with no shape regressed. `solution.py` stays the untouched Triton WIN until then.

## 17. Round-17: device masked_m 128-row block-granular write + Mp=256 (AC-1.1) — verified
Added the task's exact masked write contract and Mp=256 to the grouped D5b kernel.

- **M-tile grid + Mp=256:** grid is now `(NNT, M_TILES, E)` with `M_TILES = Mp//128` (Mp in
  {128,256}). Each CTA computes one (128,128) tile at `(m_tile, n_tile)` for expert `e`; A/SFA/gD are
  sliced by `m_tile`. The host derives `M_TILES = Mp//MF` from `cute.size(gD, mode=[0])`.
- **Device masked_m 128-row block-granular write (AC-1.1):** each CTA reads `masked_m[e]` from a
  device int32[E] tensor, computes `row_limit = ceil(masked_m[e]/128)*128`, and STORES its 128-row
  block only if `m_tile*128 < row_limit`. Skipped blocks are left byte-identical to the incoming
  `out`. **CuTe-DSL forbids an early kernel `return`** ("Early exit (return) is not allowed"), so the
  skip is done by gating the epilogue `autovec_copy` with a `do_write` flag (skipped CTAs run the
  harmless compute + TMEM alloc/free but never touch gmem; skipping the dead-block compute is a later
  perf lever). The `masked_m` value is read on device (AC-3-compliant, no host `.item()`).
- **General SFA index map (Mp rows):** `SFA[e,r,kb,j] = (Mp//128)*24576*e + 16*(r%32) +
  4*((r//32)%4) + 24576*(r//128) + 512*kb + j` (reduces to the Mp=128 map). SFB unchanged.
- **Tightened gate (Codex R16 finding #2):** `_task_gate(out, ref)` enforces `max_abs_err <=
  0.015625` AND matched_ratio (atol=0.1, rtol=0.05) `>= 0.999`; both `_check_fp8_grouped` and
  `_check_fp8_masked` use it (replacing the loose `atol=0.2` allclose).
- **Result:** `_check_fp8_masked` (Mp=256, `masked_m=[120,200,128,256,64,130,255,100]` →
  `row_limit=[128,256,128,256,128,256,256,128]`, mixing 1-block and 2-block experts, sentinel-init
  `out`) verifies WRITTEN blocks match the BF16-rounded reference (worst max_abs_err 0.01562, worst
  matched_ratio 1.0) AND SKIPPED blocks are bitwise-identical to the sentinel → `D5B_FP8_MASKED_OK`.
  Full default self-check (`BLOCKSCALED` + `TASKSCALE` + `GROUPED` + `MASKED`) passes in ~44s.

No regression: `solution.py` byte-identical; `evaluate.py --repeat 3` WIN (geo 1.6121, min-cons
1.2343; baseline-denominator noise on the unchanged kernel).

**Next (beyond R17):** a shape-gated D5b dispatch behind the Triton fallback in `solution.py`
(narrowly gated to E=8, K=6144, N=2048, layout=1, Mp in {128,256}; every unsupported shape keeps the
Triton kernel; no host tensor-value syncs); then `evaluate.py --repeat 3` + NCU + `integrate.py` --
promote only on a reproduced win with no shape regressed. `solution.py` stays the untouched Triton
WIN until then. (A perf lever for later: skip the dead-block compute, not just the store.)

## 18. Round-18: deploy-and-measure — D5b is CORRECT but NOT FASTER (honest no-win; Triton retained)
Built the full deployable D5b path and measured it against the shipped Triton kernel on the real
task shapes. **Decisive result: D5b is correct end-to-end but 4-7x slower; the Triton WIN stands.**

- **Deployable path (`_run_d5b`, `kda/bench_d5b.py`):** compile `_fp8_expert` once per Mp (cached,
  AC-3-compliant no per-call JIT); cache the SFA/SFB scatter-index tensors per Mp; remap the task's
  packed UE8M0 int32 `a_s`/`b_s` to the CUTLASS e8m0 SFA/SFB flat buffers with **vectorized torch
  ops** (no host value syncs — `bytes=(packed[:,:,lane]>>shift)&0xFF`, then a cached scatter; e8m0's
  bit pattern IS the packed exponent byte, so a `uint8.view(e8m0)` is exact). Correct on all shapes.
- **Measured latency (compiled/warmed, steady state, device 3):**

  | M | Mp | Triton | D5b full | D5b/Triton | correct |
  |------|-----|--------|----------|------------|---------|
  | 1024 | 128 | 39.7us | 291us | 7.3x | yes (max_abs 0.01562) |
  | 2048 | 128 | 39.5us | 285us | 7.2x | yes |
  | 4096 | 256 | 67.4us | 281us | 4.2x | yes |

- **Split (the decisive detail):** the tcgen05+TMEM **kernel alone** is ~46us (Mp=128) / ~77us
  (Mp=256) — **already >= Triton (~40/67us) on EVERY shape**, so even a zero-cost remap could not
  win. The mandatory **packed -> CUTLASS-SFA/SFB scale remap adds ~207us** (a torch scatter over the
  E*N*K/32 e8m0 SF buffer).
- **Root cause (confirms the R2/R5 roofline caveat):** this is a tiny launch/overhead-bound problem.
  The shipped Triton kernel wins STRUCTURALLY by fusing the inline packed-scale decode into a SINGLE
  launch; CUTLASS's block-scaled MMA instead requires pre-laid-out SFA/SFB operands, forcing an extra
  remap Triton avoids. The Phase-1 win came from low launch overhead, not a compute-efficiency gap
  the TMEM accumulator can close here.
- **Conclusion:** RETAIN the Triton WIN as production (`solution.py` UNCHANGED — byte-identical;
  `evaluate.py --repeat 3` WIN geo 1.6424 / min-cons 1.2573, no regression). D5b is a correct,
  complete CuTe-DSL building-block library (dense -> block-scaled -> task-scale -> K-mainloop ->
  grouped -> masked -> deployable dispatch), but not a task-level win on this shape. Beating Triton
  would require a persistent, dead-block-skipping D5b kernel AND a fused device-side scale remap
  (large effort, low expected payoff since the kernel is already par-or-slower before any remap).

This resolves the D5b performance question with hard measured evidence and closes the plan's D5
stretch: the Triton lever ceiling (D1-D5a, measured-negative) plus the D5b TMEM path (built,
correct, measured-slower) together show the shipped Triton kernel is the performance deliverable.
