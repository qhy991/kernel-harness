"""D5b crux attempt (R4): a minimal single-tile Blackwell dense BF16 GEMM in CuTe-DSL
(CUTLASS 4.5.2) using the real sm100 pattern — swizzled A/B smem + a TMA
(cp.async.bulk.tensor) load + tcgen05 MMA into a TMEM accumulator. Executed attempt;
this file records exactly how far compilation reaches and, on failure, the exact
failing API. `main()` exits NONZERO / prints FAILED on any compile/run failure so it
cannot be read as "runs cleanly".

Corrects the R3 overclaim: with the *required swizzled* smem layout, the earlier manual
`sA[(None,None,0)]` slice + scalar load failed at the smem-view op BEFORE the MMA. The
swizzled operands must be filled by TMA and partitioned through the MMA/TMA views (this
file), not sliced/scalar-copied.

Layered sm100-GEMM requirements found by executing this (R3 + R4 + R5), each a specific
documented boundary:
  (1) plain [M,K] smem  -> backend legalization rejects ('make_umma_smem_desc illegal').
  (2) MMA-partitioned swizzled smem (make_smem_layout_a) -> cannot be scalar-sliced/filled;
      needs a TMA load.
  (3) R4 boundary: generic cpasync.make_tiled_tma_atom rejects the MMA-partitioned smem
      (top-level shape != CTA tiler). FIXED in R5: use cute.nvgpu.make_tiled_tma_atom_A/_B
      (MMA-aware; takes mma_tiler + tiled_mma) with the op from
      blackwell_helpers.cluster_shape_to_tma_atom_A/_B -- the host TMA atoms now build.
  (4) R5 boundary: raw cpasync.tma_partition(atom, 0, make_layout(1), sA_sliced, mA) fails
      ('smem and gmem must have the same size in the first rank'). FIXED in R6: use quack's
      device-load pattern -- partition the GMEM TMA tensor through the MMA
      (`gA_mk = cute.local_tile(mA, select(MNK,[0,2]), (0,None)); tCgA = thr_mma.partition_A(gA_mk)`)
      and issue the load via `quack.copy_utils.tma_get_copy_fn(tma_atom, 0, make_layout(1),
      src=tCgA, dst=sA0, single_stage=True)`. The device TMA load now compiles.
  (5) R6 boundary: the tcgen05 MMA operand ("Expected affine layout ... got composed layout
      S<3,4,3>"). FIXED in R7: allocate smem with the affine base layout (.outer) and pass the
      swizzle (.inner) separately -- smem.allocate_tensor(BF16, layout.outer, swizzle=layout.inner)
      (quack line 983). Build the layouts INSIDE the kernel from tiled_mma (passing them as
      constexpr args triggers cute.crd2idx/composed_get_inner region-isolation errors).
  (6) R7 MILESTONE: the dense tile COMPILES and LAUNCHES -- past all layout/IR/affine/region
      boundaries. New boundary: a RUNTIME fault cudaErrorLaunchFailure (719); compute-sanitizer
      shows an "Unknown Error" inside _tile_kernel at thread 64 (not a simple OOB).
  (6b) R8: added the pipeline_init_arrive/wait handshake -- runtime launch fault PERSISTED
      (necessary but insufficient).
  (6c) R9: adopted quack's FULL execution setup -- cutlass.utils.TmemAllocator +
      pipeline.NamedBarrier(NamedBarrierGemm.TmemPtr, 64) + warp-role gating. The launch-failure
      CRASH went away and the kernel reached a device-side DEADLOCK at the hand-rolled raw-mbarrier
      TMA-warp->MMA-warp handshake (mbar_ld). Root cause: quack uses PipelineTmaUmma
      producer/consumer pipelines, not raw mbarrier_arrive/wait across warps.
  (7) R10 CRUX CLEARED: replaced the raw mbar_ld handshake with quack.pipeline.PipelineTmaUmma
      (TMA-warp producer_acquire/get_barrier/copy -> MMA-warp consumer_wait/gemm/release, matched
      PipelineState phases) -> the DEADLOCK is GONE. That surfaced cudaErrorTensorMemoryLeak (TMEM
      allocated, never freed); fixed with the relinquish_alloc_permit + free lifecycle, calling
      allocate/free UNGATED (they self-gate the tcgen05 op to warp 0 but track the column count on
      the shared allocator object -- gating allocate loses the count on a reconstructed copy).
      Added the warpgroup-wide (128-thread) TMEM->register->gmem epilogue (bh.get_tmem_load_op +
      tcgen05.make_tmem_copy, epi_tile (128,32), t2r load + register->gmem store). The dense BF16
      tile now COMPILES, LAUNCHES, RUNS end-to-end, and MATCHES the torch reference
      (max_abs_err ~1e-5, torch.allclose True). The full R3-R10 CuTe-DSL boundary chain is cleared.
  (8) R11 FP8 BLOCK-SCALING (WIRED + COMPILES/LAUNCHES; runtime HANG = deeper boundary):
      extended the dense tile to an e4m3 block-scaled tcgen05+TMEM tile (_fp8_tile /
      _fp8_tile_kernel). make_blockscaled_trivial_tiled_mma(a=b=e4m3, sf=e8m0, sf_vec_size=32);
      SFA/SFB scale operands in smem (make_smem_layout_sfa/sfb) + TMEM (make_tmem_layout_sfa/sfb,
      placed at column offsets after the accumulator via recast_ptr); A/B/SFA/SFB all TMA-loaded
      through ONE PipelineTmaUmma; SFA/SFB copied smem->TMEM (quack.copy_utils.s2t_get_copy_fn)
      then set as tcgen05.Field.SFA/SFB before each K sub-block. UE8M0 128-K blocks map to the
      hardware sf_vec_size=32 by replicating each 128-K exponent across the 4 constituent
      32-element sub-blocks (KF=128). Boundaries cleared: the SF TMA tensor is a rank-3 (MN,K,L)
      atom layout -> slice L before local_tile; TMEM must hold acc+SFA+SFB (allocate
      get_max_tmem_alloc_cols); retrieve_ptr + acc/SFA/SFB TMEM tensors built inside the MMA-warp
      gate after wait_for_alloc (quack ordering). R11/R12 the tile HUNG at runtime; R12 bisected it
      to the SF-augmented consumer_wait (SF TMA loads not satisfying expect_tx). R13 FIX: pass
      filter_zeros=True on the SFA/SFB tma_get_copy_fn (quack does) -- the SF layout has a stride-0
      (broadcast) sf_vec dimension, and without filtering it the SF TMA copy is malformed and never
      delivers its expect_tx bytes (that was the whole hang; it also made the compile ~4x slower).
      With the fix the tile RUNS and is CORRECTNESS-VERIFIED against a NON-uniform per-row/per-block
      reference D[m,n]=sa[m]*sb[n]*(A@B^T) (torch.allclose, max_abs_err ~0), proving the UE8M0
      128-K->4x32 SFA/SFB mapping (SF gmem buffer index for (row r, K-subblock q) =
      16*(r%32)+4*(r//32)+q). Note: for MF=NF=128/CtaGroup.ONE, round_up(128,128)=128 so quack's
      separate tiled_mma_sfb equals the primary -> no separate SFB tiled MMA needed for this shape.
      CACHE PITFALL (must clear before trusting numbers): cute.compile caches kernels under
      /tmp/<user>/cutlass_python_cache and can serve a STALE kernel after edits -- always
      `rm -rf /tmp/<user>/cutlass_python_cache` before validating.
  (9) R14 TASK-SCALE MAPPING: the task passes packed UE8M0 scales (a_s/b_s int32, MN-major, four
      exponent bytes per int32 lane) from per_token/per_block_cast_to_fp8 + DeepGEMM
      transform_sf_into_required_layout. _check_fp8_taskscale generates a 128x128x128 subproblem
      exactly as reference.py does, decodes the REAL packed a_s/b_s to logical per-(row,128-K)
      scales (byte=(packed[0,r,kb//4]>>8*(kb%4))&0xFF; scale=bitcast(byte<<23), mirroring the
      shipped Triton kernel), maps each 128-K exponent across the 4 SF_VEC sub-blocks into the
      CUTLASS SFA/SFB flat layout, runs the tile, and matches sa[m]*sb[n]*(a_fp8@b_fp8^T)
      (torch.allclose, max_abs_err ~0) -> D5B_FP8_TASKSCALE_OK. The task's real packed-scale ->
      CUTLASS SFA/SFB mapping is verified for one 128x128x128 subproblem. Next: E=8 grouping +
      K=6144 (48 128-K-block) mainloop + N=2048 + Mp in {128,256} + device masked_m 128-row
      block-granular write + shape-gated dispatch behind the Triton fallback, then
      evaluate/NCU/integrate before any solution.py promotion.
  (10) R15 SINGLE-EXPERT FULL-SHAPE GEMM (_fp8_expert / _fp8_expert_kernel): Mp=128, K=6144, N=2048.
      A multi-stage (NSTAGE=3) PipelineTmaUmma K-mainloop over 48 128-K tiles -- producer TMA-loads
      A/B/SFA/SFB per K-tile into rotating stages; consumer, per tile, s2t-copies SFA/SFB and MMAs
      the 4 SF_VEC sub-blocks (per-128-K Field.SFA/SFB) into ONE TMEM accumulator (ACCUMULATE across
      all 48 tiles); commit+wait once after the loop. N=2048 handled by grid.x = 16 n-tiles (each CTA
      one 128x128 output tile); F32 epilogue store per n-tile. Full-K CUTLASS SFA/SFB gmem index maps
      (decoded from tile_atom_to_shape_SF): SFA[r,kb,j]=16*(r%32)+4*(r//32)+512*kb+j;
      SFB[n,kb,j]=16*(n%32)+4*((n//32)%4)+24576*(n//128)+512*kb+j. Verified against the task's REAL
      packed UE8M0 scales (torch.allclose, max_abs_err ~0) -> D5B_FP8_EXPERT_OK. Next: E=8 grouping
      (grid over experts) + device masked_m 128-row block-granular write (AC-1.1) + Mp=256 + BF16 out
      + shape-gated dispatch behind the Triton fallback; then evaluate/NCU/integrate.
  (11) R16 E=8 GROUPED GEMM + BF16 OUTPUT (_fp8_expert now grouped): grid (NNT, E)=(16,8); each CTA
      selects expert e=blockIdx.y by slicing the (M/N, K, L=E)-ordered batched tensors
      (mA[None,None,e] etc.; SF is (MN,K,L=E)) and runs the 48-tile K-mainloop for one (128,128)
      output tile. E-grouped CUTLASS SF gmem index maps add the L=E stride (per-expert SF size):
      SFA[e,r,kb,j]=24576*e+16*(r%32)+4*(r//32)+512*kb+j;
      SFB[e,n,kb,j]=393216*e+16*(n%32)+4*((n//32)%4)+24576*(n//128)+512*kb+j. BF16 output: the t2r
      copy loads the F32 TMEM accumulator (tcgen05.ld needs equal bit width), registers are converted
      F32->BF16 via TensorSSA.to(BF16), then stored to a BF16 out. Host passes A/B as (Mp/N,K,E)
      permute views (K stride-1) and out as (Mp,N,E) BF16. Verified for all 8 experts against a
      BF16-rounded per-128-K-block-scaled reference (torch.allclose, max_abs_err ~0.0156 = BF16
      granularity) -> D5B_FP8_GROUPED_OK. Next: device masked_m 128-row block-granular write
      (AC-1.1) + Mp=256 + shape-gated solution.py dispatch behind the Triton fallback; then
      evaluate/NCU/integrate.
  (12) R17 DEVICE masked_m 128-ROW BLOCK-GRANULAR WRITE + Mp=256 (AC-1.1): grid is now
      (NNT, M_TILES, E) with M_TILES=Mp//128 (Mp in {128,256}); each CTA reads masked_m[e] on device
      and computes row_limit=ceil(masked_m[e]/128)*128. The 128-row output block is STORED only if
      m_tile*128 < row_limit; skipped blocks are left byte-identical to the incoming out (the
      epilogue autovec_copy is gated by do_write -- CuTe-DSL forbids an early kernel return, so
      skipped CTAs run harmless compute but never write gmem). General SFA index map for Mp rows:
      SFA[e,r,kb,j]=(Mp//128)*24576*e + 16*(r%32)+4*((r//32)%4)+24576*(r//128) + 512*kb + j.
      _check_fp8_masked (Mp=256, mixed per-expert row limits, sentinel-init out) verifies WRITTEN
      blocks match the BF16-rounded reference (task gate max_abs_err<=0.015625 / matched_ratio>=0.999
      via _task_gate) AND SKIPPED blocks are bitwise-identical to the sentinel -> D5B_FP8_MASKED_OK.
      The R16 grouped check now uses the same tightened _task_gate. Next: shape-gated solution.py
      dispatch behind the Triton fallback; then evaluate/NCU/integrate.
  (13) R18 DEPLOY-AND-MEASURE = HONEST NO-WIN (Triton retained). Built the full deployable path
      (_run_d5b: compile-once per Mp + cached scatter indices + a vectorized, host-sync-free
      packed-UE8M0->CUTLASS-SFA/SFB remap) and benchmarked it vs the shipped Triton run() on the real
      shapes (kda/bench_d5b.py). Result: D5b is CORRECT on all shapes (max_abs 0.01562, matched 1.0)
      but 4-7x SLOWER: full D5b ~285/285/281 us vs Triton ~40/40/67 us (M=1024/2048/4096). Split:
      the tcgen05+TMEM KERNEL alone is ~46 us (Mp=128) / ~77 us (Mp=256) -- already >= Triton
      (~40/67 us) on EVERY shape, so even a zero-cost remap could not win; and the mandatory
      DeepGEMM-packed -> CUTLASS-SFA/SFB scale remap adds ~207 us (a torch scatter of the E*N*K/32
      e8m0 SF buffer). Root cause: this is a tiny launch/overhead-bound problem where the shipped
      Triton kernel wins structurally by FUSING the inline packed-scale decode into a SINGLE launch;
      CUTLASS's block-scaled MMA instead demands pre-laid-out SFA/SFB operands, forcing an extra
      remap that Triton avoids. This confirms the R2/R5 roofline caveat: the Triton win comes from
      lower launch overhead, not compute efficiency the TMEM path can beat here. CONCLUSION: retain
      the Triton WIN as production (solution.py UNCHANGED); D5b is a correct, complete building-block
      library but not a task-level win. Beating Triton would need a persistent, dead-block-skipping
      D5b kernel AND a fused device-side scale remap -- large effort, low expected payoff given the
      kernel is already par-or-slower before any remap.
STRATEGY (R5): `quack` (installed) provides a COMPLETE working CuTe-DSL sm100 GEMM including
a block-scaled path (quack/gemm_sm100.py, gemm_base.py) + a grouped-GEMM template
(torch _inductor cutedsl_grouped_gemm.py). D5b should adapt quack's mainloop/epilogue rather
than hand-craft; independence (AC-2) is preserved (quack != DeepGEMM's grouped-gemm entry).

Run (clear the compile cache first -- see the CACHE PITFALL in boundary (8) -- or numbers are stale:
  rm -rf /tmp/$USER/cutlass_python_cache):
  CUDA_VISIBLE_DEVICES=3 timeout 300 <venv-python> kda/d5b_gemm.py         -> D5B_FP8_BLOCKSCALED_OK + D5B_FP8_TASKSCALE_OK + D5B_FP8_GROUPED_OK + D5B_FP8_MASKED_OK
  CUDA_VISIBLE_DEVICES=3 timeout 180 <venv-python> kda/d5b_gemm.py dense   -> D5B_TCGEN05_TMEM_OK
  CUDA_VISIBLE_DEVICES=3 timeout 180 <venv-python> kda/d5b_gemm.py grouped -> D5B_FP8_GROUPED_OK (E=8, Mp=128, no mask)
  CUDA_VISIBLE_DEVICES=3 timeout 180 <venv-python> kda/d5b_gemm.py masked  -> D5B_FP8_MASKED_OK (E=8, Mp=256, device masked_m block-granular write)
All checks PASS: dense BF16 tile, FP8 block-scaled tile (synthetic + real task scales), the E=8
grouped BF16 GEMM, and the E=8 grouped MASKED GEMM (Mp=256, block-granular write) all match their
torch references. (exit 0 only on success.)
"""
import os
import sys

import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu as nvgpu
from cutlass.cute.nvgpu import tcgen05
import cutlass.cute.nvgpu.cpasync as cpasync
from cutlass.cute.runtime import from_dlpack
import cutlass.utils.blackwell_helpers as bh
import cutlass.utils.blockscaled_layout as bsl
from cutlass.utils.layout import LayoutEnum
from cutlass.pipeline import NamedBarrier, CooperativeGroup, Agent, make_pipeline_state, PipelineUserType
from quack.pipeline import PipelineTmaUmma
from quack.gemm_base import NamedBarrierGemm
import quack.copy_utils as quack_cu  # working sm100 GEMM reference (installed)

BF16 = cutlass.BFloat16
F32 = cutlass.Float32
M, N, K = 128, 128, 64  # one MMA tile
AB_BYTES = M * K * 2 + N * K * 2  # bytes TMA will land in smem (bf16 = 2 bytes)

# --- FP8 block-scaled tile (R11) ---
E4M3 = cutlass.Float8E4M3FN     # A/B operands
E8M0 = cutlass.Float8E8M0FNU    # scale factors (UE8M0)
SF_VEC = 32                      # hardware block-scaled MMA scale-vector size (f8 = 32)
MF, NF, KF = 128, 128, 128       # FP8 tile: KF=128 = one DeepGEMM 128-K block = 4 x SF_VEC(32) sub-blocks
# tx_count for the pipeline = A + B + SFA + SFB smem bytes (e4m3/e8m0 = 1 byte each):
FP8_AB_SF_BYTES = MF * KF + NF * KF + (MF * KF // SF_VEC) + (NF * KF // SF_VEC)  # 16384+16384+512+512
# Diagnostic toggle (R12): when set, skip the SFA/SFB smem->TMEM s2t copies + Field.SFA/SFB sets
# in the MMA warp to isolate whether the runtime hang is in the SF-copy/Field path.
_FP8_SKIP_S2T = os.environ.get("FP8_SKIP_S2T") == "1"
# Diagnostic toggle (R12): when set, skip the SFA/SFB TMA loads in the producer and drop tx_count
# to A+B only, to isolate whether the hang is in the SF-augmented consumer_wait (pipeline barrier).
_FP8_SKIP_SF_LOAD = os.environ.get("FP8_SKIP_SF_LOAD") == "1"
_FP8_TX_BYTES = (MF * KF + NF * KF) if _FP8_SKIP_SF_LOAD else FP8_AB_SF_BYTES

# --- R15 single-expert full-shape GEMM (K=6144, N=2048, Mp=128) ---
K_FULL, N_FULL = 6144, 2048        # one expert's real K and N
NKT = K_FULL // KF                 # 48 128-K tiles (the pipelined K-mainloop length)
NNT = N_FULL // NF                 # 16 128-N tiles (grid over N)
NSTAGE = 3                         # AB pipeline stages for the K-mainloop
E_EXP = 8                          # R16: number of experts (grouped grid over experts)
# Per-K-tile TMA bytes (one 128-K tile of A + B + SFA + SFB); tx_count for the multi-stage pipeline:
FP8_TILE_TX_BYTES = MF * KF + NF * KF + (MF * KF // SF_VEC) + (NF * KF // SF_VEC)  # == FP8_AB_SF_BYTES


@cute.kernel
def _tile_kernel(tma_a: cute.CopyAtom, tma_b: cute.CopyAtom,
                 mA: cute.Tensor, mB: cute.Tensor, gD: cute.Tensor,
                 tiled_mma: cute.TiledMma):
    tidx, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    # Build the swizzled smem layouts INSIDE the kernel region (from tiled_mma, a proper
    # kernel arg) so the composed-layout values are region-local. Passing them as constexpr
    # args triggers cute.crd2idx/composed_get_inner "value defined outside the region"
    # errors. Then split: affine base (.outer) is the layout, swizzle (.inner) passed
    # separately -> make_fragment_A yields an AFFINE MMA operand (quack line 983 pattern).
    sA_layout = bh.make_smem_layout_a(tiled_mma, (M, N, K), BF16, 1)
    sB_layout = bh.make_smem_layout_b(tiled_mma, (M, N, K), BF16, 1)
    sA = smem.allocate_tensor(BF16, sA_layout.outer, byte_alignment=1024, swizzle=sA_layout.inner)
    sB = smem.allocate_tensor(BF16, sB_layout.outer, byte_alignment=1024, swizzle=sB_layout.inner)
    tmem_holder = smem.allocate_array(cutlass.Int32, 1)
    # AB pipeline barrier storage: 2*num_stages Int64 mbarriers (full + empty). num_stages=1.
    ab_mbar = smem.allocate_array(cutlass.Int64, 2)
    mbar_mma = smem.allocate_array(cutlass.Int64, 1)  # MMA (accumulator) completion (same-warp)
    warp_idx = cute.arch.make_warp_uniform(tidx // 32)
    MMA_WARP = 1  # warp 0 = TMA/allocator warp, warp 1 = MMA warp (quack-style roles)

    # --- TMEM allocator + retrieve NamedBarrier (quack line 970) ---
    tmem_barrier = NamedBarrier(barrier_id=int(NamedBarrierGemm.TmemPtr), num_threads=64)
    tmem = cutlass.utils.TmemAllocator(
        tmem_holder, barrier_for_retrieve=tmem_barrier, allocator_warp_id=0, is_two_cta=False)

    # --- AB pipeline: quack.pipeline.PipelineTmaUmma (TMA-warp PRODUCER -> MMA-warp CONSUMER).
    #     This REPLACES the R9 raw mbar_ld handshake that deadlocked. create(defer_sync=False)
    #     inits the full/empty mbarriers (warp 0) + mbarrier_init_fence + agent_sync(ThreadBlock),
    #     so it must be called by ALL threads in the block before any warp gating. tx_count is
    #     baked into the full barrier: producer_acquire does arrive_and_expect_tx(AB_BYTES). ---
    ab_pipeline = PipelineTmaUmma.create(
        num_stages=1,
        producer_group=CooperativeGroup(Agent.Thread, 1),
        consumer_group=CooperativeGroup(Agent.Thread, 1),
        tx_count=AB_BYTES,
        barrier_storage=ab_mbar,
        cta_layout_vmnk=None,  # single CTA -> is_leader_cta=True, CtaGroup.ONE, no mcast
        defer_sync=False,
    )
    with cute.arch.elect_one():
        cute.arch.mbarrier_init(mbar_mma, 1)
    cute.arch.barrier()  # publish mbar_mma init to the whole block
    # Producers start with an empty buffer + flipped phase bit = 1; consumers start at phase 0.
    ab_producer_state = make_pipeline_state(PipelineUserType.Producer, 1)
    ab_consumer_state = make_pipeline_state(PipelineUserType.Consumer, 1)

    # --- shared tensor/partition setup (all warps compute the same constexpr views) ---
    thr_mma = tiled_mma.get_slice(0)
    sA0 = sA[(None, None, None, 0)]
    sB0 = sB[(None, None, None, 0)]
    acc_shape = tiled_mma.partition_shape_C((M, N))
    tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)

    # --- TMEM alloc: allocate() self-gates the tcgen05.alloc to warp 0 but tracks the column
    #     count on the (common) allocator object, so it must be UNGATED (gating it inside
    #     `if warp_idx==0` mutates a reconstructed copy and free() then sees 0 columns).
    #     wait_for_alloc hits the 64-thread retrieve NamedBarrier, so ONLY the 2 MMA-path warps
    #     (0,1) may call it; the epilogue warps (2,3) pick up the ptr after the post-MMA sync. ---
    tmem.allocate(128)
    if warp_idx < 2:
        tmem.wait_for_alloc()

    # --- Producer: TMA warp (warp 0) issues the cp.async.bulk.tensor load through the pipeline ---
    if warp_idx == 0:
        gA_mk = cute.local_tile(mA, cute.select((M, N, K), [0, 2]), (0, None))
        gB_nk = cute.local_tile(mB, cute.select((M, N, K), [1, 2]), (0, None))
        tCgA = thr_mma.partition_A(gA_mk)
        tCgB = thr_mma.partition_B(gB_nk)
        copy_A, _, _ = quack_cu.tma_get_copy_fn(
            tma_a, 0, cute.make_layout(1), src_tensor=tCgA, dst_tensor=sA0, single_stage=True)
        copy_B, _, _ = quack_cu.tma_get_copy_fn(
            tma_b, 0, cute.make_layout(1), src_tensor=tCgB, dst_tensor=sB0, single_stage=True)
        # producer_acquire: wait buffer empty + arrive_and_expect_tx(AB_BYTES) on the full barrier.
        ab_pipeline.producer_acquire(ab_producer_state)
        tma_bar_ptr = ab_pipeline.producer_get_barrier(ab_producer_state)
        copy_A(tma_bar_ptr=tma_bar_ptr)
        copy_B(tma_bar_ptr=tma_bar_ptr)
        ab_producer_state.advance()  # producer_commit is a noop for TMA (TMA updates tx itself)

    # --- Consumer: MMA warp (warp 1) waits AB-full, runs the tcgen05 MMA into TMEM ---
    if warp_idx == MMA_WARP:
        acc_tmem_ptr = tmem.retrieve_ptr(F32)
        tAcc = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
        tCrA = tiled_mma.make_fragment_A(sA0)
        tCrB = tiled_mma.make_fragment_B(sB0)
        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        # consumer_wait: block until the full barrier flips (TMA load has landed in smem).
        ab_pipeline.consumer_wait(ab_consumer_state)
        num_k_blocks = cute.size(tCrA, mode=[2])
        for k_blk in cutlass.range(num_k_blocks, unroll_full=True):
            cute.gemm(tiled_mma, tAcc, tCrA[(None, None, k_blk)], tCrB[(None, None, k_blk)], tAcc)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
        # Signal MMA (accumulator-write) completion on a same-warp mbarrier for the epilogue,
        # then async-release the smem buffer to the producer (UMMA arrive on the empty barrier).
        with cute.arch.elect_one():
            tcgen05.commit(mbar_mma, None, tcgen05.CtaGroup.ONE)
        ab_pipeline.consumer_release(ab_consumer_state)
        ab_consumer_state.advance()
        cute.arch.mbarrier_wait(mbar_mma, 0)  # accumulator is now readable from TMEM

    # --- full-block sync: all 128 threads wait until the MMA has written the TMEM accumulator ---
    cute.arch.barrier()

    # --- Epilogue: TMEM accumulator -> registers -> gmem gD, on ALL 128 threads. The tcgen05
    #     TMEM-load atom is warpgroup-wide (TMEM's 128-lane organization), so this needs 128
    #     threads. get_tmem_load_op picks epi_tile=(128,32); the (M,N) tile splits into EPI_N=4
    #     N-subtiles. partition_S gives each thread its TMEM source; partition_D of gD (same
    #     logical (m,n) tile) gives the matching gmem addresses -> t2r load then a plain
    #     register->gmem copy stores the correct element per thread. ---
    epi_tile = bh.compute_epilogue_tile_shape((M, N, K), False, LayoutEnum.ROW_MAJOR, F32)
    copy_atom_t2r = bh.get_tmem_load_op((M, N, K), LayoutEnum.ROW_MAJOR, F32, F32, epi_tile, False)
    acc_ptr_epi = tmem.retrieve_ptr(F32)
    tAcc_full = cute.make_tensor(acc_ptr_epi, tCtAcc_fake.layout)
    tAcc_epi = cute.flat_divide(tAcc_full[((None, None), 0, 0)], epi_tile)  # (ET_M, ET_N, EPI_M, EPI_N)
    tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0)])
    thr_copy = tiled_copy_t2r.get_slice(tidx)
    tTR_tAcc = thr_copy.partition_S(tAcc_epi)          # (T2R, T2R_M, T2R_N, EPI_M, EPI_N)
    gD_epi = cute.flat_divide(gD, epi_tile)            # (ET_M, ET_N, EPI_M, EPI_N)
    tTR_gD = thr_copy.partition_D(gD_epi)              # (T2R, T2R_M, T2R_N, EPI_M, EPI_N)
    # Register fragment must be sized from the DEST (register) layout, not the TMEM source
    # partition (whose per-thread view carries the 128-lane TMEM addressing) -- quack builds it
    # from partition_D. The t2r copy internally maps the TMEM source into these registers.
    tTR_rAcc = cute.make_fragment_like(tTR_gD[(None, None, None, 0, 0)])
    epi_m = cute.size(tAcc_epi, mode=[2])
    epi_n = cute.size(tAcc_epi, mode=[3])
    for mi in cutlass.range(epi_m, unroll_full=True):
        for ni in cutlass.range(epi_n, unroll_full=True):
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, mi, ni)], tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()  # tcgen05.ld is async; wait before using regs
            cute.autovec_copy(tTR_rAcc, tTR_gD[(None, None, None, mi, ni)])

    # --- TMEM dealloc (fixes cudaErrorTensorMemoryLeak). The 128-thread barrier sequences the
    #     free AFTER every epilogue TMEM read; relinquish/free self-gate to warp 0. ---
    cute.arch.barrier()
    tmem.relinquish_alloc_permit()
    tmem.free(acc_ptr_epi, 128)


@cute.jit
def _tile(mA: cute.Tensor, mB: cute.Tensor, gD: cute.Tensor):
    tiled_mma = bh.make_trivial_tiled_mma(
        BF16, BF16, nvgpu.OperandMajorMode.K, nvgpu.OperandMajorMode.K,
        F32, tcgen05.CtaGroup.ONE, (M, N))
    sA_layout = bh.make_smem_layout_a(tiled_mma, (M, N, K), BF16, 1)
    sB_layout = bh.make_smem_layout_b(tiled_mma, (M, N, K), BF16, 1)
    # MMA-aware TMA atoms (quack/gemm_sm100.py pattern): make_tiled_tma_atom_A/_B take the
    # mma_tiler + tiled_mma so the MMA-partitioned swizzled smem layout is handled (the
    # generic cpasync.make_tiled_tma_atom wants a CTA-tile-shaped smem and fails the
    # top-level-shape-equivalence check — the R4 boundary).
    a_op = bh.cluster_shape_to_tma_atom_A((1, 1, 1), tiled_mma.thr_id)
    b_op = bh.cluster_shape_to_tma_atom_B((1, 1, 1), tiled_mma.thr_id)
    sA_ns = cute.slice_(sA_layout, (None, None, None, 0))
    sB_ns = cute.slice_(sB_layout, (None, None, None, 0))
    tma_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(a_op, mA, sA_ns, (M, N, K), tiled_mma, None)
    tma_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(b_op, mB, sB_ns, (M, N, K), tiled_mma, None)
    _tile_kernel(tma_a, tma_b, tma_tensor_a, tma_tensor_b, gD, tiled_mma).launch(
        grid=[1, 1, 1], block=[128, 1, 1])  # warp 0=TMA/alloc, warp 1=MMA, all 4=epilogue warpgroup


@cute.kernel
def _fp8_tile_kernel(tma_a: cute.CopyAtom, tma_b: cute.CopyAtom,
                     tma_sfa: cute.CopyAtom, tma_sfb: cute.CopyAtom,
                     mA: cute.Tensor, mB: cute.Tensor, mSFA: cute.Tensor, mSFB: cute.Tensor,
                     gD: cute.Tensor, tiled_mma: cute.TiledMma):
    # FP8 (e4m3) block-scaled tcgen05 MMA into a TMEM accumulator. Extends the dense BF16 tile
    # (R10) with e8m0 SFA/SFB scale operands: TMA-load A/B/SFA/SFB through one PipelineTmaUmma,
    # copy SFA/SFB smem->TMEM, and set tcgen05.Field.SFA/SFB per K sub-block before each cute.gemm.
    tidx, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    a_layout = bh.make_smem_layout_a(tiled_mma, (MF, NF, KF), E4M3, 1)
    b_layout = bh.make_smem_layout_b(tiled_mma, (MF, NF, KF), E4M3, 1)
    sfa_layout = bsl.make_smem_layout_sfa(tiled_mma, (MF, NF, KF), SF_VEC, 1)
    sfb_layout = bsl.make_smem_layout_sfb(tiled_mma, (MF, NF, KF), SF_VEC, 1)
    sA = smem.allocate_tensor(E4M3, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
    sB = smem.allocate_tensor(E4M3, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner)
    sSFA = smem.allocate_tensor(E8M0, sfa_layout, byte_alignment=128)  # SF smem: unswizzled
    sSFB = smem.allocate_tensor(E8M0, sfb_layout, byte_alignment=128)
    tmem_holder = smem.allocate_array(cutlass.Int32, 1)
    ab_mbar = smem.allocate_array(cutlass.Int64, 2)
    mbar_mma = smem.allocate_array(cutlass.Int64, 1)
    warp_idx = cute.arch.make_warp_uniform(tidx // 32)
    MMA_WARP = 1

    tmem_barrier = NamedBarrier(barrier_id=int(NamedBarrierGemm.TmemPtr), num_threads=64)
    tmem = cutlass.utils.TmemAllocator(
        tmem_holder, barrier_for_retrieve=tmem_barrier, allocator_warp_id=0, is_two_cta=False)

    ab_pipeline = PipelineTmaUmma.create(
        num_stages=1,
        producer_group=CooperativeGroup(Agent.Thread, 1),
        consumer_group=CooperativeGroup(Agent.Thread, 1),
        tx_count=_FP8_TX_BYTES,  # A + B [+ SFA + SFB unless diagnostic skip]
        barrier_storage=ab_mbar,
        cta_layout_vmnk=None,
        defer_sync=False,
    )
    with cute.arch.elect_one():
        cute.arch.mbarrier_init(mbar_mma, 1)
    cute.arch.barrier()
    ab_producer_state = make_pipeline_state(PipelineUserType.Producer, 1)
    ab_consumer_state = make_pipeline_state(PipelineUserType.Consumer, 1)

    thr_mma = tiled_mma.get_slice(0)
    sA0 = sA[(None, None, None, 0)]
    sB0 = sB[(None, None, None, 0)]
    sSFA0 = sSFA[(None, None, None, 0)]
    sSFB0 = sSFB[(None, None, None, 0)]
    acc_shape = tiled_mma.partition_shape_C((MF, NF))
    tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)

    # TMEM: allocate the max columns so the accumulator + SFA + SFB all fit. allocate() is ungated
    # (self-gates the tcgen05 op to warp 0 but tracks the column count on the shared object); only
    # the participating warps (0 = TMA/allocator, 1 = MMA) wait on the retrieve barrier. The
    # retrieve_ptr + acc/SFA/SFB TMEM-tensor construction happen INSIDE the MMA-warp gate below
    # (after wait_for_alloc), matching quack -- doing them ungated lets warps 2/3 read the alloc
    # result before the barrier and deadlocks.
    max_cols = cute.arch.get_max_tmem_alloc_cols("sm_100")
    tmem.allocate(max_cols)
    if warp_idx < 2:
        tmem.wait_for_alloc()

    # Producer: TMA warp loads A, B, SFA, SFB through the single pipeline barrier.
    if warp_idx == 0:
        gA = cute.local_tile(mA, cute.select((MF, NF, KF), [0, 2]), (0, None))
        gB = cute.local_tile(mB, cute.select((MF, NF, KF), [1, 2]), (0, None))
        # SF TMA tensors are rank-3 (MN, K, L=1) atom layouts -> slice the L mode before tiling.
        gSFA = cute.local_tile(mSFA[(None, None, 0)], cute.select((MF, NF, KF), [0, 2]), (0, None))
        gSFB = cute.local_tile(mSFB[(None, None, 0)], cute.select((MF, NF, KF), [1, 2]), (0, None))
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCgSFA = thr_mma.partition_A(gSFA)
        tCgSFB = thr_mma.partition_B(gSFB)
        copy_A, _, _ = quack_cu.tma_get_copy_fn(
            tma_a, 0, cute.make_layout(1), src_tensor=tCgA, dst_tensor=sA0, single_stage=True)
        copy_B, _, _ = quack_cu.tma_get_copy_fn(
            tma_b, 0, cute.make_layout(1), src_tensor=tCgB, dst_tensor=sB0, single_stage=True)
        # filter_zeros=True (as quack does for SF): the SF layout carries a stride-0 (broadcast)
        # sf_vec dimension; without filtering it the TMA copy is malformed and never delivers its
        # expect_tx bytes -> the R12 consumer_wait hang. (For MF=NF=128, CtaGroup.ONE the SFB tiled
        # MMA equals the primary since round_up(128,128)=128, so no separate tiled_mma_sfb needed.)
        copy_SFA, _, _ = quack_cu.tma_get_copy_fn(
            tma_sfa, 0, cute.make_layout(1), src_tensor=tCgSFA, dst_tensor=sSFA0,
            filter_zeros=True, single_stage=True)
        copy_SFB, _, _ = quack_cu.tma_get_copy_fn(
            tma_sfb, 0, cute.make_layout(1), src_tensor=tCgSFB, dst_tensor=sSFB0,
            filter_zeros=True, single_stage=True)
        ab_pipeline.producer_acquire(ab_producer_state)
        tbar = ab_pipeline.producer_get_barrier(ab_producer_state)
        copy_A(tma_bar_ptr=tbar)
        copy_B(tma_bar_ptr=tbar)
        if cutlass.const_expr(not _FP8_SKIP_SF_LOAD):
            copy_SFA(tma_bar_ptr=tbar)
            copy_SFB(tma_bar_ptr=tbar)
        ab_producer_state.advance()

    # Consumer: MMA warp copies SFA/SFB smem->TMEM, then runs the block-scaled tcgen05 MMA.
    if warp_idx == MMA_WARP:
        # Retrieve the TMEM ptr + build acc/SFA/SFB tensors HERE (after wait_for_alloc), per quack.
        # SFA/SFB share the TMEM allocation at column offsets after the accumulator.
        acc_ptr = tmem.retrieve_ptr(F32)
        tAcc = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
        acc_col = tcgen05.find_tmem_tensor_col_offset(tAcc)
        tCtSFA_layout = bsl.make_tmem_layout_sfa(
            tiled_mma, (MF, NF, KF), SF_VEC, cute.slice_(sfa_layout, (None, None, None, 0)))
        tCtSFA = cute.make_tensor(cute.recast_ptr(acc_ptr + acc_col, dtype=E8M0), tCtSFA_layout)
        sfa_col = tcgen05.find_tmem_tensor_col_offset(tCtSFA)
        tCtSFB_layout = bsl.make_tmem_layout_sfb(
            tiled_mma, (MF, NF, KF), SF_VEC, cute.slice_(sfb_layout, (None, None, None, 0)))
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(acc_ptr + acc_col + sfa_col, dtype=E8M0), tCtSFB_layout)
        tCrA = tiled_mma.make_fragment_A(sA0)
        tCrB = tiled_mma.make_fragment_B(sB0)
        copy_s2t_sfa = quack_cu.s2t_get_copy_fn(sSFA, tCtSFA, tcgen05.CtaGroup.ONE)
        copy_s2t_sfb = quack_cu.s2t_get_copy_fn(sSFB, tCtSFB, tcgen05.CtaGroup.ONE)
        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        ab_pipeline.consumer_wait(ab_consumer_state)
        if cutlass.const_expr(not _FP8_SKIP_S2T):
            copy_s2t_sfa(0)
            copy_s2t_sfb(0)
        num_k = cute.size(tCrA, mode=[2])
        for kb in cutlass.range(num_k, unroll_full=True):  # quack unrolls the block-scaled k-loop
            if cutlass.const_expr(not _FP8_SKIP_S2T):
                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kb)].iterator)
                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kb)].iterator)
            cute.gemm(tiled_mma, tAcc, tCrA[(None, None, kb)], tCrB[(None, None, kb)], tAcc)
            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
        with cute.arch.elect_one():
            tcgen05.commit(mbar_mma, None, tcgen05.CtaGroup.ONE)
        ab_pipeline.consumer_release(ab_consumer_state)
        ab_consumer_state.advance()
        cute.arch.mbarrier_wait(mbar_mma, 0)

    cute.arch.barrier()
    # Epilogue: TMEM accumulator -> registers -> gmem (identical to the dense tile).
    epi_tile = bh.compute_epilogue_tile_shape((MF, NF, KF), False, LayoutEnum.ROW_MAJOR, F32)
    copy_atom_t2r = bh.get_tmem_load_op((MF, NF, KF), LayoutEnum.ROW_MAJOR, F32, F32, epi_tile, False)
    acc_ptr_epi = tmem.retrieve_ptr(F32)
    tAcc_full = cute.make_tensor(acc_ptr_epi, tCtAcc_fake.layout)
    tAcc_epi = cute.flat_divide(tAcc_full[((None, None), 0, 0)], epi_tile)
    tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0)])
    thr_copy = tiled_copy_t2r.get_slice(tidx)
    tTR_tAcc = thr_copy.partition_S(tAcc_epi)
    gD_epi = cute.flat_divide(gD, epi_tile)
    tTR_gD = thr_copy.partition_D(gD_epi)
    tTR_rAcc = cute.make_fragment_like(tTR_gD[(None, None, None, 0, 0)])
    epi_m = cute.size(tAcc_epi, mode=[2])
    epi_n = cute.size(tAcc_epi, mode=[3])
    for mi in cutlass.range(epi_m, unroll_full=True):
        for ni in cutlass.range(epi_n, unroll_full=True):
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, mi, ni)], tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            cute.autovec_copy(tTR_rAcc, tTR_gD[(None, None, None, mi, ni)])
    cute.arch.barrier()
    tmem.relinquish_alloc_permit()
    tmem.free(acc_ptr_epi, max_cols)


@cute.jit
def _fp8_tile(mA: cute.Tensor, mB: cute.Tensor, mSFA_flat: cute.Tensor, mSFB_flat: cute.Tensor,
              gD: cute.Tensor):
    tiled_mma = bh.make_blockscaled_trivial_tiled_mma(
        E4M3, E4M3, nvgpu.OperandMajorMode.K, nvgpu.OperandMajorMode.K,
        E8M0, SF_VEC, tcgen05.CtaGroup.ONE, (MF, NF))
    a_layout = bh.make_smem_layout_a(tiled_mma, (MF, NF, KF), E4M3, 1)
    b_layout = bh.make_smem_layout_b(tiled_mma, (MF, NF, KF), E4M3, 1)
    sfa_layout = bsl.make_smem_layout_sfa(tiled_mma, (MF, NF, KF), SF_VEC, 1)
    sfb_layout = bsl.make_smem_layout_sfb(tiled_mma, (MF, NF, KF), SF_VEC, 1)
    a_op = bh.cluster_shape_to_tma_atom_A((1, 1, 1), tiled_mma.thr_id)
    b_op = bh.cluster_shape_to_tma_atom_B((1, 1, 1), tiled_mma.thr_id)
    tma_a, tta = cute.nvgpu.make_tiled_tma_atom_A(
        a_op, mA, cute.slice_(a_layout, (None, None, None, 0)), (MF, NF, KF), tiled_mma, None)
    tma_b, ttb = cute.nvgpu.make_tiled_tma_atom_B(
        b_op, mB, cute.slice_(b_layout, (None, None, None, 0)), (MF, NF, KF), tiled_mma, None)
    # SF gmem tensors: reinterpret the flat e8m0 buffers with the CUTLASS SF atom layout.
    sfa_glayout = bsl.tile_atom_to_shape_SF((MF, KF, 1), SF_VEC)
    sfb_glayout = bsl.tile_atom_to_shape_SF((NF, KF, 1), SF_VEC)
    mSFA = cute.make_tensor(mSFA_flat.iterator, sfa_glayout)
    mSFB = cute.make_tensor(mSFB_flat.iterator, sfb_glayout)
    sfa_op = bh.cluster_shape_to_tma_atom_A((1, 1, 1), tiled_mma.thr_id)
    sfb_op = bh.cluster_shape_to_tma_atom_SFB((1, 1, 1), tiled_mma.thr_id)
    tma_sfa, ttsfa = cute.nvgpu.make_tiled_tma_atom_A(
        sfa_op, mSFA, cute.slice_(sfa_layout, (None, None, None, 0)), (MF, NF, KF), tiled_mma, None,
        internal_type=cutlass.Int16)
    tma_sfb, ttsfb = cute.nvgpu.make_tiled_tma_atom_B(
        sfb_op, mSFB, cute.slice_(sfb_layout, (None, None, None, 0)), (MF, NF, KF), tiled_mma, None,
        internal_type=cutlass.Int16)
    _fp8_tile_kernel(tma_a, tma_b, tma_sfa, tma_sfb, tta, ttb, ttsfa, ttsfb, gD, tiled_mma).launch(
        grid=[1, 1, 1], block=[128, 1, 1])


@cute.kernel
def _fp8_expert_kernel(tma_a: cute.CopyAtom, tma_b: cute.CopyAtom,
                       tma_sfa: cute.CopyAtom, tma_sfb: cute.CopyAtom,
                       mA: cute.Tensor, mB: cute.Tensor, mSFA: cute.Tensor, mSFB: cute.Tensor,
                       gD: cute.Tensor, mMask: cute.Tensor, tiled_mma: cute.TiledMma):
    # E=8 grouped masked block-scaled GEMM (Mp x N=2048 x K=6144), Mp in {128,256}. grid
    # (NNT, M_TILES, E): each CTA computes one (128,128) output tile at (m_tile, n_tile) for expert e
    # over the 48 128-K tiles (multi-stage K-mainloop, per-128-K SFA/SFB), storing BF16.
    # R17: device masked_m 128-row block-granular write -- skip (leave out untouched) any 128-row
    # block at/after row_limit = ceil(masked_m[e]/128)*128 (AC-1.1).
    tidx, _, _ = cute.arch.thread_idx()
    n_tile, m_tile, e = cute.arch.block_idx()
    valid = mMask[e]
    row_limit = ((valid + 127) // 128) * 128     # ceil(masked_m[e]/128)*128
    # AC-1.1: only STORE this 128-row block if it is within row_limit; blocks at/after row_limit are
    # left byte-identical to the incoming out (the epilogue store is gated by do_write). CuTe-DSL
    # forbids an early kernel return, so skipped CTAs still run the (harmless) compute + TMEM
    # alloc/free but never write gmem. (Skipping the dead-block compute is a later perf lever.)
    do_write = m_tile * MF < row_limit
    mA = mA[(None, None, e)]     # (Mp, K)
    mB = mB[(None, None, e)]     # (N, K)
    mSFA = mSFA[(None, None, e)]  # (Mp-SF, K-SF)
    mSFB = mSFB[(None, None, e)]  # (N-SF, K-SF)
    gD = gD[(None, None, e)]     # (Mp, N)
    smem = cutlass.utils.SmemAllocator()
    a_layout = bh.make_smem_layout_a(tiled_mma, (MF, NF, KF), E4M3, NSTAGE)
    b_layout = bh.make_smem_layout_b(tiled_mma, (MF, NF, KF), E4M3, NSTAGE)
    sfa_layout = bsl.make_smem_layout_sfa(tiled_mma, (MF, NF, KF), SF_VEC, NSTAGE)
    sfb_layout = bsl.make_smem_layout_sfb(tiled_mma, (MF, NF, KF), SF_VEC, NSTAGE)
    sA = smem.allocate_tensor(E4M3, a_layout.outer, byte_alignment=1024, swizzle=a_layout.inner)
    sB = smem.allocate_tensor(E4M3, b_layout.outer, byte_alignment=1024, swizzle=b_layout.inner)
    sSFA = smem.allocate_tensor(E8M0, sfa_layout, byte_alignment=128)
    sSFB = smem.allocate_tensor(E8M0, sfb_layout, byte_alignment=128)
    tmem_holder = smem.allocate_array(cutlass.Int32, 1)
    ab_mbar = smem.allocate_array(cutlass.Int64, 2 * NSTAGE)
    mbar_mma = smem.allocate_array(cutlass.Int64, 1)
    warp_idx = cute.arch.make_warp_uniform(tidx // 32)
    MMA_WARP = 1

    tmem_barrier = NamedBarrier(barrier_id=int(NamedBarrierGemm.TmemPtr), num_threads=64)
    tmem = cutlass.utils.TmemAllocator(
        tmem_holder, barrier_for_retrieve=tmem_barrier, allocator_warp_id=0, is_two_cta=False)
    ab_pipeline = PipelineTmaUmma.create(
        num_stages=NSTAGE,
        producer_group=CooperativeGroup(Agent.Thread, 1),
        consumer_group=CooperativeGroup(Agent.Thread, 1),
        tx_count=FP8_TILE_TX_BYTES,
        barrier_storage=ab_mbar,
        cta_layout_vmnk=None,
        defer_sync=False,
    )
    with cute.arch.elect_one():
        cute.arch.mbarrier_init(mbar_mma, 1)
    cute.arch.barrier()
    ab_producer_state = make_pipeline_state(PipelineUserType.Producer, NSTAGE)
    ab_consumer_state = make_pipeline_state(PipelineUserType.Consumer, NSTAGE)

    thr_mma = tiled_mma.get_slice(0)
    acc_shape = tiled_mma.partition_shape_C((MF, NF))
    tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)

    max_cols = cute.arch.get_max_tmem_alloc_cols("sm_100")
    tmem.allocate(max_cols)
    if warp_idx < 2:
        tmem.wait_for_alloc()

    # Producer: TMA warp loads A/B/SFA/SFB for each of the 48 K-tiles into the rotating stages.
    if warp_idx == 0:
        gA = cute.local_tile(mA, cute.select((MF, NF, KF), [0, 2]), (m_tile, None))   # (M-tile,128,NKT)
        gB = cute.local_tile(mB, cute.select((MF, NF, KF), [1, 2]), (n_tile, None))  # (N-tile,128,NKT)
        gSFA = cute.local_tile(mSFA, cute.select((MF, NF, KF), [0, 2]), (m_tile, None))
        gSFB = cute.local_tile(mSFB, cute.select((MF, NF, KF), [1, 2]), (n_tile, None))
        tCgA = thr_mma.partition_A(gA)
        tCgB = thr_mma.partition_B(gB)
        tCgSFA = thr_mma.partition_A(gSFA)
        tCgSFB = thr_mma.partition_B(gSFB)
        copy_A, _, _ = quack_cu.tma_get_copy_fn(tma_a, 0, cute.make_layout(1), src_tensor=tCgA, dst_tensor=sA)
        copy_B, _, _ = quack_cu.tma_get_copy_fn(tma_b, 0, cute.make_layout(1), src_tensor=tCgB, dst_tensor=sB)
        copy_SFA, _, _ = quack_cu.tma_get_copy_fn(
            tma_sfa, 0, cute.make_layout(1), src_tensor=tCgSFA, dst_tensor=sSFA, filter_zeros=True)
        copy_SFB, _, _ = quack_cu.tma_get_copy_fn(
            tma_sfb, 0, cute.make_layout(1), src_tensor=tCgSFB, dst_tensor=sSFB, filter_zeros=True)
        for kt in cutlass.range(NKT, unroll=1):
            stage = ab_producer_state.index
            ab_pipeline.producer_acquire(ab_producer_state)
            tbar = ab_pipeline.producer_get_barrier(ab_producer_state)
            copy_A(kt, stage, tma_bar_ptr=tbar)
            copy_B(kt, stage, tma_bar_ptr=tbar)
            copy_SFA(kt, stage, tma_bar_ptr=tbar)
            copy_SFB(kt, stage, tma_bar_ptr=tbar)
            ab_producer_state.advance()

    # Consumer: MMA warp accumulates all 48 K-tiles into one TMEM accumulator (per-128-K SFA/SFB).
    if warp_idx == MMA_WARP:
        acc_ptr = tmem.retrieve_ptr(F32)
        tAcc = cute.make_tensor(acc_ptr, tCtAcc_fake.layout)
        acc_col = tcgen05.find_tmem_tensor_col_offset(tAcc)
        tCtSFA_layout = bsl.make_tmem_layout_sfa(
            tiled_mma, (MF, NF, KF), SF_VEC, cute.slice_(sfa_layout, (None, None, None, 0)))
        tCtSFA = cute.make_tensor(cute.recast_ptr(acc_ptr + acc_col, dtype=E8M0), tCtSFA_layout)
        sfa_col = tcgen05.find_tmem_tensor_col_offset(tCtSFA)
        tCtSFB_layout = bsl.make_tmem_layout_sfb(
            tiled_mma, (MF, NF, KF), SF_VEC, cute.slice_(sfb_layout, (None, None, None, 0)))
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(acc_ptr + acc_col + sfa_col, dtype=E8M0), tCtSFB_layout)
        tCrA = tiled_mma.make_fragment_A(sA)   # (MMA, MMA_M, MMA_K, STAGE)
        tCrB = tiled_mma.make_fragment_B(sB)
        copy_s2t_sfa = quack_cu.s2t_get_copy_fn(sSFA, tCtSFA, tcgen05.CtaGroup.ONE)
        copy_s2t_sfb = quack_cu.s2t_get_copy_fn(sSFB, tCtSFB, tcgen05.CtaGroup.ONE)
        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        num_kblk = cute.size(tCrA, mode=[2])   # 4 (= 128-K / SF_VEC 32)
        for kt in cutlass.range(NKT, unroll=1):
            stage = ab_consumer_state.index
            ab_pipeline.consumer_wait(ab_consumer_state)
            copy_s2t_sfa(stage)
            copy_s2t_sfb(stage)
            for kb in cutlass.range(num_kblk, unroll_full=True):
                tiled_mma.set(tcgen05.Field.SFA, tCtSFA[(None, None, kb)].iterator)
                tiled_mma.set(tcgen05.Field.SFB, tCtSFB[(None, None, kb)].iterator)
                cute.gemm(tiled_mma, tAcc, tCrA[(None, None, kb, stage)],
                          tCrB[(None, None, kb, stage)], tAcc)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
            ab_pipeline.consumer_release(ab_consumer_state)
            ab_consumer_state.advance()
        with cute.arch.elect_one():
            tcgen05.commit(mbar_mma, None, tcgen05.CtaGroup.ONE)   # commit all 48 accumulations
        cute.arch.mbarrier_wait(mbar_mma, 0)

    cute.arch.barrier()
    # Epilogue: TMEM accumulator (F32) -> registers -> gmem BF16 for this CTA's (128,128) N-tile.
    # t2r loads the F32 TMEM accumulator (tcgen05.ld needs equal bit width), then registers are
    # converted to BF16 and stored to the BF16 output. epi_tile/atom use BF16 for the store tiling.
    epi_tile = bh.compute_epilogue_tile_shape((MF, NF, KF), False, LayoutEnum.ROW_MAJOR, BF16)
    copy_atom_t2r = bh.get_tmem_load_op((MF, NF, KF), LayoutEnum.ROW_MAJOR, F32, F32, epi_tile, False)
    acc_ptr_epi = tmem.retrieve_ptr(F32)
    tAcc_full = cute.make_tensor(acc_ptr_epi, tCtAcc_fake.layout)
    tAcc_epi = cute.flat_divide(tAcc_full[((None, None), 0, 0)], epi_tile)
    tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc_epi[(None, None, 0, 0)])
    thr_copy = tiled_copy_t2r.get_slice(tidx)
    tTR_tAcc = thr_copy.partition_S(tAcc_epi)
    gD_nt = cute.local_tile(gD, cute.select((MF, NF, KF), [0, 1]), (m_tile, n_tile))  # this CTA's (128,128) tile
    gD_epi = cute.flat_divide(gD_nt, epi_tile)
    tTR_gD = thr_copy.partition_D(gD_epi)                                   # BF16 gmem addressing
    tTR_rAcc = cute.make_fragment_like(tTR_gD[(None, None, None, 0, 0)], F32)  # F32 t2r dest
    tTR_rD = cute.make_fragment_like(tTR_gD[(None, None, None, 0, 0)])         # BF16 store src
    epi_m = cute.size(tAcc_epi, mode=[2])
    epi_n = cute.size(tAcc_epi, mode=[3])
    for mi in cutlass.range(epi_m, unroll_full=True):
        for ni in cutlass.range(epi_n, unroll_full=True):
            cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, mi, ni)], tTR_rAcc)
            cute.arch.fence_view_async_tmem_load()
            tTR_rD.store(tTR_rAcc.load().to(BF16))                         # F32 -> BF16 convert
            if do_write:                                                   # AC-1.1 block-granular gate
                cute.autovec_copy(tTR_rD, tTR_gD[(None, None, None, mi, ni)])
    cute.arch.barrier()
    tmem.relinquish_alloc_permit()
    tmem.free(acc_ptr_epi, max_cols)


@cute.jit
def _fp8_expert(mA: cute.Tensor, mB: cute.Tensor, mSFA_flat: cute.Tensor, mSFB_flat: cute.Tensor,
                gD: cute.Tensor, mMask: cute.Tensor):
    tiled_mma = bh.make_blockscaled_trivial_tiled_mma(
        E4M3, E4M3, nvgpu.OperandMajorMode.K, nvgpu.OperandMajorMode.K,
        E8M0, SF_VEC, tcgen05.CtaGroup.ONE, (MF, NF))
    a_layout = bh.make_smem_layout_a(tiled_mma, (MF, NF, KF), E4M3, NSTAGE)
    b_layout = bh.make_smem_layout_b(tiled_mma, (MF, NF, KF), E4M3, NSTAGE)
    sfa_layout = bsl.make_smem_layout_sfa(tiled_mma, (MF, NF, KF), SF_VEC, NSTAGE)
    sfb_layout = bsl.make_smem_layout_sfb(tiled_mma, (MF, NF, KF), SF_VEC, NSTAGE)
    a_op = bh.cluster_shape_to_tma_atom_A((1, 1, 1), tiled_mma.thr_id)
    b_op = bh.cluster_shape_to_tma_atom_B((1, 1, 1), tiled_mma.thr_id)
    tma_a, tta = cute.nvgpu.make_tiled_tma_atom_A(
        a_op, mA, cute.slice_(a_layout, (None, None, None, 0)), (MF, NF, KF), tiled_mma, None)
    tma_b, ttb = cute.nvgpu.make_tiled_tma_atom_B(
        b_op, mB, cute.slice_(b_layout, (None, None, None, 0)), (MF, NF, KF), tiled_mma, None)
    mp = cute.size(gD, mode=[0])   # Mp (128 or 256) -> M-tile grid extent
    sfa_glayout = bsl.tile_atom_to_shape_SF((mp, K_FULL, E_EXP), SF_VEC)
    sfb_glayout = bsl.tile_atom_to_shape_SF((N_FULL, K_FULL, E_EXP), SF_VEC)
    mSFA = cute.make_tensor(mSFA_flat.iterator, sfa_glayout)
    mSFB = cute.make_tensor(mSFB_flat.iterator, sfb_glayout)
    sfa_op = bh.cluster_shape_to_tma_atom_A((1, 1, 1), tiled_mma.thr_id)
    sfb_op = bh.cluster_shape_to_tma_atom_SFB((1, 1, 1), tiled_mma.thr_id)
    tma_sfa, ttsfa = cute.nvgpu.make_tiled_tma_atom_A(
        sfa_op, mSFA, cute.slice_(sfa_layout, (None, None, None, 0)), (MF, NF, KF), tiled_mma, None,
        internal_type=cutlass.Int16)
    tma_sfb, ttsfb = cute.nvgpu.make_tiled_tma_atom_B(
        sfb_op, mSFB, cute.slice_(sfb_layout, (None, None, None, 0)), (MF, NF, KF), tiled_mma, None,
        internal_type=cutlass.Int16)
    _fp8_expert_kernel(tma_a, tma_b, tma_sfa, tma_sfb, tta, ttb, ttsfa, ttsfb, gD, mMask,
                       tiled_mma).launch(grid=[NNT, mp // MF, E_EXP], block=[128, 1, 1])


def _check_dense(dev):
    """R10 dense BF16 tile self-check: D = A @ B^T."""
    torch.manual_seed(0)
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    b = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
    d = torch.zeros(M, N, device=dev, dtype=torch.float32)
    try:
        compiled = cute.compile(_tile, from_dlpack(a), from_dlpack(b), from_dlpack(d))
        compiled(from_dlpack(a), from_dlpack(b), from_dlpack(d))
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(f"D5B_FAILED: dense tcgen05+TMEM tile did NOT compile/run. First failure: "
              f"{str(e).splitlines()[0][:220]}", flush=True)
        os._exit(1)
    ref = a.float() @ b.float().T
    max_abs = (d - ref).abs().max().item()
    if not torch.allclose(d, ref, atol=1.0, rtol=1e-2):
        print(f"D5B_FAILED: dense tile NUMERICALLY WRONG (max_abs_err={max_abs:.5f}).", flush=True)
        os._exit(1)
    print(f"D5B_TCGEN05_TMEM_OK: dense TMA -> PipelineTmaUmma -> tcgen05 MMA -> TMEM -> epilogue "
          f"matches A@B^T (max_abs_err={max_abs:.5f}, torch.allclose=True).", flush=True)


def _check_fp8_blockscaled(dev):
    """R13 FP8 (e4m3) block-scaled tile self-check with NON-uniform e8m0 scales.
    Distinct per-row A exponents and per-row B exponents (different patterns), each 128-K logical
    exponent replicated across the 4 hardware SF_VEC(=32) sub-blocks. This proves the UE8M0
    128-K -> 4x32 SFA/SFB layout mapping (a uniform-scale pass could not). The SF gmem atom layout
    `(((32,4),1),((32,4),1),(1,1)):(((16,4),0),((0,1),0),(0,0))` decodes to a flat buffer index for
    (row r, K-subblock q) = 16*(r%32) + 4*(r//32) + q. Reference: D[m,n] = sa[m]*sb[n]*(A[m,:]@B[n,:])."""
    torch.manual_seed(0)
    af = torch.randn(MF, KF, device=dev).to(torch.float8_e4m3fn)
    bf = torch.randn(NF, KF, device=dev).to(torch.float8_e4m3fn)
    n_ksub = KF // SF_VEC          # 4 hardware SF slots per row (the 128-K block -> 4x32)
    n_sf = MF * KF // SF_VEC       # 512 e8m0 slots per operand
    # Per-row exponents (powers of two so e8m0 is exact); distinct A vs B patterns.
    sa = torch.tensor([2.0 ** ((m % 4) - 1) for m in range(MF)], device=dev)          # {0.5,1,2,4}
    sb = torch.tensor([2.0 ** (((n // 5) % 3) - 1) for n in range(NF)], device=dev)   # {0.5,1,2}
    sfa_vals = torch.zeros(n_sf, device=dev)
    sfb_vals = torch.zeros(n_sf, device=dev)
    for r in range(MF):  # MF == NF, same SF atom layout for SFA and SFB
        base = 16 * (r % 32) + 4 * (r // 32)
        for q in range(n_ksub):
            sfa_vals[base + q] = sa[r]
            sfb_vals[base + q] = sb[r]
    sfa = sfa_vals.to(torch.float8_e8m0fnu)
    sfb = sfb_vals.to(torch.float8_e8m0fnu)
    df = torch.zeros(MF, NF, device=dev, dtype=torch.float32)
    try:
        fp8_compiled = cute.compile(
            _fp8_tile, from_dlpack(af), from_dlpack(bf),
            from_dlpack(sfa), from_dlpack(sfb), from_dlpack(df))
        fp8_compiled(from_dlpack(af), from_dlpack(bf),
                     from_dlpack(sfa), from_dlpack(sfb), from_dlpack(df))
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(f"D5B_FAILED: FP8 block-scaled tile did NOT compile/run. First failure: "
              f"{str(e).splitlines()[0][:220]}", flush=True)
        os._exit(1)
    fref = sa[:, None] * (af.float() @ bf.float().T) * sb[None, :]
    fmax = (df - fref).abs().max().item()
    rel = fmax / (fref.abs().max().item() + 1e-9)
    if not torch.allclose(df, fref, atol=2.0, rtol=2e-2):
        print(f"D5B_FAILED: FP8 block-scaled tile NUMERICALLY WRONG on the NON-uniform scale test "
              f"(max_abs_err={fmax:.5f}, rel={rel:.5f}). The SF layout / 128-K replication mapping "
              f"is off (uniform scales pass but per-row/per-block placement is wrong).", flush=True)
        os._exit(1)
    print(f"D5B_FP8_BLOCKSCALED_OK: e4m3 block-scaled tcgen05 MMA with NON-uniform e8m0 SFA/SFB "
          f"(distinct per-row exponents, each 128-K value replicated across 4 SF_VEC sub-blocks) "
          f"-> TMEM -> epilogue matches sa[m]*sb[n]*(A@B^T) (max_abs_err={fmax:.5f}, rel={rel:.5f}, "
          f"torch.allclose=True). The UE8M0 128-K -> 4x32 SFA/SFB mapping is numerically verified; "
          f"the DeepGEMM packed-SF layout mapping + grouping/masking are next.", flush=True)


def _decode_packed_ue8m0(packed, mn, n_kb, dev):
    """Decode logical per-(row, 128-K-block) FP32 scales from the task's REAL packed UE8M0 int32
    tensor (shape (1, mn, ceil(n_kb/4)) MN-major, four exponent bytes per int32 lane) -- exactly
    the decode the shipped Triton solution.py performs in-kernel:
      byte = (packed[0, r, kb//4] >> 8*(kb%4)) & 0xFF ; scale = bitcast((byte << 23) as f32)."""
    out = torch.empty(mn, n_kb, device=dev)
    for kb in range(n_kb):
        lane = kb // 4
        shift = 8 * (kb % 4)
        byte = (packed[0, :, lane].to(torch.int64) >> shift) & 0xFF
        out[:, kb] = (byte << 23).to(torch.int32).view(torch.float32)
    return out


def _task_gate(out_f32, ref_f32):
    """Task-style correctness gate: max_abs_err <= 0.015625 AND matched_ratio >= 0.999 under the
    task comparator (atol=0.1, rtol=0.05). Returns (max_abs_err, matched_ratio, ok)."""
    diff = (out_f32 - ref_f32).abs()
    fmax = diff.max().item()
    matched = (diff <= (0.1 + 0.05 * ref_f32.abs())).float().mean().item()
    ok = (fmax <= 0.015625 * 1.0001) and (matched >= 0.999)
    return fmax, matched, ok


def _check_fp8_taskscale(dev):
    """R14: consume the task's REAL packed UE8M0 scale tensors and map them to CUTLASS SFA/SFB.
    Generate a 128x128x128 subproblem exactly as reference.py does (per_token_cast_to_fp8 /
    per_block_cast_to_fp8 + deep_gemm.transform_sf_into_required_layout, recipe (1,128,128)),
    decode the packed int32 a_s/b_s to logical per-(row,128-K) scales, replicate each 128-K
    exponent across the 4 SF_VEC(32) sub-blocks into the CUTLASS SFA/SFB flat layout
    (index 16*(r%32)+4*(r//32)+q), run the verified block-scaled tile, and compare to a torch
    reference D[m,n]=sa[m]*sb[n]*(a_fp8@b_fp8^T) built from the SAME real scales."""
    import deep_gemm
    from deep_gemm.utils.math import align, per_token_cast_to_fp8, per_block_cast_to_fp8
    torch.manual_seed(0)
    Ka, Na = align(KF, 128), align(NF, 128)
    a = torch.randn(MF, Ka, device=dev, dtype=torch.bfloat16)
    b = torch.randn(Na, Ka, device=dev, dtype=torch.bfloat16) * (Ka ** -0.5)
    a_fp8, a_s_raw = per_token_cast_to_fp8(a, use_ue8m0=True)      # per-token (1x128) A scales
    b_fp8, b_s_raw = per_block_cast_to_fp8(b, use_ue8m0=True)      # per-block (128x128) B scales
    # The REAL packed int32 tensors the task passes to run():
    a_s = deep_gemm.transform_sf_into_required_layout(
        a_s_raw.unsqueeze(0), mn=MF, k=Ka, recipe=(1, 128, 128), num_groups=1, is_sfa=True)
    b_s = deep_gemm.transform_sf_into_required_layout(
        b_s_raw.unsqueeze(0), mn=Na, k=Ka, recipe=(1, 128, 128), num_groups=1, is_sfa=False)
    n_kb = KF // 128                       # 128-K blocks in this subproblem (=1 for KF=128)
    sa = _decode_packed_ue8m0(a_s, MF, n_kb, dev)   # (MF, n_kb) logical A scales
    sb = _decode_packed_ue8m0(b_s, NF, n_kb, dev)   # (NF, n_kb) logical B scales
    # Map logical scales -> CUTLASS SFA/SFB flat e8m0 buffers. Each 128-K block spans
    # 128/SF_VEC=4 hardware SF slots; replicate the block exponent across them.
    subs = 128 // SF_VEC                   # 4 SF_VEC sub-blocks per 128-K block
    n_sf = MF * KF // SF_VEC
    sfa_vals = torch.zeros(n_sf, device=dev)
    sfb_vals = torch.zeros(n_sf, device=dev)
    for r in range(MF):                    # MF == NF, same SF atom layout for SFA/SFB
        base = 16 * (r % 32) + 4 * (r // 32)
        for kb in range(n_kb):
            for j in range(subs):
                q = kb * subs + j
                sfa_vals[base + q] = sa[r, kb]
                sfb_vals[base + q] = sb[r, kb]
    sfa = sfa_vals.to(torch.float8_e8m0fnu)
    sfb = sfb_vals.to(torch.float8_e8m0fnu)
    df = torch.zeros(MF, NF, device=dev, dtype=torch.float32)
    try:
        comp = cute.compile(_fp8_tile, from_dlpack(a_fp8), from_dlpack(b_fp8),
                            from_dlpack(sfa), from_dlpack(sfb), from_dlpack(df))
        comp(from_dlpack(a_fp8), from_dlpack(b_fp8),
             from_dlpack(sfa), from_dlpack(sfb), from_dlpack(df))
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        print(f"D5B_FAILED: FP8 task-scale probe did NOT compile/run. First failure: "
              f"{str(e).splitlines()[0][:220]}", flush=True)
        os._exit(1)
    # Reference from the SAME real scales (n_kb=1 => one scale per row spanning all K):
    fref = sa[:, 0:1] * (a_fp8.float() @ b_fp8.float().T) * sb[:, 0].reshape(1, NF)
    fmax = (df - fref).abs().max().item()
    rel = fmax / (fref.abs().max().item() + 1e-9)
    if not torch.allclose(df, fref, atol=2.0, rtol=2e-2):
        print(f"D5B_FAILED: FP8 task-scale probe NUMERICALLY WRONG (max_abs_err={fmax:.5f}, "
              f"rel={rel:.5f}). The packed-UE8M0 -> CUTLASS SFA/SFB mapping is off.", flush=True)
        os._exit(1)
    print(f"D5B_FP8_TASKSCALE_OK: the task's REAL packed UE8M0 scales "
          f"(per_token/per_block_cast + transform_sf_into_required_layout) decoded and mapped to "
          f"CUTLASS SFA/SFB match sa[m]*sb[n]*(a_fp8@b_fp8^T) (max_abs_err={fmax:.5f}, rel={rel:.5f}, "
          f"torch.allclose=True). Task-scale mapping verified for a 128x128x128 subproblem; grouping "
          f"(E=8) + K=6144 mainloop + masked write + dispatch are next.", flush=True)


def _check_fp8_grouped(dev):
    """R16: E=8 grouped full-shape block-scaled GEMM with BF16 output. Generate all 8 experts'
    a/b as reference.py does (per-expert per_token/per_block_cast + stacked
    transform_sf_into_required_layout, num_groups=E), decode+map the real packed a_s/b_s into the
    E-grouped CUTLASS SFA/SFB flat layouts (L=E stride = per-expert SF size: 24576 for SFA, 393216
    for SFB), run the grouped kernel (grid (NNT, E), BF16 output), and match a BF16-rounded torch
    reference that scales each 128-K block independently, per expert. Full-K/E SF index maps:
      SFA[e,r,kb,j] = 24576*e  + 16*(r%32) + 4*(r//32)             + 512*kb + j
      SFB[e,n,kb,j] = 393216*e + 16*(n%32) + 4*((n//32)%4) + 24576*(n//128) + 512*kb + j."""
    import deep_gemm
    from deep_gemm.utils.math import align, per_token_cast_to_fp8, per_block_cast_to_fp8
    torch.manual_seed(0)
    Ka = align(K_FULL, 128)
    a = torch.randn(E_EXP, MF, Ka, device=dev, dtype=torch.bfloat16)
    b = torch.randn(E_EXP, N_FULL, Ka, device=dev, dtype=torch.bfloat16) * (Ka ** -0.5)
    a_fp8, a_s_raw = zip(*[per_token_cast_to_fp8(a[e], use_ue8m0=True) for e in range(E_EXP)])
    b_fp8, b_s_raw = zip(*[per_block_cast_to_fp8(b[e], use_ue8m0=True) for e in range(E_EXP)])
    a_fp8 = torch.stack(list(a_fp8))   # (E, Mp, K)
    b_fp8 = torch.stack(list(b_fp8))   # (E, N, K)
    a_s = deep_gemm.transform_sf_into_required_layout(
        torch.stack(list(a_s_raw)), mn=MF, k=Ka, recipe=(1, 128, 128), num_groups=E_EXP, is_sfa=True)
    b_s = deep_gemm.transform_sf_into_required_layout(
        torch.stack(list(b_s_raw)), mn=N_FULL, k=Ka, recipe=(1, 128, 128), num_groups=E_EXP, is_sfa=False)
    n_kb = K_FULL // 128
    subs = 128 // SF_VEC
    # Decode per-expert logical scales: sa (E, Mp, 48), sb (E, N, 48).
    sa = torch.stack([_decode_packed_ue8m0(a_s[e:e + 1], MF, n_kb, dev) for e in range(E_EXP)])
    sb = torch.stack([_decode_packed_ue8m0(b_s[e:e + 1], N_FULL, n_kb, dev) for e in range(E_EXP)])
    # Build the E-grouped CUTLASS SFA/SFB flat buffers via the decoded index maps (vectorized).
    ev = torch.arange(E_EXP, device=dev); kbv = torch.arange(n_kb, device=dev)
    jv = torch.arange(subs, device=dev)
    r = torch.arange(MF, device=dev)
    ia = (24576 * ev[:, None, None, None]
          + (16 * (r % 32) + 4 * (r // 32))[None, :, None, None]
          + 512 * kbv[None, None, :, None] + jv[None, None, None, :])
    sfa_vals = torch.zeros(E_EXP * MF * K_FULL // SF_VEC, device=dev)
    sfa_vals[ia.reshape(-1)] = sa[:, :, :, None].expand(E_EXP, MF, n_kb, subs).reshape(-1)
    n = torch.arange(N_FULL, device=dev)
    ib = (393216 * ev[:, None, None, None]
          + (16 * (n % 32) + 4 * ((n // 32) % 4) + 24576 * (n // 128))[None, :, None, None]
          + 512 * kbv[None, None, :, None] + jv[None, None, None, :])
    sfb_vals = torch.zeros(E_EXP * N_FULL * K_FULL // SF_VEC, device=dev)
    sfb_vals[ib.reshape(-1)] = sb[:, :, :, None].expand(E_EXP, N_FULL, n_kb, subs).reshape(-1)
    sfa = sfa_vals.to(torch.float8_e8m0fnu)
    sfb = sfb_vals.to(torch.float8_e8m0fnu)
    out = torch.zeros(E_EXP, MF, N_FULL, device=dev, dtype=torch.bfloat16)
    # Kernel tensors in (M/N, K, L=E) order (expert mode last, K contiguous stride-1 for TMA).
    mA = a_fp8.permute(1, 2, 0)      # (Mp, K, E) view: strides (K, 1, Mp*K)
    mB = b_fp8.permute(1, 2, 0)      # (N, K, E) view
    mOut = out.permute(1, 2, 0)      # (Mp, N, E) BF16 view
    mMask = torch.full((E_EXP,), MF, device=dev, dtype=torch.int32)  # all Mp=128 rows valid (no skip)
    try:
        comp = cute.compile(_fp8_expert, from_dlpack(mA), from_dlpack(mB),
                            from_dlpack(sfa), from_dlpack(sfb), from_dlpack(mOut), from_dlpack(mMask))
        comp(from_dlpack(mA), from_dlpack(mB),
             from_dlpack(sfa), from_dlpack(sfb), from_dlpack(mOut), from_dlpack(mMask))
        torch.cuda.synchronize()
    except Exception as ex:  # noqa: BLE001
        print(f"D5B_FAILED: grouped GEMM did NOT compile/run. First failure: "
              f"{str(ex).splitlines()[0][:220]}", flush=True)
        os._exit(1)
    # BF16-rounded reference: per expert, sum over 48 128-K blocks of the per-block-scaled partial.
    ab = a_fp8.float().view(E_EXP, MF, n_kb, 128)
    bb = b_fp8.float().view(E_EXP, N_FULL, n_kb, 128)
    ref = torch.zeros(E_EXP, MF, N_FULL, device=dev, dtype=torch.float32)
    for e in range(E_EXP):
        for kb in range(n_kb):
            ref[e] += sa[e, :, kb:kb + 1] * (ab[e, :, kb, :] @ bb[e, :, kb, :].T) * sb[e, :, kb][None, :]
    ref_bf16 = ref.to(torch.bfloat16)
    fmax, matched, ok = _task_gate(out.float(), ref_bf16.float())
    if not ok:
        print(f"D5B_FAILED: grouped GEMM NUMERICALLY WRONG (max_abs_err={fmax:.5f}, "
              f"matched_ratio={matched:.5f}). E=8 grouping / BF16 store / grouped SF mapping is off.",
              flush=True)
        os._exit(1)
    print(f"D5B_FP8_GROUPED_OK: E={E_EXP} grouped block-scaled GEMM (Mp=128, K=6144 pipelined "
          f"mainloop, N=2048, grid ({NNT},{E_EXP}), per-128-K SFA/SFB from the task's real packed "
          f"UE8M0 scales, BF16 output) matches the BF16-rounded block-scaled reference "
          f"(max_abs_err={fmax:.5f}, matched_ratio={matched:.5f}). Next: device masked_m "
          f"128-row block-granular write + Mp=256 + shape-gated solution.py dispatch.", flush=True)


def _check_fp8_masked(dev):
    """R17: E=8 grouped MASKED block-scaled GEMM, Mp=256, with the device masked_m 128-row
    block-granular write (AC-1.1). masked_m mixes experts writing 128 vs 256 rows. `out` is
    sentinel-initialized; verify (a) WRITTEN 128-row blocks match the BF16-rounded per-128-K-block
    reference (task gate) and (b) SKIPPED blocks stay bitwise-identical to the sentinel.
    General SFA index map (Mp rows, from tile_atom_to_shape_SF; per-expert size (Mp//128)*24576):
      SFA[e,r,kb,j] = (Mp//128)*24576*e + 16*(r%32) + 4*((r//32)%4) + 24576*(r//128) + 512*kb + j."""
    import deep_gemm
    from deep_gemm.utils.math import align, per_token_cast_to_fp8, per_block_cast_to_fp8
    torch.manual_seed(1)
    Mp, Ka = 256, align(K_FULL, 128)
    # Mix: experts writing 1 block (row_limit=128) and 2 blocks (row_limit=256); all <= Mp.
    masked_m = torch.tensor([120, 200, 128, 256, 64, 130, 255, 100],
                            device=dev, dtype=torch.int32)[:E_EXP]
    row_limit = ((masked_m + 127) // 128) * 128
    a = torch.randn(E_EXP, Mp, Ka, device=dev, dtype=torch.bfloat16)
    b = torch.randn(E_EXP, N_FULL, Ka, device=dev, dtype=torch.bfloat16) * (Ka ** -0.5)
    a_fp8, a_s_raw = zip(*[per_token_cast_to_fp8(a[e], use_ue8m0=True) for e in range(E_EXP)])
    b_fp8, b_s_raw = zip(*[per_block_cast_to_fp8(b[e], use_ue8m0=True) for e in range(E_EXP)])
    a_fp8 = torch.stack(list(a_fp8)); b_fp8 = torch.stack(list(b_fp8))
    a_s = deep_gemm.transform_sf_into_required_layout(
        torch.stack(list(a_s_raw)), mn=Mp, k=Ka, recipe=(1, 128, 128), num_groups=E_EXP, is_sfa=True)
    b_s = deep_gemm.transform_sf_into_required_layout(
        torch.stack(list(b_s_raw)), mn=N_FULL, k=Ka, recipe=(1, 128, 128), num_groups=E_EXP, is_sfa=False)
    n_kb = K_FULL // 128
    subs = 128 // SF_VEC
    sa = torch.stack([_decode_packed_ue8m0(a_s[e:e + 1], Mp, n_kb, dev) for e in range(E_EXP)])
    sb = torch.stack([_decode_packed_ue8m0(b_s[e:e + 1], N_FULL, n_kb, dev) for e in range(E_EXP)])
    ev = torch.arange(E_EXP, device=dev); kbv = torch.arange(n_kb, device=dev)
    jv = torch.arange(subs, device=dev)
    perE_a = (Mp // 128) * 24576
    r = torch.arange(Mp, device=dev)
    ia = (perE_a * ev[:, None, None, None]
          + (16 * (r % 32) + 4 * ((r // 32) % 4) + 24576 * (r // 128))[None, :, None, None]
          + 512 * kbv[None, None, :, None] + jv[None, None, None, :])
    sfa_vals = torch.zeros(E_EXP * Mp * K_FULL // SF_VEC, device=dev)
    sfa_vals[ia.reshape(-1)] = sa[:, :, :, None].expand(E_EXP, Mp, n_kb, subs).reshape(-1)
    n = torch.arange(N_FULL, device=dev)
    ib = (393216 * ev[:, None, None, None]
          + (16 * (n % 32) + 4 * ((n // 32) % 4) + 24576 * (n // 128))[None, :, None, None]
          + 512 * kbv[None, None, :, None] + jv[None, None, None, :])
    sfb_vals = torch.zeros(E_EXP * N_FULL * K_FULL // SF_VEC, device=dev)
    sfb_vals[ib.reshape(-1)] = sb[:, :, :, None].expand(E_EXP, N_FULL, n_kb, subs).reshape(-1)
    sfa = sfa_vals.to(torch.float8_e8m0fnu)
    sfb = sfb_vals.to(torch.float8_e8m0fnu)
    SENTINEL = 7.75  # BF16-exact; skipped blocks must stay bit-identical to this
    out = torch.full((E_EXP, Mp, N_FULL), SENTINEL, device=dev, dtype=torch.bfloat16)
    mA = a_fp8.permute(1, 2, 0)      # (Mp, K, E)
    mB = b_fp8.permute(1, 2, 0)      # (N, K, E)
    mOut = out.permute(1, 2, 0)      # (Mp, N, E)
    try:
        comp = cute.compile(_fp8_expert, from_dlpack(mA), from_dlpack(mB),
                            from_dlpack(sfa), from_dlpack(sfb), from_dlpack(mOut), from_dlpack(masked_m))
        comp(from_dlpack(mA), from_dlpack(mB),
             from_dlpack(sfa), from_dlpack(sfb), from_dlpack(mOut), from_dlpack(masked_m))
        torch.cuda.synchronize()
    except Exception as ex:  # noqa: BLE001
        print(f"D5B_FAILED: masked grouped GEMM did NOT compile/run. First failure: "
              f"{str(ex).splitlines()[0][:220]}", flush=True)
        os._exit(1)
    # Reference: full per-expert per-128-K-block-scaled GEMM (all Mp rows), BF16-rounded.
    ab = a_fp8.float().view(E_EXP, Mp, n_kb, 128)
    bb = b_fp8.float().view(E_EXP, N_FULL, n_kb, 128)
    ref = torch.zeros(E_EXP, Mp, N_FULL, device=dev, dtype=torch.float32)
    for e in range(E_EXP):
        for kb in range(n_kb):
            ref[e] += sa[e, :, kb:kb + 1] * (ab[e, :, kb, :] @ bb[e, :, kb, :].T) * sb[e, :, kb][None, :]
    ref_bf16 = ref.to(torch.bfloat16)
    rl = row_limit.tolist()
    worst_fmax, worst_matched = 0.0, 1.0
    for e in range(E_EXP):
        for mb in range(Mp // 128):
            blk = slice(mb * 128, (mb + 1) * 128)
            if mb * 128 < rl[e]:  # WRITTEN block -> must match the reference
                fmax, matched, ok = _task_gate(out[e, blk].float(), ref_bf16[e, blk].float())
                worst_fmax = max(worst_fmax, fmax); worst_matched = min(worst_matched, matched)
                if not ok:
                    print(f"D5B_FAILED: masked GEMM written block (e={e}, mblk={mb}) WRONG "
                          f"(max_abs_err={fmax:.5f}, matched_ratio={matched:.5f}).", flush=True)
                    os._exit(1)
            else:                 # SKIPPED block -> must be bit-identical to the sentinel
                if not bool((out[e, blk].float() == SENTINEL).all()):
                    ndiff = int((out[e, blk].float() != SENTINEL).sum().item())
                    print(f"D5B_FAILED: masked GEMM SKIPPED block (e={e}, mblk={mb}, "
                          f"masked_m={int(masked_m[e])}) was TOUCHED ({ndiff} rows != sentinel) -- "
                          f"AC-1.1 byte-identity violated.", flush=True)
                    os._exit(1)
    print(f"D5B_FP8_MASKED_OK: E={E_EXP} grouped MASKED block-scaled GEMM (Mp={Mp}, K=6144, N=2048, "
          f"device masked_m 128-row block-granular write, BF16 out) -- WRITTEN blocks match the "
          f"BF16-rounded reference (worst max_abs_err={worst_fmax:.5f}, worst matched_ratio="
          f"{worst_matched:.5f}) AND SKIPPED blocks are bitwise-identical to the sentinel (AC-1.1). "
          f"masked_m={masked_m.tolist()} row_limit={rl}. Next: shape-gated solution.py dispatch.",
          flush=True)


# --- R18 deployable dispatch: compile-once + cached scatter indices + vectorized device remap ---
_D5B_COMPILED = {}   # Mp -> compiled _fp8_expert callable (compiled once per Mp; AC-3: no per-call JIT)
_D5B_SCATTER = {}    # Mp -> (ia_flat, ib_flat) int64 scatter indices packed->CUTLASS SFA/SFB (cached)


def _d5b_scatter_idx(Mp, dev):
    """Cached scatter indices mapping decoded per-(e,row,128-K-block,sub) e8m0 bytes into the
    E-grouped CUTLASS SFA/SFB flat e8m0 layouts. Bijective (cosize == E*MN*K/SF_VEC), so the target
    buffers are fully overwritten. General SFA map: (Mp//128)*24576*e + 16*(r%32)+4*((r//32)%4)
    + 24576*(r//128) + 512*kb + j ; SFB: 393216*e + 16*(n%32)+4*((n//32)%4)+24576*(n//128)+512*kb+j."""
    if Mp not in _D5B_SCATTER:
        n_kb = K_FULL // 128
        subs = 128 // SF_VEC
        ev = torch.arange(E_EXP, device=dev)
        kbv = torch.arange(n_kb, device=dev)
        jv = torch.arange(subs, device=dev)
        r = torch.arange(Mp, device=dev)
        perE_a = (Mp // 128) * 24576
        ia = (perE_a * ev[:, None, None, None]
              + (16 * (r % 32) + 4 * ((r // 32) % 4) + 24576 * (r // 128))[None, :, None, None]
              + 512 * kbv[None, None, :, None] + jv[None, None, None, :]).reshape(-1)
        n = torch.arange(N_FULL, device=dev)
        ib = (393216 * ev[:, None, None, None]
              + (16 * (n % 32) + 4 * ((n // 32) % 4) + 24576 * (n // 128))[None, :, None, None]
              + 512 * kbv[None, None, :, None] + jv[None, None, None, :]).reshape(-1)
        _D5B_SCATTER[Mp] = (ia, ib)
    return _D5B_SCATTER[Mp]


def _d5b_remap_scales(packed, mn, Mp, scatter_idx, dev):
    """Vectorized (no host sync, no Python loop) remap of the task's packed UE8M0 int32 scales
    (E, mn, n_lanes; four exponent bytes per int32 lane) into the CUTLASS e8m0 flat buffer.
    e8m0's bit pattern IS the packed exponent byte, so a uint8->e8m0 view is exact (no 2^(x-127)
    round-trip)."""
    n_kb = K_FULL // 128
    subs = 128 // SF_VEC
    kb = torch.arange(n_kb, device=dev)
    lane = kb // 4
    shift = (8 * (kb % 4)).to(torch.int32)
    bytes_ekb = ((packed[:, :, lane] >> shift) & 0xFF).to(torch.uint8)   # (E, mn, n_kb)
    flat = torch.empty(E_EXP * mn * K_FULL // SF_VEC, device=dev, dtype=torch.uint8)
    flat[scatter_idx] = bytes_ekb[:, :, :, None].expand(E_EXP, mn, n_kb, subs).reshape(-1)
    return flat.view(torch.float8_e8m0fnu)


def _run_d5b(a_fp8, a_s, b_fp8, b_s, out, masked_m):
    """Run the verified grouped-masked D5b block-scaled GEMM on the task's real inputs, writing BF16
    `out` in place. Compile-once per Mp (AC-3), device scale remap (AC-3: no host value syncs),
    masked_m read on device. Returns `out`."""
    dev = a_fp8.device
    _, Mp, _ = a_fp8.shape
    ia, ib = _d5b_scatter_idx(Mp, dev)
    sfa = _d5b_remap_scales(a_s, Mp, Mp, ia, dev)
    sfb = _d5b_remap_scales(b_s, N_FULL, Mp, ib, dev)
    mask = masked_m.to(torch.int32)
    mA = a_fp8.permute(1, 2, 0)      # (Mp, K, E) view
    mB = b_fp8.permute(1, 2, 0)      # (N, K, E) view
    mOut = out.permute(1, 2, 0)      # (Mp, N, E) BF16 view
    if Mp not in _D5B_COMPILED:
        _D5B_COMPILED[Mp] = cute.compile(
            _fp8_expert, from_dlpack(mA), from_dlpack(mB),
            from_dlpack(sfa), from_dlpack(sfb), from_dlpack(mOut), from_dlpack(mask))
    _D5B_COMPILED[Mp](
        from_dlpack(mA), from_dlpack(mB),
        from_dlpack(sfa), from_dlpack(sfb), from_dlpack(mOut), from_dlpack(mask))
    return out


def main():
    # Each mode compiles a block-scaled tile (the CuTe-DSL MLIR build is ~1-2 min). Default = the
    # FP8 block-scaled self-checks (synthetic non-uniform + the task's REAL packed scales) followed
    # by the R15 single-expert K=6144xN=2048 GEMM. "dense" runs the R10 dense-tile check only.
    import threading

    def _watchdog():
        # A device deadlock hangs inside cuda.synchronize() (a C call holding the GIL), so a
        # signal.alarm handler never runs; a separate OS thread calling os._exit does.
        print("D5B_FAILED: tcgen05+TMEM tile HANGS (device-side deadlock/timeout).", flush=True)
        os._exit(2)
    threading.Timer(600.0, _watchdog).start()

    dev = torch.device("cuda")
    if len(sys.argv) > 1 and sys.argv[1] == "dense":
        _check_dense(dev)
    elif len(sys.argv) > 1 and sys.argv[1] == "grouped":
        _check_fp8_grouped(dev)       # R16 E=8 grouped BF16 GEMM (Mp=128, no mask) only
    elif len(sys.argv) > 1 and sys.argv[1] == "masked":
        _check_fp8_masked(dev)        # R17 E=8 grouped MASKED GEMM (Mp=256, device masked_m) only
    else:
        _check_fp8_blockscaled(dev)   # synthetic non-uniform scales
        _check_fp8_taskscale(dev)     # the task's REAL packed UE8M0 scales (shares the compiled tile)
        _check_fp8_grouped(dev)       # R16 E=8 grouped Mp=128 BF16 GEMM (no mask)
        _check_fp8_masked(dev)        # R17 E=8 grouped Mp=256 GEMM with device masked_m write
    os._exit(0)


if __name__ == "__main__":
    main()
