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
      Next: FP8 + UE8M0->SFA/SFB block-scaling, E=8 grouping, 128-row masked write, shape-gated
      dispatch behind the Triton fallback, then evaluate.py/NCU/integrate.py before any promotion.
STRATEGY (R5): `quack` (installed) provides a COMPLETE working CuTe-DSL sm100 GEMM including
a block-scaled path (quack/gemm_sm100.py, gemm_base.py) + a grouped-GEMM template
(torch _inductor cutedsl_grouped_gemm.py). D5b should adapt quack's mainloop/epilogue rather
than hand-craft; independence (AC-2) is preserved (quack != DeepGEMM's grouped-gemm entry).

Run: CUDA_VISIBLE_DEVICES=3 <venv-python> kda/d5b_gemm.py   (exit 0 only on success)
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
from cutlass.utils.layout import LayoutEnum
from cutlass.pipeline import NamedBarrier, CooperativeGroup, Agent, make_pipeline_state, PipelineUserType
from quack.pipeline import PipelineTmaUmma
from quack.gemm_base import NamedBarrierGemm
import quack.copy_utils as quack_cu  # working sm100 GEMM reference (installed)

BF16 = cutlass.BFloat16
F32 = cutlass.Float32
M, N, K = 128, 128, 64  # one MMA tile
AB_BYTES = M * K * 2 + N * K * 2  # bytes TMA will land in smem (bf16 = 2 bytes)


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


def main():
    import threading

    def _watchdog():
        # A device-side deadlock hangs inside cuda.synchronize() (a C call holding the GIL),
        # so a signal.alarm handler never runs. A separate OS thread calling os._exit does.
        # (No longer expected -- R10 cleared the deadlock -- kept as a safety net.)
        print("D5B_FAILED: dense tcgen05+TMEM tile HANGS (device-side deadlock/timeout).",
              flush=True)
        os._exit(1)
    threading.Timer(75.0, _watchdog).start()

    dev = torch.device("cuda")
    torch.manual_seed(0)
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    b = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
    d = torch.zeros(M, N, device=dev, dtype=torch.float32)
    try:
        compiled = cute.compile(_tile, from_dlpack(a), from_dlpack(b), from_dlpack(d))
        compiled(from_dlpack(a), from_dlpack(b), from_dlpack(d))
        torch.cuda.synchronize()
    except Exception as e:  # noqa: BLE001
        msg = str(e).splitlines()[0][:220]
        print(f"D5B_FAILED: dense tcgen05+TMEM tile did NOT compile/run. First failure: {msg}",
              flush=True)
        os._exit(1)
    # Numeric correctness: the tile computes D = A @ B^T (A: MxK, B: NxK, both K-major).
    ref = a.float() @ b.float().T
    max_abs = (d - ref).abs().max().item()
    ok = torch.allclose(d, ref, atol=1.0, rtol=1e-2)
    if not ok:
        print(f"D5B_FAILED: dense tcgen05+TMEM tile ran but is NUMERICALLY WRONG "
              f"(max_abs_err={max_abs:.5f}).", flush=True)
        os._exit(1)
    print(f"D5B_TCGEN05_TMEM_OK: TMA -> PipelineTmaUmma -> tcgen05 MMA -> TMEM -> epilogue store "
          f"compiled, ran, and MATCHES the torch reference (max_abs_err={max_abs:.5f}, "
          f"torch.allclose=True). The R3-R10 CuTe-DSL boundary chain is fully cleared.", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
