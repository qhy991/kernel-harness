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
      pipeline.NamedBarrier(NamedBarrierGemm.TmemPtr, 64) + warp-role gating (warp 0 =
      TMA/allocator: issues copies, tmem.allocate + wait_for_alloc; warp 1 = MMA: wait_for_alloc
      + retrieve_ptr + cute.gemm + tcgen05.commit). The launch-failure CRASH is GONE -- the
      kernel now LAUNCHES and RUNS the warp-specialized TMEM/MMA setup, and reaches a DEEPER
      boundary: a device-side DEADLOCK/HANG at the raw-mbarrier warp handshake (synccheck reports
      no bar.sync divergence -> it's an mbarrier spin, and the hang persists even with
      pipeline_init removed, so it is the raw TMA-warp->MMA-warp mbar handshake). Root cause:
      quack does NOT use raw mbarrier_arrive/wait between warps -- it uses PipelineTmaUmma
      producer/consumer pipelines with matched phases. Next: replace the hand-rolled mbar
      handshake (mbar_ld / mbar_mma) with quack.pipeline.PipelineTmaUmma.
  (7) then: TMEM epilogue store + torch correctness check.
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
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait
from cutlass.pipeline import NamedBarrier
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
    mbar_ld = smem.allocate_array(cutlass.Int64, 1)  # TMA load completion
    mbar_mma = smem.allocate_array(cutlass.Int64, 1)  # MMA completion
    warp_idx = cute.arch.make_warp_uniform(tidx // 32)
    MMA_WARP = 1  # warp 0 = TMA/allocator warp, warp 1 = MMA warp (quack-style roles)

    # --- TMEM allocator + retrieve NamedBarrier (quack line 970) + pipeline init ---
    tmem_barrier = NamedBarrier(barrier_id=int(NamedBarrierGemm.TmemPtr), num_threads=64)
    tmem = cutlass.utils.TmemAllocator(
        tmem_holder, barrier_for_retrieve=tmem_barrier, allocator_warp_id=0, is_two_cta=False)
    with cute.arch.elect_one():
        cute.arch.mbarrier_init(mbar_ld, 1)
        cute.arch.mbarrier_init(mbar_mma, 1)
    pipeline_init_arrive(is_relaxed=True)
    cute.arch.barrier()

    # --- shared tensor/partition setup (all warps compute the same constexpr views) ---
    thr_mma = tiled_mma.get_slice(0)
    sA0 = sA[(None, None, None, 0)]
    sB0 = sB[(None, None, None, 0)]
    acc_shape = tiled_mma.partition_shape_C((M, N))
    tCtAcc_fake = tiled_mma.make_fragment_C(acc_shape)
    pipeline_init_wait()

    # --- TMA warp (warp 0): issue the cp.async.bulk.tensor load into swizzled smem ---
    if warp_idx == 0:
        gA_mk = cute.local_tile(mA, cute.select((M, N, K), [0, 2]), (0, None))
        gB_nk = cute.local_tile(mB, cute.select((M, N, K), [1, 2]), (0, None))
        tCgA = thr_mma.partition_A(gA_mk)
        tCgB = thr_mma.partition_B(gB_nk)
        copy_A, _, _ = quack_cu.tma_get_copy_fn(
            tma_a, 0, cute.make_layout(1), src_tensor=tCgA, dst_tensor=sA0, single_stage=True)
        copy_B, _, _ = quack_cu.tma_get_copy_fn(
            tma_b, 0, cute.make_layout(1), src_tensor=tCgB, dst_tensor=sB0, single_stage=True)
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(mbar_ld, AB_BYTES)
            copy_A(tma_bar_ptr=mbar_ld)
            copy_B(tma_bar_ptr=mbar_ld)

    # --- Allocator warp (warp 0): allocate TMEM + arrive on the retrieve NamedBarrier
    #     (quack lines 1569-1570: allocate() THEN wait_for_alloc() -- both the allocator warp
    #     AND the MMA warp call wait_for_alloc, together = the 64-thread barrier count). ---
    if warp_idx == 0:
        tmem.allocate(128)
        tmem.wait_for_alloc()

    # --- MMA warp (warp 1): wait TMEM alloc + TMA load, then run the tcgen05 MMA into TMEM ---
    if warp_idx == MMA_WARP:
        tmem.wait_for_alloc()
        acc_tmem_ptr = tmem.retrieve_ptr(F32)
        tAcc = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
        tCrA = tiled_mma.make_fragment_A(sA0)
        tCrB = tiled_mma.make_fragment_B(sB0)
        tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
        cute.arch.mbarrier_wait(mbar_ld, 0)  # wait for the TMA load to land
        cute.gemm(tiled_mma, tAcc, tCrA, tCrB, tAcc)
        with cute.arch.elect_one():
            tcgen05.commit(mbar_mma, None, tcgen05.CtaGroup.ONE)
        cute.arch.mbarrier_wait(mbar_mma, 0)
    cute.arch.barrier()
    # Dealloc omitted for this single-shot probe: TMEM is reclaimed at kernel exit, and a
    # second tmem.wait_for_alloc() here would re-hit the 64-thread retrieve NamedBarrier that
    # the MMA warp has already passed -> deadlock.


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
        grid=[1, 1, 1], block=[128, 1, 1])


def main():
    import threading

    def _watchdog():
        # A device-side deadlock hangs inside cuda.synchronize() (a C call holding the GIL),
        # so a signal.alarm handler never runs. A separate OS thread calling os._exit does.
        print("D5B_FAILED: dense tcgen05+TMEM tile HANGS (device-side deadlock, not a crash) "
              "at the raw-mbarrier warp-role handshake -- deeper than the R7/R8 launch fault. "
              "Next: replace the hand-rolled mbar handshake with quack's PipelineTmaUmma "
              "producer/consumer pipelines.", flush=True)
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
        print(f"D5B_FAILED: dense tcgen05+TMEM tile did NOT compile/run. First failure: {msg}")
        os._exit(1)
    print("D5B_TCGEN05_TMEM_RAN: TMA load + tcgen05 MMA -> TMEM compiled and ran "
          "(epilogue store not yet wired; no numeric compare)")
    os._exit(0)


if __name__ == "__main__":
    main()
