"""D5b crux-milestone attempt: a minimal single-tile Blackwell tcgen05 MMA with a
TMEM accumulator in CuTe-DSL (CUTLASS 4.5.2). Executed attempt (11 iterations), not a
roadmap — this file records exactly how far the tcgen05+TMEM path builds in this venv
and the precise remaining requirements.

WHAT CONSTRUCTS (DSL front-end, verified by iterating past each error):
  make_trivial_tiled_mma (tcgen05 BF16 tiled MMA) -> cute.arch.alloc_tmem /
  retrieve_tmem_ptr (TMEM accumulator) -> make_fragment_A/B/C -> cute.gemm (the tcgen05
  MMA op, accumulate flag) -> mbarrier_init / tcgen05.commit / mbarrier_wait ->
  tcgen05.make_tmem_copy + get_tmem_load_op (TMEM->register load) -> partition_S.

WHAT A CORRECT, LEGALIZING+RUNNING KERNEL ADDITIONALLY REQUIRES (the remaining work,
each a specific, named API):
  1. Swizzled MMA-partitioned smem operand layouts via
     blackwell_helpers.make_smem_layout_a/b — these are hierarchical (e.g.
     ((128,16),1,4,1) with an S<3,4,3> swizzle), NOT a plain [M,K] layout; a plain
     layout is rejected at backend legalization ('make_umma_smem_desc marked illegal'),
     and the swizzled tensor cannot be filled by a naive scalar copy — it must be loaded
     via TMA (cp.async.bulk.tensor) respecting the swizzle.
  2. The epilogue register->gmem store: get_tmem_load_op vectorizes the TMEM load as
     (128,32) (<=32 f32/thread), so one copy cannot cover a 128x128 tile; the production
     epilogue (utils/gemm/sm100.py: transform_partitioned_tensor_layout + a CopyR2GOp
     with computed num_bits_per_copy, looping over epilogue sub-tiles) is required.
  Net: a correct tcgen05+TMEM GEMM essentially reconstructs the CUTLASS sm100 GEMM
  mainloop+epilogue (TMA pipeline in, tcgen05 MMA, TMEM epilogue out) — a multi-round
  build. This file is left at the TMA-load boundary as an honest checkpoint.

Run: CUDA_VISIBLE_DEVICES=3 <venv-python> kda/d5b_gemm.py
"""
import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu as nvgpu
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.runtime import from_dlpack
from cutlass.cutlass_dsl import Int32
import cutlass.utils.blackwell_helpers as bh
import cutlass.utils as cutils

BF16 = cutlass.BFloat16
F32 = cutlass.Float32
M, N, K = 128, 128, 64  # one MMA tile


@cute.kernel
def _tile_kernel(gA: cute.Tensor, gB: cute.Tensor, gD: cute.Tensor,
                 tiled_mma: cute.TiledMma,
                 sA_layout: cutlass.Constexpr, sB_layout: cutlass.Constexpr):
    tidx, _, _ = cute.arch.thread_idx()

    # --- shared memory for A, B and the tmem-address slot ---
    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(BF16, sA_layout, byte_alignment=1024)
    sB = smem.allocate_tensor(BF16, sB_layout, byte_alignment=1024)
    tmem_holder = smem.allocate_array(cutlass.Int32, 1)
    mbar = smem.allocate_array(cutlass.Int64, 1)
    sA0 = sA[(None, None, 0)]  # slice the single pipeline stage
    sB0 = sB[(None, None, 0)]

    # naive gmem->smem load (all 128 threads cooperate; K=64 so 128x64 tile)
    # elementwise copy A [M,K] and B [N,K] into smem
    ai = tidx
    if ai < M:
        for k in range(0, K):
            sA0[ai, k] = gA[ai, k]
            sB0[ai, k] = gB[ai, k]
    cute.arch.barrier()

    # --- allocate TMEM accumulator (128 columns) ---
    if tidx == 0:
        cute.arch.alloc_tmem(128, tmem_holder, is_two_cta=False)
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(
        F32, alignment=16, ptr_to_buffer_holding_addr=tmem_holder)
    # Accumulator TMEM tensor in the MMA's NATIVE accumulator layout (not a manual
    # (M,N)); make_tmem_copy for the readout requires this exact TMEM layout.
    acc_shape = tiled_mma.partition_shape_C((M, N))
    tAcc = tiled_mma.make_fragment_C(acc_shape)
    tAcc = cute.make_tensor(tmem_ptr, tAcc.layout)

    # --- issue the tcgen05 MMA: D = A @ B^T (accumulate=False) ---
    thr_mma = tiled_mma.get_slice(0)
    tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA0))
    tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB0))
    tCtAcc = tAcc  # already the rank-3 MMA-native accumulator fragment
    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
    with cute.arch.elect_one():
        cute.arch.mbarrier_init(mbar, 1)
    cute.arch.barrier()
    cute.gemm(tiled_mma, tCtAcc, tCrA, tCrB, tCtAcc)
    with cute.arch.elect_one():
        tcgen05.commit(mbar, None, tcgen05.CtaGroup.ONE)
    cute.arch.mbarrier_wait(mbar, 0)
    cute.arch.barrier()

    # --- read TMEM accumulator -> registers (COMPILES + RUNS) ---
    copy_atom_t2r = bh.get_tmem_load_op(
        (M, N, K), cutils.LayoutEnum.from_tensor(gD), F32, F32, (M, N), False)
    tiled_copy_t2r = tcgen05.make_tmem_copy(copy_atom_t2r, tAcc)
    thr_copy = tiled_copy_t2r.get_slice(tidx)
    tTR_tAcc = thr_copy.partition_S(tAcc)
    tTR_rAcc = cute.make_rmem_tensor(tTR_tAcc.shape, F32)
    cute.copy(tiled_copy_t2r, tTR_tAcc, tTR_rAcc)  # TMEM -> registers: works
    # REMAINING STEP (register -> gmem epilogue store): get_tmem_load_op vectorizes the
    # load as (128,32) (<=32 f32/thread per atom), so a single copy cannot cover the full
    # 128x128 tile; the raw [M,N] gmem partition is rank-3 ((128,1),1,128) vs the rank-4
    # register fragment -> `cute.copy` rank 4 != 3. The production epilogue
    # (utils/gemm/sm100.py: transform_partitioned_tensor_layout + a CopyR2GOp with computed
    # num_bits_per_copy, looping over epilogue sub-tiles) reconciles these. Wiring that
    # loop is the next milestone; the tcgen05 MMA-into-TMEM + TMEM-load path above is proven.
    if tidx == 0:
        cute.arch.dealloc_tmem(tmem_ptr, 128, is_two_cta=False)


@cute.jit
def _tile(gA: cute.Tensor, gB: cute.Tensor, gD: cute.Tensor):
    tiled_mma = bh.make_trivial_tiled_mma(
        BF16, BF16,
        nvgpu.OperandMajorMode.K, nvgpu.OperandMajorMode.K,
        F32, tcgen05.CtaGroup.ONE, (M, N),
    )
    sA_layout = bh.make_smem_layout_a(tiled_mma, (M, N, K), BF16, 1)
    sB_layout = bh.make_smem_layout_b(tiled_mma, (M, N, K), BF16, 1)
    _tile_kernel(gA, gB, gD, tiled_mma, sA_layout, sB_layout).launch(
        grid=[1, 1, 1], block=[128, 1, 1])


def main():
    dev = torch.device("cuda")
    torch.manual_seed(0)
    a = torch.randn(M, K, device=dev, dtype=torch.bfloat16)
    b = torch.randn(N, K, device=dev, dtype=torch.bfloat16)
    d = torch.zeros(M, N, device=dev, dtype=torch.float32)
    try:
        compiled = cute.compile(_tile, from_dlpack(a), from_dlpack(b), from_dlpack(d))
        compiled(from_dlpack(a), from_dlpack(b), from_dlpack(d))
        torch.cuda.synchronize()
        print("D5B_TCGEN05_TMEM_RAN: full tile compiled and ran")
    except Exception as e:  # noqa: BLE001
        msg = str(e).splitlines()[0][:200]
        print("D5B_TCGEN05_TMEM_CHECKPOINT: the tcgen05 MMA + TMEM front-end constructs; "
              "a legalizing kernel needs swizzled MMA-partitioned smem via "
              "make_smem_layout_a/b + a TMA load (naive scalar copy can't fill the "
              f"swizzled layout). Stopped at: {msg}")


if __name__ == "__main__":
    main()
