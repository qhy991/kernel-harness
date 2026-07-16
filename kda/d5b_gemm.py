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

Layered sm100-GEMM requirements found by executing this (R3 + R4), each a specific
documented boundary:
  (1) plain [M,K] smem  -> backend legalization rejects ('make_umma_smem_desc illegal').
  (2) MMA-partitioned swizzled smem (make_smem_layout_a) -> cannot be scalar-sliced/filled;
      needs a TMA load.
  (3) R4 boundary: make_tiled_tma_atom requires the smem layout's TOP-LEVEL shape to equal
      the CTA tiler (128,64), but make_smem_layout_a's top-level shape is the MMA-partition
      shape ((128,16),1,...) -> "expected top-level shape equivalence between the SMEM
      layout and the CTA V-map". A correct kernel must build a CTA-tile-shaped swizzled TMA
      smem layout AND physically alias it with the MMA-partition view (the production
      CUTLASS sm100 GEMM does exactly this). Net: a correct tcgen05+TMEM tile reconstructs
      the sm100 GEMM mainloop+epilogue -- a multi-day build, not a single-round milestone.

Run: CUDA_VISIBLE_DEVICES=3 <venv-python> kda/d5b_gemm.py   (exit 0 only on success)
"""
import sys

import torch
import cutlass
import cutlass.cute as cute
import cutlass.cute.nvgpu as nvgpu
from cutlass.cute.nvgpu import tcgen05
import cutlass.cute.nvgpu.cpasync as cpasync
from cutlass.cute.runtime import from_dlpack
import cutlass.utils.blackwell_helpers as bh

BF16 = cutlass.BFloat16
F32 = cutlass.Float32
M, N, K = 128, 128, 64  # one MMA tile
AB_BYTES = M * K * 2 + N * K * 2  # bytes TMA will land in smem (bf16 = 2 bytes)


@cute.kernel
def _tile_kernel(tma_a: cute.CopyAtom, tma_b: cute.CopyAtom,
                 mA: cute.Tensor, mB: cute.Tensor, gD: cute.Tensor,
                 tiled_mma: cute.TiledMma,
                 sA_layout: cutlass.Constexpr, sB_layout: cutlass.Constexpr):
    tidx, _, _ = cute.arch.thread_idx()
    smem = cutlass.utils.SmemAllocator()
    sA = smem.allocate_tensor(BF16, sA_layout, byte_alignment=1024)
    sB = smem.allocate_tensor(BF16, sB_layout, byte_alignment=1024)
    tmem_holder = smem.allocate_array(cutlass.Int32, 1)
    mbar_ld = smem.allocate_array(cutlass.Int64, 1)  # TMA load completion
    mbar_mma = smem.allocate_array(cutlass.Int64, 1)  # MMA completion

    # --- TMA load gmem -> swizzled smem (fills the MMA-partitioned layout correctly) ---
    with cute.arch.elect_one():
        cute.arch.mbarrier_init(mbar_ld, 1)
    cute.arch.barrier()
    # single tile at cta coord 0; partition gmem TMA tensor + smem for the copy atom
    tAsA, tAgA = cpasync.tma_partition(tma_a, 0, cute.make_layout(1), sA[(None, None, None, 0)], mA)
    tBsB, tBgB = cpasync.tma_partition(tma_b, 0, cute.make_layout(1), sB[(None, None, None, 0)], mB)
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive_and_expect_tx(mbar_ld, AB_BYTES)
        cute.copy(tma_a, tAgA, tAsA, tma_bar_ptr=mbar_ld)
        cute.copy(tma_b, tBgB, tBsB, tma_bar_ptr=mbar_ld)
    cute.arch.mbarrier_wait(mbar_ld, 0)
    cute.arch.barrier()

    # --- TMEM accumulator + tcgen05 MMA ---
    if tidx == 0:
        cute.arch.alloc_tmem(128, tmem_holder, is_two_cta=False)
    cute.arch.barrier()
    tmem_ptr = cute.arch.retrieve_tmem_ptr(F32, alignment=16, ptr_to_buffer_holding_addr=tmem_holder)
    acc_shape = tiled_mma.partition_shape_C((M, N))
    tAcc = tiled_mma.make_fragment_C(acc_shape)
    tAcc = cute.make_tensor(tmem_ptr, tAcc.layout)

    thr_mma = tiled_mma.get_slice(0)
    tCrA = tiled_mma.make_fragment_A(thr_mma.partition_A(sA[(None, None, None, 0)]))
    tCrB = tiled_mma.make_fragment_B(thr_mma.partition_B(sB[(None, None, None, 0)]))
    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
    with cute.arch.elect_one():
        cute.arch.mbarrier_init(mbar_mma, 1)
    cute.arch.barrier()
    cute.gemm(tiled_mma, tAcc, tCrA, tCrB, tAcc)
    with cute.arch.elect_one():
        tcgen05.commit(mbar_mma, None, tcgen05.CtaGroup.ONE)
    cute.arch.mbarrier_wait(mbar_mma, 0)
    cute.arch.barrier()
    if tidx == 0:
        cute.arch.dealloc_tmem(tmem_ptr, 128, is_two_cta=False)


@cute.jit
def _tile(mA: cute.Tensor, mB: cute.Tensor, gD: cute.Tensor):
    tiled_mma = bh.make_trivial_tiled_mma(
        BF16, BF16, nvgpu.OperandMajorMode.K, nvgpu.OperandMajorMode.K,
        F32, tcgen05.CtaGroup.ONE, (M, N))
    sA_layout = bh.make_smem_layout_a(tiled_mma, (M, N, K), BF16, 1)
    sB_layout = bh.make_smem_layout_b(tiled_mma, (M, N, K), BF16, 1)
    tma_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mA, cute.slice_(sA_layout, (None, None, None, 0)), (M, K))
    tma_b, tma_tensor_b = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(), mB, cute.slice_(sB_layout, (None, None, None, 0)), (N, K))
    _tile_kernel(tma_a, tma_b, tma_tensor_a, tma_tensor_b, gD, tiled_mma,
                 sA_layout, sB_layout).launch(grid=[1, 1, 1], block=[128, 1, 1])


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
    except Exception as e:  # noqa: BLE001
        msg = str(e).splitlines()[0][:220]
        print(f"D5B_FAILED: dense tcgen05+TMEM tile did NOT compile/run. First failure: {msg}")
        sys.exit(1)
    print("D5B_TCGEN05_TMEM_RAN: TMA load + tcgen05 MMA -> TMEM compiled and ran "
          "(epilogue store not yet wired; no numeric compare)")


if __name__ == "__main__":
    main()
