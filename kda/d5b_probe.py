"""D5b feasibility probe (STAGE 1 — generic CuTe-DSL smoke test only).

Proves that a GENERIC CuTe-DSL kernel (a vector-add using @cute.jit/@cute.kernel +
the layout/copy-atom idiom) compiles and runs in THIS harness venv on device 3. This
does NOT exercise tcgen05 MMA or a TMEM accumulator — that is the separate crux
milestone in kda/d5b_gemm.py. The naive scalar-index version segfaults; CuTe-DSL is
layout/atom based.

Run: CUDA_VISIBLE_DEVICES=3 <venv-python> kda/d5b_probe.py
"""
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack


@cute.kernel
def _add1_kernel(gS: cute.Tensor, gD: cute.Tensor, tv_layout: cute.Layout):
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    ctaS = gS[(None, bidx)]
    ctaD = gD[(None, bidx)]
    tvS = cute.composition(ctaS, tv_layout)
    tvD = cute.composition(ctaD, tv_layout)
    thrS = tvS[(tidx, None)]
    thrD = tvD[(tidx, None)]
    frg = cute.make_fragment(cute.get(tv_layout, mode=[1]), gS.element_type)
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), gS.element_type)
    cute.copy(atom, thrS, frg)
    frg.store(frg.load() + 1.0)
    cute.copy(atom, frg, thrD)


@cute.jit
def _add1(src: cute.Tensor, dst: cute.Tensor):
    tv = cute.make_layout((128, 1), stride=(1, 1))
    gS = cute.zipped_divide(src, (128,))
    gD = cute.zipped_divide(dst, (128,))
    _add1_kernel(gS, gD, tv).launch(grid=[cute.size(gS, mode=[1]), 1, 1], block=[128, 1, 1])


def main():
    dev = torch.device("cuda")
    print("torch dev:", torch.cuda.get_device_name(dev))
    x = torch.arange(1024, device=dev, dtype=torch.float32)
    y = torch.zeros_like(x)
    ref = x + 1.0
    compiled = cute.compile(_add1, from_dlpack(x), from_dlpack(y))
    compiled(from_dlpack(x), from_dlpack(y))
    torch.cuda.synchronize()
    ok = torch.allclose(y, ref)
    print(f"CuTe-DSL vector-add: ok={ok}  y[:4]={y[:4].tolist()}  ref[:4]={ref[:4].tolist()}")
    print("D5B_TOOLCHAIN_OK" if ok else "D5B_TOOLCHAIN_WRONG")


if __name__ == "__main__":
    main()
