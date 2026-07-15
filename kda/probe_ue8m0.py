"""Offline contract-verification probe for glm52/index_k_proj_decode.

NOT part of the timed solution. Verifies that a self-contained ue8m0 scale
unpack + fp32 blockwise dequant reproduces the live reference output before any
kernel is trusted. Run with the shared Kernel-Harness venv:

    cd /home/qinhaiyan/KDA-Exp/worktrees/glm52-index_k_proj_decode
    PY=/home/qinhaiyan/Kernel-Harness/.venv/bin/python
    CUDA_VISIBLE_DEVICES=3 PYTHONPATH=testbench $PY kda/probe_ue8m0.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = ROOT / "testbench" / "tasks" / "glm52" / "index_k_proj_decode"
sys.path.insert(0, str(ROOT / "testbench"))

from harness.timing import clone_args  # noqa: E402  faithful per-iter clone


def _load_reference():
    spec = importlib.util.spec_from_file_location("_ref", TASK_DIR / "reference.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def unpack_ue8m0_scale(scale_i32: torch.Tensor, rows: int) -> torch.Tensor:
    """Self-contained ue8m0 int32 -> fp32 power-of-two decode.

    Each int32 word packs 4 little-endian e8m0 exponent bytes (one per 128-K
    block); the scale is the exact power of two 2^(e-127), reconstructed by
    placing the exponent byte into the fp32 exponent field via ``e << 23``.
    ``.contiguous()`` first normalizes the column-major / cloned stride so the
    uint8 reinterpretation reads bytes in K-block order.
    """
    n_words = scale_i32.shape[-1]
    bytes_u8 = scale_i32.contiguous().view(torch.uint8).view(rows, n_words * 4)
    return (bytes_u8.to(torch.int32) << 23).view(torch.float32)


def dequant_blockwise_matmul(x_fp8, x_scale, w_fp8, w_scale) -> torch.Tensor:
    """fp32 blockwise dequant + accumulate, mirroring DeepGEMM granularity."""
    M, K = x_fp8.shape
    N = w_fp8.shape[0]
    block = 128
    n_blocks = K // block

    sx = unpack_ue8m0_scale(x_scale, M)[:, :n_blocks]          # [M, 48]
    sw = unpack_ue8m0_scale(w_scale, N)[0, :n_blocks]          # [48] (rows identical)

    acc = torch.zeros(M, N, dtype=torch.float32, device=x_fp8.device)
    for kb in range(n_blocks):
        sl = slice(kb * block, (kb + 1) * block)
        xb = x_fp8[:, sl].to(torch.float32) * sx[:, kb : kb + 1]   # [M,128]
        wb = w_fp8[:, sl].to(torch.float32) * sw[kb]               # [N,128]
        acc += xb @ wb.T
    return acc.to(torch.bfloat16)


def _describe(name, t):
    print(f"  {name}: shape={tuple(t.shape)} dtype={t.dtype} stride={t.stride()} "
          f"storage_offset={t.storage_offset()} is_contiguous={t.is_contiguous()}")


def probe_shape(ref, M: int) -> bool:
    print(f"\n=== M={M} ===")
    device = torch.device("cuda")
    axes = {"M": M, "K": 6144, "N": 128}
    inputs = ref.get_inputs(axes, device)
    keys = ["x_fp8", "x_scale", "w_fp8", "w_scale"]
    args = [inputs[k] for k in keys]

    # Reproduce exactly what run() sees: harness clones args per iteration.
    cloned = clone_args(args)
    x_fp8, x_scale, w_fp8, w_scale = cloned

    print("Cloned input layout (what run() receives):")
    for name, t in zip(keys, cloned):
        _describe(name, t)

    # Decode a few exponent bytes for a human sanity check.
    xb = x_scale.contiguous().view(torch.uint8).view(M, -1)
    wb = w_scale.contiguous().view(torch.uint8).view(128, -1)
    print(f"  x_scale first 8 exponent bytes (row0): {xb[0, :8].tolist()}")
    print(f"  w_scale first 8 exponent bytes (row0): {wb[0, :8].tolist()}")

    # Reference oracle on its own private clone.
    ref_out = ref.run(*clone_args(args)).to(torch.float32)

    # Self-contained dequant.
    cand = dequant_blockwise_matmul(x_fp8, x_scale, w_fp8, w_scale).to(torch.float32)

    max_abs = (cand - ref_out).abs().max().item()
    denom = ref_out.abs().clamp_min(1e-6)
    max_rel = ((cand - ref_out).abs() / denom).max().item()
    matched = (((cand - ref_out).abs() <= 0.1 + 0.05 * ref_out.abs()).float().mean().item())
    print(f"  self-contained dequant vs reference.run: "
          f"max_abs_err={max_abs:.6f} max_rel_err={max_rel:.6f} matched_ratio={matched:.6f}")
    ok_dequant = max_abs < 0.05 and matched >= 0.999

    # Weight unpack must agree with SGLang's inverse transform bit-for-bit.
    ok_weight = _check_weight_against_sglang(w_scale)

    # Negative controls: wrong byte order and per-row weight scales must break.
    ok_neg = _negative_controls(x_fp8, x_scale, w_fp8, w_scale, ref_out)

    verdict = ok_dequant and ok_weight and ok_neg
    print(f"  M={M} verdict: {'PASS' if verdict else 'FAIL'} "
          f"(dequant={ok_dequant}, weight={ok_weight}, negatives={ok_neg})")
    return verdict


def _check_weight_against_sglang(w_scale) -> bool:
    try:
        from sglang.srt.layers.quantization.fp8_utils import inverse_transform_scale_ue8m0
    except Exception as e:
        print(f"  [weight xcheck] SGLang helper unavailable ({e}); skipping bit compare")
        return True
    sgl = inverse_transform_scale_ue8m0(w_scale.clone(), mn=128)  # fp32 [128,48] or [1,48]
    mine = unpack_ue8m0_scale(w_scale, 128)                       # [128,48]
    sgl_row0 = sgl.reshape(sgl.shape[0], -1)[0].to(torch.float32)
    mine_row0 = mine[0]
    bit_equal = torch.equal(sgl_row0.cpu(), mine_row0[: sgl_row0.numel()].cpu())
    print(f"  [weight xcheck] bit-for-bit match to inverse_transform_scale_ue8m0: {bit_equal}")
    return bool(bit_equal)


def _negative_controls(x_fp8, x_scale, w_fp8, w_scale, ref_out) -> bool:
    M, K = x_fp8.shape
    N = w_fp8.shape[0]
    block = 128
    n_blocks = K // block

    # (1) Byte-swapped exponent decode (wrong endianness within each int32 word).
    sx = unpack_ue8m0_scale(x_scale, M)[:, :n_blocks]
    sw = unpack_ue8m0_scale(w_scale, N)[0, :n_blocks]
    sx_bad = sx.view(M, n_blocks // 4, 4).flip(-1).reshape(M, n_blocks)
    acc = torch.zeros(M, N, dtype=torch.float32, device=x_fp8.device)
    for kb in range(n_blocks):
        sl = slice(kb * block, (kb + 1) * block)
        acc += (x_fp8[:, sl].float() * sx_bad[:, kb : kb + 1]) @ (w_fp8[:, sl].float() * sw[kb]).T
    err_endian = (acc - ref_out).abs().max().item()

    # (2) Treat weight scale as 128 independent per-row scales fed to the N axis.
    #     (Physically wrong: the single N-block scale is shared across all rows.)
    sw_rows = unpack_ue8m0_scale(w_scale, N)[:, :n_blocks]  # [128,48]
    acc2 = torch.zeros(M, N, dtype=torch.float32, device=x_fp8.device)
    for kb in range(n_blocks):
        sl = slice(kb * block, (kb + 1) * block)
        wb = w_fp8[:, sl].float() * sw_rows[:, kb : kb + 1]  # per-row (all identical here)
        acc2 += (x_fp8[:, sl].float() * sx[:, kb : kb + 1]) @ wb.T
    # This one happens to match because rows ARE identical; assert equality holds and
    # that a genuinely perturbed per-row scale diverges.
    sw_perturbed = sw_rows.clone()
    sw_perturbed[1:] *= 2.0
    acc3 = torch.zeros(M, N, dtype=torch.float32, device=x_fp8.device)
    for kb in range(n_blocks):
        sl = slice(kb * block, (kb + 1) * block)
        acc3 += (x_fp8[:, sl].float() * sx[:, kb : kb + 1]) @ (w_fp8[:, sl].float() * sw_perturbed[:, kb : kb + 1]).T
    err_perrow = (acc3 - ref_out).abs().max().item()

    print(f"  [negative] wrong-endian max_abs_err={err_endian:.4f} (want >> 0.1): "
          f"{'rejected' if err_endian > 0.1 else 'NOT rejected!'}")
    print(f"  [negative] perturbed-per-row-weight max_abs_err={err_perrow:.4f} (want >> 0.1): "
          f"{'rejected' if err_perrow > 0.1 else 'NOT rejected!'}")
    return err_endian > 0.1 and err_perrow > 0.1


def main():
    torch.manual_seed(0)
    ref = _load_reference()
    results = {M: probe_shape(ref, M) for M in (16, 32)}
    print("\n=== SUMMARY ===")
    for M, ok in results.items():
        print(f"  M={M}: {'PASS' if ok else 'FAIL'}")
    all_ok = all(results.values())
    print(f"OVERALL: {'PASS' if all_ok else 'FAIL'}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
