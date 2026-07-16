"""GLM-5.2 MoE Gate Projection (prefill) — independent masked FP8 grouped GEMM.

Computes, for each local expert ``e``::

    out[e] = a[e] @ b[e].T                       # [Mp, N] = [Mp, K] @ [N, K].T

where ``a[e]`` is FP8 (e4m3) with per-token/1x128 UE8M0 scales and ``b[e]`` is
FP8 (e4m3) with per-128x128-block UE8M0 scales that the input pipeline has
already expanded to per-output-row scales. The scale factors arrive packed as
int32 in an MN-major, TMA-aligned layout (four UE8M0 exponent bytes per int32).

The GEMM is produced by a single custom Triton kernel — it deliberately does NOT
call DeepGEMM's grouped-GEMM entry point. Scales are reconstructed from the
packed int32 (an exact power-of-two byte reinterpret) and applied per 128-element
K block with FP32 accumulation, mirroring the reference's block-scaled math.

The reference writes at 128-row block granularity: for expert ``e`` it overwrites
exactly rows ``[0, ceil(masked_m[e] / 128) * 128)`` (clamped to ``Mp``) and leaves
the rest of ``out`` untouched. This kernel reproduces that pattern by reading
``masked_m`` on-device and skipping row-blocks that contain no valid token, so no
per-call host<->device value sync occurs and skipped blocks stay byte-identical
to the buffer that was passed in. Results are never cached across calls.
"""

import os
import linecache

import torch
import triton
import triton.language as tl
from deep_gemm.utils.math import unpack_ue8m0_from_int


def _prime_triton_source():
    """Register this module's source in ``linecache`` for ``triton.jit``.

    The evaluation harness loads this file by exec'ing its source string under the
    bare filename ``solution.py`` instead of importing it, so ``triton.jit``'s
    source lookup (``inspect.getsource``) otherwise fails with "@jit functions
    should be defined in a Python file". Priming ``linecache`` under every filename
    the compiled kernel might report makes the source resolvable in both cases
    (harness exec and direct import).
    """
    here = globals().get("__file__")
    known = os.path.join("testbench", "tasks", "glm52",
                         "moe_gate_proj_prefill", "solution.py")
    src = None
    for path in (here, os.path.abspath(here) if here else None, known):
        try:
            if path and os.path.isfile(path):
                with open(path, "r") as fh:
                    src = fh.read()
                break
        except OSError:
            continue
    if src is None:
        return
    lines = src.splitlines(keepends=True)
    keys = {"solution.py", known}
    if here:
        keys.add(here)
        keys.add(os.path.abspath(here))
    for key in filter(None, keys):
        linecache.cache[key] = (len(src), None, lines, key)


_prime_triton_source()

# Both are 128 but semantically distinct: _SCALE_BLOCK_K is the K-granularity of the
# UE8M0 scales (used as BLOCK_K), and _ROW_BLOCK is the reference's row-block write
# granularity (passed as ROW_ROUND). Keeping them separate lets the tiling BLOCK_M
# differ from the write granularity (see run() / the kernel's ROW_ROUND handling).
_SCALE_BLOCK_K = 128
_ROW_BLOCK = 128


@triton.jit
def _masked_grouped_gemm_kernel(
    a_ptr, b_ptr, out_ptr,
    a_s_ptr, b_s_ptr, masked_m_ptr,
    Mp, N, K,
    stride_ae, stride_am, stride_ak,
    stride_be, stride_bn, stride_bk,
    stride_oe, stride_om, stride_on,
    stride_ase, stride_asm, stride_asl,
    stride_bse, stride_bsn, stride_bsl,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    ROW_ROUND: tl.constexpr,
):
    pid_e = tl.program_id(0)
    pid_m = tl.program_id(1)
    pid_n = tl.program_id(2)

    m_start = pid_m * BLOCK_M
    # On-device write bound: ceil(masked_m / 128) * 128, clamped to Mp. Blocks with
    # no valid token are skipped, leaving the incoming `out` rows untouched.
    valid = tl.load(masked_m_ptr + pid_e).to(tl.int32)
    # ROW_ROUND (=128) is the reference's row-block granularity, kept independent of
    # the tiling BLOCK_M so BLOCK_M may shrink for occupancy without changing which
    # rows are written. A tile is written iff its first row is below the write bound.
    write_rows = ((valid + (ROW_ROUND - 1)) // ROW_ROUND) * ROW_ROUND
    write_rows = tl.minimum(write_rows, Mp)
    if m_start >= write_rows:
        return

    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)

    a_base = a_ptr + pid_e * stride_ae
    b_base = b_ptr + pid_e * stride_be
    as_base = a_s_ptr + pid_e * stride_ase
    bs_base = b_s_ptr + pid_e * stride_bse

    m_mask = offs_m < Mp
    n_mask = offs_n < N

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # BLOCK_K == scale block, so K-tile kt maps to exactly one UE8M0 scale per row/col.
    # Scales are decoded in-kernel from the packed int32 (four exponent bytes per
    # int32 lane, little-endian): scale = 2^(byte-127) = bitcast(byte << 23). This
    # keeps the whole op to a single launch (no host-side unpack kernels).
    num_k_tiles = K // BLOCK_K
    for kt in range(0, num_k_tiles):
        k0 = kt * BLOCK_K
        lane = kt // 4
        shift = (kt % 4) * 8
        a_ptrs = a_base + offs_m[:, None] * stride_am + (k0 + offs_k)[None, :] * stride_ak
        # b is [N, K]; load a [BLOCK_K, BLOCK_N] tile (row=k contiguous) for tl.dot.
        b_ptrs = b_base + (k0 + offs_k)[:, None] * stride_bk + offs_n[None, :] * stride_bn
        a_tile = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
        b_tile = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
        prod = tl.dot(a_tile, b_tile, out_dtype=tl.float32)  # [BLOCK_M, BLOCK_N] fp32
        a_pk = tl.load(as_base + offs_m * stride_asm + lane * stride_asl, mask=m_mask, other=0)
        b_pk = tl.load(bs_base + offs_n * stride_bsn + lane * stride_bsl, mask=n_mask, other=0)
        a_sc = (((a_pk >> shift) & 0xFF) << 23).to(tl.float32, bitcast=True)
        b_sc = (((b_pk >> shift) & 0xFF) << 23).to(tl.float32, bitcast=True)
        acc += prod * a_sc[:, None] * b_sc[None, :]

    out_ptrs = out_ptr + pid_e * stride_oe + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


def _recover_k_block_scales(packed_sf: torch.Tensor, num_k_blocks: int) -> torch.Tensor:
    """Reconstruct plain per-128-K FP32 scales from packed UE8M0 int32.

    ``packed_sf`` carries ``ceil(num_k_blocks / 4)`` int32 lanes (four UE8M0
    exponent bytes each) in an MN-major TMA-aligned layout, and may be
    non-contiguous — materialize before the byte reinterpret. Each recovered
    scale is an exact power of two, so the recovery is lossless.
    """
    unpacked = unpack_ue8m0_from_int(packed_sf.contiguous())  # trailing dim x4 (bytes)
    return unpacked[..., :num_k_blocks].contiguous()


@torch.no_grad()
def run(a_fp8, a_s, b_fp8, b_s, out, masked_m, expected_m, m_indices, layout):
    # Shapes inferred from tensors (robust to Mp in {128, 256}); this task always
    # drives the masked path — `out` is the 3-D [E, Mp, N] grouped buffer.
    num_experts, padded_rows, n_cols = out.shape
    k_cols = a_fp8.shape[-1]

    masked_m = masked_m.to(torch.int32)

    # The packed UE8M0 scales (a_s/b_s, int32) are passed straight to the kernel and
    # decoded there, so the whole op is a single launch (no host-side unpack kernels).
    # Tile config tuned for the fixed constants (E=8, K=6144, N=2048) on B200:
    # BLOCK_M=64 (< the 128-row write granularity ROW_ROUND) keeps the FP32
    # accumulator small enough to raise occupancy, while BLOCK_N=128 gives each CTA
    # enough N work to amortize launch/scheduling overhead on this small problem.
    block_m = 64
    block_n = 128
    grid = (num_experts,
            triton.cdiv(padded_rows, block_m),
            triton.cdiv(n_cols, block_n))
    _masked_grouped_gemm_kernel[grid](
        a_fp8, b_fp8, out,
        a_s, b_s, masked_m,
        padded_rows, n_cols, k_cols,
        a_fp8.stride(0), a_fp8.stride(1), a_fp8.stride(2),
        b_fp8.stride(0), b_fp8.stride(1), b_fp8.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        a_s.stride(0), a_s.stride(1), a_s.stride(2),
        b_s.stride(0), b_s.stride(1), b_s.stride(2),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=_SCALE_BLOCK_K,
        ROW_ROUND=_ROW_BLOCK,
        num_warps=4, num_stages=4,
    )
    return out


# --- Development-only correctness oracle (never called by run()) ------------
def _dequant_matmul_reference(a_fp8, a_s, b_fp8, b_s, out, masked_m):
    """Independent FP32 dequant + bmm reference used to validate the kernel.

    Kept out of the timed ``run()`` path; invoked only by the self-test below.
    """
    num_experts, padded_rows, n_cols = out.shape
    k_cols = a_fp8.shape[-1]
    kb = k_cols // _SCALE_BLOCK_K
    a_scale = _recover_k_block_scales(a_s, kb)
    b_scale = _recover_k_block_scales(b_s, kb)
    a_deq = (a_fp8.to(torch.float32).view(num_experts, padded_rows, kb, _SCALE_BLOCK_K)
             * a_scale.unsqueeze(-1)).view(num_experts, padded_rows, k_cols)
    b_deq = (b_fp8.to(torch.float32).view(num_experts, n_cols, kb, _SCALE_BLOCK_K)
             * b_scale.unsqueeze(-1)).view(num_experts, n_cols, k_cols)
    product = torch.bmm(a_deq, b_deq.transpose(1, 2)).to(out.dtype)
    blocks = (masked_m.to(torch.int64) + (_ROW_BLOCK - 1)) // _ROW_BLOCK
    write_rows = torch.clamp(blocks * _ROW_BLOCK, max=padded_rows)
    row_ids = torch.arange(padded_rows, device=out.device)
    mask = (row_ids.unsqueeze(0) < write_rows.unsqueeze(1)).unsqueeze(-1)
    return torch.where(mask, product, out)


if __name__ == "__main__":
    import json
    from pathlib import Path
    import sys as _sys

    _sys.path.insert(0, "testbench")
    from harness.inputs import resolve_axes

    task = Path("testbench/tasks/glm52/moe_gate_proj_prefill")
    defn = json.loads((task / "definition.json").read_text())
    ns = {"__name__": "<ref>", "__file__": "reference.py"}
    exec(compile(defn["reference"], "<ref>", "exec"), ns)
    get_inputs = ns["get_inputs"]
    order = list(defn["inputs"].keys())
    dev = torch.device("cuda")
    for M in (1024, 2048, 4096):
        d = get_inputs(dict(resolve_axes(defn, {"M": M})), dev)
        args = [d[k] for k in order]
        oracle = _dequant_matmul_reference(
            d["a_fp8"], d["a_s"], d["b_fp8"], d["b_s"], d["out"].clone(), d["masked_m"])
        kernel_out = run(*[a.clone() if isinstance(a, torch.Tensor) else a for a in args])
        diff = (kernel_out.float() - oracle.float()).abs()
        print(f"M={M}: kernel-vs-oracle max_abs={diff.max().item():.6f} "
              f"mean_abs={diff.mean().item():.3e} match={bool((diff == 0).all())}")
