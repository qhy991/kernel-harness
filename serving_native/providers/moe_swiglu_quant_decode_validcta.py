"""SGLang API-v1 ``infini_kernel`` provider: MoE SwiGLU + packed-UE8M0 quant decode.

Round-2 region identity #1 -- **valid-CTA launch packing with stock PDL
placement**.

The production kernel
``silu_mul_quant_varlen_kernel<ue8m0=1, transposed=1, swizzle=0, pdl=1, limit=0>``
is launched over the padded expert slab: ``grid = num_tokens * topk = 8192``
CTAs, of which only ``M * topk`` (128 at M16, 256 at M32) own a live row. The
other ~98% each still load ``masked_m``, run a two-``__syncthreads`` scan, and
return. This identity keeps the exact semantics and packed byte contract and
changes only the launch geometry to the host-known routed row count -- the
"launch/grid/epilogue packing" arm of the plan's bounded hypothesis (1).

It also keeps stock's PDL structure, which is the overlap half of that
hypothesis:

- the ``masked_m`` scan and all pointer math run **before** ``gdc_wait()``, so
  the work-mapping prologue overlaps the W13 tail (``masked_m`` comes from the
  DeepEP dispatcher, not from W13, so reading it early is safe);
- ``gdc_launch_dependents()`` fires **before** the FP8 and packed-scale stores,
  so W2 may begin its own prologue as early as stock allows.

Bit-exactness against stock is a hard gate, so every numeric step mirrors the
CUDA source rather than an idiomatic Triton rewrite:

- FP32 ``g / (1 + expf(-g))`` then an FP32 multiply by ``up``;
- ``fmaxf``-equivalent absmax (a single NaN operand is ignored, matching the
  CUDA reduction identity that starts from ``local_max = 0``);
- ``cast_to_ue8m0`` reproduced by keeping the FP32 exponent and rounding up when
  any mantissa bit is set, avoiding log2/ceil boundary drift;
- four consecutive UE8M0 exponent bytes packed little-endian into one int32 of
  the physical ``[E, G//4, T]`` buffer.

The Triton entry point is named ``infini_kernel_glm52_moe_swiglu_quant_decode_validcta``
so the generated cubin's ``__global__`` symbol carries the campaign's
``infini_kernel_`` prefix and is searchable in Nsys/NCU.

The kernel body is ported from the Goal-25 ``row2048_w8`` variant
(``glm52-v2-goal-runs/worktrees/25-moe-swiglu-quant-decode``), which passed that
goal's full bit-exactness matrix; the grid packing and the PDL placement are
this round's additions.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import gdc_launch_dependents, gdc_wait

INFINI_KERNEL_API_VERSION = 1

KERNEL_SYMBOL = "infini_kernel_glm52_moe_swiglu_quant_decode_validcta"
CANDIDATE_IDENTITY = "glm52-moe-swiglu-quant-decode-validcta-pdl-row2048-w8-v1"
HOTSPOT_GOAL = "moe_swiglu_quant_decode_r2"

PROVIDER_INFO = {
    "name": KERNEL_SYMBOL,
    "git_commit": "goal/glm52-hotspot-moe-swiglu-decode",
    "build_id": "triton-3.6.0-row2048-w8-validcta-pdl",
}

# Frozen GLM-5.2 decode activation ABI (see the plan's Frozen ABI section).
NUM_EXPERTS = 32
EXPERT_SLAB = 1024
GATE_UP = 4096
HIDDEN = 2048
GROUP_SIZE = 128
TOPK = 8
BLOCK_N = 2048
NUM_WARPS = 8

_STATE: dict[str, Any] = {}


@triton.jit
def _row_body(
    row,
    gateup_ptr,
    output_ptr,
    scale_ptr,
    expert_offsets,
    inclusive,
    exclusive,
    stride_input_e,
    stride_input_m,
    stride_output_e,
    stride_output_m,
    stride_scale_e,
    stride_scale_g4,
    stride_scale_m,
    offsets,
    byte_shifts,
    word_offsets,
    HIDDEN: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """One live routed row: FP32 SwiGLU, FP8 store, packed UE8M0 scale store."""
    owner = (exclusive <= row) & (row < inclusive)
    expert_id = tl.sum(tl.where(owner, expert_offsets, 0))
    token_id = row - tl.sum(tl.where(owner, exclusive, 0))

    input_base = gateup_ptr + expert_id * stride_input_e + token_id * stride_input_m
    output_base = output_ptr + expert_id * stride_output_e + token_id * stride_output_m

    gate = tl.load(input_base + offsets).to(tl.float32)
    up = tl.load(input_base + HIDDEN + offsets).to(tl.float32)
    # Stock uses FP32 g / (1 + __expf(-g)) followed by an FP32 multiply.
    values = (gate / (1.0 + tl.exp(-gate))) * up

    groups_per_program: tl.constexpr = BLOCK_N // GROUP_SIZE
    packed_words_per_program: tl.constexpr = groups_per_program // 4
    values_2d = tl.reshape(values, (groups_per_program, GROUP_SIZE))

    # CUDA fmaxf ignores a single NaN operand. Replacing NaN magnitudes by zero
    # gives the same reduction identity as stock's local_max = 0 sequence.
    magnitudes = tl.abs(values_2d)
    magnitudes = tl.where(values_2d == values_2d, magnitudes, 0.0)
    absmax = tl.max(magnitudes, axis=1)
    absmax = tl.maximum(absmax, 1.0e-10)
    raw_scale = absmax / 448.0

    # Exact stock cast_to_ue8m0: retain the FP32 exponent and round upward when
    # any mantissa bit is set.
    raw_bits = raw_scale.to(tl.int32, bitcast=True)
    exponent = (raw_bits >> 23) & 0xFF
    exponent += (raw_bits & 0x7FFFFF) != 0
    scale_bits = exponent << 23
    scale = scale_bits.to(tl.float32, bitcast=True)

    inverse_scale = tl.reshape(1.0 / scale, (groups_per_program, 1))
    quantized = tl.reshape(
        tl.clamp(values_2d * inverse_scale, -448.0, 448.0),
        (BLOCK_N,),
    ).to(output_ptr.dtype.element_ty)

    # Stock triggers the dependent launch after the conversion and before its
    # stores; keep the same point so the comparison isolates launch geometry.
    # Calls past the first are documented no-ops.
    gdc_launch_dependents()

    tl.store(output_base + offsets, quantized)

    # Four consecutive exponent bytes form one little-endian int32. Physical
    # storage is [E, G//4, T]; callers receive its transposed [E, T, G//4] view.
    exponent_2d = tl.reshape(exponent, (packed_words_per_program, 4))
    packed = tl.sum(exponent_2d << byte_shifts, axis=1)
    scale_offsets = (
        expert_id * stride_scale_e
        + word_offsets * stride_scale_g4
        + token_id * stride_scale_m
    )
    tl.store(scale_ptr + scale_offsets, packed)


@triton.jit
def infini_kernel_glm52_moe_swiglu_quant_decode_validcta(
    gateup_ptr,
    output_ptr,
    scale_ptr,
    masked_m_ptr,
    stride_input_e,
    stride_input_m,
    stride_output_e,
    stride_output_m,
    stride_scale_e,
    stride_scale_g4,
    stride_scale_m,
    NUM_EXPERTS: tl.constexpr,
    HIDDEN: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Live routed rows, strided over the grid: FP32 SwiGLU, FP8, packed UE8M0.

    The grid is the host-known routed row count, so in the frozen decode ABI
    (``sum(masked_m) == M * topk``) every program runs the body exactly once.
    The strided loop exists so a mask carrying *more* live rows than the host
    hint can never be silently truncated: a fixed ``M * topk`` grid would drop
    the tail, and the host cannot detect that without a device read.
    """

    work_id = tl.program_id(0)
    num_programs = tl.num_programs(0)

    # Row ownership comes only from the device-resident expert counts; the host
    # supplies just the routed row count that sizes the grid. This whole block
    # reads dispatcher-produced metadata, never the producer's output, so it
    # runs before gdc_wait and overlaps the W13 tail exactly as stock does.
    expert_offsets = tl.arange(0, NUM_EXPERTS)
    masked_m = tl.load(masked_m_ptr + expert_offsets)
    inclusive = tl.cumsum(masked_m)
    total = tl.sum(masked_m)
    exclusive = inclusive - masked_m

    stride_input_e = tl.cast(stride_input_e, tl.int64)
    stride_input_m = tl.cast(stride_input_m, tl.int64)
    stride_output_e = tl.cast(stride_output_e, tl.int64)
    stride_output_m = tl.cast(stride_output_m, tl.int64)
    stride_scale_e = tl.cast(stride_scale_e, tl.int64)
    stride_scale_g4 = tl.cast(stride_scale_g4, tl.int64)
    stride_scale_m = tl.cast(stride_scale_m, tl.int64)

    offsets = tl.arange(0, BLOCK_N)
    groups_per_program: tl.constexpr = BLOCK_N // GROUP_SIZE
    packed_words_per_program: tl.constexpr = groups_per_program // 4
    byte_shifts = tl.arange(0, 4)[None, :] * 8
    word_offsets = tl.arange(0, packed_words_per_program)

    # The producer's output may not be read before this point.
    gdc_wait()

    # The frozen decode ABI gives every program exactly one row, so peel that
    # iteration: a bare `while` leaves the two 4 KB loads and the whole
    # reduction inside a runtime-trip-count loop, which measured ~2x slower
    # than straight-line code. The loop below is the rare over-subscribed tail.
    if work_id < total:
        _row_body(
            work_id,
            gateup_ptr,
            output_ptr,
            scale_ptr,
            expert_offsets,
            inclusive,
            exclusive,
            stride_input_e,
            stride_input_m,
            stride_output_e,
            stride_output_m,
            stride_scale_e,
            stride_scale_g4,
            stride_scale_m,
            offsets,
            byte_shifts,
            word_offsets,
            HIDDEN,
            GROUP_SIZE,
            BLOCK_N,
        )
        row = work_id + num_programs
        while row < total:
            _row_body(
                row,
                gateup_ptr,
                output_ptr,
                scale_ptr,
                expert_offsets,
                inclusive,
                exclusive,
                stride_input_e,
                stride_input_m,
                stride_output_e,
                stride_output_m,
                stride_scale_e,
                stride_scale_g4,
                stride_scale_m,
                offsets,
                byte_shifts,
                word_offsets,
                HIDDEN,
                GROUP_SIZE,
                BLOCK_N,
            )
            row += num_programs

    # A program that owned no row still has to signal, or a short mask would
    # leave the dependent grid waiting for full completion instead.
    gdc_launch_dependents()


def _check_abi(
    gateup_output: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
    masked_m: torch.Tensor,
    group_size: int,
    topk: int,
    num_real_tokens: int,
) -> None:
    """Re-assert the exact ABI inside the provider; a mismatch is fatal.

    ``dispatch`` already gates this, but a provider that silently accepted a
    different shape would be a way to report a hit while doing something else.
    """
    packed_groups = HIDDEN // GROUP_SIZE // 4
    expected = (
        (
            gateup_output,
            (NUM_EXPERTS, EXPERT_SLAB, GATE_UP),
            (EXPERT_SLAB * GATE_UP, GATE_UP, 1),
            torch.bfloat16,
        ),
        (
            output,
            (NUM_EXPERTS, EXPERT_SLAB, HIDDEN),
            (EXPERT_SLAB * HIDDEN, HIDDEN, 1),
            torch.float8_e4m3fn,
        ),
        (
            output_scale,
            (NUM_EXPERTS, packed_groups, EXPERT_SLAB),
            (packed_groups * EXPERT_SLAB, EXPERT_SLAB, 1),
            torch.int32,
        ),
        (masked_m, (NUM_EXPERTS,), (1,), torch.int32),
    )
    for tensor, shape, stride, dtype in expected:
        if (
            tuple(tensor.shape) != shape
            or tuple(tensor.stride()) != stride
            or tensor.dtype != dtype
            or tensor.storage_offset() != 0
            or not tensor.is_cuda
        ):
            raise RuntimeError(
                f"{KERNEL_SYMBOL}: ABI mismatch for a tensor with shape "
                f"{tuple(tensor.shape)} stride {tuple(tensor.stride())} "
                f"dtype {tensor.dtype}; expected {shape} / {stride} / {dtype}"
            )
    if int(group_size) != GROUP_SIZE or int(topk) != TOPK:
        raise RuntimeError(
            f"{KERNEL_SYMBOL}: requires group_size={GROUP_SIZE} topk={TOPK}"
        )
    if int(num_real_tokens) not in (16, 32):
        raise RuntimeError(
            f"{KERNEL_SYMBOL}: requires a host-known M16 or M32 bucket"
        )


def _launch(
    gateup_output: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
    masked_m: torch.Tensor,
    num_real_tokens: int,
) -> None:
    grid = (int(num_real_tokens) * TOPK,)
    infini_kernel_glm52_moe_swiglu_quant_decode_validcta[grid](
        gateup_output,
        output,
        output_scale,
        masked_m,
        gateup_output.stride(0),
        gateup_output.stride(1),
        output.stride(0),
        output.stride(1),
        output_scale.stride(0),
        output_scale.stride(1),
        output_scale.stride(2),
        NUM_EXPERTS=NUM_EXPERTS,
        HIDDEN=HIDDEN,
        GROUP_SIZE=GROUP_SIZE,
        BLOCK_N=BLOCK_N,
        num_warps=NUM_WARPS,
        launch_pdl=True,
    )


def initialize(*, gpu_id: int | None = None) -> None:
    """Compile the single exact specialization before warmup or graph capture.

    Both M buckets share one compiled kernel -- the grid is a launch argument,
    not a constexpr -- so one warm launch closes JIT for the whole campaign.
    """
    if _STATE.get("ready"):
        return
    device = torch.device("cuda", gpu_id if gpu_id is not None else 0)
    packed_groups = HIDDEN // GROUP_SIZE // 4
    gateup = torch.zeros(
        (NUM_EXPERTS, EXPERT_SLAB, GATE_UP), device=device, dtype=torch.bfloat16
    )
    output = torch.zeros(
        (NUM_EXPERTS, EXPERT_SLAB, HIDDEN),
        device=device,
        dtype=torch.float8_e4m3fn,
    )
    scale = torch.zeros(
        (NUM_EXPERTS, packed_groups, EXPERT_SLAB), device=device, dtype=torch.int32
    )
    # A zero mask makes every program take the early-return path; compilation is
    # static, so the whole kernel is still generated.
    masked_m = torch.zeros((NUM_EXPERTS,), device=device, dtype=torch.int32)
    for bucket in (16, 32):
        _launch(gateup, output, scale, masked_m, bucket)
    torch.cuda.synchronize(device)
    del gateup, output, scale, masked_m
    torch.cuda.empty_cache()
    _STATE.update({"ready": True, "device": str(device), "launches": 0})


def moe_swiglu_quant(
    *,
    gateup_output: torch.Tensor,
    output: torch.Tensor,
    output_scale: torch.Tensor,
    group_size: int,
    masked_m: torch.Tensor,
    topk: int,
    num_real_tokens: int,
) -> None:
    """Mutate ``output``/``output_scale`` in place; return None like stock."""
    if not _STATE.get("ready"):
        raise RuntimeError(
            f"{KERNEL_SYMBOL}: initialize() must run before the hot path"
        )
    _check_abi(
        gateup_output,
        output,
        output_scale,
        masked_m,
        group_size,
        topk,
        num_real_tokens,
    )
    _launch(gateup_output, output, output_scale, masked_m, num_real_tokens)
    _STATE["launches"] += 1
    return None


def runtime_evidence() -> dict[str, Any]:
    kernel = infini_kernel_glm52_moe_swiglu_quant_decode_validcta
    cache = getattr(kernel, "device_caches", None)
    compiled = []
    if cache is not None:
        for entry in cache.values():
            compiled.extend(
                sorted(
                    {
                        getattr(item, "name", None)
                        for item in entry[0].values()
                        if getattr(item, "name", None)
                    }
                )
            )
    return {
        "contract": "glm52-moe-swiglu-quant-decode-hotspot-v1",
        "hotspot_goal": HOTSPOT_GOAL,
        "candidate_identity": CANDIDATE_IDENTITY,
        "candidate_symbol": KERNEL_SYMBOL,
        "candidate_symbol_prefix": "infini_kernel_glm52_moe_swiglu_quant_decode",
        "api_version": INFINI_KERNEL_API_VERSION,
        "backend": "triton",
        "triton_version": triton.__version__,
        "block_n": BLOCK_N,
        "num_warps": NUM_WARPS,
        "group_size": GROUP_SIZE,
        "topk": TOPK,
        "num_experts": NUM_EXPERTS,
        "expert_slab": EXPERT_SLAB,
        "gate_up": GATE_UP,
        "hidden": HIDDEN,
        "grid_rows_per_bucket": {"16": 16 * TOPK, "32": 32 * TOPK},
        "stock_grid_rows": EXPERT_SLAB * TOPK,
        "pdl": True,
        "pdl_wait_after_mask_scan": True,
        "pdl_trigger_before_stores": True,
        "packed_ue8m0": True,
        "scale_adapter": False,
        "extra_launches": 0,
        "host_count_read": False,
        "production_default": False,
        "compiled_kernel_names": sorted(set(compiled)),
        "launches": _STATE.get("launches", 0),
        "ready": bool(_STATE.get("ready")),
    }


def _reset_for_tests() -> None:
    _STATE.clear()
