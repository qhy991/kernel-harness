"""Task-05 DeepGEMM overlay candidate with the production FP8 wrappers intact."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import torch


_MANIFEST_PATH = Path(
    os.environ["TASK05_DEEPGEMM_MANIFEST"]
).expanduser().resolve()
_TOOLING_DIR = _MANIFEST_PATH.parent
if str(_TOOLING_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLING_DIR))

from loader import load_dual  # noqa: E402


_STOCK, _FORK = load_dual(_MANIFEST_PATH)
_MANIFEST = json.loads(_MANIFEST_PATH.read_text())
_FORK_ROOT = Path(_MANIFEST["fork_root"]).resolve()
_PACKAGE_DIR = Path(_MANIFEST["package_dir"]).resolve()
_PROVENANCE_PATH = Path(_MANIFEST["provenance"]).resolve()

# Both runtimes are independent. Reproduce the reached production policy on
# the fork; the runner applies the same worker hook to stock.
_FORK.set_pdl(True)
_FORK.set_num_sms(148)
if not _FORK.get_pdl() or int(_FORK.get_num_sms()) != 148:
    raise RuntimeError("Task-05 DeepGEMM overlay did not retain PDL=true/148 SM")

from sglang.kernels.ops.quantization.fp8_kernel import (  # noqa: E402
    prepare_block_fp8_matmul_inputs,
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.layers.deep_gemm_wrapper import compile_utils  # noqa: E402
from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (  # noqa: E402
    _sanity_check_input,
)
from sglang.srt.utils.custom_op import register_custom_op  # noqa: E402


# compile_utils initializes the stock cache environment while importing. The
# runner intentionally reaches stock once before prepare() switches the lazy
# fork Compiler to its independent cache.
_FORK_JIT_CACHE = str(Path(_MANIFEST["jit_cache_dir"]).resolve())

CANDIDATE_IDENTITY = os.environ.get(
    "TASK05_CANDIDATE_IDENTITY",
    f"task05_deepgemm_overlay:{_MANIFEST['active_commit']}",
)
IDENTITY_CONTROL = os.environ.get("TASK05_IDENTITY_CONTROL", "0") == "1"
DECLARED_FALLBACK = False
ARTIFACT_PATHS = (
    _MANIFEST_PATH,
    _PROVENANCE_PATH,
    _PACKAGE_DIR / "_C.so",
    _FORK_ROOT / "GLM52_OPT_COMMIT.txt",
    _FORK_ROOT / "provenance" / "bootstrap.json",
    _FORK_ROOT / "csrc" / "jit_kernels" / "heuristics" / "sm100.hpp",
    _FORK_ROOT / "csrc" / "jit_kernels" / "impls" / "sm100_fp8_fp4_gemm_1d1d.hpp",
    _FORK_ROOT
    / "deep_gemm"
    / "include"
    / "deep_gemm"
    / "impls"
    / "sm100_fp8_fp4_gemm_1d1d.cuh",
    _FORK_ROOT
    / "deep_gemm"
    / "include"
    / "deep_gemm"
    / "ptx"
    / "tcgen05.cuh",
)

_TARGET_M = 4096
_TARGET_N = 6144
_TARGET_K = 16384


def _assert_target_abi(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> None:
    expected = (
        a.dtype == torch.float8_e4m3fn
        and tuple(a.shape) == (_TARGET_M, _TARGET_K)
        and tuple(a.stride()) == (_TARGET_K, 1)
        and a_scale.dtype == torch.int32
        and tuple(a_scale.shape) == (_TARGET_M, _TARGET_K // 512)
        and tuple(a_scale.stride()) == (1, _TARGET_M)
        and b.dtype == torch.float8_e4m3fn
        and tuple(b.shape) == (_TARGET_N, _TARGET_K)
        and tuple(b.stride()) == (_TARGET_K, 1)
        and b_scale.dtype == torch.int32
        and tuple(b_scale.shape) == (_TARGET_N, _TARGET_K // 512)
        and tuple(b_scale.stride()) == (1, _TARGET_N)
    )
    if out is not None:
        expected = (
            expected
            and out.dtype == torch.bfloat16
            and tuple(out.shape) == (_TARGET_M, _TARGET_N)
            and tuple(out.stride()) == (_TARGET_N, 1)
        )
    if not expected:
        raise RuntimeError("candidate reached outside the exact Task-05 packed ABI")


@register_custom_op(mutates_args=["out"])
def task05_deep_gemm_fp8_fp8_bf16_nt(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    _assert_target_abi(a, a_scale, b, b_scale, out)
    lhs = (a, a_scale)
    rhs = (b, b_scale)
    _sanity_check_input(lhs)
    _sanity_check_input(rhs)
    with compile_utils.deep_gemm_execution_hook(
        _TARGET_M,
        _TARGET_N,
        _TARGET_K,
        1,
        compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16,
    ):
        _FORK.fp8_gemm_nt(lhs, rhs, out)


def _matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    a_scale: torch.Tensor,
    b_scale: torch.Tensor,
    block_size: list[int],
    output_dtype: torch.dtype,
) -> torch.Tensor:
    m, n, k, out = prepare_block_fp8_matmul_inputs(
        a,
        b,
        a_scale,
        b_scale,
        block_size,
        output_dtype,
    )
    if (m, n, k) != (_TARGET_M, _TARGET_N, _TARGET_K):
        raise RuntimeError("candidate has no non-target or fallback route")
    if out.dtype != torch.bfloat16:
        raise RuntimeError("Task-05 output must remain BF16")
    task05_deep_gemm_fp8_fp8_bf16_nt(a, a_scale, b, b_scale, out)
    return out


def _linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: list[int],
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        input_scale is not None
        or bias is not None
        or input.dtype != torch.bfloat16
        or tuple(input.shape) != (_TARGET_M, _TARGET_K)
        or tuple(weight.shape) != (_TARGET_N, _TARGET_K)
        or list(block_size) != [128, 128]
    ):
        raise RuntimeError("candidate has no non-target or fallback route")

    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]
    q_input, x_scale = sglang_per_token_group_quant_fp8(
        input_2d,
        block_size[1],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )

    # Preserve the production dispatch seam and require the pinned OPT0 stock
    # route to miss; accepting a selected stock implementation here would make
    # the candidate timing dishonest.
    from sglang.srt.layers.glm52_opt.dispatch import try_dispatch_fp8_gemm

    if (
        try_dispatch_fp8_gemm(
            q_input,
            weight,
            x_scale,
            weight_scale,
            block_size,
            input.dtype,
            bias=bias,
        )
        is not None
    ):
        raise RuntimeError("Task-05 candidate unexpectedly resolved to stock dispatch")

    output = _matmul(
        q_input,
        weight,
        x_scale,
        weight_scale,
        block_size,
        input.dtype,
    )
    return output.to(dtype=input.dtype).view(*output_shape)


def prepare(inputs: dict[str, Any], runtime: Any) -> None:
    os.environ["DG_JIT_CACHE_DIR"] = _FORK_JIT_CACHE
    family = runtime.workload.family
    if family == "packed_fp8_gemm":
        return
    if family not in {"fp8_linear_apply", "fp8_row_parallel_region"}:
        raise RuntimeError("candidate is scoped only to the Task-05 boundaries")
    layer = inputs["candidate_layer"]
    layer.quant_method.w8a8_block_fp8_linear = _linear


def run(inputs: dict[str, Any], runtime: Any) -> torch.Tensor:
    family = runtime.workload.family
    if family == "packed_fp8_gemm":
        return _matmul(
            inputs["x_fp8"],
            inputs["weight_fp8"],
            inputs["x_scale"],
            inputs["weight_scale"],
            inputs["block_size"],
            torch.bfloat16,
        )
    if family == "fp8_linear_apply":
        layer = inputs["candidate_layer"]
        return layer.quant_method.apply(layer, inputs["x"])
    if family == "fp8_row_parallel_region":
        output, output_bias = inputs["candidate_layer"](inputs["x"])
        if output_bias is not None:
            raise RuntimeError("bias-free attention O candidate returned a bias")
        return output
    raise RuntimeError("candidate is scoped only to the Task-05 boundaries")
