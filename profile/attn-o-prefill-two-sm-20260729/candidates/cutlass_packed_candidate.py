"""Task-05 CUTLASS 4.2.1 packed-UE8M0 candidate."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import torch

from sglang.kernels.ops.quantization.fp8_kernel import (
    prepare_block_fp8_matmul_inputs,
    sglang_per_token_group_quant_fp8,
)
from sglang.srt.utils.custom_op import register_custom_op


_MANIFEST_PATH = Path(os.environ["TASK05_CUTLASS_MANIFEST"]).expanduser().resolve()
_MANIFEST = json.loads(_MANIFEST_PATH.read_text())
_SHARED_OBJECT = Path(_MANIFEST["shared_object"]).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if _sha256(_SHARED_OBJECT) != _MANIFEST["shared_object_sha256"]:
    raise RuntimeError("Task-05 CUTLASS shared object does not match its manifest")
for _source, _expected_sha in _MANIFEST["sources"].items():
    if _sha256(Path(_source)) != _expected_sha:
        raise RuntimeError(f"Task-05 CUTLASS source drift: {_source}")

_SPEC = importlib.util.spec_from_file_location(
    _MANIFEST["module_name"], _SHARED_OBJECT
)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("cannot import Task-05 CUTLASS extension")
_EXTENSION = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_EXTENSION)

CANDIDATE_IDENTITY = (
    f"task05-cutlass-{_MANIFEST['variant']}-"
    f"{_MANIFEST['shared_object_sha256'][:12]}"
)
IDENTITY_CONTROL = False
DECLARED_FALLBACK = False
ARTIFACT_PATHS = (
    _MANIFEST_PATH,
    _SHARED_OBJECT,
    *(Path(path) for path in _MANIFEST["sources"]),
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


def _ordered_extension_args(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    if int(_MANIFEST["transpose"]):
        return b, b_scale, a, a_scale, out
    return a, a_scale, b, b_scale, out


@register_custom_op(mutates_args=["out"])
def task05_cutlass_fp8_fp8_bf16_nt(
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    _assert_target_abi(a, a_scale, b, b_scale, out)
    _EXTENSION.run(*_ordered_extension_args(a, a_scale, b, b_scale, out))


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
    task05_cutlass_fp8_fp8_bf16_nt(a, a_scale, b, b_scale, out)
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
    return _matmul(
        q_input,
        weight,
        x_scale,
        weight_scale,
        block_size,
        input.dtype,
    ).to(dtype=input.dtype).view(*output_shape)


def prepare(inputs: dict[str, Any], runtime: Any) -> None:
    family = runtime.workload.family
    if family == "packed_fp8_gemm":
        return
    if family not in {"fp8_linear_apply", "fp8_row_parallel_region"}:
        raise RuntimeError("candidate is scoped only to the Task-05 boundaries")
    inputs["candidate_layer"].quant_method.w8a8_block_fp8_linear = _linear


def inspect(inputs: dict[str, Any]) -> list[int]:
    _assert_target_abi(
        inputs["x_fp8"],
        inputs["x_scale"],
        inputs["weight_fp8"],
        inputs["weight_scale"],
    )
    out = torch.empty(
        (_TARGET_M, _TARGET_N),
        dtype=torch.bfloat16,
        device=inputs["x_fp8"].device,
    )
    return list(
        _EXTENSION.inspect(
            *_ordered_extension_args(
                inputs["x_fp8"],
                inputs["x_scale"],
                inputs["weight_fp8"],
                inputs["weight_scale"],
                out,
            )
        )
    )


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
