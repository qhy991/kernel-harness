"""Task-10 CUTLASS 4.2.1 packed-UE8M0 one-SM candidate."""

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


_MANIFEST_PATH = Path(
    os.environ["TASK10_CUTLASS_MANIFEST"]
).expanduser().resolve()
_MANIFEST = json.loads(_MANIFEST_PATH.read_text())
_SHARED_OBJECT = Path(_MANIFEST["shared_object"]).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if _sha256(_SHARED_OBJECT) != _MANIFEST["shared_object_sha256"]:
    raise RuntimeError("Task-10 CUTLASS binary does not match its manifest")
for _source, _expected_sha in _MANIFEST["sources"].items():
    if _sha256(Path(_source)) != _expected_sha:
        raise RuntimeError(f"Task-10 CUTLASS source drift: {_source}")

_SPEC = importlib.util.spec_from_file_location(
    _MANIFEST["module_name"], _SHARED_OBJECT
)
if _SPEC is None or _SPEC.loader is None:
    raise RuntimeError("cannot import Task-10 CUTLASS extension")
_EXTENSION = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_EXTENSION)

CANDIDATE_IDENTITY = (
    f"task10-cutlass-{_MANIFEST['variant']}-"
    f"{_MANIFEST['shared_object_sha256'][:12]}"
)
IDENTITY_CONTROL = False
DECLARED_FALLBACK = False
ARTIFACT_PATHS = (
    _MANIFEST_PATH,
    _SHARED_OBJECT,
    *(Path(path) for path in _MANIFEST["sources"]),
)

_TARGET_M = int(_MANIFEST["bucket_m"])
_TARGET_N = 4096
_TARGET_K = 2048
_EXTENSION_HITS = 0


def _assert_target_abi(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor | None = None,
) -> None:
    expected = (
        activation.dtype == torch.float8_e4m3fn
        and tuple(activation.shape) == (_TARGET_M, _TARGET_K)
        and tuple(activation.stride()) == (_TARGET_K, 1)
        and activation_scale.dtype == torch.int32
        and tuple(activation_scale.shape) == (_TARGET_M, _TARGET_K // 512)
        and tuple(activation_scale.stride()) == (1, _TARGET_M)
        and weight.dtype == torch.float8_e4m3fn
        and tuple(weight.shape) == (_TARGET_N, _TARGET_K)
        and tuple(weight.stride()) == (_TARGET_K, 1)
        and weight_scale.dtype == torch.int32
        and tuple(weight_scale.shape) == (_TARGET_N, _TARGET_K // 512)
        and tuple(weight_scale.stride()) == (1, _TARGET_N)
    )
    if out is not None:
        expected = (
            expected
            and out.dtype == torch.bfloat16
            and tuple(out.shape) == (_TARGET_M, _TARGET_N)
            and tuple(out.stride()) == (_TARGET_N, 1)
        )
    if not expected:
        raise RuntimeError(
            "candidate reached outside exact Task-10 packed M bucket ABI"
        )


@register_custom_op(mutates_args=["out"])
def task10_cutlass_fp8_fp8_bf16_nt(
    activation: torch.Tensor,
    activation_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    out: torch.Tensor,
) -> None:
    global _EXTENSION_HITS
    _assert_target_abi(
        activation, activation_scale, weight, weight_scale, out
    )
    _EXTENSION.run(
        weight, weight_scale, activation, activation_scale, out
    )
    _EXTENSION_HITS += 1


def matmul(
    activation: torch.Tensor,
    weight: torch.Tensor,
    activation_scale: torch.Tensor,
    weight_scale: torch.Tensor,
    block_size: list[int],
    output_dtype: torch.dtype,
) -> torch.Tensor:
    if list(block_size) != [128, 128] or output_dtype != torch.bfloat16:
        raise RuntimeError(
            "Task-10 candidate requires K128/N128 scales and BF16 output"
        )
    m, n, k, out = prepare_block_fp8_matmul_inputs(
        activation,
        weight,
        activation_scale,
        weight_scale,
        block_size,
        output_dtype,
    )
    if (m, n, k) != (_TARGET_M, _TARGET_N, _TARGET_K):
        raise RuntimeError("Task-10 candidate has no non-target route")
    if out.dtype != torch.bfloat16:
        raise RuntimeError("Task-10 output must remain BF16")
    task10_cutlass_fp8_fp8_bf16_nt(
        activation, activation_scale, weight, weight_scale, out
    )
    return out


def linear(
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
        raise RuntimeError(
            "Task-10 candidate has no unsupported apply fallback"
        )
    input_2d = input.view(-1, input.shape[-1])
    output_shape = [*input.shape[:-1], weight.shape[0]]
    quantized, activation_scale = sglang_per_token_group_quant_fp8(
        input_2d,
        block_size[1],
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    return matmul(
        quantized,
        weight,
        activation_scale,
        weight_scale,
        block_size,
        input.dtype,
    ).view(*output_shape)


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
            inputs["weight_fp8"],
            inputs["weight_scale"],
            inputs["x_fp8"],
            inputs["x_scale"],
            out,
        )
    )


def extension_hits() -> int:
    return _EXTENSION_HITS


def run(inputs: dict[str, Any], runtime: Any) -> torch.Tensor:
    if runtime.workload.family != "packed_fp8_gemm":
        raise RuntimeError(
            "runner candidate is scoped only to packed Task-10 leaves"
        )
    return matmul(
        inputs["x_fp8"],
        inputs["weight_fp8"],
        inputs["x_scale"],
        inputs["weight_scale"],
        inputs["block_size"],
        torch.bfloat16,
    )
