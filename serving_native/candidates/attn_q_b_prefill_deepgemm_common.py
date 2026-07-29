"""Current-source Task 04 DeepGEMM per-call specialization implementation."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

_HERE = Path(__file__).resolve()
_REPO_ROOT = _HERE.parents[2]
_SGLANG_ROOT = _REPO_ROOT.parent / "sglang"
ARTIFACT_PATHS = (
    str(
        _SGLANG_ROOT
        / "third_party/DeepGEMM-GLM52/deep_gemm/include/deep_gemm/"
        "impls/sm100_fp8_fp4_gemm_1d1d.cuh"
    ),
    str(
        _SGLANG_ROOT
        / "third_party/DeepGEMM-GLM52/csrc/jit_kernels/impls/"
        "sm100_fp8_fp4_gemm_1d1d.hpp"
    ),
    str(
        _SGLANG_ROOT
        / "python/sglang/kernels/ops/quantization/fp8_kernel.py"
    ),
    str(_SGLANG_ROOT / "python/sglang/srt/layers/quantization/fp8.py"),
)


def validate_leaf_abi(a, b, a_scale, b_scale, block_size, output_dtype) -> None:
    import torch

    if (
        tuple(a.shape) != (4096, 2048)
        or a.dtype != torch.float8_e4m3fn
        or not a.is_cuda
        or not a.is_contiguous()
        or tuple(a_scale.shape) != (4096, 4)
        or a_scale.dtype != torch.int32
        or tuple(a_scale.stride()) != (1, 4096)
        or tuple(b.shape) != (16384, 2048)
        or b.dtype != torch.float8_e4m3fn
        or not b.is_cuda
        or not b.is_contiguous()
        or tuple(b_scale.shape) != (16384, 4)
        or b_scale.dtype != torch.int32
        or tuple(b_scale.stride()) != (1, 16384)
        or a.device != b.device
        or a.device != a_scale.device
        or a.device != b_scale.device
        or tuple(block_size) != (128, 128)
        or output_dtype != torch.bfloat16
    ):
        raise RuntimeError("Task 04 rejects non-production packed q_b ABI")


class DeepGemmVariant:
    def __init__(self, compiled_dims: str):
        if compiled_dims not in ("", "nk", "mnk"):
            raise ValueError(f"unsupported compiled_dims={compiled_dims!r}")
        self.compiled_dims = compiled_dims
        self.layers: dict[tuple[int, int], object] = {}

    def gemm(
        self,
        a,
        b,
        a_scale,
        b_scale,
        block_size,
        output_dtype,
    ):
        import deep_gemm

        validate_leaf_abi(
            a,
            b,
            a_scale,
            b_scale,
            block_size,
            output_dtype,
        )
        out = a.new_empty((4096, 16384), dtype=output_dtype)
        deep_gemm.fp8_gemm_nt(
            (a, a_scale),
            (b, b_scale),
            out,
            compiled_dims=self.compiled_dims,
        )
        return out

    def linear(
        self,
        input,
        weight,
        block_size,
        weight_scale,
        input_scale=None,
        bias=None,
    ):
        import torch
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )

        if (
            input_scale is not None
            or bias is not None
            or tuple(input.shape) != (4096, 2048)
            or input.dtype != torch.bfloat16
            or not input.is_cuda
            or not input.is_contiguous()
        ):
            raise RuntimeError("Task 04 rejects non-production BF16 q_b apply ABI")
        q_input, x_scale = sglang_per_token_group_quant_fp8(
            input,
            128,
            column_major_scales=True,
            scale_tma_aligned=True,
            scale_ue8m0=True,
        )
        return self.gemm(
            q_input,
            weight,
            x_scale,
            weight_scale,
            block_size,
            torch.bfloat16,
        )

    def layer(self, inputs):
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod

        key = (id(inputs["weight_fp8"]), id(inputs["weight_scale"]))
        layer = self.layers.get(key)
        if layer is not None:
            if (
                layer.weight is not inputs["weight_fp8"]
                or layer.weight_scale_inv is not inputs["weight_scale"]
            ):
                raise RuntimeError("Task 04 candidate tensor identity drift")
            return layer

        method = Fp8LinearMethod(
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[128, 128],
            )
        )
        method.w8a8_block_fp8_linear = self.linear
        layer = SimpleNamespace(
            weight=inputs["weight_fp8"],
            weight_scale_inv=inputs["weight_scale"],
            prefix="model.layers.0.self_attn.q_b_proj",
            input_size_per_partition=2048,
            output_size_per_partition=16384,
            quant_method=method,
        )
        self.layers[key] = layer
        return layer

    def run(self, inputs, runtime):
        p = runtime.workload.params
        if (
            runtime.workload.phase != "prefill"
            or p.get("forward_mode") != "extend"
            or (p.get("m"), p.get("n"), p.get("k"))
            != (4096, 16384, 2048)
            or p.get("stream_policy") != "attention_current_stream"
        ):
            raise RuntimeError("Task 04 candidate rejects non-promotional metadata")
        boundary = p.get("boundary")
        if boundary == "packed_gemm_leaf":
            return self.gemm(
                inputs["x_fp8"],
                inputs["weight_fp8"],
                inputs["x_scale"],
                inputs["weight_scale"],
                inputs["block_size"],
                runtime.torch.bfloat16,
            )
        if boundary not in (
            "fp8_linear_apply",
            "q_a_norm_q_b_view_split_rope",
        ):
            raise RuntimeError(f"Task 04 candidate rejects boundary {boundary!r}")
        return runtime.run_attn_q_b_boundary(inputs, self.layer(inputs))
