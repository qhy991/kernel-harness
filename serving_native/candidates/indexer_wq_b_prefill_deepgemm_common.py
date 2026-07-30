"""Fail-closed current-source DeepGEMM variants for Task 12.

The only experimental variable is ``compiled_dims``.  Quantization, packed
UE8M0 scale storage, output dtype, stream, and every C4Indexer consumer remain
owned by the current SGLang source.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from serving_native.package_provenance import distribution_tree_record

_HERE = Path(__file__).resolve()
_HARNESS_ROOT = _HERE.parents[2]
_SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", _HARNESS_ROOT.parent / "sglang")
).resolve()

ARTIFACT_PATHS = (
    str(_HERE),
    str(
        _SGLANG_ROOT
        / "python/sglang/kernels/ops/quantization/fp8_kernel.py"
    ),
    str(
        _SGLANG_ROOT
        / "python/sglang/srt/layers/attention/dsv4/indexer.py"
    ),
    str(
        _SGLANG_ROOT
        / "python/sglang/srt/layers/quantization/fp8.py"
    ),
    str(
        _SGLANG_ROOT
        / "python/sglang/srt/layers/quantization/fp8_utils.py"
    ),
    str(_HARNESS_ROOT / "serving_native/task10_region.py"),
    str(_HARNESS_ROOT / "serving_native/package_provenance.py"),
)

EXPECTED_DEEP_GEMM_TREE = {
    "version": "0.1.4",
    "tree_sha256": (
        "8d29fc1c1a74e41d03464617a58ce50f63c6570430e1b8815abae84e7d815ed4"
    ),
    "file_count": 872,
    "total_bytes": 29479319,
}
DEEP_GEMM_TREE = distribution_tree_record("sgl-deep-gemm")
if DEEP_GEMM_TREE != EXPECTED_DEEP_GEMM_TREE:
    raise RuntimeError(
        "Task 12 DeepGEMM distribution identity mismatch: "
        f"expected {EXPECTED_DEEP_GEMM_TREE}, found {DEEP_GEMM_TREE}"
    )


def validate_leaf_abi(
    a: Any,
    b: Any,
    a_scale: Any,
    b_scale: Any,
    block_size: Any,
    output_dtype: Any,
) -> None:
    import torch

    if (
        tuple(a.shape) != (4096, 2048)
        or a.dtype != torch.float8_e4m3fn
        or not a.is_cuda
        or not a.is_contiguous()
        or tuple(a_scale.shape) != (4096, 4)
        or a_scale.dtype != torch.int32
        or not a_scale.is_cuda
        or tuple(a_scale.stride()) != (1, 4096)
        or tuple(b.shape) != (4096, 2048)
        or b.dtype != torch.float8_e4m3fn
        or not b.is_cuda
        or not b.is_contiguous()
        or tuple(b_scale.shape) != (4096, 4)
        or b_scale.dtype != torch.int32
        or not b_scale.is_cuda
        or tuple(b_scale.stride()) != (1, 4096)
        or a.device != b.device
        or a.device != a_scale.device
        or a.device != b_scale.device
        or tuple(block_size) != (128, 128)
        or output_dtype != torch.bfloat16
    ):
        raise RuntimeError("Task 12 rejects non-production packed wq_b ABI")


class DeepGemmVariant:
    """One per-call compiled-dimension specialization."""

    def __init__(self, compiled_dims: str):
        if compiled_dims not in ("", "nk", "mnk"):
            raise ValueError(f"unsupported compiled_dims={compiled_dims!r}")
        self.compiled_dims = compiled_dims
        self.custom_op: Any = None

    def launch_into(
        self,
        a: Any,
        a_scale: Any,
        b: Any,
        b_scale: Any,
        out: Any,
    ) -> None:
        import deep_gemm
        from sglang.srt.layers.deep_gemm_wrapper import compile_utils
        from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
            _sanity_check_input,
        )

        lhs = (a, a_scale)
        rhs = (b, b_scale)
        _sanity_check_input(lhs)
        _sanity_check_input(rhs)
        kernel_type = compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16
        with compile_utils.deep_gemm_execution_hook(
            4096, 4096, 2048, 1, kernel_type
        ):
            deep_gemm.fp8_gemm_nt(
                lhs,
                rhs,
                out,
                compiled_dims=self.compiled_dims,
            )

    def register_custom_op(self, op_name: str) -> None:
        from sglang.srt.utils.custom_op import register_custom_op

        variant = self

        def implementation(
            a: torch.Tensor,
            a_scale: torch.Tensor,
            b: torch.Tensor,
            b_scale: torch.Tensor,
            out: torch.Tensor,
        ) -> None:
            variant.launch_into(a, a_scale, b, b_scale, out)

        self.custom_op = register_custom_op(
            implementation,
            op_name=op_name,
            mutates_args=["out"],
        )

    def gemm(
        self,
        a: Any,
        b: Any,
        a_scale: Any,
        b_scale: Any,
        block_size: Any,
        output_dtype: Any,
    ) -> Any:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            prepare_block_fp8_matmul_inputs,
        )

        m, n, k, out = prepare_block_fp8_matmul_inputs(
            a,
            b,
            a_scale,
            b_scale,
            block_size,
            output_dtype,
        )
        if (
            (m, n, k) != (4096, 4096, 2048)
            or tuple(a_scale.stride()) != (1, 4096)
            or tuple(b_scale.stride()) != (1, 4096)
        ):
            raise RuntimeError("Task 12 rejects non-production packed wq_b ABI")
        if self.custom_op is None:
            raise RuntimeError("Task 12 DeepGEMM custom op was not registered")
        self.custom_op(a, a_scale, b, b_scale, out)
        return out

    def linear(
        self,
        input: Any,
        weight: Any,
        block_size: Any,
        weight_scale: Any,
        input_scale: Any = None,
        bias: Any = None,
    ) -> Any:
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
            raise RuntimeError(
                "Task 12 rejects non-production BF16 wq_b apply ABI"
            )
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

    @staticmethod
    def _validate_workload(runtime: Any) -> None:
        p = runtime.workload.params
        if (
            runtime.workload.phase != "prefill"
            or p.get("forward_mode") != "extend"
            or (p.get("m"), p.get("n"), p.get("k"))
            != (4096, 4096, 2048)
            or p.get("prefix")
            != "model.layers.3.self_attn.indexer.wq_b"
            or p.get("scale_format") != "packed_int32_ue8m0_k128"
        ):
            raise RuntimeError("Task 12 candidate rejects workload metadata")

    def run(self, inputs: dict[str, Any], runtime: Any) -> Any:
        self._validate_workload(runtime)
        if runtime.workload.family == "packed_fp8_gemm":
            if runtime.workload.params.get("boundary") != "packed_gemm_leaf":
                raise RuntimeError("Task 12 leaf boundary mismatch")
            return self.gemm(
                inputs["x_fp8"],
                inputs["weight_fp8"],
                inputs["x_scale"],
                inputs["weight_scale"],
                inputs["block_size"],
                runtime.torch.bfloat16,
            )
        if runtime.workload.family != "indexer_wq_b_region":
            raise RuntimeError("Task 12 candidate has no unsupported fallback")
        if inputs["boundary"] not in {
            "apply",
            "compute_q",
            "prepare_normal",
            "full_normal",
        }:
            raise RuntimeError("Task 12 region boundary mismatch")
        return inputs["region"].run_with_linear(
            inputs["boundary"], self.linear
        )
