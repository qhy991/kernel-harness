"""Task02 production-integrated packed-UE8M0 compiled-N/K candidate.

This candidate exercises the default-off SGLang layer configurator and exact
EXTEND-M4096 context.  It does not install a private GEMM callable, dispatch
through the archived registry, or call the harness reference.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

from serving_native.package_provenance import distribution_tree_record

CANDIDATE_IDENTITY = (
    "task02:SGLang default-off fused-QKV-A prefill compiled_dims='nk' integration"
)
_KERNEL_HARNESS_ROOT = Path(__file__).resolve().parents[2]
_SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", _KERNEL_HARNESS_ROOT.parent / "sglang")
).resolve()
ARTIFACT_PATHS = (
    str(_SGLANG_ROOT / "python/sglang/kernels/ops/quantization/fp8_kernel.py"),
    str(
        _SGLANG_ROOT
        / "python/sglang/srt/layers/deep_gemm_wrapper/compile_utils.py"
    ),
    str(
        _SGLANG_ROOT
        / "python/sglang/srt/layers/deep_gemm_wrapper/configurer.py"
    ),
    str(
        _SGLANG_ROOT
        / "python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py"
    ),
    str(_SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt/context.py"),
    str(_SGLANG_ROOT / "python/sglang/srt/layers/quantization/fp8.py"),
    str(_SGLANG_ROOT / "python/sglang/srt/layers/quantization/fp8_utils.py"),
    str(_SGLANG_ROOT / "python/sglang/srt/models/deepseek_v2.py"),
    str(_SGLANG_ROOT / "python/sglang/srt/environ.py"),
    str(_SGLANG_ROOT / "python/pyproject.toml"),
    str(_KERNEL_HARNESS_ROOT / "serving_native/package_provenance.py"),
)
_EXPECTED_DEEP_GEMM_TREE = {
    "version": "0.1.4",
    "tree_sha256": (
        "8d29fc1c1a74e41d03464617a58ce50f63c6570430e1b8815abae84e7d815ed4"
    ),
    "file_count": 872,
    "total_bytes": 29479319,
}
_DEEP_GEMM_TREE = distribution_tree_record("sgl-deep-gemm")
if _DEEP_GEMM_TREE != _EXPECTED_DEEP_GEMM_TREE:
    raise RuntimeError(
        "Task02 DeepGEMM distribution-tree identity mismatch: "
        f"expected {_EXPECTED_DEEP_GEMM_TREE}, found {_DEEP_GEMM_TREE}"
    )
CANDIDATE_CONFIGURATION = {
    "attempt": "A1-production-integration",
    "feature_flag": "SGLANG_OPT_GLM52_FUSED_QKV_A_PREFILL_DIRECT_NK",
    "feature_default": False,
    "forward_mode": "EXTEND",
    "compiled_dims": "nk",
    "stock_compiled_dims": "",
    "m": 4096,
    "n": 2624,
    "k": 6144,
    "block_size": [128, 128],
    "scale_format": "packed_int32_ue8m0",
    "pdl_change": False,
    "deep_gemm_distribution": _DEEP_GEMM_TREE,
}

_CANDIDATE_LAYERS: dict[tuple[int, int], object] = {}
_VALIDATED_WORKLOAD = None
_VALIDATED_BOUNDARY: str | None = None
_CONTEXT_PROVED = False


def _validate_workload(runtime) -> str:
    global _VALIDATED_BOUNDARY
    global _VALIDATED_WORKLOAD

    if runtime.workload is _VALIDATED_WORKLOAD:
        if _VALIDATED_BOUNDARY is None:
            raise RuntimeError("Task02 cached workload boundary is missing")
        return _VALIDATED_BOUNDARY

    params = runtime.workload.params
    if (
        runtime.workload.phase != "prefill"
        or params.get("forward_mode") != "extend"
        or params.get("m") != 4096
        or params.get("n") != 2624
        or params.get("k") != 6144
        or params.get("projection_topology")
        != "replicated_attn_tp1_no_input_scatter_no_collective"
    ):
        raise RuntimeError("Task02 integrated candidate rejects non-target metadata")
    boundary = params.get("boundary")
    if boundary not in (
        "packed_gemm_leaf",
        "fp8_linear_apply",
        "projection_split_two_rmsnorm",
    ):
        raise RuntimeError(f"Task02 integrated candidate rejects boundary {boundary!r}")
    _VALIDATED_WORKLOAD = runtime.workload
    _VALIDATED_BOUNDARY = boundary
    return boundary


def _candidate_layer(inputs):
    from sglang.srt.layers.quantization.fp8 import (
        Fp8Config,
        Fp8LinearMethod,
        configure_glm52_fused_qkv_a_prefill_direct_nk,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        Glm52FusedQkvADecodeDirectNkRunner,
    )

    key = (id(inputs["weight_fp8"]), id(inputs["weight_scale"]))
    layer = _CANDIDATE_LAYERS.get(key)
    if layer is not None:
        if (
            layer.weight is not inputs["weight_fp8"]
            or layer.weight_scale_inv is not inputs["weight_scale"]
        ):
            raise RuntimeError("Task02 integrated candidate tensor identity drift")
        return layer

    config = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    layer = SimpleNamespace(
        weight=inputs["weight_fp8"],
        weight_scale_inv=inputs["weight_scale"],
        prefix="model.layers.0.self_attn.fused_qkv_a_proj_with_mqa",
        input_size_per_partition=6144,
        output_size_per_partition=2624,
        quant_method=Fp8LinearMethod(config),
    )
    if not configure_glm52_fused_qkv_a_prefill_direct_nk(layer):
        raise RuntimeError("explicit Task02 integration rejected the exact layer")
    if not isinstance(
        layer.quant_method.w8a8_block_fp8_linear,
        Glm52FusedQkvADecodeDirectNkRunner,
    ):
        raise TypeError("Task02 integration did not bind its layer-private runner")
    if not getattr(layer, "_glm52_fused_qkv_a_prefill_direct_nk", False):
        raise RuntimeError("Task02 integration did not mark the exact prefill layer")
    _CANDIDATE_LAYERS[key] = layer
    return layer


def run(inputs, runtime):
    global _CONTEXT_PROVED

    boundary = _validate_workload(runtime)
    if boundary == "packed_gemm_leaf":
        from sglang.srt.layers.quantization.fp8_utils import (
            _glm52_fused_qkv_a_prefill_direct_nk_packed_gemm,
        )

        return _glm52_fused_qkv_a_prefill_direct_nk_packed_gemm(
            inputs["x_fp8"],
            inputs["weight_fp8"],
            inputs["x_scale"],
            inputs["weight_scale"],
            inputs["block_size"],
            runtime.torch.bfloat16,
        )

    from sglang.srt.layers.glm52_opt.context import (
        fused_qkv_a_direct_nk_context,
        get_fused_qkv_a_direct_nk_context,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    layer = _candidate_layer(inputs)
    with fused_qkv_a_direct_nk_context(
        ForwardMode.EXTEND,
        4096,
        allow_decode=False,
        allow_prefill=True,
    ):
        if not _CONTEXT_PROVED:
            if get_fused_qkv_a_direct_nk_context() != (ForwardMode.EXTEND, 4096):
                raise RuntimeError("Task02 integration context failed closed")
            _CONTEXT_PROVED = True
        return runtime.run_fused_qkv_a_boundary(inputs, layer)
