"""Schema-v2 candidate for the real Fp8LinearMethod.apply O-projection path."""

import os
from types import SimpleNamespace

from sglang.srt.layers.glm52_opt.context import attn_o_direct_nk_context
from sglang.srt.model_executor.forward_batch_info import ForwardMode

CANDIDATE_IDENTITY = "goal27 GLM-5.2 attention O exact-apply fixed-N/K dispatch"
DECLARED_FALLBACK = False

_ALLOWED_WORKLOADS = {
    16: "linear_attn_o_apply_decode_m16",
    32: "linear_attn_o_apply_decode_m32",
}
_cached_inputs = None
_cached_candidate_layer = None


def _require(condition, message):
    if not condition:
        raise RuntimeError(f"goal27 candidate contract: {message}")


def _build_candidate_layer(inputs, runtime):
    from sglang.srt.layers.quantization import fp8_utils
    from sglang.srt.layers.quantization.fp8 import (
        Fp8LinearMethod,
        configure_glm52_attn_o_decode_direct_nk,
    )

    workload = runtime.workload
    _require(workload.family == "fp8_linear_apply", "wrong workload family")
    _require(workload.phase == "decode", "wrong workload phase")
    _require(workload.world_size == 1, "wrong workload world size")
    _require(
        workload.source_symbol
        == "sglang.srt.layers.quantization.fp8.Fp8LinearMethod.apply",
        "wrong production call boundary",
    )
    _require(
        os.environ.get("SGLANG_GLM52_OPT") == "0",
        "reference GLM optimization flag is not pinned off",
    )
    _require(
        os.environ.get("SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK") == "0",
        "task production flag is not pinned off",
    )

    x_bf16 = inputs["x_bf16"]
    weight = inputs["weight_fp8"]
    weight_scale = inputs["weight_scale"]
    stock_layer = inputs["stock_layer"]
    config = inputs["fp8_config"]
    m = int(x_bf16.shape[0])
    _require(_ALLOWED_WORKLOADS.get(m) == workload.name, "wrong named M bucket")
    _require(
        (workload.params["m"], workload.params["n"], workload.params["k"])
        == (m, 6144, 16384),
        "wrong workload shape",
    )

    torch = runtime.torch
    _require(tuple(x_bf16.shape) == (m, 16384), "wrong BF16 input shape")
    _require(x_bf16.dtype == torch.bfloat16, "input is not BF16")
    _require(x_bf16.is_cuda and x_bf16.is_contiguous(), "input ABI mismatch")
    _require(tuple(weight.shape) == (6144, 16384), "wrong FP8 weight shape")
    _require(weight.dtype == torch.float8_e4m3fn, "weight is not FP8 E4M3")
    _require(weight.is_cuda and weight.is_contiguous(), "weight ABI mismatch")
    _require(tuple(weight_scale.shape) == (6144, 32), "wrong scale shape")
    _require(tuple(weight_scale.stride()) == (1, 6144), "wrong scale stride")
    _require(weight_scale.dtype == torch.int32, "scale is not packed int32")
    _require(weight_scale.is_cuda, "scale is not on CUDA")
    _require(
        x_bf16.device == weight.device == weight_scale.device,
        "tensor devices differ",
    )

    stock_method = stock_layer.quant_method
    _require(isinstance(stock_method, Fp8LinearMethod), "stock method type drift")
    _require(stock_method.quant_config is config, "stock config identity drift")
    _require(
        getattr(stock_layer, "_serving_native_x_bf16", None) is x_bf16,
        "stock BF16 input is not shared",
    )
    _require(stock_layer.weight is weight, "stock weight is not shared")
    _require(
        stock_layer.weight_scale_inv is weight_scale,
        "stock scale is not shared",
    )
    _require(
        stock_layer.input_size_per_partition == 16384,
        "stock local-K topology drift",
    )
    _require(
        stock_method.w8a8_block_fp8_linear
        is fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback,
        "stock runner is not exact production stock",
    )
    _require(
        fp8_utils._is_sm100_supported,
        "device build is not SM100",
    )
    _require(
        fp8_utils.deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM,
        "JIT DeepGEMM is disabled",
    )
    _require(
        fp8_utils.deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
        "DeepGEMM packed UE8M0 ABI is unavailable",
    )
    _require(
        fp8_utils.deep_gemm_wrapper.DEEPGEMM_SUPPORTS_COMPILED_DIMS,
        "DeepGEMM compiled_dims ABI is unavailable",
    )
    _require(
        fp8_utils._is_glm52_attn_o_decode_direct_nk_build_supported(),
        "compiled-N/K build identity is unavailable",
    )

    candidate_method = Fp8LinearMethod(config)
    _require(candidate_method is not stock_method, "candidate method aliases stock")
    _require(
        candidate_method.w8a8_block_fp8_linear
        is fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback,
        "candidate did not start from exact stock runner",
    )
    # Production installs the dispatcher during module construction, before
    # packed checkpoint weights are available. Reproduce that ordering first,
    # then attach the runner-owned immutable tensors without copying them.
    candidate_layer = SimpleNamespace(
        prefix=stock_layer.prefix,
        input_size_per_partition=stock_layer.input_size_per_partition,
        quant_method=candidate_method,
        _serving_native_x_bf16=x_bf16,
    )
    _require(candidate_layer is not stock_layer, "candidate layer aliases stock")
    _require(
        configure_glm52_attn_o_decode_direct_nk(candidate_layer),
        "production configure rejected the candidate layer",
    )
    candidate_layer.weight = weight
    candidate_layer.weight_scale_inv = weight_scale
    candidate_runner = candidate_method.w8a8_block_fp8_linear
    _require(
        candidate_runner
        is fp8_utils.deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk_dispatch,
        "candidate runner is not the exact production dispatcher",
    )
    _require(candidate_runner is not stock_method.w8a8_block_fp8_linear, "runner alias")
    _require(
        candidate_layer._serving_native_x_bf16
        is stock_layer._serving_native_x_bf16
        is x_bf16,
        "candidate BF16 input identity drift",
    )
    _require(
        candidate_layer.weight is stock_layer.weight is weight,
        "candidate weight identity drift",
    )
    _require(
        candidate_layer.weight_scale_inv
        is stock_layer.weight_scale_inv
        is weight_scale,
        "candidate scale identity drift",
    )
    _require(
        candidate_layer._glm52_attn_o_decode_direct_nk is True,
        "production marker was not installed",
    )
    return candidate_layer


def get_candidate_layer(inputs, runtime):
    """Return one candidate layer per runner-owned immutable input dictionary."""
    global _cached_candidate_layer, _cached_inputs
    if _cached_inputs is not inputs:
        candidate_layer = _build_candidate_layer(inputs, runtime)
        _cached_inputs = inputs
        _cached_candidate_layer = candidate_layer
    return _cached_candidate_layer


def run(inputs, runtime):
    layer = get_candidate_layer(inputs, runtime)
    x_bf16 = inputs["x_bf16"]
    with attn_o_direct_nk_context(
        ForwardMode.DECODE,
        int(x_bf16.shape[0]),
    ):
        return layer.quant_method.apply(layer, x_bf16)
