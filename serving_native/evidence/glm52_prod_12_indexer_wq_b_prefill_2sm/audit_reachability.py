#!/usr/bin/env python3
"""CPU-only proof of the Task 12 checkpoint/config and current-source route."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
HARNESS_ROOT = HERE.parents[2]
SGLANG_ROOT = HARNESS_ROOT.parent / "sglang"
SGLANG_PYTHON = SGLANG_ROOT / "python"
if str(SGLANG_PYTHON) not in sys.path:
    sys.path.insert(0, str(SGLANG_PYTHON))

PREFIX = "model.layers.3.self_attn.indexer.wq_b"
PINNED_REVISION = "ba978f7d347eaf65d22f1a86833408afdb953541"
FP8_CONFIG_URL = (
    "https://huggingface.co/zai-org/GLM-5.2-FP8/resolve/"
    f"{PINNED_REVISION}/config.json"
)
NVFP4_CONFIG = Path(
    "/home/qinhaiyan/.cache/huggingface/hub/"
    "models--nvidia--GLM-5.2-NVFP4/snapshots/"
    "aec724e8c7b8ee9db3b48c01c320f63f9cdaf8aa/config.json"
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_meta(value: Any) -> dict[str, Any]:
    return {
        "shape": list(value.shape),
        "stride": list(value.stride()),
        "dtype": str(value.dtype),
        "device": str(value.device),
        "requires_grad": bool(value.requires_grad),
    }


def source_record(relative: str, needles: tuple[str, ...]) -> dict[str, Any]:
    path = SGLANG_ROOT / relative
    lines = path.read_text().splitlines()
    matches = []
    for number, line in enumerate(lines, 1):
        if any(needle in line for needle in needles):
            matches.append({"line": number, "text": line.strip()})
    if not matches:
        raise RuntimeError(f"none of {needles!r} found in {path}")
    return {
        "path": str(path),
        "relative_path": relative,
        "sha256": sha256_file(path),
        "matches": matches,
    }


def layer_record(layer: Any) -> dict[str, Any]:
    record = {
        "class": f"{type(layer).__module__}.{type(layer).__qualname__}",
        "prefix": PREFIX,
        "quant_method": (
            f"{type(layer.quant_method).__module__}."
            f"{type(layer.quant_method).__qualname__}"
        ),
        "weight": tensor_meta(layer.weight),
        "bias": layer.bias is not None,
    }
    if getattr(layer, "weight_scale_inv", None) is not None:
        record["weight_scale_inv"] = tensor_meta(layer.weight_scale_inv)
    return record


def main() -> int:
    # This artifact is intentionally runnable without a scheduler/GPU. Prevent
    # device discovery and then prove that the imports/layer construction did
    # not initialize CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch

    cuda_initialized_before = torch.cuda.is_initialized()

    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.layers.quantization.fp8 import Fp8Config
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
    from sglang.srt.runtime_context import get_parallel

    with urllib.request.urlopen(FP8_CONFIG_URL, timeout=30) as response:
        fp8_bytes = response.read()
    fp8_document = json.loads(fp8_bytes)
    fp8_quant = fp8_document["quantization_config"]
    fp8_config = Fp8Config.from_config(fp8_quant)

    nvfp4_bytes = NVFP4_CONFIG.read_bytes()
    nvfp4_document = json.loads(nvfp4_bytes)
    nvfp4_quant = nvfp4_document["quantization_config"]
    nvfp4_config = ModelOptFp4Config.from_config(nvfp4_quant)
    # The model loader injects a mapping. An empty mapping is sufficient for
    # this exact non-fused ReplicatedLinear selection proof.
    nvfp4_config.packed_modules_mapping = {}
    # ReplicatedLinear still consults the runtime TP context while validating
    # block-quant shapes. Supply the real acceptance topology without starting
    # a process group.
    with get_parallel().override(tp_size=8, tp_rank=0):
        fp8_layer = ReplicatedLinear(
            2048,
            4096,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=fp8_config,
            prefix=PREFIX,
        )
        nvfp4_layer = ReplicatedLinear(
            2048,
            4096,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=nvfp4_config,
            prefix=PREFIX,
        )

    ignored = fp8_quant.get(
        "modules_to_not_convert", fp8_quant.get("ignored_layers", [])
    )
    nv_ignored = nvfp4_quant.get(
        "ignore", nvfp4_quant.get("exclude_modules", [])
    )
    source = {
        "indexer": source_record(
            "python/sglang/srt/layers/attention/dsv4/indexer.py",
            (
                "self.wq_b = ReplicatedLinear(",
                "q, _ = self.wq_b(q_lora)",
                "fused_q_indexer_rope_hadamard_quant(",
                "if enable_multi_stream:",
                "topk_transform_512_v2(",
            ),
        ),
        "model_multi_stream": source_record(
            "python/sglang/srt/models/deepseek_v4.py",
            (
                "self._multi_stream_bs_limit =",
                "and get_is_capture_mode()",
                "and x.shape[0] <= self._multi_stream_bs_limit",
            ),
        ),
        "server_graph_policy": source_record(
            "python/sglang/srt/server_args.py",
            (
                '("DP attention", lambda: self._resolved().enable_dp_attention)',
                '"DeepSeek-V4 (heavy capture-pool memory pressure)"',
            ),
        ),
        "model_runner": source_record(
            "python/sglang/srt/model_executor/model_runner.py",
            (
                "self.prefill_cuda_graph_runner = self.eager_runner",
                "and self.prefill_cuda_graph_runner.can_run_graph(forward_batch)",
            ),
        ),
        "fp8": source_record(
            "python/sglang/srt/layers/quantization/fp8.py",
            (
                "requant_block_scale_ue8m0_for_deepgemm(",
                "deepgemm_w8a8_block_fp8_linear_with_fallback",
            ),
        ),
        "leaf": source_record(
            "python/sglang/kernels/ops/quantization/fp8_kernel.py",
            (
                "def w8a8_block_fp8_matmul_deepgemm(",
                "deep_gemm_fp8_fp8_bf16_nt(",
            ),
        ),
    }

    cuda_initialized_after = torch.cuda.is_initialized()
    result = {
        "schema": "glm52-task12-reachability-v1",
        "passed": (
            not cuda_initialized_before
            and not cuda_initialized_after
            and type(fp8_layer.quant_method).__name__ == "Fp8LinearMethod"
            and fp8_layer.weight.dtype == torch.float8_e4m3fn
            and type(nvfp4_layer.quant_method).__name__
            == "UnquantizedLinearMethod"
            and nvfp4_layer.weight.dtype == torch.bfloat16
            and PREFIX not in ignored
        ),
        "cpu_only": {
            "CUDA_VISIBLE_DEVICES": os.environ["CUDA_VISIBLE_DEVICES"],
            "cuda_initialized_before": cuda_initialized_before,
            "cuda_initialized_after": cuda_initialized_after,
        },
        "target": {
            "prefix": PREFIX,
            "shape": {"M": 4096, "N": 4096, "K": 2048},
            "forward_mode": "EXTEND",
            "phase": "prefill",
            "tensor_parallel_topology": "TP8/DP-attention production acceptance",
        },
        "canonical_fp8_checkpoint": {
            "repository": "zai-org/GLM-5.2-FP8",
            "revision": PINNED_REVISION,
            "config_url": FP8_CONFIG_URL,
            "config_size_bytes": len(fp8_bytes),
            "config_sha256": sha256_bytes(fp8_bytes),
            "architectures": fp8_document.get("architectures"),
            "model_type": fp8_document.get("model_type"),
            "quantization": {
                "quant_method": fp8_quant.get("quant_method"),
                "activation_scheme": fp8_quant.get("activation_scheme"),
                "weight_block_size": fp8_quant.get("weight_block_size"),
                "ignored_count": len(ignored),
                "target_exactly_ignored": PREFIX in ignored,
                "target_related_ignored": [
                    item
                    for item in ignored
                    if "layers.3.self_attn.indexer" in item
                ],
            },
            "constructed_exact_layer": layer_record(fp8_layer),
            "route_reaches_packed_fp8": (
                type(fp8_layer.quant_method).__name__ == "Fp8LinearMethod"
                and fp8_config.weight_block_size == [128, 128]
            ),
        },
        "locally_cached_different_checkpoint": {
            "repository": "nvidia/GLM-5.2-NVFP4",
            "snapshot": "aec724e8c7b8ee9db3b48c01c320f63f9cdaf8aa",
            "config_path": str(NVFP4_CONFIG),
            "config_size_bytes": len(nvfp4_bytes),
            "config_sha256": sha256_bytes(nvfp4_bytes),
            "checkpoint_shards_present": False,
            "quantization": {
                "quant_method": nvfp4_quant.get("quant_method"),
                "quant_algo": nvfp4_quant.get("quant_algo"),
                "ignored_count": len(nv_ignored),
                "matching_ignore_patterns": [
                    item
                    for item in nv_ignored
                    if item == "model.layers.3.self_attn*"
                ],
            },
            "constructed_exact_layer": layer_record(nvfp4_layer),
            "route_reaches_packed_fp8": False,
            "interpretation": (
                "This is a different ModelOpt-NVFP4 deployment; its broad "
                "self_attn ignore rule leaves indexer.wq_b BF16."
            ),
        },
        "production_route": {
            "layer": (
                "C4Indexer.wq_b -> Fp8LinearMethod.apply -> production "
                "BF16-to-FP8 quantizer -> packed UE8M0 DeepGEMM"
            ),
            "downstream": (
                "view [4096,32,128] -> fused RoPE/Hadamard/FP8 query and "
                "FP32 head weights -> paged MQA scores -> topk_transform_512_v2"
            ),
            "prefill_graph": {
                "selected": "eager",
                "reason": (
                    "DP attention disables TC piecewise; current DSV4 and DP "
                    "rules disable breakable capture; ModelRunner installs "
                    "EagerRunner for disabled prefill graphs."
                ),
            },
            "stream": {
                "selected": "normal current stream",
                "reason": (
                    "multi-stream requires capture mode and M <= 128 on "
                    "Blackwell; M4096 eager satisfies neither."
                ),
                "dual_stream_checked_diagnostically": True,
            },
        },
        "checkpoint_acceptance_limit": (
            "No FP8 weight shards are present locally, so the exact loaded "
            "checkpoint values and TP8 server lane cannot be exercised here. "
            "The config/method selection is checkpoint-pinned; GPU validation "
            "uses exact-shape deterministic production-ABI tensors."
        ),
        "sglang": {
            "root": str(SGLANG_ROOT),
            "commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=SGLANG_ROOT,
                text=True,
            ).strip(),
            "source": source,
        },
    }
    if not result["passed"]:
        raise RuntimeError("reachability audit failed")
    output = HERE / "raw/reachability_audit.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "fp8_method": type(fp8_layer.quant_method).__name__,
                "nvfp4_method": type(nvfp4_layer.quant_method).__name__,
                "cuda_initialized_after": cuda_initialized_after,
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
