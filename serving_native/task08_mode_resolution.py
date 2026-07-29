#!/usr/bin/env python3
"""Resolve the frozen Task 08 production graph/topology mode from current SGLang."""

from __future__ import annotations

import argparse
import dataclasses
import enum
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", REPO_ROOT.parent / "sglang")
).resolve(strict=True)
SGLANG_PYTHON = SGLANG_ROOT / "python"
if str(SGLANG_PYTHON) not in sys.path:
    sys.path.insert(0, str(SGLANG_PYTHON))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
    if isinstance(value, enum.Enum):
        return value.value
    if isinstance(value, dict):
        return {
            str(key): _jsonable(item) for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-metadata", type=Path, required=True)
    args = parser.parse_args()
    model_metadata = args.model_metadata.resolve(strict=True)
    config_path = model_metadata / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"missing metadata config: {config_path}")

    import torch

    from sglang.srt.arg_groups.overrides import resolved_view
    from sglang.srt.environ import envs
    from sglang.srt.server_args import prepare_server_args

    resolver_argv = [
        "--model-path",
        str(model_metadata),
        "--trust-remote-code",
        "--tp",
        "8",
        "--dp",
        "8",
        "--enable-dp-attention",
        "--moe-a2a-backend",
        "deepep",
        "--deepep-mode",
        "low_latency",
        "--moe-runner-backend",
        "deep_gemm",
        "--cuda-graph-bs-decode",
        "16",
        "32",
        "--max-running-requests",
        "256",
        "--mem-fraction-static",
        "0.85",
        "--reasoning-parser",
        "glm45",
        "--tool-call-parser",
        "glm47",
        "--enable-metrics",
    ]
    server_args = prepare_server_args(resolver_argv)
    model_config = server_args.get_model_config()
    resolved = resolved_view(server_args)
    graph = _jsonable(server_args.cuda_graph_config)
    prefill_backend = graph["prefill"]["backend"]
    model_json = json.loads(config_path.read_text())
    source_paths = {
        "server_args": SGLANG_ROOT / "python/sglang/srt/server_args.py",
        "model": SGLANG_ROOT / "python/sglang/srt/models/deepseek_v2.py",
        "fp8": SGLANG_ROOT
        / "python/sglang/srt/layers/quantization/fp8.py",
        "activation": SGLANG_ROOT
        / "sgl-kernel/csrc/elementwise/activation.cu",
        "quantizer": SGLANG_ROOT
        / "python/sglang/kernels/ops/quantization/fp8_kernel.py",
        "environment": SGLANG_ROOT / "python/sglang/srt/environ.py",
        "deep_gemm_entrypoint": SGLANG_ROOT
        / "python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py",
    }
    source_hashes = {
        name: {
            "path": str(path),
            "sha256": _sha256(path),
        }
        for name, path in source_paths.items()
    }
    external_argv = [
        "--model-path",
        "zai-org/GLM-5.2-FP8",
        "--trust-remote-code",
        "--tp",
        "8",
        "--dp",
        "8",
        "--enable-dp-attention",
        "--moe-a2a-backend",
        "deepep",
        "--deepep-mode",
        "low_latency",
        "--moe-runner-backend",
        "deep_gemm",
        "--cuda-graph-bs-decode",
        "16",
        "32",
        "--max-running-requests",
        "256",
        "--mem-fraction-static",
        "0.85",
        "--reasoning-parser",
        "glm45",
        "--tool-call-parser",
        "glm47",
        "--enable-metrics",
        "--host",
        "0.0.0.0",
        "--port",
        "30000",
    ]
    architecture = list(model_config.hf_config.architectures or [])
    exact_shape_config = {
        "hidden_size": getattr(model_config.hf_config, "hidden_size", None),
        "moe_intermediate_size": getattr(
            model_config.hf_config, "moe_intermediate_size", None
        ),
        "n_shared_experts": getattr(
            model_config.hf_config, "n_shared_experts", None
        ),
        "n_routed_experts": getattr(
            model_config.hf_config, "n_routed_experts", None
        ),
        "num_experts_per_tok": getattr(
            model_config.hf_config, "num_experts_per_tok", None
        ),
        "first_k_dense_replace": getattr(
            model_config.hf_config, "first_k_dense_replace", None
        ),
        "intermediate_size": getattr(
            model_config.hf_config, "intermediate_size", None
        ),
        "hidden_act": getattr(model_config.hf_config, "hidden_act", None),
        "swiglu_limit": getattr(
            model_config.hf_config, "swiglu_limit", None
        ),
        "gemm1_alpha": getattr(
            model_config.hf_config, "gemm1_alpha", None
        ),
    }
    standalone_source_condition = (
        "DeepEP is a class backend, so "
        "DeepseekV2ForCausalLM.determine_num_fused_shared_experts sets "
        "disable_shared_experts_fusion unless fusion was explicitly enforced; "
        "the frozen command does not enforce it."
    )
    passed = (
        architecture == ["GlmMoeDsaForCausalLM"]
        and exact_shape_config["hidden_size"] == 6144
        and exact_shape_config["moe_intermediate_size"] == 2048
        and exact_shape_config["n_shared_experts"] == 1
        and exact_shape_config["first_k_dense_replace"] == 3
        and exact_shape_config["hidden_act"] == "silu"
        and exact_shape_config["swiglu_limit"] is None
        and exact_shape_config["gemm1_alpha"] is None
        and server_args.tp_size == 8
        and server_args.dp_size == 8
        and server_args.enable_dp_attention
        and str(resolved.moe_a2a_backend) == "deepep"
        and prefill_backend == "disabled"
        and not server_args.enforce_shared_experts_fusion
        and envs.SGLANG_DEEPGEMM_PDL.get()
    )
    document = {
        "schema": "task08_current_mode_resolution_v1",
        "passed": passed,
        "resolver": {
            "metadata_only_model_path": str(model_metadata),
            "metadata_config_sha256": _sha256(config_path),
            "argv": resolver_argv,
            "current_sglang_root": str(SGLANG_ROOT),
            "cuda_visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES", ""
            ),
            "device": torch.cuda.get_device_name(0),
            "capability": list(torch.cuda.get_device_capability(0)),
        },
        "frozen_external_server_argv": external_argv,
        "frozen_external_environment": {
            "SGLANG_DEEPGEMM_PDL": "1",
        },
        "architecture": architecture,
        "shape_and_activation_config": exact_shape_config,
        "resolved": {
            "tp_size": server_args.tp_size,
            "dp_size": server_args.dp_size,
            "ep_size": server_args.ep_size,
            "enable_dp_attention": server_args.enable_dp_attention,
            "moe_a2a_backend": str(resolved.moe_a2a_backend),
            "deepep_mode": str(server_args.deepep_mode),
            "moe_runner_backend": str(server_args.moe_runner_backend),
            "cuda_graph_config": graph,
            "cuda_graph_locked": _jsonable(
                server_args._cuda_graph_config_locked
            ),
            "use_mla_backend": bool(server_args.use_mla_backend()),
            "attention_arch": str(model_config.attention_arch),
            "deep_gemm_pdl": bool(envs.SGLANG_DEEPGEMM_PDL.get()),
            "disable_shared_experts_fusion": (
                server_args.disable_shared_experts_fusion
            ),
            "enforce_shared_experts_fusion": (
                server_args.enforce_shared_experts_fusion
            ),
        },
        "conclusions": {
            "production_prefill_execution": (
                "eager" if prefill_backend == "disabled" else prefill_backend
            ),
            "graph_performance_promotional": prefill_backend != "disabled",
            "graph_semantic_liveness_required": True,
            "production_deep_gemm_pdl": True,
            "pdl_is_not_a_candidate_sweep": True,
            "standalone_shared_expert_source_reachable": True,
            "standalone_reason": standalone_source_condition,
            "early_dense_excluded": (
                "layers 0-2 use intermediate_size=12288 and merged N24576; "
                "Task08 starts at sparse layer 3 with shared intermediate 2048"
            ),
            "routed_grouped_w13_excluded": True,
            "waterfill_excluded": True,
            "checkpoint_backed_runtime_available": False,
            "checkpoint_limitation": (
                "metadata is cached, but no weight shards/index and no TP8 "
                "allocation exist on this host"
            ),
        },
        "source_hashes": source_hashes,
        "raw_config_quantization": model_json.get("quantization_config"),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": passed,
                "architecture": architecture,
                "prefill_backend": prefill_backend,
                "moe_a2a_backend": str(resolved.moe_a2a_backend),
                "tp": server_args.tp_size,
                "dp": server_args.dp_size,
                "ep": server_args.ep_size,
                "standalone_source_reachable": True,
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
