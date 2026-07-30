#!/usr/bin/env python3
"""Freeze Task 11's source-level production reachability and exclusions."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
SGLANG = ROOT.parent / "sglang"
MODEL_REVISION = "aec724e8c7b8ee9db3b48c01c320f63f9cdaf8aa"
CONFIG = (
    Path.home()
    / ".cache/huggingface/hub/models--nvidia--GLM-5.2-NVFP4/snapshots"
    / MODEL_REVISION
    / "config.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git(path: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(path), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def source_file(relative: str) -> dict[str, Any]:
    path = (SGLANG / relative).resolve(strict=True)
    return {
        "path": str(path),
        "sha256": sha256(path),
        "line_count": len(path.read_text().splitlines()),
    }


def marker(relative: str, needle: str) -> dict[str, Any]:
    path = (SGLANG / relative).resolve(strict=True)
    lines = path.read_text().splitlines()
    matches = [
        {"line": index, "text": line.strip()}
        for index, line in enumerate(lines, 1)
        if needle in line
    ]
    if not matches:
        raise ValueError(f"{relative}: missing source marker {needle!r}")
    return {
        "path": str(path),
        "needle": needle,
        "matches": matches,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a0-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    a0 = args.a0_dir.resolve(strict=True)
    config = json.loads(CONFIG.read_text())
    expected_config = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "dtype": "bfloat16",
        "hidden_size": 6144,
        "q_lora_rank": 2048,
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 2048,
        "indexer_rope_interleave": True,
        "qk_rope_head_dim": 64,
        "max_position_embeddings": 1_048_576,
    }
    config_values = {key: config.get(key) for key in expected_config}
    config_pass = config_values == expected_config
    rope_theta = config["rope_parameters"]["rope_theta"]
    config_pass = config_pass and rope_theta == 8_000_000

    model_source = "python/sglang/srt/models/glm4_moe.py"
    attention_source = "python/sglang/srt/models/deepseek_v2.py"
    indexer_source = "python/sglang/srt/layers/attention/dsa/dsa_indexer.py"
    loader_source = "python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py"
    files = {
        "glm_model": source_file(model_source),
        "attention": source_file(attention_source),
        "indexer": source_file(indexer_source),
        "weight_loader": source_file(loader_source),
    }
    markers = {
        "architecture": marker(model_source, "class GlmMoeDsaForCausalLM("),
        "indexer_instantiation": marker(attention_source, "self.indexer = Indexer("),
        "interleaved_rope_selection": marker(
            attention_source,
            'getattr(config, "indexer_rope_interleave", False)',
        ),
        "fused_linear": marker(
            indexer_source, "self.wk_weights_proj = ReplicatedLinear("
        ),
        "bf16_parameter": marker(indexer_source, "params_dtype=torch.bfloat16"),
        "projection": marker(indexer_source, "kw, _ = self.wk_weights_proj(x)"),
        "split": marker(
            indexer_source,
            "key, weights_raw = kw.split([self.head_dim, self.n_heads]",
        ),
        "dual_stream_wait": marker(
            indexer_source, "self.alt_stream.wait_stream(current_stream)"
        ),
        "fused_k_store": marker(indexer_source, "self._fused_k_prepare_and_store("),
        "fused_q_gate": marker(indexer_source, "fused_q_indexer_rope_first_quant("),
        "score": marker(indexer_source, "deep_gemm.fp8_paged_mqa_logits"),
        "topk": marker(indexer_source, "metadata.topk_transform("),
        "graph_split_single_stream": marker(indexer_source, "enable_dual_stream=False"),
        "graph_lora_error": marker(indexer_source, "GRAPH_WEIGHTS_PROJ_LORA_ERROR"),
        "fused_loader": marker(loader_source, "def _load_fused_indexer_wk("),
        "fused_loader_target": marker(
            loader_source,
            '".indexer.wk_weights_proj.weight"',
        ),
        "gate_rows_loaded_last": marker(
            loader_source, "fused_param.data[-w.shape[0] :].copy_(w)"
        ),
        "key_rows_loaded_first": marker(
            loader_source, "fused_param.data[: w.shape[0]].copy_(w)"
        ),
    }

    boundary_results: dict[str, Any] = {}
    for m in (16, 32):
        for mode in ("eager", "cuda_graph"):
            path = a0 / f"m{m}.stock.{mode}.json"
            result = json.loads(path.read_text())
            boundary_results[f"m{m}_{mode}"] = {
                "path": str(path),
                "sha256": sha256(path),
                "status": result["status"],
                "region": result["region"],
                "gates": result["gates"],
            }
    local_pass = all(row["status"] == "PASS" for row in boundary_results.values())
    checkpoint_files = sorted(
        str(path)
        for pattern in ("*.safetensors", "*.bin")
        for path in CONFIG.parent.glob(pattern)
    )
    sglang_status = git(SGLANG, "status", "--porcelain=v1").splitlines()
    report = {
        "schema": "glm52-task11-production-reachability-v1",
        "status": "PASS" if config_pass and local_pass else "FAIL",
        "model": {
            "id": "nvidia/GLM-5.2-NVFP4",
            "revision": MODEL_REVISION,
            "config": {
                "path": str(CONFIG.resolve(strict=True)),
                "sha256": sha256(CONFIG),
                "values": config_values,
                "rope_theta": rope_theta,
            },
            "checkpoint_files": checkpoint_files,
            "checkpoint_backed": bool(checkpoint_files),
        },
        "repositories": {
            "kernel_harness": {
                "head": git(ROOT, "rev-parse", "HEAD"),
                "status": git(ROOT, "status", "--porcelain=v1").splitlines(),
            },
            "sglang": {
                "head": git(SGLANG, "rev-parse", "HEAD"),
                "status": sglang_status,
                "clean": not sglang_status,
            },
        },
        "source_files": files,
        "source_markers": markers,
        "reached_contract": {
            "architecture": "GlmMoeDsaForCausalLM -> DeepseekV2 attention -> Indexer",
            "layer_prefix": "model.layers.3.self_attn.indexer",
            "loaded_parameter": (
                "model.layers.3.self_attn.indexer.wk_weights_proj.weight"
            ),
            "loaded_weight_identity": (
                "source-proven fused checkpoint mapping only; exact tensor "
                "hash unavailable because checkpoint shards are absent"
            ),
            "dtype": "torch.bfloat16",
            "shape": [160, 6144],
            "buckets": [16, 32],
            "forward_mode": "DECODE",
            "row_semantics": {
                "key": [0, 128],
                "head_gate": [128, 160],
            },
            "cache": {
                "local_contract_page_size": 64,
                "head_dim": 128,
                "scale_bytes_per_token": 4,
                "store_check": "byte exact",
            },
            "stream_policy": {
                "eager": ("dual-stream max-gated schedule with explicit waits"),
                "piecewise_or_breakable_graph_split": (
                    "single-stream split surface, enable_dual_stream=False"
                ),
            },
            "lora": (
                "fused wk_weights_proj has no supported weights_proj LoRA "
                "surface; candidate metadata with bias/LoRA fails closed"
            ),
            "local_topology": {"tp": 1, "dp": 1, "ep": 1, "cp": 1},
            "external_target_topology": {
                "tp": 8,
                "dp": 8,
                "ep": 8,
                "cp": 1,
            },
        },
        "local_boundary_results": boundary_results,
        "exclusions": {
            "prefill": "candidate phase check rejects before launch",
            "wrong_indexer": "workload/source checks reject C4 and attention projections",
            "wrong_m_n_k": "candidate ABI and metadata checks reject before launch",
            "bias_lora": "extra metadata is rejected before launch",
            "wrong_topology": "non-TP1 local runtime is rejected before launch",
            "wrong_graph_surface": (
                "graph evidence is labeled split/single-stream and is not "
                "silently treated as eager dual-stream evidence"
            ),
        },
        "limitations": {
            "checkpoint_shards_available": bool(checkpoint_files),
            "tp8_available": False,
            "claim": (
                "exact-shape synthetic local contract plus source reachability; "
                "not checkpoint-backed TP8 acceptance"
            ),
        },
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": report["status"],
                "config": config_pass,
                "local_boundaries": local_pass,
                "checkpoint_backed": report["model"]["checkpoint_backed"],
                "sglang_clean": not sglang_status,
            },
            sort_keys=True,
        )
    )
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
