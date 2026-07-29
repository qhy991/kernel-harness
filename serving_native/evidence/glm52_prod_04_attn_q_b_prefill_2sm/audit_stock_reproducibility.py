#!/usr/bin/env python3
"""Audit two fresh Task 04 stock captures and the selected M4096 cubin."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any


DYNAMIC_KEYS = {
    "data_ptr",
    "default_stream",
    "graph_stream",
    "stream",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: normalize(item)
            for key, item in sorted(value.items())
            if key not in DYNAMIC_KEYS
        }
    if isinstance(value, list):
        return [normalize(item) for item in value]
    return value


def static_projection(document: dict[str, Any]) -> dict[str, Any]:
    return normalize(
        {
            "environment": document["environment"],
            "workload": document["workload"],
            "selected_backend": document["selected_backend"],
            "registry": document["registry"],
            "caller_input": document["caller_input"],
            "checkpoint_weight": document["checkpoint_weight"],
            "checkpoint_weight_scale": document["checkpoint_weight_scale"],
            "prequantized_leaf_inputs": document["prequantized_leaf_inputs"],
            "eager_output": document["eager_output"],
            "graph_output": document["graph_output"],
            "immutability": document["immutability"],
            "graph_liveness": document["graph_liveness"],
            "output_sha256": document["output_sha256"],
            "runtime": document["runtime"],
            "graph": document["graph"],
            "target_graph_node": document["target_graph_node"],
            "trace": document["trace"],
        }
    )


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: audit_stock_reproducibility.py RUN1 RUN2 STOCK_TOPOLOGY_DIR"
        )
    run_paths = [Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()]
    topology_dir = Path(sys.argv[3]).resolve()
    runs = [json.loads(path.read_text()) for path in run_paths]

    static_match = static_projection(runs[0]) == static_projection(runs[1])
    output_hashes_match = runs[0]["output_sha256"] == runs[1]["output_sha256"]
    semantic_liveness = all(
        run["graph_liveness"]["mutated_input_changes_output"]
        and run["graph_liveness"]["poison_overwritten"]
        and run["graph_liveness"]["mutated_graph_vs_eager_max_abs_diff"] == 0.0
        and run["graph_liveness"]["restored_graph_vs_eager_max_abs_diff"] == 0.0
        for run in runs
    )
    packed_abi = all(
        run["workload"]["params"] == {"m": 4096, "n": 16384, "k": 2048}
        and run["checkpoint_weight_scale"]["dtype"] == "torch.int32"
        and run["checkpoint_weight_scale"]["shape"] == [16384, 4]
        and run["checkpoint_weight_scale"]["stride"] == [1, 16384]
        and run["prequantized_leaf_inputs"]["x_scale"]["dtype"] == "torch.int32"
        and run["prequantized_leaf_inputs"]["x_scale"]["shape"] == [4096, 4]
        and run["prequantized_leaf_inputs"]["x_scale"]["stride"] == [1, 4096]
        and run["eager_output"]["dtype"] == "torch.bfloat16"
        and run["eager_output"]["shape"] == [4096, 16384]
        for run in runs
    )
    exact_route = all(
        run["workload"]["name"] == "linear_attn_q_b_prefill_m4096"
        and all(row["op_name"] == "q_b_proj" for row in run["trace"])
        and all(row["forward_mode"] == "1" for row in run["trace"])
        and run["registry"]["untouched"]
        for run in runs
    )
    actual_cluster = all(
        run["target_graph_node"].get("cluster") == [2, 1, 1] for run in runs
    )

    source = topology_dir / "stock_kernel.cu"
    cubin = topology_dir / "stock_kernel.cubin"
    sass = (topology_dir / "stock_sass.txt").read_text()
    source_text = source.read_text()
    topology = {
        "source_sha256": sha256(source),
        "cubin_sha256": sha256(cubin),
        "utcqmma_1cta_count": sass.count("UTCQMMA.1CTA"),
        "utcqmma_2cta_count": sass.count("UTCQMMA.2CTA"),
        "template_selects_num_sms_per_cluster_2": "        2, false," in source_text,
        "template_selects_compiled_dims_empty": "        0, 0, 0," in source_text,
        "template_selects_tile_128x224x128": "        128, 224, 128," in source_text,
        "template_selects_stage_6": "\n        6,\n" in source_text,
    }
    genuine_two_sm = (
        topology["utcqmma_2cta_count"] > 0
        and topology["utcqmma_1cta_count"] == 0
        and topology["template_selects_num_sms_per_cluster_2"]
        and actual_cluster
    )

    result = {
        "schema_version": 1,
        "kind": "Task 04 same-source stock reproducibility and topology audit",
        "inputs": [
            {"path": str(path), "sha256": sha256(path)} for path in run_paths
        ],
        "same_static_abi_source_graph_and_launch": static_match,
        "cross_process_output_sha256_match": output_hashes_match,
        "semantic_graph_liveness": semantic_liveness,
        "packed_production_abi": packed_abi,
        "exact_attention_q_b_prefill_route": exact_route,
        "actual_captured_cluster_2x1x1": actual_cluster,
        "topology": topology,
        "stock_is_genuine_two_sm": genuine_two_sm,
        "same_source_reproducible": (
            static_match
            and output_hashes_match
            and semantic_liveness
            and packed_abi
            and exact_route
            and genuine_two_sm
        ),
    }
    if not result["same_source_reproducible"]:
        raise RuntimeError(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
