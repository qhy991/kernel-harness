#!/usr/bin/env python3
"""Audit two independent Task 03 stock reachability captures."""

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
    buckets = []
    for bucket in document["buckets"]:
        buckets.append(
            normalize(
                {
                    "workload": bucket["workload"],
                    "runtime": bucket["runtime"],
                    "selected_backend": bucket["selected_backend"],
                    "caller_input": bucket["caller_input"],
                    "checkpoint_weight": bucket["checkpoint_weight"],
                    "checkpoint_weight_scale": bucket["checkpoint_weight_scale"],
                    "prequantized_leaf_inputs": bucket[
                        "prequantized_leaf_inputs"
                    ],
                    "eager_output": bucket["eager_output"],
                    "graph_eager_max_abs_diff": bucket[
                        "graph_eager_max_abs_diff"
                    ],
                    "graph_replay_max_abs_diff": bucket[
                        "graph_replay_max_abs_diff"
                    ],
                    "output_sha256": bucket["output_sha256"],
                    "graph": bucket["graph"],
                    "target_graph_node": bucket["target_graph_node"],
                    "trace": bucket["trace"],
                }
            )
        )
    return normalize(
        {
            "environment": document["environment"],
            "global_registry": document["global_registry"],
            "buckets": buckets,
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

    projections = [static_projection(run) for run in runs]
    static_match = projections[0] == projections[1]
    output_hashes_match = [
        first["output_sha256"] == second["output_sha256"]
        for first, second in zip(runs[0]["buckets"], runs[1]["buckets"])
    ]
    within_run_deterministic = [
        len(set(bucket["output_sha256"].values())) == 1
        and bucket["graph_eager_max_abs_diff"] == 0.0
        and bucket["graph_replay_max_abs_diff"] == 0.0
        for run in runs
        for bucket in run["buckets"]
    ]

    topology: dict[str, Any] = {}
    for bucket in ("m16", "m32"):
        source = topology_dir / f"{bucket}_kernel.cu"
        cubin = topology_dir / f"{bucket}_kernel.cubin"
        sass = (topology_dir / f"{bucket}_sass.txt").read_text()
        topology[bucket] = {
            "source_sha256": sha256(source),
            "cubin_sha256": sha256(cubin),
            "utcqmma_1cta_count": sass.count("UTCQMMA.1CTA"),
            "utcqmma_2cta_count": sass.count("UTCQMMA.2CTA"),
            "template_selects_kNumMulticast_2": "        2, true," in source.read_text(),
        }

    stock_is_one_sm = all(
        row["utcqmma_1cta_count"] > 0
        and row["utcqmma_2cta_count"] == 0
        and not row["template_selects_kNumMulticast_2"]
        for row in topology.values()
    )
    result = {
        "schema_version": 1,
        "kind": "Task 03 same-source stock reproducibility and topology audit",
        "inputs": [
            {"path": str(path), "sha256": sha256(path)} for path in run_paths
        ],
        "same_static_abi_source_and_graph": static_match,
        "cross_process_output_sha256_match_by_bucket": output_hashes_match,
        "within_process_eager_and_graph_exact_by_bucket": within_run_deterministic,
        "registry_disabled_and_unreached": all(
            run["environment"]["SGLANG_GLM52_OPT"] == "0"
            and run["global_registry"]["unchanged"]
            for run in runs
        ),
        "topology": topology,
        "stock_is_one_sm": stock_is_one_sm,
        "plan_stop_condition_triggered": not stock_is_one_sm,
        "same_source_reproducible": (
            static_match
            and all(output_hashes_match)
            and all(within_run_deterministic)
        ),
    }
    if not result["same_source_reproducible"]:
        raise RuntimeError(json.dumps(result, indent=2, sort_keys=True))
    if stock_is_one_sm:
        raise RuntimeError("expected the audited mismatch, but stock now appears one-SM")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
