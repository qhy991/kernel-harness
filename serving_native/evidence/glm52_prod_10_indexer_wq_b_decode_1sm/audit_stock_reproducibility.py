#!/usr/bin/env python3
"""Audit two independent Task 10 stock reachability captures and stock binary."""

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
    "raw_graph_handle",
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
            "global_registry": document["global_registry"],
            "buckets": document["buckets"],
        }
    )


def main() -> int:
    if len(sys.argv) != 4:
        raise SystemExit(
            "usage: audit_stock_reproducibility.py RUN1 RUN2 TOPOLOGY_DIR"
        )
    paths = [Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()]
    topology_dir = Path(sys.argv[3]).resolve()
    runs = [json.loads(path.read_text()) for path in paths]

    static_match = static_projection(runs[0]) == static_projection(runs[1])
    cross_process_hashes = [
        first["output_sha256"] == second["output_sha256"]
        for first, second in zip(
            runs[0]["buckets"], runs[1]["buckets"], strict=True
        )
    ]
    deterministic = [
        len(set(bucket["output_sha256"].values())) == 1
        and bucket["graph_eager_max_abs_diff"] == 0.0
        and bucket["graph_replay_max_abs_diff"] == 0.0
        for run in runs
        for bucket in run["buckets"]
    ]

    sass = (topology_dir / "stock_sass.txt").read_text()
    ptx = (topology_dir / "stock_embedded_ptx.txt").read_text()
    source = topology_dir / "stock_kernel.cu"
    cubin = topology_dir / "stock_kernel.cubin"
    topology = {
        "source_sha256": sha256(source),
        "cubin_sha256": sha256(cubin),
        "utcqmma_1cta_count": sass.count("UTCQMMA.1CTA"),
        "utcqmma_2cta_count": sass.count("UTCQMMA.2CTA"),
        "ptx_tcgen05_cta_group_1_count": ptx.count(
            "tcgen05.mma.cta_group::1"
        ),
        "ptx_tcgen05_cta_group_2_count": ptx.count(
            "tcgen05.mma.cta_group::2"
        ),
        "source_selects_two_sm_multicast": "        2, true," in source.read_text(),
    }
    stock_is_one_sm = (
        topology["utcqmma_1cta_count"] > 0
        and topology["utcqmma_2cta_count"] == 0
        and topology["ptx_tcgen05_cta_group_1_count"] > 0
        and topology["ptx_tcgen05_cta_group_2_count"] == 0
        and not topology["source_selects_two_sm_multicast"]
    )
    result = {
        "schema_version": 1,
        "kind": "Task 10 same-source stock reproducibility and topology audit",
        "inputs": [
            {"path": str(path), "sha256": sha256(path)} for path in paths
        ],
        "same_static_abi_source_and_graph": static_match,
        "cross_process_output_sha256_match_by_bucket": cross_process_hashes,
        "within_process_eager_and_graph_exact_by_bucket": deterministic,
        "registry_disabled_and_unreached": all(
            run["environment"]["SGLANG_GLM52_OPT"] == "0"
            and run["global_registry"]["unchanged"]
            for run in runs
        ),
        "topology": topology,
        "stock_is_one_sm": stock_is_one_sm,
        "same_source_reproducible": (
            static_match
            and all(cross_process_hashes)
            and all(deterministic)
        ),
    }
    if not result["same_source_reproducible"]:
        raise RuntimeError(json.dumps(result, indent=2, sort_keys=True))
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
