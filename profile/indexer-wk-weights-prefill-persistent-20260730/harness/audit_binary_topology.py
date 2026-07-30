#!/usr/bin/env python3
"""Bind the reached Task-13 graph kernel to exact PTX, SASS, and resources."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def section(text: str, marker: str, next_pattern: str) -> str:
    start = text.find(marker)
    if start < 0:
        raise RuntimeError(f"missing section marker: {marker[:160]}")
    rest = text[start + len(marker) :]
    match = re.search(next_pattern, rest, re.MULTILINE)
    end = len(text) if match is None else start + len(marker) + match.start()
    return text[start:end]


def reached_candidate_leaf(correctness: dict[str, Any]) -> dict[str, Any]:
    capture = correctness["graph_semantics"]["captures"]["candidate_leaf"]["graph"]
    nodes = [
        node
        for node in capture["nodes"]
        if "GemmUniversal" in str(node.get("kernel", ""))
    ]
    if len(nodes) != 1:
        raise RuntimeError(
            f"expected one reached CUTLASS GemmUniversal node, got {len(nodes)}"
        )
    if capture["node_count"] != 1:
        raise RuntimeError("candidate leaf graph contains helper nodes")
    return nodes[0]


def audit(
    topology_dir: Path,
    correctness_path: Path,
) -> dict[str, Any]:
    topology = topology_dir.resolve(strict=True)
    correctness_path = correctness_path.resolve(strict=True)
    manifest_path = topology / "build_manifest.json"
    module_path = topology / "task13_cutlass.so"
    ptx_path = topology / "ptx.txt"
    sass_path = topology / "sass.txt"
    nvdisasm_path = topology / "nvdisasm.txt"
    resource_path = topology / "resource_usage.txt"
    cubins = list(topology.glob("*.cubin"))
    if len(cubins) != 1:
        raise RuntimeError(f"{topology}: expected exactly one cubin")
    cubin_path = cubins[0]

    manifest = json.loads(manifest_path.read_text())
    correctness = json.loads(correctness_path.read_text())
    symbol = reached_candidate_leaf(correctness)["kernel"]
    ptx = ptx_path.read_text()
    sass = sass_path.read_text()
    nvdisasm = nvdisasm_path.read_text()
    resources = resource_path.read_text()
    ptx_section = section(
        ptx,
        f".entry {symbol}(",
        r"^(?:\.visible )?\.entry ",
    )
    sass_section = section(
        sass,
        f"Function : {symbol}",
        r"^\s*Function : ",
    )
    resource_match = re.search(
        rf" Function {re.escape(symbol)}:\n"
        r"  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",
        resources,
    )
    if resource_match is None:
        raise RuntimeError("reached symbol has no resource-usage record")

    ptx_1cta = ptx_section.count("tcgen05.mma.cta_group::1")
    ptx_2cta = ptx_section.count("tcgen05.mma.cta_group::2")
    sass_1cta_explicit = sass_section.count("UTCQMMA.1CTA")
    sass_1cta_plain = sass_section.count("UTCQMMA ")
    sass_1cta = sass_1cta_explicit + sass_1cta_plain
    sass_2cta = sass_section.count("UTCQMMA.2CTA")
    sass_bf16_mma = sass_section.count("UTCHMMA ")
    clc_ptx = {
        "try_cancel": ptx_section.count("clusterlaunchcontrol.try_cancel"),
        "query_is_canceled": ptx_section.count(
            "clusterlaunchcontrol.query_cancel.is_canceled"
        ),
        "query_first_ctaid": ptx_section.count(
            "clusterlaunchcontrol.query_cancel.get_first_ctaid"
        ),
    }
    clc_nvinfo = nvdisasm.count("EIATTR_CLUSTER_LAUNCH_CONTROL_USED")
    launch = correctness["inspect"]
    topology_passed = bool(
        correctness["passed"]
        and launch["dynamic_persistent_scheduler"] == 1
        and ptx_1cta > 0
        and ptx_2cta == 0
        and (sass_1cta > 0 or sass_bf16_mma > 0)
        and sass_2cta == 0
        and clc_ptx["try_cancel"] > 0
        and clc_ptx["query_is_canceled"] > 0
        and clc_ptx["query_first_ctaid"] > 0
        and clc_nvinfo > 0
        and [
            launch["cluster_x"],
            launch["cluster_y"],
            launch["cluster_z"],
        ]
        == [1, 1, 1]
        and launch["mma_cta_group"] == 1
        and launch["workspace_bytes"] == 0
        and int(resource_match.group(2)) == 0
        and int(resource_match.group(4)) == 0
        and ".target sm_100a" in ptx
    )
    instruction_lines = len(
        re.findall(r"^\s*/\*[0-9a-f]+\*/", sass_section, re.MULTILINE)
    )
    return {
        "schema": "glm52-task13-cutlass-binary-topology-v1",
        "variant": manifest["variant"],
        "topology_passed": topology_passed,
        "correctness_passed": correctness["passed"],
        "reached_symbol": symbol,
        "binary": {
            "module_sha256": sha256(module_path),
            "manifest_sha256": manifest["shared_object_sha256"],
            "module_matches_manifest": (
                sha256(module_path) == manifest["shared_object_sha256"]
            ),
            "cubin_path": str(cubin_path),
            "cubin_sha256": sha256(cubin_path),
            "sm_target": "sm_100a",
        },
        "ptx_intent": {
            "tcgen05_mma_cta_group_1": ptx_1cta,
            "tcgen05_mma_cta_group_2": ptx_2cta,
            "tcgen05_alloc": ptx_section.count("tcgen05.alloc"),
            "tcgen05_dealloc": ptx_section.count("tcgen05.dealloc"),
            "tcgen05_commit": ptx_section.count("tcgen05.commit"),
            "tma_load": ptx_section.count("cp.async.bulk.tensor"),
            "cluster_launch_control": clc_ptx,
        },
        "sass_executed": {
            "instruction_count": instruction_lines,
            "UTCQMMA_one_CTA": sass_1cta,
            "UTCQMMA_plain_one_CTA_encoding": sass_1cta_plain,
            "UTCQMMA_explicit_1CTA": sass_1cta_explicit,
            "UTCQMMA_2CTA": sass_2cta,
            "UTCHMMA_BF16": sass_bf16_mma,
            "UTCCP": sass_section.count("UTCCP"),
            "UTMALDG": sass_section.count("UTMALDG"),
            "UTMASTG": sass_section.count("UTMASTG"),
            "UTCBAR": sass_section.count("UTCBAR"),
            "TMEM_mentions": sass_section.count("TMEM"),
            "local_load_LDL": len(
                re.findall(r"\bLDL(?:\.|\s)", sass_section)
            ),
            "local_store_STL": len(
                re.findall(r"\bSTL(?:\.|\s)", sass_section)
            ),
            "nvinfo_cluster_launch_control_used": clc_nvinfo,
        },
        "resources": {
            "registers": int(resource_match.group(1)),
            "stack_bytes": int(resource_match.group(2)),
            "static_shared_bytes": int(resource_match.group(3)),
            "local_bytes": int(resource_match.group(4)),
            "dynamic_shared_bytes": launch["dynamic_shared_memory_bytes"],
            "max_active_blocks_per_sm": launch["max_active_blocks_per_sm"],
        },
        "launch": {
            "grid": [
                launch["grid_x"],
                launch["grid_y"],
                launch["grid_z"],
            ],
            "block": [
                launch["block_x"],
                launch["block_y"],
                launch["block_z"],
            ],
            "cluster": [
                launch["cluster_x"],
                launch["cluster_y"],
                launch["cluster_z"],
            ],
            "logical_problem": manifest["logical_problem"],
            "logical_work_tiles": manifest["logical_work_tiles"],
            "tile": [
                launch["tile_m"],
                launch["tile_n"],
                launch["tile_k"],
            ],
            "mainloop_stages": launch["mainloop_stages"],
            "workspace_bytes": launch["workspace_bytes"],
            "dynamic_persistent_scheduler": bool(
                launch["dynamic_persistent_scheduler"]
            ),
        },
        "artifacts": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in {
                "manifest": manifest_path,
                "correctness": correctness_path,
                "ptx": ptx_path,
                "sass": sass_path,
                "nvdisasm": nvdisasm_path,
                "resources": resource_path,
            }.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology-dir", type=Path, required=True)
    parser.add_argument("--correctness", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.topology_dir, args.correctness)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "variant": report["variant"],
                "topology_passed": report["topology_passed"],
                "registers": report["resources"]["registers"],
                "shared_bytes": report["resources"]["dynamic_shared_bytes"],
                "ptx_1cta": report["ptx_intent"][
                    "tcgen05_mma_cta_group_1"
                ],
                "sass_bf16_mma": report["sass_executed"]["UTCHMMA_BF16"],
                "sass_2cta": report["sass_executed"]["UTCQMMA_2CTA"],
                "clc_nvinfo": report["sass_executed"][
                    "nvinfo_cluster_launch_control_used"
                ],
            },
            sort_keys=True,
        )
    )
    return 0 if report["topology_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
