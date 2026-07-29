#!/usr/bin/env python3
"""Bind reached Task-10 CUTLASS kernels to final PTX/SASS/resources."""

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


def candidate_graph_capture(graph: dict[str, Any]) -> dict[str, Any]:
    captures = graph["series"][0]["graph"]["captures"]
    selected = [
        item for item in captures if item["implementation"] == "candidate"
    ]
    if len(selected) != 2:
        raise RuntimeError("expected two independent candidate graph captures")
    first = selected[0]
    if first["kernel_identities"] != selected[1]["kernel_identities"]:
        raise RuntimeError("candidate graph symbols differ across capture order")
    return first


def audit_variant(
    topology_dir: Path,
    graph_path: Path,
    probe_path: Path,
) -> dict[str, Any]:
    topology = topology_dir.resolve(strict=True)
    graph_path = graph_path.resolve(strict=True)
    probe_path = probe_path.resolve(strict=True)
    manifest_path = topology / "build_manifest.json"
    module_path = topology / "task10_cutlass.so"
    ptx_path = topology / "ptx.txt"
    sass_path = topology / "sass.txt"
    nvdisasm_path = topology / "nvdisasm.txt"
    resource_path = topology / "resource_usage.txt"
    cubins = list(topology.glob("*.cubin"))
    if len(cubins) != 1:
        raise RuntimeError(
            f"{topology}: expected exactly one extracted cubin"
        )
    cubin_path = cubins[0]

    manifest = json.loads(manifest_path.read_text())
    graph = json.loads(graph_path.read_text())
    probe = json.loads(probe_path.read_text())
    capture = candidate_graph_capture(graph)
    if capture["node_count"] != 1 or capture["forbidden_nodes"]:
        raise RuntimeError("candidate leaf graph is not one clean kernel node")
    node = capture["nodes"][0]
    symbol = node["kernel"]

    ptx = ptx_path.read_text()
    sass = sass_path.read_text()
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
    # CUDA 13.2 nvdisasm/cuobjdump renders one-CTA UMMA as plain UTCQMMA;
    # the cooperative form is explicitly suffixed UTCQMMA.2CTA.
    sass_1cta_explicit = sass_section.count("UTCQMMA.1CTA")
    sass_1cta_plain = sass_section.count("UTCQMMA ")
    sass_1cta = sass_1cta_explicit + sass_1cta_plain
    sass_2cta = sass_section.count("UTCQMMA.2CTA")
    launch = probe["launch"]
    proved_one_sm = bool(
        probe["status"] == "PASS"
        and ptx_1cta > 0
        and ptx_2cta == 0
        and sass_1cta > 0
        and sass_2cta == 0
        and [
            launch["cluster_x"],
            launch["cluster_y"],
            launch["cluster_z"],
        ]
        == [1, 1, 1]
        and launch["mma_cta_group"] == 1
        and launch["workspace_bytes"] == 0
        and launch["max_active_blocks_per_sm"] == 1
        and capture["node_count"] == 1
        and not capture["forbidden_nodes"]
        and ".target sm_100a" in ptx
    )
    return {
        "variant": manifest["variant"],
        "proved_one_sm": proved_one_sm,
        "reached_symbol": symbol,
        "reached_symbol_sha256": hashlib.sha256(
            symbol.encode()
        ).hexdigest(),
        "binary": {
            "module": {
                "path": str(module_path),
                "sha256": sha256(module_path),
                "matches_build_manifest": (
                    sha256(module_path)
                    == manifest["shared_object_sha256"]
                ),
            },
            "cubin": {
                "path": str(cubin_path),
                "sha256": sha256(cubin_path),
            },
            "sm_target": "sm_100a",
        },
        "ptx": {
            "tcgen05_mma_cta_group_1": ptx_1cta,
            "tcgen05_mma_cta_group_2": ptx_2cta,
            "tcgen05_alloc": ptx_section.count("tcgen05.alloc"),
            "tcgen05_dealloc": ptx_section.count("tcgen05.dealloc"),
            "tcgen05_commit": ptx_section.count("tcgen05.commit"),
            "tma_load": ptx_section.count("cp.async.bulk.tensor"),
        },
        "sass": {
            "UTCQMMA_one_CTA": sass_1cta,
            "UTCQMMA_plain_one_CTA_encoding": sass_1cta_plain,
            "UTCQMMA_explicit_1CTA": sass_1cta_explicit,
            "UTCQMMA_2CTA": sass_2cta,
            "UTCCP": sass_section.count("UTCCP"),
            "UTMALDG": sass_section.count("UTMALDG"),
            "UTMASTG": sass_section.count("UTMASTG"),
            "TMEM_mentions": sass_section.count("TMEM"),
        },
        "resources": {
            "registers": int(resource_match.group(1)),
            "stack_bytes": int(resource_match.group(2)),
            "static_shared_bytes": int(resource_match.group(3)),
            "local_bytes": int(resource_match.group(4)),
            "dynamic_shared_bytes": launch[
                "dynamic_shared_memory_bytes"
            ],
            "max_active_blocks_per_sm": launch[
                "max_active_blocks_per_sm"
            ],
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
            "mainloop_stages": launch["mainloop_stages"],
            "workspace_bytes": launch["workspace_bytes"],
            "kernel_node_count": capture["node_count"],
            "forbidden_nodes": capture["forbidden_nodes"],
            "non_default_stream": capture["non_default_stream"],
        },
        "source_artifacts": {
            name: {"path": str(path), "sha256": sha256(path)}
            for name, path in {
                "manifest": manifest_path,
                "graph": graph_path,
                "probe": probe_path,
                "ptx": ptx_path,
                "sass": sass_path,
                "nvdisasm": nvdisasm_path,
                "resources": resource_path,
            }.items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for bucket in ("m16", "m32"):
        parser.add_argument(
            f"--{bucket}-topology-dir", type=Path, required=True
        )
        parser.add_argument(
            f"--{bucket}-graph", type=Path, required=True
        )
        parser.add_argument(
            f"--{bucket}-probe", type=Path, required=True
        )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = {}
    for bucket in ("m16", "m32"):
        records[bucket] = audit_variant(
            getattr(args, f"{bucket}_topology_dir"),
            getattr(args, f"{bucket}_graph"),
            getattr(args, f"{bucket}_probe"),
        )
    report = {
        "schema": "glm52-task10-cutlass-binary-topology-v2",
        "passed": all(
            record["proved_one_sm"] for record in records.values()
        ),
        "required_proof": {
            "ptx": (
                "tcgen05.mma.cta_group::1 and no cta_group::2"
            ),
            "sass": "UTCQMMA.1CTA and no UTCQMMA.2CTA",
            "runtime": (
                "one graph kernel, cluster 1x1x1, zero workspace, "
                "one active CTA per SM"
            ),
        },
        "variants": records,
    }
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "variants": {
                    name: {
                        "proved_one_sm": row["proved_one_sm"],
                        "ptx_1cta": row["ptx"][
                            "tcgen05_mma_cta_group_1"
                        ],
                        "sass_one_cta": row["sass"]["UTCQMMA_one_CTA"],
                        "sass_2cta": row["sass"]["UTCQMMA_2CTA"],
                        "registers": row["resources"]["registers"],
                        "stack_bytes": row["resources"]["stack_bytes"],
                        "local_bytes": row["resources"]["local_bytes"],
                    }
                    for name, row in records.items()
                },
            },
            sort_keys=True,
        )
    )
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
