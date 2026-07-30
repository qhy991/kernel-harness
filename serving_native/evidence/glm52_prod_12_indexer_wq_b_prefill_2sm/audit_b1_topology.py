#!/usr/bin/env python3
"""Bind each reached Task 12 B1 graph symbol to PTX, SASS and resources."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _section(text: str, marker: str, next_pattern: str) -> str:
    start = text.find(marker)
    if start < 0:
        raise RuntimeError(f"missing section marker: {marker[:120]}")
    match = re.search(next_pattern, text[start + len(marker) :], re.MULTILINE)
    end = len(text) if match is None else start + len(marker) + match.start()
    return text[start:end]


def _opcode_count(section: str, opcode: str) -> int:
    return len(
        re.findall(
            rf"/\*[0-9a-f]+\*/\s+(?:@\S+\s+)?{re.escape(opcode)}"
            r"(?:[.\s;])",
            section,
            flags=re.IGNORECASE,
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology-dir", type=Path, required=True)
    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    topology = args.topology_dir.resolve()
    sass_path = topology / "sass.txt"
    ptx_path = topology / "ptx.txt"
    resource_path = topology / "resource_usage.txt"
    module_path = topology / "task12_cutlass_b1.so"
    cubins = sorted(topology.glob("*.sm_100a.cubin"))
    if len(cubins) != 1:
        raise RuntimeError(f"expected one sm_100a cubin, found {cubins}")
    cubin_path = cubins[0]
    sass = sass_path.read_text()
    ptx = ptx_path.read_text()
    resources = resource_path.read_text()
    graph = json.loads(args.graph.read_text())

    records = {}
    symbols = []
    for variant, graph_record in graph["variants"].items():
        kernel_nodes = [
            node
            for node in graph_record["graph"]["nodes"]
            if "KERNEL" in node["type"]
        ]
        if len(kernel_nodes) != 1:
            raise RuntimeError(f"{variant} does not have one kernel node")
        node = kernel_nodes[0]
        symbol = node["kernel"]
        symbols.append(symbol)
        sass_section = _section(
            sass,
            f"Function : {symbol}",
            r"^\s*Function : ",
        )
        ptx_section = _section(
            ptx,
            f".entry {symbol}(",
            r"^(?:\.visible )?\.entry ",
        )
        resource_match = re.search(
            rf" Function {re.escape(symbol)}:\n"
            r"  REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",
            resources,
        )
        if resource_match is None:
            raise RuntimeError(f"missing resource record for {variant}")
        sass_2cta = sass_section.count("UTCQMMA.2CTA")
        sass_1cta = sass_section.count("UTCQMMA.1CTA")
        ptx_2cta = ptx_section.count("tcgen05.mma.cta_group::2")
        ptx_1cta = ptx_section.count("tcgen05.mma.cta_group::1")
        ldl = _opcode_count(sass_section, "LDL")
        stl = _opcode_count(sass_section, "STL")
        records[variant] = {
            "symbol": symbol,
            "symbol_sha256": hashlib.sha256(symbol.encode()).hexdigest(),
            "ptx": {
                "tcgen05_mma_cta_group_2": ptx_2cta,
                "tcgen05_mma_cta_group_1": ptx_1cta,
                "tcgen05_cp_cta_group_2": ptx_section.count(
                    "tcgen05.cp.cta_group::2"
                ),
                "tma_load_or_store": ptx_section.count(
                    "cp.async.bulk.tensor"
                ),
                "mbarrier_mentions": ptx_section.count("mbarrier"),
            },
            "sass": {
                "UTCQMMA_2CTA": sass_2cta,
                "UTCQMMA_1CTA": sass_1cta,
                "UTCCP": sass_section.count("UTCCP"),
                "UTMALDG": sass_section.count("UTMALDG"),
                "UTMASTG": sass_section.count("UTMASTG"),
                "TMEM_mentions": sass_section.count("TMEM"),
                "LDL": ldl,
                "STL": stl,
            },
            "resources": {
                "registers": int(resource_match.group(1)),
                "stack_bytes": int(resource_match.group(2)),
                "static_shared_bytes": int(resource_match.group(3)),
                "local_bytes": int(resource_match.group(4)),
                "launch_shared_memory_bytes": node[
                    "shared_memory_bytes"
                ],
            },
            "launch": {
                "grid": node["grid"],
                "block": node["block"],
                "cluster": node["cluster"],
                "kernel_node_count": graph_record["kernel_node_count"],
                "no_helper_kernel_or_copy_node": graph_record[
                    "no_helper_kernel_or_copy_node"
                ],
            },
            "schedule_proof": {
                "two_sm_tmem": (
                    ptx_section.count("tcgen05.cp.cta_group::2") > 0
                    and sass_section.count("UTCCP") > 0
                ),
                "tma": (
                    ptx_section.count("cp.async.bulk.tensor") > 0
                    and sass_section.count("UTMALDG") > 0
                    and sass_section.count("UTMASTG") > 0
                ),
                "mbarrier": ptx_section.count("mbarrier") > 0,
                "cluster_launch_control": (
                    node["cluster"] == [2, 1, 1]
                    and graph_record["kernel_node_count"] == 1
                ),
                "no_unexpected_local_spill_opcodes": ldl == 0 and stl == 0,
            },
            "proved_two_sm": bool(
                ptx_2cta > 0
                and ptx_1cta == 0
                and sass_2cta > 0
                and sass_1cta == 0
                and node["cluster"] == [2, 1, 1]
                and graph_record["kernel_node_count"] == 1
                and graph_record["no_helper_kernel_or_copy_node"]
                and ldl == 0
                and stl == 0
            ),
        }

    passed = (
        graph["passed"]
        and len(set(symbols)) == 3
        and all(record["proved_two_sm"] for record in records.values())
        and all(
            all(record["schedule_proof"].values())
            for record in records.values()
        )
        and ".target sm_100a" in ptx
    )
    document = {
        "schema": "task12_cutlass_b1_topology_audit_v1",
        "passed": passed,
        "required_proof": {
            "ptx": "tcgen05.mma.cta_group::2 and no cta_group::1",
            "sass": (
                "UTCQMMA.2CTA and no UTCQMMA.1CTA or unexpected LDL/STL"
            ),
            "runtime": (
                "one reached kernel node with cluster [2,1,1], no helper"
            ),
            "schedule": "TMA + mbarrier + two-SM TMEM/CLC launch",
        },
        "binary_identity": {
            "module": {
                "path": str(module_path),
                "sha256": _sha256(module_path),
            },
            "cubin": {
                "path": str(cubin_path),
                "sha256": _sha256(cubin_path),
            },
            "sm_target": "sm_100a",
        },
        "variants": records,
        "source_artifacts": {
            "sass": {
                "path": str(sass_path),
                "sha256": _sha256(sass_path),
            },
            "ptx": {
                "path": str(ptx_path),
                "sha256": _sha256(ptx_path),
            },
            "resources": {
                "path": str(resource_path),
                "sha256": _sha256(resource_path),
            },
            "graph": {
                "path": str(args.graph.resolve()),
                "sha256": _sha256(args.graph),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "variants": {
                    name: {
                        "ptx_2cta": record["ptx"][
                            "tcgen05_mma_cta_group_2"
                        ],
                        "sass_2cta": record["sass"]["UTCQMMA_2CTA"],
                        "cluster": record["launch"]["cluster"],
                        "registers": record["resources"]["registers"],
                        "LDL": record["sass"]["LDL"],
                        "STL": record["sass"]["STL"],
                    }
                    for name, record in records.items()
                },
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
