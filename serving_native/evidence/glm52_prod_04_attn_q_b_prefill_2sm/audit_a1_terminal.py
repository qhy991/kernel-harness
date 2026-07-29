#!/usr/bin/env python3
"""Terminal audit for Task 04's current-source DeepGEMM A1 route."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

LEAF_VARIANTS = ("dynamic", "nk", "mnk")
BOUNDARIES = (
    "leaf_graph",
    "apply_eager",
    "apply_graph",
    "region_eager",
    "region_graph",
)
GRAPH_BOUNDARIES = ("leaf_graph", "apply_graph", "region_graph")
DIRECT_COMPARISONS = (
    "dynamic_vs_nk",
    "dynamic_vs_mnk",
    "nk_vs_mnk",
)
COMPILED_DIMS = {
    "nk": (0, 16384, 2048),
    "mnk": (4096, 16384, 2048),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_audit(path: Path) -> dict:
    document = json.loads(path.read_text())
    audit = document["inputs"][0]
    if audit["sha256"] != _sha256(Path(audit["path"])):
        raise RuntimeError(f"four-estimator hash drift: {path}")
    return audit


def _estimator_range(audit: dict) -> tuple[float, float]:
    values = [
        value
        for series in audit["series"]
        for value in series["estimators"].values()
    ]
    return min(values), max(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    leaf = {}
    for variant in LEAF_VARIANTS:
        result_path = root / f"{variant}_leaf_eager.json"
        result = json.loads(result_path.read_text())
        audit_path = root / f"{variant}_leaf_eager.four_estimators.json"
        audit = _load_audit(audit_path)
        profile = result["execution"]["kernel_profiles"]
        leaf[variant] = {
            "result": {
                "path": str(result_path),
                "sha256": _sha256(result_path),
            },
            "four_estimator_audit": {
                "path": str(audit_path),
                "sha256": _sha256(audit_path),
            },
            "correctness_passed": result["correctness"]["status"] == "pass",
            "all_series_pass_stock_comparison": audit[
                "every_series_passes_all_estimators"
            ],
            "estimator_range": list(_estimator_range(audit)),
            "candidate_profile_us": sum(
                float(event["duration_us"])
                for event in profile["candidate"]["events"]
            ),
            "reference_profile_us": sum(
                float(event["duration_us"])
                for event in profile["reference"]["events"]
            ),
            "fallback_count": result["implementations"]["candidate"][
                "fallback_count"
            ],
            "reference_delegations": result["implementations"]["candidate"][
                "reference_delegations"
            ],
        }

    direct = {}
    for comparison in DIRECT_COMPARISONS:
        audit_path = root / (
            f"direct_same_process.{comparison}.four_estimators.json"
        )
        audit = _load_audit(audit_path)
        direct[comparison] = {
            "audit": {
                "path": str(audit_path),
                "sha256": _sha256(audit_path),
            },
            "all_series_pass": audit[
                "every_series_passes_all_estimators"
            ],
            "estimator_range": list(_estimator_range(audit)),
        }
    direct_raw_path = root / "direct_same_process.json"
    direct_raw = json.loads(direct_raw_path.read_text())
    host_submission = {}
    for comparison in direct_raw["comparisons"]:
        name = f"{comparison['left']}_vs_{comparison['right']}"
        host_submission[name] = [
            {
                "left_median_us": item["host_submission_us"]["reference"][
                    "median"
                ],
                "right_median_us": item["host_submission_us"]["candidate"][
                    "median"
                ],
            }
            for item in comparison["series"]
        ]

    boundary_root = root / "mnk_boundaries"
    boundaries = {}
    for boundary in BOUNDARIES:
        result_path = boundary_root / f"{boundary}.json"
        audit_path = boundary_root / f"{boundary}.four_estimators.json"
        result = json.loads(result_path.read_text())
        audit = _load_audit(audit_path)
        graph_captures = [
            capture
            for series in result["series"]
            for capture in series.get("graph", {}).get("captures", [])
            if capture["implementation"] == "candidate"
        ]
        boundaries[boundary] = {
            "result": {
                "path": str(result_path),
                "sha256": _sha256(result_path),
            },
            "four_estimator_audit": {
                "path": str(audit_path),
                "sha256": _sha256(audit_path),
            },
            "execution_mode": result["execution"]["mode"],
            "correctness_passed": result["correctness"]["status"] == "pass",
            "graph_validation_passed": result["correctness"][
                "graph_validation"
            ],
            "all_series_pass": audit[
                "every_series_passes_all_estimators"
            ],
            "estimator_range": list(_estimator_range(audit)),
            "fallback_count": result["implementations"]["candidate"][
                "fallback_count"
            ],
            "reference_delegations": result["implementations"]["candidate"][
                "reference_delegations"
            ],
            "candidate_graph_capture_count": len(graph_captures),
            "all_candidate_captures_live_and_two_sm": (
                bool(graph_captures)
                and all(
                    capture["input_mutation_replayed"]
                    and capture["output_poison_replayed"]
                    and capture["deterministic_replay"]
                    and capture["non_default_stream"]
                    and not capture["forbidden_nodes"]
                    and any(
                        node["cluster"] == [2, 1, 1]
                        and "4096ELj16384ELj2048" in node["kernel"]
                        for node in capture["nodes"]
                    )
                    for capture in graph_captures
                )
            ),
        }

    topology = {}
    for variant, expected_dims in COMPILED_DIMS.items():
        variant_root = root / "topology" / variant
        source_path = variant_root / "kernel.cu"
        cubin_path = variant_root / "kernel.cubin"
        sass_path = variant_root / "sass.txt"
        resource_path = variant_root / "resource_usage.txt"
        source = source_path.read_text()
        sass = sass_path.read_text()
        resources = resource_path.read_text()
        dims_pattern = (
            rf"\n\s*{expected_dims[0]}, {expected_dims[1]}, "
            rf"{expected_dims[2]},\n"
        )
        resource = re.search(
            r"REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",
            resources,
        )
        if resource is None:
            raise RuntimeError(f"missing A1 resource record: {variant}")
        topology[variant] = {
            "source": {
                "path": str(source_path),
                "sha256": _sha256(source_path),
            },
            "cubin": {
                "path": str(cubin_path),
                "sha256": _sha256(cubin_path),
            },
            "compiled_dims": list(expected_dims),
            "compiled_dims_in_source": bool(
                re.search(dims_pattern, source)
            ),
            "sass": {
                "path": str(sass_path),
                "sha256": _sha256(sass_path),
                "UTCQMMA_2CTA": sass.count("UTCQMMA.2CTA"),
                "UTCQMMA_1CTA": sass.count("UTCQMMA.1CTA"),
                "UTMALDG": sass.count("UTMALDG"),
                "UTMASTG": sass.count("UTMASTG"),
                "TMEM_mentions": sass.count("TMEM"),
            },
            "resources": {
                "registers": int(resource.group(1)),
                "stack_bytes": int(resource.group(2)),
                "static_shared_bytes": int(resource.group(3)),
                "local_bytes": int(resource.group(4)),
            },
        }

    serving_native_root = root.parents[2]
    candidate_sources = [
        serving_native_root / "candidates" / (
            f"attn_q_b_prefill_deepgemm_{variant}.py"
        )
        for variant in LEAF_VARIANTS
    ]
    candidate_sources.append(
        serving_native_root
        / "candidates"
        / "attn_q_b_prefill_deepgemm_common.py"
    )
    forbidden_global_mutations = (
        "set_num_sms",
        "set_pdl",
        "set_tc_util",
    )
    global_mutation_free = all(
        token not in path.read_text()
        for path in candidate_sources
        for token in forbidden_global_mutations
    )
    passed = bool(
        all(
            item["correctness_passed"]
            and item["all_series_pass_stock_comparison"]
            and item["fallback_count"] == 0
            and item["reference_delegations"] == 0
            for item in leaf.values()
        )
        and all(not item["all_series_pass"] for item in direct.values())
        and all(
            item["correctness_passed"]
            and item["fallback_count"] == 0
            and item["reference_delegations"] == 0
            for item in boundaries.values()
        )
        and boundaries["apply_eager"]["all_series_pass"]
        and boundaries["region_eager"]["all_series_pass"]
        and all(
            not boundaries[name]["all_series_pass"]
            and boundaries[name]["graph_validation_passed"]
            and boundaries[name]["all_candidate_captures_live_and_two_sm"]
            for name in GRAPH_BOUNDARIES
        )
        and all(
            record["compiled_dims_in_source"]
            and record["sass"]["UTCQMMA_2CTA"] > 0
            and record["sass"]["UTCQMMA_1CTA"] == 0
            and record["resources"]["stack_bytes"] == 0
            and record["resources"]["local_bytes"] == 0
            for record in topology.values()
        )
        and global_mutation_free
    )
    document = {
        "schema": "task04_a1_terminal_audit_v1",
        "passed": passed,
        "route": "A1 current-source DeepGEMM per-call specialization",
        "leaf_stock_comparisons": leaf,
        "same_process_specialization_comparisons": direct,
        "cpu_submission": {
            "source": {
                "path": str(direct_raw_path),
                "sha256": _sha256(direct_raw_path),
            },
            "series_medians": host_submission,
            "interpretation": (
                "Direct dynamic/NK/MNK device comparisons do not reach 1.03; "
                "host submission medians are recorded separately and cannot "
                "promote the apparent wrapper-relative eager gain."
            ),
        },
        "selected_mnk_boundaries": boundaries,
        "topology": topology,
        "source_policy": {
            "per_call_compiled_dims_only": True,
            "process_global_mutation_free": global_mutation_free,
            "allocation_or_scale_pack_change": False,
        },
        "terminal_gate": {
            "production_graph_active": True,
            "failed_boundaries": list(GRAPH_BOUNDARIES),
            "decision": (
                "No replacement: the exact MNK specialization passes eager "
                "apply/region but fails every production-active graph "
                "performance boundary at the required 1.03 floor."
            ),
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
                "direct_comparisons_pass": {
                    name: record["all_series_pass"]
                    for name, record in direct.items()
                },
                "graph_boundaries_pass": {
                    name: boundaries[name]["all_series_pass"]
                    for name in GRAPH_BOUNDARIES
                },
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
