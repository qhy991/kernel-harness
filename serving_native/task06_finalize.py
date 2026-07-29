#!/usr/bin/env python3
"""Close Task 06 evidence into an auditor-owned terminal summary."""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.audit_result import audit_path
from serving_native.contract_v2 import sha256_file, utc_now

TASK_BASES = (
    "shared_gate_up_leaf_decode",
    "shared_gate_up_apply_decode",
    "shared_gate_up_swiglu_decode",
    "shared_expert_prefix_decode",
)
MODES = ("eager", "cuda_graph")
M_VALUES = (16, 32)
BINARY_NAMES = (
    "stock_leaf_nk",
    "stock_apply_dynamic",
    "b1_m16",
    "b1_m32",
    "b2_m16",
    "b2_m32",
)


def _load_result(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    audit = audit_path(path, verify_files=True)
    if not audit["valid"]:
        raise RuntimeError(
            f"{path} failed audit: {'; '.join(audit['errors'])}"
        )
    return json.loads(path.read_text()), audit


def _result_row(
    path: Path,
    result: dict[str, Any],
    audit: dict[str, Any],
) -> dict[str, Any]:
    estimates = result["aggregate"]["performance_estimates"]
    device = result["execution"].get("device_profile_summary")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "task": result["workload"]["name"],
        "mode": result["execution"]["mode"],
        "audit_valid": audit["valid"],
        "performance_gate_passed": audit["performance_gate_passed"],
        "series_pass": [
            series["passes_3pct_gate"] for series in result["series"]
        ],
        "pooled_speedup": estimates["pooled_speedup"],
        "ab_median_speedup": estimates["ab_median_speedup"],
        "ba_median_speedup": estimates["ba_median_speedup"],
        "order_balanced_speedup": estimates["order_balanced_speedup"],
        "reference_median_us": result["reference"]["median_ms"] * 1000.0,
        "candidate_median_us": result["candidate"]["median_ms"] * 1000.0,
        "device_profile_summary": device,
        "late_jit_or_artifact_change": result["provenance"]["jit"][
            "capture_or_timing_detected"
        ],
        "fallback_count": result["implementations"]["candidate"][
            "fallback_count"
        ],
        "reference_delegations": result["implementations"]["candidate"][
            "reference_delegations"
        ],
        "gpu_uuid": result["provenance"]["hardware"]["uuid"],
        "physical_gpu": result["provenance"]["hardware"]["physical_index"],
        "setup_controls": result["provenance"]["setup_controls"],
    }


def _load_matrix(root: Path, implementation: str) -> list[dict[str, Any]]:
    directory = root / implementation
    paths = sorted(directory.glob("*.json"))
    if len(paths) != 16:
        raise RuntimeError(
            f"{implementation} matrix has {len(paths)} results, expected 16"
        )
    rows = []
    seen: set[tuple[str, str]] = set()
    for path in paths:
        result, audit = _load_result(path)
        key = (result["workload"]["name"], result["execution"]["mode"])
        if key in seen:
            raise RuntimeError(f"duplicate matrix lane: {key}")
        seen.add(key)
        row = _result_row(path, result, audit)
        row["identity_control"] = result["candidate"]["identity_control"]
        if implementation == "candidate" and row["identity_control"]:
            raise RuntimeError(f"candidate lane is an identity control: {path}")
        if implementation == "identity" and not row["identity_control"]:
            raise RuntimeError(f"identity lane is not marked identity: {path}")
        rows.append(row)
    expected = {
        (f"{base}_m{m}", mode)
        for base in TASK_BASES
        for m in M_VALUES
        for mode in MODES
    }
    if seen != expected:
        raise RuntimeError(
            f"{implementation} lane set mismatch: "
            f"missing={sorted(expected - seen)}, extra={sorted(seen - expected)}"
        )
    return sorted(rows, key=lambda row: (row["task"], row["mode"]))


def _correctness(path: Path) -> dict[str, Any]:
    document = json.loads(path.read_text())
    if document.get("schema") != "glm52_task06_correctness_v1":
        raise RuntimeError("Task 06 correctness schema mismatch")
    if document.get("passed") is not True:
        raise RuntimeError("Task 06 correctness matrix did not pass")
    for artifact in document.get("artifacts", []):
        artifact_path = Path(artifact["path"])
        if (
            not artifact_path.is_file()
            or sha256_file(artifact_path) != artifact["sha256"]
        ):
            raise RuntimeError(
                f"correctness artifact drifted: {artifact_path}"
            )
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "passed": True,
        "buckets": {
            name: {
                "passed": bucket["passed"],
                "gate_summary": bucket["gate_summary"],
            }
            for name, bucket in document["buckets"].items()
        },
        "setup_controls": document["setup_controls"],
    }


def _binary_record(directory: Path) -> dict[str, Any]:
    required = (
        "jit_key.txt",
        "kernel.cu",
        "kernel.cubin",
        "nvdisasm.txt",
        "resources.txt",
        "elf.txt",
    )
    for name in required:
        if not (directory / name).is_file():
            raise RuntimeError(f"binary evidence missing: {directory / name}")
    sass = (directory / "nvdisasm.txt").read_text()
    resources = (directory / "resources.txt").read_text()
    elf = (directory / "elf.txt").read_text()
    match = re.search(
        r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)",
        resources,
    )
    if match is None:
        raise RuntimeError(f"cannot parse resources: {directory}")
    registers, stack, shared, local = map(int, match.groups())
    utcqmma = len(re.findall(r"\bUTCQMMA(?:\.2CTA)?\b", sass))
    utcqmma_2cta = len(re.findall(r"\bUTCQMMA\.2CTA\b", sass))
    return {
        "directory": str(directory.resolve()),
        "jit_key": (directory / "jit_key.txt")
        .read_text()
        .strip()
        .removeprefix("jit_key="),
        "hashes": {
            name: sha256_file(directory / name) for name in required
        },
        "resource_usage": {
            "registers": registers,
            "stack_bytes": stack,
            "shared_bytes": shared,
            "local_bytes": local,
        },
        "sass": {
            "utcqmma": utcqmma,
            "utcqmma_2cta": utcqmma_2cta,
            "mufu": len(re.findall(r"\bMUFU\b", sass)),
            "ldl_or_stl": len(re.findall(r"\b(?:LDL|STL)\b", sass)),
            "tcgen05_1cta_attribute": "EIATTR_TCGEN05_1CTA_USED" in elf,
            "tcgen05_2cta_attribute": "EIATTR_TCGEN05_2CTA_USED" in elf,
        },
    }


def run(
    performance_root: Path,
    correctness_path: Path,
    binaries_root: Path,
) -> dict[str, Any]:
    candidate = _load_matrix(performance_root, "candidate")
    identity = _load_matrix(performance_root, "identity")
    correctness = _correctness(correctness_path)
    binaries = {
        name: _binary_record(binaries_root / name) for name in BINARY_NAMES
    }

    bucket_records: dict[str, Any] = {}
    for m in M_VALUES:
        lane_names = {f"{base}_m{m}" for base in TASK_BASES}
        rows = [row for row in candidate if row["task"] in lane_names]
        failed = [
            {
                "task": row["task"],
                "mode": row["mode"],
                "series_pass": row["series_pass"],
                "pooled_speedup": row["pooled_speedup"],
                "ab_median_speedup": row["ab_median_speedup"],
                "ba_median_speedup": row["ba_median_speedup"],
                "order_balanced_speedup": row[
                    "order_balanced_speedup"
                ],
            }
            for row in rows
            if not row["performance_gate_passed"]
        ]
        bucket_records[f"m{m}"] = {
            "required_lanes": len(rows),
            "all_required_lanes_pass": not failed,
            "failed_lanes": failed,
        }

    identity_balanced = [
        row["order_balanced_speedup"] for row in identity
    ]
    all_candidate_valid = all(row["audit_valid"] for row in candidate)
    all_identity_valid = all(row["audit_valid"] for row in identity)
    no_late_jit = all(
        not row["late_jit_or_artifact_change"]
        for row in (*candidate, *identity)
    )
    no_fallback = all(
        row["fallback_count"] == 0 and row["reference_delegations"] == 0
        for row in candidate
    )
    any_failed_required_lane = any(
        not record["all_required_lanes_pass"]
        for record in bucket_records.values()
    )
    disposition = (
        "no-replacement"
        if any_failed_required_lane
        else "external-acceptance-candidate"
    )
    if disposition != "no-replacement":
        raise RuntimeError(
            "this finalizer only closes the observed Task 06 no-replacement "
            "matrix; production promotion requires checkpoint/SBO gates"
        )

    return {
        "schema": "glm52_task06_terminal_summary_v1",
        "created_utc": utc_now(),
        "task": 6,
        "terminal_disposition": disposition,
        "production_default": "off",
        "integration_performed": False,
        "performance_threshold": 1.03,
        "all_candidate_results_audit_valid": all_candidate_valid,
        "all_identity_results_audit_valid": all_identity_valid,
        "no_late_jit_or_artifact_changes": no_late_jit,
        "no_candidate_fallback_or_reference_delegation": no_fallback,
        "bucket_acceptance": bucket_records,
        "identity_control_order_balanced": {
            "minimum": min(identity_balanced),
            "median": statistics.median(identity_balanced),
            "maximum": max(identity_balanced),
        },
        "correctness": correctness,
        "candidate_results": candidate,
        "identity_results": identity,
        "binaries": binaries,
        "external_gates": {
            "immutable_checkpoint_available": False,
            "tp8_dp8_ep8_checkpoint_sbo_run_available": False,
            "synthetic_alternate_stream_is_promotional": False,
            "not_reached_because_local_performance_already_failed": True,
        },
        "decision_rule": (
            "no-replacement because at least one mandatory local lane failed "
            "the per-series pooled/AB/BA/order-balanced >=1.03 contract"
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--performance-root", type=Path, required=True)
    parser.add_argument("--correctness", type=Path, required=True)
    parser.add_argument("--binaries-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    document = run(
        args.performance_root.expanduser().resolve(),
        args.correctness.expanduser().resolve(),
        args.binaries_root.expanduser().resolve(),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "terminal_disposition": document["terminal_disposition"],
                "bucket_acceptance": document["bucket_acceptance"],
                "identity_control_order_balanced": document[
                    "identity_control_order_balanced"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
