#!/usr/bin/env python3
"""Audit Task 07 evidence and emit the exact terminal no-replacement record."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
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
    "shared_down_leaf_decode",
    "shared_down_apply_decode",
    "shared_down_proj_decode",
    "shared_expert_block_decode",
    "shared_expert_overlap_decode",
)
M_VALUES = (16, 32)
MODES = ("eager", "cuda_graph")
EXPECTED_HEADS = {
    "kernel_harness": "6b9b44b7667f2cd7132144869075d0477e45e012",
    "sglang": "32165c92ec2a80e46db99e27430c4b7554379d9a",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _result_row(path: Path) -> dict[str, Any]:
    audit = audit_path(path, verify_files=True)
    if not audit["valid"]:
        raise RuntimeError(
            f"{path} failed result audit: {'; '.join(audit['errors'])}"
        )
    result = _load_json(path)
    estimates = result["aggregate"]["performance_estimates"]
    if result["run"]["repeat"] < 50 or result["run"]["requested_series"] < 3:
        raise RuntimeError(f"{path} is not a 50-pair/three-series result")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "task": result["workload"]["name"],
        "mode": result["execution"]["mode"],
        "m": result["workload"]["params"]["m"],
        "audit": audit,
        "identity_control": result["candidate"]["identity_control"],
        "performance_gate_passed": result["aggregate"][
            "performance_gate_passed"
        ],
        "every_series_passes_3pct": result["aggregate"][
            "every_series_passes_3pct"
        ],
        "series": [
            {
                "passes": series["passes_3pct_gate"],
                **series["performance_estimates"],
            }
            for series in result["series"]
        ],
        "pooled_speedup": estimates["pooled_speedup"],
        "order_balanced_speedup": estimates[
            "order_balanced_speedup"
        ],
        "ab_median_speedup": estimates["ab_median_speedup"],
        "ba_median_speedup": estimates["ba_median_speedup"],
        "reference_median_us": result["reference"]["median_ms"] * 1000.0,
        "candidate_median_us": result["candidate"]["median_ms"] * 1000.0,
        "device_profile_summary": result["execution"].get(
            "device_profile_summary"
        ),
        "late_jit_or_artifact_change": result["provenance"]["jit"][
            "capture_or_timing_detected"
        ],
        "fallback_count": result["implementations"]["candidate"][
            "fallback_count"
        ],
        "reference_delegations": result["implementations"]["candidate"][
            "reference_delegations"
        ],
        "candidate_hits": result["implementations"]["candidate"][
            "hit_count"
        ],
        "gpu_uuid": result["provenance"]["hardware"]["uuid"],
        "physical_gpu": result["provenance"]["hardware"][
            "physical_index"
        ],
        "setup_controls": result["provenance"]["setup_controls"],
    }


def _load_matrix(
    directory: Path,
    *,
    expected: set[tuple[str, str]],
    identity: bool,
) -> list[dict[str, Any]]:
    paths = sorted(directory.glob("*.json"))
    if len(paths) != len(expected):
        raise RuntimeError(
            f"{directory} has {len(paths)} results, expected {len(expected)}"
        )
    rows = [_result_row(path) for path in paths]
    observed = {(row["task"], row["mode"]) for row in rows}
    if observed != expected:
        raise RuntimeError(
            f"{directory} lane mismatch: "
            f"missing={sorted(expected - observed)}, "
            f"extra={sorted(observed - expected)}"
        )
    if any(row["identity_control"] != identity for row in rows):
        raise RuntimeError(f"{directory} identity-control mismatch")
    return sorted(rows, key=lambda row: (row["task"], row["mode"]))


def _verify_embedded_artifacts(document: dict[str, Any]) -> None:
    for artifact in document.get("artifacts", []):
        path = Path(artifact["path"])
        if not path.is_file() or sha256_file(path) != artifact["sha256"]:
            raise RuntimeError(f"artifact drifted: {path}")


def _git_record(path: Path, expected: str) -> dict[str, Any]:
    def command(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(path), *args],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            check=True,
        ).stdout

    head = command("rev-parse", "HEAD").strip()
    diff = command("diff", "--binary")
    status = command("status", "--short").splitlines()
    return {
        "path": str(path.resolve()),
        "head": head,
        "expected_base": expected,
        "head_matches_expected_base": head == expected,
        "status": status,
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest(),
        "diff_bytes": len(diff.encode()),
    }


def _source_manifest(sglang_root: Path) -> dict[str, Any]:
    files = (
        REPO_ROOT / "serving_native" / "runner.py",
        REPO_ROOT / "serving_native" / "workloads.py",
        REPO_ROOT / "serving_native" / "selftest.py",
        REPO_ROOT / "serving_native" / "task07_correctness.py",
        REPO_ROOT / "serving_native" / "task07_feasibility.py",
        REPO_ROOT / "serving_native" / "task07_performance_matrix.sh",
        REPO_ROOT / "serving_native" / "task07_collect_binaries.py",
        REPO_ROOT / "serving_native" / "task07_environment.py",
        REPO_ROOT / "serving_native" / "task07_finalize.py",
        REPO_ROOT
        / "serving_native"
        / "candidates"
        / "task07_contract.py",
        REPO_ROOT
        / "serving_native"
        / "candidates"
        / "task07_deep_gemm.py",
        REPO_ROOT
        / "serving_native"
        / "candidates"
        / "task07_fixed_nk.py",
        REPO_ROOT
        / "serving_native"
        / "candidates"
        / "task07_one_sm_128.py",
        REPO_ROOT
        / "serving_native"
        / "candidates"
        / "task07_one_sm_256.py",
        sglang_root
        / "third_party"
        / "DeepGEMM-GLM52"
        / "csrc"
        / "apis"
        / "gemm.hpp",
        sglang_root
        / "third_party"
        / "DeepGEMM-GLM52"
        / "csrc"
        / "jit_kernels"
        / "impls"
        / "sm100_fp8_fp4_gemm_1d1d.hpp",
        sglang_root
        / "third_party"
        / "DeepGEMM-GLM52"
        / "csrc"
        / "tvm_ffi_api.cpp",
        sglang_root
        / "third_party"
        / "DeepGEMM-GLM52"
        / "deep_gemm"
        / "include"
        / "deep_gemm"
        / "epilogue"
        / "sm100_store_cd_swap_ab.cuh",
        sglang_root
        / "third_party"
        / "DeepGEMM-GLM52"
        / "deep_gemm"
        / "include"
        / "deep_gemm"
        / "impls"
        / "sm100_fp8_fp4_gemm_1d1d.cuh",
        sglang_root
        / "third_party"
        / "DeepGEMM-GLM52"
        / "sgl_deep_gemm"
        / "__init__.py",
    )
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise RuntimeError(f"source manifest missing files: {missing}")
    return {
        "files": [
            {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
            for path in files
        ],
        "repositories": {
            "kernel_harness": _git_record(
                REPO_ROOT, EXPECTED_HEADS["kernel_harness"]
            ),
            "sglang": _git_record(
                sglang_root, EXPECTED_HEADS["sglang"]
            ),
        },
    }


def run(
    performance_root: Path,
    correctness_path: Path,
    feasibility_path: Path,
    binary_manifest_path: Path,
    environment_path: Path,
    sglang_root: Path,
) -> dict[str, Any]:
    full_expected = {
        (f"{base}_m{m}", mode)
        for base in TASK_BASES
        for m in M_VALUES
        for mode in MODES
    }
    a1_expected = {
        (f"shared_down_leaf_decode_m{m}", mode)
        for m in M_VALUES
        for mode in MODES
    }
    b1 = _load_matrix(
        performance_root / "b1",
        expected=full_expected,
        identity=False,
    )
    identity = _load_matrix(
        performance_root / "identity",
        expected=full_expected,
        identity=True,
    )
    a1 = _load_matrix(
        performance_root / "a1",
        expected=a1_expected,
        identity=False,
    )

    correctness = _load_json(correctness_path)
    feasibility = _load_json(feasibility_path)
    binaries = _load_json(binary_manifest_path)
    environment = _load_json(environment_path)
    if correctness.get("schema") != "glm52_task07_correctness_v1":
        raise RuntimeError("Task 07 correctness schema mismatch")
    if correctness.get("passed") is not True:
        raise RuntimeError("Task 07 correctness did not pass")
    _verify_embedded_artifacts(correctness)
    if (
        feasibility.get("schema")
        != "glm52_task07_bounded_feasibility_v1"
        or feasibility.get("expected_outcome_reproduced") is not True
    ):
        raise RuntimeError("Task 07 bounded feasibility is incomplete")
    _verify_embedded_artifacts(feasibility)
    if (
        binaries.get("schema") != "glm52_task07_final_binary_v1"
        or binaries.get("valid_b1_one_sm_topology_passed") is not True
    ):
        raise RuntimeError("Task 07 final-binary one-SM proof failed")
    if environment.get("schema") != "glm52_task07_environment_v2":
        raise RuntimeError("Task 07 environment schema mismatch")

    a1_eager = [row for row in a1 if row["mode"] == "eager"]
    a1_graph = [row for row in a1 if row["mode"] == "cuda_graph"]
    b1_eager = [row for row in b1 if row["mode"] == "eager"]
    b1_graph = [row for row in b1 if row["mode"] == "cuda_graph"]
    if any(row["performance_gate_passed"] for row in a1_eager):
        raise RuntimeError("observed A1 eager rejection changed")
    if not all(row["performance_gate_passed"] for row in a1_graph):
        raise RuntimeError("observed A1 graph-only result changed")
    if any(row["performance_gate_passed"] for row in b1_eager):
        raise RuntimeError("observed B1 eager rejection changed")
    if not all(row["performance_gate_passed"] for row in b1_graph):
        raise RuntimeError("observed B1 graph result changed")
    if any(row["late_jit_or_artifact_change"] for row in (*a1, *b1, *identity)):
        raise RuntimeError("late JIT or artifact drift detected")
    if any(
        row["fallback_count"] != 0
        or row["reference_delegations"] != 0
        for row in (*a1, *b1)
    ):
        raise RuntimeError("candidate fallback/reference delegation detected")

    identity_balanced = [
        row["order_balanced_speedup"] for row in identity
    ]
    bucket_acceptance: dict[str, Any] = {}
    for m in M_VALUES:
        rows = [row for row in b1 if row["m"] == m]
        failed = [
            {
                "task": row["task"],
                "mode": row["mode"],
                "series": row["series"],
                "pooled_speedup": row["pooled_speedup"],
                "order_balanced_speedup": row[
                    "order_balanced_speedup"
                ],
                "ab_median_speedup": row["ab_median_speedup"],
                "ba_median_speedup": row["ba_median_speedup"],
            }
            for row in rows
            if not row["performance_gate_passed"]
        ]
        bucket_acceptance[f"m{m}"] = {
            "required_lanes": len(rows),
            "all_required_lanes_pass": not failed,
            "failed_lanes": failed,
        }
    if not all(
        record["failed_lanes"] for record in bucket_acceptance.values()
    ):
        raise RuntimeError("no-replacement requires a failed local lane per M")

    source_manifest = _source_manifest(sglang_root)
    return {
        "schema": "glm52_task07_terminal_summary_v1",
        "created_utc": utc_now(),
        "task": 7,
        "terminal_disposition": "no-replacement",
        "production_default": "off",
        "integration_performed": False,
        "performance_threshold": 1.03,
        "measurement_contract": {
            "independent_series": 3,
            "pairs_per_series": 50,
            "estimators": (
                "pooled, order-balanced, AB median, BA median; "
                "all finite and >=1.03 in every series"
            ),
        },
        "decision_rule": (
            "no-replacement because both independent M buckets fail "
            "mandatory eager local lanes; graph-only and device-only gains "
            "cannot promote"
        ),
        "a1": {
            "exact_m_mnk_attempted": False,
            "reason": (
                "fixed-N/K failed eager for both M values; plan expansion "
                "condition was not met"
            ),
            "results": a1,
        },
        "b1": {
            "bounded_feasibility": {
                "path": str(feasibility_path.resolve()),
                "sha256": sha256_file(feasibility_path),
                "advancing_tiles": feasibility["advancing_tiles"],
                "rejected_tiles": feasibility["rejected_tiles"],
            },
            "one_sm_topology": {
                "path": str(binary_manifest_path.resolve()),
                "sha256": sha256_file(binary_manifest_path),
                "passed": True,
            },
            "bucket_acceptance": bucket_acceptance,
            "results": b1,
        },
        "correctness": {
            "path": str(correctness_path.resolve()),
            "sha256": sha256_file(correctness_path),
            "passed": True,
            "buckets": {
                name: record["passed"]
                for name, record in correctness["buckets"].items()
            },
            "downstream": correctness["downstream"]["passed"],
            "fault_matrix": correctness["fault_matrix"]["passed"],
        },
        "identity_controls": {
            "results": identity,
            "order_balanced": {
                "minimum": min(identity_balanced),
                "median": statistics.median(identity_balanced),
                "maximum": max(identity_balanced),
            },
            "used_to_correct_candidate_results": False,
        },
        "environment": {
            "path": str(environment_path.resolve()),
            "sha256": sha256_file(environment_path),
            "root_free_gib": environment["disk"]["root_free_gib"],
            "checkpoint_available": environment[
                "external_acceptance"
            ]["immutable_glm52_checkpoint_available"],
        },
        "external_acceptance": {
            "immutable_checkpoint_available": environment[
                "external_acceptance"
            ]["immutable_glm52_checkpoint_available"],
            "tp8_dp8_ep8_run_available": environment[
                "external_acceptance"
            ]["tp8_dp8_ep8_acceptance_run_available"],
            "reached": False,
            "not_reached_because_local_gate_failed": True,
        },
        "all_candidate_results_audit_valid": all(
            row["audit"]["valid"] for row in (*a1, *b1)
        ),
        "all_identity_results_audit_valid": all(
            row["audit"]["valid"] for row in identity
        ),
        "no_late_jit_or_artifact_changes": True,
        "no_candidate_fallback_or_reference_delegation": True,
        "source_manifest": source_manifest,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--performance-root", type=Path, required=True)
    parser.add_argument("--correctness", type=Path, required=True)
    parser.add_argument("--feasibility", type=Path, required=True)
    parser.add_argument("--binary-manifest", type=Path, required=True)
    parser.add_argument("--environment", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise RuntimeError(f"refusing to overwrite {output}")
    document = run(
        args.performance_root.expanduser().resolve(),
        args.correctness.expanduser().resolve(),
        args.feasibility.expanduser().resolve(),
        args.binary_manifest.expanduser().resolve(),
        args.environment.expanduser().resolve(),
        args.sglang_root.expanduser().resolve(),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "terminal_disposition": document["terminal_disposition"],
                "bucket_acceptance": document["b1"][
                    "bucket_acceptance"
                ],
                "identity_order_balanced": document[
                    "identity_controls"
                ]["order_balanced"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
