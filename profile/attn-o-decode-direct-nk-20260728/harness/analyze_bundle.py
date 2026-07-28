#!/usr/bin/env python3
"""Audit and summarize the complete goal-27 same-GPU evidence bundle."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audit_harness_identity import audit_bundle

from serving_native.audit_result import audit_document

RESULTS = {
    f"{boundary}_m{m}_{mode}": (
        f"{boundary}_m{m}_{mode}.json",
        1.00 if boundary == "apply" and mode == "eager" else 1.03,
    )
    for boundary in ("leaf", "apply")
    for m in (16, 32)
    for mode in ("eager", "graph")
}


def _cuda_event_count(result: dict[str, Any], implementation: str) -> int:
    profiles = result["execution"]["kernel_profiles"]
    return len(profiles[implementation]["events"])


def _graph_contract(result: dict[str, Any]) -> dict[str, Any]:
    records = []
    all_equal = True
    any_kernel_identity_delta = False
    for series in result["series"]:
        captures = series["graph"]["captures"]
        reference = [
            capture for capture in captures if capture["implementation"] == "reference"
        ]
        candidate = [
            capture for capture in captures if capture["implementation"] == "candidate"
        ]
        canonical_count = reference[0]["node_count"]
        canonical_types = reference[0]["node_type_counts"]
        equal = all(
            capture["node_count"] == canonical_count
            and capture["node_type_counts"] == canonical_types
            and not capture["forbidden_nodes"]
            for capture in reference + candidate
        )
        reference_kernels = {
            kernel
            for capture in reference
            for kernel in capture["kernel_identities"]
        }
        candidate_kernels = {
            kernel
            for capture in candidate
            for kernel in capture["kernel_identities"]
        }
        identity_delta = reference_kernels != candidate_kernels
        all_equal = all_equal and equal
        any_kernel_identity_delta = any_kernel_identity_delta or identity_delta
        records.append(
            {
                "series_index": series["series_index"],
                "reference_node_count": canonical_count,
                "candidate_node_counts": [
                    capture["node_count"] for capture in candidate
                ],
                "node_type_counts_equal": equal,
                "reference_kernels": sorted(reference_kernels),
                "candidate_kernels": sorted(candidate_kernels),
                "kernel_identity_delta": identity_delta,
            }
        )
    return {
        "series": records,
        "no_extra_or_forbidden_nodes": all_equal,
        "kernel_identity_delta_observed": any_kernel_identity_delta,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    bundle = args.bundle.resolve()

    route = json.loads((bundle / "runtime_contract.json").read_text())
    summary: dict[str, Any] = {
        "schema": "glm52-goal27-bundle-summary-v2",
        "bundle": str(bundle),
        "runtime_contract": route,
        "results": {},
    }
    harness_identity = audit_bundle(bundle)
    summary["harness_identity"] = harness_identity
    all_valid = bool(route.get("pass")) and harness_identity["valid"]
    all_thresholds = True
    all_node_contracts = True
    all_profiler_contracts = True
    strict_v2_every_run = True

    for name, (filename, threshold) in RESULTS.items():
        path = bundle / filename
        result = json.loads(path.read_text())
        audit = audit_document(result, verify_files=True)
        speeds = [float(series["median_speedup"]) for series in result["series"]]
        threshold_pass = all(speed >= threshold for speed in speeds)
        strict_v2_every_run = (
            strict_v2_every_run
            and bool(result["aggregate"]["performance_gate_passed"])
        )
        mode = result["execution"]["mode"]
        if mode == "cuda_graph":
            node_contract = _graph_contract(result)
            profiler_contract = None
            all_node_contracts = (
                all_node_contracts
                and node_contract["no_extra_or_forbidden_nodes"]
            )
        else:
            reference_events = _cuda_event_count(result, "reference")
            candidate_events = _cuda_event_count(result, "candidate")
            profiler_contract = {
                "reference_cuda_events": reference_events,
                "candidate_cuda_events": candidate_events,
                "no_extra_kernel_event": candidate_events == reference_events,
                "reference_kernels": result["execution"]["kernel_profiles"][
                    "reference"
                ]["kernel_identities"],
                "candidate_kernels": result["execution"]["kernel_profiles"][
                    "candidate"
                ]["kernel_identities"],
            }
            node_contract = None
            all_profiler_contracts = (
                all_profiler_contracts
                and profiler_contract["no_extra_kernel_event"]
            )
        summary["results"][name] = {
            "path": str(path),
            "workload": result["workload"]["name"],
            "execution_mode": mode,
            "audit": audit,
            "required_threshold": threshold,
            "series_median_speedups": speeds,
            "threshold_pass": threshold_pass,
            "candidate_fallback_count": result["implementations"]["candidate"][
                "fallback_count"
            ],
            "candidate_reference_delegations": result["implementations"][
                "candidate"
            ]["reference_delegations"],
            "jit_capture_or_timing_detected": result["provenance"]["jit"][
                "capture_or_timing_detected"
            ],
            "graph_contract": node_contract,
            "profiler_contract": profiler_contract,
        }
        all_valid = (
            all_valid
            and audit["valid"]
            and result["implementations"]["candidate"]["fallback_count"] == 0
            and result["implementations"]["candidate"]["reference_delegations"] == 0
            and not result["provenance"]["jit"]["capture_or_timing_detected"]
        )
        all_thresholds = all_thresholds and threshold_pass

    local_pass = bool(
        all_valid
        and all_thresholds
        and all_node_contracts
        and all_profiler_contracts
    )
    summary["aggregate"] = {
        "all_schema_v2_results_valid": all_valid,
        "all_task_thresholds_pass": all_thresholds,
        "all_graphs_have_no_extra_or_forbidden_nodes": all_node_contracts,
        "all_eager_profiles_have_no_extra_kernel_event": all_profiler_contracts,
        "strict_v2_1_03_every_run": strict_v2_every_run,
        "local_pass": local_pass,
        "disposition": (
            "external-acceptance-candidate" if local_pass else "no-replacement"
        ),
        "production_default": "off",
        "external_gate": "TP8/DP8/EP8 GLM-5.2 checkpoint server validation",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary["aggregate"], sort_keys=True))
    return 0 if local_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
