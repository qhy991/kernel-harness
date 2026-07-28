#!/usr/bin/env python3
"""Audit and summarize the complete goal-27 same-GPU evidence bundle."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from audit_harness_identity import audit_bundle

from serving_native.audit_result import audit_document

CAMPAIGN_THRESHOLD = 1.03

RESULTS = {
    f"apply_m{m}_{mode}": (
        f"apply_m{m}_{mode}.json",
        CAMPAIGN_THRESHOLD,
    )
    for m in (16, 32)
    for mode in ("eager", "graph")
}


def _recompute_four_estimates(series: dict[str, Any]) -> dict[str, Any]:
    """Independently recompute the campaign's four performance estimators."""

    raw_samples = series.get("raw_ordered_samples")
    if not isinstance(raw_samples, list) or not raw_samples or len(raw_samples) % 2:
        raise ValueError("raw ordered samples do not form complete pairs")

    reference_values: list[float] = []
    candidate_values: list[float] = []
    ratios_by_order: dict[str, list[float]] = {"AB": [], "BA": []}
    for offset in range(0, len(raw_samples), 2):
        pair = raw_samples[offset : offset + 2]
        order = pair[0].get("order")
        if order not in ratios_by_order or pair[1].get("order") != order:
            raise ValueError("sample pair has inconsistent AB/BA order")
        pair_index = pair[0].get("pair_index")
        if (
            not isinstance(pair_index, int)
            or pair[1].get("pair_index") != pair_index
        ):
            raise ValueError("sample pair has inconsistent pair indices")

        values: dict[str, float] = {}
        for sample in pair:
            implementation = sample.get("implementation")
            latency = sample.get("latency_ms")
            if implementation not in {"reference", "candidate"}:
                raise ValueError("sample pair has an invalid implementation")
            if implementation in values:
                raise ValueError("sample pair repeats an implementation")
            if not isinstance(latency, (int, float)):
                raise ValueError("sample pair latency is not numeric")
            numeric_latency = float(latency)
            if not math.isfinite(numeric_latency) or numeric_latency <= 0.0:
                raise ValueError("sample pair latency is non-finite/non-positive")
            values[implementation] = numeric_latency
        if set(values) != {"reference", "candidate"}:
            raise ValueError("sample pair is incomplete")

        ratio = values["reference"] / values["candidate"]
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError("sample pair speedup is non-finite/non-positive")
        reference_values.append(values["reference"])
        candidate_values.append(values["candidate"])
        ratios_by_order[order].append(ratio)

    if not ratios_by_order["AB"] or not ratios_by_order["BA"]:
        raise ValueError("both AB and BA order strata are required")

    pooled = statistics.median(reference_values) / statistics.median(
        candidate_values
    )
    ab_median = statistics.median(ratios_by_order["AB"])
    ba_median = statistics.median(ratios_by_order["BA"])
    order_balanced = math.sqrt(ab_median * ba_median)
    estimates = {
        "pooled_speedup": pooled,
        "order_balanced_speedup": order_balanced,
        "ab_median_speedup": ab_median,
        "ba_median_speedup": ba_median,
    }
    if not all(
        math.isfinite(value) and value > 0.0 for value in estimates.values()
    ):
        raise ValueError("a required performance estimate is non-finite")
    return {
        "contract": "finite_pooled_order_balanced_ab_ba_v1",
        "pair_count": len(raw_samples) // 2,
        **estimates,
        "all_finite": True,
        "passes_campaign_gate": all(
            value >= CAMPAIGN_THRESHOLD for value in estimates.values()
        ),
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
        four_estimator_series = [
            {
                "series_index": series["series_index"],
                **_recompute_four_estimates(series),
            }
            for series in result["series"]
        ]
        threshold_pass = bool(audit["performance_gate_passed"]) and all(
            record["passes_campaign_gate"] for record in four_estimator_series
        )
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
            "four_estimator_series": four_estimator_series,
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
        "all_campaign_thresholds_pass": all_thresholds,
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
