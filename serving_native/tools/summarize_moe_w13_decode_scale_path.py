#!/usr/bin/env python3
"""Strictly summarize a goal-18 serialized component campaign."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


PLAN_TASKS = {
    f"moe_{region}_decode_m{bucket}"
    for region in ("w13_grouped", "w13_handoff", "compute_region")
    for bucket in (16, 32)
}
HANDOFF_TASKS = {
    f"moe_w13_handoff_decode_m{bucket}" for bucket in (16, 32)
}
DIRECT_DEFAULT_TASKS = {
    f"moe_w13_{region}_decode_m{bucket}"
    for region in ("grouped", "handoff")
    for bucket in (16, 32)
}
CURRENT_TASKS = {
    f"moe_{region}_decode_m{bucket}_current_source_m{expected}"
    for region in ("w13_grouped", "w13_handoff", "compute_region")
    for bucket, expected in ((16, 5), (32, 9))
}
EXPECTED_GROUPS = (
    {(arm, task) for arm in ("identity", "direct", "registry") for task in PLAN_TASKS}
    | {("reuse", task) for task in HANDOFF_TASKS}
    | {("direct_default", task) for task in DIRECT_DEFAULT_TASKS}
    | {("current_identity", task) for task in CURRENT_TASKS}
)


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(q * len(ordered))))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign")
    args = parser.parse_args()
    root = Path(args.campaign).expanduser().resolve()
    result_dir = root / "results"
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    errors: list[str] = []

    for path in sorted(result_dir.glob("*.json")):
        if path.name.startswith("graph__"):
            continue
        try:
            payload = json.loads(path.read_text())
        except Exception as exc:
            errors.append(f"{path.name}: invalid JSON: {exc}")
            continue
        if payload.get("schema_version") != 2:
            errors.append(f"{path.name}: expected schema_version=2")
            continue
        candidate = payload.get("candidate")
        if not isinstance(candidate, dict):
            errors.append(f"{path.name}: paired candidate result required")
            continue
        if payload.get("initial_candidate_correctness", {}).get("passed") is not True:
            errors.append(f"{path.name}: initial correctness did not pass")
        if payload.get("fresh_input_correctness", {}).get("passed") is not True:
            errors.append(f"{path.name}: fresh-input correctness did not pass")
        if payload.get("deep_gemm_pdl", {}).get("resolved") is not True:
            errors.append(f"{path.name}: production PDL was not resolved true")
        ref_samples = payload.get("reference", {}).get("samples_ms")
        cand_samples = candidate.get("samples_ms")
        ratios = candidate.get("paired_speedups")
        if not (
            isinstance(ref_samples, list)
            and isinstance(cand_samples, list)
            and isinstance(ratios, list)
            and len(ref_samples) == len(cand_samples) == len(ratios) == 10
        ):
            errors.append(f"{path.name}: expected ten paired raw samples")
        stem = path.stem
        try:
            arm, task, trial_text = stem.split("__", 2)
            trial = int(trial_text.removeprefix("trial"))
        except Exception:
            errors.append(f"{path.name}: invalid arm/task/trial filename")
            continue
        if trial not in (1, 2, 3):
            errors.append(f"{path.name}: invalid trial {trial}")
        groups[(arm, task)].append(payload)

    actual_groups = set(groups)
    for arm, task in sorted(EXPECTED_GROUPS - actual_groups):
        errors.append(f"{arm}/{task}: required group is missing")
    for arm, task in sorted(actual_groups - EXPECTED_GROUPS):
        errors.append(f"{arm}/{task}: unexpected group")

    rows = []
    for (arm, task), payloads in sorted(groups.items()):
        if len(payloads) != 3:
            errors.append(f"{arm}/{task}: expected 3 trials, found {len(payloads)}")
            continue
        refs = [
            float(value)
            for payload in payloads
            for value in payload["reference"]["samples_ms"]
        ]
        cands = [
            float(value)
            for payload in payloads
            for value in payload["candidate"]["samples_ms"]
        ]
        ratios = [
            float(value)
            for payload in payloads
            for value in payload["candidate"]["paired_speedups"]
        ]
        trial_speedups = [
            float(payload["candidate"]["speedup"]) for payload in payloads
        ]
        rows.append(
            {
                "arm": arm,
                "task": task,
                "samples": len(ratios),
                "reference_p50_ms": statistics.median(refs),
                "candidate_p50_ms": statistics.median(cands),
                "paired_speedup_p10": _percentile(ratios, 0.1),
                "paired_speedup_p50": statistics.median(ratios),
                "paired_speedup_p90": _percentile(ratios, 0.9),
                "trial_median_speedups": trial_speedups,
                "all_trials_correct": all(
                    payload["fresh_input_correctness"]["passed"]
                    for payload in payloads
                ),
            }
        )

    graph_files = sorted(result_dir.glob("graph__*.json"))
    for path in graph_files:
        payload = json.loads(path.read_text())
        if payload.get("alternating_input_liveness_passed") is not True:
            errors.append(f"{path.name}: graph liveness failed")
        if payload.get("eager_stock_correctness_passed") is not True:
            errors.append(f"{path.name}: graph correctness failed")
        if len(payload.get("replays", [])) != 5:
            errors.append(f"{path.name}: expected five graph replays")
    if len(graph_files) != 20:
        errors.append(f"expected 20 graph checks, found {len(graph_files)}")

    summary = {
        "schema_version": 1,
        "campaign": str(root),
        "groups": rows,
        "graph_checks": len(graph_files),
        "errors": errors,
        "passed": not errors,
    }
    (root / "campaign_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# Goal 18 component campaign",
        "",
        "| Arm | Task | Ref p50 ms | Candidate p50 ms | Paired p50 | p10--p90 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {arm} | {task} | {reference_p50_ms:.6f} | "
            "{candidate_p50_ms:.6f} | {paired_speedup_p50:.6f}x | "
            "{paired_speedup_p10:.6f}x--{paired_speedup_p90:.6f}x |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            f"Graph checks: {len(graph_files)}",
            f"Strict errors: {len(errors)}",
        ]
    )
    if errors:
        lines.extend(["", "## Errors", "", *[f"- {error}" for error in errors]])
    (root / "campaign_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
