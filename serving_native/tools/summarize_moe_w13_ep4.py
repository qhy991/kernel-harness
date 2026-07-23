#!/usr/bin/env python3
"""Strict summary for the goal-18 four-rank diagnostic campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path


EXPECTED_EXTENSION = (
    "3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0"
)
EXPECTED_GROUPS = (
    {
        ("identity", f"ep4_deepep_ll_{region}_decode_m{bucket}")
        for region in ("dispatch", "combine")
        for bucket in (16, 32)
    }
    | {
        (arm, f"ep4_deepep_ll_moe_region_decode_m{bucket}")
        for arm in ("identity", "direct", "registry")
        for bucket in (16, 32)
    }
)
ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CANDIDATES = {
    "identity": ROOT / "serving_native/candidates/reference.py",
    "direct": ROOT / "serving_native/candidates/moe_w13_direct_launch.py",
    "registry": ROOT
    / "serving_native/candidates/moe_w13_registry_integration.py",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _runner_percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(fraction * len(ordered)) - 1))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign")
    args = parser.parse_args()
    root = Path(args.campaign).expanduser().resolve()
    groups = defaultdict(list)
    errors = []
    for path in sorted((root / "results").glob("*.json")):
        payload = json.loads(path.read_text())
        if payload.get("schema_version") != 2:
            errors.append(f"{path.name}: schema_version is not 2")
            continue
        workload = payload.get("workload", {})
        if workload.get("world_size") != 4:
            errors.append(f"{path.name}: not world_size=4")
        provenance = payload.get("runtime_provenance", {})
        if provenance.get("cuda_visible_devices") != "0,1,2,3":
            errors.append(f"{path.name}: unexpected visible GPU set")
        ranks = provenance.get("per_rank", [])
        if len(ranks) != 4:
            errors.append(f"{path.name}: expected four rank identities")
        for rank in ranks:
            deep_ep = rank.get("deep_ep", {})
            if deep_ep.get("extension_sha256") != EXPECTED_EXTENSION:
                errors.append(f"{path.name}: unexpected DeepEP extension")
        candidate = payload.get("candidate")
        if not isinstance(candidate, dict):
            errors.append(f"{path.name}: paired candidate result required")
            continue
        if payload.get("initial_candidate_correctness", {}).get("passed") is not True:
            errors.append(f"{path.name}: initial correctness did not pass")
        try:
            arm, task, trial_text = path.stem.split("__", 2)
            trial = int(trial_text.removeprefix("trial"))
        except Exception:
            errors.append(f"{path.name}: invalid filename")
            continue
        if trial not in (1, 2, 3):
            errors.append(f"{path.name}: invalid trial")
        if workload.get("name") != task:
            errors.append(f"{path.name}: workload name does not match filename")
        if payload.get("fresh_input_correctness", {}).get("passed") is not True:
            errors.append(f"{path.name}: fresh-input correctness did not pass")
        pdl = payload.get("deep_gemm_pdl", {})
        if workload.get("family") == "deepep_ll_moe_region":
            if pdl.get("applicable") is not True or pdl.get("resolved") is not True:
                errors.append(
                    f"{path.name}: production PDL was not applicable and resolved true"
                )
        elif pdl.get("applicable") is not False:
            errors.append(
                f"{path.name}: DeepGEMM PDL must be inapplicable outside the MoE region"
            )
        if not (
            len(payload["reference"].get("samples_ms", []))
            == len(candidate.get("samples_ms", []))
            == len(candidate.get("paired_speedups", []))
            == 10
        ):
            errors.append(f"{path.name}: expected ten paired raw samples")
        expected_candidate = EXPECTED_CANDIDATES.get(arm)
        if expected_candidate is None:
            errors.append(f"{path.name}: unknown candidate arm")
        else:
            if Path(candidate.get("path", "")).resolve() != expected_candidate:
                errors.append(f"{path.name}: candidate path does not match arm")
            if candidate.get("sha256") != _sha256(expected_candidate):
                errors.append(f"{path.name}: candidate hash does not match arm")
        if workload.get("family") == "deepep_ll_moe_region":
            abi = payload.get("input_abi", {})
            if abi.get("weight_fp8", {}).get("shape") != [64, 4096, 6144]:
                errors.append(f"{path.name}: unexpected EP4 W13 weight shape")
            if abi.get("weight_scale", {}).get("dtype") != "torch.int32":
                errors.append(f"{path.name}: W13 scale is not packed int32 UE8M0")
        groups[(arm, task)].append(payload)

    actual_groups = set(groups)
    for arm, task in sorted(EXPECTED_GROUPS - actual_groups):
        errors.append(f"{arm}/{task}: required group is missing")
    for arm, task in sorted(actual_groups - EXPECTED_GROUPS):
        errors.append(f"{arm}/{task}: unexpected group")

    rows = []
    for (arm, task), payloads in sorted(groups.items()):
        if len(payloads) != 3:
            errors.append(f"{arm}/{task}: expected three trials")
            continue
        references = [
            float(value)
            for payload in payloads
            for value in payload["reference"]["samples_ms"]
        ]
        candidates = [
            float(value)
            for payload in payloads
            for value in payload["candidate"]["samples_ms"]
        ]
        ratios = [
            float(value)
            for payload in payloads
            for value in payload["candidate"]["paired_speedups"]
        ]
        rows.append(
            {
                "arm": arm,
                "task": task,
                "reference_p50_ms": statistics.median(references),
                "candidate_p50_ms": statistics.median(candidates),
                "paired_speedup_p50": statistics.median(ratios),
                "paired_speedup_p10": _runner_percentile(ratios, 0.1),
                "paired_speedup_min": min(ratios),
                "passes_3pct_pooled_median": statistics.median(ratios) >= 1.03,
                "trial_median_speedups": [
                    payload["candidate"]["speedup"] for payload in payloads
                ],
            }
        )
    summary = {
        "schema_version": 1,
        "scope": "diagnostic_ep4_not_production",
        "groups": rows,
        "errors": errors,
        "passed": not errors,
    }
    (root / "campaign_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# Goal 18 EP4 diagnostic",
        "",
        "These world-size-4 results are not TP8/DP8/EP8 evidence.",
        "",
        "| Arm | Task | Reference p50 ms | Candidate p50 ms | Paired p50 | Paired p10 | Minimum |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {arm} | {task} | {reference_p50_ms:.6f} | "
            "{candidate_p50_ms:.6f} | {paired_speedup_p50:.6f}x | "
            "{paired_speedup_p10:.6f}x | {paired_speedup_min:.6f}x |".format(
                **row
            )
        )
    lines.extend(["", f"Strict errors: {len(errors)}"])
    if errors:
        lines.extend(["", *[f"- {error}" for error in errors]])
    (root / "campaign_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not errors else 2


if __name__ == "__main__":
    raise SystemExit(main())
