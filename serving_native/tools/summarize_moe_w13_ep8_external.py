#!/usr/bin/env python3
"""Strict reducer for the external EP8 lower-level W13 region campaign."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import defaultdict
from pathlib import Path


EXPECTED_TASKS = {
    "deepep_ll_moe_region_decode_m16_current_source_m5",
    "deepep_ll_moe_region_decode_m32_current_source_m9",
}
EXPECTED_GROUPS = {
    (arm, task)
    for arm in ("identity", "registry")
    for task in EXPECTED_TASKS
}
ROOT = Path(__file__).resolve().parents[2]
EXPECTED_CANDIDATES = {
    "identity": ROOT / "serving_native/candidates/reference.py",
    "registry": ROOT
    / "serving_native/candidates/moe_w13_registry_integration.py",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign")
    args = parser.parse_args()
    root = Path(args.campaign).expanduser().resolve()
    groups = defaultdict(list)
    errors: list[str] = []
    extension_hashes: set[str] = set()

    for path in sorted((root / "results").glob("*.json")):
        payload = json.loads(path.read_text())
        if payload.get("schema_version") != 2:
            errors.append(f"{path.name}: schema_version is not 2")
            continue
        workload = payload.get("workload", {})
        if workload.get("world_size") != 8:
            errors.append(f"{path.name}: not world_size=8")
        if workload.get("name") not in EXPECTED_TASKS:
            errors.append(f"{path.name}: unexpected workload")
        provenance = payload.get("runtime_provenance", {})
        visible = provenance.get("cuda_visible_devices", "").split(",")
        if len(visible) != 8:
            errors.append(f"{path.name}: expected eight visible GPUs")
        ranks = provenance.get("per_rank", [])
        if len(ranks) != 8:
            errors.append(f"{path.name}: expected eight rank identities")
        record_hashes = {
            rank.get("deep_ep", {}).get("extension_sha256") for rank in ranks
        }
        if None in record_hashes or len(record_hashes) != 1:
            errors.append(f"{path.name}: ranks did not resolve one DeepEP binary")
        else:
            extension_hashes.update(record_hashes)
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
        if payload.get("deep_gemm_pdl", {}).get("resolved") is not True:
            errors.append(f"{path.name}: production PDL was not resolved true")
        if not (
            len(payload.get("reference", {}).get("samples_ms", []))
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
        abi = payload.get("input_abi", {})
        if abi.get("weight_fp8", {}).get("shape") != [32, 4096, 6144]:
            errors.append(f"{path.name}: unexpected EP8 W13 weight shape")
        if abi.get("weight_scale", {}).get("dtype") != "torch.int32":
            errors.append(f"{path.name}: W13 scale is not packed int32 UE8M0")
        groups[(arm, task)].append(payload)

    actual_groups = set(groups)
    for arm, task in sorted(EXPECTED_GROUPS - actual_groups):
        errors.append(f"{arm}/{task}: required group is missing")
    for arm, task in sorted(actual_groups - EXPECTED_GROUPS):
        errors.append(f"{arm}/{task}: unexpected group")
    if len(extension_hashes) != 1:
        errors.append(
            "campaign did not resolve one common DeepEP extension across records"
        )

    rows = []
    for (arm, task), payloads in sorted(groups.items()):
        if len(payloads) != 3:
            errors.append(f"{arm}/{task}: expected three trials")
            continue
        reference = [
            float(sample)
            for payload in payloads
            for sample in payload["reference"]["samples_ms"]
        ]
        candidate = [
            float(sample)
            for payload in payloads
            for sample in payload["candidate"]["samples_ms"]
        ]
        ratios = [
            float(sample)
            for payload in payloads
            for sample in payload["candidate"]["paired_speedups"]
        ]
        rows.append(
            {
                "arm": arm,
                "task": task,
                "reference_p50_ms": statistics.median(reference),
                "candidate_p50_ms": statistics.median(candidate),
                "paired_speedup_p50": statistics.median(ratios),
                "trial_median_speedups": [
                    payload["candidate"]["speedup"] for payload in payloads
                ],
            }
        )

    summary = {
        "schema_version": 1,
        "scope": "external_ep8_lower_level_eager_not_server_acceptance",
        "deep_ep_extension_sha256": (
            next(iter(extension_hashes)) if len(extension_hashes) == 1 else None
        ),
        "groups": rows,
        "errors": errors,
        "passed": not errors,
    }
    (root / "campaign_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    lines = [
        "# External EP8 lower-level W13 region campaign",
        "",
        "Passing this reducer is not production graph/overlap/e2e acceptance.",
        "",
        "| Arm | Task | Reference p50 ms | Candidate p50 ms | Paired p50 |",
        "|---|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            "| {arm} | {task} | {reference_p50_ms:.6f} | "
            "{candidate_p50_ms:.6f} | {paired_speedup_p50:.6f}x |".format(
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
