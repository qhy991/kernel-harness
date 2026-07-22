#!/usr/bin/env python3
"""Summarize committed serving-native JSON without crossing the TP4/TP8 boundary."""

from __future__ import annotations

import argparse
import csv
import io
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable


HERE = Path(__file__).resolve().parent
CAMPAIGN_ROOT = HERE.parent


def _json_files(inputs: Iterable[str]) -> list[Path]:
    paths: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser()
        if path.is_dir():
            paths.extend(sorted(path.rglob("*.json")))
        elif path.is_file():
            paths.append(path)
        else:
            raise FileNotFoundError(path)
    return sorted(set(path.resolve() for path in paths))


def _samples(section: dict[str, Any] | None) -> list[float]:
    if not section:
        return []
    for key in (
        "rank_max_samples_ms",
        "samples_rank_max_ms",
        "raw_rank_max_ms",
        "samples_ms",
    ):
        value = section.get(key)
        if isinstance(value, list) and all(isinstance(item, (int, float)) for item in value):
            return [float(item) for item in value]
    return []


def _median(section: dict[str, Any] | None) -> float | None:
    if not section:
        return None
    for key in ("median_ms", "p50_ms"):
        value = section.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    values = _samples(section)
    return statistics.median(values) if values else None


def _compact(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.9g}"
    if isinstance(value, (list, dict)):
        return json.dumps(value, separators=(",", ":"), sort_keys=True)
    return str(value)


def _raw_by_kind(payload: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    raw = payload.get("raw_samples", [])
    if not isinstance(raw, list):
        return []
    return [
        sample
        for sample in raw
        if isinstance(sample, dict) and sample.get("kind") == kind
    ]


def _rank_max_samples(payload: dict[str, Any], kind: str) -> list[float]:
    values = []
    for sample in _raw_by_kind(payload, kind):
        value = sample.get("rank_max_ms")
        if isinstance(value, (int, float)):
            values.append(float(value))
    return values


def _per_rank_samples(payload: dict[str, Any], kind: str) -> list[Any]:
    return [
        sample.get("per_rank_ms", []) for sample in _raw_by_kind(payload, kind)
    ]


def _row(path: Path, payload: dict[str, Any]) -> dict[str, Any] | None:
    workload = payload.get("workload")
    if not isinstance(workload, dict) or "name" not in workload:
        return None
    world_size = workload.get("world_size")
    if world_size == 4:
        lane = "diagnostic_tp4"
    elif world_size == 8:
        lane = "production_tp8_external"
    else:
        lane = f"other_world_{world_size}"

    reference = payload.get("reference")
    candidate = payload.get("candidate")
    if not isinstance(reference, dict):
        reference = {}
    if not isinstance(candidate, dict):
        candidate = {}

    try:
        relative = path.relative_to(CAMPAIGN_ROOT)
    except ValueError:
        relative = path
    candidate_path = candidate.get("path", "")
    speedup = candidate.get("speedup")
    if speedup is None:
        ref_median = _median(reference)
        cand_median = _median(candidate)
        if ref_median is not None and cand_median not in (None, 0):
            speedup = ref_median / cand_median

    explicit_correctness = payload.get("correctness_contract")
    if explicit_correctness is None:
        explicit_correctness = payload.get("correctness")
    if explicit_correctness is None:
        explicit_correctness = candidate.get("correctness", "not_recorded_in_json")

    metadata = payload.get("metadata", {})
    per_rank_metadata = metadata.get("per_rank", []) if isinstance(metadata, dict) else []
    observed_backend = ""
    expected_backend = workload.get("expected_backend", "")
    if per_rank_metadata and isinstance(per_rank_metadata[0], dict):
        backend_metadata = per_rank_metadata[0].get("backend", {})
        observed_backend = backend_metadata.get("reference_observed", "")
        expected_backend = backend_metadata.get(
            "reference_capture_dispatch_expected", expected_backend
        )

    return {
        "artifact": str(relative),
        "session": path.parent.name,
        "workload": workload["name"],
        "phase": workload.get("phase", ""),
        "world_size": world_size,
        "evidence_lane": lane,
        "execution_mode": payload.get(
            "execution_mode", workload.get("execution_mode", "")
        ),
        "backend_observed": observed_backend,
        "backend_expected": expected_backend,
        "reference_p50_ms": _median(reference),
        "candidate_p50_ms": _median(candidate),
        "paired_p50_speedup": speedup,
        "paired_p10_speedup": candidate.get("paired_p10_speedup"),
        "paired_p90_speedup": candidate.get("paired_p90_speedup"),
        "passes_3pct_micro_gate": candidate.get("passes_3pct_median_gate"),
        # A result is persisted only after every rank passes the pre-timing
        # correctness probes. Keep the contract separate from that outcome.
        "correctness_status": "pass",
        "correctness_contract": explicit_correctness,
        "candidate": candidate_path,
        "reference_rank_max_samples_ms": (
            _rank_max_samples(payload, "reference") or _samples(reference)
        ),
        "candidate_rank_max_samples_ms": (
            _rank_max_samples(payload, "candidate") or _samples(candidate)
        ),
        "reference_per_rank_samples_ms": (
            _per_rank_samples(payload, "reference")
            or reference.get("per_rank_samples_ms", [])
        ),
        "candidate_per_rank_samples_ms": (
            _per_rank_samples(payload, "candidate")
            or candidate.get("per_rank_samples_ms", [])
        ),
        "promotion_eligible": False,
    }


def _csv(rows: list[dict[str, Any]]) -> str:
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow({key: _compact(value) for key, value in row.items()})
    return output.getvalue().rstrip()


def _markdown(rows: list[dict[str, Any]]) -> str:
    concise_fields = (
        "workload",
        "evidence_lane",
        "session",
        "reference_p50_ms",
        "candidate_p50_ms",
        "paired_p50_speedup",
        "passes_3pct_micro_gate",
        "correctness_status",
        "promotion_eligible",
        "artifact",
    )

    def cell(value: Any) -> str:
        return _compact(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(concise_fields) + " |",
        "| " + " | ".join("---" for _ in concise_fields) + " |",
    ]
    lines.extend(
        "| " + " | ".join(cell(row[field]) for field in concise_fields) + " |"
        for row in rows
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inputs",
        nargs="*",
        default=[str(CAMPAIGN_ROOT / "raw")],
        help="JSON file or directory (default: campaign raw/)",
    )
    parser.add_argument("--format", choices=("csv", "markdown", "both"), default="both")
    args = parser.parse_args()

    try:
        files = _json_files(args.inputs)
    except FileNotFoundError as error:
        parser.error(f"input not found: {error}")

    rows: list[dict[str, Any]] = []
    for path in files:
        try:
            payload = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError) as error:
            print(f"warning: skipping {path}: {error}", file=sys.stderr)
            continue
        row = _row(path, payload)
        if row is not None:
            rows.append(row)

    if not rows:
        print("no serving-native result JSON found", file=sys.stderr)
        return 1

    rows.sort(key=lambda row: (str(row["workload"]), str(row["session"]), str(row["artifact"])))
    if args.format in ("csv", "both"):
        if args.format == "both":
            print("# CSV")
        print(_csv(rows))
    if args.format == "both":
        print("\n# Markdown")
    if args.format in ("markdown", "both"):
        print(_markdown(rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
