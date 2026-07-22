#!/usr/bin/env python3
"""Summarize all exact production-W2 paired microbench artifacts."""

from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path


EVIDENCE = Path(__file__).resolve().parent
ROOT = EVIDENCE.parents[1]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def main() -> int:
    rows = []
    pattern = "profile/moe-w2-*/analysis/microbench/*.json"
    for path in sorted(ROOT.glob(pattern)):
        data = json.loads(path.read_text())
        ratios = [
            float(value)
            for session in data["sessions"]
            for value in session["paired_speedup"]
        ]
        reference = [
            float(value)
            for session in data["sessions"]
            for value in session["reference_ms"]
        ]
        candidate = [
            float(value)
            for session in data["sessions"]
            for value in session["candidate_ms"]
        ]
        knobs = data["candidate_knobs"]
        rows.append(
            {
                "artifact": str(path.relative_to(ROOT)),
                "workload": data["workload"],
                "alignment": knobs["alignment"],
                "num_sms": knobs["num_sms"],
                "pairs": len(ratios),
                "reference_p50_ms": statistics.median(reference),
                "candidate_p50_ms": statistics.median(candidate),
                "paired_p10": percentile(ratios, 0.10),
                "paired_p50": statistics.median(ratios),
                "paired_p90": percentile(ratios, 0.90),
                "passes_3pct": statistics.median(ratios) >= 1.03,
                "correct_before": data["correctness_before_timing"][
                    "allclose_rtol_2e-2_atol_2e-2"
                ],
                "correct_fresh": data["correctness_after_timing_fresh_inputs"][
                    "allclose_rtol_2e-2_atol_2e-2"
                ],
            }
        )

    (EVIDENCE / "paired_summary.json").write_text(
        json.dumps({"schema_version": 1, "rows": rows}, indent=2, sort_keys=True)
        + "\n"
    )
    columns = list(rows[0]) if rows else [
        "artifact",
        "workload",
        "alignment",
        "num_sms",
        "pairs",
        "reference_p50_ms",
        "candidate_p50_ms",
        "paired_p10",
        "paired_p50",
        "paired_p90",
        "passes_3pct",
        "correct_before",
        "correct_fresh",
    ]
    with (EVIDENCE / "paired_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Paired production-W2 summary",
        "",
        "| Workload | Alignment | SMs | Pairs | Ref p50 (ms) | Cand p50 (ms) | Paired p10 | Paired p50 | Paired p90 | 3% gate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            "| {workload} | {alignment} | {num_sms} | {pairs} | "
            "{reference_p50_ms:.6f} | {candidate_p50_ms:.6f} | "
            "{paired_p10:.6f}x | {paired_p50:.6f}x | {paired_p90:.6f}x | "
            "{passes_3pct} |".format(**row)
        )
    (EVIDENCE / "paired_summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"artifacts": len(rows), "output": str(EVIDENCE)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
