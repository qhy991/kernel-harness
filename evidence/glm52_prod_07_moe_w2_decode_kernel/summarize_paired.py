#!/usr/bin/env python3
"""Summarize all exact production-W2 paired microbench artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path


EVIDENCE = Path(__file__).resolve().parent
ROOT = EVIDENCE.parents[1]


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


ALIGNMENT_RUN = re.compile(r"moe-w2-(?:packed-baseline|alignment(?:32|64|96|128))$")
SMS_RUN = re.compile(r"moe-w2-alignment(?:32|64|96|128)-sms\d+$")
WORKLOADS = {
    "moe_w2_grouped_decode_m16",
    "moe_w2_grouped_decode_m32",
    "moe_w2_grouped_decode_m16_current_source_m5",
    "moe_w2_grouped_decode_m32_current_source_m9",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--campaign", choices=("alignment", "sms", "all"), default="alignment"
    )
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--output-prefix")
    args = parser.parse_args()

    rows = []
    provenance = {
        "harness_sha256": set(),
        "deep_gemm_extension_sha256": set(),
        "deep_gemm_device_source_sha256": set(),
        "kernel_harness_head": set(),
        "sglang_head": set(),
    }
    pattern = "profile/moe-w2-*/analysis/microbench/*.json"
    for path in sorted(ROOT.glob(pattern)):
        run_name = path.relative_to(ROOT).parts[1]
        if args.campaign == "alignment" and not ALIGNMENT_RUN.fullmatch(run_name):
            continue
        if args.campaign == "sms" and not SMS_RUN.fullmatch(run_name):
            continue
        data = json.loads(path.read_text())
        if data.get("benchmark") != "glm52_production_moe_w2_grouped_decode":
            raise RuntimeError(f"wrong benchmark identity: {path}")
        if data["workload"] not in WORKLOADS:
            raise RuntimeError(f"unexpected workload in {path}: {data['workload']}")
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
        env = data["environment"]
        provenance["harness_sha256"].add(data["harness_sha256"])
        provenance["deep_gemm_extension_sha256"].add(
            env["deep_gemm_extension_sha256"]
        )
        provenance["deep_gemm_device_source_sha256"].add(
            env["deep_gemm_device_source_sha256"]
        )
        provenance["kernel_harness_head"].add(env["kernel_harness_git"]["head"])
        provenance["sglang_head"].add(env["sglang_git"]["head"])
        rows.append(
            {
                "artifact": str(path.relative_to(ROOT)),
                "run_name": run_name,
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

    if not rows:
        raise RuntimeError(f"no {args.campaign} paired artifacts found")
    if args.campaign == "alignment" and not args.allow_incomplete:
        observed = {(row["workload"], row["alignment"]) for row in rows}
        expected = {(workload, alignment) for workload in WORKLOADS for alignment in (32, 64, 96, 128)}
        if observed != expected or len(rows) != len(expected):
            missing = sorted(expected - observed)
            extra = sorted(observed - expected)
            raise RuntimeError(
                f"incomplete alignment campaign: rows={len(rows)} "
                f"missing={missing} extra={extra}"
            )
    inconsistent = {key: sorted(values) for key, values in provenance.items() if len(values) != 1}
    if inconsistent:
        raise RuntimeError(f"mixed provenance in paired campaign: {inconsistent}")

    prefix = args.output_prefix or f"paired_{args.campaign}_summary"
    summary = {
        "schema_version": 2,
        "campaign": args.campaign,
        "provenance": {key: next(iter(values)) for key, values in provenance.items()},
        "rows": rows,
    }
    (EVIDENCE / f"{prefix}.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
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
    with (EVIDENCE / f"{prefix}.csv").open("w", newline="") as handle:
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
    (EVIDENCE / f"{prefix}.md").write_text("\n".join(lines) + "\n")
    print(
        json.dumps(
            {
                "artifacts": len(rows),
                "campaign": args.campaign,
                "output_prefix": prefix,
                "output": str(EVIDENCE),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
