#!/usr/bin/env python3
"""Extract per-PC stall hotspots and actual SASS from an NCU source report."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ncu_utils import load_action, metric_value_at


STALL_METRICS = (
    "long_scoreboard",
    "short_scoreboard",
    "wait",
    "barrier",
    "mio_throttle",
    "math_pipe_throttle",
    "dispatch_stall",
    "no_instructions",
    "not_selected",
    "selected",
    "branch_resolving",
    "misc",
)
PREFIX = "smsp__pcsamp_warps_issue_stalled_"


def _opcode(sass: str) -> str:
    tokens = sass.strip().split()
    if not tokens:
        return ""
    if tokens[0].startswith("@") and len(tokens) > 1:
        return tokens[1].split(".")[0]
    return tokens[0].split(".")[0]


def _source(action, pc: int) -> dict[str, object] | None:
    try:
        info = action.source_info(pc)
    except Exception:
        info = None
    if info is None:
        return None
    return {"file": info.file_name(), "line": info.line()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--text", type=Path, required=True)
    args = parser.parse_args()

    action = load_action(args.report)
    per_pc: dict[int, dict[str, int]] = defaultdict(dict)
    totals: dict[str, int] = {}
    all_pcs: set[int] = set()
    for short_name in STALL_METRICS:
        full_name = PREFIX + short_name
        try:
            metric = action[full_name]
        except Exception:
            continue
        totals[short_name] = int(metric.value())
        correlations = metric.correlation_ids()
        for index in range(metric.num_instances()):
            pc = int(correlations.as_uint64(index))
            all_pcs.add(pc)
            value = int(metric_value_at(metric, index) or 0)
            if value:
                per_pc[pc][short_name] = value

    try:
        sample_total = int(action["smsp__pcsamp_sample_count"].value())
    except Exception:
        sample_total = sum(totals.values())

    sass = {}
    for pc in sorted(all_pcs):
        try:
            sass[pc] = action.sass_by_pc(pc).strip()
        except Exception:
            sass[pc] = ""
    opcodes = Counter(_opcode(instruction) for instruction in sass.values() if instruction)

    hotspots = []
    for pc, stalls in per_pc.items():
        total = sum(stalls.values())
        hotspots.append(
            {
                "pc": f"0x{pc:x}",
                "samples": total,
                "pct_of_all_samples": 100.0 * total / sample_total if sample_total else 0.0,
                "stalls": dict(sorted(stalls.items(), key=lambda item: -item[1])),
                "sass": sass.get(pc, ""),
                "source": _source(action, pc),
            }
        )
    hotspots.sort(key=lambda row: -row["samples"])

    by_stall: dict[str, list[dict[str, object]]] = {}
    for short_name in STALL_METRICS:
        rows = [row for row in hotspots if row["stalls"].get(short_name, 0)]
        rows.sort(key=lambda row: -row["stalls"][short_name])
        by_stall[short_name] = rows[:20]

    payload = {
        "kernel": action.name(),
        "sample_total": sample_total,
        "stall_totals": {
            name: {
                "samples": value,
                "pct_of_all_samples": 100.0 * value / sample_total if sample_total else 0.0,
            }
            for name, value in sorted(totals.items(), key=lambda item: -item[1])
        },
        "source_mapping_available": any(row["source"] is not None for row in hotspots),
        "sass_unique_pc_count": len(sass),
        "sass_opcode_counts": dict(opcodes.most_common()),
        "top_hotspots": hotspots[:50],
        "top_by_stall": by_stall,
    }
    args.json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    lines = [
        f"Kernel: {payload['kernel']}",
        f"All samples: {sample_total}",
        f"Source mapping available: {payload['source_mapping_available']}",
        "",
        "Stall totals:",
    ]
    for name, row in payload["stall_totals"].items():
        lines.append(f"  {name:24s} {row['samples']:8d}  {row['pct_of_all_samples']:7.3f}%")
    lines.extend(("", "Top PCs by all stall samples:"))
    for row in hotspots[:30]:
        breakdown = ", ".join(f"{key}={value}" for key, value in row["stalls"].items())
        lines.append(
            f"  {row['pc']} {row['samples']:6d} ({row['pct_of_all_samples']:6.2f}%) "
            f"{row['sass']} [{breakdown}]"
        )
    lines.extend(("", "Actual SASS opcode counts (one entry per unique PC):"))
    for opcode, count in opcodes.most_common():
        lines.append(f"  {opcode:20s} {count:6d}")
    args.text.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
