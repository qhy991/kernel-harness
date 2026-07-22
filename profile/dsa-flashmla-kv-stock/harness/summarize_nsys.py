#!/usr/bin/env python3
"""Summarize paired FlashMLA main/combine launches from nsys CSV export."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path


def _summary(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "min_us": min(values),
        "median_us": statistics.median(values),
        "p95_us": ordered[max(0, int(0.95 * len(ordered)) - 1)],
        "max_us": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.csv, newline="") as handle:
        rows = list(csv.DictReader(handle))
    kernel_rows = [
        row
        for row in rows
        if "flash_fwd_splitkv_mla_fp8_sparse_kernel" in row["Kernel Name"]
        or "flash_fwd_mla_combine_kernel" in row["Kernel Name"]
    ]
    if len(kernel_rows) % 2:
        raise RuntimeError(f"expected main/combine pairs, got {len(kernel_rows)} rows")

    pairs = []
    for index in range(0, len(kernel_rows), 2):
        main_row, combine_row = kernel_rows[index : index + 2]
        if "splitkv" not in main_row["Kernel Name"]:
            raise RuntimeError(f"row {index} is not a main kernel")
        if "combine" not in combine_row["Kernel Name"]:
            raise RuntimeError(f"row {index + 1} is not a combine kernel")
        main_start = int(main_row["Kernel Start (ns)"])
        main_end = main_start + int(main_row["Kernel Dur (ns)"])
        combine_start = int(combine_row["Kernel Start (ns)"])
        combine_end = combine_start + int(combine_row["Kernel Dur (ns)"])
        pairs.append(
            {
                "main_us": (main_end - main_start) / 1000,
                "combine_us": (combine_end - combine_start) / 1000,
                "overlap_us": max(
                    0, min(main_end, combine_end) - max(main_start, combine_start)
                )
                / 1000,
                "chain_us": (max(main_end, combine_end) - min(main_start, combine_start))
                / 1000,
                "combine_start_after_main_us": (combine_start - main_start) / 1000,
                "combine_tail_after_main_us": (combine_end - main_end) / 1000,
                "main_api_us": int(main_row["API Dur (ns)"]) / 1000,
                "combine_api_us": int(combine_row["API Dur (ns)"]) / 1000,
            }
        )

    steady = pairs[1:] if len(pairs) > 1 else pairs
    result = {
        "pair_count": len(pairs),
        "first_pair": pairs[0],
        "steady_pair_count": len(steady),
        "steady": {
            key: _summary([pair[key] for pair in steady]) for key in steady[0]
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
