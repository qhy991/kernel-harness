#!/usr/bin/env python3
"""Recompute min/max of every estimator across all series per lane, for the
provider-pair evidence JSONs, in the min-max form the reports quote. Reads the
stored per-series estimator summaries (which measure_provider_pair itself derived
from the raw ordered pairs)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize(path: Path) -> dict[str, object]:
    data = json.loads(path.read_text())
    out: dict[str, object] = {
        "a": data.get("a"),
        "b": data.get("b"),
        "m": data.get("m"),
        "is_null_control": data.get("is_null_control"),
        "lanes": {},
    }
    for lane, details in data.get("lanes", {}).items():
        vals = []
        for series in details["series"]:
            vals.extend(series["summary"]["estimators"].values())
        out["lanes"][lane] = {
            "min": min(vals),
            "max": max(vals),
            "n_estimators": len(vals),
            "all_ge_1_03": all(v >= 1.03 for v in vals),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("reports", nargs="+", type=Path)
    args = ap.parse_args()
    results = {str(p.name): summarize(p) for p in args.reports}
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
