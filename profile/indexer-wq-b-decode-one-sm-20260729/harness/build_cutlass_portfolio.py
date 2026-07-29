#!/usr/bin/env python3
"""Build the four plan-bounded Task-10 CUTLASS feasibility points."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


MANDATORY_VARIANTS = (
    "m16_128x16",
    "m16_256x16",
    "m32_128x32",
    "m32_256x32",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutlass-root", type=Path, required=True)
    parser.add_argument("--build-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    args = parser.parse_args()

    here = Path(__file__).resolve()
    candidate_dir = here.parents[1] / "candidates" / "cutlass_packed"
    builder = candidate_dir / "build_variant.py"
    artifact_root = args.artifact_root.expanduser().resolve()
    logs = artifact_root / "logs"
    manifests = artifact_root / "manifests"
    logs.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)

    rows = []
    for variant in MANDATORY_VARIANTS:
        log_path = logs / f"{variant}.build.log"
        manifest_path = manifests / f"{variant}.json"
        command = [
            sys.executable,
            str(builder),
            "--variant",
            variant,
            "--cutlass-root",
            str(args.cutlass_root.expanduser().resolve()),
            "--build-root",
            str(args.build_root.expanduser().resolve()),
            "--manifest",
            str(manifest_path),
        ]
        with log_path.open("wb") as output:
            completed = subprocess.run(
                command,
                stdout=output,
                stderr=subprocess.STDOUT,
                check=False,
            )
        row = {
            "variant": variant,
            "command": command,
            "exit_code": completed.returncode,
            "status": "FEASIBLE" if completed.returncode == 0 else "INFEASIBLE",
            "log": str(log_path),
            "log_sha256": sha256(log_path),
            "manifest": str(manifest_path) if manifest_path.exists() else None,
            "manifest_sha256": (
                sha256(manifest_path) if manifest_path.exists() else None
            ),
        }
        rows.append(row)

    report = {
        "schema": "glm52-task10-cutlass-portfolio-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mandatory_variants": list(MANDATORY_VARIANTS),
        "bounded": True,
        "rows": rows,
    }
    summary_path = artifact_root / "portfolio.json"
    summary_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    # Individual infeasibility is expected evidence; the portfolio driver
    # succeeds after recording every prescribed point.
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
