#!/usr/bin/env python3
"""Audit every Task 04 serving-native schema-v2 timing result."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KH_ROOT = HERE.parents[2]
AUDITOR = KH_ROOT / "serving_native/audit_result.py"
SUPERSEDED = {
    (
        "a0_leaf_identity_20260729a/"
        "linear_attn_q_b_prefill_m4096_eager_identity.json"
    ): (
        "Captured before the Task 04 canonical workload and evidence "
        "artifacts reached their final source state. It is retained but "
        "inadmissible; a0_boundaries_20260729/leaf_eager_identity.json "
        "is the valid replacement."
    ),
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    results = []
    for path in sorted(root.rglob("*.json")):
        try:
            document = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if document.get("schema_version") != 2:
            continue
        completed = subprocess.run(
            [
                sys.executable,
                str(AUDITOR),
                "--json",
                str(path),
            ],
            cwd=KH_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        try:
            audit = json.loads(completed.stdout)
        except json.JSONDecodeError:
            audit = {
                "valid": False,
                "errors": [
                    "auditor did not emit JSON",
                    completed.stdout,
                    completed.stderr,
                ],
            }
        relative_path = str(path.relative_to(root))
        superseded_reason = SUPERSEDED.get(relative_path)
        results.append(
            {
                "path": str(path),
                "relative_path": relative_path,
                "sha256": _sha256(path),
                "auditor_exit_code": completed.returncode,
                "audit": audit,
                "citable": superseded_reason is None,
                "superseded_reason": superseded_reason,
            }
        )

    citable = [result for result in results if result["citable"]]
    superseded = [result for result in results if not result["citable"]]
    passed = bool(
        citable
        and all(
            result["auditor_exit_code"] == 0
            and result["audit"].get("valid") is True
            for result in citable
        )
        and {result["relative_path"] for result in superseded}
        == set(SUPERSEDED)
    )
    output = {
        "schema": "task04_all_serving_results_audit_v1",
        "passed": passed,
        "result_count": len(results),
        "citable_result_count": len(citable),
        "superseded_result_count": len(superseded),
        "valid_count": sum(
            result["audit"].get("valid") is True for result in results
        ),
        "performance_gate_pass_count": sum(
            result["audit"].get("performance_gate_passed") is True
            for result in results
        ),
        "results": results,
        "auditor": {
            "path": str(AUDITOR.resolve()),
            "sha256": _sha256(AUDITOR),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": passed,
                "result_count": len(results),
                "citable_result_count": len(citable),
                "superseded_result_count": len(superseded),
                "valid_count": output["valid_count"],
                "performance_gate_pass_count": output[
                    "performance_gate_pass_count"
                ],
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
