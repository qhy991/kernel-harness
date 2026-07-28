#!/usr/bin/env python3
"""Write the immutable file/run mapping for one task-27 evidence bundle."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from analyze_bundle import (
    EXPECTED_RESULTS,
    MANIFEST_SCHEMA,
    REQUIRED_EVIDENCE_FILES,
    _artifact,
    _sha256,
)


def build_manifest(bundle: Path) -> dict:
    route = json.loads((bundle / "runtime_contract.json").read_text())
    files = {}
    for relative in sorted(REQUIRED_EVIDENCE_FILES):
        path = bundle / relative
        if not path.is_file():
            raise FileNotFoundError(f"required bundle file is missing: {relative}")
        files[relative] = {
            "sha256": _sha256(path),
            "size_bytes": path.stat().st_size,
        }

    raw_results = {
        path.name
        for path in bundle.glob("*.json")
        if path.name.startswith(("leaf_", "apply_"))
    }
    expected_raw = {spec["filename"] for spec in EXPECTED_RESULTS.values()}
    if raw_results != expected_raw:
        raise RuntimeError(
            f"raw-result set mismatch: expected {sorted(expected_raw)}, "
            f"observed {sorted(raw_results)}"
        )
    audit_files = {path.name for path in (bundle / "audits").glob("*.json")}
    if audit_files != {f"{name}.json" for name in EXPECTED_RESULTS}:
        raise RuntimeError("audit-file set does not match the exact eight results")

    results = {}
    for name, spec in EXPECTED_RESULTS.items():
        result = json.loads((bundle / spec["filename"]).read_text())
        candidate = _artifact(result, "candidate")
        results[name] = {
            "result": spec["filename"],
            "audit": f"audits/{name}.json",
            "run_id": result["run"]["run_id"],
            "workload": spec["workload"],
            "execution_mode": spec["execution_mode"],
            "candidate_path": str(Path(candidate["path"]).resolve()),
            "candidate_sha256": candidate["sha256"],
        }

    return {
        "schema": MANIFEST_SCHEMA,
        "generated_utc": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "bundle": str(bundle),
        "pid": os.getpid(),
        "files": files,
        "results": results,
        "repositories": route["repositories"],
        "device": {
            "uuid": route["device"]["uuid"],
            "cuda_visible_devices": route["environment"]["CUDA_VISIBLE_DEVICES"],
        },
        "scheduler_lock": route["scheduler_lock"],
        "provenance": route["provenance"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    output = (
        args.output.resolve()
        if args.output is not None
        else bundle / "manifest.json"
    )
    manifest = build_manifest(bundle)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output)
    print(json.dumps({"manifest": str(output), "results": len(manifest["results"])}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
