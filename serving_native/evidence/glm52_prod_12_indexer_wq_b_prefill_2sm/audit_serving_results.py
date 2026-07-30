#!/usr/bin/env python3
"""Audit every Task 12 serving result and classify superseded probes."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = HERE / "raw"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serving_native.audit_result import audit_path

PROMOTIONAL_OR_IDENTITY = (
    "a0_dynamic_leaf_fair.json",
    "a1_nk_leaf.json",
    "a1_mnk_leaf.json",
    "b1_direct128_leaf.json",
    "b1_direct256_leaf.json",
    "b1_swapab128_leaf.json",
    "a0_leaf_identity.json",
    "a0_apply_identity.json",
    "a0_compute_q_identity.json",
    "a0_prepare_identity.json",
)

REJECTED_DIAGNOSTICS = {
    "a0_dynamic_leaf.json": (
        "private-output/ownership-mismatched wrapper; its candidate source was "
        "superseded and the full file audit now correctly fails"
    ),
    "a0_dynamic_leaf_ownership_matched.json": (
        "output ownership was matched, but the wrapper still bypassed the exact "
        "custom-op/production preparation boundary; source was superseded"
    ),
    "a0_dynamic_leaf_custom_op.json": (
        "the custom-op probe passed the schema gate, but omitted its shared "
        "implementation module from provenance and predated the final exact "
        "prepare_block_fp8_matmul_inputs wrapper; it is non-promotional"
    ),
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path: Path) -> dict[str, Any]:
    report = audit_path(path)
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "audit": report,
    }


def main() -> int:
    accepted = {}
    for name in PROMOTIONAL_OR_IDENTITY:
        item = record(RAW / name)
        if not item["audit"]["valid"]:
            raise RuntimeError(f"{name}: full file audit failed: {item['audit']}")
        accepted[name] = item

    rejected = {}
    for name, reason in REJECTED_DIAGNOSTICS.items():
        item = record(RAW / name)
        item["manual_disposition"] = "rejected_diagnostic"
        item["reason"] = reason
        rejected[name] = item

    # The final DeepGEMM results must bind the shared implementation whose
    # omission made the early custom-op probe ambiguous.
    common_name = "indexer_wq_b_prefill_deepgemm_common.py"
    for name in ("a0_dynamic_leaf_fair.json", "a1_nk_leaf.json", "a1_mnk_leaf.json"):
        document = json.loads((RAW / name).read_text())
        if not any(
            Path(item["path"]).name == common_name
            for item in document["provenance"]["artifacts"]
        ):
            raise RuntimeError(f"{name}: shared DeepGEMM implementation not bound")

    output = {
        "schema": "glm52-task12-serving-result-audit-v1",
        "passed": True,
        "full_file_audits_valid": len(accepted),
        "performance_wins": [
            name
            for name, item in accepted.items()
            if item["audit"]["performance_gate_passed"]
        ],
        "accepted_results": accepted,
        "rejected_diagnostics": rejected,
        "decision": (
            "All ten retained result documents pass full schema/hash/file "
            "audits; none of the six non-identity candidates passes performance."
        ),
    }
    path = RAW / "serving_result_audit.json"
    path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "passed": True,
                "retained": len(accepted),
                "rejected_diagnostics": len(rejected),
                "performance_wins": output["performance_wins"],
                "output": str(path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
