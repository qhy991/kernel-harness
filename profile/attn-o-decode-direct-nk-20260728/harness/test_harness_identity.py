#!/usr/bin/env python3
"""CPU-only regression tests for task-27 harness identity."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from audit_harness_identity import (
    STALE_SCHEMAS,
    _kernel_contract,
    _result_contract,
    _runtime_contract,
    _scan_retired_artifacts,
    _source_contract,
    audit_bundle,
)


class HarnessIdentityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = (
            REPO_ROOT
            / "profile/attn-o-decode-direct-nk-20260728/evidence"
            / "gpu-bundle-20260728-v3"
        )
        cls.apply_eager = json.loads(
            (cls.bundle / "apply_m16_eager.json").read_text()
        )
        cls.runtime = json.loads(
            (cls.bundle / "runtime_contract.json").read_text()
        )

    def test_current_source_has_distinct_setup_and_private_context(self) -> None:
        runner = (REPO_ROOT / "serving_native/runner.py").read_text()
        candidate = (HERE / "compiled_nk_apply_candidate.py").read_text()
        audit = _source_contract(runner, candidate)
        self.assertTrue(audit["valid"], audit["errors"])

    def test_accepted_v3_is_canonical_and_not_stock_vs_stock(self) -> None:
        audit = audit_bundle(self.bundle)
        self.assertTrue(audit["valid"], audit["errors"])
        # Its Git-bound source creates two methods; runtime and profiler
        # evidence independently prove distinct runner and launch paths.
        for m in ("16", "32"):
            self.assertEqual(
                audit["runtime_contract"]["buckets"][m]["identity_detail"],
                "compact-v2 corroborated by Git source and kernel identity",
            )
        kernel_audit = audit["results"]["apply_m16_eager"]["kernel_identity"]
        self.assertNotEqual(
            kernel_audit["reference_gemms"],
            kernel_audit["candidate_gemms"],
        )

    def test_retired_custom_runtime_schema_is_rejected(self) -> None:
        for schema in STALE_SCHEMAS:
            document = copy.deepcopy(self.runtime)
            document["schema"] = schema
            audit = _runtime_contract(document)
            self.assertFalse(audit["valid"])
            self.assertTrue(
                any("retired" in error for error in audit["errors"]),
                audit["errors"],
            )

    def test_retired_driver_command_is_rejected(self) -> None:
        document = copy.deepcopy(self.apply_eager)
        document["run"]["command"][1] = str(HERE / "validation_driver.py")
        audit = _result_contract(
            document,
            "linear_attn_o_apply_decode_m16",
            "apply",
            "eager",
        )
        self.assertFalse(audit["valid"])
        self.assertTrue(
            any("retired harness token" in error for error in audit["errors"]),
            audit["errors"],
        )

    def test_stock_versus_stock_kernel_identity_is_rejected(self) -> None:
        document = copy.deepcopy(self.apply_eager)
        reference = document["execution"]["kernel_profiles"]["reference"]
        document["execution"]["kernel_profiles"]["candidate"] = copy.deepcopy(
            reference
        )
        audit = _kernel_contract(document, "apply")
        self.assertFalse(audit["valid"])
        self.assertTrue(
            any("stock-identical" in error for error in audit["errors"]),
            audit["errors"],
        )

    def test_removed_route_helper_in_source_is_rejected(self) -> None:
        runner = (REPO_ROOT / "serving_native/runner.py").read_text()
        candidate = (HERE / "compiled_nk_apply_candidate.py").read_text()
        candidate += "\n_should_use_glm52_attn_o_decode_direct_nk = None\n"
        audit = _source_contract(runner, candidate)
        self.assertFalse(audit["valid"])
        self.assertTrue(
            any("retired token" in error for error in audit["errors"]),
            audit["errors"],
        )

    def test_runtime_audit_asserts_exact_runner_and_compiled_leaf(self) -> None:
        runtime_audit = (HERE / "runtime_contract_audit.py").read_text()
        self.assertFalse((HERE / "validation_driver.py").exists())
        self.assertFalse((HERE / "route_and_fallback_audit.py").exists())
        self.assertNotIn(
            "_should_use_glm52_attn_o_decode_direct_nk",
            runtime_audit,
        )
        for required in (
            '"methods_distinct"',
            '"stock_runner_is_exact_stock"',
            '"candidate_runner_is_private"',
            '"runner_callables_distinct"',
            "w8a8_block_fp8_matmul_deepgemm_compiled_nk",
            '"compiled_nk_launch_identity"',
        ):
            self.assertIn(required, runtime_audit)

    def test_task_cache_contains_no_retired_driver_artifact(self) -> None:
        cache = Path(
            "/home/qinhaiyan/glm52-v2-goal-runs/cache/"
            "27-attn_o_decode_direct_nk"
        )
        audit = _scan_retired_artifacts(cache)
        self.assertTrue(
            audit["all_retired_artifacts_rejected"],
            audit["retired_artifacts"],
        )
        self.assertFalse(STALE_SCHEMAS.intersection(audit["schemas"]))


if __name__ == "__main__":
    unittest.main()
