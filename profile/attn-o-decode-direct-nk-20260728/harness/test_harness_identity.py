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
for search_path in (HERE, REPO_ROOT):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from audit_harness_identity import (
    RESULTS,
    STALE_SCHEMAS,
    _kernel_contract,
    _result_contract,
    _runtime_contract,
    _scan_retired_artifacts,
    _source_contract,
    audit_bundle,
)

from serving_native.audit_result import audit_document


class HarnessIdentityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = (
            REPO_ROOT
            / "profile/attn-o-decode-direct-nk-20260728/evidence"
            / "gpu-bundle-20260728-v6"
        )
        cls.legacy_bundle = (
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

    def test_v3_pre_callable_owned_design_is_not_promotable(self) -> None:
        audit = audit_bundle(self.legacy_bundle)
        self.assertFalse(audit["valid"])
        self.assertTrue(
            any(error.startswith("source:") for error in audit["errors"]),
            audit["errors"],
        )

    def test_historical_v6_documents_pass_inherited_v2_schema(self) -> None:
        for name, (filename, _workload, _boundary, _mode) in RESULTS.items():
            with self.subTest(result=name):
                document = json.loads((self.bundle / filename).read_text())
                # v6 is retained as historical schema-v2 evidence; its
                # artifacts are Git-bound by audit_bundle rather than compared
                # with the now-hardened working-tree files.
                audit = audit_document(document, verify_files=False)
                self.assertTrue(audit["valid"], audit["errors"])
                self.assertEqual(
                    audit["performance_gate_passed"],
                    document["aggregate"]["performance_gate_passed"],
                )

    def test_v6_pre_exact_dispatch_contract_is_not_promotable(self) -> None:
        audit = audit_bundle(self.bundle)
        self.assertFalse(audit["valid"])
        self.assertTrue(
            any(
                "runner contract" in error
                or "compiled_nk_cache_identity" in error
                for error in audit["errors"]
            ),
            audit["errors"],
        )

    def test_retired_custom_schema_cannot_be_promoted_by_v2_auditor(self) -> None:
        for schema in STALE_SCHEMAS:
            with self.subTest(schema=schema):
                diagnostic = {
                    "schema": schema,
                    "pass": True,
                    "series": [],
                }
                audit = audit_document(diagnostic, verify_files=False)
                self.assertFalse(audit["valid"])
                self.assertFalse(audit["performance_gate_passed"])
                self.assertIn("schema_version must be 2", audit["errors"])
                self.assertIn(
                    "result_kind must be serving_native_v2",
                    audit["errors"],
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
            '"candidate_runner_is_exact_dispatch"',
            '"runner_callables_distinct"',
            '"sm100"',
            '"packed_ue8m0"',
            '"compiled_dims_supported"',
            '"candidate_callable_cached_layer"',
            '"candidate_callable_has_no_reference_api"',
            "w8a8_block_fp8_matmul_deepgemm_compiled_nk",
            '"compiled_nk_launch_identity"',
            '"internal_stock_fallback_count"',
            '"compiled_nk_cache_identity"',
            'inputs["x_bf16"]',
        ):
            self.assertIn(required, runtime_audit)
        self.assertFalse(
            list((HERE / "__pycache__").glob("validation_driver*.pyc"))
        )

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
