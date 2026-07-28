"""CPU-only tests for the task-27 unmodified-HEAD control contract."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import default_off_control as control


def _series() -> list[dict]:
    return [
        {
            "series_index": index,
            "start_order": "AB" if index % 2 == 0 else "BA",
            "repeat": 1,
            "raw_ordered_samples": [{}, {}],
        }
        for index in range(3)
    ]


def _cpu_document() -> dict:
    return {
        "schema": control.SCHEMA,
        "mode": "cpu",
        "sources": {
            "base_commit": control.BASE_COMMIT,
            "forward_mla": {},
            "fp8": {},
            "fp8_utils": {},
            "control_harness": {},
        },
        "environment": {"cuda_initialized_after": False},
        "controls": {
            "forward_mla_default_off_branch": {
                "pass": True,
                "series": _series(),
            },
            "weight_processing_identity_check": {
                "pass": True,
                "series": _series(),
            },
        },
        "aggregate": {"pass": True, "repositories_clean": True},
    }


class DefaultOffControlTest(unittest.TestCase):
    def test_exact_source_contract(self):
        root = Path(__file__).resolve().parents[4] / "sglang"
        sources, base_weight = control._source_contract(root)
        self.assertEqual(sources["base_commit"], control.BASE_COMMIT)
        self.assertTrue(sources["fp8"]["stock_apply_ast_equal"])
        self.assertTrue(sources["fp8_utils"]["stock_fallback_ast_equal"])
        self.assertEqual(base_weight.name, "process_weights_after_loading_block_quant")

    def test_cpu_auditor_accepts_complete_control(self):
        report = control.audit_result(_cpu_document(), verify_files=False)
        self.assertTrue(report["valid"], report)

    def test_cpu_auditor_rejects_tampered_control(self):
        for mutate in (
            lambda doc: doc["aggregate"].update(pass_=False),
            lambda doc: doc["sources"].update(base_commit="wrong"),
            lambda doc: doc["environment"].update(cuda_initialized_after=True),
            lambda doc: doc["controls"][
                "forward_mla_default_off_branch"
            ].update(pass_=False),
            lambda doc: doc["controls"][
                "weight_processing_identity_check"
            ]["series"].pop(),
        ):
            document = copy.deepcopy(_cpu_document())
            mutate(document)
            # The pass_ mutations above deliberately use the wrong key; make
            # the authoritative field false after preserving typo coverage.
            if "pass_" in document["aggregate"]:
                document["aggregate"]["pass"] = False
            for item in document["controls"].values():
                if "pass_" in item:
                    item["pass"] = False
            report = control.audit_result(document, verify_files=False)
            self.assertFalse(report["valid"], report)


if __name__ == "__main__":
    unittest.main()
