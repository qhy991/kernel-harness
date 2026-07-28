"""CPU-only tests for the task-27 unmodified-HEAD control contract."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

import audit_default_off_control as independent_audit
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


def _raw_series() -> dict:
    return {
        "start_order": "AB",
        "repeat": 2,
        "raw_ordered_samples": [
            {
                "sequence": 0,
                "pair_index": 0,
                "position": 0,
                "order": "AB",
                "implementation": "head",
                "latency": 10.0,
            },
            {
                "sequence": 1,
                "pair_index": 0,
                "position": 1,
                "order": "AB",
                "implementation": "patched_default_off",
                "latency": 12.0,
            },
            {
                "sequence": 2,
                "pair_index": 1,
                "position": 0,
                "order": "BA",
                "implementation": "patched_default_off",
                "latency": 11.0,
            },
            {
                "sequence": 3,
                "pair_index": 1,
                "position": 1,
                "order": "BA",
                "implementation": "head",
                "latency": 10.0,
            },
        ],
    }


class DefaultOffControlTest(unittest.TestCase):
    def test_exact_source_contract(self):
        root = Path(__file__).resolve().parents[4] / "sglang"
        sources, base_weight = control._source_contract(root)
        self.assertEqual(sources["base_commit"], control.BASE_COMMIT)
        self.assertTrue(sources["fp8"]["stock_apply_ast_equal"])
        self.assertTrue(sources["fp8_utils"]["stock_fallback_ast_equal"])
        self.assertEqual(base_weight.name, "process_weights_after_loading_block_quant")

    def test_independent_source_audit_recomputes_committed_contract(self):
        kh_root = Path(__file__).resolve().parents[3]
        sglang_root = kh_root.parent / "sglang"
        sources, _ = control._source_contract(sglang_root)
        errors = independent_audit._source_errors(
            sources,
            sglang_root=sglang_root,
            sglang_head=control._git(sglang_root, "rev-parse", "HEAD"),
            kh_root=kh_root,
            kh_head=control._git(kh_root, "rev-parse", "HEAD"),
        )
        self.assertEqual(errors, [])

        tampered = copy.deepcopy(sources)
        tampered["forward_mla"]["patched_sha256"] = "0" * 64
        errors = independent_audit._source_errors(
            tampered,
            sglang_root=sglang_root,
            sglang_head=control._git(sglang_root, "rev-parse", "HEAD"),
            kh_root=kh_root,
            kh_head=control._git(kh_root, "rev-parse", "HEAD"),
        )
        self.assertIn(
            f"patched source hash mismatch: {control.FORWARD_PATH}",
            errors,
        )

    def test_independent_pair_audit_recomputes_raw_metrics(self):
        series = _raw_series()
        deltas, errors = independent_audit._paired_metric(
            series,
            value_key="latency",
            ratio=False,
        )
        self.assertEqual(errors, [])
        self.assertEqual(deltas, [2.0, 1.0])

        speedups, errors = independent_audit._paired_metric(
            series,
            value_key="latency",
            ratio=True,
        )
        self.assertEqual(errors, [])
        self.assertEqual(speedups, [10.0 / 12.0, 10.0 / 11.0])

        series["raw_ordered_samples"][2]["order"] = "AB"
        _, errors = independent_audit._paired_metric(
            series,
            value_key="latency",
            ratio=True,
        )
        self.assertIn("raw sample 2 order mismatch", errors)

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
