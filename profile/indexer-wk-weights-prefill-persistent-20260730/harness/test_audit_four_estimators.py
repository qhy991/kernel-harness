"""GPU-free checks for the Task 13 four-estimator auditor."""

from __future__ import annotations

import copy
import unittest

from audit_four_estimators import audit_series


def _series(reference: float, candidate: float) -> dict:
    samples = []
    for pair_index in range(6):
        order = "AB" if pair_index % 2 == 0 else "BA"
        implementations = (
            ("reference", "candidate")
            if order == "AB"
            else ("candidate", "reference")
        )
        for position, implementation in enumerate(implementations):
            samples.append(
                {
                    "pair_index": pair_index,
                    "position": position,
                    "order": order,
                    "implementation": implementation,
                    "latency_ms": (
                        reference
                        if implementation == "reference"
                        else candidate
                    ),
                }
            )
    return {
        "series_id": "fixture:series-01",
        "series_index": 0,
        "start_order": "AB",
        "raw_ordered_samples": samples,
    }


class FourEstimatorTest(unittest.TestCase):
    def test_all_estimators_pass(self) -> None:
        report = audit_series(_series(1.04, 1.0), 1.03)
        self.assertTrue(report["series_passes_all_estimators"])
        self.assertEqual(report["sample_pairs"], 6)
        self.assertEqual(report["ab_pairs"], 3)
        self.assertEqual(report["ba_pairs"], 3)
        for value in report["estimators"].values():
            self.assertAlmostEqual(value, 1.04)

    def test_one_order_regression_fails(self) -> None:
        fixture = _series(1.04, 1.0)
        for sample in fixture["raw_ordered_samples"]:
            if sample["order"] == "BA" and sample["implementation"] == "candidate":
                sample["latency_ms"] = 1.05
        report = audit_series(fixture, 1.03)
        self.assertFalse(report["series_passes_all_estimators"])
        self.assertLess(report["estimators"]["ba_paired_ratio_median"], 1.0)

    def test_duplicate_pair_arm_is_rejected(self) -> None:
        fixture = _series(1.04, 1.0)
        malformed = copy.deepcopy(fixture)
        malformed["raw_ordered_samples"][1]["implementation"] = "reference"
        with self.assertRaisesRegex(ValueError, "malformed alternating pair"):
            audit_series(malformed, 1.03)


if __name__ == "__main__":
    unittest.main()
