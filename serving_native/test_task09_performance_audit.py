from __future__ import annotations

import copy
import unittest

from serving_native.task09_performance_audit import _audit_lane, _recompute


def _series(index: int, ratio: float = 1.0) -> dict:
    start = ("AB", "BA", "AB")[index]
    samples = []
    for pair_index in range(50):
        order = (
            start
            if pair_index % 2 == 0
            else ("BA" if start == "AB" else "AB")
        )
        values = (
            (("reference", "A", 1.0), ("candidate", "B", 1.0 / ratio))
            if order == "AB"
            else (("candidate", "B", 1.0 / ratio), ("reference", "A", 1.0))
        )
        for position, (implementation, label, latency) in enumerate(values):
            samples.append(
                {
                    "implementation": implementation,
                    "label": label,
                    "latency_ms": latency,
                    "order": order,
                    "pair_index": pair_index,
                    "position": position,
                    "sequence": len(samples),
                }
            )
    estimates = _recompute(samples)
    return {
        "series_index": index,
        "start_order": start,
        "repeat": 50,
        "warmup_pairs": 3,
        "raw_ordered_samples": samples,
        "performance_estimates": estimates,
        "passes_3pct_gate": ratio >= 1.03,
    }


def _lane(*, identity: bool, ratio: float) -> dict:
    series = [_series(index, ratio) for index in range(3)]
    promotes = ratio >= 1.03
    correctness = {"passed": True, "bitwise": True}
    return {
        "identity_control": identity,
        "execution_mode": "eager",
        "threshold": 1.03,
        "series_gate_contract": (
            "all_four_estimates_each_series_gte_1p03_v1"
        ),
        "series": series,
        "every_series_passes_3pct": promotes,
        "performance_gate_passed": promotes and not identity,
        "pre_timing_correctness": correctness,
        "post_timing_correctness": correctness,
        "lane": "synthetic",
    }


class Task09PerformanceAuditTest(unittest.TestCase):
    def test_candidate_and_identity_contracts(self) -> None:
        self.assertTrue(
            _audit_lane(
                _lane(identity=False, ratio=1.04),
                identity=False,
            )["performance_gate_passed"]
        )
        self.assertTrue(
            _audit_lane(
                _lane(identity=True, ratio=1.0),
                identity=True,
            )["all_series_identity_neutral"]
        )

    def test_tampered_raw_sample_is_rejected(self) -> None:
        lane = _lane(identity=False, ratio=1.04)
        tampered = copy.deepcopy(lane)
        for pair_index in range(30):
            pair = tampered["series"][0]["raw_ordered_samples"][
                2 * pair_index : 2 * pair_index + 2
            ]
            reference = next(
                sample
                for sample in pair
                if sample["implementation"] == "reference"
            )
            reference["latency_ms"] = 10.0
        with self.assertRaisesRegex(ValueError, "estimator mismatch"):
            _audit_lane(tampered, identity=False)

    def test_identity_outside_band_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "identity control escaped"):
            _audit_lane(
                _lane(identity=True, ratio=0.96),
                identity=True,
            )


if __name__ == "__main__":
    unittest.main()
