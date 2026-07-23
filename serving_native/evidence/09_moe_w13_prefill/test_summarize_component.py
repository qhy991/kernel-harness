#!/usr/bin/env python3
"""CPU-only regression tests for the paired W13 evidence validator."""

from __future__ import annotations

import copy
import importlib.util
import json
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
MODULE_PATH = HERE / "summarize_component.py"
SPEC = importlib.util.spec_from_file_location(
    "goal09_summarize_component", MODULE_PATH
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot import {MODULE_PATH}")
VALIDATOR = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = VALIDATOR
SPEC.loader.exec_module(VALIDATOR)


def _summary(samples: list[float]) -> dict[str, Any]:
    ordered = sorted(samples)
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "p95_ms": ordered[8],
        "samples_ms": samples,
    }


class _Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.rows = tuple(
            VALIDATOR.RowSpec(
                label=spec.label,
                path=root / spec.path.parent.name / spec.path.name,
                candidate_path=spec.candidate_path,
                source_paths=spec.source_paths,
                metadata=copy.deepcopy(spec.metadata),
                preflight=copy.deepcopy(spec.preflight),
            )
            for spec in VALIDATOR.ROWS
        )
        self.results: list[dict[str, Any]] = []
        for index, spec in enumerate(self.rows):
            spec.path.parent.mkdir(parents=True, exist_ok=True)
            self.results.append(self.make_result(spec, index))
            self.write(index)

    @staticmethod
    def make_result(spec: Any, index: int) -> dict[str, Any]:
        reference_samples = [
            1.0 + index / 10.0 + sample / 1000.0 for sample in range(10)
        ]
        candidate_samples = [
            value / (1.01 + index / 1000.0) for value in reference_samples
        ]
        ratios = [
            reference / candidate
            for reference, candidate in zip(reference_samples, candidate_samples)
        ]
        ordered_ratios = sorted(ratios)
        expected_workload = VALIDATOR._expected_workload()
        manifest = VALIDATOR._expected_source_manifest(spec)
        candidate_path = str(spec.candidate_path)
        return {
            "schema_version": 1,
            "workload": expected_workload,
            "reference": _summary(reference_samples),
            "reference_policy": "SGLANG_GLM52_OPT=0 production path",
            "correctness": copy.deepcopy(VALIDATOR.EXPECTED_CORRECTNESS),
            "runtime_config": {
                "current_stream": 0,
                "deep_gemm": copy.deepcopy(
                    VALIDATOR.EXPECTED_DEEP_GEMM_CONFIG
                ),
            },
            "input_abi": VALIDATOR._expected_input_abi(expected_workload),
            "environment": copy.deepcopy(VALIDATOR.EXPECTED_ENVIRONMENT),
            "execution_mode": "eager_cuda_event",
            "timing_contract": (
                "interleaved paired A/B; maximum CUDA-event latency across ranks"
            ),
            "candidate": {
                **_summary(candidate_samples),
                "path": candidate_path,
                "sha256": manifest[candidate_path],
                "source_sha256": manifest,
                "metadata": copy.deepcopy(spec.metadata),
                "preflight": copy.deepcopy(spec.preflight),
                "speedup": statistics.median(ratios),
                "passes_3pct_median_gate": statistics.median(ratios) >= 1.03,
                "paired_p10_speedup": ordered_ratios[1],
                "paired_p90_speedup": ordered_ratios[8],
                "paired_speedups": ratios,
            },
        }

    def write(self, index: int) -> None:
        self.rows[index].path.write_text(
            json.dumps(self.results[index], indent=2, sort_keys=True) + "\n"
        )

    def summarize(self) -> list[str]:
        return VALIDATOR.summarize(self.rows, link_root=self.root)


class SummarizeComponentTest(unittest.TestCase):
    def make_fixture(self) -> tuple[tempfile.TemporaryDirectory[str], _Fixture]:
        temporary = tempfile.TemporaryDirectory()
        return temporary, _Fixture(Path(temporary.name))

    def test_valid_campaign_renders_all_seven_rows(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        self.assertEqual(len(fixture.summarize()), 7)

    def test_rejects_copied_identity_trial(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        fixture.results[1] = copy.deepcopy(fixture.results[0])
        fixture.write(1)
        with self.assertRaisesRegex(AssertionError, "duplicates/copies"):
            fixture.summarize()

    def test_rejects_variant_under_wrong_filename(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        fixture.results[4] = copy.deepcopy(fixture.results[3])
        fixture.write(4)
        with self.assertRaisesRegex(AssertionError, "candidate.path mismatch"):
            fixture.summarize()

    def test_rejects_missing_transitive_source(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        fixture.results[3]["candidate"]["source_sha256"].pop(
            str(VALIDATOR.PSUM_SHARED)
        )
        fixture.write(3)
        with self.assertRaisesRegex(
            AssertionError, "candidate.source_sha256 mismatch"
        ):
            fixture.summarize()

    def test_rejects_metadata_and_preflight_drift(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        fixture.results[3]["candidate"]["metadata"]["compiled_dims"] = "mnk"
        fixture.results[3]["candidate"]["preflight"][
            "expected_m_for_psum_layout"
        ] = None
        fixture.write(3)
        with self.assertRaisesRegex(AssertionError, "candidate.metadata mismatch"):
            fixture.summarize()

    def test_rejects_workload_runtime_and_source_identity_drift(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        fixture.results[3]["workload"]["params"]["fixture_sha256"] = "0" * 64
        fixture.results[3]["runtime_config"]["deep_gemm"]["num_sms"] = 146
        fixture.results[3]["environment"]["sglang_root"] = "/wrong/sglang"
        fixture.write(3)
        with self.assertRaisesRegex(AssertionError, "workload mismatch"):
            fixture.summarize()

    def test_rejects_forged_summary(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        fixture.results[3]["candidate"]["median_ms"] *= 2
        fixture.write(3)
        with self.assertRaisesRegex(AssertionError, "candidate.median_ms"):
            fixture.summarize()


if __name__ == "__main__":
    unittest.main()
