#!/usr/bin/env python3
"""CPU-only regression tests for the EP4 evidence validator."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
MODULE_PATH = HERE / "summarize_ep4.py"
SPEC = importlib.util.spec_from_file_location("goal08_summarize_ep4", MODULE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"cannot import {MODULE_PATH}")
VALIDATOR = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = VALIDATOR
SPEC.loader.exec_module(VALIDATOR)


def _summary(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "p95_ms": ordered[min(len(ordered) - 1, max(0, int(0.95 * len(ordered)) - 1))],
    }


class _Fixture:
    def __init__(self, root: Path) -> None:
        self.evidence = root / "evidence"
        self.ep4 = self.evidence / "ep4"
        self.ep4.mkdir(parents=True)
        self.sglang_root = root / "sglang"
        self.overlay = self.sglang_root / "build" / "deepep-overlay-goal08"
        deep_ep_init = self.overlay / "deep_ep" / "__init__.py"
        deep_ep_init.parent.mkdir(parents=True)
        deep_ep_init.write_text("# synthetic CPU-only import identity fixture\n")
        self.import_identity = str(deep_ep_init.resolve())
        (self.evidence / "ep4_deepep_import_identity.txt").write_text(
            self.import_identity + "\n"
        )
        self.gpu_lines = [
            f"{index}, GPU-00000000-0000-0000-0000-{index:012x}, "
            "NVIDIA B200, 1515 MHz, 1593 MHz, P0"
            for index in range(4)
        ]
        self.write_gpu_capture()
        self.results: dict[tuple[str, int], dict[str, Any]] = {}
        for workload_index, workload in enumerate(VALIDATOR.WORKLOADS):
            for trial in VALIDATOR.TRIALS:
                data = self.make_result(workload, workload_index * 100 + trial)
                self.results[(workload, trial)] = data
                self.write_result(workload, trial)
        self.write_log()

    def write_gpu_capture(self) -> None:
        (self.evidence / "ep4_gpu_identity.txt").write_text(
            "\n".join(self.gpu_lines) + "\n"
        )

    def make_result(self, workload: str, discriminator: int) -> dict[str, Any]:
        reference_samples = [10.0 + discriminator / 100.0 + index / 1000.0 for index in range(10)]
        candidate_samples = [value * (0.99 + discriminator / 100000.0) for value in reference_samples]
        ratios = [ref / cand for ref, cand in zip(reference_samples, candidate_samples)]
        ordered_ratios = sorted(ratios)
        candidate_path = VALIDATOR.REFERENCE_CANDIDATE.resolve()
        candidate_sha = hashlib.sha256(candidate_path.read_bytes()).hexdigest()
        input_abi = {
            "x_bf16": self.tensor([8192, 6144], [6144, 1], "torch.bfloat16"),
            "topk_idx": self.tensor([8192, 8], [8, 1], "torch.int64"),
            "topk_weights": self.tensor([8192, 8], [8, 1], "torch.float32"),
        }
        if workload == "ep4_deepep_normal_combine_prefill":
            input_abi["combine_x"] = self.tensor(
                [32768 + discriminator, 6144], [6144, 1], "torch.bfloat16"
            )
        return {
            "schema_version": 1,
            "workload": VALIDATOR.as_dict(VALIDATOR.get_workload(workload)),
            "reference": {**_summary(reference_samples), "samples_ms": reference_samples},
            "reference_policy": "SGLANG_GLM52_OPT=0 production path",
            "correctness": {
                "status": "passed",
                "comparison_scope": "complete observed result",
                "checked_before_timing": True,
            },
            "runtime_config": {"deep_gemm": None, "current_stream": 0},
            "input_abi": input_abi,
            "environment": {
                "torch": "2.9.1+cu130",
                "torch_cuda": "13.0",
                "gpu_name": "NVIDIA B200",
                "compute_capability": [10, 0],
                "multiprocessor_count": 148,
                "total_memory_bytes": 192000000000,
                "sglang_root": str(self.sglang_root.resolve()),
                "deep_gemm_import": None,
            },
            "execution_mode": "eager_cuda_event",
            "timing_contract": "interleaved paired A/B; maximum CUDA-event latency across ranks",
            "candidate": {
                **_summary(candidate_samples),
                "path": str(candidate_path),
                "sha256": candidate_sha,
                "source_sha256": {str(candidate_path): candidate_sha},
                "metadata": None,
                "preflight": None,
                "samples_ms": candidate_samples,
                "speedup": statistics.median(ratios),
                "passes_3pct_median_gate": statistics.median(ratios) >= 1.03,
                "paired_p10_speedup": ordered_ratios[
                    min(len(ordered_ratios) - 1, int(0.1 * len(ordered_ratios)))
                ],
                "paired_p90_speedup": ordered_ratios[
                    min(
                        len(ordered_ratios) - 1,
                        max(0, int(0.9 * len(ordered_ratios)) - 1),
                    )
                ],
                "paired_speedups": ratios,
            },
        }

    @staticmethod
    def tensor(shape: list[int], stride: list[int], dtype: str) -> dict[str, Any]:
        return {
            "shape": shape,
            "stride": stride,
            "dtype": dtype,
            "device": "cuda:0",
            "is_contiguous": True,
        }

    def result_path(self, workload: str, trial: int) -> Path:
        return self.ep4 / f"{workload}_identity_pair_{trial}.json"

    def write_result(self, workload: str, trial: int) -> None:
        rendered = json.dumps(self.results[(workload, trial)], indent=2, sort_keys=True)
        self.result_path(workload, trial).write_text(rendered + "\n")

    def write_log(self, *, omit: tuple[str, int] | None = None) -> None:
        sections = ["synthetic EP4 campaign", self.import_identity, *self.gpu_lines]
        for workload in VALIDATOR.WORKLOADS:
            for trial in VALIDATOR.TRIALS:
                if (workload, trial) == omit:
                    continue
                sections.append(
                    json.dumps(self.results[(workload, trial)], indent=2, sort_keys=True)
                )
        (self.evidence / "ep4_campaign.log").write_text("\n".join(sections) + "\n")

    def summarize(self) -> list[str]:
        return VALIDATOR.summarize(
            evidence_dir=self.evidence,
            candidate_path=VALIDATOR.REFERENCE_CANDIDATE,
            sglang_root=self.sglang_root,
            deepep_overlay=self.overlay,
        )


class SummarizeEp4Test(unittest.TestCase):
    def make_fixture(self) -> tuple[tempfile.TemporaryDirectory[str], _Fixture]:
        temporary = tempfile.TemporaryDirectory()
        return temporary, _Fixture(Path(temporary.name))

    def test_valid_campaign_renders_six_rows(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        rows = fixture.summarize()
        self.assertEqual(len(rows), 6)
        self.assertTrue(all("EP4 diagnostic" in row for row in rows))

    def test_rejects_mislabeled_workload_even_when_log_matches(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        key = (VALIDATOR.WORKLOADS[0], 1)
        fixture.results[key]["workload"]["source_symbol"] = "copied.wrong.symbol"
        fixture.write_result(*key)
        fixture.write_log()
        with self.assertRaisesRegex(ValueError, "full workload mismatch"):
            fixture.summarize()

    def test_rejects_copied_trial(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        workload = VALIDATOR.WORKLOADS[0]
        fixture.results[(workload, 2)] = fixture.results[(workload, 1)]
        fixture.write_result(workload, 2)
        fixture.write_log()
        with self.assertRaisesRegex(ValueError, "more than once|duplicate/copy"):
            fixture.summarize()

    def test_rejects_four_gpu_capture_identity_drift(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        fixture.gpu_lines[3] = fixture.gpu_lines[2].replace("2, GPU-", "3, GPU-")
        fixture.write_gpu_capture()
        fixture.write_log()
        with self.assertRaisesRegex(ValueError, "duplicate GPU UUID"):
            fixture.summarize()

    def test_rejects_result_not_emitted_by_campaign(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        missing = (VALIDATOR.WORKLOADS[-1], VALIDATOR.TRIALS[-1])
        fixture.write_log(omit=missing)
        with self.assertRaisesRegex(ValueError, "absent or out of order"):
            fixture.summarize()

    def test_rejects_candidate_hash_drift_even_when_log_matches(self) -> None:
        temporary, fixture = self.make_fixture()
        self.addCleanup(temporary.cleanup)
        key = (VALIDATOR.WORKLOADS[0], 1)
        fixture.results[key]["candidate"]["sha256"] = "0" * 64
        fixture.write_result(*key)
        fixture.write_log()
        with self.assertRaisesRegex(ValueError, "candidate hash mismatch"):
            fixture.summarize()


if __name__ == "__main__":
    unittest.main()
