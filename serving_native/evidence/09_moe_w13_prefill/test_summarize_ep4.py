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
from unittest import mock


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "goal09_summarize_ep4", HERE / "summarize_ep4.py"
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot import EP4 validator")
VALIDATOR = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = VALIDATOR
SPEC.loader.exec_module(VALIDATOR)


class Fixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.ep4 = root / "ep4"
        self.ep4.mkdir(parents=True)
        self.sglang = root / "sglang"
        self.overlay = self.sglang / "build/deepep-overlay-goal09"
        init = self.overlay / "deep_ep/__init__.py"
        init.parent.mkdir(parents=True)
        init.write_text("# test fixture\n")
        self.reference = VALIDATOR.REFERENCE
        self.import_identity = str(init.resolve())
        (root / "ep4_deepep_import_identity.txt").write_text(
            self.import_identity + "\n"
        )
        self.gpu_lines = [
            f"{index}, GPU-00000000-0000-0000-0000-{index:012x}, "
            "NVIDIA B200, 1515 MHz, 1593 MHz, P0"
            for index in range(4)
        ]
        (root / "ep4_gpu_identity.txt").write_text(
            "\n".join(self.gpu_lines) + "\n"
        )
        self.results = {}
        for wi, workload in enumerate(VALIDATOR.WORKLOADS):
            for trial in VALIDATOR.TRIALS:
                result = self.make_result(workload, wi * 100 + trial)
                self.results[(workload, trial)] = result
                self.write_result(workload, trial)
        self.write_log()

    @staticmethod
    def tensor(shape, dtype):
        return {
            "shape": shape,
            "stride": [shape[1], 1],
            "dtype": dtype,
            "device": "cuda:0",
            "is_contiguous": True,
        }

    def make_result(self, workload, discriminator):
        refs = [10.0 + discriminator / 100 + i / 1000 for i in range(10)]
        cands = [value * (0.99 + discriminator / 100000) for value in refs]
        ratios = [ref / cand for ref, cand in zip(refs, cands)]
        ordered = sorted(ratios)

        def summary(values):
            return {
                "median_ms": statistics.median(values),
                "min_ms": min(values),
                "p95_ms": sorted(values)[8],
                "samples_ms": values,
            }

        abi = {
            "x_bf16": self.tensor([8192, 6144], "torch.bfloat16"),
            "topk_idx": self.tensor([8192, 8], "torch.int64"),
            "topk_weights": self.tensor([8192, 8], "torch.float32"),
        }
        if workload.endswith("combine_prefill"):
            abi["combine_x"] = self.tensor(
                [32768 + discriminator, 6144], "torch.bfloat16"
            )
        candidate_sha = hashlib.sha256(self.reference.read_bytes()).hexdigest()
        return {
            "schema_version": 1,
            "workload": VALIDATOR.as_dict(VALIDATOR.get_workload(workload)),
            "reference": summary(refs),
            "reference_policy": "SGLANG_GLM52_OPT=0 production path",
            "correctness": {
                "status": "passed",
                "comparison_scope": "complete observed result",
                "checked_before_timing": True,
            },
            "runtime_config": {"deep_gemm": None, "current_stream": 0},
            "input_abi": abi,
            "environment": {
                "torch": "2.11.0+cu130",
                "torch_cuda": "13.0",
                "gpu_name": "NVIDIA B200",
                "compute_capability": [10, 0],
                "multiprocessor_count": 148,
                "total_memory_bytes": 191490555904,
                "sglang_root": str(self.sglang.resolve()),
                "deep_gemm_import": None,
            },
            "execution_mode": "eager_cuda_event",
            "timing_contract": (
                "interleaved paired A/B; maximum CUDA-event latency across ranks"
            ),
            "candidate": {
                **summary(cands),
                "path": str(self.reference),
                "sha256": candidate_sha,
                "source_sha256": {str(self.reference): candidate_sha},
                "metadata": None,
                "preflight": None,
                "speedup": statistics.median(ratios),
                "passes_3pct_median_gate": statistics.median(ratios) >= 1.03,
                "paired_p10_speedup": ordered[1],
                "paired_p90_speedup": ordered[8],
                "paired_speedups": ratios,
            },
        }

    def write_result(self, workload, trial):
        path = self.ep4 / f"{workload}_identity_pair_{trial}.json"
        path.write_text(
            json.dumps(
                self.results[(workload, trial)], indent=2, sort_keys=True
            )
            + "\n"
        )

    def write_log(self, omit=None):
        pieces = ["test", self.import_identity, *self.gpu_lines]
        for key in self.results:
            if key != omit:
                pieces.append(json.dumps(self.results[key], indent=2, sort_keys=True))
        (self.root / "ep4_campaign.log").write_text("\n".join(pieces) + "\n")

    def summarize(self):
        with (
            mock.patch.object(VALIDATOR, "SGLANG_ROOT", self.sglang.resolve()),
            mock.patch.object(VALIDATOR, "OVERLAY", self.overlay),
        ):
            return VALIDATOR.summarize(self.root)


class Ep4ValidatorTest(unittest.TestCase):
    def fixture(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        return Fixture(Path(temporary.name))

    def test_valid_campaign_has_six_rows(self):
        self.assertEqual(len(self.fixture().summarize()), 6)

    def test_rejects_copied_result(self):
        fixture = self.fixture()
        workload = VALIDATOR.WORKLOADS[0]
        fixture.results[(workload, 2)] = fixture.results[(workload, 1)]
        fixture.write_result(workload, 2)
        fixture.write_log()
        with self.assertRaisesRegex(ValueError, "copied result|absent/out"):
            fixture.summarize()

    def test_rejects_wrong_topology(self):
        fixture = self.fixture()
        key = (VALIDATOR.WORKLOADS[0], 1)
        fixture.results[key]["workload"]["world_size"] = 8
        fixture.write_result(*key)
        fixture.write_log()
        with self.assertRaisesRegex(ValueError, "workload mismatch"):
            fixture.summarize()

    def test_rejects_result_absent_from_log(self):
        fixture = self.fixture()
        missing = (VALIDATOR.WORKLOADS[-1], 3)
        fixture.write_log(omit=missing)
        with self.assertRaisesRegex(ValueError, "absent/out"):
            fixture.summarize()


if __name__ == "__main__":
    unittest.main()
