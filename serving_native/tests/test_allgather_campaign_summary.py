from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SUMMARY_PATH = (
    REPO_ROOT
    / "profile/dp-allgather-production-b200-20260722/analysis/summarize.py"
)
SPEC = importlib.util.spec_from_file_location("dp_allgather_summary", SUMMARY_PATH)
assert SPEC is not None and SPEC.loader is not None
summary = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summary)


def _payload(*, repeat: int = 30) -> dict:
    return {
        "workload": {
            "name": "tp4_allgather_decode_m16",
            "world_size": 4,
            "phase": "decode",
            "execution_mode": "cuda_graph_replay",
            "params": {"local_tokens": 16},
        },
        "execution_mode": "cuda_graph_replay",
        "measurement": {"warmup": 5, "repeat": repeat},
        "reference": {"median_ms": 1.0},
        "candidate": {
            "median_ms": 0.9,
            "speedup": 1.111,
            "path": "/candidate.py",
            "applicable": True,
            "effective_backend": "test_backend",
            "passes_3pct_median_gate": True,
        },
        "correctness_contract": {
            "exact": True,
            "reference_graph_ordering_replays": 3,
            "candidate_graph_ordering_replays": 3,
        },
        "metadata": {
            "candidate": {"sha256": "abc", "applicable": True},
            "harness_sources": {
                "runner": {"sha256": "runner-sha"},
                "workloads": {"sha256": "workloads-sha"},
            },
            "imports": {
                "pynccl": {"loaded": True, "matches_expected": True}
            },
            "git": {
                "kernel_harness_head": "kh",
                "kernel_harness_status": ["?? runtime-output"],
                "sglang_head": "sg",
                "sglang_status": [],
                "session_start": {
                    "kernel_harness": {"lines": []},
                    "sglang": {"lines": []},
                },
            },
            "environment": {"NCCL_ALGO": None, "NCCL_PROTO": None},
        },
        "raw_samples": [
            {
                "kind": kind,
                "pair_index": index,
                "rank_max_ms": 1.0 if kind == "reference" else 0.9,
            }
            for index in range(repeat)
            for kind in ("reference", "candidate")
        ],
    }


class CampaignSummaryEligibilityTest(unittest.TestCase):
    def test_repeat_one_probe_cannot_enter_oracle(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_root = Path(temporary)
            (run_root / "COMPLETE.txt").write_text("status=COMPLETE\n")
            result_path = run_root / "result.json"
            result_path.write_text(json.dumps(_payload(repeat=1)))

            row = summary._row(result_path, _payload(repeat=1))

        self.assertIsNotNone(row)
        self.assertFalse(row["oracle_session_eligible"])
        self.assertIn(
            "repeat below 30 or not recorded", row["oracle_ineligibility_reasons"]
        )

    def test_only_complete_clean_full_sessions_enter_oracle(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_root = Path(temporary)
            (run_root / "COMPLETE.txt").write_text("status=COMPLETE\n")
            result_path = run_root / "result.json"
            payload = _payload()
            result_path.write_text(json.dumps(payload))
            base = summary._row(result_path, payload)

        self.assertIsNotNone(base)
        self.assertTrue(base["oracle_session_eligible"])
        rows = []
        for index in range(3):
            row = dict(base)
            row["artifact"] = f"eligible-{index}.json"
            row["kernel_harness_head"] = f"evidence-commit-{index}"
            rows.append(row)
        excluded = dict(base)
        excluded["artifact"] = "probe.json"
        excluded["oracle_session_eligible"] = False
        excluded["oracle_ineligibility_reasons"] = ["repeat below 30"]
        excluded["paired_p50_speedup"] = 99.0
        rows.append(excluded)

        oracle = summary._oracle_rows(rows)

        self.assertEqual(len(oracle), 1)
        self.assertEqual(oracle[0]["oracle_eligible_sessions"], 3)
        self.assertEqual(oracle[0]["excluded_sessions"], 1)
        self.assertAlmostEqual(oracle[0]["median_session_paired_speedup"], 1.111)
        self.assertTrue(oracle[0]["passes_conservative_local_3_session_gate"])


if __name__ == "__main__":
    unittest.main()
