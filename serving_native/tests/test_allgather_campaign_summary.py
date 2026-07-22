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
            "runtime": {"nccl": [2, 28, 9]},
            "harness_sources": {
                "runner": {"sha256": "runner-sha"},
                "workloads": {"sha256": "workloads-sha"},
            },
            "imports": {
                "pynccl": {"loaded": True, "matches_expected": True}
            },
            "launcher_evidence": {
                "topology": {"configured": True, "sha256": "topology-sha"},
                "gpu_snapshot": {"configured": True, "sha256": "gpu-sha"},
            },
            "per_rank": [
                {
                    "global_rank": rank,
                    "device_name": "NVIDIA B200",
                    "group": {
                        "world_size": 4,
                        "ranks": [0, 1, 2, 3],
                        "torch_distributed_backend": "nccl",
                    },
                    "backend": {
                        "reference_capture_dispatch_expected": "pynccl_nccl_graph",
                        "pynccl_object_present": True,
                        "pynccl_available": True,
                    },
                }
                for rank in range(4)
            ],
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
            "environment": {
                "CUDA_VISIBLE_DEVICES": "0,1,2,3",
                "CUDA_DEVICE_MAX_CONNECTIONS": "8",
                "CUDA_MODULE_LOADING": "AUTO",
                "SGLANG_GLM52_OPT": "0",
                "SGLANG_DP_USE_GATHERV": "0",
                "NCCL_CUMEM_ENABLE": "0",
                "NCCL_NVLS_ENABLE": "0",
                "SGLANG_NCCL_SO_PATH": None,
                "NCCL_GRAPH_MIXING_SUPPORT": None,
                "NCCL_ALGO": None,
                "NCCL_PROTO": None,
            },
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
    def test_environment_and_launcher_topology_are_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            run_root = Path(temporary)
            (run_root / "COMPLETE.txt").write_text("status=COMPLETE\n")
            result_path = run_root / "result.json"
            payload = _payload()
            payload["metadata"]["environment"]["CUDA_VISIBLE_DEVICES"] = "0,1"
            payload["metadata"]["launcher_evidence"]["topology"]["sha256"] = None
            result_path.write_text(json.dumps(payload))

            row = summary._row(result_path, payload)

        self.assertIsNotNone(row)
        self.assertFalse(row["oracle_session_eligible"])
        self.assertIn(
            "frozen production environment mismatch",
            row["oracle_ineligibility_reasons"],
        )
        self.assertIn(
            "launcher topology/GPU evidence missing",
            row["oracle_ineligibility_reasons"],
        )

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
