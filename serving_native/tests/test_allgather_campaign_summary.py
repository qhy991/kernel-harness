from __future__ import annotations

import copy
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
    payload = {
        "workload": {
            "name": "tp4_allgather_decode_m16",
            "family": "allgather",
            "world_size": 4,
            "phase": "decode",
            "execution_mode": "cuda_graph_replay",
            "params": {"local_tokens": 16},
        },
        "execution_mode": "cuda_graph_replay",
        "measurement": {
            "warmup": 5,
            "repeat": repeat,
            "process_scope": "one independent torchrun initialization",
        },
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
            "caller_output_alias": True,
            "input_unchanged": True,
            "output_poisoned_before_each_probe": True,
            "replays": 3,
            "reference_graph_ordering_replays": 3,
            "candidate_graph_ordering_replays": 3,
        },
        "metadata": {
            "candidate": {"sha256": "abc", "applicable": True},
            "runtime": {
                "nccl": [2, 28, 9],
                "torch": "2.11.0+cu130",
                "torch_cuda": "13.0",
            },
            "harness_sources": {
                "runner": {"sha256": "runner-sha"},
                "workloads": {"sha256": "workloads-sha"},
            },
            "imports": {
                name: {"loaded": True, "matches_expected": True}
                for name in (
                    "parallel_state",
                    "pynccl",
                    "dp_attention",
                    "communicator",
                )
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
        "raw_samples": [],
    }
    for index in range(repeat):
        kinds = (
            ("reference", "candidate")
            if index % 2 == 0
            else ("candidate", "reference")
        )
        for position, kind in enumerate(kinds):
            latency = 1.0 if kind == "reference" else 0.9
            payload["raw_samples"].append(
                {
                    "kind": kind,
                    "pair_index": index,
                    "position": position,
                    "sequence": index * 2 + position,
                    "per_rank_ms": [
                        {"rank": rank, "latency_ms": latency - rank * 0.01}
                        for rank in range(4)
                    ],
                    "rank_max_ms": latency,
                }
            )
    return payload


def _row_from_payload(payload: dict) -> dict:
    with tempfile.TemporaryDirectory() as temporary:
        run_root = Path(temporary)
        (run_root / "COMPLETE.txt").write_text("status=COMPLETE\n")
        result_path = run_root / "result.json"
        result_path.write_text(json.dumps(payload))
        row = summary._row(result_path, payload)
    assert row is not None
    return row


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
        self.assertAlmostEqual(
            oracle[0]["median_session_paired_speedup"], 1.0 / 0.9
        )
        self.assertTrue(oracle[0]["passes_conservative_local_3_session_gate"])

    def test_speedup_and_rank_max_summaries_are_recomputed_from_raw_pairs(self):
        payload = _payload()
        payload["candidate"]["speedup"] = 99.0
        payload["candidate"]["median_ms"] = 0.001
        payload["reference"]["median_ms"] = 999.0

        row = _row_from_payload(payload)

        self.assertTrue(row["oracle_session_eligible"])
        self.assertTrue(row["paired_raw_samples_validated"])
        self.assertAlmostEqual(row["reference_p50_ms"], 1.0)
        self.assertAlmostEqual(row["candidate_p50_ms"], 0.9)
        self.assertAlmostEqual(row["paired_p50_speedup"], 1.0 / 0.9)

    def test_malformed_order_rank_set_or_rank_max_fails_closed(self):
        mutations = {
            "sequence": lambda payload: payload["raw_samples"][1].__setitem__(
                "sequence", 99
            ),
            "pair_index": lambda payload: payload["raw_samples"][2].__setitem__(
                "pair_index", 99
            ),
            "position": lambda payload: payload["raw_samples"][2].__setitem__(
                "position", 1
            ),
            "order": lambda payload: payload["raw_samples"][2].__setitem__(
                "kind", "reference"
            ),
            "duplicate_rank": lambda payload: payload["raw_samples"][0][
                "per_rank_ms"
            ][3].__setitem__("rank", 2),
            "rank_max": lambda payload: payload["raw_samples"][0].__setitem__(
                "rank_max_ms", 0.5
            ),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                payload = _payload()
                mutate(payload)
                row = _row_from_payload(payload)
                self.assertFalse(row["oracle_session_eligible"])
                self.assertFalse(row["paired_raw_samples_validated"])
                self.assertIsNone(row["paired_p50_speedup"])
                self.assertIn(
                    "paired raw sample validation failed",
                    row["oracle_ineligibility_reasons"],
                )

    def test_candidate_and_harness_source_hashes_are_required(self):
        mutations = {
            "candidate": lambda payload: payload["metadata"]["candidate"].__setitem__(
                "sha256", ""
            ),
            "runner": lambda payload: payload["metadata"]["harness_sources"][
                "runner"
            ].__setitem__("sha256", None),
            "workloads": lambda payload: payload["metadata"]["harness_sources"][
                "workloads"
            ].__setitem__("sha256", ""),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                payload = _payload()
                mutate(payload)
                row = _row_from_payload(payload)
                self.assertFalse(row["oracle_session_eligible"])
                self.assertTrue(
                    any(
                        "SHA256 not recorded" in reason
                        for reason in row["oracle_ineligibility_reasons"]
                    )
                )

    def test_exact_abi_imports_and_independent_process_scope_are_required(self):
        mutations = {
            "exact": lambda payload: payload["correctness_contract"].__setitem__(
                "exact", False
            ),
            "alias": lambda payload: payload["correctness_contract"].__setitem__(
                "caller_output_alias", False
            ),
            "input": lambda payload: payload["correctness_contract"].__setitem__(
                "input_unchanged", False
            ),
            "poison": lambda payload: payload["correctness_contract"].__setitem__(
                "output_poisoned_before_each_probe", False
            ),
            "replays": lambda payload: payload["correctness_contract"].__setitem__(
                "replays", 2
            ),
            "import": lambda payload: payload["metadata"]["imports"][
                "communicator"
            ].__setitem__("loaded", False),
            "import_path": lambda payload: payload["metadata"]["imports"][
                "pynccl"
            ].__setitem__("matches_expected", False),
            "ordering_replays": lambda payload: payload[
                "correctness_contract"
            ].__setitem__("candidate_graph_ordering_replays", 2),
            "process_scope": lambda payload: payload["measurement"].__setitem__(
                "process_scope", "shared process"
            ),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                payload = _payload()
                mutate(payload)
                row = _row_from_payload(payload)
                self.assertFalse(row["oracle_session_eligible"])

    def test_runtime_stack_versions_split_oracle_groups(self):
        base = _row_from_payload(_payload())
        rows = []
        stacks = (
            ("[2,28,9]", "2.11.0+cu130", "13.0"),
            ("[2,29,0]", "2.11.0+cu130", "13.0"),
            ("[2,28,9]", "2.12.0+cu130", "13.0"),
            ("[2,28,9]", "2.11.0+cu130", "13.1"),
        )
        for nccl, torch_version, cuda_version in stacks:
            for index in range(3):
                row = copy.deepcopy(base)
                row["artifact"] = (
                    f"{nccl}-{torch_version}-{cuda_version}-{index}.json"
                )
                row["runtime_nccl"] = nccl
                row["runtime_torch"] = torch_version
                row["runtime_torch_cuda"] = cuda_version
                rows.append(row)

        oracle = summary._oracle_rows(rows)

        self.assertEqual(len(oracle), 4)
        self.assertEqual(
            {
                (
                    row["runtime_nccl"],
                    row["runtime_torch"],
                    row["runtime_torch_cuda"],
                )
                for row in oracle
            },
            set(stacks),
        )
        self.assertTrue(
            all(row["passes_conservative_local_3_session_gate"] for row in oracle)
        )

    def test_complete_runtime_stack_is_required(self):
        for field in ("nccl", "torch", "torch_cuda"):
            with self.subTest(field=field):
                payload = _payload()
                payload["metadata"]["runtime"][field] = None
                row = _row_from_payload(payload)
                self.assertFalse(row["oracle_session_eligible"])
                self.assertIn(
                    "runtime NCCL/Torch/CUDA stack not recorded",
                    row["oracle_ineligibility_reasons"],
                )

    def test_reference_only_result_remains_visible_but_non_oracle(self):
        payload = _payload()
        payload["candidate"] = None
        payload["metadata"]["candidate"] = None

        row = _row_from_payload(payload)

        self.assertFalse(row["oracle_session_eligible"])
        self.assertIn("reference-only result", row["oracle_ineligibility_reasons"])
        self.assertIsNone(row["paired_p50_speedup"])


if __name__ == "__main__":
    unittest.main()
