"""CPU structural tests for Task 12's bounded indexer wq_b portfolio."""

from __future__ import annotations

import unittest
from pathlib import Path

from serving_native.workloads import get_workload


class Task12PrefillPortfolioTest(unittest.TestCase):
    def test_all_boundaries_share_the_exact_bucket(self) -> None:
        names = (
            "linear_indexer_wq_b_prefill_m4096",
            "linear_indexer_wq_b_apply_prefill_m4096",
            "linear_indexer_wq_b_compute_q_prefill_m4096",
            "linear_indexer_wq_b_prepare_prefill_m4096",
            "linear_indexer_wq_b_score_topk_prefill_m4096",
        )
        workloads = [get_workload(name) for name in names]
        self.assertEqual(
            [workload.family for workload in workloads],
            [
                "packed_fp8_gemm",
                "indexer_wq_b_region",
                "indexer_wq_b_region",
                "indexer_wq_b_region",
                "indexer_wq_b_region",
            ],
        )
        self.assertEqual(
            [workload.params["boundary"] for workload in workloads],
            [
                "packed_gemm_leaf",
                "apply",
                "compute_q",
                "prepare_normal",
                "full_normal",
            ],
        )
        for workload in workloads:
            self.assertEqual(workload.phase, "prefill")
            self.assertEqual(workload.world_size, 1)
            self.assertEqual(workload.execution_modes, ("eager",))
            self.assertEqual(
                (
                    workload.params["m"],
                    workload.params["n"],
                    workload.params["k"],
                ),
                (4096, 4096, 2048),
            )
            self.assertEqual(workload.params["forward_mode"], "extend")
            self.assertEqual(
                workload.params["prefix"],
                "model.layers.3.self_attn.indexer.wq_b",
            )
            self.assertEqual(
                workload.params["production_prefill_cuda_graph_backend"],
                "disabled_by_dp_attention",
            )
            self.assertFalse(
                workload.params["graph_performance_promotional"]
            )
            self.assertEqual(workload.params["minimum_pairs_per_series"], 50)

    def test_a1_candidates_are_per_call_and_fail_closed(self) -> None:
        root = Path(__file__).parent / "candidates"
        common = (
            root / "indexer_wq_b_prefill_deepgemm_common.py"
        ).read_text()
        self.assertIn("compiled_dims=self.compiled_dims", common)
        self.assertNotIn("set_num_sms", common)
        self.assertNotIn("set_pdl", common)
        self.assertNotIn("runtime.reference(", common)
        self.assertNotIn("transform_scale", common)
        self.assertIn("Task 12 candidate has no unsupported fallback", common)
        for suffix, expected in (
            ("dynamic", 'DeepGemmVariant("")'),
            ("nk", 'DeepGemmVariant("nk")'),
            ("mnk", 'DeepGemmVariant("mnk")'),
        ):
            source = (
                root / f"indexer_wq_b_prefill_deepgemm_{suffix}.py"
            ).read_text()
            self.assertIn(expected, source)

    def test_prefill_extension_does_not_change_task10_default(self) -> None:
        source = (
            Path(__file__).parent / "task10_region.py"
        ).read_text()
        self.assertIn(
            "def __init__(self, m: int, *, allow_prefill: bool = False)",
            source,
        )
        self.assertIn(
            "ForwardMode.EXTEND if allow_prefill else ForwardMode.DECODE",
            source,
        )

    def test_b1_is_three_predeclared_two_sm_variants(self) -> None:
        root = Path(__file__).parent / "candidates"
        builder = (root / "task12_cutlass_b1.py").read_text()
        self.assertIn('BASE_BLOB = "8811f5a9', builder)
        self.assertIn('"physical N 16384 -> 4096"', builder)
        self.assertIn('"cluster": [2, 1, 1]', builder)
        self.assertIn('"scale_workspace": False', builder)
        common = (
            root / "indexer_wq_b_prefill_cutlass_b1_common.py"
        ).read_text()
        self.assertNotIn("runtime.reference(", common)
        self.assertNotIn("transform_scale", common)
        self.assertNotIn("set_num_sms", common)
        expected = {
            "direct128": "run_direct_128",
            "direct256": "run_direct_256",
            "swapab128": "run_transpose_128",
        }
        for suffix, launch in expected.items():
            source = (
                root / f"indexer_wq_b_prefill_cutlass_{suffix}.py"
            ).read_text()
            self.assertIn(launch, source)


if __name__ == "__main__":
    unittest.main()
