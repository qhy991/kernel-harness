"""CPU structural tests for Task 04's exact q_b prefill portfolio."""

from __future__ import annotations

import unittest
from pathlib import Path

from serving_native.workloads import get_workload


class Task04PrefillPortfolioTest(unittest.TestCase):
    def test_all_boundaries_are_the_one_promotional_bucket(self) -> None:
        names = (
            "linear_attn_q_b_prefill_m4096",
            "linear_attn_q_b_fp8_linear_apply_prefill_m4096",
            "linear_attn_q_b_query_preparation_prefill_m4096",
        )
        workloads = [get_workload(name) for name in names]
        self.assertEqual(
            [workload.family for workload in workloads],
            ["packed_fp8_gemm", "fp8_linear_apply", "attn_q_b_region"],
        )
        for workload in workloads:
            self.assertEqual(workload.phase, "prefill")
            self.assertEqual(workload.world_size, 1)
            self.assertEqual(workload.execution_modes, ("eager", "cuda_graph"))
            self.assertEqual(
                (
                    workload.params["m"],
                    workload.params["n"],
                    workload.params["k"],
                ),
                (4096, 16384, 2048),
            )
            self.assertEqual(workload.params["forward_mode"], "extend")
            self.assertEqual(
                workload.params["production_prefill_cuda_graph_backend"],
                "breakable",
            )
            self.assertTrue(workload.params["graph_performance_promotional"])
            self.assertEqual(
                workload.params["stream_policy"],
                "attention_current_stream",
            )
            self.assertEqual(workload.params["minimum_pairs_per_series"], 50)

    def test_region_preserves_heads_split_and_rope(self) -> None:
        workload = get_workload(
            "linear_attn_q_b_query_preparation_prefill_m4096"
        )
        self.assertEqual(workload.params["num_heads"], 64)
        self.assertEqual(workload.params["qk_nope_head_dim"], 192)
        self.assertEqual(workload.params["qk_rope_head_dim"], 64)
        self.assertTrue(workload.params["rope_interleave"])
        self.assertEqual(workload.params["expected_cuda_kernel_count"], 4)

    def test_deepgemm_candidates_are_per_call_and_fail_closed(self) -> None:
        root = Path(__file__).parent / "candidates"
        common = (root / "attn_q_b_prefill_deepgemm_common.py").read_text()
        self.assertIn("compiled_dims=self.compiled_dims", common)
        self.assertNotIn("set_num_sms", common)
        self.assertNotIn("set_pdl", common)
        self.assertNotIn("runtime.reference(", common)
        self.assertNotIn("transform_scale", common)
        for suffix, expected in (
            ("dynamic", 'DeepGemmVariant("")'),
            ("nk", 'DeepGemmVariant("nk")'),
            ("mnk", 'DeepGemmVariant("mnk")'),
        ):
            source = (
                root / f"attn_q_b_prefill_deepgemm_{suffix}.py"
            ).read_text()
            self.assertIn(expected, source)


if __name__ == "__main__":
    unittest.main()
