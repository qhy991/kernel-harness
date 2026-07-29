"""CPU structural tests for Goal 02's fixed prefill portfolio."""

from __future__ import annotations

import unittest

from serving_native.workloads import get_workload


class Task02PrefillPortfolioTest(unittest.TestCase):
    def test_fixed_boundaries_share_the_exact_promotional_bucket(self) -> None:
        names = (
            "linear_fused_qkv_a_prefill_m4096",
            "linear_fused_qkv_a_fp8_linear_apply_prefill_m4096",
            (
                "linear_fused_qkv_a_projection_split_two_rmsnorm_"
                "prefill_m4096"
            ),
        )
        workloads = [get_workload(name) for name in names]
        self.assertEqual(
            [workload.family for workload in workloads],
            ["packed_fp8_gemm", "fp8_linear_apply", "fused_qkv_a_region"],
        )
        for workload in workloads:
            self.assertEqual(workload.phase, "prefill")
            self.assertEqual(workload.world_size, 1)
            self.assertEqual(workload.execution_modes, ("eager", "cuda_graph"))
            self.assertEqual(
                (workload.params["m"], workload.params["n"], workload.params["k"]),
                (4096, 2624, 6144),
            )
            self.assertEqual(workload.params["forward_mode"], "extend")
            self.assertEqual(
                workload.params["projection_topology"],
                "replicated_attn_tp1_no_input_scatter_no_collective",
            )
            self.assertEqual(
                workload.params["production_prefill_cuda_graph_backend"],
                "disabled",
            )
            self.assertFalse(workload.params["graph_performance_promotional"])
            self.assertEqual(workload.params["minimum_pairs_per_series"], 50)

    def test_region_uses_capture_overlap_only_for_graph_diagnostics(self) -> None:
        workload = get_workload(
            "linear_fused_qkv_a_projection_split_two_rmsnorm_prefill_m4096"
        )
        self.assertEqual(
            workload.params["norm_stream_policy"],
            "capture_only_alt_stream",
        )
        self.assertEqual(workload.params["expected_cuda_kernel_count"], 4)
        self.assertEqual(workload.params["target_cuda_kernel_index"], 1)

    def test_candidate_is_fail_closed_and_never_delegates(self) -> None:
        source = (
            __import__("pathlib").Path(__file__).parent
            / "candidates"
            / "fused_qkv_a_prefill_direct_nk.py"
        ).read_text()
        self.assertIn('compiled_dims="nk"', source)
        self.assertNotIn("runtime.reference(", source)
        self.assertNotIn("deep_gemm.set_pdl", source)
        self.assertNotIn("transform_scale", source)
        self.assertIn("raise RuntimeError", source)


if __name__ == "__main__":
    unittest.main()
