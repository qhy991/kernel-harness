"""GPU-free Task 32 reachability, ABI, and fail-closed tests."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

import torch

import serving_native.runner as runner_module
from serving_native.runner import TaskResult, _load_candidate
from serving_native.workloads import get_workload

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = REPO_ROOT.parent / "sglang"
CANDIDATE = HERE / "candidates/router_sigmoid_topk_triton.py"


class Task32RouterContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.old_sglang_root = os.environ.get("SGLANG_ROOT")
        self.old_tactic = os.environ.get("TASK32_ROUTER_TACTIC")
        os.environ["SGLANG_ROOT"] = str(SGLANG_ROOT)

    def tearDown(self) -> None:
        if self.old_sglang_root is None:
            os.environ.pop("SGLANG_ROOT", None)
        else:
            os.environ["SGLANG_ROOT"] = self.old_sglang_root
        if self.old_tactic is None:
            os.environ.pop("TASK32_ROUTER_TACTIC", None)
        else:
            os.environ["TASK32_ROUTER_TACTIC"] = self.old_tactic
        runner_module._ACTIVE_COMPARE_FAMILY = None

    def test_fixed_workloads_encode_exact_production_abi(self) -> None:
        for m in (16, 32):
            workload = get_workload(f"router_sigmoid_topk_decode_m{m}_leaf")
            self.assertEqual(workload.family, "router_sigmoid_topk")
            self.assertEqual(workload.world_size, 1)
            self.assertEqual(workload.execution_modes, ("eager", "cuda_graph"))
            self.assertEqual(
                workload.source_symbol,
                "sglang.srt.layers.moe.topk.biased_grouped_topk_gpu",
            )
            self.assertEqual(workload.params["m"], m)
            self.assertEqual(workload.params["experts"], 256)
            self.assertEqual(workload.params["topk"], 8)
            self.assertEqual(workload.params["n_group"], 1)
            self.assertEqual(workload.params["topk_group"], 1)
            self.assertEqual(workload.params["num_fused_shared_experts"], 0)
            self.assertTrue(workload.params["renormalize"])
            self.assertFalse(workload.params["apply_routed_scaling_factor_on_output"])
            self.assertEqual(
                workload.params["performance_estimator_contract"],
                "strict_four_estimator_every_series_1p03_v1",
            )

    def test_source_order_rejects_flashinfer_then_reaches_unified_triton(self) -> None:
        source = (SGLANG_ROOT / "python/sglang/srt/layers/moe/topk.py").read_text()
        flashinfer_branch = source.index("and fused_topk_deepseek is not None")
        capacity_predicate = source.index(
            "and topk_group * num_expert_group >= topk_routed",
            flashinfer_branch,
        )
        unified_branch = source.index(
            "and num_expert_group == 1",
            capacity_predicate,
        )
        unified_import = source.index(
            "from sglang.jit_kernel.moe_fused_gate import moe_fused_gate as jit_gate",
            unified_branch,
        )
        self.assertLess(flashinfer_branch, capacity_predicate)
        self.assertLess(capacity_predicate, unified_branch)
        self.assertLess(unified_branch, unified_import)
        self.assertLess(1 * 1, 8)

    def test_candidate_requires_explicit_tactic_and_closes_artifacts(self) -> None:
        os.environ["TASK32_ROUTER_TACTIC"] = "T2"
        candidate = _load_candidate(str(CANDIDATE))
        self.assertIsNotNone(candidate)
        assert candidate is not None
        self.assertEqual(candidate.__candidate_api__, "callable_v1")
        self.assertFalse(candidate.DECLARED_FALLBACK)
        self.assertEqual(candidate.CANDIDATE_CONFIGURATION["tactic"], "T2")
        self.assertEqual(len(candidate.__candidate_artifact_paths__), 4)
        for path in candidate.__candidate_artifact_paths__:
            self.assertTrue(Path(path).is_file())

        os.environ["TASK32_ROUTER_TACTIC"] = "T9"
        with self.assertRaisesRegex(
            RuntimeError, "exactly T1, T2, T3, C1, or C2"
        ):
            _load_candidate(str(CANDIDATE))

        os.environ["TASK32_ROUTER_TACTIC"] = "C2"
        candidate = _load_candidate(str(CANDIDATE))
        assert candidate is not None
        self.assertEqual(candidate.CANDIDATE_CONFIGURATION["backend"], "cuda")

    def test_candidate_rejects_non_cuda_before_launch(self) -> None:
        from sglang.jit_kernel.glm52_router_sigmoid_topk import (
            _validate_glm52_router_abi,
        )

        scores = torch.zeros((16, 256), dtype=torch.float32)
        bias = torch.zeros((256,), dtype=torch.float32)
        with self.assertRaisesRegex(RuntimeError, "requires CUDA tensors"):
            _validate_glm52_router_abi(scores, bias, "T1")
        with self.assertRaisesRegex(ValueError, "unsupported GLM-5.2 router tactic"):
            _validate_glm52_router_abi(scores, bias, "T9")

    def test_cuda_source_closes_stock_instruction_and_launch_contract(self) -> None:
        source = (
            SGLANG_ROOT
            / "python/sglang/jit_kernel/csrc/moe/glm52_router_sigmoid_topk.cuh"
        ).read_text()
        for token in (
            "ex2.approx.f32",
            "div.full.f32",
            "__shfl_xor_sync",
            "redux.sync.min.s32",
            "PDLWaitPrimary",
            "PDLTriggerSecondary",
            "kWarpsPerCTA == 4 || kWarpsPerCTA == 8",
        ):
            self.assertIn(token, source)
        self.assertNotIn("--use_fast_math", source)

    def test_router_comparison_requires_bit_exact_weights(self) -> None:
        runner_module._ACTIVE_COMPARE_FAMILY = "router_sigmoid_topk"
        stock = torch.tensor([0.125], dtype=torch.float32)
        different = torch.nextafter(stock, torch.ones_like(stock))
        with self.assertRaisesRegex(AssertionError, "not bit-exact"):
            runner_module._compare(TaskResult(stock), TaskResult(different))
        runner_module._compare(TaskResult(stock), TaskResult(stock.clone()))


if __name__ == "__main__":
    unittest.main()
