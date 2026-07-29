"""CPU structural tests for Task 05's exact attention-O prefill portfolio."""

from __future__ import annotations

import types
import unittest
from pathlib import Path

from serving_native.contract_v2 import _kernel_cluster_dimension
from serving_native.runner import _prepare_candidate
from serving_native.workloads import get_workload


REPO_ROOT = Path(__file__).resolve().parent.parent
PROFILE_ROOT = (
    REPO_ROOT / "profile" / "attn-o-prefill-two-sm-20260729"
)


class Task05PrefillPortfolioTest(unittest.TestCase):
    def test_all_boundaries_are_the_one_promotional_bucket(self) -> None:
        names = (
            "linear_attn_o_prefill_m4096",
            "linear_attn_o_apply_prefill_m4096",
            "linear_attn_o_rowparallel_prefill_m4096",
        )
        workloads = [get_workload(name) for name in names]
        self.assertEqual(
            [workload.family for workload in workloads],
            [
                "packed_fp8_gemm",
                "fp8_linear_apply",
                "fp8_row_parallel_region",
            ],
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
                (4096, 6144, 16384),
            )

    def test_candidate_prepare_is_outside_timing_and_fail_closed(self) -> None:
        runtime = types.SimpleNamespace(
            _candidate_reference_calls=0,
            _inside_candidate=False,
        )
        observed: list[tuple[object, object, bool]] = []

        def prepare(inputs: object, reached_runtime: object) -> None:
            observed.append(
                (inputs, reached_runtime, reached_runtime._inside_candidate)
            )

        module = types.SimpleNamespace(prepare=prepare)
        inputs = {"sentinel": object()}
        _prepare_candidate(module, inputs, runtime)
        self.assertEqual(observed, [(inputs, runtime, True)])
        self.assertFalse(runtime._inside_candidate)

        with self.assertRaises(TypeError):
            _prepare_candidate(
                types.SimpleNamespace(prepare=object()),
                inputs,
                runtime,
            )

        def delegate(_inputs: object, reached_runtime: object) -> None:
            reached_runtime._candidate_reference_calls += 1

        with self.assertRaisesRegex(RuntimeError, "must not delegate"):
            _prepare_candidate(
                types.SimpleNamespace(prepare=delegate),
                inputs,
                runtime,
            )
        self.assertFalse(runtime._inside_candidate)

    def test_graph_cluster_attribute_is_retained(self) -> None:
        class AttrId:
            CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 7

        class Driver:
            CUkernelNodeAttrID = AttrId

            @staticmethod
            def cuGraphKernelNodeGetAttribute(node: object, attr: int):
                self.assertEqual(node, "node")
                self.assertEqual(attr, 7)
                dim = types.SimpleNamespace(x=2, y=1, z=1)
                return 0, types.SimpleNamespace(clusterDim=dim)

        self.assertEqual(
            _kernel_cluster_dimension(Driver, "node"),
            [2, 1, 1],
        )

    def test_deepgemm_overlay_is_exact_call_and_has_no_stock_retry(self) -> None:
        source = (
            PROFILE_ROOT / "candidates" / "deepgemm_overlay.py"
        ).read_text()
        self.assertIn("_TARGET_M = 4096", source)
        self.assertIn("_TARGET_N = 6144", source)
        self.assertIn("_TARGET_K = 16384", source)
        self.assertIn("DECLARED_FALLBACK = False", source)
        self.assertIn("_FORK.set_pdl(True)", source)
        self.assertIn("_FORK.set_num_sms(148)", source)
        self.assertNotIn("set_num_sms(144)", source)
        self.assertNotIn("runtime.reference(", source)
        self.assertNotIn("transform_scale", source)
        self.assertNotIn(".contiguous(", source)
        self.assertIn("unexpectedly resolved to stock dispatch", source)

    def test_cutlass_route_is_two_sm_and_directly_consumes_packed_scales(
        self,
    ) -> None:
        candidate_root = PROFILE_ROOT / "candidates" / "cutlass_packed"
        cuda_source = (candidate_root / "cutlass_packed_gemm.cu").read_text()
        patch = (
            candidate_root / "packed_ue8m0_cutlass_4_2_1.patch"
        ).read_text()
        wrapper = (
            PROFILE_ROOT / "candidates" / "cutlass_packed_candidate.py"
        ).read_text()

        self.assertIn("KernelTmaWarpSpecializedBlockwise2SmSm100", cuda_source)
        self.assertIn("TmaWarpSpecialized2Sm", cuda_source)
        self.assertIn("ClusterShape_MNK = Shape<_2, _1, _1>", cuda_source)
        self.assertNotIn("cudaMalloc", cuda_source)
        self.assertNotIn("cudaMemcpy", cuda_source)
        self.assertIn("using ElementScaleStorage = uint32_t", patch)
        self.assertIn("ElementScaleStorage const* packed_SFA", patch)
        self.assertIn("__uint_as_float", patch)
        self.assertIn("DECLARED_FALLBACK = False", wrapper)
        self.assertNotIn("runtime.reference(", wrapper)
        self.assertNotIn("transform_scale", wrapper)


if __name__ == "__main__":
    unittest.main()
