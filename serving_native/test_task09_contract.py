"""CPU-only structural tests for Task 09 experiment sources."""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

from serving_native import task09_a1_probe


HERE = Path(__file__).resolve().parent


class Task09ContractTests(unittest.TestCase):
    def test_exact_shape_and_packed_scale_contract(self) -> None:
        self.assertEqual(
            (
                task09_a1_probe.M,
                task09_a1_probe.N,
                task09_a1_probe.K,
            ),
            (4096, 6144, 2048),
        )
        self.assertEqual(task09_a1_probe.PACKED_SCALE_WORDS, 4)

    def test_promotional_pair_contract(self) -> None:
        source = (HERE / "task09_a1_probe.py").read_text()
        tree = ast.parse(source)
        constants = {
            node.targets[0].id: ast.literal_eval(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id
            in {"IDENTITY_LOW", "IDENTITY_HIGH"}
        }
        self.assertEqual(
            constants,
            {"IDENTITY_LOW": 0.97, "IDENTITY_HIGH": 1.03},
        )
        self.assertIn('default="nk"', source)
        self.assertIn("args.repeat < 50", source)
        self.assertIn("identity=True", source)
        self.assertIn("identity=False", source)
        self.assertIn("compiled_dims=args.compiled_dims", source)

    def test_requires_fresh_bound_jit_cache(self) -> None:
        source = (HERE / "task09_a1_probe.py").read_text()
        self.assertIn("requires a fresh JIT cache", source)
        self.assertIn('cache / "cache"', source)
        self.assertIn("SGLANG_DG_CACHE_DIR", source)
        self.assertIn("SGLang rebound DG_JIT_CACHE_DIR", source)
        self.assertIn("dynamic call emitted", source)
        self.assertIn("candidate_delta", source)
        self.assertIn('"cubin": _artifact(cubin)', source)

    def test_b1_cutlass_source_is_exact_and_bounded(self) -> None:
        cuda = (
            HERE / "candidates" / "task09_cutlass_packed_k128.cu"
        ).read_text()
        builder = (
            HERE / "candidates" / "task09_cutlass_b1.py"
        ).read_text()
        probe = (HERE / "task09_b1_probe.py").read_text()
        self.assertIn("constexpr int kLogicalM = 6144;", cuda)
        self.assertIn("constexpr int kLogicalN = 4096;", cuda)
        self.assertIn("constexpr int kLogicalK = 2048;", cuda)
        self.assertIn("static_assert(kPackedWordsK == 4);", cuda)
        self.assertIn("ClusterShape = cute::Shape<cute::_2", cuda)
        self.assertIn("module.def(\"run_128\"", cuda)
        self.assertIn("module.def(\"run_256\"", cuda)
        self.assertNotIn("task08", cuda)
        self.assertIn("CUTLASS_VERSION = (4, 2, 1)", builder)
        self.assertIn("--ptxas-options=-v", builder)
        self.assertIn("TASK09_CUTLASS_CACHE_DIR", builder)
        self.assertIn(
            "4024710430a696b93f0d8347a2b484425aa091a7",
            builder,
        )
        self.assertIn("material_candidate_binaries", probe)
        self.assertIn('VARIANTS = ("128", "256")', probe)
        self.assertIn("workspace_size == 0", cuda)
        self.assertIn(
            "exact_divisible_logical_m6144_n4096_k2048",
            cuda,
        )

    def test_a0_has_every_required_identity_boundary(self) -> None:
        source = (HERE / "task09_a0_boundaries.py").read_text()
        self.assertIn(
            'LANES = ("leaf", "apply", "shared_mlp", "merge")',
            source,
        )
        self.assertIn("args.repeat < 50", source)
        self.assertIn("identity=True", source)
        self.assertIn("compiled_dims=\"\"", source)
        self.assertIn("sgl_kernel.silu_and_mul", source)
        self.assertIn("down.add_(inputs[\"routed\"])", source)
        self.assertIn(
            '"checkpoint_backed_tp8_deepep_overlap_reached": False',
            source,
        )

    def test_correctness_matrix_covers_task09_risks(self) -> None:
        source = (HERE / "task09_correctness.py").read_text()
        for marker in (
            '"random"',
            '"zero"',
            '"signed_ramp"',
            '"extreme_finite"',
            '"exponent_boundary"',
            '"saturation_prone"',
            '"first_m_tile_only"',
            '"last_m_tile_only"',
            "scale_group_and_packed_byte_matrix",
            "leaf_graph_liveness",
            "region_graph_liveness",
            "downstream_merge",
            "wrong_x_scale_stride",
            "wrong_output_dtype",
        ):
            self.assertIn(marker, source)
        self.assertIn("for group in range(K // BLOCK_K)", source)
        self.assertIn("torch.cuda.Stream", source)
        self.assertIn('clusters == [[2, 1, 1]]', source)
        self.assertIn('"stock": stock', source)

    def test_binary_audit_uses_ptx_as_intent_and_sass_as_truth(self) -> None:
        source = (HERE / "task09_binary_audit.py").read_text()
        for marker in (
            "tcgen05\\.mma",
            "UTCQMMA\\.2CTA",
            "EIATTR_TCGEN05_2CTA_USED",
            "TMEM_CTA2|ENTRY_FRAGMENT_TMEM_CTA2",
            "clusterlaunchcontrol",
            "UGETNEXTWORKID",
            "STACK:0",
            "LOCAL:0",
            "sass_local_load_or_store",
            '"ptx": "compiler intent only"',
            '"sass": "executed truth from each measured cubin/module"',
            "paired containing-region latency",
        ):
            self.assertIn(marker, source)

    def test_nsys_probe_is_qualitative_and_order_balanced(self) -> None:
        source = (HERE / "task09_nsys_probe.py").read_text()
        self.assertIn('"task09/profile_capture"', source)
        self.assertIn('"AB" if index % 2 == 0 else "BA"', source)
        self.assertIn('"task09/leaf/stock"', source)
        self.assertIn('"task09/leaf/b1_256"', source)
        self.assertIn(
            '"task09/region/b1_256_nonpromotional"', source
        )
        self.assertIn('"qualitative_only": True', source)
        self.assertIn('"performance_claim_permitted": False', source)


if __name__ == "__main__":
    unittest.main()
