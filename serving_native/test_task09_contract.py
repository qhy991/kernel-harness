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


if __name__ == "__main__":
    unittest.main()
