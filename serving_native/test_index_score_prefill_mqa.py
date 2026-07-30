#!/usr/bin/env python3
"""CPU contracts for the GLM-5.2 index_score-prefill MQA-logits identities.

GPU-free. Covers: the identity generator is reproducible and pinned to the
production header; the A/B include roots differ from the installed package in
exactly the one intended file; the diagnostic can never be mistaken for a
candidate; and the disposition classifier turns measured lanes into the right
terminal state (including rejecting a below-floor lane as *no-replacement*
rather than as a broken run).
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile
import unittest

DEEPGEMM = pathlib.Path(
    "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/index-score-prefill/deepgemm"
)
TOOLS = DEEPGEMM / "glm52_index_score_prefill"
PY = sys.executable

IDENTITIES = {
    "v1": "infini_kernel_glm52_index_score_prefill_mqa_v1",
    "v2": "infini_kernel_glm52_index_score_prefill_mqa_v2",
}
DIAGNOSTIC = "diagnostic_noreduce_sm100_mqa_logits.cuh"

# The plan's floor, and the share the leaf owns inside the score region that
# contains it (goal-17 Nsys, unchunked m4096: gather 5.632 us + mqa 111.840 us
# + paged top-k 175.872 us).
FLOOR = 1.03
LEAF_SHARE_OF_REGION = 111.840 / (5.632 + 111.840 + 175.872)


def classify(lanes: dict, bit_exact: dict) -> str:
    """Terminal disposition from measured lanes.

    `lanes` maps a lane name to the list of per-series speedups that lane
    produced. A lane clears only if *every* series clears the floor.
    """
    if not bit_exact or not all(bit_exact.values()):
        return "invalid"
    if not lanes or any(not v for v in lanes.values()):
        return "invalid"
    if all(min(series) >= FLOOR for series in lanes.values()):
        return "external-acceptance-candidate"
    return "no-replacement"


def region_from_leaf(leaf: float) -> float:
    """A candidate that changes only the leaf can never beat it in the region."""
    return 1.0 / (LEAF_SHARE_OF_REGION / leaf + (1.0 - LEAF_SHARE_OF_REGION))


class TestGenerator(unittest.TestCase):
    def test_variants_are_reproducible_and_pinned(self):
        p = subprocess.run([PY, str(TOOLS / "make_variants.py"), "--check"],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, f"regenerate the variants:\n{p.stdout}\n{p.stderr}")

    def test_generator_pins_the_production_header(self):
        src = (TOOLS / "make_variants.py").read_text()
        self.assertIn("STOCK_SHA256", src)
        self.assertIn("240625ff2979a7356c3d4be772d0c3670410be4c36a63df8c8d34221ed45a1ec", src)

    def test_identity_headers_carry_the_infini_kernel_name(self):
        for name, symbol in IDENTITIES.items():
            path = TOOLS / f"{symbol}.cuh"
            self.assertTrue(path.is_file(), f"missing {path}")
            self.assertIn(symbol, path.read_text(),
                          f"{name} must name its identity in-source for SASS/NVTX attribution")

    def test_identities_touch_only_the_epilogue(self):
        """Every changed line must be inside the math-warp epilogue, so no
        identity can quietly alter the producer, MMA or scheduler warps."""
        import difflib

        stock = (installed_header()).read_text().splitlines()
        for name, symbol in IDENTITIES.items():
            cand = (TOOLS / f"{symbol}.cuh").read_text().splitlines()
            for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(
                    None, stock, cand).get_opcodes():
                if tag == "equal":
                    continue
                # `accum` declaration and the epilogue both live in the math-warp
                # branch, which starts at `} else if (warp_idx < kSpecWarpStart) {`.
                start = next(i for i, ln in enumerate(stock)
                             if "warp_idx < kSpecWarpStart" in ln)
                self.assertGreater(i1, start,
                                   f"{name} changes line {i1} outside the math-warp epilogue")

    def test_diagnostic_is_not_promotable(self):
        text = (TOOLS / DIAGNOSTIC).read_text()
        self.assertIn("NEVER PROMOTABLE", text)
        self.assertIn("NUMERICALLY WRONG", text)
        self.assertNotIn("infini_kernel", text,
                         "the diagnostic must not wear a candidate name")


def installed_header() -> pathlib.Path:
    import importlib.util

    spec = importlib.util.find_spec("deep_gemm")
    return pathlib.Path(spec.origin).parent / "include/deep_gemm/impls/sm100_mqa_logits.cuh"


class TestIncludeRoots(unittest.TestCase):
    def test_stock_root_is_pristine_and_identity_root_differs_in_one_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = subprocess.run([PY, str(TOOLS / "dg_include_tree.py"), "--out", td,
                                "--variants", "v1"], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
            sys.path.insert(0, str(TOOLS))
            try:
                import dg_include_tree as t

                self.assertEqual(t.verify_root(pathlib.Path(td) / "stock", None), [])
                self.assertEqual(t.verify_root(pathlib.Path(td) / "v1", "v1"),
                                 ["impls/sm100_mqa_logits.cuh"])
            finally:
                sys.path.remove(str(TOOLS))

    def test_installed_package_is_never_written(self):
        src = (TOOLS / "dg_include_tree.py").read_text()
        self.assertIn("installed_root", src)
        # every write goes into `dest`, which is the caller's --out
        for call in ("copytree", "copyfile", "symlink"):
            for line in src.splitlines():
                if call in line and "def " not in line:
                    self.assertNotIn("installed_root() /", line.split("(")[-1].split(",")[-1])


class TestDisposition(unittest.TestCase):
    def test_measured_v2_is_no_replacement_not_invalid(self):
        # r1 gate lanes, rounded: a below-floor but bit-exact, correctly
        # dispatched candidate is an honest no-replacement.
        lanes = {"eager_leaf": [1.0224, 1.0193, 0.9914],
                 "graph_leaf": [1.021, 1.020, 1.019]}
        self.assertEqual(classify(lanes, {"v2": True}), "no-replacement")

    def test_a_winning_candidate_is_promotable(self):
        lanes = {"eager_leaf": [1.10, 1.12, 1.09], "graph_leaf": [1.11, 1.10, 1.12],
                 "region": [1.04, 1.035, 1.031]}
        self.assertEqual(classify(lanes, {"v2": True}), "external-acceptance-candidate")

    def test_non_bit_exact_is_invalid_even_when_fast(self):
        lanes = {"eager_leaf": [1.5, 1.5, 1.5], "graph_leaf": [1.5, 1.5, 1.5]}
        self.assertEqual(classify(lanes, {"v2": False}), "invalid")

    def test_one_sub_floor_series_withholds_the_win(self):
        lanes = {"eager_leaf": [1.10, 1.12, 1.0299]}
        self.assertEqual(classify(lanes, {"v2": True}), "no-replacement")

    def test_region_is_strictly_below_the_leaf_it_contains(self):
        """The structural reason the region gate cannot be cleared by a leaf
        that does not clear it first."""
        for leaf in (1.0228, 1.05, 1.0845, 1.2801):
            self.assertLess(region_from_leaf(leaf), leaf)
        self.assertLess(region_from_leaf(1.0228), FLOOR)
        # the leaf needed to drag the region to the floor
        s = LEAF_SHARE_OF_REGION
        needed = s / (1.0 / FLOOR - 1.0 + s)
        self.assertAlmostEqual(region_from_leaf(needed), FLOOR, places=9)
        self.assertAlmostEqual(needed, 1.0827, places=3)
        self.assertGreater(needed, 1.0228)   # the measured identity falls short

    def test_diagnostic_ceiling_bounds_any_epilogue_identity(self):
        """Deleting the whole FP32 epilogue measured 1.2801x. Every legal
        epilogue identity is strictly inside that, so the ceiling is what any
        future round has to beat 1.0845x within."""
        ceiling = 126.24 / 98.62
        self.assertAlmostEqual(ceiling, 1.2801, places=3)
        self.assertGreater(region_from_leaf(ceiling), FLOOR)   # not impossible
        self.assertLess(1.0228, 1.0845)                        # but v2 does not reach it


if __name__ == "__main__":
    unittest.main(verbosity=2)
