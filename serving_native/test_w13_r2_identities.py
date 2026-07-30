"""CPU-only contracts for the round-2 W13 decode identities.

These run with no GPU and no venv beyond the standard library.  They pin the
things that a later reader has to be able to trust without re-leasing a B200:

* the two round-2 knobs exist, are allowlisted, are mutually exclusive, and are
  inert at zero, so the round-1 BM16 two-SM identity is still reachable;
* the prefetch is emitted only for the named W13 entry and cannot reach the
  stock template or any other DeepGEMM caller;
* the probe's variant table never asks for a value the C++ allowlist rejects;
* the probe's four estimators match the V2 contract's definitions, including
  its refusal to score a malformed or single-order pair set.

Run: python3 serving_native/test_w13_r2_identities.py
"""

from __future__ import annotations

import importlib.util
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEEPGEMM = REPO_ROOT.parent / "deepgemm"
SGLANG = REPO_ROOT.parent / "sglang"
IMPL_HPP = DEEPGEMM / "csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp"
IMPL_CUH = DEEPGEMM / "deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh"
TMA_CUH = DEEPGEMM / "deep_gemm/include/deep_gemm/common/tma_copy.cuh"
BUILDER = SGLANG / "third_party/deepgemm_w13/build_w13_module.py"


def load_probe():
    spec = importlib.util.spec_from_file_location(
        "w13_r2_probe", HERE / "w13_r2_identity_probe.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestSourceContract(unittest.TestCase):
    """The DeepGEMM side of the round-2 identities."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.hpp = IMPL_HPP.read_text()
        cls.cuh = IMPL_CUH.read_text()
        cls.tma = TMA_CUH.read_text()

    def test_w13_config_is_a_seven_tuple(self) -> None:
        self.assertIn(
            "const std::optional<std::tuple<int, int, int, int, int, int, int>>&"
            " w13_config",
            self.hpp,
        )
        self.assertIn(
            "const auto [block_m, block_n, block_k, num_stages, cluster_n, sm_budget,\n"
            "                    prefetch_distance] = w13_config.value();",
            self.hpp,
        )

    def test_only_round_one_topologies_are_accepted(self) -> None:
        self.assertIn("DG_HOST_ASSERT(is_bm16_2sm or is_bm16_1sm);", self.hpp)
        self.assertIn("num_stages == 12 and cluster_n == 2", self.hpp)
        self.assertIn("num_stages == 11 and cluster_n == 1", self.hpp)

    def test_sm_budget_is_allowlisted_and_never_process_global(self) -> None:
        self.assertIn(
            "DG_HOST_ASSERT(sm_budget == 128 or sm_budget == 112 or\n"
            "                       sm_budget == 96 or sm_budget == 74);",
            self.hpp,
        )
        self.assertIn("DG_HOST_ASSERT(sm_budget < device_num_sms);", self.hpp)
        self.assertIn("DG_HOST_ASSERT(device_num_sms == 148", self.hpp)
        # The budget reaches the kernel through the descriptor only.
        self.assertIn(".num_sms = requested_num_sms,", self.hpp)
        self.assertNotIn("set_num_sms(", self.hpp)

    def test_prefetch_distance_is_allowlisted(self) -> None:
        self.assertIn(
            "DG_HOST_ASSERT(prefetch_distance == 0 or prefetch_distance == 12 or\n"
            "                       prefetch_distance == 16 or prefetch_distance == 24 or\n"
            "                       prefetch_distance == 32);",
            self.hpp,
        )

    def test_the_two_round_two_knobs_are_mutually_exclusive(self) -> None:
        self.assertIn(
            "DG_HOST_ASSERT(sm_budget == 0 or prefetch_distance == 0);", self.hpp
        )

    def test_zero_knobs_reproduce_the_round_one_symbol(self) -> None:
        base = 'fmt::format("infini_kernel_glm52_moe_w13_decode_em{}_bm16_{}sm",'
        self.assertIn(base, self.hpp)
        # The suffixes are appended only when the knob is non-zero.
        self.assertIn("if (sm_budget != 0)", self.hpp)
        self.assertIn('fmt::format("{}_sm{}", *kernel_symbol, sm_budget)', self.hpp)
        self.assertIn("if (prefetch_distance != 0)", self.hpp)
        self.assertIn(
            'fmt::format("{}_pf{}", *kernel_symbol, prefetch_distance)', self.hpp
        )

    def test_every_candidate_symbol_carries_the_plan_prefix(self) -> None:
        symbols = re.findall(r'"(infini_kernel_[a-z0-9_{}]*)"', self.hpp)
        self.assertTrue(symbols)
        for symbol in symbols:
            self.assertTrue(
                symbol.startswith("infini_kernel_glm52_moe_"),
                f"candidate symbol lacks the infini_kernel prefix: {symbol}",
            )

    def test_prefetch_is_emitted_only_for_the_named_entry(self) -> None:
        # The macro is defined in exactly one generated-source template: the
        # named W13 wrapper.  The stock template must not see it.
        self.assertEqual(
            self.hpp.count("#define DEEP_GEMM_W13_TMA_PREFETCH_DISTANCE {}"), 1
        )
        named = self.hpp.index("#define DEEP_GEMM_NAMED_DEVICE_WRAPPER 1")
        macro = self.hpp.index("#define DEEP_GEMM_W13_TMA_PREFETCH_DISTANCE {}")
        self.assertLess(named, macro)
        self.assertIn(
            "#if defined(DEEP_GEMM_W13_TMA_PREFETCH_DISTANCE) && "
            "(DEEP_GEMM_W13_TMA_PREFETCH_DISTANCE > 0)",
            self.cuh,
        )

    def test_prefetch_cannot_touch_the_producer_consumer_handshake(self) -> None:
        """The mechanism that broke round-2's SF-relay bypass is not in play."""
        start = self.cuh.index("#if defined(DEEP_GEMM_W13_TMA_PREFETCH_DISTANCE)")
        end = self.cuh.index("// Issue TMAs", start)
        block = self.cuh[start:end]
        for forbidden in ("barrier", "arrive", "wait", "smem_"):
            self.assertNotIn(
                forbidden,
                block,
                f"the prefetch block must not reference {forbidden!r}",
            )
        self.assertIn("tma::prefetch<BLOCK_K, kSwizzleBMode, b_dtype_t>", block)

    def test_prefetch_helper_has_no_destination_and_no_barrier(self) -> None:
        start = self.tma.index("prefetch(void const* desc_ptr")
        body = self.tma[start : self.tma.index("} // namespace deep_gemm::tma")]
        self.assertIn("SM90_TMA_LOAD_2D::PREFETCH::copy", body)
        self.assertNotIn("barrier_ptr", body)
        self.assertNotIn("smem_ptr", body)

    def test_prefetch_is_guarded_against_running_past_the_k_loop(self) -> None:
        self.assertIn(
            "if (k_block_idx + DEEP_GEMM_W13_TMA_PREFETCH_DISTANCE < num_total_k_blocks)",
            self.cuh,
        )

    def test_w13_and_w2_hotspot_entries_are_mutually_exclusive(self) -> None:
        self.assertIn(
            "DG_HOST_ASSERT(not glm52_moe_w2_decode_bm16_auto);", self.hpp
        )


class TestProbeVariantTable(unittest.TestCase):
    """The probe may only ask for values the C++ allowlist accepts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = load_probe()
        cls.hpp = IMPL_HPP.read_text()

    def _allowlist(self, symbol: str) -> set[int]:
        pattern = rf"{symbol} == (\d+)"
        return {int(value) for value in re.findall(pattern, self.hpp)}

    def test_sm_budget_variants_are_within_the_allowlist(self) -> None:
        allowed = self._allowlist("sm_budget") - {0}
        used = {config[5] for config in self.probe.I1_VARIANTS.values()}
        self.assertTrue(used)
        self.assertTrue(used <= allowed, f"{used} not within {allowed}")

    def test_prefetch_variants_are_within_the_allowlist(self) -> None:
        allowed = self._allowlist("prefetch_distance") - {0}
        used = {config[6] for config in self.probe.I2_VARIANTS.values()}
        self.assertTrue(used)
        self.assertTrue(used <= allowed, f"{used} not within {allowed}")

    def test_no_variant_combines_the_two_knobs(self) -> None:
        for name, config in {
            **self.probe.I1_VARIANTS,
            **self.probe.I2_VARIANTS,
        }.items():
            self.assertEqual(len(config), 7, name)
            self.assertTrue(config[5] == 0 or config[6] == 0, name)

    def test_the_baseline_is_the_round_one_survivor_with_both_knobs_off(self) -> None:
        self.assertEqual(self.probe.BASELINE_VARIANT, "bm16_2sm")
        self.assertEqual(
            self.probe.BASE_VARIANTS["bm16_2sm"], (16, 128, 128, 12, 2, 0, 0)
        )
        self.assertIsNone(self.probe.BASE_VARIANTS["stock"])

    def test_every_variant_keeps_the_round_one_topology(self) -> None:
        for name, config in {
            **self.probe.I1_VARIANTS,
            **self.probe.I2_VARIANTS,
        }.items():
            self.assertEqual(config[:5], (16, 128, 128, 12, 2), name)

    def test_the_frozen_abi_is_not_restated_loosely(self) -> None:
        self.assertEqual(self.probe.EXPERTS, 32)
        self.assertEqual(self.probe.SLAB, 1024)
        self.assertEqual(self.probe.HIDDEN, 6144)
        self.assertEqual(self.probe.GATE_UP, 4096)
        for decode_m, counts in self.probe.DECODE_MASK_COUNTS.items():
            self.assertEqual(len(counts), 32, decode_m)
            self.assertEqual(sum(counts), decode_m * 8, decode_m)


class TestProbeEstimators(unittest.TestCase):
    """The probe scores exactly what the V2 contract scores."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.probe = load_probe()

    @staticmethod
    def _pairs(samples: list[tuple[str, float, float]]) -> list[dict]:
        raw: list[dict] = []
        for order, reference, candidate in samples:
            values = {"reference": reference, "candidate": candidate}
            for name in (
                ("reference", "candidate")
                if order == "AB"
                else ("candidate", "reference")
            ):
                raw.append(
                    {
                        "order": order,
                        "implementation": name,
                        "latency_ms": values[name],
                    }
                )
        return raw

    def test_identity_input_scores_exactly_one(self) -> None:
        raw = self._pairs([("AB", 1.0, 1.0), ("BA", 1.0, 1.0)])
        for value in self.probe.estimates(raw).values():
            if isinstance(value, float):
                self.assertAlmostEqual(value, 1.0)

    def test_order_balanced_is_the_geometric_mean_of_ab_and_ba(self) -> None:
        raw = self._pairs([("AB", 1.2, 1.0), ("BA", 1.0, 1.25)])
        result = self.probe.estimates(raw)
        self.assertAlmostEqual(result["ab_median_speedup"], 1.2)
        self.assertAlmostEqual(result["ba_median_speedup"], 0.8)
        self.assertAlmostEqual(
            result["order_balanced_speedup"], (1.2 * 0.8) ** 0.5
        )

    def test_a_single_order_is_refused(self) -> None:
        raw = self._pairs([("AB", 1.1, 1.0), ("AB", 1.1, 1.0)])
        with self.assertRaises(Exception):
            self.probe.estimates(raw)

    def test_a_malformed_pair_is_refused(self) -> None:
        raw = self._pairs([("AB", 1.1, 1.0), ("BA", 1.0, 1.1)])
        raw[1]["implementation"] = "reference"
        with self.assertRaises(RuntimeError):
            self.probe.estimates(raw)

    def test_a_non_finite_sample_is_refused(self) -> None:
        raw = self._pairs([("AB", float("inf"), 1.0), ("BA", 1.0, 1.0)])
        with self.assertRaises(RuntimeError):
            self.probe.estimates(raw)

    def test_series_alternate_their_starting_order(self) -> None:
        self.assertEqual(self.probe.flip("AB"), "BA")
        self.assertEqual(self.probe.flip("BA"), "AB")
        self.assertEqual(self.probe.order_names("AB"), ("reference", "candidate"))
        self.assertEqual(self.probe.order_names("BA"), ("candidate", "reference"))


class TestBuilderGuards(unittest.TestCase):
    """The builder stays inside the task-local cache and discloses its floor."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.text = BUILDER.read_text()

    def test_output_must_stay_below_the_task_cache(self) -> None:
        self.assertIn("output must stay below task-local cache", self.text)
        self.assertIn("GLM52_TASK_BUILD_DIR", self.text)

    def test_the_disk_floor_deviation_is_documented_not_silent(self) -> None:
        self.assertIn("MIN_FREE_BYTES = 4 * 1024**3", self.text)
        self.assertIn("Round 1's builder refused below 8 GiB free", self.text)
        self.assertIn("disclosed in the round-2", self.text)

    def test_the_source_must_be_clean_and_pinned(self) -> None:
        self.assertIn("DeepGEMM source must be clean before materialization", self.text)
        self.assertIn("candidate is not based on the required DeepGEMM commit", self.text)
        self.assertIn("submodule identity mismatch", self.text)


if __name__ == "__main__":
    sys.exit(0 if unittest.main(exit=False, verbosity=2).result.wasSuccessful() else 1)
