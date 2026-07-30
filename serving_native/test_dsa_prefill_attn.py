"""CPU contracts for the GLM-5.2 dsa_prefill_attn (flashmla_kv) hotspot hook.

These pin the SGLang integration decisions that the GPU contract cannot: which
buckets are registered, that the op is opt-in rather than default-on, that the
prefill gate is a distinct code path from the decode gate, that an unmeasured
bucket can never be admitted, and that the promoted variant is the one the
ablation selected rather than the one decode accepted.

GPU-free: only source and config are inspected.
"""

from __future__ import annotations

import os
import re
import unittest
from pathlib import Path

SGLANG_ROOT = Path(
    os.environ.get(
        "GLM52_DSA_PREFILL_SGLANG_ROOT",
        "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-prefill-attn/sglang",
    )
)
FLASHMLA_ROOT = Path(
    os.environ.get(
        "GLM52_DSA_PREFILL_SOURCE",
        "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-prefill-attn/flashmla",
    )
)
GLM52_OPT = SGLANG_ROOT / "python/sglang/srt/layers/glm52_opt"
HARNESS = Path(__file__).resolve().parent

# The buckets that cleared graph leaf AND containing-region >= 1.03 on both
# physical B200s and both index-locality bounds, with the selected variant.
PROMOTED_M = (1024, 2048, 4096)
# Never measured, so it must fail closed no matter what the C guard accepts.
REJECTED_M = 512
SELECTED_VARIANT = "b3_b5_native_exact"


def _read(path: Path) -> str:
    return path.read_text()


class TestPrefillRegistry(unittest.TestCase):
    def test_spec_registers_only_measured_buckets(self) -> None:
        source = _read(GLM52_OPT / "registry.py")
        self.assertIn('"dsa_prefill_attn": KernelSpec(', source)
        # Close on the 4-space-indented ")," that ends the KernelSpec call, not on
        # the first "),", which would truncate at m_values=(1024, 2048, 4096),
        block = source.split('"dsa_prefill_attn": KernelSpec(', 1)[1].split("\n    ),", 1)[0]
        self.assertIn('phase="prefill"', block)
        self.assertIn('kind="dsa"', block)
        self.assertIn('implementation="hotspot_plugin"', block)
        self.assertIn("graph_only=True", block)
        m_values = re.search(r"m_values=\(([^)]*)\)", block)
        self.assertIsNotNone(m_values)
        registered = {
            int(v) for v in re.findall(r"\d+", m_values.group(1))
        }
        self.assertEqual(registered, set(PROMOTED_M))
        self.assertNotIn(
            REJECTED_M,
            registered,
            "an unmeasured bucket must fail closed to stock",
        )

    def test_prefill_lookup_branch_exists(self) -> None:
        source = _read(GLM52_OPT / "registry.py")
        self.assertIn("_hotspot_prefill_table", source)
        # The prefill branch must be reachable from lookup(), not just defined.
        lookup = source.split("def lookup(", 1)[1]
        self.assertIn('elif name == "hotspot_candidates":', lookup)
        self.assertIn("_hotspot_prefill_table()", lookup)


class TestPrefillOptIn(unittest.TestCase):
    def test_op_is_allowed_but_not_default(self) -> None:
        source = _read(GLM52_OPT / "config.py")
        default = re.search(
            r"_HOTSPOT_DEFAULT_OPS = frozenset\(\{([^}]*)\}\)", source
        )
        self.assertIsNotNone(default)
        self.assertNotIn(
            "dsa_prefill_attn",
            default.group(1),
            "a prefill op in the default set would change every decode campaign",
        )
        self.assertIn("_HOTSPOT_ALLOWED_OPS", source)
        self.assertIn(
            "unknown = normalized - _HOTSPOT_ALLOWED_OPS",
            source,
            "validation must accept the new op, otherwise selecting it raises",
        )

    def test_graph_only_env_knob_registered(self) -> None:
        source = _read(GLM52_OPT / "config.py")
        self.assertIn(
            '"dsa_prefill_attn": "SGLANG_GLM52_DSA_PREFILL_GRAPH_ONLY"', source
        )


class TestPrefillDispatchGate(unittest.TestCase):
    def test_gate_requires_extend_mode(self) -> None:
        source = _read(GLM52_OPT / "dispatch.py")
        self.assertIn("def _flashmla_prefill_hotspot_abi_matches(", source)
        gate = source.split("def _flashmla_prefill_hotspot_abi_matches(", 1)[1].split(
            "\ndef ", 1
        )[0]
        self.assertIn("if get_forward_mode() is not ForwardMode.EXTEND:", gate)
        self.assertIn('spec.phase != "prefill"', gate)
        # Buckets come from the spec so an unmeasured M can never be admitted by
        # editing the gate alone.
        self.assertIn("m in tuple(spec.m_values)", gate)
        self.assertNotIn("m in (16, 32)", gate)

    def test_decode_gate_still_requires_decode_mode(self) -> None:
        source = _read(GLM52_OPT / "dispatch.py")
        gate = source.split("def _flashmla_hotspot_abi_matches(", 1)[1].split(
            "\ndef ", 1
        )[0]
        self.assertIn("if get_forward_mode() is not ForwardMode.DECODE:", gate)
        self.assertIn("m in (16, 32)", gate)

    def test_dispatch_declines_graph_only_before_launch(self) -> None:
        source = _read(GLM52_OPT / "dispatch.py")
        body = source.split("def try_dispatch_flashmla_sparse_prefill(", 1)[1].split(
            "\ndef ", 1
        )[0]
        decline = body.index("_graph_only_declines(spec)")
        invoke = body.index("run_flashmla_sparse_prefill(")
        self.assertLess(
            decline, invoke, "eager decline must precede any provider launch"
        )
        abi = body.index("_flashmla_prefill_hotspot_abi_matches(")
        self.assertLess(decline, abi, "graph-only decline must precede the ABI check")


class TestPrefillCallSite(unittest.TestCase):
    def test_prefill_branch_passes_the_flag(self) -> None:
        source = _read(SGLANG_ROOT / "python/sglang/srt/layers/attention/dsa_backend.py")
        self.assertIn("use_glm52_hotspot_prefill=_use_glm52_prefill_hotspot", source)
        self.assertIn(
            '"dsa_prefill_attn" in glm52_config.hotspot_candidate_ops()', source
        )

    def test_provider_symbol_is_registered(self) -> None:
        source = _read(GLM52_OPT / "hotspot_provider.py")
        self.assertIn('"dsa_prefill_attn": "flashmla_sparse_prefill"', source)
        self.assertIn("def run_flashmla_sparse_prefill(", source)


class TestFrozenAbi(unittest.TestCase):
    def test_c_guard_rejects_unmeasured_buckets(self) -> None:
        source = _read(FLASHMLA_ROOT / "csrc/glm52_hotspot/prefill_api.cpp")
        self.assertIn("m == 1024 || m == 2048 || m == 4096", source)
        self.assertNotIn(str(REJECTED_M), source.split("is_supported_prefill_m", 1)[1][:200])
        # The C guard is the ABI floor, not the promotion policy: it accepts every
        # shape the contract measured, and the registry narrows from there.
        self.assertIn("kNumPages = kContextPages + 1", source)
        self.assertIn("kTopK = 2048", source)
        self.assertIn("kSoftmaxScale = 0.0625f", source)

    def test_symbols_use_the_plan_prefix(self) -> None:
        for name in (
            "dsa_prefill_identity.cu",
            "dsa_prefill_p1_consumer_scale.cu",
            "dsa_prefill_b3_b5_native_exact.cu",
        ):
            source = _read(FLASHMLA_ROOT / "csrc/glm52_hotspot" / name)
            self.assertIn("infini_kernel_glm52_dsa_prefill_attn_", source)
        api = _read(FLASHMLA_ROOT / "csrc/glm52_hotspot/prefill_api.cpp")
        self.assertIn("infini_kernel_glm52_dsa_prefill_attn_launch", api)

    def test_decode_provider_is_untouched(self) -> None:
        """The decode campaign's frozen guard must not be edited by this goal."""
        api = _read(FLASHMLA_ROOT / "csrc/glm52_hotspot/api.cpp")
        self.assertIn(
            "only exact M16 and M32 buckets are supported",
            api,
            "decode ABI guard changed; the accepted decode lane must stay frozen",
        )


class TestProviderModule(unittest.TestCase):
    def test_provider_selects_the_ablated_winner(self) -> None:
        """p1_consumer_scale is the decode winner and the prefill loser."""
        source = _read(HARNESS / "candidates/dsa_prefill_attn_provider.py")
        self.assertIn(f'"GLM52_DSA_PREFILL_VARIANT", "{SELECTED_VARIANT}"', source)

    def test_provider_declares_api_v1_and_promoted_buckets(self) -> None:
        source = _read(HARNESS / "candidates/dsa_prefill_attn_provider.py")
        self.assertIn("INFINI_KERNEL_API_VERSION = 1", source)
        self.assertIn("def flashmla_sparse_prefill(", source)
        supported = re.search(r"_SUPPORTED_M = \(([^)]*)\)", source)
        self.assertIsNotNone(supported)
        self.assertEqual(
            {int(v) for v in re.findall(r"\d+", supported.group(1))}, set(PROMOTED_M)
        )

    def test_provider_allocates_before_capture(self) -> None:
        """graph_only means an eager warmup declines, so lazy buffers never warm."""
        source = _read(HARNESS / "candidates/dsa_prefill_attn_provider.py")
        init = source.split("def initialize(", 1)[1].split("\ndef ", 1)[0]
        self.assertIn("for m in _SUPPORTED_M:", init)
        self.assertIn("_allocate(m, device)", init)

    def test_provider_refuses_to_allocate_during_capture(self) -> None:
        source = _read(HARNESS / "candidates/dsa_prefill_attn_provider.py")
        self.assertIn("torch.cuda.is_current_stream_capturing()", source)
        self.assertIn("reached capture without warm buffers", source)


class TestContractFloors(unittest.TestCase):
    def test_contract_floor_and_identity_band(self) -> None:
        source = _read(HARNESS / "dsa_prefill_attn_gpu_contract.py")
        self.assertIn("GRAPH_WIN_FLOOR = 1.03", source)
        self.assertIn("IDENTITY_BAND = (0.97, 1.03)", source)
        # A NaN-poisoned or all-zero output would make bitwise equality vacuous.
        self.assertIn("out_finite_fraction", source)
        self.assertIn("out_abs_mean", source)

    def test_contract_measures_all_three_buckets(self) -> None:
        source = _read(HARNESS / "dsa_prefill_attn_gpu_contract.py")
        self.assertIn("M_VALUES = (1024, 2048, 4096)", source)
        self.assertIn(SELECTED_VARIANT, source)
        self.assertIn('choices=["random", "shared"]', source)


if __name__ == "__main__":
    unittest.main()
