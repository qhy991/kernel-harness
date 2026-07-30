"""CPU contract tests for the round-2 "up" W13 L2 epilogue identity.

Three separate places pin W13 identity in this tree — the runner-side
`w13_runtime.py`, the result auditor `audit_result.py`, and the SGLang
provider's `DEFAULT_SOURCE_IDENTITY`. Any one of them left stale fails closed
and burns a GPU lease, so they are checked against each other here, on CPU,
before anything is measured.

The tests also pin the meaning of the sixth `w13_config` element. The round-2
PTX lineage used that slot for an SF-relay-bypass experiment that was rejected
on a `synccheck` missing-wait; this branch does not carry that DeepGEMM commit
and uses the same slot for the L2 epilogue-store policy. One encoding must not
mean two things, so no `r2_*`/sfbypass variant may survive anywhere here.
"""

from __future__ import annotations

import ast
import unittest
from pathlib import Path

from serving_native import audit_result
from serving_native.w13_runtime import (
    BASE_COMMIT,
    CANDIDATE_COMMIT,
    CANDIDATE_DIFF_SHA256,
    CANDIDATE_IDENTITIES,
    CANDIDATE_TREE_SHA256,
    PROVIDER_FILENAMES,
    STOCK_TREE_SHA256,
    VARIANT_CONFIGS,
)

HARNESS_ROOT = Path(__file__).resolve().parents[1]
SGLANG_ROOT = HARNESS_ROOT.parent / "sglang"
DEEPGEMM_ROOT = HARNESS_ROOT.parent / "deepgemm"
PROVIDER_DIR = SGLANG_ROOT / "third_party" / "deepgemm_w13"

CONTROL = (16, 128, 128, 12, 2, 0)
L2EP = (16, 128, 128, 12, 2, 1)


class W13UpL2EpilogueContract(unittest.TestCase):
    def test_sixth_config_element_means_exactly_one_thing(self) -> None:
        self.assertEqual(VARIANT_CONFIGS["bm16_2sm"], CONTROL)
        self.assertEqual(VARIANT_CONFIGS["bm16_1sm"], (16, 128, 128, 11, 1, 0))
        self.assertEqual(VARIANT_CONFIGS["up_l2ep"], L2EP)
        # Exactly one variant may set the policy bit, and it is the L2 identity.
        setting = {name for name, cfg in VARIANT_CONFIGS.items() if cfg[5] == 1}
        self.assertEqual(setting, {"up_l2ep"})

    def test_no_rejected_sf_relay_bypass_variant_survives(self) -> None:
        for name in VARIANT_CONFIGS:
            self.assertNotIn("sfbypass", name)
            self.assertFalse(name.startswith("r2_"))
        for path in (
            HARNESS_ROOT / "serving_native" / "w13_runtime.py",
            HARNESS_ROOT / "serving_native" / "audit_result.py",
        ):
            text = path.read_text()
            self.assertNotIn("sfbypass", text, f"{path.name} still maps a bypass variant")
            self.assertNotIn(
                "e29df03e8fc401fcf4a25d5dfd2de51d1a55f73a",
                text,
                f"{path.name} still admits the rejected SF-bypass commit",
            )
        self.assertFalse(
            sorted(PROVIDER_DIR.glob("provider_r2_*")),
            "a rejected round-2 provider module was carried into this branch",
        )

    def test_every_variant_has_a_provider_module_that_exists(self) -> None:
        self.assertEqual(set(PROVIDER_FILENAMES), set(VARIANT_CONFIGS))
        for variant, filename in PROVIDER_FILENAMES.items():
            path = PROVIDER_DIR / filename
            self.assertTrue(path.is_file(), f"{variant} -> missing {filename}")

    def test_l2ep_provider_declares_the_policy_config_and_identity(self) -> None:
        module = ast.parse((PROVIDER_DIR / "provider_up_l2ep.py").read_text())
        configs, infos = [], []
        for node in ast.walk(module):
            if isinstance(node, ast.keyword) and node.arg == "config":
                configs.append(ast.literal_eval(node.value))
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "PROVIDER_INFO" for t in node.targets
            ):
                infos.append(
                    {
                        k.value: v.value
                        for k, v in zip(node.value.keys, node.value.values)
                        if isinstance(v, ast.Constant)
                    }
                )
        self.assertEqual(configs, [L2EP])
        self.assertEqual(len(infos), 1)
        self.assertEqual(
            infos[0]["name"], "infini_kernel_glm52_moe_w13_decode_up_l2ep"
        )
        self.assertEqual(infos[0]["build_id"], "up-l2ep-bm16-2sm-stage12-api-v1")
        # The control provider must keep the policy bit clear.
        control = ast.parse((PROVIDER_DIR / "provider_bm16_2sm.py").read_text())
        control_configs = [
            ast.literal_eval(node.value)
            for node in ast.walk(control)
            if isinstance(node, ast.keyword) and node.arg == "config"
        ]
        self.assertEqual(control_configs, [CONTROL])

    def test_all_three_identity_pins_agree(self) -> None:
        provider_common = (PROVIDER_DIR / "provider_common.py").read_text()
        for value in (
            BASE_COMMIT,
            CANDIDATE_COMMIT,
            CANDIDATE_DIFF_SHA256,
            STOCK_TREE_SHA256,
            CANDIDATE_TREE_SHA256,
        ):
            self.assertIn(value, provider_common, "provider identity pin is stale")
        self.assertEqual(audit_result.W13_BASE_COMMIT, BASE_COMMIT)
        self.assertEqual(audit_result.W13_CANDIDATE_COMMIT, CANDIDATE_COMMIT)
        self.assertEqual(audit_result.W13_DIFF_SHA256, CANDIDATE_DIFF_SHA256)
        self.assertEqual(audit_result.W13_STOCK_TREE_SHA256, STOCK_TREE_SHA256)
        self.assertEqual(audit_result.W13_CANDIDATE_TREE_SHA256, CANDIDATE_TREE_SHA256)
        self.assertEqual(
            set(audit_result.W13_CANDIDATE_IDENTITIES), set(CANDIDATE_IDENTITIES)
        )
        self.assertEqual(set(CANDIDATE_IDENTITIES), {CANDIDATE_COMMIT})
        self.assertEqual(
            CANDIDATE_IDENTITIES[CANDIDATE_COMMIT]["candidate_diff_sha256"],
            CANDIDATE_DIFF_SHA256,
        )
        self.assertEqual(
            CANDIDATE_IDENTITIES[CANDIDATE_COMMIT]["candidate_source_tree_sha256"],
            CANDIDATE_TREE_SHA256,
        )

    def test_provider_manifest_points_at_this_task_cache(self) -> None:
        text = (PROVIDER_DIR / "provider_common.py").read_text()
        self.assertIn("cache/moe_up_proj_decode_r2/", text)
        self.assertNotIn("cache/moe_w13_decode/", text)


class W13UpL2EpilogueDeepGemmSource(unittest.TestCase):
    """The device delta must be inert unless the identity explicitly asks."""

    def setUp(self) -> None:
        self.impl = (
            DEEPGEMM_ROOT
            / "csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp"
        ).read_text()
        self.epilogue = (
            DEEPGEMM_ROOT
            / "deep_gemm/include/deep_gemm/epilogue/sm100_store_cd_swap_ab.cuh"
        ).read_text()
        self.tma = (
            DEEPGEMM_ROOT / "deep_gemm/include/deep_gemm/ptx/tma.cuh"
        ).read_text()

    def test_policy_element_is_validated_and_only_zero_or_one(self) -> None:
        self.assertIn(
            "DG_HOST_ASSERT(l2_epilogue_policy == 0 or l2_epilogue_policy == 1)",
            self.impl,
        )

    def test_symbol_is_distinct_and_keeps_the_infini_kernel_prefix(self) -> None:
        self.assertIn(
            '"infini_kernel_glm52_moe_w13_decode_em{}_bm16_{}sm{}"', self.impl
        )
        self.assertIn('l2_epilogue_policy == 1 ? "_l2ep" : ""', self.impl)

    def test_define_is_emitted_only_for_the_policy_identity(self) -> None:
        self.assertIn('"#define DEEP_GEMM_W13_L2_EPILOGUE_POLICY 1" : ""', self.impl)

    def test_flag_off_generated_source_is_byte_identical_to_round_one(self) -> None:
        """The policy substitution must add nothing at all when it is off.

        The named-entry template gained a leading `{}` that expands to the
        `#define` only for the identity that asked. With the flag clear it
        expands to the empty string, so the emitted source -- and therefore the
        cubin and SASS -- is exactly what round 1 produced. Anything else would
        silently re-key the JIT cache for the standing candidate.
        """
        import subprocess

        round_one = subprocess.check_output(
            [
                "git", "-C", str(DEEPGEMM_ROOT), "show",
                "87e0359:csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp",
            ],
            text=True,
        )
        marker = "#define DEEP_GEMM_NAMED_DEVICE_WRAPPER 1"
        self.assertIn('return fmt::format(R"(\n' + marker, round_one)
        self.assertIn('return fmt::format(R"({}\n' + marker, self.impl)

    def test_epilogue_default_path_is_untouched(self) -> None:
        # The hinted store is reachable only behind the macro-derived constant,
        # and the stock CUTLASS store remains the fallback for everyone else.
        self.assertIn("#if defined(DEEP_GEMM_W13_L2_EPILOGUE_POLICY)", self.epilogue)
        self.assertIn("constexpr bool kW13L2EpilogueEvictLast = true;", self.epilogue)
        self.assertIn("constexpr bool kW13L2EpilogueEvictLast = false;", self.epilogue)
        self.assertIn("kW13L2EpilogueEvictLast", self.epilogue)
        self.assertIn("cute::SM90_TMA_STORE_2D", self.epilogue)
        self.assertIn("cute::TMA::CacheHintSm100::EVICT_LAST", self.epilogue)

    def test_hinted_store_is_the_same_instruction_plus_a_qualifier(self) -> None:
        self.assertIn(
            "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint",
            self.tma,
        )
        # No extra launch, allocation, barrier or wait is introduced.
        helper = self.tma[self.tma.index("tma_store_2d_with_hint") :]
        helper = helper[: helper.index("\n}\n") + 3]
        for forbidden in ("mbarrier", "cp.async.bulk.wait_group", "malloc", "__syncthreads"):
            self.assertNotIn(forbidden, helper)

    def test_loads_keep_the_stock_eviction_policy(self) -> None:
        # The probe measured `evict_first` on the zero-reuse read stream as worth
        # a further 0.05%, while the activation tile genuinely is reused across
        # n-blocks. The identity therefore touches the store only.
        tma_copy = (
            DEEPGEMM_ROOT / "deep_gemm/include/deep_gemm/common/tma_copy.cuh"
        ).read_text()
        self.assertNotIn("EVICT_FIRST", tma_copy)
        self.assertNotIn("DEEP_GEMM_W13_L2_EPILOGUE_POLICY", tma_copy)


if __name__ == "__main__":
    unittest.main()
