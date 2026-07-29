from __future__ import annotations

import ast
import builtins
import importlib.util
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from serving_native import audit_result, runner
from serving_native.workloads import WORKLOADS

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = REPO_ROOT.parent / "sglang"
ROUTER_SOURCE = (
    SGLANG_ROOT / "python/sglang/jit_kernel/cutedsl_glm52_router_logit_gemm.py"
)
DSV4_GEMM_SOURCE = SGLANG_ROOT / "python/sglang/jit_kernel/dsv4/gemm.py"
MOE_SOURCE = SGLANG_ROOT / "python/sglang/srt/models/deepseek_v2.py"


def _samples(ratios: list[float]) -> list[dict[str, object]]:
    rendered: list[dict[str, object]] = []
    for pair_index, ratio in enumerate(ratios):
        order = "AB" if pair_index % 2 == 0 else "BA"
        implementations = (
            ("reference", "candidate") if order == "AB" else ("candidate", "reference")
        )
        values = {"reference": ratio, "candidate": 1.0}
        for position, implementation in enumerate(implementations):
            rendered.append(
                {
                    "sequence": len(rendered),
                    "pair_index": pair_index,
                    "position": position,
                    "order": order,
                    "implementation": implementation,
                    "label": "A" if implementation == "reference" else "B",
                    "latency_ms": values[implementation],
                }
            )
    return rendered


class Task31WorkloadContractTest(unittest.TestCase):
    def test_exact_workload_matrix(self) -> None:
        names = {
            f"router_logit_gemm_decode_m{m}_{boundary}"
            for m in (16, 32)
            for boundary in ("leaf", "region")
        }
        self.assertTrue(names.issubset(WORKLOADS))
        for name in names:
            workload = WORKLOADS[name]
            params = workload.params
            self.assertEqual(workload.family, "router_logit_gemm")
            self.assertEqual(workload.execution_modes, ("eager", "cuda_graph"))
            self.assertIn(params["m"], (16, 32))
            self.assertEqual((params["n"], params["k"]), (256, 6144))
            self.assertEqual(params["input_dtype"], "bfloat16")
            self.assertEqual(params["output_dtype"], "float32")
            self.assertEqual(params["stock_algorithm"], "cublas")
            self.assertEqual(params["minimum_pairs_per_series"], 50)
            self.assertEqual(
                params["performance_estimator_contract"],
                "strict_four_estimator_every_series_1p03_v1",
            )
            self.assertEqual(
                params["graph_node_contract"],
                "exact_target_substitution_v1",
            )

    def test_cublas_freeze_precedes_import(self) -> None:
        workload = WORKLOADS["router_logit_gemm_decode_m16_leaf"]
        with mock.patch.dict(os.environ, {}, clear=False):
            runner._freeze_router_stock_algorithm(workload)
            self.assertEqual(
                os.environ["SGLANG_OPT_BF16_FP32_GEMM_ALGO"],
                "cublas",
            )

    def test_auditor_requires_recorded_cublas_freeze(self) -> None:
        findings = audit_result.Findings()
        audit_result._audit_frozen_stock_environment(
            findings,
            {"frozen_environment": {}},
            {"stock_algorithm": "cublas"},
        )
        self.assertTrue(
            any("frozen cublas" in error for error in findings.errors)
        )

    def test_candidate_without_explicit_tactic_aborts_before_import(self) -> None:
        path = HERE / "candidates/router_logit_cutedsl.py"
        spec = importlib.util.spec_from_file_location("task31_candidate_test", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(RuntimeError, "explicitly select"),
        ):
            spec.loader.exec_module(module)

    def test_candidate_freezes_and_records_explicit_tactic(self) -> None:
        path = HERE / "candidates/router_logit_cutedsl.py"
        spec = importlib.util.spec_from_file_location(
            "task31_candidate_config_test",
            path,
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        with (
            mock.patch.dict(os.environ, {"TASK31_ROUTER_TACTIC": "C"}),
            mock.patch(
                "serving_native.package_provenance.distribution_tree_record",
                side_effect=lambda name: audit_result.TASK31_DISTRIBUTION_TREES[
                    name
                ],
            ),
        ):
            spec.loader.exec_module(module)
        self.assertEqual(
            module.CANDIDATE_CONFIGURATION,
            {
                "tactic": "C",
                "stock_algorithm": "cublas",
                "distribution_trees": audit_result.TASK31_DISTRIBUTION_TREES,
            },
        )
        self.assertEqual(len(module.ARTIFACT_PATHS), 6)
        self.assertTrue(all(Path(item).is_file() for item in module.ARTIFACT_PATHS))

    def test_fifty_pair_contract_is_fail_closed(self) -> None:
        workload = WORKLOADS["router_logit_gemm_decode_m16_leaf"]
        findings = audit_result.Findings()
        audit_result._audit_minimum_pairs(
            findings,
            {
                "family": workload.family,
                "params": dict(workload.params),
            },
            {"repeat": 49},
        )
        self.assertTrue(
            any(
                "below 50 alternating pairs" in error
                for error in findings.errors
            )
        )

    def test_leaf_eager_auditor_rejects_extra_kernel(self) -> None:
        def profile(names: list[str]) -> dict[str, object]:
            return {
                "captured": True,
                "kernel_identities": sorted(set(names)),
                "events": [
                    {
                        "name": name,
                        "device_type": "CUDA",
                        "duration_us": 1.0,
                    }
                    for name in names
                ],
            }

        findings = audit_result.Findings()
        audit_result._audit_kernel_profiles(
            findings,
            {
                "kernel_profiles": {
                    "reference": profile(["cublas_gemm"]),
                    "candidate": profile(["router_tcgen05", "copy_helper"]),
                }
            },
            identity_control=False,
            exact_target_substitution=True,
            boundary="leaf",
        )
        self.assertTrue(
            any("exactly one GEMM event" in error for error in findings.errors)
        )


class Task31EstimatorContractTest(unittest.TestCase):
    def test_runner_and_auditor_close_independently(self) -> None:
        raw = _samples([1.05, 1.04, 1.06, 1.05])
        generated = runner._performance_estimates(raw)
        recomputed = audit_result._recompute_performance_estimates(raw)
        self.assertEqual(generated, recomputed)
        self.assertTrue(runner._four_estimator_gate_passes(generated))
        self.assertTrue(audit_result._four_estimator_gate_passes(recomputed))

    def test_ba_stratum_failure_cannot_be_hidden_by_pooled_median(self) -> None:
        raw = _samples([1.20, 1.00, 1.20, 1.00])
        estimates = runner._performance_estimates(raw)
        paired_median = sorted(
            sample["latency_ms"]
            for sample in raw
            if sample["implementation"] == "reference"
        )
        self.assertGreater(estimates["pooled_speedup"], 1.03)
        self.assertGreater(estimates["order_balanced_speedup"], 1.03)
        self.assertGreater(estimates["ab_median_speedup"], 1.03)
        self.assertLess(estimates["ba_median_speedup"], 1.03)
        self.assertGreater(sum(paired_median) / len(paired_median), 1.03)
        self.assertFalse(runner._four_estimator_gate_passes(estimates))
        self.assertFalse(audit_result._four_estimator_gate_passes(estimates))

    def test_nonfinite_latency_is_rejected(self) -> None:
        raw = _samples([1.05, 1.05, 1.05, 1.05])
        raw[0]["latency_ms"] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            runner._performance_estimates(raw)
        with self.assertRaisesRegex(ValueError, "invalid"):
            audit_result._recompute_performance_estimates(raw)


class Task31SourceContractTest(unittest.TestCase):
    def _load_gemm_function(self, function_name: str, namespace: dict) -> object:
        tree = ast.parse(DSV4_GEMM_SOURCE.read_text())
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == function_name
        )
        module = ast.Module(
            body=[
                ast.ImportFrom(
                    module="__future__",
                    names=[ast.alias(name="annotations")],
                    level=0,
                ),
                function,
            ],
            type_ignores=[],
        )
        ast.fix_missing_locations(module)
        exec(  # noqa: S102 - execute only the audited local AST function.
            compile(module, str(DSV4_GEMM_SOURCE), "exec"),
            namespace,
        )
        return namespace[function_name]

    def test_sources_parse(self) -> None:
        for path in (ROUTER_SOURCE, DSV4_GEMM_SOURCE, MOE_SOURCE):
            ast.parse(path.read_text(), filename=str(path))

    def test_bounded_one_sm_fp32_tactics(self) -> None:
        source = ROUTER_SOURCE.read_text()
        for tactic in (
            "RouterTactic(64, 8, 128, 8)",
            "RouterTactic(64, 16, 128, 8)",
            "RouterTactic(64, 32, 128, 6)",
            "RouterTactic(128, 8, 128, 6)",
        ):
            self.assertIn(tactic, source)
        self.assertIn("dtype=torch.float32", source)
        self.assertIn("acc_dtype=cutlass.Float32", source)
        self.assertIn("use_2cta=False", source)
        self.assertIn("use_pdl=False", source)
        self.assertIn("pdl_launch=False", source)
        self.assertIn(
            "cta_group = tcgen05.CtaGroup.ONE",
            (SGLANG_ROOT / "python/sglang/jit_kernel/cutedsl_bf16_gemm.py").read_text(),
        )
        probe_source = (HERE / "task31_probe.py").read_text()
        self.assertIn("lowest-expert-ID order", probe_source)
        self.assertIn('"output_poison_replayed"', probe_source)

    def test_cache_key_binds_output_layout_sm_and_build(self) -> None:
        source = ROUTER_SOURCE.read_text()
        for required in (
            "ROUTER_LOGIT_BUILD_IDENTITY",
            "ROUTER_LOGIT_CUTLASS_DSL_VERSION",
            "get_device_sm()",
            "str(out.dtype)",
            "tuple(out.stride())",
            "tactic_id",
            "tuple(tactic)",
        ):
            self.assertIn(required, source)

    def test_router_callsite_is_narrow_and_fail_closed(self) -> None:
        gemm_source = DSV4_GEMM_SOURCE.read_text()
        model_source = MOE_SOURCE.read_text()
        self.assertIn("def router_linear_bf16_fp32(", gemm_source)
        self.assertIn("tuple(router_weight.shape) != (256, 6144)", gemm_source)
        self.assertIn('_linear_bf16_fp32_algo != "cublas"', gemm_source)
        self.assertIn("hidden_states.storage_offset() != 0", gemm_source)
        self.assertIn("hidden_states.data_ptr() % 32", gemm_source)
        self.assertIn("get_device_capability(hidden_states.device) != (10, 0)", gemm_source)
        self.assertNotIn(
            "try:", gemm_source.split("def router_linear_bf16_fp32(", 1)[1]
        )
        self.assertIn(
            "logits = router_linear_bf16_fp32(hidden_states, self.weight)",
            model_source,
        )
        self.assertIn(
            "return linear_bf16_fp32(hidden_states, self.weight)",
            model_source,
        )

    def test_tactic_profile_parser_rejects_ambiguous_input(self) -> None:
        parser = self._load_gemm_function("_parse_router_tactics", {})
        self.assertEqual(parser("m16=A,m32=C"), {16: "A", 32: "C"})
        for invalid in ("m16", "m16=Z", "m16=A,m16=B", "m8=A"):
            with self.assertRaises(ValueError):
                parser(invalid)

    def test_candidate_failure_propagates_without_stock_after_selection(self) -> None:
        class FakeTensor:
            dtype = "bf16"
            shape = (16, 6144)
            is_cuda = True
            device = "cuda:0"

            @staticmethod
            def dim() -> int:
                return 2

            @staticmethod
            def stride() -> tuple[int, int]:
                return (6144, 1)

            @staticmethod
            def storage_offset() -> int:
                return 0

            @staticmethod
            def data_ptr() -> int:
                return 0x1000

        class FakeWeight(FakeTensor):
            shape = (256, 6144)

        stock_calls: list[object] = []
        namespace = {
            "torch": SimpleNamespace(
                Tensor=object,
                bfloat16="bf16",
                cuda=SimpleNamespace(get_device_capability=lambda _device: (10, 0)),
            ),
            "_router_tactics": {16: "A"},
            "_linear_bf16_fp32_algo": "cublas",
            "linear_bf16_fp32": lambda x, weight: stock_calls.append((x, weight)),
        }
        dispatch = self._load_gemm_function(
            "router_linear_bf16_fp32",
            namespace,
        )
        original_import = builtins.__import__

        def fail_candidate_import(
            name, globals=None, locals=None, fromlist=(), level=0
        ):
            if name == "sglang.jit_kernel.cutedsl_glm52_router_logit_gemm":
                raise ImportError("synthetic candidate import failure")
            return original_import(name, globals, locals, fromlist, level)

        with (
            mock.patch("builtins.__import__", side_effect=fail_candidate_import),
            self.assertRaisesRegex(ImportError, "synthetic candidate"),
        ):
            dispatch(FakeTensor(), FakeWeight())
        self.assertEqual(stock_calls, [])

    def test_configured_wrong_sm_aborts_before_candidate_import(self) -> None:
        class FakeTensor:
            dtype = "bf16"
            shape = (16, 6144)
            is_cuda = True
            device = "cuda:0"

            @staticmethod
            def dim() -> int:
                return 2

            @staticmethod
            def stride() -> tuple[int, int]:
                return (6144, 1)

            @staticmethod
            def storage_offset() -> int:
                return 0

            @staticmethod
            def data_ptr() -> int:
                return 0x1000

        class FakeWeight(FakeTensor):
            shape = (256, 6144)

        namespace = {
            "torch": SimpleNamespace(
                Tensor=object,
                bfloat16="bf16",
                cuda=SimpleNamespace(get_device_capability=lambda _device: (9, 0)),
            ),
            "_router_tactics": {16: "A"},
            "_linear_bf16_fp32_algo": "cublas",
            "linear_bf16_fp32": lambda _x, _weight: self.fail("stock was called"),
        }
        dispatch = self._load_gemm_function(
            "router_linear_bf16_fp32",
            namespace,
        )
        original_import = builtins.__import__

        def forbid_candidate_import(
            name, globals=None, locals=None, fromlist=(), level=0
        ):
            if name == "sglang.jit_kernel.cutedsl_glm52_router_logit_gemm":
                self.fail("candidate imported before SM eligibility check")
            return original_import(name, globals, locals, fromlist, level)

        with (
            mock.patch("builtins.__import__", side_effect=forbid_candidate_import),
            self.assertRaisesRegex(RuntimeError, "SM100"),
        ):
            dispatch(FakeTensor(), FakeWeight())

    def test_unsupported_bucket_selects_stock_before_candidate_import(self) -> None:
        class FakeTensor:
            dtype = "bf16"
            shape = (8, 6144)

            @staticmethod
            def dim() -> int:
                return 2

            @staticmethod
            def stride() -> tuple[int, int]:
                return (6144, 1)

        class FakeWeight(FakeTensor):
            shape = (256, 6144)

        sentinel = object()
        namespace = {
            "torch": SimpleNamespace(Tensor=object, bfloat16="bf16"),
            "_router_tactics": {16: "A"},
            "_linear_bf16_fp32_algo": "cublas",
            "linear_bf16_fp32": lambda _x, _weight: sentinel,
        }
        dispatch = self._load_gemm_function(
            "router_linear_bf16_fp32",
            namespace,
        )
        self.assertIs(dispatch(FakeTensor(), FakeWeight()), sentinel)


if __name__ == "__main__":
    unittest.main()
