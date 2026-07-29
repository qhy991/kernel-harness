from __future__ import annotations

import ast
import importlib.util
import os
import unittest
from pathlib import Path
from unittest import mock

from serving_native import audit_result, runner
from serving_native.workloads import WORKLOADS

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
SGLANG_ROOT = REPO_ROOT.parent / "sglang"
PREFILL_SOURCE = (
    SGLANG_ROOT
    / "python/sglang/jit_kernel/cutedsl_glm52_router_logit_gemm_prefill.py"
)
DSV4_GEMM_SOURCE = SGLANG_ROOT / "python/sglang/jit_kernel/dsv4/gemm.py"


class Task33WorkloadContractTest(unittest.TestCase):
    def test_exact_prefill_workload_matrix(self) -> None:
        names = {
            f"router_logit_gemm_prefill_m4096_{boundary}"
            for boundary in ("leaf", "region")
        }
        self.assertTrue(names.issubset(WORKLOADS))
        for name in names:
            workload = WORKLOADS[name]
            params = workload.params
            self.assertEqual(workload.family, "router_logit_gemm")
            self.assertEqual(workload.phase, "prefill")
            self.assertEqual(workload.execution_modes, ("eager", "cuda_graph"))
            self.assertEqual(
                (params["m"], params["n"], params["k"]),
                (4096, 256, 6144),
            )
            self.assertEqual(params["input_dtype"], "bfloat16")
            self.assertEqual(params["output_dtype"], "float32")
            self.assertEqual(params["stock_algorithm"], "cublas")
            self.assertEqual(params["minimum_pairs_per_series"], 50)
            self.assertEqual(
                params["graph_node_contract"],
                "exact_target_substitution_v1",
            )

    def test_candidate_requires_and_freezes_one_tactic(self) -> None:
        path = HERE / "candidates/router_logit_prefill_cutedsl.py"
        spec = importlib.util.spec_from_file_location("task33_missing_tactic", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(RuntimeError, "explicitly select"),
        ):
            spec.loader.exec_module(module)

        with (
            mock.patch.dict(
                os.environ,
                {
                    "TASK33_ROUTER_TACTIC": "C",
                    "TASK33_ROUTER_LAUNCH": "tvmffi",
                },
                clear=True,
            ),
            mock.patch(
                "serving_native.package_provenance.distribution_tree_record",
                side_effect=lambda name: audit_result.TASK31_DISTRIBUTION_TREES[
                    name
                ],
            ),
        ):
            loaded = runner._load_candidate(str(path))
            assert loaded is not None
            self.assertEqual(
                os.environ["SGLANG_GLM52_ROUTER_LOGIT_GEMM_PROFILE"],
                "task33-b200-cublas-prefill-v1",
            )
            self.assertEqual(
                os.environ["SGLANG_GLM52_ROUTER_LOGIT_GEMM_TACTICS"],
                "m4096=C",
            )
            self.assertEqual(
                os.environ["SGLANG_GLM52_ROUTER_PREFILL_LAUNCH"],
                "tvmffi",
            )
            self.assertEqual(os.environ["CUTE_DSL_ENABLE_TVM_FFI"], "1")
            self.assertEqual(
                os.environ["CUTE_EXPERIMENTAL_DSL_ENABLE_TVM_FFI"], "1"
            )
        self.assertEqual(
            loaded.__candidate_configuration__,
            {
                "tactic": "C",
                "launch_backend": "tvmffi",
                "stock_algorithm": "cublas",
                "distribution_trees": audit_result.TASK31_DISTRIBUTION_TREES,
            },
        )
        self.assertEqual(len(loaded.ARTIFACT_PATHS), 7)
        self.assertTrue(all(Path(item).is_file() for item in loaded.ARTIFACT_PATHS))

    def test_live_stock_contract_is_exactly_one_kernel(self) -> None:
        def profile(name: str) -> dict[str, object]:
            return {
                "captured": True,
                "kernel_identities": [name],
                "events": [
                    {
                        "name": name,
                        "device_type": "CUDA",
                        "duration_us": 1.0,
                    }
                ],
            }

        findings = audit_result.Findings()
        audit_result._audit_kernel_profiles(
            findings,
            {
                "kernel_profiles": {
                    "reference": profile(
                        "nvjet_sm100_tss_128x64_64x10_2x2_2cta_h_bz_TNT"
                    ),
                    "candidate": profile("kernel_cutlass_TgvGemm_2cta"),
                }
            },
            identity_control=False,
            exact_target_substitution=True,
            boundary="leaf",
        )
        self.assertEqual(findings.errors, [])


class Task33SourceContractTest(unittest.TestCase):
    def test_sources_parse_and_bind_two_sm_fp32(self) -> None:
        for path in (PREFILL_SOURCE, DSV4_GEMM_SOURCE):
            ast.parse(path.read_text(), filename=str(path))
        source = PREFILL_SOURCE.read_text()
        for tactic in (
            "RouterPrefillTactic(64, 64, 128, 6)",
            "RouterPrefillTactic(64, 128, 128, 7)",
            "RouterPrefillTactic(128, 64, 128, 5)",
            "RouterPrefillTactic(128, 128, 128, 4)",
        ):
            self.assertIn(tactic, source)
        for required in (
            "ROUTER_LOGIT_PREFILL_BUILD_IDENTITY",
            "ROUTER_LOGIT_DISTRIBUTION_TREES",
            "acc_dtype=cutlass.Float32",
            "dtype=torch.float32",
            "use_2cta=True",
            "use_pdl=False",
            "pdl_launch=False",
            "use_tvm_ffi_env_stream=_USE_TVM_FFI",
            "attach_args_spec_converter",
            "TVMFFIJitCompiledFunction",
            "tuple(out.stride())",
            "tuple(tactic)",
        ):
            self.assertIn(required, source)

    def test_dispatch_parser_accepts_only_named_prefill_bucket(self) -> None:
        source = DSV4_GEMM_SOURCE.read_text()
        tree = ast.parse(source)
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "_parse_router_tactics"
        )
        module = ast.Module(body=[function], type_ignores=[])
        ast.fix_missing_locations(module)
        namespace: dict[str, object] = {}
        exec(compile(module, str(DSV4_GEMM_SOURCE), "exec"), namespace)  # noqa: S102
        parser = namespace["_parse_router_tactics"]
        self.assertEqual(parser("m4096=D"), {4096: "D"})
        for invalid in ("m4096", "m4096=E", "m2048=A", "m4096=A,m4096=B"):
            with self.assertRaises(ValueError):
                parser(invalid)
        self.assertIn("_ROUTER_PREFILL_PROFILE_ID", source)
        self.assertIn(
            "cutedsl_glm52_router_logit_gemm_prefill",
            source,
        )


if __name__ == "__main__":
    unittest.main()
