"""GPU-free adversarial tests for the task-27 graph-only bundle policy."""

from __future__ import annotations

import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location(
    "task27_analyze_bundle",
    HERE / "analyze_bundle.py",
)
assert SPEC is not None and SPEC.loader is not None
ANALYZER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYZER)
VERIFY_SPEC = importlib.util.spec_from_file_location(
    "task27_verify_frozen_cache",
    HERE / "verify_frozen_cache.py",
)
assert VERIFY_SPEC is not None and VERIFY_SPEC.loader is not None
VERIFY_CACHE = importlib.util.module_from_spec(VERIFY_SPEC)
VERIFY_SPEC.loader.exec_module(VERIFY_CACHE)

MANGLED_PREFIX = (
    "_ZN9deep_gemm28sm100_fp8_fp4_gemm_1d1d_implI"
    "LN4cute4UMMA5MajorE0ELS3_0ELj128ELj128ELj128ELj"
)
MANGLED_SUFFIX = (
    "ELj16ELj128ELj128ELj1ELj128ELj128ELj128ELj12"
    "ELj128ELj128ELj2ELb1ELj148ELb1ELb1ELNS_8GemmTypeE0"
    "ELb0EN7cutlass12float_e4m3_tES6_NS5_10bfloat16_tE"
    "NS_8epilogue9transform16EpilogueIdentityEEEvPijjj"
    "14CUtensorMap_stSC_SC_SC_SC_"
)
DYNAMIC_NK = f"{MANGLED_PREFIX}0ELj0ELj0{MANGLED_SUFFIX}"
COMPILED_NK = f"{MANGLED_PREFIX}0ELj6144ELj16384{MANGLED_SUFFIX}"
DEMANGLED_PREFIX = (
    "void deep_gemm::sm100_fp8_fp4_gemm_1d1d_impl<"
    "(cute::UMMA::Major)0, (cute::UMMA::Major)0, "
)
DEMANGLED_SUFFIX = (
    "16u, 128u, 128u, 1u, 128u, 128u, 128u, 12u, "
    "128u, 128u, 2u, true, 148u, true, true, "
    "(deep_gemm::GemmType)0, false, cutlass::float_e4m3_t, "
    "cutlass::float_e4m3_t, cutlass::bfloat16_t, "
    "deep_gemm::epilogue::transform::EpilogueIdentity>"
    "(int*, unsigned int, unsigned int, unsigned int, "
    "CUtensorMap_st, CUtensorMap_st, CUtensorMap_st, "
    "CUtensorMap_st, CUtensorMap_st)"
)
DEMANGLED_DYNAMIC_NK = (
    f"{DEMANGLED_PREFIX}128u, 128u, 128u, 0u, 0u, 0u, "
    f"{DEMANGLED_SUFFIX}"
)
DEMANGLED_COMPILED_NK = (
    f"{DEMANGLED_PREFIX}128u, 128u, 128u, 0u, 6144u, 16384u, "
    f"{DEMANGLED_SUFFIX}"
)


def _event(kernel: str) -> dict:
    return {
        "name": kernel,
        "duration_us": 1.0,
        "device_type": "DeviceType.CUDA",
    }


def _capture(implementation: str, kernel: str) -> dict:
    return {
        "implementation": implementation,
        "node_count": 1,
        "node_type_counts": {"CU_GRAPH_NODE_TYPE_KERNEL": 1},
        "forbidden_nodes": [],
        "kernel_identities": [kernel],
        "nodes": [_graph_node(0, kernel)],
    }


def _graph_series(index: int, candidate_kernel: str = COMPILED_NK) -> dict:
    return {
        "series_index": index,
        "graph": {
            "captures": [
                _capture("reference", DYNAMIC_NK),
                _capture("candidate", candidate_kernel),
                _capture("candidate", candidate_kernel),
                _capture("reference", DYNAMIC_NK),
            ]
        },
    }


def _timing_series(index: int, ab_speedup: float, ba_speedup: float) -> dict:
    raw_samples = []
    for pair_index, (order, speedup) in enumerate(
        (("AB", ab_speedup), ("BA", ba_speedup))
    ):
        implementations = (
            ("reference", "candidate")
            if order == "AB"
            else ("candidate", "reference")
        )
        latencies = {"reference": speedup, "candidate": 1.0}
        for position, implementation in enumerate(implementations):
            raw_samples.append(
                {
                    "sequence": len(raw_samples),
                    "pair_index": pair_index,
                    "position": position,
                    "order": order,
                    "implementation": implementation,
                    "latency_ms": latencies[implementation],
                }
            )
    return {
        "series_index": index,
        "raw_ordered_samples": raw_samples,
        "median_speedup": (ab_speedup + ba_speedup) / 2.0,
    }


def _comparison(*, exact: bool) -> dict[str, Any]:
    return {
        "exact": exact,
        "allclose": exact,
        "finite": True,
        "shape_equal": True,
        "dtype_equal": True,
        "max_abs": 0.0 if exact else 1.0,
        "max_rel": 0.0 if exact else 1.0,
    }


def _jit_delta(phase: str) -> dict[str, Any]:
    return {
        "phase": phase,
        "clean": True,
        "new_imports": [],
        "new_shared_objects": [],
        "cache_changes": [],
        "candidate_artifact_changes": [],
    }


def _graph_node(index: int, kernel: str) -> dict[str, Any]:
    return {
        "index": index,
        "type": "CU_GRAPH_NODE_TYPE_KERNEL",
        "kernel": kernel,
        "grid": [1, 1, 1],
        "block": [128, 1, 1],
        "shared_memory_bytes": 0,
    }


def _runtime_graph() -> dict[str, Any]:
    nodes = [_graph_node(0, "quant_kernel"), _graph_node(1, COMPILED_NK)]
    return {
        "node_count": len(nodes),
        "nodes": nodes,
        "node_type_counts": ANALYZER.graph_node_type_counts(nodes),
        "kernel_identities": ANALYZER.graph_kernel_identities(nodes),
        "forbidden_nodes": ANALYZER.graph_forbidden_nodes(nodes),
    }


def _kernel_source(dimensions: tuple[int, int, int]) -> str:
    m, n, k = dimensions
    return f"""\
#include <deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh>
static void instantiate() {{
  auto ptr = &sm100_fp8_fp4_gemm_1d1d_impl<
    cute::UMMA::Major::K, cute::UMMA::Major::K, 128,
    128, 128, {m}, {n}, {k}, 16, 128>;
}}
"""


class RouteFixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.task_cache_root = root / "task-cache"
        deep_cache = self.task_cache_root / "deepgemm"
        deep_cache.mkdir(parents=True)
        (self.task_cache_root / "triton").mkdir()
        (self.task_cache_root / "torch_extensions").mkdir()
        self.install_root = root / "site-packages" / "deep_gemm"
        self.install_root.mkdir(parents=True)
        (self.install_root / "__init__.py").write_text("# fixture\n")
        (self.install_root / "VERSION").write_text("0.1.4")
        (self.install_root / "_C.so").write_bytes(b"fixture-so")
        self.expected_so_sha256 = ANALYZER._sha256(
            self.install_root / "_C.so"
        )
        torch_path = root / "torch.py"
        sglang_path = root / "sglang.py"
        python_path = root / "python"
        torch_path.write_text("# fixture\n")
        sglang_path.write_text("# fixture\n")
        python_path.write_text("# fixture\n")
        self.python_path = python_path

        self.cache_records = {}
        for role, key, dimensions in (
            ("dynamic_nk", "a" * 32, (0, 0, 0)),
            ("compiled_nk", "b" * 32, (0, 6144, 16384)),
        ):
            directory = (
                deep_cache
                / "cache"
                / f"kernel.sm100_fp8_fp4_gemm_1d1d.{key}"
            )
            directory.mkdir(parents=True)
            source = directory / "kernel.cu"
            cubin = directory / "kernel.cubin"
            source.write_text(_kernel_source(dimensions))
            cubin.write_bytes(f"{role}-cubin".encode())
            self.cache_records[role] = {
                "role": role,
                "cache_key": key,
                "compiled_dims": list(dimensions),
                "directory": str(directory.resolve()),
                "source": ANALYZER._file_record(source),
                "cubin": ANALYZER._file_record(cubin),
            }

        environment = {
            "CUDA_VISIBLE_DEVICES": "2",
            **ANALYZER._expected_environment_values(self.task_cache_root),
        }
        buckets = {}
        for m in (16, 32):
            eager = {
                "direct_hit_count": 0,
                "compiled_nk_hit_count": 0,
                "postquant_fallback_hit_count": 0,
                "stock_apply_call_count": 1,
                "candidate_apply_call_count": 1,
                "stock_callable_identity": True,
                "output": _comparison(exact=True),
                "post_capture_counts": {
                    "direct_hit_count": 0,
                    "compiled_nk_hit_count": 0,
                    "postquant_fallback_hit_count": 0,
                },
                "post_capture_stock_apply_call_count": 0,
                "post_capture_candidate_apply_call_count": 1,
                "post_capture_output": _comparison(exact=True),
            }
            graph = {
                "direct_hit_count": 1,
                "compiled_nk_hit_count": 1,
                "postquant_fallback_hit_count": 0,
                "stock_fallback_hit_count": 0,
                "armed_count": 1,
                "armed_callable_identity": True,
                "runner_restored": True,
                "jit_state": _jit_delta(f"M{m}:graph_capture"),
                "graph": _runtime_graph(),
                "stream_id": 100 + m,
                "default_stream_id": 0,
                "non_default_stream": True,
                "input_data_ptr": 1000 + m,
                "output_data_ptr": 2000 + m,
                "replay": {
                    "poison_visible_before_original": True,
                    "original_output": _comparison(exact=True),
                    "input_mutation_changed_oracle": True,
                    "input_mutation_oracle": _comparison(exact=False),
                    "poison_visible_before_mutated": True,
                    "mutated_output": _comparison(exact=True),
                    "poison_visible_before_restored": True,
                    "restored_output": _comparison(exact=True),
                    "allocation": {
                        "baseline_bytes": 4096,
                        "live_delta_bytes": 0,
                        "peak_delta_bytes": 0,
                    },
                },
            }
            buckets[str(m)] = {
                "shape": {"m": m, "n": 6144, "k": 16384},
                "packed_tensors": {
                    "input_bf16": {
                        "shape": [m, 16384],
                        "stride": [16384, 1],
                        "dtype": "torch.bfloat16",
                        "device": "cuda:0",
                        "data_ptr": 10_000 + m,
                        "contiguous": True,
                    },
                    "weight_fp8": {
                        "shape": [6144, 16384],
                        "stride": [16384, 1],
                        "dtype": "torch.float8_e4m3fn",
                        "device": "cuda:0",
                        "data_ptr": 20_000 + m,
                        "contiguous": True,
                    },
                    "weight_scale": {
                        "shape": [6144, 32],
                        "stride": [1, 6144],
                        "dtype": "torch.int32",
                        "device": "cuda:0",
                        "data_ptr": 30_000 + m,
                        "contiguous": False,
                    },
                },
                "shared_tensor_identity": True,
                "resting_runner_is_exact_stock": True,
                "eager": eager,
                "graph_capture": graph,
                "pass": True,
            }

        frozen_cache_files = {
            str(path.relative_to(self.task_cache_root)): ANALYZER._file_record(
                path
            )
            for path in sorted(self.task_cache_root.rglob("*"))
            if path.is_file()
        }
        self.route = {
            "schema": ANALYZER.RUNTIME_SCHEMA,
            "policy": "graph_only",
            "repositories": {
                "kernel_harness": {},
                "sglang": {},
            },
            "scheduler_lock": {
                "wrapper": str(ANALYZER.SCHEDULER_WRAPPER),
                "visible_gpu": "2",
                "expected_lock": str(
                    (ANALYZER.GPU_LOCK_ROOT / "gpu2.lock").resolve()
                ),
                "inherited_lock_fds": [10],
                "independent_probe_blocked": True,
                "pass": True,
            },
            "environment": environment,
            "imports": {
                "python_executable": {
                    "raw": str(python_path.absolute()),
                    "resolved": str(python_path.resolve()),
                },
                "torch": str(torch_path.resolve()),
                "sglang": str(sglang_path.resolve()),
                "deep_gemm": {
                    "raw": str(
                        (self.install_root / "__init__.py").absolute()
                    ),
                    "resolved": str(
                        (self.install_root / "__init__.py").resolve()
                    ),
                },
            },
            "device": {
                "logical_index": 0,
                "physical_index": 2,
                "uuid": "GPU-00000000-0000-0000-0000-000000000002",
                "name": "NVIDIA B200",
                "driver_version": "fixture",
                "sm_clock_mhz": 1900,
                "memory_clock_mhz": 4000,
                "pstate": "P0",
                "compute_capability": [10, 0],
                "multi_processor_count": 148,
                "total_memory_bytes": 191490555904,
                "torch_version": "fixture",
                "cuda_runtime_version": "fixture",
                "cuda_visible_devices": "2",
            },
            "compiler": {
                "cuda_home_raw": str(ANALYZER.EXPECTED_CUDA_HOME),
                "cuda_home_resolved": str(
                    ANALYZER.EXPECTED_CUDA_HOME_RESOLVED
                ),
                "nvcc_raw": str(ANALYZER.EXPECTED_NVCC),
                "nvcc": ANALYZER._file_record(ANALYZER.EXPECTED_NVCC),
                "nvcc_version": "Cuda compilation tools, release 13.2, V13.2.78\n",
            },
            "build": {
                "enable_jit_deepgemm": True,
                "blackwell": True,
                "packed_ue8m0": True,
                "compiled_dims_supported": True,
            },
            "prewarmed_compiled_nk_buckets": [16, 32],
            "prewarm": {
                "initial_cache_files": {},
                "buckets": {
                    str(m): {
                        "armed_count": 1,
                        "direct_hit_count": 1,
                        "compiled_nk_hit_count": 1,
                        "postquant_fallback_hit_count": 0,
                        "runner_restored": True,
                        "output": _comparison(exact=True),
                    }
                    for m in (16, 32)
                },
                "final_cache_files": copy.deepcopy(frozen_cache_files),
                "post_audit_cache_files": copy.deepcopy(frozen_cache_files),
            },
            "provenance": {
                "deep_gemm": {
                    "distribution": "sgl-deep-gemm",
                    "version": "0.1.4",
                    "raw_import_root": str(self.install_root.absolute()),
                    "import_root": str(self.install_root.resolve()),
                    "version_file": ANALYZER._file_record(
                        self.install_root / "VERSION"
                    ),
                    "shared_object": ANALYZER._file_record(
                        self.install_root / "_C.so"
                    ),
                },
                "deep_gemm_cache": {
                    "root": str(deep_cache.resolve()),
                    **self.cache_records,
                },
            },
            "buckets": buckets,
            "pass": True,
        }

    @property
    def contract_kwargs(self) -> dict[str, Any]:
        return {
            "installed_deep_gemm_root": self.install_root,
            "expected_python_executable": self.python_path,
            "expected_deep_gemm_raw_root": self.install_root,
            "task_cache_root": self.task_cache_root,
            "expected_so_sha256": self.expected_so_sha256,
        }


class Task27AnalyzerPolicyTest(unittest.TestCase):
    def test_frozen_cache_verifier_rejects_mutation_and_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as raw_root:
            bundle = Path(raw_root)
            cache = bundle / "cache" / "deepgemm"
            cache.mkdir(parents=True)
            artifact = cache / "kernel.cubin"
            artifact.write_bytes(b"frozen")
            relative = str(artifact.relative_to(bundle / "cache"))
            runtime = {
                "schema": ANALYZER.RUNTIME_SCHEMA,
                "prewarm": {
                    "final_cache_files": {
                        relative: ANALYZER._file_record(artifact)
                    }
                },
            }
            (bundle / "runtime_contract.json").write_text(
                json.dumps(runtime)
            )
            accepted = VERIFY_CACHE.audit_cache(bundle, "fixture")
            self.assertTrue(accepted["pass"], accepted)
            cache_checks = []
            for label in ANALYZER.CACHE_CHECK_LABELS:
                record = copy.deepcopy(accepted)
                record["label"] = label
                cache_checks.append(record)
            (bundle / "cache_checks.jsonl").write_text(
                "".join(
                    json.dumps(record, sort_keys=True) + "\n"
                    for record in cache_checks
                )
            )
            self.assertTrue(
                ANALYZER._cache_checks_contract(bundle, runtime)["pass"]
            )
            cache_checks[1]["tree_sha256"] = "0" * 64
            (bundle / "cache_checks.jsonl").write_text(
                "".join(
                    json.dumps(record, sort_keys=True) + "\n"
                    for record in cache_checks
                )
            )
            self.assertFalse(
                ANALYZER._cache_checks_contract(bundle, runtime)["pass"]
            )

            artifact.write_bytes(b"mutated")
            self.assertFalse(
                VERIFY_CACHE.audit_cache(bundle, "fixture")["pass"]
            )
            artifact.write_bytes(b"frozen")
            extra = cache / "extra.cubin"
            extra.write_bytes(b"extra")
            self.assertFalse(
                VERIFY_CACHE.audit_cache(bundle, "fixture")["pass"]
            )
            extra.unlink()
            artifact.unlink()
            artifact.symlink_to(Path("/etc/hosts"))
            self.assertFalse(
                VERIFY_CACHE.audit_cache(bundle, "fixture")["pass"]
            )

    def test_manifest_has_exactly_two_graph_promotion_buckets(self) -> None:
        self.assertEqual(len(ANALYZER.EXPECTED_RESULTS), 8)
        self.assertEqual(
            ANALYZER.PROMOTED_BUCKETS,
            {"apply_m16_graph", "apply_m32_graph"},
        )
        self.assertEqual(
            ANALYZER.EAGER_SAFETY_BUCKETS,
            {"apply_m16_eager", "apply_m32_eager"},
        )

    def test_eager_safety_requires_the_exact_stock_kernel_set(self) -> None:
        result = {
            "execution": {
                "kernel_profiles": {
                    "reference": {
                        "events": [_event("quant"), _event(DYNAMIC_NK)],
                        "kernel_identities": ["quant", DYNAMIC_NK],
                    },
                    "candidate": {
                        "events": [_event("quant"), _event(DYNAMIC_NK)],
                        "kernel_identities": ["quant", DYNAMIC_NK],
                    },
                }
            }
        }
        accepted = ANALYZER._eager_profile_contract(
            result,
            require_identity_delta=False,
        )
        self.assertTrue(accepted["pass"], accepted)

        result["execution"]["kernel_profiles"]["candidate"]["events"][1] = _event(
            COMPILED_NK
        )
        result["execution"]["kernel_profiles"]["candidate"]["kernel_identities"] = [
            "quant",
            COMPILED_NK,
        ]
        rejected = ANALYZER._eager_profile_contract(
            result,
            require_identity_delta=False,
        )
        self.assertFalse(rejected["pass"], rejected)

    def test_leaf_eager_requires_a_real_kernel_identity_delta(self) -> None:
        result = {
            "execution": {
                "kernel_profiles": {
                    "reference": {
                        "events": [_event(DYNAMIC_NK)],
                        "kernel_identities": [DYNAMIC_NK],
                    },
                    "candidate": {
                        "events": [_event(DYNAMIC_NK)],
                        "kernel_identities": [DYNAMIC_NK],
                    },
                }
            }
        }
        rejected = ANALYZER._eager_profile_contract(
            result,
            require_identity_delta=True,
        )
        self.assertFalse(rejected["pass"], rejected)
        result["execution"]["kernel_profiles"]["candidate"] = {
            "events": [_event(COMPILED_NK)],
            "kernel_identities": [COMPILED_NK],
        }
        accepted = ANALYZER._eager_profile_contract(
            result,
            require_identity_delta=True,
        )
        self.assertTrue(accepted["pass"], accepted)

    def test_kernel_parser_accepts_exact_mangled_and_demangled_dimensions(
        self,
    ) -> None:
        for dynamic, compiled, representation in (
            (DYNAMIC_NK, COMPILED_NK, "cuda_driver_mangled"),
            (
                DEMANGLED_DYNAMIC_NK,
                DEMANGLED_COMPILED_NK,
                "torch_profiler_demangled",
            ),
        ):
            dynamic_record = ANALYZER._parse_deep_gemm_kernel(dynamic)
            compiled_record = ANALYZER._parse_deep_gemm_kernel(compiled)
            self.assertEqual(dynamic_record["compiled_dims"], (0, 0, 0))
            self.assertEqual(compiled_record["compiled_dims"], (0, 6144, 16384))
            self.assertEqual(dynamic_record["representation"], representation)
            self.assertEqual(compiled_record["representation"], representation)
            replacement = ANALYZER._single_kernel_replacement(
                [dynamic],
                [compiled],
            )
            self.assertTrue(replacement["pass"], replacement)

        demangled_result = {
            "execution": {
                "kernel_profiles": {
                    "reference": {
                        "events": [_event(DEMANGLED_DYNAMIC_NK)],
                        "kernel_identities": [DEMANGLED_DYNAMIC_NK],
                    },
                    "candidate": {
                        "events": [_event(DEMANGLED_COMPILED_NK)],
                        "kernel_identities": [DEMANGLED_COMPILED_NK],
                    },
                }
            }
        }
        accepted = ANALYZER._eager_profile_contract(
            demangled_result,
            require_identity_delta=True,
        )
        self.assertTrue(accepted["pass"], accepted)

    def test_kernel_parser_rejects_spoofs_and_non_dimension_deltas(self) -> None:
        wrong_m = DEMANGLED_COMPILED_NK.replace(
            "128u, 128u, 128u, 0u, 6144u, 16384u",
            "128u, 128u, 128u, 16u, 6144u, 16384u",
        )
        wrong_nk = DEMANGLED_COMPILED_NK.replace(
            "6144u, 16384u",
            "16384u, 6144u",
        )
        changed_tile = DEMANGLED_COMPILED_NK.replace(
            "128u, 128u, 128u, 0u",
            "64u, 128u, 128u, 0u",
        )
        truncated = DEMANGLED_COMPILED_NK.rsplit(", true, true,", 1)[0]
        for candidate in (wrong_m, wrong_nk, changed_tile, truncated):
            replacement = ANALYZER._single_kernel_replacement(
                [DEMANGLED_DYNAMIC_NK],
                [candidate],
            )
            self.assertFalse(replacement["pass"], replacement)

        mixed = ANALYZER._single_kernel_replacement(
            [DYNAMIC_NK],
            [DEMANGLED_COMPILED_NK],
        )
        self.assertFalse(mixed["pass"], mixed)
        for spoof in (
            f"spoof::{DYNAMIC_NK}",
            f"spoof::{DEMANGLED_DYNAMIC_NK}",
            DEMANGLED_DYNAMIC_NK.replace(
                "true, 148u",
                "true, attacker, 148u",
            ),
        ):
            self.assertIsNone(ANALYZER._parse_deep_gemm_kernel(spoof))

        self.assertEqual(
            ANALYZER._parse_deep_gemm_kernel(DYNAMIC_NK)["compiled_dims"],
            (0, 0, 0),
        )
        self.assertEqual(
            ANALYZER._parse_deep_gemm_kernel(DEMANGLED_COMPILED_NK)[
                "compiled_dims"
            ],
            (0, 6144, 16384),
        )

    def test_identity_health_is_symmetric_and_order_stratified(self) -> None:
        identity_spec = ANALYZER.EXPECTED_RESULTS["apply_m16_eager"]
        accepted = ANALYZER._series_performance_contract(
            {"series": [_timing_series(0, 1.02, 0.99)]},
            identity_spec,
        )
        self.assertTrue(accepted["pass"], accepted)

        order_masked_regression = ANALYZER._series_performance_contract(
            {"series": [_timing_series(0, 1.04, 0.96)]},
            identity_spec,
        )
        self.assertFalse(order_masked_regression["pass"], order_masked_regression)

        directional_bias = ANALYZER._series_performance_contract(
            {"series": [_timing_series(0, 1.04, 1.04)]},
            identity_spec,
        )
        self.assertFalse(directional_bias["pass"], directional_bias)

        win_spec = ANALYZER.EXPECTED_RESULTS["apply_m16_graph"]
        accepted_win = ANALYZER._series_performance_contract(
            {"series": [_timing_series(0, 1.04, 1.05)]},
            win_spec,
        )
        self.assertTrue(accepted_win["pass"], accepted_win)
        order_dependent_win = ANALYZER._series_performance_contract(
            {"series": [_timing_series(0, 1.08, 1.02)]},
            win_spec,
        )
        self.assertFalse(order_dependent_win["pass"], order_dependent_win)

    def test_performance_contract_rejects_non_finite_timings(self) -> None:
        spec = ANALYZER.EXPECTED_RESULTS["apply_m16_graph"]
        for field, value in (
            ("raw_reference", float("inf")),
            ("raw_candidate", float("nan")),
            ("reported_median", float("inf")),
        ):
            with self.subTest(field=field):
                series = _timing_series(0, 1.04, 1.05)
                if field == "raw_reference":
                    series["raw_ordered_samples"][0]["latency_ms"] = value
                elif field == "raw_candidate":
                    series["raw_ordered_samples"][1]["latency_ms"] = value
                else:
                    series["median_speedup"] = value
                rejected = ANALYZER._series_performance_contract(
                    {"series": [series]},
                    spec,
                )
                self.assertFalse(rejected["pass"], rejected)

    def test_every_graph_series_must_have_candidate_identity_delta(self) -> None:
        result = {
            "series": [
                _graph_series(0),
                _graph_series(1),
            ]
        }
        self.assertTrue(
            ANALYZER._graph_contract(result, expected_kernel_nodes=1)["pass"]
        )
        result["series"][1]["graph"]["captures"][1]["kernel_identities"] = [
            DYNAMIC_NK
        ]
        rejected = ANALYZER._graph_contract(result, expected_kernel_nodes=1)
        self.assertFalse(rejected["pass"], rejected)
        self.assertFalse(
            rejected["every_series_exact_single_kernel_replacement"]
        )

    def test_graph_rejects_launch_geometry_drift(self) -> None:
        result = {"series": [_graph_series(0)]}
        for capture in result["series"][0]["graph"]["captures"]:
            if capture["implementation"] == "candidate":
                capture["nodes"][0]["block"] = [256, 1, 1]
        rejected = ANALYZER._graph_contract(result, expected_kernel_nodes=1)
        self.assertFalse(rejected["pass"], rejected)

    def test_graph_rejects_an_extra_adapter_kernel(self) -> None:
        result = {"series": [_graph_series(0)]}
        for capture in result["series"][0]["graph"]["captures"]:
            original = capture["nodes"][0]
            original["index"] = 1
            capture["nodes"] = [_graph_node(0, "adapter"), original]
            capture["kernel_identities"] = ANALYZER.graph_kernel_identities(
                capture["nodes"]
            )
            capture["node_count"] = 2
            capture["node_type_counts"] = ANALYZER.graph_node_type_counts(
                capture["nodes"]
            )
        rejected = ANALYZER._graph_contract(
            result,
            expected_kernel_nodes=1,
        )
        self.assertFalse(rejected["pass"], rejected)

    def test_route_requires_low_level_compiled_hit_and_zero_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as raw_root:
            fixture = RouteFixture(Path(raw_root))
            route = fixture.route
            kwargs = fixture.contract_kwargs
            self.assertTrue(
                ANALYZER._route_contract(route, **kwargs)["pass"],
                ANALYZER._route_contract(route, **kwargs),
            )

            mutations = {
                "missing low-level hit": lambda value: value["buckets"]["16"][
                    "graph_capture"
                ].pop("compiled_nk_hit_count"),
                "hidden graph fallback": lambda value: value["buckets"]["32"][
                    "graph_capture"
                ].update(postquant_fallback_hit_count=1),
                "eager candidate": lambda value: value["buckets"]["16"][
                    "eager"
                ].update(compiled_nk_hit_count=1),
                "forged eager apply count": lambda value: value["buckets"]["16"][
                    "eager"
                ].update(candidate_apply_call_count=0),
                "forged restored apply count": lambda value: value["buckets"]["32"][
                    "eager"
                ].update(post_capture_candidate_apply_call_count=0),
                "forged scheduler pass": lambda value: value[
                    "scheduler_lock"
                ].update(inherited_lock_fds=[]),
            }
            for label, mutate in mutations.items():
                with self.subTest(label):
                    tampered = copy.deepcopy(route)
                    mutate(tampered)
                    self.assertFalse(
                        ANALYZER._route_contract(tampered, **kwargs)["pass"]
                    )

    def test_route_recomputes_pass_and_comparisons_from_primitives(self) -> None:
        with tempfile.TemporaryDirectory() as raw_root:
            fixture = RouteFixture(Path(raw_root))
            kwargs = fixture.contract_kwargs
            route = copy.deepcopy(fixture.route)
            route["buckets"]["16"]["graph_capture"]["replay"][
                "original_output"
            ]["max_abs"] = 1.0
            # Both summary booleans remain forged true.
            self.assertTrue(route["buckets"]["16"]["pass"])
            self.assertTrue(route["pass"])
            rejected = ANALYZER._route_contract(route, **kwargs)
            self.assertFalse(rejected["pass"], rejected)

            pre_replay_claim = copy.deepcopy(fixture.route)
            pre_replay_claim["buckets"]["16"]["graph_capture"]["output"] = (
                _comparison(exact=True)
            )
            self.assertFalse(
                ANALYZER._route_contract(
                    pre_replay_claim,
                    **kwargs,
                )["pass"]
            )

            missing = copy.deepcopy(fixture.route)
            del missing["environment"]["SGLANG_GLM52_OPT"]
            self.assertFalse(
                ANALYZER._route_contract(missing, **kwargs)["pass"]
            )

            nonempty_initial_cache = copy.deepcopy(fixture.route)
            nonempty_initial_cache["prewarm"]["initial_cache_files"] = {
                "stale.cubin": {}
            }
            self.assertFalse(
                ANALYZER._route_contract(
                    nonempty_initial_cache,
                    **kwargs,
                )["pass"]
            )

            forged_prewarm_hash = copy.deepcopy(fixture.route)
            first_record = next(
                iter(forged_prewarm_hash["prewarm"]["final_cache_files"].values())
            )
            first_record["sha256"] = "0" * 64
            self.assertFalse(
                ANALYZER._route_contract(
                    forged_prewarm_hash,
                    **kwargs,
                )["pass"]
            )

            post_audit_mutation = copy.deepcopy(fixture.route)
            post_audit_record = next(
                iter(
                    post_audit_mutation["prewarm"][
                        "post_audit_cache_files"
                    ].values()
                )
            )
            post_audit_record["sha256"] = "f" * 64
            self.assertFalse(
                ANALYZER._route_contract(
                    post_audit_mutation,
                    **kwargs,
                )["pass"]
            )

    def test_route_recomputes_graph_metadata_and_forbidden_nodes(self) -> None:
        with tempfile.TemporaryDirectory() as raw_root:
            fixture = RouteFixture(Path(raw_root))
            kwargs = fixture.contract_kwargs

            forged_identity = copy.deepcopy(fixture.route)
            forged_identity["buckets"]["16"]["graph_capture"]["graph"][
                "kernel_identities"
            ] = [COMPILED_NK]
            self.assertFalse(
                ANALYZER._route_contract(forged_identity, **kwargs)["pass"]
            )

            hidden_forbidden = copy.deepcopy(fixture.route)
            hidden_forbidden["buckets"]["32"]["graph_capture"]["graph"]["nodes"][
                0
            ]["kernel"] = "adapter_layout_convert"
            hidden_forbidden["buckets"]["32"]["graph_capture"]["graph"][
                "forbidden_nodes"
            ] = []
            self.assertFalse(
                ANALYZER._route_contract(hidden_forbidden, **kwargs)["pass"]
            )

    def test_route_recomputes_jit_and_both_allocation_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as raw_root:
            fixture = RouteFixture(Path(raw_root))
            kwargs = fixture.contract_kwargs

            forged_clean = copy.deepcopy(fixture.route)
            forged_clean["buckets"]["16"]["graph_capture"]["jit_state"][
                "cache_changes"
            ] = [{"path": "new.cubin"}]
            self.assertTrue(
                forged_clean["buckets"]["16"]["graph_capture"]["jit_state"][
                    "clean"
                ]
            )
            self.assertFalse(
                ANALYZER._route_contract(forged_clean, **kwargs)["pass"]
            )

            for field in ("live_delta_bytes", "peak_delta_bytes"):
                with self.subTest(field):
                    allocation = copy.deepcopy(fixture.route)
                    allocation["buckets"]["32"]["graph_capture"]["replay"][
                        "allocation"
                    ][field] = 1
                    self.assertFalse(
                        ANALYZER._route_contract(allocation, **kwargs)["pass"]
                    )

    def test_route_rejects_shape_abi_env_build_device_and_scheduler_forgery(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw_root:
            fixture = RouteFixture(Path(raw_root))
            kwargs = fixture.contract_kwargs
            mutations = {
                "shape": lambda value: value["buckets"]["16"]["shape"].update(
                    k=8192
                ),
                "packed ABI": lambda value: value["buckets"]["32"][
                    "packed_tensors"
                ]["weight_scale"].update(stride=[32, 1]),
                "environment": lambda value: value["environment"].update(
                    SGLANG_ENABLE_JIT_DEEPGEMM="0"
                ),
                "compiler environment": lambda value: value[
                    "environment"
                ].update(DG_JIT_WITH_LINEINFO="1"),
                "compiler binary": lambda value: value["compiler"].update(
                    nvcc_raw="/tmp/nvcc"
                ),
                "build": lambda value: value["build"].update(blackwell=False),
                "device": lambda value: value["device"].update(
                    compute_capability=[9, 0]
                ),
                "scheduler": lambda value: value["scheduler_lock"].update(
                    expected_lock="/tmp/forged.lock"
                ),
                "python raw alias": lambda value: value["imports"][
                    "python_executable"
                ].update(raw="/tmp/python-alias"),
                "deepgemm raw alias": lambda value: value["imports"][
                    "deep_gemm"
                ].update(raw="/tmp/deep-gemm-alias/__init__.py"),
            }
            for label, mutate in mutations.items():
                with self.subTest(label):
                    tampered = copy.deepcopy(fixture.route)
                    mutate(tampered)
                    self.assertFalse(
                        ANALYZER._route_contract(tampered, **kwargs)["pass"]
                    )

    def test_route_binds_installed_and_source_parsed_cache_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as raw_root:
            fixture = RouteFixture(Path(raw_root))
            kwargs = fixture.contract_kwargs
            mutations = {
                "installed so hash": lambda value: value["provenance"][
                    "deep_gemm"
                ]["shared_object"].update(sha256="0" * 64),
                "cache source hash": lambda value: value["provenance"][
                    "deep_gemm_cache"
                ]["compiled_nk"]["source"].update(sha256="0" * 64),
                "cache key": lambda value: value["provenance"][
                    "deep_gemm_cache"
                ]["compiled_nk"].update(cache_key="c" * 32),
                "cache path": lambda value: value["provenance"][
                    "deep_gemm_cache"
                ]["compiled_nk"]["source"].update(
                    path=value["provenance"]["deep_gemm_cache"]["dynamic_nk"][
                        "source"
                    ]["path"]
                ),
                "source role": lambda value: value["provenance"][
                    "deep_gemm_cache"
                ]["compiled_nk"].update(compiled_dims=[0, 0, 0]),
            }
            for label, mutate in mutations.items():
                with self.subTest(label):
                    tampered = copy.deepcopy(fixture.route)
                    mutate(tampered)
                    self.assertFalse(
                        ANALYZER._route_contract(tampered, **kwargs)["pass"]
                    )

    def test_result_jit_summary_is_recomputed_from_raw_observations(self) -> None:
        result = {
            "execution": {"mode": "eager"},
            "series": [{}, {}, {}],
            "provenance": {
                "jit": {
                    "capture_or_timing_detected": False,
                    "observations": [
                        _jit_delta(f"run:series-{index:02d}:timing")
                        for index in range(1, 4)
                    ],
                    "warmup_activity": _jit_delta("jit_warmup"),
                    "warmup_completed": True,
                }
            },
        }
        self.assertTrue(ANALYZER._result_jit_contract(result)["pass"])
        forged = copy.deepcopy(result)
        forged["provenance"]["jit"]["observations"][1]["cache_changes"] = [
            {"path": "late.cubin"}
        ]
        self.assertTrue(
            forged["provenance"]["jit"]["observations"][1]["clean"]
        )
        self.assertFalse(ANALYZER._result_jit_contract(forged)["pass"])

    def test_manifest_binds_exact_files_runs_and_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as raw_root:
            bundle = Path(raw_root)
            (bundle / "audits").mkdir()
            route = {
                "repositories": {"kernel_harness": {}, "sglang": {}},
                "device": {"uuid": "GPU-test"},
                "environment": {"CUDA_VISIBLE_DEVICES": "2"},
                "scheduler_lock": {"pass": True},
                "provenance": {
                    "deep_gemm": {"version": "0.1.4"},
                    "deep_gemm_cache": {"compiled_nk": {"cache_key": "fixture"}},
                },
            }
            results = {}
            for relative in ANALYZER.REQUIRED_EVIDENCE_FILES:
                path = bundle / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f"{relative}\n")
            for index, (name, spec) in enumerate(
                ANALYZER.EXPECTED_RESULTS.items()
            ):
                candidate_path = Path(spec["candidate"]).resolve()
                results[name] = {
                    "run": {"run_id": f"run-{index}"},
                    "provenance": {
                        "artifacts": [
                            {
                                "role": "candidate",
                                "path": str(candidate_path),
                                "sha256": ANALYZER._sha256(candidate_path),
                            }
                        ]
                    },
                }

            manifest = {
                "schema": ANALYZER.MANIFEST_SCHEMA,
                "generated_utc": "2026-07-28T00:00:00Z",
                "bundle": str(bundle.resolve()),
                "pid": 1234,
                "files": {
                    relative: {
                        "sha256": ANALYZER._sha256(bundle / relative),
                        "size_bytes": (bundle / relative).stat().st_size,
                    }
                    for relative in ANALYZER.REQUIRED_EVIDENCE_FILES
                },
                "results": {
                    name: {
                        "result": spec["filename"],
                        "audit": f"audits/{name}.json",
                        "run_id": results[name]["run"]["run_id"],
                        "workload": spec["workload"],
                        "execution_mode": spec["execution_mode"],
                        "candidate_path": str(Path(spec["candidate"]).resolve()),
                        "candidate_sha256": ANALYZER._sha256(
                            Path(spec["candidate"]).resolve()
                        ),
                    }
                    for name, spec in ANALYZER.EXPECTED_RESULTS.items()
                },
                "repositories": route["repositories"],
                "device": {
                    "uuid": "GPU-test",
                    "cuda_visible_devices": "2",
                },
                "scheduler_lock": route["scheduler_lock"],
                "provenance": route["provenance"],
            }
            accepted = ANALYZER._manifest_contract(
                bundle,
                manifest,
                route,
                results,
            )
            self.assertTrue(accepted["pass"], accepted)

            (bundle / "apply_m64_graph.json").write_text("{}\n")
            rejected = ANALYZER._manifest_contract(
                bundle,
                manifest,
                route,
                results,
            )
            self.assertFalse(rejected["pass"], rejected)

            (bundle / "apply_m64_graph.json").unlink()
            forged_provenance = copy.deepcopy(manifest)
            forged_provenance["provenance"]["deep_gemm"]["version"] = "9.9.9"
            rejected = ANALYZER._manifest_contract(
                bundle,
                forged_provenance,
                route,
                results,
            )
            self.assertFalse(rejected["pass"], rejected)

    def test_stored_audit_must_equal_fresh_recomputation(self) -> None:
        recomputed = {
            "schema_version": 2,
            "valid": True,
            "performance_gate_passed": True,
            "errors": [],
            "warnings": [],
            "workload": "linear_attn_o_apply_decode_m16",
            "execution_mode": "cuda_graph",
        }
        with tempfile.TemporaryDirectory() as raw_root:
            bundle = Path(raw_root)
            (bundle / "audits").mkdir()
            audit_path = bundle / "audits" / "apply_m16_graph.json"
            audit_path.write_text(
                ANALYZER.json.dumps(recomputed, sort_keys=True) + "\n"
            )
            accepted = ANALYZER._stored_audit_contract(
                bundle,
                "apply_m16_graph",
                recomputed,
            )
            self.assertTrue(accepted["pass"], accepted)

            stored = copy.deepcopy(recomputed)
            stored["performance_gate_passed"] = False
            audit_path.write_text(ANALYZER.json.dumps(stored) + "\n")
            rejected = ANALYZER._stored_audit_contract(
                bundle,
                "apply_m16_graph",
                recomputed,
            )
            self.assertFalse(rejected["pass"], rejected)


if __name__ == "__main__":
    unittest.main()
