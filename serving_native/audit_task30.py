#!/usr/bin/env python3
"""Fail-closed audit of the persisted Task 30 W2 prefill evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving_native.audit_result import audit_path

THRESHOLD = 1.03
MANIFEST_SHA256 = (
    "9bee8aac4df9213cf64f9d92ca611785d0da4b4ecb239377ff7da0bb1cc75891"
)
SGLANG_MEASUREMENT_COMMIT = "f9e00543c8aece7c2dc37005128a794b7bc5f466"
DEEPCGEMM_COMMIT = "edcf77b276965de8f03cdc47c23f01b08bf7c7ab"
CUTLASS_COMMIT = "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"
FMT_COMMIT = "553ec11ec06fbe0beebfbb45f9dc3c9eabd83d28"
STOCK_DSO_SHA256 = (
    "4bf3d73962a4d851f6fe662d9007a2144e507b5dbf7d97514db02fac143dbff9"
)
PSUM_DSO_SHA256 = (
    "f8cca6b3d7859e0d4b9a3d34e24d2bc6edd7dfec95a4802065da184924fd2de7"
)
STAGE7_DSO_SHA256 = (
    "49db8339e1c7dacd4d045f346c971722879403aa63b35dff49369884cac3e787"
)
FIXED_ABI = {
    "aligned_rows": 35200,
    "expected_m": 1024,
    "experts": 32,
    "k": 2048,
    "n": 6144,
    "valid_rows": 32982,
}
ENDPOINT = [
    1061,
    2127,
    3161,
    4246,
    5396,
    6553,
    7672,
    8707,
    9875,
    11043,
    12201,
    13326,
    14485,
    15606,
    16611,
    17655,
    18768,
    19867,
    21015,
    22116,
    23167,
    24167,
    25187,
    26200,
    27313,
    28421,
    29597,
    30693,
    31741,
    32794,
    33926,
    35101,
]
RESULTS = {
    "identity_leaf_eager.json": {
        "mode": "eager",
        "workload": "moe_w2_grouped_prefill_m4096",
        "gate": False,
        "kernel_harness": "43db8b3fced38002a397b37d271ce5fab8b5f6d4",
    },
    "stock_rowmap_vs_psum_stage8_leaf_eager.json": {
        "mode": "eager",
        "workload": "moe_w2_grouped_prefill_m4096",
        "gate": True,
        "kernel_harness": "f5e26cc0dbd1ca11d66e9c40ae1acb92db0d1e14",
    },
    "stock_rowmap_vs_psum_stage8_region_eager.json": {
        "mode": "eager",
        "workload": "moe_w2_region_prefill_m4096",
        "gate": False,
        "kernel_harness": "4f1e85c607a5e0be82ad23aae4b3f3009470c064",
    },
    "psum_stage8_vs_stage7_leaf_eager.json": {
        "mode": "eager",
        "workload": "moe_w2_grouped_prefill_m4096",
        "gate": False,
        "kernel_harness": "3eb87b4a7807e19878f5cd43059403f3802ce01a",
    },
    "stock_rowmap_vs_psum_stage8_leaf_graph_liveness.json": {
        "mode": "cuda_graph",
        "workload": "moe_w2_grouped_prefill_m4096",
        "gate": True,
        "kernel_harness": "1a45eb71c6a05f3adbe763c1ac93b8811c4887b6",
    },
    "stock_rowmap_vs_psum_stage8_region_graph_liveness.json": {
        "mode": "cuda_graph",
        "workload": "moe_w2_region_prefill_m4096",
        "gate": False,
        "kernel_harness": "3443305840caf2aeceee52535ffbca690aae0bb8",
    },
}


def load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text())
    if not isinstance(value, dict):
        raise TypeError(f"{path} is not a JSON object")
    return value


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(problems: list[str], condition: Any, message: str) -> None:
    if not condition:
        problems.append(message)


def audit_runner_results(
    evidence: Path, problems: list[str]
) -> dict[str, dict[str, Any]]:
    summaries: dict[str, dict[str, Any]] = {}
    for name, expected in RESULTS.items():
        path = evidence / name
        report = audit_path(path)
        require(problems, report.get("valid") is True, f"{name}: invalid result")
        require(
            problems,
            report.get("errors") == [],
            f"{name}: result auditor reported errors",
        )
        require(
            problems,
            report.get("warnings") == [],
            f"{name}: result auditor reported warnings",
        )
        for field in ("execution_mode", "workload", "performance_gate_passed"):
            key = "gate" if field == "performance_gate_passed" else field.removeprefix(
                "execution_"
            )
            require(
                problems,
                report.get(field) == expected[key],
                f"{name}: unexpected {field}",
            )

        data = load(path)
        runtime = data.get("provenance", {}).get("w2_prefill_runtime", {})
        require(
            problems,
            runtime.get("fixed_abi") == FIXED_ABI,
            f"{name}: fixed W2 ABI mismatch",
        )
        require(
            problems,
            runtime.get("manifest_sha256") == MANIFEST_SHA256,
            f"{name}: manifest mismatch",
        )
        require(
            problems,
            runtime.get("broad_precompile_enabled") is False,
            f"{name}: broad precompile was enabled",
        )
        require(
            problems,
            runtime.get("w13") == {"layout": "rowmap", "variant": "stock"},
            f"{name}: W13 was not stock",
        )
        require(
            problems,
            runtime.get("activation")
            == {
                "task29_selector_enabled": False,
                "variant": "stock_silu_and_mul_contig_post_quant",
            },
            f"{name}: activation attribution arm changed",
        )
        candidate = data.get("implementations", {}).get("candidate", {})
        require(
            problems,
            candidate.get("fallback_count") == 0,
            f"{name}: candidate fallback occurred",
        )
        require(
            problems,
            candidate.get("reference_delegations") == 0,
            f"{name}: candidate delegated to the reference",
        )
        repositories = data.get("provenance", {}).get("repositories", {})
        kh = repositories.get("kernel_harness", {})
        sglang = repositories.get("sglang", {})
        require(
            problems,
            kh.get("head") == expected["kernel_harness"]
            and kh.get("dirty") is False
            and kh.get("status") == [],
            f"{name}: Kernel-Harness measurement provenance changed",
        )
        require(
            problems,
            sglang.get("head") == SGLANG_MEASUREMENT_COMMIT
            and sglang.get("dirty") is False
            and sglang.get("status") == [],
            f"{name}: SGLang measurement provenance changed",
        )
        hardware = data.get("provenance", {}).get("hardware", {})
        physical = hardware.get("physical_index")
        require(
            problems,
            hardware.get("name") == "NVIDIA B200"
            and hardware.get("compute_capability") == [10, 0]
            and hardware.get("multi_processor_count") == 148
            and physical in {2, 3}
            and hardware.get("logical_index") == 0
            and hardware.get("cuda_visible_devices") == str(physical),
            f"{name}: leased-GPU provenance is invalid",
        )
        summaries[name] = {
            "sha256": sha256(path),
            "auditor": report,
            "run_id": data.get("run", {}).get("run_id"),
            "aggregate_estimates": data.get("aggregate", {}).get(
                "performance_estimates"
            ),
            "series": [
                {
                    "series_id": series.get("series_id"),
                    "start_order": series.get("start_order"),
                    "estimates": series.get("performance_estimates"),
                    "passes_3pct_gate": series.get("passes_3pct_gate"),
                }
                for series in data.get("series", [])
            ],
            "physical_gpu": physical,
        }
    return summaries


def audit_route(evidence: Path, problems: list[str]) -> dict[str, Any]:
    path = evidence.parent / "28_moe_w13_prefill_psum" / "route_and_endpoint.json"
    route = load(path)
    resolved = route.get("resolved_route", {})
    scatter = route.get("exact_scatter", {})
    require(
        problems,
        resolved.get("authoritative_execution_mode") == "eager",
        "Task 28 route is not authoritative eager normal-DeepEP prefill",
    )
    require(
        problems,
        scatter.get("endpoint") == ENDPOINT
        and scatter.get("valid_assignments") == 32982
        and scatter.get("aligned_rows") == 35200
        and scatter.get("poisoned_gaps_preserved") is True,
        "Task 28 endpoint inheritance changed",
    )
    return {
        "source": str(path),
        "sha256": sha256(path),
        "authoritative_execution_mode": resolved.get(
            "authoritative_execution_mode"
        ),
        "endpoint": scatter.get("endpoint"),
        "valid_rows": scatter.get("valid_assignments"),
        "aligned_rows": scatter.get("aligned_rows"),
    }


def audit_correctness(evidence: Path, problems: list[str]) -> dict[str, Any]:
    path = evidence / "correctness_matrix.json"
    data = load(path)
    validation = data.get("validation", {})
    cases = validation.get("cases", [])
    expected_names = {
        "exact_32982_of_35200_random",
        "empty_repeated_endpoints_poisoned",
        "uniform_zero",
        "highly_skewed_ramp",
        "one_dominant_maximum_extreme_finite",
        "repeated_zero_length_intervals_poisoned_gaps",
        "endpoint_tile_boundaries_poisoned_valid",
    }
    require(
        problems,
        data.get("manifest_sha256") == MANIFEST_SHA256,
        "correctness: manifest mismatch",
    )
    require(
        problems,
        validation.get("status") == "pass"
        and validation.get("exact_fixture")
        == {"aligned_rows": 35200, "endpoint_last": 35101, "valid_rows": 32982}
        and validation.get("output_ownership_distinct") is True,
        "correctness: fixed fixture or ownership failed",
    )
    require(
        problems,
        len(cases) == 7 and {case.get("name") for case in cases} == expected_names,
        "correctness: adversarial case portfolio changed",
    )
    compared_elements = 0
    for case in cases:
        comparison = case.get("comparison", {})
        compared_elements += int(comparison.get("compared_elements", 0))
        require(
            problems,
            comparison.get("failing_elements") == 0
            and comparison.get("anomaly_mismatches") == 0
            and comparison.get("calc_diff") == 0.0
            and comparison.get("max_abs_error") == 0.0
            and comparison.get("max_rel_error") == 0.0
            and comparison.get("candidate_nonfinite")
            == comparison.get("reference_nonfinite")
            and case.get("metadata_and_packed_scales_immutable") is True
            and case.get("stock_output_preserved_after_candidate") is True
            and case.get("candidate_return") is None
            and case.get("stock_return") is None,
            f"correctness: exact case failed: {case.get('name')}",
        )
    runtime = validation.get("runtime_identity", {})
    require(
        problems,
        runtime.get("reference") == {"layout": "rowmap", "variant": "stock"}
        and runtime.get("candidate") == {"layout": "psum", "variant": "psum"}
        and runtime.get("w13") == {"layout": "rowmap", "variant": "stock"}
        and runtime.get("activation")
        == {
            "task29_selector_enabled": False,
            "variant": "stock_silu_and_mul_contig_post_quant",
        }
        and runtime.get("fixed_abi") == FIXED_ABI,
        "correctness: attribution runtime identity changed",
    )
    return {
        "sha256": sha256(path),
        "status": validation.get("status"),
        "case_count": len(cases),
        "case_names": [case.get("name") for case in cases],
        "compared_elements": compared_elements,
        "all_cases_bit_exact_on_compared_elements": True,
    }


def audit_production(evidence: Path, problems: list[str]) -> dict[str, Any]:
    path = evidence / "production_validation.json"
    data = load(path)
    conclusion = data.get("conclusion", {})
    default = data.get("default_off_import", {})
    state = data.get("selected_dispatch_state", {})
    leaf = data.get("selected_w2_leaf", {})
    region = data.get("production_compute_region", {})
    failure = data.get("fallback_and_failure", {})
    require(
        problems,
        data.get("manifest_sha256") == MANIFEST_SHA256,
        "production: manifest mismatch",
    )
    require(
        problems,
        default.get("cuda_initialized") is False
        and default.get("candidate_modules_loaded") == []
        and default.get("w2_initialization_requested") is False
        and default.get("w2_state", {}).get("enabled") is False
        and default.get("w13_state", {}).get("enabled") is False
        and default.get("activation_state", {}).get("enabled") is False,
        "production: default-off import performed candidate work",
    )
    expected_topology = {
        "deepep_mode": "auto",
        "dp_size": 8,
        "enable_dp_attention": True,
        "ep_num_redundant_experts": 0,
        "ep_size": 8,
        "moe_a2a_backend": "deepep",
        "moe_dp_size": 1,
        "moe_runner_backend": "deep_gemm",
        "pp_size": 1,
        "tp_size": 8,
    }
    require(
        problems,
        state.get("enabled") is True
        and state.get("variant") == "psum"
        and state.get("jit_use_nvrtc") is False
        and state.get("topology") == expected_topology,
        "production: explicit selector state changed",
    )
    leaf_call = leaf.get("candidate_call", {})
    require(
        problems,
        leaf.get("exactly_one_candidate_kernel_no_helper_or_copy") is True
        and len(leaf.get("events", [])) == 1
        and "6144u, 2048u" in leaf.get("events", [{}])[0].get("name", "")
        and "GemmType)5" in leaf.get("events", [{}])[0].get("name", "")
        and leaf_call.get("compiled_dims") == "nk"
        and leaf_call.get("disable_ue8m0_cast") is True
        and leaf_call.get("use_psum_layout") is True
        and leaf_call.get("ensure_zero_padding") is False
        and leaf_call.get("expected_m_for_psum_layout") == 1024,
        "production: selected leaf launch/ABI changed",
    )
    events = region.get("events", [])
    names = [event.get("name", "") for event in events]
    require(
        problems,
        len(events) == 3
        and "4096u, 6144u" in names[0]
        and "GemmType)1" in names[0]
        and "silu_mul_quant_contig_kernel" in names[1]
        and "6144u, 2048u" in names[2]
        and "GemmType)5" in names[2]
        and region.get("extra_helper_copy_set_events") == []
        and region.get("candidate_w2_calls") == 1
        and region.get("installed_stock_gemm_calls") == 1,
        "production: W13/activation/W2 substitution changed",
    )
    same_base = region.get("same_base_stock_comparison", {})
    candidate_call = region.get("candidate_w2_call", {})
    require(
        problems,
        same_base.get("passed") is True
        and same_base.get("valid_rows") == 32982
        and same_base.get("max_abs_error") == 0.0
        and candidate_call.get("activation_scale_dtype") == "torch.int32"
        and candidate_call.get("activation_scale_shape") == [35200, 4]
        and candidate_call.get("activation_scale_stride") == [1, 35200]
        and candidate_call.get("layout_shape") == [32]
        and candidate_call.get("layout_dtype") == "torch.int32",
        "production: exact same-base or packed endpoint ABI failed",
    )
    require(
        problems,
        failure.get("unsupported_shape_returned_false_before_candidate") is True
        and failure.get("selected_failure_propagated_without_stock_w2_retry")
        is True
        and failure.get("installed_stock_gemm_delta_on_failure") == 1
        and failure.get("failure_path_stock_gemm_identity") == "W13 only",
        "production: fallback/failure contract failed",
    )
    require(
        problems,
        conclusion
        == {
            "candidate_w2_launched_once": True,
            "endpoint_consumed_directly_without_new_launch_or_copy": True,
            "explicit_selection_never_silently_timed_stock": True,
            "production_default_enabled": False,
            "stock_activation_and_packed_quant": True,
            "task29_activation_candidate_disabled": True,
            "w13_stock": True,
        },
        "production: conclusion does not close",
    )
    for name, identity in data.get("source_provenance", {}).items():
        source = Path(identity.get("path", ""))
        require(
            problems,
            source.is_file() and sha256(source) == identity.get("file_sha256"),
            f"production: live source hash mismatch for {name}",
        )
    device = data.get("device", {})
    require(
        problems,
        device.get("name") == "NVIDIA B200"
        and device.get("capability") == [10, 0]
        and device.get("cuda_visible_devices") in {"2", "3"},
        "production: leased device provenance invalid",
    )
    return {
        "sha256": sha256(path),
        "device": device,
        "selected_leaf_event_count": len(leaf.get("events", [])),
        "production_event_count": len(events),
        "same_base_max_abs_error": same_base.get("max_abs_error"),
        "selected_failure_propagated_without_stock_w2_retry": failure.get(
            "selected_failure_propagated_without_stock_w2_retry"
        ),
        "conclusion": conclusion,
    }


def audit_codegen(evidence: Path, problems: list[str]) -> dict[str, Any]:
    directory = evidence / "codegen" / "psum"
    path = directory / "summary.json"
    data = load(path)
    require(
        problems,
        data.get("manifest_sha256") == MANIFEST_SHA256
        and data.get("variant") == "psum_stage8",
        "codegen: manifest or selected variant mismatch",
    )
    geometry = data.get("launch_geometry", {})
    require(
        problems,
        geometry.get("grid") == [148, 1, 1]
        and geometry.get("block") == [256, 1, 1]
        and geometry.get("ctas") == 148
        and geometry.get("ctas_per_cluster") == 2
        and geometry.get("clusters") == 74
        and geometry.get("dynamic_shared_memory_bytes") == 213804,
        "codegen: actual two-CTA launch geometry changed",
    )
    require(
        problems,
        data.get("resources")
        == {
            "registers_per_thread": 50,
            "stack_bytes": 0,
            "static_shared_memory_bytes": 1024,
            "local_bytes": 0,
            "dynamic_shared_memory_bytes": 213804,
            "total_shared_memory_bytes": 214828,
        },
        "codegen: stage-8 resource contract changed",
    )
    invariants = data.get("invariants", {})
    require(
        problems,
        bool(invariants) and all(value is True for value in invariants.values()),
        "codegen: a required 2CTA/TMEM/TMA/mbarrier invariant failed",
    )
    require(
        problems,
        data.get("generated_and_measured_cuda_source_identical") is True,
        "codegen: isolated and measured generated CUDA differ",
    )
    device = data.get("device", {})
    require(
        problems,
        device.get("name") == "NVIDIA B200"
        and device.get("capability") == [10, 0]
        and device.get("multi_processor_count") == 148
        and device.get("cuda_visible_devices") in {"2", "3"},
        "codegen: leased device provenance invalid",
    )
    artifact_hashes: dict[str, str] = {}
    for relative, recorded in data.get("retained_rebuild_artifacts", {}).items():
        artifact = directory / relative
        actual = sha256(artifact)
        artifact_hashes[relative] = actual
        require(
            problems,
            actual == recorded,
            f"codegen: retained artifact hash mismatch: {relative}",
        )
    for relative in data.get("compressed_artifacts", {}).values():
        artifact = directory / relative
        require(
            problems,
            artifact.is_file() and artifact.stat().st_size > 0,
            f"codegen: compressed artifact missing: {relative}",
        )
        artifact_hashes[relative] = sha256(artifact)

    manifest_path = directory / "build_manifest.json"
    manifest = load(manifest_path)
    source = manifest.get("source", {})
    variants = manifest.get("variants", {})
    require(
        problems,
        sha256(manifest_path) == MANIFEST_SHA256
        and source.get("commit") == DEEPCGEMM_COMMIT
        and source.get("cutlass_commit") == CUTLASS_COMMIT
        and source.get("fmt_commit") == FMT_COMMIT,
        "codegen: pinned source manifest changed",
    )
    expected_variants = {
        "stock": (8, False, STOCK_DSO_SHA256),
        "psum": (8, False, PSUM_DSO_SHA256),
        "stage7": (7, True, STAGE7_DSO_SHA256),
    }
    for name, (stages, patched, dso_hash) in expected_variants.items():
        record = variants.get(name, {})
        require(
            problems,
            record.get("pipeline_stages") == stages
            and record.get("patched") is patched
            and record.get("shared_object_sha256") == dso_hash,
            f"codegen: build variant mismatch: {name}",
        )
    return {
        "sha256": sha256(path),
        "device": device,
        "launch_geometry": geometry,
        "resources": data.get("resources"),
        "instruction_counts": {
            "ptx": data.get("ptx_instruction_counts"),
            "sass": data.get("sass_instruction_counts"),
            "elf": data.get("elf_attribute_counts"),
        },
        "invariants": invariants,
        "artifact_sha256": artifact_hashes,
    }


def audit(evidence: Path) -> dict[str, Any]:
    problems: list[str] = []
    runner_results = audit_runner_results(evidence, problems)
    route = audit_route(evidence, problems)
    correctness = audit_correctness(evidence, problems)
    production = audit_production(evidence, problems)
    codegen = audit_codegen(evidence, problems)

    leaf = runner_results["stock_rowmap_vs_psum_stage8_leaf_eager.json"]
    region = runner_results["stock_rowmap_vs_psum_stage8_region_eager.json"]
    stage7 = runner_results["psum_stage8_vs_stage7_leaf_eager.json"]
    stage7_nonregressive = all(
        all(
            float(series["estimates"][field]) >= 1.0
            for field in (
                "pooled_speedup",
                "order_balanced_speedup",
                "ab_median_speedup",
                "ba_median_speedup",
            )
        )
        for series in stage7["series"]
    )
    require(
        problems,
        leaf["auditor"]["performance_gate_passed"] is True,
        "terminal: selected stage-8 leaf did not pass",
    )
    require(
        problems,
        region["auditor"]["performance_gate_passed"] is False,
        "terminal: expected containing-region gate failure is absent",
    )
    require(
        problems,
        stage7_nonregressive is False,
        "terminal: stage7 unexpectedly meets the source non-regression gate",
    )

    return {
        "schema": "task30_w2_prefill_evidence_audit_v1",
        "passed": not problems,
        "problems": problems,
        "threshold": THRESHOLD,
        "runner_results": runner_results,
        "route_and_endpoint": route,
        "correctness": correctness,
        "production": production,
        "codegen": codegen,
        "stage7_source_effect_all_series_nonregressive": stage7_nonregressive,
        "authoritative_execution_mode": "eager",
        "terminal_disposition": "no-replacement",
        "production_default_enabled": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "evidence",
        nargs="?",
        type=Path,
        default=HERE / "evidence" / "30_moe_w2_prefill_psum",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = audit(args.evidence.expanduser().resolve())
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + f".{os.getpid()}.tmp")
        temporary.write_text(rendered)
        os.replace(temporary, output)
    print(rendered, end="")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
