#!/usr/bin/env python3
"""Audit and package the terminal Task 09 evidence bundle."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serving_native.task09_performance_audit import audit_documents

EXPECTED_HARNESS_BASE = "621ae756daf7335aa5d2677872357c67721ece4c"
EXPECTED_SGLANG_HEAD = "4024710430a696b93f0d8347a2b484425aa091a7"
MINIMUM_FREE_BYTES = 8 * 1024**3
MEASUREMENT_HEADS = {
    "a0": "a997dcac56886c84fee39e8abd94cdb8291fa46a",
    "a1_nk": "ed3386dbc8e0798ecef618cad17a5051423210e0",
    "a1_mnk": "ed3386dbc8e0798ecef618cad17a5051423210e0",
    "b1": "55924f3cc6807a370c93a8d592e47c1d0c53863b",
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _run(command: list[str], *, cwd: Path) -> str:
    return subprocess.run(
        command,
        cwd=cwd,
        check=True,
        text=True,
        capture_output=True,
    ).stdout.strip()


def _json(path: Path) -> dict[str, Any]:
    return json.loads(path.resolve(strict=True).read_text())


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _copy(source: Path, target: Path) -> None:
    source = source.resolve(strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)


def _gzip_copy(source: Path, target: Path) -> None:
    source = source.resolve(strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as input_file, target.open("wb") as raw_output:
        with gzip.GzipFile(
            filename="",
            mode="wb",
            fileobj=raw_output,
            compresslevel=9,
            mtime=0,
        ) as output_file:
            shutil.copyfileobj(input_file, output_file)


def _git_blob_sha(repo: Path, commit: str, relative: str) -> str:
    blob = subprocess.run(
        ["git", "show", f"{commit}:{relative}"],
        cwd=repo,
        check=True,
        capture_output=True,
    ).stdout
    return _sha256_bytes(blob)


def _directory_size(root: Path) -> int:
    return sum(
        path.stat().st_size for path in root.rglob("*") if path.is_file()
    )


def _artifact(path: Path) -> dict[str, Any]:
    path = path.resolve(strict=True)
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _audit_source_provenance(
    *,
    harness: Path,
    sglang: Path,
    cache: Path,
    documents: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    harness_head = _run(["git", "rev-parse", "HEAD"], cwd=harness)
    sglang_head = _run(["git", "rev-parse", "HEAD"], cwd=sglang)
    statuses = {
        "kernel_harness": _run(
            ["git", "status", "--porcelain"],
            cwd=harness,
        ),
        "sglang": _run(["git", "status", "--porcelain"], cwd=sglang),
    }
    _require(
        statuses == {"kernel_harness": "", "sglang": ""},
        "both worktrees must be clean before evidence packaging",
    )
    _require(
        sglang_head == EXPECTED_SGLANG_HEAD,
        "SGLang terminal head changed",
    )
    _require(
        _run(
            ["git", "merge-base", EXPECTED_HARNESS_BASE, harness_head],
            cwd=harness,
        )
        == EXPECTED_HARNESS_BASE,
        "Task 09 harness history does not descend from the required base",
    )
    for name, commit in MEASUREMENT_HEADS.items():
        _require(
            _run(["git", "merge-base", commit, harness_head], cwd=harness)
            == commit,
            f"{name} measurement commit is not an ancestor",
        )
        environment = documents[name]["environment"]
        _require(
            environment["kernel_harness"]["head"] == commit
            and environment["kernel_harness"]["status"] == ""
            and environment["sglang"]["head"] == EXPECTED_SGLANG_HEAD
            and environment["sglang"]["status"] == "",
            f"{name} did not record clean exact source heads",
        )

    source_expectations = {
        "serving_native/task09_a0_boundaries.py": (
            MEASUREMENT_HEADS["a0"],
            None,
        ),
        "serving_native/task09_a1_probe.py": (
            MEASUREMENT_HEADS["a1_nk"],
            None,
        ),
        "serving_native/task09_b1_probe.py": (
            MEASUREMENT_HEADS["b1"],
            None,
        ),
        "serving_native/task09_correctness.py": (
            harness_head,
            documents["correctness"]["artifacts"]["probe"]["sha256"],
        ),
        "serving_native/task09_binary_audit.py": (
            harness_head,
            None,
        ),
        "serving_native/task09_nsys_probe.py": (
            harness_head,
            documents["nsys"]["probe"]["sha256"],
        ),
        "serving_native/candidates/task09_cutlass_b1.py": (
            harness_head,
            documents["b1"]["binaries"]["cutlass_module"]["build"][
                "builder_sha256"
            ],
        ),
        "serving_native/candidates/task09_cutlass_packed_k128.cu": (
            harness_head,
            documents["b1"]["binaries"]["cutlass_module"]["build"][
                "source_sha256"
            ],
        ),
        "serving_native/task09_performance_audit.py": (
            harness_head,
            None,
        ),
        "serving_native/test_task09_contract.py": (
            harness_head,
            None,
        ),
        "serving_native/test_task09_performance_audit.py": (
            harness_head,
            None,
        ),
        "serving_native/task09_finalize.py": (
            harness_head,
            None,
        ),
    }
    checks = {}
    for relative, (commit, recorded) in source_expectations.items():
        path = harness / relative
        on_disk = _sha256(path)
        committed = _git_blob_sha(harness, commit, relative)
        if recorded is None:
            recorded = on_disk
        passed = on_disk == committed == recorded
        _require(passed, f"source provenance mismatch: {relative}")
        checks[relative] = {
            "measurement_or_packaging_commit": commit,
            "recorded_sha256": recorded,
            "committed_blob_sha256": committed,
            "on_disk_sha256": on_disk,
            "passed": passed,
        }

    module_path = Path(documents["b1"]["binaries"]["cutlass_module"]["path"])
    module = _artifact(module_path)
    _require(
        module["sha256"]
        == documents["correctness"]["artifacts"]["module"]["sha256"]
        == documents["binary"]["b1_measured_module"]["artifact"]["sha256"]
        == documents["nsys"]["module"]["sha256"],
        "measured CUTLASS module identity diverged",
    )
    return {
        "schema": "task09_source_provenance_v1",
        "passed": True,
        "required_initial_heads": {
            "kernel_harness": EXPECTED_HARNESS_BASE,
            "sglang": EXPECTED_SGLANG_HEAD,
        },
        "current_heads_before_packaging": {
            "kernel_harness": harness_head,
            "sglang": sglang_head,
        },
        "worktree_status_before_packaging": statuses,
        "clean_measurement_commits": MEASUREMENT_HEADS,
        "source_checks": checks,
        "measured_cutlass_module": module,
    }


def _audit_final_inputs(
    documents: dict[str, dict[str, Any]],
) -> None:
    correctness = documents["correctness"]
    binary = documents["binary"]
    nsys = documents["nsys"]
    b1 = documents["b1"]
    _require(
        correctness.get("schema") == "task09_correctness_fault_graph_v1"
        and correctness.get("passed") is True
        and all(correctness.get("summary", {}).values()),
        "correctness/fault/graph input failed",
    )
    _require(
        correctness.get("dimensions") == {"m": 4096, "n": 6144, "k": 2048}
        and correctness.get("non_default_stream") is True
        and correctness.get("graph_performance_promotional") is False
        and correctness["production_pdl"]["cutlass_launch_with_pdl"] is True,
        "correctness execution contract mismatch",
    )
    _require(
        binary.get("schema") == "task09_binary_audit_v1"
        and all(
            binary.get(field) is True
            for field in (
                "passed",
                "stock_passed",
                "b1_passed",
                "graph_geometry_passed",
            )
        ),
        "binary audit failed",
    )
    policy = binary["compiler_intent_and_execution_policy"]
    _require(
        policy == {
            "ptx": "compiler intent only",
            "sass": "executed truth from each measured cubin/module",
            "promotion": "paired containing-region latency, not instruction presence",
        },
        "binary truth policy mismatch",
    )
    counts = binary["b1_measured_module"]["counts"]
    _require(
        counts["ptx_tcgen05_mma_cta_group_2"] > 0
        and counts["sass_utcqmma_2cta"] > 0
        and counts["sass_clc_markers"] > 0
        and counts["sass_mbarrier_markers"] > 0
        and counts["sass_tma_markers"] > 0
        and counts["sass_local_load_or_store"] == 0
        and counts["resource_stack_zero"] > 0
        and counts["resource_local_zero"] > 0,
        "B1 executed-binary contract failed",
    )
    _require(
        all(
            binary["graph_geometry"][name]["clusters"] == [[2, 1, 1]]
            and binary["graph_geometry"][name]["nodes"][0]["cluster"]
            == [2, 1, 1]
            for name in ("b1_128", "b1_256")
        ),
        "B1 graph cluster is not 2x1x1",
    )
    _require(
        b1.get("decision") == "reject_b1_portfolio_at_leaf"
        and b1["bounded_portfolio"]["material_candidate_binaries"] == 2
        and b1["bounded_portfolio"]["refinement_eligible"] is False,
        "bounded B1 decision mismatch",
    )
    _require(
        binary["stock_measured_binaries"]["b1_stock_dynamic"]["artifact"][
            "sha256"
        ]
        == b1["binaries"]["stock_dynamic"]["cubin"]["sha256"],
        "authoritative B1 stock cubin was not audited",
    )
    _require(
        nsys.get("schema") == "task09_nsys_probe_v1"
        and nsys.get("passed") is True
        and nsys.get("qualitative_only") is True
        and nsys.get("performance_claim_permitted") is False
        and nsys.get("orders") == ["AB", "BA", "AB", "BA", "AB", "BA"]
        and nsys["leaf_correctness"]["bitwise"] is True
        and nsys["region_correctness"]["bitwise"] is True,
        "Nsys qualitative capture contract failed",
    )


def _copy_binary_truth(binary_root: Path, evidence: Path) -> None:
    directories = (
        "a0_dynamic",
        "a1_nk_dynamic",
        "a1_nk",
        "a1_mnk_dynamic",
        "a1_mnk",
        "b1_stock_dynamic",
        "b1_cutlass_measured",
    )
    for name in directories:
        source = binary_root / name
        target = evidence / "binary_truth" / name
        for filename in ("resources.txt", "symbols.txt"):
            _copy(source / filename, target / filename)
        _gzip_copy(source / "sass.txt", target / "sass.txt.gz")
        if name == "b1_cutlass_measured":
            _gzip_copy(
                source / "embedded_ptx.txt",
                target / "embedded_ptx.txt.gz",
            )
    for path in sorted((binary_root / "stock_ptx").glob("*/*.ptx")):
        _gzip_copy(
            path,
            evidence
            / "binary_truth"
            / "stock_exact_ptx"
            / f"{path.parent.name}.ptx.gz",
        )
    for name in ("nvcc", "nvdisasm", "cuobjdump"):
        _copy(
            binary_root / f"{name}_version.txt",
            evidence / "binary_truth" / f"{name}_version.txt",
        )


def _refresh_manifests(evidence: Path) -> None:
    final_manifest = evidence / "FINAL_MANIFEST.json"
    sums = evidence / "SHA256SUMS"
    payload = [
        path
        for path in sorted(evidence.rglob("*"))
        if path.is_file() and path not in {final_manifest, sums}
    ]
    _write_json(
        final_manifest,
        {
            "schema": "task09_final_manifest_v1",
            "terminal_disposition": "no-replacement",
            "production_default": "off",
            "file_count_excluding_manifests": len(payload),
            "files": {
                path.relative_to(evidence).as_posix(): {
                    "sha256": _sha256(path),
                    "size_bytes": path.stat().st_size,
                }
                for path in payload
            },
        },
    )
    all_files = [
        path
        for path in sorted(evidence.rglob("*"))
        if path.is_file() and path != sums
    ]
    sums.write_text(
        "".join(
            f"{_sha256(path)}  {path.relative_to(evidence).as_posix()}\n"
            for path in all_files
        )
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harness-root", type=Path, required=True)
    parser.add_argument("--sglang-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    args = parser.parse_args()
    harness = args.harness_root.resolve(strict=True)
    sglang = args.sglang_root.resolve(strict=True)
    cache = args.cache_root.resolve(strict=True)
    evidence = args.evidence_root.resolve()
    evidence.mkdir(parents=True, exist_ok=True)

    paths = {
        "a0": cache / "a0_boundaries_valid/result.json",
        "a1_nk": cache / "a1_nk_valid/result.json",
        "a1_mnk": cache / "a1_mnk_valid/result.json",
        "b1": cache / "b1_profiled_final/result.json",
        "correctness": cache / "correctness_final/result.json",
        "binary": (
            cache
            / "binary_audit_authoritative_v2"
            / "binary_audit.json"
        ),
        "nsys": cache / "nsys_profiled_final/probe.json",
    }
    documents = {name: _json(path) for name, path in paths.items()}
    _audit_final_inputs(documents)
    performance = audit_documents(
        a0_path=paths["a0"],
        a1_nk_path=paths["a1_nk"],
        a1_mnk_path=paths["a1_mnk"],
        b1_path=paths["b1"],
    )
    _require(
        performance["passed"] is True
        and performance["terminal_predecessor_gate_passed"] is False,
        "paired performance audit did not establish the terminal veto",
    )
    provenance = _audit_source_provenance(
        harness=harness,
        sglang=sglang,
        cache=cache,
        documents=documents,
    )

    for name, path in paths.items():
        target = (
            "runtime/nsys_probe.json"
            if name == "nsys"
            else f"results/{name}.json"
        )
        _copy(path, evidence / target)
    _write_json(evidence / "results/performance.audit.json", performance)
    _write_json(evidence / "SOURCE_PROVENANCE.json", provenance)
    _copy(
        cache / "cutlass_build/task09_b1/build_manifest.json",
        evidence / "builds/cutlass_build_manifest.json",
    )
    nsys_root = cache / "nsys_profiled_final"
    for filename in (
        "stats_cuda_api_sum.csv",
        "stats_cuda_gpu_kern_sum.csv",
        "stats_nvtx_gpu_proj_sum.csv",
    ):
        _copy(nsys_root / filename, evidence / "runtime" / filename)
    _gzip_copy(
        nsys_root / "task09.nsys-rep",
        evidence / "runtime/task09.nsys-rep.gz",
    )

    physical_uuids = set()
    for lane in (
        documents["b1"]["identity_control"],
        *documents["b1"]["variants"].values(),
    ):
        for series in lane["series"]:
            for clock_name in ("clock_before", "clock_after"):
                raw = series[clock_name]["raw"]
                physical_uuids.add(raw.split(",")[1].strip())
    _require(
        physical_uuids
        == {"GPU-30b619de-87f2-1862-0d07-a595da8fe417"},
        "paired B1 series crossed physical GPUs",
    )
    _write_json(
        evidence / "runtime/profiler_manifest.json",
        {
            "schema": "task09_profiler_manifest_v1",
            "passed": True,
            "same_scheduler_wrapper_invocation_as_authoritative_b1_pairs": True,
            "physical_gpu_uuid": next(iter(physical_uuids)),
            "capture_is_qualitative_only": True,
            "authoritative_latency_source": _artifact(paths["b1"]),
            "artifacts": {
                filename: _artifact(nsys_root / filename)
                for filename in (
                    "probe.json",
                    "stats_cuda_api_sum.csv",
                    "stats_cuda_gpu_kern_sum.csv",
                    "stats_nvtx_gpu_proj_sum.csv",
                    "task09.nsys-rep",
                    "task09.sqlite",
                )
            },
            "committed_capture": "runtime/task09.nsys-rep.gz",
        },
    )
    _copy_binary_truth(
        cache / "binary_audit_authoritative_v2",
        evidence,
    )

    disk = shutil.disk_usage(cache)
    _require(
        disk.free >= MINIMUM_FREE_BYTES,
        "free disk fell below the 8 GiB stop threshold",
    )
    _write_json(
        evidence / "runtime/environment.json",
        {
            "schema": "task09_environment_v1",
            "passed": True,
            "hardware": {
                "gpu": "NVIDIA B200",
                "sm": "sm_100",
                "sms": 148,
                "driver": "610.43.02",
                "host_gpu_count": 4,
                "authoritative_b1_physical_uuid": next(
                    iter(physical_uuids)
                ),
            },
            "stack": {
                "cuda_toolkit": "13.2.78",
                "torch": documents["b1"]["environment"]["torch"],
                "torch_cuda_runtime": documents["b1"]["environment"][
                    "torch_cuda"
                ],
                "triton": "3.6.0",
                "ncu": "2026.1.1",
                "nsys": "2025.6.3",
                "cutlass": "4.2.1",
                "cutlass_commit": (
                    "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"
                ),
                "deep_gemm": "0.1.4",
                "deep_gemm_extension_sha256": documents["b1"]["module"][
                    "extension_sha256"
                ],
            },
            "repositories": provenance["current_heads_before_packaging"],
            "cache_and_disk_at_packaging": {
                "cache_root": str(cache),
                "cache_size_bytes": _directory_size(cache),
                "filesystem_total_bytes": disk.total,
                "filesystem_used_bytes": disk.used,
                "filesystem_free_bytes": disk.free,
                "minimum_free_bytes": MINIMUM_FREE_BYTES,
                "resource_guard_passed": True,
            },
            "scheduler_policy": {
                "single_b200_wrapper": (
                    "/home/qinhaiyan/glm52-goal-runs/"
                    "with_flexible_gpu.sh -- <command>"
                ),
                "cuda_outside_wrapper": False,
                "tp4_relabelled_as_tp8": False,
            },
        },
    )

    _write_json(
        evidence / "TERMINAL_DISPOSITION.json",
        {
            "schema": "task09_terminal_disposition_v1",
            "terminal_disposition": "no-replacement",
            "production_default": "off",
            "reason": (
                "Neither DeepGEMM fixed dimensions nor either genuine "
                "CUTLASS two-SM leaf candidate passed all four >=1.03 "
                "estimators in any required three-series promotion set."
            ),
            "local_gates": {
                "a0_identity_boundaries": True,
                "raw_pair_recomputation": True,
                "correctness_fault_immutability": True,
                "leaf_and_region_graph_liveness": True,
                "exact_measured_binary": True,
                "nsys_qualitative_critical_path": True,
                "candidate_performance": False,
            },
            "candidate_leaf_performance": {
                name: [
                    series["recomputed"]
                    for series in lane["series"]
                ]
                for name, lane in performance["candidates"].items()
            },
            "downstream_candidate_performance_lanes": {
                "bf16_apply_eager": "ineligible_after_leaf_veto",
                "complete_shared_mlp_eager": "ineligible_after_leaf_veto",
                "checkpoint_tp8_overlap_merge": (
                    "unavailable_and_ineligible_after_leaf_veto"
                ),
                "graph_performance": (
                    "nonpromotional_because_frozen_prefill_route_is_eager"
                ),
            },
            "ncu_executed": False,
            "ncu_reason": (
                "The best CUTLASS candidate remained far more than 3% "
                "behind stock, so the plan's bounded refinement/NCU trigger "
                "was not reached."
            ),
            "additional_refinement_compiled": False,
            "checkpoint_tp8_acceptance": "not-run-unavailable",
            "checkpoint_absence_does_not_change_disposition": True,
            "sglang_source_changed": False,
        },
    )
    _refresh_manifests(evidence)
    print(
        json.dumps(
            {
                "passed": True,
                "evidence_root": str(evidence),
                "terminal_disposition": "no-replacement",
                "manifest_sha256": _sha256(
                    evidence / "FINAL_MANIFEST.json"
                ),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
