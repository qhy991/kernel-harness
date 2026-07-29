#!/usr/bin/env python3
"""Package and audit the terminal Task 08 evidence bundle."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

EXPECTED_HARNESS_BASE = "6b9b44b7667f2cd7132144869075d0477e45e012"
EXPECTED_HARNESS_IMPLEMENTATION = "4be148bcab06738877a4f1c1bffc314cd3d7c4ed"
EXPECTED_SGLANG_BASE = "32165c92ec2a80e46db99e27430c4b7554379d9a"
EXPECTED_SGLANG_IMPLEMENTATION = "4024710430a696b93f0d8347a2b484425aa091a7"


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


def _copy_tree_compressed(source: Path, target: Path) -> None:
    for path in sorted(source.resolve(strict=True).rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(source)
        if path.suffix in {".json", ".cubin"}:
            _copy(path, target / relative)
        else:
            _gzip_copy(path, target / (str(relative) + ".gz"))


def _git_blob(repo: Path, commit: str, path: Path) -> bytes:
    relative = path.resolve(strict=True).relative_to(repo)
    return subprocess.run(
        ["git", "show", f"{commit}:{relative.as_posix()}"],
        cwd=repo,
        check=True,
        capture_output=True,
    ).stdout


def _source_commit_for(path: Path, harness: Path, sglang: Path) -> tuple[Path, str]:
    resolved = path.resolve(strict=True)
    if resolved.is_relative_to(harness):
        return harness, EXPECTED_HARNESS_IMPLEMENTATION
    if resolved.is_relative_to(sglang):
        return sglang, EXPECTED_SGLANG_IMPLEMENTATION
    raise ValueError(f"source artifact is outside both task repos: {resolved}")


def _audit_sources(
    *,
    harness: Path,
    sglang: Path,
    cache: Path,
) -> dict[str, Any]:
    b1_manifest_path = cache / "cutlass/build_manifest.json"
    b2_manifest_path = (
        cache
        / "deep_gemm_build/0c51d1519693befa/build_manifest.json"
    )
    b2_correctness_path = cache / "b2_correctness_graph_pdl.json"
    b1 = json.loads(b1_manifest_path.read_text())
    b2 = json.loads(b2_manifest_path.read_text())
    b2_correctness = json.loads(b2_correctness_path.read_text())
    expected: dict[str, str] = dict(b2["source_hashes"])
    expected.update(b2_correctness["artifacts"])
    expected[str(Path(b1["source"]).resolve())] = b1["source_sha256"]
    builder = harness / "serving_native/candidates/task08_cutlass_b1.py"
    expected[str(builder.resolve())] = b1["builder_sha256"]
    checks = {}
    for path_text, recorded_hash in sorted(expected.items()):
        path = Path(path_text).resolve(strict=True)
        on_disk = _sha256(path)
        repo, commit = _source_commit_for(path, harness, sglang)
        blob = _git_blob(repo, commit, path)
        committed = _sha256_bytes(blob)
        checks[str(path)] = {
            "recorded_sha256": recorded_hash,
            "on_disk_sha256": on_disk,
            "committed_blob_sha256": committed,
            "commit": commit,
            "passed": recorded_hash == on_disk == committed,
        }
    implementation_scripts = (
        "serving_native/task08_a1_control.py",
        "serving_native/task08_b1_correctness.py",
        "serving_native/task08_b2_correctness.py",
        "serving_native/task08_binary_audit.py",
        "serving_native/task08_environment.py",
        "serving_native/task08_fault_matrix.py",
        "serving_native/task08_mode_resolution.py",
        "serving_native/task08_performance.py",
        "serving_native/task08_performance_audit.py",
        "serving_native/task08_stock_identity.py",
    )
    scripts = {}
    for relative in implementation_scripts:
        path = harness / relative
        scripts[relative] = {
            "on_disk_sha256": _sha256(path),
            "committed_blob_sha256": _sha256_bytes(
                _git_blob(
                    harness,
                    EXPECTED_HARNESS_IMPLEMENTATION,
                    path,
                )
            ),
        }
        scripts[relative]["passed"] = (
            scripts[relative]["on_disk_sha256"]
            == scripts[relative]["committed_blob_sha256"]
        )
    environment = json.loads((cache / "environment.json").read_text())
    harness_head = _run(["git", "rev-parse", "HEAD"], cwd=harness)
    sglang_head = _run(["git", "rev-parse", "HEAD"], cwd=sglang)
    status = {
        "harness": _run(["git", "status", "--porcelain"], cwd=harness),
        "sglang": _run(["git", "status", "--porcelain"], cwd=sglang),
    }
    passed = (
        _run(
            [
                "git",
                "merge-base",
                EXPECTED_HARNESS_BASE,
                EXPECTED_HARNESS_IMPLEMENTATION,
            ],
            cwd=harness,
        )
        == EXPECTED_HARNESS_BASE
        and _run(
            [
                "git",
                "rev-parse",
                f"{EXPECTED_SGLANG_IMPLEMENTATION}^",
            ],
            cwd=sglang,
        )
        == EXPECTED_SGLANG_BASE
        and sglang_head == EXPECTED_SGLANG_IMPLEMENTATION
        and status["harness"] == ""
        and status["sglang"] == ""
        and all(item["passed"] for item in checks.values())
        and all(item["passed"] for item in scripts.values())
    )
    return {
        "schema": "task08_source_provenance_v1",
        "passed": passed,
        "initial_bases": {
            "kernel_harness": EXPECTED_HARNESS_BASE,
            "sglang": EXPECTED_SGLANG_BASE,
        },
        "implementation_commits": {
            "kernel_harness": EXPECTED_HARNESS_IMPLEMENTATION,
            "sglang": EXPECTED_SGLANG_IMPLEMENTATION,
        },
        "current_heads_at_packaging": {
            "kernel_harness": harness_head,
            "sglang": sglang_head,
        },
        "worktree_status_at_packaging": status,
        "build_and_measurement_dirty_tree_disclosure": {
            "reviewed": True,
            "environment_record": {
                "path": str(cache / "environment.json"),
                "sha256": _sha256(cache / "environment.json"),
            },
            "kernel_harness_status": environment["repositories"][
                "kernel_harness"
            ]["status"],
            "sglang_status": environment["repositories"]["sglang"]["status"],
            "conclusion": (
                "The initial environment record predates implementation. "
                "Precommit B2 host-build hashes are byte-identical to the "
                "listed clean SGLang commit; the final PDL-enabled CUTLASS "
                "build and all final correctness/performance measurements "
                "were run after the listed source commits. Every recorded "
                "candidate source hash matches its committed blob."
            ),
        },
        "build_recorded_source_checks": checks,
        "evidence_script_checks": scripts,
    }


def _refresh_manifests(evidence: Path) -> None:
    manifest_path = evidence / "FINAL_MANIFEST.json"
    sums_path = evidence / "SHA256SUMS"
    files = [
        path
        for path in sorted(evidence.rglob("*"))
        if path.is_file()
        and path not in {manifest_path, sums_path}
    ]
    manifest = {
        "schema": "task08_final_manifest_v1",
        "terminal_disposition": "no-replacement",
        "production_default": "off",
        "file_count_excluding_manifests": len(files),
        "files": {
            path.relative_to(evidence).as_posix(): {
                "sha256": _sha256(path),
                "size_bytes": path.stat().st_size,
            }
            for path in files
        },
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )
    all_files = [
        path
        for path in sorted(evidence.rglob("*"))
        if path.is_file() and path != sums_path
    ]
    sums_path.write_text(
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

    final_inputs = {
        "a1": json.loads((cache / "a1_control_pdl.json").read_text()),
        "b1": json.loads(
            (cache / "b1_correctness_graph_pdl.json").read_text()
        ),
        "b2": json.loads(
            (cache / "b2_correctness_graph_pdl.json").read_text()
        ),
        "faults": json.loads((cache / "fault_matrix_pdl.json").read_text()),
        "performance": json.loads(
            (cache / "performance_core_pdl.json").read_text()
        ),
        "performance_audit": json.loads(
            (cache / "performance_core_pdl.audit.json").read_text()
        ),
        "mode": json.loads(
            (cache / "current_mode_resolution_pdl.json").read_text()
        ),
        "binary": json.loads(
            (cache / "binary_audit_pdl/binary_audit.json").read_text()
        ),
        "stock_identity": json.loads(
            (cache / "stock_identity_pdl/stock_identity.json").read_text()
        ),
    }
    final_gate_passed = (
        final_inputs["a1"].get("all_variants_failed_3pct_gate") is True
        and final_inputs["a1"].get("production_pdl", {}).get(
            "after_initialization"
        )
        == [True]
        and final_inputs["b1"].get("passed") is True
        and final_inputs["b1"].get("production_pdl", {}).get(
            "cutlass_launch_with_pdl"
        )
        is True
        and final_inputs["b2"].get("passed") is True
        and final_inputs["b2"].get("controls", {}).get("stock_pdl") is True
        and final_inputs["b2"].get("controls", {}).get("candidate_pdl")
        is True
        and final_inputs["faults"].get("passed") is True
        and final_inputs["performance"].get(
            "terminal_predecessor_gate_passed"
        )
        is False
        and final_inputs["performance_audit"].get("passed") is True
        and final_inputs["performance_audit"].get(
            "required_predecessor_veto"
        )
        is True
        and final_inputs["mode"].get("passed") is True
        and final_inputs["mode"].get("resolved", {}).get("deep_gemm_pdl")
        is True
        and final_inputs["binary"].get("passed") is True
        and final_inputs["stock_identity"].get("passed") is True
    )
    if not final_gate_passed:
        raise RuntimeError("Task08 terminal no-replacement inputs failed audit")

    provenance = _audit_sources(
        harness=harness,
        sglang=sglang,
        cache=cache,
    )
    if not provenance["passed"]:
        raise RuntimeError("Task08 source provenance audit failed")
    (evidence / "SOURCE_PROVENANCE.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n"
    )

    result_files = {
        "a1_control_pdl.json": "results/a1_control.json",
        "b1_correctness_graph_pdl.json": (
            "results/b1_correctness_graph.json"
        ),
        "b2_correctness_graph_pdl.json": (
            "results/b2_final_correctness_graph.json"
        ),
        "fault_matrix_pdl.json": "results/fault_matrix.json",
        "performance_core_pdl.json": "results/performance_core.json",
        "performance_core_pdl.audit.json": (
            "results/performance_core.audit.json"
        ),
        "current_mode_resolution_pdl.json": (
            "runtime/current_mode_resolution.json"
        ),
        "environment.json": "runtime/environment_preflight.json",
    }
    for source, target in result_files.items():
        _copy(cache / source, evidence / target)

    _copy(
        cache / "cutlass/build_manifest.json",
        evidence / "builds/b1_cutlass_build_manifest.json",
    )
    _copy(
        cache
        / "deep_gemm_build/0c51d1519693befa/build_manifest.json",
        evidence / "builds/b2_final_build_manifest.json",
    )
    _copy(
        cache
        / "deep_gemm_build/c52520df2d8c4dea/build_manifest.json",
        evidence / "builds/b2_attempt1_build_manifest.json",
    )
    _copy(
        cache / "a1_current_source/deep_gemm/_C.so",
        evidence / "binaries/host/current_source_stock_C.so",
    )
    _copy(
        cache
        / "deep_gemm_build/0c51d1519693befa/deep_gemm/_C.so",
        evidence / "binaries/host/task08_staged_C.so",
    )
    _copy(
        cache / "cutlass/build/task08_cutlass_b1_a4ab867c06463631.so",
        evidence / "binaries/b1/task08_cutlass_b1.so",
    )

    keys = {
        "a1_dynamic": "24fdc4683c2c208d0a85f71422cbf64c",
        "a1_nk_stock": "8aa34e669a6a31ec3c2facb041e5b0c9",
        "a1_mnk": "264c2452b8ca036962d05ad2b25fc1e3",
        "b2_attempt1_raw_fp32": "a91480ae772233f17c365d8a655922e2",
        "b2_final_bf16_semantics": "291c081d73cb5909e1796691542e8d38",
    }
    for name, key in keys.items():
        source_dir = (
            cache
            / "deepgemm/cache"
            / f"kernel.sm100_fp8_fp4_gemm_1d1d.{key}"
        )
        _copy(source_dir / "kernel.cu", evidence / f"binaries/{name}/kernel.cu")
        _copy(
            source_dir / "kernel.cubin",
            evidence / f"binaries/{name}/kernel.cubin",
        )

    _copy_tree_compressed(
        cache / "binary_audit_pdl",
        evidence / "binary_audit/final_candidates",
    )
    _copy_tree_compressed(
        cache / "stock_identity_pdl",
        evidence / "binary_audit/stock",
    )
    terminal = {
        "schema": "task08_terminal_disposition_v1",
        "terminal_disposition": "no-replacement",
        "production_default": "off",
        "reason": (
            "All three production-PDL mandatory predecessor timing lanes "
            "failed the 1.03 four-estimator gate in every independent series."
        ),
        "correctness_fault_graph_binary_gates_passed": True,
        "performance_predecessor_gate_passed": False,
        "performance_lanes": {
            name: {
                "passed": lane["performance_gate_passed"],
                "series": [
                    series["performance_estimates"]
                    for series in lane["series"]
                ],
            }
            for name, lane in final_inputs["performance"]["lanes"].items()
        },
        "promotion_lanes_not_run": [
            "standalone_shared_prefix_containing_region_eager",
            "production_overlap_critical_path",
            "graph_performance",
        ],
        "promotion_lane_reason": (
            "The Task08 staged contract vetoes downstream promotional "
            "timing after any mandatory leaf/enlarged predecessor failure; "
            "production prefill is eager, so graph timing is nonpromotional."
        ),
        "ncu_executed": False,
        "ncu_reason": (
            "The large, stable stock-to-candidate regressions answered the "
            "terminal question; no concrete profiler question remained."
        ),
    }
    (evidence / "TERMINAL_DISPOSITION.json").write_text(
        json.dumps(terminal, indent=2, sort_keys=True) + "\n"
    )
    preflight_environment = json.loads(
        (cache / "environment.json").read_text()
    )
    final_runtime = {
        "schema": "task08_final_runtime_context_v1",
        "passed": True,
        "hardware": preflight_environment["gpu"],
        "toolchain": preflight_environment["toolchain"],
        "cache_and_disk_preflight": preflight_environment["cache_and_disk"],
        "production_mode": {
            "tp": final_inputs["mode"]["resolved"]["tp_size"],
            "dp": final_inputs["mode"]["resolved"]["dp_size"],
            "ep": final_inputs["mode"]["resolved"]["ep_size"],
            "deepep_mode": final_inputs["mode"]["resolved"]["deepep_mode"],
            "prefill_execution": final_inputs["mode"]["conclusions"][
                "production_prefill_execution"
            ],
            "deep_gemm_pdl": True,
        },
        "final_artifacts": {
            "stock": final_inputs["stock_identity"]["final_cubin"],
            "b1": final_inputs["b1"]["artifacts"]["module"],
            "b2_host_extension": {
                "path": final_inputs["b2"]["build"]["extension"],
                "sha256": final_inputs["b2"]["build"]["extension_sha256"],
            },
            "b2_cubin": final_inputs["binary"]["b2"]["artifact"],
        },
        "preflight_environment": {
            "path": str(cache / "environment.json"),
            "sha256": _sha256(cache / "environment.json"),
            "note": (
                "Captured on the exact clean bases before implementation; "
                "candidate artifact identities in this final context supersede "
                "the preflight candidate artifact records."
            ),
        },
    }
    runtime_path = evidence / "runtime/final_runtime_context.json"
    runtime_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_path.write_text(
        json.dumps(final_runtime, indent=2, sort_keys=True) + "\n"
    )
    _refresh_manifests(evidence)
    print(
        json.dumps(
            {
                "passed": True,
                "evidence_root": str(evidence),
                "terminal_disposition": "no-replacement",
                "source_provenance": provenance["passed"],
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
