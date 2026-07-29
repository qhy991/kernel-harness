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
EXPECTED_HARNESS_IMPLEMENTATION = "1c80686374577b3c773bcd8cffc24de4b4c4f14a"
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
    b2_correctness_path = cache / "b2_correctness_graph_v2.json"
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
                "rev-parse",
                f"{EXPECTED_HARNESS_IMPLEMENTATION}^",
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
                "Builds and measurements were made from the disclosed task "
                "source changes before commit. Every build-recorded candidate "
                "source hash is byte-identical to the clean committed blobs "
                "listed here; no unrelated source change was present in the "
                "SGLang worktree."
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
        "a1_control.json": "results/a1_control.json",
        "b1_correctness_graph.json": "results/b1_correctness_graph.json",
        "b2_correctness_graph.json": (
            "results/b2_attempt1_failed_correctness.json"
        ),
        "b2_correctness_graph_v2.json": (
            "results/b2_final_correctness_graph.json"
        ),
        "fault_matrix_v2.json": "results/fault_matrix.json",
        "performance_core_v1.json": "results/performance_core.json",
        "performance_core_v1.audit.json": (
            "results/performance_core.audit.json"
        ),
        "current_mode_resolution.json": (
            "runtime/current_mode_resolution.json"
        ),
        "environment.json": "runtime/environment.json",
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
        cache / "cutlass/build/task08_cutlass_b1_d9b3245c300703bb.so",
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
        cache / "binary_audit",
        evidence / "binary_audit/final_candidates",
    )
    _copy_tree_compressed(
        cache / "stock_identity",
        evidence / "binary_audit/stock",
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
