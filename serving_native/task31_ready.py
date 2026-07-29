#!/usr/bin/env python3
"""Create or verify the CPU-only Task31 CuTe-DSL READY contract."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
KERNEL_HARNESS_ROOT = HERE.parent
SGLANG_ROOT = Path(
    os.environ.get("SGLANG_ROOT", KERNEL_HARNESS_ROOT.parent / "sglang")
).resolve()
if str(KERNEL_HARNESS_ROOT) not in sys.path:
    sys.path.insert(0, str(KERNEL_HARNESS_ROOT))
os.environ.setdefault("SGLANG_ROOT", str(SGLANG_ROOT))

from serving_native.audit_result import TASK31_DISTRIBUTION_TREES
from serving_native.package_provenance import distribution_tree_record
from serving_native.runner import _load_candidate

SCHEMA_VERSION = 1
TASK = "31"
VARIANT = "cutedsl-a-d-v1"
TACTICS = ("A", "B", "C", "D")
EXPECTED_PYTHON = Path("/home/qinhaiyan/Kernel-Harness/.venv/bin/python")
EXPECTED_NVCC = Path("/usr/local/cuda/bin/nvcc")
EXPECTED_NVCC_SHA256 = (
    "02afd6a20bd29fae33bf278fa847a4e9711db25afec4a1bf648be81a3b210af0"
)
TIMING = {
    "warmup": 3,
    "repeat": 50,
    "series": 3,
    "threshold": 1.03,
}
LANES = tuple(
    (f"router_logit_gemm_decode_m{m}_{boundary}", mode)
    for m in (16, 32)
    for boundary in ("leaf", "region")
    for mode in ("eager", "cuda_graph")
)
KERNEL_HARNESS_FILES = (
    "serving_native/audit_result.py",
    "serving_native/candidates/reference.py",
    "serving_native/candidates/router_logit_cutedsl.py",
    "serving_native/contract_v2.py",
    "serving_native/evidence/glm52_prod_31_router_logit_gemm_decode/CPU_PRELAUNCH.md",
    "serving_native/package_provenance.py",
    "serving_native/runner.py",
    "serving_native/task31_bundle.py",
    "serving_native/task31_cache_manifest.py",
    "serving_native/task31_probe.py",
    "serving_native/task31_ready.py",
    "serving_native/test_task31_portfolio.py",
    "serving_native/test_task31_router.py",
    "serving_native/workloads.py",
    "testbench/bin/verify_harness.py",
)
CANDIDATE_SGLANG_FILES = (
    "python/sglang/jit_kernel/cutedsl_glm52_router_logit_gemm.py",
    "python/sglang/jit_kernel/cutedsl_bf16_gemm.py",
    "python/sglang/jit_kernel/dsv4/gemm.py",
    "python/sglang/srt/models/deepseek_v2.py",
    "python/pyproject.toml",
)
SGLANG_FILES = (
    *CANDIDATE_SGLANG_FILES,
    "python/sglang/jit_kernel/moe_fused_gate.py",
    "python/sglang/srt/environ.py",
    "python/sglang/srt/layers/moe/topk.py",
)


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve(strict=True)
    metadata = resolved.stat()
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(f"required path is not a regular file: {resolved}")
    return {
        "path": str(resolved),
        "size_bytes": metadata.st_size,
        "sha256": _sha256(resolved),
    }


def _git_record(path: Path) -> dict[str, Any]:
    head = subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    status = subprocess.check_output(
        [
            "git",
            "-C",
            str(path),
            "status",
            "--porcelain=v1",
            "--untracked-files=normal",
        ],
        text=True,
    ).splitlines()
    if status:
        raise RuntimeError(f"repository must be clean: {path}: {status}")
    return {
        "path": str(path.resolve(strict=True)),
        "head": head,
        "dirty": False,
        "status": [],
    }


def _tool_record(path: Path, expected_fragment: str) -> dict[str, Any]:
    record = _file_record(path)
    version = subprocess.check_output(
        [str(path), "--version"],
        text=True,
        stderr=subprocess.STDOUT,
    )
    if expected_fragment not in version:
        raise RuntimeError(f"{path} version does not contain {expected_fragment!r}")
    record["version"] = version
    return record


def _source_records(
    root: Path, relative_paths: tuple[str, ...]
) -> list[dict[str, Any]]:
    return [
        {
            "relative_path": relative_path,
            **_file_record(root / relative_path),
        }
        for relative_path in relative_paths
    ]


def _candidate_record() -> dict[str, Any]:
    candidate_path = (
        KERNEL_HARNESS_ROOT / "serving_native/candidates/router_logit_cutedsl.py"
    )
    previous = os.environ.get("TASK31_ROUTER_TACTIC")
    os.environ["TASK31_ROUTER_TACTIC"] = "A"
    try:
        candidate = _load_candidate(str(candidate_path))
    finally:
        if previous is None:
            os.environ.pop("TASK31_ROUTER_TACTIC", None)
        else:
            os.environ["TASK31_ROUTER_TACTIC"] = previous
    assert candidate is not None
    expected_configuration = {
        "tactic": "A",
        "stock_algorithm": "cublas",
        "distribution_trees": TASK31_DISTRIBUTION_TREES,
    }
    if candidate.__candidate_configuration__ != expected_configuration:
        raise RuntimeError("Task31 candidate configuration drifted")
    expected_artifacts = {
        str((SGLANG_ROOT / relative_path).resolve(strict=True))
        for relative_path in CANDIDATE_SGLANG_FILES
    }
    expected_artifacts.add(
        str(
            (KERNEL_HARNESS_ROOT / "serving_native/package_provenance.py").resolve(
                strict=True
            )
        )
    )
    if set(candidate.__candidate_artifact_paths__) != expected_artifacts:
        raise RuntimeError("Task31 candidate artifact closure drifted")
    return {
        "path": str(candidate_path.resolve(strict=True)),
        "identity": str(candidate.CANDIDATE_IDENTITY),
        "configuration_template": {
            **expected_configuration,
            "tactic": "<A|B|C|D>",
        },
        "tactics": list(TACTICS),
        "artifacts": sorted(candidate.__candidate_artifact_paths__),
    }


def collect_ready_record(
    *,
    created_utc: str | None = None,
    production_paths: bool = True,
) -> dict[str, Any]:
    if production_paths and Path(sys.executable) != EXPECTED_PYTHON:
        raise RuntimeError(
            f"Task31 requires the canonical Python entrypoint {EXPECTED_PYTHON}, "
            f"not {sys.executable}"
        )
    if production_paths:
        if EXPECTED_NVCC.resolve(strict=True) != Path("/usr/local/cuda-13.2/bin/nvcc"):
            raise RuntimeError("canonical nvcc does not resolve to CUDA 13.2")
        if _sha256(EXPECTED_NVCC) != EXPECTED_NVCC_SHA256:
            raise RuntimeError("canonical nvcc hash mismatch")

    distributions = {
        name: distribution_tree_record(name) for name in TASK31_DISTRIBUTION_TREES
    }
    if distributions != TASK31_DISTRIBUTION_TREES:
        raise RuntimeError("Task31 JIT distribution trees do not match the CPU audit")

    created = created_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    record = {
        "schema_version": SCHEMA_VERSION,
        "task": TASK,
        "variant": VARIANT,
        "status": "READY",
        "created_utc": created,
        "kernel_harness": _git_record(KERNEL_HARNESS_ROOT),
        "sglang": _git_record(SGLANG_ROOT),
        "python": {
            "executable": str(Path(sys.executable)),
            "version": sys.version,
        },
        "jit_distributions": distributions,
        "candidate": _candidate_record(),
        "timing": TIMING,
        "lanes": [{"task": task, "execution_mode": mode} for task, mode in LANES],
        "portfolio": [
            {"m": m, "tactic": tactic} for m in (16, 32) for tactic in TACTICS
        ],
        "sources": {
            "kernel_harness": _source_records(
                KERNEL_HARNESS_ROOT,
                KERNEL_HARNESS_FILES,
            ),
            "sglang": _source_records(SGLANG_ROOT, SGLANG_FILES),
        },
        "tools": {
            "nvcc": _tool_record(EXPECTED_NVCC, "V13.2.78"),
            "nvdisasm": _tool_record(
                Path("/usr/local/cuda/bin/nvdisasm"),
                "V13.2.78",
            ),
            "cuobjdump": _tool_record(
                Path("/usr/local/cuda/bin/cuobjdump"),
                "V13.2.78",
            ),
        },
    }
    record["contract_sha256"] = hashlib.sha256(_canonical_json(record)).hexdigest()
    return record


def verify_ready(
    path: Path,
    *,
    production_paths: bool = True,
) -> dict[str, Any]:
    ready_path = path.resolve(strict=True)
    record = json.loads(ready_path.read_text())
    if not isinstance(record, dict):
        raise TypeError("Task31 READY record must be an object")
    digest = record.get("contract_sha256")
    if not isinstance(digest, str) or len(digest) != 64:
        raise RuntimeError("Task31 READY digest is invalid")
    if ready_path.name != "READY.json" or ready_path.parent.name != digest:
        raise RuntimeError("Task31 READY path is not content-addressed")
    if ready_path.stat().st_mode & 0o222:
        raise RuntimeError("Task31 READY record must be read-only")
    created_utc = record.get("created_utc")
    if not isinstance(created_utc, str) or not created_utc:
        raise RuntimeError("Task31 READY creation timestamp is invalid")
    expected = collect_ready_record(
        created_utc=created_utc,
        production_paths=production_paths,
    )
    if record != expected:
        raise RuntimeError("Task31 READY record does not replay exactly")
    return record


def _create(output_root: Path) -> Path:
    record = collect_ready_record()
    digest = record["contract_sha256"]
    destination = output_root.resolve() / digest
    destination.mkdir(parents=True, exist_ok=False)
    ready_path = destination / "READY.json"
    ready_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    ready_path.chmod(0o444)
    destination.chmod(0o555)
    return ready_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    create = subparsers.add_parser("create")
    create.add_argument("--output-root", type=Path, required=True)
    verify = subparsers.add_parser("verify")
    verify.add_argument("--ready", type=Path, required=True)
    verify.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "create":
            print(_create(args.output_root))
        else:
            record = verify_ready(args.ready)
            if args.json:
                print(json.dumps(record, sort_keys=True))
            else:
                print(args.ready.resolve(strict=True))
    except (
        OSError,
        TypeError,
        ValueError,
        RuntimeError,
        subprocess.SubprocessError,
    ) as exc:
        print(f"Task31 READY error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
