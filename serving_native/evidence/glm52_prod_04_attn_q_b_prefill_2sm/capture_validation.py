#!/usr/bin/env python3
"""Run and retain Task 04's final structural and evidence validation."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
KH_ROOT = HERE.parents[2]


def _run(argv: list[str]) -> dict[str, Any]:
    completed = subprocess.run(
        argv,
        cwd=KH_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    return {
        "argv": argv,
        "exit_code": completed.returncode,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    py = sys.executable
    scripts = sorted(str(path.relative_to(KH_ROOT)) for path in HERE.glob("*.sh"))
    commands = {
        "targeted_unit_tests": _run(
            [
                py,
                "-m",
                "unittest",
                "serving_native.test_task04_prefill",
                "serving_native.test_contract_v2",
            ]
        ),
        "serving_native_selftest": _run(
            [py, "serving_native/selftest.py"]
        ),
        "testbench_selftest": _run(
            [py, "testbench/bin/selftest.py"]
        ),
        "verify_harness": _run(
            [py, "testbench/bin/verify_harness.py", "--json"]
        ),
        "knowledge_lint": _run(
            [py, "testbench/bin/knowledge.py", "lint"]
        ),
        "knowledge_index_check": _run(
            [py, "testbench/bin/knowledge.py", "index", "--check"]
        ),
        "knowledge_distill_check": _run(
            [py, "testbench/bin/knowledge.py", "distill", "--check"]
        ),
        "python_compile": _run(
            [
                py,
                "-m",
                "py_compile",
                "serving_native/contract_v2.py",
                "serving_native/runner.py",
                "serving_native/workloads.py",
                "serving_native/test_task04_prefill.py",
                str(
                    (
                        HERE / "audit_a1_terminal.py"
                    ).relative_to(KH_ROOT)
                ),
                str(
                    (
                        HERE / "audit_all_results.py"
                    ).relative_to(KH_ROOT)
                ),
                str(
                    (
                        HERE / "audit_b1_terminal.py"
                    ).relative_to(KH_ROOT)
                ),
                str(
                    (
                        HERE / "capture_final_manifest.py"
                    ).relative_to(KH_ROOT)
                ),
                str(
                    (
                        HERE / "probe_dispatch_contract.py"
                    ).relative_to(KH_ROOT)
                ),
            ]
        ),
        "shell_syntax": _run(["bash", "-n", *scripts]),
        "whitespace": _run(["git", "diff", "--check"]),
        "result_audit": _run(
            [
                py,
                str((HERE / "audit_all_results.py").relative_to(KH_ROOT)),
                "--output",
                str((HERE / "RESULT_AUDIT.json").relative_to(KH_ROOT)),
            ]
        ),
    }

    evidence_files = {
        "final_manifest": HERE / "FINAL_MANIFEST.json",
        "result_audit": HERE / "RESULT_AUDIT.json",
        "dispatch": HERE / "dispatch_contract.json",
        "a1_terminal": HERE
        / "a1_deepgemm_20260729/terminal_audit.json",
        "b1_terminal": HERE
        / "b1_cutlass_20260729/terminal_audit.json",
        "b1_topology": HERE
        / "b1_cutlass_20260729/topology_audit.json",
        "b1_correctness": HERE
        / "b1_cutlass_20260729/correctness.json",
        "b1_graph": HERE
        / "b1_cutlass_20260729/graph_geometry.json",
    }
    evidence = {
        name: {
            "path": str(path.resolve()),
            "passed": json.loads(path.read_text()).get("passed") is True,
        }
        for name, path in evidence_files.items()
    }
    ncu_artifacts = sorted(
        str(path.relative_to(HERE))
        for path in HERE.rglob("*")
        if path.is_file()
        and (
            path.suffix.lower() == ".ncu-rep"
            or "ncu" in path.name.lower()
        )
    )
    passed = bool(
        os.environ.get("CUDA_VISIBLE_DEVICES") is not None
        and all(item["exit_code"] == 0 for item in commands.values())
        and all(item["passed"] for item in evidence.values())
        and not ncu_artifacts
    )
    document = {
        "schema": "task04_final_validation_v1",
        "passed": passed,
        "scheduler_environment": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "dg_jit_cache_dir": os.environ.get("DG_JIT_CACHE_DIR"),
            "sglang_dg_cache_dir": os.environ.get("SGLANG_DG_CACHE_DIR"),
            "triton_cache_dir": os.environ.get("TRITON_CACHE_DIR"),
            "torch_extensions_dir": os.environ.get("TORCH_EXTENSIONS_DIR"),
            "cuda_cache_path": os.environ.get("CUDA_CACHE_PATH"),
        },
        "commands": commands,
        "evidence": evidence,
        "ncu_artifacts": ncu_artifacts,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(document, indent=2, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "passed": passed,
                "commands": {
                    name: item["exit_code"]
                    for name, item in commands.items()
                },
                "evidence": evidence,
                "ncu_artifact_count": len(ncu_artifacts),
            },
            sort_keys=True,
        )
    )
    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
