#!/usr/bin/env python3
"""Run the immutable Task 31 A-D router-GEMM portfolio under one GPU lease."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PRODUCTION_ROOT = Path(
    "/home/qinhaiyan/glm52-v2-goal-runs/worktrees/"
    "31-router-logit-gemm-decode/kernel-harness"
)
PRODUCTION_SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-v2-goal-runs/worktrees/31-router-logit-gemm-decode/sglang"
)
PRODUCTION_PYTHON = Path("/home/qinhaiyan/Kernel-Harness/.venv/bin/python")
PRODUCTION_CACHE_ROOT = Path(
    "/home/qinhaiyan/glm52-v2-goal-runs/cache/"
    "31-router_logit_gemm_decode/cutedsl-a-d-v5"
)
PRODUCTION_GPU_LOCK_ROOT = Path("/home/qinhaiyan/glm52-goal-runs/locks")
EXPECTED_LEASE_SENTINEL = "glm52-task31-router-logit-cutedsl-a-d-v5-flexible-gpu-lease"
PROFILE_ID = "task31-b200-cublas-noaux-v1"
VARIANT = "cutedsl-a-d-v5"
TACTICS = ("A", "B", "C", "D")
MIN_FREE_BYTES = 8 * 1024**3
TIMING = {"warmup": 3, "repeat": 50, "series": 3}
READY_TIMEOUT_SECONDS = 600
GPU_QUERY_TIMEOUT_SECONDS = 30
PROBE_TIMEOUT_SECONDS = 3600
CACHE_TIMEOUT_SECONDS = 600
LANE_TIMEOUT_SECONDS = 1800
AUDIT_TIMEOUT_SECONDS = 600
SANITIZED_ENVIRONMENT_PREFIXES = (
    "CUTE_DSL_",
    "CUTE_EXPERIMENTAL_DSL_",
    "CUTLASS_",
    "SGLANG_",
    "TRITON_",
    "TORCHINDUCTOR_",
)
SANITIZED_ENVIRONMENT_KEYS = frozenset(
    {
        "CUDA_CACHE_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "KERNEL_HARNESS_PYTHON",
        "PYTHONPATH",
        "TASK31_ROUTER_TACTIC",
        "TORCH_EXTENSIONS_DIR",
    }
)
CONTROLLED_ENVIRONMENT_KEYS = (
    "CUDA_CACHE_PATH",
    "CUDA_HOME",
    "CUTE_DSL_ARCH",
    "CUTE_DSL_CACHE_DIR",
    "CUTE_DSL_DISABLE_FILE_CACHING",
    "CUTE_DSL_ENABLE_TVM_FFI",
    "CUTE_DSL_LINEINFO",
    "CUTE_DSL_NO_CACHE",
    "CUTE_EXPERIMENTAL_DSL_ARCH",
    "CUTE_EXPERIMENTAL_DSL_CACHE_DIR",
    "CUTE_EXPERIMENTAL_DSL_DISABLE_FILE_CACHING",
    "CUTE_EXPERIMENTAL_DSL_ENABLE_TVM_FFI",
    "CUTE_EXPERIMENTAL_DSL_LINEINFO",
    "CUTE_EXPERIMENTAL_DSL_NO_CACHE",
    "KERNEL_HARNESS_PYTHON",
    "PYTHONPATH",
    "SGLANG_GLM52_ENV_FILE",
    "SGLANG_GLM52_OPT",
    "SGLANG_OPT_BF16_FP32_GEMM_ALGO",
    "SGLANG_ROOT",
    "TORCHINDUCTOR_CACHE_DIR",
    "TORCH_EXTENSIONS_DIR",
    "TRITON_CACHE_DIR",
)
LANES = tuple(
    (
        f"router_logit_gemm_decode_m{m}_{boundary}",
        mode,
        m,
        boundary,
    )
    for m in (16, 32)
    for boundary in ("leaf", "region")
    for mode in ("eager", "cuda_graph")
)


@dataclass(frozen=True)
class Configuration:
    root: Path
    sglang_root: Path
    python: Path
    cache_root: Path
    gpu_lock_root: Path
    ready_tool: Path
    probe: Path
    cache_tool: Path
    runner: Path
    auditor: Path
    candidate: Path
    identity_candidate: Path
    nvidia_smi: Path
    run_root_override: Path | None
    test_mode: bool
    test_free_bytes: int | None


def _configuration() -> Configuration:
    test_mode_raw = os.environ.get("TASK31_DRIVER_TEST_MODE", "0")
    if test_mode_raw not in ("0", "1"):
        raise RuntimeError("TASK31_DRIVER_TEST_MODE must be 0 or 1")
    test_mode = test_mode_raw == "1"
    override_names = (
        "TASK31_TEST_ROOT",
        "TASK31_TEST_SGLANG_ROOT",
        "TASK31_TEST_PYTHON",
        "TASK31_TEST_CACHE_ROOT",
        "TASK31_TEST_GPU_LOCK_ROOT",
        "TASK31_TEST_READY_TOOL",
        "TASK31_TEST_PROBE",
        "TASK31_TEST_CACHE_TOOL",
        "TASK31_TEST_RUNNER",
        "TASK31_TEST_AUDITOR",
        "TASK31_TEST_CANDIDATE",
        "TASK31_TEST_IDENTITY_CANDIDATE",
        "TASK31_TEST_NVIDIA_SMI",
        "TASK31_TEST_RUN_ROOT",
        "TASK31_TEST_FREE_BYTES",
    )
    if not test_mode:
        populated = [name for name in override_names if os.environ.get(name)]
        if populated:
            raise RuntimeError(
                f"test overrides are forbidden in production mode: {populated}"
            )
        root = PRODUCTION_ROOT
        sglang_root = PRODUCTION_SGLANG_ROOT
        python = PRODUCTION_PYTHON
        cache_root = PRODUCTION_CACHE_ROOT
        gpu_lock_root = PRODUCTION_GPU_LOCK_ROOT
        run_root_override = None
        test_free_bytes = None
    else:
        required_names = set(override_names) - {
            "TASK31_TEST_RUN_ROOT",
            "TASK31_TEST_FREE_BYTES",
        }
        values = {name: os.environ.get(name) for name in required_names}
        missing = sorted(name for name, value in values.items() if not value)
        if missing:
            raise RuntimeError(f"missing Task31 test overrides: {missing}")
        root = Path(str(values["TASK31_TEST_ROOT"]))
        sglang_root = Path(str(values["TASK31_TEST_SGLANG_ROOT"]))
        python = Path(str(values["TASK31_TEST_PYTHON"]))
        cache_root = Path(str(values["TASK31_TEST_CACHE_ROOT"]))
        gpu_lock_root = Path(str(values["TASK31_TEST_GPU_LOCK_ROOT"]))
        run_value = os.environ.get("TASK31_TEST_RUN_ROOT")
        run_root_override = Path(run_value) if run_value else None
        free_value = os.environ.get("TASK31_TEST_FREE_BYTES")
        test_free_bytes = int(free_value) if free_value else None
    serving = root / "serving_native"

    def tool(test_name: str, production_name: str) -> Path:
        return (
            Path(os.environ[test_name]).resolve()
            if test_mode
            else serving / production_name
        )

    return Configuration(
        root=root.resolve(),
        sglang_root=sglang_root.resolve(),
        python=Path(os.path.abspath(python)),
        cache_root=cache_root.resolve(),
        gpu_lock_root=gpu_lock_root.resolve(),
        ready_tool=tool("TASK31_TEST_READY_TOOL", "task31_ready.py"),
        probe=tool("TASK31_TEST_PROBE", "task31_probe.py"),
        cache_tool=tool(
            "TASK31_TEST_CACHE_TOOL",
            "task31_cache_manifest.py",
        ),
        runner=tool("TASK31_TEST_RUNNER", "runner.py"),
        auditor=tool("TASK31_TEST_AUDITOR", "audit_result.py"),
        candidate=tool(
            "TASK31_TEST_CANDIDATE",
            "candidates/router_logit_cutedsl.py",
        ),
        identity_candidate=tool(
            "TASK31_TEST_IDENTITY_CANDIDATE",
            "candidates/reference.py",
        ),
        nvidia_smi=(
            Path(os.environ["TASK31_TEST_NVIDIA_SMI"]).resolve()
            if test_mode
            else Path("/usr/bin/nvidia-smi")
        ),
        run_root_override=run_root_override,
        test_mode=test_mode,
        test_free_bytes=test_free_bytes,
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_head_clean(path: Path) -> str:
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
    return head


def _run_capture(
    command: list[str],
    *,
    env: dict[str, str],
    log_path: Path | None,
    timeout_seconds: int,
) -> subprocess.CompletedProcess[str]:
    process = subprocess.Popen(
        command,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
    completed = subprocess.CompletedProcess(
        command,
        process.returncode,
        stdout,
        stderr,
    )
    if log_path is not None:
        log_path.write_text(
            "$ "
            + " ".join(command)
            + "\n\n[stdout]\n"
            + completed.stdout
            + "\n[stderr]\n"
            + completed.stderr
            + f"\n[returncode]\n{completed.returncode}\n"
            + f"[timeout_seconds]\n{timeout_seconds}\n"
            + f"[timed_out]\n{str(timed_out).lower()}\n"
        )
    if timed_out:
        raise RuntimeError(
            f"command exceeded {timeout_seconds}s and its process group "
            f"was terminated: {' '.join(command)}"
        )
    return completed


def _require_success(
    command: list[str],
    *,
    env: dict[str, str],
    log_path: Path | None,
    timeout_seconds: int,
) -> subprocess.CompletedProcess[str]:
    completed = _run_capture(
        command,
        env=env,
        log_path=log_path,
        timeout_seconds=timeout_seconds,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed with {completed.returncode}: {' '.join(command)}"
        )
    return completed


def _verify_ready(
    config: Configuration,
    ready_path: Path,
    *,
    env: dict[str, str],
) -> dict[str, Any]:
    completed = _require_success(
        [
            str(config.python),
            str(config.ready_tool),
            "verify",
            "--ready",
            str(ready_path),
            "--json",
        ],
        env=env,
        log_path=None,
        timeout_seconds=READY_TIMEOUT_SECONDS,
    )
    try:
        ready = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Task31 READY verifier emitted invalid JSON") from exc
    if (
        not isinstance(ready, dict)
        or ready.get("status") != "READY"
        or ready.get("variant") != VARIANT
    ):
        raise RuntimeError("Task31 READY verifier returned the wrong contract")
    return ready


def _find_lease_fd(gpu_lock: Path) -> int:
    expected = gpu_lock.resolve(strict=True)
    for entry in Path("/proc/self/fd").iterdir():
        try:
            fd = int(entry.name)
            target = entry.resolve(strict=True)
        except (OSError, ValueError):
            continue
        if target == expected:
            return fd
    raise RuntimeError(f"no inherited scheduler-lock FD resolves to {expected}")


def _assert_fd_target(fd: int, expected: Path, label: str) -> None:
    try:
        target = Path(f"/proc/self/fd/{fd}").resolve(strict=True)
    except OSError as exc:
        raise RuntimeError(f"{label} FD was closed") from exc
    if target != expected.resolve(strict=True):
        raise RuntimeError(f"{label} FD changed target")


def _available_bytes(config: Configuration) -> int:
    if config.test_mode and config.test_free_bytes is not None:
        return config.test_free_bytes
    return shutil.disk_usage(config.root).free


def _check_disk(config: Configuration) -> int:
    available = _available_bytes(config)
    if available < MIN_FREE_BYTES:
        raise RuntimeError("fewer than 8 GiB remain; refusing Task31 cache growth")
    return available


def _assert_source_identity(
    config: Configuration,
    kernel_harness_head: str,
    sglang_head: str,
) -> None:
    if _git_head_clean(config.root) != kernel_harness_head:
        raise RuntimeError("Kernel-Harness HEAD changed during Task31")
    if _git_head_clean(config.sglang_root) != sglang_head:
        raise RuntimeError("SGLang HEAD changed during Task31")


def _assert_attempt(attempt: Path, claim_sha256: str) -> None:
    claim = attempt / "CLAIMED.json"
    if not attempt.is_dir() or not claim.is_file():
        raise RuntimeError("Task31 attempt sentinel disappeared")
    if _sha256(claim) != claim_sha256:
        raise RuntimeError("Task31 attempt claim was mutated")


def _cache_command(
    config: Configuration,
    command: str,
    *,
    cache_root: Path,
    manifest: Path,
    env: dict[str, str],
    log_path: Path,
) -> dict[str, Any]:
    argv = [
        str(config.python),
        str(config.cache_tool),
        command,
        "--cache-root",
        str(cache_root),
    ]
    if command == "freeze":
        argv.extend(("--output", str(manifest)))
    else:
        argv.extend(("--manifest", str(manifest)))
    completed = _require_success(
        argv,
        env=env,
        log_path=log_path,
        timeout_seconds=CACHE_TIMEOUT_SECONDS,
    )
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Task31 cache tool emitted invalid JSON") from exc


def _audit_result(
    config: Configuration,
    result_path: Path,
    audit_path: Path,
    *,
    env: dict[str, str],
    log_path: Path,
) -> dict[str, Any]:
    completed = _require_success(
        [
            str(config.python),
            str(config.auditor),
            str(result_path),
            "--json",
        ],
        env=env,
        log_path=log_path,
        timeout_seconds=AUDIT_TIMEOUT_SECONDS,
    )
    try:
        audit = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Task31 auditor emitted invalid JSON") from exc
    if not isinstance(audit, dict) or audit.get("valid") is not True:
        raise RuntimeError(f"Task31 result audit is invalid: {audit}")
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return audit


def _sanitized_parent_environment() -> tuple[dict[str, str], list[str]]:
    env = os.environ.copy()
    removed = sorted(
        name
        for name in env
        if name in SANITIZED_ENVIRONMENT_KEYS
        or name.startswith(SANITIZED_ENVIRONMENT_PREFIXES)
    )
    for name in removed:
        env.pop(name)
    return env, removed


def _make_environment(
    config: Configuration,
    bundle: Path,
) -> tuple[dict[str, str], list[str]]:
    cache = bundle / "cache"
    empty_env = bundle / "empty_glm52.env"
    empty_env.write_text("")
    env, removed = _sanitized_parent_environment()
    env.update(
        {
            "KERNEL_HARNESS_PYTHON": str(config.python),
            "SGLANG_ROOT": str(config.sglang_root),
            "PYTHONPATH": f"{config.sglang_root / 'python'}:{config.root}",
            "SGLANG_GLM52_OPT": "0",
            "SGLANG_GLM52_ENV_FILE": str(empty_env),
            "SGLANG_OPT_BF16_FP32_GEMM_ALGO": "cublas",
            "CUDA_HOME": "/usr/local/cuda",
            "CUTE_DSL_ARCH": "sm_100a",
            "CUTE_DSL_CACHE_DIR": str(cache / "cute"),
            "CUTE_DSL_NO_CACHE": "0",
            "CUTE_DSL_DISABLE_FILE_CACHING": "0",
            "CUTE_DSL_ENABLE_TVM_FFI": "0",
            "CUTE_DSL_LINEINFO": "0",
            "CUTE_EXPERIMENTAL_DSL_ARCH": "sm_100a",
            "CUTE_EXPERIMENTAL_DSL_CACHE_DIR": str(cache / "cute_experimental"),
            "CUTE_EXPERIMENTAL_DSL_NO_CACHE": "0",
            "CUTE_EXPERIMENTAL_DSL_DISABLE_FILE_CACHING": "0",
            "CUTE_EXPERIMENTAL_DSL_ENABLE_TVM_FFI": "0",
            "CUTE_EXPERIMENTAL_DSL_LINEINFO": "0",
            "TRITON_CACHE_DIR": str(cache / "triton"),
            "TORCH_EXTENSIONS_DIR": str(cache / "torch_extensions"),
            "TORCHINDUCTOR_CACHE_DIR": str(cache / "torchinductor"),
            "CUDA_CACHE_PATH": str(cache / "cuda"),
        }
    )
    return env, removed


def _combo_environment(
    base: dict[str, str],
    *,
    m: int,
    tactic: str,
) -> dict[str, str]:
    env = base.copy()
    env.update(
        {
            "TASK31_ROUTER_TACTIC": tactic,
            "SGLANG_GLM52_ROUTER_LOGIT_GEMM_PROFILE": PROFILE_ID,
            "SGLANG_GLM52_ROUTER_LOGIT_GEMM_TACTICS": f"m{m}={tactic}",
        }
    )
    return env


def _make_read_only(root: Path) -> None:
    for path in sorted(
        root.rglob("*"),
        key=lambda item: len(item.parts),
        reverse=True,
    ):
        metadata = path.lstat()
        if stat.S_ISDIR(metadata.st_mode):
            path.chmod(0o555)
        elif stat.S_ISREG(metadata.st_mode):
            path.chmod(0o444)
        else:
            raise RuntimeError(f"cannot freeze non-regular artifact: {path}")
    root.chmod(0o555)


def _seal_failed_attempt(
    attempt: Path,
    bundle: Path | None,
    exc: BaseException,
) -> None:
    failure = {
        "status": "FAILED",
        "error_type": type(exc).__name__,
        "error": str(exc),
        "bundle": str(bundle) if bundle is not None else None,
    }
    if bundle is not None and bundle.exists():
        try:
            (bundle / "FAILED.json").write_text(
                json.dumps(failure, indent=2, sort_keys=True) + "\n"
            )
            _make_read_only(bundle)
        except OSError:
            pass
    try:
        (attempt / "FAILED.json").write_text(
            json.dumps(failure, indent=2, sort_keys=True) + "\n"
        )
        _make_read_only(attempt)
    except OSError:
        pass


def _run_probe(
    config: Configuration,
    *,
    m: int,
    tactic: str,
    bundle: Path,
    ready_path: Path,
    env: dict[str, str],
    warm_cache: bool,
) -> dict[str, Any]:
    label = f"m{m}_{tactic.lower()}"
    output = (
        bundle
        / "probes"
        / (f"{label}.warm.json" if warm_cache else f"{label}.proof.json")
    )
    command = [
        str(config.python),
        str(config.probe),
        "--output",
        str(output),
        "--ready",
        str(ready_path),
        "--m",
        str(m),
        "--tactic",
        tactic,
    ]
    child_env = env.copy()
    if warm_cache:
        command.append("--warm-cache")
    else:
        codegen = bundle / "codegen" / label
        command.extend(("--codegen-dir", str(codegen)))
        child_env["CUTE_EXPERIMENTAL_DSL_KEEP"] = "ir,ptx,cubin"
        child_env["CUTE_EXPERIMENTAL_DSL_DUMP_DIR"] = str(codegen)
    try:
        completed = _run_capture(
            command,
            env=child_env,
            log_path=bundle
            / "logs"
            / (f"{label}.warm.log" if warm_cache else f"{label}.proof.log"),
            timeout_seconds=PROBE_TIMEOUT_SECONDS,
        )
    except RuntimeError as exc:
        return {
            "m": m,
            "tactic": tactic,
            "phase": "warm-cache" if warm_cache else "proof",
            "status": "failed",
            "error": str(exc),
            "output_created": output.exists(),
        }
    if completed.returncode != 0:
        return {
            "m": m,
            "tactic": tactic,
            "phase": "warm-cache" if warm_cache else "proof",
            "status": "failed",
            "returncode": completed.returncode,
            "output_created": output.exists(),
        }
    try:
        record = json.loads(output.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Task31 probe output is invalid: {output}") from exc
    expected_status = "WARM_CACHE_PASS" if warm_cache else "GPU_PROBE_PASS"
    if (
        record.get("status") != expected_status
        or record.get("m") != m
        or record.get("tactic") != tactic
    ):
        raise RuntimeError(f"Task31 probe output identity drifted: {output}")
    return {
        "m": m,
        "tactic": tactic,
        "phase": "warm-cache" if warm_cache else "proof",
        "status": "pass",
        "output": {
            "path": str(output),
            "sha256": _sha256(output),
        },
    }


def _run_lane(
    config: Configuration,
    *,
    task: str,
    mode: str,
    label: str,
    candidate: Path,
    bundle: Path,
    cache_manifest: Path,
    env: dict[str, str],
    invariant: Any,
    allow_runner_failure: bool,
) -> dict[str, Any]:
    invariant()
    _cache_command(
        config,
        "verify",
        cache_root=bundle / "cache",
        manifest=cache_manifest,
        env=env,
        log_path=bundle / "logs" / f"{label}.cache_before.log",
    )
    result_path = bundle / "results" / f"{label}.json"
    command = [
        str(config.python),
        str(config.runner),
        "--task",
        task,
        "--candidate",
        str(candidate),
        "--execution-mode",
        mode,
        "--warmup",
        str(TIMING["warmup"]),
        "--repeat",
        str(TIMING["repeat"]),
        "--series",
        str(TIMING["series"]),
        "--output",
        str(result_path),
    ]
    failure: str | None = None
    try:
        completed = _run_capture(
            command,
            env=env,
            log_path=bundle / "logs" / f"{label}.runner.log",
            timeout_seconds=LANE_TIMEOUT_SECONDS,
        )
        if completed.returncode != 0:
            failure = f"runner-exit-{completed.returncode}"
    except RuntimeError as exc:
        failure = str(exc)
    invariant()
    _cache_command(
        config,
        "verify",
        cache_root=bundle / "cache",
        manifest=cache_manifest,
        env=env,
        log_path=bundle / "logs" / f"{label}.cache_after.log",
    )
    if failure is not None:
        if result_path.exists():
            raise RuntimeError(
                f"Task31 failed runner created ambiguous timing output: {label}"
            )
        if not allow_runner_failure:
            raise RuntimeError(f"Task31 mandatory lane failed: {label}: {failure}")
        return {
            "label": label,
            "task": task,
            "execution_mode": mode,
            "status": "runner-failed",
            "error": failure,
            "performance_gate_passed": False,
        }
    audit_path = bundle / "audits" / f"{label}.audit.json"
    audit = _audit_result(
        config,
        result_path,
        audit_path,
        env=env,
        log_path=bundle / "logs" / f"{label}.audit.log",
    )
    passed = audit.get("performance_gate_passed")
    if not isinstance(passed, bool):
        raise TypeError(f"Task31 audit gate is not boolean: {label}")
    return {
        "label": label,
        "task": task,
        "execution_mode": mode,
        "status": "complete",
        "result": {
            "path": str(result_path),
            "sha256": _sha256(result_path),
        },
        "audit": {
            "path": str(audit_path),
            "sha256": _sha256(audit_path),
            "valid": True,
            "performance_gate_passed": passed,
        },
        "performance_gate_passed": passed,
    }


def _robust_score(result_path: Path) -> float:
    result = json.loads(result_path.read_text())
    fields = (
        "pooled_speedup",
        "order_balanced_speedup",
        "ab_median_speedup",
        "ba_median_speedup",
    )
    estimates: list[float] = []
    for series in result.get("series", []):
        values = series.get("performance_estimates", {})
        estimates.extend(float(values[field]) for field in fields)
    aggregate = result.get("aggregate", {}).get("performance_estimates", {})
    estimates.extend(float(aggregate[field]) for field in fields)
    if not estimates or not all(math.isfinite(value) for value in estimates):
        raise RuntimeError("Task31 robust-score estimates are absent/non-finite")
    return min(estimates)


def run_bundle(
    config: Configuration,
    *,
    ready_path: Path,
) -> tuple[Path, dict[str, Any]]:
    required = (
        config.python,
        config.ready_tool,
        config.probe,
        config.cache_tool,
        config.runner,
        config.auditor,
        config.candidate,
        config.identity_candidate,
        config.nvidia_smi,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Task31 required files are missing: {missing}")
    if not os.access(config.python, os.X_OK):
        raise RuntimeError("Task31 Python entrypoint is not executable")

    initial_env, _ = _sanitized_parent_environment()
    initial_env.update(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "KERNEL_HARNESS_PYTHON": str(config.python),
            "PYTHONPATH": f"{config.sglang_root / 'python'}:{config.root}",
            "SGLANG_ROOT": str(config.sglang_root),
        }
    )
    kernel_harness_head = _git_head_clean(config.root)
    sglang_head = _git_head_clean(config.sglang_root)
    ready = _verify_ready(config, ready_path, env=initial_env)
    if not config.test_mode:
        ready_resolved = ready_path.resolve(strict=True)
        if ready_resolved.parent.parent != (config.cache_root / "ready").resolve():
            raise RuntimeError("Task31 READY record is outside the exact cache root")
        if ready["kernel_harness"]["head"] != kernel_harness_head:
            raise RuntimeError("Task31 READY Kernel-Harness HEAD mismatch")
        if ready["sglang"]["head"] != sglang_head:
            raise RuntimeError("Task31 READY SGLang HEAD mismatch")

    if os.environ.get("TASK31_FLEXIBLE_GPU_LEASE_SENTINEL") != EXPECTED_LEASE_SENTINEL:
        raise RuntimeError("missing exact Task31 flexible-GPU lease sentinel")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if re.fullmatch(r"[0-9]+", visible) is None:
        raise RuntimeError(
            "Task31 requires exactly one scheduler-selected physical GPU"
        )
    gpu_lock = (config.gpu_lock_root / f"gpu{visible}.lock").resolve(strict=True)
    lease_fd = _find_lease_fd(gpu_lock)
    _assert_fd_target(lease_fd, gpu_lock, "scheduler lease")

    config.cache_root.mkdir(parents=True, exist_ok=True)
    campaign_lock = config.cache_root / "portfolio.lock"
    campaign_lock_fd = os.open(
        campaign_lock,
        os.O_RDWR | os.O_CREAT,
        0o600,
    )
    try:
        try:
            fcntl.flock(
                campaign_lock_fd,
                fcntl.LOCK_EX | fcntl.LOCK_NB,
            )
        except BlockingIOError as exc:
            raise RuntimeError(
                "another Task31 portfolio already owns the campaign lock"
            ) from exc
        _check_disk(config)
        _assert_source_identity(config, kernel_harness_head, sglang_head)

        attempt = config.cache_root / "ONE_ATTEMPT_CONSUMED"
        try:
            attempt.mkdir()
        except FileExistsError as exc:
            raise RuntimeError(
                "Task31 A-D one-attempt sentinel is already consumed"
            ) from exc
        bundle: Path | None = None
        try:
            claimed_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            claim = {
                "status": "CLAIMED",
                "claimed_utc": claimed_utc,
                "variant": VARIANT,
                "ready_path": str(ready_path.resolve(strict=True)),
                "ready_sha256": _sha256(ready_path.resolve(strict=True)),
                "ready_contract_sha256": ready.get("contract_sha256"),
                "kernel_harness_head": kernel_harness_head,
                "sglang_head": sglang_head,
                "cuda_visible_devices": visible,
                "scheduler_lock": str(gpu_lock),
            }
            claim_path = attempt / "CLAIMED.json"
            claim_path.write_text(json.dumps(claim, indent=2, sort_keys=True) + "\n")
            claim_sha256 = _sha256(claim_path)

            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            default_bundle = (
                config.cache_root / "evidence" / f"{stamp}-{kernel_harness_head[:12]}"
            )
            bundle = (config.run_root_override or default_bundle).resolve()
            if (
                config.run_root_override is None
                and bundle.parent != (config.cache_root / "evidence").resolve()
            ):
                raise RuntimeError("Task31 bundle escaped the evidence root")
            if bundle.exists():
                raise RuntimeError(f"Task31 bundle already exists: {bundle}")
            bundle.mkdir(parents=True)
            for relative in (
                "logs",
                "audits",
                "results",
                "probes",
                "codegen",
                "cache/cute",
                "cache/triton",
                "cache/torch_extensions",
                "cache/torchinductor",
                "cache/cuda",
            ):
                (bundle / relative).mkdir(parents=True)
            (bundle / "IN_PROGRESS").write_text(
                json.dumps(claim, indent=2, sort_keys=True) + "\n"
            )
            if config.test_mode:
                (bundle / "TEST_ONLY").write_text("driver_test_mode=1\n")
            env, removed_parent_names = _make_environment(config, bundle)
        except BaseException as exc:
            _seal_failed_attempt(attempt, bundle, exc)
            raise

        assert bundle is not None

        def invariant() -> None:
            _assert_fd_target(lease_fd, gpu_lock, "scheduler lease")
            _assert_source_identity(config, kernel_harness_head, sglang_head)
            _assert_attempt(attempt, claim_sha256)
            if _sha256(ready_path.resolve(strict=True)) != claim["ready_sha256"]:
                raise RuntimeError("Task31 READY record changed during GPU work")
            _check_disk(config)

        try:
            invariant()
            gpu = _require_success(
                [
                    str(config.nvidia_smi),
                    (
                        "--query-gpu=index,uuid,name,driver_version,"
                        "clocks.sm,clocks.mem,pstate"
                    ),
                    "--format=csv,noheader",
                ],
                env=env,
                log_path=bundle / "logs/environment_gpu.log",
                timeout_seconds=GPU_QUERY_TIMEOUT_SECONDS,
            )
            environment = {
                "cuda_visible_devices": visible,
                "nvidia_smi": gpu.stdout.splitlines(),
                "kernel_harness_head": kernel_harness_head,
                "sglang_head": sglang_head,
                "python": str(config.python),
                "controlled_child_environment": {
                    name: env[name] for name in CONTROLLED_ENVIRONMENT_KEYS
                },
                "sanitized_parent_environment_names": removed_parent_names,
                "free_bytes_before": _available_bytes(config),
            }
            (bundle / "environment.json").write_text(
                json.dumps(environment, indent=2, sort_keys=True) + "\n"
            )

            probe_records: list[dict[str, Any]] = []
            eligible: set[tuple[int, str]] = set()
            for m in (16, 32):
                for tactic in TACTICS:
                    invariant()
                    combo_env = _combo_environment(env, m=m, tactic=tactic)
                    proof = _run_probe(
                        config,
                        m=m,
                        tactic=tactic,
                        bundle=bundle,
                        ready_path=ready_path,
                        env=combo_env,
                        warm_cache=False,
                    )
                    probe_records.append(proof)
                    if proof["status"] != "pass":
                        continue
                    invariant()
                    warm = _run_probe(
                        config,
                        m=m,
                        tactic=tactic,
                        bundle=bundle,
                        ready_path=ready_path,
                        env=combo_env,
                        warm_cache=True,
                    )
                    probe_records.append(warm)
                    if warm["status"] == "pass":
                        eligible.add((m, tactic))

            identity_results: list[dict[str, Any]] = []
            candidate_results: list[dict[str, Any]] = []
            tactic_decisions: dict[str, dict[str, Any]] = {}
            cache_manifest: Path | None = None
            cache_record: dict[str, Any] | None = None
            sealed_cache: dict[str, Any] | None = None
            if eligible:
                invariant()
                cache_manifest = bundle / "cache_manifest.json"
                cache_record = _cache_command(
                    config,
                    "freeze",
                    cache_root=bundle / "cache",
                    manifest=cache_manifest,
                    env=env,
                    log_path=bundle / "logs/cache_freeze.log",
                )
                for task, mode, m, boundary in LANES:
                    label = f"identity_m{m}_{boundary}_{mode}"
                    record = _run_lane(
                        config,
                        task=task,
                        mode=mode,
                        label=label,
                        candidate=config.identity_candidate,
                        bundle=bundle,
                        cache_manifest=cache_manifest,
                        env=env,
                        invariant=invariant,
                        allow_runner_failure=False,
                    )
                    if record["performance_gate_passed"] is not False:
                        raise RuntimeError(
                            f"Task31 identity control claimed a win: {label}"
                        )
                    identity_results.append(record)

                for m in (16, 32):
                    for tactic in TACTICS:
                        key = f"M{m}-{tactic}"
                        if (m, tactic) not in eligible:
                            tactic_decisions[key] = {
                                "status": "preflight-failed",
                                "completed_lanes": 0,
                                "failed_lane": "proof-or-warm-cache",
                                "robust_score": None,
                            }
                            continue
                        records: list[dict[str, Any]] = []
                        failed_lane: str | None = None
                        combo_env = _combo_environment(
                            env,
                            m=m,
                            tactic=tactic,
                        )
                        for task, mode, lane_m, boundary in LANES:
                            if lane_m != m:
                                continue
                            label = f"candidate_m{m}_{tactic.lower()}_{boundary}_{mode}"
                            record = _run_lane(
                                config,
                                task=task,
                                mode=mode,
                                label=label,
                                candidate=config.candidate,
                                bundle=bundle,
                                cache_manifest=cache_manifest,
                                env=combo_env,
                                invariant=invariant,
                                allow_runner_failure=True,
                            )
                            records.append(record)
                            candidate_results.append(record)
                            if record["performance_gate_passed"] is not True:
                                failed_lane = label
                                break
                        passed = failed_lane is None and len(records) == 4
                        robust_score = (
                            min(
                                _robust_score(Path(record["result"]["path"]))
                                for record in records
                            )
                            if passed
                            else None
                        )
                        tactic_decisions[key] = {
                            "status": (
                                "all-local-gates-pass" if passed else "no-replacement"
                            ),
                            "completed_lanes": len(records),
                            "failed_lane": failed_lane,
                            "robust_score": robust_score,
                        }

                invariant()
                _cache_command(
                    config,
                    "verify",
                    cache_root=bundle / "cache",
                    manifest=cache_manifest,
                    env=env,
                    log_path=bundle / "logs/cache_final.log",
                )
                _make_read_only(bundle / "cache")
                sealed_cache = _cache_command(
                    config,
                    "verify-sealed",
                    cache_root=bundle / "cache",
                    manifest=cache_manifest,
                    env=env,
                    log_path=bundle / "logs/cache_sealed.log",
                )

            bucket_decisions: dict[str, dict[str, Any]] = {}
            for m in (16, 32):
                winners = [
                    tactic
                    for tactic in TACTICS
                    if tactic_decisions.get(f"M{m}-{tactic}", {}).get("status")
                    == "all-local-gates-pass"
                ]
                selected = (
                    max(
                        winners,
                        key=lambda tactic: (
                            float(tactic_decisions[f"M{m}-{tactic}"]["robust_score"]),
                            -TACTICS.index(tactic),
                        ),
                    )
                    if winners
                    else None
                )
                bucket_decisions[f"M{m}"] = {
                    "status": (
                        "local-gates-pass-external-acceptance-pending"
                        if selected is not None
                        else "no-replacement"
                    ),
                    "passing_tactics": winners,
                    "selected_tactic": selected,
                    "selected_robust_score": (
                        tactic_decisions[f"M{m}-{selected}"]["robust_score"]
                        if selected is not None
                        else None
                    ),
                }
            local_winners = [
                bucket
                for bucket, decision in bucket_decisions.items()
                if decision["selected_tactic"] is not None
            ]
            summary = {
                "schema_version": 1,
                "task": "31",
                "variant": VARIANT,
                "status": "COMPLETE",
                "terminal_state": (
                    "external-acceptance-candidate"
                    if local_winners
                    else "no-replacement"
                ),
                "production_default": "off",
                "ready": {
                    "path": str(ready_path.resolve(strict=True)),
                    "sha256": claim["ready_sha256"],
                    "contract_sha256": ready["contract_sha256"],
                },
                "source_heads": {
                    "kernel_harness": kernel_harness_head,
                    "sglang": sglang_head,
                },
                "timing": TIMING,
                "probe_records": probe_records,
                "eligible_combinations": [
                    {"m": m, "tactic": tactic} for m, tactic in sorted(eligible)
                ],
                "identity_results": identity_results,
                "candidate_results": candidate_results,
                "tactic_decisions": tactic_decisions,
                "bucket_decisions": bucket_decisions,
                "cache": (
                    {
                        "manifest": {
                            "path": str(cache_manifest),
                            "sha256": _sha256(cache_manifest),
                        },
                        "preseal": cache_record,
                        "sealed": sealed_cache,
                    }
                    if cache_manifest is not None
                    else None
                ),
                "environment": {
                    "path": str(bundle / "environment.json"),
                    "sha256": _sha256(bundle / "environment.json"),
                },
            }
            summary_path = bundle / "summary.json"
            summary_path.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n"
            )
            complete = {
                "status": "COMPLETE",
                "terminal_state": summary["terminal_state"],
                "summary": {
                    "path": str(summary_path),
                    "sha256": _sha256(summary_path),
                },
                "ready_sha256": claim["ready_sha256"],
                "claim_sha256": claim_sha256,
                "production_default": "off",
            }
            (bundle / "COMPLETE.json").write_text(
                json.dumps(complete, indent=2, sort_keys=True) + "\n"
            )
            (bundle / "IN_PROGRESS").unlink()
            _make_read_only(bundle)
            _make_read_only(attempt)
            return bundle, summary
        except BaseException as exc:
            _seal_failed_attempt(attempt, bundle, exc)
            raise
    finally:
        os.close(campaign_lock_fd)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ready", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        bundle, summary = run_bundle(
            _configuration(),
            ready_path=args.ready,
        )
    except (
        json.JSONDecodeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        TypeError,
        ValueError,
    ) as exc:
        print(f"Task31 bundle error: {exc}", file=sys.stderr)
        return 1
    print(
        json.dumps(
            {
                "bundle": str(bundle),
                "terminal_state": summary["terminal_state"],
                "bucket_decisions": summary["bucket_decisions"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
