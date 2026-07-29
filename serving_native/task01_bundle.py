#!/usr/bin/env python3
"""Run the one-attempt Task01 A1 portfolio under one scheduler lease."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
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
    "01-attn-fused-qkv-a-decode/kernel-harness"
)
PRODUCTION_SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-v2-goal-runs/worktrees/01-attn-fused-qkv-a-decode/sglang"
)
PRODUCTION_PYTHON = Path("/home/qinhaiyan/Kernel-Harness/.venv/bin/python")
PRODUCTION_CACHE_ROOT = Path(
    "/home/qinhaiyan/glm52-v2-goal-runs/cache/"
    "01-attn_fused_qkv_a_decode/a1-compiled-nk-v2"
)
PRODUCTION_GPU_LOCK_ROOT = Path("/home/qinhaiyan/glm52-goal-runs/locks")
EXPECTED_LEASE_SENTINEL = "glm52-task01-a1-compiled-nk-v2-flexible-gpu-lease"
MIN_FREE_BYTES = 8 * 1024**3
VARIANT = "a1-compiled-nk-v2"
TIMING = {"warmup": 3, "repeat": 50, "series": 3}
READY_TIMEOUT_SECONDS = 600
GPU_QUERY_TIMEOUT_SECONDS = 30
PREFLIGHT_TIMEOUT_SECONDS = 3600
CACHE_TIMEOUT_SECONDS = 600
LANE_TIMEOUT_SECONDS = 1800
AUDIT_TIMEOUT_SECONDS = 600
SANITIZED_ENVIRONMENT_PREFIXES = (
    "DG_",
    "SGLANG_",
    "SGL_DG_",
    "TRITON_",
    "TVM_FFI_",
)
SANITIZED_ENVIRONMENT_KEYS = frozenset(
    {
        "CUDA_CACHE_PATH",
        "CUDA_HOME",
        "CUDA_PATH",
        "KERNEL_HARNESS_PYTHON",
        "PYTHONPATH",
        "TORCH_EXTENSIONS_DIR",
    }
)
CONTROLLED_ENVIRONMENT_KEYS = (
    "CUDA_CACHE_PATH",
    "CUDA_HOME",
    "DG_JIT_CACHE_DIR",
    "DG_JIT_CPP_STANDARD",
    "DG_JIT_NVCC_COMPILER",
    "DG_JIT_PRINT_COMPILER_COMMAND",
    "DG_JIT_USE_NVRTC",
    "DG_JIT_USE_RUNTIME_API",
    "DG_USE_NVIDIA_TOOLS",
    "KERNEL_HARNESS_PYTHON",
    "PYTHONPATH",
    "SGLANG_DG_CACHE_DIR",
    "SGLANG_ENABLE_JIT_DEEPGEMM",
    "SGLANG_GLM52_ENV_FILE",
    "SGLANG_GLM52_OPT",
    "SGLANG_JIT_DEEPGEMM_PRECOMPILE",
    "SGLANG_OPT_GLM52_FUSED_QKV_A_DECODE_DIRECT_NK",
    "SGLANG_ROOT",
    "SGL_DG_USE_NVRTC",
    "TORCH_EXTENSIONS_DIR",
    "TRITON_CACHE_DIR",
    "TVM_FFI_CUDA_ARCH_LIST",
)
LANES = tuple(
    (
        (
            f"linear_fused_qkv_a_{suffix}_decode_m{m}"
            if suffix
            else f"linear_fused_qkv_a_decode_m{m}"
        ),
        mode,
        m,
    )
    for m in (16, 32)
    for suffix in (
        "",
        "fp8_linear_apply",
        "projection_split_two_rmsnorm",
    )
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
    preflight: Path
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
    test_mode_raw = os.environ.get("TASK01_DRIVER_TEST_MODE", "0")
    if test_mode_raw not in ("0", "1"):
        raise RuntimeError("TASK01_DRIVER_TEST_MODE must be 0 or 1")
    test_mode = test_mode_raw == "1"
    override_names = (
        "TASK01_TEST_ROOT",
        "TASK01_TEST_SGLANG_ROOT",
        "TASK01_TEST_PYTHON",
        "TASK01_TEST_CACHE_ROOT",
        "TASK01_TEST_GPU_LOCK_ROOT",
        "TASK01_TEST_READY_TOOL",
        "TASK01_TEST_PREFLIGHT",
        "TASK01_TEST_CACHE_TOOL",
        "TASK01_TEST_RUNNER",
        "TASK01_TEST_AUDITOR",
        "TASK01_TEST_CANDIDATE",
        "TASK01_TEST_IDENTITY_CANDIDATE",
        "TASK01_TEST_NVIDIA_SMI",
        "TASK01_TEST_RUN_ROOT",
        "TASK01_TEST_FREE_BYTES",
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
        required = {
            name: os.environ.get(name)
            for name in override_names
            if name not in {"TASK01_TEST_RUN_ROOT", "TASK01_TEST_FREE_BYTES"}
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise RuntimeError(f"missing Task01 test overrides: {missing}")
        root = Path(required["TASK01_TEST_ROOT"])
        sglang_root = Path(required["TASK01_TEST_SGLANG_ROOT"])
        python = Path(required["TASK01_TEST_PYTHON"])
        cache_root = Path(required["TASK01_TEST_CACHE_ROOT"])
        gpu_lock_root = Path(required["TASK01_TEST_GPU_LOCK_ROOT"])
        run_root_value = os.environ.get("TASK01_TEST_RUN_ROOT")
        run_root_override = Path(run_root_value) if run_root_value else None
        free_value = os.environ.get("TASK01_TEST_FREE_BYTES")
        test_free_bytes = int(free_value) if free_value else None
    serving = root / "serving_native"
    return Configuration(
        root=root.resolve(),
        sglang_root=sglang_root.resolve(),
        # Preserve the canonical venv entrypoint instead of dereferencing it
        # to the base interpreter. Package provenance is tied to this path.
        python=Path(os.path.abspath(python)),
        cache_root=cache_root.resolve(),
        gpu_lock_root=gpu_lock_root.resolve(),
        ready_tool=(
            Path(os.environ["TASK01_TEST_READY_TOOL"]).resolve()
            if test_mode
            else serving / "task01_ready.py"
        ),
        preflight=(
            Path(os.environ["TASK01_TEST_PREFLIGHT"]).resolve()
            if test_mode
            else serving / "task01_preflight.py"
        ),
        cache_tool=(
            Path(os.environ["TASK01_TEST_CACHE_TOOL"]).resolve()
            if test_mode
            else serving / "task01_cache_manifest.py"
        ),
        runner=(
            Path(os.environ["TASK01_TEST_RUNNER"]).resolve()
            if test_mode
            else serving / "runner.py"
        ),
        auditor=(
            Path(os.environ["TASK01_TEST_AUDITOR"]).resolve()
            if test_mode
            else serving / "audit_result.py"
        ),
        candidate=(
            Path(os.environ["TASK01_TEST_CANDIDATE"]).resolve()
            if test_mode
            else serving / "candidates/fused_qkv_a_direct_nk.py"
        ),
        identity_candidate=(
            Path(os.environ["TASK01_TEST_IDENTITY_CANDIDATE"]).resolve()
            if test_mode
            else serving / "candidates/reference.py"
        ),
        nvidia_smi=(
            Path(os.environ["TASK01_TEST_NVIDIA_SMI"]).resolve()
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
    log_path: Path | None,
) -> dict[str, Any]:
    command = [
        str(config.python),
        str(config.ready_tool),
        "verify",
        "--ready",
        str(ready_path),
        "--json",
    ]
    completed = _require_success(
        command,
        env=env,
        log_path=log_path,
        timeout_seconds=READY_TIMEOUT_SECONDS,
    )
    try:
        ready = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Task01 READY verifier emitted invalid JSON") from exc
    required = {
        "status": "READY",
        "variant": VARIANT,
    }
    if not isinstance(ready, dict) or any(
        ready.get(key) != value for key, value in required.items()
    ):
        raise RuntimeError("Task01 READY verifier returned the wrong contract")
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
    link = Path(f"/proc/self/fd/{fd}")
    try:
        target = link.resolve(strict=True)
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
        raise RuntimeError("fewer than 8 GiB remain; refusing Task01 cache growth")
    return available


def _assert_source_identity(
    config: Configuration,
    kernel_harness_head: str,
    sglang_head: str,
) -> None:
    if _git_head_clean(config.root) != kernel_harness_head:
        raise RuntimeError("Kernel-Harness HEAD changed during Task01")
    if _git_head_clean(config.sglang_root) != sglang_head:
        raise RuntimeError("SGLang HEAD changed during Task01")


def _assert_attempt(
    attempt: Path,
    claim_sha256: str,
) -> None:
    claim = attempt / "CLAIMED.json"
    if not attempt.is_dir() or not claim.is_file():
        raise RuntimeError("Task01 attempt sentinel disappeared")
    if _sha256(claim) != claim_sha256:
        raise RuntimeError("Task01 attempt claim was mutated")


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
        raise RuntimeError("Task01 cache tool emitted invalid JSON") from exc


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
        raise RuntimeError("Task01 auditor emitted invalid JSON") from exc
    if not isinstance(audit, dict) or audit.get("valid") is not True:
        raise RuntimeError(f"Task01 result audit is invalid: {audit}")
    audit_path.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
    return audit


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
    invariant,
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
    _require_success(
        [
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
        ],
        env=env,
        log_path=bundle / "logs" / f"{label}.runner.log",
        timeout_seconds=LANE_TIMEOUT_SECONDS,
    )
    invariant()
    _cache_command(
        config,
        "verify",
        cache_root=bundle / "cache",
        manifest=cache_manifest,
        env=env,
        log_path=bundle / "logs" / f"{label}.cache_after.log",
    )
    audit_path = bundle / "audits" / f"{label}.audit.json"
    audit = _audit_result(
        config,
        result_path,
        audit_path,
        env=env,
        log_path=bundle / "logs" / f"{label}.audit.log",
    )
    return {
        "label": label,
        "task": task,
        "execution_mode": mode,
        "result": {
            "path": str(result_path),
            "sha256": _sha256(result_path),
        },
        "audit": {
            "path": str(audit_path),
            "sha256": _sha256(audit_path),
            "valid": True,
            "performance_gate_passed": audit.get("performance_gate_passed"),
        },
    }


def _sanitized_parent_environment() -> tuple[dict[str, str], list[str]]:
    env = os.environ.copy()
    removed_parent_names = sorted(
        name
        for name in env
        if name in SANITIZED_ENVIRONMENT_KEYS
        or name.startswith(SANITIZED_ENVIRONMENT_PREFIXES)
    )
    for name in removed_parent_names:
        env.pop(name)
    return env, removed_parent_names


def _make_environment(
    config: Configuration,
    bundle: Path,
) -> tuple[dict[str, str], list[str]]:
    cache = bundle / "cache"
    empty_env = bundle / "empty_glm52.env"
    empty_env.write_text("")
    env, removed_parent_names = _sanitized_parent_environment()
    env.update(
        {
            "KERNEL_HARNESS_PYTHON": str(config.python),
            "SGLANG_ROOT": str(config.sglang_root),
            "PYTHONPATH": f"{config.sglang_root / 'python'}:{config.root}",
            "SGLANG_ENABLE_JIT_DEEPGEMM": "1",
            "SGLANG_JIT_DEEPGEMM_PRECOMPILE": "0",
            "SGLANG_GLM52_OPT": "0",
            "SGLANG_OPT_GLM52_FUSED_QKV_A_DECODE_DIRECT_NK": "0",
            "SGLANG_GLM52_ENV_FILE": str(empty_env),
            "CUDA_HOME": "/usr/local/cuda",
            "DG_JIT_CACHE_DIR": str(cache / "deepgemm"),
            "SGLANG_DG_CACHE_DIR": str(cache / "deepgemm"),
            "TRITON_CACHE_DIR": str(cache / "triton"),
            "TORCH_EXTENSIONS_DIR": str(cache / "torch_extensions"),
            "CUDA_CACHE_PATH": str(cache / "cuda"),
            "DG_JIT_CPP_STANDARD": "20",
            "DG_JIT_USE_NVRTC": "0",
            "DG_JIT_USE_RUNTIME_API": "0",
            "DG_USE_NVIDIA_TOOLS": "0",
            "SGL_DG_USE_NVRTC": "0",
            "DG_JIT_NVCC_COMPILER": "/usr/local/cuda/bin/nvcc",
            "DG_JIT_PRINT_COMPILER_COMMAND": "1",
            "TVM_FFI_CUDA_ARCH_LIST": "10.0",
        }
    )
    return env, removed_parent_names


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


def run_bundle(
    config: Configuration,
    *,
    ready_path: Path,
) -> tuple[Path, dict[str, Any]]:
    required = (
        config.python,
        config.ready_tool,
        config.preflight,
        config.cache_tool,
        config.runner,
        config.auditor,
        config.candidate,
        config.identity_candidate,
        config.nvidia_smi,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(f"Task01 required files are missing: {missing}")
    if not os.access(config.python, os.X_OK):
        raise RuntimeError("Task01 Python entrypoint is not executable")

    initial_env, _ = _sanitized_parent_environment()
    initial_env.update(
        {
            "CUDA_HOME": "/usr/local/cuda",
            "DG_JIT_USE_RUNTIME_API": "0",
            "DG_USE_NVIDIA_TOOLS": "0",
            "KERNEL_HARNESS_PYTHON": str(config.python),
            "PYTHONPATH": f"{config.sglang_root / 'python'}:{config.root}",
            "SGLANG_ROOT": str(config.sglang_root),
            "TVM_FFI_CUDA_ARCH_LIST": "10.0",
        }
    )
    kernel_harness_head = _git_head_clean(config.root)
    sglang_head = _git_head_clean(config.sglang_root)
    ready = _verify_ready(
        config,
        ready_path,
        env=initial_env,
        log_path=None,
    )
    if not config.test_mode:
        expected_ready_root = (config.cache_root / "ready").resolve()
        ready_resolved = ready_path.resolve(strict=True)
        if ready_resolved.parent.parent != expected_ready_root:
            raise RuntimeError("Task01 READY record is outside the exact cache root")
        if ready["kernel_harness"]["head"] != kernel_harness_head:
            raise RuntimeError("Task01 READY Kernel-Harness HEAD mismatch")
        if ready["sglang"]["head"] != sglang_head:
            raise RuntimeError("Task01 READY SGLang HEAD mismatch")

    if os.environ.get("TASK01_FLEXIBLE_GPU_LEASE_SENTINEL") != EXPECTED_LEASE_SENTINEL:
        raise RuntimeError("missing exact Task01 flexible-GPU lease sentinel")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if re.fullmatch(r"[0-9]+", visible) is None:
        raise RuntimeError(
            "Task01 requires exactly one scheduler-selected physical GPU"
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
                "another Task01 A1 portfolio already owns the campaign lock"
            ) from exc
        _check_disk(config)
        _assert_fd_target(lease_fd, gpu_lock, "scheduler lease")
        _assert_source_identity(
            config,
            kernel_harness_head,
            sglang_head,
        )

        attempt = config.cache_root / "ONE_ATTEMPT_CONSUMED"
        try:
            attempt.mkdir()
        except FileExistsError as exc:
            raise RuntimeError(
                "Task01 A1 one-attempt sentinel is already consumed"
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
                raise RuntimeError("Task01 bundle escaped the evidence root")
            if bundle.exists():
                raise RuntimeError(f"Task01 bundle already exists: {bundle}")
            bundle.mkdir(parents=True)
            for relative in (
                "logs",
                "audits",
                "results",
                "cache/deepgemm",
                "cache/triton",
                "cache/torch_extensions",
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
            _assert_source_identity(
                config,
                kernel_harness_head,
                sglang_head,
            )
            _assert_attempt(attempt, claim_sha256)
            if _sha256(ready_path.resolve(strict=True)) != claim["ready_sha256"]:
                raise RuntimeError("Task01 READY record changed during GPU work")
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
                "cache": {
                    name: env[name]
                    for name in (
                        "DG_JIT_CACHE_DIR",
                        "SGLANG_DG_CACHE_DIR",
                        "TRITON_CACHE_DIR",
                        "TORCH_EXTENSIONS_DIR",
                        "CUDA_CACHE_PATH",
                    )
                },
                "free_bytes_before": _available_bytes(config),
            }
            (bundle / "environment.json").write_text(
                json.dumps(environment, indent=2, sort_keys=True) + "\n"
            )

            invariant()
            _require_success(
                [
                    str(config.python),
                    str(config.preflight),
                    "--output",
                    str(bundle / "preflight.json"),
                    "--cache-root",
                    str(bundle / "cache"),
                    "--codegen-dir",
                    str(bundle / "codegen"),
                    "--ready",
                    str(ready_path),
                ],
                env=env,
                log_path=bundle / "logs/preflight.log",
                timeout_seconds=PREFLIGHT_TIMEOUT_SECONDS,
            )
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

            identity_results: list[dict[str, Any]] = []
            for task, mode, m in LANES:
                label = (
                    f"identity_m{m}_{task}_".replace(
                        "linear_fused_qkv_a_",
                        "",
                    )
                    + mode
                )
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
                )
                if record["audit"]["performance_gate_passed"] is not False:
                    raise RuntimeError(
                        f"Task01 identity control claimed a win: {label}"
                    )
                identity_results.append(record)

            candidate_results: list[dict[str, Any]] = []
            bucket_decisions: dict[str, dict[str, Any]] = {}
            for m in (16, 32):
                bucket_records: list[dict[str, Any]] = []
                failed_lane: str | None = None
                for task, mode, lane_m in LANES:
                    if lane_m != m:
                        continue
                    label = (
                        f"candidate_m{m}_{task}_".replace(
                            "linear_fused_qkv_a_",
                            "",
                        )
                        + mode
                    )
                    record = _run_lane(
                        config,
                        task=task,
                        mode=mode,
                        label=label,
                        candidate=config.candidate,
                        bundle=bundle,
                        cache_manifest=cache_manifest,
                        env=env,
                        invariant=invariant,
                    )
                    bucket_records.append(record)
                    candidate_results.append(record)
                    passed = record["audit"]["performance_gate_passed"]
                    if passed is not True:
                        if passed is not False:
                            raise RuntimeError(
                                f"Task01 audit gate is not boolean: {label}"
                            )
                        failed_lane = label
                        break
                bucket_decisions[f"M{m}"] = {
                    "status": (
                        "local-gates-pass-external-acceptance-pending"
                        if failed_lane is None and len(bucket_records) == 6
                        else "no-replacement"
                    ),
                    "completed_candidate_lanes": len(bucket_records),
                    "failed_lane": failed_lane,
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
            winners = [
                bucket
                for bucket, decision in bucket_decisions.items()
                if decision["status"] == "local-gates-pass-external-acceptance-pending"
            ]
            terminal_state = (
                "external-acceptance-candidate" if winners else "no-replacement"
            )
            summary = {
                "schema_version": 1,
                "task": "01",
                "variant": VARIANT,
                "status": "COMPLETE",
                "terminal_state": terminal_state,
                "production_default": "off",
                "ready": {
                    "path": str(ready_path.resolve(strict=True)),
                    "sha256": claim["ready_sha256"],
                    "contract_sha256": claim["ready_contract_sha256"],
                },
                "environment": environment,
                "preflight": {
                    "path": str(bundle / "preflight.json"),
                    "sha256": _sha256(bundle / "preflight.json"),
                },
                "cache_manifest": {
                    "path": str(cache_manifest),
                    "sha256": _sha256(cache_manifest),
                    "tree_sha256": cache_record.get("tree_sha256"),
                    "file_count": cache_record.get("file_count"),
                    "total_bytes": cache_record.get("total_bytes"),
                },
                "identity_results": identity_results,
                "candidate_results": candidate_results,
                "bucket_decisions": bucket_decisions,
                "local_winners": winners,
                "external_gate": ("checkpoint-backed TP8/DP8/EP8 server validation"),
                "free_bytes_after": _available_bytes(config),
            }
            summary_path = bundle / "summary.json"
            summary_path.write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n"
            )
            complete = {
                "status": "COMPLETE",
                "terminal_state": terminal_state,
                "bundle": str(bundle),
                "summary_sha256": _sha256(summary_path),
            }
            (bundle / "COMPLETE.json").write_text(
                json.dumps(complete, indent=2, sort_keys=True) + "\n"
            )
            (attempt / "COMPLETE.json").write_text(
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
        config = _configuration()
        bundle, summary = run_bundle(
            config,
            ready_path=args.ready,
        )
    except (
        json.JSONDecodeError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        ValueError,
    ) as exc:
        print(f"Task01 bundle error: {exc}", file=sys.stderr)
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
