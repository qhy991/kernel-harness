"""Run identity, environment capture, and append-only result persistence.

Layout:
    runs/<model>/<task>/<run_id>/result.json      stable schema, one run
                                 /stdout.log       full terminal output
                                 /environment.json environment block alone
                                 /candidate.py     byte-exact copy of what ran
    runs/<model>/<task>/latest.json               atomically replaced pointer
    runs/index.jsonl                              append-only, one line per run

Every write goes through a temp file + os.replace, so a concurrent reader never
observes a partial file and two concurrent runs cannot interleave a write. Run
directories are never overwritten: run_id carries a random suffix so two runs
starting in the same second still get distinct directories.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import secrets
import subprocess
import sys
from pathlib import Path

SCHEMA_VERSION = "1.4"

_REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_ROOT = _REPO_ROOT / "runs"

_CANDIDATE_BUNDLE_SUFFIXES = {
    ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp",
    ".jinja", ".jinja2", ".json", ".jsonl", ".md", ".py", ".pyi",
    ".sh", ".toml", ".triton", ".txt", ".yaml", ".yml",
}
_CANDIDATE_BUNDLE_EXCLUDED_DIRS = {
    ".git", ".venv", "__pycache__", "build", "dist", "node_modules",
    "runs", "variants",
}
_CANDIDATE_BUNDLE_MAX_FILE_BYTES = 16 * 1024 * 1024


def new_run_id() -> str:
    """UTC second + 6 random hex. The suffix is what makes concurrent runs safe."""
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{secrets.token_hex(3)}"


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _candidate_bundle_digest(files: dict[str, bytes]) -> str:
    """Hash relative names and bytes so renames cannot preserve bundle identity."""
    digest = hashlib.sha256()
    for relative, data in sorted(files.items()):
        name = relative.encode("utf-8")
        digest.update(len(name).to_bytes(8, "big"))
        digest.update(name)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def capture_candidate_bundle(
    candidate_path: Path | None,
    *,
    artifact_paths: tuple[str | Path, ...] = (),
) -> tuple[dict | None, dict[str, bytes]]:
    """Freeze a candidate entrypoint and its sibling source files in memory.

    A Python entrypoint commonly compiles a sibling ``.cu`` file at import time.
    Hashing only ``candidate.py`` made materially different kernels share one run
    identity.  The bundle recursively captures source/config text below the
    entrypoint directory, excluding generated/cache directories and the task's
    unrelated ``variants`` catalog.
    """
    if candidate_path is None:
        return None, {}
    entrypoint = Path(candidate_path).resolve()
    root = entrypoint.parent
    files: dict[str, bytes] = {}
    for source in sorted(root.rglob("*")):
        if not source.is_file():
            continue
        relative_path = source.relative_to(root)
        if any(part in _CANDIDATE_BUNDLE_EXCLUDED_DIRS
               for part in relative_path.parts[:-1]):
            continue
        if source != entrypoint and source.suffix.lower() not in _CANDIDATE_BUNDLE_SUFFIXES:
            continue
        size = source.stat().st_size
        if size > _CANDIDATE_BUNDLE_MAX_FILE_BYTES:
            raise ValueError(
                f"candidate source {source} is {size} bytes; maximum bundle file "
                f"size is {_CANDIDATE_BUNDLE_MAX_FILE_BYTES}"
            )
        files[relative_path.as_posix()] = source.read_bytes()
    entrypoint_relative = entrypoint.relative_to(root).as_posix()
    if entrypoint_relative not in files:
        files[entrypoint_relative] = entrypoint.read_bytes()
    external_artifacts = []
    captured_sources = {source.resolve() for source in root.rglob("*") if source.is_file()}
    for index, raw_path in enumerate(artifact_paths):
        source = Path(raw_path).expanduser().resolve()
        if source in captured_sources:
            continue
        if not source.is_file():
            raise FileNotFoundError(f"candidate artifact is not a file: {source}")
        if source.suffix.lower() not in _CANDIDATE_BUNDLE_SUFFIXES:
            raise ValueError(f"candidate artifact has unsupported suffix: {source}")
        size = source.stat().st_size
        if size > _CANDIDATE_BUNDLE_MAX_FILE_BYTES:
            raise ValueError(
                f"candidate artifact {source} is {size} bytes; maximum bundle file "
                f"size is {_CANDIDATE_BUNDLE_MAX_FILE_BYTES}"
            )
        relative = f"external/{index:03d}-{source.name}"
        files[relative] = source.read_bytes()
        external_artifacts.append(
            {"bundle_path": relative, "source_path": str(source)}
        )
    manifest = {
        "format": "relative-path+bytes-sha256-v1",
        "root": str(root),
        "entrypoint": entrypoint_relative,
        "sha256": _candidate_bundle_digest(files),
        "files": [
            {
                "path": relative,
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
            }
            for relative, data in sorted(files.items())
        ],
    }
    if external_artifacts:
        manifest["external_artifacts"] = external_artifacts
    return manifest, files


def _cmd(args: list[str]) -> str | None:
    try:
        out = subprocess.run(args, capture_output=True, text=True, timeout=10,
                             cwd=str(_REPO_ROOT))
        return out.stdout.strip() or None if out.returncode == 0 else None
    except Exception:
        return None


def _parse_git_status_porcelain(out: str | None) -> list[dict]:
    rows = []
    for line in (out or "").splitlines():
        if not line:
            continue
        status = line[:2]
        path = line[2:].lstrip()
        old_path = None
        if " -> " in path:
            old_path, path = path.split(" -> ", 1)
        rows.append({"status": status, "path": path, **({"old_path": old_path} if old_path else {})})
    return rows


def _git_status_porcelain() -> list[dict]:
    out = _cmd(["git", "status", "--porcelain=v1", "--untracked-files=all"])
    return _parse_git_status_porcelain(out)


def candidate_git_state(candidate_path: Path | None,
                        bundle_manifest: dict | None = None) -> dict:
    """Git state for all captured candidate sources in this repository."""
    if candidate_path is None:
        return {"in_repo": False}
    try:
        p = Path(candidate_path).resolve()
        rel = p.relative_to(_REPO_ROOT)
    except Exception:
        return {"in_repo": False, "path": str(candidate_path)}

    entries = _git_status_porcelain()
    candidate_paths = {rel.as_posix()}
    if bundle_manifest:
        root = p.parent
        for row in bundle_manifest.get("files", []):
            try:
                source = (root / row["path"]).resolve().relative_to(_REPO_ROOT)
            except Exception:
                continue
            candidate_paths.add(source.as_posix())
    matches = [
        entry for entry in entries
        if entry.get("path") in candidate_paths or entry.get("old_path") in candidate_paths
    ]
    return {
        "in_repo": True,
        "path": rel.as_posix(),
        "source_paths": sorted(candidate_paths),
        "dirty": bool(matches),
        "status": matches,
    }


def _pkg_version(name: str) -> str | None:
    try:
        return getattr(__import__(name), "__version__", None)
    except Exception:
        return None


_GPU_TELEMETRY_FIELDS = (
    "index",
    "uuid",
    "pstate",
    "clocks.current.sm",
    "clocks.current.memory",
    "power.draw",
    "power.limit",
    "temperature.gpu",
)


def _parse_gpu_telemetry(out: str | None) -> list[dict]:
    rows = []
    for line in (out or "").splitlines():
        values = [value.strip() for value in line.split(",")]
        if len(values) != len(_GPU_TELEMETRY_FIELDS):
            continue
        row = dict(zip(_GPU_TELEMETRY_FIELDS, values))
        try:
            row["index"] = int(row["index"])
        except (TypeError, ValueError):
            continue
        for key in (
            "clocks.current.sm",
            "clocks.current.memory",
            "power.draw",
            "power.limit",
            "temperature.gpu",
        ):
            try:
                row[key] = float(row[key])
            except (TypeError, ValueError):
                pass
        rows.append(row)
    return rows


def capture_gpu_telemetry(physical_index: int | None = None) -> dict:
    """Capture clock/power/pstate/temperature outside the timed window."""
    query = ",".join(_GPU_TELEMETRY_FIELDS)
    rows = _parse_gpu_telemetry(_cmd([
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ]))
    selected = next((row for row in rows if row["index"] == physical_index), None)
    return {
        "captured_utc": utc_now(),
        "physical_index": physical_index,
        "selected": selected,
        "gpus": rows,
    }


def capture_environment() -> dict:
    """Everything needed to decide whether two results are comparable."""
    git_status = _git_status_porcelain()
    env: dict = {
        "hostname": platform.node(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "git_sha": _cmd(["git", "rev-parse", "HEAD"]),
        "git_branch": _cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "git_dirty": bool(git_status),
        "git_status": git_status,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": _pkg_version("torch"),
        "deep_gemm": _pkg_version("deep_gemm"),
        "sgl_kernel": _pkg_version("sgl_kernel"),
        "gpu_telemetry": capture_gpu_telemetry(),
    }
    try:
        import torch
        env["cuda"] = torch.version.cuda
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            env["gpu"] = props.name
            env["gpu_capability"] = f"{props.major}.{props.minor}"
            env["gpu_memory_gb"] = round(props.total_memory / 1e9, 1)
            env["gpu_count"] = torch.cuda.device_count()
            env["driver"] = _cmd(["nvidia-smi", "--query-gpu=driver_version",
                                  "--format=csv,noheader"])
    except Exception as exc:
        env["environment_error"] = str(exc)[:200]
    return env


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp"
    tmp.write_text(text)
    os.replace(tmp, path)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(3)}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _append_line(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # O_APPEND writes under PIPE_BUF are atomic on Linux, so concurrent runs
    # appending one short line each cannot interleave.
    with open(path, "a") as fh:
        fh.write(text.rstrip("\n") + "\n")


def run_dir(model: str, task: str, run_id: str) -> Path:
    return RUNS_ROOT / model / task / run_id


def _record_path(path: Path) -> str:
    try:
        return str(path.relative_to(_REPO_ROOT))
    except ValueError:
        return str(path)


def persist(result: dict, *, model: str, task: str, run_id: str,
            stdout_text: str, candidate_path: Path | None,
            candidate_bundle: tuple[dict | None, dict[str, bytes]] | None = None) -> Path:
    """Write the run directory, refresh latest.json, append to the index."""
    d = run_dir(model, task, run_id)
    d.mkdir(parents=True, exist_ok=True)
    result_dir = _record_path(d)
    result.setdefault("run", {})["result_dir"] = result_dir

    _atomic_write(d / "result.json", json.dumps(result, indent=2) + "\n")
    _atomic_write(d / "environment.json",
                  json.dumps(result.get("environment", {}), indent=2) + "\n")
    _atomic_write(d / "stdout.log", stdout_text)
    if candidate_path is not None and candidate_path.is_file():
        _atomic_write_bytes(d / "candidate.py", candidate_path.read_bytes())
    if candidate_bundle is not None:
        manifest, bundle_files = candidate_bundle
        if manifest is not None:
            for relative, data in bundle_files.items():
                _atomic_write_bytes(d / "candidate_bundle" / relative, data)
            _atomic_write(
                d / "candidate_bundle.json", json.dumps(manifest, indent=2) + "\n"
            )

    # latest.json is a pointer, not a copy: the history directory is the record.
    _atomic_write(RUNS_ROOT / model / task / "latest.json", json.dumps({
        "run_id": run_id,
        "result": _record_path(d / "result.json"),
        "finished_utc": result.get("run", {}).get("finished_utc"),
        "verdict": result.get("verdict", {}),
        "aggregate": result.get("aggregate", {}),
    }, indent=2) + "\n")

    _append_line(RUNS_ROOT / "index.jsonl", json.dumps({
        "run_id": run_id,
        "model": model,
        "task": task,
        "finished_utc": result.get("run", {}).get("finished_utc"),
        "status": result.get("verdict", {}).get("status"),
        "exit_code": result.get("verdict", {}).get("exit_code"),
        "candidate_sha256": result.get("candidate", {}).get("sha256"),
        "candidate_bundle_sha256": (
            result.get("candidate", {}).get("source_bundle", {}).get("sha256")
        ),
        "git_sha": result.get("environment", {}).get("git_sha"),
        "result": _record_path(d / "result.json"),
    }, separators=(",", ":")))
    return d
