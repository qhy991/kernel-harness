"""Verify that Task-27 child processes did not mutate the frozen JIT cache."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

RUNTIME_SCHEMA = "glm52-goal27-runtime-contract-v6"
CHECK_SCHEMA = "glm52-goal27-cache-check-v1"
FILE_FIELDS = {"path", "size_bytes", "sha256"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _current_files(root: Path, errors: list[str]) -> dict[str, Path]:
    files: dict[str, Path] = {}
    for path in sorted(root.rglob("*")):
        relative = str(path.relative_to(root))
        if path.is_symlink():
            errors.append(f"{relative}: symlink is forbidden")
            continue
        if not path.is_file():
            continue
        try:
            path.resolve(strict=True).relative_to(root)
        except (FileNotFoundError, OSError, ValueError):
            errors.append(f"{relative}: path escapes cache root")
            continue
        files[relative] = path
    return files


def audit_cache(bundle: Path, label: str) -> dict[str, Any]:
    errors: list[str] = []
    bundle = bundle.resolve(strict=True)
    cache_root = (bundle / "cache").resolve(strict=True)
    runtime_path = bundle / "runtime_contract.json"
    runtime = json.loads(runtime_path.read_text())
    if runtime.get("schema") != RUNTIME_SCHEMA:
        errors.append("runtime schema mismatch")
    frozen = runtime.get("prewarm", {}).get("final_cache_files")
    if not isinstance(frozen, dict) or not frozen:
        errors.append("frozen cache inventory is missing")
        frozen = {}

    current = _current_files(cache_root, errors)
    if set(current) != set(frozen):
        errors.append("current cache file set differs from frozen inventory")
    normalized: dict[str, dict[str, Any]] = {}
    for relative, record in frozen.items():
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            errors.append(f"unsafe frozen path: {relative!r}")
            continue
        if not isinstance(record, dict) or set(record) != FILE_FIELDS:
            errors.append(f"{relative}: malformed frozen file record")
            continue
        path = current.get(relative)
        if path is None:
            continue
        expected_path = path.resolve(strict=True)
        if record["path"] != str(expected_path):
            errors.append(f"{relative}: frozen absolute path mismatch")
        size = expected_path.stat().st_size
        digest = _sha256(expected_path)
        if record["size_bytes"] != size:
            errors.append(f"{relative}: size changed")
        if record["sha256"] != digest:
            errors.append(f"{relative}: SHA-256 changed")
        normalized[relative] = {"size_bytes": size, "sha256": digest}

    tree_payload = json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return {
        "schema": CHECK_SCHEMA,
        "label": label,
        "bundle": str(bundle),
        "cache_root": str(cache_root),
        "file_count": len(current),
        "tree_sha256": hashlib.sha256(tree_payload).hexdigest(),
        "pass": not errors,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    result = audit_cache(args.bundle, args.label)
    print(json.dumps(result, sort_keys=True, separators=(",", ":")))
    return 0 if result["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
