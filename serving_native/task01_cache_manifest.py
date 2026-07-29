#!/usr/bin/env python3
"""Freeze and replay the complete Task01 bundle-local JIT cache tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import stat
import sys
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_tree_record(root: Path) -> dict[str, Any]:
    resolved = root.resolve(strict=True)
    files: list[dict[str, Any]] = []
    for path in sorted(resolved.rglob("*")):
        metadata = path.lstat()
        if stat.S_ISDIR(metadata.st_mode):
            continue
        if not stat.S_ISREG(metadata.st_mode):
            raise RuntimeError(f"cache contains a non-regular path: {path}")
        files.append(
            {
                "path": path.relative_to(resolved).as_posix(),
                "mode": stat.S_IMODE(metadata.st_mode),
                "size": metadata.st_size,
                "sha256": _sha256(path),
            }
        )
    if not files:
        raise RuntimeError("Task01 cache tree is empty")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "root": str(resolved),
        "files": files,
    }
    payload["tree_sha256"] = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    payload["file_count"] = len(files)
    payload["total_bytes"] = sum(item["size"] for item in files)
    return payload


def freeze(root: Path, output: Path) -> dict[str, Any]:
    record = cache_tree_record(root)
    destination = output.resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise RuntimeError(f"cache manifest already exists: {destination}")
    destination.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return record


def verify(root: Path, manifest: Path) -> dict[str, Any]:
    expected = json.loads(manifest.resolve(strict=True).read_text())
    actual = cache_tree_record(root)
    if actual != expected:
        raise RuntimeError("Task01 JIT cache changed after the preflight freeze")
    return actual


def _content_projection(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": record["schema_version"],
        "root": record["root"],
        "files": [
            {
                "path": item["path"],
                "size": item["size"],
                "sha256": item["sha256"],
            }
            for item in record["files"]
        ],
        "file_count": record["file_count"],
        "total_bytes": record["total_bytes"],
    }


def verify_sealed(root: Path, manifest: Path) -> dict[str, Any]:
    expected = json.loads(manifest.resolve(strict=True).read_text())
    actual = cache_tree_record(root)
    resolved = root.resolve(strict=True)
    directories = [
        resolved,
        *sorted(path for path in resolved.rglob("*") if path.is_dir()),
    ]
    if any(stat.S_IMODE(path.stat().st_mode) != 0o555 for path in directories):
        raise RuntimeError("Task01 sealed JIT cache contains a writable directory")
    if any(item["mode"] != 0o444 for item in actual["files"]):
        raise RuntimeError("Task01 sealed JIT cache contains a writable file")
    if _content_projection(actual) != _content_projection(expected):
        raise RuntimeError("Task01 sealed JIT cache content differs from its manifest")
    return {
        **actual,
        "seal_contract": "directories-0555-files-0444",
        "preseal_tree_sha256": expected["tree_sha256"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze_parser = subparsers.add_parser("freeze")
    freeze_parser.add_argument("--cache-root", type=Path, required=True)
    freeze_parser.add_argument("--output", type=Path, required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--cache-root", type=Path, required=True)
    verify_parser.add_argument("--manifest", type=Path, required=True)
    sealed_parser = subparsers.add_parser("verify-sealed")
    sealed_parser.add_argument("--cache-root", type=Path, required=True)
    sealed_parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            record = freeze(args.cache_root, args.output)
        elif args.command == "verify":
            record = verify(args.cache_root, args.manifest)
        else:
            record = verify_sealed(args.cache_root, args.manifest)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Task01 cache-manifest error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
