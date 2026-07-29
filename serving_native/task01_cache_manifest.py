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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    freeze_parser = subparsers.add_parser("freeze")
    freeze_parser.add_argument("--cache-root", type=Path, required=True)
    freeze_parser.add_argument("--output", type=Path, required=True)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--cache-root", type=Path, required=True)
    verify_parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "freeze":
            record = freeze(args.cache_root, args.output)
        else:
            record = verify(args.cache_root, args.manifest)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as exc:
        print(f"Task01 cache-manifest error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
