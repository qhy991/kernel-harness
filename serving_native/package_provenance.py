"""Deterministic installed-distribution tree identities for JIT inputs."""

from __future__ import annotations

import hashlib
import json
import stat
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from typing import Any


def distribution_tree_record(name: str) -> dict[str, Any]:
    """Hash every regular file declared by one installed distribution."""

    try:
        package = distribution(name)
    except PackageNotFoundError as exc:
        raise RuntimeError(f"required distribution {name!r} is absent") from exc
    declared = package.files
    if not declared:
        raise RuntimeError(f"distribution {name!r} has no declared files")

    files: list[dict[str, Any]] = []
    for item in sorted(declared, key=lambda path: path.as_posix()):
        path = Path(package.locate_file(item))
        try:
            metadata = path.lstat()
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"distribution {name!r} is missing {item.as_posix()!r}"
            ) from exc
        if not stat.S_ISREG(metadata.st_mode):
            raise RuntimeError(
                f"distribution {name!r} contains non-regular path "
                f"{item.as_posix()!r}"
            )
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        files.append(
            {
                "path": item.as_posix(),
                "mode": stat.S_IMODE(metadata.st_mode),
                "size": metadata.st_size,
                "sha256": digest.hexdigest(),
            }
        )

    payload = {
        "schema_version": 1,
        "name": name,
        "version": package.version,
        "files": files,
    }
    tree_sha256 = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return {
        "version": package.version,
        "tree_sha256": tree_sha256,
        "file_count": len(files),
        "total_bytes": sum(item["size"] for item in files),
    }
