#!/usr/bin/env python3
"""Generate the deterministic top-level SHA256 manifest for Task 04."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    root = args.root.resolve()
    output = args.output.resolve()
    paths = [
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.resolve() != output
        and "__pycache__" not in path.parts
        and not path.name.endswith((".pyc", ".pyo"))
    ]
    lines = [
        f"{_sha256(path)}  {path.relative_to(root)}"
        for path in sorted(paths)
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n")
    print(f"wrote {output}: {len(lines)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
