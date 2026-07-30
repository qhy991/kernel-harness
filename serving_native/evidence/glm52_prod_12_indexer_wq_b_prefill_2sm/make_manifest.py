#!/usr/bin/env python3
"""Write a deterministic SHA-256 manifest for the complete Task-12 evidence."""

from __future__ import annotations

import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "SHA256SUMS"


def main() -> None:
    rows: list[str] = []
    for path in sorted(p for p in ROOT.rglob("*") if p.is_file()):
        if path == OUTPUT or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        rows.append(f"{digest}  {path.relative_to(ROOT).as_posix()}")
    OUTPUT.write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
