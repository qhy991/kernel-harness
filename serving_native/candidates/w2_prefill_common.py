"""CPU-only artifact binding for Task 30 prefill W2 candidates."""

from __future__ import annotations

import json
import os
from pathlib import Path


def artifact_paths() -> tuple[str, ...]:
    text = os.environ.get("SGLANG_GLM52_W2_PREFILL_MANIFEST", "").strip()
    if not text:
        raise RuntimeError("SGLANG_GLM52_W2_PREFILL_MANIFEST is required")
    manifest = Path(text).expanduser().resolve()
    document = json.loads(manifest.read_text())
    paths = [manifest]
    for name in ("stock", "psum", "stage7"):
        record = document["variants"][name]
        paths.extend(
            (
                Path(record["package"]) / "__init__.py",
                Path(record["shared_object"]),
            )
        )
    return tuple(str(path.resolve()) for path in paths)
