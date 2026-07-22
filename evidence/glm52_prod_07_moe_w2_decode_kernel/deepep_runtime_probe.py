#!/usr/bin/env python3
"""Capture the stock DeepEP overlay and four/eight-rank config identities."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    import deep_ep
    import deep_ep_cpp
    import torch

    extension = Path(deep_ep_cpp.__file__).resolve()
    properties = torch.cuda.get_device_properties(0)
    result = {
        "schema_version": 1,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "visible_device_count": torch.cuda.device_count(),
        "device_0": {
            "name": properties.name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "multi_processor_count": properties.multi_processor_count,
        },
        "deep_ep_module": str(Path(deep_ep.__file__).resolve()),
        "deep_ep_version": getattr(deep_ep, "__version__", None),
        "deep_ep_extension": str(extension),
        "deep_ep_extension_sha256": sha256(extension),
        "configs": {
            "ep4_dispatch": str(deep_ep.Buffer.get_dispatch_config(4)),
            "ep4_combine": str(deep_ep.Buffer.get_combine_config(4)),
            "ep8_dispatch": str(deep_ep.Buffer.get_dispatch_config(8)),
            "ep8_combine": str(deep_ep.Buffer.get_combine_config(8)),
        },
    }
    output = Path(sys.argv[1]).resolve()
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
