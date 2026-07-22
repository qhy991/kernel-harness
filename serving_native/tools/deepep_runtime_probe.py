#!/usr/bin/env python3
"""Record the imported pinned DeepEP/CUDA identity on one locked GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
from datetime import datetime, timezone
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_all_gpu_lock() -> None:
    expected = {
        8: "all4.intent.lock",
        9: "gpu0.lock",
        10: "gpu1.lock",
        11: "gpu2.lock",
        12: "gpu3.lock",
    }
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0,1,2,3":
        raise RuntimeError("DeepEP probe requires with_all_gpus_lock.sh")
    for descriptor, basename in expected.items():
        target = os.readlink(f"/proc/self/fd/{descriptor}")
        if Path(target).name != basename:
            raise RuntimeError(
                f"lock descriptor {descriptor} does not identify {basename}: {target}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    _assert_all_gpu_lock()

    # These imports and queries initialize CUDA, so this program must be run
    # only through with_all_gpus_lock.sh for this goal.
    import deep_ep
    import deep_ep_cpp
    import torch

    extension = Path(deep_ep_cpp.__file__).resolve()
    props = torch.cuda.get_device_properties(0)
    record = {
        "schema_version": 1,
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "hostname": platform.node(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "visible_device_count": torch.cuda.device_count(),
        "device_0": {
            "name": props.name,
            "capability": list(torch.cuda.get_device_capability(0)),
            "multi_processor_count": props.multi_processor_count,
            "total_memory_bytes": props.total_memory,
            "uuid": str(getattr(props, "uuid", "unavailable")),
        },
        "deep_ep_module": str(Path(deep_ep.__file__).resolve()),
        "deep_ep_version": getattr(deep_ep, "__version__", None),
        "deep_ep_extension": str(extension),
        "deep_ep_extension_sha256": _sha256(extension),
        "stock_configs": {
            "ep4_dispatch": str(deep_ep.Buffer.get_dispatch_config(4)),
            "ep4_combine": str(deep_ep.Buffer.get_combine_config(4)),
            "ep8_dispatch": str(deep_ep.Buffer.get_dispatch_config(8)),
            "ep8_combine": str(deep_ep.Buffer.get_combine_config(8)),
        },
    }
    output = Path(args.output).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps(record, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
