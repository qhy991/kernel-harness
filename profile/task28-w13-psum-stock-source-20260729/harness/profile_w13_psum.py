#!/usr/bin/env python3
"""Exact Task 28 one-kernel NCU harness for a selected post1 variant."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

SGLANG_ROOT = Path(os.environ["SGLANG_ROOT"]).resolve()
sys.path.insert(0, str(SGLANG_ROOT / "python"))

from sglang.srt.layers.glm52_opt import w13_prefill


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("psum", "xor"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    if torch.cuda.get_device_capability() != (10, 0):
        raise RuntimeError("Task 28 NCU harness requires sm_100")
    record, _ = w13_prefill._variant_record(args.manifest, args.variant)
    os.environ["DG_JIT_CACHE_DIR"] = record["jit_cache"]
    os.environ["SGLANG_DG_CACHE_DIR"] = record["jit_cache"]
    os.environ["DG_JIT_USE_NVRTC"] = "0"
    os.environ["SGL_DG_USE_NVRTC"] = "0"
    module, record, _ = w13_prefill.load_variant(
        args.manifest,
        args.variant,
        module_name=f"deep_gemm_task28_ncu_{args.variant}_{os.getpid()}",
    )
    w13_prefill._set_required_runtime_state(module, f"NCU {args.variant}")
    tensors = w13_prefill._allocate_warm_inputs(torch.device("cuda", 0))

    # One matching warmup followed by one matching profiled launch. NCU uses
    # --launch-skip 1 --launch-count 1, so initialization never becomes data.
    w13_prefill._launch_w13(module, tensors, use_psum=True)
    torch.cuda.synchronize()
    w13_prefill._launch_w13(module, tensors, use_psum=True)
    torch.cuda.synchronize()

    print(
        json.dumps(
            {
                "variant": args.variant,
                "manifest": str(args.manifest.resolve()),
                "shared_object": record["shared_object"],
                "shared_object_sha256": digest(Path(record["shared_object"])),
                "jit_cache": record["jit_cache"],
                "shape": {
                    "experts": 32,
                    "valid_rows": 32982,
                    "aligned_rows": 35200,
                    "n": 4096,
                    "k": 6144,
                },
                "launch": {
                    "use_psum_layout": True,
                    "expected_m_for_psum_layout": 1024,
                    "compiled_dims": "nk",
                    "ensure_zero_padding": False,
                    "num_sms": 148,
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
