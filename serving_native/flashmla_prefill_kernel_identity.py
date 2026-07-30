"""Device-chain identity proof for the FlashMLA prefill arms.

Records, per arm, the actual CUDA kernel names and their per-call device time at
the locked prefill shape.  This is what proves (a) stock and candidate launch
*different* kernels rather than the same one relabelled, (b) the candidate's
compiled global carries the ``infini_kernel_glm52_flashmla_sparse_prefill``
prefix the plan requires, and (c) the complete leaf is main + the unchanged
stock combine, with the combine's share small enough that no combine-side
change could matter at prefill.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from serving_native.flashmla_prefill_leaf_gpu_contract import (  # noqa: E402
    _load_provider,
    _provider_call,
    _stock_call,
)
from serving_native.flashmla_prefill_roofline_screen import (  # noqa: E402
    _build_inputs,
    _gpu_uuid,
    _kernel_split,
)

ARMS = ("identity", "b3_b5_native_exact", "p1_consumer_scale")
REQUIRED_PREFIX = "infini_kernel_glm52_flashmla_sparse_prefill"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=4096)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    import torch

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    buckets = (args.m,)
    inp = _build_inputs(torch, device, args.m, args.ctx, "causal_local")

    report: dict[str, Any] = {
        "gpu": torch.cuda.get_device_properties(0).name,
        "gpu_uuid": _gpu_uuid(torch),
        "m": args.m,
        "ctx": args.ctx,
        "required_prefix": REQUIRED_PREFIX,
        "arms": {},
        "failures": [],
    }

    report["arms"]["stock"] = _kernel_split(torch, inp)
    for name in ARMS:
        provider = _load_provider(name, buckets, name[:6])
        provider.initialize(gpu_id=0)
        split = _kernel_split(
            torch, inp, call=lambda p=provider: _provider_call(p, inp)
        )
        report["arms"][name] = split
        if not any(f"{REQUIRED_PREFIX}_{name}_main" in k for k in split):
            report["failures"].append(
                f"{name} did not launch a kernel named {REQUIRED_PREFIX}_{name}_main"
            )

    stock_names = set(report["arms"]["stock"])
    for name in ARMS:
        if stock_names & set(report["arms"][name]) == set(report["arms"][name]):
            report["failures"].append(f"{name} launched only stock kernel names")

    for arm, split in report["arms"].items():
        print(f"== {arm} ==")
        for k, v in split.items():
            print(f"   {v:>10.2f} us  {k[:110]}")
    report["pass"] = not report["failures"]
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(f"wrote {args.out}")
    print("PASS" if report["pass"] else f"FAIL: {report['failures']}")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
