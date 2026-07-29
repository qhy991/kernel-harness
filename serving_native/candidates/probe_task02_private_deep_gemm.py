#!/usr/bin/env python3
"""Prove stock/private DeepGEMM runtime state and source-control reproducibility."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    import deep_gemm
    import torch

    from serving_native.candidates.task02_private_deep_gemm import (
        CONTROL,
        load_private_module,
    )

    control, record = load_private_module(CONTROL)
    stock_before = {
        "num_sms": int(deep_gemm.get_num_sms()),
        "tc_util": int(deep_gemm.get_tc_util()),
        "pdl": bool(deep_gemm.get_pdl()),
    }
    control_before = {
        "num_sms": int(control.get_num_sms()),
        "tc_util": int(control.get_tc_util()),
        "pdl": bool(control.get_pdl()),
    }
    control.set_num_sms(146)
    stock_after_private_mutation = {
        "num_sms": int(deep_gemm.get_num_sms()),
        "tc_util": int(deep_gemm.get_tc_util()),
        "pdl": bool(deep_gemm.get_pdl()),
    }
    control_after_private_mutation = {
        "num_sms": int(control.get_num_sms()),
        "tc_util": int(control.get_tc_util()),
        "pdl": bool(control.get_pdl()),
    }

    x = torch.zeros((4096, 6144), dtype=torch.float8_e4m3fn, device="cuda")
    weight = torch.zeros((2624, 6144), dtype=torch.float8_e4m3fn, device="cuda")
    x_scale = torch.empty((12, 4096), dtype=torch.int32, device="cuda").t()
    weight_scale = torch.empty((12, 2624), dtype=torch.int32, device="cuda").t()
    x_scale.fill_(0x7F7F7F7F)
    weight_scale.fill_(0x7F7F7F7F)
    stock_out = torch.empty((4096, 2624), dtype=torch.bfloat16, device="cuda")
    control_out = torch.empty_like(stock_out)
    deep_gemm.fp8_gemm_nt(
        (x, x_scale), (weight, weight_scale), stock_out, compiled_dims="nk"
    )
    control.fp8_fp4_gemm_nt(
        x,
        x_scale,
        weight,
        weight_scale,
        control_out,
        None,
        None,
        None,
        None,
        "nk",
        False,
    )
    torch.cuda.synchronize()
    bitwise = bool(torch.equal(stock_out, control_out))

    document = {
        "schema": "task02_private_deep_gemm_isolation_v1",
        "stock_before": stock_before,
        "control_before": control_before,
        "stock_after_private_mutation": stock_after_private_mutation,
        "control_after_private_mutation": control_after_private_mutation,
        "stock_state_unchanged": stock_before == stock_after_private_mutation,
        "private_state_changed_only": (
            control_before["num_sms"] == 148
            and control_after_private_mutation["num_sms"] == 146
        ),
        "pdl_never_changed": (
            not stock_before["pdl"]
            and not control_before["pdl"]
            and not stock_after_private_mutation["pdl"]
            and not control_after_private_mutation["pdl"]
        ),
        "same_source_control_bitwise": bitwise,
        "private_record": record,
        "artifacts": {
            "script": {
                "path": str(Path(__file__).resolve()),
                "sha256": _sha256(Path(__file__).resolve()),
            },
            "stock_shared_object": {
                "path": str(Path(deep_gemm.__file__).resolve().parent / "_C.so"),
                "sha256": _sha256(
                    Path(deep_gemm.__file__).resolve().parent / "_C.so"
                ),
            },
        },
    }
    if not (
        document["stock_state_unchanged"]
        and document["private_state_changed_only"]
        and document["pdl_never_changed"]
        and document["same_source_control_bitwise"]
    ):
        raise RuntimeError(json.dumps(document, indent=2, sort_keys=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: document[key] for key in (
        "stock_state_unchanged",
        "private_state_changed_only",
        "pdl_never_changed",
        "same_source_control_bitwise",
    )}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
