#!/usr/bin/env python3
"""Screen the round-2 "up" L2 epilogue identity at the W13 decode leaf.

This is a **screen**, not a promotion lane. Round 1 used the same pattern to
reject BM16 one-SM before spending a full fair lane on it. Promotion still
requires the full leaf/region x eager/graph matrix with three independent
same-process series and all four estimators.

What it isolates: both arms are the *same* candidate shared object, the *same*
`m_grouped_fp8_fp4_gemm_nt_masked` entry, the *same* tensors and the *same*
stream. They differ only in the sixth element of `w13_config`:

    (16, 128, 128, 12, 2, 0)  round-1 BM16 two-SM identity, unchanged
    (16, 128, 128, 12, 2, 1)  same kernel, epilogue TMA store `.L2::evict_last`

so nothing but the one qualifier can move the number. The denominator this
track must beat is the round-1 BM16 candidate; stock is reported alongside for
context, from the separately built same-base stock module.

Correctness is checked before and after timing: the L2 hint changes *when*
lines reach DRAM, never what is written, so the two arms must be bit-identical.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serving_native.w13_runtime import (  # noqa: E402
    _A_SHAPE,
    _A_STRIDE,
    _AS_SHAPE,
    _AS_STRIDE,
    _B_SHAPE,
    _B_STRIDE,
    _BS_SHAPE,
    _BS_STRIDE,
    _OUT_SHAPE,
    _OUT_STRIDE,
    EXPECTED_M_VALUES,
    VARIANT_CONFIGS,
    _load_package,
)

CONTROL = VARIANT_CONFIGS["bm16_2sm"]
CANDIDATE = VARIANT_CONFIGS["up_l2ep"]


def build_inputs(torch: Any, device: Any, expected_m: int, seed: int) -> dict[str, Any]:
    """Exact production ABI with finite FP8 bytes.

    Round 2 recorded that drawing raw FP8 E4M3FN bytes uniformly includes the
    NaN encodings 0x7F/0xFF, which then compare unequal even for a control.
    Restrict both magnitude bytes to finite patterns.
    """
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def finite_fp8(shape, stride):
        raw = torch.randint(0, 0x7F, tuple(shape), generator=generator, dtype=torch.uint8)
        sign = torch.randint(0, 2, tuple(shape), generator=generator, dtype=torch.uint8) << 7
        value = torch.empty_strided(shape, stride, device=device, dtype=torch.float8_e4m3fn)
        value.view(torch.uint8).copy_((raw | sign).to(device))
        return value

    def packed_scale(shape, stride):
        raw = torch.randint(
            110, 140, tuple(shape) + (4,), generator=generator, dtype=torch.int32
        )
        packed = (
            raw[..., 0] | (raw[..., 1] << 8) | (raw[..., 2] << 16) | (raw[..., 3] << 24)
        )
        value = torch.empty_strided(shape, stride, device=device, dtype=torch.int32)
        value.copy_(packed.to(device))
        return value

    out = torch.empty_strided(_OUT_SHAPE, _OUT_STRIDE, device=device, dtype=torch.bfloat16)
    out.fill_(float("nan"))
    masked = torch.full((32,), expected_m, device=device, dtype=torch.int32)
    return {
        "a": finite_fp8(_A_SHAPE, _A_STRIDE),
        "a_scale": packed_scale(_AS_SHAPE, _AS_STRIDE),
        "b": finite_fp8(_B_SHAPE, _B_STRIDE),
        "b_scale": packed_scale(_BS_SHAPE, _BS_STRIDE),
        "out": out,
        "masked_m": masked,
    }


def launch(module: Any, t: dict[str, Any], expected_m: int, config) -> None:
    returned = module.fp8_m_grouped_gemm_nt_masked(
        (t["a"], t["a_scale"]),
        (t["b"], t["b_scale"]),
        t["out"],
        t["masked_m"],
        expected_m,
        compiled_dims="nk",
        disable_ue8m0_cast=True,
        **({} if config is None else {"w13_config": tuple(config)}),
    )
    if returned is not None:
        raise RuntimeError("W13 entry violated the None return contract")


def estimators(pairs: list[tuple[float, float]]) -> dict[str, float]:
    """Pooled, order-balanced, AB-median and BA-median, from raw ordered pairs.

    `pairs` is a list of (reference_us, candidate_us) tagged by start order:
    even indices ran reference-first (AB), odd ran candidate-first (BA).
    """
    ab = [p for i, p in enumerate(pairs) if i % 2 == 0]
    ba = [p for i, p in enumerate(pairs) if i % 2 == 1]
    ratios = lambda xs: [r / c for r, c in xs]  # noqa: E731
    pooled = sum(r for r, _ in pairs) / sum(c for _, c in pairs)
    ab_med = statistics.median(ratios(ab)) if ab else float("nan")
    ba_med = statistics.median(ratios(ba)) if ba else float("nan")
    order_balanced = (
        (sum(r for r, _ in ab) / sum(c for _, c in ab))
        + (sum(r for r, _ in ba) / sum(c for _, c in ba))
    ) / 2
    return {
        "pooled": pooled,
        "order_balanced": order_balanced,
        "ab_median": ab_med,
        "ba_median": ba_med,
        "min": min(pooled, order_balanced, ab_med, ba_med),
    }


def series(torch, module, tensors, expected_m, ref_cfg, cand_cfg, pairs: int):
    """One alternating same-process AB/BA series; returns raw ordered pairs."""
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)

    def one(config) -> float:
        start.record()
        launch(module, tensors, expected_m, config)
        stop.record()
        stop.synchronize()
        return start.elapsed_time(stop) * 1000.0

    raw: list[tuple[float, float]] = []
    for i in range(pairs):
        if i % 2 == 0:  # AB: reference first
            r = one(ref_cfg)
            c = one(cand_cfg)
        else:  # BA: candidate first
            c = one(cand_cfg)
            r = one(ref_cfg)
        raw.append((r, c))
    return raw


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--package",
        type=Path,
        help=(
            "Load one candidate DeepGEMM package directly instead of a build "
            "manifest. Both arms then come from that single shared object, "
            "which is exactly the comparison this screen isolates; the stock "
            "context column is simply unavailable."
        ),
    )
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    import torch

    device = torch.device("cuda", torch.cuda.current_device())
    if torch.cuda.get_device_capability(device.index) != (10, 0):
        raise RuntimeError("this screen requires an sm_100 B200")

    modules: dict[str, Any] = {}
    if args.package is not None:
        modules["candidate"] = _load_package(
            args.package.resolve(), f"w13_screen_candidate_{os.getpid()}"
        )
        modules["stock"] = None
    elif args.manifest is not None:
        manifest = json.loads(args.manifest.read_text())
        for arm in ("stock", "candidate"):
            record = manifest["variants"][arm]
            modules[arm] = _load_package(
                Path(record["package"]), f"w13_screen_{arm}_{os.getpid()}"
            )
    else:
        raise SystemExit("one of --manifest or --package is required")

    result: dict[str, Any] = {
        "physical_gpu": os.environ.get("GLM52_PHYSICAL_GPU"),
        "physical_gpu_uuid": os.environ.get("GLM52_PHYSICAL_GPU_UUID"),
        "device_name": torch.cuda.get_device_name(device.index),
        "manifest": str(args.manifest) if args.manifest else None,
        "package": str(args.package) if args.package else None,
        "control_config": list(CONTROL),
        "candidate_config": list(CANDIDATE),
        "series": args.series,
        "pairs_per_series": args.pairs,
        "expected_m": {},
    }

    for expected_m in EXPECTED_M_VALUES:
        tensors = build_inputs(torch, device, expected_m, seed=1000 + expected_m)

        # ---- exact-numerics gate, before timing -------------------------
        launch(modules["candidate"], tensors, expected_m, CONTROL)
        control_out = tensors["out"].clone()
        tensors["out"].fill_(float("nan"))
        launch(modules["candidate"], tensors, expected_m, CANDIDATE)
        l2ep_out = tensors["out"].clone()
        valid = slice(0, expected_m)
        mismatch_vs_stock = None
        if modules["stock"] is not None:
            tensors["out"].fill_(float("nan"))
            launch(modules["stock"], tensors, expected_m, None)
            stock_out = tensors["out"].clone()
            mismatch_vs_stock = int(
                (control_out[:, valid, :] != stock_out[:, valid, :]).sum().item()
            )
        torch.cuda.synchronize()

        mismatch_l2ep = int((l2ep_out != control_out).sum().item())
        mismatch_valid = int(
            (l2ep_out[:, valid, :] != control_out[:, valid, :]).sum().item()
        )

        # ---- warmup, then alternating series ----------------------------
        for _ in range(args.warmup):
            launch(modules["candidate"], tensors, expected_m, CONTROL)
            launch(modules["candidate"], tensors, expected_m, CANDIDATE)
        torch.cuda.synchronize()

        runs = []
        for _ in range(args.series):
            raw = series(
                torch, modules["candidate"], tensors, expected_m,
                CONTROL, CANDIDATE, args.pairs,
            )
            runs.append({
                "raw_pairs_us": raw,
                "reference_p50_us": statistics.median(r for r, _ in raw),
                "candidate_p50_us": statistics.median(c for _, c in raw),
                "estimators": estimators(raw),
            })

        # Context only: production stock as the reference, the l2ep identity as
        # the candidate. Same alternating discipline, one series.
        start = torch.cuda.Event(enable_timing=True)
        stop = torch.cuda.Event(enable_timing=True)

        def timed(module, config) -> float:
            start.record()
            launch(module, tensors, expected_m, config)
            stop.record()
            stop.synchronize()
            return start.elapsed_time(stop) * 1000.0

        stock_raw: list[tuple[float, float]] = []
        if modules["stock"] is not None:
            for i in range(args.pairs):
                if i % 2 == 0:
                    r = timed(modules["stock"], None)
                    c = timed(modules["candidate"], CANDIDATE)
                else:
                    c = timed(modules["candidate"], CANDIDATE)
                    r = timed(modules["stock"], None)
                stock_raw.append((r, c))

        result["expected_m"][str(expected_m)] = {
            "correctness": {
                "l2ep_vs_control_mismatched_elements_full_slab": mismatch_l2ep,
                "l2ep_vs_control_mismatched_elements_valid_rows": mismatch_valid,
                "control_vs_stock_mismatched_elements_valid_rows": mismatch_vs_stock,
            },
            "vs_bm16_control": runs,
            "vs_stock_context": (
                {"raw_pairs_us": stock_raw, "estimators": estimators(stock_raw)}
                if stock_raw
                else None
            ),
            "weakest_estimator_vs_bm16_control": min(
                run["estimators"]["min"] for run in runs
            ),
        }
        print(json.dumps({
            "expected_m": expected_m,
            "mismatch_l2ep_vs_control": mismatch_l2ep,
            "weakest_vs_bm16": result["expected_m"][str(expected_m)][
                "weakest_estimator_vs_bm16_control"],
            "vs_stock_pooled": (
                result["expected_m"][str(expected_m)]["vs_stock_context"][
                    "estimators"]["pooled"]
                if result["expected_m"][str(expected_m)]["vs_stock_context"]
                else None
            ),
        }), flush=True)

    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
