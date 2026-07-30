"""GPU screening lane for the decode index-score hotspot (stock baseline).

Establishes, on one leased B200 and in one process:

1. the frozen fixture is byte-identical to the SGLang fused-KV helper;
2. absolute CUDA-graph latency of the **score leaf** and of the **score+top-k
   containing region** at the locked M16/M32 decode buckets;
3. the stock-vs-stock identity noise floor for the inherited alternating
   AB/BA estimator, so a later candidate ratio can be read honestly;
4. the leaf improvement a candidate must reach for the region to clear 1.03.

Nothing here is a candidate.  Both arms are stock; the identity lane exists to
measure noise, and it is labelled as such everywhere it is reported.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from serving_native.index_score_decode_fixture import (  # noqa: E402
    CONTEXT,
    HEAD_DIM_WITH_SF,
    INDEX_HEAD_DIM,
    M_VALUES,
    PAGE_SIZE,
    ScoreInputs,
    build_inputs,
    frozen_abi,
    stock_region,
    stock_score,
    topk,
)
from serving_native.moe_w2_graph_only_gpu_contract import (  # noqa: E402
    _estimates,
    _time_alternating_series,
)

REGION_WIN_FLOOR = 1.03


def gpu_uuid(torch) -> str:
    env = os.environ.get("GLM52_PHYSICAL_GPU_UUID", "").strip()
    if env:
        return env
    try:
        return str(torch.cuda.get_device_properties(0).uuid)
    except Exception:  # pragma: no cover - diagnostic only
        return "unknown"


def verify_fused_kv_layout(torch, device) -> dict[str, Any]:
    """The fast fused-KV build must equal the SGLang reference helper."""
    from sglang.srt.layers.attention.dsa.utils import fp8_mqa_logits_make_fused_kv

    from serving_native.index_score_decode_fixture import _fused_kv_cache

    generator = torch.Generator(device=device)
    generator.manual_seed(30)
    fused, kv_fp8, kv_scale = _fused_kv_cache(torch, device, generator, 4)
    reference = fp8_mqa_logits_make_fused_kv(
        kv_fp8, kv_scale, PAGE_SIZE, INDEX_HEAD_DIM
    )
    equal = bool(torch.equal(fused, reference))
    return {
        "check": "fused_kv_layout_matches_sglang_helper",
        "pages": 4,
        "shape": list(fused.shape),
        "head_dim_with_sf": HEAD_DIM_WITH_SF,
        "equal": equal,
    }


def capture(torch, fn: Callable[[], Any]) -> Callable[[], None]:
    """Capture one region into a CUDA graph on a private stream."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn()
    torch.cuda.synchronize()

    def replay() -> None:
        graph.replay()

    replay._graph = graph  # keep the graph alive
    return replay


def _absolute_ms(torch, replay: Callable[[], None], *, warmup: int, iters: int) -> float:
    for _ in range(warmup):
        replay()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        replay()
    end.record()
    end.synchronize()
    return float(start.elapsed_time(end)) / iters


def screen_bucket(
    torch, device, m: int, *, sm_count: int, series: int, pairs: int, iters: int
) -> dict[str, Any]:
    inp = build_inputs(torch, device, m, sm_count=sm_count)

    # Leaf: score only.  The wrapper allocates `logits` inside the captured
    # region exactly as production does.
    leaf_replay = capture(torch, lambda: stock_score(inp))
    region_replay = capture(torch, lambda: stock_region(inp))

    leaf_ms = _absolute_ms(torch, leaf_replay, warmup=20, iters=iters)
    region_ms = _absolute_ms(torch, region_replay, warmup=20, iters=iters)

    # top-k alone, for the region budget breakdown.
    logits = stock_score(inp)
    torch.cuda.synchronize()
    topk_replay = capture(torch, lambda: topk(inp, logits))
    topk_ms = _absolute_ms(torch, topk_replay, warmup=20, iters=iters)

    # Required leaf gain: region must improve by >= (1 - 1/1.03).
    required_region_delta_ms = region_ms * (1.0 - 1.0 / REGION_WIN_FLOOR)
    required_leaf_ratio = (
        leaf_ms / (leaf_ms - required_region_delta_ms)
        if leaf_ms > required_region_delta_ms
        else float("inf")
    )

    identity_series = [
        _time_alternating_series(
            torch,
            leaf_replay,
            leaf_replay,
            series_index=index,
            warmup=10,
            pairs=pairs,
        )
        for index in range(series)
    ]
    region_identity_series = [
        _time_alternating_series(
            torch,
            region_replay,
            region_replay,
            series_index=index,
            warmup=10,
            pairs=pairs,
        )
        for index in range(series)
    ]

    def summarise(all_series: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "order_balanced": [
                s["performance_estimates"]["order_balanced_speedup"]
                for s in all_series
            ],
            "pooled": [
                s["performance_estimates"]["pooled_speedup"] for s in all_series
            ],
        }

    return {
        "m": m,
        "sm_count": sm_count,
        "leaf_ms": leaf_ms,
        "region_ms": region_ms,
        "topk_ms": topk_ms,
        "score_share_of_region": leaf_ms / region_ms,
        "region_minus_leaf_minus_topk_ms": region_ms - leaf_ms - topk_ms,
        "required_region_delta_ms": required_region_delta_ms,
        "required_leaf_ratio_for_region_1p03": required_leaf_ratio,
        "stock_vs_stock_identity_leaf": summarise(identity_series),
        "stock_vs_stock_identity_region": summarise(region_identity_series),
        "inputs_contract": inp.contract(torch),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("screening requires a leased CUDA device")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(0)
    sm_count = props.multi_processor_count

    evidence: dict[str, Any] = {
        "contract": "glm52-index-score-decode-screen-v1",
        "purpose": "stock baseline + noise floor; no candidate is involved",
        "gpu": {
            "name": props.name,
            "uuid": gpu_uuid(torch),
            "sm_count": sm_count,
            "physical_gpu": os.environ.get("GLM52_PHYSICAL_GPU"),
        },
        "frozen_abi": frozen_abi(),
        "layout_check": verify_fused_kv_layout(torch, device),
        "buckets": [],
    }
    if not evidence["layout_check"]["equal"]:
        raise RuntimeError("fused KV fixture does not match the SGLang helper")

    for m in M_VALUES:
        evidence["buckets"].append(
            screen_bucket(
                torch,
                device,
                m,
                sm_count=sm_count,
                series=args.series,
                pairs=args.pairs,
                iters=args.iters,
            )
        )
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    evidence = run(args)
    text = json.dumps(evidence, indent=2, sort_keys=True)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n")
    for bucket in evidence["buckets"]:
        print(
            f"M{bucket['m']:>3}  leaf={bucket['leaf_ms'] * 1e3:8.3f}us"
            f"  topk={bucket['topk_ms'] * 1e3:8.3f}us"
            f"  region={bucket['region_ms'] * 1e3:8.3f}us"
            f"  leaf/region={bucket['score_share_of_region']:.3f}"
            f"  need_leaf>={bucket['required_leaf_ratio_for_region_1p03']:.4f}x"
        )
        print(
            "      identity leaf ob="
            + ", ".join(
                f"{v:.4f}"
                for v in bucket["stock_vs_stock_identity_leaf"]["order_balanced"]
            )
            + " | identity region ob="
            + ", ".join(
                f"{v:.4f}"
                for v in bucket["stock_vs_stock_identity_region"]["order_balanced"]
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
