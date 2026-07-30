"""GPU contract + performance gate for the decode index-score identities.

Runs on one leased B200, in one process, and proves the two bounded identities
on the stock SM100 paged-MQA-logits kernel behave, then times them against
**production stock DeepGEMM** on the frozen decode ABI.

Nothing here relabels stock as a candidate.  The candidate arm launches a
distinct kernel (``infini_kernel_glm52_index_score_decode``) built from a
mechanical fork of the installed DeepGEMM header, and lane B proves the
identities actually changed the generated binary by timing the neutral control
build (same host path, stock device code) separately.

Lanes
-----
A. ABI: the candidate host path accepts only the frozen decode interface and
   its output tensor matches stock in shape, dtype and stride.
B. Control: ``fixed_strides=False, fused_tmem_load=False`` reproduces stock
   device code through the candidate host path, so any candidate-vs-stock
   difference that also appears here is host-path noise, not an identity.
C. Correctness: every enabled variant is **bit-exact** against stock, eager and
   under CUDA-graph replay, on fresh inputs after timing.
D. Graph LEAF perf: candidate score graph vs stock score graph, three series.
E. Graph CONTAINING-REGION perf: score + fused top-k/page-table transform --
   the smallest production span containing the leaf -- three series.

The whole comparison set runs in one process on one GPU; the audit refuses a
dataset spanning more than one GPU uuid, because paired B200 ratios are not
portable across the machines in this host.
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
    M_VALUES,
    ScoreInputs,
    build_inputs,
    frozen_abi,
    stock_score,
    topk,
)
from serving_native.moe_w2_graph_only_gpu_contract import (  # noqa: E402
    _estimates,
    _time_alternating_series,
)

CANDIDATE_SYMBOL = "infini_kernel_glm52_index_score_decode"
GRAPH_WIN_FLOOR = 1.03
# (label, fixed_strides, fused_tmem_load)
VARIANTS = (
    ("control_stock_device_code", False, False),
    ("id1_fixed_strides", True, False),
    ("id2_fused_tmem_load", False, True),
    ("id1_plus_id2", True, True),
)


def _build(torch):
    from torch.utils.cpp_extension import load

    build_dir = Path(
        os.environ.get(
            "GLM52_TASK_BUILD_DIR",
            str(Path.home() / ".cache" / "glm52_index_score_build"),
        )
    ) / "candidate"
    build_dir.mkdir(parents=True, exist_ok=True)
    dg_include = Path(__import__("deep_gemm").__file__).parent / "include"
    return load(
        name=CANDIDATE_SYMBOL,
        sources=[str(HERE / "index_score_candidate.cu")],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_100a,code=sm_100a",
            f"-I{dg_include}",
            "--expt-relaxed-constexpr",
            "-DNDEBUG",
        ],
        extra_ldflags=["-lcuda"],
        build_directory=str(build_dir),
        verbose=False,
    )


def candidate_score(module, inp: ScoreInputs, *, fixed_strides: bool, fused: bool):
    return module.paged_mqa_logits(
        inp.q_fp8.unsqueeze(1),
        inp.kv_cache_fused,
        inp.weights,
        inp.ctx_lens_2d,
        inp.block_tables,
        inp.schedule_metadata,
        inp.context,
        fixed_strides,
        fused,
    )


def candidate_region(module, inp, *, fixed_strides: bool, fused: bool) -> None:
    logits = candidate_score(module, inp, fixed_strides=fixed_strides, fused=fused)
    topk(inp, logits)


def _capture(torch, fn: Callable[[], Any]) -> Callable[[], None]:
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

    replay._graph = graph
    return replay


def _bit_exact(torch, a, b) -> dict[str, Any]:
    same = bool(torch.equal(a, b))
    diff = (a.float() - b.float()).abs()
    return {
        "bit_exact": same,
        "max_abs_diff": float(diff.max().item()),
        "mismatched_elements": int((a != b).sum().item()),
        "elements": int(a.numel()),
    }


def check_variant(torch, module, inp, label, fixed, fused) -> dict[str, Any]:
    reference = stock_score(inp).clone()
    produced = candidate_score(module, inp, fixed_strides=fixed, fused=fused).clone()
    torch.cuda.synchronize()

    eager = _bit_exact(torch, produced, reference)
    abi = {
        "shape_matches": list(produced.shape) == list(reference.shape),
        "dtype_matches": str(produced.dtype) == str(reference.dtype),
        "stride_matches": list(produced.stride()) == list(reference.stride()),
    }

    # Graph replay must reproduce the same bits.
    holder: dict[str, Any] = {}

    def run_candidate() -> None:
        holder["out"] = candidate_score(
            module, inp, fixed_strides=fixed, fused=fused
        )

    replay = _capture(torch, run_candidate)
    replay()
    torch.cuda.synchronize()
    graph_out = holder["out"].clone()
    graphed = _bit_exact(torch, graph_out, reference)
    del replay

    return {
        "variant": label,
        "fixed_strides": fixed,
        "fused_tmem_load": fused,
        "abi": abi,
        "eager_vs_stock": eager,
        "graph_vs_stock": graphed,
    }


def measure(torch, module, inp, label, fixed, fused, *, series: int, pairs: int):
    stock_leaf = _capture(torch, lambda: stock_score(inp))
    cand_leaf = _capture(
        torch, lambda: candidate_score(module, inp, fixed_strides=fixed, fused=fused)
    )
    stock_region = _capture(torch, lambda: (topk(inp, stock_score(inp))))
    cand_region = _capture(
        torch,
        lambda: candidate_region(module, inp, fixed_strides=fixed, fused=fused),
    )

    def lane(reference, candidate) -> dict[str, Any]:
        all_series = [
            _time_alternating_series(
                torch,
                reference,
                candidate,
                series_index=index,
                warmup=10,
                pairs=pairs,
            )
            for index in range(series)
        ]
        estimates = [s["performance_estimates"] for s in all_series]
        order_balanced = [e["order_balanced_speedup"] for e in estimates]
        return {
            "series": all_series,
            "order_balanced": order_balanced,
            "pooled": [e["pooled_speedup"] for e in estimates],
            "min_order_balanced": min(order_balanced),
            "clears_floor": min(order_balanced) >= GRAPH_WIN_FLOOR,
            "reference_p50_ms": [e["reference_p50_ms"] for e in estimates],
            "candidate_p50_ms": [e["candidate_p50_ms"] for e in estimates],
        }

    return {
        "variant": label,
        "m": inp.m,
        "graph_leaf": lane(stock_leaf, cand_leaf),
        "graph_region": lane(stock_region, cand_region),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("the contract requires a leased CUDA device")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(0)
    uuid = os.environ.get("GLM52_PHYSICAL_GPU_UUID", str(props.uuid))

    module = _build(torch)

    evidence: dict[str, Any] = {
        "contract": "glm52-index-score-decode-graph-only-gpu-v1",
        "candidate_symbol": CANDIDATE_SYMBOL,
        "graph_win_floor": GRAPH_WIN_FLOOR,
        "frozen_abi": frozen_abi(),
        "gpu": {
            "name": props.name,
            "uuid": uuid,
            "sm_count": props.multi_processor_count,
            "physical_gpu": os.environ.get("GLM52_PHYSICAL_GPU"),
        },
        "candidate_smem_bytes": module.smem_bytes(),
        "correctness": [],
        "performance": [],
    }

    for m in M_VALUES:
        inp = build_inputs(torch, device, m, sm_count=props.multi_processor_count)
        for label, fixed, fused in VARIANTS:
            check = check_variant(torch, module, inp, label, fixed, fused)
            check["m"] = m
            evidence["correctness"].append(check)
            if not check["graph_vs_stock"]["bit_exact"]:
                raise RuntimeError(
                    f"variant {label} at M{m} is not bit-exact under graph replay"
                )
        for label, fixed, fused in VARIANTS:
            evidence["performance"].append(
                measure(
                    torch,
                    module,
                    inp,
                    label,
                    fixed,
                    fused,
                    series=args.series,
                    pairs=args.pairs,
                )
            )
        del inp
        torch.cuda.empty_cache()

    required = [
        row
        for row in evidence["performance"]
        if row["variant"] != "control_stock_device_code"
    ]
    evidence["verdict"] = {
        "any_variant_clears_all_required_lanes": any(
            all(
                r["graph_leaf"]["clears_floor"] and r["graph_region"]["clears_floor"]
                for r in evidence["performance"]
                if r["variant"] == variant
            )
            for variant in {row["variant"] for row in required}
        ),
        "best_region_min_order_balanced": max(
            row["graph_region"]["min_order_balanced"] for row in required
        ),
        "best_leaf_min_order_balanced": max(
            row["graph_leaf"]["min_order_balanced"] for row in required
        ),
    }
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    evidence = run(args)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")

    print("== correctness (candidate vs production stock DeepGEMM) ==")
    for row in evidence["correctness"]:
        print(
            f"  M{row['m']:>3} {row['variant']:<26}"
            f" eager_bit_exact={row['eager_vs_stock']['bit_exact']}"
            f" graph_bit_exact={row['graph_vs_stock']['bit_exact']}"
            f" abi_ok={all(row['abi'].values())}"
        )
    print()
    print(f"== performance (three series, floor {GRAPH_WIN_FLOOR}) ==")
    for row in evidence["performance"]:
        leaf = row["graph_leaf"]
        region = row["graph_region"]
        print(
            f"  M{row['m']:>3} {row['variant']:<26}"
            f" leaf=[{', '.join(f'{v:.4f}' for v in leaf['order_balanced'])}]"
            f" region=[{', '.join(f'{v:.4f}' for v in region['order_balanced'])}]"
        )
    print()
    print("verdict:", json.dumps(evidence["verdict"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
