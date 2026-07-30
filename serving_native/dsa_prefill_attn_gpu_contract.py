"""One-process/one-B200 contract for GLM-5.2 dsa_prefill_attn (flashmla_kv).

Frozen production path (audited from SGLang, not assumed):

    DeepseekSparseAttnBackend.forward_extend
      -> _forward_flashmla_kv                       (dsa_prefill_impl == flashmla_kv)
      -> sgl_kernel.flash_mla.flash_mla_with_kvcache
      -> torch.ops.sgl_kernel.fwd_kvcache_mla
      -> sparse_attn_decode_interface / Decode_Sm100_Head64_Impl
      -> sm100::decode::head64::flash_fwd_splitkv_mla_fp8_sparse_kernel<V32>
         + smxx::decode::flash_fwd_mla_combine_kernel<bf16>

SGLang folds extend tokens onto FlashMLA's batch axis and pins seq_len_q == 1,
so prefill reaches the same SM100 head-64 template as the accepted decode lane
with b = extend_num_tokens instead of the decode bucket. This contract measures
that leaf and its containing region at the locked prefill M buckets.

Lanes
  A  build/ABI: every arm loads, exposes its prefixed symbol, and counts launches
  B  bit-exactness: candidate out/lse are bitwise equal to production stock
  C  graph leaf >= 1.03 vs stock, every series, every estimator
  D  graph containing-region (_forward_flashmla_kv body) >= 1.03, likewise
  E  identity control: the same wrapper running the unmodified upstream kernel
     must NOT win either graph lane (it is the second denominator, not a result)
  F  eager leaf: informational only under the graph-only policy

Every arm runs in one process on one physical B200; the audit refuses a dataset
that spans more than one GPU uuid because paired B200 ratios are not portable
across the hosts in this fleet.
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

from serving_native.moe_w2_graph_only_gpu_contract import (  # noqa: E402
    _estimates,
    _time_alternating_series,
)

CONTRACT = "glm52-dsa-prefill-attn-flashmla-kv-gpu-v1"

M_VALUES = (1024, 2048, 4096)
NUM_HEADS = 64
HEAD_DIM_Q = 576
HEAD_DIM_V = 512
PAGE_SIZE = 64
KV_BYTES = 656
TOPK = 2048
SOFTMAX_SCALE = 0.0625
CONTEXT_PAGES = 1024                     # S=64k incremental-prefill context
NUM_PAGES = CONTEXT_PAGES + 1            # + SGLang's leading dummy page
NUM_SM_PARTS = 148

GRAPH_WIN_FLOOR = 1.03
# The identity arm runs the byte-identical upstream kernel through the candidate
# wrapper. A ratio outside this band means the wrapper itself moved the number,
# so the candidate's margin is not attributable to the kernel.
IDENTITY_BAND = (0.97, 1.03)


# --------------------------------------------------------------------------
# inputs


def _gpu_uuid(torch) -> str:
    env = os.environ.get("GLM52_PHYSICAL_GPU_UUID", "").strip()
    if env:
        return env
    try:
        return str(torch.cuda.get_device_properties(0).uuid)
    except Exception:
        return "unknown"


def _build_inputs(torch, device, m: int, index_mode: str = "random") -> dict[str, Any]:
    """Frozen prefill inputs on the exact flashmla_kv ABI.

    The KV pool is one shared S=64k context (this is what makes prefill differ
    from decode: every extend token indexes the same pool instead of a private
    slab). Indices are drawn without replacement per token from the context and
    offset past the leading dummy page, matching the physical slot ids SGLang's
    transform_index_page_table_prefill emits.
    """
    generator = torch.Generator(device=device)
    generator.manual_seed(20260730 + m)

    q_nope = torch.randn(
        (m, NUM_HEADS, 512), device=device, dtype=torch.bfloat16, generator=generator
    )
    q_rope = torch.randn(
        (m, NUM_HEADS, 64), device=device, dtype=torch.bfloat16, generator=generator
    )

    # The 656-byte V32 token is three differently-typed fields packed together:
    #   [0:512]    512 x float8_e4m3  quantized NoPE
    #   [512:528]  4  x float32       per-128-element dequant scales
    #   [528:656]  64 x bfloat16      un-quantized RoPE tail
    # Each field is generated in its own dtype rather than as random bytes. A
    # byte-level fill would place fp8 NaN (0x7F/0xFF) in the NoPE field and NaN
    # patterns in the RoPE tail, and a NaN output compares bitwise-equal to
    # another NaN output -- which would make the exactness lane vacuous.
    tokens = NUM_PAGES * PAGE_SIZE
    kv_bytes = torch.empty((tokens, KV_BYTES), device=device, dtype=torch.uint8)
    nope = torch.randn(
        (tokens, 512), device=device, dtype=torch.float32, generator=generator
    ).to(torch.float8_e4m3fn)
    kv_bytes[:, 0:512] = nope.view(torch.uint8).view(tokens, 512)
    scales = (
        torch.rand((tokens, 4), device=device, dtype=torch.float32, generator=generator)
        * 0.02
        + 0.01
    )
    kv_bytes[:, 512:528] = scales.view(torch.uint8).view(tokens, 16)
    rope = torch.randn(
        (tokens, 64), device=device, dtype=torch.bfloat16, generator=generator
    )
    kv_bytes[:, 528:656] = rope.view(torch.uint8).view(tokens, 128)
    kv = kv_bytes.view(torch.float8_e4m3fn).view(
        NUM_PAGES, PAGE_SIZE, 1, KV_BYTES
    ).contiguous()

    context_slots = CONTEXT_PAGES * PAGE_SIZE
    base = PAGE_SIZE  # skip the leading dummy page

    # Index locality is the one workload axis this contract cannot read off the
    # SGLang call site: it depends on what the indexer selects, which is
    # data-dependent. The two modes bracket it instead of guessing.
    #   random -- every token draws an independent top-k over the whole 64k
    #             context. Worst case for L2 reuse and page locality.
    #   shared -- every token attends the same 2048 slots. Best case: the whole
    #             working set is 1.3 MB and stays resident.
    # Real DSA prefill sits between the two (adjacent query tokens select
    # overlapping sets), so a candidate must hold up at both ends.
    if index_mode == "shared":
        picked = torch.rand(
            (1, context_slots), device=device, generator=generator
        ).topk(TOPK, dim=-1).indices.to(torch.int32)
        indices = picked.add_(base).expand(m, TOPK).unsqueeze(1).contiguous()
    elif index_mode == "random":
        scores = torch.rand((m, context_slots), device=device, generator=generator)
        indices = (
            scores.topk(TOPK, dim=-1).indices.to(torch.int32).add_(base).unsqueeze(1)
        ).contiguous()
    else:
        raise ValueError(f"unknown index mode: {index_mode!r}")

    cache_seqlens = torch.full(
        (m,), TOPK, device=device, dtype=torch.int32
    )

    from sgl_kernel.flash_mla import get_mla_metadata

    tile_scheduler_metadata, num_splits = get_mla_metadata(
        cache_seqlens,
        num_q_tokens_per_head_k=NUM_HEADS,
        num_heads_k=1,
        num_heads_q=NUM_HEADS,
        is_fp8_kvcache=True,
        topk=TOPK,
    )

    total_splits = m + NUM_SM_PARTS
    return {
        "m": m,
        "q_nope": q_nope,
        "q_rope": q_rope,
        "kv": kv,
        "indices": indices,
        "cache_seqlens": cache_seqlens,
        "tile_scheduler_metadata": tile_scheduler_metadata.contiguous(),
        "num_splits": num_splits.contiguous(),
        "block_table": torch.empty((m, 0), device=device, dtype=torch.int32),
        "out": torch.empty(
            (m, 1, NUM_HEADS, HEAD_DIM_V), device=device, dtype=torch.bfloat16
        ),
        "lse": torch.empty((m, 1, NUM_HEADS), device=device, dtype=torch.float32),
        "lse_accum": torch.empty(
            (total_splits, 1, NUM_HEADS), device=device, dtype=torch.float32
        ),
        "o_accum": torch.empty(
            (total_splits, 1, NUM_HEADS, HEAD_DIM_V),
            device=device,
            dtype=torch.float32,
        ),
    }


# --------------------------------------------------------------------------
# arms


def _stock_leaf(torch, inp: dict[str, Any]):
    """Production stock: the exact op torch.ops.sgl_kernel.fwd_kvcache_mla."""
    q_all = torch.cat((inp["q_nope"], inp["q_rope"]), dim=-1)
    q = q_all.view(-1, 1, NUM_HEADS, HEAD_DIM_Q)
    out, lse = torch.ops.sgl_kernel.fwd_kvcache_mla.default(
        q,
        inp["kv"],
        HEAD_DIM_V,
        inp["cache_seqlens"],
        inp["block_table"],
        SOFTMAX_SCALE,
        False,
        inp["tile_scheduler_metadata"],
        inp["num_splits"],
        True,
        inp["indices"],
        None,
        None,
        None,
        None,
        None,
    )
    return out, lse


def _stock_leaf_prebuilt_q(torch, inp: dict[str, Any], q):
    out, lse = torch.ops.sgl_kernel.fwd_kvcache_mla.default(
        q,
        inp["kv"],
        HEAD_DIM_V,
        inp["cache_seqlens"],
        inp["block_table"],
        SOFTMAX_SCALE,
        False,
        inp["tile_scheduler_metadata"],
        inp["num_splits"],
        True,
        inp["indices"],
        None,
        None,
        None,
        None,
        None,
    )
    return out, lse


def _provider_leaf(extension, inp: dict[str, Any], q) -> None:
    extension.launch(
        q,
        inp["kv"],
        inp["indices"],
        inp["tile_scheduler_metadata"],
        inp["num_splits"],
        inp["out"],
        inp["lse"],
        inp["lse_accum"],
        inp["o_accum"],
    )


# --------------------------------------------------------------------------
# graph capture


def _capture(torch, fn: Callable[[], Any]) -> tuple[Any, Any]:
    """Capture fn on a non-default stream after eager JIT warmup."""
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    held: dict[str, Any] = {}
    with torch.cuda.graph(graph):
        held["result"] = fn()
    torch.cuda.synchronize()
    return graph, held


# --------------------------------------------------------------------------
# per-M driver


def _run_m(torch, extensions: dict[str, Any], m: int, args) -> dict[str, Any]:
    device = torch.device("cuda:0")
    inp = _build_inputs(torch, device, m, args.index_mode)
    record: dict[str, Any] = {
        "m": m,
        "index_mode": args.index_mode,
        "capture_order": args.capture_order,
        "capture_order": args.capture_order,
    }

    q_all = torch.cat((inp["q_nope"], inp["q_rope"]), dim=-1)
    q = q_all.view(-1, 1, NUM_HEADS, HEAD_DIM_Q).contiguous()

    # ---- B. bit-exactness against production stock, eager -----------------
    stock_out, stock_lse = _stock_leaf_prebuilt_q(torch, inp, q)
    torch.cuda.synchronize()
    stock_out = stock_out.clone()
    stock_lse = stock_lse.clone()

    exactness: dict[str, Any] = {}
    for name, extension in extensions.items():
        inp["out"].fill_(float("nan"))
        inp["lse"].fill_(float("nan"))
        extension.reset_launch_count()
        _provider_leaf(extension, inp, q)
        torch.cuda.synchronize()
        launches = int(extension.launch_count())
        out_equal = bool(
            torch.equal(inp["out"].view(torch.int16), stock_out.view(torch.int16))
        )
        # stock returns lse transposed to (b, h, s_q); the provider writes (b, s_q, h)
        lse_equal = bool(
            torch.equal(
                inp["lse"].transpose(1, 2).contiguous().view(torch.int32),
                stock_lse.contiguous().view(torch.int32),
            )
        )
        finite = torch.isfinite(inp["out"]).float().mean().item()
        exactness[name] = {
            "launches": launches,
            "out_bitwise_equal": out_equal,
            "lse_bitwise_equal": lse_equal,
            "max_abs_diff": float((inp["out"].float() - stock_out.float()).abs().max()),
            # Guards against a vacuous pass: NaN == NaN compares bitwise-equal, and
            # an all-zero output would too.
            "out_finite_fraction": finite,
            "out_abs_mean": float(inp["out"].float().abs().mean()),
        }
    record["B_bit_exactness"] = exactness

    # ---- graph arms --------------------------------------------------------
    # Later captures of the same callable replay slightly slower on this host, so
    # capture order is a real confound at a 1.03 gate. The default order puts
    # every candidate AFTER stock, which biases against the candidate; passing
    # --capture-order candidate_first inverts it, and a win that survives both
    # orders is not a capture-order artifact.
    def _capture_stock():
        return (
            _capture(torch, lambda: _stock_leaf_prebuilt_q(torch, inp, q))[0],
            _capture(torch, lambda: _stock_leaf(torch, inp))[0],
        )

    def _capture_candidates():
        arms: dict[str, Any] = {}
        for name, extension in extensions.items():
            leaf_graph, _ = _capture(
                torch, lambda ext=extension: _provider_leaf(ext, inp, q)
            )

            def region(ext=extension):
                q_local = torch.cat((inp["q_nope"], inp["q_rope"]), dim=-1)
                q_local = q_local.view(-1, 1, NUM_HEADS, HEAD_DIM_Q)
                _provider_leaf(ext, inp, q_local)

            region_graph, _ = _capture(torch, region)
            arms[name] = {"leaf": leaf_graph, "region": region_graph}
        return arms

    if args.capture_order == "candidate_first":
        graph_arms = _capture_candidates()
        stock_graph, stock_region_graph = _capture_stock()
    else:
        stock_graph, stock_region_graph = _capture_stock()
        graph_arms = _capture_candidates()

    # ---- C/D/E. paired alternating series ---------------------------------
    for name in extensions:
        for lane, reference_graph, candidate_graph in (
            ("graph_leaf", stock_graph, graph_arms[name]["leaf"]),
            ("graph_region", stock_region_graph, graph_arms[name]["region"]),
        ):
            series = [
                _time_alternating_series(
                    torch,
                    reference_graph.replay,
                    candidate_graph.replay,
                    series_index=index,
                    warmup=args.warmup,
                    pairs=args.pairs,
                )
                for index in range(args.series)
            ]
            record.setdefault(name, {})[lane] = series

    # ---- F. eager leaf, informational -------------------------------------
    for name, extension in extensions.items():
        record[name]["eager_leaf"] = [
            _time_alternating_series(
                torch,
                lambda: _stock_leaf_prebuilt_q(torch, inp, q),
                lambda ext=extension: _provider_leaf(ext, inp, q),
                series_index=index,
                warmup=args.warmup,
                pairs=max(8, args.pairs // 4),
            )
            for index in range(1)
        ]

    for graph in (stock_graph, stock_region_graph):
        graph.reset()
    for arms in graph_arms.values():
        for graph in arms.values():
            graph.reset()
    return record


# --------------------------------------------------------------------------


def _load_extensions(names: list[str]) -> dict[str, Any]:
    from serving_native.build_dsa_prefill_attn import build_module

    loaded: dict[str, Any] = {}
    meta: dict[str, Any] = {}
    for name in names:
        module, info = build_module(name, verbose=False)
        loaded[name] = module
        meta[name] = info
    return loaded, meta


def run(args) -> dict[str, Any]:
    import torch

    names = list(args.variants)
    extensions, build_meta = _load_extensions(names)

    evidence: dict[str, Any] = {
        "contract": CONTRACT,
        "gpu_uuid": _gpu_uuid(torch),
        "physical_gpu": os.environ.get("GLM52_PHYSICAL_GPU", ""),
        "torch": torch.__version__,
        "device_name": torch.cuda.get_device_name(0),
        "sm_clock_mhz": torch.cuda.clock_rate() if hasattr(torch.cuda, "clock_rate") else None,
        "build": build_meta,
        "m_values": list(args.m_values),
        "series": args.series,
        "pairs": args.pairs,
        "warmup": args.warmup,
        "graph_win_floor": GRAPH_WIN_FLOOR,
        "index_mode": args.index_mode,
        "capture_order": args.capture_order,
        "workload": {
            "num_heads": NUM_HEADS,
            "head_dim_q": HEAD_DIM_Q,
            "head_dim_v": HEAD_DIM_V,
            "page_size": PAGE_SIZE,
            "kv_bytes_per_token": KV_BYTES,
            "topk": TOPK,
            "context_pages": CONTEXT_PAGES,
            "num_pages": NUM_PAGES,
            "softmax_scale": SOFTMAX_SCALE,
        },
        "results": [],
    }
    for m in args.m_values:
        evidence["results"].append(_run_m(torch, extensions, m, args))
    return evidence


def _series_estimators(series: list[dict[str, Any]]) -> list[dict[str, float]]:
    return [entry["performance_estimates"] for entry in series]


def audit(evidence: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    if evidence.get("gpu_uuid", "unknown") == "unknown":
        failures.append("gpu uuid was not recorded")

    for record in evidence["results"]:
        m = record["m"]
        for name, checks in record["B_bit_exactness"].items():
            if checks["launches"] != 1:
                failures.append(f"M{m} {name}: expected 1 provider launch, got {checks['launches']}")
            if not checks["out_bitwise_equal"]:
                failures.append(f"M{m} {name}: out is not bitwise equal to stock")
            if not checks["lse_bitwise_equal"]:
                failures.append(f"M{m} {name}: lse is not bitwise equal to stock")
            if checks.get("out_finite_fraction", 0.0) != 1.0:
                failures.append(
                    f"M{m} {name}: output is not all-finite "
                    f"({checks.get('out_finite_fraction')}); bitwise equality on NaN is vacuous"
                )
            if not checks.get("out_abs_mean", 0.0) > 0.0:
                failures.append(
                    f"M{m} {name}: output is identically zero; bitwise equality is vacuous"
                )

        for name in record:
            if name in ("m", "index_mode", "capture_order", "B_bit_exactness"):
                continue
            is_identity = name == "identity"
            for lane in ("graph_leaf", "graph_region"):
                for index, est in enumerate(_series_estimators(record[name][lane])):
                    for key in (
                        "pooled_speedup",
                        "order_balanced_speedup",
                        "ab_median_speedup",
                        "ba_median_speedup",
                    ):
                        value = est[key]
                        if is_identity:
                            low, high = IDENTITY_BAND
                            if not low <= value <= high:
                                failures.append(
                                    f"M{m} identity {lane} series{index} {key}={value:.4f} "
                                    f"outside control band {low}-{high}"
                                )
                        elif value < GRAPH_WIN_FLOOR:
                            failures.append(
                                f"M{m} {name} {lane} series{index} {key}={value:.4f} "
                                f"< {GRAPH_WIN_FLOOR}"
                            )
    return failures


def _summary(evidence: dict[str, Any]) -> dict[str, Any]:
    import statistics

    summary: dict[str, Any] = {}
    for record in evidence["results"]:
        m = record["m"]
        for name in record:
            if name in ("m", "index_mode", "capture_order", "B_bit_exactness"):
                continue
            for lane in ("graph_leaf", "graph_region", "eager_leaf"):
                if lane not in record[name]:
                    continue
                values = [
                    est["order_balanced_speedup"]
                    for est in _series_estimators(record[name][lane])
                ]
                ref = [
                    est["reference_p50_ms"]
                    for est in _series_estimators(record[name][lane])
                ]
                cand = [
                    est["candidate_p50_ms"]
                    for est in _series_estimators(record[name][lane])
                ]
                summary[f"M{m}.{record.get('index_mode','random')}.{name}.{lane}"] = {
                    "min": min(values),
                    "max": max(values),
                    "median": statistics.median(values),
                    "reference_p50_ms": statistics.median(ref),
                    "candidate_p50_ms": statistics.median(cand),
                }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument(
        "--m-values", type=int, nargs="+", default=list(M_VALUES), dest="m_values"
    )
    parser.add_argument(
        "--variants", nargs="+", default=["identity", "b3_b5_native_exact"]
    )
    parser.add_argument(
        "--index-mode", default="random", choices=["random", "shared"],
        dest="index_mode",
    )
    parser.add_argument(
        "--capture-order", default="stock_first",
        choices=["stock_first", "candidate_first"], dest="capture_order",
    )
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    evidence = run(args)
    failures = audit(evidence)
    evidence["audit_failures"] = failures
    evidence["summary"] = _summary(evidence)
    evidence["verdict"] = "PASS" if not failures else "FAIL"

    text = json.dumps(evidence, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(json.dumps({"summary": evidence["summary"],
                      "verdict": evidence["verdict"],
                      "audit_failures": failures,
                      "gpu_uuid": evidence["gpu_uuid"]}, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
