"""GPU contract + performance gate for the graph-only MoE SwiGLU/quant dispatch.

Runs on one leased B200 and proves the decode ``moe_act_quant`` graph-only
dispatch behaves, then times the candidate against **production stock** on the
locked packed-UE8M0 ABI. Nothing here relabels stock as a candidate: the two
arms launch genuinely different kernels (stock
``silu_mul_quant_varlen_kernel<1,1,0,1,0>`` on a padded 8192-CTA grid versus the
Triton ``infini_kernel_glm52_moe_swiglu_quant_decode_validcta`` on the
host-known ``M * topk`` grid), the audit records both kernel identities and
proves they differ, and the outputs must match bit-for-bit.

This mirrors ``o_proj_graph_only_gpu_contract`` / ``fused_qkv_a_...`` at the MoE
activation node. The prior lease already measured the region's Amdahl ceiling
(``moe_swiglu_region_ceiling_probe``): deleting the activation node outright
reaches only 1.0247-1.0301 on the weakest required per-series estimator, so lane
G is expected to fail. It is run anyway, on this checkout, so the disposition
rests on a measured attempt rather than on prior evidence.

Lanes
-----
A. eager + ``SGLANG_GLM52_MOE_ACT_QUANT_GRAPH_ONLY=1`` (production) declines
   before any provider launch and the caller keeps stock;
B. eager + ``=0`` (diagnostic) still selects the candidate;
C. CUDA-graph capture selects the candidate under the production setting and the
   captured leaf is exactly one kernel node carrying the ``infini_kernel_``
   symbol prefix, with an identity different from stock's;
D. correctness: candidate FP8 bytes and packed UE8M0 scale words are identical
   to stock, on the frozen decode mask and on adversarial masks, with inactive
   rows left poisoned;
E. region topology: the candidate region graph differs from the stock region
   graph only at the activation node, with the same ordered W13/W2 neighbours;
F. graph LEAF perf, candidate vs stock, three series;
G. graph CONTAINING-REGION perf (``stock W13 -> act/quant -> stock W2``), three
   series -- the plan's decisive gate;
H. region identity control (two stock captures against each other), which bounds
   the noise floor of G. Informational, never a gate.

Run through ``with_hotspot_gpu.sh`` only.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from serving_native.moe_w2_graph_only_gpu_contract import (  # noqa: E402
    _estimates,
    _time_alternating_series,
)

PROVIDER_PATH = (HERE / "providers" / "moe_swiglu_quant_decode_validcta.py").resolve()
CANDIDATE_SYMBOL = "infini_kernel_glm52_moe_swiglu_quant_decode_validcta"
SYMBOL_PREFIX = "infini_kernel_glm52_moe_swiglu_quant_decode"
STOCK_KERNEL_MARKER = "silu_mul_quant_varlen_kernel"
OP = "moe_act_quant"
GRAPH_ONLY_ENV = "SGLANG_GLM52_MOE_ACT_QUANT_GRAPH_ONLY"
# hidden 2048 / group 128 = 16 UE8M0 groups, four bytes per packed int32.
HIDDEN_PACKED_GROUPS = 4

GRAPH_WIN_FLOOR = 1.03
IDENTITY_LANE_TOLERANCE = 0.01

REGION_WORKLOADS = {
    4: "moe_w2_hotspot_region_decode_em4",
    5: "moe_w2_hotspot_region_decode_em5",
    8: "moe_w2_hotspot_region_decode_em8",
    9: "moe_w2_hotspot_region_decode_em9",
}

# Adversarial masks for lane D. Each must keep sum(masked_m) reachable by the
# candidate grid or exercise its strided-loop tail deliberately.
ADVERSARIAL_MASKS: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("zero_all_experts", (0,) * 32),
    ("single_expert_one_row", (1,) + (0,) * 31),
    ("boundary_group_widths", (127, 128, 129, 1) + (0,) * 28),
    ("deterministic_ramp", tuple(range(32))),
    ("skewed_single_expert_over_grid", (600,) + (0,) * 31),
    ("dense_tail_over_grid", (20,) * 32),
)

PROVIDER_ENV = {
    "SGLANG_GLM52_OPT": "1",
    "SGLANG_GLM52_OPT_PROFILE": "hotspot_candidates",
    "SGLANG_GLM52_OPT_OPS": "moe_swiglu_quant",
    "SGLANG_GLM52_OPT_M_BUCKETS": "moe_act_quant:16|32",
    "SGLANG_GLM52_HOTSPOT_MODULE": str(PROVIDER_PATH),
    "SGLANG_GLM52_OPT_HIT_FILE": "",
}

FROZEN_ACT_ENV = {
    "SGLANG_MASKED_GEMM_FAST_ACT": "0",
    "SGLANG_OPT_USE_JIT_EP_ACTIVATION": "1",
    "SGLANG_DEEPGEMM_PDL": "1",
}


def _set_opt(enabled: bool) -> None:
    os.environ["SGLANG_GLM52_OPT"] = "1" if enabled else "0"


def _set_graph_only(enabled: bool) -> None:
    os.environ[GRAPH_ONLY_ENV] = "1" if enabled else "0"


def _gpu_uuid(torch) -> str:
    env = os.environ.get("GLM52_PHYSICAL_GPU_UUID", "").strip()
    if env:
        return env
    try:
        return str(torch.cuda.get_device_properties(0).uuid)
    except Exception:
        return "unknown"


def _git_head(path: Path) -> str:
    try:
        return subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def _kernel_nodes(inspected: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "kernel": node.get("kernel"),
            "grid": node.get("grid"),
            "block": node.get("block"),
            "shared_memory_bytes": node.get("shared_memory_bytes"),
        }
        for node in inspected["nodes"]
        if "KERNEL" in str(node.get("type", ""))
    ]


def _capture(torch, device, fn) -> dict[str, Any]:
    from serving_native.contract_v2 import inspect_cuda_graph

    stream = torch.cuda.Stream(device=device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    current.wait_stream(stream)

    graph = torch.cuda.CUDAGraph(keep_graph=True)
    out_holder: list[Any] = []
    with torch.cuda.stream(stream):
        with torch.cuda.graph(graph, stream=stream):
            out_holder.append(fn())
    stream.synchronize()
    current.wait_stream(stream)
    inspected = inspect_cuda_graph(int(graph.raw_cuda_graph()))
    inspected["graph"] = graph
    inspected["out"] = out_holder[0]
    return inspected


def _round_robin(pool):
    state = {"index": 0}
    graphs = [item["graph"] for item in pool]

    def replay() -> None:
        graphs[state["index"] % len(graphs)].replay()
        state["index"] += 1

    return replay


def _worst(series: list[dict[str, Any]]) -> float:
    return min(
        item["performance_estimates"][field]
        for item in series
        for field in (
            "pooled_speedup",
            "order_balanced_speedup",
            "ab_median_speedup",
            "ba_median_speedup",
        )
    )


def _best(series: list[dict[str, Any]]) -> float:
    return max(
        item["performance_estimates"][field]
        for item in series
        for field in (
            "pooled_speedup",
            "order_balanced_speedup",
            "ab_median_speedup",
            "ba_median_speedup",
        )
    )


class _Hits:
    """Snapshot/delta of the dispatch hit counters around one call."""

    def __init__(self, dispatch) -> None:
        self.dispatch = dispatch

    def snapshot(self) -> dict[str, int]:
        return dict(self.dispatch._HIT_COUNTS)

    def delta(self, before: dict[str, int]) -> int:
        after = self.dispatch._HIT_COUNTS
        return sum(after.values()) - sum(before.values())


def run(args: argparse.Namespace) -> dict[str, Any]:
    for name, value in FROZEN_ACT_ENV.items():
        os.environ[name] = value
    os.environ.setdefault("SGLANG_JIT_DEEPGEMM_PRECOMPILE", "0")
    os.environ.update(PROVIDER_ENV)

    from serving_native.runner import Runtime
    from serving_native.workloads import get_workload

    workload = get_workload(REGION_WORKLOADS[args.expected_m])
    runtime = Runtime(workload)
    torch = runtime.torch
    device = runtime.device
    decode_m = workload.params["decode_m"]

    from sglang.srt.layers.deep_gemm_wrapper import compile_utils

    compile_utils._ENABLE_JIT_DEEPGEMM_PRECOMPILE = False

    from sglang.srt.layers.glm52_opt import dispatch, hotspot_provider
    from sglang.srt.layers.glm52_opt.context import op_context, set_forward_mode
    from sglang.srt.layers.deep_gemm_wrapper.entrypoint import (
        grouped_gemm_nt_f8f8bf16_masked,
    )
    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        _varlen_deep_gemm_silu_mul_quant,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    dispatch._HIT_COUNTS.clear()
    dispatch._MISS_COUNTS.clear()
    hotspot_provider._reset_hotspot_provider_for_tests()
    set_forward_mode(ForwardMode.DECODE, decode_m)
    _set_opt(True)
    if not hotspot_provider.initialize_hotspot_provider(gpu_id=0):
        raise RuntimeError("SGLang API-v1 provider was not selected")
    provider_state = hotspot_provider.provider_state()
    provider_module = sys.modules.get(provider_state.get("module_name", ""))
    if provider_state.get("ready") is not True or provider_module is None:
        raise RuntimeError("SGLang provider registration did not close")
    if provider_state.get("selected_ops") != [OP]:
        raise RuntimeError(
            f"provider registered {provider_state.get('selected_ops')}, not [{OP!r}]"
        )

    inputs = runtime._build_moe_compute_region()
    masked_m = inputs["masked_m"]
    expected_m = inputs["expected_m"]
    group_size = inputs["group_size"]
    topk = inputs["topk"]
    experts, slab, _ = inputs["activation_fp8"].shape
    gate_up = inputs["w13_weight_fp8"].shape[1]

    gateup = torch.empty(
        (experts, slab, gate_up), device=device, dtype=torch.bfloat16
    )

    def w13() -> None:
        with op_context("moe_gate_proj"):
            grouped_gemm_nt_f8f8bf16_masked(
                (inputs["activation_fp8"], inputs["activation_scale"]),
                (inputs["w13_weight_fp8"], inputs["w13_weight_scale"]),
                gateup,
                masked_m,
                expected_m,
            )

    def act(mask=None):
        return _varlen_deep_gemm_silu_mul_quant(
            gateup,
            masked_m if mask is None else mask,
            group_size=group_size,
            topk=topk,
        )

    def w2(down_input, down_scale) -> None:
        with op_context("moe_down_proj"):
            result = grouped_gemm_nt_f8f8bf16_masked(
                (down_input, down_scale),
                (inputs["w2_weight_fp8"], inputs["w2_weight_scale"]),
                inputs["out"],
                masked_m,
                expected_m,
            )
        if result is not None:
            raise RuntimeError("stock W2 must return None")

    def region() -> None:
        w13()
        down_input, down_scale = act()
        w2(down_input, down_scale)

    hits = _Hits(dispatch)
    evidence: dict[str, Any] = {
        "contract": "glm52-moe-swiglu-quant-graph-only-gpu-v1",
        "candidate_symbol": CANDIDATE_SYMBOL,
        "candidate_symbol_prefix": SYMBOL_PREFIX,
        "op": OP,
        "graph_only_env": GRAPH_ONLY_ENV,
        "region_workload": workload.name,
        "decode_m": decode_m,
        "expected_m": expected_m,
        "graph_win_floor": GRAPH_WIN_FLOOR,
        "graph_capture_policy": "balanced_R-C_then_C-R_round_robin",
        "provider_state": provider_state,
    }

    # Populate gateup once so every later arm reads identical producer output.
    w13()
    torch.cuda.synchronize()

    # ---- A / B: eager dispatch behaviour ------------------------------------
    _set_graph_only(True)
    before = hits.snapshot()
    stock_out, stock_scale = act()
    torch.cuda.synchronize()
    lane_a_hits = hits.delta(before)

    _set_graph_only(False)
    before = hits.snapshot()
    eager_out, eager_scale = act()
    torch.cuda.synchronize()
    lane_b_hits = hits.delta(before)
    _set_graph_only(True)

    evidence["lane_a_eager_graph_only_declines"] = {
        "hit_delta": lane_a_hits,
        "passed": lane_a_hits == 0,
    }
    evidence["lane_b_eager_diagnostic_selects"] = {
        "hit_delta": lane_b_hits,
        "passed": lane_b_hits == 1,
    }

    # ---- D: bit-exactness ----------------------------------------------------
    # The production helper allocates its outputs with torch.empty, so rows
    # outside the mask are uninitialized and comparing whole tensors would
    # compare garbage. Two complementary checks are used instead:
    #   D1 -- production-helper path, live rows only, which validates the real
    #         call site including its allocation and returned views;
    #   D2 -- both arms writing into *identically poisoned* buffers so the whole
    #         tensor, live and inactive alike, must match byte for byte.
    from sglang.jit_kernel.dsv4 import silu_and_mul_masked_post_quant

    packed_groups = HIDDEN_PACKED_GROUPS
    hidden = inputs["w2_weight_fp8"].shape[2]

    def _live_rows_match(reference, candidate, counts) -> tuple[bool, bool]:
        ref_out, ref_scale = reference
        cand_out, cand_scale = candidate
        fp8_equal = True
        scale_equal = True
        for expert, count in enumerate(counts):
            if count <= 0:
                continue
            rows = min(int(count), slab)
            fp8_equal = fp8_equal and bool(
                torch.equal(
                    ref_out[expert, :rows].view(torch.uint8),
                    cand_out[expert, :rows].view(torch.uint8),
                )
            )
            scale_equal = scale_equal and bool(
                torch.equal(ref_scale[expert, :rows], cand_scale[expert, :rows])
            )
        return fp8_equal, scale_equal

    def _poisoned_pair():
        out = torch.full(
            (experts, slab, hidden), 0x5A, device=device, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        scale = torch.full(
            (experts, packed_groups, slab),
            0x6B6B6B6B,
            device=device,
            dtype=torch.int32,
        )
        return out, scale

    def _stock_into(out, scale, mask) -> None:
        silu_and_mul_masked_post_quant(
            gateup,
            out,
            scale,
            group_size,
            mask,
            scale_ue8m0=True,
            topk=topk,
            transposed=True,
            swiglu_limit=None,
            swizzle=False,
        )

    def _candidate_into(out, scale, mask) -> None:
        selected = dispatch.try_dispatch_moe_act_quant(
            gateup,
            out,
            scale,
            group_size=group_size,
            masked_m=mask,
            topk=topk,
            num_real_tokens=None,
            swiglu_limit=None,
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
            swizzle=False,
            packed_ue8m0=True,
        )
        if not selected:
            raise RuntimeError(
                "candidate dispatch declined; stock fallback is forbidden in "
                "the selected-candidate arm"
            )

    correctness: list[dict[str, Any]] = []
    frozen_counts = inputs["masked_counts"]
    fp8_ok, scale_ok = _live_rows_match(
        (stock_out, stock_scale), (eager_out, eager_scale), frozen_counts
    )
    correctness.append(
        {
            "case": "frozen_decode_mask",
            "check": "production_helper_live_rows",
            "fp8_bytes_identical": fp8_ok,
            "packed_scale_words_identical": scale_ok,
            "passed": fp8_ok and scale_ok,
        }
    )

    _set_graph_only(False)
    for label, counts in (("frozen_decode_mask", frozen_counts), *ADVERSARIAL_MASKS):
        mask = torch.tensor(counts, device=device, dtype=torch.int32)
        ref_out, ref_scale = _poisoned_pair()
        cand_out, cand_scale = _poisoned_pair()
        _set_opt(False)
        _stock_into(ref_out, ref_scale, mask)
        torch.cuda.synchronize()
        _set_opt(True)
        before = hits.snapshot()
        _candidate_into(cand_out, cand_scale, mask)
        torch.cuda.synchronize()
        selected = hits.delta(before) == 1
        fp8_equal = bool(
            torch.equal(ref_out.view(torch.uint8), cand_out.view(torch.uint8))
        )
        scale_equal = bool(torch.equal(ref_scale, cand_scale))
        # An untouched expert must still hold the poison in both arms; that is
        # what proves neither arm zero-fills or over-writes the slab.
        untouched = [e for e, c in enumerate(counts) if c == 0]
        poison_kept = True
        if untouched:
            probe = untouched[0]
            poison_kept = bool(
                (ref_out[probe].view(torch.uint8) == 0x5A).all().item()
                and (cand_out[probe].view(torch.uint8) == 0x5A).all().item()
            )
        correctness.append(
            {
                "case": label,
                "check": "poisoned_buffers_full_tensor",
                "live_rows": int(sum(counts)),
                "candidate_selected": selected,
                "fp8_bytes_identical": fp8_equal,
                "packed_scale_words_identical": scale_equal,
                "inactive_poison_preserved": poison_kept,
                "passed": fp8_equal and scale_equal and selected and poison_kept,
            }
        )
        del ref_out, ref_scale, cand_out, cand_scale
    _set_graph_only(True)
    _set_opt(True)
    torch.cuda.empty_cache()
    evidence["lane_d_correctness"] = correctness
    evidence["lane_d_passed"] = all(item["passed"] for item in correctness)

    # ---- C / E / F / G / H: captures ----------------------------------------
    def stock_leaf():
        _set_opt(False)
        try:
            return act()
        finally:
            _set_opt(True)

    leaf_stock_captures = [
        _capture(torch, device, stock_leaf),
        _capture(torch, device, stock_leaf),
    ]
    leaf_candidate_captures = [
        _capture(torch, device, act),
        _capture(torch, device, act),
    ]

    stock_leaf_nodes = _kernel_nodes(leaf_stock_captures[0])
    candidate_leaf_nodes = _kernel_nodes(leaf_candidate_captures[0])
    evidence["lane_c_leaf_topology"] = {
        "stock_kernel_nodes": stock_leaf_nodes,
        "candidate_kernel_nodes": candidate_leaf_nodes,
        "stock_total_nodes": len(leaf_stock_captures[0]["nodes"]),
        "candidate_total_nodes": len(leaf_candidate_captures[0]["nodes"]),
        "passed": (
            len(stock_leaf_nodes) == 1
            and len(candidate_leaf_nodes) == 1
            and STOCK_KERNEL_MARKER in str(stock_leaf_nodes[0]["kernel"])
            and SYMBOL_PREFIX in str(candidate_leaf_nodes[0]["kernel"])
            and stock_leaf_nodes[0]["kernel"] != candidate_leaf_nodes[0]["kernel"]
            and len(leaf_stock_captures[0]["nodes"]) == 1
            and len(leaf_candidate_captures[0]["nodes"]) == 1
        ),
    }

    def stock_region():
        _set_opt(False)
        try:
            region()
        finally:
            _set_opt(True)

    region_captures = [
        _capture(torch, device, stock_region),
        _capture(torch, device, region),
        _capture(torch, device, region),
        _capture(torch, device, stock_region),
    ]
    if len({int(item["graph"].raw_cuda_graph()) for item in region_captures}) != 4:
        raise RuntimeError("balanced region capture plan reused a graph handle")
    stock_region_nodes = _kernel_nodes(region_captures[0])
    candidate_region_nodes = _kernel_nodes(region_captures[1])
    same_neighbours = [
        node["kernel"]
        for node in stock_region_nodes
        if STOCK_KERNEL_MARKER not in str(node["kernel"])
    ] == [
        node["kernel"]
        for node in candidate_region_nodes
        if SYMBOL_PREFIX not in str(node["kernel"])
    ]
    evidence["lane_e_region_topology"] = {
        "stock_kernel_nodes": stock_region_nodes,
        "candidate_kernel_nodes": candidate_region_nodes,
        "stock_total_nodes": len(region_captures[0]["nodes"]),
        "candidate_total_nodes": len(region_captures[1]["nodes"]),
        "same_ordered_non_target_kernels": same_neighbours,
        "passed": (
            len(stock_region_nodes) == 3
            and len(candidate_region_nodes) == 3
            and len(region_captures[0]["nodes"]) == 3
            and len(region_captures[1]["nodes"]) == 3
            and same_neighbours
            and SYMBOL_PREFIX in str(candidate_region_nodes[1]["kernel"])
            and STOCK_KERNEL_MARKER in str(stock_region_nodes[1]["kernel"])
        ),
    }

    def _series(reference_pool, candidate_pool) -> list[dict[str, Any]]:
        return [
            _time_alternating_series(
                torch,
                _round_robin(reference_pool),
                _round_robin(candidate_pool),
                series_index=index,
                warmup=args.warmup,
                pairs=args.pairs,
            )
            for index in range(args.series)
        ]

    leaf_series = _series(leaf_stock_captures, leaf_candidate_captures)
    region_series = _series(
        (region_captures[0], region_captures[3]),
        (region_captures[1], region_captures[2]),
    )
    identity_series = _series((region_captures[0],), (region_captures[3],))

    evidence["lane_f_graph_leaf"] = {
        "series": leaf_series,
        "worst_estimator": _worst(leaf_series),
        "best_estimator": _best(leaf_series),
        "passed": _worst(leaf_series) >= GRAPH_WIN_FLOOR,
    }
    evidence["lane_g_graph_region"] = {
        "series": region_series,
        "worst_estimator": _worst(region_series),
        "best_estimator": _best(region_series),
        "passed": _worst(region_series) >= GRAPH_WIN_FLOOR,
    }
    evidence["lane_h_region_identity_control"] = {
        "series": identity_series,
        "worst_estimator": _worst(identity_series),
        "best_estimator": _best(identity_series),
        "centered": (
            abs(_worst(identity_series) - 1.0) <= IDENTITY_LANE_TOLERANCE
            and abs(_best(identity_series) - 1.0) <= IDENTITY_LANE_TOLERANCE
        ),
        "informational_only": True,
    }

    evidence["runtime_contract"] = provider_module.runtime_evidence()
    evidence["dispatch_hits"] = dict(dispatch._HIT_COUNTS)
    evidence["dispatch_misses"] = dict(dispatch._MISS_COUNTS)
    gates = {
        "lane_a": evidence["lane_a_eager_graph_only_declines"]["passed"],
        "lane_b": evidence["lane_b_eager_diagnostic_selects"]["passed"],
        "lane_c": evidence["lane_c_leaf_topology"]["passed"],
        "lane_d": evidence["lane_d_passed"],
        "lane_e": evidence["lane_e_region_topology"]["passed"],
        "lane_f": evidence["lane_f_graph_leaf"]["passed"],
        "lane_g": evidence["lane_g_graph_region"]["passed"],
    }
    evidence["gates"] = gates
    evidence["all_gates_passed"] = all(gates.values())
    evidence["provenance"] = {
        "gpu_uuid": _gpu_uuid(torch),
        "physical_gpu": os.environ.get("GLM52_PHYSICAL_GPU"),
        "device_name": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "kernel_harness_head": _git_head(HERE.parent),
        "sglang_root": os.environ.get("SGLANG_ROOT"),
        "sglang_head": _git_head(Path(os.environ.get("SGLANG_ROOT", HERE.parent))),
        "provider_path": str(PROVIDER_PATH),
        "series": args.series,
        "pairs": args.pairs,
        "warmup": args.warmup,
    }
    set_forward_mode(None)
    return evidence


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expected-m", type=int, choices=sorted(REGION_WORKLOADS), required=True
    )
    parser.add_argument("--series", type=int, default=3)
    parser.add_argument("--pairs", type=int, default=40)
    parser.add_argument("--warmup", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    document = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")

    for lane, passed in document["gates"].items():
        print(f"{lane:8s} {'pass' if passed else 'FAIL'}")
    leaf = document["lane_f_graph_leaf"]
    region = document["lane_g_graph_region"]
    identity = document["lane_h_region_identity_control"]
    print(f"leaf   worst {leaf['worst_estimator']:.6f}x best {leaf['best_estimator']:.6f}x")
    print(
        f"region worst {region['worst_estimator']:.6f}x "
        f"best {region['best_estimator']:.6f}x"
    )
    print(
        f"ident  [{identity['worst_estimator']:.6f}, "
        f"{identity['best_estimator']:.6f}] centered={identity['centered']}"
    )
    print(f"all gates passed: {document['all_gates_passed']}")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
