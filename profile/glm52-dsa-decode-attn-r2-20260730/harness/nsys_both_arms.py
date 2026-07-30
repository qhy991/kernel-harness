#!/usr/bin/env python3
"""Per-kernel durations for BOTH arms in ONE process, sharing one workspace set.

The characterization lease traced each arm in its own nsys process, so each arm
allocated its own o_accum.  That reintroduces exactly the placement term the
paired gate cancels, and it is the leading suspect for why nsys read the M32
main kernel 6.5% faster while the paired gate -- twice, with a +-0.08% null --
read the M32 chain at 1.003.

This probe removes the difference: one process, one shared workspace set (the
provider now hands every arm the same buffers), both arms' graphs captured and
replayed, and nsys attributes kernels by symbol because the two arms' main
kernels have different prefixed names.  Whatever it reports about the M32 main
kernel is then directly comparable with the gate.

Run under: nsys profile --trace=cuda --cuda-graph-trace=node
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
SGLANG_ROOT = Path(
    "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-decode-attn/sglang"
).resolve()
PROVIDER = (
    REPO_ROOT / "serving_native/candidates/flashmla_stack_decode_provider.py"
).resolve()
if Path(os.environ.get("SGLANG_ROOT", "")).resolve() != SGLANG_ROOT:
    raise RuntimeError(f"SGLANG_ROOT must be {SGLANG_ROOT}")
if "GLM52_PHYSICAL_GPU" not in os.environ:
    raise RuntimeError("CUDA work must run through with_hotspot_gpu.sh")

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(SGLANG_ROOT / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import workload as wl  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--m", type=int, choices=(16, 32), required=True)
    ap.add_argument("--a-variant", required=True)
    ap.add_argument("--b-variant", required=True)
    ap.add_argument("--replays", type=int, default=20)
    ap.add_argument(
        "--mode",
        choices=("alternating", "gate_blocks"),
        default="alternating",
        help=(
            "alternating: one replay per arm, interleaved (isolated latency). "
            "gate_blocks: K back-to-back replays per arm inside one CUDA-event "
            "pair, exactly the paired gate's timing protocol, so the "
            "event-derived per-call time and the nsys chain walls describe the "
            "SAME replays."
        ),
    )
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()

    import torch

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    inputs = wl.build_inputs(args.m, device, torch)
    wl.assert_promotional_bucket(args.m, inputs)

    os.environ.update(
        {
            "SGLANG_GLM52_OPT": "1",
            "SGLANG_GLM52_OPT_PROFILE": "hotspot_candidates",
            "SGLANG_GLM52_OPT_OPS": "flashmla_sparse_decode",
            "SGLANG_GLM52_OPT_M_BUCKETS": "dsa_decode_attn:16|32",
            "SGLANG_GLM52_HOTSPOT_MODULE": str(PROVIDER),
        }
    )
    from sglang.srt.layers.glm52_opt import config, hotspot_provider
    from sglang.srt.layers.glm52_opt.context import set_forward_mode
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    set_forward_mode(ForwardMode.DECODE, args.m)
    callback_kwargs = {
        "q": inputs["q"],
        "k_cache": inputs["kv_cache"],
        "cache_seqlens": inputs["cache_seqlens"],
        "head_dim_v": inputs["head_dim_v"],
        "tile_scheduler_metadata": inputs["tile_scheduler_metadata"],
        "num_splits": inputs["num_splits"],
        "softmax_scale": inputs["softmax_scale"],
        "indices": inputs["indices"],
        "block_table": inputs["block_table"],
        "is_fp8_kvcache": True,
    }
    kept: list[object] = []

    def activate(variant: str):
        main_v, combine_v = variant.split("__", 1)
        os.environ["GLM52_FLASHMLA_MAIN_VARIANT"] = main_v
        os.environ["GLM52_FLASHMLA_COMBINE_VARIANT"] = combine_v
        config.load_manifest.cache_clear()
        hotspot_provider._reset_hotspot_provider_for_tests()
        hotspot_provider.initialize_hotspot_provider(gpu_id=0)
        module = sys.modules[hotspot_provider.provider_state()["module_name"]]
        if module.PROVIDER_INFO["variant"] != variant:
            raise AssertionError(
                f"provider reports {module.PROVIDER_INFO['variant']!r}, "
                f"expected {variant!r}"
            )
        kept.append(module)
        return module

    def leaf():
        return hotspot_provider.run_flashmla_sparse_decode(**callback_kwargs)

    graphs = {}
    pointers = {}
    for variant in (args.a_variant, args.b_variant):
        module = activate(variant)
        pointers[variant] = {
            k: v for k, v in module.candidate_evidence()[
                "workspace_pointers"
            ][str(args.m)].items()
        }
        for _ in range(10):
            leaf()
        torch.cuda.synchronize(device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = leaf()
        torch.cuda.synchronize(device)
        graphs[variant] = (graph, captured)

    event_us: dict[str, list[float]] = {args.a_variant: [], args.b_variant: []}
    if args.mode == "alternating":
        # Isolated latency: one replay per arm, interleaved.
        for _ in range(args.replays):
            for variant in (args.a_variant, args.b_variant):
                graphs[variant][0].replay()
    else:
        # The paired gate's protocol: K back-to-back replays per observation,
        # timed by one CUDA-event pair, arms alternating per observation.
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        for _ in range(args.replays):
            for variant in (args.a_variant, args.b_variant):
                start.record()
                for _ in range(args.k):
                    graphs[variant][0].replay()
                end.record()
                end.synchronize()
                event_us[variant].append(
                    float(start.elapsed_time(end) * 1000.0 / args.k)
                )
    torch.cuda.synchronize(device)

    evidence = {
        "schema_version": 1,
        "stage": "nsys_both_arms_one_process_shared_workspaces",
        "m": args.m,
        "a": args.a_variant,
        "b": args.b_variant,
        "replays_per_arm": args.replays,
        "workspace_pointers": pointers,
        "mode": args.mode,
        "k_replays_per_observation": args.k if args.mode == "gate_blocks" else 1,
        "event_us_median": {
            v: (sorted(x)[len(x) // 2] if x else None)
            for v, x in event_us.items()
        },
        "workspaces_are_shared_between_arms": (
            pointers[args.a_variant] == pointers[args.b_variant]
        ),
        "gpu_uuid": os.environ["GLM52_PHYSICAL_GPU_UUID"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    print(json.dumps(evidence, indent=2, sort_keys=True))
    set_forward_mode(None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
