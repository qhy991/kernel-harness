"""GPU dispatch contract for the GLM-5.2 dsa_prefill_attn hotspot hook.

Proves the SGLang API-v1 integration behaves as designed before any performance
claim is attached to it:

  A  eager EXTEND at a promoted M declines with zero provider launches
  B  captured EXTEND at a promoted M selects and launches exactly once
  C  an unmeasured bucket (M512) declines in both modes
  D  DECODE mode never reaches the prefill provider
  E  the captured candidate output is bitwise equal to captured stock

Run under the shared GPU wrapper; it needs one B200 and one process.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

SGLANG_ROOT = Path(
    os.environ.get(
        "GLM52_DSA_PREFILL_SGLANG_ROOT",
        "/home/qinhaiyan/glm52-hotspot-goal-runs/worktrees/dsa-prefill-attn/sglang",
    )
)

PROVIDER = HERE / "candidates" / "dsa_prefill_attn_provider.py"


def _env() -> None:
    os.environ["SGLANG_GLM52_OPT"] = "1"
    os.environ["SGLANG_GLM52_OPT_PROFILE"] = "hotspot_candidates"
    os.environ["SGLANG_GLM52_OPT_OPS"] = "dsa_prefill_attn"
    os.environ["SGLANG_GLM52_OPT_M_BUCKETS"] = "dsa_prefill_attn:1024|2048|4096"
    os.environ["SGLANG_GLM52_HOTSPOT_MODULE"] = str(PROVIDER)
    os.environ.setdefault("SGLANG_GLM52_DSA_PREFILL_GRAPH_ONLY", "1")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m-values", type=int, nargs="+", default=[1024, 2048, 4096])
    parser.add_argument("--output", default="")
    args = parser.parse_args()

    _env()
    sys.path.insert(0, str(SGLANG_ROOT / "python"))

    import torch

    from sglang.srt.layers.glm52_opt import hotspot_provider
    from sglang.srt.layers.glm52_opt.context import set_forward_mode
    from sglang.srt.layers.glm52_opt.dispatch import (
        try_dispatch_flashmla_sparse_prefill,
    )
    from sglang.srt.model_executor.forward_batch_info import ForwardMode

    from serving_native.dsa_prefill_attn_gpu_contract import (
        HEAD_DIM_V,
        NUM_HEADS,
        SOFTMAX_SCALE,
        _build_inputs,
        _stock_leaf_prebuilt_q,
    )

    assert hotspot_provider.initialize_hotspot_provider(), "provider init failed"
    # SGLang loads an absolute provider path under a synthesized module name, so
    # locate it by the attribute it must expose rather than by filename.
    provider_module = next(
        module
        for module in list(sys.modules.values())
        if module is not None
        and getattr(module, "INFINI_KERNEL_API_VERSION", None) == 1
        and hasattr(module, "flashmla_sparse_prefill")
        and hasattr(module, "_EXTENSION")
    )
    extension = provider_module._EXTENSION

    device = torch.device("cuda:0")
    evidence: dict[str, Any] = {
        "contract": "glm52-dsa-prefill-attn-dispatch-gpu-v1",
        "gpu_uuid": os.environ.get("GLM52_PHYSICAL_GPU_UUID", ""),
        "provider": str(PROVIDER),
        "lanes": {},
    }
    failures: list[str] = []

    def call(inp, q):
        return try_dispatch_flashmla_sparse_prefill(
            q=q,
            k_cache=inp["kv"],
            cache_seqlens=inp["cache_seqlens"],
            head_dim_v=HEAD_DIM_V,
            tile_scheduler_metadata=inp["tile_scheduler_metadata"],
            num_splits=inp["num_splits"],
            softmax_scale=SOFTMAX_SCALE,
            indices=inp["indices"],
            block_table=inp["block_table"],
            is_fp8_kvcache=True,
        )

    for m in [*args.m_values, 512]:
        inp = _build_inputs(torch, device, m, "random")
        q = (
            torch.cat((inp["q_nope"], inp["q_rope"]), dim=-1)
            .view(-1, 1, NUM_HEADS, HEAD_DIM_Q := 576)
            .contiguous()
        )
        promoted = m in args.m_values
        lane: dict[str, Any] = {"promoted": promoted}

        # A / C-eager: eager EXTEND must decline without launching.
        set_forward_mode(ForwardMode.EXTEND, m)
        extension.reset_launch_count()
        out = call(inp, q)
        lane["eager_selected"] = out is not None
        lane["eager_launches"] = int(extension.launch_count())
        if out is not None:
            failures.append(f"M{m}: graph-only policy selected in eager")
        if lane["eager_launches"] != 0:
            failures.append(f"M{m}: eager decline still launched the provider")

        # D: DECODE mode must never reach the prefill provider.
        set_forward_mode(ForwardMode.DECODE, m)
        extension.reset_launch_count()
        out = call(inp, q)
        if out is not None or int(extension.launch_count()) != 0:
            failures.append(f"M{m}: prefill provider reached from DECODE mode")
        lane["decode_mode_selected"] = out is not None

        # B / C-graph: capture and check selection.
        set_forward_mode(ForwardMode.EXTEND, m)
        # No warmup call here on purpose: under the graph_only spec an eager call
        # declines before reaching the provider, so buffers must already exist
        # from initialize(). Capturing straight away is what SGLang actually does.
        torch.cuda.synchronize()

        extension.reset_launch_count()
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        captured: dict[str, Any] = {}
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured["out"] = call(inp, q)
        torch.cuda.synchronize()
        lane["graph_selected"] = captured["out"] is not None
        lane["graph_launches"] = int(extension.launch_count())

        if promoted:
            if captured["out"] is None:
                failures.append(f"M{m}: promoted bucket did not select under capture")
            elif lane["graph_launches"] != 1:
                failures.append(
                    f"M{m}: expected exactly 1 captured launch, got {lane['graph_launches']}"
                )
            else:
                graph.replay()
                torch.cuda.synchronize()
                stock_out, _ = _stock_leaf_prebuilt_q(torch, inp, q)
                torch.cuda.synchronize()
                equal = bool(
                    torch.equal(
                        captured["out"].view(torch.int16), stock_out.view(torch.int16)
                    )
                )
                lane["graph_bitwise_equal_to_stock"] = equal
                if not equal:
                    failures.append(f"M{m}: captured output differs from stock")
        else:
            if captured["out"] is not None:
                failures.append(
                    f"M{m}: unmeasured bucket selected; it must fail closed to stock"
                )
        graph.reset()
        evidence["lanes"][f"M{m}"] = lane
        set_forward_mode(None, None)

    evidence["failures"] = failures
    evidence["verdict"] = "PASS" if not failures else "FAIL"
    text = json.dumps(evidence, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n")
    print(text)
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
