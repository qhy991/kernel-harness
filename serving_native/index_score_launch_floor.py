"""Is the decode index-score launch floor driven by shared memory?

The stock ``sm100_paged_mqa_logits`` FP8 decode instantiation allocates

    MQALogitsSharedStorage<false, 32, 128, 4, 256, 3, 5, 3, float>

which is 220672 B (215.5 KiB) of dynamic shared memory per CTA, out of the
227 KiB an SM can hand out.  The context sweep attributes ~3.7 us of the
~5.4 us (M16) leaf to a launch/prologue floor that survives when the pipeline
body streams almost nothing.

The only bounded, bit-exact way to move that floor from inside the compile spec
is to shrink the footprint -- ``kNumKVStages`` 5 -> 3 or 2 drops a 33 KB KV
stage each -- so this probe measures the floor's dependence on smem alone,
using the stock launch geometry and an otherwise empty kernel.

A flat curve is decisive negative evidence: no smem-reducing identity can repay
the pipeline depth it costs.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

# Stock FP8 decode shared-storage size, recomputed from the layout template:
#   smem_q       3 * 4*32*128            =  49152
#   smem_kv      5 * 256*128             = 163840   (32768 B per KV stage)
#   smem_sf_q    align(512) + 3*4        ->    512
#   smem_sf_kv   5 * 256 * 4             =   5120   (aligned to 512)
#   smem_weights 3 * align(512,128)      =   1536
#   22 barriers * 8 + tmem_ptr           =    180
#   struct alignment                     -> 220672
STOCK_SMEM_BYTES = 220672
KV_STAGE_BYTES = 256 * 128 + 256 * 4  # values + FP32 scales per KV stage
NUM_THREADS = 384


def _build(torch):
    from torch.utils.cpp_extension import load

    build_dir = Path(
        os.environ.get(
            "GLM52_TASK_BUILD_DIR",
            str(Path.home() / ".cache" / "glm52_index_score_build"),
        )
    ) / "launch_floor"
    build_dir.mkdir(parents=True, exist_ok=True)
    dg_include = (
        Path(__import__("deep_gemm").__file__).parent / "include"
    )
    return load(
        name="infini_kernel_glm52_index_score_launch_floor",
        sources=[str(HERE / "index_score_launch_floor.cu")],
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_100a,code=sm_100a",
            f"-I{dg_include}",
            "--expt-relaxed-constexpr",
        ],
        extra_ldflags=["-lcuda"],
        build_directory=str(build_dir),
        verbose=False,
    )


def _capture(torch, fn, k: int):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            for _ in range(k):
                fn()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(k):
            fn()
    torch.cuda.synchronize()

    def replay() -> None:
        graph.replay()

    replay._graph = graph
    return replay


def _timed_us(torch, replay, *, k: int, warmup: int, iters: int, repeats: int) -> float:
    for _ in range(warmup):
        replay()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            replay()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)) * 1e3 / iters / k)
    return statistics.median(samples)


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("launch-floor probe requires a leased CUDA device")
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    props = torch.cuda.get_device_properties(0)
    sm_count = props.multi_processor_count

    module = _build(torch)
    cap = module.max_dynamic_smem()
    scratch = torch.zeros(1 << 20, dtype=torch.uint8, device=device)

    smem_values = [v for v in args.smem if v <= cap]
    # Always include the exact stock footprint and the footprints reachable by
    # dropping whole KV pipeline stages.
    for stages_removed in (1, 2, 3):
        value = STOCK_SMEM_BYTES - stages_removed * KV_STAGE_BYTES
        if 0 < value <= cap:
            smem_values.append(value)
    smem_values = sorted(set(smem_values))

    rows = []
    for smem in smem_values:
        replay = _capture(
            torch, lambda: module.launch(0, scratch, smem, sm_count), args.k
        )
        per_call = _timed_us(
            torch, replay, k=args.k, warmup=20, iters=max(1, 400 // args.k), repeats=5
        )
        rows.append(
            {
                "smem_bytes": smem,
                "smem_kib": smem / 1024.0,
                "ctas_per_sm": max(1, cap // smem) if smem else None,
                "empty_launch_us": per_call,
                "kv_stages_equivalent": round(
                    (STOCK_SMEM_BYTES - smem) / KV_STAGE_BYTES, 2
                ),
            }
        )
        del replay
    ladder = []
    for level in range(5):
        replay = _capture(
            torch,
            lambda level=level: module.launch(
                level, scratch, STOCK_SMEM_BYTES, sm_count
            ),
            args.k,
        )
        per_call = _timed_us(
            torch, replay, k=args.k, warmup=20, iters=max(1, 400 // args.k),
            repeats=5,
        )
        ladder.append(
            {
                "level": level,
                "adds": [
                    "launch + CTA setup",
                    "cudaGridDependencySynchronize (PDL)",
                    "22 mbarrier inits + init fence",
                    "TMEM allocate/deallocate + __syncthreads",
                    "5 TMA descriptor prefetches",
                ][level],
                "per_call_us": per_call,
            }
        )
        del replay

    tmem_rows = []
    for cols in (32, 64, 128, 256, 512):
        replay = _capture(
            torch,
            lambda cols=cols: module.launch_tmem(cols, scratch, sm_count),
            args.k,
        )
        tmem_rows.append(
            {
                "tmem_cols": cols,
                "per_call_us": _timed_us(
                    torch, replay, k=args.k, warmup=20,
                    iters=max(1, 400 // args.k), repeats=5,
                ),
            }
        )
        del replay

    return {
        "contract": "glm52-index-score-launch-floor-v1",
        "prologue_ladder": ladder,
        "tmem_column_sweep": tmem_rows,
        "gpu": {
            "name": props.name,
            "uuid": os.environ.get("GLM52_PHYSICAL_GPU_UUID", "unknown"),
            "sm_count": sm_count,
            "max_dynamic_smem_bytes": cap,
        },
        "stock_smem_bytes": STOCK_SMEM_BYTES,
        "kv_stage_bytes": KV_STAGE_BYTES,
        "num_threads": NUM_THREADS,
        "k_per_graph": args.k,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smem",
        type=int,
        nargs="+",
        default=[0, 8192, 32768, 65536, 98304, 131072, 163840, 196608, 220672],
    )
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    evidence = run(args)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")

    print(f"empty kernel, grid={evidence['gpu']['sm_count']} x {NUM_THREADS} thr, PDL on")
    print("  smem_KiB   CTAs/SM   empty_launch_us   (KV stages dropped vs stock)")
    base = evidence["rows"][0]["empty_launch_us"]
    for row in evidence["rows"]:
        mark = "  <-- stock" if row["smem_bytes"] == STOCK_SMEM_BYTES else ""
        print(
            f"  {row['smem_kib']:8.1f}  {str(row['ctas_per_sm']):>7}"
            f"   {row['empty_launch_us']:15.3f}"
            f"   ({row['kv_stages_equivalent']:>5}) "
            f"delta_vs_0={row['empty_launch_us'] - base:+.3f}us{mark}"
        )
    print()
    print("== prologue attribution ladder (stock smem, stock geometry) ==")
    prev = None
    for row in evidence["prologue_ladder"]:
        delta = "" if prev is None else f"  (+{row['per_call_us'] - prev:.3f}us)"
        print(
            f"  L{row['level']}  {row['per_call_us']:7.3f}us{delta:>16}"
            f"   {row['adds']}"
        )
        prev = row["per_call_us"]
    print()
    print("== TMEM allocate/deallocate vs column count (level 3) ==")
    l2 = evidence["prologue_ladder"][2]["per_call_us"]
    for row in evidence["tmem_column_sweep"]:
        mark = "  <-- stock spec" if row["tmem_cols"] == 512 else ""
        print(
            f"  cols={row['tmem_cols']:>4}  {row['per_call_us']:7.3f}us"
            f"   tmem_cost={row['per_call_us'] - l2:+.3f}us{mark}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
