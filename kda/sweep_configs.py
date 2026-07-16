"""Phase-2 config sweep for the masked FP8 grouped-GEMM kernel.

Reuses the SHIPPED kernel (`_masked_grouped_gemm_kernel`) from solution.py with
varying launch params (BLOCK_M, BLOCK_N, num_warps, num_stages), checks correctness
against the shipped dev oracle (`_dequant_matmul_reference`), and times each config
with a cold-L2 flush to rank candidates. This is a *ranking* tool only — promotion
requires the authoritative `evaluate.py --repeat 3` on the chosen config.

Run: CUDA_VISIBLE_DEVICES=3 <venv-python> kda/sweep_configs.py
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch
import triton

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "testbench"))
from harness.inputs import resolve_axes  # noqa: E402

TASK = ROOT / "testbench/tasks/glm52/moe_gate_proj_prefill"

# Import the shipped solution module (kernel + oracle) by file path.
spec = importlib.util.spec_from_file_location("_sol", TASK / "solution.py")
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)

KERNEL = sol._masked_grouped_gemm_kernel
ORACLE = sol._dequant_matmul_reference
SCALE_BLOCK_K = sol._SCALE_BLOCK_K
ROW_BLOCK = sol._ROW_BLOCK

defn = json.loads((TASK / "definition.json").read_text())
ns = {"__name__": "<ref>", "__file__": "reference.py"}
exec(compile(defn["reference"], "<ref>", "exec"), ns)
get_inputs = ns["get_inputs"]
DEV = torch.device("cuda")

# L2 flush scratch (B200 L2 ~ tens of MB; 256 MB eviction is ample).
_FLUSH = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.float32, device=DEV)


def launch(inp, out, BLOCK_M, BLOCK_N, num_warps, num_stages):
    a_fp8, a_s, b_fp8, b_s = inp["a_fp8"], inp["a_s"], inp["b_fp8"], inp["b_s"]
    masked_m = inp["masked_m"].to(torch.int32)
    num_experts, padded_rows, n_cols = out.shape
    k_cols = a_fp8.shape[-1]
    grid = (num_experts, triton.cdiv(padded_rows, BLOCK_M), triton.cdiv(n_cols, BLOCK_N))
    KERNEL[grid](
        a_fp8, b_fp8, out, a_s, b_s, masked_m,
        padded_rows, n_cols, k_cols,
        a_fp8.stride(0), a_fp8.stride(1), a_fp8.stride(2),
        b_fp8.stride(0), b_fp8.stride(1), b_fp8.stride(2),
        out.stride(0), out.stride(1), out.stride(2),
        a_s.stride(0), a_s.stride(1), a_s.stride(2),
        b_s.stride(0), b_s.stride(1), b_s.stride(2),
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=SCALE_BLOCK_K, ROW_ROUND=ROW_BLOCK,
        num_warps=num_warps, num_stages=num_stages,
    )


def time_us(inp, out_template, cfg, reps=50, warmup=10):
    # correctness vs oracle
    out0 = out_template.clone()
    try:
        launch(inp, out0, *cfg)
    except Exception as e:  # noqa: BLE001
        return None, None, f"LAUNCH_FAIL: {type(e).__name__}: {str(e)[:120]}"
    torch.cuda.synchronize()
    oracle = ORACLE(inp["a_fp8"], inp["a_s"], inp["b_fp8"], inp["b_s"],
                    out_template.clone(), inp["masked_m"])
    max_abs = (out0.float() - oracle.float()).abs().max().item()

    for _ in range(warmup):
        o = out_template.clone()
        launch(inp, o, *cfg)
    torch.cuda.synchronize()

    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        o = out_template.clone()
        _FLUSH.zero_()  # evict L2 -> cold like evaluate.py
        start.record()
        launch(inp, o, *cfg)
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000.0)  # ms -> us
    times.sort()
    return times[len(times) // 2], max_abs, "ok"


def main():
    Ms = [1024, 2048, 4096]
    inputs = {}
    for M in Ms:
        d = get_inputs(dict(resolve_axes(defn, {"M": M})), DEV)
        inputs[M] = d

    # Shipped config as the reference row.
    shipped = (64, 128, 4, 4)

    # D1 (pipeline/warp) + D2 (accumulator-shrink tiles). BLOCK_K fixed at 128.
    configs = []
    for bn in (128, 64):
        for bm in (128, 64, 32):
            for nw in (4, 8):
                for ns in (4, 3, 2):
                    configs.append((bm, bn, nw, ns))
    # Deep-pipeline extension: num_stages 5..8 on the BLOCK_N=128 tiles where a
    # deeper software pipeline is plausible. This documents the ns>=5 cliff (smem
    # per block exceeds the 2-block budget, dropping to 1 block/SM), so the
    # "ns=4 is the knee" claim is reproducible from committed data.
    for (bm, bn, nw) in ((64, 128, 4), (64, 128, 8), (32, 128, 4), (128, 128, 4)):
        for ns in (5, 6, 7, 8):
            configs.append((bm, bn, nw, ns))
    # dedup, keep shipped first
    seen = set()
    ordered = [shipped]
    seen.add(shipped)
    for c in configs:
        if c not in seen:
            seen.add(c)
            ordered.append(c)

    print(f"{'BLOCK_M':>7} {'BLOCK_N':>7} {'nw':>3} {'ns':>3} | "
          f"{'M1024_us':>9} {'M2048_us':>9} {'M4096_us':>9} | {'maxabs':>8} status")
    results = {}
    for cfg in ordered:
        row = {}
        maxabs_all = 0.0
        status = "ok"
        cells = []
        for M in Ms:
            us, ma, st = time_us(inputs[M], inputs[M]["out"], cfg)
            if us is None:
                status = st
                cells.append("   FAIL")
                row[M] = None
            else:
                cells.append(f"{us:9.2f}")
                row[M] = us
                maxabs_all = max(maxabs_all, ma)
        bm, bn, nw, ns = cfg
        tag = "  <-- shipped" if cfg == shipped else ""
        print(f"{bm:>7} {bn:>7} {nw:>3} {ns:>3} | {cells[0]} {cells[1]} {cells[2]} | "
              f"{maxabs_all:8.5f} {status}{tag}")
        results[cfg] = {"us": row, "max_abs": maxabs_all, "status": status}

    # Save raw results
    outp = ROOT / "kda/sweep_results.json"
    outp.write_text(json.dumps({str(k): v for k, v in results.items()}, indent=2))
    print(f"\nSaved -> {outp}")

    # Correctness-gated ranking by a proxy geomean of per-shape ratios vs shipped.
    ship = results[shipped]["us"]
    print("\n=== correctness-passing configs ranked by proxy geomean speedup vs shipped ===")
    ranked = []
    for cfg, r in results.items():
        if r["status"] != "ok" or r["max_abs"] > 0.02:
            continue
        us = r["us"]
        if any(us[M] is None for M in Ms):
            continue
        ratios = [ship[M] / us[M] for M in Ms]
        gm = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
        ranked.append((gm, cfg, ratios))
    ranked.sort(reverse=True)
    for gm, cfg, ratios in ranked[:15]:
        bm, bn, nw, ns = cfg
        print(f"  gm={gm:5.3f}  bm={bm:<3} bn={bn:<3} nw={nw} ns={ns}  "
              f"per-shape vs shipped: "
              f"M1024={ratios[0]:.3f} M2048={ratios[1]:.3f} M4096={ratios[2]:.3f}")


if __name__ == "__main__":
    main()
