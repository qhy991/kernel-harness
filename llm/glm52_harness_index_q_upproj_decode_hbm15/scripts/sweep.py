"""In-process tuning sweep for the fused split-K candidate.

Uses the *same* timing primitive as the official gate (testbench/harness/timing.py
time_runnable: CUPTI cold-L2 device-kernel median, inputs cloned per iteration),
so the microseconds here track the gate. Ranks configs by worst-shape HBM %.

    python scripts/sweep.py "128:4:8:3" "128:8:8:3" ...     # BLOCK_N:SPLIT_K:warps:stages
    python scripts/sweep.py --stage1                        # a preset grid
"""
from __future__ import annotations

import importlib.util
import itertools
import statistics
import sys
from pathlib import Path

import torch

HARNESS = Path("/home/qinhaiyan/Kernel-Harness/testbench/harness")
CAND_DIR = Path(__file__).resolve().parent.parent / "candidate"

HBM_PEAK = 8.0e12
CEIL = {16: 7.129600000, 32: 7.266986667}   # strict 15% latency ceilings (us)


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ops = _load("_sw_glm52_ops", HARNESS / "glm52_ops.py")
tb_timing = _load("_sw_timing", HARNESS / "timing.py")
sys.path.insert(0, str(CAND_DIR))
import candidate as C  # noqa: E402


def clone_inputs(d):
    return {k: (v.clone() if torch.is_tensor(v) else v) for k, v in d.items()}


def calc_diff(a, b):
    a = a.double(); b = b.double()
    return (((a - b) ** 2).sum() / ((a ** 2).sum() + (b ** 2).sum())).item()


def bench(inputs, M, device, repeat=8, warmup=3, rep=30):
    setup = lambda: clone_inputs(inputs)  # noqa: E731
    samples = [tb_timing.time_runnable(C.run, setup=setup, warmup=warmup,
                                       rep=rep, device=device) for _ in range(repeat)]
    med = statistics.median(samples)      # ms
    lo, hi = min(samples), max(samples)
    us = med * 1e3
    byts = ops.cost("index_q_upproj", "decode", M)[1]
    hbm = byts / (med * 1e-3) / HBM_PEAK
    return us, hbm, hi / lo


def main():
    args = sys.argv[1:]
    if "--stage1" in args:
        configs = [f"{bn}:{sk}:{w}:{s}"
                   for bn, sk, w, s in itertools.product(
                       [128], [2, 4, 8, 16], [8], [2, 3, 4])]
    else:
        configs = [a for a in args if not a.startswith("--")]

    device = torch.device("cuda:0")
    inputs = {M: ops.build_inputs("index_q_upproj", "decode", M, device=device, seed=0)
              for M in (16, 32)}
    refs = {M: ops.reference("index_q_upproj", "decode", clone_inputs(inputs[M])).clone()
            for M in (16, 32)}

    print(f"{'config(BN:SK:w:s)':>20} {'M16 us':>8} {'M16 %':>7} {'M32 us':>8} "
          f"{'M32 %':>7} {'diff16':>9} {'diff32':>9} {'ok15':>5} {'spread':>7}")
    results = []
    for cfg in configs:
        bn, sk, w, s = (int(v) for v in cfg.split(":"))
        C._BLOCK_N, C._SPLIT_K, C._NUM_WARPS, C._NUM_STAGES = bn, sk, w, s
        try:
            row = {}
            for M in (16, 32):
                out = C.run(clone_inputs(inputs[M]))
                torch.cuda.synchronize()
                d = calc_diff(out, refs[M])
                us, hbm, spread = bench(inputs[M], M, device)
                row[M] = (us, hbm, d, spread)
        except Exception as e:
            print(f"{cfg:>20}  ERROR {type(e).__name__}: {str(e)[:50]}")
            continue
        ok15 = row[16][1] > 0.15 and row[32][1] > 0.15
        under = row[16][0] < CEIL[16] and row[32][0] < CEIL[32]
        results.append((min(row[16][1], row[32][1]), cfg, row, ok15 and under))
        print(f"{cfg:>20} {row[16][0]:>8.3f} {row[16][1]*100:>6.2f}% "
              f"{row[32][0]:>8.3f} {row[32][1]*100:>6.2f}% "
              f"{row[16][2]:>9.1e} {row[32][2]:>9.1e} "
              f"{'YES' if (ok15 and under) else '-':>5} "
              f"{max(row[16][3], row[32][3]):>6.2f}x")

    results.sort(reverse=True)
    print("\n=== ranked by worst-shape HBM %% (higher better) ===")
    for score, cfg, row, passed in results[:8]:
        print(f"  {cfg:>18}  worst={score*100:5.2f}%  M16={row[16][0]:.3f}us "
              f"M32={row[32][0]:.3f}us  {'<<< PASSES 15%' if passed else ''}")


if __name__ == "__main__":
    main()
