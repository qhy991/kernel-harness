#!/usr/bin/env python3
"""Evidence closure: idle-GPU snapshot + per-shape CV (true samples, gate protocol)
for the fused candidate, plus per-gate CV derived from the three authoritative gates."""
import sys, json, subprocess, statistics, glob
sys.path.insert(0, "/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52")
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench")
import torch
from harness import glm52_ops as ops
from harness import timing as tb
from loader import load_deep_gemm_experimental
fork = load_deep_gemm_experimental()
HBM = ops.HBM_BYTES_PER_S
BY = {16: 34120704.0, 32: 34678784.0}
CEIL = {16: 12.185966, 32: 12.385280}


def smi():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,clocks.sm",
         "--format=csv,noheader"], text=True).strip()
    return out.splitlines()


def main():
    dev = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    ev = {"selected_physical_gpu": dev, "protocol": "CUPTI cold-L2 device-kernel span, warmup=20 rep=200"}
    ev["idle_snapshot_before"] = smi()
    torch.cuda.set_device(0)  # maps to CUDA_VISIBLE_DEVICES
    per_shape = {}
    for M in (16, 32):
        inp = ops.build_inputs("q_b", "decode", M)
        x_fp8, w_fp8, out = inp["x_fp8"], inp["w_fp8"], inp["out"]
        xs, ws = inp["x_scale"], inp["w_scale"]

        def fused():
            fork.fp8_gemm_nt_fused((x_fp8, xs), (w_fp8, ws), out)

        ts = [t * 1e3 for t in tb.bench_gpu_time_with_cupti(fused, warmup=20, rep=200,
                                                            cold_l2_cache=True, device="cuda")]
        med = statistics.median(ts); mean = statistics.mean(ts); sd = statistics.pstdev(ts)
        ts_s = sorted(ts)
        p10 = ts_s[len(ts)//10]; p90 = ts_s[-(len(ts)//10)-1]
        per_shape[str(M)] = {
            "median_us": round(med, 4), "mean_us": round(mean, 4),
            "std_us": round(sd, 4), "cv_pct": round(100 * sd / mean, 3),
            "p10_us": round(p10, 4), "p90_us": round(p90, 4),
            "min_us": round(ts_s[0], 4), "max_us": round(ts_s[-1], 4),
            "hbm_at_median": round(BY[M] / (med * 1e-6 * HBM), 4),
            "ceiling_us": CEIL[M], "pass": med < CEIL[M],
            "margin_us": round(CEIL[M] - med, 4),
        }
    ev["idle_snapshot_after"] = smi()
    ev["true_cv_run"] = per_shape

    # Per-gate CV estimate from the 3 authoritative gate logs (lo/hi/median → uniform-sigma CV)
    gates = []
    for gl in sorted(glob.glob("results/gates_fused/gate*.log")):
        d = json.loads(open(gl).read().split("RESULT_JSON_BEGIN")[1].split("RESULT_JSON_END")[0])
        g = {"gate": gl.split("gate")[-1].split(".")[0]}
        for i, M in ((0, 16), (1, 32)):
            ps = d["per_shape"][i]
            lo, hi, md = ps["candidate_us_lo"], ps["candidate_us_hi"], ps["candidate_us"]
            g[f"M{M}"] = {"median_us": md, "lo": lo, "hi": hi,
                          "spread": round(hi / lo, 4),
                          "cv_est_pct": round(100 * (hi - lo) / (md * 3.464), 3)}  # (hi-lo)=range≈sqrt(12)σ
        gates.append(g)
    ev["per_gate_from_authoritative_logs"] = gates
    open("results/gates_fused/cv_idle_evidence.json", "w").write(json.dumps(ev, indent=2) + "\n")
    print(json.dumps({"idle_before": ev["idle_snapshot_before"], "true_cv": per_shape,
                      "per_gate": gates}, indent=2))


if __name__ == "__main__":
    main()
