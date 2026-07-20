#!/usr/bin/env python3
"""AC-3 span phase decomposition for the fused q_b GEMM via kernel %globaltimer probe.

Slots per CTA: 0 kernel-start, 1 mainloop-start(post grid-dep), 2 producer-end(all A/B
TMAs issued), 3 mma-start, 4 mma-end, 5 epilogue-start, 6 epilogue-end. Times are ns.
Reports phase durations aggregated over the launched CTAs, and the CTA-tail spread.
Run on an idle GPU; an L2 flush before the timed call pins boost (as the gate does).
"""
import sys, json, statistics
sys.path.insert(0, "/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52")
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench")
import torch
from harness import glm52_ops as ops
from loader import load_deep_gemm_experimental
fork = load_deep_gemm_experimental()
NSLOT = 8
NAMES = ["kernel_start", "mainloop_start", "producer_end", "mma_start", "mma_end",
         "epi_start", "epi_end"]


def main():
    torch.cuda.set_device(0)
    nsms = fork.get_num_sms()
    flush = torch.empty(int(torch.cuda.get_device_properties(0).L2_cache_size * 2),
                        dtype=torch.int8, device="cuda")
    out = {}
    for M in (16, 32):
        inp = ops.build_inputs("q_b", "decode", M)
        x, w, o = inp["x_fp8"], inp["w_fp8"], inp["out"]
        xs, ws = inp["x_scale"], inp["w_scale"]
        prof = torch.zeros(nsms * NSLOT, dtype=torch.int64, device="cuda")
        for _ in range(8):  # warm JIT + caches
            fork.fp8_gemm_nt_fused((x, xs), (w, ws), o)
        torch.cuda.synchronize()

        runs = []
        for _ in range(20):
            prof.zero_(); flush.zero_()          # cold L2 + fresh probe (as the gate does)
            fork.fp8_gemm_nt_fused((x, xs), (w, ws), o, None, "nk", prof)
            torch.cuda.synchronize()
            p = prof.view(nsms, NSLOT).cpu()
            live = p[p[:, 0] > 0]                 # CTAs that actually ran
            if live.shape[0] == 0:
                continue
            t = live.double()
            k0 = t[:, 0]
            # MMA warp runs on leader CTAs only (2-CTA UMMA); filter by its own liveness.
            lead = t[t[:, 3] > 0]
            mma_span = float((lead[:, 4] - lead[:, 3]).median()) if lead.shape[0] else 0.0
            rec = {
                "ctas": int(live.shape[0]), "leader_ctas": int(lead.shape[0]),
                # phase windows (ns), median across CTAs (warp-specialized -> they OVERLAP)
                "prologue_launch": float((t[:, 1] - t[:, 0]).median()),
                "producer_issue_window": float((t[:, 2] - t[:, 1]).median()),
                "mma_window": mma_span,
                # drain after producer issues its last TMA (consumer finishes the pipeline)
                "post_producer_drain": float((t[:, 6] - t[:, 2]).median()),
                # timeline milestones relative to kernel-start (ns), median
                "t_mainloop": float((t[:, 1] - k0).median()),
                "t_producer_end": float((t[:, 2] - k0).median()),
                "t_epi_end": float((t[:, 6] - k0).median()),
                # total device span (min start -> max end) and slowest-CTA tail
                "total_span_ns": float(t[:, 6].max() - t[:, 0].min()),
                "cta_tail_ns": float(t[:, 6].max() - t[:, 6].min()),
            }
            runs.append(rec)
        # median-of-runs for each field
        agg = {"M": M, "num_sms": nsms, "globaltimer_step_ns": 256}
        for kf in runs[0]:
            agg[kf] = round(statistics.median(r[kf] for r in runs), 1)
        # express key phases as % of total for a clean decomposition
        tot = agg["total_span_ns"]
        agg["pct"] = {
            "prologue_launch": round(100 * agg["prologue_launch"] / tot, 1),
            "producer_issue_window": round(100 * agg["producer_issue_window"] / tot, 1),
            "post_producer_drain": round(100 * agg["post_producer_drain"] / tot, 1),
            "cta_tail": round(100 * agg["cta_tail_ns"] / tot, 1),
        }
        out[str(M)] = agg
        print(json.dumps(agg, indent=2))
    open("diag/phase_decomp.json", "w").write(json.dumps(out, indent=2) + "\n")
    print("wrote diag/phase_decomp.json")


if __name__ == "__main__":
    main()
