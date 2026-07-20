#!/usr/bin/env python3
"""AC-3 span phase decomposition — baseline (pre-pack SF via TMA) vs fused (SF packed
in-kernel) for the SAME SM100 q_b GEMM, via the compile-time-gated (kProfile)
%globaltimer probe. Emits named first/last TMA/MMA, epilogue, CTA-tail, and total
fields for M16 and M32, plus the pack-only / gemm-only / full floors as references.

Per-CTA slots (ns): 0 kernel-start, 1 first-TMA, 2 last-TMA, 3 first-MMA,
4 last-MMA, 5 epilogue-start, 6 epilogue-end, 7 CTA-end. (MMA slots 3/4 are written
by leader CTAs only — 2-CTA UMMA cluster.) %globaltimer step ~256 ns; read as ratios.
"""
import sys, json, os, statistics
sys.path.insert(0, "/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52")
sys.path.insert(0, "/home/qinhaiyan/Kernel-Harness/testbench")
import torch
from harness import glm52_ops as ops
from loader import load_deep_gemm_experimental
fork = load_deep_gemm_experimental()
from torch.utils.cpp_extension import load as _load_ext
CAND = "/home/qinhaiyan/KDA-Pilot-Exp-worktrees/q-b-deepgemm-fork-hbm35-deepgemm-fork-hbm35-20260719/llm/glm52_harness_q_b_decode_deepgemm_fork/candidate"
pack_scales = _load_ext(name="glm52_qb_decode_fork_scale_pack", sources=[CAND+"/scale_pack.cu"], verbose=False).pack_scales
NSLOT = 8
HERE = os.path.dirname(os.path.abspath(__file__))


def decompose(prof, nsms):
    p = prof.view(nsms, NSLOT).cpu().double()
    live = p[p[:, 0] > 0]                       # CTAs that ran
    lead = live[live[:, 3] > 0]                 # leader CTAs (MMA warp)
    k0 = live[:, 0]
    def med(col_expr):
        return float(col_expr.median())
    return {
        "ctas": int(live.shape[0]), "leader_ctas": int(lead.shape[0]),
        # timeline milestones relative to kernel-start (ns), median across CTAs
        "first_tma_ns": med(live[:, 1] - k0),
        "last_tma_ns":  med(live[:, 2] - k0),
        "first_mma_ns": med(lead[:, 3] - lead[:, 0]) if lead.shape[0] else 0.0,
        "last_mma_ns":  med(lead[:, 4] - lead[:, 0]) if lead.shape[0] else 0.0,
        # phase durations (ns)
        "mma_window_ns": med(lead[:, 4] - lead[:, 3]) if lead.shape[0] else 0.0,
        "epilogue_ns":   med(live[:, 6] - live[:, 5]),
        # span + slowest-CTA tail (max end - min end)
        "cta_tail_ns":   float(live[:, 7].max() - live[:, 7].min()),
        "total_span_ns": float(live[:, 7].max() - live[:, 0].min()),
    }


def main():
    torch.cuda.set_device(0)
    nsms = fork.get_num_sms()
    flush = torch.empty(int(torch.cuda.get_device_properties(0).L2_cache_size * 2),
                        dtype=torch.int8, device="cuda")
    floors = {}
    fp = os.path.join(HERE, "decompose.json")
    if os.path.exists(fp):
        d = json.load(open(fp))
        for M in ("16", "32"):
            if M in d:
                floors[M] = {k: d[M][k]["us"] for k in ("pack_only", "gemm_only", "full") if k in d[M]}
    out = {}
    for M in (16, 32):
        inp = ops.build_inputs("q_b", "decode", M)
        x, w, o = inp["x_fp8"], inp["w_fp8"], inp["out"]
        xs, ws = inp["x_scale"], inp["w_scale"]
        xp, wp = pack_scales(xs, ws)                       # packed int32 SF for baseline
        variants = {"baseline": ((x, xp), (w, wp), False),  # pre-pack SF via TMA
                    "fused":    ((x, xs), (w, ws), True)}    # SF packed in-kernel
        sect = {}
        for name, (a, b, fuse) in variants.items():
            prof = torch.zeros(nsms * NSLOT, dtype=torch.int64, device="cuda")
            for _ in range(8):
                fork.fp8_gemm_nt_prof(a, b, o, prof, fuse)
            torch.cuda.synchronize()
            runs = []
            for _ in range(20):
                prof.zero_(); flush.zero_()
                fork.fp8_gemm_nt_prof(a, b, o, prof, fuse)
                torch.cuda.synchronize()
                r = decompose(prof, nsms)
                if r["ctas"] > 0:
                    runs.append(r)
            agg = {"M": M, "num_sms": nsms, "globaltimer_step_ns": 256}
            for kf in runs[0]:
                agg[kf] = round(statistics.median(r[kf] for r in runs), 1)
            sect[name] = agg
        entry = {"floors_us": floors.get(str(M), {}), "baseline": sect["baseline"], "fused": sect["fused"]}
        out[str(M)] = entry
        print(f"M={M} floors_us={entry['floors_us']}")
        for nm in ("baseline", "fused"):
            s = sect[nm]
            print(f"  {nm:8s}: first_tma={s['first_tma_ns']:.0f} last_tma={s['last_tma_ns']:.0f} "
                  f"first_mma={s['first_mma_ns']:.0f} last_mma={s['last_mma_ns']:.0f} "
                  f"mma_win={s['mma_window_ns']:.0f} epi={s['epilogue_ns']:.0f} "
                  f"tail={s['cta_tail_ns']:.0f} total={s['total_span_ns']:.0f} ns")
    open(os.path.join(HERE, "phase_decomp.json"), "w").write(json.dumps(out, indent=2) + "\n")
    print("wrote diag/phase_decomp.json")


if __name__ == "__main__":
    main()
