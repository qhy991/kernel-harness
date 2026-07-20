"""GLM-5.2 Indexer Score (MQA logits) (prefill) — candidate.

ROUND-0 STATUS: reviewed **NO-GO** for a genuine ≥1.10× drop-in speedup of the
dense SM100 `sm100_mqa_logits` kernel. This candidate therefore falls back to the
reference (`deep_gemm.fp8_mqa_logits`) — correct and neutral (~1.0×), which is the
harness-sanctioned response when no shape can be won. It does NOT reproduce the
forbidden UE8M0 path (that only mimics SGLang production for a fake ~1.6×).

Evidence for the no-go (see ../results/):
  * AC3_floor_ncu_analysis.md — the kernel is latency/occupancy-bound (TC pipe
    61–72%, not saturated); 1.10× needs +~5 pp MFU, but occupancy is pinned at
    1 block/SM by BOTH registers (168/thread) and shared memory (~220 KB, dominated
    by the 160 KB KV pipeline). No 2nd block/SM without gutting the pipeline.
  * AC4_AC6_attempts_and_nogo.md — an isolated DeepGEMM-GLM52 fork A/B harness was
    built + validated (see dg_fork_loader.py, kernel/sm100_mqa_logits.cuh); every
    tractable device-side lever (epilogue FMA/fence, kNumTmemStages 3→4) REGRESSED.

The fork harness (dg_fork_loader.py + kernel/) is kept as a working, validated base
for any future kernel experiment: edit kernel/sm100_mqa_logits.cuh, switch run()
below to the fork path, and the content-addressed JIT cache recompiles it.

Inputs are the frozen dict from glm52_ops.build_inputs — NOT re-quantized/rebuilt.
"""
from __future__ import annotations

import deep_gemm


def run(inputs: dict):
    # No genuine drop-in win found (round 0) → fall back to the reference kernel.
    return deep_gemm.fp8_mqa_logits(
        inputs["q_fp8"], (inputs["k_fp8"], inputs["k_scale"]), inputs["weights"],
        inputs["ks"], inputs["ke"], clean_logits=False,
    )
