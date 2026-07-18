# KDA-Pilot Extreme: GLM-5.2 moe_down_proj_decode — 43%+ HBM

Run a fresh KDA-Pilot + Humanize RLCR campaign on NVIDIA B200 using the frozen
Kernel-Harness `glm52/moe_down_proj_decode` contract and API billing.

## Seed and target

Seed from the completed hbm40 campaign:

`/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_moe_down_proj_decode_hbm40-moe-down-decode-hbm40-20260718/llm/glm52_harness_moe_down_proj_decode_hbm40/candidate/`

The seed uses one fused Triton scale-pack plus masked DeepGEMM
`disable_ue8m0_cast=True`. It is correct, stateless, and reaches median
31.31/31.39 us and 40.93%/41.56% HBM at M=16/32. GEMM-only is ~28.3 us.

Hard target: >=43% HBM on both shapes.

| M | bytes | 43% ceiling | seed | required gain |
|---:|---:|---:|---:|---:|
| 16 | 102,531,072 | 29.806 us | 31.31 us | ~1.051x |
| 32 | 104,374,272 | 30.342 us | 31.39 us | ~1.035x |

Stretch target: >=44% HBM (29.128/29.652 us).

## Required strategy

Apply BitLessons `BL-20260718-deepgemm-ue8m0-prepack` and
`BL-20260718-fused-repack-single-launch`.

1. Reproduce the seed with three idle-GPU runs.
2. NCU/nsys separate pack, launch gaps, allocation effects, and GEMM floor.
3. Reduce the ~2.8 us pack toward <=1.0–1.5 us with CUDA C++, CuTe-DSL, or
   CuTile: vectorized exponent extraction, coalesced exact layout writes,
   persistent/one-CTA strategies, launch geometry, and x/w work fusion.
4. Preserve the packed masked DeepGEMM path. Replace the main GEMM only if NCU
   proves the pack floor cannot hit 43% and names recoverable GEMM headroom.

## Hard constraints

- Never edit the shared Harness tree.
- Copy the complete winning seed directory into this campaign.
- Exact per-call packing remains inside timing. No cross-call cache, persistent
  repacked operands, input mutation, re-quantization, or timer manipulation.
- Packed output must be byte-identical to DeepGEMM's layout helper.
- Final TARGET MET requires per-shape median >=43% across three authoritative
  idle-GPU gates; report stretch 44% separately.
- Preserve best correct candidate and write results/run-log, attempt DAG,
  NCU/nsys evidence, and multi-swap layer acceptance.

This campaign intentionally requires a real CUDA/CuTe/CuTile pack attempt after
profiling. An evidence-backed no-go is allowed only after measuring the pack
floor and proving `T_gemm + T_pack` cannot meet the hard ceiling.
