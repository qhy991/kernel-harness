# KDA-Pilot Extreme: GLM-5.2 o_proj_decode — 40%+ HBM

Run a fresh KDA-Pilot + Humanize RLCR campaign on NVIDIA B200 using the frozen
Kernel-Harness `glm52/o_proj_decode` contract and API billing.

## Seed and target

Seed from the completed hbm35 campaign, not from the shared Harness:

`/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_o_proj_decode_hbm35-decode-hbm35-20260718/llm/glm52_harness_o_proj_decode_hbm35/candidate/`

The seed is correct, stateless, and reaches median 33.04/33.84 us and
38.27%/37.54% HBM at M=16/32.

Hard target on both shapes:

| M | bytes | >=40% HBM ceiling | seed | required gain |
|---:|---:|---:|---:|---:|
| 16 | 101,154,816 | 31.611 us | 33.04 us | ~1.045x |
| 32 | 101,621,760 | 31.757 us | 33.84 us | ~1.065x |

Stretch target: >=42% HBM (30.106/30.244 us).

## Required strategy

Apply BitLessons `BL-20260718-fused-repack-single-launch` and
`BL-20260718-dont-handroll-fp8-gemm`.

1. Reproduce the seed and capture an interference-free three-run baseline.
2. NCU/nsys decompose the fused CUDA pack, launch gaps, and packed DeepGEMM.
3. Optimize the stateless scale pack first:
   vector width, launch geometry, allocation/layout construction, x/w fusion,
   CUDA Graph/PDL-safe launch behavior, and avoiding redundant work.
4. Prefer CUDA C++ or CuTe-DSL/CuTile for the pack when it can plausibly remove
   >=1.5 us. Triton variants are allowed as measured controls.
5. Do not hand-roll the main FP8 GEMM unless NCU names a main-kernel limitation
   and an explicit roofline estimate supports the required gain.

## Hard constraints

- Do not edit the shared Kernel-Harness tree.
- Optimize a campaign-local copy of the full seed directory, including
  `scale_pack.cu`.
- All packing remains per-call and inside the timed window. No cached packed
  scales, persistent transformed operands, input mutation, re-quantization, or
  timer manipulation.
- Preserve exact packed UE8M0 bytes and all Harness correctness checks.
- Final TARGET MET requires three full authoritative gates on an idle GPU, with
  the per-shape median meeting 40% on both shapes.
- Preserve the best correct candidate and write `docs/results.md`,
  `docs/run_log.md`, attempt DAG, NCU/nsys evidence, and layer acceptance using
  `testbench/bin/accept_layer.py`.

An evidence-backed no-go is acceptable only after the pack floor, GEMM floor,
and end-to-end lower bound are measured. The purpose is to exhaust realistic
pack-side CUDA/CuTe headroom, not to stop after Python/DeepGEMM knobs.
