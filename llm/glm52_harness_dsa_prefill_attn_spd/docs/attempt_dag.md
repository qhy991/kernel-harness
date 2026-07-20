# Attempt DAG — glm52 / dsa_prefill_attn (Prefill)

```
T1 baseline (idle GPU 0, CUPTI cold-L2)
   └─ stock 281.9/556.4/1109.6us · calc_diff 0 · compute-bound MFU ~46% · BW ~8-10%
      └─ regime ≠ decode NO-GO (that was BW/occupancy-starved at grid=M=16/32);
         prefill fills grid → fresh evidence required. [AC1 ✓]

T2 span + NCU
   ├─ nsys: 1 launch/run = sm100::fwd::head64::sparse_attn_fwd_kernel (CuTe/tcgen05)
   └─ NCU: TC-pipe 68-71% SoL · DRAM 22% (not mem-bound) · occ 17.6%
           · Block Limit reg=1, smem=1 (1 CTA/SM) · 59.9% no-eligible-warp
           · stall = short-scoreboard on smem (MMA operands). [AC3 ✓]
      └─ TC-SoL ceiling ~1.41-1.47x ⇒ 1.15x INSIDE ceiling on paper → headroom worth probing.

T3 analyze (Codex gpt-5.5:xhigh)
   └─ 25-35%; best EV = isolated FlashMLA fork; contamination gate = "reproduce stock or NO-GO";
      cheapest first probe = rebuild fork + reproduce + 3 narrow variants. [AC3/AC4]

T4 source attempt — isolated FlashMLA fork  (fork/src/FlashMLA, sm100-only, venv untouched)
   ├─ build fix 1: CUDA-13 cccl include for host TUs (cutlass.h: cuda/std/utility)
   ├─ build fix 2: pybind11/stl.h + torch/extension.h at::Tensor caster in api.cpp
   ├─ A1 reproduce: torch.equal(fork,stock)=True all shapes (calc_diff 0) → gate PASSED [AC2/AC4 ✓]
   │     └─ idle-GPU gate: 0.986-0.996x — faithful rebuild is marginally SLOWER (no free lunch)
   │        (FlashMLA setup.py -lineinfo/--source-in-ptx vs shipped .so). REJECTED (not faster).
   └─ A2 variant NUM_BUFS=4 (probe "more buffering hides MMA→smem stall")
         └─ compiles; FAILS at launch: cudaFuncSetAttribute 293KB > 233KB cap
            (phase1.cuh:667, invalid argument). REJECTED. Proves smem wall.

OCCUPANCY WALL (three cures, all blocked — docs/artifacts/occupancy_wall.md)
   ├─ more CTAs/SM  → register-hard: 128×384=49,152; 2 CTAs=98,304 > 65,536/SM
   ├─ more K buffers → smem-hard: NUM_BUFS=3 ~229KB saturates; NUM_BUFS=4=293KB won't launch
   └─ smaller head tiles → compile-hard: UMMA atom static_assert M∈{64,128} (mma_sm100_umma.hpp:88)

T5 gate → 0 wins / 3 regress (fork), correct all shapes. [AC5 ✗]

T6 conclude → reviewed NO-GO. Codex 2nd verdict: NO-GO confirmed, no >30% lever remains. [AC6 ✓]
   └─ candidate restored to pristine stock seed (sha256 05201e7e…, calc_diff 0).

PRUNED (evidenced, not attempted):
   × Python multi-stream BF16 partial+LSE merge — FORBIDDEN + BL-bf16-partial-split-fails.
   × Pure Triton sparse MLA — FORBIDDEN + BL-mla-occupancy-wall.
   × Task-local CuTe rewrite from scratch — Codex <10-15%: would have to beat a shape-
     specialized SOTA FlashMLA kernel; not justified once fork reproduces stock with no headroom.
   × Deep in-kernel pipeline/barrier rewrite at 1 CTA/SM — Codex 25-35% "likely net-loses";
     the only residual lever, not a credible required round for +15% vs pinned vendor kernel.
```
