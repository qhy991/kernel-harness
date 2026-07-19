# Attempt DAG — index_q_upproj_decode >15% HBM

Each node: mechanism → measured worst-shape HBM% (M16/M32) → verdict. One
mechanism change per node. Times are CUPTI cold-L2 device-kernel median, GPU0.

```
[baseline] deep_gemm.fp8_gemm_nt (f32 block scales)
    M16 25.4us/4.14%  M32 26.5us/4.11%
    verdict: launch/occupancy bound at skinny M. Reference/oracle — frozen.
    │
    ├─► [A] Packed DeepGEMM (int32 ue8m0, disable_ue8m0_cast)
    │       fp8_gemm_nt routes to fp8_fp4_gemm_nt → scale-layout assert in this build.
    │       Ceiling reasoning: same kernel family, ~1.6x over ref ⇒ ~6.8% HBM.
    │       verdict: DOMINATED by [B*]; not a path to 15%. Parked (AC-4 floor).
    │
    └─► [B] Fused split-K Triton (N-tiled, per-N-tile reused semaphore, FP32 partials)
            single launch, single reduction, no per-call memset.
            │
            ├─ BLOCK_N=128 SPLIT_K=1  → 4.6%/4.2% (23us)  serial K-loop starves MLP. REJECT.
            ├─ BLOCK_N=128 SPLIT_K=2  → 7.6%/7.1%         too few CTAs (64). REJECT.
            ├─ BLOCK_N=128 SPLIT_K=4  → 11.0%/9.7%        128 CTAs. baseline of the family.
            ├─ BLOCK_N=128 SPLIT_K=8  → 12.3%/8.5%        M16 up, M32 down (2× partial). 
            ├─ BLOCK_N=128 SPLIT_K=16 → 10.7%/7.1%        unstable (spread 1.23x). REJECT.
            ├─ BLOCK_N=64  SPLIT_K=4  → 11.1%/10.7% (w4)  best M32 of the SK=4 row.
            ├─ BLOCK_N=32  SPLIT_K=4  → 11.6%/10.4%       
            ├─ num_stages 2/3/4       → ~no effect (short K-loop).
            └─ [B*] BLOCK_N=64 SPLIT_K=8, num_warps per-shape (M16→8, M32→4), s3
                    **M16 8.12us/13.17%  M32 9.74us/11.19%**  (repeat=10)
                    verdict: COMMITTED best. WIN 3.18x/2.72x. calc_diff 7.6e-10/3.8e-10.
                    Target >15% NOT met (need <7.13/<7.27us).

[SOL probes] (memory ceiling for this pattern)
    flat 128-bit read of W (8.39MB)  → 5.08us / 20.6% peak   ⇒ 15% is REACHABLE
    2D fp8 tiled read (no MMA)        → 7.4us  / ~14% peak    ⇒ tiling+fp8 conv costs
    ⇒ gap [B*]→target is the W-read vectorization, not an HBM wall.
```

## Open branches (Round 1+)

- **[C] task-local CUDA/CuTe SM100 W-streaming GEMM** (AC-5): TMA + async
  multi-stage pipeline + FP32 scale promotion (deep_gemm tcgen05 style). Target:
  read W near the 5us flat-read floor, add ≤2us for x/scale/reduce ⇒ <7.13/<7.27.
- **[D] isolated DeepGEMM-GLM52 fork** (AC-5): commit-partitioned overlay via
  `deep_gemm_experimental`, tuned tile/scheduler for M∈{16,32}. Never overwrite
  stock `deep_gemm`.

Selection between [C]/[D] is task6 (analyze → Codex), gated by NCU on [B*].
