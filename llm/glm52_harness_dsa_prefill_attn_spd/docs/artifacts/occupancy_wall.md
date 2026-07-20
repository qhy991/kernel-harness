# Occupancy-wall artifacts — head64 `sparse_attn_fwd_kernel` (k576)

The stock/forked SM100 sparse-prefill kernel is pinned to **1 CTA/SM by two independent
hard limits**. Both are shown below with source/empirical evidence.

## 1. Register cap (ptxas)
From `fork/build_fork.log` (`--ptxas-options=-v`), the head64 k576 kernel:
```
ptxas info : Used 128 registers, used 9 barriers ; 0 bytes stack frame, 0 spill stores, 0 spill loads
```
- 128 regs/thread × 384 threads (`NUM_THREADS=128+128+128`) = **49,152 regs/CTA**.
- 2 CTAs/SM = 98,304 > **65,536 regs/SM** (B200). ⇒ register-limited to **1 CTA/SM**.
- Fitting 2 CTAs needs ≤85 regs/thread — a brutal cut guaranteeing spills on this kernel.
- NCU corroborates: `Block Limit Registers = 1`.

## 2. Shared-memory cap (empirical launch failure)
`SharedMemoryPlan` is dominated by `u.k = k_rope + k_nope[NUM_BUFS]`, with
`SmemLayoutKNoPE = B_TOPK(64) × 512 bf16 = 65,536 B` per buffer:

| NUM_BUFS | u.k | plan total (approx) | fits 233 KB cap? |
|---:|---:|---:|:--|
| 2 | 136 KB | ~165 KB | yes |
| **3 (stock)** | **200 KB** | **~229 KB** | yes (saturated) |
| 4 | 264 KB | ~293 KB | **NO** |

- B200 max dynamic smem/SM = **233,472 B** (`shared_memory_per_block_optin`).
- I BUILT a `NUM_BUFS=4` variant. It compiles (ptxas doesn't check the dynamic-smem cap),
  but **fails at launch**:
  ```
  phase1.cuh:667  cudaFuncSetAttribute(cudaFuncAttributeMaxDynamicSharedMemorySize, 293KB)
    -> CUDA error: invalid argument
  ```
- NCU corroborates: `Block Limit Shared Mem = 1`.
- ⇒ No room for more K buffering to hide the MMA→smem scoreboard stall. **1 CTA/SM.**

## 3. Split-heads blocked (compile-time, source citation)
`config.h` builds the tcgen05 MMAs with the 64-head axis as the MMA M-mode:
```cpp
SM100_MMA_F16BF16_WS_TS_NOELECT<bf16,bf16,float, B_H=64, 128, ...>  // P (dual-GEMM)
SM100_MMA_F16BF16_WS_SS_NOELECT<bf16,bf16,float, B_H=64, 256, ...>  // O
```
The UMMA atom hard-asserts (`csrc/cutlass/include/cute/arch/mma_sm100_umma.hpp:88`):
```cpp
static_assert(M == 64 || M == 128,
  "SM100_MMA_F16BF16 M-mode size should be 64 or 128 for 1 CTA cluster MMA.");
```
So the head/M-mode can ONLY be 64 or 128. Folding the 64-head axis into smaller
independent tiles — the standard cure for warp-starvation — is a **compile-time
impossibility**, not a tuning choice. (Same wall that blocked the sibling
dsa-**decode** split-heads probe.)

## Consequence
NCU: 2.83 active warps/scheduler, **59.9% no-eligible-warp cycles**, dominated by short
scoreboard waits on shared memory (MMA operands). The three standard cures — more CTAs,
more buffers, smaller independent head tiles — are ALL unavailable here (§1, §2, §3). The
60% bubble is therefore a hard occupancy-starvation symptom, not a removable local
inefficiency, so the naive TC-SoL "ceiling" (~1.41–1.47×) is not achievable by any local
tuning; the effective achievable sits well under the 1.15× bar.
