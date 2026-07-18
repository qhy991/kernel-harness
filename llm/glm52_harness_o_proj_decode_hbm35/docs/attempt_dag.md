# Candidate Attempt DAG / Ledger — o_proj decode 35% HBM

Lineage of the candidate (recorded byte-for-byte descendant of the Harness seed), with every
attempted mechanism and its measured outcome. Authoritative latencies are CUPTI cold-L2
medians via `run.sh`; exploratory rows use the same CUPTI timer in `artifacts/probe_*.py`.

```
A0  SEED (copied byte-for-byte from Harness; SHA d98f2710…a5b7b)
│     Triton split-K (M=16) + DeepGEMM float32-scale reference fallback (M=32)
│     AUTHORITATIVE: M=16 45.50us/27.79%  M=32 53.26us/23.85%   → MISS both
│     NCU: split-K main kernel 35% DRAM + wasteful _reduce_splitk partial round-trip (M=16);
│          reference launches ~5 internal f32→ue8m0 transform kernels + 43% DRAM GEMM (M=32)
│
├─ (explore) packed-UE8M0 GEMM with PRE-packed scales (not per-call)
│     probe: M=16 32.4us/39.1%  M=32 33.4us/38.1%  → clears 35% ⇒ mechanism validated
│     +compiled_dims='nk': M=16 30.2us/41.9%  M=32 31.3us/40.5%  → faster codegen chosen
│
├─ (reject) per-call repack via torch index_select + DeepGEMM C packer + gemm
│     probe: full ~63us (WORSE than reference). Cause: weight block scale expanded to a 3MB
│     float32 intermediate across several eager kernels; host-launch gaps counted by the
│     CUPTI device span. REJECTED.
│
├─ (reject) fused Triton packers (2 launches) + gemm
│     probe: full ~45-49us. Better but still 2 Triton launches + allocs + views ⇒ host gaps.
│     REJECTED (Triton launch host-overhead too high).
│
├─ (reject) raw-CUDA 2-kernel repack (separate x,w launches) + gemm
│     probe: M=16 35.55us/35.6% (OK)  M=32 36.91us/34.4% (MISS by 0.6us). REJECTED for M=32.
│
└─ A1  WINNER — single FUSED CUDA kernel (x+w in one launch, one allocation) + fp8_gemm_nt(nk)
      candidate/candidate.py SHA 92ab42a2… , candidate/scale_pack.cu SHA c8106d42…
      (pre-hardening build 74f922a7…/de778253… measured identically)
      AUTHORITATIVE triple-gate median: M=16 33.024us/38.29%  M=32 33.824us/37.56%  → MEET both
      calc_diff 0 (pre & post timing), 2/2 WIN, no reference fallback, stateless.
      NCU: sm100_fp8_fp4_gemm_1d1d at ~52% peak DRAM (compute idle) ⇒ DRAM-bandwidth-bound;
           fused_pack_kernel moves ~37KB (negligible). Named floor = HBM read bandwidth.
```

## Rejected-attempt ledger (why each was dropped)
| Attempt | Full latency (probe) | Verdict | Reason dropped |
|---|--:|---|---|
| torch index_select + C packer + gemm | ~63us | reject | 3MB f32 intermediate + eager-kernel host gaps |
| fused Triton 2-launch + gemm | ~45-49us | reject | Triton per-launch host overhead + allocs/views |
| raw-CUDA 2-kernel + gemm | 35.6 / 36.9us | reject | M=32 misses by ~0.6us (2nd launch gap) |
| **fused single-kernel + gemm(nk)** | **33.0 / 33.8us** | **ACCEPT** | both shapes clear 35% with 2.5-3.1us margin |

## Why escalation stopped at Direction A
Directions B (byte-efficient Triton) and C (custom SM100 CUDA/CuTe-DSL) are not entered:
NCU shows the winner is already DRAM-bandwidth-bound at ~52% of peak with both shapes above
the 35% bar on the three-gate median. Per the plan's evidence-driven escalation and Lower
Bound ("a single mechanism serving both shapes"), further escalation is unjustified.
