# Results — q_b_decode DeepGEMM-GLM52 fork

## Verdict

**TARGET MET** (strictly >25% HBM on both frozen decode shapes).

Three idle-GPU CUPTI cold-L2 gates on NVIDIA B200 (CUDA_VISIBLE_DEVICES=3),
median across gates:

| M | median cand µs | ceiling µs | median HBM | pass |
|---:|---:|---:|---:|:---:|
| 16 | 14.576 | `<17.060352` | 29.26% | yes |
| 32 | 14.768 | `<17.339392` | 29.35% | yes |

All gates: correctness PASS, `calc_diff=0`, performance gate MET.

## Shared fork registration

| Field | Value |
|---|---|
| Fork root | `/home/qinhaiyan/DeepGEMM-GLM52` |
| Branch | `glm52-experiments` |
| Registered commit | `0b39e972a2b5e3bc196df2a435eb6a4f5310ea75` |
| Upstream base | `v0.1.4` / `731e7c7a97d269e4b9f482ea18d0e709a948f293` |
| Import alias | `deep_gemm_experimental` |
| Overlay | `overlays/0b39e972.../site/deep_gemm_experimental` |
| JIT cache | `overlays/0b39e972.../jit_cache` |
| Stock | untouched `sgl-deep-gemm==0.1.4` in Kernel-Harness `.venv` |

## Mechanism

1. Candidate: per-call fused UE8M0 scale pack + `deep_gemm_experimental.fp8_gemm_nt`.
2. Fork change (single mechanism): in `csrc/jit_kernels/heuristics/sm100.hpp`,
   clamp single-wave launch `num_sms` to useful last-wave tile count.
   q_b M=16/32 previously launched 148 SMs for 128 tiles; now launches 128.
3. NCU (packed GEMM-only, pre-change): DRAM ~34–35% peak, SM ~11%, grid=148.
   Config dump after change: `LaunchConfig(num_sms=128, ...)`.

## Artifacts

- Gates: `results/gates/gate{1,2,3}.log`, `results/gates/summary.json`
- NCU: `results/ncu/m16_baseline.ncu-rep`
- Baseline parity: `docs/unmodified_fork_baseline.json`
- Tooling: `llm/scripts/deepgemm_glm52/{build_overlay.sh,loader.py,smoke_dual.py}`

## Rollback

```bash
cd /home/qinhaiyan/DeepGEMM-GLM52
git checkout glm52-experiments
git reset --hard f61f56a6c79d42da59aa75250f47a93b71f636e9   # pre-heuristic pin
# or: git revert 0b39e972a2b5e3bc196df2a435eb6a4f5310ea75
/home/qinhaiyan/KDA-Pilot-Exp/llm/scripts/deepgemm_glm52/build_overlay.sh
```

Stock Harness package never needs rollback (never overwritten).
