# Three-Run Confirmation — authoritative idle-GPU gates

All gates: NVIDIA B200 GPU id 1, `REMOTE_GPU_ID=1 CUDA_VISIBLE_DEVICES=1`, verified idle
(0 compute procs / util ≤ 3% / memory at baseline; each log ends with `GATE_META ... tag=CLEAN`).
Protocol: harness `run.sh` CUPTI cold-L2 device-kernel span, warmup=3 repeat=10 iters=30.
Hard target: per-shape median ≥43% HBM ⇔ M=16 ≤29.806 µs, M=32 ≤30.342 µs.

## Shipped candidate — seed (Triton pack + masked DeepGEMM)
| Gate | M=16 µs | M=16 HBM | M=32 µs | M=32 HBM | verdict | calc_diff | log |
|------|--------:|---------:|--------:|---------:|:-------:|:---------:|-----|
| 1 | 31.256 | 41.00% | 31.280 | 41.71% | win/win | 0.0 | `gates/final_seed_gate1.log` |
| 2 | 31.209 | 41.07% | 31.344 | 41.62% | win/win | 0.0 | `gates/final_seed_gate2.log` |
| 3 | 31.296 | 40.95% | 31.248 | 41.75% | win/win | 0.0 | `gates/final_seed_gate3.log` |
| **median** | **31.256** | **41.00%** | **31.280** | **41.71%** | — | 0.0 | — |

## Native CUDA pack candidate (archived attempt), same idle condition
| Gate | M=16 µs | M=16 HBM | M=32 µs | M=32 HBM | verdict | calc_diff | log |
|------|--------:|---------:|--------:|---------:|:-------:|:---------:|-----|
| 1 | 31.281 | 40.97% | 31.296 | 41.69% | win/win | 0.0 | `gates/cuda_idle_gate1.log` |
| 2 | 31.240 | 41.03% | 31.280 | 41.71% | win/win | 0.0 | `gates/cuda_idle_gate2.log` |
| 3 | 31.248 | 41.01% | 31.264 | 41.73% | win/win | 0.0 | `gates/cuda_idle_gate3.log` |
| **median** | **31.248** | **41.01%** | **31.280** | **41.71%** | — | 0.0 | — |

## Confirmation
- Both candidates are stable across three idle gates (spread < 0.1 µs) and correct.
- Seed and CUDA medians are identical within noise → the native pack gives no gain.
- **Neither shape reaches the 43% hard target** (medians ~41.0% / ~41.7%). Stretch 44% not reached.
- Result is an evidence-backed no-go (see `results.md`, `attempt-dag.md`, `profiling/codex-nogo-review.md`).

## Note on the earlier boosted window
A separate set of clean-but-clock-boosted gates (neighbor holding GPU memory) read
~30.3–30.4 µs (~42.2% / ~42.9%) — still below 43% on both shapes, and not the
authoritative idle condition. Logs: `gates/cuda_v2_gate{1,2,3}.log`, `attempts/seedcmp_gate{1,2}.log`.
