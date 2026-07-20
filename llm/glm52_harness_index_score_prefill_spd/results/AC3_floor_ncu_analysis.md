# AC3 — Span Floor + NCU Analysis: dense `sm100_mqa_logits` (B200)

Task: `glm52/index_score_prefill`, dense `deep_gemm.fp8_mqa_logits`. Idle GPU 1 (B200, CC 10.0).
Kernel instantiated: `sm100_mqa_logits<is_fp4=0, heads=32, hd=128, compressed=0, BLOCK_Q=4, SPLIT_KV=256, qStages=3, kvStages=5, SMs=148, spec=128, math=256, logits=float, reduce=float, mathWG=2>` — grid (148,1,1) × block (384,1,1), 1 wave.

## 1. Baseline (authoritative CUPTI sweep, warmup=3 repeat=10 iters=30)
| M | cand_us | ref_us | MFU (fp8) | bound (roofline) | reward |
|---|---------|--------|-----------|------------------|--------|
| 1024 | 253.95 | 254.10 | 48.1% | compute (AI 1954 vs ridge 562) | 0.481 |
| 2048 | 531.39 | 531.50 | 46.0% | compute | 0.460 |
| 4096 | 966.03 | 966.00 | 50.6% | compute | 0.506 |

calc_diff = 0.0 (candidate == reference == stock kernel), timing stable (spread ≤1.02).

## 2. Span floor (BL-20260719-single-kernel-span-floor)
- Theoretical compute floor at fp8 peak (4.5 PF): `flops/peak` = **122 / 244 / 489 µs** (M=1024/2048/4096) — the 100%-MFU wall.
- UMMA-efficiency floor: NCU shows the TC pipe's "100%" for this 128×128×32 fp8 UMMA mix corresponds to ~79% of the 4.5 PF theoretical (i.e. achieved TFLOP/s ÷ TC-pipe% ). So the realistic single-kernel compute floor is ≈ **155 / 309 / 619 µs**.
- Current sits ~1.6–1.7× above that UMMA floor → the deficit is **not** raw MMA throughput; it is idle tensor-pipe cycles.
- Grid is a single wave (148 blocks = 148 SMs), so there is **no tail-quantization span floor** issue here — every SM is busy the whole time; the ceiling is intra-kernel duty cycle, not wave granularity.

## 3. Latency ⇄ utilisation equivalence (BL-20260718)
1.10× is exactly a fixed MFU lift (latency and utilisation are the same lever):
| M | MFU now | MFU for 1.10× | Δpp | TC-pipe now | TC-pipe for 1.10× |
|---|---------|---------------|-----|-------------|-------------------|
| 1024 | 48.1% | 52.9% | +4.8 | 60.9% | ~67% |
| 2048 | 46.0% | 50.6% | +4.6 | (≈65%) | ~71% |
| 4096 | 50.6% | 55.6% | +5.0 | 72.0% | ~79% |

All three need ≈ +5 pp MFU / +6–7 pp TC-pipe. Uniform difficulty; M=4096 starts highest (72% TC pipe) so it is the tightest.

## 4. NCU limiter (M=1024 full sections; M=4096 confirms same shape)
- **Compute (SM) throughput 60.9% (M=1024) / 72.0% (M=4096); Memory 26.8%/31.6%.** Highest pipe = **TC (tensor) at 60.9%/72.0%** — i.e. the tensor pipe **idles ~28–39% of the time**. This is NOT a saturated-MMA ceiling.
- **Scheduler: 46.7% of cycles have NO eligible warp.** Issued IPC 2.13; issue slots busy 43.9%.
- **Occupancy = 1 block/SM** (theoretical 18.75%, achieved 15.6%). Jointly capped by **registers (168/thread → 1 block)** AND **shared memory (220 KB/block → 1 block)**. Only ~2.5 active warps/scheduler (of 16), 0.78 eligible.
- **Top warp stalls (cyc / issued inst):** `wait` **1.13** (async mbarrier pipeline), `long_scoreboard` **1.03** (TMEM/global loads), `not_selected` 0.47, `math_pipe_throttle` **0.39** (FP32 epilogue), `branch_resolving` 0.22, `short_scoreboard` 0.19 (TMEM loads).
- **Instruction mix:** 6.29M non-fused FP32 in the epilogue (NCU flags convert-to-FMA, est. +28% local FP32 tput). L1/TEX throughput 60.2%, Mem-pipes-busy 54.9% — the LSU/shared/TMEM path is busy from the reduction epilogue.

### Interpretation
Compute-bound *by roofline* (huge AI, tiny DRAM traffic), but the SM is **latency/occupancy-bound in practice**: the tensor pipe stalls waiting on the async pipeline (`wait`) and on TMEM loads (`long/short_scoreboard`), because only 1 block/SM (2.5 active warps/sched) leaves too little parallelism to hide those latencies. The FP32 head-reduction epilogue (`math_pipe_throttle`) is a secondary, on-critical-path cost: the math warps must drain each TMEM stage before the MMA can reuse it, so a slow epilogue directly gates MMA issue.

## 5. Feasibility verdict → GO (hard), not a structural no-go
The kernel is **not** at an MMA hardware ceiling (TC pipe 61–72%, not ~95%). There is genuine tensor-pipe idle to reclaim, so ≥1.10× (+~5 pp MFU) is physically plausible. It is **hard**, because the dominant enabler — occupancy — is locked at 1 block/SM by *both* registers and shared memory (smem_kv alone = 160 KB from 5 KV stages; cutting it enough for 2 blocks/SM would gut the pipeline depth that hides KV-load latency). So the only tractable levers are *inside* the 1-block async pipeline:

- **L1 (primary): cut epilogue TMEM-load/fence count.** The 32-head path does 2×16-wide TMEM loads with a `fence_view_async_tmem_load` after each (2 fences/token). A single 32-wide load + 1 fence halves TMEM-load instructions and their scoreboard waits → attacks `long_scoreboard` (1.03) and `short_scoreboard` (0.19), the #2 stall bucket.
- **L2: cheaper FP32 reduction.** Replace the `x+|x|` (2·ReLU) + trailing `/2` with `fmaxf`-based ReLU folded into FFMA; drop the `/2`. Attacks `math_pipe_throttle` (0.39). Numerically identical (calc_diff ≈ 1e-7 ≪ 5e-6).
- **L3 (search): stage/tile retune** — `num_kv_stages`/`num_q_stages`/`kNumTmemStages`, and possibly `BLOCK_Q`/`SPLIT_KV`, to trade smem for deeper overlap or bigger MMA N-tile.

Ruled out: raising classic occupancy to 2 blocks/SM (smem-bound); UE8M0 (forbidden, and only reproduces production's ~1.6× fake gap); paged path (wrong kernel).

**Decision:** attempt L1+L2 (low-risk, calc_diff-safe) in an isolated fork/task-local build, MEASURE. Escalate to L3 if partial. If empirically <1.10× on any shape after the tractable levers, this analysis is the backbone of the AC6 no-go dossier (the +5 pp MFU lift is blocked by the 1-block/SM latency-hiding wall that the forbidden paths would be needed to move).

## Evidence artifacts
- `results/baseline_sweep.log` (authoritative sweep + result.json)
- `results/ncu_m1024.ncu-rep`, `results/ncu_m1024_run.log` (full sections)
- `results/ncu_m4096.ncu-rep`, `results/ncu_m4096_run.log` (confirmation)
- `results/ncu_driver.py` (isolation driver: exact frozen inputs, single kernel)
