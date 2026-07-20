# AC4/AC6 — Source-path attempts + NO-GO dossier: prefill `fp8_mqa_logits` ≥1.10×

## Summary
A genuine ≥1.10× drop-in speedup of the dense SM100 `sm100_mqa_logits` kernel was **not** achieved. This is a reviewed **NO-GO** for the tractable (no-`_C.so`-rebuild) levers, grounded in AC3's limiter analysis and three empirical negatives below. The candidate therefore falls back to the reference (correct, neutral 1.0×, no regression), which is the harness-sanctioned response when no shape can be won.

## AC4 infrastructure built + validated (this is real, reusable work)
An isolated **DeepGEMM-GLM52 fork A/B harness**, fully task-local, without touching stock `.venv` DeepGEMM:
- `candidate/dg_fork_loader.py` — loads the fork as a **separate module `deep_gemm_experimental`** (own `_C.so` → own process-global `static include_hash` → own JIT cache), the only clean way to A/B a modified kernel against stock *in one process* (the harness times ref+cand in the same process; DeepGEMM freezes `include_hash` per process per kernel type, so re-pointing stock's include path cannot make a modified kernel coexist — verified in source, `kernel_runtime.hpp:126-129`).
- `candidate/kernel/sm100_mqa_logits.cuh` — the one edited header; a symlink overlay shadows only this file, everything else symlinks to the stock fork overlay; the prebuilt `_C.so` is reused (edits are device-side, JIT-compiled at runtime; host launch config unchanged).
- **Validation:** unmodified fork kernel → calc_diff=0 on all M, gate 0.999–1.000× neutral (no pdl/config regression). Distinct module object, distinct `_C`, `-I` confirmed pointing at the task-local overlay.

### Cache-staleness bug found + fixed (important gotcha)
DeepGEMM's `include_hash` cache key does **not** reliably invalidate when only this `.cuh` changes → a stale cubin gets served (a poison edit was silently ignored until the cache was cleared). **Fix:** content-address the JIT cache dir by `sha256(kernel.cuh)` (`dg_fork_loader.py`). Verified with a poison round-trip: poison→calc_diff 0.077 (auto-recompiled), revert→calc_diff 0. **Any fork-kernel result taken before this fix is invalid** (the first "0.999×" reading was a stale stock cubin).

## Empirical attempts (all with the fixed, content-addressed cache; idle GPU 1)
| Attempt | Change (device-side `.cuh`, no rebuild) | M=1024 | M=2048 | M=4096 | verdict |
|---|---|---|---|---|---|
| baseline / unmodified fork | — | 1.000× | 1.000× | 0.999× | neutral (parity) |
| L1+L2 epilogue | 2×16 TMEM load→1 fence; `fmaxf` ReLU folded into FFMA, drop ÷2 | 0.984× | 0.987× | 0.990× | **REGRESS** |
| L3-dev tmem depth | `kNumTmemStages` 3→4 (512 TMEM cols = limit) | 0.957× | 0.966× | 0.971× | **REGRESS** |

All attempts stayed correct (calc_diff=0 — the L2 reduction is bit-identical because ×2 is exact in fp32, and tmem-depth is pure scheduling).

### Why the levers fail (ties back to AC3)
- The epilogue is **not** the bottleneck. My "simplification" actually *increased* instruction count: DeepGEMM's `(x+|x|)` ReLU uses **one packed `__fadd2_rn`**; my `fmaxf` pair is **two scalar FMNMX**. The stock epilogue is already well-tuned, and AC3 showed `math_pipe_throttle` (0.39) is a minor stall behind `wait` (1.13) and `long_scoreboard` (1.03).
- Deepening the TMEM pipeline (`kNumTmemStages`) hurts: it raises TMEM/register pressure without addressing the real limiter (the async-pipeline `wait` is gated by **occupancy**, not MMA-ahead depth). Mirrors the sibling glm52 dsa-prefill result where deeper buffering (`NUM_BUFS=4`) launch-failed.

## Why ≥1.10× is a NO-GO (the occupancy wall)
From AC3 (`results/AC3_floor_ncu_analysis.md`): the kernel is **latency/occupancy-bound**, not MMA-saturated (TC pipe 61–72%, 47% of cycles no-eligible-warp). 1.10× needs **+~5 pp MFU**. The single enabler — more warps to hide the `wait`/`long_scoreboard` latency — is blocked by **occupancy pinned at 1 block/SM**, capped **jointly** by:
- **Registers:** 168/thread × 384 = 64,512 ≈ the 65,536 SM register file → 1 block.
- **Shared memory:** ~220 KB/block, dominated by `smem_kv` = **160 KB** (5 KV stages × 256 keys × 128 B). A 2nd block/SM needs ≤~114 KB; reaching that requires `kv_stages`→1 (no KV double-buffering — destroys the very pipeline that hides KV-load latency). No middle ground exists.

So every in-pipeline lever is a zero-sum trade against smem/registers: deeper overlap needs more smem (unavailable), shallower frees smem but removes the latency-hiding that is already the bottleneck. The device-side levers empirically regress; the host-side launch-config levers (`block_q`/`split_kv`/`num_kv_stages`, requiring a `_C.so` rebuild) fight the identical wall.

The only lever that *would* clear the bar is **UE8M0 prepack** (~1.6×) — but it is **forbidden**: it merely reproduces SGLang's production dispatch and improves nothing real (the harness's frozen baseline caveat exists precisely to reject this fake win).

### Corroboration
Sibling task **glm52 `dsa_prefill_attn`** is a *reviewed NO-GO* for the identical root cause (TC-bound 68–71% SoL, pinned 1 CTA/SM by register+smem walls, deeper buffering launch-fails, isolated fork reproduces stock bit-exact with no headroom). Same GPU, same phase (prefill), same warp-specialized-SM100 kernel family, same wall.

## One caveat (untested avenue) — closed by analysis
The **host-side launch-config rebuild** (edit `sm100_mqa_logits.hpp`/`attention.hpp` for `num_kv_stages`/`block_q`/`split_kv`, rebuild the fork `_C.so`) was not *empirically* run, but it is **provably futile for the binding limiter**, so it does not weaken the no-go:

- The only lever for the +5 pp MFU is raising occupancy (more warps to hide the `wait`/`long_scoreboard` latency). NCU reports occupancy capped at 1 block/SM by **both `Block Limit Registers = 1` AND `Block Limit Shared Mem = 1`** — two *independent* caps.
- **The register cap is inescapable by any launch-config change:** the math warps execute `warpgroup_reg_alloc<kNumMathRegisters=224>` (a hard requirement for the WGMMA + `accum[32]`/`weights[]` epilogue); the kernel reports 168 regs/thread → 168×384 = 64,512 ≈ the 65,536-register file = exactly 1 block. A 2nd block needs ≤ 65,536/(2×384) = **85 regs/thread**, which the 224-register math path cannot meet without catastrophic spills. So even *freeing all shared memory* leaves occupancy reg-pinned at 1 block/SM.
- Launch-config tweaks therefore cannot lift the wall: reducing `num_kv_stages`/`q_stages` frees smem but occupancy stays reg-capped at 1 (and the shallower pipeline removes latency hiding — the `kNumTmemStages=4` proxy already regressed −3.5%); increasing `block_q` needs *more* smem and more registers (worse, likely launch-fail — cf. sibling `NUM_BUFS=4`).

Raising occupancy would require dropping the math-warp register budget below 85 (i.e. a ground-up epilogue rewrite that the tried edits already show is counterproductive) or a 2-CTA-cluster redesign — both far outside a drop-in fork edit. **Conclusion: the no-go is exhaustive for the drop-in scope; a `_C.so` rebuild cannot change it.**

## Artifacts
- `results/baseline_sweep.log`, `results/AC3_floor_ncu_analysis.md`, `results/ncu_m1024.ncu-rep`, `results/ncu_m4096.ncu-rep`
- `results/gate_fork_unmodified.log` (infra parity), `results/gate_edit_v1_fixed.log` (L1+L2 regress), `results/gate_tmem4.log` (tmem-depth regress)
- `candidate/dg_fork_loader.py`, `candidate/kernel/sm100_mqa_logits.cuh` (reverted to stock-identical), `results/test_fork.py`
