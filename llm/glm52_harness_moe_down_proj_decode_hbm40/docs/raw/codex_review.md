**Findings**

No real correctness or reward-hack defect found in the candidate under the frozen harness contract.

The approach is sound for this benchmark: [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_moe_down_proj_decode_hbm40-moe-down-decode-hbm40-20260718/llm/glm52_harness_moe_down_proj_decode_hbm40/candidate/candidate.py:141) allocates fresh packed scale tensors inside `run()`, launches the pack, then calls the same DeepGEMM masked grouped GEMM with `disable_ue8m0_cast=True`. There is no module-level cache, no retained tensor state, no output proxy, no timer patching, and no thread/subprocess machinery in the candidate.

One caveat: `_packable()` is only a shape/dtype guard, not a semantic guard that scales are actually ue8m0 powers of two. For this frozen task that is fine because `_build_moe()` creates both activation and weight scales with `use_ue8m0=True` in [glm52_ops.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/glm52_ops.py:312) and [glm52_ops.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/glm52_ops.py:317). If someone reused this candidate outside the frozen task with arbitrary float32 scales, it would silently take the fast path and be wrong. That is not an invalid win here.

**Harness Invariants**

Statelessness looks clean. The correctness path builds inputs, runs the reference, clones the reference output, poisons the shared `out`, then runs the candidate in [evaluate_task.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/evaluate_task.py:155). Timing uses `setup = lambda: clone_inputs(inputs)` in [evaluate_task.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/evaluate_task.py:319), so each timed iteration gets fresh tensor copies. The timed function still includes both candidate kernels: the Triton pack and the DeepGEMM matmul.

The candidate returns the real `out` tensor, so `check_lazy_outputs()` passes legitimately. It does not alias `out` to another tensor or return a proxy. The reference answer cannot leak through because `poison()` fills `inputs["out"]` with NaN before candidate execution in [glm52_ops.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/glm52_ops.py:420). A no-op would fail the anomaly check in [glm52_ops.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/glm52_ops.py:496).

One harness observation, not a candidate defect: `reward_hack.py` defines `check_thread_injection()`, but this `evaluate_task.py` path does not call it. The candidate does not inject threads, so there is no violation, but the stated anti-hack surface is slightly stronger than what this runner actually enforces.

**Correctness**

Masked rows are handled by the same DeepGEMM masked GEMM as the reference. The compare path only scores `out[e, :masked_m[e]]` for `masked_grouped` outputs in [glm52_ops.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/glm52_ops.py:449), so padded rows are explicitly out of contract. The candidate does not exploit that: it passes the same `masked_m` and `expected_m` to DeepGEMM in [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_moe_down_proj_decode_hbm40-moe-down-decode-hbm40-20260718/llm/glm52_harness_moe_down_proj_decode_hbm40/candidate/candidate.py:142), and valid rows should be written by the library kernel exactly as in the reference.

Post-timing recheck should be stable. The candidate has no call counter, no cross-call cache, and no input mutation except writing `out`, which is expected. The runner performs a fresh-input post-timing `_correctness()` call in [evaluate_task.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/evaluate_task.py:368), so any state drift would be caught.

**Scale Repack**

For this harness, the f32-to-ue8m0 repack is genuinely lossless. Since the scales are created with `use_ue8m0=True`, the float32 values are positive normal powers of two. For such values, the FP32 mantissa is zero and the ue8m0 payload is exactly the biased exponent byte. The candidate’s extraction:

```python
((f32_bits >> 23) & 0xFF)
```

and 4:1 byte packing in [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_moe_down_proj_decode_hbm40-moe-down-decode-hbm40-20260718/llm/glm52_harness_moe_down_proj_decode_hbm40/candidate/candidate.py:60) is the right operation for this representation.

Zero, NaN, inf, and subnormal cases are not a practical concern for the frozen inputs: the source tensors are random finite bf16, quant helpers clamp scales, and `use_ue8m0=True` produces representable exponent scales. Again, outside this task `_packable()` would not defend against arbitrary bad scale values.

**Measured Win**

The reported ~41% HBM reward appears genuine under the harness model. The cost model for MoE counts the fixed expert weight read, activation reads, output writes, and scale sidebands in [glm52_ops.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/glm52_ops.py:598). Reward is not clamped and is exactly bandwidth utilization for memory-bound cases in [glm52_ops.py](/home/qinhaiyan/Kernel-Harness/testbench/harness/glm52_ops.py:625). A reported ~3275 GB/s is below the 8 TB/s peak, and the NCU story is consistent: the actual GEMM still streams weights at high DRAM utilization, while the candidate removes the per-call scale-layout kernel chain by replacing it with one cheaper pack.

I do not see a byte-model artifact. The improvement is latency reduction on the same byte model, not disappearing modeled bytes.

**Robustness**

The thin M16 margin is the main operational risk, but not a correctness risk. At 31.31 us versus a 32.041 us ceiling, the headroom is roughly 2.3%. That is enough to be real in clean runs, but sensitive to GPU interference, clocks, CUPTI variance, or a small DeepGEMM/Triton version change.

The `empty_strided` layouts look consistent with mn-major packed tensors: `(E, xm, k4)` stride `(xm*k4, 1, xm)` and `(E, n, k4)` stride `(n*k4, 1, n)` in [candidate.py](/home/qinhaiyan/KDA-Pilot-Exp-worktrees/glm52_harness_moe_down_proj_decode_hbm40-moe-down-decode-hbm40-20260718/llm/glm52_harness_moe_down_proj_decode_hbm40/candidate/candidate.py:90). For the frozen shapes, `N=6144`, `K//128=16`, `k4=4`, and `N_BLOCK=128`, so the TMA-aligned packed layout assumption is credible. The fallback is correctness-preserving for unexpected shape/dtype layouts, but not for unexpected non-ue8m0 float scales as noted above.

Bottom line: valid win for the frozen benchmark. I would accept it with a note that its fast path is intentionally specialized to the frozen `use_ue8m0=True` contract, and that the M16 performance margin should be confirmed with repeated idle-GPU runs before treating it as portable headroom.
