# GLM-5.2 fusion campaign — `norm_quant_gate_prefill`

Round 1 · task `norm_quant_gate_prefill` · branch `fusion/glm52-norm_quant_gate_prefill` · B200 sm_100
Kernel-Harness worktree: `/home/qinhaiyan/glm52-fusion-goal-runs/worktrees/norm_quant_gate_prefill`
Task dir: `/home/qinhaiyan/glm52-fusion-goal-runs/worktrees/norm_quant_gate_prefill/testbench/tasks/glm52/norm_quant_gate_prefill`

---

## §0 Interface and workload — read this before changing any source

**This task is a REGION, not a leaf.** The measured unit is three stock kernels
in production order:

```
sgl_kernel.fused_add_rmsnorm(hidden, residual, norm_weight, eps)     # in-place on BOTH
  -> sglang_per_token_group_quant_fp8(hidden, 128,
         column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True)
  -> deep_gemm.fp8_gemm_nt((x_fp8, x_scale), (w_fp8, w_scale), out)
```

That is literally what `deepgemm_w8a8_block_fp8_linear_with_fallback` runs
(`sglang/srt/layers/quantization/fp8_utils.py:821`). Consequences you must
internalise:

* **`BASELINE_CAVEAT`'s ~1.6x null line DOES NOT APPLY to this task.** For the
  12 legacy GEMM/MoE tasks the reference is deep_gemm's slow f32-scale path and
  a sub-1.6x "win" means nothing. Here the reference *is* production. **Any
  speedup on this task is a speedup over production.** Do not re-derive the
  packed-UE8M0 dispatch and call it a win — it is already the baseline.
* Consuming GEMM: **moe_gate_proj / W13 lane (post-attention residual site)**, K=6144, N=2048. Shapes: **M=1024, 2048, 4096**.
* `run(inputs)` **MUST return the tuple `(out, residual)`**. Both are gated. The
  updated residual feeds the next decoder layer, so a correct projection
  computed from a wrong residual is a production bug and fails here.
* `fused_add_rmsnorm` updates `hidden` **and** `residual` in place. The harness
  rebuilds both every timed iteration (`clone_inputs` in `setup()`, outside the
  timed window), so an in-place candidate is safe and is the intended design.
* The fp8 activation and its packed int32 UE8M0 scale are **internal** to the
  region. The byte model deliberately excludes them because a fully fused
  candidate never spills them to HBM. That spill is the fusion opportunity.

Start from `./run.sh --describe` and read `problem.json`. Never restate a shape
or a tolerance in your own code — `testbench/harness/glm52_ops.py` owns them.

---

## §1 The measured ceiling — established BEFORE this goal was launched

This campaign exists because the 2026-07 operator campaign burned ~18% of its
effort on targets that were set before anyone measured whether they were
reachable. That is not repeated here. The following were measured on an idle
B200 (GPU0) on 2026-07-31, under the harness's own protocol, and they bound
what you can achieve.

### 1.1 The stock region, eager vs CUDA graph

| shape | harness eager span | CUDA-graph replay | **eager tax** |
|---|---:|---:|---:|
| M=1024 | 107.20 us | **36.72 us** | 66% |
| M=4096 | 118.10 us | **90.93 us** | 23% |

**66% of what the harness gate measures at this task's binding shape is
host-submission gap, not device work.** The three stock kernels are separated by
Python wrapper time (tensor allocation inside
`sglang_per_token_group_quant_fp8`, deep_gemm dispatch), and the CUPTI metric is
`max(kernel.end) - min(kernel.start)`, a **span**, so those gaps are inside the
number.

### 1.2 What that means for you — the central trap of this task

A fusion that merely collapses three launches into fewer will show a **large
eager win that is mostly reclaimed host gap**. This exact collapse is documented
on this machine: `fused_qkv_a_proj` measured **1.174x / 1.091x / 1.115x eager**
and **1.015x / 1.005x / 1.010x under CUDA-graph replay**
(`sglang-infini-kernel-moe-e2e/glm52_opt/sglang_integration_cuda_graph_replay_analysis_zh.md`).

Production decode runs under CUDA graph. **An eager-only win is not a win.**

### 1.3 Device-side headroom, honestly

Under graph replay the region costs ~37-91 us. Independent
measurement puts the norm+quant leaf at ~5.8 us (decode) against a ~1.84 us
single-kernel launch floor, and per-graph-node replay overhead on this box has
been measured at roughly 5 us/node. So collapsing 3 graph nodes -> 2 is worth
roughly one node, and 3 -> 1 (folding norm+quant into the GEMM prologue) roughly
two. That is the real lever and it is where your effort belongs.

---

## §2 Gates — a candidate is promotable only if ALL of these hold

1. **Correctness.** `./run.sh` exits 0 or 1 with `correct: true` on **every**
   shape, `calc_diff` within tolerance, and the post-timing recheck passing.
   Returning `(out, residual)` is part of the contract.
2. **Harness eager gate**: `geomean_speedup >= 1.12` with **no regressed shape**.
   This is necessary, **not sufficient** — see §1.2.
3. **CUDA-graph containing-region gate**: `>= 1.08x` vs the stock region
   under graph replay, on the **binding (worst) shape**, measured with
   **paired interleaved A/B** (ratio per index, not independent quantiles),
   >= 3 series, and reported as the **worst** of {pooled, order-balanced,
   AB-median, BA-median}. Build this measurement yourself; the harness gate does
   not do it for you.
4. **Two physical GPUs.** Reproduce the graph-region result on a second B200.
5. **Identity gate before timing.** For any compiled artifact, record the cubin /
   PTX / SASS SHA-256 and the launch geometry, and prove the binary you timed is
   the one you claim. Configuration names and source comments are not proof.
6. **No global-state leak.** If you touch `deep_gemm.set_pdl` / `set_num_sms` or
   any process-global, save and restore it in a `finally`. A leak contaminates
   the reference timing and invalidates the whole run.

Report `speedup_vs_production` plainly. There is no strawman denominator on this
task, so there is nothing to discount — but equally, nothing to hide behind.

---

## §3 Budget and scope

* **At most 3 material identities.** An identity is a distinct mechanism, not a
  re-tune of the same one. A tile/knob sweep over an already-measured mechanism
  is not a new identity and is not a good use of the budget.
* Stop early and report if a measured floor closes the gap: the moment
  `sum(measured_floors) > ceiling`, the search is over and that is a **result**,
  not a failure.
* In scope: Triton, CUDA C++, inline PTX, and folding norm+quant into the GEMM
  prologue. Out of scope: modifying installed packages, changing the frozen ABI,
  caching anything across calls, and touching any other task's worktree.
* Prior negative evidence you must not re-derive:
  - Hand-rolled FP8 GEMMs lose catastrophically to DeepGEMM here (measured
    0.20-0.25x, and one CUDA attempt at 120-150x slower). Do not write your own
    GEMM; fuse **around** `deep_gemm.fp8_gemm_nt`.
  - Re-deriving the packed-UE8M0 scale layout is the baseline, not a win.
  - `moe_swiglu` proved that an activation-only kernel cannot move this class of
    region when the GEMMs are frozen: its leaf won 1.51-1.64x and its region
    stalled at 1.017-1.020x. Fusing a node **out of the serial chain** is the
    only lever that beats that; that is what this task asks for.

---

## §4 Disposition — end honestly

Terminal states, in the campaign's standard vocabulary:

* `production-win` — clears every gate in §2 including graph-region on two GPUs.
* `external-acceptance-candidate` — clears correctness and the graph-region gate
  but cannot be defaulted on (e.g. needs checkpoint-backed TP8/DP8/EP8
  acceptance, which is not available on this host). Keep production default off.
* `no-replacement` — does not clear. **This is a first-class result** when it
  comes with a measured floor that explains why. Write the floor down.

Write your evidence to `/home/qinhaiyan/glm52-fusion-goal-runs/tasks/norm_quant_gate_prefill/evidence/` and commit source, tests, and
negative results to this task's branch. Do not push. Do not modify any other
worktree. Record the final state in
`/home/qinhaiyan/glm52-fusion-goal-runs/states/norm_quant_gate_prefill.state`.
