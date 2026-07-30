# GLM-5.2 decode `moe_gate_proj` round-2 — CPU audit

Performed before any source change, per the goal's "begin with CPU-only
environment, source, ABI, and negative-evidence audits".

## 1. Environment

| Item | Value |
|---|---|
| Task | `moe_gate_proj_decode_r2` |
| Branch (all three worktrees) | `goal/glm52-hotspot-moe-gate-decode-r2` |
| kernel-harness HEAD at audit | `a7d1f2662b55eca0ecfb98a06ee4011b74ac745d` |
| sglang HEAD at audit | `a68cc538acb98ce02d812f974d3745f7fe78cb47` |
| DeepGEMM HEAD after round-2 work | `f1ab9ab22f65389e41fbb014cc6428d79e04680f` |
| Python | `/home/qinhaiyan/miniconda3/envs/sglang/bin/python` (3.12) |
| torch | 2.11.0+cu130 |
| nvcc | 13.2, V13.2.78 |
| Driver | 610.43.02 |
| GPU | 4x NVIDIA B200, SM 1965 MHz, mem 3996 MHz, L2 132,644,864 B |

Every cache is the launcher's task-local export and nothing else was written:
`SGLANG_DG_CACHE_DIR` / `DG_JIT_CACHE_DIR` / `TRITON_CACHE_DIR` /
`TORCH_EXTENSIONS_DIR` / `CUDA_CACHE_PATH` / `XDG_CACHE_HOME` /
`GLM52_TASK_BUILD_DIR` all under `cache/moe_gate_proj_decode_r2/`.
Every CUDA-initializing command ran through
`glm52-hotspot-goal-runs/with_hotspot_gpu.sh`.

### Disk — a disclosed deviation

The shared root filesystem was at **99% used, 7.86 GiB free** when this round
started, so round 1's builder guard (`refuse below 8 GiB free`) blocked the
build immediately. The consumers are **not this task's to reclaim**:

- `/tmp` holds 13 GiB in 1030 stale `tmpxft_*` nvcc temporaries dated
  2026-07-14 to 2026-07-29, all owned by a **different user** (`claude-lsh`);
  no `nvcc`/`cicc`/`ptxas` process was running, but they are neither mine nor
  deletable, and removing another user's compiler scratch cannot be proven safe;
- `/home/qinhaiyan/.cache/huggingface` holds 16 GiB of the user's model data;
- `/home/qinhaiyan/.cache/uv` holds 3.9 GiB of package cache.

Round 2 of the W13 PTX task recorded the same pressure ("fell from 13 GiB to
under 1 GiB during it ... no unrelated file was deleted"). This round follows
that discipline: **nothing was deleted.** The builder's floor was lowered to
4 GiB with the reason written into the source next to the constant and pinned
by a CPU test, rather than changed silently. Measured footprint of this round's
entire build is **183,079,386 B (0.17 GiB)**; free space after the final build
was 7.4 GiB.

## 2. Source and build identity

One DeepGEMM module is materialized from a clean `git archive` of the pinned
candidate commit and imported by path. The installed
`site-packages/deep_gemm` is **never** patched; the probe asserts at runtime
that `deep_gemm.__file__` resolves under the task-local package root.

| Item | Value |
|---|---|
| base commit | `731e7c7a97d269e4b9f482ea18d0e709a948f293` |
| candidate commit | `f1ab9ab22f65389e41fbb014cc6428d79e04680f` |
| candidate diff SHA256 | `46b2a1866b745056b8a887beda86c174e683f9b5bf055b465bcb11a05756a0e2` (139,337 B) |
| candidate source-tree SHA256 | `0fe61cfaa4eb974909cfefb27a6a913059aa1f19e06b0f84d4864edd229aca7a` |
| `_C.so` SHA256 | `5245def2e3e2193a37d77db537910352702f696a4f59a732476df41e9da63ce8` |
| normalized build plan SHA256 | `2f6587658cce522c0e2b29f232ed1300a353c70e70b9a554e53683151b68dd9f` |
| CUTLASS | `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8` |
| fmt | `553ec11ec06fbe0beebfbb45f9dc3c9eabd83d28` |
| flags | `-fvisibility=hidden -fvisibility-inlines-hidden`, `-Wl,-Bsymbolic` |

The normalized build plan hash **`2f658765…` is byte-identical to the one the
`moe_w13_ptx_r2` round recorded**, which independently confirms this round
compiles the same translation unit with the same plan as the round that
produced the standing candidate.

### Why one module instead of round 1's two

Round 1 built two isolated modules because its stock and candidate arms came
from two different source trees, and C++ symbol interposition let their JIT and
parser statics cross the DSO boundary (`jit_context_duplicate_negative.json`,
`jit_bsymbolic_only_negative.json`). Round 2's comparison has no such
asymmetry: the round-1 survivor, every new identity, and the stock denominator
are all one `w13_config` argument inside a single tree. `w13_config=None`
selects DeepGEMM's own `get_best_config`, i.e. the stock BM128 two-SM path —
the same same-module stock denominator the W2 hotspot lane already uses
(`serving_native/runner.py::_stock_w2_gemm`).

### Baseline port

The round-1 BM16 identity lives on the divergent `moe-w13-decode` lineage,
which this worktree does not descend from. Its three DeepGEMM commits were
cherry-picked and hand-merged against this branch's MoE-W2 BM16 work, which
touches the same files:

`153628a → dc7bed9`, `c8a842d → 29e1baa`, `87e0359 → 8910fce`.

The W13 and W2 hotspot entries are now asserted mutually exclusive on one call.
The round-2 `e29df03` SF-relay-bypass experiment was **not** ported: it is a
known-incorrect identity (synccheck "Barrier error detected. Missing wait.").
Consequence to record: that branch's sixth `w13_config` element means
`DEEP_GEMM_W13_SF_RELAY_BYPASS`, while this branch's sixth element means the SM
budget. **The two branches must not be merged.**

## 3. ABI re-confirmation

Read from the production call site, not restated from an older task:
`sglang/python/sglang/srt/layers/moe/moe_runner/deep_gemm.py`
`DeepGemmRunnerCore._run_masked_gemm` issues exactly one fused gate+up GEMM
under `op_context("moe_gate_proj")`. There is no separate gate launch, so
`moe_gate_proj` and `moe_up_proj` name the same call.

| Tensor | shape | stride | dtype |
|---|---|---|---|
| A (activations) | `(32, 1024, 6144)` | `(6291456, 6144, 1)` | `float8_e4m3fn` |
| A scale | `(32, 1024, 12)` | `(12288, 1, 1024)` | packed int32 UE8M0 |
| B (w13) | `(32, 4096, 6144)` | `(25165824, 6144, 1)` | `float8_e4m3fn` |
| B scale | `(32, 4096, 12)` | `(49152, 1, 4096)` | packed int32 UE8M0 |
| out | `(32, 1024, 4096)` | `(4194304, 4096, 1)` | `bfloat16` |
| masked_m | `(32,)` | `(1,)` | int32, device-resident |

`compiled_dims="nk"`, `disable_ue8m0_cast=True`, decode M 16/32, expected-M
4/5 (M16) and 8/9 (M32), 148 SMs, `tc_util` 100, PDL on. The probe rebuilds
exactly this and records the observed shapes/strides/offsets in its `abi`
block. The deterministic decode masks are copied from
`serving_native/runner.py::_DECODE_MASK_COUNTS`, and a CPU test asserts they
still sum to `decode_m * topk` over 32 experts.

## 4. Negative-evidence audit — what round 2 may not reopen

From `moe_w13_decode` and `moe_w13_ptx_r2`, all closed **by measurement or by a
correctness violation**, not by opinion:

| Route | Why it is closed |
|---|---|
| Epilogue / TMEM store reduction (H1) | Writes are 6,996,992 B of 822.2 MB total traffic = **0.85%**, already at the instruction floor (4 `LDTM.16`, 2 `STSM.16.MT88.4`, 2 `UTMASTG.2D` per block). Removing *all* output traffic cannot reach 3%. |
| BM32 rescue (H3) | In a bytes-bound kernel BM32 strictly *adds* bytes. Its historical 1.028 BA estimator was a real deficit. |
| Terminal cluster-sync refactor (H2a) | 3 `UCGABAR` pairs, each executing once per launch inside ~232,400 SM cycles. Plan precondition unmet. |
| mbarrier arrival-count reduction (H2c) | The 32-lane arrive is already one warp-aggregate SASS instruction; 9 arrives in the whole kernel. Nothing to remove. |
| SF-relay bypass (H2b) | Built, and **incorrect**: `with_sf_full_barriers` is arrived remotely by both CTAs' transposer warps, so it is the cross-CTA data-readiness handshake the `cta_group::2` UMMA depends on. synccheck: missing wait; 1-SM form hangs. |
| BM16 one-SM | Rejected in round 1 at 1.0269–1.0291 across all four expected-M. |

The binding limit, from one NCU capture of the exact survivor at em4:
**126,656 ns; 815,190,016 B read against an irreducible 814,750,000 B;
83.92% of peak sustained DRAM read (6.436 TB/s); tensor pipe 4.57%; 88.6% of
stall samples are memory-arrival waits; zero spills; waves 1.0.** Absolute
ceiling at 100% of peak sustained is 106.3 us, i.e. at most 1.19x.

Round 2 named the only routes it left open: *"a longer contiguous run per
weight row (BLOCK_K above 128 ...), weight reuse across more than one m-block
per expert, or a fusion that avoids re-reading the weights at all."* Audit of
those three against this round's gate:

- **Weight reuse across >1 m-block per expert** is arithmetically unavailable:
  `masked_m` maxes at 9 (M16) and 14 (M32), and `BLOCK_M` is 16, so every
  expert already has exactly one m-block. `BLOCK_M` cannot go below 16 either
  (`DG_STATIC_ASSERT(BLOCK_M % UMMA_STEP_N == 0)`, `UMMA_STEP_N = 16`).
- **Fusion** that folds SwiGLU+quant into the W13 epilogue breaks this round's
  gate by construction: the gate requires the *leaf* to improve, and a fused
  leaf does strictly more work. Round-1 Nsys also bounds the prize — the
  activation/quant node is 6.5–6.9 us of a ~223 us region.
- **BLOCK_K > 128** is an SF-path change: at `gran_k = 128` a wider k-block
  spans several scale groups and rewrites the UTCCP transposer indexing. The
  sibling `moe_up_proj_decode_r2` plan explicitly claims "N-half / epilogue /
  **SF path**" as its lane, and this plan says to coordinate via distinct
  identities. Left to that track, not taken here.

Also noted as weak cross-op negative evidence: an SM-budget change regressed on
`index_q_upproj`. That op is latency-bound rather than bandwidth-bound, so it
does not transfer directly — which is why I1 was measured rather than assumed.

## 5. Harness state

- `testbench/bin/selftest.py`: 24 tasks, 0 problems.
- `serving_native/selftest.py`: 56 fixed workloads OK.
- `serving_native/test_w13_r2_identities.py` (new): 27 tests, all pass.
- `testbench/bin/verify_harness.py` reports `sync_glm52_tasks --check` drift in
  generated `problem.json` / `README.md` under `testbench/tasks/glm52/`. This is
  **pre-existing at HEAD**: `git diff HEAD -- testbench/` is empty for this
  session, whose only working-tree changes are four new `serving_native/` paths.
  Disclosed, not fixed — this round does not own that metadata.
