# index_score_prefill_ptx_r1 — FINAL REPORT

**Disposition: `no-replacement`. Production default unchanged (stock DeepGEMM).
SGLang net diff is empty.**

Two PTX/SASS identities were built on the SM100 DeepGEMM ragged MQA-logits
kernel (`sm100_mqa_logits`, the `Indexer._get_topk_ragged` →
`deep_gemm.fp8_mqa_logits(clean_logits=False)` leaf) and measured at the locked
M4096-balanced prefill fixture on **two different B200s across two leases**, in
both the eager and CUDA-graph lanes. Both are **bit-exact**. Neither clears the
plan's ≥1.03 floor: the better of the two peaks at **1.0268×**, and the
containing region it implies is **≈1.008×**.

## What was measured

Locked fixture — goal-17's "Official balanced TP8/DP8 prefill lane": 8 requests,
`extend_lens=[512]*8`, `seq_lens=[8192]*8` ⇒ **M = 4096 query rows, N = 65536
ragged KV**, `clean_logits=False`, ragged `ks`/`ke` built exactly as
`_cal_indexer_k_start_end` does. Instantiation
`sm100_mqa_logits<false,32,128,false,4,256,3,5,148,128,256,float,float>`.

One arm per worker process, own JIT cache, order-balanced forward+reverse
sweep, 3 series per pass. Every arm proved its binary by comparing the JIT's
cubin SASS against a CPU-compiled reference for that arm.

| | lease A — `GPU-5b9be10b` | lease B — `GPU-30b619de` |
|---|---|---|
| | eager (6 series) | eager / graph (3 series each) |
| stock | 126.24 µs | 123.11 µs / 122.27 µs |
| **v1** (one `tcgen05.wait` per token) | **0.9953×** (worst 0.9731) | **0.9967×** (worst 0.9961) / **0.9875×** (worst 0.9754) |
| **v2** (two-token TMEM staging) | **1.0228×** (worst **0.9913**) | **1.0268×** (worst 1.0252) / **1.0258×** (worst 1.0244) |
| `diag_noreduce` *(invalid by design)* | *1.2801×* | *1.2837× / 1.2810×* |

Bit-exact: v1 ✓, v2 ✓, and **stock against itself across processes** ✓ (sha256
of the logits restricted to the in-range `[ks, ke)` span — outside it
`clean_logits=False` leaves documented don't-care bytes the top-k re-masks).
Stock spans 126.12–126.35 µs over six series in two processes on lease A: a
±0.09 % band, so the sub-floor readings are not noise.

The two B200s are **not interchangeable** (stock 123.11 vs 126.24 µs, 2.5 %
apart), which is why every ratio above is computed within its own lease.

## Why it stops here — the ceiling is measured, not argued

`diag_noreduce` deletes the entire 32-head ReLU + weighted-sum epilogue (keeping
every TMEM value live via a zero-instruction `asm`) and the kernel still runs at
**95.9–98.6 µs**. So the FP32 epilogue — the only part either identity can
touch — is worth **21.9–25.3 % of the leaf**, and **1.28× is a hard ceiling on
any epilogue change**, reachable only by computing nothing.

The remaining ~78 % is the UMMA + TMEM-load + store + barrier skeleton, whose
shape is fixed host-side inside `_C.so` (`block_qh=128`, `block_kv=256`,
`SPLIT_KV = kNumMathWarpGroups × 128`, `num_kv_stages=5`, 128+256 threads).

And the reduction is already at the fp32 ISA floor: **one instruction per head**
— one `FADD2` with an `|·|` operand modifier per two heads for the ReLU, one
`FFMA2` per two heads for the weighted accumulate. DeepGEMM's own bf16 reduce
path (`cvt_relu_bf16x2_f32` + `__hfma2`) is also one instruction per head, so it
is not a hidden speedup, and it is not bit-exact.

**v1 was refuted on CPU before any GPU time was spent.** ptxas already
software-pipelines this epilogue — the eight `LDTM.x16` are hoisted and
interleaved into the `FADD2`/`FFMA2` stream, and `fence_view_async_tmem_load()`
lowers to scoreboard waits on the consuming instruction rather than a standalone
barrier. Static SASS across stock/v1/v2 is identical in `LDTM` (8), `FADD2` (68),
`FFMA2` (64) and every `SYNCS.*`; v1's whole effect is removing 8 `NOP`s. The
device then measured what the SASS predicted.

## Why the region gate could not be rescued

Containing region = the score stage `Indexer._get_topk_ragged`: Triton K+scale
gather → `fp8_mqa_logits` → paged top-k transform. goal-17's Nsys on the same
unchunked fixture: gather 5.632 µs, **MQA 111.840 µs**, top-k 175.872 µs — the
leaf owns **38.1 %**.

A candidate that changes only the leaf gives
`region = 1 / (s/leaf + (1−s))`, which is **strictly below `leaf`** for `s < 1`:

| | leaf | implied region |
|---|---:|---:|
| v2 as measured | 1.0268 | 1.0096 |
| required for region ≥ 1.03 | **1.0827** | 1.0300 |
| hard ceiling (epilogue deleted, illegal kernel) | 1.2801 | 1.0891 |

No region measurement can rescue a leaf that is itself under the floor, because
the region only adds unchanged work. Plan hypothesis 2 — "one split/epilogue
identity **only if (1) is region-limited with headroom**" — is therefore not
triggered: (1) is *leaf*-limited. The plan's own gate says stop.

## What this round did unlock

Both prior rounds declined PTX for the same stated reason, and it was a tooling
blocker rather than a physics one:

> "the installed cubin also lacks line information, so inventing a source edit
> would not satisfy the source-evidence rule" (goal-17)

That is no longer true. DeepGEMM **JIT-compiles this kernel from headers**, so
`DG_JIT_WITH_LINEINFO` / `DUMP_PTX` / `DUMP_SASS` / `PTXAS_VERBOSE` all apply,
and `deep_gemm._C.init(root, cuda_home)` re-points the JIT include root **without
patching the installed package**. This round therefore produced the first
generated-binary evidence for this kernel: 168 registers, 0 spills, 0 stack,
9 barriers (reproducing goal-17's NCU register reading exactly, and equal to the
`__launch_bounds__(384,1)` ceiling), plus a full SASS diff per arm — all obtained
CPU-only, before any lease.

It also documents a **fail-open trap** for anyone repeating this: DeepGEMM
memoises the JIT include hash in a process-static
(`csrc/jit/kernel_runtime.hpp:123-126`), so re-`init`-ing to a second include
root inside one process silently reuses the first arm's cubin. An in-process A/B
would have reported "candidate == stock" while never running the candidate.

## Named, untried lever for a future round

The measured ceiling (1.28× leaf ⇒ 1.089× region) is **above** the gate, so this
kernel is not closed — it is this round's identity budget that is exhausted. The
epilogue's *instruction count* is at its floor, so the only remaining lever is
**overlap**: `kNumTmemStages` is 3 against 2 math warpgroups, i.e. exactly one
spare stage, and because ptxas sinks the loads into the arithmetic the last
`LDTM` lands ~84 % through the epilogue, holding the stage and blocking the MMA
warp. Raising it to 4 is device-side-only and appears to fit: TMEM would be
4 × 128 = 512 columns, exactly the `kNumTmemCols <= 512` cap, and the 32 extra
barrier bytes can be funded from the ~500 B of dead `alignas(512) smem_sf_q`
padding that the FP8 path never touches — so the struct still fits the 221,696 B
the host allocates. That is a genuinely different mechanism from either identity
here (v2 moved the release from ~84 % to ~50 % and bought 2.7 pp of the 28 pp
available), it carries real corruption risk, and it needs its own round.

## Honest limitations

- The containing region was **bounded analytically, not re-measured**, from
  goal-17's Nsys shares on the identical fixture. That is sound only because
  `region < leaf` strictly and the leaf already fails; it would not be
  sufficient to *claim* a win.
- Only the balanced M4096 lane was measured. The chunked/mixed lanes were not,
  because they cannot turn a sub-floor leaf into a passing one — goal-17 already
  showed the mixed lane's apparent gain is a host-side chunk-scheduling artefact
  that dies in every containing region, and that is inherited, not re-litigated.
- `diag_noreduce` is numerically invalid by construction and is never a
  candidate; it appears only as a floor measurement.
- TP8/DP8/EP8 acceptance is unreachable on this host (4 B200s, config-only
  checkpoint), but it is moot: the candidate fails its own micro-gate.

## Compliance

- **Identities: 2** (`…mqa_v1`, `…mqa_v2`), within the plan's ≤2. Both bit-exact,
  both measured on two GPUs.
- **Never patched**: installed `deep_gemm`/`sglang` packages, historical
  goal-run worktrees, sibling worktrees. Both A/B include roots are derived from
  the installed headers into the task-local cache.
- **SGLang unchanged** — no registry entry was added, because registering a
  candidate that fails its own gate would misrepresent it. Production keeps stock
  in both phases; "default off" is structural here (the identity exists only as
  an opt-in JIT include root, not as a code path).
- **GPU**: every CUDA-initializing command ran through `with_hotspot_gpu.sh`;
  one exit-75 was honoured by continuing CPU work and retrying, never bypassed.
  `gpu.uuid` recorded per arm.
- **Disk**: this task's total cache footprint is **4.8 MB**. Host free space fell
  9.4 → 7.9 GiB during the session from concurrent sibling goal sessions, not
  from this task; no other task's cache was deleted (preserve unrelated work).
- **Tests**: 13 CPU contracts green
  (`serving_native/test_index_score_prefill_mqa.py`) — generator reproducibility
  and header pinning, identity diffs confined to the math-warp epilogue, include
  roots pristine/one-file, diagnostic non-promotable, and the disposition
  classifier (below-floor ⇒ `no-replacement`, not `invalid`; one sub-floor series
  withholds a win; non-bit-exact ⇒ `invalid` even when fast).
- **Local commits only**, on `goal/glm52-hotspot-index-score-prefill` in the
  deepgemm and kernel-harness worktrees. Nothing pushed; no remote state touched.
