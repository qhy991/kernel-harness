# index_score_prefill_ptx_r1 — the two identities, and what they measured

## How a candidate is installed (no package is patched)

DeepGEMM JIT-compiles `sm100_mqa_logits` at run time from
`<library_root>/include`, and `deep_gemm._C.init(library_root, cuda_home)` is
re-exported to Python. An identity is therefore installed by pointing the JIT at
a different include root. Two roots exist per arm
(`glm52_index_score_prefill/dg_include_tree.py`):

* **stock** — `include/deep_gemm` copied byte-for-byte from the *installed*
  package (`cute`/`cutlass` symlinked), asserted file-by-file to be pristine.
* **identity** — the same tree with exactly one path replaced,
  `impls/sm100_mqa_logits.cuh`. Any other difference aborts.

Deriving both roots from the installed headers (never from this worktree) keeps
the worktree's unrelated MoE-W2 drift out of both arms.

### The fail-open trap this design had to avoid

`LaunchRuntime::generate` memoises the include hash in a **process-static**
(`csrc/jit/kernel_runtime.hpp:123-126`), so re-`init`-ing to a second root
*within one process* leaves the JIT cache key unchanged and silently re-runs the
first arm's cubin. An in-process A/B would have reported "candidate == stock"
without ever running the candidate. Each arm therefore gets **its own worker
process and its own `DG_JIT_CACHE_DIR`**, all inside one lease on one GPU, and
each arm proves its binary: the SASS of the cubin the JIT produced is compared
instruction-for-instruction against the CPU-compiled reference for that arm, and
a mismatch aborts rather than reporting a number. All arms passed that check.

## The identities

Generated from the installed header by pinned exact-match replacement
(`make_variants.py`; the stock sha256 is asserted and each anchor must match
exactly once), so the diff *is* the specification.

**`infini_kernel_glm52_index_score_prefill_mqa_v1`** — 12 diff lines.
For `kNumHeads == 32`, issue both TMEM half-loads and then a single
`tcgen05.wait::ld`, which is what the `kNumHeads == 16` branch already does;
stock waits after each half.

**`infini_kernel_glm52_index_score_prefill_mqa_v2`** — 84 diff lines.
For `kNumHeads == 32`, stage the `BLOCK_Q = 4` tokens two at a time: four TMEM
half-loads behind one wait, and `empty_tmem_barriers[stage]` released after the
final pair's loads. This moves the TMEM-stage release from ~84 % of the way
through the epilogue to ~50 %, which is the only device-side lever on the
MMA↔epilogue overlap that does not require host-side changes.

**`diagnostic_noreduce`** (never promotable, numerically wrong on purpose) —
deletes the 32-head ReLU + weighted reduction while keeping every TMEM value
live through a zero-instruction `asm` constraint. It measures the
UMMA + TMEM + store floor.

Both identities keep every load, destination register, per-token reduction and
store order unchanged, so both are bit-exact by construction — and were measured
to be.

## v1 was refuted on CPU, before any GPU time

ptxas already software-pipelines this epilogue: the eight `LDTM.x16` are hoisted
out of order and interleaved into the `FADD2`/`FFMA2` stream (e.g.
`LDTM.x16 R4, tmem[UR6+0x30]` issues between two `FADD2`s of the *previous*
token), and `fence_view_async_tmem_load()` lowers to scoreboard waits on the
consuming instruction, not a standalone barrier. Static SASS over stock/v1/v2 is
identical in `LDTM` (8), `FADD2` (68), `FFMA2` (64) and every `SYNCS.*` count;
v1's entire effect is the removal of **8 `NOP`s**. The GPU then measured what the
SASS predicted.

## Measured — one lease, one B200 (`GPU-5b9be10b-…`), locked M4096-balanced fixture

M = 4096, N = 65536, 8 requests × extend 512 / context 8192, `clean_logits=False`.
Arms visited in an order-balanced sequence (forward then reverse), 3 series × 30
reps each pass, 6 series per arm.

| arm | per-series µs | median µs | median ×stock | **worst series ×** | bit-exact |
|---|---|---:|---:|---:|---|
| stock | 126.20 126.32 126.27 126.12 126.35 126.21 | 126.24 | 1.0000 | 0.9991 | — (self-check ✓) |
| **v1** | 126.82 129.72 129.21 126.71 126.86 126.78 | 126.84 | **0.9953** | 0.9731 | ✓ |
| **v2** | 123.47 123.84 127.34 123.19 123.38 122.76 | 123.43 | **1.0228** | **0.9913** | ✓ |
| diag_noreduce | 98.64 99.45 98.56 98.60 98.60 100.95 | 98.62 | *1.2801* | 1.2505 | n/a (invalid by design) |

Bit-exactness is a sha256 of the logits restricted to the in-range `[ks, ke)`
region — outside it `clean_logits=False` leaves documented don't-care bytes that
the downstream top-k re-masks, so comparing them would fail a correct identity.
All three real arms produced the identical digest, including **stock against
itself across two separate processes**, which is what makes the cross-process
comparison legitimate.

Measurement stability: stock spans 126.12–126.35 µs across six series in two
processes, a **±0.09 %** band.

## The ceiling, and why it is the whole story

`diag_noreduce` deletes the entire FP32 epilogue and the kernel still takes
98.62 µs. So:

* the FP32 epilogue is worth **27.62 µs of 126.24 µs = 21.9 %** of the leaf;
* **1.2801× is a hard ceiling** on *any* change to that epilogue — and it is
  only reachable by computing nothing.

That also corrects the pre-measurement roofline estimate in `01_…md`, which put
the epilogue at ~528 cycles/unit (≈61 µs) fully exposed. It is not: roughly 55 %
of it is already hidden behind the MMA/TMA skeleton. The remaining 78 % of the
kernel is the UMMA + TMEM-load + store + barrier skeleton, which no epilogue
identity can touch, and which itself only reaches 62 % of FP8 peak.

The reduction is already at the fp32 ISA floor — one `FADD2` with an `|·|`
operand modifier per two heads for the ReLU, one `FFMA2` per two heads for the
weighted accumulate, i.e. **one instruction per head**. DeepGEMM's own bf16
reduce path (`cvt_relu_bf16x2_f32` + `__hfma2`) is also one instruction per head,
so it is not a hidden speedup either — and it is not bit-exact.

## What the gate needs versus what exists

The containing region for this leaf is the score stage
`Indexer._get_topk_ragged` = Triton K+scale gather → `fp8_mqa_logits` → paged
top-k transform. goal-17's Nsys of the same unchunked fixture: gather 5.632 µs,
MQA **111.840 µs**, top-k 175.872 µs — the leaf owns **38.1 %** of the region.

A candidate that changes only the leaf satisfies
`region = 1 / (s/leaf + (1-s))`, which is **strictly below `leaf`** for any
`s < 1`. Therefore:

| | leaf | implied region |
|---|---:|---:|
| v2, measured | 1.0228 | 1.0084 |
| leaf required for region 1.03 | **1.0827** | 1.0300 |
| hard ceiling (epilogue deleted, illegal) | 1.2801 | 1.0891 |

v2's leaf (1.0228 median, **0.9913 worst series**) fails the ≥1.03 leaf floor
outright, and the region it implies (1.0084) is further below it. No region
measurement can rescue a leaf that is itself under the floor, because the region
contains unchanged work.

Plan hypothesis 2 ("one split/epilogue identity **only if (1) is region-limited
with headroom**") is therefore not triggered: (1) is *leaf*-limited, not
region-limited. The plan's own gate says stop here.
