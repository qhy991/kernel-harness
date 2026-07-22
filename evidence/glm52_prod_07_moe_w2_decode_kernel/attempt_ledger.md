# Production W2 decode attempt ledger

Date: 2026-07-22

> **Draft status:** GPU measurements have not yet been entered. Every pending
> field below must be replaced from a persisted raw artifact before this ledger
> supports a production-win or no-replacement disposition.

## Frozen measurement identity

The production leaf is SGLang's
`grouped_gemm_nt_f8f8bf16_masked` call for W2, reached after DeepEP dispatch,
fused W13, and fused SwiGLU plus packed UE8M0 quantization. The rank-local
tensor ABI is FP8 activation `[32,1024,2048]`, packed int32 activation scale
`[32,1024,4]`, FP8 W2 weight `[32,6144,2048]`, packed int32 weight scale
`[32,6144,4]`, and BF16 output `[32,1024,6144]`. The complete source trace and
deterministic masks are in [`reachability.md`](reachability.md).

Two scheduling-hint sets are intentionally kept distinct:

| Local decode bucket | Plan workload | Plan `expected_m` | Current-source probe | Current-source `expected_m` |
|---|---|---:|---|---:|
| M16 | `moe_w2_grouped_decode_m16` | 4 | `moe_w2_grouped_decode_m16_current_source_m5` | 5 |
| M32 | `moe_w2_grouped_decode_m32` | 8 | `moe_w2_grouped_decode_m32_current_source_m9` | 9 |

Current DeepEP source adds one full expert denominator before integer division,
which gives 5/9 for exactly divisible EP8 traffic. The fixed plan workloads
remain 4/8; neither set is silently renamed. `expected_m` is a scheduling hint,
while `masked_m` is the per-expert work count.

## Attempt 0 — lock reachability and dependency provenance

- **Hypothesis:** the plan's leaf is still the production routed-expert W2 call
  and uses the packed int32 UE8M0 ABI.
- **Evidence:** static tracing reaches
  `DeepGemmMoeRunner -> grouped_gemm_nt_f8f8bf16_masked ->`
  `deep_gemm.fp8_m_grouped_gemm_nt_masked`; the SGLang input path asks DeepEP
  for rounded packed UE8M0 scales on Blackwell.
- **Dependency delta:** none. The repository requires `sgl-deep-gemm==0.1.4.post1`;
  measurements resolve an isolated post1 overlay rather than modifying the
  shared venv. Wheel, extension, target device source, source commit, and
  submodule hashes are frozen in
  [`stock_deep_gemm_provenance.json`](stock_deep_gemm_provenance.json).
- **Known limitation:** post1's grouped-masked Python API does not expose
  `enable_overlap`, `max_block_n`, or `signal`. Current Blackwell routed W2 has
  down-GEMM/combine two-stream overlap disabled, so the exact non-overlap leaf
  remains reachable, but this package cannot certify an overlap-enabled lane.
- **Decision:** retain the exact leaf workloads and stock package overlay for
  measurement. This is source/ABI evidence, not runtime or performance proof.
- **Rollback point:** no production implementation was changed.

## Attempt 1 — DeepGEMM alignment portfolio

- **Hypothesis:** all production test-mask counts are at most 14, so masked-only
  BM16 can remove padded activation/tensor-core/epilogue work relative to stock
  BM128 without increasing this workload's one-M-tile-per-expert CTA count.
- **Baseline evidence:** `PENDING(three uncontended paired stock controls and
  runtime-selected config for all four named workloads)`.
- **Exact delta:** the prepared isolated experiment compares DeepGEMM alignment
  values 16, 32, 64, 96, and stock 128 without changing tensor data, valid rows,
  recipes, or overlap work.
- **Expected low-level effect:** BM16 should preserve 1536 CTA tiles, 11
  scheduler iterations on 148 SMs, and a 56-tile last wave while changing
  UMMA-N from 128 (stock) to 16 and reducing padded M work; the generated
  config, TMA traffic, registers, PTX, and SASS remain runtime/profile gates.
- **Correctness:** `PENDING(pre-timing and fresh-input post-timing checks with
  separately allocated, NaN-poisoned outputs)`.
- **Paired result:** `PENDING(profile/moe-w2-*/analysis/microbench/*.json and
  paired_alignment_summary.{json,csv,md})`.
- **Profiler delta:** `PENDING(Nsight Systems, Nsight Compute, ptxas, PTX, and
  SASS artifacts)`.
- **Risk:** alignment selection is process-global DeepGEMM state. It is suitable
  for an isolated falsifiable experiment, not a serving dispatch mechanism.
- **Decision:** `PENDING`. No alignment is enabled in SGLang.
- **Rollback point:** stock alignment/config selection (128).

## Attempt 2 — evidence-directed kernel or SM variant

- **Source diagnosis before device profiling:** in the pinned SM100 grouped-masked
  heuristic, `expected_m` does not select among layouts. For these masks every
  expert is nonempty and the maximum count is 14, so BM16/32/64/96/128 all
  schedule one M tile per expert: `32 * (6144/128) = 1536` CTA tiles, 11
  static-stride iterations on 148 SMs, and a 56-tile final wave. The 4/5 and
  8/9 hints therefore cannot change code or tile count by themselves.
- **Ranked portfolio:** (1) exact masked BM16, now included in Attempt 1; (2)
  a header-only BM32 dynamic effective-M tail in
  `deep_gemm/include/deep_gemm/scheduler/gemm.cuh`; (3) exact local SM
  reservation only if region overlap evidence supports it; (4) cluster-N=1
  only if NCU shows cooperative-cluster synchronization dominates; and (5)
  static-M compilation as a low-upside constant-folding probe. A CLC rewrite
  is rejected before implementation because the equal-cost workload already
  supplies more than ten waves.
- **Static oracle contract if a source candidate is justified:** require SM100
  with 148 SMs; masked 1D1D E32/slab1024/N6144/K2048; packed int32 UE8M0
  scales; no accumulation, recipe, or overlap; and SGLang decode W2 pairs
  `(forward_m,expected_m)=(16,4),(16,5),(32,8),(32,9)`. Never dispatch from a
  host read of `masked_m`. Unsupported ABI, topology, recipe, overlap, or M
  stays on stock.
- **Exact source/config delta and reproducible build:** `PENDING(profile-backed
  selection; no source overlay is built speculatively)`.
- **Correctness, paired distribution, profiler, and PTX/SASS delta:** `PENDING`.
- **Risk and decision:** BM16 reloads the full B tile when a live expert has
  17--32 rows, so the edge suite now includes 15/16/17 in addition to the
  original boundaries. No source variant or SM reservation is enabled without
  measured support.
- **Rollback point:** isolated stock post1 overlay.

## Containing-region and serving acceptance

| Gate | Raw artifact | Status |
|---|---|---|
| Single-B200 exact leaf, plan 4/8 | `PENDING` | PENDING |
| Single-B200 exact leaf, current source 5/9 | `PENDING` | PENDING |
| CUDA Graph repeated replay | `PENDING` | PENDING |
| TP4/DP4/EP4 diagnostic | `PENDING` | PENDING; diagnostic only |
| TP8/DP8/EP8 dispatch -> W13 -> SwiGLU+quant -> W2 -> combine | external lane | BLOCKED on this four-GPU host |
| Eight-rank SGLang end-to-end comparison | external lane | BLOCKED on this four-GPU host |

No four-rank result may be relabeled as eight-rank evidence. Until a candidate
passes every required gate, the goal has no enabled production bucket and the
stock SGLang path remains the rollback.
