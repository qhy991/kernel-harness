# Task 13 final report: indexer WK/weights prefill

## Result

Terminal disposition is **`no-replacement`**.

| Route | Correctness | Exact cubin topology | Leaf gate | Complete region gate | Decision |
| --- | --- | --- | --- | --- | --- |
| A0 stock identity | pass | stock | forced non-win | forced non-win | control |
| B1 Task-11-derived | unavailable | Task 11 only | not run | not run | ineligible |
| B2 persistent CLC `128x32` | byte-exact | pass | fail | fail | reject |
| B3 split/stream-K | modeled | not built | not run | not run | reject by model |
| B4 persistent CLC `128x64` | byte-exact | pass | fail | fail | reject and stop |

No source was integrated into SGLang, no production flag or registry entry was
added, and stock remains active. This is not an external-acceptance candidate:
mandatory local paired-latency gates fail.

## Audited production boundary

The current route is:

```text
GlmMoeDsaForCausalLM
  -> DeepseekV2Attention
  -> DSA Indexer
  -> ReplicatedLinear wk_weights_proj, BF16 [6144 -> 160]
  -> rows 0:128: K norm / interleaved RoPE / FP8 quant / page-64 cache store
  -> rows 128:160: FP32 head gates
```

The complete fair boundary preserves the unchanged WQ-B/Q branch and the
production eager schedule:

```text
alternate stream: WQ-B  || current stream: WK/weights
current stream: fused Q || alternate stream: fused K/store
```

The frozen TP8/DP8/EP8 configuration uses DP attention and DeepEP. Current
`ServerArgs` automatically disables both breakable and piecewise prefill CUDA
graphs, so leaf eager and complete-region eager latency are promotional;
independent graph capture/replay remains a semantic liveness gate only.

Checkpoint shards and TP8 are unavailable on this host. Local reachability
uses the exact current classes, symbols, shapes, dtypes, layout, streams,
page-64 cache contract, and consumers with deterministic synthetic weights.

## Dependency and bounded route selection

Task 11 terminal commit
`b14aac5a88d7204819dcb0f85f50757c81e20e54` was read before any Task 13
candidate build. Its one-SM collectives fail exact BF16 equality and are
directionally slower than stock, so the plan's B1 reuse lane is ineligible.
No failed Task 11 route or binary cache was copied.

Legacy Goal 05 was retained as read-only negative evidence. TGV, the
FlashInfer sweep, plain `torch.mm`, K-before-Q, and single-stream scheduling
were not rerun.

KernelWiki and exact CUTLASS source review selected a genuine SM100
activation-first persistent scheduler with cluster launch control. PTX is
reported only as compiler intent; the exact extracted measured cubin and its
SASS are the executed truth.

## Environment and provenance

- Kernel-Harness base:
  `070ad056bf00fcdeaa95d71d4a0a43458894d799`
- Task 13 pre-evidence source commits:
  `2768a532`, `c9e206a6`, `92bbf990`, `10f2c40f`
- SGLang base and unchanged head:
  `c7565dba14221c900df749af18a74052aee91158`
- GPU: NVIDIA B200, SM100, 148 SMs
- Driver: `610.43.02`
- PyTorch/CUDA runtime: `2.11.0+cu130` / `13.0`
- CUTLASS: `4.2.1`
- Candidate Python SHA256:
  `e83b704c94206c900d98a95340b19e15cb02cc0472c1aba17e1b1e3466e2e9ef`
- Material candidate binaries: two, within the five-identity limit

Every CUDA command ran through the required flexible single-B200 scheduler
wrapper. Each complete alternating series and its Nsys capture remained in one
wrapper allocation; the final stock/candidate NCU diagnostics also shared one
locked physical B200.

## Correctness and semantic result

Both material candidates pass all required checks:

- three changed-input projection cases are byte-exact for K rows, gate-source
  rows, and the complete BF16 `[4096,160]` output;
- FP32 head gates, prepared FP8 Q, and the page-64 K-cache bytes match stock
  exactly in the retained cases;
- two cache poisons and NaN/byte-poison replay are overwritten;
- input tensors and weights remain immutable and input/output pointers remain
  stable;
- independent stock and candidate leaf/region CUDA Graphs capture, replay,
  mutate inputs, preserve pointers, and produce deterministic exact output;
- wrong M, N, K, dtype, and workload fail before candidate launch;
- candidate extension hit counters advance and no fallback or reference
  delegation occurs.

Graph performance is non-promotional for the frozen deployment, as required.

## Final binary truth

| Field | B2 `128x32` | B4 `128x64` |
| --- | ---: | ---: |
| Grid / block / cluster | `5x32x1` / `256x1x1` / `1x1x1` | `3x32x1` / `256x1x1` / `1x1x1` |
| Logical work tiles | 160 | 96 |
| Mainloop stages | 5 | 4 |
| Dynamic shared memory | 214,016 B | 214,016 B |
| Registers / thread | 76 | 76 |
| Stack / local / spills | 0 / 0 / 0 | 0 / 0 / 0 |
| PTX `tcgen05.mma.cta_group::1` | 8 | 8 |
| PTX `cta_group::2` | 0 | 0 |
| PTX TMA loads | 9 | 10 |
| SASS BF16 `UTCHMMA` | 8 | 8 |
| SASS `UTCQMMA.2CTA` | 0 | 0 |
| SASS `UTMALDG` / `UTMASTG` | 8 / 1 | 8 / 2 |
| SASS instruction count | 1,392 | 1,480 |
| CLC PTX queries + nvinfo | pass | pass |
| Shared object SHA256 | `1bd0d5fb3f88...e9d1` | `1fca110daa17...9a9b` |
| Cubin SHA256 | `bb629574a051...864f` | `6a7b5f7c8fbc...8424` |

Both binaries use TMEM, TMA, one-SM BF16 MMA, dynamic persistent scheduling,
and exact CLC metadata. Topology passes; performance decides rejection.

## Authoritative paired latency

Every row below is one independent 50-pair alternating AB/BA series. Values
are stock/candidate speedups; all four must be at least `1.03`.

| Candidate / lane / series | Pooled | Order-balanced | AB median | BA median |
| --- | ---: | ---: | ---: | ---: |
| B2 leaf 1 | 0.674 | 0.684 | 0.610 | 0.768 |
| B2 leaf 2 | 0.668 | 0.670 | 0.591 | 0.759 |
| B2 leaf 3 | 0.666 | 0.683 | 0.616 | 0.757 |
| B2 region 1 | 0.868 | 0.869 | 0.882 | 0.857 |
| B2 region 2 | 0.832 | 0.823 | 0.770 | 0.880 |
| B2 region 3 | 0.868 | 0.872 | 0.869 | 0.874 |
| B4 leaf 1 | 0.784 | 0.809 | 0.732 | 0.895 |
| B4 leaf 2 | 0.786 | 0.803 | 0.732 | 0.882 |
| B4 leaf 3 | 0.786 | 0.813 | 0.729 | 0.908 |
| B4 region 1 | 0.890 | 0.872 | 0.886 | 0.859 |
| B4 region 2 | 0.883 | 0.907 | 0.922 | 0.892 |
| B4 region 3 | 0.887 | 0.893 | 0.893 | 0.893 |

For context, pooled raw medians were:

| Candidate | Leaf stock / candidate | Region stock / candidate |
| --- | ---: | ---: |
| B2 | 29.520 / 44.112 us | 147.232 / 170.592 us |
| B4 | 31.904 / 40.112 us | 147.648 / 167.632 us |

These summaries agree with the four-estimator veto; they are not substitutes
for it.

## Profiler decision

Nsys observes exactly four production kernels in every AB/BA range, equal
event counts, and unchanged ordered non-target kernel names. It therefore
proves that only WK/weights was substituted. Its durations and projected spans
are diagnostic because profiler perturbation is large.

B2's measured `5x32` grid produces a sparse second residency wave. The one
permitted B4 refinement changes it to a single-wave `3x32` grid. B4's runner
profiler places the selected device kernels near parity
(`17.184 us` candidate, `17.119 us` stock), but the real leaf and full-region
boundaries still regress.

Final named-question NCU on B4 reports:

| Metric | Stock | B4 candidate |
| --- | ---: | ---: |
| Waves / SM | 0.86 | 0.65 |
| Replay duration, non-promotional | 16.224 us | 23.040 us |
| SM throughput | 38.09% | 29.12% |
| Tensor-pipe active | 26.16% | 18.22% |
| DRAM throughput | 42.39% | 29.66% |
| SM issue active | 4.11% | 3.14% |
| Eligible warps / cycle | 0.070 | 0.064 |
| DRAM bandwidth | 3.241 TB/s | 2.272 TB/s |

The refinement removes B2's tail but underfills the 148-SM device and lowers
all relevant device throughput. NCU replay duration cannot promote a result;
its direction simply explains why no further tile, split-K, or fusion route is
opened.

## Portfolio stop

- B1: unavailable because Task 11 produced no correct collective.
- B3: split/stream-K adds partial-output traffic, reads, reduction, and a
  launch without addressing the measured sparse-device mechanism.
- B4: the one allowed profiler-driven refinement was built and rejected.
- Projection-consumer fusion: not opened after both correct projection
  collectives failed leaf and complete-region performance; doing so would
  exceed the bounded refinement rule without a faster collective substrate.

Stock is the best real implementation and remains the production path.

## Evidence map

- Experiment card, dependency review, source, and all raw artifacts:
  `profile/indexer-wk-weights-prefill-persistent-20260730/`
- A0 controls and B2 build/correctness/topology:
  `artifacts/build_portfolio_20260730_01/`
- B2 3x50 results and Nsys:
  `artifacts/candidate_session_20260730_01/`
- B4 build/correctness/topology:
  `artifacts/refinement_build_20260730_01/`
- B4 3x50 results and Nsys:
  `artifacts/refinement_session_20260730_01/`
- Final stock/B4 NCU:
  `artifacts/final_ncu_20260730_01/`
- Machine-readable decisions:
  `attempt_ledger.json` and `terminal_disposition.json`
- Fallback and future refusal:
  `FALLBACK_POLICY.md` and `EXTERNAL_ACCEPTANCE.md`
- Append-only recipe:
  `testbench/knowledge/entries/glm52--indexer_wk_weights_prefill--b200--20260730a.json`

The final repository verifier was run after this report and knowledge entry
were installed; its raw output is retained under the profile artifacts and its
compact record is `verification.json`.

## Final validation

The locked final verifier passed on physical B200
`GPU-30b619de-87f2-1862-0d07-a595da8fe417`:

- Python compilation and the scoped repository diff check passed;
- all 24 GLM-5.2 task directories passed structural selftest and projection;
- all 42 fixed serving workloads and 29 contract tests passed;
- all 14 knowledge entries linted, with zero stale index rows and an up-to-date
  distillation;
- both task-local analysis suites passed three tests each, and task-local
  Python lint, compilation, and shell syntax checks passed.

The verifier reports one non-strict pointer advisory:
`runs/index.jsonl` is absent. This worktree contains no historical
`runs/glm52/*/*/result.json` records, so zero results were audited and the
advisory does not qualify any candidate or change the terminal decision.
Raw compiler, disassembler, Nsys, and NCU outputs are retained byte-for-byte
and are therefore excluded from textual whitespace normalization.

## Final state

Stock remains active for M4096, every other M, eager, graph surfaces, all
unsupported ABIs, and related operators. The unavailable checkpoint-backed
TP8 lane is not a blocker because the local paired-latency gate already
decides `no-replacement`.
