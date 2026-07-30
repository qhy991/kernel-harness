# Task 11 final report: indexer WK/weights decode

## Result

Terminal disposition is **`no-replacement`** for both independent buckets:

| Bucket | Exact BF16 | One-SM topology | Promotion eligible | Production result |
| --- | --- | --- | --- | --- |
| M16, N160, K6144 | fail | pass | no | stock |
| M32, N160, K6144 | fail | pass | no | stock |

No Task-11 source was integrated into SGLang, no production flag or registry
entry was added, and the production default remains stock. This is not an
external-acceptance candidate: a mandatory local correctness gate failed.

## Audited production route

The public `nvidia/GLM-5.2-NVFP4` config resolves to
`GlmMoeDsaForCausalLM`. Current source reaches:

```text
GlmMoeDsaForCausalLM
  -> DeepseekV2Attention
  -> DSA Indexer
  -> ReplicatedLinear wk_weights_proj, BF16 [6144 -> 160]
  -> split K128 and head-gates32
  -> K norm/RoPE/page-64 cache store and gate scaling
  -> unchanged Q preparation
  -> DeepGEMM paged-MQA score
  -> fast_topk_v2
```

The loader fuses checkpoint `indexer.wk` and `indexer.weights_proj` into the
single BF16 `wk_weights_proj.weight[160,6144]`; this task does not target
`C4Indexer`, attention projections, FP8/FP4 GEMMs, or prefill.

The eager fused preparation puts the WK/weights branch and WQ branch on the
current and alternate streams and joins them through the existing event/wait
schedule. The PCG/BCG split graph surface calls the preparation with
`enable_dual_stream=False`; graph evidence is therefore an independently
captured single-stream contract, not a relabeled eager path.

The host has configuration metadata but no GLM-5.2 NVFP4 checkpoint shards and
no TP8 allocation. Local reachability uses exact production classes, shapes,
dtypes, layout, page size, consumers, streams, and kernels with deterministic
synthetic BF16 weights at TP1. It is contract evidence, not checkpoint-backed
acceptance. The frozen source hashes and limitations are in
`profile/indexer-wk-weights-decode-one-sm-20260730/artifacts/a0/production_reachability.json`.

## Environment and provenance

- Kernel-Harness base:
  `070ad056bf00fcdeaa95d71d4a0a43458894d799`
- SGLang base and unchanged head:
  `c7565dba14221c900df749af18a74052aee91158`
- GPU: NVIDIA B200, SM100, 148 SMs
- Driver: `610.43.02`
- PyTorch/CUDA runtime: `2.11.0+cu130` / `13.0`
- CUTLASS: `4.2.1`
- Candidate wrapper SHA256:
  `182bfb38e643c412c3b191d5198ae50ad4ce336886f36b93866fc708bcc91ac3`
- Material candidate binaries built: two, below the plan limit

All CUDA work, including each complete alternating series and its profiler
capture, ran within the required flexible single-B200 scheduler wrapper.

## A0 stock contract and controls

Four stock lanes were captured: M16/M32 crossed with eager/independently
captured CUDA Graph. Each lane covers isolated projection,
projection-plus-split, K/store-plus-gates, full prepare, and score/top-k. Each
boundary retains three same-process stock-vs-stock alternating AB/BA series of
50 pairs.

All four lanes pass exact projection, split, fused preparation, cache,
score/top-k selected-set, poison, input/weight immutability, graph mutation,
and stream-mode checks. The stock `fast_topk_v2` order among equal-score
members is replay-nondeterministic, while the sorted selected set is exact;
that observed stock behavior is documented rather than silently normalized.

The identity audit covers 24 controls and 72 raw series. Identity is forced
non-promotional even when timing noise happens to place all four estimators
above the 1.03 threshold. This validates the anti-noise policy but does not
constitute candidate performance evidence.

### Executed stock binary

Both buckets execute the same two cuBLASLt projection kernels:

1. `nvjet_sm100_tst_32x64_64x16_4x1_v_bz_splitK_TNN`
2. `cublasLt::splitKreduce_kernel<...>`

The first launch has grid `40x1x1`, block `256x1x1`, direct cluster
`4x1x1`, 255 registers per thread, 206.208 KiB total shared memory, two
barriers, and no spills or local-memory traffic. The reduction has block
`32x16x1`, 32 registers per thread, 1.024 KiB total shared memory, and no
spills or local-memory traffic; its grid is `5x1x1` at M16 and `5x2x1` at
M32.

Exact imported SASS contains eight `UTCHMMA`, four `UTMALDG`, two `UTMASTG`,
and TMEM operands. Nsight Compute renders these closed-source BF16 MMA
instructions without a CTA-group suffix, so no one-SM/two-SM claim is inferred
from the mnemonic. Direct NCU launch attributes establish the `4x1x1`
cluster. Closed-source cuBLASLt PTX is unavailable, so compiler intent cannot
be inspected; retained SASS is the executed truth. NCU replay durations are
diagnostics and are not used as fair latency.

Nsight Systems observes the eager two-stream placement and the graph
single-stream placement. Raw NCU and Nsys reports are retained under
`profile/indexer-wk-weights-decode-one-sm-20260730/artifacts/a0/`.

## B1 one-SM CUTLASS result

KernelWiki guidance selected the transpose-equivalent CUTLASS SM100 route:

```text
D.T[160,M] = W[160,6144] @ X[M,6144].T
```

The candidate writes caller-owned BF16 `[M,160]` storage directly. There is no
physical transpose, allocation, copy, workspace, helper kernel, runtime
autotuning, private stream, or fallback.

| Bucket | Tile | SO SHA256 | Cubin SHA256 | Stages | Shared memory | Registers | Exact topology |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| M16 | `128x16x128` | `d4155c539bce360c599e1f3145e807762191e17dd8ea801072d08c68aa996753` | `dac5cb8d779e65c4a80293fd2b376bb1c3523773d5b5608d2229419e75ccb4d1` | 6 | 227328 B | 64 | pass |
| M32 | `128x32x128` | `ec84d56d4d47a4155f1cf22c17d3ae3d48012070d0f5634ada5495111b0faeb5` | `0026a0434161bac9a044a5ba39b7916940295ef6b148c06a1d0b20fb9a3fb381` | 5 | 215040 B | 75 | pass |

Each final cubin has a single graph kernel node, grid `1x2x1`, block
`256x1x1`, cluster `1x1x1`, and one active block per SM. PTX contains eight
`tcgen05.mma.cta_group::1` operations and no `cta_group::2`; exact cubin SASS
contains eight `UTCHMMA`, TMA/TMEM instructions, no `UTCQMMA.2CTA`, and no
local-memory or spill traffic. PTX is treated as compiler intent and the
measured cubin disassembly as executed truth.

### Strict correctness

| Case | M16 mismatches / max abs | M32 mismatches / max abs |
| --- | ---: | ---: |
| random | 6 / 0.5 | 14 / 0.5 |
| zero | 0 / 0 | 0 / 0 |
| ramp | 2 / 2.0 | 4 / 4.0 |
| extreme | 0 / 0 | 0 / 0 |
| first/last rows | 7 / 0.5 | 17 / 0.25 |
| K-only mutation | 8 / 0.5 | 15 / 0.5 |
| gate-only mutation | 2 / 0.25 | 1 / 0.0078125 |

Both buckets overwrite the NaN-poisoned caller output, preserve input and
weight bytes, and isolate the inactive K/gate segment. Both fail closed before
extension launch for wrong M/N, C4, prefill, topology, bias/LoRA metadata, and
missing caller output. The exact BF16 failures are accumulation-order
differences: the looser serving-native `rtol=atol=0.02` diagnostic passes, but
that diagnostic is not the Task-11 gate.

### Fair-latency decision

An authoritative candidate-versus-stock promotion series is prohibited once
exact correctness fails. Therefore there is no promoted candidate latency or
speedup and no attempt to use noisy timing to overrule correctness.

The retained repeat-two runner files are probes only. Their single profiler
captures provide a directional diagnostic:

| Bucket | Candidate device kernel | Stock projection kernels combined |
| --- | ---: | ---: |
| M16 | 12.128 us | 6.688 us |
| M32 | 12.479 us | 6.656 us |

Those observations are not fair paired latency claims. They simply provide no
performance rationale for a third tile after correctness already vetoed B1.
The only valid 3x50 latency data in this session are the stock identity
controls, which are explicitly non-promotional.

## B2 and portfolio stop

B2 consumer epilogue/fusion required one correct B1 collective. Neither bucket
meets that prerequisite, so no fusion was built and no weaker boundary was
substituted. A third one-SM shape was also not justified after both chosen
buckets failed exactness and their profiler direction was negative.

The legacy direct TGV route, FlashInfer sweep, plain `torch.mm`,
single-stream eager scheduling, and K-before-Q reordering were audited as
retained negative evidence and not rerun.

## Validation

Completed checks:

- `python3 testbench/bin/selftest.py`: 24 structural tests pass
- `python3 serving_native/selftest.py`: 40 workload/source tests pass
- `.venv/bin/python -m unittest -v serving_native.test_contract_v2`: 29 tests pass
- task-local `ruff` checks: pass
- verifier-scoped source/docs/knowledge `git diff --check`: pass
- locked `.venv/bin/python testbench/bin/sync_glm52_tasks.py --check`: all 24 generated task directories in sync
- A0 boundary audit, identity-estimator audit, stock binary audit, production reachability audit, and B1 topology audit: internally consistent with the terminal veto

The exact generated PTX/SASS text is retained byte-for-byte and checksum-bound.
It contains compiler-emitted trailing spaces, so a repository-wide staged
whitespace check intentionally excludes the raw topology capture directory;
the source, harness, evidence documents, and generated knowledge files pass.

The final GPU-aware
`.venv/bin/python testbench/bin/verify_harness.py --json` ran inside the
required flexible-GPU wrapper and returned `ok: true`. It also reports:

- knowledge lint: 14 entries, no problems
- generated knowledge index: no stale files
- generated distillation: up to date
- historical result audit: no result files present
- pointer audit: advisory-only missing `runs/index.jsonl`

The missing pointer is pre-existing and cannot point at stale evidence because
this worktree contains no historical `result.json` records. The compact
verifier record is `verification.json`.

## Evidence map

- Experiment card and all raw artifacts:
  `profile/indexer-wk-weights-decode-one-sm-20260730/`
- A0 route:
  `artifacts/a0/production_reachability.json`
- A0 four lanes:
  `artifacts/a0/m{16,32}.stock.{eager,cuda_graph}.json`
- Identity audit:
  `artifacts/a0/identity_four_estimator_audit.json`
- Stock SASS/resources/streams:
  `artifacts/a0/stock_binary_audit.json`
- B1 strict correctness:
  `artifacts/m{16,32}.exact_probe.json`
- B1 exact binary topology:
  `artifacts/topology_audit.json` and `artifacts/topology/`
- Diagnostic runner/profiler captures:
  `artifacts/m{16,32}.probe.{eager,graph}.json`
- Machine-readable decisions:
  `attempt_ledger.json` and `terminal_disposition.json`
- Final repository gate:
  `verification.json`
- Immutable stock policy and future refusal:
  `FALLBACK_POLICY.md` and `EXTERNAL_ACCEPTANCE.md`

## Final state

Stock remains active for M16, M32, eager, CUDA Graph, every other shape, and
every related operator. Checkpoint-backed TP8 validation is unavailable but is
not a blocker: the local exactness gate already decides `no-replacement`.
