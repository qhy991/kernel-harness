# GLM-5.2 fused indexer K/weights prefill: final report

## Disposition: no replacement

No candidate is promoted for rank-local prefill M4096. The corrected
fixed-checkpoint campaign finds no repeat-stable 3% improvement in the complete
fused prepare/store subregion: direct CuTe-DSL TGV severely regresses and direct
`torch.mm` is neutral-to-slower. A preliminary single-stream trial regresses in
two of three repetitions, but it also changed the linear-method adapter and is
therefore retained only as exploratory evidence; the immutable campaign uses an
exact stock-linear schedule control. Stock dual-stream SGLang
remains the only enabled implementation and the fallback for every shape, ABI,
graph mode, and topology.

SGLang trial `a75a772a2` is preserved in local history and reverted by
`2fbd443a1`. The final `dsa_indexer.py` is byte-identical to stock. No production
flag, registry entry, or dispatch guard enables any external candidate.

## Fixed-model reachability

The target is
`nvidia/GLM-5.2-NVFP4@aec724e8c7b8ee9db3b48c01c320f63f9cdaf8aa`,
architecture `GlmMoeDsaForCausalLM`, with the balanced local prefill point
M4096 under the required TP8/DP8/EP8 deployment. Static source resolution reaches
the eager CUDA path:

`Indexer.forward_cuda -> Indexer._fused_q_prepare_and_store`

The pinned config, SGLang quantization dispatch, and ranged safetensors headers
prove the exact rank-local contract:

| Value | Contract |
|---|---|
| hidden input | BF16 `[4096,6144]` |
| q-lora input | BF16 `[4096,2048]` |
| `wq_b.weight` | unquantized BF16 `[4096,2048]`; output BF16 `[4096,4096]` |
| `wk_weights_proj.weight` | replicated BF16 `[160,6144]` |
| fused narrow output | BF16 `[4096,160]`, split into key 128 + gate 32 |
| RoPE/norm | interleaved, max position 1,048,576, base 8,000,000; FP32 LayerNorm eps 1e-6 |
| returned values | FP8 E4M3 Q `[4096,32,128]`; FP32 gates `[4096,32,1]` |
| cache side effect | complete page-64 uint8 K cache, including FP8 values and FP32 scale bytes |

The ModelOpt ignore list covers `self_attn`, the fixed recipe leaves
`SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN` unset, and SGLang resolves indexer `wq_b`
to `UnquantizedLinearMethod`. The optional FP8 loader conversion list contains
`q_b_proj`, not indexer `wq_b`. This corrects the initial reconstruction, which
used a non-production FP8 `wq_b` and generic RoPE. Its prepare/store-subregion,
K-before-Q, post-revert, and Q/K profiler claims are explicitly superseded in
`SUPERSEDED_CAMPAIGN.md`; only its isolated BF16 M4096/N160/K6144 projection
measurements remain transferable.

## Exact fused prepare/store workload and stream contract

Two serving-native workloads were added without changing a frozen GLM-5.2 task:

- `indexer_wk_weights_prefill_m4096` isolates the BF16
  M4096/N160/K6144 projection.
- `indexer_fused_prepare_store_prefill_m4096_eager_dual_stream` invokes the real
  unbound SGLang scheduling method with production SGLang linear wrappers, the
  official RoPE wrapper, a `ForwardContext`, a real alternate stream, and the
  full page-64 cache contract.

The target workload is a production-shaped rank-local reconstruction of the
fused prepare/store subregion, not a full `Indexer.forward_cuda`, score/top-k,
attention-backend, model-module, or distributed request. Its stock schedule is:

```text
current:   start/wait ─ wk BF16 ─ wait(wq) ─ Q RoPE/quant/gate ─ wait(K) ─ return
alternate: start/wait ─ wq BF16 ─ wait(wk) ─ K norm/RoPE/quant/cache store ─┘
```

The saved performance artifacts perform one pre-timing reference/candidate
comparison on the same fixed deterministic input objects. Q and gates require
exact dtype/shape and `torch.allclose(rtol=2e-2, atol=2e-2)`. The entire uint8
cache is poisoned before every invocation outside timing and compared
byte-for-byte. Every corrected candidate artifact passes that check, but those
files do not contain a fresh/reseeded or post-timing replay. The final runner
has since been hardened to repeat correctness after the full series on a fresh
deterministic seed generation; this stronger check must be attached to a new
GPU validation artifact before being cited for a measured candidate.

CPU contract tests also cover BF16 row fusion, the block-FP8 dequantization call
and weight/scale rendezvous, BF16 output dtype/row placement, pending pair
handling, and fail-closed loader behavior. The fixed recipe disables indexer
LoRA. Static review found a
pre-existing stale fusion-flag import in the LoRA manager, so no LoRA validation
claim is made.

## Same-GPU paired results

Speedup is the runner-recorded median of interleaved per-pair
`reference_ms / candidate_ms`; marginal medians are never divided. Each series,
its controls, and its profiler collection remain on one wrapper-selected
physical GPU.

| Attempt | Workload | Three paired speedups | Decision |
|---|---|---|---|
| Direct SGLang CuTe-DSL TGV | corrected fused prepare/store subregion | 0.568669x, 0.567336x, 0.517108x | reject: stable severe regression |
| Direct `torch.mm` | corrected isolated projection | 0.991200x, 0.981217x, 0.997276x | reject: neutral-to-slower |
| Direct `torch.mm` | corrected fused prepare/store subregion | 1.009863x, 0.980541x, 0.997941x | reject: no run reaches 1.03x |
| Preliminary single-stream branch | corrected fused prepare/store subregion | 0.974558x, 1.201739x, 0.971418x | exploratory only: two regressions, but backend adapter also changed |

Corrected stock-vs-stock controls are 0.982726x isolated (p10 0.900110x,
p90 1.031888x) and 0.999768x for the fused prepare/store subregion (p10 0.933667x,
p90 1.067213x), 60 pairs each. Reference-only corrected region medians are
0.135856, 0.140880, and 0.137120 ms; these are descriptive baselines, not
candidate ratios.

The earlier isolated BF16 backend sweep is still valid because it does not
construct `wq_b` or RoPE. FlashInfer auto, cuBLASLt, cuDNN, CUTLASS, and TGV
score 0.217030x, 0.109375x, 0.300118x, 0.315262x, and 0.194219x respectively;
none justifies a target-subregion retry. The raw-file index, provisional
provenance, and both
authoritative/superseded scopes are in `paired_results_summary.{json,csv,md}`.

## Corrected profiler evidence and fidelity limit

The exact BF16 stock Nsight Systems range contains four operations, not the five
operations in the superseded FP8 reconstruction:

| Operation | Stream | Grid X | Duration |
|---|---:|---:|---:|
| BF16 `wq_b` GEMM | alternate | 512 | 43.008 us |
| BF16 `wk_weights_proj` GEMM | current | 128 | 17.088 us |
| Q RoPE/quant/gate | current | 32,768 | 36.128 us |
| K norm/RoPE/quant/cache store | alternate | 1,024 | 3.168 us |

The in-profile CUDA event is 0.885728 ms, while the three unprofiled stock
medians are 0.135856-0.140880 ms. This 6.29x-6.52x perturbation means the
captured 438.560 us projected span, 339.168 us gaps, 77.34% idle fraction, and
1.165776 ms host range are not production bottleneck measurements. Nsys remains
valid for fixed-model kernel identity, order, grids, stream mapping, and facts
explicitly labeled as instrumented. It observes zero cross-stream overlap only
inside the perturbed capture.

Under the same profiler configuration, direct `torch.mm` has 0.996571x
instrumented span, 0.969535x host range, and a 1.011236x narrow BF16 kernel
duration. These near-unity profiler values are descriptive; the unprofiled
paired results above drive the rejection.

The preliminary single-stream capture leaves instrumented kernel sum unchanged
(0.998090x) but expands instrumented span 1.879452x and host range 1.474837x.
Its four device kernels establish the supported serialized order, but the
candidate also replaced the stock linear method with an equivalent direct
functional-linear adapter. It is therefore not used to attribute host or
unprofiled latency solely to scheduling; the hardened rerun corrects that
control. Its absolute span is not treated as production latency.

Valid isolated Nsight Compute evidence for the exact BF16 projection reports a
128-CTA, 0.865-wave grid, 255 registers/thread, 224,760 bytes shared memory/CTA,
12.5% theoretical and 8.84% achieved occupancy, 38.81% SM throughput, and
41.83% DRAM throughput (3.205 TB/s). Of 648 attributed samples, 499 land on its
cooperative `NANOSLEEP.SYNCS` wait. It is a constrained narrow-N tactic, but
every measured replacement loses. The exact Q/K NCU
retry returned scheduler exit 75 three times while the four-GPU lane held priority;
old wrong-RoPE Q/K counters are not substituted.

The source has two max-gated stages: `max(wq_b, wk)` then `max(Q, K)`. In the
capture, wq_b+Q is the longer-branch chain (43.008+36.128=79.136 us, 79.6% of
the instrumented kernel sum), while the targeted wk+K operations occupy the
shorter overlap branches. The captured 3.168 us K duration is not divided by
the unprofiled 0.135856-0.140880 ms region: severe instrumentation perturbation
makes such a cross-mode production speedup bound invalid.

No absolute unprofiled bottleneck is safely identified: CUPTI perturbs the
short region too heavily to localize launch gaps, kernel work, and overlap. The
historical independent K GEMM also is not reached; production uses the fused
BF16 N160 projection plus K normalize/RoPE/quant/cache store. All tested
replacements of the reached projection fail the unprofiled region gate. Any
future whole-region fusion needs lower-overhead evidence and real TP8
validation; this trace does not authorize it.

## Source/build record

- Kernel-Harness base: `bcd005409e65786af82c86f621507ebef12b2766`.
- SGLang base: `f93f8867b4bc124c9809c9110ec7361ed11b6b4a`.
- SGLang trial: `a75a772a2a113e2847a4baaabba89182f78f7ae8`.
- SGLang revert/final: `2fbd443a17edb4cb7cbf7c57d22cf6f435898948`.
- Final `dsa_indexer.py` SHA-256:
  `2399c19c2ecce0c16e33fdc75eccb49383ea1fdba84da1458e191dd39173b730`,
  equal to the stock source.
- No installed package was overwritten. External Python candidates import the
  pinned environment and keep compilation/tactic setup outside timed calls.
- Final SGLang net source diff from base is empty; local history preserves the
  source experiment and its rollback.

## Distributed validation boundary

The first four-GPU locked attempt used a TP4/DP1/EP1 script and is invalid for
the required diagnostic lane; it also aborted during distributed initialization
before health, request, or capture because free memory was unbalanced. The
reproduction bundle is now corrected to TP4/DP4/EP4, DeepEP, DP attention, and
four explicitly routed concurrent local-M4096 requests, but still needs a
successful all-GPU retry. There is currently no live route or TP4 performance
evidence.

The production numerical and end-to-end gate remains TP8/DP8/EP8 with a real
checkpoint. This host exposes four B200s, so that gate is externally blocked
and is neither weakened nor relabeled. The blocker cannot conceal a promotable
candidate: every corrected candidate already fails the necessary rank-local
fused prepare/store inner gate. The full score/top-k, selected DSA attention,
and end-to-end acceptance lanes remain unobtained. Stock fallback remains active.

## Deliverables

- Call/ABI/checkpoint evidence: `reachability.md`,
  `fixed_model_contract_cpu.json`, `loader_contract_cpu.json`
- Exact serving workloads/tests: `serving_native/{workloads.py,runner.py,selftest.py}`
- Raw paired data: `exact_bf16_wq/`, `exact_single_stream/`, and wrapper logs
- Paired tables: `paired_results_summary.{json,csv,md}`
- Profiler report/artifacts:
  `../../profile/indexer-wk-weights-prefill-m4096-20260722/`
- Attempt/fallback/review: `attempt_ledger.md`, `validation_matrix.md`,
  `humanize_review.md`, `SUPERSEDED_CAMPAIGN.md`
- Reproduction bundles: `run_exact_bf16_wq_campaign.sh`,
  `run_exact_single_stream_campaign.sh`, `run_exact_ncu_campaign.sh`, and
  `run_tp4_live_diagnostic.sh`
- Latest append-only superseding recipe:
  `testbench/knowledge/entries/glm52-prod--indexer-k-weights-prefill--b200--20260722c.json`

Serving-native JSON does not use the frozen-task `result.json` schema, so
`audit_result.py` does not apply. Provenance instead includes wrapper logs,
physical GPU UUIDs, raw interleaved samples, candidate paths and metadata,
repository SHAs/status, exact config/tensor-header evidence, and profiler
session artifacts. The Kernel-Harness tree necessarily contained this goal's
new workload, candidates, and evidence during collection; that dirtiness is
disclosed rather than represented as an official frozen-task result.
