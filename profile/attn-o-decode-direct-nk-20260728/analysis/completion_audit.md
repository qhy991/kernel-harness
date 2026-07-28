# Completion audit

**Result: every locally runnable task-27 gate passes. The honest terminal
state is `external-acceptance-candidate`; production remains default-off.**

This audit was completed CPU-only after the selected GPU bundle. It did not
initialize CUDA or modify the benchmark results.

## Governing inputs

| Input | SHA-256 / identity |
|---|---|
| `plans/27_attn_o_decode_direct_nk.md` | `942fd38353f87e4ec3bedda1184315b181797cdbe45c957b150e0ef62b33af45` |
| `plans/COMMON_RULES_V2.md` | `f9b72976a72bb5fb7055fb61f209848c7c9e0af84352842b021db7ee5e906ce5` |
| legacy `COMMON_RULES.md` | `0612670f26935ac16b9f6b1218d0f1579d46c21accd9d5a35ed7a78270cd3599` |
| `ENVIRONMENT_AUDIT.md` | `b388115c80d8ec8bf98c09ad7f2eb04d3f35587c58b813792848c088963f0558` |
| frozen V2 Kernel-Harness commit | `c1c48c3d1e826c243727ed45d52ef8dbfeb3f701` |
| exact-apply task extension | `4b65c03545ae3836f25997916b49dbc46daa5409` |
| measured Kernel-Harness commit | `30c5ad24d5372d907163109cbfc9cab92d2388f4`, with exact `c1c48c3...` ancestry |
| default-off control Kernel-Harness source | `fb525d9ece5c84eeb10f7209afc47f6d1edbf532`, with exact `c1c48c3...` ancestry |
| independent default-off auditor | `9a841528088a997f04affc39a96affbce0ceff3f` |
| fail-closed harness identity auditor | `c5d74015077bd8829a571c2b828301a47e7ce8b7` |
| SGLang measured/final source | `e57b4048a0b823e51baa48cd02a44290e4a3e9ea` |

The named task-10 report, experiment ledger, raw paired results, graph
evidence, NCU, SASS, and candidate patch were audited in place as read-only
evidence. Their fixed-N/K winner and rejected registry/repacking/Triton
variants were continued rather than rerun. The task-00 evidence was not
copied; its exact validated V2 commit was integrated as an ancestor before
accepted timing.

## Plan and review-blocker matrix

| Requirement | Evidence and resolution | Status |
|---|---|---|
| Real current path and packed production ABI | Source and tests prove `GlmMoeDsaForCausalLM -> DeepseekV2AttentionMLA.forward_mla -> o_proj -> Fp8LinearMethod.apply`, local M16/M32, N6144/K16384, BF16 output, FP8 tensors, and int32 UE8M0 scales. | pass |
| GLM-5.2-only reachability | Constructor gate includes architecture/model type plus `head_dim=192`, max positions 1048576, `index_share_for_mtp_iteration=true`, hidden size 6144, DSA target layer, and no next-N/MTP layer. GLM-5.1 and non-target constructor tests are negative. The wrong `Glm4MoeAttention` marker is absent. | pass |
| Actual local topology | Gate requires attention TP1 and `o_proj.input_size_per_partition == 16384`; attention TP8/local K2048 is negative. | pass |
| Weight lifecycle | A real constructor-to-`process_weights_after_loading` test starts with float32 block scales, preserves ordinary DeepGEMM recognition and packing, then proves int32 scale shape `(6144,32)`, stride `(1,6144)`, before binding the immutable post-load runner. Unmarked behavior is unchanged. | pass |
| Lowest normal dispatch and fixed-N/K specialization | The layer-private post-load runner receives the packed weight/scale ABI and calls the custom DeepGEMM operation with `compiled_dims="nk"` only for exact guarded calls. | pass |
| No global/legacy registry interference | No task-27 diff exists in `ModelRunner`, `BaseRunner`, `BaseCudaGraphRunner`, or `DecodeCudaGraphRunner`. The task ContextVar carries only `(mode,local_m)` and never writes or nests legacy `_forward_mode`/`_forward_m`. No archived GLM52 registry selects the candidate. | pass |
| Exact supported context | Initial scope is exact `ForwardMode.DECODE` and local M16/M32. `TARGET_VERIFY`, extend/prefill, M64, and other buckets are strict no-ops and stock. Tests preserve a pre-existing legacy mode, M, and scope exactly. | pass |
| Real O-call scope and restore | The final focused test executes `DeepseekMLAForwardMixin.forward_absorb_core` on CPU and observes task metadata only around the actual marked O call for DECODE M16/M32. Unsupported modes/sizes see no task context, and both task and legacy contexts restore. | pass |
| Equal operation-context boundary | Candidate selection remains inside the existing `Fp8LinearMethod.apply` `op_context`; stock `apply` is AST-identical to base. Candidate and stock exact-apply evidence uses the same quantization-plus-GEMM boundary. | pass |
| Stock denominator unchanged | Both stock `Fp8LinearMethod.apply` and `deepgemm_w8a8_block_fp8_linear_with_fallback` are AST-identical to base. Disabled/unmarked tests prove no candidate hot-path tax; selection is prebound after loading. | pass |
| Immediate fallback and one quantization | All host-visible tensor, shape, stride, dtype, device, scale, recipe, identity/version, and build checks occur before quantization. The defensive post-quant helper exactly preserves registry-first dispatch, then stock DeepGEMM/bias, with one quantization. Focused tests assert ordering and counts. | pass |
| Fake/meta/compile contract | Custom-op FakeTensor/meta and `torch.compile` coverage pass. | pass |
| JIT and cache identity | Fixed-N/K has a distinct compiled operation/cache identity; only M16 and M32 are explicitly prewarmed. Runtime audit reports no compile during capture or timing. | pass |
| Unsupported ABI/build fallback | Focused tests cover shape, scale shape/stride/dtype/device, tensor device/dtype/layout, bias/static scale, block recipe, SM/build, stale identity/version, unmarked linears, and indexer/non-target paths. All use stock. | pass |
| Correctness, stream, eager, capture, replay | Exact finite BF16 outputs, required shape/stride, nondefault stream, independent graph capture, input mutation, output poisoning, deterministic replay, graph hits, fallback counts, and context restore all pass in raw V2 evidence. | pass |
| No extra kernel/allocation | Exact apply has the same two kernel events on both sides; graph node counts match. Candidate/stock allocation live, peak, and residual deltas are equal for M16/M32. | pass |
| Three alternating same-GPU series | Each of eight workloads has three same-process AB/BA/AB series, warmup 5, repeat 20, 40 ordered samples per series, on one physical B200. The complete portfolio and profiler ran in one scheduler wrapper call recorded in `evidence/gpu-bundle-20260728-v3/INVOCATION.txt`. | pass |
| Device-code identity | Captured kernel names distinguish candidate fixed N6144/K16384 from stock dynamic N0/K0 while preserving the quantizer and graph topology. Prior NCU/SASS evidence was reused; no broad new profiler portfolio was launched. | pass |
| Frozen V2 dependency | Exact `c1c48c3...` is an ancestor of measured commit `30c5ad2...`. Task00's complete CPU verifier and all standalone contract gates passed before the wrapper invocation. All eight post-integration results pass the schema-v2 auditor. | pass |
| Harness stock/candidate identity | The discarded custom driver and schemas are categorically rejected and absent from persisted evidence. Git-bound v3 source constructs distinct methods/layers over shared tensors; every eager/graph profile distinguishes dynamic stock N/K from fixed candidate N6144/K16384. A follow-up B200 audit explicitly proves distinct runner pointers, shared tensor identities, exact stock callable, bound candidate, one compiled-NK leaf hit for DECODE M16/M32, and zero unsupported-mode hits. | pass |
| Default-off control vs unmodified HEAD | Exact base statement/method source is pinned to `0a723222...`; patched measurement is `e57b4048...`. CPU AB/BA/AB shows at most +26.7611 ns per MLA O call and +92.90197 ns once during weight processing. One held-B200 wrapper gives M16 1.001388/1.000780/0.994735 and M32 1.003028/0.993755/0.989964 against a 0.97 floor, exact outputs, identical two-event/two-node profiles, and no timed JIT. Independent audit recomputes all metrics from raw samples. | pass |
| Default-off and production gate | `SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK` defaults false. A manual, checkpoint-backed, non-MTP TP8/DP8/EP8 gate and trace checklist are committed; TARGET_VERIFY is explicitly excluded. | pass locally / external pending |
| Source/resource discipline | Only the two authorized worktrees contain source/test/evidence changes. Installed packages and remote state are unchanged. Root remained 18 GiB free; the bundle checks the 8-GiB floor before every expanding step. | pass |

## Measured stop rule

The selected exact-apply eager series are non-regressing:

- M16: 1.0669x, 1.0716x, 1.0624x.
- M32: 1.0395x, 1.0345x, 1.0263x.

Every selected exact-apply graph series exceeds 1.03x:

- M16: 1.3996x, 1.3599x, 1.3839x.
- M32: 1.2050x, 1.2044x, 1.1839x.

All packed-leaf eager and graph series exceed 1.03x. The task-specific stop
rule therefore passes. The stricter generic V2 promotion signal is deliberately
false because two exact-apply eager series are below 1.03x. No production
performance claim or default enable follows from this result.

The authoritative machine-readable records are
`evidence/gpu-bundle-20260728-v3/summary.json`,
`runtime_contract.json`, the eight raw JSON files, and their eight auditor
outputs. `SHA256SUMS` covers the selected bundle.

The denominator-only control is independently retained under
`evidence/default-off-control-20260728-v1/`. Its raw CPU and GPU artifacts are
byte-identical to the accepted cache records, and its `SHA256SUMS` covers the
invocation, source-bound explanation, and audit reports.

The pre-ancestry v2 bundle is not accepted evidence and was removed from the
task branch. It remains cache/history-only as a rejected integration attempt.

## CPU validation

After the final source-only reachability test:

- focused attention-O tests: 34/34;
- existing GLM52 registry tests: 11/11;
- existing MoE-overlap tests: 4/4;
- serving-native V2 adversarial tests: 30/30;
- serving-native selftest: 42 workloads;
- testbench structural selftest: 24 tasks, 0 problems;
- CPU-only harness verifier with `--skip-task-projection`: pass;
- default-off control unit tests: 5/5; accepted CPU and GPU records pass the
  independent raw-series/source/profiler/graph/JIT auditor;
- false-identity/schema adversarial tests: 10/10; the canonical v3 bundle passes its
  Git-bound source/provenance/kernel audit, and the detailed live B200
  pointer/tensor/context/leaf audit passes both buckets;
- Python and shell syntax, targeted lint, stock AST identity, generic-runner
  zero-diff, evidence hashes/audits, and clean-tree checks: pass.

Every focused/compatibility CPU invocation hid CUDA and asserted
`torch.cuda.is_initialized() == false`.

Task00 defines the `--skip-task-projection` invocation as its complete CPU
verifier because generated tensor tables require the configured GPU
environment. The unskipped verifier was also run: every contract/harness check
passed and only the documented 48-file no-CUDA task projection failed. No
generated task or oracle file was rewritten.

## External boundary

This host has four B200s and no GLM-5.2 checkpoint shards, so it cannot execute
the immutable eight-rank TP8/DP8/EP8 server acceptance. The committed external
test is deliberately non-MTP and targets per-rank exact DECODE M16/M32 through
global B128/B256 under DP8 attention. It requires checkpoint accuracy,
topology/local-shape traces, graph hit and kernel identity, no capture-time
JIT, three alternating series, and containing-server improvement.

That unavailable hardware gate is the only remaining acceptance item. Under
the plan's honest terminal-state rule, it does not keep the task active:
the committed disposition is `external-acceptance-candidate`, feature default
off, pending the command in `EXTERNAL_ACCEPTANCE.md`.
