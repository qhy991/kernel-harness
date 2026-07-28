# Completion audit

**Result: the required M32 eager performance gate fails. The honest terminal
state is `no-replacement`; stock remains active and production remains
default-off.**

This audit was completed CPU-only after the selected GPU bundle. It did not
initialize CUDA or modify the benchmark results.

## Governing inputs

| Input | SHA-256 / identity |
|---|---|
| `plans/27_attn_o_decode_direct_nk.md` | `bf39b5a3db4e15b46558fc676ec5be4d733e9a40cf118d2205e468faad9a487c` |
| `plans/COMMON_RULES_V2.md` | `192bf98607af6712bda6a8e9e93efd3fa0541ea53f273e01b732796b48b308cc` |
| legacy `COMMON_RULES.md` | `0612670f26935ac16b9f6b1218d0f1579d46c21accd9d5a35ed7a78270cd3599` |
| `ENVIRONMENT_AUDIT.md` | `b388115c80d8ec8bf98c09ad7f2eb04d3f35587c58b813792848c088963f0558` |
| frozen V2 Kernel-Harness commit | `c1c48c3d1e826c243727ed45d52ef8dbfeb3f701` |
| exact-apply task extension | `4b65c03545ae3836f25997916b49dbc46daa5409` |
| callable-owned harness/tests | `369e275876fd43b2e84b65c6b847d193c05ce2ab` |
| exact-dispatch/internal-fallback closure | `19e0733fa08f535126d9f5978d9f88de6787c052` |
| measured Kernel-Harness commit | `19e0733fa08f535126d9f5978d9f88de6787c052`, with exact `c1c48c3...` ancestry |
| default-off control Kernel-Harness source | `fb525d9ece5c84eeb10f7209afc47f6d1edbf532`, with exact `c1c48c3...` ancestry |
| independent default-off auditor | `9a841528088a997f04affc39a96affbce0ceff3f` |
| fail-closed harness identity auditor | measured Kernel-Harness commit above |
| SGLang measured/final source | `150469614f69829c91b3493efcf51a6e12f54e8b` |

The named task-10 report, experiment ledger, raw paired results, graph
evidence, NCU, SASS, and candidate patch were audited in place as read-only
evidence. Their fixed-N/K winner and rejected registry/repacking/Triton
variants were continued rather than rerun. The task-00 evidence was not
copied; its exact validated V2 commit was integrated as an ancestor before
diagnostic timing.

## Plan and review-blocker matrix

| Requirement | Evidence and resolution | Status |
|---|---|---|
| Real current path and packed production ABI | Source and tests prove `GlmMoeDsaForCausalLM -> DeepseekV2AttentionMLA.forward_mla -> o_proj -> Fp8LinearMethod.apply`, local M16/M32, N6144/K16384, BF16 output, FP8 tensors, and int32 UE8M0 scales. | pass |
| GLM-5.2-only reachability | Constructor gate includes architecture/model type plus `head_dim=192`, max positions 1048576, `index_share_for_mtp_iteration=true`, hidden size 6144, DSA target layer, and no next-N/MTP layer. GLM-5.1 and non-target constructor tests are negative. The wrong `Glm4MoeAttention` marker is absent. | pass |
| Actual local topology | Gate requires attention TP1 and `o_proj.input_size_per_partition == 16384`; attention TP8/local K2048 is negative. | pass |
| Weight lifecycle | A real constructor-to-`process_weights_after_loading` test starts with float32 block scales, preserves ordinary DeepGEMM recognition and packing, then proves int32 scale shape `(6144,32)`, stride `(1,6144)`, before binding the immutable post-load runner. Unmarked behavior is unchanged. | pass |
| Lowest normal dispatch and fixed-N/K specialization | The layer-private post-load runner receives the packed weight/scale ABI and calls the custom DeepGEMM operation with `compiled_dims="nk"` only for exact guarded calls. | pass |
| No global/legacy registry interference | No task-27 diff exists in `ModelRunner`, `BaseRunner`, `BaseCudaGraphRunner`, or `DecodeCudaGraphRunner`. The task ContextVar carries only `(mode,local_m)` and never writes or nests legacy `_forward_mode`/`_forward_m`. No archived GLM52 registry selects the candidate. | pass |
| Exact supported context | Initial scope is exact `ForwardMode.DECODE` and local M16/M32. `TARGET_VERIFY`, extend/prefill, M64, and other buckets are strict singleton no-ops and stock. The supported dedicated manager restores on normal and exceptional exit; tests preserve a pre-existing legacy mode, M, and scope exactly. | pass |
| Real O-call scope and restore | The final focused test executes `DeepseekMLAForwardMixin.forward_absorb_core` on CPU and observes task metadata only around the actual marked O call for DECODE M16/M32. Unsupported modes/sizes see no task context, and both task and legacy contexts restore. | pass |
| Equal operation-context boundary | Candidate selection remains inside the existing `Fp8LinearMethod.apply` `op_context`; stock `apply` is AST-identical to base. Candidate and stock exact-apply evidence uses the same quantization-plus-GEMM boundary. | pass |
| Canonical V2 workload/callable | `linear_attn_o_apply_decode_m16/m32` are distinct `fp8_linear_apply` workloads with BF16 `x_bf16`, eager+graph, and the production `Fp8LinearMethod.apply` source symbol. The stock runner owns only stock state; the callable owns/configures/caches the separate candidate over the exact shared x/weight/scale objects and never calls `runtime.reference`. | pass |
| Reference pin and exact candidate dispatcher | Both `SGLANG_GLM52_OPT` and the task flag are pinned to zero at runner import, again before candidate loading, and again before runtime imports. The callable fails closed unless family/M/N/K, shared tensor identities, exact production dispatcher pointer, SM100, JIT DeepGEMM, packed UE8M0, and `DEEPGEMM_SUPPORTS_COMPILED_DIMS` all match. Twelve CPU adversarial tests cover every guard. | pass |
| Stock denominator unchanged | Both stock `Fp8LinearMethod.apply` and `deepgemm_w8a8_block_fp8_linear_with_fallback` are AST-identical to base. Disabled/unmarked tests prove no candidate hot-path tax; selection is prebound after loading. | pass |
| Immediate fallback and one quantization | All host-visible tensor, shape, stride, dtype, device, scale, recipe, identity/version, and build checks occur before quantization. The defensive post-quant helper exactly preserves registry-first dispatch, then stock DeepGEMM/bias, with one quantization. Focused tests assert ordering and counts. | pass |
| Fake/meta/compile contract | Custom-op FakeTensor/meta and `torch.compile` coverage pass. | pass |
| JIT and cache identity | Runtime records the distinct `GEMM_NT_F8F8BF16_COMPILED_NK`, `compiled_dims="nk"`, N6144/K16384 cache identity and exact M16/M32 prewarm set. Every schema-v2 result reports no compile or cache mutation during capture/timing. | pass |
| Unsupported ABI/build fallback | Focused tests cover shape, scale shape/stride/dtype/device, tensor device/dtype/layout, bias/static scale, block recipe, SM/build, stale identity/version, unmarked linears, and indexer/non-target paths. All use stock. | pass |
| Correctness, stream, eager, capture, replay | Exact finite BF16 outputs, required shape/stride, nondefault stream, independent graph capture, input mutation, output poisoning, deterministic replay, graph hits, fallback counts, and context restore all pass in raw V2 evidence. | pass |
| No extra kernel/allocation | Exact apply has the same two kernel events on both sides; graph node counts match. Candidate/stock allocation live, peak, and residual deltas are equal for M16/M32. | pass |
| Three alternating same-GPU series | Each of four canonical exact-apply workloads has three same-process AB/BA/AB series, warmup 5, repeat 50, and 100 ordered samples per series on one physical B200. The full portfolio and profiler ran in one scheduler wrapper call recorded in `evidence/gpu-bundle-20260728-v7/INVOCATION.txt`. | pass |
| Uniform four-estimator 1.03 performance gate | Independent raw-pair recomputation passes M16 eager and both graph buckets. M32 eager's per-series minimum estimators are 0.9968/0.9994/1.0030; its schema-v2 aggregate also has threshold 1.03 and `performance_gate_passed=false`. Task-local eager 1.00 logic was an impermissible weakening and is corrected. | **fail — no-replacement** |
| Device-code identity | Captured kernel names distinguish candidate fixed N6144/K16384 from stock dynamic N0/K0 while preserving the quantizer and graph topology. Prior NCU/SASS evidence was reused; no broad new profiler portfolio was launched. | pass |
| Frozen V2 dependency | Exact `c1c48c3...` is an ancestor of measured commit `19e0733...`. Task00's complete CPU verifier passed before the wrapper; the full unskipped verifier passed inside it. All four results pass the schema-v2 auditor. | pass |
| Harness stock/candidate identity | The discarded custom driver and schemas are categorically rejected. Runner-owned stock state and callable-owned candidate state are distinct but share exact tensors; both defaults are pinned off before imports and the callable cannot delegate. Every eager/graph profile distinguishes dynamic stock N/K from fixed candidate N6144/K16384. The B200 runtime audit proves the exact dispatcher pointer, zero DECODE internal stock fallbacks, one compiled-N/K hit per bucket, and exact stock fallback for unsupported modes. | pass |
| Default-off control vs unmodified HEAD | Exact base statement/method source is pinned to `0a723222...`; patched measurement is `e57b4048...`. CPU AB/BA/AB shows at most +26.7611 ns per MLA O call and +92.90197 ns once during weight processing. One held-B200 wrapper gives M16 1.001388/1.000780/0.994735 and M32 1.003028/0.993755/0.989964 against a 0.97 floor, exact outputs, identical two-event/two-node profiles, and no timed JIT. Independent audit recomputes all metrics from raw samples. | pass |
| Default-off and production gate | `SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK` defaults false. A manual, checkpoint-backed, non-MTP TP8/DP8/EP8 gate and trace checklist are committed; TARGET_VERIFY is explicitly excluded. Because the local performance gate already failed, external hardware is not a pending acceptance condition for this result. | default-off |
| Source/resource discipline | Only the two authorized worktrees contain source/test/evidence changes. Installed packages and remote state are unchanged. Root remained 17 GiB free; the bundle checks the 8-GiB floor before every expanding step. | pass |

## Measured stop rule

The independently recomputed minimum of
`pooled/order-balanced/AB-median/BA-median` in each exact-apply series is:

- M16 eager: 1.0520x, 1.0528x, 1.0645x.
- M16 graph: 1.3481x, 1.3489x, 1.3567x.
- M32 eager: 0.9968x, 0.9994x, 1.0030x.
- M32 graph: 1.0917x, 1.1119x, 1.0968x.

For M32 eager, the full four-estimator vectors are
1.0302/1.0050/0.9968/1.0133,
1.0116/1.0113/0.9994/1.0233, and
1.0030/1.0057/1.0031/1.0084.

The old packed-FP8 leaf workload was not repurposed. The shared V2 contract
requires at least 1.03 in every required series and may not be weakened by a
task-local eager non-regression threshold. All three exact-apply eager M32
series are below 1.03, so the plan's stop rule requires `no-replacement`.

The authoritative performance record is the inherited schema-v2
`evidence/gpu-bundle-20260728-v7/apply_m32_eager.json` and its inherited
auditor output. The task-local summary and analyzer log generated by the
rejected 1.00-eager revision are deliberately excluded. `runtime_contract`
and identity/profile records remain diagnostic route evidence.

The denominator-only control is independently retained under
`evidence/default-off-control-20260728-v1/`. Its raw CPU and GPU artifacts are
byte-identical to the retained cache records, and its `SHA256SUMS` covers the
invocation, source-bound explanation, and audit reports.

The pre-ancestry v2 bundle is cache/history-only. v3 is schema-valid
historical evidence but lacks final callable ownership; v4 failed eager
non-regression; v5 is a rejected mixed directory. The committed v6 evidence
is preserved byte-for-byte and was not rewritten. v7 is diagnostic only and
fails the campaign performance gate.

## CPU validation

After the final source change:

- focused attention-O tests: 35/35;
- existing GLM52 registry tests: 11/11;
- existing MoE-overlap tests: 4/4;
- serving-native V2 adversarial tests: 30/30;
- serving-native selftest: 42 workloads;
- testbench structural selftest: 24 tasks, 0 problems;
- CPU-only harness verifier with `--skip-task-projection`: pass;
- callable/flag/shape/tensor/build/dispatcher adversarial tests: 12/12;
- default-off control unit tests: 5/5; retained CPU and GPU records pass the
  independent raw-series/source/profiler/graph/JIT auditor;
- false-identity/schema adversarial tests include a direct assertion that
  diagnostic v7 produces `no-replacement`; its Git-bound route identity still
  passes at both buckets;
- Python and shell syntax, targeted lint, stock AST identity, generic-runner
  zero-diff, evidence hashes/audits, and clean-tree checks: pass.

Every focused/compatibility CPU invocation hid CUDA and asserted
`torch.cuda.is_initialized() == false`.

Task00 defines the `--skip-task-projection` invocation as its complete CPU
verifier because generated tensor tables require the configured GPU
environment. The full unskipped verifier then ran inside the same diagnostic GPU
wrapper and passed, including `24 task dirs are in sync with glm52_ops`. No
generated task or oracle file was rewritten.

## External boundary

This host has four B200s and no GLM-5.2 checkpoint shards, so it cannot execute
the immutable eight-rank TP8/DP8/EP8 server test. That limitation does not
determine this disposition: the locally runnable M32 eager gate already
failed. The committed non-MTP command remains a future diagnostic recipe, not
a pending promotion gate for this candidate. Stock stays active.
