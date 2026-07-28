# GLM-5.2 attention O decode direct fixed-N/K

**Disposition: external-acceptance-candidate; production default remains off.**

The accepted performance bundle was measured only after the exact frozen
task00 commit `c1c48c3...` became an ancestor and its complete CPU contract
gate passed. The earlier patch-equivalent but non-ancestral bundle is excluded
from every number below.

The normal SGLang FP8 layer path now has a layer-private, post-load bound
DeepGEMM runner for the exact GLM-5.2 DSA O projection. It replaces only the
DeepGEMM template identity with `compiled_dims="nk"` for exact non-speculative
`DECODE` M16/M32. It does not use the archived GLM52 registry, mutate global
forward-mode state, repack inside the timed call, or add a CUDA node or
allocation.

All locally runnable task-27 gates pass. The checkpoint-backed
TP8/DP8/EP8 server lane is impossible on this four-B200 host, so the feature
stays opt-in and this is not a production win.

## Enable and fallback policy

The default is
`SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK=0`.

| Condition | Direct fixed-N/K | Result |
|---|---:|---|
| Flag on; exact GLM-5.2 target DSA O layer; attention TP1; local `[M,16384]`; M16/M32; exact `ForwardMode.DECODE`; packed FP8/int32 UE8M0 ABI; SM100/JIT build | yes | quantize once, then `fp8_gemm_nt(..., compiled_dims="nk")` |
| `TARGET_VERIFY`, prefill/extend, M other than 16/32 | no | unchanged stock path |
| GLM-5.1, next-N/MTP layer, non-DSA model, or another FP8 linear | no | unchanged stock path |
| attention TP8 / local K2048, wrong N/K/dtype/layout/scale/device/block recipe, bias/static activation scale, stale weight identity/version, or unsupported build | no | immediate stock fallback |
| Feature flag absent or false | no | stock callable and behavior |

This task does not claim general EAGLE/MTP coverage. In particular,
`TARGET_VERIFY` is classified as extend by SGLang and remains stock. The
external gate is explicitly non-MTP.

## Real reachability and weight lifecycle

The marked path is:

```text
GlmMoeDsaForCausalLM
  -> DeepseekV2AttentionMLA.forward_mla
  -> RowParallelLinear(o_proj)
  -> Fp8LinearMethod.apply
  -> dynamic BF16 -> FP8 activation quantization with packed UE8M0 scale
  -> layer-private Glm52AttnODecodeDirectNkRunner
  -> deep_gemm.fp8_gemm_nt(..., compiled_dims="nk")
  -> BF16 [M,6144]
```

Construction is limited by the stable GLM-5.2 fingerprint:
`architectures=("GlmMoeDsaForCausalLM",)`,
`model_type="glm_moe_dsa"`, `head_dim=192`,
`max_position_embeddings=1048576`,
`index_share_for_mtp_iteration=true`, hidden size 6144, DSA, target layer,
attention TP size 1, and `o_proj.input_size_per_partition=16384`.

The pre-load task runner is deliberately recognized by
`process_weights_after_loading_block_quant`, so the ordinary DeepGEMM UE8M0
packing still occurs. After packing, the runner binds the immutable weight and
scale identities plus the validated build ABI. A real constructor-to-weight
processing test starts with float32 block scales and proves the resulting
int32 scale is shape `(6144,32)` with stride `(1,6144)`. This closes the
weight-lifecycle hole without changing unmarked `Fp8LinearMethod` instances.

## Paired B200 result

One scheduler invocation held the complete eight-workload AB/BA portfolio,
all three independent series, and the profiler captures on physical GPU 1
(`GPU-5b9be10b-5bfc-b658-9b31-f7ae8516dc54`). Stock and candidate therefore
used the same device. Every result is schema V2, retains raw ordered samples,
and has a clean auditor result.

| Boundary | Bucket | Mode | Three paired median speedups | Task-27 threshold | Result |
|---|---:|---|---|---:|---|
| exact `Fp8LinearMethod.apply` | M16 | eager | 1.0669 / 1.0716 / 1.0624 | 1.00 | pass |
| exact `Fp8LinearMethod.apply` | M16 | CUDA Graph | 1.3996 / 1.3599 / 1.3839 | 1.03 | pass |
| exact `Fp8LinearMethod.apply` | M32 | eager | 1.0395 / 1.0345 / 1.0263 | 1.00 | pass |
| exact `Fp8LinearMethod.apply` | M32 | CUDA Graph | 1.2050 / 1.2044 / 1.1839 | 1.03 | pass |
| packed GEMM leaf | M16 | eager | 1.1585 / 1.0932 / 1.1477 | 1.03 | pass |
| packed GEMM leaf | M16 | CUDA Graph | 1.4148 / 1.3567 / 1.4026 | 1.03 | pass |
| packed GEMM leaf | M32 | eager | 1.0936 / 1.0970 / 1.0985 | 1.03 | pass |
| packed GEMM leaf | M32 | CUDA Graph | 1.2277 / 1.1749 / 1.2220 | 1.03 | pass |

The task-specific stop rule requires exact-layer eager non-regression
(`>=1.00x`) and graph `>=1.03x`; all eight lanes pass. The generic V2
`1.03x in every series` promotion signal is intentionally also recorded:
it is **false** because exact-layer eager M32 series 3 is 1.0263x. This is
another reason the candidate is not enabled by default and no production
performance claim is made.

## Default-off control against unmodified HEAD

The patched A/B performance workloads share two disabled-path costs that are
not present at unmodified SGLang commit `0a723222...`: one missing-marker
`getattr` around each MLA O call and one runner-identity comparison during
post-load weight processing. A separate control therefore compares the exact
base statement/method with the patched default-off statement/method.

The CPU-only AB/BA/AB control did not initialize CUDA. Its maximum positive
series-median deltas were 26.7611 ns for the O-call branch (250 ns budget) and
92.90197 ns for the one-time weight-processing comparison (1000 ns budget).

One scheduler-wrapper invocation then retained M16/M32, all three AB/BA/AB
series, profiler captures, and independent graph captures on the same
physical B200:

| Bucket | Three HEAD / patched-default-off median speedups | Floor | Result |
|---|---|---:|---|
| M16 | 1.001388 / 1.000780 / 0.994735 | 0.97 | pass |
| M32 | 1.003028 / 0.993755 / 0.989964 | 0.97 | pass |

The worst observed delta was a 1.00% slowdown. Both sides returned exact
output, launched the same two profiler kernels, captured the same two graph
kernel nodes, and showed no timed JIT/import/cache activity. The feature and
legacy flags were zero. This is a focused statement/method control, not an
unmodified-checkout checkpoint server benchmark; it prevents the patched
denominator from hiding default-off host overhead without overstating
production coverage.

Raw samples, source identities, invocation, hashes, and independently
recomputed audits are in
[`evidence/default-off-control-20260728-v1/`](evidence/default-off-control-20260728-v1/).

## Fairness, graph, and fallback audits

- Stock `Fp8LinearMethod.apply` and
  `deepgemm_w8a8_block_fp8_linear_with_fallback` remain structurally identical
  to the parent checkout. Candidate selection is inside the same existing
  `op_context` boundary.
- Exact-layer eager stock and candidate each launch exactly two kernels:
  the same activation quantizer followed by one DeepGEMM GEMM. The candidate
  GEMM name encodes fixed `N=6144,K=16384`; stock encodes dynamic `N=0,K=0`.
- CUDA Graph captures are independent. Exact-layer graphs contain two nodes
  on both sides; leaf graphs contain one. Node types/counts are unchanged,
  only the expected GEMM identity differs.
- M16 allocation deltas are identical at 196608 live / 460800 peak bytes;
  M32 deltas are identical at 393216 / 921600 bytes. Residual delta is zero.
- M16 and M32 outputs are exact, finite, BF16, shape/stride correct, and exact
  on a nondefault stream. Capture/replay input mutation and output poisoning
  pass.
- Supported decode records one direct hit. `TARGET_VERIFY` and prefill record
  zero direct hits and exact stock output. Task-local and legacy contexts are
  restored.
- Static tensor/device/scale ABI checks occur before quantization. The
  defensive post-quant miss performs registry-first stock dispatch and then
  stock DeepGEMM/bias with exactly one quantization.
- The compiled-N/K operation has a separate precompile/cache identity and only
  M16/M32 are prewarmed. The audit detects no JIT during capture or timing.

Machine-readable details are in
[`evidence/gpu-bundle-20260728-v3/summary.json`](evidence/gpu-bundle-20260728-v3/summary.json)
and
[`evidence/gpu-bundle-20260728-v3/runtime_contract.json`](evidence/gpu-bundle-20260728-v3/runtime_contract.json).

## False-identity re-audit

The discarded untracked `validation_driver.py` had a real stock-versus-stock
defect and no result from it is admissible. The file is absent, and an
exhaustive task-cache inventory found no benchmark command, artifact
provenance, or result using that driver, its removed route helper, or either
retired custom schema. Cache v1--v3 are all canonical
serving-native V2 bundles; v1 remains a rejected performance attempt, v2
remains a rejected ancestry attempt, and only v3 is retained. The incomplete
cache v4 runtime fragment has `pass=false` and is not evidence.

The new fail-closed auditor binds every v3 runner/workload/candidate hash to
its recorded Git commit, proves separate stock/candidate constructors and
private-DECODE candidate scope, and requires dynamic stock N/K versus fixed
candidate N6144/K16384 in every eager and graph kernel group. Adversarial CPU
tests send every retained result through the inherited
`serving_native/audit_result.py`, reject the retired schemas as invalid and
non-promotable, and reject the obsolete command/helper plus a forced
stock-versus-stock profile.

A minimal follow-up B200 audit at Kernel-Harness `c5d74015...` expands the
original compact runtime assertion. Both M16 and M32 prove distinct
method/layer/runner identities, shared input/weight/scale tensor identities,
the exact stock function pointer, the bound candidate weight/scale pointers,
one real compiled-NK leaf launch under exact private `DECODE`, zero
`TARGET_VERIFY`/prefill hits, and context restoration. This audit does not
replace or add a performance series; it confirms that accepted v3 was not
stock versus stock. Details are in
[`evidence/harness-identity-audit-20260728-v1/`](evidence/harness-identity-audit-20260728-v1/)
and
[`analysis/harness_identity_rejection.md`](analysis/harness_identity_rejection.md).

## Review-blocker closure

- The incorrect `Glm4MoeAttention` marker is absent. Positive reachability is
  through `GlmMoeDsaForCausalLM` and `DeepseekV2AttentionMLA.o_proj`.
- GLM-5.1 and attention-TP8/local-K2048 constructor tests are negative.
- No task-27 diff remains in `ModelRunner`, `BaseRunner`, or
  `DecodeCudaGraphRunner`.
- The dedicated ContextVar carries only `(mode,local_m)`. It never writes or
  nests legacy GLM52 `_forward_mode`/`_forward_m`; unsupported modes and sizes
  are strict no-ops.
- `TARGET_VERIFY` is excluded even when M is 16/32.
- The stock denominator is unchanged. A disabled/unmarked hot-path test and
  the post-load bound runner prevent the earlier denominator-only Python tax.
- FakeTensor/meta and `torch.compile` custom-op coverage pass.
- Constructor, true weight processing, UE8M0 packing, post-load binding, and
  stale-weight fail-closed tests pass.

## Source and validation identity

- SGLang base: `0a723222c`
- Initial source/test commit: `88c3fef15`
- Validated post-load binding commit:
  `17629734140c2a0de24c09cdca897a5746785b59`
- Manual non-MTP TP8/DP8/EP8 acceptance-test commit:
  `a65ac517b7e3923ae425a44abca7fde6784f66b6`
- Final real-MLA-call context test commit:
  `e57b4048a0b823e51baa48cd02a44290e4a3e9ea`
- Frozen Kernel-Harness V2 dependency:
  `c1c48c3d1e826c243727ed45d52ef8dbfeb3f701`
- Exact-apply V2 extension on the named dependency:
  `4b65c03545ae3836f25997916b49dbc46daa5409`
- Runtime-contract audit used by the GPU bundle:
  `df71ab898ad46d28a52615f75ba360e298ecac9c`
- Kernel-Harness commit measured by the accepted bundle:
  `30c5ad24d5372d907163109cbfc9cab92d2388f4`
- Kernel-Harness commit measured by the default-off control:
  `fb525d9ece5c84eeb10f7209afc47f6d1edbf532`
- Independent default-off auditor:
  `9a841528088a997f04affc39a96affbce0ceff3f`
- Fail-closed harness-identity auditor and live assertion commit:
  `c5d74015077bd8829a571c2b828301a47e7ce8b7`
- DeepGEMM distribution: `sgl-deep-gemm 0.1.4`; loaded
  `deep_gemm/_C.so` SHA-256
  `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`

CPU validation after the final source change:

- focused attention-O task tests: 34/34;
- existing GLM52 registry tests: 11/11;
- existing MoE-overlap tests: 4/4;
- serving-native V2 adversarial tests: 30/30;
- serving-native selftest: 42 workloads;
- testbench structural selftest: 24 tasks, 0 problems;
- harness verification with the documented CPU-only
  `--skip-task-projection` lane: pass;
- default-off control unit tests: 5/5; accepted CPU and GPU artifacts pass
  independent source/raw-series/profiler/graph/JIT audit;
- false-identity/schema adversarial tests: 10/10; accepted v3 passes the Git-bound
  source/provenance/kernel audit and the live pointer/leaf audit passes M16/M32;
- Python/shell compilation, targeted lint, diff checks, stock AST identity,
  and generic-runner zero-diff checks: pass.

The unskipped task-projection check requires the configured GPU environment to
render generated tensor tables; on this CPU lane it reports all generated
files stale. No forbidden generated task or oracle file was modified.

## External boundary and artifacts

The local host has four B200s and no GLM-5.2 checkpoint shards. It cannot run
the immutable TP8/DP8/EP8 checkpoint server gate. A manual SGLang acceptance
test has been added at
`test/manual/8-gpu-models/test_glm52_attn_o_decode_direct_nk.py`; it contains
only non-MTP launches, uses global B128/B256 for DP8 local M16/M32, alternates
stock/candidate over three series, and keeps the feature disabled on the stock
side. The exact command and trace checks are in
[`EXTERNAL_ACCEPTANCE.md`](EXTERNAL_ACCEPTANCE.md).

Artifact map:

- post-task00 V2 results and audits:
  [`evidence/gpu-bundle-20260728-v3/`](evidence/gpu-bundle-20260728-v3/);
- unmodified-HEAD/default-off raw control and independent audits:
  [`evidence/default-off-control-20260728-v1/`](evidence/default-off-control-20260728-v1/);
- stale-driver rejection, Git-bound v3 identity audit, and focused live
  pointer/leaf proof:
  [`evidence/harness-identity-audit-20260728-v1/`](evidence/harness-identity-audit-20260728-v1/);
- artifact hashes:
  [`evidence/gpu-bundle-20260728-v3/SHA256SUMS`](evidence/gpu-bundle-20260728-v3/SHA256SUMS);
- exact scheduler invocation:
  [`evidence/gpu-bundle-20260728-v3/INVOCATION.txt`](evidence/gpu-bundle-20260728-v3/INVOCATION.txt);
- exact task00 ancestry and CPU-gate record:
  [`evidence/gpu-bundle-20260728-v3/INTEGRATION_GATE.txt`](evidence/gpu-bundle-20260728-v3/INTEGRATION_GATE.txt);
- requirement-by-requirement completion audit:
  [`analysis/completion_audit.md`](analysis/completion_audit.md);
- experiment history:
  [`analysis/experiment_ledger.md`](analysis/experiment_ledger.md);
- pre-GPU blocker audit:
  [`analysis/pre_gpu_review.md`](analysis/pre_gpu_review.md);
- reproducible local harness:
  [`harness/`](harness/).

The earlier per-call ABI-dispatch bundle is retained under the task cache as
`evidence/gpu-bundle-20260728-v1`; it is negative evidence, not a performance
claim. The prior v2 bundle is also cache/history-only and rejected because its
patch-equivalent harness history did not contain the exact named task00
commit. No performance number in this report comes from v2. No remote state
or installed package was modified.
