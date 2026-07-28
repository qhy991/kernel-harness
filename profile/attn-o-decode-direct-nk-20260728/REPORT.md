# GLM-5.2 attention O decode direct fixed-N/K

**Disposition: no-replacement; stock remains active and production default
remains off.**

The final diagnostic bundle was measured only after the exact frozen
task00 commit `c1c48c3...` became an ancestor, the callable-owned
`Fp8LinearMethod.apply` workloads passed adversarial CPU review, and the full
unskipped harness verifier passed inside the GPU lease. The final v7 bundle
also pins both reference controls before candidate/SGLang imports and proves
the exact dispatcher did not take its internal stock fallback. It is not
promotion evidence: its canonical schema-v2 M32 eager result records
`performance_gate_passed=false` at the campaign threshold of 1.03.

The normal SGLang FP8 layer path now has a layer-private, post-load bound
DeepGEMM runner for the exact GLM-5.2 DSA O projection. It replaces only the
DeepGEMM template identity with `compiled_dims="nk"` for exact non-speculative
`DECODE` M16/M32. It does not use the archived GLM52 registry, mutate global
forward-mode state, repack inside the timed call, or add a CUDA node or
allocation.

The V2 reference runner owns and caches only the stock method/layer. The task
callable separately constructs and caches an identically configured candidate
method/layer, shares the exact BF16 input and packed weight/scale tensor
objects, invokes production
`configure_glm52_attn_o_decode_direct_nk`, verifies the method/build/shape
identity, requires the method pointer to be exactly
`deepgemm_w8a8_block_fp8_linear_attn_o_decode_direct_nk_dispatch`, enters the
private exact-DECODE context, and calls
`Fp8LinearMethod.apply`. It has no reference-delegation API.

Correctness, reachability, route identity, fallback, stream, graph, allocation,
and default-off controls pass locally. The required uniform performance gate
does not: all three M32 eager series are below 1.03. Under
`COMMON_RULES_V2.md` and the task stop rule, that local failure terminates the
task as `no-replacement`; unavailable TP8 hardware is not the deciding
blocker.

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

One scheduler invocation held the four canonical exact-apply workloads, all
three independent 50-pair alternating series, the eager profiler captures,
and independent graph captures on physical GPU 0
(`GPU-30b619de-87f2-1862-0d07-a595da8fe417`). Stock and candidate therefore
used the same device. Every result is inherited schema V2, retains raw ordered
samples, and has a clean auditor result.

Each series cell below is
`pooled / order-balanced / AB-median / BA-median`, independently recomputed
from its raw ordered pairs:

| Bucket / mode | Series 1 | Series 2 | Series 3 | Result |
|---|---|---|---|---|
| M16 eager | 1.0818 / 1.0664 / 1.0520 / 1.0810 | 1.0664 / 1.0629 / 1.0528 / 1.0730 | 1.1006 / 1.0759 / 1.0645 / 1.0875 | pass |
| M16 CUDA Graph | 1.3495 / 1.3523 / 1.3481 / 1.3564 | 1.3588 / 1.3530 / 1.3572 / 1.3489 | 1.3706 / 1.3676 / 1.3567 / 1.3785 | pass |
| M32 eager | 1.0302 / 1.0050 / 0.9968 / 1.0133 | 1.0116 / 1.0113 / 0.9994 / 1.0233 | 1.0030 / 1.0057 / 1.0031 / 1.0084 | **fail** |
| M32 CUDA Graph | 1.0979 / 1.0980 / 1.1043 / 1.0917 | 1.1187 / 1.1144 / 1.1119 / 1.1169 | 1.1009 / 1.1018 / 1.0968 / 1.1068 | pass |

Task-local code had incorrectly weakened eager acceptance to non-regression
(`>=1.00x`). The shared V2 contract explicitly requires all four estimators in
every series to be at least 1.03 and cannot be weakened by task wording. The
raw M32 eager result itself uses threshold 1.03 and rejects the lane. The
task-local analyzer now recomputes all four estimators, uses 1.03 for every
mode, and emits `no-replacement` for this bundle. The older paired medians
1.0076/1.0099/1.0066 remain diagnostic only.

The v4 attempt is negative evidence: correctness and
graph gates passed, but eager M32 measured
1.0105x/0.9940x/1.0093x and failed the non-regression stop rule. The supported
private ContextVar scope was then changed from a generator-backed context
manager to a semantically equivalent dedicated manager; its CPU enter/exit
probe fell from about 0.81 to 0.43 microseconds, and all 35 focused SGLang
tests passed. The v6 run is preserved byte-for-byte and is not rewritten by
this audit. A mixed cache v5 directory was rejected because stale files
predated its lease. Diagnostic v7 used the same predeclared 50-pair series
only after all new CPU guards passed.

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
  on both sides. Node types/counts are unchanged, only the expected GEMM
  identity differs. The old packed-FP8 leaf workload was not repurposed or
  included in diagnostic v7.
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

Diagnostic machine-readable route and capture details are in
[`evidence/gpu-bundle-20260728-v7/runtime_contract.json`](evidence/gpu-bundle-20260728-v7/runtime_contract.json).
The task-local producer summary and analyzer log carrying the invalid
1.00-eager acceptance disposition are deliberately excluded. The
authoritative inherited performance document `apply_m32_eager.json` records
the failed gate.

## False-identity re-audit

The discarded untracked `validation_driver.py` had a real stock-versus-stock
defect and no result from it is admissible. The file is absent, and an
exhaustive task-cache inventory found no benchmark command, artifact
provenance, or result using that driver, its removed route helper, or either
retired custom schema.

The prior v3 bundle is valid schema-V2 historical evidence, but it is not
promotable under the final minimal design because the runner, rather than the
task callable, constructed the candidate layer. The fail-closed source audit
now requires:

- a runner-owned stock method/layer and no candidate configuration in the
  reference builder;
- a callable-owned distinct candidate method/layer over the exact same
  BF16/weight/scale objects;
- both reference-control flags pinned off;
- exact `fp8_linear_apply`, DECODE, M16/M32, N6144/K16384 guards;
- production configure plus private bound-runner identity;
- no reference delegation or legacy context;
- dynamic stock N/K versus fixed candidate N6144/K16384 in every eager and
  graph kernel group.

The v7 runtime audit proves those identities explicitly at M16 and M32,
records one actual compiled-N/K launch and zero internal stock fallback under
private `DECODE`, records zero `TARGET_VERIFY`/prefill hits with exactly one
stock fallback each, and proves both task-local and legacy context
restoration. It also binds the distinct
`GEMM_NT_F8F8BF16_COMPILED_NK` cache identity and M16/M32 prewarm set.
Adversarial CPU tests reject wrong flags, M/family/N/K, packed ABI, build
capability, graph mutation target, stock/candidate tensor alias drift,
reference delegation, retired schemas/commands, and stock-identical kernel
profiles. Details are in
[`evidence/gpu-bundle-20260728-v7/harness_identity_audit.json`](evidence/gpu-bundle-20260728-v7/harness_identity_audit.json)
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
  are strict singleton no-ops. The supported scope uses a dedicated
  low-overhead manager and restores on exceptions.
- `TARGET_VERIFY` is excluded even when M is 16/32.
- The stock denominator is unchanged. A disabled/unmarked hot-path test and
  the post-load bound runner prevent the earlier denominator-only Python tax.
- The canonical V2 runner constructs only stock state. The task callable owns
  the separate configured candidate and cannot invoke `runtime.reference`.
- Both `SGLANG_GLM52_OPT` and the task flag are pinned to zero at module
  import, again before candidate loading, and again before runtime imports.
- The candidate fails closed unless its method pointer is the exact production
  dispatcher and SM100/JIT/packed-UE8M0/`compiled_dims` support are all true.
- Graph input mutation selects `x_bf16` only for `fp8_linear_apply`; the
  existing packed-FP8 mutation target remains unchanged.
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
- Real-MLA-call context test commit:
  `e57b4048a0b823e51baa48cd02a44290e4a3e9ea`
- Final low-overhead private-context commit:
  `150469614f69829c91b3493efcf51a6e12f54e8b`
- Frozen Kernel-Harness V2 dependency:
  `c1c48c3d1e826c243727ed45d52ef8dbfeb3f701`
- Exact-apply V2 extension on the named dependency:
  `4b65c03545ae3836f25997916b49dbc46daa5409`
- Runtime-contract audit used by the GPU bundle:
  `df71ab898ad46d28a52615f75ba360e298ecac9c`
- Callable-owned exact-apply harness and adversarial tests:
  `369e275876fd43b2e84b65c6b847d193c05ce2ab`
- Exact-dispatch/internal-fallback closure:
  `19e0733fa08f535126d9f5978d9f88de6787c052`
- Kernel-Harness commit measured by diagnostic v7:
  `19e0733fa08f535126d9f5978d9f88de6787c052`
- Kernel-Harness commit measured by the default-off control:
  `fb525d9ece5c84eeb10f7209afc47f6d1edbf532`
- Independent default-off auditor:
  `9a841528088a997f04affc39a96affbce0ceff3f`
- Historical fail-closed harness-identity auditor commit:
  `c5d74015077bd8829a571c2b828301a47e7ce8b7`
- DeepGEMM distribution: `sgl-deep-gemm 0.1.4`; loaded
  `deep_gemm/_C.so` SHA-256
  `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`

CPU validation after the final source change:

- focused attention-O task tests: 35/35;
- existing GLM52 registry tests: 11/11;
- existing MoE-overlap tests: 4/4;
- serving-native V2 adversarial tests: 30/30;
- serving-native selftest: 42 workloads;
- testbench structural selftest: 24 tasks, 0 problems;
- harness verification with the documented CPU-only
  `--skip-task-projection` lane: pass;
- default-off control unit tests: 5/5; accepted CPU and GPU artifacts pass
  independent source/raw-series/profiler/graph/JIT audit;
- callable/flag/shape/tensor/build/dispatcher adversarial tests: 12/12;
- false-identity/schema adversarial tests include a fail-closed campaign-gate
  assertion; v7 passes the Git-bound source/provenance/kernel audit but is
  rejected for promotion by its M32 eager performance result;
- Python/shell compilation, targeted lint, diff checks, stock AST identity,
  and generic-runner zero-diff checks: pass.

The unskipped task-projection check requires the configured GPU environment to
render generated tensor tables; it passed inside the diagnostic single-GPU
wrapper (`24 task dirs are in sync`). No forbidden generated task or oracle
file was modified.

## External boundary and artifacts

The local host has four B200s and no GLM-5.2 checkpoint shards. A manual
SGLang TP8/DP8/EP8 test remains available for a future candidate at
`test/manual/8-gpu-models/test_glm52_attn_o_decode_direct_nk.py`; it contains
only non-MTP launches, uses global B128/B256 for DP8 local M16/M32, alternates
stock/candidate over three series, and keeps the feature disabled on the stock
side. It cannot rescue this candidate's already-failed local gate. The exact
command and trace checks are in
[`EXTERNAL_ACCEPTANCE.md`](EXTERNAL_ACCEPTANCE.md).

Artifact map:

- exact-dispatch diagnostic schema-v2 results and audits:
  [`evidence/gpu-bundle-20260728-v7/`](evidence/gpu-bundle-20260728-v7/);
- unmodified-HEAD/default-off raw control and independent audits:
  [`evidence/default-off-control-20260728-v1/`](evidence/default-off-control-20260728-v1/);
- historical stale-driver rejection and live pointer/leaf proof:
  [`evidence/harness-identity-audit-20260728-v1/`](evidence/harness-identity-audit-20260728-v1/);
- artifact hashes:
  [`evidence/gpu-bundle-20260728-v7/SHA256SUMS`](evidence/gpu-bundle-20260728-v7/SHA256SUMS);
- exact scheduler invocation:
  [`evidence/gpu-bundle-20260728-v7/INVOCATION.txt`](evidence/gpu-bundle-20260728-v7/INVOCATION.txt);
- exact task00 ancestry and CPU-gate record:
  [`evidence/gpu-bundle-20260728-v7/INTEGRATION_GATE.txt`](evidence/gpu-bundle-20260728-v7/INTEGRATION_GATE.txt);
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
commit. The schema-valid v3 bundle is historical but does not satisfy the
final callable-owned design. Cache v4 failed eager non-regression, mixed
directory v5 is rejected, and v7 closes identity while failing M32 eager.
The final decision uses v7 only as negative diagnostic evidence. The v6
bundle is unchanged. No remote state or installed package was modified.
