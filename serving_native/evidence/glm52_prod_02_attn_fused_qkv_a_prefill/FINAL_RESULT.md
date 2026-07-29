# Task 02 final result

Date: 2026-07-29 UTC

## Terminal disposition

`external-acceptance-candidate`

The default-off production-integrated DeepGEMM compiled-N/K candidate passes
every locally runnable correctness, ABI, eager performance, graph-liveness,
fallback, code-generation, topology, and containing-region gate. The host has
four B200 GPUs and no exact GLM-5.2 FP8 checkpoint, so it cannot execute the
immutable checkpoint-backed TP8/DP8/EP8 server gate. This result is not a
`production-win`.

The measured implementation is bound to:

- Kernel-Harness `099e403d91d47fe8379b1ace31d7e46925cdb8f4`;
- SGLang `811ed57af0929bebc48a1655e7e666bac8cd75cd`;
- candidate SHA256
  `99e509e0755734f0391986b4f2262546d1feb23c3b334049d7cfcbc57a0d249d`;
- production `fp8_utils.py` SHA256
  `58657c2cfa1281dd6fac489791950b54586a868c51fbc9ba69b4621894e0f4ad`.

Both repositories were clean in all six final result artifacts. Evidence-only
commits descend from these implementation revisions.

## Selected production behavior

The SGLang environment flag is
`SGLANG_OPT_GLM52_FUSED_QKV_A_PREFILL_DIRECT_NK`, whose default is false. When
explicitly enabled, the layer-private runner is installed only for the exact
GLM-5.2 model fingerprint, replicated attention TP1, checkpoint-packed
FP8/UE8M0 weight ABI, no LoRA, `ForwardMode.EXTEND`, and local `M=4096`.
Runtime tensor checks require exact N2624/K6144, packed scale shapes/strides,
block recipe, dtype, device and output dtype. Unsupported mode, model, layer,
shape, ABI, topology, graph context, bias or LoRA selects stock before a
candidate launch. Candidate invocation errors propagate; they never become
stock candidate timings.

The only kernel delta is stock `compiled_dims=""` to candidate
`compiled_dims="nk"`. The production quantizer, packed activation and weight
scales, BF16 output, allocation policy, stream, split views, both RMSNorm
kernels and all non-target work remain unchanged. PDL remains false.

## Final clean same-process eager gates

Each row has three independent 50-pair AB/BA series after warmup. The pooled,
order-balanced, AB and BA columns are aggregate diagnostics; promotion also
required all four estimators to pass independently in every series.

| Boundary | Pooled | Order-balanced | AB median | BA median | Gate |
|---|---:|---:|---:|---:|---|
| packed GEMM leaf | 1.173894x | 1.170171x | 1.141853x | 1.199191x | pass |
| BF16 quantize + packed GEMM apply | 1.091133x | 1.099412x | 1.087692x | 1.111258x | pass |
| projection + split + two RMSNorm | 1.114767x | 1.113804x | 1.097671x | 1.130173x | pass |

Per-series estimators:

| Boundary / series | Pooled | Order-balanced | AB | BA |
|---|---:|---:|---:|---:|
| leaf 1 | 1.186204x | 1.188637x | 1.160581x | 1.217372x |
| leaf 2 | 1.166558x | 1.161475x | 1.137780x | 1.185663x |
| leaf 3 | 1.170507x | 1.168960x | 1.131806x | 1.207334x |
| apply 1 | 1.091520x | 1.100075x | 1.098347x | 1.101806x |
| apply 2 | 1.088693x | 1.096668x | 1.090595x | 1.102776x |
| apply 3 | 1.097450x | 1.103097x | 1.078588x | 1.128164x |
| region 1 | 1.105512x | 1.113644x | 1.109668x | 1.117635x |
| region 2 | 1.131662x | 1.097535x | 1.083918x | 1.111323x |
| region 3 | 1.130029x | 1.137023x | 1.105641x | 1.169296x |

The minimum required estimator across all final eager series is 1.078588x,
above the 1.03 threshold.

The fail-closed schema-v2 auditor was rerun with file verification on all six
clean artifacts. The three eager artifacts returned `valid=true`,
`performance_gate_passed=true`, no errors and no warnings.

## Correctness and ABI

All timed lanes passed bitwise stock equality before timing, after timing, and
on fresh inputs. There were no candidate fallbacks, reference delegations or
trusted stock-configuration calls after candidate selection.

The final adversarial probe passed:

- random, zero, ramp, extreme-finite and quantizer-boundary BF16 inputs;
- all 48 packed K128 exponent groups and the N-tail 64;
- exact activation/weight scale shape, int32 dtype, stride, identity and
  immutability;
- poisoned stock and candidate outputs with complete overwrite;
- non-default stream execution;
- repeated packed-scale mutation that changed output while preserving bitwise
  stock/candidate equality;
- BF16 `[4096,2624]` output and immutable production weight scales.

Every full-output comparison covered 10,747,904 elements with zero mismatch
and zero maximum absolute difference. DeepGEMM state remained
`num_sms=148`, tensor-core target 100 and PDL=false. The process environment
recorded the production feature flag as `"0"`; the harness explicitly invoked
the candidate rather than silently enabling production.

## CUDA Graph semantic liveness

Production tracing established eager prefill, so graph performance is
diagnostic and cannot promote or reject this candidate. Nonetheless, all three
independent graph lanes passed bitwise correctness, deterministic replay,
post-capture input mutation, output poison overwrite, stable pointer,
non-default stream, independent stock/candidate capture, zero fallback and
zero forbidden-node checks.

| Boundary | Candidate node count | Candidate ordered nodes | Diagnostic pooled ratio |
|---|---:|---|---:|
| leaf | 1 | compiled-N/K DeepGEMM | 1.015262x |
| apply | 2 | stock quantizer, compiled-N/K DeepGEMM | 1.004949x |
| region | 4 | stock quantizer, compiled-N/K DeepGEMM, q RMSNorm, k RMSNorm | 1.010302x |

The candidate GEMM graph node has grid `[148,1,1]`, block `[256,1,1]`,
cluster `[2,1,1]`, and 210,732 bytes shared memory. The split operations remain
views and add no node. The graph artifacts correctly self-audit as
`VALID_NON_WIN`; that is diagnostic under the frozen eager production mode,
not a failed required lane.

## Device-code proof

The selected A1 kernel uses 54 registers and no local spill. Its PTX contains
16 `tcgen05.mma.cta_group::2` instructions and zero group-1 MMA instructions;
its SASS contains 16 `UTCQMMA.2CTA` instructions. CUDA Graph introspection
proves actual two-CTA cluster geometry. PTX, SASS, ELF metadata, resource
usage, NCU reports and their hashes are retained in the manifest.

## Validation and rollback

The implementation passed 20 focused SGLang tests, 56 serving-native tests,
the 47-workload serving-native selftest, the 24-task structural selftest,
Python compilation and diff checks. The final repository-wide verifier passed,
including task synchronization and knowledge validation. Its only advisory was
the pre-existing absence of the optional `runs/index.jsonl` pointer file.
Project-wide Ruff still reports pre-existing style debt in untouched portions
of the large SGLang files; no broad autoformat churn was introduced.

Rollback is immediate: leave
`SGLANG_OPT_GLM52_FUSED_QKV_A_PREFILL_DIRECT_NK` unset or set it to `0`.
Production is already in that state. The external procedure in
`EXTERNAL_ACCEPTANCE.md` is mandatory before any default-on change.
