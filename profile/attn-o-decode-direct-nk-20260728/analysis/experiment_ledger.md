# Experiment ledger

## Frozen controls

### C0: inherited V2 contract

- **Source:** upstream Kernel-Harness
  `c1c48c3d1e826c243727ed45d52ef8dbfeb3f701`, present as the exact ancestor
  of the task extension.
- **Use:** schema-v2 result writer/auditor, AB/BA ordering, graph mutation and
  poison checks, profiler contracts, provenance, and fail-closed disposition.
- **Decision:** reused and extended for the exact `Fp8LinearMethod.apply`
  boundary; no historical task-00 evidence was copied into the claim.

### C1: historical packed-ABI frontier

- **Source:** the read-only task-10 report, ledger, raw series, graph traces,
  profiler reports, SASS, and candidate patch.
- **Finding:** `compiled_dims="nk"` was already a real device/graph win, while
  the archived Python registry/allocation/hit-counting integration erased the
  eager gain.
- **Decision:** do not repeat Triton, scale repacking, or the registry design.
  Preserve the same production packed ABI and move dispatch to a private
  normal-path runner.

### C2: false-identity harness rejection

- **Finding:** a discarded untracked pre-V2 `validation_driver.py` used one
  stock `Fp8LinearMethod` for both labels and referenced a removed route
  helper. Its two custom schemas cannot support a performance claim.
- **Inventory:** the obsolete files are absent, and no cache benchmark command,
  artifact provenance, or result document uses them or either custom schema.
  Bundles v1--v3 instead bind the canonical serving-native V2
  runner/candidates to clean Git commits.
- **Final fail-closed delta:** the runner owns only stock state; the task
  callable owns and caches the distinct configured candidate over shared
  tensor objects. The bundle analyzer requires canonical commands and artifact
  hashes, both defaults pinned off, private exact-DECODE scope, exact
  runner/build/shape identity, no delegation, and dynamic-stock versus
  fixed-candidate GEMM identities in every profile.
- **Live result:** one scheduler-wrapped B200 audit passes all explicit
  method/layer/runner/tensor identity checks and records one actual
  compiled-NK leaf call at M16/M32, with zero unsupported-mode hits.
- **Decision:** reject every stale-driver result categorically (none were
  persisted). v3 remains valid historical schema-V2 evidence but is not
  promotable under the final callable-owned design. v7 closes route identity
  but is diagnostic-only because M32 eager fails the uniform 1.03 gate.
- **Evidence:** `evidence/gpu-bundle-20260728-v7/`.

## E1: guarded per-call task dispatcher

- **Hypothesis:** a task-specific ContextVar and direct DeepGEMM call can
  deliver fixed N/K without exposing task metadata to legacy GLM52 hooks.
- **Exact delta:** mark only the fingerprinted GLM-5.2
  `DeepseekV2AttentionMLA.o_proj`; publish dedicated `(DECODE,M)` metadata only
  around that O call; perform static packed-ABI checks in a private FP8 runner;
  call `fp8_gemm_nt(..., compiled_dims="nk")`.
- **Correctness:** CPU and GPU correctness, stream, graph, context,
  fallback, and node-count checks passed.
- **Result:** leaf and graph gains passed, but exact-layer eager M32 series
  were 0.9884x / 0.9669x / 0.9711x. The implementation failed task 27's
  eager non-regression stop rule.
- **Profiler:** fixed N/K reduced the device GEMM, but repeated host-visible
  weight/scale ABI checks remained on every candidate call.
- **Risk:** the denominator was stock and unchanged, so the eager loss was a
  real candidate-side integration tax.
- **Decision:** reject E1; retain its bundle at
  `/home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk/evidence/gpu-bundle-20260728-v1`.
- **Rollback point:** SGLang `88c3fef15`.

## E2: post-load bound packed-weight runner

- **Hypothesis:** immutable weight and build metadata can be validated once
  after ordinary weight processing, leaving only context, activation, identity,
  and version guards on the hot call.
- **Exact delta:** recognize the task runner as a DeepGEMM runner before weight
  processing, preserve the normal float32-to-int32 UE8M0 packing, and then bind
  a layer-private `Glm52AttnODecodeDirectNkRunner` to the packed weight and
  scale. Fail closed if identity/version, activation ABI, mode/M, or build
  assumptions change.
- **Expected effect:** same quantizer and GEMM boundary as stock, no extra
  kernel/allocation, fixed N/K device template, materially lower candidate
  Python overhead than E1.
- **Correctness:** exact output for M16/M32, eager and graph; nondefault stream;
  prefill and `TARGET_VERIFY` stock; context restored; packed scale shape,
  stride, and dtype verified after real weight processing.
- **Paired exact-layer result:** eager M16
  1.0669x/1.0716x/1.0624x, eager M32
  1.0395x/1.0345x/1.0263x, graph M16
  1.3996x/1.3599x/1.3839x, and graph M32
  1.2050x/1.2044x/1.1839x.
- **Leaf result:** all eager/graph M16/M32 series clear 1.03x.
- **Profiler:** exact apply has two CUDA events on both sides; graph node
  counts match; only the candidate GEMM template records fixed
  N6144/K16384. No capture/timing JIT is observed.
- **Allocation:** candidate equals stock for live, peak, and residual bytes in
  both buckets.
- **Risk:** exact-layer eager gains are small and do not clear the generic
  1.03x bar in every series; real TP8/DP8/EP8 checkpoint reachability and e2e
  impact remain unknown.
- **Decision:** this passed the then-current task thresholds, but it is now
  historical only: the final review requires candidate construction and
  caching in the task callable, not in the reference runner. Keep production
  default off and do not cite v3 for promotion.
- **Rollback point:** disable
  `SGLANG_OPT_GLM52_ATTN_O_DECODE_DIRECT_NK` (its default), or revert
  `176297341`.

## E3: default-off control against unmodified HEAD

- **Question:** do the missing-marker `getattr` in every MLA O call and the
  startup runner-identity comparison regress an unmodified SGLang HEAD even
  though both are shared by the patched stock/candidate performance A/B?
- **Control:** pin base source to `0a723222...`; compare its exact direct
  O-call statement with the patched flag-off statement around the same packed
  stock M16/M32 projection. Compile the exact base weight-processing method
  from Git and compare it with the patched method with their common requant
  body stubbed.
- **CPU result:** three AB/BA/AB series; maximum positive median delta
  26.7611 ns per O-call branch and 92.90197 ns per startup weight-processing
  call, within fixed 250 ns / 1000 ns budgets. CUDA remained uninitialized.
- **B200 result:** M16 speedups
  1.001388/1.000780/0.994735 and M32
  1.003028/0.993755/0.989964, all above the fixed 0.97 no-regression floor.
  Output is exact and each side has the same two profiler events and two graph
  nodes with no timed JIT/import/cache activity.
- **Fairness:** all series and captures ran in one scheduler-wrapper
  invocation on physical GPU 1. Source/AST identity, raw paired metrics,
  thresholds, graph/profiler equality, and JIT cleanliness were recomputed by
  an independent auditor.
- **Decision:** pass the focused default-off control. Retain production
  default off; this does not replace the checkpoint server gate.
- **Evidence:**
  `evidence/default-off-control-20260728-v1/`.

## Contract corrections incorporated before E2

- Replaced the unreachable `Glm4MoeAttention` idea with the real
  `GlmMoeDsaForCausalLM -> DeepseekV2AttentionMLA.o_proj` path.
- Added GLM-5.2-only configuration and attention-TP1/local-K16384 gates, plus
  GLM-5.1 and attention-TP8 negatives.
- Removed generic runner/global forward-mode changes. The private context
  never mutates legacy mode/M and is a strict no-op outside exact DECODE
  M16/M32.
- Kept stock `Fp8LinearMethod.apply` and stock DeepGEMM fallback structurally
  unchanged.
- Moved every host-visible static ABI rejection before quantization. Defensive
  post-quant fallback retains registry-first semantics with one quantization.
- Added FakeTensor/meta/`torch.compile` coverage and a distinct compiled-N/K
  precompile portfolio for M16/M32.
- Fixed the pre-load marker interaction with UE8M0 packing and proved a real
  constructor-to-post-load packed scale.
- Replaced the patch-equivalent local task00 copy with the exact
  `c1c48c3...` ancestor, reran the complete CPU contract gate, rejected the
  pre-ancestry v2 bundle, and measured the schema-valid v3 bundle only
  afterward.

## E4: callable-owned canonical apply boundary

- **Hypothesis:** a new `fp8_linear_apply` workload can preserve the production
  `Fp8LinearMethod.apply` boundary while making false stock/candidate identity
  impossible.
- **Exact delta:** the V2 runner caches only a stock method/layer and exports
  `x_bf16`, the exact packed weight/scale, and the shared FP8 config. The task
  callable constructs and caches a separate method/layer, invokes production
  configure, validates the exact workload/build/runner/tensor identities,
  enters private `DECODE`, and calls `apply`. Graph mutation selects
  `x_bf16`; packed-FP8 leaf behavior is unchanged.
- **CPU proof:** five callable/default-off/mutation/wrong-workload adversarial
  tests, ten source/schema identity tests, thirty inherited V2 contract tests,
  and the 42-workload selftest pass. Neither `contract_v2.py` nor
  `audit_result.py` changed.
- **First B200 result (v4):** runtime identity, correctness, profiler, graph,
  fallback, allocation, and JIT gates passed. Eager M16 measured
  1.0774x/1.0610x/1.0639x; graph M16
  1.3516x/1.3524x/1.3617x; graph M32
  1.0875x/1.0893x/1.0693x. Eager M32 measured
  1.0105x/0.9940x/1.0093x and failed the explicit non-regression rule.
- **Decision:** reject v4; do not select a passing subset.

## E5: lower-overhead supported private context

- **Hypothesis:** the generator-backed task-private context consumes a
  material fraction of the small M32 eager device gain, while unsupported
  phases can remain a hard no-op.
- **Exact delta:** replace only the marked supported context's
  `@contextmanager` wrapper with a dedicated ContextVar manager. Unsupported
  modes/M return one stateless no-op object. The dedicated tuple, exact
  `is_decode()` gate, nesting, exception restoration, and legacy
  non-interference are unchanged.
- **CPU effect:** the supported enter/exit probe fell from about 0.81 to 0.43
  microseconds. The focused SGLang file passed 35/35, including a new
  exception-restore test.
- **B200 result (v6):** eager M16
  1.0441x/1.0257x/1.0429x; eager M32
  1.0165x/1.0103x/1.0181x; graph M16
  1.3745x/1.3627x/1.3741x; graph M32
  1.0916x/1.0897x/1.0794x. Each series contains 50 alternating pairs. All
  results are schema-valid, have zero fallback/delegation, and have no
  capture/timing JIT; graph nodes and eager event counts match stock.
- **Contamination control:** cache v5 was rejected because its output
  directory pre-existed and contained stale files. v6 was verified absent
  before its one-wrapper invocation and contains only the four named
  workloads.
- **Risk:** the generic 1.03-every-series promotion signal remains false for
  eager. The checkpoint TP8/DP8/EP8 containing-server gate remains external.
- **Decision:** the task thresholds passed, but v6 became historical when
  review required the callable to prove the exact dispatcher pointer and
  internal fallback behavior. Keep production default off.
- **Evidence:** `evidence/gpu-bundle-20260728-v6/`.

## E6: exact dispatcher and internal-fallback closure

- **Finding:** runner import pinned only `SGLANG_GLM52_OPT` late enough that a
  candidate import could observe stale task-flag state. The callable accepted
  a bound runner object, while external candidate-call accounting could not
  prove the dispatcher avoided its internal stock fallback.
- **Exact delta:** pin both flags at module import, again before candidate
  loading, and again before runtime imports. Annotate the stock layer with the
  exact BF16 object. The callable rejects wrong family, M, N/K, packed tensor
  ABI, x/weight/scale identity, SM100/JIT/UE8M0/compiled-dims capability, and
  any method pointer other than the exact production dispatcher.
- **CPU proof:** twelve callable adversarial tests cover every named
  precondition. The Git-bound source auditor enforces the same contract. The
  obsolete `validation_driver` source and bytecode are absent.
- **Runtime proof:** M16/M32 each record the exact dispatcher, shared tensor
  identities, one compiled-N/K hit, zero DECODE internal stock fallback, and
  exactly one stock fallback for TARGET_VERIFY/prefill. The runtime record
  binds the distinct `GEMM_NT_F8F8BF16_COMPILED_NK`,
  `compiled_dims="nk"`, N6144/K16384 cache identity and M16/M32 prewarm set.
  Every eager/graph schema-v2 profile independently records fixed candidate
  N6144/K16384 versus dynamic stock N0/K0 with no cache mutation or JIT.
- **Diagnostic B200 result (v7):** eager M16
  1.0620x/1.0567x/1.0706x; eager M32
  1.0076x/1.0099x/1.0066x; graph M16
  1.3500x/1.3557x/1.3664x; graph M32
  1.0942x/1.1131x/1.1045x. Each series contains 50 alternating pairs in one
  wrapper lease on one physical B200.
- **Independent audit:** the task-local eager `>=1.00x` threshold weakened the
  inherited campaign contract and is invalid. Recomputed
  pooled/order-balanced/AB-median/BA-median vectors for M32 eager are
  1.0302/1.0050/0.9968/1.0133,
  1.0116/1.0113/0.9994/1.0233, and
  1.0030/1.0057/1.0031/1.0084. Every series fails. The raw schema-v2
  aggregate independently uses threshold 1.03 and records
  `performance_gate_passed=false`.
- **Decision:** `no-replacement`. Keep stock active and production default
  off. Preserve v7 only as diagnostic identity and negative performance
  evidence; preserve v6 byte-for-byte.
- **Evidence:** `evidence/gpu-bundle-20260728-v7/`.

## Future external diagnostic recipe

### E7: non-MTP TP8/DP8/EP8 checkpoint server

- **Hypothesis:** DP attention gives attention TP1/local K16384, so exact
  DECODE M16/M32 reaches E2 while pure attention TP8/local K2048 remains stock.
- **Workload:** GLM-5.2-FP8 checkpoint, TP8/DP8/EP8, no EAGLE/MTP, global
  B128/B256 to target per-rank decode M16/M32, independent stock/candidate
  CUDA graphs, and three alternating server series.
- **Required evidence:** accuracy, local shape/topology trace, direct-hit/fallback
  proof, fixed-N/K graph identity, graph-node equality, no first-use JIT, raw
  throughput/latency distributions, and positive containing-server impact.
- **Status:** unavailable here (four B200s, no weights). See
  `EXTERNAL_ACCEPTANCE.md`.
- **Decision:** do not run this recipe to rescue E6; the local performance stop
  rule already failed. A future source candidate must first clear every local
  1.03 gate. MTP and `TARGET_VERIFY` remain outside this experiment's scope.
