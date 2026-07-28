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
- **Fail-closed delta:** the bundle analyzer now requires canonical commands
  and artifact hashes, distinct stock/candidate source construction, private
  exact-DECODE candidate scope, the exact runtime runner/leaf assertions, and
  dynamic-stock versus fixed-candidate GEMM identities in every profile.
- **Live result:** one scheduler-wrapped B200 audit passes all explicit
  method/layer/runner/tensor identity checks and records one actual
  compiled-NK leaf call at M16/M32, with zero unsupported-mode hits.
- **Decision:** reject every stale-driver result categorically (none were
  persisted); retain v3 because its independent source, runtime, and kernel
  provenance proves it used the corrected canonical harness.
- **Evidence:** `evidence/harness-identity-audit-20260728-v1/`.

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
- **Decision:** accept as `external-acceptance-candidate` under task 27's
  explicit eager `>=1.00x` and graph `>=1.03x` stop rule. Keep production
  default off.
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
  pre-ancestry v2 bundle, and measured the accepted v3 bundle only afterward.

## Pending external experiment

### E4: non-MTP TP8/DP8/EP8 checkpoint server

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
- **Promotion rule:** only a complete E4 pass may turn the default on. MTP and
  `TARGET_VERIFY` remain outside this candidate's claim.
