# Pre-GPU review

## Frozen inputs

- V2 contract source commit: `c1c48c3d1e826c243727ed45d52ef8dbfeb3f701`
- Exact task00 commit is an ancestor; task extension commit:
  `4b65c03545ae3836f25997916b49dbc46daa5409`
- Callable-owned harness commit: `369e275876fd43b2e84b65c6b847d193c05ce2ab`
- Exact-dispatch review commit:
  `19e0733fa08f535126d9f5978d9f88de6787c052`
- Validated SGLang implementation commit:
  `150469614f69829c91b3493efcf51a6e12f54e8b`
- Historical packed-ABI evidence was audited in place from
  `10-attn_o_decode_baseline/.../attn-o-decode-packed-baseline-20260723`;
  rejected registry/repacking variants were not repeated.

## P0 closure

- Reachability is the real `GlmMoeDsaForCausalLM` inheritance path to
  `DeepseekV2AttentionMLA.o_proj`; `Glm4MoeAttention` is untouched.
- Constructor gating includes a stable GLM-5.2 fingerprint, target-model only,
  attention-TP size 1, and local K=16384. GLM-5.1 and attention-TP8/local-K2048
  constructor tests are negative.
- The task ContextVar carries only `(ForwardMode.DECODE, local_m)` for M16/M32.
  It never writes legacy GLM52 mode/M state. Prefill, unsupported M, and
  `TARGET_VERIFY` are strict singleton context no-ops and use stock. The
  supported low-overhead manager restores after normal or exceptional exit.
- Stock `Fp8LinearMethod.apply` and
  `deepgemm_w8a8_block_fp8_linear_with_fallback` are AST-identical to HEAD.
  Candidate fallback performs every static ABI check before activation
  quantization; a defensive post-quant miss preserves registry-first stock
  ordering with exactly one quantization.
- Installing the private runner before weight loading is recognized by the
  real post-load flow, which packs an unpacked float32 block scale to int32
  UE8M0 shape `(6144, 32)`, stride `(1, 6144)`.
- The compiled-N/K operation has a distinct DeepGEMM precompile identity,
  M16/M32-only warmup portfolio, custom-op FakeTensor/meta implementation, and
  `torch.compile` coverage.
- The V2 runner caches only stock state and pins both GLM optimization flags
  off at module import, before candidate loading, and before runtime imports.
  The task callable owns/configures/caches the distinct candidate over exact
  shared x/weight/scale objects; rejects wrong flags, M/family/N/K, packed ABI,
  SM100/JIT/UE8M0/compiled-dims capability; requires the exact production
  dispatcher; and cannot delegate to the reference. Graph mutation selects
  `x_bf16` only for the new `fp8_linear_apply` family.
- The runtime audit directly counts dispatcher-internal stock fallbacks and
  binds the distinct compiled-N/K cache identity; external candidate-call
  accounting is not used as route proof.

## CPU gates

- Focused task tests: 35/35 pass.
- Existing GLM52 registry tests: 11/11 pass.
- Existing MoE overlap tests: 4/4 pass.
- Serving-native V2 adversarial tests after exact-apply extension: 30/30 pass.
- Callable/flag/shape/tensor/build/dispatcher tests: 12/12 pass.
- Harness identity/schema adversarial tests: 11/11 pass.
- `serving_native/selftest.py`: 42 workloads, pass.
- `testbench/bin/selftest.py`: 24 tasks, 0 problems.
- `verify_harness.py --skip-task-projection --json`: pass; only the documented
  non-strict missing historical `runs/index.jsonl` advisory remains.
- Python compilation, shell syntax, task-owned import/bug-pattern lint,
  `git diff --check`, stock AST identity, and generic-runner zero-diff checks
  pass.

No CUDA command was run during this review. Root free space was 17 GiB; the
bundle checks the mandatory 8 GiB floor before every JIT or profiler-bearing
run.
