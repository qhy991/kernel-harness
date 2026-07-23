# Experiment ledger

## Controls

### C0: identity candidate

- **Hypothesis:** alternating A/B timing should center near 1.0x when both sides
  invoke the exact OPT0 production route.
- **Evidence/config delta:** none; the candidate calls `runtime.reference`.
- **Expected signal:** no repeatable 3% win.
- **Result:** three session medians were 0.999x/0.980x/0.989x at M16 and
  1.001x/0.999x/1.009x at M32. No session passed the 3% gate.
- **Decision:** timing control passed; paired ordering is required because
  individual pair distributions are noisy.

### C1: frozen synthetic packed candidate

- **Hypothesis:** the historical synthetic result is inflated because its
  reference uses float32 block scales, while the candidate converts to the
  production packed path.
- **Result:** the frozen task reports 1.590x at M16 and 1.583x at M32
  (1.577x/1.570x conservative), with `calc_diff=0`.
- **Risk:** this is a different ABI and CUPTI timing contract, so it cannot be
  presented as a production replacement.
- **Decision:** keep only as quantified baseline-mismatch evidence. Both result
  audits are `PROVISIONAL` because the environment had uncommitted evidence;
  the packed archive candidate itself was clean.

## E1: direct packed DeepGEMM with fixed N/K

- **Hypothesis:** stock DeepGEMM's fully dynamic N/K template carries avoidable
  control and address-generation instructions at fixed O-projection N/K.
- **Baseline evidence:** stock is one 148-block wave, reads about 102 MB, exposes
  only ~0.078 eligible warps/cycle, and is dominated by long-scoreboard and
  barrier stalls.
- **Exact delta:** preserve input/output tensors and packed int32 UE8M0 scales;
  allocate the same BF16 output; change only
  `deep_gemm.fp8_gemm_nt(..., compiled_dims="nk")`.
- **Expected effect:** identical memory bytes and launch geometry, smaller SASS,
  fewer executed instructions/cycles, no new device kernel.
- **Correctness:** exact production-ABI output matches stock with max absolute
  error zero for M16 and M32; post-capture graph output also matches exactly.
- **Paired distribution:** all three sessions pass at both buckets. M16 speedups
  are 1.425x/1.428x/1.524x (worst session p10 1.140x); M32 speedups are
  1.305x/1.262x/1.307x (worst session p10 1.122x).
- **Profiler delta:** Nsys kernel medians improve 1.477x/1.104x. Static SASS
  falls from 2,200 to 1,072 instructions; NCU executed instructions fall
  15.20%/15.72% while bytes remain unchanged.
- **Risk:** compile-time specialization creates a fixed-N/K JIT binary and must
  fail closed for every other shape/ABI.
- **Decision:** device experiment succeeds and is the strongest candidate.
- **Rollback:** call stock `w8a8_block_fp8_matmul_deepgemm`, or keep the existing
  GLM-5.2 profile disabled.

## E2: existing SGLang `o_proj` integration

- **Hypothesis:** the existing fail-closed `o_proj` registry path can deliver E1
  without adapters and will amortize its Python dispatch during graph capture.
- **Exact delta:** no new production source. Explicitly enable only
  `o_proj:{M}`, enter the real operation/forward context, and exercise the
  existing `_run_packed_fp8_gemm(..., compiled_dims="nk")`.
- **Correctness/semantics:** both eager and graph paths are correct; graph node
  traces contain only the unchanged quant kernel and specialized GEMM on the
  same stream.
- **Eager paired result:** all six sessions fail the 3% gate. Session-median
  speedups are 1.012x/0.987x/0.886x at M16 and
  0.957x/0.915x/0.976x at M32.
- **Graph result:** two independent event sessions improve 1.374x/1.346x at M16
  and 1.084x/1.173x at M32, with exact output equality. Graph-node Nsys confirms
  the gain comes from GEMM, not hidden work.
- **Risk:** enabling the bucket affects eager/capture-miss paths as well as
  steady-state replay; no proven graph-only production predicate exists here.
  The complete server mix and TP8 deployment could not be run.
- **Decision:** reject promotion. A device/graph win is insufficient when every
  eager integration session is below gate and mandatory e2e acceptance is
  unavailable.
- **Rollback/fallback:** leave the default `serving_safe` allowlist empty, so
  both buckets and all unsupported cases use stock SGLang.
