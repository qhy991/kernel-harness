# Hypotheses and attempt ledger

Each attempt keeps `SGLANG_GLM52_OPT=0` as the reference and preserves exact
packed UE8M0 inputs. Formal decisions use three serialized trials with ten
alternating samples per trial; one-repeat development smokes are never used as
promotion evidence.

## H0: hidden scale packing is still on the timed W13 path

- Source evidence: DeepEP passes `round_scale/use_ue8m0` on the reached
  Blackwell path, and the MoE runner casts only non-integer activation scales.
- Expected effect of an adapter: an extra transform/launch, not a removal.
- Decision: rejected before implementation. The production ABI already carries
  packed `torch.int32` UE8M0 scales.

## H1: wrapper bookkeeping is the isolated W13 launch gap

- Experiment: compare the exact wrapper with a direct
  `deep_gemm.fp8_m_grouped_gemm_nt_masked` call using
  `disable_ue8m0_cast=True`.
- Expected effect: remove Python wrapper dispatch, execution-hook, and
  configuration scopes without changing the device GEMM.
- Candidate:
  `serving_native/candidates/moe_w13_direct_launch.py`.
- Risk: this floor drops the compilation hook, registry policy, recipes, and
  future overlap return semantics. It is non-promotable even if faster.
- Rollback: use the unchanged production wrapper.
- Result: the grouped W13 kernel is neutral (M16 `0.999789x`, M32
  `1.001264x`), the allocation-plus-launch handoff improves by
  `1.051645x`/`1.049509x`, and the W13->SwiGLU+quant->W2 region improves by
  only `1.020243x`/`1.020617x`. All are paired pooled p50 values over 30
  samples, and all three direct trial medians are above one for the handoff.
- Decision: useful upper bound, rejected for deployment. Even removing every
  omitted wrapper cost cannot clear the 3% local compute-region gate, and this
  arm does not preserve the required wrapper contracts.
- Profiler status: pending.

## H2: passing DeepGEMM's default arguments changes launch behavior

- Experiment: direct call without the explicit packed-scale disable flag.
- Candidate:
  `serving_native/candidates/moe_w13_direct_default_args.py`.
- Purpose: decompose whether the stock wrapper's call shape or explicit packed
  flag accounts for the gap.
- Risk: diagnostic only; it bypasses SGLang contracts.
- Result: isolated W13 remains neutral (`1.000845x`/`1.000531x`) while
  handoff speedup is `1.050820x`/`1.049857x`. This matches the explicit
  packed-flag direct floor.
- Decision: the flag is not the source of a device-kernel gain; the delta is
  outside the W13 kernel.

## H3: output allocation/reuse is the binding handoff overhead

- Experiment: preallocate and reuse the W13 output buffer.
- Candidate:
  `serving_native/candidates/moe_w13_reuse_output_floor.py`.
- Expected effect: expose the allocation floor around W13-to-SwiGLU handoff.
- Risk: a shared serving buffer can race across batches, streams, graphs, or
  overlap. This is explicitly unsafe and cannot be promoted.
- Result: paired p50 is `1.028593x` at M16 and `1.030376x` at M32, with
  p10 only `0.987557x`/`0.991520x`. Both five-replay graph checks pass.
- Decision: reject. M16 is below threshold, M32 is only barely above it with a
  losing lower tail, and the process-global lifetime is invalid for serving
  concurrency/streams/graph instances.

## H4: the existing SGLang registry can retain policy while removing avoidable
dispatch overhead

- Experiment: enter the production wrapper under the existing
  `serving_safe` profile with an M16/M32 `moe_gate_proj` allowlist.
- Candidate:
  `serving_native/candidates/moe_w13_registry_integration.py`.
- Preserved contracts: output buffer, compile hook, operation context, current
  input dependence, packed scale ABI, recipe/overlap fallback, and stock path
  for unsupported buckets.
- Required evidence: registry hit record, fresh-input correctness, graph
  liveness, component paired distribution, complete region, and server
  end-to-end.
- Result: all 18 formal command logs contain the expected M16/M32 W13 hit, all
  paired/fresh correctness checks pass, and all six registry graph checks pass.
  The isolated W13 is neutral (`1.000106x`/`1.000000x`), but handoff regresses
  to `0.942145x`/`0.939075x` and the local compute region regresses to
  `0.936690x`/`0.936990x`. Every handoff and compute-region trial median is
  below one.
- Decision: reject locally. The only contract-preserving configuration attempt
  adds host dispatch/telemetry work without changing device GEMM work.
- Remaining scope: EP4 diagnostic and external EP8/server acceptance.

## H5: a component gain survives dispatch-to-combine

- Experiment: lower-level eager DeepEP region on EP4, with identity, direct,
  and registry arms.
- Purpose: determine whether the W13 launch delta is material after dispatch,
  fused activation/quant, W2, and combine.
- Limitation: EP4 uses 64 local experts and expected M3/M5, and the harness does
  not reproduce the production graph/overlap scheduler. It cannot promote any
  bucket.
- Status: formal diagnostic pending the shared four-GPU lock.

## Source optimization decision boundary

No source patch will replace the stock W13 path merely because H1/H3 wins.
The direct compute-region result is a measured ceiling on removing the whole
wrapper path and is already below 3%. The reached configuration attempt is
strictly slower. Source work is therefore justified only if profiling reveals
additional removable work not represented by that ceiling while preserving
hooks, recipes, overlap, streams, graph capture, and current-input liveness.
If it does not, the correct disposition is no replacement.
