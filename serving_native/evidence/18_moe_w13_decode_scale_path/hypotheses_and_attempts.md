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
- Profiler result: Nsys proves the stock and direct arms launch the same exact
  W13 device symbol. The single profiled M16 sample measures
  `133.889 us`/`134.432 us` stock/direct and M32 measures
  `134.016 us`/`133.696 us`; those single samples are structural diagnostics,
  not latency claims. Both arms perform five tensor-map encodes and launch no
  scale-conversion kernel.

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
  outside the W13 kernel. Nsys independently confirms the same symbol, one
  kernel, five tensor-map encodes, and no scale-path kernel for both explicit
  and default argument arms.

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
- Profiler result: after warmup, neither stock allocation nor reuse issues a
  timed CUDA malloc/free. The remaining difference is host allocator/wrapper
  bookkeeping, not a removable device allocation.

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
- Profiler result: the candidate reaches the same exact W13 symbol with the
  same one-kernel sequence, five tensor-map encodes, and no pack/allocation/SM
  reconfiguration. Its formal regression is host policy overhead.
- Remaining scope: external EP8/server acceptance.

## H5: a component gain survives dispatch-to-combine

- Experiment: lower-level eager DeepEP region on EP4, with identity, direct,
  and registry arms.
- Purpose: determine whether the W13 launch delta is material after dispatch,
  fused activation/quant, W2, and combine.
- Limitation: EP4 uses 64 local experts and expected M3/M5, and the harness does
  not reproduce the production graph/overlap scheduler. It cannot promote any
  bucket.
- Result: the direct floor reaches paired p50 `1.035463x/1.024553x` at
  M16/M32, but p10 is `0.947457x/0.964487x`; M32 is below threshold and the
  M16 tail loses. The serving-safe registry regresses to
  `0.908235x/0.925301x`, or `0.925484x/0.932457x` after removing the periodic
  statistics-flush samples.
- Timeline: all 16 profiled rank-windows have the exact serial eager sequence
  `DeepEP dispatch x2 -> W13 -> SwiGLU+quant -> W2 -> DeepEP combine x2`.
  Stock/direct W13 and W2 symbols are identical, with no timed scale path,
  allocation/free, SM reconfiguration, or material adjacent-kernel overlap.
- Decision: rejected. The only locally favorable pooled median belongs to a
  contract-dropping EP4 floor with a losing tail; the serving-safe path loses
  both buckets, and EP4 has no production promotion authority.

## Source optimization decision boundary

No source patch will replace the stock W13 path merely because H1/H3 wins.
The direct compute-region result is a measured ceiling on removing the whole
wrapper path and is already below 3%. The reached configuration attempt is
strictly slower. Profiling found no extra scale/layout/allocation kernel or SM
reconfiguration beyond that ceiling. The remaining five tensor-map encodes are
also present in the direct DeepGEMM call and total about one microsecond of
CUDA API time in the profiled samples; removing them cannot bridge the local
compute-region gate, and production graph replay does not rerun Python launch
preparation. A new FP8-by-FP8 GEMM would target a one-wave kernel already at
about 83% memory throughput and would be a different device-kernel project,
not a scale-path fix. EP4 confirms that the safe arm loses after
dispatch-to-combine. The final disposition is no replacement.
