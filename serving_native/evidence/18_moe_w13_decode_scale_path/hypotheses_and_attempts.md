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
- Status: formal paired component and profiler campaigns pending.

## H2: passing DeepGEMM's default arguments changes launch behavior

- Experiment: direct call without the explicit packed-scale disable flag.
- Candidate:
  `serving_native/candidates/moe_w13_direct_default_args.py`.
- Purpose: decompose whether the stock wrapper's call shape or explicit packed
  flag accounts for the gap.
- Risk: diagnostic only; it bypasses SGLang contracts.
- Status: formal paired component campaign pending.

## H3: output allocation/reuse is the binding handoff overhead

- Experiment: preallocate and reuse the W13 output buffer.
- Candidate:
  `serving_native/candidates/moe_w13_reuse_output_floor.py`.
- Expected effect: expose the allocation floor around W13-to-SwiGLU handoff.
- Risk: a shared serving buffer can race across batches, streams, graphs, or
  overlap. This is explicitly unsafe and cannot be promoted.
- Status: formal paired handoff and graph-liveness campaign pending.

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
- Status: development smoke reached the intended hit path; formal component,
  EP4 diagnostic, and external EP8 server acceptance remain.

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
Source work is justified only by profiler evidence identifying a removable
production cost while preserving hooks, recipes, overlap, streams, graph
capture, and current-input liveness. If the only measurable gain requires
dropping one of those contracts, the correct disposition is no replacement.
