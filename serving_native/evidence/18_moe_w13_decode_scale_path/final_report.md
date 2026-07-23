# Goal 18 final report: fused W13 decode scale path

## Disposition

**No replacement.** Keep both M16 and M32 on stock SGLang.

Production already supplies packed `torch.int32` UE8M0 scales to fused W13.
The measured device work contains no scale cast, pack, layout conversion,
allocation/free, or SM reconfiguration to remove. Bypassing all SGLang wrapper
contracts leaves the isolated W13 kernel neutral and improves the containing
single-GPU W13/SwiGLU/W2 region by only about 2%. The existing serving-safe
registry path instead regresses that region and the four-rank eager diagnostic.
The reached DeepGEMM kernel is a one-wave, memory/TMA-bound library kernel.

No SGLang source replacement is enabled. The exact EP8 graph/overlap and FP8
server gates remain external because this host has four B200s and no FP8
GLM-5.2 checkpoint.

## Reached production contract

The current balanced GLM-5.2 configuration reaches:

```text
DeepEP low-latency dispatch
  -> fused FP8 W13 masked grouped DeepGEMM
  -> fused SwiGLU + FP8/UE8M0 quantization
  -> FP8 W2 masked grouped DeepGEMM
  -> DeepEP low-latency combine
```

SGLang commit `f93f8867b4bc124c9809c9110ec7361ed11b6b4a` preserves local
decode M16/M32 under TP8/DP8/EP8. DeepEP passes `round_scale=true` and
`use_ue8m0=true`; the MoE runner casts an activation scale only when it is
non-integer. The W13 wrapper retains compilation/execution hooks, recipes,
SM-policy scope, output ownership, and overlap return semantics, and fails
closed for unsupported calls.

| Lane | Ranks | Local experts | Expert slab | Local M | `expected_m` |
|---|---:|---:|---:|---:|---:|
| Goal statement | 8 | 32 | 1024 | 16 / 32 | 4 / 8 |
| Current source formula | 8 | 32 | 1024 | 16 / 32 | 5 / 9 |
| Local diagnostic | 4 | 64 | 512 | 16 / 32 | 3 / 5 |

All lanes use W13 K6144/N4096. The source formula yields 5/9 on EP8, so both
4/8 and 5/9 have separately named component workloads; only an eight-rank live
server trace can resolve the production geometry. Full source and ABI mapping
is in `reachability_and_contract.md`.

## Paired component results

`raw/component_20260723a` is the component authority: 90 paired timing records,
three trials and ten alternating samples per group, plus 20 five-replay graph
checks. Its strict reducer reports 110/110 PASS rows, 30 expected groups, zero
errors, and fresh-input correctness for every candidate record.

Stock identity p50s for the plan-named M4/M8 geometry are:

| Bucket | W13 | Allocation + W13 handoff | W13 + SwiGLU/quant + W2 |
|---|---:|---:|---:|
| M16 | 0.152368 ms | 0.171328 ms | 0.254032 ms |
| M32 | 0.151056 ms | 0.171056 ms | 0.252000 ms |

Paired pooled candidate distributions:

| Arm | M16 W13 / handoff / compute p50 | M32 W13 / handoff / compute p50 | Relevant p10 | Decision |
|---|---:|---:|---:|---|
| Direct wrapper bypass | 0.999789x / 1.051645x / 1.020243x | 1.001264x / 1.049509x / 1.020617x | Compute 0.998342x / 0.990218x | Non-promotable ceiling; containing region below 3%. |
| Direct, default DeepGEMM args | 1.000845x / 1.050820x / -- | 1.000531x / 1.049857x / -- | Handoff 1.011578x / 1.001530x | Confirms argument spelling does not change device work. |
| Serving-safe registry | 1.000106x / 0.942145x / 0.936690x | 1.000000x / 0.939075x / 0.936990x | Compute 0.812351x / 0.803751x | Reject; every containing-region trial median loses. |
| Process-global output reuse | -- / 1.028593x / -- | -- / 1.030376x / -- | Handoff 0.987557x / 0.991520x | Reject; unstable and invalid shared serving lifetime. |

The current-source M5/M9 identity baselines are separately recorded and do not
change this conclusion. A direct call is a useful upper bound but drops
required production contracts; output reuse can alias requests, streams, and
graph instances.

## Profiler diagnosis

The locked profiler campaign contains ten paired Nsight Systems reports and
six exact-symbol Nsight Compute captures. Its strict Nsys reducer proves:

- stock, direct, default-argument, reuse, and registry arms launch the same
  K6144/N4096 W13 device symbol;
- every compute window contains exactly W13, fused SwiGLU+quant, and W2;
- no timed scale pack/cast, layout conversion, CUDA allocation/free, or SM
  configuration occurs;
- both stock and direct W13 calls perform the same five tensor-map descriptor
  encodes.

Exact-symbol NCU measures M16/M32 W13 at `136.32/137.12 us`,
`83.54%/83.08%` memory throughput, `37.18%/37.36%` SM throughput, 148 blocks
in one wave, 36 registers, 213.80 KiB dynamic shared memory, and no spills.
About 95% of scheduler cycles have no eligible warp; dominant source samples
map to TMA data-arrival and barrier waits. The reached DeepGEMM
TMA/TMEM/tensor-core pipeline, not scale preparation, is the device limit.

The single profiled durations are structural evidence, not speedup claims.
The complete six-dimension analysis and PTX/SASS resource record is
`../../../profile/moe-w13-decode-profile-summary-20260723a/REPORT.md`.

## Four-rank diagnostic

The EP4 timing lane completed 30/30 paired records with zero strict reduction
errors, initial and different-input correctness on every record, four exact
rank identities, PDL true for all full-region cases, packed integer scales,
and six expected registry hits.

| Arm | M16 paired p50 / p10 | M32 paired p50 / p10 | Decision |
|---|---:|---:|---|
| Identity full region | 0.992547x / 0.912148x | 1.008019x / 0.906971x | Noise control |
| Direct wrapper bypass | 1.035463x / 0.947457x | 1.024553x / 0.964487x | Non-promotable; M32 below 3%, both tails lose |
| Serving-safe registry | 0.908235x / 0.102873x | 0.925301x / 0.068731x | Reject |

The registry p10 includes its synchronous tenth-hit statistics write; excluding
those three ratios still leaves only `0.925484x/0.932457x`. This lane is eager,
EP4, expected M3/M5, and has no production overlap or graph replay. See
`ep4_diagnostic.md`.

The two full-region Nsys reports reduce to 16/16 valid rank-windows. Every
window has the exact sequence `DeepEP dispatch x2 -> W13 -> SwiGLU+quant ->
W2 -> DeepEP combine x2`, with byte-identical W13/W2 symbols, ten tensor-map
encodes, and no scale-path kernel, allocation/free, SM reconfiguration, or
material adjacent-kernel overlap. Stock/direct W13 duration ranges are
`227.487--242.144/227.359--242.175 us` at M16 and
`259.743--264.255/259.327--265.279 us` at M32. A direct call does not change
the device kernels or expose a consistent dispatch-to-W13 gap reduction.
These are single-profile structural ranges, not latency claims.

## Correctness, graph, and overlap

- All 90 component timing records pass initial and fresh-input correctness.
- All 20 local graph checks pass five live-input replays without stale output.
- All 30 EP4 timing records pass initial and fresh-input correctness.
- Packed activation/weight scales remain `torch.int32`; no adapter changes the
  problem.
- Candidate hashes and DeepEP/DeepGEMM binary identities are persisted.
- The direct and reuse floors intentionally fail production contract review and
  cannot be enabled.
- Production DecodeCudaGraphRunner replay, active DeepEP overlap, W2 return
  signaling, and end-to-end SGLang decode are unmeasured locally and remain
  mandatory external gates.

## Source and build provenance

- SGLang stayed clean at
  `f93f8867b4bc124c9809c9110ec7361ed11b6b4a`; this goal makes no SGLang
  source change and enables no candidate.
- The direct candidate SHA-256 is
  `614727e7d0b058e012ddb57bd66078276d2e97743669183de146edb5d7f97081`.
- The registry candidate SHA-256 is
  `6f5d1aeb5e367f37135af2815364751a897684b8b18f743920e8e48391328c96`.
- The diagnostic imports unmodified DeepEP commit
  `9af0e0d0e74f3577af1979c9b9e1ac2cad0104ee`; extension SHA-256 is
  `3e857a1c88023e3a459d4848d20008f93a7766e86934b349420b836070abedb0`.
- Stock DeepGEMM is version `0.1.4`; `_C.so` SHA-256 is
  `0901459aa5687df50b030f1516d1de38afb24ed920d060583d932fb465f70a07`.
- `deepep_stock_build_record.md` records the upstream commit, original wheel,
  build command, artifact/import paths, and hashes. No installed package was
  overwritten.

The goal's Kernel-Harness source/evidence chain is locally committed:

| Commits | Contents |
|---|---|
| `3b1dbc7`, `e29cf14`, `7750664` | Exact W13 ABI workloads, diagnostic candidates, graph/fresh-input lanes, and provenance checks |
| `0e004df`, `c3f9c27`, `68226fb`, `2bdf28f`, `18c0f7b` | Nsys correlation, paired-tail reducers, EP4 collection/recovery, and strict four-rank timeline reduction |
| `ba1fab0`, `9c86e12`, `f2f944a`, `8d2f293` | Component, Nsys/NCU, EP4 timing, and full-region profile artifacts |
| `1111e9d` | Append-only no-win knowledge entry and regenerated indices |

There is no deployable SGLang diff to build: the only source/configuration
experiments are external Kernel-Harness candidates, and stock SGLang is the
final active implementation.

The KernelWiki library-kernel-first and grouped-GEMM guidance focused the
campaign on proving packed ABI, overlap contracts, and the containing region
before considering a new kernel. The SGLang GLM-5/5.1 PR history likewise
favored fail-closed bucket dispatch and preserving the production wrapper.
The profiler then showed that a scale-path rewrite would target work that is
not present.

## Gate matrix

| Gate | Result | Authority |
|---|---|---|
| Reachable packed FP8 W13 ABI | Passed source/runtime mapping | Required diagnosis |
| M16/M32 component p50 and distribution | Passed collection; no deployable >=3% region win | Necessary only |
| Fresh-input correctness | Passed all component and EP4 records | Necessary only |
| Local component graph liveness | 20/20 passed | Necessary only |
| Nsys/NCU decomposition | Passed | Diagnostic |
| Full eager region EP4 | Completed; safe arm loses | Diagnostic only |
| Full region EP8 | Not available on four-GPU host | Required and blocked externally |
| Production graph and overlap | Exact FP8 TP8 server unavailable | Required and blocked externally |
| End-to-end SGLang decode | Exact FP8 checkpoint unavailable | Required and blocked externally |

The configured model/cache roots contain only NVFP4 metadata and no GLM-5.2
weight shards. NVFP4 is a different dtype/recipe path and is not used as FP8
evidence. The unchanged eight-rank lower-level and server procedure is in
`ep8_external_acceptance_runbook.md`.

## Enablement and fallback policy

The final policy is stock for every bucket:

```text
SGLANG_GLM52_OPT=0
SGLANG_GLM52_ENV_FILE unset, absent, or resolving to OPT0
/home/ubuntu/wwxq/cache/sglang/glm52_opt.env absent or resolving to OPT0
<SGLang worktree>/glm52_opt/runtime.env absent or resolving to OPT0
```

No `moe_gate_proj` M bucket is enabled. Exporting OPT0 is insufficient if a
worker-startup side-channel later overrides it, so all three sources must be
checked. At collection and final audit, both known files were absent and the
explicit environment-file variable was unset.

Promotion remains independently available for M16 or M32 only after that
bucket passes the unchanged eight-rank full-region, graph/overlap, correctness,
tail, and end-to-end gates. Until then, stock fallback is active.

## Integrity and audit

- Component manifest SHA-256:
  `67cdfa44135a388a589ec26f9eb51c01e2b3bba70614f45380daebc3c234b41a`.
- Component summary SHA-256:
  `9311a4d0dc34ff1e35d776674a4a8b14aa4fc7e43fb04797068eb75a02d56834`.
- Profiler 144-file manifest SHA-256:
  `61bd68a6f1c87088918225d581afe3ae2f23a506704ae37d96cad2df0f6b3745`.
- EP4 timing manifest SHA-256:
  `cb1af8331f268f3c8daaaa36630497bc2bbb1d5cee20562ed79204f9106e4681`.
- EP4 corrected summary SHA-256:
  `56530b1b37543bf1a8ca2be365662da9768762531d68696e47261d12ecb843bb`.
- EP4 full 123-file manifest SHA-256:
  `4428c93f46b72d67069917bb7ea57b017c1a12e546c37f99e8dfddd51d27f3c6`.
- EP4 strict profile summary SHA-256:
  `e1612c9d4501badc55a5b27788ee64042761a408d9660e2dc2c7be3f7b3a252c`.
- EP4 M16/M32 Nsys report SHA-256:
  `2fc6e9f8da6bdd23dd3bf8c7962e7387eeb48b8bb7e3f68740cdfbf83b208969`
  / `84a1e4ffa7e6e875dddd1879e1ad7b2d04c134015fa7e9f61fe8b1ac410e7e39`.

The old frozen `moe_gate_proj_decode` task is explicitly not the replacement
boundary and was not run. Therefore there is no frozen `result.json` to pass
to `audit_result.py`, and no frozen-task result is cited. The append-only
knowledge entry keeps its numeric result fields null and points future work to
this production evidence instead. `validation.md` records the successful final
CPU/checksum suite and locked harness verifier, plus its advisory missing
run-pointer caveat.
