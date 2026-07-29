# Task 05 prior-evidence audit

This intake was completed before Task 05 source edits. Historical results were
used only to constrain the new search; no historical latency was promoted as a
current-checkout result.

## Governing contracts

The following documents were read in full:

- Task 05 plan:
  `/home/qinhaiyan/glm52-v2-goal-runs/plans/05_attn_o_prefill.md`;
- V2 common rules:
  `/home/qinhaiyan/glm52-v2-goal-runs/plans/COMMON_RULES_V2.md`;
- environment audit:
  `/home/qinhaiyan/glm52-v2-goal-runs/ENVIRONMENT_AUDIT.md`;
- older shared production contract:
  `/home/qinhaiyan/Kernel-Harness/goal_plans/glm52_production/COMMON_RULES.md`.

The strict interpretation carried into this task is: exact current-checkout
stock denominator, same-process AB/BA timing, no scale or output adapters,
three independent series, four estimators per series, fail-closed candidate
selection, and no promotion below 1.03 at any required local boundary.

## Task 00 serving-native contract

Read and reconciled:

- plan SHA256
  `579613ed86516f38f03343dbccb65c44ea85843a0b5cb6a2d376372b71afbd5e`;
- final report SHA256
  `0bca71343b054f361256ca94b0430f43c055ff1b75fc6929a1fe25e1c86c0340`;
- historical audit SHA256
  `7de9e1315303d1fc147d95b5a96228bcf6ef98a7e81cb7f5c8cc19656c7601de`;
- exact Task 00 M4096 identity result SHA256
  `c5ff1cfb6d0cef17a1fee24c183f28568b1a487b437eb4b7dfa4c8d5d301c2a2`;
- exact workload source SHA256
  `4f5ce503c21d4745e7faf674cd4706dfc5b944049470bfb14c3a22c0703b0bd3`;
- schema-v2 auditor SHA256
  `f434603384e0b2ff5a40a41788102d3e8166318dec13c9f4a0f6cc0f2bc873e9`.

Task 00 established the raw ordered-sample schema, immutable canonical
workload hashes, candidate accounting, graph semantic replay, source/artifact
hash closure, and the rule that an identity control is always a non-win.
Task 05 extended that contract only with exact apply/RowParallel M4096
boundaries and raw CUDA graph cluster-dimension retention.

## Task 27 attention-O decode

Read and reconciled:

- Task 27 plan SHA256
  `bf39b5a3db4e15b46558fc676ec5be4d733e9a40cf118d2205e468faad9a487c`;
- final report SHA256
  `c51eb5ad90aea8d37ddf3c6f607f1a6cf81af0b586b66630fb73e50a4130f7eb`;
- completion audit SHA256
  `38325ca34f0b6e8c461730b8708ec69b54ca838e4deaf6dd775c9c922cc7b107`;
- final runtime contract SHA256
  `cd28bdaf727133061a9bf6b90381c74e8cc8bde2bf4c988ff1ed95f112abb0c5`.

Task 27 proved the current normal SGLang boundary: GLM-5.2 DP-attention keeps
attention TP at one, `o_proj` therefore owns local K16384/N6144, the
production wrapper consumes packed int32 UE8M0 scales, and an explicitly
selected candidate must never retry stock. Its M16/M32 performance result was
not transferred to M4096. Its pure attention-TP8/local-K2048 negative remains
a topology guard.

## Goal 13 historical prefill archive

The complete Goal 13 terminal bundle and the profiler trees referenced by its
`artifact_manifest.sha256` were read. Key terminal-document hashes are:

| Artifact | SHA256 |
|---|---|
| `FINAL_REPORT.md` | `50c0f3a3d7819ddee96d6c21ce89559c2443099831cc8d26872c9681839d26af` |
| `REACHABILITY.md` | `26d415988d4f1b2101897e00229e4e317b5dee085a22e5a0e72f28d774b4baf1` |
| `ATTEMPT_LEDGER.md` | `8a2e50e7a37f9588ada58c252273e79143f5ef63a72f1defdf3265de77a903c0` |
| `PAIRED_SUMMARY.md` | `cbba4db045a3ac93f5e88ff58b076e5586afe7776fc69ab7aba1239cb040d048` |
| `source_experiment.patch` | `1d2f0a3dcc94c11c83d536c8530ada4016b2218ec53b6f1b389051009d1018a4` |
| `stage5_leaf_paired.json` | `25408b5a6a18e1e76e78a128a60a9628539c981c1c0b173c05bde76daf8849e6` |
| `stage5_o_proj_region_paired.json` | `9b269df9f905b7a4f63c2d742c3cc17a481c7b91142c26710794963ff9723dee` |
| rollback validation | `2930d8fb74aa8df80e8b2bd8df1b0e3c53b5c5799ad1776aff27952c54d44141` |

The three raw runner pairs, paired reconciliation, exact source/cubin caches,
NCU reports, NCU-derived metrics, SASS, resources, NSYS traces, topology,
fallback policy, and validation records listed by the archive manifest were
also inspected. Representative retained report hashes include:

- stock full NCU:
  `7f80262c78b2548e05c2a0bc4fa49523ce09d41158ed504fb09c34706556f347`;
- five-stage full NCU:
  `d9158ebe1320390c6e1e55106fedcdb98e373ae9fb1bbb6aeddcd59ff4621ff8`;
- five-stage SASS:
  `92b98d4f96680910ce079a2923b6114fc1454a8770da26422ad4e02b431e28e3`;
- five-stage resources:
  `487451bdebda79687c2b3e5ae26edd07078a37185d9a960a9caa88a354e70499`.

Conclusive inherited negatives:

- `compiled_dims="nk"` and `"mnk"` do not establish a fair production win;
- PDL-off does not establish a fair production win;
- process-global SM-count changes are inadmissible;
- the 148-to-144 experiment is a concluded negative;
- six-to-five stages regresses both leaf and apply/containing evidence while
  retaining one-CTA residency.

None was rerun, renamed, combined, or used as a current candidate.

## Current knowledge and architecture guidance

The append-only prior O-projection entry
`glm52--o_proj_prefill--b200--20260723a` was read before editing. KernelWiki
guidance used for the bounded designs covered `kernel-fp8-block-scale-gemm`,
`kernel-deepgemm`, `hw-2sm-cooperative`, `hw-clc`,
`pr-cutlass-2139`, `pr-cutlass-2995`, `pr-vllm-27284`, and the CUTLASS
Blackwell documentation. The CUDA/PTX/SASS optimization workflow determined
the required final-binary, resource, graph-geometry, and fair-timing proof.
NCU was reserved for a concrete unresolved profiler question; no current
route reached that condition.

