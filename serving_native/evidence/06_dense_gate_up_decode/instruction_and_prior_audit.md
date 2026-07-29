# Task 06 instruction and prior-evidence audit

All items required by the Task 06 plan were read before candidate source was
changed. The hashes below bind the exact local files used.

## Governing instructions

| File | SHA256 |
|---|---|
| `plans/06_dense_gate_up_decode.md` | `b7cac12b347cfc8197ff348f331dba54b2a902c0da6690da05795fc99e8d1539` |
| `plans/COMMON_RULES_V2.md` | `192bf98607af6712bda6a8e9e93efd3fa0541ea53f273e01b732796b48b308cc` |
| `ENVIRONMENT_AUDIT.md` | `b388115c80d8ec8bf98c09ad7f2eb04d3f35587c58b813792848c088963f0558` |
| older production `COMMON_RULES.md` | `0612670f26935ac16b9f6b1218d0f1579d46c21accd9d5a35ed7a78270cd3599` |

The effective rules used were the strict intersection: exact current-checkout
stock denominator, same-process/order-balanced fairness, independent eager and
graph gates, no repack/helper credit, exact runtime identity, default-off
integration, final-binary proof, bounded caches, and honest terminal state.

## Required campaign evidence

| Prior evidence | SHA256 / binding |
|---|---|
| Task 00 `FINAL_REPORT.md` | `0bca71343b054f361256ca94b0430f43c055ff1b75fc6929a1fe25e1c86c0340` |
| Task 00 `CPU_P0_REPORT.md` | `8fcfc6ab5f4a6f841b108ed04ef81e8ffd631ca01aa790bccae9536b9805cf63` |
| Task 00 `GPU_SMOKE_REPORT.md` | `4dea9d56b43e97b7f4a63c368faaace4c7615d1f0d18d1229ff177e73fec83cb` |
| Task 00 `HISTORICAL_AUDIT.md` | `7de9e1315303d1fc147d95b5a96228bcf6ef98a7e81cb7f5c8cc19656c7601de` |
| Task 00 raw graph-smoke relative manifest | `0d260643f8a771fbf72b018bc2b80c80e252f6e2cc79bd3316ab211d26a47de5` |
| Task 03 `REPORT.md` | `9f2598bc01c416bf24d75b20d4a51659dc7053a499ea844fcaca073d5b828d8c` |
| Task 03 `ATTEMPT_LEDGER.md` | `ac940b421c4d427f7c4f7240e7462f5f472715fc6063adeca9f64cb5e15106d3` |
| Task 01 `A1_V3_RESULT.md` | `d3d5580f77cceadaf369f1041032c3095ff29bd81315b58d784be2153cc36d37` |
| Task 01 sealed summary | `833bc771fa9227b548e32ad585c2d3769eabc7211cdbf99315dbe345610ef2a2` |
| Task 01 sealed cache/source-binary manifest | `3b0d168ed78760e6509958dafd5cecd26d74a2d5bb7b383bb4bc1c999634e4e5` |
| Task 25 `final_report.md` | `0cfcdfe498ebe7368f942f392c74d29e622b277996967d7aad69bb843f25877d` |
| Task 25 `performance.md` | `7c8ed736babe1862134a4712e4b5417057daa7ad2e8759ceeabf1919c7e91c33` |
| Task 25 `reachability_and_contract.md` | `22b7218b43892f9052679774812d4dd3ac82c274b052acfb3cd2808b05eac0ab` |
| Task 25 `attempt_ledger.md` | `05593ba13c90dcc3876c133a18dc238f10c9b6cf1c1928d35609ccc5d86e26b2` |

The reusable conclusions were:

- Task 00: preserve raw graph identity, strict provenance, and all four
  estimators.
- Task 03: tiny-M stock can be a real two-SM tcgen05 kernel; topology must be
  proven from the selected final cubin, not the schedule name.
- Task 01: an isolated leaf gain can fail at BF16-caller apply; compiled
  dimensions alone are not a containing-boundary win.
- Task 25: a fused leaf result cannot be promoted without the full enlarged
  denominator and independently captured containing graph.

## Named older artifacts

| Artifact | SHA256 |
|---|---|
| `legacy/testbench/taskgen/config.py` | `c972e41cadd37f91d2354c442ff7ba49b2260b175016a6b998472801f2b03be4` |
| archived routed `moe_gate_proj_decode_hbm40/results.md` | `588bd252a41f294b8013e4f6ac2b49ccb437c920cc1746763dba5df690732b7a` |
| archived routed `moe_gate_proj_decode_hbm40/attempt_dag.md` | `2e8012a77c1226993f34ca1b793320dae6feefc55444883cb7469ccf277802f3` |

The archived task is a routed masked grouped GEMM with FP32 scales and per-call
packing. Its approximate pack win, grouped E8 layout, and PDL experiments were
classified as non-transferable to this standalone packed-UE8M0 shared linear.

## Kernel guidance audit

The following KernelWiki pages were read:

- `wiki/kernels/gated-dual-gemm.md` (`kernel-gated-dual-gemm`,
  source-reported);
- `wiki/techniques/epilogue-fusion.md`
  (`technique-epilogue-fusion`, source-reported);
- `wiki/kernels/fp8-block-scale-gemm.md`
  (`kernel-fp8-block-scale-gemm`, source-reported);
- `sources/docs/nvidia-cutlass-blackwell.md`
  (`doc-cutlass-blackwell`);
- `sources/prs/cutlass/PR-2946.md` (`pr-cutlass-2946`).

They motivated activation-tile reuse, dual TMEM ownership, direct block-scale
consumption, epilogue synchronization, and final-cubin validation. No
KernelWiki performance number was transferred to the Task 06 shape.

The CUDA/PTX/SASS optimization skill and its
`references/02-ptx-sass-audit.md` checklist were also read. It determined the
retained evidence set: exact cubin, architecture, resources, register/local
state, one-CTA/two-CTA attributes, UTCQMMA form, SFU instructions, and paired
latency. The NCU skill was intentionally not invoked because the completed
correctness, SASS, device-duration, and full boundary matrix already answered
the promotion question and left no concrete profiler question.

