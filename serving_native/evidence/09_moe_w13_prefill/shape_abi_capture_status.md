# Shape and ABI capture status

| Field | Current evidence | Status |
|---|---|---|
| Fused operator | One contiguous grouped GEMM with N=4096 | Source-proven |
| Local experts | 32 | Fixed deployment contract |
| K / N | 6144 / 4096 | Source and workload |
| Activation scale | packed int32 UE8M0, column-major/TMA-aligned | Source and workload |
| Weight scale | packed int32 UE8M0, DeepGEMM transformed layout | Source and workload |
| Layout selector | `use_masked_gemm=False` | Source-proven |
| Expert alignment | 128 rows | Source-proven |
| Recipes | `recipe_a=None`, `recipe_b=None` | Current source/workload |
| Graph mode | component and EP4 diagnostics are eager; production graph/overlap unvalidated | Open gate |
| Stream | current CUDA stream; component runtime stream id 0 recorded per JSON | Measured locally |
| TP8/DP8/EP8 routing distribution | deterministic router-contract replay only | Provisional |
| Four-rank normal DeepEP | three dispatch and three combine identity controls | Measured, diagnostic only |

The fixture
`serving_native/fixtures/moe_w13_grouped_prefill_m4096_ep8_contract.json`
is deliberately labeled
`provisional_ep8_router_contract_replay_not_live`. It freezes the topology,
alignment, and tensor ABI so component work can proceed without fabricating a
production trace. It cannot satisfy the live TP8/EP8 acceptance gate.

The selected replay rank has raw expert counts from 975 to 1104 and aligned
expert counts of 1024 or 1152. Its 32 experts total 32,982 valid rows and
35,200 aligned rows. These figures describe the deterministic fixture, not a
checkpoint-derived production distribution.

The EP4 diagnostic separately uses four ranks, 8,192 local tokens and 64 local
experts per rank. It proves the stock normal-dispatch/combine ABI on this host,
not the 32-local-expert EP8 W13 shape or production graph/overlap behavior.
