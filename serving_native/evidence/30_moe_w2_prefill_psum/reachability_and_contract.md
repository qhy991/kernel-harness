# Task 30 production reachability and exact contract

## Resolved route and ownership

Task 30 inherits the accepted Task 28 route artifact
[`../28_moe_w13_prefill_psum/route_and_endpoint.json`](../28_moe_w13_prefill_psum/route_and_endpoint.json),
whose SHA256 is
`82ee460f50ed2c672aeb55e0990f179d78bcd066522660e50b68e7231ed94ad7`.
For `--moe-a2a-backend deepep --deepep-mode auto`, extend/prefill resolves to
normal DeepEP and decode resolves to low-latency DeepEP. The normal-DeepEP MoE
compatibility rule disables the otherwise breakable prefill graph, so eager is
the authoritative Task 30 performance mode.

The route is:

`normal DeepEP dispatch_b -> ep_scatter -> stock W13 -> stock SwiGLU/packed quant -> selected W2 -> combine`

`dispatch_b` waits its DeepEP event on the current stream. Production
`ep_scatter` writes the aligned row map and retained endpoint in its existing
kernels. The same endpoint device tensor remains in
`DeepGemmRunnerInput.expert_start_loc`; Task 30 passes its data pointer directly
to W2. It adds no endpoint construction, scan, conversion, host read, D2H,
copy, synchronization, allocation, or helper kernel.

At SGLang commit `f9e00543c8aece7c2dc37005128a794b7bc5f466`:

- `deep_gemm.py:333-348` tries the exact Task 30 W2 selector once after the
  unchanged stock activation/quant handoff. Unsupported calls proceed to the
  existing stock dispatch; a selected launch returns true, and a selected
  exception propagates.
- `w2_prefill.py:275-376` performs post-device-assignment initialization,
  validates the exact topology and content-addressed manifest, loads distinct
  same-base stock/candidate modules, fixes their runtime state, and explicitly
  warms the candidate signature.
- `w2_prefill.py:477-516` is the hot-path selector. It uses host-known shape,
  build, recipe, and mode state plus the already-device-resident endpoint. It
  performs no device query, environment parse, allocation, lock, file I/O, or
  synchronization.
- `entrypoint.py:343-435` initializes the selector only when explicitly
  requested and fails startup closed if exact initialization does not become
  ready.

[`production_validation.json`](production_validation.json) binds those source
symbols and hashes to execution. Its candidate call receives the same endpoint
pointer as the Task 28-owned input. The selected leaf emits exactly one
GemmType-5 W2 kernel and no copy/set/helper. The real production region emits
exactly:

1. stock row-map W13, GemmType 1;
2. stock `silu_mul_quant_contig_kernel`; and
3. selected endpoint-PSUM W2, GemmType 5.

The Task 28 W13 selector and Task 29 activation selector are disabled. An
injected selected-W2 exception propagates after the one stock W13 call and
does not run stock W2 as a retry.

## Endpoint convention

Endpoint `e` is the aligned exclusive start of expert `e` plus that expert's
actual valid assignment count:

```text
[1061, 2127, 3161, 4246, 5396, 6553, 7672, 8707,
 9875, 11043, 12201, 13326, 14485, 15606, 16611, 17655,
 18768, 19867, 21015, 22116, 23167, 24167, 25187, 26200,
 27313, 28421, 29597, 30693, 31741, 32794, 33926, 35101]
```

The final endpoint is 35,101, while valid assignments total 32,982 and the
aligned allocation contains 35,200 rows. Empty/repeated, uniform, skewed,
dominant, and tile-boundary distributions preserve the row-map partition and
poisoned gaps. The selected kernel may write its inherent 16-row store tail;
rows after that tail through each 128-row aligned segment remain untouched.

## Exact W2 ABI

| Tensor | Dtype | Shape | Stride |
| --- | --- | --- | --- |
| Activation A | FP8 E4M3 | `[35200, 2048]` | `[2048, 1]` |
| Activation scale | packed UE8M0 `int32` | `[35200, 4]` | `[1, 35200]` |
| Weight B | FP8 E4M3 | `[32, 6144, 2048]` | `[12582912, 2048, 1]` |
| Weight scale | packed UE8M0 `int32` | `[32, 6144, 4]` | `[24576, 1, 6144]` |
| Stock row map | `int32` | `[35200]` | `[1]` |
| Candidate endpoint | `int32` | `[32]` | `[1]` |
| Output C | BF16 | `[35200, 6144]` | `[6144, 1]` |

Both arms use the production Task 29 packed scale representation directly;
there is no re-quantization, transpose, pack, or reseed in Task 30. Recipes are
`None`. The selected call fixes:

```text
compiled_dims="nk"
disable_ue8m0_cast=True
use_psum_layout=True
ensure_zero_padding=False
expected_m_for_psum_layout=1024
```

The candidate returns the normal in-place DeepGEMM `None` ABI, writes its own
distinct BF16 output, preserves input/metadata storage, and consumes the
current CUDA stream. The production valid rows are bit-identical to same-base
stock (`max_abs_error=0.0`).

## Same-base build and two-SM kernel

[`codegen/psum/build_manifest.json`](codegen/psum/build_manifest.json) pins
DeepGEMM `edcf77b276965de8f03cdc47c23f01b08bf7c7ab`, CUTLASS
`f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`, and fmt
`553ec11ec06fbe0beebfbb45f9dc3c9eabd83d28`. Stock and stage-8 PSUM use the
same source tree. The stage-7 source differs only by the exact
E32/M35200/N6144/K2048 PSUM heuristic patch.

The selected measured cubin is retained at
[`codegen/psum/kernel.cubin`](codegen/psum/kernel.cubin), SHA256
`d80be5e594ec23caa3beeb943eec751ce16793c312f22c1ebf6fbb37566663d5`.
The fresh-cache rebuild has byte-identical generated CUDA and identical SASS
and resource text. Its cubin container bytes differ because of nondeterministic
metadata; all final claims use the timed measured cubin.

[`codegen/psum/summary.json`](codegen/psum/summary.json) proves:

- PTX `tcgen05.mma.cta_group::2` count 16 and
  `tcgen05.commit.cta_group::2` count 5;
- SASS `UTCQMMA.2CTA` count 16, `UTCBAR.2CTA` count 5, and
  `UTCATOMSWS.2CTA` count 2;
- actual graph-node cluster dimension `[2,1,1]`, grid `[148,1,1]`, block
  `[256,1,1]`: 148 CTAs / 2 = 74 clusters, one full-device cluster wave;
- TMEM allocation/load/deallocation, TMA load/store, mbarrier, cluster map and
  cluster barrier instructions;
- 50 registers/thread, 1,024 static plus 213,804 dynamic = 214,828 shared
  bytes, zero stack/local bytes, and zero LDL/STL spills; and
- ELF `EIATTR_TCGEN05_2CTA_USED` and `AT_ENTRY_FRAGMENT_TMEM_CTA2`.

No process-global PDL, SM budget, alignment, or DeepGEMM policy was changed.
Both W2 arms use PDL true, 148 SMs, and TC-util target 100 in isolated module
state.

## Graph, stream, overlap, and fallback

Production prefill is eager. The two CUDA-graph files are semantic liveness
proofs, not promotion timing:

- [`stock_rowmap_vs_psum_stage8_leaf_graph_liveness.json`](stock_rowmap_vs_psum_stage8_leaf_graph_liveness.json)
  contains separate reference/candidate non-default-stream captures with one
  kernel node each.
- [`stock_rowmap_vs_psum_stage8_region_graph_liveness.json`](stock_rowmap_vs_psum_stage8_region_graph_liveness.json)
  contains three ordered candidate-region nodes: stock W13, stock activation,
  and candidate W2.

Every capture replays changed activation and endpoint content, a poisoned
output, exact deterministic results, stable input/output pointers, and no
forbidden copy/set/host nodes or fallback. The schema-v2 auditor also closes
capture IDs and call accounting against all raw replay samples.

The complete normal-DeepEP dispatch/scatter and combine stream/event boundary
is inherited unchanged from Task 28. This host exposes four physical B200s
through a one-GPU lease, so the exact TP8/DP8/EP8 multi-rank overlap boundary
cannot run locally. Local TP4 would change the E32/M35200 rank shape and is not
a substitute. Exact unexecuted full-route and checkpoint commands are frozen
in [`external_tp8_commands.md`](external_tp8_commands.md). Because the local
mandatory region gate already failed, external evidence cannot promote this
revision.
