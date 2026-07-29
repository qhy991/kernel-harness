# GLM-5.2 Task 28 terminal report

## Disposition

**`no-replacement`**. The candidate remains production-default-off.

The stock-source endpoint-PSUM W13 leaf is correct and clears its local leaf
gate, but the mandatory eager containing-region gate does not satisfy all four
estimators in every independent series. Per the task plan, that single failed
required gate ends the campaign; aggregate values cannot override it.

Authoritative containing-region result
[`20260729T045337269471Z-d8679e07`](stock_rowmap_vs_stock_psum_region_eager.json):

| Series | Pooled | Balanced | AB median | BA median | All >=1.03 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1.033440x | 1.033229x | 1.033917x | 1.032540x | yes |
| 2 | 1.030599x | 1.031620x | 1.029585x | 1.033660x | **no** |
| 3 | 1.031188x | 1.031141x | 1.031526x | 1.030756x | yes |
| Aggregate | 1.031606x | 1.031476x | 1.030566x | 1.032387x | not the promotion rule |

Correctness passed before timing, after timing, and on fresh inputs. The
candidate and reference ran in the same process with three independent
alternating series, ten pairs per series, no candidate fallback, no reference
delegation, and raw ordered samples retained.

## Ordered controls and bounded source attempt

The required eager sequence was run in order from committed source:

| Row | Run | Pooled | Balanced | AB | BA | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Stock identity | [`a35830c3`](identity_leaf_eager.json) | 1.000000x | 1.001398x | 1.000000x | 1.002799x | Fairness control; no false win |
| Stock row map vs stock-source PSUM | [`e1d8d8b3`](stock_rowmap_vs_stock_psum_leaf_eager.json) | 1.052373x | 1.051907x | 1.050039x | 1.053779x | Every estimator in every series passed |
| Stock-source PSUM vs XOR-source PSUM | [`22acc4bd`](stock_psum_vs_xor_psum_leaf_eager.json) | 0.986495x | 0.986548x | 0.986421x | 0.986674x | Reject XOR |
| Containing region | [`d8679e07`](stock_rowmap_vs_stock_psum_region_eager.json) | 1.031606x | 1.031476x | 1.030566x | 1.032387x | Reject replacement on per-series failure |

The XOR attempt changed only the packed-scale transpose in
`MGroupedContiguousWithPsumLayout`. It did not alter activation/quant, W2,
launch geometry, or the genuine two-CTA tensor-core path.

## Production reachability and ABI

[`route_and_endpoint.json`](route_and_endpoint.json) proves the production
route:

- `deepep_mode=auto` resolves prefill/extend to normal DeepEP and decode to
  low-latency DeepEP.
- Normal prefill disables the configured breakable prefill CUDA graph, so eager
  is the authoritative performance mode.
- Production `ep_scatter` creates and writes the retained endpoint in its two
  existing kernels. There is no added endpoint kernel, scan, host round trip,
  copy, or synchronization.
- The endpoint convention is each expert's aligned exclusive start plus its
  actual valid assignment count. The fixed workload ends at 35101; fixed and
  adversarial distributions exactly match the row-map partition, packed
  scales, FP8 payload, and poisoned-gap behavior.
- The same endpoint device object remains owned by `DeepGemmRunnerInput` until
  W13 consumes it on the stream ordered after normal DeepEP dispatch.

The exact W13 packed ABI is:

| Tensor | dtype | shape | stride |
| --- | --- | --- | --- |
| A | FP8 E4M3 | `[35200, 6144]` | `[6144, 1]` |
| A scale | packed UE8M0 `int32` | `[35200, 12]` | `[1, 35200]` |
| B | FP8 E4M3 | `[32, 4096, 6144]` | `[25165824, 6144, 1]` |
| B scale | packed UE8M0 `int32` | `[32, 4096, 12]` | `[49152, 1, 4096]` |
| Endpoint | `int32` | `[32]` | `[1]` |
| Output | BF16 | `[35200, 4096]` | `[4096, 1]` |

[`production_validation.json`](production_validation.json) additionally proves:

- import with the feature unset performs no CUDA query, DSO load, or cache
  mutation;
- explicit selection requires the exact TP8/DP8/EP8 production topology and
  exact manifest/source/DSO hashes;
- unsupported shapes return before candidate launch, while exact-target ABI,
  recipe, or endpoint errors abort rather than silently timing stock;
- an injected selected-candidate failure propagates without a stock retry;
- the real production region launches exactly candidate W13, unchanged
  activation, unchanged packed quant, and pinned-stock row-map W2, with no
  copy/memset event.

## Graph semantics

Production prefill is eager, so graph performance is not promotable. The
required conditional graph checks nevertheless passed:

- [`leaf graph`](stock_rowmap_vs_stock_psum_leaf_graph_liveness.json): separate
  non-default stock/candidate captures, exact one-kernel nodes, stable pointers,
  A/endpoint mutation replay, output poison replay, deterministic replay, and
  approved correctness.
- [`region graph`](stock_rowmap_vs_stock_psum_region_graph_liveness.json): the
  same properties plus the exact ordered three-node region—W13, unchanged
  activation/quant, pinned-stock W2.

Both short graph performance rows failed at least one series and are recorded
only as non-authoritative diagnostics.

## Build and code-generation evidence

The side-by-side builds are pinned to DeepGEMM post1
`edcf77b276965de8f03cdc47c23f01b08bf7c7ab`; no mutable shared checkout is
used. [`build_materialization_audit.json`](build_materialization_audit.json)
records:

- manifest `e43e5fe5d732076ab19015a626196d19632433480912a069a0a52390f3ead6b7`;
- stock/PSUM source tree
  `4bfc233540d0478bf88860d924c53e105be29e01ddd039a68a8c5242addb2af5`;
- XOR tree
  `8b2cce5a251e9903d67a6d13f761fa75b8ad03bd54dddf03819bc6f2793411ab`;
- complete source delta
  `e5d75cf8116a3497e5677ab28e2800dda3af2a78b977092417c33b039735e134`.

The measured and isolated-rebuild SASS/resource text is identical for both
variants. CUBIN container bytes differ because of nondeterministic metadata;
the report does not claim bit-identical CUBINs. Both measured kernels retain:

- 16 PTX `tcgen05.mma.cta_group::2`;
- 16 SASS `UTCQMMA.2CTA`;
- TMEM allocation/load/deallocation, TMA, mbarrier, and cluster synchronization;
- grid 148, block 256, cluster size 2, 50 registers/thread, one wave/SM.

PSUM has no local-load/store SASS instructions. XOR has 96 `LDL` and 24 `STL`.
See [`PSUM codegen`](codegen/psum/summary.json) and
[`XOR codegen`](codegen/xor/summary.json).

## NCU answer

NCU was invoked only for the concrete question “did XOR reduce shared-memory
conflicts without a larger code-generation cost?” The answer is no:

- duration: 496.608 us PSUM vs 500.128 us XOR (+0.709%);
- total shared conflicts: -2.121%, but shared-load conflicts: +11.016%;
- shared-store conflicts: -4.827%, at the cost of +299.790% shared-store
  instructions;
- XOR introduced 844800 local-load and 211200 local-store instructions;
- long-scoreboard ratio rose 12.707%, barrier ratio rose 11.686%, and
  tensor-pipe activity fell 1.705%.

The exact measured cubins lack line information, so source sampling reports
`?:0`; no source-line attribution is claimed. Full compressed reports and the
six-dimension analysis are under
[`profile/task28-w13-psum-*`](../../../profile/).

## Environment, validation, and acceptance

[`environment_topology.json`](environment_topology.json) records both
repositories clean at the evidence snapshot, four B200s connected by NV18,
driver 610.43.02, CUDA 13.2, PyTorch 2.11.0+cu130, NCU 2026.1.1, and 45.76 GiB
free—above the 8 GiB stop gate.

Final validation:

- `serving_native/selftest.py`: 48 fixed workloads;
- `unittest serving_native.test_contract_v2 serving_native.test_w13_graph_contract`:
  41 tests discovered, OK (7 environment-dependent tests skipped);
- `testbench/bin/selftest.py`: 24 tasks, 0 problems;
- SGLang default-off W13 contract file: 7 tests passed by direct invocation
  because this environment has no `pytest`;
- `testbench/bin/verify_harness.py`: pass, with the pre-existing advisory that
  `runs/index.jsonl` is absent.

The wrapper exposes one leased B200 per command and the host has only four
physical GPUs. Exact TP8/DP8/EP8 cannot run locally, and the audited environment
has no campaign checkpoint. Because the mandatory local containing-region gate
already failed, this result is not an external-acceptance candidate. Exact
unexecuted commands remain in
[`external_tp8_commands.md`](external_tp8_commands.md).

## Provenance and caveats

The original persisted runner JSONs were invalidated after an external audit
found that tuple-valued canonical workload parameters became lists on JSON
serialization. `Workload.as_dict()` now recursively emits JSON-stable lists,
and a regression test serializes a fixture and audits it in a fresh Python
interpreter. After that source/hash change, all seven affected eager, graph,
and smoke runner files were rerun. Each reloaded file passes
`serving_native/audit_result.py` with zero errors and zero warnings; no pre-fix
runner result is accepted by this report.

- Kernel-Harness required base:
  `d432ea821494b591d6f5bbbf2adb4301c4ce6579`;
  campaign source commit: `80d295fd783a8b783f88f68cc16eee628f57c51b`;
  JSON-stability source commit:
  `9c48984cf28eaf8b71f79518b2f9e8f1add9bc15`;
  regenerated runner-evidence commit:
  `06fc3510c1a6bb18e7166eaaa71eadf0cfd8f97b`.
- SGLang required base:
  `1c671bf3a30360100e7947c87e0c873a387ad0be`;
  integration commit: `3df09d5576a5e5c153859b9d7231f93f0c9fc888`.
- Every decisive GPU measurement, device query, build/codegen collection, and
  profiler collection ran through
  `/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh` with task-local caches.
- During source-only tool inspection, `cuobjdump --help` and
  `nvdisasm --help` were each invoked once outside the wrapper. Neither touched
  a GPU, compiled code, nor produced cited evidence; this procedural exception
  is disclosed rather than hidden.
- The first eager row was captured with both repositories clean. Later rows in
  the mandatory same-command sequence record only earlier refreshed evidence
  JSONs as dirty; candidate, runner, workload, SGLang, and DeepGEMM artifacts
  were unchanged and their recorded hashes pass the standalone auditor.
- No branch was pushed.
