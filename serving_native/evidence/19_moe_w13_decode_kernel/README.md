# GLM-5.2 fused W13 decode source tuning

## Disposition

**No replacement.** The clean source variant is a useful opt-in diagnostic,
but stock DeepGEMM remains the default. The isolated packed-FP8 W13 kernel and
the single-GPU W13 → SwiGLU/quant → W2 CUDA-graph region both improve, but this
four-GPU host cannot execute the required EP8 full MoE region or a complete
GLM-5.2 server acceptance run. No four-rank result is relabeled as EP8.

The exact enable/fallback contract and operational rollback are in
[`rollback.md`](rollback.md). In particular, `SGLANG_GLM52_OPT` defaults to
false and every unsupported shape, ABI, topology, overlap mode, or artifact
identity falls through immediately to stock.

## Reachable production contract

The current source path is:

```text
DeepEP low-latency dispatch
  → grouped_gemm_nt_f8f8bf16_masked (fused W13)
  → _varlen_deep_gemm_silu_mul_quant
  → grouped masked W2
  → DeepEP low-latency combine
```

The packed-FP8 capture is E32, slab1024, K6144, N4096 with FP8 activations and
weights, packed `int32` UE8M0 scales, BF16 output, one unchanged CUDA stream,
and no recipes. The plan workloads retain expected-M 4/8. Current SGLang adds
the expert count before integer division, so separately named workloads cover
the actually reachable expected-M 5/9 calls. Full tensor shapes, strides,
mask captures, source symbols, and the checkpoint/topology blockers are in
[`reachability.md`](reachability.md).

The retired frozen `glm52/moe_gate_proj_decode` task is E8/N2048 with float32
block scales and models only half of W13. It was not benchmarked or cited as
production evidence.

## Source and build

The installed stock package is `sgl-deep-gemm==0.1.4`, matching upstream
DeepGEMM commit `731e7c7a97d269e4b9f482ea18d0e709a948f293`. The isolated
overlay has one device-code delta: for `MGroupedMasked` only,
`get_theoretical_mk_alignment_for_contiguous_layout(expected_m)` replaces the
process-wide contiguous-layout alignment. Other GEMM layouts retain stock
behavior.

This changes the captured configuration from block-M 128 / 8 stages /
213.804 KB dynamic shared memory to block-M 32 / 11 stages / 223.020 KB.
Both launch 148 CTAs in seven waves, with 136 CTAs in the last wave. Exact
source/build commits, dependency pins, artifact hashes, commands, and import
paths are frozen in [`build_manifest.json`](build_manifest.json).

The overlay was built alongside the installed package; the stock package was
not overwritten. Its pinned identity is:

```text
731e7c7a97d269e4b9f482ea18d0e709a948f293-w13-a674bcf69
```

## Correctness and integration semantics

[`raw/fp8_clean_overlay_semantics.json`](raw/fp8_clean_overlay_semantics.json)
passes all four plan/current-source buckets:

- exact equality on every valid row for fixed, zero, ramp, and block-boundary
  masks;
- zero anomaly positions and zero calc-diff;
- poisoned/padded rows and masks do not leak into returned values;
- direct eager and CUDA Graph calls pass;
- SGLang eager and CUDA Graph dispatch pass;
- return-value semantics and the current stream are preserved;
- unsupported M64, wrong layouts, recipes, overlap arguments, or artifact IDs
  fall back to stock;
- dispatch uses the host mask already carried by the workload and introduces
  no timed device-to-host synchronization.

All 11 CPU-only SGLang registry/ABI tests pass.

## Paired packed-FP8 W13 oracle

Each row is three independent alternating reference/candidate trials on the
same reserved B200. The table reports each paired-median speedup and their
median; the gate is at least 1.03x.

| Bucket | Expected M | Trial speedups | Median | All trials ≥1.03x |
|---|---:|---|---:|:---:|
| Plan M16 | 4 | 1.082050, 1.076642, 1.082041 | 1.082041 | yes |
| Plan M32 | 8 | 1.076218, 1.096162, 1.056569 | 1.076218 | yes |
| Current-source M16 | 5 | 1.083370, 1.082312, 1.091159 | 1.083370 | yes |
| Current-source M32 | 9 | 1.059539, 1.082451, 1.093328 | 1.082451 | yes |

Raw trial distributions, reference/candidate medians, clocks, UUIDs, and
environment are indexed in [`raw/summary.json`](raw/summary.json). Earlier
`raw/fp8_overlay_*` and `raw/overlay_*` results used a source tree with
additional disabled experimental code and are explicitly excluded from this
clean attribution.

## Profiler evidence

Each Nsys trace contains one `glm52_w13_profile` range projected to exactly one
W13 kernel. Full NCU collected the dominant target kernel with 40 replay
passes.

| Bucket | NCU duration, stock → overlay | NCU speedup | Nsys named range, stock → overlay | Nsys speedup |
|---|---|---:|---|---:|
| M16 | 136.096 → 126.976 us | 1.071825 | 133.983 → 126.303 us | 1.060806 |
| M32 | 136.608 → 129.696 us | 1.053294 | 133.983 → 126.655 us | 1.057858 |

Dynamic counter changes:

| Metric | M16 reduction | M32 reduction |
|---|---:|---:|
| DRAM reads | 2.72% | 2.56% |
| DRAM writes | 66.72% | 73.90% |
| Global TMA-load bytes | 25.13% | 25.13% |
| Global TMA-store bytes | 75.00% | 75.00% |
| TMA-store instructions | 75.00% | 75.00% |

UTCMMA and TMA-load instruction counts are unchanged. Registers remain
36/thread and spills remain zero; dynamic shared memory rises by 4.31%. This
supports a reduced tail/output-data and epilogue footprint, not a claim that
the variant executes fewer tensor instructions.

Static PTXAS also reports 36 registers and 9 barriers for both variants.
Static SASS falls from 1,416 to 1,152 instructions; `UTMASTG.2D` falls 16→4,
`LDTM.16` 32→8, and `STSM.16.MT88.4` 16→4. The `.ncu-rep`, `.nsys-rep`,
CSV, launch records, PTX, SASS, CUDA source, and SHA256 manifests are under
[`raw/`](raw/).

## Containing-region oracle

This local region includes W13 → SwiGLU/quant → W2, but excludes DeepEP and
therefore cannot satisfy distributed acceptance.

| Bucket | Eager median | Every eager trial ≥1.03x | CUDA-graph median | Every graph trial ≥1.03x |
|---|---:|:---:|---:|:---:|
| Plan M16 / expected-M4 | 1.035622 | no | 1.043216 | yes |
| Plan M32 / expected-M8 | 1.035979 | yes | 1.040348 | yes |
| Current M16 / expected-M5 | 1.027140 | no | 1.036834 | yes |
| Current M32 / expected-M9 | 1.037285 | yes | 1.036621 | yes |

All eager and graph correctness checks pass. The unstable eager M16 rows are
not promoted as wins; the graph measurements are stable local evidence only.

## Four-rank diagnostic and production blocker

The first EP4 full-region attempt persisted its dispatch/combine component
baselines under `raw/ep4`, then failed before timing the full region: the
diagnostic runner waited on an empty DeepEP `EventOverlap` wrapper returned by
a synchronous combine. The retry guards the inner event and writes to
`raw/ep4_retry_event_sync` so the failure is not overwritten.

The corrected retry completed three independent distributed trials per bucket.
The runner performed its reference/candidate comparison before persisting each
result, and every comparison passed.

| EP4 diagnostic bucket | Trial speedups | Median | All trials ≥1.03x |
|---|---|---:|:---:|
| M16 / expected-M3 | 1.036075, 1.042383, 1.030504 | 1.036075 | yes |
| M32 / expected-M5 | 1.052279, 1.046819, 1.046616 | 1.046819 | yes |

The independently measured stock dispatch medians across trials are
0.567472 ms (M16) and 0.435072 ms (M32); combine medians are 0.054960 ms
and 0.073952 ms. Their individual trials are visibly noisy, which is another
reason not to extrapolate this lower-level eager diagnostic beyond its scope.

The retry is E64/slab512/expected-M3-or-5, eager, and no-overlap on EP4. It
does not validate CUDA Graph replay with active DeepEP overlap. Production
acceptance remains E32/slab1024 on EP8. This host has four GPUs, and its only
cached GLM-5.2 checkpoint is config-only with no weight shards, so neither the
unchanged EP8 gate nor a complete server run can execute here.

## Attempts and audit boundary

[`attempt_ledger.md`](attempt_ledger.md) preserves the retired frozen task,
cache-key-confounded NVFP4 sweeps, superseded source tree, clean source
variant, rejected CLC scheduler rewrite, failed Nsys capture-range mode, and
the first EP4 diagnostic failure.

No frozen-task `result.json` is used, so `audit_result.py` is not applicable
to the serving-native numbers in this report. The append-only knowledge entry
therefore records no benchmark numbers. Harness verification passes with the
repository's advisory missing `runs/index.jsonl` pointer report.
