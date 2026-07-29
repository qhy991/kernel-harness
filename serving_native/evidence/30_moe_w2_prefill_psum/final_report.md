# GLM-5.2 Task 30 terminal report

## Disposition

**`no-replacement`**. Production remains default off.

The same-base expected-M1024/compiled-NK/no-gap-zero PSUM stage-8 kernel is
exact and clears every required leaf estimator, but it fails the mandatory
unchanged containing-region gate:

`stock W13 -> stock activation/packed quant -> stock-or-PSUM W2`

Every estimator in every eager region series is below `1.03x`. The aggregate
is only about `1.011x`; the plan explicitly forbids aggregate diagnostics from
overriding a failed per-series gate.

Authoritative region evidence:
[`stock_rowmap_vs_psum_stage8_region_eager.json`](stock_rowmap_vs_psum_stage8_region_eager.json),
run `20260729T113240519787Z-a46fe605`.

| Series | Pooled | Balanced | AB median | BA median | All >=1.03 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1.011680x | 1.010306x | 1.011278x | 1.009335x | **no** |
| 2 | 1.008828x | 1.010280x | 1.011198x | 1.009363x | **no** |
| 3 | 1.012440x | 1.011779x | 1.010279x | 1.013282x | **no** |
| Aggregate | 1.011264x | 1.011238x | 1.011198x | 1.011278x | not the promotion rule |

Correctness passed before timing, after timing, and on fresh inputs. The two
arms use the same process, stream, tensors, allocations, metadata, W13,
activation/quant, PDL/SM/TC state, and output work. Only W2 changes. Three
independent series retain ten alternating AB/BA pairs each, reversed initial
order, all raw samples, zero candidate fallback, and zero reference
delegation.

## Ordered controls and bounded attempts

The stock identity control is centered at parity:
[`identity_leaf_eager.json`](identity_leaf_eager.json) reports aggregate
`1.000378 / 1.000614 / 1.000661 / 1.000567x` for pooled, balanced, AB, and BA.

Route A reproduces the historical candidate honestly on the pinned current
base:
[`stock_rowmap_vs_psum_stage8_leaf_eager.json`](stock_rowmap_vs_psum_stage8_leaf_eager.json),
run `20260729T113158254902Z-fa291f21`.

| Series | Pooled | Balanced | AB median | BA median | All >=1.03 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1.058133x | 1.060989x | 1.064091x | 1.057896x | yes |
| 2 | 1.057558x | 1.057758x | 1.057408x | 1.058107x | yes |
| 3 | 1.057713x | 1.061117x | 1.058347x | 1.063894x | yes |
| Aggregate | 1.057661x | 1.058283x | 1.058459x | 1.058107x | yes |

The aggregate median falls from `0.338976` ms for same-base stock row-map W2
to `0.320496` ms for stage-8 PSUM.

The only source residual attempt was the plan-fixed exact stage cap:
[`psum_stage8_vs_stage7_leaf_eager.json`](psum_stage8_vs_stage7_leaf_eager.json).
It changes only E32/M35200/N6144/K2048 PSUM expected-M1024 compiled-NK from
eight stages to seven. The calculated shared-memory requirement drops by
25,600 bytes, but every series regresses. Aggregate stage8/stage7 is
`0.969134 / 0.969041 / 0.969039 / 0.969043x`; the median rises from
`0.320512` to `0.330720` ms. Stage 7 fails even the `1.00x` source
non-regression rule and is rejected. Stage 8 remains the selected diagnostic
candidate, not a production replacement.

No broad stage/tile/autotune sweep, expected-M drift, compiled-MNK variant,
gap zeroing, duplicate endpoint work, or global PDL/SM policy mutation was
performed. The invalid historical poisoned/event `1.2574x` result was not
repeated or cited.

## Exact correctness, ABI, and production route

[`correctness_matrix.json`](correctness_matrix.json) covers seven fixed and
adversarial distributions:

- exact 32,982 valid / 35,200 aligned random data;
- empty and repeated endpoints with poisoned storage;
- uniform zero;
- highly skewed ramp;
- one dominant expert at maximum rows with extreme finite values;
- repeated zero-length intervals and poisoned gaps; and
- endpoint/store/tile boundaries including 0, 1, 15, 16, 127, 128, 129,
  1,023, 1,024, 1,025, 1,151, and 1,152 rows.

Across 1,229,512,704 compared elements there are zero failing elements,
anomaly mismatches, maximum absolute or relative errors, and `calc_diff`.
The poisoned-valid case has the same 6,144 nonfinite positions in both
outputs. Metadata and packed scales are immutable, stock output remains
preserved after the candidate call, output ownership is distinct, and rows
beyond the inherent 16-row store tail remain poisoned.

The exact W2 ABI is E32, A FP8 `[35200,2048]`, packed-int32 UE8M0 A scale
`[35200,4]` stride `[1,35200]`, B FP8 `[32,6144,2048]`, packed-int32 B scale
`[32,6144,4]` stride `[24576,1,6144]`, Task 28 endpoint `int32[32]`, and BF16
output `[35200,6144]`. The final endpoint is 35,101. The call is
`compiled_dims="nk"`, `expected_m_for_psum_layout=1024`,
`disable_ue8m0_cast=True`, `ensure_zero_padding=False`, with recipes `None`.

[`production_validation.json`](production_validation.json) exercises the real
SGLang route at commit `f9e00543c`:

- default-off import performs no CUDA initialization or candidate DSO load;
- explicit selection requires exact TP8/DP8/EP8 normal-DeepEP topology and the
  content-addressed manifest;
- the selected leaf is exactly one GemmType-5 W2 kernel with no helper/copy;
- the containing route is exactly stock W13, stock fused activation/packed
  quant, and candidate W2;
- the Task 28 endpoint pointer is passed directly and Task 29's activation
  selector remains disabled;
- valid-row output is bit-identical to same-base stock
  (`max_abs_error=0.0`);
- unsupported shapes return before candidate launch, exact-target malformed
  ABI/recipe/endpoint calls raise; and
- an injected selected-W2 failure propagates after the stock W13 call without
  a stock-W2 retry.

The full source/hash/ownership trace is in
[`reachability_and_contract.md`](reachability_and_contract.md).

## Blackwell final-binary evidence

The selected DSO, measured cubin, generated CUDA, build manifest, compressed
PTX, JIT/measured SASS, ELF, and nvdisasm are retained under
[`codegen/psum/`](codegen/psum/). The timed measured cubin hashes to
`d80be5e594ec...`; the DSO hashes to `f8cca6b3d785...`.

[`codegen/psum/summary.json`](codegen/psum/summary.json) was collected under
the scheduler wrapper from a fresh task-local JIT cache with unchanged
compiler flags. It binds byte-identical generated CUDA and identical SASS and
resource text back to the authoritative measured leaf JIT key. It proves:

- PTX `tcgen05.mma.cta_group::2` count 16;
- SASS `UTCQMMA.2CTA` count 16;
- ELF `EIATTR_TCGEN05_2CTA_USED`;
- actual cluster `[2,1,1]`, 148 CTAs, 74 two-CTA clusters, one B200 wave;
- TMEM alloc/load/dealloc, TMA load/store, mbarrier, cluster mapping/barriers,
  and two-CTA synchronization;
- 50 registers/thread, 1,024 static and 213,804 dynamic = 214,828 total shared
  bytes; and
- zero stack/local bytes and zero LDL/STL spills.

The isolated rebuild cubin bytes differ from the measured cubin because of
nondeterministic container metadata. Generated CUDA, SASS, and resource text
are identical, and the measured-cache SASS/cubin remains authoritative.

NCU was not invoked: after the required stage-7 hypothesis was directly
falsified by fair timings, final code generation, resource accounting, and
cluster capture left no concrete profiler question. This follows the requested
profile-only-for-a-question rule.

## Graph, stream, overlap, and acceptance

Normal-DeepEP prefill is eager, so eager leaf and region gates govern.
Nevertheless, both semantic graph lanes pass:

- the leaf file has separately captured non-default-stream one-kernel
  reference/candidate graphs, exact deterministic replay, changed inputs and
  endpoints, poisoned output, stable pointers, and no forbidden nodes;
- the region file has exactly three candidate nodes—stock W13, stock
  activation, selected W2—with the same liveness/freshness checks.

Graph leaf aggregate is about `1.058x`; graph region aggregate is about
`1.011x`. Those timings are diagnostic only and agree with the eager terminal
decision.

The accepted Task 28 artifact proves normal-DeepEP dispatch/scatter stream and
event ordering plus direct endpoint lifetime through combine. The audited host
has four B200 GPUs, the lease exposes one GPU per command, and the target
checkpoint is absent. Exact TP8/DP8/EP8 checkpoint and full dispatch-to-combine
overlap validation therefore cannot run locally; TP4 would change the rank
shape and is not a substitute. Exact future commands are in
[`external_tp8_commands.md`](external_tp8_commands.md). Since the mandatory
local region already failed, this revision is not an
`external-acceptance-candidate`.

## Reproducibility, review, and caveats

[`formal_evidence_audit.json`](formal_evidence_audit.json), generated by
[`../../audit_task30.py`](../../audit_task30.py), independently re-runs the
schema-v2 auditor on all six runner files, recomputes all 360 timed samples and
four estimators, closes runner/capture/call accounting, verifies clean
measurement commits and physical GPU 2/3 leases, and rehashes correctness,
production, build, cubin, DSO, and compressed codegen evidence. It passes with
zero problems, errors, or warnings.

CPU review results:

- `testbench/bin/selftest.py`: 24 tasks, 0 problems;
- `serving_native/selftest.py`: 50 fixed workloads;
- `serving_native.test_contract_v2`: 34 tests passed;
- five Task 30 SGLang default-off/dispatch/source contract functions passed
  by direct invocation with a minimal `pytest.raises` compatibility shim,
  because `pytest` is not installed; and
- the knowledge entry validates before installation.

[`verify_harness.json`](verify_harness.json) records that
`verify_harness.py` reaches the known repository-wide frozen projection
failure: when its configured SGLang Python has no CUDA, `sync_glm52_tasks.py
--check` omits tensor tables and reports all 48 generated `problem.json` /
`README.md` files stale. The preceding compile, both selftests, 34 unit tests,
knowledge lint/index/distill, and diff check pass. Task 30 does not own and did
not edit any frozen generated task file.

Provenance:

- required Kernel-Harness base:
  `a4191d07b0ec3c4ba1d3cf5cd1aef57521f93711`;
- required SGLang base:
  `acf614cb955ab215c467a2d786c4a94818440728`;
- SGLang integration:
  `f9e00543c8aece7c2dc37005128a794b7bc5f466`;
- pinned DeepGEMM:
  `edcf77b276965de8f03cdc47c23f01b08bf7c7ab`;
- build manifest SHA256:
  `9bee8aac4df9213cf64f9d92ca611785d0da4b4ecb239377ff7da0bb1cc75891`;
- formal audit SHA256:
  `22395ca5d894cabf18e03008ed88cd47a086a3254ba93c01b624c862c8d36cee`.

Every cited CUDA execution and final static CUDA-tool command ran through
`with_flexible_gpu.sh` with inherited candidates 2 and 3 and task-local
caches. Four codegen attempts and one production retry returned exit 75 and
were treated as busy. One read-only exploratory `cuobjdump --dump-elf` command
was accidentally invoked outside the wrapper; it did not bind/query a GPU or
produce cited evidence. The authoritative ELF evidence was recollected under
the wrapper. See [`attempt_ledger.md`](attempt_ledger.md).

No branch was pushed. The complete source portfolio and evidence are committed
locally, and the production selector remains off.
