# GLM-5.2 DSA prefill optimization report

Date: 2026-07-22

## Outcome

**Disposition: no replacement.** The only measured source/configuration trial,
disabling programmatic dependent launch for the exact M4096 FP8 TRT-LLM sparse
MLA leaf, produced a pooled paired p50 of **0.996817x** (a 0.318% regression)
across 90 isolated-worktree pairs. It was rejected and fully reverted. The final
SGLang path is stock for every bucket.

This is **not** an eight-rank production-acceptance result. A real SGLang request,
the complete DSA region, and end-to-end TP8/DP8/EP8 prefill could not run because
the configured model directory is empty and only one GPU was authorized. Those
gates remain unchanged and unpassed; see
[`external_validation_blocker.md`](external_validation_blocker.md).

## Evidence status

| Deliverable / gate | Result |
|---|---|
| Current source dispatch trace | complete; FP8 SM100 default resolves DSA prefill to `trtllm` |
| Real production-request trace | blocked; no checkpoint payload |
| Exact rank-local production-call ABI | measured on one B200 |
| Named serving workload and structural tests | added for M4096/context32768, plus two named diagnostic distributions |
| Three paired stock controls | complete on isolated SGLang worktree |
| Nsight Systems + Nsight Compute | complete for stock and PDL-off rank-local leaf |
| Justified SGLang source attempt | complete; commit `b03db3f64`, then reverted by `5a444f66c` |
| Representative-distribution leaf correctness | passed mandatory runner comparison for three generated distributions |
| ≥3% paired p50 leaf win | failed |
| Full DSA region | not run; model unavailable |
| Eight-rank / end-to-end acceptance | not run; model and eight ranks unavailable |
| Final production enablement | none; stock fallback active everywhere |

## Reachability and exact workload

Current source resolution on B200 defaults DSA KV cache to FP8 E4M3 and separately
resolves the prefill backend to `trtllm`. `DeepseekSparseAttnBackend.forward_extend`
then calls `_forward_trtllm(..., is_prefill=True)`, which prepares FP8 Q/KV and
the sparse page table before invoking
`flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(backend="trtllm-gen")`.
The complete code trace and line references are in
[`reachability.md`](reachability.md).

The new `dsa_trtllm_prefill_m4096_ctx32768` workload exercises the exact
rank-local library call with:

- query FP8 E4M3 `[4096,1,64,576]`;
- paged KV FP8 E4M3 `[512,1,64,576]`, page size 64;
- int32 sparse table `[4096,1,2048]`, top-k 2048;
- 32K maximum context, BF16 value output with dimension 512;
- 384 MiB workspace, eager execution.

[`runtime_abi_trace.json`](runtime_abi_trace.json) records the actual tensor
metadata, source import, B200 CC10.0 device, stream 0, and
`is_current_stream_capturing=false`. The scattered index table is generated and
is not claimed to be a live indexer trace. The frozen BF16/flat-KV FlashMLA task
is operationally mismatched and was not used for the decision.

## Paired results

The authoritative control uses the isolated SGLang worktree and interleaved
A/B timing:

| Series | Pairs | Pooled paired p50 | P10 | P90 | Decision |
|---|---:|---:|---:|---:|---|
| stock vs stock | 60 | 0.999388x | 0.982199x | 1.007681x | local noise control |
| fail-closed SGLang source trial | 90 | 0.996817x | 0.987667x | 1.004250x | regression; reject |

Raw files and per-run p50s are enumerated in
[`attempt_ledger.md`](attempt_ledger.md). Each persisted candidate JSON was
written only after the serving runner's mandatory pre-timing output comparison.
The generated scattered-32K, trailing-32K, and scattered-eight-sequence checks
all completed, but none passed the 3% performance gate.
The reproducible pooled table is also retained as
[`paired_summary.md`](paired_summary.md). Earlier same-SHA, non-isolated probes
remain in the ledger but are excluded from this headline.

## Profile diagnosis

The stock rank-local call is not launch-bound or HBM-bandwidth-bound. Nsight
Systems attributes 96.0% of recorded GPU kernel time to one generated SM100
sparse-FMHA kernel, averaging 832326.5 ns over 25 launches. NCU reports:

| Dimension | Stock observation |
|---|---|
| Launch / occupancy | grid 4096, block 512, 27.676 waves/SM; 128 registers/thread and 220672 B shared memory limit residency to one block/SM; theoretical 25.0%, achieved 24.816% |
| Tail / balance | the PM long-scoreboard series is broadly flat across 835 active samples and drops cleanly; no material terminal tail is visible for this uniform generated distribution |
| Stalls | source PC sampling: 60.639% long scoreboard, 10.747% short scoreboard, 9.924% wait, 10.254% selected |
| Tensor path | tensor-pipe activity 62.612% of peak elapsed; SASS contains `UTCQMMA`, `UTMALDG`, TMEM loads/stores, and cross-warp `SYNCS` operations |
| Memory | DRAM read 3.163% of peak (242.66 GB/s), write 3.496%; L1 aggregate hit 63.188%, L2 hit 94.458%; global-load sectors/request 11.435 |
| Kernel body | 4888 AOT SASS instructions; vendor binary has no source-line mapping |

The combined diagnosis is sparse-gather and cross-warp pipeline latency inside
the generated persistent kernel: long scoreboards dominate and accesses are
poorly coalesced, while DRAM bandwidth is almost idle and tensor/TMEM activity
is already substantial. Occupancy is resource-limited but achieved occupancy
nearly equals its theoretical ceiling. The flat sampled stall timeline does not
identify a tail opportunity at this generated distribution.

The PDL-off profile is materially identical: the same symbol and launch
resources, 841.216 us NCU duration versus 838.752 us stock, and the same ordered
4888 SASS instructions after address normalization. Nsight Systems' mean differs
by only -0.019%. Therefore changing the call's PDL flag does not address the
measured device bottleneck.

Raw/re-openable artifacts:

- [`stock full NCU`](../../profile/dsa-prefill-trtllm-m4096-stock-20260722/reports/full-stock-m4096.ncu-rep),
  [`stock source NCU`](../../profile/dsa-prefill-trtllm-m4096-stock-20260722/reports/source-stock-m4096.ncu-rep),
  [`stock nsys`](../../profile/dsa-prefill-trtllm-m4096-stock-20260722/reports/nsys-stock-m4096-fullapp.nsys-rep)
- [`PDL-off full NCU`](../../profile/dsa-prefill-trtllm-m4096-pdl-off-20260722/reports/full-pdl-off-m4096.ncu-rep),
  [`PDL-off source NCU`](../../profile/dsa-prefill-trtllm-m4096-pdl-off-20260722/reports/source-pdl-off-m4096.ncu-rep),
  [`PDL-off nsys`](../../profile/dsa-prefill-trtllm-m4096-pdl-off-20260722/reports/nsys-pdl-off-m4096-fullapp.nsys-rep)

## Source trial and rollback

SGLang commit `b03db3f648f9db5b9264638716d20adacc510d6e` integrated
PDL-off behind exact model/backend/device/dtype/layout/topology/graph/M guards.
Every mismatch returned the stock `None` policy, so unsupported inputs failed
closed without synchronization or device-to-host dispatch. It was a Python-only
call-site experiment; the installed FlashInfer binary was not overwritten.

The source-integrated measurements regressed, and isolated-leaf neutrality could
not establish safe predecessor overlap for the containing region. Commit
`5a444f66cf5764d2d76003a3a4c4631af152a253` therefore reverts the trial in full.
There is no enabled operator × M × ABI × topology bucket.

## Final policy

- `SGLANG_GLM52_OPT=0` remains the production reference.
- No explicit `enable_pdl` override is present in the final SGLang DSA prefill
  call.
- All shapes, ABIs, topologies, and graph modes use stock FlashInfer/TRT-LLM
  behavior.
- The candidate, source-attempt commit, raw measurements, and rollback are kept
  as negative evidence; no branch was pushed and no installed package was
  modified.

Complete package, GPU, tool, import-path, topology, and repository provenance is
in [`environment.json`](environment.json). Kernel-Harness source/workload commits
are `8610fadfffc79a5a291ea6555bf45fb5263d3103`,
`6ebe696c95da1193a936adb82a3d3b8ee29c074d`, and
`b305e7baa997dfd166c7287e6c79d88d3462e401` (knowledge closeout).

This disposition avoids promoting a sub-noise leaf result and leaves the
unchanged eight-rank region/end-to-end gates for any future candidate.
