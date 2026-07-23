# Paired W13 component results

Measurement was serialized by `with_all_gpus_lock.sh` on physical B200 GPU 0
(`GPU-30b619de-87f2-1862-0d07-a595da8fe417`). Each row is one interleaved
reference/candidate run with 3 warmups and 10 timed pairs. The workload is the
single-rank production ABI for the provisional EP8 rank-5 router replay
(32 experts, 32,982 valid rows, 35,200 aligned rows, K6144, fused N4096, packed
UE8M0 scales). Correctness covers valid W13 rows and the following SwiGLU
boundary.

| Arm | Raw result | Correct | Reference p50 | Candidate p50 | Paired speedup | Paired p10–p90 | ≥3% component gate | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| identity pair 1 | [identity_pair_1.json](baselines/identity_pair_1.json) | yes | 0.646144 ms | 0.645088 ms | 0.999950x | 0.997324x–1.009217x | n/a | identity/noise control |
| identity pair 2 | [identity_pair_2.json](baselines/identity_pair_2.json) | yes | 0.644848 ms | 0.641824 ms | 1.003516x | 0.999950x–1.011677x | n/a | identity/noise control |
| identity pair 3 | [identity_pair_3.json](baselines/identity_pair_3.json) | yes | 0.643840 ms | 0.643360 ms | 1.000099x | 0.997176x–1.006438x | n/a | identity/noise control |
| PSUM, expected M 1024, no output-gap zeroing | [moe_w13_contig_psum_probe.json](experiments/moe_w13_contig_psum_probe.json) | yes | 0.646128 ms | 0.614240 ms | 1.052746x | 1.047795x–1.057321x | yes | selected profiling arm |
| PSUM, no expected-M hint | [moe_w13_contig_psum_expected_none_probe.json](experiments/moe_w13_contig_psum_expected_none_probe.json) | yes | 0.644448 ms | 0.611184 ms | 1.053284x | 1.046166x–1.057407x | yes | equivalent within observed noise; retain explicit expected-M contract |
| PSUM, expected M 1024, zero output gaps | [moe_w13_contig_psum_zero_padding_probe.json](experiments/moe_w13_contig_psum_zero_padding_probe.json) | yes | 0.645120 ms | 0.619872 ms | 1.039054x | 1.037706x–1.046755x | yes | rejected: extra work loses 1.3 percentage points |
| PSUM, `compiled_dims=mnk` diagnostic | [moe_w13_contig_psum_mnk_probe.json](experiments/moe_w13_contig_psum_mnk_probe.json) | yes | 0.641008 ms | 0.609984 ms | 1.050259x | 1.045352x–1.060855x | yes | rejected: no gain over lower-risk `nk` specialization |

The selected arm clears only the component threshold. It is not enabled in
SGLang: graph/overlap, containing-region, and TP8 end-to-end acceptance remain
independent gates.
