# GSM8K index-37 single-request isolation

This diagnostic replays the sole stable answer difference from the 50-request
quality run without concurrent batching. It uses the same frozen GSM8K file and
5-shot prefix, selects only dataset index 37 (`start_offset=32`), sets
`num_threads=1`, pins `enable_thinking=false`, and restarts the service in
`winners_before -> swiglu -> winners_after` order.

The CUDA Graph maximum batch is 1. The candidate log proves
`cuda_grid_stride` selection for M=1 on all eight B300 ranks.

| arm | answer | correct | elapsed |
|---|---:|---:|---:|
| winners before | 2 | yes | 2.574 s |
| grid-stride candidate | 2 | yes | 2.347 s |
| winners after | 2 | yes | 2.587 s |

The A/B/A classification is `exact_metric_match`; all arms have no empty
responses. This rules out a deterministic single-request error for the
regressed question. Together with the 50-request result, the evidence indicates
that the repeatable 98% versus 96% difference depends on concurrent continuous
batching and its evolving kernel-shape/admission sequence. It does not prove
that the grid-stride leaf math or its M=1 PDL path produces a wrong value.

The conservative production verdict is unchanged: the 50-request metric is not
identical, the sample is too small to estimate a population accuracy loss, and
the candidate remains opt-in pending a larger labeled fixed-admission test.
