# Paired W2 component results

The table is populated only from raw JSON emitted by the interleaved
serving-native runner on one locked physical B200. The 3% median gate is a
component-development threshold, not production promotion.

| Variant | Raw result | Correct | reference p50 | candidate p50 | paired median speedup | paired p10–p90 | >=3% | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| identity pair 1 | [JSON](baselines/identity_pair_1.json) | yes | 0.336944 ms | 0.336928 ms | 0.999100x | 0.995168–1.003537x | no | noise control |
| identity pair 2 | [JSON](baselines/identity_pair_2.json) | yes | 0.336912 ms | 0.336960 ms | 0.999715x | 0.997253–1.003704x | no | noise control |
| identity pair 3 | [JSON](baselines/identity_pair_3.json) | yes | 0.336928 ms | 0.336864 ms | 1.000713x | 1.000000–1.003609x | no | noise control |
| PSUM, expected M 1024, no output-gap zeroing | [JSON](experiments/moe_w2_contig_psum_probe.json) | yes | 0.336816 ms | 0.316400 ms | 1.064482x | 1.059181–1.065541x | yes | component winner; no production promotion |
| PSUM, no expected-M hint | [JSON](experiments/moe_w2_contig_psum_expected_none_probe.json) | yes | 0.336960 ms | 0.316624 ms | 1.064358x | 1.058173–1.071949x | yes | indistinguishable from primary |
| PSUM, expected M 1024, zero output gaps | [JSON](experiments/moe_w2_contig_psum_zero_padding_probe.json) | yes | 0.336880 ms | 0.319440 ms | 1.054704x | 1.050629–1.060917x | yes | directionally slower; not selected |
| PSUM, `compiled_dims=mnk` diagnostic | [JSON](experiments/moe_w2_contig_psum_mnk_probe.json) | yes | 0.336816 ms | 0.316448 ms | 1.064222x | 1.059469–1.064967x | yes | no benefit; dynamic-M risk |

Correctness was checked before timing against a frozen stock snapshot and only
on the real per-expert rows consumed by `ep_gather`; output gaps are deliberately
unobservable. The identity paired-median envelope is 0.999100–1.000713x, while
every PSUM p10 exceeds 1.0506x. The top three non-zero-padding PSUM distributions
overlap, so the data does not establish a meaningful winner among them or a
benefit from the expected-M hint or `mnk` compilation. These are single-B200,
one-rank replay results, not live EP8 or containing-region acceptance.
