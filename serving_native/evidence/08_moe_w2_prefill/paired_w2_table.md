# Paired W2 component results

The table is populated only from raw JSON emitted by the interleaved
serving-native runner on one locked physical B200. The 3% median gate is a
component-development threshold, not production promotion.

| Variant | Raw result | Correct | reference p50 | candidate p50 | paired median speedup | paired p10–p90 | >=3% | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| identity pair 1 | pending | pending | pending | pending | pending | pending | pending | pending |
| identity pair 2 | pending | pending | pending | pending | pending | pending | pending | pending |
| identity pair 3 | pending | pending | pending | pending | pending | pending | pending | pending |
| PSUM, expected M 1024, no output-gap zeroing | pending | pending | pending | pending | pending | pending | pending | pending |
| PSUM, no expected-M hint | pending | pending | pending | pending | pending | pending | pending | pending |
| PSUM, expected M 1024, zero output gaps | pending | pending | pending | pending | pending | pending | pending | pending |
| PSUM, `compiled_dims=mnk` diagnostic | pending | pending | pending | pending | pending | pending | pending | pending |

Correctness is checked before timing against a frozen stock snapshot and only on
the real per-expert rows consumed by `ep_gather`; output gaps are deliberately
unobservable. All pending cells remain non-evidence until their linked JSON exists.
