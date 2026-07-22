# Rejected preflight measurements

These files are retained as negative workflow evidence and are not valid
production baselines.  The first draft of the new workload incorrectly passed
the original context length (`8192`) to FlashMLA metadata and used
`1/sqrt(576)` score scaling.

The production SGLang path instead passes `compute_dsa_seqlens(...)`, which
clamps the logical selected-token length to DSA top-k (`2048`), and uses the
model attention scaling `1/sqrt(qk_nope_head_dim + qk_rope_head_dim)` =
`1/sqrt(192 + 64)` = `0.0625`.  The workload was corrected before Nsight
profiling or candidate work.  No latency number in this directory is cited.
