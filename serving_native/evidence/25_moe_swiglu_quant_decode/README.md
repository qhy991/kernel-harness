# Task 25 evidence index

Terminal disposition: **no-replacement**.

The candidate is correct and materially faster as an independently captured
activation/quant CUDA Graph, but it does not deliver the mandatory `1.03x`
speedup in the containing
`stock W13 -> activation/quant -> stock W2` region. Production therefore
remains on the unchanged stock path.

- `final_report.md`: disposition and compact result summary
- `reachability_and_contract.md`: production route, semantics, ABI, and dispatch
- `correctness_and_fallback.md`: eager/graph correctness and fail-closed evidence
- `performance.md`: complete promotion-gate analysis
- `attempt_ledger.md`: every bounded route and why it stopped
- `audit_and_provenance.md`: commits, environment, audits, and known verifier caveat
- `external_tp8_commands.md`: frozen future-only TP8/DP8/EP8 procedure
- `performance_summary.json` / `performance_series.csv`: recomputed official summary
- `results/`: 34 raw official result JSON files
- `audits/`: 34 standalone audit reports
- `probes/`: advisory route-selection probes
- `correctness_matrix.json`: four-variant eager and CUDA Graph correctness
- `production_dispatch.json`: default-off and fallback/error dispatch proof
- `run_official_matrix.sh`: exact official measurement script
- `summarize_results.py`: raw-result summarizer
- `SHA256SUMS`: evidence-content manifest

The generated-code and NCU package is retained at
`profile/task25-swiglu-triton-row2048-m16-fallback-decision/`.
