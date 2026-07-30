# Task 09: dense shared-expert down projection prefill

Terminal disposition: `no-replacement`. Production remains stock and default
off.

This bundle closes the exact standalone shared-expert down-projection bucket
`M4096/N6144/K2048` on B200/SM100. DeepGEMM fixed-NK and fixed-MNK controls did
not clear the 1.03 four-estimator gate. Both correct CUTLASS 4.2.1 two-SM
packed-scale variants were substantially slower than stock.

Start with:

- `final_report.md` for the decision;
- `performance.md` for the paired results and Nsys interpretation;
- `build_and_binary.md` for PTX, SASS, resource, cluster, and artifact identity;
- `reachability_and_contract.md` for the production route and ABI;
- `attempt_ledger.md` for every retained failure;
- `TERMINAL_DISPOSITION.json` and `FINAL_MANIFEST.json` for machine-readable
  closure.

The raw three-by-50-pair series, correctness/fault/graph matrix, exact binary
audit, profiler capture, symbols, and compressed disassembly are under
`results/`, `runtime/`, and `binary_truth/`.
