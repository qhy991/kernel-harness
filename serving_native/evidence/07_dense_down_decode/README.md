# Task 07 evidence index

Task 07 ends as **`no-replacement`**. The genuine one-SM M16 and M32
implementations are bitwise correct and faster as isolated device kernels,
but neither independent M bucket passes the mandatory eager performance
lanes. No production dispatch was added and the stock default remains on.

Authoritative evidence:

- `final/terminal_summary.json` — audited machine-readable disposition,
  recomputed gates, source identities, and evidence hashes.
- `correctness/correctness.json` — adversarial correctness, ownership, graph,
  stream, merge, mutation, poison, and fail-closed ABI matrix.
- `correctness/bounded_feasibility.json` — all four required CUTLASS 4.2.1
  one-SM swap-AB tile decisions.
- `performance/a1/` — fixed-N/K DeepGEMM results.
- `performance/b1/` — all mandatory one-SM eager and CUDA-Graph results.
- `performance/identity/` — order-balanced stock-vs-stock controls.
- `binaries_final/manifest.json` — retained source/cubin/PTX/SASS/ELF,
  cluster, graph-node, TMEM/TMA, and one-CTA topology proof.
- `environment/environment_v2.json` — corrected environment, repository,
  cache, GPU-policy, disk, CUTLASS provenance, and checkpoint audit.
- `reachability/reachability_and_contract.md` — live production path,
  exclusions, exact ABI, eager/graph/SBO/merge topology, and production state.
- `attempt_ledger.md` — every bounded approach and its causal disposition.
- `final/final_report.md` — concise reviewer handoff.

`environment/environment.json` and `binaries/` are retained failed/superseded
collection attempts. They are non-promotional; the paths above are the final
records.
