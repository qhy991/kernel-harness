# Task 06 evidence index

Task 06 ends as **`no-replacement`**. Both mandatory one-SM implementations
are correct and structurally genuine, but neither M16 nor M32 passes every
required local performance lane. No production dispatch was added and the
stock default remains unchanged.

Authoritative evidence:

- `terminal_summary.json` — machine-readable terminal decision, result hashes,
  binary hashes, and recomputed gates.
- `correctness_matrix_final.json` — final correctness, graph, stream, ownership,
  mutation, and fail-closed ABI matrix.
- `performance/final/` — 16 candidate and 16 stock-vs-stock identity results.
- `binaries/` — exact selected CUDA sources, cubins, ELF metadata, resources,
  and final `nvdisasm` output for stock, B1, and B2.
- `final_report.md` — disposition and reviewer summary.
- `performance.md` — all required local performance lanes.
- `reachability_and_contract.md` — model identity, runtime topology, ABI,
  semantic mode, environment, and external-gate status.
- `build_and_binary.md` — mandatory B1/B2 implementation and final-binary
  evidence.
- `source_manifest.md` — committed source identities and exact source hashes.
- `instruction_and_prior_audit.md` — required instruction and historical
  evidence audit.
- `attempt_ledger.md` — retained positive and negative attempts.
- `external_tp8_commands.md` — fail-closed future checkpoint/TP8 validation
  recipe; it is not a promotion route for this rejected candidate.

`correctness_matrix_v1.json`, `performance/candidate/`, and `probes/` are
retained development evidence. They are superseded and non-promotional.
