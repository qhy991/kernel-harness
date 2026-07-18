# Seed / Candidate Hash Record

Recorded Round 0: 2026-07-18T08:42:44Z UTC. Updated Round 2 to reflect the final patch (the optimized
candidate diverges from the seed by design; the byte-identical seed is preserved separately).

## AC-1 seed provenance — byte-identical copy of the clean harness seed

The clean harness seed was copied byte-for-byte and is preserved at `candidate/candidate_seed.py`:

```
f0bff53cbfe668e2abce3bdd546a514bc5f2c2e5e815168a85ab5814ce624bc1  $KDA_HARNESS_ROOT/testbench/tasks/glm52/moe_down_proj_prefill/candidate.py   (harness seed)
f0bff53cbfe668e2abce3bdd546a514bc5f2c2e5e815168a85ab5814ce624bc1  $CLAUDE_PROJECT_DIR/candidate/candidate_seed.py                              (preserved seed)
```

cmp: byte-identical (exit 0), 1910 bytes each. This is the AC-1 evidence that the seed copy matched the
frozen harness seed exactly at copy time.

## Final optimized candidate (the submitted `candidate/candidate.py`)

The submitted candidate is a lossless, stateless per-shape knob dispatch derived from that seed; it
intentionally differs from the seed and therefore has a different hash:

```
0ae7fe6b737ce48e2c95b8744ab970a33c3cc1b51f3dfc94672239079779ae2d  $CLAUDE_PROJECT_DIR/candidate/candidate.py                                   (optimized candidate)
```

This is the sha printed by the harness in every candidate run log (`sha=0ae7fe6b737c`), so the evidence
here matches the run logs and the final patch.

## Harness git status at seed-copy time (unchanged through the campaign)

```
 M testbench/tasks/glm52/index_k_proj_decode/candidate.py
 M testbench/tasks/glm52/o_proj_decode/candidate.py
 M testbench/tasks/glm52/o_proj_prefill/candidate.py
```

`moe_down_proj_prefill/candidate.py`: CLEAN (not listed above) — the frozen task path was never modified.
