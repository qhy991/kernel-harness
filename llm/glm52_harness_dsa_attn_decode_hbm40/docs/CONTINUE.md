# CONTINUE — dsa_attn_decode USER DECISION

**Choose option 1: evidence-backed reviewed NO-GO.**

Do NOT build Triton. Do NOT build FlashMLA/CUTLASS fork.

## Why
docs/floor_evidence.md: M16 realistic gather floor ~12.42 us ≈ strict ceiling
12.533760 us. No physical slack for QK/softmax/AV + reduction. M32 may have
~4 us gather headroom but both shapes must clear >40%; M16 fails the joint target.

## Job
1. Update docs/results.md → NO-GO-CONFIRMED with floor table.
2. Update docs/attempt_dag.md: prune A1/P2/P3 as below-floor; keep A0 stock seed.
3. Update docs/run_log.md with this decision.
4. Commit artifacts. STOP.
