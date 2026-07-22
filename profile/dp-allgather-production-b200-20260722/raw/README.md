# Raw benchmark artifacts

This directory is intentionally empty at campaign creation. Locked TP4 diagnostic
runs write timestamped subdirectories here. External TP8 runs must use the separate
`tp8-production-external` subtree and must never copy or rename TP4 results into it.

Commit JSON, stdout/stderr logs, environment/import facts, topology, and git status
together. Do not hand-edit benchmark JSON.

The locked launcher writes `COMPLETE.txt` only after every requested replicate
finishes. Any early exit writes `INCOMPLETE.txt`; all JSON in that bundle is
retained for diagnosis but excluded from performance gates. `--workload` limits a
bundle to one named TP4 workload when scarce lock time should not be spent on all
four diagnostics.
`--replicates 1` may be used with three unique session labels; each is still a
separate torchrun initialization, and the oracle requires all three eligible
results before considering the local gate.
