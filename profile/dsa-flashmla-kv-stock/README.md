# Stock `flashmla_kv` evidence

This directory is the reference evidence for the explicitly selected GLM-5.2
`flashmla_kv` decode path.  It is distinct from the no-flag SM100 TRT-LLM
default and uses the production scaled 656-byte FP8 KV-cache row.

- `analysis/reachability_m{16,32}.json` and `nsys_driver_m{16,32}.json` are
  direct production-symbol probes.  They record the exact call ABI, extension
  import, package version, scheduler values, and reached kernels; they are not
  full SGLang backend-method hit traces.  Their historical `source_entry` field
  uses the plan's `DSAAttentionBackend` label, while the literal current class
  is `DeepseekSparseAttnBackend`; the driver now records both names and labels
  their scope explicitly for future collections.
- `analysis/baseline_m*_run*.json` contains three same-session neutral paired
  baselines per bucket.
- `reports/nsys_m*.nsys-rep` plus the exported CSV and summary JSON files
  identify the split-KV main and combine kernels and their PDL overlap.
- `reports/ncu_*.ncu-rep` plus `metrics_key_*.json` contain full NCU evidence
  for both main buckets and both stock combine buckets.

The source-lane reports retain two negative profiler facts: the release wheel
lacks usable line information (source locations resolve to `?:0`), and PM
sampling produced no instances because these kernels are too short.  The full
metric reports remain usable and are the cited NCU evidence.

`rejected-preflight-context8192-scale576/` is deliberately excluded from all
claims; its README explains the corrected ABI error.
