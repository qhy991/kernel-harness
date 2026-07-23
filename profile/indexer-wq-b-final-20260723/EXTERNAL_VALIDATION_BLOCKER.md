# External production acceptance status

The production TP8/DP8/EP8 end-to-end lane was not executed and is not being
relabeled as a four-rank result.

Two independent requirements are unavailable in this isolated host state:

1. The host exposes four B200 GPUs, while the fixed production gate requires
   eight ranks.
2. No complete GLM-5.2 checkpoint is present. The only matching Hugging Face
   cache contains two small metadata blobs for
   `models--nvidia--GLM-5.2-NVFP4`; no weight shard is available. That NVFP4
   model also cannot silently substitute for the packed-FP8 target fixed by the
   goal.

This is not the only missing promotion step: the candidate already failed the
single-GPU full-region performance gate (and the Triton replacement failed
consumer correctness), so no candidate is eligible to enter TP8 acceptance.
The required TP8 gate remains unchanged for any future replacement.

The four-rank script under
`../indexer-wq-b-sms-tp4-diagnostic-20260723/harness/` completed under the
exclusive four-GPU lock. All ranks passed bitwise eager and graph correctness,
but M16 remained below the performance threshold and M32 regressed. The raw
result is retained in that directory and must never be cited as TP8
acceptance.
