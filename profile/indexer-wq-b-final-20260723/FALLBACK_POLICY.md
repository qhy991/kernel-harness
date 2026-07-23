# Final fallback policy

No indexer `wq_b` replacement is enabled for M16, M32, or any other bucket.

- SGLang remains on its stock `Indexer._fused_q_prepare_and_store` call to the
  production `ReplicatedLinear`/DeepGEMM implementation.
- There is no environment flag, registry entry, shape dispatch, ABI adapter,
  or alternate kernel installed by this goal.
- Eager and CUDA Graph execution therefore retain the pre-goal stream,
  synchronization, packed-scale, allocation, and output behavior.
- The rejected source diff is retained only as
  `../indexer-wq-b-sms-integrated-20260723/source/rejected_sglang_sms_budget.patch`.
- The experimental Kernel-Harness candidates remain measurement artifacts and
  are never selected by production.

This fail-closed policy is intentional: a future attempt starts from stock and
must independently pass the unchanged 3% paired-p50, correctness, graph/region,
and TP8 end-to-end gates.
