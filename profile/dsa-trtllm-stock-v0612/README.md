# Rejected backend path

These artifacts are retained only as negative reachability evidence.  The
initial no-flag SM100/FP8 launch resolved DSA decode to the TRT-LLM backend,
whose raw 576-byte KV-cache ABI is incompatible with `flashmla_kv`'s scaled
656-byte row.  The goal explicitly targets `flashmla_kv`, so none of the
latencies or profiler results in this directory are used as a target baseline
or optimization result.

The valid target evidence starts in `../dsa-flashmla-kv-stock/` and pins both
`--dsa-prefill-backend flashmla_sparse` and
`--dsa-decode-backend flashmla_kv`.
