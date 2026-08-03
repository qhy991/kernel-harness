# router_topk_atomic_v2

This variant keeps the exact production add+RMSNorm and fuses only the M=1
router projection and top-k consumer. Each 256-thread expert CTA uses its first
128 threads for the exact dsv3 dot-product tree, publishes one logit, and
increments a persistent completion counter after `__threadfence()`. The last CTA
uses all 256 threads for top-k and a Triton-like approximate sigmoid, avoiding a
cooperative grid barrier. All other M values call the exact reference tail.

The persistent counter is suitable for the harness's serialized graph replays,
but concurrent production streams need per-stream/per-graph state before this
mechanism could be promoted.
