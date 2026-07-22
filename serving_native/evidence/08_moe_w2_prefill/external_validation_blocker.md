# External production-validation blocker

The host exposes four B200 GPUs only. Production acceptance is TP8/DP8/EP8 and
must not be weakened or relabeled. In addition, the GLM-5.2 checkpoint and the
exact production launch/configuration are not available locally. A pinned stock
DeepEP overlay was materialized without modifying the venv and closes only the
permitted EP4 diagnostic dependency.

Consequently the following gates cannot be completed on this host:

- live EP8 routing/ABI capture from the checkpoint;
- eight-rank normal DeepEP dispatch and combine baselines;
- the eight-rank dispatch -> W13 -> SwiGLU+quant -> W2 -> combine region;
- full eight-rank SGLang prefill latency/throughput acceptance;
- any TP8 graph/TBO/overlap promotion test;
- proving that `ep_scatter` can retain/pass PSUM endpoints in the real region
  without adapter, allocation, copy, or synchronization tax.

The permitted EP4 lane passed three dispatch and three combine identity
diagnostics in synchronous eager mode. It is reported only as EP4, used local
tokens 8192 and the default 20-communication-SM configuration, and did not run
W13, SwiGLU+quant, W2, PSUM, overlap, or the full region. The single-GPU W2
campaign validates the contiguous callable and packed ABI on a provisional
one-rank replay, but it cannot satisfy the containing-region or end-to-end
gates.

Multiple locked attempts on 2026-07-22 returned exit 75 while scheduled or
external CUDA work was active; CPU-only work continued and the serialized lane
was retried. The full component/profile campaign later acquired the lock. Its
initial EP4 step failed on a diagnostic event-handling assertion before
measurement; that immutable failure is preserved. After the fail-closed
synchronous/asynchronous event fix, a separate clean locked retry passed EP4,
selftest, and verifier.

No conforming EP8 launch can be produced on four physical GPUs. Therefore the
only honest final disposition is no replacement with an external production
validation blocker. Stock SGLang remains active for every bucket and topology;
the eight-rank gate is unchanged.
