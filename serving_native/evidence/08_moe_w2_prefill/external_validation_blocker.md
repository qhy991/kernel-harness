# External production-validation blocker

The host exposes four B200 GPUs only. Production acceptance is TP8/DP8/EP8 and
must not be weakened or relabeled. In addition, the GLM-5.2 checkpoint is not
available locally and the harness venv does not contain the target DeepEP build.

Consequently the following gates cannot be completed on this host:

- live EP8 routing/ABI capture from the checkpoint;
- eight-rank normal DeepEP dispatch and combine baselines;
- the eight-rank dispatch -> W13 -> SwiGLU+quant -> W2 -> combine region;
- full eight-rank SGLang prefill latency/throughput acceptance;
- any TP8 graph/TBO/overlap promotion test.

The permitted EP4 lane will be reported only as EP4 diagnostic evidence. A
single-GPU W2 benchmark can validate the production callable and packed ABI but
cannot satisfy the containing-region or end-to-end gates.

First locked GPU attempt on 2026-07-22 returned exit 75 because all four GPU
locks were not simultaneously free. CPU-only implementation continued, as
required. Later retries also returned 75 while scheduled or external CUDA work
was active. A subsequent locked single-GPU environment check and identity smoke
did run successfully, but the lock was acquired by another four-rank request
before the PSUM smoke. Stock SGLang remains active; no replacement is enabled
by default.
