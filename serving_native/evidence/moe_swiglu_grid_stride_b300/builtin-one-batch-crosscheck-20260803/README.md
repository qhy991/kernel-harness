# SGLang built-in one-batch provenance cross-check

This run answers which benchmark script was used. It directly invokes:

```text
python -m sglang.benchmark.one_batch_server
```

The resolved source is
`python/sglang/benchmark/one_batch_server.py`, 49,609 bytes, SHA256
`fae46de1b87447bc637dead8618c662cf59c18b9e29b5999223ffc5beb9fd139`.
`builtin_one_batch_server_provenance.json` freezes this identity.

Both services use B300-M2 TP8/DP8/EP8, the real GLM-5.2-FP8 weights, S=32768,
global BS=128, output length 48, FP8 KV, cache-hit target 32704/32768 and server
seed 42. The official module generated random IDs with its default seed 42,
warmed the requested prefix, read service cache counters and recorded:

| arm | ITL | measured cache hit |
|---|---:|---:|
| `combined_winners` | 31.765 ms | 0.9980 |
| plus `cuda_grid_stride` | 29.233 ms | 0.9980 |

The one-row reduction is 2.531 ms (7.97%, 1.0866x), agreeing in direction and
scale with the project-local thirty-batch ShareGPT result (7.6559%).

This is intentionally a **provenance cross-check, not promotion evidence**. The
built-in one-batch runner does not supply the natural 30-batch A-B-A bracket or
full output-ID diagnostics required by this campaign. The actual service and
kernel paths are the same, but the traffic protocol is different.
