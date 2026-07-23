# Reachability and frozen contract

## Source path

Current SGLang's low-latency DeepEP dispatcher computes:

```text
expected_m = (local_M * EP_world * topk + num_experts) // num_experts
```

in `python/sglang/srt/layers/moe/token_dispatcher/deepep.py`. Therefore
`local_M=16/32`, `EP=8`, `topk=8`, and `experts=256` reach `expected_m=5/9`.
The plan's fixed `expected_m=4/8` workloads remain unchanged, while separately
named `*_current_source_m5/m9` workloads cover the reachable current-source
calls.

The fused W13 call is in
`python/sglang/srt/layers/moe/moe_runner/deep_gemm.py`: DeepEP returns the
expert-major activation and packed scale, W13 calls
`grouped_gemm_nt_f8f8bf16_masked`, and its output feeds
`_varlen_deep_gemm_silu_mul_quant` and then the masked W2 GEMM. The integration
boundary is the existing grouped-GEMM wrapper, not either old independent
N2048 projection.

## Captured packed-FP8 ABI

The locked runtime captures are `raw/runtime_m16.json` and
`raw/runtime_m32.json`. Both resolve stock `sgl-deep-gemm==0.1.4` and the
isolated SGLang worktree. Their common ABI is:

- activation FP8: `[32, 1024, 6144]`, contiguous E4M3;
- activation scale: `[32, 1024, 12]`, packed `int32` UE8M0, stride
  `[12288, 1, 1024]`;
- W13 weight: `[32, 4096, 6144]`, contiguous E4M3;
- weight scale: `[32, 4096, 12]`, packed `int32` UE8M0, stride
  `[49152, 1, 4096]`;
- output: `[32, 1024, 4096]` BF16;
- recipes: `None/None`; SM count: 148; PDL: false; one unchanged current
  stream.

The deterministic masks sum to 128/256 assignments and have maxima 9/14 for
M16/M32. Stock selects block-M 128. The source change selects block-M 32 for
all four `expected_m=4/5/8/9` values.

## Deployment qualification

The host exposes four B200 GPUs, so only EP4 diagnostics are runnable here.
Those workloads are explicitly named `ep4_*`, use E64/slab512 and
`expected_m=3/5`, and are never EP8 evidence.

The only local GLM-5.2 checkpoint cache contains `config.json` and
`generation_config.json` (no weight shards). Its ModelOpt configuration says
`quant_algo=NVFP4`, which is an auxiliary recipe-bearing ABI, not permission to
rename the plan's packed-FP8 lane. Consequently no full SGLang server or
eight-rank production E2E run can be launched on this host.
