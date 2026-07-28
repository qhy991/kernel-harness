# Goal 27 canonical exact-apply V2 bundle

This is the accepted local task-27 bundle. It contains only the canonical
`fp8_linear_apply` M16/M32 workloads in eager and independent CUDA Graph
modes. All four runs, all three 50-pair alternating series per run, graph
captures, eager profiler captures, the runtime identity audit, and the full
unskipped harness verifier ran in one scheduler lease on physical B200
`GPU-30b619de-87f2-1862-0d07-a595da8fe417`.

Measured source:

- Kernel-Harness: `3fddde85b5eedb3c575ed46fb9e528456dad46a0`
- SGLang: `150469614f69829c91b3493efcf51a6e12f54e8b`
- frozen V2 ancestor: `c1c48c3d1e826c243727ed45d52ef8dbfeb3f701`

Every JSON is valid under the unchanged inherited
`serving_native/audit_result.py`. Both graph runs also clear its generic 1.03
performance threshold. The eager runs are valid but do not clear 1.03 in
every series; they clear task 27's explicit non-regression floor of 1.00.
Accordingly, `summary.json` records `strict_v2_1_03_every_run=false`,
production remains default-off, and the disposition is
`external-acceptance-candidate`, not `production-win`.

The source cache directory was verified absent before the invocation. The
raw result JSONs and concise audit logs here are byte-for-byte copies from:

`/home/qinhaiyan/glm52-v2-goal-runs/cache/27-attn_o_decode_direct_nk/evidence/gpu-bundle-20260728-v6`

The earlier cache v4 failed one M32 eager series at 0.9940x. A later v5
directory was rejected because it already contained stale files. Neither is
promotion evidence.
