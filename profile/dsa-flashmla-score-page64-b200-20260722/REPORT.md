# DSA decode score-path experiment (B200)

## Decision

No replacement. The source-specialized direct-coordinate V32/page-64 experiment is correct, but slower in both production ABI buckets; stock fallback remains active.

## Reachability and change

`DeepseekSparseAttnBackend._forward_flashmla_kv` reaches `sgl_kernel.flash_mla.flash_mla_with_kvcache` and `torch.ops.sgl_kernel.fwd_kvcache_mla`, selecting `csrc/sm100/decode/head64/instantiations/v32.cu` and the split-KV plus combine kernels. The experiment is FlashMLA base `05e26647fe840b8baedae486c2d86d5ce4efeb7c`, commit `5fa2b1f63aa74a72f2db0e3797ee0ffa867d38cd`: for the original V32 cache ABI (`[pages,64,1,656]`, physical token indices), it removes block/row reconstruction and uses direct TMA coordinates and `index*656` scale offsets. Generic and invalid-index paths remain unchanged.

The guarded candidate uses namespace `sgl_kernel_goal04_page64`, exact shape/stride/dtype predicates, and `RTLD_LOCAL` loading after stock FlashMLA. Unsupported inputs fall back to the reference.

## Correctness and graph evidence

`candidate_validation_m16.json` and `_m32.json` pass base-vs-stock, interspersed `-1` sparse indices (128 invalid slots/request), non-default stream, unsupported-scale fallback, and output mutation checks. Graph replay and mutation checks pass for all six paired runs; output is BF16 `[M,1,64,512]`.

## Paired production-ABI timings

All rows are interleaved reference/candidate measurements in one wrapper invocation on physical GPU 2 (UUID `GPU-df8b1d78-b06c-39a2-54f0-66b9fabf3a99`). Values are median CUDA-event milliseconds; speedup is reference/candidate.

| bucket | run 1 ref/cand | run 2 ref/cand | run 3 ref/cand | result |
|---|---:|---:|---:|---|
| M16 | 0.044848 / 0.047024 (0.9512x) | 0.044064 / 0.046048 (0.9551x) | 0.043792 / 0.045552 (0.9491x) | lose |
| M32 | 0.055712 / 0.057808 (0.9644x) | 0.048608 / 0.051232 (0.9561x) | 0.048176 / 0.050336 (0.9561x) | lose |

The candidate therefore fails the shared production-win definition (no bucket wins, and both regress). No SGLang dispatch change was made.

## Profiler evidence

Candidate NCU reports are retained under `attempts/page64-002/reports/` and parsed with the NCU report helper. Main V32 remains 168 registers and 232,656 B dynamic shared memory; M16 duration is 22,656 ns and M32 30,528 ns. Candidate-only source/full reports show low eligible-warps and long-scoreboard/barrier stalls (M16 long-scoreboard ratio 5.39, barrier 3.69; M32 4.52 and 2.11). The stock reports are in the separate stock campaign; because they were collected on a different wrapped GPU, this report makes no direct profiler delta claim.

## Attempt ledger and validation boundary

`page64-001` was stopped before measurements after audit found the candidate-path and loader-isolation issues; it is retained as invalid. `page64-002` is the valid paired campaign. Full eight-rank production acceptance could not be run on this four-GPU host; this is an external validation blocker, not a relaxed gate. Stock behavior is intentionally left active.

