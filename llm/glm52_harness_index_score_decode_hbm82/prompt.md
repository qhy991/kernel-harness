# KDA-Pilot-Exp: GLM-5.2 index_score_decode — HBM >=82%

Run a fresh KDA-Pilot + Humanize RLCR campaign on one idle NVIDIA B200 using
the frozen Kernel-Harness `glm52/index_score_decode` contract and API billing.

## Target

- Math: `logits[M,65536] = sum_h weights[M,h] * dot(q[M,h,128], k[65536,128])`,
  heads=32.
- Frozen backend/oracle: `deep_gemm.fp8_paged_mqa_logits(...,
  clean_logits=False)`.
- Paged FP8 KV bytes (`M×S×132B`) dominate; AI≈60.21, strongly memory-bound.
- Target: **HBM utilization >=82% on both M=16 and M=32**; equality passes.
- Stretch: >=85%; denominator 8.0 TB/s.

| M | bytes_hbm | inclusive 82% latency limit | 85% stretch |
|---:|---:|---:|---:|
| 16 | 142,673,920 | `<=21.749073171 us` | `<=20.981458824 us` |
| 32 | 285,347,840 | `<=43.498146341 us` | `<=41.963211765 us` |

## Starting evidence

- User prior: about 73% HBM, already close to roofline.
- Local idle B200 GPU 3 run (2026-07-19, Harness `7d79e5e`) measured:
  M16 32.840 us / 54.31%, M32 58.104 us / 61.39%, calc_diff 0.
- Because the two observations differ, reproduce three clean idle baselines
  before selecting the required speedup.
- Seed SHA-256:
  `a1969f1148fb273886026f990366583ea50304db373d4089f04870feb86b6995`.

## Required strategy

Apply `BL-20260719-single-kernel-span-floor`,
`BL-20260718-latency-util-equivalence`, and
`BL-20260718-fused-repack-single-launch`.

1. Reproduce baseline and directly translate 82% into the inclusive latency
   limits above.
2. NCU profile stock `fp8_paged_mqa_logits`: requested/actual DRAM bytes,
   TMA/coalescing for 132B paged rows, L2 hit/compression, address/page-table
   overhead, scheduler waves, split-KV/chunks, tensor-core and epilogue.
3. Source-level optimization is a first-class option:
   - Preferred: isolated `/home/qinhaiyan/DeepGEMM-GLM52` fork loaded as
     `deep_gemm_experimental`, modifying paged MQA scheduler/kernel source
     (SM100 `sm100_mqa_logits`, paged scheduler, TMA/pipeline/epilogue).
   - Task-local CUDA/CuTe implementation with the same frozen ABI.
   - Never overwrite Harness stock `deep_gemm`; reference stays frozen.
4. Explore one mechanism per attempt: 132B row load/coalescing, page/address
   arithmetic, split_kv/splits_per_chunk, persistent scheduling, SM/wave count,
   output writeback. Rebuild commit-partitioned overlay/cache for fork attempts.
5. Do not add multi-kernel wrappers to an already single-kernel memory path
   unless fused; CUPTI device span includes gaps.

## Hard rules

- Never edit shared Harness or alter shapes, bytes, peaks, oracle, schedule
  semantics, `clean_logits=False`, timing or tolerance.
- `weights` already contain q_scale and softmax scale; do not apply again.
- Stateless per call; no KV/logit cache, input mutation, precomputed output,
  timer manipulation or fallback as target proof.
- TARGET MET requires three authoritative idle-GPU gates; per-shape median HBM
  must be >=82% (inclusive).
- If unreachable, preserve fastest correct candidate/fork and produce reviewed
  no-go with floors, NCU, attempt DAG and roofline accounting.

## Required artifacts

- `candidate/`, `docs/run_log.md`, `docs/results.md`, `docs/attempt_dag.md`.
- Raw NCU/nsys, source patches/fork commits/build provenance, three-gate
  confirmation and rollback.

## Humanize command

```text
/humanize:start-rlcr-loop .humanize/kernel-agent/refined-plan.md \
  --skip-quiz --claude-answer-codex --max 12 \
  --codex-model gpt-5.5:xhigh --codex-timeout 5400
```
