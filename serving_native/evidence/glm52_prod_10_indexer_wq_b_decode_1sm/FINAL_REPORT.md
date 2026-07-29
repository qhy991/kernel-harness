# GLM-5.2 Task 10 final report

## Disposition

**`no-replacement`**

The mandatory CUTLASS 4.2.1 transpose-equivalent swap-AB route produced a
genuine one-SM B200 kernel for each fixed bucket. Both kernels win the eager
leaf boundary, but both decisively lose the independently captured CUDA-Graph
leaf boundary. M16 additionally changes the immediate fused consumer's FP8
bytes and downstream scores. M32 is bitwise exact through score, but the
required ordered sparse top-k stability gate is false and its graph
performance still vetoes promotion.

No SGLang source or production dispatch was changed. Stock remains selected
for every target and non-target mode, and production default is off because
there is no Task-10 integration at all.

## Scope and immutable route

The current SGLang checkout at
`0a723222cf653758dcf5ad677453b226f1981444` reaches:

```text
DeepSeekV4 / GLM-5.2 MQALayer
  -> C4Indexer
  -> C4Indexer.compute_q
  -> ReplicatedLinear(model.layers.3.self_attn.indexer.wq_b)
  -> Fp8LinearMethod.apply
  -> production BF16-to-FP8 quantizer
  -> packed-int32 UE8M0 DeepGEMM
  -> caller-owned BF16 [M,4096]
  -> view [M,32,128]
  -> fused_q_indexer_rope_hadamard_quant
  -> FP8 query plus FP32 scaled head weights
  -> deep_gemm.fp8_paged_mqa_logits
  -> topk_transform_512_v2
```

The prefix maps to GLM-5.2 op context `index_q_upproj`. Attention
`q_b_proj`, indexer `wk` (`index_k_proj`), and `weights_proj`
(`index_weights_proj`) are independently identified and never substituted.
The archived GLM-5.2 candidate registry is disabled and unreached.

The eager control covers `_forward_prepare_normal`. Under the frozen
production capture conditions, multi-stream is enabled for both M16 and M32:
`weights_proj` remains on `stream_weights`; WQ-B and fused query preparation
remain on `stream_q`; the `q_lora_ready` and `weights_ready` dependencies and
the current-stream wait are preserved. Independently captured raw graph
records prove that only the WQ-B GEMM node changes in candidate arms.

The local checkpoint inventory contains configuration metadata for
`nvidia/GLM-5.2-NVFP4` but no weight shards, so the exact region is a
deterministic production-ABI reconstruction rather than checkpoint-backed
acceptance. The host exposes four B200s, not the required eight-GPU
TP8/DP8/EP8 lane.

## Environment and source identity

- Kernel-Harness base:
  `a648060c502f2ebcdb2126af7ed6f33e49a46cc3`
- SGLang base:
  `0a723222cf653758dcf5ad677453b226f1981444`
- GPU: four NVIDIA B200, compute capability 10.0
- Driver: 610.43.02
- CUDA toolkit: 13.2.78
- PyTorch: 2.11.0+cu130
- Triton: 3.6.0
- Nsight Compute: 2026.1.1
- Nsight Systems: 2025.6.3
- CUTLASS 4.2.1:
  `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`
- Final free root capacity remained above the 8-GiB stop threshold.

All CUDA work ran through
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh` with Task-10-only
DeepGEMM, CUTLASS, Triton, Torch-extension, CUDA, and XDG caches.

The isolated CUTLASS source clone alone received the packed-UE8M0 collective
patch. SGLang's vendored CUTLASS and the installed DeepGEMM package were not
modified.

## Exact packed ABI

Both stock and candidate use:

| Tensor | Shape | Dtype | Stride/layout |
| --- | --- | --- | --- |
| caller input | `[M,2048]` | BF16 | contiguous `[2048,1]` |
| activation | `[M,2048]` | FP8 E4M3 | contiguous `[2048,1]` |
| activation scale | `[M,4]` | int32 packed UE8M0 | `[1,M]` |
| weight | `[4096,2048]` | FP8 E4M3 | contiguous `[2048,1]` |
| weight scale | `[4096,4]` | int32 packed UE8M0 | `[1,4096]` |
| output | `[M,4096]` | BF16 | caller-owned contiguous storage |

Each packed word supplies four K128 exponent bytes. The candidate reads the
real words at their production strides inside the main kernel; there is no
scale adapter, FP32-scale materialization, transpose, workspace, helper
kernel, memcpy, or output-layout copy.

## Stock denominator

M16 and M32 select the same DeepGEMM cache entry and cubin:

- JIT CUDA SHA256:
  `403cbf21bbeec1a29208f5b1b6b535d54d960a297f320fab546ccba66058ef32`
- cubin SHA256:
  `cfa7cbcb5d86daade56c188736b420a9010334d6dc41d6594b40b5e42f68bdb4`
- launch: grid `[148,1,1]`, block `[256,1,1]`, dynamic shared memory
  230188 bytes
- final binary resources: 37 registers, 1024 bytes static shared memory,
  zero stack and local memory
- topology: 90 `UTCQMMA.2CTA` instructions, no one-CTA form; source selects
  the two-SM multicast path

Two independent processes produced identical stock leaf hashes for each
bucket. Within-process eager and graph replays are exact. The M16/M32 stock
identity controls for all four estimator lanes are retained.

The current default top-k v2 implementation permutes equal-score members in
its returned order even between stock replays; the sorted 512-index set is
stable. This is recorded as stock behavior, not repaired or weakened into a
candidate acceptance exception.

## Bounded CUTLASS portfolio

Only the four required feasibility points were attempted:

| Bucket | Tile | Result | Reason |
| --- | --- | --- | --- |
| M16 | `128x16x128` | feasible | selected B1 kernel |
| M16 | `256x16x128` | infeasible | CUTLASS `Invalid TileShape_M`; one-CTA UMMA supports M64/M128 |
| M32 | `128x32x128` | feasible | selected B1 kernel |
| M32 | `256x32x128` | infeasible | same legal-atom constraint |

The selected formulation is `D^T = W[4096,2048] @ X[M,2048]^T`, so
CUTLASS logical problems are `[4096,16,2048]` and `[4096,32,2048]`.
Column-major D aliases the existing caller BF16 `[M,4096]` allocation.

Final binary and independently captured runtime evidence prove genuine one-SM
execution for both variants:

| Property | M16 | M32 |
| --- | ---: | ---: |
| module SHA256 | `c853dd16622e8c8cd408dfd4ccb43ad94d3e4bffecde87769f61585dc752e9af` | `c9071b68eda2de5a4ffeac59e7039f236ad66badda6fc868ea01f1252fc103cb` |
| grid / block | `[1,32,1]` / `[384,1,1]` | `[1,32,1]` / `[384,1,1]` |
| cluster | `1x1x1` | `1x1x1` |
| mainloop stages | 11 | 10 |
| dynamic shared | 218112 B | 223232 B |
| registers | 168 | 168 |
| max active CTA/SM | 1 | 1 |
| PTX `tcgen05.mma.cta_group::1` | 4 | 4 |
| PTX `cta_group::2` | 0 | 0 |
| SASS one-CTA `UTCQMMA` | 4 | 4 |
| SASS `UTCQMMA.2CTA` | 0 | 0 |
| stack / local / workspace | 0 / 0 / 0 | 0 / 0 / 0 |
| captured leaf nodes | 1 | 1 |

CUDA 13.2 prints the one-CTA instruction as plain `UTCQMMA` rather than an
explicit `.1CTA` suffix; the audit requires that encoding plus the absence of
`.2CTA`. PTX, TMEM allocation/deallocation, TMA loads/stores, launch metadata,
resource usage, and the reached module hash all agree.

## Correctness and fail-closed behavior

The final candidate source SHA256 is
`4e9adfcc609d45bdbdccd326d72a3045d5fcd53683ec6d96eae6473f74fa96c0`.

Both selected kernels pass the fixed leaf tolerance, high-precision
diagnostics, zero/ramp/extreme/saturation/exponent-boundary cases, all packed
byte positions and K128 groups, independent operand/scale mutations, first
and last tiles, poisoned-output overwrite, input immutability, pointer
stability, non-default streams, and graph replay checks.

The strict containing-region result is:

| Boundary | M16 | M32 |
| --- | --- | --- |
| BF16 leaf | 4/65536 differ; max abs 0.25 | bitwise exact |
| prepared query FP8 | 8/65536 differ; max abs 16 | bitwise exact |
| FP32 head scales | 4/512 differ; max abs `9.82079654932022e-7` | bitwise exact |
| score | 3371/32768 differ; max abs 0.435546875 | bitwise exact |
| score NaN/Inf behavior | unchanged and finite | unchanged and finite |
| ordered top-k exact/stable | fail | fail |
| sorted selected set | exact | exact |
| graph non-target nodes | exact after one GEMM substitution | exact after one GEMM substitution |

M16 is rejected at the immediate-consumer gate regardless of its leaf
tolerance. M32 does not change the selected set, but the plan requires exact
ordered sparse indices and stability; it therefore cannot be promoted on a
weaker set-equivalence interpretation. Its graph performance failure is an
independent terminal veto.

The first fail-closed audit found a missing exact block-recipe guard and is
retained. After the guard fix, the final M16 and M32 audits pass: every
unsupported explicitly selected case aborts before the extension, the exact
target launches once, fallback is undeclared, and no stock call follows a
candidate failure.

## Fair performance

The authoritative files contain three independent same-process series per
lane, 50 alternating pairs per series, AB/BA ordering with alternating start
order, every raw ordered sample, separate stock and candidate captures, and
all four independently recomputed estimators. Every estimator must be at
least 1.03 in every series.

| Bucket / mode | stock median | candidate median | estimator range over all series | Gate |
| --- | ---: | ---: | ---: | --- |
| M16 eager | 0.050496 ms | 0.036912 ms | 1.3147–1.4518 | pass |
| M16 graph | 0.012128 ms | 0.013920 ms | 0.8454–0.9266 | **fail** |
| M32 eager | 0.050464 ms | 0.036816 ms | 1.3174–1.4742 | pass |
| M32 graph | 0.011744 ms | 0.013536 ms | 0.8492–0.8817 | **fail** |

Nsight Systems was then used for the concrete question of device execution
versus Python submission. Its graph traces report selected-kernel medians:

| Bucket | stock DeepGEMM | one-SM CUTLASS |
| --- | ---: | ---: |
| M16 | 6.752 µs | 8.656 µs |
| M32 | 6.912 µs | 8.128 µs |

Thus the graph loss is present in device kernel duration. The raw
`.nsys-rep` files and CSV summaries are retained; the uninstrumented 3x50
series remain the promotion evidence.

## Eligibility decisions

- B2 native scale-factor was not eligible. M16 is consumer-incorrect and M32
  lacks a fully correct/stable graph result. The retained trace also does not
  identify software scale application as the primary isolated limiter.
- B3 refinements were not eligible. No correct B1/B2 result is within the 3%
  stock gate, and the systems trace names a longer kernel duration rather
  than a specific allowed tractable mechanism.
- NCU was therefore not invoked: there was no eligible concrete
  microarchitectural question whose answer could rescue the mandatory gates.
- The historical incorrect Triton family and conclusively regressing
  DeepGEMM SM-budget variants were audited and not rerun.

## Validation and terminal state

The GPU-aware verifier passed:

- Python compilation
- all 24 GLM-5.2 structural task selftests
- 40 serving-native workload selftests
- 29 serving-native contract unit tests
- knowledge lint/index/distill checks
- all 24 generated task projections
- diff checks

Its only advisory is the pre-existing absent `runs/index.jsonl` pointer;
there are no historical results in this worktree to audit.

The full checkpoint-backed TP8/DP8/EP8 server lane is unavailable and is not
relabeled from synthetic or TP4 data. It is also unnecessary to decide this
candidate: required local gates already fail. Exact future commands and the
mandatory candidate-arm refusal are in `EXTERNAL_ACCEPTANCE.md`.

Final state:

- production integration: absent
- production default: off
- SGLang behavior: stock
- M16: no replacement
- M32: no replacement
- external acceptance candidate: no
- terminal disposition: **`no-replacement`**

## Evidence index

- Environment, repository, source, cache, and required-document manifests:
  `a0_contract_20260729a/`
- Stock reachability, current binary, graph nodes, and reproducibility:
  `a0_stock_20260729a/`
- Stock normal/multi-stream apply/compute/score/top-k reconstruction:
  `a0_region_stock_v2.json`
- Four-tile build portfolio:
  `b1_cutlass/compile_feasibility/portfolio.json`
- Final candidate probes and adversarial correctness:
  `b1_cutlass/*probe_v2.json` and `*adversarial_v2.json`
- Final strict consumer/graph checks:
  `b1_cutlass/*production_region_v4.json`
- Final fail-closed checks:
  `b1_cutlass/*fail_closed_v2.json`
- Raw 3x50 fair results and recomputed estimators:
  `b1_cutlass/*leaf_*_v2.json` and
  `b1_cutlass/four_estimator_audit_v2.json`
- Final binary PTX/SASS/nvdisasm/resources and runtime topology:
  `b1_cutlass/topology/` and `b1_cutlass/topology_audit_v3.json`
- Nsight Systems diagnostic:
  `b1_cutlass/nsys_graph/`
- Machine-readable terminal state and attempt history:
  `terminal_disposition.json` and `attempt_ledger.json`
- Production stock policy and future immutable external lane:
  `FALLBACK_POLICY.md` and `EXTERNAL_ACCEPTANCE.md`
