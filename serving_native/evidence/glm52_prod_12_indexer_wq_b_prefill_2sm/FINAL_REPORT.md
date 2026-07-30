# GLM-5.2 Task 12 final report

## Disposition

**`no-replacement`**

The exact current-source DeepGEMM dynamic, fixed-N/K, and fixed-M/N/K paths all
lose the mandatory paired leaf gate. Three genuine CUTLASS 4.2.1 two-SM
packed-scale kernels are correct and have the required PTX/SASS/runtime
topology, but are substantially slower. No candidate qualifies for a
containing-region promotion or for the plan's one extra refinement.

SGLang remains source-identical to
`c7565dba14221c900df749af18a74052aee91158`. There is no production dispatch,
default-off feature, or candidate import; stock remains selected everywhere.

## Reachability and production route

The canonical FP8 configuration is pinned to
`zai-org/GLM-5.2-FP8@ba978f7d347eaf65d22f1a86833408afdb953541`
with config SHA-256
`22e49334abf8562fecf70ca3292ba3f5b33f5602fb2bf10b52dd64a66cfe65ff`.
CPU-only construction at the exact prefix
`model.layers.3.self_attn.indexer.wq_b` selects `Fp8LinearMethod` and creates
FP8 E4M3 weight `[4096,2048]`; the prefix is not ignored by the checkpoint's
block-FP8 policy.

The reached route is:

```text
C4Indexer.compute_q
  -> ReplicatedLinear(model.layers.3.self_attn.indexer.wq_b)
  -> Fp8LinearMethod.apply
  -> production BF16-to-FP8 quantizer
  -> packed-int32 UE8M0 DeepGEMM
  -> caller-owned BF16 [4096,4096]
  -> view [4096,32,128]
  -> fused RoPE/Hadamard/FP8 query + FP32 head weights
  -> paged MQA score
  -> topk_transform_512_v2
```

At balanced local prefill M4096 the forward mode is EXTEND and the production
route is eager normal/current-stream. Multi-stream requires capture and M<=128
on Blackwell. DP attention disables TC piecewise capture; the current DSV4/DP
rules disable breakable capture, so the model runner installs the eager
prefill runner. Separate graphs were used only for semantic liveness and are
not promotional performance evidence.

The locally cached `nvidia/GLM-5.2-NVFP4` metadata is a different deployment:
its broad `model.layers.3.self_attn*` ignore rule creates an unquantized BF16
`indexer.wq_b`. It has no checkpoint shards and was not substituted for the
canonical FP8 route.

## Exact ABI

| Tensor | Shape | Dtype | Stride |
| --- | --- | --- | --- |
| BF16 caller input | `[4096,2048]` | BF16 | `[2048,1]` |
| activation | `[4096,2048]` | FP8 E4M3 | `[2048,1]` |
| activation scale | `[4096,4]` | packed int32 UE8M0 K128 | `[1,4096]` |
| weight | `[4096,2048]` | FP8 E4M3 | `[2048,1]` |
| weight scale | `[4096,4]` | packed int32 UE8M0 K128 | `[1,4096]` |
| output | `[4096,4096]` | BF16 | caller-owned contiguous |

Candidates use the caller stream, consume the real packed words in the leaf,
and write the existing output. There is no timed scale materialization,
transpose, allocation, workspace, helper kernel, output copy, private stream,
device-to-host dispatch, online tuning, PDL change, or SM-budget change.

## Fair paired results

Each promotional result used three independent same-process series with 50
alternating AB/BA pairs. Promotion required pooled median, order-balanced,
AB-median, and BA-median speedup >=1.03 in every series.

| Arm | Ref median (ms) | Cand median (ms) | Order-balanced series | All-estimator range | Decision |
| --- | ---: | ---: | --- | --- | --- |
| A0 exact dynamic | 0.075392 | 0.077328 | 0.978462, 0.968023, 0.973500 | 0.960073-0.982052 | reject |
| A1 `compiled_dims="nk"` | 0.066208 | 0.067440 | 0.974865, 0.947986, 0.981685 | 0.941404-0.987630 | reject |
| A1 `compiled_dims="mnk"` | 0.083296 | 0.084944 | 0.970180, 0.983683, 0.965596 | 0.947597-1.004316 | reject |
| B1 direct 128x128x128 | 0.068448 | 0.141104 | 0.478966, 0.475733, 0.479355 | 0.462356-0.492008 | reject |
| B1 direct 128x256x128 | 0.066656 | 0.085792 | 0.777330, 0.770603, 0.764358 | 0.742396-0.797435 | reject |
| B1 swap-AB 128x128x128 | 0.067984 | 0.141456 | 0.476206, 0.477500, 0.480669 | 0.465279-0.496569 | reject |

The leaf/apply/compute_q/prepare identity controls record median pairs of
0.065952/0.065456, 0.138560/0.140672, 0.193408/0.192976, and
0.423504/0.429680 ms respectively. They are explicitly forced non-winning and
serve only as timing-bias controls.

Three earlier A0 diagnostics are retained but rejected: private output,
ownership-only, and incomplete shared-source provenance produced apparent
wins at the wrong/incompletely bound boundary. The final exact wrapper binds
its shared implementation and loses. Ten retained result documents pass full
schema/hash/file audits; no retained candidate passes performance.

## Correctness and semantic controls

All six final candidates pass seven adversarial cases—42 candidate/case
combinations—with maximum absolute difference 0.0. Coverage includes random,
zero, ramp, extreme finite FP8, exponent boundaries, all sixteen K128 groups
and every packed byte, changed weights/scales, first/last output tiles,
poisoned output, immutability, output non-aliasing, and rejection of M4095.

The independent region probe passes eager and separately captured non-default
stream graphs for leaf, apply, compute_q, preparation, and score/top-k,
including poison overwrite and mutation/replay. The prepared query is byte
exact (SHA-256 `33565ce82bca9041184e662fe4bbdafab07606a61a026de460c46d47ae89c653`)
and FP32 head weights are exact (SHA-256
`7b1b7442dee5d82b32f4b95939c3b98efdfa8b016fb9496ec8dd591345e9646b`).

`topk_transform_512_v2` returns an intentionally unsorted selection. Across
replays there are 1,667,787 positional differences but zero row-wise set
differences; every row contains 512 unique in-range indices and both replay
sets match `torch.topk`. The semantic gate is therefore the exact row-wise
set, not an order the production kernel does not promise.

## Executed binary and profiler evidence

The archived CUTLASS DSO SHA-256 is
`3253ca181a01eca762e6129990a61291a59be78f36a5c7e6fecc20999d5f8e9e`.
Each retained variant launches one kernel node with cluster `[2,1,1]` and no
helper/copy node. The exact archived cubin proves:

| Variant | PTX `cta_group::2` MMA | SASS `UTCQMMA.2CTA` | Registers | Dynamic shared | `LDL`/`STL` |
| --- | ---: | ---: | ---: | ---: | ---: |
| direct128 | 4 | 4 | 79 | 222,208 B | 0/0 |
| direct256 | 8 | 8 | 190 | 204,800 B | 0/0 |
| swap-AB128 | 4 | 4 | 75 | 223,232 B | 0/0 |

PTX also has no one-CTA MMA, and the executed SASS has no `UTCQMMA.1CTA`.
TMA load/store, mbarrier, cluster launch control, two-SM TMEM/CLC, and zero
unexpected local traffic are all proved. PTX is treated as compiler intent;
the measured cubin's SASS and paired containing-callable latency decide.

NCU on the exact stock cubin reports 28.608 us, 42 registers (48 allocated),
209.708 KiB total shared memory, zero local spilling, 59.85% SM/tensor
activity, and 7.82% DRAM throughput. Fixed NK is essentially unchanged at
28.864 us and 60.33% tensor activity. CUTLASS direct256 takes 72.160 us with
190 registers (192 allocated), 23.10% tensor activity, and no spills.

Nsys projects stock leaf at 26.208 us, NK at 25.504 us, MNK at 25.216 us, and
direct256 at 59.231 us. Stock leaf is only 3.16% of the 829.918-us normal
prepare GPU path and 2.75% of the 951.486-us score/top-k region. These
single-sample ranges diagnose the mechanism; the paired 3x50 callable results
above decide promotion.

No candidate is within the plan's 3% refinement gate. The profiler identifies
high register footprint and low tensor utilization in direct256 but no exact
permitted SASS/config change predicted to close the measured gap. No extra
sweep was run, and Task-10's forbidden Triton, one-SM tiny-M, or graph
SM-budget families were not repeated.

## Environment, provenance, and limits

- Kernel-Harness base:
  `070ad056bf00fcdeaa95d71d4a0a43458894d799`
- SGLang base/final:
  `c7565dba14221c900df749af18a74052aee91158`
- GPU: NVIDIA B200, `sm_100`
- Driver: 610.43.02
- PyTorch/CUDA runtime: 2.11.0+cu130 / 13.0
- CUDA toolkit: 13.2.78
- Triton: 3.6.0
- DeepGEMM: 0.1.4
- SGLang package: 0.5.15
- Nsight Compute: 2026.1.1
- Nsight Systems: 2025.6.3
- Kernel CUTLASS headers: vendored 4.2.1 (the separately installed DSL
  package reports 4.5.2)

All CUDA commands ran through
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh`; every paired series and
its profiler capture stayed in one wrapper allocation on one physical GPU.
The four-GPU host was never relabeled TP8 and no CUDA initialization occurred
outside the scheduler wrapper. Final evidence and caches remain above the
8-GiB free-space stop threshold.

The host lacks the pinned FP8 weight shards and eight GPUs, so checkpoint-backed
TP8/DP-attention acceptance was not run. This does not leave an acceptance
candidate pending: local performance already requires `no-replacement`.

Measurements were taken in the task worktree while its new candidate/harness
files were uncommitted. Every retained result binds the exact relevant source,
package tree, DSO/cubin, and result-file hash; the full audit passes. The final
local commit freezes those same sources and evidence. `SHA256SUMS` is the
complete campaign manifest.

KernelWiki guided selection of current-source DeepGEMM specialization and a
genuine CUTLASS two-SM block-scaled/TMA/TMEM/CLC route. The CUDA PTX/SASS
workflow required exact measured-cubin disassembly, ptxas resources, explicit
experiment cards, and paired containing-callable latency before promotion.
