# Humanize source review

## Scope and call flow

This review covers the isolated SGLang namespace hook at commit `5db482acd`,
the FlashMLA experiment commit `beeba02f`, the production-ABI workload, and the
candidate adapter.  It was checked against the full SGLang maintainer-review
corpus available through June 2026, with particular attention to repeated
requests for exact-bucket evidence, graph safety, no hidden allocations, static
resource assertions, and reproducible launch commands.

```mermaid
flowchart LR
  B[DeepseekSparseAttnBackend._forward_flashmla_kv] --> O{operator namespace}
  O -->|stock| S[sgl_kernel::fwd_kvcache_mla]
  O -->|isolated candidate| C[sgl_kernel_goal02::fwd_kvcache_mla]
  S --> M[split-KV main kernel]
  C --> M2[group-major raw-NoPE split-KV main]
  M --> K[combine kernel]
  M2 --> K
  P[one elected producer thread] --> G[gather4 rows g,g+16,g+32,g+48]
  G --> R[2064-byte group slabs]
  R --> D[matching dequant row and scale mapping]
  D --> M2
```

## Findings

| Severity | Finding | Disposition |
|---|---|---|
| Blocking | The V32 group stride is 2,064 bytes, but SM100 `UTMALDG.2D.GATHER4` requires its shared-memory destination to be 128-byte aligned.  Only groups 0 and 8 remain aligned. | GPU validation faults before producing an output; reject the candidate and retain stock. |
| Medium | V32 coordinate assembly changes 16 vector shared loads into 64 scalar loads in one elected producer thread.  The extra instructions may erase the bank-conflict benefit. | Correctness failed before candidate timing or NCU, so this overhead was not measured and the binary was rejected. |
| Medium | Dynamic shared memory rises by 512 bytes and remains close to the architectural limit. | Both MODEL1 and V32 compiled through the existing `sizeof(SharedMemoryPlan) < 227 KiB` assertion; correctness failed before candidate NCU, so launch behavior and spills were not measured and the binary was rejected. |
| Low | The Python candidate mirrors a pinned private backend method rather than changing installed dispatch. | Manifest pins SGLang/FlashMLA/CUTLASS and artifact hashes.  Stock remains the active production path unless every gate passes. |
| Low | CUDA graph capture includes the same zero-column `torch.empty` performed by the production backend method. | Fresh-input capture/replay and three paired graph series are required; hidden preallocation is not claimed. |

## Correctness reasoning

- V32 logical row `r = local_row * 16 + group` is unchanged for scales, masks,
  dequantized storage, and output.  Only the raw FP8 staging address changes.
- Producer and consumer share compile-time group/row strides, and the CPU mapping
  simulation covered the logical payload.  That was insufficient: the source
  asserted only 16-byte destination alignment, while the multidimensional bulk
  tensor copy used by gather4 requires 128-byte shared-address alignment.
- The TMA barrier still expects exactly `64 * 512` transferred bytes; padding is
  address space, not a transfer.
- MODEL1 retains the old row-major producer and old effective consumer offsets.
- An exhaustive CPU mapping simulation visited every V32 payload byte exactly
  once and reproduced every MODEL1 offset.

## GPU gate outcome

The first M16 strict validation in immutable run `runs/source1` failed before
timing.  CUDA memcheck localized the fault to thread 160 (the raw-KV producer)
in the modified main kernel at `+0xa420`, an `UTMALDG.2D.GATHER4` instruction.
The cubin places the first two unrolled destinations at shared offsets
`0x24000` and `0x24810`; their difference is the new `0x810`/2,064-byte stride,
so the first transfer is aligned and the second is not.  The later
`combine.cu:197` message was only the next CUDA API surfacing the sticky async
fault.

A zero-padding 2,048-byte stride would restore alignment but eliminate the bank
rotation while retaining the extra scalar coordinate work.  Padding each group
to the next 128-byte boundary would add 3,584 bytes relative to this candidate,
which cannot fit: the compiled plan already consumes 232,144 bytes, only 304
bytes below the existing 227-KiB source cap.  Therefore no corrective variant
has a credible benefit hypothesis, and the experiment is rejected at the
correctness gate.  Paired timing, graph replay, candidate NCU/NSYS, containing
region, and end-to-end tests were intentionally not run.

The portable negative result remains at FlashMLA commit `beeba02f`; the rollback
point is its parent `05e2664`.  No production namespace or dispatch was changed.
