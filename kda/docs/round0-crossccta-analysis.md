# Round 0 self-analysis — cross-CTA semaphore reduction correctness (task3, `analyze`)

> Codex `analyze` route is blocked in this environment (bwrap sandbox stall,
> BL-20260715-codex-review-bwrap-stall). This is Claude's self-analysis substitute;
> the empirical gate (`evaluate.py --repeat 5`, determinism across repeats) is the
> authority per the round contract.

## The construct under review

`fused_splitk_reduce_kernel` (single launch, `grid=(SPLIT_K,)`):

```
store partial[sid] = acc.to(fp16)                       # this CTA's slab result
arrived = atomic_add(lock, 1, sem="acq_rel", scope="gpu")
if arrived == SPLIT_K - 1:                               # last arriver elects itself
    for s in static_range(SPLIT_K):                     # FIXED index order
        out_acc += load(partial[s])                     # fp32 accumulate
    store out = out_acc.to(bf16)
```

`lock` is a fresh `torch.zeros(1, int32)` per `run()` call (no global state).

## Why it is correct and deterministic

1. **One atomic per CTA.** A scalar-pointer `tl.atomic_add` issues exactly one RMW per
   program instance (CTA), returning the old value as a uniform scalar. So exactly
   `SPLIT_K` increments happen, the return values `0..SPLIT_K-1` are handed out in some
   finish order, and exactly one CTA observes `SPLIT_K-1`. The branch is uniform (scalar
   condition) — no intra-CTA divergence hazard.

2. **Release on the producer side.** `sem="acq_rel"` makes each CTA's increment a
   *release* with respect to its own prior `partial[sid]` store, at `.gpu` (device-wide)
   scope. The fp16 partial store is therefore ordered-before, and made visible-before,
   the counter increment is observed by any other CTA.

3. **Acquire + release-sequence on the consumer side.** The electing CTA's increment is
   an *acquire*. Because every increment is an RMW on the **same** location with
   acq_rel, all increments form a single *release sequence*. Under the PTX / C++11
   memory model, an acquire that reads any value in a release sequence
   *synchronizes-with the head release of every element in that sequence*. Hence the
   electing CTA synchronizes-with all `SPLIT_K-1` sibling releases → every sibling
   partial store is visible before the reduction loads it. Its own partial is visible by
   program order.

4. **Determinism is independent of the semaphore.** The summation runs
   `for s in static_range(SPLIT_K)` in **fixed index order** with FP32 accumulation. The
   semaphore only elects *which* CTA reduces, never the *order* of the sum. So the result
   is bitwise identical regardless of finish order — this is NOT an order-dependent
   atomic-add of the result (which AC-1 forbids).

## Residual risk and how it is discharged

The one assumption is that Triton 3.6 lowers `sem="acq_rel", scope="gpu"` to a genuine
`.acq_rel.gpu` atom on sm_100 and that the hardware honours the release-sequence
guarantee. This is discharged **empirically**: the gate passed 5/5 repeats on both M=16
and M=32 with `cosine_distance ~5e-7` and identical `max_rel_err` across repeats. A
broken fence would surface as intermittent mismatch / matched-ratio variance; none was
observed. Determinism holds.

## Verdict

The fused single-launch design is **correct and deterministic**. The open question is
purely *performance*: at `split_k=16, num_warps=4` it is break-even with the two-launch
leader (min_speedup_conservative 1.110 vs 1.132 at M=32), because the "single launch"
still pays a separate `torch.zeros(1)` memset launch plus a serialized last-CTA epilogue.
The num_warps / split_k sweep (task6) and memset elimination are the performance levers.
