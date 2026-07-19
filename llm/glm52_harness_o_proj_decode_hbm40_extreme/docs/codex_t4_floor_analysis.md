**ROOFLINE_READ**

No: the 40% target is not realistically reachable on both shapes by shrinking only `pack+gap`.

Numeric bound:

| M | ceiling | GEMM floor | allowed `pack+gap` |
|---|---:|---:|---:|
| 16 | 31.611 us | 30.720 us | 0.891 us |
| 32 | 31.757 us | 31.184 us | 0.573 us |

Today:

| M | e2e | residual over GEMM floor | pack-only | inferred gap |
|---|---:|---:|---:|---:|
| 16 | 33.168 us | 2.448 us | 2.720 us | -0.272 us |
| 32 | 34.488 us | 3.304 us | 2.712 us | +0.592 us |

The pack writes about `0.77 MB`. Pure HBM time at 8 TB/s is only:

`0.77e6 / 8e12 = 0.096 us`

But NCU says the current kernel is not HBM-bound: DRAM is `0.10-0.12%`, memory throughput is only `7.6-9.1 GB/s`, waves/SM is `0.66`, and runtime is launch/latency/occupancy dominated. The relevant floor is therefore not `0.096 us`; it is “one nontrivial CUDA kernel duration plus the required stores.”

A realistic best-case legal pack kernel floor on B200 is approximately `0.8-1.2 us` for this kind of small, launch-dominated, sub-megabyte store kernel. With an idealized zero gap, that maybe fits M=16 only at the aggressive edge:

`30.720 + 0.8 = 31.520 us`, barely under `31.611 us`.

But it does not fit M=32:

`31.184 + 0.8 = 31.984 us`, still above `31.757 us`.

So the decisive read is: **M=16 is marginally possible with an excellent pack redesign; M=32 is a probable no-go under the fixed contract. Therefore the target is not reachable on both shapes by pack+gap shrink alone.**

**M32_RISK**

M=32 is a probable no-go.

It needs:

`pack+gap <= 0.573 us`

Today:

`pack+gap = 34.488 - 31.184 = 3.304 us`

So it must remove:

`3.304 - 0.573 = 2.731 us`

Even if the pack kernel improves from about `2.7 us` to `0.8-1.0 us`, the total is still too high unless the `+0.59 us` gap also disappears and the pack kernel lands below roughly `0.57 us`. That is below a realistic legal single-kernel floor for this required expansion+pack operation.

The single change that matters most for M=32 is eliminating the separate pack kernel as a device-kernel-span cost: either make the packed weight scale layout already available to DeepGEMM, change the DeepGEMM/API scale path, or fuse/legalize the scale handling inside the GEMM kernel. Under the stated constraint of “exact packing every timed call; no cached packed scales; no GEMM rewrite,” that change is disallowed, which is why M=32 is not a strong optimization target.

**PACK_REDESIGN**

Expected impact ranking, assuming the pack kernel remains a separate legal CUDA kernel:

1. **Collapse the `1568 x 128` grid into work-dense blocks, roughly one wave over 148 SMs.**  
   Expected save: largest, roughly `0.7-1.2 us`.  
   Current waves/SM is only `0.66`, so the kernel is paying latency and scheduling overhead without enough useful work per resident block. A denser grid that maps the `6144 x 32 int32` output cleanly should reduce scheduler overhead and improve useful work per launched block.

2. **Use 128-bit vectorized, coalesced stores for the `[6144,32] int32` output.**  
   Expected save: roughly `0.3-0.7 us`, depending on current store pattern.  
   The output is `6144 * 32 * 4 = 786,432 B`. It should be a simple streaming store problem. The measured `7.6-9.1 GB/s` is orders of magnitude below what B200 can sustain, which means the current memory instructions and mapping are not giving the hardware a clean bandwidth problem.

3. **Kill redundant per-row re-reads of the same four source floats.**  
   Expected save: roughly `0.2-0.5 us`.  
   The source scale is only `[48,128]`, but the legal output expands it to per-row `[6144,128]` before packing to `[6144,32] int32`. Re-reading the same few source values for every expanded row burns instruction and memory latency for no useful entropy. Load once per tile/group, broadcast through registers/shared memory, and write many rows.

4. **Persistent / among-launch options.**  
   Expected save: potentially `0.3-0.8 us`, but only if they remove or hide the separate launch-duration cost in the measured device-kernel span.  
   This is the only class that can attack the launch/duration floor directly. But if it changes the DeepGEMM call structure or effectively rewrites/fuses the GEMM path, it violates the current constraint.

Best realistic separate-pack outcome: current `~2.7 us` could plausibly become `~0.8-1.2 us`. Getting to `<=0.573 us` is not a credible target for a legal standalone pack kernel.

**GAP_REMOVAL**

PDL or a launch-artifact-only CUDA graph does not obviously remove the `+0.59 us` M=32 gap in this metric.

The metric is CUPTI device-kernel span:

`first-kernel.start .. last-kernel.end`

It excludes host-side launch overhead outside device kernels. CUDA Graphs can reduce host launch overhead, but that part is already excluded. PDL can reduce dependency/launch latency between kernels in some cases, but if the measured `+0.59 us` is inside device-kernel execution timing, queue ordering, tail effects, or kernel-to-kernel execution separation visible between CUPTI kernel timestamps, it is still part of the device span.

So: **a graph is a no-op for this metric unless it changes actual kernel timestamp spacing. PDL helps only if the `+0.59 us` is specifically a device-visible dependent-launch bubble between pack and GEMM. It will not remove time that is already inside either kernel’s execution.**

Given M=16 shows `-0.27 us` inferred overlap/noise and M=32 shows `+0.59 us`, the gap is not a clean host-launch artifact. Treat it as device-span risk until proven otherwise with CUPTI kernel timestamp breakdown.

**HOST_ALLOC**

A reused scratch buffer versus per-call `torch.empty` does not change this metric if the allocation is host-side and not represented as a device kernel inside the measured span.

The authoritative timing excludes host-side allocation and launch work that is not a device kernel. Therefore, replacing per-call allocation with reused scratch may improve wall-clock framework latency, but for this specific CUPTI device-kernel-span metric it is effectively a no-op unless the allocation path emits device kernels or synchronization inside the timed span.

**NO_GO_BAR**

The evidence-backed no-go condition for M=32 is:

`GEMM_floor + irreducible_legal_pack_launch_overhead > 40% ceiling`

Numerically:

`31.184 us + irreducible_pack_gap > 31.757 us`

So the required bound is:

`irreducible_pack_gap > 0.573 us`

If after redesign the best legal standalone pack path still has median `pack+gap > 0.573 us`, then M=32 is mathematically impossible under the fixed contract.

For example, if the best observed legal pack kernel is `0.80 us` and gap is zero:

`31.184 + 0.800 = 31.984 us`

That misses the ceiling by:

`31.984 - 31.757 = 0.227 us`

If the gap remains `+0.59 us`, then even a hypothetical zero-time pack would be too close/impossible:

`31.184 + 0.590 = 31.774 us`

That already exceeds the ceiling by:

`0.017 us`

So for M=32, the current `+0.59 us` gap alone is approximately the entire allowed budget.

**BOTTOM_LINE**

The GEMM is already good enough: `41.16%` HBM for M=16 and `40.73%` for M=32 in the prepacked oracle. The failure is entirely the legally required pack path.

Optimize the pack if the goal includes M=16: reducing `~2.7 us` to around `~0.9 us` could make M=16 pass. But for the fixed “both M=16 and M=32” target, this is a **probable no-go** without changing the contract: cached packed scales, DeepGEMM scale API/layout change, or GEMM-side scale handling. Under the current rules, M=32’s `0.573 us` pack+gap budget is below a realistic standalone CUDA pack floor.
