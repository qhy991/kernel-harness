# GLM-5.2 Task 29 terminal report

## Disposition

**`no-replacement`**. Production remains default off.

The selected precise CUDA fusion is byte/bit exact and clears every required
standalone leaf estimate, but the mandatory eager containing-region gate does
not clear `1.03x` in every estimate of every independent series. Per the Task
29 plan, one such failure is terminal; later series and aggregate diagnostics
cannot rescue it.

Authoritative containing-region evidence:
[`region_cuda_s8_v16_b128_cgld.json`](region_cuda_s8_v16_b128_cgld.json).

| Series | Pooled | Balanced | AB median | BA median | All >=1.03 |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 1.024882x | 1.024672x | 1.022874x | 1.026474x | **no** |
| 2 | 1.032771x | 1.033545x | 1.032369x | 1.034722x | yes |
| 3 | 1.036933x | 1.035676x | 1.033243x | 1.038115x | yes |

Correctness in that exact boundary has zero stock-W13 BF16 bit mismatches,
zero activation FP8 byte mismatches, zero packed-scale word mismatches, and
zero stock-W2 BF16 bit mismatches across 32,982 valid rows.

## Required portfolio and leaf results

All three plan-bounded Triton 3.6 kernels are preserved, correct, single
launch, endpoint-aware, gap-skipping, and direct packed-scale producers.
Every Triton series lost to the exact two-launch stock denominator:

| Variant | Grid / block / warps | Pooled range | Balanced range | Decision |
| --- | --- | ---: | ---: | --- |
| `endpoint512_w4` | `(35200,4)` / 512 / 4 | 0.737234–0.746032x | 0.734892–0.738832x | reject |
| `endpoint1024_w8` | `(35200,2)` / 1024 / 8 | 0.769958–0.779016x | 0.772702–0.778062x | reject |
| `endpoint2048_w8` | `(35200,1)` / 2048 / 8 | 0.885300–0.893594x | 0.886633–0.890276x | reject |

The bounded precise-CUDA family was therefore permitted. NCU justified
selecting `cuda_s8_v16_b128_cgld`; no open-ended sweep followed. Its formal
leaf result passes all four estimates in all three series:

| Series | Pooled | Balanced | AB median | BA median |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1.333442x | 1.337971x | 1.322748x | 1.353369x |
| 2 | 1.319310x | 1.329746x | 1.297513x | 1.362780x |
| 3 | 1.334627x | 1.342228x | 1.322703x | 1.362041x |

Each performance file retains three independent series, ten pairs per series,
alternating AB/BA execution, reversed initial order, raw samples, and
same-process source provenance. Explicit candidates never delegate to stock.

The stock-versus-stock control is intentionally near parity rather than a
promotion test. Its pooled series estimates are 0.996290x, 0.999259x, and
0.988586x; order sensitivity is exposed rather than hidden.

## Exact correctness and ABI

Each of the four retained candidates passes 15 fixed/adversarial cases:

- exact fixed E32 distribution, no-live, all-live, dominant, empty/repeated,
  uniform, skewed, and tile-boundary metadata;
- random, zero, ramp, extreme finite, near-clamp, 128-group-boundary, and
  exceptional values;
- zero FP8 byte and packed-word mismatches;
- poisoned FP8 and scale gaps preserved;
- fresh eager input/endpoint mutation;
- non-default current-stream execution;
- explicit wrong semantic/ABI settings raising;
- default-off, masked-decode, and unrelated-shape stock routing.

The exact contract is BF16 `[35200,4096]` to FP8 E4M3 `[35200,2048]` plus a
packed-int32 UE8M0 view `[35200,4]` stride `[1,35200]`, backed by physical
storage `[4,35200]`. It preserves precise `expf`, FP32 multiply, the stock
BF16 round trip before amax, floor `1e-10`, ceil-power-of-two scale,
`[-448,448]` saturation/RNE, and little-endian packing.

No candidate path adds packing, transpose, zero-fill, predicate, memcpy,
host-scan, D2H, or adapter launches.

## Containing-region fairness

The decisive rerun is exactly:

`stock W13 -> stock-or-candidate activation/quant -> stock W2`

It deliberately disables broad DeepGEMM precompile, avoiding the invalid
128-shape materialization. Both arms use 148 SMs, PDL true, and 100% TC target.
The complete non-activation kernel identity sets are identical. The reference
has four kernels—W13, precise activation, packed quant, W2—while the candidate
has exactly three—W13, fused candidate, W2.

The one-shot profile reports stock W13 642.207 us, activation 106.975 us,
quant 45.888 us, and W2 358.463 us; the candidate reports W13 640.988 us,
fusion 113.982 us, and W2 366.014 us. Those profile durations establish
region membership and launch identity only; the unprofiled AB/BA series above
govern promotion.

## Binary and profiler evidence

The selected source hash is `030d084acb00...`; its full content-addressed
build fingerprint is `31f18c54da65...`, DSO hash `033d52cf4102...`, and
build-file hash `530696e2e936...`. The selected kernel uses 40
registers/thread and zero stack, local, or static shared memory.

The stock activation and quant DSOs are also retained and hash to
`22f328aeadc5...` and `f782dc6aee35...`. The wrapper-routed static audit
selects the exact profiled symbols at 32 and 36 registers/thread.

NCU answered one concrete mapping question: coalescing almost halved L1
load-sector requests, but L1 misses and DRAM bytes were unchanged and latency
was flat. That explains why more lane remapping was not justified and why the
leaf savings did not expand in the region. See
[`binary_resource_audit.md`](binary_resource_audit.md) and the retained
CUDA/Triton profile directories.

## Reachability, graph, overlap, and external acceptance

[`route_and_endpoint.json`](route_and_endpoint.json) proves normal DeepEP
AUTO prefill, eager execution, retained endpoint ownership, exact gaps, and no
new endpoint work. The Task 29 integration substitutes only the activation
handoff between stock W13 and stock W2 and is explicitly selected through a
default-off profile/allowlist/variant gate.

The latest goal instruction made graph semantic liveness and two-batch overlap
conditional on earlier gates. The eager region failed first, so both are
recorded as gated-skipped. Production graph performance is not applicable to
this frozen route, and Nsys was not invoked.

The host exposes four B200s and lacks the target FP8 checkpoint, so
checkpoint-backed TP8/DP8/EP8 was not run. Exact future commands are frozen in
[`external_tp8_commands.md`](external_tp8_commands.md), but external evidence
cannot promote a revision that already failed its local mandatory gate.

## Reproducibility and audit

Measurements came from clean commits:

- Kernel-Harness `91d207c7b8e5efaee236c1d6ee469d6a6a8ed8b0`, descended from
  `bb66300ae0f09249a7221bb7cd9204b08fb54925`;
- SGLang `acf614cb955ab215c467a2d786c4a94818440728`, descended from
  `3df09d5576a5e5c153859b9d7231f93f0c9fc888`.

[`formal_evidence_audit.json`](formal_evidence_audit.json), generated by
`serving_native/audit_task29.py`, independently recomputes all 360 timed
samples, validates every recorded estimate/gate, verifies clean source
provenance, rehashes all retained binaries, and checks endpoint, exact
correctness, DeepGEMM state, and launch substitution. It passes with zero
problems.

The final environment check reports B200 `sm_100`, PyTorch 2.11.0+cu130,
CUDA runtime 13.0, and the exact SGLang commit. The harness verifier passes;
its only advisory is the pre-existing absent `runs/index.jsonl` in a corpus
with no task-runner result. Disk evidence records 44 GiB free, above the
8 GiB stop threshold.

All cited CUDA execution and final static CUDA-tool evidence ran through the
scheduler wrapper with task-local caches. The read-only exploratory wrapper
exceptions are disclosed in [`binary_resource_audit.md`](binary_resource_audit.md);
none contributed cited evidence.

No branch was pushed. The complete source portfolio and terminal evidence are
committed locally; production selection remains off.
