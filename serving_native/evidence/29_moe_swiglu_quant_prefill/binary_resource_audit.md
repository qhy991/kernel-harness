# Task 29 binary, resource, and profiler audit

## Exact retained images

The final static audit was run with CUDA `cuobjdump` through
`/home/qinhaiyan/glm52-goal-runs/with_flexible_gpu.sh`, using the Task 29
cache root. The retained images and selected resources are:

| Role | Image SHA-256 | Selected registers | Stack | Static shared | Local |
| --- | --- | ---: | ---: | ---: | ---: |
| `cuda_s8_v16_b128_cgld` | `033d52cf4102...` | 40 | 0 | 0 | 0 |
| stock precise SwiGLU | `22f328aeadc5...` | 32 | 0 | 0 | 0 |
| stock packed quant | `f782dc6aee35...` | 36 | 0 | 0 | 0 |

The candidate image contains all three bounded CUDA variants. The 256-thread
variant uses 32 registers and 1,088 bytes static shared memory; both
128-thread variants use 40 registers and no static shared memory. The selected
kernel's NCU-reported 1,024-byte driver allocation is not declared kernel
shared storage.

The candidate source hash is
`030d084acb00d767003fed014ca0774d6b3c8515dc9d73e4962f231b1b7d40d1`.
Source plus exact compiler flags gives the full content fingerprint
`31f18c54da65a2e9943f852bb898c618d537a029721b6e46a34047921ebbec3f`.
The build file hashes to `530696e2e936...`.

The three DSOs and build files are retained under [`binaries/`](binaries/).
[`build_manifest.json`](build_manifest.json) carries all full hashes, flags,
JIT keys, selected symbols, resources, source commits, and artifact pointers.
[`formal_evidence_audit.json`](formal_evidence_audit.json) rehashes each
retained image and rejects any mismatch.

## Triton generated code

All three required Triton 3.6 specializations are preserved under
`profile/task29-swiglu-quant-triton-portfolio-20260729/` with exact CUBIN,
metadata, compressed source, TTIR, TTGIR, LLVM IR, PTX, SASS, and resource
reports. The hash list itself hashes to `7e05aa5a0eac...`.

Generated PTX retains precise `__nv_expf` and `__nv_fdiv_rn`, vector global
loads/stores, shuffle/shared reductions, direct FP8 conversion, and direct
packed-scale stores. No variant spills:

| Variant | Registers | Shared | Stack/local |
| --- | ---: | ---: | ---: |
| `endpoint512_w4` | 32 | 1,024 B | 0 |
| `endpoint1024_w8` | 32 | 1,024 B | 0 |
| `endpoint2048_w8` | 44 | 1,024 B | 0 |

## Concrete NCU question and answer

NCU was invoked only after exact correctness to answer:

> Does a coalesced 128-thread mapping remove the excessive L1 sector demand,
> and if so does that reduce latency?

| Metric | Original 128 | Coalesced 128 |
| --- | ---: | ---: |
| NCU duration | 85.792 us | 85.632 us |
| L1 global-load sectors | 17,168,384 | 8,724,992 |
| L1 global-load miss sectors | 8,479,186 | 8,479,179 |
| DRAM bytes read | 270,348,032 | 270,348,544 |
| Long-scoreboard ratio | 3.636 | 3.559 |

The remap nearly halves requested L1 sectors, but missed sectors and DRAM
traffic are unchanged to measurement granularity and latency is flat. SASS
changes the second-half load offsets from `0x10/0x1010` to `0x80/0x1080`;
stores become two `STG.E.64` operations. The correction removed redundant L1
transactions, not the DRAM or precise-exp path, so no further mapping sweep
was justified.

The 256-thread profile was slower despite higher achieved occupancy because it
added scale-packing instructions, shared memory, a barrier, and more
long-scoreboard pressure. Full reports, metric extraction, source-correlated
stalls, and exact SASS are retained under
`profile/task29-swiglu-quant-cuda-family-20260729/`. NCU durations are
diagnostic and never replace the unprofiled alternating gate.

## Wrapper audit disclosure

All final compilation, correctness, timing, profiling, environment checks,
and every cited binary extraction/resource audit ran through the scheduler
wrapper with Task 29 caches.

During early read-only exploration, several `cuobjdump` inspections and one
`check_env.py --help` invocation were mistakenly issued outside the wrapper.
They did not compile, profile, access a GPU kernel, mutate a cache, or produce
any cited final artifact. The final retained images and resource values above
were re-extracted through the wrapper.
