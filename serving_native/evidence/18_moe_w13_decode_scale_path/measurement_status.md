# Measurement status

## Completed component campaign

`raw/component_20260723a` is the immutable local component authority. It was
collected from clean Kernel-Harness
`7750664076c98b72594f46233bce5c43cbc3f18d` and clean SGLang
`f93f8867b4bc124c9809c9110ec7361ed11b6b4a` on physical B200 0 while all
four B200s were reserved. Driver `610.43.02`, torch `2.11.0+cu130`, CUDA 13.0,
PDL true, GPU UUIDs/topology, source/candidate hashes, and absent GLM52
side-channel files are recorded in `provenance.log`.

The manifest has 110/110 PASS rows: 90 paired results and 20 five-replay graph
checks. The strict reducer reports 30 groups, zero errors, and all graph
correctness/liveness checks passing. Every paired candidate record passes both
initial and post-timing fresh-input correctness.

Stock component p50 values use the identity arm's 30 raw reference samples:

| Contract | Bucket | W13 ms | allocation + W13 handoff ms | local compute region ms |
|---|---:|---:|---:|---:|
| Plan M4/M8 | M16 | 0.152368 | 0.171328 | 0.254032 |
| Plan M4/M8 | M32 | 0.151056 | 0.171056 | 0.252000 |
| Current source M5/M9 | M16 | 0.150640 | 0.168112 | 0.251632 |
| Current source M5/M9 | M32 | 0.152464 | 0.166160 | 0.254880 |

Candidate values below are paired pooled p50 speedups over 30 alternating
samples in the plan-named M4/M8 workloads:

| Arm | M16 W13 / handoff / compute | M32 W13 / handoff / compute | Decision |
|---|---:|---:|---|
| Direct wrapper bypass | 0.999789 / 1.051645 / 1.020243 | 1.001264 / 1.049509 / 1.020617 | Non-promotable ceiling; containing region below 3%. |
| Direct, default DeepGEMM args | 1.000845 / 1.050820 / — | 1.000531 / 1.049857 / — | Confirms packed flag does not change device work. |
| Serving-safe registry | 1.000106 / 0.942145 / 0.936690 | 1.000000 / 0.939075 / 0.936990 | Reject; safe path loses every handoff/region trial. |
| Unsafe output reuse | — / 1.028593 / — | — / 1.030376 / — | Reject; p10 <1 and invalid shared lifetime. |

The direct compute-region arm is the strongest possible local source ceiling
for deleting wrapper overhead and still cannot clear the 3% gate. Registry
isolated W13 neutrality plus region regression shows the reached safe path adds
host work without changing the GEMM.

Artifact hashes:

- `manifest.tsv`:
  `67cdfa44135a388a589ec26f9eb51c01e2b3bba70614f45380daebc3c234b41a`
- `campaign_summary.json`:
  `9311a4d0dc34ff1e35d776674a4a8b14aa4fc7e43fb04797068eb75a02d56834`
- `campaign_summary.md`:
  `df9185b536f4cab8bf315a2f814c986c2c631c8fdf9409953c36630a76ff70e3`
- `SHA256SUMS`:
  `4f020786dc92d6389cd916df8e9159b6c532478af106a5396f86ba19fd7f7c96`

## Completed profiler campaign

The locked `20260723a` campaign collected 10 paired Nsys reports and exact
M16/M32 NCU smoke/full/source reports from Kernel-Harness
`0e004df6297ce101209804bc5ca3d727ba6cb857` and the same clean SGLang commit.
The strict Nsys reducer passed all ten reports:

- every timed handoff has exactly one K6144/N4096 W13 kernel;
- every compute window has exactly W13, fused SwiGLU+quant, and W2;
- reference and every candidate use the same W13 device symbol;
- there is no timed scale-pack/layout-conversion kernel, CUDA allocation/free,
  or SM-reconfiguration API;
- every W13 performs five tensor-map descriptor encodes in both stock and
  direct paths.

NCU measures M16/M32 at `136.32/137.12 us` under boost-clock profiling,
`83.54%/83.08%` memory throughput, `37.18%/37.36%` SM throughput, one
148-block wave, and zero local/shared spills. Shared memory limits the kernel
to one block per SM; long-scoreboard and barrier sampling maps to the TMA/TMEM
producer/consumer waits. This confirms that scale-path work is absent and the
reached device kernel is memory/data-arrival bound.

Profiler artifacts and the six-dimension analysis are under
`profile/moe-w13-decode-{paired-nsys,stock-ncu,profile-summary}-20260723a`.
The raw 144-file SHA manifest hashes to
`61bd68a6f1c87088918225d581afe3ae2f23a506704ae37d96cad2df0f6b3745`;
its `sha256sum -c` validation passed.

## Completed four-rank diagnostic

`raw/ep4_20260723a` contains 30/30 PASS timing records: three ten-pair
alternating trials for four communication identity groups and six full-region
identity/direct/registry groups. Its strict reducer reports ten expected
groups, zero errors, four exact rank identities, initial and fresh-input
correctness for every record, packed integer scales, PDL true for all 18 MoE
region records, and six expected registry hits.

| Arm | M16 region p50 / p10 | M32 region p50 / p10 | Result |
|---|---:|---:|---|
| Identity | 0.992547x / 0.912148x | 1.008019x / 0.906971x | Noise control |
| Direct wrapper bypass | 1.035463x / 0.947457x | 1.024553x / 0.964487x | Non-promotable; one bucket below threshold, both tails lose |
| Serving-safe registry | 0.908235x / 0.102873x | 0.925301x / 0.068731x | Reject |

Two full-region Nsys reports reduce to 16/16 rank-windows with the exact
`DeepEP dispatch x2 -> W13 -> SwiGLU+quant -> W2 -> DeepEP combine x2`
sequence. They contain no scale-path kernel, timed allocation/free, SM
reconfiguration, or material adjacent-kernel overlap. W13 and W2 symbols are
identical between stock and direct.

The extreme registry p10 includes the current synchronous tenth-hit statistics
write. Excluding those three ratios still leaves only
`0.925484x/0.932457x`; it does not change the rejection. This entire lane is
EP4, eager, expected M3/M5, and diagnostic only.

The full 123-file SHA manifest hashes to
`4428c93f46b72d67069917bb7ea57b017c1a12e546c37f99e8dfddd51d27f3c6`;
`sha256sum -c` passed. See `ep4_diagnostic.md`.

## Available on this host

- Four physical B200 GPUs (SM100).
- Single-GPU production-ABI component measurements while all four GPUs are
  reserved by the required lock.
- Nsight Systems and Nsight Compute component profiling.
- Four-rank DeepEP dispatch/combine/full-region diagnostics using the pinned
  stock overlay.
- CPU-only structural, source, provenance, and no-GPU integration tests.

## Not available on this host

- An eight-rank TP8/DP8/EP8 run: the host has only four GPUs.
- The exact FP8 GLM-5.2 checkpoint needed for SGLang server acceptance. The
  local model inventory under the configured model/cache roots found only
  `/mnt/OS-oKqEXySb/models/GLM-5.2-NVFP4`.

The NVFP4 checkpoint is a different expert dtype/recipe path and is not used as
FP8 evidence. The production eight-rank gate remains unchanged and is described
in `ep8_external_acceptance_runbook.md`.

## Gate matrix

| Gate | Local status | Promotion authority |
|---|---|---|
| Exact packed FP8 W13 component M16/M32 | Passed 90-result paired campaign | Necessary only |
| Fresh-input correctness | Passed all candidate records | Necessary only |
| CUDA graph liveness | Passed 20/20 local component checks | Necessary only |
| Nsight launch/scale-path decomposition | Passed 10 Nsys + 6 NCU reports | Diagnostic |
| Full region EP4 | Completed; serving-safe arm loses | Diagnostic only |
| Full region EP8 | External eight-B200 host required | Required |
| Production overlap/graph replay | Exact FP8 TP8 server required | Required |
| End-to-end SGLang decode | Exact FP8 TP8 server required | Required |

Until every required EP8/server row passes for a bucket, the deployment policy
is stock (`SGLANG_GLM52_OPT=0`), with `$SGLANG_GLM52_ENV_FILE`, the default
side-channel file, and repository `glm52_opt/runtime.env` absent or also
resolving to OPT0. No locally measured result may weaken or relabel that gate.
