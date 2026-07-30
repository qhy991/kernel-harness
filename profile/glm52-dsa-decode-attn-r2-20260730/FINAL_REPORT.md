# Final report: no-replacement

## Outcome

No FlashMLA replacement beyond the frozen **P1 + combine_c2** stack is added.

The round built **one** material identity — `r2a_prologue_overlap`, a main-kernel
change that overlaps the KV pipeline fill with the Q TMA + UTCCP — identity-gated
it on CPU, proved it bitwise exact at both buckets, and measured it in two
independent single-lease decision datasets. It is a **strict improvement**: it
clears the plan's gate at M16 with a wide margin and is never slower at M32. But
it clears **only one of the two required buckets**:

| Lane (vs frozen P1+c2) | M16 | M32 |
|---|---:|---:|
| Graph containing region | **1.0952–1.0990** | 1.0003–1.0083 |
| Graph leaf | **1.0919–1.0986** | 1.0001–1.0037 |
| worst same-binary null | ±0.35% / ±0.09% | ±0.56% / ±1.86% (run 1), ±0.08% / ±0.16% (run 2) |

Min–max over all 12 estimators (4 estimators × 3 alternating series of 100 pairs
at K=20), recomputed from the raw ordered pairs. M32 is **not** below 1.0 in any
estimator of either run — it is neutral, not a regression — but it is nowhere
near 1.03. Under this campaign's own precedent that is not promotable: combine-r1
rejected `combine_c1_stage8` for exactly this shape (M16 1.18–1.21, M32
0.999–1.001) and only accepted the round's candidate once C2 made **both**
buckets clear.

The second permitted identity was **deliberately not spent**, because the round
measured *why* M32 does not move, and the answer bounds any main-only mechanism
(§4). Production default stays **off**; the frozen P1+combine_c2 stack remains
the fallback for every bucket. No `production-win` is claimed; checkpoint-backed
TP8/DP8/EP8 acceptance is not runnable on this four-GPU host, and no local lane
produced a both-bucket win to take there.

Bases: kernel-harness `a7d1f26`, SGLang `a68cc538a`, FlashMLA `d08a528`, CUTLASS
`147f5673`, nvcc 13.2, NVIDIA B200 sm_100. Target: SGLang API-v1 `flashmla_kv`
FP8 sparse decode, M16 Q `[16,1,64,576]` BF16 with KV `[2049,64,1,656]` FP8
E4M3FN, M32 Q `[32,1,64,576]` with KV `[4097,64,1,656]`, sparse top-k 2048, page
size 64, V dim 512, scale 0.0625, `num_splits` 8 per request at M16 and 4 at M32.

## 1. The mechanism, and why it was the un-closed lever

Every main-kernel lever the three prior campaigns tried is closed (P2 bank
remap, P3 PTX scheduling, the 2-SM rewrite, R3-A coordinate prefetch, and the
caller-owned tile scheduler), and r4 spent no identity on the main for that
reason. This round found a lever none of them touched, in the **pipeline fill**
rather than the steady-state loop.

At M16 the scheduler hands each of the 148 CTAs only ~3.5 sixty-four-token
blocks (512 blocks / 148 partitions) and at M32 ~6.9, so a fixed per-batch
startup cost is a large fraction of the kernel. Stock serializes that startup
completely:

```
sched_meta -> Q TMA -> UTCCP -> bar_q_utccp -> indices -> coords
           -> raw/RoPE TMA gather -> dequant -> first QK
```

because the raw-NoPE warp, the RoPE warp and the 128-thread dequant warpgroup
all wait on `bar_q_utccp` before touching **any** buffer.

A CPU-only `offsetof` probe of the frozen `SharedMemoryPlan`
([`evidence/cpu_identity_gate.json`](evidence/cpu_identity_gate.json), and the
probe in §6) shows two of those three waits guard nothing:

| region | bytes | aliases |
|---|---|---|
| `qo.q` | `[0, 65536)` | exactly `kv.dequant[0].nope` |
| `qo.q_sw64` | `[65536, 73728)` | exactly `kv.dequant[0].rope` |
| `qo.o` | `[73728, 206816)` | `kv.dequant[1]` and **both** `kv.raw_nope[]` |

Total 231,632 B of the 232,448 B opt-in limit — the 816 free bytes the prior
rounds recorded. So Q aliases exactly dequant slot 0, while `raw_nope[]` lives
under `o`, already guarded by `bar_last_store_done`. The variant therefore

1. **drops the raw-NoPE warp's `bar_q_utccp` wait outright** — its only
   destination is `raw_nope[]`, which Q never touches; and
2. **remaps logical buffer 0 onto the dequant slot Q does not alias**
   (`dequant_slot(b) = b ^ 1`) and narrows the RoPE warp's and the dequant
   warpgroup's `bar_q_utccp` wait to the buffer that still aliases Q.

The first `index -> gather -> dequant` stage then runs *underneath* the Q TMA and
its UTCCP, so block 0's K is already dequantized in shared memory when the MMA
warp's own `bar_q_utccp` wait clears. The critical path becomes
`max(Q chain, KV fill chain)` instead of their sum. Nothing else moves: the
shared-memory footprint, every buffer's size and alignment, the two-buffer
topology, the gather count and coordinates, the barrier count and every arrive
count, and the output math are all unchanged. No wait is added.

## 2. Identity gate (CPU, no lease held)

This round edits `config.h` and `kernel.cuh` in place — the house style for the
main kernel, which already carries every earlier variant behind a macro. In-place
edits change source hashes, so a build-id match cannot be the identity proof. The
round proves the stronger claim instead: with `GLM52_PROLOGUE_OVERLAP` undefined,
every frozen variant compiles to **byte-identical SASS**. `cpu_identity_gate.py`
compiles each frozen variant twice — once against the working tree, once against
the two headers restored from `HEAD` — and requires the disassembly to match:

| variant | static main/combine instrs | registers | SASS identical to pristine |
|---|---:|---:|:--:|
| `identity` (stock main) | 4128 | 168 | **yes** |
| `p1_consumer_scale` (frozen main) | 3368 | 168 | **yes** |
| `combine_c2_bucket_stages` | 400–600 over 10 instantiations (600 / 464 at the launched BLOCK_SIZE_M=160, STAGES 8/4) | 186 / 112 | **yes** |
| `combine_identity` | 328 | 48 | **yes** |
| `r2a_prologue_overlap` (**new**) | **3368** | **168**, 16 barriers, 0 spill | — |

Every one of those numbers reproduces the prior campaigns' recorded values. The
audit also asserts the worktree's dirty set is exactly the two declared headers.
The committed [`evidence/cpu_identity_gate.json`](evidence/cpu_identity_gate.json)
is the run taken at FlashMLA `d08a528`, i.e. **before** this round's commit, which
is the only point at which the comparison has content: once the edits are
committed, HEAD contains them and the "pristine" build restores them, so a re-run
passes vacuously. The gate now reports `comparison_is_meaningful` so a later
reader cannot mistake that for a proof.

**The mechanism is delivered, not compiled away.** The candidate's main has the
same 3368 static instructions and the same 168 reg / 16 barrier / 0 spill / 0
local envelope as P1 — this is a pure dependency-graph change, which is the only
shape that has ever worked on this kernel (round 2's ablation established that
the cost is *position in the dependency graph*, not instruction count, and every
instruction-count-only edit measured ~1.00). The delta is in the mbarrier waits:

| | P1 | r2a |
|---|---:|---:|
| `SYNCS.PHASECHK.TRANS64.TRYWAIT` | 42 | **40** |

([`evidence/sass_opcode_delta_r2a_vs_p1.json`](evidence/sass_opcode_delta_r2a_vs_p1.json))

## 3. Correctness and the graph-only contract

**Bitwise exact, both buckets.** The 17-case adversarial matrix passes against
installed stock with `max_abs = 0.0`
([`evidence/correctness_m16.json`](evidence/correctness_m16.json),
[`…_m32.json`](evidence/correctness_m32.json)), covering random, zero, signed
ramp, extreme-finite and exponent-boundary values and duplicate / interleaved /
sorted / reverse / boundary-page / `-1` / beyond-valid-length indices and
scheduler edges, with poison overwritten and Q/indices immutable. Correctness
runs force `SGLANG_GLM52_FLASHMLA_GRAPH_ONLY=0` so the eager boundary cannot
silently degrade into a stock-versus-stock comparison; the run records 20
provider launches, so the candidate really executed.

**Graph-only dispatch had to be added to this worktree.** This SGLang lineage did
not carry the `d7fe89a71` FlashMLA graph-only dispatch, so the round added it
following the o_proj / fused_qkv_a / W2 pattern already in this tree:
`graph_only=True` on the `dsa_decode_attn` spec, `SGLANG_GLM52_FLASHMLA_GRAPH_ONLY`
registered in the env allowlist and mapped in `_GRAPH_ONLY_ENV_BY_OP`, and a
`_graph_only_declines(spec)` check placed **before** the ABI guard and the
launch in `try_dispatch_flashmla_sparse_decode`. Five CPU contracts pin this
fail-closed (`serving_native/test_flashmla_graph_only.py`) and the on-GPU probe
passes at both buckets ([`evidence/graph_only_m16.json`](evidence/graph_only_m16.json),
[`…_m32.json`](evidence/graph_only_m32.json)).

## 4. Why M32 does not move — and why that closes the second identity

The M32 result is **not** a mechanism that failed to fire. Profiling the paired
gate's *own* process at M32 — 12,140 launches per arm, both arms sharing one
preallocated workspace set — shows the candidate's main kernel is genuinely
faster there ([`evidence/m32_giveback_analysis.json`](evidence/m32_giveback_analysis.json)):

| M32, inside the gate's process | p1 (frozen) | r2a | ratio |
|---|---:|---:|---:|
| main kernel, median | 23,104 ns | **21,984 ns** | **1.051** |
| combine, median | 7,999 ns | 7,999 ns | 1.000 |
| main + combine | 31,103 ns | 29,983 ns | −1,120 ns |
| **K=20 chain, CUDA events** | 28.90 µs | 28.82 µs | **1.003** |

So ~1.05 µs per replay is given back between the kernels and the chain. Isolated
per-replay tracing (one process, shared buffers, alternating single replays)
shows the main/combine PDL overlap is otherwise pinned near the combine's
prologue length — 3.90–4.06 µs across all four arm/bucket combinations — and in
that isolated regime the chain does improve at both buckets (M16 1.046, M32
1.046, [`evidence/nsys_both/`](evidence/nsys_both/)). Under the plan's K=20
back-to-back replay protocol it does not, at M32 only.

The consistent reading across all of it: at M32 the back-to-back chain is not
set by the main kernel's latency. Shortening that latency by 1.05–1.12 µs buys
nothing there, while at M16 the same mechanism buys 2.02 µs of a 22.70 µs chain.
That bounds **any** main-only mechanism at M32, which is why the second identity
was not spent — the same reasoning r4 used when its measurement closed
hypothesis 2 at the mechanism level. Combine-only work is already closed by r4
(no combine-only change can move the chain ≥3%), and the tile-scheduler /
`num_splits` lever — the largest un-refuted mechanism in the whole campaign — is
a frozen caller input, out of scope by plan boundary.

The M16-only win is left committed and default-off rather than promoted. It is
available to a future round that either finds an M32 mechanism or is chartered to
accept a bucket-specialized candidate; this round is not.

## 5. Instrument

Every conclusion is a ratio against 1.03, so the same-binary null bounds what may
be read as signal. Both arms' nulls were measured in every dataset.

**Run 1 exposed a real instrument defect and it was fixed.** In run 1 the two
arms held *different* `o_accum` addresses, because switching arms re-imports the
provider and re-allocated its workspaces. That is exactly the placement term a
same-binary null cannot see — there, both arms share one allocation. The
provider now hands every arm in the process **one shared workspace set**, so a
paired ratio is strictly about the kernels' machine code. Run 2 is a complete,
independent decision dataset taken that way:

| | run 1 M32 null (containing / leaf) | run 2 M32 null |
|---|---|---|
| worst same-binary deviation | ±0.56% / ±1.86% | **±0.08% / ±0.16%** |

The M32 verdict is unchanged between the two runs (1.0003–1.0083 → 1.0024–1.0034
containing; 1.0001–1.0225 → 1.0007–1.0037 leaf), and so is M16 (2.016 µs →
2.017 µs absolute saving). The M32-leaf looseness every prior round disclosed is
gone once the placement term is removed.

**The instrument is faithful.** Measured against installed stock in its own
single-lease dataset, it reproduces combine-r1's published frozen-stack numbers:

| vs installed stock | M16 containing / leaf | M32 containing / leaf |
|---|---|---|
| frozen P1+c2, **published** | 1.2705–1.2753 / 1.2702–1.2748 | 1.1376–1.1426 / 1.1352–1.1425 |
| frozen P1+c2, **this round** | 1.2699–1.2751 / 1.2694–1.2740 | 1.1366–1.1423 / 1.1367–1.1417 |
| **candidate** r2a+c2 | **1.3917–1.3964 / 1.3909–1.3962** | 1.1407–1.1457 / 1.1395–1.1447 |
| stock-vs-stock null | ±0.34% | ±1.16% |

So at M16 the candidate is ~1.39× installed stock against the frozen stack's
~1.27×; at M32 both sit at ~1.14×.

The two B200s in this host are not interchangeable, so every decision dataset was
taken **inside one lease on one physical GPU**
(`GPU-30b619de-87f2-1862-0d07-a595da8fe417` throughout), and
`audit_r2_decision.py` refuses a dataset that spans more than one GPU uuid or
that is missing a bucket, a lane or a null. It recomputes all four estimators
from the raw ordered pairs rather than trusting stored summaries; drift against the stored
values was exactly 0.0 in both runs.

## 6. Reproduce

```bash
export SGLANG_ROOT=.../worktrees/dsa-decode-attn/sglang
# CPU only, no lease:
python3 harness/cpu_audit_r2.py       --stage pre --output evidence/cpu_audit_pre.json
python3 harness/cpu_identity_gate.py  --output evidence/cpu_identity_gate.json
python3 harness/build_stack.py --variant p1_consumer_scale__combine_c2_bucket_stages   --output evidence/build_A_p1_c2.json
python3 harness/build_stack.py --variant r2a_prologue_overlap__combine_c2_bucket_stages --output evidence/build_B_r2a_c2.json
pytest serving_native/test_flashmla_graph_only.py
# One lease each (never bypass the shared locks; exit 75 means retry):
with_hotspot_gpu.sh -- bash harness/lease_r2_decision.sh      # correctness + graph-only + nulls + gate
with_hotspot_gpu.sh -- bash harness/lease_r2_decision2.sh     # independent replication, shared workspaces
with_hotspot_gpu.sh -- bash harness/lease_r2_vs_stock.sh      # also-report-vs-stock dataset
python3 harness/audit_r2_decision.py --evidence-dir evidence      --output evidence/audit_r2_decision.json
python3 harness/audit_r2_decision.py --evidence-dir evidence/run2 --output evidence/run2/audit_run2.json
```

Enabling the candidate (**default off**, M16-only win, not promoted):

```bash
export SGLANG_GLM52_OPT=1 SGLANG_GLM52_OPT_PROFILE=hotspot_candidates
export SGLANG_GLM52_OPT_OPS=flashmla_sparse_decode
export SGLANG_GLM52_OPT_M_BUCKETS='dsa_decode_attn:16|32'
export SGLANG_GLM52_HOTSPOT_MODULE=.../serving_native/candidates/flashmla_stack_decode_provider.py
export GLM52_FLASHMLA_MAIN_VARIANT=r2a_prologue_overlap
export GLM52_FLASHMLA_COMBINE_VARIANT=combine_c2_bucket_stages
export SGLANG_GLM52_FLASHMLA_GRAPH_ONLY=1
```

## 7. Repository validation and limitations

The FlashMLA worktree's only tracked edits are the two declared headers
(`csrc/sm100/decode/head64/config.h`, `kernel.cuh`), both fully macro-guarded and
proven SASS-neutral for every frozen variant; the new variant and provider are
additive files. The SGLang worktree's only edits are the three graph-only
dispatch files. No installed package, and no historical worktree, was modified —
the round reads the prior campaigns' evidence and vendors their committed
providers into this branch, but writes nothing outside it. `csrc/cutlass` was
initialized from the repo's own object store at the pinned `147f5673`, the same
commit every prior round used. All caches used were the exported task-local ones.

Two disclosures. First, `measure_paired_stack.py` initially resolved the *combine*
round's provider, which builds from the historical `flashmla-sparse-decode`
worktree; the round's fail-closed variant assertion caught it before any number
was recorded, and the path is now asserted. Second, free space on the shared root
volume ran **below the 8 GiB floor** the prior rounds used, reaching 7.19 GiB
mid-round (7.2–8.6 GiB overall); this round's own footprint is ~34 MB of evidence
plus ~9 MB of task-local build cache plus the 156 MB CUTLASS checkout, so the
pressure is not from this task, and nothing belonging to other work was deleted.

The nsys `.nsys-rep` / `.sqlite` captures are gitignored as large reproducible
binaries; every number quoted above is computed in a committed JSON or CSV.
