# GLM-5.2 / DeepSeek-V4-Pro benchmark handoff

## Scope and reference contract

- Source sweep: `GLM5.2_DeepSeekV4_operators_shape_revised.xlsx`, sheet
  `B300算子精简`, 47 source rows.
- Materialized tasks: 79 (`74 replayable` + `5 unaligned`).  The four
  `mapping_only` alternatives deliberately have no runnable task.
- Each task has the six testbench contract files; `reference.py` is embedded
  byte-for-byte in `definition.json`, and `solution.py` starts as that exact
  baseline.
- The latency oracle is the real SGLang call in `reference.py`, timed by
  `testbench/bin/evaluate.py`; the workbook and pinned `llm_flops`
  `ff778438deef9c6302f7b11cf02019e37b50adeb` are fixture/shape sources only.

## Structural evidence

```text
python3 -m unittest testbench.operators.dsv4.test_catalog testbench.operators.dsv4.test_generate
Ran 5 tests ... OK

python3 testbench/bin/selftest.py
selftest: 161 tasks, 0 problems
```

`test_generate` asserts all 79 artifacts, byte-identical oracle/candidate
sources, workbook token sweeps, the DSV4 top-k decode sweep, and the MTP
`unaligned` tag.

## B200 correctness evidence

The target is `verda` (B200 / SM100).  Per-task evidence is retained on the
node under `/tmp/dsv4-b200-correctness/` (first sweep) and
`/tmp/dsv4-b200-retry/` (fixture fixes).  The command used for every runnable
task is:

```bash
.venv/bin/python testbench/bin/evaluate.py <task-dir> --max-workloads 1 --no-baseline
```

Results after fixture repair:

| Class | Count | B200 result |
| --- | ---: | --- |
| replayable | 74 | 74/74 passed |
| unaligned, constructed MTP/mHC fixtures | 3 | 3/3 passed |
| unaligned sparse Triton fallback | 2 | attempted; not independently replayable (below) |
| mapping_only | 4 source rows | no task by design |

The retry evidence specifically covers the real paged-MQA score kernel,
C4/C128 compressors, DeepGEMM FP8 linear, mHC, MoE route align, and all four
top-k tasks.  Top-k outputs are canonicalized by sorting page-index membership
after the SGLang call because the persistent kernel does not specify an order
for equivalent selections; this avoids treating equivalent routing results as
incorrect.

## Explicit non-independent boundaries

| Catalog entries | Status | Boundary |
| --- | --- | --- |
| `glm52-sparse-attention-triton-fallback`, `deepseek-v4-pro-sparse-attention-triton-fallback` | `unaligned` | Requires a constructed FP8 Paged-MLA layout.  The B200 default SGLang `62f7ffc` does not contain the fallback symbol.  A separate pinned SGLang `195933599` checkout exposes it, but SM100 Triton compilation of `_sparse_mla_fwd_kernel` remained CPU-bound for over three minutes without producing PTX/cubin; its managed probe was stopped.  Do not claim production replay or a latency result. |
| `glm52-mtp-speculative-backend`, `deepseek-v4-pro-mtp-speculative-backend` | `unaligned` | Correctness passed using constructed request/page metadata and pinned SGLang `195933599`; no KV payload is represented, so this remains fixture-only and not a production replay claim. |
| `deepseek-v4-pro-mhc-swa-merge` | `unaligned` | Correctness passed with a constructed mHC state tuple.  It is not a captured production request-state replay. |
| GLM and DeepSeek `TRTLLM MoE Alternative` / `TRTLLM-Gen MoE Alternative` | `mapping_only` | These are alternative backend mappings, not SGLang drop-in references; therefore no `solution.py`, fixture, or latency claim exists. |

The separate checkout is `/home/Agent-lsh/env/sglang-dsv4-195933` at
`19593359971ebc3582a74f000bf285488d993362`.  It was created beside, not in
place of, the B200 default checkout, preserving compatibility with the
existing B200 environment.
