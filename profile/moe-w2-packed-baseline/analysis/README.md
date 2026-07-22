# Production W2 profile analysis

This directory contains the offline analysis of the canonical stock BM128 and
candidate BM16 production-ABI W2 profiles. The checked-in `.ncu-rep`,
`.nsys-rep`, and Nsys SQLite files are the raw profiler evidence. Analysis must
not rewrite those files or launch CUDA.

## Reproduce the offline extracts

Run these commands from the Kernel-Harness repository root. They only import
existing reports. In particular, the Nsys API, GPU, and kernel-execution CSVs
are exported from the existing SQLite databases with `nsys stats --quiet`, so
the CSV payload has no tool-status preamble. The validator also accepts an
unmodified raw export that does have the normal human-readable Nsys preamble.

```bash
MOE_W2_ALIGNMENT=128 \
MOE_W2_PROFILE_ATTEMPT=profile_glm52-w2-alignment-2bae536257aa929b957fdb28_20260722T172516Z_656663_30552 \
profile/moe-w2-packed-baseline/analysis/analyze_profiles.sh

MOE_W2_ALIGNMENT=16 \
MOE_W2_PROFILE_ATTEMPT=profile_glm52-w2-alignment-2bae536257aa929b957fdb28_20260722T180259Z_1117292_24148 \
profile/moe-w2-packed-baseline/analysis/analyze_profiles.sh
```

Each attempt receives structured NCU metrics, source-correlated stall
hotspots, PM-sampling timelines, details/raw/source imports, JIT-cache hashes,
and the following three Nsys exports for every workload bucket:

- `analysis/nsys/nsys_cuda_api_trace_<bucket>.csv`
- `analysis/nsys/nsys_cuda_gpu_trace_<bucket>.csv`
- `analysis/nsys/nsys_cuda_kern_exec_trace_<bucket>.csv`

## Validate the exact profile attempts

The strict validator fails closed on missing, extra, malformed, mixed, or
hash-changed evidence. It verifies the exact report/log/metadata/extract matrix,
the six required numeric NCU dimensions, source correlation, Nsys launch
correlation and geometry, B200 provenance, selected config, and the complete
JIT-cache inventory. Re-running it must reproduce the existing
`validated_summary.json` byte for byte.

```bash
.venv/bin/python evidence/glm52_prod_07_moe_w2_decode_kernel/validate_profile_evidence.py \
  --manifest evidence/glm52_prod_07_moe_w2_decode_kernel/alignment_campaign_manifest.json \
  --alignment 128 \
  --attempt profile_glm52-w2-alignment-2bae536257aa929b957fdb28_20260722T172516Z_656663_30552

.venv/bin/python evidence/glm52_prod_07_moe_w2_decode_kernel/validate_profile_evidence.py \
  --manifest evidence/glm52_prod_07_moe_w2_decode_kernel/alignment_campaign_manifest.json \
  --alignment 16 \
  --attempt profile_glm52-w2-alignment-2bae536257aa929b957fdb28_20260722T180259Z_1117292_24148
```

## Reproduce the stock-versus-BM16 comparison

The comparison revalidates the canonical paired timing campaign and the two
strict profile summaries before reading the reports directly. It emits a
deterministic JSON record and a human-readable Markdown rendering:

```bash
.venv/bin/python profile/moe-w2-packed-baseline/analysis/compare_profile_attempts.py \
  --manifest evidence/glm52_prod_07_moe_w2_decode_kernel/alignment_campaign_manifest.json \
  --paired-summary evidence/glm52_prod_07_moe_w2_decode_kernel/paired_alignment_summary.json \
  --stock-attempt profile_glm52-w2-alignment-2bae536257aa929b957fdb28_20260722T172516Z_656663_30552 \
  --candidate-attempt profile_glm52-w2-alignment-2bae536257aa929b957fdb28_20260722T180259Z_1117292_24148
```

Outputs:

- `stock128_vs_bm16_profile_comparison.json`
- `stock128_vs_bm16_profile_comparison.md`

The comparison covers the four canonical paired rows; six NCU dimensions and
their underlying metrics; PM timeline and source-hotspot facts; Nsys API/GPU
launch correlation; selected DeepGEMM config, launch, layout, and resource
facts; exact JIT artifact hashes; and instruction-line PTX/SASS category
counts. NCU and Nsys durations are one-shot, instrumented profiler
observations. They are mechanism evidence only. The canonical paired campaign
is the sole source for latency and speedup claims, and this single-GPU evidence
is not an eight-rank production acceptance result.
