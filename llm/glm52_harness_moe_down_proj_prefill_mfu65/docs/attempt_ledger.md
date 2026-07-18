# Attempt Ledger / DAG — moe_down_proj_prefill 65% MFU

Each node is an attempt; edges are `depends-on`. Status: DONE (measured) / DECISION / PRESERVED.

```
A1 seed copy (byte-identical)                         [DONE]  AC-1
     |
A2 baseline reproduce (idle GPU 1)                    [DONE]  AC-2/AC-5   MFU 47.85/55.98/57.41%, exit 1
     |
A3 workload inventory + DeepGEMM recipe               [DONE]  AC-4/AC-6   tile-waste 6.25/3.91/1.56%; identical recipe
     |
A4 [codex] headroom analysis + lever ranking          [DONE]  AC-4        ceiling ~51/58/58% < 65%; knobs <=~1.03x
     |
A5 knob sweep (11 combos x 3 shapes, cold-L2)         [DONE]  AC-3/AC-7   best: pdl@M1024, cdims_mnk@M2048/M4096
     |
A6 candidate v1 = per-shape pdl/compiled_dims         [DONE]  AC-3/AC-7   EXIT 0, 2/3 WIN, 0 regress  <-- PARTIAL WIN
     |
A7 confirm runs 2-3 (3 uncontended total)             [DONE]  AC-5        M1024 WIN 3/3; 0 regress in 9 shape-runs
     |
A8 NCU per shape + full M1024                          [DONE]  AC-6        tcgen05/TMA latency-limited; no fixable hotspot
     |
A9 [codex] escalate-vs-NO-GO decision                 [DECISION] AC-4/AC-6  NO_GO all 3 shapes (custom kernel out of policy)
     |
A10 custom-kernel escalation                           [NOT TAKEN]  condition (NCU recoverable headroom) unmet -> skipped per DEC-2
     |
A11 preserve best correct candidate + evidence set     [PRESERVED]  AC-6   candidate.py (PARTIAL WIN) + candidate_seed.py + docs/
```

## Dead ends / rejected branches (measured, not guessed)

- `set_num_sms` < 148 (144/132/128): regressed every shape (0.88-0.98x). Kernel is 1 CTA/SM at
  ~209 KB smem, so fewer SMs = less parallelism. Rejected.
- `compiled_dims` in {mn, m, empty}: sibling measured ~0.88x regressions. Rejected (kept nk/mnk).
- `set_tc_util(90)`: neutral-to-slightly-worse; 100 is optimal on an idle GPU. Rejected.
- `disable_ue8m0_cast=True` / ue8m0 re-quantization: forbidden (AC-7) and rejected by the masked API. Not attempted.
- Custom CUDA/CuTe kernel (A10): out of policy — NCU shows no recoverable headroom; arithmetic ceiling
  already < 65%; would inherit identical B200 smem/TMA/K constraints. Not attempted.

## Terminal state

PARTIAL WIN preserved (candidate v1); evidence-backed NO-GO on the hard 65% MFU target for all 3 shapes.
