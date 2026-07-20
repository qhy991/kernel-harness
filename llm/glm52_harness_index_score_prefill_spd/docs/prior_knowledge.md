# Prior — Prefill index_score
- Backend dense `fp8_mqa_logits` (archive PR#3 uses PDL only, ≈1.0×).
- Decode paged MQA ≥82% HBM is NO-GO — different kernel; do not chase.
- No UE8M0 pack path here.
