## Mandatory constraints (PREFILL moe_up pack)

- Phase **prefill**; port decode UE8M0 pack+PDL; M={1024,2048,4096}.
- Dual gate: CUPTI ≥1.10× all; CUDA Graph M4096 ≥1.00× (no regress).
- Do **not** chase 65% MFU / 40% HBM.
- BitLessons: ue8m0-prepack, fused-repack, masked-nrow-expansion, pdl-overlap,
  span-floor, dont-handroll-fp8-gemm, cupti-timing-not-events.
- Forbidden: hand-roll grouped GEMM; Graph-blind swap; overwrite stock DeepGEMM.
- If Graph regresses like moe_gate pack, keep candidate but do not default-swap.
