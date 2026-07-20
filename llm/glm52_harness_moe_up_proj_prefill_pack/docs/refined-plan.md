# Prefill moe_up — pack+PDL dual-protocol (refined plan)

## Goal
Port decode `moe_up` fused CUDA UE8M0 pack+PDL to prefill. CUPTI ≥1.10× all M; CUDA Graph M4096 ≥1.00×.

## Acceptance
- AC1: Seed from `best/moe_up_proj_decode_hbm40`; correct on all shapes.
- AC2: CUPTI speedup ≥1.10× (1024/2048/4096).
- AC3: Graph drop-in M4096 ≥1.00× (critical — moe_gate pack failed here).
- AC4: If Graph regresses, diagnose pack/PDL; optional DeepGEMM fork; do not default-swap.
- AC5: Three CUPTI gates or keep best correct + document Graph status.

## Forbidden
Hand-roll GEMM; 65% MFU chase; Graph-blind promotion.

## Tasks
1 port pack → 2 CUPTI gate → 3 Graph smoke M4096 → 4 fix regress if any → 5 three-gate / archive.
