# Prior — Prefill moe_up
- Decode pack+PDL ~1.5× at `best/moe_up_proj_decode_hbm40`.
- moe_gate prefill pack: CUPTI ~1.12× but CUDA Graph M4096 ~0.95× — dual-protocol mandatory.
- Do not chase 65% MFU (moe_down_prefill_mfu65 PARTIAL / gate MFU NO_GO).
