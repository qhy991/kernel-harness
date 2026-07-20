## Mandatory constraints (PREFILL dsa_prefill_attn)

- Phase **prefill**; M={1024,2048,4096}; stock `flash_mla_sparse_fwd`.
- Target: CUPTI min speedup ≥1.15× all shapes (stretch 1.30×); Graph no regress.
- Do **not** use decode >40% HBM as gate.
- BitLessons: bf16-partial-split-fails, mla-occupancy-wall, single-kernel-span-floor,
  retarget-overwrites-solution.
- Source OK: isolated FlashMLA/sgl-kernel fork or task-local CUDA/CuTe.
- Forbidden: BF16 multi-stream partial+LSE merge; pure Triton; overwrite Harness `.venv`.
- Stateless; three idle-GPU gates or reviewed no-go.
