# Generated-code evidence

These files were emitted on the audited B200 environment after all candidate
source changes:

- `triton_row2048_w8`: Triton cache key
  `DR62HDLTY2CFJQQ473R2VXOISBCWRITWAD3N34ZQVSSXPW43ULGQ`
- `triton_split1024_w4`: Triton cache key
  `ZZC6JSNRXPEOCH7EG2Z4O24VLVYAYIG6DXAM5232MMWN2RNWP4IQ`
- `triton_group512_w1`: Triton cache key
  `N6TXPG3QQSRTDSUC3A2ARO6RB2TYUGYKYYTUGKKMN2X3GJPD7UJA`
- `cuda_valid_cta`: TVM-FFI build
  `sgl_kernel_jit_task25_silu_mul_quant_valid_cta_true_715f5515286d0313`
- `stock`: worktree-source TVM-FFI build
  `sgl_kernel_jit_dpsk_v4_silu_mul_quant_varlen_128_true_false_true_false_cddfbe2a83b04109`

The Triton folders retain TTIR, TTGIR, LLVM IR, PTX, cubin, compilation
metadata, source mapping, `cuobjdump` resource usage, and compressed
`nvdisasm` SASS. The CUDA folders retain the exact shared objects,
`cuobjdump` resource usage, and compressed SASS. Verify every file with
`sha256sum -c SHA256SUMS.generated`.

Resource summary:

| variant | registers/thread | static shared | local | stack |
| --- | ---: | ---: | ---: | ---: |
| Triton row2048_w8 | 30 | 1024 B | 0 | 0 |
| Triton split1024_w4 | 30 | 1024 B | 0 | 0 |
| Triton group512_w1 | 50 | 0 B | 0 | 0 |
| CUDA valid-CTA | 30 | 1168 B | 0 | 0 |
| stock target specialization | 30 | 1168 B | 0 | 0 |
