# DeepGEMM JIT inventory

| Cache key | GEMM type | BM | BN | BK | Stages | SMs | Cubin SHA256 | PTX | SASS |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| 0aaee40e9c1a31495b1fdca0df8f100c | GemmType::MGroupedMasked | 16 | 128 | 128 | 12 | 148 | 47e77ed7ef0f05d7ef743ff75b18b06f5bba1f3d0b1d6ece264140c78460f0be | yes | yes |
| 32373bad60bad3f321c765b3eaa1d7a2 | GemmType::MGroupedMasked | 128 | 128 | 128 | 8 | 148 | 224ca3c8d5ea89caa5287ba653b222aee898767ad382e1db991ee6114b0580c0 | yes | yes |
