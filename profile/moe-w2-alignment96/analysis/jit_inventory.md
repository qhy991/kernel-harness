# DeepGEMM JIT inventory

| Cache key | GEMM type | BM | BN | BK | Stages | SMs | Cubin SHA256 | PTX | SASS |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| 0f22aacca615a35f356de9a3c4b43cc1 | GemmType::MGroupedMasked | 96 | 128 | 128 | 9 | 148 | 84264c9dda6b6b635434b5f3041553cc5c4a6d3c4bef563babb802c5a1e0adbf | yes | yes |
| 32373bad60bad3f321c765b3eaa1d7a2 | GemmType::MGroupedMasked | 128 | 128 | 128 | 8 | 148 | 650e8a6f2ad314d657572d3875e07ebfce510f995d0932702dcee25a9311b9e5 | yes | yes |
