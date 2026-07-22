# DeepGEMM JIT inventory

| Cache key | GEMM type | BM | BN | BK | Stages | SMs | Cubin SHA256 | PTX | SASS |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| 32373bad60bad3f321c765b3eaa1d7a2 | GemmType::MGroupedMasked | 128 | 128 | 128 | 8 | 148 | 46403bc63ab39096e738a6a2d5a686bb688b806b8a5ac95d234a2d7f52a3794f | yes | yes |
| cad7e13f41847afc52a96f82ff4c8203 | GemmType::MGroupedMasked | 32 | 128 | 128 | 11 | 148 | e4d345e14a43406279cf10a2483aa628793c007f66507e9ac3b876fe8e669748 | yes | yes |
