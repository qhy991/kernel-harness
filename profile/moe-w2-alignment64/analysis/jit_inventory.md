# DeepGEMM JIT inventory

| Cache key | GEMM type | BM | BN | BK | Stages | SMs | Cubin SHA256 | PTX | SASS |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| 32373bad60bad3f321c765b3eaa1d7a2 | GemmType::MGroupedMasked | 128 | 128 | 128 | 8 | 148 | f3394029576731fe74bbcc5d821b32e7b1f248efc0684627236f11c9708edfea | yes | yes |
| ddf28ce45d2a72d901fd7b65f202fc5f | GemmType::MGroupedMasked | 64 | 128 | 128 | 10 | 148 | 6861721cf7d91ab8d20acd6503becf16a79675a1981fb9db4bda166a9db853f6 | yes | yes |
