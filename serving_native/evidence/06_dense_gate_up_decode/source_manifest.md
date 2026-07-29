# Task 06 source manifest

## Repository identities

| Repository | Required base | Task 06 committed source |
|---|---|---|
| Kernel-Harness | `a648060c502f2ebcdb2126af7ed6f33e49a46cc3` | evidence commit recorded in the enclosing Git history |
| SGLang | `0a723222cf653758dcf5ad677453b226f1981444` | `32165c92ec2a80e46db99e27430c4b7554379d9a` |

The Kernel-Harness commit cannot contain its own hash. Its exact identity is
the commit that adds this manifest and the Task 06 evidence directory.

## SGLang source hashes

| SHA256 | Path |
|---|---|
| `b517d7c62711bd4222cc535f48404a1a53e9897af0f8c6c66eed7dd30c2b42d5` | `third_party/DeepGEMM-GLM52/csrc/apis/gemm.hpp` |
| `ac2c5597f22469d5d328e1bde8d9681d395c5a89aadc105b6981d856c78a76fa` | `third_party/DeepGEMM-GLM52/csrc/jit_kernels/impls/sm100_fp8_fp4_gemm_1d1d.hpp` |
| `792256c463d42465807151c7aefe86c16210ba9d011a1dc612e5c70e801c2ec2` | `third_party/DeepGEMM-GLM52/csrc/tvm_ffi_api.cpp` |
| `eac154f6ca05fa47e7201c6e1a0948c3f291433d3eba07152d574f5df959a6eb` | `third_party/DeepGEMM-GLM52/deep_gemm/include/deep_gemm/epilogue/sm100_store_cd_swap_ab.cuh` |
| `7fcc547540e6ac8d8a951dbb5efd769c7e1e79a8157c52f8e5c9e5c7cd60d145` | `third_party/DeepGEMM-GLM52/deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh` |
| `cb7c8a86e28590033afca3d80b5bc94f2ae5afe739bc51512e0a98fd502e4152` | `third_party/DeepGEMM-GLM52/sgl_deep_gemm/__init__.py` |

## Kernel-Harness source hashes

| SHA256 | Path |
|---|---|
| `1a6dfcad0d4c6013ced7d970807e22f1fa328ddbdac89c7ee9bd804b2b10f9ab` | `serving_native/audit_result.py` |
| `19948bad9c2dd31ce4a30f7c1003fd4dcc48dc4b264cd0a85a1d54139a940724` | `serving_native/runner.py` |
| `fff493c67ce4596beadf38df2b518c46f0fa2b438593b84f54161a058330aa01` | `serving_native/selftest.py` |
| `16c29269300f30b75b8c9691df894438f3fb038674326911c1e7b7b9a43a0d5e` | `serving_native/test_contract_v2.py` |
| `716562ce1555f2fb871bcb6dae2058eab25c4629010279c4679317139b02c023` | `serving_native/workloads.py` |
| `914ddd1bc6a1964d012624fbd1dc1e4ec5c53b1a49b7e2911dfdea1f9734968c` | `serving_native/candidates/task06_deep_gemm.py` |
| `fd90f6fc10def9271a12be51dcad370711d53d2d84d6277b0910edb79f15eeee` | `serving_native/candidates/task06_one_sm.py` |
| `fde7f3b4ddd5920b6d1ce503ef2f5ddd0eabaaffa1572f00aaaed461fe5175ea` | `serving_native/task06_correctness.py` |
| `d65ff8b1f57b88d63a503057836429867e61deea5b1f75265856b4ddc94ee8a0` | `serving_native/task06_finalize.py` |
| `2e0d35f6c8107feb5a0d16a0abddbe1964412f70fca652fe8586c590444aa8b5` | `serving_native/task06_performance_matrix.sh` |

The raw performance artifacts independently record the same runner, workload,
candidate, staged extension, and SGLang source hashes. The final correctness
artifact records the same candidate and SGLang source hashes. Committing did
not rebuild, mutate, or replace any timed artifact.

