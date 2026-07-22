#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include "/home/qinhaiyan/glm52-goal-runs/05-indexer_k_weights_prefill/sglang/python/sglang/jit_kernel/csrc/dsa/fused_store_index_cache.cuh"
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_store_index_k_cache, (FusedStoreCacheIndexerKernel<bf16_t, int64_t, 64, true>::run));
