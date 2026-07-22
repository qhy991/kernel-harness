#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include "/home/qinhaiyan/glm52-goal-runs/05-indexer_k_weights_prefill/sglang/python/sglang/jit_kernel/csrc/deepseek_v32/indexer_k.cuh"
TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, (FusedKIndexerNormRopeStoreKernel<bf16_t, true, 64>::forward));
