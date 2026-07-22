#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include "/home/qinhaiyan/glm52-goal-runs/05-indexer_k_weights_prefill/sglang/python/sglang/jit_kernel/csrc/deepseek_v4/main_norm_rope.cuh"
TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, (FusedQIndexerRopeHadamardQuantKernel<bf16_t, true, true, false>::forward));
