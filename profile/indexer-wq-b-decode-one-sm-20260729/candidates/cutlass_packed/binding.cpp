#include <torch/extension.h>

#include <cstdint>
#include <vector>

void task10_cutlass_run(
    at::Tensor weight,
    at::Tensor weight_scale,
    at::Tensor activation,
    at::Tensor activation_scale,
    at::Tensor out);

std::vector<int64_t> task10_cutlass_inspect(
    at::Tensor weight,
    at::Tensor weight_scale,
    at::Tensor activation,
    at::Tensor activation_scale,
    at::Tensor out);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "run",
      &task10_cutlass_run,
      "Task-10 one-SM CUTLASS packed UE8M0 swap-AB GEMM");
  module.def(
      "inspect",
      &task10_cutlass_inspect,
      "Task-10 one-SM CUTLASS compile and launch metadata");
}
