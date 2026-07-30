#include <torch/extension.h>

#include <cstdint>
#include <vector>

void task11_cutlass_run(
    at::Tensor weight,
    at::Tensor activation,
    at::Tensor out);

std::vector<int64_t> task11_cutlass_inspect(
    at::Tensor weight,
    at::Tensor activation,
    at::Tensor out);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def(
      "run",
      &task11_cutlass_run,
      "Task-11 one-SM CUTLASS BF16 swap-AB GEMM");
  module.def(
      "inspect",
      &task11_cutlass_inspect,
      "Task-11 one-SM CUTLASS compile and launch metadata");
}
