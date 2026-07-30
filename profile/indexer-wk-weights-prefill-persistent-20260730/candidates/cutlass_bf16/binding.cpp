#include <torch/extension.h>

#include <cstdint>
#include <vector>

void task13_cutlass_run(
    at::Tensor activation,
    at::Tensor weight,
    at::Tensor out);

std::vector<int64_t> task13_cutlass_inspect(
    at::Tensor activation,
    at::Tensor weight,
    at::Tensor out);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("run", &task13_cutlass_run, "Task-13 BF16 CUTLASS GEMM");
  module.def(
      "inspect",
      &task13_cutlass_inspect,
      "Task-13 BF16 CUTLASS launch and collective facts");
}
