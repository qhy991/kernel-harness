#include <torch/extension.h>

#include <cstdint>
#include <vector>

void task05_cutlass_run(
    at::Tensor a,
    at::Tensor a_scale,
    at::Tensor b,
    at::Tensor b_scale,
    at::Tensor out);

std::vector<int64_t> task05_cutlass_inspect(
    at::Tensor a,
    at::Tensor a_scale,
    at::Tensor b,
    at::Tensor b_scale,
    at::Tensor out);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("run", &task05_cutlass_run, "Task-05 CUTLASS packed UE8M0 GEMM");
  module.def(
      "inspect",
      &task05_cutlass_inspect,
      "Task-05 CUTLASS compile/launch metadata");
}
