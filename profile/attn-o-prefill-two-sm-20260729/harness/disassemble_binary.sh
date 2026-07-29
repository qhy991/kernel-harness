#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -ne 3 ]]; then
  echo "usage: disassemble_binary.sh CUBIN OUTPUT_DIR PACKAGE_INCLUDE_DIR" >&2
  exit 64
fi

cubin="$1"
output_dir="$2"
include_dir="$3"
if [[ ! -f "$cubin" ]]; then
  echo "missing cubin: $cubin" >&2
  exit 66
fi
if [[ ! -d "$include_dir" ]]; then
  echo "missing package include directory: $include_dir" >&2
  exit 66
fi
kernel_cu="$(dirname "$cubin")/kernel.cu"
if [[ ! -f "$kernel_cu" ]]; then
  echo "missing generated kernel source: $kernel_cu" >&2
  exit 66
fi

mkdir -p "$output_dir"
/usr/local/cuda/bin/cuobjdump --dump-sass "$cubin" \
  > "$output_dir/candidate.cuobjdump.sass"
/usr/local/cuda/bin/cuobjdump --dump-resource-usage "$cubin" \
  > "$output_dir/candidate.resources.txt"
/usr/local/cuda/bin/nvdisasm -g "$cubin" \
  > "$output_dir/candidate.nvdisasm.sass"
/usr/local/cuda/bin/cuobjdump --dump-elf "$cubin" \
  > "$output_dir/candidate.elf.txt"
/usr/local/cuda/bin/nvcc "$kernel_cu" \
  -ptx -o "$output_dir/candidate.ptx" \
  -std=c++20 \
  --diag-suppress=39,161,174,177,186,940 \
  --ptxas-options=--register-usage-level=10 \
  -I"$include_dir" \
  --gpu-architecture=sm_100a \
  --compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi \
  -O3 --expt-relaxed-constexpr --expt-extended-lambda
