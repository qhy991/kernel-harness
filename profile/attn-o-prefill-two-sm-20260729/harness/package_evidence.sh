#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cache_root=/home/qinhaiyan/glm52-v2-goal-runs/cache/05-attn_o_prefill
evidence_root="$repo_root/serving_native/evidence/glm52_prod_05_attn_o_prefill_2sm/artifacts"

copy_file() {
  local source_file="$1"
  local relative_file="$2"
  mkdir -p "$evidence_root/$(dirname "$relative_file")"
  cp --reflink=auto "$source_file" "$evidence_root/$relative_file"
}

gzip_file() {
  local source_file="$1"
  local relative_file="$2"
  mkdir -p "$evidence_root/$(dirname "$relative_file")"
  gzip -n -9 -c "$source_file" > "$evidence_root/$relative_file.gz"
}

copy_file "$cache_root/current_runtime_reachability.json" runtime/current_runtime_reachability.json
copy_file "$cache_root/current_mode_resolution.json" runtime/current_mode_resolution.json
copy_file "$cache_root/current_environment_runtime.txt" runtime/current_environment_runtime.txt

for boundary in leaf_eager apply_eager region_eager leaf_graph_liveness apply_graph_liveness; do
  gzip_file "$cache_root/a0_controls_final/$boundary.json" "a0/$boundary.json"
done
gzip_file "$cache_root/a0_controls_final/region_graph_liveness.json" \
  a0/region_graph_liveness.json
copy_file "$cache_root/a0_controls_final/eager_identity_four_estimators.json" \
  a0/eager_identity_four_estimators.json
copy_file "$cache_root/a0_controls_final/graph_identity_four_estimators.json" \
  a0/graph_identity_four_estimators.json

for boundary in leaf_eager apply_eager region_eager leaf_graph apply_graph region_graph; do
  gzip_file "$cache_root/a1_current_stock_final/$boundary.json" \
    "current_source_stock/$boundary.json"
done
copy_file "$cache_root/a1_current_stock_final/eager_four_estimators.json" \
  current_source_stock/eager_four_estimators.json
copy_file "$cache_root/a1_current_stock_final/graph_four_estimators.json" \
  current_source_stock/graph_four_estimators.json
copy_file "$cache_root/a1_current_stock/tooling/manifest.json" \
  current_source_stock/build_manifest.json
gzip_file "$cache_root/a1_current_stock/build_attempt2.log" \
  current_source_stock/build.log
for artifact in candidate.cuobjdump.sass candidate.nvdisasm.sass \
                stock.cuobjdump.sass stock.nvdisasm.sass; do
  gzip_file "$cache_root/a1_current_stock/binary_audit/$artifact" \
    "current_source_stock/binary/$artifact"
done
copy_file "$cache_root/a1_current_stock/binary_audit/candidate.resources.txt" \
  current_source_stock/binary/candidate.resources.txt
copy_file "$cache_root/a1_current_stock/binary_audit/stock.resources.txt" \
  current_source_stock/binary/stock.resources.txt

stock_runtime_dir="$cache_root/runtime_audit/deepgemm/cache/kernel.sm100_fp8_fp4_gemm_1d1d.df7f5c15d545466310bfd238bc88cbd5"
copy_file "$stock_runtime_dir/kernel.cu" stock_runtime_binary/kernel.cu
copy_file "$stock_runtime_dir/kernel.cubin" stock_runtime_binary/kernel.cubin
stock_repro_dir="$cache_root/a1_current_stock/DeepGEMM-v0.1.4/overlays/731e7c7a97d269e4b9f482ea18d0e709a948f293/jit_cache/cache/kernel.sm100_fp8_fp4_gemm_1d1d.be1f84082b6499de7533bda7c4649f46"
copy_file "$stock_repro_dir/kernel.cu" current_source_stock/binary/kernel.cu
copy_file "$stock_repro_dir/kernel.cubin" current_source_stock/binary/kernel.cubin

copy_file "$cache_root/a1_tile_m256/compile_probe/compile_target_attempt3.log" \
  deepgemm_m256/compile_failure.log
copy_file "$cache_root/a1_tile_m256/tooling/manifest.json" \
  deepgemm_m256/build_manifest.json

gzip_file "$cache_root/a1_local146/results/leaf_eager.json" \
  deepgemm_local146/leaf_eager.json
gzip_file "$cache_root/a1_local146/results/leaf_graph.json" \
  deepgemm_local146/leaf_graph.json
copy_file "$cache_root/a1_local146/results/leaf_eager_estimators.json" \
  deepgemm_local146/leaf_eager_estimators.json
copy_file "$cache_root/a1_local146/results/leaf_graph_estimators.json" \
  deepgemm_local146/leaf_graph_estimators.json
copy_file "$cache_root/a1_local146/compile_probe/compile_target.log" \
  deepgemm_local146/compile_probe.log
copy_file "$cache_root/a1_local146/tooling/manifest.json" \
  deepgemm_local146/build_manifest.json
for artifact in candidate.cuobjdump.sass candidate.nvdisasm.sass candidate.ptx \
                candidate.elf.txt; do
  gzip_file "$cache_root/a1_local146/binary_audit/$artifact" \
    "deepgemm_local146/binary/$artifact"
done
copy_file "$cache_root/a1_local146/binary_audit/candidate.resources.txt" \
  deepgemm_local146/binary/candidate.resources.txt
local146_dir="$cache_root/a1_local146/DeepGEMM-v0.1.4/overlays/731e7c7a97d269e4b9f482ea18d0e709a948f293-task05-local146/jit_cache/cache/kernel.sm100_fp8_fp4_gemm_1d1d.762282c89a3c882feb66ae76e793c3df"
copy_file "$local146_dir/kernel.cu" deepgemm_local146/binary/kernel.cu
copy_file "$local146_dir/kernel.cubin" deepgemm_local146/binary/kernel.cubin

copy_file "$cache_root/b1_cutlass/results/leaf_eager_four_estimators.json" \
  cutlass/leaf_eager_four_estimators.json
copy_file "$cache_root/b1_cutlass/results/leaf_graph_four_estimators.json" \
  cutlass/leaf_graph_four_estimators.json
for variant in direct_128x256 direct_256x128 transpose_256x128; do
  copy_file "$cache_root/b1_cutlass/manifests/$variant.json" \
    "cutlass/$variant/build_manifest.json"
  copy_file "$cache_root/b1_cutlass/logs/$variant.build.final.log" \
    "cutlass/$variant/build.log"
  copy_file "$cache_root/b1_cutlass/results/$variant.compile_probe.final.json" \
    "cutlass/$variant/compile_probe.json"
  copy_file "$cache_root/b1_cutlass/results/$variant.adversarial_correctness.json" \
    "cutlass/$variant/adversarial_correctness.json"
  gzip_file "$cache_root/b1_cutlass/results/$variant.leaf_eager_probe.json" \
    "cutlass/$variant/leaf_eager_probe.json"
  gzip_file "$cache_root/b1_cutlass/results/$variant.leaf_graph_liveness.json" \
    "cutlass/$variant/leaf_graph_liveness.json"
  copy_file "$cache_root/b1_cutlass/build/$variant/task05_cutlass_$variant.so" \
    "cutlass/$variant/task05_cutlass_$variant.so"
  for artifact in final.ptx.txt final.sass.txt final.elf.txt; do
    gzip_file "$cache_root/b1_cutlass/binary_audit/$variant/$artifact" \
      "cutlass/$variant/binary/$artifact"
  done
  copy_file "$cache_root/b1_cutlass/binary_audit/$variant/final.resources.txt" \
    "cutlass/$variant/binary/final.resources.txt"
  copy_file "$cache_root/b1_cutlass/binary_audit/$variant/final.sha256" \
    "cutlass/$variant/binary/final.sha256"
done

(
  cd "$evidence_root"
  find . -type f ! -name SHA256SUMS -print0 |
    sort -z |
    xargs -0 sha256sum > SHA256SUMS
)

bundle_root="$(dirname "$evidence_root")"
(
  cd "$bundle_root"
  find . -type f ! -path ./SHA256SUMS -print0 |
    sort -z |
    xargs -0 sha256sum > SHA256SUMS
)
