#!/usr/bin/env bash
# Order only: preserve every selected file, duplicate, and missing-file failure.
ci_prioritize_compiler_files() {
  # Descending whole-file worker seconds from CI run 49185499534 so loadfile
  # workers start the 2-6 minute native-build and direct-host suites at t=0
  # instead of leaving them at the tail behind high-count lightweight suites.
  local -a priority=(
    tests/python/test_host_hessian_aot_cmake.py
    tests/python/test_native_stationary_graph_inventory.py
    tests/python/test_direct_lr_weighted_host.py
    tests/python/test_direct_scalar_separable_host.py
    tests/python/test_factorized_second.py
    tests/python/test_host_xc_column.py
    tests/python/test_native_stationary_shared_kernels.py
    tests/python/test_cc_native_tensor_cpu.py
    tests/python/test_uccsd_native.py
    tests/python/test_uccsd_triples_fock_response.py
    tests/python/test_cli_method_catalog_codegen.py
    tests/python/test_one_electron_g_shared_values.py
    tests/python/test_codegen_cuda_compile.py
    tests/python/test_codegen_production.py
    tests/python/test_periodic_smearing_rks.py
    tests/python/test_codegen_high_l.py
  )
  local -a ordered=()
  local -A ranked=()
  local path target
  for path in "${priority[@]}"; do
    ranked["$path"]=1
    for target in "${test_targets[@]}"; do
      if [[ "$target" == "$path" ]]; then
        ordered+=("$target")
      fi
    done
  done
  # Retain any unmeasured or newly added targets in original relative order.
  for target in "${test_targets[@]}"; do
    if [[ -z "${ranked[$target]:-}" ]]; then
      ordered+=("$target")
    fi
  done
  test_targets=("${ordered[@]}")
}
ci_prioritize_compiler_files
unset -f ci_prioritize_compiler_files
