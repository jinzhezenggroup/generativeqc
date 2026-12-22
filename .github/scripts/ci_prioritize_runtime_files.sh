#!/usr/bin/env bash
# Order only: preserve every selected file, duplicate, and missing-file failure.
ci_prioritize_runtime_files() {
  # Whole-file cost still determines startup priority after the ECP Hessian
  # module moved to ecp-forces. Keep shared fixtures local and avoid a late
  # numerical tail from xdist's default ordering by descending test count.
  local -a priority=(
    # Run 49185499534 measured 664.9s in test_second_component_schedule.py
    # (11+ minutes on one loadfile worker) and 310.8s in
    # test_host_ks_nuclear_response.py. Start the longest files first so all
    # four loadfile workers begin their heavy fixtures at t=0.
    tests/python/test_second_component_schedule.py
    tests/python/test_host_ks_nuclear_response.py
    tests/python/test_hessian_rks_directional.py
    tests/python/test_df_cc_mixed_precision.py
    tests/python/test_df_cc_native_solver.py
    tests/python/test_bulk_aot_clangxx_closure.py
    tests/python/test_periodic_pbe_rks_forces.py
    # Start the whole cold D3 curvature fixture before the ordinary queue;
    # loadfile shares its detached Hessian results without sharing live owners.
    tests/python/test_d3_public_second_order.py
    tests/python/test_uccsd_triples_response.py
    tests/python/test_native_stationary_phased_budget.py
    tests/python/test_correlation_convergence.py
    tests/python/test_ccsd_t_orbital_response.py
    tests/python/test_cc_lambda_response.py
    tests/python/test_cc_lambda_solver.py
    tests/python/test_codegen_schedules.py
    tests/python/test_df_lambda_matrix.py
    tests/python/test_cc_solver.py
    tests/python/test_uccsd_solver.py
    tests/python/test_cc_triples_response_cuda.py
    tests/python/test_cpu_hf_high_l.py
    tests/python/test_ecp_multicenter.py
    tests/python/test_cc_triples_lambda_response.py
    tests/python/test_df_rys.py
    tests/python/test_df_lambda_reduction.py
    tests/python/test_response_native_uks.py
    tests/python/test_one_electron_cpu_codegen.py
    tests/python/test_mp2_public.py
    tests/python/test_grid_policy_convergence.py
    tests/python/test_implicit_response.py
    tests/python/test_hessian_numerical.py
    tests/python/test_hessian_block.py
    tests/python/test_dft_batch.py
    tests/python/test_cuda_xc_point_contract.py
    tests/python/test_response_native_rks.py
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
  for target in "${test_targets[@]}"; do
    if [[ -z "${ranked[$target]:-}" ]]; then
      ordered+=("$target")
    fi
  done
  test_targets=("${ordered[@]}")
}
ci_prioritize_runtime_files
unset -f ci_prioritize_runtime_files
