#!/usr/bin/env bash
# Source from the CI Python test step (or directly from shell regressions).
# Required environment: GITHUB_EVENT_NAME, GENERATIVEQC_CI_SHARD.
# Outputs: test_targets, dist_mode, coverage_args, extra_args.
# Keeping this selection out of workflow YAML avoids GitHub's 21,000-character
# run-step limit without disabling or silently splitting scientific tests.
: "${GITHUB_EVENT_NAME:?}"
: "${GENERATIVEQC_CI_SHARD:?}"

extra_args=()
coverage_args=()
if [[ "${GITHUB_EVENT_NAME}" == "schedule" || "${GITHUB_EVENT_NAME}" == "workflow_dispatch" ]]; then
  coverage_args+=(--cov --cov-report="xml:coverage-python-${GENERATIVEQC_CI_SHARD}.xml")
fi
if [[ "${GITHUB_EVENT_NAME}" != "schedule" && "${GITHUB_EVENT_NAME}" != "workflow_dispatch" ]]; then
  # Retain multi-minute full-oracle qualifications on nightly/manual CI while
  # keeping representative physics and admission checks on each PR/merge group.
  extra_args+=(-m 'not ci_nightly')
  # Keep exhaustive qualification matrices on scheduled/manual CI.
  # Routine PR/master CI retains one complete CPU HF endpoint for
  # orbital-f and f-projector support, while avoiding redundant
  # spin/representation variants that dominate wall time under
  # --dist=loadfile.
  extra_args+=(
    # The complete 55-class capability report performs bounded source
    # emission for every recurrence/schedule combination and costs
    # several minutes by itself. Focused capability/emitter tests stay
    # routine; retain the exhaustive catalog sweep nightly/manual.
    --deselect
    'tests/python/test_codegen_production.py::test_codegen_capability_report_covers_catalog_and_manifest'
    --deselect
    'tests/python/test_ecp_f.py::test_f_prepared_replay_with_planned_budget[cpu]'
    --deselect
    'tests/python/test_ecp_f.py::test_f_complete_hf_energy_and_force[1-cartesian-cpu]'
    --deselect
    'tests/python/test_ecp_f.py::test_f_complete_hf_energy_and_force[0-spherical-cpu]'
    --deselect
    'tests/python/test_ecp_f.py::test_f_complete_hf_energy_and_force[1-spherical-cpu]'
    --deselect
    'tests/python/test_ecp_f_projector.py::test_f_projector_complete_hf[1-cartesian-cpu]'
    --deselect
    'tests/python/test_ecp_f_projector.py::test_f_projector_complete_hf[0-spherical-cpu]'
    --deselect
    'tests/python/test_ecp_f_projector.py::test_f_projector_complete_hf[1-spherical-cpu]'
    # Keep one direct f-shell complete-HF endpoint on routine CI.
    # The matching full projector replay is independently covered by
    # lighter projector contracts here and by the complete nightly run.
    --deselect
    'tests/python/test_ecp_f_projector.py::test_f_projector_complete_hf[0-cartesian-cpu]'
    # Correlated-gradient acceptance contains reconverged molecular
    # finite differences and larger-molecule independent references.
    # H2/small-contract coverage stays routine; broad endpoint replay
    # belongs to scheduled/manual qualification.
    # The NH3 complete RCCSD(T) analytic-gradient endpoint is a
    # separate ~4.7 minute native solve on hosted runners. H2O stays
    # routine and is shared by the component/response checks through
    # the module cache; keep NH3 for scheduled/manual qualification.
    --deselect
    'tests/python/test_ccsd_t_complete_gradient.py::test_complete_ccsdt_gradient_matches_pinned_pyscf[nh3]'
    --deselect
    'tests/python/test_cc_complete_gradient.py::test_complete_native_endpoint_matches_pinned_pyscf_gradient[ch4]'
    --deselect
    'tests/python/test_cc_complete_gradient.py::test_complete_native_endpoint_matches_pinned_pyscf_gradient[nh3]'
    # These are qualification-scale replays (roughly 1-2 minutes
    # each on hosted runners); smaller MP2/DFT/ECP/HVP contracts still
    # execute on every PR.
    --deselect
    'tests/python/test_mp2_gradient_fast.py::test_water_complete_gradient_matches_directional_finite_differences'
    --deselect
    'tests/python/test_ecp_heavy.py::test_heavy_complete_hf_and_core_bookkeeping[cpu-1-Au]'
    --deselect
    'tests/python/test_dft_complete_cpu.py::test_complete_asymmetric_water_independent_analytic[lda-rks-reference]'
    --deselect
    'tests/python/test_second_derivatives_inputs.py::test_public_hvp_arbitrary_rotation_and_bra_shell_permutation[cpu-eri]'
    --deselect
    'tests/python/test_second_derivatives_inputs.py::test_contracted_public_hvp_matches_three_step_independent_gradient_fd[cpu-False-eri]'
    # Retain one representative high-angular/range path routinely;
    # move exhaustive symbolic/long-range qualification to nightly.
    --deselect
    'tests/python/test_high_angular.py::test_g_one_electron_all_components_libcint[nuclear_attraction-angular3]'
    --deselect
    'tests/python/test_codegen_high_l.py::test_dddp_rys5_recurrence_matches_every_symbolic_component'
    --deselect
    'tests/python/test_range_separation.py::test_generated_range_values_and_all_center_derivatives_against_libcint[angular3-cpu-long_range]'
    # The module-scoped analytic Hessian fixture computes a complete
    # water Hessian before the first parametrized check. On hosted
    # runners that setup alone is ~27 minutes, so keep the H2 path
    # on routine CI and run the water qualification nightly/manual.
    --deselect
    'tests/python/test_hessian_analytic.py::test_first_order_sources_match_independent_native_derivatives[water]'
    --deselect
    'tests/python/test_hessian_analytic.py::test_reference_is_the_native_converged_state[water]'
    --deselect
    'tests/python/test_hessian_analytic.py::test_total_matches_independent_pyscf_hessian[water]'
    --deselect
    'tests/python/test_hessian_analytic.py::test_components_match_independent_finite_difference_oracle[water]'
    --deselect
    'tests/python/test_hessian_analytic.py::test_raw_total_invariants[water]'
    # Full >12-AO RKS HVP qualifications compile and evaluate the
    # complete second-order path and are too expensive for routine
    # hosted feedback. Keep the lightweight synthetic >12-AO/>4-atom
    # admission/resource contract on every PR, and run both native
    # large-domain numerical qualifications scheduled/manual.
    --deselect
    'tests/python/test_hessian_rks_directional.py::test_rks_hvp_admits_resource_bounded_domain_above_12_aos'
    --deselect
    'tests/python/test_hessian_rks_larger_multicenter.py::test_larger_multicenter_rks_hvp_matches_nonzero_gradient_difference'
    # Au resource-boundary checks remain costly even without redundant
    # finite-difference re-solves. Ordinary energy/force gates stay routine.
    --deselect
    'tests/python/test_ecp_heavy.py::test_heavy_resource_boundary_replay[cpu-0-Au]'
    --deselect
    'tests/python/test_ecp_heavy.py::test_heavy_resource_boundary_replay[cpu-1-Au]'
    # Keep one response-functional variant on routine CI; the
    # alternate LDA reconverged response remains in nightly/manual.
    --deselect
    'tests/python/test_response_native_rks.py::test_complete_solve_and_reconverged_density_response[lda-rks]'
    --deselect
    'tests/python/test_response_native_uks.py::test_solve_reconverged_spin_densities_and_recycling[lda-uks]'
    # Standard production-grid RKS/UKS endpoints remain routine.
    # The tighter-profile duplicates are qualification coverage.
    --deselect
    'tests/python/test_dft_complete_cpu.py::test_production_grid_converges_against_independent_dense_quadrature[lda-rks-tight]'
    --deselect
    'tests/python/test_dft_complete_cpu.py::test_production_grid_converges_against_independent_dense_quadrature[pbe-rks-tight]'
    --deselect
    'tests/python/test_dft_complete_cpu.py::test_production_grid_open_shell_converges_against_independent_dense_quadrature[lda-uks-tight]'
    --deselect
    'tests/python/test_dft_complete_cpu.py::test_production_grid_open_shell_converges_against_independent_dense_quadrature[pbe-uks-tight]'
    # Closed-shell SPD ECP reconverged finite differences are
    # qualification-scale on hosted runners. The two LDA-UKS
    # reconverged finite-difference cases are also ~9 minutes each.
    # Keep the much faster PBE-UKS complete-force checks plus paired
    # and budgeted ECP contracts on routine CI; run the redundant
    # RKS/LDA qualification matrix on scheduled/manual CI.
    --deselect
    'tests/python/test_ecp_spd_cartesian_cpu.py::test_spd_force_analytic_and_reconverged_fd[lda-rks]'
    --deselect
    'tests/python/test_ecp_spd_spherical_cpu.py::test_spd_force_analytic_and_reconverged_fd[lda-rks]'
    --deselect
    'tests/python/test_ecp_spd_cartesian_cpu.py::test_spd_force_analytic_and_reconverged_fd[pbe-rks]'
    --deselect
    'tests/python/test_ecp_spd_spherical_cpu.py::test_spd_force_analytic_and_reconverged_fd[pbe-rks]'
    --deselect
    'tests/python/test_ecp_spd_cartesian_cpu.py::test_spd_force_analytic_and_reconverged_fd[lda-uks]'
    --deselect
    'tests/python/test_ecp_spd_spherical_cpu.py::test_spd_force_analytic_and_reconverged_fd[lda-uks]'
  )
fi
# Keep every routine Python test on every PR, but remove the single
# 26-minute critical path by separating the known numerical/codegen
# tails. New test files land in core automatically until they become
# expensive enough to earn an explicit shard.
dist_mode=loadfile
slow_paths=(
  # This transferred supplemental qualification never had an ordinary modulo
  # slot. Exclude it before supplemental core dispatch, not after enumeration.
  tests/python/test_second_component_schedule.py
  # This supplemental suite also has no ordinary modulo slot. Its expensive
  # module fixture must be excluded here before supplemental core dispatch.
  tests/python/test_d3_public_second_order.py
  # Cold queue 43237971940: all 13 molecular Hessian cases passed but used
  # 2120 worker-seconds in core-c; uccsd-forces finished in 273 seconds.
  # Move the intact function-scoped suite to that worksteal lane, preserving
  # its supplemental no-modulo-slot semantics and all scientific assertions.
  tests/python/test_global_hybrid_molecular_hessian.py
  # Periodic bands/DOS suite (newly introduced in Phase P7): no historical core
  # modulo slot. Route to ecp-forces-a loadfile (10m43s) so heavy Diamond C and
  # H2O band suites stay off core-a..f.
  tests/python/test_periodic_bands_dos.py
  # Periodic HVP/phonons suite (newly introduced in Phase P8): no historical core
  # modulo slot. Route to compiler-heavy-a loadfile (8m18s) so heavy DFT phonon
  # checks stay off core-a..f.
  tests/python/test_periodic_phonons.py
  tests/python/test_periodic_uks.py
  tests/python/test_periodic_hse06.py
  tests/python/test_periodic_ecp_dispersion_xc.py
  tests/python/test_periodic_resources.py
  tests/python/test_periodic_r2scan_rks.py
  # Run 43221290971: the new 181-case emitted-g oracle used 133 worker
  # seconds in core-b. Keep its module fixture on the existing compiler
  # loadfile lane, without inserting a slot into ordinary core ownership.
  tests/python/test_one_electron_g_shared_values.py
  tests/python/test_cc_complete_gradient.py
  tests/python/test_cc_triples_response.py
  tests/python/test_ccsd_t_gradient_validation.py
  tests/python/test_ccsd_t_complete_gradient.py
  tests/python/test_dft_complete_cpu.py
  tests/python/test_ecp_stationary_cpu.py
  tests/python/test_ecp_public_cpu.py
  tests/python/test_ecp_f_cartesian_cpu.py
  tests/python/test_ecp_f_spherical_cpu.py
  tests/python/test_ecp_spd_cartesian_cpu.py
  tests/python/test_ecp_spd_spherical_cpu.py
  tests/python/test_ecp_stuttgart_dft.py
  tests/python/test_ecp_f.py
  tests/python/test_ecp_f_projector.py
  tests/python/test_ecp_heavy.py
  tests/python/test_mp2_gradient.py
  tests/python/test_mp2_gradient_fast.py
  tests/python/test_hessian_analytic.py
  tests/python/test_hessian_directional.py
  tests/python/test_response_operator.py
  tests/python/test_codegen_high_l.py
  tests/python/test_codegen_production.py
  tests/python/test_codegen_cuda_compile.py
  tests/python/test_codegen_autotune.py
  tests/python/test_codegen_profiles.py
  tests/python/test_d3_geometry_ir.py
  tests/python/test_d3_generated_ragged.py
  tests/python/test_high_angular.py
  tests/python/test_one_electron_derivatives.py
  tests/python/test_range_separation.py
  tests/python/test_second_derivatives_inputs.py
  # Empirically expensive routine files live in their own shard so
  # they cannot silently expand the broad core critical path.
  tests/python/test_response_native_rks.py
  tests/python/test_response_native_uks.py
  tests/python/test_mp2_public.py
  tests/python/test_ccsd_t_orbital_response.py
  tests/python/test_hessian_block.py
  tests/python/test_grid_policy_convergence.py
  tests/python/test_cc_triples_response_cuda.py
  tests/python/test_codegen_schedules.py
  tests/python/test_dft_batch.py
  tests/python/test_ecp_multicenter.py
  tests/python/test_cc_triples_lambda_response.py
  tests/python/test_cc_lambda_response.py
  tests/python/test_implicit_response.py
  tests/python/test_df_rys.py
  tests/python/test_hessian_numerical.py
  tests/python/test_one_electron_cpu_codegen.py
  tests/python/test_cc_solver.py
  tests/python/test_cc_lambda_solver.py
  # These compiler/code-generation audits dominated core-a on the
  # 2026-10-04 routine PR run (~347s derivative AOT audit, ~199s
  # deterministic ERI CPU emission, plus native CC codegen). Keep
  # them off the broad core parity split and co-locate them with the
  # existing compiler-heavy shard.
  tests/python/test_derivative_aot_audit.py
  tests/python/test_eri_cpu_codegen.py
  tests/python/test_rccsdt_native_codegen_dependencies.py
  tests/python/test_df_cc_native_codegen.py
)
# Run 38863506122 spent ~700 worker-seconds in these complete files while
# core-a timed out and runtime-heavy finished in 550 s. Transfer whole files
# to its existing loadfile workers, retaining every ordinary core modulo slot.
measured_core_runtime_paths=(
  # Run 44034488465 repeated this module-scoped native build on worksteal
  # workers while core-c timed out. Keep one complete fixture on loadfile.
  tests/python/test_host_ks_nuclear_response.py
  # Cold protected run 43767173517 exhausted core-a's test deadline while
  # these intact Hessian modules used at least 690 + 450 worker-seconds.
  # Runtime-heavy finished in 503 s. Preserve ordinary/no-slot ownership while
  # moving every case to its file-locality lane, also sharing the RKS fixture.
  tests/python/test_second_component_schedule.py
  tests/python/test_hessian_rks_directional.py
  # Protected run 43819312426 ended at 99% with two late cold copies of
  # this public-curvature fixture; one setup-dominated case took 225 s.
  # Runtime-heavy finished in 796 s. Keep all cases on its loadfile workers.
  tests/python/test_d3_public_second_order.py
  # Cold runs 40143589924 / 40145048394 exhausted core-a while this
  # intact closure audit cost 443 / 441 worker-seconds. Runtime-heavy
  # completed in 1114 / 1252 s without probe-cache hits; retain every
  # gate and the ordinary core slot on its existing file-locality lane.
  tests/python/test_bulk_aot_clangxx_closure.py
  tests/python/test_cpu_hf_high_l.py
  tests/python/test_cuda_xc_point_contract.py
  tests/python/test_uccsd_solver.py
  # PR #2827 run 40476660986: core-b timed out at 98%, while this
  # complete convergence suite used ~528 worker-seconds (two ~261s
  # independent CPU oracles). Runtime-heavy finished in 848s; preserve
  # every case and its core enumeration slot on the loadfile lane.
  tests/python/test_correlation_convergence.py
  # Move the complete DF mixed-precision module off core-a without changing
  # the original modulo slot or dropping a single numerical certificate.
  tests/python/test_df_cc_mixed_precision.py
)
# PR #1934 / run 37238512811 still left the broad core shards with
# a large measured long tail. Keep these newly measured files out of
# worksteal, but count them in the existing core parity before
# excluding them so unrelated core files do not swap owners.
rebalance_paths=(
  # Preserve the original modulo slots while transferring the complete
  # cold native Hessian builds from timed-out core-b/core-c workers.
  tests/python/test_host_ks_nuclear_hessian.py
  tests/python/test_host_hessian_aot_cmake.py
  # Queue run 42164201724 exhausted core-c with late repeated LR owner builds.
  # Compiler-heavy finished in 609 s; keep this intact module on loadfile
  # while counting its original core slot and retaining all numerical cases.
  tests/python/test_direct_lr_weighted_host.py
  # Run 40450776430 exhausted core-a twice; this intact corrected-Lambda
  # module used 269-351 s per worker while uccsd-forces finished in 559 s.
  # Preserve its ordinary core slot and all cases on existing worksteal workers.
  tests/python/test_uccsd_t_lambda.py
  # Runs 49187196707 / 49189662175 / 49222957582 exhausted the 35-minute core
  # cap whenever core-b or core-c inherited test_wb97x_hessian.py (604s + 184s
  # + 43s = 831s + ~330 cold JIT links). Preserve its ordinary core modulo slot
  # and move this intact function-scoped wB97X Hessian suite to the existing
  # uccsd-forces worksteal lane alongside test_wb97mv_hessian.py.
  tests/python/test_wb97x_hessian.py
  "${measured_core_runtime_paths[@]}"
  # Run 41174408456 completed runtime-heavy's assertions in 1810 s, just
  # beyond its unchanged 1800 s ceiling. Keep the ECP Hessian core slot
  # while transferring its intact 585-worker-second module to ecp-forces,
  # whose whole Python step completed in 973 s in that same run.
  tests/python/test_wb97mv_ecp_hessian.py
  # Run 39351749228 reached minute 28 before the final tight VV10 case.
  # Preserve the core modulo slot, but transfer the complete endpoint file
  # to posthf (838 s in the same run) with whole-file fixture ownership.
  tests/python/test_treutler_endpoints.py
  # Run 39266084600 reached the 30-minute core-b cap in this module's
  # late shared-emitter setup. Retain its modulo slot, but keep the whole
  # module and fixture on the existing loadfile lane (1235 s that run).
  tests/python/test_df_shell_units.py
  # The complete CBS module took 309-329 s in recent CI. Keep its core
  # slot, but transfer all cases and shared fixtures to posthf loadfile;
  # run 38996287111 posthf finished its Python step in 1112 s.
  tests/python/test_ccsdt_cbs_native.py
  tests/python/test_df_cc_native_solver.py
  tests/python/test_df_lambda_matrix.py
  tests/python/test_df_lambda_reduction.py
  tests/python/test_xc_retirement.py
  tests/python/test_stationary_cooperative_kernel_host.py
  tests/python/test_hessian_reference.py
  tests/python/test_hessian_hvp.py
  tests/python/test_ecp_halogen_dft.py
  # PR #2163 hit the routine cap twice. These compiler/native probes
  # accounted for ~898 worker-seconds in run 37954793838. Transfer
  # whole files to loadfile without changing unrelated core parity.
  tests/python/test_native_contraction_binding.py
  tests/python/test_rccsd_arena_liveness.py
  tests/python/test_cc_cuda_scalar_reduction_codegen.py
  tests/python/test_rccsd_response_admission.py
  tests/python/test_rccsd_iteration_reuse.py
  tests/python/test_stationary_cuda_lowering.py
  tests/python/test_rccsdt_native_triples_response_owner.py
  tests/python/test_becke_normalize_cooperative.py
  tests/python/test_rccsd_numeric_capacity.py
  tests/python/test_stationary_aot_generation.py
  tests/python/test_cc_shared_iteration_driver.py
  tests/python/test_rccsd_codegen_no_numpy.py
  tests/python/test_dft_mp_v1_capacity.py
  tests/python/test_df_lambda_frontier.py
  # PR #2827 run 40476660986: the stationary phase-budget matrix
  # consumed ~768 worker-seconds across core-b workers (1627 results).
  # Its original compiler-heavy owner later timed out twice in run
  # 40719097332. This intact matrix used ~811 worker-seconds there;
  # runtime-heavy finished in 864 s. Keep every case and the core slot
  # while transferring its shared fixtures to that existing loadfile lane.
  tests/python/test_native_stationary_phased_budget.py
  # Measured full Libxc force lifecycles took ~108 s each in run
  # 38113859405. Count this file in core parity before transferring
  # it, so no unrelated file changes owners as the long tail moves.
  tests/python/test_libxc_automatic_forces.py
  # The complete mixed-RSH force module added ~916-1016 worker-seconds
  # in runs 38121450095/38121385355. Keep its core parity slot while
  # moving the whole matrix to the existing force workers.
  tests/python/test_mixed_rsh_df_forces.py
  # PR #2329 / run 38196621228 timed out after 30 minutes with a
  # late UCCSD tail. Keep every case, but preserve these files' core
  # parity slots while moving complete owners to file-locality shards.
  tests/python/test_uccsd_lambda.py
  tests/python/test_uccsd_t_owner.py
  tests/python/test_uccsd_physical_response.py
  tests/python/test_uccsd_triples_response.py
  # The 2026-10-12 full-Fock CI still left a late corrected-Lambda tail.
  # Transfer these bounded complete native files to the compiler lane;
  # keep their core slots so every unrelated file retains its owner.
  tests/python/test_cc_native_tensor_cpu.py
  tests/python/test_uccsd_native.py
  # Make room for complete corrected forces on parallel core-b workers.
  # Keep the full-Fock file's original core slot before its bounded
  # complete-file transfer to the existing compiler lane.
  tests/python/test_uccsd_triples_fock_response.py
  # The observed complete UCCSD / corrected UCCSD(T) gradient suites took
  # 150-309s per numerical case on PR #2362. Preserve their historical core
  # modulo slots while routing both full files to one parallel worksteal job.
  tests/python/test_uccsd_gradient.py
  tests/python/test_uccsd_t_gradient.py
  # PR coverage runs 39134220090 / 39147166839 left core-a at its 30-minute
  # cap while the intact RKS Hessian HVP took 1540-1561 s. Keep its modulo
  # slot, but use the existing lighter force lane with early fresh startup.
  tests/python/test_wb97mv_hessian.py
  # Run 47252638107 measured core-b at 32.0m (6952 CPU-s) and core-c at 29.6m
  # (6636 CPU-s) while ecp-forces (8.8m / 1700 CPU-s), uccsd-forces (10.7m /
  # 2497 CPU-s), compiler-heavy (11.6m / 2505 CPU-s), and posthf (14.0m /
  # 2912 CPU-s) had substantial spare capacity. Transfer intact files while
  # preserving all core modulo slots and zero deselections; module-scoped
  # fixtures move from worksteal to loadfile to eliminate duplicate setup.
  tests/python/test_global_hybrid_public_hessian.py
  tests/python/test_global_hybrid_uks_hessian.py
  tests/python/test_wb97mv_uks_hessian.py
  tests/python/test_analytic_ecp_uks_hessian.py
  tests/python/test_r1_native_forces.py
  tests/python/test_stationary_rsh_cpu.py
  tests/python/test_host_xc_curvature.py
  tests/python/test_cli_method_catalog_codegen.py
  tests/python/test_native_stationary_shared_kernels.py
  tests/python/test_factorized_second.py
  tests/python/test_native_stationary_graph_inventory.py
  tests/python/test_host_gga_ordered.py
  tests/python/test_range_separated_df.py
  # PR #3543 post-#3527 run 47309496043 measured core-a at 22m07s (4653 CPU-s)
  # and core-c at 19m31s (4013 CPU-s) while ecp-forces finished in 11m09s
  # (2133 CPU-s) and compiler-heavy in 15m06s (3158 CPU-s). Transfer intact
  # files while preserving all core modulo slots and zero deselections so all
  # eight Python shards sit within ~3295-3552 CPU-s (~15-16.5m).
  tests/python/test_cpu_ityh_range_forces.py
  tests/python/test_native_cpu_semilocal_hessian.py
  tests/python/test_df_rys_shell.py
  tests/python/test_cbs_ecp_native.py
  tests/python/test_direct_scalar_separable_host.py
  tests/python/test_host_xc_column.py
  tests/python/test_pbe_subnormal_ratio.py
  tests/python/test_native_uks_forces.py
  tests/python/test_native_ecp_column.py
  tests/python/test_wb97mv_df_hessian.py
  # PR #3810 run 50998641312 exhausted core-a (kpoints + smearing with 3x
  # worksteal fixture duplication), while posthf-b and compiler-heavy-b had
  # ample loadfile capacity. Preserve all core modulo slots and all numerical
  # gates while keeping module-scoped periodic fixtures local on loadfile
  # workers. Function-scoped test_periodic_r2scan_rks.py and
  # test_periodic_pbe_rks_forces.py stay on their core worksteal lanes with
  # fresh-frontier priority so 4 workers run their heavy Diamond FD cases at
  # t=0 instead of serially on one loadfile worker.
  tests/python/test_periodic_kpoints_rks.py
  tests/python/test_periodic_smearing_rks.py
)
if [[ "$GITHUB_EVENT_NAME" == "schedule" || "$GITHUB_EVENT_NAME" == "workflow_dispatch" ]]; then
  # Preserve every other core file's parity while moving WB97M-V.
  rebalance_paths+=(tests/python/test_wb97mv_complete.py)
fi
# Full-nightly Hessian work belongs with the existing file-locality shard,
# not alongside all complete correlated gradients in posthf.
nightly_hessian_paths=(
  tests/python/test_hessian_analytic.py
  tests/python/test_hessian_directional.py
  tests/python/test_hessian_reference.py
  tests/python/test_hessian_hvp.py
)
# The 2026-10-11 PR runs 38123715559, 38122305131, 38122713965,
# and 38121450095 identify a repeatable expensive core-file tail.
# Spread the nine costliest modules into distinct owner groups. These
# originally totaled about 0.7k observed worker-seconds per group. Later
# dedicated-shard transfers take precedence over these historical core pins.
# Keep all scientific tests and all existing nightly-only qualifications.
# Dedicated UCCSD force and corrected-Lambda tests use the existing force lane.
core_hotspots_a=(
  # Historical pins retain ordinary modulo slots. Dedicated complete-file
  # transfers above take precedence over these earlier core owners.
  tests/python/test_wb97mv_hessian.py
  tests/python/test_mixed_rsh_df_forces.py
  # Keep complete high-angular HF parallel with its original core slot;
  # the native TensorIR CPU file now has a dedicated compiler transfer.
  tests/python/test_cpu_hf_high_l.py
  # After complete gradients moved to uccsd-forces, core-a/core-b have
  # capacity again. Keep these measured modules on their original owners:
  # moving all six to core-c overloaded it in run 38268849163. Explicit
  # pins also prevent unrelated filename insertions from moving them back.
  tests/python/test_cuda_xc_point_contract.py
  tests/python/test_uccsd_solver.py
  tests/python/test_cc_triples_tiles.py
  # Merge queue run 46213897120 measured 388 worker-seconds from this
  # module in core-b, which later timed out in runs 46216623085 and
  # 46218022615. Move the whole file to core-a without removing its slot.
  tests/python/test_host_nuclear_integrals.py
)
core_hotspots_b=(
  # After precision/defaults integration, run 41183809495 exhausted core-a
  # with all workers active and no failed reports. These intact modules used
  # at least 624 + 291 worker-seconds; core-b's test step finished in 975 s.
  # Preserve ordinary modulo slots and every case on the existing worksteal
  # workers while moving the two measured owners to that lighter lane.
  tests/python/test_native_stationary_shared_kernels.py
  tests/python/test_native_stationary_cuda_binding.py
  # Run 40127914199 completed core-c tests at 1798.9s. Moving these
  # intact ~477-worker-second modules to core-a then exhausted its cold
  # corrected-Lambda lane in run 40135163162; core-b finished in 14m37s.
  # Convergence now has a loadfile owner; keep the remaining stable
  # core-b pins and all existing fresh-priority owners.
  tests/python/test_cpu_semilocal_force_contract.py
  tests/python/test_wb97mv_uks_hessian.py
  # The added restricted-CUDA test shifted this complete response file
  # into core-c's corrected-Lambda tail. Retain parallel core-b ownership
  # and its original enumeration slot; all cases stay selected.
  tests/python/test_uccsd_response.py
  tests/python/test_df_lambda_frontier.py
  tests/python/test_df_triples_distinct_moments.py
  tests/python/test_df_lambda_matrix_audit.py
  tests/python/test_df_lambda_mixed_precision.py
  tests/python/test_df_occupied_triples.py
)
core_hotspots_c=(
  # PR #2967 run 41699527342: core-a ran tests in 941.5 s, core-c in
  # 597.6 s. Move two intact CPU oracles (129.6 s integral AD,
  # 96.2 s DF Lambda codegen at the measured longest-case level) to
  # core-c without changing their core enumeration slots or test selection.
  # Earlier core-c overloads were on different CI inventories; let live
  # CI reject this measured rebalance if the critical path shifts back.
  tests/python/test_integral_autodiff.py
  tests/python/test_df_lambda_core_reuse.py
  # Runs 40096730696 / 40100233070 exhausted core-a while core-c
  # finished in 19m16s / 25m46s. Preserve this complete ~250-worker-second
  # module and its ordinary slot; only give it a stable lighter owner.
  tests/python/test_range_separated_df.py
  # Run 39908441593 exhausted core-b at 99% while core-c finished in
  # 15m48s. Keep the queue census here and retain its ordinary slot.
  tests/python/test_direct_exchange_queue.py
  # Keep the complete order-five probe independent of corrected Lambda.
  tests/python/test_cc_canonical_denominators.py
  tests/python/test_direct_order5_sources.py
  # The same queue measured 515 worker-seconds for this fresh UKS suite
  # in core-b. Its opted-in worker priority follows it to core-c.
  tests/python/test_global_hybrid_uks_hessian.py
)
case "${GENERATIVEQC_CI_SHARD}" in
  core-a|core-b|core-c|core-d|core-e|core-f)
    # Whole-file six-way routing keeps module setup ownership intact while
    # halving core wall time versus the former three-way split.
    # Count transferred/nightly-only files before excluding them, so an
    # unrelated test never changes its owner between routine and nightly.
    dist_mode=worksteal
    declare -A slow_lookup=()
    for path in "${slow_paths[@]}"; do
      slow_lookup["${path}"]=1
    done
    declare -A rebalance_lookup=()
    for path in "${rebalance_paths[@]}"; do
      rebalance_lookup["${path}"]=1
    done
    declare -A pinned_core_owner=()
    _pin_i=0
    for path in "${core_hotspots_a[@]}"; do
      pinned_core_owner["${path}"]=$(( (_pin_i % 2) * 3 + 0 ))
      ((_pin_i += 1))
    done
    _pin_i=0
    for path in "${core_hotspots_b[@]}"; do
      pinned_core_owner["${path}"]=$(( (_pin_i % 2) * 3 + 1 ))
      ((_pin_i += 1))
    done
    _pin_i=0
    for path in "${core_hotspots_c[@]}"; do
      pinned_core_owner["${path}"]=$(( (_pin_i % 2) * 3 + 2 ))
      ((_pin_i += 1))
    done
    # These new qualification files have no historical modulo slot. Route
    # them across the six core buckets without advancing the ordinary index.
    declare -A supplemental_core_owner=(
      [tests/python/test_aot_policy_dimensions.py]=0
      [tests/python/test_cuda_aot_compile_evidence.py]=1
      [tests/python/test_cuda_aot_global_promotion.py]=3
      [tests/python/test_ao_response_ad.py]=0
      [tests/python/test_classical_derivative_codegen.py]=1
      [tests/python/test_cosx_scalar_ad.py]=2
      [tests/python/test_density_bilinear_ad.py]=3
      [tests/python/test_gfn2_origin_shift.py]=4
      [tests/python/test_integral_scalar_ad.py]=5
      [tests/python/test_nuclear_runtime_codegen_cuda.py]=0
      [tests/python/test_quadrature_ad.py]=1
      [tests/python/test_scalar_graph_ad.py]=2
      [tests/python/test_composite_integral_weights.py]=5
      [tests/python/test_d3_public_second_order.py]=3
      [tests/python/test_eri_symmetry.py]=0
      [tests/python/test_factorized_host.py]=4
      [tests/python/test_global_hybrid_grid_second_order.py]=3
      [tests/python/test_global_hybrid_hessian_lifecycle.py]=4
      # MLIP bilinear_spline_scatter + SeA/MACE/NEP frontend tests: route to core-b
      # without shifting historical modulo-6 core bucket assignments.
      [tests/python/test_mlip_bilinear_scatter_and_frontends.py]=1
      # DPA3/HARP MLIP tracing & HVP parity test: route to core-b (~8m baseline)
      # without shifting historical modulo-6 core bucket assignments.
      [tests/python/test_mlip_dpa3_harp.py]=1
      [tests/python/test_native_semilocal_grid_second_order.py]=5
      [tests/python/test_orbital_gap_preconditioner.py]=2
      # PR #3841 runs 51776361992 (attempts 1 & 2) timed out uccsd-forces at 35m
      # while core-c finished in 9m24s. test_periodic_cpks_dfpt.py is function-scoped
      # with no module fixtures; route to core-c worksteal with fresh-frontier priority
      # so both uccsd-forces and core-c finish with wide headroom.
      [tests/python/test_periodic_cpks_dfpt.py]=2
      # Merge queue runs 51040077926 and 51050779754 timed out uccsd-forces at
      # 35m while core-a finished in 9m24s. All 12 periodic hybrid FD cases are
      # function-scoped with no module fixtures; route to core-a worksteal with
      # fresh-frontier priority so four workers finish them in ~5m (keeping
      # core-e free for test_periodic_r2scan_rks.py).
      [tests/python/test_periodic_hybrid_rks.py]=0
      # Periodic fixed-cell and variable-cell optimization (P3.4): no
      # historical core modulo slot. Route to core-f (9m baseline) without
      # shifting ordinary core buckets.
      [tests/python/test_periodic_cell_optimization.py]=5
      [tests/python/test_second_component_schedule.py]=0
      [tests/python/test_spherical_global_hybrid_basis.py]=1
      [tests/python/test_stationary_one_center_integrals.py]=5
    )
    # Keep the remaining function-scoped UKS HVP early.
    # The intact RKS Hessian suite now starts on the existing force lane.
    fresh_frontier_paths=(
      tests/python/test_wb97mv_uks_hessian.py
      tests/python/test_global_hybrid_ecp_hessian.py
      tests/python/test_global_hybrid_public_hessian.py
      tests/python/test_global_hybrid_uks_hessian.py
      tests/python/test_direct_order5_sources.py
      tests/python/test_periodic_cpks_dfpt.py
      tests/python/test_periodic_hybrid_rks.py
      tests/python/test_periodic_pbe_rks_forces.py
      tests/python/test_periodic_r2scan_rks.py
    )
    case "${GENERATIVEQC_CI_SHARD}" in
      core-a) target_bucket=0 ;;
      core-b) target_bucket=1 ;;
      core-c) target_bucket=2 ;;
      core-d) target_bucket=3 ;;
      core-e) target_bucket=4 ;;
      core-f) target_bucket=5 ;;
    esac
    test_targets=()
    declare -A selected_core=()
    core_index=0
    while IFS= read -r path; do
      if [[ -n "${slow_lookup[${path}]:-}" ]]; then
        continue
      fi
      if [[ -n "${supplemental_core_owner[${path}]:-}" ]]; then
        if (( supplemental_core_owner["${path}"] == target_bucket )); then
          test_targets+=("${path}")
          selected_core["${path}"]=1
        fi
        continue
      fi
      current_index="${core_index}"
      ((core_index += 1))
      if [[ -n "${rebalance_lookup[${path}]:-}" ]]; then
        continue
      fi
      owner=$(( current_index % 6 ))
      if [[ -n "${pinned_core_owner[${path}]:-}" ]]; then
        owner="${pinned_core_owner[${path}]}"
      fi
      if (( owner == target_bucket )); then
        test_targets+=("${path}")
        selected_core["${path}"]=1
      fi
    done < <(git ls-files tests/python | grep -E '(^|/)test_[^/]*\.py$' | LC_ALL=C sort)
    if (( ${#test_targets[@]} == 0 )); then
      echo "::error::core shard selected no tests"
      exit 2
    fi
    # Metadata changes only the final collection order. Seed fresh cases in
    # each contiguous worksteal queue instead of concentrating them in one
    # frontloaded file; never admit an unselected/absent future suite.
    fresh_frontier_args=()
    for path in "${fresh_frontier_paths[@]}"; do
      if [[ -n "${selected_core[${path}]:-}" ]]; then
        fresh_frontier_args+=("--ci-fresh-priority=${path}")
      fi
    done
    if (( ${#fresh_frontier_args[@]} > 0 )); then
      extra_args+=(-p tools.pytest_ci_fresh_frontier "${fresh_frontier_args[@]}")
    fi
    ;;
  uccsd-forces)
    # One additional runner, not two: move the two measured 21-29 minute
    # force/gradient tails out of the broad core queues without removing a
    # single molecular oracle, independent finite difference, or failure gate.
    # Each test is function-scoped, so worksteal (not loadfile) parallelizes
    # these multi-minute complete-oracle parameterizations across four workers.
    # The intact RKS Hessian suite shares this existing lighter lane. Put it
    # first so its long water HVP starts before the complete force matrices;
    # worksteal keeps their independent function-scoped cases parallel.
    # Molecular curvature follows RKS before the force matrices, retaining
    # fresh function-scoped cases across the same four worker frontiers.
    # Corrected Lambda retains its fresh priority without sharing function fixtures.
    dist_mode=worksteal
    test_targets=()
    force_priorities=()
    # Start test_periodic_r2scan_rks first so its ~13-26m distorted_diamond_c_etb
    # case begins at t=0 on one worksteal worker instead of queuing behind the
    # molecular Hessian/force suites and exceeding the 35-minute shard budget.
    for path in \
      tests/python/test_periodic_r2scan_rks.py \
      tests/python/test_wb97x_hessian.py \
      tests/python/test_wb97mv_hessian.py \
      tests/python/test_global_hybrid_molecular_hessian.py \
      tests/python/test_global_hybrid_uks_hessian.py \
      tests/python/test_global_hybrid_public_hessian.py \
      tests/python/test_uccsd_gradient.py \
      tests/python/test_uccsd_t_gradient.py \
      tests/python/test_uccsd_t_lambda.py; do
      # Select tracked files even when missing on disk, to fail closed; avoid
      # inventing future files on pre-merge branches or synthetic inventories.
      if git ls-files --error-unmatch -- "$path" >/dev/null 2>&1; then
        test_targets+=("$path")
        force_priorities+=("--ci-fresh-priority=$path")
      fi
    done
    if (( ${#force_priorities[@]} > 0 )); then
      extra_args+=(-p tools.pytest_ci_fresh_frontier "${force_priorities[@]}")
    fi
    ;;
  runtime-heavy)
    # Keep file-scoped/module-scoped expensive fixtures on one worker.
    # worksteal can duplicate those setups across workers and inflate
    # wall time even when the collected test count barely changes.
    dist_mode=loadfile
    test_targets=(
      tests/python/test_response_native_rks.py
      tests/python/test_response_native_uks.py
      tests/python/test_mp2_public.py
      tests/python/test_ccsd_t_orbital_response.py
      tests/python/test_hessian_block.py
      tests/python/test_grid_policy_convergence.py
      tests/python/test_cc_triples_response_cuda.py
      tests/python/test_codegen_schedules.py
      tests/python/test_dft_batch.py
      tests/python/test_ecp_multicenter.py
      tests/python/test_cc_triples_lambda_response.py
      tests/python/test_cc_lambda_response.py
      tests/python/test_implicit_response.py
      tests/python/test_df_rys.py
      tests/python/test_hessian_numerical.py
      tests/python/test_one_electron_cpu_codegen.py
      tests/python/test_cc_solver.py
      tests/python/test_cc_lambda_solver.py
      # Keep the module-scoped native solver probe on one worker:
      # worksteal repeated its ~131-160 s setup across four workers.
      tests/python/test_df_cc_native_solver.py
      tests/python/test_df_lambda_matrix.py
      tests/python/test_df_lambda_reduction.py
    )
    # Tracked missing files stay selected and fail closed in pytest; absent
    # future files and untracked local probes cannot enter the owner inventory.
    for path in \
      tests/python/test_uccsd_triples_response.py \
      tests/python/test_native_stationary_phased_budget.py \
      "${measured_core_runtime_paths[@]}"; do
      if git ls-files --error-unmatch -- "$path" >/dev/null 2>&1; then
        test_targets+=("$path")
      fi
    done
    ;;
  posthf-a)
    test_targets=(
      tests/python/test_cc_complete_gradient.py
      tests/python/test_ccsd_t_gradient_validation.py
      tests/python/test_dft_complete_cpu.py
      tests/python/test_ecp_f.py
      tests/python/test_ecp_heavy.py
      tests/python/test_mp2_gradient_fast.py
      tests/python/test_hessian_directional.py
      tests/python/test_hessian_reference.py
    )
    for path in \
      tests/python/test_host_ks_nuclear_hessian.py \
      tests/python/test_ccsdt_cbs_native.py \
      tests/python/test_uccsd_t_owner.py \
      tests/python/test_host_gga_ordered.py \
      tests/python/test_periodic_uks.py \
      tests/python/test_periodic_resources.py; do
      if git ls-files --error-unmatch -- "$path" >/dev/null 2>&1; then
        test_targets+=("$path")
      fi
    done
    ;;
  posthf-b)
    test_targets=(
      tests/python/test_cc_triples_response.py
      tests/python/test_ccsd_t_complete_gradient.py
      tests/python/test_ecp_stationary_cpu.py
      tests/python/test_ecp_f_projector.py
      tests/python/test_mp2_gradient.py
      tests/python/test_hessian_analytic.py
      tests/python/test_response_operator.py
      tests/python/test_hessian_hvp.py
    )
    for path in \
      tests/python/test_periodic_kpoints_rks.py \
      tests/python/test_treutler_endpoints.py \
      tests/python/test_uccsd_lambda.py \
      tests/python/test_uccsd_physical_response.py \
      tests/python/test_range_separated_df.py; do
      if git ls-files --error-unmatch -- "$path" >/dev/null 2>&1; then
        test_targets+=("$path")
      fi
    done
    ;;
  ecp-forces-a)
    # Split ecp-forces into two balanced loadfile shards so the heaviest
    # open-shell wB97M-V and analytic-ECP Hessian suites start in parallel.
    test_targets=(
      tests/python/test_ecp_f_spherical_cpu.py
      tests/python/test_ecp_public_cpu.py
      tests/python/test_ecp_spd_cartesian_cpu.py
      tests/python/test_ecp_stuttgart_dft.py
    )
    for path in \
      tests/python/test_wb97mv_uks_hessian.py \
      tests/python/test_mixed_rsh_df_forces.py \
      tests/python/test_periodic_bands_dos.py \
      tests/python/test_r1_native_forces.py \
      tests/python/test_host_xc_curvature.py \
      tests/python/test_cpu_ityh_range_forces.py \
      tests/python/test_native_cpu_semilocal_hessian.py \
      tests/python/test_cbs_ecp_native.py \
      tests/python/test_native_ecp_column.py; do
      if git ls-files --error-unmatch -- "$path" >/dev/null 2>&1; then
        test_targets+=("$path")
      fi
    done
    ;;
  ecp-forces-b)
    test_targets=(
      tests/python/test_ecp_f_cartesian_cpu.py
      tests/python/test_ecp_spd_spherical_cpu.py
      tests/python/test_ecp_halogen_dft.py
    )
    for path in \
      tests/python/test_wb97mv_ecp_hessian.py \
      tests/python/test_analytic_ecp_uks_hessian.py \
      tests/python/test_libxc_automatic_forces.py \
      tests/python/test_df_shell_units.py \
      tests/python/test_stationary_rsh_cpu.py \
      tests/python/test_pbe_subnormal_ratio.py \
      tests/python/test_df_rys_shell.py \
      tests/python/test_native_uks_forces.py \
      tests/python/test_wb97mv_df_hessian.py \
      tests/python/test_periodic_ecp_dispersion_xc.py; do
      if git ls-files --error-unmatch -- "$path" >/dev/null 2>&1; then
        test_targets+=("$path")
      fi
    done
    ;;
  compiler-heavy-a)
    test_targets=(
      tests/python/test_codegen_high_l.py
      tests/python/test_codegen_cuda_compile.py
      tests/python/test_codegen_profiles.py
      tests/python/test_d3_generated_ragged.py
      tests/python/test_one_electron_derivatives.py
      tests/python/test_second_derivatives_inputs.py
      tests/python/test_eri_cpu_codegen.py
      tests/python/test_df_cc_native_codegen.py
      tests/python/test_stationary_cooperative_kernel_host.py
      tests/python/test_rccsd_arena_liveness.py
      tests/python/test_rccsd_response_admission.py
      tests/python/test_stationary_cuda_lowering.py
      tests/python/test_becke_normalize_cooperative.py
      tests/python/test_stationary_aot_generation.py
      tests/python/test_rccsd_codegen_no_numpy.py
      tests/python/test_df_lambda_frontier.py
    )
    if git ls-files --error-unmatch -- tests/python/test_one_electron_g_shared_values.py >/dev/null 2>&1; then
      test_targets+=(tests/python/test_one_electron_g_shared_values.py)
    fi
    for path in \
      tests/python/test_host_hessian_aot_cmake.py \
      tests/python/test_direct_lr_weighted_host.py \
      tests/python/test_factorized_second.py \
      tests/python/test_native_stationary_shared_kernels.py \
      tests/python/test_uccsd_native.py \
      tests/python/test_cli_method_catalog_codegen.py \
      tests/python/test_periodic_phonons.py \
      tests/python/test_periodic_hse06.py; do
      if git ls-files --error-unmatch -- "$path" >/dev/null 2>&1; then
        test_targets+=("$path")
      fi
    done
    ;;
  compiler-heavy-b)
    test_targets=(
      tests/python/test_codegen_production.py
      tests/python/test_codegen_autotune.py
      tests/python/test_d3_geometry_ir.py
      tests/python/test_high_angular.py
      tests/python/test_range_separation.py
      tests/python/test_derivative_aot_audit.py
      tests/python/test_rccsdt_native_codegen_dependencies.py
      tests/python/test_xc_retirement.py
      tests/python/test_native_contraction_binding.py
      tests/python/test_cc_cuda_scalar_reduction_codegen.py
      tests/python/test_rccsd_iteration_reuse.py
      tests/python/test_rccsdt_native_triples_response_owner.py
      tests/python/test_rccsd_numeric_capacity.py
      tests/python/test_cc_shared_iteration_driver.py
      tests/python/test_dft_mp_v1_capacity.py
    )
    for path in \
      tests/python/test_native_stationary_graph_inventory.py \
      tests/python/test_direct_scalar_separable_host.py \
      tests/python/test_host_xc_column.py \
      tests/python/test_cc_native_tensor_cpu.py \
      tests/python/test_uccsd_triples_fock_response.py \
      tests/python/test_periodic_smearing_rks.py; do
      if git ls-files --error-unmatch -- "$path" >/dev/null 2>&1; then
        test_targets+=("$path")
      fi
    done
    if [[ "$GITHUB_EVENT_NAME" == "schedule" || "$GITHUB_EVENT_NAME" == "workflow_dispatch" ]]; then
      test_targets+=(tests/python/test_wb97mv_complete.py)
    fi
    ;;
  *)
    echo "::error::unknown Python shard: ${GENERATIVEQC_CI_SHARD}"
    exit 2
    ;;
esac

if [[ "${GITHUB_EVENT_NAME}" == "schedule" || "${GITHUB_EVENT_NAME}" == "workflow_dispatch" ]]; then
  case "${GENERATIVEQC_CI_SHARD}" in
    runtime-heavy)
      # Preserve one worker per complete Hessian module fixture.
      test_targets+=("${nightly_hessian_paths[@]}")
      ;;
    posthf-a|posthf-b)
      declare -A nightly_hessian_lookup=()
      for path in "${nightly_hessian_paths[@]}"; do
        nightly_hessian_lookup["${path}"]=1
      done
      kept_targets=()
      for path in "${test_targets[@]}"; do
        if [[ -z "${nightly_hessian_lookup[${path}]:-}" ]]; then
          kept_targets+=("${path}")
        fi
      done
      test_targets=("${kept_targets[@]}")
      ;;
  esac
fi

if [[ ( "${GENERATIVEQC_CI_SHARD}" == "posthf-a" || "${GENERATIVEQC_CI_SHARD}" == "posthf-b" ) && "${GITHUB_EVENT_NAME}" != "schedule" && "${GITHUB_EVENT_NAME}" != "workflow_dispatch" ]]; then
  # Keep whole-file fixtures local, but start measured expensive files first.
  # xdist >=3.8 otherwise replaces collection order with descending test count.
  source "${BASH_SOURCE[0]%/*}/ci_prioritize_posthf_files.sh"
  extra_args+=(--no-loadscope-reorder)
fi

if [[ "${GENERATIVEQC_CI_SHARD}" == "runtime-heavy" && "${GITHUB_EVENT_NAME}" != "schedule" && "${GITHUB_EVENT_NAME}" != "workflow_dispatch" ]]; then
  # Keep complete shared fixtures local, but schedule measured slow files before
  # small test counts leave an expensive numerical tail on the final worker.
  source "${BASH_SOURCE[0]%/*}/ci_prioritize_runtime_files.sh"
  extra_args+=(--no-loadscope-reorder)
fi

if [[ ( "${GENERATIVEQC_CI_SHARD}" == "ecp-forces-a" || "${GENERATIVEQC_CI_SHARD}" == "ecp-forces-b" ) && "${GITHUB_EVENT_NAME}" != "schedule" && "${GITHUB_EVENT_NAME}" != "workflow_dispatch" ]]; then
  # Start the measured f-force representation owners immediately instead of
  # ranking cheap, high-count files first. Preserve each complete wrapper
  # file and all cases; no fixtures or scientific gates are split.
  extra_args+=(--no-loadscope-reorder)
fi

if [[ ( "${GENERATIVEQC_CI_SHARD}" == "compiler-heavy-a" || "${GENERATIVEQC_CI_SHARD}" == "compiler-heavy-b" ) && "${GITHUB_EVENT_NAME}" != "schedule" && "${GITHUB_EVENT_NAME}" != "workflow_dispatch" ]]; then
  # Keep whole-file module fixtures local under loadfile, while launching the
  # measured 2-6 minute codegen/host-Hessian owners immediately rather than
  # letting xdist rank cheap high-count files ahead of them.
  source "${BASH_SOURCE[0]%/*}/ci_prioritize_compiler_files.sh"
  extra_args+=(--no-loadscope-reorder)
fi
