#pragma once

#include <cstddef>
#include <cstdint>

#include "generativeqc/generativeqc.h"

/** Private ctypes bridge for #163; deliberately absent from the installed API.
 * A snapshot owns its token and arrays, but borrows no calculation pointer.
 * Reads/checks require a live batch and compare its current #162 token. */
struct generativeqc_ks_snapshot;
struct generativeqc_ks_xc_response;
struct generativeqc_nonlocal_cuda_force;
struct generativeqc_fock_plan;

/** Private versioned scalar controls for the native resident CPKS endpoint.
 * Host workspace and complete owned device capacity are independent budgets. */
struct generativeqc_ks_response_controls {
  std::uint64_t struct_size;
  double rtol, atol, breakdown_tolerance, stagnation_tolerance;
  std::uint64_t restart, max_iterations, max_workspace_bytes, reorthogonalize;
  std::uint64_t true_residual_every, stagnation_window;
};
namespace generativeqc::dft {
struct GridTaskView;
}

extern "C" {
/** Solve one authenticated closed-shell CPKS RHS in native resident GMRES.
 * No AO matrix or Krylov vector is transferred during iteration. The only
 * dimension-sized result transfer is final publication. Work has ten entries:
 * solver status/iterations/restarts/actions, host workspace, owned device bytes,
 * H2D bytes, D2H bytes, synchronizations and BLAS calls. Residual has two entries.
 * A host-workspace refusal publishes diagnostics but leaves solution untouched;
 * other failures publish neither solution nor diagnostics. */
generativeqc_status generativeqc_ks_response_solve_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    generativeqc_ks_xc_response* response, generativeqc_fock_plan* fock,
    const generativeqc_ks_response_controls* controls, const double* rhs, std::size_t count,
    const double* guess, std::size_t guess_count, std::size_t device_budget_bytes, double* solution,
    std::size_t solution_count, double* residual, std::size_t residual_count, std::uint64_t* work,
    std::size_t work_count);

/** Private, explicitly partial #2151 native single-system derivative bridge.
 * Only a successfully executed prepared KS calculation with a current verified
 * final state may provide source-major [H', Pulay, J', K'] +dE/dR blocks.
 * Source size is exactly 4*3*Natom doubles; work has exactly nine uint64 slots.
 * CPU DF, qualified CPU Direct PBE/PBE0 and qualified CUDA DF/Direct are admitted;
 * ECP/range/nonlocal/dispersion domains fail closed. Caller output is unchanged on
 * failure. XC/Becke/nuclear terms are absent; this is NOT an analytic force.
 * CPU Direct work[3] counts owned source/weight numeric capacity, excluding
 * recurrence scratch, allocator overhead and the retained SCF owner. */
generativeqc_status generativeqc_ks_calculation_integral_sources_v1(
    generativeqc_calculation* calculation, double* values, std::size_t count,
    std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count);

generativeqc_status generativeqc_ks_snapshot_create_v1(generativeqc_batch* batch, std::size_t index,
                                                       generativeqc_ks_snapshot** output,
                                                       std::uint64_t* metadata,
                                                       std::size_t metadata_count);
generativeqc_status generativeqc_ks_snapshot_check_v1(const generativeqc_batch* batch,
                                                      const generativeqc_ks_snapshot* snapshot);
generativeqc_status generativeqc_ks_snapshot_copy_v1(const generativeqc_batch* batch,
                                                     const generativeqc_ks_snapshot* snapshot,
                                                     double* values, std::size_t count);
/** Copy a bounded span from the still-current primary (0) or independent VV10 (1) wire. */
generativeqc_status generativeqc_ks_snapshot_copy_range_v1(const generativeqc_batch* batch,
                                                           const generativeqc_ks_snapshot* snapshot,
                                                           std::uint32_t region, std::size_t offset,
                                                           double* values, std::size_t count);
void generativeqc_ks_snapshot_destroy_v1(generativeqc_ks_snapshot* snapshot);
/** Read the physical allowance already authenticated at snapshot creation. */
generativeqc_status generativeqc_ks_snapshot_stationarity_tolerance_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* value);
/** Query/copy the independent VV10 quadrature of the current token.
 * A null output with zero capacity queries the count; shared grids return zero.
 * The private wire contains 126 prescription entries followed by 6*N doubles
 * for coordinates, weights, atom owners and unpartitioned atomic measures. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_snapshot_nonlocal_grid_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t capacity, std::size_t* count);
/** Borrow the exact secondary resident grid only while its token is current. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_snapshot_cuda_nonlocal_grid_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, int* device,
    const double** points, const double** weights, const double** atomic_weights,
    std::size_t* count);
generativeqc_status generativeqc_ks_snapshot_cuda_full_range_derivatives_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count);
/** Query the conservative additional lazy derivative-owner device capacity.
 * The live snapshot is checked before publication; no derivative owner is
 * created. DF response resources remain in their separate prepared envelope. */
// Private force-boundary cache handoff; receipt is requested/free-before/free-after/reclaimed.
generativeqc_status generativeqc_ks_snapshot_cuda_prepare_force_memory_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    std::uint64_t additional_device_bytes, std::uint64_t* receipt, std::size_t count);

generativeqc_status generativeqc_ks_snapshot_cuda_integral_gradient_additional_device_bytes_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint64_t* bytes);

generativeqc_status generativeqc_ks_snapshot_cuda_integral_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count);

/** Explicit output layout: combined=1 publishes [H', Pulay, J'+K'];
 * combined=0 retains the v1 independent-source layout. No raw J/K source is
 * fabricated for total-force consumers. Snapshot/token/budget gates are shared. */
generativeqc_status generativeqc_ks_snapshot_cuda_integral_gradient_v2(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, int combined,
    double* values, std::size_t count, std::size_t maximum_bytes, std::uint64_t* work,
    std::size_t work_count);

/** Private Direct scalar-ECP complement: effective-charge Hcore, Pulay, J and
 * K. Residual local/nonlocal ECP is deliberately absent from Hcore. */
generativeqc_status generativeqc_ks_snapshot_cuda_ecp_integral_complement_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count);

/** Private CPU semilocal compatibility publication. Returns AO, moving-grid,
 * and Becke blocks and the owned numeric byte bound. Both caller buffers are
 * unchanged if the source or capacity check fails. */
generativeqc_status generativeqc_ks_snapshot_cpu_semilocal_compat_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::size_t tile_points,
    double* values, std::size_t count, std::size_t maximum_bytes, std::uint64_t* numeric_bytes);

/** Private CPU nonlocal compatibility publication. Returns AO, moving-grid,
 * and Becke blocks and a receipt (numeric capacity, actual pair evaluations).
 * No caller storage changes on refusal or stale snapshot. */
generativeqc_status generativeqc_ks_snapshot_cpu_nonlocal_compat_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::size_t tile_points,
    double* values, std::size_t count, std::size_t maximum_bytes, std::uint64_t* work,
    std::size_t work_count);

/** Quote the live CPU Direct provider's owned source/weight capacity. This is
 * not a recurrence-scratch or process-memory bound and does no integral work. */
generativeqc_status generativeqc_ks_snapshot_cpu_direct_integral_gradient_capacity_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint64_t* bytes);
/** Publish source-major [H' without residual ECP, Pulay, J, full-range K] from
 * the exact prepared CPU Direct owner. K is zero for a range-separated model;
 * its SR/LR exchange, VV10, and ECP residuals are separate sources. Work is
 * [owned numeric bytes, shell quartets, primitive
 * evaluations, screened quartets]; bounds are omitted J/K bounds in Eh/Bohr.
 * Owned bytes exclude recurrence scratch, allocator overhead and the retained
 * SCF owner. Both caller buffers remain untouched on failure. */
generativeqc_status generativeqc_ks_snapshot_cpu_direct_integral_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count,
    double* omitted_bounds, std::size_t bound_count);
/** Resolve and quote the live exact CPU range pair without doing integral work. */
generativeqc_status generativeqc_ks_snapshot_cpu_direct_range_capacity_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint64_t* bytes);
/** Publish separate source-major erfc and erf terms. Receipt: peak modeled
 * bytes, then (canonical quartets, primitive records, recurrence evaluations)
 * for each source. Neither buffer is modified on failure. */
generativeqc_status generativeqc_ks_snapshot_cpu_direct_range_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::size_t maximum_bytes,
    double* values, std::size_t count, std::uint64_t* work, std::size_t work_count);
/** Private density-fitted stationary integral publication. Returns four
 * source-major [H', Pulay, J, K] blocks, with provider-specific scope in work. */
generativeqc_status generativeqc_ks_snapshot_density_fitted_integral_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count);
/** Private RSH-DF bridge. Full RI-K owns its LR response on either backend.
 * Legacy mixed CPU supplies a compact Direct correction; legacy mixed CUDA
 * passes an empty correction and executes its resident Direct LR provider. */
generativeqc_status generativeqc_ks_snapshot_mixed_density_fitted_integral_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    const double* lr_correction, std::size_t correction_count, double* values, std::size_t count,
    std::size_t maximum_bytes, std::uint64_t* work, std::size_t work_count);

/** Private CPU mixed-DF route owning an exact LR correction from the snapshot D.
 * Work contains the nine mixed-DF receipts followed by LR numeric bytes,
 * canonical quartet count, primitive records and recurrence evaluations. */
generativeqc_status generativeqc_ks_snapshot_cpu_mixed_integral_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_bytes, std::size_t range_maximum_bytes,
    std::uint64_t* work, std::size_t work_count);

generativeqc_status generativeqc_ks_snapshot_cuda_resident_density_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, int* device,
    const double** alpha, const double** beta, std::size_t* matrix_elements, unsigned* spins,
    void** source_stream);
/** Four CUDA-event milliseconds [J, full-K, range-K, semilocal-XC] plus a
 * presence bitmask. This private diagnostic replays the exact resident D and
 * never runs an SCF iteration. */
generativeqc_status generativeqc_ks_snapshot_cuda_fixed_density_profile_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* milliseconds,
    std::size_t count, std::uint32_t* present_mask);
generativeqc_status generativeqc_ks_snapshot_cuda_resident_grid_v2(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, int* device,
    const double** points, const double** weights, const double** atomic_weights,
    std::size_t* point_count);
/** Seed the resident nonlocal force owner directly from the exact current
 * CUDA KS rho/grad-rho binding on the borrowed grid task stream. No pointer is
 * published to Python and no host transfer or synchronization occurs. */
generativeqc_status generativeqc_ks_snapshot_cuda_seed_nonlocal_force_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    generativeqc_nonlocal_cuda_force* owner, const generativeqc::dft::GridTaskView* view);
generativeqc_status generativeqc_ks_snapshot_energy_v1(const generativeqc_batch* batch,
                                                       const generativeqc_ks_snapshot* snapshot,
                                                       double* energy);
/** Live native proof: 0=all-electron, 1=ECP; never inferred from electron count. */
/** Current-owner proof of a complete range-exchange/nonlocal model, including its domain. */
generativeqc_status generativeqc_ks_snapshot_nonlocal_model_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count);
/** Token-checked LR approximation; UINT32_MAX denotes no LR correction. */
generativeqc_status generativeqc_ks_snapshot_range_provider_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    std::uint32_t* approximation);
/** Compatibility alias for the original WB97M-V-specific symbol. */
generativeqc_status generativeqc_ks_snapshot_wb97mv_model_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count);

generativeqc_status generativeqc_ks_snapshot_hamiltonian_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint32_t* kind);
/** Current primary Fock-provider proof. Approximation values follow the private
 * FockApproximation enum; an absent exchange term is UINT32_MAX. */
generativeqc_status generativeqc_ks_snapshot_fock_provider_v1(
    const generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    std::uint32_t* coulomb_approximation, std::uint32_t* exchange_approximation,
    double* metric_relative_threshold);
/** Private bounded CUDA XC response owner. It copies the successful state's
 * exact density/basis/grid and retains its token. Every execute requires the
 * live batch; no snapshot pointer is borrowed by the native owner. */
generativeqc_status generativeqc_ks_xc_response_create_v1(generativeqc_batch* batch,
                                                          const generativeqc_ks_snapshot* snapshot,
                                                          std::size_t tile_points,
                                                          std::size_t budget_bytes,
                                                          generativeqc_ks_xc_response** output);
generativeqc_status generativeqc_ks_xc_response_apply_v1(generativeqc_batch* batch,
                                                         generativeqc_ks_xc_response* response,
                                                         const double* direction, std::size_t count,
                                                         double* output, std::size_t output_count);
/** Twelve uint64 values: device bytes, setup H2D, action H2D, D2H, syncs,
 * enqueues, spin blocks, AO count, grid points, preparation snapshot-export
 * D2H/reads/syncs. Enqueues count submitted actions, including later numerical
 * rejection; syncs also include the owner's explicit failure-cleanup fences. */
generativeqc_status generativeqc_ks_xc_response_diagnostic_v1(
    const generativeqc_ks_xc_response* response, std::uint64_t* values, std::size_t count);
void generativeqc_ks_xc_response_destroy_v1(generativeqc_ks_xc_response* response);
/** Private CPU RKS directional potential bridge; rho/gradient use total density.
 * On failure, callers must discard the output buffer, including completed rows. */
generativeqc_status generativeqc_xc_rks_response_batch_v1(
    std::uint32_t pbe, const double* rho, const double* gradient, const double* delta_rho,
    const double* delta_gradient, std::size_t point_count, double* values, std::size_t value_count);
/** Spin-major rho[2,n] and gradient[2,n,3]; outputs point-major rho[2], gradient[2,3].
 * As for the restricted bridge, discard the complete output after any failure. */
generativeqc_status generativeqc_xc_uks_response_batch_v1(
    std::uint32_t pbe, const double* rho, const double* gradient, const double* delta_rho,
    const double* delta_gradient, std::size_t point_count, double* values, std::size_t value_count);
/** Scaled CPU LDA/PBE response using the exact native SCF numerical domain.
 * Scales are nonnegative finite physical semilocal weights, independent of K.
 * Layouts and discard-on-failure semantics match the frozen v1 bridges. */
generativeqc_status generativeqc_xc_rks_response_batch_v2(
    std::uint32_t pbe, double exchange_scale, double correlation_scale, const double* rho,
    const double* gradient, const double* delta_rho, const double* delta_gradient,
    std::size_t point_count, double* values, std::size_t value_count);
generativeqc_status generativeqc_xc_uks_response_batch_v2(
    std::uint32_t pbe, double exchange_scale, double correlation_scale, const double* rho,
    const double* gradient, const double* delta_rho, const double* delta_gradient,
    std::size_t point_count, double* values, std::size_t value_count);
generativeqc_status generativeqc_ks_snapshot_ecp_derivatives_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count);
/** Publish local/nonlocal atom gradients from the live CPU density. Work reports
 * owned bytes, dense coordinate/AO values, output size, spin count and provider. */
generativeqc_status generativeqc_ks_snapshot_ecp_stationary_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::size_t maximum_bytes,
    double* values, std::size_t count, std::uint64_t* work, std::size_t work_count);
/** Signed +dE_nuclear/dR in prepared-atom order, using effective ionic charges. */
generativeqc_status generativeqc_ks_snapshot_cpu_nuclear_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count);

/** Exact-token CUDA ECP derivative contraction. Capacity words are device
 * scratch and host staging (including the native compact publication copy).
 * Neither query nor execution writes to caller storage on refusal. */
generativeqc_status generativeqc_ks_snapshot_cuda_ecp_gradient_capacity_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint64_t* bytes,
    std::size_t count);
generativeqc_status generativeqc_ks_snapshot_cuda_ecp_gradient_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, double* values,
    std::size_t count, std::size_t maximum_device_bytes);

/** Private CPU Gaussian-ECP bridge, bound to the live snapshot's integral system.
 * operation=0 exports [local,nonlocal][value,3N first derivatives][AO,AO] and
 * requires NULL/zero weights. operation=1 contracts arbitrary ordered AO weights
 * and exports [local,nonlocal][value,3N gradient,(3N)^2 Hessian]. No global
 * coordinate-squared AO tensor is allocated. Other operators/backends fail closed.
 * Eight work entries: shell pairs, primitive groups, radial frontiers, kernel
 * blocks, Cartesian values, kernel bound, owned workspace bound, output elements.
 * Workspace includes caller publication; current-owner geometry is only borrowed
 * under the context lock. All caller buffers remain untouched on every failure. */
generativeqc_status generativeqc_ks_snapshot_ecp_gaussian_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot, std::uint32_t operation,
    const double* weights, std::size_t weight_count, std::size_t maximum_bytes,
    std::uint64_t maximum_kernel_blocks, double* values, std::size_t count, std::uint64_t* work,
    std::size_t work_count);

/** Evaluate opposite-spin and same-spin PT2 energies from a live converged KS
 * snapshot using the native CPU conventional MP2/UMP2 integral kernels.
 * Caller outputs remain untouched on failure. */
GENERATIVEQC_API generativeqc_status generativeqc_ks_snapshot_pt2_spin_energies_v1(
    generativeqc_batch* batch, const generativeqc_ks_snapshot* snapshot,
    std::uint32_t frozen_core, double denominator_threshold, std::size_t budget_bytes,
    double* opposite_spin_energy, double* same_spin_energy);
}
