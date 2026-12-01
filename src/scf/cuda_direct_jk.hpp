#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "generativeqc/generativeqc.h"
#include "scf/cuda_derivative_sources.hpp"
#include "scf/direct_force_precision.hpp"
#include "scf/fock_build.hpp"

namespace generativeqc::scf {
struct CudaDirectJkPlan;

/** Persistent source/scratch sizes for the direct provider. Ordinary plans do
 * not retain molecular ERIs; an explicit optional lease may retain canonical
 * full-range values. No derivative tensor is retained. CUDA module/context and
 * compiler-managed recurrence stack storage are outside these buffer counts.
 */
struct CudaDirectJkDiagnostic {
  std::size_t batch_size{}, nbf{}, coordinates_per_item{};
  /** Physical Cartesian transform extent, independent of public AO count. */
  std::size_t direct_nbf{};
  std::size_t device_bytes{}, host_bytes{}, host_preparation_bytes{};
  std::size_t resident_value_count{}, resident_value_bytes{};
  /** Submitted complete-shell value launches, including fixed-mask response.
   * This is a launch count, not a completed-ERI census or a device timer. */
  std::size_t materialized_value_launches{};
  /** Last optional construction: submitted values and stream-completed values,
   * including a finite-audit rejection. These are not published-cache counts. */
  std::size_t resident_values_submitted{}, resident_values_completed{};
  unsigned derivative_order{};
  double screening_tolerance{};
  const char* schedule{"generic-contracted-eri-public-ao"};
};

/** Exact explicit device capacity for homogeneous public-AO items. Atom,
 * shell and primitive counts are totals across the batch. Shape-only query:
 * no host packing, density allocation, CUDA initialization or free-memory probe.
 */
std::size_t cuda_direct_jk_device_bytes(std::size_t batch, std::size_t nao, std::size_t atoms,
                                        std::size_t shells, std::size_t primitives,
                                        unsigned derivative_order);

/** Conservative shape-only capacity for the optional generated shell owner
 * plus the exact bounded generic fallback. A retained derivative order also
 * reserves the full-range shell J/K density/force lease used by stationary
 * consumers. Counts are totals as above. Optional MD capacity is requested only
 * by private unbudgeted KS preparation or an authorized complete D4 promise.
 * Optional allocations never consume the promise's mandatory credit.
 * When shell metadata is available, cartesian_nao supplies the exact per-item
 * Cartesian dimension. Zero retains the conservative shape-only envelope.
 * reserve_canonical includes the concurrent dense canonical source required
 * by the bounded through-f value and stationary derivative portfolio.
 */
std::size_t cuda_direct_coulomb_device_bytes(std::size_t batch, std::size_t nao, std::size_t atoms,
                                             std::size_t shells, std::size_t primitives,
                                             unsigned derivative_order = 0,
                                             bool reserve_optional_md = false,
                                             std::size_t cartesian_nao = 0,
                                             bool reserve_canonical = false);

/** Conservative host/device headroom for an individual through-d MD-J owner.
 * This allocation-free query shares the native optional storage ceiling. Host
 * bytes cover value metadata and staging, not allocator overhead or RSS. */
std::array<std::size_t, 2> cuda_direct_coulomb_optional_capacity(std::size_t nao);

/** Bind normalized, homogeneous public AO dimensions and coordinate counts.
 * Each item retains its own shell/geometry metadata. A geometry or basis change
 * requires a new plan. A positive budget bounds explicit device allocations;
 * no host integrals are evaluated or uploaded by this preparation.
 */
generativeqc_status create_cuda_direct_jk_plan(
    int device_id, const std::vector<core::System>& systems, unsigned derivative_order,
    double screening_tolerance, std::size_t device_budget_bytes, CudaDirectJkPlan** output,
    CudaDirectJkDiagnostic& diagnostic, std::string& detail);
void destroy_cuda_direct_jk_plan(CudaDirectJkPlan* plan) noexcept;
/** Null handles return an empty diagnostic. */
CudaDirectJkDiagnostic cuda_direct_jk_plan_diagnostic(const CudaDirectJkPlan* plan) noexcept;

/** Return raw unscaled J/K in row-major [item,AO,AO] order. Densities use that
 * same layout; beta is empty for restricted spin. Absent outputs are empty.
 * Only density and requested raw matrices cross the host/device boundary.
 */
generativeqc_status execute_cuda_direct_jk(CudaDirectJkPlan* plan, FockBuildSpec spec,
                                           const std::vector<double>& density,
                                           const std::vector<double>& beta,
                                           std::vector<double>& coulomb,
                                           std::vector<double>& alpha_exchange,
                                           std::vector<double>& beta_exchange, std::string& detail);

/** Fixed-density two-electron gradient [item,coordinate], using the same
 * operators, coefficients and screened quartet set as the raw value provider.
 * Derivatives reuse the existing contracted-ERI Dual evaluator; nuclear,
 * one-electron and Pulay terms belong to the surrounding method.
 */
generativeqc_status execute_cuda_direct_energy_derivative(
    CudaDirectJkPlan* plan, FockBuildSpec spec, const std::vector<double>& density,
    const std::vector<double>& beta, std::vector<double>& derivative, std::string& detail);

/** Item-level counterparts preserve neighboring batch scratch and upload only
 * this item's densities. Returned arrays have no batch dimension. */
generativeqc_status execute_cuda_direct_jk_item(
    CudaDirectJkPlan* plan, std::size_t item, FockBuildSpec spec,
    const std::vector<double>& density, const std::vector<double>& beta,
    std::vector<double>& coulomb, std::vector<double>& alpha_exchange,
    std::vector<double>& beta_exchange, std::string& detail);
generativeqc_status execute_cuda_direct_energy_derivative_item(CudaDirectJkPlan* plan,
                                                               std::size_t item, FockBuildSpec spec,
                                                               const std::vector<double>& density,
                                                               const std::vector<double>& beta,
                                                               std::vector<double>& derivative,
                                                               std::string& detail);

/** Fused RSH fixed-density derivative for one item. Output is source-major:
 * [J, short-range K, long-range K], each with coordinates_per_item values.
 * Short-range derivatives are formed from Full - Long inside one quartet pass.
 */
generativeqc_status execute_cuda_direct_rsh_energy_derivatives_item(
    CudaDirectJkPlan* plan, std::size_t item, FockSpin spin, double coulomb_coefficient,
    double short_exchange_coefficient, double long_exchange_coefficient, double omega,
    const std::vector<double>& density, const std::vector<double>& beta,
    std::vector<double>& derivatives, std::string& detail);

/** Single-item fused RSH derivative borrowing already-resident row-major
 * densities on the Direct owner's device. The caller owns both pointers and
 * must keep them live through completion. Qualified native KS final-state
 * publication establishes the physical symmetric-density precondition. */
generativeqc_status execute_cuda_direct_rsh_energy_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient,
    double short_exchange_coefficient, double long_exchange_coefficient, double omega,
    const double* density, const double* beta, std::size_t matrix_elements,
    std::vector<double>& derivatives, std::string& detail);

/** Borrow the retained general CUDA RSH derivative channels without a host
 * download. The three contiguous rows use positive energy derivatives and
 * remain valid only through the callback on the owning ordinary stream. */
generativeqc_status consume_cuda_direct_rsh_energy_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient,
    double short_exchange_coefficient, double long_exchange_coefficient, double omega,
    const double* density, const double* beta, std::size_t matrix_elements,
    const CudaDerivativeSourceConsumer& consumer, std::string& detail);

/** Full-range fixed-density [J',K'] energy derivatives through the retained
 * shell topology. The resident public-AO density is transformed once and
 * shell Schwarz+density screening drives the bounded production scheduler. */
generativeqc_status execute_cuda_direct_shell_full_range_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient, double exchange_coefficient,
    const double* density, const double* beta, std::size_t matrix_elements,
    std::vector<double>& derivatives, std::string& detail, bool separate_sources = true,
    bool allow_spatial_default = false, DirectForcePrecisionRequest* precision = nullptr);

/** Contract P:G'(D) in one retained shell traversal. Both public-AO matrices
 * are borrowed on the owner's device through completion. Requires one
 * unscreened derivative item; unavailable shell storage returns NOT_IMPLEMENTED
 * without publishing output so callers can retain bounded compatibility. */
generativeqc_status execute_cuda_direct_shell_bilinear_derivative_device(
    CudaDirectJkPlan* plan, const double* density, const double* seed, std::size_t matrix_elements,
    std::vector<double>& gradient, std::string& detail);

/** Same scientific J/K traversal with callback-scoped resident force channels.
 * The callback enqueues use on the provider stream; no host result is staged.
 * Restricted total-gradient consumers may request separate_sources=false;
 * independent diagnostics and unrestricted sources retain separate channels. */
generativeqc_status consume_cuda_direct_shell_full_range_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient, double exchange_coefficient,
    const double* density, const double* beta, std::size_t matrix_elements,
    const CudaDerivativeSourceConsumer& consumer, std::string& detail, bool separate_sources = true,
    bool allow_spatial_default = false, DirectForcePrecisionRequest* precision = nullptr);

/** RSH fixed-density derivatives [J', SR-K', LR-K'] with explicit omega.
 * The qualified omega=0.3 shell schedule retains its full/LR decomposition.
 * Other radial identities use the retained general CUDA source; neither path
 * introduces another integral owner or a CPU scientific consumer. */
generativeqc_status execute_cuda_direct_shell_rsh_energy_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient,
    double short_exchange_coefficient, double long_exchange_coefficient, double omega,
    const double* density, const double* beta, std::size_t matrix_elements,
    std::vector<double>& derivatives, std::string& detail);
generativeqc_status consume_cuda_direct_shell_rsh_energy_derivatives_device(
    CudaDirectJkPlan* plan, FockSpin spin, double coulomb_coefficient,
    double short_exchange_coefficient, double long_exchange_coefficient, double omega,
    const double* density, const double* beta, std::size_t matrix_elements,
    const CudaDerivativeSourceConsumer& consumer, std::string& detail);
}  // namespace generativeqc::scf
