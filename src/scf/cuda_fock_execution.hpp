#ifndef GENERATIVEQC_SCF_CUDA_FOCK_EXECUTION_HPP
#define GENERATIVEQC_SCF_CUDA_FOCK_EXECUTION_HPP

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "scf/cuda_derivative_sources.hpp"
#include "scf/direct_force_precision.hpp"
#include "scf/fock_prepared.hpp"

namespace generativeqc::scf {

struct CudaDirectGeometryLr;

namespace cuda_execution {
struct MatrixLibraryResources;
}

/** Device-resident execution binding for one prepared Fock owner.
 *
 * Method consumers use this seam instead of borrowing a concrete Direct-J/K
 * or DF handle. The opaque source identity participates only in owner-local
 * replay invalidation; scientific and provider identity remain in the prepared
 * plan. Unsupported compositions return an empty binding rather than silently
 * selecting another provider.
 */
struct PreparedCudaFockBinding {
  int device_id{-1};
  cudaStream_t stream{};
  const void* source_identity{};
  std::size_t nbf{};
  std::size_t direct_nbf{};

  explicit operator bool() const noexcept {
    return device_id >= 0 && stream != nullptr && source_identity != nullptr && nbf != 0;
  }
};

/** Return the ordinary-stream device binding when the prepared plan can
 * execute its complete requested value-side Fock model through one resident
 * provider. The value seam covers exact full-range Coulomb plus exact full-/
 * short-/long-range exchange, full-range density-fitted J/K and a dedicated
 * long-range fitted exchange owner. Requested terms must share one radial
 * metric when fitted. Qualified exact SR/LR value
 * execution may reuse the owner's conservative full-range Schwarz screening.
 * Derivatives use the separate capability binding below so value identity does
 * not become derivative identity. Mixed-provider compositions fail closed
 * rather than selecting or staging a different source.
 */
PreparedCudaFockBinding prepared_cuda_fock_binding(const PreparedFockPlan& plan) noexcept;

/** Value-side CUDA device binding that also admits derivative_order=1 plans
 * when callers evaluate raw J/K matrices only (without nuclear derivatives). */
PreparedCudaFockBinding prepared_cuda_fock_value_binding(const PreparedFockPlan& plan) noexcept;

/** Device-resident occupied-factor execution binding for one fitted full-range
 * J/K or exchange-only LR provider. This is a capability view only: the consumer owns the
 * proof that its canonical occupied coefficients reconstruct the supplied
 * density. No final-state or force-response lease is implied by this binding. */
struct PreparedCudaOccupiedFockBinding {
  int device_id{-1};
  cudaStream_t stream{};
  const void* source_identity{};
  std::size_t nbf{};
  bool unrestricted{};

  explicit operator bool() const noexcept {
    return device_id >= 0 && stream != nullptr && source_identity != nullptr && nbf != 0;
  }
};

PreparedCudaOccupiedFockBinding prepared_cuda_occupied_fock_binding(
    const PreparedFockPlan& plan) noexcept;

/** Complete resident U=B*C left by the most recently submitted restricted
 * occupied-factor RI-K build. This binding carries execution provenance only:
 * callers must prove that the corresponding C generated their exact current
 * density before attaching a method-level final-state token. A subsequent J/K
 * or response scratch writer revokes availability before it submits work. */
struct PreparedCudaOccupiedProjectionBinding {
  int device_id{-1};
  cudaStream_t stream{};
  const void* source_identity{};
  const double* projection{};
  std::size_t nbf{}, naux{}, rank{};
  std::uint64_t scratch_generation{};

  explicit operator bool() const noexcept {
    return device_id >= 0 && stream != nullptr && source_identity != nullptr &&
           projection != nullptr && nbf != 0 && naux != 0 && rank != 0 && scratch_generation != 0;
  }
};

PreparedCudaOccupiedProjectionBinding prepared_cuda_occupied_projection_binding(
    const PreparedFockPlan& plan, std::size_t rank) noexcept;

/** Canonical occupied coefficients already resident on the prepared provider's
 * device. Coefficients are column-major AO x orbital matrices. Restricted
 * execution uses occupation two; unrestricted alpha/beta use occupation one. */
struct PreparedCudaOccupiedFockInput {
  const double* alpha_coefficients{};
  const double* beta_coefficients{};
  std::size_t alpha_rank{}, beta_rank{};
};

/** Enqueue the provider's fitted J (when present) and occupied-factor RI-K without staging the
 * canonical coefficients through host memory. The caller must prove that the
 * factors belong to the exact density pointers supplied here. Unsupported
 * provider/model compositions fail closed; this call never creates a final
 * projection lease by itself. Exchange-only LR requires a null Coulomb output
 * and consumes only its independent omega-specific fitted source. */
generativeqc_status enqueue_prepared_cuda_occupied_fock(
    const PreparedFockPlan& plan, const double* density, const double* beta,
    std::size_t matrix_elements, const PreparedCudaOccupiedFockInput& occupied, double* coulomb,
    double* alpha_exchange, double* beta_exchange, int* numerical_error, std::string& detail,
    bool mixed_exchange = false, bool* executed_mixed_exchange = nullptr);

/** Borrow the exact Direct source only when this prepared owner retained
 * first-derivative capability. The binding is an execution capability, not a
 * second scientific/provider owner; source_identity therefore matches the
 * ordinary value binding for exact plans.
 */
struct PreparedCudaDirectDerivativeBinding {
  int device_id{-1};
  cudaStream_t stream{};
  const void* source_identity{};
  std::size_t nbf{}, coordinates_per_item{}, retained_device_bytes{};
  unsigned maximum_derivative_order{};

  explicit operator bool() const noexcept {
    return device_id >= 0 && stream != nullptr && source_identity != nullptr && nbf != 0 &&
           coordinates_per_item != 0 && maximum_derivative_order >= 1;
  }
};

PreparedCudaDirectDerivativeBinding prepared_cuda_direct_derivative_binding(
    const PreparedFockPlan& plan) noexcept;

/** Execute the fused fixed-density J'/SR-K'/LR-K' derivative through the
 * retained Direct owner. Scientific coefficients and omega are derived from
 * the prepared primary strategy plus a validated long-range correction; callers
 * cannot reinterpret the borrowed source with arbitrary operator parameters.
 */
generativeqc_status execute_prepared_cuda_direct_rsh_energy_derivatives(
    const PreparedFockPlan& plan, const ResolvedFockBuild& long_range_correction,
    const std::vector<double>& density, const std::vector<double>& beta,
    std::vector<double>& derivatives, std::string& detail);

/** Same scientific derivative as above, but borrow a validated native KS
 * density that is already resident on the prepared Direct owner's device. */
generativeqc_status execute_prepared_cuda_direct_rsh_energy_derivatives_device(
    const PreparedFockPlan& plan, const ResolvedFockBuild& long_range_correction,
    const double* density, const double* beta, std::size_t matrix_elements,
    std::vector<double>& derivatives, std::string& detail);
/** Publish resident RSH sources without changing the qualified radial schedule.
 * The canonical split emits FullRangeJk followed by RangeCorrection on the same
 * stream. Consumers reconstruct the SR/LR channels using their bound model.
 * Other schedules emit RangeSeparatedJk directly. Every view expires when its
 * callback returns, so consumers must enqueue their reads before reuse. */
generativeqc_status consume_prepared_cuda_direct_rsh_energy_derivatives_device(
    const PreparedFockPlan& plan, const ResolvedFockBuild& long_range_correction,
    const double* density, const double* beta, std::size_t matrix_elements,
    const CudaDerivativeSourceConsumer& consumer, std::string& detail,
    bool allow_spatial_default = false);

/** Fixed-density derivative of one independently prepared exact LongRange-K
 * correction. The coefficient and omega come exclusively from this owner's
 * immutable strategy. This helper returns a single LR-K' block (3*Natom),
 * without manufacturing DF J', full-range K' or a complete RSH derivative.
 *
 * The caller must establish an ordering dependency if density is produced on
 * a different CUDA stream; a resident density pointer is not itself a lease.
 * Value-only Direct owners without retained first derivatives fail closed.
 */
/** Device sink for the independently prepared exact LR correction. Only the
 * LR source is consumed; the provider remains alive until the complete force drains. */
generativeqc_status consume_prepared_cuda_direct_long_range_derivatives_device(
    const PreparedFockPlan& correction, const double* density, const double* beta,
    std::size_t matrix_elements, const CudaDerivativeSourceConsumer& consume, std::string& detail);

generativeqc_status execute_prepared_cuda_direct_long_range_derivatives_device(
    const PreparedFockPlan& correction, const double* density, const double* beta,
    std::size_t matrix_elements, std::vector<double>& derivatives, std::string& detail);

/** Execute the prepared primary model's full-range J'/K' through the retained
 * shell derivative lease. Output is source-major [J,K]. Absent exchange
 * produces an all-zero K block while preserving the two-source shape.
 * Total-force consumers may request separate_sources=false, which returns
 * one combined J+K block and does not claim independent-source coverage. */
generativeqc_status execute_prepared_cuda_direct_shell_full_range_derivatives_device(
    const PreparedFockPlan& plan, const double* density, const double* beta,
    std::size_t matrix_elements, std::vector<double>& derivatives, std::string& detail,
    bool separate_sources = true, bool allow_spatial_default = false,
    DirectForcePrecisionRequest* precision = nullptr);

/** Consume the prepared immutable full-range J/K composition on device. The
 * enclosing method owns final-state authentication and source publication.
 * Restricted total-gradient consumers may request separate_sources=false;
 * independent diagnostics and unrestricted sources retain separate channels. */
generativeqc_status consume_prepared_cuda_direct_shell_full_range_derivatives_device(
    const PreparedFockPlan& plan, const double* density, const double* beta,
    std::size_t matrix_elements, const CudaDerivativeSourceConsumer& consumer, std::string& detail,
    bool separate_sources = true, bool allow_spatial_default = false,
    DirectForcePrecisionRequest* precision = nullptr);

/** Enqueue the prepared plan's complete raw J/K request on caller-owned device
 * buffers. Output pointers follow FockBuildSpec presence/spin semantics.
 * mixed_coulomb changes only the qualified exact-Coulomb recurrence precision;
 * fitted execution remains strict FP64. It never changes K, scientific
 * coefficients, screening, or provider selection. When supplied for a mixed
 * Direct execution, mixed_coulomb_work_count is a caller-owned device counter
 * for actually evaluated mixed Coulomb AO-ERI recurrences. Supplying it for a
 * strict execution fails closed. mixed_exchange additionally selects shared
 * restricted full-range FP32 J/K; other provider/spin/range domains fail closed.
 */
generativeqc_status enqueue_prepared_cuda_fock(
    const PreparedFockPlan& plan, const double* density, const double* beta,
    std::size_t matrix_elements, double* coulomb, double* alpha_exchange, double* beta_exchange,
    int* numerical_error, bool mixed_coulomb, std::string& detail,
    std::uint64_t* mixed_coulomb_work_count = nullptr, bool mixed_exchange = false,
    const cuda_execution::MatrixLibraryResources* matrix_resources = nullptr,
    bool allow_derivative_plan = false);

/** Propose a strict-FP64 full-range RKS step using a coarser J/K screening
 * cutoff. No prepared provider identity is mutated. NOT_IMPLEMENTED permits
 * ordinary execution; final physical validation must use the ordinary facade.
 */
generativeqc_status enqueue_prepared_cuda_fock_proposal(
    const PreparedFockPlan& plan, const double* density, std::size_t matrix_elements,
    double* coulomb, double* exchange, int* numerical_error, double screening, std::string& detail);

/** Enqueue the prepared primary full-range J/K plus one compatible exact
 * SR/LR exchange correction through a single Direct density-preparation pass.
 * Unsupported domains return NOT_IMPLEMENTED so consumers can retain the
 * ordinary two-call composition. */
generativeqc_status enqueue_prepared_cuda_rsh_values(
    const PreparedFockPlan& plan, const ResolvedFockBuild& correction, const double* density,
    const double* beta, std::size_t matrix_elements, double* coulomb, double* full_alpha_exchange,
    double* full_beta_exchange, double* range_alpha_exchange, double* range_beta_exchange,
    int* primary_error, int* range_error, std::string& detail);

/** Enqueue a separately resolved exchange correction with no Coulomb term.
 * Exact short-/long-range corrections borrow the primary resident Direct source
 * and preserve its spin and screening identity. Fitted LR corrections instead
 * require their own identical resolved FP64 plan, including its omega-specific
 * metric and source, and use the shared DF executor on that owner's stream.
 * Mixed execution applies only to Direct and narrows the shared Cartesian
 * recurrence, retaining FP64 radial moments and output accumulation. Whole-shell
 * contraction stays FP64; bounded AO contraction follows the mixed value scalar.
 * Its optional device counter records executed recurrence work.
 */
generativeqc_status enqueue_prepared_cuda_exchange_correction(
    const PreparedFockPlan& plan, const ResolvedFockBuild& correction, const double* density,
    const double* beta, std::size_t matrix_elements, double* alpha_exchange, double* beta_exchange,
    int* numerical_error, std::string& detail, bool mixed_exchange = false,
    std::uint64_t* mixed_work_count = nullptr, const CudaDirectGeometryLr* geometry_lr = nullptr,
    bool* executed_geometry_rys = nullptr);

}  // namespace generativeqc::scf

#endif
