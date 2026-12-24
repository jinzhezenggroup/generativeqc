#ifndef GENERATIVEQC_SCF_FOCK_PREPARED_HPP
#define GENERATIVEQC_SCF_FOCK_PREPARED_HPP

#include <functional>
#include <memory>

#include "runtime/cuda_provider.hpp"
#include "scf/cuda_fock_provider.hpp"
#include "scf/initial_guess/eigen_operation.hpp"

namespace generativeqc::integrals {
class PackedSphericalEri;
}

namespace generativeqc::scf {
namespace initial_guess {
class OverlapOrthogonalizer;
}

/** Backend variants frozen into the prepared source; mathematical identity
 * remains in ResolvedFockBuild::spec. These switches never authorize DF. */
struct FockExecutionVariant {
  runtime::CudaProviderKind cuda_provider{runtime::CudaProviderKind::None};
  unsigned one_electron_value_mapping{}, df_value_mapping{}, df_derivative_mapping{};
  bool one_electron_value_override{}, one_electron_value_capability_fallback{};
  DfPairStorageRequest df_pair_storage_request{DfPairStorageRequest::Automatic};
  DfPairStorage df_pair_storage{DfPairStorage::Dense};
  bool df_md_coulomb_requested{}, df_raw_coulomb_requested{};
  bool operator==(const FockExecutionVariant&) const = default;
};

/** Source preparation diagnostics, separate from the semantic request and
 * subsequent SCF convergence controls. Counts describe explicit native
 * buffers; CUDA modules, driver/library-private storage and recurrence stacks
 * are outside these counts. A source-backed DF plan retains bounded tiles.
 */
struct FockPreparationDiagnostic {
  ResolvedFockBuild strategy;
  std::size_t nbf{}, ncoord{}, device_bytes{}, device_budget_bytes{};
  /** Additional bounded DF response capacity, separate from retained values.
   * The response owner consumes this reservation synchronously; enclosing
   * compositions must retain it even when no response buffer is live yet. */
  std::size_t response_device_bytes{}, peak_device_bytes{};
  CudaDirectJkDiagnostic direct;
  FockExecutionVariant variant;
  CudaDensityFittingSourceDiagnostic fitted_source;
  std::vector<CudaDensityFittingMetricDiagnostic> fitted;
  bool compact_ks_packing_selected{};
};

/** Optional capacity requested by a method with integral restricted occupations.
 * This reserves single-B packed U scratch, not a density/factor identity or
 * permission to borrow a completed projection. Generic callers leave it empty;
 * execution must still establish exact Cocc/D and owner/generation provenance.
 */
struct FockOccupiedProjectionReservation {
  std::size_t restricted_rank{};
  std::size_t unrestricted_rank{};
  bool operator==(const FockOccupiedProjectionReservation&) const = default;
};

/** Explicit storage policy for immutable real-spherical full-range CPU ERI
 * values. The budget is a numeric array extent, not a total host RSS bound. */
struct CpuPackedEriPreparation {
  std::size_t maximum_bytes;
  PackedEriContraction contraction{PackedEriContraction::Streamed};
};

/** Optional cache for full-range CPU shell-direct Fock values. Unlike packed
 * storage, the cap is not an admission threshold: missing blocks are rebuilt. */
struct CpuShellEriPreparation {
  std::size_t maximum_cache_bytes;
};

/** Reject an unsupported exact-value request or a fleet that cannot fit all
 * of its retained ERIs. Performs no preparation or numeric allocation. */
void preflight_packed_eri(const ResolvedFockBuild& strategy, std::span<const core::System> systems,
                          CpuPackedEriPreparation request);

/** Pre-construction numeric capacities for the geometry-backed CUDA Fock
 * owner. The supplied exact_device_bytes must come from the native Direct
 * allocator's capacity query, or be zero when the strategy has no exact term.
 * No GPU probe, source packing or integral evaluation is performed. Setup
 * includes retained providers and the temporary DF source metric, but excludes
 * one-electron/ECP export and opaque-provider allowances; enclosing method
 * planners must compose those independent lifetimes before reserving a fleet.
 */
struct PreparedFockDeviceCapacity {
  std::size_t retained_response_bytes{}, setup_bytes{};
};

[[nodiscard]] PreparedFockDeviceCapacity prepared_fock_device_capacity(
    const core::System& orbital, const core::System* auxiliary, const ResolvedFockBuild& strategy,
    std::size_t device_budget_bytes, std::size_t exact_device_bytes,
    unsigned retained_fitted_derivative_order = 0,
    FockOccupiedProjectionReservation projection_reservation = {});

/** Immutable geometry/semantic owner for the common Fock provider views.
 * CPU numerical sources use the existing reference integrals; CUDA uses
 * the existing direct evaluator and source-backed DF tile generator. The
 * owner also supplies one-electron data to mean-field consumers, avoiding
 * duplicated preparation in SCF and fixed-density endpoints. It is not
 * concurrently reentrant because CUDA scratch and streams are shared.
 *
 * A positive device budget bounds explicit provider buffers and is never
 * enlarged. For DF-backed CUDA owners, zero resolves through the shared
 * workload/device-aware DF policy; exact-only CUDA owners keep their existing
 * allowance. CPU storage retains its reference representation and outer policy.
 */
class PreparedFockPlan {
 public:
  PreparedFockPlan(const core::System& orbital, const core::System* auxiliary,
                   ResolvedFockBuild strategy, int device_id = -1,
                   std::size_t device_budget_bytes = 0,
                   unsigned retained_direct_derivative_order = 0,
                   unsigned retained_fitted_derivative_order = 0,
                   FockOccupiedProjectionReservation projection_reservation = {},
                   std::optional<CpuPackedEriPreparation> packed_eri = {},
                   std::optional<CpuShellEriPreparation> shell_eri = {},
                   bool* stationary_response_refused = nullptr,
                   DfCompactKsPackedRank compact_ks_packed_rank = DfCompactKsPackedRank::Inactive);
  /** Own explicit differentiable integral values for an unscreened HF solve.
   * CUDA uses a retained dense integral provider; CPU uses the exact source view.
   * No integral or force provider is evaluated during construction. Such a plan
   * cannot match a geometry-only cache lookup: its tensors are part of its
   * scientific identity, and its caller owns their differentiated provenance. */
  /** A compiler-generated source may stream J/K directly from its immutable
   * differentiated parameters. It owns no geometry-only provider or dense ERI.
   * The callback must validate finite output and retain all input lifetimes. */
  using ExternalBuilder = std::function<DirectJkMatrices(
      const FockBuildSpec&, const std::vector<double>&, const std::vector<double>&)>;
  PreparedFockPlan(const core::System& orbital, integrals::IntegralData values,
                   FockSpin spin = FockSpin::Restricted, FockBackend backend = FockBackend::Cpu,
                   int device = 0, std::size_t device_budget = 0, ExternalBuilder builder = {});
  ~PreparedFockPlan();
  PreparedFockPlan(const PreparedFockPlan&) = delete;
  PreparedFockPlan& operator=(const PreparedFockPlan&) = delete;

  const ResolvedFockBuild& strategy() const noexcept;
  const core::System& system() const noexcept;
  /** Actual immutable normalized auxiliary topology, or null for exact owners.
   * Numerical consumers borrow device basis sources, not host reconstructions. */
  const core::System* auxiliary_system() const noexcept;
  const integrals::IntegralData& one_electron() const noexcept;
  /** Materialize deferred CUDA H'/S' only for the exact host force fallback.
   * The ordinary stationary CUDA consumer contracts D/W directly and does not
   * require coordinate-major matrices. Serialized owner use is required, as
   * for SCF replay; successful materialization is retained for later forces. */
  void ensure_one_electron_derivatives() const;
  /** The stage selects only explicit diagnostic provider controls; it never
   * changes the mathematical Fock operator or authorizes a reference retry. */
  enum class EigenUse { Setup, Iteration, Finalization };
  /** Borrow the qualified ordinary device provider from a CUDA fitted owner.
   * CPU/exact-only owners return an empty callback for the independent oracle.
   * The callback shares this owner's serialized lifetime and reserved scratch.
   * An iterative DIIS frame is not a verified physical final-state snapshot. */
  initial_guess::EigenOperation eigen_operation(EigenUse use) const;
  /** CUDA fitted SCF retains validated X on this immutable source. A containing
   * calculation may supply its own cache to survive value/force source replans;
   * its ordered basis and device must remain fixed. CPU/exact plans preserve
   * the reference solve and do not acquire persistent overlap storage. */
  std::vector<double> overlap_orthogonalizer(
      initial_guess::OverlapOrthogonalizer* external_cache = nullptr) const;
  /** CPU accounting borrows the actual DF owner, including its AO data. */
  const DensityFittingScfData* cpu_fitted_data() const noexcept;
  /** Immutable eightfold-packed CPU Coulomb ERI when prepared on the packed path. */
  const integrals::PackedSphericalEri* cpu_packed_eri() const noexcept;
  /** Host numerical bytes counted by the CPU SCF observer. Shared AO data is
   * charged once; metadata, CUDA buffers and opaque libraries have other owners.
   * This preserves the reference observer's capacity (not logical-size) contract.
   */
  std::size_t cpu_observation_capacity() const noexcept;
  const FockPreparationDiagnostic& diagnostic() const noexcept;
  /** Read the native prepared eigensystem's fixed-cutoff response admission.
   * Does not evaluate forces, refactor a metric or invoke a reference backend.
   * False for an exact-only owner. This is not a full-rank requirement. */
  bool density_fitting_response_valid() const noexcept;
  /** Borrow the already selected exact CUDA source for an ordinary-stream
   * device consumer. Null means that this prepared strategy has no such
   * source. The PreparedFockPlan still owns selection, lifetime and resources. */
  CudaDirectJkPlan* cuda_direct_source() const noexcept;
  /** Borrow the fitted CUDA source on its own stream. Null for CPU/exact
   * sources; the immutable preparation and memory budget remain owned here. */
  CudaDensityFittingJkPlan* cuda_fitted_source() const noexcept;
  /** Exact normalized scientific identity, independent of execution budget.
   * Explicit-integral plans require their tensor provenance too and never match
   * a system-only lookup. */
  bool matches_system(const core::System& system) const noexcept;
  DirectJkMatrices build(const std::vector<double>& density,
                         const std::vector<double>& beta = {}) const;
  std::vector<double> energy_derivative(const std::vector<double>& density,
                                        const std::vector<double>& beta = {}) const;
  FockEnergyDerivativeComponents energy_derivative_components(
      const std::vector<double>& density, const std::vector<double>& beta = {}) const;
  /** CUDA-DF component response using a method-owned exact final-K Cocc/U lease.
   * Exchange consumes the one-shot projection first; Coulomb then executes the
   * ordinary exact response. CPU/non-fitted owners reject this internal path. */
  FockEnergyDerivativeComponents energy_derivative_components_with_fitted_projection(
      const std::vector<double>& density, const std::vector<double>& beta,
      const CudaDfBorrowedFittedProjection& projection) const;
  /** CUDA-DF final-state response. Coulomb may consume the exact resident
   * restricted density while exchange optionally consumes the exact final-K
   * fitted projection. Host density remains the validation/scientific witness. */
  FockEnergyDerivativeComponents energy_derivative_components_with_cuda_df_state(
      const std::vector<double>& density, const std::vector<double>& beta,
      const CudaDfBorrowedResponseDensity* response_density,
      const CudaDfBorrowedFittedProjection* projection = nullptr) const;
  /** Consume fitted J/K derivatives from the same token-authenticated resident
   * densities as SCF. Total density serves J; spin blocks serve K. The caller
   * owns their stream ordering and retains the provider through publication.
   * An optional restricted final-K projection is consumed before J can reuse
   * provider scratch. Allocation failure retains the bounded response.
   * A total-gradient consumer may request combined full-range RKS J/K: the
   * existing adjoint algebra adds their weights before integral contraction.
   * Other spin/range contracts retain separate source publication. A separate
   * exact occupied factor may serve restricted LR response with this provider's
   * own radial metric; it never lends another operator's fitted projection. */
  generativeqc_status consume_fitted_energy_derivatives(
      int device, void* stream, const double* alpha, const double* beta, const double* total,
      const CudaDerivativeSourceConsumer& consume, std::string& detail,
      bool range_correction = false, const CudaDfBorrowedFittedProjection* projection = nullptr,
      bool combine_full_range = false, const CudaDfBorrowedOccupiedFactor* factor = nullptr) const;
  /** Execute a first derivative retained alongside a value-only prepared model.
   * The underlying provider is revalidated at derivative_order=1, preserving the
   * exact scientific approximation while keeping the SCF identity value-only. */
  std::vector<double> retained_energy_derivative(const std::vector<double>& density,
                                                 const std::vector<double>& beta = {}) const;
  /** Restricted fitted exchange response using another method-owned exact C.
   * The radial source and metric always belong to this provider. No fitted U
   * from a different operator is reusable. The caller authenticates the final
   * density token and keeps C alive through this synchronous response. */
  std::vector<double> retained_exchange_derivative_with_occupied_factor(
      const std::vector<double>& density, const CudaDfBorrowedOccupiedFactor& factor) const;
  /** Exact comparison of immutable source inputs and execution controls.
   * Convergence thresholds, DIIS history and warm density are deliberately
   * excluded: they do not alter the prepared mathematical operator. */
  bool matches(const core::System& orbital, const core::System* auxiliary,
               const ResolvedFockBuild& strategy, int device_id, std::size_t device_budget_bytes,
               unsigned minimum_direct_derivative_order = 0,
               unsigned minimum_fitted_derivative_order = 0,
               FockOccupiedProjectionReservation projection_reservation = {}) const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace generativeqc::scf
#endif
