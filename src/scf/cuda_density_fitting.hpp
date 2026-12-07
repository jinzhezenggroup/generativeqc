#ifndef GENERATIVEQC_SCF_CUDA_DENSITY_FITTING_HPP
#define GENERATIVEQC_SCF_CUDA_DENSITY_FITTING_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "core/types.hpp"
#include "generativeqc/generativeqc.h"
#include "scf/cuda/df_source_domain.hpp"
#include "scf/cuda_derivative_sources.hpp"
#include "scf/density_factor.hpp"
#include "scf/df_value_storage.hpp"
#include "scf/fock_build.hpp"

namespace generativeqc::scf {
struct CudaDfFinalStateToken;

struct CudaDensityFittingJkPlan;
struct CudaDensityFittingIntegralSource;
struct CudaDensityFittingMetricDiagnostic;
struct DensityFittingDensityResponse;
struct DfGradientResources;
struct CudaDfGradientPrecisionRequest;

/** Bind a native orbital snapshot to this immutable physical plan and item.
 * Recreating the plan changes its identity even if dimensions match. The SCF
 * owner supplies nonzero orbital/density generations; zero or invalid item
 * inputs produce an ineligible identity. This does not manufacture factors.
 */
DensityFactorIdentity cuda_density_fitting_factor_identity(
    const CudaDensityFittingJkPlan* plan, std::size_t system, std::uint64_t orbital_generation,
    std::uint64_t density_generation) noexcept;

struct CudaOccupiedDensityInput {
  const OccupiedDensityFactor* factor{};
  DensityFactorIdentity expected{};
};

/** Fixed-density K with exact witness/provenance validation per spin and item.
 * Empty/missing/stale inputs execute dense K. `selected` reports actual use;
 * this internal entry point never changes J or invents orbitals from D.
 * Factors borrow immutable host snapshots for the duration of this call.
 */
generativeqc_status execute_cuda_density_fitting_occupied_exchange(
    CudaDensityFittingJkPlan* plan, const std::vector<double>& density, DensityFactorSpin spin,
    std::span<const CudaOccupiedDensityInput> factors, std::vector<double>& exchange,
    std::vector<std::uint8_t>& selected, std::string& detail);

/** Integral-source placement, distinct from metric rank and J/K plan storage. */
struct CudaDensityFittingSourceDiagnostic {
  const char* value_backend{"unavailable"};
  const char* value_mapping{"unavailable"};
  bool public_transform_on_device{};
  /** The returned metric crosses D2H, then H2D for cuSOLVER factorization. */
  bool metric_staged_on_host{};
};

/** Describe the choices frozen into a source; a null handle is unavailable. */
CudaDensityFittingSourceDiagnostic cuda_density_fitting_integral_source_diagnostic(
    const CudaDensityFittingIntegralSource* source) noexcept;

/** Contract generated DF derivatives using resident raw values or this plan's source.
 * Positive gradients contain only the DF two-electron response. The owning
 * stream is shared with value regeneration. Source plans retain their metric
 * eigensystem and perform the complete bounded response on device. Host-value
 * compatibility plans report their host staging. No failure authorizes an
 * oracle retry; unresolved rank crossings fail transactionally.
 */
/** Method-owned, token-validated borrow of the exact restricted final-K
 * occupied factor and fitted projection U=B*C. The provider remains the owner;
 * the synchronous response consumes this view before its scratch lease is
 * revoked. This descriptor cannot authorize reuse by itself: the DF plan also
 * checks device/stream/shape/storage identity at the execution boundary. */
struct CudaDfBorrowedFittedProjection {
  int device_id{-1};
  const double* occupied_coefficients{};
  const double* projection{};
  std::size_t nbf{}, naux{}, rank{};
  void* stream{};

  explicit operator bool() const noexcept {
    return device_id >= 0 && occupied_coefficients != nullptr && projection != nullptr &&
           nbf != 0 && naux != 0 && rank != 0 && stream != nullptr;
  }
};

/** Token-validated restricted density factor D=2*C*C^T. Unlike a fitted-U
 * lease this may cross radial providers: only C is borrowed, while each provider
 * keeps its own raw integrals, metric and cutoff. The synchronous consumer orders
 * its stream after the producer and drains before returning the factor lease. */
struct CudaDfBorrowedOccupiedFactor {
  int device_id{-1};
  const double* coefficients{};
  std::size_t nbf{}, rank{};
  void* stream{};
  explicit operator bool() const noexcept {
    return device_id >= 0 && coefficients && nbf && rank && rank <= nbf && stream;
  }
};

/** Method-owned, token-validated borrow of the exact restricted final
 * density for one Coulomb response term. The density remains owned by the CUDA
 * KS plan and is already ordered on the same prepared Fock stream. The DF
 * response still validates the detached host density term for symmetry and
 * scientific coefficients; this view only removes the redundant H2D copy. */
struct CudaDfBorrowedResponseDensity {
  int device_id{-1};
  const double* density{};
  std::size_t matrix_elements{};
  void* stream{};

  explicit operator bool() const noexcept {
    return device_id >= 0 && density != nullptr && matrix_elements != 0 && stream != nullptr;
  }
};

/** Token-authenticated device density terms and a callback-scoped output.
 * The enclosing prepared KS owner supplies one RKS/total-J block or two UKS
 * exchange blocks, ordered on this provider's stream. No host density or
 * derivative vector participates. The consumer must enqueue its copy before
 * returning; the response arena drains before releasing its buffers. */
struct CudaDfResidentForceRequest {
  int device_id{-1};
  void* stream{};
  std::size_t matrix_elements{};
  std::array<const double*, 2> densities{};
  CudaDerivativeSourceKind kind{};
  CudaDerivativeSourceConsumer consume;
  bool capacity_spectral_panel{};
};

/** Optional immutable application allowance authorizes only qualified shell
 * arithmetic after exact final-density validation. Other consumers and
 * resource-limited attempts retain bounded strict response. */
generativeqc_status execute_cuda_density_fitting_generated_force_response(
    CudaDensityFittingJkPlan* plan, std::size_t system, const core::System& orbital,
    const core::System& auxiliary, std::span<const double> raw_a, const std::vector<double>& metric,
    std::span<const DensityFittingDensityResponse> terms, unsigned schedule,
    std::size_t maximum_bytes, std::size_t maximum_auxiliary_tile, std::vector<double>& derivative,
    std::string& detail, DfGradientResources* resources = nullptr,
    const CudaDfFinalStateToken* final_state = nullptr,
    const CudaDfBorrowedFittedProjection* borrowed_fitted_projection = nullptr,
    const CudaDfBorrowedResponseDensity* borrowed_response_density = nullptr,
    const CudaDfGradientPrecisionRequest* application_precision = nullptr,
    const CudaDfResidentForceRequest* resident_force = nullptr,
    const CudaDfBorrowedOccupiedFactor* borrowed_factor = nullptr);

/**
 * Prepare a device-resident source for bounded DF tile generation.
 *
 * The source owns only packed basis metadata and public-basis transforms. It
 * intentionally does not allocate or retain the O(nbf^2*naux) three-center
 * tensor; callers request individual transformed tiles on demand. A supplied policy
 * is already resolved; otherwise the factory resolves it once before any allocation.
 */
generativeqc_status create_cuda_density_fitting_integral_source(
    int device_id, const std::vector<core::System>& orbital_systems,
    const std::vector<core::System>& auxiliary_systems, CudaDensityFittingIntegralSource** source,
    std::vector<double>& metrics, std::size_t& nbf, std::size_t& naux, std::string& detail,
    const cuda_execution::CudaDfSourcePolicy* policy = nullptr);

void destroy_cuda_density_fitting_integral_source(
    CudaDensityFittingIntegralSource* source) noexcept;

/** Immutable radial identity shared by raw value and nuclear-response replay. */
double cuda_density_fitting_integral_source_range_omega(
    const CudaDensityFittingIntegralSource* source) noexcept;

/** Device bytes retained by an opaque bounded DF integral source. */
std::size_t cuda_density_fitting_integral_source_device_bytes(
    const CudaDensityFittingIntegralSource* source) noexcept;

/** Best-effort live memory envelope for the selected DF CUDA owner. Failure is
 * represented by available=false and must use the deterministic policy fallback. */
struct CudaDensityFittingMemoryInfo {
  std::size_t free_bytes{}, total_bytes{};
  bool available{};
};
CudaDensityFittingMemoryInfo cuda_density_fitting_memory_info(int device_id) noexcept;

/** Host bytes retained by an opaque bounded DF integral source. */
std::size_t cuda_density_fitting_integral_source_host_bytes(
    const CudaDensityFittingIntegralSource* source) noexcept;

/** Host allocation peak while constructing an opaque bounded DF source. */
std::size_t cuda_density_fitting_integral_source_host_peak_bytes(
    const CudaDensityFittingIntegralSource* source) noexcept;

/** Maximum per-system nuclear-coordinate count represented by a source. */
std::size_t cuda_density_fitting_integral_source_coordinate_count(
    const CudaDensityFittingIntegralSource* source) noexcept;

/** Cumulative generated three-center value traffic owned by a source. */
struct CudaDensityFittingSourceCounters {
  std::uint64_t generated_value_bytes{};
  std::uint64_t generated_value_tiles{};
};

CudaDensityFittingSourceCounters cuda_density_fitting_integral_source_counters(
    const CudaDensityFittingIntegralSource* source) noexcept;

/** Generated-value counters for the integral source owned by a prepared J/K plan. */
CudaDensityFittingSourceCounters cuda_density_fitting_jk_plan_source_counters(
    const CudaDensityFittingJkPlan* plan) noexcept;

/** Validate the fixed dimensions/device associated with a source handle. */
bool cuda_density_fitting_integral_source_matches(const CudaDensityFittingIntegralSource* source,
                                                  int device_id, std::size_t batch_size,
                                                  std::size_t nbf, std::size_t naux) noexcept;

/** Compare the frozen generated arithmetic, scheduling and radial policy. */
bool cuda_density_fitting_integral_source_policy_matches(
    const CudaDensityFittingIntegralSource*, const cuda_execution::CudaDfSourcePolicy&) noexcept;

/** Compare immutable per-item source geometry and basis by value before response. */
bool cuda_density_fitting_integral_source_geometry_matches(
    const CudaDensityFittingIntegralSource* source, std::size_t system, const core::System& orbital,
    const core::System& auxiliary) noexcept;

/** Prepare a generated J/K plan; full dimensions retain B, partial ones stream. */
generativeqc_status create_cuda_density_fitting_jk_plan_from_source(
    int device_id, CudaDensityFittingIntegralSource** source, std::size_t batch_size,
    std::size_t nbf, std::size_t naux, const std::vector<double>& metrics,
    double relative_threshold, std::size_t auxiliary_tile, std::size_t ao_pair_tile,
    CudaDensityFittingJkPlan** plan, std::vector<CudaDensityFittingMetricDiagnostic>& diagnostics,
    std::string& detail);

/** Prepare the planner's explicit tensor-storage choice independently of K Q.
 * Retained storage requires complete AO rows, but contraction auxiliaries may
 * be bounded. Setup borrows K scratch to generate raw panels once and writes
 * all transformed Q directly into retained B. The source-transfer contract is
 * identical to the compatibility overload, which keeps its existing ABI.
 */
generativeqc_status create_cuda_density_fitting_jk_plan_from_source(
    int device_id, CudaDensityFittingIntegralSource** source, std::size_t batch_size,
    std::size_t nbf, std::size_t naux, const std::vector<double>& metrics,
    double relative_threshold, std::size_t auxiliary_tile, std::size_t ao_pair_tile,
    CudaDensityFittingJkPlan** plan, std::vector<CudaDensityFittingMetricDiagnostic>& diagnostics,
    std::string& detail, bool retain_three_center);

/** Explicit physical-source representation and occupied scratch reservation.
 * Packed storage retains raw A and B directly, without a dense intermediate.
 * Dense overloads retain their existing source-transfer and tensor contracts.
 * automatic_rhf_rank is a method-authorized reservation hint; zero means no
 * automatic SCF storage. Explicit occupied mode retains its own reservation.
 */
generativeqc_status create_cuda_density_fitting_jk_plan_from_source(
    int device_id, CudaDensityFittingIntegralSource** source, std::size_t batch_size,
    std::size_t nbf, std::size_t naux, const std::vector<double>& metrics,
    double relative_threshold, std::size_t auxiliary_tile, std::size_t ao_pair_tile,
    CudaDensityFittingJkPlan** plan, std::vector<CudaDensityFittingMetricDiagnostic>& diagnostics,
    std::string& detail, bool retain_three_center, DfValueStorageOptions storage,
    std::size_t automatic_rhf_rank = 0);

/** CUDA-only recovery of an otherwise rejected value plan using live metric capacity.
 * No numeric workspace is allocated by the quote. The from-source overload
 * rechecks the provider requirement before allocating that workspace. */
[[nodiscard]] std::optional<std::size_t> quote_cuda_df_metric_workspace(int device_id,
                                                                        std::size_t naux) noexcept;
generativeqc_status create_cuda_density_fitting_jk_plan_from_source(
    int device_id, CudaDensityFittingIntegralSource** source, std::size_t batch_size,
    std::size_t nbf, std::size_t naux, const std::vector<double>& metrics,
    double relative_threshold, std::size_t auxiliary_tile, std::size_t ao_pair_tile,
    CudaDensityFittingJkPlan** plan, std::vector<CudaDensityFittingMetricDiagnostic>& diagnostics,
    std::string& detail, bool retain_three_center, DfValueStorageOptions storage,
    std::size_t automatic_rhf_rank, std::optional<std::size_t> metric_workspace_cap);

/** Generate one public-basis transformed three-center tile on `stream`. */
generativeqc_status generate_cuda_density_fitting_transformed_tile(
    CudaDensityFittingIntegralSource* source, std::size_t system, std::size_t pair_begin,
    std::size_t pair_count, std::size_t auxiliary_begin, std::size_t auxiliary_count,
    std::int64_t derivative_coordinate, const double* inverse_square_root, void* stream,
    double* output, std::string& detail);

/**
 * Generate raw A[mu,nu,P] in row-major [pair][auxiliary] order on `stream`.
 * Pairs use pair=mu*nbf+nu with unit weight (no symmetry compression).
 * Empty extents at valid offsets are no-ops; stream/output must remain valid.
 */
generativeqc_status generate_cuda_density_fitting_raw_tile(
    CudaDensityFittingIntegralSource* source, std::size_t system, std::size_t pair_begin,
    std::size_t pair_count, std::size_t auxiliary_begin, std::size_t auxiliary_count,
    std::int64_t derivative_coordinate, void* stream, double* output, std::string& detail);

/** Generate raw zero-order A[mu,nu,P] for unit-weight lower AO pairs.
 * pair=mu*(mu+1)/2+nu, nu<=mu; output remains [pair][auxiliary]. This
 * shares the physical source, normalization and strict FP64 value contract.
 * A budgeted prepared Hermite source can reuse E for this packed consumer;
 * otherwise the ordinary raw source recurrence is used. The caller folds off-diagonal
 * density weights and expands the symmetric result. No metric is applied.
 */
generativeqc_status generate_cuda_density_fitting_packed_raw_tile(
    CudaDensityFittingIntegralSource* source, std::size_t system, std::size_t pair_begin,
    std::size_t pair_count, std::size_t auxiliary_begin, std::size_t auxiliary_count, void* stream,
    double* output, std::string& detail);

/** Raw zero-order [pair,aux] values from one immutable single-system source
 * into caller storage on a borrowed stream. Unlike the compatibility source
 * API this never changes the current device. No fitted J/K scratch or occupied
 * projection lease is touched; all auxiliaries are emitted without compression.
 */
generativeqc_status enqueue_cuda_density_fitting_raw_values(
    CudaDensityFittingIntegralSource* source, std::size_t pair_begin, std::size_t pair_count,
    void* stream, double* output, std::string& detail);

/** Raw value expansion for cancellation-sensitive orbital contractions.
 * Each disjoint caller-owned buffer has pair_count*auxiliary_count doubles in
 * the ordinary full-pair layout; the value is high+low. One source traversal
 * retains low-angular primitive and contraction residuals in FP64. Consume
 * both components before reusing either buffer on the supplied stream.
 * This API selects its own canonical value math and one-lane schedule;
 * experimental ordinary-tile math/mapping overrides do not apply to it.
 * Source diagnostics count both component arrays in generated_value_bytes.
 * The metric, rank, AO conventions and ordinary/derivative tile APIs are unchanged.
 */
generativeqc_status generate_cuda_density_fitting_raw_expansion(
    CudaDensityFittingIntegralSource* source, std::size_t system, std::size_t pair_begin,
    std::size_t pair_count, std::size_t auxiliary_begin, std::size_t auxiliary_count, void* stream,
    double* high, double* low, std::string& detail);

/** Generate one auxiliary-metric derivative row tile on `stream`. */
generativeqc_status generate_cuda_density_fitting_metric_derivative_tile(
    CudaDensityFittingIntegralSource* source, std::size_t system, std::size_t auxiliary_row_begin,
    std::size_t auxiliary_row_count, std::int64_t derivative_coordinate, void* stream,
    double* output, std::string& detail);

/** Return the fixed batch cardinality owned by a prepared plan. */
std::size_t cuda_density_fitting_jk_plan_batch_size(const CudaDensityFittingJkPlan* plan) noexcept;

/** Record the HF selector's allowance on a freshly created plan; this changes
 * cache identity only, never existing allocations. Zero denotes compatibility. */
void set_cuda_density_fitting_scf_value_budget(CudaDensityFittingJkPlan* plan,
                                               std::size_t budget) noexcept;
/** Read the exact value allowance that selected this cached HF plan. */
std::size_t cuda_density_fitting_scf_value_budget(const CudaDensityFittingJkPlan* plan) noexcept;
/** Representation frozen in this owner, independent of ambient selectors. */
DfPairStorage cuda_density_fitting_pair_storage(const CudaDensityFittingJkPlan* plan) noexcept;

/** Whether a cached plan reserved storage for the current SCF exchange policy.
 * High-level callers rebuild on mismatch; low-level SCF calls cannot enable
 * occupied factors on a plan created with only the dense reservation.
 */
bool cuda_density_fitting_scf_policy_matches(const CudaDensityFittingJkPlan* plan) noexcept;
/** Verify a borrowed item's dimensions and the value-side metric cutoff before
 * binding an independent Fock/response view. */
bool cuda_density_fitting_jk_plan_matches(const CudaDensityFittingJkPlan* plan, std::size_t item,
                                          std::size_t nbf, std::size_t naux,
                                          double relative_threshold) noexcept;

/** Admit immutable generated raw panels within a separate host value allowance.
 * Existing GPU-resident values and imported tensors retain their schedule.
 * Optional host allocation refusal succeeds without a cache. Diagnostics charge
 * the complete retained payload before any consuming SCF is started. */
generativeqc_status prepare_cuda_density_fitting_host_panels(
    CudaDensityFittingJkPlan* plan, std::size_t host_budget,
    std::vector<CudaDensityFittingMetricDiagnostic>& diagnostics, std::string& detail);
/** Resource-policy changes invalidate a prepared host source, including refusal. */
bool cuda_density_fitting_host_policy_matches(const CudaDensityFittingJkPlan* plan) noexcept;

/** Scalar state returned by the device-resident DF SCF loop. */
struct CudaDensityFittingDeviceScfItem {
  generativeqc_status status{GENERATIVEQC_STATUS_INTERNAL_ERROR};
  bool converged{};
  unsigned iterations{};
  double energy{};
  double energy_change{};
  double density_rms{};
  /** Completed physical RHF assembly passes, including inactive-lane work. */
  std::uint64_t fock_builds{};
};

/** Metric conditioning, workspace, and device-allocation diagnostics. */
struct CudaDensityFittingMetricDiagnostic {
  /** Zero-based item within the prepared CUDA DF plan. */
  std::size_t system_index{};
  /** Fleet bucket that owns this plan; zero for direct plan construction. */
  std::size_t bucket_id{};
  std::size_t effective_rank{};
  double absolute_threshold{};
  double condition_number{};
  /** Preparation-time fixed-cutoff response admission, independent of rank.
   * A truncated metric may be safe; an unresolved cutoff is not. */
  bool response_valid{};
  std::size_t solver_device_workspace_bytes{};
  std::size_t solver_host_workspace_bytes{};
  /** Persistent device bytes retained after setup (all batch systems). */
  std::size_t device_resident_bytes{};
  /** Conservative value/SCF plan setup peak; force bridge storage is separate. */
  std::size_t peak_device_bytes{};
  /** Host bytes retained for streamed raw values and inverse metrics. */
  std::size_t host_resident_bytes{};
  /** Conservative value-plan host setup peak; force bridge storage is separate. */
  std::size_t peak_host_bytes{};
  /** Resolved DF resource policy attached by the high-level owner. */
  std::size_t resolved_value_budget_bytes{};
  std::size_t resolved_response_budget_bytes{};
  std::size_t resolved_headroom_bytes{};
  std::size_t observed_free_device_bytes{};
  std::size_t observed_total_device_bytes{};
  std::uint32_t resource_policy_version{};
  bool resource_probe_live{};
  /** Auxiliary tile selected by the planner/backend. */
  std::size_t auxiliary_tile{};
  /** True when transformed three-center values use host-backed tile streaming. */
  bool streamed{};
  /** Persistent representation/capacity, distinct from derivative weight packing. */
  DfPairStorage pair_storage{DfPairStorage::Dense};
  std::size_t stored_factor_bytes{}, raw_factor_bytes{}, contraction_scratch_bytes{};
  /** Generated pageable raw A, distinct from resident GPU factors. */
  std::size_t host_raw_factor_bytes{};
  std::size_t occupied_rank_capacity{};
  /** Default-admitted tensor-free pure-J owner (false = fallback/rollback);
   * its buffers are included in totals above. */
  bool md_coulomb{};
  std::size_t md_coulomb_device_bytes{};
};

/**
 * Prepare a persistent homogeneous CUDA DF J/K bucket.
 *
 * Metrics use [system][P][Q] row-major storage and three-center integrals use
 * [system][mu][nu][P]. Metric eigendecomposition, inverse-square-root
 * construction, and the three-center metric transform execute on the selected
 * device. When both tile dimensions cover the full tensor, the transformed
 * B(mu,nu,Q) tensor remains resident afterward; smaller auxiliary or AO-pair
 * tiles select a host-backed streaming mode that keeps only active tiles on
 * the device.
 *
 * `auxiliary_tile` bounds the two RI-K GEMM intermediates. Passing zero selects
 * the resident full-auxiliary default; budgeted callers should use the tiled
 * entry point to request a smaller streamed tile.
 */
generativeqc_status create_cuda_density_fitting_jk_plan(
    int device_id, std::size_t batch_size, std::size_t nbf, std::size_t naux,
    const std::vector<double>& metrics, const std::vector<double>& three_center,
    double relative_threshold, std::size_t auxiliary_tile, CudaDensityFittingJkPlan** plan,
    std::vector<CudaDensityFittingMetricDiagnostic>& diagnostics, std::string& detail,
    std::size_t automatic_rhf_rank = 0);

/**
 * Planner-aware variant that also bounds the staged AO-pair tile.  The
 * compatibility entry point above uses the complete AO matrix as its pair
 * tile; CUDA fleet callers pass the planner's smaller value here when a
 * memory budget requires raw/AO-pair streaming.
 */
generativeqc_status create_cuda_density_fitting_jk_plan_tiled(
    int device_id, std::size_t batch_size, std::size_t nbf, std::size_t naux,
    const std::vector<double>& metrics, const std::vector<double>& three_center,
    double relative_threshold, std::size_t auxiliary_tile, std::size_t ao_pair_tile,
    CudaDensityFittingJkPlan** plan, std::vector<CudaDensityFittingMetricDiagnostic>& diagnostics,
    std::string& detail, std::size_t automatic_rhf_rank = 0);

/**
 * Build batched RHF RI-J/K matrices on the plan's non-blocking CUDA stream.
 *
 * The closed-shell density includes double occupation. Returned matrices are
 * row-major and the caller forms the standard HF term as J - 0.5 K. `terms`
 * skips unrequested contractions and downloads; absent host outputs are empty.
 * The prepared plan retains its accounted scratch capacity for later replays.
 */
generativeqc_status execute_cuda_density_fitting_rhf_jk(CudaDensityFittingJkPlan* plan,
                                                        const std::vector<double>& density,
                                                        std::vector<double>& coulomb,
                                                        std::vector<double>& exchange,
                                                        std::string& detail,
                                                        JkTermSelection terms = {});

/**
 * Build batched UHF RI-J/K matrices on the plan's non-blocking CUDA stream.
 *
 * Coulomb uses alpha + beta density. Each exchange matrix uses only its
 * matching spin density, so F_sigma = H + J - K_sigma.
 */
generativeqc_status execute_cuda_density_fitting_uhf_jk(
    CudaDensityFittingJkPlan* plan, const std::vector<double>& alpha_density,
    const std::vector<double>& beta_density, std::vector<double>& coulomb,
    std::vector<double>& alpha_exchange, std::vector<double>& beta_exchange, std::string& detail,
    JkTermSelection terms = {});

/**
 * Build one RHF J/K item without packing a complete batch on the host.
 *
 * The plan still owns the fixed batch-stride device buffers, but only the
 * selected item's density and outputs cross the host/device boundary. This is
 * used by bucket finalization under a positive memory budget.
 */
generativeqc_status execute_cuda_density_fitting_rhf_jk_item(
    CudaDensityFittingJkPlan* plan, std::size_t system, const std::vector<double>& density,
    std::vector<double>& coulomb, std::vector<double>& exchange, std::string& detail,
    JkTermSelection terms = {});

/** UHF counterpart of the bounded item-level J/K helper. */
generativeqc_status execute_cuda_density_fitting_uhf_jk_item(
    CudaDensityFittingJkPlan* plan, std::size_t system, const std::vector<double>& alpha_density,
    const std::vector<double>& beta_density, std::vector<double>& coulomb,
    std::vector<double>& alpha_exchange, std::vector<double>& beta_exchange, std::string& detail,
    JkTermSelection terms = {});

/**
 * Execute one RHF DF J/K contraction directly from device-resident density
 * matrices.  No host transfer is performed; callers own all device pointers
 * and must keep them valid until the plan stream has completed. Unselected
 * output pointers may be null and are never accessed. Selected outputs are raw
 * and unscaled, in row-major order; external assembly applies coefficients
 * exactly once. Density layout is explicit: the default preserves the legacy
 * column-major SCF buffer convention. Row-major callers reuse the existing
 * transpose staging; nonsymmetric densities retain their orientation.
 */
generativeqc_status execute_cuda_density_fitting_rhf_jk_device(
    CudaDensityFittingJkPlan* plan, const double* density, double* coulomb, double* exchange,
    std::string& detail, JkTermSelection terms = {},
    FockMatrixLayout density_layout = FockMatrixLayout::ColumnMajor);

/** Device-pointer counterpart for unrestricted DF J/K. */
generativeqc_status execute_cuda_density_fitting_uhf_jk_device(
    CudaDensityFittingJkPlan* plan, const double* alpha_density, const double* beta_density,
    double* coulomb, double* alpha_exchange, double* beta_exchange, std::string& detail,
    JkTermSelection terms = {}, FockMatrixLayout density_layout = FockMatrixLayout::ColumnMajor);

/** Mark the DIIS capacity already included in the high-level value allowance.
 * Set only after reserving density_fitting_scf_diis_device_bytes; no allocation
 * is performed here. Cache reuse must match this request as well as its budget. */
void set_cuda_density_fitting_scf_diis_history(CudaDensityFittingJkPlan* plan,
                                               unsigned history) noexcept;
[[nodiscard]] unsigned cuda_density_fitting_scf_diis_history(
    const CudaDensityFittingJkPlan* plan) noexcept;

/**
 * Run batched RHF DF SCF with densities, Fock assembly, eigensolves, and
 * convergence reductions resident on the selected CUDA device.  The host
 * supplies immutable one-electron matrices and an initial density once; only
 * the final density and compact scalar records are copied back.
 * This compatibility overload retains direct fixed-point updates. Production
 * orchestration uses the DIIS-enabled overload below; numerical recovery uses
 * the existing host DIIS loop with its qualified ordinary eigen provider.
 */
generativeqc_status run_cuda_density_fitting_rhf_device_scf(
    CudaDensityFittingJkPlan* plan, const std::vector<double>& hcore,
    const std::vector<double>& orthogonalizer, const std::vector<double>& initial_density,
    const std::vector<std::int32_t>& occupied, const std::vector<double>& nuclear_repulsion,
    unsigned max_iterations, double energy_tolerance, double density_tolerance,
    std::vector<double>& final_density, std::vector<CudaDensityFittingDeviceScfItem>& results,
    std::string& detail);

/** DIIS-enabled overload with a physical overlap and explicitly planned history.
 * Preserves the compatibility overload/ABI, requested iteration limits, and
 * final-state validation. UHF uses one joined-spin history. */
generativeqc_status run_cuda_density_fitting_rhf_device_scf(
    CudaDensityFittingJkPlan* plan, const std::vector<double>& hcore,
    const std::vector<double>& orthogonalizer, const std::vector<double>& initial_density,
    const std::vector<std::int32_t>& occupied, const std::vector<double>& nuclear_repulsion,
    unsigned max_iterations, double energy_tolerance, double density_tolerance,
    std::vector<double>& final_density, std::vector<CudaDensityFittingDeviceScfItem>& results,
    std::string& detail, const std::vector<double>& overlap, unsigned diis_history);

/** Explicit admission from a restricted all-electron HF owner. Orbital stopping
 * requires physical residual storage and the caller's qualified FP64 policy. */
generativeqc_status run_cuda_density_fitting_rhf_device_scf(
    CudaDensityFittingJkPlan* plan, const std::vector<double>& hcore,
    const std::vector<double>& orthogonalizer, const std::vector<double>& initial_density,
    const std::vector<std::int32_t>& occupied, const std::vector<double>& nuclear_repulsion,
    unsigned max_iterations, double energy_tolerance, double density_tolerance,
    std::vector<double>& final_density, std::vector<CudaDensityFittingDeviceScfItem>& results,
    std::string& detail, const std::vector<double>& overlap, unsigned diis_history,
    bool qualified_standard_owner, bool orbital_gradient_convergence = false);

/** UHF counterpart of the device-resident DF SCF loop. */
generativeqc_status run_cuda_density_fitting_uhf_device_scf(
    CudaDensityFittingJkPlan* plan, const std::vector<double>& hcore,
    const std::vector<double>& orthogonalizer, const std::vector<double>& initial_alpha_density,
    const std::vector<double>& initial_beta_density,
    const std::vector<std::int32_t>& alpha_occupied, const std::vector<std::int32_t>& beta_occupied,
    const std::vector<double>& nuclear_repulsion, unsigned max_iterations, double energy_tolerance,
    double density_tolerance, std::vector<double>& final_alpha_density,
    std::vector<double>& final_beta_density, std::vector<CudaDensityFittingDeviceScfItem>& results,
    std::string& detail);

/** DIIS-enabled overload with a physical overlap and explicitly planned history.
 * Preserves the compatibility overload/ABI, requested iteration limits, and
 * final-state validation. UHF uses one joined-spin history. */
generativeqc_status run_cuda_density_fitting_uhf_device_scf(
    CudaDensityFittingJkPlan* plan, const std::vector<double>& hcore,
    const std::vector<double>& orthogonalizer, const std::vector<double>& initial_alpha_density,
    const std::vector<double>& initial_beta_density,
    const std::vector<std::int32_t>& alpha_occupied, const std::vector<std::int32_t>& beta_occupied,
    const std::vector<double>& nuclear_repulsion, unsigned max_iterations, double energy_tolerance,
    double density_tolerance, std::vector<double>& final_alpha_density,
    std::vector<double>& final_beta_density, std::vector<CudaDensityFittingDeviceScfItem>& results,
    std::string& detail, const std::vector<double>& overlap, unsigned diis_history);

void destroy_cuda_density_fitting_jk_plan(CudaDensityFittingJkPlan* plan) noexcept;

}  // namespace generativeqc::scf

#endif
