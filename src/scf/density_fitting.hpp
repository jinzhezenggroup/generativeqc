#ifndef GENERATIVEQC_SCF_DENSITY_FITTING_HPP
#define GENERATIVEQC_SCF_DENSITY_FITTING_HPP

#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

#include "integrals/density_fitting_metric.hpp"
#include "integrals/s_integrals.hpp"
#include "scf/df_preparation_budget.hpp"
#include "scf/df_value_storage.hpp"
#include "scf/fock_build.hpp"

namespace generativeqc::scf {

/** Diagnostic A/B control: retain coordinate-resolved CPU DF derivative tensors. */
[[nodiscard]] bool cpu_materialized_df_derivatives_requested() noexcept;

using DensityFittingMetricFactor = integrals::DensityFittingMetricFactor;

/**
 * Remove linearly dependent metric eigenvectors and form J^(-1/2).
 *
 * Eigenvalues not exceeding `relative_threshold * largest_eigenvalue` are
 * omitted. The returned matrix remains square so later blocked contractions
 * can retain fixed auxiliary indexing while the effective rank is diagnosed.
 */
[[nodiscard]] DensityFittingMetricFactor factor_density_fitting_metric(
    const std::vector<double>& metric, std::size_t dimension, double relative_threshold = 1.0e-10);

/** Metric-orthonormalized three-center tensor B(mu, nu, Q). */
struct DensityFittingThreeCenter {
  std::size_t nbf{};
  std::size_t naux{};
  std::size_t effective_rank{};
  // Row-major values use ((mu * nbf + nu) * naux + Q).
  // The auxiliary dimension remains uncompressed so fixed-topology device
  // plans can preserve their indexing after dependent directions are removed.
  std::vector<double> values;
  // Optional provider-oriented cache: Q-major [Q][mu][nu]. Production CPU
  // preparation retains it for the external dense-LA provider or within the
  // bounded scalar-cache envelope. Absence retains the strided scalar fallback.
  std::vector<double> auxiliary_major_values;
};

/** Compact O(N_aux^2 + N_shells^2) state for streamed matrix-free pure RI-J. */
struct StreamedCoulombDfScfState {
  integrals::StreamedCoulombDfData integrals;
  DensityFittingMetricFactor metric_factor;
  // Pseudoinverse M^+ = R * R^T (naux x naux) where R = M^(-1/2).
  std::vector<double> metric_pseudoinverse;
  // Incremental Coulomb state J[D] = J[D_ref] + J[D - D_ref]:
  // - Mid-SCF (1e-3 < ||D - D_ref||_max <= 0.35 * ||D||_max): chains incremental
  //   delta updates with per-shell-pair delta screening and periodic exact anchor
  //   resets every 8 updates to bound cumulative drift below 1e-13 Ha.
  // - Convergence tail (||D - D_ref||_max <= 1e-3): locks a drift-free exact
  //   anchor so FP64 cancellation noise scales by ||D - D_ref|| (< 1e-15 Ha),
  //   preserving exact dense-DF SCF convergence at tight energy tolerances.
  // Safe as an internal evaluation cache because PreparedFockPlan is non-reentrant.
  mutable std::vector<double> anchor_density;
  mutable std::vector<double> anchor_coulomb;
  mutable std::size_t incremental_updates{0};
#ifdef __EMSCRIPTEN__
  bool supports_exchange{false};
#endif
};

/** Immutable integral state shared by all iterations of a DF SCF solve. */
struct DensityFittingScfData {
  integrals::IntegralData one_electron;
  integrals::DensityFittingIntegralData raw;
  DensityFittingThreeCenter three_center;
  // Populated instead of raw.three_center / three_center.values when pure-Coulomb
  // CPU/WASM DF exceeds the resident three-center memory threshold.
  std::optional<StreamedCoulombDfScfState> streamed_coulomb;
  // The metric cutoff selects the retained Hamiltonian as well as its response.
  // Cached plans must be rebuilt when callers change this numerical control.
  double metric_relative_threshold{};
  /** Zero is Coulomb; positive omega binds this owner to erf(omega*r)/r.
   * Values, metric rank and response must retain the same radial operator. */
  double range_omega{};
  // Resolved execution-resource identity for this prepared owner. A zero public
  // request is resolved once and replayed from this owner rather than probing
  // again during cache reuse.
  DfResolvedBudget resolved_budget{};
  // Geometry and execution policy replace complete dA/dM tensors when the
  // generated two-electron response is selected. Both bases keep real owners.
  std::optional<core::System> df_gradient_orbital, df_gradient_auxiliary;
  unsigned df_gradient_mapping{};
  std::size_t df_gradient_budget{};

  /** A fused response retains topology instead of AO derivative tensors.
   * Geometry and mapping belong to this immutable per-geometry SCF data. */
  std::optional<core::System> one_electron_gradient_system;
  int one_electron_gradient_device{-1};
  unsigned one_electron_gradient_mapping{};
  std::size_t one_electron_gradient_budget{};
  // Early preparation and its device plan must use the same representation.
  // Keep both the user request and the resolved executable layout so changing
  // an explicit/automatic policy retires stale captured J/K work.
  DfPairStorageRequest value_storage_request{DfPairStorageRequest::Automatic};
  DfPairStorage value_storage{DfPairStorage::Dense};
};

/**
 * Apply the symmetric Coulomb-metric inverse square root to (mu nu|P).
 *
 * The returned tensor is B(mu,nu,Q) = sum_P (mu nu|P) J^(-1/2)(P,Q).
 * It is the reusable input shared by the RI-J and RI-K contractions below.
 */
[[nodiscard]] DensityFittingThreeCenter orthonormalize_density_fitting_three_center(
    const std::vector<double>& three_center, std::size_t nbf,
    const DensityFittingMetricFactor& metric_factor, bool build_auxiliary_major = true);

/** Optional occupied-orbital factor for O(N_aux * N_occ * N_bf^2) DF-K.
 *
 * Represents D = occupation_scale * C_occ * C_occ^T where `coefficients` is
 * row-major (nbf x nocc). When supplied, DF-K verifies that the factor matches
 * the supplied AO density before executing the factorized contraction; any
 * mismatch or rank/memory refusal falls back cleanly to exact AO-density DF-K.
 */
struct DensityFittingOccupiedFactor {
  std::size_t nbf{};
  std::size_t nocc{};
  const double* coefficients{};
  double occupation_scale{2.0};
};

/** Coulomb and exchange matrices built from one RHF AO density. */
struct DensityFittingRhfJk {
  std::size_t nbf{};
  std::vector<double> coulomb;
  std::vector<double> exchange;
  CoulombExchangeWork coulomb_exchange_work{};
};

/**
 * Build the host-reference RHF RI-J/K matrices.
 *
 * `density` uses GenerativeQC's existing closed-shell convention and includes the
 * factor of two for doubly occupied orbitals. The caller therefore assembles
 * the standard HF contribution as J - 0.5 K. Unselected raw outputs are empty
 * and their contractions are skipped, including exchange scratch allocation.
 */
[[nodiscard]] DensityFittingRhfJk build_density_fitting_rhf_jk(
    const DensityFittingThreeCenter& three_center, const std::vector<double>& density,
    JkTermSelection terms = {}, const DensityFittingOccupiedFactor* occupied = nullptr);

/** Shared Coulomb and matching-spin exchange matrices for UHF. */
struct DensityFittingUhfJk {
  std::size_t nbf{};
  std::vector<double> coulomb;
  std::vector<double> alpha_exchange;
  std::vector<double> beta_exchange;
  CoulombExchangeWork coulomb_exchange_work{};
};

/**
 * Two-electron RHF density-fitting energy derivative.
 *
 * `derivative` is ordered by nuclear coordinate and contains dE2/dR. The
 * matching `forces` vector contains -dE2/dR.  These are the DF two-electron
 * contributions only; one-electron, nuclear-repulsion, and orbital-Pulay
 * terms belong to the surrounding SCF gradient assembly.  The contraction is
 * evaluated from the raw metric and three-center derivatives, so it includes
 * the auxiliary-metric response (the derivative of the metric pseudoinverse)
 * and is independent of the particular inverse-square-root eigenvector gauge.
 */
struct DensityFittingRhfGradient {
  std::size_t ncoord{};
  std::vector<double> derivative;
  std::vector<double> forces;
};

/** Two-electron UHF density-fitting energy derivative for both spins. */
struct DensityFittingUhfGradient {
  std::size_t ncoord{};
  std::vector<double> derivative;
  std::vector<double> forces;
};

/**
 * Build the RHF DF two-electron analytic gradient from raw integral data.
 *
 * The density uses the same closed-shell, doubly occupied convention as
 * `build_density_fitting_rhf_jk`.  `relative_threshold` is applied to every
 * metric before forming its pseudoinverse, matching the value contraction.
 * Coefficients are signed Fock weights; zero skips that response contraction.
 */
[[nodiscard]] DensityFittingRhfGradient build_density_fitting_rhf_gradient(
    const integrals::DensityFittingIntegralData& integrals, const std::vector<double>& density,
    double relative_threshold = 1.0e-10, JkCoefficients coefficients = {});

/**
 * Build the UHF DF two-electron analytic gradient from raw integral data.
 *
 * Coulomb uses alpha + beta density, while exchange response is evaluated
 * independently for each matching-spin density.
 */
[[nodiscard]] DensityFittingUhfGradient build_density_fitting_uhf_gradient(
    const integrals::DensityFittingIntegralData& integrals,
    const std::vector<double>& alpha_density, const std::vector<double>& beta_density,
    double relative_threshold = 1.0e-10, JkCoefficients coefficients = {1.0, -1.0});
/**
 * Build the RHF DF response by reverse-contracting energy weights into the
 * generated host derivative evaluator. Value tensors remain resident, while
 * coordinate-resolved DF derivative tensors are never required.
 */
[[nodiscard]] DensityFittingRhfGradient build_density_fitting_rhf_weighted_gradient(
    const core::System& orbital_system, const core::System& auxiliary_system,
    const integrals::DensityFittingIntegralData& integrals, const std::vector<double>& density,
    double relative_threshold = 1.0e-10, JkCoefficients coefficients = {}, double omega = 0.0,
    const DensityFittingThreeCenter* precomputed = nullptr);

/** UHF analogue of build_density_fitting_rhf_weighted_gradient. */
[[nodiscard]] DensityFittingUhfGradient build_density_fitting_uhf_weighted_gradient(
    const core::System& orbital_system, const core::System& auxiliary_system,
    const integrals::DensityFittingIntegralData& integrals,
    const std::vector<double>& alpha_density, const std::vector<double>& beta_density,
    double relative_threshold = 1.0e-10, JkCoefficients coefficients = {1.0, -1.0},
    double omega = 0.0, const DensityFittingThreeCenter* precomputed = nullptr);

/** Prepare streamed matrix-free pure-Coulomb DF (O(N_aux^2 + N_shells^2) RAM). */
[[nodiscard]] StreamedCoulombDfScfState prepare_streamed_coulomb_df_scf(
    const core::System& orbital_system, const core::System& auxiliary_system,
    double relative_threshold = 1.0e-10, double screening_tolerance = 1.0e-14);

/** Evaluate streamed matrix-free RI-J potential J[D_tot] in O(N_bf^2 + N_aux^2) RAM. */
[[nodiscard]] std::vector<double> build_streamed_density_fitting_coulomb(
    const StreamedCoulombDfScfState& state, const std::vector<double>& total_density);

#ifdef __EMSCRIPTEN__
/** Exact FP64 CPU fallback anchor callback passed to an external WebGPU RI-J
 * accelerator so it can build exact FP64 anchors while contracting deltas on GPU. */
struct ExternalRijExactAnchorEval {
  bool (*fn)(const void* ctx, const std::vector<double>& density,
             std::vector<double>& out_coulomb) noexcept {};
  const void* ctx{};
};

/** Optional Emscripten-only callback for Resident-VRAM WebGPU Screened FP32
 * Incremental RI-J. Returns true on success; false fails closed cleanly to the
 * built-in CPU streaming MARI-J path. */
using ExternalStreamedRijCallback = bool (*)(const StreamedCoulombDfScfState& state,
                                             const std::vector<double>& total_density,
                                             ExternalRijExactAnchorEval exact_eval,
                                             std::vector<double>& out_coulomb) noexcept;

void set_external_streamed_rij_callback(ExternalStreamedRijCallback callback) noexcept;

/** Exact FP64 CPU fallback anchor callback passed to an external WebGPU RI-K
 * accelerator so it can build exact FP64 anchors while contracting deltas on GPU. */
struct ExternalRikExactAnchorEval {
  bool (*fn)(const void* ctx, const std::vector<double>& density,
             std::vector<double>& out_exchange) noexcept {};
  const void* ctx{};
};

/** Optional Emscripten-only callback for Resident-VRAM WebGPU Sharded FP32
 * Incremental RI-K Exact Exchange (reusing the same screened B slabs as RI-J). */
using ExternalStreamedRikCallback = bool (*)(const StreamedCoulombDfScfState& state,
                                             const std::vector<double>& density,
                                             ExternalRikExactAnchorEval exact_eval,
                                             std::vector<double>& out_exchange) noexcept;

void set_external_streamed_rik_callback(ExternalStreamedRikCallback callback) noexcept;

/** Evaluate streamed matrix-free RI-K exchange K[D] in bounded O(N_bf^2 + N_aux^2) RAM. */
[[nodiscard]] std::vector<double> build_streamed_density_fitting_exchange(
    const StreamedCoulombDfScfState& state, const std::vector<double>& density);
#endif

/** Evaluate streamed matrix-free pure-Coulomb DF nuclear gradient in O(N_bf^2 + N_aux^2) RAM. */
[[nodiscard]] std::vector<double> build_streamed_pure_coulomb_df_weighted_derivative(
    const StreamedCoulombDfScfState& state, const std::vector<double>& total_density,
    double relative_threshold, double coulomb_coefficient);

/**
 * Construct the thresholded Moore--Penrose inverse of a Coulomb metric.
 *
 * CUDA force-response consumers use this explicit factor so the expensive
 * metric algebra is prepared once on the host while all density/tensor
 * contractions remain device-resident.
 */
[[nodiscard]] std::vector<double> density_fitting_metric_pseudoinverse(
    const integrals::DensityFittingIntegralData& integrals, double relative_threshold = 1.0e-10);

/** Apply the self-adjoint Frechet derivative of the spectrally truncated inverse.
 * For a forward response, response is dM and the result is d(M+). In reverse,
 * response is an external bar_(M+) and the result is bar_M. Matrices are full
 * row-major; the symmetric metric uses the symmetric part of response.
 * Retained/discarded mixing uses (f(lambda_i)-f(lambda_j))/(lambda_i-lambda_j),
 * including nonzero discarded eigenvalues. No eigenvector gauge is differentiated.
 * A positive relative_threshold verifies the supplied inverse's active subspace
 * and rejects numerically unresolved rank crossings at its scaled cutoff.
 * Zero preserves legacy callers' inferred active mask; it cannot diagnose the
 * distance to an unknown threshold. Neither mode changes the value-side rank.
 */
[[nodiscard]] std::vector<double> density_fitting_metric_inverse_response(
    const std::vector<double>& metric, const std::vector<double>& inverse,
    const std::vector<double>& response, std::size_t dimension, double relative_threshold = 0.0);

/**
 * Apply the fixed-rank full-Frobenius response of the metric inverse square root.
 *
 * The supplied inverse square root fixes the active spectral branch and must
 * agree with a positive relative threshold when one is provided. Forward and
 * reverse use the same self-adjoint Fréchet map; retained/discarded projector
 * motion is included.
 */
[[nodiscard]] std::vector<double> density_fitting_metric_inverse_square_root_response(
    const std::vector<double>& metric, const std::vector<double>& inverse_square_root,
    const std::vector<double>& response, std::size_t dimension, double relative_threshold = 0.0);

/**
 * Assemble a complete RHF analytic force vector for a DF two-electron
 * energy. This combines the DF response above with orbital one-electron
 * derivatives, the orbital-basis Pulay overlap term, and nuclear repulsion.
 */
[[nodiscard]] std::vector<double> build_density_fitting_rhf_forces(
    const integrals::IntegralData& one_electron,
    const integrals::DensityFittingIntegralData& density_fitting,
    const std::vector<double>& density, const std::vector<double>& weighted_density,
    double relative_threshold = 1.0e-10);

/** Complete UHF analytic forces including one-electron and Pulay terms. */
[[nodiscard]] std::vector<double> build_density_fitting_uhf_forces(
    const integrals::IntegralData& one_electron,
    const integrals::DensityFittingIntegralData& density_fitting,
    const std::vector<double>& alpha_density, const std::vector<double>& beta_density,
    const std::vector<double>& alpha_weighted_density,
    const std::vector<double>& beta_weighted_density, double relative_threshold = 1.0e-10);

/**
 * Build the host-reference UHF RI-J/K matrices.
 *
 * Coulomb uses alpha + beta density, while each exchange matrix uses only its
 * matching spin density. The caller assembles F_sigma = H + J - K_sigma.
 */
[[nodiscard]] DensityFittingUhfJk build_density_fitting_uhf_jk(
    const DensityFittingThreeCenter& three_center, const std::vector<double>& alpha_density,
    const std::vector<double>& beta_density, JkTermSelection terms = {},
    const DensityFittingOccupiedFactor* alpha_occupied = nullptr,
    const DensityFittingOccupiedFactor* beta_occupied = nullptr);

/** Deterministic storage and contraction policy under a DF value allowance. */
struct DensityFittingTilePlan {
  std::size_t batch_tile{};
  std::size_t ao_pair_tile{};
  std::size_t auxiliary_tile{};
  std::size_t occupied_tile{};
  std::size_t peak_workspace_bytes{};
  // Independent of auxiliary_tile: generated B can be retained with bounded K Q.
  bool stores_full_three_center{};
  DfValueStorageOptions value_storage{};
  // Nonzero only when this budget admits automatic RHF factors. Pass the hint
  // to native creation; a dense fallback must not restore an unused charge.
  std::size_t automatic_rhf_rank{};
};

/** A valid DF shape has no tile fitting the requested positive allowance.
 * Keep the shape-query invalid-argument contract while allowing execution
 * adapters to report resource exhaustion separately from malformed inputs. */
class DensityFittingBudgetError : public std::invalid_argument {
 public:
  DensityFittingBudgetError()
      : std::invalid_argument("DF memory budget cannot hold the metric and one contraction tile") {}
};

/**
 * Select batch, AO-pair, auxiliary, and occupied tiles under a byte budget.
 *
 * A zero budget selects the deterministic implementation defaults. Positive
 * budgets are hard limits and fail when the metric plus one minimal tile does
 * not fit.
 *
 * The permanent metric inverse square root is included in the budget. The
 * planner never requires the full `(mu nu|P)` tensor when one minimal tile
 * fits, and throws when even the metric plus a one-element tile cannot fit.
 * Positive budgets first consider B retention with independently bounded K Q.
 * generated_source permits reusing contraction staging for raw materialization;
 * callers must pass stores_full_three_center to the source plan adapter. Explicit
 * host-tensor plans additionally need their raw upload during setup.
 * automatic_rhf_rank authorizes optional SCF factor reservation for a known
 * RHF occupation. Zero keeps dense accounting. Streamed generated plans may
 * reserve factors when source-first projection reduces raw work; factors never
 * force an otherwise resident dense plan to stream. Explicit occupied retains
 * its conservative reservation independently of automatic profitability.
 */
[[nodiscard]] DensityFittingTilePlan plan_density_fitting_tiles(
    std::size_t batch_size, std::size_t nbf, std::size_t naux, std::size_t occupied,
    std::size_t memory_budget_bytes, std::size_t fixed_device_bytes = 0,
    bool generated_source = false, std::size_t automatic_rhf_rank = 0);

/** Bounded generated singleton panels for a method-owned vector Coulomb plan.
 * This explicit work preference keeps the full positive caller allowance; it
 * does not simulate memory pressure or reserve an unused resident raw tensor.
 * Metric, generic fallback panels and SCF scratch remain fully charged. */
[[nodiscard]] DensityFittingTilePlan plan_streamed_density_fitting_tiles(
    std::size_t nbf, std::size_t naux, std::size_t memory_budget_bytes,
    std::size_t fixed_device_bytes = 0);

/** Live CUDA retry using a metric setup quote that the native owner must recheck. */
[[nodiscard]] DensityFittingTilePlan plan_quoted_streamed_density_fitting_tiles(
    std::size_t nbf, std::size_t naux, std::size_t memory_budget_bytes,
    std::size_t fixed_device_bytes, std::size_t metric_workspace_bytes);

/** Live retry for a generated singleton RHF source. Keep ordinary dense
 * resident/streamed selection and occupied-factor work checks. The runtime
 * must recheck the metric quote against the actual setup operands. */
[[nodiscard]] DensityFittingTilePlan plan_quoted_rhf_density_fitting_tiles(
    std::size_t nbf, std::size_t naux, std::size_t occupied, std::size_t memory_budget_bytes,
    std::size_t fixed_device_bytes, std::size_t automatic_rhf_rank,
    std::size_t metric_workspace_bytes);

/** Explicit packed resident plan with bounded dense fallback panels.
 * Retaining raw A is the default; the single-factor experiment regenerates
 * source slices for force response instead of retaining a second full tensor.
 * Insufficient positive budgets fail explicitly.
 */
[[nodiscard]] DensityFittingTilePlan plan_packed_density_fitting_tiles(
    std::size_t batch_size, std::size_t nbf, std::size_t naux, std::size_t rank_capacity,
    std::size_t memory_budget_bytes, std::size_t fixed_device_bytes = 0,
    std::size_t automatic_rhf_rank = 0, bool retain_raw = true);

/** Resolve dense/packed value storage from the requested policy and executable
 * resource plan. Automatic promotion is bounded to singleton RHF, a
 * method-owned restricted occupation reservation, or a restricted physical
 * Coulomb-only Fock owner. The latter uses rank zero, with no occupied-factor
 * lease. Arbitrary-density callers retain dense storage. Eligible owners can
 * replace streamed values with one packed owner under the same allowance.
 * For resident dense values the work crossover is 128 MiB for Coulomb-only
 * and 1 GiB for occupied exchange. It preserves the requested projection.
 */
[[nodiscard]] DensityFittingTilePlan plan_requested_density_fitting_tiles(
    DfPairStorageRequest request, std::size_t batch_size, std::size_t nbf, std::size_t naux,
    std::size_t occupied, std::size_t packed_rank_capacity, std::size_t memory_budget_bytes,
    std::size_t fixed_device_bytes = 0, bool generated_source = false,
    std::size_t automatic_rhf_rank = 0, bool allow_method_owned_packing = false);

/** Admit a method-owned singleton restricted resident B within the resolved
 * total envelope. Only live automatic budgets may rebalance value/response
 * capacity; explicit caps and probe-failure budgets retain their original split.
 * The caller must validate the restricted occupation and automatic selector;
 * a restricted, physical J-only owner may explicitly admit rank zero without
 * acquiring an occupied projection. Prefer the existing 20% response margin.
 * If that loses B or the requested complete U, spend only the minimum extra
 * fractional slack within observed free bytes minus reserved headroom, while
 * retaining the complete shape-derived response floor. Explicit caps and
 * unavailable complete storage retain their bounded fallback. */
[[nodiscard]] DfResolvedBudget resolve_method_owned_df_resident_budget(
    const DfResolvedBudget& budget, std::size_t nbf, std::size_t naux, std::size_t restricted_rank,
    std::size_t source_device_bytes, bool allow_zero_rank_coulomb = false);

/** Shape-only ceiling for the extra resident promotion above the base DF
 * policy targets. Uses the actual packed planner and the same complete response
 * floor as promotion, without a resource probe or numerical work. A fleet bound
 * must take the maximum with df_budget_targets and include separate source/setup
 * lifetimes. This query neither admits a method nor changes an explicit cap. */
[[nodiscard]] std::size_t method_owned_df_resident_capacity(std::size_t nbf, std::size_t naux,
                                                            std::size_t restricted_rank,
                                                            std::size_t source_device_bytes);

/** Optional immutable source preparation may borrow fractional live headroom,
 * bounded by the existing shape-only resident ceiling and unchanged response
 * allowance. Explicit caps/response overrides and missing probes cannot grow.
 * This is an admission ceiling; charge only the successfully retained bytes. */
[[nodiscard]] std::size_t method_owned_df_optional_value_capacity(
    const DfResolvedBudget& budget, std::size_t nbf, std::size_t naux, std::size_t restricted_rank,
    std::size_t source_device_bytes, bool allow_zero_rank_coulomb = false);

/** Additional lazy SCF DIIS capacity, conservatively covering joined-spin UHF.
 * Add this to fixed_device_bytes before choosing K panels, and to native
 * plan diagnostics when the SCF owner requests a history. Includes overlap,
 * residual/packing scratch, histories, Gram solve and per-item ring controls.
 * Histories below two need no storage; overflow saturates to SIZE_MAX. */
[[nodiscard]] std::size_t density_fitting_scf_diis_device_bytes(std::size_t batch_size,
                                                                std::size_t nbf,
                                                                unsigned history) noexcept;

/** Shape-only capacity of the current bounded DF source's owned uploads.
 * Counts include the combined orbital/auxiliary/dummy basis across the batch;
 * transform_elements counts both public-to-Cartesian transform matrices.
 */
[[nodiscard]] std::size_t density_fitting_source_metadata_bytes(
    std::size_t batch, std::size_t atoms, std::size_t shells, std::size_t cartesian_aos,
    std::size_t primitives, std::size_t transform_elements);

namespace detail {

/** Validate a DF three-center tensor (shape, rank, finiteness, and exact
 * pair-major vs Q-major layout agreement) once for immutable prepared owners. */
void validate_density_fitting_three_center(const DensityFittingThreeCenter& three_center);

/** Precompute per-column auxiliary norms s[lam] = max_mu ||B_{mu, lam, :}||_2
 * in parallel for O(N_bf^2) exchange-residual checks on prepared DF owners.
 * Returns an empty vector if any squared norm is non-finite or allocation fails. */
[[nodiscard]] std::vector<double> compute_density_fitting_col_norms(
    const DensityFittingThreeCenter& three_center);

/** Pre-validated host RHF RI-J/K builder for immutable prepared providers.
 * Skips redundant per-iteration three-center tensor validation and reuses
 * precomputed column norms when supplied. */
[[nodiscard]] DensityFittingRhfJk build_density_fitting_rhf_jk_validated(
    const DensityFittingThreeCenter& three_center, std::span<const double> col_b_norm,
    const std::vector<double>& density, JkTermSelection terms = {},
    const DensityFittingOccupiedFactor* occupied = nullptr);

/** Pre-validated host UHF RI-J/K builder for immutable prepared providers. */
[[nodiscard]] DensityFittingUhfJk build_density_fitting_uhf_jk_validated(
    const DensityFittingThreeCenter& three_center, std::span<const double> col_b_norm,
    const std::vector<double>& alpha_density, const std::vector<double>& beta_density,
    JkTermSelection terms = {}, const DensityFittingOccupiedFactor* alpha_occupied = nullptr,
    const DensityFittingOccupiedFactor* beta_occupied = nullptr);

}  // namespace detail

}  // namespace generativeqc::scf

#endif
