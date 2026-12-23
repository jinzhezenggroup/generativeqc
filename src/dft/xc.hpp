#ifndef GENERATIVEQC_DFT_XC_HPP
#define GENERATIVEQC_DFT_XC_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dft/ao_grid.hpp"
#include "dft/density_source.hpp"
#include "dft/grid.hpp"
#include "dft/semilocal_point_value.hpp"
#include "dft/xc_user_expression_ks_abi.hpp"

namespace generativeqc::dft {

enum class SemilocalFamily : std::uint32_t;
struct CudaXcPointProgram;

/** LDA tail-v1: exact positive-density formula, analytic zero-density limit,
 * and explicit rejection of negative or non-finite density. No clipping or
 * density floor changes either the energy or its first derivative. */
inline constexpr const char* kLdaTailPolicy = "lda-tail-v1";
/** PBE tail-v1 keeps the exact vacuum limit and requires all non-vacuum
 * features to remain in the audited interior-v1 domain. It never clips a
 * density or reduced gradient; unsupported tail points are rejected. */
inline constexpr const char* kPbeTailPolicy = "pbe-tail-v1";
/** Exact low-density PBE algebra with a declared C2 spin-endpoint extension;
 * no PBE-to-LDA fallback. The historical with_tail entry names are retained
 * for internal callers; the prepared numerical identity is versioned here. */
inline constexpr const char* kPbeProductionTailPolicy = "semilocal-scaled-v1/pbe-spin-c2-1e-18";

/** Compatibility names for the already registered CPU spin compositions. */
inline constexpr const char* kLdaSpinTailPolicy = "lda-spin-tail-v2-sixth-root";
inline constexpr const char* kPbeSpinProductionTailPolicy = kPbeProductionTailPolicy;
/** Only the numerically null far tail is modified; the quintic switch is C2
 * and its density derivative is included in the generalized-KS potential. */
inline constexpr const char* kR2scanProductionTailPolicy = "r2scan-tail-c2-v1/n=1e-56:1e-52";

struct XcIntegral {
  double energy{};
  double electrons{};
  std::vector<double> potential;
  std::size_t points{};
  XcDensityDiagnostic density_diagnostic;
};

/** Bounded prepared CPU AO-grid values for repeated fixed-geometry RKS builds.
 * Layout matches AoBasis::evaluate over the complete grid: jet-major, then
 * point, then AO. Scientific grid/basis identity remains owned by the caller. */
struct RksAoCache {
  unsigned order{};
  std::size_t points{};
  std::size_t nao{};
  std::vector<double> jets;

  [[nodiscard]] std::size_t numeric_capacity_bytes() const noexcept;
};

[[nodiscard]] std::size_t rks_ao_cache_bytes(const AoBasis& basis, const MolecularGrid& grid,
                                             unsigned order);
RksAoCache prepare_rks_ao_cache(const AoBasis& basis, const MolecularGrid& grid, unsigned order);

/** Immutable linear GGA fields for one accepted RKS density.
 *
 * Values are point-major [rho, grad_x, grad_y, grad_z]. They are valid only
 * for the exact basis/grid/density identity owned by the caller.
 */
struct RksGgaFeatureCache {
  std::size_t points{};
  std::size_t nao{};
  std::vector<double> values;

  [[nodiscard]] std::size_t numeric_capacity_bytes() const noexcept;
};

struct XcIntegralWithRksGgaFeatures {
  XcIntegral integral;
  RksGgaFeatureCache features;
};

struct SpinXcIntegral {
  double energy{};
  std::array<double, 2> electrons{};
  std::array<std::vector<double>, 2> potential;
  std::size_t points{};
};

/** Fixed-model exact incremental PBE prototype for #237.
 *
 * anchor_density is the accepted reference state and delta_density is a signed
 * AO-matrix increment. Linear D0 grid features come from the accepted anchor
 * (retained or freshly contracted); signed delta-D features are contracted
 * independently and added before any nonlinear invariant/functional evaluation.
 * potential_difference is Vxc[D0+delta-D] - Vxc[D0], assembled
 * from exact coefficient differences; no fxc linearization or local skipping
 * is used.
 */
struct ExactIncrementalXcIntegral {
  XcIntegral total;
  double anchor_energy{};
  double energy_difference{};
  std::vector<double> potential_difference;
};

ExactIncrementalXcIntegral integrate_pbe_rks_incremental_exact(
    const AoBasis& basis, const MolecularGrid& grid, const std::vector<double>& anchor_density,
    const std::vector<double>& delta_density, std::size_t tile_points = 256,
    double exchange_scale = 1.0, double correlation_scale = 1.0,
    const RksGgaFeatureCache* anchor_features = nullptr, const RksAoCache* cache = nullptr);

/** Integrate unpolarized PBE for an RHF total AO density. */
XcIntegral integrate_pbe_rks(const AoBasis& basis, const MolecularGrid& grid,
                             const std::vector<double>& density, std::size_t tile_points = 256,
                             XcDensitySource source = {});

/** Integrate PBE with the explicit scaled-v1 domain policy. */
XcIntegral integrate_pbe_rks_with_tail(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& density,
                                       std::size_t tile_points = 256, XcDensitySource source = {});

XcIntegral integrate_pbe_rks_with_tail_scaled(const AoBasis& basis, const MolecularGrid& grid,
                                              const std::vector<double>& density,
                                              std::size_t tile_points, XcDensitySource source,
                                              double exchange_scale, double correlation_scale);

/** Same PBE integration using an immutable prepared order-1 AO grid. */
XcIntegral integrate_pbe_rks_with_tail_scaled_cached(
    const AoBasis& basis, const MolecularGrid& grid, const std::vector<double>& density,
    std::size_t tile_points, XcDensitySource source, double exchange_scale,
    double correlation_scale, const RksAoCache& cache);

/** Full PBE build that retains the exact linear GGA fields from the same
 * traversal. Used by safeguarded incremental XC so anchor replacement does not
 * require a second AO/density contraction.
 */
XcIntegralWithRksGgaFeatures integrate_pbe_rks_with_tail_scaled_retaining_features(
    const AoBasis& basis, const MolecularGrid& grid, const std::vector<double>& density,
    std::size_t tile_points, XcDensitySource source, double exchange_scale,
    double correlation_scale, const RksAoCache* cache = nullptr);

/** Integrate unpolarized LDA_XC_PW for an RHF total AO density. */
XcIntegral integrate_lda_xc_pw_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density,
                                   std::size_t tile_points = 256, XcDensitySource source = {});

/** Integrate spin-polarized LDA_XC_PW for separate alpha/beta AO densities.
 * Uses the analytic LDA spin limit, including an empty spin channel. */
SpinXcIntegral integrate_lda_xc_pw_uks(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& alpha_density,
                                       const std::vector<double>& beta_density,
                                       std::size_t tile_points = 256);

/** PBE with independent spin densities and the versioned point-domain policy. */
SpinXcIntegral integrate_pbe_uks(const AoBasis& basis, const MolecularGrid& grid,
                                 const std::vector<double>& alpha_density,
                                 const std::vector<double>& beta_density,
                                 std::size_t tile_points = 256);

SpinXcIntegral integrate_pbe_uks_scaled(const AoBasis& basis, const MolecularGrid& grid,
                                        const std::vector<double>& alpha_density,
                                        const std::vector<double>& beta_density,
                                        std::size_t tile_points, double exchange_scale,
                                        double correlation_scale);
/** Generated B3-family GGA point result.  B3LYP uses the production-tail-v1
 * analytic endpoint continuation; CAM-B3LYP remains on the audited interior-v1
 * domain. Full-/range-separated exact exchange stays with common Fock providers.
 */
inline constexpr const char* kB3lypProductionTailPolicy =
    "b3lyp-vwn-rpa-tail-v1/density-vacuum-1e-18";
using SemilocalPointEvaluator = SemilocalPointValue (*)(const double rho[2],
                                                        const double (&gradient)[2][3],
                                                        const double tau[2]);
/** One already-compiled semilocal point program. The identifier is diagnostic
 * only; expression_identity binds the generated mathematics. ingredient_mask
 * follows the native rho/sigma/tau feature bits (1, 7, or 15). This descriptor
 * is executable plumbing and does not grant production capability by itself. */
struct SemilocalPointProgram {
  const char* identifier{};
  const char* expression_identity{};
  unsigned ingredient_mask{};
  unsigned domain_version{};
  SemilocalPointEvaluator evaluate{};
  /** Only explicit user artifacts carry a prepared-owner-local CUDA module. */
  const CudaXcPointProgram* cuda_program{};
  /** Optional leaf from the same verified CPU user-expression module. */
  UserLdaResponse lda_response{};
};

/** Restricted coefficients are derivatives with respect to original total
 * density, total Cartesian gradient and total tau. No spin folding or worker
 * normalization is implied by this ABI. kinetic retains the native vtau/2
 * weak-form convention. */
struct RestrictedSemilocalPointValue {
  double energy{};
  double rho{};
  double gradient[3]{};
  double kinetic{};
};

using RestrictedSemilocalPointEvaluator =
    RestrictedSemilocalPointValue (*)(double rho, const double (&gradient)[3], double tau);

/** A distinct restricted descriptor preserves the existing polarized ABI and
 * links to an explicit total-density consumer rather than silently invoking a
 * legacy polarized callback. The descriptor alone grants no qualification. */
struct RestrictedSemilocalPointProgram {
  const char* identifier{};
  const char* expression_identity{};
  unsigned ingredient_mask{};
  unsigned domain_version{};
  RestrictedSemilocalPointEvaluator evaluate{};
};

void validate_semilocal_point_program(const SemilocalPointProgram& program);
void validate_semilocal_point_program(const RestrictedSemilocalPointProgram& program);

XcIntegral integrate_semilocal_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density,
                                   const SemilocalPointProgram& program,
                                   std::size_t tile_points = 256, XcDensitySource source = {});
XcIntegral integrate_semilocal_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density,
                                   const RestrictedSemilocalPointProgram& program,
                                   std::size_t tile_points = 256, XcDensitySource source = {});
SpinXcIntegral integrate_semilocal_uks(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& alpha_density,
                                       const std::vector<double>& beta_density,
                                       const SemilocalPointProgram& program,
                                       std::size_t tile_points = 256);

using GgaPointValue = SemilocalPointValue;
using B3GgaPointValue = SemilocalPointValue;
using B3lypPointValue = SemilocalPointValue;
using CamB3lypPointValue = SemilocalPointValue;
using Pw91PointValue = SemilocalPointValue;
using R2scanPointValue = SemilocalPointValue;

B3lypPointValue evaluate_b3lyp_point(const double rho[2], const double (&gradient)[2][3]);
CamB3lypPointValue evaluate_cam_b3lyp_point(const double rho[2], const double (&gradient)[2][3]);
Pw91PointValue evaluate_pw91_point(const double rho[2], const double (&gradient)[2][3]);

XcIntegral integrate_b3lyp_rks(const AoBasis& basis, const MolecularGrid& grid,
                               const std::vector<double>& density, std::size_t tile_points = 256,
                               XcDensitySource source = {});
SpinXcIntegral integrate_b3lyp_uks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& alpha_density,
                                   const std::vector<double>& beta_density,
                                   std::size_t tile_points = 256);

XcIntegral integrate_cam_b3lyp_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density,
                                   std::size_t tile_points = 256, XcDensitySource source = {});
SpinXcIntegral integrate_cam_b3lyp_uks(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& alpha_density,
                                       const std::vector<double>& beta_density,
                                       std::size_t tile_points = 256);

/** Interior-v1 PW91 native fixed-density qualification path.
 * This is a generic-GGA lowerer proof and does not register a public KS method.
 */
XcIntegral integrate_pw91_rks(const AoBasis& basis, const MolecularGrid& grid,
                              const std::vector<double>& density, std::size_t tile_points = 256,
                              XcDensitySource source = {});
SpinXcIntegral integrate_pw91_uks(const AoBasis& basis, const MolecularGrid& grid,
                                  const std::vector<double>& alpha_density,
                                  const std::vector<double>& beta_density,
                                  std::size_t tile_points = 256);

using Wb97mvPointValue = SemilocalPointValue;

inline constexpr const char* kWb97mvProductionTailPolicy =
    "libxc-7.0/work-mgga-v1/smooth-lr-a1.35-order16";

R2scanPointValue evaluate_r2scan_point(const double rho[2], const double (&gradient)[2][3],
                                       const double tau[2]);
Wb97mvPointValue evaluate_wb97mv_point(const double rho[2], const double (&gradient)[2][3],
                                       const double tau[2]);
Wb97mvPointValue evaluate_gqc_rxn3c_point(const double rho[2], const double (&gradient)[2][3],
                                          const double tau[2]);

XcIntegral integrate_wb97mv_rks(const AoBasis& basis, const MolecularGrid& grid,
                                const std::vector<double>& density, std::size_t tile_points = 256,
                                XcDensitySource source = {});
SpinXcIntegral integrate_wb97mv_uks(const AoBasis& basis, const MolecularGrid& grid,
                                    const std::vector<double>& alpha_density,
                                    const std::vector<double>& beta_density,
                                    std::size_t tile_points = 256);

XcIntegral integrate_gqc_rxn3c_rks(const AoBasis& basis, const MolecularGrid& grid,
                                   const std::vector<double>& density,
                                   std::size_t tile_points = 256, XcDensitySource source = {});
SpinXcIntegral integrate_gqc_rxn3c_uks(const AoBasis& basis, const MolecularGrid& grid,
                                       const std::vector<double>& alpha_density,
                                       const std::vector<double>& beta_density,
                                       std::size_t tile_points = 256);

/** r2SCAN meta-GGA using rho/sigma/tau and the generated vtau weak-form term. */
XcIntegral integrate_r2scan_rks(const AoBasis& basis, const MolecularGrid& grid,
                                const std::vector<double>& density, std::size_t tile_points = 256,
                                XcDensitySource source = {});

SpinXcIntegral integrate_r2scan_uks(const AoBasis& basis, const MolecularGrid& grid,
                                    const std::vector<double>& alpha_density,
                                    const std::vector<double>& beta_density,
                                    std::size_t tile_points = 256);

/** Integrate spin-polarized PBE with kPbeSpinProductionTailPolicy. */
SpinXcIntegral integrate_pbe_uks_with_tail(const AoBasis& basis, const MolecularGrid& grid,
                                           const std::vector<double>& alpha_density,
                                           const std::vector<double>& beta_density,
                                           std::size_t tile_points = 256);

/** Analytic nuclear derivative of the *discrete* PBE XC energy at fixed,
 * already converged AO spin densities. This is +dE_xc/dR, NOT a force:
 * H'/Pulay/J'/K' and nuclear repulsion belong to separate native owners.
 *
 * Reuses the exact generated production PBE point evaluator and the
 * MolecularGrid's analytic Becke partition derivative. The grid points move
 * with their owning nuclei; AO-center and point-translation chain rules are
 * both included. One total-density matrix means RKS (double occupation);
 * two separately occupied matrices mean UKS. Mixed/other functionals are
 * deliberately not inferred from the scales.
 */
struct PbeStationaryXcDerivative {
  double energy{};
  std::vector<double> gradient;
  // Optional source-major AO-center, grid-translation and Becke blocks.
  std::vector<double> components;
};
PbeStationaryXcDerivative stationary_pbe_xc_derivative(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, std::size_t tile_points,
    double exchange_scale = 1.0, double correlation_scale = 1.0, bool split = false);

/** The same analytic moving-grid GGA AO/Becke pullback with the canonical
 * generated B3LYP semilocal point response used by the prepared CPU SCF. */
PbeStationaryXcDerivative stationary_b3lyp_xc_derivative(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, std::size_t tile_points, bool split = false);

/** Dispatch the mathematically bound stationary XC geometry source by the
 * generated native family code. Missing or unqualified implementations reject
 * explicitly; the prepared calculation independently admits scientific force
 * capabilities and authenticates its final-state token. */
PbeStationaryXcDerivative stationary_curated_xc_derivative(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, std::size_t tile_points,
    SemilocalFamily family, double exchange_scale, double correlation_scale, bool split = false);

/** Use the prepared SCF's compiled semilocal program for the same analytic
 * AO, moving-grid and partition pullback as curated LDA/GGA/meta-GGA methods. */
PbeStationaryXcDerivative stationary_program_xc_derivative(
    const AoBasis& basis, const MolecularGrid& grid,
    const std::vector<std::vector<double>>& density, std::size_t tile_points,
    const SemilocalPointProgram& program, bool split = false);

/** Whether a curated family's SCF point evaluator has a stationary pullback. */
bool has_stationary_curated_xc_derivative(SemilocalFamily family) noexcept;

/** Owned numeric peak for the split pullback, excluding the borrowed SCF
 * snapshot and caller publication buffers. Used by planning and execution. */
std::size_t stationary_xc_component_capacity(std::size_t aos, std::size_t atoms, std::size_t points,
                                             std::size_t tile_points);

/** Opt-in scoped control enabling FP32-panel GEMM proposals during early SCF
 * iterations (default false everywhere). Only the AO-density projection and
 * potential-assembly panel GEMMs use FP32; point functional evaluation, energy
 * accumulation, roundoff-guarded fallback points, and all non-proposal, final,
 * and derivative evaluations remain exact FP64.
 */
class ScopedXcFp32Proposal {
 public:
  explicit ScopedXcFp32Proposal(bool enabled) noexcept;
  ~ScopedXcFp32Proposal();
  ScopedXcFp32Proposal(const ScopedXcFp32Proposal&) = delete;
  ScopedXcFp32Proposal& operator=(const ScopedXcFp32Proposal&) = delete;

 private:
  bool previous_;
};

/** Query whether FP32-panel XC proposals are active on the calling thread. */
[[nodiscard]] bool xc_fp32_proposal_enabled() noexcept;

#ifdef __EMSCRIPTEN__
/** Exact FP64 point-wise XC evaluator passed to an Emscripten external WebGPU
 * XC bridge during Hybrid FP32 proposal (`fn`), Dekker Double-Single anchor,
 * and Delta-FP32 polish (`fn_f64`) evaluation.
 *
 * `fn` receives `features_f32[5 * npts]` and writes `out_xc_weights_f32[5 * npts]`.
 * `fn_f64` receives exact FP64 `features_f64[5 * npts]` and writes exact FP64
 * `out_xc_weights_f64[5 * npts]` (preventing FP32 quantization noise in DS
 * anchors and Delta-FP32 weight differences `w_new - w_ref`). Both return false
 * on any nonfinite/domain error so the caller fails closed to WASM CPU.
 */
struct ExternalRksPointXcEval {
  bool (*fn)(const void* ctx, std::size_t npts, const float* features_f32,
             const double* grid_weights, float* out_xc_weights_f32, double& out_energy,
             double& out_electrons) noexcept;
  bool (*fn_f64)(const void* ctx, std::size_t npts, const double* features_f64,
                 const double* grid_weights, double* out_xc_weights_f64, double& out_energy,
                 double& out_electrons) noexcept;
  const void* ctx;
};

/** Optional Emscripten-only callback for offloading RKS semilocal XC builds to
 * a Resident-VRAM WebGPU engine.
 *
 * `high_precision`:
 *   - `false`: early SCF FP32 proposal (`xc_fp32_proposal_enabled() == true`),
 *     eligible for fast single-precision WebGPU 1-RT LDA/PBE or Hybrid FP32.
 *   - `true`: mid/late polish & final closure (`xc_fp32_proposal_enabled() == false`),
 *     requiring full ~12-14 digit precision via Dekker Double-Single (`vec2<f32>`)
 *     WebGPU anchor + exact-by-linearity Delta-FP32 iterative polish (or CPU FP64
 *     exact anchor capture -> GPU Delta-FP32 polish when GPU Dekker DS is disabled
 *     on mobile/iGPU devices).
 *
 * `in_gpu_functional_id`:
 *   - `0`: canonical unscaled LDA_XC_PW (eligible for 1-RT in-GPU shader in proposal mode)
 *   - `1`: canonical unscaled PBE with tail (eligible for 1-RT in-GPU shader in proposal mode)
 *   - `3`: canonical closed-shell r2SCAN (eligible for 1-RT in-GPU shader in proposal mode)
 *   - `-1`: any other functional (Hybrid GPU + live exact-FP64 `point_eval`)
 *
 * Returns `true` iff `out_integral` was fully populated with finite energy,
 * electrons, and symmetric `nao x nao` potential; returns `false` to fall back
 * seamlessly to the standard WASM CPU FP32/FP64 path. When returning `false`
 * with `anchor_capture != nullptr` and `anchor_capture->commit != nullptr`, the
 * fallback CPU FP64 tile loop captures exact point features & XC weights and
 * invokes `anchor_capture->commit` once before returning so subsequent polish
 * iterations can run pure-FP32 GPU Delta-XC without GPU Dekker DS.
 */
struct ExternalRksXcAnchorCapture {
  std::vector<double> features_f64;
  std::vector<double> weights_f64;
  void* ctx = nullptr;
  void (*commit)(void* ctx, const AoBasis& basis, const MolecularGrid& grid,
                 const std::vector<double>& density, unsigned ingredient_mask,
                 int in_gpu_functional_id, std::vector<double>&& features_f64,
                 std::vector<double>&& weights_f64, const XcIntegral& integral) noexcept = nullptr;
};

using ExternalFp32RksXcCallback = bool (*)(const AoBasis& basis, const MolecularGrid& grid,
                                           const std::vector<double>& density,
                                           const scf::OccupiedDensityFactor* factor,
                                           unsigned ingredient_mask, int in_gpu_functional_id,
                                           bool high_precision, ExternalRksPointXcEval point_eval,
                                           XcIntegral& out_integral,
                                           ExternalRksXcAnchorCapture* anchor_capture) noexcept;

/** Register (or clear with nullptr) the Emscripten external RKS XC hook.
 * Returns the previous callback for RAII scoping. */
ExternalFp32RksXcCallback set_external_fp32_rks_xc_callback(
    ExternalFp32RksXcCallback callback) noexcept;

/** Exact FP64 spin-polarized point-wise XC evaluator passed to an Emscripten
 * external WebGPU UKS XC bridge during Hybrid FP32 proposal (`fn`), Dekker DS
 * anchor, and Delta-FP32 polish (`fn_f64`) evaluation. */
struct ExternalUksPointXcEval {
  bool (*fn)(const void* ctx, std::size_t npts, const float* alpha_features_f32,
             const float* beta_features_f32, const double* grid_weights,
             float* out_alpha_weights_f32, float* out_beta_weights_f32, double& out_energy,
             double& out_alpha_electrons, double& out_beta_electrons) noexcept;
  bool (*fn_f64)(const void* ctx, std::size_t npts, const double* alpha_features_f64,
                 const double* beta_features_f64, const double* grid_weights,
                 double* out_alpha_weights_f64, double* out_beta_weights_f64, double& out_energy,
                 double& out_alpha_electrons, double& out_beta_electrons) noexcept;
  const void* ctx;
};

struct ExternalUksXcAnchorCapture {
  std::array<std::vector<double>, 2> features_f64;
  std::array<std::vector<double>, 2> weights_f64;
  void* ctx = nullptr;
  void (*commit)(void* ctx, const AoBasis& basis, const MolecularGrid& grid,
                 const std::vector<double>& alpha_density, const std::vector<double>& beta_density,
                 unsigned ingredient_mask, std::array<std::vector<double>, 2>&& features_f64,
                 std::array<std::vector<double>, 2>&& weights_f64,
                 const SpinXcIntegral& integral) noexcept = nullptr;
};

using ExternalFp32UksXcCallback = bool (*)(const AoBasis& basis, const MolecularGrid& grid,
                                           const std::vector<double>& alpha_density,
                                           const std::vector<double>& beta_density,
                                           unsigned ingredient_mask, bool high_precision,
                                           ExternalUksPointXcEval point_eval,
                                           SpinXcIntegral& out_integral,
                                           ExternalUksXcAnchorCapture* anchor_capture) noexcept;

/** Register (or clear with nullptr) the Emscripten external UKS XC hook.
 * Returns the previous callback for RAII scoping. */
ExternalFp32UksXcCallback set_external_fp32_uks_xc_callback(
    ExternalFp32UksXcCallback callback) noexcept;

/** Exact FP64 point-wise XC evaluator for stationary analytic XC nuclear forces
 * (handles RKS 1-spin and UKS 2-spin, LDA/GGA/mGGA/curated/automatic programs). */
struct ExternalXcForcePointEval {
  bool (*fn_f64)(const void* ctx, std::size_t npts, std::size_t spins,
                 const double* alpha_features_f64, const double* beta_features_f64,
                 const double* grid_weights, float* out_alpha_derivs_f32,
                 float* out_beta_derivs_f32, double* out_weight_sensitivity,
                 double& out_energy) noexcept;
  const void* ctx;
};

/** Optional Emscripten-only callback for offloading the AO-center + grid-translation
 * legs of stationary DFT XC analytic forces to WebGPU (leaving exact FP64 Becke
 * partition weight derivatives on CPU). */
using ExternalWebGpuXcForceCallback =
    bool (*)(const AoBasis& basis, const MolecularGrid& grid,
             const std::vector<std::vector<double>>& density, ExternalXcForcePointEval point_eval,
             double& out_energy, std::vector<double>& out_gradient,
             std::vector<double>& out_weight_sensitivity) noexcept;

ExternalWebGpuXcForceCallback set_external_webgpu_xc_force_callback(
    ExternalWebGpuXcForceCallback callback) noexcept;
#endif

}  // namespace generativeqc::dft

#endif
