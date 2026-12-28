#ifndef GENERATIVEQC_INTEGRALS_S_INTEGRALS_HPP
#define GENERATIVEQC_INTEGRALS_S_INTEGRALS_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "core/types.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/packed_spherical_eri.hpp"
#include "integrals/range_moments.hpp"

namespace generativeqc::integrals {

struct IntegralData {
  std::size_t nbf{};
  std::size_t ncoord{};
  std::vector<double> overlap;
  std::vector<double> hcore;
  std::vector<double> eri;
  // Derivative arrays are coordinate-major: derivative[coord * size + item].
  std::vector<double> overlap_derivative;
  std::vector<double> hcore_derivative;
  std::vector<double> eri_derivative;
  double nuclear_repulsion{};
  std::vector<double> nuclear_repulsion_derivative;
};

/** Independent two-/three-center Coulomb integral oracle for density fitting. */
struct DensityFittingIntegralData {
  std::size_t nbf{};
  std::size_t naux{};
  std::size_t ncoord{};
  // Row-major metric (P|Q) and three-center tensor (mu nu|P).
  std::vector<double> metric;
  std::vector<double> three_center;
  // Coordinate-major derivatives use the same item order as their values.
  std::vector<double> metric_derivative;
  std::vector<double> three_center_derivative;
};

/** Analytic AO electrostatic-potential matrices at explicit probe points.
 *
 * Values are point-major row-major matrices:
 *   values[(point * nbf + mu) * nbf + nu]
 *     = <mu | 1 / |r - R_point| | nu>.
 *
 * Probe coordinates are supplied as flat xyz triples in Bohr. They are fixed
 * external points: this value-only reference does not attach nuclear
 * derivatives to the probe coordinates.
 */
struct EspIntegralData {
  std::size_t nbf{};
  std::size_t npoint{};
  std::vector<double> values;
};

/** AO ESP matrices and analytic derivatives with respect to each probe point.
 *
 * probe_derivative is point-major, then Cartesian-axis, then row-major AO
 * matrix:
 *   probe_derivative[((point * 3 + axis) * nbf + mu) * nbf + nu].
 *
 * Only the explicit probe coordinate moves. Gaussian centers, contractions,
 * and all other probes are held fixed.
 */
struct EspProbeDerivativeData {
  std::size_t nbf{};
  std::size_t npoint{};
  std::vector<double> values;
  std::vector<double> probe_derivative;
};

/** Direct contraction of one ESP matrix cotangent with molecular-center and
 * explicit-probe derivatives. This bounded reference/oracle path never forms
 * a coordinate-major ESP derivative tensor. */
struct EspContractedGeometryDerivative {
  std::vector<double> nuclear_derivative;
  std::array<double, 3> probe_derivative{};
};

/**
 * Evaluate normalized, contracted Cartesian or real-spherical integrals.
 *
 * The production CPU s/p/d/f overlap/kinetic family is emitted at build time
 * from the compiler-owned one-electron DAG shared with CUDA.  RawSource keeps
 * a structurally independent host recurrence for reference validation; g+ S/T
 * explicitly falls back to that reference until its generated domain expands.
 * Values-only full-range s/p/d quartets use the shared compiler shell-class
 * DAG and reuse primitive geometry, including in a basis containing f/g.
 * Value-only f quartets share preparation of the retained Hermite/Coulomb
 * recurrence across a bounded Cartesian shell block. Spherical values through f
 * project each such block directly into the final public-basis tensor, without
 * a molecule-wide Cartesian ERI intermediate. ERI derivatives and g+
 * quartets retain the scalar recurrence schedule. Symmetry-qualified spherical values and
 * physical-atom derivatives transform each eightfold orbit once; arbitrary supplied tensors do not.
 * Other host integral families retain their existing implementation here.
 */
IntegralData build_integrals(const core::System& system, bool include_derivatives = true,
                             bool include_eri = true, int cuda_device_id = -1);

/** Build exact real Cartesian or spherical Coulomb values through f, with no
 * dense molecular tensor.
 * maximum_bytes caps retained FP64 orbit values; the shared shell producer's
 * bounded local projection workspace is separate.
 */
PackedSphericalEri build_packed_coulomb_eri(const core::System& system, std::size_t maximum_bytes);

/** Immutable full-range Coulomb geometry with FP64 shell Schwarz bounds.
 * The visitor receives one value per real AO symmetry orbit. An optional,
 * size-limited cache prefers costly contracted shell blocks; the browser can
 * compact exact zeros and spill uncached blocks to its job-local scratch.
 * Unavailable blocks are evaluated as needed. Visits are non-reentrant.
 */
class CoulombShellStream {
 public:
  using Sink = std::function<void(const std::array<std::size_t, 4>&, double)>;
  // Worker-indexed sink for parallel cold/warm contraction: `tid` is strictly
  // less than `max_threads` passed to `visit_parallel`.
  using ParallelSink = std::function<void(unsigned, const std::array<std::size_t, 4>&, double)>;
  struct Work {
    std::uint64_t screened_quartets{}, computed_quartets{}, cached_quartets{};
    std::uint64_t computed_primitive_quartets{};
#ifdef __EMSCRIPTEN__
    std::uint64_t compressed_quartets{};
#endif
  };

  CoulombShellStream(const core::System& system, double cutoff, std::size_t cache_bytes);
  ~CoulombShellStream();
  std::size_t basis() const noexcept;
  std::size_t capacity_bytes() const noexcept;
  Work visit(const Sink& sink) const;
  Work visit_parallel(unsigned max_threads, const ParallelSink& sink) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/** Evaluate value-only short-/long-range two-electron integrals in the public AO basis.
 *
 * This CPU reference path reuses the #166 positive-interval radial moments, so
 * short range is evaluated directly rather than as Coulomb-minus-long-range.
 * It deliberately exposes values only; analytic range-separated derivatives
 * remain owned by the weighted derivative provider.
 */
std::vector<double> build_range_eri(const core::System& system, CoulombRange range, double omega);

/** Evaluate analytic AO ESP matrices on explicit probe points. */
EspIntegralData build_esp_integrals(const core::System& system, std::span<const double> points_xyz);

/** Evaluate AO ESP matrices and analytic explicit-probe coordinate derivatives. */
EspProbeDerivativeData build_esp_integrals_with_probe_derivatives(
    const core::System& system, std::span<const double> points_xyz);

/** Contract arbitrary public-AO ESP weights with analytic basis-center and
 * probe-coordinate derivatives at one explicit point. */
EspContractedGeometryDerivative contract_weighted_esp_geometry_derivative(
    const core::System& system, std::span<const double> point_xyz,
    std::span<const double> matrix_weights);

/** Contract one ordered public-AO shell quartet with arbitrary weights.
 *
 * The twelve returned entries are positive integral derivatives in independent
 * shell-slot order (Axyz, Bxyz, Cxyz, Dxyz). The caller scatters slots to
 * physical atoms, so repeated atoms remain distinct through differentiation.
 * Only this quartet's public-basis expansions and twelve derivative scalars
 * are materialized; no molecular AO-rank-four or coordinate derivative tensor
 * is formed.
 */
std::array<double, 12> contract_weighted_eri_shell_derivative(
    const core::System& system, const std::array<std::size_t, 4>& shell_indices,
    std::span<const double> weights);

enum class WeightedEriDerivativeExecution { Reference, PackagedCpu };

/** Build-time capability only. Packaged execution covers s/p/d/f and
 * never initiates JIT or falls back silently to the reference recurrence. */
bool has_packaged_cpu_eri_shell_derivatives() noexcept;

enum class PackagedEriGradientStatus { Success, Unavailable, EvaluationFailed };

/** Unscaled primitive s/p/d gradients in independent Axyz/Bxyz/Cxyz/Dxyz order.
 * Input has sixteen doubles: four exponents and twelve center coordinates.
 * Canonical slots/axes are restored through the same native owner as packaged
 * shell contractions. The gradient-only consumer uses a common coordinate
 * origin; public-AO normalization and radial weights remain with its caller.
 * Unsupported components/artifacts report Unavailable without evaluating a
 * different recurrence, including f even when the stationary f route exists.
 * Invalid inputs or numerical failure report EvaluationFailed, never a request
 * for capability fallback. Only Success publishes the twelve output doubles.
 */
PackagedEriGradientStatus packaged_eri_primitive_gradient(const unsigned* angular,
                                                          unsigned component, const double* record,
                                                          double* output);

/** Query complete shell-component coverage in the compiled derivative artifact.
 * Invalid shell indices and unavailable/unsupported artifacts return false.
 * This does not validate geometry or weights, initiate JIT, or certify a result;
 * explicit PackagedCpu execution still validates inputs and never falls back.
 */
bool supports_packaged_cpu_eri_shell_derivatives(
    const core::System& system, const std::array<std::size_t, 4>& shell_indices) noexcept;

/** Contract several independent weights through one shell primitive traversal.
 * Results retain input-channel and independent shell-slot ordering. Reuses the
 * default reference recurrence's single-channel accumulation order without molecular AO-rank-four
 * or coordinate derivative storage. Empty channels are rejected. All-zero AO
 * tuples skip recurrence work. The optional actual primitive recurrence count
 * is published only on success, including zero for all-zero channels. Explicit
 * packaged execution uses the shared generated primitive kernels, with restored
 * shell/axis slots and the same public-AO normalization and channel order.
 * Work counts use the selected recurrence passes, independently of the number
 * of channels. Without the linked factorized first-order leaf, an f-shell
 * primitive uses three directional passes.
 */
std::vector<std::array<double, 12>> contract_weighted_eri_shell_derivatives(
    const core::System& system, const std::array<std::size_t, 4>& shell_indices,
    std::span<const std::span<const double>> weights,
    std::uint64_t* primitive_evaluations = nullptr,
    WeightedEriDerivativeExecution execution = WeightedEriDerivativeExecution::Reference);

/** Directly contract arbitrary public-AO overlap and hcore weights.
 *
 * The coordinate-sized result contains positive energy derivatives. When
 * include_nuclear_repulsion is true the nuclear term is added exactly once.
 * ECP local/nonlocal residuals are included unless include_ecp_residual is
 * false, which lets consumers publish those diagnostics without double counting.
 * The implementation accumulates one differentiated scalar and never forms
 * coordinate-major AO matrices.
 */
std::vector<double> contract_weighted_one_electron_derivative(
    const core::System& system, std::span<const double> overlap_weights,
    std::span<const double> hcore_weights, bool include_nuclear_repulsion,
    bool include_ecp_residual = true);

/** Modeled cross-overlap provider payload from validated basis layouts only.
 * Includes AO maps, centres and the largest serial build/recurrence workspace;
 * excludes the input systems, caller's metric and allocator overhead. */
std::size_t cross_overlap_workspace_bytes(const core::System& target, const core::System& source);

/**
 * Write a row-major rectangular <target AO | source AO> overlap on the CPU.
 * Systems already own validated normalized shells and may independently use
 * Cartesian or real-spherical AOs. Reuses the value recurrence with no nuclear
 * derivative storage, ERIs, or combined-basis square matrix allocation.
 */
void cross_overlap(const core::System& target, const core::System& source,
                   std::span<double> output);

/** Axis-major public-AO position matrices, using the existing overlap kernel.
 * Raising a polynomial power must retain the original AO normalization. */
void position_integrals(const core::System& system, std::span<double> output);

/**
 * Evaluate normalized two- and three-center density-fitting integrals.
 *
 * Orbital and auxiliary systems must describe the same atoms and geometry but
 * may use independent Cartesian or real-spherical shell sets. This host-only
 * implementation remains the independent correctness oracle for CUDA DF
 * integral-generation kernels. omega=0 selects 1/r; positive finite omega
 * selects erf(omega*r)/r for BOTH the metric and the three-center tensor.
 */
DensityFittingIntegralData build_density_fitting_integrals(const core::System& orbital_system,
                                                           const core::System& auxiliary_system,
                                                           bool include_derivatives = true,
                                                           double omega = 0.0);

/**
 * Compact O(N_aux^2 + N_shells^2) state for streamed matrix-free RI-J.
 *
 * Stores ONLY the public 2-center metric and exact Cartesian Cauchy-Schwarz
 * shell bounds so pure-Coulomb DF SCF and analytic forces never allocate an
 * O(N_bf^2 * N_aux) three-center tensor.
 */
struct StreamedCoulombDfData {
  core::System orbital_system;
  core::System auxiliary_system;
  std::size_t nbf{};
  std::size_t naux{};
  std::size_t cartesian_nbf{};
  std::size_t cartesian_naux{};
  double screening_tolerance{1.0e-14};
  // Cartesian shell Cauchy-Schwarz bounds:
  //   |(mu nu | p)| <= orbital_pair_bounds[upper_tri(si, sj)] * auxiliary_shell_bounds[sp].
  std::vector<double> auxiliary_shell_bounds;
  double max_auxiliary_shell_bound{};
  // Exact single-primitive Cauchy-Schwarz bounds for auxiliary shells
  // (indexed by auxiliary_shell_prim_offsets[sp] + pp) and orbital shell pairs
  // (indexed by orbital_pair_prim_offsets[pair_idx] + pi * n_prim_j + pj).
  std::vector<double> auxiliary_primitive_bounds;
  std::vector<std::size_t> auxiliary_shell_prim_offsets;
  std::vector<double> orbital_pair_bounds;
  std::vector<double> orbital_primitive_pair_bounds;
  std::vector<std::size_t> orbital_pair_prim_offsets;
  // Public (spherical or Cartesian) two-center Coulomb metric (naux x naux).
  std::vector<double> metric;
};

/** Prepare the 2-center metric and exact Cartesian Cauchy-Schwarz shell bounds
 * for streamed matrix-free pure-Coulomb DF (omega = 0). */
[[nodiscard]] StreamedCoulombDfData prepare_streamed_coulomb_df(
    const core::System& orbital_system, const core::System& auxiliary_system,
    double screening_tolerance = 1.0e-14);

/** Streamed RI-J Pass 1: gamma_pub[P] = sum_{mu,nu} D_pub[mu,nu] * (mu nu | P). */
[[nodiscard]] std::vector<double> streamed_df_coulomb_gamma(const StreamedCoulombDfData& state,
                                                            std::span<const double> density_public,
                                                            double screening_scale = 1.0);

/** Streamed RI-J Pass 2: J_pub[mu,nu] = sum_P (mu nu | P) * coeffs_public[P]. */
[[nodiscard]] std::vector<double> streamed_df_coulomb_potential(
    const StreamedCoulombDfData& state, std::span<const double> coeffs_public,
    double screening_scale = 1.0);

#ifdef __EMSCRIPTEN__
/** Compact Cauchy-Schwarz-screened upper-triangular public AO-pair schedule
 * for chunked FP32 three-center upload into WebGPU VRAM. */
struct ScreenedDfPairList {
  struct ShellPair {
    std::size_t si{};
    std::size_t sj{};
    std::size_t pair_idx{};
    std::size_t pair_offset{};
    std::size_t pair_count{};
  };
  std::vector<ShellPair> shell_pairs;
  // Packed (mu << 16) | nu for each screened public AO pair (mu <= nu).
  std::vector<std::uint32_t> packed_ao_pairs;
};

[[nodiscard]] ScreenedDfPairList collect_screened_df_pairs(const StreamedCoulombDfData& state,
                                                           double pair_tolerance = 1.0e-10);

using ScreenedDfChunkSink = bool (*)(void* ctx, std::size_t pair_offset, std::size_t pair_count,
                                     const float* chunk_ds_f32) noexcept;

/** Stream Cauchy-Schwarz-screened public three-center integrals A[pair, P]
 * in bounded Dekker double-single [hi, lo] chunks (<= max_chunk_floats floats)
 * using per-atom point-Coulomb far-field reuse and 12-thread WASM parallelism.
 * Never allocates full A on WASM32 heap; the WebGPU worker orthonormalizes each
 * chunk B_chunk = f32(A_chunk_ds * R_ds) directly into persistent GPU VRAM. */
bool stream_screened_df_three_center_ds(const StreamedCoulombDfData& state,
                                        const ScreenedDfPairList& pairs,
                                        std::size_t max_chunk_floats, ScreenedDfChunkSink sink,
                                        void* sink_ctx, double triple_tolerance = 1.0e-11);
#endif

/**
 * Evaluate normalized two- and three-center F12 geminal density-fitting integrals
 * (and optional nuclear derivatives) using the six-Gaussian Slater geminal fit (#3198).
 *
 * Uses the shared Hermite radial moments from `integrals/f12_geminal.hpp` up to
 * total Cartesian angular degree 24 for values and 23 for nuclear derivatives
 * (derivative requests require one additional moment; subject to the basis
 * representation's own angular-momentum limits) and transforms Cartesian
 * components into the public Cartesian or real-spherical AO representations
 * selected by each system.
 */
DensityFittingIntegralData build_f12_density_fitting_integrals(
    const core::System& orbital_system, const core::System& auxiliary_system, GeminalProduct op,
    const FittedSlater& left, const FittedSlater& right, bool include_derivatives = false);

/** Directly contract public-basis F12 geminal DF weights with analytic nuclear derivatives.
 *
 * Pulls public Cartesian/spherical weights back to Cartesian integral components and evaluates
 * each nonzero pair/triple with local center-only Jets (at most 6 or 9 tangent slots), so no
 * coordinate-major metric or three-center derivative tensor is ever allocated.
 */
std::vector<double> contract_weighted_f12_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system, GeminalProduct op,
    const FittedSlater& left, const FittedSlater& right, std::span<const double> metric_weights,
    std::span<const double> three_center_weights);

/** Contract public-basis DF derivative weights directly into nuclear coordinates.
 *
 * metric_weights and three_center_weights use the same public AO layouts as
 * DensityFittingIntegralData::metric and three_center. Generated s/p/d/f
 * derivatives are consumed immediately, so no coordinate-resolved dM/dR or
 * d(mu nu|P)/dR tensor is materialized. Higher angular momentum retains the
 * full-tensor oracle as an explicit correctness fallback.
 */
std::vector<double> contract_weighted_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, std::span<const double> three_center_weights);

/** Operator-matched weighted response; omega=0 retains the Coulomb contract. */
std::vector<double> contract_weighted_range_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, std::span<const double> three_center_weights,
    double omega);

/** Contract rank-1 factored three-center weights W(mu,nu,P) = orbital_weights(mu,nu) *
 * auxiliary_weights(P) directly into nuclear coordinates without materializing the
 * O(nbf^2 * naux) three-center weight tensor. Used by pure-Coulomb DF forces. */
std::vector<double> contract_weighted_range_density_fitting_derivative_factored(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, std::span<const double> orbital_weights,
    std::span<const double> auxiliary_weights, double omega = 0.0);

/** Directly contract raw density-fitting A/M weights with nuclear derivatives.
 *
 * The returned vector is the positive energy derivative in atom/xyz order.
 * Public spherical weights are pulled back to Cartesian integral components,
 * but no coordinate-major three-center or metric derivative tensor is formed.
 * maximum_bytes bounds the explicit Cartesian weight staging plus the O(3N)
 * result; integral-recurrence scalar scratch follows the normal host contract.
 * Only generated s/p/d/f coverage is admitted; the unbudgeted high-l full-tensor
 * fallback is deliberately unavailable through this bounded entry.
 */
std::vector<double> contract_weighted_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> three_center_weights, std::span<const double> metric_weights,
    std::size_t maximum_bytes, double omega = 0.0);

/**
 * Transform Cartesian density-fitting tensors into the public AO
 * representations selected by the two systems.
 *
 * This is intentionally separate from integral evaluation so accelerator
 * backends can generate the Cartesian tensor on device and reuse the
 * independent, numerically stable spherical transformation here.  Derivative
 * tensors are transformed coordinate-by-coordinate with the same contractions.
 */
DensityFittingIntegralData transform_density_fitting_integrals(
    const DensityFittingIntegralData& cartesian, const core::System& orbital_system,
    const core::System& auxiliary_system);

/** Transform Cartesian one-electron tensors into a system's public AO basis. */
IntegralData transform_integrals(const IntegralData& cartesian, const core::System& system);

/** Test-only switch forcing `build_integrals` and `build_relativistic_one_electron_integrals`
 * to execute the independent scalar Jet reference path rather than the Helgaker l<=6 engine. */
void set_one_electron_force_jet_reference_for_test(bool enable) noexcept;
[[nodiscard]] bool one_electron_force_jet_reference_for_test() noexcept;

}  // namespace generativeqc::integrals

#endif
