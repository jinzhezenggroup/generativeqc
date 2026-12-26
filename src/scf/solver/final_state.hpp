#pragma once

#include <cstdint>
#include <exception>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "scf/density_factor.hpp"
#include "scf/fock_build.hpp"
#include "scf/initial_guess/eigen_operation.hpp"
#include "scf/reference/linalg.hpp"
#include "scf/solver/eigen_frame.hpp"

namespace generativeqc::scf::solver {
/** Immutable prepared-source identity plus one solve and determinant state.
 * `factor.basis` binds ordered basis/geometry/representation/device ownership;
 * `factor.reference` identifies the source item, as in occupied RI-K. The
 * separate solve epoch prevents iteration counters restarting on warm replay
 * from authorizing a previous solve's frame. Model/policy and spin occupations
 * are compared by value, never inferred from AO dimensions. */
struct FinalStateIdentity {
  DensityFactorIdentity factor;
  std::uint64_t solve_epoch{};
  ResolvedFockBuild model;
  std::vector<std::size_t> occupied;
  bool operator==(const FinalStateIdentity&) const = default;
};

/** Detached candidate columns. Their physical Fock may have been evaluated at
 * an older D generation; acceptance always checks against a freshly evaluated
 * current Fock. Effective/DIIS/shifted-origin frames require correction. */
struct FinalFrameCandidate {
  FinalStateIdentity identity;
  std::uint64_t fock_density_generation{};
  bool physical_origin{};
  std::vector<reference::EigenResult> spins;
};

/** A physical evaluation at exactly the tagged density. Defaults fail closed.
 * Providers must evaluate the passed D on their immutable target model; an
 * old cached or extrapolated Fock cannot be relabeled as this evaluation.
 * A backend operation may use empty host matrices for its tagged borrowed
 * device products; it must check their finite/symmetric input contract and
 * materialize them on demand for correction or public reference output. */
struct PhysicalFockFrame {
  FinalStateIdentity identity;
  bool physical{};
  std::vector<reference::Matrix> spins;
};

struct FinalStateLimits {
  double density_tolerance{1e-8};
  double energy_tolerance{1e-10};
  // Zero permits validation only; requests above 64 are invalid. This is a
  // bounded final correction, not another unbounded SCF driver.
  unsigned maximum_corrections{4};
  // Physical-reference export also requires absolute C^T F C canonicality
  // and maximum density reconstruction error in the symmetric Löwdin metric.
  bool require_canonicality{};
  // A solver-owned retained determinant may already satisfy the physical
  // commutator/idempotency gates without its DIIS/effective orbital frame
  // diagonalizing the current physical Fock column by column. This permits
  // only that original candidate to prove stationarity; correction steps,
  // forced rebuilds and physical-reference export remain canonical.
  bool allow_stationary_reuse{};
  /** Explicit method-owner budget for physical stationarity and density
   * consistency. Absence preserves strict historical gates. This never
   * relaxes electron trace, idempotency or canonical diagonalization. */
  std::optional<double> stationarity_tolerance{};
  /** A retained force determinant may prove its occupied subspace with a
   * fresh physical-Fock projector instead of requiring lagged DIIS columns
   * to be canonical. Unlike stationary reuse this keeps the maximum/RMS
   * fixed-point check. Only the original force candidate is eligible;
   * energy-only, correction, forced rebuild and reference export stay canonical. */
  bool allow_projector_checked_reuse{};
};

struct FinalStateDiagnostic {
  double maximum_commutator{}, density_rms{}, maximum_trace_error{}, maximum_idempotency_error{};
  // Max |S^(1/2) (D_rec - D) S^(1/2)| over spins; zero when canonicality is skipped.
  double maximum_density_error{};
  double maximum_canonical_error{};
  double energy{}, energy_change{};
  // A fresh physical-Fock projector is distinct from reconstructing the same
  // retained frame. Its maximum is Löwdin for requested canonicality,
  // AO-elementwise otherwise. Both RMS diagnostics are in the AO basis.
  double maximum_fixed_point_density_error{}, fixed_point_density_rms{};
  std::vector<EigenFrameDiagnostic> eigenframes;
};

/** Accept authenticated backend products without materializing matrix inputs.
 * The caller proves the physical frame's identity and lifetime; this shared
 * policy checks determinant metadata and exactly the detached-state numerical
 * gates. It does not compute products, repair a frame, or authorize cached W. */
bool accept_final_state_products(const FinalStateIdentity& current, std::size_t dimension,
                                 const FinalStateLimits& limits,
                                 const FinalStateDiagnostic& diagnostic, std::string& detail);

/** Synchronous backend algebra beneath the shared identity, acceptance and
 * correction policy. An installed provider must supply every operation;
 * exceptions are observable provider failures, never a reference fallback.
 * Products return finite numerical evidence, not an acceptance decision.
 * A provider may resolve empty candidate matrices from an exactly tagged
 * retained owner; it must verify the device generations and solver status.
 * Projection/W return host data for the existing density/force consumers. */
/** One backend-resident physical fixed-point probe for the selection density.
 * A probe that ran counts its eigensolves. Only an accepted eigenframe may
 * supply the projector defects; otherwise the shared host route repeats the
 * complete canonical probe, including its own frame checks and corrections. */
struct FinalFixedPointProbe {
  bool eigen_accepted{};
  std::size_t eigen_solves{};
  double maximum_projector_error{}, density_rms{};
  std::vector<EigenFrameDiagnostic> eigenframes;
  // Present only for an accepted frame whose defects exceed the requested
  // tolerance: the checked frame and projector the correction promotes.
  std::vector<reference::EigenResult> frames;
  std::vector<reference::Matrix> projected;
};

struct FinalStateOperations {
  // Materialize a borrowed physical F only for correction/export consumers.
  std::function<std::vector<reference::Matrix>(const PhysicalFockFrame&)> materialize_fock;
  std::function<bool(const FinalStateIdentity&, const reference::Matrix&, const reference::Matrix&,
                     double, const std::vector<reference::Matrix>&, const PhysicalFockFrame&,
                     const FinalFrameCandidate&, const FinalStateLimits&, FinalStateDiagnostic&,
                     std::string&)>
      products;
  std::function<bool(const reference::Matrix&, const reference::Matrix&,
                     const reference::EigenResult&, EigenFrameDiagnostic&, std::string&)>
      eigen;
  std::function<reference::Matrix(const reference::EigenResult&, std::size_t, double)> project;
  // W = D F[D] D / spin_weight, using the same tagged determinant as the force.
  // A lagged frame's orbital energies must not replace the current physical F.
  std::function<std::vector<reference::Matrix>(
      const FinalStateIdentity&, const std::vector<reference::Matrix>&, const PhysicalFockFrame&)>
      weighted;
  // Optional: solve the current physical F of the just-validated density on
  // the backend, apply the `eigen` frame gates, project the occupied columns
  // and return max/RMS projector defects against that density. The maximum
  // uses the Löwdin metric when canonicality is requested. nullopt means the
  // resident inputs were unavailable and no work was performed.
  std::function<std::optional<FinalFixedPointProbe>(
      const FinalStateIdentity&, const reference::Matrix& overlap, const reference::Matrix& hcore,
      const reference::Matrix& orthogonalizer, const std::vector<reference::Matrix>& density,
      const PhysicalFockFrame&, double tolerance, bool require_canonicality)>
      fixed_point;
};

/** The supported overlap root R = S X for a prepared symmetric X = S^(-1/2).
 * Detached proofs without X use the overlap spectrum and its usual cutoff. */
reference::Matrix final_density_overlap_root(const reference::Matrix& overlap, std::size_t n,
                                             const reference::Matrix* orthogonalizer = nullptr);
double maximum_orthonormal_density_error(const reference::Matrix& root,
                                         const reference::Matrix& reconstructed,
                                         const reference::Matrix& density, std::size_t n);

/** Check current F, C/epsilon and D without a new Fock solve or repair.
 * A supplied overlap root must belong to this overlap.
 * The physical-reference 1e-8 absolute gates remain caps; a tighter requested
 * density tolerance also applies to density drift and physical commutator.
 * Energy is recomputed at the supplied D for the resolved quadratic J/K model,
 * with the established RHF/UHF weights. This is not a KS/XC energy functional.
 * Failed validation never authorizes W, occupied factors or force output. */
bool validate_final_state(const FinalStateIdentity& current, const reference::Matrix& overlap,
                          const reference::Matrix& hcore, double nuclear_energy,
                          const std::vector<reference::Matrix>& density,
                          const PhysicalFockFrame& fock, const FinalFrameCandidate& orbitals,
                          const FinalStateLimits& limits, FinalStateDiagnostic& diagnostic,
                          std::string& detail, const FinalStateOperations* operations = nullptr,
                          const reference::Matrix* overlap_root = nullptr);
/** UKS may have an inverted frontier. Validate the identical physical state
 * and density gates without requiring ascending order across its frontier. */
bool validate_occupation_ordered_final_state(
    const FinalStateIdentity& current, const reference::Matrix& overlap,
    const reference::Matrix& hcore, double nuclear_energy,
    const std::vector<reference::Matrix>& density, const PhysicalFockFrame& fock,
    const FinalFrameCandidate& orbitals, const FinalStateLimits& limits,
    FinalStateDiagnostic& diagnostic, std::string& detail, const FinalStateOperations* operations,
    const reference::Matrix* overlap_root);

/** Owned, validated output. W is empty unless requested after strict checks;
 * no cached W is accepted as input. Consumers must preserve this identity when
 * constructing factors or exporting a physical reference. A backend candidate
 * may keep C/epsilon resident (empty host orbital arrays); the driver must
 * materialize that exact identity when a public reference requests them. */
struct VerifiedFinalState {
  FinalStateIdentity identity;
  std::vector<reference::Matrix> density, fock, weighted_density;
  std::vector<reference::EigenResult> orbitals;
  FinalStateDiagnostic diagnostic;
};

enum class FinalStateStatus {
  Success,
  InvalidInput,
  NumericalFailure,
  ProviderFailure,
  OutOfMemory
};
struct FinalStateSelection {
  FinalStateStatus status{FinalStateStatus::NumericalFailure};
  std::string detail;
  /** Original provider failure, retained without depending on a backend error type.
   * Execution owners may rethrow it to preserve terminal device/resource status. */
  std::exception_ptr provider_exception;
  unsigned fock_evaluations{}, eigen_solves{}, density_updates{}, candidate_rejections{};
  // Eigen solves above include these physical fixed-point probes. A rejected
  // probe is reused for correction, never solved twice at the same density.
  unsigned fixed_point_checks{}, fixed_point_eigen_solves{}, fixed_point_rejections{};
  bool reused{};
  std::optional<VerifiedFinalState> state;
};

using PhysicalFockOperation = std::function<PhysicalFockFrame(
    const FinalStateIdentity&, const std::vector<reference::Matrix>&)>;

/** Always evaluate physical F[D_returned] before selecting a candidate. A
 * bounded correction solves that F, projects D, advances both determinant
 * generations, evaluates the new F and checks again, including energy change.
 * A solver-owned retained candidate may explicitly prove stationarity from its
 * exact D/C witness plus the physical commutator without a second canonical
 * projector; corrections and requested canonical export retain the projector
 * gate. An accepted force uses D F[D] D / spin_weight for W. Energy-only selection
 * retains its existing frame validation without the additional eigen solve.
 * `force_rebuild` exercises the actual correction path, even for a valid
 * candidate. Callbacks are synchronous/borrowed; exceptions propagate as an
 * explicit failed selection, never as a reference fallback. No successful
 * state survives exhausted correction, invalid provider output or allocation
 * failure. Public C/Python result layouts are unaffected by this internal API. */
FinalStateSelection select_final_state(
    FinalStateIdentity current, const reference::Matrix& overlap, const reference::Matrix& hcore,
    const reference::Matrix& orthogonalizer, double nuclear_energy,
    std::vector<reference::Matrix> density, const FinalFrameCandidate* candidate,
    const PhysicalFockOperation& evaluate, const initial_guess::EigenOperation& eigen,
    const FinalStateLimits& limits, bool compute_weighted_density, bool force_rebuild = false,
    const FinalStateOperations* operations = nullptr);
}  // namespace generativeqc::scf::solver
