#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "dft/ao_grid.hpp"
#include "dft/cuda_ks_final_state.hpp"
#include "dft/cuda_ks_resident_fock.hpp"
#include "dft/cuda_ks_resident_frame.hpp"
#include "dft/cuda_ks_resident_grid.hpp"
#include "dft/grid.hpp"
#include "dft/nonlocal_correlation/vv10_integration.hpp"
#include "dft/nonlocal_correlation/vv10_runtime.hpp"
#include "dft/semilocal_family.hpp"
#include "generativeqc/generativeqc.h"
#include "scf/fock_prepared.hpp"
#include "scf/types.hpp"

namespace generativeqc::tensor {
struct PanelProductDiagnostic;
class CudaStructuredProductBinding;
}  // namespace generativeqc::tensor

namespace generativeqc::dft {

struct CudaXcLayout;
struct CudaXcPointProgram;

/** Shared default point-panel allowance. This is an upper bound on optional
 * storage, not an allocation or a molecular capability claim. */
std::size_t cuda_ks_point_batch_budget(const CudaXcLayout& layout);

/** Recommended optional XC headroom for a complete native capacity promise.
 * Includes the mapped arena, spatial grid copy and point panels concurrently;
 * mandatory dense credit stays reserved for fallback and geometry rebuilds. */
std::array<std::size_t, 2> cuda_ks_optional_xc_capacity(const CudaXcLayout& layout);

/** Optional lowering resources already reserved by the enclosing resource
 * plan, in addition to the ordinary XC arena. Provider-internal device bytes
 * are withheld from the numeric allocation ledger; explicit cache allocations
 * remain charged to it. Zero budgets retain the ordinary generated binding.
 * This declaration stays usable without CUDA headers for host inventory. */
struct CudaXcPreparationBudget {
  std::size_t device_bytes{}, host_bytes{};
};

/** Explicit component ownership for composition into #203. Provider/context
 * overhead and host quadrature preparation remain distinct from the native
 * iteration arena. No independent user-level memory allowance is introduced. */
struct CudaKsResources {
  std::size_t state_device_bytes{}, xc_device_bytes{}, grid_device_bytes{}, provider_device_bytes{};
  std::size_t retained_host_numeric_bytes{};
};

/** Counts owned transport, not an estimate from the iteration count. One-
 * electron provider setup includes its existing explicit host export; its
 * preparation diagnostics are reported separately by PreparedFockPlan.
 * Explicit seed spectral inputs count as setup H2D; their orbital frames
 * count as matrix D2H and eigenvalues/status as scalar D2H. */
struct CudaKsTransfers {
  /** Source construction and completed submitted Focks, including a bounded
   * unused chunk slot. Peaks include source setup, not just retained values. */
  std::uint64_t phase_resident_values_built{}, phase_resident_fock_actions{};
  /** Incumbent J/K evaluations at the unchanged final density to anchor the
   * warm energy cache after retiring a phase source. Counted in fock_builds,
   * not in SCF iterations or source replays; XC and final F[D] are retained. */
  std::uint64_t warm_energy_rebase_fock_actions{};
  std::size_t phase_resident_value_bytes{}, phase_resident_numeric_peak_bytes{};
  std::uint64_t setup_h2d_bytes{}, density_h2d_bytes{}, scalar_d2h_bytes{}, matrix_d2h_bytes{};
  std::uint64_t final_state_d2h_bytes{}, final_state_reads{};
  /** Resident canonical proofs transfer only bounded diagnostic packets, not
   * detached D/F/C/epsilon. Repeated leases do not increment this count. */
  std::uint64_t resident_final_validations{};
  std::uint64_t synchronizations{}, iterations{};
  /** Intermediate KS orbital frames retained entirely on device. The restricted
   * fitted warm-factor path retains exact density-generating AO coefficients;
   * the incumbent retains the orthonormal frame for future subspace admission.
   * These diagnostics are not part of the public C transport ABI. */
  std::uint64_t warm_orbital_frames_retained{}, warm_orbital_frame_invalidations{};
  /** Number of subsequent proposals using the CPU-compatible stationary-cycle
   * shift; cumulative across replays, independent of transfer counts. */
  std::uint64_t occupation_stabilized_proposals{};
  /** Internal execution evidence. A selected two-slot RKS chunk can submit one
   * bounded unused slot when its first physical iteration terminates. */
  std::uint64_t submitted_iterations{}, iteration_chunks{}, iteration_synchronizations{};
  /** Shared compiled-execution lifecycle evidence for the device-control region.
   * Ordinary host-controlled KS leaves these counters zero. */
  std::uint64_t execution_region_bindings{}, execution_region_invalidations{};
  std::uint64_t execution_region_executions{}, execution_region_failures{};
  std::uint64_t execution_region_recoveries{};
  /** Shared CUDA-Graph lifecycle evidence for the bounded solver region. */
  std::uint64_t execution_region_captures{}, execution_region_replays{};
  std::uint64_t execution_region_fallbacks{};
  /** Explicit host-unfused XC staging, separate from ordinary setup/seed movement. */
  std::uint64_t xc_host_d2h_bytes{}, xc_host_h2d_bytes{}, xc_host_synchronizations{};
  /** Full-range density-fitted exchange provenance. Dense includes any first
   * cold/warm-seed build without a verified density-generating factor; occupied
   * counts only builds whose Cocc generated the exact current device density. */
  std::uint64_t fitted_dense_exchange_builds{}, fitted_occupied_exchange_builds{};
  /** Successful final RKS states that retained the exact density-generating Cocc
   * together with the already-computed complete resident U=B*Cocc projection. */
  std::uint64_t fitted_final_projection_leases{};
  /** Opt-in inter-solve RKS reuse of the last-good exact factor, stored in the
   * existing warm slot instead of D. No extra retained numeric storage. A warm
   * density export materializes D in dead scratch, without modifying the seed. */
  std::uint64_t fitted_warm_factor_publications{}, fitted_warm_factor_restores{};
  std::uint64_t fitted_warm_factor_fallbacks{};
  /** Successful fixed-anchor Fast J/K actions, cumulative across solves.
   * Delta actions use the total current-minus-anchor density, not a chain of
   * preceding iterates. Optional allocation misses retain the ordinary solve.
   * These counters are internal and do not extend the public C transport ABI. */
  std::uint64_t fast_anchor_builds{}, fast_delta_builds{}, fast_anchor_invalidations{};
  std::uint64_t fast_anchor_allocation_fallbacks{};
};

/** State arena plus bounded ordinary-eigensolver workspace admission. The
 * provider's actual host/device queries are checked before allocation. This
 * shape query performs no CUDA call and allocates no numeric buffers. */
std::size_t cuda_ks_state_bytes(std::size_t nao, unsigned spins, unsigned diis_history,
                                bool exact_exchange = false, bool range_correction = false,
                                bool incremental_direct_jk = false);

/** State capacity for a prepared batch that can rebuild after a policy change.
 * Exchange denotes a K matrix in the state, independent of the Fock provider. */
std::size_t cuda_ks_rebuild_state_bytes(std::size_t nao, unsigned spins, unsigned diis_history,
                                        bool exchange, bool range_correction = false);

/** Exact restricted D=2CC^T factor owned by the KS final-state arena. Unlike
 * fitted U, this lease survives another radial provider's scratch writes. It
 * expires with the method token and must be ordered on its producer stream. */
struct CudaKsResidentOccupiedFactorBinding {
  int device_id{-1};
  const double* coefficients{};
  std::size_t nbf{}, rank{};
  void* stream{};
  std::uint64_t owner{}, solve_epoch{}, generation{};

  explicit operator bool() const noexcept {
    return device_id >= 0 && coefficients && nbf && rank && stream && owner && solve_epoch &&
           generation;
  }
};

/** Borrowed exact occupied factor and fitted projection for a successful
 * restricted density-fitted hybrid final state. Both allocations stay owned by
 * the KS/provider pair and are ordered by the returned stream. A subsequent
 * provider scratch writer invalidates the binding even if the KS final-state
 * token and projection shape are unchanged; reacquire before each use. */
struct CudaKsResidentFittedProjectionBinding {
  int device_id{-1};
  const double* occupied_coefficients{};
  const double* projection{};
  std::size_t nbf{}, naux{}, rank{};
  void* stream{};
  std::uint64_t owner{}, solve_epoch{}, generation{};

  explicit operator bool() const noexcept {
    return device_id >= 0 && occupied_coefficients != nullptr && projection != nullptr &&
           nbf != 0 && naux != 0 && rank != 0 && stream != nullptr && owner != 0 &&
           solve_epoch != 0 && generation != 0;
  }
};

/** Borrowed device density for a successful immutable final-state token.
 * The allocation remains owned by CudaKsPlan and is valid only while that
 * exact token remains current. No transfer or synchronization is performed. */
struct CudaKsResidentDensityBinding {
  int device_id{-1};
  const double* alpha{};
  const double* beta{};
  std::size_t matrix_elements{};
  unsigned spins{};
  /** Stream owning the accepted final density generation. Cross-stream
   * borrowers must order device reads against this stream before source reuse. */
  void* stream{};
  std::uint64_t owner{}, solve_epoch{}, generation{};

  explicit operator bool() const noexcept {
    return device_id >= 0 && alpha != nullptr && matrix_elements != 0 &&
           (spins == 1 || (spins == 2 && beta != nullptr)) && stream != nullptr && owner != 0 &&
           solve_epoch != 0 && generation != 0;
  }
};

/** Borrowed total stationary D/W for one-electron force consumers.
 * W is formed from the exact accepted final C/epsilon/occupation frame on the
 * KS stream and published only after the final-state validation drain. For UKS,
 * density is the alpha+beta total. The storage is phase-local scratch owned by
 * CudaKsPlan and is valid only while the exact token remains current. */
struct CudaKsResidentStationaryWeightsBinding {
  int device_id{-1};
  const double* density{};
  const double* weighted_density{};
  std::size_t matrix_elements{};
  unsigned spins{};
  std::uint64_t owner{}, solve_epoch{}, generation{};

  explicit operator bool() const noexcept {
    return device_id >= 0 && density != nullptr && weighted_density != nullptr &&
           matrix_elements != 0 && (spins == 1 || spins == 2) && owner != 0 && solve_epoch != 0 &&
           generation != 0;
  }
};

/** Borrowed full-grid total rho/grad-rho retained by the device-fused
 * nonlocal KS owner for its successful final generation. These arrays are
 * read-only inputs for downstream resident nonlocal force composition; the
 * owner keeps allocation/lifetime responsibility and invalidates the lease
 * with the same exact final-state token as resident D. */
struct CudaKsResidentNonlocalFeaturesBinding {
  int device_id{-1};
  const double* density{};
  const double* gradient{};
  std::size_t point_count{};
  /** Producer stream that owns the final feature generation. Downstream
   * cross-stream copies must order against this stream before source reuse. */
  void* stream{};
  std::uint64_t owner{}, solve_epoch{}, generation{};

  explicit operator bool() const noexcept {
    return device_id >= 0 && density != nullptr && gradient != nullptr && point_count != 0 &&
           stream != nullptr && owner != 0 && solve_epoch != 0 && generation != 0;
  }
};

/** Intrusive fixed-density component profile against one exact final-state
 * token. Times are CUDA-event milliseconds for provider/XC device work only;
 * event creation, validation and status reads are deliberately outside them.
 * Bit 0=J, 1=primary full-range K, 2=range-correction K, 3=semilocal XC. */
struct CudaKsFixedDensityProfile {
  std::array<double, 4> milliseconds{};
  std::uint32_t present_mask{};
};

/** Energies E[D(angle)] - E[D] of the accepted closed-shell final density D
 * rotated along its canonical HOMO->LUMO pair (#3606). Each entry is one
 * complete strict-FP64 J/K/XC evaluation with the SCF's own operators. */
struct CudaKsFrontierRotationProbe {
  double reference_energy{};
  double homo_lumo_gap{};
  std::vector<double> angles, energy_changes;
};

/** The native initial-guess owner attests cold guesses. The batch owner
 * attests moved seeds materialized from its last converged resident density.
 * Restored and caller-supplied densities have external provenance. */
enum class CudaKsSeedOrigin { External, NativeColdGuess, MovedBatchDensity };

/** Native ordinary-stream LDA/PBE RKS/UKS trajectory. The borrowed common
 * Fock plan must outlive it. Model/grid/functional identity is immutable;
 * changing it requires a new owner. Symmetric overlap and core initial density
 * are constructed on the device; explicit host warm inputs are normalized at
 * admission. No CPU XC or matrix export occurs in an iteration. Final output
 * is a separate, measured operation.
 *
 * Split enqueue/finish operations let a native ragged batch enqueue all
 * active item streams before reading their small scalar records. Each owner
 * isolates pending/active/failed/converged and last-good warm states. */
class CudaKsPlan {
 public:
  /** Curated and generated codes share the same owner; keep range-exchange and
   * nonlocal bindings when adapting an existing curated functional to its code.
   * Automatic AOT programs require strict-FP64 device-fused all-electron pure
   * semilocal execution. They do not inherit curated chunk/graph qualifications. */
  CudaKsPlan(const scf::PreparedFockPlan& fock, const AoBasis& basis, const MolecularGrid& grid,
             const scf::ScfOptions& options, std::uint32_t functional_code,
             std::size_t tile_points = 256,
             const scf::ResolvedFockBuild* range_correction = nullptr,
             nlc::Vv10Plan* nonlocal_correlation = nullptr,
             nlc::Vv10DensityDomain nonlocal_domain = nlc::Vv10DensityDomain::StrictPositive,
             CudaXcPreparationBudget xc_budget = {},
             const scf::PreparedFockPlan* range_provider = nullptr,
             const CudaXcPointProgram* user_program = nullptr,
             bool fitted_lr_response_refused = false, bool compact_fitted_range_xc = false);
  CudaKsPlan(const scf::PreparedFockPlan& fock, const AoBasis& basis, const MolecularGrid& grid,
             const scf::ScfOptions& options, SemilocalFamily functional,
             std::size_t tile_points = 256,
             const scf::ResolvedFockBuild* range_correction = nullptr,
             nlc::Vv10Plan* nonlocal_correlation = nullptr,
             nlc::Vv10DensityDomain nonlocal_domain = nlc::Vv10DensityDomain::StrictPositive,
             CudaXcPreparationBudget xc_budget = {},
             const scf::PreparedFockPlan* range_provider = nullptr);
  ~CudaKsPlan();
  CudaKsPlan(const CudaKsPlan&) = delete;
  CudaKsPlan& operator=(const CudaKsPlan&) = delete;

  /** Start fresh DIIS/history. A null seed reuses a compatible last-good
   * device density when requested; explicit seeds are normalized per spin.
   * The native cold-guess origin changes source eligibility, not seed math. */
  void begin(const std::vector<double>* initial_density = nullptr, bool reuse_warm = true,
             CudaKsSeedOrigin seed_origin = CudaKsSeedOrigin::External);
  bool active() const noexcept;
  bool pending() const noexcept;
  bool failed() const noexcept;
  /** Terminal physical-gate evidence, including norms omitted by the legacy ABI. */
  std::string failure_detail() const;
  void enqueue_iteration();
  /** Resolve a submitted iteration or bounded chunk; returns true while another is needed. */
  bool finish_iteration();
  /** Terminal result; density export is optional and never used in an iteration. */
  scf::ScfResult result(bool export_density = true);
  /** Count every physical build in a normally terminated, fully inventoried
   * ordinary attempt, including nonconvergence and warm-energy rebasing.
   * Failed/in-flight/chunk owners return no count. This does not certify a
   * converged final state or the returned-state precision audit. */
  std::optional<std::uint64_t> completed_fock_builds() const noexcept;
  /** Energy-only adapters leave the final density resident by disabling export. */
  scf::ScfResult run(const std::vector<double>* initial_density = nullptr, bool reuse_warm = true,
                     bool export_density = true,
                     CudaKsSeedOrigin seed_origin = CudaKsSeedOrigin::External);
  /** Read-only last-good seed availability; no CUDA call or density export. */
  bool has_warm_start() const noexcept;
  /** Export only the last converged state for a changed-geometry rebuild. */
  std::vector<double> warm_density();
  /** Borrow the ordinary GPU eigen provider for synchronous input admission.
   * Only symmetric (null S/X) solves are supported while this owner is idle.
   * Iteration-history scratch is reused without changing final/warm state.
   * The callback must not outlive this plan; shared seed validation retains
   * its existing reference fallback for legacy near-symmetric inputs. */
  scf::initial_guess::EigenOperation seed_eigen_operation();
  /** Borrow idle, precharged scratch for large FP64 seed-validation products.
   * Small owners and unavailable library bindings return an empty callback,
   * retaining the host validator. The callback must not outlive this owner. */
  scf::initial_guess::MatrixProductOperation seed_product_operation();
  /** Freeze replacement without disabling reuse of the last-good density. */
  void set_warm_start_updates(bool enabled) noexcept;
  /** Forget the seed without downloading or changing the current result. */
  void clear_warm_start() noexcept;
  /** Revoke final-state eligibility without changing warm-start ownership. */
  void invalidate_final_state() noexcept;
  /** Read-only host eligibility query. It performs no CUDA call or transfer. */
  generativeqc_status final_state_token(CudaKsFinalStateToken& token, std::string& detail) const;
  /** Borrow the current converged density in device memory under the same
   * exact-token contract. This is a zero-transfer execution lease for native
   * downstream consumers; callers must not retain pointers across invalidation. */
  generativeqc_status resident_final_density(const CudaKsFinalStateToken& expected,
                                             CudaKsResidentDensityBinding& binding,
                                             std::string& detail) const;
  /** Borrow the exact Cocc and complete U=B*Cocc produced by the converged
   * restricted density-fitted hybrid's final physical K build. No K rebuild,
   * transfer or synchronization is performed; the returned stream owns both
   * the factor reconstruction and the provider projection lifetime. */
  generativeqc_status resident_final_fitted_projection(
      const CudaKsFinalStateToken& expected, CudaKsResidentFittedProjectionBinding& binding,
      std::string& detail) const;
  /** Borrow the exact density-generating C independently of mutable fitted U.
   * No canonical re-diagonalization, allocation or transfer is performed. */
  generativeqc_status resident_final_occupied_factor(const CudaKsFinalStateToken& expected,
                                                     CudaKsResidentOccupiedFactorBinding& binding,
                                                     std::string& detail) const;
  /** Borrow total stationary D/W already staged by resident preparation or a
   * successful weighted final-state read. This performs no CUDA launch,
   * transfer, or synchronization. */
  generativeqc_status resident_final_stationary_weights(
      const CudaKsFinalStateToken& expected, CudaKsResidentStationaryWeightsBinding& binding,
      std::string& detail) const;
  /** Validate the exact final physical frame on device and stage total D/W
   * without exporting matrices or invoking host scientific algebra. Shared
   * acceptance gates consume only scalar packets; all scratch is precharged.
   * A previously validated weighted read may be borrowed unchanged. Repeated
   * leases preserve published pointers; stale admission submits no work, and
   * a failed proof revokes the final state without discarding last-good warm
   * storage. This does not change energy-only/default validation policy. */
  generativeqc_status prepare_resident_final_stationary_weights(
      const CudaKsFinalStateToken& expected, CudaKsResidentStationaryWeightsBinding& binding,
      KsFinalStateDiagnostic& diagnostic, std::string& detail);
  /** Zero-transfer complete-frame lease, available only after successful
   * resident preparation or a canonical weighted final-state read. */
  generativeqc_status resident_final_orbital_frame(const CudaKsFinalStateToken& expected,
                                                   CudaKsResidentOrbitalFrameBinding& binding,
                                                   std::string& detail) const;
  /** Borrow actual immutable Fock sources plus accepted F/H on the producer
   * stream. Requires the existing scalar-validated canonical-frame lease. */
  generativeqc_status resident_final_fock_sources(const CudaKsFinalStateToken& expected,
                                                  CudaKsResidentFockBinding& binding,
                                                  std::string& detail) const;
  /** Zero-transfer immutable basis/grid and accepted density lease. Requires
   * the same canonical validation as resident_final_orbital_frame; host-unfused
   * owners without a resident XC plan fail closed, without staging a copy. */
  generativeqc_status resident_final_grid(const CudaKsFinalStateToken& expected,
                                          CudaKsResidentGridBinding& binding, std::string& detail,
                                          CudaKsGridRole role = CudaKsGridRole::primary) const;
  /** Reuse the shared physical/canonical resident proof and then borrow C/eps.
   * Stale/capturing/failed states never publish a partial frame binding. */
  generativeqc_status prepare_resident_final_orbital_frame(
      const CudaKsFinalStateToken& expected, CudaKsResidentOrbitalFrameBinding& binding,
      KsFinalStateDiagnostic& diagnostic, std::string& detail);
  /** Borrow final total rho/grad-rho already produced by device-fused
   * nonlocal XC. The binding is available only for the exact current token
   * and performs no transfer, synchronization or numerical launch. */
  generativeqc_status resident_final_nonlocal_features(
      const CudaKsFinalStateToken& expected, CudaKsResidentNonlocalFeaturesBinding& binding,
      std::string& detail) const;
  /** Intrusively replay J/K/XC at the exact resident final density without
   * executing SCF or publishing a new density/XC generation. This is a
   * diagnostic boundary only; nonlocal XC is intentionally excluded. */
  generativeqc_status profile_fixed_density_components(const CudaKsFinalStateToken& expected,
                                                       CudaKsFixedDensityProfile& profile,
                                                       std::string& detail);
  /** Evaluate the final closed-shell energy along its canonical HOMO->LUMO
   * rotation at each angle (radians) without changing the published state.
   * Probe densities and saved J/K/XC outputs borrow the idle DIIS history;
   * J/K/XC outputs are restored bit for bit before return. Provider scratch
   * leases (the retained DF occupied projection) are revoked, so dependent
   * consumers take their ordinary bounded fallback. NOT_IMPLEMENTED means
   * the owner cannot run the probe (open shell, no virtual orbital, nonlocal
   * or host XC, or insufficient idle history storage). */
  generativeqc_status probe_frontier_rotation(const CudaKsFinalStateToken& expected,
                                              const std::vector<double>& angles,
                                              CudaKsFrontierRotationProbe& probe,
                                              std::string& detail);
  /** Export D(angle) of the same rotation as a host restricted density seed. */
  generativeqc_status frontier_rotated_density(const CudaKsFinalStateToken& expected,
                                               double angle, std::vector<double>& density,
                                               std::string& detail);
  /** Export a detached, strictly validated current physical state. Exact-token
   * comparison
   * precedes transfer; eligibility is rechecked before publication.
   * W is built only when
   * explicitly requested. */
  generativeqc_status read_final_state(const CudaKsFinalStateToken& expected,
                                       bool compute_weighted_density, VerifiedKsFinalState& state,
                                       std::string& detail);
  /** At an idle force boundary, retire the optional cold-SCF anchor first,
   * then optional SCF ERIs and the density provider if the requested additional
   * device envelope still exceeds free memory. Captured execution regions are
   * invalidated before provider release; future SCF uses generated bindings.
   * D/W/XC, the exact final token and the last-good warm seed remain owned by this plan.
   * Receipt: requested bytes, free before, free after, retired reserved device bytes.
   * This is not a reservation: the actual consumer still owns allocation and
   * budget failure. A conservative upper bound must not reject a smaller fit. */
  generativeqc_status prepare_force_memory(const CudaKsFinalStateToken& expected,
                                           std::size_t additional_device_bytes,
                                           std::array<std::uint64_t, 4>& receipt,
                                           std::string& detail);

  /** Bind the imminent consumer before SCF, including zero-allocation forces.
   * The force flag selects the physical stopping contract independently of
   * retained storage. Additional bytes only guide warm-anchor placement;
   * they never reserve memory or authorize exceeding the force budget. */
  void set_following_force_request(bool compute_forces,
                                   std::size_t additional_device_bytes) noexcept;

  const CudaKsResources& resources() const noexcept;
  /** Optional prepared-operation provenance; null means that the owner did
   * not admit a separate preparation budget. No selection happens here. */
  const tensor::PanelProductDiagnostic* density_provider_diagnostic() const noexcept;
  /** Complete prepared reconstruction/basis offers, including negative/resource
   * evidence. This view never performs discovery or changes the selected route. */
  const tensor::CudaStructuredProductBinding* structured_provider_diagnostic() const noexcept;
  CudaKsTransfers transfers() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace generativeqc::dft
