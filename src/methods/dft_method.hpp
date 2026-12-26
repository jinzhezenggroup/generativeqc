#ifndef GENERATIVEQC_METHODS_DFT_METHOD_HPP
#define GENERATIVEQC_METHODS_DFT_METHOD_HPP

#include <array>
#include <memory>
#include <optional>
#include <span>
#include <string>

#include "dft/cuda_ks_final_state.hpp"
#include "dft/cuda_ks_resident_fock.hpp"
#include "dft/cuda_ks_resident_frame.hpp"
#include "dft/cuda_ks_resident_grid.hpp"
#include "dft/cuda_stationary_capacity.hpp"
#include "dft/cuda_stationary_controller.hpp"
#include "dft/grid.hpp"
#include "methods/method.hpp"

namespace generativeqc::dft {
class AoBasis;
struct SemilocalPointProgram;
}  // namespace generativeqc::dft
namespace generativeqc::scf {
class PreparedFockPlan;
}
namespace generativeqc::dft::dispersion {
class D3Plan;
class D4Plan;
class GcpCudaPlan;
}  // namespace generativeqc::dft::dispersion

namespace generativeqc::methods::detail {

/** Model-level capability upper bound without a molecule or CUDA operation.
 * Actual shape, resources and final-state admission remain per prepared item. */
bool dft_cuda_stationary_model_available(const generativeqc_method_descriptor& descriptor);

/** A current automatic CUDA execution receipt. Text and addresses refer to
 * process-lifetime linked descriptors; work belongs to the retained native
 * controller and is published only for a force at the current final token. */
struct KsAutomaticArtifactDiagnostic {
  std::array<const char*, 11> identities{};
  std::array<const void*, 4> artifact_owners{};
  std::array<std::uint64_t, 43> work{};
};
generativeqc_status dft_automatic_artifact_diagnostic(const PreparedBatch& batch, std::size_t index,
                                                      KsAutomaticArtifactDiagnostic& output,
                                                      std::string& detail);

/** Context-qualified additional CUDA force capacity without any CUDA operation.
 * Shapes are atoms, AOs, primitives, grid points, maximum shell l, ECP terms
 * and total ECP core electrons. Element metadata resolves independent ragged
 * grid extents through the same native point-count rules as preparation. The
 * legacy shape omits AO representation; layout-specific bindings require an
 * explicit representation rather than inferring it from counts. Model
 * admission is shared with prepared owners; this metadata alone neither
 * supplies a final token nor evaluates science. */
generativeqc_status dft_cuda_stationary_capacity(
    const generativeqc_method_descriptor& descriptor, std::span<const std::uint64_t> shape,
    dft::CudaStationaryCapacity& capacity, std::string& detail,
    std::span<const std::uint32_t> elements = {},
    std::optional<core::BasisRepresentation> representation = std::nullopt);

/** Read the same capacity from an authenticated prepared item, before SCF. */
generativeqc_status dft_cuda_stationary_capacity(PreparedBatch& batch, std::size_t index,
                                                 dft::CudaStationaryCapacity& capacity,
                                                 std::string& detail);

/** Bound one retained consumer, including future geometry rebuilds. Admission
 * remains scientific/context-specific; this only selects optional AO caching. */
generativeqc_status dft_cuda_stationary_limit(PreparedBatch& batch, std::size_t index,
                                              std::size_t maximum_device_bytes,
                                              std::string& detail);

/** Detached derivative inputs copied from the same owner as the #162 state.
 * The token remains authoritative: this copy alone never proves freshness. */
struct KsFixedDensityProfile {
  std::array<double, 4> milliseconds{};
  std::uint32_t present_mask{};
};

struct KsDerivativeSnapshot {
  dft::VerifiedKsFinalState state;
  core::System system;
  std::vector<double> overlap, packed_basis, points, weights;
  std::vector<std::uint32_t> grid_owners;
  std::vector<double> atomic_weights;
  dft::CudaMolecularGridView resident_grid;
  std::vector<double> nonlocal_points, nonlocal_weights, nonlocal_atomic_weights;
  std::vector<std::uint32_t> nonlocal_grid_owners;
  dft::CudaMolecularGridView nonlocal_resident_grid;
  std::uint64_t export_d2h_bytes{}, export_reads{}, export_synchronizations{};
};

/** Borrowed native CPU sources from the exact current KS geometry owner.
 * The caller must hold its context lock throughout this synchronous lifetime;
 * replay, destruction or releasing that lock invalidates the binding. This
 * neither exports a stationary frame nor grants any derivative capability.
 * Dispersion describes only the native owner's correction, not an additional
 * total-method correction composed independently by a frontend.
 */
struct KsHostDerivativeSources {
  const core::System* system{};
  const scf::PreparedFockPlan* fock{};
  const dft::AoBasis* basis{};
  const dft::MolecularGrid* grid{};
  const named_ks::Dispersion* dispersion{};
  const dft::SemilocalPointProgram* user_point{};
  bool has_unlinked_post_scf_correction{};
};

/** Authenticate the exact token before borrowing; every failure clears output.
 * No numerical buffers, reconstructed sources or evaluations are created.
 */
generativeqc_status borrow_dft_host_derivative_sources(PreparedBatch& batch, std::size_t index,
                                                       const dft::CudaKsFinalStateToken& expected,
                                                       KsHostDerivativeSources& output,
                                                       std::string& detail);

generativeqc_status read_dft_derivative_state(PreparedBatch& batch, std::size_t index,
                                              const dft::CudaKsFinalStateToken& expected,
                                              KsDerivativeSnapshot& output, std::string& detail);

/** Borrow the current owner's immutable XC/integral geometry sources without
 * exporting D/F/C/W again. Callers must already own a verified stationary
 * snapshot and use its D/W, or the same token's resident device weights. This
 * checks freshness but never supplies a new final-state proof by itself. */
generativeqc_status read_dft_derivative_sources(PreparedBatch& batch, std::size_t index,
                                                const dft::CudaKsFinalStateToken& expected,
                                                KsDerivativeSnapshot& output, std::string& detail);

/** Token-checked borrow valid only while the caller holds the batch context lock.
 * Copies no geometry/grid/state buffers; the prepared owner retains storage. */
generativeqc_status borrow_dft_integral_system(PreparedBatch& batch, std::size_t index,
                                               const dft::CudaKsFinalStateToken& expected,
                                               const core::System*& output, std::string& detail);

/** Borrow immutable correction metadata under the batch context lock. If any
 * active correction cannot be represented, the borrow fails rather than
 * allowing publication of an electronic-only result. */
struct KsHessianCorrections {
  const dft::dispersion::D4Plan* d4{};
  const dft::dispersion::GcpCudaPlan* gcp{};
  const dft::dispersion::D3Plan* d3{};
  bool gqc_rxn3c_srb{false};
};
generativeqc_status borrow_dft_hessian_corrections(PreparedBatch& batch, std::size_t index,
                                                   const dft::CudaKsFinalStateToken& expected,
                                                   KsHessianCorrections& output,
                                                   std::string& detail);

/** Private #2151 single-calculation stationary integral-source bridge.
 * Reuses the exact converged owner and the already qualified DF (CPU/CUDA)
 * or Direct (CUDA) derivative provider. The output is source-major
 * [H', overlap/Pulay, Coulomb J', exchange K'], four times 3*Natom.
 * These are +dE/dR integral terms, NOT a complete molecular gradient or force:
 * XC, Becke moving-grid and nuclear terms belong to a later consumer.
 * Unsupported Hamiltonians (ECP, range, nonlocal, D4) fail closed.
 * All supplied D/W blocks must belong to expected and are validated by the
 * caller's verified final-state export; live token is rechecked by the owner.
 * Failure clears output/work and never authorizes GENERATIVEQC_PROPERTY_FORCES.
 */
generativeqc_status dft_prepared_integral_gradient_cached(
    PreparedCalculation& calculation, const dft::CudaKsFinalStateToken& expected,
    const std::vector<scf::reference::Matrix>& density,
    const std::vector<scf::reference::Matrix>& weighted_density, std::vector<double>& output,
    std::size_t maximum_bytes, std::array<std::uint64_t, 9>& work, std::string& detail);

/** Dry capacity for lazy CUDA integral derivative owners under a live token.
 * Zero means the derivative owner was already charged to SCF. This excludes
 * DF response storage and does not allocate or grant force capability. */
generativeqc_status dft_cuda_integral_gradient_additional_device_bytes(
    PreparedBatch& batch, std::size_t index, const dft::CudaKsFinalStateToken& expected,
    std::size_t& bytes, std::string& detail);

/** Conditional SCF-cache reclamation before a complete force consumer allocates.
 * Receipt is requested/free-before/free-after/retired device bytes; no scientific
 * state or final-state identity changes. This does not reserve device memory. */
generativeqc_status dft_cuda_prepare_force_memory(PreparedBatch& batch, std::size_t index,
                                                  const dft::CudaKsFinalStateToken& expected,
                                                  std::size_t additional_device_bytes,
                                                  std::array<std::uint64_t, 4>& receipt,
                                                  std::string& detail);

/** CUDA stationary integral sources: hcore, overlap/Pulay, J and full-range K,
 * or separate SR-K/LR-K for range-separated models. Direct consumers validate
 * and stage resident D/W without exporting a detached frame; the retained DF
 * response contract still requires its explicit host snapshot. The live token
 * binds geometry, radial parameters and spin. XC, nonlocal correlation and
 * nuclear repulsion remain separate consumers, not a complete force. */
generativeqc_status dft_cuda_integral_gradient(PreparedBatch& batch, std::size_t index,
                                               const dft::CudaKsFinalStateToken& expected,
                                               std::vector<double>& output,
                                               std::size_t maximum_bytes,
                                               std::array<std::uint64_t, 9>& work,
                                               std::string& detail);

/** Private complete-source CUDA Direct qualification endpoint, not public
 * force admission. PBE/PBE0 RKS/UKS only. The additional device allowance
 * excludes the already charged SCF/Fock frame. Failure preserves output; the
 * exact final token gates both submission and terminal publication. */
generativeqc_status dft_cuda_native_stationary_gradient(
    PreparedBatch& batch, std::size_t index, const dft::CudaKsFinalStateToken& expected,
    std::size_t maximum_device_bytes, std::vector<double>& output,
    dft::CudaStationaryResources& resources, std::string& detail,
    scf::DirectForcePrecisionRequest* precision = nullptr);

/** Snapshot-backed variant for a consumer that already exported and validated
 * D/W under the exact same live token. The native owner still revalidates the
 * resident device density before two-electron derivative execution. */
generativeqc_status dft_cuda_integral_gradient_cached(
    PreparedBatch& batch, std::size_t index, const dft::CudaKsFinalStateToken& expected,
    const std::vector<scf::reference::Matrix>& density,
    const std::vector<scf::reference::Matrix>& weighted_density, std::vector<double>& output,
    std::size_t maximum_bytes, std::array<std::uint64_t, 9>& work, std::string& detail,
    bool combined_two_electron = false, bool separate_ecp = false);

/** Token-checked CPU VV10 compatibility sources from the prepared pair plan. */
generativeqc_status dft_cpu_semilocal_compat_gradient_cached(
    PreparedBatch& batch, std::size_t index, const dft::CudaKsFinalStateToken& expected,
    const std::vector<scf::reference::Matrix>& density, std::size_t tile_points,
    std::vector<double>& output, std::size_t maximum_bytes, std::uint64_t& numeric_bytes,
    std::string& detail);

generativeqc_status dft_cpu_nonlocal_compat_gradient_cached(
    PreparedBatch& batch, std::size_t index, const dft::CudaKsFinalStateToken& expected,
    const std::vector<scf::reference::Matrix>& density, std::size_t tile_points,
    std::vector<double>& output, std::size_t maximum_bytes, std::array<std::uint64_t, 2>& work,
    std::string& detail);

/** Token-checked density-fitted stationary integral sources for CPU or CUDA.
 * Output is source-major [hcore, overlap/Pulay, J_DF, K_DF], each block
 * containing 3*Natom values. D/W must be the already validated snapshot frame. */
generativeqc_status dft_density_fitted_integral_gradient_cached(
    PreparedBatch& batch, std::size_t index, const dft::CudaKsFinalStateToken& expected,
    const std::vector<scf::reference::Matrix>& density,
    const std::vector<scf::reference::Matrix>& weighted_density, std::vector<double>& output,
    std::size_t maximum_bytes, std::array<std::uint64_t, 9>& work, std::string& detail);

/** Reservation and usage receipt for the native CPU weighted LR source. */
struct CpuMixedRangeWork {
  std::size_t maximum_bytes{};
  std::array<std::uint64_t, 4> usage{};
};

/** Mixed fitted-primary/exact-LR sources through the shared native composer.
 * On CPU, a non-null cpu_range selects native LR within cpu_range->maximum_bytes
 * and requires an empty lr_correction. Legacy CPU callers with cpu_range ==
 * nullptr pass their already weighted correction in lr_correction. CUDA owns
 * its resident derivative execution. Output is [H, Pulay, J_DF, K_SR, K_LR]. */
generativeqc_status dft_mixed_density_fitted_integral_gradient_cached(
    PreparedBatch& batch, std::size_t index, const dft::CudaKsFinalStateToken& expected,
    const std::vector<scf::reference::Matrix>& density,
    const std::vector<scf::reference::Matrix>& weighted_density,
    std::span<const double> lr_correction, std::vector<double>& output, std::size_t maximum_bytes,
    std::array<std::uint64_t, 9>& work, std::string& detail,
    CpuMixedRangeWork* cpu_range = nullptr);

/** Token-checked full-range J'/K' through the prepared Direct shell owner.
 * Output is source-major [J,K], each block containing 3*Natom values. */
generativeqc_status dft_cuda_full_range_integral_derivatives(
    PreparedBatch& batch, std::size_t index, const dft::CudaKsFinalStateToken& expected,
    std::vector<double>& output, std::string& detail);

/** Borrow the exact native canonical frame without detached numerical export.
 * With prepare=true, run/reuse the shared scalar-only physical/canonical proof.
 * With prepare=false, perform only a zero-transfer token/storage check; this
 * mode is suitable for reauthentication around a native response consumer.
 * CPU owners, missing/unconverged items and stale tokens fail closed and clear
 * binding. The caller retains the prepared batch and its execution exclusion.
 */
generativeqc_status dft_cuda_resident_orbital_frame(PreparedBatch& batch, std::size_t index,
                                                    const dft::CudaKsFinalStateToken& expected,
                                                    dft::CudaKsResidentOrbitalFrameBinding& binding,
                                                    std::string& detail, bool prepare = false);

/** Borrow actual prepared Fock sources and accepted F/H after canonical
 * validation. No numerical work or provider scratch mutation is authorized. */
generativeqc_status dft_cuda_resident_fock_sources(PreparedBatch& batch, std::size_t index,
                                                   const dft::CudaKsFinalStateToken& expected,
                                                   dft::CudaKsResidentFockBinding& binding,
                                                   std::string& detail);

/** Borrow the actual XC owner's packed basis/quadrature and the exact accepted
 * density after resident canonical preparation. No device/panel allocation, transfer or
 * scientific work; stale/missing/CPU/host-unfused owners clear the binding.
 * The enclosing endpoint retains the batch and excludes concurrent calls. */
generativeqc_status dft_cuda_resident_grid_reference(
    PreparedBatch& batch, std::size_t index, const dft::CudaKsFinalStateToken& expected,
    dft::CudaKsResidentGridBinding& binding, std::string& detail,
    dft::CudaKsGridRole role = dft::CudaKsGridRole::primary);

/** Borrow the accepted spin density directly from the exact CUDA KS
 * final-state owner. No transfer or synchronization is performed. source_stream
 * owns the accepted density generation; downstream device consumers must order
 * any cross-stream copy/read against it before the source can be reused. */
generativeqc_status dft_cuda_resident_density(PreparedBatch& batch, std::size_t index,
                                              const dft::CudaKsFinalStateToken& expected,
                                              int& device, const double*& alpha,
                                              const double*& beta, std::size_t& matrix_elements,
                                              unsigned& spins, void*& source_stream,
                                              std::string& detail);

/** Intrusive CUDA-event timings for J/K/XC replay at the exact resident final
 * density. No SCF step or new final-state generation is executed. */
generativeqc_status dft_cuda_fixed_density_profile(PreparedBatch& batch, std::size_t index,
                                                   const dft::CudaKsFinalStateToken& expected,
                                                   KsFixedDensityProfile& profile,
                                                   std::string& detail);

/** Borrow the final device-resident total rho/grad-rho for the exact KS
 * token. Pointers remain owned by the prepared CUDA KS plan and are valid only
 * while that owner and token remain current. source_stream identifies the CUDA
 * stream that owns the final feature generation so a downstream D2D handoff can
 * establish a device-side dependency before source reuse. This helper performs
 * no transfer or synchronization. */
generativeqc_status dft_cuda_resident_grid(PreparedBatch& batch, std::size_t index,
                                           const dft::CudaKsFinalStateToken& expected, int& device,
                                           const double*& points, const double*& weights,
                                           const double*& atomic_weights, std::size_t& point_count,
                                           std::string& detail);

generativeqc_status dft_cuda_resident_nonlocal_features(PreparedBatch& batch, std::size_t index,
                                                        const dft::CudaKsFinalStateToken& expected,
                                                        int& device, const double*& density,
                                                        const double*& gradient,
                                                        std::size_t& point_count,
                                                        void*& source_stream, std::string& detail);

generativeqc_status validate_dft_system(generativeqc_method method, const core::System& system,
                                        std::string& detail);

/** Convert one completed native KS solve into the method-neutral publication record.
 * Kept in detail scope so adapter field coverage can be tested without a backend execution. */
Result adapt_dft_result(scf::ScfResult native, generativeqc_backend backend);

/** Internal #163 handoff. These helpers accept prepared CPU RKS/CUDA KS owners;
 * they do not extend public result layouts or authorize force execution. */
generativeqc_status dft_final_state_token(const PreparedCalculation& calculation,
                                          dft::CudaKsFinalStateToken& token, std::string& detail);
generativeqc_status read_dft_final_state(PreparedCalculation& calculation,
                                         const dft::CudaKsFinalStateToken& expected,
                                         bool compute_weighted_density,
                                         dft::VerifiedKsFinalState& state, std::string& detail);
generativeqc_status dft_final_state_token(const PreparedBatch& batch, std::size_t index,
                                          dft::CudaKsFinalStateToken& token, std::string& detail);
generativeqc_status read_dft_final_state(PreparedBatch& batch, std::size_t index,
                                         const dft::CudaKsFinalStateToken& expected,
                                         bool compute_weighted_density,
                                         dft::VerifiedKsFinalState& state, std::string& detail);

std::unique_ptr<PreparedCalculation> prepare_dft_calculation(
    const Capabilities& capabilities, core::ContextState& context, const core::System& system,
    const generativeqc_method_descriptor& descriptor,
    const core::System* auxiliary_basis = nullptr);

std::unique_ptr<PreparedBatch> prepare_dft_batch(const Capabilities& capabilities,
                                                 core::ContextState& context,
                                                 std::vector<core::System> systems,
                                                 const generativeqc_method_descriptor& descriptor,
                                                 generativeqc_batch_flags flags,
                                                 const core::System* auxiliary_basis = nullptr);

/** Complete named composition, reusing the ordinary KS owner and final-state
 * ports. Geometry corrections are computed and published inside its replay. */
std::unique_ptr<PreparedCalculation> prepare_composed_dft_calculation(
    const Capabilities&, core::ContextState&, const core::System&,
    const generativeqc_method_descriptor&, const core::System*, const named_ks::Dispersion*,
    std::uint64_t maximum_bytes, std::uint64_t cpu_packed_eri_bytes,
    std::uint64_t cpu_shell_eri_cache_bytes, const named_ks::Pt2Correlation* pt2 = nullptr);
std::unique_ptr<PreparedBatch> prepare_composed_dft_batch(
    const Capabilities&, core::ContextState&, std::vector<core::System>,
    const generativeqc_method_descriptor&, generativeqc_batch_flags, const core::System*,
    const named_ks::Dispersion*, std::uint64_t maximum_bytes, std::uint64_t cpu_packed_eri_bytes,
    const scf::RksColdFockDamping* cold_damping, std::uint64_t cpu_shell_eri_cache_bytes,
    std::shared_ptr<const dft::SemilocalPointProgram> user_point = {},
    const named_ks::Pt2Correlation* pt2 = nullptr);

}  // namespace generativeqc::methods::detail

#endif
