#include "dft/cuda_stationary_controller.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <stdexcept>
#include <string_view>

#include "dft/cuda_grid_api.hpp"
#include "dft/cuda_stationary_capacity.hpp"
#include "dft/cuda_xc_point_program.hpp"
#include "generativeqc/generativeqc.hpp"
#include "runtime/cuda_component_trace.hpp"
#include "runtime/cuda_resources.cuh"
#include "scf/cuda/rhf_policy.hpp"
#include "scf/cuda_df_gradient.hpp"
#include "scf/cuda_fock_execution.hpp"
#include "scf/cuda_one_electron_gradient.hpp"
#include "xc_cpu_generated.hpp"

namespace generativeqc::dft {
namespace {
std::atomic<std::uint64_t> next_center_pair_epoch{1};

void require_stationary_call(int status, const std::array<char, 512>& error) {
  // Private executor codes are device/host OOM (2/3) and driver failure (4),
  // not the public enum. Driver failure must not trigger a numerical seed
  // retry.
  if (status == 2 || status == 3) throw std::bad_alloc();
  if (status == 4) throw Error(GENERATIVEQC_STATUS_CUDA_ERROR, error.data());
  if (status) throw std::runtime_error(error.data());
}
void require_grid_call(int status, const std::array<char, 512>& error) {
  if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
  if (status) throw Error(static_cast<generativeqc_status>(status), error.data());
}
/** Preserve driver errors through the same typed public boundary as grid calls.
 */
void stationary_cuda_check(cudaError_t status) {
  if (status == cudaErrorMemoryAllocation) throw std::bad_alloc();
  if (status != cudaSuccess)
    throw Error(GENERATIVEQC_STATUS_CUDA_ERROR, cudaGetErrorString(status));
}

/** Share the standalone force owner's explicit override and work crossover. */
bool nonlocal_reuse_selected(std::size_t points) {
  const auto* selector = std::getenv("GENERATIVEQC_VV10_COMPONENT_REUSE");
  return selector && *selector ? std::string_view(selector) == "1" : points >= 65536;
}
}  // namespace

/** Full-grid VV10 seeds stay on device; only topology is retained on host. */
struct CudaStationaryController::NonlocalOwner {
  CudaMolecularGridView quadrature;
  nlc::Vv10CudaDeviceLayout layout;
  std::size_t points_per_atom{};
  std::vector<std::size_t> xc_offsets, offsets;
  std::vector<double> xc_radii, radii;
  // A shared panel also borrows stationary topology, not just coordinates.
  bool shared_grid{};
  runtime::OwnedCudaBuffer<double> effective, seeds, workspace;
  runtime::OwnedCudaBuffer<int> errors;
  // Coordinates, weights, parameters and grid lifetime are fixed by this
  // controller. The device key additionally compares every density-dependent
  // ingredient bitwise and retains the previous generation's error status.
  bool comparison_issued{};
  std::string reuse_schedule;
  bool reuse_ready{};
};

CudaStationaryController::CudaStationaryController(const core::System& system, const AoBasis& basis,
                                                   const MolecularGrid& grid,
                                                   const CudaStationaryBinding& binding, int device,
                                                   std::size_t tile_points,
                                                   std::size_t maximum_device_bytes,
                                                   const MolecularGrid* nonlocal_grid)
    : device_(device),
      binding_(&binding),
      quadrature_(grid.cuda_view()),
      aos_(basis.nao),
      tile_points_(std::min(
          tile_points,
          std::max(grid.point_count(), nonlocal_grid ? nonlocal_grid->point_count() : 0))) {
  if (!binding_ || !quadrature_ || quadrature_.device != device || !tile_points_ || !basis.natom ||
      basis.natom != system.atoms.size() || grid.spec().partition_iterations != 3)
    throw std::invalid_argument(
        "native CUDA stationary owner has no qualified profile/grid domain");
  if (binding_->bind_point &&
      (!binding_->point_program ||
       binding_->point_program->functional_code != binding_->model.functional ||
       binding_->point_program->domain_version != binding_->model.domain_version))
    throw std::invalid_argument("stationary point producer differs from its scientific model");
  system_ = system;
  maximum_device_bytes_ = maximum_device_bytes;
  points_per_atom_ = grid.spec().version == 4 ? 0 : grid_points_per_atom(grid.spec());
  coincident_tolerance_ = grid.spec().coincident_tolerance;
  const auto capacity = cuda_stationary_capacity(*binding_, basis.natom, aos_, basis.nprimitive,
                                                 grid.point_count(), tile_points_, false,
                                                 nonlocal_grid ? nonlocal_grid->point_count() : 0);
  if (basis.packed.size() != capacity.packed_elements)
    throw std::invalid_argument("native stationary capacity/basis layout mismatch");
  const auto& storage = capacity.grid;
  maximum_device_bytes = std::min(maximum_device_bytes, runtime::device_resource_available(device));
  resources_.minimum_device_bytes = capacity.minimum_device_bytes;
  if (resources_.minimum_device_bytes > maximum_device_bytes) throw std::bad_alloc();
  // Missing optional masks must not evict the pre-existing geometry cache.
  // Public fleet admission still reserves either the full cached tier or the
  // dense minimum; a private intermediate allowance may retain geometry alone.
  const auto geometry_cached_bytes = capacity.cached_device_bytes - capacity.ao_map_bytes;
  const bool cached = geometry_cached_bytes <= maximum_device_bytes;
  const bool admit_map = capacity.cached_device_bytes <= maximum_device_bytes;
  resources_.cached_geometry = cached;
  const auto stationary_budget =
      cached ? capacity.stationary_cached_bytes : capacity.stationary_minimum_bytes;
  resources_.device_upper_bytes =
      cached ? (admit_map ? capacity.cached_device_bytes : geometry_cached_bytes)
             : capacity.minimum_device_bytes;
  resources_.grid_numeric_bytes = storage.allocation_bytes;
  resources_.stationary_numeric_bytes = stationary_budget + capacity.nonlocal_device_bytes;
  resources_.grid_provider_allowance_bytes = storage.provider_allowance;
  mixed_grid_budget_ = maximum_device_bytes - resources_.device_upper_bytes;
  unsigned order = 0;
  while ((order + 1) * (order + 2) * (order + 3) / 6 < binding_->ao_jets) ++order;
  if (order > 3 || (order + 1) * (order + 2) * (order + 3) / 6 != binding_->ao_jets)
    throw std::invalid_argument("native stationary profile AO jets have no grid producer");
  for (const auto& atom : system.atoms) {
    centers_.insert(centers_.end(), atom.position.begin(), atom.position.end());
    charges_.push_back(atom.ionic_charge());
  }
  runtime::CudaDeviceScope device_scope(device, stationary_cuda_check);
  cudaDeviceProp property{};
  stationary_cuda_check(cudaGetDeviceProperties(&property, device));
  std::array<char, 512> error{};
  try {
    if (binding.model.nonlocal_b != 0) {
      if (!nonlocal_grid || !binding.nonlocal_geometry || !binding.grid_topology)
        throw std::invalid_argument("native composite lacks nonlocal grid/provider");
      nonlocal_ = std::make_unique<NonlocalOwner>();
      auto& pair = *nonlocal_;
      pair.quadrature = nonlocal_grid->cuda_view();
      if (!pair.quadrature || pair.quadrature.device != device)
        throw std::invalid_argument("native nonlocal quadrature device mismatch");
      const auto points = pair.quadrature.point_count;
      pair.points_per_atom =
          nonlocal_grid->spec().version == 4 ? 0 : grid_points_per_atom(nonlocal_grid->spec());
      // The molecular domain producer marks density-screened rows with -0.
      // Select its qualified pair schedule just as the standalone force owner
      // does. Active signed/zero quadrature weights retain their derivatives;
      // raw fixed-grid consumers do not have this molecular mask contract.
      pair.layout = nlc::vv10_cuda_device_layout(points, tile_points_, true, true, true);
      pair.effective.allocate(device, 5 * points);
      pair.seeds.allocate(device, 6 * points + 1);
      pair.workspace.allocate(device, pair.layout.workspace_bytes / sizeof(double));
      pair.errors.allocate(device, 3);
      auto topology = [&](const MolecularGrid& source, auto& offsets, auto& radii) {
        offsets.push_back(0);
        for (const auto& atom : system.atoms) {
          offsets.push_back(offsets.back() +
                            (source.spec().version == 4
                                 ? grid_atom_point_count(source.spec(), atom.atomic_number)
                                 : grid_points_per_atom(source.spec())));
          if (source.spec().version == 4)
            radii.push_back(source.spec().element_radii[atom.atomic_number]);
        }
        if (offsets.back() != source.point_count())
          throw std::invalid_argument("native nonlocal topology extent mismatch");
      };
      topology(grid, pair.xc_offsets, pair.xc_radii);
      topology(*nonlocal_grid, pair.offsets, pair.radii);
      pair.shared_grid = pair.quadrature.points == quadrature_.points &&
                         pair.quadrature.point_count == quadrature_.point_count &&
                         pair.quadrature.device == quadrature_.device &&
                         pair.points_per_atom == points_per_atom_ &&
                         pair.offsets == pair.xc_offsets && pair.radii == pair.xc_radii;
    }
    grid_provider_allowance_.emplace(device, storage.provider_allowance);
    require_stationary_call(
        binding_->create(device, property.major, property.minor, basis.natom, aos_,
                         basis.nprimitive, tile_points_, 1, binding_->spin_blocks,
                         std::max(std::size_t{1}, basis.natom * (basis.natom - 1) / 2),
                         stationary_budget, capacity.geometry_lanes, capacity.geometry_threads,
                         &stationary_, error.data(), error.size()),
        error);
    if (binding_->bind_point) {
      require_stationary_call(
          binding_->bind_point(stationary_, binding_->point_program, error.data(), error.size()),
          error);
    }
    if (grid.spec().version == 4) {
      if (!binding_->grid_topology)
        throw std::invalid_argument("stationary binding lacks variable atom grid support");
      std::vector<std::size_t> offsets{0};
      std::vector<double> radii;
      for (const auto& atom : system.atoms) {
        offsets.push_back(offsets.back() + grid_atom_point_count(grid.spec(), atom.atomic_number));
        radii.push_back(grid.spec().element_radii[atom.atomic_number]);
      }
      if (offsets.back() != grid.point_count())
        throw std::invalid_argument("stationary molecular grid topology mismatch");
      require_stationary_call(binding_->grid_topology(stationary_, offsets.data(), radii.data(),
                                                      basis.natom, error.data(), error.size()),
                              error);
    }
    std::vector<std::int64_t> ranges(2 * aos_), atoms(aos_);
    // This owner never submits AO integral tasks: native providers supply those
    // already-contracted sources. Only atom labels enter geometry AD;
    // normalized AO expansions remain owned by the grid's unchanged packed
    // basis.
    std::vector<double> norms(aos_, 1.0);
    const auto* primitives = basis.packed.data() + 3 * basis.natom;
    const auto* records = primitives + 2 * basis.nprimitive;
    for (std::size_t orbital = 0; orbital < aos_; ++orbital) {
      atoms[orbital] = static_cast<std::int64_t>(records[16 * orbital]);
      ranges[2 * orbital] = static_cast<std::int64_t>(records[16 * orbital + 1]);
      ranges[2 * orbital + 1] = static_cast<std::int64_t>(records[16 * orbital + 2]);
    }
    require_stationary_call(binding_->topology(stationary_, primitives, ranges.data(), norms.data(),
                                               atoms.data(), error.data(), error.size()),
                            error);
    const std::array<std::size_t, 3> dimensions{basis.natom, basis.nprimitive, aos_};
    require_grid_call(grid_cuda_create_v3(
                          device, property.major, property.minor, dimensions.data(),
                          basis.packed.data(), tile_points_, order, storage.allocation_bytes, aos_,
                          nullptr, 0, binding_->feature_mask, &grid_, error.data(), error.size()),
                      error);
    generativeqc_tensor::Metrics metrics;
    std::array<int, 3> versions{};
    require_grid_call(
        grid_cuda_metrics_v1(grid_, &metrics, versions.data(), error.data(), error.size()), error);
    resources_.grid_provider_retained_bytes = metrics.provider_retained_bytes;
    resources_.grid_prepare_device_delta = metrics.prepare_device_delta;
    if (metrics.provider_retained_bytes > storage.provider_allowance)
      throw std::runtime_error("native stationary grid provider exceeds its retained allowance");
    // A dense ablation must use this same complete native endpoint, rather
    // than changing the scientific model or routing through Python forces.
    // This control can only decline an otherwise admitted optional map.
    // The exact AO active-set map screens Gaussian basis functions on the DFT
    // quadrature grid and does not depend on ECP terms, so ECP-bearing heavy-atom
    // and transition-metal systems safely reuse the same sparse grid path.
    const auto* ao_map_control = std::getenv("GENERATIVEQC_CUDA_FORCE_ACTIVE_AO");
    const bool ao_map_enabled = !ao_map_control || std::string_view(ao_map_control) != "0";
    if (ao_map_enabled && admit_map && capacity.ao_map_bytes) {
      // The controller owns an immutable basis and borrows its parent's frozen
      // quadrature for its entire lifetime. Geometry updates replace that parent
      // and controller. The grid owner additionally checks its geometry epoch,
      // exact point pointer/span, derivative order and this binding identity.
      std::array<std::size_t, 8> map{};
      const auto status = grid_cuda_prepare_exact_ao_map_device_v1(
          grid_, quadrature_.points, quadrature_.point_count, 1e-16, capacity.ao_map_bytes,
          binding_->plan_identity, map.data(), error.data(), error.size());
      // Optional allocation failure leaves the dense owner usable. Scientific
      // or driver failures must still propagate through their typed boundary.
      if (status != GENERATIVEQC_STATUS_OUT_OF_MEMORY) require_grid_call(status, error);
      if (!status && map[0]) {
        resources_.ao_map_host_bytes = capacity.ao_map_host_bytes;
        ao_map_device_bytes_ = capacity.ao_map_bytes;
        // Declining a high-occupancy map keeps every AO; it never raises the
        // cutoff. Retained mask storage remains charged to the cached tier.
        indexed_grid_ =
            static_cast<long double>(map[3]) <= 0.8L * static_cast<long double>(map[4]) * aos_;
      }
    }
  } catch (...) {
    close();
    throw;
  }
}

CudaStationaryController::~CudaStationaryController() { close(); }

void CudaStationaryController::attach_center_pairs(CudaKsResidentGridBinding& grid) const noexcept {
  const auto& token = center_pair_token_;
  if (!binding_->center_pairs || !token || grid.atoms < 2 || grid.device_id != device_ ||
      grid.quadrature_owner != quadrature_.owner || grid.points != quadrature_.points ||
      grid.weights != quadrature_.weights || grid.atomic_weights != quadrature_.atomic_weights ||
      grid.atom_offsets != quadrature_.atom_offsets ||
      grid.atomic_radii != quadrature_.atomic_radii ||
      grid.point_count != quadrature_.point_count || grid.atoms != centers_.size() / 3 ||
      grid.points_per_atom != points_per_atom_ ||
      grid.coincident_tolerance != coincident_tolerance_ ||
      grid.partition_iterations != binding_->model.partition_iterations ||
      grid.density != token.alpha || grid.nao != aos_ || grid.spins != token.spins ||
      grid.stream != token.stream || grid.owner != token.owner ||
      grid.solve_epoch != token.solve_epoch || grid.generation != token.generation)
    return;
  if (const auto* pairs = binding_->center_pairs(stationary_)) {
    grid.center_pairs = pairs;
    grid.center_pair_epoch = center_pair_epoch_;
  }
}

void CudaStationaryController::close() noexcept {
  // The stationary consumer borrows the grid stream and tile storage. It must
  // drain/die first on every ordinary and exceptional lifecycle path.
  if (stationary_) binding_->destroy(stationary_);
  stationary_ = nullptr;
  if (grid_) grid_cuda_destroy_v1(grid_);
  grid_ = nullptr;
  nonlocal_.reset();
  grid_provider_allowance_.reset();
  mixed_grid_provider_allowance_.reset();
}

generativeqc_status CudaStationaryController::gradient(
    const CudaKsResidentDensityBinding& density,
    const CudaKsResidentStationaryWeightsBinding& weights, const scf::PreparedFockPlan& fock,
    const std::function<bool()>& token_current, std::vector<double>& output, std::string& detail,
    bool allow_spatial_default, scf::DirectForcePrecisionRequest* precision,
    const scf::ResolvedFockBuild* range, const CudaKsResidentNonlocalFeaturesBinding* nonlocal,
    const scf::PreparedFockPlan* range_provider,
    const CudaKsResidentFittedProjectionBinding* fitted_projection,
    const CudaKsResidentOccupiedFactorBinding* occupied_factor, bool compact_range_df) {
  detail.clear();
  center_pair_token_ = {};
  scf::DfGradientResources erf_response;
  struct ReuseAttempt {
    NonlocalOwner* owner;
    bool complete{};
    ~ReuseAttempt() {
      if (owner && !complete) owner->reuse_ready = false;
    }
  } reuse_attempt{nonlocal_.get()};
  try {
    const auto provider = scf::prepared_cuda_fock_binding(fock);
    const bool fitted =
        fock.strategy().spec.coulomb.approximation == scf::FockApproximation::DensityFitted;
    const auto derivative = scf::prepared_cuda_direct_derivative_binding(fock);
    if (!stationary_ || !grid_ || !density || !weights || !provider || (!fitted && !derivative) ||
        !token_current || !token_current() || density.device_id != device_ ||
        weights.device_id != device_ || provider.device_id != device_ ||
        density.matrix_elements != aos_ * aos_ ||
        weights.matrix_elements != density.matrix_elements ||
        density.spins != binding_->spin_blocks || weights.spins != density.spins ||
        weights.owner != density.owner || weights.solve_epoch != density.solve_epoch ||
        weights.generation != density.generation)
      throw std::invalid_argument(
          "native stationary final density/weight token is stale or "
          "incompatible");
    const auto& spec = fock.strategy().spec;
    // An occupied projection is a one-shot borrow from this exact final state.
    // Shape alone cannot authenticate a previous geometry or SCF generation.
    if (fitted_projection &&
        (!*fitted_projection || !fitted || !spec.exchange.present || density.spins != 1 ||
         fitted_projection->device_id != device_ || fitted_projection->nbf != aos_ ||
         fitted_projection->stream != reinterpret_cast<void*>(provider.stream) ||
         fitted_projection->owner != density.owner ||
         fitted_projection->solve_epoch != density.solve_epoch ||
         fitted_projection->generation != density.generation))
      throw std::invalid_argument(
          "native stationary fitted projection has a stale final-state lease");
    // C belongs to the KS arena, independently of the primary provider's
    // one-shot U. Validate its complete final token before any response work.
    if (occupied_factor &&
        (!*occupied_factor || !fitted || density.spins != 1 ||
         occupied_factor->device_id != device_ || occupied_factor->nbf != aos_ ||
         occupied_factor->stream != density.stream || occupied_factor->owner != density.owner ||
         occupied_factor->solve_epoch != density.solve_epoch ||
         occupied_factor->generation != density.generation))
      throw std::invalid_argument(
          "native stationary occupied factor has a stale final-state lease");
    const bool composite = binding_->model.range_omega != 0;
    const auto expected_exchange =
        (density.spins == 1 ? -0.5 : -1.0) *
        (composite ? binding_->model.short_range_exchange : binding_->full_range_exchange);
    const auto full_range = [fitted](const scf::FockTermSpec& term) {
      return !term.present || (term.op == scf::FockOperator::FullRange && term.omega == 0.0 &&
                               term.approximation == (fitted ? scf::FockApproximation::DensityFitted
                                                             : scf::FockApproximation::Exact));
    };
    if (fock.strategy().backend != scf::FockBackend::Cuda || !spec.coulomb.present ||
        spec.coulomb.coefficient != 1.0 || !full_range(spec.coulomb) ||
        !full_range(spec.exchange) || spec.exchange.present != (expected_exchange != 0.0) ||
        (spec.exchange.present && spec.exchange.coefficient != expected_exchange) ||
        (spec.spin == scf::FockSpin::Restricted ? 1U : 2U) != density.spins)
      throw std::invalid_argument("native stationary profile disagrees with prepared Fock model");
    if (binding_->model.nonlocal_b != 0 &&
        (!nonlocal_ || !nonlocal || !*nonlocal || nonlocal->device_id != device_ ||
         nonlocal->owner != density.owner || nonlocal->solve_epoch != density.solve_epoch ||
         nonlocal->generation != density.generation ||
         nonlocal->point_count != nonlocal_->quadrature.point_count))
      throw std::invalid_argument("native nonlocal final-state lease mismatch");
    if (composite &&
        (!range || range->spec.exchange.omega != binding_->model.range_omega ||
         range->spec.exchange.coefficient !=
             (density.spins == 1 ? -0.5 : -1.0) *
                 (binding_->model.long_range_exchange - binding_->model.short_range_exchange)))
      throw std::invalid_argument("native composite final-state/model lease mismatch");
    runtime::CudaDeviceScope device_scope(device_, stationary_cuda_check);
    runtime::cuda_trace::TraceOperation trace("stationary_force",
                                              reinterpret_cast<cudaStream_t>(density.stream),
                                              {1, aos_, 0, true, true});
    const auto previous_grid_work = resources_.grid_work;
    resources_.nonlocal_pair_work = {};
    std::array<char, 512> error{};
    require_stationary_call(
        binding_->reset_geometry(stationary_, centers_.data(), coincident_tolerance_, error.data(),
                                 error.size()),
        error);
    require_stationary_call(binding_->nuclear(stationary_, charges_.data(), charges_.size(),
                                              error.data(), error.size()),
                            error);
    require_grid_call(
        grid_cuda_density_device_v1(grid_, density.alpha, density.beta, density.matrix_elements,
                                    density.spins, density.stream, error.data(), error.size()),
        error);
    if (nonlocal_) {
      const auto& nlc = *nonlocal_;
      require_stationary_call(
          binding_->grid_topology(stationary_, nlc.xc_offsets.data(),
                                  nlc.xc_radii.empty() ? nullptr : nlc.xc_radii.data(),
                                  centers_.size() / 3, error.data(), error.size()),
          error);
    }
    const bool mixed_geometry = precision && precision->mixed_geometry;
    bool mixed_grid = precision && precision->mixed_grid;
    const auto geometry = mixed_geometry ? binding_->geometry_fp32 : binding_->geometry;
    if (!geometry) throw std::invalid_argument("no typed FP32 stationary geometry binding");
    if (precision) precision->geometry_points = 0;
    if (precision) precision->grid_points = 0;
    if (mixed_grid && !mixed_grid_bytes_) {
      try {
        mixed_grid_provider_allowance_.emplace(device_, CudaGridStorage::provider_allowance);
        require_grid_call(grid_cuda_prepare_fp32_v1(grid_, mixed_grid_budget_, &mixed_grid_bytes_,
                                                    error.data(), error.size()),
                          error);
        resources_.device_upper_bytes += mixed_grid_bytes_;
        resources_.grid_numeric_bytes += mixed_grid_bytes_ - CudaGridStorage::provider_allowance;
        resources_.grid_provider_allowance_bytes += CudaGridStorage::provider_allowance;
      } catch (const std::bad_alloc&) {
        // Optional resident float panels may not displace the admitted strict
        // owner. Zero grid_points records the fallback; no clipping or CPU work.
        mixed_grid_provider_allowance_.reset();
        mixed_grid = false;
      }
    }
    const auto* shared_grid_selector = std::getenv("GENERATIVEQC_STATIONARY_SHARED_GRID");
    const bool shared_nonlocal_grid = nonlocal_ && nonlocal_->shared_grid && !mixed_grid &&
                                      !mixed_geometry &&
                                      (!shared_grid_selector || !*shared_grid_selector ||
                                       std::string_view(shared_grid_selector) == "1");
    const auto prepare_nonlocal_seeds = [&](cudaStream_t stream) {
      auto& pair = *nonlocal_;
      const auto& quadrature = pair.quadrature;
      const auto points = quadrature.point_count;
      // Order the borrowed final feature lease against the grid producer;
      // neither dense D/W nor full-grid feature arrays cross to the host.
      runtime::OwnedCudaEvent ready(device_, cudaEventDisableTiming, stationary_cuda_check);
      ready.record(reinterpret_cast<cudaStream_t>(nonlocal->stream));
      stationary_cuda_check(cudaStreamWaitEvent(stream, ready.get(), 0));
      stationary_cuda_check(cudaMemsetAsync(pair.errors.get(), 0, 3 * sizeof(int), stream));
      auto* effective = pair.effective.get();
      auto* seeds = pair.seeds.get();
      nlc::enqueue_vv10_molecular_domain_cuda(
          stream, points, generated::kMolecularVv10DensityThreshold,
          generated::kMolecularVv10WeightThreshold, quadrature.weights, nonlocal->density,
          nonlocal->gradient, effective, effective + points, effective + 2 * points,
          pair.errors.get() + 1);
      const auto& model = binding_->model;
      const nlc::Vv10Parameters parameters{model.nonlocal_variant, model.nonlocal_b,
                                           model.nonlocal_c, model.nonlocal_coefficient};
      const auto* selected = std::getenv("GENERATIVEQC_VV10_PAIR_SCHEDULE");
      const std::string schedule = selected ? selected : "";
      const bool reuse_admitted =
          parameters.variant == nlc::Vv10Variant::vv10 && nonlocal_reuse_selected(points) &&
          points <= (std::uint64_t{1} << 32) && model.nonlocal_coefficient <= 0x1p32;
      const int* mismatch = nullptr;
      pair.comparison_issued = false;
      if (reuse_admitted && pair.reuse_ready && schedule == pair.reuse_schedule) {
        // Force assembly consumes only the six seed rows. Borrow its otherwise
        // unused scalar energy slot as the predicate; scalar pair energy goes
        // into dead energy-term scratch, as in the standalone force owner.
        auto* flag = reinterpret_cast<int*>(seeds + 6 * points);
        nlc::enqueue_vv10_force_key_compare_cuda(
            stream, points, parameters, effective, effective + points, effective + 2 * points,
            pair.workspace.get(), pair.errors.get() + 1, pair.errors.get() + 2, flag);
        mismatch = flag;
        pair.comparison_issued = true;
      }
      pair.reuse_ready = false;
      nlc::enqueue_vv10_cuda_device(
          pair.layout, parameters, device_, stream, quadrature.points, effective,
          effective + points, effective + 2 * points, pair.workspace.get(),
          pair.layout.workspace_bytes, pair.workspace.get() + 6 * points, seeds, seeds + points,
          effective + 2 * points, seeds + 5 * points, pair.errors.get() + 2, mismatch);
      nlc::enqueue_vv10_pack_force_seeds_cuda(stream, points, effective, effective + 2 * points,
                                              seeds, pair.errors.get(), pair.errors.get() + 1,
                                              pair.errors.get() + 2, mismatch);
      if (reuse_admitted) {
        // Reduction and packing have retired the per-point energy/index
        // scratch. Preserve the exact key there only
        // after the force seeds and error-aware validity have been produced.
        nlc::enqueue_vv10_store_force_key_cuda(stream, points, effective + points,
                                               pair.workspace.get(), pair.errors.get(),
                                               pair.errors.get() + 1, pair.errors.get() + 2);
        pair.reuse_schedule = schedule;
        pair.reuse_ready = true;
      }
    };
    for (std::size_t offset = 0; offset < quadrature_.point_count; offset += tile_points_) {
      const auto points = std::min(tile_points_, quadrature_.point_count - offset);
      if (mixed_grid) {
        require_grid_call(
            grid_cuda_run_fp32_device_deferred_v1(grid_, quadrature_.points + 3 * offset, points,
                                                  aos_, error.data(), error.size()),
            error);
        precision->grid_points += points;
      } else if (indexed_grid_)
        require_grid_call(grid_cuda_run_ao_map_device_deferred_v1(
                              grid_, quadrature_.points + 3 * offset, points, offset,
                              binding_->plan_identity, error.data(), error.size()),
                          error);
      else
        require_grid_call(grid_cuda_run_selected_device_deferred_v1(
                              grid_, quadrature_.points + 3 * offset, points, 1, nullptr, aos_,
                              nullptr, nullptr, error.data(), error.size()),
                          error);
      GridTaskView view;
      require_grid_call(grid_cuda_view_v1(grid_, &view, error.data(), error.size()), error);
      const double* work = nullptr;
      std::uint64_t flags = 0;
      require_grid_call(grid_cuda_density_jets_v2(grid_, view.generation, binding_->density_jets,
                                                  &work, &flags, error.data(), error.size()),
                        error);
      // Fresh grid owners have no valid view before the first evaluation. The
      // seeds borrow final SCF features, not this panel, and stay on its stream.
      if (shared_nonlocal_grid && !offset) prepare_nonlocal_seeds(view.stream);
      require_stationary_call(
          geometry(stationary_, &view, work, offset, points_per_atom_, quadrature_.weights + offset,
                   quadrature_.atomic_weights + offset, view.generation, flags, error.data(),
                   error.size()),
          error);
      if (mixed_geometry) precision->geometry_points += points;
      if (shared_nonlocal_grid) {
        const auto& pair = *nonlocal_;
        const auto& quadrature = pair.quadrature;
        // Both consumers finish on the grid stream before the next generation
        // overwrites its AO/density jets. Weights remain model-specific.
        require_stationary_call(
            binding_->nonlocal_geometry(stationary_, &view, work, offset, pair.points_per_atom,
                                        quadrature.weights + offset,
                                        quadrature.atomic_weights + offset, pair.seeds.get(),
                                        quadrature.point_count, offset, error.data(), error.size()),
            error);
      }
    }
    if (nonlocal_ && !shared_nonlocal_grid) {
      auto& pair = *nonlocal_;
      const auto& quadrature = pair.quadrature;
      const auto points = quadrature.point_count;
      GridTaskView view;
      require_grid_call(grid_cuda_view_v1(grid_, &view, error.data(), error.size()), error);
      prepare_nonlocal_seeds(view.stream);
      // The same bounded AO/grid owner can serve a distinct nonlocal grid.
      // Changing atom-prefix/radius topology first drains prior geometry work.
      require_stationary_call(
          binding_->grid_topology(stationary_, pair.offsets.data(),
                                  pair.radii.empty() ? nullptr : pair.radii.data(),
                                  centers_.size() / 3, error.data(), error.size()),
          error);
      for (std::size_t offset = 0; offset < points; offset += tile_points_) {
        const auto count = std::min(tile_points_, points - offset);
        // The sampled derivative map is bound to an exact quadrature span.
        // Shared XC/NLC grids can reuse it; a distinct NLC grid stays dense.
        if (indexed_grid_ && quadrature.points == quadrature_.points &&
            quadrature.point_count == quadrature_.point_count)
          require_grid_call(grid_cuda_run_ao_map_device_deferred_v1(
                                grid_, quadrature.points + 3 * offset, count, offset,
                                binding_->plan_identity, error.data(), error.size()),
                            error);
        else
          require_grid_call(grid_cuda_run_selected_device_deferred_v1(
                                grid_, quadrature.points + 3 * offset, count, 1, nullptr, aos_,
                                nullptr, nullptr, error.data(), error.size()),
                            error);
        require_grid_call(grid_cuda_view_v1(grid_, &view, error.data(), error.size()), error);
        const double* work = nullptr;
        std::uint64_t flags = 0;
        require_grid_call(grid_cuda_density_jets_v2(grid_, view.generation, binding_->density_jets,
                                                    &work, &flags, error.data(), error.size()),
                          error);
        require_stationary_call(binding_->nonlocal_geometry(
                                    stationary_, &view, work, offset, pair.points_per_atom,
                                    quadrature.weights + offset, quadrature.atomic_weights + offset,
                                    pair.seeds.get(), points, offset, error.data(), error.size()),
                                error);
      }
    }
    const scf::CudaDerivativeSourceConsumer consume = [&](const auto& view) {
      require_stationary_call(
          binding_->consume_integrals(stationary_, &view, error.data(), error.size()), error);
    };
    // Subtract any resident exact AO active-set map from the one-electron/ECP
    // force arena budget because the map stays resident in grid_ during that
    // call.
    const std::size_t one_electron_device_budget =
        maximum_device_bytes_ > ao_map_device_bytes_ ? maximum_device_bytes_ - ao_map_device_bytes_
                                                     : std::size_t{0};
    generativeqc_status status;
    if (fitted) {
      std::vector<double> unused_hcore, unused_pulay;
      // These temporary device sources borrow the persistent Fock stream and
      // retain its existing one-electron mapping policy. Hardcoding serial AO
      // pairs would regress the previous DF consumer's attraction-center work.
      // The terminal consumer owns copied slots after the bridge drains.
      status = scf::execute_cuda_stationary_one_electron_pair(
          device_, system_, {}, {}, scf::cuda_policy::one_electron_derivative_mapping_requested(),
          one_electron_device_budget, unused_hcore, unused_pulay, detail, nullptr, weights.density,
          weights.weighted_density, consume, reinterpret_cast<void*>(provider.stream));
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      scf::CudaDfBorrowedFittedProjection projection;
      if (fitted_projection)
        projection = {fitted_projection->device_id,  fitted_projection->occupied_coefficients,
                      fitted_projection->projection, fitted_projection->nbf,
                      fitted_projection->naux,       fitted_projection->rank,
                      fitted_projection->stream};
      status = fock.consume_fitted_energy_derivatives(
          device_, reinterpret_cast<void*>(provider.stream), density.alpha, density.beta,
          weights.density, consume, detail, false, fitted_projection ? &projection : nullptr,
          !composite);
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      if (composite) {
        if (!range_provider)
          throw std::invalid_argument(
              "mixed range force lacks its independent derivative provider");
        const auto range_binding = scf::prepared_cuda_fock_binding(*range_provider);
        if (!range_binding) throw std::invalid_argument("range provider has no resident binding");
        // The resident D/W owner and both radial providers may use different
        // ordinary streams. Order the read without a host matrix export.
        runtime::OwnedCudaEvent ready(device_, cudaEventDisableTiming, stationary_cuda_check);
        ready.record(provider.stream);
        stationary_cuda_check(cudaStreamWaitEvent(range_binding.stream, ready.get(), 0));
        scf::CudaDfBorrowedOccupiedFactor factor;
        if (occupied_factor)
          factor = {occupied_factor->device_id, occupied_factor->coefficients, occupied_factor->nbf,
                    occupied_factor->rank, occupied_factor->stream};
        status = range_provider->strategy().spec.exchange.approximation ==
                         scf::FockApproximation::DensityFitted
                     ? range_provider->consume_fitted_energy_derivatives(
                           device_, reinterpret_cast<void*>(range_binding.stream), density.alpha,
                           density.beta, weights.density, consume, detail, true, nullptr, false,
                           occupied_factor ? &factor : nullptr, compact_range_df, &erf_response)
                     : scf::consume_prepared_cuda_direct_long_range_derivatives_device(
                           *range_provider, density.alpha, density.beta, density.matrix_elements,
                           consume, detail);
      }
    } else {
      if (system_.ecp_terms.empty()) {
        status = scf::consume_prepared_cuda_stationary_one_electron_pair(
            fock.cuda_direct_source(), weights.density, weights.weighted_density,
            weights.matrix_elements, consume, detail);
      } else {
        std::vector<double> unused_hcore, unused_pulay;
        status = scf::execute_cuda_stationary_one_electron_pair(
            device_, system_, {}, {}, scf::cuda_policy::one_electron_derivative_mapping_requested(),
            one_electron_device_budget, unused_hcore, unused_pulay, detail, nullptr,
            weights.density, weights.weighted_density, consume,
            reinterpret_cast<void*>(provider.stream));
      }
      if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
      status = composite ? scf::consume_prepared_cuda_direct_rsh_energy_derivatives_device(
                               fock, *range, density.alpha, density.beta, density.matrix_elements,
                               consume, detail, allow_spatial_default)
                         : scf::consume_prepared_cuda_direct_shell_full_range_derivatives_device(
                               fock, density.alpha, density.beta, density.matrix_elements, consume,
                               detail,
                               fock.strategy().spec.spin != scf::FockSpin::Restricted ||
                                   !fock.strategy().spec.exchange.present ||
                                   binding_->full_range_exchange == 0.0,
                               allow_spatial_default, precision);
    }
    if (status != GENERATIVEQC_STATUS_SUCCESS) return status;
    std::vector<double> candidate(centers_.size());
    require_stationary_call(
        binding_->finish_gradient(stationary_, quadrature_.point_count, candidate.data(),
                                  candidate.size(), error.data(), error.size()),
        error);
    require_stationary_call(binding_->metrics(stationary_, resources_.stationary_work.data(),
                                              resources_.stationary_work.size()),
                            error);
    if (binding_->point_metrics)
      require_stationary_call(binding_->point_metrics(stationary_, resources_.point_work.data(),
                                                      resources_.point_work.size()),
                              error);
    require_grid_call(
        grid_cuda_work_metrics_v1(grid_, &resources_.grid_work, error.data(), error.size()), error);
    if (!token_current()) throw std::invalid_argument("native stationary terminal token changed");
    if (nonlocal_) {
      // finish_gradient has already drained this consumer's grid stream. Read
      // only the predicate that actually selected pair execution. No additional
      // device allocation or capacity tier is needed, including at the minimum.
      resources_.nonlocal_pair_work = {0, 0, 1};
      if (nonlocal_->comparison_issued) {
        int mismatch{};
        stationary_cuda_check(
            cudaMemcpy(&mismatch, nonlocal_->seeds.get() + 6 * nonlocal_->quadrature.point_count,
                       sizeof(mismatch), cudaMemcpyDeviceToHost));
        const auto hit = std::uint64_t{mismatch == 0};
        resources_.nonlocal_pair_work = {1, hit, 1 - hit};
      }
      runtime::cuda_trace::trace_counter("nonlocal_pair_key_comparisons",
                                         resources_.nonlocal_pair_work[0]);
      runtime::cuda_trace::trace_counter("nonlocal_pair_cache_hits",
                                         resources_.nonlocal_pair_work[1]);
      runtime::cuda_trace::trace_counter("nonlocal_pair_sweeps", resources_.nonlocal_pair_work[2]);
    }
    // Existing host counters describe work actually submitted, including map
    // discovery on the first call. Report per-call differences without another
    // device readback. Tracing is opt-in and its timings are diagnostic only.
    const auto& work = resources_.grid_work;
    runtime::cuda_trace::trace_counter(
        "grid_evaluation_points", work.evaluation_points - previous_grid_work.evaluation_points);
    runtime::cuda_trace::trace_counter("grid_ao_jet_values",
                                       work.ao_jet_values - previous_grid_work.ao_jet_values);
    runtime::cuda_trace::trace_counter(
        "grid_projection_fma_pairs",
        work.projection_fma_pairs - previous_grid_work.projection_fma_pairs);
    runtime::cuda_trace::trace_counter("grid_evaluation_tiles",
                                       work.evaluation_tiles - previous_grid_work.evaluation_tiles);
    runtime::cuda_trace::trace_counter("grid_active_point_ao",
                                       work.active_point_ao - previous_grid_work.active_point_ao);
    runtime::cuda_trace::trace_counter("grid_dense_point_ao",
                                       work.dense_point_ao - previous_grid_work.dense_point_ao);
    runtime::cuda_trace::trace_counter(
        "grid_discovery_ao_jet_values",
        work.discovery_ao_jet_values - previous_grid_work.discovery_ao_jet_values);
    runtime::cuda_trace::trace_counter("grid_discovery_passes",
                                       work.discovery_passes - previous_grid_work.discovery_passes);
    // An admitted FP64 map is not consumed by the separate FP32 grid route.
    runtime::cuda_trace::trace_counter("indexed_grid", indexed_grid_ && !mixed_grid ? 1 : 0);
    runtime::cuda_trace::trace_counter("cached_geometry", resources_.cached_geometry ? 1 : 0);
    runtime::cuda_trace::trace_counter("grid_tile_points", tile_points_);
    runtime::cuda_trace::trace_counter("shared_nonlocal_grid", shared_nonlocal_grid ? 1 : 0);
    resources_.force_tile_points = tile_points_;
    resources_.erf_spectral_panel = erf_response.spectral_panel;
    resources_.erf_capacity_spectral_panel = erf_response.capacity_spectral_panel;
    output.swap(candidate);
    // The force owner and its grid use private streams. Successful terminal
    // completion fences their writes before publication on the KS lease.
    if (!mixed_grid && resources_.cached_geometry) {
      center_pair_token_ = density;
      center_pair_epoch_ = next_center_pair_epoch.fetch_add(1, std::memory_order_relaxed);
    }
    reuse_attempt.complete = true;
    return GENERATIVEQC_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    detail = "native stationary controller exceeds its admitted resource capacity";
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const std::invalid_argument& failure) {
    detail = failure.what();
    return GENERATIVEQC_STATUS_INVALID_ARGUMENT;
  } catch (const Error& failure) {
    detail = failure.what();
    return failure.status();
  } catch (const std::exception& failure) {
    detail = failure.what();
    return GENERATIVEQC_STATUS_NUMERICAL_FAILURE;
  }
}
}  // namespace generativeqc::dft
