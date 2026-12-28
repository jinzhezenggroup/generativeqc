#include "methods/gfn2_runtime_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "data/parameters/gfn2.hpp"
#include "runtime/gfn2_cpu_execution.hpp"
#include "runtime/gfn2_periodic_cpu_execution.hpp"
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
#include "runtime/gfn2_cuda_execution.hpp"
#include "runtime/gfn2_periodic_cuda_execution.hpp"
#endif

namespace generativeqc::methods::detail {
namespace {

template <typename T>
generativeqc_xtb_const_buffer_t input_buffer(std::span<const T> values) {
  return {values.empty() ? nullptr : values.data(), values.size_bytes(),
          GENERATIVEQC_XTB_MEMORY_HOST, 0u};
}

template <typename T>
generativeqc_xtb_buffer_t output_buffer(std::vector<T>& values) {
  return {values.empty() ? nullptr : values.data(), values.size() * sizeof(T),
          GENERATIVEQC_XTB_MEMORY_HOST, 0u};
}

Gfn2RuntimeStatus map_status(generativeqc_xtb_status_t status) noexcept {
  switch (status) {
    case GENERATIVEQC_XTB_STATUS_SUCCESS:
      return Gfn2RuntimeStatus::kSuccess;
    case GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT:
      return Gfn2RuntimeStatus::kInvalidArgument;
    case GENERATIVEQC_XTB_STATUS_BACKEND_UNAVAILABLE:
      return Gfn2RuntimeStatus::kBackendUnavailable;
    case GENERATIVEQC_XTB_STATUS_NOT_SUPPORTED:
      return Gfn2RuntimeStatus::kNotSupported;
    case GENERATIVEQC_XTB_STATUS_NOT_IMPLEMENTED:
      return Gfn2RuntimeStatus::kNotImplemented;
    case GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED:
      return Gfn2RuntimeStatus::kAllocationFailed;
    case GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED:
      return Gfn2RuntimeStatus::kNotConverged;
    case GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED:
      return Gfn2RuntimeStatus::kEigensolverFailed;
    default:
      return Gfn2RuntimeStatus::kInternalError;
  }
}

Gfn2SccStateDisposition map_disposition(
    generativeqc::xtb::detail::Gfn2SccDisposition disposition) noexcept {
  return static_cast<Gfn2SccStateDisposition>(static_cast<std::uint32_t>(disposition));
}

Gfn2PeriodicEnergyDiagnostic map_periodic_diagnostics(
    const generativeqc::xtb::detail::Gfn2PeriodicEnergyDiagnostics& src) noexcept {
  return {src.available,       src.total_energy,     src.core_energy,    src.es2_energy,
          src.es3_energy,      src.aes2_energy,      src.spin_energy,    src.d4_two_body_energy,
          src.d4_atm_energy,   src.repulsion_energy, src.entropy_energy, src.internal_energy,
          src.ewald_alpha_es2, src.ewald_alpha_aes2};
}

double gfn2_radial_to_generativeqc(unsigned angular_momentum) {
  double odd_double_factorial = 1.0;
  for (unsigned factor = 1; factor < 2u * angular_momentum; factor += 2u)
    odd_double_factorial *= static_cast<double>(factor);
  return std::sqrt(odd_double_factorial);
}

bool convert_cpu_orbitals(const Gfn2RuntimeRequest& request,
                          const generativeqc::xtb::detail::Gfn2CpuOrbitalSnapshot& snapshot,
                          Gfn2RuntimeOrbitals& result, std::string& error) {
  if (snapshot.orbital_count <= 0 || static_cast<std::uint64_t>(snapshot.orbital_count) >
                                         std::numeric_limits<std::size_t>::max()) {
    error = "GFN2 orbital snapshot has an invalid AO extent";
    return false;
  }
  const std::size_t n = static_cast<std::size_t>(snapshot.orbital_count);
  const std::size_t shell_count = snapshot.angular_momenta.size();
  if (n > std::numeric_limits<std::size_t>::max() / n || snapshot.overlap.size() != n * n ||
      snapshot.coefficients.size() != n * n || snapshot.occupations.size() != 2u * n ||
      snapshot.shell_orbital_offsets.size() != shell_count + 1u ||
      snapshot.shell_primitive_offsets.size() != shell_count + 1u ||
      snapshot.shell_to_atom.size() != shell_count) {
    error = "GFN2 orbital snapshot has inconsistent basis dimensions";
    return false;
  }

  const double rounded_electrons = std::round(snapshot.electron_count);
  if (!std::isfinite(snapshot.electron_count) || !std::isfinite(snapshot.alpha_electron_count) ||
      !std::isfinite(snapshot.beta_electron_count) || snapshot.electron_count < 0.0 ||
      snapshot.alpha_electron_count < 0.0 || snapshot.beta_electron_count < 0.0 ||
      std::abs(snapshot.alpha_electron_count + snapshot.beta_electron_count -
               snapshot.electron_count) > 1.0e-8 ||
      std::abs(rounded_electrons - snapshot.electron_count) > 1.0e-8 ||
      rounded_electrons > static_cast<double>(std::numeric_limits<int>::max())) {
    error = "GFN2 orbital source has inconsistent valence electron metadata";
    return false;
  }

  Gfn2RuntimeOrbitals converted;
  converted.electron_count = snapshot.electron_count;
  converted.alpha_electron_count = snapshot.alpha_electron_count;
  converted.beta_electron_count = snapshot.beta_electron_count;
  auto& source = converted.source_system;
  source.charge = request.charge;
  source.multiplicity = request.multiplicity;
  source.electron_count = static_cast<int>(rounded_electrons);
  source.basis_representation = core::kSphericalBasis;
  source.atoms.reserve(request.atomic_numbers.size());
  for (std::size_t atom = 0; atom < request.atomic_numbers.size(); ++atom) {
    const auto atomic_number = request.atomic_numbers[atom];
    if (atomic_number <= 0) {
      error = "GFN2 orbital source has an invalid nuclear charge";
      return false;
    }
    source.atoms.push_back({atomic_number,
                            {request.positions[3u * atom], request.positions[3u * atom + 1u],
                             request.positions[3u * atom + 2u]}});
  }

  source.shells.reserve(shell_count);
  std::vector<std::size_t> new_to_old(n, n);
  for (std::size_t shell_index = 0; shell_index < shell_count; ++shell_index) {
    const auto atom64 = snapshot.shell_to_atom[shell_index];
    const auto orbital_begin64 = snapshot.shell_orbital_offsets[shell_index];
    const auto orbital_end64 = snapshot.shell_orbital_offsets[shell_index + 1u];
    const auto primitive_begin64 = snapshot.shell_primitive_offsets[shell_index];
    const auto primitive_end64 = snapshot.shell_primitive_offsets[shell_index + 1u];
    const unsigned angular = snapshot.angular_momenta[shell_index];
    if (angular > 2u || atom64 < 0 || static_cast<std::uint64_t>(atom64) >= source.atoms.size() ||
        orbital_begin64 < 0 || orbital_end64 < orbital_begin64 || primitive_begin64 < 0 ||
        primitive_end64 <= primitive_begin64 || static_cast<std::uint64_t>(orbital_end64) > n ||
        static_cast<std::uint64_t>(primitive_end64) > snapshot.primitive_exponents.size() ||
        snapshot.primitive_exponents.size() != snapshot.primitive_coefficients.size() ||
        orbital_end64 - orbital_begin64 != static_cast<std::int64_t>(2u * angular + 1u)) {
      error = "GFN2 orbital source shell metadata is inconsistent";
      return false;
    }

    core::Shell shell;
    shell.atom_index = static_cast<std::uint32_t>(atom64);
    shell.angular_momentum = angular;
    const double radial_scale = gfn2_radial_to_generativeqc(angular);
    for (std::int64_t primitive = primitive_begin64; primitive < primitive_end64; ++primitive) {
      const std::size_t p = static_cast<std::size_t>(primitive);
      shell.primitives.push_back(
          {snapshot.primitive_exponents[p], snapshot.primitive_coefficients[p] * radial_scale});
    }
    source.shells.push_back(std::move(shell));

    const std::size_t begin = static_cast<std::size_t>(orbital_begin64);
    if (angular == 1u) {
      // Native GFN2 spherical p order is (y,z,x); GenerativeQC's public p order is
      // Cartesian (x,y,z). d uses the same m=-2..2 order on both sides.
      new_to_old[begin] = begin + 2u;
      new_to_old[begin + 1u] = begin;
      new_to_old[begin + 2u] = begin + 1u;
    } else {
      for (std::size_t ao = begin; ao < static_cast<std::size_t>(orbital_end64); ++ao)
        new_to_old[ao] = ao;
    }
  }
  if (std::any_of(new_to_old.begin(), new_to_old.end(),
                  [n](std::size_t value) { return value >= n; })) {
    error = "GFN2 orbital source AO permutation is incomplete";
    return false;
  }

  converted.overlap.resize(n * n);
  converted.coefficients.resize(n * n);
  converted.occupations = snapshot.occupations;
  for (std::size_t row = 0; row < n; ++row) {
    const std::size_t old_row = new_to_old[row];
    for (std::size_t column = 0; column < n; ++column) {
      converted.overlap[row * n + column] = snapshot.overlap[old_row * n + new_to_old[column]];
      converted.coefficients[row * n + column] = snapshot.coefficients[old_row * n + column];
    }
  }

  result = std::move(converted);
  error.clear();
  return true;
}

}  // namespace

struct Gfn2RuntimeBridge::Impl {
  Impl(Gfn2RuntimeBackend requested_backend, int device_id) : backend(requested_backend) {
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
    if (backend == Gfn2RuntimeBackend::kCuda) {
      cuda_cache =
          std::make_unique<generativeqc::xtb::detail::Gfn2CudaExecutionCache>(device_id, nullptr);
      periodic_cuda_cache =
          std::make_unique<generativeqc::xtb::detail::Gfn2PeriodicCudaExecutionCache>(device_id);
    }
#else
    (void)device_id;
#endif
  }

  std::mutex execution_mutex;
  Gfn2RuntimeBackend backend;
  std::size_t padded_point_charge_cap = 0u;
  std::vector<std::size_t> batch_padded_pc_caps;
  generativeqc::xtb::detail::Gfn2CpuExecutionCache cpu_cache;
  generativeqc::xtb::detail::Gfn2PeriodicCpuExecutionCache periodic_cpu_cache;
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
  std::unique_ptr<generativeqc::xtb::detail::Gfn2CudaExecutionCache> cuda_cache;
  std::unique_ptr<generativeqc::xtb::detail::Gfn2PeriodicCudaExecutionCache> periodic_cuda_cache;
#endif
};

Gfn2RuntimeBridge::Gfn2RuntimeBridge(Gfn2RuntimeBackend backend, int device_id)
    : impl_(std::make_unique<Impl>(backend, device_id)) {}

Gfn2RuntimeBridge::~Gfn2RuntimeBridge() = default;
Gfn2RuntimeBridge::Gfn2RuntimeBridge(Gfn2RuntimeBridge&&) noexcept = default;
Gfn2RuntimeBridge& Gfn2RuntimeBridge::operator=(Gfn2RuntimeBridge&&) noexcept = default;

Gfn2RuntimeResult Gfn2RuntimeBridge::execute(const Gfn2RuntimeRequest& request) {
  Gfn2RuntimeResult result;
  if (request.atomic_numbers.empty() ||
      request.positions.size() != 3u * request.atomic_numbers.size()) {
    result.status = Gfn2RuntimeStatus::kInvalidArgument;
    result.detail = "GFN2 runtime request has inconsistent atom/position extents";
    return result;
  }
  if (request.multiplicity == 0u) {
    result.status = Gfn2RuntimeStatus::kInvalidArgument;
    result.detail = "GFN2 runtime multiplicity must be positive";
    return result;
  }
  if (request.compute_orbitals && impl_->backend != Gfn2RuntimeBackend::kCpu) {
    result.status = Gfn2RuntimeStatus::kNotSupported;
    result.detail = "GFN2 orbital export is currently qualified only for the CPU runtime";
    return result;
  }

  if (request.periodic.enabled) {
    bool use_periodic_cuda = false;
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
    use_periodic_cuda = impl_->backend == Gfn2RuntimeBackend::kCuda && impl_->periodic_cuda_cache;
#endif
    if (impl_->backend != Gfn2RuntimeBackend::kCpu && !use_periodic_cuda) {
      result.status = Gfn2RuntimeStatus::kNotImplemented;
      result.detail = "periodic GFN2-xTB requires CPU or CUDA runtime support";
      return result;
    }
    if (request.compute_orbitals) {
      result.status = Gfn2RuntimeStatus::kNotImplemented;
      result.detail = "periodic GFN2-xTB orbital export is not yet admitted";
      return result;
    }

    generativeqc::xtb::detail::Gfn2PeriodicBatchRequest periodic_request;
    periodic_request.compute_forces = request.compute_forces;
    periodic_request.compute_stress = request.compute_stress;
    periodic_request.compute_atomic_charges = request.compute_atomic_charges;
    periodic_request.allow_warm_fallback = request.allow_warm_fallback;
    periodic_request.maximum_iterations = request.maximum_iterations;
    periodic_request.mixer_history = request.mixer_history;
    periodic_request.mixer_damping = 0.4;
    periodic_request.charge_tolerance = request.charge_tolerance;
    periodic_request.energy_tolerance = request.energy_tolerance;
    periodic_request.electronic_temperature = GENERATIVEQC_XTB_DEFAULT_ELECTRONIC_TEMPERATURE;

    generativeqc::xtb::detail::Gfn2PeriodicSystemRequest sys;
    sys.atomic_numbers.assign(request.atomic_numbers.begin(), request.atomic_numbers.end());
    sys.positions.assign(request.positions.begin(), request.positions.end());
    sys.lattice = request.periodic.lattice;
    sys.pbc = request.periodic.pbc;
    sys.charge = request.charge;
    sys.unpaired_electrons = static_cast<std::int32_t>(request.multiplicity - 1u);
    sys.active = true;
    sys.warm_start = request.scc_start_mode == Gfn2SccStartMode::kWarm;
    sys.update_warm_state = request.update_warm_state;
    periodic_request.systems.push_back(std::move(sys));

    std::lock_guard<std::mutex> execution_lock(impl_->execution_mutex);
    std::vector<generativeqc::xtb::detail::Gfn2PeriodicSystemResult> periodic_results;
    std::string execution_error;
    generativeqc_xtb_status_t execution_status = GENERATIVEQC_XTB_STATUS_NOT_IMPLEMENTED;
    if (impl_->backend == Gfn2RuntimeBackend::kCpu) {
      execution_status = generativeqc::xtb::detail::execute_periodic_gfn2_cpu(
          impl_->periodic_cpu_cache, periodic_request, periodic_results, execution_error);
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
    } else if (use_periodic_cuda) {
      execution_status = generativeqc::xtb::detail::execute_periodic_gfn2_cuda(
          *impl_->periodic_cuda_cache, periodic_request, periodic_results, execution_error);
#endif
    }
    if (execution_status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      result.status = map_status(execution_status);
      result.detail = std::move(execution_error);
      return result;
    }
    const auto& sys_res = periodic_results[0];
    result.workspace_reused = sys_res.workspace_reused;
    result.warm_scc_state_used = sys_res.warm_scc_state_used;
    result.warm_scc_fallback = sys_res.warm_scc_fallback;
    result.scc_state_disposition = map_disposition(sys_res.scc_disposition);
    result.iterations = sys_res.iterations < 0 ? 0u : static_cast<unsigned>(sys_res.iterations);
    if (sys_res.status == GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED) {
      result.status = Gfn2RuntimeStatus::kEigensolverFailed;
      result.detail = sys_res.detail.empty() ? "generalized eigensolver failed" : sys_res.detail;
      return result;
    }
    if (sys_res.status != GENERATIVEQC_XTB_STATUS_SUCCESS &&
        sys_res.status != GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED) {
      result.status = map_status(sys_res.status);
      result.detail = sys_res.detail.empty() ? "periodic GFN2 execution failed" : sys_res.detail;
      return result;
    }
    result.status = Gfn2RuntimeStatus::kSuccess;
    result.converged = sys_res.status == GENERATIVEQC_XTB_STATUS_SUCCESS && sys_res.converged;
    result.energy = result.converged ? sys_res.energy : std::numeric_limits<double>::quiet_NaN();
    if (result.converged && request.compute_forces) {
      result.forces = sys_res.forces;
    }
    if (result.converged && request.compute_stress && sys_res.stress_available) {
      result.stress = sys_res.stress;
    }
    result.atomic_charges = sys_res.atomic_charges;
    if (result.converged && sys_res.diagnostics.available) {
      result.periodic_energy_diagnostic = map_periodic_diagnostics(sys_res.diagnostics);
    }
    return result;
  }

  if (request.compute_stress) {
    result.status = Gfn2RuntimeStatus::kNotImplemented;
    result.detail = "GFN2 stress requires a periodic system";
    return result;
  }

  const auto atom_count = static_cast<std::int64_t>(request.atomic_numbers.size());
  std::vector<std::int64_t> atom_offsets{0, atom_count};
  std::vector<double> molecular_charges{static_cast<double>(request.charge)};
  std::vector<std::int32_t> unpaired_electrons{
      static_cast<std::int32_t>(request.multiplicity - 1u)};
  // Preserve the public GFN2 restricted/shared-orbital open-shell contract.
  // Multiplicity sets the unpaired-electron count; unrestricted GFN2 is a
  // separate capability and must not be inferred at this adapter boundary.
  std::vector<std::int32_t> spin_channels{1};

  generativeqc_xtb_batch_t batch{};
  generativeqc_xtb_compute_options_t options{};
  generativeqc_xtb_batch_result_t output{};
  batch.struct_size = sizeof(batch);
  batch.api_version = GENERATIVEQC_XTB_API_VERSION;
  options.struct_size = sizeof(options);
  options.api_version = GENERATIVEQC_XTB_API_VERSION;
  output.struct_size = sizeof(output);
  output.api_version = GENERATIVEQC_XTB_API_VERSION;

  batch.batch_size = 1;
  batch.total_atoms = atom_count;
  batch.atom_offsets = input_buffer<std::int64_t>(atom_offsets);
  batch.atomic_numbers = input_buffer<std::int32_t>(request.atomic_numbers);
  batch.positions = input_buffer<double>(request.positions);
  batch.molecular_charges = input_buffer<double>(molecular_charges);
  batch.unpaired_electrons = input_buffer<std::int32_t>(unpaired_electrons);
  batch.spin_channels = input_buffer<std::int32_t>(spin_channels);

  // Keep the completed cache state bound to this request until its optional
  // orbital snapshot has been detached; also protects monotonic point-charge
  // slot capacity used to avoid plan rebuilds across MD steps.
  std::lock_guard<std::mutex> execution_lock(impl_->execution_mutex);

  const core::ExternalElectrostatics* ext = request.external_electrostatics;
  const bool has_ext_pc = ext != nullptr && ext->has_point_charges();
  const bool has_ext_per = ext != nullptr && ext->has_periodic_mulliken();
  const std::size_t n_pc_real = has_ext_pc ? ext->point_charges.size() : 0u;
  std::size_t n_pc_pad = 0u;
  std::vector<std::int64_t> pc_offsets;
  std::vector<double> pc_positions;
  std::vector<double> pc_values;
  std::vector<double> pc_gammas;
  if (has_ext_pc || impl_->padded_point_charge_cap > 0u) {
    if (n_pc_real > 0u) {
      const std::size_t bucket = ((n_pc_real + 63u) / 64u) * 64u;
      if (bucket > impl_->padded_point_charge_cap) {
        impl_->padded_point_charge_cap = bucket;
      }
    }
    n_pc_pad = impl_->padded_point_charge_cap;
    const double gamma_val =
        (request.point_charge_hardness > 0.0 && std::isfinite(request.point_charge_hardness))
            ? request.point_charge_hardness
            : 0.405771;
    pc_offsets = {0, static_cast<std::int64_t>(n_pc_pad)};
    pc_positions.resize(3u * n_pc_pad, 1.0e4);
    pc_values.assign(n_pc_pad, 0.0);
    pc_gammas.assign(n_pc_pad, gamma_val);
    for (std::size_t i = 0u; i < n_pc_real; ++i) {
      pc_positions[3u * i + 0u] = ext->point_charges[i].position[0];
      pc_positions[3u * i + 1u] = ext->point_charges[i].position[1];
      pc_positions[3u * i + 2u] = ext->point_charges[i].position[2];
      pc_values[i] = ext->point_charges[i].charge;
    }
    batch.total_point_charges = static_cast<std::int64_t>(n_pc_pad);
    batch.point_charge_offsets = input_buffer<std::int64_t>(pc_offsets);
    batch.point_charge_positions = input_buffer<double>(pc_positions);
    batch.point_charge_values = input_buffer<double>(pc_values);
    batch.point_charge_gammas = input_buffer<double>(pc_gammas);
  }

  std::vector<double> per_shifts;
  std::vector<std::int64_t> per_resp_offsets;
  std::vector<double> per_resp_matrix;
  if (has_ext_per) {
    const auto nat_sz = static_cast<std::size_t>(atom_count);
    per_shifts =
        ext->periodic_mm_shift.empty() ? std::vector<double>(nat_sz, 0.0) : ext->periodic_mm_shift;
    per_resp_matrix = ext->periodic_image_response.empty()
                          ? std::vector<double>(nat_sz * nat_sz, 0.0)
                          : ext->periodic_image_response;
    per_resp_offsets = {0, atom_count * atom_count};
    batch.total_charge_response_elements = atom_count * atom_count;
    batch.atomic_potential_shifts = input_buffer<double>(per_shifts);
    batch.charge_response_offsets = input_buffer<std::int64_t>(per_resp_offsets);
    batch.charge_response_matrix = input_buffer<double>(per_resp_matrix);
  }

  const bool want_pc_forces = has_ext_pc && request.compute_point_charge_forces;
  options.model = GENERATIVEQC_XTB_MODEL_GFN2_XTB;
  options.flags =
      static_cast<std::uint32_t>(GENERATIVEQC_XTB_COMPUTE_ENERGY) |
      (request.compute_forces ? static_cast<std::uint32_t>(GENERATIVEQC_XTB_COMPUTE_FORCES) : 0u) |
      (request.compute_atomic_charges
           ? static_cast<std::uint32_t>(GENERATIVEQC_XTB_COMPUTE_ATOMIC_CHARGES)
           : 0u) |
      (want_pc_forces ? static_cast<std::uint32_t>(GENERATIVEQC_XTB_COMPUTE_POINT_CHARGE_FORCES)
                      : 0u);
  options.max_scc_iterations = request.maximum_iterations;
  options.charge_tolerance = request.charge_tolerance;
  options.energy_tolerance = request.energy_tolerance;
  options.electronic_temperature = GENERATIVEQC_XTB_DEFAULT_ELECTRONIC_TEMPERATURE;
  options.scc_start_mode = request.scc_start_mode == Gfn2SccStartMode::kWarm
                               ? GENERATIVEQC_XTB_SCC_START_WARM
                               : GENERATIVEQC_XTB_SCC_START_FRESH;
  options.scc_mixer = GENERATIVEQC_XTB_SCC_MIXER_MODIFIED_BROYDEN;
  options.scc_mixer_history = request.mixer_history;
  options.scc_mixer_damping = 0.4;

  std::vector<double> energies(1u);
  std::vector<double> forces(request.compute_forces ? 3u * request.atomic_numbers.size() : 0u);
  std::vector<double> atomic_charges(request.compute_atomic_charges ? request.atomic_numbers.size()
                                                                    : 0u);
  std::vector<double> point_charge_forces(want_pc_forces ? 3u * n_pc_pad : 0u);
  std::vector<std::int32_t> iterations(1u);
  std::vector<std::uint8_t> converged(1u);
  std::vector<std::int32_t> statuses(1u);
  output.energies = output_buffer(energies);
  output.forces = output_buffer(forces);
  output.atomic_charges = output_buffer(atomic_charges);
  output.point_charge_forces = output_buffer(point_charge_forces);
  output.scc_iterations = output_buffer(iterations);
  output.scc_converged = output_buffer(converged);
  output.per_system_status = output_buffer(statuses);

  generativeqc::xtb::detail::Gfn2BatchExecutionControl control;
  control.update_warm_checkpoints = request.update_warm_state;
  control.allow_warm_fallback = request.allow_warm_fallback;
  generativeqc::xtb::detail::Gfn2BatchExecutionTelemetry telemetry;

  std::string execution_error;
  generativeqc_xtb_status_t execution_status = GENERATIVEQC_XTB_STATUS_NOT_IMPLEMENTED;
  if (impl_->backend == Gfn2RuntimeBackend::kCpu) {
    execution_status = generativeqc::xtb::detail::execute_restricted_gfn2_cpu(
        impl_->cpu_cache, batch, options, &control, output, &telemetry, execution_error);
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
  } else if (impl_->backend == Gfn2RuntimeBackend::kCuda && impl_->cuda_cache) {
    execution_status = generativeqc::xtb::detail::execute_restricted_gfn2_cuda(
        *impl_->cuda_cache, batch, options, &control, output, &telemetry, execution_error);
#endif
  }
  if (execution_status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    result.status = map_status(execution_status);
    result.detail = std::move(execution_error);
    return result;
  }

  if (telemetry.workspace_reused.size() == 1u) {
    result.workspace_reused = telemetry.workspace_reused[0] != 0u;
    result.warm_scc_state_used = telemetry.warm_scc_state_used[0] != 0u;
    result.warm_scc_fallback = telemetry.warm_scc_fallback[0] != 0u;
    result.scc_state_disposition = map_disposition(telemetry.scc_disposition[0]);
  }

  const auto system_status = static_cast<generativeqc_xtb_status_t>(statuses[0]);
  if (system_status == GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED) {
    result.status = Gfn2RuntimeStatus::kEigensolverFailed;
    result.detail = "generalized eigensolver failed";
    return result;
  }
  if (system_status != GENERATIVEQC_XTB_STATUS_SUCCESS &&
      system_status != GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED) {
    // Match the former public-method boundary exactly: only the eigensolver
    // status has a dedicated public mapping; every other unexpected terminal
    // per-system status remains an internal runtime failure.
    result.status = Gfn2RuntimeStatus::kInternalError;
    result.detail = "unexpected per-system runtime status";
    return result;
  }

  result.status = Gfn2RuntimeStatus::kSuccess;
  result.energy = energies[0];
  result.forces = std::move(forces);
  result.atomic_charges = std::move(atomic_charges);
  if (want_pc_forces) {
    point_charge_forces.resize(3u * n_pc_real);
    result.point_charge_forces = std::move(point_charge_forces);
  }
  result.iterations = iterations[0] < 0 ? 0u : static_cast<unsigned>(iterations[0]);
  result.converged = system_status == GENERATIVEQC_XTB_STATUS_SUCCESS && converged[0] != 0u;
  if (request.compute_orbitals && result.converged) {
    generativeqc::xtb::detail::Gfn2CpuOrbitalSnapshot snapshot;
    std::string snapshot_error;
    const auto snapshot_status =
        generativeqc::xtb::detail::copy_restricted_gfn2_orbital_snapshot_cpu(
            impl_->cpu_cache, snapshot, snapshot_error);
    if (snapshot_status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      result.status = map_status(snapshot_status);
      result.detail = std::move(snapshot_error);
      return result;
    }
    Gfn2RuntimeOrbitals orbitals;
    if (!convert_cpu_orbitals(request, snapshot, orbitals, snapshot_error)) {
      result.status = Gfn2RuntimeStatus::kInternalError;
      result.detail = std::move(snapshot_error);
      return result;
    }
    result.orbitals = std::move(orbitals);
  }
  return result;
}

Gfn2RuntimeBatchResult Gfn2RuntimeBridge::execute_batch(const Gfn2RuntimeBatchRequest& request) {
  Gfn2RuntimeBatchResult result;
  if (request.items.empty()) {
    result.status = Gfn2RuntimeStatus::kInvalidArgument;
    result.detail = "GFN2 runtime batch requires at least one system";
    return result;
  }

  const std::size_t batch_count = request.items.size();
  bool any_periodic = false;
  bool any_molecular = false;
  for (const auto& item : request.items) {
    if (item.periodic.enabled) {
      any_periodic = true;
    } else {
      any_molecular = true;
    }
  }
  if (any_periodic && any_molecular) {
    result.status = Gfn2RuntimeStatus::kNotImplemented;
    result.detail = "GFN2 runtime batch cannot mix periodic and molecular systems";
    return result;
  }
  if (any_periodic) {
    bool use_periodic_cuda = false;
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
    use_periodic_cuda = impl_->backend == Gfn2RuntimeBackend::kCuda && impl_->periodic_cuda_cache;
#endif
    if (impl_->backend != Gfn2RuntimeBackend::kCpu && !use_periodic_cuda) {
      result.status = Gfn2RuntimeStatus::kNotImplemented;
      result.detail = "periodic GFN2-xTB batches require CPU or CUDA runtime support";
      return result;
    }
    generativeqc::xtb::detail::Gfn2PeriodicBatchRequest periodic_request;
    periodic_request.compute_forces = request.compute_forces;
    periodic_request.compute_stress = request.compute_stress;
    periodic_request.compute_atomic_charges = request.compute_atomic_charges;
    periodic_request.allow_warm_fallback = request.allow_warm_fallback;
    periodic_request.maximum_iterations = request.maximum_iterations;
    periodic_request.mixer_history = request.mixer_history;
    periodic_request.mixer_damping = 0.4;
    periodic_request.charge_tolerance = request.charge_tolerance;
    periodic_request.energy_tolerance = request.energy_tolerance;
    periodic_request.electronic_temperature = GENERATIVEQC_XTB_DEFAULT_ELECTRONIC_TEMPERATURE;
    periodic_request.systems.reserve(batch_count);
    for (const auto& item : request.items) {
      if (item.atomic_numbers.empty() || item.positions.size() != 3u * item.atomic_numbers.size()) {
        result.status = Gfn2RuntimeStatus::kInvalidArgument;
        result.detail = "GFN2 runtime batch item has inconsistent atom/position extents";
        return result;
      }
      if (item.multiplicity == 0u) {
        result.status = Gfn2RuntimeStatus::kInvalidArgument;
        result.detail = "GFN2 runtime batch multiplicity must be positive";
        return result;
      }
      generativeqc::xtb::detail::Gfn2PeriodicSystemRequest sys;
      sys.atomic_numbers.assign(item.atomic_numbers.begin(), item.atomic_numbers.end());
      sys.positions.assign(item.positions.begin(), item.positions.end());
      sys.lattice = item.periodic.lattice;
      sys.pbc = item.periodic.pbc;
      sys.charge = item.charge;
      sys.unpaired_electrons = static_cast<std::int32_t>(item.multiplicity - 1u);
      sys.active = item.active;
      sys.warm_start = item.warm_start;
      sys.update_warm_state = item.update_warm_state;
      periodic_request.systems.push_back(std::move(sys));
    }

    std::lock_guard<std::mutex> execution_lock(impl_->execution_mutex);
    std::vector<generativeqc::xtb::detail::Gfn2PeriodicSystemResult> periodic_results;
    std::string execution_error;
    generativeqc_xtb_status_t execution_status = GENERATIVEQC_XTB_STATUS_NOT_IMPLEMENTED;
    if (impl_->backend == Gfn2RuntimeBackend::kCpu) {
      execution_status = generativeqc::xtb::detail::execute_periodic_gfn2_cpu(
          impl_->periodic_cpu_cache, periodic_request, periodic_results, execution_error);
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
    } else if (use_periodic_cuda) {
      execution_status = generativeqc::xtb::detail::execute_periodic_gfn2_cuda(
          *impl_->periodic_cuda_cache, periodic_request, periodic_results, execution_error);
#endif
    }
    if (execution_status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      result.status = map_status(execution_status);
      result.detail = std::move(execution_error);
      return result;
    }

    result.status = Gfn2RuntimeStatus::kSuccess;
    result.items.resize(batch_count);
    for (std::size_t idx = 0u; idx < batch_count; ++idx) {
      const auto& src = periodic_results[idx];
      auto& dst = result.items[idx];
      dst.iterations = src.iterations < 0 ? 0u : static_cast<unsigned>(src.iterations);
      dst.converged = src.status == GENERATIVEQC_XTB_STATUS_SUCCESS && src.converged;
      dst.workspace_reused = src.workspace_reused;
      dst.warm_scc_state_used = src.warm_scc_state_used;
      dst.warm_scc_fallback = src.warm_scc_fallback;
      dst.scc_state_disposition = map_disposition(src.scc_disposition);
      if (dst.converged) {
        dst.status = Gfn2RuntimeStatus::kSuccess;
        dst.energy = src.energy;
        if (request.compute_forces) {
          dst.forces = src.forces;
        }
        if (request.compute_stress && src.stress_available) {
          dst.stress = src.stress;
        }
        dst.atomic_charges = src.atomic_charges;
        if (src.diagnostics.available) {
          dst.periodic_energy_diagnostic = map_periodic_diagnostics(src.diagnostics);
        }
      } else {
        dst.status = map_status(src.status);
        dst.detail = src.detail.empty() ? gfn2_runtime_status_name(dst.status) : src.detail;
        dst.energy = std::numeric_limits<double>::quiet_NaN();
      }
    }
    return result;
  }
  if (request.compute_stress) {
    result.status = Gfn2RuntimeStatus::kNotImplemented;
    result.detail = "GFN2 batch stress requires periodic systems";
    return result;
  }
  std::vector<std::int64_t> atom_offsets;
  atom_offsets.reserve(batch_count + 1u);
  atom_offsets.push_back(0);
  std::vector<std::int32_t> atomic_numbers;
  std::vector<double> positions;
  std::vector<double> molecular_charges;
  molecular_charges.reserve(batch_count);
  std::vector<std::int32_t> unpaired_electrons;
  unpaired_electrons.reserve(batch_count);
  std::vector<std::int32_t> spin_channels(batch_count, 1);

  generativeqc::xtb::detail::Gfn2BatchExecutionControl control;
  control.active_mask.reserve(batch_count);
  control.warm_start_mask.reserve(batch_count);
  control.update_warm_mask.reserve(batch_count);
  control.allow_warm_fallback = request.allow_warm_fallback;
  bool any_warm_requested = false;

  for (std::size_t idx = 0u; idx < batch_count; ++idx) {
    const auto& item = request.items[idx];
    if (item.atomic_numbers.empty() || item.positions.size() != 3u * item.atomic_numbers.size()) {
      result.status = Gfn2RuntimeStatus::kInvalidArgument;
      result.detail = "GFN2 runtime batch item has inconsistent atom/position extents";
      return result;
    }
    if (item.multiplicity == 0u) {
      result.status = Gfn2RuntimeStatus::kInvalidArgument;
      result.detail = "GFN2 runtime batch multiplicity must be positive";
      return result;
    }
    atomic_numbers.insert(atomic_numbers.end(), item.atomic_numbers.begin(),
                          item.atomic_numbers.end());
    positions.insert(positions.end(), item.positions.begin(), item.positions.end());
    atom_offsets.push_back(static_cast<std::int64_t>(atomic_numbers.size()));
    molecular_charges.push_back(static_cast<double>(item.charge));
    unpaired_electrons.push_back(static_cast<std::int32_t>(item.multiplicity - 1u));
    control.active_mask.push_back(item.active ? 1u : 0u);
    control.warm_start_mask.push_back(item.warm_start ? 1u : 0u);
    control.update_warm_mask.push_back(item.update_warm_state ? 1u : 0u);
    any_warm_requested = any_warm_requested || item.warm_start;
  }

  const auto total_atoms = static_cast<std::int64_t>(atomic_numbers.size());
  generativeqc_xtb_batch_t batch{};
  generativeqc_xtb_compute_options_t options{};
  generativeqc_xtb_batch_result_t output{};
  batch.struct_size = sizeof(batch);
  batch.api_version = GENERATIVEQC_XTB_API_VERSION;
  options.struct_size = sizeof(options);
  options.api_version = GENERATIVEQC_XTB_API_VERSION;
  output.struct_size = sizeof(output);
  output.api_version = GENERATIVEQC_XTB_API_VERSION;

  batch.batch_size = static_cast<std::int64_t>(batch_count);
  batch.total_atoms = total_atoms;
  batch.atom_offsets = input_buffer<std::int64_t>(atom_offsets);
  batch.atomic_numbers = input_buffer<std::int32_t>(atomic_numbers);
  batch.positions = input_buffer<double>(positions);
  batch.molecular_charges = input_buffer<double>(molecular_charges);
  batch.unpaired_electrons = input_buffer<std::int32_t>(unpaired_electrons);
  batch.spin_channels = input_buffer<std::int32_t>(spin_channels);

  // Hold the bridge mutex across monotonic per-slot point-charge padding and
  // backend execution so cached batch topologies remain stable across MD steps.
  std::lock_guard<std::mutex> execution_lock(impl_->execution_mutex);

  bool any_ext_pc = false;
  bool any_ext_per = false;
  for (const auto& item : request.items) {
    if (item.external_electrostatics != nullptr) {
      if (item.external_electrostatics->has_point_charges()) any_ext_pc = true;
      if (item.external_electrostatics->has_periodic_mulliken()) any_ext_per = true;
    }
  }

  std::vector<std::size_t> pc_real_counts(batch_count, 0u);
  std::vector<std::int64_t> pc_offsets;
  std::vector<double> pc_positions;
  std::vector<double> pc_values;
  std::vector<double> pc_gammas;
  const bool has_retained_batch_pc =
      impl_->batch_padded_pc_caps.size() == batch_count &&
      std::any_of(impl_->batch_padded_pc_caps.begin(), impl_->batch_padded_pc_caps.end(),
                  [](std::size_t cap) { return cap > 0u; });
  if (any_ext_pc || has_retained_batch_pc) {
    if (impl_->batch_padded_pc_caps.size() != batch_count) {
      impl_->batch_padded_pc_caps.assign(batch_count, 0u);
    }
    const double gamma_val =
        (request.point_charge_hardness > 0.0 && std::isfinite(request.point_charge_hardness))
            ? request.point_charge_hardness
            : 0.405771;
    std::size_t total_pc_pad = 0u;
    for (std::size_t idx = 0u; idx < batch_count; ++idx) {
      const core::ExternalElectrostatics* ext = request.items[idx].external_electrostatics;
      const std::size_t n_pc_real =
          (ext != nullptr && ext->has_point_charges()) ? ext->point_charges.size() : 0u;
      pc_real_counts[idx] = n_pc_real;
      if (n_pc_real > 0u) {
        const std::size_t bucket = ((n_pc_real + 63u) / 64u) * 64u;
        if (bucket > impl_->batch_padded_pc_caps[idx]) {
          impl_->batch_padded_pc_caps[idx] = bucket;
        }
      }
      total_pc_pad += impl_->batch_padded_pc_caps[idx];
    }
    pc_offsets.reserve(batch_count + 1u);
    pc_offsets.push_back(0);
    pc_positions.resize(3u * total_pc_pad, 1.0e4);
    pc_values.assign(total_pc_pad, 0.0);
    pc_gammas.assign(total_pc_pad, gamma_val);
    std::size_t pc_cursor = 0u;
    for (std::size_t idx = 0u; idx < batch_count; ++idx) {
      const core::ExternalElectrostatics* ext = request.items[idx].external_electrostatics;
      const std::size_t n_pc_real = pc_real_counts[idx];
      const std::size_t n_pc_pad = impl_->batch_padded_pc_caps[idx];
      for (std::size_t m = 0u; m < n_pc_real; ++m) {
        const std::size_t dst_slot = pc_cursor + m;
        pc_positions[3u * dst_slot + 0u] = ext->point_charges[m].position[0];
        pc_positions[3u * dst_slot + 1u] = ext->point_charges[m].position[1];
        pc_positions[3u * dst_slot + 2u] = ext->point_charges[m].position[2];
        pc_values[dst_slot] = ext->point_charges[m].charge;
      }
      pc_cursor += n_pc_pad;
      pc_offsets.push_back(static_cast<std::int64_t>(pc_cursor));
    }
    batch.total_point_charges = static_cast<std::int64_t>(total_pc_pad);
    batch.point_charge_offsets = input_buffer<std::int64_t>(pc_offsets);
    batch.point_charge_positions = input_buffer<double>(pc_positions);
    batch.point_charge_values = input_buffer<double>(pc_values);
    batch.point_charge_gammas = input_buffer<double>(pc_gammas);
  }

  std::vector<double> per_shifts;
  std::vector<std::int64_t> per_resp_offsets;
  std::vector<double> per_resp_matrix;
  if (any_ext_per) {
    per_shifts.reserve(atomic_numbers.size());
    per_resp_offsets.reserve(batch_count + 1u);
    per_resp_offsets.push_back(0);
    std::size_t total_resp = 0u;
    for (const auto& item : request.items) {
      const std::size_t nat = item.atomic_numbers.size();
      total_resp += nat * nat;
    }
    per_resp_matrix.reserve(total_resp);
    for (const auto& item : request.items) {
      const std::size_t nat = item.atomic_numbers.size();
      const core::ExternalElectrostatics* ext = item.external_electrostatics;
      if (ext != nullptr && !ext->periodic_mm_shift.empty()) {
        per_shifts.insert(per_shifts.end(), ext->periodic_mm_shift.begin(),
                          ext->periodic_mm_shift.end());
      } else {
        per_shifts.insert(per_shifts.end(), nat, 0.0);
      }
      if (ext != nullptr && !ext->periodic_image_response.empty()) {
        per_resp_matrix.insert(per_resp_matrix.end(), ext->periodic_image_response.begin(),
                               ext->periodic_image_response.end());
      } else {
        per_resp_matrix.insert(per_resp_matrix.end(), nat * nat, 0.0);
      }
      per_resp_offsets.push_back(static_cast<std::int64_t>(per_resp_matrix.size()));
    }
    batch.total_charge_response_elements = static_cast<std::int64_t>(per_resp_matrix.size());
    batch.atomic_potential_shifts = input_buffer<double>(per_shifts);
    batch.charge_response_offsets = input_buffer<std::int64_t>(per_resp_offsets);
    batch.charge_response_matrix = input_buffer<double>(per_resp_matrix);
  }

  const bool want_pc_forces = any_ext_pc && request.compute_point_charge_forces;
  options.model = GENERATIVEQC_XTB_MODEL_GFN2_XTB;
  options.flags =
      static_cast<std::uint32_t>(GENERATIVEQC_XTB_COMPUTE_ENERGY) |
      (request.compute_forces ? static_cast<std::uint32_t>(GENERATIVEQC_XTB_COMPUTE_FORCES) : 0u) |
      (request.compute_atomic_charges
           ? static_cast<std::uint32_t>(GENERATIVEQC_XTB_COMPUTE_ATOMIC_CHARGES)
           : 0u) |
      (want_pc_forces ? static_cast<std::uint32_t>(GENERATIVEQC_XTB_COMPUTE_POINT_CHARGE_FORCES)
                      : 0u);
  options.max_scc_iterations = request.maximum_iterations;
  options.charge_tolerance = request.charge_tolerance;
  options.energy_tolerance = request.energy_tolerance;
  options.electronic_temperature = GENERATIVEQC_XTB_DEFAULT_ELECTRONIC_TEMPERATURE;
  options.scc_start_mode =
      any_warm_requested ? GENERATIVEQC_XTB_SCC_START_WARM : GENERATIVEQC_XTB_SCC_START_FRESH;
  options.scc_mixer = GENERATIVEQC_XTB_SCC_MIXER_MODIFIED_BROYDEN;
  options.scc_mixer_history = request.mixer_history;
  options.scc_mixer_damping = 0.4;

  std::vector<double> energies(batch_count, std::numeric_limits<double>::quiet_NaN());
  std::vector<double> forces(request.compute_forces ? 3u * atomic_numbers.size() : 0u,
                             std::numeric_limits<double>::quiet_NaN());
  std::vector<double> atomic_charges(request.compute_atomic_charges ? atomic_numbers.size() : 0u,
                                     std::numeric_limits<double>::quiet_NaN());
  std::vector<double> point_charge_forces(want_pc_forces ? 3u * pc_values.size() : 0u,
                                          std::numeric_limits<double>::quiet_NaN());
  std::vector<std::int32_t> iterations(batch_count, 0);
  std::vector<std::uint8_t> converged(batch_count, 0u);
  std::vector<std::int32_t> statuses(batch_count, GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR);
  output.energies = output_buffer(energies);
  output.forces = output_buffer(forces);
  output.atomic_charges = output_buffer(atomic_charges);
  output.point_charge_forces = output_buffer(point_charge_forces);
  output.scc_iterations = output_buffer(iterations);
  output.scc_converged = output_buffer(converged);
  output.per_system_status = output_buffer(statuses);

  generativeqc::xtb::detail::Gfn2BatchExecutionTelemetry telemetry;
  std::string execution_error;
  generativeqc_xtb_status_t execution_status = GENERATIVEQC_XTB_STATUS_NOT_IMPLEMENTED;
  if (impl_->backend == Gfn2RuntimeBackend::kCpu) {
    execution_status = generativeqc::xtb::detail::execute_restricted_gfn2_cpu(
        impl_->cpu_cache, batch, options, &control, output, &telemetry, execution_error);
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
  } else if (impl_->backend == Gfn2RuntimeBackend::kCuda && impl_->cuda_cache) {
    execution_status = generativeqc::xtb::detail::execute_restricted_gfn2_cuda(
        *impl_->cuda_cache, batch, options, &control, output, &telemetry, execution_error);
#endif
  }
  if (execution_status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    result.status = map_status(execution_status);
    result.detail = std::move(execution_error);
    return result;
  }

  result.status = Gfn2RuntimeStatus::kSuccess;
  result.items.resize(batch_count);
  for (std::size_t idx = 0u; idx < batch_count; ++idx) {
    auto& out_item = result.items[idx];
    const auto atom_begin = static_cast<std::size_t>(atom_offsets[idx]);
    const auto atom_end = static_cast<std::size_t>(atom_offsets[idx + 1u]);
    const auto system_status = static_cast<generativeqc_xtb_status_t>(statuses[idx]);
    out_item.iterations = iterations[idx] < 0 ? 0u : static_cast<unsigned>(iterations[idx]);
    out_item.converged = system_status == GENERATIVEQC_XTB_STATUS_SUCCESS && converged[idx] != 0u;
    if (telemetry.workspace_reused.size() == batch_count) {
      out_item.workspace_reused = telemetry.workspace_reused[idx] != 0u;
      out_item.warm_scc_state_used = telemetry.warm_scc_state_used[idx] != 0u;
      out_item.warm_scc_fallback = telemetry.warm_scc_fallback[idx] != 0u;
      out_item.scc_state_disposition = map_disposition(telemetry.scc_disposition[idx]);
    }
    if (system_status == GENERATIVEQC_XTB_STATUS_SUCCESS && out_item.converged) {
      out_item.status = Gfn2RuntimeStatus::kSuccess;
      out_item.energy = energies[idx];
      if (request.compute_forces) {
        out_item.forces.assign(forces.begin() + 3u * atom_begin, forces.begin() + 3u * atom_end);
      }
      if (request.compute_atomic_charges) {
        out_item.atomic_charges.assign(atomic_charges.begin() + atom_begin,
                                       atomic_charges.begin() + atom_end);
      }
      if (want_pc_forces && pc_real_counts[idx] > 0u) {
        const auto pc_begin = static_cast<std::size_t>(pc_offsets[idx]);
        out_item.point_charge_forces.assign(
            point_charge_forces.begin() + 3u * pc_begin,
            point_charge_forces.begin() + 3u * (pc_begin + pc_real_counts[idx]));
      }
    } else if (system_status == GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED) {
      out_item.status = Gfn2RuntimeStatus::kNotConverged;
      out_item.detail = "GFN2-xTB SCC did not converge";
      out_item.energy = std::numeric_limits<double>::quiet_NaN();
    } else if (system_status == GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED) {
      out_item.status = Gfn2RuntimeStatus::kEigensolverFailed;
      out_item.detail = "generalized eigensolver failed";
      out_item.energy = std::numeric_limits<double>::quiet_NaN();
    } else if (system_status == GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT) {
      out_item.status = Gfn2RuntimeStatus::kInvalidArgument;
      out_item.detail = "invalid batch item input";
      out_item.energy = std::numeric_limits<double>::quiet_NaN();
    } else {
      out_item.status = Gfn2RuntimeStatus::kInternalError;
      out_item.detail = "unexpected per-system runtime status";
      out_item.energy = std::numeric_limits<double>::quiet_NaN();
    }
  }
  return result;
}

void Gfn2RuntimeBridge::clear_warm_states() noexcept {
  if (!impl_) return;
  std::lock_guard<std::mutex> execution_lock(impl_->execution_mutex);
  if (impl_->backend == Gfn2RuntimeBackend::kCpu) {
    impl_->cpu_cache.clear_warm_checkpoints();
    impl_->periodic_cpu_cache.clear_warm_checkpoints();
#if defined(GENERATIVEQC_HAS_GFN2_CUDA)
  } else if (impl_->backend == Gfn2RuntimeBackend::kCuda) {
    if (impl_->cuda_cache) impl_->cuda_cache->clear_warm_checkpoints();
    if (impl_->periodic_cuda_cache) impl_->periodic_cuda_cache->clear_warm_checkpoints();
#endif
  }
}

const char* gfn2_scc_state_disposition_name(Gfn2SccStateDisposition disposition) noexcept {
  switch (disposition) {
    case Gfn2SccStateDisposition::kFreshRequested:
      return "fresh_requested";
    case Gfn2SccStateDisposition::kWarmStateReused:
      return "warm_state_reused";
    case Gfn2SccStateDisposition::kWarmFallbackToFresh:
      return "warm_fallback_to_fresh";
    case Gfn2SccStateDisposition::kFreshNoPriorState:
      return "fresh_no_prior_state";
    case Gfn2SccStateDisposition::kFreshCleared:
      return "fresh_cleared";
    case Gfn2SccStateDisposition::kFreshPriorSolveFailed:
      return "fresh_prior_solve_failed";
    case Gfn2SccStateDisposition::kFreshTopologyOrPolicyChanged:
      return "fresh_topology_or_policy_changed";
    case Gfn2SccStateDisposition::kFreshInvalidatedState:
      return "fresh_invalidated_state";
  }
  return "fresh_invalidated_state";
}

bool gfn2_runtime_model_electron_count(std::span<const std::int32_t> atomic_numbers, int charge,
                                       std::int64_t& out_electrons) noexcept {
  double total_ref = 0.0;
  for (std::int32_t z : atomic_numbers) {
    if (z <= 0) return false;
    const auto* element =
        generativeqc::xtb::parameters::gfn2::find_element(static_cast<std::uint32_t>(z));
    if (element == nullptr || element->atomic_number != z ||
        element->shell_offset > generativeqc::xtb::parameters::gfn2::kShells.size() ||
        element->shell_count >
            generativeqc::xtb::parameters::gfn2::kShells.size() - element->shell_offset) {
      return false;
    }
    const auto* shells =
        generativeqc::xtb::parameters::gfn2::kShells.data() + element->shell_offset;
    for (std::size_t ls = 0; ls < element->shell_count; ++ls) {
      total_ref += shells[ls].reference_occupation;
    }
  }
  const double net = total_ref - static_cast<double>(charge);
  if (!std::isfinite(net) || net < -1.0e15 || net > 1.0e15) return false;
  out_electrons = static_cast<std::int64_t>(std::llround(net));
  return true;
}

const char* gfn2_runtime_status_name(Gfn2RuntimeStatus status) noexcept {
  switch (status) {
    case Gfn2RuntimeStatus::kSuccess:
      return "success";
    case Gfn2RuntimeStatus::kInvalidArgument:
      return "invalid argument";
    case Gfn2RuntimeStatus::kBackendUnavailable:
      return "backend unavailable";
    case Gfn2RuntimeStatus::kNotSupported:
      return "not supported";
    case Gfn2RuntimeStatus::kNotImplemented:
      return "not implemented";
    case Gfn2RuntimeStatus::kAllocationFailed:
      return "allocation failed";
    case Gfn2RuntimeStatus::kNotConverged:
      return "SCC not converged";
    case Gfn2RuntimeStatus::kEigensolverFailed:
      return "eigensolver failed";
    case Gfn2RuntimeStatus::kInternalError:
      return "internal error";
  }
  return "internal error";
}

}  // namespace generativeqc::methods::detail
