#include "runtime/gfn2_cpu_execution.hpp"

#include "runtime/molecular_request.hpp"
// xtbloom's CUDA/MKL additional permission is in CUDA_MKL_LINKING_EXCEPTION.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <malloc.h>
#endif

#include "model/gfn2/aes2.hpp"
#include "model/gfn2/basis.hpp"
#include "model/gfn2/coordination.hpp"
#include "model/gfn2/d4.hpp"
#include "model/gfn2/eigensolver.hpp"
#include "model/gfn2/es2.hpp"
#include "model/gfn2/es3.hpp"
#include "model/gfn2/external_point_charges.hpp"
#include "model/gfn2/force.hpp"
#include "model/gfn2/h0.hpp"
#include "model/gfn2/integrals.hpp"
#include "model/gfn2/mulliken.hpp"
#include "model/gfn2/periodic_embedding.hpp"
#include "model/gfn2/repulsion.hpp"
#include "model/gfn2/scc_driver.hpp"
#include "model/gfn2/scc_mixer.hpp"
#include "model/gfn2/spin.hpp"
#include "model/gfn2/wavefunction.hpp"
#include "runtime/web_solvation_hook.hpp"
#include "solver/iteration_control.hpp"

namespace generativeqc::xtb::detail {
namespace {

using namespace generativeqc::xtb::detail::gfn2;

constexpr std::size_t kHostAlignment = 64u;
constexpr std::int32_t kDefaultMixerHistory = 8;
constexpr double kDefaultMixerDamping = 0.4;

/* ``std::aligned_alloc`` is not provided by MSVC; wrap the platform primitive
 * so AlignedBuffer can allocate and free without per-platform guards. */
void* host_aligned_allocate(std::size_t alignment, std::size_t size) {
#if defined(_WIN32)
  return _aligned_malloc(size, alignment);
#elif defined(__APPLE__)
  void* ptr = nullptr;
  return ::posix_memalign(&ptr, alignment, size) == 0 ? ptr : nullptr;
#else
  return std::aligned_alloc(alignment, size);
#endif
}

void host_aligned_free(void* ptr) {
#if defined(_WIN32)
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

class AlignedBuffer {
 public:
  AlignedBuffer() noexcept = default;
  ~AlignedBuffer() { host_aligned_free(data_); }

  AlignedBuffer(const AlignedBuffer&) = delete;
  AlignedBuffer& operator=(const AlignedBuffer&) = delete;

  AlignedBuffer(AlignedBuffer&& other) noexcept
      : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0u)) {}

  AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
      host_aligned_free(data_);
      data_ = std::exchange(other.data_, nullptr);
      size_ = std::exchange(other.size_, 0u);
    }
    return *this;
  }

  [[nodiscard]] bool allocate(std::size_t requested) noexcept {
    if (data_ != nullptr ||
        requested > std::numeric_limits<std::size_t>::max() - (kHostAlignment - 1u)) {
      return false;
    }
    const std::size_t useful = std::max<std::size_t>(requested, 1u);
    size_ = (useful + kHostAlignment - 1u) & ~(kHostAlignment - 1u);
    data_ = host_aligned_allocate(kHostAlignment, size_);
    if (data_ == nullptr) {
      size_ = 0u;
      return false;
    }
    std::memset(data_, 0, size_);
    return true;
  }

  [[nodiscard]] void* data() noexcept { return data_; }
  [[nodiscard]] const void* data() const noexcept { return data_; }
  [[nodiscard]] std::size_t size() const noexcept { return size_; }

 private:
  void* data_ = nullptr;
  std::size_t size_ = 0u;
};

generativeqc_xtb_status_t allocate(AlignedBuffer& buffer, std::size_t bytes, const char* purpose,
                                   std::string& error) {
  if (buffer.allocate(bytes)) {
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  }
  error = std::string("failed to allocate CPU GFN2 ") + purpose;
  return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
}

template <typename T>
void copy_from_c_buffer(const generativeqc_xtb_const_buffer_t& source, std::size_t count,
                        std::vector<T>& destination) {
  destination.resize(count);
  if (count != 0u) {
    std::memcpy(destination.data(), source.data, count * sizeof(T));
  }
}

template <typename T>
void publish_to_c_buffer(const std::vector<T>& source, generativeqc_xtb_buffer_t& destination) {
  if (!source.empty()) {
    std::memcpy(destination.data, source.data(), source.size() * sizeof(T));
  }
}

struct HostRequest {
  std::int64_t batch_size = 0;
  std::int64_t total_atoms = 0;
  std::int64_t total_point_charges = 0;
  std::int64_t total_charge_response_elements = 0;
  std::vector<std::int64_t> atom_offsets;
  std::vector<std::int32_t> atomic_numbers;
  std::vector<double> positions;
  std::vector<double> molecular_charges;
  std::vector<std::int32_t> unpaired_electrons;
  std::vector<std::int32_t> spin_channels;
  std::vector<std::int64_t> point_charge_offsets;
  std::vector<double> point_charge_positions;
  std::vector<double> point_charge_values;
  std::vector<double> point_charge_gammas;
  bool shifts_enabled = false;
  bool response_enabled = false;
  std::vector<double> atomic_potential_shifts;
  std::vector<std::int64_t> charge_response_offsets;
  std::vector<double> charge_response_matrix;
};

void stage_request(const generativeqc_xtb_batch_t& batch, HostRequest& request) {
  request.batch_size = batch.batch_size;
  request.total_atoms = batch.total_atoms;
  request.total_point_charges = batch.total_point_charges;
  request.total_charge_response_elements = batch.total_charge_response_elements;
  const auto batch_sz = static_cast<std::size_t>(batch.batch_size);
  const auto atom_sz = static_cast<std::size_t>(batch.total_atoms);
  copy_from_c_buffer(batch.atom_offsets, batch_sz + 1u, request.atom_offsets);
  copy_from_c_buffer(batch.atomic_numbers, atom_sz, request.atomic_numbers);
  copy_from_c_buffer(batch.positions, 3u * atom_sz, request.positions);
  copy_from_c_buffer(batch.molecular_charges, batch_sz, request.molecular_charges);
  copy_from_c_buffer(batch.unpaired_electrons, batch_sz, request.unpaired_electrons);
  const bool spin_channels_present =
      batch.struct_size >= GENERATIVEQC_XTB_BATCH_V2_SIZE && batch.spin_channels.data != nullptr;
  if (spin_channels_present) {
    copy_from_c_buffer(batch.spin_channels, batch_sz, request.spin_channels);
  } else {
    request.spin_channels.assign(batch_sz, 1);
  }
  if (batch.total_point_charges > 0) {
    const auto pc_sz = static_cast<std::size_t>(batch.total_point_charges);
    copy_from_c_buffer(batch.point_charge_offsets, batch_sz + 1u, request.point_charge_offsets);
    copy_from_c_buffer(batch.point_charge_positions, 3u * pc_sz, request.point_charge_positions);
    copy_from_c_buffer(batch.point_charge_values, pc_sz, request.point_charge_values);
    copy_from_c_buffer(batch.point_charge_gammas, pc_sz, request.point_charge_gammas);
  } else {
    request.point_charge_offsets.assign(batch_sz + 1u, 0);
    request.point_charge_positions.clear();
    request.point_charge_values.clear();
    request.point_charge_gammas.clear();
  }
  request.shifts_enabled = batch.atomic_potential_shifts.data != nullptr &&
                           batch.atomic_potential_shifts.size_bytes != 0u;
  request.response_enabled = batch.total_charge_response_elements > 0 &&
                             batch.charge_response_matrix.data != nullptr &&
                             batch.charge_response_matrix.size_bytes != 0u;
  if (request.shifts_enabled) {
    copy_from_c_buffer(batch.atomic_potential_shifts, atom_sz, request.atomic_potential_shifts);
  } else {
    request.atomic_potential_shifts.clear();
  }
  if (request.response_enabled) {
    copy_from_c_buffer(batch.charge_response_offsets, batch_sz + 1u,
                       request.charge_response_offsets);
    copy_from_c_buffer(batch.charge_response_matrix,
                       static_cast<std::size_t>(batch.total_charge_response_elements),
                       request.charge_response_matrix);
  } else {
    request.charge_response_offsets.clear();
    request.charge_response_matrix.clear();
  }
}

bool all_finite(const std::vector<double>& values) {
  return std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); });
}

bool valid_host_const_buffer(const generativeqc_xtb_const_buffer_t& buffer, std::size_t elements,
                             std::size_t element_size) noexcept {
  if (elements == 0u) return true;
  if (buffer.data == nullptr || buffer.memory_space != GENERATIVEQC_XTB_MEMORY_HOST) return false;
  if (elements > std::numeric_limits<std::size_t>::max() / element_size) return false;
  return buffer.size_bytes >= elements * element_size;
}

bool valid_host_output_buffer(const generativeqc_xtb_buffer_t& buffer, std::size_t elements,
                              std::size_t element_size) noexcept {
  if (elements == 0u) return true;
  if (buffer.data == nullptr || buffer.memory_space != GENERATIVEQC_XTB_MEMORY_HOST) return false;
  if (elements > std::numeric_limits<std::size_t>::max() / element_size) return false;
  return buffer.size_bytes >= elements * element_size;
}

generativeqc_xtb_status_t validate_host_descriptors(
    const generativeqc_xtb_batch_t& batch, const generativeqc_xtb_compute_options_t& options,
    const generativeqc_xtb_batch_result_t& result, std::string& error) {
  if (batch.batch_size < 1 || batch.total_atoms < batch.batch_size) {
    error = "CPU GFN2 batch has invalid batch_size or total_atoms";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  const auto batch_size = static_cast<std::size_t>(batch.batch_size);
  const auto total_atoms = static_cast<std::size_t>(batch.total_atoms);
  if (total_atoms > std::numeric_limits<std::size_t>::max() / 3u) {
    error = "CPU GFN2 coordinate extent overflows size_t";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  if (!valid_host_const_buffer(batch.atom_offsets, batch_size + 1u, sizeof(std::int64_t)) ||
      !valid_host_const_buffer(batch.atomic_numbers, total_atoms, sizeof(std::int32_t)) ||
      !valid_host_const_buffer(batch.positions, 3u * total_atoms, sizeof(double)) ||
      !valid_host_const_buffer(batch.molecular_charges, batch_size, sizeof(double)) ||
      !valid_host_const_buffer(batch.unpaired_electrons, batch_size, sizeof(std::int32_t))) {
    error = "CPU GFN2 input host buffers are null, misaligned-space, or too small";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  if (batch.struct_size >= GENERATIVEQC_XTB_BATCH_V2_SIZE && batch.spin_channels.data != nullptr &&
      !valid_host_const_buffer(batch.spin_channels, batch_size, sizeof(std::int32_t))) {
    error = "CPU GFN2 spin_channels host buffer is invalid";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  const auto total_points = static_cast<std::size_t>(batch.total_point_charges);
  if (batch.total_point_charges > 0) {
    if (total_points > std::numeric_limits<std::size_t>::max() / 3u ||
        !valid_host_const_buffer(batch.point_charge_offsets, batch_size + 1u,
                                 sizeof(std::int64_t)) ||
        !valid_host_const_buffer(batch.point_charge_positions, 3u * total_points,
                                 sizeof(double)) ||
        !valid_host_const_buffer(batch.point_charge_values, total_points, sizeof(double)) ||
        !valid_host_const_buffer(batch.point_charge_gammas, total_points, sizeof(double))) {
      error = "CPU GFN2 external point-charge input host buffers are invalid";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
  }
  if ((batch.atomic_potential_shifts.data != nullptr ||
       batch.atomic_potential_shifts.size_bytes != 0u) &&
      !valid_host_const_buffer(batch.atomic_potential_shifts, total_atoms, sizeof(double))) {
    error = "CPU GFN2 atomic_potential_shifts host buffer is invalid";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  if (batch.total_charge_response_elements > 0) {
    const auto resp_elems = static_cast<std::size_t>(batch.total_charge_response_elements);
    if (!valid_host_const_buffer(batch.charge_response_offsets, batch_size + 1u,
                                 sizeof(std::int64_t)) ||
        !valid_host_const_buffer(batch.charge_response_matrix, resp_elems, sizeof(double))) {
      error = "CPU GFN2 charge_response host buffers are invalid";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
  }
  if (!valid_host_output_buffer(result.scc_iterations, batch_size, sizeof(std::int32_t)) ||
      !valid_host_output_buffer(result.scc_converged, batch_size, sizeof(std::uint8_t)) ||
      !valid_host_output_buffer(result.per_system_status, batch_size, sizeof(std::int32_t)) ||
      ((options.flags & GENERATIVEQC_XTB_COMPUTE_ENERGY) != 0u &&
       !valid_host_output_buffer(result.energies, batch_size, sizeof(double))) ||
      ((options.flags & GENERATIVEQC_XTB_COMPUTE_FORCES) != 0u &&
       !valid_host_output_buffer(result.forces, 3u * total_atoms, sizeof(double))) ||
      ((options.flags & GENERATIVEQC_XTB_COMPUTE_ATOMIC_CHARGES) != 0u &&
       !valid_host_output_buffer(result.atomic_charges, total_atoms, sizeof(double))) ||
      ((options.flags & GENERATIVEQC_XTB_COMPUTE_POINT_CHARGE_FORCES) != 0u &&
       total_points > 0u &&
       !valid_host_output_buffer(result.point_charge_forces, 3u * total_points, sizeof(double)))) {
    error = "CPU GFN2 output host buffers are null, misaligned-space, or too small";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t validate_host_numerics(const HostRequest& request,
                                                 const Gfn2BatchExecutionControl* control,
                                                 std::string& error) {
  if (request.atom_offsets.size() != static_cast<std::size_t>(request.batch_size) + 1u ||
      request.atom_offsets.front() != 0 || request.atom_offsets.back() != request.total_atoms) {
    error = "atom_offsets must span [0, total_atoms]";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  for (std::size_t system = 0u; system < static_cast<std::size_t>(request.batch_size); ++system) {
    if (request.atom_offsets[system + 1u] <= request.atom_offsets[system]) {
      error = "atom_offsets must be strictly increasing";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
  }
  if (!all_finite(request.molecular_charges)) {
    error = "molecular_charges contain NaN or infinity";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  const bool has_active_mask = control != nullptr && !control->active_mask.empty();
  if (has_active_mask) {
    for (std::size_t system = 0u; system < static_cast<std::size_t>(request.batch_size); ++system) {
      if (control->active_mask[system] == 0u) continue;
      const auto begin = static_cast<std::size_t>(request.atom_offsets[system]);
      const auto end = static_cast<std::size_t>(request.atom_offsets[system + 1u]);
      for (std::size_t idx = 3u * begin; idx < 3u * end; ++idx) {
        if (!std::isfinite(request.positions[idx])) {
          error = "positions contain NaN or infinity";
          return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
        }
      }
    }
  } else if (!all_finite(request.positions)) {
    error = "positions contain NaN or infinity";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  if (request.total_point_charges > 0) {
    if (request.point_charge_offsets.size() != static_cast<std::size_t>(request.batch_size) + 1u ||
        request.point_charge_offsets.front() != 0 ||
        request.point_charge_offsets.back() != request.total_point_charges) {
      error = "point_charge_offsets must span [0, total_point_charges]";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    for (std::size_t system = 0u; system < static_cast<std::size_t>(request.batch_size); ++system) {
      if (request.point_charge_offsets[system + 1u] < request.point_charge_offsets[system]) {
        error = "point_charge_offsets must be non-decreasing";
        return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
      }
    }
  }
  if (request.response_enabled) {
    if (request.charge_response_offsets.size() !=
            static_cast<std::size_t>(request.batch_size) + 1u ||
        request.charge_response_offsets.front() != 0 ||
        request.charge_response_offsets.back() != request.total_charge_response_elements) {
      error = "charge_response_offsets must span [0, total_charge_response_elements]";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    for (std::size_t system = 0u; system < static_cast<std::size_t>(request.batch_size); ++system) {
      const std::int64_t nat = request.atom_offsets[system + 1u] - request.atom_offsets[system];
      const std::int64_t nmat =
          request.charge_response_offsets[system + 1u] - request.charge_response_offsets[system];
      if (nmat != nat * nat) {
        error = "charge_response_offsets entry must equal n_atoms * n_atoms";
        return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
      }
    }
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

struct SystemKey {
  std::vector<std::int32_t> atomic_numbers;
  std::int64_t point_count = 0;
  bool periodic_embedding_enabled = false;
  double molecular_charge = 0.0;
  std::int32_t unpaired_electrons = 0;
  std::int32_t spin_channels = 1;
  std::int32_t maximum_iterations = 0;
  double charge_tolerance = 0.0;
  double energy_tolerance = 0.0;
  double electronic_temperature = 0.0;
  generativeqc_xtb_scc_mixer_t scc_mixer = GENERATIVEQC_XTB_SCC_MIXER_MODIFIED_BROYDEN;
  std::int32_t scc_mixer_history = kDefaultMixerHistory;
  double scc_mixer_damping = kDefaultMixerDamping;
  generativeqc_xtb_determinism_t determinism = GENERATIVEQC_XTB_DETERMINISM_DEFAULT;

  friend bool operator==(const SystemKey& lhs, const SystemKey& rhs) {
    return lhs.atomic_numbers == rhs.atomic_numbers && lhs.point_count == rhs.point_count &&
           lhs.periodic_embedding_enabled == rhs.periodic_embedding_enabled &&
           lhs.molecular_charge == rhs.molecular_charge &&
           lhs.unpaired_electrons == rhs.unpaired_electrons &&
           lhs.spin_channels == rhs.spin_channels &&
           lhs.maximum_iterations == rhs.maximum_iterations &&
           lhs.charge_tolerance == rhs.charge_tolerance &&
           lhs.energy_tolerance == rhs.energy_tolerance &&
           lhs.electronic_temperature == rhs.electronic_temperature &&
           lhs.scc_mixer == rhs.scc_mixer && lhs.scc_mixer_history == rhs.scc_mixer_history &&
           lhs.scc_mixer_damping == rhs.scc_mixer_damping && lhs.determinism == rhs.determinism;
  }
};

struct NormalizedExecutionPolicy {
  generativeqc_xtb_scc_mixer_t scc_mixer = GENERATIVEQC_XTB_SCC_MIXER_MODIFIED_BROYDEN;
  std::int32_t scc_mixer_history = kDefaultMixerHistory;
  double scc_mixer_damping = kDefaultMixerDamping;
  generativeqc_xtb_determinism_t determinism = GENERATIVEQC_XTB_DETERMINISM_DEFAULT;
};

NormalizedExecutionPolicy normalize_execution_policy(
    const generativeqc_xtb_compute_options_t& options) noexcept {
  NormalizedExecutionPolicy policy;
  /* V1, V2, and incomplete V3 callers do not own the new suffix. Preserve
   * the historical production policy without reading beyond struct_size. */
  if (options.struct_size >= GENERATIVEQC_XTB_COMPUTE_OPTIONS_V3_SIZE) {
    policy.scc_mixer = options.scc_mixer;
    policy.scc_mixer_history = options.scc_mixer_history;
    policy.scc_mixer_damping = options.scc_mixer_damping;
    policy.determinism = options.determinism;
  }
  return policy;
}

void make_system_keys(const HostRequest& request, const generativeqc_xtb_compute_options_t& options,
                      std::vector<SystemKey>& keys) {
  keys.resize(static_cast<std::size_t>(request.batch_size));
  const NormalizedExecutionPolicy policy = normalize_execution_policy(options);
  for (std::int64_t system = 0; system < request.batch_size; ++system) {
    const std::size_t index = static_cast<std::size_t>(system);
    const std::int64_t atom_begin = request.atom_offsets[index];
    const std::int64_t atom_end = request.atom_offsets[index + 1u];
    SystemKey& key = keys[index];
    key.atomic_numbers.assign(request.atomic_numbers.begin() + atom_begin,
                              request.atomic_numbers.begin() + atom_end);
    key.point_count =
        request.point_charge_offsets[index + 1u] - request.point_charge_offsets[index];
    key.periodic_embedding_enabled = request.shifts_enabled || request.response_enabled;
    key.molecular_charge = request.molecular_charges[index];
    key.unpaired_electrons = request.unpaired_electrons[index];
    key.spin_channels = request.spin_channels[index];
    key.maximum_iterations = options.max_scc_iterations;
    key.charge_tolerance = options.charge_tolerance;
    key.energy_tolerance = options.energy_tolerance;
    key.electronic_temperature = options.electronic_temperature;
    key.scc_mixer = policy.scc_mixer;
    key.scc_mixer_history = policy.scc_mixer_history;
    key.scc_mixer_damping = policy.scc_mixer_damping;
    key.determinism = policy.determinism;
  }
}

struct SystemOutput {
  generativeqc_xtb_status_t status = GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED;
  std::int32_t iterations = 0;
  std::uint8_t converged = 0u;
  double energy = std::numeric_limits<double>::quiet_NaN();
  std::vector<double> forces;
  std::vector<double> atomic_charges;
  std::vector<double> point_forces;

  void reset() noexcept {
    status = GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED;
    iterations = 0;
    converged = 0u;
    energy = std::numeric_limits<double>::quiet_NaN();
    forces.clear();
    atomic_charges.clear();
    point_forces.clear();
  }
};

struct SystemExecution {
  explicit SystemExecution(SystemKey value, const MullikenKernelTable& kernels)
      : key(std::move(value)), mulliken_kernels(kernels) {}

  SystemKey key;
  std::vector<std::int64_t> atom_offsets{0, 0};
  std::vector<double> molecular_charges;
  std::vector<std::int32_t> unpaired_electrons;
  std::vector<std::int32_t> spin_channels;

  BasisPlan basis;
  IntegralPlan integrals;
  CoordinationPlan coordination;
  RepulsionPlan repulsion;
  H0Plan h0;
  WavefunctionLayout wavefunction_layout;
  ES2Plan es2;
  ES3Plan es3;
  AES2Plan aes2;
  MullikenKernelTable mulliken_kernels;
  MullikenPlan mulliken;
  EigensolverPlan eigensolver;
  SccMixerPlan mixer;
  SpinPolarizationPlan spin;
  D4Plan d4;
  bool d4_enabled = false;
  ExternalPointChargePlan external_point_charges;
  bool external_point_charges_enabled = false;
  std::vector<std::int64_t> point_charge_offsets{0, 0};
  PeriodicEmbeddingPlan periodic_embedding;
  bool periodic_embedding_enabled = false;
  SccDriverPlan driver;

  std::vector<double> positions;
  std::vector<double> point_positions;
  std::vector<double> point_charges;
  std::vector<double> point_hardnesses;
  std::vector<double> external_point_charge_shell_potential;
  std::vector<double> periodic_shifts;
  std::vector<double> periodic_response;
  std::vector<double> periodic_atomic_potential;
  std::vector<double> periodic_potential_scratch;
  std::vector<double> periodic_energy_scratch;
  std::vector<generativeqc_xtb_status_t> periodic_status_scratch;
  std::vector<double> point_force_scratch;

  std::vector<double> coordination_numbers;
  std::vector<double> overlap;
  std::vector<double> dipole_integrals;
  std::vector<double> quadrupole_integrals;
  std::vector<double> core_hamiltonian;
  AlignedBuffer integral_workspace;

  std::vector<double> es2_matrix;
  std::vector<double> es2_matrix_scratch;
  std::vector<double> es2_shell_scratch;
  std::vector<double> es2_batch_scratch;
  std::vector<double> es2_gradient_scratch;
  ES2Workspace es2_workspace;
  ES2GeometryCache es2_cache;

  std::vector<double> aes2_pairs;
  std::vector<double> aes2_pair_scratch;
  std::vector<double> aes2_potential_scratch;
  std::vector<double> aes2_batch_scratch;
  std::vector<double> aes2_gradient_scratch;
  std::vector<double> aes2_coordination_scratch;
  AES2Workspace aes2_workspace;
  AES2GeometryCache aes2_cache;

  AlignedBuffer d4_workspace_storage;
  D4Workspace d4_workspace;
  std::vector<double> d4_pairs;
  std::vector<double> d4_coordination;
  D4GeometryCache d4_cache;

  AlignedBuffer wavefunction_storage;
  WavefunctionView wavefunction;
  AlignedBuffer overlap_cache_storage;
  EigensolverOverlapCache overlap_cache;
  AlignedBuffer eigensolver_workspace_storage;
  EigensolverWorkspace eigensolver_workspace;
  AlignedBuffer mixer_state_storage;
  SccMixerState mixer_state;
  AlignedBuffer driver_state_storage;
  SccDriverState driver_state;
  AlignedBuffer driver_workspace_storage;
  SccDriverWorkspace driver_workspace;
  SccDriverGeometryView geometry;

  std::vector<double> component_shell_potential;
  std::vector<double> scalar_shell_potential;
  std::vector<double> atomic_potential;
  std::vector<double> d4_atomic_potential;
  std::vector<double> dipole_potential;
  std::vector<double> quadrupole_potential;

  std::vector<double> energy_scratch;
  std::vector<double> component_energy_scratch;
  std::vector<double> total_gradient;
  std::vector<double> component_gradient;
  std::vector<double> force_scratch;
  std::vector<double> overlap_adjoint;
  std::vector<double> dipole_adjoint;
  std::vector<double> quadrupole_adjoint;
  std::vector<double> coordination_adjoint;
  std::vector<double> stationary_density;
  std::vector<double> stationary_energy_weighted_density;
  std::vector<double> stationary_spin_density;
  std::vector<double> packed_spin_shell_potential;
  std::vector<double> stationary_spin_shell_potential;
  std::vector<double> spin_energy_scratch;
  RestrictedGfn2ForceWorkspace force_workspace;

  struct WarmCheckpoint {
    bool valid = false;
    bool cleared = false;
    bool prior_failed = false;
    std::vector<double> qsh;
    std::vector<double> qat;
    std::vector<double> dipole;
    std::vector<double> quadrupole;
  };
  WarmCheckpoint warm_checkpoint;

  std::uint64_t geometry_generation = 0u;

  void clear_warm_checkpoint() noexcept {
    warm_checkpoint.valid = false;
    warm_checkpoint.cleared = true;
    warm_checkpoint.prior_failed = false;
    warm_checkpoint.qsh.clear();
    warm_checkpoint.qat.clear();
    warm_checkpoint.dipole.clear();
    warm_checkpoint.quadrupole.clear();
  }

  void invalidate_warm_checkpoint_after_failure() noexcept {
    warm_checkpoint.valid = false;
    warm_checkpoint.cleared = false;
    warm_checkpoint.prior_failed = true;
    warm_checkpoint.qsh.clear();
    warm_checkpoint.qat.clear();
    warm_checkpoint.dipole.clear();
    warm_checkpoint.quadrupole.clear();
  }

  [[nodiscard]] bool warm_checkpoint_valid() const noexcept {
    if (!warm_checkpoint.valid) return false;
    if (warm_checkpoint.qsh.size() !=
            static_cast<std::size_t>(wavefunction_layout.qsh.element_count) ||
        warm_checkpoint.qat.size() !=
            static_cast<std::size_t>(wavefunction_layout.qat.element_count) ||
        warm_checkpoint.dipole.size() !=
            static_cast<std::size_t>(wavefunction_layout.dipole.element_count) ||
        warm_checkpoint.quadrupole.size() !=
            static_cast<std::size_t>(wavefunction_layout.quadrupole.element_count)) {
      return false;
    }
    if (!all_finite(warm_checkpoint.qsh) || !all_finite(warm_checkpoint.qat) ||
        !all_finite(warm_checkpoint.dipole) || !all_finite(warm_checkpoint.quadrupole)) {
      return false;
    }
    double total_charge = 0.0;
    const std::size_t physical_atoms = key.atomic_numbers.size();
    for (std::size_t atom = 0u; atom < physical_atoms; ++atom) {
      total_charge += warm_checkpoint.qat[atom];
    }
    return std::isfinite(total_charge) && std::abs(total_charge - key.molecular_charge) <= 1.0e-5;
  }

  void save_warm_checkpoint() {
    const auto qsh_n = static_cast<std::size_t>(wavefunction_layout.qsh.element_count);
    const auto qat_n = static_cast<std::size_t>(wavefunction_layout.qat.element_count);
    const auto dip_n = static_cast<std::size_t>(wavefunction_layout.dipole.element_count);
    const auto quad_n = static_cast<std::size_t>(wavefunction_layout.quadrupole.element_count);
    warm_checkpoint.qsh.assign(wavefunction.qsh, wavefunction.qsh + qsh_n);
    warm_checkpoint.qat.assign(wavefunction.qat, wavefunction.qat + qat_n);
    warm_checkpoint.dipole.assign(wavefunction.dipole, wavefunction.dipole + dip_n);
    warm_checkpoint.quadrupole.assign(wavefunction.quadrupole, wavefunction.quadrupole + quad_n);
    warm_checkpoint.valid = true;
    warm_checkpoint.cleared = false;
    warm_checkpoint.prior_failed = false;
    if (!warm_checkpoint_valid()) {
      warm_checkpoint.valid = false;
      warm_checkpoint.qsh.clear();
      warm_checkpoint.qat.clear();
      warm_checkpoint.dipole.clear();
      warm_checkpoint.quadrupole.clear();
    }
  }

  generativeqc_xtb_status_t build(std::string& error);
  generativeqc_xtb_status_t infer(const CpuLinearAlgebraBackend& backend,
                                  const double* input_positions,
                                  const double* input_point_positions,
                                  const double* input_point_charges,
                                  const double* input_point_hardnesses,
                                  const double* input_periodic_shifts,
                                  const double* input_periodic_response,
                                  std::uint32_t compute_flags, bool warm_requested,
                                  bool allow_fallback, bool update_checkpoint,
                                  bool workspace_reused, bool had_prior_topology,
                                  SystemOutput& output, bool& warm_used, bool& warm_fallback,
                                  Gfn2SccDisposition& disposition, std::string& error);

 private:
  generativeqc_xtb_status_t refresh_geometry(const CpuLinearAlgebraBackend& backend,
                                             bool use_warm_scc, std::string& error);
  generativeqc_xtb_status_t reset_fresh_scc_state(std::string& error);
  generativeqc_xtb_status_t run_scc(const CpuLinearAlgebraBackend& backend, std::string& error);
  generativeqc_xtb_status_t refresh_stationary_potentials(std::string& error);
};

generativeqc_xtb_status_t SystemExecution::build(std::string& error) {
  const std::int64_t atoms = static_cast<std::int64_t>(key.atomic_numbers.size());
  if (atoms <= 0) {
    error = "restricted CPU GFN2 system has no atoms";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  atom_offsets[1] = atoms;
  // One-atom molecules have no D4 pair or ATM contribution.
  d4_enabled = atoms > 1;
  molecular_charges = {key.molecular_charge};
  unpaired_electrons = {key.unpaired_electrons};
  spin_channels = {key.spin_channels};

  generativeqc_xtb_status_t status =
      make_basis_plan(1, atoms, atom_offsets.data(), key.atomic_numbers.data(), basis, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_integral_plan(basis, integrals, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_coordination_plan(1, atoms, atom_offsets.data(), key.atomic_numbers.data(),
                                  coordination, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_repulsion_plan(1, atoms, atom_offsets.data(), key.atomic_numbers.data(), repulsion,
                               error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_h0_plan(basis, integrals, key.atomic_numbers.data(), h0, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_wavefunction_layout(basis, key.atomic_numbers.data(), molecular_charges.data(),
                                    unpaired_electrons.data(), spin_channels.data(),
                                    wavefunction_layout, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_es2_plan(basis, key.atomic_numbers.data(), es2, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_es3_plan(basis, key.atomic_numbers.data(), es3, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_aes2_plan(basis, key.atomic_numbers.data(), aes2, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status =
      make_mulliken_plan(basis, integrals, wavefunction_layout, mulliken_kernels, mulliken, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_eigensolver_plan(wavefunction_layout, eigensolver, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_scc_mixer_plan(wavefunction_layout, key.scc_mixer_history, key.scc_mixer_damping,
                               key.charge_tolerance, key.charge_tolerance, mixer, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = make_spin_polarization_plan(basis, wavefunction_layout, spin, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  if (d4_enabled) {
    status = make_d4_plan(1, atoms, atom_offsets.data(), key.atomic_numbers.data(), d4, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  }
  external_point_charges_enabled = key.point_count > 0;
  if (external_point_charges_enabled) {
    point_charge_offsets = {0, key.point_count};
    status = make_external_point_charge_plan(basis, key.atomic_numbers.data(), key.point_count,
                                             point_charge_offsets.data(), external_point_charges,
                                             error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  }
  periodic_embedding_enabled = key.periodic_embedding_enabled;
  if (periodic_embedding_enabled) {
    status = make_periodic_embedding_plan(1, atoms, atom_offsets.data(), periodic_embedding, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  }
  status =
      make_scc_driver_plan(wavefunction_layout, mulliken, es2, es3, aes2, eigensolver, mixer,
                           d4_enabled ? &d4 : nullptr,
                           periodic_embedding_enabled ? &periodic_embedding : nullptr,
                           static_cast<std::uint64_t>(key.maximum_iterations),
                           key.electronic_temperature, key.energy_tolerance, driver, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  const std::size_t atom_count = static_cast<std::size_t>(atoms);
  const std::size_t shells = static_cast<std::size_t>(basis.total_shells);
  const std::size_t matrix = static_cast<std::size_t>(integrals.total_matrix_elements);
  positions.resize(3u * atom_count);
  if (external_point_charges_enabled) {
    const auto pc_count = static_cast<std::size_t>(key.point_count);
    point_positions.resize(3u * pc_count);
    point_charges.resize(pc_count);
    point_hardnesses.resize(pc_count);
    external_point_charge_shell_potential.resize(shells);
    point_force_scratch.resize(3u * pc_count);
  }
  if (periodic_embedding_enabled) {
    periodic_shifts.assign(atom_count, 0.0);
    periodic_response.assign(atom_count * atom_count, 0.0);
    periodic_atomic_potential.assign(atom_count, 0.0);
    periodic_potential_scratch.assign(atom_count, 0.0);
    periodic_energy_scratch.assign(1u, 0.0);
    periodic_status_scratch.assign(1u, GENERATIVEQC_XTB_STATUS_SUCCESS);
  }
  coordination_numbers.resize(atom_count);
  overlap.resize(matrix);
  dipole_integrals.resize(3u * matrix);
  quadrupole_integrals.resize(6u * matrix);
  core_hamiltonian.resize(matrix);
  status =
      allocate(integral_workspace, integrals.workspace_size_bytes, "integral workspace", error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  es2_matrix.resize(static_cast<std::size_t>(es2.total_matrix_elements()));
  es2_matrix_scratch.resize(es2_matrix.size());
  es2_shell_scratch.resize(shells);
  es2_batch_scratch.resize(1u);
  es2_gradient_scratch.resize(3u * atom_count);
  es2_workspace = {es2_matrix_scratch.data(),   es2.total_matrix_elements(),
                   es2_shell_scratch.data(),    es2.total_shells(),
                   es2_batch_scratch.data(),    1,
                   es2_gradient_scratch.data(), atoms * 3};

  aes2_pairs.resize(static_cast<std::size_t>(aes2.pair_data_elements()));
  aes2_pair_scratch.resize(aes2_pairs.size());
  aes2_potential_scratch.resize(static_cast<std::size_t>(aes2.potential_scratch_elements()));
  aes2_batch_scratch.resize(1u);
  aes2_gradient_scratch.resize(3u * atom_count);
  aes2_coordination_scratch.resize(atom_count);
  aes2_workspace = {aes2_pair_scratch.data(),         aes2.pair_data_elements(),
                    aes2_potential_scratch.data(),    aes2.potential_scratch_elements(),
                    aes2_batch_scratch.data(),        1,
                    aes2_gradient_scratch.data(),     atoms * 3,
                    aes2_coordination_scratch.data(), atoms};

  if (d4_enabled) {
    status = allocate(d4_workspace_storage, d4.workspace_size_bytes(), "D4 workspace", error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
    status = bind_d4_workspace(d4, d4_workspace_storage.data(), d4_workspace_storage.size(),
                               d4_workspace, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
    d4_pairs.resize(static_cast<std::size_t>(d4.total_pairs()) * kD4PairDataElements);
    d4_coordination.resize(atom_count);
  }

  status = allocate(wavefunction_storage, wavefunction_layout.workspace_size_bytes,
                    "wavefunction state", error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = allocate(overlap_cache_storage, eigensolver.overlap_cache_size_bytes(), "overlap cache",
                    error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = allocate(eigensolver_workspace_storage, eigensolver.workspace_size_bytes(),
                    "eigensolver workspace", error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = allocate(mixer_state_storage, mixer.state_size_bytes(), "SCC mixer state", error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = allocate(driver_state_storage, driver.state_size_bytes(), "SCC driver state", error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = allocate(driver_workspace_storage, driver.workspace_size_bytes(), "SCC driver workspace",
                    error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  status = bind_wavefunction_view(wavefunction_layout, wavefunction_storage.data(),
                                  wavefunction_storage.size(), wavefunction, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = bind_eigensolver_overlap_cache(eigensolver, overlap_cache_storage.data(),
                                          overlap_cache_storage.size(), overlap_cache, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = bind_eigensolver_workspace(eigensolver, eigensolver_workspace_storage.data(),
                                      eigensolver_workspace_storage.size(), eigensolver_workspace,
                                      error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = bind_scc_mixer_state(mixer, mixer_state_storage.data(), mixer_state_storage.size(),
                                mixer_state, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = bind_scc_driver_state(driver, driver_state_storage.data(), driver_state_storage.size(),
                                 driver_state, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = bind_scc_driver_workspace(driver, driver_workspace_storage.data(),
                                     driver_workspace_storage.size(), driver_workspace, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  component_shell_potential.resize(shells);
  scalar_shell_potential.resize(shells);
  atomic_potential.resize(atom_count);
  d4_atomic_potential.resize(atom_count);
  dipole_potential.resize(3u * atom_count);
  quadrupole_potential.resize(6u * atom_count);

  energy_scratch.resize(1u);
  component_energy_scratch.resize(1u);
  total_gradient.resize(3u * atom_count);
  component_gradient.resize(3u * atom_count);
  force_scratch.resize(3u * atom_count);
  overlap_adjoint.resize(matrix);
  dipole_adjoint.resize(3u * matrix);
  quadrupole_adjoint.resize(6u * matrix);
  coordination_adjoint.resize(atom_count);
  stationary_density.resize(matrix);
  stationary_energy_weighted_density.resize(matrix);
  stationary_spin_density.resize(key.spin_channels == 2 ? matrix : 0u);
  packed_spin_shell_potential.resize(
      key.spin_channels == 2 ? static_cast<std::size_t>(wavefunction_layout.qsh.element_count)
                             : 0u);
  stationary_spin_shell_potential.resize(key.spin_channels == 2 ? shells : 0u);
  spin_energy_scratch.resize(key.spin_channels == 2 ? 1u : 0u);
  force_workspace = {
      energy_scratch.data(),
      component_energy_scratch.data(),
      1,
      total_gradient.data(),
      component_gradient.data(),
      force_scratch.data(),
      atoms * 3,
      overlap_adjoint.data(),
      static_cast<std::int64_t>(overlap_adjoint.size()),
      dipole_adjoint.data(),
      static_cast<std::int64_t>(dipole_adjoint.size()),
      quadrupole_adjoint.data(),
      static_cast<std::int64_t>(quadrupole_adjoint.size()),
      coordination_adjoint.data(),
      atoms,
      external_point_charges_enabled ? point_force_scratch.data() : nullptr,
      external_point_charges_enabled ? static_cast<std::int64_t>(point_force_scratch.size()) : 0,
      integral_workspace.data(),
      integral_workspace.size(),
      es2_workspace,
      aes2_workspace,
      d4_workspace,
  };
  error.clear();
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t SystemExecution::reset_fresh_scc_state(std::string& error) {
  generativeqc_xtb_status_t status =
      initialize_sad_multipole_state(wavefunction_layout, wavefunction, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  return initialize_scc_driver_state_cpu(driver, wavefunction, mixer_state, driver_state, error);
}

generativeqc_xtb_status_t SystemExecution::refresh_geometry(const CpuLinearAlgebraBackend& backend,
                                                            bool use_warm_scc, std::string& error) {
  ++geometry_generation;
  if (geometry_generation == 0u) {
    geometry_generation = 1u;
  }
  generativeqc_xtb_status_t status = GENERATIVEQC_XTB_STATUS_SUCCESS;

  // SCC and stationary forces consume the same refreshed molecular CN cache.
  status =
      evaluate_coordination_cpu(coordination, positions.data(), coordination_numbers.data(), error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = evaluate_overlap_cpu(basis, integrals, positions.data(), overlap.data(),
                                integral_workspace.data(), integral_workspace.size(), error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = evaluate_multipole_cpu(basis, integrals, positions.data(), dipole_integrals.data(),
                                  quadrupole_integrals.data(), integral_workspace.data(),
                                  integral_workspace.size(), error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = evaluate_h0_cpu(basis, integrals, h0, positions.data(), coordination_numbers.data(),
                           overlap.data(), core_hamiltonian.data(), error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  status =
      update_es2_geometry_cache_cpu(es2, positions.data(), geometry_generation, es2_matrix.data(),
                                    es2_matrix.size(), es2_workspace, es2_cache, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = update_aes2_geometry_cache_cpu(aes2, positions.data(), coordination_numbers.data(),
                                          geometry_generation, aes2_pairs.data(), aes2_pairs.size(),
                                          aes2_workspace, aes2_cache, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  if (d4_enabled) {
    status = update_d4_geometry_cache_cpu(d4, positions.data(), geometry_generation,
                                          d4_pairs.data(), d4_pairs.size(), d4_coordination.data(),
                                          d4_coordination.size(), d4_workspace, d4_cache, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  }
  status = factor_overlap_cpu(eigensolver, overlap.data(), geometry_generation, backend,
                              eigensolver_workspace, overlap_cache, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  if (use_warm_scc) {
    // Seed the new geometry's SCC directly from the validated converged
    // shell/atomic charges and atomic dipole/quadrupole multipoles, then
    // reset Broyden history and driver counters cleanly for the new geometry.
    std::copy(warm_checkpoint.qsh.begin(), warm_checkpoint.qsh.end(), wavefunction.qsh);
    std::copy(warm_checkpoint.qat.begin(), warm_checkpoint.qat.end(), wavefunction.qat);
    std::copy(warm_checkpoint.dipole.begin(), warm_checkpoint.dipole.end(), wavefunction.dipole);
    std::copy(warm_checkpoint.quadrupole.begin(), warm_checkpoint.quadrupole.end(),
              wavefunction.quadrupole);
    status =
        initialize_scc_driver_state_cpu(driver, wavefunction, mixer_state, driver_state, error);
  } else {
    status = reset_fresh_scc_state(error);
  }
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  geometry = {};
  geometry.h0 = core_hamiltonian.data();
  geometry.h0_elements = integrals.total_matrix_elements;
  geometry.integrals = {overlap.data(), dipole_integrals.data(), quadrupole_integrals.data(),
                        integrals.total_matrix_elements, mulliken.identity()};
  geometry.es2_cache = es2_cache;
  geometry.aes2_cache = aes2_cache;
  if (d4_enabled) {
    geometry.d4_cache = d4_cache;
  }
  if (external_point_charges_enabled) {
    status = evaluate_external_point_charge_potential_cpu(
        external_point_charges, positions.data(), point_positions.data(), point_charges.data(),
        point_hardnesses.data(), external_point_charge_shell_potential.data(), error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
    geometry.explicit_point_charge_shell_potential = external_point_charge_shell_potential.data();
    geometry.explicit_point_charge_shell_elements = basis.total_shells;
  }
  if (periodic_embedding_enabled) {
    geometry.periodic_shifts = periodic_shifts.data();
    geometry.periodic_shift_elements = static_cast<std::int64_t>(periodic_shifts.size());
    geometry.periodic_response_matrices = periodic_response.data();
    geometry.periodic_response_elements = static_cast<std::int64_t>(periodic_response.size());
    geometry.periodic_embedding_generation = geometry_generation;
    geometry.periodic_plan_identity = periodic_embedding.identity();
  }
  geometry.geometry_generation = geometry_generation;
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t SystemExecution::run_scc(const CpuLinearAlgebraBackend& backend,
                                                   std::string& error) {
  generativeqc_xtb_status_t terminal_status = GENERATIVEQC_XTB_STATUS_SUCCESS;
  const unsigned iteration_budget = static_cast<unsigned>(
      std::min<std::uint64_t>(driver.maximum_iterations(),
                              static_cast<std::uint64_t>(std::numeric_limits<unsigned>::max())));

  generativeqc::solver::run_bounded_iterations(iteration_budget, [&](unsigned) {
    if (driver_state.converged[0] != 0u ||
        driver_state.system_statuses[0] != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      return false;
    }
    terminal_status =
        iterate_scc_driver_batch_cpu(driver, geometry, backend, overlap_cache, wavefunction,
                                     mixer_state, driver_state, driver_workspace, error);
    return terminal_status == GENERATIVEQC_XTB_STATUS_SUCCESS && driver_state.converged[0] == 0u &&
           driver_state.system_statuses[0] == GENERATIVEQC_XTB_STATUS_SUCCESS;
  });

  if (terminal_status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    return terminal_status;
  }
  if (driver_state.converged[0] != 0u) {
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  }
  if (driver_state.system_statuses[0] != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    return driver_state.system_statuses[0];
  }
  error = "SCC iteration budget exhausted without a terminal state";
  return GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED;
}

generativeqc_xtb_status_t SystemExecution::refresh_stationary_potentials(std::string& error) {
  generativeqc_xtb_status_t status = GENERATIVEQC_XTB_STATUS_SUCCESS;

  status = evaluate_es2_potential_cpu(es2, es2_cache, wavefunction.qsh,
                                      component_shell_potential.data(), es2_workspace, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  scalar_shell_potential = component_shell_potential;

  status = evaluate_es3_potential_cpu(make_es3_view(es3), wavefunction.qsh,
                                      component_shell_potential.data(), error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  for (std::size_t shell = 0; shell < scalar_shell_potential.size(); ++shell) {
    scalar_shell_potential[shell] += component_shell_potential[shell];
  }

  if (key.spin_channels == 2) {
    generativeqc_xtb_status_t spin_status = evaluate_spin_polarization_cpu(
        make_spin_polarization_view(spin), wavefunction.qsh, spin_energy_scratch.data(),
        packed_spin_shell_potential.data(), error);
    if (spin_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return spin_status;
    const std::size_t shell_count = scalar_shell_potential.size();
    std::copy_n(packed_spin_shell_potential.data() + shell_count, shell_count,
                stationary_spin_shell_potential.data());
  }

  status = evaluate_aes2_potential_cpu(aes2, aes2_cache, wavefunction.qat, wavefunction.dipole,
                                       wavefunction.quadrupole, atomic_potential.data(),
                                       dipole_potential.data(), quadrupole_potential.data(),
                                       aes2_workspace, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

  if (d4_enabled) {
    status = evaluate_d4_two_body_cpu(d4, d4_cache, wavefunction.qat, energy_scratch.data(),
                                      d4_atomic_potential.data(), d4_workspace, error);

    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  } else {
    std::fill(d4_atomic_potential.begin(), d4_atomic_potential.end(), 0.0);
  }

  for (std::size_t atom = 0; atom < atomic_potential.size(); ++atom) {
    atomic_potential[atom] += d4_atomic_potential[atom];
  }
  if (periodic_embedding_enabled) {
    PeriodicEmbeddingView pview{};
    pview.shifts = periodic_shifts.data();
    pview.shift_elements = static_cast<std::int64_t>(periodic_shifts.size());
    pview.response_matrices = periodic_response.data();
    pview.response_elements = static_cast<std::int64_t>(periodic_response.size());
    pview.atomic_charges = wavefunction.qat;
    pview.charge_elements = wavefunction_layout.total_atoms;
    pview.atomic_potentials = periodic_atomic_potential.data();
    pview.potential_elements = static_cast<std::int64_t>(periodic_atomic_potential.size());
    pview.energies = periodic_energy_scratch.data();
    pview.energy_elements = 1;
    pview.system_statuses = periodic_status_scratch.data();
    pview.status_elements = 1;
    pview.plan_identity = periodic_embedding.identity();
    PeriodicEmbeddingWorkspace pws{periodic_potential_scratch.data(),
                                   static_cast<std::int64_t>(periodic_potential_scratch.size()),
                                   periodic_embedding.identity()};
    status = evaluate_periodic_embedding_system_cpu(periodic_embedding, 0, pview, pws, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
    if (periodic_status_scratch[0] != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      error = "periodic embedding stationary potential evaluation failed";
      return periodic_status_scratch[0];
    }
    for (std::size_t atom = 0; atom < atomic_potential.size(); ++atom) {
      atomic_potential[atom] += periodic_atomic_potential[atom];
    }
  }
#ifdef __EMSCRIPTEN__
  if (generativeqc::runtime::web_solvation::active_xtb()) {
    generativeqc::runtime::web_solvation::evaluate_xtb(wavefunction.qat, atomic_potential.size(),
                                                       atomic_potential.data());
  }
#endif
  for (std::size_t shell = 0; shell < scalar_shell_potential.size(); ++shell) {
    const std::size_t atom = static_cast<std::size_t>(basis.shell_to_atom[shell]);
    scalar_shell_potential[shell] += atomic_potential[atom];
    if (external_point_charges_enabled) {
      scalar_shell_potential[shell] += external_point_charge_shell_potential[shell];
    }
  }
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

generativeqc_xtb_status_t SystemExecution::infer(
    const CpuLinearAlgebraBackend& backend, const double* input_positions,
    const double* input_point_positions, const double* input_point_charges,
    const double* input_point_hardnesses, const double* input_periodic_shifts,
    const double* input_periodic_response, std::uint32_t compute_flags, bool warm_requested,
    bool allow_fallback, bool update_checkpoint, bool workspace_reused, bool had_prior_topology,
    SystemOutput& output, bool& warm_used, bool& warm_fallback, Gfn2SccDisposition& disposition,
    std::string& error) {
  std::copy_n(input_positions, positions.size(), positions.data());
  if (external_point_charges_enabled) {
    std::copy_n(input_point_positions, point_positions.size(), point_positions.data());
    std::copy_n(input_point_charges, point_charges.size(), point_charges.data());
    std::copy_n(input_point_hardnesses, point_hardnesses.size(), point_hardnesses.data());
  }
  if (periodic_embedding_enabled) {
    if (input_periodic_shifts != nullptr) {
      std::copy_n(input_periodic_shifts, periodic_shifts.size(), periodic_shifts.data());
    } else {
      std::fill(periodic_shifts.begin(), periodic_shifts.end(), 0.0);
    }
    if (input_periodic_response != nullptr) {
      std::copy_n(input_periodic_response, periodic_response.size(), periodic_response.data());
    } else {
      std::fill(periodic_response.begin(), periodic_response.end(), 0.0);
    }
  }
  warm_used = false;
  warm_fallback = false;
  if (!warm_requested) {
    disposition = Gfn2SccDisposition::kFreshRequested;
  } else if (!workspace_reused) {
    disposition = had_prior_topology ? Gfn2SccDisposition::kFreshTopologyOrPolicyChanged
                                     : Gfn2SccDisposition::kFreshNoPriorState;
  } else if (warm_checkpoint.valid) {
    if (warm_checkpoint_valid()) {
      warm_used = true;
      disposition = Gfn2SccDisposition::kWarmStateReused;
    } else {
      warm_checkpoint.valid = false;
      disposition = Gfn2SccDisposition::kFreshInvalidatedState;
    }
  } else if (warm_checkpoint.cleared) {
    disposition = Gfn2SccDisposition::kFreshCleared;
  } else if (warm_checkpoint.prior_failed) {
    disposition = Gfn2SccDisposition::kFreshPriorSolveFailed;
  } else {
    disposition = Gfn2SccDisposition::kFreshNoPriorState;
  }

  generativeqc_xtb_status_t status = refresh_geometry(backend, warm_used, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
  status = run_scc(backend, error);
  if (warm_used && allow_fallback &&
      (status == GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED ||
       status == GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED)) {
    // Geometry caches and overlap Cholesky factor are already current; retry
    // cleanly from canonical SAD multipoles before surfacing failure.
    warm_fallback = true;
    disposition = Gfn2SccDisposition::kWarmFallbackToFresh;
    error.clear();
    status = reset_fresh_scc_state(error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
    status = run_scc(backend, error);
  }
  output.iterations = static_cast<std::int32_t>(std::min<std::uint64_t>(
      driver_state.iterations[0],
      static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())));
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
    if (update_checkpoint) {
      invalidate_warm_checkpoint_after_failure();
    }
    output.status = status;
    return status;
  }

  if (update_checkpoint) {
    save_warm_checkpoint();
  }
  output.status = GENERATIVEQC_XTB_STATUS_SUCCESS;
  output.converged = 1u;
  output.atomic_charges.assign(wavefunction.qat,
                               wavefunction.qat + wavefunction_layout.total_atoms);

  const bool need_energy_or_force =
      (compute_flags & (GENERATIVEQC_XTB_COMPUTE_ENERGY | GENERATIVEQC_XTB_COMPUTE_FORCES |
                        GENERATIVEQC_XTB_COMPUTE_POINT_CHARGE_FORCES)) != 0u;
  if (!need_energy_or_force) {
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  }

  const bool need_qm_forces = (compute_flags & GENERATIVEQC_XTB_COMPUTE_FORCES) != 0u;
  const bool need_point_forces =
      external_point_charges_enabled &&
      (compute_flags & GENERATIVEQC_XTB_COMPUTE_POINT_CHARGE_FORCES) != 0u;
  const bool need_any_forces = need_qm_forces || need_point_forces;
  if (need_any_forces) {
    // Stationary potentials and spin-summed density matrices are only consumed
    // by analytic force assembly (QM and/or external point-charge forces);
    // energy-only calls already have the final SCC free energy in driver_state.free_energies.
    status = refresh_stationary_potentials(error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

    const std::size_t matrix_elements = stationary_density.size();
    if (key.spin_channels == 1) {
      std::copy_n(wavefunction.density, matrix_elements, stationary_density.data());
      std::copy_n(wavefunction.energy_weighted_density, matrix_elements,
                  stationary_energy_weighted_density.data());
    } else {
      const double* alpha_density = wavefunction.density;
      const double* beta_density = wavefunction.density + matrix_elements;
      const double* alpha_weighted = wavefunction.energy_weighted_density;
      const double* beta_weighted = wavefunction.energy_weighted_density + matrix_elements;
      for (std::size_t element = 0u; element < matrix_elements; ++element) {
        const double total_density = alpha_density[element] + beta_density[element];
        const double spin_density = alpha_density[element] - beta_density[element];
        const double total_weighted = alpha_weighted[element] + beta_weighted[element];
        if (!std::isfinite(total_density) || !std::isfinite(spin_density) ||
            !std::isfinite(total_weighted)) {
          error = "unrestricted stationary density reduction overflowed";
          return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        }
        stationary_density[element] = total_density;
        stationary_spin_density[element] = spin_density;
        stationary_energy_weighted_density[element] = total_weighted;
      }
    }
  }

  output.forces.assign(need_qm_forces ? positions.size() : 0u, 0.0);
  output.point_forces.assign(need_point_forces ? point_positions.size() : 0u, 0.0);
  std::vector<double> scratch_qm_forces;
  double* composer_qm_forces = nullptr;
  if (need_qm_forces) {
    composer_qm_forces = output.forces.data();
  } else if (need_point_forces) {
    scratch_qm_forces.assign(positions.size(), 0.0);
    composer_qm_forces = scratch_qm_forces.data();
  }
  const RestrictedGfn2StationaryInput input{
      positions.data(),
      need_any_forces ? coordination_numbers.data() : nullptr,
      geometry_generation,
      need_any_forces ? overlap.data() : nullptr,
      need_any_forces ? stationary_density.data() : nullptr,
      need_any_forces ? stationary_energy_weighted_density.data() : nullptr,
      need_any_forces ? wavefunction.qsh : nullptr,
      wavefunction.qat,
      need_any_forces ? wavefunction.dipole : nullptr,
      need_any_forces ? wavefunction.quadrupole : nullptr,
      need_any_forces ? scalar_shell_potential.data() : nullptr,
      need_any_forces ? dipole_potential.data() : nullptr,
      need_any_forces ? quadrupole_potential.data() : nullptr,
      driver_state.free_energies,
      (external_point_charges_enabled && need_any_forces) ? point_positions.data() : nullptr,
      (external_point_charges_enabled && need_any_forces) ? point_charges.data() : nullptr,
      (external_point_charges_enabled && need_any_forces) ? point_hardnesses.data() : nullptr,
      (need_any_forces && key.spin_channels == 2) ? stationary_spin_density.data() : nullptr,
      (need_any_forces && key.spin_channels == 2) ? stationary_spin_shell_potential.data()
                                                  : nullptr,
  };
  RestrictedGfn2ForceWorkspace composer_workspace = force_workspace;
  if (!d4_enabled) {
    composer_workspace.component_energy_scratch = nullptr;
    composer_workspace.d4_workspace = {};
  }

  status = evaluate_restricted_gfn2_energy_forces_cpu(
      basis, integrals, coordination, repulsion, h0, mulliken, es2, es2_cache, aes2, aes2_cache,
      d4_enabled ? &d4 : nullptr, d4_enabled ? &d4_cache : nullptr,
      external_point_charges_enabled ? &external_point_charges : nullptr, input, &output.energy,
      composer_qm_forces, need_point_forces ? output.point_forces.data() : nullptr, {},
      composer_workspace, error);
  if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
#ifdef __EMSCRIPTEN__
  if (need_qm_forces && generativeqc::runtime::web_solvation::active_xtb()) {
    // Note: driver_state.free_energies already includes C-PCM polarization energy
    // via evaluate_scc_energy_system, and refresh_stationary_potentials already
    // updated C-PCM surface charges at converged wavefunction.qat.
    const std::size_t nat = static_cast<std::size_t>(wavefunction_layout.total_atoms);
    std::vector<double> cpcm_grad(3u * nat, 0.0);
    generativeqc::runtime::web_solvation::add_xtb_gradient(wavefunction.qat, nat, cpcm_grad.data(),
                                                           cpcm_grad.size());
    for (std::size_t i = 0; i < 3u * nat; ++i) output.forces[i] -= cpcm_grad[i];
  }
#endif
  return GENERATIVEQC_XTB_STATUS_SUCCESS;
}

}  // namespace

struct Gfn2CpuExecutionCache::Impl {
  enum class TaskFailure : std::uint8_t { kNone, kAllocation, kException, kUnknown };

  explicit Impl(generativeqc::runtime::CpuIsa cpu_isa)
      : mulliken_kernels(mulliken_kernels_for_cpu_isa(cpu_isa)) {}

  ~Impl() { backend.release_thread_resources(); }

  std::mutex mutex;
  CpuLinearAlgebraBackend backend;
  bool backend_initialized = false;
  std::vector<SystemKey> keys;
  std::vector<std::unique_ptr<SystemExecution>> systems;
  /* The remaining members are context-owned transaction staging. Their
   * capacities survive repeated calls with the same or smaller topology. */
  HostRequest request;
  std::vector<SystemKey> requested_keys;
  std::vector<SystemOutput> outputs;
  std::vector<std::string> system_errors;
  std::vector<generativeqc_xtb_status_t> inference_statuses;
  std::vector<TaskFailure> task_failures;
  std::vector<double> energies;
  std::vector<double> forces;
  std::vector<double> atomic_charges;
  std::vector<double> point_forces;
  std::vector<std::int32_t> iterations;
  std::vector<std::uint8_t> converged;
  std::vector<std::int32_t> system_statuses;
  std::vector<std::uint8_t> workspace_reused;
  std::vector<std::uint8_t> warm_scc_state_used;
  std::vector<std::uint8_t> warm_scc_fallback;
  std::vector<Gfn2SccDisposition> scc_disposition;

  const MullikenKernelTable mulliken_kernels;
  generativeqc_xtb_status_t ensure_backend(std::string& error) {
    if (backend_initialized) {
      return GENERATIVEQC_XTB_STATUS_SUCCESS;
    }
    const generativeqc_xtb_status_t status = make_mkl_rt_lp64_backend(backend, error);
    if (status == GENERATIVEQC_XTB_STATUS_SUCCESS) {
      backend_initialized = true;
    }
    return status;
  }

  generativeqc_xtb_status_t ensure_systems(const std::vector<SystemKey>& requested,
                                           bool& had_prior_topology, std::string& error) {
    had_prior_topology = !keys.empty();
    if (requested == keys) {
      workspace_reused.assign(requested.size(), 1u);
      return GENERATIVEQC_XTB_STATUS_SUCCESS;
    }
    // Copy before committing either half: key allocation failure must retain
    // the previous matching topology and execution plans for the next request.
    std::vector<SystemKey> candidate_keys = requested;
    std::vector<std::unique_ptr<SystemExecution>> candidate;
    candidate.reserve(requested.size());
    for (const SystemKey& key : requested) {
      auto system = std::make_unique<SystemExecution>(key, mulliken_kernels);

      const generativeqc_xtb_status_t status = system->build(error);
      if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
        return status;
      }
      candidate.push_back(std::move(system));
    }
    systems.swap(candidate);
    keys.swap(candidate_keys);
    workspace_reused.assign(keys.size(), 0u);
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  }

  void prepare_staging(std::uint32_t flags) {
    const std::size_t batch_size = static_cast<std::size_t>(request.batch_size);
    const std::size_t atom_count = static_cast<std::size_t>(request.total_atoms);
    const double nan = std::numeric_limits<double>::quiet_NaN();

    outputs.resize(batch_size);
    // Reserve result storage before the numerical transaction starts.
    for (std::size_t index = 0u; index < batch_size; ++index) {
      const std::int64_t atom_begin = request.atom_offsets[index];
      const std::int64_t atom_end = request.atom_offsets[index + 1u];
      const std::size_t atoms = static_cast<std::size_t>(atom_end - atom_begin);
      outputs[index].forces.reserve(3u * atoms);
      outputs[index].atomic_charges.reserve(atoms);
      const auto pcs = static_cast<std::size_t>(
          request.point_charge_offsets[index + 1u] - request.point_charge_offsets[index]);
      outputs[index].point_forces.reserve(3u * pcs);
    }
    system_errors.resize(batch_size);
    inference_statuses.assign(batch_size, GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR);
    task_failures.assign(batch_size, TaskFailure::kNone);
    iterations.assign(batch_size, 0);
    converged.assign(batch_size, 0u);
    system_statuses.assign(batch_size, GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED);
    warm_scc_state_used.assign(batch_size, 0u);
    warm_scc_fallback.assign(batch_size, 0u);
    scc_disposition.assign(batch_size, Gfn2SccDisposition::kFreshRequested);

    if ((flags & GENERATIVEQC_XTB_COMPUTE_ENERGY) != 0u) {
      energies.assign(batch_size, nan);
    } else {
      energies.clear();
    }
    if ((flags & GENERATIVEQC_XTB_COMPUTE_FORCES) != 0u) {
      forces.assign(3u * atom_count, nan);
    } else {
      forces.clear();
    }
    if ((flags & GENERATIVEQC_XTB_COMPUTE_ATOMIC_CHARGES) != 0u) {
      atomic_charges.assign(atom_count, nan);
    } else {
      atomic_charges.clear();
    }
    if ((flags & GENERATIVEQC_XTB_COMPUTE_POINT_CHARGE_FORCES) != 0u &&
        request.total_point_charges > 0) {
      point_forces.assign(3u * static_cast<std::size_t>(request.total_point_charges), nan);
    } else {
      point_forces.clear();
    }
  }

  struct InferenceJob {
    Impl& owner;
    const generativeqc_xtb_compute_options_t& options;
    const Gfn2BatchExecutionControl* control;
    bool had_prior_topology;
  };

  static void infer_system(void* opaque_job, std::size_t index) noexcept {
    InferenceJob& job = *static_cast<InferenceJob*>(opaque_job);
    Impl& owner = job.owner;
    const HostRequest& request = owner.request;
    SystemOutput& output = owner.outputs[index];
    std::string& system_error = owner.system_errors[index];
    output.reset();
    system_error.clear();

    const bool active = job.control == nullptr || job.control->active_mask.empty() ||
                        job.control->active_mask[index] != 0u;
    if (!active) {
      owner.inference_statuses[index] = GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
      owner.warm_scc_state_used[index] = 0u;
      owner.warm_scc_fallback[index] = 0u;
      owner.scc_disposition[index] = Gfn2SccDisposition::kFreshRequested;
      return;
    }

    const bool default_warm = job.options.scc_start_mode == GENERATIVEQC_XTB_SCC_START_WARM;
    const bool warm_requested = (job.control != nullptr && !job.control->warm_start_mask.empty())
                                    ? (job.control->warm_start_mask[index] != 0u)
                                    : default_warm;
    const bool allow_fallback = job.control == nullptr || job.control->allow_warm_fallback;
    const bool update_checkpoint =
        job.control == nullptr
            ? true
            : (!job.control->update_warm_mask.empty() ? (job.control->update_warm_mask[index] != 0u)
                                                      : job.control->update_warm_checkpoints);
    const bool reused = owner.workspace_reused[index] != 0u;

    const std::int64_t atom_begin = request.atom_offsets[index];
    const std::int64_t pc_begin = request.point_charge_offsets[index];
    const std::int64_t pc_count = request.point_charge_offsets[index + 1u] - pc_begin;
    const double* pc_pos_ptr =
        pc_count > 0 ? (request.point_charge_positions.data() + 3 * pc_begin) : nullptr;
    const double* pc_val_ptr =
        pc_count > 0 ? (request.point_charge_values.data() + pc_begin) : nullptr;
    const double* pc_gam_ptr =
        pc_count > 0 ? (request.point_charge_gammas.data() + pc_begin) : nullptr;
    const double* shift_ptr =
        request.shifts_enabled ? (request.atomic_potential_shifts.data() + atom_begin) : nullptr;
    const double* resp_ptr =
        request.response_enabled
            ? (request.charge_response_matrix.data() + request.charge_response_offsets[index])
            : nullptr;
    try {
      bool warm_used = false;
      bool warm_fallback = false;
      Gfn2SccDisposition disposition = Gfn2SccDisposition::kFreshRequested;
      owner.inference_statuses[index] = owner.systems[index]->infer(
          owner.backend, request.positions.data() + 3 * atom_begin, pc_pos_ptr, pc_val_ptr,
          pc_gam_ptr, shift_ptr, resp_ptr, job.options.flags, warm_requested, allow_fallback,
          update_checkpoint, reused, job.had_prior_topology, output, warm_used, warm_fallback,
          disposition, system_error);
      owner.warm_scc_state_used[index] = warm_used ? 1u : 0u;
      owner.warm_scc_fallback[index] = warm_fallback ? 1u : 0u;
      owner.scc_disposition[index] = disposition;
    } catch (const std::bad_alloc&) {
      owner.inference_statuses[index] = GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
      owner.task_failures[index] = TaskFailure::kAllocation;
      system_error.clear();
    } catch (const std::exception& exception) {
      owner.inference_statuses[index] = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      owner.task_failures[index] = TaskFailure::kException;
      try {
        system_error = exception.what();
      } catch (...) {
        system_error.clear();
      }
    } catch (...) {
      owner.inference_statuses[index] = GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      owner.task_failures[index] = TaskFailure::kUnknown;
      system_error.clear();
    }
  }
};

Gfn2CpuExecutionCache::Gfn2CpuExecutionCache(generativeqc::runtime::CpuIsa cpu_isa)
    : impl_(std::make_unique<Impl>(cpu_isa)) {}
Gfn2CpuExecutionCache::~Gfn2CpuExecutionCache() = default;

void Gfn2CpuExecutionCache::clear_warm_checkpoints() noexcept {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  for (auto& system : impl_->systems) {
    if (system) system->clear_warm_checkpoint();
  }
}

generativeqc_xtb_status_t execute_restricted_gfn2_cpu(
    Gfn2CpuExecutionCache& cache, const generativeqc_xtb_batch_t& batch,
    const generativeqc_xtb_compute_options_t& options, generativeqc_xtb_batch_result_t& result,
    std::string& error) {
  return execute_restricted_gfn2_cpu(cache, batch, options, nullptr, result, nullptr, error);
}

generativeqc_xtb_status_t execute_restricted_gfn2_cpu(
    Gfn2CpuExecutionCache& cache, const generativeqc_xtb_batch_t& batch,
    const generativeqc_xtb_compute_options_t& options, const Gfn2BatchExecutionControl* control,
    generativeqc_xtb_batch_result_t& result, Gfn2BatchExecutionTelemetry* telemetry,
    std::string& error) {
  const auto contract_status = validate_molecular_request(batch, options, error);
  if (contract_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return contract_status;
  const auto descriptor_status = validate_host_descriptors(batch, options, result, error);
  if (descriptor_status != GENERATIVEQC_XTB_STATUS_SUCCESS) return descriptor_status;
  const auto batch_count = static_cast<std::size_t>(batch.batch_size);
  if (control != nullptr &&
      ((!control->active_mask.empty() && control->active_mask.size() != batch_count) ||
       (!control->warm_start_mask.empty() && control->warm_start_mask.size() != batch_count) ||
       (!control->update_warm_mask.empty() && control->update_warm_mask.size() != batch_count))) {
    error = "CPU GFN2 warm/isolation control mask does not match batch_size";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }

  try {
    std::lock_guard<std::mutex> lock(cache.impl_->mutex);
    Gfn2CpuExecutionCache::Impl& implementation = *cache.impl_;
    stage_request(batch, implementation.request);
    generativeqc_xtb_status_t status =
        validate_host_numerics(implementation.request, control, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      return status;
    }
    make_system_keys(implementation.request, options, implementation.requested_keys);

    status = implementation.ensure_backend(error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      return status;
    }

    implementation.prepare_staging(options.flags);
    bool had_prior_topology = false;
    status =
        implementation.ensure_systems(implementation.requested_keys, had_prior_topology, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      return status;
    }

    Gfn2CpuExecutionCache::Impl::InferenceJob job{implementation, options, control,
                                                  had_prior_topology};
    for (std::size_t index = 0u; index < batch_count; ++index) {
      Gfn2CpuExecutionCache::Impl::infer_system(&job, index);
    }

    const HostRequest& request = implementation.request;
    for (std::int64_t system = 0; system < request.batch_size; ++system) {
      const std::size_t index = static_cast<std::size_t>(system);
      const std::int64_t atom_begin = request.atom_offsets[index];
      SystemOutput& output = implementation.outputs[index];
      status = implementation.inference_statuses[index];
      implementation.iterations[index] = output.iterations;
      const bool skipped =
          control != nullptr && !control->active_mask.empty() && control->active_mask[index] == 0u;
      if (skipped) {
        implementation.system_statuses[index] = GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
        continue;
      }
      if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) {
        if (status == GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED ||
            status == GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED) {
          implementation.system_statuses[index] = status;
          continue;
        }
        if (!implementation.system_errors[index].empty()) {
          error = implementation.system_errors[index];
        } else if (implementation.task_failures[index] ==
                   Gfn2CpuExecutionCache::Impl::TaskFailure::kAllocation) {
          error = "failed to allocate CPU GFN2 per-system inference state";
        } else if (implementation.task_failures[index] ==
                   Gfn2CpuExecutionCache::Impl::TaskFailure::kUnknown) {
          error = "unknown exception while executing a CPU GFN2 batch member";
        } else {
          error = "CPU GFN2 batch member failed without a diagnostic";
        }
        return status;
      }

      implementation.system_statuses[index] = GENERATIVEQC_XTB_STATUS_SUCCESS;
      implementation.converged[index] = 1u;
      if ((options.flags & GENERATIVEQC_XTB_COMPUTE_ENERGY) != 0u) {
        implementation.energies[index] = output.energy;
      }
      if ((options.flags & GENERATIVEQC_XTB_COMPUTE_FORCES) != 0u) {
        std::copy(output.forces.begin(), output.forces.end(),
                  implementation.forces.begin() + 3 * atom_begin);
      }
      if ((options.flags & GENERATIVEQC_XTB_COMPUTE_ATOMIC_CHARGES) != 0u) {
        std::copy(output.atomic_charges.begin(), output.atomic_charges.end(),
                  implementation.atomic_charges.begin() + atom_begin);
      }
      if ((options.flags & GENERATIVEQC_XTB_COMPUTE_POINT_CHARGE_FORCES) != 0u &&
          !output.point_forces.empty()) {
        const std::int64_t pc_begin = request.point_charge_offsets[index];
        std::copy(output.point_forces.begin(), output.point_forces.end(),
                  implementation.point_forces.begin() + 3 * pc_begin);
      }
    }

    if ((options.flags & GENERATIVEQC_XTB_COMPUTE_ENERGY) != 0u) {
      publish_to_c_buffer(implementation.energies, result.energies);
    }
    if ((options.flags & GENERATIVEQC_XTB_COMPUTE_FORCES) != 0u) {
      publish_to_c_buffer(implementation.forces, result.forces);
    }
    if ((options.flags & GENERATIVEQC_XTB_COMPUTE_ATOMIC_CHARGES) != 0u) {
      publish_to_c_buffer(implementation.atomic_charges, result.atomic_charges);
    }
    if ((options.flags & GENERATIVEQC_XTB_COMPUTE_POINT_CHARGE_FORCES) != 0u &&
        !implementation.point_forces.empty()) {
      publish_to_c_buffer(implementation.point_forces, result.point_charge_forces);
    }
    publish_to_c_buffer(implementation.iterations, result.scc_iterations);
    publish_to_c_buffer(implementation.converged, result.scc_converged);
    publish_to_c_buffer(implementation.system_statuses, result.per_system_status);
    result.flags = (request.shifts_enabled || request.response_enabled)
                       ? static_cast<std::uint32_t>(
                             GENERATIVEQC_XTB_RESULT_FORCES_EXCLUDE_EXTERNAL_OPERATOR_DERIVATIVES)
                       : 0u;
    if (telemetry != nullptr) {
      telemetry->workspace_reused = implementation.workspace_reused;
      telemetry->warm_scc_state_used = implementation.warm_scc_state_used;
      telemetry->warm_scc_fallback = implementation.warm_scc_fallback;
      telemetry->scc_disposition = implementation.scc_disposition;
    }
    error.clear();
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    error = "failed to allocate CPU GFN2 execution staging";
    return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
  }
}

generativeqc_xtb_status_t copy_restricted_gfn2_orbital_snapshot_cpu(
    Gfn2CpuExecutionCache& cache, Gfn2CpuOrbitalSnapshot& snapshot, std::string& error) {
  try {
    std::lock_guard<std::mutex> lock(cache.impl_->mutex);
    const auto& implementation = *cache.impl_;
    if (implementation.request.batch_size != 1 || implementation.systems.size() != 1u ||
        implementation.system_statuses.size() != 1u || implementation.converged.size() != 1u) {
      error = "GFN2 orbital snapshot requires one completed CPU system";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    if (implementation.system_statuses[0] != GENERATIVEQC_XTB_STATUS_SUCCESS ||
        implementation.converged[0] == 0u) {
      error = "GFN2 orbital snapshot requires a converged SCC state";
      return GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED;
    }

    const SystemExecution& system = *implementation.systems[0];
    const auto orbital_count64 = system.basis.total_orbitals;
    if (orbital_count64 <= 0 ||
        static_cast<std::uint64_t>(orbital_count64) > std::numeric_limits<std::size_t>::max()) {
      error = "GFN2 orbital snapshot has an invalid orbital count";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
    const std::size_t n = static_cast<std::size_t>(orbital_count64);
    if (n > std::numeric_limits<std::size_t>::max() / n ||
        n > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) / n ||
        n > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) / 2u) {
      error = "GFN2 orbital snapshot matrix dimensions overflow";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
    const std::size_t matrix_size = n * n;
    if (system.overlap.size() != matrix_size ||
        system.wavefunction_layout.coefficients.element_count !=
            static_cast<std::int64_t>(matrix_size) ||
        system.wavefunction_layout.occupations.element_count != static_cast<std::int64_t>(2u * n) ||
        system.wavefunction.coefficients == nullptr || system.wavefunction.occupations == nullptr) {
      error = "GFN2 orbital snapshot disagrees with the converged wavefunction layout";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }

    if (system.wavefunction_layout.electron_counts.size() != 1u ||
        system.wavefunction_layout.alpha_electron_counts.size() != 1u ||
        system.wavefunction_layout.beta_electron_counts.size() != 1u) {
      error = "GFN2 orbital snapshot is missing valence electron metadata";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }

    Gfn2CpuOrbitalSnapshot candidate;
    candidate.orbital_count = orbital_count64;
    candidate.electron_count = system.wavefunction_layout.electron_counts[0];
    candidate.alpha_electron_count = system.wavefunction_layout.alpha_electron_counts[0];
    candidate.beta_electron_count = system.wavefunction_layout.beta_electron_counts[0];
    candidate.shell_orbital_offsets = system.basis.shell_orbital_offsets;
    candidate.shell_primitive_offsets = system.basis.shell_primitive_offsets;
    candidate.shell_to_atom = system.basis.shell_to_atom;
    candidate.angular_momenta = system.basis.angular_momenta;
    candidate.primitive_exponents = system.basis.primitive_exponents;
    candidate.primitive_coefficients = system.basis.primitive_coefficients;
    candidate.overlap = system.overlap;
    candidate.coefficients.assign(system.wavefunction.coefficients,
                                  system.wavefunction.coefficients + matrix_size);
    candidate.occupations.assign(system.wavefunction.occupations,
                                 system.wavefunction.occupations + 2u * n);

    if (!std::isfinite(candidate.electron_count) ||
        !std::isfinite(candidate.alpha_electron_count) ||
        !std::isfinite(candidate.beta_electron_count) || !all_finite(candidate.overlap) ||
        !all_finite(candidate.coefficients) || !all_finite(candidate.occupations)) {
      error = "GFN2 converged orbital snapshot contains NaN or infinity";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
    snapshot = std::move(candidate);
    error.clear();
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    error = "failed to allocate GFN2 orbital snapshot";
    return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
  } catch (const std::length_error&) {
    error = "GFN2 orbital snapshot dimensions exceed host container limits";
    return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
  }
}

}  // namespace generativeqc::xtb::detail
