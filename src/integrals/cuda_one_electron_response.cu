#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <vector>

#include "dft/factorized_hessian_integral.hpp"
#include "dft/hessian_aot.hpp"
#include "integrals/cuda_one_electron_response.hpp"
#include "integrals/frozen_one_electron_centers.hpp"
#include "response/nuclear_integral_response.cuh"
#include "runtime/cuda_device_scope.hpp"

namespace generativeqc::integrals {
namespace {
namespace aot = dft::hessian_aot;
namespace ad = generativeqc_nuclear_integral_ad;

struct DeviceJob {
  CudaOneElectronShell first, second;
  long long atoms[3]{};
  // The admitted s/p/d/f exponents need two bits per axis. These private
  // descriptors repeat for every attracted shell pair and nuclear center.
  std::uint8_t powers[16][2]{};
  unsigned components{}, centers{}, family{};
  unsigned first_cartesian_component_plus_one{};
};
struct Job {
  const aot::Program* program{};
  DeviceJob device;
  std::size_t radials{};
};
struct ParallelTask {
  std::size_t job{}, begin{}, count{}, records{}, raw{}, projected{}, candidate{};
};
struct BatchRun {
  const aot::Program* program{};
  std::size_t first{}, count{};
};
struct Layout {
  std::size_t bytes{}, matrix{}, basis_elements{}, descriptors{}, shells{}, records{}, raw{},
      projected{}, candidates{}, status{}, radial_records{};
  std::uint64_t components{}, projections{};
  std::size_t parallel_begin{}, parallel_descriptors{}, parallel_direction{}, parallel_weights{},
      batch_inputs{}, collect_offsets{}, collect_tasks{};
  std::size_t frozen_indices{}, frozen_inputs{};
  std::vector<ParallelTask> tasks;
  std::vector<std::size_t> owner_offsets;
  std::vector<std::uint32_t> owner_tasks;
  bool compact_records{};
};

bool multiply(std::size_t first, std::size_t second, std::size_t& result) {
  if (second && first > SIZE_MAX / second) return false;
  result = first * second;
  return true;
}
bool add(std::size_t& value, std::size_t term) {
  if (term > SIZE_MAX - value) return false;
  value += term;
  return true;
}
template <std::size_t alignment = 256>
bool append(Layout& plan, std::size_t count, std::size_t width, std::size_t& offset) {
  std::size_t bytes{};
  if (!multiply(count, width, bytes) || bytes > SIZE_MAX - (alignment - 1) ||
      plan.bytes > SIZE_MAX - bytes - (alignment - 1))
    return false;
  offset = plan.bytes;
  plan.bytes = (plan.bytes + bytes + alignment - 1) / alignment * alignment;
  return true;
}
unsigned cartesian_count(unsigned angular) { return (angular + 1) * (angular + 2) / 2; }
struct CartesianPowers {
  unsigned x_power{}, y_power{}, z_power{};
};
__host__ __device__ CartesianPowers powers(unsigned angular, unsigned component) {
  for (unsigned first = angular + 1; first-- > 0;)
    for (unsigned second = angular - first + 1; second-- > 0;)
      if (!component--) return {first, second, angular - first - second};
  return {};
}

std::uint8_t pack_powers(CartesianPowers axis) {
  return static_cast<std::uint8_t>(axis.x_power | (axis.y_power << 2) | (axis.z_power << 4));
}

/** A contiguous Cartesian block can index the generated component directly.
 * Zero retains the general expansion for noncontiguous program inventories. */
unsigned first_cartesian_component(const aot::Program& program, bool monomials) {
  if (!monomials) return 0;
  const unsigned first = program.components.front();
  for (std::size_t index = 0; index < program.components.size(); ++index)
    if (program.components[index] != first + index) return 0;
  return first + 1;
}

std::size_t projected_pairs(const CudaOneElectronShell& first, const CudaOneElectronShell& second,
                            unsigned cartesian_begin) {
  return cartesian_begin ? 1 : first.ao_count * second.ao_count;
}

// This is integer package admission, not numerical integral construction. Every
// ordered shell pair is explicit so no bra/ket or coincident-center convention
// is inferred by the native scheduler.
cudaError_t schedule(const CudaOneElectronShape& shape,
                     std::span<const CudaOneElectronShell> shells,
                     const CudaOneElectronOptions& options, Layout& plan, std::vector<Job>& jobs,
                     bool materialize_scalar = true,
                     CudaOneElectronAdmissionLimit* limit = nullptr) {
  if (!shape.atoms || !shape.primitives || !shape.nao || shells.empty() ||
      shape.atoms > static_cast<std::size_t>(std::numeric_limits<long long>::max()) / 3 ||
      !options.radial_tile || options.radial_tile > 64 || !options.max_jobs ||
      options.parallel_streams > 32 || !std::isfinite(options.symmetry_absolute_tolerance) ||
      options.symmetry_absolute_tolerance < 0 ||
      !std::isfinite(options.symmetry_relative_tolerance) ||
      options.symmetry_relative_tolerance < 0 || !multiply(shape.nao, shape.nao, plan.matrix) ||
      !multiply(shape.atoms, 3, plan.basis_elements))
    return cudaErrorInvalidValue;
  std::size_t count{};
  if (!multiply(shape.primitives, 2, count) || !add(plan.basis_elements, count) ||
      !multiply(shape.nao, 16, count) || !add(plan.basis_elements, count) ||
      plan.basis_elements > SIZE_MAX / sizeof(double))
    return cudaErrorInvalidValue;
  std::size_t primitive_begin{}, ao_begin{};
  std::array<std::size_t, 4> shell_counts{};
  for (const auto& shell : shells) {
    if (shell.atom >= shape.atoms || shell.angular > 3 || !shell.primitive_count ||
        shell.primitive_begin != primitive_begin || shell.ao_begin != ao_begin ||
        (shell.ao_count != cartesian_count(shell.angular) &&
         (options.cartesian_monomials || shell.ao_count != 2 * shell.angular + 1)) ||
        !add(primitive_begin, shell.primitive_count) || !add(ao_begin, shell.ao_count) ||
        primitive_begin > shape.primitives || ao_begin > shape.nao)
      return cudaErrorInvalidValue;
    ++shell_counts[shell.angular];
  }
  if (primitive_begin != shape.primitives || ao_begin != shape.nao) return cudaErrorInvalidValue;

  constexpr std::array families{"overlap", "kinetic", "nuclear_attraction"};
  std::array<std::vector<const aot::Program*>, 48> closure;
  for (unsigned family = 0; family < 3; ++family)
    for (unsigned first = 0; first < 4; ++first)
      for (unsigned second = 0; second < 4; ++second) {
        if (!shell_counts[first] || !shell_counts[second]) continue;
        std::array<bool, 100> covered{};
        const auto components = cartesian_count(first) * cartesian_count(second);
        auto& selected = closure[16 * family + 4 * first + second];
        for (const auto& program : aot::programs()) {
          const auto& signature = program.signature;
          if (program.kind != aot::Kind::integral || signature.family != families[family] ||
              signature.angular.size() != 2 || signature.angular[0] != first ||
              signature.angular[1] != second || signature.radial != "full_range")
            continue;
          const auto centers = family == 2 ? 3U : 2U;
          if (signature.omega != 0 || !program.integral || program.centers != centers ||
              program.record_stride != 3 + 3 * centers || program.outputs != 1 + 6 * centers ||
              program.components.empty() || program.components.size() > 16)
            return cudaErrorNotSupported;
          for (const auto component : program.components) {
            if (component >= components || covered[component]) return cudaErrorNotSupported;
            covered[component] = true;
          }
          selected.push_back(&program);
        }
        for (unsigned component = 0; component < components; ++component)
          if (!covered[component]) return cudaErrorNotSupported;
      }
  // Count attraction centers and angular classes by multiplicity so an
  // oversized arena is rejected before even traversing all shell pairs.
  std::size_t job_count{};
  for (unsigned family = 0; family < 3; ++family)
    for (unsigned first = 0; first < 4; ++first)
      for (unsigned second = 0; second < 4; ++second) {
        const auto programs = closure[16 * family + 4 * first + second].size();
        if (programs &&
            (!multiply(shell_counts[first], shell_counts[second], count) ||
             !multiply(count, programs, count) ||
             !multiply(count, family == 2 ? shape.atoms : 1, count) || !add(job_count, count)))
          return cudaErrorInvalidValue;
      }
  const auto exceeds = [&](const char* resource, std::size_t required, std::size_t maximum) {
    if (required <= maximum) return false;
    if (limit) *limit = {resource, required, maximum};
    return true;
  };
  if (exceeds("ordered jobs", job_count, options.max_jobs)) return cudaErrorInvalidValue;
  std::size_t candidates{};
  if (!multiply(plan.matrix, 4, candidates) || !multiply(shape.atoms, 6, count) ||
      !add(candidates, count) || !append(plan, job_count, sizeof(DeviceJob), plan.descriptors) ||
      !append(plan, shells.size(), sizeof(CudaOneElectronShell), plan.shells) ||
      !append(plan, options.radial_tile * 12, sizeof(double), plan.records) ||
      !append(plan, 16 * 19, sizeof(double), plan.raw) ||
      !append(plan, 2 * 100 * 9, sizeof(double), plan.projected) ||
      !append(plan, candidates, sizeof(double), plan.candidates) ||
      !append(plan, 1, sizeof(int), plan.status) ||
      exceeds("scalar workspace bytes", plan.bytes, options.max_workspace_bytes))
    return cudaErrorInvalidValue;
  const auto visit_shell_programs = [&](auto&& visit) {
    for (unsigned family = 0; family < 3; ++family)
      for (const auto& first : shells)
        for (const auto& second : shells) {
          std::size_t radials{};
          if (!multiply(first.primitive_count, second.primitive_count, radials)) return false;
          const auto copies = family == 2 ? shape.atoms : 1;
          for (const auto* program : closure[16 * family + 4 * first.angular + second.angular])
            if (!visit(family, first, second, program, radials, copies)) return false;
        }
    return true;
  };
  if (!visit_shell_programs([&](unsigned, const auto& first, const auto& second,
                                const auto* program, std::size_t radials, std::size_t copies) {
        const auto cartesian_begin =
            first_cartesian_component(*program, options.cartesian_monomials);
        return multiply(radials, program->components.size(), count) &&
               multiply(count, copies, count) && add(plan.components, count) &&
               multiply(projected_pairs(first, second, cartesian_begin), program->components.size(),
                        count) &&
               multiply(count, (radials - 1) / options.radial_tile + 1, count) &&
               multiply(count, 9, count) && multiply(count, copies, count) &&
               add(plan.projections, count) && multiply(radials, copies, count) &&
               add(plan.radial_records, count);
      }) ||
      exceeds("primitive component evaluations", plan.components,
              options.max_primitive_component_evaluations) ||
      exceeds("projection terms", plan.projections, options.max_projection_terms))
    return cudaErrorInvalidValue;
  const bool parallel_possible =
      options.parallel_streams && options.max_parallel_workspace_bytes &&
      job_count <= options.max_parallel_tasks &&
      job_count <= (options.max_workspace_bytes - plan.bytes) / sizeof(ParallelTask) &&
      job_count <= options.max_parallel_workspace_bytes / sizeof(ParallelTask);
  if (!materialize_scalar && !parallel_possible) return cudaSuccess;
  if (!visit_shell_programs([&](unsigned family, const auto& first, const auto& second,
                                const auto* program, std::size_t radials, std::size_t copies) {
        Job job{program, {}, radials};
        job.device.first = first;
        job.device.second = second;
        job.device.atoms[0] = first.atom;
        job.device.atoms[1] = second.atom;
        job.device.components = program->components.size();
        job.device.centers = program->centers;
        job.device.family = family;
        job.device.first_cartesian_component_plus_one =
            first_cartesian_component(*program, options.cartesian_monomials);
        for (unsigned component = 0; component < job.device.components; ++component) {
          const auto flat = program->components[component];
          const auto width = cartesian_count(second.angular);
          job.device.powers[component][0] = pack_powers(powers(first.angular, flat / width));
          job.device.powers[component][1] = pack_powers(powers(second.angular, flat % width));
        }
        for (std::size_t atom = 0; atom < copies; ++atom) {
          job.device.atoms[2] = atom;
          jobs.push_back(job);
        }
        return true;
      }))
    return cudaErrorInvalidValue;
  if (!parallel_possible) return cudaSuccess;
  // Host metadata is optional too: allocation failure must retain the already
  // validated scalar schedule, not change an admitted request into OOM.
  const bool batchable = std::all_of(jobs.begin(), jobs.end(), [](const auto& job) {
    return job.program->integral_batch != nullptr;
  });
  const auto admit_parallel = [&](bool compact_records) {
    Layout parallel = plan;
    parallel.parallel_begin = plan.bytes;
    parallel.compact_records = compact_records;
    for (std::size_t index = 0; index < jobs.size(); ++index) {
      const auto& job = jobs[index];
      for (std::size_t begin = 0; begin < job.radials;) {
        if (parallel.tasks.size() == options.max_parallel_tasks) return false;
        ParallelTask task{index, begin, std::min(options.radial_tile, job.radials - begin)};
        const auto pairs = job.device.first.ao_count * job.device.second.ao_count;
        // Each task publishes just its shell block and motion, not four
        // mostly empty AO matrices. The global fold still owns summation order.
        // The leaf ABI reads and writes scalar doubles. Cache-line-align the
        // whole payload, not every small field of every independent task.
        const auto stride = compact_records ? 3 : job.program->record_stride;
        if (!append<alignof(double)>(parallel, task.count * stride, sizeof(double), task.records) ||
            !append<alignof(double)>(parallel,
                                     job.program->components.size() * job.program->outputs,
                                     sizeof(double), task.raw) ||
            !append<alignof(double)>(parallel, 6 * pairs * job.device.centers, sizeof(double),
                                     task.projected) ||
            !append<alignof(double)>(parallel, 2 * pairs, sizeof(double), task.candidate))
          return false;
        parallel.tasks.push_back(task);
        begin += task.count;
        if (parallel.bytes - plan.bytes > options.max_parallel_workspace_bytes ||
            parallel.bytes > options.max_workspace_bytes)
          return false;
      }
    }
    if (!append(parallel, 0, 1, parallel.parallel_descriptors) ||
        !append(parallel, parallel.tasks.size(), sizeof(ParallelTask),
                parallel.parallel_descriptors) ||
        !append(parallel, 3 * shape.atoms, sizeof(double), parallel.parallel_direction) ||
        !append(parallel, 4 * plan.matrix, sizeof(double), parallel.parallel_weights) ||
        parallel.bytes - plan.bytes > options.max_parallel_workspace_bytes ||
        parallel.bytes > options.max_workspace_bytes)
      return false;
    if (batchable) {
      Layout batch;
      batch.bytes = parallel.bytes;
      if (append(batch, parallel.tasks.size(), sizeof(aot::FactorizedIntegralBatch),
                 parallel.batch_inputs) &&
          batch.bytes - plan.bytes <= options.max_parallel_workspace_bytes &&
          batch.bytes <= options.max_workspace_bytes)
        parallel.bytes = batch.bytes;
      else
        parallel.batch_inputs = 0;
    }
    if (compact_records && !parallel.batch_inputs) return false;
    if (parallel.batch_inputs && parallel.tasks.size() <= UINT32_MAX) {
      // Value and tangent panels share incidence. Insert in task order so
      // skipping zero slots does not reorder any numerical contribution.
      std::vector<std::vector<std::uint32_t>> owners(2 * plan.matrix + shape.atoms);
      for (std::size_t index = 0; index < parallel.tasks.size(); ++index) {
        const auto& job = jobs[parallel.tasks[index].job].device;
        const auto panel = job.family ? 0 : plan.matrix;
        for (std::size_t row = job.first.ao_begin; row < job.first.ao_begin + job.first.ao_count;
             ++row)
          for (std::size_t column = job.second.ao_begin;
               column < job.second.ao_begin + job.second.ao_count; ++column)
            owners[panel + row * shape.nao + column].push_back(static_cast<std::uint32_t>(index));
        for (unsigned center = 0; center < job.centers; ++center) {
          auto& owner = owners[2 * plan.matrix + job.atoms[center]];
          if (owner.empty() || owner.back() != index)
            owner.push_back(static_cast<std::uint32_t>(index));
        }
      }
      for (const auto& owner : owners) {
        parallel.owner_offsets.push_back(parallel.owner_tasks.size());
        parallel.owner_tasks.insert(parallel.owner_tasks.end(), owner.begin(), owner.end());
      }
      parallel.owner_offsets.push_back(parallel.owner_tasks.size());
      Layout collection;
      collection.bytes = parallel.bytes;
      if (append(collection, parallel.owner_offsets.size(), sizeof(std::size_t),
                 parallel.collect_offsets) &&
          append(collection, parallel.owner_tasks.size(), sizeof(std::uint32_t),
                 parallel.collect_tasks) &&
          collection.bytes - plan.bytes <= options.max_parallel_workspace_bytes &&
          collection.bytes <= options.max_workspace_bytes) {
        parallel.bytes = collection.bytes;
        std::size_t maximum{};
        const auto atom_owners = parallel.owner_offsets.data() + 2 * plan.matrix;
        for (std::size_t atom = 0; atom < shape.atoms; ++atom)
          maximum = std::max(maximum, atom_owners[atom + 1] - atom_owners[atom]);
        collection.bytes = parallel.bytes;
        if (append(collection, atom_owners[shape.atoms] - atom_owners[0], sizeof(std::uint32_t),
                   parallel.frozen_indices) &&
            append(collection, std::min<std::size_t>(maximum, 65535),
                   sizeof(aot::FactorizedIntegralBatch), parallel.frozen_inputs) &&
            collection.bytes - plan.bytes <= options.max_parallel_workspace_bytes &&
            collection.bytes <= options.max_workspace_bytes) {
          parallel.bytes = collection.bytes;
        } else {
          parallel.frozen_indices = parallel.frozen_inputs = 0;
        }
      } else {
        parallel.collect_offsets = parallel.collect_tasks = 0;
        parallel.owner_offsets.clear();
        parallel.owner_tasks.clear();
      }
    }
    plan = std::move(parallel);
    return true;
  };
  try {
    // Complete records remain available to the graph route. A packed record
    // is only executable through its generated coordinate-borrowing batch.
    if (!batchable || !admit_parallel(true)) admit_parallel(false);
  } catch (const std::bad_alloc&) {
    return cudaSuccess;
  }
  return cudaSuccess;
}

unsigned blocks(std::size_t count) { return std::min<std::size_t>((count - 1) / 128 + 1, 65535); }
bool disjoint(const void* first, std::size_t first_bytes, const void* second,
              std::size_t second_bytes) {
  if (!first || !second) return false;
  const auto left = reinterpret_cast<std::uintptr_t>(first);
  const auto right = reinterpret_cast<std::uintptr_t>(second);
  return left <= right ? right - left >= first_bytes : left - right >= second_bytes;
}
cudaError_t device_buffer(const void* pointer, int device) {
  if (!pointer || reinterpret_cast<std::uintptr_t>(pointer) % alignof(double))
    return cudaErrorInvalidValue;
  cudaPointerAttributes attributes{};
  const auto error = cudaPointerGetAttributes(&attributes, pointer);
  if (error != cudaSuccess) return error;
  return attributes.type == cudaMemoryTypeDevice && attributes.device == device
             ? cudaSuccess
             : cudaErrorInvalidValue;
}
cudaError_t drain(cudaError_t error, cudaStream_t stream) {
  const auto completed = cudaStreamSynchronize(stream);
  return error == cudaSuccess ? completed : error;
}
cudaError_t gate(int* status, cudaStream_t stream) {
  int failed{};
  auto error = cudaMemcpyAsync(&failed, status, sizeof(failed), cudaMemcpyDeviceToHost, stream);
  error = drain(error, stream);
  return error == cudaSuccess && failed ? cudaErrorInvalidValue : error;
}
__global__ void accumulate_failure(const int* status, int* transaction_status) {
  if (*status) atomicOr(transaction_status, 1);
}
__global__ void copy_private_panel(const double* candidate, double* output, std::size_t count,
                                   const int* status) {
  if (*status) return;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    output[index] = candidate[index];
}
__global__ void finite_values(const double* values, std::size_t count, int* status) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    if (!isfinite(values[index])) atomicExch(status, 1);
}
__global__ void validate_basis(CudaOneElectronShape shape, const CudaOneElectronShell* shells,
                               std::size_t count, const double* basis, const double* charges,
                               bool cartesian_monomials, int* status) {
  const auto* primitives = basis + 3 * shape.atoms;
  const auto* records = primitives + 2 * shape.primitives;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < max(max(count, shape.primitives), shape.atoms);
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    if (index < shape.atoms && !(charges[index] >= 0)) atomicExch(status, 1);
    if (index < shape.primitives && !(primitives[2 * index] > 0)) atomicExch(status, 1);
    if (index >= count) continue;
    const auto shell = shells[index];
    for (std::size_t orbital = 0; orbital < shell.ao_count; ++orbital) {
      const auto* record = records + 16 * (shell.ao_begin + orbital);
      if (record[0] != shell.atom || record[1] != shell.primitive_begin ||
          record[2] != shell.primitive_count || !isfinite(record[3]) || record[3] < 1 ||
          record[3] > 3 || floor(record[3]) != record[3]) {
        atomicExch(status, 1);
        continue;
      }
      for (unsigned term = 0; term < static_cast<unsigned>(record[3]); ++term) {
        double degree{};
        for (unsigned axis = 0; axis < 3; ++axis) {
          const auto power = record[4 + 4 * term + axis];
          if (!isfinite(power) || power < 0 || power > 3 || floor(power) != power)
            atomicExch(status, 1);
          degree += power;
        }
        if (degree != shell.angular) atomicExch(status, 1);
      }
      if (cartesian_monomials) {
        const auto expected = powers(shell.angular, orbital);
        if (record[3] != 1 || record[4] != expected.x_power || record[5] != expected.y_power ||
            record[6] != expected.z_power)
          atomicExch(status, 1);
      }
    }
  }
}
__global__ void symmetric(const double* values, std::size_t nao, double absolute, double relative,
                          int* status) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < nao * nao;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    const auto value = values[index], other = values[(index % nao) * nao + index / nao];
    if (!isfinite(value) || !isfinite(other) ||
        fabs(value - other) > absolute + relative * fmax(fabs(value), fabs(other)))
      atomicExch(status, 1);
  }
}
__device__ void fill_records(CudaOneElectronShape shape, const DeviceJob* job, const double* basis,
                             const double* charges, std::size_t begin, std::size_t count,
                             double* records, int* status, bool compact = false) {
  if (atomicAdd(status, 0)) return;
  const auto* primitives = basis + 3 * shape.atoms;
  const auto stride = compact ? 3 : 3 + 3 * job->centers;
  for (std::size_t index = threadIdx.x; index < count; index += blockDim.x) {
    const auto radial = begin + index;
    const auto first = job->first.primitive_begin + radial / job->second.primitive_count;
    const auto second = job->second.primitive_begin + radial % job->second.primitive_count;
    auto* record = records + index * stride;
    record[0] = primitives[2 * first];
    record[1] = primitives[2 * second];
    if (!compact)
      for (unsigned center = 0; center < job->centers; ++center)
        for (unsigned axis = 0; axis < 3; ++axis)
          record[2 + 3 * center + axis] = basis[3 * job->atoms[center] + axis];
    auto scale = primitives[2 * first + 1] * primitives[2 * second + 1];
    if (job->family == 2) scale *= charges[job->atoms[2]];
    if (!isfinite(scale)) {
      atomicExch(status, 1);
      scale = 0;
    }
    record[stride - 1] = scale;
  }
}
__global__ void build_records(CudaOneElectronShape shape, const DeviceJob* job, const double* basis,
                              const double* charges, std::size_t begin, std::size_t count,
                              double* records, int* status) {
  fill_records(shape, job, basis, charges, begin, count, records, status);
}
__global__ void build_batch_records(CudaOneElectronShape shape, const DeviceJob* jobs,
                                    const ParallelTask* tasks, std::size_t count,
                                    const double* basis, const double* charges, char* base,
                                    int* status, bool compact) {
  for (std::size_t index = blockIdx.x; index < count; index += gridDim.x) {
    const auto& task = tasks[index];
    fill_records(shape, jobs + task.job, basis, charges, task.begin, task.count,
                 reinterpret_cast<double*>(base + task.records), status, compact);
  }
}
__device__ double coefficient(const double* record, std::uint8_t powers) {
  const double x = powers & 3, y = (powers >> 2) & 3, z = (powers >> 4) & 3;
  double result{};
  for (unsigned term = 0; term < static_cast<unsigned>(record[3]); ++term)
    if (record[4 + 4 * term] == x && record[5 + 4 * term] == y && record[6 + 4 * term] == z)
      result += record[7 + 4 * term];
  return result;
}
__device__ void project_task(CudaOneElectronShape shape, const DeviceJob* job, const double* basis,
                             const double* direction, CudaOneElectronWeights weights,
                             const double* raw, double* candidate, double* projected, int* status,
                             bool compact) {
  if (atomicAdd(status, 0)) return;
  const auto pair = threadIdx.x;
  const auto pairs = job->first.ao_count * job->second.ao_count;
  if (pair >= pairs) return;
  const auto first = job->first.ao_begin + pair / job->second.ao_count;
  const auto second = job->second.ao_begin + pair % job->second.ao_count;
  const auto index = first * shape.nao + second;
  const auto* aos = basis + 3 * shape.atoms + 2 * shape.primitives;
  const auto weight = job->family ? weights.core[index] : weights.overlap[index];
  const auto delta_weight =
      job->family ? weights.core_direction[index] : weights.overlap_direction[index];
  const auto coordinates = 3 * job->centers;
  double value{}, motion{}, gradient[9]{}, hvp[9]{};
  const auto cartesian_begin = job->first_cartesian_component_plus_one;
  const unsigned local = cartesian_begin ? pair + 1 - cartesian_begin : 0;
  const unsigned end = cartesian_begin ? local + (local < job->components) : job->components;
  for (unsigned component = local; component < end; ++component) {
    // AoBasis owns both Cartesian normalization and spherical expansion. Raw
    // primitive coefficients therefore must not apply either a second time.
    const auto projection = cartesian_begin
                                ? aos[16 * first + 7] * aos[16 * second + 7]
                                : coefficient(aos + 16 * first, job->powers[component][0]) *
                                      coefficient(aos + 16 * second, job->powers[component][1]);
    const auto* integral = raw + component * (1 + 2 * coordinates);
    for (unsigned coordinate = 0; coordinate < coordinates; ++coordinate) {
      double result[4];
      if (!ad::contract(integral[0], integral[1 + coordinate],
                        integral[1 + coordinates + coordinate], weight, delta_weight, projection,
                        direction[3 * job->atoms[coordinate / 3] + coordinate % 3], result))
        atomicExch(status, 1);
      if (!coordinate) value += result[0];
      motion += result[1];
      gradient[coordinate] += result[2];
      hvp[coordinate] += result[3];
    }
  }
  if (compact) {
    candidate[pair] = value;
    candidate[pairs + pair] = motion;
  } else {
    const auto matrix = shape.nao * shape.nao;
    const auto panel = job->family ? 0 : 1;
    candidate[panel * matrix + index] += value;
    candidate[(panel + 2) * matrix + index] += motion;
  }
  for (unsigned coordinate = 0; coordinate < coordinates; ++coordinate) {
    projected[pair * coordinates + coordinate] = gradient[coordinate];
    projected[(pairs + pair) * coordinates + coordinate] = hvp[coordinate];
  }
}
__global__ void project(CudaOneElectronShape shape, const DeviceJob* job, const double* basis,
                        const double* direction, CudaOneElectronWeights weights, const double* raw,
                        double* candidate, double* projected, int* status, bool compact) {
  project_task(shape, job, basis, direction, weights, raw, candidate, projected, status, compact);
}
__global__ void project_batch(CudaOneElectronShape shape, const DeviceJob* jobs,
                              const ParallelTask* tasks, std::size_t count, const double* basis,
                              const double* direction, CudaOneElectronWeights weights, char* base,
                              long long frozen_atom, const std::uint32_t* selected, int* status) {
  for (std::size_t index = blockIdx.x; index < count; index += gridDim.x) {
    const auto& task = tasks[selected ? selected[index] : index];
    const auto* job = jobs + task.job;
    if (!frozen_one_electron_active(job->atoms, job->centers, frozen_atom)) {
      const auto pairs = job->first.ao_count * job->second.ao_count;
      auto* candidate = reinterpret_cast<double*>(base + task.candidate);
      auto* projected = reinterpret_cast<double*>(base + task.projected);
      for (auto offset = std::size_t(threadIdx.x); offset < 2 * pairs; offset += blockDim.x)
        candidate[offset] = 0;
      for (auto offset = std::size_t(threadIdx.x); offset < 6 * pairs * job->centers;
           offset += blockDim.x)
        projected[offset] = 0;
      continue;
    }
    project_task(shape, job, basis, direction, weights,
                 reinterpret_cast<const double*>(base + task.raw),
                 reinterpret_cast<double*>(base + task.candidate),
                 reinterpret_cast<double*>(base + task.projected), status, true);
  }
}

__global__ void gather_frozen_batches(const aot::FactorizedIntegralBatch* inputs,
                                      const std::uint32_t* indices, std::size_t count,
                                      aot::FactorizedIntegralBatch* gathered) {
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x; index < count;
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x)
    gathered[index] = inputs[indices[index]];
}

/** The selected-column hint is valid only for the exact unit motion and
 * stationary weights. Reject mismatches before publishing any private panel. */
__global__ void validate_frozen_column(const double* direction, std::size_t coordinates,
                                       std::size_t column, CudaOneElectronWeights weights,
                                       std::size_t matrix, int* status) {
  for (auto index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       index < max(coordinates, matrix); index += std::size_t(gridDim.x) * blockDim.x) {
    if ((index < coordinates && direction[index] != static_cast<double>(index == column)) ||
        (index < matrix &&
         (weights.core_direction[index] != 0 || weights.overlap_direction[index] != 0)))
      atomicExch(status, 1);
  }
}
__global__ void scatter(const DeviceJob* job, std::size_t atoms, const double* projected,
                        double* vectors, int* status) {
  if (atomicAdd(status, 0)) return;
  const auto axis = threadIdx.x;
  if (axis >= 3) return;
  const auto pairs = job->first.ao_count * job->second.ao_count;
  const auto coordinates = 3 * job->centers;
  // One lane owns each Cartesian axis. Fixed-order pair/center reductions also
  // retain repeated mathematical centers mapping to the same physical atom.
  for (unsigned center = 0; center < job->centers; ++center) {
    double gradient{}, hvp{};
    for (std::size_t pair = 0; pair < pairs; ++pair) {
      gradient += projected[pair * coordinates + 3 * center + axis];
      hvp += projected[(pairs + pair) * coordinates + 3 * center + axis];
    }
    vectors[3 * job->atoms[center] + axis] += gradient;
    vectors[3 * (atoms + job->atoms[center]) + axis] += hvp;
  }
}

template <bool separate_vectors>
__global__ void collect_parallel(CudaOneElectronShape shape, const DeviceJob* jobs,
                                 const ParallelTask* tasks, std::size_t count, const char* base,
                                 const std::size_t* offsets, const std::uint32_t* owners,
                                 double* candidate, long long selected_atom, int* status) {
  if (atomicAdd(status, 0)) return;
  const auto matrix = shape.nao * shape.nao;
  for (std::size_t index = blockIdx.x * blockDim.x + threadIdx.x;
       index < 4 * matrix + (separate_vectors ? 0 : 3 * shape.atoms);
       index += static_cast<std::size_t>(blockDim.x) * gridDim.x) {
    double value{}, motion{};
    const auto owner =
        index < 4 * matrix ? index % (2 * matrix) : 2 * matrix + (index - 4 * matrix) / 3;
    const auto begin = offsets ? offsets[owner] : 0;
    const auto end = offsets ? offsets[owner + 1] : count;
    if (index < 4 * matrix) {
      const auto row = index % matrix / shape.nao, column = index % shape.nao;
      const auto panel = index / matrix;
      for (std::size_t position = begin; position < end; ++position) {
        const auto& task = tasks[owners ? owners[position] : position];
        const auto& job = jobs[task.job];
        if (!frozen_one_electron_active(job.atoms, job.centers, selected_atom)) continue;
        // Sparse ownership already establishes membership. A plan without
        // that optional index scans tasks in order and checks the shell block.
        if (!owners &&
            ((job.family ? 0U : 1U) != panel % 2 || row < job.first.ao_begin ||
             row >= job.first.ao_begin + job.first.ao_count || column < job.second.ao_begin ||
             column >= job.second.ao_begin + job.second.ao_count))
          continue;
        const auto local =
            (row - job.first.ao_begin) * job.second.ao_count + column - job.second.ao_begin;
        const auto offset = panel >= 2 ? job.first.ao_count * job.second.ao_count : 0;
        value += reinterpret_cast<const double*>(base + task.candidate)[offset + local];
      }
    } else {
      const auto coordinate = index - 4 * matrix;
      for (std::size_t position = begin; position < end; ++position) {
        const auto task = owners ? owners[position] : position;
        const auto& job = jobs[tasks[task].job];
        const auto pairs = job.first.ao_count * job.second.ao_count;
        const auto coordinates = 3 * job.centers;
        const auto* projected = reinterpret_cast<const double*>(base + tasks[task].projected);
        for (unsigned center = 0; center < job.centers; ++center) {
          if (static_cast<std::size_t>(job.atoms[center]) != coordinate / 3) continue;
          double gradient{}, hvp{};
          for (std::size_t pair = 0; pair < pairs; ++pair) {
            gradient += projected[pair * coordinates + 3 * center + coordinate % 3];
            hvp += projected[(pairs + pair) * coordinates + 3 * center + coordinate % 3];
          }
          value += gradient;
          motion += hvp;
        }
      }
      candidate[index + 3 * shape.atoms] = motion;
    }
    candidate[index] = value;
  }
}

// Sparse ownership gives each coordinate block just its own tasks. The old
// collection assigned the entire list (including all attracted shell pairs)
// to one lane. Keep each task's center and AO sum intact, and parallelize only
// the final FP64 fold across tasks. The unindexed fallback remains ordered.
__global__ void collect_sparse_vectors(CudaOneElectronShape shape, const DeviceJob* jobs,
                                       const ParallelTask* tasks, const char* base,
                                       const std::size_t* offsets, const std::uint32_t* owners,
                                       double* candidate, long long selected_atom, int* status) {
  if (atomicAdd(status, 0)) return;
  constexpr unsigned warps = 4;
  __shared__ double gradients[warps], motions[warps];
  const auto coordinates = 3 * shape.atoms;
  const auto lane = threadIdx.x % 32;
  for (std::size_t coordinate = blockIdx.x; coordinate < coordinates; coordinate += gridDim.x) {
    const auto atom = coordinate / 3;
    const auto axis = coordinate % 3;
    double gradient{}, motion{};
    for (auto position = offsets[atom] + threadIdx.x; position < offsets[atom + 1];
         position += blockDim.x) {
      const auto& task = tasks[owners[position]];
      const auto& job = jobs[task.job];
      if (!frozen_one_electron_active(job.atoms, job.centers, selected_atom)) continue;
      const auto pairs = job.first.ao_count * job.second.ao_count;
      const auto center_components = 3 * job.centers;
      const auto* projected = reinterpret_cast<const double*>(base + task.projected);
      for (unsigned center = 0; center < job.centers; ++center) {
        if (static_cast<std::size_t>(job.atoms[center]) != atom) continue;
        double partial{}, tangent{};
        for (std::size_t pair = 0; pair < pairs; ++pair) {
          const auto index = pair * center_components + 3 * center + axis;
          partial += projected[index];
          tangent += projected[pairs * center_components + index];
        }
        gradient += partial;
        motion += tangent;
      }
    }
    for (unsigned stride = 16; stride; stride /= 2) {
      gradient += __shfl_down_sync(0xffffffffU, gradient, stride);
      motion += __shfl_down_sync(0xffffffffU, motion, stride);
    }
    if (lane == 0) {
      gradients[threadIdx.x / 32] = gradient;
      motions[threadIdx.x / 32] = motion;
    }
    __syncthreads();
    if (!threadIdx.x) {
      candidate[coordinate] = gradients[0] + gradients[1] + gradients[2] + gradients[3];
      candidate[coordinates + coordinate] = motions[0] + motions[1] + motions[2] + motions[3];
    }
    __syncthreads();
  }
}
}  // namespace

struct CudaOneElectronResponse::Impl {
  CudaOneElectronShape shape;
  CudaOneElectronOptions options;
  CudaOneElectronReference reference;
  CudaOneElectronWork work;
  Layout plan;
  std::vector<Job> jobs;
  void* workspace{};
  bool ready{};
  cudaGraph_t graph{};
  cudaGraphExec_t replay{};
  std::vector<cudaStream_t> workers;
  std::vector<cudaEvent_t> events;
  std::vector<BatchRun> batch_runs;
  std::vector<std::vector<BatchRun>> frozen_runs;

  cudaError_t prepare_batches() {
    auto* base = static_cast<char*>(workspace);
    const auto stream = reference.stream;
    auto* status = reinterpret_cast<int*>(base + plan.status);
    const auto* tasks = reinterpret_cast<const ParallelTask*>(base + plan.parallel_descriptors);
    const auto* device_jobs = reinterpret_cast<const DeviceJob*>(base + plan.descriptors);
    std::vector<std::size_t> order(plan.tasks.size());
    for (std::size_t index = 0; index < order.size(); ++index) order[index] = index;
    std::sort(order.begin(), order.end(), [&](auto first, auto second) {
      return jobs[plan.tasks[first].job].program->name < jobs[plan.tasks[second].job].program->name;
    });
    std::vector<aot::FactorizedIntegralBatch> inputs;
    inputs.reserve(order.size());
    for (const auto index : order) {
      const auto& task = plan.tasks[index];
      const auto& job = jobs[task.job];
      if (batch_runs.empty() || batch_runs.back().program != job.program ||
          batch_runs.back().count == 65535)
        batch_runs.push_back({job.program, inputs.size(), 0});
      auto& input = inputs.emplace_back();
      input.records = reinterpret_cast<const double*>(base + task.records);
      input.count = task.count;
      std::copy_n(job.device.atoms, job.device.centers, input.atoms);
      input.output = reinterpret_cast<double*>(base + task.raw);
      if (plan.compact_records) input.coordinates = reference.basis;
      ++batch_runs.back().count;
    }
    std::vector<std::uint32_t> frozen_indices;
    if (plan.frozen_inputs) {
      try {
        std::vector<std::uint32_t> input_for_task(order.size());
        for (std::size_t slot = 0; slot < order.size(); ++slot) input_for_task[order[slot]] = slot;
        const auto* offsets = plan.owner_offsets.data() + 2 * plan.matrix;
        frozen_indices.reserve(offsets[shape.atoms] - offsets[0]);
        frozen_runs.resize(shape.atoms);
        for (std::size_t atom = 0; atom < shape.atoms; ++atom) {
          const auto start = frozen_indices.size();
          for (auto owner = offsets[atom]; owner < offsets[atom + 1]; ++owner) {
            const auto task = plan.owner_tasks[owner];
            const auto& job = jobs[plan.tasks[task].job].device;
            if (frozen_one_electron_active(job.atoms, job.centers, atom))
              frozen_indices.push_back(input_for_task[task]);
          }
          // Inputs are already grouped by linked program. This permutation
          // affects independent leaf launches, never ordered publication.
          std::sort(frozen_indices.begin() + start, frozen_indices.end());
          auto& runs = frozen_runs[atom];
          for (auto slot = start; slot < frozen_indices.size(); ++slot) {
            const auto* program = jobs[plan.tasks[order[frozen_indices[slot]]].job].program;
            if (runs.empty() || runs.back().program != program || runs.back().count == 65535)
              runs.push_back({program, slot, 0});
            ++runs.back().count;
          }
        }
      } catch (const std::bad_alloc&) {
        frozen_runs.clear();
        frozen_indices.clear();
      }
    }
    auto error =
        cudaMemcpyAsync(base + plan.batch_inputs, inputs.data(),
                        inputs.size() * sizeof(inputs.front()), cudaMemcpyHostToDevice, stream);
    if (error == cudaSuccess && !frozen_indices.empty())
      error = cudaMemcpyAsync(base + plan.frozen_indices, frozen_indices.data(),
                              frozen_indices.size() * sizeof(frozen_indices.front()),
                              cudaMemcpyHostToDevice, stream);
    if (error == cudaSuccess) {
      build_batch_records<<<std::min<std::size_t>(order.size(), 65535), 128, 0, stream>>>(
          shape, device_jobs, tasks, order.size(), reference.basis, reference.charges, base, status,
          plan.compact_records);
      error = cudaGetLastError();
    }
    return error == cudaSuccess ? gate(status, stream) : drain(error, stream);
  }

  ~Impl() { release_graph(); }
  void release_graph() noexcept {
    if (!replay && !graph && events.empty() && workers.empty()) return;
    std::optional<runtime::CudaDeviceScope> device_scope;
    if (reference.device_id >= 0) device_scope.emplace(reference.device_id, std::nothrow);
    if (replay) (void)cudaGraphExecDestroy(replay);
    if (graph) (void)cudaGraphDestroy(graph);
    for (auto event : events) (void)cudaEventDestroy(event);
    for (auto worker : workers) (void)cudaStreamDestroy(worker);
    replay = nullptr;
    graph = nullptr;
    events.clear();
    workers.clear();
  }
  cudaError_t prepare_graph() {
    if (plan.tasks.empty()) return cudaSuccess;
    workers.reserve(options.parallel_streams);
    events.reserve(options.parallel_streams + 1);
    const auto stream = reference.stream;
    for (unsigned index = 0; index < options.parallel_streams; ++index) {
      cudaStream_t worker{};
      auto error = cudaStreamCreateWithFlags(&worker, cudaStreamNonBlocking);
      if (error != cudaSuccess) return error;
      workers.push_back(worker);
    }
    for (unsigned index = 0; index <= options.parallel_streams; ++index) {
      cudaEvent_t event{};
      auto error = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
      if (error != cudaSuccess) return error;
      events.push_back(event);
    }
    auto* base = static_cast<char*>(workspace);
    const auto pointer = [&](std::size_t offset) {
      return reinterpret_cast<double*>(base + offset);
    };
    auto* status = reinterpret_cast<int*>(base + plan.status);
    const auto* descriptors = reinterpret_cast<const DeviceJob*>(base + plan.descriptors);
    const CudaOneElectronWeights weights{pointer(plan.parallel_weights),
                                         pointer(plan.parallel_weights) + plan.matrix,
                                         pointer(plan.parallel_weights) + 2 * plan.matrix,
                                         pointer(plan.parallel_weights) + 3 * plan.matrix};
    auto error = cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
    if (error != cudaSuccess) return error;
    error = cudaEventRecord(events[0], stream);
    for (auto worker : workers)
      if (error == cudaSuccess) error = cudaStreamWaitEvent(worker, events[0], 0);
    for (std::size_t index = 0; index < plan.tasks.size() && error == cudaSuccess; ++index) {
      const auto& task = plan.tasks[index];
      const auto& job = jobs[task.job];
      const auto worker = workers[index % workers.size()];
      build_records<<<1, 128, 0, worker>>>(shape, descriptors + task.job, reference.basis,
                                           reference.charges, task.begin, task.count,
                                           pointer(task.records), status);
      error = cudaGetLastError();
      if (error == cudaSuccess)
        error = static_cast<cudaError_t>(job.program->integral(
            pointer(task.records), task.count, descriptors[task.job].atoms,
            pointer(plan.parallel_direction), pointer(task.raw), status, worker));
      if (error == cudaSuccess) {
        project<<<1, 128, 0, worker>>>(shape, descriptors + task.job, reference.basis,
                                       pointer(plan.parallel_direction), weights, pointer(task.raw),
                                       pointer(task.candidate), pointer(task.projected), status,
                                       true);
        error = cudaGetLastError();
      }
    }
    for (std::size_t index = 0; index < workers.size(); ++index) {
      const auto recorded = cudaEventRecord(events[index + 1], workers[index]);
      const auto joined = cudaStreamWaitEvent(stream, events[index + 1], 0);
      if (error == cudaSuccess) error = recorded != cudaSuccess ? recorded : joined;
    }
    const auto ended = cudaStreamEndCapture(stream, &graph);
    if (error != cudaSuccess) return error;
    if (ended != cudaSuccess) return ended;
    return cudaGraphInstantiate(&replay, graph, nullptr, nullptr, 0);
  }

  cudaError_t authenticate(cudaStream_t stream) noexcept {
    if (!ready || stream != reference.stream) return cudaErrorInvalidResourceHandle;
    int device{-1};
    auto error = cudaGetDevice(&device);
    if (error != cudaSuccess) return error;
    if (device != reference.device_id) return cudaErrorInvalidResourceHandle;
    cudaStreamCaptureStatus capture{};
    error = cudaStreamIsCapturing(stream, &capture);
    if (error != cudaSuccess) return error;
    if (capture != cudaStreamCaptureStatusNone) return cudaErrorStreamCaptureUnsupported;
    error = reference.authenticate(reference.owner);
    if (error != cudaSuccess) ready = false;
    return error;
  }
};

cudaError_t cuda_one_electron_workspace(const CudaOneElectronShape& shape,
                                        std::span<const CudaOneElectronShell> shells,
                                        const CudaOneElectronOptions& options, std::size_t& bytes,
                                        CudaOneElectronAdmissionLimit* limit) noexcept {
  bytes = 0;
  if (limit) *limit = {};
  try {
    Layout plan;
    std::vector<Job> jobs;
    const auto error = schedule(shape, shells, options, plan, jobs, false, limit);
    if (error == cudaSuccess) bytes = plan.bytes;
    return error;
  } catch (...) {
    return cudaErrorMemoryAllocation;
  }
}
CudaOneElectronResponse::CudaOneElectronResponse() : impl_(std::make_unique<Impl>()) {}
CudaOneElectronResponse::~CudaOneElectronResponse() = default;
const CudaOneElectronWork& CudaOneElectronResponse::work() const noexcept { return impl_->work; }

cudaError_t CudaOneElectronResponse::prepare(const CudaOneElectronShape& shape,
                                             std::span<const CudaOneElectronShell> shells,
                                             const CudaOneElectronOptions& options,
                                             const CudaOneElectronReference& reference,
                                             void* workspace,
                                             std::size_t workspace_bytes) noexcept {
  impl_->release_graph();
  impl_->batch_runs.clear();
  impl_->frozen_runs.clear();
  impl_->ready = false;
  impl_->work = {};
  try {
    Layout candidate;
    auto admitted = options;
    admitted.max_workspace_bytes = std::min(options.max_workspace_bytes, workspace_bytes);
    std::vector<Job> jobs;
    auto error = schedule(shape, shells, admitted, candidate, jobs);
    if (error != cudaSuccess) return error;
    if (workspace_bytes < candidate.bytes || !reference.stream || !reference.authenticate ||
        !reference.owner ||
        !disjoint(workspace, candidate.bytes, reference.basis,
                  candidate.basis_elements * sizeof(double)) ||
        !disjoint(workspace, candidate.bytes, reference.charges, shape.atoms * sizeof(double)) ||
        !disjoint(reference.basis, candidate.basis_elements * sizeof(double), reference.charges,
                  shape.atoms * sizeof(double)))
      return cudaErrorInvalidValue;
    for (const auto* pointer :
         {reference.basis, reference.charges, static_cast<const double*>(workspace)}) {
      error = device_buffer(pointer, reference.device_id);
      if (error != cudaSuccess) return error;
    }
    auto& state = *impl_;
    state.shape = shape;
    state.options = admitted;
    state.reference = reference;
    state.plan = std::move(candidate);
    const auto& plan = state.plan;
    state.jobs = std::move(jobs);
    state.workspace = workspace;
    state.ready = true;
    if ((error = state.authenticate(reference.stream)) != cudaSuccess) {
      state.ready = false;
      return error;
    }
    constexpr std::size_t max_upload_staging_bytes = 1U << 20;
    std::vector<DeviceJob> packed_jobs;
    if (state.jobs.size() <= max_upload_staging_bytes / sizeof(DeviceJob)) {
      try {
        packed_jobs.reserve(state.jobs.size());
        for (const auto& job : state.jobs) packed_jobs.push_back(job.device);
      } catch (const std::bad_alloc&) {
        packed_jobs.clear();
      }
    }
    const auto stream = reference.stream;
    auto* base = static_cast<char*>(workspace);
    auto* status = reinterpret_cast<int*>(base + plan.status);
    auto* device_jobs = reinterpret_cast<DeviceJob*>(base + plan.descriptors);
    auto* device_shells = reinterpret_cast<CudaOneElectronShell*>(base + plan.shells);
    error = cudaMemsetAsync(status, 0, sizeof(int), stream);
    if (error == cudaSuccess)
      error = cudaMemcpyAsync(device_shells, shells.data(), shells.size_bytes(),
                              cudaMemcpyHostToDevice, stream);
    if (error == cudaSuccess && !packed_jobs.empty()) {
      error =
          cudaMemcpyAsync(device_jobs, packed_jobs.data(), packed_jobs.size() * sizeof(DeviceJob),
                          cudaMemcpyHostToDevice, stream);
    } else {
      for (std::size_t index = 0; index < state.jobs.size() && error == cudaSuccess; ++index)
        error = cudaMemcpyAsync(device_jobs + index, &state.jobs[index].device, sizeof(DeviceJob),
                                cudaMemcpyHostToDevice, stream);
    }
    if (error == cudaSuccess && !plan.tasks.empty())
      error =
          cudaMemcpyAsync(base + plan.parallel_descriptors, plan.tasks.data(),
                          plan.tasks.size() * sizeof(ParallelTask), cudaMemcpyHostToDevice, stream);
    if (error == cudaSuccess && plan.collect_offsets) {
      error = cudaMemcpyAsync(base + plan.collect_offsets, plan.owner_offsets.data(),
                              plan.owner_offsets.size() * sizeof(std::size_t),
                              cudaMemcpyHostToDevice, stream);
      if (error == cudaSuccess)
        error = cudaMemcpyAsync(base + plan.collect_tasks, plan.owner_tasks.data(),
                                plan.owner_tasks.size() * sizeof(std::uint32_t),
                                cudaMemcpyHostToDevice, stream);
    }
    if (error == cudaSuccess) {
      finite_values<<<blocks(plan.basis_elements), 128, 0, stream>>>(reference.basis,
                                                                     plan.basis_elements, status);
      error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
      finite_values<<<blocks(shape.atoms), 128, 0, stream>>>(reference.charges, shape.atoms,
                                                             status);
      error = cudaGetLastError();
    }
    if (error == cudaSuccess) {
      validate_basis<<<blocks(std::max({shells.size(), shape.primitives, shape.atoms})), 128, 0,
                       stream>>>(shape, device_shells, shells.size(), reference.basis,
                                 reference.charges, state.options.cartesian_monomials, status);
      error = cudaGetLastError();
    }
    error = error == cudaSuccess ? gate(status, stream) : drain(error, stream);
    if (error == cudaSuccess) {
      try {
        error = plan.batch_inputs ? state.prepare_batches() : state.prepare_graph();
      } catch (const std::bad_alloc&) {
        // Worker/event metadata is optional, just like CUDA graph resources.
        error = cudaErrorMemoryAllocation;
      }
      if (error == cudaErrorMemoryAllocation || error == cudaErrorNotSupported ||
          error == cudaErrorStreamCaptureUnsupported) {
        state.release_graph();
        state.batch_runs.clear();
        state.frozen_runs.clear();
        (void)cudaGetLastError();
        error = cudaSuccess;
      }
    }
    if (error == cudaSuccess) error = state.authenticate(stream);
    state.ready = error == cudaSuccess;
    if (state.ready) {
      state.work = {plan.bytes, state.jobs.size(), plan.radial_records, plan.components,
                    plan.projections};
      if (state.replay || !state.batch_runs.empty()) {
        state.work.parallel_workspace_bytes = plan.bytes - plan.parallel_begin;
        state.work.parallel_tasks = plan.tasks.size();
      }
    }
    return error;
  } catch (...) {
    impl_->ready = false;
    return cudaErrorMemoryAllocation;
  }
}

cudaError_t CudaOneElectronResponse::apply(const double* direction,
                                           const CudaOneElectronWeights& weights,
                                           const CudaOneElectronOutput& output,
                                           cudaStream_t stream) noexcept {
  return apply_impl(direction, weights, output, nullptr, stream);
}

cudaError_t CudaOneElectronResponse::enqueue_private(const double* direction,
                                                     const CudaOneElectronWeights& weights,
                                                     const CudaOneElectronOutput& output,
                                                     int* transaction_status, cudaStream_t stream,
                                                     std::size_t frozen_column) noexcept {
  if (!transaction_status) return cudaErrorInvalidValue;
  return apply_impl(direction, weights, output, transaction_status, stream, frozen_column);
}

cudaError_t CudaOneElectronResponse::apply_impl(const double* direction,
                                                const CudaOneElectronWeights& weights,
                                                const CudaOneElectronOutput& output,
                                                int* transaction_status, cudaStream_t stream,
                                                std::size_t frozen_column) noexcept {
  auto& state = *impl_;
  if (state.work.attempted_actions == UINT64_MAX) return cudaErrorInvalidValue;
  ++state.work.attempted_actions;
  auto error = state.authenticate(stream);
  if (error != cudaSuccess) return error;
  const auto& plan = state.plan;
  const auto& shape = state.shape;
  const auto& reference = state.reference;
  const bool frozen = frozen_column != SIZE_MAX;
  const bool batched = !state.batch_runs.empty();
  if (frozen && frozen_column >= 3 * shape.atoms) return cudaErrorInvalidValue;
  const long long frozen_atom = frozen && batched ? static_cast<long long>(frozen_column / 3) : -1;
  const bool compact_frozen = frozen_atom >= 0 && !state.frozen_runs.empty();
  const double* inputs[] = {
      reference.basis, reference.charges,        direction, weights.core, weights.core_direction,
      weights.overlap, weights.overlap_direction};
  const std::size_t input_counts[] = {plan.basis_elements, shape.atoms, 3 * shape.atoms,
                                      plan.matrix,         plan.matrix, plan.matrix,
                                      plan.matrix};
  double* outputs[] = {output.core,           output.overlap,
                       output.core_direction, output.overlap_direction,
                       output.gradient,       output.hvp};
  const std::size_t output_counts[] = {plan.matrix, plan.matrix,     plan.matrix,
                                       plan.matrix, 3 * shape.atoms, 3 * shape.atoms};
  if (transaction_status) {
    if ((error = device_buffer(transaction_status, reference.device_id)) != cudaSuccess)
      return error;
    if (!disjoint(state.workspace, plan.bytes, transaction_status, sizeof(int)))
      return cudaErrorInvalidValue;
  }
  for (unsigned index = 0; index < 7; ++index) {
    if (!disjoint(state.workspace, plan.bytes, inputs[index], input_counts[index] * sizeof(double)))
      return cudaErrorInvalidValue;
    if (transaction_status && !disjoint(transaction_status, sizeof(int), inputs[index],
                                        input_counts[index] * sizeof(double)))
      return cudaErrorInvalidValue;
    if ((error = device_buffer(inputs[index], reference.device_id)) != cudaSuccess) return error;
  }
  for (unsigned index = 0; index < 6; ++index) {
    if (!disjoint(state.workspace, plan.bytes, outputs[index],
                  output_counts[index] * sizeof(double)))
      return cudaErrorInvalidValue;
    if (transaction_status && !disjoint(transaction_status, sizeof(int), outputs[index],
                                        output_counts[index] * sizeof(double)))
      return cudaErrorInvalidValue;
    for (unsigned other = 0; other < 7; ++other)
      if (!disjoint(outputs[index], output_counts[index] * sizeof(double), inputs[other],
                    input_counts[other] * sizeof(double)))
        return cudaErrorInvalidValue;
    for (unsigned other = 0; other < index; ++other)
      if (!disjoint(outputs[index], output_counts[index] * sizeof(double), outputs[other],
                    output_counts[other] * sizeof(double)))
        return cudaErrorInvalidValue;
    if ((error = device_buffer(outputs[index], reference.device_id)) != cudaSuccess) return error;
  }
  auto components = plan.components, projections = plan.projections;
  if (frozen_atom >= 0) {
    components = projections = 0;
    for (const auto& job : state.jobs) {
      if (!frozen_one_electron_active(job.device.atoms, job.device.centers, frozen_atom)) continue;
      components += job.radials * job.device.components;
      projections += 9 *
                     projected_pairs(job.device.first, job.device.second,
                                     job.device.first_cartesian_component_plus_one) *
                     job.device.components * ((job.radials - 1) / state.options.radial_tile + 1);
    }
  }
  if (state.work.component_evaluations > UINT64_MAX - components ||
      state.work.projection_terms > UINT64_MAX - projections)
    return cudaErrorInvalidValue;
  auto* base = static_cast<char*>(state.workspace);
  auto* status = reinterpret_cast<int*>(base + plan.status);
  auto* records = reinterpret_cast<double*>(base + plan.records);
  auto* raw = reinterpret_cast<double*>(base + plan.raw);
  auto* projected = reinterpret_cast<double*>(base + plan.projected);
  auto* candidate = reinterpret_cast<double*>(base + plan.candidates);
  const auto* jobs = reinterpret_cast<DeviceJob*>(base + plan.descriptors);
  error = cudaMemsetAsync(status, 0, sizeof(int), stream);
  if (error == cudaSuccess) {
    if (frozen) {
      validate_frozen_column<<<blocks(std::max(3 * shape.atoms, plan.matrix)), 128, 0, stream>>>(
          direction, 3 * shape.atoms, frozen_column, weights, plan.matrix, status);
    } else {
      finite_values<<<blocks(3 * shape.atoms), 128, 0, stream>>>(direction, 3 * shape.atoms,
                                                                 status);
    }
    error = cudaGetLastError();
  }
  for (unsigned index = 3; index < 7 && error == cudaSuccess; ++index) {
    symmetric<<<blocks(plan.matrix), 128, 0, stream>>>(
        inputs[index], shape.nao, state.options.symmetry_absolute_tolerance,
        state.options.symmetry_relative_tolerance, status);
    error = cudaGetLastError();
  }
  if (error == cudaSuccess && !transaction_status) error = gate(status, stream);
  if (error != cudaSuccess) return transaction_status ? error : drain(error, stream);
  error =
      cudaMemsetAsync(candidate, 0, (4 * plan.matrix + 6 * shape.atoms) * sizeof(double), stream);
  if ((state.replay || batched) && error == cudaSuccess) {
    if (!batched) {
      error = cudaMemcpyAsync(base + plan.parallel_direction, direction,
                              3 * shape.atoms * sizeof(double), cudaMemcpyDeviceToDevice, stream);
      const double* panels[]{weights.core, weights.core_direction, weights.overlap,
                             weights.overlap_direction};
      for (unsigned index = 0; index < 4 && error == cudaSuccess; ++index)
        error = cudaMemcpyAsync(base + plan.parallel_weights + index * plan.matrix * sizeof(double),
                                panels[index], plan.matrix * sizeof(double),
                                cudaMemcpyDeviceToDevice, stream);
    }
    if (batched) {
      const auto* inputs =
          reinterpret_cast<const aot::FactorizedIntegralBatch*>(base + plan.batch_inputs);
      const auto& runs = compact_frozen ? state.frozen_runs[frozen_atom] : state.batch_runs;
      // Batch order changes only which independent primitive tiles share a
      // launch. Every tile still feeds its original ordered collection slot.
      for (const auto& run : runs) {
        if (error != cudaSuccess) break;
        const auto* run_inputs = inputs + (compact_frozen ? 0 : run.first);
        if (compact_frozen) {
          auto* gathered =
              reinterpret_cast<aot::FactorizedIntegralBatch*>(base + plan.frozen_inputs);
          const auto* ordinals = reinterpret_cast<const std::uint32_t*>(base + plan.frozen_indices);
          gather_frozen_batches<<<blocks(run.count), 128, 0, stream>>>(inputs, ordinals + run.first,
                                                                       run.count, gathered);
          error = cudaGetLastError();
          if (error != cudaSuccess) break;
          run_inputs = gathered;
        }
        error = static_cast<cudaError_t>(run.program->integral_batch(
            0, run_inputs, run.count, direction, frozen_atom, status, stream));
      }
      const std::uint32_t* selected = nullptr;
      auto count = plan.tasks.size();
      if (compact_frozen) {
        const auto offset = 2 * plan.matrix + frozen_atom;
        selected = reinterpret_cast<const std::uint32_t*>(base + plan.collect_tasks) +
                   plan.owner_offsets[offset];
        count = plan.owner_offsets[offset + 1] - plan.owner_offsets[offset];
      }
      if (error == cudaSuccess && count) {
        project_batch<<<std::min<std::size_t>(count, 65535), 128, 0, stream>>>(
            shape, jobs, reinterpret_cast<const ParallelTask*>(base + plan.parallel_descriptors),
            count, reference.basis, direction, weights, base, frozen_atom, selected, status);
        error = cudaGetLastError();
      }
    } else if (error == cudaSuccess) {
      error = cudaGraphLaunch(state.replay, stream);
    }
    if (error == cudaSuccess) {
      ++state.work.parallel_actions;
      state.work.component_evaluations += components;
      state.work.projection_terms += projections;
      const auto* tasks = reinterpret_cast<const ParallelTask*>(base + plan.parallel_descriptors);
      if (plan.collect_offsets) {
        const auto* offsets = reinterpret_cast<const std::size_t*>(base + plan.collect_offsets);
        const auto* owners = reinterpret_cast<const std::uint32_t*>(base + plan.collect_tasks);
        collect_parallel<true><<<blocks(4 * plan.matrix), 128, 0, stream>>>(
            shape, jobs, tasks, plan.tasks.size(), base, offsets, owners, candidate,
            compact_frozen ? frozen_atom : -1, status);
        error = cudaGetLastError();
        if (error == cudaSuccess) {
          collect_sparse_vectors<<<std::min<std::size_t>(3 * shape.atoms, 65535), 128, 0, stream>>>(
              shape, jobs, tasks, base, offsets + 2 * plan.matrix, owners,
              candidate + 4 * plan.matrix, compact_frozen ? frozen_atom : -1, status);
          error = cudaGetLastError();
        }
      } else {
        collect_parallel<false><<<blocks(4 * plan.matrix + 3 * shape.atoms), 128, 0, stream>>>(
            shape, jobs, tasks, plan.tasks.size(), base, nullptr, nullptr, candidate, -1, status);
        error = cudaGetLastError();
      }
    }
  }
  for (std::size_t index = 0;
       !state.replay && !batched && index < state.jobs.size() && error == cudaSuccess; ++index) {
    const auto& job = state.jobs[index];
    for (std::size_t begin = 0; begin < job.radials && error == cudaSuccess;) {
      const auto count = std::min(state.options.radial_tile, job.radials - begin);
      build_records<<<1, 128, 0, stream>>>(shape, jobs + index, reference.basis, reference.charges,
                                           begin, count, records, status);
      error = cudaGetLastError();
      if (error == cudaSuccess)
        error = static_cast<cudaError_t>(job.program->integral(records, count, jobs[index].atoms,
                                                               direction, raw, status, stream));
      if (error == cudaSuccess) {
        state.work.component_evaluations += count * job.device.components;
        state.work.projection_terms +=
            projected_pairs(job.device.first, job.device.second,
                            job.device.first_cartesian_component_plus_one) *
            job.device.components * 9;
        project<<<1, 128, 0, stream>>>(shape, jobs + index, reference.basis, direction, weights,
                                       raw, candidate, projected, status, false);
        error = cudaGetLastError();
      }
      if (error == cudaSuccess) {
        scatter<<<1, 32, 0, stream>>>(jobs + index, shape.atoms, projected,
                                      candidate + 4 * plan.matrix, status);
        error = cudaGetLastError();
      }
      begin += count;
    }
  }
  for (unsigned panel = 0; panel < 4 && error == cudaSuccess; ++panel) {
    symmetric<<<blocks(plan.matrix), 128, 0, stream>>>(
        candidate + panel * plan.matrix, shape.nao, state.options.symmetry_absolute_tolerance,
        state.options.symmetry_relative_tolerance, status);
    error = cudaGetLastError();
  }
  if (error == cudaSuccess) {
    finite_values<<<blocks(6 * shape.atoms), 128, 0, stream>>>(candidate + 4 * plan.matrix,
                                                               6 * shape.atoms, status);
    error = cudaGetLastError();
  }
  if (error == cudaSuccess && !transaction_status) error = gate(status, stream);
  if (error == cudaSuccess) error = state.authenticate(stream);
  if (error != cudaSuccess) return transaction_status ? error : drain(error, stream);
  if (transaction_status) {
    accumulate_failure<<<1, 1, 0, stream>>>(status, transaction_status);
    error = cudaGetLastError();
  }
  std::size_t offset{};
  for (unsigned index = 0; index < 6 && error == cudaSuccess; ++index) {
    if (frozen && (index == 0 || index == 1 || index == 4)) {
      offset += output_counts[index];
      continue;
    }
    if (transaction_status) {
      copy_private_panel<<<blocks(output_counts[index]), 128, 0, stream>>>(
          candidate + offset, outputs[index], output_counts[index], status);
      error = cudaGetLastError();
    } else {
      error =
          cudaMemcpyAsync(outputs[index], candidate + offset, output_counts[index] * sizeof(double),
                          cudaMemcpyDeviceToDevice, stream);
    }
    offset += output_counts[index];
  }
  if (!transaction_status) error = drain(error, stream);
  if (error == cudaSuccess) ++state.work.completed_actions;
  return error;
}
}  // namespace generativeqc::integrals
