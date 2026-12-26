/** Bounded FP64 AO spatial jets and spin density contractions on CUDA.
 * Host-built grid tiles are explicit inputs. Native normalized shell data,
 * D matrices, prepared tensor binding, stream and reusable arena belong to the plan.
 */
#include <chrono>
#include <climits>
#include <cmath>
#include <new>

#include "../tensor/cuda_runtime.cuh"
#include "ao_grid_work.hpp"
#include "cuda_grid_api.hpp"
#include "cuda_grid_storage.hpp"
#include "generativeqc/generativeqc.h"
#include "grid_task_view.cuh"
#include "xc_point.hpp"

namespace {
using namespace generativeqc_tensor;
#include "cuda_grid_xc_batch.cuh"
#if GENERATIVEQC_TEST_HOOKS
thread_local unsigned fail_next_grid_allocation = 0;
thread_local bool fail_next_grid_runtime = false;
#endif
/** Geometry-bound CSR backing for the existing AoGridBlockLayout contract.
 * Only scalar tile offsets have a host mirror for provider shape binding.
 * Scientific AO labels never leave the device or upload during warm replay.
 */
struct ResidentAoMap {
  generativeqc::runtime::OwnedCudaBuffer<size_t> offsets_device, indices;
  generativeqc::runtime::OwnedCudaBuffer<unsigned> masks;
  std::vector<size_t> offsets;
  std::string identity;
  const double* points{};
  std::uint64_t geometry_epoch{};
  size_t nao{}, npoint{}, tile_points{}, ao_map_entries{};
  unsigned jets{};
  int map_derivative_order{};
  bool local_ao = true;
};

/** Count exact labels after all point workers finish their bitwise unions. */
__global__ void ao_exact_counts_kernel(const unsigned* masks, size_t words, size_t tiles,
                                       size_t* counts) {
  for (size_t tile = size_t(blockIdx.x) * blockDim.x + threadIdx.x; tile < tiles;
       tile += size_t(blockDim.x) * gridDim.x) {
    size_t count = 0;
    for (size_t word = 0; word < words; ++word) count += __popc(masks[tile * words + word]);
    counts[tile + 1] = count;
  }
}
struct GridPlan {
  Context context;
  std::vector<std::unique_ptr<SpatialXcBatch>> xc_batches;
  // The CSR buffers synchronize their lifetime stream before it is destroyed.
  std::unique_ptr<ResidentAoMap> resident_map;
  // Destroy the binding before its borrowed stream/arena owner.
  std::unique_ptr<generativeqc::tensor::PreparedBoundedContraction> projection;
  std::unique_ptr<generativeqc::tensor::PreparedBoundedContraction> projection_fp32;
  generativeqc::runtime::OwnedCudaBuffer<float> fp32_panels;
  size_t fp32_bytes{};
  double projection_prepare_seconds{};
  generativeqc::dft::AoGridWork work_metrics;
  bool profile_stages = false;
  bool density_ready = false, density_jets_ready = false;
  // Only split_restricted_density establishes this witness for the owned copy.
  // Equal dimensions, aliased source pointers, and host values prove nothing.
  bool identical_spin_density = false;
  size_t natom{}, nprimitive{}, nao{}, capacity{}, jets{}, packed_size{};
  size_t active_capacity{}, last_points{}, last_active{};
  std::uint64_t generation{};
  std::uint64_t geometry_epoch{};
  bool local = false, view_ready = false, features_ready = false, last_identity_map = false;
  bool orbital_enabled = false, orbital_ready = false, use_orbitals = false;
  size_t orbital_capacity[2]{}, orbital_count[2]{}, orbital_tile{};
  unsigned feature_mask = 15;
  double *basis{}, *density{}, *points{}, *ao{}, *work{}, *features{};
  const double* current_points{};
  double *local_density{}, *local_potential{}, *potential{}, *xc_values{};
  double *factors[2]{}, *factor_panel{}, *psi{};
  size_t* ao_ids{};
  const size_t* current_ao_ids{};
};
size_t mul(size_t a, size_t b) {
  if (b && a > SIZE_MAX / b) throw std::overflow_error("grid allocation overflow");
  return a * b;
}
size_t add(size_t a, size_t b) {
  if (a > SIZE_MAX - b) throw std::overflow_error("grid allocation overflow");
  return a + b;
}
template <class Output, class Input>
__global__ void convert_grid_panel(const Input* input, Output* output, size_t count, int* error) {
  for (size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < count;
       index += size_t(blockDim.x) * gridDim.x) {
    const Output value = static_cast<Output>(input[index]);
    if (!isfinite(value)) atomicExch(error, 1);
    output[index] = value;
  }
}
template <class F>
int guarded(char* error, size_t size, F operation) noexcept {
  try {
    operation();
    return 0;
  } catch (const std::bad_alloc& e) {
    error_text(error, size, e.what());
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const DeviceAllocationError& e) {
    error_text(error, size, e.what());
    return GENERATIVEQC_STATUS_OUT_OF_MEMORY;
  } catch (const DeviceRuntimeError& e) {
    error_text(error, size, e.what());
    return GENERATIVEQC_STATUS_CUDA_ERROR;
  } catch (const std::exception& e) {
    error_text(error, size, e.what());
    return 1;
  } catch (...) {
    error_text(error, size, "unknown CUDA grid failure");
    return 1;
  }
}

// Gather every local matrix element, including all cross-shell terms. A
// sparse AO mask does not imply a sparse global density matrix.
__global__ void gather_density(const double* global, const size_t* ids, I nao, I active, I spins,
                               double* local) {
  for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < spins * active * active;
       i += I(blockDim.x) * gridDim.x) {
    const I spin = i / (active * active), row = i / active % active, col = i % active;
    const I global_row = ids ? ids[row] : row;
    const I global_col = ids ? ids[col] : col;
    local[i] = global[(spin * nao + global_row) * nao + global_col];
  }
}

// Pack the current occupied column tile, retaining every active AO row and
// eventually every supplied orbital column. This is layout work, not screening.
__global__ void gather_factor(const double* global, const size_t* ids, I active, I rank, I begin,
                              I width, double* packed) {
  for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < active * width;
       i += I(blockDim.x) * gridDim.x) {
    const I row = i / width, column = i % width;
    packed[i] = global[(ids ? ids[row] : row) * rank + begin + column];
  }
}

__global__ void split_restricted_density(const double* total, size_t count, double* spin_density) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
       i += size_t(blockDim.x) * gridDim.x) {
    const double value = 0.5 * total[i];
    spin_density[i] = value;
    spin_density[count + i] = value;
  }
}

// Compare every configured spatial jet on the actual immutable point tile.
// Adjacent lanes read adjacent AO columns; four warps split 128 point rows.
// Integer OR is deterministic and each block publishes at most once per AO.
// This bounds omitted sampled jets individually, not energy or force error.
__global__ void active_ao_columns(const double* ao, size_t npoint, size_t nao, size_t jets,
                                  double cutoff, unsigned* selected, int* error) {
  constexpr unsigned width = 32, warps = 4, point_tile = 128;
  const unsigned lane = threadIdx.x % width, warp = threadIdx.x / width;
  const size_t column = size_t(blockIdx.x) * width + lane;
  __shared__ unsigned flags[warps][width];
  unsigned keep = 0;
  if (column < nao) {
    for (size_t first = size_t(blockIdx.y) * point_tile; first < npoint;
         first += size_t(gridDim.y) * point_tile) {
      for (size_t point = first + warp; point < npoint && point < first + point_tile;
           point += warps) {
        for (size_t jet = 0; jet < jets; ++jet) {
          const double value = ao[(jet * npoint + point) * nao + column];
          if (!isfinite(value)) {
            atomicExch(error, 1);
            keep = 1;  // A bad value may never be hidden by a zero mask.
          }
          keep |= fabs(value) > cutoff;
        }
      }
    }
  }
  flags[warp][lane] = keep;
  __syncthreads();
  if (warp == 0 && column < nao) {
    for (unsigned w = 1; w < warps; ++w) keep |= flags[w][lane];
    if (keep) atomicOr(selected + column, keep);
  }
}

void require_device_pointer(const void* pointer, int device) {
  if (!pointer) throw std::invalid_argument("null CUDA grid device pointer");
  cudaPointerAttributes attributes{};
  cuda_check(cudaPointerGetAttributes(&attributes, pointer));
  if (attributes.type != cudaMemoryTypeDevice || attributes.device != device)
    throw std::invalid_argument("CUDA grid device pointer is on the wrong device");
}

// Tasks execute serially on the owner's stream, and each map is unique. Thus
// each global element has one writer in a launch and needs no floating atomics.
__global__ void scatter_matrix(const double* local, const size_t* ids, I nao, I active,
                               double* global, int* error) {
  for (I i = I(blockIdx.x) * blockDim.x + threadIdx.x; i < 2 * active * active;
       i += I(blockDim.x) * gridDim.x) {
    const I spin = i / (active * active), row = i / active % active, col = i % active;
    const I transpose = (spin * active + col) * active + row;
    const double value = 0.5 * local[i] + 0.5 * local[transpose];
    const I global_row = ids ? ids[row] : row;
    const I global_col = ids ? ids[col] : col;
    const I destination = (spin * nao + global_row) * nao + global_col;
    global[destination] = finite(global[destination] + value, error, 2);
  }
}

}  // namespace

extern "C" {
int grid_cuda_create_v3(int device, int major, int minor, const size_t* dimensions,
                        const double* basis, size_t capacity, unsigned order, size_t expected_bytes,
                        size_t active_capacity, const size_t* orbital_capacity, size_t orbital_tile,
                        unsigned feature_mask, void** output, char* error, size_t size) {
  return guarded(error, size, [&] {
    if (!output) throw std::invalid_argument("null CUDA grid output");
    *output = nullptr;
    if (!dimensions || !basis || !capacity || capacity > INT_MAX || order > 3)
      throw std::invalid_argument("invalid CUDA grid plan");
#if GENERATIVEQC_TEST_HOOKS
    if (fail_next_grid_allocation) {
      const auto failure = fail_next_grid_allocation;
      fail_next_grid_allocation = 0;
      if (failure == 2) throw std::bad_alloc();
      throw DeviceAllocationError("injected CUDA grid allocation failure");
    }
#endif
    auto p = std::make_unique<GridPlan>();
    p->natom = dimensions[0];
    p->nprimitive = dimensions[1];
    p->nao = dimensions[2];
    if (!p->natom || !p->nprimitive || !p->nao || p->natom > INT_MAX || p->nprimitive > INT_MAX ||
        p->nao > INT_MAX)
      throw std::invalid_argument("invalid CUDA grid basis dimensions");
    p->capacity = capacity;
    if (active_capacity > p->nao) throw std::invalid_argument("active AO capacity exceeds basis");
    p->local = active_capacity != 0;
    p->active_capacity = active_capacity ? active_capacity : p->nao;
    p->jets = (order + 1) * (order + 2) * (order + 3) / 6;
    if (!feature_mask || feature_mask > 15) throw std::invalid_argument("invalid feature mask");
    p->feature_mask = feature_mask;
    p->orbital_enabled = orbital_capacity != nullptr;
    if (p->orbital_enabled) {
      if (!orbital_tile || orbital_tile > INT_MAX || orbital_capacity[0] > INT_MAX ||
          orbital_capacity[1] > INT_MAX)
        throw std::invalid_argument("invalid orbital tile/capacity");
      p->orbital_tile = orbital_tile;
      for (int s = 0; s < 2; ++s) p->orbital_capacity[s] = orbital_capacity[s];
    }
    p->packed_size = add(add(mul(3, p->natom), mul(2, p->nprimitive)), mul(16, p->nao));
    for (size_t i = 0; i < p->packed_size; ++i)
      if (!std::isfinite(basis[i])) throw std::invalid_argument("nonfinite CUDA grid basis");
    const auto integral = [](double x, size_t limit) {
      return x >= 0 && x <= limit && x == std::floor(x);
    };
    const double* records = basis + 3 * p->natom + 2 * p->nprimitive;
    for (size_t a = 0; a < p->nao; ++a) {
      const double* r = records + 16 * a;
      if (!integral(r[0], p->natom - 1) || !integral(r[1], p->nprimitive) ||
          !integral(r[2], p->nprimitive) || r[2] < 1 || r[1] + r[2] > p->nprimitive ||
          !integral(r[3], 3) || r[3] < 1)
        throw std::invalid_argument("invalid packed AO bounds");
      for (int t = 0; t < static_cast<int>(r[3]); ++t)
        if (!integral(r[4 + 4 * t], 3) || !integral(r[5 + 4 * t], 3) ||
            !integral(r[6 + 4 * t], 3) || r[4 + 4 * t] + r[5 + 4 * t] + r[6 + 4 * t] > 3)
          throw std::invalid_argument("unsupported packed AO powers");
    }
    for (size_t i = 0; i < p->nprimitive; ++i)
      if (!(basis[3 * p->natom + 2 * i] > 0))
        throw std::invalid_argument("invalid Gaussian exponent");
    const size_t matrices = mul(2, mul(p->nao, p->nao));
    const size_t tile = mul(capacity, p->active_capacity);
    if (mul(p->jets, tile) > static_cast<size_t>(INT64_MAX))
      throw std::invalid_argument("CUDA grid index overflow");
    static_assert(sizeof(size_t) == sizeof(double), "grid map arena requires 64-bit indices");
    const auto storage = generativeqc::dft::cuda_grid_storage(
        p->packed_size, p->nao, capacity, p->jets, active_capacity, orbital_capacity, orbital_tile);
    const auto error_offset = storage.error_offset;
    const auto workspace = storage.workspace_bytes;
    const auto bytes = storage.allocation_bytes;
    if (expected_bytes && bytes != expected_bytes)
      throw std::invalid_argument("native/Python grid plan mismatch");
    // Arena preparation restores its caller's device. Keep the complete owner
    // transaction on the requested device, including the separate projection.
    generativeqc::runtime::CudaDeviceScope device_scope(device, cuda_check);
    p->context.prepare(device, major, minor, bytes, error_offset, workspace, 4U << 20, 96U << 20,
                       false);
    const auto started = std::chrono::steady_clock::now();
    p->projection = generativeqc::dft::generated::prepare_grid_panel(
        std::min(size_t{4}, p->jets), capacity, p->active_capacity,
        std::max(p->active_capacity, p->orbital_tile), p->context.stream,
        generativeqc::dft::CudaGridStorage::provider_allowance +
            generativeqc::tensor::PreparedBoundedContraction::host_reservation);
    p->projection_prepare_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    p->context.metrics.provider_retained_bytes = p->projection->retained_provider_bytes();
    p->context.metrics.prepare_device_delta = p->context.device_delta();
    p->basis = reinterpret_cast<double*>(p->context.arena);
    p->density = p->basis + p->packed_size;
    p->points = p->density + matrices;
    p->ao = p->points + 3 * capacity;
    p->work = p->ao + p->jets * tile;
    p->features = p->work + 8 * tile;
    if (p->local) {
      p->local_density = p->features + 13 * capacity;
      p->local_potential = p->local_density + 2 * active_capacity * active_capacity;
      p->potential = p->local_potential + 2 * active_capacity * active_capacity;
      p->ao_ids = reinterpret_cast<size_t*>(p->potential + matrices);
      p->xc_values = reinterpret_cast<double*>(p->ao_ids + active_capacity);
    }
    if (p->orbital_enabled) {
      p->factors[0] = p->local ? p->xc_values + 12 * capacity + 6 : p->features + 13 * capacity;
      p->factors[1] = p->factors[0] + p->nao * p->orbital_capacity[0];
      p->factor_panel = p->factors[1] + p->nao * p->orbital_capacity[1];
      p->psi = p->factor_panel + p->active_capacity * orbital_tile;
    }
    p->context.section(true, p->context.metrics.input_ms, [&] {
      cuda_check(cudaMemcpyAsync(p->basis, basis, p->packed_size * 8, cudaMemcpyHostToDevice,
                                 p->context.stream));
      if (p->local) cuda_check(cudaMemsetAsync(p->potential, 0, matrices * 8, p->context.stream));
    });
    *output = p.release();
  });
}
#if GENERATIVEQC_TEST_HOOKS
void grid_cuda_fail_next_allocation_for_test_v1() { fail_next_grid_allocation = 1; }
void grid_cuda_fail_next_host_allocation_for_test_v1() { fail_next_grid_allocation = 2; }
void grid_cuda_fail_next_runtime_for_test_v1() { fail_next_grid_runtime = true; }
#endif
/** Prepare bounded float operands and a genuine FP32 TensorIR contraction.
 * The ordinary double ABI and strict binding remain available for replay.
 * No per-tile allocation or provider search is permitted. */
int grid_cuda_prepare_fp32_v1(void* pointer, size_t budget, size_t* retained, char* error,
                              size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || !retained) throw std::invalid_argument("invalid FP32 grid owner");
    auto& p = *static_cast<GridPlan*>(pointer);
    auto& ctx = p.context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    ctx.check_device();
    if (p.orbital_enabled) throw std::invalid_argument("FP32 grid requires density panels");
    const auto storage = generativeqc::dft::cuda_grid_fp32_storage(p.active_capacity, p.capacity);
    const auto elements = storage.elements;
    const auto bytes = storage.device_upper_bytes;
    if (bytes > budget) throw std::bad_alloc();
    if (!p.projection_fp32) {
      auto projection = generativeqc::dft::generated::prepare_grid_panel_fp32(
          std::min(size_t{4}, p.jets), p.capacity, p.active_capacity, p.active_capacity, ctx.stream,
          generativeqc::dft::CudaGridStorage::provider_allowance +
              generativeqc::tensor::PreparedBoundedContraction::host_reservation);
      p.fp32_panels.allocate(ctx.device, elements, ctx.stream);
      p.projection_fp32 = std::move(projection);
      p.fp32_bytes = bytes;
      ctx.metrics.provider_retained_bytes += p.projection_fp32->retained_provider_bytes();
    }
    *retained = p.fp32_bytes;
  });
}

int grid_cuda_create_v2(int device, int major, int minor, const size_t* dimensions,
                        const double* basis, size_t capacity, unsigned order, size_t expected_bytes,
                        size_t active_capacity, void** output, char* error, size_t size) {
  return grid_cuda_create_v3(device, major, minor, dimensions, basis, capacity, order,
                             expected_bytes, active_capacity, nullptr, 0, 15, output, error, size);
}
int grid_cuda_create_v1(int device, int major, int minor, const size_t* dimensions,
                        const double* basis, size_t capacity, unsigned order, size_t expected_bytes,
                        void** output, char* error, size_t size) {
  return grid_cuda_create_v2(device, major, minor, dimensions, basis, capacity, order,
                             expected_bytes, 0, output, error, size);
}
void grid_cuda_destroy_v1(void* pointer) { delete static_cast<GridPlan*>(pointer); }

int grid_cuda_centers_v1(void* pointer, const double* centers, size_t elements, char* error,
                         size_t size) {
  return guarded(error, size, [&] {
    if (!pointer) throw std::invalid_argument("null CUDA grid centers");
    auto& p = *static_cast<GridPlan*>(pointer);
    auto& ctx = p.context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    p.identical_spin_density = false;
    if (!centers) throw std::invalid_argument("null CUDA grid centers");
    ctx.check_device();
    if (elements != 3 * p.natom) throw std::invalid_argument("CUDA grid center size mismatch");
    for (size_t i = 0; i < elements; ++i)
      if (!std::isfinite(centers[i])) throw std::invalid_argument("nonfinite CUDA grid center");
    p.view_ready = p.features_ready = p.density_jets_ready = false;
    p.density_ready = p.orbital_ready = p.use_orbitals = false;
    p.resident_map.reset();
    ++p.geometry_epoch;
    ++p.generation;
    ctx.section(true, ctx.metrics.input_ms, [&] {
      cuda_check(cudaMemcpyAsync(p.basis, centers, elements * sizeof(double),
                                 cudaMemcpyHostToDevice, ctx.stream));
    });
  });
}

int grid_cuda_density_v1(void* pointer, const double* density, size_t elements, char* error,
                         size_t size) {
  return guarded(error, size, [&] {
    if (!pointer) throw std::invalid_argument("null CUDA grid density");
    auto& p = *static_cast<GridPlan*>(pointer);
    auto& ctx = p.context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    p.identical_spin_density = false;
    if (!density) throw std::invalid_argument("null CUDA grid density");
    ctx.check_device();
#if GENERATIVEQC_TEST_HOOKS
    if (fail_next_grid_runtime) {
      fail_next_grid_runtime = false;
      throw DeviceRuntimeError("injected CUDA grid runtime failure");
    }
#endif
    p.view_ready = false;
    ++p.generation;
    if (elements != 2 * p.nao * p.nao) throw std::invalid_argument("density size mismatch");
    for (size_t i = 0; i < elements; ++i)
      if (!std::isfinite(density[i])) throw std::invalid_argument("nonfinite density");
    // A transport failure must not leave either route ready with partial data.
    p.density_ready = p.orbital_ready = p.use_orbitals = false;
    ctx.section(true, ctx.metrics.input_ms, [&] {
      cuda_check(
          cudaMemcpyAsync(p.density, density, elements * 8, cudaMemcpyHostToDevice, ctx.stream));
      // A density upload starts a new execution, even when D is unchanged.
      // Scatter accumulates across its tasks, never across separate executions.
      if (p.local) cuda_check(cudaMemsetAsync(p.potential, 0, elements * 8, ctx.stream));
    });
    p.density_ready = true;
  });
}

/** Private validated-source boundary. DensitySource owns external C/f and
 * content/generation validation; upload D and its checked B snapshots together.
 * This ABI does not infer compatibility from dimensions or diagonalize D.
 */
int grid_cuda_density_device_v1(void* pointer, const double* alpha, const double* beta,
                                size_t matrix_elements, unsigned spins, void* source_stream,
                                char* error, size_t size) {
  return guarded(error, size, [&] {
    if (!pointer) throw std::invalid_argument("invalid CUDA grid resident density binding");
    auto& p = *static_cast<GridPlan*>(pointer);
    auto& ctx = p.context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    // Rejected and partially submitted replacements must not retain a witness.
    p.identical_spin_density = false;
    if (!alpha || !source_stream || (spins != 1 && spins != 2) || (spins == 2 && !beta))
      throw std::invalid_argument("invalid CUDA grid resident density binding");
    ctx.check_device();
#if GENERATIVEQC_TEST_HOOKS
    if (fail_next_grid_runtime) {
      fail_next_grid_runtime = false;
      throw DeviceRuntimeError("injected CUDA grid runtime failure");
    }
#endif
    if (matrix_elements != p.nao * p.nao)
      throw std::invalid_argument("CUDA grid resident density shape mismatch");
    require_device_pointer(alpha, ctx.device);
    if (spins == 2) require_device_pointer(beta, ctx.device);
    auto producer = reinterpret_cast<cudaStream_t>(source_stream);
    unsigned producer_flags = 0;
    cuda_check(cudaStreamGetFlags(producer, &producer_flags));

    p.view_ready = p.density_jets_ready = false;
    ++p.generation;
    p.density_ready = p.orbital_ready = p.use_orbitals = false;

    const auto enqueue_copy = [&] {
      if (spins == 1) {
        split_restricted_density<<<blocks(matrix_elements, 128), 128, 0, producer>>>(
            alpha, matrix_elements, p.density);
        cuda_check(cudaGetLastError());
      } else {
        cuda_check(cudaMemcpyAsync(p.density, alpha, matrix_elements * sizeof(double),
                                   cudaMemcpyDeviceToDevice, producer));
        cuda_check(cudaMemcpyAsync(p.density + matrix_elements, beta,
                                   matrix_elements * sizeof(double), cudaMemcpyDeviceToDevice,
                                   producer));
      }
    };

    if (producer == ctx.stream) {
      enqueue_copy();
    } else {
      cudaEvent_t destination_ready{}, source_copied{};
      cuda_check(cudaEventCreateWithFlags(&destination_ready, cudaEventDisableTiming));
      try {
        cuda_check(cudaEventCreateWithFlags(&source_copied, cudaEventDisableTiming));
        try {
          cuda_check(cudaEventRecord(destination_ready, ctx.stream));
          cuda_check(cudaStreamWaitEvent(producer, destination_ready, 0));
          enqueue_copy();
          cuda_check(cudaEventRecord(source_copied, producer));
          cuda_check(cudaStreamWaitEvent(ctx.stream, source_copied, 0));
        } catch (...) {
          cudaEventDestroy(source_copied);
          throw;
        }
        cuda_check(cudaEventDestroy(source_copied));
      } catch (...) {
        cudaEventDestroy(destination_ready);
        throw;
      }
      cuda_check(cudaEventDestroy(destination_ready));
    }
    if (p.local)
      cuda_check(cudaMemsetAsync(p.potential, 0, 2 * matrix_elements * sizeof(double), ctx.stream));
    p.density_ready = true;
    p.identical_spin_density = spins == 1;
  });
}

int grid_cuda_source_v1(void* pointer, const double* density, size_t elements, const double* alpha,
                        const double* beta, const size_t* counts, int use_orbitals, char* error,
                        size_t size) {
  return guarded(error, size, [&] {
    if (!pointer) throw std::invalid_argument("invalid CUDA density source");
    auto& p = *static_cast<GridPlan*>(pointer);
    auto& ctx = p.context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    p.identical_spin_density = false;
    if (!density || !counts || (use_orbitals != 0 && use_orbitals != 1))
      throw std::invalid_argument("invalid CUDA density source");
    ctx.check_device();
    if (elements != 2 * p.nao * p.nao) throw std::invalid_argument("density size mismatch");
    const double* factors[2] = {alpha, beta};
    for (size_t i = 0; i < elements; ++i)
      if (!std::isfinite(density[i])) throw std::invalid_argument("nonfinite density");
    for (int s = 0; s < 2; ++s) {
      if (counts[s] > p.orbital_capacity[s] || (counts[s] && (!factors[s] || !use_orbitals)))
        throw std::invalid_argument("factor size/capability mismatch");
      for (size_t i = 0; i < p.nao * counts[s]; ++i)
        if (!std::isfinite(factors[s][i])) throw std::invalid_argument("nonfinite orbital factor");
    }
    if (use_orbitals && !p.orbital_enabled)
      throw std::invalid_argument("orbital route not prepared");
    p.view_ready = p.density_ready = p.orbital_ready = p.use_orbitals = false;
    ++p.generation;
    ctx.section(true, ctx.metrics.input_ms, [&] {
      cuda_check(
          cudaMemcpyAsync(p.density, density, elements * 8, cudaMemcpyHostToDevice, ctx.stream));
      for (int s = 0; s < 2; ++s)
        if (counts[s])
          cuda_check(cudaMemcpyAsync(p.factors[s], factors[s], p.nao * counts[s] * 8,
                                     cudaMemcpyHostToDevice, ctx.stream));
      if (p.local) cuda_check(cudaMemsetAsync(p.potential, 0, elements * 8, ctx.stream));
    });
    p.density_ready = true;
    p.orbital_ready = p.use_orbitals = use_orbitals;
    for (int s = 0; s < 2; ++s) p.orbital_count[s] = counts[s];
  });
}

static int grid_cuda_run_selected_impl(void* pointer, const double* points, size_t npoint,
                                       int features, const size_t* ao_ids, size_t active,
                                       double* feature_output, double* jet_output,
                                       int defer_error_to_consumer, int points_on_device,
                                       char* error, size_t size, size_t resident_begin = SIZE_MAX,
                                       const char* map_identity = nullptr, bool fp32 = false) {
  return guarded(error, size, [&] {
    if (!pointer || (features != 0 && features != 1) ||
        (defer_error_to_consumer != 0 && defer_error_to_consumer != 1) ||
        (points_on_device != 0 && points_on_device != 1))
      throw std::invalid_argument("invalid CUDA grid execution");
    auto& p = *static_cast<GridPlan*>(pointer);
    auto& ctx = p.context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    ctx.check_device();
    p.view_ready = p.density_jets_ready = false;
    if (fp32 && (!p.projection_fp32 || p.use_orbitals))
      throw std::invalid_argument("FP32 grid execution has no prepared density binding");
    ++p.generation;
    bool identity_map = false;
    const bool resident = resident_begin != SIZE_MAX;
    if (resident) {
      if (!p.local || !points_on_device || !p.resident_map || !map_identity ||
          p.resident_map->identity != map_identity ||
          p.resident_map->geometry_epoch != p.geometry_epoch)
        throw std::invalid_argument("stale resident AO map owner");
      const auto& owner = *p.resident_map;
      const auto block = generativeqc::dft::bind_native_ao_grid_block(
          owner, owner.offsets, owner.indices.get(), resident_begin, bool(owner.masks.get()));
      if (npoint != block.npoint || points != owner.points + 3 * resident_begin)
        throw std::invalid_argument("resident AO map point order mismatch");
      active = block.nactive;
      identity_map = !block.indexed;
      // The borrowed view uses pointer presence to distinguish an indexed empty
      // domain from a dense identity. Empty spans never dereference this marker.
      ao_ids = block.indexed ? (block.ao_ids ? block.ao_ids : owner.indices.get()) : nullptr;
    }
    if (!p.local) {
      if (ao_ids) throw std::invalid_argument("dense plan does not own AO gather buffers");
      active = p.nao;
      identity_map = true;
    } else {
      if (active > p.active_capacity)
        throw std::invalid_argument("selected AO map exceeds capacity");
      if (!resident) identity_map = !ao_ids && active == p.nao;
      if (active && !ao_ids && !identity_map)
        throw std::invalid_argument(
            "selected AO map requires explicit IDs or the full identity map");
      for (size_t i = 0; !resident && ao_ids && i < active; ++i)
        if (ao_ids[i] >= p.nao || (i && ao_ids[i] <= ao_ids[i - 1]))
          throw std::invalid_argument("selected AO map must be sorted unique and in range");
    }
    if (npoint > p.capacity || (npoint && !points) ||
        (features && (((p.feature_mask & 14) && p.jets < 4) || !p.density_ready ||
                      (p.use_orbitals && !p.orbital_ready))))
      throw std::invalid_argument("invalid grid tile/output");
    if (defer_error_to_consumer && (!features || feature_output || jet_output))
      throw std::invalid_argument("deferred CUDA grid errors require a device-only feature lease");
    p.last_points = npoint;
    p.last_active = active;
    p.last_identity_map = identity_map;
    p.features_ready = features != 0;
    p.current_ao_ids = resident ? ao_ids : p.ao_ids;
    // A nonempty borrowed feature lease has no host numerical output. Avoid
    // turning every input/kernel/library subsection into a host fence merely
    // to collect detailed timings; the final error publication below remains
    // the single correctness synchronization for this tile. Explicit host
    // outputs, empty publication, and non-feature consumers retain detailed
    // section timing.
    bool detailed_profile =
        !defer_error_to_consumer && !(npoint && features && !feature_output && !jet_output);
    detailed_profile = detailed_profile || p.profile_stages;
    const double* task_points = p.points;
    if (points_on_device) {
      if (npoint) require_device_pointer(points, ctx.device);
      task_points = points;
    } else {
      for (size_t i = 0; i < 3 * npoint; ++i)
        if (!std::isfinite(points[i])) throw std::invalid_argument("nonfinite grid point");
    }
    ctx.section(detailed_profile, ctx.metrics.input_ms, [&] {
      if (!points_on_device && npoint)
        cuda_check(
            cudaMemcpyAsync(p.points, points, 3 * npoint * 8, cudaMemcpyHostToDevice, ctx.stream));
      cuda_check(cudaMemsetAsync(ctx.error, 0, sizeof(int), ctx.stream));
      if (resident && active && !identity_map && p.resident_map->masks.get()) {
        const auto words = (p.nao + 31) / 32;
        ao_region_compact_kernel<<<1, 128, 0, ctx.stream>>>(
            p.resident_map->masks.get() + (resident_begin / p.capacity) * words, words, 1, nullptr,
            p.resident_map->indices.get(), true);
        cuda_check(cudaGetLastError());
      }
      if (features) cuda_check(cudaMemsetAsync(p.features, 0, 13 * npoint * 8, ctx.stream));
      if (!resident && p.local && active && !identity_map)
        cuda_check(cudaMemcpyAsync(p.ao_ids, ao_ids, active * sizeof(size_t),
                                   cudaMemcpyHostToDevice, ctx.stream));
    });
    p.current_points = task_points;
    if (!resident && p.local && active && !identity_map)
      generativeqc::dft::AoGridWork::accumulate(p.work_metrics.ao_map_h2d_bytes,
                                                active * sizeof(size_t));
    // Even an empty point tile publishes its new map and clears prior errors;
    // a borrowed view must never expose the previous task's AO labels.
    if (!npoint) {
      p.density_jets_ready = features && !p.use_orbitals;
      p.view_ready = true;
      return;
    }
    const auto ao_ms_before = ctx.metrics.kernel_ms;
    if (active)
      ctx.section(detailed_profile, ctx.metrics.kernel_ms, [&] {
        scheduled_ao(ctx.stream, p.basis, p.natom, p.nprimitive, active, task_points, npoint,
                     p.jets, p.ao, ctx.error, p.local && !identity_map ? p.current_ao_ids : nullptr,
                     fp32);
        cuda_check(cudaGetLastError());
      });
    p.work_metrics.record_ao(npoint, active, p.nao, p.jets);
    if (p.profile_stages) p.work_metrics.ao_stage_ms += ctx.metrics.kernel_ms - ao_ms_before;
    if (features && p.use_orbitals) {
      generativeqc::dft::AoGridWork::accumulate(p.work_metrics.orbital_feature_tiles, 1);
      const I ao_stride = npoint * active;
      for (int spin = 0; spin < 2; ++spin) {
        for (size_t begin = 0; active && begin < p.orbital_count[spin]; begin += p.orbital_tile) {
          const size_t width = std::min(p.orbital_tile, p.orbital_count[spin] - begin);
          ctx.section(detailed_profile, ctx.metrics.packing_ms, [&] {
            gather_factor<<<blocks(active * width, 128), 128, 0, ctx.stream>>>(
                p.factors[spin], p.local && !identity_map ? p.current_ao_ids : nullptr, active,
                p.orbital_count[spin], begin, width, p.factor_panel);
            cuda_check(cudaGetLastError());
          });
          const I psi_stride = npoint * width;
          const int first = (p.feature_mask & 7) ? 0 : 1;
          const int count = (p.feature_mask & 14) ? 4 - first : 1;
          ctx.section(detailed_profile, ctx.metrics.library_ms, [&] {
            // Adjacent jet/point axes form one packed free-axis view; the
            // factor panel is broadcast without replication or per-jet plans.
            p.projection->execute(
                generativeqc::dft::generated::grid_panel_descriptor(count, npoint, active, width),
                ctx.stream, p.ao + first * ao_stride, p.factor_panel, p.psi + first * psi_stride,
                ctx.error);
          });
          ctx.section(detailed_profile, ctx.metrics.packing_ms, [&] {
            orbital_feature_kernel<<<blocks(npoint, 128), 128, 0, ctx.stream>>>(
                p.psi, npoint, width, spin, p.features, ctx.error, p.feature_mask);
            cuda_check(cudaGetLastError());
          });
        }
      }
      if (p.feature_mask & 4)
        ctx.section(detailed_profile, ctx.metrics.packing_ms, [&] {
          finish_orbital_sigma<<<blocks(npoint, 128), 128, 0, ctx.stream>>>(p.features, npoint,
                                                                            ctx.error);
          cuda_check(cudaGetLastError());
        });
    } else if (features) {
      const I stride = npoint * active;
      const I density_spins = p.identical_spin_density ? 1 : 2;
      const auto gather_ms_before = ctx.metrics.packing_ms;
      if (p.local && active && !identity_map)
        ctx.section(detailed_profile, ctx.metrics.packing_ms, [&] {
          gather_density<<<blocks(density_spins * active * active, 128), 128, 0, ctx.stream>>>(
              p.density, p.current_ao_ids, p.nao, active, density_spins, p.local_density);
          cuda_check(cudaGetLastError());
          generativeqc::dft::AoGridWork::accumulate(p.work_metrics.density_gather_passes, 1);
          generativeqc::dft::AoGridWork::accumulate(
              p.work_metrics.density_gather_elements,
              generativeqc::dft::AoGridWork::product(density_spins, active * active));
        });
      if (p.profile_stages)
        p.work_metrics.density_gather_ms += ctx.metrics.packing_ms - gather_ms_before;
      const auto projection_ms_before = ctx.metrics.library_ms;
      if (active)
        ctx.section(detailed_profile, ctx.metrics.library_ms, [&] {
          const double* density = p.local && !identity_map ? p.local_density : p.density;
          const int first = (p.feature_mask & 7) ? 0 : 1;
          const int count = (p.feature_mask & 8) ? 4 - first : 1;
          for (I spin = 0; spin < density_spins; ++spin) {
            if (fp32) {
              const auto panel_capacity = 4 * p.capacity * p.active_capacity;
              auto* ao = p.fp32_panels.get();
              auto* matrix = ao + panel_capacity;
              auto* projected = matrix + p.active_capacity * p.active_capacity;
              convert_grid_panel<<<blocks(count * stride, 128), 128, 0, ctx.stream>>>(
                  p.ao + first * stride, ao, count * stride, ctx.error);
              convert_grid_panel<<<blocks(active * active, 128), 128, 0, ctx.stream>>>(
                  density + spin * active * active, matrix, active * active, ctx.error);
              cuda_check(cudaGetLastError());
              p.projection_fp32->execute(generativeqc::dft::generated::grid_panel_descriptor_fp32(
                                             count, npoint, active, active),
                                         ctx.stream, ao, matrix, projected, ctx.error);
              convert_grid_panel<<<blocks(count * stride, 128), 128, 0, ctx.stream>>>(
                  projected, p.work + (spin * 4 + first) * stride, count * stride, ctx.error);
              cuda_check(cudaGetLastError());
            } else
              p.projection->execute(generativeqc::dft::generated::grid_panel_descriptor(
                                        count, npoint, active, active),
                                    ctx.stream, p.ao + first * stride,
                                    density + spin * active * active,
                                    p.work + (spin * 4 + first) * stride, ctx.error);
          }
          // Publish both ordered panels without repeating the identical GEMM.
          // The copy uses existing charged storage on the same owner stream;
          // first/count exclude unrequested jets, including the tau-only case.
          if (p.identical_spin_density)
            cuda_check(cudaMemcpyAsync(p.work + (4 + first) * stride, p.work + first * stride,
                                       count * stride * sizeof(double), cudaMemcpyDeviceToDevice,
                                       ctx.stream));
          p.work_metrics.record_projection(npoint, active, density_spins, count,
                                           p.identical_spin_density);
        });
      if (p.profile_stages)
        p.work_metrics.projection_ms += ctx.metrics.library_ms - projection_ms_before;
      const auto feature_ms_before = ctx.metrics.packing_ms;
      ctx.section(detailed_profile, ctx.metrics.packing_ms, [&] {
        if (fp32)
          scheduled_grid_features<float>(ctx.stream, p.ao, p.work, npoint, active, p.features,
                                         ctx.error, p.feature_mask);
        else
          scheduled_grid_features(ctx.stream, p.ao, p.work, npoint, active, p.features, ctx.error,
                                  p.feature_mask);
        cuda_check(cudaGetLastError());
        generativeqc::dft::AoGridWork::accumulate(p.work_metrics.feature_passes, 1);
      });
      if (p.profile_stages) p.work_metrics.feature_ms += ctx.metrics.packing_ms - feature_ms_before;
    }
    if (defer_error_to_consumer) {
      p.density_jets_ready = features && !p.use_orbitals;
      p.view_ready = true;
      // AO/features and the sticky device error remain ordered on this stream.
      // A qualified consumer must inspect/propagate GridTaskView.error before
      // reading the borrowed buffers; no host correctness gate runs here.
      return;
    }
    int failure = 0;
    ctx.section(true, ctx.metrics.output_ms, [&] {
      cuda_check(
          cudaMemcpyAsync(&failure, ctx.error, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream));
      if (features && feature_output)
        cuda_check(cudaMemcpyAsync(feature_output, p.features, 13 * npoint * 8,
                                   cudaMemcpyDeviceToHost, ctx.stream));
      if (jet_output && active)
        cuda_check(cudaMemcpyAsync(jet_output, p.ao, p.jets * npoint * active * 8,
                                   cudaMemcpyDeviceToHost, ctx.stream));
    });
    if (failure) throw std::runtime_error("nonfinite CUDA AO/density output");
    p.density_jets_ready = features && !p.use_orbitals;
    p.view_ready = true;
  });
}

int grid_cuda_run_selected_v1(void* pointer, const double* points, size_t npoint, int features,
                              const size_t* ao_ids, size_t active, double* feature_output,
                              double* jet_output, char* error, size_t size) {
  return grid_cuda_run_selected_impl(pointer, points, npoint, features, ao_ids, active,
                                     feature_output, jet_output, 0, 0, error, size);
}

int grid_cuda_run_selected_deferred_v1(void* pointer, const double* points, size_t npoint,
                                       int features, const size_t* ao_ids, size_t active,
                                       double* feature_output, double* jet_output, char* error,
                                       size_t size) {
  return grid_cuda_run_selected_impl(pointer, points, npoint, features, ao_ids, active,
                                     feature_output, jet_output, 1, 0, error, size);
}
int grid_cuda_run_selected_device_deferred_v1(void* pointer, const double* points, size_t npoint,
                                              int features, const size_t* ao_ids, size_t active,
                                              double* feature_output, double* jet_output,
                                              char* error, size_t size) {
  return grid_cuda_run_selected_impl(pointer, points, npoint, features, ao_ids, active,
                                     feature_output, jet_output, 1, 1, error, size);
}

int grid_cuda_run_fp32_device_deferred_v1(void* pointer, const double* points, size_t npoint,
                                          size_t active, char* error, size_t size) {
  return grid_cuda_run_selected_impl(pointer, points, npoint, 1, nullptr, active, nullptr, nullptr,
                                     1, 1, error, size, SIZE_MAX, nullptr, true);
}

/** Build once, before AO evaluation. Budget rejection leaves the dense domain
 * available; malformed identities and numerical/runtime errors never do.
 * info: ready, retained bytes, numeric peak, labels, tiles, D2H bytes,
 * offsets H2D bytes, conservative AO-region classifications.
 */
static int grid_cuda_prepare_ao_map_device_impl(void* pointer, const double* points, size_t npoint,
                                                double cutoff, size_t budget, const char* identity,
                                                size_t* info, char* error, size_t size,
                                                bool exact) {
  return guarded(error, size, [&] {
    if (!pointer || !points || !npoint || !identity || !*identity || !info ||
        !std::isfinite(cutoff) || cutoff <= 0)
      throw std::invalid_argument("invalid resident AO map domain");
    auto& p = *static_cast<GridPlan*>(pointer);
    auto& ctx = p.context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    ctx.check_device();
    if (!p.local || p.active_capacity != p.nao)
      throw std::invalid_argument("resident AO map requires full-capacity local storage");
    require_device_pointer(points, ctx.device);
    std::fill(info, info + 8, 0);
    p.view_ready = p.features_ready = p.density_jets_ready = false;
    p.current_points = nullptr;
    ++p.generation;
    // Drop the old inventory before allocating a replacement under one budget.
    p.resident_map.reset();
    const size_t tiles = 1 + (npoint - 1) / p.capacity;
    const size_t words = add(p.nao, 31) / 32;
    const size_t offset_bytes = mul(add(tiles, 1), sizeof(size_t));
    const size_t mask_bytes = mul(mul(tiles, words), sizeof(unsigned));
    const size_t bounds_bytes = exact ? 0 : mul(mul(tiles, 6), sizeof(double));
    const size_t staging = add(mul(offset_bytes, 2), add(mask_bytes, bounds_bytes));
    info[4] = tiles;
    const size_t compact_bytes = mul(p.nao, sizeof(size_t));
    if (add(staging, exact ? compact_bytes : sizeof(size_t)) > budget) return;
    auto owner = std::make_unique<ResidentAoMap>();
    owner->identity = identity;
    owner->points = points;
    owner->geometry_epoch = p.geometry_epoch;
    owner->nao = p.nao;
    owner->npoint = npoint;
    owner->tile_points = p.capacity;
    owner->jets = p.jets;
    constexpr unsigned jet_counts[] = {1, 4, 10, 20};
    while (jet_counts[owner->map_derivative_order] != p.jets) ++owner->map_derivative_order;
    owner->offsets.resize(tiles + 1);
    generativeqc::runtime::OwnedCudaBuffer<unsigned> masks(ctx.device, tiles * words, ctx.stream);
    generativeqc::runtime::OwnedCudaBuffer<double> bounds;
    if (!exact) bounds.allocate(ctx.device, tiles * 6, ctx.stream);
    owner->offsets_device.allocate(ctx.device, tiles + 1, ctx.stream);
    cuda_check(cudaMemsetAsync(ctx.error, 0, sizeof(int), ctx.stream));
    cuda_check(cudaMemsetAsync(owner->offsets_device.get(), 0, offset_bytes, ctx.stream));
    if (exact) {
      cuda_check(cudaMemsetAsync(masks.get(), 0, mask_bytes, ctx.stream));
      const auto point_ao = mul(npoint, mul(words, 32));
      const auto launch_blocks = blocks(point_ao, 128);
      switch (p.jets) {
#define GENERATIVEQC_EXACT_MAP(JETS)                                                            \
  case JETS:                                                                                    \
    ao_exact_mask_kernel_##JETS<<<launch_blocks, 128, 0, ctx.stream>>>(                         \
        p.basis, p.natom, p.nprimitive, p.nao, points, npoint, p.capacity, cutoff, masks.get(), \
        ctx.error);                                                                             \
    break
        GENERATIVEQC_EXACT_MAP(1);
        GENERATIVEQC_EXACT_MAP(4);
        GENERATIVEQC_EXACT_MAP(10);
        GENERATIVEQC_EXACT_MAP(20);
#undef GENERATIVEQC_EXACT_MAP
        default:
          throw std::invalid_argument("unsupported exact AO jet domain");
      }
      cuda_check(cudaGetLastError());
      ao_exact_counts_kernel<<<blocks(tiles, 128), 128, 0, ctx.stream>>>(
          masks.get(), words, tiles, owner->offsets_device.get());
      cuda_check(cudaGetLastError());
      p.work_metrics.record_ao(npoint, p.nao, p.nao, p.jets, true);
    } else {
      ao_region_boxes_kernel<<<std::min(size_t{65535}, tiles), 128, 0, ctx.stream>>>(
          points, npoint, p.capacity, tiles, bounds.get(), ctx.error);
      cuda_check(cudaGetLastError());
      ao_region_mask_kernel<<<dim3((words + 3) / 4, std::min(size_t{65535}, tiles)), 128, 0,
                              ctx.stream>>>(
          p.basis, p.natom, p.nprimitive, p.nao, p.jets, bounds.get(), tiles, cutoff, masks.get(),
          reinterpret_cast<unsigned long long*>(owner->offsets_device.get()), ctx.error);
      cuda_check(cudaGetLastError());
    }
    int failure = 0;
    try {
      cuda_check(cudaMemcpyAsync(owner->offsets.data(), owner->offsets_device.get(), offset_bytes,
                                 cudaMemcpyDeviceToHost, ctx.stream));
      cuda_check(
          cudaMemcpyAsync(&failure, ctx.error, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream));
      cuda_check(cudaStreamSynchronize(ctx.stream));
    } catch (...) {
      // Drain async D2H targeting `owner->offsets` and stack-local `failure` before unwinding.
      (void)cudaStreamSynchronize(ctx.stream);
      throw;
    }
    info[5] = add(offset_bytes, sizeof(int));
    info[7] = exact ? 0 : mul(mul(tiles, p.nao), p.jets);
    if (failure) throw std::runtime_error("nonfinite resident AO map points");
    for (size_t tile = 0; tile < tiles; ++tile) {
      if (owner->offsets[tile + 1] > p.nao)
        throw std::runtime_error("resident AO map count exceeds basis");
      owner->offsets[tile + 1] = add(owner->offsets[tile], owner->offsets[tile + 1]);
    }
    owner->ao_map_entries = owner->offsets.back();
    const size_t index_bytes =
        exact ? compact_bytes : mul(std::max(size_t{1}, owner->ao_map_entries), sizeof(size_t));
    info[2] = staging;
    if (add(staging, index_bytes) > budget) return;
    info[2] = add(staging, index_bytes);
    owner->indices.allocate(ctx.device, index_bytes / sizeof(size_t), ctx.stream);
    try {
      cuda_check(cudaMemcpyAsync(owner->offsets_device.get(), owner->offsets.data(), offset_bytes,
                                 cudaMemcpyHostToDevice, ctx.stream));
      if (exact)
        owner->masks = std::move(masks);
      else {
        ao_region_compact_kernel<<<blocks(tiles, 1), 128, 0, ctx.stream>>>(
            masks.get(), words, tiles, owner->offsets_device.get(), owner->indices.get());
        cuda_check(cudaGetLastError());
      }
      cuda_check(cudaStreamSynchronize(ctx.stream));
    } catch (...) {
      // Drain async H2D/compaction referencing `owner->offsets` and `masks` before unwinding.
      (void)cudaStreamSynchronize(ctx.stream);
      throw;
    }
    info[0] = 1;
    info[1] = add(add(mul(offset_bytes, 2), index_bytes), exact ? mask_bytes : 0);
    info[3] = owner->ao_map_entries;
    info[6] = offset_bytes;
    p.resident_map = std::move(owner);
  });
}

int grid_cuda_prepare_ao_map_device_v1(void* pointer, const double* points, size_t npoint,
                                       double cutoff, size_t budget, const char* identity,
                                       size_t* info, char* error, size_t size) {
  return grid_cuda_prepare_ao_map_device_impl(pointer, points, npoint, cutoff, budget, identity,
                                              info, error, size, false);
}

/** Exact sampled-jet predicate; only compact offsets cross the device boundary.
 * Immutable bitmasks and one rebased AO span keep storage independent of occupancy.
 * "Exact" refers to labels at the explicit cutoff, not unscreened mathematics.
 */
int grid_cuda_prepare_exact_ao_map_device_v1(void* pointer, const double* points, size_t npoint,
                                             double cutoff, size_t budget, const char* identity,
                                             size_t* info, char* error, size_t size) {
  return grid_cuda_prepare_ao_map_device_impl(pointer, points, npoint, cutoff, budget, identity,
                                              info, error, size, true);
}

int grid_cuda_run_ao_map_device_deferred_v1(void* pointer, const double* points, size_t npoint,
                                            size_t begin, const char* identity, char* error,
                                            size_t size) {
  return grid_cuda_run_selected_impl(pointer, points, npoint, 1, nullptr, 0, nullptr, nullptr, 1, 1,
                                     error, size, begin, identity);
}

// Explicit, synchronous discovery for a caller-owned fixed-geometry mask.
// Borrow the existing identity-map storage only after invalidating its task
// generation. No density contraction, grid-coordinate copy, or new device
// allocation is needed. The next grid run uploads its own selected map.
static int grid_cuda_select_ao_device_impl(void* pointer, const double* points, size_t npoint,
                                           double cutoff, unsigned* selected, bool envelope,
                                           char* error, size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || !selected || !npoint || !std::isfinite(cutoff) || cutoff <= 0)
      throw std::invalid_argument("invalid resident AO selection input");
    auto& p = *static_cast<GridPlan*>(pointer);
    auto& ctx = p.context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    ctx.check_device();
    if (!p.local || p.active_capacity != p.nao || npoint > p.capacity)
      throw std::invalid_argument("AO selection requires a full-capacity local grid plan");
    require_device_pointer(points, ctx.device);
    p.view_ready = p.features_ready = p.density_jets_ready = false;
    p.current_points = nullptr;
    ++p.generation;
    static_assert(sizeof(size_t) >= sizeof(unsigned));
    auto* flags = reinterpret_cast<unsigned*>(p.ao_ids);
    ctx.section(false, ctx.metrics.input_ms, [&] {
      cuda_check(cudaMemsetAsync(ctx.error, 0, sizeof(int), ctx.stream));
      cuda_check(cudaMemsetAsync(flags, 0, p.nao * sizeof(unsigned), ctx.stream));
    });
    ctx.section(false, ctx.metrics.kernel_ms, [&] {
      if (envelope) {
        // Projection scratch is dead during discovery and has at least eight
        // doubles even for the smallest nonempty supported domain.
        ao_region_box_kernel<<<1, 128, 0, ctx.stream>>>(points, npoint, p.work, ctx.error);
        cuda_check(cudaGetLastError());
        ao_region_screen_kernel<<<blocks(p.nao, 128), 128, 0, ctx.stream>>>(
            p.basis, p.natom, p.nprimitive, p.nao, p.jets, p.work, cutoff, flags, ctx.error);
        cuda_check(cudaGetLastError());
        return;
      }
      scheduled_ao(ctx.stream, p.basis, p.natom, p.nprimitive, p.nao, points, npoint, p.jets, p.ao,
                   ctx.error, nullptr);
      cuda_check(cudaGetLastError());
      p.work_metrics.record_ao(npoint, p.nao, p.nao, p.jets, true);
      const auto point_blocks = std::min(size_t{65535}, (npoint + 127) / 128);
      active_ao_columns<<<dim3((p.nao + 31) / 32, point_blocks), 128, 0, ctx.stream>>>(
          p.ao, npoint, p.nao, p.jets, cutoff, flags, ctx.error);
      cuda_check(cudaGetLastError());
    });
    int failure = 0;
    ctx.section(true, ctx.metrics.output_ms, [&] {
      cuda_check(cudaMemcpyAsync(selected, flags, p.nao * sizeof(unsigned), cudaMemcpyDeviceToHost,
                                 ctx.stream));
      cuda_check(
          cudaMemcpyAsync(&failure, ctx.error, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream));
    });
    if (failure) throw std::runtime_error("nonfinite resident AO selection output");
  });
}

int grid_cuda_select_ao_device_v1(void* pointer, const double* points, size_t npoint, double cutoff,
                                  unsigned* selected, char* error, size_t size) {
  return grid_cuda_select_ao_device_impl(pointer, points, npoint, cutoff, selected, false, error,
                                         size);
}

int grid_cuda_screen_ao_region_device_v1(void* pointer, const double* points, size_t npoint,
                                         double cutoff, unsigned* selected, char* error,
                                         size_t size) {
  return grid_cuda_select_ao_device_impl(pointer, points, npoint, cutoff, selected, true, error,
                                         size);
}
int grid_cuda_run_v1(void* pointer, const double* points, size_t npoint, int features,
                     double* feature_output, double* jet_output, char* error, size_t size) {
  return grid_cuda_run_selected_v1(pointer, points, npoint, features, nullptr, 0, feature_output,
                                   jet_output, error, size);
}

int grid_cuda_view_v1(void* pointer, generativeqc::dft::GridTaskView* output, char* error,
                      size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || !output) throw std::invalid_argument("null grid view");
    auto& p = *static_cast<GridPlan*>(pointer);
    std::lock_guard<std::mutex> lock(p.context.mutex);
    p.context.check_device();
    if (!p.view_ready) throw std::invalid_argument("grid view is not ready");
    // Dense consumers borrow only AO/features and contracted density jets.
    // Their null potential pointers deliberately do not grant scatter/XC
    // assembly capability; those entry points still require a local owner.
    *output = {1,
               p.generation,
               p.last_points,
               p.nao,
               p.last_active,
               p.jets,
               p.last_identity_map ? nullptr : p.current_ao_ids,
               p.current_points,
               p.ao,
               p.features_ready ? p.features : nullptr,
               p.local_potential,
               p.potential,
               p.context.stream,
               p.context.error};
  });
}

int grid_cuda_basis_v1(void* pointer, generativeqc::dft::GridBasisView* output, char* error,
                       size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || !output) throw std::invalid_argument("null grid basis view");
    auto& p = *static_cast<GridPlan*>(pointer);
    std::lock_guard<std::mutex> lock(p.context.mutex);
    p.context.check_device();
    *output = {1, p.natom, p.nprimitive, p.nao, p.basis, p.context.stream};
  });
}

// The task lease owns the lifetime/stream. This optional extension leaves the
// v1 view ABI intact and refuses orbital tiles or overwritten XC work storage.
int grid_cuda_density_jets_v1(void* pointer, std::uint64_t generation, unsigned jets,
                              const double** output, char* error, size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || !output) throw std::invalid_argument("null contracted AO view");
    auto& p = *static_cast<GridPlan*>(pointer);
    std::lock_guard<std::mutex> lock(p.context.mutex);
    p.context.check_device();
    if (!p.view_ready || !p.features_ready || !p.density_jets_ready || p.use_orbitals ||
        generation != p.generation || (jets != 1 && jets != 4) || !(p.feature_mask & 7) ||
        (jets == 4 && !(p.feature_mask & 8)))
      throw std::invalid_argument("contracted AO jets are unavailable");
    *output = p.work;
  });
}

/** Borrow contracted jets and a same-generation restricted feature witness.
 * Bit zero is established only by the owned single-spin device-density split,
 * not by a functional label or equality inferred from external arrays. Copied
 * contracted panels and identical feature-reduction order prove equality
 * of every requested paired lane, including tau when its mask bit is enabled.
 * The immutable feature mask, not this flag, determines which lanes are valid.
 * The caller must retain the ordinary task lease and stream ownership throughout
 * consumption. No field is added to the existing v1 GridTaskView ABI.
 */
int grid_cuda_density_jets_v2(void* pointer, std::uint64_t generation, unsigned jets,
                              const double** output, std::uint64_t* flags, char* error,
                              size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || !output || !flags) throw std::invalid_argument("null contracted AO binding");
    *output = nullptr;
    *flags = 0;
    auto& p = *static_cast<GridPlan*>(pointer);
    std::lock_guard<std::mutex> lock(p.context.mutex);
    p.context.check_device();
    if (!p.view_ready || !p.features_ready || !p.density_jets_ready || p.use_orbitals ||
        generation != p.generation || (jets != 1 && jets != 4) || !(p.feature_mask & 7) ||
        (jets == 4 && !(p.feature_mask & 8)))
      throw std::invalid_argument("contracted AO jets are unavailable");
    *output = p.work;
    if (p.identical_spin_density && (p.feature_mask & 1)) *flags = 1;
  });
}

int grid_cuda_xc_v3(void* pointer, std::uint64_t generation, int evaluator, int restricted,
                    int interior, int fp32, const double* weights, size_t npoint, double* integrals,
                    char* error, size_t size) {
  return guarded(error, size, [&] {
    const unsigned required_features = evaluator == 0   ? 1U
                                       : evaluator == 1 ? 3U
                                       : evaluator >= 2 ? grid_custom_xc_mask
                                                        : 0U;
    if (!pointer || !integrals || !required_features || (restricted != 0 && restricted != 1) ||
        interior != 1 || (fp32 != 0 && fp32 != 1) || (npoint && !weights))
      throw std::invalid_argument("invalid CUDA XC task");
    auto& p = *static_cast<GridPlan*>(pointer);
    auto& ctx = p.context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    ctx.check_device();
    if (!p.local || !p.view_ready || !p.features_ready || generation != p.generation ||
        npoint != p.last_points || p.jets < ((required_features & 2U) ? 4U : 1U) ||
        (p.feature_mask & required_features) != required_features)
      throw std::invalid_argument("stale or incompatible CUDA XC task");
    // The dead contracted-jet panel is fully available to compact assembly.
    // Keep weights/totals separate even for the minimum one-AO tile.
    p.density_jets_ready = false;
    double* device_weights = p.xc_values + 11 * p.capacity;
    double* device_integrals = device_weights + p.capacity;
    const size_t matrix_elements = 2 * p.last_active * p.last_active;
    ctx.section(true, ctx.metrics.input_ms, [&] {
      for (size_t i = 0; i < npoint; ++i)
        if (!std::isfinite(weights[i])) throw std::invalid_argument("nonfinite XC weight");
      cuda_check(cudaMemsetAsync(ctx.error, 0, sizeof(int), ctx.stream));
      cuda_check(cudaMemsetAsync(device_integrals, 0, 3 * sizeof(double), ctx.stream));
      if (matrix_elements)
        cuda_check(
            cudaMemsetAsync(p.local_potential, 0, matrix_elements * sizeof(double), ctx.stream));
      if (npoint)
        cuda_check(cudaMemcpyAsync(device_weights, weights, npoint * sizeof(double),
                                   cudaMemcpyHostToDevice, ctx.stream));
    });
    if (npoint) {
      ctx.section(true, ctx.metrics.kernel_ms, [&] {
        xc_points_kernel<<<blocks(npoint, 128), 128, 0, ctx.stream>>>(
            evaluator, restricted != 0, p.features, npoint, p.xc_values, ctx.error);
        cuda_check(cudaGetLastError());
        xc_integrals_kernel<<<1, 32, 0, ctx.stream>>>(p.xc_values, p.features, device_weights,
                                                      npoint, device_integrals, ctx.error);
        cuda_check(cudaGetLastError());
        if (matrix_elements) {
          const I work_jets = required_features & 8U ? 4 : 1;
          if ((fp32 ? fp32_tiled_xc_admitted : tiled_xc_admitted)(p.last_active, npoint, 2,
                                                                  work_jets)) {
            spatial_potential_panels<<<blocks(2 * npoint * p.last_active, 128), 128, 0,
                                       ctx.stream>>>(required_features, p.xc_values, p.ao,
                                                     device_weights, p.last_active, npoint, p.work,
                                                     ctx.error);
            cuda_check(cudaGetLastError());
            const I columns = (p.last_active + 15) / 16;
            if (fp32)
              tiled_diagonal_potential<float>
                  <<<dim3(columns * (columns + 1) / 2, 1, 2), dim3(16, 16), 0, ctx.stream>>>(
                      p.ao, p.work, p.last_active, npoint, work_jets, nullptr, p.local_potential,
                      nullptr, false, ctx.error, nullptr, p.last_active, device_weights);
            else
              tiled_diagonal_potential<double>
                  <<<dim3(columns * (columns + 1) / 2, 1, 2), dim3(16, 16), 0, ctx.stream>>>(
                      p.ao, p.work, p.last_active, npoint, work_jets, nullptr, p.local_potential,
                      nullptr, false, ctx.error, nullptr, p.last_active, device_weights);
          } else {
            // Tiny/ragged domains retain the allocation-free scalar schedule.
            xc_local_potential_kernel<<<blocks(matrix_elements, 128), 128, 0, ctx.stream>>>(
                required_features, p.xc_values, p.ao, device_weights, npoint, p.last_active,
                p.local_potential, ctx.error);
          }
          cuda_check(cudaGetLastError());
        }
      });
    }
    int failure = 0;
    ctx.section(true, ctx.metrics.output_ms, [&] {
      cuda_check(cudaMemcpyAsync(integrals, device_integrals, 3 * sizeof(double),
                                 cudaMemcpyDeviceToHost, ctx.stream));
      cuda_check(
          cudaMemcpyAsync(&failure, ctx.error, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream));
    });
    if (failure) throw std::runtime_error("invalid or nonfinite CUDA XC output");
  });
}

// This immutable artifact identity binds the optional evaluator to its exact
// FunctionalSpec. The task/view ABI remains unchanged.
const char* grid_cuda_xc_identity_v1() { return grid_custom_xc_identity; }

int grid_cuda_xc_batch_create_v1(void* pointer, size_t tiles, int fp32, size_t expected_bytes,
                                 void** output, char* error, size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || !output || tiles < 2 || tiles > 32 || (fp32 != 0 && fp32 != 1))
      throw std::invalid_argument("invalid spatial XC batch");
    *output = nullptr;
    auto& p = *static_cast<GridPlan*>(pointer);
    std::lock_guard<std::mutex> lock(p.context.mutex);
    p.context.check_device();
    if (!p.local || !fp32_tiled_xc_admitted(p.active_capacity, p.capacity, 2, 4))
      throw std::invalid_argument("spatial XC batch shape is not admitted");
    auto batch = std::make_unique<SpatialXcBatch>();
    batch->allocate(p.context, tiles, p.capacity, p.active_capacity, p.jets, fp32 != 0,
                    expected_bytes);
    auto* handle = batch.get();
    p.xc_batches.push_back(std::move(batch));
    *output = handle;
  });
}

int grid_cuda_xc_batch_destroy_v1(void* pointer, void* batch, char* error, size_t size) {
  return guarded(error, size, [&] {
    if (!pointer) throw std::invalid_argument("null spatial XC owner");
    auto& p = *static_cast<GridPlan*>(pointer);
    std::lock_guard<std::mutex> lock(p.context.mutex);
    const auto found = std::find_if(p.xc_batches.begin(), p.xc_batches.end(),
                                    [&](const auto& value) { return value.get() == batch; });
    if (found == p.xc_batches.end()) throw std::invalid_argument("stale spatial XC batch");
    p.xc_batches.erase(found);
  });
}

/** Copy a validated generation into a bounded slot. Publication waits for the
 * last tile; producer errors and compensated low words survive every flush. */
int grid_cuda_xc_batch_enqueue_v1(void* pointer, void* batch, std::uint64_t generation,
                                  int evaluator, int restricted, int reset, int download,
                                  const double* weights, size_t npoint, double* integrals,
                                  double* potential, char* error, size_t size) {
  return guarded(error, size, [&] {
    const unsigned ingredients = evaluator == 0   ? 1U
                                 : evaluator == 1 ? 3U
                                 : evaluator >= 2 ? grid_custom_xc_mask
                                                  : 0U;
    if (!pointer || !weights || !integrals || !ingredients ||
        (restricted != 0 && restricted != 1) || (reset != 0 && reset != 1) ||
        (download != 0 && download != 1) || (download && !potential))
      throw std::invalid_argument("invalid spatial XC batch task");
    auto& p = *static_cast<GridPlan*>(pointer);
    auto& ctx = p.context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    ctx.check_device();
    const auto found = std::find_if(p.xc_batches.begin(), p.xc_batches.end(),
                                    [&](const auto& value) { return value.get() == batch; });
    if (found == p.xc_batches.end()) throw std::invalid_argument("stale spatial XC batch");
    auto& b = **found;
    if (!p.view_ready || !p.features_ready || generation != p.generation ||
        npoint != p.last_points || !npoint || !p.last_active ||
        p.jets < ((ingredients & 2U) ? 4U : 1U) || (p.feature_mask & ingredients) != ingredients)
      throw std::invalid_argument("stale or incompatible spatial XC batch task");
    for (size_t i = 0; i < npoint; ++i)
      if (!std::isfinite(weights[i])) throw std::invalid_argument("nonfinite XC weight");
    if (reset) {
      b.queued = 0;
      b.evaluator = evaluator;
      b.restricted = restricted != 0;
    } else if (b.evaluator != evaluator || b.restricted != (restricted != 0)) {
      throw std::invalid_argument("spatial XC batch requires a consistent execution binding");
    }
    const size_t slot = b.queued, active = p.last_active;
    auto& tile = b.host.at(slot);
    tile = {slot * b.capacity,
            npoint,
            active,
            slot * b.active,
            slot * b.jets * b.capacity * b.active,
            slot * 8 * b.capacity * b.active,
            slot * 2 * b.active * b.active};
    ctx.section(true, ctx.metrics.input_ms, [&] {
      if (reset) {
        cuda_check(cudaMemsetAsync(b.totals, 0, 6 * sizeof(double), ctx.stream));
        cuda_check(cudaMemsetAsync(b.errors.get() + b.tiles, 0, sizeof(int), ctx.stream));
        cuda_check(cudaMemsetAsync(p.potential, 0, 2 * p.nao * p.nao * sizeof(double), ctx.stream));
      }
      cuda_check(cudaMemcpyAsync(b.ao + tile.ao_offset, p.ao,
                                 b.jets * npoint * active * sizeof(double),
                                 cudaMemcpyDeviceToDevice, ctx.stream));
      cuda_check(cudaMemcpyAsync(b.features + 13 * tile.begin, p.features,
                                 13 * npoint * sizeof(double), cudaMemcpyDeviceToDevice,
                                 ctx.stream));
      cuda_check(cudaMemcpyAsync(b.weights + tile.begin, weights, npoint * sizeof(double),
                                 cudaMemcpyHostToDevice, ctx.stream));
      if (!p.last_identity_map)
        cuda_check(cudaMemcpyAsync(b.maps.get() + tile.map_offset, p.current_ao_ids,
                                   active * sizeof(size_t), cudaMemcpyDeviceToDevice, ctx.stream));
      cuda_check(cudaMemcpyAsync(b.errors.get() + slot, ctx.error, sizeof(int),
                                 cudaMemcpyDeviceToDevice, ctx.stream));
    });
    ++b.queued;
    if (b.queued == b.tiles || download)
      b.flush(ctx, evaluator, restricted != 0, ingredients, p.nao, p.potential);
    std::fill(integrals, integrals + 3, 0.0);
    if (download) {
      int failure = 0;
      fold_compensated_xc_totals<<<1, 32, 0, ctx.stream>>>(b.totals, b.errors.get() + b.tiles);
      cuda_check(cudaGetLastError());
      ctx.section(true, ctx.metrics.output_ms, [&] {
        cuda_check(cudaMemcpyAsync(&failure, b.errors.get() + b.tiles, sizeof(int),
                                   cudaMemcpyDeviceToHost, ctx.stream));
        cuda_check(cudaMemcpyAsync(integrals, b.totals, 3 * sizeof(double), cudaMemcpyDeviceToHost,
                                   ctx.stream));
        cuda_check(cudaMemcpyAsync(potential, p.potential, 2 * p.nao * p.nao * sizeof(double),
                                   cudaMemcpyDeviceToHost, ctx.stream));
      });
      if (failure) throw std::runtime_error("invalid or nonfinite CUDA XC output");
      b.evaluator = -1;  // Publication ends this execution; the next one must reset.
    }
  });
}

/** Optional host input/output serves diagnostics. A native XC consumer writes
 * local_potential on the borrowed stream and passes null host buffers. */
int grid_cuda_scatter_v1(void* pointer, std::uint64_t generation, const double* host_local,
                         int reset, double* host_global, char* error, size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || (reset != 0 && reset != 1)) throw std::invalid_argument("invalid grid scatter");
    auto& p = *static_cast<GridPlan*>(pointer);
    auto& ctx = p.context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    ctx.check_device();
    if (!p.local || !p.view_ready || generation != p.generation)
      throw std::invalid_argument("stale local grid view");
    const size_t count = 2 * p.last_active * p.last_active;
    ctx.section(true, ctx.metrics.input_ms, [&] {
      cuda_check(cudaMemsetAsync(ctx.error, 0, sizeof(int), ctx.stream));
      if (reset) cuda_check(cudaMemsetAsync(p.potential, 0, 2 * p.nao * p.nao * 8, ctx.stream));
      if (host_local && count) {
        for (size_t i = 0; i < count; ++i)
          if (!std::isfinite(host_local[i])) throw std::invalid_argument("nonfinite local matrix");
        cuda_check(cudaMemcpyAsync(p.local_potential, host_local, count * 8, cudaMemcpyHostToDevice,
                                   ctx.stream));
      }
    });
    if (count)
      ctx.section(true, ctx.metrics.packing_ms, [&] {
        scatter_matrix<<<blocks(count, 128), 128, 0, ctx.stream>>>(
            p.local_potential, p.last_identity_map ? nullptr : p.current_ao_ids, p.nao,
            p.last_active, p.potential, ctx.error);
        cuda_check(cudaGetLastError());
        generativeqc::dft::AoGridWork::accumulate(p.work_metrics.scatter_passes, 1);
        generativeqc::dft::AoGridWork::accumulate(p.work_metrics.scatter_elements, count);
      });
    int failure = 0;
    ctx.section(true, ctx.metrics.output_ms, [&] {
      cuda_check(
          cudaMemcpyAsync(&failure, ctx.error, sizeof(int), cudaMemcpyDeviceToHost, ctx.stream));
      if (host_global)
        cuda_check(cudaMemcpyAsync(host_global, p.potential, 2 * p.nao * p.nao * 8,
                                   cudaMemcpyDeviceToHost, ctx.stream));
    });
    if (failure) throw std::runtime_error("nonfinite local grid consumer output");
  });
}
/** Additive lowering diagnostics; strings point to immutable generated metadata.
 * Work counts refer to submitted nonempty projections, including only requested
 * jets and actually executed spin/orbital panels. All counters are cumulative. */
int grid_cuda_lowering_v1(void* pointer, const char** labels, size_t* work, double* prepare_seconds,
                          char* error, size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || !labels || !work || !prepare_seconds)
      throw std::invalid_argument("null grid lowering diagnostics");
    auto& p = *static_cast<GridPlan*>(pointer);
    std::lock_guard<std::mutex> lock(p.context.mutex);
    p.context.check_device();
    const auto& candidate = p.projection->candidate();
    labels[0] = candidate.provider.data();
    labels[1] = candidate.identity.data();
    labels[2] = candidate.precision_identity.data();
    labels[3] = candidate.semantic_identity.data();
    work[0] = p.projection->calls();
    work[1] = p.projection->summands();
    work[2] = p.projection->selected().binding_bytes;
    work[3] = generativeqc::tensor::PreparedBoundedContraction::host_reservation;
    work[4] = 1;  // Exactly one preparation per grid owner, never per tile.
    *prepare_seconds = p.projection_prepare_seconds;
  });
}
#if GENERATIVEQC_TEST_HOOKS
void grid_cuda_lowering_unavailable_for_test(bool unavailable) {
  generativeqc::tensor::contraction_libraries_unavailable_for_test = unavailable;
}
#endif
int grid_cuda_metrics_v1(void* pointer, Metrics* metrics, int* versions, char* error, size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || !metrics || !versions) throw std::invalid_argument("null grid metrics");
    auto& ctx = static_cast<GridPlan*>(pointer)->context;
    std::lock_guard<std::mutex> lock(ctx.mutex);
    ctx.check_device();
    *metrics = ctx.metrics;
    metrics->observed_device_delta = ctx.device_delta();
    cuda_check(cudaRuntimeGetVersion(versions));
    cuda_check(cudaDriverGetVersion(versions + 1));
    versions[2] = static_cast<GridPlan*>(pointer)->projection->provider_version();
  });
}
/** Opt-in intrusive stage timing. Normal resident leases keep their deferred
 * error gate and never synchronize solely to report these stage durations. */
int grid_cuda_profile_stages_v1(void* pointer, int enabled, char* error, size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || (enabled != 0 && enabled != 1))
      throw std::invalid_argument("invalid AO/grid profiling mode");
    auto& p = *static_cast<GridPlan*>(pointer);
    std::lock_guard<std::mutex> lock(p.context.mutex);
    p.context.check_device();
    p.profile_stages = enabled;
  });
}
int grid_cuda_work_metrics_v1(void* pointer, generativeqc::dft::AoGridWork* output, char* error,
                              size_t size) {
  return guarded(error, size, [&] {
    if (!pointer || !output) throw std::invalid_argument("null AO/grid work metrics");
    auto& p = *static_cast<GridPlan*>(pointer);
    std::lock_guard<std::mutex> lock(p.context.mutex);
    p.context.check_device();
    *output = p.work_metrics;
  });
}
}
