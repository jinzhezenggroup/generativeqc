#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "dft/ao_grid.hpp"
#include "dft/cuda_cosx.hpp"
#include "dft/cuda_grid_storage.hpp"
#include "dft/grid_task_view.cuh"
#include "generated_cosx_contractions.cuh"
#include "generated_cosx_one_electron_values.cuh"
#include "generativeqc/generativeqc.h"
#include "molecule/basis.hpp"

extern "C" {
int grid_cuda_create_v2(int device, int major, int minor, const size_t* dimensions,
                        const double* basis, size_t capacity, unsigned order, size_t expected_bytes,
                        size_t active_capacity, void** output, char* error, size_t size);
void grid_cuda_destroy_v1(void* pointer);
int grid_cuda_run_selected_v1(void* pointer, const double* points, size_t npoint, int features,
                              const size_t* ao_ids, size_t active, double* feature_output,
                              double* jet_output, char* error, size_t size);
int grid_cuda_view_v1(void* pointer, generativeqc::dft::GridTaskView* output, char* error,
                      size_t size);
int grid_cuda_basis_v1(void* pointer, generativeqc::dft::GridBasisView* output, char* error,
                       size_t size);
}

#if defined(GENERATIVEQC_TEST_HOOKS)
extern "C" void cosx_contraction_qualification_for_test(unsigned mask, bool unavailable) {
  generativeqc::tensor::contraction_sites_qualification_for_test =
      (mask & 1U ? 5U : 0U) | (mask & 2U ? 10U : 0U) | (mask & 4U ? 48U : 0U);
  generativeqc::tensor::contraction_sites_unavailable_for_test = unavailable;
}
#endif

namespace generativeqc::dft {
namespace {

void check(cudaError_t status) {
  if (status == cudaErrorMemoryAllocation) throw std::bad_alloc();
  if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

void checked_status(int status, const char* detail) {
  if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
  if (status != 0) throw std::runtime_error(detail);
}

std::size_t add(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::overflow_error("CUDA COSX resource size overflow");
  return a + b;
}
std::size_t mul(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("CUDA COSX resource size overflow");
  return a * b;
}

std::size_t grid_bytes(const AoBasis& basis, std::size_t capacity) {
  // The live grid owns the arena layout, including its local-operations panel.
  return cuda_grid_storage(basis.packed.size(), basis.nao, capacity, 1, basis.nao).allocation_bytes;
}

CudaCosxStagingDiagnostic staging_diagnostic(const AoBasis& basis, std::size_t npoint,
                                             std::size_t requested_tile) {
  if (!npoint || !requested_tile) throw std::invalid_argument("invalid CUDA COSX resource shape");
  const std::size_t tile_points = std::min(npoint, requested_tile);
  const std::size_t matrix = mul(basis.nao, basis.nao);
  const std::size_t grid = grid_bytes(basis, tile_points);
  const std::size_t cosx_doubles =
      add(add(add(matrix, mul(tile_points, matrix)), tile_points),
          add(add(mul(tile_points, basis.nao), mul(tile_points, basis.nao)), add(matrix, matrix)));
  CudaCosxStagingDiagnostic out{basis.nao,
                                npoint,
                                tile_points,
                                grid,
                                add(mul(cosx_doubles, sizeof(double)), sizeof(int)),
                                0,
                                0,
                                mul(tile_points, matrix),
                                mul(tile_points, basis.nao),
                                true,
                                true,
                                true};
  out.device_bytes = add(out.grid_device_bytes, out.cosx_device_bytes);
  out.contraction_host_bytes = cosx_lowering::Prepared::host_reservation;
  return out;
}

class DeviceGuard {
 public:
  explicit DeviceGuard(int device) {
    check(cudaGetDevice(&previous_));
    check(cudaSetDevice(device));
  }
  ~DeviceGuard() { cudaSetDevice(previous_); }

 private:
  int previous_{};
};

/** Input spans and output vectors may be temporary caller storage. A provider
 * failure after an upload must drain that borrow before unwinding, even when
 * the prepared plan itself survives for a later retry. Declare after DeviceGuard
 * so the fence runs on the owning device, and preserve the original failure. */
struct FailureDrain {
  cudaStream_t stream;
  int exceptions = std::uncaught_exceptions();
  ~FailureDrain() {
    if (std::uncaught_exceptions() > exceptions) (void)cudaStreamSynchronize(stream);
  }
};

template <class T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { release(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;

  void reset(std::size_t count, int device) {
    release();
    device_ = device;
    count_ = count;
    if (count_) check(cudaMalloc(&pointer_, mul(count_, sizeof(T))));
  }
  T* get() noexcept { return pointer_; }
  const T* get() const noexcept { return pointer_; }

 private:
  void release() noexcept {
    if (!pointer_) return;
    int previous = 0;
    if (cudaGetDevice(&previous) == cudaSuccess) {
      cudaSetDevice(device_);
      cudaFree(pointer_);
      cudaSetDevice(previous);
    }
    pointer_ = nullptr;
    count_ = 0;
  }

  T* pointer_{};
  std::size_t count_{};
  int device_{};
};

__device__ double finite_or_flag(double value, int* error) {
  if (!isfinite(value)) {
    atomicCAS(error, 0, 1);
    return 0.0;
  }
  return value;
}

// Decode a packed lower-triangular index tri = row * (row + 1) / 2 + col (row >= col).
// The floating-point seed is corrected with integer checks so the mapping is exact
// across the full addressable AO range without rounding drift.
__device__ __forceinline__ void decode_lower_triangle(std::size_t tri, std::size_t& row,
                                                      std::size_t& column) {
  std::size_t r =
      static_cast<std::size_t>(floor(0.5 * (sqrt(8.0 * static_cast<double>(tri) + 1.0) - 1.0)));
  while ((r + 1) * (r + 2) / 2 <= tri) ++r;
  while (r * (r + 1) / 2 > tri) --r;
  row = r;
  column = tri - r * (r + 1) / 2;
}

/** Pair-major 2D ESP evaluation: each block sweeps a single lower-triangular AO
 * pair (row >= column) across grid points in blockDim.x. Keeping (row, column)
 * uniform across every warp eliminates the 50% upper-triangle idle threads and
 * removes warp divergence across primitive counts, spherical expansion lengths,
 * and angular-momentum dispatch inside generated one::attraction(), while
 * sharing each point-independent PairGeometry across all threads in the block. */
__global__ void esp_integrals_kernel(const double* basis, std::size_t natom, std::size_t nprimitive,
                                     std::size_t nao, const double* points, std::size_t npoint,
                                     double* esp, int* error) {
  namespace one = generativeqc::scf::generated_cosx_one_electron;
  constexpr unsigned kMaxRecordTerms = 3U;
  __shared__ one::PairGeometry shared_pair;
  __shared__ double shared_primitive_weight;

  const double* primitives = basis + 3 * natom;
  const double* records = primitives + 2 * nprimitive;
  const std::size_t pair_count = nao * (nao + 1) / 2;
  const std::size_t matrix = nao * nao;

  for (std::size_t tri = blockIdx.y; tri < pair_count; tri += gridDim.y) {
    std::size_t row = 0, column = 0;
    decode_lower_triangle(tri, row, column);
    const double* first = records + 16 * row;
    const double* second = records + 16 * column;
    const auto atom_first = static_cast<std::size_t>(first[0]);
    const auto atom_second = static_cast<std::size_t>(second[0]);
    const double ax = basis[3 * atom_first + 0];
    const double ay = basis[3 * atom_first + 1];
    const double az = basis[3 * atom_first + 2];
    const double bx = basis[3 * atom_second + 0];
    const double by = basis[3 * atom_second + 1];
    const double bz = basis[3 * atom_second + 2];
    const auto first_begin = static_cast<std::size_t>(first[1]);
    const auto second_begin = static_cast<std::size_t>(second[1]);
    const auto first_count = static_cast<std::size_t>(first[2]);
    const auto second_count = static_cast<std::size_t>(second[2]);
    const auto first_terms = static_cast<unsigned>(first[3]);
    const auto second_terms = static_cast<unsigned>(second[3]);
    // Packed AO records store 4 metadata doubles + up to 3 (lx, ly, lz, coeff) terms.
    // All threads in the block share (row, column), so this guard is warp-uniform.
    if (first_terms > kMaxRecordTerms || second_terms > kMaxRecordTerms) {
      if (threadIdx.x == 0) atomicCAS(error, 0, 1);
      continue;
    }

    unsigned first_component[kMaxRecordTerms];
    unsigned second_component[kMaxRecordTerms];
    double first_coeff[kMaxRecordTerms];
    double second_coeff[kMaxRecordTerms];
    for (unsigned ti = 0; ti < first_terms; ++ti) {
      first_component[ti] = one::component_index(static_cast<unsigned>(first[4 + 4 * ti]),
                                                 static_cast<unsigned>(first[5 + 4 * ti]),
                                                 static_cast<unsigned>(first[6 + 4 * ti]));
      first_coeff[ti] = first[7 + 4 * ti];
    }
    for (unsigned tj = 0; tj < second_terms; ++tj) {
      second_component[tj] = one::component_index(static_cast<unsigned>(second[4 + 4 * tj]),
                                                  static_cast<unsigned>(second[5 + 4 * tj]),
                                                  static_cast<unsigned>(second[6 + 4 * tj]));
      second_coeff[tj] = second[7 + 4 * tj];
    }

    // Iterate in block-uniform tiles so every thread participates in __syncthreads().
    for (std::size_t point_base = std::size_t(blockIdx.x) * blockDim.x; point_base < npoint;
         point_base += std::size_t(blockDim.x) * gridDim.x) {
      const std::size_t point = point_base + threadIdx.x;
      const bool active = point < npoint;
      double cx = 0.0, cy = 0.0, cz = 0.0;
      if (active) {
        cx = points[3 * point + 0];
        cy = points[3 * point + 1];
        cz = points[3 * point + 2];
      }

      double value = 0.0;
      for (std::size_t pa = 0; pa < first_count; ++pa) {
        const std::size_t ia = first_begin + pa;
        for (std::size_t pb = 0; pb < second_count; ++pb) {
          const std::size_t ib = second_begin + pb;
          if (threadIdx.x == 0) {
            shared_pair =
                one::make_pair(primitives[2 * ia], primitives[2 * ib], ax, ay, az, bx, by, bz);
            shared_primitive_weight = primitives[2 * ia + 1] * primitives[2 * ib + 1];
          }
          __syncthreads();
          if (active) {
            const one::PairGeometry pair = shared_pair;
            const double primitive_weight = shared_primitive_weight;
            for (unsigned ti = 0; ti < first_terms; ++ti) {
              const double first_weight = primitive_weight * first_coeff[ti];
              for (unsigned tj = 0; tj < second_terms; ++tj) {
                // generated attraction is the signed V for unit positive charge.
                // ESP v1 is the positive <mu|1/|r-C||nu> operator.
                const double unit_esp =
                    -one::attraction(pair, first_component[ti], second_component[tj], cx, cy, cz);
                value += first_weight * second_coeff[tj] * unit_esp;
              }
            }
          }
          __syncthreads();
        }
      }
      if (active) {
        const double checked = finite_or_flag(value, error);
        const std::size_t base = point * matrix;
        esp[base + row * nao + column] = checked;
        if (row != column) esp[base + column * nao + row] = checked;
      }
    }
  }
}

__global__ void symmetrize_exchange_kernel(const double* raw, std::size_t nbf, double* output,
                                           int* error) {
  const std::size_t total = nbf * nbf;
  for (std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
       index += std::size_t(blockDim.x) * gridDim.x) {
    const std::size_t row = index / nbf, column = index % nbf;
    output[index] = finite_or_flag(0.5 * (raw[index] + raw[column * nbf + row]), error);
  }
}

unsigned blocks_for(std::size_t work, unsigned threads) {
  return static_cast<unsigned>(std::min<std::size_t>((work + threads - 1) / threads, 65535));
}

unsigned blocks(std::size_t work) { return blocks_for(work, 128U); }

}  // namespace

struct CudaCosxStagingPlan::Impl {
  core::System system;
  AoBasis basis;
  std::vector<double> points, weights;
  std::vector<std::size_t> ao_ids;
  std::size_t tile_points{};
  int device{};
  void* grid{};
  CudaCosxStagingDiagnostic diagnostic;
  GridBasisView device_basis{};
  std::unique_ptr<cosx_lowering::Prepared> contractions;

  DeviceBuffer<double> density;
  DeviceBuffer<double> esp;
  DeviceBuffer<double> device_weights;
  DeviceBuffer<double> projected;
  DeviceBuffer<double> potential;
  DeviceBuffer<double> raw;
  DeviceBuffer<double> exchange;
  DeviceBuffer<int> error;

  Impl(const core::System& input, std::span<const double> points_xyz,
       std::span<const double> input_weights, std::size_t requested_tile, int selected_device,
       std::size_t device_budget_bytes)
      : system(input),
        basis(system),
        points(points_xyz.begin(), points_xyz.end()),
        weights(input_weights.begin(), input_weights.end()),
        tile_points(requested_tile),
        device(selected_device) {
    if (points.empty() || points.size() % 3 || weights.size() != points.size() / 3 ||
        !tile_points || device < 0)
      throw std::invalid_argument("invalid bounded CUDA COSX staging shape");
    for (double value : points)
      if (!std::isfinite(value)) throw std::invalid_argument("nonfinite CUDA COSX point");
    for (double value : weights)
      if (!std::isfinite(value)) throw std::invalid_argument("nonfinite CUDA COSX weight");
    diagnostic = staging_diagnostic(basis, weights.size(), tile_points);
    tile_points = diagnostic.tile_points;
    diagnostic.device_budget_bytes =
        device_budget_bytes ? device_budget_bytes : diagnostic.device_bytes;
    if (diagnostic.device_bytes > diagnostic.device_budget_bytes) throw std::bad_alloc();
    ao_ids.resize(basis.nao);
    std::iota(ao_ids.begin(), ao_ids.end(), 0);

    DeviceGuard guard(device);
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device));
    const std::size_t dimensions[]{basis.natom, basis.nprimitive, basis.nao};
    char message[512]{};
    const auto expected_grid_bytes = diagnostic.grid_device_bytes;
    const int status = grid_cuda_create_v2(device, properties.major, properties.minor, dimensions,
                                           basis.packed.data(), tile_points, 0, expected_grid_bytes,
                                           basis.nao, &grid, message, sizeof(message));
    if (status == GENERATIVEQC_STATUS_OUT_OF_MEMORY) throw std::bad_alloc();
    if (status != 0 || !grid)
      throw std::runtime_error(message[0] ? message : "CUDA COSX grid preparation failed");
    try {
      checked_status(grid_cuda_basis_v1(grid, &device_basis, message, sizeof(message)),
                     message[0] ? message : "CUDA COSX packed-basis view failed");
      if (device_basis.version != 1 || device_basis.natom != basis.natom ||
          device_basis.nprimitive != basis.nprimitive || device_basis.nao != basis.nao ||
          !device_basis.basis || !device_basis.stream)
        throw std::runtime_error("CUDA COSX received an incompatible packed-basis view");

      const std::size_t matrix = mul(basis.nao, basis.nao);
      density.reset(matrix, device);
      esp.reset(mul(tile_points, matrix), device);
      device_weights.reset(tile_points, device);
      projected.reset(mul(tile_points, basis.nao), device);
      potential.reset(mul(tile_points, basis.nao), device);
      raw.reset(matrix, device);
      exchange.reset(matrix, device);
      error.reset(1, device);
      // All full/tail sites borrow the already established grid stream. The
      // shared tensor owner selects and retains optional provider resources.
      contractions = cosx_lowering::prepare(
          basis.nao, tile_points, weights.size() % tile_points, device_basis.stream,
          diagnostic.device_budget_bytes - diagnostic.device_bytes);
      diagnostic.contraction_host_bytes = cosx_lowering::Prepared::host_reservation;
      diagnostic.provider_allowance = contractions->provider_bytes();
      diagnostic.retained_provider_bytes = contractions->retained_provider_bytes();
      diagnostic.provider_version = contractions->provider_version();
      diagnostic.contraction_device = device;
      diagnostic.compute_major = properties.major;
      diagnostic.compute_minor = properties.minor;
      diagnostic.runtime_version = contractions->runtime_version();
      diagnostic.contraction_prepare_seconds = contractions->prepare_seconds();
      diagnostic.device_bytes = add(diagnostic.device_bytes, diagnostic.provider_allowance);
    } catch (...) {
      contractions.reset();
      grid_cuda_destroy_v1(grid);
      grid = nullptr;
      throw;
    }
  }

  ~Impl() {
    // Grid Context and each DeviceBuffer already select their owning device
    // during nonthrowing teardown; never construct a throwing guard here.
    contractions.reset();  // The provider drains its borrowed stream before grid destruction.
    if (grid) grid_cuda_destroy_v1(grid);
  }

  CosxReferenceResult build(std::span<const double> host_density,
                            CosxDensityConvention convention) {
    const std::size_t n = basis.nao, matrix = mul(n, n);
    if (host_density.size() != matrix)
      throw std::invalid_argument("CUDA COSX density does not match the AO basis");
    for (double value : host_density)
      if (!std::isfinite(value)) throw std::invalid_argument("nonfinite CUDA COSX density");
    if (convention != CosxDensityConvention::spin_resolved &&
        convention != CosxDensityConvention::rhf_spin_summed)
      throw std::invalid_argument("unknown CUDA COSX density convention");

    DeviceGuard guard(device);
    bool initialized = false;
    FailureDrain failure_drain{device_basis.stream};
    char message[512]{};
    for (std::size_t begin = 0; begin < weights.size(); begin += tile_points) {
      const std::size_t count = std::min(tile_points, weights.size() - begin);
      checked_status(
          grid_cuda_run_selected_v1(grid, points.data() + 3 * begin, count, 0, ao_ids.data(), n,
                                    nullptr, nullptr, message, sizeof(message)),
          message[0] ? message : "CUDA COSX AO tile failed");
      GridTaskView view{};
      checked_status(grid_cuda_view_v1(grid, &view, message, sizeof(message)),
                     message[0] ? message : "CUDA COSX AO view failed");
      if (view.version != 1 || view.npoint != count || view.nao != n || view.nactive != n ||
          view.jets != 1 || !view.ao || !view.stream)
        throw std::runtime_error("CUDA COSX received an incompatible AO task view");

      if (!initialized) {
        check(cudaMemcpyAsync(density.get(), host_density.data(), matrix * sizeof(double),
                              cudaMemcpyHostToDevice, view.stream));
        check(cudaMemsetAsync(raw.get(), 0, matrix * sizeof(double), view.stream));
        check(cudaMemsetAsync(error.get(), 0, sizeof(int), view.stream));
        initialized = true;
      }
      const std::size_t pair_count = n * (n + 1) / 2;
      const unsigned esp_threads = count <= 32 ? 32U : (count <= 64 ? 64U : 128U);
      const dim3 esp_grid(blocks_for(count, esp_threads),
                          static_cast<unsigned>(std::min<std::size_t>(pair_count, 65535)));
      esp_integrals_kernel<<<esp_grid, esp_threads, 0, view.stream>>>(
          device_basis.basis, device_basis.natom, device_basis.nprimitive, n, view.points, count,
          esp.get(), error.get());
      check(cudaGetLastError());
      check(cudaMemcpyAsync(device_weights.get(), weights.data() + begin, count * sizeof(double),
                            cudaMemcpyHostToDevice, view.stream));

      const std::size_t site = count == tile_points ? 0 : 2;
      contractions->execute(site, view.stream, view.ao, density.get(), projected.get(),
                            error.get());
      contractions->execute(count == tile_points ? 4 : 5, view.stream, esp.get(), projected.get(),
                            potential.get(), error.get(), device_weights.get());
      contractions->execute(site + 1, view.stream, view.ao, potential.get(), raw.get(),
                            error.get());
    }

    GridTaskView final_view{};
    checked_status(grid_cuda_view_v1(grid, &final_view, message, sizeof(message)),
                   message[0] ? message : "CUDA COSX final AO view failed");
    symmetrize_exchange_kernel<<<blocks(matrix), 128, 0, final_view.stream>>>(
        raw.get(), n, exchange.get(), error.get());
    check(cudaGetLastError());

    CosxReferenceResult result;
    result.nbf = n;
    result.npoint = weights.size();
    result.spec = {};
    result.convention = convention;
    result.raw_exchange.resize(matrix);
    result.exchange.resize(matrix);
    int failure = 0;
    // This guard is younger than the result vectors and error scalar, so it
    // drains their D2H borrows before those local targets are destroyed.
    FailureDrain output_failure_drain{final_view.stream};
    check(cudaMemcpyAsync(result.raw_exchange.data(), raw.get(), matrix * sizeof(double),
                          cudaMemcpyDeviceToHost, final_view.stream));
    check(cudaMemcpyAsync(result.exchange.data(), exchange.get(), matrix * sizeof(double),
                          cudaMemcpyDeviceToHost, final_view.stream));
    check(cudaMemcpyAsync(&failure, error.get(), sizeof(int), cudaMemcpyDeviceToHost,
                          final_view.stream));
    check(cudaStreamSynchronize(final_view.stream));
    if (failure) throw std::runtime_error("nonfinite CUDA COSX staging result");

    double contraction = 0.0;
    for (std::size_t element = 0; element < matrix; ++element)
      contraction += host_density[element] * result.exchange[element];
    result.exchange_energy =
        (convention == CosxDensityConvention::rhf_spin_summed ? -0.25 : -0.5) * contraction;
    if (!std::isfinite(result.exchange_energy))
      throw std::runtime_error("nonfinite CUDA COSX exchange energy");
    return result;
  }
};

CudaCosxStagingDiagnostic cuda_cosx_staging_diagnostic(const core::System& system,
                                                       std::size_t npoint,
                                                       std::size_t tile_points) {
  return staging_diagnostic(AoBasis(system), npoint, tile_points);
}

CudaCosxStagingPlan::CudaCosxStagingPlan(const core::System& system,
                                         std::span<const double> points_xyz,
                                         std::span<const double> weights, std::size_t tile_points,
                                         int device, std::size_t device_budget_bytes)
    : impl_(std::make_unique<Impl>(system, points_xyz, weights, tile_points, device,
                                   device_budget_bytes)) {}
CudaCosxStagingPlan::~CudaCosxStagingPlan() = default;

CosxReferenceResult CudaCosxStagingPlan::build(std::span<const double> density,
                                               CosxDensityConvention convention) {
  return impl_->build(density, convention);
}

const CudaCosxStagingDiagnostic& CudaCosxStagingPlan::diagnostic() const noexcept {
  impl_->diagnostic.contractions = impl_->contractions->diagnostics();
  return impl_->diagnostic;
}

}  // namespace generativeqc::dft
