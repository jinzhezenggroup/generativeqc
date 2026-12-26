#include <cusolverDn.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <vector>

#include "dft/ao_grid.hpp"
#include "dft/cuda_grid_api.hpp"
#include "dft/electronic_properties_cuda.hpp"
#include "methods/method.hpp"
#include "runtime/bounded_workspace.hpp"
#include "scf/cuda/one_electron_native_overlap.cuh"
#include "solver/cuda/symmetric_eigen_handles.hpp"
#include "tensor/cuda_runtime.cuh"
#include "tensor/cuda_square_linalg.hpp"

namespace generativeqc::dft {
namespace {
using generativeqc_tensor::blas_check;
using generativeqc_tensor::cuda_check;
using runtime::OwnedCudaBuffer;
using namespace scf::cuda_execution;

/** Drain asynchronous provider work before borrowed host workspace and caller
 * output buffers can leave scope, including allocation/submission failures. */
struct StreamCompletion {
  cudaStream_t stream;
  ~StreamCompletion() { (void)cudaStreamSynchronize(stream); }
};

unsigned blocks(std::size_t count) {
  return static_cast<unsigned>(std::min<std::size_t>((count + 127) / 128, 65535));
}

__device__ inline double warp_reduce_sum(double val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffu, val, offset);
  }
  return val;
}

/** The packed AO weights already contain public Cartesian/spherical
 * normalization. Position raises only the ket polynomial: r=(r-B)+B.
 * Launch only the upper triangle (row >= column) and build the separable 1D
 * Obara-Saika overlap tables once per primitive pair (up to ket order + 1 for
 * dipole lifting) so Cartesian expansion terms share all three axis tables. */
__global__ void position_overlap(const double* basis, std::size_t natom, std::size_t nprimitive,
                                 std::size_t nao, bool position, double* overlap, double* moments) {
  const auto fill_overlap_1d_table =
      [](double alpha, double beta, double exponent, double reduced, double inverse_two_exponent,
         double sqrt_pi_over_exponent, double first_coord, double second_coord, unsigned max_first,
         unsigned max_second,
         double (&table)[kMaximumAngularMomentum + 1][kMaximumAngularMomentum + 2]) {
        const double product = (alpha * first_coord + beta * second_coord) / exponent;
        const double difference = first_coord - second_coord;
        table[0][0] = sqrt_pi_over_exponent * exp(-reduced * difference * difference);
        const double product_first = product - first_coord;
        const double product_second = product - second_coord;
        for (unsigned i = 1; i <= max_first; ++i) {
          table[i][0] = product_first * table[i - 1][0];
          if (i > 1) {
            table[i][0] += static_cast<double>(i - 1) * inverse_two_exponent * table[i - 2][0];
          }
        }
        for (unsigned j = 1; j <= max_second; ++j) {
          table[0][j] = product_second * table[0][j - 1];
          if (j > 1) {
            table[0][j] += static_cast<double>(j - 1) * inverse_two_exponent * table[0][j - 2];
          }
          for (unsigned i = 1; i <= max_first; ++i) {
            table[i][j] = product_first * table[i - 1][j] +
                          static_cast<double>(j) * inverse_two_exponent * table[i - 1][j - 1];
            if (i > 1) {
              table[i][j] += static_cast<double>(i - 1) * inverse_two_exponent * table[i - 2][j];
            }
          }
        }
      };
  const auto* primitives = basis + 3 * natom;
  const auto* aos = primitives + 2 * nprimitive;
  const auto square = nao * nao;
  const auto npairs = nao * (nao + 1) / 2;
  for (std::size_t pair = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; pair < npairs;
       pair += std::size_t(blockDim.x) * gridDim.x) {
    std::size_t row =
        static_cast<std::size_t>((sqrt(8.0 * static_cast<double>(pair) + 1.0) - 1.0) * 0.5);
    while ((row + 1) * (row + 2) / 2 <= pair) ++row;
    while (row * (row + 1) / 2 > pair) --row;
    const std::size_t column = pair - row * (row + 1) / 2;
    const std::size_t index = row * nao + column;
    const auto* bra = aos + 16 * row;
    const auto* ket = aos + 16 * column;
    const auto* first_center = basis + 3 * static_cast<std::size_t>(bra[0]);
    const auto* second_center = basis + 3 * static_cast<std::size_t>(ket[0]);
    const double fx = first_center[0], fy = first_center[1], fz = first_center[2];
    const double sx = second_center[0], sy = second_center[1], sz = second_center[2];

    const unsigned first_terms = static_cast<unsigned>(bra[3]);
    const unsigned second_terms = static_cast<unsigned>(ket[3]);
    unsigned max_ax = 0, max_ay = 0, max_az = 0;
    unsigned max_bx = 0, max_by = 0, max_bz = 0;
    for (unsigned t = 0; t < first_terms; ++t) {
      const auto* term = bra + 4 + 4 * t;
      max_ax = max(max_ax, static_cast<unsigned>(term[0]));
      max_ay = max(max_ay, static_cast<unsigned>(term[1]));
      max_az = max(max_az, static_cast<unsigned>(term[2]));
    }
    for (unsigned t = 0; t < second_terms; ++t) {
      const auto* term = ket + 4 + 4 * t;
      max_bx = max(max_bx, static_cast<unsigned>(term[0]));
      max_by = max(max_by, static_cast<unsigned>(term[1]));
      max_bz = max(max_bz, static_cast<unsigned>(term[2]));
    }
    const unsigned raise = position ? 1u : 0u;
    const std::size_t first_begin = static_cast<std::size_t>(bra[1]);
    const std::size_t first_end = first_begin + static_cast<std::size_t>(bra[2]);
    const std::size_t second_begin = static_cast<std::size_t>(ket[1]);
    const std::size_t second_end = second_begin + static_cast<std::size_t>(ket[2]);

    double value = 0, axes[3]{};
    double ox[kMaximumAngularMomentum + 1][kMaximumAngularMomentum + 2];
    double oy[kMaximumAngularMomentum + 1][kMaximumAngularMomentum + 2];
    double oz[kMaximumAngularMomentum + 1][kMaximumAngularMomentum + 2];

    for (std::size_t first_primitive = first_begin; first_primitive < first_end;
         ++first_primitive) {
      const double alpha = primitives[2 * first_primitive];
      const double ca = primitives[2 * first_primitive + 1];
      for (std::size_t second_primitive = second_begin; second_primitive < second_end;
           ++second_primitive) {
        const double beta = primitives[2 * second_primitive];
        const double primitive_weight = ca * primitives[2 * second_primitive + 1];
        const double exponent = alpha + beta;
        const double reduced = alpha * beta / exponent;
        const double inverse_two_exponent = 0.5 / exponent;
        const double sqrt_pi_over_exponent = sqrt(kPi / exponent);
        fill_overlap_1d_table(alpha, beta, exponent, reduced, inverse_two_exponent,
                              sqrt_pi_over_exponent, fx, sx, max_ax, max_bx + raise, ox);
        fill_overlap_1d_table(alpha, beta, exponent, reduced, inverse_two_exponent,
                              sqrt_pi_over_exponent, fy, sy, max_ay, max_by + raise, oy);
        fill_overlap_1d_table(alpha, beta, exponent, reduced, inverse_two_exponent,
                              sqrt_pi_over_exponent, fz, sz, max_az, max_bz + raise, oz);
        for (unsigned first_term = 0; first_term < first_terms; ++first_term) {
          const auto* bra_term = bra + 4 + 4 * first_term;
          const unsigned ax = static_cast<unsigned>(bra_term[0]);
          const unsigned ay = static_cast<unsigned>(bra_term[1]);
          const unsigned az = static_cast<unsigned>(bra_term[2]);
          const double bra_w = primitive_weight * bra_term[3];
          for (unsigned second_term = 0; second_term < second_terms; ++second_term) {
            const auto* ket_term = ket + 4 + 4 * second_term;
            const unsigned bx = static_cast<unsigned>(ket_term[0]);
            const unsigned by = static_cast<unsigned>(ket_term[1]);
            const unsigned bz = static_cast<unsigned>(ket_term[2]);
            const double weight = bra_w * ket_term[3];
            const double tx = ox[ax][bx];
            const double ty = oy[ay][by];
            const double tz = oz[az][bz];
            const double base = tx * ty * tz;
            value += weight * base;
            if (position) {
              axes[0] += weight * (ox[ax][bx + 1] * ty * tz + sx * base);
              axes[1] += weight * (tx * oy[ay][by + 1] * tz + sy * base);
              axes[2] += weight * (tx * ty * oz[az][bz + 1] + sz * base);
            }
          }
        }
      }
    }
    overlap[index] = overlap[column * nao + row] = value;
    if (position)
      for (unsigned axis = 0; axis < 3; ++axis)
        moments[axis * square + index] = moments[axis * square + column * nao + row] = axes[axis];
  }
}

__global__ void sum_density(const double* source, std::size_t square, unsigned spins,
                            double* total) {
  for (std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < square;
       index += std::size_t(blockDim.x) * gridDim.x)
    total[index] = source[index] + (spins == 2 ? source[square + index] : 0.0);
}

__global__ void dipole_reduce(const double* density, const double* moments, const double* basis,
                              const double* nuclei, std::size_t natom, std::size_t square,
                              double* output) {
  constexpr unsigned kWarps = 128u / 32u;
  __shared__ double s_warp[kWarps];
  const unsigned axis = blockIdx.x;
  double value = 0;
  for (std::size_t index = threadIdx.x; index < square; index += blockDim.x)
    value -= density[index] * moments[axis * square + index];
  for (std::size_t atom = threadIdx.x; atom < natom; atom += blockDim.x)
    value += nuclei[atom] * basis[3 * atom + axis];
  value = warp_reduce_sum(value);
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  if (lane == 0u) s_warp[warp] = value;
  __syncthreads();
  if (warp == 0u) {
    double sum = warp_reduce_sum(lane < kWarps ? s_warp[lane] : 0.0);
    if (lane == 0u) output[axis] = sum;
  }
}

/** cuSOLVER overwrites column-major eigenvectors. Scale columns by sqrt(s)
 * before V sqrt(s) V^T; keep the original AO normalization and full rank. */
__global__ void scale_vectors(const double* vectors, const double* values, std::size_t nao,
                              double* scaled, int* error) {
  for (std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < nao * nao;
       index += std::size_t(blockDim.x) * gridDim.x) {
    const double eigenvalue = values[index / nao];
    if (!(eigenvalue > 0) || !isfinite(eigenvalue)) atomicExch(error, 1);
    scaled[index] = vectors[index] * sqrt(eigenvalue);
  }
}

__global__ void atomic_charges(const double* basis, const double* nuclei, std::size_t natom,
                               std::size_t nprimitive, std::size_t nao, const double* density,
                               const double* overlap, const double* lowdin_matrix, double* output) {
  // One 128-thread block per atom gives coalesced row-wise contractions across
  // density and overlap instead of serial O(nao^2) single-thread loops per atom.
  constexpr unsigned kWarps = 128u / 32u;
  __shared__ double s_mulliken[kWarps];
  const auto* aos = basis + 3 * natom + 2 * nprimitive;
  const unsigned lane = threadIdx.x & 31u;
  const unsigned warp = threadIdx.x >> 5;
  for (std::size_t atom = blockIdx.x; atom < natom; atom += gridDim.x) {
    double mulliken = 0.0;
    double lowdin = 0.0;
    for (std::size_t row = 0; row < nao; ++row) {
      if (static_cast<std::size_t>(aos[16 * row]) != atom) continue;
      if (threadIdx.x == 0u) lowdin += lowdin_matrix[row * nao + row];
      const double* d_row = density + row * nao;
      const double* s_row = overlap + row * nao;
      for (std::size_t column = threadIdx.x; column < nao; column += blockDim.x)
        mulliken += d_row[column] * s_row[column];
    }
    mulliken = warp_reduce_sum(mulliken);
    if (lane == 0u) s_mulliken[warp] = mulliken;
    __syncthreads();
    if (warp == 0u) {
      const double total_mulliken = warp_reduce_sum(lane < kWarps ? s_mulliken[lane] : 0.0);
      if (lane == 0u) {
        output[atom] = nuclei[atom] - total_mulliken;
        output[natom + atom] = nuclei[atom] - lowdin;
      }
    }
    __syncthreads();
  }
}

__global__ void combine_features(const double* features, std::size_t count, bool spin,
                                 double* output, int* error) {
  for (std::size_t point = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; point < count;
       point += std::size_t(blockDim.x) * gridDim.x) {
    const double value = features[point] + (spin ? -1.0 : 1.0) * features[5 * count + point];
    if (!isfinite(value)) atomicExch(error, 1);
    output[point] = value;
  }
}

void solver_check(std::uint32_t status) {
  if (status == CUSOLVER_STATUS_ALLOC_FAILED) throw std::bad_alloc();
  if (status != 0)
    throw methods::MethodError(GENERATIVEQC_STATUS_CUDA_ERROR,
                               "electronic-property cuSOLVER status " + std::to_string(status));
}

void grid_check(int status, const char* error) {
  if (status != 0) throw methods::MethodError(static_cast<generativeqc_status>(status), error);
}

class PropertyState final : public CudaElectronicProperties {
 public:
  PropertyState(const core::System& system, int device, std::size_t capacity)
      : basis_(system), device_(device), capacity_(capacity) {}

  void initialize(const core::System& system, const double* density, std::size_t count) {
    const auto square = runtime::size_mul(basis_.nao, basis_.nao);
    if (count != square && count != runtime::size_mul(2, square))
      throw std::invalid_argument("CUDA property density size mismatch");
    spins_ = count == square ? 1 : 2;
    for (std::size_t index = 0; index < count; ++index) {
      const double value = density[index];
      const double transpose =
          density[(index / square * basis_.nao + index % basis_.nao) * basis_.nao +
                  index / basis_.nao % basis_.nao];
      if (!std::isfinite(value) ||
          std::abs(value - transpose) >
              1e-12 + 1e-10 * std::max(std::abs(value), std::abs(transpose)))
        throw std::invalid_argument("CUDA property density must be finite and symmetric");
    }
    runtime::CudaDeviceScope guard(device_, cuda_check);
    cudaDeviceProp properties{};
    cuda_check(cudaGetDeviceProperties(&properties, device_));
    major_ = properties.major;
    minor_ = properties.minor;
    context_.prepare(device_, major_, minor_, 256 + (4U << 20), 0, 256, 4U << 20, 96U << 20, true);
    packed_.allocate(device_, basis_.packed.size());
    density_.allocate(device_, count);
    total_.allocate(device_, square);
    nuclei_.allocate(device_, basis_.natom);
    std::vector<double> nuclei;
    for (const auto& atom : system.atoms) nuclei.push_back(atom.atomic_number);
    StreamCompletion completion{context_.stream};
    upload(packed_.get(), basis_.packed.data(), basis_.packed.size());
    upload(density_.get(), density, count);
    upload(nuclei_.get(), nuclei.data(), nuclei.size());
    sum_density<<<blocks(square), 128, 0, context_.stream>>>(density_.get(), square, spins_,
                                                             total_.get());
    cuda_check(cudaGetLastError());
    cuda_check(cudaStreamSynchronize(context_.stream));
  }

  ~PropertyState() override {
    if (grid_) {
      runtime::CudaDeviceScope guard(device_, std::nothrow);
      grid_cuda_destroy_v1(grid_);
    }
  }

  std::size_t atoms() const noexcept override { return basis_.natom; }
  int device() const noexcept override { return device_; }

  void analyze(double* dipole, double* mulliken, double* lowdin) override {
    runtime::CudaDeviceScope guard(device_, cuda_check);
    const auto square = runtime::size_mul(basis_.nao, basis_.nao);
    OwnedCudaBuffer<double> overlap(device_, square), moments,
        result(device_, 3 + 2 * basis_.natom);
    if (dipole) moments.allocate(device_, runtime::size_mul(3, square));
    StreamCompletion completion{context_.stream};
    const auto npairs = basis_.nao * (basis_.nao + 1) / 2;
    position_overlap<<<blocks(npairs), 128, 0, context_.stream>>>(
        packed_.get(), basis_.natom, basis_.nprimitive, basis_.nao, dipole != nullptr,
        overlap.get(), moments.get());
    cuda_check(cudaGetLastError());
    if (dipole) {
      dipole_reduce<<<3, 128, 0, context_.stream>>>(total_.get(), moments.get(), packed_.get(),
                                                    nuclei_.get(), basis_.natom, square,
                                                    result.get());
      cuda_check(cudaGetLastError());
    }
    if (mulliken) {
      using namespace solver::cuda;
      PreparedSymmetricEigenHandles solver;
      solver_check(solver.create());
      solver_check(solver.bind_stream(context_.stream));
      solver_check(solver.create_parameters());
      OwnedCudaBuffer<double> vectors(device_, square), values(device_, basis_.nao),
          scaled(device_, square), root(device_, square), product(device_, square),
          lowdin_matrix(device_, square);
      OwnedCudaBuffer<int> info(device_, 1);
      cuda_check(cudaMemcpyAsync(vectors.get(), overlap.get(), square * sizeof(double),
                                 cudaMemcpyDeviceToDevice, context_.stream));
      auto resources = solver.view();
      const SymmetricEigenProblem problem{static_cast<std::int64_t>(basis_.nao), 1,
                                          Eigenvectors::values_and_vectors};
      SymmetricEigenWorkspace sizes{};
      solver_check(query_symmetric_eigen(resources, SymmetricEigenFamily::xsyevd, problem,
                                         vectors.get(), values.get(), sizes));
      OwnedCudaBuffer<unsigned char> workspace;
      if (sizes.device_bytes) workspace.allocate(device_, sizes.device_bytes);
      std::vector<unsigned char> host_workspace(sizes.host_bytes);
      // Declare stack D2H targets before StreamCompletion so unwinding drains
      // pending async copies prior to destroying solver_info or failure.
      int solver_info = 0;
      int failure = 0;
      StreamCompletion completion{context_.stream};
      resources.device_workspace = workspace.get();
      resources.device_workspace_bytes = sizes.device_bytes;
      resources.host_workspace = host_workspace.data();
      resources.host_workspace_bytes = sizes.host_bytes;
      solver_check(launch_symmetric_eigen(resources, SymmetricEigenFamily::xsyevd, problem,
                                          vectors.get(), values.get(), info.get(), 0));
      cuda_check(cudaMemcpyAsync(&solver_info, info.get(), sizeof(int), cudaMemcpyDeviceToHost,
                                 context_.stream));
      cuda_check(cudaStreamSynchronize(context_.stream));
      if (solver_info) throw std::runtime_error("Lowdin overlap eigensolver did not converge");
      cuda_check(cudaMemsetAsync(context_.error, 0, sizeof(int), context_.stream));
      scale_vectors<<<blocks(square), 128, 0, context_.stream>>>(
          vectors.get(), values.get(), basis_.nao, scaled.get(), context_.error);
      cuda_check(cudaGetLastError());
      cuda_check(cudaMemcpyAsync(&failure, context_.error, sizeof(int), cudaMemcpyDeviceToHost,
                                 context_.stream));
      cuda_check(cudaStreamSynchronize(context_.stream));
      if (failure) throw std::runtime_error("Lowdin charges require a positive-definite overlap");
      const int dimension = static_cast<int>(basis_.nao);
      blas_check(tensor::cuda::square_panel_product(context_.handle, dimension, dimension,
                                                    scaled.get(), false, vectors.get(), true,
                                                    root.get()));
      blas_check(tensor::cuda::square_gemm(context_.handle, false, dimension, 1, root.get(),
                                           total_.get(), product.get()));
      blas_check(tensor::cuda::square_gemm(context_.handle, false, dimension, 1, product.get(),
                                           root.get(), lowdin_matrix.get()));
      const unsigned atom_blocks =
          static_cast<unsigned>(std::min<std::size_t>(basis_.natom, 65535));
      atomic_charges<<<atom_blocks, 128, 0, context_.stream>>>(
          packed_.get(), nuclei_.get(), basis_.natom, basis_.nprimitive, basis_.nao, total_.get(),
          overlap.get(), lowdin_matrix.get(), result.get() + 3);
      cuda_check(cudaGetLastError());
      download(mulliken, result.get() + 3, basis_.natom);
      download(lowdin, result.get() + 3 + basis_.natom, basis_.natom);
      cuda_check(cudaStreamSynchronize(context_.stream));
    }
    if (dipole) download(dipole, result.get(), 3);
    cuda_check(cudaStreamSynchronize(context_.stream));
    const auto finite = [](const double* values, std::size_t count) {
      for (std::size_t index = 0; index < count; ++index)
        if (!std::isfinite(values[index]))
          throw std::runtime_error("nonfinite CUDA property output");
    };
    if (dipole) finite(dipole, 3);
    if (mulliken) {
      finite(mulliken, basis_.natom);
      finite(lowdin, basis_.natom);
    }
  }

  void evaluate(const double* points, std::size_t count, bool spin, double* output) override {
    const auto coordinates = runtime::size_mul(3, count);
    for (std::size_t index = 0; index < coordinates; ++index)
      if (!std::isfinite(points[index]))
        throw std::invalid_argument("nonfinite CUDA density point");
    if (!count) return;
    runtime::CudaDeviceScope guard(device_, cuda_check);
    char error[1024]{};
    if (!grid_) {
      if (!sampled_) sampled_.allocate(device_, capacity_);
      const std::size_t dimensions[]{basis_.natom, basis_.nprimitive, basis_.nao};
      void* candidate = nullptr;
      grid_check(
          grid_cuda_create_v3(device_, major_, minor_, dimensions, basis_.packed.data(), capacity_,
                              0, 0, 0, nullptr, 0, 1, &candidate, error, sizeof(error)),
          error);
      const auto status = grid_cuda_density_device_v1(
          candidate, density_.get(),
          spins_ == 2 ? density_.get() + basis_.nao * basis_.nao : nullptr, basis_.nao * basis_.nao,
          spins_, context_.stream, error, sizeof(error));
      if (status) grid_cuda_destroy_v1(candidate);
      grid_check(status, error);
      grid_ = candidate;
    }
    GridBasisView basis_view{};
    grid_check(grid_cuda_basis_v1(grid_, &basis_view, error, sizeof(error)), error);
    // Declare stack D2H target before StreamCompletion so exception unwinding
    // synchronizes the stream before destroying failure.
    int failure = 0;
    StreamCompletion completion{basis_view.stream};
    for (std::size_t begin = 0; begin < count; begin += std::min(capacity_, count - begin)) {
      const auto tile = std::min(capacity_, count - begin);
      grid_check(grid_cuda_run_selected_deferred_v1(grid_, points + 3 * begin, tile, 1, nullptr, 0,
                                                    nullptr, nullptr, error, sizeof(error)),
                 error);
      GridTaskView view{};
      grid_check(grid_cuda_view_v1(grid_, &view, error, sizeof(error)), error);
      combine_features<<<blocks(tile), 128, 0, view.stream>>>(view.features, tile, spin,
                                                              sampled_.get(), view.error);
      cuda_check(cudaGetLastError());
      failure = 0;
      cuda_check(cudaMemcpyAsync(output + begin, sampled_.get(), tile * sizeof(double),
                                 cudaMemcpyDeviceToHost, view.stream));
      cuda_check(
          cudaMemcpyAsync(&failure, view.error, sizeof(int), cudaMemcpyDeviceToHost, view.stream));
      cuda_check(cudaStreamSynchronize(view.stream));
      if (failure) throw std::runtime_error("nonfinite CUDA AO/density output");
    }
  }

 private:
  void upload(double* target, const double* source, std::size_t count) {
    cuda_check(cudaMemcpyAsync(target, source, count * sizeof(double), cudaMemcpyHostToDevice,
                               context_.stream));
  }
  void download(double* target, const double* source, std::size_t count) {
    cuda_check(cudaMemcpyAsync(target, source, count * sizeof(double), cudaMemcpyDeviceToHost,
                               context_.stream));
  }
  AoBasis basis_;
  int device_{}, major_{}, minor_{};
  unsigned spins_{};
  std::size_t capacity_{};
  generativeqc_tensor::Context context_;
  OwnedCudaBuffer<double> packed_, density_, total_, nuclei_, sampled_;
  void* grid_{};
};
}  // namespace

std::unique_ptr<CudaElectronicProperties> make_cuda_electronic_properties(
    const core::System& system, int device, const double* density, std::size_t count,
    std::size_t point_capacity) {
  if (!point_capacity || point_capacity > INT_MAX)
    throw std::invalid_argument("CUDA density point capacity must be in [1, INT_MAX]");
  auto state = std::make_unique<PropertyState>(system, device, point_capacity);
  state->initialize(system, density, count);
  return state;
}
}  // namespace generativeqc::dft
