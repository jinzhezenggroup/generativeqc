#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "scf/cuda/df_metric_kernels.hpp"

namespace generativeqc::scf::cuda_df {

__global__ void metric_identity_kernel(std::size_t n, double* matrix) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n * n) matrix[i] = i / n == i % n ? 1.0 : 0.0;
}

void launch_metric_identity(cudaStream_t stream, std::size_t n, double* matrix) {
  metric_identity_kernel<<<static_cast<unsigned>((n * n + 255) / 256), 256, 0, stream>>>(n, matrix);
}

// Existing DF arithmetic and reduction order; host orchestration compiles separately.
__global__ void symmetrize_metrics_kernel(std::size_t dimension, std::size_t tiles,
                                          double* metrics) {
  // Enumerate only authoritative upper-triangle tiles. One lane decodes the
  // compact tile pair; every lane then executes the unchanged elementwise
  // average/mirror operation. Diagonal tiles still reject their lower half.
  __shared__ std::size_t tile_row, tile_column;
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    const auto pair = static_cast<std::size_t>(blockIdx.x);
    std::size_t low = 0, high = tiles;
    while (low + 1 < high) {
      const auto mid = (low + high) / 2;
      if (mid * (mid + 1) / 2 <= pair)
        low = mid;
      else
        high = mid;
    }
    tile_column = low;
    tile_row = pair - low * (low + 1) / 2;
  }
  __syncthreads();
  const std::size_t column = tile_column * blockDim.x + threadIdx.x;
  const std::size_t row = tile_row * blockDim.y + threadIdx.y;
  const std::size_t system = blockIdx.z;
  if (row >= dimension || column >= dimension || row > column) return;
  const std::size_t offset = system * dimension * dimension;
  const std::size_t first = offset + row * dimension + column;
  const std::size_t second = offset + column * dimension + row;
  const double symmetric = 0.5 * (metrics[first] + metrics[second]);
  metrics[first] = symmetric;
  metrics[second] = symmetric;
}

__global__ void scale_eigenvectors_flat_kernel(std::size_t matrix_elements, std::size_t dimension,
                                               const double* eigenvectors, const double* scales,
                                               double* scaled_eigenvectors) {
  const std::size_t element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= matrix_elements) return;
  const std::size_t local = element % (dimension * dimension);
  const std::size_t system = element / (dimension * dimension);
  const std::size_t column = local / dimension;
  scaled_eigenvectors[element] = eigenvectors[element] * scales[system * dimension + column];
}

/** Scale one metric-eigenvector column per block.
 *
 * The legacy flat launch decodes [system,column,row] independently for every
 * matrix element with three runtime 64-bit division/modulo operations and loads
 * the same scale once per element. Metric setup already knows this dense shape:
 * one block can own a column, load its scale once, and let adjacent lanes walk
 * contiguous rows. The elementwise FP64 multiply and layout are unchanged.
 */
__global__ void scale_eigenvectors_column_kernel(std::size_t dimension, const double* eigenvectors,
                                                 const double* scales,
                                                 double* scaled_eigenvectors) {
  const std::size_t column = static_cast<std::size_t>(blockIdx.x);
  const std::size_t system = static_cast<std::size_t>(blockIdx.y);
  __shared__ double column_scale;
  if (threadIdx.x == 0) column_scale = scales[system * dimension + column];
  __syncthreads();
  const std::size_t base = (system * dimension + column) * dimension;
  for (std::size_t row = threadIdx.x; row < dimension; row += blockDim.x) {
    const std::size_t element = base + row;
    scaled_eigenvectors[element] = eigenvectors[element] * column_scale;
  }
}

/** Scale a bounded pair stripe while reusing the eigendirection denominator.
 *
 * Projections are column-major [eigendirection,pair]. Adjacent threads own
 * adjacent eigendirections, so each pair iteration remains coalesced. The
 * second grid dimension supplies enough independent pair stripes to occupy the
 * device without recomputing sqrt(eigenvalue) for every projected element.
 * There is no reduction or cross-thread arithmetic: every output element keeps
 * the exact existing division by the same FP64 denominator. Input and output
 * may alias for the original in-place route or be disjoint to fuse retention.
 */
__global__ void scale_metric_projection_kernel(std::size_t dimension, std::size_t pairs,
                                               const double* eigenvalues, bool square_root,
                                               const double* projected, double* scaled) {
  const auto direction = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto group = static_cast<std::size_t>(blockIdx.y);
  if (direction >= dimension || group >= pairs) return;
  const auto value = eigenvalues[direction];
  const auto denominator = square_root ? sqrt(value) : value;
  for (auto pair = group; pair < pairs; pair += static_cast<std::size_t>(gridDim.y)) {
    const auto index = pair * dimension + direction;
    scaled[index] = projected[index] / denominator;
  }
}

/** Transpose and scale only the small response map, leaving the immutable
 * AO-pair factor in its spectral coordinates. Both axes have the same extent
 * but different meanings; using Q rather than Q^T would silently rotate forces.
 */
__global__ void spectral_response_root_kernel(std::size_t dimension, const double* eigenvectors,
                                              const double* eigenvalues, double* root) {
  const auto element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (element >= dimension * dimension) return;
  const auto physical = element / dimension, eigen = element % dimension;
  root[element] = eigenvectors[eigen * dimension + physical] / sqrt(eigenvalues[eigen]);
}

void launch_spectral_response_root(cudaStream_t stream, std::size_t dimension,
                                   const double* eigenvectors, const double* eigenvalues,
                                   double* root) {
  spectral_response_root_kernel<<<static_cast<unsigned>((dimension * dimension + 255) / 256), 256,
                                  0, stream>>>(dimension, eigenvectors, eigenvalues, root);
}

// Preserve the caller's original domain when rectangular tiles or a clipped
// launch cannot be represented by the compact square-tile enumeration.
__global__ void symmetrize_metrics_fallback_kernel(std::size_t dimension, double* metrics) {
  const std::size_t column = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t row = static_cast<std::size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const std::size_t system = blockIdx.z;
  if (row >= dimension || column >= dimension || row > column) return;
  const std::size_t offset = system * dimension * dimension;
  const std::size_t first = offset + row * dimension + column;
  const std::size_t second = offset + column * dimension + row;
  const double symmetric = 0.5 * (metrics[first] + metrics[second]);
  metrics[first] = symmetric;
  metrics[second] = symmetric;
}

void launch_symmetrize_metrics_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                      cudaStream_t stream, std::size_t dimension, double* metrics) {
  // Widen before multiplying, including on a 32-bit host. The compact grid
  // must fit CUDA's x dimension and preserve both axes of the original domain.
  const auto tiles = static_cast<std::uint64_t>(grid.x);
  const auto tile_pairs = tiles * (tiles + 1) / 2;
  if (!grid.x || grid.x != grid.y || !block.x || block.x != block.y || block.z != 1 ||
      tile_pairs > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
    symmetrize_metrics_fallback_kernel<<<grid, block, shared_bytes, stream>>>(dimension, metrics);
    return;
  }
  symmetrize_metrics_kernel<<<dim3(static_cast<unsigned>(tile_pairs), 1, grid.z), block,
                              shared_bytes, stream>>>(dimension, tiles, metrics);
}
void launch_scale_eigenvectors_kernel(dim3 grid, dim3 block, std::size_t shared_bytes,
                                      cudaStream_t stream, std::size_t matrix_elements,
                                      std::size_t dimension, const double* eigenvectors,
                                      const double* scales, double* scaled_eigenvectors) {
  constexpr std::size_t kGridYLimit = 65535;
  const bool square_fits =
      dimension != 0 && dimension <= std::numeric_limits<std::size_t>::max() / dimension;
  const auto matrix_size = square_fits ? dimension * dimension : std::size_t{0};
  const auto systems = matrix_size != 0 && matrix_elements % matrix_size == 0
                           ? matrix_elements / matrix_size
                           : std::size_t{0};
  // A compact full-matrix launch must not enlarge a caller-supplied partial
  // flat domain. Preserve non-1D/empty grid semantics through the old adapter.
  const bool complete_flat_domain =
      block.x != 0 && grid.y == 1 && grid.z == 1 &&
      static_cast<std::size_t>(grid.x) >=
          matrix_elements / block.x + (matrix_elements % block.x != 0);
  const bool column_schedule =
      systems != 0 && systems <= kGridYLimit &&
      dimension <= static_cast<std::size_t>(std::numeric_limits<int>::max()) &&
      complete_flat_domain && block.y == 1 && block.z == 1;
  if (column_schedule) {
    scale_eigenvectors_column_kernel<<<dim3(static_cast<unsigned>(dimension),
                                            static_cast<unsigned>(systems)),
                                       block, shared_bytes, stream>>>(dimension, eigenvectors,
                                                                      scales, scaled_eigenvectors);
    return;
  }
  scale_eigenvectors_flat_kernel<<<grid, block, shared_bytes, stream>>>(
      matrix_elements, dimension, eigenvectors, scales, scaled_eigenvectors);
}

void launch_scale_metric_projection_to(cudaStream_t stream, std::size_t dimension,
                                       std::size_t pairs, const double* eigenvalues,
                                       bool square_root, const double* projected, double* scaled) {
  constexpr std::size_t kPairGroups = 32;
  const auto groups = std::min(pairs, kPairGroups);
  scale_metric_projection_kernel<<<dim3(static_cast<unsigned>((dimension + 255) / 256),
                                        static_cast<unsigned>(groups)),
                                   256, 0, stream>>>(dimension, pairs, eigenvalues, square_root,
                                                     projected, scaled);
}

void launch_scale_metric_projection(cudaStream_t stream, std::size_t dimension, std::size_t pairs,
                                    const double* eigenvalues, bool square_root,
                                    double* projected) {
  launch_scale_metric_projection_to(stream, dimension, pairs, eigenvalues, square_root, projected,
                                    projected);
}

namespace {
__global__ void find_nonzero_columns_kernel(std::size_t rows, std::size_t cols, const double* panel,
                                            std::uint32_t* active_indices,
                                            std::uint32_t* active_count) {
  const std::size_t col = blockIdx.x;
  if (col >= cols) return;
  const double* column = panel + col * rows;
  int found = 0;
  for (std::size_t row = threadIdx.x; row < rows; row += blockDim.x) {
    if (column[row] != 0.0) {
      found = 1;
      break;
    }
  }
  if (__syncthreads_or(found) && threadIdx.x == 0) {
    const std::uint32_t slot = atomicAdd(active_count, 1U);
    active_indices[slot] = static_cast<std::uint32_t>(col);
  }
}

__global__ void gather_columns_kernel(std::size_t rows, std::size_t active_count,
                                      const std::uint32_t* active_indices, const double* src,
                                      double* dst) {
  const std::size_t j = blockIdx.x;
  if (j >= active_count) return;
  const double* in = src + static_cast<std::size_t>(active_indices[j]) * rows;
  double* out = dst + j * rows;
  for (std::size_t row = threadIdx.x; row < rows; row += blockDim.x) out[row] = in[row];
}

__global__ void scatter_columns_kernel(std::size_t rows, std::size_t active_count,
                                       const std::uint32_t* active_indices, const double* src,
                                       double* dst) {
  const std::size_t j = blockIdx.x;
  if (j >= active_count) return;
  const double* in = src + j * rows;
  double* out = dst + static_cast<std::size_t>(active_indices[j]) * rows;
  for (std::size_t row = threadIdx.x; row < rows; row += blockDim.x) out[row] = in[row];
}
}  // namespace

void launch_find_nonzero_columns(cudaStream_t stream, std::size_t rows, std::size_t cols,
                                 const double* panel, std::uint32_t* active_indices,
                                 std::uint32_t* active_count) {
  if (!rows || !cols) return;
  find_nonzero_columns_kernel<<<static_cast<unsigned>(cols), 128, 0, stream>>>(
      rows, cols, panel, active_indices, active_count);
}

void launch_gather_columns(cudaStream_t stream, std::size_t rows, std::size_t active_count,
                           const std::uint32_t* active_indices, const double* src, double* dst) {
  if (!rows || !active_count) return;
  gather_columns_kernel<<<static_cast<unsigned>(active_count), 128, 0, stream>>>(
      rows, active_count, active_indices, src, dst);
}

void launch_scatter_columns(cudaStream_t stream, std::size_t rows, std::size_t active_count,
                            const std::uint32_t* active_indices, const double* src, double* dst) {
  if (!rows || !active_count) return;
  scatter_columns_kernel<<<static_cast<unsigned>(active_count), 128, 0, stream>>>(
      rows, active_count, active_indices, src, dst);
}
}  // namespace generativeqc::scf::cuda_df
