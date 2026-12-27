"""Bounded FP64 triangular Gram schedule for resident occupied DF exchange.

This lowers K = weight * U.T @ U; it neither chooses occupied orbitals nor
changes the final-state lease. The runtime lends disjoint, already charged
scratch and keeps SYRK when the shape/capacity gate is not satisfied.
"""

from __future__ import annotations

GRAM_TILE = 32
GRAM_CHUNK = 32768
MAX_SPLITS = 64


def occupied_gram_splits(n: int, reduction: int, capacity: int) -> int:
    """Return the number of bounded reduction slices, or zero for BLAS.

    Short products retain the provider's low launch overhead. The large-product
    domain gives each triangular output tile independent reduction slices without
    duplicating the upper triangle. Capacity counts doubles, not bytes.
    """
    limit = (1 << 31) - 1
    if n < 384 or n > limit // n or reduction < GRAM_CHUNK or reduction > limit:
        return 0
    splits = (reduction + GRAM_CHUNK - 1) // GRAM_CHUNK
    return splits if splits <= MAX_SPLITS and splits <= capacity // (n * n) else 0


def occupied_gram_compact_schedule(
    n: int, reduction: int, capacity: int
) -> tuple[int, int]:
    """Return (splits, chunk) for low-FP64 triangular Gram, or (0, 0) for BLAS.

    Large AO bases keep the incumbent 32768-wide reduction chunk. Compact bases
    (32 <= n < 384) use smaller 32-aligned reduction chunks so high-SM low-FP64
    GPUs saturate all SMs instead of running a handful of output tiles in cuBLAS.
    """
    splits = occupied_gram_splits(n, reduction, capacity)
    if splits:
        return splits, GRAM_CHUNK
    limit = (1 << 31) - 1
    if n < 32 or n >= 384 or n > limit // n or reduction < 1024 or reduction > limit:
        return 0, 0
    max_splits = min(MAX_SPLITS, capacity // (n * n), reduction // 512)
    if max_splits < 2:
        return 0, 0
    tiles = (n + GRAM_TILE - 1) // GRAM_TILE
    lower_tiles = tiles * (tiles + 1) // 2
    desired = max(2, (192 + lower_tiles - 1) // lower_tiles)
    splits = min(desired, max_splits)
    chunk = (
        ((reduction + splits - 1) // splits + GRAM_TILE - 1) // GRAM_TILE
    ) * GRAM_TILE
    actual = (reduction + chunk - 1) // chunk
    if actual < 2 or actual > MAX_SPLITS or actual > capacity // (n * n):
        return 0, 0
    return actual, chunk


def emit_occupied_gram() -> str:
    """Emit the host gate and allocation-free CUDA implementation together."""
    return r"""
namespace generativeqc::scf::generated {
inline constexpr std::size_t df_occupied_gram_tile = 32;
inline constexpr std::size_t df_occupied_gram_chunk = 32768;
inline std::size_t df_occupied_gram_splits(
    std::size_t n, std::size_t reduction, std::size_t capacity) noexcept {
  constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (n < 384 || n > limit / n || reduction < df_occupied_gram_chunk || reduction > limit)
    return 0;
  const auto splits = 1 + (reduction - 1) / df_occupied_gram_chunk;
  return splits <= 64 && splits <= capacity / (n * n) ? splits : 0;
}
inline std::size_t df_occupied_gram_compact_schedule(
    std::size_t n, std::size_t reduction, std::size_t capacity,
    std::size_t& chunk_out) noexcept {
  if (const auto splits = df_occupied_gram_splits(n, reduction, capacity)) {
    chunk_out = df_occupied_gram_chunk;
    return splits;
  }
  constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
  if (n < 32 || n >= 384 || n > limit / n || reduction < 1024 || reduction > limit) {
    chunk_out = 0;
    return 0;
  }
  auto max_splits = capacity / (n * n);
  if (max_splits > 64) max_splits = 64;
  if (max_splits > reduction / 512) max_splits = reduction / 512;
  if (max_splits < 2) {
    chunk_out = 0;
    return 0;
  }
  const auto tiles = (n + df_occupied_gram_tile - 1) / df_occupied_gram_tile;
  const auto lower_tiles = tiles * (tiles + 1) / 2;
  auto desired = (192 + lower_tiles - 1) / lower_tiles;
  if (desired < 2) desired = 2;
  const auto splits = desired < max_splits ? desired : max_splits;
  const auto chunk =
      (((reduction + splits - 1) / splits + df_occupied_gram_tile - 1) / df_occupied_gram_tile) *
      df_occupied_gram_tile;
  const auto actual = (reduction + chunk - 1) / chunk;
  if (actual < 2 || actual > 64 || actual > capacity / (n * n)) {
    chunk_out = 0;
    return 0;
  }
  chunk_out = chunk;
  return actual;
}
#if defined(__CUDACC__)
/** Each lower output tile owns all its partials. The 32x32 shared panels
 * reuse contiguous reduction values for four FP64 accumulators per thread.
 * Padding covers ragged AO/reduction tails without out-of-bounds reads.
 * No atomics or stream-global state: graph replay has the same reduction order.
 */
__global__ void df_occupied_gram_partials(
    int n, int reduction, const double* __restrict__ input,
    double* __restrict__ partials, int chunk = 32768) {
  constexpr int tile = 32, panel = 32;
  const int tile_i = blockIdx.x, tile_j = blockIdx.y;
  if (tile_i < tile_j) return;
  const int x = threadIdx.x, y = threadIdx.y, lane = y * 16 + x;
  const std::size_t reduction_size = static_cast<std::size_t>(reduction);
  const std::size_t chunk_size = static_cast<std::size_t>(chunk);
  const std::size_t begin = static_cast<std::size_t>(blockIdx.z) * chunk_size;
  const std::size_t remaining = begin < reduction_size ? reduction_size - begin : 0;
  const std::size_t end = begin + (remaining < chunk_size ? remaining : chunk_size);
  __shared__ double a[tile][panel + 1], b[tile][panel + 1];
  double c00 = 0, c01 = 0, c10 = 0, c11 = 0;
  for (std::size_t offset = begin; offset < end; offset += panel) {
    for (int element = lane; element < tile * panel; element += 256) {
      const int row = element / panel, column = element % panel;
      const int i = tile_i * tile + row, j = tile_j * tile + row;
      const std::size_t col = offset + static_cast<std::size_t>(column);
      a[row][column] = i < n && col < end
          ? input[static_cast<std::size_t>(i) * reduction_size + col] : 0;
      b[row][column] = j < n && col < end
          ? input[static_cast<std::size_t>(j) * reduction_size + col] : 0;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < panel; ++k) {
      const double a0 = a[y][k], a1 = a[y + 16][k];
      const double b0 = b[x][k], b1 = b[x + 16][k];
      c00 = fma(a0, b0, c00); c01 = fma(a0, b1, c01);
      c10 = fma(a1, b0, c10); c11 = fma(a1, b1, c11);
    }
    __syncthreads();
  }
  const double values[4] = {c00, c01, c10, c11};
#pragma unroll
  for (int ihalf = 0; ihalf < 2; ++ihalf) {
#pragma unroll
    for (int jhalf = 0; jhalf < 2; ++jhalf) {
      const int i = tile_i * tile + y + ihalf * 16;
      const int j = tile_j * tile + x + jhalf * 16;
      if (i < n && j < n && i >= j)
        partials[(static_cast<std::size_t>(blockIdx.z) * n + j) * n + i] =
            values[2 * ihalf + jhalf];
    }
  }
}

/** Read only initialized lower partials in a fixed ascending slice order.
 * Both output triangles use that same sum; weight is applied exactly once.
 * Under a full n*n launch, only lower-triangle threads reduce and mirror the
 * bit-exact result to the transposed entry, halving reduction memory traffic.
 */
__global__ void df_occupied_gram_reduce(
    std::size_t n, std::size_t splits, double weight,
    const double* __restrict__ partials, double* __restrict__ output) {
  const auto element = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t nn = n * n;
  if (element >= nn) return;
  const std::size_t j = element / n;
  const std::size_t i = element - j * n;
  const bool full_launch =
      static_cast<std::size_t>(gridDim.x) * blockDim.x >= nn;
  if (full_launch && i < j) return;
  const std::size_t pair = i >= j ? j * n + i : i * n + j;
  const double* __restrict__ p_col = partials + pair;
  double value = 0;
  for (std::size_t split = 0; split < splits; ++split)
    value += p_col[split * nn];
  const double scaled = weight * value;
  output[element] = scaled;
  if (full_launch && i != j) output[i * n + j] = scaled;
}
#endif
}  // namespace generativeqc::scf::generated
"""
