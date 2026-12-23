"""Batch existing mapped FP64 bodies without changing AO or reduction domains.

Independent contractions write compact local matrices. Small groups use one
CTA per spin; large groups partition global AO rows between unique owners.
Every owner visits tiles in original order: overlapping global entries never
race and no floating-point atomic, dense AO expansion or reordered sum occurs.
Ragged launches use the actual group maximum, not a full-basis panel. Every
density block and upper-triangular potential block participates, including
cross-block pairs. Admission and retained scratch remain explicitly bounded.
"""

from .xc_contraction_cuda import DEFAULT_XC_MATRIX_SCHEDULE, XcMatrixSchedule


def emit_native_xc_tile_batches(
    schedule: XcMatrixSchedule = DEFAULT_XC_MATRIX_SCHEDULE,
) -> str:
    """Emit wrappers around the incumbent scientific bodies and ordered scatter."""
    if not isinstance(schedule, XcMatrixSchedule):
        raise TypeError("XC tile batching requires XcMatrixSchedule")
    return _SOURCE.replace("@TILE@", str(schedule.tile))


_BATCH_OPEN = r"""
namespace generativeqc::dft::cuda_xc_detail {
namespace {
"""

_COMPACT_TILE_IDS = r"""__device__ const size_t* compact_tile_ids(const CudaXcCompactTile& tile,
                                         const size_t* ids, I full_n) {
  return tile.active && tile.active < size_t(full_n) ? ids + tile.map_offset : nullptr;
}

"""

_BATCH_CONTRACTIONS = r"""template <class Arithmetic = double, bool Occupied = false>
__global__ void batch_density_products(const CudaXcCompactTile* tiles, const double* density,
    const double* ao, double* work, I full_n, I spins, I work_jets, const size_t* ids, int* error,
    CudaXcOccupiedDensity occupied, I ao_jets = 4) {
  const auto& tile = tiles[blockIdx.z / (spins * work_jets)];
  if (!tile.active || blockIdx.x >= (tile.active + @TILE@ - 1) / @TILE@ ||
      blockIdx.y >= (tile.count + @TILE@ - 1) / @TILE@) return;
  if constexpr (Occupied) {
    if (occupied.projection_fits(tile.active, ao_jets, work_jets)) {
      if (blockIdx.x >= (occupied.rank() + @TILE@ - 1) / @TILE@) return;
      tiled_occupied_product_body(occupied, ao + tile.ao_offset, tile.active, tile.count,
          work + tile.work_offset, error, compact_tile_ids(tile, ids, full_n),
          blockIdx.z % (spins * work_jets), work_jets);
      return;
    }
  }
  tiled_density_product_body<false, true, Arithmetic>(density, ao + tile.ao_offset, tile.active, tile.count,
      work_jets, work + tile.work_offset, error, compact_tile_ids(tile, ids, full_n),
      full_n, blockIdx.z % (spins * work_jets));
}

template <bool Occupied = false>
__global__ void batch_density_features(const CudaXcCompactTile* tiles, const double* ao,
    const double* work, double* features, I batch_begin, I spins, I jets, I work_jets,
    I terms, I functional, const size_t* ids, int* error, CudaXcOccupiedDensity occupied) {
  const auto& tile = tiles[blockIdx.y];
  auto* target = features + (tile.begin - batch_begin) * spins * terms;
  if constexpr (Occupied) {
    if (occupied.projection_fits(tile.active, jets, work_jets)) {
      occupied_density_features_body(work + tile.work_offset, occupied.rank(), tile.count,
          spins, terms, target, error, occupied.density, ao + tile.ao_offset, tile.active,
          occupied.nao, compact_tile_ids(tile, ids, occupied.nao),
          occupied.provisional ? nullptr :
              work + tile.work_offset + occupied.spins * 4 * tile.count * occupied.rank(),
          occupied.provisional, occupied.coefficients, occupied.occupations[0],
          occupied.occupations[1]);
      return;
    }
  }
  if (tile.active >= 32)
    density_features_body<true>(ao + tile.ao_offset, work + tile.work_offset,
        tile.active, tile.count, spins, jets, work_jets, terms, functional, target, error);
  else
    density_features_body<false>(ao + tile.ao_offset, work + tile.work_offset,
        tile.active, tile.count, spins, jets, work_jets, terms, functional, target, error);
}

__global__ void batch_potential_panels(const CudaXcCompactTile* tiles, const double* ao,
    const double* coefficients, const double* weights, double* work, I batch_begin,
    I spins, I terms, I work_jets, int* error) {
  const auto& tile = tiles[blockIdx.y];
  compact_potential_panels_body(ao + tile.ao_offset,
      coefficients + (tile.begin - batch_begin) * spins * terms, weights + tile.begin,
      tile.active, tile.count, spins, terms, work_jets, work + tile.work_offset, error);
}

__global__ void batch_diagonal_potential_panels(const CudaXcCompactTile* tiles, const double* ao,
    const double* coefficients, const double* weights, double* work, I batch_begin,
    I spins, I terms, I work_jets, int* error) {
  const auto& tile = tiles[blockIdx.y];
  compact_diagonal_potential_panels_body(ao + tile.ao_offset,
      coefficients + (tile.begin - batch_begin) * spins * terms, weights + tile.begin,
      tile.active, tile.count, spins, terms, work_jets, work + tile.work_offset, error);
}

template <class Arithmetic = double>
__global__ void batch_local_potentials(const CudaXcCompactTile* tiles, const double* ao,
    const double* work, double* potential, I spins, I work_jets, int* error) {
  const auto& tile = tiles[blockIdx.z / spins];
  const I columns = (tile.active + @TILE@ - 1) / @TILE@;
  if (!tile.active || blockIdx.x >= columns * (columns + 1) / 2) return;
  tiled_potential_body<true, Arithmetic>(ao + tile.ao_offset, work + tile.work_offset, tile.active,
      tile.count, work_jets, nullptr, potential + tile.potential_offset, nullptr, false,
      error, nullptr, tile.active, blockIdx.z % spins);
}

template <class Arithmetic = double>
__global__ void batch_local_diagonal_potentials(const CudaXcCompactTile* tiles, const double* ao,
    const double* work, double* potential, I spins, I work_jets, int* error, const double* weights) {
  const auto& tile = tiles[blockIdx.z / spins];
  const I columns = (tile.active + @TILE@ - 1) / @TILE@;
  if (!tile.active || blockIdx.x >= columns * (columns + 1) / 2) return;
  tiled_potential_body<true, Arithmetic, true>(ao + tile.ao_offset, work + tile.work_offset, tile.active,
      tile.count, work_jets, nullptr, potential + tile.potential_offset, nullptr, false,
      error, nullptr, tile.active, blockIdx.z % spins, weights + tile.begin);
}

// 2x2 register-blocked compact batch kernels (for both FP64 and FP32 warmup).
// Each 16x16 CTA computes a 32x32 tile (4 outputs per thread) in the exact same
// ordered FMA sequence as the 16x16 kernels, doubling register reuse, halving
// global/shared loads, and eliminating unused an/wm loads on diagonal jets.
template <class Arithmetic = double, bool Occupied = false>
__global__ void batch_density_products_2x2(const CudaXcCompactTile* tiles, const double* density,
    const double* ao, double* work, I full_n, I spins, I work_jets, const size_t* ids, int* error,
    CudaXcOccupiedDensity occupied, I ao_jets = 4) {
  constexpr I B = 2 * @TILE@;
  const auto& tile = tiles[blockIdx.z / (spins * work_jets)];
  if (!tile.active || blockIdx.y >= (tile.count + B - 1) / B) return;
  const bool use_occupied = Occupied && occupied.projection_fits(tile.active, ao_jets, work_jets);
  const I output_n = use_occupied ? occupied.rank() : tile.active;
  if (blockIdx.x >= (output_n + B - 1) / B) return;
  const I spin_jet = blockIdx.z % (spins * work_jets);
  const I spin = spin_jet / work_jets, jet = spin_jet % work_jets;
  const I n = tile.active, count = tile.count, panel = count * n;
  const double* source = ao + tile.ao_offset + jet * panel;
  const double* matrix = (use_occupied ? occupied.coefficients : density) + spin * full_n * full_n;
  const I occupied_count = use_occupied ? occupied.occupations[spin] : 0;
  const size_t* ao_ids = compact_tile_ids(tile, ids, full_n);
  __shared__ Arithmetic d[B][@TILE@ + 1], a[B][@TILE@ + 1];
  const I x = threadIdx.x, y = threadIdx.y;
  const I mu0 = I(blockIdx.x) * B + x, mu1 = mu0 + @TILE@;
  const I p0 = I(blockIdx.y) * B + y, p1 = p0 + @TILE@;
  const I row0 = I(blockIdx.x) * B + y, row1 = row0 + @TILE@;
  const I global_row0 = !use_occupied && row0 < n ? (ao_ids ? ao_ids[row0] : row0) : 0;
  const I global_row1 = !use_occupied && row1 < n ? (ao_ids ? ao_ids[row1] : row1) : 0;
  int ao_exp0 = 0, ao_exp1 = 0;
  bool fast_scale0 = true, fast_scale1 = true;
  double inv_scale0 = 1.0, inv_scale1 = 1.0;
  if constexpr (std::is_same_v<Arithmetic, float>) {
    double max0 = 0.0, max1 = 0.0;
    if (p0 < count)
      for (I col = x; col < n; col += @TILE@) max0 = fmax(max0, fabs(source[p0 * n + col]));
    if (p1 < count)
      for (I col = x; col < n; col += @TILE@) max1 = fmax(max1, fabs(source[p1 * n + col]));
    for (I offset = @TILE@ / 2; offset; offset /= 2) {
      max0 = fmax(max0, __shfl_xor_sync(0xffffffffu, max0, offset, @TILE@));
      max1 = fmax(max1, __shfl_xor_sync(0xffffffffu, max1, offset, @TILE@));
    }
    if (max0 > 0.0) frexp(max0, &ao_exp0);
    if (max1 > 0.0) frexp(max1, &ao_exp1);
    fast_scale0 = ao_exp0 >= -1000 && ao_exp0 <= 1000;
    fast_scale1 = ao_exp1 >= -1000 && ao_exp1 <= 1000;
    if (fast_scale0) inv_scale0 = ldexp(1.0, -ao_exp0);
    if (fast_scale1) inv_scale1 = ldexp(1.0, -ao_exp1);
  }
  Arithmetic acc00 = 0.0, acc01 = 0.0, acc10 = 0.0, acc11 = 0.0;
  for (I begin = 0; begin < n; begin += @TILE@) {
    const I col = begin + x;
    const I global_col = col < n ? (ao_ids ? ao_ids[col] : col) : 0;
    if (use_occupied) {
      double d0 = row0 < occupied_count && col < n ? matrix[row0 * full_n + global_col] : 0.0;
      double d1 = row1 < occupied_count && col < n ? matrix[row1 * full_n + global_col] : 0.0;
      const double mag0 = fabs(d0), mag1 = fabs(d1);
      if (mag0 != 0.0 && (mag0 < 0x1p-256 || mag0 > 0x1p256)) d0 = NAN;
      if (mag1 != 0.0 && (mag1 < 0x1p-256 || mag1 > 0x1p256)) d1 = NAN;
      d[y][x] = static_cast<Arithmetic>(d0);
      d[y + @TILE@][x] = static_cast<Arithmetic>(d1);
    } else if constexpr (std::is_same_v<Arithmetic, float>) {
      d[y][x] = row0 < n && col < n
                    ? 0.5f * static_cast<float>(matrix[global_row0 * full_n + global_col]) +
                          0.5f * static_cast<float>(matrix[global_col * full_n + global_row0])
                    : 0.0f;
      d[y + @TILE@][x] =
          row1 < n && col < n
              ? 0.5f * static_cast<float>(matrix[global_row1 * full_n + global_col]) +
                    0.5f * static_cast<float>(matrix[global_col * full_n + global_row1])
              : 0.0f;
    } else {
      d[y][x] = row0 < n && col < n
                    ? static_cast<Arithmetic>(
                          0.5 * matrix[global_row0 * full_n + global_col] +
                          0.5 * matrix[global_col * full_n + global_row0])
                    : Arithmetic(0.0);
      d[y + @TILE@][x] = row1 < n && col < n
                             ? static_cast<Arithmetic>(
                                   0.5 * matrix[global_row1 * full_n + global_col] +
                                   0.5 * matrix[global_col * full_n + global_row1])
                             : Arithmetic(0.0);
    }
    if constexpr (std::is_same_v<Arithmetic, float>) {
      a[y][x] = p0 < count && col < n
                    ? static_cast<float>(fast_scale0 ? source[p0 * n + col] * inv_scale0
                                                     : scalbn(source[p0 * n + col], -ao_exp0))
                    : 0.0f;
      a[y + @TILE@][x] =
          p1 < count && col < n
              ? static_cast<float>(fast_scale1 ? source[p1 * n + col] * inv_scale1
                                               : scalbn(source[p1 * n + col], -ao_exp1))
              : 0.0f;
    } else {
      a[y][x] = p0 < count && col < n ? source[p0 * n + col] : 0.0;
      a[y + @TILE@][x] = p1 < count && col < n ? source[p1 * n + col] : 0.0;
    }
    __syncthreads();
    if (mu0 < output_n && p0 < count) {
      #pragma unroll 4
      for (I k = 0; k < @TILE@; ++k) {
        const Arithmetic d0 = d[x][k], d1 = d[x + @TILE@][k];
        const Arithmetic a0 = a[y][k], a1 = a[y + @TILE@][k];
        if constexpr (std::is_same_v<Arithmetic, double>) {
          acc00 = fma(d0, a0, acc00);
          acc01 = fma(d0, a1, acc01);
          acc10 = fma(d1, a0, acc10);
          acc11 = fma(d1, a1, acc11);
        } else {
          acc00 += d0 * a0;
          acc01 += d0 * a1;
          acc10 += d1 * a0;
          acc11 += d1 * a1;
        }
      }
    }
    __syncthreads();
  }
  double* out = work + tile.work_offset + (spin * work_jets + jet) * count * output_n;
  auto store = [&](I mu, I point, Arithmetic val, int exp_scale) {
    if (mu < output_n && point < count) {
      if constexpr (std::is_same_v<Arithmetic, float>)
        out[point * output_n + mu] = finite(scalbn(static_cast<double>(val), exp_scale), error, 1);
      else
        out[point * output_n + mu] = use_occupied ? val : finite(val, error, 1);
    }
  };
  store(mu0, p0, acc00, ao_exp0);
  store(mu0, p1, acc01, ao_exp1);
  store(mu1, p0, acc10, ao_exp0);
  store(mu1, p1, acc11, ao_exp1);
}

template <class Arithmetic = double>
__global__ void batch_local_diagonal_potentials_2x2(const CudaXcCompactTile* tiles, const double* ao,
    const double* work, double* potential, I spins, I work_jets, int* error, const double* weights) {
  constexpr I B = 2 * @TILE@;
  const auto& tile = tiles[blockIdx.z / spins];
  const I n = tile.active;
  const I columns = (n + B - 1) / B;
  if (!n || blockIdx.x >= columns * (columns + 1) / 2) return;
  __shared__ I tile_mu, tile_nu;
  if (threadIdx.x == 0 && threadIdx.y == 0) {
    const I pair = blockIdx.x;
    I low = 0, high = columns;
    while (low + 1 < high) {
      const I mid = (low + high) / 2;
      if (mid * (mid + 1) / 2 <= pair) low = mid;
      else high = mid;
    }
    tile_nu = low;
    tile_mu = pair - low * (low + 1) / 2;
  }
  __syncthreads();
  __shared__ Arithmetic am[@TILE@][B + 1], an[@TILE@][B + 1], wm[@TILE@][B + 1], wn[@TILE@][B + 1];
  __shared__ unsigned char scaled_wn[@TILE@][B + 1];
  const I x = threadIdx.x, y = threadIdx.y;
  const I mu0 = tile_mu * B + x, mu1 = mu0 + @TILE@;
  const I nu0 = tile_nu * B + y, nu1 = nu0 + @TILE@;
  const I nu_load0 = tile_nu * B + x, nu_load1 = nu_load0 + @TILE@;
  const I count = tile.count, panel = count * n, spin = blockIdx.z % spins;
  const double* tile_weights = weights ? weights + tile.begin : nullptr;
  Arithmetic acc00 = 0.0, acc01 = 0.0, acc10 = 0.0, acc11 = 0.0;
  for (I jet = 0; jet < work_jets; ++jet) {
    const bool cross = (jet == 0);
    const double* a = ao + tile.ao_offset + jet * panel;
    const double* w = work + tile.work_offset + (spin * work_jets + jet) * panel;
    for (I begin = 0; begin < count; begin += @TILE@) {
      const I p = begin + y;
      const Arithmetic am0_in = p < count && mu0 < n ? static_cast<Arithmetic>(a[p * n + mu0]) : Arithmetic(0.0);
      const Arithmetic am1_in = p < count && mu1 < n ? static_cast<Arithmetic>(a[p * n + mu1]) : Arithmetic(0.0);
      const Arithmetic r0 = p < count && nu_load0 < n ? static_cast<Arithmetic>(w[p * n + nu_load0]) : Arithmetic(0.0);
      const Arithmetic r1 = p < count && nu_load1 < n ? static_cast<Arithmetic>(w[p * n + nu_load1]) : Arithmetic(0.0);
      am[y][x] = am0_in;
      am[y][x + @TILE@] = am1_in;
      if (!cross) {
        bool s0, s1, unsafe_a;
        if constexpr (std::is_same_v<Arithmetic, float>) {
          constexpr float limit_f = 0x1p30f;
          s0 = fabsf(r0) <= limit_f;
          s1 = fabsf(r1) <= limit_f;
          unsafe_a = !(fabsf(am0_in) <= limit_f) || !(fabsf(am1_in) <= limit_f);
        } else {
          constexpr double limit_d = 0x1p128;
          s0 = fabs(r0) <= limit_d;
          s1 = fabs(r1) <= limit_d;
          unsafe_a = !(fabs(am0_in) <= limit_d) || !(fabs(am1_in) <= limit_d);
        }
        constexpr double weight_limit = std::is_same_v<Arithmetic, float> ? 0x1p30 : 0x1p128;
        wn[y][x] = s0 ? r0 + r0 : r0;
        wn[y][x + @TILE@] = s1 ? r1 + r1 : r1;
        const bool unsafe_weight =
            !tile_weights || (p < count && fabs(tile_weights[p]) > weight_limit);
        const bool unsafe = unsafe_weight || !s0 || !s1 || unsafe_a;
        const bool reuse_diagonal = !__syncthreads_or(unsafe);
        if (reuse_diagonal) {
          if (mu0 < n && nu0 < n && mu0 <= nu1) {
            #pragma unroll 4
            for (I k = 0; k < @TILE@; ++k) {
              const Arithmetic a0 = am[k][x], a1 = am[k][x + @TILE@];
              const Arithmetic w0 = wn[k][y], w1 = wn[k][y + @TILE@];
              if constexpr (std::is_same_v<Arithmetic, double>) {
                acc00 = fma(a0, w0, acc00);
                acc01 = fma(a0, w1, acc01);
                acc10 = fma(a1, w0, acc10);
                acc11 = fma(a1, w1, acc11);
              } else {
                acc00 += a0 * w0;
                acc01 += a0 * w1;
                acc10 += a1 * w0;
                acc11 += a1 * w1;
              }
            }
          }
        } else {
          an[y][x] = p < count && nu_load0 < n ? static_cast<Arithmetic>(a[p * n + nu_load0]) : Arithmetic(0.0);
          an[y][x + @TILE@] = p < count && nu_load1 < n ? static_cast<Arithmetic>(a[p * n + nu_load1]) : Arithmetic(0.0);
          wm[y][x] = p < count && mu0 < n ? static_cast<Arithmetic>(w[p * n + mu0]) : Arithmetic(0.0);
          wm[y][x + @TILE@] = p < count && mu1 < n ? static_cast<Arithmetic>(w[p * n + mu1]) : Arithmetic(0.0);
          scaled_wn[y][x] = s0;
          scaled_wn[y][x + @TILE@] = s1;
          __syncthreads();
          #pragma unroll 4
          for (I k = 0; k < @TILE@; ++k) {
            const Arithmetic orig0 = scaled_wn[k][y] ? wn[k][y] * Arithmetic(0.5) : wn[k][y];
            const Arithmetic orig1 =
                scaled_wn[k][y + @TILE@] ? wn[k][y + @TILE@] * Arithmetic(0.5) : wn[k][y + @TILE@];
            const Arithmetic a0 = am[k][x], a1 = am[k][x + @TILE@];
            const Arithmetic wm0 = wm[k][x], wm1 = wm[k][x + @TILE@];
            const Arithmetic an0 = an[k][y], an1 = an[k][y + @TILE@];
            if (mu0 < n && nu0 < n && mu0 <= nu0) acc00 += a0 * orig0 + wm0 * an0;
            if (mu0 < n && nu1 < n && mu0 <= nu1) acc01 += a0 * orig1 + wm0 * an1;
            if (mu1 < n && nu0 < n && mu1 <= nu0) acc10 += a1 * orig0 + wm1 * an0;
            if (mu1 < n && nu1 < n && mu1 <= nu1) acc11 += a1 * orig1 + wm1 * an1;
          }
        }
      } else {
        const Arithmetic an0_in = p < count && nu_load0 < n ? static_cast<Arithmetic>(a[p * n + nu_load0]) : Arithmetic(0.0);
        const Arithmetic an1_in = p < count && nu_load1 < n ? static_cast<Arithmetic>(a[p * n + nu_load1]) : Arithmetic(0.0);
        const Arithmetic wm0_in = p < count && mu0 < n ? static_cast<Arithmetic>(w[p * n + mu0]) : Arithmetic(0.0);
        const Arithmetic wm1_in = p < count && mu1 < n ? static_cast<Arithmetic>(w[p * n + mu1]) : Arithmetic(0.0);
        an[y][x] = an0_in;
        an[y][x + @TILE@] = an1_in;
        wm[y][x] = wm0_in;
        wm[y][x + @TILE@] = wm1_in;
        wn[y][x] = r0;
        wn[y][x + @TILE@] = r1;
        if constexpr (std::is_same_v<Arithmetic, double>) {
          const bool unsafe = !(fabs(am0_in) <= 0x1p128) || !(fabs(am1_in) <= 0x1p128) ||
                              !(fabs(an0_in) <= 0x1p128) || !(fabs(an1_in) <= 0x1p128) ||
                              !(fabs(wm0_in) <= 0x1p128) || !(fabs(wm1_in) <= 0x1p128) ||
                              !(fabs(r0) <= 0x1p128) || !(fabs(r1) <= 0x1p128);
          const bool safe_cross = !__syncthreads_or(unsafe);
          if (mu0 < n && nu0 < n && mu0 <= nu1) {
            if (safe_cross && fabs(acc00) <= 0x1p1020 && fabs(acc01) <= 0x1p1020 &&
                fabs(acc10) <= 0x1p1020 && fabs(acc11) <= 0x1p1020) {
              #pragma unroll 4
              for (I k = 0; k < @TILE@; ++k) {
                const double a0 = am[k][x], a1 = am[k][x + @TILE@];
                const double wm0 = wm[k][x], wm1 = wm[k][x + @TILE@];
                const double an0 = an[k][y], an1 = an[k][y + @TILE@];
                const double wn0 = wn[k][y], wn1 = wn[k][y + @TILE@];
                acc00 = fma(wm0, an0, fma(a0, wn0, acc00));
                acc01 = fma(wm0, an1, fma(a0, wn1, acc01));
                acc10 = fma(wm1, an0, fma(a1, wn0, acc10));
                acc11 = fma(wm1, an1, fma(a1, wn1, acc11));
              }
            } else {
              auto safe_step = [&](double& acc, I ix, I iy) {
                const double tile_prior = acc;
                #pragma unroll 4
                for (I k = 0; k < @TILE@; ++k)
                  acc = fma(wm[k][ix], an[k][iy], fma(am[k][ix], wn[k][iy], acc));
                if (!(fabs(acc) <= 0x1.fffffffffffffp1023)) {
                  acc = tile_prior;
                  for (I k = 0; k < @TILE@; ++k) {
                    const double prior = acc;
                    acc = fma(wm[k][ix], an[k][iy], fma(am[k][ix], wn[k][iy], acc));
                    if (!(fabs(acc) <= 0x1.fffffffffffffp1023))
                      acc = prior + (am[k][ix] * wn[k][iy] + wm[k][ix] * an[k][iy]);
                  }
                }
              };
              if (mu0 < n && nu0 < n && mu0 <= nu0) safe_step(acc00, x, y);
              if (mu0 < n && nu1 < n && mu0 <= nu1) safe_step(acc01, x, y + @TILE@);
              if (mu1 < n && nu0 < n && mu1 <= nu0) safe_step(acc10, x + @TILE@, y);
              if (mu1 < n && nu1 < n && mu1 <= nu1) safe_step(acc11, x + @TILE@, y + @TILE@);
            }
          }
        } else {
          __syncthreads();
          if (mu0 < n && nu0 < n && mu0 <= nu1) {
            #pragma unroll 4
            for (I k = 0; k < @TILE@; ++k) {
              const float a0 = am[k][x], a1 = am[k][x + @TILE@];
              const float wm0 = wm[k][x], wm1 = wm[k][x + @TILE@];
              const float an0 = an[k][y], an1 = an[k][y + @TILE@];
              const float wn0 = wn[k][y], wn1 = wn[k][y + @TILE@];
              acc00 += a0 * wn0 + wm0 * an0;
              acc01 += a0 * wn1 + wm0 * an1;
              acc10 += a1 * wn0 + wm1 * an0;
              acc11 += a1 * wn1 + wm1 * an1;
            }
          }
        }
      }
      __syncthreads();
    }
  }
  double* local_out = potential + tile.potential_offset + spin * n * n;
  auto store = [&](I mu, I nu, Arithmetic val) {
    if (mu < n && nu < n && mu <= nu) {
      const double combined = finite(static_cast<double>(val), error, 3);
      local_out[mu * n + nu] = combined;
      local_out[nu * n + mu] = combined;
    }
  };
  store(mu0, nu0, acc00);
  store(mu0, nu1, acc01);
  store(mu1, nu0, acc10);
  store(mu1, nu1, acc11);
}

"""

_ORDERED_SCATTER = r"""__device__ I compact_row_lower_bound(const size_t* map, I active, I row) {
  if (!map) return row < active ? row : active;
  I first = 0, end = active;
  while (first < end) {
    const I middle = first + (end - first) / 2;
    if (map[middle] < size_t(row)) first = middle + 1;
    else end = middle;
  }
  return first;
}

template<bool Segmented = false, class Arithmetic = double>
__global__ void batch_ordered_scatter(const CudaXcCompactTile* tiles, I tile_count,
    const double* local, const double* point_totals, I batch_begin, const size_t* ids,
    I full_n, double* potential, double* totals, int* error) {
  const I spin = blockIdx.x;
  __shared__ I group_end, owned_begin, owned_end;
  for (I tile_index = 0; tile_index < tile_count;) {
    const auto& tile = tiles[tile_index];
    const auto* map = compact_tile_ids(tile, ids, full_n);
    const I active = tile.active;
    if (threadIdx.x == 0) {
      // Maps are validated sorted and unique. The lower global AO row owns
      // both symmetric entries, so row strips cannot race across CTAs.
      if constexpr (Segmented) {
        const I row = I(blockIdx.y) * @TILE@;
        owned_begin = compact_row_lower_bound(map, active, row);
        owned_end = compact_row_lower_bound(map, active, row + @TILE@);
      } else {
        owned_begin = 0;
        owned_end = active;
      }
      group_end = tile_index + 1;
      for (; group_end < tile_count; ++group_end) {
        const auto& next = tiles[group_end];
        if (next.active != tile.active) break;
        const auto* next_map = compact_tile_ids(next, ids, full_n);
        bool identical = true;
        for (I column = 0; column < active && identical; ++column)
          identical = (map ? map[column] : size_t(column)) ==
                      (next_map ? next_map[column] : size_t(column));
        if (!identical) break;
      }
    }
    __syncthreads();
    // Snapshot before the final barrier: a faster lane may start discovering
    // the next group as soon as that barrier releases the current group.
    const I next_tile = group_end;
    // Ownership stays fixed across maps and groups. No owner depends on any
    // other CTA advancing to the same tile before it can update its entries.
    for (I pair = owned_begin * active + threadIdx.x;
         pair < owned_end * active; pair += blockDim.x) {
      const I mu = pair / active, nu = pair % active;
      if (mu > nu) continue;
      const I row = map ? map[mu] : mu, col = map ? map[nu] : nu;
      const I target = (spin * full_n + row) * full_n + col;
      double value = potential[target];
      // Register accumulation changes only global traffic for equal maps, not
      // any per-entry floating-point addition or the original tile ordering.
      for (I member = tile_index; member < next_tile; ++member)
        value = finite(value + local[tiles[member].potential_offset +
                                     spin * active * active + pair], error, 3);
      potential[target] = value;
      potential[(spin * full_n + col) * full_n + row] = value;
    }
    if (point_totals && spin == 0 && (!Segmented || blockIdx.y == 0) && threadIdx.x < 3) {
      const I channel = threadIdx.x;
      for (I member = tile_index; member < next_tile; ++member) {
        const auto& current = tiles[member];
        const auto* source = point_totals + 3 * (current.begin - batch_begin) + channel * current.count;
        Arithmetic value = 0.0;
        for (I point = 0; point < I(current.count); ++point)
          value += static_cast<Arithmetic>(source[point]);
        totals[channel] = finite(totals[channel] + static_cast<double>(value), error, 3);
      }
    }
    __syncthreads();
    tile_index = next_tile;
  }
}

"""

_BATCH_LAUNCHES = r"""template <class Arithmetic, bool Occupied = false>
inline void launch_batch_density_typed(cudaStream_t stream, const CudaXcLayout& layout,
    const CudaXcCompactTile* tiles, I tile_count, I max_active, const double* density, const double* ao,
    double* work, double* features, I batch_begin, const size_t* ids, int* error,
    CudaXcOccupiedDensity occupied = {}) {
  if (!Occupied || occupied.provisional) {
    constexpr I B = 2 * @TILE@;
    batch_density_products_2x2<Arithmetic, Occupied><<<dim3((max_active + B - 1) / B,
        (layout.tile_points + B - 1) / B, tile_count * layout.spins * layout.work_jets),
        dim3(@TILE@, @TILE@), 0, stream>>>(tiles, density, ao, work, layout.nao, layout.spins,
        layout.work_jets, ids, error, occupied, layout.jets);
  } else {
    batch_density_products<Arithmetic, Occupied><<<dim3((max_active + @TILE@ - 1) / @TILE@,
        (layout.tile_points + @TILE@ - 1) / @TILE@, tile_count * layout.spins * layout.work_jets),
        dim3(@TILE@, @TILE@), 0, stream>>>(tiles, density, ao, work, layout.nao, layout.spins,
        layout.work_jets, ids, error, occupied, layout.jets);
  }
  generativeqc_tensor::cuda_check(cudaGetLastError());
  batch_density_features<Occupied><<<dim3(generativeqc_tensor::blocks(layout.spins * layout.tile_points * 32,
      128), tile_count), 128, 0, stream>>>(tiles, ao, work, features, batch_begin, layout.spins,
      layout.jets, layout.work_jets, layout.feature_terms, layout.functional, ids, error, occupied);
}

inline void launch_batch_density(cudaStream_t stream, const CudaXcLayout& layout,
    const CudaXcCompactTile* tiles, I tile_count, I max_active, const double* density, const double* ao,
    double* work, double* features, I batch_begin, const size_t* ids, int* error,
    CudaXcOccupiedDensity occupied = {}) {
  // A missing witness must not reserve the factor branch's registers or FP64
  // shared panels, especially in the incumbent FP32 projection kernel.
  // When an occupied MO factor is available, O(N_occ) single-pass FP64
  // projection is both faster than 2-pass exponent-scaled FP32 projection and
  // keeps rho/sigma/tau exact FP64 during bounded potential warmup.
  if (occupied.coefficients && layout.fp32_contractions)
    launch_batch_density_typed<float, true>(stream, layout, tiles, tile_count, max_active, density,
        ao, work, features, batch_begin, ids, error, occupied);
  else if (occupied.coefficients)
    launch_batch_density_typed<double, true>(stream, layout, tiles, tile_count, max_active, density,
        ao, work, features, batch_begin, ids, error, occupied);
  else if (layout.fp32_contractions)
    launch_batch_density_typed<float>(stream, layout, tiles, tile_count, max_active, density, ao,
        work, features, batch_begin, ids, error, occupied);
  else
    launch_batch_density_typed<double>(stream, layout, tiles, tile_count, max_active, density, ao,
        work, features, batch_begin, ids, error, occupied);
}

template <class Arithmetic>
inline void launch_batch_potential_typed(cudaStream_t stream, const CudaXcLayout& layout,
    const CudaXcCompactTile* tiles, I tile_count, I max_active, const double* ao, const double* coefficients,
    const double* weights, double* work, double* local, const double* point_totals,
    I batch_begin, const size_t* ids, double* potential, double* totals, int* error) {
  const bool diagonal = layout.work_jets == 4;
  if (diagonal)
    batch_diagonal_potential_panels<<<dim3(generativeqc_tensor::blocks(layout.spins * layout.tile_points * max_active,
        128), tile_count), 128, 0, stream>>>(tiles, ao, coefficients, weights, work, batch_begin,
        layout.spins, layout.feature_terms, layout.work_jets, error);
  else
    batch_potential_panels<<<dim3(generativeqc_tensor::blocks(layout.spins * layout.tile_points * max_active,
      128), tile_count), 128, 0, stream>>>(tiles, ao, coefficients, weights, work, batch_begin,
      layout.spins, layout.feature_terms, layout.work_jets, error);
  generativeqc_tensor::cuda_check(cudaGetLastError());
  const I columns = (max_active + @TILE@ - 1) / @TILE@;
  if (diagonal) {
    constexpr I B = 2 * @TILE@;
    const I cols2 = (max_active + B - 1) / B;
    batch_local_diagonal_potentials_2x2<Arithmetic><<<dim3(cols2 * (cols2 + 1) / 2, 1, tile_count * layout.spins),
        dim3(@TILE@, @TILE@), 0, stream>>>(tiles, ao, work, local, layout.spins, layout.work_jets, error, weights);
  } else
    batch_local_potentials<Arithmetic><<<dim3(columns * (columns + 1) / 2, 1, tile_count * layout.spins),
      dim3(@TILE@, @TILE@), 0, stream>>>(tiles, ao, work, local, layout.spins, layout.work_jets, error);
  generativeqc_tensor::cuda_check(cudaGetLastError());
  // Preserve small-group execution. Large groups parallelize only output
  // ownership, with an explicit launch-domain fallback and no new scratch.
  if (max_active > 128 && layout.nao <= size_t{65535} * @TILE@)
    batch_ordered_scatter<true, Arithmetic><<<dim3(layout.spins, (layout.nao + @TILE@ - 1) / @TILE@),
        128, 0, stream>>>(tiles, tile_count, local, point_totals, batch_begin, ids,
        layout.nao, potential, totals, error);
  else
    batch_ordered_scatter<false, Arithmetic><<<layout.spins, 128, 0, stream>>>(tiles, tile_count, local, point_totals,
        batch_begin, ids, layout.nao, potential, totals, error);
}
inline void launch_batch_potential(cudaStream_t stream, const CudaXcLayout& layout,
    const CudaXcCompactTile* tiles, I tile_count, I max_active, const double* ao, const double* coefficients,
    const double* weights, double* work, double* local, const double* point_totals,
    I batch_begin, const size_t* ids, double* potential, double* totals, int* error) {
  if (layout.fp32_contractions)
    launch_batch_potential_typed<float>(stream, layout, tiles, tile_count, max_active, ao, coefficients,
        weights, work, local, point_totals, batch_begin, ids, potential, totals, error);
  else
    launch_batch_potential_typed<double>(stream, layout, tiles, tile_count, max_active, ao, coefficients,
        weights, work, local, point_totals, batch_begin, ids, potential, totals, error);
}
}  // namespace
}  // namespace generativeqc::dft::cuda_xc_detail
"""

_SOURCE = (
    _BATCH_OPEN
    + _COMPACT_TILE_IDS
    + _BATCH_CONTRACTIONS
    + _ORDERED_SCATTER
    + _BATCH_LAUNCHES
)


def emit_xc_ordered_scatter(
    schedule: XcMatrixSchedule = DEFAULT_XC_MATRIX_SCHEDULE,
) -> str:
    """Share deterministic compact-map scatter with a non-native buffer owner."""
    if not isinstance(schedule, XcMatrixSchedule):
        raise TypeError("XC scatter requires XcMatrixSchedule")
    return (_COMPACT_TILE_IDS + _ORDERED_SCATTER).replace("@TILE@", str(schedule.tile))
