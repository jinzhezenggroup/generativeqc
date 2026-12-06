#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "scf/cuda/direct_constants.hpp"
#include "scf/cuda/direct_queue_index.cuh"
#include "scf/cuda/direct_rys_tables.cuh"
#include "scf/cuda/direct_rys_values.hpp"
#include "scf/cuda/direct_screening.cuh"
#include "scf/cuda/matrix_index.cuh"

namespace generativeqc::scf::cuda_execution {
namespace {

inline constexpr double kTwoPi52 = 34.986836655249725693499403766454;
inline constexpr unsigned kRysValueThreads = 128U;

// Fast inline F0(T) for (ss|ss) where no higher Rys root or 1D recurrence is needed.
__device__ __forceinline__ double eval_boys_f0(double arg) {
  if (arg < 0.05) {
    double f0 = 1.0;
    double term = 1.0;
#pragma unroll
    for (int k = 1; k <= 10; ++k) {
      term *= -arg / static_cast<double>(k);
      f0 += term / static_cast<double>(2 * k + 1);
    }
    return f0;
  }
  const double s = sqrt(arg);
  return direct_rys_tables::kRysSqrtPiOver4 * erf(s) / s;
}

// CCA/libcint Cartesian component angular powers matching molecule::cartesian_components(l).
__device__ __constant__ std::uint8_t kCartLx[4][10] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {2, 1, 1, 0, 0, 0, 0, 0, 0, 0},
    {3, 2, 2, 1, 1, 1, 0, 0, 0, 0},
};
__device__ __constant__ std::uint8_t kCartLy[4][10] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 1, 0, 2, 1, 0, 0, 0, 0, 0},
    {0, 1, 0, 2, 1, 0, 3, 2, 1, 0},
};
__device__ __constant__ std::uint8_t kCartLz[4][10] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 1, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 1, 0, 1, 2, 0, 0, 0, 0},
    {0, 0, 1, 0, 1, 2, 0, 1, 2, 3},
};
// 1 / sqrt((2*lx-1)!! (2*ly-1)!! (2*lz-1)!!), matching direct_ao_coefficients.
__device__ __constant__ double kCartNorm[4][10] = {
    {1.0},
    {1.0, 1.0, 1.0},
    {0.57735026918962576451, 1.0, 1.0, 0.57735026918962576451, 1.0, 0.57735026918962576451},
    {0.25819888974716112568, 0.57735026918962576451, 0.57735026918962576451, 0.57735026918962576451,
     1.0, 0.57735026918962576451, 0.25819888974716112568, 0.57735026918962576451,
     0.57735026918962576451, 0.25819888974716112568},
};

__host__ __device__ constexpr int cart_count(int l) { return (l + 1) * (l + 2) / 2; }

/** Fill 1D VRR + HRR table G[a][b][c][d] for one axis and one Rys root.
 *
 * Layout: G[(((a * (LB+1) + b) * (LC+1) + c) * (LD+1) + d)].
 * Uses exact 2D-VRR (i in [0..LA+LB], k in [0..LC+LD]) followed by ket HRR
 * (d = 1..LD) and bra HRR (b = 1..LB) with ab = B - A, cd = D - C.
 */
template <int LA, int LB, int LC, int LD>
__device__ __forceinline__ void fill_rys_1d_axis(double seed, double c0, double cp, double b10,
                                                 double b01, double b00, double ab, double cd,
                                                 double* __restrict__ out) {
  constexpr int kMaxI = LA + LB;
  constexpr int kMaxK = LC + LD;
  // Step 1: 2D-VRR into tiny register/local buffer v[i][k].
  double v[(kMaxI + 1) * (kMaxK + 1)];
  v[0] = seed;
  if constexpr (kMaxI >= 1) {
    v[1 * (kMaxK + 1) + 0] = c0 * v[0];
#pragma unroll
    for (int i = 2; i <= kMaxI; ++i) {
      v[i * (kMaxK + 1) + 0] = c0 * v[(i - 1) * (kMaxK + 1) + 0] +
                               static_cast<double>(i - 1) * b10 * v[(i - 2) * (kMaxK + 1) + 0];
    }
  }
  if constexpr (kMaxK >= 1) {
    v[0 * (kMaxK + 1) + 1] = cp * v[0];
#pragma unroll
    for (int i = 1; i <= kMaxI; ++i) {
      v[i * (kMaxK + 1) + 1] =
          cp * v[i * (kMaxK + 1) + 0] + static_cast<double>(i) * b00 * v[(i - 1) * (kMaxK + 1) + 0];
    }
#pragma unroll
    for (int k = 2; k <= kMaxK; ++k) {
      v[0 * (kMaxK + 1) + k] = cp * v[0 * (kMaxK + 1) + (k - 1)] +
                               static_cast<double>(k - 1) * b01 * v[0 * (kMaxK + 1) + (k - 2)];
#pragma unroll
      for (int i = 1; i <= kMaxI; ++i) {
        v[i * (kMaxK + 1) + k] = cp * v[i * (kMaxK + 1) + (k - 1)] +
                                 static_cast<double>(k - 1) * b01 * v[i * (kMaxK + 1) + (k - 2)] +
                                 static_cast<double>(i) * b00 * v[(i - 1) * (kMaxK + 1) + (k - 1)];
      }
    }
  }

  // Step 2: Ket HRR (c, d) for each bra index i in [0..LA+LB], then Bra HRR (a, b).
  // Use compact intermediate hk[i][c][d] only when LB > 0 and LD > 0; otherwise direct!
  constexpr int kStrideD = 1;
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  if constexpr (LB == 0 && LD == 0) {
#pragma unroll
    for (int a = 0; a <= LA; ++a) {
#pragma unroll
      for (int c = 0; c <= LC; ++c) {
        out[a * kStrideA + c * kStrideC] = v[a * (kMaxK + 1) + c];
      }
    }
  } else if constexpr (LD == 0) {
    // Only bra HRR needed: (a, b, c, 0) = (a+1, b-1, c, 0) - ab * (a, b-1, c, 0).
#pragma unroll
    for (int c = 0; c <= LC; ++c) {
      double row[kMaxI + 1];
#pragma unroll
      for (int i = 0; i <= kMaxI; ++i) row[i] = v[i * (kMaxK + 1) + c];
#pragma unroll
      for (int a = 0; a <= LA; ++a) out[a * kStrideA + 0 * kStrideB + c * kStrideC] = row[a];
#pragma unroll
      for (int b = 1; b <= LB; ++b) {
#pragma unroll
        for (int a = 0; a <= kMaxI - b; ++a) row[a] = row[a + 1] - ab * row[a];
#pragma unroll
        for (int a = 0; a <= LA; ++a) out[a * kStrideA + b * kStrideB + c * kStrideC] = row[a];
      }
    }
  } else if constexpr (LB == 0) {
    // Only ket HRR needed: (a, 0, c, d) = (a, 0, c+1, d-1) - cd * (a, 0, c, d-1).
#pragma unroll
    for (int a = 0; a <= LA; ++a) {
      double row[kMaxK + 1];
#pragma unroll
      for (int k = 0; k <= kMaxK; ++k) row[k] = v[a * (kMaxK + 1) + k];
#pragma unroll
      for (int c = 0; c <= LC; ++c) out[a * kStrideA + c * kStrideC + 0 * kStrideD] = row[c];
#pragma unroll
      for (int d = 1; d <= LD; ++d) {
#pragma unroll
        for (int c = 0; c <= kMaxK - d; ++c) row[c] = row[c + 1] - cd * row[c];
#pragma unroll
        for (int c = 0; c <= LC; ++c) out[a * kStrideA + c * kStrideC + d * kStrideD] = row[c];
      }
    }
  } else {
    // Both ket HRR and bra HRR: first ket HRR for each i -> hk[i][c][d], then bra HRR.
    double hk[(kMaxI + 1) * (LC + 1) * (LD + 1)];
#pragma unroll
    for (int i = 0; i <= kMaxI; ++i) {
      double row[kMaxK + 1];
#pragma unroll
      for (int k = 0; k <= kMaxK; ++k) row[k] = v[i * (kMaxK + 1) + k];
#pragma unroll
      for (int c = 0; c <= LC; ++c) hk[i * kStrideB + c * kStrideC + 0] = row[c];
#pragma unroll
      for (int d = 1; d <= LD; ++d) {
#pragma unroll
        for (int c = 0; c <= kMaxK - d; ++c) row[c] = row[c + 1] - cd * row[c];
#pragma unroll
        for (int c = 0; c <= LC; ++c) hk[i * kStrideB + c * kStrideC + d] = row[c];
      }
    }
#pragma unroll
    for (int cd_idx = 0; cd_idx < kStrideB; ++cd_idx) {
      double row[kMaxI + 1];
#pragma unroll
      for (int i = 0; i <= kMaxI; ++i) row[i] = hk[i * kStrideB + cd_idx];
#pragma unroll
      for (int a = 0; a <= LA; ++a) out[a * kStrideA + 0 * kStrideB + cd_idx] = row[a];
#pragma unroll
      for (int b = 1; b <= LB; ++b) {
#pragma unroll
        for (int a = 0; a <= kMaxI - b; ++a) row[a] = row[a + 1] - ab * row[a];
#pragma unroll
        for (int a = 0; a <= LA; ++a) out[a * kStrideA + b * kStrideB + cd_idx] = row[a];
      }
    }
  }
}

/** Conservative shell-quartet Fock screening for raw J and/or raw K.
 * Matches direct_shell_quartet_survives_screening, using full 1.0*exchange_bound
 * whenever raw K is requested so raw K never drops elements kept by exchange_only.
 */
__device__ __forceinline__ bool rys_shell_quartet_survives(
    const DeviceBatch& batch, std::size_t first_pair, std::size_t second_pair,
    double screening_tolerance, const double* shell_pair_bounds,
    const ShellPairDensityBounds* shell_pair_density_bounds, bool unrestricted, bool want_j,
    bool want_k, bool geometry_only = false) {
  const double quartet_bound = shell_pair_bounds[first_pair] * shell_pair_bounds[second_pair];
  if (quartet_bound < screening_tolerance) return false;
  if (geometry_only || screening_tolerance <= 0.0) return true;

  const std::int32_t system = batch.shell_pair_systems[first_pair];
  const std::int32_t first_shell = batch.shell_pair_first[first_pair];
  const std::int32_t second_shell = batch.shell_pair_second[first_pair];
  const std::int32_t third_shell = batch.shell_pair_first[second_pair];
  const std::int32_t fourth_shell = batch.shell_pair_second[second_pair];

  double density_bound = 0.0;
  if (want_j) {
    const ShellPairDensityBounds ab = shell_pair_density_bounds[first_pair];
    const ShellPairDensityBounds cd = shell_pair_density_bounds[second_pair];
    density_bound = fmax(ab.coulomb, cd.coulomb);
  }
  if (want_k) {
    const std::size_t ac_pair = system_shell_pair_index(batch, system, first_shell, third_shell);
    const std::size_t ad_pair = system_shell_pair_index(batch, system, first_shell, fourth_shell);
    const std::size_t bc_pair = system_shell_pair_index(batch, system, second_shell, third_shell);
    const std::size_t bd_pair = system_shell_pair_index(batch, system, second_shell, fourth_shell);
    const ShellPairDensityBounds ac = shell_pair_density_bounds[ac_pair];
    const ShellPairDensityBounds ad = shell_pair_density_bounds[ad_pair];
    const ShellPairDensityBounds bc = shell_pair_density_bounds[bc_pair];
    const ShellPairDensityBounds bd = shell_pair_density_bounds[bd_pair];
    double exch_bound;
    if (unrestricted) {
      exch_bound = fmax(fmax(fmax(ac.exchange_alpha, ac.exchange_beta),
                             fmax(ad.exchange_alpha, ad.exchange_beta)),
                        fmax(fmax(bc.exchange_alpha, bc.exchange_beta),
                             fmax(bd.exchange_alpha, bd.exchange_beta)));
    } else {
      exch_bound = fmax(fmax(ac.exchange_alpha, ad.exchange_alpha),
                        fmax(bc.exchange_alpha, bd.exchange_alpha));
    }
    density_bound = want_j ? fmax(density_bound, exch_bound) : exch_bound;
  }
  return !(quartet_bound * density_bound < screening_tolerance);
}

__device__ __forceinline__ std::size_t geometry_probe_pair(std::size_t a, std::size_t b) {
  const auto hi = a > b ? a : b;
  const auto lo = a > b ? b : a;
  return hi * (hi + 1) / 2 + lo;
}

/** Direct non-symmetric global scatter of one box component (i,j,k,l) with weight v.
 * Marked __noinline__ so this cold UHF/asymmetric path does not bloat register
 * allocation in the symmetric RHF hot loops. */
static __device__ __noinline__ void scatter_k_direct(std::size_t n, std::size_t mat_size,
                                                     std::size_t spin_offset, bool unrestricted,
                                                     const double* spin_density, double* k_out,
                                                     std::size_t i, std::size_t j, std::size_t k,
                                                     std::size_t l, double v) {
  const unsigned spins = unrestricted ? 2U : 1U;
  for (unsigned s = 0; s < spins; ++s) {
    const double* d = spin_density + spin_offset + s * mat_size;
    double* ko = k_out + spin_offset + s * mat_size;
    const double d_jl = d[matrix_index(j, l, n)];
    const double d_lj = d[matrix_index(l, j, n)];
    const double d_jk = d[matrix_index(j, k, n)];
    const double d_kj = d[matrix_index(k, j, n)];
    const double d_il = d[matrix_index(i, l, n)];
    const double d_li = d[matrix_index(l, i, n)];
    const double d_ik = d[matrix_index(i, k, n)];
    const double d_ki = d[matrix_index(k, i, n)];
    if (d_jl != 0.0) atomicAdd(ko + matrix_index(i, k, n), v * d_jl);
    if (d_lj != 0.0) atomicAdd(ko + matrix_index(k, i, n), v * d_lj);
    if (d_jk != 0.0) atomicAdd(ko + matrix_index(i, l, n), v * d_jk);
    if (d_kj != 0.0) atomicAdd(ko + matrix_index(l, i, n), v * d_kj);
    if (d_il != 0.0) atomicAdd(ko + matrix_index(j, k, n), v * d_il);
    if (d_li != 0.0) atomicAdd(ko + matrix_index(k, j, n), v * d_li);
    if (d_ik != 0.0) atomicAdd(ko + matrix_index(j, l, n), v * d_ik);
    if (d_ki != 0.0) atomicAdd(ko + matrix_index(l, j, n), v * d_ki);
  }
}

/** Check once per Fock build whether the RHF Cartesian spin density is exact
 * symmetric across all active systems; caller pre-zeroes *asym_flag (0 = symmetric)
 * and this kernel sets bit 0 (1 = non-symmetric) if any entry disagrees. */
__global__ void direct_rys_check_density_symmetric_kernel(std::int32_t batch_size, std::size_t n,
                                                          const double* spin_density,
                                                          const std::uint8_t* active,
                                                          std::uint32_t* asym_flag) {
  const std::size_t mat_size = n * n;
  const std::size_t tri = n * (n - 1U) / 2U;
  const std::size_t total = static_cast<std::size_t>(batch_size) * tri;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t idx = tid; idx < total; idx += stride) {
    const std::int32_t sys = static_cast<std::int32_t>(idx / tri);
    if (active != nullptr && active[sys] == 0) continue;
    const std::size_t k = idx % tri;
    // Triangular index -> (r, c) with 0 <= c < r < n.
    std::size_t r =
        static_cast<std::size_t>(floor(0.5 * (1.0 + sqrt(1.0 + 8.0 * static_cast<double>(k)))));
    while (r * (r - 1U) / 2U > k) --r;
    while ((r + 1U) * r / 2U <= k) ++r;
    const std::size_t c = k - r * (r - 1U) / 2U;
    const double* d = spin_density + static_cast<std::size_t>(sys) * mat_size;
    if (d[matrix_index(r, c, n)] != d[matrix_index(c, r, n)]) {
      atomicOr(asym_flag, 1U);
      return;
    }
  }
}

/** Fold half-scattered symmetric output: M_final[r, c] = M[r, c] + M[c, r].
 * When asym_flag != nullptr, skips folding if *asym_flag != 0 (non-symmetric D). */
__global__ void direct_rys_symmetrize_matrix_kernel(std::int32_t batch_size, std::size_t n,
                                                    double* mat, const std::uint8_t* active,
                                                    const std::uint32_t* asym_flag) {
  if (asym_flag != nullptr && *asym_flag != 0U) return;
  const std::size_t mat_size = n * n;
  const std::size_t tri = n * (n + 1U) / 2U;
  const std::size_t total = static_cast<std::size_t>(batch_size) * tri;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (std::size_t idx = tid; idx < total; idx += stride) {
    const std::int32_t sys = static_cast<std::int32_t>(idx / tri);
    if (active != nullptr && active[sys] == 0) continue;
    const std::size_t k = idx % tri;
    std::size_t r =
        static_cast<std::size_t>(floor(0.5 * (-1.0 + sqrt(1.0 + 8.0 * static_cast<double>(k)))));
    while (r * (r + 1U) / 2U > k) --r;
    while ((r + 1U) * (r + 2U) / 2U <= k) ++r;
    const std::size_t c = k - r * (r + 1U) / 2U;
    double* m = mat + static_cast<std::size_t>(sys) * mat_size;
    if (r == c) {
      m[matrix_index(r, r, n)] *= 2.0;
    } else {
      const double sum = m[matrix_index(r, c, n)] + m[matrix_index(c, r, n)];
      m[matrix_index(r, c, n)] = sum;
      m[matrix_index(c, r, n)] = sum;
    }
  }
}

/**
 * Warp-per-bra Rys value kernel for small shell classes (N_AB * N_CD <= 16).
 *
 * Uses zero-contention cyclic warp striding over descending Schwarz-ordered
 * bra pairs (no global atomicAdd on a shared queue cursor) and 32-lane ket
 * striding with warp-synchronous early ket-tail break and warp-reduced J_ab.
 */
template <int LA, int LB, int LC, int LD>
__global__ __launch_bounds__(kRysValueThreads, 4) void direct_rys_value_small_kernel(
    DeviceBatch batch, const GeneratedShellPairStream* topology_ptr, double screening_tolerance,
    const double* schwarz_bounds, bool unrestricted, const double* total_density,
    const double* spin_density, const std::uint8_t* active, double* coulomb_out, double* full_k_out,
    double* range_k_out, DirectCoulombRange range_op, double omega, bool half_scatter_j,
    const std::uint32_t* sym_k_flag) {
  constexpr int kBraClass = LA * (LA + 1) / 2 + LB;
  constexpr int kKetClass = LC * (LC + 1) / 2 + LD;
  constexpr bool kSameClass = (kBraClass == kKetClass);
  constexpr int kNA = cart_count(LA);
  constexpr int kNB = cart_count(LB);
  constexpr int kNC = cart_count(LC);
  constexpr int kND = cart_count(LD);
  constexpr int kRoots = (LA + LB + LC + LD) / 2 + 1;
  constexpr int kGSize = (LA + 1) * (LB + 1) * (LC + 1) * (LD + 1);
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  const GeneratedShellPairStream& topo = *topology_ptr;
  const std::size_t stride = static_cast<std::size_t>(topo.batch_size) + 1U;
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t mat_size = n * n;
  const auto* density_bounds =
      reinterpret_cast<const ShellPairDensityBounds*>(topo.shell_pair_density_bounds);
  const bool want_j = (coulomb_out != nullptr);
  const bool want_full_k = (full_k_out != nullptr);
  const bool want_range_k = (range_k_out != nullptr);
  const bool want_any_k = want_full_k || want_range_k;
  const bool need_full =
      want_j || want_full_k || (want_range_k && range_op == DirectCoulombRange::Short);
  const bool need_lr = want_range_k && (range_op == DirectCoulombRange::Long ||
                                        range_op == DirectCoulombRange::Short);
  const bool is_short = (range_op == DirectCoulombRange::Short);

  std::uint64_t total_bra = 0;
  for (std::int32_t s = 0; s < topo.batch_size; ++s) {
    total_bra += topo.pair_class_offsets[kBraClass * stride + s + 1] -
                 topo.pair_class_offsets[kBraClass * stride + s];
  }
  if (total_bra == 0) return;

  const std::uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t warp_id = global_tid >> 5;
  const std::uint32_t lane = global_tid & 31U;
  const std::uint32_t num_warps = (gridDim.x * blockDim.x) >> 5;
  const std::uint32_t chunks_per_bra =
      (total_bra >= num_warps * 2U) ? 1U : ((total_bra * 4U >= num_warps) ? 8U : 32U);
  const std::uint64_t total_claims = total_bra * chunks_per_bra;

  for (std::uint64_t claim = warp_id; claim < total_claims; claim += num_warps) {
    const std::uint32_t bra_global = static_cast<std::uint32_t>(claim / chunks_per_bra);
    const std::uint32_t chunk_id = static_cast<std::uint32_t>(claim % chunks_per_bra);

    std::int32_t system = 0;
    std::uint32_t bra_local = bra_global;
    for (; system < topo.batch_size; ++system) {
      const std::uint32_t cnt = topo.pair_class_offsets[kBraClass * stride + system + 1] -
                                topo.pair_class_offsets[kBraClass * stride + system];
      if (bra_local < cnt) break;
      bra_local -= cnt;
    }
    if (system >= topo.batch_size) return;
    if (active != nullptr && active[system] == 0) continue;

    const std::uint32_t bra_begin = topo.pair_class_offsets[kBraClass * stride + system];
    const std::uint32_t ket_seg_begin = topo.pair_class_offsets[kKetClass * stride + system];
    const std::uint32_t ket_seg_end =
        kSameClass ? (ket_seg_begin + bra_local + 1U)
                   : topo.pair_class_offsets[kKetClass * stride + system + 1];
    const std::uint32_t ket_count = ket_seg_end - ket_seg_begin;
    const std::uint32_t chunk_len = (ket_count + chunks_per_bra - 1U) / chunks_per_bra;
    const std::uint32_t ket_begin = ket_seg_begin + chunk_id * chunk_len;
    const std::uint32_t ket_end = min(ket_seg_end, ket_begin + chunk_len);
    if (ket_begin >= ket_end) continue;
    const std::uint32_t bra_pair = topo.pair_order[bra_begin + bra_local];
    const double q_bra = topo.shell_pair_bounds[bra_pair];
    const double sys_d_max = topo.system_density_bounds[system];
    if (screening_tolerance > 0.0) {
      const double q_ket0 = topo.shell_pair_bounds[topo.pair_order[ket_begin]];
      if (q_bra * q_ket0 < screening_tolerance) continue;
      if (q_bra * q_ket0 * sys_d_max < screening_tolerance) continue;
    }

    const std::int32_t raw_a = batch.shell_pair_first[bra_pair];
    const std::int32_t raw_b = batch.shell_pair_second[bra_pair];
    const bool bra_swap = batch.shell_angular[raw_a] < batch.shell_angular[raw_b];
    const std::int32_t sa = bra_swap ? raw_b : raw_a;
    const std::int32_t sb = bra_swap ? raw_a : raw_b;
    const std::int32_t atom_a = batch.shell_atoms[sa];
    const std::int32_t atom_b = batch.shell_atoms[sb];
    const double ax = batch.positions[atom_a * 3 + 0];
    const double ay = batch.positions[atom_a * 3 + 1];
    const double az = batch.positions[atom_a * 3 + 2];
    const double bx = batch.positions[atom_b * 3 + 0];
    const double by = batch.positions[atom_b * 3 + 1];
    const double bz = batch.positions[atom_b * 3 + 2];
    const double abx = bx - ax, aby = by - ay, abz = bz - az;

    const std::size_t sys_ao_begin = static_cast<std::size_t>(system) * n;
    const std::size_t phys_off = static_cast<std::size_t>(system) * mat_size;
    const std::size_t spin_off =
        static_cast<std::size_t>(system) * (unrestricted ? 2U : 1U) * mat_size;
    const std::size_t ao_a =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sa]) - sys_ao_begin;
    const std::size_t ao_b =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sb]) - sys_ao_begin;
    const std::int64_t pb_begin = batch.shell_pair_primitive_offsets[bra_pair];
    const std::int64_t pb_end = batch.shell_pair_primitive_offsets[bra_pair + 1];
    const double sym_ab = (sa == sb) ? 0.5 : 1.0;

    // Bra-resident Coulomb accumulator across each lane's ket stride (warp-reduced at end).
    double j_ab_acc[kNA * kNB];
    if (want_j) {
#pragma unroll
      for (int idx = 0; idx < kNA * kNB; ++idx) j_ab_acc[idx] = 0.0;
    }

    for (std::uint32_t ket_base = ket_begin; ket_base < ket_end; ket_base += 32U) {
      if (screening_tolerance > 0.0) {
        const double q_first = topo.shell_pair_bounds[topo.pair_order[ket_base]];
        if (q_bra * q_first < screening_tolerance ||
            q_bra * q_first * sys_d_max < screening_tolerance) {
          break;
        }
      }
      const std::uint32_t ket_pos = ket_base + lane;
      if (ket_pos >= ket_end) continue;
      const std::uint32_t ket_pair = topo.pair_order[ket_pos];
      const double q_ket = topo.shell_pair_bounds[ket_pair];
      if (screening_tolerance > 0.0) {
        if (q_bra * q_ket < screening_tolerance) continue;
        if (q_bra * q_ket * sys_d_max < screening_tolerance) continue;
      }
      if (!rys_shell_quartet_survives(batch, bra_pair, ket_pair, screening_tolerance,
                                      topo.shell_pair_bounds, density_bounds, unrestricted, want_j,
                                      want_any_k)) {
        continue;
      }

      const std::int32_t raw_c = batch.shell_pair_first[ket_pair];
      const std::int32_t raw_d = batch.shell_pair_second[ket_pair];
      const bool ket_swap = batch.shell_angular[raw_c] < batch.shell_angular[raw_d];
      const std::int32_t sc = ket_swap ? raw_d : raw_c;
      const std::int32_t sd = ket_swap ? raw_c : raw_d;
      const std::int32_t atom_c = batch.shell_atoms[sc];
      const std::int32_t atom_d = batch.shell_atoms[sd];
      const double cx = batch.positions[atom_c * 3 + 0];
      const double cy = batch.positions[atom_c * 3 + 1];
      const double cz = batch.positions[atom_c * 3 + 2];
      const double dx = batch.positions[atom_d * 3 + 0];
      const double dy = batch.positions[atom_d * 3 + 1];
      const double dz = batch.positions[atom_d * 3 + 2];
      const double cdx = dx - cx, cdy = dy - cy, cdz = dz - cz;

      const std::size_t ao_c =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sc]) - sys_ao_begin;
      const std::size_t ao_d =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sd]) - sys_ao_begin;
      const std::int64_t pk_begin = batch.shell_pair_primitive_offsets[ket_pair];
      const std::int64_t pk_end = batch.shell_pair_primitive_offsets[ket_pair + 1];

      double sym = sym_ab;
      if (sc == sd) sym *= 0.5;
      if (bra_pair == ket_pair) sym *= 0.5;

      // Accumulate contracted ERIs over all primitive quartets into register arrays.
      constexpr int kNTotal = kNA * kNB * kNC * kND;
      const double prim_tol = (screening_tolerance > 0.0) ? (screening_tolerance * 1e-6) : 0.0;
      double eri_full[kNTotal];
      double eri_lr[kNTotal];
#pragma unroll
      for (int m = 0; m < kNTotal; ++m) {
        if (need_full) eri_full[m] = 0.0;
        if (need_lr) eri_lr[m] = 0.0;
      }

      for (std::int64_t pb = pb_begin; pb < pb_end; ++pb) {
        const PrimitivePairData bra = batch.shell_primitive_pairs[pb];
        const double p = bra.exponent_sum;
        const double inv_2p = 0.5 / p;
        const double pax = bra.product_center.x - ax;
        const double pay = bra.product_center.y - ay;
        const double paz = bra.product_center.z - az;

        for (std::int64_t pk = pk_begin; pk < pk_end; ++pk) {
          const PrimitivePairData ket = batch.shell_primitive_pairs[pk];
          const double q = ket.exponent_sum;
          const double pq_sum = p + q;
          const double inv_pq = 1.0 / pq_sum;
          const double rho = p * q * inv_pq;
          const double pqx = bra.product_center.x - ket.product_center.x;
          const double pqy = bra.product_center.y - ket.product_center.y;
          const double pqz = bra.product_center.z - ket.product_center.z;
          const double arg = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
          const double prefactor = kTwoPi52 * bra.weighted_coefficient * ket.weighted_coefficient /
                                   (p * q * sqrt(pq_sum));
          if (fabs(prefactor) <= prim_tol) continue;

          const bool lr_eq_full =
              need_lr && direct_rys_tables::direct_rys_lr_equals_full<kRoots>(arg, rho, omega);
          if (is_short && !want_j && !want_full_k && lr_eq_full) continue;

          if constexpr (LA == 0 && LB == 0 && LC == 0 && LD == 0) {
            if (need_full) {
              const double vf = prefactor * eval_boys_f0(arg);
              eri_full[0] += vf;
              if (need_lr && lr_eq_full) eri_lr[0] += vf;
            }
            if (need_lr && !(need_full && lr_eq_full)) {
              const double omega2 = omega * omega;
              const double denom = rho + omega2;
              const double theta = omega2 / denom;
              const double sqrt_theta = omega / sqrt(denom);
              eri_lr[0] += prefactor * sqrt_theta * eval_boys_f0(theta * arg);
            }
          } else {
            const double inv_2q = 0.5 / q;
            const double qcx = ket.product_center.x - cx;
            const double qcy = ket.product_center.y - cy;
            const double qcz = ket.product_center.z - cz;
            auto accum_operator = [&](const double* roots, const double* weights, double* target,
                                      double* mirror_target) {
              double gx[kGSize], gy[kGSize], gz[kGSize];
#pragma unroll
              for (int r = 0; r < kRoots; ++r) {
                const double t = roots[r];
                const double w = prefactor * weights[r];
                const double t_over_sum = t * inv_pq;
                const double t_bra = t_over_sum * q;
                const double t_ket = t_over_sum * p;
                const double b10 = inv_2p * (1.0 - t_bra);
                const double b01 = inv_2q * (1.0 - t_ket);
                const double b00 = 0.5 * t_over_sum;
                fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pax - pqx * t_bra, qcx + pqx * t_ket, b10,
                                                 b01, b00, abx, cdx, gx);
                fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pay - pqy * t_bra, qcy + pqy * t_ket, b10,
                                                 b01, b00, aby, cdy, gy);
                fill_rys_1d_axis<LA, LB, LC, LD>(w, paz - pqz * t_bra, qcz + pqz * t_ket, b10, b01,
                                                 b00, abz, cdz, gz);
                int m = 0;
                for (int ia = 0; ia < kNA; ++ia) {
                  const int xa = kCartLx[LA][ia], ya = kCartLy[LA][ia], za = kCartLz[LA][ia];
                  for (int ib = 0; ib < kNB; ++ib) {
                    const int xb = kCartLx[LB][ib], yb = kCartLy[LB][ib], zb = kCartLz[LB][ib];
                    const int bx_off = xa * kStrideA + xb * kStrideB;
                    const int by_off = ya * kStrideA + yb * kStrideB;
                    const int bz_off = za * kStrideA + zb * kStrideB;
                    for (int ic = 0; ic < kNC; ++ic) {
                      const int xc = kCartLx[LC][ic], yc = kCartLy[LC][ic], zc = kCartLz[LC][ic];
                      const int cx_off = bx_off + xc * kStrideC;
                      const int cy_off = by_off + yc * kStrideC;
                      const int cz_off = bz_off + zc * kStrideC;
                      for (int id = 0; id < kND; ++id, ++m) {
                        const double val = gx[cx_off + kCartLx[LD][id]] *
                                           gy[cy_off + kCartLy[LD][id]] *
                                           gz[cz_off + kCartLz[LD][id]];
                        target[m] += val;
                        if (mirror_target != nullptr) mirror_target[m] += val;
                      }
                    }
                  }
                }
              }
            };

            double roots[kRoots], weights[kRoots];
            if (need_full) {
              direct_rys_tables::direct_rys_roots<kRoots>(arg, roots, weights);
              accum_operator(roots, weights, eri_full, (need_lr && lr_eq_full) ? eri_lr : nullptr);
            }
            if (need_lr && !(need_full && lr_eq_full)) {
              direct_rys_tables::direct_rys_roots_lr<kRoots>(arg, rho, omega, roots, weights);
              accum_operator(roots, weights, eri_lr, nullptr);
            }
          }
        }
      }

      // Apply symmetry, Cartesian norm, and AO Schwarz mask in place.
      int m_s = 0;
      for (int ia = 0; ia < kNA; ++ia) {
        const std::size_t i = ao_a + ia;
        const double na = kCartNorm[LA][ia];
        for (int ib = 0; ib < kNB; ++ib) {
          const std::size_t j = ao_b + ib;
          const double nab = sym * na * kCartNorm[LB][ib];
          const double q_ij = schwarz_bounds[phys_off + matrix_index(i, j, n)];
          for (int ic = 0; ic < kNC; ++ic) {
            const std::size_t k = ao_c + ic;
            const double nabc = nab * kCartNorm[LC][ic];
            for (int id = 0; id < kND; ++id, ++m_s) {
              const std::size_t l = ao_d + id;
              if (screening_tolerance > 0.0 &&
                  q_ij * schwarz_bounds[phys_off + matrix_index(k, l, n)] < screening_tolerance) {
                if (need_full) eri_full[m_s] = 0.0;
                if (need_lr) eri_lr[m_s] = 0.0;
              } else {
                const double scale = nabc * kCartNorm[LD][id];
                const double vf = need_full ? scale * eri_full[m_s] : 0.0;
                if (need_full) eri_full[m_s] = vf;
                if (want_range_k) {
                  const double vlr = scale * eri_lr[m_s];
                  eri_lr[m_s] = is_short ? (vf - vlr) : vlr;
                }
              }
            }
          }
        }
      }

      // Contract J_ab (register) and J_cd (register -> 1 atomic per (k,l)).
      if (want_j) {
        double j_cd_acc[kNC * kND];
#pragma unroll
        for (int idx = 0; idx < kNC * kND; ++idx) j_cd_acc[idx] = 0.0;
        int m = 0;
        for (int ia = 0; ia < kNA; ++ia) {
          const std::size_t i = ao_a + ia;
          for (int ib = 0; ib < kNB; ++ib) {
            const std::size_t j = ao_b + ib;
            const double s_ij = total_density[phys_off + matrix_index(i, j, n)] +
                                total_density[phys_off + matrix_index(j, i, n)];
            double jab_local = 0.0;
            for (int ic = 0; ic < kNC; ++ic) {
              const std::size_t k = ao_c + ic;
              for (int id = 0; id < kND; ++id, ++m) {
                const double v = eri_full[m];
                if (v != 0.0) {
                  const std::size_t l = ao_d + id;
                  const double s_kl = total_density[phys_off + matrix_index(k, l, n)] +
                                      total_density[phys_off + matrix_index(l, k, n)];
                  jab_local += v * s_kl;
                  j_cd_acc[ic * kND + id] += v * s_ij;
                }
              }
            }
            j_ab_acc[ia * kNB + ib] += jab_local;
          }
        }
        for (int ic = 0; ic < kNC; ++ic) {
          const std::size_t k = ao_c + ic;
          for (int id = 0; id < kND; ++id) {
            const double val = j_cd_acc[ic * kND + id];
            if (val != 0.0) {
              const std::size_t l = ao_d + id;
              if (half_scatter_j) {
                atomicAdd(coulomb_out + phys_off + matrix_index(k, l, n), val);
              } else if (k == l) {
                atomicAdd(coulomb_out + phys_off + matrix_index(k, k, n), 2.0 * val);
              } else {
                atomicAdd(coulomb_out + phys_off + matrix_index(k, l, n), val);
                atomicAdd(coulomb_out + phys_off + matrix_index(l, k, n), val);
              }
            }
          }
        }
      }

      // Contract Full K and Range K: buffer in registers for symmetric RHF to
      // avoid 3x-10x redundant global atomicAdds on shared indices.
      if (want_any_k) {
        const bool half_k = (sym_k_flag != nullptr) && (*sym_k_flag == 0U);
        bool sym_rhf = half_k;
        const double* d0 = spin_density + spin_off;
        if (!half_k && !unrestricted && sym_k_flag == nullptr) {
          sym_rhf = true;
          for (int ia = 0; ia < kNA && sym_rhf; ++ia)
            for (int ic = 0; ic < kNC && sym_rhf; ++ic)
              if (d0[matrix_index(ao_a + ia, ao_c + ic, n)] !=
                  d0[matrix_index(ao_c + ic, ao_a + ia, n)])
                sym_rhf = false;
          for (int ia = 0; ia < kNA && sym_rhf; ++ia)
            for (int id = 0; id < kND && sym_rhf; ++id)
              if (d0[matrix_index(ao_a + ia, ao_d + id, n)] !=
                  d0[matrix_index(ao_d + id, ao_a + ia, n)])
                sym_rhf = false;
          for (int ib = 0; ib < kNB && sym_rhf; ++ib)
            for (int ic = 0; ic < kNC && sym_rhf; ++ic)
              if (d0[matrix_index(ao_b + ib, ao_c + ic, n)] !=
                  d0[matrix_index(ao_c + ic, ao_b + ib, n)])
                sym_rhf = false;
          for (int ib = 0; ib < kNB && sym_rhf; ++ib)
            for (int id = 0; id < kND && sym_rhf; ++id)
              if (d0[matrix_index(ao_b + ib, ao_d + id, n)] !=
                  d0[matrix_index(ao_d + id, ao_b + ib, n)])
                sym_rhf = false;
        }
        if (sym_rhf) {
          auto flush_sym_k = [&](double* ko, std::size_t r, std::size_t c, double val) {
            if (val != 0.0) {
              if (half_k) {
                atomicAdd(ko + matrix_index(r, c, n), val);
              } else if (r == c) {
                atomicAdd(ko + matrix_index(r, r, n), 2.0 * val);
              } else {
                atomicAdd(ko + matrix_index(r, c, n), val);
                atomicAdd(ko + matrix_index(c, r, n), val);
              }
            }
          };
          double* kf_out = want_full_k ? (full_k_out + spin_off) : nullptr;
          double* kr_out = want_range_k ? (range_k_out + spin_off) : nullptr;
          // K_ac[ia, ic] += sum_{ib,id} v * D[ib, id]
          for (int ia = 0; ia < kNA; ++ia) {
            const std::size_t i = ao_a + ia;
            for (int ic = 0; ic < kNC; ++ic) {
              const std::size_t k = ao_c + ic;
              double sf = 0.0, sr = 0.0;
              for (int ib = 0; ib < kNB; ++ib) {
                const std::size_t j = ao_b + ib;
                for (int id = 0; id < kND; ++id) {
                  const int m = ((ia * kNB + ib) * kNC + ic) * kND + id;
                  const double d_jl = d0[matrix_index(j, ao_d + id, n)];
                  if (want_full_k) sf += eri_full[m] * d_jl;
                  if (want_range_k) sr += eri_lr[m] * d_jl;
                }
              }
              if (want_full_k) flush_sym_k(kf_out, i, k, sf);
              if (want_range_k) flush_sym_k(kr_out, i, k, sr);
            }
          }
          // K_ad[ia, id] += sum_{ib,ic} v * D[ib, ic]
          for (int ia = 0; ia < kNA; ++ia) {
            const std::size_t i = ao_a + ia;
            for (int id = 0; id < kND; ++id) {
              const std::size_t l = ao_d + id;
              double sf = 0.0, sr = 0.0;
              for (int ib = 0; ib < kNB; ++ib) {
                const std::size_t j = ao_b + ib;
                for (int ic = 0; ic < kNC; ++ic) {
                  const int m = ((ia * kNB + ib) * kNC + ic) * kND + id;
                  const double d_jk = d0[matrix_index(j, ao_c + ic, n)];
                  if (want_full_k) sf += eri_full[m] * d_jk;
                  if (want_range_k) sr += eri_lr[m] * d_jk;
                }
              }
              if (want_full_k) flush_sym_k(kf_out, i, l, sf);
              if (want_range_k) flush_sym_k(kr_out, i, l, sr);
            }
          }
          // K_bc[ib, ic] += sum_{ia,id} v * D[ia, id]
          for (int ib = 0; ib < kNB; ++ib) {
            const std::size_t j = ao_b + ib;
            for (int ic = 0; ic < kNC; ++ic) {
              const std::size_t k = ao_c + ic;
              double sf = 0.0, sr = 0.0;
              for (int ia = 0; ia < kNA; ++ia) {
                const std::size_t i = ao_a + ia;
                for (int id = 0; id < kND; ++id) {
                  const int m = ((ia * kNB + ib) * kNC + ic) * kND + id;
                  const double d_il = d0[matrix_index(i, ao_d + id, n)];
                  if (want_full_k) sf += eri_full[m] * d_il;
                  if (want_range_k) sr += eri_lr[m] * d_il;
                }
              }
              if (want_full_k) flush_sym_k(kf_out, j, k, sf);
              if (want_range_k) flush_sym_k(kr_out, j, k, sr);
            }
          }
          // K_bd[ib, id] += sum_{ia,ic} v * D[ia, ic]
          for (int ib = 0; ib < kNB; ++ib) {
            const std::size_t j = ao_b + ib;
            for (int id = 0; id < kND; ++id) {
              const std::size_t l = ao_d + id;
              double sf = 0.0, sr = 0.0;
              for (int ia = 0; ia < kNA; ++ia) {
                const std::size_t i = ao_a + ia;
                for (int ic = 0; ic < kNC; ++ic) {
                  const int m = ((ia * kNB + ib) * kNC + ic) * kND + id;
                  const double d_ik = d0[matrix_index(i, ao_c + ic, n)];
                  if (want_full_k) sf += eri_full[m] * d_ik;
                  if (want_range_k) sr += eri_lr[m] * d_ik;
                }
              }
              if (want_full_k) flush_sym_k(kf_out, j, l, sf);
              if (want_range_k) flush_sym_k(kr_out, j, l, sr);
            }
          }
        } else {
          int m = 0;
          for (int ia = 0; ia < kNA; ++ia) {
            const std::size_t i = ao_a + ia;
            for (int ib = 0; ib < kNB; ++ib) {
              const std::size_t j = ao_b + ib;
              for (int ic = 0; ic < kNC; ++ic) {
                const std::size_t k = ao_c + ic;
                for (int id = 0; id < kND; ++id, ++m) {
                  const std::size_t l = ao_d + id;
                  if (want_full_k && eri_full[m] != 0.0) {
                    scatter_k_direct(n, mat_size, spin_off, unrestricted, spin_density, full_k_out,
                                     i, j, k, l, eri_full[m]);
                  }
                  if (want_range_k && eri_lr[m] != 0.0) {
                    scatter_k_direct(n, mat_size, spin_off, unrestricted, spin_density, range_k_out,
                                     i, j, k, l, eri_lr[m]);
                  }
                }
              }
            }
          }
        }
      }
    }

    if (want_j) {
      for (int ia = 0; ia < kNA; ++ia) {
        const std::size_t i = ao_a + ia;
        for (int ib = 0; ib < kNB; ++ib) {
          double val = j_ab_acc[ia * kNB + ib];
          for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffffU, val, offset);
          }
          if (lane == 0U && val != 0.0) {
            const std::size_t j = ao_b + ib;
            if (half_scatter_j) {
              atomicAdd(coulomb_out + phys_off + matrix_index(i, j, n), val);
            } else if (i == j) {
              atomicAdd(coulomb_out + phys_off + matrix_index(i, i, n), 2.0 * val);
            } else {
              atomicAdd(coulomb_out + phys_off + matrix_index(i, j, n), val);
              atomicAdd(coulomb_out + phys_off + matrix_index(j, i, n), val);
            }
          }
        }
      }
    }
  }
}

/**
 * Warp-cooperative Rys value kernel for medium shell classes (16 < N_AB * N_CD <= 360).
 *
 * Each warp (32 threads) owns one bra pair (or ket chunk) independently:
 * - Zero __syncthreads() barriers (warp-local __syncwarp() only).
 * - Zero shared-memory FP64 atomicAdds: contracted s_eri_full / s_eri_range
 *   tiles are accumulated by disjoint lanes and contracted via register sums.
 * - Parallel Full (lane 0) and LR (lane 1) Rys root evaluation per primitive.
 * - __launch_bounds__ caps registers at <= 128/thread for 4x SM occupancy on sm_120.
 */
template <int LA, int LB, int LC, int LD, int kWarpsPerBlock>
__global__
__launch_bounds__(kWarpsPerBlock * 32, 16 / kWarpsPerBlock) void direct_rys_value_warp_kernel(
    DeviceBatch batch, const GeneratedShellPairStream* topology_ptr, double screening_tolerance,
    const double* schwarz_bounds, bool unrestricted, const double* total_density,
    const double* spin_density, const std::uint8_t* active, double* coulomb_out, double* full_k_out,
    double* range_k_out, DirectCoulombRange range_op, double omega, bool half_scatter_j,
    const std::uint32_t* sym_k_flag) {
  constexpr int kBraClass = LA * (LA + 1) / 2 + LB;
  constexpr int kKetClass = LC * (LC + 1) / 2 + LD;
  constexpr bool kSameClass = (kBraClass == kKetClass);
  constexpr int kNA = cart_count(LA);
  constexpr int kNB = cart_count(LB);
  constexpr int kNC = cart_count(LC);
  constexpr int kND = cart_count(LD);
  constexpr int kNAB = kNA * kNB;
  constexpr int kNCD = kNC * kND;
  constexpr int kNAC = kNA * kNC;
  constexpr int kNAD = kNA * kND;
  constexpr int kNBC = kNB * kNC;
  constexpr int kNBD = kNB * kND;
  constexpr int kNTotal = kNAB * kNCD;
  constexpr int kRoots = (LA + LB + LC + LD) / 2 + 1;
  constexpr int kGSize = (LA + 1) * (LB + 1) * (LC + 1) * (LD + 1);
  // Keep per-warp G table <= 256*3 doubles (6 KB) so total SMEM stays <= 42 KB.
  constexpr int kRootBatch =
      (kRoots * kGSize <= 256) ? kRoots : ((256 / kGSize >= 1) ? (256 / kGSize) : 1);
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  __shared__ double s_eri_full_all[kWarpsPerBlock][kNTotal];
  __shared__ double s_eri_lr_all[kWarpsPerBlock][kNTotal];
  __shared__ double s_G_all[kWarpsPerBlock][kRootBatch * 3 * kGSize];
  __shared__ double s_Dab_all[kWarpsPerBlock][kNAB];
  __shared__ double s_Dcd_all[kWarpsPerBlock][kNCD];
  __shared__ double s_Qab_all[kWarpsPerBlock][kNAB];
  __shared__ double s_Qcd_all[kWarpsPerBlock][kNCD];
  __shared__ double s_Jab_all[kWarpsPerBlock][kNAB];
  __shared__ double s_roots_full_all[kWarpsPerBlock][kRoots];
  __shared__ double s_weights_full_all[kWarpsPerBlock][kRoots];
  __shared__ double s_roots_lr_all[kWarpsPerBlock][kRoots];
  __shared__ double s_weights_lr_all[kWarpsPerBlock][kRoots];

  const unsigned warp = threadIdx.x >> 5U;
  const unsigned lane = threadIdx.x & 31U;
  double* s_eri_full = s_eri_full_all[warp];
  double* s_eri_lr = s_eri_lr_all[warp];
  double* s_G = s_G_all[warp];
  double* s_Dab = s_Dab_all[warp];
  double* s_Dcd = s_Dcd_all[warp];
  double* s_Qab = s_Qab_all[warp];
  double* s_Qcd = s_Qcd_all[warp];
  double* s_Jab = s_Jab_all[warp];
  double* s_roots_full = s_roots_full_all[warp];
  double* s_weights_full = s_weights_full_all[warp];
  double* s_roots_lr = s_roots_lr_all[warp];
  double* s_weights_lr = s_weights_lr_all[warp];

  const GeneratedShellPairStream& topo = *topology_ptr;
  const std::size_t stride = static_cast<std::size_t>(topo.batch_size) + 1U;
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t mat_size = n * n;
  const auto* density_bounds =
      reinterpret_cast<const ShellPairDensityBounds*>(topo.shell_pair_density_bounds);
  const bool want_j = (coulomb_out != nullptr);
  const bool want_full_k = (full_k_out != nullptr);
  const bool want_range_k = (range_k_out != nullptr);
  const bool want_any_k = want_full_k || want_range_k;
  const bool need_full =
      want_j || want_full_k || (want_range_k && range_op == DirectCoulombRange::Short);
  const bool need_lr = want_range_k && (range_op == DirectCoulombRange::Long ||
                                        range_op == DirectCoulombRange::Short);
  const bool is_short = (range_op == DirectCoulombRange::Short);
  const unsigned spin_count = unrestricted ? 2U : 1U;
  const double prim_tol = (screening_tolerance > 0.0) ? (screening_tolerance * 1e-6) : 0.0;

  std::uint64_t total_bra = 0;
  for (std::int32_t s = 0; s < topo.batch_size; ++s) {
    total_bra += topo.pair_class_offsets[kBraClass * stride + s + 1] -
                 topo.pair_class_offsets[kBraClass * stride + s];
  }
  if (total_bra == 0) return;

  const std::uint32_t warp_id = blockIdx.x * kWarpsPerBlock + warp;
  const std::uint32_t num_warps = gridDim.x * kWarpsPerBlock;
  const std::uint32_t chunks_per_bra =
      (total_bra >= num_warps) ? 1U : ((total_bra * 4U >= num_warps) ? 4U : 16U);
  const std::uint64_t total_claims = total_bra * chunks_per_bra;

  for (std::uint64_t claim = warp_id; claim < total_claims; claim += num_warps) {
    const std::uint32_t bra_global = static_cast<std::uint32_t>(claim / chunks_per_bra);
    const std::uint32_t chunk_id = static_cast<std::uint32_t>(claim % chunks_per_bra);

    std::int32_t system = 0;
    std::uint32_t bra_local = bra_global;
    for (; system < topo.batch_size; ++system) {
      const std::uint32_t cnt = topo.pair_class_offsets[kBraClass * stride + system + 1] -
                                topo.pair_class_offsets[kBraClass * stride + system];
      if (bra_local < cnt) break;
      bra_local -= cnt;
    }
    if (system >= topo.batch_size) return;
    if (active != nullptr && active[system] == 0) continue;

    const std::uint32_t bra_begin = topo.pair_class_offsets[kBraClass * stride + system];
    const std::uint32_t ket_seg_begin = topo.pair_class_offsets[kKetClass * stride + system];
    const std::uint32_t ket_seg_end =
        kSameClass ? (ket_seg_begin + bra_local + 1U)
                   : topo.pair_class_offsets[kKetClass * stride + system + 1];
    const std::uint32_t ket_count = ket_seg_end - ket_seg_begin;
    const std::uint32_t chunk_len = (ket_count + chunks_per_bra - 1U) / chunks_per_bra;
    const std::uint32_t ket_begin = ket_seg_begin + chunk_id * chunk_len;
    const std::uint32_t ket_end = min(ket_seg_end, ket_begin + chunk_len);
    if (ket_begin >= ket_end) continue;

    const std::uint32_t bra_pair = topo.pair_order[bra_begin + bra_local];
    const double q_bra = topo.shell_pair_bounds[bra_pair];
    const double sys_d_max = topo.system_density_bounds[system];
    if (screening_tolerance > 0.0) {
      const double q_ket0 = topo.shell_pair_bounds[topo.pair_order[ket_begin]];
      if (q_bra * q_ket0 < screening_tolerance ||
          q_bra * q_ket0 * sys_d_max < screening_tolerance) {
        continue;
      }
    }

    const std::int32_t raw_a = batch.shell_pair_first[bra_pair];
    const std::int32_t raw_b = batch.shell_pair_second[bra_pair];
    const bool bra_swap = batch.shell_angular[raw_a] < batch.shell_angular[raw_b];
    const std::int32_t sa = bra_swap ? raw_b : raw_a;
    const std::int32_t sb = bra_swap ? raw_a : raw_b;
    const std::int32_t atom_a = batch.shell_atoms[sa];
    const std::int32_t atom_b = batch.shell_atoms[sb];
    const double ax = batch.positions[atom_a * 3 + 0];
    const double ay = batch.positions[atom_a * 3 + 1];
    const double az = batch.positions[atom_a * 3 + 2];
    const double bx = batch.positions[atom_b * 3 + 0];
    const double by = batch.positions[atom_b * 3 + 1];
    const double bz = batch.positions[atom_b * 3 + 2];
    const double abx = bx - ax, aby = by - ay, abz = bz - az;

    const std::size_t sys_ao_begin = static_cast<std::size_t>(system) * n;
    const std::size_t phys_off = static_cast<std::size_t>(system) * mat_size;
    const std::size_t spin_off = static_cast<std::size_t>(system) * spin_count * mat_size;
    const std::size_t ao_a =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sa]) - sys_ao_begin;
    const std::size_t ao_b =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sb]) - sys_ao_begin;
    const std::int64_t pb_begin = batch.shell_pair_primitive_offsets[bra_pair];
    const std::int64_t pb_end = batch.shell_pair_primitive_offsets[bra_pair + 1];
    const double sym_ab = (sa == sb) ? 0.5 : 1.0;

    for (unsigned idx = lane; idx < kNAB; idx += 32U) {
      const std::size_t i = ao_a + idx / kNB;
      const std::size_t j = ao_b + idx % kNB;
      s_Qab[idx] = schwarz_bounds[phys_off + matrix_index(i, j, n)];
      if (want_j) {
        s_Dab[idx] = total_density[phys_off + matrix_index(i, j, n)] +
                     total_density[phys_off + matrix_index(j, i, n)];
        s_Jab[idx] = 0.0;
      }
    }
    __syncwarp();

    for (std::uint32_t ket_pos = ket_begin; ket_pos < ket_end; ++ket_pos) {
      const std::uint32_t ket_pair = topo.pair_order[ket_pos];
      const double q_ket = topo.shell_pair_bounds[ket_pair];
      if (screening_tolerance > 0.0 && (q_bra * q_ket < screening_tolerance ||
                                        q_bra * q_ket * sys_d_max < screening_tolerance)) {
        break;
      }
      if (!rys_shell_quartet_survives(batch, bra_pair, ket_pair, screening_tolerance,
                                      topo.shell_pair_bounds, density_bounds, unrestricted, want_j,
                                      want_any_k)) {
        continue;
      }

      const std::int32_t raw_c = batch.shell_pair_first[ket_pair];
      const std::int32_t raw_d = batch.shell_pair_second[ket_pair];
      const bool ket_swap = batch.shell_angular[raw_c] < batch.shell_angular[raw_d];
      const std::int32_t sc = ket_swap ? raw_d : raw_c;
      const std::int32_t sd = ket_swap ? raw_c : raw_d;
      const std::int32_t atom_c = batch.shell_atoms[sc];
      const std::int32_t atom_d = batch.shell_atoms[sd];
      const double cx = batch.positions[atom_c * 3 + 0];
      const double cy = batch.positions[atom_c * 3 + 1];
      const double cz = batch.positions[atom_c * 3 + 2];
      const double dx = batch.positions[atom_d * 3 + 0];
      const double dy = batch.positions[atom_d * 3 + 1];
      const double dz = batch.positions[atom_d * 3 + 2];
      const double cdx = dx - cx, cdy = dy - cy, cdz = dz - cz;

      const std::size_t ao_c =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sc]) - sys_ao_begin;
      const std::size_t ao_d =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sd]) - sys_ao_begin;
      const std::int64_t pk_begin = batch.shell_pair_primitive_offsets[ket_pair];
      const std::int64_t pk_end = batch.shell_pair_primitive_offsets[ket_pair + 1];

      double sym = sym_ab;
      if (sc == sd) sym *= 0.5;
      if (bra_pair == ket_pair) sym *= 0.5;

      // Zero per-warp contracted ERI buffers and load ket Schwarz/density.
      for (int m = static_cast<int>(lane); m < kNTotal; m += 32) {
        if (need_full) s_eri_full[m] = 0.0;
        if (need_lr) s_eri_lr[m] = 0.0;
      }
      for (unsigned idx = lane; idx < kNCD; idx += 32U) {
        const std::size_t k = ao_c + idx / kND;
        const std::size_t l = ao_d + idx % kND;
        s_Qcd[idx] = schwarz_bounds[phys_off + matrix_index(k, l, n)];
        if (want_j) {
          s_Dcd[idx] = total_density[phys_off + matrix_index(k, l, n)] +
                       total_density[phys_off + matrix_index(l, k, n)];
        }
      }
      __syncwarp();

      // Primitive quartet loop: zero atomicAdds, parallel Full+LR Rys roots.
      for (std::int64_t pb = pb_begin; pb < pb_end; ++pb) {
        const PrimitivePairData bra = batch.shell_primitive_pairs[pb];
        const double p = bra.exponent_sum;
        const double inv_2p = 0.5 / p;
        const double pax = bra.product_center.x - ax;
        const double pay = bra.product_center.y - ay;
        const double paz = bra.product_center.z - az;

        for (std::int64_t pk = pk_begin; pk < pk_end; ++pk) {
          const PrimitivePairData ket = batch.shell_primitive_pairs[pk];
          const double q = ket.exponent_sum;
          const double inv_2q = 0.5 / q;
          const double pq_sum = p + q;
          const double inv_pq = 1.0 / pq_sum;
          const double rho = p * q * inv_pq;
          const double pqx = bra.product_center.x - ket.product_center.x;
          const double pqy = bra.product_center.y - ket.product_center.y;
          const double pqz = bra.product_center.z - ket.product_center.z;
          const double arg = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
          const double prefactor = kTwoPi52 * bra.weighted_coefficient * ket.weighted_coefficient /
                                   (p * q * sqrt(pq_sum));
          if (fabs(prefactor) <= prim_tol) continue;

          const bool lr_eq_full =
              need_lr && direct_rys_tables::direct_rys_lr_equals_full<kRoots>(arg, rho, omega);
          if (is_short && !want_j && !want_full_k && lr_eq_full) continue;

          const bool do_full = need_full;
          const bool do_lr = need_lr && !(need_full && lr_eq_full);
          // Evaluate Full (lane 0) and LR (lane 1) Rys roots simultaneously!
          if (lane == 0U && do_full) {
            direct_rys_tables::direct_rys_roots<kRoots>(arg, s_roots_full, s_weights_full);
          } else if (lane == 1U && do_lr) {
            direct_rys_tables::direct_rys_roots_lr<kRoots>(arg, rho, omega, s_roots_lr,
                                                           s_weights_lr);
          }
          __syncwarp();

          const double qcx = ket.product_center.x - cx;
          const double qcy = ket.product_center.y - cy;
          const double qcz = ket.product_center.z - cz;

          auto accum_warp_op = [&](const double* roots_arr, const double* weights_arr,
                                   double* target, double* mirror_target) {
            for (int r0 = 0; r0 < kRoots; r0 += kRootBatch) {
              const int r_cnt = min(kRootBatch, kRoots - r0);
              if (lane < static_cast<unsigned>(r_cnt * 3)) {
                const int rl = static_cast<int>(lane / 3U);
                const int axis = static_cast<int>(lane % 3U);
                const int r = r0 + rl;
                const double t = roots_arr[r];
                const double t_over_sum = t * inv_pq;
                const double t_bra = t_over_sum * q;
                const double t_ket = t_over_sum * p;
                const double b10 = inv_2p * (1.0 - t_bra);
                const double b01 = inv_2q * (1.0 - t_ket);
                const double b00 = 0.5 * t_over_sum;
                double* dst = s_G + (rl * 3 + axis) * kGSize;
                if (axis == 0) {
                  fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pax - pqx * t_bra, qcx + pqx * t_ket, b10,
                                                   b01, b00, abx, cdx, dst);
                } else if (axis == 1) {
                  fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pay - pqy * t_bra, qcy + pqy * t_ket, b10,
                                                   b01, b00, aby, cdy, dst);
                } else {
                  fill_rys_1d_axis<LA, LB, LC, LD>(prefactor * weights_arr[r], paz - pqz * t_bra,
                                                   qcz + pqz * t_ket, b10, b01, b00, abz, cdz, dst);
                }
              }
              __syncwarp();

              for (int m = static_cast<int>(lane); m < kNTotal; m += 32) {
                const int ab_idx = m / kNCD;
                const int cd_idx = m % kNCD;
                const int ia = ab_idx / kNB, ib = ab_idx % kNB;
                const int ic = cd_idx / kND, id = cd_idx % kND;
                const int gx_off = kCartLx[LA][ia] * kStrideA + kCartLx[LB][ib] * kStrideB +
                                   kCartLx[LC][ic] * kStrideC + kCartLx[LD][id];
                const int gy_off = kCartLy[LA][ia] * kStrideA + kCartLy[LB][ib] * kStrideB +
                                   kCartLy[LC][ic] * kStrideC + kCartLy[LD][id];
                const int gz_off = kCartLz[LA][ia] * kStrideA + kCartLz[LB][ib] * kStrideB +
                                   kCartLz[LC][ic] * kStrideC + kCartLz[LD][id];
                double acc = 0.0;
                for (int rl = 0; rl < r_cnt; ++rl) {
                  const double* gb = s_G + rl * 3 * kGSize;
                  acc += gb[gx_off] * gb[kGSize + gy_off] * gb[2 * kGSize + gz_off];
                }
                target[m] += acc;
                if (mirror_target != nullptr) mirror_target[m] += acc;
              }
              __syncwarp();
            }
          };

          if (do_full) {
            accum_warp_op(s_roots_full, s_weights_full, s_eri_full,
                          (need_lr && lr_eq_full) ? s_eri_lr : nullptr);
          }
          if (do_lr) {
            accum_warp_op(s_roots_lr, s_weights_lr, s_eri_lr, nullptr);
          }
        }
      }

      // Apply AO Schwarz screening, symmetry, norm, and SR=Full-LR in place.
      for (int m = static_cast<int>(lane); m < kNTotal; m += 32) {
        const int ab_idx = m / kNCD;
        const int cd_idx = m % kNCD;
        if (screening_tolerance > 0.0 && s_Qab[ab_idx] * s_Qcd[cd_idx] < screening_tolerance) {
          if (need_full) s_eri_full[m] = 0.0;
          if (need_lr) s_eri_lr[m] = 0.0;
        } else {
          const int ia = ab_idx / kNB, ib = ab_idx % kNB;
          const int ic = cd_idx / kND, id = cd_idx % kND;
          const double scale =
              sym * kCartNorm[LA][ia] * kCartNorm[LB][ib] * kCartNorm[LC][ic] * kCartNorm[LD][id];
          const double vf = need_full ? scale * s_eri_full[m] : 0.0;
          if (need_full) s_eri_full[m] = vf;
          if (want_range_k) {
            const double vlr = scale * s_eri_lr[m];
            s_eri_lr[m] = is_short ? (vf - vlr) : vlr;
          }
        }
      }
      __syncwarp();

      // Contract J_ab and J_cd simultaneously across all 32 lanes (ZERO SMEM atomics!).
      if (want_j) {
        constexpr unsigned kJTotal = kNAB + kNCD;
        for (unsigned idx = lane; idx < kJTotal; idx += 32U) {
          if (idx < kNAB) {
            double sum = 0.0;
            const int base = static_cast<int>(idx) * kNCD;
            for (int cd = 0; cd < kNCD; ++cd) sum += s_eri_full[base + cd] * s_Dcd[cd];
            s_Jab[idx] += sum;
          } else {
            const int cd = static_cast<int>(idx - kNAB);
            double sum = 0.0;
            for (int ab = 0; ab < kNAB; ++ab) sum += s_eri_full[ab * kNCD + cd] * s_Dab[ab];
            if (sum != 0.0) {
              const std::size_t k = ao_c + cd / kND;
              const std::size_t l = ao_d + cd % kND;
              if (half_scatter_j) {
                atomicAdd(coulomb_out + phys_off + matrix_index(k, l, n), sum);
              } else if (k == l) {
                atomicAdd(coulomb_out + phys_off + matrix_index(k, k, n), 2.0 * sum);
              } else {
                atomicAdd(coulomb_out + phys_off + matrix_index(k, l, n), sum);
                atomicAdd(coulomb_out + phys_off + matrix_index(l, k, n), sum);
              }
            }
          }
        }
      }

      // Contract all 4 K tiles simultaneously across 32 lanes (ZERO SMEM atomics!).
      if (want_any_k) {
        const bool half_k = (sym_k_flag != nullptr) && (*sym_k_flag == 0U);
        bool sym_rhf = half_k;
        const double* d0 = spin_density + spin_off;
        if (!half_k && !unrestricted && sym_k_flag == nullptr) {
          int local_sym = 1;
          for (unsigned idx = lane; idx < kNAC; idx += 32U) {
            const std::size_t r = ao_a + idx / kNC, c = ao_c + idx % kNC;
            if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
          }
          for (unsigned idx = lane; idx < kNAD; idx += 32U) {
            const std::size_t r = ao_a + idx / kND, c = ao_d + idx % kND;
            if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
          }
          for (unsigned idx = lane; idx < kNBC; idx += 32U) {
            const std::size_t r = ao_b + idx / kNC, c = ao_c + idx % kNC;
            if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
          }
          for (unsigned idx = lane; idx < kNBD; idx += 32U) {
            const std::size_t r = ao_b + idx / kND, c = ao_d + idx % kND;
            if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
          }
          sym_rhf = (__all_sync(0xffffffffU, local_sym) != 0);
        }
        if (sym_rhf) {
          double* kf_out = want_full_k ? (full_k_out + spin_off) : nullptr;
          double* kr_out = want_range_k ? (range_k_out + spin_off) : nullptr;
          auto flush_k = [&](double* ko, std::size_t r, std::size_t c, double val) {
            if (val != 0.0) {
              if (half_k) {
                atomicAdd(ko + matrix_index(r, c, n), val);
              } else if (r == c) {
                atomicAdd(ko + matrix_index(r, r, n), 2.0 * val);
              } else {
                atomicAdd(ko + matrix_index(r, c, n), val);
                atomicAdd(ko + matrix_index(c, r, n), val);
              }
            }
          };
          constexpr unsigned kOffAD = kNAC;
          constexpr unsigned kOffBC = kNAC + kNAD;
          constexpr unsigned kOffBD = kNAC + kNAD + kNBC;
          constexpr unsigned kKTotal = kNAC + kNAD + kNBC + kNBD;
          for (unsigned idx = lane; idx < kKTotal; idx += 32U) {
            double sf = 0.0, sr = 0.0;
            std::size_t out_r = 0, out_c = 0;
            if (idx < kOffAD) {
              const int ia = static_cast<int>(idx / kNC), ic = static_cast<int>(idx % kNC);
              out_r = ao_a + ia;
              out_c = ao_c + ic;
              for (int ib = 0; ib < kNB; ++ib) {
                const std::size_t j = ao_b + ib;
                const int base = ((ia * kNB + ib) * kNC + ic) * kND;
                for (int id = 0; id < kND; ++id) {
                  const double d_jl = d0[matrix_index(j, ao_d + id, n)];
                  if (want_full_k) sf += s_eri_full[base + id] * d_jl;
                  if (want_range_k) sr += s_eri_lr[base + id] * d_jl;
                }
              }
            } else if (idx < kOffBC) {
              const unsigned u = idx - kOffAD;
              const int ia = static_cast<int>(u / kND), id = static_cast<int>(u % kND);
              out_r = ao_a + ia;
              out_c = ao_d + id;
              for (int ib = 0; ib < kNB; ++ib) {
                const std::size_t j = ao_b + ib;
                const int ab_base = (ia * kNB + ib) * kNCD + id;
                for (int ic = 0; ic < kNC; ++ic) {
                  const double d_jk = d0[matrix_index(j, ao_c + ic, n)];
                  if (want_full_k) sf += s_eri_full[ab_base + ic * kND] * d_jk;
                  if (want_range_k) sr += s_eri_lr[ab_base + ic * kND] * d_jk;
                }
              }
            } else if (idx < kOffBD) {
              const unsigned u = idx - kOffBC;
              const int ib = static_cast<int>(u / kNC), ic = static_cast<int>(u % kNC);
              out_r = ao_b + ib;
              out_c = ao_c + ic;
              for (int ia = 0; ia < kNA; ++ia) {
                const std::size_t i = ao_a + ia;
                const int base = ((ia * kNB + ib) * kNC + ic) * kND;
                for (int id = 0; id < kND; ++id) {
                  const double d_il = d0[matrix_index(i, ao_d + id, n)];
                  if (want_full_k) sf += s_eri_full[base + id] * d_il;
                  if (want_range_k) sr += s_eri_lr[base + id] * d_il;
                }
              }
            } else {
              const unsigned u = idx - kOffBD;
              const int ib = static_cast<int>(u / kND), id = static_cast<int>(u % kND);
              out_r = ao_b + ib;
              out_c = ao_d + id;
              for (int ia = 0; ia < kNA; ++ia) {
                const std::size_t i = ao_a + ia;
                const int ab_base = (ia * kNB + ib) * kNCD + id;
                for (int ic = 0; ic < kNC; ++ic) {
                  const double d_ik = d0[matrix_index(i, ao_c + ic, n)];
                  if (want_full_k) sf += s_eri_full[ab_base + ic * kND] * d_ik;
                  if (want_range_k) sr += s_eri_lr[ab_base + ic * kND] * d_ik;
                }
              }
            }
            if (want_full_k) flush_k(kf_out, out_r, out_c, sf);
            if (want_range_k) flush_k(kr_out, out_r, out_c, sr);
          }
        } else {
          for (int m = static_cast<int>(lane); m < kNTotal; m += 32) {
            const int ab_idx = m / kNCD, cd_idx = m % kNCD;
            const std::size_t i = ao_a + ab_idx / kNB, j = ao_b + ab_idx % kNB;
            const std::size_t k = ao_c + cd_idx / kND, l = ao_d + cd_idx % kND;
            if (want_full_k && s_eri_full[m] != 0.0) {
              scatter_k_direct(n, mat_size, spin_off, unrestricted, spin_density, full_k_out, i, j,
                               k, l, s_eri_full[m]);
            }
            if (want_range_k && s_eri_lr[m] != 0.0) {
              scatter_k_direct(n, mat_size, spin_off, unrestricted, spin_density, range_k_out, i, j,
                               k, l, s_eri_lr[m]);
            }
          }
        }
      }
      __syncwarp();
    }

    // Flush bra-resident J_ab ONCE after the ket sweep.
    if (want_j) {
      for (unsigned idx = lane; idx < kNAB; idx += 32U) {
        const double val = s_Jab[idx];
        if (val != 0.0) {
          const std::size_t i = ao_a + idx / kNB;
          const std::size_t j = ao_b + idx % kNB;
          if (half_scatter_j) {
            atomicAdd(coulomb_out + phys_off + matrix_index(i, j, n), val);
          } else if (i == j) {
            atomicAdd(coulomb_out + phys_off + matrix_index(i, i, n), 2.0 * val);
          } else {
            atomicAdd(coulomb_out + phys_off + matrix_index(i, j, n), val);
            atomicAdd(coulomb_out + phys_off + matrix_index(j, i, n), val);
          }
        }
      }
    }
  }
}

/**
 * CTA-cooperative Rys value kernel for large shell classes (N_AB * N_CD > 360).
 *
 * 128 threads cooperate on one bra pair across its ket sweep:
 * - Zero-contention cyclic CTA scheduling (no global atomicAdd cursor).
 * - Parallel 1D VRR + HRR across (axis, root) into shared memory (52/55 classes
 *   fit all roots in one batch; ff|fd and ff|ff use 2 batches, < 40 KB SMEM).
 * - Latin-square bijection over (ab_idx, cd_idx) eliminates 32-way shared-memory
 *   atomic serialization on s_Jab/s_Jcd and spreads K tile updates.
 */
template <int LA, int LB, int LC, int LD>
__global__ __launch_bounds__(kRysValueThreads, 3) void direct_rys_value_cta_kernel(
    DeviceBatch batch, const GeneratedShellPairStream* topology_ptr, double screening_tolerance,
    const double* schwarz_bounds, bool unrestricted, const double* total_density,
    const double* spin_density, const std::uint8_t* active, double* coulomb_out, double* full_k_out,
    double* range_k_out, DirectCoulombRange range_op, double omega, bool half_scatter_j,
    const std::uint32_t* sym_k_flag, bool geometry_only) {
  constexpr int kBraClass = LA * (LA + 1) / 2 + LB;
  constexpr int kKetClass = LC * (LC + 1) / 2 + LD;
  constexpr bool kSameClass = (kBraClass == kKetClass);
  constexpr int kNA = cart_count(LA);
  constexpr int kNB = cart_count(LB);
  constexpr int kNC = cart_count(LC);
  constexpr int kND = cart_count(LD);
  constexpr int kNAB = kNA * kNB;
  constexpr int kNCD = kNC * kND;
  constexpr int kNAC = kNA * kNC;
  constexpr int kNAD = kNA * kND;
  constexpr int kNBC = kNB * kNC;
  constexpr int kNBD = kNB * kND;
  constexpr int kNTotal = kNAB * kNCD;
  constexpr int kRoots = (LA + LB + LC + LD) / 2 + 1;
  constexpr int kGSize = (LA + 1) * (LB + 1) * (LC + 1) * (LD + 1);
  // Keep G table <= 24 KB (total static SMEM < 40 KB even for ff|ff).
  // 52/55 classes execute all roots in a single batch; ff|fd and ff|ff use 2.
  constexpr int kRootBatch = (kRoots * kGSize <= 1024) ? kRoots : ((4 * kGSize <= 1024) ? 4 : 3);
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  __shared__ double s_G[kRootBatch * 3 * kGSize];
  __shared__ double s_Dab[kNAB];
  __shared__ double s_Dcd[kNCD];
  __shared__ double s_Qab[kNAB];
  __shared__ double s_Qcd[kNCD];
  __shared__ double s_Jab[kNAB];
  __shared__ double s_Jcd[kNCD];
  // Exchange density & output tiles for active spin (spin loop handles UHF with 1x SMEM!).
  __shared__ double s_Dac[kNAC];
  __shared__ double s_Dad[kNAD];
  __shared__ double s_Dbc[kNBC];
  __shared__ double s_Dbd[kNBD];
  __shared__ double s_Kac[kNAC];
  __shared__ double s_Kad[kNAD];
  __shared__ double s_Kbc[kNBC];
  __shared__ double s_Kbd[kNBD];
  __shared__ double s_Kac_r[kNAC];
  __shared__ double s_Kad_r[kNAD];
  __shared__ double s_Kbc_r[kNBC];
  __shared__ double s_Kbd_r[kNBD];

  __shared__ double s_roots_full[kRoots];
  __shared__ double s_weights_full[kRoots];
  __shared__ double s_roots_lr[kRoots];
  __shared__ double s_weights_lr[kRoots];
  __shared__ int s_state;        // 0 = skip, 1 = consume, 2 = break
  __shared__ int s_sym_d;        // 1 if exchange density block is symmetric, 0 otherwise
  __shared__ double s_prim[12];  // p, q, inv_pq, inv_2p, inv_2q, prefactor, pax..paz, qcx..qcz
  __shared__ double s_pq[3];
  __shared__ int s_lr_eq_full;

  const unsigned tid = threadIdx.x;
  const GeneratedShellPairStream& topo = *topology_ptr;
  const std::size_t stride = static_cast<std::size_t>(topo.batch_size) + 1U;
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t mat_size = n * n;
  const auto* density_bounds =
      reinterpret_cast<const ShellPairDensityBounds*>(topo.shell_pair_density_bounds);
  const bool want_j = (coulomb_out != nullptr);
  const bool want_full_k = (full_k_out != nullptr);
  const bool want_range_k = (range_k_out != nullptr);
  const bool want_any_k = want_full_k || want_range_k;
  const bool need_full =
      want_j || want_full_k || (want_range_k && range_op == DirectCoulombRange::Short);
  const bool need_lr = want_range_k && (range_op == DirectCoulombRange::Long ||
                                        range_op == DirectCoulombRange::Short);
  const bool is_short = (range_op == DirectCoulombRange::Short);
  const unsigned spin_count = unrestricted ? 2U : 1U;

  std::uint64_t total_bra = 0;
  for (std::int32_t s = 0; s < topo.batch_size; ++s) {
    total_bra += topo.pair_class_offsets[kBraClass * stride + s + 1] -
                 topo.pair_class_offsets[kBraClass * stride + s];
  }
  if (total_bra == 0) return;

  // Adaptive ket chunking with zero-contention cyclic CTA striding:
  // descending Schwarz order balances heavy/light bra pairs automatically.
  const std::uint32_t chunks_per_bra =
      (total_bra >= gridDim.x) ? 1U : ((total_bra * 4U >= gridDim.x) ? 4U : 16U);
  const std::uint64_t total_claims = total_bra * chunks_per_bra;

  for (std::uint64_t claim = blockIdx.x; claim < total_claims; claim += gridDim.x) {
    __syncthreads();
    const std::uint32_t bra_global = static_cast<std::uint32_t>(claim / chunks_per_bra);
    const std::uint32_t chunk_id = static_cast<std::uint32_t>(claim % chunks_per_bra);

    std::int32_t system = 0;
    std::uint32_t bra_local = bra_global;
    for (; system < topo.batch_size; ++system) {
      const std::uint32_t cnt = topo.pair_class_offsets[kBraClass * stride + system + 1] -
                                topo.pair_class_offsets[kBraClass * stride + system];
      if (bra_local < cnt) break;
      bra_local -= cnt;
    }
    if (system >= topo.batch_size) return;
    if (active != nullptr && active[system] == 0) continue;

    const std::uint32_t bra_begin = topo.pair_class_offsets[kBraClass * stride + system];
    const std::uint32_t ket_seg_begin = topo.pair_class_offsets[kKetClass * stride + system];
    const std::uint32_t ket_seg_end =
        kSameClass ? (ket_seg_begin + bra_local + 1U)
                   : topo.pair_class_offsets[kKetClass * stride + system + 1];
    const std::uint32_t ket_count = ket_seg_end - ket_seg_begin;
    const std::uint32_t chunk_len = (ket_count + chunks_per_bra - 1U) / chunks_per_bra;
    const std::uint32_t ket_begin = ket_seg_begin + chunk_id * chunk_len;
    const std::uint32_t ket_end = min(ket_seg_end, ket_begin + chunk_len);
    if (ket_begin >= ket_end) continue;

    const std::uint32_t bra_pair = topo.pair_order[bra_begin + bra_local];
    const double q_bra = topo.shell_pair_bounds[bra_pair];
    const double sys_d_max = geometry_only ? 1.0 : topo.system_density_bounds[system];
    if (screening_tolerance > 0.0) {
      const double q_ket0 = topo.shell_pair_bounds[topo.pair_order[ket_begin]];
      if (q_bra * q_ket0 < screening_tolerance) continue;
      if (q_bra * q_ket0 * sys_d_max < screening_tolerance) continue;
    }

    const std::int32_t raw_a = batch.shell_pair_first[bra_pair];
    const std::int32_t raw_b = batch.shell_pair_second[bra_pair];
    const bool bra_swap = batch.shell_angular[raw_a] < batch.shell_angular[raw_b];
    const std::int32_t sa = bra_swap ? raw_b : raw_a;
    const std::int32_t sb = bra_swap ? raw_a : raw_b;
    const std::int32_t atom_a = batch.shell_atoms[sa];
    const std::int32_t atom_b = batch.shell_atoms[sb];
    const double ax = batch.positions[atom_a * 3 + 0];
    const double ay = batch.positions[atom_a * 3 + 1];
    const double az = batch.positions[atom_a * 3 + 2];
    const double bx = batch.positions[atom_b * 3 + 0];
    const double by = batch.positions[atom_b * 3 + 1];
    const double bz = batch.positions[atom_b * 3 + 2];
    const double abx = bx - ax, aby = by - ay, abz = bz - az;

    const std::size_t sys_ao_begin = static_cast<std::size_t>(system) * n;
    const std::size_t phys_off = static_cast<std::size_t>(system) * mat_size;
    const std::size_t spin_off = static_cast<std::size_t>(system) * spin_count * mat_size;
    const std::size_t ao_a =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sa]) - sys_ao_begin;
    const std::size_t ao_b =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sb]) - sys_ao_begin;
    const std::int64_t pb_begin = batch.shell_pair_primitive_offsets[bra_pair];
    const std::int64_t pb_end = batch.shell_pair_primitive_offsets[bra_pair + 1];
    const double sym_ab = (sa == sb) ? 0.5 : 1.0;

    // Load bra Schwarz bounds, bra total density (pre-normalized), and zero s_Jab ONCE.
    for (unsigned idx = tid; idx < kNAB; idx += kRysValueThreads) {
      const int ia = idx / kNB;
      const int ib = idx % kNB;
      const std::size_t i = ao_a + ia;
      const std::size_t j = ao_b + ib;
      s_Qab[idx] = schwarz_bounds[phys_off + matrix_index(i, j, n)];
      if (want_j) {
        const double norm_ab = kCartNorm[LA][ia] * kCartNorm[LB][ib];
        s_Dab[idx] = norm_ab * (total_density[phys_off + matrix_index(i, j, n)] +
                                total_density[phys_off + matrix_index(j, i, n)]);
        s_Jab[idx] = 0.0;
      }
    }
    __syncthreads();

    for (std::uint32_t ket_pos = ket_begin; ket_pos < ket_end; ++ket_pos) {
      const std::uint32_t ket_pair = topo.pair_order[ket_pos];
      if (tid == 0U) {
        const double q_ket = topo.shell_pair_bounds[ket_pair];
        if (screening_tolerance > 0.0 && (q_bra * q_ket < screening_tolerance ||
                                          q_bra * q_ket * sys_d_max < screening_tolerance)) {
          s_state = 2;
        } else if (rys_shell_quartet_survives(batch, bra_pair, ket_pair, screening_tolerance,
                                              topo.shell_pair_bounds, density_bounds, unrestricted,
                                              want_j, want_any_k, geometry_only)) {
          s_state = 1;
        } else {
          s_state = 0;
        }
      }
      __syncthreads();
      const int state = s_state;
      __syncthreads();
      if (state == 2) break;
      if (state == 0) continue;

      const std::int32_t raw_c = batch.shell_pair_first[ket_pair];
      const std::int32_t raw_d = batch.shell_pair_second[ket_pair];
      const bool ket_swap = batch.shell_angular[raw_c] < batch.shell_angular[raw_d];
      const std::int32_t sc = ket_swap ? raw_d : raw_c;
      const std::int32_t sd = ket_swap ? raw_c : raw_d;
      const std::int32_t atom_c = batch.shell_atoms[sc];
      const std::int32_t atom_d = batch.shell_atoms[sd];
      const double cx = batch.positions[atom_c * 3 + 0];
      const double cy = batch.positions[atom_c * 3 + 1];
      const double cz = batch.positions[atom_c * 3 + 2];
      const double dx = batch.positions[atom_d * 3 + 0];
      const double dy = batch.positions[atom_d * 3 + 1];
      const double dz = batch.positions[atom_d * 3 + 2];
      const double cdx = dx - cx, cdy = dy - cy, cdz = dz - cz;

      const std::size_t ao_c =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sc]) - sys_ao_begin;
      const std::size_t ao_d =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sd]) - sys_ao_begin;
      const std::int64_t pk_begin = batch.shell_pair_primitive_offsets[ket_pair];
      const std::int64_t pk_end = batch.shell_pair_primitive_offsets[ket_pair + 1];

      double sym = sym_ab;
      if (sc == sd) sym *= 0.5;
      if (bra_pair == ket_pair) sym *= 0.5;

      // Load ket Schwarz bounds & ket total density (pre-normalized), zero s_Jcd.
      for (unsigned idx = tid; idx < kNCD; idx += kRysValueThreads) {
        const int ic = idx / kND;
        const int id = idx % kND;
        const std::size_t k = ao_c + ic;
        const std::size_t l = ao_d + id;
        s_Qcd[idx] = schwarz_bounds[phys_off + matrix_index(k, l, n)];
        if (want_j) {
          const double norm_cd = kCartNorm[LC][ic] * kCartNorm[LD][id];
          s_Dcd[idx] = norm_cd * (total_density[phys_off + matrix_index(k, l, n)] +
                                  total_density[phys_off + matrix_index(l, k, n)]);
          s_Jcd[idx] = 0.0;
        }
      }

      // Check symmetry & load exchange density tiles for spin 0 (for UHF, spin 1
      // uses global loads or a second tiny spin pass if unrestricted; since spin 0
      // is 100% of RHF, keep spin 0 fully cached in SMEM!).
      if (want_any_k) {
        if (tid == 0U) s_sym_d = unrestricted ? 0 : 1;
        __syncthreads();
        if (!unrestricted) {
          const double* d0 = spin_density + spin_off;
          int local_sym = 1;
          for (unsigned idx = tid; idx < kNAC; idx += kRysValueThreads) {
            const int ia = idx / kNC, ic = idx % kNC;
            const double v1 = d0[matrix_index(ao_a + ia, ao_c + ic, n)];
            const double v2 = d0[matrix_index(ao_c + ic, ao_a + ia, n)];
            if (v1 != v2) local_sym = 0;
            s_Dac[idx] = v1 * kCartNorm[LA][ia] * kCartNorm[LC][ic];
            if (want_full_k) s_Kac[idx] = 0.0;
            if (want_range_k) s_Kac_r[idx] = 0.0;
          }
          for (unsigned idx = tid; idx < kNAD; idx += kRysValueThreads) {
            const int ia = idx / kND, id = idx % kND;
            const double v1 = d0[matrix_index(ao_a + ia, ao_d + id, n)];
            const double v2 = d0[matrix_index(ao_d + id, ao_a + ia, n)];
            if (v1 != v2) local_sym = 0;
            s_Dad[idx] = v1 * kCartNorm[LA][ia] * kCartNorm[LD][id];
            if (want_full_k) s_Kad[idx] = 0.0;
            if (want_range_k) s_Kad_r[idx] = 0.0;
          }
          for (unsigned idx = tid; idx < kNBC; idx += kRysValueThreads) {
            const int ib = idx / kNC, ic = idx % kNC;
            const double v1 = d0[matrix_index(ao_b + ib, ao_c + ic, n)];
            const double v2 = d0[matrix_index(ao_c + ic, ao_b + ib, n)];
            if (v1 != v2) local_sym = 0;
            s_Dbc[idx] = v1 * kCartNorm[LB][ib] * kCartNorm[LC][ic];
            if (want_full_k) s_Kbc[idx] = 0.0;
            if (want_range_k) s_Kbc_r[idx] = 0.0;
          }
          for (unsigned idx = tid; idx < kNBD; idx += kRysValueThreads) {
            const int ib = idx / kND, id = idx % kND;
            const double v1 = d0[matrix_index(ao_b + ib, ao_d + id, n)];
            const double v2 = d0[matrix_index(ao_d + id, ao_b + ib, n)];
            if (v1 != v2) local_sym = 0;
            s_Dbd[idx] = v1 * kCartNorm[LB][ib] * kCartNorm[LD][id];
            if (want_full_k) s_Kbd[idx] = 0.0;
            if (want_range_k) s_Kbd_r[idx] = 0.0;
          }
          if (!local_sym) atomicAnd(&s_sym_d, 0);
        }
      }
      __syncthreads();
      const bool sym_k_smem = want_any_k && (s_sym_d != 0);

      // Primitive quartet loop
      const double prim_tol =
          !geometry_only && screening_tolerance > 0.0 ? screening_tolerance * 1e-6 : 0.0;
      for (std::int64_t pb = pb_begin; pb < pb_end; ++pb) {
        for (std::int64_t pk = pk_begin; pk < pk_end; ++pk) {
          if (tid < 2U) {
            const PrimitivePairData bra = batch.shell_primitive_pairs[pb];
            const PrimitivePairData ket = batch.shell_primitive_pairs[pk];
            const double p = bra.exponent_sum;
            const double q = ket.exponent_sum;
            const double pq_sum = p + q;
            const double inv_pq = 1.0 / pq_sum;
            const double rho = p * q * inv_pq;
            const double pqx = bra.product_center.x - ket.product_center.x;
            const double pqy = bra.product_center.y - ket.product_center.y;
            const double pqz = bra.product_center.z - ket.product_center.z;
            const double arg = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
            const double prefactor = kTwoPi52 * bra.weighted_coefficient *
                                     ket.weighted_coefficient / (p * q * sqrt(pq_sum));
            const bool lr_eq =
                !geometry_only && need_lr &&
                direct_rys_tables::direct_rys_lr_equals_full<kRoots>(arg, rho, omega);
            if (tid == 0U) {
              s_prim[0] = p;
              s_prim[1] = q;
              s_prim[2] = inv_pq;
              s_prim[3] = 0.5 / p;
              s_prim[4] = 0.5 / q;
              s_prim[5] = prefactor;
              s_prim[6] = bra.product_center.x - ax;
              s_prim[7] = bra.product_center.y - ay;
              s_prim[8] = bra.product_center.z - az;
              s_prim[9] = ket.product_center.x - cx;
              s_prim[10] = ket.product_center.y - cy;
              s_prim[11] = ket.product_center.z - cz;
              s_pq[0] = pqx;
              s_pq[1] = pqy;
              s_pq[2] = pqz;
              s_lr_eq_full = lr_eq ? 1 : 0;
              if (fabs(prefactor) > prim_tol && need_full &&
                  !(is_short && !want_j && !want_full_k && lr_eq)) {
                direct_rys_tables::direct_rys_roots<kRoots>(arg, s_roots_full, s_weights_full);
              }
            } else if (fabs(prefactor) > prim_tol && need_lr && !(need_full && lr_eq)) {
              direct_rys_tables::direct_rys_roots_lr<kRoots>(arg, rho, omega, s_roots_lr,
                                                             s_weights_lr);
            }
          }
          __syncthreads();
          const double prefactor = s_prim[5];
          const bool lr_eq_full = (s_lr_eq_full != 0);
          __syncthreads();
          if (fabs(prefactor) <= prim_tol) continue;
          if (is_short && !want_j && !want_full_k && lr_eq_full) continue;

          const double p = s_prim[0], q = s_prim[1], inv_pq = s_prim[2];
          const double inv_2p = s_prim[3], inv_2q = s_prim[4];
          const double pax = s_prim[6], pay = s_prim[7], paz = s_prim[8];
          const double qcx = s_prim[9], qcy = s_prim[10], qcz = s_prim[11];
          const double pqx = s_pq[0], pqy = s_pq[1], pqz = s_pq[2];

          // Helper lambda to run one operator (Full or LR) in root batches.
          // Pass flags determine which output tiles receive the batch contribution.
          auto run_operator_batches = [&](const double* roots_arr, const double* weights_arr,
                                          bool to_j, bool to_full_k, double range_sign) {
            for (int r0 = 0; r0 < kRoots; r0 += kRootBatch) {
              const int r_cnt = min(kRootBatch, kRoots - r0);
              // Parallel VRR+HRR across (root_local, axis): up to 3*kRootBatch threads.
              if (tid < static_cast<unsigned>(r_cnt * 3)) {
                const int rl = static_cast<int>(tid / 3U);
                const int axis = static_cast<int>(tid % 3U);
                const int r = r0 + rl;
                const double t = roots_arr[r];
                const double t_over_sum = t * inv_pq;
                const double t_bra = t_over_sum * q;
                const double t_ket = t_over_sum * p;
                const double b10 = inv_2p * (1.0 - t_bra);
                const double b01 = inv_2q * (1.0 - t_ket);
                const double b00 = 0.5 * t_over_sum;
                double* dst = s_G + (rl * 3 + axis) * kGSize;
                if (axis == 0) {
                  fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pax - pqx * t_bra, qcx + pqx * t_ket, b10,
                                                   b01, b00, abx, cdx, dst);
                } else if (axis == 1) {
                  fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pay - pqy * t_bra, qcy + pqy * t_ket, b10,
                                                   b01, b00, aby, cdy, dst);
                } else {
                  fill_rys_1d_axis<LA, LB, LC, LD>(prefactor * weights_arr[r], paz - pqz * t_bra,
                                                   qcz + pqz * t_ket, b10, b01, b00, abz, cdz, dst);
                }
              }
              __syncthreads();

              // All 128 threads sweep all kNTotal Cartesian components via a
              // Latin-square bijection so consecutive warp lanes hit distinct
              // ab_idx and cd_idx entries (eliminating SMEM atomic collisions).
              for (int idx = static_cast<int>(tid); idx < kNTotal; idx += kRysValueThreads) {
                const int ab_idx = idx % kNAB;
                const int cd_idx = (idx / kNAB + ab_idx) % kNCD;
                if (screening_tolerance > 0.0 &&
                    s_Qab[ab_idx] * s_Qcd[cd_idx] < screening_tolerance) {
                  continue;
                }
                const int ia = ab_idx / kNB;
                const int ib = ab_idx % kNB;
                const int ic = cd_idx / kND;
                const int id = cd_idx % kND;
                const int gx_off = kCartLx[LA][ia] * kStrideA + kCartLx[LB][ib] * kStrideB +
                                   kCartLx[LC][ic] * kStrideC + kCartLx[LD][id];
                const int gy_off = kCartLy[LA][ia] * kStrideA + kCartLy[LB][ib] * kStrideB +
                                   kCartLy[LC][ic] * kStrideC + kCartLy[LD][id];
                const int gz_off = kCartLz[LA][ia] * kStrideA + kCartLz[LB][ib] * kStrideB +
                                   kCartLz[LC][ic] * kStrideC + kCartLz[LD][id];
                double eri_batch = 0.0;
                for (int rl = 0; rl < r_cnt; ++rl) {
                  const double* gbase = s_G + rl * 3 * kGSize;
                  eri_batch += gbase[gx_off] * gbase[kGSize + gy_off] * gbase[2 * kGSize + gz_off];
                }
                const double v_raw = sym * eri_batch;
                if (v_raw == 0.0) continue;

                // Coulomb: s_Dcd/s_Dab already carry norm_cd/norm_ab; apply other pair's norm on
                // flush!
                if (to_j) {
                  const double nab = kCartNorm[LA][ia] * kCartNorm[LB][ib];
                  const double ncd = kCartNorm[LC][ic] * kCartNorm[LD][id];
                  atomicAdd(&s_Jab[ab_idx], (v_raw * nab) * s_Dcd[cd_idx]);
                  atomicAdd(&s_Jcd[cd_idx], (v_raw * ncd) * s_Dab[ab_idx]);
                }
                if (to_full_k || range_sign != 0.0) {
                  if (sym_k_smem) {
                    const int ac_idx = ia * kNC + ic;
                    const int ad_idx = ia * kND + id;
                    const int bc_idx = ib * kNC + ic;
                    const int bd_idx = ib * kND + id;
                    // s_Dbd carries norm_b*norm_d, so multiply v_raw by norm_a*norm_c!
                    const double nac = kCartNorm[LA][ia] * kCartNorm[LC][ic];
                    const double nad = kCartNorm[LA][ia] * kCartNorm[LD][id];
                    const double nbc = kCartNorm[LB][ib] * kCartNorm[LC][ic];
                    const double nbd = kCartNorm[LB][ib] * kCartNorm[LD][id];
                    const double kac_c = (v_raw * nac) * s_Dbd[bd_idx];
                    const double kad_c = (v_raw * nad) * s_Dbc[bc_idx];
                    const double kbc_c = (v_raw * nbc) * s_Dad[ad_idx];
                    const double kbd_c = (v_raw * nbd) * s_Dac[ac_idx];
                    if (to_full_k) {
                      atomicAdd(&s_Kac[ac_idx], kac_c);
                      atomicAdd(&s_Kad[ad_idx], kad_c);
                      atomicAdd(&s_Kbc[bc_idx], kbc_c);
                      atomicAdd(&s_Kbd[bd_idx], kbd_c);
                    }
                    if (range_sign != 0.0) {
                      atomicAdd(&s_Kac_r[ac_idx], range_sign * kac_c);
                      atomicAdd(&s_Kad_r[ad_idx], range_sign * kad_c);
                      atomicAdd(&s_Kbc_r[bc_idx], range_sign * kbc_c);
                      atomicAdd(&s_Kbd_r[bd_idx], range_sign * kbd_c);
                    }
                  } else {
                    const double norm4 = kCartNorm[LA][ia] * kCartNorm[LB][ib] * kCartNorm[LC][ic] *
                                         kCartNorm[LD][id];
                    const double v = v_raw * norm4;
                    const std::size_t i = ao_a + ia, j = ao_b + ib, k = ao_c + ic, l = ao_d + id;
                    if (to_full_k) {
                      scatter_k_direct(n, mat_size, spin_off, unrestricted, spin_density,
                                       full_k_out, i, j, k, l, v);
                    }
                    if (range_sign != 0.0) {
                      scatter_k_direct(n, mat_size, spin_off, unrestricted, spin_density,
                                       range_k_out, i, j, k, l, range_sign * v);
                    }
                  }
                }
              }
              __syncthreads();
            }
          };

          if (need_full) {
            // For LongRange with lr_eq_full, Full == LR so mirror directly to range_k (+1.0)!
            // For ShortRange (when !lr_eq_full), SR = Full - LR so add +1.0 from Full, then -1.0
            // from LR!
            double full_to_range = 0.0;
            if (want_range_k) {
              if (!is_short && lr_eq_full)
                full_to_range = 1.0;
              else if (is_short && !lr_eq_full)
                full_to_range = 1.0;
            }
            run_operator_batches(s_roots_full, s_weights_full, want_j, want_full_k, full_to_range);
          }
          if (need_lr && !(need_full && lr_eq_full)) {
            const double lr_sign = is_short ? -1.0 : 1.0;
            run_operator_batches(s_roots_lr, s_weights_lr, false, false, lr_sign);
          }
        }
      }

      // Flush ket-local J_cd and symmetric K tiles to global memory cooperatively.
      const bool half_k = (sym_k_flag != nullptr) && (*sym_k_flag == 0U);
      if (want_j) {
        for (unsigned idx = tid; idx < kNCD; idx += kRysValueThreads) {
          const double val = s_Jcd[idx];
          if (val != 0.0) {
            const std::size_t k = ao_c + idx / kND;
            const std::size_t l = ao_d + idx % kND;
            if (half_scatter_j) {
              atomicAdd(coulomb_out + phys_off + matrix_index(k, l, n), val);
            } else {
              atomicAdd(coulomb_out + phys_off + matrix_index(k, l, n), val);
              atomicAdd(coulomb_out + phys_off + matrix_index(l, k, n), val);
            }
          }
        }
      }
      if (sym_k_smem) {
        auto flush_tile = [&](double* dst_base, const double* tile, int rows, int cols,
                              std::size_t r0, std::size_t c0) {
          const unsigned count = static_cast<unsigned>(rows * cols);
          for (unsigned idx = tid; idx < count; idx += kRysValueThreads) {
            const double val = tile[idx];
            if (val != 0.0) {
              const std::size_t r = r0 + idx / cols;
              const std::size_t c = c0 + idx % cols;
              if (half_k) {
                atomicAdd(dst_base + matrix_index(r, c, n), val);
              } else {
                atomicAdd(dst_base + matrix_index(r, c, n), val);
                atomicAdd(dst_base + matrix_index(c, r, n), val);
              }
            }
          }
        };
        if (want_full_k) {
          double* ko = full_k_out + spin_off;
          flush_tile(ko, s_Kac, kNA, kNC, ao_a, ao_c);
          flush_tile(ko, s_Kad, kNA, kND, ao_a, ao_d);
          flush_tile(ko, s_Kbc, kNB, kNC, ao_b, ao_c);
          flush_tile(ko, s_Kbd, kNB, kND, ao_b, ao_d);
        }
        if (want_range_k) {
          double* ko = range_k_out + spin_off;
          flush_tile(ko, s_Kac_r, kNA, kNC, ao_a, ao_c);
          flush_tile(ko, s_Kad_r, kNA, kND, ao_a, ao_d);
          flush_tile(ko, s_Kbc_r, kNB, kNC, ao_b, ao_c);
          flush_tile(ko, s_Kbd_r, kNB, kND, ao_b, ao_d);
        }
      }
      __syncthreads();
    }

    // Flush bra-resident J_ab ONCE after the entire ket sweep.
    if (want_j) {
      for (unsigned idx = tid; idx < kNAB; idx += kRysValueThreads) {
        const double val = s_Jab[idx];
        if (val != 0.0) {
          const std::size_t i = ao_a + idx / kNB;
          const std::size_t j = ao_b + idx % kNB;
          if (half_scatter_j) {
            atomicAdd(coulomb_out + phys_off + matrix_index(i, j, n), val);
          } else {
            atomicAdd(coulomb_out + phys_off + matrix_index(i, j, n), val);
            atomicAdd(coulomb_out + phys_off + matrix_index(j, i, n), val);
          }
        }
      }
    }
  }
}

/**
 * 8-thread subwarp-cooperative fused Rys value kernel (16 < kNTotal <= 81).
 *
 * Runs 4 independent quartets per 32-thread warp (8 subwarps = 64 threads/block):
 * - Single-pass Full J + Full K + Range K with parallel Full (slane 0) and LR (slane 1)
 *   Rys roots and 8-lane VRR+HRR across all kRoots * 3 axes.
 * - Subwarp-local __syncwarp(sw_mask) / __all_sync(sw_mask, ...) and zero SMEM atomics.
 */
template <int LA, int LB, int LC, int LD, int kSubwarpsPerBlock>
__global__ __launch_bounds__(kSubwarpsPerBlock * 8, 8) void direct_rys_value_subwarp_kernel(
    DeviceBatch batch, const GeneratedShellPairStream* topology_ptr, double screening_tolerance,
    const double* schwarz_bounds, bool unrestricted, const double* total_density,
    const double* spin_density, const std::uint8_t* active, double* coulomb_out, double* full_k_out,
    double* range_k_out, DirectCoulombRange range_op, double omega, bool half_scatter_j,
    const std::uint32_t* sym_k_flag) {
  constexpr int kBraClass = LA * (LA + 1) / 2 + LB;
  constexpr int kKetClass = LC * (LC + 1) / 2 + LD;
  constexpr bool kSameClass = (kBraClass == kKetClass);
  constexpr int kNA = cart_count(LA);
  constexpr int kNB = cart_count(LB);
  constexpr int kNC = cart_count(LC);
  constexpr int kND = cart_count(LD);
  constexpr int kNAB = kNA * kNB;
  constexpr int kNCD = kNC * kND;
  constexpr int kNAC = kNA * kNC;
  constexpr int kNAD = kNA * kND;
  constexpr int kNBC = kNB * kNC;
  constexpr int kNBD = kNB * kND;
  constexpr int kNTotal = kNAB * kNCD;
  constexpr int kRoots = (LA + LB + LC + LD) / 2 + 1;
  constexpr int kGSize = (LA + 1) * (LB + 1) * (LC + 1) * (LD + 1);
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  __shared__ double s_eri_full_all[kSubwarpsPerBlock][kNTotal];
  __shared__ double s_eri_lr_all[kSubwarpsPerBlock][kNTotal];
  __shared__ double s_G_all[kSubwarpsPerBlock][kRoots * 3 * kGSize];
  __shared__ double s_Dab_all[kSubwarpsPerBlock][kNAB];
  __shared__ double s_Dcd_all[kSubwarpsPerBlock][kNCD];
  __shared__ double s_Qab_all[kSubwarpsPerBlock][kNAB];
  __shared__ double s_Qcd_all[kSubwarpsPerBlock][kNCD];
  __shared__ double s_Jab_all[kSubwarpsPerBlock][kNAB];
  __shared__ double s_roots_full_all[kSubwarpsPerBlock][kRoots];
  __shared__ double s_weights_full_all[kSubwarpsPerBlock][kRoots];
  __shared__ double s_roots_lr_all[kSubwarpsPerBlock][kRoots];
  __shared__ double s_weights_lr_all[kSubwarpsPerBlock][kRoots];

  const unsigned sw_local = threadIdx.x >> 3U;
  const unsigned slane = threadIdx.x & 7U;
  const unsigned sw_mask = 0xffU << ((threadIdx.x & 31U) & ~7U);
  double* s_eri_full = s_eri_full_all[sw_local];
  double* s_eri_lr = s_eri_lr_all[sw_local];
  double* s_G = s_G_all[sw_local];
  double* s_Dab = s_Dab_all[sw_local];
  double* s_Dcd = s_Dcd_all[sw_local];
  double* s_Qab = s_Qab_all[sw_local];
  double* s_Qcd = s_Qcd_all[sw_local];
  double* s_Jab = s_Jab_all[sw_local];
  double* s_roots_full = s_roots_full_all[sw_local];
  double* s_weights_full = s_weights_full_all[sw_local];
  double* s_roots_lr = s_roots_lr_all[sw_local];
  double* s_weights_lr = s_weights_lr_all[sw_local];

  const GeneratedShellPairStream& topo = *topology_ptr;
  const std::size_t stride = static_cast<std::size_t>(topo.batch_size) + 1U;
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t mat_size = n * n;
  const auto* density_bounds =
      reinterpret_cast<const ShellPairDensityBounds*>(topo.shell_pair_density_bounds);
  const bool want_j = (coulomb_out != nullptr);
  const bool want_full_k = (full_k_out != nullptr);
  const bool want_range_k = (range_k_out != nullptr);
  const bool want_any_k = want_full_k || want_range_k;
  const bool need_full =
      want_j || want_full_k || (want_range_k && range_op == DirectCoulombRange::Short);
  const bool need_lr = want_range_k && (range_op == DirectCoulombRange::Long ||
                                        range_op == DirectCoulombRange::Short);
  const bool is_short = (range_op == DirectCoulombRange::Short);
  const unsigned spin_count = unrestricted ? 2U : 1U;
  const double prim_tol = (screening_tolerance > 0.0) ? (screening_tolerance * 1e-6) : 0.0;

  std::uint64_t total_bra = 0;
  for (std::int32_t s = 0; s < topo.batch_size; ++s) {
    total_bra += topo.pair_class_offsets[kBraClass * stride + s + 1] -
                 topo.pair_class_offsets[kBraClass * stride + s];
  }
  if (total_bra == 0) return;

  const std::uint32_t sw_id = blockIdx.x * kSubwarpsPerBlock + sw_local;
  const std::uint32_t num_sw = gridDim.x * kSubwarpsPerBlock;
  const std::uint32_t chunks_per_bra =
      (total_bra >= num_sw) ? 1U : ((total_bra * 4U >= num_sw) ? 4U : 16U);
  const std::uint64_t total_claims = total_bra * chunks_per_bra;

  for (std::uint64_t claim = sw_id; claim < total_claims; claim += num_sw) {
    const std::uint32_t bra_global = static_cast<std::uint32_t>(claim / chunks_per_bra);
    const std::uint32_t chunk_id = static_cast<std::uint32_t>(claim % chunks_per_bra);

    std::int32_t system = 0;
    std::uint32_t bra_local = bra_global;
    for (; system < topo.batch_size; ++system) {
      const std::uint32_t cnt = topo.pair_class_offsets[kBraClass * stride + system + 1] -
                                topo.pair_class_offsets[kBraClass * stride + system];
      if (bra_local < cnt) break;
      bra_local -= cnt;
    }
    if (system >= topo.batch_size) return;
    if (active != nullptr && active[system] == 0) continue;

    const std::uint32_t bra_begin = topo.pair_class_offsets[kBraClass * stride + system];
    const std::uint32_t ket_seg_begin = topo.pair_class_offsets[kKetClass * stride + system];
    const std::uint32_t ket_seg_end =
        kSameClass ? (ket_seg_begin + bra_local + 1U)
                   : topo.pair_class_offsets[kKetClass * stride + system + 1];
    const std::uint32_t ket_count = ket_seg_end - ket_seg_begin;
    const std::uint32_t chunk_len = (ket_count + chunks_per_bra - 1U) / chunks_per_bra;
    const std::uint32_t ket_begin = ket_seg_begin + chunk_id * chunk_len;
    const std::uint32_t ket_end = min(ket_seg_end, ket_begin + chunk_len);
    if (ket_begin >= ket_end) continue;

    const std::uint32_t bra_pair = topo.pair_order[bra_begin + bra_local];
    const double q_bra = topo.shell_pair_bounds[bra_pair];
    const double sys_d_max = topo.system_density_bounds[system];
    if (screening_tolerance > 0.0) {
      const double q_ket0 = topo.shell_pair_bounds[topo.pair_order[ket_begin]];
      if (q_bra * q_ket0 < screening_tolerance ||
          q_bra * q_ket0 * sys_d_max < screening_tolerance) {
        continue;
      }
    }

    const std::int32_t raw_a = batch.shell_pair_first[bra_pair];
    const std::int32_t raw_b = batch.shell_pair_second[bra_pair];
    const bool bra_swap = batch.shell_angular[raw_a] < batch.shell_angular[raw_b];
    const std::int32_t sa = bra_swap ? raw_b : raw_a;
    const std::int32_t sb = bra_swap ? raw_a : raw_b;
    const std::int32_t atom_a = batch.shell_atoms[sa];
    const std::int32_t atom_b = batch.shell_atoms[sb];
    const double ax = batch.positions[atom_a * 3 + 0];
    const double ay = batch.positions[atom_a * 3 + 1];
    const double az = batch.positions[atom_a * 3 + 2];
    const double bx = batch.positions[atom_b * 3 + 0];
    const double by = batch.positions[atom_b * 3 + 1];
    const double bz = batch.positions[atom_b * 3 + 2];
    const double abx = bx - ax, aby = by - ay, abz = bz - az;

    const std::size_t sys_ao_begin = static_cast<std::size_t>(system) * n;
    const std::size_t phys_off = static_cast<std::size_t>(system) * mat_size;
    const std::size_t spin_off = static_cast<std::size_t>(system) * spin_count * mat_size;
    const std::size_t ao_a =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sa]) - sys_ao_begin;
    const std::size_t ao_b =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sb]) - sys_ao_begin;
    const std::int64_t pb_begin = batch.shell_pair_primitive_offsets[bra_pair];
    const std::int64_t pb_end = batch.shell_pair_primitive_offsets[bra_pair + 1];
    const double sym_ab = (sa == sb) ? 0.5 : 1.0;

    for (unsigned idx = slane; idx < kNAB; idx += 8U) {
      const std::size_t i = ao_a + idx / kNB;
      const std::size_t j = ao_b + idx % kNB;
      s_Qab[idx] = schwarz_bounds[phys_off + matrix_index(i, j, n)];
      if (want_j) {
        s_Dab[idx] = total_density[phys_off + matrix_index(i, j, n)] +
                     total_density[phys_off + matrix_index(j, i, n)];
        s_Jab[idx] = 0.0;
      }
    }
    __syncwarp(sw_mask);

    for (std::uint32_t ket_pos = ket_begin; ket_pos < ket_end; ++ket_pos) {
      const std::uint32_t ket_pair = topo.pair_order[ket_pos];
      const double q_ket = topo.shell_pair_bounds[ket_pair];
      if (screening_tolerance > 0.0 && (q_bra * q_ket < screening_tolerance ||
                                        q_bra * q_ket * sys_d_max < screening_tolerance)) {
        break;
      }
      if (!rys_shell_quartet_survives(batch, bra_pair, ket_pair, screening_tolerance,
                                      topo.shell_pair_bounds, density_bounds, unrestricted, want_j,
                                      want_any_k)) {
        continue;
      }

      const std::int32_t raw_c = batch.shell_pair_first[ket_pair];
      const std::int32_t raw_d = batch.shell_pair_second[ket_pair];
      const bool ket_swap = batch.shell_angular[raw_c] < batch.shell_angular[raw_d];
      const std::int32_t sc = ket_swap ? raw_d : raw_c;
      const std::int32_t sd = ket_swap ? raw_c : raw_d;
      const std::int32_t atom_c = batch.shell_atoms[sc];
      const std::int32_t atom_d = batch.shell_atoms[sd];
      const double cx = batch.positions[atom_c * 3 + 0];
      const double cy = batch.positions[atom_c * 3 + 1];
      const double cz = batch.positions[atom_c * 3 + 2];
      const double dx = batch.positions[atom_d * 3 + 0];
      const double dy = batch.positions[atom_d * 3 + 1];
      const double dz = batch.positions[atom_d * 3 + 2];
      const double cdx = dx - cx, cdy = dy - cy, cdz = dz - cz;

      const std::size_t ao_c =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sc]) - sys_ao_begin;
      const std::size_t ao_d =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sd]) - sys_ao_begin;
      const std::int64_t pk_begin = batch.shell_pair_primitive_offsets[ket_pair];
      const std::int64_t pk_end = batch.shell_pair_primitive_offsets[ket_pair + 1];

      double sym = sym_ab;
      if (sc == sd) sym *= 0.5;
      if (bra_pair == ket_pair) sym *= 0.5;

      for (int m = static_cast<int>(slane); m < kNTotal; m += 8) {
        if (need_full) s_eri_full[m] = 0.0;
        if (need_lr) s_eri_lr[m] = 0.0;
      }
      for (unsigned idx = slane; idx < kNCD; idx += 8U) {
        const std::size_t k = ao_c + idx / kND;
        const std::size_t l = ao_d + idx % kND;
        s_Qcd[idx] = schwarz_bounds[phys_off + matrix_index(k, l, n)];
        if (want_j) {
          s_Dcd[idx] = total_density[phys_off + matrix_index(k, l, n)] +
                       total_density[phys_off + matrix_index(l, k, n)];
        }
      }
      __syncwarp(sw_mask);

      for (std::int64_t pb = pb_begin; pb < pb_end; ++pb) {
        const PrimitivePairData bra = batch.shell_primitive_pairs[pb];
        const double p = bra.exponent_sum;
        const double inv_2p = 0.5 / p;
        const double pax = bra.product_center.x - ax;
        const double pay = bra.product_center.y - ay;
        const double paz = bra.product_center.z - az;

        for (std::int64_t pk = pk_begin; pk < pk_end; ++pk) {
          const PrimitivePairData ket = batch.shell_primitive_pairs[pk];
          const double q = ket.exponent_sum;
          const double inv_2q = 0.5 / q;
          const double pq_sum = p + q;
          const double inv_pq = 1.0 / pq_sum;
          const double rho = p * q * inv_pq;
          const double pqx = bra.product_center.x - ket.product_center.x;
          const double pqy = bra.product_center.y - ket.product_center.y;
          const double pqz = bra.product_center.z - ket.product_center.z;
          const double arg = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
          const double prefactor = kTwoPi52 * bra.weighted_coefficient * ket.weighted_coefficient /
                                   (p * q * sqrt(pq_sum));
          if (fabs(prefactor) <= prim_tol) continue;

          const bool lr_eq_full =
              need_lr && direct_rys_tables::direct_rys_lr_equals_full<kRoots>(arg, rho, omega);
          if (is_short && !want_j && !want_full_k && lr_eq_full) continue;

          const bool do_full = need_full;
          const bool do_lr = need_lr && !(need_full && lr_eq_full);
          if (slane == 0U && do_full) {
            direct_rys_tables::direct_rys_roots<kRoots>(arg, s_roots_full, s_weights_full);
          } else if (slane == 1U && do_lr) {
            direct_rys_tables::direct_rys_roots_lr<kRoots>(arg, rho, omega, s_roots_lr,
                                                           s_weights_lr);
          }
          __syncwarp(sw_mask);

          const double qcx = ket.product_center.x - cx;
          const double qcy = ket.product_center.y - cy;
          const double qcz = ket.product_center.z - cz;

          auto accum_sw_op = [&](const double* roots_arr, const double* weights_arr, double* target,
                                 double* mirror_target) {
            for (unsigned ax_i = slane; ax_i < static_cast<unsigned>(kRoots * 3); ax_i += 8U) {
              const int r = static_cast<int>(ax_i / 3U);
              const int axis = static_cast<int>(ax_i % 3U);
              const double t = roots_arr[r];
              const double t_over_sum = t * inv_pq;
              const double t_bra = t_over_sum * q;
              const double t_ket = t_over_sum * p;
              const double b10 = inv_2p * (1.0 - t_bra);
              const double b01 = inv_2q * (1.0 - t_ket);
              const double b00 = 0.5 * t_over_sum;
              double* dst = s_G + (r * 3 + axis) * kGSize;
              if (axis == 0) {
                fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pax - pqx * t_bra, qcx + pqx * t_ket, b10,
                                                 b01, b00, abx, cdx, dst);
              } else if (axis == 1) {
                fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pay - pqy * t_bra, qcy + pqy * t_ket, b10,
                                                 b01, b00, aby, cdy, dst);
              } else {
                fill_rys_1d_axis<LA, LB, LC, LD>(prefactor * weights_arr[r], paz - pqz * t_bra,
                                                 qcz + pqz * t_ket, b10, b01, b00, abz, cdz, dst);
              }
            }
            __syncwarp(sw_mask);

            for (int m = static_cast<int>(slane); m < kNTotal; m += 8) {
              const int ab_idx = m / kNCD, cd_idx = m % kNCD;
              const int ia = ab_idx / kNB, ib = ab_idx % kNB;
              const int ic = cd_idx / kND, id = cd_idx % kND;
              const int gx_off = kCartLx[LA][ia] * kStrideA + kCartLx[LB][ib] * kStrideB +
                                 kCartLx[LC][ic] * kStrideC + kCartLx[LD][id];
              const int gy_off = kCartLy[LA][ia] * kStrideA + kCartLy[LB][ib] * kStrideB +
                                 kCartLy[LC][ic] * kStrideC + kCartLy[LD][id];
              const int gz_off = kCartLz[LA][ia] * kStrideA + kCartLz[LB][ib] * kStrideB +
                                 kCartLz[LC][ic] * kStrideC + kCartLz[LD][id];
              double acc = 0.0;
#pragma unroll
              for (int r = 0; r < kRoots; ++r) {
                const double* gb = s_G + r * 3 * kGSize;
                acc += gb[gx_off] * gb[kGSize + gy_off] * gb[2 * kGSize + gz_off];
              }
              target[m] += acc;
              if (mirror_target != nullptr) mirror_target[m] += acc;
            }
            __syncwarp(sw_mask);
          };

          if (do_full) {
            accum_sw_op(s_roots_full, s_weights_full, s_eri_full,
                        (need_lr && lr_eq_full) ? s_eri_lr : nullptr);
          }
          if (do_lr) {
            accum_sw_op(s_roots_lr, s_weights_lr, s_eri_lr, nullptr);
          }
        }
      }

      for (int m = static_cast<int>(slane); m < kNTotal; m += 8) {
        const int ab_idx = m / kNCD, cd_idx = m % kNCD;
        if (screening_tolerance > 0.0 && s_Qab[ab_idx] * s_Qcd[cd_idx] < screening_tolerance) {
          if (need_full) s_eri_full[m] = 0.0;
          if (need_lr) s_eri_lr[m] = 0.0;
        } else {
          const int ia = ab_idx / kNB, ib = ab_idx % kNB;
          const int ic = cd_idx / kND, id = cd_idx % kND;
          const double scale =
              sym * kCartNorm[LA][ia] * kCartNorm[LB][ib] * kCartNorm[LC][ic] * kCartNorm[LD][id];
          const double vf = need_full ? scale * s_eri_full[m] : 0.0;
          if (need_full) s_eri_full[m] = vf;
          if (want_range_k) {
            const double vlr = scale * s_eri_lr[m];
            s_eri_lr[m] = is_short ? (vf - vlr) : vlr;
          }
        }
      }
      __syncwarp(sw_mask);

      if (want_j) {
        constexpr unsigned kJTotal = kNAB + kNCD;
        for (unsigned idx = slane; idx < kJTotal; idx += 8U) {
          if (idx < kNAB) {
            double sum = 0.0;
            const int base = static_cast<int>(idx) * kNCD;
            for (int cd = 0; cd < kNCD; ++cd) sum += s_eri_full[base + cd] * s_Dcd[cd];
            s_Jab[idx] += sum;
          } else {
            const int cd = static_cast<int>(idx - kNAB);
            double sum = 0.0;
            for (int ab = 0; ab < kNAB; ++ab) sum += s_eri_full[ab * kNCD + cd] * s_Dab[ab];
            if (sum != 0.0) {
              const std::size_t k = ao_c + cd / kND;
              const std::size_t l = ao_d + cd % kND;
              if (half_scatter_j) {
                atomicAdd(coulomb_out + phys_off + matrix_index(k, l, n), sum);
              } else if (k == l) {
                atomicAdd(coulomb_out + phys_off + matrix_index(k, k, n), 2.0 * sum);
              } else {
                atomicAdd(coulomb_out + phys_off + matrix_index(k, l, n), sum);
                atomicAdd(coulomb_out + phys_off + matrix_index(l, k, n), sum);
              }
            }
          }
        }
      }

      if (want_any_k) {
        const bool half_k = (sym_k_flag != nullptr) && (*sym_k_flag == 0U);
        bool sym_rhf = half_k;
        const double* d0 = spin_density + spin_off;
        if (!half_k && !unrestricted && sym_k_flag == nullptr) {
          int local_sym = 1;
          for (unsigned idx = slane; idx < kNAC; idx += 8U) {
            const std::size_t r = ao_a + idx / kNC, c = ao_c + idx % kNC;
            if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
          }
          for (unsigned idx = slane; idx < kNAD; idx += 8U) {
            const std::size_t r = ao_a + idx / kND, c = ao_d + idx % kND;
            if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
          }
          for (unsigned idx = slane; idx < kNBC; idx += 8U) {
            const std::size_t r = ao_b + idx / kNC, c = ao_c + idx % kNC;
            if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
          }
          for (unsigned idx = slane; idx < kNBD; idx += 8U) {
            const std::size_t r = ao_b + idx / kND, c = ao_d + idx % kND;
            if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
          }
          sym_rhf = (__all_sync(sw_mask, local_sym) != 0);
        }
        if (sym_rhf) {
          double* kf_out = want_full_k ? (full_k_out + spin_off) : nullptr;
          double* kr_out = want_range_k ? (range_k_out + spin_off) : nullptr;
          auto flush_k = [&](double* ko, std::size_t r, std::size_t c, double val) {
            if (val != 0.0) {
              if (half_k) {
                atomicAdd(ko + matrix_index(r, c, n), val);
              } else if (r == c) {
                atomicAdd(ko + matrix_index(r, r, n), 2.0 * val);
              } else {
                atomicAdd(ko + matrix_index(r, c, n), val);
                atomicAdd(ko + matrix_index(c, r, n), val);
              }
            }
          };
          constexpr unsigned kOffAD = kNAC;
          constexpr unsigned kOffBC = kNAC + kNAD;
          constexpr unsigned kOffBD = kNAC + kNAD + kNBC;
          constexpr unsigned kKTotal = kNAC + kNAD + kNBC + kNBD;
          for (unsigned idx = slane; idx < kKTotal; idx += 8U) {
            double sf = 0.0, sr = 0.0;
            std::size_t out_r = 0, out_c = 0;
            if (idx < kOffAD) {
              const int ia = static_cast<int>(idx / kNC), ic = static_cast<int>(idx % kNC);
              out_r = ao_a + ia;
              out_c = ao_c + ic;
              for (int ib = 0; ib < kNB; ++ib) {
                const std::size_t j = ao_b + ib;
                const int base = ((ia * kNB + ib) * kNC + ic) * kND;
                for (int id = 0; id < kND; ++id) {
                  const double d_jl = d0[matrix_index(j, ao_d + id, n)];
                  if (want_full_k) sf += s_eri_full[base + id] * d_jl;
                  if (want_range_k) sr += s_eri_lr[base + id] * d_jl;
                }
              }
            } else if (idx < kOffBC) {
              const unsigned u = idx - kOffAD;
              const int ia = static_cast<int>(u / kND), id = static_cast<int>(u % kND);
              out_r = ao_a + ia;
              out_c = ao_d + id;
              for (int ib = 0; ib < kNB; ++ib) {
                const std::size_t j = ao_b + ib;
                const int ab_base = (ia * kNB + ib) * kNCD + id;
                for (int ic = 0; ic < kNC; ++ic) {
                  const double d_jk = d0[matrix_index(j, ao_c + ic, n)];
                  if (want_full_k) sf += s_eri_full[ab_base + ic * kND] * d_jk;
                  if (want_range_k) sr += s_eri_lr[ab_base + ic * kND] * d_jk;
                }
              }
            } else if (idx < kOffBD) {
              const unsigned u = idx - kOffBC;
              const int ib = static_cast<int>(u / kNC), ic = static_cast<int>(u % kNC);
              out_r = ao_b + ib;
              out_c = ao_c + ic;
              for (int ia = 0; ia < kNA; ++ia) {
                const std::size_t i = ao_a + ia;
                const int base = ((ia * kNB + ib) * kNC + ic) * kND;
                for (int id = 0; id < kND; ++id) {
                  const double d_il = d0[matrix_index(i, ao_d + id, n)];
                  if (want_full_k) sf += s_eri_full[base + id] * d_il;
                  if (want_range_k) sr += s_eri_lr[base + id] * d_il;
                }
              }
            } else {
              const unsigned u = idx - kOffBD;
              const int ib = static_cast<int>(u / kND), id = static_cast<int>(u % kND);
              out_r = ao_b + ib;
              out_c = ao_d + id;
              for (int ia = 0; ia < kNA; ++ia) {
                const std::size_t i = ao_a + ia;
                const int ab_base = (ia * kNB + ib) * kNCD + id;
                for (int ic = 0; ic < kNC; ++ic) {
                  const double d_ik = d0[matrix_index(i, ao_c + ic, n)];
                  if (want_full_k) sf += s_eri_full[ab_base + ic * kND] * d_ik;
                  if (want_range_k) sr += s_eri_lr[ab_base + ic * kND] * d_ik;
                }
              }
            }
            if (want_full_k) flush_k(kf_out, out_r, out_c, sf);
            if (want_range_k) flush_k(kr_out, out_r, out_c, sr);
          }
        } else {
          for (int m = static_cast<int>(slane); m < kNTotal; m += 8) {
            const int ab_idx = m / kNCD, cd_idx = m % kNCD;
            const std::size_t i = ao_a + ab_idx / kNB, j = ao_b + ab_idx % kNB;
            const std::size_t k = ao_c + cd_idx / kND, l = ao_d + cd_idx % kND;
            if (want_full_k && s_eri_full[m] != 0.0) {
              scatter_k_direct(n, mat_size, spin_off, unrestricted, spin_density, full_k_out, i, j,
                               k, l, s_eri_full[m]);
            }
            if (want_range_k && s_eri_lr[m] != 0.0) {
              scatter_k_direct(n, mat_size, spin_off, unrestricted, spin_density, range_k_out, i, j,
                               k, l, s_eri_lr[m]);
            }
          }
        }
      }
      __syncwarp(sw_mask);
    }

    if (want_j) {
      for (unsigned idx = slane; idx < kNAB; idx += 8U) {
        const double val = s_Jab[idx];
        if (val != 0.0) {
          const std::size_t i = ao_a + idx / kNB;
          const std::size_t j = ao_b + idx % kNB;
          if (half_scatter_j) {
            atomicAdd(coulomb_out + phys_off + matrix_index(i, j, n), val);
          } else if (i == j) {
            atomicAdd(coulomb_out + phys_off + matrix_index(i, i, n), 2.0 * val);
          } else {
            atomicAdd(coulomb_out + phys_off + matrix_index(i, j, n), val);
            atomicAdd(coulomb_out + phys_off + matrix_index(j, i, n), val);
          }
        }
      }
    }
  }
}

/**
 * Specialized LR-only (omega > 0, K_lr only) small-class kernel (kNTotal <= 16).
 *
 * Drops Full ERI & Coulomb register arrays completely and applies the exact LR
 * radial factor bound |prefactor * omega / sqrt(rho + omega^2)| <= prim_tol.
 */
template <int LA, int LB, int LC, int LD>
__global__ __launch_bounds__(kRysValueThreads, 6) void direct_rys_value_small_lr_kernel(
    DeviceBatch batch, const GeneratedShellPairStream* topology_ptr, double screening_tolerance,
    const double* schwarz_bounds, bool unrestricted, const double* spin_density,
    const std::uint8_t* active, double* range_k_out, double omega, const std::uint32_t* sym_k_flag,
    bool geometry_only) {
  constexpr int kBraClass = LA * (LA + 1) / 2 + LB;
  constexpr int kKetClass = LC * (LC + 1) / 2 + LD;
  constexpr bool kSameClass = (kBraClass == kKetClass);
  constexpr int kNA = cart_count(LA);
  constexpr int kNB = cart_count(LB);
  constexpr int kNC = cart_count(LC);
  constexpr int kND = cart_count(LD);
  constexpr int kNTotal = kNA * kNB * kNC * kND;
  constexpr int kRoots = (LA + LB + LC + LD) / 2 + 1;
  constexpr int kGSize = (LA + 1) * (LB + 1) * (LC + 1) * (LD + 1);
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  const GeneratedShellPairStream& topo = *topology_ptr;
  const std::size_t stride = static_cast<std::size_t>(topo.batch_size) + 1U;
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t mat_size = n * n;
  const auto* density_bounds =
      reinterpret_cast<const ShellPairDensityBounds*>(topo.shell_pair_density_bounds);
  const double prim_tol =
      !geometry_only && screening_tolerance > 0.0 ? screening_tolerance * 1e-6 : 0.0;
  const double omega2 = omega * omega;

  std::uint64_t total_bra = 0;
  for (std::int32_t s = 0; s < topo.batch_size; ++s) {
    total_bra += topo.pair_class_offsets[kBraClass * stride + s + 1] -
                 topo.pair_class_offsets[kBraClass * stride + s];
  }
  if (total_bra == 0) return;

  const std::uint32_t global_tid = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t warp_id = global_tid >> 5;
  const std::uint32_t lane = global_tid & 31U;
  const std::uint32_t num_warps = (gridDim.x * blockDim.x) >> 5;
  const std::uint32_t chunks_per_bra =
      (total_bra >= num_warps * 2U) ? 1U : ((total_bra * 4U >= num_warps) ? 8U : 32U);
  const std::uint64_t total_claims = total_bra * chunks_per_bra;

  for (std::uint64_t claim = warp_id; claim < total_claims; claim += num_warps) {
    const std::uint32_t bra_global = static_cast<std::uint32_t>(claim / chunks_per_bra);
    const std::uint32_t chunk_id = static_cast<std::uint32_t>(claim % chunks_per_bra);

    std::int32_t system = 0;
    std::uint32_t bra_local = bra_global;
    for (; system < topo.batch_size; ++system) {
      const std::uint32_t cnt = topo.pair_class_offsets[kBraClass * stride + system + 1] -
                                topo.pair_class_offsets[kBraClass * stride + system];
      if (bra_local < cnt) break;
      bra_local -= cnt;
    }
    if (system >= topo.batch_size) return;
    if (active != nullptr && active[system] == 0) continue;

    const std::uint32_t bra_begin = topo.pair_class_offsets[kBraClass * stride + system];
    const std::uint32_t ket_seg_begin = topo.pair_class_offsets[kKetClass * stride + system];
    const std::uint32_t ket_seg_end =
        kSameClass ? (ket_seg_begin + bra_local + 1U)
                   : topo.pair_class_offsets[kKetClass * stride + system + 1];
    const std::uint32_t ket_count = ket_seg_end - ket_seg_begin;
    const std::uint32_t chunk_len = (ket_count + chunks_per_bra - 1U) / chunks_per_bra;
    const std::uint32_t ket_begin = ket_seg_begin + chunk_id * chunk_len;
    const std::uint32_t ket_end = min(ket_seg_end, ket_begin + chunk_len);
    if (ket_begin >= ket_end) continue;
    const std::uint32_t bra_pair = topo.pair_order[bra_begin + bra_local];
    const double q_bra = topo.shell_pair_bounds[bra_pair];
    const double sys_d_max = geometry_only ? 1.0 : topo.system_density_bounds[system];
    if (screening_tolerance > 0.0) {
      const double q_ket0 = topo.shell_pair_bounds[topo.pair_order[ket_begin]];
      if (q_bra * q_ket0 < screening_tolerance ||
          q_bra * q_ket0 * sys_d_max < screening_tolerance) {
        continue;
      }
    }

    const std::int32_t raw_a = batch.shell_pair_first[bra_pair];
    const std::int32_t raw_b = batch.shell_pair_second[bra_pair];
    const bool bra_swap = batch.shell_angular[raw_a] < batch.shell_angular[raw_b];
    const std::int32_t sa = bra_swap ? raw_b : raw_a;
    const std::int32_t sb = bra_swap ? raw_a : raw_b;
    const std::int32_t atom_a = batch.shell_atoms[sa];
    const std::int32_t atom_b = batch.shell_atoms[sb];
    const double ax = batch.positions[atom_a * 3 + 0];
    const double ay = batch.positions[atom_a * 3 + 1];
    const double az = batch.positions[atom_a * 3 + 2];
    const double bx = batch.positions[atom_b * 3 + 0];
    const double by = batch.positions[atom_b * 3 + 1];
    const double bz = batch.positions[atom_b * 3 + 2];
    const double abx = bx - ax, aby = by - ay, abz = bz - az;

    const std::size_t sys_ao_begin = static_cast<std::size_t>(system) * n;
    const std::size_t phys_off = static_cast<std::size_t>(system) * mat_size;
    const std::size_t spin_off =
        static_cast<std::size_t>(system) * (unrestricted ? 2U : 1U) * mat_size;
    const std::size_t ao_a =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sa]) - sys_ao_begin;
    const std::size_t ao_b =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sb]) - sys_ao_begin;
    const std::int64_t pb_begin = batch.shell_pair_primitive_offsets[bra_pair];
    const std::int64_t pb_end = batch.shell_pair_primitive_offsets[bra_pair + 1];
    const double sym_ab = (sa == sb) ? 0.5 : 1.0;

    for (std::uint32_t ket_base = ket_begin; ket_base < ket_end; ket_base += 32U) {
      if (screening_tolerance > 0.0) {
        const double q_first = topo.shell_pair_bounds[topo.pair_order[ket_base]];
        if (q_bra * q_first < screening_tolerance ||
            q_bra * q_first * sys_d_max < screening_tolerance) {
          break;
        }
      }
      const std::uint32_t ket_pos = ket_base + lane;
      if (ket_pos >= ket_end) continue;
      const std::uint32_t ket_pair = topo.pair_order[ket_pos];
      const double q_ket = topo.shell_pair_bounds[ket_pair];
      if (screening_tolerance > 0.0 && (q_bra * q_ket < screening_tolerance ||
                                        q_bra * q_ket * sys_d_max < screening_tolerance)) {
        continue;
      }
      if (!rys_shell_quartet_survives(batch, bra_pair, ket_pair, screening_tolerance,
                                      topo.shell_pair_bounds, density_bounds, unrestricted, false,
                                      true, geometry_only)) {
        continue;
      }

      const std::int32_t raw_c = batch.shell_pair_first[ket_pair];
      const std::int32_t raw_d = batch.shell_pair_second[ket_pair];
      const bool ket_swap = batch.shell_angular[raw_c] < batch.shell_angular[raw_d];
      const std::int32_t sc = ket_swap ? raw_d : raw_c;
      const std::int32_t sd = ket_swap ? raw_c : raw_d;
      const std::int32_t atom_c = batch.shell_atoms[sc];
      const std::int32_t atom_d = batch.shell_atoms[sd];
      const double cx = batch.positions[atom_c * 3 + 0];
      const double cy = batch.positions[atom_c * 3 + 1];
      const double cz = batch.positions[atom_c * 3 + 2];
      const double dx = batch.positions[atom_d * 3 + 0];
      const double dy = batch.positions[atom_d * 3 + 1];
      const double dz = batch.positions[atom_d * 3 + 2];
      const double cdx = dx - cx, cdy = dy - cy, cdz = dz - cz;

      const std::size_t ao_c =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sc]) - sys_ao_begin;
      const std::size_t ao_d =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sd]) - sys_ao_begin;
      const std::int64_t pk_begin = batch.shell_pair_primitive_offsets[ket_pair];
      const std::int64_t pk_end = batch.shell_pair_primitive_offsets[ket_pair + 1];

      double sym = sym_ab;
      if (sc == sd) sym *= 0.5;
      if (bra_pair == ket_pair) sym *= 0.5;

      double eri_lr[kNTotal];
#pragma unroll
      for (int m = 0; m < kNTotal; ++m) eri_lr[m] = 0.0;

      for (std::int64_t pb = pb_begin; pb < pb_end; ++pb) {
        const PrimitivePairData bra = batch.shell_primitive_pairs[pb];
        const double p = bra.exponent_sum;
        const double inv_2p = 0.5 / p;
        const double pax = bra.product_center.x - ax;
        const double pay = bra.product_center.y - ay;
        const double paz = bra.product_center.z - az;

        for (std::int64_t pk = pk_begin; pk < pk_end; ++pk) {
          const PrimitivePairData ket = batch.shell_primitive_pairs[pk];
          const double q = ket.exponent_sum;
          const double pq_sum = p + q;
          const double inv_pq = 1.0 / pq_sum;
          const double rho = p * q * inv_pq;
          const double denom = rho + omega2;
          const double sqrt_theta = omega / sqrt(denom);
          const double prefactor = kTwoPi52 * bra.weighted_coefficient * ket.weighted_coefficient /
                                   (p * q * sqrt(pq_sum));
          if (fabs(prefactor * sqrt_theta) <= prim_tol) continue;

          const double pqx = bra.product_center.x - ket.product_center.x;
          const double pqy = bra.product_center.y - ket.product_center.y;
          const double pqz = bra.product_center.z - ket.product_center.z;
          const double arg = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

          if constexpr (LA == 0 && LB == 0 && LC == 0 && LD == 0) {
            const double theta = omega2 / denom;
            eri_lr[0] += prefactor * sqrt_theta * eval_boys_f0(theta * arg);
          } else {
            const double inv_2q = 0.5 / q;
            const double qcx = ket.product_center.x - cx;
            const double qcy = ket.product_center.y - cy;
            const double qcz = ket.product_center.z - cz;
            double roots[kRoots], weights[kRoots];
            direct_rys_tables::direct_rys_roots_lr<kRoots>(arg, rho, omega, roots, weights);
            double gx[kGSize], gy[kGSize], gz[kGSize];
#pragma unroll
            for (int r = 0; r < kRoots; ++r) {
              const double t = roots[r];
              const double w = prefactor * weights[r];
              const double t_over_sum = t * inv_pq;
              const double t_bra = t_over_sum * q;
              const double t_ket = t_over_sum * p;
              const double b10 = inv_2p * (1.0 - t_bra);
              const double b01 = inv_2q * (1.0 - t_ket);
              const double b00 = 0.5 * t_over_sum;
              fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pax - pqx * t_bra, qcx + pqx * t_ket, b10, b01,
                                               b00, abx, cdx, gx);
              fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pay - pqy * t_bra, qcy + pqy * t_ket, b10, b01,
                                               b00, aby, cdy, gy);
              fill_rys_1d_axis<LA, LB, LC, LD>(w, paz - pqz * t_bra, qcz + pqz * t_ket, b10, b01,
                                               b00, abz, cdz, gz);
              int m = 0;
              for (int ia = 0; ia < kNA; ++ia) {
                const int xa = kCartLx[LA][ia], ya = kCartLy[LA][ia], za = kCartLz[LA][ia];
                for (int ib = 0; ib < kNB; ++ib) {
                  const int xb = kCartLx[LB][ib], yb = kCartLy[LB][ib], zb = kCartLz[LB][ib];
                  const int bx_off = xa * kStrideA + xb * kStrideB;
                  const int by_off = ya * kStrideA + yb * kStrideB;
                  const int bz_off = za * kStrideA + zb * kStrideB;
                  for (int ic = 0; ic < kNC; ++ic) {
                    const int xc = kCartLx[LC][ic], yc = kCartLy[LC][ic], zc = kCartLz[LC][ic];
                    const int cx_off = bx_off + xc * kStrideC;
                    const int cy_off = by_off + yc * kStrideC;
                    const int cz_off = bz_off + zc * kStrideC;
                    for (int id = 0; id < kND; ++id, ++m) {
                      eri_lr[m] += gx[cx_off + kCartLx[LD][id]] * gy[cy_off + kCartLy[LD][id]] *
                                   gz[cz_off + kCartLz[LD][id]];
                    }
                  }
                }
              }
            }
          }
        }
      }

      int m_s = 0;
      for (int ia = 0; ia < kNA; ++ia) {
        const std::size_t i = ao_a + ia;
        const double na = kCartNorm[LA][ia];
        for (int ib = 0; ib < kNB; ++ib) {
          const std::size_t j = ao_b + ib;
          const double nab = sym * na * kCartNorm[LB][ib];
          const double q_ij = schwarz_bounds[phys_off + matrix_index(i, j, n)];
          for (int ic = 0; ic < kNC; ++ic) {
            const std::size_t k = ao_c + ic;
            const double nabc = nab * kCartNorm[LC][ic];
            for (int id = 0; id < kND; ++id, ++m_s) {
              const std::size_t l = ao_d + id;
              if (screening_tolerance > 0.0 &&
                  q_ij * schwarz_bounds[phys_off + matrix_index(k, l, n)] < screening_tolerance) {
                eri_lr[m_s] = 0.0;
              } else {
                eri_lr[m_s] *= nabc * kCartNorm[LD][id];
              }
            }
          }
        }
      }

      const bool half_k = (sym_k_flag != nullptr) && (*sym_k_flag == 0U);
      bool sym_rhf = half_k;
      const double* d0 = spin_density + spin_off;
      if (!half_k && !unrestricted && sym_k_flag == nullptr) {
        sym_rhf = true;
        for (int ia = 0; ia < kNA && sym_rhf; ++ia)
          for (int ic = 0; ic < kNC && sym_rhf; ++ic)
            if (d0[matrix_index(ao_a + ia, ao_c + ic, n)] !=
                d0[matrix_index(ao_c + ic, ao_a + ia, n)])
              sym_rhf = false;
        for (int ia = 0; ia < kNA && sym_rhf; ++ia)
          for (int id = 0; id < kND && sym_rhf; ++id)
            if (d0[matrix_index(ao_a + ia, ao_d + id, n)] !=
                d0[matrix_index(ao_d + id, ao_a + ia, n)])
              sym_rhf = false;
        for (int ib = 0; ib < kNB && sym_rhf; ++ib)
          for (int ic = 0; ic < kNC && sym_rhf; ++ic)
            if (d0[matrix_index(ao_b + ib, ao_c + ic, n)] !=
                d0[matrix_index(ao_c + ic, ao_b + ib, n)])
              sym_rhf = false;
        for (int ib = 0; ib < kNB && sym_rhf; ++ib)
          for (int id = 0; id < kND && sym_rhf; ++id)
            if (d0[matrix_index(ao_b + ib, ao_d + id, n)] !=
                d0[matrix_index(ao_d + id, ao_b + ib, n)])
              sym_rhf = false;
      }
      if (sym_rhf) {
        double* kr_out = range_k_out + spin_off;
        auto flush_sym_k = [&](std::size_t r, std::size_t c, double val) {
          if (val != 0.0) {
            if (half_k) {
              atomicAdd(kr_out + matrix_index(r, c, n), val);
            } else if (r == c) {
              atomicAdd(kr_out + matrix_index(r, r, n), 2.0 * val);
            } else {
              atomicAdd(kr_out + matrix_index(r, c, n), val);
              atomicAdd(kr_out + matrix_index(c, r, n), val);
            }
          }
        };
        for (int ia = 0; ia < kNA; ++ia) {
          const std::size_t i = ao_a + ia;
          for (int ic = 0; ic < kNC; ++ic) {
            double sr = 0.0;
            for (int ib = 0; ib < kNB; ++ib) {
              const std::size_t j = ao_b + ib;
              for (int id = 0; id < kND; ++id)
                sr += eri_lr[((ia * kNB + ib) * kNC + ic) * kND + id] *
                      d0[matrix_index(j, ao_d + id, n)];
            }
            flush_sym_k(i, ao_c + ic, sr);
          }
          for (int id = 0; id < kND; ++id) {
            double sr = 0.0;
            for (int ib = 0; ib < kNB; ++ib) {
              const std::size_t j = ao_b + ib;
              for (int ic = 0; ic < kNC; ++ic)
                sr += eri_lr[((ia * kNB + ib) * kNC + ic) * kND + id] *
                      d0[matrix_index(j, ao_c + ic, n)];
            }
            flush_sym_k(i, ao_d + id, sr);
          }
        }
        for (int ib = 0; ib < kNB; ++ib) {
          const std::size_t j = ao_b + ib;
          for (int ic = 0; ic < kNC; ++ic) {
            double sr = 0.0;
            for (int ia = 0; ia < kNA; ++ia) {
              const std::size_t i = ao_a + ia;
              for (int id = 0; id < kND; ++id)
                sr += eri_lr[((ia * kNB + ib) * kNC + ic) * kND + id] *
                      d0[matrix_index(i, ao_d + id, n)];
            }
            flush_sym_k(j, ao_c + ic, sr);
          }
          for (int id = 0; id < kND; ++id) {
            double sr = 0.0;
            for (int ia = 0; ia < kNA; ++ia) {
              const std::size_t i = ao_a + ia;
              for (int ic = 0; ic < kNC; ++ic)
                sr += eri_lr[((ia * kNB + ib) * kNC + ic) * kND + id] *
                      d0[matrix_index(i, ao_c + ic, n)];
            }
            flush_sym_k(j, ao_d + id, sr);
          }
        }
      } else {
        int m = 0;
        for (int ia = 0; ia < kNA; ++ia) {
          const std::size_t i = ao_a + ia;
          for (int ib = 0; ib < kNB; ++ib) {
            const std::size_t j = ao_b + ib;
            for (int ic = 0; ic < kNC; ++ic) {
              const std::size_t k = ao_c + ic;
              for (int id = 0; id < kND; ++id, ++m) {
                if (eri_lr[m] != 0.0) {
                  scatter_k_direct(n, mat_size, spin_off, unrestricted, spin_density, range_k_out,
                                   i, j, k, ao_d + id, eri_lr[m]);
                }
              }
            }
          }
        }
      }
    }
  }
}

/**
 * 8-thread subwarp-cooperative LR-only Rys K kernel (16 < kNTotal <= 81).
 *
 * Runs 4 independent quartets per 32-thread warp (8 subwarps = 64 threads/block):
 * - 4x higher Rys-root and VRR+HRR lane utilization on pp|ps, pp|pp, ds|pp, dp|ps,
 *   ds|ds, dd|ss, ds|ps, dp|ss, fs|ps, fp|ss, fd|ss, fs|ds.
 * - Independent-thread-scheduling subwarp barriers __syncwarp(sw_mask).
 * - Exact LR primitive screening |prefactor * sqrt_theta| <= prim_tol.
 */
template <int LA, int LB, int LC, int LD, int kSubwarpsPerBlock>
__global__ __launch_bounds__(kSubwarpsPerBlock * 8, 8) void direct_rys_value_subwarp_lr_kernel(
    DeviceBatch batch, const GeneratedShellPairStream* topology_ptr, double screening_tolerance,
    const double* schwarz_bounds, bool unrestricted, const double* spin_density,
    const std::uint8_t* active, double* range_k_out, double omega, const std::uint32_t* sym_k_flag,
    bool geometry_only) {
  constexpr int kBraClass = LA * (LA + 1) / 2 + LB;
  constexpr int kKetClass = LC * (LC + 1) / 2 + LD;
  constexpr bool kSameClass = (kBraClass == kKetClass);
  constexpr int kNA = cart_count(LA);
  constexpr int kNB = cart_count(LB);
  constexpr int kNC = cart_count(LC);
  constexpr int kND = cart_count(LD);
  constexpr int kNAB = kNA * kNB;
  constexpr int kNCD = kNC * kND;
  constexpr int kNAC = kNA * kNC;
  constexpr int kNAD = kNA * kND;
  constexpr int kNBC = kNB * kNC;
  constexpr int kNBD = kNB * kND;
  constexpr int kNTotal = kNAB * kNCD;
  constexpr int kRoots = (LA + LB + LC + LD) / 2 + 1;
  constexpr int kGSize = (LA + 1) * (LB + 1) * (LC + 1) * (LD + 1);
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  __shared__ double s_eri_lr_all[kSubwarpsPerBlock][kNTotal];
  __shared__ double s_G_all[kSubwarpsPerBlock][kRoots * 3 * kGSize];
  __shared__ double s_Qab_all[kSubwarpsPerBlock][kNAB];
  __shared__ double s_Qcd_all[kSubwarpsPerBlock][kNCD];
  __shared__ double s_roots_lr_all[kSubwarpsPerBlock][kRoots];
  __shared__ double s_weights_lr_all[kSubwarpsPerBlock][kRoots];

  const unsigned sw_local = threadIdx.x >> 3U;
  const unsigned slane = threadIdx.x & 7U;
  const unsigned sw_mask = 0xffU << ((threadIdx.x & 31U) & ~7U);
  double* s_eri_lr = s_eri_lr_all[sw_local];
  double* s_G = s_G_all[sw_local];
  double* s_Qab = s_Qab_all[sw_local];
  double* s_Qcd = s_Qcd_all[sw_local];
  double* s_roots_lr = s_roots_lr_all[sw_local];
  double* s_weights_lr = s_weights_lr_all[sw_local];

  const GeneratedShellPairStream& topo = *topology_ptr;
  const std::size_t stride = static_cast<std::size_t>(topo.batch_size) + 1U;
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t mat_size = n * n;
  const auto* density_bounds =
      reinterpret_cast<const ShellPairDensityBounds*>(topo.shell_pair_density_bounds);
  const unsigned spin_count = unrestricted ? 2U : 1U;
  const double prim_tol =
      !geometry_only && screening_tolerance > 0.0 ? screening_tolerance * 1e-6 : 0.0;
  const double omega2 = omega * omega;

  std::uint64_t total_bra = 0;
  for (std::int32_t s = 0; s < topo.batch_size; ++s) {
    total_bra += topo.pair_class_offsets[kBraClass * stride + s + 1] -
                 topo.pair_class_offsets[kBraClass * stride + s];
  }
  if (total_bra == 0) return;

  const std::uint32_t sw_id = blockIdx.x * kSubwarpsPerBlock + sw_local;
  const std::uint32_t num_sw = gridDim.x * kSubwarpsPerBlock;
  const std::uint32_t chunks_per_bra =
      (total_bra >= num_sw) ? 1U : ((total_bra * 4U >= num_sw) ? 4U : 16U);
  const std::uint64_t total_claims = total_bra * chunks_per_bra;

  for (std::uint64_t claim = sw_id; claim < total_claims; claim += num_sw) {
    const std::uint32_t bra_global = static_cast<std::uint32_t>(claim / chunks_per_bra);
    const std::uint32_t chunk_id = static_cast<std::uint32_t>(claim % chunks_per_bra);

    std::int32_t system = 0;
    std::uint32_t bra_local = bra_global;
    for (; system < topo.batch_size; ++system) {
      const std::uint32_t cnt = topo.pair_class_offsets[kBraClass * stride + system + 1] -
                                topo.pair_class_offsets[kBraClass * stride + system];
      if (bra_local < cnt) break;
      bra_local -= cnt;
    }
    if (system >= topo.batch_size) return;
    if (active != nullptr && active[system] == 0) continue;

    const std::uint32_t bra_begin = topo.pair_class_offsets[kBraClass * stride + system];
    const std::uint32_t ket_seg_begin = topo.pair_class_offsets[kKetClass * stride + system];
    const std::uint32_t ket_seg_end =
        kSameClass ? (ket_seg_begin + bra_local + 1U)
                   : topo.pair_class_offsets[kKetClass * stride + system + 1];
    const std::uint32_t ket_count = ket_seg_end - ket_seg_begin;
    const std::uint32_t chunk_len = (ket_count + chunks_per_bra - 1U) / chunks_per_bra;
    const std::uint32_t ket_begin = ket_seg_begin + chunk_id * chunk_len;
    const std::uint32_t ket_end = min(ket_seg_end, ket_begin + chunk_len);
    if (ket_begin >= ket_end) continue;

    const std::uint32_t bra_pair = topo.pair_order[bra_begin + bra_local];
    const double q_bra = topo.shell_pair_bounds[bra_pair];
    const double sys_d_max = geometry_only ? 1.0 : topo.system_density_bounds[system];
    if (screening_tolerance > 0.0) {
      const double q_ket0 = topo.shell_pair_bounds[topo.pair_order[ket_begin]];
      if (q_bra * q_ket0 < screening_tolerance ||
          q_bra * q_ket0 * sys_d_max < screening_tolerance) {
        continue;
      }
    }

    const std::int32_t raw_a = batch.shell_pair_first[bra_pair];
    const std::int32_t raw_b = batch.shell_pair_second[bra_pair];
    const bool bra_swap = batch.shell_angular[raw_a] < batch.shell_angular[raw_b];
    const std::int32_t sa = bra_swap ? raw_b : raw_a;
    const std::int32_t sb = bra_swap ? raw_a : raw_b;
    const std::int32_t atom_a = batch.shell_atoms[sa];
    const std::int32_t atom_b = batch.shell_atoms[sb];
    const double ax = batch.positions[atom_a * 3 + 0];
    const double ay = batch.positions[atom_a * 3 + 1];
    const double az = batch.positions[atom_a * 3 + 2];
    const double bx = batch.positions[atom_b * 3 + 0];
    const double by = batch.positions[atom_b * 3 + 1];
    const double bz = batch.positions[atom_b * 3 + 2];
    const double abx = bx - ax, aby = by - ay, abz = bz - az;

    const std::size_t sys_ao_begin = static_cast<std::size_t>(system) * n;
    const std::size_t phys_off = static_cast<std::size_t>(system) * mat_size;
    const std::size_t spin_off = static_cast<std::size_t>(system) * spin_count * mat_size;
    const std::size_t ao_a =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sa]) - sys_ao_begin;
    const std::size_t ao_b =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sb]) - sys_ao_begin;
    const std::int64_t pb_begin = batch.shell_pair_primitive_offsets[bra_pair];
    const std::int64_t pb_end = batch.shell_pair_primitive_offsets[bra_pair + 1];
    const double sym_ab = (sa == sb) ? 0.5 : 1.0;

    for (unsigned idx = slane; idx < kNAB; idx += 8U) {
      s_Qab[idx] = schwarz_bounds[phys_off + matrix_index(ao_a + idx / kNB, ao_b + idx % kNB, n)];
    }
    __syncwarp(sw_mask);

    for (std::uint32_t ket_pos = ket_begin; ket_pos < ket_end; ++ket_pos) {
      const std::uint32_t ket_pair = topo.pair_order[ket_pos];
      const double q_ket = topo.shell_pair_bounds[ket_pair];
      if (screening_tolerance > 0.0 && (q_bra * q_ket < screening_tolerance ||
                                        q_bra * q_ket * sys_d_max < screening_tolerance)) {
        break;
      }
      if (!rys_shell_quartet_survives(batch, bra_pair, ket_pair, screening_tolerance,
                                      topo.shell_pair_bounds, density_bounds, unrestricted, false,
                                      true, geometry_only)) {
        continue;
      }

      const std::int32_t raw_c = batch.shell_pair_first[ket_pair];
      const std::int32_t raw_d = batch.shell_pair_second[ket_pair];
      const bool ket_swap = batch.shell_angular[raw_c] < batch.shell_angular[raw_d];
      const std::int32_t sc = ket_swap ? raw_d : raw_c;
      const std::int32_t sd = ket_swap ? raw_c : raw_d;
      const std::int32_t atom_c = batch.shell_atoms[sc];
      const std::int32_t atom_d = batch.shell_atoms[sd];
      const double cx = batch.positions[atom_c * 3 + 0];
      const double cy = batch.positions[atom_c * 3 + 1];
      const double cz = batch.positions[atom_c * 3 + 2];
      const double dx = batch.positions[atom_d * 3 + 0];
      const double dy = batch.positions[atom_d * 3 + 1];
      const double dz = batch.positions[atom_d * 3 + 2];
      const double cdx = dx - cx, cdy = dy - cy, cdz = dz - cz;

      const std::size_t ao_c =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sc]) - sys_ao_begin;
      const std::size_t ao_d =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sd]) - sys_ao_begin;
      const std::int64_t pk_begin = batch.shell_pair_primitive_offsets[ket_pair];
      const std::int64_t pk_end = batch.shell_pair_primitive_offsets[ket_pair + 1];

      double sym = sym_ab;
      if (sc == sd) sym *= 0.5;
      if (bra_pair == ket_pair) sym *= 0.5;

      for (int m = static_cast<int>(slane); m < kNTotal; m += 8) s_eri_lr[m] = 0.0;
      for (unsigned idx = slane; idx < kNCD; idx += 8U) {
        s_Qcd[idx] = schwarz_bounds[phys_off + matrix_index(ao_c + idx / kND, ao_d + idx % kND, n)];
      }
      __syncwarp(sw_mask);

      for (std::int64_t pb = pb_begin; pb < pb_end; ++pb) {
        const PrimitivePairData bra = batch.shell_primitive_pairs[pb];
        const double p = bra.exponent_sum;
        const double inv_2p = 0.5 / p;
        const double pax = bra.product_center.x - ax;
        const double pay = bra.product_center.y - ay;
        const double paz = bra.product_center.z - az;

        for (std::int64_t pk = pk_begin; pk < pk_end; ++pk) {
          const PrimitivePairData ket = batch.shell_primitive_pairs[pk];
          const double q = ket.exponent_sum;
          const double inv_2q = 0.5 / q;
          const double pq_sum = p + q;
          const double inv_pq = 1.0 / pq_sum;
          const double rho = p * q * inv_pq;
          const double sqrt_theta = omega / sqrt(rho + omega2);
          const double prefactor = kTwoPi52 * bra.weighted_coefficient * ket.weighted_coefficient /
                                   (p * q * sqrt(pq_sum));
          if (fabs(prefactor * sqrt_theta) <= prim_tol) continue;

          const double pqx = bra.product_center.x - ket.product_center.x;
          const double pqy = bra.product_center.y - ket.product_center.y;
          const double pqz = bra.product_center.z - ket.product_center.z;
          const double arg = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

          if (slane == 0U) {
            direct_rys_tables::direct_rys_roots_lr<kRoots>(arg, rho, omega, s_roots_lr,
                                                           s_weights_lr);
          }
          __syncwarp(sw_mask);

          const double qcx = ket.product_center.x - cx;
          const double qcy = ket.product_center.y - cy;
          const double qcz = ket.product_center.z - cz;
          for (unsigned ax_i = slane; ax_i < static_cast<unsigned>(kRoots * 3); ax_i += 8U) {
            const int r = static_cast<int>(ax_i / 3U);
            const int axis = static_cast<int>(ax_i % 3U);
            const double t = s_roots_lr[r];
            const double t_over_sum = t * inv_pq;
            const double t_bra = t_over_sum * q;
            const double t_ket = t_over_sum * p;
            const double b10 = inv_2p * (1.0 - t_bra);
            const double b01 = inv_2q * (1.0 - t_ket);
            const double b00 = 0.5 * t_over_sum;
            double* dst = s_G + (r * 3 + axis) * kGSize;
            if (axis == 0) {
              fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pax - pqx * t_bra, qcx + pqx * t_ket, b10, b01,
                                               b00, abx, cdx, dst);
            } else if (axis == 1) {
              fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pay - pqy * t_bra, qcy + pqy * t_ket, b10, b01,
                                               b00, aby, cdy, dst);
            } else {
              fill_rys_1d_axis<LA, LB, LC, LD>(prefactor * s_weights_lr[r], paz - pqz * t_bra,
                                               qcz + pqz * t_ket, b10, b01, b00, abz, cdz, dst);
            }
          }
          __syncwarp(sw_mask);

          for (int m = static_cast<int>(slane); m < kNTotal; m += 8) {
            const int ab_idx = m / kNCD, cd_idx = m % kNCD;
            const int ia = ab_idx / kNB, ib = ab_idx % kNB;
            const int ic = cd_idx / kND, id = cd_idx % kND;
            const int gx_off = kCartLx[LA][ia] * kStrideA + kCartLx[LB][ib] * kStrideB +
                               kCartLx[LC][ic] * kStrideC + kCartLx[LD][id];
            const int gy_off = kCartLy[LA][ia] * kStrideA + kCartLy[LB][ib] * kStrideB +
                               kCartLy[LC][ic] * kStrideC + kCartLy[LD][id];
            const int gz_off = kCartLz[LA][ia] * kStrideA + kCartLz[LB][ib] * kStrideB +
                               kCartLz[LC][ic] * kStrideC + kCartLz[LD][id];
            double acc = 0.0;
#pragma unroll
            for (int r = 0; r < kRoots; ++r) {
              const double* gb = s_G + r * 3 * kGSize;
              acc += gb[gx_off] * gb[kGSize + gy_off] * gb[2 * kGSize + gz_off];
            }
            s_eri_lr[m] += acc;
          }
          __syncwarp(sw_mask);
        }
      }

      for (int m = static_cast<int>(slane); m < kNTotal; m += 8) {
        const int ab_idx = m / kNCD, cd_idx = m % kNCD;
        if (screening_tolerance > 0.0 && s_Qab[ab_idx] * s_Qcd[cd_idx] < screening_tolerance) {
          s_eri_lr[m] = 0.0;
        } else {
          const int ia = ab_idx / kNB, ib = ab_idx % kNB;
          const int ic = cd_idx / kND, id = cd_idx % kND;
          s_eri_lr[m] *=
              sym * kCartNorm[LA][ia] * kCartNorm[LB][ib] * kCartNorm[LC][ic] * kCartNorm[LD][id];
        }
      }
      __syncwarp(sw_mask);

      const bool half_k = (sym_k_flag != nullptr) && (*sym_k_flag == 0U);
      bool sym_rhf = half_k;
      const double* d0 = spin_density + spin_off;
      if (!half_k && !unrestricted && sym_k_flag == nullptr) {
        int local_sym = 1;
        for (unsigned idx = slane; idx < kNAC; idx += 8U) {
          const std::size_t r = ao_a + idx / kNC, c = ao_c + idx % kNC;
          if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
        }
        for (unsigned idx = slane; idx < kNAD; idx += 8U) {
          const std::size_t r = ao_a + idx / kND, c = ao_d + idx % kND;
          if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
        }
        for (unsigned idx = slane; idx < kNBC; idx += 8U) {
          const std::size_t r = ao_b + idx / kNC, c = ao_c + idx % kNC;
          if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
        }
        for (unsigned idx = slane; idx < kNBD; idx += 8U) {
          const std::size_t r = ao_b + idx / kND, c = ao_d + idx % kND;
          if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
        }
        sym_rhf = (__all_sync(sw_mask, local_sym) != 0);
      }
      if (sym_rhf) {
        double* kr_out = range_k_out + spin_off;
        constexpr unsigned kOffAD = kNAC;
        constexpr unsigned kOffBC = kNAC + kNAD;
        constexpr unsigned kOffBD = kNAC + kNAD + kNBC;
        constexpr unsigned kKTotal = kNAC + kNAD + kNBC + kNBD;
        for (unsigned idx = slane; idx < kKTotal; idx += 8U) {
          double sr = 0.0;
          std::size_t out_r = 0, out_c = 0;
          if (idx < kOffAD) {
            const int ia = static_cast<int>(idx / kNC), ic = static_cast<int>(idx % kNC);
            out_r = ao_a + ia;
            out_c = ao_c + ic;
            for (int ib = 0; ib < kNB; ++ib) {
              const std::size_t j = ao_b + ib;
              const int base = ((ia * kNB + ib) * kNC + ic) * kND;
              for (int id = 0; id < kND; ++id)
                sr += s_eri_lr[base + id] * d0[matrix_index(j, ao_d + id, n)];
            }
          } else if (idx < kOffBC) {
            const unsigned u = idx - kOffAD;
            const int ia = static_cast<int>(u / kND), id = static_cast<int>(u % kND);
            out_r = ao_a + ia;
            out_c = ao_d + id;
            for (int ib = 0; ib < kNB; ++ib) {
              const std::size_t j = ao_b + ib;
              const int ab_base = (ia * kNB + ib) * kNCD + id;
              for (int ic = 0; ic < kNC; ++ic)
                sr += s_eri_lr[ab_base + ic * kND] * d0[matrix_index(j, ao_c + ic, n)];
            }
          } else if (idx < kOffBD) {
            const unsigned u = idx - kOffBC;
            const int ib = static_cast<int>(u / kNC), ic = static_cast<int>(u % kNC);
            out_r = ao_b + ib;
            out_c = ao_c + ic;
            for (int ia = 0; ia < kNA; ++ia) {
              const std::size_t i = ao_a + ia;
              const int base = ((ia * kNB + ib) * kNC + ic) * kND;
              for (int id = 0; id < kND; ++id)
                sr += s_eri_lr[base + id] * d0[matrix_index(i, ao_d + id, n)];
            }
          } else {
            const unsigned u = idx - kOffBD;
            const int ib = static_cast<int>(u / kND), id = static_cast<int>(u % kND);
            out_r = ao_b + ib;
            out_c = ao_d + id;
            for (int ia = 0; ia < kNA; ++ia) {
              const std::size_t i = ao_a + ia;
              const int ab_base = (ia * kNB + ib) * kNCD + id;
              for (int ic = 0; ic < kNC; ++ic)
                sr += s_eri_lr[ab_base + ic * kND] * d0[matrix_index(i, ao_c + ic, n)];
            }
          }
          if (sr != 0.0) {
            if (half_k) {
              atomicAdd(kr_out + matrix_index(out_r, out_c, n), sr);
            } else if (out_r == out_c) {
              atomicAdd(kr_out + matrix_index(out_r, out_r, n), 2.0 * sr);
            } else {
              atomicAdd(kr_out + matrix_index(out_r, out_c, n), sr);
              atomicAdd(kr_out + matrix_index(out_c, out_r, n), sr);
            }
          }
        }
      } else {
        for (int m = static_cast<int>(slane); m < kNTotal; m += 8) {
          const double v = s_eri_lr[m];
          if (v != 0.0) {
            const int ab_idx = m / kNCD, cd_idx = m % kNCD;
            scatter_k_direct(n, mat_size, spin_off, unrestricted, spin_density, range_k_out,
                             ao_a + ab_idx / kNB, ao_b + ab_idx % kNB, ao_c + cd_idx / kND,
                             ao_d + cd_idx % kND, v);
          }
        }
      }
      __syncwarp(sw_mask);
    }
  }
}

/**
 * 32-thread warp-cooperative LR-only Rys K kernel (81 < kNTotal <= 360).
 *
 * Cuts SMEM in half compared to the fused value warp kernel so 4 warps/block
 * fit cleanly even up to kNTotal = 360.
 */
template <int LA, int LB, int LC, int LD, int kWarpsPerBlock>
__global__
__launch_bounds__(kWarpsPerBlock * 32, 16 / kWarpsPerBlock) void direct_rys_value_warp_lr_kernel(
    DeviceBatch batch, const GeneratedShellPairStream* topology_ptr, double screening_tolerance,
    const double* schwarz_bounds, bool unrestricted, const double* spin_density,
    const std::uint8_t* active, double* range_k_out, double omega, const std::uint32_t* sym_k_flag,
    bool geometry_only) {
  constexpr int kBraClass = LA * (LA + 1) / 2 + LB;
  constexpr int kKetClass = LC * (LC + 1) / 2 + LD;
  constexpr bool kSameClass = (kBraClass == kKetClass);
  constexpr int kNA = cart_count(LA);
  constexpr int kNB = cart_count(LB);
  constexpr int kNC = cart_count(LC);
  constexpr int kND = cart_count(LD);
  constexpr int kNAB = kNA * kNB;
  constexpr int kNCD = kNC * kND;
  constexpr int kNAC = kNA * kNC;
  constexpr int kNAD = kNA * kND;
  constexpr int kNBC = kNB * kNC;
  constexpr int kNBD = kNB * kND;
  constexpr int kNTotal = kNAB * kNCD;
  constexpr int kRoots = (LA + LB + LC + LD) / 2 + 1;
  constexpr int kGSize = (LA + 1) * (LB + 1) * (LC + 1) * (LD + 1);
  constexpr int kRootBatch =
      (kRoots * kGSize <= 192) ? kRoots : ((192 / kGSize >= 1) ? (192 / kGSize) : 1);
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  __shared__ double s_eri_lr_all[kWarpsPerBlock][kNTotal];
  __shared__ double s_G_all[kWarpsPerBlock][kRootBatch * 3 * kGSize];
  __shared__ double s_Qab_all[kWarpsPerBlock][kNAB];
  __shared__ double s_Qcd_all[kWarpsPerBlock][kNCD];
  __shared__ double s_roots_lr_all[kWarpsPerBlock][kRoots];
  __shared__ double s_weights_lr_all[kWarpsPerBlock][kRoots];

  const unsigned warp = threadIdx.x >> 5U;
  const unsigned lane = threadIdx.x & 31U;
  double* s_eri_lr = s_eri_lr_all[warp];
  double* s_G = s_G_all[warp];
  double* s_Qab = s_Qab_all[warp];
  double* s_Qcd = s_Qcd_all[warp];
  double* s_roots_lr = s_roots_lr_all[warp];
  double* s_weights_lr = s_weights_lr_all[warp];

  const GeneratedShellPairStream& topo = *topology_ptr;
  const std::size_t stride = static_cast<std::size_t>(topo.batch_size) + 1U;
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t mat_size = n * n;
  const auto* density_bounds =
      reinterpret_cast<const ShellPairDensityBounds*>(topo.shell_pair_density_bounds);
  const unsigned spin_count = unrestricted ? 2U : 1U;
  const double prim_tol =
      !geometry_only && screening_tolerance > 0.0 ? screening_tolerance * 1e-6 : 0.0;
  const double omega2 = omega * omega;

  std::uint64_t total_bra = 0;
  for (std::int32_t s = 0; s < topo.batch_size; ++s) {
    total_bra += topo.pair_class_offsets[kBraClass * stride + s + 1] -
                 topo.pair_class_offsets[kBraClass * stride + s];
  }
  if (total_bra == 0) return;

  const std::uint32_t warp_id = blockIdx.x * kWarpsPerBlock + warp;
  const std::uint32_t num_warps = gridDim.x * kWarpsPerBlock;
  const std::uint32_t chunks_per_bra =
      (total_bra >= num_warps) ? 1U : ((total_bra * 4U >= num_warps) ? 4U : 16U);
  const std::uint64_t total_claims = total_bra * chunks_per_bra;

  for (std::uint64_t claim = warp_id; claim < total_claims; claim += num_warps) {
    const std::uint32_t bra_global = static_cast<std::uint32_t>(claim / chunks_per_bra);
    const std::uint32_t chunk_id = static_cast<std::uint32_t>(claim % chunks_per_bra);

    std::int32_t system = 0;
    std::uint32_t bra_local = bra_global;
    for (; system < topo.batch_size; ++system) {
      const std::uint32_t cnt = topo.pair_class_offsets[kBraClass * stride + system + 1] -
                                topo.pair_class_offsets[kBraClass * stride + system];
      if (bra_local < cnt) break;
      bra_local -= cnt;
    }
    if (system >= topo.batch_size) return;
    if (active != nullptr && active[system] == 0) continue;

    const std::uint32_t bra_begin = topo.pair_class_offsets[kBraClass * stride + system];
    const std::uint32_t ket_seg_begin = topo.pair_class_offsets[kKetClass * stride + system];
    const std::uint32_t ket_seg_end =
        kSameClass ? (ket_seg_begin + bra_local + 1U)
                   : topo.pair_class_offsets[kKetClass * stride + system + 1];
    const std::uint32_t ket_count = ket_seg_end - ket_seg_begin;
    const std::uint32_t chunk_len = (ket_count + chunks_per_bra - 1U) / chunks_per_bra;
    const std::uint32_t ket_begin = ket_seg_begin + chunk_id * chunk_len;
    const std::uint32_t ket_end = min(ket_seg_end, ket_begin + chunk_len);
    if (ket_begin >= ket_end) continue;

    const std::uint32_t bra_pair = topo.pair_order[bra_begin + bra_local];
    const double q_bra = topo.shell_pair_bounds[bra_pair];
    const double sys_d_max = geometry_only ? 1.0 : topo.system_density_bounds[system];
    if (screening_tolerance > 0.0) {
      const double q_ket0 = topo.shell_pair_bounds[topo.pair_order[ket_begin]];
      if (q_bra * q_ket0 < screening_tolerance ||
          q_bra * q_ket0 * sys_d_max < screening_tolerance) {
        continue;
      }
    }

    const std::int32_t raw_a = batch.shell_pair_first[bra_pair];
    const std::int32_t raw_b = batch.shell_pair_second[bra_pair];
    const bool bra_swap = batch.shell_angular[raw_a] < batch.shell_angular[raw_b];
    const std::int32_t sa = bra_swap ? raw_b : raw_a;
    const std::int32_t sb = bra_swap ? raw_a : raw_b;
    const std::int32_t atom_a = batch.shell_atoms[sa];
    const std::int32_t atom_b = batch.shell_atoms[sb];
    const double ax = batch.positions[atom_a * 3 + 0];
    const double ay = batch.positions[atom_a * 3 + 1];
    const double az = batch.positions[atom_a * 3 + 2];
    const double bx = batch.positions[atom_b * 3 + 0];
    const double by = batch.positions[atom_b * 3 + 1];
    const double bz = batch.positions[atom_b * 3 + 2];
    const double abx = bx - ax, aby = by - ay, abz = bz - az;

    const std::size_t sys_ao_begin = static_cast<std::size_t>(system) * n;
    const std::size_t phys_off = static_cast<std::size_t>(system) * mat_size;
    const std::size_t spin_off = static_cast<std::size_t>(system) * spin_count * mat_size;
    const std::size_t ao_a =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sa]) - sys_ao_begin;
    const std::size_t ao_b =
        static_cast<std::size_t>(batch.shell_direct_ao_offsets[sb]) - sys_ao_begin;
    const std::int64_t pb_begin = batch.shell_pair_primitive_offsets[bra_pair];
    const std::int64_t pb_end = batch.shell_pair_primitive_offsets[bra_pair + 1];
    const double sym_ab = (sa == sb) ? 0.5 : 1.0;

    for (unsigned idx = lane; idx < kNAB; idx += 32U) {
      s_Qab[idx] = schwarz_bounds[phys_off + matrix_index(ao_a + idx / kNB, ao_b + idx % kNB, n)];
    }
    __syncwarp();

    for (std::uint32_t ket_pos = ket_begin; ket_pos < ket_end; ++ket_pos) {
      const std::uint32_t ket_pair = topo.pair_order[ket_pos];
      const double q_ket = topo.shell_pair_bounds[ket_pair];
      if (screening_tolerance > 0.0 && (q_bra * q_ket < screening_tolerance ||
                                        q_bra * q_ket * sys_d_max < screening_tolerance)) {
        break;
      }
      if (!rys_shell_quartet_survives(batch, bra_pair, ket_pair, screening_tolerance,
                                      topo.shell_pair_bounds, density_bounds, unrestricted, false,
                                      true, geometry_only)) {
        continue;
      }

      const std::int32_t raw_c = batch.shell_pair_first[ket_pair];
      const std::int32_t raw_d = batch.shell_pair_second[ket_pair];
      const bool ket_swap = batch.shell_angular[raw_c] < batch.shell_angular[raw_d];
      const std::int32_t sc = ket_swap ? raw_d : raw_c;
      const std::int32_t sd = ket_swap ? raw_c : raw_d;
      const std::int32_t atom_c = batch.shell_atoms[sc];
      const std::int32_t atom_d = batch.shell_atoms[sd];
      const double cx = batch.positions[atom_c * 3 + 0];
      const double cy = batch.positions[atom_c * 3 + 1];
      const double cz = batch.positions[atom_c * 3 + 2];
      const double dx = batch.positions[atom_d * 3 + 0];
      const double dy = batch.positions[atom_d * 3 + 1];
      const double dz = batch.positions[atom_d * 3 + 2];
      const double cdx = dx - cx, cdy = dy - cy, cdz = dz - cz;

      const std::size_t ao_c =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sc]) - sys_ao_begin;
      const std::size_t ao_d =
          static_cast<std::size_t>(batch.shell_direct_ao_offsets[sd]) - sys_ao_begin;
      const std::int64_t pk_begin = batch.shell_pair_primitive_offsets[ket_pair];
      const std::int64_t pk_end = batch.shell_pair_primitive_offsets[ket_pair + 1];

      double sym = sym_ab;
      if (sc == sd) sym *= 0.5;
      if (bra_pair == ket_pair) sym *= 0.5;

      for (int m = static_cast<int>(lane); m < kNTotal; m += 32) s_eri_lr[m] = 0.0;
      for (unsigned idx = lane; idx < kNCD; idx += 32U) {
        s_Qcd[idx] = schwarz_bounds[phys_off + matrix_index(ao_c + idx / kND, ao_d + idx % kND, n)];
      }
      __syncwarp();

      for (std::int64_t pb = pb_begin; pb < pb_end; ++pb) {
        const PrimitivePairData bra = batch.shell_primitive_pairs[pb];
        const double p = bra.exponent_sum;
        const double inv_2p = 0.5 / p;
        const double pax = bra.product_center.x - ax;
        const double pay = bra.product_center.y - ay;
        const double paz = bra.product_center.z - az;

        for (std::int64_t pk = pk_begin; pk < pk_end; ++pk) {
          const PrimitivePairData ket = batch.shell_primitive_pairs[pk];
          const double q = ket.exponent_sum;
          const double inv_2q = 0.5 / q;
          const double pq_sum = p + q;
          const double inv_pq = 1.0 / pq_sum;
          const double rho = p * q * inv_pq;
          const double sqrt_theta = omega / sqrt(rho + omega2);
          const double prefactor = kTwoPi52 * bra.weighted_coefficient * ket.weighted_coefficient /
                                   (p * q * sqrt(pq_sum));
          if (fabs(prefactor * sqrt_theta) <= prim_tol) continue;

          const double pqx = bra.product_center.x - ket.product_center.x;
          const double pqy = bra.product_center.y - ket.product_center.y;
          const double pqz = bra.product_center.z - ket.product_center.z;
          const double arg = rho * (pqx * pqx + pqy * pqy + pqz * pqz);

          if (lane == 0U) {
            direct_rys_tables::direct_rys_roots_lr<kRoots>(arg, rho, omega, s_roots_lr,
                                                           s_weights_lr);
          }
          __syncwarp();

          const double qcx = ket.product_center.x - cx;
          const double qcy = ket.product_center.y - cy;
          const double qcz = ket.product_center.z - cz;
          for (int r0 = 0; r0 < kRoots; r0 += kRootBatch) {
            const int r_cnt = min(kRootBatch, kRoots - r0);
            if (lane < static_cast<unsigned>(r_cnt * 3)) {
              const int rl = static_cast<int>(lane / 3U);
              const int axis = static_cast<int>(lane % 3U);
              const int r = r0 + rl;
              const double t = s_roots_lr[r];
              const double t_over_sum = t * inv_pq;
              const double t_bra = t_over_sum * q;
              const double t_ket = t_over_sum * p;
              const double b10 = inv_2p * (1.0 - t_bra);
              const double b01 = inv_2q * (1.0 - t_ket);
              const double b00 = 0.5 * t_over_sum;
              double* dst = s_G + (rl * 3 + axis) * kGSize;
              if (axis == 0) {
                fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pax - pqx * t_bra, qcx + pqx * t_ket, b10,
                                                 b01, b00, abx, cdx, dst);
              } else if (axis == 1) {
                fill_rys_1d_axis<LA, LB, LC, LD>(1.0, pay - pqy * t_bra, qcy + pqy * t_ket, b10,
                                                 b01, b00, aby, cdy, dst);
              } else {
                fill_rys_1d_axis<LA, LB, LC, LD>(prefactor * s_weights_lr[r], paz - pqz * t_bra,
                                                 qcz + pqz * t_ket, b10, b01, b00, abz, cdz, dst);
              }
            }
            __syncwarp();

            for (int m = static_cast<int>(lane); m < kNTotal; m += 32) {
              const int ab_idx = m / kNCD, cd_idx = m % kNCD;
              const int ia = ab_idx / kNB, ib = ab_idx % kNB;
              const int ic = cd_idx / kND, id = cd_idx % kND;
              const int gx_off = kCartLx[LA][ia] * kStrideA + kCartLx[LB][ib] * kStrideB +
                                 kCartLx[LC][ic] * kStrideC + kCartLx[LD][id];
              const int gy_off = kCartLy[LA][ia] * kStrideA + kCartLy[LB][ib] * kStrideB +
                                 kCartLy[LC][ic] * kStrideC + kCartLy[LD][id];
              const int gz_off = kCartLz[LA][ia] * kStrideA + kCartLz[LB][ib] * kStrideB +
                                 kCartLz[LC][ic] * kStrideC + kCartLz[LD][id];
              double acc = 0.0;
              for (int rl = 0; rl < r_cnt; ++rl) {
                const double* gb = s_G + rl * 3 * kGSize;
                acc += gb[gx_off] * gb[kGSize + gy_off] * gb[2 * kGSize + gz_off];
              }
              s_eri_lr[m] += acc;
            }
            __syncwarp();
          }
        }
      }

      for (int m = static_cast<int>(lane); m < kNTotal; m += 32) {
        const int ab_idx = m / kNCD, cd_idx = m % kNCD;
        if (screening_tolerance > 0.0 && s_Qab[ab_idx] * s_Qcd[cd_idx] < screening_tolerance) {
          s_eri_lr[m] = 0.0;
        } else {
          const int ia = ab_idx / kNB, ib = ab_idx % kNB;
          const int ic = cd_idx / kND, id = cd_idx % kND;
          s_eri_lr[m] *=
              sym * kCartNorm[LA][ia] * kCartNorm[LB][ib] * kCartNorm[LC][ic] * kCartNorm[LD][id];
        }
      }
      __syncwarp();

      const bool half_k = (sym_k_flag != nullptr) && (*sym_k_flag == 0U);
      bool sym_rhf = half_k;
      const double* d0 = spin_density + spin_off;
      if (!half_k && !unrestricted && sym_k_flag == nullptr) {
        int local_sym = 1;
        for (unsigned idx = lane; idx < kNAC; idx += 32U) {
          const std::size_t r = ao_a + idx / kNC, c = ao_c + idx % kNC;
          if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
        }
        for (unsigned idx = lane; idx < kNAD; idx += 32U) {
          const std::size_t r = ao_a + idx / kND, c = ao_d + idx % kND;
          if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
        }
        for (unsigned idx = lane; idx < kNBC; idx += 32U) {
          const std::size_t r = ao_b + idx / kNC, c = ao_c + idx % kNC;
          if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
        }
        for (unsigned idx = lane; idx < kNBD; idx += 32U) {
          const std::size_t r = ao_b + idx / kND, c = ao_d + idx % kND;
          if (d0[matrix_index(r, c, n)] != d0[matrix_index(c, r, n)]) local_sym = 0;
        }
        sym_rhf = (__all_sync(0xffffffffU, local_sym) != 0);
      }
      if (sym_rhf) {
        double* kr_out = range_k_out + spin_off;
        constexpr unsigned kOffAD = kNAC;
        constexpr unsigned kOffBC = kNAC + kNAD;
        constexpr unsigned kOffBD = kNAC + kNAD + kNBC;
        constexpr unsigned kKTotal = kNAC + kNAD + kNBC + kNBD;
        for (unsigned idx = lane; idx < kKTotal; idx += 32U) {
          double sr = 0.0;
          std::size_t out_r = 0, out_c = 0;
          if (idx < kOffAD) {
            const int ia = static_cast<int>(idx / kNC), ic = static_cast<int>(idx % kNC);
            out_r = ao_a + ia;
            out_c = ao_c + ic;
            for (int ib = 0; ib < kNB; ++ib) {
              const std::size_t j = ao_b + ib;
              const int base = ((ia * kNB + ib) * kNC + ic) * kND;
              for (int id = 0; id < kND; ++id)
                sr += s_eri_lr[base + id] * d0[matrix_index(j, ao_d + id, n)];
            }
          } else if (idx < kOffBC) {
            const unsigned u = idx - kOffAD;
            const int ia = static_cast<int>(u / kND), id = static_cast<int>(u % kND);
            out_r = ao_a + ia;
            out_c = ao_d + id;
            for (int ib = 0; ib < kNB; ++ib) {
              const std::size_t j = ao_b + ib;
              const int ab_base = (ia * kNB + ib) * kNCD + id;
              for (int ic = 0; ic < kNC; ++ic)
                sr += s_eri_lr[ab_base + ic * kND] * d0[matrix_index(j, ao_c + ic, n)];
            }
          } else if (idx < kOffBD) {
            const unsigned u = idx - kOffBC;
            const int ib = static_cast<int>(u / kNC), ic = static_cast<int>(u % kNC);
            out_r = ao_b + ib;
            out_c = ao_c + ic;
            for (int ia = 0; ia < kNA; ++ia) {
              const std::size_t i = ao_a + ia;
              const int base = ((ia * kNB + ib) * kNC + ic) * kND;
              for (int id = 0; id < kND; ++id)
                sr += s_eri_lr[base + id] * d0[matrix_index(i, ao_d + id, n)];
            }
          } else {
            const unsigned u = idx - kOffBD;
            const int ib = static_cast<int>(u / kND), id = static_cast<int>(u % kND);
            out_r = ao_b + ib;
            out_c = ao_d + id;
            for (int ia = 0; ia < kNA; ++ia) {
              const std::size_t i = ao_a + ia;
              const int ab_base = (ia * kNB + ib) * kNCD + id;
              for (int ic = 0; ic < kNC; ++ic)
                sr += s_eri_lr[ab_base + ic * kND] * d0[matrix_index(i, ao_c + ic, n)];
            }
          }
          if (sr != 0.0) {
            if (half_k) {
              atomicAdd(kr_out + matrix_index(out_r, out_c, n), sr);
            } else if (out_r == out_c) {
              atomicAdd(kr_out + matrix_index(out_r, out_r, n), 2.0 * sr);
            } else {
              atomicAdd(kr_out + matrix_index(out_r, out_c, n), sr);
              atomicAdd(kr_out + matrix_index(out_c, out_r, n), sr);
            }
          }
        }
      } else {
        for (int m = static_cast<int>(lane); m < kNTotal; m += 32) {
          const double v = s_eri_lr[m];
          if (v != 0.0) {
            const int ab_idx = m / kNCD, cd_idx = m % kNCD;
            scatter_k_direct(n, mat_size, spin_off, unrestricted, spin_density, range_k_out,
                             ao_a + ab_idx / kNB, ao_b + ab_idx % kNB, ao_c + cd_idx / kND,
                             ao_d + cd_idx % kND, v);
          }
        }
      }
      __syncwarp();
    }
  }
}

template <int LA, int LB, int LC, int LD>
cudaError_t launch_one_rys_value_class(const DirectRysValueLaunch& req, unsigned /*cls*/,
                                       bool half_scatter_j, const std::uint32_t* sym_k_flag,
                                       bool is_lr_only) {
  constexpr int kNTotal = cart_count(LA) * cart_count(LB) * cart_count(LC) * cart_count(LD);
  const unsigned raw_blocks = req.worker_blocks > 0U ? req.worker_blocks : 680U;
  if (is_lr_only) {
    if constexpr (kNTotal <= 16) {
      const unsigned blocks = raw_blocks < 680U ? raw_blocks : 680U;
      direct_rys_value_small_lr_kernel<LA, LB, LC, LD><<<blocks, kRysValueThreads, 0, req.stream>>>(
          req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
          req.spin_density, req.active, req.range_k_out, req.omega, sym_k_flag, req.geometry_only);
    } else if constexpr (kNTotal <= 81) {
      const unsigned blocks = (raw_blocks * 2U) < 1360U ? (raw_blocks * 2U) : 1360U;
      direct_rys_value_subwarp_lr_kernel<LA, LB, LC, LD, 8><<<blocks, 64U, 0, req.stream>>>(
          req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
          req.spin_density, req.active, req.range_k_out, req.omega, sym_k_flag, req.geometry_only);
    } else if constexpr (kNTotal <= 360) {
      const unsigned blocks = raw_blocks < 680U ? raw_blocks : 680U;
      direct_rys_value_warp_lr_kernel<LA, LB, LC, LD, 4><<<blocks, 128U, 0, req.stream>>>(
          req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
          req.spin_density, req.active, req.range_k_out, req.omega, sym_k_flag, req.geometry_only);
    } else {
      const unsigned blocks = raw_blocks < 680U ? raw_blocks : 680U;
      direct_rys_value_cta_kernel<LA, LB, LC, LD><<<blocks, kRysValueThreads, 0, req.stream>>>(
          req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
          req.total_density, req.spin_density, req.active, req.coulomb_out, req.full_k_out,
          req.range_k_out, req.range_op, req.omega, half_scatter_j, sym_k_flag, req.geometry_only);
    }
    return cudaGetLastError();
  }
  if constexpr (kNTotal <= 16) {
    const unsigned blocks = raw_blocks < 680U ? raw_blocks : 680U;
    direct_rys_value_small_kernel<LA, LB, LC, LD><<<blocks, kRysValueThreads, 0, req.stream>>>(
        req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
        req.total_density, req.spin_density, req.active, req.coulomb_out, req.full_k_out,
        req.range_k_out, req.range_op, req.omega, half_scatter_j, sym_k_flag);
  } else if constexpr (kNTotal <= 81) {
    const unsigned blocks = (raw_blocks * 2U) < 1360U ? (raw_blocks * 2U) : 1360U;
    direct_rys_value_subwarp_kernel<LA, LB, LC, LD, 8><<<blocks, 64U, 0, req.stream>>>(
        req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
        req.total_density, req.spin_density, req.active, req.coulomb_out, req.full_k_out,
        req.range_k_out, req.range_op, req.omega, half_scatter_j, sym_k_flag);
  } else if constexpr (kNTotal <= 180) {
    const unsigned blocks = raw_blocks < 680U ? raw_blocks : 680U;
    direct_rys_value_warp_kernel<LA, LB, LC, LD, 4><<<blocks, 128U, 0, req.stream>>>(
        req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
        req.total_density, req.spin_density, req.active, req.coulomb_out, req.full_k_out,
        req.range_k_out, req.range_op, req.omega, half_scatter_j, sym_k_flag);
  } else if constexpr (kNTotal <= 360) {
    const unsigned blocks = raw_blocks < 1360U ? raw_blocks : 1360U;
    direct_rys_value_warp_kernel<LA, LB, LC, LD, 2><<<blocks, 64U, 0, req.stream>>>(
        req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
        req.total_density, req.spin_density, req.active, req.coulomb_out, req.full_k_out,
        req.range_k_out, req.range_op, req.omega, half_scatter_j, sym_k_flag);
  } else {
    const unsigned blocks = raw_blocks < 680U ? raw_blocks : 680U;
    direct_rys_value_cta_kernel<LA, LB, LC, LD><<<blocks, kRysValueThreads, 0, req.stream>>>(
        req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
        req.total_density, req.spin_density, req.active, req.coulomb_out, req.full_k_out,
        req.range_k_out, req.range_op, req.omega, half_scatter_j, sym_k_flag, false, nullptr);
  }
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_direct_rys_values(const DirectRysValueLaunch& req) {
  if (!req.topology || !req.schwarz_bounds) return cudaErrorInvalidValue;
  if (!req.coulomb_out && !req.full_k_out && !req.range_k_out) return cudaSuccess;

  const std::uint64_t active_mask = req.present_class_mask & ~req.skip_class_mask;
  if (active_mask == 0ULL) return cudaSuccess;
  cudaError_t err = cudaSuccess;

  const bool is_lr_only = (req.coulomb_out == nullptr) && (req.full_k_out == nullptr) &&
                          (req.range_k_out != nullptr) &&
                          (req.range_op == DirectCoulombRange::Long);

  if (req.geometry_only && (!is_lr_only || req.unrestricted || req.batch.batch_size != 1 ||
                            req.batch.direct_maximum_shell_angular > 2U))
    return cudaErrorInvalidValue;

  // When this Rys launch owns all active classes (skip_class_mask == 0),
  // use half-scatter (1 atomicAdd instead of 2) + 5 us post-symmetrization!
  const bool half_scatter_j = (req.skip_class_mask == 0ULL) && (req.coulomb_out != nullptr);
  const bool check_sym_k = (req.skip_class_mask == 0ULL) && !req.unrestricted &&
                           (req.full_k_out != nullptr || req.range_k_out != nullptr) &&
                           (req.class_heads != nullptr) && (req.spin_density != nullptr);
  const std::uint32_t* sym_k_flag = check_sym_k ? req.class_heads : nullptr;
  if (check_sym_k) {
    err = cudaMemsetAsync(req.class_heads, 0, sizeof(std::uint32_t), req.stream);
    if (err != cudaSuccess) return err;
    const std::size_t n = static_cast<std::size_t>(req.batch.direct_nbf);
    if (n > 1U) {
      const std::size_t tri = static_cast<std::size_t>(req.batch.batch_size) * n * (n - 1U) / 2U;
      const std::size_t need_blocks = (tri + 127U) / 128U;
      const unsigned sym_blocks = static_cast<unsigned>(need_blocks < 256U ? need_blocks : 256U);
      if (sym_blocks > 0U) {
        direct_rys_check_density_symmetric_kernel<<<sym_blocks, 128U, 0, req.stream>>>(
            req.batch.batch_size, n, req.spin_density, req.active, req.class_heads);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
      }
    }
  }

#define LAUNCH_RYS_CLASS(CLS, LA, LB, LC, LD)                                                \
  do {                                                                                       \
    if (active_mask & (std::uint64_t{1} << (CLS))) {                                         \
      err = launch_one_rys_value_class<LA, LB, LC, LD>(req, CLS, half_scatter_j, sym_k_flag, \
                                                       is_lr_only);                          \
      if (err != cudaSuccess) return err;                                                    \
      if (req.diagnostic_launched_classes)                                                   \
        *req.diagnostic_launched_classes |= std::uint64_t{1} << (CLS);                       \
    }                                                                                        \
  } while (0)

  // All 55 canonical s/p/d/f quartet classes (triangular bra_pair >= ket_pair).
  // Pair classes: 0:ss 1:ps 2:pp 3:ds 4:dp 5:dd 6:fs 7:fp 8:fd 9:ff
  LAUNCH_RYS_CLASS(0, 0, 0, 0, 0);   // ss|ss
  LAUNCH_RYS_CLASS(1, 1, 0, 0, 0);   // ps|ss
  LAUNCH_RYS_CLASS(2, 1, 0, 1, 0);   // ps|ps
  LAUNCH_RYS_CLASS(3, 1, 1, 0, 0);   // pp|ss
  LAUNCH_RYS_CLASS(4, 1, 1, 1, 0);   // pp|ps
  LAUNCH_RYS_CLASS(5, 1, 1, 1, 1);   // pp|pp
  LAUNCH_RYS_CLASS(6, 2, 0, 0, 0);   // ds|ss
  LAUNCH_RYS_CLASS(7, 2, 0, 1, 0);   // ds|ps
  LAUNCH_RYS_CLASS(8, 2, 0, 1, 1);   // ds|pp
  LAUNCH_RYS_CLASS(9, 2, 0, 2, 0);   // ds|ds
  LAUNCH_RYS_CLASS(10, 2, 1, 0, 0);  // dp|ss
  LAUNCH_RYS_CLASS(11, 2, 1, 1, 0);  // dp|ps
  LAUNCH_RYS_CLASS(12, 2, 1, 1, 1);  // dp|pp
  LAUNCH_RYS_CLASS(13, 2, 1, 2, 0);  // dp|ds
  LAUNCH_RYS_CLASS(14, 2, 1, 2, 1);  // dp|dp
  LAUNCH_RYS_CLASS(15, 2, 2, 0, 0);  // dd|ss
  LAUNCH_RYS_CLASS(16, 2, 2, 1, 0);  // dd|ps
  LAUNCH_RYS_CLASS(17, 2, 2, 1, 1);  // dd|pp
  LAUNCH_RYS_CLASS(18, 2, 2, 2, 0);  // dd|ds
  LAUNCH_RYS_CLASS(19, 2, 2, 2, 1);  // dd|dp
  LAUNCH_RYS_CLASS(20, 2, 2, 2, 2);  // dd|dd
  // f-containing classes (21..54)
  LAUNCH_RYS_CLASS(21, 3, 0, 0, 0);  // fs|ss
  LAUNCH_RYS_CLASS(22, 3, 0, 1, 0);  // fs|ps
  LAUNCH_RYS_CLASS(23, 3, 0, 1, 1);  // fs|pp
  LAUNCH_RYS_CLASS(24, 3, 0, 2, 0);  // fs|ds
  LAUNCH_RYS_CLASS(25, 3, 0, 2, 1);  // fs|dp
  LAUNCH_RYS_CLASS(26, 3, 0, 2, 2);  // fs|dd
  LAUNCH_RYS_CLASS(27, 3, 0, 3, 0);  // fs|fs
  LAUNCH_RYS_CLASS(28, 3, 1, 0, 0);  // fp|ss
  LAUNCH_RYS_CLASS(29, 3, 1, 1, 0);  // fp|ps
  LAUNCH_RYS_CLASS(30, 3, 1, 1, 1);  // fp|pp
  LAUNCH_RYS_CLASS(31, 3, 1, 2, 0);  // fp|ds
  LAUNCH_RYS_CLASS(32, 3, 1, 2, 1);  // fp|dp
  LAUNCH_RYS_CLASS(33, 3, 1, 2, 2);  // fp|dd
  LAUNCH_RYS_CLASS(34, 3, 1, 3, 0);  // fp|fs
  LAUNCH_RYS_CLASS(35, 3, 1, 3, 1);  // fp|fp
  LAUNCH_RYS_CLASS(36, 3, 2, 0, 0);  // fd|ss
  LAUNCH_RYS_CLASS(37, 3, 2, 1, 0);  // fd|ps
  LAUNCH_RYS_CLASS(38, 3, 2, 1, 1);  // fd|pp
  LAUNCH_RYS_CLASS(39, 3, 2, 2, 0);  // fd|ds
  LAUNCH_RYS_CLASS(40, 3, 2, 2, 1);  // fd|dp
  LAUNCH_RYS_CLASS(41, 3, 2, 2, 2);  // fd|dd
  LAUNCH_RYS_CLASS(42, 3, 2, 3, 0);  // fd|fs
  LAUNCH_RYS_CLASS(43, 3, 2, 3, 1);  // fd|fp
  LAUNCH_RYS_CLASS(44, 3, 2, 3, 2);  // fd|fd
  LAUNCH_RYS_CLASS(45, 3, 3, 0, 0);  // ff|ss
  LAUNCH_RYS_CLASS(46, 3, 3, 1, 0);  // ff|ps
  LAUNCH_RYS_CLASS(47, 3, 3, 1, 1);  // ff|pp
  LAUNCH_RYS_CLASS(48, 3, 3, 2, 0);  // ff|ds
  LAUNCH_RYS_CLASS(49, 3, 3, 2, 1);  // ff|dp
  LAUNCH_RYS_CLASS(50, 3, 3, 2, 2);  // ff|dd
  LAUNCH_RYS_CLASS(51, 3, 3, 3, 0);  // ff|fs
  LAUNCH_RYS_CLASS(52, 3, 3, 3, 1);  // ff|fp
  LAUNCH_RYS_CLASS(53, 3, 3, 3, 2);  // ff|fd
  LAUNCH_RYS_CLASS(54, 3, 3, 3, 3);  // ff|ff

#undef LAUNCH_RYS_CLASS

  // Fold half-scattered symmetric outputs in ~5 us (zero host sync).
  const std::size_t n = static_cast<std::size_t>(req.batch.direct_nbf);
  const std::size_t tri = static_cast<std::size_t>(req.batch.batch_size) * n * (n + 1U) / 2U;
  const std::size_t need_sym_blocks = (tri + 127U) / 128U;
  const unsigned sym_blocks =
      static_cast<unsigned>(need_sym_blocks < 256U ? need_sym_blocks : 256U);
  if (sym_blocks > 0U) {
    if (half_scatter_j) {
      direct_rys_symmetrize_matrix_kernel<<<sym_blocks, 128U, 0, req.stream>>>(
          req.batch.batch_size, n, req.coulomb_out, req.active, nullptr);
      err = cudaGetLastError();
      if (err != cudaSuccess) return err;
    }
    if (check_sym_k) {
      if (req.full_k_out != nullptr) {
        direct_rys_symmetrize_matrix_kernel<<<sym_blocks, 128U, 0, req.stream>>>(
            req.batch.batch_size, n, req.full_k_out, req.active, sym_k_flag);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
      }
      if (req.range_k_out != nullptr) {
        direct_rys_symmetrize_matrix_kernel<<<sym_blocks, 128U, 0, req.stream>>>(
            req.batch.batch_size, n, req.range_k_out, req.active, sym_k_flag);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
      }
    }
  }
  return cudaSuccess;
}

}  // namespace generativeqc::scf::cuda_execution
