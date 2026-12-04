#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "scf/cuda/direct_constants.hpp"
#include "scf/cuda/direct_queue_index.cuh"
#include "scf/cuda/direct_rys_derivatives.hpp"
#include "scf/cuda/direct_rys_tables.cuh"
#include "scf/cuda/direct_screening.cuh"
#include "scf/cuda/matrix_index.cuh"

namespace generativeqc::scf::cuda_execution {
namespace {

inline constexpr double kNegTwoPi52 = -34.986836655249725693499403766454;
inline constexpr unsigned kRysForceThreads = 128U;

__device__ __constant__ std::uint8_t kForceCartLx[4][10] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {2, 1, 1, 0, 0, 0, 0, 0, 0, 0},
    {3, 2, 2, 1, 1, 1, 0, 0, 0, 0},
};
__device__ __constant__ std::uint8_t kForceCartLy[4][10] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 1, 0, 2, 1, 0, 0, 0, 0, 0},
    {0, 1, 0, 2, 1, 0, 3, 2, 1, 0},
};
__device__ __constant__ std::uint8_t kForceCartLz[4][10] = {
    {0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 1, 0, 0, 0, 0, 0, 0, 0},
    {0, 0, 1, 0, 1, 2, 0, 0, 0, 0},
    {0, 0, 1, 0, 1, 2, 0, 1, 2, 3},
};
__device__ __constant__ double kForceCartNorm[4][10] = {
    {1.0},
    {1.0, 1.0, 1.0},
    {0.57735026918962576451, 1.0, 1.0, 0.57735026918962576451, 1.0, 0.57735026918962576451},
    {0.25819888974716112568, 0.57735026918962576451, 0.57735026918962576451, 0.57735026918962576451,
     1.0, 0.57735026918962576451, 0.25819888974716112568, 0.57735026918962576451,
     0.57735026918962576451, 0.25819888974716112568},
};

__host__ __device__ constexpr int force_cart_count(int l) { return (l + 1) * (l + 2) / 2; }

/** Fill 1D VRR + HRR value G0 and nuclear-derivative tables GA, GB, GC for one axis and root.
 *
 * Uses exact 1D nuclear derivative identities:
 *   GA(a,b,c,d) = 2*alpha * I(a+1,b,c,d) - a * I(a-1,b,c,d)
 *   GB(a,b,c,d) = 2*beta  * I(a,b+1,c,d) - b * I(a,b-1,c,d)
 *   GC(a,b,c,d) = 2*gamma * I(a,b,c+1,d) - c * I(a,b,c-1,d)
 * Center D is recovered by exact translational invariance -(fA + fB + fC).
 */
template <int LA, int LB, int LC, int LD>
__device__ __forceinline__ void fill_rys_1d_deriv_axis(
    double seed, double c0, double cp, double b10, double b01, double b00, double ab, double cd,
    double alpha2, double beta2, double gamma2, double* __restrict__ g0, double* __restrict__ ga,
    double* __restrict__ gb, double* __restrict__ gc) {
  constexpr int kMaxI = LA + LB + 1;
  constexpr int kMaxK = LC + LD + 1;
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  // Step 1: 2D-VRR for i in [0..LA+LB+1], k in [0..LC+LD+1] (<= 8x8 = 64 doubles).
  double v[(kMaxI + 1) * (kMaxK + 1)];
  v[0] = seed;
  v[1 * (kMaxK + 1) + 0] = c0 * v[0];
#pragma unroll
  for (int i = 2; i <= kMaxI; ++i) {
    v[i * (kMaxK + 1) + 0] = c0 * v[(i - 1) * (kMaxK + 1) + 0] +
                             static_cast<double>(i - 1) * b10 * v[(i - 2) * (kMaxK + 1) + 0];
  }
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

  // Step 2: Ket HRR for d in [0..LD], c in [0..LC+1], i in [0..kMaxI].
  constexpr int kHkStrideC = LD + 1;
  constexpr int kHkStrideI = (LC + 2) * (LD + 1);
  double hk[(kMaxI + 1) * kHkStrideI];
#pragma unroll
  for (int i = 0; i <= kMaxI; ++i) {
    double row[kMaxK + 1];
#pragma unroll
    for (int k = 0; k <= kMaxK; ++k) row[k] = v[i * (kMaxK + 1) + k];
#pragma unroll
    for (int c = 0; c <= LC + 1; ++c) hk[i * kHkStrideI + c * kHkStrideC + 0] = row[c];
#pragma unroll
    for (int d = 1; d <= LD; ++d) {
#pragma unroll
      for (int c = 0; c <= kMaxK - d; ++c) row[c] = row[c + 1] - cd * row[c];
#pragma unroll
      for (int c = 0; c <= LC + 1; ++c) hk[i * kHkStrideI + c * kHkStrideC + d] = row[c];
    }
  }

  // Step 3: Bra HRR + direct assembly of G0, GA, GB, GC.
  // Iterating c from 0..LC+1 allows GC(a,b,c-1,d) = gamma2*I(a,b,c,d) - (c-1)*G0(a,b,c-2,d)
  // without allocating any extra 4D buffer.
#pragma unroll
  for (int d = 0; d <= LD; ++d) {
#pragma unroll
    for (int c = 0; c <= LC + 1; ++c) {
      double prev[LA + 2];
      double curr[kMaxI + 1];
#pragma unroll
      for (int i = 0; i <= kMaxI; ++i) curr[i] = hk[i * kHkStrideI + c * kHkStrideC + d];
#pragma unroll
      for (int b = 0; b <= LB; ++b) {
        double next[kMaxI + 1];
        const int next_len = kMaxI - (b + 1);
#pragma unroll
        for (int a = 0; a <= next_len; ++a) next[a] = curr[a + 1] - ab * curr[a];

        if (c <= LC) {
          const int base_off = b * kStrideB + c * kStrideC + d;
#pragma unroll
          for (int a = 0; a <= LA; ++a) {
            const int off = a * kStrideA + base_off;
            g0[off] = curr[a];
            double da = alpha2 * curr[a + 1];
            if (a > 0) da -= static_cast<double>(a) * curr[a - 1];
            ga[off] = da;
            double db = beta2 * next[a];
            if (b > 0) db -= static_cast<double>(b) * prev[a];
            gb[off] = db;
          }
        }
        if (c >= 1) {
          const int prev_c = c - 1;
          const int gc_base = b * kStrideB + prev_c * kStrideC + d;
          const int g0_m2_base = (prev_c >= 1) ? (b * kStrideB + (prev_c - 1) * kStrideC + d) : 0;
#pragma unroll
          for (int a = 0; a <= LA; ++a) {
            double dc = gamma2 * curr[a];
            if (prev_c > 0) dc -= static_cast<double>(prev_c) * g0[a * kStrideA + g0_m2_base];
            gc[a * kStrideA + gc_base] = dc;
          }
        }
        if (b < LB) {
#pragma unroll
          for (int a = 0; a <= LA; ++a) prev[a] = curr[a];
#pragma unroll
          for (int a = 0; a <= next_len; ++a) curr[a] = next[a];
        }
      }
    }
  }
}

/** Scatter 3 independent center forces and recover center D by translation invariance. */
__device__ __forceinline__ void scatter_channel_forces(double* channel_out, std::int32_t atom_a,
                                                       std::int32_t atom_b, std::int32_t atom_c,
                                                       std::int32_t atom_d, const double (&f)[9]) {
  // Collapse identical atoms in registers before atomicAdd to minimize contention.
  const std::int32_t atoms[4] = {atom_a, atom_b, atom_c, atom_d};
  const double vec[4][3] = {
      {f[0], f[1], f[2]},
      {f[3], f[4], f[5]},
      {f[6], f[7], f[8]},
      {-(f[0] + f[3] + f[6]), -(f[1] + f[4] + f[7]), -(f[2] + f[5] + f[8])},
  };
  std::int32_t uniq[4];
  double acc[4][3]{};
  int nu = 0;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    int slot = -1;
    for (int u = 0; u < nu; ++u) {
      if (uniq[u] == atoms[c]) {
        slot = u;
        break;
      }
    }
    if (slot < 0) {
      slot = nu++;
      uniq[slot] = atoms[c];
    }
    acc[slot][0] += vec[c][0];
    acc[slot][1] += vec[c][1];
    acc[slot][2] += vec[c][2];
  }
  for (int u = 0; u < nu; ++u) {
    const std::size_t coord = static_cast<std::size_t>(uniq[u]) * 3U;
    if (acc[u][0] != 0.0) atomicAdd(channel_out + coord + 0U, acc[u][0]);
    if (acc[u][1] != 0.0) atomicAdd(channel_out + coord + 1U, acc[u][1]);
    if (acc[u][2] != 0.0) atomicAdd(channel_out + coord + 2U, acc[u][2]);
  }
}

/** Compute exact box-component J and K density weights (general symmetric or non-symmetric D).
 * Marked __noinline__ so this cold UHF/asymmetric path does not bloat registers in RHF kernels. */
static __device__ __noinline__ void eval_component_density_weights_global(
    std::size_t n, std::size_t mat_size, std::size_t spin_off, bool unrestricted,
    const double* spin_density, std::size_t i, std::size_t j, std::size_t k, std::size_t l,
    double sym_norm4, bool want_j, bool want_k, double& wj_base, double& wk_base) {
  wj_base = 0.0;
  wk_base = 0.0;
  const double* da = spin_density + spin_off;
  if (!unrestricted) {
    if (want_j) {
      const double sij = da[matrix_index(i, j, n)] + da[matrix_index(j, i, n)];
      const double skl = da[matrix_index(k, l, n)] + da[matrix_index(l, k, n)];
      // 0.5 * 8 * (0.5*sij) * (0.5*skl) = 1.0 * sij * skl
      wj_base = sym_norm4 * sij * skl;
    }
    if (want_k) {
      const double ik = da[matrix_index(i, k, n)], ki = da[matrix_index(k, i, n)];
      const double jl = da[matrix_index(j, l, n)], lj = da[matrix_index(l, j, n)];
      const double il = da[matrix_index(i, l, n)], li = da[matrix_index(l, i, n)];
      const double jk = da[matrix_index(j, k, n)], kj = da[matrix_index(k, j, n)];
      wk_base = sym_norm4 * (ik * jl + ki * lj + il * jk + li * kj);
    }
  } else {
    const double* db = da + mat_size;
    if (want_j) {
      const double sij = da[matrix_index(i, j, n)] + da[matrix_index(j, i, n)] +
                         db[matrix_index(i, j, n)] + db[matrix_index(j, i, n)];
      const double skl = da[matrix_index(k, l, n)] + da[matrix_index(l, k, n)] +
                         db[matrix_index(k, l, n)] + db[matrix_index(l, k, n)];
      wj_base = sym_norm4 * sij * skl;
    }
    if (want_k) {
      const double a_ik = da[matrix_index(i, k, n)], a_ki = da[matrix_index(k, i, n)];
      const double a_jl = da[matrix_index(j, l, n)], a_lj = da[matrix_index(l, j, n)];
      const double a_il = da[matrix_index(i, l, n)], a_li = da[matrix_index(l, i, n)];
      const double a_jk = da[matrix_index(j, k, n)], a_kj = da[matrix_index(k, j, n)];
      const double b_ik = db[matrix_index(i, k, n)], b_ki = db[matrix_index(k, i, n)];
      const double b_jl = db[matrix_index(j, l, n)], b_lj = db[matrix_index(l, j, n)];
      const double b_il = db[matrix_index(i, l, n)], b_li = db[matrix_index(l, i, n)];
      const double b_jk = db[matrix_index(j, k, n)], b_kj = db[matrix_index(k, j, n)];
      wk_base = sym_norm4 * ((a_ik * a_jl + a_ki * a_lj + a_il * a_jk + a_li * a_kj) +
                             (b_ik * b_jl + b_ki * b_lj + b_il * b_jk + b_li * b_kj));
    }
  }
}

/**
 * Warp-per-bra Rys force kernel for small shell classes (N_AB * N_CD <= 16).
 * Zero-contention cyclic warp striding over descending Schwarz bra pairs and
 * 32-lane ket striding (no global atomicAdd on a shared queue cursor).
 */
template <int LA, int LB, int LC, int LD>
__global__ __launch_bounds__(kRysForceThreads, 4) void direct_rys_force_small_kernel(
    DeviceBatch batch, const GeneratedShellPairStream* topology_ptr, double screening_tolerance,
    const double* schwarz_bounds, bool unrestricted, const double* spin_density,
    const std::uint8_t* active, double* force_out, DirectRysForceMode mode, double cj, double ck,
    double long_ck, double omega) {
  constexpr int kBraClass = LA * (LA + 1) / 2 + LB;
  constexpr int kKetClass = LC * (LC + 1) / 2 + LD;
  constexpr bool kSameClass = (kBraClass == kKetClass);
  constexpr int kNA = force_cart_count(LA);
  constexpr int kNB = force_cart_count(LB);
  constexpr int kNC = force_cart_count(LC);
  constexpr int kND = force_cart_count(LD);
  constexpr int kRoots = (LA + LB + LC + LD + 1) / 2 + 1;
  constexpr int kGSize = (LA + 1) * (LB + 1) * (LC + 1) * (LD + 1);
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  const GeneratedShellPairStream& topo = *topology_ptr;
  const std::size_t stride = static_cast<std::size_t>(topo.batch_size) + 1U;
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t mat_size = n * n;
  const std::size_t coord_stride = static_cast<std::size_t>(batch.total_atoms) * 3U;
  const auto* density_bounds =
      reinterpret_cast<const ShellPairDensityBounds*>(topo.shell_pair_density_bounds);

  const bool want_j = (mode != DirectRysForceMode::LongRangeOnly) && (cj != 0.0);
  const bool want_k = (mode == DirectRysForceMode::LongRangeOnly) ? (long_ck != 0.0)
                      : (mode == DirectRysForceMode::FusedRsh)    ? (ck != 0.0 || long_ck != 0.0)
                                                                  : (ck != 0.0);
  const bool need_full = (mode != DirectRysForceMode::LongRangeOnly);
  const bool need_lr =
      (mode == DirectRysForceMode::LongRangeOnly || mode == DirectRysForceMode::FusedRsh) &&
      (ck != 0.0 || long_ck != 0.0);
  const double force_tol = fmin(screening_tolerance, kForceDensityProductScreeningTolerance);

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
      if (q_bra * q_ket0 * sys_d_max * sys_d_max < force_tol) continue;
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
            q_bra * q_first * sys_d_max < screening_tolerance ||
            q_bra * q_first * sys_d_max * sys_d_max < force_tol) {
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
        if (q_bra * q_ket * sys_d_max * sys_d_max < force_tol) continue;
      }

      const std::int32_t raw_c = batch.shell_pair_first[ket_pair];
      const std::int32_t raw_d = batch.shell_pair_second[ket_pair];
      const bool ket_swap = batch.shell_angular[raw_c] < batch.shell_angular[raw_d];
      const std::int32_t sc = ket_swap ? raw_d : raw_c;
      const std::int32_t sd = ket_swap ? raw_c : raw_d;
      const std::int32_t atom_c = batch.shell_atoms[sc];
      const std::int32_t atom_d = batch.shell_atoms[sd];
      // Exact translation invariance: 1-center quartet has identically zero gradient.
      if (atom_a == atom_b && atom_a == atom_c && atom_a == atom_d) continue;

      const bool exchange_only = !want_j;
      const bool coulomb_only = !want_k;
      const bool survived =
          unrestricted
              ? direct_shell_quartet_survives_screening<true, DirectScreeningPurpose::Force>(
                    batch, bra_pair, ket_pair, screening_tolerance, topo.shell_pair_bounds,
                    density_bounds, nullptr, exchange_only, coulomb_only)
              : direct_shell_quartet_survives_screening<false, DirectScreeningPurpose::Force>(
                    batch, bra_pair, ket_pair, screening_tolerance, topo.shell_pair_bounds,
                    density_bounds, nullptr, exchange_only, coulomb_only);
      if (!survived) continue;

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

      // Precompute box component J and K density weights once across all primitives/roots.
      constexpr int kNTotal = kNA * kNB * kNC * kND;
      double w_j[kNTotal];
      double w_k[kNTotal];
      bool any_nonzero = false;
      int m = 0;
      for (int ia = 0; ia < kNA; ++ia) {
        const std::size_t i = ao_a + ia;
        const double na = sym * kForceCartNorm[LA][ia];
        for (int ib = 0; ib < kNB; ++ib) {
          const std::size_t j = ao_b + ib;
          const double nab = na * kForceCartNorm[LB][ib];
          const double q_ij = schwarz_bounds[phys_off + matrix_index(i, j, n)];
          for (int ic = 0; ic < kNC; ++ic) {
            const std::size_t k = ao_c + ic;
            const double nabc = nab * kForceCartNorm[LC][ic];
            for (int id = 0; id < kND; ++id, ++m) {
              const std::size_t l = ao_d + id;
              if (screening_tolerance > 0.0 &&
                  q_ij * schwarz_bounds[phys_off + matrix_index(k, l, n)] < screening_tolerance) {
                w_j[m] = 0.0;
                w_k[m] = 0.0;
                continue;
              }
              double wjb = 0.0, wkb = 0.0;
              eval_component_density_weights_global(
                  n, mat_size, spin_off, unrestricted, spin_density, i, j, k, l,
                  nabc * kForceCartNorm[LD][id], want_j, want_k, wjb, wkb);
              w_j[m] = wjb;
              w_k[m] = wkb;
              if (wjb != 0.0 || wkb != 0.0) any_nonzero = true;
            }
          }
        }
      }
      if (!any_nonzero) continue;

      // Up to 3 output force channels (9 doubles each: fA[3], fB[3], fC[3]).
      double f_full_j[9]{};
      double f_full_k[9]{};
      double f_lr_k[9]{};

      for (std::int64_t pb = pb_begin; pb < pb_end; ++pb) {
        const PrimitivePairData bra = batch.shell_primitive_pairs[pb];
        const double p = bra.exponent_sum;
        const double inv_2p = 0.5 / p;
        const double alpha2 =
            2.0 * p * (bra_swap ? bra.second_product_scale : bra.first_product_scale);
        const double beta2 =
            2.0 * p * (bra_swap ? bra.first_product_scale : bra.second_product_scale);
        const double pax = bra.product_center.x - ax;
        const double pay = bra.product_center.y - ay;
        const double paz = bra.product_center.z - az;

        for (std::int64_t pk = pk_begin; pk < pk_end; ++pk) {
          const PrimitivePairData ket = batch.shell_primitive_pairs[pk];
          const double q = ket.exponent_sum;
          const double inv_2q = 0.5 / q;
          const double gamma2 =
              2.0 * q * (ket_swap ? ket.second_product_scale : ket.first_product_scale);
          const double pq_sum = p + q;
          const double inv_pq = 1.0 / pq_sum;
          const double rho = p * q * inv_pq;
          const double qcx = ket.product_center.x - cx;
          const double qcy = ket.product_center.y - cy;
          const double qcz = ket.product_center.z - cz;
          const double pqx = bra.product_center.x - ket.product_center.x;
          const double pqy = bra.product_center.y - ket.product_center.y;
          const double pqz = bra.product_center.z - ket.product_center.z;
          const double arg = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
          const double prefactor = kNegTwoPi52 * bra.weighted_coefficient *
                                   ket.weighted_coefficient / (p * q * sqrt(pq_sum));
          const double prim_tol = (screening_tolerance > 0.0) ? (screening_tolerance * 1e-6) : 0.0;
          const double eff_pref = (!need_full && need_lr)
                                      ? (prefactor * (omega / sqrt(rho + omega * omega)))
                                      : prefactor;
          if (fabs(eff_pref) <= prim_tol) continue;

          const bool lr_eq_full =
              need_lr && direct_rys_tables::direct_rys_lr_equals_full<kRoots>(arg, rho, omega);

          auto contract_roots = [&](const double* roots, const double* weights, bool acc_j,
                                    bool acc_fk, bool acc_lr) {
            double g0x[kGSize], gax[kGSize], gbx[kGSize], gcx[kGSize];
            double g0y[kGSize], gay[kGSize], gby[kGSize], gcy[kGSize];
            double g0z[kGSize], gaz[kGSize], gbz[kGSize], gcz[kGSize];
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
              fill_rys_1d_deriv_axis<LA, LB, LC, LD>(1.0, pax - pqx * t_bra, qcx + pqx * t_ket, b10,
                                                     b01, b00, abx, cdx, alpha2, beta2, gamma2, g0x,
                                                     gax, gbx, gcx);
              fill_rys_1d_deriv_axis<LA, LB, LC, LD>(1.0, pay - pqy * t_bra, qcy + pqy * t_ket, b10,
                                                     b01, b00, aby, cdy, alpha2, beta2, gamma2, g0y,
                                                     gay, gby, gcy);
              fill_rys_1d_deriv_axis<LA, LB, LC, LD>(w, paz - pqz * t_bra, qcz + pqz * t_ket, b10,
                                                     b01, b00, abz, cdz, alpha2, beta2, gamma2, g0z,
                                                     gaz, gbz, gcz);
              int idx = 0;
              for (int ia = 0; ia < kNA; ++ia) {
                const int xa = kForceCartLx[LA][ia], ya = kForceCartLy[LA][ia],
                          za = kForceCartLz[LA][ia];
                for (int ib = 0; ib < kNB; ++ib) {
                  const int xb = kForceCartLx[LB][ib], yb = kForceCartLy[LB][ib],
                            zb = kForceCartLz[LB][ib];
                  const int bx_o = xa * kStrideA + xb * kStrideB;
                  const int by_o = ya * kStrideA + yb * kStrideB;
                  const int bz_o = za * kStrideA + zb * kStrideB;
                  for (int ic = 0; ic < kNC; ++ic) {
                    const int xc = kForceCartLx[LC][ic], yc = kForceCartLy[LC][ic],
                              zc = kForceCartLz[LC][ic];
                    const int cx_o = bx_o + xc * kStrideC;
                    const int cy_o = by_o + yc * kStrideC;
                    const int cz_o = bz_o + zc * kStrideC;
                    for (int id = 0; id < kND; ++id, ++idx) {
                      const double wj_v = acc_j ? w_j[idx] : 0.0;
                      const double wk_v = (acc_fk || acc_lr) ? w_k[idx] : 0.0;
                      if (wj_v == 0.0 && wk_v == 0.0) continue;
                      const int ix = cx_o + kForceCartLx[LD][id];
                      const int iy = cy_o + kForceCartLy[LD][id];
                      const int iz = cz_o + kForceCartLz[LD][id];
                      const double gx = g0x[ix], gy = g0y[iy], gz = g0z[iz];
                      const double gyz = gy * gz, gxz = gx * gz, gxy = gx * gy;
                      const double d[9] = {gax[ix] * gyz, gay[iy] * gxz, gaz[iz] * gxy,
                                           gbx[ix] * gyz, gby[iy] * gxz, gbz[iz] * gxy,
                                           gcx[ix] * gyz, gcy[iy] * gxz, gcz[iz] * gxy};
                      if (wj_v != 0.0) {
#pragma unroll
                        for (int q9 = 0; q9 < 9; ++q9) f_full_j[q9] += wj_v * d[q9];
                      }
                      if (wk_v != 0.0) {
                        if (acc_fk) {
#pragma unroll
                          for (int q9 = 0; q9 < 9; ++q9) f_full_k[q9] += wk_v * d[q9];
                        }
                        if (acc_lr) {
#pragma unroll
                          for (int q9 = 0; q9 < 9; ++q9) f_lr_k[q9] += wk_v * d[q9];
                        }
                      }
                    }
                  }
                }
              }
            }
          };

          double roots[kRoots], weights[kRoots];
          if (need_full) {
            direct_rys_tables::direct_rys_roots<kRoots>(arg, roots, weights);
            contract_roots(roots, weights, want_j, want_k, need_lr && lr_eq_full);
          }
          if (need_lr && !(need_full && lr_eq_full)) {
            direct_rys_tables::direct_rys_roots_lr<kRoots>(arg, rho, omega, roots, weights);
            contract_roots(roots, weights, false, false, true);
          }
        }
      }

      // Publish channels according to mode.
      if (mode == DirectRysForceMode::FullCombined) {
        double f_tot[9];
#pragma unroll
        for (int q9 = 0; q9 < 9; ++q9) f_tot[q9] = cj * f_full_j[q9] + ck * f_full_k[q9];
        scatter_channel_forces(force_out, atom_a, atom_b, atom_c, atom_d, f_tot);
      } else if (mode == DirectRysForceMode::FullSeparate) {
        if (cj != 0.0) {
          double fj[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) fj[q9] = cj * f_full_j[q9];
          scatter_channel_forces(force_out, atom_a, atom_b, atom_c, atom_d, fj);
        }
        if (ck != 0.0) {
          double fk[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) fk[q9] = ck * f_full_k[q9];
          scatter_channel_forces(force_out + coord_stride, atom_a, atom_b, atom_c, atom_d, fk);
        }
      } else if (mode == DirectRysForceMode::LongRangeOnly) {
        if (long_ck != 0.0) {
          double flr[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) flr[q9] = long_ck * f_lr_k[q9];
          scatter_channel_forces(force_out, atom_a, atom_b, atom_c, atom_d, flr);
        }
      } else {
        // FusedRsh: [cj * J_full, ck * (K_full - K_lr), long_ck * K_lr]
        if (cj != 0.0) {
          double fj[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) fj[q9] = cj * f_full_j[q9];
          scatter_channel_forces(force_out, atom_a, atom_b, atom_c, atom_d, fj);
        }
        if (ck != 0.0) {
          double fsr[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) fsr[q9] = ck * (f_full_k[q9] - f_lr_k[q9]);
          scatter_channel_forces(force_out + coord_stride, atom_a, atom_b, atom_c, atom_d, fsr);
        }
        if (long_ck != 0.0) {
          double flr[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) flr[q9] = long_ck * f_lr_k[q9];
          scatter_channel_forces(force_out + 2U * coord_stride, atom_a, atom_b, atom_c, atom_d,
                                 flr);
        }
      }
    }
  }
}

/**
 * Warp-cooperative Rys force kernel for medium shell classes (16 < N_AB * N_CD <= 360).
 *
 * Each warp (32 threads) owns one bra pair (or ket chunk) independently:
 * - Zero __syncthreads() barriers (warp-local __syncwarp() only).
 * - Parallel Full (lane 0) and LR (lane 1) Rys root evaluation per primitive.
 * - Bra atom forces (atom_a, atom_b) accumulated across the entire ket sweep
 *   and flushed ONCE per bra pair; active-channel-only warp reduction.
 */
template <int LA, int LB, int LC, int LD, int kWarpsPerBlock>
__global__
__launch_bounds__(kWarpsPerBlock * 32, 16 / kWarpsPerBlock) void direct_rys_force_warp_kernel(
    DeviceBatch batch, const GeneratedShellPairStream* topology_ptr, double screening_tolerance,
    const double* schwarz_bounds, bool unrestricted, const double* spin_density,
    const std::uint8_t* active, double* force_out, DirectRysForceMode mode, double cj, double ck,
    double long_ck, double omega) {
  constexpr int kBraClass = LA * (LA + 1) / 2 + LB;
  constexpr int kKetClass = LC * (LC + 1) / 2 + LD;
  constexpr bool kSameClass = (kBraClass == kKetClass);
  constexpr int kNA = force_cart_count(LA);
  constexpr int kNB = force_cart_count(LB);
  constexpr int kNC = force_cart_count(LC);
  constexpr int kND = force_cart_count(LD);
  constexpr int kNAB = kNA * kNB;
  constexpr int kNCD = kNC * kND;
  constexpr int kNAC = kNA * kNC;
  constexpr int kNAD = kNA * kND;
  constexpr int kNBC = kNB * kNC;
  constexpr int kNBD = kNB * kND;
  constexpr int kNTotal = kNAB * kNCD;
  constexpr int kRoots = (LA + LB + LC + LD + 1) / 2 + 1;
  constexpr int kGSize = (LA + 1) * (LB + 1) * (LC + 1) * (LD + 1);
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  constexpr int kGCap = (kWarpsPerBlock == 4) ? 768 : 1536;
  constexpr int kRootBatch =
      (kRoots * 4 * 3 * kGSize <= kGCap)
          ? kRoots
          : ((kGCap / (4 * 3 * kGSize) >= 1) ? (kGCap / (4 * 3 * kGSize)) : 1);

  __shared__ double s_G0_all[kWarpsPerBlock][kRootBatch * 3 * kGSize];
  __shared__ double s_GA_all[kWarpsPerBlock][kRootBatch * 3 * kGSize];
  __shared__ double s_GB_all[kWarpsPerBlock][kRootBatch * 3 * kGSize];
  __shared__ double s_GC_all[kWarpsPerBlock][kRootBatch * 3 * kGSize];
  __shared__ double s_Dab_all[kWarpsPerBlock][kNAB];
  __shared__ double s_Dcd_all[kWarpsPerBlock][kNCD];
  __shared__ double s_Qab_all[kWarpsPerBlock][kNAB];
  __shared__ double s_Qcd_all[kWarpsPerBlock][kNCD];
  __shared__ double s_Dac_all[kWarpsPerBlock][kNAC];
  __shared__ double s_Dad_all[kWarpsPerBlock][kNAD];
  __shared__ double s_Dbc_all[kWarpsPerBlock][kNBC];
  __shared__ double s_Dbd_all[kWarpsPerBlock][kNBD];
  __shared__ double s_roots_full_all[kWarpsPerBlock][kRoots];
  __shared__ double s_weights_full_all[kWarpsPerBlock][kRoots];
  __shared__ double s_roots_lr_all[kWarpsPerBlock][kRoots];
  __shared__ double s_weights_lr_all[kWarpsPerBlock][kRoots];

  const unsigned warp = threadIdx.x >> 5U;
  const unsigned lane = threadIdx.x & 31U;
  double* s_G0 = s_G0_all[warp];
  double* s_GA = s_GA_all[warp];
  double* s_GB = s_GB_all[warp];
  double* s_GC = s_GC_all[warp];
  double* s_Dab = s_Dab_all[warp];
  double* s_Dcd = s_Dcd_all[warp];
  double* s_Qab = s_Qab_all[warp];
  double* s_Qcd = s_Qcd_all[warp];
  double* s_Dac = s_Dac_all[warp];
  double* s_Dad = s_Dad_all[warp];
  double* s_Dbc = s_Dbc_all[warp];
  double* s_Dbd = s_Dbd_all[warp];
  double* s_roots_full = s_roots_full_all[warp];
  double* s_weights_full = s_weights_full_all[warp];
  double* s_roots_lr = s_roots_lr_all[warp];
  double* s_weights_lr = s_weights_lr_all[warp];

  const GeneratedShellPairStream& topo = *topology_ptr;
  const std::size_t stride = static_cast<std::size_t>(topo.batch_size) + 1U;
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t mat_size = n * n;
  const std::size_t coord_stride = static_cast<std::size_t>(batch.total_atoms) * 3U;
  const auto* density_bounds =
      reinterpret_cast<const ShellPairDensityBounds*>(topo.shell_pair_density_bounds);

  const bool want_j = (mode != DirectRysForceMode::LongRangeOnly) && (cj != 0.0);
  const bool want_k = (mode == DirectRysForceMode::LongRangeOnly) ? (long_ck != 0.0)
                      : (mode == DirectRysForceMode::FusedRsh)    ? (ck != 0.0 || long_ck != 0.0)
                                                                  : (ck != 0.0);
  const bool need_full = (mode != DirectRysForceMode::LongRangeOnly);
  const bool need_lr =
      (mode == DirectRysForceMode::LongRangeOnly || mode == DirectRysForceMode::FusedRsh) &&
      (ck != 0.0 || long_ck != 0.0);
  const double force_tol = fmin(screening_tolerance, kForceDensityProductScreeningTolerance);
  const double prim_tol = (screening_tolerance > 0.0) ? (screening_tolerance * 1e-6) : 0.0;
  const unsigned spin_count = unrestricted ? 2U : 1U;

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
          q_bra * q_ket0 * sys_d_max < screening_tolerance ||
          q_bra * q_ket0 * sys_d_max * sys_d_max < force_tol) {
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
      const int ia = static_cast<int>(idx / kNB), ib = static_cast<int>(idx % kNB);
      const std::size_t i = ao_a + ia, j = ao_b + ib;
      s_Qab[idx] = schwarz_bounds[phys_off + matrix_index(i, j, n)];
      if (want_j) {
        const double* da = spin_density + spin_off;
        double sij = da[matrix_index(i, j, n)] + da[matrix_index(j, i, n)];
        if (unrestricted) {
          const double* db = da + mat_size;
          sij += db[matrix_index(i, j, n)] + db[matrix_index(j, i, n)];
        }
        s_Dab[idx] = kForceCartNorm[LA][ia] * kForceCartNorm[LB][ib] * sij;
      }
    }
    __syncwarp();

    // Accumulate bra atom_a and atom_b forces across the entire ket sweep (lane 0).
    double bra_fa_ch[3][3]{};
    double bra_fb_ch[3][3]{};

    for (std::uint32_t ket_pos = ket_begin; ket_pos < ket_end; ++ket_pos) {
      const std::uint32_t ket_pair = topo.pair_order[ket_pos];
      const double q_ket = topo.shell_pair_bounds[ket_pair];
      if (screening_tolerance > 0.0 &&
          (q_bra * q_ket < screening_tolerance || q_bra * q_ket * sys_d_max < screening_tolerance ||
           q_bra * q_ket * sys_d_max * sys_d_max < force_tol)) {
        break;
      }
      const std::int32_t raw_c = batch.shell_pair_first[ket_pair];
      const std::int32_t raw_d = batch.shell_pair_second[ket_pair];
      const bool ket_swap = batch.shell_angular[raw_c] < batch.shell_angular[raw_d];
      const std::int32_t sc = ket_swap ? raw_d : raw_c;
      const std::int32_t sd = ket_swap ? raw_c : raw_d;
      const std::int32_t atom_c = batch.shell_atoms[sc];
      const std::int32_t atom_d = batch.shell_atoms[sd];
      if (atom_a == atom_b && atom_a == atom_c && atom_a == atom_d) continue;

      const bool exchange_only = !want_j;
      const bool coulomb_only = !want_k;
      const bool survived =
          unrestricted
              ? direct_shell_quartet_survives_screening<true, DirectScreeningPurpose::Force>(
                    batch, bra_pair, ket_pair, screening_tolerance, topo.shell_pair_bounds,
                    density_bounds, nullptr, exchange_only, coulomb_only)
              : direct_shell_quartet_survives_screening<false, DirectScreeningPurpose::Force>(
                    batch, bra_pair, ket_pair, screening_tolerance, topo.shell_pair_bounds,
                    density_bounds, nullptr, exchange_only, coulomb_only);
      if (!survived) continue;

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

      for (unsigned idx = lane; idx < kNCD; idx += 32U) {
        const int ic = static_cast<int>(idx / kND), id = static_cast<int>(idx % kND);
        const std::size_t k = ao_c + ic, l = ao_d + id;
        s_Qcd[idx] = schwarz_bounds[phys_off + matrix_index(k, l, n)];
        if (want_j) {
          const double* da = spin_density + spin_off;
          double skl = da[matrix_index(k, l, n)] + da[matrix_index(l, k, n)];
          if (unrestricted) {
            const double* db = da + mat_size;
            skl += db[matrix_index(k, l, n)] + db[matrix_index(l, k, n)];
          }
          s_Dcd[idx] = sym * kForceCartNorm[LC][ic] * kForceCartNorm[LD][id] * skl;
        }
      }

      int local_sym = (want_k && !unrestricted) ? 1 : 0;
      if (want_k && !unrestricted) {
        const double* d0 = spin_density + spin_off;
        for (unsigned idx = lane; idx < kNAC; idx += 32U) {
          const int ia = static_cast<int>(idx / kNC), ic = static_cast<int>(idx % kNC);
          const double v1 = d0[matrix_index(ao_a + ia, ao_c + ic, n)];
          const double v2 = d0[matrix_index(ao_c + ic, ao_a + ia, n)];
          if (v1 != v2) local_sym = 0;
          s_Dac[idx] = (2.0 * sym) * kForceCartNorm[LA][ia] * kForceCartNorm[LC][ic] * v1;
        }
        for (unsigned idx = lane; idx < kNAD; idx += 32U) {
          const int ia = static_cast<int>(idx / kND), id = static_cast<int>(idx % kND);
          const double v1 = d0[matrix_index(ao_a + ia, ao_d + id, n)];
          const double v2 = d0[matrix_index(ao_d + id, ao_a + ia, n)];
          if (v1 != v2) local_sym = 0;
          s_Dad[idx] = (2.0 * sym) * kForceCartNorm[LA][ia] * kForceCartNorm[LD][id] * v1;
        }
        for (unsigned idx = lane; idx < kNBC; idx += 32U) {
          const int ib = static_cast<int>(idx / kNC), ic = static_cast<int>(idx % kNC);
          const double v1 = d0[matrix_index(ao_b + ib, ao_c + ic, n)];
          const double v2 = d0[matrix_index(ao_c + ic, ao_b + ib, n)];
          if (v1 != v2) local_sym = 0;
          s_Dbc[idx] = kForceCartNorm[LB][ib] * kForceCartNorm[LC][ic] * v1;
        }
        for (unsigned idx = lane; idx < kNBD; idx += 32U) {
          const int ib = static_cast<int>(idx / kND), id = static_cast<int>(idx % kND);
          const double v1 = d0[matrix_index(ao_b + ib, ao_d + id, n)];
          const double v2 = d0[matrix_index(ao_d + id, ao_b + ib, n)];
          if (v1 != v2) local_sym = 0;
          s_Dbd[idx] = kForceCartNorm[LB][ib] * kForceCartNorm[LD][id] * v1;
        }
      }
      __syncwarp();
      const bool sym_k_smem = want_k && (__all_sync(0xffffffffU, local_sym) != 0);

      double f_full_j[9]{};
      double f_full_k[9]{};
      double f_lr_k[9]{};

      for (std::int64_t pb = pb_begin; pb < pb_end; ++pb) {
        const PrimitivePairData bra = batch.shell_primitive_pairs[pb];
        const double p = bra.exponent_sum;
        const double inv_2p = 0.5 / p;
        const double alpha2 =
            2.0 * p * (bra_swap ? bra.second_product_scale : bra.first_product_scale);
        const double beta2 =
            2.0 * p * (bra_swap ? bra.first_product_scale : bra.second_product_scale);
        const double pax = bra.product_center.x - ax;
        const double pay = bra.product_center.y - ay;
        const double paz = bra.product_center.z - az;

        for (std::int64_t pk = pk_begin; pk < pk_end; ++pk) {
          const PrimitivePairData ket = batch.shell_primitive_pairs[pk];
          const double q = ket.exponent_sum;
          const double inv_2q = 0.5 / q;
          const double gamma2 =
              2.0 * q * (ket_swap ? ket.second_product_scale : ket.first_product_scale);
          const double pq_sum = p + q;
          const double inv_pq = 1.0 / pq_sum;
          const double rho = p * q * inv_pq;
          const double pqx = bra.product_center.x - ket.product_center.x;
          const double pqy = bra.product_center.y - ket.product_center.y;
          const double pqz = bra.product_center.z - ket.product_center.z;
          const double arg = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
          const double prefactor = kNegTwoPi52 * bra.weighted_coefficient *
                                   ket.weighted_coefficient / (p * q * sqrt(pq_sum));
          const double eff_pref = (!need_full && need_lr)
                                      ? (prefactor * (omega / sqrt(rho + omega * omega)))
                                      : prefactor;
          if (fabs(eff_pref) <= prim_tol) continue;

          const bool lr_eq_full =
              need_lr && direct_rys_tables::direct_rys_lr_equals_full<kRoots>(arg, rho, omega);
          const bool do_full = need_full;
          const bool do_lr = need_lr && !(need_full && lr_eq_full);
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

          auto run_warp_op = [&](const double* roots_arr, const double* weights_arr, bool acc_j,
                                 bool acc_fk, bool acc_lr) {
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
                const std::size_t off = static_cast<std::size_t>(rl * 3 + axis) * kGSize;
                if (axis == 0) {
                  fill_rys_1d_deriv_axis<LA, LB, LC, LD>(
                      1.0, pax - pqx * t_bra, qcx + pqx * t_ket, b10, b01, b00, abx, cdx, alpha2,
                      beta2, gamma2, s_G0 + off, s_GA + off, s_GB + off, s_GC + off);
                } else if (axis == 1) {
                  fill_rys_1d_deriv_axis<LA, LB, LC, LD>(
                      1.0, pay - pqy * t_bra, qcy + pqy * t_ket, b10, b01, b00, aby, cdy, alpha2,
                      beta2, gamma2, s_G0 + off, s_GA + off, s_GB + off, s_GC + off);
                } else {
                  fill_rys_1d_deriv_axis<LA, LB, LC, LD>(
                      prefactor * weights_arr[r], paz - pqz * t_bra, qcz + pqz * t_ket, b10, b01,
                      b00, abz, cdz, alpha2, beta2, gamma2, s_G0 + off, s_GA + off, s_GB + off,
                      s_GC + off);
                }
              }
              __syncwarp();

              for (int idx = static_cast<int>(lane); idx < kNTotal; idx += 32) {
                const int ab_idx = idx / kNCD, cd_idx = idx % kNCD;
                if (screening_tolerance > 0.0 &&
                    s_Qab[ab_idx] * s_Qcd[cd_idx] < screening_tolerance) {
                  continue;
                }
                const int ia = ab_idx / kNB, ib = ab_idx % kNB;
                const int ic = cd_idx / kND, id = cd_idx % kND;
                double wj_v = 0.0, wk_v = 0.0;
                if (acc_j) wj_v = s_Dab[ab_idx] * s_Dcd[cd_idx];
                if (acc_fk || acc_lr) {
                  if (sym_k_smem) {
                    wk_v = s_Dac[ia * kNC + ic] * s_Dbd[ib * kND + id] +
                           s_Dad[ia * kND + id] * s_Dbc[ib * kNC + ic];
                  } else {
                    const double sym_norm4 = sym * kForceCartNorm[LA][ia] * kForceCartNorm[LB][ib] *
                                             kForceCartNorm[LC][ic] * kForceCartNorm[LD][id];
                    double dummy_j = 0.0;
                    eval_component_density_weights_global(
                        n, mat_size, spin_off, unrestricted, spin_density, ao_a + ia, ao_b + ib,
                        ao_c + ic, ao_d + id, sym_norm4, false, true, dummy_j, wk_v);
                  }
                }
                if (wj_v == 0.0 && wk_v == 0.0) continue;

                const int ox = kForceCartLx[LA][ia] * kStrideA + kForceCartLx[LB][ib] * kStrideB +
                               kForceCartLx[LC][ic] * kStrideC + kForceCartLx[LD][id];
                const int oy = kForceCartLy[LA][ia] * kStrideA + kForceCartLy[LB][ib] * kStrideB +
                               kForceCartLy[LC][ic] * kStrideC + kForceCartLy[LD][id];
                const int oz = kForceCartLz[LA][ia] * kStrideA + kForceCartLz[LB][ib] * kStrideB +
                               kForceCartLz[LC][ic] * kStrideC + kForceCartLz[LD][id];
                double g[9]{};
                for (int rl = 0; rl < r_cnt; ++rl) {
                  const int rbase = rl * 3 * kGSize;
                  const double x0 = s_G0[rbase + ox];
                  const double y0 = s_G0[rbase + kGSize + oy];
                  const double z0 = s_G0[rbase + 2 * kGSize + oz];
                  const double yz = y0 * z0, xz = x0 * z0, xy = x0 * y0;
                  g[0] += s_GA[rbase + ox] * yz;
                  g[1] += s_GA[rbase + kGSize + oy] * xz;
                  g[2] += s_GA[rbase + 2 * kGSize + oz] * xy;
                  g[3] += s_GB[rbase + ox] * yz;
                  g[4] += s_GB[rbase + kGSize + oy] * xz;
                  g[5] += s_GB[rbase + 2 * kGSize + oz] * xy;
                  g[6] += s_GC[rbase + ox] * yz;
                  g[7] += s_GC[rbase + kGSize + oy] * xz;
                  g[8] += s_GC[rbase + 2 * kGSize + oz] * xy;
                }
                if (acc_j && wj_v != 0.0) {
#pragma unroll
                  for (int q9 = 0; q9 < 9; ++q9) f_full_j[q9] += wj_v * g[q9];
                }
                if (acc_fk && wk_v != 0.0) {
#pragma unroll
                  for (int q9 = 0; q9 < 9; ++q9) f_full_k[q9] += wk_v * g[q9];
                }
                if (acc_lr && wk_v != 0.0) {
#pragma unroll
                  for (int q9 = 0; q9 < 9; ++q9) f_lr_k[q9] += wk_v * g[q9];
                }
              }
              __syncwarp();
            }
          };

          if (do_full) {
            run_warp_op(s_roots_full, s_weights_full, want_j, want_k, need_lr && lr_eq_full);
          }
          if (do_lr) {
            run_warp_op(s_roots_lr, s_weights_lr, false, false, true);
          }
        }
      }

      // Active-channel-only warp reduction; accumulate bra (A, B) forces across ket sweep!
      auto warp_red9 = [&](double arr[9]) {
#pragma unroll
        for (int q9 = 0; q9 < 9; ++q9) {
          double v = arr[q9];
          for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffU, v, off);
          arr[q9] = v;
        }
      };
      auto emit_ket_and_accum_bra = [&](int ch, const double f9[9]) {
        double* dst = force_out + static_cast<std::size_t>(ch) * coord_stride;
        for (int ax_i = 0; ax_i < 3; ++ax_i) {
          const double fa = f9[ax_i];
          const double fb = f9[3 + ax_i];
          const double fc = f9[6 + ax_i];
          const double fd = -(fa + fb + fc);
          bra_fa_ch[ch][ax_i] += fa;
          bra_fb_ch[ch][ax_i] += fb;
          if (atom_c == atom_d) {
            const double fcd = fc + fd;
            if (fcd != 0.0) atomicAdd(dst + static_cast<std::size_t>(atom_c) * 3U + ax_i, fcd);
          } else {
            if (fc != 0.0) atomicAdd(dst + static_cast<std::size_t>(atom_c) * 3U + ax_i, fc);
            if (fd != 0.0) atomicAdd(dst + static_cast<std::size_t>(atom_d) * 3U + ax_i, fd);
          }
        }
      };

      if (mode == DirectRysForceMode::FullCombined) {
        double f_tot[9];
#pragma unroll
        for (int q9 = 0; q9 < 9; ++q9) f_tot[q9] = cj * f_full_j[q9] + ck * f_full_k[q9];
        warp_red9(f_tot);
        if (lane == 0U) emit_ket_and_accum_bra(0, f_tot);
      } else if (mode == DirectRysForceMode::LongRangeOnly) {
        if (long_ck != 0.0) {
          double out_lr[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_lr[q9] = long_ck * f_lr_k[q9];
          warp_red9(out_lr);
          if (lane == 0U) emit_ket_and_accum_bra(0, out_lr);
        }
      } else if (mode == DirectRysForceMode::FullSeparate) {
        if (cj != 0.0) {
          double out_j[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_j[q9] = cj * f_full_j[q9];
          warp_red9(out_j);
          if (lane == 0U) emit_ket_and_accum_bra(0, out_j);
        }
        if (ck != 0.0) {
          double out_k[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_k[q9] = ck * f_full_k[q9];
          warp_red9(out_k);
          if (lane == 0U) emit_ket_and_accum_bra(1, out_k);
        }
      } else {
        if (cj != 0.0) {
          double out_j[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_j[q9] = cj * f_full_j[q9];
          warp_red9(out_j);
          if (lane == 0U) emit_ket_and_accum_bra(0, out_j);
        }
        if (ck != 0.0) {
          double out_sr[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_sr[q9] = ck * (f_full_k[q9] - f_lr_k[q9]);
          warp_red9(out_sr);
          if (lane == 0U) emit_ket_and_accum_bra(1, out_sr);
        }
        if (long_ck != 0.0) {
          double out_lr[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_lr[q9] = long_ck * f_lr_k[q9];
          warp_red9(out_lr);
          if (lane == 0U) emit_ket_and_accum_bra(2, out_lr);
        }
      }
    }

    // Flush bra-resident atom_a and atom_b forces ONCE per bra pair!
    if (lane == 0U) {
      const int nch = (mode == DirectRysForceMode::FusedRsh)
                          ? 3
                          : ((mode == DirectRysForceMode::FullSeparate) ? 2 : 1);
      for (int ch = 0; ch < nch; ++ch) {
        double* dst = force_out + static_cast<std::size_t>(ch) * coord_stride;
        for (int ax_i = 0; ax_i < 3; ++ax_i) {
          if (atom_a == atom_b) {
            const double fab = bra_fa_ch[ch][ax_i] + bra_fb_ch[ch][ax_i];
            if (fab != 0.0) atomicAdd(dst + static_cast<std::size_t>(atom_a) * 3U + ax_i, fab);
          } else {
            if (bra_fa_ch[ch][ax_i] != 0.0)
              atomicAdd(dst + static_cast<std::size_t>(atom_a) * 3U + ax_i, bra_fa_ch[ch][ax_i]);
            if (bra_fb_ch[ch][ax_i] != 0.0)
              atomicAdd(dst + static_cast<std::size_t>(atom_b) * 3U + ax_i, bra_fb_ch[ch][ax_i]);
          }
        }
      }
    }
  }
}

/**
 * CTA-cooperative Rys force kernel for large shell classes (N_AB * N_CD > 360).
 *
 * 128 threads cooperate per shell quartet:
 * - Zero-contention cyclic CTA scheduling (no global atomicAdd cursor).
 * - Pre-normalized density & Schwarz blocks cached in shared memory.
 * - Per-root G0/GA/GB/GC computed in parallel by 3 threads (x, y, z) into SMEM
 *   (<= 24.5 KB even for ff|ff).
 * - All 128 threads sweep N_AB * N_CD components accumulating 9 register forces per
 *   channel (ZERO shared-memory atomics!), then warp-reduce + CTA-reduce into
 *   at most 12 global atomicAdds per channel per shell quartet.
 */
template <int LA, int LB, int LC, int LD>
__global__ __launch_bounds__(kRysForceThreads, 3) void direct_rys_force_cta_kernel(
    DeviceBatch batch, const GeneratedShellPairStream* topology_ptr, double screening_tolerance,
    const double* schwarz_bounds, bool unrestricted, const double* spin_density,
    const std::uint8_t* active, double* force_out, DirectRysForceMode mode, double cj, double ck,
    double long_ck, double omega) {
  constexpr int kBraClass = LA * (LA + 1) / 2 + LB;
  constexpr int kKetClass = LC * (LC + 1) / 2 + LD;
  constexpr bool kSameClass = (kBraClass == kKetClass);
  constexpr int kNA = force_cart_count(LA);
  constexpr int kNB = force_cart_count(LB);
  constexpr int kNC = force_cart_count(LC);
  constexpr int kND = force_cart_count(LD);
  constexpr int kNAB = kNA * kNB;
  constexpr int kNCD = kNC * kND;
  constexpr int kNAC = kNA * kNC;
  constexpr int kNAD = kNA * kND;
  constexpr int kNBC = kNB * kNC;
  constexpr int kNBD = kNB * kND;
  constexpr int kNTotal = kNAB * kNCD;
  constexpr int kRoots = (LA + LB + LC + LD + 1) / 2 + 1;
  constexpr int kGSize = (LA + 1) * (LB + 1) * (LC + 1) * (LD + 1);
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  // 4 tables * kRootBatch * 3 axes * kGSize (<= 24.5 KB even for ff|ff).
  constexpr int kRootBatch = (kRoots * 4 * 3 * kGSize <= 3072)
                                 ? kRoots
                                 : ((3072 / (4 * 3 * kGSize) >= 1) ? (3072 / (4 * 3 * kGSize)) : 1);
  __shared__ double s_G0[kRootBatch * 3 * kGSize];
  __shared__ double s_GA[kRootBatch * 3 * kGSize];
  __shared__ double s_GB[kRootBatch * 3 * kGSize];
  __shared__ double s_GC[kRootBatch * 3 * kGSize];
  // Density & Schwarz blocks (<= 6.4 KB for ff|ff).
  __shared__ double s_Dab[kNAB];
  __shared__ double s_Dcd[kNCD];
  __shared__ double s_Qab[kNAB];
  __shared__ double s_Qcd[kNCD];
  __shared__ double s_Dac[kNAC];
  __shared__ double s_Dad[kNAD];
  __shared__ double s_Dbc[kNBC];
  __shared__ double s_Dbd[kNBD];
  // Warp reduction buffer: 4 warps * 27 doubles = 864 bytes.
  __shared__ double s_warp_red[4][27];
  __shared__ double s_roots_full[kRoots];
  __shared__ double s_weights_full[kRoots];
  __shared__ double s_roots_lr[kRoots];
  __shared__ double s_weights_lr[kRoots];
  __shared__ int s_state;
  __shared__ int s_sym_d;
  __shared__ double s_prim[15];  // p, q, inv_pq, inv_2p, inv_2q, prefactor, alpha2, beta2, gamma2,
                                 // pax..paz, qcx..qcz
  __shared__ double s_pq[3];
  __shared__ int s_lr_eq_full;

  const unsigned tid = threadIdx.x;
  const unsigned lane = tid & 31U;
  const unsigned warp = tid >> 5U;
  const GeneratedShellPairStream& topo = *topology_ptr;
  const std::size_t stride = static_cast<std::size_t>(topo.batch_size) + 1U;
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t mat_size = n * n;
  const std::size_t coord_stride = static_cast<std::size_t>(batch.total_atoms) * 3U;
  const auto* density_bounds =
      reinterpret_cast<const ShellPairDensityBounds*>(topo.shell_pair_density_bounds);

  const bool want_j = (mode != DirectRysForceMode::LongRangeOnly) && (cj != 0.0);
  const bool want_k = (mode == DirectRysForceMode::LongRangeOnly) ? (long_ck != 0.0)
                      : (mode == DirectRysForceMode::FusedRsh)    ? (ck != 0.0 || long_ck != 0.0)
                                                                  : (ck != 0.0);
  const bool need_full = (mode != DirectRysForceMode::LongRangeOnly);
  const bool need_lr =
      (mode == DirectRysForceMode::LongRangeOnly || mode == DirectRysForceMode::FusedRsh) &&
      (ck != 0.0 || long_ck != 0.0);
  const double force_tol = fmin(screening_tolerance, kForceDensityProductScreeningTolerance);
  const unsigned spin_count = unrestricted ? 2U : 1U;

  std::uint64_t total_bra = 0;
  for (std::int32_t s = 0; s < topo.batch_size; ++s) {
    total_bra += topo.pair_class_offsets[kBraClass * stride + s + 1] -
                 topo.pair_class_offsets[kBraClass * stride + s];
  }
  if (total_bra == 0) return;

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
    const double sys_d_max = topo.system_density_bounds[system];
    if (screening_tolerance > 0.0) {
      const double q_ket0 = topo.shell_pair_bounds[topo.pair_order[ket_begin]];
      if (q_bra * q_ket0 < screening_tolerance) continue;
      if (q_bra * q_ket0 * sys_d_max < screening_tolerance) continue;
      if (q_bra * q_ket0 * sys_d_max * sys_d_max < force_tol) continue;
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

    // Load bra Schwarz and bra total density (pre-normalized) ONCE across ket sweep.
    for (unsigned idx = tid; idx < kNAB; idx += kRysForceThreads) {
      const int ia = idx / kNB, ib = idx % kNB;
      const std::size_t i = ao_a + ia, j = ao_b + ib;
      s_Qab[idx] = schwarz_bounds[phys_off + matrix_index(i, j, n)];
      if (want_j) {
        const double* da = spin_density + spin_off;
        double sij = da[matrix_index(i, j, n)] + da[matrix_index(j, i, n)];
        if (unrestricted) {
          const double* db = da + mat_size;
          sij += db[matrix_index(i, j, n)] + db[matrix_index(j, i, n)];
        }
        s_Dab[idx] = kForceCartNorm[LA][ia] * kForceCartNorm[LB][ib] * sij;
      }
    }
    __syncthreads();

    for (std::uint32_t ket_pos = ket_begin; ket_pos < ket_end; ++ket_pos) {
      const std::uint32_t ket_pair = topo.pair_order[ket_pos];
      if (tid == 0U) {
        const double q_ket = topo.shell_pair_bounds[ket_pair];
        if (screening_tolerance > 0.0 && (q_bra * q_ket < screening_tolerance ||
                                          q_bra * q_ket * sys_d_max < screening_tolerance ||
                                          q_bra * q_ket * sys_d_max * sys_d_max < force_tol)) {
          s_state = 2;
        } else {
          const std::int32_t rc = batch.shell_pair_first[ket_pair];
          const std::int32_t rd = batch.shell_pair_second[ket_pair];
          const std::int32_t ac = batch.shell_atoms[rc];
          const std::int32_t ad = batch.shell_atoms[rd];
          if (atom_a == atom_b && atom_a == ac && atom_a == ad) {
            s_state = 0;
          } else {
            const bool exchange_only = !want_j;
            const bool coulomb_only = !want_k;
            const bool ok =
                unrestricted
                    ? direct_shell_quartet_survives_screening<true, DirectScreeningPurpose::Force>(
                          batch, bra_pair, ket_pair, screening_tolerance, topo.shell_pair_bounds,
                          density_bounds, nullptr, exchange_only, coulomb_only)
                    : direct_shell_quartet_survives_screening<false, DirectScreeningPurpose::Force>(
                          batch, bra_pair, ket_pair, screening_tolerance, topo.shell_pair_bounds,
                          density_bounds, nullptr, exchange_only, coulomb_only);
            s_state = ok ? 1 : 0;
          }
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

      // Load ket Schwarz and ket total density (pre-normalized) cooperatively.
      for (unsigned idx = tid; idx < kNCD; idx += kRysForceThreads) {
        const int ic = idx / kND, id = idx % kND;
        const std::size_t k = ao_c + ic, l = ao_d + id;
        s_Qcd[idx] = schwarz_bounds[phys_off + matrix_index(k, l, n)];
        if (want_j) {
          const double* da = spin_density + spin_off;
          double skl = da[matrix_index(k, l, n)] + da[matrix_index(l, k, n)];
          if (unrestricted) {
            const double* db = da + mat_size;
            skl += db[matrix_index(k, l, n)] + db[matrix_index(l, k, n)];
          }
          s_Dcd[idx] = sym * kForceCartNorm[LC][ic] * kForceCartNorm[LD][id] * skl;
        }
      }

      // Cache symmetric RHF exchange density tiles in SMEM; UHF or asymmetric D uses global helper.
      if (want_k) {
        if (tid == 0U) s_sym_d = unrestricted ? 0 : 1;
        __syncthreads();
        if (!unrestricted) {
          const double* d0 = spin_density + spin_off;
          int local_sym = 1;
          for (unsigned idx = tid; idx < kNAC; idx += kRysForceThreads) {
            const int ia = idx / kNC, ic = idx % kNC;
            const double v1 = d0[matrix_index(ao_a + ia, ao_c + ic, n)];
            const double v2 = d0[matrix_index(ao_c + ic, ao_a + ia, n)];
            if (v1 != v2) local_sym = 0;
            s_Dac[idx] = (2.0 * sym) * kForceCartNorm[LA][ia] * kForceCartNorm[LC][ic] * v1;
          }
          for (unsigned idx = tid; idx < kNAD; idx += kRysForceThreads) {
            const int ia = idx / kND, id = idx % kND;
            const double v1 = d0[matrix_index(ao_a + ia, ao_d + id, n)];
            const double v2 = d0[matrix_index(ao_d + id, ao_a + ia, n)];
            if (v1 != v2) local_sym = 0;
            s_Dad[idx] = (2.0 * sym) * kForceCartNorm[LA][ia] * kForceCartNorm[LD][id] * v1;
          }
          for (unsigned idx = tid; idx < kNBC; idx += kRysForceThreads) {
            const int ib = idx / kNC, ic = idx % kNC;
            const double v1 = d0[matrix_index(ao_b + ib, ao_c + ic, n)];
            const double v2 = d0[matrix_index(ao_c + ic, ao_b + ib, n)];
            if (v1 != v2) local_sym = 0;
            s_Dbc[idx] = kForceCartNorm[LB][ib] * kForceCartNorm[LC][ic] * v1;
          }
          for (unsigned idx = tid; idx < kNBD; idx += kRysForceThreads) {
            const int ib = idx / kND, id = idx % kND;
            const double v1 = d0[matrix_index(ao_b + ib, ao_d + id, n)];
            const double v2 = d0[matrix_index(ao_d + id, ao_b + ib, n)];
            if (v1 != v2) local_sym = 0;
            s_Dbd[idx] = kForceCartNorm[LB][ib] * kForceCartNorm[LD][id] * v1;
          }
          if (!local_sym) atomicAnd(&s_sym_d, 0);
        }
      }
      __syncthreads();
      const bool sym_k_smem = want_k && (s_sym_d != 0);

      double f_full_j[9]{};
      double f_full_k[9]{};
      double f_lr_k[9]{};

      const double prim_tol = (screening_tolerance > 0.0) ? (screening_tolerance * 1e-6) : 0.0;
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
            const double prefactor = kNegTwoPi52 * bra.weighted_coefficient *
                                     ket.weighted_coefficient / (p * q * sqrt(pq_sum));
            const double eff_pref = (!need_full && need_lr)
                                        ? (prefactor * (omega / sqrt(rho + omega * omega)))
                                        : prefactor;
            const bool lr_eq =
                need_lr && direct_rys_tables::direct_rys_lr_equals_full<kRoots>(arg, rho, omega);
            if (tid == 0U) {
              s_prim[0] = p;
              s_prim[1] = q;
              s_prim[2] = inv_pq;
              s_prim[3] = 0.5 / p;
              s_prim[4] = 0.5 / q;
              s_prim[5] = (fabs(eff_pref) > prim_tol) ? prefactor : 0.0;
              s_prim[6] = 2.0 * p * (bra_swap ? bra.second_product_scale : bra.first_product_scale);
              s_prim[7] = 2.0 * p * (bra_swap ? bra.first_product_scale : bra.second_product_scale);
              s_prim[8] = 2.0 * q * (ket_swap ? ket.second_product_scale : ket.first_product_scale);
              s_prim[9] = bra.product_center.x - ax;
              s_prim[10] = bra.product_center.y - ay;
              s_prim[11] = bra.product_center.z - az;
              s_prim[12] = ket.product_center.x - cx;
              s_prim[13] = ket.product_center.y - cy;
              s_prim[14] = ket.product_center.z - cz;
              s_pq[0] = pqx;
              s_pq[1] = pqy;
              s_pq[2] = pqz;
              s_lr_eq_full = lr_eq ? 1 : 0;
              if (fabs(eff_pref) > prim_tol && need_full) {
                direct_rys_tables::direct_rys_roots<kRoots>(arg, s_roots_full, s_weights_full);
              }
            } else if (fabs(eff_pref) > prim_tol && need_lr && !(need_full && lr_eq)) {
              direct_rys_tables::direct_rys_roots_lr<kRoots>(arg, rho, omega, s_roots_lr,
                                                             s_weights_lr);
            }
          }
          __syncthreads();
          const double prefactor = s_prim[5];
          const bool lr_eq_full = (s_lr_eq_full != 0);
          __syncthreads();
          if (prefactor == 0.0) continue;

          const double p = s_prim[0], q = s_prim[1], inv_pq = s_prim[2];
          const double inv_2p = s_prim[3], inv_2q = s_prim[4];
          const double alpha2 = s_prim[6], beta2 = s_prim[7], gamma2 = s_prim[8];
          const double pax = s_prim[9], pay = s_prim[10], paz = s_prim[11];
          const double qcx = s_prim[12], qcy = s_prim[13], qcz = s_prim[14];
          const double pqx = s_pq[0], pqy = s_pq[1], pqz = s_pq[2];

          auto run_operator = [&](const double* roots_arr, const double* weights_arr, bool acc_j,
                                  bool acc_fk, bool acc_lr) {
            for (int r0 = 0; r0 < kRoots; r0 += kRootBatch) {
              const int r_cnt = min(kRootBatch, kRoots - r0);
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
                const int off = (rl * 3 + axis) * kGSize;
                if (axis == 0) {
                  fill_rys_1d_deriv_axis<LA, LB, LC, LD>(
                      1.0, pax - pqx * t_bra, qcx + pqx * t_ket, b10, b01, b00, abx, cdx, alpha2,
                      beta2, gamma2, s_G0 + off, s_GA + off, s_GB + off, s_GC + off);
                } else if (axis == 1) {
                  fill_rys_1d_deriv_axis<LA, LB, LC, LD>(
                      1.0, pay - pqy * t_bra, qcy + pqy * t_ket, b10, b01, b00, aby, cdy, alpha2,
                      beta2, gamma2, s_G0 + off, s_GA + off, s_GB + off, s_GC + off);
                } else {
                  fill_rys_1d_deriv_axis<LA, LB, LC, LD>(
                      prefactor * weights_arr[r], paz - pqz * t_bra, qcz + pqz * t_ket, b10, b01,
                      b00, abz, cdz, alpha2, beta2, gamma2, s_G0 + off, s_GA + off, s_GB + off,
                      s_GC + off);
                }
              }
              __syncthreads();

              // All 128 threads sweep all kNTotal Cartesian components in parallel.
              for (int idx = static_cast<int>(tid); idx < kNTotal; idx += kRysForceThreads) {
                const int ab_idx = idx / kNCD;
                const int cd_idx = idx % kNCD;
                if (screening_tolerance > 0.0 &&
                    s_Qab[ab_idx] * s_Qcd[cd_idx] < screening_tolerance) {
                  continue;
                }
                const int ia = ab_idx / kNB, ib = ab_idx % kNB;
                const int ic = cd_idx / kND, id = cd_idx % kND;
                double wj_v = acc_j ? (s_Dab[ab_idx] * s_Dcd[cd_idx]) : 0.0;
                double wk_v = 0.0;
                if (acc_fk || acc_lr) {
                  if (sym_k_smem) {
                    wk_v = s_Dac[ia * kNC + ic] * s_Dbd[ib * kND + id] +
                           s_Dad[ia * kND + id] * s_Dbc[ib * kNC + ic];
                  } else {
                    const double norm4 = sym * kForceCartNorm[LA][ia] * kForceCartNorm[LB][ib] *
                                         kForceCartNorm[LC][ic] * kForceCartNorm[LD][id];
                    double unused_j = 0.0;
                    eval_component_density_weights_global(
                        n, mat_size, spin_off, unrestricted, spin_density, ao_a + ia, ao_b + ib,
                        ao_c + ic, ao_d + id, norm4, false, true, unused_j, wk_v);
                  }
                }
                if (wj_v == 0.0 && wk_v == 0.0) continue;

                const int ix = kForceCartLx[LA][ia] * kStrideA + kForceCartLx[LB][ib] * kStrideB +
                               kForceCartLx[LC][ic] * kStrideC + kForceCartLx[LD][id];
                const int iy = kForceCartLy[LA][ia] * kStrideA + kForceCartLy[LB][ib] * kStrideB +
                               kForceCartLy[LC][ic] * kStrideC + kForceCartLy[LD][id];
                const int iz = kForceCartLz[LA][ia] * kStrideA + kForceCartLz[LB][ib] * kStrideB +
                               kForceCartLz[LC][ic] * kStrideC + kForceCartLz[LD][id];
                double d[9]{};
                for (int rl = 0; rl < r_cnt; ++rl) {
                  const int rbase = rl * 3 * kGSize;
                  const double gx = s_G0[rbase + ix];
                  const double gy = s_G0[rbase + kGSize + iy];
                  const double gz = s_G0[rbase + 2 * kGSize + iz];
                  const double gyz = gy * gz, gxz = gx * gz, gxy = gx * gy;
                  d[0] += s_GA[rbase + ix] * gyz;
                  d[1] += s_GA[rbase + kGSize + iy] * gxz;
                  d[2] += s_GA[rbase + 2 * kGSize + iz] * gxy;
                  d[3] += s_GB[rbase + ix] * gyz;
                  d[4] += s_GB[rbase + kGSize + iy] * gxz;
                  d[5] += s_GB[rbase + 2 * kGSize + iz] * gxy;
                  d[6] += s_GC[rbase + ix] * gyz;
                  d[7] += s_GC[rbase + kGSize + iy] * gxz;
                  d[8] += s_GC[rbase + 2 * kGSize + iz] * gxy;
                }
                if (wj_v != 0.0) {
#pragma unroll
                  for (int q9 = 0; q9 < 9; ++q9) f_full_j[q9] += wj_v * d[q9];
                }
                if (wk_v != 0.0) {
                  if (acc_fk) {
#pragma unroll
                    for (int q9 = 0; q9 < 9; ++q9) f_full_k[q9] += wk_v * d[q9];
                  }
                  if (acc_lr) {
#pragma unroll
                    for (int q9 = 0; q9 < 9; ++q9) f_lr_k[q9] += wk_v * d[q9];
                  }
                }
              }
              __syncthreads();
            }
          };

          if (need_full) {
            run_operator(s_roots_full, s_weights_full, want_j, want_k, need_lr && lr_eq_full);
          }
          if (need_lr && !(need_full && lr_eq_full)) {
            run_operator(s_roots_lr, s_weights_lr, false, false, true);
          }
        }
      }

      // Reduce 27 register accumulators (3 channels * 9 components) across 128 threads.
      double local27[27];
#pragma unroll
      for (int q9 = 0; q9 < 9; ++q9) {
        local27[q9] = f_full_j[q9];
        local27[9 + q9] = f_full_k[q9];
        local27[18 + q9] = f_lr_k[q9];
      }
#pragma unroll
      for (int k27 = 0; k27 < 27; ++k27) {
        double val = local27[k27];
        for (int offset = 16; offset > 0; offset >>= 1) {
          val += __shfl_down_sync(0xFFFFFFFFU, val, offset);
        }
        if (lane == 0U) s_warp_red[warp][k27] = val;
      }
      __syncthreads();
      if (tid == 0U) {
        double fj[9], fk[9], flr[9];
#pragma unroll
        for (int q9 = 0; q9 < 9; ++q9) {
          fj[q9] = s_warp_red[0][q9] + s_warp_red[1][q9] + s_warp_red[2][q9] + s_warp_red[3][q9];
          fk[q9] = s_warp_red[0][9 + q9] + s_warp_red[1][9 + q9] + s_warp_red[2][9 + q9] +
                   s_warp_red[3][9 + q9];
          flr[q9] = s_warp_red[0][18 + q9] + s_warp_red[1][18 + q9] + s_warp_red[2][18 + q9] +
                    s_warp_red[3][18 + q9];
        }
        if (mode == DirectRysForceMode::FullCombined) {
          double f_tot[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) f_tot[q9] = cj * fj[q9] + ck * fk[q9];
          scatter_channel_forces(force_out, atom_a, atom_b, atom_c, atom_d, f_tot);
        } else if (mode == DirectRysForceMode::FullSeparate) {
          if (cj != 0.0) {
            double out_j[9];
#pragma unroll
            for (int q9 = 0; q9 < 9; ++q9) out_j[q9] = cj * fj[q9];
            scatter_channel_forces(force_out, atom_a, atom_b, atom_c, atom_d, out_j);
          }
          if (ck != 0.0) {
            double out_k[9];
#pragma unroll
            for (int q9 = 0; q9 < 9; ++q9) out_k[q9] = ck * fk[q9];
            scatter_channel_forces(force_out + coord_stride, atom_a, atom_b, atom_c, atom_d, out_k);
          }
        } else if (mode == DirectRysForceMode::LongRangeOnly) {
          if (long_ck != 0.0) {
            double out_lr[9];
#pragma unroll
            for (int q9 = 0; q9 < 9; ++q9) out_lr[q9] = long_ck * flr[q9];
            scatter_channel_forces(force_out, atom_a, atom_b, atom_c, atom_d, out_lr);
          }
        } else {
          if (cj != 0.0) {
            double out_j[9];
#pragma unroll
            for (int q9 = 0; q9 < 9; ++q9) out_j[q9] = cj * fj[q9];
            scatter_channel_forces(force_out, atom_a, atom_b, atom_c, atom_d, out_j);
          }
          if (ck != 0.0) {
            double out_sr[9];
#pragma unroll
            for (int q9 = 0; q9 < 9; ++q9) out_sr[q9] = ck * (fk[q9] - flr[q9]);
            scatter_channel_forces(force_out + coord_stride, atom_a, atom_b, atom_c, atom_d,
                                   out_sr);
          }
          if (long_ck != 0.0) {
            double out_lr[9];
#pragma unroll
            for (int q9 = 0; q9 < 9; ++q9) out_lr[q9] = long_ck * flr[q9];
            scatter_channel_forces(force_out + 2U * coord_stride, atom_a, atom_b, atom_c, atom_d,
                                   out_lr);
          }
        }
      }
      __syncthreads();
    }
  }
}

/**
 * 8-thread subwarp-cooperative Rys force kernel (16 < kNTotal <= 81).
 *
 * Runs 4 independent quartets per 32-thread warp (8 subwarps = 64 threads/block)
 * with kRootBatch = 2 (6 of 8 lanes computing 1D derivative axes in parallel) and
 * subwarp-local __syncwarp(sw_mask) / __shfl_down_sync(sw_mask, ...) reductions.
 */
template <int LA, int LB, int LC, int LD, int kSubwarpsPerBlock>
__global__ __launch_bounds__(kSubwarpsPerBlock * 8, 8) void direct_rys_force_subwarp_kernel(
    DeviceBatch batch, const GeneratedShellPairStream* topology_ptr, double screening_tolerance,
    const double* schwarz_bounds, bool unrestricted, const double* spin_density,
    const std::uint8_t* active, double* force_out, DirectRysForceMode mode, double cj, double ck,
    double long_ck, double omega) {
  constexpr int kBraClass = LA * (LA + 1) / 2 + LB;
  constexpr int kKetClass = LC * (LC + 1) / 2 + LD;
  constexpr bool kSameClass = (kBraClass == kKetClass);
  constexpr int kNA = force_cart_count(LA);
  constexpr int kNB = force_cart_count(LB);
  constexpr int kNC = force_cart_count(LC);
  constexpr int kND = force_cart_count(LD);
  constexpr int kNAB = kNA * kNB;
  constexpr int kNCD = kNC * kND;
  constexpr int kNAC = kNA * kNC;
  constexpr int kNAD = kNA * kND;
  constexpr int kNBC = kNB * kNC;
  constexpr int kNBD = kNB * kND;
  constexpr int kNTotal = kNAB * kNCD;
  constexpr int kRoots = (LA + LB + LC + LD + 1) / 2 + 1;
  constexpr int kGSize = (LA + 1) * (LB + 1) * (LC + 1) * (LD + 1);
  constexpr int kRootBatch = (kRoots >= 2) ? 2 : 1;
  constexpr int kStrideC = LD + 1;
  constexpr int kStrideB = (LC + 1) * (LD + 1);
  constexpr int kStrideA = (LB + 1) * kStrideB;

  __shared__ double s_G0_all[kSubwarpsPerBlock][kRootBatch * 3 * kGSize];
  __shared__ double s_GA_all[kSubwarpsPerBlock][kRootBatch * 3 * kGSize];
  __shared__ double s_GB_all[kSubwarpsPerBlock][kRootBatch * 3 * kGSize];
  __shared__ double s_GC_all[kSubwarpsPerBlock][kRootBatch * 3 * kGSize];
  __shared__ double s_Dab_all[kSubwarpsPerBlock][kNAB];
  __shared__ double s_Dcd_all[kSubwarpsPerBlock][kNCD];
  __shared__ double s_Qab_all[kSubwarpsPerBlock][kNAB];
  __shared__ double s_Qcd_all[kSubwarpsPerBlock][kNCD];
  __shared__ double s_Dac_all[kSubwarpsPerBlock][kNAC];
  __shared__ double s_Dad_all[kSubwarpsPerBlock][kNAD];
  __shared__ double s_Dbc_all[kSubwarpsPerBlock][kNBC];
  __shared__ double s_Dbd_all[kSubwarpsPerBlock][kNBD];
  __shared__ double s_roots_full_all[kSubwarpsPerBlock][kRoots];
  __shared__ double s_weights_full_all[kSubwarpsPerBlock][kRoots];
  __shared__ double s_roots_lr_all[kSubwarpsPerBlock][kRoots];
  __shared__ double s_weights_lr_all[kSubwarpsPerBlock][kRoots];

  const unsigned sw_local = threadIdx.x >> 3U;
  const unsigned slane = threadIdx.x & 7U;
  const unsigned sw_mask = 0xffU << ((threadIdx.x & 31U) & ~7U);
  double* s_G0 = s_G0_all[sw_local];
  double* s_GA = s_GA_all[sw_local];
  double* s_GB = s_GB_all[sw_local];
  double* s_GC = s_GC_all[sw_local];
  double* s_Dab = s_Dab_all[sw_local];
  double* s_Dcd = s_Dcd_all[sw_local];
  double* s_Qab = s_Qab_all[sw_local];
  double* s_Qcd = s_Qcd_all[sw_local];
  double* s_Dac = s_Dac_all[sw_local];
  double* s_Dad = s_Dad_all[sw_local];
  double* s_Dbc = s_Dbc_all[sw_local];
  double* s_Dbd = s_Dbd_all[sw_local];
  double* s_roots_full = s_roots_full_all[sw_local];
  double* s_weights_full = s_weights_full_all[sw_local];
  double* s_roots_lr = s_roots_lr_all[sw_local];
  double* s_weights_lr = s_weights_lr_all[sw_local];

  const GeneratedShellPairStream& topo = *topology_ptr;
  const std::size_t stride = static_cast<std::size_t>(topo.batch_size) + 1U;
  const std::size_t n = static_cast<std::size_t>(batch.direct_nbf);
  const std::size_t mat_size = n * n;
  const std::size_t coord_stride = static_cast<std::size_t>(batch.total_atoms) * 3U;
  const auto* density_bounds =
      reinterpret_cast<const ShellPairDensityBounds*>(topo.shell_pair_density_bounds);

  const bool want_j = (mode != DirectRysForceMode::LongRangeOnly) && (cj != 0.0);
  const bool want_k = (mode == DirectRysForceMode::LongRangeOnly) ? (long_ck != 0.0)
                      : (mode == DirectRysForceMode::FusedRsh)    ? (ck != 0.0 || long_ck != 0.0)
                                                                  : (ck != 0.0);
  const bool need_full = (mode != DirectRysForceMode::LongRangeOnly);
  const bool need_lr =
      (mode == DirectRysForceMode::LongRangeOnly || mode == DirectRysForceMode::FusedRsh) &&
      (ck != 0.0 || long_ck != 0.0);
  const double force_tol = fmin(screening_tolerance, kForceDensityProductScreeningTolerance);
  const double prim_tol = (screening_tolerance > 0.0) ? (screening_tolerance * 1e-6) : 0.0;
  const unsigned spin_count = unrestricted ? 2U : 1U;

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
          q_bra * q_ket0 * sys_d_max < screening_tolerance ||
          q_bra * q_ket0 * sys_d_max * sys_d_max < force_tol) {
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
      const int ia = static_cast<int>(idx / kNB), ib = static_cast<int>(idx % kNB);
      const std::size_t i = ao_a + ia, j = ao_b + ib;
      s_Qab[idx] = schwarz_bounds[phys_off + matrix_index(i, j, n)];
      if (want_j) {
        const double* da = spin_density + spin_off;
        double sij = da[matrix_index(i, j, n)] + da[matrix_index(j, i, n)];
        if (unrestricted) {
          const double* db = da + mat_size;
          sij += db[matrix_index(i, j, n)] + db[matrix_index(j, i, n)];
        }
        s_Dab[idx] = kForceCartNorm[LA][ia] * kForceCartNorm[LB][ib] * sij;
      }
    }
    __syncwarp(sw_mask);

    double bra_fa_ch[3][3]{};
    double bra_fb_ch[3][3]{};

    for (std::uint32_t ket_pos = ket_begin; ket_pos < ket_end; ++ket_pos) {
      const std::uint32_t ket_pair = topo.pair_order[ket_pos];
      const double q_ket = topo.shell_pair_bounds[ket_pair];
      if (screening_tolerance > 0.0 &&
          (q_bra * q_ket < screening_tolerance || q_bra * q_ket * sys_d_max < screening_tolerance ||
           q_bra * q_ket * sys_d_max * sys_d_max < force_tol)) {
        break;
      }
      const std::int32_t raw_c = batch.shell_pair_first[ket_pair];
      const std::int32_t raw_d = batch.shell_pair_second[ket_pair];
      const bool ket_swap = batch.shell_angular[raw_c] < batch.shell_angular[raw_d];
      const std::int32_t sc = ket_swap ? raw_d : raw_c;
      const std::int32_t sd = ket_swap ? raw_c : raw_d;
      const std::int32_t atom_c = batch.shell_atoms[sc];
      const std::int32_t atom_d = batch.shell_atoms[sd];
      if (atom_a == atom_b && atom_a == atom_c && atom_a == atom_d) continue;

      const bool exchange_only = !want_j;
      const bool coulomb_only = !want_k;
      const bool survived =
          unrestricted
              ? direct_shell_quartet_survives_screening<true, DirectScreeningPurpose::Force>(
                    batch, bra_pair, ket_pair, screening_tolerance, topo.shell_pair_bounds,
                    density_bounds, nullptr, exchange_only, coulomb_only)
              : direct_shell_quartet_survives_screening<false, DirectScreeningPurpose::Force>(
                    batch, bra_pair, ket_pair, screening_tolerance, topo.shell_pair_bounds,
                    density_bounds, nullptr, exchange_only, coulomb_only);
      if (!survived) continue;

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

      for (unsigned idx = slane; idx < kNCD; idx += 8U) {
        const int ic = static_cast<int>(idx / kND), id = static_cast<int>(idx % kND);
        const std::size_t k = ao_c + ic, l = ao_d + id;
        s_Qcd[idx] = schwarz_bounds[phys_off + matrix_index(k, l, n)];
        if (want_j) {
          const double* da = spin_density + spin_off;
          double skl = da[matrix_index(k, l, n)] + da[matrix_index(l, k, n)];
          if (unrestricted) {
            const double* db = da + mat_size;
            skl += db[matrix_index(k, l, n)] + db[matrix_index(l, k, n)];
          }
          s_Dcd[idx] = sym * kForceCartNorm[LC][ic] * kForceCartNorm[LD][id] * skl;
        }
      }

      int local_sym = (want_k && !unrestricted) ? 1 : 0;
      if (want_k && !unrestricted) {
        const double* d0 = spin_density + spin_off;
        for (unsigned idx = slane; idx < kNAC; idx += 8U) {
          const int ia = static_cast<int>(idx / kNC), ic = static_cast<int>(idx % kNC);
          const double v1 = d0[matrix_index(ao_a + ia, ao_c + ic, n)];
          const double v2 = d0[matrix_index(ao_c + ic, ao_a + ia, n)];
          if (v1 != v2) local_sym = 0;
          s_Dac[idx] = (2.0 * sym) * kForceCartNorm[LA][ia] * kForceCartNorm[LC][ic] * v1;
        }
        for (unsigned idx = slane; idx < kNAD; idx += 8U) {
          const int ia = static_cast<int>(idx / kND), id = static_cast<int>(idx % kND);
          const double v1 = d0[matrix_index(ao_a + ia, ao_d + id, n)];
          const double v2 = d0[matrix_index(ao_d + id, ao_a + ia, n)];
          if (v1 != v2) local_sym = 0;
          s_Dad[idx] = (2.0 * sym) * kForceCartNorm[LA][ia] * kForceCartNorm[LD][id] * v1;
        }
        for (unsigned idx = slane; idx < kNBC; idx += 8U) {
          const int ib = static_cast<int>(idx / kNC), ic = static_cast<int>(idx % kNC);
          const double v1 = d0[matrix_index(ao_b + ib, ao_c + ic, n)];
          const double v2 = d0[matrix_index(ao_c + ic, ao_b + ib, n)];
          if (v1 != v2) local_sym = 0;
          s_Dbc[idx] = kForceCartNorm[LB][ib] * kForceCartNorm[LC][ic] * v1;
        }
        for (unsigned idx = slane; idx < kNBD; idx += 8U) {
          const int ib = static_cast<int>(idx / kND), id = static_cast<int>(idx % kND);
          const double v1 = d0[matrix_index(ao_b + ib, ao_d + id, n)];
          const double v2 = d0[matrix_index(ao_d + id, ao_b + ib, n)];
          if (v1 != v2) local_sym = 0;
          s_Dbd[idx] = kForceCartNorm[LB][ib] * kForceCartNorm[LD][id] * v1;
        }
      }
      __syncwarp(sw_mask);
      const bool sym_k_smem = want_k && (__all_sync(sw_mask, local_sym) != 0);

      double f_full_j[9]{};
      double f_full_k[9]{};
      double f_lr_k[9]{};

      for (std::int64_t pb = pb_begin; pb < pb_end; ++pb) {
        const PrimitivePairData bra = batch.shell_primitive_pairs[pb];
        const double p = bra.exponent_sum;
        const double inv_2p = 0.5 / p;
        const double alpha2 =
            2.0 * p * (bra_swap ? bra.second_product_scale : bra.first_product_scale);
        const double beta2 =
            2.0 * p * (bra_swap ? bra.first_product_scale : bra.second_product_scale);
        const double pax = bra.product_center.x - ax;
        const double pay = bra.product_center.y - ay;
        const double paz = bra.product_center.z - az;

        for (std::int64_t pk = pk_begin; pk < pk_end; ++pk) {
          const PrimitivePairData ket = batch.shell_primitive_pairs[pk];
          const double q = ket.exponent_sum;
          const double inv_2q = 0.5 / q;
          const double gamma2 =
              2.0 * q * (ket_swap ? ket.second_product_scale : ket.first_product_scale);
          const double pq_sum = p + q;
          const double inv_pq = 1.0 / pq_sum;
          const double rho = p * q * inv_pq;
          const double pqx = bra.product_center.x - ket.product_center.x;
          const double pqy = bra.product_center.y - ket.product_center.y;
          const double pqz = bra.product_center.z - ket.product_center.z;
          const double arg = rho * (pqx * pqx + pqy * pqy + pqz * pqz);
          const double prefactor = kNegTwoPi52 * bra.weighted_coefficient *
                                   ket.weighted_coefficient / (p * q * sqrt(pq_sum));
          const double eff_pref = (!need_full && need_lr)
                                      ? (prefactor * (omega / sqrt(rho + omega * omega)))
                                      : prefactor;
          if (fabs(eff_pref) <= prim_tol) continue;

          const bool lr_eq_full =
              need_lr && direct_rys_tables::direct_rys_lr_equals_full<kRoots>(arg, rho, omega);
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

          auto run_sw_op = [&](const double* roots_arr, const double* weights_arr, bool acc_j,
                               bool acc_fk, bool acc_lr) {
            for (int r0 = 0; r0 < kRoots; r0 += kRootBatch) {
              const int r_cnt = min(kRootBatch, kRoots - r0);
              if (slane < static_cast<unsigned>(r_cnt * 3)) {
                const int rl = static_cast<int>(slane / 3U);
                const int axis = static_cast<int>(slane % 3U);
                const int r = r0 + rl;
                const double t = roots_arr[r];
                const double t_over_sum = t * inv_pq;
                const double t_bra = t_over_sum * q;
                const double t_ket = t_over_sum * p;
                const double b10 = inv_2p * (1.0 - t_bra);
                const double b01 = inv_2q * (1.0 - t_ket);
                const double b00 = 0.5 * t_over_sum;
                const std::size_t off = static_cast<std::size_t>(rl * 3 + axis) * kGSize;
                if (axis == 0) {
                  fill_rys_1d_deriv_axis<LA, LB, LC, LD>(
                      1.0, pax - pqx * t_bra, qcx + pqx * t_ket, b10, b01, b00, abx, cdx, alpha2,
                      beta2, gamma2, s_G0 + off, s_GA + off, s_GB + off, s_GC + off);
                } else if (axis == 1) {
                  fill_rys_1d_deriv_axis<LA, LB, LC, LD>(
                      1.0, pay - pqy * t_bra, qcy + pqy * t_ket, b10, b01, b00, aby, cdy, alpha2,
                      beta2, gamma2, s_G0 + off, s_GA + off, s_GB + off, s_GC + off);
                } else {
                  fill_rys_1d_deriv_axis<LA, LB, LC, LD>(
                      prefactor * weights_arr[r], paz - pqz * t_bra, qcz + pqz * t_ket, b10, b01,
                      b00, abz, cdz, alpha2, beta2, gamma2, s_G0 + off, s_GA + off, s_GB + off,
                      s_GC + off);
                }
              }
              __syncwarp(sw_mask);

              for (int idx = static_cast<int>(slane); idx < kNTotal; idx += 8) {
                const int ab_idx = idx / kNCD, cd_idx = idx % kNCD;
                if (screening_tolerance > 0.0 &&
                    s_Qab[ab_idx] * s_Qcd[cd_idx] < screening_tolerance) {
                  continue;
                }
                const int ia = ab_idx / kNB, ib = ab_idx % kNB;
                const int ic = cd_idx / kND, id = cd_idx % kND;
                double wj_v = acc_j ? (s_Dab[ab_idx] * s_Dcd[cd_idx]) : 0.0;
                double wk_v = 0.0;
                if (acc_fk || acc_lr) {
                  if (sym_k_smem) {
                    wk_v = s_Dac[ia * kNC + ic] * s_Dbd[ib * kND + id] +
                           s_Dad[ia * kND + id] * s_Dbc[ib * kNC + ic];
                  } else {
                    const double sym_norm4 = sym * kForceCartNorm[LA][ia] * kForceCartNorm[LB][ib] *
                                             kForceCartNorm[LC][ic] * kForceCartNorm[LD][id];
                    double dummy_j = 0.0;
                    eval_component_density_weights_global(
                        n, mat_size, spin_off, unrestricted, spin_density, ao_a + ia, ao_b + ib,
                        ao_c + ic, ao_d + id, sym_norm4, false, true, dummy_j, wk_v);
                  }
                }
                if (wj_v == 0.0 && wk_v == 0.0) continue;

                const int ox = kForceCartLx[LA][ia] * kStrideA + kForceCartLx[LB][ib] * kStrideB +
                               kForceCartLx[LC][ic] * kStrideC + kForceCartLx[LD][id];
                const int oy = kForceCartLy[LA][ia] * kStrideA + kForceCartLy[LB][ib] * kStrideB +
                               kForceCartLy[LC][ic] * kStrideC + kForceCartLy[LD][id];
                const int oz = kForceCartLz[LA][ia] * kStrideA + kForceCartLz[LB][ib] * kStrideB +
                               kForceCartLz[LC][ic] * kStrideC + kForceCartLz[LD][id];
                double g[9]{};
                for (int rl = 0; rl < r_cnt; ++rl) {
                  const int rbase = rl * 3 * kGSize;
                  const double x0 = s_G0[rbase + ox];
                  const double y0 = s_G0[rbase + kGSize + oy];
                  const double z0 = s_G0[rbase + 2 * kGSize + oz];
                  const double yz = y0 * z0, xz = x0 * z0, xy = x0 * y0;
                  g[0] += s_GA[rbase + ox] * yz;
                  g[1] += s_GA[rbase + kGSize + oy] * xz;
                  g[2] += s_GA[rbase + 2 * kGSize + oz] * xy;
                  g[3] += s_GB[rbase + ox] * yz;
                  g[4] += s_GB[rbase + kGSize + oy] * xz;
                  g[5] += s_GB[rbase + 2 * kGSize + oz] * xy;
                  g[6] += s_GC[rbase + ox] * yz;
                  g[7] += s_GC[rbase + kGSize + oy] * xz;
                  g[8] += s_GC[rbase + 2 * kGSize + oz] * xy;
                }
                if (acc_j && wj_v != 0.0) {
#pragma unroll
                  for (int q9 = 0; q9 < 9; ++q9) f_full_j[q9] += wj_v * g[q9];
                }
                if (acc_fk && wk_v != 0.0) {
#pragma unroll
                  for (int q9 = 0; q9 < 9; ++q9) f_full_k[q9] += wk_v * g[q9];
                }
                if (acc_lr && wk_v != 0.0) {
#pragma unroll
                  for (int q9 = 0; q9 < 9; ++q9) f_lr_k[q9] += wk_v * g[q9];
                }
              }
              __syncwarp(sw_mask);
            }
          };

          if (do_full) {
            run_sw_op(s_roots_full, s_weights_full, want_j, want_k, need_lr && lr_eq_full);
          }
          if (do_lr) {
            run_sw_op(s_roots_lr, s_weights_lr, false, false, true);
          }
        }
      }

      auto sw_red9 = [&](double arr[9]) {
#pragma unroll
        for (int q9 = 0; q9 < 9; ++q9) {
          double v = arr[q9];
          for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(sw_mask, v, off);
          arr[q9] = v;
        }
      };
      auto emit_ket_and_accum_bra = [&](int ch, const double f9[9]) {
        double* dst = force_out + static_cast<std::size_t>(ch) * coord_stride;
        for (int ax_i = 0; ax_i < 3; ++ax_i) {
          const double fa = f9[ax_i];
          const double fb = f9[3 + ax_i];
          const double fc = f9[6 + ax_i];
          const double fd = -(fa + fb + fc);
          bra_fa_ch[ch][ax_i] += fa;
          bra_fb_ch[ch][ax_i] += fb;
          if (atom_c == atom_d) {
            const double fcd = fc + fd;
            if (fcd != 0.0) atomicAdd(dst + static_cast<std::size_t>(atom_c) * 3U + ax_i, fcd);
          } else {
            if (fc != 0.0) atomicAdd(dst + static_cast<std::size_t>(atom_c) * 3U + ax_i, fc);
            if (fd != 0.0) atomicAdd(dst + static_cast<std::size_t>(atom_d) * 3U + ax_i, fd);
          }
        }
      };

      if (mode == DirectRysForceMode::FullCombined) {
        double f_tot[9];
#pragma unroll
        for (int q9 = 0; q9 < 9; ++q9) f_tot[q9] = cj * f_full_j[q9] + ck * f_full_k[q9];
        sw_red9(f_tot);
        if (slane == 0U) emit_ket_and_accum_bra(0, f_tot);
      } else if (mode == DirectRysForceMode::LongRangeOnly) {
        if (long_ck != 0.0) {
          double out_lr[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_lr[q9] = long_ck * f_lr_k[q9];
          sw_red9(out_lr);
          if (slane == 0U) emit_ket_and_accum_bra(0, out_lr);
        }
      } else if (mode == DirectRysForceMode::FullSeparate) {
        if (cj != 0.0) {
          double out_j[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_j[q9] = cj * f_full_j[q9];
          sw_red9(out_j);
          if (slane == 0U) emit_ket_and_accum_bra(0, out_j);
        }
        if (ck != 0.0) {
          double out_k[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_k[q9] = ck * f_full_k[q9];
          sw_red9(out_k);
          if (slane == 0U) emit_ket_and_accum_bra(1, out_k);
        }
      } else {
        if (cj != 0.0) {
          double out_j[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_j[q9] = cj * f_full_j[q9];
          sw_red9(out_j);
          if (slane == 0U) emit_ket_and_accum_bra(0, out_j);
        }
        if (ck != 0.0) {
          double out_sr[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_sr[q9] = ck * (f_full_k[q9] - f_lr_k[q9]);
          sw_red9(out_sr);
          if (slane == 0U) emit_ket_and_accum_bra(1, out_sr);
        }
        if (long_ck != 0.0) {
          double out_lr[9];
#pragma unroll
          for (int q9 = 0; q9 < 9; ++q9) out_lr[q9] = long_ck * f_lr_k[q9];
          sw_red9(out_lr);
          if (slane == 0U) emit_ket_and_accum_bra(2, out_lr);
        }
      }
    }

    if (slane == 0U) {
      const int nch = (mode == DirectRysForceMode::FusedRsh)
                          ? 3
                          : ((mode == DirectRysForceMode::FullSeparate) ? 2 : 1);
      for (int ch = 0; ch < nch; ++ch) {
        double* dst = force_out + static_cast<std::size_t>(ch) * coord_stride;
        for (int ax_i = 0; ax_i < 3; ++ax_i) {
          if (atom_a == atom_b) {
            const double fab = bra_fa_ch[ch][ax_i] + bra_fb_ch[ch][ax_i];
            if (fab != 0.0) atomicAdd(dst + static_cast<std::size_t>(atom_a) * 3U + ax_i, fab);
          } else {
            if (bra_fa_ch[ch][ax_i] != 0.0)
              atomicAdd(dst + static_cast<std::size_t>(atom_a) * 3U + ax_i, bra_fa_ch[ch][ax_i]);
            if (bra_fb_ch[ch][ax_i] != 0.0)
              atomicAdd(dst + static_cast<std::size_t>(atom_b) * 3U + ax_i, bra_fb_ch[ch][ax_i]);
          }
        }
      }
    }
  }
}

template <int LA, int LB, int LC, int LD>
cudaError_t launch_one_rys_force_class(const DirectRysForceLaunch& req, unsigned /*cls*/) {
  constexpr int kNTotal =
      force_cart_count(LA) * force_cart_count(LB) * force_cart_count(LC) * force_cart_count(LD);
  const unsigned raw_blocks = req.worker_blocks > 0U ? req.worker_blocks : 680U;
  if constexpr (kNTotal <= 16) {
    const unsigned blocks = raw_blocks < 680U ? raw_blocks : 680U;
    direct_rys_force_small_kernel<LA, LB, LC, LD><<<blocks, kRysForceThreads, 0, req.stream>>>(
        req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
        req.spin_density, req.active, req.force_out, req.mode, req.coulomb_coefficient,
        req.exchange_coefficient, req.long_exchange_coefficient, req.omega);
  } else if constexpr (kNTotal <= 81) {
    const unsigned blocks = (raw_blocks * 2U) < 1360U ? (raw_blocks * 2U) : 1360U;
    direct_rys_force_subwarp_kernel<LA, LB, LC, LD, 8><<<blocks, 64U, 0, req.stream>>>(
        req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
        req.spin_density, req.active, req.force_out, req.mode, req.coulomb_coefficient,
        req.exchange_coefficient, req.long_exchange_coefficient, req.omega);
  } else if constexpr (kNTotal <= 180) {
    const unsigned blocks = raw_blocks < 680U ? raw_blocks : 680U;
    direct_rys_force_warp_kernel<LA, LB, LC, LD, 4><<<blocks, 128U, 0, req.stream>>>(
        req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
        req.spin_density, req.active, req.force_out, req.mode, req.coulomb_coefficient,
        req.exchange_coefficient, req.long_exchange_coefficient, req.omega);
  } else if constexpr (kNTotal <= 360) {
    const unsigned blocks = raw_blocks < 1360U ? raw_blocks : 1360U;
    direct_rys_force_warp_kernel<LA, LB, LC, LD, 2><<<blocks, 64U, 0, req.stream>>>(
        req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
        req.spin_density, req.active, req.force_out, req.mode, req.coulomb_coefficient,
        req.exchange_coefficient, req.long_exchange_coefficient, req.omega);
  } else {
    const unsigned blocks = raw_blocks < 680U ? raw_blocks : 680U;
    direct_rys_force_cta_kernel<LA, LB, LC, LD><<<blocks, kRysForceThreads, 0, req.stream>>>(
        req.batch, req.topology, req.screening_tolerance, req.schwarz_bounds, req.unrestricted,
        req.spin_density, req.active, req.force_out, req.mode, req.coulomb_coefficient,
        req.exchange_coefficient, req.long_exchange_coefficient, req.omega);
  }
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_direct_rys_derivatives(const DirectRysForceLaunch& req) {
  if (!req.topology || !req.schwarz_bounds || !req.spin_density || !req.force_out) {
    return cudaErrorInvalidValue;
  }
  const std::uint64_t active_mask = req.present_class_mask & ~req.skip_class_mask;
  if (active_mask == 0ULL) return cudaSuccess;
  cudaError_t err = cudaSuccess;

#define LAUNCH_RYS_FORCE(CLS, LA, LB, LC, LD)                     \
  do {                                                            \
    if (active_mask & (std::uint64_t{1} << (CLS))) {              \
      err = launch_one_rys_force_class<LA, LB, LC, LD>(req, CLS); \
      if (err != cudaSuccess) return err;                         \
    }                                                             \
  } while (0)

  LAUNCH_RYS_FORCE(0, 0, 0, 0, 0);
  LAUNCH_RYS_FORCE(1, 1, 0, 0, 0);
  LAUNCH_RYS_FORCE(2, 1, 0, 1, 0);
  LAUNCH_RYS_FORCE(3, 1, 1, 0, 0);
  LAUNCH_RYS_FORCE(4, 1, 1, 1, 0);
  LAUNCH_RYS_FORCE(5, 1, 1, 1, 1);
  LAUNCH_RYS_FORCE(6, 2, 0, 0, 0);
  LAUNCH_RYS_FORCE(7, 2, 0, 1, 0);
  LAUNCH_RYS_FORCE(8, 2, 0, 1, 1);
  LAUNCH_RYS_FORCE(9, 2, 0, 2, 0);
  LAUNCH_RYS_FORCE(10, 2, 1, 0, 0);
  LAUNCH_RYS_FORCE(11, 2, 1, 1, 0);
  LAUNCH_RYS_FORCE(12, 2, 1, 1, 1);
  LAUNCH_RYS_FORCE(13, 2, 1, 2, 0);
  LAUNCH_RYS_FORCE(14, 2, 1, 2, 1);
  LAUNCH_RYS_FORCE(15, 2, 2, 0, 0);
  LAUNCH_RYS_FORCE(16, 2, 2, 1, 0);
  LAUNCH_RYS_FORCE(17, 2, 2, 1, 1);
  LAUNCH_RYS_FORCE(18, 2, 2, 2, 0);
  LAUNCH_RYS_FORCE(19, 2, 2, 2, 1);
  LAUNCH_RYS_FORCE(20, 2, 2, 2, 2);
  LAUNCH_RYS_FORCE(21, 3, 0, 0, 0);
  LAUNCH_RYS_FORCE(22, 3, 0, 1, 0);
  LAUNCH_RYS_FORCE(23, 3, 0, 1, 1);
  LAUNCH_RYS_FORCE(24, 3, 0, 2, 0);
  LAUNCH_RYS_FORCE(25, 3, 0, 2, 1);
  LAUNCH_RYS_FORCE(26, 3, 0, 2, 2);
  LAUNCH_RYS_FORCE(27, 3, 0, 3, 0);
  LAUNCH_RYS_FORCE(28, 3, 1, 0, 0);
  LAUNCH_RYS_FORCE(29, 3, 1, 1, 0);
  LAUNCH_RYS_FORCE(30, 3, 1, 1, 1);
  LAUNCH_RYS_FORCE(31, 3, 1, 2, 0);
  LAUNCH_RYS_FORCE(32, 3, 1, 2, 1);
  LAUNCH_RYS_FORCE(33, 3, 1, 2, 2);
  LAUNCH_RYS_FORCE(34, 3, 1, 3, 0);
  LAUNCH_RYS_FORCE(35, 3, 1, 3, 1);
  LAUNCH_RYS_FORCE(36, 3, 2, 0, 0);
  LAUNCH_RYS_FORCE(37, 3, 2, 1, 0);
  LAUNCH_RYS_FORCE(38, 3, 2, 1, 1);
  LAUNCH_RYS_FORCE(39, 3, 2, 2, 0);
  LAUNCH_RYS_FORCE(40, 3, 2, 2, 1);
  LAUNCH_RYS_FORCE(41, 3, 2, 2, 2);
  LAUNCH_RYS_FORCE(42, 3, 2, 3, 0);
  LAUNCH_RYS_FORCE(43, 3, 2, 3, 1);
  LAUNCH_RYS_FORCE(44, 3, 2, 3, 2);
  LAUNCH_RYS_FORCE(45, 3, 3, 0, 0);
  LAUNCH_RYS_FORCE(46, 3, 3, 1, 0);
  LAUNCH_RYS_FORCE(47, 3, 3, 1, 1);
  LAUNCH_RYS_FORCE(48, 3, 3, 2, 0);
  LAUNCH_RYS_FORCE(49, 3, 3, 2, 1);
  LAUNCH_RYS_FORCE(50, 3, 3, 2, 2);
  LAUNCH_RYS_FORCE(51, 3, 3, 3, 0);
  LAUNCH_RYS_FORCE(52, 3, 3, 3, 1);
  LAUNCH_RYS_FORCE(53, 3, 3, 3, 2);
  LAUNCH_RYS_FORCE(54, 3, 3, 3, 3);

#undef LAUNCH_RYS_FORCE
  return cudaSuccess;
}

}  // namespace generativeqc::scf::cuda_execution
