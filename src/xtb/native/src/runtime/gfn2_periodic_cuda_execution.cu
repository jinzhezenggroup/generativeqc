#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

#include "core/periodic_cell.hpp"
#include "data/parameters/gfn2.hpp"
#include "dft/dispersion/d4_math.hpp"
#include "dft/dispersion/d4_reference.hpp"
#include "generated_gfn2_aes2_native.cuh"
#include "generated_gfn2_es3_native.cuh"
#include "generated_gfn2_h0_native.hpp"
#include "generated_gfn2_pair_native.hpp"
#include "generated_gfn2_sdq_cuda.cuh"
#include "model/common/integrals.hpp"
#include "model/gfn2/aes2.hpp"
#include "model/gfn2/basis.hpp"
#include "model/gfn2/coordination.hpp"
#include "model/gfn2/es2.hpp"
#include "model/gfn2/es3.hpp"
#include "model/gfn2/h0.hpp"
#include "model/gfn2/repulsion.hpp"
#include "model/gfn2/wavefunction.hpp"
#include "runtime/cuda_atomic.cuh"
#include "runtime/gfn2_periodic_cuda_execution.hpp"
#include "runtime/nvidia_host_api/generativeqc_nvidia_host_api.h"

namespace generativeqc::xtb::detail {
namespace {

using generativeqc::core::LatticeTranslation;
using generativeqc::core::PeriodicCell;
using generativeqc::core::ReciprocalVector;
using generativeqc::core::WignerSeitzImage;
using generativeqc::runtime::atomic_add_fp64;
using namespace generativeqc::xtb::detail::gfn2;
namespace d4_shared = ::generativeqc::dft::dispersion;
namespace d4_math = ::generativeqc::dft::dispersion::math;

constexpr double kPi = 3.141592653589793238462643383279502884;
constexpr double kSqrtPi = 1.772453850905516027298167483341145182;
constexpr double kSqrtThree = 1.732050807568877293527446341505872367;
constexpr double kCnCutoffBohr = 25.0;
constexpr double kRepulsionCutoffBohr = 25.0;
constexpr double kAes2DampingCutoffBohr = 100.0;
constexpr double kD4CnCutoffBohr = 30.0;
constexpr double kD4TwoBodyCutoffBohr = 50.0;
constexpr double kD4AtmCutoffBohr = 25.0;
constexpr double kD4CutoffSwitchWidthBohr = 0.05;
constexpr double kEwaldEs2Tolerance = 1.0e-15;
constexpr double kEwaldAes2Tolerance = 1.0e-12;
constexpr double kMinimumDistanceSquared = 1.0e-12;
constexpr double kEwaldZeroDistanceEps = 1.4901161193847656e-8;  // sqrt(DBL_EPSILON)
constexpr double kLatticeMatchTolerance = 1.0e-12;
constexpr int kMaxCartBlock = 36;

// --- Device POD helpers -----------------------------------------------------

struct DeviceVec3 {
  double x, y, z;
};

struct DeviceRecipVec {
  double gx, gy, gz, g2, weight;
};

struct DeviceWsImage {
  double vx, vy, vz, r2, weight;
  double wg[3];
  double ws[9];
};

struct DevicePeriodicCell {
  double lattice[9];
  double inv_lattice[9];
  double volume;
};

struct DeviceAtmNeighbor {
  std::int32_t atom;
  double dx, dy, dz, r2, r, w_cut, dw_over_r;
};

constexpr std::int32_t kMaxBroydenHistory = 64;
constexpr int kSccBlockThreads = 256;

struct DeviceSccStatus {
  double total_energy;
  double internal_energy;
  double core_energy;
  double es2_energy;
  double es3_energy;
  double aes2_energy;
  double d4_two_body_energy;
  double d4_atm_energy;
  double repulsion_energy;
  double entropy_energy;
  double rms_dq;
  double delta_e;
  std::int32_t converged;
  std::int32_t failed;
};

// Ensures async host/device transfers on a persistent CUDA stream finish before
// local staging buffers unwind on early error returns or exceptions.
struct StreamDrainGuard {
  cudaStream_t stream = nullptr;
  bool armed = true;

  void disarm() noexcept { armed = false; }

  ~StreamDrainGuard() noexcept {
    if (armed && stream != nullptr) {
      (void)cudaStreamSynchronize(stream);
    }
  }
};

template <typename T>
struct DeviceBuf {
  T* ptr = nullptr;
  std::size_t capacity = 0;

  DeviceBuf() = default;
  ~DeviceBuf() { release(); }
  DeviceBuf(const DeviceBuf&) = delete;
  DeviceBuf& operator=(const DeviceBuf&) = delete;

  void release() noexcept {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      capacity = 0;
    }
  }

  cudaError_t ensure(std::size_t count, cudaStream_t stream = nullptr) noexcept {
    if (count <= capacity) return cudaSuccess;
    if (ptr != nullptr && stream != nullptr) {
      // Drain in-flight work on `stream` before freeing the existing buffer.
      const cudaError_t sync_err = cudaStreamSynchronize(stream);
      if (sync_err != cudaSuccess) return sync_err;
    }
    release();
    if (count == 0) return cudaSuccess;
    const cudaError_t err = cudaMalloc(&ptr, count * sizeof(T));
    if (err == cudaSuccess) capacity = count;
    return err;
  }

  cudaError_t upload(const T* host, std::size_t count, cudaStream_t stream) noexcept {
    const cudaError_t err = ensure(count, stream);
    if (err != cudaSuccess || count == 0) return err;
    return cudaMemcpyAsync(ptr, host, count * sizeof(T), cudaMemcpyHostToDevice, stream);
  }
};

// --- Host/device math helpers -----------------------------------------------

__host__ __device__ inline double smooth_outer_cutoff(double r, double cutoff, double width) {
  const double start = cutoff - width;
  if (r <= start) return 1.0;
  if (r >= cutoff) return 0.0;
  const double u = (r - start) / width;
  const double u2 = u * u;
  const double u3 = u2 * u;
  return 1.0 - u3 * (10.0 - 15.0 * u + 6.0 * u2);
}

__host__ __device__ inline double smooth_outer_cutoff_derivative(double r, double cutoff,
                                                                 double width) {
  const double start = cutoff - width;
  if (r <= start || r >= cutoff) return 0.0;
  const double u = (r - start) / width;
  const double om = 1.0 - u;
  return -30.0 * (u * u * om * om) / width;
}

__device__ inline void frac_to_cart_dev(const DevicePeriodicCell& cell, double fx, double fy,
                                        double fz, double& cx, double& cy, double& cz) {
  cx = fx * cell.lattice[0] + fy * cell.lattice[3] + fz * cell.lattice[6];
  cy = fx * cell.lattice[1] + fy * cell.lattice[4] + fz * cell.lattice[7];
  cz = fx * cell.lattice[2] + fy * cell.lattice[5] + fz * cell.lattice[8];
}

__device__ inline void min_image_diff_dev(const DevicePeriodicCell& cell, double ax, double ay,
                                          double az, double bx, double by, double bz, double& dx,
                                          double& dy, double& dz) {
  const double rx = ax - bx;
  const double ry = ay - by;
  const double rz = az - bz;
  double fx = rx * cell.inv_lattice[0] + ry * cell.inv_lattice[3] + rz * cell.inv_lattice[6];
  double fy = rx * cell.inv_lattice[1] + ry * cell.inv_lattice[4] + rz * cell.inv_lattice[7];
  double fz = rx * cell.inv_lattice[2] + ry * cell.inv_lattice[5] + rz * cell.inv_lattice[8];
  fx -= nearbyint(fx);
  fy -= nearbyint(fy);
  fz -= nearbyint(fz);
  frac_to_cart_dev(cell, fx, fy, fz, dx, dy, dz);
}

__device__ inline int cart_count_dev(std::uint8_t l) {
  const int li = static_cast<int>(l);
  return (li + 1) * (li + 2) / 2;
}

__device__ inline int sph_count_dev(std::uint8_t l) { return 2 * static_cast<int>(l) + 1; }

__device__ inline double sph_coeff_dev(std::uint8_t l, int sph, int cart) {
  if (l == 0u) return (sph == 0 && cart == 0) ? 1.0 : 0.0;
  if (l == 1u) {
    const int sel = (sph == 0) ? 1 : ((sph == 1) ? 2 : 0);
    return (cart == sel) ? 1.0 : 0.0;
  }
  if (sph == 0) return (cart == 1) ? kSqrtThree : 0.0;
  if (sph == 1) return (cart == 4) ? kSqrtThree : 0.0;
  if (sph == 2) return (cart == 0 || cart == 3) ? -0.5 : ((cart == 5) ? 1.0 : 0.0);
  if (sph == 3) return (cart == 2) ? kSqrtThree : 0.0;
  return (cart == 0) ? 0.5 * kSqrtThree : ((cart == 3) ? -0.5 * kSqrtThree : 0.0);
}

__device__ inline void add_virial_radial_dev(double* virial, double dx, double dy, double dz,
                                             double scale) {
  const double v[3]{dx, dy, dz};
  for (int a = 0; a < 3; ++a) {
    const double sa = scale * v[a];
    atomic_add_fp64(virial + 3 * a + 0, sa * v[0]);
    atomic_add_fp64(virial + 3 * a + 1, sa * v[1]);
    atomic_add_fp64(virial + 3 * a + 2, sa * v[2]);
  }
}

// Host Ewald cutoff search (matches gfn2_periodic_cpu_execution.cpp).
double ewald_dir_term(double r, double alpha, bool multipole) {
  if (r <= 0.0) return std::numeric_limits<double>::infinity();
  const double ar = alpha * r;
  if (!multipole) return std::erfc(ar) / r;
  const double g1 = 1.0 / r;
  const double g2 = g1 * g1;
  const double g3 = g2 * g1;
  const double g5 = g3 * g2;
  const double erfc_val = std::erfc(ar);
  const double exp_val = (2.0 * alpha / kSqrtPi) * r * std::exp(-ar * ar);
  return std::max((erfc_val + exp_val) * g3,
                  (erfc_val + exp_val * (1.0 + (2.0 / 3.0) * ar * ar)) * g5);
}

double ewald_rec_term(double g, double alpha, double volume, bool multipole) {
  if (g <= 0.0) return std::numeric_limits<double>::infinity();
  const double g2 = g * g;
  const double base = (4.0 * kPi / volume) * std::exp(-g2 / (4.0 * alpha * alpha)) / g2;
  return multipole ? base * std::max(g, g2) : base;
}

template <typename Fn>
double search_ewald_cutoff(Fn&& fn, double tol) {
  double lo = 0.0;
  double hi = 1.0;
  while (fn(hi) > tol && hi < 1.0e5) hi *= 2.0;
  for (int it = 0; it < 64; ++it) {
    const double mid = 0.5 * (lo + hi);
    if (fn(mid) > tol)
      lo = mid;
    else
      hi = mid;
  }
  return hi;
}

double select_ewald_alpha(const PeriodicCell& cell, bool multipole) {
  const double vol = cell.volume();
  const double optimal = std::sqrt(kPi) / std::cbrt(vol);
  double alpha = std::clamp(optimal, 0.05, 0.8);
  if (multipole) alpha = std::clamp(0.85 * alpha, 0.05, 0.65);
  return std::round(alpha * 32.0) / 32.0;
}

// --- CUDA kernels: geometry & integrals -------------------------------------

__global__ void periodic_cn_repulsion_kernel(
    std::int32_t nat, const std::int32_t* atomic_numbers, const double* positions,
    const double* cov_radius, const double* rep_sqrt_alpha, const double* rep_eff_charge,
    const std::uint8_t* rep_light, DevicePeriodicCell cell, std::int32_t bx, std::int32_t by,
    std::int32_t bz, double* cn_out, double* repulsion_energy_out, std::int32_t* error_flag) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t n_pairs = nat * (nat + 1) / 2;
  if (pair_idx >= n_pairs) return;

  // Map triangular index to (i, j) with 0 <= j <= i < nat.
  std::int32_t i = static_cast<std::int32_t>(
      floor(0.5 * (sqrt(1.0 + 8.0 * static_cast<double>(pair_idx)) - 1.0)));
  while ((i + 1) * (i + 2) / 2 <= pair_idx) ++i;
  while (i * (i + 1) / 2 > pair_idx) --i;
  const std::int32_t j = pair_idx - i * (i + 1) / 2;
  const bool same_atom = (i == j);

  double base_x = 0.0, base_y = 0.0, base_z = 0.0;
  if (!same_atom) {
    min_image_diff_dev(cell, positions[3 * i], positions[3 * i + 1], positions[3 * i + 2],
                       positions[3 * j], positions[3 * j + 1], positions[3 * j + 2], base_x, base_y,
                       base_z);
  }
  const double rad_sum = cov_radius[i] + cov_radius[j];
  const bool light_pair = (rep_light[i] != 0u && rep_light[j] != 0u);
  const double pair_alpha = rep_sqrt_alpha[i] * rep_sqrt_alpha[j];
  const double pair_charge = rep_eff_charge[i] * rep_eff_charge[j];
  const double rep_weight = same_atom ? 0.5 : 1.0;

  const std::int32_t nx_len = 2 * bx + 1;
  const std::int32_t ny_len = 2 * by + 1;
  const std::int32_t nz_len = 2 * bz + 1;
  const std::int32_t total_t = nx_len * ny_len * nz_len;

  constexpr double cn_cut_sq = kCnCutoffBohr * kCnCutoffBohr;
  constexpr double rep_cut_sq = kRepulsionCutoffBohr * kRepulsionCutoffBohr;

  double local_cn = 0.0;
  double local_rep = 0.0;
  for (std::int32_t tid = static_cast<std::int32_t>(threadIdx.x); tid < total_t;
       tid += static_cast<std::int32_t>(blockDim.x)) {
    const std::int32_t nz = (tid % nz_len) - bz;
    const std::int32_t ny = ((tid / nz_len) % ny_len) - by;
    const std::int32_t nx = (tid / (ny_len * nz_len)) - bx;
    if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;

    double tx, ty, tz;
    frac_to_cart_dev(cell, static_cast<double>(nx), static_cast<double>(ny),
                     static_cast<double>(nz), tx, ty, tz);
    const double dx = base_x + tx;
    const double dy = base_y + ty;
    const double dz = base_z + tz;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 < kMinimumDistanceSquared) {
      atomicExch(error_flag, 1);
      continue;
    }
    if (r2 > cn_cut_sq && r2 > rep_cut_sq) continue;
    const double r = sqrt(r2);
    if (r2 <= cn_cut_sq) {
      generated::Gfn2CoordinationPairResult cn_pair{};
      if (!generated::evaluate_gfn2_coordination_pair(r, rad_sum, cn_pair)) {
        atomicCAS(error_flag, 0, 2);
      } else {
        local_cn += cn_pair.value;
      }
    }
    if (r2 <= rep_cut_sq) {
      generated::Gfn2RepulsionPairResult rep_pair{};
      if (!generated::evaluate_gfn2_repulsion_pair(r, pair_alpha, pair_charge, light_pair,
                                                   rep_pair)) {
        atomicCAS(error_flag, 0, 2);
      } else {
        local_rep += rep_weight * rep_pair.energy;
      }
    }
  }
  if (local_cn != 0.0) {
    atomic_add_fp64(cn_out + i, local_cn);
    if (!same_atom) atomic_add_fp64(cn_out + j, local_cn);
  }
  if (local_rep != 0.0) {
    atomic_add_fp64(repulsion_energy_out, local_rep);
  }
  (void)atomic_numbers;
}

__global__ void periodic_one_electron_kernel(
    std::int32_t nsh, std::int32_t norb, const std::int64_t* shell_to_atom,
    const std::int64_t* shell_orb_offsets, const std::int64_t* shell_prim_offsets,
    const std::uint8_t* ang_mom, const double* prim_exp, const double* prim_coeff,
    const double* positions, const double* cn, const double* h0_levels, const double* h0_cn_scale,
    const double* h0_radii, const double* h0_poly, const double* h0_pair_scale,
    double integral_cutoff, double max_int_cut_sq, DevicePeriodicCell cell, std::int32_t bx,
    std::int32_t by, std::int32_t bz, double* overlap, double* core_h, double* dipole_int,
    double* quad_int, std::int32_t* error_flag) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  if (pair_idx >= nsh * nsh) return;
  const std::int32_t bs = pair_idx / nsh;
  const std::int32_t ks = pair_idx % nsh;
  const std::int32_t bra_atom = static_cast<std::int32_t>(shell_to_atom[bs]);
  const std::int32_t ket_atom = static_cast<std::int32_t>(shell_to_atom[ks]);
  const bool same_atom = (bra_atom == ket_atom);

  const std::uint8_t bra_l = ang_mom[bs];
  const std::uint8_t ket_l = ang_mom[ks];
  const int bra_cart = cart_count_dev(bra_l);
  const int ket_cart = cart_count_dev(ket_l);
  const int cart_block = bra_cart * ket_cart;
  const int bra_sph = sph_count_dev(bra_l);
  const int ket_sph = sph_count_dev(ket_l);
  const std::int32_t bra_orb = static_cast<std::int32_t>(shell_orb_offsets[bs]);
  const std::int32_t ket_orb = static_cast<std::int32_t>(shell_orb_offsets[ks]);
  const std::int64_t mat_elems = static_cast<std::int64_t>(norb) * static_cast<std::int64_t>(norb);

  double base_x = 0.0, base_y = 0.0, base_z = 0.0;
  if (!same_atom) {
    min_image_diff_dev(cell, positions[3 * ket_atom], positions[3 * ket_atom + 1],
                       positions[3 * ket_atom + 2], positions[3 * bra_atom],
                       positions[3 * bra_atom + 1], positions[3 * bra_atom + 2], base_x, base_y,
                       base_z);
  }

  const std::int64_t bra_p0 = shell_prim_offsets[bs];
  const std::int64_t bra_p1 = shell_prim_offsets[bs + 1];
  const std::int64_t ket_p0 = shell_prim_offsets[ks];
  const std::int64_t ket_p1 = shell_prim_offsets[ks + 1];

  __shared__ double sh_s[kMaxCartBlock];
  __shared__ double sh_h0[kMaxCartBlock];
  __shared__ double sh_mp[9 * kMaxCartBlock];

  const int tid = static_cast<int>(threadIdx.x);
  double acc_s = 0.0;
  double acc_h0 = 0.0;
  double acc_mp[9] = {};

  if (tid < cart_block) {
    const int bc = tid / ket_cart;
    const int kc = tid % ket_cart;

    generated::Gfn2H0PairInput h0_in{};
    h0_in.first_shell_level = h0_levels[bs];
    h0_in.second_shell_level = h0_levels[ks];
    h0_in.first_cn_scale = h0_cn_scale[bs];
    h0_in.second_cn_scale = h0_cn_scale[ks];
    h0_in.first_cn = cn[bra_atom];
    h0_in.second_cn = cn[ket_atom];
    h0_in.first_radius = h0_radii[bra_atom];
    h0_in.second_radius = h0_radii[ket_atom];
    h0_in.first_polynomial = h0_poly[bs];
    h0_in.second_polynomial = h0_poly[ks];
    h0_in.pair_scale = h0_pair_scale[bs * nsh + ks];

    for (std::int32_t nx = -bx; nx <= bx; ++nx) {
      for (std::int32_t ny = -by; ny <= by; ++ny) {
        for (std::int32_t nz = -bz; nz <= bz; ++nz) {
          const bool is_onsite = same_atom && nx == 0 && ny == 0 && nz == 0;
          double tx, ty, tz;
          frac_to_cart_dev(cell, static_cast<double>(nx), static_cast<double>(ny),
                           static_cast<double>(nz), tx, ty, tz);
          const double vec[3]{base_x + tx, base_y + ty, base_z + tz};
          const double r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
          if (!is_onsite && r2 < kMinimumDistanceSquared) {
            atomicExch(error_flag, 1);
            continue;
          }
          if (r2 > max_int_cut_sq) continue;

          double s_img = 0.0;
          double mp_img[9] = {};
          bool any_prim = false;
          for (std::int64_t kp = ket_p0; kp < ket_p1; ++kp) {
            const double ka = prim_exp[kp];
            for (std::int64_t bp = bra_p0; bp < bra_p1; ++bp) {
              const double ba = prim_exp[bp];
              const double prod = (ka * ba * r2) / (ka + ba);
              if (prod > integral_cutoff) continue;
              any_prim = true;
              generated::Gfn2SdqPrimitive prim{};
              if (!generated::evaluate_gfn2_sdq_values_primitive(
                      static_cast<unsigned>(bra_l), static_cast<unsigned>(ket_l),
                      static_cast<unsigned>(bc), static_cast<unsigned>(kc), ba, ka, vec, prim)) {
                atomicCAS(error_flag, 0, 2);
                continue;
              }
              const double w = prim_coeff[kp] * prim_coeff[bp];
              s_img += w * prim.values[0];
              for (int c = 0; c < 9; ++c) mp_img[c] += w * prim.values[c + 1];
            }
          }
          if (!any_prim) continue;

          double h0_fac = 0.0;
          bool ok = false;
          if (is_onsite) {
            ok = generated::evaluate_gfn2_h0_onsite_factor(h0_in, h0_fac);
          } else {
            h0_in.distance = sqrt(r2);
            ok = generated::evaluate_gfn2_h0_offsite_factor(h0_in, h0_fac);
          }
          if (!ok || !isfinite(h0_fac)) {
            atomicCAS(error_flag, 0, 2);
            continue;
          }
          acc_s += s_img;
          acc_h0 += s_img * h0_fac;
          for (int c = 0; c < 9; ++c) acc_mp[c] += mp_img[c];
        }
      }
    }
    sh_s[tid] = acc_s;
    sh_h0[tid] = acc_h0;
    for (int c = 0; c < 9; ++c) sh_mp[c * kMaxCartBlock + tid] = acc_mp[c];
  }
  __syncthreads();

  const int sph_block = bra_sph * ket_sph;
  if (tid < sph_block) {
    const int bsph = tid / ket_sph;
    const int ksph = tid % ket_sph;
    double val_s = 0.0, val_h0 = 0.0;
    double val_mp[9] = {};
    for (int bc = 0; bc < bra_cart; ++bc) {
      const double cb = sph_coeff_dev(bra_l, bsph, bc);
      if (cb == 0.0) continue;
      for (int kc = 0; kc < ket_cart; ++kc) {
        const double ck = sph_coeff_dev(ket_l, ksph, kc);
        if (ck == 0.0) continue;
        const double w = cb * ck;
        const int idx = bc * ket_cart + kc;
        val_s += w * sh_s[idx];
        val_h0 += w * sh_h0[idx];
        for (int c = 0; c < 9; ++c) val_mp[c] += w * sh_mp[c * kMaxCartBlock + idx];
      }
    }
    const std::int64_t mat_idx =
        static_cast<std::int64_t>(bra_orb + bsph) * norb + (ket_orb + ksph);
    overlap[mat_idx] = val_s;
    core_h[mat_idx] = val_h0;
    for (int c = 0; c < 3; ++c) dipole_int[c * mat_elems + mat_idx] = val_mp[c];
    for (int c = 0; c < 6; ++c) quad_int[c * mat_elems + mat_idx] = val_mp[c + 3];
  }
}

__global__ void symmetrize_pair_matrices_kernel(std::int32_t norb, double* a, double* b) {
  const std::int32_t idx = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= norb * norb) return;
  const std::int32_t r = idx / norb;
  const std::int32_t c = idx % norb;
  if (r >= c) return;
  const std::int32_t ji = c * norb + r;
  const double sa = 0.5 * (a[idx] + a[ji]);
  a[idx] = sa;
  a[ji] = sa;
  if (b != nullptr) {
    const double sb = 0.5 * (b[idx] + b[ji]);
    b[idx] = sb;
    b[ji] = sb;
  }
}

__global__ void periodic_es2_matrix_kernel(std::int32_t nat, std::int32_t nsh,
                                           const std::int64_t* atom_shell_offsets,
                                           const double* shell_hardness, const DeviceVec3* dtrans,
                                           std::int32_t n_dtrans, const DeviceRecipVec* rtrans,
                                           std::int32_t n_rtrans, const std::int32_t* ws_offsets,
                                           const DeviceWsImage* ws_images, double alpha,
                                           double dir_cut, double vol, double* es2_matrix) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t n_pairs = nat * (nat + 1) / 2;
  if (pair_idx >= n_pairs) return;

  std::int32_t i = static_cast<std::int32_t>(
      floor(0.5 * (sqrt(1.0 + 8.0 * static_cast<double>(pair_idx)) - 1.0)));
  while ((i + 1) * (i + 2) / 2 <= pair_idx) ++i;
  while (i * (i + 1) / 2 > pair_idx) --i;
  const std::int32_t j = pair_idx - i * (i + 1) / 2;
  const bool same_atom = (i == j);

  double evx = 0.0, evy = 0.0, evz = 0.0;
  const std::int32_t ws_b = ws_offsets[pair_idx];
  const std::int32_t ws_e = ws_offsets[pair_idx + 1];
  if (!same_atom && ws_b < ws_e) {
    evx = ws_images[ws_b].vx;
    evy = ws_images[ws_b].vy;
    evz = ws_images[ws_b].vz;
  }

  __shared__ double sh_sum[256];
  double local_ewald = 0.0;
  for (std::int32_t t = static_cast<std::int32_t>(threadIdx.x); t < n_dtrans;
       t += static_cast<std::int32_t>(blockDim.x)) {
    const double vx = evx + dtrans[t].x;
    const double vy = evy + dtrans[t].y;
    const double vz = evz + dtrans[t].z;
    const double r = sqrt(vx * vx + vy * vy + vz * vz);
    if (r >= kEwaldZeroDistanceEps && r <= dir_cut) {
      local_ewald += erfc(alpha * r) / r;
    }
  }
  for (std::int32_t g = static_cast<std::int32_t>(threadIdx.x); g < n_rtrans;
       g += static_cast<std::int32_t>(blockDim.x)) {
    const double gv = rtrans[g].gx * evx + rtrans[g].gy * evy + rtrans[g].gz * evz;
    local_ewald += cos(gv) * rtrans[g].weight;
  }
  sh_sum[threadIdx.x] = local_ewald;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sh_sum[threadIdx.x] += sh_sum[threadIdx.x + stride];
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    const double self_ewald = same_atom ? (-2.0 * alpha / kSqrtPi) : 0.0;
    const double bg_ewald = -kPi / (vol * alpha * alpha);
    const double ewald_ij = sh_sum[0] + self_ewald + bg_ewald;

    const std::int64_t si0 = atom_shell_offsets[i];
    const std::int64_t si1 = atom_shell_offsets[i + 1];
    const std::int64_t sj0 = atom_shell_offsets[j];
    const std::int64_t sj1 = atom_shell_offsets[j + 1];
    for (std::int64_t si = si0; si < si1; ++si) {
      for (std::int64_t sj = sj0; sj < sj1; ++sj) {
        if (same_atom && sj > si) continue;
        const double gam = 0.5 * (shell_hardness[si] + shell_hardness[sj]);
        const double inv_gam2 = 1.0 / (gam * gam);
        double stmp = 0.0;
        if (!same_atom) {
          for (std::int32_t k = ws_b; k < ws_e; ++k) {
            const double r2 = ws_images[k].r2;
            const double r = sqrt(r2);
            if (r >= kEwaldZeroDistanceEps) {
              stmp += ws_images[k].weight * (1.0 / sqrt(r2 + inv_gam2) - 1.0 / r);
            }
          }
        }
        const double val = ewald_ij + stmp + (same_atom ? gam : 0.0);
        es2_matrix[si * nsh + sj] = val;
        es2_matrix[sj * nsh + si] = val;
      }
    }
  }
}

__global__ void compute_aes2_mrad_kernel(std::int32_t nat, const double* cn,
                                         const double* multipole_radius,
                                         const double* multipole_valence_cn, double* mrad,
                                         double* dmrad_dcn) {
  const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i >= nat) return;
  const double kexp = parameters::gfn2::kGlobal.multipole_kexp;
  const double arg =
      kexp * (cn[i] - multipole_valence_cn[i] - parameters::gfn2::kGlobal.multipole_shift);
  const double logistic = (arg >= 0.0) ? (1.0 / (1.0 + exp(-arg))) : (exp(arg) / (1.0 + exp(arg)));
  const double span = parameters::gfn2::kGlobal.multipole_rmax - multipole_radius[i];
  mrad[i] = multipole_radius[i] + span * logistic;
  dmrad_dcn[i] = span * kexp * logistic * (1.0 - logistic);
}

__global__ void periodic_aes2_matrices_kernel(std::int32_t nat, const double* mrad,
                                              const DeviceVec3* dtrans_damp, std::int32_t n_dtrans,
                                              const DeviceRecipVec* rtrans, std::int32_t n_rtrans,
                                              const std::int32_t* ws_offsets,
                                              const DeviceWsImage* ws_images, double alpha,
                                              double damp_cut_sq, double ewald_cut_sq,
                                              double* amat_sd, double* amat_dd, double* amat_sq) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t n_pairs = nat * (nat + 1) / 2;
  if (pair_idx >= n_pairs) return;

  std::int32_t i = static_cast<std::int32_t>(
      floor(0.5 * (sqrt(1.0 + 8.0 * static_cast<double>(pair_idx)) - 1.0)));
  while ((i + 1) * (i + 2) / 2 <= pair_idx) ++i;
  while (i * (i + 1) / 2 > pair_idx) --i;
  const std::int32_t j = pair_idx - i * (i + 1) / 2;
  const bool same_atom = (i == j);
  const double rho = 0.5 * (mrad[i] + mrad[j]);
  const double two_alpha_over_sqrtpi = 2.0 * alpha / kSqrtPi;

  const std::int32_t ws_b = ws_offsets[pair_idx];
  const std::int32_t ws_e = ws_offsets[pair_idx + 1];
  const std::int32_t n_ws = same_atom ? 1 : (ws_e - ws_b);

  // 15 independent components: sd[3], dd_sym[6] (xx,xy,xz,yy,yz,zz), sq[6] (xx,xy,yy,xz,yz,zz).
  double acc[15] = {};
  for (std::int32_t wi = 0; wi < n_ws; ++wi) {
    const double w = same_atom ? 1.0 : ws_images[ws_b + wi].weight;
    const double bx = same_atom ? 0.0 : ws_images[ws_b + wi].vx;
    const double by = same_atom ? 0.0 : ws_images[ws_b + wi].vy;
    const double bz = same_atom ? 0.0 : ws_images[ws_b + wi].vz;

    double loc[15] = {};
    for (std::int32_t g = static_cast<std::int32_t>(threadIdx.x); g < n_rtrans;
         g += static_cast<std::int32_t>(blockDim.x)) {
      const double gx = rtrans[g].gx;
      const double gy = rtrans[g].gy;
      const double gz = rtrans[g].gz;
      const double gv = gx * bx + gy * by + gz * bz;
      const double expk = rtrans[g].weight;
      const double cosk = cos(gv) * expk;
      if (!same_atom) {
        const double sink = sin(gv) * expk;
        loc[0] += gx * sink;
        loc[1] += gy * sink;
        loc[2] += gz * sink;
      }
      const double gxx = gx * gx, gxy = gx * gy, gxz = gx * gz;
      const double gyy = gy * gy, gyz = gy * gz, gzz = gz * gz;
      loc[3] += gxx * cosk;
      loc[4] += gxy * cosk;
      loc[5] += gxz * cosk;
      loc[6] += gyy * cosk;
      loc[7] += gyz * cosk;
      loc[8] += gzz * cosk;
      const double mc3 = -cosk / 3.0;
      loc[9] += mc3 * gxx;
      loc[10] += mc3 * (2.0 * gxy);
      loc[11] += mc3 * gyy;
      loc[12] += mc3 * (2.0 * gxz);
      loc[13] += mc3 * (2.0 * gyz);
      loc[14] += mc3 * gzz;
    }

    for (std::int32_t t = static_cast<std::int32_t>(threadIdx.x); t < n_dtrans;
         t += static_cast<std::int32_t>(blockDim.x)) {
      const double vx = bx + dtrans_damp[t].x;
      const double vy = by + dtrans_damp[t].y;
      const double vz = bz + dtrans_damp[t].z;
      const double r2 = vx * vx + vy * vy + vz * vz;
      if (r2 < kEwaldZeroDistanceEps * kEwaldZeroDistanceEps || r2 > damp_cut_sq) continue;
      const double r = sqrt(r2);
      const double g1 = 1.0 / r;
      const double g2 = g1 * g1;
      const double g3 = g2 * g1;
      const double g5 = g3 * g2;

      const double rr = rho * g1;
      const double rr2 = rr * rr;
      const double rr3 = rr2 * rr;
      const double rr4 = rr2 * rr2;
      const double dm3 = -6.0 * rr3 / (1.0 + 6.0 * rr3);
      const double dm5 = -6.0 * rr4 / (1.0 + 6.0 * rr4);

      double ew3 = 0.0, ew5 = 0.0;
      if (r2 <= ewald_cut_sq) {
        const double arg = alpha * r;
        const double arg2 = arg * arg;
        const double erfc_val = erfc(arg);
        const double exp_term = two_alpha_over_sqrtpi * r * exp(-arg2);
        ew3 = (erfc_val + exp_term) * g3;
        ew5 = (erfc_val + exp_term * (1.0 + (2.0 / 3.0) * arg2)) * g5;
      }
      const double k3_tot = dm3 * g3 + ew3;
      const double k3_dd = dm5 * g3 + ew3;
      const double k5_tot = dm5 * g5 + ew5;

      if (!same_atom) {
        loc[0] += vx * k3_tot;
        loc[1] += vy * k3_tot;
        loc[2] += vz * k3_tot;
      }
      const double vxx = vx * vx, vxy = vx * vy, vxz = vx * vz;
      const double vyy = vy * vy, vyz = vy * vz, vzz = vz * vz;
      const double tk5 = 3.0 * k5_tot;
      loc[3] += k3_dd - tk5 * vxx;
      loc[4] -= tk5 * vxy;
      loc[5] -= tk5 * vxz;
      loc[6] += k3_dd - tk5 * vyy;
      loc[7] -= tk5 * vyz;
      loc[8] += k3_dd - tk5 * vzz;

      const double tk3 = k3_dd / 3.0;
      loc[9] += vxx * k5_tot - tk3;
      loc[10] += 2.0 * vxy * k5_tot;
      loc[11] += vyy * k5_tot - tk3;
      loc[12] += 2.0 * vxz * k5_tot;
      loc[13] += 2.0 * vyz * k5_tot;
      loc[14] += vzz * k5_tot - tk3;
    }

    for (int c = 0; c < 15; ++c) acc[c] += w * loc[c];
  }

  __shared__ double sh_red[15][128];
  for (int c = 0; c < 15; ++c) sh_red[c][threadIdx.x] = acc[c];
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      for (int c = 0; c < 15; ++c) sh_red[c][threadIdx.x] += sh_red[c][threadIdx.x + stride];
    }
    __syncthreads();
  }

  if (threadIdx.x == 0) {
    double m[15];
    for (int c = 0; c < 15; ++c) m[c] = sh_red[c][0];
    if (same_atom) {
      const double a3 = alpha * alpha * alpha;
      const double dd_self = -4.0 / 3.0 * a3 / kSqrtPi;
      const double sq_self = 4.0 / 9.0 * a3 / kSqrtPi;
      m[3] += dd_self;
      m[6] += dd_self;
      m[8] += dd_self;
      m[9] += sq_self;
      m[11] += sq_self;
      m[14] += sq_self;
    }
    const std::int32_t ij = i * nat + j;
    const std::int32_t ji = j * nat + i;
    for (int c = 0; c < 3; ++c) {
      amat_sd[ij * 3 + c] = m[c];
      amat_sd[ji * 3 + c] = same_atom ? 0.0 : -m[c];
    }
    const double dd[9]{m[3], m[4], m[5], m[4], m[6], m[7], m[5], m[7], m[8]};
    for (int c = 0; c < 9; ++c) {
      amat_dd[ij * 9 + c] = dd[c];
      amat_dd[ji * 9 + c] = dd[c];
    }
    for (int c = 0; c < 6; ++c) {
      amat_sq[ij * 6 + c] = m[9 + c];
      amat_sq[ji * 6 + c] = m[9 + c];
    }
  }
}

__global__ void periodic_d4_geometry_kernel(std::int32_t nat, const std::int32_t* atomic_numbers,
                                            const double* positions,
                                            d4_shared::D4Parameters d4_params,
                                            d4_shared::D4Tables d4_tables, DevicePeriodicCell cell,
                                            std::int32_t bx, std::int32_t by, std::int32_t bz,
                                            double* d4_cn, double* d4_pair_damping,
                                            std::int32_t* error_flag) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t n_pairs = nat * (nat + 1) / 2;
  if (pair_idx >= n_pairs) return;

  std::int32_t i = static_cast<std::int32_t>(
      floor(0.5 * (sqrt(1.0 + 8.0 * static_cast<double>(pair_idx)) - 1.0)));
  while ((i + 1) * (i + 2) / 2 <= pair_idx) ++i;
  while (i * (i + 1) / 2 > pair_idx) --i;
  const std::int32_t j = pair_idx - i * (i + 1) / 2;
  const bool same_atom = (i == j);

  const auto& elem_i = d4_tables.elements[atomic_numbers[i] - 1];
  const auto& elem_j = d4_tables.elements[atomic_numbers[j] - 1];
  const auto cn_param = d4_math::coordination_parameters(elem_i, elem_j);
  const double rrij = d4_math::pair_rr(elem_i, elem_j);
  const double damp_r0 = d4_math::damping_radius(elem_i, elem_j, d4_params.a1, d4_params.a2);

  double base_x = 0.0, base_y = 0.0, base_z = 0.0;
  if (!same_atom) {
    min_image_diff_dev(cell, positions[3 * i], positions[3 * i + 1], positions[3 * i + 2],
                       positions[3 * j], positions[3 * j + 1], positions[3 * j + 2], base_x, base_y,
                       base_z);
  }

  const std::int32_t nx_len = 2 * bx + 1;
  const std::int32_t ny_len = 2 * by + 1;
  const std::int32_t nz_len = 2 * bz + 1;
  const std::int32_t total_t = nx_len * ny_len * nz_len;

  constexpr double cn_cut_sq = kD4CnCutoffBohr * kD4CnCutoffBohr;
  constexpr double tb_cut_sq = kD4TwoBodyCutoffBohr * kD4TwoBodyCutoffBohr;

  double local_cn = 0.0;
  double local_damp = 0.0;
  for (std::int32_t tid = static_cast<std::int32_t>(threadIdx.x); tid < total_t;
       tid += static_cast<std::int32_t>(blockDim.x)) {
    const std::int32_t nz = (tid % nz_len) - bz;
    const std::int32_t ny = ((tid / nz_len) % ny_len) - by;
    const std::int32_t nx = (tid / (ny_len * nz_len)) - bx;
    if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;

    double tx, ty, tz;
    frac_to_cart_dev(cell, static_cast<double>(nx), static_cast<double>(ny),
                     static_cast<double>(nz), tx, ty, tz);
    const double dx = base_x + tx;
    const double dy = base_y + ty;
    const double dz = base_z + tz;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 < kMinimumDistanceSquared) {
      atomicExch(error_flag, 1);
      continue;
    }
    if (r2 > tb_cut_sq) continue;
    const double dist = sqrt(r2);
    if (r2 <= cn_cut_sq) {
      local_cn += d4_math::coordination_pair(cn_param, dist).value;
    }
    const double w_cut = smooth_outer_cutoff(dist, kD4TwoBodyCutoffBohr, kD4CutoffSwitchWidthBohr);
    if (w_cut > 0.0) {
      local_damp +=
          w_cut * d4_math::pair_damping(r2, rrij, damp_r0, d4_params.s6, d4_params.s8).value;
    }
  }

  __shared__ double sh_damp[256];
  sh_damp[threadIdx.x] = local_damp;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) sh_damp[threadIdx.x] += sh_damp[threadIdx.x + stride];
    __syncthreads();
  }
  if (local_cn != 0.0) {
    atomic_add_fp64(d4_cn + i, local_cn);
    if (!same_atom) atomic_add_fp64(d4_cn + j, local_cn);
  }
  if (threadIdx.x == 0) {
    d4_pair_damping[i * nat + j] = sh_damp[0];
    d4_pair_damping[j * nat + i] = sh_damp[0];
  }
}

__global__ void prepare_d4_zero_tables_kernel(
    std::int32_t nat, const std::int32_t* atomic_numbers, const double* d4_cn,
    d4_shared::D4Parameters d4_params, d4_shared::D4Tables d4_tables, double* weights, double* w_cn,
    double* w_q, d4_shared::D4CachedPairCoefficient* c6_zero_mat, double* r0_mat) {
  if (blockIdx.x != 0) return;
  const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t stride = static_cast<std::int32_t>(blockDim.x);
  for (std::int32_t i = tid; i < nat; i += stride) {
    d4_math::atom_weights(d4_tables.elements[atomic_numbers[i] - 1], d4_tables.references, d4_cn[i],
                          0.0, true, d4_params.ga, d4_params.gc, weights + 7 * i, w_cn + 7 * i,
                          w_q + 7 * i);
  }
  __syncthreads();
  const std::int64_t total_pairs = static_cast<std::int64_t>(nat) * nat;
  for (std::int64_t idx = tid; idx < total_pairs; idx += stride) {
    const std::int32_t i = static_cast<std::int32_t>(idx / nat);
    const std::int32_t j = static_cast<std::int32_t>(idx % nat);
    const auto& elem_i = d4_tables.elements[atomic_numbers[i] - 1];
    const auto& elem_j = d4_tables.elements[atomic_numbers[j] - 1];
    c6_zero_mat[idx] =
        d4_shared::d4_cached_pair_coefficient(i, j, atomic_numbers, d4_tables, weights, w_cn, w_q);
    r0_mat[idx] = d4_math::damping_radius(elem_i, elem_j, d4_params.a1, d4_params.a2);
  }
}

__global__ void count_or_fill_atm_neighbors_kernel(std::int32_t nat, const double* positions,
                                                   DevicePeriodicCell cell, std::int32_t bx,
                                                   std::int32_t by, std::int32_t bz, bool fill_mode,
                                                   std::int32_t* counts,
                                                   const std::int32_t* offsets,
                                                   DeviceAtmNeighbor* neighbors) {
  const std::int32_t i = static_cast<std::int32_t>(blockIdx.x);
  if (i >= nat || threadIdx.x != 0) return;

  constexpr double atm_cut_sq = kD4AtmCutoffBohr * kD4AtmCutoffBohr;
  std::int32_t out_pos = fill_mode ? offsets[i] : 0;
  std::int32_t count = 0;
  const double rix = positions[3 * i], riy = positions[3 * i + 1], riz = positions[3 * i + 2];

  for (std::int32_t j = 0; j < nat; ++j) {
    const bool same_atom = (i == j);
    double base_x = 0.0, base_y = 0.0, base_z = 0.0;
    if (!same_atom) {
      min_image_diff_dev(cell, positions[3 * j], positions[3 * j + 1], positions[3 * j + 2], rix,
                         riy, riz, base_x, base_y, base_z);
    }
    for (std::int32_t nx = -bx; nx <= bx; ++nx) {
      for (std::int32_t ny = -by; ny <= by; ++ny) {
        for (std::int32_t nz = -bz; nz <= bz; ++nz) {
          if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;
          double tx, ty, tz;
          frac_to_cart_dev(cell, static_cast<double>(nx), static_cast<double>(ny),
                           static_cast<double>(nz), tx, ty, tz);
          const double dx = base_x + tx;
          const double dy = base_y + ty;
          const double dz = base_z + tz;
          const double r2 = dx * dx + dy * dy + dz * dz;
          if (r2 <= atm_cut_sq && r2 >= kMinimumDistanceSquared) {
            const double r = sqrt(r2);
            const double w = smooth_outer_cutoff(r, kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr);
            if (w > 0.0) {
              if (fill_mode) {
                const double dw =
                    smooth_outer_cutoff_derivative(r, kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr);
                neighbors[out_pos++] = {j, dx, dy, dz, r2, r, w, dw / r};
              }
              ++count;
            }
          }
        }
      }
    }
  }
  if (!fill_mode) counts[i] = count;
}

__global__ void periodic_d4_atm_energy_kernel(std::int32_t nat, const std::int32_t* nbr_offsets,
                                              const DeviceAtmNeighbor* neighbors,
                                              const d4_shared::D4CachedPairCoefficient* c6_zero_mat,
                                              const double* r0_mat, double s9,
                                              double* atm_energy_out) {
  const std::int32_t i = static_cast<std::int32_t>(blockIdx.y);
  if (i >= nat) return;
  const std::int32_t b = nbr_offsets[i];
  const std::int32_t e = nbr_offsets[i + 1];
  const std::int32_t n = e - b;
  const std::int32_t p = static_cast<std::int32_t>(blockIdx.x);
  if (p >= n) return;

  constexpr double atm_cut_sq = kD4AtmCutoffBohr * kD4AtmCutoffBohr;
  const DeviceAtmNeighbor np = neighbors[b + p];
  const double c6_ip = c6_zero_mat[i * nat + np.atom].c6;
  const double r0_ip = r0_mat[i * nat + np.atom];

  double local_sum = 0.0;
  for (std::int32_t q = p + 1 + static_cast<std::int32_t>(threadIdx.x); q < n;
       q += static_cast<std::int32_t>(blockDim.x)) {
    const DeviceAtmNeighbor nq = neighbors[b + q];
    const double djk_x = nq.dx - np.dx;
    const double djk_y = nq.dy - np.dy;
    const double djk_z = nq.dz - np.dz;
    const double rjk2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
    if (rjk2 < kMinimumDistanceSquared || rjk2 > atm_cut_sq) continue;
    const double w_jk = smooth_outer_cutoff(sqrt(rjk2), kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr);
    if (w_jk <= 0.0) continue;
    const auto atm = d4_math::atm_response<false, false>(
        np.r2, nq.r2, rjk2, r0_ip, r0_mat[i * nat + nq.atom], r0_mat[np.atom * nat + nq.atom],
        c6_ip, c6_zero_mat[i * nat + nq.atom].c6, c6_zero_mat[np.atom * nat + nq.atom].c6, s9);
    local_sum += (np.w_cut * nq.w_cut * w_jk) * atm.energy;
  }
  if (local_sum != 0.0) {
    atomic_add_fp64(atm_energy_out, local_sum / 3.0);
  }
}

// --- CUDA kernels: device-resident SCC loop ---------------------------------

__global__ void scc_potentials_kernel(
    std::int32_t nat, std::int32_t nsh, const std::int32_t* atomic_numbers,
    const double* es2_matrix, const double* es3_gamma3, const double* amat_sd,
    const double* amat_dd, const double* amat_sq, const double* aes2_dk, const double* aes2_qk,
    const double* d4_cn, const double* d4_pair_damping, d4_shared::D4Parameters d4_params,
    d4_shared::D4Tables d4_tables, double* d4_w, double* d4_w_cn, double* d4_w_q, const double* qsh,
    const double* qat, const double* dipole, const double* quadrupole, double* vsh_out,
    double* vat_out, double* vd_out, double* vq_out, std::int32_t* error_flag) {
  if (blockIdx.x != 0) return;
  const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t stride = static_cast<std::int32_t>(blockDim.x);

  // 1. ES2 + ES3 shell potentials (parallel across shells).
  for (std::int32_t s = tid; s < nsh; s += stride) {
    double acc = 0.0;
    const double* row = es2_matrix + s * nsh;
    for (std::int32_t t = 0; t < nsh; ++t) acc += row[t] * qsh[t];
    double es3_v = 0.0;
    if (!generated::evaluate_gfn2_es3_potential(es3_gamma3[s], qsh[s], &es3_v)) {
      atomicExch(error_flag, 2);
      continue;
    }
    vsh_out[s] = acc + es3_v;
  }

  // 2. AES2 atomic potentials and D4 per-atom reference weights (parallel across atoms).
  for (std::int32_t i = tid; i < nat; i += stride) {
    d4_math::atom_weights(d4_tables.elements[atomic_numbers[i] - 1], d4_tables.references, d4_cn[i],
                          qat[i], false, d4_params.ga, d4_params.gc, d4_w + 7 * i, d4_w_cn + 7 * i,
                          d4_w_q + 7 * i);

    double vq_i = 0.0;
    double vd_i[3] = {0.0, 0.0, 0.0};
    double vQ_i[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (std::int32_t j = 0; j < nat; ++j) {
      const std::int32_t ij = i * nat + j;
      const double qj = qat[j];
      const double* dj = dipole + j * 3;
      const double* Qj = quadrupole + j * 6;
      const double* m_sd = amat_sd + ij * 3;
      const double* m_dd = amat_dd + ij * 9;
      const double* m_sq = amat_sq + ij * 6;

      vq_i += m_sd[0] * dj[0] + m_sd[1] * dj[1] + m_sd[2] * dj[2];
      vd_i[0] -= m_sd[0] * qj;
      vd_i[1] -= m_sd[1] * qj;
      vd_i[2] -= m_sd[2] * qj;

      vd_i[0] += m_dd[0] * dj[0] + m_dd[1] * dj[1] + m_dd[2] * dj[2];
      vd_i[1] += m_dd[3] * dj[0] + m_dd[4] * dj[1] + m_dd[5] * dj[2];
      vd_i[2] += m_dd[6] * dj[0] + m_dd[7] * dj[1] + m_dd[8] * dj[2];

      for (int c = 0; c < 6; ++c) {
        vq_i += m_sq[c] * Qj[c];
        vQ_i[c] += qj * m_sq[c];
      }
    }
    generated::Gfn2AES2OnsitePotentialResult onsite{};
    if (!generated::evaluate_gfn2_aes2_onsite_potential(aes2_dk[i], aes2_qk[i], dipole + i * 3,
                                                        quadrupole + i * 6, onsite)) {
      atomicExch(error_flag, 2);
      continue;
    }
    vat_out[i] = vq_i;
    for (int c = 0; c < 3; ++c) vd_out[i * 3 + c] = vd_i[c] + onsite.dipole[c];
    for (int c = 0; c < 6; ++c) vq_out[i * 6 + c] = vQ_i[c] + onsite.quadrupole[c];
  }
  __syncthreads();
  if (*error_flag != 0) return;

  // 3. Periodic D4 two-body SCC atomic potential (parallel across atoms, atomic-free).
  // Since d4_pair_damping is symmetric and dC6(i,j)/dq_i == dC6(j,i)/dq_i, summing
  // -coeff(i,j).first_charge * damp over all j matches the lower-triangle scatter exactly.
  for (std::int32_t i = tid; i < nat; i += stride) {
    double d4_pot = 0.0;
    const double* damp_row = d4_pair_damping + i * nat;
    for (std::int32_t j = 0; j < nat; ++j) {
      const double damp = damp_row[j];
      if (damp == 0.0) continue;
      const auto coeff = d4_shared::d4_cached_pair_coefficient(i, j, atomic_numbers, d4_tables,
                                                               d4_w, d4_w_cn, d4_w_q);
      d4_pot -= coeff.first_charge * damp;
    }
    vat_out[i] += d4_pot;
  }
}

__global__ void build_mulliken_hamiltonian_kernel(
    std::int32_t norb, const std::int64_t* orb_to_shell, const std::int64_t* orb_to_atom,
    const double* core_h, const double* overlap, const double* dipole_int, const double* quad_int,
    const double* vsh, const double* vat, const double* vd, const double* vQ, double* hamiltonian) {
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
  const std::int64_t mat_elems = static_cast<std::int64_t>(norb) * norb;
  if (idx >= mat_elems) return;

  const std::int32_t r = static_cast<std::int32_t>(idx / norb);
  const std::int32_t c = static_cast<std::int32_t>(idx % norb);
  const std::int64_t idx_t = static_cast<std::int64_t>(c) * norb + r;
  const std::int32_t sr = static_cast<std::int32_t>(orb_to_shell[r]);
  const std::int32_t sc = static_cast<std::int32_t>(orb_to_shell[c]);
  const std::int32_t ar = static_cast<std::int32_t>(orb_to_atom[r]);
  const std::int32_t ac = static_cast<std::int32_t>(orb_to_atom[c]);

  const double v_r = vsh[sr] + vat[ar];
  const double v_c = vsh[sc] + vat[ac];
  double h_val = core_h[idx] - 0.5 * (v_r + v_c) * overlap[idx];

  double mp_shift = 0.0;
  for (int k = 0; k < 3; ++k) {
    mp_shift += vd[ac * 3 + k] * dipole_int[k * mat_elems + idx] +
                vd[ar * 3 + k] * dipole_int[k * mat_elems + idx_t];
  }
  for (int k = 0; k < 6; ++k) {
    mp_shift += vQ[ac * 6 + k] * quad_int[k * mat_elems + idx] +
                vQ[ar * 6 + k] * quad_int[k * mat_elems + idx_t];
  }
  hamiltonian[idx] = h_val - 0.5 * mp_shift;
}

__device__ inline double fermi_occ_dev(double e, double mu, double kt) {
  const double x = (e - mu) / kt;
  if (x > 50.0) return 0.0;
  if (x < -50.0) return 1.0;
  return 1.0 / (1.0 + exp(x));
}

__device__ inline double solve_fermi_channel_dev(std::int32_t norb, const double* evals,
                                                 double n_elec, double kt, double* occ_out) {
  if (n_elec <= 0.0) {
    for (std::int32_t k = 0; k < norb; ++k) occ_out[k] = 0.0;
    return 0.0;
  }
  if (n_elec >= static_cast<double>(norb)) {
    for (std::int32_t k = 0; k < norb; ++k) occ_out[k] = 1.0;
    return 0.0;
  }
  if (kt <= 1.0e-14) {
    double rem = n_elec;
    for (std::int32_t k = 0; k < norb; ++k) {
      const double f = rem >= 1.0 ? 1.0 : (rem > 0.0 ? rem : 0.0);
      occ_out[k] = f;
      rem -= f;
    }
    return 0.0;
  }
  double lo = evals[0] - 40.0 * kt;
  double hi = evals[norb - 1] + 40.0 * kt;
  for (int it = 0; it < 120; ++it) {
    const double mid = 0.5 * (lo + hi);
    double sum = 0.0;
    for (std::int32_t k = 0; k < norb; ++k) sum += fermi_occ_dev(evals[k], mid, kt);
    if (sum < n_elec)
      lo = mid;
    else
      hi = mid;
  }
  const double mu = 0.5 * (lo + hi);
  double ent_e = 0.0;
  for (std::int32_t k = 0; k < norb; ++k) {
    const double f = fermi_occ_dev(evals[k], mu, kt);
    occ_out[k] = f;
    if (f > 1.0e-15 && f < 1.0 - 1.0e-15) {
      ent_e += kt * (f * log(f) + (1.0 - f) * log(1.0 - f));
    }
  }
  return ent_e;
}

__global__ void fermi_occupations_kernel(std::int32_t norb, const double* evals, double n_alpha,
                                         double n_beta, double kt, double* occ_tot,
                                         double* entropy_energy_out) {
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    // Reuse second half of occ_tot buffer (allocated 2*norb) for beta channel.
    double* occ_a = occ_tot;
    double* occ_b = occ_tot + norb;
    const double ea = solve_fermi_channel_dev(norb, evals, n_alpha, kt, occ_a);
    const double eb = solve_fermi_channel_dev(norb, evals, n_beta, kt, occ_b);
    for (std::int32_t k = 0; k < norb; ++k) occ_a[k] += occ_b[k];
    *entropy_energy_out = ea + eb;
  }
}

__global__ void scale_mo_columns_kernel(std::int32_t norb, const double* c_col, const double* evals,
                                        const double* occ_tot, double* c_f, double* c_fe) {
  const std::int64_t idx =
      static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<std::int64_t>(threadIdx.x);
  const std::int64_t n2 = static_cast<std::int64_t>(norb) * norb;
  if (idx >= n2) return;
  // Column-major: column k is MO index (idx / norb).
  const std::int32_t mo = static_cast<std::int32_t>(idx / norb);
  const double f = occ_tot[mo];
  const double c = c_col[idx];
  c_f[idx] = f * c;
  c_fe[idx] = (f * evals[mo]) * c;
}

__global__ void mulliken_populations_kernel(
    std::int32_t nat, std::int32_t nsh, std::int32_t norb, const std::int64_t* atom_shell_offsets,
    const std::int64_t* shell_orb_offsets, const double* ref_shell_occ, const double* density,
    const double* overlap, const double* dipole_int, const double* quad_int, double* raw_qsh,
    double* raw_qat, double* raw_dipole, double* raw_quadrupole) {
  const std::int32_t atom = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
  if (atom >= nat) return;
  const std::int64_t mat_elems = static_cast<std::int64_t>(norb) * norb;

  const std::int64_t sh0 = atom_shell_offsets[atom];
  const std::int64_t sh1 = atom_shell_offsets[atom + 1];
  double q_atom = 0.0;
  double dip[3] = {0.0, 0.0, 0.0};
  double quad[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  for (std::int64_t s = sh0; s < sh1; ++s) {
    const std::int64_t o0 = shell_orb_offsets[s];
    const std::int64_t o1 = shell_orb_offsets[s + 1];
    double p_shell = 0.0;
    for (std::int64_t ket = o0; ket < o1; ++ket) {
      for (std::int64_t bra = 0; bra < norb; ++bra) {
        const std::int64_t idx = bra * norb + ket;
        const double p = density[idx];
        p_shell += p * overlap[idx];
        for (int c = 0; c < 3; ++c) dip[c] -= p * dipole_int[c * mat_elems + idx];
        for (int c = 0; c < 6; ++c) quad[c] -= p * quad_int[c * mat_elems + idx];
      }
    }
    const double qs = ref_shell_occ[s] - p_shell;
    raw_qsh[s] = qs;
    q_atom += qs;
  }
  raw_qat[atom] = q_atom;
  for (int c = 0; c < 3; ++c) raw_dipole[atom * 3 + c] = dip[c];
  for (int c = 0; c < 6; ++c) raw_quadrupole[atom * 6 + c] = quad[c];
}

// Device modified-Broyden mixer + variational energy evaluation (1 block of kSccBlockThreads).
__global__ void scc_energy_and_mix_kernel(
    std::int32_t nat, std::int32_t nsh, std::int32_t norb, std::int32_t iter, std::int32_t max_hist,
    double damping, double energy_tol, double charge_tol, const std::int32_t* atomic_numbers,
    const std::int64_t* atom_shell_offsets, const double* core_h, const double* density,
    const double* es2_matrix, const double* es3_gamma3, const double* amat_sd,
    const double* amat_dd, const double* amat_sq, const double* aes2_dk, const double* aes2_qk,
    const double* d4_cn, const double* d4_pair_damping, d4_shared::D4Parameters d4_params,
    d4_shared::D4Tables d4_tables, double* d4_w, double* d4_w_cn, double* d4_w_q,
    const double* repulsion_energy_ptr, const double* atm_energy_ptr,
    const double* entropy_energy_ptr, const double* raw_qsh, const double* raw_qat,
    const double* raw_dipole, const double* raw_quadrupole, double* qsh, double* qat,
    double* dipole, double* quadrupole, double* prev_x, double* prev_f, double* df_hist,
    double* u_hist, double* omega_hist, double* broyden_a, double* prev_total_e,
    DeviceSccStatus* status_out) {
  if (blockIdx.x != 0) return;

  __shared__ double sh_red[kSccBlockThreads];
  __shared__ double sh_rhs[kMaxBroydenHistory];
  __shared__ double sh_gamma[kMaxBroydenHistory];
  __shared__ int sh_failed;
  __shared__ int sh_solve_ok;

  const int tid = static_cast<int>(threadIdx.x);
  const int stride = static_cast<int>(blockDim.x);
  if (tid == 0) sh_failed = 0;
  __syncthreads();

  auto block_sum = [&](double val) -> double {
    sh_red[tid] = val;
    __syncthreads();
    for (int s = kSccBlockThreads / 2; s > 0; s >>= 1) {
      if (tid < s) sh_red[tid] += sh_red[tid + s];
      __syncthreads();
    }
    const double out = sh_red[0];
    __syncthreads();
    return out;
  };
  auto block_max = [&](double val) -> double {
    sh_red[tid] = val;
    __syncthreads();
    for (int s = kSccBlockThreads / 2; s > 0; s >>= 1) {
      if (tid < s && sh_red[tid + s] > sh_red[tid]) sh_red[tid] = sh_red[tid + s];
      __syncthreads();
    }
    const double out = sh_red[0];
    __syncthreads();
    return out;
  };

  // 1. Evaluate variational SCC energy at raw multipoles in parallel across the block.
  double local_core = 0.0;
  const std::int64_t n2 = static_cast<std::int64_t>(norb) * norb;
  for (std::int64_t idx = tid; idx < n2; idx += stride) local_core += density[idx] * core_h[idx];
  const double core_e = block_sum(local_core);

  double local_es2 = 0.0;
  double local_es3 = 0.0;
  for (std::int32_t s = tid; s < nsh; s += stride) {
    double dot = 0.0;
    const double* row = es2_matrix + s * nsh;
    for (std::int32_t t = 0; t < nsh; ++t) dot += row[t] * raw_qsh[t];
    local_es2 += 0.5 * raw_qsh[s] * dot;
    double term = 0.0;
    if (!generated::evaluate_gfn2_es3_energy(es3_gamma3[s], raw_qsh[s], &term)) {
      atomicExch(&sh_failed, 1);
      continue;
    }
    local_es3 += term;
  }
  const double es2_e = block_sum(local_es2);
  const double es3_e = block_sum(local_es3);

  double local_aes2 = 0.0;
  for (std::int32_t i = tid; i < nat; i += stride) {
    d4_math::atom_weights(d4_tables.elements[atomic_numbers[i] - 1], d4_tables.references, d4_cn[i],
                          raw_qat[i], false, d4_params.ga, d4_params.gc, d4_w + 7 * i,
                          d4_w_cn + 7 * i, d4_w_q + 7 * i);
    const double qi = raw_qat[i];
    const double* di = raw_dipole + i * 3;
    const double* Qi = raw_quadrupole + i * 6;
    double onsite_e = 0.0;
    if (!generated::evaluate_gfn2_aes2_onsite_energy(aes2_dk[i], aes2_qk[i], di, Qi, onsite_e)) {
      atomicExch(&sh_failed, 1);
      continue;
    }
    local_aes2 += onsite_e;
    for (std::int32_t j = 0; j < nat; ++j) {
      const std::int32_t ij = i * nat + j;
      const double* dj = raw_dipole + j * 3;
      const double* Qj = raw_quadrupole + j * 6;
      const double* m_sd = amat_sd + ij * 3;
      const double* m_dd = amat_dd + ij * 9;
      const double* m_sq = amat_sq + ij * 6;
      local_aes2 += qi * (m_sd[0] * dj[0] + m_sd[1] * dj[1] + m_sd[2] * dj[2]);
      const double dd_term = di[0] * (m_dd[0] * dj[0] + m_dd[1] * dj[1] + m_dd[2] * dj[2]) +
                             di[1] * (m_dd[3] * dj[0] + m_dd[4] * dj[1] + m_dd[5] * dj[2]) +
                             di[2] * (m_dd[6] * dj[0] + m_dd[7] * dj[1] + m_dd[8] * dj[2]);
      local_aes2 += 0.5 * dd_term;
      double sq_dot = 0.0;
      for (int c = 0; c < 6; ++c) sq_dot += m_sq[c] * Qj[c];
      local_aes2 += qi * sq_dot;
    }
  }
  const double aes2_e = block_sum(local_aes2);

  if (sh_failed != 0) {
    if (tid == 0) status_out->failed = 1;
    return;
  }

  double local_d4 = 0.0;
  for (std::int32_t i = tid; i < nat; i += stride) {
    const double* damp_row = d4_pair_damping + i * nat;
    for (std::int32_t j = 0; j < nat; ++j) {
      const double damp = damp_row[j];
      if (damp == 0.0) continue;
      const auto coeff = d4_shared::d4_cached_pair_coefficient(i, j, atomic_numbers, d4_tables,
                                                               d4_w, d4_w_cn, d4_w_q);
      local_d4 -= 0.5 * coeff.c6 * damp;
    }
  }
  const double d4_2b_e = block_sum(local_d4);

  const double rep_e = *repulsion_energy_ptr;
  const double atm_e = *atm_energy_ptr;
  const double ent_e = *entropy_energy_ptr;
  const double internal_e = core_e + es2_e + es3_e + aes2_e + d4_2b_e + atm_e + rep_e;
  const double total_e = internal_e + ent_e;

  if (!isfinite(total_e)) {
    if (tid == 0) status_out->failed = 1;
    return;
  }

  // 2. Pack current state x and residual f = raw - x (dim = nsh + 9 * nat).
  const std::int32_t dim = nsh + 9 * nat;
  auto get_x = [&](std::int32_t k) -> double& {
    if (k < nsh) return qsh[k];
    if (k < nsh + 3 * nat) return dipole[k - nsh];
    return quadrupole[k - nsh - 3 * nat];
  };
  auto get_raw = [&](std::int32_t k) -> double {
    if (k < nsh) return raw_qsh[k];
    if (k < nsh + 3 * nat) return raw_dipole[k - nsh];
    return raw_quadrupole[k - nsh - 3 * nat];
  };

  double local_sum_sq = 0.0;
  double local_max_dq = 0.0;
  for (std::int32_t k = tid; k < dim; k += stride) {
    const double dq = get_raw(k) - get_x(k);
    local_sum_sq += dq * dq;
    const double adq = fabs(dq);
    if (adq > local_max_dq) local_max_dq = adq;
  }
  const double sum_sq = block_sum(local_sum_sq);
  const double max_dq = block_max(local_max_dq);
  const double rms_dq = sqrt(sum_sq / static_cast<double>(dim));
  const double prev_e = *prev_total_e;
  const double delta_e = (iter == 0) ? fabs(total_e) : fabs(total_e - prev_e);
  __syncthreads();
  if (tid == 0) {
    *prev_total_e = total_e;
    status_out->total_energy = total_e;
    status_out->internal_energy = internal_e;
    status_out->core_energy = core_e;
    status_out->es2_energy = es2_e;
    status_out->es3_energy = es3_e;
    status_out->aes2_energy = aes2_e;
    status_out->d4_two_body_energy = d4_2b_e;
    status_out->d4_atm_energy = atm_e;
    status_out->repulsion_energy = rep_e;
    status_out->entropy_energy = ent_e;
    status_out->rms_dq = rms_dq;
    status_out->delta_e = delta_e;
    status_out->failed = 0;
  }

  if (iter > 0 && delta_e < energy_tol && rms_dq < charge_tol && max_dq < 10.0 * charge_tol) {
    // Commit raw multipoles as the exact converged stationary state.
    for (std::int32_t s = tid; s < nsh; s += stride) qsh[s] = raw_qsh[s];
    for (std::int32_t i = tid; i < nat; i += stride) qat[i] = raw_qat[i];
    for (std::int32_t k = tid; k < 3 * nat; k += stride) dipole[k] = raw_dipole[k];
    for (std::int32_t k = tid; k < 6 * nat; k += stride) quadrupole[k] = raw_quadrupole[k];
    if (tid == 0) status_out->converged = 1;
    return;
  }
  if (tid == 0) status_out->converged = 0;

  // 3. Modified Broyden mixing (Johnson 1988) matching tblite/xTB up to kMaxBroydenHistory (64).
  const double omega0 = 0.01;
  if (iter == 0 || max_hist <= 1) {
    for (std::int32_t k = tid; k < dim; k += stride) {
      const double xk = get_x(k);
      const double fk = get_raw(k) - xk;
      prev_x[k] = xk;
      prev_f[k] = fk;
      get_x(k) = xk + damping * fk;
    }
  } else {
    const std::int32_t hist_cap = max_hist < kMaxBroydenHistory ? max_hist : kMaxBroydenHistory;
    const std::int32_t slot = (iter - 1) % hist_cap;
    const std::int32_t m = iter < hist_cap ? iter : hist_cap;

    double local_df_norm2 = 0.0;
    for (std::int32_t k = tid; k < dim; k += stride) {
      const double fk = get_raw(k) - get_x(k);
      const double dfk = fk - prev_f[k];
      local_df_norm2 += dfk * dfk;
    }
    const double df_norm = sqrt(block_sum(local_df_norm2));
    if (df_norm > 1.0e-15 && isfinite(df_norm)) {
      const double inv_df = 1.0 / df_norm;
      double* df_col = df_hist + static_cast<std::int64_t>(slot) * dim;
      double* u_col = u_hist + static_cast<std::int64_t>(slot) * dim;
      for (std::int32_t k = tid; k < dim; k += stride) {
        const double xk = get_x(k);
        const double fk = get_raw(k) - xk;
        const double dfk = (fk - prev_f[k]) * inv_df;
        const double dxk = (xk - prev_x[k]) * inv_df;
        df_col[k] = dfk;
        u_col[k] = damping * dfk + dxk;
      }
      if (tid == 0) {
        const double f_norm = sqrt(sum_sq);
        double w_i = (f_norm > 1.0e-12) ? (0.01 / f_norm) : 1.0e5;
        if (w_i < 1.0) w_i = 1.0;
        if (w_i > 1.0e5) w_i = 1.0e5;
        omega_hist[slot] = w_i;
      }
      __syncthreads();

      // Assemble m x m Broyden Gram matrix and RHS in parallel across k.
      for (std::int32_t a = 0; a < m; ++a) {
        const double* dfa = df_hist + static_cast<std::int64_t>(a) * dim;
        double local_r = 0.0;
        for (std::int32_t k = tid; k < dim; k += stride) {
          local_r += dfa[k] * (get_raw(k) - get_x(k));
        }
        const double r_dot = block_sum(local_r);
        if (tid == 0) sh_rhs[a] = omega_hist[a] * r_dot;
        for (std::int32_t b = 0; b <= a; ++b) {
          const double* dfb = df_hist + static_cast<std::int64_t>(b) * dim;
          double local_dot = 0.0;
          for (std::int32_t k = tid; k < dim; k += stride) local_dot += dfa[k] * dfb[k];
          const double dot = block_sum(local_dot);
          if (tid == 0) {
            const double val = omega_hist[a] * omega_hist[b] * dot;
            broyden_a[a * hist_cap + b] = val;
            broyden_a[b * hist_cap + a] = val;
          }
        }
        if (tid == 0) broyden_a[a * hist_cap + a] += omega0 * omega0;
      }
      __syncthreads();

      // Solve small m x m Broyden linear system A * gamma = rhs via Gauss elimination with
      // partial pivoting on thread 0.
      if (tid == 0) {
        bool solve_ok = true;
        for (std::int32_t p = 0; p < m; ++p) {
          std::int32_t piv = p;
          double max_v = fabs(broyden_a[p * hist_cap + p]);
          for (std::int32_t r = p + 1; r < m; ++r) {
            const double cand = fabs(broyden_a[r * hist_cap + p]);
            if (cand > max_v) {
              max_v = cand;
              piv = r;
            }
          }
          if (max_v < 1.0e-15 || !isfinite(max_v)) {
            solve_ok = false;
            break;
          }
          if (piv != p) {
            for (std::int32_t c = p; c < m; ++c) {
              const double tmp = broyden_a[p * hist_cap + c];
              broyden_a[p * hist_cap + c] = broyden_a[piv * hist_cap + c];
              broyden_a[piv * hist_cap + c] = tmp;
            }
            const double tmp = sh_rhs[p];
            sh_rhs[p] = sh_rhs[piv];
            sh_rhs[piv] = tmp;
          }
          const double inv_piv = 1.0 / broyden_a[p * hist_cap + p];
          for (std::int32_t r = p + 1; r < m; ++r) {
            const double fac = broyden_a[r * hist_cap + p] * inv_piv;
            for (std::int32_t c = p + 1; c < m; ++c) {
              broyden_a[r * hist_cap + c] -= fac * broyden_a[p * hist_cap + c];
            }
            sh_rhs[r] -= fac * sh_rhs[p];
          }
        }
        if (solve_ok) {
          for (std::int32_t r = m - 1; r >= 0; --r) {
            double acc = sh_rhs[r];
            for (std::int32_t c = r + 1; c < m; ++c)
              acc -= broyden_a[r * hist_cap + c] * sh_gamma[c];
            sh_gamma[r] = acc / broyden_a[r * hist_cap + r];
            if (!isfinite(sh_gamma[r])) solve_ok = false;
          }
        }
        sh_solve_ok = solve_ok ? 1 : 0;
      }
      __syncthreads();

      const bool solve_ok = (sh_solve_ok != 0);
      for (std::int32_t k = tid; k < dim; k += stride) {
        const double xk = get_x(k);
        const double fk = get_raw(k) - xk;
        prev_x[k] = xk;
        prev_f[k] = fk;
        double x_next = xk + damping * fk;
        if (solve_ok) {
          for (std::int32_t a = 0; a < m; ++a) {
            x_next -= omega_hist[a] * sh_gamma[a] * u_hist[static_cast<std::int64_t>(a) * dim + k];
          }
        }
        get_x(k) = x_next;
      }
    } else {
      for (std::int32_t k = tid; k < dim; k += stride) {
        const double xk = get_x(k);
        const double fk = get_raw(k) - xk;
        prev_x[k] = xk;
        prev_f[k] = fk;
        get_x(k) = xk + damping * fk;
      }
    }
  }
  __syncthreads();

  // Recompute atomic charges qat from mixed shell charges qsh in parallel.
  for (std::int32_t i = tid; i < nat; i += stride) {
    double qi = 0.0;
    for (std::int64_t s = atom_shell_offsets[i]; s < atom_shell_offsets[i + 1]; ++s) qi += qsh[s];
    qat[i] = qi;
  }
}

// --- CUDA kernels: analytic forces & Cauchy stress --------------------------

__global__ void periodic_repulsion_deriv_kernel(
    std::int32_t nat, const double* positions, const double* rep_sqrt_alpha,
    const double* rep_eff_charge, const std::uint8_t* rep_light, DevicePeriodicCell cell,
    std::int32_t bx, std::int32_t by, std::int32_t bz, bool need_forces, bool need_stress,
    double* grad, double* virial, std::int32_t* error_flag) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t n_pairs = nat * (nat + 1) / 2;
  if (pair_idx >= n_pairs) return;

  std::int32_t i = static_cast<std::int32_t>(
      floor(0.5 * (sqrt(1.0 + 8.0 * static_cast<double>(pair_idx)) - 1.0)));
  while ((i + 1) * (i + 2) / 2 <= pair_idx) ++i;
  while (i * (i + 1) / 2 > pair_idx) --i;
  const std::int32_t j = pair_idx - i * (i + 1) / 2;
  const bool same_atom = (i == j);
  if (same_atom && !need_stress) return;

  double base_x = 0.0, base_y = 0.0, base_z = 0.0;
  if (!same_atom) {
    min_image_diff_dev(cell, positions[3 * i], positions[3 * i + 1], positions[3 * i + 2],
                       positions[3 * j], positions[3 * j + 1], positions[3 * j + 2], base_x, base_y,
                       base_z);
  }
  const bool light_pair = (rep_light[i] != 0u && rep_light[j] != 0u);
  const double pair_alpha = rep_sqrt_alpha[i] * rep_sqrt_alpha[j];
  const double pair_charge = rep_eff_charge[i] * rep_eff_charge[j];
  const double pair_weight = same_atom ? 0.5 : 1.0;

  const std::int32_t nx_len = 2 * bx + 1;
  const std::int32_t ny_len = 2 * by + 1;
  const std::int32_t nz_len = 2 * bz + 1;
  const std::int32_t total_t = nx_len * ny_len * nz_len;
  constexpr double rep_cut_sq = kRepulsionCutoffBohr * kRepulsionCutoffBohr;

  double gx = 0.0, gy = 0.0, gz = 0.0;
  for (std::int32_t tid = static_cast<std::int32_t>(threadIdx.x); tid < total_t;
       tid += static_cast<std::int32_t>(blockDim.x)) {
    const std::int32_t nz = (tid % nz_len) - bz;
    const std::int32_t ny = ((tid / nz_len) % ny_len) - by;
    const std::int32_t nx = (tid / (ny_len * nz_len)) - bx;
    if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;

    double tx, ty, tz;
    frac_to_cart_dev(cell, static_cast<double>(nx), static_cast<double>(ny),
                     static_cast<double>(nz), tx, ty, tz);
    const double dx = base_x + tx;
    const double dy = base_y + ty;
    const double dz = base_z + tz;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 > rep_cut_sq || r2 < kMinimumDistanceSquared) continue;
    const double r = sqrt(r2);
    generated::Gfn2RepulsionPairResult pair{};
    if (!generated::evaluate_gfn2_repulsion_pair(r, pair_alpha, pair_charge, light_pair, pair)) {
      atomicCAS(error_flag, 0, 2);
      continue;
    }
    const double scale = pair.distance_derivative / r;
    if (need_forces && !same_atom) {
      gx += scale * dx;
      gy += scale * dy;
      gz += scale * dz;
    }
    if (need_stress) {
      add_virial_radial_dev(virial, dx, dy, dz, pair_weight * scale);
    }
  }
  if (need_forces && !same_atom && (gx != 0.0 || gy != 0.0 || gz != 0.0)) {
    atomic_add_fp64(grad + 3 * i + 0, gx);
    atomic_add_fp64(grad + 3 * i + 1, gy);
    atomic_add_fp64(grad + 3 * i + 2, gz);
    atomic_add_fp64(grad + 3 * j + 0, -gx);
    atomic_add_fp64(grad + 3 * j + 1, -gy);
    atomic_add_fp64(grad + 3 * j + 2, -gz);
  }
}

__global__ void periodic_one_electron_deriv_kernel(
    std::int32_t nsh, std::int32_t norb, const std::int64_t* shell_to_atom,
    const std::int64_t* shell_orb_offsets, const std::int64_t* shell_prim_offsets,
    const std::uint8_t* ang_mom, const double* prim_exp, const double* prim_coeff,
    const double* positions, const double* cn, const double* h0_levels, const double* h0_cn_scale,
    const double* h0_radii, const double* h0_poly, const double* h0_pair_scale,
    const double* density, const double* ewd, const double* vsh, const double* vat,
    const double* vd, const double* vQ, double integral_cutoff, double max_int_cut_sq,
    DevicePeriodicCell cell, std::int32_t bx, std::int32_t by, std::int32_t bz, bool need_forces,
    bool need_stress, double* grad, double* virial, double* dE_dcn, std::int32_t* error_flag) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  if (pair_idx >= nsh * nsh) return;
  const std::int32_t bs = pair_idx / nsh;
  const std::int32_t ks = pair_idx % nsh;
  const std::int32_t bra_atom = static_cast<std::int32_t>(shell_to_atom[bs]);
  const std::int32_t ket_atom = static_cast<std::int32_t>(shell_to_atom[ks]);
  const bool same_atom = (bra_atom == ket_atom);

  const std::uint8_t bra_l = ang_mom[bs];
  const std::uint8_t ket_l = ang_mom[ks];
  const int bra_cart = cart_count_dev(bra_l);
  const int ket_cart = cart_count_dev(ket_l);
  const int cart_block = bra_cart * ket_cart;
  const int bra_sph = sph_count_dev(bra_l);
  const int ket_sph = sph_count_dev(ket_l);
  const std::int32_t bra_orb = static_cast<std::int32_t>(shell_orb_offsets[bs]);
  const std::int32_t ket_orb = static_cast<std::int32_t>(shell_orb_offsets[ks]);

  double base_x = 0.0, base_y = 0.0, base_z = 0.0;
  if (!same_atom) {
    min_image_diff_dev(cell, positions[3 * ket_atom], positions[3 * ket_atom + 1],
                       positions[3 * ket_atom + 2], positions[3 * bra_atom],
                       positions[3 * bra_atom + 1], positions[3 * bra_atom + 2], base_x, base_y,
                       base_z);
  }

  const std::int64_t bra_p0 = shell_prim_offsets[bs];
  const std::int64_t bra_p1 = shell_prim_offsets[bs + 1];
  const std::int64_t ket_p0 = shell_prim_offsets[ks];
  const std::int64_t ket_p1 = shell_prim_offsets[ks + 1];

  const double v_avg = 0.5 * ((vsh[bs] + vat[bra_atom]) + (vsh[ks] + vat[ket_atom]));
  const double* vd_ket = vd + ket_atom * 3;
  const double* vQ_ket = vQ + ket_atom * 6;

  // Pre-transform spherical density/ewd blocks into Cartesian basis once per shell pair.
  __shared__ double cart_P[kMaxCartBlock];
  __shared__ double cart_W[kMaxCartBlock];
  const int tid = static_cast<int>(threadIdx.x);
  if (tid < cart_block) {
    const int bc = tid / ket_cart;
    const int kc = tid % ket_cart;
    double p_c = 0.0, w_c = 0.0;
    for (int bsph = 0; bsph < bra_sph; ++bsph) {
      const double cb = sph_coeff_dev(bra_l, bsph, bc);
      if (cb == 0.0) continue;
      for (int ksph = 0; ksph < ket_sph; ++ksph) {
        const double ck = sph_coeff_dev(ket_l, ksph, kc);
        if (ck == 0.0) continue;
        const std::int64_t mat_idx =
            static_cast<std::int64_t>(bra_orb + bsph) * norb + (ket_orb + ksph);
        const double w = cb * ck;
        p_c += w * density[mat_idx];
        w_c += w * ewd[mat_idx];
      }
    }
    cart_P[tid] = p_c;
    cart_W[tid] = w_c;
  }
  __syncthreads();

  generated::Gfn2H0PairInput h0_in{};
  h0_in.first_shell_level = h0_levels[bs];
  h0_in.second_shell_level = h0_levels[ks];
  h0_in.first_cn_scale = h0_cn_scale[bs];
  h0_in.second_cn_scale = h0_cn_scale[ks];
  h0_in.first_cn = cn[bra_atom];
  h0_in.second_cn = cn[ket_atom];
  h0_in.first_radius = h0_radii[bra_atom];
  h0_in.second_radius = h0_radii[ket_atom];
  h0_in.first_polynomial = h0_poly[bs];
  h0_in.second_polynomial = h0_poly[ks];
  h0_in.pair_scale = h0_pair_scale[bs * nsh + ks];

  __shared__ double sh_bw[kMaxCartBlock];
  __shared__ double sh_pg[3][kMaxCartBlock];

  double local_dcn_bra = 0.0;
  double local_dcn_ket = 0.0;
  double local_g[3] = {0.0, 0.0, 0.0};
  double local_v[9] = {};

  for (std::int32_t nx = -bx; nx <= bx; ++nx) {
    for (std::int32_t ny = -by; ny <= by; ++ny) {
      for (std::int32_t nz = -bz; nz <= bz; ++nz) {
        const bool is_onsite = same_atom && nx == 0 && ny == 0 && nz == 0;
        double tx, ty, tz;
        frac_to_cart_dev(cell, static_cast<double>(nx), static_cast<double>(ny),
                         static_cast<double>(nz), tx, ty, tz);
        const double vec[3]{base_x + tx, base_y + ty, base_z + tz};
        const double r2 = vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2];
        if (r2 > max_int_cut_sq) continue;
        const double distance = is_onsite ? 0.0 : sqrt(r2);
        const bool need_pair_grad = !is_onsite && ((need_forces && !same_atom) || need_stress);

        double h0_fac = 0.0;
        bool h0_ok = false;
        if (is_onsite) {
          h0_ok = generated::evaluate_gfn2_h0_onsite_factor(h0_in, h0_fac);
        } else {
          h0_in.distance = distance;
          h0_ok = generated::evaluate_gfn2_h0_offsite_factor(h0_in, h0_fac);
        }
        if (!h0_ok || !isfinite(h0_fac)) {
          if (tid == 0) atomicCAS(error_flag, 0, 2);
          continue;
        }

        double bw_t = 0.0;
        double pg_t[3] = {0.0, 0.0, 0.0};
        if (tid < cart_block) {
          const int bc = tid / ket_cart;
          const int kc = tid % ket_cart;
          const double p_c = cart_P[tid];
          const double w_c = cart_W[tid];
          const double s_adj = -w_c + p_c * (h0_fac - v_avg);

          double s_val = 0.0;
          double ds[3] = {0.0, 0.0, 0.0};
          double dmp[3][9] = {};
          for (std::int64_t kp = ket_p0; kp < ket_p1; ++kp) {
            const double ka = prim_exp[kp];
            for (std::int64_t bp = bra_p0; bp < bra_p1; ++bp) {
              const double ba = prim_exp[bp];
              if ((ka * ba * r2) / (ka + ba) > integral_cutoff) continue;
              const double w = prim_coeff[kp] * prim_coeff[bp];
              generated::Gfn2SdqPrimitive prim{};
              bool ok =
                  need_pair_grad
                      ? generated::evaluate_gfn2_sdq_primitive(
                            static_cast<unsigned>(bra_l), static_cast<unsigned>(ket_l),
                            static_cast<unsigned>(bc), static_cast<unsigned>(kc), ba, ka, vec, prim)
                      : generated::evaluate_gfn2_sdq_values_primitive(
                            static_cast<unsigned>(bra_l), static_cast<unsigned>(ket_l),
                            static_cast<unsigned>(bc), static_cast<unsigned>(kc), ba, ka, vec,
                            prim);
              if (!ok) {
                atomicCAS(error_flag, 0, 2);
                continue;
              }
              s_val += w * prim.values[0];
              if (need_pair_grad) {
                for (int coord = 0; coord < 3; ++coord) {
                  ds[coord] += w * prim.ket_gradient[coord][0];
                  for (int c = 0; c < 9; ++c) {
                    dmp[coord][c] += w * prim.ket_gradient[coord][c + 1];
                  }
                }
              }
            }
          }
          bw_t = p_c * s_val;
          if (need_pair_grad) {
            for (int coord = 0; coord < 3; ++coord) {
              double dg = s_adj * ds[coord];
              for (int c = 0; c < 3; ++c) dg -= p_c * vd_ket[c] * dmp[coord][c];
              for (int c = 0; c < 6; ++c) dg -= p_c * vQ_ket[c] * dmp[coord][c + 3];
              pg_t[coord] = dg;
            }
          }
        }
        if (tid < cart_block) {
          sh_bw[tid] = bw_t;
          for (int c = 0; c < 3; ++c) sh_pg[c][tid] = pg_t[c];
        }
        __syncthreads();

        if (tid == 0) {
          double block_weight = 0.0;
          double pair_grad[3] = {0.0, 0.0, 0.0};
          for (int k = 0; k < cart_block; ++k) {
            block_weight += sh_bw[k];
            for (int c = 0; c < 3; ++c) pair_grad[c] += sh_pg[c][k];
          }
          generated::Gfn2H0PairAdjoint h0_adj{};
          const bool adj_ok =
              is_onsite ? generated::evaluate_gfn2_h0_onsite_vjp(block_weight, h0_in, h0_adj)
                        : generated::evaluate_gfn2_h0_offsite_vjp(block_weight, h0_in, h0_adj);
          if (!adj_ok) {
            atomicCAS(error_flag, 0, 2);
          } else {
            local_dcn_bra += h0_adj.first_cn;
            local_dcn_ket += h0_adj.second_cn;
            if (need_pair_grad) {
              const double h0_r_scale = h0_adj.distance / distance;
              pair_grad[0] += h0_r_scale * vec[0];
              pair_grad[1] += h0_r_scale * vec[1];
              pair_grad[2] += h0_r_scale * vec[2];
              if (need_forces && !same_atom) {
                local_g[0] += pair_grad[0];
                local_g[1] += pair_grad[1];
                local_g[2] += pair_grad[2];
              }
              if (need_stress) {
                for (int a = 0; a < 3; ++a) {
                  local_v[3 * a + 0] += pair_grad[a] * vec[0];
                  local_v[3 * a + 1] += pair_grad[a] * vec[1];
                  local_v[3 * a + 2] += pair_grad[a] * vec[2];
                }
              }
            }
          }
        }
        __syncthreads();
      }
    }
  }

  if (tid == 0) {
    if (local_dcn_bra != 0.0) atomic_add_fp64(dE_dcn + bra_atom, local_dcn_bra);
    if (local_dcn_ket != 0.0) atomic_add_fp64(dE_dcn + ket_atom, local_dcn_ket);
    if (need_forces && !same_atom) {
      for (int c = 0; c < 3; ++c) {
        atomic_add_fp64(grad + 3 * ket_atom + c, local_g[c]);
        atomic_add_fp64(grad + 3 * bra_atom + c, -local_g[c]);
      }
    }
    if (need_stress) {
      for (int k = 0; k < 9; ++k) {
        if (local_v[k] != 0.0) atomic_add_fp64(virial + k, local_v[k]);
      }
    }
  }
}

__global__ void periodic_es2_deriv_kernel(std::int32_t nat, const std::int64_t* atom_shell_offsets,
                                          const double* shell_hardness, const double* qsh,
                                          const double* qat, const DeviceVec3* dtrans,
                                          std::int32_t n_dtrans, const DeviceRecipVec* rtrans,
                                          std::int32_t n_rtrans, const std::int32_t* ws_offsets,
                                          const DeviceWsImage* ws_images, double alpha,
                                          double dir_cut, double vol, bool need_forces,
                                          bool need_stress, double* grad, double* virial) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t n_pairs = nat * (nat + 1) / 2;
  if (pair_idx >= n_pairs) return;

  std::int32_t i = static_cast<std::int32_t>(
      floor(0.5 * (sqrt(1.0 + 8.0 * static_cast<double>(pair_idx)) - 1.0)));
  while ((i + 1) * (i + 2) / 2 <= pair_idx) ++i;
  while (i * (i + 1) / 2 > pair_idx) --i;
  const std::int32_t j = pair_idx - i * (i + 1) / 2;
  const bool same_atom = (i == j);
  if (same_atom && !need_stress) return;

  const double qi = qat[i];
  const double qj = qat[j];
  const double pair_weight = same_atom ? 0.5 : 1.0;
  const double qiqj_w = pair_weight * qi * qj;
  const double inv_4alpha2 = 0.25 / (alpha * alpha);
  const double two_alpha_over_sqrtpi = 2.0 * alpha / kSqrtPi;

  const std::int32_t ws_b = ws_offsets[pair_idx];
  const std::int32_t ws_e = ws_offsets[pair_idx + 1];
  double evx = 0.0, evy = 0.0, evz = 0.0;
  if (!same_atom && ws_b < ws_e) {
    evx = ws_images[ws_b].vx;
    evy = ws_images[ws_b].vy;
    evz = ws_images[ws_b].vz;
  }

  double eg[3] = {0.0, 0.0, 0.0};
  double lv[9] = {};
  for (std::int32_t t = static_cast<std::int32_t>(threadIdx.x); t < n_dtrans;
       t += static_cast<std::int32_t>(blockDim.x)) {
    const double vx = evx + dtrans[t].x;
    const double vy = evy + dtrans[t].y;
    const double vz = evz + dtrans[t].z;
    const double r2 = vx * vx + vy * vy + vz * vz;
    const double r = sqrt(r2);
    if (r < kEwaldZeroDistanceEps || r > dir_cut) continue;
    const double arg = alpha * r;
    const double fac = -(erfc(arg) + two_alpha_over_sqrtpi * r * exp(-arg * arg)) / (r2 * r);
    if (need_forces && !same_atom) {
      eg[0] += fac * vx;
      eg[1] += fac * vy;
      eg[2] += fac * vz;
    }
    if (need_stress) {
      const double s = qiqj_w * fac;
      const double v[3]{vx, vy, vz};
      for (int a = 0; a < 3; ++a) {
        lv[3 * a + 0] += s * v[a] * v[0];
        lv[3 * a + 1] += s * v[a] * v[1];
        lv[3 * a + 2] += s * v[a] * v[2];
      }
    }
  }
  for (std::int32_t g = static_cast<std::int32_t>(threadIdx.x); g < n_rtrans;
       g += static_cast<std::int32_t>(blockDim.x)) {
    const double gx = rtrans[g].gx, gy = rtrans[g].gy, gz = rtrans[g].gz;
    const double g2 = rtrans[g].g2;
    const double gv = gx * evx + gy * evy + gz * evz;
    const double wg = rtrans[g].weight;
    if (need_forces && !same_atom) {
      const double fac = -sin(gv) * wg;
      eg[0] += fac * gx;
      eg[1] += fac * gy;
      eg[2] += fac * gz;
    }
    if (need_stress) {
      const double rs = qiqj_w * cos(gv) * wg;
      const double gf = 2.0 * (1.0 / g2 + inv_4alpha2);
      lv[0] += rs * (-1.0 + gf * gx * gx);
      lv[1] += rs * (gf * gx * gy);
      lv[2] += rs * (gf * gx * gz);
      lv[3] += rs * (gf * gy * gx);
      lv[4] += rs * (-1.0 + gf * gy * gy);
      lv[5] += rs * (gf * gy * gz);
      lv[6] += rs * (gf * gz * gx);
      lv[7] += rs * (gf * gz * gy);
      lv[8] += rs * (-1.0 + gf * gz * gz);
    }
  }

  if (need_forces && !same_atom) {
    for (int c = 0; c < 3; ++c) {
      if (eg[c] != 0.0) {
        atomic_add_fp64(grad + 3 * i + c, qi * qj * eg[c]);
        atomic_add_fp64(grad + 3 * j + c, -qi * qj * eg[c]);
      }
    }
  }
  if (need_stress) {
    for (int k = 0; k < 9; ++k) {
      if (lv[k] != 0.0) atomic_add_fp64(virial + k, lv[k]);
    }
  }

  if (threadIdx.x == 0) {
    if (need_stress) {
      const double bg_term = qiqj_w * (kPi / (vol * alpha * alpha));
      atomic_add_fp64(virial + 0, bg_term);
      atomic_add_fp64(virial + 4, bg_term);
      atomic_add_fp64(virial + 8, bg_term);
    }
    if (!same_atom) {
      double sr_g[3] = {0.0, 0.0, 0.0};
      double sr_v[9] = {};
      for (std::int64_t si = atom_shell_offsets[i]; si < atom_shell_offsets[i + 1]; ++si) {
        const double qsi = qsh[si];
        const double gi = shell_hardness[si];
        for (std::int64_t sj = atom_shell_offsets[j]; sj < atom_shell_offsets[j + 1]; ++sj) {
          const double qprod = qsi * qsh[sj];
          const double gam = 0.5 * (gi + shell_hardness[sj]);
          const double inv_gam2 = 1.0 / (gam * gam);
          for (std::int32_t k = ws_b; k < ws_e; ++k) {
            const DeviceWsImage& img = ws_images[k];
            const double r2 = img.r2;
            const double r = sqrt(r2);
            if (r < kEwaldZeroDistanceEps) continue;
            const double ko_denom = r2 + inv_gam2;
            const double ko = 1.0 / sqrt(ko_denom);
            const double f_val = ko - 1.0 / r;
            const double df_over_r = 1.0 / (r2 * r) - ko / ko_denom;
            const double v[3]{img.vx, img.vy, img.vz};
            if (need_forces) {
              for (int c = 0; c < 3; ++c) {
                sr_g[c] += qprod * (img.weight * df_over_r * v[c] + f_val * img.wg[c]);
              }
            }
            if (need_stress) {
              const double s = qprod * img.weight * df_over_r;
              for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                  sr_v[3 * a + b] += s * v[a] * v[b] + qprod * f_val * img.ws[3 * a + b];
                }
              }
            }
          }
        }
      }
      if (need_forces) {
        for (int c = 0; c < 3; ++c) {
          atomic_add_fp64(grad + 3 * i + c, sr_g[c]);
          atomic_add_fp64(grad + 3 * j + c, -sr_g[c]);
        }
      }
      if (need_stress) {
        for (int k = 0; k < 9; ++k) atomic_add_fp64(virial + k, sr_v[k]);
      }
    }
  }
}

__global__ void periodic_aes2_deriv_kernel(
    std::int32_t nat, const double* mrad, const double* dmrad_dcn, const double* qat,
    const double* dipole, const double* quadrupole, const DeviceVec3* dtrans_damp,
    std::int32_t n_dtrans, const DeviceRecipVec* rtrans, std::int32_t n_rtrans,
    const std::int32_t* ws_offsets, const DeviceWsImage* ws_images, double alpha,
    double damp_cut_sq, double ewald_cut_sq, bool need_forces, bool need_stress, double* grad,
    double* virial, double* dE_dcn) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t n_pairs = nat * (nat + 1) / 2;
  if (pair_idx >= n_pairs) return;

  std::int32_t i = static_cast<std::int32_t>(
      floor(0.5 * (sqrt(1.0 + 8.0 * static_cast<double>(pair_idx)) - 1.0)));
  while ((i + 1) * (i + 2) / 2 <= pair_idx) ++i;
  while (i * (i + 1) / 2 > pair_idx) --i;
  const std::int32_t j = pair_idx - i * (i + 1) / 2;
  const bool same_atom = (i == j);

  const double qi = qat[i], qj = qat[j];
  const double* di = dipole + i * 3;
  const double* dj = dipole + j * 3;
  const double* Qi = quadrupole + i * 6;
  const double* Qj = quadrupole + j * 6;
  const double rho = 0.5 * (mrad[i] + mrad[j]);
  const double dd_scale = same_atom ? 0.5 : 1.0;
  const double p_sd[3]{same_atom ? 0.0 : (qi * dj[0] - qj * di[0]),
                       same_atom ? 0.0 : (qi * dj[1] - qj * di[1]),
                       same_atom ? 0.0 : (qi * dj[2] - qj * di[2])};
  const double dd_dot = dd_scale * (di[0] * dj[0] + di[1] * dj[1] + di[2] * dj[2]);
  double Q_eff[6];
  for (int c = 0; c < 6; ++c) Q_eff[c] = same_atom ? (qi * Qi[c]) : (qi * Qj[c] + qj * Qi[c]);
  const double tr_Q_eff = Q_eff[0] + Q_eff[2] + Q_eff[5];

  const double inv_4alpha2 = 0.25 / (alpha * alpha);
  const double two_alpha_over_sqrtpi = 2.0 * alpha / kSqrtPi;

  const std::int32_t ws_b = ws_offsets[pair_idx];
  const std::int32_t ws_e = ws_offsets[pair_idx + 1];
  const std::int32_t n_ws = same_atom ? 1 : (ws_e - ws_b);
  const bool need_ws_weight_deriv = (!same_atom && n_ws > 1);

  double dE_drho_t = 0.0;
  double pg_t[3] = {0.0, 0.0, 0.0};
  double lv_t[9] = {};

  for (std::int32_t wi = 0; wi < n_ws; ++wi) {
    const double w = same_atom ? 1.0 : ws_images[ws_b + wi].weight;
    const double bx = same_atom ? 0.0 : ws_images[ws_b + wi].vx;
    const double by = same_atom ? 0.0 : ws_images[ws_b + wi].vy;
    const double bz = same_atom ? 0.0 : ws_images[ws_b + wi].vz;
    double e_img_t = 0.0;

    if ((need_forces && !same_atom) || need_stress) {
      for (std::int32_t g = static_cast<std::int32_t>(threadIdx.x); g < n_rtrans;
           g += static_cast<std::int32_t>(blockDim.x)) {
        const double gx = rtrans[g].gx, gy = rtrans[g].gy, gz = rtrans[g].gz;
        const double gvec[3]{gx, gy, gz};
        const double g2 = rtrans[g].g2;
        const double gv = gx * bx + gy * by + gz * bz;
        const double expk = rtrans[g].weight;
        const double cosk = cos(gv) * expk;
        const double sink = same_atom ? 0.0 : (sin(gv) * expk);

        const double g_dot_p = same_atom ? 0.0 : (gx * p_sd[0] + gy * p_sd[1] + gz * p_sd[2]);
        const double g_dot_di = gx * di[0] + gy * di[1] + gz * di[2];
        const double g_dot_dj = gx * dj[0] + gy * dj[1] + gz * dj[2];
        const double Qg[3]{Q_eff[0] * gx + Q_eff[1] * gy + Q_eff[3] * gz,
                           Q_eff[1] * gx + Q_eff[2] * gy + Q_eff[4] * gz,
                           Q_eff[3] * gx + Q_eff[4] * gy + Q_eff[5] * gz};
        const double gQg = gx * Qg[0] + gy * Qg[1] + gz * Qg[2];
        const double even_val = dd_scale * g_dot_di * g_dot_dj - gQg / 3.0;

        if (need_forces && !same_atom) {
          const double dE_dgv = w * (g_dot_p * cosk - even_val * sink);
          pg_t[0] += dE_dgv * gx;
          pg_t[1] += dE_dgv * gy;
          pg_t[2] += dE_dgv * gz;
        }
        const double e_rec_term = g_dot_p * sink + even_val * cosk;
        if (need_ws_weight_deriv) e_img_t += e_rec_term;
        if (need_stress) {
          const double w_rec = w * e_rec_term;
          const double gf = 2.0 * (1.0 / g2 + inv_4alpha2);
          lv_t[0] += w_rec * (-1.0 + gf * gx * gx);
          lv_t[1] += w_rec * (gf * gx * gy);
          lv_t[2] += w_rec * (gf * gx * gz);
          lv_t[3] += w_rec * (gf * gy * gx);
          lv_t[4] += w_rec * (-1.0 + gf * gy * gy);
          lv_t[5] += w_rec * (gf * gy * gz);
          lv_t[6] += w_rec * (gf * gz * gx);
          lv_t[7] += w_rec * (gf * gz * gy);
          lv_t[8] += w_rec * (-1.0 + gf * gz * gz);

          double dA_dG[3];
          for (int b = 0; b < 3; ++b) {
            dA_dG[b] =
                (same_atom ? 0.0 : p_sd[b] * sink) +
                (dd_scale * (g_dot_dj * di[b] + g_dot_di * dj[b]) - (2.0 / 3.0) * Qg[b]) * cosk;
          }
          for (int a = 0; a < 3; ++a) {
            const double nwga = -w * gvec[a];
            lv_t[3 * a + 0] += nwga * dA_dG[0];
            lv_t[3 * a + 1] += nwga * dA_dG[1];
            lv_t[3 * a + 2] += nwga * dA_dG[2];
          }
        }
      }
    }

    for (std::int32_t t = static_cast<std::int32_t>(threadIdx.x); t < n_dtrans;
         t += static_cast<std::int32_t>(blockDim.x)) {
      const double vx = bx + dtrans_damp[t].x;
      const double vy = by + dtrans_damp[t].y;
      const double vz = bz + dtrans_damp[t].z;
      const double r2 = vx * vx + vy * vy + vz * vz;
      if (r2 < kEwaldZeroDistanceEps * kEwaldZeroDistanceEps || r2 > damp_cut_sq) continue;
      const double r = sqrt(r2);
      const double g1 = 1.0 / r;
      const double g2 = g1 * g1;
      const double g3 = g2 * g1;
      const double g4 = g2 * g2;
      const double g5 = g3 * g2;
      const double g6 = g3 * g3;
      const double g7 = g5 * g2;

      const double rr = rho * g1;
      const double rr2 = rr * rr;
      const double rr3 = rr2 * rr;
      const double rr4 = rr2 * rr2;
      const double denom3 = 1.0 + 6.0 * rr3;
      const double denom5 = 1.0 + 6.0 * rr4;
      const double dm3 = -6.0 * rr3 / denom3;
      const double dm5 = -6.0 * rr4 / denom5;
      const double d_dm3_drho = -18.0 * rr2 * g1 / (denom3 * denom3);
      const double d_dm5_drho = -24.0 * rr3 * g1 / (denom5 * denom5);

      const double v_dot_p = same_atom ? 0.0 : (vx * p_sd[0] + vy * p_sd[1] + vz * p_sd[2]);
      const double v_dot_di = vx * di[0] + vy * di[1] + vz * di[2];
      const double v_dot_dj = vx * dj[0] + vy * dj[1] + vz * dj[2];
      const double Qv_x = Q_eff[0] * vx + Q_eff[1] * vy + Q_eff[3] * vz;
      const double Qv_y = Q_eff[1] * vx + Q_eff[2] * vy + Q_eff[4] * vz;
      const double Qv_z = Q_eff[3] * vx + Q_eff[4] * vy + Q_eff[5] * vz;
      const double vQv = vx * Qv_x + vy * Qv_y + vz * Qv_z;
      const double dd_v_term = -3.0 * dd_scale * v_dot_di * v_dot_dj;

      dE_drho_t += w * ((same_atom ? 0.0 : d_dm3_drho * g3 * v_dot_p) +
                        d_dm5_drho * (g3 * (dd_dot - tr_Q_eff / 3.0) + g5 * (dd_v_term + vQv)));

      if ((need_forces && !same_atom) || need_stress) {
        double ew3 = 0.0, ew5 = 0.0, ew7 = 0.0;
        if (r2 <= ewald_cut_sq) {
          const double arg = alpha * r;
          const double arg2 = arg * arg;
          const double erfc_val = erfc(arg);
          const double exp_term = two_alpha_over_sqrtpi * r * exp(-arg2);
          ew3 = (erfc_val + exp_term) * g3;
          ew5 = (erfc_val + exp_term * (1.0 + (2.0 / 3.0) * arg2)) * g5;
          ew7 =
              (erfc_val + exp_term * (1.0 + (2.0 / 3.0) * arg2 + (4.0 / 15.0) * arg2 * arg2)) * g7;
        }
        const double k3_tot = dm3 * g3 + ew3;
        const double k3_dd = dm5 * g3 + ew3;
        const double k5_tot = dm5 * g5 + ew5;

        const double d_dm3_dr = 18.0 * rr3 * g1 / (denom3 * denom3);
        const double d_dm5_dr = 24.0 * rr4 * g1 / (denom5 * denom5);
        const double dk3_tot_over_r = d_dm3_dr * g4 - 3.0 * dm3 * g5 - 3.0 * ew5;
        const double dk3_dd_over_r = d_dm5_dr * g4 - 3.0 * dm5 * g5 - 3.0 * ew5;
        const double dk5_tot_over_r = d_dm5_dr * g6 - 5.0 * dm5 * g7 - 5.0 * ew7;

        const double rad_coeff = (same_atom ? 0.0 : dk3_tot_over_r * v_dot_p) +
                                 dk3_dd_over_r * (dd_dot - tr_Q_eff / 3.0) +
                                 dk5_tot_over_r * (dd_v_term + vQv);

        const double g_dir[3]{rad_coeff * vx + (same_atom ? 0.0 : k3_tot * p_sd[0]) -
                                  3.0 * dd_scale * k5_tot * (v_dot_dj * di[0] + v_dot_di * dj[0]) +
                                  2.0 * k5_tot * Qv_x,
                              rad_coeff * vy + (same_atom ? 0.0 : k3_tot * p_sd[1]) -
                                  3.0 * dd_scale * k5_tot * (v_dot_dj * di[1] + v_dot_di * dj[1]) +
                                  2.0 * k5_tot * Qv_y,
                              rad_coeff * vz + (same_atom ? 0.0 : k3_tot * p_sd[2]) -
                                  3.0 * dd_scale * k5_tot * (v_dot_dj * di[2] + v_dot_di * dj[2]) +
                                  2.0 * k5_tot * Qv_z};

        if (need_forces && !same_atom) {
          pg_t[0] += w * g_dir[0];
          pg_t[1] += w * g_dir[1];
          pg_t[2] += w * g_dir[2];
        }
        if (need_stress) {
          const double v_dir[3]{vx, vy, vz};
          for (int a = 0; a < 3; ++a) {
            const double wga = w * g_dir[a];
            lv_t[3 * a + 0] += wga * v_dir[0];
            lv_t[3 * a + 1] += wga * v_dir[1];
            lv_t[3 * a + 2] += wga * v_dir[2];
          }
        }
        if (need_ws_weight_deriv) {
          e_img_t +=
              k3_tot * v_dot_p + k3_dd * (dd_dot - tr_Q_eff / 3.0) + k5_tot * (dd_v_term + vQv);
        }
      }
    }

    if (need_ws_weight_deriv && e_img_t != 0.0) {
      const DeviceWsImage& img = ws_images[ws_b + wi];
      if (need_forces) {
        for (int c = 0; c < 3; ++c) pg_t[c] += e_img_t * img.wg[c];
      }
      if (need_stress) {
        for (int k = 0; k < 9; ++k) lv_t[k] += e_img_t * img.ws[k];
      }
    }
  }

  if (dE_drho_t != 0.0) {
    atomic_add_fp64(dE_dcn + i, 0.5 * dE_drho_t * dmrad_dcn[i]);
    atomic_add_fp64(dE_dcn + j, 0.5 * dE_drho_t * dmrad_dcn[j]);
  }
  if (need_forces && !same_atom) {
    for (int c = 0; c < 3; ++c) {
      if (pg_t[c] != 0.0) {
        atomic_add_fp64(grad + 3 * i + c, pg_t[c]);
        atomic_add_fp64(grad + 3 * j + c, -pg_t[c]);
      }
    }
  }
  if (need_stress) {
    for (int k = 0; k < 9; ++k) {
      if (lv_t[k] != 0.0) atomic_add_fp64(virial + k, lv_t[k]);
    }
  }
}

__global__ void periodic_cn_chain_deriv_kernel(std::int32_t nat, const double* positions,
                                               const double* cov_radius, const double* dE_dcn,
                                               DevicePeriodicCell cell, std::int32_t bx,
                                               std::int32_t by, std::int32_t bz, bool need_forces,
                                               bool need_stress, double* grad, double* virial,
                                               std::int32_t* error_flag) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t n_pairs = nat * (nat + 1) / 2;
  if (pair_idx >= n_pairs) return;

  std::int32_t i = static_cast<std::int32_t>(
      floor(0.5 * (sqrt(1.0 + 8.0 * static_cast<double>(pair_idx)) - 1.0)));
  while ((i + 1) * (i + 2) / 2 <= pair_idx) ++i;
  while (i * (i + 1) / 2 > pair_idx) --i;
  const std::int32_t j = pair_idx - i * (i + 1) / 2;
  const bool same_atom = (i == j);
  if (same_atom && !need_stress) return;

  const double cn_weight = same_atom ? dE_dcn[i] : (dE_dcn[i] + dE_dcn[j]);
  if (cn_weight == 0.0) return;

  double base_x = 0.0, base_y = 0.0, base_z = 0.0;
  if (!same_atom) {
    min_image_diff_dev(cell, positions[3 * i], positions[3 * i + 1], positions[3 * i + 2],
                       positions[3 * j], positions[3 * j + 1], positions[3 * j + 2], base_x, base_y,
                       base_z);
  }
  const double rad_sum = cov_radius[i] + cov_radius[j];
  const std::int32_t nx_len = 2 * bx + 1;
  const std::int32_t ny_len = 2 * by + 1;
  const std::int32_t nz_len = 2 * bz + 1;
  const std::int32_t total_t = nx_len * ny_len * nz_len;
  constexpr double cn_cut_sq = kCnCutoffBohr * kCnCutoffBohr;

  double gx = 0.0, gy = 0.0, gz = 0.0;
  for (std::int32_t tid = static_cast<std::int32_t>(threadIdx.x); tid < total_t;
       tid += static_cast<std::int32_t>(blockDim.x)) {
    const std::int32_t nz = (tid % nz_len) - bz;
    const std::int32_t ny = ((tid / nz_len) % ny_len) - by;
    const std::int32_t nx = (tid / (ny_len * nz_len)) - bx;
    if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;

    double tx, ty, tz;
    frac_to_cart_dev(cell, static_cast<double>(nx), static_cast<double>(ny),
                     static_cast<double>(nz), tx, ty, tz);
    const double dx = base_x + tx;
    const double dy = base_y + ty;
    const double dz = base_z + tz;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 > cn_cut_sq || r2 < kMinimumDistanceSquared) continue;
    const double r = sqrt(r2);
    generated::Gfn2CoordinationPairResult pair{};
    if (!generated::evaluate_gfn2_coordination_pair(r, rad_sum, pair)) {
      atomicCAS(error_flag, 0, 2);
      continue;
    }
    const double scale = cn_weight * pair.distance_derivative / r;
    if (need_forces && !same_atom) {
      gx += scale * dx;
      gy += scale * dy;
      gz += scale * dz;
    }
    if (need_stress) add_virial_radial_dev(virial, dx, dy, dz, scale);
  }
  if (need_forces && !same_atom && (gx != 0.0 || gy != 0.0 || gz != 0.0)) {
    atomic_add_fp64(grad + 3 * i + 0, gx);
    atomic_add_fp64(grad + 3 * i + 1, gy);
    atomic_add_fp64(grad + 3 * i + 2, gz);
    atomic_add_fp64(grad + 3 * j + 0, -gx);
    atomic_add_fp64(grad + 3 * j + 1, -gy);
    atomic_add_fp64(grad + 3 * j + 2, -gz);
  }
}

__global__ void prepare_d4_scc_c6_kernel(
    std::int32_t nat, const std::int32_t* atomic_numbers, const double* d4_cn, const double* qat,
    const double* d4_pair_damping, d4_shared::D4Parameters d4_params, d4_shared::D4Tables d4_tables,
    double* d4_w, double* d4_w_cn, double* d4_w_q, double* c6_scc_mat, double* dE_dd4cn) {
  if (blockIdx.x != 0) return;
  const std::int32_t tid = static_cast<std::int32_t>(threadIdx.x);
  const std::int32_t stride = static_cast<std::int32_t>(blockDim.x);
  for (std::int32_t i = tid; i < nat; i += stride) {
    d4_math::atom_weights(d4_tables.elements[atomic_numbers[i] - 1], d4_tables.references, d4_cn[i],
                          qat[i], false, d4_params.ga, d4_params.gc, d4_w + 7 * i, d4_w_cn + 7 * i,
                          d4_w_q + 7 * i);
  }
  __syncthreads();
  // Each thread owns full rows of c6_scc_mat and atomic-free dE_dd4cn[i] accumulation.
  for (std::int32_t i = tid; i < nat; i += stride) {
    double dcn_i = 0.0;
    const double* damp_row = d4_pair_damping + i * nat;
    for (std::int32_t j = 0; j < nat; ++j) {
      const auto coeff = d4_shared::d4_cached_pair_coefficient(i, j, atomic_numbers, d4_tables,
                                                               d4_w, d4_w_cn, d4_w_q);
      c6_scc_mat[i * nat + j] = coeff.c6;
      dcn_i -= coeff.first_cn * damp_row[j];
    }
    dE_dd4cn[i] = dcn_i;
  }
}

__global__ void periodic_d4_two_body_deriv_kernel(
    std::int32_t nat, const std::int32_t* atomic_numbers, const double* positions,
    const double* c6_scc_mat, d4_shared::D4Parameters d4_params, d4_shared::D4Tables d4_tables,
    DevicePeriodicCell cell, std::int32_t bx, std::int32_t by, std::int32_t bz, bool need_forces,
    bool need_stress, double* grad, double* virial) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t n_pairs = nat * (nat + 1) / 2;
  if (pair_idx >= n_pairs) return;

  std::int32_t i = static_cast<std::int32_t>(
      floor(0.5 * (sqrt(1.0 + 8.0 * static_cast<double>(pair_idx)) - 1.0)));
  while ((i + 1) * (i + 2) / 2 <= pair_idx) ++i;
  while (i * (i + 1) / 2 > pair_idx) --i;
  const std::int32_t j = pair_idx - i * (i + 1) / 2;
  const bool same_atom = (i == j);
  if (same_atom && !need_stress) return;

  const auto& elem_i = d4_tables.elements[atomic_numbers[i] - 1];
  const auto& elem_j = d4_tables.elements[atomic_numbers[j] - 1];
  const double rrij = d4_math::pair_rr(elem_i, elem_j);
  const double damp_r0 = d4_math::damping_radius(elem_i, elem_j, d4_params.a1, d4_params.a2);
  const double c6_ij = c6_scc_mat[i * nat + j];
  const double pair_weight = same_atom ? 0.5 : 1.0;

  double base_x = 0.0, base_y = 0.0, base_z = 0.0;
  if (!same_atom) {
    min_image_diff_dev(cell, positions[3 * i], positions[3 * i + 1], positions[3 * i + 2],
                       positions[3 * j], positions[3 * j + 1], positions[3 * j + 2], base_x, base_y,
                       base_z);
  }
  const std::int32_t nx_len = 2 * bx + 1;
  const std::int32_t ny_len = 2 * by + 1;
  const std::int32_t nz_len = 2 * bz + 1;
  const std::int32_t total_t = nx_len * ny_len * nz_len;
  constexpr double tb_cut_sq = kD4TwoBodyCutoffBohr * kD4TwoBodyCutoffBohr;

  double gx = 0.0, gy = 0.0, gz = 0.0;
  for (std::int32_t tid = static_cast<std::int32_t>(threadIdx.x); tid < total_t;
       tid += static_cast<std::int32_t>(blockDim.x)) {
    const std::int32_t nz = (tid % nz_len) - bz;
    const std::int32_t ny = ((tid / nz_len) % ny_len) - by;
    const std::int32_t nx = (tid / (ny_len * nz_len)) - bx;
    if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;

    double tx, ty, tz;
    frac_to_cart_dev(cell, static_cast<double>(nx), static_cast<double>(ny),
                     static_cast<double>(nz), tx, ty, tz);
    const double dx = base_x + tx;
    const double dy = base_y + ty;
    const double dz = base_z + tz;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 > tb_cut_sq || r2 < kMinimumDistanceSquared) continue;
    const double r = sqrt(r2);
    const double w_cut = smooth_outer_cutoff(r, kD4TwoBodyCutoffBohr, kD4CutoffSwitchWidthBohr);
    if (w_cut <= 0.0) continue;
    const double dw_dr =
        smooth_outer_cutoff_derivative(r, kD4TwoBodyCutoffBohr, kD4CutoffSwitchWidthBohr);
    const auto damp = d4_math::pair_damping(r2, rrij, damp_r0, d4_params.s6, d4_params.s8);
    const double scale = -c6_ij * (w_cut * damp.derivative + (dw_dr / r) * damp.value);
    if (need_forces && !same_atom) {
      gx += scale * dx;
      gy += scale * dy;
      gz += scale * dz;
    }
    if (need_stress) add_virial_radial_dev(virial, dx, dy, dz, pair_weight * scale);
  }
  if (need_forces && !same_atom && (gx != 0.0 || gy != 0.0 || gz != 0.0)) {
    atomic_add_fp64(grad + 3 * i + 0, gx);
    atomic_add_fp64(grad + 3 * i + 1, gy);
    atomic_add_fp64(grad + 3 * i + 2, gz);
    atomic_add_fp64(grad + 3 * j + 0, -gx);
    atomic_add_fp64(grad + 3 * j + 1, -gy);
    atomic_add_fp64(grad + 3 * j + 2, -gz);
  }
}

__global__ void periodic_d4_atm_deriv_kernel(std::int32_t nat, const std::int32_t* nbr_offsets,
                                             const DeviceAtmNeighbor* neighbors,
                                             const d4_shared::D4CachedPairCoefficient* c6_zero_mat,
                                             const double* r0_mat, double s9, bool need_forces,
                                             bool need_stress, double* grad, double* virial,
                                             double* dE_dd4cn) {
  const std::int32_t i = static_cast<std::int32_t>(blockIdx.y);
  if (i >= nat) return;
  const std::int32_t b = nbr_offsets[i];
  const std::int32_t e = nbr_offsets[i + 1];
  const std::int32_t n = e - b;
  const std::int32_t p = static_cast<std::int32_t>(blockIdx.x);
  if (p >= n) return;

  constexpr double atm_cut_sq = kD4AtmCutoffBohr * kD4AtmCutoffBohr;
  constexpr double kThird = 1.0 / 3.0;
  const DeviceAtmNeighbor np = neighbors[b + p];
  const auto cip = c6_zero_mat[i * nat + np.atom];
  const double r0_ip = r0_mat[i * nat + np.atom];

  for (std::int32_t q = p + 1 + static_cast<std::int32_t>(threadIdx.x); q < n;
       q += static_cast<std::int32_t>(blockDim.x)) {
    const DeviceAtmNeighbor nq = neighbors[b + q];
    const double djk_x = nq.dx - np.dx;
    const double djk_y = nq.dy - np.dy;
    const double djk_z = nq.dz - np.dz;
    const double rjk2 = djk_x * djk_x + djk_y * djk_y + djk_z * djk_z;
    if (rjk2 < kMinimumDistanceSquared || rjk2 > atm_cut_sq) continue;
    const double rjk = sqrt(rjk2);
    const double w_jk = smooth_outer_cutoff(rjk, kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr);
    if (w_jk <= 0.0) continue;
    const double dw_jk_over_r =
        smooth_outer_cutoff_derivative(rjk, kD4AtmCutoffBohr, kD4CutoffSwitchWidthBohr) / rjk;

    const auto ciq = c6_zero_mat[i * nat + nq.atom];
    const auto cpq = c6_zero_mat[np.atom * nat + nq.atom];
    const auto atm = d4_math::atm_response<false, true>(
        np.r2, nq.r2, rjk2, r0_ip, r0_mat[i * nat + nq.atom], r0_mat[np.atom * nat + nq.atom],
        cip.c6, ciq.c6, cpq.c6, s9);

    const double w_tri = np.w_cut * nq.w_cut * w_jk;
    const double s_ip =
        kThird * (w_tri * atm.radial[0] + (np.dw_over_r * nq.w_cut * w_jk) * atm.energy);
    const double s_iq =
        kThird * (w_tri * atm.radial[1] + (np.w_cut * nq.dw_over_r * w_jk) * atm.energy);
    const double s_pq =
        kThird * (w_tri * atm.radial[2] + (np.w_cut * nq.w_cut * dw_jk_over_r) * atm.energy);

    if (need_forces) {
      atomic_add_fp64(grad + 3 * i + 0, s_ip * (-np.dx) + s_iq * (-nq.dx));
      atomic_add_fp64(grad + 3 * i + 1, s_ip * (-np.dy) + s_iq * (-nq.dy));
      atomic_add_fp64(grad + 3 * i + 2, s_ip * (-np.dz) + s_iq * (-nq.dz));

      atomic_add_fp64(grad + 3 * np.atom + 0, s_ip * np.dx + s_pq * (-djk_x));
      atomic_add_fp64(grad + 3 * np.atom + 1, s_ip * np.dy + s_pq * (-djk_y));
      atomic_add_fp64(grad + 3 * np.atom + 2, s_ip * np.dz + s_pq * (-djk_z));

      atomic_add_fp64(grad + 3 * nq.atom + 0, s_iq * nq.dx + s_pq * djk_x);
      atomic_add_fp64(grad + 3 * nq.atom + 1, s_iq * nq.dy + s_pq * djk_y);
      atomic_add_fp64(grad + 3 * nq.atom + 2, s_iq * nq.dz + s_pq * djk_z);
    }
    if (need_stress) {
      add_virial_radial_dev(virial, np.dx, np.dy, np.dz, s_ip);
      add_virial_radial_dev(virial, nq.dx, nq.dy, nq.dz, s_iq);
      add_virial_radial_dev(virial, djk_x, djk_y, djk_z, s_pq);
    }

    const double c_scale = kThird * w_tri;
    atomic_add_fp64(dE_dd4cn + i, c_scale * (atm.coefficient[0] * cip.first_cn +
                                             atm.coefficient[1] * ciq.first_cn));
    atomic_add_fp64(dE_dd4cn + np.atom, c_scale * (atm.coefficient[0] * cip.second_cn +
                                                   atm.coefficient[2] * cpq.first_cn));
    atomic_add_fp64(dE_dd4cn + nq.atom, c_scale * (atm.coefficient[1] * ciq.second_cn +
                                                   atm.coefficient[2] * cpq.second_cn));
  }
}

__global__ void periodic_d4_cn_chain_deriv_kernel(
    std::int32_t nat, const std::int32_t* atomic_numbers, const double* positions,
    const double* dE_dd4cn, d4_shared::D4Tables d4_tables, DevicePeriodicCell cell, std::int32_t bx,
    std::int32_t by, std::int32_t bz, bool need_forces, bool need_stress, double* grad,
    double* virial) {
  const std::int32_t pair_idx = static_cast<std::int32_t>(blockIdx.x);
  const std::int32_t n_pairs = nat * (nat + 1) / 2;
  if (pair_idx >= n_pairs) return;

  std::int32_t i = static_cast<std::int32_t>(
      floor(0.5 * (sqrt(1.0 + 8.0 * static_cast<double>(pair_idx)) - 1.0)));
  while ((i + 1) * (i + 2) / 2 <= pair_idx) ++i;
  while (i * (i + 1) / 2 > pair_idx) --i;
  const std::int32_t j = pair_idx - i * (i + 1) / 2;
  const bool same_atom = (i == j);
  if (same_atom && !need_stress) return;

  const double cn_weight = same_atom ? dE_dd4cn[i] : (dE_dd4cn[i] + dE_dd4cn[j]);
  if (cn_weight == 0.0) return;

  const auto& elem_i = d4_tables.elements[atomic_numbers[i] - 1];
  const auto& elem_j = d4_tables.elements[atomic_numbers[j] - 1];
  const auto cn_param = d4_math::coordination_parameters(elem_i, elem_j);

  double base_x = 0.0, base_y = 0.0, base_z = 0.0;
  if (!same_atom) {
    min_image_diff_dev(cell, positions[3 * i], positions[3 * i + 1], positions[3 * i + 2],
                       positions[3 * j], positions[3 * j + 1], positions[3 * j + 2], base_x, base_y,
                       base_z);
  }
  const std::int32_t nx_len = 2 * bx + 1;
  const std::int32_t ny_len = 2 * by + 1;
  const std::int32_t nz_len = 2 * bz + 1;
  const std::int32_t total_t = nx_len * ny_len * nz_len;
  constexpr double cn_cut_sq = kD4CnCutoffBohr * kD4CnCutoffBohr;

  double gx = 0.0, gy = 0.0, gz = 0.0;
  for (std::int32_t tid = static_cast<std::int32_t>(threadIdx.x); tid < total_t;
       tid += static_cast<std::int32_t>(blockDim.x)) {
    const std::int32_t nz = (tid % nz_len) - bz;
    const std::int32_t ny = ((tid / nz_len) % ny_len) - by;
    const std::int32_t nx = (tid / (ny_len * nz_len)) - bx;
    if (same_atom && nx == 0 && ny == 0 && nz == 0) continue;

    double tx, ty, tz;
    frac_to_cart_dev(cell, static_cast<double>(nx), static_cast<double>(ny),
                     static_cast<double>(nz), tx, ty, tz);
    const double dx = base_x + tx;
    const double dy = base_y + ty;
    const double dz = base_z + tz;
    const double r2 = dx * dx + dy * dy + dz * dz;
    if (r2 > cn_cut_sq || r2 < kMinimumDistanceSquared) continue;
    const double r = sqrt(r2);
    const double scale = cn_weight * d4_math::coordination_pair(cn_param, r).derivative / r;
    if (need_forces && !same_atom) {
      gx += scale * dx;
      gy += scale * dy;
      gz += scale * dz;
    }
    if (need_stress) add_virial_radial_dev(virial, dx, dy, dz, scale);
  }
  if (need_forces && !same_atom && (gx != 0.0 || gy != 0.0 || gz != 0.0)) {
    atomic_add_fp64(grad + 3 * i + 0, gx);
    atomic_add_fp64(grad + 3 * i + 1, gy);
    atomic_add_fp64(grad + 3 * i + 2, gz);
    atomic_add_fp64(grad + 3 * j + 0, -gx);
    atomic_add_fp64(grad + 3 * j + 1, -gy);
    atomic_add_fp64(grad + 3 * j + 2, -gz);
  }
}

// --- Persistent per-system CUDA execution state -----------------------------

struct PeriodicCudaKey {
  std::vector<std::int32_t> atomic_numbers;
  int charge = 0;
  std::int32_t unpaired_electrons = 0;
  std::int32_t maximum_iterations = 250;
  std::int32_t mixer_history = 8;
  double mixer_damping = 0.4;
  double charge_tolerance = 1.0e-6;
  double energy_tolerance = 1.0e-8;
  double electronic_temperature = GENERATIVEQC_XTB_DEFAULT_ELECTRONIC_TEMPERATURE;
  bool operator==(const PeriodicCudaKey&) const = default;
};

struct PeriodicCudaSystemState {
  PeriodicCudaKey key;
  BasisPlan basis;
  IntegralPlan integrals;
  CoordinationPlan coordination;
  RepulsionPlan repulsion;
  H0Plan h0;
  WavefunctionLayout wfn_layout;
  ES2Plan es2;
  ES3Plan es3;
  AES2Plan aes2;

  double min_prim_exponent = 1.0;
  double n_alpha = 0.0;
  double n_beta = 0.0;
  std::vector<double> ref_shell_occ;

  // Immutable topology/parameter device buffers.
  DeviceBuf<std::int32_t> d_atomic_numbers;
  DeviceBuf<std::int64_t> d_atom_shell_offsets;
  DeviceBuf<std::int64_t> d_shell_orb_offsets;
  DeviceBuf<std::int64_t> d_shell_prim_offsets;
  DeviceBuf<std::int64_t> d_shell_to_atom;
  DeviceBuf<std::int64_t> d_orb_to_shell;
  DeviceBuf<std::int64_t> d_orb_to_atom;
  DeviceBuf<std::uint8_t> d_ang_mom;
  DeviceBuf<double> d_prim_exp, d_prim_coeff;
  DeviceBuf<double> d_cov_radius, d_rep_sqrt_alpha, d_rep_eff_charge;
  DeviceBuf<std::uint8_t> d_rep_light;
  DeviceBuf<double> d_h0_levels, d_h0_cn_scale, d_h0_radii, d_h0_poly, d_h0_pair_scale;
  DeviceBuf<double> d_es2_hardness, d_es3_gamma3;
  DeviceBuf<double> d_aes2_mrad0, d_aes2_val_cn, d_aes2_dk, d_aes2_qk;
  DeviceBuf<double> d_ref_shell_occ;

  // Geometry / matrices / SCC / derivative device buffers.
  DeviceBuf<double> d_positions, d_cn, d_mrad, d_dmrad_dcn;
  DeviceBuf<double> d_overlap, d_overlap_chol, d_core_h, d_hamiltonian, d_h_work;
  DeviceBuf<double> d_dipole_int, d_quad_int;
  DeviceBuf<double> d_evals, d_occ_tot, d_c_f, d_c_fe, d_density, d_ewd;
  DeviceBuf<double> d_es2_matrix, d_amat_sd, d_amat_dd, d_amat_sq;
  DeviceBuf<double> d_d4_cn, d_d4_pair_damping, d_d4_w, d_d4_w_cn, d_d4_w_q, d_c6_scc, d_r0_mat;
  DeviceBuf<d4_shared::D4CachedPairCoefficient> d_c6_zero;
  DeviceBuf<double> d_qsh, d_qat, d_dipole, d_quadrupole;
  DeviceBuf<double> d_raw_qsh, d_raw_qat, d_raw_dipole, d_raw_quadrupole;
  DeviceBuf<double> d_vsh, d_vat, d_vd, d_vQ;
  DeviceBuf<double> d_prev_x, d_prev_f, d_df_hist, d_u_hist, d_omega_hist, d_broyden_a, d_prev_e;
  DeviceBuf<double> d_rep_energy, d_atm_energy, d_ent_energy;
  DeviceBuf<double> d_grad, d_virial, d_dE_dcn, d_dE_dd4cn;
  DeviceBuf<DeviceSccStatus> d_scc_status;
  DeviceBuf<std::int32_t> d_error_flag, d_cusolver_info;
  DeviceBuf<double> d_potrf_ws;
  DeviceBuf<std::uint8_t> d_syevd_ws;
  std::vector<std::uint8_t> h_syevd_ws;
  int potrf_lwork = 0;
  std::size_t syevd_dbytes = 0;
  std::size_t syevd_hbytes = 0;

  // Per-geometry lattice/WS/ATM device lists (bounded & reused).
  DeviceBuf<DeviceVec3> d_es2_dtrans, d_aes2_dtrans;
  DeviceBuf<DeviceRecipVec> d_es2_rtrans, d_aes2_rtrans;
  DeviceBuf<std::int32_t> d_ws_offsets, d_atm_counts, d_atm_offsets;
  DeviceBuf<DeviceWsImage> d_ws_images;
  DeviceBuf<DeviceAtmNeighbor> d_atm_neighbors;

  // Device-resident warm SCC checkpoint.
  struct WarmCheckpoint {
    bool valid = false;
    bool cleared = false;
    bool prior_failed = false;
    bool invalidated = false;
    std::array<double, 9> lattice{};
    DeviceBuf<double> d_qsh, d_qat, d_dipole, d_quadrupole;
  } warm;

  bool warm_lattice_matches(const std::array<double, 9>& lattice) const noexcept {
    if (!warm.valid) return false;
    for (int i = 0; i < 9; ++i) {
      if (std::abs(warm.lattice[i] - lattice[i]) > kLatticeMatchTolerance) return false;
    }
    return true;
  }

  void clear_warm() noexcept {
    warm.valid = false;
    warm.cleared = true;
    warm.prior_failed = false;
    warm.invalidated = false;
  }

  void invalidate_warm_after_failure() noexcept {
    warm.valid = false;
    warm.cleared = false;
    warm.prior_failed = true;
    warm.invalidated = false;
  }

  generativeqc_xtb_status_t build(cusolverDnHandle_t cusolver, cusolverDnParams_t cusolver_params,
                                  cudaStream_t stream, std::string& error) {
    const std::int64_t nat = static_cast<std::int64_t>(key.atomic_numbers.size());
    std::array<std::int64_t, 2> atom_offsets{0, nat};
    std::array<double, 1> charges{static_cast<double>(key.charge)};
    std::array<std::int32_t, 1> unpaired{key.unpaired_electrons};
    std::array<std::int32_t, 1> spin_ch{1};

    auto st = make_basis_plan(1, nat, atom_offsets.data(), key.atomic_numbers.data(), basis, error);
    if (st != GENERATIVEQC_XTB_STATUS_SUCCESS) return st;
    st = make_integral_plan(basis, integrals, error);
    if (st != GENERATIVEQC_XTB_STATUS_SUCCESS) return st;
    st = make_coordination_plan(1, nat, atom_offsets.data(), key.atomic_numbers.data(),
                                coordination, error);
    if (st != GENERATIVEQC_XTB_STATUS_SUCCESS) return st;
    st = make_repulsion_plan(1, nat, atom_offsets.data(), key.atomic_numbers.data(), repulsion,
                             error);
    if (st != GENERATIVEQC_XTB_STATUS_SUCCESS) return st;
    st = make_h0_plan(basis, integrals, key.atomic_numbers.data(), h0, error);
    if (st != GENERATIVEQC_XTB_STATUS_SUCCESS) return st;
    st = make_wavefunction_layout(basis, key.atomic_numbers.data(), charges.data(), unpaired.data(),
                                  spin_ch.data(), wfn_layout, error);
    if (st != GENERATIVEQC_XTB_STATUS_SUCCESS) return st;
    st = make_es2_plan(basis, key.atomic_numbers.data(), es2, error);
    if (st != GENERATIVEQC_XTB_STATUS_SUCCESS) return st;
    st = make_es3_plan(basis, key.atomic_numbers.data(), es3, error);
    if (st != GENERATIVEQC_XTB_STATUS_SUCCESS) return st;
    st = make_aes2_plan(basis, key.atomic_numbers.data(), aes2, error);
    if (st != GENERATIVEQC_XTB_STATUS_SUCCESS) return st;

    min_prim_exponent = std::numeric_limits<double>::infinity();
    for (double e : basis.primitive_exponents) {
      if (e > 0.0 && e < min_prim_exponent) min_prim_exponent = e;
    }

    const std::size_t nat_u = static_cast<std::size_t>(nat);
    const std::size_t nsh_u = static_cast<std::size_t>(basis.total_shells);
    const std::size_t norb_u = static_cast<std::size_t>(basis.total_orbitals);
    const std::size_t mat_u = norb_u * norb_u;

    // Derive reference shell occupations and electron counts from GFN2 element parameters.
    ref_shell_occ.assign(nsh_u, 0.0);
    double total_ref_electrons = 0.0;
    for (std::size_t a = 0; a < nat_u; ++a) {
      const auto* elem =
          parameters::gfn2::find_element(static_cast<std::uint32_t>(key.atomic_numbers[a]));
      if (elem == nullptr) {
        error = "periodic CUDA GFN2 unsupported element";
        return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
      }
      const std::int64_t sh0 = basis.atom_shell_offsets[a];
      for (std::size_t ls = 0; ls < elem->shell_count; ++ls) {
        const double occ = parameters::gfn2::kShells[elem->shell_offset + ls].reference_occupation;
        ref_shell_occ[static_cast<std::size_t>(sh0) + ls] = occ;
        total_ref_electrons += occ;
      }
    }
    const double n_elec = total_ref_electrons - static_cast<double>(key.charge);
    n_alpha = 0.5 * (n_elec + static_cast<double>(key.unpaired_electrons));
    n_beta = 0.5 * (n_elec - static_cast<double>(key.unpaired_electrons));

    std::vector<std::int64_t> orb_to_shell(norb_u), orb_to_atom(norb_u);
    for (std::size_t s = 0; s < nsh_u; ++s) {
      for (std::int64_t o = basis.shell_orbital_offsets[s]; o < basis.shell_orbital_offsets[s + 1];
           ++o) {
        orb_to_shell[static_cast<std::size_t>(o)] = static_cast<std::int64_t>(s);
        orb_to_atom[static_cast<std::size_t>(o)] = basis.shell_to_atom[s];
      }
    }

    auto check_cuda = [&](cudaError_t err) -> bool {
      if (err != cudaSuccess) {
        error =
            std::string("periodic CUDA GFN2 allocation/upload failed: ") + cudaGetErrorString(err);
        return false;
      }
      return true;
    };

    if (!check_cuda(d_atomic_numbers.upload(key.atomic_numbers.data(), nat_u, stream)) ||
        !check_cuda(
            d_atom_shell_offsets.upload(basis.atom_shell_offsets.data(), nat_u + 1, stream)) ||
        !check_cuda(
            d_shell_orb_offsets.upload(basis.shell_orbital_offsets.data(), nsh_u + 1, stream)) ||
        !check_cuda(
            d_shell_prim_offsets.upload(basis.shell_primitive_offsets.data(), nsh_u + 1, stream)) ||
        !check_cuda(d_shell_to_atom.upload(basis.shell_to_atom.data(), nsh_u, stream)) ||
        !check_cuda(d_orb_to_shell.upload(orb_to_shell.data(), norb_u, stream)) ||
        !check_cuda(d_orb_to_atom.upload(orb_to_atom.data(), norb_u, stream)) ||
        !check_cuda(d_ang_mom.upload(basis.angular_momenta.data(), nsh_u, stream)) ||
        !check_cuda(d_prim_exp.upload(basis.primitive_exponents.data(),
                                      basis.primitive_exponents.size(), stream)) ||
        !check_cuda(d_prim_coeff.upload(basis.primitive_coefficients.data(),
                                        basis.primitive_coefficients.size(), stream)) ||
        !check_cuda(d_cov_radius.upload(coordination.covalent_radius.data(), nat_u, stream)) ||
        !check_cuda(d_rep_sqrt_alpha.upload(repulsion.sqrt_alpha.data(), nat_u, stream)) ||
        !check_cuda(d_rep_eff_charge.upload(repulsion.effective_charge.data(), nat_u, stream)) ||
        !check_cuda(d_rep_light.upload(repulsion.light_element.data(), nat_u, stream)) ||
        !check_cuda(d_h0_levels.upload(h0.shell_levels.data(), nsh_u, stream)) ||
        !check_cuda(d_h0_cn_scale.upload(h0.shell_coordination_scale.data(), nsh_u, stream)) ||
        !check_cuda(d_h0_radii.upload(h0.atomic_radii.data(), nat_u, stream)) ||
        !check_cuda(d_h0_poly.upload(h0.shell_polynomial.data(), nsh_u, stream)) ||
        !check_cuda(d_h0_pair_scale.upload(h0.shell_pair_scale.data(), nsh_u * nsh_u, stream)) ||
        !check_cuda(d_es2_hardness.upload(es2.shell_hardness().data(), nsh_u, stream)) ||
        !check_cuda(d_es3_gamma3.upload(es3.shell_gamma3.data(), nsh_u, stream)) ||
        !check_cuda(d_aes2_mrad0.upload(aes2.multipole_radius().data(), nat_u, stream)) ||
        !check_cuda(d_aes2_val_cn.upload(aes2.multipole_valence_cn().data(), nat_u, stream)) ||
        !check_cuda(d_aes2_dk.upload(aes2.dipole_kernel().data(), nat_u, stream)) ||
        !check_cuda(d_aes2_qk.upload(aes2.quadrupole_kernel().data(), nat_u, stream)) ||
        !check_cuda(d_ref_shell_occ.upload(ref_shell_occ.data(), nsh_u, stream))) {
      return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
    }

    const std::size_t mix_dim = nsh_u + 9u * nat_u;
    const std::size_t hist_cap =
        static_cast<std::size_t>(std::min<std::int32_t>(key.mixer_history, kMaxBroydenHistory));
    const std::size_t d4_w_len = nat_u * static_cast<std::size_t>(d4_shared::kD4MaximumReferences);

    if (!check_cuda(d_positions.ensure(3u * nat_u)) || !check_cuda(d_cn.ensure(nat_u)) ||
        !check_cuda(d_mrad.ensure(nat_u)) || !check_cuda(d_dmrad_dcn.ensure(nat_u)) ||
        !check_cuda(d_overlap.ensure(mat_u)) || !check_cuda(d_overlap_chol.ensure(mat_u)) ||
        !check_cuda(d_core_h.ensure(mat_u)) || !check_cuda(d_hamiltonian.ensure(mat_u)) ||
        !check_cuda(d_h_work.ensure(mat_u)) || !check_cuda(d_dipole_int.ensure(3u * mat_u)) ||
        !check_cuda(d_quad_int.ensure(6u * mat_u)) || !check_cuda(d_evals.ensure(norb_u)) ||
        !check_cuda(d_occ_tot.ensure(2u * norb_u)) || !check_cuda(d_c_f.ensure(mat_u)) ||
        !check_cuda(d_c_fe.ensure(mat_u)) || !check_cuda(d_density.ensure(mat_u)) ||
        !check_cuda(d_ewd.ensure(mat_u)) || !check_cuda(d_es2_matrix.ensure(nsh_u * nsh_u)) ||
        !check_cuda(d_amat_sd.ensure(nat_u * nat_u * 3u)) ||
        !check_cuda(d_amat_dd.ensure(nat_u * nat_u * 9u)) ||
        !check_cuda(d_amat_sq.ensure(nat_u * nat_u * 6u)) || !check_cuda(d_d4_cn.ensure(nat_u)) ||
        !check_cuda(d_d4_pair_damping.ensure(nat_u * nat_u)) ||
        !check_cuda(d_d4_w.ensure(d4_w_len)) || !check_cuda(d_d4_w_cn.ensure(d4_w_len)) ||
        !check_cuda(d_d4_w_q.ensure(d4_w_len)) || !check_cuda(d_c6_scc.ensure(nat_u * nat_u)) ||
        !check_cuda(d_r0_mat.ensure(nat_u * nat_u)) ||
        !check_cuda(d_c6_zero.ensure(nat_u * nat_u)) || !check_cuda(d_qsh.ensure(nsh_u)) ||
        !check_cuda(d_qat.ensure(nat_u)) || !check_cuda(d_dipole.ensure(3u * nat_u)) ||
        !check_cuda(d_quadrupole.ensure(6u * nat_u)) || !check_cuda(d_raw_qsh.ensure(nsh_u)) ||
        !check_cuda(d_raw_qat.ensure(nat_u)) || !check_cuda(d_raw_dipole.ensure(3u * nat_u)) ||
        !check_cuda(d_raw_quadrupole.ensure(6u * nat_u)) || !check_cuda(d_vsh.ensure(nsh_u)) ||
        !check_cuda(d_vat.ensure(nat_u)) || !check_cuda(d_vd.ensure(3u * nat_u)) ||
        !check_cuda(d_vQ.ensure(6u * nat_u)) || !check_cuda(d_prev_x.ensure(mix_dim)) ||
        !check_cuda(d_prev_f.ensure(mix_dim)) ||
        !check_cuda(d_df_hist.ensure(hist_cap * mix_dim)) ||
        !check_cuda(d_u_hist.ensure(hist_cap * mix_dim)) ||
        !check_cuda(d_omega_hist.ensure(hist_cap)) ||
        !check_cuda(d_broyden_a.ensure(hist_cap * hist_cap)) || !check_cuda(d_prev_e.ensure(1u)) ||
        !check_cuda(d_rep_energy.ensure(1u)) || !check_cuda(d_atm_energy.ensure(1u)) ||
        !check_cuda(d_ent_energy.ensure(1u)) || !check_cuda(d_grad.ensure(3u * nat_u)) ||
        !check_cuda(d_virial.ensure(9u)) || !check_cuda(d_dE_dcn.ensure(nat_u)) ||
        !check_cuda(d_dE_dd4cn.ensure(nat_u)) || !check_cuda(d_scc_status.ensure(1u)) ||
        !check_cuda(d_error_flag.ensure(1u)) || !check_cuda(d_cusolver_info.ensure(1u)) ||
        !check_cuda(d_atm_counts.ensure(nat_u)) || !check_cuda(d_atm_offsets.ensure(nat_u + 1u)) ||
        !check_cuda(warm.d_qsh.ensure(nsh_u)) || !check_cuda(warm.d_qat.ensure(nat_u)) ||
        !check_cuda(warm.d_dipole.ensure(3u * nat_u)) ||
        !check_cuda(warm.d_quadrupole.ensure(6u * nat_u))) {
      return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
    }

    // Query cuSOLVER workspaces once per topology.
    const int n = static_cast<int>(norb_u);
    if (cusolverDnDpotrf_bufferSize(cusolver, CUBLAS_FILL_MODE_LOWER, n, d_overlap_chol.ptr, n,
                                    &potrf_lwork) != CUSOLVER_STATUS_SUCCESS) {
      error = "periodic CUDA GFN2 cusolverDnDpotrf_bufferSize failed";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
    if (!check_cuda(d_potrf_ws.ensure(static_cast<std::size_t>(std::max(potrf_lwork, 1))))) {
      return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
    }
    if (cusolverDnXsyevd_bufferSize(cusolver, cusolver_params, CUSOLVER_EIG_MODE_VECTOR,
                                    CUBLAS_FILL_MODE_LOWER, static_cast<std::int64_t>(n),
                                    CUDA_R_64F, d_h_work.ptr, static_cast<std::int64_t>(n),
                                    CUDA_R_64F, d_evals.ptr, CUDA_R_64F, &syevd_dbytes,
                                    &syevd_hbytes) != CUSOLVER_STATUS_SUCCESS) {
      error = "periodic CUDA GFN2 cusolverDnXsyevd_bufferSize failed";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
    if (!check_cuda(d_syevd_ws.ensure(std::max<std::size_t>(syevd_dbytes, 1u)))) {
      return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
    }
    h_syevd_ws.resize(std::max<std::size_t>(syevd_hbytes, 1u));
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  }
};

}  // namespace

struct Gfn2PeriodicCudaExecutionCache::Impl {
  explicit Impl(int dev_id, void* user_stream)
      : device_id(dev_id), stream(static_cast<cudaStream_t>(user_stream)) {}

  ~Impl() { reset_resources(); }

  void reset_resources() noexcept {
    const bool has_any = initialized || !systems.empty() || d_d4_elements.ptr != nullptr ||
                         d_d4_references.ptr != nullptr || d_d4_ref_c6.ptr != nullptr ||
                         cusolver_params != nullptr || cusolver != nullptr || cublas != nullptr ||
                         (owns_stream && stream != nullptr);
    if (!has_any) return;
    int prev_dev = 0;
    const bool restore = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != device_id);
    if (cudaSetDevice(device_id) == cudaSuccess) {
      // Drain all pending work on the stream before freeing device buffers and
      // destroying cuBLAS/cuSOLVER handles or the stream itself.
      if (stream != nullptr) {
        (void)cudaStreamSynchronize(stream);
      }
      systems.clear();
      d_d4_elements.release();
      d_d4_references.release();
      d_d4_ref_c6.release();
      if (cusolver_params != nullptr) {
        cusolverDnDestroyParams(cusolver_params);
        cusolver_params = nullptr;
      }
      if (cusolver != nullptr) {
        cusolverDnDestroy(cusolver);
        cusolver = nullptr;
      }
      if (cublas != nullptr) {
        cublasDestroy(cublas);
        cublas = nullptr;
      }
      if (owns_stream && stream != nullptr) {
        cudaStreamDestroy(stream);
        stream = nullptr;
        owns_stream = false;
      }
      if (restore) cudaSetDevice(prev_dev);
    }
    initialized = false;
  }

  std::mutex mutex;
  int device_id = 0;
  cudaStream_t stream = nullptr;
  bool owns_stream = false;
  bool initialized = false;
  cublasHandle_t cublas = nullptr;
  cusolverDnHandle_t cusolver = nullptr;
  cusolverDnParams_t cusolver_params = nullptr;

  DeviceBuf<d4_shared::data::D4ElementData> d_d4_elements;
  DeviceBuf<d4_shared::data::D4ReferenceData> d_d4_references;
  DeviceBuf<double> d_d4_ref_c6;
  d4_shared::D4Tables d4_device_tables{};

  std::vector<PeriodicCudaKey> keys;
  std::vector<std::unique_ptr<PeriodicCudaSystemState>> systems;
  std::vector<std::uint8_t> workspace_reused;

  generativeqc_xtb_status_t ensure_initialized(std::string& error) {
    if (initialized) return GENERATIVEQC_XTB_STATUS_SUCCESS;
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || device_id < 0 || device_id >= count) {
      error = "CUDA device unavailable for periodic GFN2-xTB execution";
      return GENERATIVEQC_XTB_STATUS_BACKEND_UNAVAILABLE;
    }
    if (cudaSetDevice(device_id) != cudaSuccess) {
      error = "failed to select CUDA device for periodic GFN2-xTB";
      return GENERATIVEQC_XTB_STATUS_BACKEND_UNAVAILABLE;
    }
    if (stream == nullptr) {
      if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        error = "failed to create CUDA stream for periodic GFN2-xTB";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      owns_stream = true;
    }
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS ||
        cublasSetStream(cublas, stream) != CUBLAS_STATUS_SUCCESS ||
        cusolverDnCreate(&cusolver) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnSetStream(cusolver, stream) != CUSOLVER_STATUS_SUCCESS ||
        cusolverDnCreateParams(&cusolver_params) != CUSOLVER_STATUS_SUCCESS) {
      reset_resources();
      error = "failed to initialize cuBLAS/cuSOLVER handles for periodic GFN2-xTB";
      return GENERATIVEQC_XTB_STATUS_BACKEND_UNAVAILABLE;
    }

    // Upload canonical immutable GFN2 D4 tables once to device.
    const auto host_tables = d4_shared::gfn2_d4_host_tables();
    if (d_d4_elements.upload(host_tables.elements, host_tables.element_count, stream) !=
            cudaSuccess ||
        d_d4_references.upload(host_tables.references, host_tables.reference_count, stream) !=
            cudaSuccess ||
        d_d4_ref_c6.upload(host_tables.reference_c6, host_tables.reference_c6_count, stream) !=
            cudaSuccess) {
      reset_resources();
      error = "failed to upload GFN2 D4 tables to CUDA device";
      return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
    }
    d4_device_tables = host_tables;
    d4_device_tables.elements = d_d4_elements.ptr;
    d4_device_tables.references = d_d4_references.ptr;
    d4_device_tables.reference_c6 = d_d4_ref_c6.ptr;
    initialized = true;
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  }

  generativeqc_xtb_status_t ensure_systems(const std::vector<PeriodicCudaKey>& requested,
                                           bool& had_prior_topology, std::string& error) {
    had_prior_topology = !keys.empty();
    if (requested == keys) {
      workspace_reused.assign(requested.size(), 1u);
      return GENERATIVEQC_XTB_STATUS_SUCCESS;
    }
    std::vector<std::unique_ptr<PeriodicCudaSystemState>> candidate;
    candidate.reserve(requested.size());
    StreamDrainGuard build_drain{stream};
    for (const auto& k : requested) {
      auto st = std::make_unique<PeriodicCudaSystemState>();
      st->key = k;
      const auto status = st->build(cusolver, cusolver_params, stream, error);
      if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
      candidate.push_back(std::move(st));
    }
    if (!systems.empty() && stream != nullptr) {
      (void)cudaStreamSynchronize(stream);
    }
    build_drain.disarm();
    systems.swap(candidate);
    keys = requested;
    workspace_reused.assign(keys.size(), 0u);
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  }

  generativeqc_xtb_status_t execute_one(PeriodicCudaSystemState& st,
                                        const Gfn2PeriodicSystemRequest& sys_req,
                                        const Gfn2PeriodicBatchRequest& batch_req, bool reused,
                                        bool had_prior_topology, Gfn2PeriodicSystemResult& out,
                                        std::string& error) {
    PeriodicCell cell;
    std::string cell_err;
    if (!PeriodicCell::create(sys_req.lattice, sys_req.pbc, cell, cell_err)) {
      error = cell_err;
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }

    const std::int32_t nat = static_cast<std::int32_t>(st.basis.total_atoms);
    const std::int32_t nsh = static_cast<std::int32_t>(st.basis.total_shells);
    const std::int32_t norb = static_cast<std::int32_t>(st.basis.total_orbitals);
    const std::int32_t n_pairs = nat * (nat + 1) / 2;

    // Unconditionally invalidate any cached warm checkpoint when the cell lattice
    // changes, even on a fresh solve with update_warm_state=false, so a later
    // warm request for the original lattice cannot silently reuse stale state.
    if (reused && st.warm.valid && !st.warm_lattice_matches(sys_req.lattice)) {
      st.warm.valid = false;
      st.warm.cleared = false;
      st.warm.prior_failed = false;
      st.warm.invalidated = true;
    }

    // Warm-start disposition matching CPU contract identically.
    bool warm_used = false;
    Gfn2SccDisposition disposition = Gfn2SccDisposition::kFreshRequested;
    if (!sys_req.warm_start) {
      disposition = Gfn2SccDisposition::kFreshRequested;
    } else if (!reused) {
      disposition = had_prior_topology ? Gfn2SccDisposition::kFreshTopologyOrPolicyChanged
                                       : Gfn2SccDisposition::kFreshNoPriorState;
    } else if (st.warm.valid) {
      warm_used = true;
      disposition = Gfn2SccDisposition::kWarmStateReused;
    } else if (st.warm.invalidated) {
      disposition = Gfn2SccDisposition::kFreshInvalidatedState;
    } else if (st.warm.cleared) {
      disposition = Gfn2SccDisposition::kFreshCleared;
    } else if (st.warm.prior_failed) {
      disposition = Gfn2SccDisposition::kFreshPriorSolveFailed;
    } else {
      disposition = Gfn2SccDisposition::kFreshNoPriorState;
    }
    out.workspace_reused = reused;
    out.warm_scc_state_used = warm_used;
    out.warm_scc_fallback = false;
    out.scc_disposition = disposition;

    // Prepare pure-geometry cell & spherical lattice lists (generic PeriodicCell).
    DevicePeriodicCell dcell{};
    for (int i = 0; i < 9; ++i) {
      dcell.lattice[i] = cell.lattice()[i];
      dcell.inv_lattice[i] = cell.inverse_lattice()[i];
    }
    dcell.volume = cell.volume();

    const double vol = cell.volume();
    const auto& dnorms = cell.direct_norms();
    const double cell_half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
    const double alpha_es2 = (batch_req.ewald_alpha_es2_override > 0.0 &&
                              std::isfinite(batch_req.ewald_alpha_es2_override))
                                 ? batch_req.ewald_alpha_es2_override
                                 : select_ewald_alpha(cell, false);
    const double alpha_aes2 = (batch_req.ewald_alpha_aes2_override > 0.0 &&
                               std::isfinite(batch_req.ewald_alpha_aes2_override))
                                  ? batch_req.ewald_alpha_aes2_override
                                  : select_ewald_alpha(cell, true);

    const double es2_dir_cut = search_ewald_cutoff(
        [alpha_es2](double d) { return ewald_dir_term(d, alpha_es2, false); }, kEwaldEs2Tolerance);
    const double es2_rec_cut = search_ewald_cutoff(
        [alpha_es2, vol](double g) { return ewald_rec_term(g, alpha_es2, vol, false); },
        kEwaldEs2Tolerance);
    const double aes2_ew_cut =
        search_ewald_cutoff([alpha_aes2](double d) { return ewald_dir_term(d, alpha_aes2, true); },
                            kEwaldAes2Tolerance);
    const double aes2_rec_cut = search_ewald_cutoff(
        [alpha_aes2, vol](double g) { return ewald_rec_term(g, alpha_aes2, vol, true); },
        kEwaldAes2Tolerance);
    const double aes2_damp_cut = std::max(aes2_ew_cut, kAes2DampingCutoffBohr);
    const double aes2_damp_cut_sq = aes2_damp_cut * aes2_damp_cut;
    const double aes2_ew_cut_sq = (aes2_ew_cut + 2.0) * (aes2_ew_cut + 2.0);

    std::vector<LatticeTranslation> h_es2_dt, h_aes2_dt;
    std::vector<ReciprocalVector> h_es2_rt, h_aes2_rt;
    if (!cell.enumerate_lattice_translations(
            es2_dir_cut + cell_half_diag, core::kDefaultMaxLatticeImages, true, h_es2_dt, error) ||
        !cell.enumerate_reciprocal_vectors(es2_rec_cut, core::kDefaultMaxLatticeImages, h_es2_rt,
                                           error) ||
        !cell.enumerate_lattice_translations(aes2_damp_cut + cell_half_diag,
                                             core::kDefaultMaxLatticeImages, true, h_aes2_dt,
                                             error) ||
        !cell.enumerate_reciprocal_vectors(aes2_rec_cut, core::kDefaultMaxLatticeImages, h_aes2_rt,
                                           error)) {
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }

    std::vector<DeviceVec3> es2_dt(h_es2_dt.size()), aes2_dt(h_aes2_dt.size());
    for (std::size_t k = 0; k < h_es2_dt.size(); ++k) {
      es2_dt[k] = {h_es2_dt[k].vector[0], h_es2_dt[k].vector[1], h_es2_dt[k].vector[2]};
    }
    for (std::size_t k = 0; k < h_aes2_dt.size(); ++k) {
      aes2_dt[k] = {h_aes2_dt[k].vector[0], h_aes2_dt[k].vector[1], h_aes2_dt[k].vector[2]};
    }
    const double rec_pref = 4.0 * kPi / vol;
    const double inv4_es2 = 0.25 / (alpha_es2 * alpha_es2);
    const double inv4_aes2 = 0.25 / (alpha_aes2 * alpha_aes2);
    std::vector<DeviceRecipVec> es2_rt(h_es2_rt.size()), aes2_rt(h_aes2_rt.size());
    for (std::size_t k = 0; k < h_es2_rt.size(); ++k) {
      const double g2 = h_es2_rt[k].norm_squared;
      es2_rt[k] = {h_es2_rt[k].vector[0], h_es2_rt[k].vector[1], h_es2_rt[k].vector[2], g2,
                   rec_pref * std::exp(-g2 * inv4_es2) / g2};
    }
    for (std::size_t k = 0; k < h_aes2_rt.size(); ++k) {
      const double g2 = h_aes2_rt[k].norm_squared;
      aes2_rt[k] = {h_aes2_rt[k].vector[0], h_aes2_rt[k].vector[1], h_aes2_rt[k].vector[2], g2,
                    rec_pref * std::exp(-g2 * inv4_aes2) / g2};
    }

    // Build flat per-pair Wigner-Seitz image geometry table from PeriodicCell.
    std::vector<std::int32_t> ws_offsets(static_cast<std::size_t>(n_pairs) + 1u, 0);
    std::vector<DeviceWsImage> ws_flat;
    std::vector<WignerSeitzImage> ws_tmp;
    for (std::int32_t i = 0; i < nat; ++i) {
      const std::array<double, 3> ri{sys_req.positions[3u * i], sys_req.positions[3u * i + 1u],
                                     sys_req.positions[3u * i + 2u]};
      for (std::int32_t j = 0; j <= i; ++j) {
        const std::int32_t p = i * (i + 1) / 2 + j;
        ws_offsets[static_cast<std::size_t>(p)] = static_cast<std::int32_t>(ws_flat.size());
        if (i != j) {
          const std::array<double, 3> rj{sys_req.positions[3u * j], sys_req.positions[3u * j + 1u],
                                         sys_req.positions[3u * j + 2u]};
          if (!cell.wigner_seitz_images(ri, rj, false, core::kDefaultWignerSeitzToleranceBohr2,
                                        ws_tmp, error)) {
            return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
          }
          for (const auto& img : ws_tmp) {
            DeviceWsImage di{};
            di.vx = img.vector[0];
            di.vy = img.vector[1];
            di.vz = img.vector[2];
            di.r2 = img.norm_squared;
            di.weight = img.weight;
            for (int c = 0; c < 3; ++c) di.wg[c] = img.weight_gradient[c];
            for (int c = 0; c < 9; ++c) di.ws[c] = img.weight_strain[c];
            ws_flat.push_back(di);
          }
        }
      }
    }
    ws_offsets[static_cast<std::size_t>(n_pairs)] = static_cast<std::int32_t>(ws_flat.size());

    // Direct search box bounds for CN/repulsion, integrals, D4 2B, D4 ATM, D4 CN.
    const double max_int_cut = std::sqrt(2.0 * st.integrals.integral_cutoff / st.min_prim_exponent);
    const double max_int_cut_sq = max_int_cut * max_int_cut;
    std::array<std::int32_t, 3> cn_bounds{}, int_bounds{}, d4_bounds{}, atm_bounds{},
        d4_cn_bounds{};
    if (!cell.direct_search_bounds(std::max(kCnCutoffBohr, kRepulsionCutoffBohr), 0.5, cn_bounds,
                                   error) ||
        !cell.direct_search_bounds(max_int_cut, 0.5, int_bounds, error) ||
        !cell.direct_search_bounds(kD4TwoBodyCutoffBohr, 0.5, d4_bounds, error) ||
        !cell.direct_search_bounds(kD4AtmCutoffBohr, 0.5, atm_bounds, error) ||
        !cell.direct_search_bounds(kD4CnCutoffBohr, 0.5, d4_cn_bounds, error)) {
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }

    auto check_cuda = [&](cudaError_t err, const char* what) -> bool {
      if (err != cudaSuccess) {
        error = std::string("periodic CUDA GFN2 ") + what + ": " + cudaGetErrorString(err);
        return false;
      }
      return true;
    };

    // Drain the stream on any early error exit before local upload/download
    // staging vectors and scalars leave scope.
    StreamDrainGuard execute_drain{stream};

    if (!check_cuda(st.d_positions.upload(sys_req.positions.data(), 3u * nat, stream),
                    "upload pos") ||
        !check_cuda(st.d_es2_dtrans.upload(es2_dt.data(), es2_dt.size(), stream),
                    "upload es2 dt") ||
        !check_cuda(st.d_es2_rtrans.upload(es2_rt.data(), es2_rt.size(), stream),
                    "upload es2 rt") ||
        !check_cuda(st.d_aes2_dtrans.upload(aes2_dt.data(), aes2_dt.size(), stream),
                    "upload aes2 dt") ||
        !check_cuda(st.d_aes2_rtrans.upload(aes2_rt.data(), aes2_rt.size(), stream),
                    "upload aes2 rt") ||
        !check_cuda(st.d_ws_offsets.upload(ws_offsets.data(), ws_offsets.size(), stream),
                    "upload ws off") ||
        !check_cuda(st.d_ws_images.upload(ws_flat.data(), ws_flat.size(), stream),
                    "upload ws img") ||
        !check_cuda(cudaMemsetAsync(st.d_cn.ptr, 0, nat * sizeof(double), stream), "zero cn") ||
        !check_cuda(cudaMemsetAsync(st.d_rep_energy.ptr, 0, sizeof(double), stream), "zero rep") ||
        !check_cuda(cudaMemsetAsync(st.d_d4_cn.ptr, 0, nat * sizeof(double), stream),
                    "zero d4 cn") ||
        !check_cuda(cudaMemsetAsync(st.d_atm_energy.ptr, 0, sizeof(double), stream), "zero atm") ||
        !check_cuda(cudaMemsetAsync(st.d_error_flag.ptr, 0, sizeof(std::int32_t), stream),
                    "zero err")) {
      return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
    }

    // 1. Periodic CN & repulsion.
    periodic_cn_repulsion_kernel<<<n_pairs, 256, 0, stream>>>(
        nat, st.d_atomic_numbers.ptr, st.d_positions.ptr, st.d_cov_radius.ptr,
        st.d_rep_sqrt_alpha.ptr, st.d_rep_eff_charge.ptr, st.d_rep_light.ptr, dcell, cn_bounds[0],
        cn_bounds[1], cn_bounds[2], st.d_cn.ptr, st.d_rep_energy.ptr, st.d_error_flag.ptr);

    // 2. Periodic one-electron S, H0, D, Q + symmetrize S & H0.
    periodic_one_electron_kernel<<<nsh * nsh, 64, 0, stream>>>(
        nsh, norb, st.d_shell_to_atom.ptr, st.d_shell_orb_offsets.ptr, st.d_shell_prim_offsets.ptr,
        st.d_ang_mom.ptr, st.d_prim_exp.ptr, st.d_prim_coeff.ptr, st.d_positions.ptr, st.d_cn.ptr,
        st.d_h0_levels.ptr, st.d_h0_cn_scale.ptr, st.d_h0_radii.ptr, st.d_h0_poly.ptr,
        st.d_h0_pair_scale.ptr, st.integrals.integral_cutoff, max_int_cut_sq, dcell, int_bounds[0],
        int_bounds[1], int_bounds[2], st.d_overlap.ptr, st.d_core_h.ptr, st.d_dipole_int.ptr,
        st.d_quad_int.ptr, st.d_error_flag.ptr);
    const int mat_blocks = (norb * norb + 255) / 256;
    symmetrize_pair_matrices_kernel<<<mat_blocks, 256, 0, stream>>>(norb, st.d_overlap.ptr,
                                                                    st.d_core_h.ptr);

    // 3. Periodic ES2 Ewald + smooth Wigner-Seitz matrix.
    periodic_es2_matrix_kernel<<<n_pairs, 256, 0, stream>>>(
        nat, nsh, st.d_atom_shell_offsets.ptr, st.d_es2_hardness.ptr, st.d_es2_dtrans.ptr,
        static_cast<std::int32_t>(es2_dt.size()), st.d_es2_rtrans.ptr,
        static_cast<std::int32_t>(es2_rt.size()), st.d_ws_offsets.ptr, st.d_ws_images.ptr,
        alpha_es2, es2_dir_cut, vol, st.d_es2_matrix.ptr);

    // 4. Periodic AES2 multipole Ewald + damping matrices.
    compute_aes2_mrad_kernel<<<(nat + 63) / 64, 64, 0, stream>>>(
        nat, st.d_cn.ptr, st.d_aes2_mrad0.ptr, st.d_aes2_val_cn.ptr, st.d_mrad.ptr,
        st.d_dmrad_dcn.ptr);
    periodic_aes2_matrices_kernel<<<n_pairs, 128, 0, stream>>>(
        nat, st.d_mrad.ptr, st.d_aes2_dtrans.ptr, static_cast<std::int32_t>(aes2_dt.size()),
        st.d_aes2_rtrans.ptr, static_cast<std::int32_t>(aes2_rt.size()), st.d_ws_offsets.ptr,
        st.d_ws_images.ptr, alpha_aes2, aes2_damp_cut_sq, aes2_ew_cut_sq, st.d_amat_sd.ptr,
        st.d_amat_dd.ptr, st.d_amat_sq.ptr);

    // 5. Periodic D4 CN, two-body damping, and non-SCC q=0 ATM energy.
    const auto d4_params = d4_shared::gfn2_d4_parameters();
    periodic_d4_geometry_kernel<<<n_pairs, 256, 0, stream>>>(
        nat, st.d_atomic_numbers.ptr, st.d_positions.ptr, d4_params, d4_device_tables, dcell,
        d4_bounds[0], d4_bounds[1], d4_bounds[2], st.d_d4_cn.ptr, st.d_d4_pair_damping.ptr,
        st.d_error_flag.ptr);

    std::int32_t max_atm_nbr = 0;
    if (d4_params.s9 > 0.0) {
      prepare_d4_zero_tables_kernel<<<1, kSccBlockThreads, 0, stream>>>(
          nat, st.d_atomic_numbers.ptr, st.d_d4_cn.ptr, d4_params, d4_device_tables, st.d_d4_w.ptr,
          st.d_d4_w_cn.ptr, st.d_d4_w_q.ptr, st.d_c6_zero.ptr, st.d_r0_mat.ptr);
      count_or_fill_atm_neighbors_kernel<<<nat, 1, 0, stream>>>(
          nat, st.d_positions.ptr, dcell, atm_bounds[0], atm_bounds[1], atm_bounds[2], false,
          st.d_atm_counts.ptr, nullptr, nullptr);
      std::vector<std::int32_t> h_counts(static_cast<std::size_t>(nat), 0);
      if (!check_cuda(cudaMemcpyAsync(h_counts.data(), st.d_atm_counts.ptr,
                                      nat * sizeof(std::int32_t), cudaMemcpyDeviceToHost, stream),
                      "copy atm counts") ||
          !check_cuda(cudaStreamSynchronize(stream), "sync atm counts")) {
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      std::vector<std::int32_t> h_offsets(static_cast<std::size_t>(nat) + 1u, 0);
      for (std::int32_t a = 0; a < nat; ++a) {
        h_offsets[static_cast<std::size_t>(a) + 1u] =
            h_offsets[static_cast<std::size_t>(a)] + h_counts[static_cast<std::size_t>(a)];
        if (h_counts[static_cast<std::size_t>(a)] > max_atm_nbr) {
          max_atm_nbr = h_counts[static_cast<std::size_t>(a)];
        }
      }
      const std::size_t total_nbr = static_cast<std::size_t>(h_offsets.back());
      if (!check_cuda(st.d_atm_offsets.upload(h_offsets.data(), h_offsets.size(), stream),
                      "upload atm off") ||
          !check_cuda(st.d_atm_neighbors.ensure(std::max<std::size_t>(total_nbr, 1u), stream),
                      "alloc atm nbr")) {
        return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
      }
      if (max_atm_nbr > 0) {
        count_or_fill_atm_neighbors_kernel<<<nat, 1, 0, stream>>>(
            nat, st.d_positions.ptr, dcell, atm_bounds[0], atm_bounds[1], atm_bounds[2], true,
            nullptr, st.d_atm_offsets.ptr, st.d_atm_neighbors.ptr);
        dim3 atm_grid(static_cast<unsigned>(max_atm_nbr), static_cast<unsigned>(nat), 1u);
        periodic_d4_atm_energy_kernel<<<atm_grid, 128, 0, stream>>>(
            nat, st.d_atm_offsets.ptr, st.d_atm_neighbors.ptr, st.d_c6_zero.ptr, st.d_r0_mat.ptr,
            d4_params.s9, st.d_atm_energy.ptr);
      }
    }

    // 6. Cholesky factorize overlap S = L * L^T on GPU once per geometry.
    const std::size_t mat_bytes = static_cast<std::size_t>(norb) * norb * sizeof(double);
    if (!check_cuda(cudaMemcpyAsync(st.d_overlap_chol.ptr, st.d_overlap.ptr, mat_bytes,
                                    cudaMemcpyDeviceToDevice, stream),
                    "copy overlap")) {
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
    if (cusolverDnDpotrf(cusolver, CUBLAS_FILL_MODE_LOWER, norb, st.d_overlap_chol.ptr, norb,
                         st.d_potrf_ws.ptr, st.potrf_lwork,
                         st.d_cusolver_info.ptr) != CUSOLVER_STATUS_SUCCESS) {
      error = "periodic CUDA GFN2 overlap Cholesky launch failed";
      return GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED;
    }

    std::int32_t h_err = 0, h_info = 0;
    if (!check_cuda(cudaMemcpyAsync(&h_err, st.d_error_flag.ptr, sizeof(h_err),
                                    cudaMemcpyDeviceToHost, stream),
                    "read prep err") ||
        !check_cuda(cudaMemcpyAsync(&h_info, st.d_cusolver_info.ptr, sizeof(h_info),
                                    cudaMemcpyDeviceToHost, stream),
                    "read potrf info") ||
        !check_cuda(cudaStreamSynchronize(stream), "sync prep")) {
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
    if (h_err == 1) {
      error = "periodic CUDA GFN2 geometry contains coincident atomic images";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    if (h_err != 0) {
      error = "periodic CUDA GFN2 geometry/integral evaluation failed";
      return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    }
    if (h_info != 0) {
      error = "periodic CUDA GFN2 overlap matrix is not positive definite";
      return GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED;
    }

    // Helper to initialize SCC multipoles on device (fresh zero SAD or warm checkpoint).
    auto init_scc_state = [&](bool use_warm) -> bool {
      if (use_warm) {
        return check_cuda(cudaMemcpyAsync(st.d_qsh.ptr, st.warm.d_qsh.ptr, nsh * sizeof(double),
                                          cudaMemcpyDeviceToDevice, stream),
                          "warm qsh") &&
               check_cuda(cudaMemcpyAsync(st.d_qat.ptr, st.warm.d_qat.ptr, nat * sizeof(double),
                                          cudaMemcpyDeviceToDevice, stream),
                          "warm qat") &&
               check_cuda(
                   cudaMemcpyAsync(st.d_dipole.ptr, st.warm.d_dipole.ptr, 3u * nat * sizeof(double),
                                   cudaMemcpyDeviceToDevice, stream),
                   "warm dip") &&
               check_cuda(
                   cudaMemcpyAsync(st.d_quadrupole.ptr, st.warm.d_quadrupole.ptr,
                                   6u * nat * sizeof(double), cudaMemcpyDeviceToDevice, stream),
                   "warm quad");
      }
      return check_cuda(cudaMemsetAsync(st.d_qsh.ptr, 0, nsh * sizeof(double), stream),
                        "zero qsh") &&
             check_cuda(cudaMemsetAsync(st.d_qat.ptr, 0, nat * sizeof(double), stream),
                        "zero qat") &&
             check_cuda(cudaMemsetAsync(st.d_dipole.ptr, 0, 3u * nat * sizeof(double), stream),
                        "zero dip") &&
             check_cuda(cudaMemsetAsync(st.d_quadrupole.ptr, 0, 6u * nat * sizeof(double), stream),
                        "zero quad");
    };

    // Device-resident SCC loop runner.
    auto run_scc_loop = [&](DeviceSccStatus& final_status,
                            std::int32_t& iters_done) -> generativeqc_xtb_status_t {
      const double one = 1.0, zero = 0.0;
      const int max_it = std::max<std::int32_t>(1, batch_req.maximum_iterations);
      iters_done = 0;
      if (!check_cuda(cudaMemsetAsync(st.d_error_flag.ptr, 0, sizeof(std::int32_t), stream),
                      "zero scc error flag")) {
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      for (int iter = 0; iter < max_it; ++iter) {
        iters_done = iter + 1;
        scc_potentials_kernel<<<1, kSccBlockThreads, 0, stream>>>(
            nat, nsh, st.d_atomic_numbers.ptr, st.d_es2_matrix.ptr, st.d_es3_gamma3.ptr,
            st.d_amat_sd.ptr, st.d_amat_dd.ptr, st.d_amat_sq.ptr, st.d_aes2_dk.ptr,
            st.d_aes2_qk.ptr, st.d_d4_cn.ptr, st.d_d4_pair_damping.ptr, d4_params, d4_device_tables,
            st.d_d4_w.ptr, st.d_d4_w_cn.ptr, st.d_d4_w_q.ptr, st.d_qsh.ptr, st.d_qat.ptr,
            st.d_dipole.ptr, st.d_quadrupole.ptr, st.d_vsh.ptr, st.d_vat.ptr, st.d_vd.ptr,
            st.d_vQ.ptr, st.d_error_flag.ptr);

        build_mulliken_hamiltonian_kernel<<<mat_blocks, 256, 0, stream>>>(
            norb, st.d_orb_to_shell.ptr, st.d_orb_to_atom.ptr, st.d_core_h.ptr, st.d_overlap.ptr,
            st.d_dipole_int.ptr, st.d_quad_int.ptr, st.d_vsh.ptr, st.d_vat.ptr, st.d_vd.ptr,
            st.d_vQ.ptr, st.d_hamiltonian.ptr);

        if (cudaMemcpyAsync(st.d_h_work.ptr, st.d_hamiltonian.ptr, mat_bytes,
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
            cublasDtrsm(cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N,
                        CUBLAS_DIAG_NON_UNIT, norb, norb, &one, st.d_overlap_chol.ptr, norb,
                        st.d_h_work.ptr, norb) != CUBLAS_STATUS_SUCCESS ||
            cublasDtrsm(cublas, CUBLAS_SIDE_RIGHT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                        CUBLAS_DIAG_NON_UNIT, norb, norb, &one, st.d_overlap_chol.ptr, norb,
                        st.d_h_work.ptr, norb) != CUBLAS_STATUS_SUCCESS) {
          error = "periodic CUDA GFN2 Hamiltonian transformation failed";
          return GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED;
        }
        symmetrize_pair_matrices_kernel<<<mat_blocks, 256, 0, stream>>>(norb, st.d_h_work.ptr,
                                                                        nullptr);
        if (cusolverDnXsyevd(cusolver, cusolver_params, CUSOLVER_EIG_MODE_VECTOR,
                             CUBLAS_FILL_MODE_LOWER, static_cast<std::int64_t>(norb), CUDA_R_64F,
                             st.d_h_work.ptr, static_cast<std::int64_t>(norb), CUDA_R_64F,
                             st.d_evals.ptr, CUDA_R_64F, st.d_syevd_ws.ptr, st.syevd_dbytes,
                             st.h_syevd_ws.data(), st.syevd_hbytes,
                             st.d_cusolver_info.ptr) != CUSOLVER_STATUS_SUCCESS ||
            cublasDtrsm(cublas, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_T,
                        CUBLAS_DIAG_NON_UNIT, norb, norb, &one, st.d_overlap_chol.ptr, norb,
                        st.d_h_work.ptr, norb) != CUBLAS_STATUS_SUCCESS) {
          error = "periodic CUDA GFN2 generalized eigensolver failed";
          return GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED;
        }

        fermi_occupations_kernel<<<1, 1, 0, stream>>>(norb, st.d_evals.ptr, st.n_alpha, st.n_beta,
                                                      batch_req.electronic_temperature,
                                                      st.d_occ_tot.ptr, st.d_ent_energy.ptr);
        scale_mo_columns_kernel<<<mat_blocks, 256, 0, stream>>>(
            norb, st.d_h_work.ptr, st.d_evals.ptr, st.d_occ_tot.ptr, st.d_c_f.ptr, st.d_c_fe.ptr);
        if (cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, norb, norb, norb, &one, st.d_c_f.ptr,
                        norb, st.d_h_work.ptr, norb, &zero, st.d_density.ptr,
                        norb) != CUBLAS_STATUS_SUCCESS ||
            cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, norb, norb, norb, &one, st.d_c_fe.ptr,
                        norb, st.d_h_work.ptr, norb, &zero, st.d_ewd.ptr,
                        norb) != CUBLAS_STATUS_SUCCESS) {
          error = "periodic CUDA GFN2 density GEMM failed";
          return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        }

        mulliken_populations_kernel<<<(nat + 63) / 64, 64, 0, stream>>>(
            nat, nsh, norb, st.d_atom_shell_offsets.ptr, st.d_shell_orb_offsets.ptr,
            st.d_ref_shell_occ.ptr, st.d_density.ptr, st.d_overlap.ptr, st.d_dipole_int.ptr,
            st.d_quad_int.ptr, st.d_raw_qsh.ptr, st.d_raw_qat.ptr, st.d_raw_dipole.ptr,
            st.d_raw_quadrupole.ptr);

        scc_energy_and_mix_kernel<<<1, kSccBlockThreads, 0, stream>>>(
            nat, nsh, norb, iter, batch_req.mixer_history, batch_req.mixer_damping,
            batch_req.energy_tolerance, batch_req.charge_tolerance, st.d_atomic_numbers.ptr,
            st.d_atom_shell_offsets.ptr, st.d_core_h.ptr, st.d_density.ptr, st.d_es2_matrix.ptr,
            st.d_es3_gamma3.ptr, st.d_amat_sd.ptr, st.d_amat_dd.ptr, st.d_amat_sq.ptr,
            st.d_aes2_dk.ptr, st.d_aes2_qk.ptr, st.d_d4_cn.ptr, st.d_d4_pair_damping.ptr, d4_params,
            d4_device_tables, st.d_d4_w.ptr, st.d_d4_w_cn.ptr, st.d_d4_w_q.ptr, st.d_rep_energy.ptr,
            st.d_atm_energy.ptr, st.d_ent_energy.ptr, st.d_raw_qsh.ptr, st.d_raw_qat.ptr,
            st.d_raw_dipole.ptr, st.d_raw_quadrupole.ptr, st.d_qsh.ptr, st.d_qat.ptr,
            st.d_dipole.ptr, st.d_quadrupole.ptr, st.d_prev_x.ptr, st.d_prev_f.ptr,
            st.d_df_hist.ptr, st.d_u_hist.ptr, st.d_omega_hist.ptr, st.d_broyden_a.ptr,
            st.d_prev_e.ptr, st.d_scc_status.ptr);

        std::int32_t eig_info = 0;
        std::int32_t scc_err = 0;
        StreamDrainGuard iter_drain{stream};
        if (cudaMemcpyAsync(&final_status, st.d_scc_status.ptr, sizeof(final_status),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(&eig_info, st.d_cusolver_info.ptr, sizeof(eig_info),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaMemcpyAsync(&scc_err, st.d_error_flag.ptr, sizeof(scc_err), cudaMemcpyDeviceToHost,
                            stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
          error = "periodic CUDA GFN2 SCC synchronization failed";
          return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        }
        iter_drain.disarm();
        if (scc_err != 0) {
          error = "periodic CUDA GFN2 SCC potential evaluation overflowed";
          return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        }
        if (eig_info != 0) {
          error = "periodic CUDA GFN2 eigensolver returned non-zero info";
          return GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED;
        }
        if (final_status.failed != 0) {
          error = "periodic CUDA GFN2 SCC arithmetic overflowed";
          return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
        }
        if (final_status.converged != 0) {
          return GENERATIVEQC_XTB_STATUS_SUCCESS;
        }
      }
      error = "periodic CUDA GFN2 SCC did not converge within iteration limit";
      return GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED;
    };

    if (!init_scc_state(warm_used)) return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
    DeviceSccStatus scc_status{};
    std::int32_t iters_done = 0;
    auto scc_rc = run_scc_loop(scc_status, iters_done);
    if (warm_used && batch_req.allow_warm_fallback &&
        (scc_rc == GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED ||
         scc_rc == GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED)) {
      out.warm_scc_fallback = true;
      out.scc_disposition = Gfn2SccDisposition::kWarmFallbackToFresh;
      error.clear();
      if (!init_scc_state(false)) return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      scc_rc = run_scc_loop(scc_status, iters_done);
    }

    out.iterations = iters_done;
    out.converged = (scc_rc == GENERATIVEQC_XTB_STATUS_SUCCESS);
    if (scc_rc != GENERATIVEQC_XTB_STATUS_SUCCESS) {
      if (sys_req.update_warm_state) st.invalidate_warm_after_failure();
      out.energy = std::numeric_limits<double>::quiet_NaN();
      return scc_rc;
    }

    out.energy = scc_status.total_energy;
    out.diagnostics.available = true;
    out.diagnostics.total_energy = scc_status.total_energy;
    out.diagnostics.core_energy = scc_status.core_energy;
    out.diagnostics.es2_energy = scc_status.es2_energy;
    out.diagnostics.es3_energy = scc_status.es3_energy;
    out.diagnostics.aes2_energy = scc_status.aes2_energy;
    out.diagnostics.spin_energy = 0.0;
    out.diagnostics.d4_two_body_energy = scc_status.d4_two_body_energy;
    out.diagnostics.d4_atm_energy = scc_status.d4_atm_energy;
    out.diagnostics.repulsion_energy = scc_status.repulsion_energy;
    out.diagnostics.entropy_energy = scc_status.entropy_energy;
    out.diagnostics.internal_energy = scc_status.internal_energy;
    out.diagnostics.ewald_alpha_es2 = alpha_es2;
    out.diagnostics.ewald_alpha_aes2 = alpha_aes2;

    // 7. Device-resident analytic forces & Cauchy stress (if requested).
    if (batch_req.compute_forces || batch_req.compute_stress) {
      const bool nf = batch_req.compute_forces;
      const bool ns = batch_req.compute_stress;
      if (!check_cuda(cudaMemsetAsync(st.d_grad.ptr, 0, 3u * nat * sizeof(double), stream),
                      "zero grad") ||
          !check_cuda(cudaMemsetAsync(st.d_virial.ptr, 0, 9u * sizeof(double), stream),
                      "zero virial") ||
          !check_cuda(cudaMemsetAsync(st.d_dE_dcn.ptr, 0, nat * sizeof(double), stream),
                      "zero dE_dcn") ||
          !check_cuda(cudaMemsetAsync(st.d_error_flag.ptr, 0, sizeof(std::int32_t), stream),
                      "zero deriv err")) {
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }

      // Recompute stationary potentials at exact converged multipoles.
      scc_potentials_kernel<<<1, kSccBlockThreads, 0, stream>>>(
          nat, nsh, st.d_atomic_numbers.ptr, st.d_es2_matrix.ptr, st.d_es3_gamma3.ptr,
          st.d_amat_sd.ptr, st.d_amat_dd.ptr, st.d_amat_sq.ptr, st.d_aes2_dk.ptr, st.d_aes2_qk.ptr,
          st.d_d4_cn.ptr, st.d_d4_pair_damping.ptr, d4_params, d4_device_tables, st.d_d4_w.ptr,
          st.d_d4_w_cn.ptr, st.d_d4_w_q.ptr, st.d_qsh.ptr, st.d_qat.ptr, st.d_dipole.ptr,
          st.d_quadrupole.ptr, st.d_vsh.ptr, st.d_vat.ptr, st.d_vd.ptr, st.d_vQ.ptr,
          st.d_error_flag.ptr);

      // 7.1 Repulsion gradient & virial.
      periodic_repulsion_deriv_kernel<<<n_pairs, 256, 0, stream>>>(
          nat, st.d_positions.ptr, st.d_rep_sqrt_alpha.ptr, st.d_rep_eff_charge.ptr,
          st.d_rep_light.ptr, dcell, cn_bounds[0], cn_bounds[1], cn_bounds[2], nf, ns,
          st.d_grad.ptr, st.d_virial.ptr, st.d_error_flag.ptr);

      // 7.2 One-electron H0 + Pulay -W dS + Mulliken D/Q gradient, virial & dE/dCN.
      periodic_one_electron_deriv_kernel<<<nsh * nsh, 64, 0, stream>>>(
          nsh, norb, st.d_shell_to_atom.ptr, st.d_shell_orb_offsets.ptr,
          st.d_shell_prim_offsets.ptr, st.d_ang_mom.ptr, st.d_prim_exp.ptr, st.d_prim_coeff.ptr,
          st.d_positions.ptr, st.d_cn.ptr, st.d_h0_levels.ptr, st.d_h0_cn_scale.ptr,
          st.d_h0_radii.ptr, st.d_h0_poly.ptr, st.d_h0_pair_scale.ptr, st.d_density.ptr,
          st.d_ewd.ptr, st.d_vsh.ptr, st.d_vat.ptr, st.d_vd.ptr, st.d_vQ.ptr,
          st.integrals.integral_cutoff, max_int_cut_sq, dcell, int_bounds[0], int_bounds[1],
          int_bounds[2], nf, ns, st.d_grad.ptr, st.d_virial.ptr, st.d_dE_dcn.ptr,
          st.d_error_flag.ptr);

      // 7.3 ES2 Ewald + smooth WS gradient & virial.
      periodic_es2_deriv_kernel<<<n_pairs, 256, 0, stream>>>(
          nat, st.d_atom_shell_offsets.ptr, st.d_es2_hardness.ptr, st.d_qsh.ptr, st.d_qat.ptr,
          st.d_es2_dtrans.ptr, static_cast<std::int32_t>(es2_dt.size()), st.d_es2_rtrans.ptr,
          static_cast<std::int32_t>(es2_rt.size()), st.d_ws_offsets.ptr, st.d_ws_images.ptr,
          alpha_es2, es2_dir_cut, vol, nf, ns, st.d_grad.ptr, st.d_virial.ptr);

      // 7.4 AES2 multipole Ewald + damping + CN-radius gradient, virial & dE/dCN.
      periodic_aes2_deriv_kernel<<<n_pairs, 128, 0, stream>>>(
          nat, st.d_mrad.ptr, st.d_dmrad_dcn.ptr, st.d_qat.ptr, st.d_dipole.ptr,
          st.d_quadrupole.ptr, st.d_aes2_dtrans.ptr, static_cast<std::int32_t>(aes2_dt.size()),
          st.d_aes2_rtrans.ptr, static_cast<std::int32_t>(aes2_rt.size()), st.d_ws_offsets.ptr,
          st.d_ws_images.ptr, alpha_aes2, aes2_damp_cut_sq, aes2_ew_cut_sq, nf, ns, st.d_grad.ptr,
          st.d_virial.ptr, st.d_dE_dcn.ptr);

      // 7.5 GFN2 CN chain rule from H0 + AES2.
      periodic_cn_chain_deriv_kernel<<<n_pairs, 256, 0, stream>>>(
          nat, st.d_positions.ptr, st.d_cov_radius.ptr, st.d_dE_dcn.ptr, dcell, cn_bounds[0],
          cn_bounds[1], cn_bounds[2], nf, ns, st.d_grad.ptr, st.d_virial.ptr, st.d_error_flag.ptr);

      // 7.6 Periodic D4 2-body + ATM + D4 CN chain rule.
      prepare_d4_scc_c6_kernel<<<1, kSccBlockThreads, 0, stream>>>(
          nat, st.d_atomic_numbers.ptr, st.d_d4_cn.ptr, st.d_qat.ptr, st.d_d4_pair_damping.ptr,
          d4_params, d4_device_tables, st.d_d4_w.ptr, st.d_d4_w_cn.ptr, st.d_d4_w_q.ptr,
          st.d_c6_scc.ptr, st.d_dE_dd4cn.ptr);
      periodic_d4_two_body_deriv_kernel<<<n_pairs, 256, 0, stream>>>(
          nat, st.d_atomic_numbers.ptr, st.d_positions.ptr, st.d_c6_scc.ptr, d4_params,
          d4_device_tables, dcell, d4_bounds[0], d4_bounds[1], d4_bounds[2], nf, ns, st.d_grad.ptr,
          st.d_virial.ptr);
      if (d4_params.s9 > 0.0 && max_atm_nbr > 0) {
        dim3 atm_grid(static_cast<unsigned>(max_atm_nbr), static_cast<unsigned>(nat), 1u);
        periodic_d4_atm_deriv_kernel<<<atm_grid, 128, 0, stream>>>(
            nat, st.d_atm_offsets.ptr, st.d_atm_neighbors.ptr, st.d_c6_zero.ptr, st.d_r0_mat.ptr,
            d4_params.s9, nf, ns, st.d_grad.ptr, st.d_virial.ptr, st.d_dE_dd4cn.ptr);
      }
      periodic_d4_cn_chain_deriv_kernel<<<n_pairs, 256, 0, stream>>>(
          nat, st.d_atomic_numbers.ptr, st.d_positions.ptr, st.d_dE_dd4cn.ptr, d4_device_tables,
          dcell, d4_cn_bounds[0], d4_cn_bounds[1], d4_cn_bounds[2], nf, ns, st.d_grad.ptr,
          st.d_virial.ptr);

      std::vector<double> h_grad(nf ? static_cast<std::size_t>(3 * nat) : 0u, 0.0);
      std::array<double, 9> h_virial{};
      std::int32_t deriv_err = 0;
      if ((nf &&
           !check_cuda(cudaMemcpyAsync(h_grad.data(), st.d_grad.ptr, 3u * nat * sizeof(double),
                                       cudaMemcpyDeviceToHost, stream),
                       "read grad")) ||
          (ns && !check_cuda(cudaMemcpyAsync(h_virial.data(), st.d_virial.ptr, 9u * sizeof(double),
                                             cudaMemcpyDeviceToHost, stream),
                             "read virial")) ||
          !check_cuda(cudaMemcpyAsync(&deriv_err, st.d_error_flag.ptr, sizeof(deriv_err),
                                      cudaMemcpyDeviceToHost, stream),
                      "read deriv err") ||
          !check_cuda(cudaStreamSynchronize(stream), "sync deriv")) {
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      if (deriv_err != 0) {
        error = "periodic CUDA GFN2 analytic derivative kernel failed";
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      if (nf) {
        out.forces.resize(static_cast<std::size_t>(3 * nat));
        for (std::size_t k = 0; k < out.forces.size(); ++k) {
          if (!std::isfinite(h_grad[k])) {
            error = "periodic CUDA GFN2 analytic force contains NaN or infinity";
            return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
          }
          out.forces[k] = -h_grad[k];
        }
      }
      if (ns) {
        const double inv_vol = 1.0 / vol;
        for (int k = 0; k < 9; ++k) {
          out.stress[static_cast<std::size_t>(k)] = h_virial[static_cast<std::size_t>(k)] * inv_vol;
          if (!std::isfinite(out.stress[static_cast<std::size_t>(k)])) {
            error = "periodic CUDA GFN2 analytic stress contains NaN or infinity";
            return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
          }
        }
        out.stress_available = true;
      }
    }

    // Save warm SCC checkpoint on device and read atomic charges if requested,
    // coalescing both transfers behind a single stream synchronization.
    bool need_final_sync = false;
    if (sys_req.update_warm_state) {
      st.warm.valid = false;
      if (!check_cuda(cudaMemcpyAsync(st.warm.d_qsh.ptr, st.d_qsh.ptr, nsh * sizeof(double),
                                      cudaMemcpyDeviceToDevice, stream),
                      "save warm qsh") ||
          !check_cuda(cudaMemcpyAsync(st.warm.d_qat.ptr, st.d_qat.ptr, nat * sizeof(double),
                                      cudaMemcpyDeviceToDevice, stream),
                      "save warm qat") ||
          !check_cuda(cudaMemcpyAsync(st.warm.d_dipole.ptr, st.d_dipole.ptr,
                                      3u * nat * sizeof(double), cudaMemcpyDeviceToDevice, stream),
                      "save warm dipole") ||
          !check_cuda(cudaMemcpyAsync(st.warm.d_quadrupole.ptr, st.d_quadrupole.ptr,
                                      6u * nat * sizeof(double), cudaMemcpyDeviceToDevice, stream),
                      "save warm quadrupole")) {
        st.warm.valid = false;
        st.warm.prior_failed = true;
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      need_final_sync = true;
    }

    if (batch_req.compute_atomic_charges) {
      out.atomic_charges.resize(static_cast<std::size_t>(nat));
      if (!check_cuda(cudaMemcpyAsync(out.atomic_charges.data(), st.d_qat.ptr, nat * sizeof(double),
                                      cudaMemcpyDeviceToHost, stream),
                      "read qat")) {
        if (sys_req.update_warm_state) {
          st.warm.valid = false;
          st.warm.prior_failed = true;
        }
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      need_final_sync = true;
    }

    if (need_final_sync) {
      if (!check_cuda(cudaStreamSynchronize(stream), "sync final outputs")) {
        if (sys_req.update_warm_state) {
          st.warm.valid = false;
          st.warm.prior_failed = true;
        }
        return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
      }
      if (sys_req.update_warm_state) {
        st.warm.lattice = sys_req.lattice;
        st.warm.valid = true;
        st.warm.cleared = false;
        st.warm.prior_failed = false;
        st.warm.invalidated = false;
      }
    }

    execute_drain.disarm();
    error.clear();
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  }
};

Gfn2PeriodicCudaExecutionCache::Gfn2PeriodicCudaExecutionCache(int device_id, void* stream)
    : impl_(std::make_unique<Impl>(device_id, stream)) {}

Gfn2PeriodicCudaExecutionCache::~Gfn2PeriodicCudaExecutionCache() = default;

void Gfn2PeriodicCudaExecutionCache::clear_warm_checkpoints() noexcept {
  if (!impl_) return;
  std::lock_guard<std::mutex> lock(impl_->mutex);
  for (auto& st : impl_->systems) {
    if (st) st->clear_warm();
  }
}

generativeqc_xtb_status_t execute_periodic_gfn2_cuda(Gfn2PeriodicCudaExecutionCache& cache,
                                                     const Gfn2PeriodicBatchRequest& request,
                                                     std::vector<Gfn2PeriodicSystemResult>& results,
                                                     std::string& error) {
  if (request.systems.empty()) {
    error = "periodic CUDA GFN2 batch requires at least one system";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }
  if (request.maximum_iterations <= 0 || request.mixer_history < 1 || request.mixer_history > 64 ||
      !(request.mixer_damping > 0.0) || request.mixer_damping > 1.0 ||
      !std::isfinite(request.mixer_damping) || !(request.charge_tolerance > 0.0) ||
      !std::isfinite(request.charge_tolerance) || !(request.energy_tolerance > 0.0) ||
      !std::isfinite(request.energy_tolerance) || request.electronic_temperature < 0.0 ||
      !std::isfinite(request.electronic_temperature)) {
    error = "periodic CUDA GFN2 compute options are invalid";
    return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
  }

  for (const auto& sys : request.systems) {
    if (sys.atomic_numbers.empty() || sys.positions.size() != 3u * sys.atomic_numbers.size()) {
      error = "periodic CUDA GFN2 system has inconsistent atom and coordinate counts";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    if (!(sys.pbc[0] && sys.pbc[1] && sys.pbc[2])) {
      error = "periodic CUDA GFN2 requires 3-D periodicity (pbc=(True, True, True))";
      return GENERATIVEQC_XTB_STATUS_NOT_IMPLEMENTED;
    }
    if (sys.charge != 0) {
      error =
          "periodic GFN2-xTB currently requires a neutral unit cell (charge == 0); "
          "charged-cell background conventions are not yet admitted";
      return GENERATIVEQC_XTB_STATUS_NOT_IMPLEMENTED;
    }
    if (sys.unpaired_electrons < 0) {
      error = "periodic CUDA GFN2 unpaired_electrons must be nonnegative";
      return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
    }
    if (sys.active) {
      for (double v : sys.positions) {
        if (!std::isfinite(v)) {
          error = "periodic CUDA GFN2 positions contain NaN or infinity";
          return GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
        }
      }
    }
  }

  try {
    std::lock_guard<std::mutex> lock(cache.impl_->mutex);
    auto& impl = *cache.impl_;

    int prev_dev = 0;
    const bool restore_dev =
        (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != impl.device_id);
    struct DeviceGuard {
      int dev;
      bool restore;
      ~DeviceGuard() {
        if (restore) cudaSetDevice(dev);
      }
    } dev_guard{prev_dev, restore_dev};

    auto status = impl.ensure_initialized(error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;
    if (cudaSetDevice(impl.device_id) != cudaSuccess) {
      error = "failed to bind CUDA device for periodic GFN2-xTB";
      return GENERATIVEQC_XTB_STATUS_BACKEND_UNAVAILABLE;
    }

    std::vector<PeriodicCudaKey> requested_keys;
    requested_keys.reserve(request.systems.size());
    for (const auto& sys : request.systems) {
      PeriodicCudaKey k;
      k.atomic_numbers = sys.atomic_numbers;
      k.charge = sys.charge;
      k.unpaired_electrons = sys.unpaired_electrons;
      k.maximum_iterations = request.maximum_iterations;
      k.mixer_history = request.mixer_history;
      k.mixer_damping = request.mixer_damping;
      k.charge_tolerance = request.charge_tolerance;
      k.energy_tolerance = request.energy_tolerance;
      k.electronic_temperature = request.electronic_temperature;
      requested_keys.push_back(std::move(k));
    }

    bool had_prior = false;
    status = impl.ensure_systems(requested_keys, had_prior, error);
    if (status != GENERATIVEQC_XTB_STATUS_SUCCESS) return status;

    results.assign(request.systems.size(), Gfn2PeriodicSystemResult{});
    for (std::size_t idx = 0; idx < request.systems.size(); ++idx) {
      auto& out = results[idx];
      const auto& sys = request.systems[idx];
      if (!sys.active) {
        out.status = GENERATIVEQC_XTB_STATUS_INVALID_ARGUMENT;
        out.workspace_reused = impl.workspace_reused[idx] != 0u;
        out.scc_disposition = Gfn2SccDisposition::kFreshRequested;
        continue;
      }
      std::string sys_err;
      const auto sys_st =
          impl.execute_one(*impl.systems[idx], sys, request, impl.workspace_reused[idx] != 0u,
                           had_prior, out, sys_err);
      out.status = sys_st;
      out.detail = std::move(sys_err);
      if (sys_st != GENERATIVEQC_XTB_STATUS_SUCCESS &&
          sys_st != GENERATIVEQC_XTB_STATUS_SCC_NOT_CONVERGED &&
          sys_st != GENERATIVEQC_XTB_STATUS_EIGENSOLVER_FAILED) {
        out.converged = false;
        out.energy = std::numeric_limits<double>::quiet_NaN();
      }
    }

    error.clear();
    return GENERATIVEQC_XTB_STATUS_SUCCESS;
  } catch (const std::bad_alloc&) {
    error = "failed to allocate periodic CUDA GFN2 host staging";
    return GENERATIVEQC_XTB_STATUS_ALLOCATION_FAILED;
  } catch (const std::exception& exc) {
    error = exc.what();
    return GENERATIVEQC_XTB_STATUS_INTERNAL_ERROR;
  }
}

}  // namespace generativeqc::xtb::detail
