#include <cuComplex.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "core/periodic_cell.hpp"
#include "dft/cuda_xc_point_program.hpp"
#include "dft/hse06_point.hpp"
#include "dft/periodic_rks_cuda.hpp"
#include "dft/xc_point.hpp"
#include "generated_r2scan_device.cuh"
#include "integrals/periodic_gaussian.hpp"
#include "libxc_semilocal_cuda/generated_libxc_semilocal_cuda_registry.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "scf/reference/mean_field.hpp"
#include "scf/solver/diis.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::dft {
namespace {

constexpr std::size_t kCudaXcTilePoints = 4096u;
constexpr std::size_t kMaxDeviceAoCacheBytes = 256ull * 1024ull * 1024ull;
constexpr int kAoBlockThreads = 128;
constexpr int kXcBlockThreads = 128;

/** Portable host+device cuDoubleComplex constructor (NVIDIA nvcc and CuMetal). */
__host__ __device__ inline cuDoubleComplex make_z64(double re, double im) noexcept {
  cuDoubleComplex z;
  z.x = re;
  z.y = im;
  return z;
}

template <typename T>
struct DeviceBuffer {
  T* ptr{nullptr};
  std::size_t count{0};

  DeviceBuffer() = default;
  ~DeviceBuffer() { reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept : ptr(other.ptr), count(other.count) {
    other.ptr = nullptr;
    other.count = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr = other.ptr;
      count = other.count;
      other.ptr = nullptr;
      other.count = 0;
    }
    return *this;
  }

  void reset() noexcept {
    if (ptr != nullptr) {
      cudaFree(ptr);
      ptr = nullptr;
      count = 0;
    }
  }

  bool allocate(std::size_t n, std::string& error) {
    reset();
    if (n == 0u) return true;
    const cudaError_t st = cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T));
    if (st != cudaSuccess) {
      error =
          std::string("CUDA device allocation failed in periodic PBE: ") + cudaGetErrorString(st);
      ptr = nullptr;
      count = 0;
      return false;
    }
    count = n;
    return true;
  }

  bool upload(const T* host, std::size_t n, std::string& error) {
    if (!allocate(n, error)) return false;
    if (n == 0u) return true;
    const cudaError_t st = cudaMemcpy(ptr, host, n * sizeof(T), cudaMemcpyHostToDevice);
    if (st != cudaSuccess) {
      error = std::string("CUDA H2D copy failed in periodic PBE: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }

  bool download(T* host, std::size_t n, std::string& error) const {
    if (n == 0u) return true;
    const cudaError_t st = cudaMemcpy(host, ptr, n * sizeof(T), cudaMemcpyDeviceToHost);
    if (st != cudaSuccess) {
      error = std::string("CUDA D2H copy failed in periodic PBE: ") + cudaGetErrorString(st);
      return false;
    }
    return true;
  }
};

struct CublasGuard {
  cublasHandle_t handle{nullptr};
  bool create(std::string& error) {
    const cublasStatus_t st = cublasCreate(&handle);
    if (st != CUBLAS_STATUS_SUCCESS) {
      error = "cublasCreate failed in periodic PBE CUDA";
      handle = nullptr;
      return false;
    }
    return true;
  }
  ~CublasGuard() {
    if (handle != nullptr) cublasDestroy(handle);
  }
};

struct CusolverGuard {
  cusolverDnHandle_t handle{nullptr};
  cusolverDnParams_t params{nullptr};
  bool create(std::string& error) {
    const cusolverStatus_t st = cusolverDnCreate(&handle);
    if (st != CUSOLVER_STATUS_SUCCESS) {
      error = "cusolverDnCreate failed in periodic PBE CUDA";
      handle = nullptr;
      return false;
    }
    if (cusolverDnCreateParams(&params) != CUSOLVER_STATUS_SUCCESS) {
      cusolverDnDestroy(handle);
      handle = nullptr;
      params = nullptr;
      error = "cusolverDnCreateParams failed in periodic PBE CUDA";
      return false;
    }
    return true;
  }
  ~CusolverGuard() {
    if (params != nullptr) cusolverDnDestroyParams(params);
    if (handle != nullptr) cusolverDnDestroy(handle);
  }
};

struct DeviceCellData {
  /** Direct lattice rows A[3x3] (row-major). */
  double lattice[9];
  /** Reciprocal transform A^{-1}[3x3] (row-major) such that frac = cart * inv_lattice. */
  double inv_lattice[9];
  double half_diag;
};

struct DeviceShellDesc {
  std::uint32_t atom_index;
  std::uint32_t ao_begin;
  std::uint32_t ao_count;
  std::uint32_t l;
  std::uint32_t ncart;
  std::uint32_t prim_begin;
  std::uint32_t prim_count;
  std::uint32_t cart_exp_begin;
  std::uint32_t cart_to_ao_begin;
  double cutoff_radius_sq;
  double tr_break_sq;
  double center[3];
};

struct DeviceBeckeImage {
  std::uint32_t atom;
  std::uint32_t pad;
  double x;
  double y;
  double z;
};

struct DevicePrim {
  double exponent;
  double coefficient;
};

struct DeviceCartExp {
  std::uint8_t lx;
  std::uint8_t ly;
  std::uint8_t lz;
  std::uint8_t pad;
};

struct DeviceTrans {
  double x;
  double y;
  double z;
  double norm_sq;
  std::int32_t sx;
  std::int32_t sy;
  std::int32_t sz;
  std::int32_t pad;
};

constexpr double kTwoPiDev = 6.283185307179586476925286766559;

__device__ inline double bloch_phase_theta_dev(double kx, double ky, double kz, double tx,
                                               double ty, double tz) {
  const double krx = kx - round(kx);
  const double kry = ky - round(ky);
  const double krz = kz - round(kz);
  const double hix = krx * tx;
  const double lox = fma(krx, tx, -hix);
  const double hiy = kry * ty;
  const double loy = fma(kry, ty, -hiy);
  const double hiz = krz * tz;
  const double loz = fma(krz, tz, -hiz);
  double cycles = (hix - round(hix)) + (lox - round(lox)) + (hiy - round(hiy)) +
                  (loy - round(loy)) + (hiz - round(hiz)) + (loz - round(loz));
  cycles -= round(cycles);
  return kTwoPiDev * cycles;
}

__device__ inline void min_image_disp_shift_dev(const DeviceCellData& cell, double rx, double ry,
                                                double rz, double cx, double cy, double cz,
                                                double& dx, double& dy, double& dz,
                                                std::int32_t& n0x, std::int32_t& n0y,
                                                std::int32_t& n0z) {
  const double vx = rx - cx;
  const double vy = ry - cy;
  const double vz = rz - cz;
  double fx = vx * cell.inv_lattice[0] + vy * cell.inv_lattice[3] + vz * cell.inv_lattice[6];
  double fy = vx * cell.inv_lattice[1] + vy * cell.inv_lattice[4] + vz * cell.inv_lattice[7];
  double fz = vx * cell.inv_lattice[2] + vy * cell.inv_lattice[5] + vz * cell.inv_lattice[8];
  const double rx0 = ::round(fx);
  const double ry0 = ::round(fy);
  const double rz0 = ::round(fz);
  n0x = static_cast<std::int32_t>(rx0);
  n0y = static_cast<std::int32_t>(ry0);
  n0z = static_cast<std::int32_t>(rz0);
  fx -= rx0;
  fy -= ry0;
  fz -= rz0;
  dx = fx * cell.lattice[0] + fy * cell.lattice[3] + fz * cell.lattice[6];
  dy = fx * cell.lattice[1] + fy * cell.lattice[4] + fz * cell.lattice[7];
  dz = fx * cell.lattice[2] + fy * cell.lattice[5] + fz * cell.lattice[8];
}

__device__ inline void min_image_disp_dev(const DeviceCellData& cell, double rx, double ry,
                                          double rz, double cx, double cy, double cz, double& dx,
                                          double& dy, double& dz) {
  const double vx = rx - cx;
  const double vy = ry - cy;
  const double vz = rz - cz;
  double fx = vx * cell.inv_lattice[0] + vy * cell.inv_lattice[3] + vz * cell.inv_lattice[6];
  double fy = vx * cell.inv_lattice[1] + vy * cell.inv_lattice[4] + vz * cell.inv_lattice[7];
  double fz = vx * cell.inv_lattice[2] + vy * cell.inv_lattice[5] + vz * cell.inv_lattice[8];
  fx -= ::nearbyint(fx);
  fy -= ::nearbyint(fy);
  fz -= ::nearbyint(fz);
  dx = fx * cell.lattice[0] + fy * cell.lattice[3] + fz * cell.lattice[6];
  dy = fx * cell.lattice[1] + fy * cell.lattice[4] + fz * cell.lattice[7];
  dz = fx * cell.lattice[2] + fy * cell.lattice[5] + fz * cell.lattice[8];
}

/** Evaluate periodic Bloch-sum AO values and gradients on [npt x nbf] (row-major). */
__global__ void periodic_ao_grid_kernel(DeviceCellData cell, const DeviceShellDesc* shells,
                                        std::uint32_t nshells, const DevicePrim* prims,
                                        const DeviceCartExp* cart_exps, const double* cart_to_ao,
                                        const DeviceTrans* trans, std::uint32_t ntrans,
                                        const double* pts, std::size_t npt, std::size_t nbf,
                                        double* val, double* gx, double* gy, double* gz) {
  const std::size_t ip = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ip >= npt) return;

  const double rx = pts[3u * ip];
  const double ry = pts[3u * ip + 1u];
  const double rz = pts[3u * ip + 2u];

  double* v_row = val + ip * nbf;
  double* x_row = gx + ip * nbf;
  double* y_row = gy + ip * nbf;
  double* z_row = gz + ip * nbf;

  // Max Cartesian components for l <= 4 (g shells) is 15.
  constexpr std::uint32_t kMaxCart = 15u;
  double c_val[kMaxCart];
  double c_gx[kMaxCart];
  double c_gy[kMaxCart];
  double c_gz[kMaxCart];

  for (std::uint32_t s = 0; s < nshells; ++s) {
    const DeviceShellDesc sh = shells[s];
    const std::uint32_t ncart = sh.ncart;
    for (std::uint32_t c = 0; c < ncart; ++c) {
      c_val[c] = 0.0;
      c_gx[c] = 0.0;
      c_gy[c] = 0.0;
      c_gz[c] = 0.0;
    }

    double base_x, base_y, base_z;
    min_image_disp_dev(cell, rx, ry, rz, sh.center[0], sh.center[1], sh.center[2], base_x, base_y,
                       base_z);

    bool any_hit = false;
    for (std::uint32_t it = 0; it < ntrans; ++it) {
      const DeviceTrans tr = trans[it];
      if (tr.norm_sq > sh.tr_break_sq) break;
      const double dx = base_x - tr.x;
      const double dy = base_y - tr.y;
      const double dz = base_z - tr.z;
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 > sh.cutoff_radius_sq) continue;

      double rad = 0.0;
      double drad = 0.0;
      for (std::uint32_t ipr = 0; ipr < sh.prim_count; ++ipr) {
        const DevicePrim pr = prims[sh.prim_begin + ipr];
        const double e = pr.coefficient * ::exp(-pr.exponent * r2);
        rad += e;
        drad += (-2.0 * pr.exponent) * e;
      }
      if (rad == 0.0 && drad == 0.0) continue;
      any_hit = true;

      double px[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      double py[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      double pz[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      for (std::uint32_t k = 1u; k <= sh.l; ++k) {
        px[k] = px[k - 1u] * dx;
        py[k] = py[k - 1u] * dy;
        pz[k] = pz[k - 1u] * dz;
      }

      for (std::uint32_t c = 0; c < ncart; ++c) {
        const DeviceCartExp lc = cart_exps[sh.cart_exp_begin + c];
        const std::uint32_t lx = lc.lx;
        const std::uint32_t ly = lc.ly;
        const std::uint32_t lz = lc.lz;
        const double poly = px[lx] * py[ly] * pz[lz];
        c_val[c] += poly * rad;

        const double dpx =
            (lx > 0u) ? static_cast<double>(lx) * px[lx - 1u] * py[ly] * pz[lz] : 0.0;
        const double dpy =
            (ly > 0u) ? static_cast<double>(ly) * px[lx] * py[ly - 1u] * pz[lz] : 0.0;
        const double dpz =
            (lz > 0u) ? static_cast<double>(lz) * px[lx] * py[ly] * pz[lz - 1u] : 0.0;

        c_gx[c] += dpx * rad + poly * dx * drad;
        c_gy[c] += dpy * rad + poly * dy * drad;
        c_gz[c] += dpz * rad + poly * dz * drad;
      }
    }

    const double* c2a = cart_to_ao + sh.cart_to_ao_begin;
    for (std::uint32_t a = 0; a < sh.ao_count; ++a) {
      double vv = 0.0, vx = 0.0, vy = 0.0, vz = 0.0;
      if (any_hit) {
        const double* wrow = c2a + a * ncart;
        for (std::uint32_t c = 0; c < ncart; ++c) {
          const double w = wrow[c];
          if (w == 0.0) continue;
          vv += w * c_val[c];
          vx += w * c_gx[c];
          vy += w * c_gy[c];
          vz += w * c_gz[c];
        }
      }
      v_row[sh.ao_begin + a] = vv;
      x_row[sh.ao_begin + a] = vx;
      y_row[sh.ao_begin + a] = vy;
      z_row[sh.ao_begin + a] = vz;
    }
  }
}

/** Shared device XC point evaluation for periodic PBE (0), r2SCAN (1), and PBE0 (2).
 * Outputs: energy density f_xc, v_rho = df/drho_a, v_g = df/d(grad rho_a),
 * and v_tau_half = 0.5 * df/dtau_a (0 for GGA). */
__device__ inline bool eval_periodic_xc_point_dev(int xc_func, double sr_omega, double rho,
                                                  double grx, double gry, double grz,
                                                  double tau_tot, double& energy, double& v_rho,
                                                  double& v_gx, double& v_gy, double& v_gz,
                                                  double& v_tau_half) {
  if (xc_func == 3) {
    const double rho_spin[2]{0.5 * rho, 0.5 * rho};
    const double grad_spin[2][3]{{0.5 * grx, 0.5 * gry, 0.5 * grz},
                                 {0.5 * grx, 0.5 * gry, 0.5 * grz}};
    const auto val = point::evaluate_hse06(rho_spin, grad_spin, sr_omega, 0.25);
    if (!val.valid) return false;
    energy = val.energy;
    v_rho = val.rho[0];
    v_gx = val.gradient[0][0];
    v_gy = val.gradient[0][1];
    v_gz = val.gradient[0][2];
    v_tau_half = 0.0;
    return true;
  }
  if (xc_func != 1) {
    const double rho_spin[2]{0.5 * rho, 0.5 * rho};
    const double grad_spin[2][3]{{0.5 * grx, 0.5 * gry, 0.5 * grz},
                                 {0.5 * grx, 0.5 * gry, 0.5 * grz}};
    const double x_scale = (xc_func == 2) ? 0.75 : 1.0;
    const auto val = point::evaluate(true, rho_spin, grad_spin, x_scale, 1.0);
    if (!val.valid) return false;
    energy = val.energy;
    v_rho = val.rho[0];
    v_gx = val.gradient[0][0];
    v_gy = val.gradient[0][1];
    v_gz = val.gradient[0][2];
    v_tau_half = 0.0;
    return true;
  }
  if (tau_tot < 0.0 && tau_tot > -1.0e-12) tau_tot = 0.0;
  if (tau_tot < 0.0 || !::isfinite(tau_tot)) return false;
  const double rho_s = 0.5 * rho;
  const double gx_s = 0.5 * grx;
  const double gy_s = 0.5 * gry;
  const double gz_s = 0.5 * grz;
  const double tau_s = 0.5 * tau_tot;
#ifdef GENERATIVEQC_R2SCAN_VARIATIONAL_VALUE
  const double pt[10]{rho_s, rho_s, gx_s, gy_s, gz_s, gx_s, gy_s, gz_s, tau_s, tau_s};
  const auto val = generated::r2scan_stationary_value(pt);
  energy = val.energy;
  v_rho = 0.5 * (val.potential[0] + val.potential[1]);
  v_gx = 0.5 * (val.potential[2] + val.potential[5]);
  v_gy = 0.5 * (val.potential[3] + val.potential[6]);
  v_gz = 0.5 * (val.potential[4] + val.potential[7]);
  v_tau_half = 0.25 * (val.potential[8] + val.potential[9]);
#else
  if (rho <= 1.0e-56) {
    energy = 0.0;
    v_rho = 0.0;
    v_gx = 0.0;
    v_gy = 0.0;
    v_gz = 0.0;
    v_tau_half = 0.0;
    return true;
  }
  const double sig_s = gx_s * gx_s + gy_s * gy_s + gz_s * gz_s;
  const auto raw =
      generated::r2scan_device_equal_spin(rho_s, rho_s, sig_s, sig_s, sig_s, tau_s, tau_s);
  energy = raw.energy_density;
  v_rho = raw.feature_derivative[0];
  const double vg_scale = 2.0 * raw.feature_derivative[2] + raw.feature_derivative[3];
  v_gx = vg_scale * gx_s;
  v_gy = vg_scale * gy_s;
  v_gz = vg_scale * gz_s;
  v_tau_half = 0.5 * raw.feature_derivative[5];
#endif
  return ::isfinite(energy) && ::isfinite(v_rho) && ::isfinite(v_gx) && ::isfinite(v_gy) &&
         ::isfinite(v_gz) && ::isfinite(v_tau_half);
}

/** Shared spin-polarized device XC point evaluation for periodic PBE (0), r2SCAN (1),
 * and PBE0 (2). Outputs energy density f_xc, spin potentials v_rho = df/drho_s,
 * v_g = df/d(grad rho_s), and v_tau_half = 0.5 * df/dtau_s (0 for GGA). */
__device__ inline bool eval_periodic_xc_point_spin_dev(
    int xc_func, double sr_omega, double rho_a, double rho_b, double gax, double gay, double gaz,
    double gbx, double gby, double gbz, double tau_a, double tau_b, double& energy, double& vr_a,
    double& vgx_a, double& vgy_a, double& vgz_a, double& vt_a, double& vr_b, double& vgx_b,
    double& vgy_b, double& vgz_b, double& vt_b) {
  if (xc_func == 3) {
    const double rho_spin[2]{rho_a, rho_b};
    const double grad_spin[2][3]{{gax, gay, gaz}, {gbx, gby, gbz}};
    const auto val = point::evaluate_hse06(rho_spin, grad_spin, sr_omega, 0.25);
    if (!val.valid) return false;
    energy = val.energy;
    vr_a = val.rho[0];
    vgx_a = val.gradient[0][0];
    vgy_a = val.gradient[0][1];
    vgz_a = val.gradient[0][2];
    vt_a = 0.0;
    vr_b = val.rho[1];
    vgx_b = val.gradient[1][0];
    vgy_b = val.gradient[1][1];
    vgz_b = val.gradient[1][2];
    vt_b = 0.0;
    return true;
  }
  if (xc_func != 1) {
    const double rho_spin[2]{rho_a, rho_b};
    const double grad_spin[2][3]{{gax, gay, gaz}, {gbx, gby, gbz}};
    const double x_scale = (xc_func == 2) ? 0.75 : 1.0;
    const auto val = point::evaluate(true, rho_spin, grad_spin, x_scale, 1.0);
    if (!val.valid) return false;
    energy = val.energy;
    vr_a = val.rho[0];
    vgx_a = val.gradient[0][0];
    vgy_a = val.gradient[0][1];
    vgz_a = val.gradient[0][2];
    vt_a = 0.0;
    vr_b = val.rho[1];
    vgx_b = val.gradient[1][0];
    vgy_b = val.gradient[1][1];
    vgz_b = val.gradient[1][2];
    vt_b = 0.0;
    return true;
  }
  if (tau_a < 0.0 && tau_a > -1.0e-12) tau_a = 0.0;
  if (tau_b < 0.0 && tau_b > -1.0e-12) tau_b = 0.0;
  if (tau_a < 0.0 || !::isfinite(tau_a) || tau_b < 0.0 || !::isfinite(tau_b)) return false;
  if (rho_a + rho_b <= 1.0e-56) {
    energy = 0.0;
    vr_a = vgx_a = vgy_a = vgz_a = vt_a = 0.0;
    vr_b = vgx_b = vgy_b = vgz_b = vt_b = 0.0;
    return true;
  }
  // Use generated::r2scan_device directly so spin-polarized periodic CUDA matches
  // CPU evaluate_r2scan_point (generated::r2scan_polarized) identically on both
  // populated and empty-spin channels.
  const double sig_aa = gax * gax + gay * gay + gaz * gaz;
  const double sig_ab = gax * gbx + gay * gby + gaz * gbz;
  const double sig_bb = gbx * gbx + gby * gby + gbz * gbz;
  const auto raw = generated::r2scan_device(rho_a, rho_b, sig_aa, sig_ab, sig_bb, tau_a, tau_b);
  energy = raw.energy_density;
  vr_a = raw.feature_derivative[0];
  vr_b = raw.feature_derivative[1];
  const double vs_aa = raw.feature_derivative[2];
  const double vs_ab = raw.feature_derivative[3];
  const double vs_bb = raw.feature_derivative[4];
  vgx_a = 2.0 * vs_aa * gax + vs_ab * gbx;
  vgy_a = 2.0 * vs_aa * gay + vs_ab * gby;
  vgz_a = 2.0 * vs_aa * gaz + vs_ab * gbz;
  vgx_b = 2.0 * vs_bb * gbx + vs_ab * gax;
  vgy_b = 2.0 * vs_bb * gby + vs_ab * gay;
  vgz_b = 2.0 * vs_bb * gbz + vs_ab * gaz;
  vt_a = 0.5 * raw.feature_derivative[5];
  vt_b = 0.5 * raw.feature_derivative[6];
  return ::isfinite(energy) && ::isfinite(vr_a) && ::isfinite(vgx_a) && ::isfinite(vgy_a) &&
         ::isfinite(vgz_a) && ::isfinite(vt_a) && ::isfinite(vr_b) && ::isfinite(vgx_b) &&
         ::isfinite(vgy_b) && ::isfinite(vgz_b) && ::isfinite(vt_b);
}

/** Evaluate PBE or r2SCAN XC via shared compiler-owned device evaluators and form
 * half-symmetric weight matrix A[g, mu] (plus in-place scaled gradients 0.5*v_t*G
 * for meta-GGA tau) so V_xc = (Phi^T A + 0.5*G^T (v_t*G)) + transpose. */
__global__ void periodic_pbe_xc_point_kernel(const double* phi, const double* gx, const double* gy,
                                             const double* gz, const double* x_dphi, double* y_dgx,
                                             double* y_dgy, double* y_dgz, const double* weights,
                                             std::size_t count, std::size_t nbf, int xc_func,
                                             double* a_mat, double* block_exc, double* block_nelec,
                                             int* error_flag) {
  const bool is_r2scan = (xc_func == 1);
  __shared__ double sh_exc[kXcBlockThreads];
  __shared__ double sh_nel[kXcBlockThreads];

  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double local_exc = 0.0;
  double local_nel = 0.0;

  if (g < count) {
    const double wg = weights[g];
    const double* pg = phi + g * nbf;
    const double* gxg = gx + g * nbf;
    const double* gyg = gy + g * nbf;
    const double* gzg = gz + g * nbf;
    const double* xg = x_dphi + g * nbf;
    double* ag = a_mat + g * nbf;
    double* yxg = is_r2scan ? (y_dgx + g * nbf) : nullptr;
    double* yyg = is_r2scan ? (y_dgy + g * nbf) : nullptr;
    double* yzg = is_r2scan ? (y_dgz + g * nbf) : nullptr;

    double rho = 0.0;
    double grx = 0.0, gry = 0.0, grz = 0.0;
    double tau_tot = 0.0;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      const double xm = xg[mu];
      rho += xm * pg[mu];
      grx += xm * gxg[mu];
      gry += xm * gyg[mu];
      grz += xm * gzg[mu];
      if (is_r2scan) {
        tau_tot += yxg[mu] * gxg[mu] + yyg[mu] * gyg[mu] + yzg[mu] * gzg[mu];
      }
    }
    grx *= 2.0;
    gry *= 2.0;
    grz *= 2.0;
    tau_tot *= 0.5;

    if (rho < 0.0 && rho > -1.0e-12) {
      rho = 0.0;
      grx = gry = grz = 0.0;
      tau_tot = 0.0;
    }
    if (rho < 0.0 || !::isfinite(rho)) {
      atomicCAS(error_flag, 0, 1);
      for (std::size_t mu = 0; mu < nbf; ++mu) {
        ag[mu] = 0.0;
        if (is_r2scan) {
          yxg[mu] = 0.0;
          yyg[mu] = 0.0;
          yzg[mu] = 0.0;
        }
      }
    } else {
      local_nel = wg * rho;
      if (rho == 0.0) {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          ag[mu] = 0.0;
          if (is_r2scan) {
            yxg[mu] = 0.0;
            yyg[mu] = 0.0;
            yzg[mu] = 0.0;
          }
        }
      } else {
        double exc_pt = 0.0, v_r_raw = 0.0, v_gx_raw = 0.0, v_gy_raw = 0.0, v_gz_raw = 0.0,
               v_t_raw = 0.0;
        if (!eval_periodic_xc_point_dev(xc_func, 0.0, rho, grx, gry, grz, tau_tot, exc_pt, v_r_raw,
                                        v_gx_raw, v_gy_raw, v_gz_raw, v_t_raw)) {
          atomicCAS(error_flag, 0, 2);
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            ag[mu] = 0.0;
            if (is_r2scan) {
              yxg[mu] = 0.0;
              yyg[mu] = 0.0;
              yzg[mu] = 0.0;
            }
          }
        } else {
          local_exc = wg * exc_pt;
          const double half_vr = 0.5 * wg * v_r_raw;
          const double vgx = wg * v_gx_raw;
          const double vgy = wg * v_gy_raw;
          const double vgz = wg * v_gz_raw;
          const double half_vt = 0.5 * wg * v_t_raw;
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            ag[mu] = half_vr * pg[mu] + vgx * gxg[mu] + vgy * gyg[mu] + vgz * gzg[mu];
            if (is_r2scan) {
              yxg[mu] = half_vt * gxg[mu];
              yyg[mu] = half_vt * gyg[mu];
              yzg[mu] = half_vt * gzg[mu];
            }
          }
        }
      }
    }
  }

  sh_exc[threadIdx.x] = local_exc;
  sh_nel[threadIdx.x] = local_nel;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      sh_exc[threadIdx.x] += sh_exc[threadIdx.x + stride];
      sh_nel[threadIdx.x] += sh_nel[threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    block_exc[blockIdx.x] = sh_exc[0];
    block_nelec[blockIdx.x] = sh_nel[0];
  }
}

__global__ void symmetrize_add_transpose_kernel(const double* src, double* dst, std::size_t nbf) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= nbf * nbf) return;
  const std::size_t i = idx / nbf;
  const std::size_t j = idx - i * nbf;
  dst[idx] = src[i * nbf + j] + src[j * nbf + i];
}

__global__ void pack_symmetric_density_kernel(const double* density, double* d_packed,
                                              std::size_t nbf) {
  const std::size_t mu = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (mu >= nbf) return;
  const std::size_t base = mu * (mu + 1u) / 2u;
  for (std::size_t nu = 0; nu < mu; ++nu) {
    d_packed[base + nu] = density[mu * nbf + nu] + density[nu * nbf + mu];
  }
  d_packed[base + mu] = density[mu * nbf + mu];
}

__global__ void unpack_symmetric_matrix_kernel(const double* packed, double* full,
                                               std::size_t nbf) {
  const std::size_t mu = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (mu >= nbf) return;
  const std::size_t base = mu * (mu + 1u) / 2u;
  for (std::size_t nu = 0; nu <= mu; ++nu) {
    const double v = packed[base + nu];
    full[mu * nbf + nu] = v;
    full[nu * nbf + mu] = v;
  }
}

__global__ void sum_three_matrices_kernel(const double* a, const double* b, const double* c,
                                          double* out, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = a[idx] + b[idx] + c[idx];
}

__global__ void scale_occ_columns_kernel(const double* cmat, const double* eps, double* out,
                                         std::size_t nmo, std::size_t nbf, std::size_t nocc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= nocc * nbf) return;
  const std::size_t mu = idx / nocc;
  const std::size_t k = idx - mu * nocc;
  out[mu * nmo + k] = cmat[mu * nmo + k] * eps[k];
}

__device__ inline double becke_step_dev(double mu, unsigned iterations) {
  double x = (mu < -1.0) ? -1.0 : ((mu > 1.0) ? 1.0 : mu);
  for (unsigned it = 0; it < iterations; ++it) {
    x = 0.5 * x * (3.0 - x * x);
  }
  return 0.5 * (1.0 - x);
}

__device__ inline void becke_step_and_deriv_dev(double mu, unsigned iterations, double& s_out,
                                                double& ds_out) {
  if (mu <= -1.0) {
    s_out = 1.0;
    ds_out = 0.0;
    return;
  }
  if (mu >= 1.0) {
    s_out = 0.0;
    ds_out = 0.0;
    return;
  }
  double x = mu;
  double dx = 1.0;
  for (unsigned it = 0; it < iterations; ++it) {
    dx *= 1.5 * (1.0 - x * x);
    x = 0.5 * x * (3.0 - x * x);
  }
  s_out = 0.5 * (1.0 - x);
  ds_out = -0.5 * dx;
}

/** Evaluate PBE or r2SCAN XC potential derivatives
 * (w*v_rho, w*v_gx, w*v_gy, w*v_gz, w*e_xc, w*v_tau_half) per quadrature point
 * on device for force and Cauchy stress contraction. */
__global__ void periodic_pbe_xc_deriv_prep_kernel(
    const double* phi, const double* gx, const double* gy, const double* gz, const double* x_dphi,
    const double* yx, const double* yy, const double* yz, const double* weights, std::size_t count,
    std::size_t nbf, int xc_func, double* xc_derivs, int* error_flag) {
  const bool is_r2scan = (xc_func == 1);
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= count) return;

  const double wg = weights[g];
  const double* pg = phi + g * nbf;
  const double* gxg = gx + g * nbf;
  const double* gyg = gy + g * nbf;
  const double* gzg = gz + g * nbf;
  const double* xg = x_dphi + g * nbf;
  const double* yxg = yx + g * nbf;
  const double* yyg = yy + g * nbf;
  const double* yzg = yz + g * nbf;
  double* dst = xc_derivs + 6u * g;

  double rho = 0.0;
  double grx = 0.0, gry = 0.0, grz = 0.0;
  double tau_tot = 0.0;
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    const double xm = xg[mu];
    rho += xm * pg[mu];
    grx += xm * gxg[mu];
    gry += xm * gyg[mu];
    grz += xm * gzg[mu];
    if (is_r2scan) {
      tau_tot += yxg[mu] * gxg[mu] + yyg[mu] * gyg[mu] + yzg[mu] * gzg[mu];
    }
  }
  grx *= 2.0;
  gry *= 2.0;
  grz *= 2.0;
  tau_tot *= 0.5;

  if (rho < 0.0 && rho > -1.0e-12) {
    rho = 0.0;
    grx = gry = grz = 0.0;
    tau_tot = 0.0;
  }
  if (rho < 0.0 || !::isfinite(rho)) {
    atomicCAS(error_flag, 0, 1);
    for (int k = 0; k < 6; ++k) dst[k] = 0.0;
    return;
  }
  if (rho == 0.0) {
    for (int k = 0; k < 6; ++k) dst[k] = 0.0;
    return;
  }

  double exc_pt = 0.0, v_r_raw = 0.0, v_gx_raw = 0.0, v_gy_raw = 0.0, v_gz_raw = 0.0, v_t_raw = 0.0;
  if (!eval_periodic_xc_point_dev(xc_func, 0.0, rho, grx, gry, grz, tau_tot, exc_pt, v_r_raw,
                                  v_gx_raw, v_gy_raw, v_gz_raw, v_t_raw)) {
    atomicCAS(error_flag, 0, 2);
    for (int k = 0; k < 6; ++k) dst[k] = 0.0;
    return;
  }
  dst[0] = wg * v_r_raw;
  dst[1] = wg * v_gx_raw;
  dst[2] = wg * v_gy_raw;
  dst[3] = wg * v_gz_raw;
  dst[4] = wg * exc_pt;
  dst[5] = wg * v_t_raw;
}

__device__ __forceinline__ double warp_reduce_sum_dev(double val) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xffffffffU, val, offset);
  }
  return val;
}

// Reduce a warp's owner-atom force contribution into 3 global atomics when all
// active lanes share the same owner (the common case on atom-ordered grids), or
// fall back to per-lane atomics across atom-boundary warps.
__device__ __forceinline__ void warp_add_owner_grad_dev(double* d_grad, std::uint32_t owner,
                                                        bool active, unsigned active_mask,
                                                        double gx, double gy, double gz) {
  if (active_mask == 0U) return;
  const int lane = threadIdx.x & 31;
  const int first_lane = __ffs(static_cast<int>(active_mask)) - 1;
  const std::uint32_t leader_owner = __shfl_sync(0xffffffffU, owner, first_lane);
  if (__all_sync(0xffffffffU, !active || owner == leader_owner)) {
    gx = warp_reduce_sum_dev(gx);
    gy = warp_reduce_sum_dev(gy);
    gz = warp_reduce_sum_dev(gz);
    if (lane == 0 && (gx != 0.0 || gy != 0.0 || gz != 0.0)) {
      atomicAdd(d_grad + 3u * leader_owner, gx);
      atomicAdd(d_grad + 3u * leader_owner + 1u, gy);
      atomicAdd(d_grad + 3u * leader_owner + 2u, gz);
    }
  } else if (active && (gx != 0.0 || gy != 0.0 || gz != 0.0)) {
    atomicAdd(d_grad + 3u * owner, gx);
    atomicAdd(d_grad + 3u * owner + 1u, gy);
    atomicAdd(d_grad + 3u * owner + 2u, gz);
  }
}

// Block-uniform reduction of the 9-component stress tensor (128x fewer global atomics).
__device__ __forceinline__ void block_add_stress_dev(double* d_stress,
                                                     double (&smem)[9 * (kXcBlockThreads / 32)],
                                                     const double local_s[9]) {
  constexpr int kWarps = kXcBlockThreads / 32;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  for (int k = 0; k < 9; ++k) {
    const double s = warp_reduce_sum_dev(local_s[k]);
    if (lane == 0) smem[k * kWarps + warp] = s;
  }
  __syncthreads();
  if (warp == 0 && lane < 9) {
    double sum = 0.0;
    for (int w = 0; w < kWarps; ++w) sum += smem[lane * kWarps + w];
    if (sum != 0.0) atomicAdd(d_stress + lane, sum);
  }
}

/** GPU kernel for periodic PBE/r2SCAN XC AO 1st/2nd-derivative nuclear gradient
 * and homogeneous strain derivative using pre-contracted Cartesian shell weights
 * and warp/block atomic reductions. */
__global__ void periodic_pbe_xc_ao_deriv_kernel(
    DeviceCellData cell, const DeviceShellDesc* shells, std::uint32_t nshells,
    const DevicePrim* prims, const DeviceCartExp* cart_exps, const double* cart_to_ao,
    const DeviceTrans* trans, std::uint32_t ntrans, const double* pts, const std::uint32_t* owners,
    const double* owner_shifted, const double* x_dphi, const double* yx, const double* yy,
    const double* yz, const double* xc_derivs, std::size_t count, std::size_t nbf,
    bool compute_forces, bool compute_stress, double* d_grad, double* d_stress) {
  constexpr int kWarps = kXcBlockThreads / 32;
  __shared__ double smem_stress[9 * kWarps];
  const int lane = threadIdx.x & 31;
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  bool active = (g < count);
  double vr = 0.0, vgx = 0.0, vgy = 0.0, vgz = 0.0, vt = 0.0;
  if (active) {
    const double* xcd = xc_derivs + 6u * g;
    vr = xcd[0];
    vgx = xcd[1];
    vgy = xcd[2];
    vgz = xcd[3];
    vt = xcd[5];
    if (vr == 0.0 && vgx == 0.0 && vgy == 0.0 && vgz == 0.0 && vt == 0.0) active = false;
  }

  std::uint32_t owner = 0u;
  double rx = 0.0, ry = 0.0, rz = 0.0;
  double pt_off[3]{0.0, 0.0, 0.0};
  const double* xg = nullptr;
  const double* yxg = nullptr;
  const double* yyg = nullptr;
  const double* yzg = nullptr;
  if (active) {
    owner = owners[g];
    rx = pts[3u * g];
    ry = pts[3u * g + 1u];
    rz = pts[3u * g + 2u];
    pt_off[0] = rx - owner_shifted[3u * g];
    pt_off[1] = ry - owner_shifted[3u * g + 1u];
    pt_off[2] = rz - owner_shifted[3u * g + 2u];
    xg = x_dphi + g * nbf;
    yxg = yx + g * nbf;
    yyg = yy + g * nbf;
    yzg = yz + g * nbf;
  }

  constexpr std::uint32_t kMaxCart = 15u;
  double c1[kMaxCart];
  double c2x[kMaxCart];
  double c2y[kMaxCart];
  double c2z[kMaxCart];

  double sum_ao[3]{0.0, 0.0, 0.0};
  double local_s[9]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const unsigned active_mask = __ballot_sync(0xffffffffU, active);

  if (active_mask != 0U) {
    for (std::uint32_t s = 0; s < nshells; ++s) {
      const DeviceShellDesc sh = shells[s];
      double sh_g[3]{0.0, 0.0, 0.0};
      if (active) {
        const std::uint32_t ncart = sh.ncart;
        for (std::uint32_t c = 0; c < ncart; ++c) {
          c1[c] = 0.0;
          c2x[c] = 0.0;
          c2y[c] = 0.0;
          c2z[c] = 0.0;
        }
        const double* c2a = cart_to_ao + sh.cart_to_ao_begin;
        for (std::uint32_t a = 0; a < sh.ao_count; ++a) {
          const std::size_t mu = sh.ao_begin + a;
          const double xmu = xg[mu];
          const double w1 = -2.0 * (vr * xmu + vgx * yxg[mu] + vgy * yyg[mu] + vgz * yzg[mu]);
          const double w2x = -2.0 * (xmu * vgx + vt * yxg[mu]);
          const double w2y = -2.0 * (xmu * vgy + vt * yyg[mu]);
          const double w2z = -2.0 * (xmu * vgz + vt * yzg[mu]);
          const double* wrow = c2a + a * ncart;
          for (std::uint32_t c = 0; c < ncart; ++c) {
            const double w = wrow[c];
            if (w == 0.0) continue;
            c1[c] += w * w1;
            c2x[c] += w * w2x;
            c2y[c] += w * w2y;
            c2z[c] += w * w2z;
          }
        }

        double base_x, base_y, base_z;
        min_image_disp_dev(cell, rx, ry, rz, sh.center[0], sh.center[1], sh.center[2], base_x,
                           base_y, base_z);

        for (std::uint32_t it = 0; it < ntrans; ++it) {
          const DeviceTrans tr = trans[it];
          if (tr.norm_sq > sh.tr_break_sq) break;
          const double dx = base_x - tr.x;
          const double dy = base_y - tr.y;
          const double dz = base_z - tr.z;
          const double r2 = dx * dx + dy * dy + dz * dz;
          if (r2 > sh.cutoff_radius_sq) continue;

          double r0 = 0.0, r1 = 0.0, r2d = 0.0;
          for (std::uint32_t ipr = 0; ipr < sh.prim_count; ++ipr) {
            const DevicePrim pr = prims[sh.prim_begin + ipr];
            const double e = pr.coefficient * ::exp(-pr.exponent * r2);
            const double m2a = -2.0 * pr.exponent;
            r0 += e;
            r1 += m2a * e;
            r2d += m2a * m2a * e;
          }
          if (r0 == 0.0 && r1 == 0.0 && r2d == 0.0) continue;

          double px[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          double py[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          double pz[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          for (std::uint32_t k = 1u; k <= sh.l; ++k) {
            px[k] = px[k - 1u] * dx;
            py[k] = py[k - 1u] * dy;
            pz[k] = pz[k - 1u] * dz;
          }

          double img_d[3]{0.0, 0.0, 0.0};
          for (std::uint32_t c = 0; c < ncart; ++c) {
            const DeviceCartExp lc = cart_exps[sh.cart_exp_begin + c];
            const std::uint32_t lx = lc.lx, ly = lc.ly, lz = lc.lz;
            const double p = px[lx] * py[ly] * pz[lz];
            const double p_x =
                (lx > 0u) ? static_cast<double>(lx) * px[lx - 1u] * py[ly] * pz[lz] : 0.0;
            const double p_y =
                (ly > 0u) ? static_cast<double>(ly) * px[lx] * py[ly - 1u] * pz[lz] : 0.0;
            const double p_z =
                (lz > 0u) ? static_cast<double>(lz) * px[lx] * py[ly] * pz[lz - 1u] : 0.0;
            const double p_xx =
                (lx > 1u) ? static_cast<double>(lx * (lx - 1u)) * px[lx - 2u] * py[ly] * pz[lz]
                          : 0.0;
            const double p_yy =
                (ly > 1u) ? static_cast<double>(ly * (ly - 1u)) * px[lx] * py[ly - 2u] * pz[lz]
                          : 0.0;
            const double p_zz =
                (lz > 1u) ? static_cast<double>(lz * (lz - 1u)) * px[lx] * py[ly] * pz[lz - 2u]
                          : 0.0;
            const double p_xy = (lx > 0u && ly > 0u) ? static_cast<double>(lx * ly) * px[lx - 1u] *
                                                           py[ly - 1u] * pz[lz]
                                                     : 0.0;
            const double p_xz = (lx > 0u && lz > 0u) ? static_cast<double>(lx * lz) * px[lx - 1u] *
                                                           py[ly] * pz[lz - 1u]
                                                     : 0.0;
            const double p_yz = (ly > 0u && lz > 0u) ? static_cast<double>(ly * lz) * px[lx] *
                                                           py[ly - 1u] * pz[lz - 1u]
                                                     : 0.0;

            const double v_gx = p_x * r0 + p * dx * r1;
            const double v_gy = p_y * r0 + p * dy * r1;
            const double v_gz = p_z * r0 + p * dz * r1;
            const double v_xx = p_xx * r0 + (2.0 * dx * p_x + p) * r1 + p * dx * dx * r2d;
            const double v_yy = p_yy * r0 + (2.0 * dy * p_y + p) * r1 + p * dy * dy * r2d;
            const double v_zz = p_zz * r0 + (2.0 * dz * p_z + p) * r1 + p * dz * dz * r2d;
            const double v_xy = p_xy * r0 + (dy * p_x + dx * p_y) * r1 + p * dx * dy * r2d;
            const double v_xz = p_xz * r0 + (dz * p_x + dx * p_z) * r1 + p * dx * dz * r2d;
            const double v_yz = p_yz * r0 + (dz * p_y + dy * p_z) * r1 + p * dy * dz * r2d;

            const double w1 = c1[c];
            const double w2x = c2x[c];
            const double w2y = c2y[c];
            const double w2z = c2z[c];
            img_d[0] += w1 * v_gx + w2x * v_xx + w2y * v_xy + w2z * v_xz;
            img_d[1] += w1 * v_gy + w2x * v_xy + w2y * v_yy + w2z * v_yz;
            img_d[2] += w1 * v_gz + w2x * v_xz + w2y * v_yz + w2z * v_zz;
          }

          if (compute_forces) {
            sh_g[0] += img_d[0];
            sh_g[1] += img_d[1];
            sh_g[2] += img_d[2];
          }
          if (compute_stress) {
            const double r_rel[3]{pt_off[0] - dx, pt_off[1] - dy, pt_off[2] - dz};
            for (int a = 0; a < 3; ++a) {
              for (int b = 0; b < 3; ++b) {
                local_s[3 * a + b] += img_d[a] * r_rel[b];
              }
            }
          }
        }
      }

      if (compute_forces) {
        sum_ao[0] += sh_g[0];
        sum_ao[1] += sh_g[1];
        sum_ao[2] += sh_g[2];
        if (__any_sync(0xffffffffU, sh_g[0] != 0.0 || sh_g[1] != 0.0 || sh_g[2] != 0.0)) {
          const double wg0 = warp_reduce_sum_dev(sh_g[0]);
          const double wg1 = warp_reduce_sum_dev(sh_g[1]);
          const double wg2 = warp_reduce_sum_dev(sh_g[2]);
          if (lane == 0) {
            atomicAdd(d_grad + 3u * sh.atom_index, wg0);
            atomicAdd(d_grad + 3u * sh.atom_index + 1u, wg1);
            atomicAdd(d_grad + 3u * sh.atom_index + 2u, wg2);
          }
        }
      }
    }

    if (compute_forces) {
      warp_add_owner_grad_dev(d_grad, owner, active, active_mask, -sum_ao[0], -sum_ao[1],
                              -sum_ao[2]);
    }
  }

  if (compute_stress) {
    block_add_stress_dev(d_stress, smem_stress, local_s);
  }
}

/** GPU kernel for log-space periodic Becke partition weight nuclear and strain
 * derivatives over the shared fixed periodic cluster, using coalesced SoA
 * scratch storage and warp/block force and stress reductions. */
__global__ void periodic_pbe_becke_deriv_kernel(
    const DeviceBeckeImage* images, std::size_t m_base, std::size_t nat, const double* a_adj_atom,
    const double* inv_rab, const double* inv_rab2, const double* rab_vec, const double* pair_a_adj,
    unsigned iters, const double* pts, const std::uint32_t* owners, const double* owner_shifted,
    const double* xc_derivs, std::size_t count, double* scratch_dists, double* scratch_p,
    double* scratch_w, bool compute_forces, bool compute_stress, double* d_grad, double* d_stress) {
  constexpr int kWarps = kXcBlockThreads / 32;
  __shared__ double smem_stress[9 * kWarps];
  const int lane = threadIdx.x & 31;
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  bool active = (g < count);
  const double eps_w = active ? xc_derivs[6u * g + 4u] : 0.0;
  if (eps_w == 0.0) active = false;

  constexpr double kZeroEps = 1.0e-12;
  const std::size_t stride = m_base + 1u;
  // Coalesced SoA indexing [image_idx * count + g] fits inside the exact same
  // count * (m_base + 1) scratch allocation with contiguous warp accesses.
  auto dist_at = [&](std::size_t idx) -> double& { return scratch_dists[idx * count + g]; };
  auto logp_at = [&](std::size_t idx) -> double& { return scratch_p[idx * count + g]; };
  auto w_at = [&](std::size_t idx) -> double& { return scratch_w[idx * count + g]; };

  std::uint32_t owner = 0u;
  double rx = 0.0, ry = 0.0, rz = 0.0;
  double ox = 0.0, oy = 0.0, oz = 0.0;
  std::size_t owner_local_idx = stride;
  bool extra_owner = false;

  if (active) {
    owner = owners[g];
    rx = pts[3u * g];
    ry = pts[3u * g + 1u];
    rz = pts[3u * g + 2u];
    ox = owner_shifted[3u * g];
    oy = owner_shifted[3u * g + 1u];
    oz = owner_shifted[3u * g + 2u];
    const double r_owner =
        ::sqrt((rx - ox) * (rx - ox) + (ry - oy) * (ry - oy) + (rz - oz) * (rz - oz));

    for (std::size_t a = 0; a < m_base; ++a) {
      const DeviceBeckeImage im = images[a];
      const double dx = rx - im.x;
      const double dy = ry - im.y;
      const double dz = rz - im.z;
      dist_at(a) = ::sqrt(dx * dx + dy * dy + dz * dz);
      logp_at(a) = 0.0;
      if (owner_local_idx == stride && im.atom == owner) {
        const double odx = im.x - ox;
        const double ody = im.y - oy;
        const double odz = im.z - oz;
        if (odx * odx + ody * ody + odz * odz < 1.0e-18) owner_local_idx = a;
      }
    }
    extra_owner = (owner_local_idx == stride);
    const std::size_t m = extra_owner ? (m_base + 1u) : m_base;
    if (extra_owner) {
      owner_local_idx = m_base;
      dist_at(m_base) = r_owner;
      logp_at(m_base) = 0.0;
    }
    if (m <= 1u) {
      active = false;
    } else {
      for (std::size_t a = 0; a < m_base; ++a) {
        const double ra = dist_at(a);
        double pa = logp_at(a);
        const double* inv_row = inv_rab + a * m_base;
        const double* adj_row = pair_a_adj + a * m_base;
        for (std::size_t b = 0; b < a; ++b) {
          const double irab = inv_row[b];
          if (irab == 0.0) continue;
          double mu = (ra - dist_at(b)) * irab;
          mu = (mu < -1.0) ? -1.0 : ((mu > 1.0) ? 1.0 : mu);
          const double nu = mu + adj_row[b] * (1.0 - mu * mu);
          double s_ab = becke_step_dev(nu, iters);
          s_ab = (s_ab < 0.0) ? 0.0 : ((s_ab > 1.0) ? 1.0 : s_ab);
          pa += (s_ab > 0.0) ? ::log(s_ab) : -1.0e300;
          logp_at(b) += (s_ab < 1.0) ? ::log1p(-s_ab) : -1.0e300;
        }
        logp_at(a) = pa;
      }
      if (extra_owner) {
        const double ra = dist_at(m_base);
        double pa = logp_at(m_base);
        for (std::size_t b = 0; b < m_base; ++b) {
          const DeviceBeckeImage imb = images[b];
          const double dx = ox - imb.x;
          const double dy = oy - imb.y;
          const double dz = oz - imb.z;
          const double rab = ::sqrt(dx * dx + dy * dy + dz * dz);
          if (rab < kZeroEps) continue;
          double mu = (ra - dist_at(b)) / rab;
          mu = (mu < -1.0) ? -1.0 : ((mu > 1.0) ? 1.0 : mu);
          const double aij = a_adj_atom[static_cast<std::size_t>(owner) * nat + imb.atom];
          const double nu = mu + aij * (1.0 - mu * mu);
          double s_ab = becke_step_dev(nu, iters);
          s_ab = (s_ab < 0.0) ? 0.0 : ((s_ab > 1.0) ? 1.0 : s_ab);
          pa += (s_ab > 0.0) ? ::log(s_ab) : -1.0e300;
          logp_at(b) += (s_ab < 1.0) ? ::log1p(-s_ab) : -1.0e300;
        }
        logp_at(m_base) = pa;
      }

      double max_log = logp_at(0u);
      for (std::size_t a = 1u; a < m; ++a) {
        const double lp = logp_at(a);
        if (lp > max_log) max_log = lp;
      }
      double p_sum = 0.0;
      for (std::size_t a = 0; a < m; ++a) {
        const double w = ::exp(logp_at(a) - max_log);
        w_at(a) = w;
        p_sum += w;
      }
      if (!(p_sum > 0.0) || !::isfinite(p_sum)) {
        active = false;
      } else {
        const double inv_p_sum = 1.0 / p_sum;
        for (std::size_t a = 0; a < m; ++a) w_at(a) *= inv_p_sum;
      }
    }
  }

  double owner_gx = 0.0;
  double owner_gy = 0.0;
  double owner_gz = 0.0;
  double local_s[9]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const unsigned active_mask = __ballot_sync(0xffffffffU, active);

  if (active_mask != 0U) {
    for (std::size_t a = 0; a < m_base; ++a) {
      const DeviceBeckeImage ima = images[a];
      const double* inv_row = inv_rab + a * m_base;
      const double* inv2_row = inv_rab2 + a * m_base;
      const double* adj_row = pair_a_adj + a * m_base;
      const double* vec_row = rab_vec + 3u * a * m_base;
      const double ra = active ? dist_at(a) : 0.0;
      const double wa = active ? w_at(a) : 0.0;
      const bool active_a = active && (a == owner_local_idx || wa > 1.0e-18);
      double agx = 0.0;
      double agy = 0.0;
      double agz = 0.0;
      bool any_a = false;

      for (std::size_t b = 0; b < a; ++b) {
        const double irab = inv_row[b];
        if (irab == 0.0) continue;
        const double wb = active ? w_at(b) : 0.0;
        const bool active_b = active && (b == owner_local_idx || wb > 1.0e-18);
        if (!__any_sync(0xffffffffU, active_a || active_b)) continue;

        const DeviceBeckeImage imb = images[b];
        double bgx = 0.0;
        double bgy = 0.0;
        double bgz = 0.0;
        bool has_b = false;

        if (active_a || active_b) {
          const bool same_owner = (ima.atom == imb.atom && ima.atom == owner);
          if (compute_stress || !same_owner) {
            const double rb = dist_at(b);
            double mu = (ra - rb) * irab;
            mu = (mu < -1.0) ? -1.0 : ((mu > 1.0) ? 1.0 : mu);
            const double aij = adj_row[b];
            const double nu = mu + aij * (1.0 - mu * mu);
            const double dnu_dmu = 1.0 - 2.0 * aij * mu;
            double s_ab = 0.0, ds_dnu = 0.0;
            becke_step_and_deriv_dev(nu, iters, s_ab, ds_dnu);
            const double ds_dmu = ds_dnu * dnu_dmu;
            if (ds_dmu != 0.0) {
              double gamma = 0.0;
              if (active_a && s_ab > 1.0e-15) {
                gamma += ((a == owner_local_idx ? 1.0 : 0.0) - wa) * (ds_dmu / s_ab);
              }
              if (active_b && 1.0 - s_ab > 1.0e-15) {
                gamma -= ((b == owner_local_idx ? 1.0 : 0.0) - wb) * (ds_dmu / (1.0 - s_ab));
              }
              if (gamma != 0.0) {
                const double scale = eps_w * gamma;
                const double irab2 = inv2_row[b];
                const double rab_x = vec_row[3u * b];
                const double rab_y = vec_row[3u * b + 1u];
                const double rab_z = vec_row[3u * b + 2u];
                double gra_x = -mu * rab_x * irab2;
                double gra_y = -mu * rab_y * irab2;
                double gra_z = -mu * rab_z * irab2;
                if (ra > kZeroEps) {
                  const double inv_ra_rab = irab / ra;
                  gra_x -= (rx - ima.x) * inv_ra_rab;
                  gra_y -= (ry - ima.y) * inv_ra_rab;
                  gra_z -= (rz - ima.z) * inv_ra_rab;
                }
                double grb_x = mu * rab_x * irab2;
                double grb_y = mu * rab_y * irab2;
                double grb_z = mu * rab_z * irab2;
                if (rb > kZeroEps) {
                  const double inv_rb_rab = irab / rb;
                  grb_x += (rx - imb.x) * inv_rb_rab;
                  grb_y += (ry - imb.y) * inv_rb_rab;
                  grb_z += (rz - imb.z) * inv_rb_rab;
                }
                if (compute_forces && !same_owner) {
                  agx += scale * gra_x;
                  agy += scale * gra_y;
                  agz += scale * gra_z;
                  bgx = scale * grb_x;
                  bgy = scale * grb_y;
                  bgz = scale * grb_z;
                  owner_gx -= scale * (gra_x + grb_x);
                  owner_gy -= scale * (gra_y + grb_y);
                  owner_gz -= scale * (gra_z + grb_z);
                  any_a = true;
                  has_b = true;
                }
                if (compute_stress) {
                  const double rel_a[3]{ima.x - ox, ima.y - oy, ima.z - oz};
                  const double rel_b[3]{imb.x - ox, imb.y - oy, imb.z - oz};
                  const double gra[3]{gra_x, gra_y, gra_z};
                  const double grb[3]{grb_x, grb_y, grb_z};
                  for (int ax = 0; ax < 3; ++ax) {
                    for (int bx = 0; bx < 3; ++bx) {
                      local_s[3 * ax + bx] += scale * (gra[ax] * rel_a[bx] + grb[ax] * rel_b[bx]);
                    }
                  }
                }
              }
            }
          }
        }

        if (compute_forces && __any_sync(0xffffffffU, has_b)) {
          bgx = warp_reduce_sum_dev(bgx);
          bgy = warp_reduce_sum_dev(bgy);
          bgz = warp_reduce_sum_dev(bgz);
          if (lane == 0) {
            atomicAdd(d_grad + 3u * imb.atom, bgx);
            atomicAdd(d_grad + 3u * imb.atom + 1u, bgy);
            atomicAdd(d_grad + 3u * imb.atom + 2u, bgz);
          }
        }
      }

      if (compute_forces && __any_sync(0xffffffffU, any_a)) {
        agx = warp_reduce_sum_dev(agx);
        agy = warp_reduce_sum_dev(agy);
        agz = warp_reduce_sum_dev(agz);
        if (lane == 0) {
          atomicAdd(d_grad + 3u * ima.atom, agx);
          atomicAdd(d_grad + 3u * ima.atom + 1u, agy);
          atomicAdd(d_grad + 3u * ima.atom + 2u, agz);
        }
      }
    }

    if (active && extra_owner) {
      const double ra = dist_at(m_base);
      const double wa = w_at(m_base);
      for (std::size_t b = 0; b < m_base; ++b) {
        const DeviceBeckeImage imb = images[b];
        const bool same_owner = (imb.atom == owner);
        if (!compute_stress && same_owner) continue;
        const double wb = w_at(b);
        const bool active_b = (wb > 1.0e-18);
        const double dx = ox - imb.x;
        const double dy = oy - imb.y;
        const double dz = oz - imb.z;
        const double d2 = dx * dx + dy * dy + dz * dz;
        const double d = ::sqrt(d2);
        if (d < kZeroEps) continue;
        const double irab = 1.0 / d;
        const double irab2 = 1.0 / d2;
        const double rb = dist_at(b);
        double mu = (ra - rb) * irab;
        mu = (mu < -1.0) ? -1.0 : ((mu > 1.0) ? 1.0 : mu);
        const double aij = a_adj_atom[static_cast<std::size_t>(owner) * nat + imb.atom];
        const double nu = mu + aij * (1.0 - mu * mu);
        const double dnu_dmu = 1.0 - 2.0 * aij * mu;
        double s_ab = 0.0, ds_dnu = 0.0;
        becke_step_and_deriv_dev(nu, iters, s_ab, ds_dnu);
        const double ds_dmu = ds_dnu * dnu_dmu;
        if (ds_dmu == 0.0) continue;
        double gamma = 0.0;
        if (s_ab > 1.0e-15) gamma += (1.0 - wa) * (ds_dmu / s_ab);
        if (active_b && 1.0 - s_ab > 1.0e-15) gamma -= (-wb) * (ds_dmu / (1.0 - s_ab));
        if (gamma == 0.0) continue;
        const double scale = eps_w * gamma;
        double grb_x = mu * dx * irab2;
        double grb_y = mu * dy * irab2;
        double grb_z = mu * dz * irab2;
        if (rb > kZeroEps) {
          const double inv_rb_rab = irab / rb;
          grb_x += (rx - imb.x) * inv_rb_rab;
          grb_y += (ry - imb.y) * inv_rb_rab;
          grb_z += (rz - imb.z) * inv_rb_rab;
        }
        if (compute_forces && !same_owner) {
          // atom_a == owner, so scale * gra + (-scale * (gra + grb)) = -scale * grb on owner.
          atomicAdd(d_grad + 3u * imb.atom, scale * grb_x);
          atomicAdd(d_grad + 3u * imb.atom + 1u, scale * grb_y);
          atomicAdd(d_grad + 3u * imb.atom + 2u, scale * grb_z);
          owner_gx -= scale * grb_x;
          owner_gy -= scale * grb_y;
          owner_gz -= scale * grb_z;
        }
        if (compute_stress) {
          // rel_a = (ox - ox, oy - oy, oz - oz) = 0, so only rel_b contributes to stress.
          const double rel_b[3]{imb.x - ox, imb.y - oy, imb.z - oz};
          const double grb[3]{grb_x, grb_y, grb_z};
          for (int ax = 0; ax < 3; ++ax) {
            for (int bx = 0; bx < 3; ++bx) {
              local_s[3 * ax + bx] += scale * grb[ax] * rel_b[bx];
            }
          }
        }
      }
    }

    if (compute_forces) {
      warp_add_owner_grad_dev(d_grad, owner, active, active_mask, owner_gx, owner_gy, owner_gz);
    }
  }

  if (compute_stress) {
    block_add_stress_dev(d_stress, smem_stress, local_s);
  }
}

double trace_product(const std::vector<double>& a, const std::vector<double>& b) noexcept {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
  return sum;
}

bool diagonalize_canonical_roothaan_cuda(cublasHandle_t cublas, cusolverDnHandle_t cusolver,
                                         cusolverDnParams_t cusolver_params, const double* d_fock,
                                         const double* d_xmat, std::size_t nbf, std::size_t nmo,
                                         double* d_temp_nmo_nbf, double* d_fprime, double* d_eps,
                                         double* d_cmat, void* d_syevd_work,
                                         std::size_t syevd_dbytes, void* h_syevd_work,
                                         std::size_t syevd_hbytes, int* d_info,
                                         std::string& error) {
  const double one = 1.0;
  const double zero = 0.0;
  const int nbf_i = static_cast<int>(nbf);
  const int nmo_i = static_cast<int>(nmo);

  // d_xmat stores row-major [nbf x nmo], which is col-major X^T [nmo x nbf].
  // T_col = X^T * F  [nmo x nbf]
  if (cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, nmo_i, nbf_i, nbf_i, &one, d_xmat, nmo_i,
                  d_fock, nbf_i, &zero, d_temp_nmo_nbf, nmo_i) != CUBLAS_STATUS_SUCCESS) {
    error = "cuBLAS F*X failed in periodic PBE CUDA";
    return false;
  }
  // F'_col = T_col * X  [nmo x nmo]
  if (cublasDgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, nmo_i, nmo_i, nbf_i, &one, d_temp_nmo_nbf,
                  nmo_i, d_xmat, nmo_i, &zero, d_fprime, nmo_i) != CUBLAS_STATUS_SUCCESS) {
    error = "cuBLAS X^T*F*X failed in periodic PBE CUDA";
    return false;
  }

  // Eigendecompose F' on device via 64-bit cuSOLVER Xsyevd (checked-in NVIDIA host ABI).
  if (cusolverDnXsyevd(cusolver, cusolver_params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                       static_cast<std::int64_t>(nmo), CUDA_R_64F, d_fprime,
                       static_cast<std::int64_t>(nmo), CUDA_R_64F, d_eps, CUDA_R_64F, d_syevd_work,
                       syevd_dbytes, h_syevd_work, syevd_hbytes,
                       d_info) != CUSOLVER_STATUS_SUCCESS) {
    error = "cuSOLVER cusolverDnXsyevd failed in periodic PBE CUDA";
    return false;
  }
  int host_info = 0;
  if (cudaMemcpy(&host_info, d_info, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      host_info != 0) {
    error = "cuSOLVER eigensolver returned non-zero info in periodic PBE CUDA";
    return false;
  }

  // d_fprime holds C'_col [nmo x nmo] with eigenvectors in columns.
  // C^T_col = C'_col^T * X^T_col  [nmo x nbf] (row a = orbital a).
  if (cublasDgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, nmo_i, nbf_i, nmo_i, &one, d_fprime, nmo_i,
                  d_xmat, nmo_i, &zero, d_cmat, nmo_i) != CUBLAS_STATUS_SUCCESS) {
    error = "cuBLAS back-transform C = X C' failed in periodic PBE CUDA";
    return false;
  }
  return true;
}

bool solve_canonical_roothaan_cuda(cublasHandle_t cublas, cusolverDnHandle_t cusolver,
                                   cusolverDnParams_t cusolver_params, const double* d_fock,
                                   const double* d_xmat, std::size_t nbf, std::size_t nmo,
                                   std::size_t nocc, double* d_temp_nmo_nbf, double* d_fprime,
                                   double* d_eps, double* d_cmat, double* d_density,
                                   void* d_syevd_work, std::size_t syevd_dbytes, void* h_syevd_work,
                                   std::size_t syevd_hbytes, int* d_info, std::string& error) {
  if (!diagonalize_canonical_roothaan_cuda(
          cublas, cusolver, cusolver_params, d_fock, d_xmat, nbf, nmo, d_temp_nmo_nbf, d_fprime,
          d_eps, d_cmat, d_syevd_work, syevd_dbytes, h_syevd_work, syevd_hbytes, d_info, error)) {
    return false;
  }
  const double two = 2.0;
  const double zero = 0.0;
  const int nbf_i = static_cast<int>(nbf);
  const int nmo_i = static_cast<int>(nmo);
  const int nocc_i = static_cast<int>(nocc);
  // D = 2 * C_occ * C_occ^T = 2 * (C_occ^T)^T * (C_occ^T)  [nbf x nbf].
  if (cublasDgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, nbf_i, nocc_i, &two, d_cmat, nmo_i,
                  d_cmat, nmo_i, &zero, d_density, nbf_i) != CUBLAS_STATUS_SUCCESS) {
    error = "cuBLAS density build D = 2 C_occ C_occ^T failed in periodic PBE CUDA";
    return false;
  }
  return true;
}

// ============================================================================
// General Brillouin-zone k-point complex Bloch RKS CUDA kernels & solver (P4.2)
// ============================================================================

/** Evaluate complex Bloch AO values and Cartesian gradients for a single
 * fractional k-point (kx, ky, kz) on [npt x nbf] (column-major [nbf x npt]). */
__global__ void periodic_ao_grid_kpoint_kernel(
    DeviceCellData cell, const DeviceShellDesc* shells, std::uint32_t nshells,
    const DevicePrim* prims, const DeviceCartExp* cart_exps, const double* cart_to_ao,
    const DeviceTrans* trans, std::uint32_t ntrans, const double* pts, std::size_t npt,
    std::size_t nbf, double kx, double ky, double kz, cuDoubleComplex* val, cuDoubleComplex* gx,
    cuDoubleComplex* gy, cuDoubleComplex* gz) {
  const std::size_t ip = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ip >= npt) return;

  const double rx = pts[3u * ip];
  const double ry = pts[3u * ip + 1u];
  const double rz = pts[3u * ip + 2u];

  cuDoubleComplex* v_row = val + ip * nbf;
  cuDoubleComplex* x_row = gx + ip * nbf;
  cuDoubleComplex* y_row = gy + ip * nbf;
  cuDoubleComplex* z_row = gz + ip * nbf;

  constexpr std::uint32_t kMaxCart = 15u;
  cuDoubleComplex c_val[kMaxCart];
  cuDoubleComplex c_gx[kMaxCart];
  cuDoubleComplex c_gy[kMaxCart];
  cuDoubleComplex c_gz[kMaxCart];

  for (std::uint32_t s = 0; s < nshells; ++s) {
    const DeviceShellDesc sh = shells[s];
    const std::uint32_t ncart = sh.ncart;
    for (std::uint32_t c = 0; c < ncart; ++c) {
      c_val[c] = make_z64(0.0, 0.0);
      c_gx[c] = make_z64(0.0, 0.0);
      c_gy[c] = make_z64(0.0, 0.0);
      c_gz[c] = make_z64(0.0, 0.0);
    }

    double base_x, base_y, base_z;
    std::int32_t n0x = 0, n0y = 0, n0z = 0;
    min_image_disp_shift_dev(cell, rx, ry, rz, sh.center[0], sh.center[1], sh.center[2], base_x,
                             base_y, base_z, n0x, n0y, n0z);

    bool any_hit = false;
    for (std::uint32_t it = 0; it < ntrans; ++it) {
      const DeviceTrans tr = trans[it];
      if (tr.norm_sq > sh.tr_break_sq) break;
      const double dx = base_x - tr.x;
      const double dy = base_y - tr.y;
      const double dz = base_z - tr.z;
      const double r2 = dx * dx + dy * dy + dz * dz;
      if (r2 > sh.cutoff_radius_sq) continue;

      double rad = 0.0;
      double drad = 0.0;
      for (std::uint32_t ipr = 0; ipr < sh.prim_count; ++ipr) {
        const DevicePrim pr = prims[sh.prim_begin + ipr];
        const double e = pr.coefficient * ::exp(-pr.exponent * r2);
        rad += e;
        drad += (-2.0 * pr.exponent) * e;
      }
      if (rad == 0.0 && drad == 0.0) continue;
      any_hit = true;

      const double theta =
          bloch_phase_theta_dev(kx, ky, kz, static_cast<double>(n0x) + static_cast<double>(tr.sx),
                                static_cast<double>(n0y) + static_cast<double>(tr.sy),
                                static_cast<double>(n0z) + static_cast<double>(tr.sz));
      double ph_im = 0.0, ph_re = 1.0;
      ::sincos(theta, &ph_im, &ph_re);

      double px[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      double py[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      double pz[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
      for (std::uint32_t k = 1u; k <= sh.l; ++k) {
        px[k] = px[k - 1u] * dx;
        py[k] = py[k - 1u] * dy;
        pz[k] = pz[k - 1u] * dz;
      }

      for (std::uint32_t c = 0; c < ncart; ++c) {
        const DeviceCartExp lc = cart_exps[sh.cart_exp_begin + c];
        const std::uint32_t lx = lc.lx, ly = lc.ly, lz = lc.lz;
        const double poly = px[lx] * py[ly] * pz[lz];
        const double fv = poly * rad;
        const double dpx =
            (lx > 0u) ? static_cast<double>(lx) * px[lx - 1u] * py[ly] * pz[lz] : 0.0;
        const double dpy =
            (ly > 0u) ? static_cast<double>(ly) * px[lx] * py[ly - 1u] * pz[lz] : 0.0;
        const double dpz =
            (lz > 0u) ? static_cast<double>(lz) * px[lx] * py[ly] * pz[lz - 1u] : 0.0;
        const double fx = dpx * rad + poly * dx * drad;
        const double fy = dpy * rad + poly * dy * drad;
        const double fz = dpz * rad + poly * dz * drad;

        c_val[c].x += fv * ph_re;
        c_val[c].y += fv * ph_im;
        c_gx[c].x += fx * ph_re;
        c_gx[c].y += fx * ph_im;
        c_gy[c].x += fy * ph_re;
        c_gy[c].y += fy * ph_im;
        c_gz[c].x += fz * ph_re;
        c_gz[c].y += fz * ph_im;
      }
    }

    const double* c2a = cart_to_ao + sh.cart_to_ao_begin;
    for (std::uint32_t a = 0; a < sh.ao_count; ++a) {
      cuDoubleComplex vv = make_z64(0.0, 0.0);
      cuDoubleComplex vx = make_z64(0.0, 0.0);
      cuDoubleComplex vy = make_z64(0.0, 0.0);
      cuDoubleComplex vz = make_z64(0.0, 0.0);
      if (any_hit) {
        const double* wrow = c2a + a * ncart;
        for (std::uint32_t c = 0; c < ncart; ++c) {
          const double w = wrow[c];
          if (w == 0.0) continue;
          vv.x += w * c_val[c].x;
          vv.y += w * c_val[c].y;
          vx.x += w * c_gx[c].x;
          vx.y += w * c_gx[c].y;
          vy.x += w * c_gy[c].x;
          vy.y += w * c_gy[c].y;
          vz.x += w * c_gz[c].x;
          vz.y += w * c_gz[c].y;
        }
      }
      v_row[sh.ao_begin + a] = vv;
      x_row[sh.ao_begin + a] = vx;
      y_row[sh.ao_begin + a] = vy;
      z_row[sh.ao_begin + a] = vz;
    }
  }
}

/** Accumulate real cell-periodic density, gradient, and kinetic energy density
 * contributions from one k-point (u_dphi = D(k)^T * Phi(k) so z_mu = conj(u_mu)). */
__global__ void periodic_xc_density_accum_kpoint_kernel(
    const cuDoubleComplex* phi, const cuDoubleComplex* gx, const cuDoubleComplex* gy,
    const cuDoubleComplex* gz, const cuDoubleComplex* u_dphi, const cuDoubleComplex* yx,
    const cuDoubleComplex* yy, const cuDoubleComplex* yz, double wk, std::size_t count,
    std::size_t nbf, bool is_r2scan, bool reset_first, double* rho_buf, double* grx_buf,
    double* gry_buf, double* grz_buf, double* tau_buf) {
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= count) return;

  const cuDoubleComplex* pg = phi + g * nbf;
  const cuDoubleComplex* gxg = gx + g * nbf;
  const cuDoubleComplex* gyg = gy + g * nbf;
  const cuDoubleComplex* gzg = gz + g * nbf;
  const cuDoubleComplex* ug = u_dphi + g * nbf;
  const cuDoubleComplex* yxg = is_r2scan ? (yx + g * nbf) : nullptr;
  const cuDoubleComplex* yyg = is_r2scan ? (yy + g * nbf) : nullptr;
  const cuDoubleComplex* yzg = is_r2scan ? (yz + g * nbf) : nullptr;

  double rk = 0.0, gxk = 0.0, gyk = 0.0, gzk = 0.0, tk = 0.0;
  for (std::size_t mu = 0; mu < nbf; ++mu) {
    // Re(a * conj(b)) = a.x * b.x + a.y * b.y
    const cuDoubleComplex u = ug[mu];
    rk += pg[mu].x * u.x + pg[mu].y * u.y;
    gxk += gxg[mu].x * u.x + gxg[mu].y * u.y;
    gyk += gyg[mu].x * u.x + gyg[mu].y * u.y;
    gzk += gzg[mu].x * u.x + gzg[mu].y * u.y;
    if (is_r2scan) {
      tk += (gxg[mu].x * yxg[mu].x + gxg[mu].y * yxg[mu].y) +
            (gyg[mu].x * yyg[mu].x + gyg[mu].y * yyg[mu].y) +
            (gzg[mu].x * yzg[mu].x + gzg[mu].y * yzg[mu].y);
    }
  }
  const double dr = wk * rk;
  const double dgx = 2.0 * wk * gxk;
  const double dgy = 2.0 * wk * gyk;
  const double dgz = 2.0 * wk * gzk;
  const double dt = 0.5 * wk * tk;
  if (reset_first) {
    rho_buf[g] = dr;
    grx_buf[g] = dgx;
    gry_buf[g] = dgy;
    grz_buf[g] = dgz;
    tau_buf[g] = dt;
  } else {
    rho_buf[g] += dr;
    grx_buf[g] += dgx;
    gry_buf[g] += dgy;
    grz_buf[g] += dgz;
    tau_buf[g] += dt;
  }
}

/** Evaluate PBE or r2SCAN XC energy/potentials from accumulated cell-periodic
 * real density features and store xc_derivs[6*g] = {w*vr, w*vgx, w*vgy, w*vgz, w*exc, w*vt}. */
__global__ void periodic_xc_point_from_dens_kernel(const double* rho_buf, const double* grx_buf,
                                                   const double* gry_buf, const double* grz_buf,
                                                   const double* tau_buf, const double* weights,
                                                   std::size_t count, int xc_func, double sr_omega,
                                                   double* xc_derivs, double* block_exc,
                                                   double* block_nelec, int* error_flag) {
  __shared__ double sh_exc[kXcBlockThreads];
  __shared__ double sh_nel[kXcBlockThreads];

  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double local_exc = 0.0;
  double local_nel = 0.0;

  if (g < count) {
    const double wg = weights[g];
    double rho = rho_buf[g];
    double grx = grx_buf[g];
    double gry = gry_buf[g];
    double grz = grz_buf[g];
    double tau = tau_buf[g];
    double* dst = xc_derivs + 6u * g;

    if (rho < 0.0 && rho > -1.0e-12) {
      rho = 0.0;
      grx = gry = grz = 0.0;
      tau = 0.0;
    }
    if (rho < 0.0 || !::isfinite(rho)) {
      atomicCAS(error_flag, 0, 1);
      for (int k = 0; k < 6; ++k) dst[k] = 0.0;
    } else {
      local_nel = wg * rho;
      if (rho == 0.0) {
        for (int k = 0; k < 6; ++k) dst[k] = 0.0;
      } else {
        double exc_pt = 0.0, vr = 0.0, vgx = 0.0, vgy = 0.0, vgz = 0.0, vt = 0.0;
        if (!eval_periodic_xc_point_dev(xc_func, sr_omega, rho, grx, gry, grz, tau, exc_pt, vr, vgx,
                                        vgy, vgz, vt)) {
          atomicCAS(error_flag, 0, 2);
          for (int k = 0; k < 6; ++k) dst[k] = 0.0;
        } else {
          local_exc = wg * exc_pt;
          dst[0] = wg * vr;
          dst[1] = wg * vgx;
          dst[2] = wg * vgy;
          dst[3] = wg * vgz;
          dst[4] = local_exc;
          dst[5] = wg * vt;
        }
      }
    }
  }

  if (block_exc != nullptr && block_nelec != nullptr) {
    sh_exc[threadIdx.x] = local_exc;
    sh_nel[threadIdx.x] = local_nel;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        sh_exc[threadIdx.x] += sh_exc[threadIdx.x + stride];
        sh_nel[threadIdx.x] += sh_nel[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      block_exc[blockIdx.x] = sh_exc[0];
      block_nelec[blockIdx.x] = sh_nel[0];
    }
  }
}

/** Evaluate spin-polarized PBE/r2SCAN/PBE0 XC energy & spin potentials from
 * accumulated real spin-density features, writing 6-wide derivative arrays
 * xc_derivs_{a,b}[6*g] = {w*vr, w*vgx, w*vgy, w*vgz, w*exc, w*vt}. */
__global__ void periodic_xc_point_from_spin_dens_kernel(
    const double* rho_a_buf, const double* gax_buf, const double* gay_buf, const double* gaz_buf,
    const double* tau_a_buf, const double* rho_b_buf, const double* gbx_buf, const double* gby_buf,
    const double* gbz_buf, const double* tau_b_buf, const double* weights, std::size_t count,
    int xc_func, double sr_omega, double* xc_derivs_a, double* xc_derivs_b, double* block_exc,
    double* block_nelec, int* error_flag) {
  __shared__ double sh_exc[kXcBlockThreads];
  __shared__ double sh_nel[kXcBlockThreads];

  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double local_exc = 0.0;
  double local_nel = 0.0;

  if (g < count) {
    const double wg = weights[g];
    double rho_a = rho_a_buf[g];
    double gax = gax_buf[g], gay = gay_buf[g], gaz = gaz_buf[g];
    double tau_a = tau_a_buf[g];
    double rho_b = rho_b_buf[g];
    double gbx = gbx_buf[g], gby = gby_buf[g], gbz = gbz_buf[g];
    double tau_b = tau_b_buf[g];
    double* dsta = xc_derivs_a + 6u * g;
    double* dstb = xc_derivs_b + 6u * g;

    if (rho_a < 0.0 && rho_a > -1.0e-12) {
      rho_a = 0.0;
      gax = gay = gaz = 0.0;
      tau_a = 0.0;
    }
    if (rho_b < 0.0 && rho_b > -1.0e-12) {
      rho_b = 0.0;
      gbx = gby = gbz = 0.0;
      tau_b = 0.0;
    }
    if (rho_a < 0.0 || !::isfinite(rho_a) || rho_b < 0.0 || !::isfinite(rho_b)) {
      atomicCAS(error_flag, 0, 1);
      for (int k = 0; k < 6; ++k) {
        dsta[k] = 0.0;
        dstb[k] = 0.0;
      }
    } else {
      const double rho_tot = rho_a + rho_b;
      local_nel = wg * rho_tot;
      if (rho_tot == 0.0) {
        for (int k = 0; k < 6; ++k) {
          dsta[k] = 0.0;
          dstb[k] = 0.0;
        }
      } else {
        double exc_pt = 0.0;
        double vra = 0.0, vgxa = 0.0, vgya = 0.0, vgza = 0.0, vta = 0.0;
        double vrb = 0.0, vgxb = 0.0, vgyb = 0.0, vgzb = 0.0, vtb = 0.0;
        if (!eval_periodic_xc_point_spin_dev(xc_func, sr_omega, rho_a, rho_b, gax, gay, gaz, gbx,
                                             gby, gbz, tau_a, tau_b, exc_pt, vra, vgxa, vgya, vgza,
                                             vta, vrb, vgxb, vgyb, vgzb, vtb)) {
          atomicCAS(error_flag, 0, 2);
          for (int k = 0; k < 6; ++k) {
            dsta[k] = 0.0;
            dstb[k] = 0.0;
          }
        } else {
          local_exc = wg * exc_pt;
          dsta[0] = wg * vra;
          dsta[1] = wg * vgxa;
          dsta[2] = wg * vgya;
          dsta[3] = wg * vgza;
          dsta[4] = local_exc;
          dsta[5] = wg * vta;
          dstb[0] = wg * vrb;
          dstb[1] = wg * vgxb;
          dstb[2] = wg * vgyb;
          dstb[3] = wg * vgzb;
          dstb[4] = local_exc;
          dstb[5] = wg * vtb;
        }
      }
    }
  }

  if (block_exc != nullptr && block_nelec != nullptr) {
    sh_exc[threadIdx.x] = local_exc;
    sh_nel[threadIdx.x] = local_nel;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        sh_exc[threadIdx.x] += sh_exc[threadIdx.x + stride];
        sh_nel[threadIdx.x] += sh_nel[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      block_exc[blockIdx.x] = sh_exc[0];
      block_nelec[blockIdx.x] = sh_nel[0];
    }
  }
}

/** Pack spin-paired periodic density features into the [2, 5, count] stationary
 * layout consumed by `CudaXcPointProgram::launch_stationary`. */
__global__ void pack_periodic_features_rks_kernel(const double* rho_buf, const double* grx_buf,
                                                  const double* gry_buf, const double* grz_buf,
                                                  const double* tau_buf, std::size_t count,
                                                  bool needs_tau, double* features,
                                                  int* error_flag) {
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= count) return;
  double rho = rho_buf[g];
  double grx = grx_buf[g], gry = gry_buf[g], grz = grz_buf[g];
  double tau = needs_tau ? tau_buf[g] : 0.0;
  if (rho < 0.0 && rho > -1.0e-12) {
    rho = 0.0;
    grx = gry = grz = 0.0;
    tau = 0.0;
  }
  if (needs_tau && tau < 0.0 && tau > -1.0e-12) tau = 0.0;
  if (rho < 0.0 || !::isfinite(rho) || (needs_tau && (tau < 0.0 || !::isfinite(tau)))) {
    atomicCAS(error_flag, 0, 1);
    rho = grx = gry = grz = tau = 0.0;
  }
  const double hr = 0.5 * rho;
  const double hgx = 0.5 * grx, hgy = 0.5 * gry, hgz = 0.5 * grz;
  const double ht = 0.5 * tau;
  for (int spin = 0; spin < 2; ++spin) {
    features[(5 * spin + 0) * count + g] = hr;
    features[(5 * spin + 1) * count + g] = hgx;
    features[(5 * spin + 2) * count + g] = hgy;
    features[(5 * spin + 3) * count + g] = hgz;
    features[(5 * spin + 4) * count + g] = ht;
  }
}

/** Pack spin-polarized periodic density features into the [2, 5, count] layout
 * consumed by `CudaXcPointProgram::launch_stationary`. */
__global__ void pack_periodic_features_uks_kernel(const double* rho_a_buf, const double* gax_buf,
                                                  const double* gay_buf, const double* gaz_buf,
                                                  const double* tau_a_buf, const double* rho_b_buf,
                                                  const double* gbx_buf, const double* gby_buf,
                                                  const double* gbz_buf, const double* tau_b_buf,
                                                  std::size_t count, bool needs_tau,
                                                  double* features, int* error_flag) {
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= count) return;
  double rho[2]{rho_a_buf[g], rho_b_buf[g]};
  double gx[2]{gax_buf[g], gbx_buf[g]};
  double gy[2]{gay_buf[g], gby_buf[g]};
  double gz[2]{gaz_buf[g], gbz_buf[g]};
  double tau[2]{needs_tau ? tau_a_buf[g] : 0.0, needs_tau ? tau_b_buf[g] : 0.0};
  for (int s = 0; s < 2; ++s) {
    if (rho[s] < 0.0 && rho[s] > -1.0e-12) {
      rho[s] = 0.0;
      gx[s] = gy[s] = gz[s] = 0.0;
      tau[s] = 0.0;
    }
    if (needs_tau && tau[s] < 0.0 && tau[s] > -1.0e-12) tau[s] = 0.0;
    if (rho[s] < 0.0 || !::isfinite(rho[s]) ||
        (needs_tau && (tau[s] < 0.0 || !::isfinite(tau[s])))) {
      atomicCAS(error_flag, 0, 1);
      rho[s] = gx[s] = gy[s] = gz[s] = tau[s] = 0.0;
    }
    features[(5 * s + 0) * count + g] = rho[s];
    features[(5 * s + 1) * count + g] = gx[s];
    features[(5 * s + 2) * count + g] = gy[s];
    features[(5 * s + 3) * count + g] = gz[s];
    features[(5 * s + 4) * count + g] = tau[s];
  }
}

/** Unpack `DevicePointValue` output from `launch_stationary` into weighted
 * periodic RKS XC derivative buffers and block energy/electron reductions. */
__global__ void unpack_periodic_point_values_rks_kernel(
    const double* rho_buf, const double* weights, const DevicePointValue* vals, std::size_t count,
    double* xc_derivs, double* block_exc, double* block_nelec, int* error_flag) {
  __shared__ double sh_exc[kXcBlockThreads];
  __shared__ double sh_nel[kXcBlockThreads];
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double local_exc = 0.0;
  double local_nel = 0.0;
  if (g < count) {
    const double wg = weights[g];
    double rho = rho_buf[g];
    if (rho < 0.0 && rho > -1.0e-12) rho = 0.0;
    double* dst = xc_derivs + 6u * g;
    if (rho <= 0.0 || !::isfinite(rho)) {
      for (int k = 0; k < 6; ++k) dst[k] = 0.0;
    } else {
      local_nel = wg * rho;
      const auto v = vals[g];
      if (!v.valid) {
        atomicCAS(error_flag, 0, 2);
        for (int k = 0; k < 6; ++k) dst[k] = 0.0;
      } else {
        local_exc = wg * v.energy;
        dst[0] = wg * v.rho[0];
        dst[1] = wg * v.gradient[0][0];
        dst[2] = wg * v.gradient[0][1];
        dst[3] = wg * v.gradient[0][2];
        dst[4] = local_exc;
        dst[5] = wg * v.kinetic[0];
      }
    }
  }
  if (block_exc != nullptr && block_nelec != nullptr) {
    sh_exc[threadIdx.x] = local_exc;
    sh_nel[threadIdx.x] = local_nel;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        sh_exc[threadIdx.x] += sh_exc[threadIdx.x + stride];
        sh_nel[threadIdx.x] += sh_nel[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      block_exc[blockIdx.x] = sh_exc[0];
      block_nelec[blockIdx.x] = sh_nel[0];
    }
  }
}

/** Unpack `DevicePointValue` output from `launch_stationary` into weighted
 * periodic UKS spin-resolved XC derivative buffers and block reductions. */
__global__ void unpack_periodic_point_values_uks_kernel(
    const double* rho_a_buf, const double* rho_b_buf, const double* weights,
    const DevicePointValue* vals, std::size_t count, double* xc_derivs_a, double* xc_derivs_b,
    double* block_exc, double* block_nelec, int* error_flag) {
  __shared__ double sh_exc[kXcBlockThreads];
  __shared__ double sh_nel[kXcBlockThreads];
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  double local_exc = 0.0;
  double local_nel = 0.0;
  if (g < count) {
    const double wg = weights[g];
    double ra = rho_a_buf[g], rb = rho_b_buf[g];
    if (ra < 0.0 && ra > -1.0e-12) ra = 0.0;
    if (rb < 0.0 && rb > -1.0e-12) rb = 0.0;
    const double rtot = ra + rb;
    double* dsta = xc_derivs_a + 6u * g;
    double* dstb = xc_derivs_b + 6u * g;
    if (rtot <= 0.0 || !::isfinite(rtot)) {
      for (int k = 0; k < 6; ++k) {
        dsta[k] = 0.0;
        dstb[k] = 0.0;
      }
    } else {
      local_nel = wg * rtot;
      const auto v = vals[g];
      if (!v.valid) {
        atomicCAS(error_flag, 0, 2);
        for (int k = 0; k < 6; ++k) {
          dsta[k] = 0.0;
          dstb[k] = 0.0;
        }
      } else {
        local_exc = wg * v.energy;
        dsta[0] = wg * v.rho[0];
        dsta[1] = wg * v.gradient[0][0];
        dsta[2] = wg * v.gradient[0][1];
        dsta[3] = wg * v.gradient[0][2];
        dsta[4] = local_exc;
        dsta[5] = wg * v.kinetic[0];
        dstb[0] = wg * v.rho[1];
        dstb[1] = wg * v.gradient[1][0];
        dstb[2] = wg * v.gradient[1][1];
        dstb[3] = wg * v.gradient[1][2];
        dstb[4] = local_exc;
        dstb[5] = wg * v.kinetic[1];
      }
    }
  }
  if (block_exc != nullptr && block_nelec != nullptr) {
    sh_exc[threadIdx.x] = local_exc;
    sh_nel[threadIdx.x] = local_nel;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride) {
        sh_exc[threadIdx.x] += sh_exc[threadIdx.x + stride];
        sh_nel[threadIdx.x] += sh_nel[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      block_exc[blockIdx.x] = sh_exc[0];
      block_nelec[blockIdx.x] = sh_nel[0];
    }
  }
}

inline void launch_periodic_xc_point_rks(int xc_blocks, const double* d_rho, const double* d_grx,
                                         const double* d_gry, const double* d_grz,
                                         const double* d_tau, const double* d_weights,
                                         std::size_t count, int xc_func, double sr_omega,
                                         bool needs_tau, const CudaXcPointProgram* cuda_program,
                                         double* d_prog_features, DevicePointValue* d_prog_vals,
                                         double* d_xc_derivs, double* d_block_exc,
                                         double* d_block_nel, int* d_xc_err) {
  if (count == 0u) return;
  if (cuda_program != nullptr) {
    pack_periodic_features_rks_kernel<<<xc_blocks, kXcBlockThreads>>>(
        d_rho, d_grx, d_gry, d_grz, d_tau, count, needs_tau, d_prog_features, d_xc_err);
    cuda_program->launch_stationary(nullptr, d_prog_features, count, /*spins=*/2u, d_prog_vals,
                                    d_xc_err, nullptr);
    unpack_periodic_point_values_rks_kernel<<<xc_blocks, kXcBlockThreads>>>(
        d_rho, d_weights, d_prog_vals, count, d_xc_derivs, d_block_exc, d_block_nel, d_xc_err);
  } else {
    periodic_xc_point_from_dens_kernel<<<xc_blocks, kXcBlockThreads>>>(
        d_rho, d_grx, d_gry, d_grz, d_tau, d_weights, count, xc_func, sr_omega, d_xc_derivs,
        d_block_exc, d_block_nel, d_xc_err);
  }
}

inline void launch_periodic_xc_point_uks(
    int xc_blocks, const double* d_rho_a, const double* d_gax, const double* d_gay,
    const double* d_gaz, const double* d_tau_a, const double* d_rho_b, const double* d_gbx,
    const double* d_gby, const double* d_gbz, const double* d_tau_b, const double* d_weights,
    std::size_t count, int xc_func, double sr_omega, bool needs_tau,
    const CudaXcPointProgram* cuda_program, double* d_prog_features, DevicePointValue* d_prog_vals,
    double* d_xc_derivs_a, double* d_xc_derivs_b, double* d_block_exc, double* d_block_nel,
    int* d_xc_err) {
  if (count == 0u) return;
  if (cuda_program != nullptr) {
    pack_periodic_features_uks_kernel<<<xc_blocks, kXcBlockThreads>>>(
        d_rho_a, d_gax, d_gay, d_gaz, d_tau_a, d_rho_b, d_gbx, d_gby, d_gbz, d_tau_b, count,
        needs_tau, d_prog_features, d_xc_err);
    cuda_program->launch_stationary(nullptr, d_prog_features, count, /*spins=*/2u, d_prog_vals,
                                    d_xc_err, nullptr);
    unpack_periodic_point_values_uks_kernel<<<xc_blocks, kXcBlockThreads>>>(
        d_rho_a, d_rho_b, d_weights, d_prog_vals, count, d_xc_derivs_a, d_xc_derivs_b, d_block_exc,
        d_block_nel, d_xc_err);
  } else {
    periodic_xc_point_from_spin_dens_kernel<<<xc_blocks, kXcBlockThreads>>>(
        d_rho_a, d_gax, d_gay, d_gaz, d_tau_a, d_rho_b, d_gbx, d_gby, d_gbz, d_tau_b, d_weights,
        count, xc_func, sr_omega, d_xc_derivs_a, d_xc_derivs_b, d_block_exc, d_block_nel, d_xc_err);
  }
}

/** Form complex XC contraction matrices A[g, mu] and optional meta-GGA scaled
 * gradients Bx, By, Bz[g, mu] for one k-point. */
__global__ void periodic_xc_vxc_weight_kpoint_kernel(
    const cuDoubleComplex* phi, const cuDoubleComplex* gx, const cuDoubleComplex* gy,
    const cuDoubleComplex* gz, const double* xc_derivs, std::size_t count, std::size_t nbf,
    bool is_r2scan, cuDoubleComplex* a_mat, cuDoubleComplex* bx_mat, cuDoubleComplex* by_mat,
    cuDoubleComplex* bz_mat) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count * nbf) return;
  const std::size_t g = idx / nbf;
  const double* xcd = xc_derivs + 6u * g;
  const double half_vr = 0.5 * xcd[0];
  const double vgx = xcd[1];
  const double vgy = xcd[2];
  const double vgz = xcd[3];
  const cuDoubleComplex p = phi[idx];
  const cuDoubleComplex px = gx[idx];
  const cuDoubleComplex py = gy[idx];
  const cuDoubleComplex pz = gz[idx];
  a_mat[idx] = make_z64(half_vr * p.x + vgx * px.x + vgy * py.x + vgz * pz.x,
                        half_vr * p.y + vgx * px.y + vgy * py.y + vgz * pz.y);
  if (is_r2scan) {
    const double half_vt = 0.5 * xcd[5];
    bx_mat[idx] = make_z64(half_vt * px.x, half_vt * px.y);
    by_mat[idx] = make_z64(half_vt * py.x, half_vt * py.y);
    bz_mat[idx] = make_z64(half_vt * pz.x, half_vt * pz.y);
  }
}

/** Finalize column-major Hermitian V_xc(k)[mu, nu] = conj(N[mu, nu]) + N[nu, mu]
 * from N = A * Phi^dagger + Bx * Gx^dagger + By * Gy^dagger + Bz * Gz^dagger. */
__global__ void hermitian_vxc_finalize_kernel(const cuDoubleComplex* src_col,
                                              cuDoubleComplex* dst_col, std::size_t nbf) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= nbf * nbf) return;
  const std::size_t col = idx / nbf;
  const std::size_t row = idx - col * nbf;
  const cuDoubleComplex n_rc = src_col[col * nbf + row];
  const cuDoubleComplex n_cr = src_col[row * nbf + col];
  const double re = n_rc.x + n_cr.x;
  const double im = (row == col) ? 0.0 : (-n_rc.y + n_cr.y);
  dst_col[idx] = make_z64(re, im);
}

/** Pack weighted column-major Hermitian D(k) into lower-triangle real/imag vectors. */
__global__ void pack_hermitian_kpoint_density_kernel(const cuDoubleComplex* d_col, double wk,
                                                     double* d_re, double* d_im, std::size_t nbf) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= nbf * nbf) return;
  const std::size_t mu = idx / nbf;
  const std::size_t nu = idx - mu * nbf;
  if (nu > mu) return;
  const std::size_t p = mu * (mu + 1u) / 2u + nu;
  // Column-major D(row=mu, col=nu) is at nu * nbf + mu.
  const cuDoubleComplex val = d_col[nu * nbf + mu];
  if (nu < mu) {
    d_re[p] = 2.0 * wk * val.x;
    d_im[p] = 2.0 * wk * val.y;
  } else {
    d_re[p] = wk * val.x;
    d_im[p] = 0.0;
  }
}

/** Unpack lower-triangle real/imag RS-GDF J(k) into column-major Hermitian matrix. */
__global__ void unpack_hermitian_kpoint_j_kernel(const double* j_re, const double* j_im,
                                                 cuDoubleComplex* j_col, std::size_t nbf) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= nbf * nbf) return;
  const std::size_t mu = idx / nbf;
  const std::size_t nu = idx - mu * nbf;
  if (nu > mu) return;
  const std::size_t p = mu * (mu + 1u) / 2u + nu;
  if (nu < mu) {
    const double re = j_re[p];
    const double im = j_im[p];
    j_col[nu * nbf + mu] = make_z64(re, im);
    j_col[mu * nbf + nu] = make_z64(re, -im);
  } else {
    j_col[mu * nbf + mu] = make_z64(j_re[p], 0.0);
  }
}

__global__ void sum_three_complex_matrices_kernel(const cuDoubleComplex* a,
                                                  const cuDoubleComplex* b,
                                                  const cuDoubleComplex* c, cuDoubleComplex* out,
                                                  std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out[idx] = make_z64(a[idx].x + b[idx].x + c[idx].x, a[idx].y + b[idx].y + c[idx].y);
}

__global__ void sum_two_complex_matrices_kernel(const cuDoubleComplex* a, const cuDoubleComplex* b,
                                                cuDoubleComplex* out, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out[idx] = make_z64(a[idx].x + b[idx].x, a[idx].y + b[idx].y);
}

/** Scale first nocc columns of column-major C_col [nbf x nmo] by eps[col]. */
__global__ void scale_complex_occ_columns_kernel(const cuDoubleComplex* c_col, const double* eps,
                                                 cuDoubleComplex* out_col, std::size_t nbf,
                                                 std::size_t nocc) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= nocc * nbf) return;
  const std::size_t col = idx / nbf;
  const double e = eps[col];
  const cuDoubleComplex v = c_col[idx];
  out_col[idx] = make_z64(v.x * e, v.y * e);
}

/** GPU kernel for complex Bloch periodic XC AO 1st/2nd-derivative nuclear gradient
 * and homogeneous strain derivative for a single k-point (kx, ky, kz, wk). */
__global__ void periodic_xc_ao_deriv_kpoint_kernel(
    DeviceCellData cell, const DeviceShellDesc* shells, std::uint32_t nshells,
    const DevicePrim* prims, const DeviceCartExp* cart_exps, const double* cart_to_ao,
    const DeviceTrans* trans, std::uint32_t ntrans, const double* pts, const std::uint32_t* owners,
    const double* owner_shifted, const cuDoubleComplex* u_dphi, const cuDoubleComplex* yx,
    const cuDoubleComplex* yy, const cuDoubleComplex* yz, const double* xc_derivs,
    std::size_t count, std::size_t nbf, double kx, double ky, double kz, double wk,
    bool compute_forces, bool compute_stress, double* d_grad, double* d_stress) {
  constexpr int kWarps = kXcBlockThreads / 32;
  __shared__ double smem_stress[9 * kWarps];
  const int lane = threadIdx.x & 31;
  const std::size_t g = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

  bool active = (g < count);
  double vr = 0.0, vgx = 0.0, vgy = 0.0, vgz = 0.0, vt = 0.0;
  if (active) {
    const double* xcd = xc_derivs + 6u * g;
    vr = xcd[0];
    vgx = xcd[1];
    vgy = xcd[2];
    vgz = xcd[3];
    vt = xcd[5];
    if (vr == 0.0 && vgx == 0.0 && vgy == 0.0 && vgz == 0.0 && vt == 0.0) active = false;
  }

  std::uint32_t owner = 0u;
  double rx = 0.0, ry = 0.0, rz = 0.0;
  double pt_off[3]{0.0, 0.0, 0.0};
  const cuDoubleComplex* ug = nullptr;
  const cuDoubleComplex* yxg = nullptr;
  const cuDoubleComplex* yyg = nullptr;
  const cuDoubleComplex* yzg = nullptr;
  if (active) {
    owner = owners[g];
    rx = pts[3u * g];
    ry = pts[3u * g + 1u];
    rz = pts[3u * g + 2u];
    pt_off[0] = rx - owner_shifted[3u * g];
    pt_off[1] = ry - owner_shifted[3u * g + 1u];
    pt_off[2] = rz - owner_shifted[3u * g + 2u];
    ug = u_dphi + g * nbf;
    yxg = yx + g * nbf;
    yyg = yy + g * nbf;
    yzg = yz + g * nbf;
  }

  constexpr std::uint32_t kMaxCart = 15u;
  cuDoubleComplex c1[kMaxCart];
  cuDoubleComplex c2x[kMaxCart];
  cuDoubleComplex c2y[kMaxCart];
  cuDoubleComplex c2z[kMaxCart];

  double sum_ao[3]{0.0, 0.0, 0.0};
  double local_s[9]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  const double m2w = -2.0 * wk;
  const unsigned active_mask = __ballot_sync(0xffffffffU, active);

  if (active_mask != 0U) {
    for (std::uint32_t s = 0; s < nshells; ++s) {
      const DeviceShellDesc sh = shells[s];
      double sh_g[3]{0.0, 0.0, 0.0};
      if (active) {
        const std::uint32_t ncart = sh.ncart;
        for (std::uint32_t c = 0; c < ncart; ++c) {
          c1[c] = make_z64(0.0, 0.0);
          c2x[c] = make_z64(0.0, 0.0);
          c2y[c] = make_z64(0.0, 0.0);
          c2z[c] = make_z64(0.0, 0.0);
        }
        const double* c2a = cart_to_ao + sh.cart_to_ao_begin;
        for (std::uint32_t a = 0; a < sh.ao_count; ++a) {
          const std::size_t mu = sh.ao_begin + a;
          // z_mu = conj(u_mu), y*_mu = conj(Y*_mu).
          const double zr = ug[mu].x, zi = -ug[mu].y;
          const double yxr = yxg[mu].x, yxi = -yxg[mu].y;
          const double yyr = yyg[mu].x, yyi = -yyg[mu].y;
          const double yzr = yzg[mu].x, yzi = -yzg[mu].y;

          const double w1r = m2w * (vr * zr + vgx * yxr + vgy * yyr + vgz * yzr);
          const double w1i = m2w * (vr * zi + vgx * yxi + vgy * yyi + vgz * yzi);
          const double w2xr = m2w * (vgx * zr + vt * yxr);
          const double w2xi = m2w * (vgx * zi + vt * yxi);
          const double w2yr = m2w * (vgy * zr + vt * yyr);
          const double w2yi = m2w * (vgy * zi + vt * yyi);
          const double w2zr = m2w * (vgz * zr + vt * yzr);
          const double w2zi = m2w * (vgz * zi + vt * yzi);

          const double* wrow = c2a + a * ncart;
          for (std::uint32_t c = 0; c < ncart; ++c) {
            const double w = wrow[c];
            if (w == 0.0) continue;
            c1[c].x += w * w1r;
            c1[c].y += w * w1i;
            c2x[c].x += w * w2xr;
            c2x[c].y += w * w2xi;
            c2y[c].x += w * w2yr;
            c2y[c].y += w * w2yi;
            c2z[c].x += w * w2zr;
            c2z[c].y += w * w2zi;
          }
        }

        double base_x, base_y, base_z;
        std::int32_t n0x = 0, n0y = 0, n0z = 0;
        min_image_disp_shift_dev(cell, rx, ry, rz, sh.center[0], sh.center[1], sh.center[2], base_x,
                                 base_y, base_z, n0x, n0y, n0z);

        for (std::uint32_t it = 0; it < ntrans; ++it) {
          const DeviceTrans tr = trans[it];
          if (tr.norm_sq > sh.tr_break_sq) break;
          const double dx = base_x - tr.x;
          const double dy = base_y - tr.y;
          const double dz = base_z - tr.z;
          const double r2 = dx * dx + dy * dy + dz * dz;
          if (r2 > sh.cutoff_radius_sq) continue;

          double r0 = 0.0, r1 = 0.0, r2d = 0.0;
          for (std::uint32_t ipr = 0; ipr < sh.prim_count; ++ipr) {
            const DevicePrim pr = prims[sh.prim_begin + ipr];
            const double e = pr.coefficient * ::exp(-pr.exponent * r2);
            const double m2a = -2.0 * pr.exponent;
            r0 += e;
            r1 += m2a * e;
            r2d += m2a * m2a * e;
          }
          if (r0 == 0.0 && r1 == 0.0 && r2d == 0.0) continue;

          const double theta = bloch_phase_theta_dev(
              kx, ky, kz, static_cast<double>(n0x) + static_cast<double>(tr.sx),
              static_cast<double>(n0y) + static_cast<double>(tr.sy),
              static_cast<double>(n0z) + static_cast<double>(tr.sz));
          double ph_im = 0.0, ph_re = 1.0;
          ::sincos(theta, &ph_im, &ph_re);

          double px[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          double py[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          double pz[6]{1.0, 0.0, 0.0, 0.0, 0.0, 0.0};
          for (std::uint32_t k = 1u; k <= sh.l; ++k) {
            px[k] = px[k - 1u] * dx;
            py[k] = py[k - 1u] * dy;
            pz[k] = pz[k - 1u] * dz;
          }

          double img_d[3]{0.0, 0.0, 0.0};
          for (std::uint32_t c = 0; c < ncart; ++c) {
            const DeviceCartExp lc = cart_exps[sh.cart_exp_begin + c];
            const std::uint32_t lx = lc.lx, ly = lc.ly, lz = lc.lz;
            const double p = px[lx] * py[ly] * pz[lz];
            const double p_x =
                (lx > 0u) ? static_cast<double>(lx) * px[lx - 1u] * py[ly] * pz[lz] : 0.0;
            const double p_y =
                (ly > 0u) ? static_cast<double>(ly) * px[lx] * py[ly - 1u] * pz[lz] : 0.0;
            const double p_z =
                (lz > 0u) ? static_cast<double>(lz) * px[lx] * py[ly] * pz[lz - 1u] : 0.0;
            const double p_xx =
                (lx > 1u) ? static_cast<double>(lx * (lx - 1u)) * px[lx - 2u] * py[ly] * pz[lz]
                          : 0.0;
            const double p_yy =
                (ly > 1u) ? static_cast<double>(ly * (ly - 1u)) * px[lx] * py[ly - 2u] * pz[lz]
                          : 0.0;
            const double p_zz =
                (lz > 1u) ? static_cast<double>(lz * (lz - 1u)) * px[lx] * py[ly] * pz[lz - 2u]
                          : 0.0;
            const double p_xy = (lx > 0u && ly > 0u) ? static_cast<double>(lx * ly) * px[lx - 1u] *
                                                           py[ly - 1u] * pz[lz]
                                                     : 0.0;
            const double p_xz = (lx > 0u && lz > 0u) ? static_cast<double>(lx * lz) * px[lx - 1u] *
                                                           py[ly] * pz[lz - 1u]
                                                     : 0.0;
            const double p_yz = (ly > 0u && lz > 0u) ? static_cast<double>(ly * lz) * px[lx] *
                                                           py[ly - 1u] * pz[lz - 1u]
                                                     : 0.0;

            const double v_gx = p_x * r0 + p * dx * r1;
            const double v_gy = p_y * r0 + p * dy * r1;
            const double v_gz = p_z * r0 + p * dz * r1;
            const double v_xx = p_xx * r0 + (2.0 * dx * p_x + p) * r1 + p * dx * dx * r2d;
            const double v_yy = p_yy * r0 + (2.0 * dy * p_y + p) * r1 + p * dy * dy * r2d;
            const double v_zz = p_zz * r0 + (2.0 * dz * p_z + p) * r1 + p * dz * dz * r2d;
            const double v_xy = p_xy * r0 + (dy * p_x + dx * p_y) * r1 + p * dx * dy * r2d;
            const double v_xz = p_xz * r0 + (dz * p_x + dx * p_z) * r1 + p * dx * dz * r2d;
            const double v_yz = p_yz * r0 + (dz * p_y + dy * p_z) * r1 + p * dy * dz * r2d;

            // Re(w * phase) = w.x * ph_re - w.y * ph_im
            const double w1 = c1[c].x * ph_re - c1[c].y * ph_im;
            const double w2x = c2x[c].x * ph_re - c2x[c].y * ph_im;
            const double w2y = c2y[c].x * ph_re - c2y[c].y * ph_im;
            const double w2z = c2z[c].x * ph_re - c2z[c].y * ph_im;
            img_d[0] += w1 * v_gx + w2x * v_xx + w2y * v_xy + w2z * v_xz;
            img_d[1] += w1 * v_gy + w2x * v_xy + w2y * v_yy + w2z * v_yz;
            img_d[2] += w1 * v_gz + w2x * v_xz + w2y * v_yz + w2z * v_zz;
          }

          if (compute_forces) {
            sh_g[0] += img_d[0];
            sh_g[1] += img_d[1];
            sh_g[2] += img_d[2];
          }
          if (compute_stress) {
            const double r_rel[3]{pt_off[0] - dx, pt_off[1] - dy, pt_off[2] - dz};
            for (int a = 0; a < 3; ++a) {
              for (int b = 0; b < 3; ++b) {
                local_s[3 * a + b] += img_d[a] * r_rel[b];
              }
            }
          }
        }
      }

      if (compute_forces) {
        sum_ao[0] += sh_g[0];
        sum_ao[1] += sh_g[1];
        sum_ao[2] += sh_g[2];
        if (__any_sync(0xffffffffU, sh_g[0] != 0.0 || sh_g[1] != 0.0 || sh_g[2] != 0.0)) {
          const double wg0 = warp_reduce_sum_dev(sh_g[0]);
          const double wg1 = warp_reduce_sum_dev(sh_g[1]);
          const double wg2 = warp_reduce_sum_dev(sh_g[2]);
          if (lane == 0) {
            atomicAdd(d_grad + 3u * sh.atom_index, wg0);
            atomicAdd(d_grad + 3u * sh.atom_index + 1u, wg1);
            atomicAdd(d_grad + 3u * sh.atom_index + 2u, wg2);
          }
        }
      }
    }

    if (compute_forces) {
      warp_add_owner_grad_dev(d_grad, owner, active, active_mask, -sum_ao[0], -sum_ao[1],
                              -sum_ao[2]);
    }
  }

  if (compute_stress) {
    block_add_stress_dev(d_stress, smem_stress, local_s);
  }
}

/** Convert row-major Hermitian matrix H[i*n+j] = H_{ij} <-> column-major
 * Hermitian matrix H_col[j*n+i] = H_{ij} = conj(H_{ji}). */
std::vector<cuDoubleComplex> hermitian_row_to_col(
    const std::vector<std::complex<double>>& row_mat) {
  std::vector<cuDoubleComplex> out(row_mat.size());
  for (std::size_t i = 0; i < row_mat.size(); ++i) {
    out[i] = make_z64(row_mat[i].real(), -row_mat[i].imag());
  }
  return out;
}

std::vector<std::complex<double>> hermitian_col_to_row(
    const std::vector<cuDoubleComplex>& col_mat) {
  std::vector<std::complex<double>> out(col_mat.size());
  for (std::size_t i = 0; i < col_mat.size(); ++i) {
    out[i] = {col_mat[i].x, -col_mat[i].y};
  }
  return out;
}

__global__ void axpy_real_kernel(double* y, const double* x, double alpha, std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) y[idx] += alpha * x[idx];
}

__global__ void axpy_complex_kernel(cuDoubleComplex* y, const cuDoubleComplex* x, double alpha,
                                    std::size_t n) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    y[idx].x += alpha * x[idx].x;
    y[idx].y += alpha * x[idx].y;
  }
}

double trace_hermitian_col(const std::vector<cuDoubleComplex>& a_col,
                           const std::vector<cuDoubleComplex>& b_col) noexcept {
  // For Hermitian A, B: Tr(A B) = sum_{i,j} A_{ij} B_{ji} = sum_{i,j} A_{ij} conj(B_{ij})
  // = sum_k (A_k.re * B_k.re + A_k.im * B_k.im).
  double sum = 0.0;
  for (std::size_t i = 0; i < a_col.size(); ++i) {
    sum += a_col[i].x * b_col[i].x + a_col[i].y * b_col[i].y;
  }
  return sum;
}

/** Accumulate per-block XC energy and electron-count partial sums into two
 * device scalars so grid-tile loops avoid per-tile blocking D2H transfers. */
__global__ void accumulate_block_exc_nel_kernel(const double* block_exc, const double* block_nel,
                                                int count, double* accum_out) {
  __shared__ double sh_exc[256];
  __shared__ double sh_nel[256];
  const int tid = threadIdx.x;
  double local_exc = 0.0;
  double local_nel = 0.0;
  for (int i = tid; i < count; i += blockDim.x) {
    local_exc += block_exc[i];
    local_nel += block_nel[i];
  }
  sh_exc[tid] = local_exc;
  sh_nel[tid] = local_nel;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      sh_exc[tid] += sh_exc[tid + stride];
      sh_nel[tid] += sh_nel[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    accum_out[0] += sh_exc[0];
    accum_out[1] += sh_nel[0];
  }
}

/** Complex matrix product C = A * B ([n x n] * [n x n]) via split real/imag BLAS3 cpu_gemm. */
void complex_square_gemm_host(const std::vector<std::complex<double>>& a,
                              const std::vector<std::complex<double>>& b, std::size_t n,
                              std::vector<std::complex<double>>& c) {
  const std::size_t nn = n * n;
  c.assign(nn, {0.0, 0.0});
  if (n == 0u) return;
  std::vector<double> ar(nn), ai(nn), br(nn), bi(nn), cr(nn, 0.0), ci(nn, 0.0);
  for (std::size_t i = 0; i < nn; ++i) {
    ar[i] = a[i].real();
    ai[i] = a[i].imag();
    br[i] = b[i].real();
    bi[i] = b[i].imag();
  }
  tensor::cpu_gemm('N', 'N', n, n, n, ar.data(), br.data(), cr.data(), 1.0, 0.0);
  tensor::cpu_gemm('N', 'N', n, n, n, ai.data(), bi.data(), cr.data(), -1.0, 1.0);
  tensor::cpu_gemm('N', 'N', n, n, n, ar.data(), bi.data(), ci.data(), 1.0, 0.0);
  tensor::cpu_gemm('N', 'N', n, n, n, ai.data(), br.data(), ci.data(), 1.0, 1.0);
  for (std::size_t i = 0; i < nn; ++i) c[i] = {cr[i], ci[i]};
}

/** Compute complex Pulay commutator residual E = F D S - S D F in row-major
 * form and append real/imag entries weighted by sqrt(wk) into flat_err. */
double append_commutator_residual_kpoint(const std::vector<std::complex<double>>& f_row,
                                         const std::vector<std::complex<double>>& s_row,
                                         const std::vector<std::complex<double>>& d_row,
                                         std::size_t nbf, double wk,
                                         std::vector<double>& flat_err) {
  std::vector<std::complex<double>> ds;
  std::vector<std::complex<double>> fds;
  complex_square_gemm_host(d_row, s_row, nbf, ds);
  complex_square_gemm_host(f_row, ds, nbf, fds);
  // Since F, D, S are Hermitian, (S D F)_{ij} = conj((F D S)_{ji}).
  const double sw = std::sqrt(wk);
  double norm_sq = 0.0;
  for (std::size_t i = 0; i < nbf; ++i) {
    for (std::size_t j = 0; j < nbf; ++j) {
      const auto e = fds[i * nbf + j] - std::conj(fds[j * nbf + i]);
      flat_err.push_back(sw * e.real());
      flat_err.push_back(sw * e.imag());
      norm_sq += wk * std::norm(e);
    }
  }
  return norm_sq;
}

/** Complex FP64 GEMM via cublasGemmEx (pinned NVIDIA wheel host ABI). */
inline cublasStatus_t zgemm_cuda(cublasHandle_t handle, cublasOperation_t transa,
                                 cublasOperation_t transb, int m, int n, int k,
                                 const cuDoubleComplex* alpha, const cuDoubleComplex* a, int lda,
                                 const cuDoubleComplex* b, int ldb, const cuDoubleComplex* beta,
                                 cuDoubleComplex* c, int ldc) {
  return cublasGemmEx(handle, transa, transb, m, n, k, alpha, a, CUDA_C_64F, lda, b, CUDA_C_64F,
                      ldb, beta, c, CUDA_C_64F, ldc, CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
}

/** Diagonalize canonical complex Hermitian Roothaan equations on GPU for one k-point
 * (all matrices stored in true column-major layout), leaving C(k) in d_cmat_col and eps in d_eps.
 */
bool diagonalize_canonical_roothaan_kpoint_cuda(
    cublasHandle_t cublas, cusolverDnHandle_t cusolver, cusolverDnParams_t cusolver_params,
    const cuDoubleComplex* d_fock_col, const cuDoubleComplex* d_xmat_col, std::size_t nbf,
    std::size_t nmo, cuDoubleComplex* d_temp_nbf_nmo, cuDoubleComplex* d_fprime_col, double* d_eps,
    cuDoubleComplex* d_cmat_col, char* d_heevd_work, std::size_t heevd_dbytes, char* h_heevd_work,
    std::size_t heevd_hbytes, int* d_info, std::string& error) {
  const cuDoubleComplex one = make_z64(1.0, 0.0);
  const cuDoubleComplex zero = make_z64(0.0, 0.0);
  const int nbf_i = static_cast<int>(nbf);
  const int nmo_i = static_cast<int>(nmo);

  // T = F * X [nbf x nmo]
  if (zgemm_cuda(cublas, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, nmo_i, nbf_i, &one, d_fock_col, nbf_i,
                 d_xmat_col, nbf_i, &zero, d_temp_nbf_nmo, nbf_i) != CUBLAS_STATUS_SUCCESS) {
    error = "cuBLAS F(k)*X(k) failed in periodic k-point CUDA";
    return false;
  }
  // F' = X^dagger * T [nmo x nmo]
  if (zgemm_cuda(cublas, CUBLAS_OP_C, CUBLAS_OP_N, nmo_i, nmo_i, nbf_i, &one, d_xmat_col, nbf_i,
                 d_temp_nbf_nmo, nbf_i, &zero, d_fprime_col, nmo_i) != CUBLAS_STATUS_SUCCESS) {
    error = "cuBLAS X(k)^dagger*F(k)*X(k) failed in periodic k-point CUDA";
    return false;
  }
  if (cusolverDnXsyevd(cusolver, cusolver_params, CUSOLVER_EIG_MODE_VECTOR, CUBLAS_FILL_MODE_LOWER,
                       static_cast<std::int64_t>(nmo), CUDA_C_64F, d_fprime_col,
                       static_cast<std::int64_t>(nmo), CUDA_R_64F, d_eps, CUDA_C_64F, d_heevd_work,
                       heevd_dbytes, h_heevd_work, heevd_hbytes,
                       d_info) != CUSOLVER_STATUS_SUCCESS) {
    error = "cuSOLVER cusolverDnXsyevd failed in periodic k-point CUDA";
    return false;
  }
  int host_info = 0;
  if (cudaMemcpy(&host_info, d_info, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess ||
      host_info != 0) {
    error =
        "cuSOLVER complex Hermitian eigensolver returned non-zero info in periodic k-point CUDA";
    return false;
  }
  // C = X * C' [nbf x nmo]
  if (zgemm_cuda(cublas, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, nmo_i, nmo_i, &one, d_xmat_col, nbf_i,
                 d_fprime_col, nmo_i, &zero, d_cmat_col, nbf_i) != CUBLAS_STATUS_SUCCESS) {
    error = "cuBLAS back-transform C(k) = X(k) C'(k) failed in periodic k-point CUDA";
    return false;
  }
  return true;
}

/** Solve canonical complex Hermitian Roothaan equations on GPU for one k-point
 * (all matrices stored in true column-major layout). */
bool solve_canonical_roothaan_kpoint_cuda(
    cublasHandle_t cublas, cusolverDnHandle_t cusolver, cusolverDnParams_t cusolver_params,
    const cuDoubleComplex* d_fock_col, const cuDoubleComplex* d_xmat_col, std::size_t nbf,
    std::size_t nmo, std::size_t nocc, cuDoubleComplex* d_temp_nbf_nmo,
    cuDoubleComplex* d_fprime_col, double* d_eps, cuDoubleComplex* d_cmat_col,
    cuDoubleComplex* d_density_col, char* d_heevd_work, std::size_t heevd_dbytes,
    char* h_heevd_work, std::size_t heevd_hbytes, int* d_info, std::string& error) {
  if (!diagonalize_canonical_roothaan_kpoint_cuda(
          cublas, cusolver, cusolver_params, d_fock_col, d_xmat_col, nbf, nmo, d_temp_nbf_nmo,
          d_fprime_col, d_eps, d_cmat_col, d_heevd_work, heevd_dbytes, h_heevd_work, heevd_hbytes,
          d_info, error)) {
    return false;
  }
  const cuDoubleComplex zero = make_z64(0.0, 0.0);
  const cuDoubleComplex two = make_z64(2.0, 0.0);
  const int nbf_i = static_cast<int>(nbf);
  const int nocc_i = static_cast<int>(nocc);
  // D = 2 * C_occ * C_occ^dagger [nbf x nbf]
  if (zgemm_cuda(cublas, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, nocc_i, &two, d_cmat_col, nbf_i,
                 d_cmat_col, nbf_i, &zero, d_density_col, nbf_i) != CUBLAS_STATUS_SUCCESS) {
    error = "cuBLAS complex density build D(k) failed in periodic k-point CUDA";
    return false;
  }
  return true;
}

/** Solve canonical complex Hermitian Roothaan equations on GPU for a single spin channel
 * (occupation factor 1.0 per occupied spin-orbital; cleanly zeroes D when nocc_spin == 0). */
bool solve_canonical_roothaan_spin_kpoint_cuda(
    cublasHandle_t cublas, cusolverDnHandle_t cusolver, cusolverDnParams_t cusolver_params,
    const cuDoubleComplex* d_fock_col, const cuDoubleComplex* d_xmat_col, std::size_t nbf,
    std::size_t nmo, std::size_t nocc_spin, cuDoubleComplex* d_temp_nbf_nmo,
    cuDoubleComplex* d_fprime_col, double* d_eps, cuDoubleComplex* d_cmat_col,
    cuDoubleComplex* d_density_col, char* d_heevd_work, std::size_t heevd_dbytes,
    char* h_heevd_work, std::size_t heevd_hbytes, int* d_info, std::string& error) {
  if (!diagonalize_canonical_roothaan_kpoint_cuda(
          cublas, cusolver, cusolver_params, d_fock_col, d_xmat_col, nbf, nmo, d_temp_nbf_nmo,
          d_fprime_col, d_eps, d_cmat_col, d_heevd_work, heevd_dbytes, h_heevd_work, heevd_hbytes,
          d_info, error)) {
    return false;
  }
  if (nocc_spin == 0u) {
    if (cudaMemset(d_density_col, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess) {
      error = "cudaMemset zero spin density failed in periodic k-point UKS CUDA";
      return false;
    }
    return true;
  }
  const cuDoubleComplex zero = make_z64(0.0, 0.0);
  const cuDoubleComplex one = make_z64(1.0, 0.0);
  const int nbf_i = static_cast<int>(nbf);
  const int nocc_i = static_cast<int>(nocc_spin);
  if (zgemm_cuda(cublas, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, nocc_i, &one, d_cmat_col, nbf_i,
                 d_cmat_col, nbf_i, &zero, d_density_col, nbf_i) != CUBLAS_STATUS_SUCCESS) {
    error = "cuBLAS complex spin density build D_sigma(k) failed in periodic k-point UKS CUDA";
    return false;
  }
  return true;
}

bool run_periodic_kpoints_rks_cuda_impl(const core::System& orbital_system,
                                        const core::System* aux_ptr, const core::PeriodicCell& cell,
                                        const PeriodicRksOptions& options,
                                        PeriodicRksResult& result, std::string& error) {
  std::vector<core::PeriodicKPoint> kpoints = orbital_system.periodic.kpoints;
  if (kpoints.empty()) {
    kpoints.push_back({{0.0, 0.0, 0.0}, 1.0});
  }
  const std::size_t nk = kpoints.size();
  double weight_sum = 0.0;
  for (const auto& kp : kpoints) weight_sum += kp.weight;
  if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
    error = "periodic k-point weights must have a strictly positive finite sum";
    return false;
  }
  for (auto& kp : kpoints) kp.weight /= weight_sum;
  const int xc_func = static_cast<int>(options.xc_functional);
  const bool is_program = (options.xc_functional == PeriodicXcFunctional::Program);
  const CudaXcPointProgram* cuda_program = nullptr;
  if (is_program) {
    cuda_program = generated::automatic_cuda_point_entry(options.cuda_functional_code);
    if (cuda_program == nullptr || cuda_program->launch_stationary == nullptr) {
      error = "periodic CUDA Program XC functional has no qualified CUDA stationary point program";
      return false;
    }
  }
  const bool is_r2scan = (options.xc_functional == PeriodicXcFunctional::R2scan) ||
                         (is_program && (cuda_program->ingredient_mask & 8u) != 0u);
  const bool is_pbe0 = (options.xc_functional == PeriodicXcFunctional::Pbe0) ||
                       (is_program && options.exact_exchange_fraction > 0.0);
  const bool is_hse06 = (options.xc_functional == PeriodicXcFunctional::Hse06);
  const bool has_exx = is_pbe0 || is_hse06;
  const double ax = is_program ? options.exact_exchange_fraction : (has_exx ? 0.25 : 0.0);
  std::array<std::size_t, 3> pbe0_kmesh{1u, 1u, 1u};
  if (is_pbe0) {
    if (!integrals::infer_uniform_kpoint_mesh(kpoints, pbe0_kmesh, error)) return false;
  }

  integrals::PeriodicGaussianOptions gopt;
  gopt.screening_tolerance = options.screening_tolerance;
  gopt.ewald_eta_override = options.ewald_eta_override;
  gopt.df_omega_override = options.df_omega_override;
  gopt.df_metric_threshold = options.df_metric_threshold;
  gopt.df_memory_budget_bytes = options.df_memory_budget_bytes;

  integrals::PeriodicOneElectronKPoints one_e;
  if (!integrals::build_periodic_one_electron_kpoints(cell, orbital_system, kpoints, gopt, one_e,
                                                      error)) {
    return false;
  }
  const std::size_t nbf = one_e.nbf;
  const bool is_smeared = (options.occupation_scheme != core::PeriodicOccupationScheme::Fixed);
  const std::size_t nocc = static_cast<std::size_t>(orbital_system.electron_count / 2);
  const double target_nelec = static_cast<double>(orbital_system.electron_count);
  std::vector<double> k_weights(nk, 0.0);
  for (std::size_t m = 0; m < nk; ++m) k_weights[m] = kpoints[m].weight;

  integrals::PeriodicRsGdfKPoints df;
  if (!integrals::build_periodic_rs_gdf_kpoints(cell, orbital_system, *aux_ptr, kpoints,
                                                one_e.overlap_k, gopt, df, error)) {
    return false;
  }
  double madelung_const = 0.0;
  std::array<double, 9> d_madelung_d_eps{};
  integrals::PeriodicRsGdfKPointsExchange exx_df;
  integrals::PeriodicGaussianOptions gopt_exx = gopt;
  if (is_hse06) gopt_exx.exchange_sr_omega = options.exchange_sr_omega;
  if (has_exx) {
    if (is_pbe0 &&
        !integrals::evaluate_periodic_madelung_constant(
            cell, pbe0_kmesh, options.ewald_eta_override, options.screening_tolerance,
            madelung_const, options.compute_stress ? &d_madelung_d_eps : nullptr, error)) {
      return false;
    }
    if (!integrals::build_periodic_rs_gdf_kpoints_exchange(
            cell, orbital_system, *aux_ptr, kpoints, one_e.overlap_k, gopt_exx, exx_df, error)) {
      return false;
    }
  }

  detail::PeriodicUnitCellGrid grid;
  if (!detail::build_periodic_becke_grid(cell, orbital_system, options.grid_spec,
                                         options.grid_level, grid, error)) {
    return false;
  }

  std::size_t grid_nbf = 0;
  const auto grid_shells =
      detail::prepare_periodic_grid_shells(orbital_system, options.screening_tolerance, grid_nbf);
  double max_shell_r = 0.0;
  for (const auto& s : grid_shells) {
    if (s.l > 4u || s.cart_components.size() > 15u) {
      error = "periodic k-point CUDA currently supports orbital shells through g (l <= 4)";
      return false;
    }
    max_shell_r = std::max(max_shell_r, std::sqrt(s.cutoff_radius_sq));
  }
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> ao_trans;
  if (!cell.enumerate_lattice_translations(max_shell_r + half_diag, core::kDefaultMaxLatticeImages,
                                           true, ao_trans, error)) {
    return false;
  }
  std::sort(ao_trans.begin(), ao_trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });

  DeviceCellData dev_cell{};
  const auto& lat = cell.lattice();
  const auto& inv_lat = cell.inverse_lattice();
  for (int k = 0; k < 9; ++k) {
    dev_cell.lattice[k] = lat[static_cast<std::size_t>(k)];
    dev_cell.inv_lattice[k] = inv_lat[static_cast<std::size_t>(k)];
  }
  dev_cell.half_diag = half_diag;

  std::vector<DeviceShellDesc> h_shells;
  std::vector<DevicePrim> h_prims;
  std::vector<DeviceCartExp> h_cart_exps;
  std::vector<double> h_cart_to_ao;
  h_shells.reserve(grid_shells.size());
  for (const auto& sh : grid_shells) {
    DeviceShellDesc ds{};
    ds.atom_index = static_cast<std::uint32_t>(sh.atom_index);
    ds.ao_begin = static_cast<std::uint32_t>(sh.ao_begin);
    ds.ao_count = static_cast<std::uint32_t>(sh.ao_count);
    ds.l = static_cast<std::uint32_t>(sh.l);
    ds.ncart = static_cast<std::uint32_t>(sh.cart_components.size());
    ds.prim_begin = static_cast<std::uint32_t>(h_prims.size());
    ds.prim_count = static_cast<std::uint32_t>(sh.primitives.size());
    ds.cart_exp_begin = static_cast<std::uint32_t>(h_cart_exps.size());
    ds.cart_to_ao_begin = static_cast<std::uint32_t>(h_cart_to_ao.size());
    ds.cutoff_radius_sq = sh.cutoff_radius_sq;
    const double r_break = std::sqrt(sh.cutoff_radius_sq) + half_diag;
    ds.tr_break_sq = r_break * r_break;
    ds.center[0] = sh.center[0];
    ds.center[1] = sh.center[1];
    ds.center[2] = sh.center[2];
    for (const auto& pr : sh.primitives) h_prims.push_back({pr.exponent, pr.coefficient});
    for (const auto& lc : sh.cart_components) {
      h_cart_exps.push_back({static_cast<std::uint8_t>(lc[0]), static_cast<std::uint8_t>(lc[1]),
                             static_cast<std::uint8_t>(lc[2]), 0u});
    }
    h_cart_to_ao.insert(h_cart_to_ao.end(), sh.cart_to_ao.begin(), sh.cart_to_ao.end());
    h_shells.push_back(ds);
  }
  std::vector<DeviceTrans> h_trans;
  h_trans.reserve(ao_trans.size());
  for (const auto& tr : ao_trans) {
    h_trans.push_back({tr.vector[0], tr.vector[1], tr.vector[2], tr.norm_squared, tr.shift[0],
                       tr.shift[1], tr.shift[2], 0});
  }

  CublasGuard cublas;
  CusolverGuard cusolver;
  if (!cublas.create(error) || !cusolver.create(error)) return false;

  // Query 64-bit cuSOLVER Xsyevd (complex Hermitian) workspace for max dimension nbf.
  const int nbf_i = static_cast<int>(nbf);
  DeviceBuffer<cuDoubleComplex> d_eig_mat;
  DeviceBuffer<char> d_heevd_work;
  DeviceBuffer<double> d_eig_vals;
  DeviceBuffer<int> d_info;
  if (!d_eig_mat.allocate(nbf * nbf, error) || !d_eig_vals.allocate(nbf, error) ||
      !d_info.allocate(1u, error)) {
    return false;
  }
  std::size_t heevd_dbytes = 0u;
  std::size_t heevd_hbytes = 0u;
  if (cusolverDnXsyevd_bufferSize(cusolver.handle, cusolver.params, CUSOLVER_EIG_MODE_VECTOR,
                                  CUBLAS_FILL_MODE_LOWER, static_cast<std::int64_t>(nbf),
                                  CUDA_C_64F, d_eig_mat.ptr, static_cast<std::int64_t>(nbf),
                                  CUDA_R_64F, d_eig_vals.ptr, CUDA_C_64F, &heevd_dbytes,
                                  &heevd_hbytes) != CUSOLVER_STATUS_SUCCESS) {
    error = "cusolverDnXsyevd_bufferSize failed in periodic k-point CUDA";
    return false;
  }
  if (!d_heevd_work.allocate(std::max<std::size_t>(1u, heevd_dbytes), error)) {
    return false;
  }
  std::vector<char> h_heevd_work(std::max<std::size_t>(1u, heevd_hbytes), 0);

  // Build per-k canonical orthogonalizers X(k) [nbf x nmo_k] (column-major) on GPU.
  std::vector<std::size_t> nmo_k(nk, 0u);
  std::vector<DeviceBuffer<cuDoubleComplex>> d_xmat_k(nk);
  std::vector<DeviceBuffer<cuDoubleComplex>> d_hcore_k(nk);
  std::vector<std::vector<cuDoubleComplex>> h_hcore_col_k(nk);
  std::vector<std::vector<cuDoubleComplex>> h_kin_col_k(nk);
  std::vector<std::vector<cuDoubleComplex>> h_nuc_col_k(nk);
  std::vector<cuDoubleComplex> eig_host(nbf * nbf);
  std::vector<double> evals_host(nbf);
  std::size_t min_nmo = nbf;

  for (std::size_t m = 0; m < nk; ++m) {
    const auto s_col = hermitian_row_to_col(one_e.overlap_k[m]);
    if (!d_eig_mat.upload(s_col.data(), s_col.size(), error)) return false;
    if (cusolverDnXsyevd(cusolver.handle, cusolver.params, CUSOLVER_EIG_MODE_VECTOR,
                         CUBLAS_FILL_MODE_LOWER, static_cast<std::int64_t>(nbf), CUDA_C_64F,
                         d_eig_mat.ptr, static_cast<std::int64_t>(nbf), CUDA_R_64F, d_eig_vals.ptr,
                         CUDA_C_64F, d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(),
                         heevd_hbytes, d_info.ptr) != CUSOLVER_STATUS_SUCCESS) {
      error = "cuSOLVER overlap diagonalization failed in periodic k-point CUDA";
      return false;
    }
    int host_info = 0;
    if (!d_info.download(&host_info, 1u, error) || host_info != 0) {
      error = "cuSOLVER overlap eigensolver returned non-zero info in periodic k-point CUDA";
      return false;
    }
    if (!d_eig_mat.download(eig_host.data(), eig_host.size(), error) ||
        !d_eig_vals.download(evals_host.data(), evals_host.size(), error)) {
      return false;
    }
    const double overlap_threshold = std::max(options.overlap_lindep_threshold, 1.0e-12);
    std::vector<std::size_t> kept;
    kept.reserve(nbf);
    for (std::size_t j = 0; j < nbf; ++j) {
      if (!std::isfinite(evals_host[j])) {
        error =
            "cuSOLVER overlap eigensolver produced nonfinite eigenvalue in periodic k-point CUDA";
        return false;
      }
      if (evals_host[j] > overlap_threshold) kept.push_back(j);
    }
    if (kept.empty() || (!is_smeared && kept.size() < nocc)) {
      error = "periodic k-point basis has fewer linearly independent orbitals than occupied pairs";
      return false;
    }
    nmo_k[m] = kept.size();
    min_nmo = std::min(min_nmo, kept.size());
    std::vector<cuDoubleComplex> x_col(nbf * kept.size());
    for (std::size_t r = 0; r < kept.size(); ++r) {
      const std::size_t col = kept[r];
      const double inv_sqrt = 1.0 / std::sqrt(evals_host[col]);
      for (std::size_t i = 0; i < nbf; ++i) {
        const auto u = eig_host[col * nbf + i];
        x_col[r * nbf + i] = make_z64(u.x * inv_sqrt, u.y * inv_sqrt);
      }
    }
    if (!d_xmat_k[m].upload(x_col.data(), x_col.size(), error)) return false;

    h_kin_col_k[m] = hermitian_row_to_col(one_e.kinetic_k[m]);
    h_nuc_col_k[m] = hermitian_row_to_col(one_e.nuclear_k[m]);
    h_hcore_col_k[m].resize(nbf * nbf);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      h_hcore_col_k[m][i] = make_z64(h_kin_col_k[m][i].x + h_nuc_col_k[m][i].x,
                                     h_kin_col_k[m][i].y + h_nuc_col_k[m][i].y);
    }
    if (!d_hcore_k[m].upload(h_hcore_col_k[m].data(), h_hcore_col_k[m].size(), error)) return false;
  }

  // Upload RS-GDF L_re(k), L_im(k) and periodic grid/shell descriptors.
  std::vector<DeviceBuffer<double>> d_L_re(nk), d_L_im(nk);
  for (std::size_t m = 0; m < nk; ++m) {
    if (!d_L_re[m].upload(df.three_center_fit_re[m].data(), df.three_center_fit_re[m].size(),
                          error) ||
        !d_L_im[m].upload(df.three_center_fit_im[m].data(), df.three_center_fit_im[m].size(),
                          error)) {
      return false;
    }
  }
  DeviceBuffer<double> d_points, d_weights, d_cart_to_ao;
  DeviceBuffer<DeviceShellDesc> d_shells;
  DeviceBuffer<DevicePrim> d_prims;
  DeviceBuffer<DeviceCartExp> d_cart_exps;
  DeviceBuffer<DeviceTrans> d_trans;
  if (!d_points.upload(grid.points.data(), grid.points.size(), error) ||
      !d_weights.upload(grid.weights.data(), grid.weights.size(), error) ||
      !d_cart_to_ao.upload(h_cart_to_ao.data(), h_cart_to_ao.size(), error) ||
      !d_shells.upload(h_shells.data(), h_shells.size(), error) ||
      !d_prims.upload(h_prims.data(), h_prims.size(), error) ||
      !d_cart_exps.upload(h_cart_exps.data(), h_cart_exps.size(), error) ||
      !d_trans.upload(h_trans.data(), h_trans.size(), error)) {
    return false;
  }

  const std::size_t npts = grid.size();
  const std::size_t xc_tile_cap = std::min(npts, kCudaXcTilePoints);

  // Allocate mandatory per-k SCF matrices and bounded XC/DF workspaces BEFORE
  // the optional full-grid AO cache so caching can never starve required buffers.
  std::vector<DeviceBuffer<cuDoubleComplex>> d_density_k(nk), d_fock_k(nk), d_j_k(nk), d_vxc_k(nk);
  std::vector<DeviceBuffer<cuDoubleComplex>> d_k_k, d_overlap_k, d_m_exx_pair;
  DeviceBuffer<cuDoubleComplex> d_exx_tbuf;
  std::size_t max_exx_rank = 0;
  for (std::size_t m = 0; m < nk; ++m) {
    if (!d_density_k[m].allocate(nbf * nbf, error) || !d_fock_k[m].allocate(nbf * nbf, error) ||
        !d_j_k[m].allocate(nbf * nbf, error) || !d_vxc_k[m].allocate(nbf * nbf, error)) {
      return false;
    }
  }
  if (has_exx) {
    d_k_k.resize(nk);
    d_overlap_k.resize(nk);
    for (std::size_t m = 0; m < nk; ++m) {
      const auto s_col = hermitian_row_to_col(one_e.overlap_k[m]);
      if (!d_k_k[m].allocate(nbf * nbf, error) ||
          !d_overlap_k[m].upload(s_col.data(), s_col.size(), error)) {
        return false;
      }
    }
    for (const auto& qb : exx_df.q_blocks) max_exx_rank = std::max(max_exx_rank, qb.rank);
    if (max_exx_rank > 0u) {
      if (!d_exx_tbuf.allocate(nbf * max_exx_rank * nbf, error)) return false;
    }
    d_m_exx_pair.resize(nk * nk);
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t n = 0; n < nk; ++n) {
        const std::size_t pidx = m * nk + n;
        const std::size_t rank = exx_df.q_blocks[exx_df.pair_to_q[pidx]].rank;
        if (rank == 0u) continue;
        // Upload M_col[row=lam, col=mu*rank+r] = conj(L^r_{mu, lam}).
        const std::size_t elems = nbf * rank * nbf;
        std::vector<cuDoubleComplex> m_host(elems);
        const double* lr = exx_df.l_pair_re[pidx].data();
        const double* li = exx_df.l_pair_im[pidx].data();
        for (std::size_t i = 0; i < elems; ++i) {
          m_host[i] = make_z64(lr[i], -li[i]);
        }
        if (!d_m_exx_pair[pidx].upload(m_host.data(), elems, error)) return false;
      }
    }
  }
  DeviceBuffer<cuDoubleComplex> d_temp_nbf_nmo, d_fprime, d_cmat, d_vxc_tmp;
  DeviceBuffer<cuDoubleComplex> d_u_dphi, d_yx, d_yy, d_yz, d_amat;
  DeviceBuffer<double> d_rho_buf, d_grx_buf, d_gry_buf, d_grz_buf, d_tau_buf, d_xc_derivs;
  DeviceBuffer<double> d_d_re, d_d_im, d_q, d_j_re, d_j_im;
  DeviceBuffer<double> d_block_exc, d_block_nel, d_exc_nel_accum;
  DeviceBuffer<double> d_prog_features;
  DeviceBuffer<DevicePointValue> d_prog_vals;
  DeviceBuffer<int> d_xc_err;
  const std::size_t max_xc_blocks = (xc_tile_cap + kXcBlockThreads - 1u) / kXcBlockThreads;
  if (!d_temp_nbf_nmo.allocate(nbf * nbf, error) || !d_fprime.allocate(nbf * nbf, error) ||
      !d_cmat.allocate(nbf * nbf, error) || !d_vxc_tmp.allocate(nbf * nbf, error) ||
      !d_u_dphi.allocate(xc_tile_cap * nbf, error) ||
      !d_yx.allocate(
          (is_r2scan || options.compute_forces || options.compute_stress) ? xc_tile_cap * nbf : 1u,
          error) ||
      !d_yy.allocate(
          (is_r2scan || options.compute_forces || options.compute_stress) ? xc_tile_cap * nbf : 1u,
          error) ||
      !d_yz.allocate(
          (is_r2scan || options.compute_forces || options.compute_stress) ? xc_tile_cap * nbf : 1u,
          error) ||
      !d_amat.allocate(xc_tile_cap * nbf, error) || !d_rho_buf.allocate(xc_tile_cap, error) ||
      !d_grx_buf.allocate(xc_tile_cap, error) || !d_gry_buf.allocate(xc_tile_cap, error) ||
      !d_grz_buf.allocate(xc_tile_cap, error) || !d_tau_buf.allocate(xc_tile_cap, error) ||
      !d_xc_derivs.allocate(6u * xc_tile_cap, error) ||
      !d_prog_features.allocate(cuda_program ? 10u * xc_tile_cap : 1u, error) ||
      !d_prog_vals.allocate(cuda_program ? xc_tile_cap : 1u, error) ||
      !d_d_re.allocate(df.nbf_pair, error) || !d_d_im.allocate(df.nbf_pair, error) ||
      !d_q.allocate(std::max<std::size_t>(1u, df.metric_rank), error) ||
      !d_j_re.allocate(df.nbf_pair, error) || !d_j_im.allocate(df.nbf_pair, error) ||
      !d_block_exc.allocate(std::max<std::size_t>(1u, max_xc_blocks), error) ||
      !d_block_nel.allocate(std::max<std::size_t>(1u, max_xc_blocks), error) ||
      !d_exc_nel_accum.allocate(2u, error) || !d_xc_err.allocate(1u, error)) {
    return false;
  }

  // Allocate mandatory smearing workspaces BEFORE the optional full-grid AO cache
  // so optional caching can never starve required smeared-occupation buffers.
  std::vector<DeviceBuffer<cuDoubleComplex>> d_cmat_k;
  DeviceBuffer<cuDoubleComplex> d_cmat_scaled;
  DeviceBuffer<double> d_occ_weights;
  std::vector<std::vector<double>> eps_k(nk);
  detail::PeriodicSmearedOccupationResult smeared_occ;
  double current_entropy = 0.0;
  double current_fermi = 0.0;
  if (is_smeared) {
    double total_mo_cap = 0.0;
    d_cmat_k.resize(nk);
    for (std::size_t m = 0; m < nk; ++m) {
      total_mo_cap += 2.0 * k_weights[m] * static_cast<double>(nmo_k[m]);
      eps_k[m].resize(nmo_k[m], 0.0);
      if (!d_cmat_k[m].allocate(nbf * nmo_k[m], error)) return false;
    }
    if (target_nelec > total_mo_cap + 1.0e-12) {
      error =
          "periodic k-point basis has fewer linearly independent orbitals than required for target "
          "electron count";
      return false;
    }
    if (!d_cmat_scaled.allocate(nbf * nbf, error) || !d_occ_weights.allocate(nbf, error)) {
      return false;
    }
  }

  // Optional full-grid complex Bloch AO cache with automatic tile-streaming fallback.
  const std::size_t ao_bytes_per_pt = 4u * nk * nbf * sizeof(cuDoubleComplex);
  bool cache_ao_on_device =
      (npts > 0u && ao_bytes_per_pt > 0u && npts <= kMaxDeviceAoCacheBytes / ao_bytes_per_pt);
  DeviceBuffer<cuDoubleComplex> d_phi, d_gx, d_gy, d_gz;
  if (cache_ao_on_device) {
    std::string cache_err;
    if (!d_phi.allocate(nk * npts * nbf, cache_err) || !d_gx.allocate(nk * npts * nbf, cache_err) ||
        !d_gy.allocate(nk * npts * nbf, cache_err) || !d_gz.allocate(nk * npts * nbf, cache_err)) {
      d_phi.reset();
      d_gx.reset();
      d_gy.reset();
      d_gz.reset();
      (void)cudaGetLastError();
      cache_ao_on_device = false;
    }
  }
  if (!cache_ao_on_device) {
    if (!d_phi.allocate(xc_tile_cap * nbf, error) || !d_gx.allocate(xc_tile_cap * nbf, error) ||
        !d_gy.allocate(xc_tile_cap * nbf, error) || !d_gz.allocate(xc_tile_cap * nbf, error)) {
      return false;
    }
  }
  if (cache_ao_on_device) {
    const int ao_blocks = static_cast<int>((npts + kAoBlockThreads - 1u) / kAoBlockThreads);
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t koff = m * npts * nbf;
      const auto& kf = kpoints[m].fractional;
      periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
          dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
          d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
          static_cast<std::uint32_t>(h_trans.size()), d_points.ptr, npts, nbf, kf[0], kf[1], kf[2],
          d_phi.ptr + koff, d_gx.ptr + koff, d_gy.ptr + koff, d_gz.ptr + koff);
    }
    const cudaError_t kst = cudaGetLastError();
    if (kst != cudaSuccess) {
      error = std::string("periodic k-point AO kernel launch failed: ") + cudaGetErrorString(kst);
      return false;
    }
  }

  auto eval_fock_and_energy_cuda =
      [&](double& e_tot_out, double& e_kin_out, double& e_nuc_out, double& e_hartree_out,
          double& e_exx_out, double& e_xc_out, double& quad_e_out,
          std::vector<std::vector<cuDoubleComplex>>& h_d_col_k,
          std::vector<std::vector<cuDoubleComplex>>& h_f_col_k) -> bool {
    const double one_d = 1.0;
    const double zero_d = 0.0;
    const cuDoubleComplex one_z = make_z64(1.0, 0.0);
    const cuDoubleComplex zero_z = make_z64(0.0, 0.0);

    // 1. Device-resident RS-GDF Coulomb J(k) across all k-points.
    if (df.metric_rank > 0u && df.nbf_pair > 0u) {
      const int rank_i = static_cast<int>(df.metric_rank);
      const int pair_i = static_cast<int>(df.nbf_pair);
      const int mat_blocks = static_cast<int>((nbf * nbf + 127u) / 128u);
      for (std::size_t m = 0; m < nk; ++m) {
        pack_hermitian_kpoint_density_kernel<<<mat_blocks, 128>>>(
            d_density_k[m].ptr, kpoints[m].weight, d_d_re.ptr, d_d_im.ptr, nbf);
        const double beta_q = (m == 0u) ? 0.0 : 1.0;
        if (cublasDgemv(cublas.handle, CUBLAS_OP_N, rank_i, pair_i, &one_d, d_L_re[m].ptr, rank_i,
                        d_d_re.ptr, 1, &beta_q, d_q.ptr, 1) != CUBLAS_STATUS_SUCCESS ||
            cublasDgemv(cublas.handle, CUBLAS_OP_N, rank_i, pair_i, &one_d, d_L_im[m].ptr, rank_i,
                        d_d_im.ptr, 1, &one_d, d_q.ptr, 1) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS k-point RS-GDF forward contraction failed";
          return false;
        }
      }
      for (std::size_t m = 0; m < nk; ++m) {
        if (cublasDgemv(cublas.handle, CUBLAS_OP_T, rank_i, pair_i, &one_d, d_L_re[m].ptr, rank_i,
                        d_q.ptr, 1, &zero_d, d_j_re.ptr, 1) != CUBLAS_STATUS_SUCCESS ||
            cublasDgemv(cublas.handle, CUBLAS_OP_T, rank_i, pair_i, &one_d, d_L_im[m].ptr, rank_i,
                        d_q.ptr, 1, &zero_d, d_j_im.ptr, 1) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS k-point RS-GDF back contraction failed";
          return false;
        }
        unpack_hermitian_kpoint_j_kernel<<<mat_blocks, 128>>>(d_j_re.ptr, d_j_im.ptr, d_j_k[m].ptr,
                                                              nbf);
      }
    } else {
      for (std::size_t m = 0; m < nk; ++m) {
        if (cudaMemset(d_j_k[m].ptr, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess) {
          error = "cudaMemset J(k) failed in periodic k-point CUDA";
          return false;
        }
      }
    }

    // 2. Device-resident complex Bloch XC integration (PBE or r2SCAN).
    for (std::size_t m = 0; m < nk; ++m) {
      if (cudaMemset(d_vxc_k[m].ptr, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess) {
        error = "cudaMemset V_xc(k) failed in periodic k-point CUDA";
        return false;
      }
    }
    if (cudaMemset(d_xc_err.ptr, 0, sizeof(int)) != cudaSuccess ||
        cudaMemset(d_exc_nel_accum.ptr, 0, 2u * sizeof(double)) != cudaSuccess) {
      error = "cudaMemset XC accumulator failed in periodic k-point CUDA";
      return false;
    }

    double exc_sum = 0.0;
    double nel_sum = 0.0;
    for (std::size_t offset = 0; offset < npts; offset += kCudaXcTilePoints) {
      const std::size_t count = std::min(kCudaXcTilePoints, npts - offset);
      const int count_i = static_cast<int>(count);
      const int ao_blocks = static_cast<int>((count + kAoBlockThreads - 1u) / kAoBlockThreads);
      const int xc_blocks = static_cast<int>((count + kXcBlockThreads - 1u) / kXcBlockThreads);

      // Pass 1: Accumulate real cell-periodic rho, grad rho, tau across all k-points.
      for (std::size_t m = 0; m < nk; ++m) {
        const cuDoubleComplex* tile_phi = nullptr;
        const cuDoubleComplex* tile_gx = nullptr;
        const cuDoubleComplex* tile_gy = nullptr;
        const cuDoubleComplex* tile_gz = nullptr;
        if (cache_ao_on_device) {
          const std::size_t base = (m * npts + offset) * nbf;
          tile_phi = d_phi.ptr + base;
          tile_gx = d_gx.ptr + base;
          tile_gy = d_gy.ptr + base;
          tile_gz = d_gz.ptr + base;
        } else {
          const auto& kf = kpoints[m].fractional;
          periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
              dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
              d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
              static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf,
              kf[0], kf[1], kf[2], d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
          tile_phi = d_phi.ptr;
          tile_gx = d_gx.ptr;
          tile_gy = d_gy.ptr;
          tile_gz = d_gz.ptr;
        }
        // U = D(k)^T * Phi(k) [nbf x count], so z_mu = conj(U_mu).
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                       d_density_k[m].ptr, nbf_i, tile_phi, nbf_i, &zero_z, d_u_dphi.ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS D(k)^T * Phi(k) failed in periodic k-point CUDA";
          return false;
        }
        if (is_r2scan) {
          if (zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_density_k[m].ptr, nbf_i, tile_gx, nbf_i, &zero_z, d_yx.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_density_k[m].ptr, nbf_i, tile_gy, nbf_i, &zero_z, d_yy.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_density_k[m].ptr, nbf_i, tile_gz, nbf_i, &zero_z, d_yz.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS meta-GGA D(k)^T * grad Phi(k) failed in periodic k-point CUDA";
            return false;
          }
        }
        periodic_xc_density_accum_kpoint_kernel<<<xc_blocks, kXcBlockThreads>>>(
            tile_phi, tile_gx, tile_gy, tile_gz, d_u_dphi.ptr, d_yx.ptr, d_yy.ptr, d_yz.ptr,
            kpoints[m].weight, count, nbf, is_r2scan, m == 0u, d_rho_buf.ptr, d_grx_buf.ptr,
            d_gry_buf.ptr, d_grz_buf.ptr, d_tau_buf.ptr);
      }

      // Evaluate XC energy & potentials once per tile from total real density.
      launch_periodic_xc_point_rks(xc_blocks, d_rho_buf.ptr, d_grx_buf.ptr, d_gry_buf.ptr,
                                   d_grz_buf.ptr, d_tau_buf.ptr, d_weights.ptr + offset, count,
                                   xc_func, options.exchange_sr_omega, is_r2scan, cuda_program,
                                   d_prog_features.ptr, d_prog_vals.ptr, d_xc_derivs.ptr,
                                   d_block_exc.ptr, d_block_nel.ptr, d_xc_err.ptr);

      accumulate_block_exc_nel_kernel<<<1, 256>>>(d_block_exc.ptr, d_block_nel.ptr, xc_blocks,
                                                  d_exc_nel_accum.ptr);

      // Pass 2: Contract V_xc(k) += A(k) * Phi(k)^dagger (+ meta-GGA tau terms).
      const int elem_blocks = static_cast<int>((count * nbf + 127u) / 128u);
      for (std::size_t m = 0; m < nk; ++m) {
        const cuDoubleComplex* tile_phi = nullptr;
        const cuDoubleComplex* tile_gx = nullptr;
        const cuDoubleComplex* tile_gy = nullptr;
        const cuDoubleComplex* tile_gz = nullptr;
        if (cache_ao_on_device) {
          const std::size_t base = (m * npts + offset) * nbf;
          tile_phi = d_phi.ptr + base;
          tile_gx = d_gx.ptr + base;
          tile_gy = d_gy.ptr + base;
          tile_gz = d_gz.ptr + base;
        } else {
          const auto& kf = kpoints[m].fractional;
          periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
              dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
              d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
              static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf,
              kf[0], kf[1], kf[2], d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
          tile_phi = d_phi.ptr;
          tile_gx = d_gx.ptr;
          tile_gy = d_gy.ptr;
          tile_gz = d_gz.ptr;
        }
        periodic_xc_vxc_weight_kpoint_kernel<<<elem_blocks, 128>>>(
            tile_phi, tile_gx, tile_gy, tile_gz, d_xc_derivs.ptr, count, nbf, is_r2scan, d_amat.ptr,
            d_yx.ptr, d_yy.ptr, d_yz.ptr);
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                       d_amat.ptr, nbf_i, tile_phi, nbf_i, &one_z, d_vxc_k[m].ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS k-point V_xc contraction failed";
          return false;
        }
        if (is_r2scan) {
          if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                         d_yx.ptr, nbf_i, tile_gx, nbf_i, &one_z, d_vxc_k[m].ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                         d_yy.ptr, nbf_i, tile_gy, nbf_i, &one_z, d_vxc_k[m].ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                         d_yz.ptr, nbf_i, tile_gz, nbf_i, &one_z, d_vxc_k[m].ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS k-point meta-GGA tau V_xc contraction failed";
            return false;
          }
        }
      }
    }

    int host_xc_err = 0;
    double host_exc_nel[2]{0.0, 0.0};
    if (!d_xc_err.download(&host_xc_err, 1u, error) ||
        !d_exc_nel_accum.download(host_exc_nel, 2u, error)) {
      return false;
    }
    exc_sum = host_exc_nel[0];
    nel_sum = host_exc_nel[1];
    if (host_xc_err != 0) {
      error = "periodic k-point CUDA XC evaluator rejected density feature";
      return false;
    }

    const int mat_blocks = static_cast<int>((nbf * nbf + 127u) / 128u);
    e_kin_out = 0.0;
    e_nuc_out = 0.0;
    e_hartree_out = 0.0;
    e_exx_out = 0.0;
    e_xc_out = exc_sum;
    quad_e_out = nel_sum;
    h_d_col_k.resize(nk);
    h_f_col_k.resize(nk);
    std::vector<cuDoubleComplex> h_j_col(nbf * nbf);
    std::vector<cuDoubleComplex> h_k_col(has_exx ? nbf * nbf : 0u);

    for (std::size_t m = 0; m < nk; ++m) {
      hermitian_vxc_finalize_kernel<<<mat_blocks, 128>>>(d_vxc_k[m].ptr, d_vxc_tmp.ptr, nbf);
      sum_three_complex_matrices_kernel<<<mat_blocks, 128>>>(
          d_hcore_k[m].ptr, d_j_k[m].ptr, d_vxc_tmp.ptr, d_fock_k[m].ptr, nbf * nbf);
      if (has_exx) {
        if (cudaMemset(d_k_k[m].ptr, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess) {
          error = "cudaMemset d_k_k failed in periodic k-point hybrid CUDA";
          return false;
        }
        for (std::size_t n = 0; n < nk; ++n) {
          const std::size_t pidx = m * nk + n;
          const std::size_t rank = exx_df.q_blocks[exx_df.pair_to_q[pidx]].rank;
          if (rank == 0u) continue;
          const int rank_nbf = static_cast<int>(rank * nbf);
          const cuDoubleComplex wn_z = make_z64(kpoints[n].weight, 0.0);
          // T_col = D(k_n)^H * M_col; K(k_m) += w_n * T_col^H * M_col.
          if (zgemm_cuda(cublas.handle, CUBLAS_OP_C, CUBLAS_OP_N, nbf_i, rank_nbf, nbf_i, &one_z,
                         d_density_k[n].ptr, nbf_i, d_m_exx_pair[pidx].ptr, nbf_i, &zero_z,
                         d_exx_tbuf.ptr, nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_C, CUBLAS_OP_N, nbf_i, nbf_i, rank_nbf, &wn_z,
                         d_exx_tbuf.ptr, rank_nbf, d_m_exx_pair[pidx].ptr, rank_nbf, &one_z,
                         d_k_k[m].ptr, nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS k-point RS-GDF exact-exchange K(k) contraction failed";
            return false;
          }
        }
        if (is_pbe0) {
          // Add Madelung G=0 term xi_Mad * S(k_m) * D(k_m) * S(k_m) on GPU.
          const cuDoubleComplex mad_z = make_z64(madelung_const, 0.0);
          if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, nbf_i, nbf_i, &one_z,
                         d_overlap_k[m].ptr, nbf_i, d_density_k[m].ptr, nbf_i, &zero_z,
                         d_temp_nbf_nmo.ptr, nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, nbf_i, nbf_i, &mad_z,
                         d_temp_nbf_nmo.ptr, nbf_i, d_overlap_k[m].ptr, nbf_i, &one_z, d_k_k[m].ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS k-point Madelung S*D*S contraction failed";
            return false;
          }
        }
        axpy_complex_kernel<<<mat_blocks, 128>>>(d_fock_k[m].ptr, d_k_k[m].ptr, -0.5 * ax,
                                                 nbf * nbf);
      }
      h_d_col_k[m].resize(nbf * nbf);
      h_f_col_k[m].resize(nbf * nbf);
      if (!d_density_k[m].download(h_d_col_k[m].data(), nbf * nbf, error) ||
          !d_fock_k[m].download(h_f_col_k[m].data(), nbf * nbf, error) ||
          !d_j_k[m].download(h_j_col.data(), nbf * nbf, error)) {
        return false;
      }
      const double wk = kpoints[m].weight;
      e_kin_out += wk * trace_hermitian_col(h_d_col_k[m], h_kin_col_k[m]);
      e_nuc_out += wk * trace_hermitian_col(h_d_col_k[m], h_nuc_col_k[m]);
      e_hartree_out += 0.5 * wk * trace_hermitian_col(h_d_col_k[m], h_j_col);
      if (has_exx) {
        if (!d_k_k[m].download(h_k_col.data(), nbf * nbf, error)) return false;
        e_exx_out += (-0.25 * ax) * wk * trace_hermitian_col(h_d_col_k[m], h_k_col);
      }
    }
    e_tot_out =
        one_e.ion_ewald_energy + e_kin_out + e_nuc_out + e_hartree_out + e_exx_out + e_xc_out;
    return true;
  };

  // 3. Initial H_core(k) guess on GPU.
  auto build_smeared_kpoint_densities = [&](const std::vector<DeviceBuffer<cuDoubleComplex>>& f_k,
                                            bool write_densities) -> bool {
    const cuDoubleComplex one_z = make_z64(1.0, 0.0);
    const cuDoubleComplex zero_z = make_z64(0.0, 0.0);
    for (std::size_t m = 0; m < nk; ++m) {
      if (!diagonalize_canonical_roothaan_kpoint_cuda(
              cublas.handle, cusolver.handle, cusolver.params, f_k[m].ptr, d_xmat_k[m].ptr, nbf,
              nmo_k[m], d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr, d_cmat_k[m].ptr,
              d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(), heevd_hbytes, d_info.ptr,
              error)) {
        return false;
      }
      if (!d_eig_vals.download(eps_k[m].data(), nmo_k[m], error)) return false;
    }
    if (!detail::solve_periodic_smeared_occupations(options.occupation_scheme,
                                                    options.smearing_width_eh, target_nelec, eps_k,
                                                    k_weights, smeared_occ, error)) {
      return false;
    }
    current_entropy = smeared_occ.entropy_energy;
    current_fermi = smeared_occ.fermi_level;
    if (!write_densities) return true;
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t nmo_m = nmo_k[m];
      if (!d_occ_weights.upload(smeared_occ.occupations_k[m].data(), nmo_m, error)) return false;
      const int blocks = static_cast<int>((nmo_m * nbf + 127u) / 128u);
      scale_complex_occ_columns_kernel<<<blocks, 128>>>(d_cmat_k[m].ptr, d_occ_weights.ptr,
                                                        d_cmat_scaled.ptr, nbf, nmo_m);
      if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, static_cast<int>(nmo_m),
                     &one_z, d_cmat_scaled.ptr, nbf_i, d_cmat_k[m].ptr, nbf_i, &zero_z,
                     d_density_k[m].ptr, nbf_i) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS smeared complex density build D(k) failed in periodic k-point CUDA";
        return false;
      }
    }
    return true;
  };

  if (is_smeared) {
    if (!build_smeared_kpoint_densities(d_hcore_k, /*write_densities=*/true)) return false;
  } else {
    for (std::size_t m = 0; m < nk; ++m) {
      if (!solve_canonical_roothaan_kpoint_cuda(
              cublas.handle, cusolver.handle, cusolver.params, d_hcore_k[m].ptr, d_xmat_k[m].ptr,
              nbf, nmo_k[m], nocc, d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr, d_cmat.ptr,
              d_density_k[m].ptr, d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(), heevd_hbytes,
              d_info.ptr, error)) {
        return false;
      }
    }
  }

  std::vector<std::vector<cuDoubleComplex>> h_d_col_k, h_f_col_k, prev_d_col_k;
  double e_internal = 0.0, e_kin = 0.0, e_nuc = 0.0, e_hartree = 0.0, e_exx = 0.0, e_xc = 0.0,
         quad_e = 0.0;
  if (!eval_fock_and_energy_cuda(e_internal, e_kin, e_nuc, e_hartree, e_exx, e_xc, quad_e,
                                 h_d_col_k, h_f_col_k)) {
    return false;
  }
  double e_tot = e_internal + current_entropy;

  scf::solver::Diis diis(options.diis_history == 0u ? 8u : options.diis_history,
                         /*normalize_metric=*/true);
  const std::size_t flat_fock_len = 2u * nk * nbf * nbf;

  bool converged = false;
  unsigned iter = 0;
  double d_e = std::numeric_limits<double>::infinity();
  double d_rms = std::numeric_limits<double>::infinity();
  double res_rms = std::numeric_limits<double>::infinity();

  for (unsigned it = 1u; it <= options.max_iterations; ++it) {
    iter = it;
    const double prev_e = e_tot;
    prev_d_col_k = h_d_col_k;

    std::vector<double> flat_f;
    std::vector<double> flat_err;
    flat_f.reserve(flat_fock_len);
    flat_err.reserve(flat_fock_len);
    double err_norm_sq = 0.0;
    for (std::size_t m = 0; m < nk; ++m) {
      const auto f_row = hermitian_col_to_row(h_f_col_k[m]);
      const auto d_row = hermitian_col_to_row(h_d_col_k[m]);
      for (const auto& z : h_f_col_k[m]) {
        flat_f.push_back(z.x);
        flat_f.push_back(z.y);
      }
      err_norm_sq += append_commutator_residual_kpoint(f_row, one_e.overlap_k[m], d_row, nbf,
                                                       kpoints[m].weight, flat_err);
    }
    res_rms = std::sqrt(err_norm_sq / static_cast<double>(std::max<std::size_t>(1u, nbf * nbf)));

    if (it > 1u && std::abs(d_e) <= options.energy_tolerance &&
        d_rms <= options.density_tolerance &&
        res_rms <= std::max(options.density_tolerance * 10.0, 1.0e-7)) {
      converged = true;
      break;
    }

    const auto f_extrap = diis.update(flat_f, flat_err);

    // Upload extrapolated F(k) and solve canonical Roothaan per k-point on GPU.
    std::vector<cuDoubleComplex> f_upload(nbf * nbf);
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t base = 2u * m * nbf * nbf;
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        f_upload[i] = make_z64(f_extrap[base + 2u * i], f_extrap[base + 2u * i + 1u]);
      }
      if (!d_fock_k[m].upload(f_upload.data(), f_upload.size(), error)) return false;
    }
    if (is_smeared) {
      if (!build_smeared_kpoint_densities(d_fock_k, /*write_densities=*/true)) return false;
    } else {
      for (std::size_t m = 0; m < nk; ++m) {
        if (!solve_canonical_roothaan_kpoint_cuda(
                cublas.handle, cusolver.handle, cusolver.params, d_fock_k[m].ptr, d_xmat_k[m].ptr,
                nbf, nmo_k[m], nocc, d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr, d_cmat.ptr,
                d_density_k[m].ptr, d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(),
                heevd_hbytes, d_info.ptr, error)) {
          return false;
        }
      }
    }

    if (!eval_fock_and_energy_cuda(e_internal, e_kin, e_nuc, e_hartree, e_exx, e_xc, quad_e,
                                   h_d_col_k, h_f_col_k)) {
      return false;
    }
    e_tot = e_internal + current_entropy;
    d_e = e_tot - prev_e;
    double d_diff_sq = 0.0;
    for (std::size_t m = 0; m < nk; ++m) {
      const double wk = kpoints[m].weight;
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        const double dr = h_d_col_k[m][i].x - prev_d_col_k[m][i].x;
        const double di = h_d_col_k[m][i].y - prev_d_col_k[m][i].y;
        d_diff_sq += wk * (dr * dr + di * di);
      }
    }
    d_rms = std::sqrt(d_diff_sq / static_cast<double>(std::max<std::size_t>(1u, nbf * nbf)));

    if (std::abs(d_e) <= options.energy_tolerance && d_rms <= options.density_tolerance) {
      double final_err_sq = 0.0;
      std::vector<double> tmp_err;
      for (std::size_t m = 0; m < nk; ++m) {
        const auto f_row = hermitian_col_to_row(h_f_col_k[m]);
        const auto d_row = hermitian_col_to_row(h_d_col_k[m]);
        final_err_sq += append_commutator_residual_kpoint(f_row, one_e.overlap_k[m], d_row, nbf,
                                                          kpoints[m].weight, tmp_err);
      }
      res_rms = std::sqrt(final_err_sq / static_cast<double>(std::max<std::size_t>(1u, nbf * nbf)));
      if (res_rms <= std::max(options.density_tolerance * 10.0, 1.0e-7)) {
        converged = true;
        break;
      }
    }
  }

  // Recompute physical commutator residual on the final state unconditionally so
  // non-converged diagnostics always match the published final density and Fock.
  if (!converged) {
    double final_err_sq = 0.0;
    std::vector<double> tmp_err;
    for (std::size_t m = 0; m < nk; ++m) {
      const auto f_row = hermitian_col_to_row(h_f_col_k[m]);
      const auto d_row = hermitian_col_to_row(h_d_col_k[m]);
      final_err_sq += append_commutator_residual_kpoint(f_row, one_e.overlap_k[m], d_row, nbf,
                                                        kpoints[m].weight, tmp_err);
    }
    res_rms = std::sqrt(final_err_sq / static_cast<double>(std::max<std::size_t>(1u, nbf * nbf)));
  }

  // Final consistent chemical potential / entropy from physical F(k) when converged
  // and smeared; unconverged results retain the entropy paired with the final density.
  if (converged && is_smeared) {
    if (!build_smeared_kpoint_densities(d_fock_k, /*write_densities=*/false)) return false;
    e_tot = e_internal + current_entropy;
  }

  double nelec_trace = 0.0;
  for (std::size_t m = 0; m < nk; ++m) {
    const auto s_col = hermitian_row_to_col(one_e.overlap_k[m]);
    nelec_trace += kpoints[m].weight * trace_hermitian_col(h_d_col_k[m], s_col);
  }

  result.converged = converged;
  result.iterations = iter;
  result.total_energy = e_tot;
  result.ion_ewald_energy = one_e.ion_ewald_energy;
  result.kinetic_energy = e_kin;
  result.nuclear_energy = e_nuc;
  result.hartree_energy = e_hartree;
  result.exact_exchange_energy = e_exx;
  result.xc_energy = e_xc;
  result.internal_energy = e_internal;
  result.entropy_energy = current_entropy;
  result.fermi_level = current_fermi;
  result.has_smearing = is_smeared;
  result.energy_change = std::abs(d_e);
  result.density_rms = d_rms;
  result.residual_rms = res_rms;
  result.electron_count = nelec_trace;
  result.quadrature_electrons = quad_e;
  result.ewald_eta = one_e.ewald_eta;
  result.df_omega = df.omega;
  result.grid_points = npts;
  result.canonical_mo_count = min_nmo;
  result.df_retained_bytes = df.retained_bytes + exx_df.retained_bytes;
  result.nbf = nbf;
  result.scf_kpoints = kpoints;
  result.scf_densities_k.resize(nk);
  for (std::size_t m = 0; m < nk; ++m) {
    result.scf_densities_k[m] = hermitian_col_to_row(h_d_col_k[m]);
  }
  if (!df.build_fitted_coefficients(result.scf_densities_k, result.scf_df_coeffs, error)) {
    return false;
  }

  if (converged && (options.compute_forces || options.compute_stress)) {
    const cuDoubleComplex one_z = make_z64(1.0, 0.0);
    const cuDoubleComplex zero_z = make_z64(0.0, 0.0);
    const cuDoubleComplex two_z = make_z64(2.0, 0.0);

    // Prepare periodic Becke cluster metadata on host, then allocate all
    // post-SCF derivative device workspaces; if the optional full-grid AO cache
    // leaves insufficient device memory, release it and fall back to tile streaming.
    detail::PeriodicBeckeCluster cluster;
    if (!detail::build_periodic_becke_cluster(cell, orbital_system, options.grid_spec, cluster,
                                              error)) {
      return false;
    }
    const std::size_t nat = orbital_system.atoms.size();
    const std::size_t m_base = cluster.images.size();
    std::vector<DeviceBeckeImage> h_bimgs;
    h_bimgs.reserve(m_base);
    for (const auto& im : cluster.images) {
      h_bimgs.push_back({static_cast<std::uint32_t>(im.atom), 0u, im.pos[0], im.pos[1], im.pos[2]});
    }

    const std::size_t stride = m_base + 1u;
    const std::size_t max_becke_pts =
        std::max<std::size_t>(128u, (64ull * 1024ull * 1024ull) / (3u * stride * sizeof(double)));
    const std::size_t becke_tile_cap = std::min(xc_tile_cap, max_becke_pts);

    DeviceBuffer<cuDoubleComplex> d_cmat_w, d_wmat;
    DeviceBuffer<std::uint32_t> d_owners;
    DeviceBuffer<double> d_owner_sh;
    DeviceBuffer<DeviceBeckeImage> d_bimgs;
    DeviceBuffer<double> d_a_adj_atom, d_inv_rab, d_inv_rab2, d_rab_vec, d_pair_a_adj;
    DeviceBuffer<double> d_grad_xc, d_stress_xc;
    DeviceBuffer<double> d_b_dists, d_b_p, d_b_w;

    auto reset_deriv_workspace = [&]() {
      d_cmat_w.reset();
      d_wmat.reset();
      d_owners.reset();
      d_owner_sh.reset();
      d_bimgs.reset();
      d_a_adj_atom.reset();
      d_inv_rab.reset();
      d_inv_rab2.reset();
      d_rab_vec.reset();
      d_pair_a_adj.reset();
      d_grad_xc.reset();
      d_stress_xc.reset();
      d_b_dists.reset();
      d_b_p.reset();
      d_b_w.reset();
    };
    auto allocate_deriv_workspace = [&](std::string& alloc_err) -> bool {
      return d_cmat_w.allocate(nbf * nbf, alloc_err) && d_wmat.allocate(nbf * nbf, alloc_err) &&
             d_owners.upload(grid.owner_atom.data(), grid.owner_atom.size(), alloc_err) &&
             d_owner_sh.upload(grid.owner_shifted.data(), grid.owner_shifted.size(), alloc_err) &&
             d_bimgs.upload(h_bimgs.data(), h_bimgs.size(), alloc_err) &&
             d_a_adj_atom.upload(cluster.a_adj_atom.data(), cluster.a_adj_atom.size(), alloc_err) &&
             d_inv_rab.upload(cluster.inv_rab.data(), cluster.inv_rab.size(), alloc_err) &&
             d_inv_rab2.upload(cluster.inv_rab2.data(), cluster.inv_rab2.size(), alloc_err) &&
             d_rab_vec.upload(cluster.rab_vec.data(), cluster.rab_vec.size(), alloc_err) &&
             d_pair_a_adj.upload(cluster.pair_a_adj.data(), cluster.pair_a_adj.size(), alloc_err) &&
             d_grad_xc.allocate(3u * nat, alloc_err) && d_stress_xc.allocate(9u, alloc_err) &&
             d_b_dists.allocate(becke_tile_cap * stride, alloc_err) &&
             d_b_p.allocate(becke_tile_cap * stride, alloc_err) &&
             d_b_w.allocate(becke_tile_cap * stride, alloc_err);
    };

    std::string deriv_alloc_err;
    if (!allocate_deriv_workspace(deriv_alloc_err)) {
      if (!cache_ao_on_device) {
        error = std::move(deriv_alloc_err);
        return false;
      }
      reset_deriv_workspace();
      d_phi.reset();
      d_gx.reset();
      d_gy.reset();
      d_gz.reset();
      (void)cudaGetLastError();
      cache_ao_on_device = false;
      if (!d_phi.allocate(xc_tile_cap * nbf, error) || !d_gx.allocate(xc_tile_cap * nbf, error) ||
          !d_gy.allocate(xc_tile_cap * nbf, error) || !d_gz.allocate(xc_tile_cap * nbf, error) ||
          !allocate_deriv_workspace(error)) {
        return false;
      }
    }

    // 4a. Build per-k energy-weighted densities W(k) on GPU.

    std::vector<std::vector<std::complex<double>>> densities_row_k(nk);
    std::vector<std::vector<std::complex<double>>> w_row_k(nk);
    std::vector<cuDoubleComplex> w_col_host(nbf * nbf);
    for (std::size_t m = 0; m < nk; ++m) {
      densities_row_k[m] = hermitian_col_to_row(h_d_col_k[m]);
      if (is_smeared) {
        const std::size_t nmo_m = nmo_k[m];
        std::vector<double> w_weights(nmo_m, 0.0);
        for (std::size_t i = 0; i < nmo_m; ++i) {
          w_weights[i] = smeared_occ.occupations_k[m][i] * eps_k[m][i];
        }
        if (!d_occ_weights.upload(w_weights.data(), nmo_m, error)) return false;
        const int blocks = static_cast<int>((nmo_m * nbf + 127u) / 128u);
        scale_complex_occ_columns_kernel<<<blocks, 128>>>(d_cmat_k[m].ptr, d_occ_weights.ptr,
                                                          d_cmat_w.ptr, nbf, nmo_m);
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i,
                       static_cast<int>(nmo_m), &one_z, d_cmat_w.ptr, nbf_i, d_cmat_k[m].ptr, nbf_i,
                       &zero_z, d_wmat.ptr, nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS smeared k-point energy-weighted density W(k) build failed";
          return false;
        }
      } else {
        const int nocc_i = static_cast<int>(nocc);
        const int scale_blocks = static_cast<int>((nocc * nbf + 127u) / 128u);
        if (!solve_canonical_roothaan_kpoint_cuda(
                cublas.handle, cusolver.handle, cusolver.params, d_fock_k[m].ptr, d_xmat_k[m].ptr,
                nbf, nmo_k[m], nocc, d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr, d_cmat.ptr,
                d_vxc_tmp.ptr, d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(), heevd_hbytes,
                d_info.ptr, error)) {
          return false;
        }
        scale_complex_occ_columns_kernel<<<scale_blocks, 128>>>(d_cmat.ptr, d_eig_vals.ptr,
                                                                d_cmat_w.ptr, nbf, nocc);
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, nocc_i, &two_z,
                       d_cmat_w.ptr, nbf_i, d_cmat.ptr, nbf_i, &zero_z, d_wmat.ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS k-point energy-weighted density W(k) build failed";
          return false;
        }
      }
      if (!d_wmat.download(w_col_host.data(), nbf * nbf, error)) return false;
      w_row_k[m] = hermitian_col_to_row(w_col_host);
    }

    double mad_dsds_trace = 0.0;
    if (is_pbe0) {
      const double fac = 0.5 * ax * madelung_const;
      for (std::size_t m = 0; m < nk; ++m) {
        const auto& d_m = densities_row_k[m];
        const auto& s_m = one_e.overlap_k[m];
        std::vector<std::complex<double>> ds(nbf * nbf, {0.0, 0.0});
        for (std::size_t i = 0; i < nbf; ++i) {
          for (std::size_t k = 0; k < nbf; ++k) {
            const auto dik = d_m[i * nbf + k];
            for (std::size_t j = 0; j < nbf; ++j) ds[i * nbf + j] += dik * s_m[k * nbf + j];
          }
        }
        for (std::size_t i = 0; i < nbf; ++i) {
          for (std::size_t j = 0; j < nbf; ++j) {
            std::complex<double> dsd_ij{0.0, 0.0};
            for (std::size_t k = 0; k < nbf; ++k) dsd_ij += ds[i * nbf + k] * d_m[k * nbf + j];
            w_row_k[m][i * nbf + j] += fac * dsd_ij;
            mad_dsds_trace += kpoints[m].weight * (dsd_ij * s_m[j * nbf + i]).real();
          }
        }
      }
    }

    // 4b. GPU complex Bloch XC AO derivatives + shared GPU periodic Becke weight derivatives.
    if (cudaMemset(d_grad_xc.ptr, 0, 3u * nat * sizeof(double)) != cudaSuccess ||
        cudaMemset(d_stress_xc.ptr, 0, 9u * sizeof(double)) != cudaSuccess ||
        cudaMemset(d_xc_err.ptr, 0, sizeof(int)) != cudaSuccess) {
      error = "cudaMemset k-point XC derivative accumulators failed";
      return false;
    }
    const unsigned becke_iters =
        options.grid_spec.partition_iterations == 0u ? 3u : options.grid_spec.partition_iterations;

    for (std::size_t offset = 0; offset < npts; offset += kCudaXcTilePoints) {
      const std::size_t count = std::min(kCudaXcTilePoints, npts - offset);
      const int count_i = static_cast<int>(count);
      const int ao_blocks = static_cast<int>((count + kAoBlockThreads - 1u) / kAoBlockThreads);
      const int xc_blocks = static_cast<int>((count + kXcBlockThreads - 1u) / kXcBlockThreads);

      // Pass 1: Accumulate total density features across k-points on tile.
      for (std::size_t m = 0; m < nk; ++m) {
        const cuDoubleComplex* tile_phi = nullptr;
        const cuDoubleComplex* tile_gx = nullptr;
        const cuDoubleComplex* tile_gy = nullptr;
        const cuDoubleComplex* tile_gz = nullptr;
        if (cache_ao_on_device) {
          const std::size_t base = (m * npts + offset) * nbf;
          tile_phi = d_phi.ptr + base;
          tile_gx = d_gx.ptr + base;
          tile_gy = d_gy.ptr + base;
          tile_gz = d_gz.ptr + base;
        } else {
          const auto& kf = kpoints[m].fractional;
          periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
              dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
              d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
              static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf,
              kf[0], kf[1], kf[2], d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
          tile_phi = d_phi.ptr;
          tile_gx = d_gx.ptr;
          tile_gy = d_gy.ptr;
          tile_gz = d_gz.ptr;
        }
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                       d_density_k[m].ptr, nbf_i, tile_phi, nbf_i, &zero_z, d_u_dphi.ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS ||
            zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                       d_density_k[m].ptr, nbf_i, tile_gx, nbf_i, &zero_z, d_yx.ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS ||
            zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                       d_density_k[m].ptr, nbf_i, tile_gy, nbf_i, &zero_z, d_yy.ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS ||
            zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                       d_density_k[m].ptr, nbf_i, tile_gz, nbf_i, &zero_z, d_yz.ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS k-point D(k)^T * {Phi,Gx,Gy,Gz} failed in derivatives";
          return false;
        }
        periodic_xc_density_accum_kpoint_kernel<<<xc_blocks, kXcBlockThreads>>>(
            tile_phi, tile_gx, tile_gy, tile_gz, d_u_dphi.ptr, d_yx.ptr, d_yy.ptr, d_yz.ptr,
            kpoints[m].weight, count, nbf, is_r2scan, m == 0u, d_rho_buf.ptr, d_grx_buf.ptr,
            d_gry_buf.ptr, d_grz_buf.ptr, d_tau_buf.ptr);
      }

      // Evaluate XC potential derivatives once per tile.
      launch_periodic_xc_point_rks(xc_blocks, d_rho_buf.ptr, d_grx_buf.ptr, d_gry_buf.ptr,
                                   d_grz_buf.ptr, d_tau_buf.ptr, d_weights.ptr + offset, count,
                                   xc_func, options.exchange_sr_omega, is_r2scan, cuda_program,
                                   d_prog_features.ptr, d_prog_vals.ptr, d_xc_derivs.ptr, nullptr,
                                   nullptr, d_xc_err.ptr);

      // Pass 2: Accumulate complex Bloch AO 1st/2nd + strain derivatives per k-point.
      for (std::size_t m = 0; m < nk; ++m) {
        const auto& kf = kpoints[m].fractional;
        const cuDoubleComplex* tile_phi = nullptr;
        const cuDoubleComplex* tile_gx = nullptr;
        const cuDoubleComplex* tile_gy = nullptr;
        const cuDoubleComplex* tile_gz = nullptr;
        if (cache_ao_on_device) {
          const std::size_t base = (m * npts + offset) * nbf;
          tile_phi = d_phi.ptr + base;
          tile_gx = d_gx.ptr + base;
          tile_gy = d_gy.ptr + base;
          tile_gz = d_gz.ptr + base;
        } else {
          periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
              dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
              d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
              static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf,
              kf[0], kf[1], kf[2], d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
          tile_phi = d_phi.ptr;
          tile_gx = d_gx.ptr;
          tile_gy = d_gy.ptr;
          tile_gz = d_gz.ptr;
        }
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                       d_density_k[m].ptr, nbf_i, tile_phi, nbf_i, &zero_z, d_u_dphi.ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS ||
            zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                       d_density_k[m].ptr, nbf_i, tile_gx, nbf_i, &zero_z, d_yx.ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS ||
            zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                       d_density_k[m].ptr, nbf_i, tile_gy, nbf_i, &zero_z, d_yy.ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS ||
            zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                       d_density_k[m].ptr, nbf_i, tile_gz, nbf_i, &zero_z, d_yz.ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS k-point derivative contraction failed";
          return false;
        }
        periodic_xc_ao_deriv_kpoint_kernel<<<xc_blocks, kXcBlockThreads>>>(
            dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
            d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
            static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset,
            d_owners.ptr + offset, d_owner_sh.ptr + 3u * offset, d_u_dphi.ptr, d_yx.ptr, d_yy.ptr,
            d_yz.ptr, d_xc_derivs.ptr, count, nbf, kf[0], kf[1], kf[2], kpoints[m].weight,
            options.compute_forces, options.compute_stress, d_grad_xc.ptr, d_stress_xc.ptr);
      }

      // Real periodic Becke partition weight nuclear and strain derivatives (shared kernel).
      for (std::size_t sub = 0; sub < count; sub += becke_tile_cap) {
        const std::size_t sub_count = std::min(becke_tile_cap, count - sub);
        const int b_blocks = static_cast<int>((sub_count + kXcBlockThreads - 1u) / kXcBlockThreads);
        periodic_pbe_becke_deriv_kernel<<<b_blocks, kXcBlockThreads>>>(
            d_bimgs.ptr, m_base, nat, d_a_adj_atom.ptr, d_inv_rab.ptr, d_inv_rab2.ptr,
            d_rab_vec.ptr, d_pair_a_adj.ptr, becke_iters, d_points.ptr + 3u * (offset + sub),
            d_owners.ptr + (offset + sub), d_owner_sh.ptr + 3u * (offset + sub),
            d_xc_derivs.ptr + 6u * sub, sub_count, d_b_dists.ptr, d_b_p.ptr, d_b_w.ptr,
            options.compute_forces, options.compute_stress, d_grad_xc.ptr, d_stress_xc.ptr);
      }
    }

    int host_xc_err = 0;
    if (!d_xc_err.download(&host_xc_err, 1u, error)) return false;
    if (host_xc_err != 0) {
      error = "periodic k-point CUDA XC derivative evaluation rejected density feature";
      return false;
    }

    std::vector<double> g_xc(options.compute_forces ? 3u * nat : 0u, 0.0);
    std::array<double, 9> s_xc{};
    if (options.compute_forces && !d_grad_xc.download(g_xc.data(), g_xc.size(), error)) {
      return false;
    }
    if (options.compute_stress && !d_stress_xc.download(s_xc.data(), 9u, error)) {
      return false;
    }

    // 4c. Exact Ewald, 1e/Pulay, and RS-GDF k-point nuclear and strain derivatives.
    std::vector<double> g_ion, g_1e, g_df, g_exx;
    std::array<double, 9> s_ion{}, s_1e{}, s_df{}, s_exx{};
    std::vector<double>* p_g_ion = options.compute_forces ? &g_ion : nullptr;
    std::vector<double>* p_g_1e = options.compute_forces ? &g_1e : nullptr;
    std::vector<double>* p_g_df = options.compute_forces ? &g_df : nullptr;
    std::vector<double>* p_g_exx = options.compute_forces ? &g_exx : nullptr;
    std::array<double, 9>* p_s_ion = options.compute_stress ? &s_ion : nullptr;
    std::array<double, 9>* p_s_1e = options.compute_stress ? &s_1e : nullptr;
    std::array<double, 9>* p_s_df = options.compute_stress ? &s_df : nullptr;
    std::array<double, 9>* p_s_exx = options.compute_stress ? &s_exx : nullptr;

    int ewald_device_id = 0;
    (void)cudaGetDevice(&ewald_device_id);
    if (!integrals::evaluate_periodic_ion_ewald_derivatives_cuda(
            cell, orbital_system.atoms, ewald_device_id, options.ewald_eta_override,
            options.screening_tolerance, p_g_ion, p_s_ion, error) ||
        !integrals::evaluate_periodic_one_electron_kpoints_derivatives(
            cell, orbital_system, kpoints, densities_row_k, w_row_k, gopt, p_g_1e, p_s_1e, error) ||
        !integrals::evaluate_periodic_rs_gdf_kpoints_derivatives(
            cell, orbital_system, *aux_ptr, df, densities_row_k, gopt, p_g_df, p_s_df, error)) {
      return false;
    }
    if (has_exx) {
      if (!integrals::evaluate_periodic_rs_gdf_kpoints_exchange_derivatives(
              cell, orbital_system, *aux_ptr, exx_df, densities_row_k, ax, gopt_exx, p_g_exx,
              p_s_exx, error)) {
        return false;
      }
    } else if (options.compute_forces) {
      g_exx.assign(3u * nat, 0.0);
    }

    if (options.compute_forces) {
      result.forces.assign(3u * nat, 0.0);
      for (std::size_t k = 0; k < 3u * nat; ++k) {
        result.forces[k] = -(g_ion[k] + g_1e[k] + g_df[k] + g_exx[k] + g_xc[k]);
      }
    }
    if (options.compute_stress) {
      const double inv_vol = 1.0 / cell.volume();
      const double mad_strain_coeff = is_pbe0 ? (-0.25 * ax * mad_dsds_trace) : 0.0;
      std::array<double, 9> raw{};
      for (std::size_t k = 0; k < 9u; ++k) {
        raw[k] = (s_ion[k] + s_1e[k] + s_df[k] + s_exx[k] + mad_strain_coeff * d_madelung_d_eps[k] +
                  s_xc[k]) *
                 inv_vol;
      }
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          result.stress[static_cast<std::size_t>(3 * a + b)] =
              0.5 *
              (raw[static_cast<std::size_t>(3 * a + b)] + raw[static_cast<std::size_t>(3 * b + a)]);
        }
      }
      result.has_stress = true;
    }
  }

  return true;
}

bool run_periodic_kpoints_uks_cuda_impl(const core::System& orbital_system,
                                        const core::System* aux_ptr, const core::PeriodicCell& cell,
                                        const PeriodicRksOptions& options,
                                        PeriodicRksResult& result, std::string& error) {
  std::vector<core::PeriodicKPoint> kpoints = orbital_system.periodic.kpoints;
  if (kpoints.empty()) {
    kpoints.push_back({{0.0, 0.0, 0.0}, 1.0});
  }
  const std::size_t nk = kpoints.size();
  double weight_sum = 0.0;
  for (const auto& kp : kpoints) weight_sum += kp.weight;
  if (!(weight_sum > 0.0) || !std::isfinite(weight_sum)) {
    error = "periodic k-point weights must have a strictly positive finite sum";
    return false;
  }
  for (auto& kp : kpoints) kp.weight /= weight_sum;
  const int xc_func = static_cast<int>(options.xc_functional);
  const bool is_program = (options.xc_functional == PeriodicXcFunctional::Program);
  const CudaXcPointProgram* cuda_program = nullptr;
  if (is_program) {
    cuda_program = generated::automatic_cuda_point_entry(options.cuda_functional_code);
    if (cuda_program == nullptr || cuda_program->launch_stationary == nullptr) {
      error =
          "periodic CUDA UKS Program XC functional has no qualified CUDA stationary point program";
      return false;
    }
  }
  const bool is_r2scan = (options.xc_functional == PeriodicXcFunctional::R2scan) ||
                         (is_program && (cuda_program->ingredient_mask & 8u) != 0u);
  const bool is_pbe0 = (options.xc_functional == PeriodicXcFunctional::Pbe0) ||
                       (is_program && options.exact_exchange_fraction > 0.0);
  const bool is_hse06 = (options.xc_functional == PeriodicXcFunctional::Hse06);
  const bool has_exx = is_pbe0 || is_hse06;
  const double ax = is_program ? options.exact_exchange_fraction : (has_exx ? 0.25 : 0.0);
  std::array<std::size_t, 3> pbe0_kmesh{1u, 1u, 1u};
  if (is_pbe0) {
    if (!integrals::infer_uniform_kpoint_mesh(kpoints, pbe0_kmesh, error)) return false;
  }

  integrals::PeriodicGaussianOptions gopt;
  gopt.screening_tolerance = options.screening_tolerance;
  gopt.ewald_eta_override = options.ewald_eta_override;
  gopt.df_omega_override = options.df_omega_override;
  gopt.df_metric_threshold = options.df_metric_threshold;
  gopt.df_memory_budget_bytes = options.df_memory_budget_bytes;

  integrals::PeriodicOneElectronKPoints one_e;
  if (!integrals::build_periodic_one_electron_kpoints(cell, orbital_system, kpoints, gopt, one_e,
                                                      error)) {
    return false;
  }
  const std::size_t nbf = one_e.nbf;
  const bool is_smeared = (options.occupation_scheme != core::PeriodicOccupationScheme::Fixed);
  const int spin_excess = static_cast<int>(orbital_system.multiplicity) - 1;
  const std::size_t n_alpha =
      static_cast<std::size_t>((orbital_system.electron_count + spin_excess) / 2);
  const std::size_t n_beta =
      static_cast<std::size_t>((orbital_system.electron_count - spin_excess) / 2);
  const double target_n_alpha = static_cast<double>(n_alpha);
  const double target_n_beta = static_cast<double>(n_beta);
  std::vector<double> k_weights(nk, 0.0);
  for (std::size_t m = 0; m < nk; ++m) k_weights[m] = kpoints[m].weight;

  integrals::PeriodicRsGdfKPoints df;
  if (!integrals::build_periodic_rs_gdf_kpoints(cell, orbital_system, *aux_ptr, kpoints,
                                                one_e.overlap_k, gopt, df, error)) {
    return false;
  }
  double madelung_const = 0.0;
  std::array<double, 9> d_madelung_d_eps{};
  integrals::PeriodicRsGdfKPointsExchange exx_df;
  integrals::PeriodicGaussianOptions gopt_exx = gopt;
  if (is_hse06) gopt_exx.exchange_sr_omega = options.exchange_sr_omega;
  if (has_exx) {
    if (is_pbe0 &&
        !integrals::evaluate_periodic_madelung_constant(
            cell, pbe0_kmesh, options.ewald_eta_override, options.screening_tolerance,
            madelung_const, options.compute_stress ? &d_madelung_d_eps : nullptr, error)) {
      return false;
    }
    if (!integrals::build_periodic_rs_gdf_kpoints_exchange(
            cell, orbital_system, *aux_ptr, kpoints, one_e.overlap_k, gopt_exx, exx_df, error)) {
      return false;
    }
  }

  detail::PeriodicUnitCellGrid grid;
  if (!detail::build_periodic_becke_grid(cell, orbital_system, options.grid_spec,
                                         options.grid_level, grid, error)) {
    return false;
  }

  std::size_t grid_nbf = 0;
  const auto grid_shells =
      detail::prepare_periodic_grid_shells(orbital_system, options.screening_tolerance, grid_nbf);
  double max_shell_r = 0.0;
  for (const auto& s : grid_shells) {
    if (s.l > 4u || s.cart_components.size() > 15u) {
      error = "periodic k-point UKS CUDA currently supports orbital shells through g (l <= 4)";
      return false;
    }
    max_shell_r = std::max(max_shell_r, std::sqrt(s.cutoff_radius_sq));
  }
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> ao_trans;
  if (!cell.enumerate_lattice_translations(max_shell_r + half_diag, core::kDefaultMaxLatticeImages,
                                           true, ao_trans, error)) {
    return false;
  }
  std::sort(ao_trans.begin(), ao_trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });

  DeviceCellData dev_cell{};
  const auto& lat = cell.lattice();
  const auto& inv_lat = cell.inverse_lattice();
  for (int k = 0; k < 9; ++k) {
    dev_cell.lattice[k] = lat[static_cast<std::size_t>(k)];
    dev_cell.inv_lattice[k] = inv_lat[static_cast<std::size_t>(k)];
  }
  dev_cell.half_diag = half_diag;

  std::vector<DeviceShellDesc> h_shells;
  std::vector<DevicePrim> h_prims;
  std::vector<DeviceCartExp> h_cart_exps;
  std::vector<double> h_cart_to_ao;
  h_shells.reserve(grid_shells.size());
  for (const auto& sh : grid_shells) {
    DeviceShellDesc ds{};
    ds.atom_index = static_cast<std::uint32_t>(sh.atom_index);
    ds.ao_begin = static_cast<std::uint32_t>(sh.ao_begin);
    ds.ao_count = static_cast<std::uint32_t>(sh.ao_count);
    ds.l = static_cast<std::uint32_t>(sh.l);
    ds.ncart = static_cast<std::uint32_t>(sh.cart_components.size());
    ds.prim_begin = static_cast<std::uint32_t>(h_prims.size());
    ds.prim_count = static_cast<std::uint32_t>(sh.primitives.size());
    ds.cart_exp_begin = static_cast<std::uint32_t>(h_cart_exps.size());
    ds.cart_to_ao_begin = static_cast<std::uint32_t>(h_cart_to_ao.size());
    ds.cutoff_radius_sq = sh.cutoff_radius_sq;
    const double r_break = std::sqrt(sh.cutoff_radius_sq) + half_diag;
    ds.tr_break_sq = r_break * r_break;
    ds.center[0] = sh.center[0];
    ds.center[1] = sh.center[1];
    ds.center[2] = sh.center[2];
    for (const auto& pr : sh.primitives) h_prims.push_back({pr.exponent, pr.coefficient});
    for (const auto& lc : sh.cart_components) {
      h_cart_exps.push_back({static_cast<std::uint8_t>(lc[0]), static_cast<std::uint8_t>(lc[1]),
                             static_cast<std::uint8_t>(lc[2]), 0u});
    }
    h_cart_to_ao.insert(h_cart_to_ao.end(), sh.cart_to_ao.begin(), sh.cart_to_ao.end());
    h_shells.push_back(ds);
  }
  std::vector<DeviceTrans> h_trans;
  h_trans.reserve(ao_trans.size());
  for (const auto& tr : ao_trans) {
    h_trans.push_back({tr.vector[0], tr.vector[1], tr.vector[2], tr.norm_squared, tr.shift[0],
                       tr.shift[1], tr.shift[2], 0});
  }

  CublasGuard cublas;
  CusolverGuard cusolver;
  if (!cublas.create(error) || !cusolver.create(error)) return false;

  const int nbf_i = static_cast<int>(nbf);
  DeviceBuffer<cuDoubleComplex> d_eig_mat;
  DeviceBuffer<char> d_heevd_work;
  DeviceBuffer<double> d_eig_vals;
  DeviceBuffer<int> d_info;
  if (!d_eig_mat.allocate(nbf * nbf, error) || !d_eig_vals.allocate(nbf, error) ||
      !d_info.allocate(1u, error)) {
    return false;
  }
  std::size_t heevd_dbytes = 0u;
  std::size_t heevd_hbytes = 0u;
  if (cusolverDnXsyevd_bufferSize(cusolver.handle, cusolver.params, CUSOLVER_EIG_MODE_VECTOR,
                                  CUBLAS_FILL_MODE_LOWER, static_cast<std::int64_t>(nbf),
                                  CUDA_C_64F, d_eig_mat.ptr, static_cast<std::int64_t>(nbf),
                                  CUDA_R_64F, d_eig_vals.ptr, CUDA_C_64F, &heevd_dbytes,
                                  &heevd_hbytes) != CUSOLVER_STATUS_SUCCESS) {
    error = "cusolverDnXsyevd_bufferSize failed in periodic k-point UKS CUDA";
    return false;
  }
  if (!d_heevd_work.allocate(std::max<std::size_t>(1u, heevd_dbytes), error)) return false;
  std::vector<char> h_heevd_work(std::max<std::size_t>(1u, heevd_hbytes), 0);

  std::vector<std::size_t> nmo_k(nk, 0u);
  std::vector<DeviceBuffer<cuDoubleComplex>> d_xmat_k(nk), d_hcore_k(nk);
  std::vector<std::vector<cuDoubleComplex>> h_hcore_col_k(nk), h_kin_col_k(nk), h_nuc_col_k(nk);
  std::vector<cuDoubleComplex> eig_host(nbf * nbf);
  std::vector<double> evals_host(nbf);
  std::size_t min_nmo = nbf;

  for (std::size_t m = 0; m < nk; ++m) {
    const auto s_col = hermitian_row_to_col(one_e.overlap_k[m]);
    if (!d_eig_mat.upload(s_col.data(), s_col.size(), error)) return false;
    if (cusolverDnXsyevd(cusolver.handle, cusolver.params, CUSOLVER_EIG_MODE_VECTOR,
                         CUBLAS_FILL_MODE_LOWER, static_cast<std::int64_t>(nbf), CUDA_C_64F,
                         d_eig_mat.ptr, static_cast<std::int64_t>(nbf), CUDA_R_64F, d_eig_vals.ptr,
                         CUDA_C_64F, d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(),
                         heevd_hbytes, d_info.ptr) != CUSOLVER_STATUS_SUCCESS) {
      error = "cuSOLVER overlap diagonalization failed in periodic k-point UKS CUDA";
      return false;
    }
    int host_info = 0;
    if (!d_info.download(&host_info, 1u, error) || host_info != 0) {
      error = "cuSOLVER overlap eigensolver returned non-zero info in periodic k-point UKS CUDA";
      return false;
    }
    if (!d_eig_mat.download(eig_host.data(), eig_host.size(), error) ||
        !d_eig_vals.download(evals_host.data(), evals_host.size(), error)) {
      return false;
    }
    const double overlap_threshold = std::max(options.overlap_lindep_threshold, 1.0e-12);
    std::vector<std::size_t> kept;
    kept.reserve(nbf);
    for (std::size_t j = 0; j < nbf; ++j) {
      if (!std::isfinite(evals_host[j])) {
        error =
            "cuSOLVER overlap eigensolver produced nonfinite eigenvalue in periodic k-point UKS "
            "CUDA";
        return false;
      }
      if (evals_host[j] > overlap_threshold) kept.push_back(j);
    }
    if (kept.empty() || (!is_smeared && kept.size() < n_alpha)) {
      error = "periodic k-point basis has fewer linearly independent orbitals than alpha electrons";
      return false;
    }
    nmo_k[m] = kept.size();
    min_nmo = std::min(min_nmo, kept.size());
    std::vector<cuDoubleComplex> x_col(nbf * kept.size());
    for (std::size_t r = 0; r < kept.size(); ++r) {
      const std::size_t col = kept[r];
      const double inv_sqrt = 1.0 / std::sqrt(evals_host[col]);
      for (std::size_t i = 0; i < nbf; ++i) {
        const auto u = eig_host[col * nbf + i];
        x_col[r * nbf + i] = make_z64(u.x * inv_sqrt, u.y * inv_sqrt);
      }
    }
    if (!d_xmat_k[m].upload(x_col.data(), x_col.size(), error)) return false;

    h_kin_col_k[m] = hermitian_row_to_col(one_e.kinetic_k[m]);
    h_nuc_col_k[m] = hermitian_row_to_col(one_e.nuclear_k[m]);
    h_hcore_col_k[m].resize(nbf * nbf);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      h_hcore_col_k[m][i] = make_z64(h_kin_col_k[m][i].x + h_nuc_col_k[m][i].x,
                                     h_kin_col_k[m][i].y + h_nuc_col_k[m][i].y);
    }
    if (!d_hcore_k[m].upload(h_hcore_col_k[m].data(), h_hcore_col_k[m].size(), error)) return false;
  }

  std::vector<DeviceBuffer<double>> d_L_re(nk), d_L_im(nk);
  for (std::size_t m = 0; m < nk; ++m) {
    if (!d_L_re[m].upload(df.three_center_fit_re[m].data(), df.three_center_fit_re[m].size(),
                          error) ||
        !d_L_im[m].upload(df.three_center_fit_im[m].data(), df.three_center_fit_im[m].size(),
                          error)) {
      return false;
    }
  }
  DeviceBuffer<double> d_points, d_weights, d_cart_to_ao;
  DeviceBuffer<DeviceShellDesc> d_shells;
  DeviceBuffer<DevicePrim> d_prims;
  DeviceBuffer<DeviceCartExp> d_cart_exps;
  DeviceBuffer<DeviceTrans> d_trans;
  if (!d_points.upload(grid.points.data(), grid.points.size(), error) ||
      !d_weights.upload(grid.weights.data(), grid.weights.size(), error) ||
      !d_cart_to_ao.upload(h_cart_to_ao.data(), h_cart_to_ao.size(), error) ||
      !d_shells.upload(h_shells.data(), h_shells.size(), error) ||
      !d_prims.upload(h_prims.data(), h_prims.size(), error) ||
      !d_cart_exps.upload(h_cart_exps.data(), h_cart_exps.size(), error) ||
      !d_trans.upload(h_trans.data(), h_trans.size(), error)) {
    return false;
  }

  const std::size_t npts = grid.size();
  const std::size_t xc_tile_cap = std::min(npts, kCudaXcTilePoints);

  std::vector<DeviceBuffer<cuDoubleComplex>> d_density_a_k(nk), d_density_b_k(nk),
      d_density_tot_k(nk);
  std::vector<DeviceBuffer<cuDoubleComplex>> d_fock_a_k(nk), d_fock_b_k(nk), d_j_k(nk);
  std::vector<DeviceBuffer<cuDoubleComplex>> d_vxc_a_k(nk), d_vxc_b_k(nk);
  std::vector<DeviceBuffer<cuDoubleComplex>> d_k_a_k, d_k_b_k, d_overlap_k, d_m_exx_pair;
  DeviceBuffer<cuDoubleComplex> d_exx_tbuf;
  std::size_t max_exx_rank = 0;
  for (std::size_t m = 0; m < nk; ++m) {
    if (!d_density_a_k[m].allocate(nbf * nbf, error) ||
        !d_density_b_k[m].allocate(nbf * nbf, error) ||
        !d_density_tot_k[m].allocate(nbf * nbf, error) ||
        !d_fock_a_k[m].allocate(nbf * nbf, error) || !d_fock_b_k[m].allocate(nbf * nbf, error) ||
        !d_j_k[m].allocate(nbf * nbf, error) || !d_vxc_a_k[m].allocate(nbf * nbf, error) ||
        !d_vxc_b_k[m].allocate(nbf * nbf, error)) {
      return false;
    }
  }
  if (has_exx) {
    d_k_a_k.resize(nk);
    d_k_b_k.resize(nk);
    d_overlap_k.resize(nk);
    for (std::size_t m = 0; m < nk; ++m) {
      const auto s_col = hermitian_row_to_col(one_e.overlap_k[m]);
      if (!d_k_a_k[m].allocate(nbf * nbf, error) || !d_k_b_k[m].allocate(nbf * nbf, error) ||
          !d_overlap_k[m].upload(s_col.data(), s_col.size(), error)) {
        return false;
      }
    }
    for (const auto& qb : exx_df.q_blocks) max_exx_rank = std::max(max_exx_rank, qb.rank);
    if (max_exx_rank > 0u) {
      if (!d_exx_tbuf.allocate(nbf * max_exx_rank * nbf, error)) return false;
    }
    d_m_exx_pair.resize(nk * nk);
    for (std::size_t m = 0; m < nk; ++m) {
      for (std::size_t n = 0; n < nk; ++n) {
        const std::size_t pidx = m * nk + n;
        const std::size_t rank = exx_df.q_blocks[exx_df.pair_to_q[pidx]].rank;
        if (rank == 0u) continue;
        const std::size_t elems = nbf * rank * nbf;
        std::vector<cuDoubleComplex> m_host(elems);
        const double* lr = exx_df.l_pair_re[pidx].data();
        const double* li = exx_df.l_pair_im[pidx].data();
        for (std::size_t i = 0; i < elems; ++i) {
          m_host[i] = make_z64(lr[i], -li[i]);
        }
        if (!d_m_exx_pair[pidx].upload(m_host.data(), elems, error)) return false;
      }
    }
  }

  DeviceBuffer<cuDoubleComplex> d_temp_nbf_nmo, d_fprime, d_cmat, d_vxc_tmp;
  DeviceBuffer<cuDoubleComplex> d_u_dphi, d_yx, d_yy, d_yz, d_amat;
  DeviceBuffer<double> d_rho_a_buf, d_gax_buf, d_gay_buf, d_gaz_buf, d_tau_a_buf;
  DeviceBuffer<double> d_rho_b_buf, d_gbx_buf, d_gby_buf, d_gbz_buf, d_tau_b_buf;
  DeviceBuffer<double> d_xc_derivs_a, d_xc_derivs_b;
  DeviceBuffer<double> d_d_re, d_d_im, d_q, d_j_re, d_j_im;
  DeviceBuffer<double> d_block_exc, d_block_nel, d_exc_nel_accum;
  DeviceBuffer<double> d_prog_features;
  DeviceBuffer<DevicePointValue> d_prog_vals;
  DeviceBuffer<int> d_xc_err;
  const std::size_t max_xc_blocks = (xc_tile_cap + kXcBlockThreads - 1u) / kXcBlockThreads;
  const bool need_grad_y = (is_r2scan || options.compute_forces || options.compute_stress);
  if (!d_temp_nbf_nmo.allocate(nbf * nbf, error) || !d_fprime.allocate(nbf * nbf, error) ||
      !d_cmat.allocate(nbf * nbf, error) || !d_vxc_tmp.allocate(nbf * nbf, error) ||
      !d_u_dphi.allocate(xc_tile_cap * nbf, error) ||
      !d_yx.allocate(need_grad_y ? xc_tile_cap * nbf : 1u, error) ||
      !d_yy.allocate(need_grad_y ? xc_tile_cap * nbf : 1u, error) ||
      !d_yz.allocate(need_grad_y ? xc_tile_cap * nbf : 1u, error) ||
      !d_amat.allocate(xc_tile_cap * nbf, error) || !d_rho_a_buf.allocate(xc_tile_cap, error) ||
      !d_gax_buf.allocate(xc_tile_cap, error) || !d_gay_buf.allocate(xc_tile_cap, error) ||
      !d_gaz_buf.allocate(xc_tile_cap, error) || !d_tau_a_buf.allocate(xc_tile_cap, error) ||
      !d_rho_b_buf.allocate(xc_tile_cap, error) || !d_gbx_buf.allocate(xc_tile_cap, error) ||
      !d_gby_buf.allocate(xc_tile_cap, error) || !d_gbz_buf.allocate(xc_tile_cap, error) ||
      !d_tau_b_buf.allocate(xc_tile_cap, error) ||
      !d_xc_derivs_a.allocate(6u * xc_tile_cap, error) ||
      !d_xc_derivs_b.allocate(6u * xc_tile_cap, error) ||
      !d_prog_features.allocate(cuda_program ? 10u * xc_tile_cap : 1u, error) ||
      !d_prog_vals.allocate(cuda_program ? xc_tile_cap : 1u, error) ||
      !d_d_re.allocate(df.nbf_pair, error) || !d_d_im.allocate(df.nbf_pair, error) ||
      !d_q.allocate(std::max<std::size_t>(1u, df.metric_rank), error) ||
      !d_j_re.allocate(df.nbf_pair, error) || !d_j_im.allocate(df.nbf_pair, error) ||
      !d_block_exc.allocate(std::max<std::size_t>(1u, max_xc_blocks), error) ||
      !d_block_nel.allocate(std::max<std::size_t>(1u, max_xc_blocks), error) ||
      !d_exc_nel_accum.allocate(2u, error) || !d_xc_err.allocate(1u, error)) {
    return false;
  }

  std::vector<DeviceBuffer<cuDoubleComplex>> d_cmat_a_k, d_cmat_b_k;
  DeviceBuffer<cuDoubleComplex> d_cmat_scaled;
  DeviceBuffer<double> d_occ_weights;
  std::vector<std::vector<double>> eps_a_k(nk), eps_b_k(nk);
  detail::PeriodicSmearedOccupationResult smeared_alpha, smeared_beta;
  double current_entropy = 0.0;
  double current_fermi_alpha = 0.0;
  double current_fermi_beta = 0.0;
  if (is_smeared) {
    double total_spin_cap = 0.0;
    d_cmat_a_k.resize(nk);
    d_cmat_b_k.resize(nk);
    for (std::size_t m = 0; m < nk; ++m) {
      total_spin_cap += k_weights[m] * static_cast<double>(nmo_k[m]);
      eps_a_k[m].resize(nmo_k[m], 0.0);
      eps_b_k[m].resize(nmo_k[m], 0.0);
      if (!d_cmat_a_k[m].allocate(nbf * nmo_k[m], error) ||
          !d_cmat_b_k[m].allocate(nbf * nmo_k[m], error)) {
        return false;
      }
    }
    if (target_n_alpha > total_spin_cap + 1.0e-12) {
      error =
          "periodic k-point basis has fewer linearly independent orbitals than required for alpha "
          "electron count";
      return false;
    }
    if (!d_cmat_scaled.allocate(nbf * nbf, error) || !d_occ_weights.allocate(nbf, error)) {
      return false;
    }
  }

  const std::size_t ao_bytes_per_pt = 4u * nk * nbf * sizeof(cuDoubleComplex);
  bool cache_ao_on_device =
      (npts > 0u && ao_bytes_per_pt > 0u && npts <= kMaxDeviceAoCacheBytes / ao_bytes_per_pt);
  DeviceBuffer<cuDoubleComplex> d_phi, d_gx, d_gy, d_gz;
  if (cache_ao_on_device) {
    std::string cache_err;
    if (!d_phi.allocate(nk * npts * nbf, cache_err) || !d_gx.allocate(nk * npts * nbf, cache_err) ||
        !d_gy.allocate(nk * npts * nbf, cache_err) || !d_gz.allocate(nk * npts * nbf, cache_err)) {
      d_phi.reset();
      d_gx.reset();
      d_gy.reset();
      d_gz.reset();
      (void)cudaGetLastError();
      cache_ao_on_device = false;
    }
  }
  if (!cache_ao_on_device) {
    if (!d_phi.allocate(xc_tile_cap * nbf, error) || !d_gx.allocate(xc_tile_cap * nbf, error) ||
        !d_gy.allocate(xc_tile_cap * nbf, error) || !d_gz.allocate(xc_tile_cap * nbf, error)) {
      return false;
    }
  }
  if (cache_ao_on_device) {
    const int ao_blocks = static_cast<int>((npts + kAoBlockThreads - 1u) / kAoBlockThreads);
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t koff = m * npts * nbf;
      const auto& kf = kpoints[m].fractional;
      periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
          dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
          d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
          static_cast<std::uint32_t>(h_trans.size()), d_points.ptr, npts, nbf, kf[0], kf[1], kf[2],
          d_phi.ptr + koff, d_gx.ptr + koff, d_gy.ptr + koff, d_gz.ptr + koff);
    }
    const cudaError_t kst = cudaGetLastError();
    if (kst != cudaSuccess) {
      error =
          std::string("periodic k-point UKS AO kernel launch failed: ") + cudaGetErrorString(kst);
      return false;
    }
  }

  const int mat_blocks = static_cast<int>((nbf * nbf + 127u) / 128u);

  auto eval_fock_and_energy_uks_cuda =
      [&](double& e_tot_out, double& e_kin_out, double& e_nuc_out, double& e_hartree_out,
          double& e_exx_out, double& e_xc_out, double& quad_e_out,
          std::vector<std::vector<cuDoubleComplex>>& h_da_col_k,
          std::vector<std::vector<cuDoubleComplex>>& h_db_col_k,
          std::vector<std::vector<cuDoubleComplex>>& h_fa_col_k,
          std::vector<std::vector<cuDoubleComplex>>& h_fb_col_k) -> bool {
    const double one_d = 1.0;
    const double zero_d = 0.0;
    const cuDoubleComplex one_z = make_z64(1.0, 0.0);
    const cuDoubleComplex zero_z = make_z64(0.0, 0.0);

    // 0. Total density D_tot(k) = D_alpha(k) + D_beta(k).
    for (std::size_t m = 0; m < nk; ++m) {
      sum_two_complex_matrices_kernel<<<mat_blocks, 128>>>(
          d_density_a_k[m].ptr, d_density_b_k[m].ptr, d_density_tot_k[m].ptr, nbf * nbf);
    }

    // 1. Device-resident RS-GDF Coulomb J[D_tot](k).
    if (df.metric_rank > 0u && df.nbf_pair > 0u) {
      const int rank_i = static_cast<int>(df.metric_rank);
      const int pair_i = static_cast<int>(df.nbf_pair);
      for (std::size_t m = 0; m < nk; ++m) {
        pack_hermitian_kpoint_density_kernel<<<mat_blocks, 128>>>(
            d_density_tot_k[m].ptr, kpoints[m].weight, d_d_re.ptr, d_d_im.ptr, nbf);
        const double beta_q = (m == 0u) ? 0.0 : 1.0;
        if (cublasDgemv(cublas.handle, CUBLAS_OP_N, rank_i, pair_i, &one_d, d_L_re[m].ptr, rank_i,
                        d_d_re.ptr, 1, &beta_q, d_q.ptr, 1) != CUBLAS_STATUS_SUCCESS ||
            cublasDgemv(cublas.handle, CUBLAS_OP_N, rank_i, pair_i, &one_d, d_L_im[m].ptr, rank_i,
                        d_d_im.ptr, 1, &one_d, d_q.ptr, 1) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS k-point UKS RS-GDF forward contraction failed";
          return false;
        }
      }
      for (std::size_t m = 0; m < nk; ++m) {
        if (cublasDgemv(cublas.handle, CUBLAS_OP_T, rank_i, pair_i, &one_d, d_L_re[m].ptr, rank_i,
                        d_q.ptr, 1, &zero_d, d_j_re.ptr, 1) != CUBLAS_STATUS_SUCCESS ||
            cublasDgemv(cublas.handle, CUBLAS_OP_T, rank_i, pair_i, &one_d, d_L_im[m].ptr, rank_i,
                        d_q.ptr, 1, &zero_d, d_j_im.ptr, 1) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS k-point UKS RS-GDF back contraction failed";
          return false;
        }
        unpack_hermitian_kpoint_j_kernel<<<mat_blocks, 128>>>(d_j_re.ptr, d_j_im.ptr, d_j_k[m].ptr,
                                                              nbf);
      }
    } else {
      for (std::size_t m = 0; m < nk; ++m) {
        if (cudaMemset(d_j_k[m].ptr, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess) {
          error = "cudaMemset J(k) failed in periodic k-point UKS CUDA";
          return false;
        }
      }
    }

    // 2. Device-resident spin-polarized complex Bloch XC integration.
    for (std::size_t m = 0; m < nk; ++m) {
      if (cudaMemset(d_vxc_a_k[m].ptr, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess ||
          cudaMemset(d_vxc_b_k[m].ptr, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess) {
        error = "cudaMemset V_xc(k) failed in periodic k-point UKS CUDA";
        return false;
      }
    }
    if (cudaMemset(d_xc_err.ptr, 0, sizeof(int)) != cudaSuccess ||
        cudaMemset(d_exc_nel_accum.ptr, 0, 2u * sizeof(double)) != cudaSuccess) {
      error = "cudaMemset XC accumulator failed in periodic k-point UKS CUDA";
      return false;
    }

    double exc_sum = 0.0;
    double nel_sum = 0.0;
    for (std::size_t offset = 0; offset < npts; offset += kCudaXcTilePoints) {
      const std::size_t count = std::min(kCudaXcTilePoints, npts - offset);
      const int count_i = static_cast<int>(count);
      const int ao_blocks = static_cast<int>((count + kAoBlockThreads - 1u) / kAoBlockThreads);
      const int xc_blocks = static_cast<int>((count + kXcBlockThreads - 1u) / kXcBlockThreads);

      // Pass 1: Accumulate alpha & beta cell-periodic density features across k-points.
      for (std::size_t m = 0; m < nk; ++m) {
        const cuDoubleComplex* tile_phi = nullptr;
        const cuDoubleComplex* tile_gx = nullptr;
        const cuDoubleComplex* tile_gy = nullptr;
        const cuDoubleComplex* tile_gz = nullptr;
        if (cache_ao_on_device) {
          const std::size_t base = (m * npts + offset) * nbf;
          tile_phi = d_phi.ptr + base;
          tile_gx = d_gx.ptr + base;
          tile_gy = d_gy.ptr + base;
          tile_gz = d_gz.ptr + base;
        } else {
          const auto& kf = kpoints[m].fractional;
          periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
              dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
              d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
              static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf,
              kf[0], kf[1], kf[2], d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
          tile_phi = d_phi.ptr;
          tile_gx = d_gx.ptr;
          tile_gy = d_gy.ptr;
          tile_gz = d_gz.ptr;
        }
        auto accum_spin = [&](const cuDoubleComplex* d_dens_m, double* rho_b, double* gx_b,
                              double* gy_b, double* gz_b, double* tau_b) -> bool {
          if (zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, tile_phi, nbf_i, &zero_z, d_u_dphi.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS UKS D_sigma(k)^T * Phi(k) failed";
            return false;
          }
          if (is_r2scan) {
            if (zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                           d_dens_m, nbf_i, tile_gx, nbf_i, &zero_z, d_yx.ptr,
                           nbf_i) != CUBLAS_STATUS_SUCCESS ||
                zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                           d_dens_m, nbf_i, tile_gy, nbf_i, &zero_z, d_yy.ptr,
                           nbf_i) != CUBLAS_STATUS_SUCCESS ||
                zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                           d_dens_m, nbf_i, tile_gz, nbf_i, &zero_z, d_yz.ptr,
                           nbf_i) != CUBLAS_STATUS_SUCCESS) {
              error = "cuBLAS UKS meta-GGA D_sigma(k)^T * grad Phi(k) failed";
              return false;
            }
          }
          periodic_xc_density_accum_kpoint_kernel<<<xc_blocks, kXcBlockThreads>>>(
              tile_phi, tile_gx, tile_gy, tile_gz, d_u_dphi.ptr, d_yx.ptr, d_yy.ptr, d_yz.ptr,
              kpoints[m].weight, count, nbf, is_r2scan, m == 0u, rho_b, gx_b, gy_b, gz_b, tau_b);
          return true;
        };
        if (!accum_spin(d_density_a_k[m].ptr, d_rho_a_buf.ptr, d_gax_buf.ptr, d_gay_buf.ptr,
                        d_gaz_buf.ptr, d_tau_a_buf.ptr) ||
            !accum_spin(d_density_b_k[m].ptr, d_rho_b_buf.ptr, d_gbx_buf.ptr, d_gby_buf.ptr,
                        d_gbz_buf.ptr, d_tau_b_buf.ptr)) {
          return false;
        }
      }

      launch_periodic_xc_point_uks(
          xc_blocks, d_rho_a_buf.ptr, d_gax_buf.ptr, d_gay_buf.ptr, d_gaz_buf.ptr, d_tau_a_buf.ptr,
          d_rho_b_buf.ptr, d_gbx_buf.ptr, d_gby_buf.ptr, d_gbz_buf.ptr, d_tau_b_buf.ptr,
          d_weights.ptr + offset, count, xc_func, options.exchange_sr_omega, is_r2scan,
          cuda_program, d_prog_features.ptr, d_prog_vals.ptr, d_xc_derivs_a.ptr, d_xc_derivs_b.ptr,
          d_block_exc.ptr, d_block_nel.ptr, d_xc_err.ptr);

      accumulate_block_exc_nel_kernel<<<1, 256>>>(d_block_exc.ptr, d_block_nel.ptr, xc_blocks,
                                                  d_exc_nel_accum.ptr);

      // Pass 2: Contract V_xc^alpha(k) and V_xc^beta(k).
      const int elem_blocks = static_cast<int>((count * nbf + 127u) / 128u);
      for (std::size_t m = 0; m < nk; ++m) {
        const cuDoubleComplex* tile_phi = nullptr;
        const cuDoubleComplex* tile_gx = nullptr;
        const cuDoubleComplex* tile_gy = nullptr;
        const cuDoubleComplex* tile_gz = nullptr;
        if (cache_ao_on_device) {
          const std::size_t base = (m * npts + offset) * nbf;
          tile_phi = d_phi.ptr + base;
          tile_gx = d_gx.ptr + base;
          tile_gy = d_gy.ptr + base;
          tile_gz = d_gz.ptr + base;
        } else {
          const auto& kf = kpoints[m].fractional;
          periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
              dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
              d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
              static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf,
              kf[0], kf[1], kf[2], d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
          tile_phi = d_phi.ptr;
          tile_gx = d_gx.ptr;
          tile_gy = d_gy.ptr;
          tile_gz = d_gz.ptr;
        }
        auto contract_spin_vxc = [&](const double* d_xc_d, cuDoubleComplex* d_vxc_m) -> bool {
          periodic_xc_vxc_weight_kpoint_kernel<<<elem_blocks, 128>>>(
              tile_phi, tile_gx, tile_gy, tile_gz, d_xc_d, count, nbf, is_r2scan, d_amat.ptr,
              d_yx.ptr, d_yy.ptr, d_yz.ptr);
          if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                         d_amat.ptr, nbf_i, tile_phi, nbf_i, &one_z, d_vxc_m,
                         nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS k-point UKS V_xc contraction failed";
            return false;
          }
          if (is_r2scan) {
            if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                           d_yx.ptr, nbf_i, tile_gx, nbf_i, &one_z, d_vxc_m,
                           nbf_i) != CUBLAS_STATUS_SUCCESS ||
                zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                           d_yy.ptr, nbf_i, tile_gy, nbf_i, &one_z, d_vxc_m,
                           nbf_i) != CUBLAS_STATUS_SUCCESS ||
                zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                           d_yz.ptr, nbf_i, tile_gz, nbf_i, &one_z, d_vxc_m,
                           nbf_i) != CUBLAS_STATUS_SUCCESS) {
              error = "cuBLAS k-point UKS meta-GGA tau V_xc contraction failed";
              return false;
            }
          }
          return true;
        };
        if (!contract_spin_vxc(d_xc_derivs_a.ptr, d_vxc_a_k[m].ptr) ||
            !contract_spin_vxc(d_xc_derivs_b.ptr, d_vxc_b_k[m].ptr)) {
          return false;
        }
      }
    }

    int host_xc_err = 0;
    double host_exc_nel[2]{0.0, 0.0};
    if (!d_xc_err.download(&host_xc_err, 1u, error) ||
        !d_exc_nel_accum.download(host_exc_nel, 2u, error)) {
      return false;
    }
    exc_sum = host_exc_nel[0];
    nel_sum = host_exc_nel[1];
    if (host_xc_err != 0) {
      error = "periodic k-point UKS CUDA XC evaluator rejected density feature";
      return false;
    }

    e_kin_out = 0.0;
    e_nuc_out = 0.0;
    e_hartree_out = 0.0;
    e_exx_out = 0.0;
    e_xc_out = exc_sum;
    quad_e_out = nel_sum;
    h_da_col_k.resize(nk);
    h_db_col_k.resize(nk);
    h_fa_col_k.resize(nk);
    h_fb_col_k.resize(nk);
    std::vector<cuDoubleComplex> h_j_col(nbf * nbf);
    std::vector<cuDoubleComplex> h_dtot_col(nbf * nbf);
    std::vector<cuDoubleComplex> h_ka_col(has_exx ? nbf * nbf : 0u);
    std::vector<cuDoubleComplex> h_kb_col(has_exx ? nbf * nbf : 0u);

    auto build_spin_exx_k = [&](std::size_t m,
                                const std::vector<DeviceBuffer<cuDoubleComplex>>& d_dens_k,
                                cuDoubleComplex* d_k_m, bool skip_zero) -> bool {
      if (cudaMemset(d_k_m, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess) {
        error = "cudaMemset d_k_m failed in periodic k-point UKS hybrid CUDA";
        return false;
      }
      if (skip_zero) return true;
      for (std::size_t n = 0; n < nk; ++n) {
        const std::size_t pidx = m * nk + n;
        const std::size_t rank = exx_df.q_blocks[exx_df.pair_to_q[pidx]].rank;
        if (rank == 0u) continue;
        const int rank_nbf = static_cast<int>(rank * nbf);
        const cuDoubleComplex wn_z = make_z64(kpoints[n].weight, 0.0);
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_C, CUBLAS_OP_N, nbf_i, rank_nbf, nbf_i, &one_z,
                       d_dens_k[n].ptr, nbf_i, d_m_exx_pair[pidx].ptr, nbf_i, &zero_z,
                       d_exx_tbuf.ptr, nbf_i) != CUBLAS_STATUS_SUCCESS ||
            zgemm_cuda(cublas.handle, CUBLAS_OP_C, CUBLAS_OP_N, nbf_i, nbf_i, rank_nbf, &wn_z,
                       d_exx_tbuf.ptr, rank_nbf, d_m_exx_pair[pidx].ptr, rank_nbf, &one_z, d_k_m,
                       nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS k-point UKS RS-GDF exact-exchange K(k) contraction failed";
          return false;
        }
      }
      if (is_pbe0) {
        const cuDoubleComplex mad_z = make_z64(madelung_const, 0.0);
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, nbf_i, nbf_i, &one_z,
                       d_overlap_k[m].ptr, nbf_i, d_dens_k[m].ptr, nbf_i, &zero_z,
                       d_temp_nbf_nmo.ptr, nbf_i) != CUBLAS_STATUS_SUCCESS ||
            zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, nbf_i, nbf_i, &mad_z,
                       d_temp_nbf_nmo.ptr, nbf_i, d_overlap_k[m].ptr, nbf_i, &one_z, d_k_m,
                       nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS k-point UKS Madelung S*D*S contraction failed";
          return false;
        }
      }
      return true;
    };

    for (std::size_t m = 0; m < nk; ++m) {
      hermitian_vxc_finalize_kernel<<<mat_blocks, 128>>>(d_vxc_a_k[m].ptr, d_vxc_tmp.ptr, nbf);
      sum_three_complex_matrices_kernel<<<mat_blocks, 128>>>(
          d_hcore_k[m].ptr, d_j_k[m].ptr, d_vxc_tmp.ptr, d_fock_a_k[m].ptr, nbf * nbf);
      hermitian_vxc_finalize_kernel<<<mat_blocks, 128>>>(d_vxc_b_k[m].ptr, d_vxc_tmp.ptr, nbf);
      sum_three_complex_matrices_kernel<<<mat_blocks, 128>>>(
          d_hcore_k[m].ptr, d_j_k[m].ptr, d_vxc_tmp.ptr, d_fock_b_k[m].ptr, nbf * nbf);
      if (has_exx) {
        if (!build_spin_exx_k(m, d_density_a_k, d_k_a_k[m].ptr, false) ||
            !build_spin_exx_k(m, d_density_b_k, d_k_b_k[m].ptr, n_beta == 0u)) {
          return false;
        }
        axpy_complex_kernel<<<mat_blocks, 128>>>(d_fock_a_k[m].ptr, d_k_a_k[m].ptr, -ax, nbf * nbf);
        axpy_complex_kernel<<<mat_blocks, 128>>>(d_fock_b_k[m].ptr, d_k_b_k[m].ptr, -ax, nbf * nbf);
      }
      h_da_col_k[m].resize(nbf * nbf);
      h_db_col_k[m].resize(nbf * nbf);
      h_fa_col_k[m].resize(nbf * nbf);
      h_fb_col_k[m].resize(nbf * nbf);
      if (!d_density_a_k[m].download(h_da_col_k[m].data(), nbf * nbf, error) ||
          !d_density_b_k[m].download(h_db_col_k[m].data(), nbf * nbf, error) ||
          !d_fock_a_k[m].download(h_fa_col_k[m].data(), nbf * nbf, error) ||
          !d_fock_b_k[m].download(h_fb_col_k[m].data(), nbf * nbf, error) ||
          !d_j_k[m].download(h_j_col.data(), nbf * nbf, error)) {
        return false;
      }
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        h_dtot_col[i] = make_z64(h_da_col_k[m][i].x + h_db_col_k[m][i].x,
                                 h_da_col_k[m][i].y + h_db_col_k[m][i].y);
      }
      const double wk = kpoints[m].weight;
      e_kin_out += wk * trace_hermitian_col(h_dtot_col, h_kin_col_k[m]);
      e_nuc_out += wk * trace_hermitian_col(h_dtot_col, h_nuc_col_k[m]);
      e_hartree_out += 0.5 * wk * trace_hermitian_col(h_dtot_col, h_j_col);
      if (has_exx) {
        if (!d_k_a_k[m].download(h_ka_col.data(), nbf * nbf, error) ||
            !d_k_b_k[m].download(h_kb_col.data(), nbf * nbf, error)) {
          return false;
        }
        e_exx_out += (-0.5 * ax) * wk *
                     (trace_hermitian_col(h_da_col_k[m], h_ka_col) +
                      trace_hermitian_col(h_db_col_k[m], h_kb_col));
      }
    }
    e_tot_out =
        one_e.ion_ewald_energy + e_kin_out + e_nuc_out + e_hartree_out + e_exx_out + e_xc_out;
    return true;
  };

  auto build_smeared_kpoint_uks_densities =
      [&](const std::vector<DeviceBuffer<cuDoubleComplex>>& fa_k,
          const std::vector<DeviceBuffer<cuDoubleComplex>>& fb_k, bool write_densities) -> bool {
    const cuDoubleComplex one_z = make_z64(1.0, 0.0);
    const cuDoubleComplex zero_z = make_z64(0.0, 0.0);
    for (std::size_t m = 0; m < nk; ++m) {
      if (!diagonalize_canonical_roothaan_kpoint_cuda(
              cublas.handle, cusolver.handle, cusolver.params, fa_k[m].ptr, d_xmat_k[m].ptr, nbf,
              nmo_k[m], d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr, d_cmat_a_k[m].ptr,
              d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(), heevd_hbytes, d_info.ptr,
              error) ||
          !d_eig_vals.download(eps_a_k[m].data(), nmo_k[m], error) ||
          !diagonalize_canonical_roothaan_kpoint_cuda(
              cublas.handle, cusolver.handle, cusolver.params, fb_k[m].ptr, d_xmat_k[m].ptr, nbf,
              nmo_k[m], d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr, d_cmat_b_k[m].ptr,
              d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(), heevd_hbytes, d_info.ptr,
              error) ||
          !d_eig_vals.download(eps_b_k[m].data(), nmo_k[m], error)) {
        return false;
      }
    }
    if (!detail::solve_periodic_smeared_spin_occupations(
            options.occupation_scheme, options.smearing_width_eh, target_n_alpha, eps_a_k,
            k_weights, smeared_alpha, error) ||
        !detail::solve_periodic_smeared_spin_occupations(options.occupation_scheme,
                                                         options.smearing_width_eh, target_n_beta,
                                                         eps_b_k, k_weights, smeared_beta, error)) {
      return false;
    }
    current_entropy = smeared_alpha.entropy_energy + smeared_beta.entropy_energy;
    current_fermi_alpha = smeared_alpha.fermi_level;
    current_fermi_beta = smeared_beta.fermi_level;
    if (!write_densities) return true;
    auto write_spin = [&](const std::vector<DeviceBuffer<cuDoubleComplex>>& cmats,
                          const std::vector<std::vector<double>>& occs,
                          std::vector<DeviceBuffer<cuDoubleComplex>>& dens) -> bool {
      for (std::size_t m = 0; m < nk; ++m) {
        const std::size_t nmo_m = nmo_k[m];
        if (!d_occ_weights.upload(occs[m].data(), nmo_m, error)) return false;
        const int blocks = static_cast<int>((nmo_m * nbf + 127u) / 128u);
        scale_complex_occ_columns_kernel<<<blocks, 128>>>(cmats[m].ptr, d_occ_weights.ptr,
                                                          d_cmat_scaled.ptr, nbf, nmo_m);
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i,
                       static_cast<int>(nmo_m), &one_z, d_cmat_scaled.ptr, nbf_i, cmats[m].ptr,
                       nbf_i, &zero_z, dens[m].ptr, nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS smeared UKS complex density build D_sigma(k) failed";
          return false;
        }
      }
      return true;
    };
    return write_spin(d_cmat_a_k, smeared_alpha.occupations_k, d_density_a_k) &&
           write_spin(d_cmat_b_k, smeared_beta.occupations_k, d_density_b_k);
  };

  if (is_smeared) {
    if (!build_smeared_kpoint_uks_densities(d_hcore_k, d_hcore_k, /*write_densities=*/true)) {
      return false;
    }
  } else {
    for (std::size_t m = 0; m < nk; ++m) {
      if (!solve_canonical_roothaan_spin_kpoint_cuda(
              cublas.handle, cusolver.handle, cusolver.params, d_hcore_k[m].ptr, d_xmat_k[m].ptr,
              nbf, nmo_k[m], n_alpha, d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr, d_cmat.ptr,
              d_density_a_k[m].ptr, d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(),
              heevd_hbytes, d_info.ptr, error) ||
          !solve_canonical_roothaan_spin_kpoint_cuda(
              cublas.handle, cusolver.handle, cusolver.params, d_hcore_k[m].ptr, d_xmat_k[m].ptr,
              nbf, nmo_k[m], n_beta, d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr, d_cmat.ptr,
              d_density_b_k[m].ptr, d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(),
              heevd_hbytes, d_info.ptr, error)) {
        return false;
      }
    }
  }

  std::vector<std::vector<cuDoubleComplex>> h_da_col_k, h_db_col_k, h_fa_col_k, h_fb_col_k;
  std::vector<std::vector<cuDoubleComplex>> prev_da_col_k, prev_db_col_k;
  double e_internal = 0.0, e_kin = 0.0, e_nuc = 0.0, e_hartree = 0.0, e_exx = 0.0, e_xc = 0.0,
         quad_e = 0.0;
  if (!eval_fock_and_energy_uks_cuda(e_internal, e_kin, e_nuc, e_hartree, e_exx, e_xc, quad_e,
                                     h_da_col_k, h_db_col_k, h_fa_col_k, h_fb_col_k)) {
    return false;
  }
  double e_tot = e_internal + current_entropy;

  scf::solver::Diis diis(options.diis_history == 0u ? 8u : options.diis_history,
                         /*normalize_metric=*/true);
  const std::size_t spin_flat_len = 2u * nk * nbf * nbf;

  bool converged = false;
  unsigned iter = 0;
  double d_e = std::numeric_limits<double>::infinity();
  double d_rms = std::numeric_limits<double>::infinity();
  double res_rms = std::numeric_limits<double>::infinity();

  for (unsigned it = 1u; it <= options.max_iterations; ++it) {
    iter = it;
    const double prev_e = e_tot;
    prev_da_col_k = h_da_col_k;
    prev_db_col_k = h_db_col_k;

    std::vector<double> flat_f;
    std::vector<double> flat_err;
    flat_f.reserve(2u * spin_flat_len);
    flat_err.reserve(2u * spin_flat_len);
    double err_norm_sq = 0.0;
    for (std::size_t m = 0; m < nk; ++m) {
      const auto fa_row = hermitian_col_to_row(h_fa_col_k[m]);
      const auto da_row = hermitian_col_to_row(h_da_col_k[m]);
      for (const auto& z : h_fa_col_k[m]) {
        flat_f.push_back(z.x);
        flat_f.push_back(z.y);
      }
      err_norm_sq += append_commutator_residual_kpoint(fa_row, one_e.overlap_k[m], da_row, nbf,
                                                       kpoints[m].weight, flat_err);
    }
    for (std::size_t m = 0; m < nk; ++m) {
      const auto fb_row = hermitian_col_to_row(h_fb_col_k[m]);
      const auto db_row = hermitian_col_to_row(h_db_col_k[m]);
      for (const auto& z : h_fb_col_k[m]) {
        flat_f.push_back(z.x);
        flat_f.push_back(z.y);
      }
      err_norm_sq += append_commutator_residual_kpoint(fb_row, one_e.overlap_k[m], db_row, nbf,
                                                       kpoints[m].weight, flat_err);
    }
    res_rms = std::sqrt(err_norm_sq / static_cast<double>(std::max<std::size_t>(1u, nbf * nbf)));

    if (it > 1u && std::abs(d_e) <= options.energy_tolerance &&
        d_rms <= options.density_tolerance &&
        res_rms <= std::max(options.density_tolerance * 10.0, 1.0e-7)) {
      converged = true;
      break;
    }

    const auto f_extrap = diis.update(flat_f, flat_err);

    std::vector<cuDoubleComplex> f_upload(nbf * nbf);
    for (std::size_t m = 0; m < nk; ++m) {
      const std::size_t base_a = 2u * m * nbf * nbf;
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        f_upload[i] = make_z64(f_extrap[base_a + 2u * i], f_extrap[base_a + 2u * i + 1u]);
      }
      if (!d_fock_a_k[m].upload(f_upload.data(), f_upload.size(), error)) return false;
      const std::size_t base_b = spin_flat_len + base_a;
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        f_upload[i] = make_z64(f_extrap[base_b + 2u * i], f_extrap[base_b + 2u * i + 1u]);
      }
      if (!d_fock_b_k[m].upload(f_upload.data(), f_upload.size(), error)) return false;
    }
    if (is_smeared) {
      if (!build_smeared_kpoint_uks_densities(d_fock_a_k, d_fock_b_k, /*write_densities=*/true)) {
        return false;
      }
    } else {
      for (std::size_t m = 0; m < nk; ++m) {
        if (!solve_canonical_roothaan_spin_kpoint_cuda(
                cublas.handle, cusolver.handle, cusolver.params, d_fock_a_k[m].ptr, d_xmat_k[m].ptr,
                nbf, nmo_k[m], n_alpha, d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr,
                d_cmat.ptr, d_density_a_k[m].ptr, d_heevd_work.ptr, heevd_dbytes,
                h_heevd_work.data(), heevd_hbytes, d_info.ptr, error) ||
            !solve_canonical_roothaan_spin_kpoint_cuda(
                cublas.handle, cusolver.handle, cusolver.params, d_fock_b_k[m].ptr, d_xmat_k[m].ptr,
                nbf, nmo_k[m], n_beta, d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr, d_cmat.ptr,
                d_density_b_k[m].ptr, d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(),
                heevd_hbytes, d_info.ptr, error)) {
          return false;
        }
      }
    }

    if (!eval_fock_and_energy_uks_cuda(e_internal, e_kin, e_nuc, e_hartree, e_exx, e_xc, quad_e,
                                       h_da_col_k, h_db_col_k, h_fa_col_k, h_fb_col_k)) {
      return false;
    }
    e_tot = e_internal + current_entropy;
    d_e = e_tot - prev_e;
    double d_diff_sq = 0.0;
    for (std::size_t m = 0; m < nk; ++m) {
      const double wk = kpoints[m].weight;
      for (std::size_t i = 0; i < nbf * nbf; ++i) {
        const double dar = h_da_col_k[m][i].x - prev_da_col_k[m][i].x;
        const double dai = h_da_col_k[m][i].y - prev_da_col_k[m][i].y;
        const double dbr = h_db_col_k[m][i].x - prev_db_col_k[m][i].x;
        const double dbi = h_db_col_k[m][i].y - prev_db_col_k[m][i].y;
        d_diff_sq += wk * (dar * dar + dai * dai + dbr * dbr + dbi * dbi);
      }
    }
    d_rms = std::sqrt(d_diff_sq / static_cast<double>(std::max<std::size_t>(1u, nbf * nbf)));

    if (std::abs(d_e) <= options.energy_tolerance && d_rms <= options.density_tolerance) {
      double final_err_sq = 0.0;
      std::vector<double> tmp_err;
      for (std::size_t m = 0; m < nk; ++m) {
        const auto fa_row = hermitian_col_to_row(h_fa_col_k[m]);
        const auto da_row = hermitian_col_to_row(h_da_col_k[m]);
        const auto fb_row = hermitian_col_to_row(h_fb_col_k[m]);
        const auto db_row = hermitian_col_to_row(h_db_col_k[m]);
        final_err_sq += append_commutator_residual_kpoint(fa_row, one_e.overlap_k[m], da_row, nbf,
                                                          kpoints[m].weight, tmp_err);
        final_err_sq += append_commutator_residual_kpoint(fb_row, one_e.overlap_k[m], db_row, nbf,
                                                          kpoints[m].weight, tmp_err);
      }
      res_rms = std::sqrt(final_err_sq / static_cast<double>(std::max<std::size_t>(1u, nbf * nbf)));
      if (res_rms <= std::max(options.density_tolerance * 10.0, 1.0e-7)) {
        converged = true;
        break;
      }
    }
  }

  if (!converged) {
    double final_err_sq = 0.0;
    std::vector<double> tmp_err;
    for (std::size_t m = 0; m < nk; ++m) {
      const auto fa_row = hermitian_col_to_row(h_fa_col_k[m]);
      const auto da_row = hermitian_col_to_row(h_da_col_k[m]);
      const auto fb_row = hermitian_col_to_row(h_fb_col_k[m]);
      const auto db_row = hermitian_col_to_row(h_db_col_k[m]);
      final_err_sq += append_commutator_residual_kpoint(fa_row, one_e.overlap_k[m], da_row, nbf,
                                                        kpoints[m].weight, tmp_err);
      final_err_sq += append_commutator_residual_kpoint(fb_row, one_e.overlap_k[m], db_row, nbf,
                                                        kpoints[m].weight, tmp_err);
    }
    res_rms = std::sqrt(final_err_sq / static_cast<double>(std::max<std::size_t>(1u, nbf * nbf)));
  }

  if (converged && is_smeared) {
    if (!build_smeared_kpoint_uks_densities(d_fock_a_k, d_fock_b_k, /*write_densities=*/false)) {
      return false;
    }
    e_tot = e_internal + current_entropy;
  }

  double nelec_trace = 0.0;
  std::vector<std::vector<std::complex<double>>> densities_tot_row_k(nk);
  for (std::size_t m = 0; m < nk; ++m) {
    const auto s_col = hermitian_row_to_col(one_e.overlap_k[m]);
    nelec_trace += kpoints[m].weight * (trace_hermitian_col(h_da_col_k[m], s_col) +
                                        trace_hermitian_col(h_db_col_k[m], s_col));
  }

  result.converged = converged;
  result.unrestricted = true;
  result.iterations = iter;
  result.total_energy = e_tot;
  result.ion_ewald_energy = one_e.ion_ewald_energy;
  result.kinetic_energy = e_kin;
  result.nuclear_energy = e_nuc;
  result.hartree_energy = e_hartree;
  result.exact_exchange_energy = e_exx;
  result.xc_energy = e_xc;
  result.internal_energy = e_internal;
  result.entropy_energy = current_entropy;
  result.fermi_level = current_fermi_alpha;
  result.fermi_level_beta = current_fermi_beta;
  result.has_smearing = is_smeared;
  result.energy_change = std::abs(d_e);
  result.density_rms = d_rms;
  result.residual_rms = res_rms;
  result.electron_count = nelec_trace;
  result.quadrature_electrons = quad_e;
  result.ewald_eta = one_e.ewald_eta;
  result.df_omega = df.omega;
  result.grid_points = npts;
  result.canonical_mo_count = min_nmo;
  result.df_retained_bytes = df.retained_bytes + exx_df.retained_bytes;
  result.nbf = nbf;
  result.scf_kpoints = kpoints;
  result.scf_densities_k.resize(nk);
  result.scf_densities_beta_k.resize(nk);
  for (std::size_t m = 0; m < nk; ++m) {
    result.scf_densities_k[m] = hermitian_col_to_row(h_da_col_k[m]);
    result.scf_densities_beta_k[m] = hermitian_col_to_row(h_db_col_k[m]);
    densities_tot_row_k[m].resize(nbf * nbf);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      densities_tot_row_k[m][i] = result.scf_densities_k[m][i] + result.scf_densities_beta_k[m][i];
    }
  }
  if (!df.build_fitted_coefficients(densities_tot_row_k, result.scf_df_coeffs, error)) {
    return false;
  }

  if (converged && (options.compute_forces || options.compute_stress)) {
    const cuDoubleComplex one_z = make_z64(1.0, 0.0);
    const cuDoubleComplex zero_z = make_z64(0.0, 0.0);

    detail::PeriodicBeckeCluster cluster;
    if (!detail::build_periodic_becke_cluster(cell, orbital_system, options.grid_spec, cluster,
                                              error)) {
      return false;
    }
    const std::size_t nat = orbital_system.atoms.size();
    const std::size_t m_base = cluster.images.size();
    std::vector<DeviceBeckeImage> h_bimgs;
    h_bimgs.reserve(m_base);
    for (const auto& im : cluster.images) {
      h_bimgs.push_back({static_cast<std::uint32_t>(im.atom), 0u, im.pos[0], im.pos[1], im.pos[2]});
    }

    const std::size_t stride = m_base + 1u;
    const std::size_t max_becke_pts =
        std::max<std::size_t>(128u, (64ull * 1024ull * 1024ull) / (3u * stride * sizeof(double)));
    const std::size_t becke_tile_cap = std::min(xc_tile_cap, max_becke_pts);

    DeviceBuffer<cuDoubleComplex> d_cmat_w, d_wmat;
    DeviceBuffer<std::uint32_t> d_owners;
    DeviceBuffer<double> d_owner_sh;
    DeviceBuffer<DeviceBeckeImage> d_bimgs;
    DeviceBuffer<double> d_a_adj_atom, d_inv_rab, d_inv_rab2, d_rab_vec, d_pair_a_adj;
    DeviceBuffer<double> d_grad_xc, d_stress_xc;
    DeviceBuffer<double> d_b_dists, d_b_p, d_b_w;

    auto reset_deriv_workspace = [&]() {
      d_cmat_w.reset();
      d_wmat.reset();
      d_owners.reset();
      d_owner_sh.reset();
      d_bimgs.reset();
      d_a_adj_atom.reset();
      d_inv_rab.reset();
      d_inv_rab2.reset();
      d_rab_vec.reset();
      d_pair_a_adj.reset();
      d_grad_xc.reset();
      d_stress_xc.reset();
      d_b_dists.reset();
      d_b_p.reset();
      d_b_w.reset();
    };
    auto allocate_deriv_workspace = [&](std::string& alloc_err) -> bool {
      return d_cmat_w.allocate(nbf * nbf, alloc_err) && d_wmat.allocate(nbf * nbf, alloc_err) &&
             d_owners.upload(grid.owner_atom.data(), grid.owner_atom.size(), alloc_err) &&
             d_owner_sh.upload(grid.owner_shifted.data(), grid.owner_shifted.size(), alloc_err) &&
             d_bimgs.upload(h_bimgs.data(), h_bimgs.size(), alloc_err) &&
             d_a_adj_atom.upload(cluster.a_adj_atom.data(), cluster.a_adj_atom.size(), alloc_err) &&
             d_inv_rab.upload(cluster.inv_rab.data(), cluster.inv_rab.size(), alloc_err) &&
             d_inv_rab2.upload(cluster.inv_rab2.data(), cluster.inv_rab2.size(), alloc_err) &&
             d_rab_vec.upload(cluster.rab_vec.data(), cluster.rab_vec.size(), alloc_err) &&
             d_pair_a_adj.upload(cluster.pair_a_adj.data(), cluster.pair_a_adj.size(), alloc_err) &&
             d_grad_xc.allocate(3u * nat, alloc_err) && d_stress_xc.allocate(9u, alloc_err) &&
             d_b_dists.allocate(becke_tile_cap * stride, alloc_err) &&
             d_b_p.allocate(becke_tile_cap * stride, alloc_err) &&
             d_b_w.allocate(becke_tile_cap * stride, alloc_err);
    };

    std::string deriv_alloc_err;
    if (!allocate_deriv_workspace(deriv_alloc_err)) {
      if (!cache_ao_on_device) {
        error = std::move(deriv_alloc_err);
        return false;
      }
      reset_deriv_workspace();
      d_phi.reset();
      d_gx.reset();
      d_gy.reset();
      d_gz.reset();
      (void)cudaGetLastError();
      cache_ao_on_device = false;
      if (!d_phi.allocate(xc_tile_cap * nbf, error) || !d_gx.allocate(xc_tile_cap * nbf, error) ||
          !d_gy.allocate(xc_tile_cap * nbf, error) || !d_gz.allocate(xc_tile_cap * nbf, error) ||
          !allocate_deriv_workspace(error)) {
        return false;
      }
    }

    // 4a. Build per-k total energy-weighted density W(k) = W_alpha(k) + W_beta(k) on GPU.
    std::vector<std::vector<std::complex<double>>> w_row_k(nk);
    std::vector<cuDoubleComplex> w_col_host(nbf * nbf);
    for (std::size_t m = 0; m < nk; ++m) {
      if (is_smeared) {
        const std::size_t nmo_m = nmo_k[m];
        const int blocks = static_cast<int>((nmo_m * nbf + 127u) / 128u);
        std::vector<double> w_weights(nmo_m, 0.0);
        for (std::size_t i = 0; i < nmo_m; ++i) {
          w_weights[i] = smeared_alpha.occupations_k[m][i] * eps_a_k[m][i];
        }
        if (!d_occ_weights.upload(w_weights.data(), nmo_m, error)) return false;
        scale_complex_occ_columns_kernel<<<blocks, 128>>>(d_cmat_a_k[m].ptr, d_occ_weights.ptr,
                                                          d_cmat_w.ptr, nbf, nmo_m);
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i,
                       static_cast<int>(nmo_m), &one_z, d_cmat_w.ptr, nbf_i, d_cmat_a_k[m].ptr,
                       nbf_i, &zero_z, d_wmat.ptr, nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS smeared UKS alpha energy-weighted density W(k) build failed";
          return false;
        }
        for (std::size_t i = 0; i < nmo_m; ++i) {
          w_weights[i] = smeared_beta.occupations_k[m][i] * eps_b_k[m][i];
        }
        if (!d_occ_weights.upload(w_weights.data(), nmo_m, error)) return false;
        scale_complex_occ_columns_kernel<<<blocks, 128>>>(d_cmat_b_k[m].ptr, d_occ_weights.ptr,
                                                          d_cmat_w.ptr, nbf, nmo_m);
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i,
                       static_cast<int>(nmo_m), &one_z, d_cmat_w.ptr, nbf_i, d_cmat_b_k[m].ptr,
                       nbf_i, &one_z, d_wmat.ptr, nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS smeared UKS beta energy-weighted density W(k) build failed";
          return false;
        }
      } else {
        if (cudaMemset(d_wmat.ptr, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess) {
          error = "cudaMemset d_wmat failed in periodic k-point UKS CUDA";
          return false;
        }
        auto add_spin_w = [&](const cuDoubleComplex* d_f_m, std::size_t nocc_s) -> bool {
          if (nocc_s == 0u) return true;
          if (!diagonalize_canonical_roothaan_kpoint_cuda(
                  cublas.handle, cusolver.handle, cusolver.params, d_f_m, d_xmat_k[m].ptr, nbf,
                  nmo_k[m], d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr, d_cmat.ptr,
                  d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(), heevd_hbytes, d_info.ptr,
                  error)) {
            return false;
          }
          const int scale_blocks = static_cast<int>((nocc_s * nbf + 127u) / 128u);
          scale_complex_occ_columns_kernel<<<scale_blocks, 128>>>(d_cmat.ptr, d_eig_vals.ptr,
                                                                  d_cmat_w.ptr, nbf, nocc_s);
          if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i,
                         static_cast<int>(nocc_s), &one_z, d_cmat_w.ptr, nbf_i, d_cmat.ptr, nbf_i,
                         &one_z, d_wmat.ptr, nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS UKS energy-weighted density W(k) build failed";
            return false;
          }
          return true;
        };
        if (!add_spin_w(d_fock_a_k[m].ptr, n_alpha) || !add_spin_w(d_fock_b_k[m].ptr, n_beta)) {
          return false;
        }
      }
      if (!d_wmat.download(w_col_host.data(), nbf * nbf, error)) return false;
      w_row_k[m] = hermitian_col_to_row(w_col_host);
    }

    double mad_dsds_trace = 0.0;
    if (is_pbe0) {
      const double fac = ax * madelung_const;
      auto add_mad_spin = [&](std::size_t m, const std::vector<std::complex<double>>& d_m) {
        const auto& s_m = one_e.overlap_k[m];
        std::vector<std::complex<double>> ds(nbf * nbf, {0.0, 0.0});
        for (std::size_t i = 0; i < nbf; ++i) {
          for (std::size_t k = 0; k < nbf; ++k) {
            const auto dik = d_m[i * nbf + k];
            for (std::size_t j = 0; j < nbf; ++j) ds[i * nbf + j] += dik * s_m[k * nbf + j];
          }
        }
        for (std::size_t i = 0; i < nbf; ++i) {
          for (std::size_t j = 0; j < nbf; ++j) {
            std::complex<double> dsd_ij{0.0, 0.0};
            for (std::size_t k = 0; k < nbf; ++k) dsd_ij += ds[i * nbf + k] * d_m[k * nbf + j];
            w_row_k[m][i * nbf + j] += fac * dsd_ij;
            mad_dsds_trace += kpoints[m].weight * (dsd_ij * s_m[j * nbf + i]).real();
          }
        }
      };
      for (std::size_t m = 0; m < nk; ++m) {
        add_mad_spin(m, result.scf_densities_k[m]);
        if (n_beta > 0u) add_mad_spin(m, result.scf_densities_beta_k[m]);
      }
    }

    // 4b. GPU spin-polarized complex Bloch XC AO derivatives + shared Becke weight derivatives.
    if (cudaMemset(d_grad_xc.ptr, 0, 3u * nat * sizeof(double)) != cudaSuccess ||
        cudaMemset(d_stress_xc.ptr, 0, 9u * sizeof(double)) != cudaSuccess ||
        cudaMemset(d_xc_err.ptr, 0, sizeof(int)) != cudaSuccess) {
      error = "cudaMemset k-point UKS XC derivative accumulators failed";
      return false;
    }
    const unsigned becke_iters =
        options.grid_spec.partition_iterations == 0u ? 3u : options.grid_spec.partition_iterations;

    for (std::size_t offset = 0; offset < npts; offset += kCudaXcTilePoints) {
      const std::size_t count = std::min(kCudaXcTilePoints, npts - offset);
      const int count_i = static_cast<int>(count);
      const int ao_blocks = static_cast<int>((count + kAoBlockThreads - 1u) / kAoBlockThreads);
      const int xc_blocks = static_cast<int>((count + kXcBlockThreads - 1u) / kXcBlockThreads);

      for (std::size_t m = 0; m < nk; ++m) {
        const cuDoubleComplex* tile_phi = nullptr;
        const cuDoubleComplex* tile_gx = nullptr;
        const cuDoubleComplex* tile_gy = nullptr;
        const cuDoubleComplex* tile_gz = nullptr;
        if (cache_ao_on_device) {
          const std::size_t base = (m * npts + offset) * nbf;
          tile_phi = d_phi.ptr + base;
          tile_gx = d_gx.ptr + base;
          tile_gy = d_gy.ptr + base;
          tile_gz = d_gz.ptr + base;
        } else {
          const auto& kf = kpoints[m].fractional;
          periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
              dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
              d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
              static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf,
              kf[0], kf[1], kf[2], d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
          tile_phi = d_phi.ptr;
          tile_gx = d_gx.ptr;
          tile_gy = d_gy.ptr;
          tile_gz = d_gz.ptr;
        }
        auto accum_spin = [&](const cuDoubleComplex* d_dens_m, double* rho_b, double* gx_b,
                              double* gy_b, double* gz_b, double* tau_b) -> bool {
          if (zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, tile_phi, nbf_i, &zero_z, d_u_dphi.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, tile_gx, nbf_i, &zero_z, d_yx.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, tile_gy, nbf_i, &zero_z, d_yy.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, tile_gz, nbf_i, &zero_z, d_yz.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS k-point UKS D_sigma(k)^T * {Phi,Gx,Gy,Gz} failed in derivatives";
            return false;
          }
          periodic_xc_density_accum_kpoint_kernel<<<xc_blocks, kXcBlockThreads>>>(
              tile_phi, tile_gx, tile_gy, tile_gz, d_u_dphi.ptr, d_yx.ptr, d_yy.ptr, d_yz.ptr,
              kpoints[m].weight, count, nbf, is_r2scan, m == 0u, rho_b, gx_b, gy_b, gz_b, tau_b);
          return true;
        };
        if (!accum_spin(d_density_a_k[m].ptr, d_rho_a_buf.ptr, d_gax_buf.ptr, d_gay_buf.ptr,
                        d_gaz_buf.ptr, d_tau_a_buf.ptr) ||
            !accum_spin(d_density_b_k[m].ptr, d_rho_b_buf.ptr, d_gbx_buf.ptr, d_gby_buf.ptr,
                        d_gbz_buf.ptr, d_tau_b_buf.ptr)) {
          return false;
        }
      }

      launch_periodic_xc_point_uks(
          xc_blocks, d_rho_a_buf.ptr, d_gax_buf.ptr, d_gay_buf.ptr, d_gaz_buf.ptr, d_tau_a_buf.ptr,
          d_rho_b_buf.ptr, d_gbx_buf.ptr, d_gby_buf.ptr, d_gbz_buf.ptr, d_tau_b_buf.ptr,
          d_weights.ptr + offset, count, xc_func, options.exchange_sr_omega, is_r2scan,
          cuda_program, d_prog_features.ptr, d_prog_vals.ptr, d_xc_derivs_a.ptr, d_xc_derivs_b.ptr,
          nullptr, nullptr, d_xc_err.ptr);

      for (std::size_t m = 0; m < nk; ++m) {
        const auto& kf = kpoints[m].fractional;
        const cuDoubleComplex* tile_phi = nullptr;
        const cuDoubleComplex* tile_gx = nullptr;
        const cuDoubleComplex* tile_gy = nullptr;
        const cuDoubleComplex* tile_gz = nullptr;
        if (cache_ao_on_device) {
          const std::size_t base = (m * npts + offset) * nbf;
          tile_phi = d_phi.ptr + base;
          tile_gx = d_gx.ptr + base;
          tile_gy = d_gy.ptr + base;
          tile_gz = d_gz.ptr + base;
        } else {
          periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
              dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
              d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
              static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf,
              kf[0], kf[1], kf[2], d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
          tile_phi = d_phi.ptr;
          tile_gx = d_gx.ptr;
          tile_gy = d_gy.ptr;
          tile_gz = d_gz.ptr;
        }
        auto deriv_spin = [&](const cuDoubleComplex* d_dens_m, const double* d_xc_d) -> bool {
          if (zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, tile_phi, nbf_i, &zero_z, d_u_dphi.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, tile_gx, nbf_i, &zero_z, d_yx.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, tile_gy, nbf_i, &zero_z, d_yy.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, tile_gz, nbf_i, &zero_z, d_yz.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS k-point UKS derivative contraction failed";
            return false;
          }
          periodic_xc_ao_deriv_kpoint_kernel<<<xc_blocks, kXcBlockThreads>>>(
              dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
              d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
              static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset,
              d_owners.ptr + offset, d_owner_sh.ptr + 3u * offset, d_u_dphi.ptr, d_yx.ptr, d_yy.ptr,
              d_yz.ptr, d_xc_d, count, nbf, kf[0], kf[1], kf[2], kpoints[m].weight,
              options.compute_forces, options.compute_stress, d_grad_xc.ptr, d_stress_xc.ptr);
          return true;
        };
        if (!deriv_spin(d_density_a_k[m].ptr, d_xc_derivs_a.ptr) ||
            !deriv_spin(d_density_b_k[m].ptr, d_xc_derivs_b.ptr)) {
          return false;
        }
      }

      // Becke weight derivatives use total w*exc stored at d_xc_derivs_a[6*g + 4].
      for (std::size_t sub = 0; sub < count; sub += becke_tile_cap) {
        const std::size_t sub_count = std::min(becke_tile_cap, count - sub);
        const int b_blocks = static_cast<int>((sub_count + kXcBlockThreads - 1u) / kXcBlockThreads);
        periodic_pbe_becke_deriv_kernel<<<b_blocks, kXcBlockThreads>>>(
            d_bimgs.ptr, m_base, nat, d_a_adj_atom.ptr, d_inv_rab.ptr, d_inv_rab2.ptr,
            d_rab_vec.ptr, d_pair_a_adj.ptr, becke_iters, d_points.ptr + 3u * (offset + sub),
            d_owners.ptr + (offset + sub), d_owner_sh.ptr + 3u * (offset + sub),
            d_xc_derivs_a.ptr + 6u * sub, sub_count, d_b_dists.ptr, d_b_p.ptr, d_b_w.ptr,
            options.compute_forces, options.compute_stress, d_grad_xc.ptr, d_stress_xc.ptr);
      }
    }

    int host_xc_err = 0;
    if (!d_xc_err.download(&host_xc_err, 1u, error)) return false;
    if (host_xc_err != 0) {
      error = "periodic k-point UKS CUDA XC derivative evaluation rejected density feature";
      return false;
    }

    std::vector<double> g_xc(options.compute_forces ? 3u * nat : 0u, 0.0);
    std::array<double, 9> s_xc{};
    if (options.compute_forces && !d_grad_xc.download(g_xc.data(), g_xc.size(), error)) {
      return false;
    }
    if (options.compute_stress && !d_stress_xc.download(s_xc.data(), 9u, error)) {
      return false;
    }

    std::vector<double> g_ion, g_1e, g_df, g_exx;
    std::array<double, 9> s_ion{}, s_1e{}, s_df{}, s_exx{};
    std::vector<double>* p_g_ion = options.compute_forces ? &g_ion : nullptr;
    std::vector<double>* p_g_1e = options.compute_forces ? &g_1e : nullptr;
    std::vector<double>* p_g_df = options.compute_forces ? &g_df : nullptr;
    std::vector<double>* p_g_exx = options.compute_forces ? &g_exx : nullptr;
    std::array<double, 9>* p_s_ion = options.compute_stress ? &s_ion : nullptr;
    std::array<double, 9>* p_s_1e = options.compute_stress ? &s_1e : nullptr;
    std::array<double, 9>* p_s_df = options.compute_stress ? &s_df : nullptr;
    std::array<double, 9>* p_s_exx = options.compute_stress ? &s_exx : nullptr;

    int ewald_device_id = 0;
    (void)cudaGetDevice(&ewald_device_id);
    if (!integrals::evaluate_periodic_ion_ewald_derivatives_cuda(
            cell, orbital_system.atoms, ewald_device_id, options.ewald_eta_override,
            options.screening_tolerance, p_g_ion, p_s_ion, error) ||
        !integrals::evaluate_periodic_one_electron_kpoints_derivatives(
            cell, orbital_system, kpoints, densities_tot_row_k, w_row_k, gopt, p_g_1e, p_s_1e,
            error) ||
        !integrals::evaluate_periodic_rs_gdf_kpoints_derivatives(
            cell, orbital_system, *aux_ptr, df, densities_tot_row_k, gopt, p_g_df, p_s_df, error)) {
      return false;
    }
    if (has_exx) {
      if (!integrals::evaluate_periodic_rs_gdf_kpoints_exchange_derivatives(
              cell, orbital_system, *aux_ptr, exx_df, result.scf_densities_k, 2.0 * ax, gopt_exx,
              p_g_exx, p_s_exx, error)) {
        return false;
      }
      if (n_beta > 0u) {
        std::vector<double> g_exx_b;
        std::array<double, 9> s_exx_b{};
        if (!integrals::evaluate_periodic_rs_gdf_kpoints_exchange_derivatives(
                cell, orbital_system, *aux_ptr, exx_df, result.scf_densities_beta_k, 2.0 * ax,
                gopt_exx, options.compute_forces ? &g_exx_b : nullptr,
                options.compute_stress ? &s_exx_b : nullptr, error)) {
          return false;
        }
        if (options.compute_forces) {
          for (std::size_t k = 0; k < g_exx.size(); ++k) g_exx[k] += g_exx_b[k];
        }
        if (options.compute_stress) {
          for (std::size_t k = 0; k < 9u; ++k) s_exx[k] += s_exx_b[k];
        }
      }
    } else if (options.compute_forces) {
      g_exx.assign(3u * nat, 0.0);
    }

    if (options.compute_forces) {
      result.forces.assign(3u * nat, 0.0);
      for (std::size_t k = 0; k < 3u * nat; ++k) {
        result.forces[k] = -(g_ion[k] + g_1e[k] + g_df[k] + g_exx[k] + g_xc[k]);
      }
    }
    if (options.compute_stress) {
      const double inv_vol = 1.0 / cell.volume();
      const double mad_strain_coeff = is_pbe0 ? (-0.5 * ax * mad_dsds_trace) : 0.0;
      std::array<double, 9> raw{};
      for (std::size_t k = 0; k < 9u; ++k) {
        raw[k] = (s_ion[k] + s_1e[k] + s_df[k] + s_exx[k] + mad_strain_coeff * d_madelung_d_eps[k] +
                  s_xc[k]) *
                 inv_vol;
      }
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          result.stress[static_cast<std::size_t>(3 * a + b)] =
              0.5 *
              (raw[static_cast<std::size_t>(3 * a + b)] + raw[static_cast<std::size_t>(3 * b + a)]);
        }
      }
      result.has_stress = true;
    }
  }

  return true;
}

}  // namespace

bool run_periodic_pbe_rks_cuda(const core::System& orbital_system,
                               const core::System* auxiliary_basis, int device_id,
                               const PeriodicRksOptions& options, PeriodicRksResult& result,
                               std::string& error) {
  result = {};
  if (!orbital_system.periodic.enabled) {
    error = "periodic PBE RKS CUDA requires a periodic system";
    return false;
  }
  if (orbital_system.charge != 0) {
    error = "periodic PBE RKS currently requires electrically neutral cells (charge == 0)";
    return false;
  }
  const bool is_smeared = (options.occupation_scheme != core::PeriodicOccupationScheme::Fixed);
  if (is_smeared &&
      (!std::isfinite(options.smearing_width_eh) || !(options.smearing_width_eh > 0.0))) {
    error = "smeared periodic DFT requires a finite positive smearing_width_eh";
    return false;
  }
  if (options.unrestricted) {
    if (orbital_system.multiplicity < 1u || orbital_system.electron_count <= 0) {
      error = "periodic UKS requires multiplicity >= 1 and a positive electron count";
      return false;
    }
    const int spin_excess = static_cast<int>(orbital_system.multiplicity) - 1;
    if (spin_excess > orbital_system.electron_count ||
        ((orbital_system.electron_count + spin_excess) % 2) != 0) {
      error = "periodic UKS multiplicity is incompatible with the unit-cell electron count";
      return false;
    }
  } else if (is_smeared) {
    if (orbital_system.multiplicity != 1u || orbital_system.electron_count <= 0) {
      error = "smeared periodic RKS requires a spin-paired singlet cell with positive electrons";
      return false;
    }
  } else if (orbital_system.multiplicity != 1u || orbital_system.electron_count <= 0 ||
             (orbital_system.electron_count % 2) != 0) {
    error = "periodic PBE RKS requires an even-electron closed-shell singlet cell";
    return false;
  }

  runtime::CudaDeviceScope device_scope(device_id, std::nothrow);
  if (device_scope.status() != cudaSuccess) {
    error = std::string("cudaSetDevice failed in periodic PBE CUDA: ") +
            cudaGetErrorString(device_scope.status());
    return false;
  }

  core::PeriodicCell cell;
  if (!core::PeriodicCell::create(orbital_system.periodic.lattice, orbital_system.periodic.pbc,
                                  cell, error)) {
    return false;
  }

  core::System generated_aux;
  const core::System* aux_ptr = auxiliary_basis;
  if (aux_ptr == nullptr) {
    if (!integrals::make_even_tempered_auxiliary_basis(orbital_system, generated_aux, error)) {
      return false;
    }
    aux_ptr = &generated_aux;
  }

  if (options.unrestricted) {
    return run_periodic_kpoints_uks_cuda_impl(orbital_system, aux_ptr, cell, options, result,
                                              error);
  }
  if (options.force_kpoint_path || !orbital_system.periodic.is_gamma_only() ||
      options.xc_functional == PeriodicXcFunctional::Hse06 ||
      options.xc_functional == PeriodicXcFunctional::Program) {
    return run_periodic_kpoints_rks_cuda_impl(orbital_system, aux_ptr, cell, options, result,
                                              error);
  }

  // 1. Build Gamma-point periodic 1e operators, canonical orthogonalizer, RS-GDF L,
  //    and periodic Becke unit-cell quadrature grid.
  integrals::PeriodicGaussianOptions gopt;
  gopt.screening_tolerance = options.screening_tolerance;
  gopt.ewald_eta_override = options.ewald_eta_override;
  gopt.df_omega_override = options.df_omega_override;
  gopt.df_metric_threshold = options.df_metric_threshold;
  gopt.df_memory_budget_bytes = options.df_memory_budget_bytes;

  integrals::PeriodicOneElectronGamma one_e;
  if (!integrals::build_periodic_one_electron_gamma(cell, orbital_system, gopt, one_e, error)) {
    return false;
  }
  const std::size_t nbf = one_e.nbf;
  const std::size_t nocc = static_cast<std::size_t>(orbital_system.electron_count / 2);
  const double target_nelec = static_cast<double>(orbital_system.electron_count);

  std::vector<double> x_mat;
  std::size_t nmo = 0;
  if (!detail::build_periodic_canonical_orthogonalizer(
          one_e.overlap, nbf, options.overlap_lindep_threshold, x_mat, nmo, error)) {
    return false;
  }
  if (!is_smeared && nocc > nmo) {
    error = "periodic basis has fewer linearly independent orbitals than occupied pairs";
    return false;
  }
  if (is_smeared && target_nelec > 2.0 * static_cast<double>(nmo) + 1.0e-12) {
    error = "periodic basis has fewer linearly independent orbitals than target electron count";
    return false;
  }

  integrals::PeriodicRsGdfGamma df;
  if (!integrals::build_periodic_rs_gdf_gamma(cell, orbital_system, *aux_ptr, one_e.overlap, gopt,
                                              df, error)) {
    return false;
  }

  detail::PeriodicUnitCellGrid grid;
  if (!detail::build_periodic_becke_grid(cell, orbital_system, options.grid_spec,
                                         options.grid_level, grid, error)) {
    return false;
  }

  std::size_t grid_nbf = 0;
  const auto grid_shells =
      detail::prepare_periodic_grid_shells(orbital_system, options.screening_tolerance, grid_nbf);
  double max_shell_r = 0.0;
  for (const auto& s : grid_shells) {
    if (s.l > 4u || s.cart_components.size() > 15u) {
      error = "periodic PBE CUDA currently supports orbital shells through g (l <= 4)";
      return false;
    }
    max_shell_r = std::max(max_shell_r, std::sqrt(s.cutoff_radius_sq));
  }
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> ao_trans;
  if (!cell.enumerate_lattice_translations(max_shell_r + half_diag, core::kDefaultMaxLatticeImages,
                                           true, ao_trans, error)) {
    return false;
  }
  std::sort(ao_trans.begin(), ao_trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });

  // Pack GPU cell and flattened shell descriptors.
  DeviceCellData dev_cell{};
  const auto& lat = cell.lattice();
  const auto& inv_lat = cell.inverse_lattice();
  for (int k = 0; k < 9; ++k) {
    dev_cell.lattice[k] = lat[static_cast<std::size_t>(k)];
    dev_cell.inv_lattice[k] = inv_lat[static_cast<std::size_t>(k)];
  }
  dev_cell.half_diag = half_diag;

  std::vector<DeviceShellDesc> h_shells;
  std::vector<DevicePrim> h_prims;
  std::vector<DeviceCartExp> h_cart_exps;
  std::vector<double> h_cart_to_ao;
  h_shells.reserve(grid_shells.size());
  for (const auto& sh : grid_shells) {
    DeviceShellDesc ds{};
    ds.atom_index = static_cast<std::uint32_t>(sh.atom_index);
    ds.ao_begin = static_cast<std::uint32_t>(sh.ao_begin);
    ds.ao_count = static_cast<std::uint32_t>(sh.ao_count);
    ds.l = static_cast<std::uint32_t>(sh.l);
    ds.ncart = static_cast<std::uint32_t>(sh.cart_components.size());
    ds.prim_begin = static_cast<std::uint32_t>(h_prims.size());
    ds.prim_count = static_cast<std::uint32_t>(sh.primitives.size());
    ds.cart_exp_begin = static_cast<std::uint32_t>(h_cart_exps.size());
    ds.cart_to_ao_begin = static_cast<std::uint32_t>(h_cart_to_ao.size());
    ds.cutoff_radius_sq = sh.cutoff_radius_sq;
    const double r_break = std::sqrt(sh.cutoff_radius_sq) + half_diag;
    ds.tr_break_sq = r_break * r_break;
    ds.center[0] = sh.center[0];
    ds.center[1] = sh.center[1];
    ds.center[2] = sh.center[2];
    for (const auto& pr : sh.primitives) h_prims.push_back({pr.exponent, pr.coefficient});
    for (const auto& lc : sh.cart_components) {
      h_cart_exps.push_back({static_cast<std::uint8_t>(lc[0]), static_cast<std::uint8_t>(lc[1]),
                             static_cast<std::uint8_t>(lc[2]), 0u});
    }
    h_cart_to_ao.insert(h_cart_to_ao.end(), sh.cart_to_ao.begin(), sh.cart_to_ao.end());
    h_shells.push_back(ds);
  }

  std::vector<DeviceTrans> h_trans;
  h_trans.reserve(ao_trans.size());
  for (const auto& tr : ao_trans) {
    h_trans.push_back({tr.vector[0], tr.vector[1], tr.vector[2], tr.norm_squared, tr.shift[0],
                       tr.shift[1], tr.shift[2], 0});
  }

  // 2. Initialize cuBLAS / cuSOLVER and upload device-resident tensors.
  CublasGuard cublas;
  CusolverGuard cusolver;
  if (!cublas.create(error) || !cusolver.create(error)) return false;

  std::vector<double> hcore(nbf * nbf, 0.0);
  for (std::size_t i = 0; i < nbf * nbf; ++i) hcore[i] = one_e.kinetic[i] + one_e.nuclear[i];

  DeviceBuffer<double> d_hcore, d_xmat, d_L, d_points, d_weights, d_cart_to_ao;
  DeviceBuffer<DeviceShellDesc> d_shells;
  DeviceBuffer<DevicePrim> d_prims;
  DeviceBuffer<DeviceCartExp> d_cart_exps;
  DeviceBuffer<DeviceTrans> d_trans;

  if (!d_hcore.upload(hcore.data(), hcore.size(), error) ||
      !d_xmat.upload(x_mat.data(), x_mat.size(), error) ||
      !d_L.upload(df.three_center_fit.data(), df.three_center_fit.size(), error) ||
      !d_points.upload(grid.points.data(), grid.points.size(), error) ||
      !d_weights.upload(grid.weights.data(), grid.weights.size(), error) ||
      !d_shells.upload(h_shells.data(), h_shells.size(), error) ||
      !d_prims.upload(h_prims.data(), h_prims.size(), error) ||
      !d_cart_exps.upload(h_cart_exps.data(), h_cart_exps.size(), error) ||
      !d_cart_to_ao.upload(h_cart_to_ao.data(), h_cart_to_ao.size(), error) ||
      !d_trans.upload(h_trans.data(), h_trans.size(), error)) {
    return false;
  }

  // Allocate mandatory SCF, XC, and eigensolver device workspaces BEFORE the
  // optional AO-grid cache so optional caching can never starve required buffers.
  const int xc_func = static_cast<int>(options.xc_functional);
  const bool is_r2scan = (options.xc_functional == PeriodicXcFunctional::R2scan);
  const bool is_pbe0 = (options.xc_functional == PeriodicXcFunctional::Pbe0);
  const double ax = is_pbe0 ? 0.25 : 0.0;
  double madelung_const = 0.0;
  std::array<double, 9> d_madelung_d_eps{};
  if (is_pbe0) {
    if (!integrals::evaluate_periodic_madelung_constant(
            cell, {1u, 1u, 1u}, options.ewald_eta_override, options.screening_tolerance,
            madelung_const, options.compute_stress ? &d_madelung_d_eps : nullptr, error)) {
      return false;
    }
  }
  const std::size_t npts = grid.size();
  const std::size_t xc_tile_cap = std::min(npts, kCudaXcTilePoints);
  const int max_xc_blocks =
      static_cast<int>((xc_tile_cap + kXcBlockThreads - 1u) / kXcBlockThreads);
  DeviceBuffer<double> d_density, d_fock, d_jmat, d_kmat, d_overlap, d_vxc, d_vxc_tmp;
  DeviceBuffer<double> d_dpacked, d_q, d_jpacked;
  DeviceBuffer<double> d_L_exx, d_B_exx;
  DeviceBuffer<double> d_xdphi, d_amat, d_block_exc, d_block_nel, d_exc_nel_accum;
  DeviceBuffer<double> d_scf_ydx, d_scf_ydy, d_scf_ydz;
  DeviceBuffer<double> d_temp_nmo_nbf, d_fprime, d_eps, d_cmat;
  DeviceBuffer<int> d_info, d_xc_err;

  if (!d_density.allocate(nbf * nbf, error) || !d_fock.allocate(nbf * nbf, error) ||
      !d_jmat.allocate(nbf * nbf, error) || !d_vxc.allocate(nbf * nbf, error) ||
      !d_vxc_tmp.allocate(nbf * nbf, error) || !d_dpacked.allocate(df.nbf_pair, error) ||
      !d_q.allocate(std::max<std::size_t>(1u, df.metric_rank), error) ||
      !d_jpacked.allocate(df.nbf_pair, error) || !d_xdphi.allocate(xc_tile_cap * nbf, error) ||
      !d_amat.allocate(xc_tile_cap * nbf, error) ||
      !d_block_exc.allocate(static_cast<std::size_t>(max_xc_blocks), error) ||
      !d_block_nel.allocate(static_cast<std::size_t>(max_xc_blocks), error) ||
      !d_exc_nel_accum.allocate(2u, error) || !d_temp_nmo_nbf.allocate(nmo * nbf, error) ||
      !d_fprime.allocate(nmo * nmo, error) || !d_eps.allocate(nmo, error) ||
      !d_cmat.allocate(nmo * nbf, error) || !d_info.allocate(1u, error) ||
      !d_xc_err.allocate(1u, error)) {
    return false;
  }
  std::size_t exx_r_tile = 0;
  bool exx_cached_on_device = false;
  if (is_pbe0) {
    if (!d_kmat.allocate(nbf * nbf, error) ||
        !d_overlap.upload(one_e.overlap.data(), one_e.overlap.size(), error)) {
      return false;
    }
    if (df.metric_rank > 0u) {
      constexpr std::size_t kExxTileBytes = 64ull * 1024ull * 1024ull;
      const std::size_t bytes_per_mode = std::max<std::size_t>(1u, nbf * nbf * sizeof(double));
      exx_r_tile = std::max<std::size_t>(
          1u, std::min(df.metric_rank, kExxTileBytes / (2u * bytes_per_mode)));
      if (!d_L_exx.allocate(nbf * exx_r_tile * nbf, error) ||
          !d_B_exx.allocate(nbf * exx_r_tile * nbf, error)) {
        return false;
      }
      if (exx_r_tile == df.metric_rank) {
        std::vector<double> h_l_full(nbf * df.metric_rank * nbf, 0.0);
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          for (std::size_t nu = 0; nu <= mu; ++nu) {
            const std::size_t pair_idx = mu * (mu + 1u) / 2u + nu;
            const double* src = df.three_center_fit.data() + pair_idx * df.metric_rank;
            for (std::size_t r = 0; r < df.metric_rank; ++r) {
              h_l_full[(mu * df.metric_rank + r) * nbf + nu] = src[r];
              h_l_full[(nu * df.metric_rank + r) * nbf + mu] = src[r];
            }
          }
        }
        if (!d_L_exx.upload(h_l_full.data(), h_l_full.size(), error)) return false;
        exx_cached_on_device = true;
      }
    }
  }
  if (is_r2scan) {
    if (!d_scf_ydx.allocate(xc_tile_cap * nbf, error) ||
        !d_scf_ydy.allocate(xc_tile_cap * nbf, error) ||
        !d_scf_ydz.allocate(xc_tile_cap * nbf, error)) {
      return false;
    }
  }

  std::size_t syevd_dbytes = 0;
  std::size_t syevd_hbytes = 0;
  if (cusolverDnXsyevd_bufferSize(cusolver.handle, cusolver.params, CUSOLVER_EIG_MODE_VECTOR,
                                  CUBLAS_FILL_MODE_LOWER, static_cast<std::int64_t>(nmo),
                                  CUDA_R_64F, d_fprime.ptr, static_cast<std::int64_t>(nmo),
                                  CUDA_R_64F, d_eps.ptr, CUDA_R_64F, &syevd_dbytes,
                                  &syevd_hbytes) != CUSOLVER_STATUS_SUCCESS) {
    error = "cusolverDnXsyevd_bufferSize failed in periodic PBE CUDA";
    return false;
  }
  DeviceBuffer<char> d_syevd_work;
  if (!d_syevd_work.allocate(std::max<std::size_t>(1u, syevd_dbytes), error)) {
    return false;
  }
  std::vector<char> h_syevd_work(std::max<std::size_t>(1u, syevd_hbytes), 0);

  // Allocate mandatory Gamma smearing workspaces BEFORE the optional AO-grid cache.
  DeviceBuffer<double> d_cmat_scaled_gamma, d_occ_weights_gamma;
  if (is_smeared) {
    if (!d_cmat_scaled_gamma.allocate(nmo * nbf, error) ||
        !d_occ_weights_gamma.allocate(nmo, error)) {
      return false;
    }
  }

  // Bounded optional device AO-grid cache with automatic streaming fallback if
  // full-grid cache allocation fails on constrained device memory.
  bool cache_ao_on_device =
      (npts > 0u && nbf > 0u && npts <= kMaxDeviceAoCacheBytes / (4u * nbf * sizeof(double)));
  DeviceBuffer<double> d_phi, d_gx, d_gy, d_gz;
  if (cache_ao_on_device) {
    std::string cache_err;
    if (!d_phi.allocate(npts * nbf, cache_err) || !d_gx.allocate(npts * nbf, cache_err) ||
        !d_gy.allocate(npts * nbf, cache_err) || !d_gz.allocate(npts * nbf, cache_err)) {
      d_phi.reset();
      d_gx.reset();
      d_gy.reset();
      d_gz.reset();
      (void)cudaGetLastError();
      cache_ao_on_device = false;
    }
  }
  if (!cache_ao_on_device) {
    if (!d_phi.allocate(xc_tile_cap * nbf, error) || !d_gx.allocate(xc_tile_cap * nbf, error) ||
        !d_gy.allocate(xc_tile_cap * nbf, error) || !d_gz.allocate(xc_tile_cap * nbf, error)) {
      return false;
    }
  }

  if (cache_ao_on_device) {
    const int blocks = static_cast<int>((npts + kAoBlockThreads - 1u) / kAoBlockThreads);
    periodic_ao_grid_kernel<<<blocks, kAoBlockThreads>>>(
        dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
        d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr, static_cast<std::uint32_t>(h_trans.size()),
        d_points.ptr, npts, nbf, d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
    const cudaError_t kst = cudaGetLastError();
    if (kst != cudaSuccess) {
      error = std::string("periodic_ao_grid_kernel launch failed: ") + cudaGetErrorString(kst);
      return false;
    }
  }

  auto eval_j_and_xc = [&](double& exc_out, double& quad_e_out) -> bool {
    // A. Device-resident RS-GDF Coulomb J[D].
    if (df.metric_rank == 0u) {
      if (cudaMemset(d_jmat.ptr, 0, nbf * nbf * sizeof(double)) != cudaSuccess) {
        error = "cudaMemset d_jmat failed";
        return false;
      }
    } else {
      const int nbf_blocks = static_cast<int>((nbf + 127u) / 128u);
      pack_symmetric_density_kernel<<<nbf_blocks, 128>>>(d_density.ptr, d_dpacked.ptr, nbf);
      const double one = 1.0;
      const double zero = 0.0;
      const int rank_i = static_cast<int>(df.metric_rank);
      const int pair_i = static_cast<int>(df.nbf_pair);
      if (cublasDgemv(cublas.handle, CUBLAS_OP_N, rank_i, pair_i, &one, d_L.ptr, rank_i,
                      d_dpacked.ptr, 1, &zero, d_q.ptr, 1) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS RS-GDF L^T*D failed";
        return false;
      }
      if (cublasDgemv(cublas.handle, CUBLAS_OP_T, rank_i, pair_i, &one, d_L.ptr, rank_i, d_q.ptr, 1,
                      &zero, d_jpacked.ptr, 1) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS RS-GDF L*q failed";
        return false;
      }
      unpack_symmetric_matrix_kernel<<<nbf_blocks, 128>>>(d_jpacked.ptr, d_jmat.ptr, nbf);
    }

    // B. Device-resident PBE XC integration using shared compiler-owned point::evaluate.
    exc_out = 0.0;
    quad_e_out = 0.0;
    if (cudaMemset(d_vxc_tmp.ptr, 0, nbf * nbf * sizeof(double)) != cudaSuccess ||
        cudaMemset(d_xc_err.ptr, 0, sizeof(int)) != cudaSuccess ||
        cudaMemset(d_exc_nel_accum.ptr, 0, 2u * sizeof(double)) != cudaSuccess) {
      error = "cudaMemset XC buffers failed";
      return false;
    }

    const double one = 1.0;
    const double zero = 0.0;
    const int nbf_i = static_cast<int>(nbf);

    for (std::size_t offset = 0; offset < npts; offset += kCudaXcTilePoints) {
      const std::size_t count = std::min(kCudaXcTilePoints, npts - offset);
      const int count_i = static_cast<int>(count);
      const double* tile_phi = nullptr;
      const double* tile_gx = nullptr;
      const double* tile_gy = nullptr;
      const double* tile_gz = nullptr;
      if (cache_ao_on_device) {
        const std::size_t base = offset * nbf;
        tile_phi = d_phi.ptr + base;
        tile_gx = d_gx.ptr + base;
        tile_gy = d_gy.ptr + base;
        tile_gz = d_gz.ptr + base;
      } else {
        const int ao_blocks = static_cast<int>((count + kAoBlockThreads - 1u) / kAoBlockThreads);
        periodic_ao_grid_kernel<<<ao_blocks, kAoBlockThreads>>>(
            dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
            d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
            static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf,
            d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
        tile_phi = d_phi.ptr;
        tile_gx = d_gx.ptr;
        tile_gy = d_gy.ptr;
        tile_gz = d_gz.ptr;
      }

      // X_col = D_col * Phi_col  ([nbf x count] col-major = [count x nbf] row-major).
      if (cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one,
                      d_density.ptr, nbf_i, tile_phi, nbf_i, &zero, d_xdphi.ptr,
                      nbf_i) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS D*Phi failed in periodic RKS CUDA";
        return false;
      }
      if (is_r2scan) {
        if (cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one,
                        d_density.ptr, nbf_i, tile_gx, nbf_i, &zero, d_scf_ydx.ptr,
                        nbf_i) != CUBLAS_STATUS_SUCCESS ||
            cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one,
                        d_density.ptr, nbf_i, tile_gy, nbf_i, &zero, d_scf_ydy.ptr,
                        nbf_i) != CUBLAS_STATUS_SUCCESS ||
            cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one,
                        d_density.ptr, nbf_i, tile_gz, nbf_i, &zero, d_scf_ydz.ptr,
                        nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS D*grad(Phi) failed in periodic r2SCAN CUDA";
          return false;
        }
      }

      const int xc_blocks = static_cast<int>((count + kXcBlockThreads - 1u) / kXcBlockThreads);
      periodic_pbe_xc_point_kernel<<<xc_blocks, kXcBlockThreads>>>(
          tile_phi, tile_gx, tile_gy, tile_gz, d_xdphi.ptr, d_scf_ydx.ptr, d_scf_ydy.ptr,
          d_scf_ydz.ptr, d_weights.ptr + offset, count, nbf, xc_func, d_amat.ptr, d_block_exc.ptr,
          d_block_nel.ptr, d_xc_err.ptr);

      // Accumulate d_vxc_tmp += Phi_col * A_col^T  ([nbf x nbf]).
      const double beta_acc = (offset == 0u) ? 0.0 : 1.0;
      if (cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_T, nbf_i, nbf_i, count_i, &one,
                      tile_phi, nbf_i, d_amat.ptr, nbf_i, &beta_acc, d_vxc_tmp.ptr,
                      nbf_i) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS Phi^T*A failed in periodic RKS CUDA";
        return false;
      }
      if (is_r2scan) {
        // Add 0.5 * v_t * G^T * G into d_vxc_tmp (symmetrize_add_transpose doubles to 1.0 * v_t).
        if (cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_T, nbf_i, nbf_i, count_i, &one,
                        tile_gx, nbf_i, d_scf_ydx.ptr, nbf_i, &one, d_vxc_tmp.ptr,
                        nbf_i) != CUBLAS_STATUS_SUCCESS ||
            cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_T, nbf_i, nbf_i, count_i, &one,
                        tile_gy, nbf_i, d_scf_ydy.ptr, nbf_i, &one, d_vxc_tmp.ptr,
                        nbf_i) != CUBLAS_STATUS_SUCCESS ||
            cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_T, nbf_i, nbf_i, count_i, &one,
                        tile_gz, nbf_i, d_scf_ydz.ptr, nbf_i, &one, d_vxc_tmp.ptr,
                        nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS G^T*(v_tau*G) failed in periodic r2SCAN CUDA";
          return false;
        }
      }

      accumulate_block_exc_nel_kernel<<<1, 256>>>(d_block_exc.ptr, d_block_nel.ptr, xc_blocks,
                                                  d_exc_nel_accum.ptr);
    }

    int host_xc_err = 0;
    double host_exc_nel[2]{0.0, 0.0};
    if (!d_xc_err.download(&host_xc_err, 1u, error) ||
        !d_exc_nel_accum.download(host_exc_nel, 2u, error)) {
      return false;
    }
    exc_out = host_exc_nel[0];
    quad_e_out = host_exc_nel[1];
    if (host_xc_err == 1) {
      error = "periodic PBE CUDA quadrature encountered negative or non-finite density";
      return false;
    }
    if (host_xc_err == 2) {
      error = "shared PBE XC point evaluator rejected periodic density feature on CUDA";
      return false;
    }

    const int n2_blocks = static_cast<int>((nbf * nbf + 127u) / 128u);
    symmetrize_add_transpose_kernel<<<n2_blocks, 128>>>(d_vxc_tmp.ptr, d_vxc.ptr, nbf);
    sum_three_matrices_kernel<<<n2_blocks, 128>>>(d_hcore.ptr, d_jmat.ptr, d_vxc.ptr, d_fock.ptr,
                                                  nbf * nbf);
    if (is_pbe0) {
      if (cudaMemset(d_kmat.ptr, 0, nbf * nbf * sizeof(double)) != cudaSuccess) {
        error = "cudaMemset d_kmat failed in periodic PBE0 CUDA";
        return false;
      }
      if (df.metric_rank > 0u) {
        std::vector<double> h_l_tile;
        for (std::size_t r0 = 0; r0 < df.metric_rank; r0 += exx_r_tile) {
          const std::size_t r_cnt = std::min(exx_r_tile, df.metric_rank - r0);
          if (!exx_cached_on_device) {
            h_l_tile.assign(nbf * r_cnt * nbf, 0.0);
            for (std::size_t mu = 0; mu < nbf; ++mu) {
              for (std::size_t nu = 0; nu <= mu; ++nu) {
                const std::size_t pair_idx = mu * (mu + 1u) / 2u + nu;
                const double* src = df.three_center_fit.data() + pair_idx * df.metric_rank + r0;
                for (std::size_t rl = 0; rl < r_cnt; ++rl) {
                  h_l_tile[(mu * r_cnt + rl) * nbf + nu] = src[rl];
                  h_l_tile[(nu * r_cnt + rl) * nbf + mu] = src[rl];
                }
              }
            }
            if (cudaMemcpy(d_L_exx.ptr, h_l_tile.data(), h_l_tile.size() * sizeof(double),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
              error = "CUDA H2D copy of RS-GDF exchange tile failed";
              return false;
            }
          }
          const int rn_i = static_cast<int>(r_cnt * nbf);
          const double beta_k = (r0 == 0u) ? 0.0 : 1.0;
          if (cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, rn_i, nbf_i, &one,
                          d_density.ptr, nbf_i, d_L_exx.ptr, nbf_i, &zero, d_B_exx.ptr,
                          nbf_i) != CUBLAS_STATUS_SUCCESS ||
              cublasDgemm(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, nbf_i, rn_i, &one,
                          d_B_exx.ptr, rn_i, d_L_exx.ptr, rn_i, &beta_k, d_kmat.ptr,
                          nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS Gamma RS-GDF exact-exchange K[D] contraction failed";
            return false;
          }
        }
      }
      // Add Madelung G=0 term xi_Mad * S * D * S on GPU and subtract (ax/2) * K from Fock.
      if (cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, nbf_i, nbf_i, &one,
                      d_overlap.ptr, nbf_i, d_density.ptr, nbf_i, &zero, d_vxc_tmp.ptr,
                      nbf_i) != CUBLAS_STATUS_SUCCESS ||
          cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, nbf_i, nbf_i, &madelung_const,
                      d_vxc_tmp.ptr, nbf_i, d_overlap.ptr, nbf_i, &one, d_kmat.ptr,
                      nbf_i) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS Gamma Madelung S*D*S contraction failed";
        return false;
      }
      axpy_real_kernel<<<n2_blocks, 128>>>(d_fock.ptr, d_kmat.ptr, -0.5 * ax, nbf * nbf);
    }
    const cudaError_t sync_st = cudaGetLastError();
    if (sync_st != cudaSuccess) {
      error = std::string("CUDA kernel error during periodic PBE Fock build: ") +
              cudaGetErrorString(sync_st);
      return false;
    }
    return true;
  };

  // 3. Initial H_core diagonalization on GPU.
  std::vector<double> eps(nmo, 0.0);
  detail::PeriodicSmearedOccupationResult smeared_occ;
  double current_entropy = 0.0;
  double current_fermi = 0.0;
  auto solve_gamma_roothaan = [&](const double* d_f_in, double* d_d_out,
                                  bool write_density) -> bool {
    if (!is_smeared) {
      return solve_canonical_roothaan_cuda(
          cublas.handle, cusolver.handle, cusolver.params, d_f_in, d_xmat.ptr, nbf, nmo, nocc,
          d_temp_nmo_nbf.ptr, d_fprime.ptr, d_eps.ptr, d_cmat.ptr, d_d_out, d_syevd_work.ptr,
          syevd_dbytes, h_syevd_work.data(), syevd_hbytes, d_info.ptr, error);
    }
    if (!diagonalize_canonical_roothaan_cuda(
            cublas.handle, cusolver.handle, cusolver.params, d_f_in, d_xmat.ptr, nbf, nmo,
            d_temp_nmo_nbf.ptr, d_fprime.ptr, d_eps.ptr, d_cmat.ptr, d_syevd_work.ptr, syevd_dbytes,
            h_syevd_work.data(), syevd_hbytes, d_info.ptr, error)) {
      return false;
    }
    if (!d_eps.download(eps.data(), nmo, error)) return false;
    if (!detail::solve_periodic_smeared_occupations(options.occupation_scheme,
                                                    options.smearing_width_eh, target_nelec, {eps},
                                                    {1.0}, smeared_occ, error)) {
      return false;
    }
    current_entropy = smeared_occ.entropy_energy;
    current_fermi = smeared_occ.fermi_level;
    if (!write_density) return true;
    if (!d_occ_weights_gamma.upload(smeared_occ.occupations_k[0].data(), nmo, error)) return false;
    const int scale_blocks = static_cast<int>((nmo * nbf + 127u) / 128u);
    scale_occ_columns_kernel<<<scale_blocks, 128>>>(d_cmat.ptr, d_occ_weights_gamma.ptr,
                                                    d_cmat_scaled_gamma.ptr, nmo, nbf, nmo);
    const double one = 1.0;
    const double zero = 0.0;
    const int nbf_i = static_cast<int>(nbf);
    const int nmo_i = static_cast<int>(nmo);
    if (cublasDgemm(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, nbf_i, nmo_i, &one,
                    d_cmat_scaled_gamma.ptr, nmo_i, d_cmat.ptr, nmo_i, &zero, d_d_out,
                    nbf_i) != CUBLAS_STATUS_SUCCESS) {
      error = "cuBLAS smeared density build failed in periodic PBE CUDA";
      return false;
    }
    return true;
  };

  if (!solve_gamma_roothaan(d_hcore.ptr, d_density.ptr, /*write_density=*/true)) {
    return false;
  }

  std::vector<double> density(nbf * nbf, 0.0);
  std::vector<double> next_density(nbf * nbf, 0.0);
  std::vector<double> fock(nbf * nbf, 0.0);
  std::vector<double> j_mat(nbf * nbf, 0.0);
  std::vector<double> k_mat(is_pbe0 ? nbf * nbf : 0u, 0.0);
  if (!d_density.download(density.data(), density.size(), error)) return false;

  scf::solver::Diis diis(options.diis_history == 0u ? 8u : options.diis_history,
                         /*normalize_metric=*/true);

  double prev_energy = std::numeric_limits<double>::quiet_NaN();
  double last_de = std::numeric_limits<double>::infinity();
  double last_drms = std::numeric_limits<double>::infinity();
  double last_rrms = std::numeric_limits<double>::infinity();
  bool converged = false;
  unsigned iter = 0;
  double exc = 0.0;
  double e_exx = 0.0;
  double quad_e = 0.0;
  double total_e = 0.0;

  for (iter = 1u; iter <= options.max_iterations; ++iter) {
    if (!eval_j_and_xc(exc, quad_e)) return false;
    if (!d_jmat.download(j_mat.data(), j_mat.size(), error) ||
        !d_fock.download(fock.data(), fock.size(), error)) {
      return false;
    }
    if (is_pbe0) {
      if (!d_kmat.download(k_mat.data(), k_mat.size(), error)) return false;
      e_exx = (-0.25 * ax) * trace_product(density, k_mat);
    }

    const double e_kin = trace_product(density, one_e.kinetic);
    const double e_nuc = trace_product(density, one_e.nuclear);
    const double e_j = 0.5 * trace_product(density, j_mat);
    total_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc + e_exx + current_entropy;

    const auto residual = scf::reference::commutator_residual(fock, density, one_e.overlap, nbf);
    last_rrms = scf::reference::residual_rms(residual);
    if (std::isfinite(prev_energy)) {
      last_de = std::abs(total_e - prev_energy);
    }

    if (iter > 1u && last_de <= options.energy_tolerance &&
        last_drms <= options.density_tolerance &&
        last_rrms <= std::max(1.0e-5, 10.0 * options.density_tolerance)) {
      converged = true;
      break;
    }

    const auto fock_extrap = diis.update(fock, residual);
    if (cudaMemcpy(d_fock.ptr, fock_extrap.data(), fock_extrap.size() * sizeof(double),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      error = "CUDA H2D copy of DIIS Fock failed in periodic PBE CUDA";
      return false;
    }
    if (!solve_gamma_roothaan(d_fock.ptr, d_density.ptr, /*write_density=*/true)) {
      return false;
    }
    if (!d_density.download(next_density.data(), next_density.size(), error)) return false;
    last_drms = scf::reference::density_rms(next_density, density);
    prev_energy = total_e;
    density.swap(next_density);
  }

  // Strict final physical verification at the converged density on GPU.
  if (cudaMemcpy(d_density.ptr, density.data(), density.size() * sizeof(double),
                 cudaMemcpyHostToDevice) != cudaSuccess) {
    error = "CUDA H2D copy of final density failed in periodic PBE CUDA";
    return false;
  }
  if (!eval_j_and_xc(exc, quad_e)) return false;
  if (!d_jmat.download(j_mat.data(), j_mat.size(), error) ||
      !d_fock.download(fock.data(), fock.size(), error)) {
    return false;
  }
  if (is_pbe0) {
    if (!d_kmat.download(k_mat.data(), k_mat.size(), error)) return false;
    e_exx = (-0.25 * ax) * trace_product(density, k_mat);
  }

  const double e_kin = trace_product(density, one_e.kinetic);
  const double e_nuc = trace_product(density, one_e.nuclear);
  const double e_j = 0.5 * trace_product(density, j_mat);
  const double internal_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc + e_exx;
  if (converged && is_smeared) {
    if (!solve_gamma_roothaan(d_fock.ptr, d_vxc_tmp.ptr, /*write_density=*/false)) return false;
  } else if (!is_smeared) {
    if (!d_eps.download(eps.data(), eps.size(), error)) return false;
  }
  total_e = internal_e + current_entropy;
  const auto final_res = scf::reference::commutator_residual(fock, density, one_e.overlap, nbf);
  last_rrms = scf::reference::residual_rms(final_res);

  if (options.compute_forces || options.compute_stress) {
    // Build periodic Becke cluster metadata on host first, then allocate all
    // post-SCF derivative device buffers. If the optional full-grid AO cache
    // leaves insufficient device memory for derivative workspaces, release the
    // optional cache, fall back to bounded tile streaming, and retry once.
    detail::PeriodicBeckeCluster cluster;
    if (!detail::build_periodic_becke_cluster(cell, orbital_system, options.grid_spec, cluster,
                                              error)) {
      return false;
    }
    const std::size_t nat = orbital_system.atoms.size();
    const std::size_t m_base = cluster.images.size();
    std::vector<DeviceBeckeImage> h_bimgs;
    h_bimgs.reserve(m_base);
    for (const auto& im : cluster.images) {
      h_bimgs.push_back({static_cast<std::uint32_t>(im.atom), 0u, im.pos[0], im.pos[1], im.pos[2]});
    }

    // Bounded Becke scratch per sub-tile (<= 64 MiB).
    const std::size_t stride = m_base + 1u;
    const std::size_t max_becke_pts =
        std::max<std::size_t>(128u, (64ull * 1024ull * 1024ull) / (3u * stride * sizeof(double)));
    const std::size_t becke_tile_cap = std::min(xc_tile_cap, max_becke_pts);

    DeviceBuffer<double> d_cmat_w, d_wmat;
    DeviceBuffer<std::uint32_t> d_owners;
    DeviceBuffer<double> d_owner_sh, d_ydx, d_ydy, d_ydz, d_xc_derivs;
    DeviceBuffer<DeviceBeckeImage> d_bimgs;
    DeviceBuffer<double> d_a_adj_atom, d_inv_rab, d_inv_rab2, d_rab_vec, d_pair_a_adj;
    DeviceBuffer<double> d_grad_xc, d_stress_xc;
    DeviceBuffer<double> d_b_dists, d_b_p, d_b_w;

    auto reset_deriv_workspace = [&]() {
      d_cmat_w.reset();
      d_wmat.reset();
      d_owners.reset();
      d_owner_sh.reset();
      d_ydx.reset();
      d_ydy.reset();
      d_ydz.reset();
      d_xc_derivs.reset();
      d_bimgs.reset();
      d_a_adj_atom.reset();
      d_inv_rab.reset();
      d_inv_rab2.reset();
      d_rab_vec.reset();
      d_pair_a_adj.reset();
      d_grad_xc.reset();
      d_stress_xc.reset();
      d_b_dists.reset();
      d_b_p.reset();
      d_b_w.reset();
    };
    auto allocate_deriv_workspace = [&](std::string& alloc_err) -> bool {
      return d_cmat_w.allocate(nmo * nbf, alloc_err) && d_wmat.allocate(nbf * nbf, alloc_err) &&
             d_owners.upload(grid.owner_atom.data(), grid.owner_atom.size(), alloc_err) &&
             d_owner_sh.upload(grid.owner_shifted.data(), grid.owner_shifted.size(), alloc_err) &&
             d_ydx.allocate(xc_tile_cap * nbf, alloc_err) &&
             d_ydy.allocate(xc_tile_cap * nbf, alloc_err) &&
             d_ydz.allocate(xc_tile_cap * nbf, alloc_err) &&
             d_xc_derivs.allocate(6u * xc_tile_cap, alloc_err) &&
             d_bimgs.upload(h_bimgs.data(), h_bimgs.size(), alloc_err) &&
             d_a_adj_atom.upload(cluster.a_adj_atom.data(), cluster.a_adj_atom.size(), alloc_err) &&
             d_inv_rab.upload(cluster.inv_rab.data(), cluster.inv_rab.size(), alloc_err) &&
             d_inv_rab2.upload(cluster.inv_rab2.data(), cluster.inv_rab2.size(), alloc_err) &&
             d_rab_vec.upload(cluster.rab_vec.data(), cluster.rab_vec.size(), alloc_err) &&
             d_pair_a_adj.upload(cluster.pair_a_adj.data(), cluster.pair_a_adj.size(), alloc_err) &&
             d_grad_xc.allocate(3u * nat, alloc_err) && d_stress_xc.allocate(9u, alloc_err) &&
             d_b_dists.allocate(becke_tile_cap * stride, alloc_err) &&
             d_b_p.allocate(becke_tile_cap * stride, alloc_err) &&
             d_b_w.allocate(becke_tile_cap * stride, alloc_err);
    };

    std::string deriv_alloc_err;
    if (!allocate_deriv_workspace(deriv_alloc_err)) {
      if (!cache_ao_on_device) {
        error = std::move(deriv_alloc_err);
        return false;
      }
      reset_deriv_workspace();
      d_phi.reset();
      d_gx.reset();
      d_gy.reset();
      d_gz.reset();
      (void)cudaGetLastError();
      cache_ao_on_device = false;
      if (!d_phi.allocate(xc_tile_cap * nbf, error) || !d_gx.allocate(xc_tile_cap * nbf, error) ||
          !d_gy.allocate(xc_tile_cap * nbf, error) || !d_gz.allocate(xc_tile_cap * nbf, error) ||
          !allocate_deriv_workspace(error)) {
        return false;
      }
    }
    const int nbf_i = static_cast<int>(nbf);
    const int nmo_i = static_cast<int>(nmo);
    const double zero = 0.0;
    if (is_smeared) {
      std::vector<double> w_weights(nmo, 0.0);
      for (std::size_t i = 0; i < nmo; ++i) {
        w_weights[i] = smeared_occ.occupations_k[0][i] * eps[i];
      }
      if (!d_occ_weights_gamma.upload(w_weights.data(), nmo, error)) return false;
      const int scale_blocks = static_cast<int>((nmo * nbf + 127u) / 128u);
      scale_occ_columns_kernel<<<scale_blocks, 128>>>(d_cmat.ptr, d_occ_weights_gamma.ptr,
                                                      d_cmat_w.ptr, nmo, nbf, nmo);
      const double one = 1.0;
      if (cublasDgemm(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, nbf_i, nmo_i, &one,
                      d_cmat_w.ptr, nmo_i, d_cmat.ptr, nmo_i, &zero, d_wmat.ptr,
                      nbf_i) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS smeared energy-weighted density build failed in periodic PBE CUDA";
        return false;
      }
    } else {
      // Re-diagonalize final physical Fock on GPU to obtain exact C_occ and eps_occ,
      // then build energy-weighted density W = 2 C_occ diag(eps_occ) C_occ^T on GPU.
      if (!solve_canonical_roothaan_cuda(cublas.handle, cusolver.handle, cusolver.params,
                                         d_fock.ptr, d_xmat.ptr, nbf, nmo, nocc, d_temp_nmo_nbf.ptr,
                                         d_fprime.ptr, d_eps.ptr, d_cmat.ptr, d_vxc_tmp.ptr,
                                         d_syevd_work.ptr, syevd_dbytes, h_syevd_work.data(),
                                         syevd_hbytes, d_info.ptr, error)) {
        return false;
      }
      const int scale_blocks = static_cast<int>((nocc * nbf + 127u) / 128u);
      scale_occ_columns_kernel<<<scale_blocks, 128>>>(d_cmat.ptr, d_eps.ptr, d_cmat_w.ptr, nmo, nbf,
                                                      nocc);
      const double two = 2.0;
      const int nocc_i = static_cast<int>(nocc);
      if (cublasDgemm(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, nbf_i, nocc_i, &two,
                      d_cmat_w.ptr, nmo_i, d_cmat.ptr, nmo_i, &zero, d_wmat.ptr,
                      nbf_i) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS energy-weighted density build failed in periodic PBE CUDA";
        return false;
      }
    }
    std::vector<double> w_mat(nbf * nbf, 0.0);
    if (!d_wmat.download(w_mat.data(), w_mat.size(), error)) return false;

    double mad_dsds_trace = 0.0;
    if (is_pbe0) {
      std::vector<double> ds(nbf * nbf, 0.0);
      for (std::size_t i = 0; i < nbf; ++i) {
        for (std::size_t k = 0; k < nbf; ++k) {
          const double dik = density[i * nbf + k];
          for (std::size_t j = 0; j < nbf; ++j) ds[i * nbf + j] += dik * one_e.overlap[k * nbf + j];
        }
      }
      const double fac = 0.5 * ax * madelung_const;
      for (std::size_t i = 0; i < nbf; ++i) {
        for (std::size_t j = 0; j < nbf; ++j) {
          double dsd_ij = 0.0;
          for (std::size_t k = 0; k < nbf; ++k) dsd_ij += ds[i * nbf + k] * density[k * nbf + j];
          w_mat[i * nbf + j] += fac * dsd_ij;
          mad_dsds_trace += dsd_ij * one_e.overlap[j * nbf + i];
        }
      }
    }
    if (cudaMemset(d_grad_xc.ptr, 0, 3u * nat * sizeof(double)) != cudaSuccess ||
        cudaMemset(d_stress_xc.ptr, 0, 9u * sizeof(double)) != cudaSuccess ||
        cudaMemset(d_xc_err.ptr, 0, sizeof(int)) != cudaSuccess) {
      error = "cudaMemset XC derivative accumulators failed in periodic PBE CUDA";
      return false;
    }

    const unsigned becke_iters =
        options.grid_spec.partition_iterations == 0u ? 3u : options.grid_spec.partition_iterations;
    const double one = 1.0;

    for (std::size_t offset = 0; offset < npts; offset += kCudaXcTilePoints) {
      const std::size_t count = std::min(kCudaXcTilePoints, npts - offset);
      const int count_i = static_cast<int>(count);
      const double* tile_phi = nullptr;
      const double* tile_gx = nullptr;
      const double* tile_gy = nullptr;
      const double* tile_gz = nullptr;
      if (cache_ao_on_device) {
        const std::size_t base = offset * nbf;
        tile_phi = d_phi.ptr + base;
        tile_gx = d_gx.ptr + base;
        tile_gy = d_gy.ptr + base;
        tile_gz = d_gz.ptr + base;
      } else {
        const int ao_blocks = static_cast<int>((count + kAoBlockThreads - 1u) / kAoBlockThreads);
        periodic_ao_grid_kernel<<<ao_blocks, kAoBlockThreads>>>(
            dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
            d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
            static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf,
            d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
        tile_phi = d_phi.ptr;
        tile_gx = d_gx.ptr;
        tile_gy = d_gy.ptr;
        tile_gz = d_gz.ptr;
      }

      if (cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one,
                      d_density.ptr, nbf_i, tile_phi, nbf_i, &zero, d_xdphi.ptr,
                      nbf_i) != CUBLAS_STATUS_SUCCESS ||
          cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one,
                      d_density.ptr, nbf_i, tile_gx, nbf_i, &zero, d_ydx.ptr,
                      nbf_i) != CUBLAS_STATUS_SUCCESS ||
          cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one,
                      d_density.ptr, nbf_i, tile_gy, nbf_i, &zero, d_ydy.ptr,
                      nbf_i) != CUBLAS_STATUS_SUCCESS ||
          cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one,
                      d_density.ptr, nbf_i, tile_gz, nbf_i, &zero, d_ydz.ptr,
                      nbf_i) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS D*{Phi,Gx,Gy,Gz} failed in periodic PBE CUDA derivatives";
        return false;
      }

      const int xc_blocks = static_cast<int>((count + kXcBlockThreads - 1u) / kXcBlockThreads);
      periodic_pbe_xc_deriv_prep_kernel<<<xc_blocks, kXcBlockThreads>>>(
          tile_phi, tile_gx, tile_gy, tile_gz, d_xdphi.ptr, d_ydx.ptr, d_ydy.ptr, d_ydz.ptr,
          d_weights.ptr + offset, count, nbf, xc_func, d_xc_derivs.ptr, d_xc_err.ptr);

      periodic_pbe_xc_ao_deriv_kernel<<<xc_blocks, kXcBlockThreads>>>(
          dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
          d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
          static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset,
          d_owners.ptr + offset, d_owner_sh.ptr + 3u * offset, d_xdphi.ptr, d_ydx.ptr, d_ydy.ptr,
          d_ydz.ptr, d_xc_derivs.ptr, count, nbf, options.compute_forces, options.compute_stress,
          d_grad_xc.ptr, d_stress_xc.ptr);

      for (std::size_t sub = 0; sub < count; sub += becke_tile_cap) {
        const std::size_t sub_count = std::min(becke_tile_cap, count - sub);
        const int b_blocks = static_cast<int>((sub_count + kXcBlockThreads - 1u) / kXcBlockThreads);
        periodic_pbe_becke_deriv_kernel<<<b_blocks, kXcBlockThreads>>>(
            d_bimgs.ptr, m_base, nat, d_a_adj_atom.ptr, d_inv_rab.ptr, d_inv_rab2.ptr,
            d_rab_vec.ptr, d_pair_a_adj.ptr, becke_iters, d_points.ptr + 3u * (offset + sub),
            d_owners.ptr + (offset + sub), d_owner_sh.ptr + 3u * (offset + sub),
            d_xc_derivs.ptr + 6u * sub, sub_count, d_b_dists.ptr, d_b_p.ptr, d_b_w.ptr,
            options.compute_forces, options.compute_stress, d_grad_xc.ptr, d_stress_xc.ptr);
      }
    }

    int host_xc_err = 0;
    if (!d_xc_err.download(&host_xc_err, 1u, error)) return false;
    if (host_xc_err != 0) {
      error = "periodic PBE CUDA XC derivative evaluation rejected density feature";
      return false;
    }

    std::vector<double> g_xc(options.compute_forces ? 3u * nat : 0u, 0.0);
    std::array<double, 9> s_xc{};
    if (options.compute_forces && !d_grad_xc.download(g_xc.data(), g_xc.size(), error)) {
      return false;
    }
    if (options.compute_stress && !d_stress_xc.download(s_xc.data(), 9u, error)) {
      return false;
    }

    // Exact Ewald, 1e/Pulay, and RS-GDF Coulomb/Exchange nuclear and strain derivatives.
    std::vector<double> g_ion, g_1e, g_df, g_exx;
    std::array<double, 9> s_ion{}, s_1e{}, s_df{}, s_exx{};
    std::vector<double>* p_g_ion = options.compute_forces ? &g_ion : nullptr;
    std::vector<double>* p_g_1e = options.compute_forces ? &g_1e : nullptr;
    std::vector<double>* p_g_df = options.compute_forces ? &g_df : nullptr;
    std::vector<double>* p_g_exx = options.compute_forces ? &g_exx : nullptr;
    std::array<double, 9>* p_s_ion = options.compute_stress ? &s_ion : nullptr;
    std::array<double, 9>* p_s_1e = options.compute_stress ? &s_1e : nullptr;
    std::array<double, 9>* p_s_df = options.compute_stress ? &s_df : nullptr;
    std::array<double, 9>* p_s_exx = options.compute_stress ? &s_exx : nullptr;

    if (!integrals::evaluate_periodic_ion_ewald_derivatives_cuda(
            cell, orbital_system.atoms, device_id, options.ewald_eta_override,
            options.screening_tolerance, p_g_ion, p_s_ion, error) ||
        !integrals::evaluate_periodic_one_electron_gamma_derivatives(
            cell, orbital_system, density, w_mat, gopt, p_g_1e, p_s_1e, error) ||
        !integrals::evaluate_periodic_rs_gdf_gamma_derivatives(
            cell, orbital_system, *aux_ptr, df, density, gopt, p_g_df, p_s_df, error)) {
      return false;
    }
    if (is_pbe0) {
      if (!integrals::evaluate_periodic_rs_gdf_gamma_exchange_derivatives(
              cell, orbital_system, *aux_ptr, df, density, ax, gopt, p_g_exx, p_s_exx, error)) {
        return false;
      }
    } else if (options.compute_forces) {
      g_exx.assign(3u * nat, 0.0);
    }

    if (options.compute_forces) {
      result.forces.assign(3u * nat, 0.0);
      for (std::size_t k = 0; k < 3u * nat; ++k) {
        result.forces[k] = -(g_ion[k] + g_1e[k] + g_df[k] + g_exx[k] + g_xc[k]);
      }
    }
    if (options.compute_stress) {
      const double inv_vol = 1.0 / cell.volume();
      const double mad_strain_coeff = is_pbe0 ? (-0.25 * ax * mad_dsds_trace) : 0.0;
      std::array<double, 9> raw{};
      for (std::size_t k = 0; k < 9u; ++k) {
        raw[k] = (s_ion[k] + s_1e[k] + s_df[k] + s_exx[k] + mad_strain_coeff * d_madelung_d_eps[k] +
                  s_xc[k]) *
                 inv_vol;
      }
      for (int a = 0; a < 3; ++a) {
        for (int b = 0; b < 3; ++b) {
          result.stress[static_cast<std::size_t>(3 * a + b)] =
              0.5 *
              (raw[static_cast<std::size_t>(3 * a + b)] + raw[static_cast<std::size_t>(3 * b + a)]);
        }
      }
      result.has_stress = true;
    }
  }

  result.converged = converged;
  result.iterations = std::min(iter, options.max_iterations);
  result.total_energy = total_e;
  result.ion_ewald_energy = one_e.ion_ewald_energy;
  result.kinetic_energy = e_kin;
  result.nuclear_energy = e_nuc;
  result.hartree_energy = e_j;
  result.exact_exchange_energy = e_exx;
  result.xc_energy = exc;
  result.internal_energy = internal_e;
  result.entropy_energy = current_entropy;
  result.fermi_level = current_fermi;
  result.has_smearing = is_smeared;
  result.energy_change = std::isfinite(last_de) ? last_de : 0.0;
  result.density_rms = std::isfinite(last_drms) ? last_drms : 0.0;
  result.residual_rms = last_rrms;
  result.electron_count = trace_product(density, one_e.overlap);
  result.quadrature_electrons = quad_e;
  result.ewald_eta = one_e.ewald_eta;
  result.df_omega = df.omega;
  result.grid_points = grid.size();
  result.canonical_mo_count = nmo;
  result.df_retained_bytes = df.retained_bytes;
  result.nbf = nbf;
  result.scf_kpoints = {core::PeriodicKPoint{{0.0, 0.0, 0.0}, 1.0}};
  result.scf_densities_k.resize(1u);
  result.scf_densities_k[0].resize(density.size());
  for (std::size_t i = 0; i < density.size(); ++i) {
    result.scf_densities_k[0][i] = std::complex<double>(density[i], 0.0);
  }
  if (!df.build_fitted_coefficients(density, result.scf_df_coeffs, error)) return false;
  result.density = std::move(density);
  result.fock = std::move(fock);
  result.orbital_energies = std::move(eps);
  return true;
}

bool evaluate_periodic_rks_bands_cuda(const core::System& orbital_system,
                                      const core::System* auxiliary_basis, int device_id,
                                      const PeriodicRksOptions& options,
                                      const PeriodicRksResult& scf_state,
                                      const std::vector<core::PeriodicKPoint>& band_kpoints,
                                      bool compute_projections, PeriodicBandStructureResult& out,
                                      std::string& error) {
  out = {};
  if (!orbital_system.periodic.enabled) {
    error = "periodic band CUDA evaluation requires a periodic system";
    return false;
  }
  if (!scf_state.converged || scf_state.scf_kpoints.empty() ||
      scf_state.scf_densities_k.size() != scf_state.scf_kpoints.size() ||
      (scf_state.unrestricted &&
       scf_state.scf_densities_beta_k.size() != scf_state.scf_kpoints.size()) ||
      scf_state.scf_df_coeffs.empty()) {
    error = "periodic band CUDA evaluation requires a converged periodic SCF state";
    return false;
  }
  if (band_kpoints.empty()) {
    error = "periodic band CUDA evaluation requires at least one band k-point";
    return false;
  }
  runtime::CudaDeviceScope device_scope(device_id, std::nothrow);
  if (device_scope.status() != cudaSuccess) {
    error = std::string("cudaSetDevice failed in periodic band CUDA evaluation: ") +
            cudaGetErrorString(device_scope.status());
    return false;
  }

  core::PeriodicCell cell;
  if (!core::PeriodicCell::create(orbital_system.periodic.lattice, orbital_system.periodic.pbc,
                                  cell, error)) {
    return false;
  }
  const core::System& normalized_orb = orbital_system;
  core::System generated_aux;
  const core::System* aux_ptr = auxiliary_basis;
  if (aux_ptr == nullptr) {
    if (!integrals::make_even_tempered_auxiliary_basis(normalized_orb, generated_aux, error)) {
      return false;
    }
    aux_ptr = &generated_aux;
  }
  const core::System& normalized_aux = *aux_ptr;

  integrals::PeriodicGaussianOptions gopt;
  gopt.screening_tolerance = options.screening_tolerance;
  gopt.ewald_eta_override = options.ewald_eta_override;
  gopt.df_omega_override = options.df_omega_override;
  gopt.df_metric_threshold = options.df_metric_threshold;
  gopt.df_memory_budget_bytes = options.df_memory_budget_bytes;

  // 1. One-electron Bloch operators and RS-GDF Coulomb engine at band k-points.
  integrals::PeriodicOneElectronKPoints one_e_band;
  if (!integrals::build_periodic_one_electron_kpoints(cell, normalized_orb, band_kpoints, gopt,
                                                      one_e_band, error)) {
    return false;
  }
  const std::size_t nbf = one_e_band.nbf;
  const std::size_t nbk = band_kpoints.size();
  const std::size_t nsk = scf_state.scf_kpoints.size();
  if (scf_state.nbf != nbf) {
    error = "periodic band CUDA evaluation basis size mismatch against converged SCF state";
    return false;
  }

  integrals::PeriodicRsGdfKPoints df_band;
  if (!integrals::build_periodic_rs_gdf_kpoints(cell, normalized_orb, normalized_aux, band_kpoints,
                                                one_e_band.overlap_k, gopt, df_band, error)) {
    return false;
  }
  std::vector<double> h_q;
  if (!df_band.compute_q_from_fitted_coefficients(scf_state.scf_df_coeffs, h_q, error)) {
    return false;
  }

  const bool is_uks = scf_state.unrestricted;
  const bool is_program = (options.xc_functional == PeriodicXcFunctional::Program);
  const CudaXcPointProgram* cuda_program = nullptr;
  if (is_program) {
    cuda_program = generated::automatic_cuda_point_entry(options.cuda_functional_code);
    if (cuda_program == nullptr || cuda_program->launch_stationary == nullptr) {
      error =
          "periodic band CUDA Program XC functional has no qualified CUDA stationary point program";
      return false;
    }
  }
  const bool is_pbe0 = (options.xc_functional == PeriodicXcFunctional::Pbe0) ||
                       (is_program && options.exact_exchange_fraction > 0.0);
  const bool is_hse06 = (options.xc_functional == PeriodicXcFunctional::Hse06);
  const bool has_exx = is_pbe0 || is_hse06;
  const bool is_r2scan = (options.xc_functional == PeriodicXcFunctional::R2scan) ||
                         (is_program && (cuda_program->ingredient_mask & 8u) != 0u);
  const double ax = is_program ? options.exact_exchange_fraction : (has_exx ? 0.25 : 0.0);
  std::vector<std::vector<std::complex<double>>> k_band_host, k_band_beta_host;
  if (has_exx) {
    integrals::PeriodicGaussianOptions gopt_exx = gopt;
    if (is_hse06) gopt_exx.exchange_sr_omega = options.exchange_sr_omega;
    if (!integrals::build_periodic_rs_gdf_band_exchange_k(
            cell, normalized_orb, normalized_aux, scf_state.scf_kpoints, scf_state.scf_densities_k,
            band_kpoints, one_e_band.overlap_k, gopt_exx, k_band_host, error)) {
      return false;
    }
    if (is_uks) {
      if (!integrals::build_periodic_rs_gdf_band_exchange_k(
              cell, normalized_orb, normalized_aux, scf_state.scf_kpoints,
              scf_state.scf_densities_beta_k, band_kpoints, one_e_band.overlap_k, gopt_exx,
              k_band_beta_host, error)) {
        return false;
      }
    }
  }

  // 2. Unit-cell Becke grid & shell metadata upload.
  detail::PeriodicUnitCellGrid grid;
  if (!detail::build_periodic_becke_grid(cell, normalized_orb, options.grid_spec,
                                         options.grid_level, grid, error)) {
    return false;
  }
  std::size_t grid_nbf = 0;
  const auto grid_shells =
      detail::prepare_periodic_grid_shells(normalized_orb, options.screening_tolerance, grid_nbf);
  if (grid_nbf != nbf) {
    error = "periodic band CUDA AO grid basis count mismatch";
    return false;
  }
  double max_shell_r = 0.0;
  for (const auto& s : grid_shells) {
    if (s.l > 4u || s.cart_components.size() > 15u) {
      error = "periodic band CUDA currently supports orbital shells through g (l <= 4)";
      return false;
    }
    max_shell_r = std::max(max_shell_r, std::sqrt(s.cutoff_radius_sq));
  }
  const auto& dnorms = cell.direct_norms();
  const double half_diag = 0.5 * (dnorms[0] + dnorms[1] + dnorms[2]);
  std::vector<core::LatticeTranslation> ao_trans;
  if (!cell.enumerate_lattice_translations(max_shell_r + half_diag + 1.0e-6,
                                           core::kDefaultMaxLatticeImages, true, ao_trans, error)) {
    return false;
  }
  std::sort(ao_trans.begin(), ao_trans.end(),
            [](const core::LatticeTranslation& a, const core::LatticeTranslation& b) {
              return a.norm_squared < b.norm_squared;
            });

  DeviceCellData dev_cell{};
  const auto& lat = cell.lattice();
  const auto& inv_lat = cell.inverse_lattice();
  for (int k = 0; k < 9; ++k) {
    dev_cell.lattice[k] = lat[static_cast<std::size_t>(k)];
    dev_cell.inv_lattice[k] = inv_lat[static_cast<std::size_t>(k)];
  }
  dev_cell.half_diag = half_diag;

  std::vector<DeviceShellDesc> h_shells;
  std::vector<DevicePrim> h_prims;
  std::vector<DeviceCartExp> h_cart_exps;
  std::vector<double> h_cart_to_ao;
  std::vector<std::size_t> atom_of_ao(nbf, 0u);
  h_shells.reserve(grid_shells.size());
  for (const auto& sh : grid_shells) {
    for (std::size_t a = 0; a < sh.ao_count; ++a) atom_of_ao[sh.ao_begin + a] = sh.atom_index;
    DeviceShellDesc ds{};
    ds.atom_index = static_cast<std::uint32_t>(sh.atom_index);
    ds.ao_begin = static_cast<std::uint32_t>(sh.ao_begin);
    ds.ao_count = static_cast<std::uint32_t>(sh.ao_count);
    ds.l = static_cast<std::uint32_t>(sh.l);
    ds.ncart = static_cast<std::uint32_t>(sh.cart_components.size());
    ds.prim_begin = static_cast<std::uint32_t>(h_prims.size());
    ds.prim_count = static_cast<std::uint32_t>(sh.primitives.size());
    ds.cart_exp_begin = static_cast<std::uint32_t>(h_cart_exps.size());
    ds.cart_to_ao_begin = static_cast<std::uint32_t>(h_cart_to_ao.size());
    ds.cutoff_radius_sq = sh.cutoff_radius_sq;
    const double r_break = std::sqrt(sh.cutoff_radius_sq) + half_diag;
    ds.tr_break_sq = r_break * r_break;
    ds.center[0] = sh.center[0];
    ds.center[1] = sh.center[1];
    ds.center[2] = sh.center[2];
    for (const auto& pr : sh.primitives) h_prims.push_back({pr.exponent, pr.coefficient});
    for (const auto& lc : sh.cart_components) {
      h_cart_exps.push_back({static_cast<std::uint8_t>(lc[0]), static_cast<std::uint8_t>(lc[1]),
                             static_cast<std::uint8_t>(lc[2]), 0u});
    }
    h_cart_to_ao.insert(h_cart_to_ao.end(), sh.cart_to_ao.begin(), sh.cart_to_ao.end());
    h_shells.push_back(ds);
  }
  std::vector<DeviceTrans> h_trans;
  h_trans.reserve(ao_trans.size());
  for (const auto& tr : ao_trans) {
    h_trans.push_back({tr.vector[0], tr.vector[1], tr.vector[2], tr.norm_squared, tr.shift[0],
                       tr.shift[1], tr.shift[2], 0});
  }

  CublasGuard cublas;
  CusolverGuard cusolver;
  if (!cublas.create(error) || !cusolver.create(error)) return false;

  const int nbf_i = static_cast<int>(nbf);
  DeviceBuffer<cuDoubleComplex> d_eig_mat;
  DeviceBuffer<char> d_heevd_work;
  DeviceBuffer<double> d_eig_vals;
  DeviceBuffer<int> d_info;
  if (!d_eig_mat.allocate(nbf * nbf, error) || !d_eig_vals.allocate(nbf, error) ||
      !d_info.allocate(1u, error)) {
    return false;
  }
  std::size_t heevd_dbytes = 0u;
  std::size_t heevd_hbytes = 0u;
  if (cusolverDnXsyevd_bufferSize(cusolver.handle, cusolver.params, CUSOLVER_EIG_MODE_VECTOR,
                                  CUBLAS_FILL_MODE_LOWER, static_cast<std::int64_t>(nbf),
                                  CUDA_C_64F, d_eig_mat.ptr, static_cast<std::int64_t>(nbf),
                                  CUDA_R_64F, d_eig_vals.ptr, CUDA_C_64F, &heevd_dbytes,
                                  &heevd_hbytes) != CUSOLVER_STATUS_SUCCESS) {
    error = "cusolverDnXsyevd_bufferSize failed in periodic band CUDA";
    return false;
  }
  if (!d_heevd_work.allocate(std::max<std::size_t>(1u, heevd_dbytes), error)) {
    return false;
  }
  std::vector<char> h_heevd_work(std::max<std::size_t>(1u, heevd_hbytes), 0);

  // Upload SCF densities, band H_core / S / L_re / L_im, and grid data.
  std::vector<DeviceBuffer<cuDoubleComplex>> d_scf_density_k(nsk);
  std::vector<DeviceBuffer<cuDoubleComplex>> d_scf_density_beta_k(is_uks ? nsk : 0u);
  for (std::size_t m = 0; m < nsk; ++m) {
    const auto d_col = hermitian_row_to_col(scf_state.scf_densities_k[m]);
    if (!d_scf_density_k[m].upload(d_col.data(), d_col.size(), error)) return false;
    if (is_uks) {
      const auto db_col = hermitian_row_to_col(scf_state.scf_densities_beta_k[m]);
      if (!d_scf_density_beta_k[m].upload(db_col.data(), db_col.size(), error)) return false;
    }
  }

  std::vector<DeviceBuffer<cuDoubleComplex>> d_hcore_b(nbk), d_j_b(nbk), d_vxc_b(nbk);
  std::vector<DeviceBuffer<cuDoubleComplex>> d_vxc_beta_b(is_uks ? nbk : 0u);
  std::vector<DeviceBuffer<cuDoubleComplex>> d_fock_b(nbk), d_s_b(nbk), d_x_b(nbk);
  std::vector<std::size_t> nmo_b(nbk, 0u);
  std::vector<cuDoubleComplex> eig_host(nbf * nbf);
  std::vector<double> evals_host(nbf);
  std::size_t min_nmo = nbf;

  for (std::size_t b = 0; b < nbk; ++b) {
    const auto s_col = hermitian_row_to_col(one_e_band.overlap_k[b]);
    if (!d_s_b[b].upload(s_col.data(), s_col.size(), error) ||
        !d_eig_mat.upload(s_col.data(), s_col.size(), error)) {
      return false;
    }
    if (cusolverDnXsyevd(cusolver.handle, cusolver.params, CUSOLVER_EIG_MODE_VECTOR,
                         CUBLAS_FILL_MODE_LOWER, static_cast<std::int64_t>(nbf), CUDA_C_64F,
                         d_eig_mat.ptr, static_cast<std::int64_t>(nbf), CUDA_R_64F, d_eig_vals.ptr,
                         CUDA_C_64F, d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(),
                         heevd_hbytes, d_info.ptr) != CUSOLVER_STATUS_SUCCESS) {
      error = "cuSOLVER overlap diagonalization failed in periodic band CUDA";
      return false;
    }
    int host_info = 0;
    if (!d_info.download(&host_info, 1u, error) || host_info != 0) {
      error = "cuSOLVER overlap eigensolver returned non-zero info in periodic band CUDA";
      return false;
    }
    if (!d_eig_mat.download(eig_host.data(), eig_host.size(), error) ||
        !d_eig_vals.download(evals_host.data(), evals_host.size(), error)) {
      return false;
    }
    const double overlap_threshold = std::max(options.overlap_lindep_threshold, 1.0e-12);
    std::vector<std::size_t> kept;
    kept.reserve(nbf);
    for (std::size_t j = 0; j < nbf; ++j) {
      if (!std::isfinite(evals_host[j])) {
        error = "cuSOLVER overlap eigensolver produced nonfinite eigenvalue in periodic band CUDA";
        return false;
      }
      if (evals_host[j] > overlap_threshold) kept.push_back(j);
    }
    if (kept.empty()) {
      error = "periodic band CUDA evaluation produced zero linearly independent orbitals";
      return false;
    }
    nmo_b[b] = kept.size();
    min_nmo = std::min(min_nmo, kept.size());
    std::vector<cuDoubleComplex> x_col(nbf * kept.size());
    for (std::size_t r = 0; r < kept.size(); ++r) {
      const std::size_t col = kept[r];
      const double inv_sqrt = 1.0 / std::sqrt(evals_host[col]);
      for (std::size_t i = 0; i < nbf; ++i) {
        const auto u = eig_host[col * nbf + i];
        x_col[r * nbf + i] = make_z64(u.x * inv_sqrt, u.y * inv_sqrt);
      }
    }
    if (!d_x_b[b].upload(x_col.data(), x_col.size(), error)) return false;

    const auto kin_col = hermitian_row_to_col(one_e_band.kinetic_k[b]);
    const auto nuc_col = hermitian_row_to_col(one_e_band.nuclear_k[b]);
    std::vector<cuDoubleComplex> hcore_col(nbf * nbf);
    for (std::size_t i = 0; i < nbf * nbf; ++i) {
      hcore_col[i] = make_z64(kin_col[i].x + nuc_col[i].x, kin_col[i].y + nuc_col[i].y);
    }
    if (!d_hcore_b[b].upload(hcore_col.data(), hcore_col.size(), error) ||
        !d_j_b[b].allocate(nbf * nbf, error) || !d_vxc_b[b].allocate(nbf * nbf, error) ||
        !d_fock_b[b].allocate(nbf * nbf, error)) {
      return false;
    }
    if (cudaMemset(d_vxc_b[b].ptr, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess) {
      error = "cudaMemset d_vxc_b failed in periodic band CUDA";
      return false;
    }
    if (is_uks) {
      if (!d_vxc_beta_b[b].allocate(nbf * nbf, error)) return false;
      if (cudaMemset(d_vxc_beta_b[b].ptr, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess) {
        error = "cudaMemset d_vxc_beta_b failed in periodic band CUDA";
        return false;
      }
    }
  }

  // 3. GPU RS-GDF Coulomb J(k_b) = L(k_b) * q.
  const int mat_blocks = static_cast<int>((nbf * nbf + 127u) / 128u);
  if (df_band.metric_rank > 0u && df_band.nbf_pair > 0u) {
    DeviceBuffer<double> d_q, d_j_re, d_j_im, d_l_re, d_l_im;
    if (!d_q.upload(h_q.data(), h_q.size(), error) || !d_j_re.allocate(df_band.nbf_pair, error) ||
        !d_j_im.allocate(df_band.nbf_pair, error) ||
        !d_l_re.allocate(df_band.nbf_pair * df_band.metric_rank, error) ||
        !d_l_im.allocate(df_band.nbf_pair * df_band.metric_rank, error)) {
      return false;
    }
    const int rank_i = static_cast<int>(df_band.metric_rank);
    const int pair_i = static_cast<int>(df_band.nbf_pair);
    const double one_d = 1.0, zero_d = 0.0;
    for (std::size_t b = 0; b < nbk; ++b) {
      if (!d_l_re.upload(df_band.three_center_fit_re[b].data(),
                         df_band.three_center_fit_re[b].size(), error) ||
          !d_l_im.upload(df_band.three_center_fit_im[b].data(),
                         df_band.three_center_fit_im[b].size(), error)) {
        return false;
      }
      if (cublasDgemv(cublas.handle, CUBLAS_OP_T, rank_i, pair_i, &one_d, d_l_re.ptr, rank_i,
                      d_q.ptr, 1, &zero_d, d_j_re.ptr, 1) != CUBLAS_STATUS_SUCCESS ||
          cublasDgemv(cublas.handle, CUBLAS_OP_T, rank_i, pair_i, &one_d, d_l_im.ptr, rank_i,
                      d_q.ptr, 1, &zero_d, d_j_im.ptr, 1) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS band RS-GDF Coulomb contraction failed";
        return false;
      }
      unpack_hermitian_kpoint_j_kernel<<<mat_blocks, 128>>>(d_j_re.ptr, d_j_im.ptr, d_j_b[b].ptr,
                                                            nbf);
    }
  } else {
    for (std::size_t b = 0; b < nbk; ++b) {
      if (cudaMemset(d_j_b[b].ptr, 0, nbf * nbf * sizeof(cuDoubleComplex)) != cudaSuccess) {
        error = "cudaMemset d_j_b failed in periodic band CUDA";
        return false;
      }
    }
  }

  // 4. GPU tiled Becke XC integration: Pass 1 on SCF k-mesh, Pass 2 on band k-points.
  const std::size_t npts = grid.size();
  const std::size_t xc_tile_cap =
      std::min<std::size_t>(kCudaXcTilePoints, std::max<std::size_t>(1u, npts));
  const std::size_t max_xc_blocks = (xc_tile_cap + kXcBlockThreads - 1u) / kXcBlockThreads;

  DeviceBuffer<double> d_points, d_weights, d_cart_to_ao;
  DeviceBuffer<DeviceShellDesc> d_shells;
  DeviceBuffer<DevicePrim> d_prims;
  DeviceBuffer<DeviceCartExp> d_cart_exps;
  DeviceBuffer<DeviceTrans> d_trans;
  DeviceBuffer<cuDoubleComplex> d_phi, d_gx, d_gy, d_gz, d_u_dphi, d_yx, d_yy, d_yz, d_amat;
  DeviceBuffer<double> d_rho_buf, d_grx_buf, d_gry_buf, d_grz_buf, d_tau_buf, d_xc_derivs;
  DeviceBuffer<double> d_rho_b_buf, d_gbx_buf, d_gby_buf, d_gbz_buf, d_tau_b_buf, d_xc_derivs_b;
  DeviceBuffer<double> d_block_exc, d_block_nel;
  DeviceBuffer<double> d_prog_features;
  DeviceBuffer<DevicePointValue> d_prog_vals;
  DeviceBuffer<int> d_xc_err;
  if (!d_points.upload(grid.points.data(), grid.points.size(), error) ||
      !d_prog_features.allocate(cuda_program ? 10u * xc_tile_cap : 1u, error) ||
      !d_prog_vals.allocate(cuda_program ? xc_tile_cap : 1u, error) ||
      !d_weights.upload(grid.weights.data(), grid.weights.size(), error) ||
      !d_shells.upload(h_shells.data(), h_shells.size(), error) ||
      !d_prims.upload(h_prims.data(), h_prims.size(), error) ||
      !d_cart_exps.upload(h_cart_exps.data(), h_cart_exps.size(), error) ||
      !d_cart_to_ao.upload(h_cart_to_ao.data(), h_cart_to_ao.size(), error) ||
      !d_trans.upload(h_trans.data(), h_trans.size(), error) ||
      !d_phi.allocate(xc_tile_cap * nbf, error) || !d_gx.allocate(xc_tile_cap * nbf, error) ||
      !d_gy.allocate(xc_tile_cap * nbf, error) || !d_gz.allocate(xc_tile_cap * nbf, error) ||
      !d_u_dphi.allocate(xc_tile_cap * nbf, error) ||
      !d_yx.allocate(is_r2scan ? xc_tile_cap * nbf : 1u, error) ||
      !d_yy.allocate(is_r2scan ? xc_tile_cap * nbf : 1u, error) ||
      !d_yz.allocate(is_r2scan ? xc_tile_cap * nbf : 1u, error) ||
      !d_amat.allocate(xc_tile_cap * nbf, error) || !d_rho_buf.allocate(xc_tile_cap, error) ||
      !d_grx_buf.allocate(xc_tile_cap, error) || !d_gry_buf.allocate(xc_tile_cap, error) ||
      !d_grz_buf.allocate(xc_tile_cap, error) || !d_tau_buf.allocate(xc_tile_cap, error) ||
      !d_xc_derivs.allocate(6u * xc_tile_cap, error) ||
      !d_rho_b_buf.allocate(is_uks ? xc_tile_cap : 1u, error) ||
      !d_gbx_buf.allocate(is_uks ? xc_tile_cap : 1u, error) ||
      !d_gby_buf.allocate(is_uks ? xc_tile_cap : 1u, error) ||
      !d_gbz_buf.allocate(is_uks ? xc_tile_cap : 1u, error) ||
      !d_tau_b_buf.allocate(is_uks ? xc_tile_cap : 1u, error) ||
      !d_xc_derivs_b.allocate(is_uks ? 6u * xc_tile_cap : 1u, error) ||
      !d_block_exc.allocate(std::max<std::size_t>(1u, max_xc_blocks), error) ||
      !d_block_nel.allocate(std::max<std::size_t>(1u, max_xc_blocks), error) ||
      !d_xc_err.allocate(1u, error)) {
    return false;
  }
  if (cudaMemset(d_xc_err.ptr, 0, sizeof(int)) != cudaSuccess) {
    error = "cudaMemset d_xc_err failed in periodic band CUDA";
    return false;
  }

  const int xc_func = static_cast<int>(options.xc_functional);
  const cuDoubleComplex one_z = make_z64(1.0, 0.0);
  const cuDoubleComplex zero_z = make_z64(0.0, 0.0);

  for (std::size_t offset = 0; offset < npts; offset += kCudaXcTilePoints) {
    const std::size_t count = std::min(kCudaXcTilePoints, npts - offset);
    const int count_i = static_cast<int>(count);
    const int ao_blocks = static_cast<int>((count + kAoBlockThreads - 1u) / kAoBlockThreads);
    const int xc_blocks = static_cast<int>((count + kXcBlockThreads - 1u) / kXcBlockThreads);

    // Pass 1: Converged SCF electron density, gradient, and kinetic density.
    for (std::size_t m = 0; m < nsk; ++m) {
      const auto& kf = scf_state.scf_kpoints[m].fractional;
      periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
          dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
          d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
          static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf, kf[0],
          kf[1], kf[2], d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
      auto accum_scf_spin = [&](const cuDoubleComplex* d_dens_m, double* rho_b, double* gx_b,
                                double* gy_b, double* gz_b, double* tau_b) -> bool {
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                       d_dens_m, nbf_i, d_phi.ptr, nbf_i, &zero_z, d_u_dphi.ptr,
                       nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS SCF D(k)^T * Phi(k) failed in periodic band CUDA";
          return false;
        }
        if (is_r2scan) {
          if (zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, d_gx.ptr, nbf_i, &zero_z, d_yx.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, d_gy.ptr, nbf_i, &zero_z, d_yy.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, count_i, nbf_i, &one_z,
                         d_dens_m, nbf_i, d_gz.ptr, nbf_i, &zero_z, d_yz.ptr,
                         nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS SCF meta-GGA D(k)^T * grad Phi(k) failed in periodic band CUDA";
            return false;
          }
        }
        periodic_xc_density_accum_kpoint_kernel<<<xc_blocks, kXcBlockThreads>>>(
            d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr, d_u_dphi.ptr, d_yx.ptr, d_yy.ptr, d_yz.ptr,
            scf_state.scf_kpoints[m].weight, count, nbf, is_r2scan, m == 0u, rho_b, gx_b, gy_b,
            gz_b, tau_b);
        return true;
      };
      if (!accum_scf_spin(d_scf_density_k[m].ptr, d_rho_buf.ptr, d_grx_buf.ptr, d_gry_buf.ptr,
                          d_grz_buf.ptr, d_tau_buf.ptr)) {
        return false;
      }
      if (is_uks && !accum_scf_spin(d_scf_density_beta_k[m].ptr, d_rho_b_buf.ptr, d_gbx_buf.ptr,
                                    d_gby_buf.ptr, d_gbz_buf.ptr, d_tau_b_buf.ptr)) {
        return false;
      }
    }

    if (is_uks) {
      launch_periodic_xc_point_uks(
          xc_blocks, d_rho_buf.ptr, d_grx_buf.ptr, d_gry_buf.ptr, d_grz_buf.ptr, d_tau_buf.ptr,
          d_rho_b_buf.ptr, d_gbx_buf.ptr, d_gby_buf.ptr, d_gbz_buf.ptr, d_tau_b_buf.ptr,
          d_weights.ptr + offset, count, xc_func, options.exchange_sr_omega, is_r2scan,
          cuda_program, d_prog_features.ptr, d_prog_vals.ptr, d_xc_derivs.ptr, d_xc_derivs_b.ptr,
          d_block_exc.ptr, d_block_nel.ptr, d_xc_err.ptr);
    } else {
      launch_periodic_xc_point_rks(xc_blocks, d_rho_buf.ptr, d_grx_buf.ptr, d_gry_buf.ptr,
                                   d_grz_buf.ptr, d_tau_buf.ptr, d_weights.ptr + offset, count,
                                   xc_func, options.exchange_sr_omega, is_r2scan, cuda_program,
                                   d_prog_features.ptr, d_prog_vals.ptr, d_xc_derivs.ptr,
                                   d_block_exc.ptr, d_block_nel.ptr, d_xc_err.ptr);
    }

    // Pass 2: Contract V_xc(k_b) on GPU for every requested band k-point.
    const int elem_blocks = static_cast<int>((count * nbf + 127u) / 128u);
    for (std::size_t b = 0; b < nbk; ++b) {
      const auto& kf = band_kpoints[b].fractional;
      periodic_ao_grid_kpoint_kernel<<<ao_blocks, kAoBlockThreads>>>(
          dev_cell, d_shells.ptr, static_cast<std::uint32_t>(h_shells.size()), d_prims.ptr,
          d_cart_exps.ptr, d_cart_to_ao.ptr, d_trans.ptr,
          static_cast<std::uint32_t>(h_trans.size()), d_points.ptr + 3u * offset, count, nbf, kf[0],
          kf[1], kf[2], d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr);
      auto contract_band_vxc = [&](const double* d_xc_d, cuDoubleComplex* d_vxc_target) -> bool {
        periodic_xc_vxc_weight_kpoint_kernel<<<elem_blocks, 128>>>(
            d_phi.ptr, d_gx.ptr, d_gy.ptr, d_gz.ptr, d_xc_d, count, nbf, is_r2scan, d_amat.ptr,
            d_yx.ptr, d_yy.ptr, d_yz.ptr);
        if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                       d_amat.ptr, nbf_i, d_phi.ptr, nbf_i, &one_z, d_vxc_target,
                       nbf_i) != CUBLAS_STATUS_SUCCESS) {
          error = "cuBLAS band V_xc contraction failed";
          return false;
        }
        if (is_r2scan) {
          if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                         d_yx.ptr, nbf_i, d_gx.ptr, nbf_i, &one_z, d_vxc_target,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                         d_yy.ptr, nbf_i, d_gy.ptr, nbf_i, &one_z, d_vxc_target,
                         nbf_i) != CUBLAS_STATUS_SUCCESS ||
              zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_C, nbf_i, nbf_i, count_i, &one_z,
                         d_yz.ptr, nbf_i, d_gz.ptr, nbf_i, &one_z, d_vxc_target,
                         nbf_i) != CUBLAS_STATUS_SUCCESS) {
            error = "cuBLAS band meta-GGA tau V_xc contraction failed";
            return false;
          }
        }
        return true;
      };
      if (!contract_band_vxc(d_xc_derivs.ptr, d_vxc_b[b].ptr)) return false;
      if (is_uks && !contract_band_vxc(d_xc_derivs_b.ptr, d_vxc_beta_b[b].ptr)) return false;
    }
  }

  int host_xc_err = 0;
  if (!d_xc_err.download(&host_xc_err, 1u, error)) return false;
  if (host_xc_err != 0) {
    error = "periodic band CUDA XC evaluator rejected density feature";
    return false;
  }

  // 5. Assemble F(k_b), diagonalize on GPU, and compute Mulliken atom projections.
  DeviceBuffer<cuDoubleComplex> d_vxc_tmp, d_temp_nbf_nmo, d_fprime, d_cmat, d_scmat, d_k_tmp;
  if (!d_vxc_tmp.allocate(nbf * nbf, error) || !d_temp_nbf_nmo.allocate(nbf * nbf, error) ||
      !d_fprime.allocate(nbf * nbf, error) || !d_cmat.allocate(nbf * nbf, error) ||
      !d_scmat.allocate(compute_projections ? nbf * nbf : 1u, error) ||
      !d_k_tmp.allocate(has_exx ? nbf * nbf : 1u, error)) {
    return false;
  }

  const std::size_t natoms = normalized_orb.atoms.size();
  const std::size_t out_bands = is_uks ? (2u * min_nmo) : min_nmo;
  out.n_kpoints = nbk;
  out.n_bands = out_bands;
  out.n_atoms = natoms;
  out.eigenvalues.assign(nbk * out_bands, 0.0);
  if (compute_projections) {
    out.atom_projections.assign(nbk * out_bands * natoms, 0.0);
  }
  std::vector<double> eps_host(nbf);
  std::vector<cuDoubleComplex> c_host(compute_projections ? nbf * nbf : 0u);
  std::vector<cuDoubleComplex> sc_host(compute_projections ? nbf * nbf : 0u);

  auto diag_and_store_spin =
      [&](std::size_t b, std::size_t band_offset, const cuDoubleComplex* d_vxc_src,
          const std::vector<std::complex<double>>* k_host_src, double k_scale) -> bool {
    hermitian_vxc_finalize_kernel<<<mat_blocks, 128>>>(d_vxc_src, d_vxc_tmp.ptr, nbf);
    sum_three_complex_matrices_kernel<<<mat_blocks, 128>>>(
        d_hcore_b[b].ptr, d_j_b[b].ptr, d_vxc_tmp.ptr, d_fock_b[b].ptr, nbf * nbf);
    if (k_host_src != nullptr) {
      const auto k_col = hermitian_row_to_col(*k_host_src);
      if (!d_k_tmp.upload(k_col.data(), k_col.size(), error)) return false;
      axpy_complex_kernel<<<mat_blocks, 128>>>(d_fock_b[b].ptr, d_k_tmp.ptr, -k_scale, nbf * nbf);
    }
    if (!diagonalize_canonical_roothaan_kpoint_cuda(
            cublas.handle, cusolver.handle, cusolver.params, d_fock_b[b].ptr, d_x_b[b].ptr, nbf,
            nmo_b[b], d_temp_nbf_nmo.ptr, d_fprime.ptr, d_eig_vals.ptr, d_cmat.ptr,
            d_heevd_work.ptr, heevd_dbytes, h_heevd_work.data(), heevd_hbytes, d_info.ptr, error)) {
      return false;
    }
    if (!d_eig_vals.download(eps_host.data(), nmo_b[b], error)) return false;
    for (std::size_t i = 0; i < min_nmo; ++i) {
      out.eigenvalues[b * out_bands + band_offset + i] = eps_host[i];
    }
    if (compute_projections) {
      const int min_nmo_i = static_cast<int>(min_nmo);
      if (zgemm_cuda(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_N, nbf_i, min_nmo_i, nbf_i, &one_z,
                     d_s_b[b].ptr, nbf_i, d_cmat.ptr, nbf_i, &zero_z, d_scmat.ptr,
                     nbf_i) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS S(k)*C(k) failed for Mulliken band projections";
        return false;
      }
      if (!d_cmat.download(c_host.data(), nbf * min_nmo, error) ||
          !d_scmat.download(sc_host.data(), nbf * min_nmo, error)) {
        return false;
      }
      for (std::size_t i = 0; i < min_nmo; ++i) {
        for (std::size_t mu = 0; mu < nbf; ++mu) {
          const auto cval = c_host[i * nbf + mu];
          const auto scval = sc_host[i * nbf + mu];
          const double w = cval.x * scval.x + cval.y * scval.y;
          out.atom_projections[(b * out_bands + band_offset + i) * natoms + atom_of_ao[mu]] += w;
        }
      }
    }
    return true;
  };

  for (std::size_t b = 0; b < nbk; ++b) {
    const double k_scale = is_uks ? ax : (0.5 * ax);
    if (!diag_and_store_spin(b, 0u, d_vxc_b[b].ptr, has_exx ? &k_band_host[b] : nullptr, k_scale)) {
      return false;
    }
    if (is_uks && !diag_and_store_spin(b, min_nmo, d_vxc_beta_b[b].ptr,
                                       has_exx ? &k_band_beta_host[b] : nullptr, ax)) {
      return false;
    }
  }
  return true;
}

}  // namespace generativeqc::dft
