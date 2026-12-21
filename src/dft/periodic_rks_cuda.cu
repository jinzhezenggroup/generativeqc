#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "core/periodic_cell.hpp"
#include "dft/periodic_rks_cuda.hpp"
#include "dft/xc_point.hpp"
#include "integrals/periodic_gaussian.hpp"
#include "scf/reference/mean_field.hpp"
#include "scf/solver/diis.hpp"

namespace generativeqc::dft {
namespace {

constexpr std::size_t kCudaXcTilePoints = 4096u;
constexpr std::size_t kMaxDeviceAoCacheBytes = 256ull * 1024ull * 1024ull;
constexpr int kAoBlockThreads = 128;
constexpr int kXcBlockThreads = 128;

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
};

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

/** Evaluate PBE XC via shared compiler-owned point::evaluate on device and form
 * half-symmetric GGA weight matrix A[g, mu] so V_xc = Phi^T A + A^T Phi. */
__global__ void periodic_pbe_xc_point_kernel(const double* phi, const double* gx, const double* gy,
                                             const double* gz, const double* x_dphi,
                                             const double* weights, std::size_t count,
                                             std::size_t nbf, double* a_mat, double* block_exc,
                                             double* block_nelec, int* error_flag) {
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

    double rho = 0.0;
    double grx = 0.0, gry = 0.0, grz = 0.0;
    for (std::size_t mu = 0; mu < nbf; ++mu) {
      const double xm = xg[mu];
      rho += xm * pg[mu];
      grx += xm * gxg[mu];
      gry += xm * gyg[mu];
      grz += xm * gzg[mu];
    }
    grx *= 2.0;
    gry *= 2.0;
    grz *= 2.0;

    if (rho < 0.0 && rho > -1.0e-12) {
      rho = 0.0;
      grx = gry = grz = 0.0;
    }
    if (rho < 0.0 || !::isfinite(rho)) {
      atomicCAS(error_flag, 0, 1);
      for (std::size_t mu = 0; mu < nbf; ++mu) ag[mu] = 0.0;
    } else {
      local_nel = wg * rho;
      if (rho == 0.0) {
        for (std::size_t mu = 0; mu < nbf; ++mu) ag[mu] = 0.0;
      } else {
        const double rho_spin[2]{0.5 * rho, 0.5 * rho};
        const double grad_spin[2][3]{{0.5 * grx, 0.5 * gry, 0.5 * grz},
                                     {0.5 * grx, 0.5 * gry, 0.5 * grz}};
        const auto val = point::evaluate(true, rho_spin, grad_spin);
        if (!val.valid) {
          atomicCAS(error_flag, 0, 2);
          for (std::size_t mu = 0; mu < nbf; ++mu) ag[mu] = 0.0;
        } else {
          local_exc = wg * val.energy;
          const double half_vr = 0.5 * wg * val.rho[0];
          const double vgx = wg * val.gradient[0][0];
          const double vgy = wg * val.gradient[0][1];
          const double vgz = wg * val.gradient[0][2];
          for (std::size_t mu = 0; mu < nbf; ++mu) {
            ag[mu] = half_vr * pg[mu] + vgx * gxg[mu] + vgy * gyg[mu] + vgz * gzg[mu];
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

double trace_product(const std::vector<double>& a, const std::vector<double>& b) noexcept {
  double sum = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) sum += a[i] * b[i];
  return sum;
}

bool solve_canonical_roothaan_cuda(cublasHandle_t cublas, cusolverDnHandle_t cusolver,
                                   cusolverDnParams_t cusolver_params, const double* d_fock,
                                   const double* d_xmat, std::size_t nbf, std::size_t nmo,
                                   std::size_t nocc, double* d_temp_nmo_nbf, double* d_fprime,
                                   double* d_eps, double* d_cmat, double* d_density,
                                   void* d_syevd_work, std::size_t syevd_dbytes, void* h_syevd_work,
                                   std::size_t syevd_hbytes, int* d_info, std::string& error) {
  const double one = 1.0;
  const double zero = 0.0;
  const double two = 2.0;
  const int nbf_i = static_cast<int>(nbf);
  const int nmo_i = static_cast<int>(nmo);
  const int nocc_i = static_cast<int>(nocc);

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

  // D = 2 * C_occ * C_occ^T = 2 * (C_occ^T)^T * (C_occ^T)  [nbf x nbf].
  if (cublasDgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, nbf_i, nbf_i, nocc_i, &two, d_cmat, nmo_i,
                  d_cmat, nmo_i, &zero, d_density, nbf_i) != CUBLAS_STATUS_SUCCESS) {
    error = "cuBLAS density build D = 2 C_occ C_occ^T failed in periodic PBE CUDA";
    return false;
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
  if (orbital_system.multiplicity != 1u || orbital_system.electron_count <= 0 ||
      (orbital_system.electron_count % 2) != 0) {
    error = "periodic PBE RKS requires an even-electron closed-shell singlet cell";
    return false;
  }
  if (!orbital_system.ecp_terms.empty()) {
    error = "periodic PBE RKS does not yet admit effective core potentials";
    return false;
  }
  for (const auto& atom : orbital_system.atoms) {
    if (atom.ecp_core != 0) {
      error = "periodic PBE RKS does not yet admit effective core potentials";
      return false;
    }
  }

  const cudaError_t dev_st = cudaSetDevice(device_id);
  if (dev_st != cudaSuccess) {
    error = std::string("cudaSetDevice failed in periodic PBE CUDA: ") + cudaGetErrorString(dev_st);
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

  std::vector<double> x_mat;
  std::size_t nmo = 0;
  if (!detail::build_periodic_canonical_orthogonalizer(
          one_e.overlap, nbf, options.overlap_lindep_threshold, x_mat, nmo, error)) {
    return false;
  }
  if (nocc > nmo) {
    error = "periodic basis has fewer linearly independent orbitals than occupied pairs";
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
    h_trans.push_back({tr.vector[0], tr.vector[1], tr.vector[2], tr.norm_squared});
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
  const std::size_t npts = grid.size();
  const std::size_t xc_tile_cap = std::min(npts, kCudaXcTilePoints);
  const int max_xc_blocks =
      static_cast<int>((xc_tile_cap + kXcBlockThreads - 1u) / kXcBlockThreads);
  DeviceBuffer<double> d_density, d_fock, d_jmat, d_vxc, d_vxc_tmp;
  DeviceBuffer<double> d_dpacked, d_q, d_jpacked;
  DeviceBuffer<double> d_xdphi, d_amat, d_block_exc, d_block_nel;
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
      !d_temp_nmo_nbf.allocate(nmo * nbf, error) || !d_fprime.allocate(nmo * nmo, error) ||
      !d_eps.allocate(nmo, error) || !d_cmat.allocate(nmo * nbf, error) ||
      !d_info.allocate(1u, error) || !d_xc_err.allocate(1u, error)) {
    return false;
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

  std::vector<double> h_block_exc(static_cast<std::size_t>(max_xc_blocks), 0.0);
  std::vector<double> h_block_nel(static_cast<std::size_t>(max_xc_blocks), 0.0);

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
        cudaMemset(d_xc_err.ptr, 0, sizeof(int)) != cudaSuccess) {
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
        error = "cuBLAS D*Phi failed in periodic PBE CUDA";
        return false;
      }

      const int xc_blocks = static_cast<int>((count + kXcBlockThreads - 1u) / kXcBlockThreads);
      periodic_pbe_xc_point_kernel<<<xc_blocks, kXcBlockThreads>>>(
          tile_phi, tile_gx, tile_gy, tile_gz, d_xdphi.ptr, d_weights.ptr + offset, count, nbf,
          d_amat.ptr, d_block_exc.ptr, d_block_nel.ptr, d_xc_err.ptr);

      // Accumulate d_vxc_tmp += Phi_col * A_col^T  ([nbf x nbf]).
      const double beta_acc = (offset == 0u) ? 0.0 : 1.0;
      if (cublasDgemm(cublas.handle, CUBLAS_OP_N, CUBLAS_OP_T, nbf_i, nbf_i, count_i, &one,
                      tile_phi, nbf_i, d_amat.ptr, nbf_i, &beta_acc, d_vxc_tmp.ptr,
                      nbf_i) != CUBLAS_STATUS_SUCCESS) {
        error = "cuBLAS Phi^T*A failed in periodic PBE CUDA";
        return false;
      }

      if (!d_block_exc.download(h_block_exc.data(), static_cast<std::size_t>(xc_blocks), error) ||
          !d_block_nel.download(h_block_nel.data(), static_cast<std::size_t>(xc_blocks), error)) {
        return false;
      }
      for (int b = 0; b < xc_blocks; ++b) {
        exc_out += h_block_exc[static_cast<std::size_t>(b)];
        quad_e_out += h_block_nel[static_cast<std::size_t>(b)];
      }
    }

    int host_xc_err = 0;
    if (!d_xc_err.download(&host_xc_err, 1u, error)) return false;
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
    const cudaError_t sync_st = cudaGetLastError();
    if (sync_st != cudaSuccess) {
      error = std::string("CUDA kernel error during periodic PBE Fock build: ") +
              cudaGetErrorString(sync_st);
      return false;
    }
    return true;
  };

  // 3. Initial H_core diagonalization on GPU.
  if (!solve_canonical_roothaan_cuda(
          cublas.handle, cusolver.handle, cusolver.params, d_hcore.ptr, d_xmat.ptr, nbf, nmo, nocc,
          d_temp_nmo_nbf.ptr, d_fprime.ptr, d_eps.ptr, d_cmat.ptr, d_density.ptr, d_syevd_work.ptr,
          syevd_dbytes, h_syevd_work.data(), syevd_hbytes, d_info.ptr, error)) {
    return false;
  }

  std::vector<double> density(nbf * nbf, 0.0);
  std::vector<double> next_density(nbf * nbf, 0.0);
  std::vector<double> fock(nbf * nbf, 0.0);
  std::vector<double> j_mat(nbf * nbf, 0.0);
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
  double quad_e = 0.0;
  double total_e = 0.0;

  for (iter = 1u; iter <= options.max_iterations; ++iter) {
    if (!eval_j_and_xc(exc, quad_e)) return false;
    if (!d_jmat.download(j_mat.data(), j_mat.size(), error) ||
        !d_fock.download(fock.data(), fock.size(), error)) {
      return false;
    }

    const double e_kin = trace_product(density, one_e.kinetic);
    const double e_nuc = trace_product(density, one_e.nuclear);
    const double e_j = 0.5 * trace_product(density, j_mat);
    total_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc;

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
    if (!solve_canonical_roothaan_cuda(
            cublas.handle, cusolver.handle, cusolver.params, d_fock.ptr, d_xmat.ptr, nbf, nmo, nocc,
            d_temp_nmo_nbf.ptr, d_fprime.ptr, d_eps.ptr, d_cmat.ptr, d_density.ptr,
            d_syevd_work.ptr, syevd_dbytes, h_syevd_work.data(), syevd_hbytes, d_info.ptr, error)) {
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
  std::vector<double> eps(nmo, 0.0);
  if (!d_eps.download(eps.data(), eps.size(), error)) return false;

  const double e_kin = trace_product(density, one_e.kinetic);
  const double e_nuc = trace_product(density, one_e.nuclear);
  const double e_j = 0.5 * trace_product(density, j_mat);
  total_e = one_e.ion_ewald_energy + e_kin + e_nuc + e_j + exc;
  const auto final_res = scf::reference::commutator_residual(fock, density, one_e.overlap, nbf);
  last_rrms = scf::reference::residual_rms(final_res);

  result.converged = converged;
  result.iterations = std::min(iter, options.max_iterations);
  result.total_energy = total_e;
  result.ion_ewald_energy = one_e.ion_ewald_energy;
  result.kinetic_energy = e_kin;
  result.nuclear_energy = e_nuc;
  result.hartree_energy = e_j;
  result.xc_energy = exc;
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
  result.density = std::move(density);
  result.fock = std::move(fock);
  result.orbital_energies = std::move(eps);
  return true;
}

}  // namespace generativeqc::dft
