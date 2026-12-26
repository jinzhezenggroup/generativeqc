#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

#include "integrals/external_electrostatics.hpp"
#include "molecule/basis.hpp"
#include "runtime/resource_cuda.cuh"
#include "scf/cuda/coulomb_auxiliary.cuh"
#include "scf/cuda/gaussian_geometry.cuh"
#include "scf/cuda/hermite_recurrence.cuh"

namespace generativeqc::integrals {
namespace {

namespace ce = scf::cuda_execution;

constexpr unsigned kBlockThreads = 128;

struct DeviceCartesianAo {
  std::uint32_t atom_index;
  std::uint32_t prim_offset;
  std::uint32_t prim_count;
  unsigned ax, ay, az;
  double norm;
};

struct DevicePrimitive {
  double exponent;
  double coefficient;
};

struct DevicePointCharge {
  double x, y, z, q;
};

struct DeviceActivePair {
  std::uint32_t i;
  std::uint32_t j;
  double sym_weight;
};

struct PackedAoGeometry {
  std::vector<DeviceCartesianAo> aos;
  std::vector<DevicePrimitive> primitives;
  std::vector<double> atom_xyz;
  unsigned max_angular{};
};

PackedAoGeometry pack_ao_geometry(const core::System& system) {
  PackedAoGeometry packed;
  packed.atom_xyz.reserve(3 * system.atoms.size());
  for (const auto& atom : system.atoms) {
    packed.atom_xyz.push_back(atom.position[0]);
    packed.atom_xyz.push_back(atom.position[1]);
    packed.atom_xyz.push_back(atom.position[2]);
  }
  packed.aos.reserve(molecule::cartesian_ao_count(system));
  for (const auto& shell : system.shells) {
    packed.max_angular = std::max(packed.max_angular, shell.angular_momentum);
    const std::uint32_t prim_offset = static_cast<std::uint32_t>(packed.primitives.size());
    const std::uint32_t prim_count = static_cast<std::uint32_t>(shell.primitives.size());
    for (const auto& prim : shell.primitives) {
      packed.primitives.push_back({prim.exponent, prim.coefficient});
    }
    const auto comps = molecule::cartesian_components(shell.angular_momentum);
    for (const auto& comp : comps) {
      packed.aos.push_back({shell.atom_index, prim_offset, prim_count, comp[0], comp[1], comp[2],
                            molecule::cartesian_component_normalization(comp)});
    }
  }
  return packed;
}

template <unsigned MaxL>
__device__ double eval_coulomb_value(const ce::HermiteCoefficients<double>& hx,
                                     const ce::HermiteCoefficients<double>& hy,
                                     const ce::HermiteCoefficients<double>& hz, unsigned ax,
                                     unsigned ay, unsigned az, unsigned bx, unsigned by,
                                     unsigned bz, double p, const ce::Vec3<double>& prod,
                                     const ce::Vec3<double>& center) {
  ce::CoulombAuxiliary<double, MaxL> aux;
  ce::fill_coulomb<MaxL>(p, prod, center, aux);
  double val = 0.0;
  for (unsigned t = 0; t <= ax + bx; ++t) {
    const double ex = hx.at(ax, bx, t);
    for (unsigned u = 0; u <= ay + by; ++u) {
      const double ex_ey = ex * hy.at(ay, by, u);
      for (unsigned v = 0; v <= az + bz; ++v) {
        val += ex_ey * hz.at(az, bz, v) * aux.at(0, t, u, v);
      }
    }
  }
  return (2.0 * ce::kPi / p) * val;
}

/** One CUDA block per Cartesian AO pair (bucketed by total_l = MaxL) so
 * CoulombAuxiliary<double, MaxL> never over-allocates local memory for low-l
 * pairs, Hermite coefficients are computed once in shared memory per primitive
 * pair, and all kBlockThreads threads parallelize across the MM point charges. */
template <unsigned MaxL>
__global__ void vext_bucket_kernel(std::size_t nbf, std::size_t npairs,
                                   const DeviceActivePair* pairs, const DeviceCartesianAo* aos,
                                   const DevicePrimitive* prims, const double* atom_xyz,
                                   std::size_t n_mm, const DevicePointCharge* pcs, double* v_ext) {
  const std::size_t pair_idx = static_cast<std::size_t>(blockIdx.x);
  if (pair_idx >= npairs) return;

  const DeviceActivePair pair = pairs[pair_idx];
  const DeviceCartesianAo a = aos[pair.i];
  const DeviceCartesianAo b = aos[pair.j];
  const ce::Vec3<double> ca{atom_xyz[3 * a.atom_index + 0], atom_xyz[3 * a.atom_index + 1],
                            atom_xyz[3 * a.atom_index + 2]};
  const ce::Vec3<double> cb{atom_xyz[3 * b.atom_index + 0], atom_xyz[3 * b.atom_index + 1],
                            atom_xyz[3 * b.atom_index + 2]};
  const double angular_norm = a.norm * b.norm;

  __shared__ ce::HermiteCoefficients<double> shx;
  __shared__ ce::HermiteCoefficients<double> shy;
  __shared__ ce::HermiteCoefficients<double> shz;
  __shared__ double s_red[kBlockThreads];

  double thread_sum = 0.0;
  const double dx_ab = ca.x - cb.x;
  const double dy_ab = ca.y - cb.y;
  const double dz_ab = ca.z - cb.z;
  const double r2_ab = dx_ab * dx_ab + dy_ab * dy_ab + dz_ab * dz_ab;
  for (std::uint32_t pa_i = 0; pa_i < a.prim_count; ++pa_i) {
    const DevicePrimitive pa = prims[a.prim_offset + pa_i];
    for (std::uint32_t pb_i = 0; pb_i < b.prim_count; ++pb_i) {
      const DevicePrimitive pb = prims[b.prim_offset + pb_i];
      const double p = pa.exponent + pb.exponent;
      // Exact Gaussian product overlap bound: exp(-mu * R_AB^2) < 3e-20 when mu*R^2 > 45.
      const double mu_r2 = (pa.exponent * pb.exponent / p) * r2_ab;
      if (mu_r2 > 45.0) continue;
      const ce::Vec3<double> prod = ce::product_center(pa.exponent, ca, pb.exponent, cb);
      if (threadIdx.x == 0) {
        ce::fill_hermite(a.ax, b.ax, prod.x, ca.x, cb.x, pa.exponent, pb.exponent, shx);
        ce::fill_hermite(a.ay, b.ay, prod.y, ca.y, cb.y, pa.exponent, pb.exponent, shy);
        ce::fill_hermite(a.az, b.az, prod.z, ca.z, cb.z, pa.exponent, pb.exponent, shz);
      }
      __syncthreads();

      const double prim_scale = angular_norm * pa.coefficient * pb.coefficient;
      double prim_acc = 0.0;
      for (std::size_t m = threadIdx.x; m < n_mm; m += kBlockThreads) {
        const DevicePointCharge pc = pcs[m];
        if (pc.q == 0.0) continue;
        const ce::Vec3<double> center{pc.x, pc.y, pc.z};
        prim_acc -= pc.q * eval_coulomb_value<MaxL>(shx, shy, shz, a.ax, a.ay, a.az, b.ax, b.ay,
                                                    b.az, p, prod, center);
      }
      thread_sum += prim_scale * prim_acc;
      __syncthreads();
    }
  }

  s_red[threadIdx.x] = thread_sum;
  __syncthreads();
  for (unsigned stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) s_red[threadIdx.x] += s_red[threadIdx.x + stride];
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    v_ext[static_cast<std::size_t>(pair.i) * nbf + pair.j] = s_red[0];
    v_ext[static_cast<std::size_t>(pair.j) * nbf + pair.i] = s_red[0];
  }
}

template <unsigned MaxLPlus1>
__device__ void eval_coulomb_grad_bc(const ce::HermiteCoefficients<double>& hx,
                                     const ce::HermiteCoefficients<double>& hy,
                                     const ce::HermiteCoefficients<double>& hz, unsigned ax,
                                     unsigned ay, unsigned az, unsigned bx, unsigned by,
                                     unsigned bz, double beta, double p,
                                     const ce::Vec3<double>& prod, const ce::Vec3<double>& center,
                                     double dB[3], double dC[3]) {
  ce::CoulombAuxiliary<double, MaxLPlus1> aux;
  ce::fill_coulomb<MaxLPlus1>(p, prod, center, aux);

  // dI/dC = -(2*pi/p) * sum E_t E_u E_v R_{0, t+1, u, v} (and u+1, v+1).
  double cx = 0.0, cy = 0.0, cz = 0.0;
  for (unsigned t = 0; t <= ax + bx; ++t) {
    const double ex = hx.at(ax, bx, t);
    for (unsigned u = 0; u <= ay + by; ++u) {
      const double ex_ey = ex * hy.at(ay, by, u);
      for (unsigned v = 0; v <= az + bz; ++v) {
        const double w = ex_ey * hz.at(az, bz, v);
        cx += w * aux.at(0, t + 1, u, v);
        cy += w * aux.at(0, t, u + 1, v);
        cz += w * aux.at(0, t, u, v + 1);
      }
    }
  }

  // dI/dB_x = (2*pi/p) * sum_{t=0}^{ax+bx+1} (2*beta*E^{ax,bx+1}_t - bx*E^{ax,bx-1}_t) * E_y * E_z
  // * R_{0,t,u,v}
  double gx = 0.0;
  for (unsigned t = 0; t <= ax + bx + 1; ++t) {
    double dex = 2.0 * beta * hx.at(ax, bx + 1, t);
    if (bx > 0 && t <= ax + bx - 1) dex -= static_cast<double>(bx) * hx.at(ax, bx - 1, t);
    for (unsigned u = 0; u <= ay + by; ++u) {
      const double dex_ey = dex * hy.at(ay, by, u);
      for (unsigned v = 0; v <= az + bz; ++v) {
        gx += dex_ey * hz.at(az, bz, v) * aux.at(0, t, u, v);
      }
    }
  }
  double gy = 0.0;
  for (unsigned t = 0; t <= ax + bx; ++t) {
    const double ex = hx.at(ax, bx, t);
    for (unsigned u = 0; u <= ay + by + 1; ++u) {
      double dey = 2.0 * beta * hy.at(ay, by + 1, u);
      if (by > 0 && u <= ay + by - 1) dey -= static_cast<double>(by) * hy.at(ay, by - 1, u);
      const double ex_dey = ex * dey;
      for (unsigned v = 0; v <= az + bz; ++v) {
        gy += ex_dey * hz.at(az, bz, v) * aux.at(0, t, u, v);
      }
    }
  }
  double gz = 0.0;
  for (unsigned t = 0; t <= ax + bx; ++t) {
    const double ex = hx.at(ax, bx, t);
    for (unsigned u = 0; u <= ay + by; ++u) {
      const double ex_ey = ex * hy.at(ay, by, u);
      for (unsigned v = 0; v <= az + bz + 1; ++v) {
        double dez = 2.0 * beta * hz.at(az, bz + 1, v);
        if (bz > 0 && v <= az + bz - 1) dez -= static_cast<double>(bz) * hz.at(az, bz - 1, v);
        gz += ex_ey * dez * aux.at(0, t, u, v);
      }
    }
  }

  const double pref = 2.0 * ce::kPi / p;
  dB[0] = pref * gx;
  dB[1] = pref * gy;
  dB[2] = pref * gz;
  dC[0] = -pref * cx;
  dC[1] = -pref * cy;
  dC[2] = -pref * cz;
}

template <unsigned MaxLPlus1>
__global__ void ext_grad_bucket_kernel(std::size_t npairs, const DeviceActivePair* pairs,
                                       const DeviceCartesianAo* aos, const DevicePrimitive* prims,
                                       const double* atom_xyz, std::size_t n_mm,
                                       const DevicePointCharge* pcs, double* qm_grad,
                                       double* mm_grad) {
  const std::size_t pair_idx = static_cast<std::size_t>(blockIdx.x);
  if (pair_idx >= npairs) return;

  const DeviceActivePair pair = pairs[pair_idx];
  const DeviceCartesianAo a = aos[pair.i];
  const DeviceCartesianAo b = aos[pair.j];
  const ce::Vec3<double> ca{atom_xyz[3 * a.atom_index + 0], atom_xyz[3 * a.atom_index + 1],
                            atom_xyz[3 * a.atom_index + 2]};
  const ce::Vec3<double> cb{atom_xyz[3 * b.atom_index + 0], atom_xyz[3 * b.atom_index + 1],
                            atom_xyz[3 * b.atom_index + 2]};
  const double pair_pref = pair.sym_weight * a.norm * b.norm;

  __shared__ ce::HermiteCoefficients<double> shx;
  __shared__ ce::HermiteCoefficients<double> shy;
  __shared__ ce::HermiteCoefficients<double> shz;
  __shared__ double s_red[6][kBlockThreads];

  double acc_a[3] = {0.0, 0.0, 0.0};
  double acc_b[3] = {0.0, 0.0, 0.0};
  const double dx_ab = ca.x - cb.x;
  const double dy_ab = ca.y - cb.y;
  const double dz_ab = ca.z - cb.z;
  const double r2_ab = dx_ab * dx_ab + dy_ab * dy_ab + dz_ab * dz_ab;

  for (std::uint32_t pa_i = 0; pa_i < a.prim_count; ++pa_i) {
    const DevicePrimitive pa = prims[a.prim_offset + pa_i];
    for (std::uint32_t pb_i = 0; pb_i < b.prim_count; ++pb_i) {
      const DevicePrimitive pb = prims[b.prim_offset + pb_i];
      const double p = pa.exponent + pb.exponent;
      const double mu_r2 = (pa.exponent * pb.exponent / p) * r2_ab;
      if (mu_r2 > 45.0) continue;
      const ce::Vec3<double> prod = ce::product_center(pa.exponent, ca, pb.exponent, cb);
      if (threadIdx.x == 0) {
        // Fill Hermite up to b + 1 (fits kHermiteJDimension = 6 for all l <= 3).
        ce::fill_hermite(a.ax, b.ax + 1, prod.x, ca.x, cb.x, pa.exponent, pb.exponent, shx);
        ce::fill_hermite(a.ay, b.ay + 1, prod.y, ca.y, cb.y, pa.exponent, pb.exponent, shy);
        ce::fill_hermite(a.az, b.az + 1, prod.z, ca.z, cb.z, pa.exponent, pb.exponent, shz);
      }
      __syncthreads();

      const double coeff = pair_pref * pa.coefficient * pb.coefficient;

      for (std::size_t m = threadIdx.x; m < n_mm; m += kBlockThreads) {
        const DevicePointCharge pc = pcs[m];
        if (pc.q == 0.0) continue;
        const ce::Vec3<double> center{pc.x, pc.y, pc.z};
        double dB[3], dC[3];
        eval_coulomb_grad_bc<MaxLPlus1>(shx, shy, shz, a.ax, a.ay, a.az, b.ax, b.ay, b.az,
                                        pb.exponent, p, prod, center, dB, dC);
        const double scale = -pc.q * coeff;
        for (int axis = 0; axis < 3; ++axis) {
          const double gb = scale * dB[axis];
          const double gc = scale * dC[axis];
          const double ga = -(gb + gc);
          acc_a[axis] += ga;
          acc_b[axis] += gb;
          atomicAdd(&mm_grad[3 * m + axis], gc);
        }
      }
      __syncthreads();
    }
  }

  for (int axis = 0; axis < 3; ++axis) {
    s_red[axis][threadIdx.x] = acc_a[axis];
    s_red[3 + axis][threadIdx.x] = acc_b[axis];
  }
  __syncthreads();
  for (unsigned stride = kBlockThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      for (int c = 0; c < 6; ++c) s_red[c][threadIdx.x] += s_red[c][threadIdx.x + stride];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    for (int axis = 0; axis < 3; ++axis) {
      atomicAdd(&qm_grad[3 * a.atom_index + axis], s_red[axis][0]);
      atomicAdd(&qm_grad[3 * b.atom_index + axis], s_red[3 + axis][0]);
    }
  }
}

void bucket_pairs_by_total_l(const std::vector<DeviceCartesianAo>& aos,
                             const std::vector<DeviceActivePair>& input,
                             std::vector<DeviceActivePair>& ordered,
                             std::array<std::size_t, 8>& offsets) {
  std::array<std::size_t, 7> counts{};
  for (const auto& pair : input) {
    const auto& a = aos[pair.i];
    const auto& b = aos[pair.j];
    const unsigned l = a.ax + a.ay + a.az + b.ax + b.ay + b.az;
    ++counts[std::min(l, 6u)];
  }
  offsets[0] = 0;
  for (unsigned l = 0; l < 7; ++l) offsets[l + 1] = offsets[l] + counts[l];
  ordered.resize(input.size());
  auto cursor = offsets;
  for (const auto& pair : input) {
    const auto& a = aos[pair.i];
    const auto& b = aos[pair.j];
    const unsigned l = std::min(a.ax + a.ay + a.az + b.ax + b.ay + b.az, 6u);
    ordered[cursor[l]++] = pair;
  }
}

template <unsigned L>
void launch_vext_bucket(std::size_t nbf, std::size_t count, const DeviceActivePair* pairs,
                        const DeviceCartesianAo* aos, const DevicePrimitive* prims,
                        const double* atom_xyz, std::size_t n_mm, const DevicePointCharge* pcs,
                        double* v_ext) {
  if (count == 0) return;
  vext_bucket_kernel<L><<<static_cast<unsigned>(count), kBlockThreads>>>(
      nbf, count, pairs, aos, prims, atom_xyz, n_mm, pcs, v_ext);
}

template <unsigned L>
void launch_grad_bucket(std::size_t count, const DeviceActivePair* pairs,
                        const DeviceCartesianAo* aos, const DevicePrimitive* prims,
                        const double* atom_xyz, std::size_t n_mm, const DevicePointCharge* pcs,
                        double* qm_grad, double* mm_grad) {
  if (count == 0) return;
  ext_grad_bucket_kernel<L + 1><<<static_cast<unsigned>(count), kBlockThreads>>>(
      count, pairs, aos, prims, atom_xyz, n_mm, pcs, qm_grad, mm_grad);
}

template <class Fn>
struct ScopeExit {
  Fn fn;
  ~ScopeExit() noexcept { fn(); }
};

template <class Fn>
ScopeExit<Fn> make_scope_exit(Fn fn) {
  return ScopeExit<Fn>{std::move(fn)};
}

template <class T>
cudaError_t alloc_tracked(T*& ptr, std::size_t count) {
  void* raw = nullptr;
  const cudaError_t status = runtime::resource_cuda_malloc(&raw, count * sizeof(T));
  if (status == cudaSuccess) ptr = static_cast<T*>(raw);
  return status;
}

template <class T>
void free_tracked(T*& ptr) noexcept {
  if (ptr != nullptr) {
    static_cast<void>(runtime::resource_cuda_free(ptr));
    ptr = nullptr;
  }
}

}  // namespace

bool add_external_point_charge_one_electron_cartesian_cuda(int device_id,
                                                           const core::System& system,
                                                           std::vector<double>& hcore_cartesian,
                                                           double& nuclear_repulsion,
                                                           std::string& detail) {
  const auto& pcs = system.external_electrostatics.point_charges;
  if (pcs.empty()) return true;
  if (!validate_external_electrostatics(system, &detail)) return false;

  const auto packed = pack_ao_geometry(system);
  if (packed.max_angular > static_cast<unsigned>(ce::kMaximumAngularMomentum)) {
    add_external_point_charge_one_electron_cartesian(system, hcore_cartesian, nuclear_repulsion);
    return true;
  }

  const std::size_t n = packed.aos.size();
  if (hcore_cartesian.size() != n * n) {
    detail = "Cartesian Hcore size mismatch in CUDA external electrostatics";
    return false;
  }
  // Defer mutating caller-owned nuclear_repulsion until the CUDA path succeeds
  // so a CUDA failure followed by CPU fallback never double-counts it.
  const double nuclear_delta = external_point_charge_nuclear_energy(system);

  // Precompute minimum exponent per AO for O(1) host-side Gaussian overlap screening.
  std::vector<double> min_exp(n, 1.0e30);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& ao = packed.aos[i];
    for (std::uint32_t k = 0; k < ao.prim_count; ++k) {
      min_exp[i] = std::min(min_exp[i], packed.primitives[ao.prim_offset + k].exponent);
    }
  }
  std::vector<DeviceActivePair> raw_pairs;
  raw_pairs.reserve(n * (n + 1) / 2);
  for (std::size_t i = 0; i < n; ++i) {
    const auto ai = packed.aos[i].atom_index;
    const double ax = packed.atom_xyz[3 * ai + 0];
    const double ay = packed.atom_xyz[3 * ai + 1];
    const double az = packed.atom_xyz[3 * ai + 2];
    const double ei = min_exp[i];
    for (std::size_t j = 0; j <= i; ++j) {
      const auto aj = packed.aos[j].atom_index;
      if (ai != aj) {
        const double dx = ax - packed.atom_xyz[3 * aj + 0];
        const double dy = ay - packed.atom_xyz[3 * aj + 1];
        const double dz = az - packed.atom_xyz[3 * aj + 2];
        const double ej = min_exp[j];
        const double mu_min_r2 = (ei * ej / (ei + ej)) * (dx * dx + dy * dy + dz * dz);
        if (mu_min_r2 > 45.0) continue;
      }
      raw_pairs.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), 1.0});
    }
  }
  if (raw_pairs.empty()) {
    nuclear_repulsion += nuclear_delta;
    return true;
  }
  std::vector<DeviceActivePair> ordered_pairs;
  std::array<std::size_t, 8> offsets{};
  bucket_pairs_by_total_l(packed.aos, raw_pairs, ordered_pairs, offsets);

  std::vector<DevicePointCharge> host_pcs;
  host_pcs.reserve(pcs.size());
  for (const auto& pc : pcs) {
    host_pcs.push_back({pc.position[0], pc.position[1], pc.position[2], pc.charge});
  }

  int previous_device = -1;
  const bool restore_device =
      cudaGetDevice(&previous_device) == cudaSuccess && previous_device != device_id;
  if (cudaSetDevice(device_id) != cudaSuccess) {
    detail = "cudaSetDevice failed in external electrostatics";
    return false;
  }

  DeviceActivePair* d_pairs = nullptr;
  DeviceCartesianAo* d_aos = nullptr;
  DevicePrimitive* d_prims = nullptr;
  double* d_atom_xyz = nullptr;
  DevicePointCharge* d_pcs = nullptr;
  double* d_vext = nullptr;
  const auto cleanup_guard = make_scope_exit([&]() noexcept {
    free_tracked(d_pairs);
    free_tracked(d_aos);
    free_tracked(d_prims);
    free_tracked(d_atom_xyz);
    free_tracked(d_pcs);
    free_tracked(d_vext);
    if (restore_device) static_cast<void>(cudaSetDevice(previous_device));
  });

  cudaError_t err = alloc_tracked(d_pairs, ordered_pairs.size());
  if (err == cudaSuccess) err = alloc_tracked(d_aos, packed.aos.size());
  if (err == cudaSuccess) err = alloc_tracked(d_prims, packed.primitives.size());
  if (err == cudaSuccess) err = alloc_tracked(d_atom_xyz, packed.atom_xyz.size());
  if (err == cudaSuccess) err = alloc_tracked(d_pcs, host_pcs.size());
  if (err == cudaSuccess) err = alloc_tracked(d_vext, n * n);
  // Zero d_vext so AO pairs omitted by host overlap screening contribute exact zero.
  if (err == cudaSuccess) err = cudaMemset(d_vext, 0, n * n * sizeof(double));
  if (err == cudaSuccess)
    err = cudaMemcpy(d_pairs, ordered_pairs.data(), ordered_pairs.size() * sizeof(DeviceActivePair),
                     cudaMemcpyHostToDevice);
  if (err == cudaSuccess)
    err = cudaMemcpy(d_aos, packed.aos.data(), packed.aos.size() * sizeof(DeviceCartesianAo),
                     cudaMemcpyHostToDevice);
  if (err == cudaSuccess)
    err = cudaMemcpy(d_prims, packed.primitives.data(),
                     packed.primitives.size() * sizeof(DevicePrimitive), cudaMemcpyHostToDevice);
  if (err == cudaSuccess)
    err = cudaMemcpy(d_atom_xyz, packed.atom_xyz.data(), packed.atom_xyz.size() * sizeof(double),
                     cudaMemcpyHostToDevice);
  if (err == cudaSuccess)
    err = cudaMemcpy(d_pcs, host_pcs.data(), host_pcs.size() * sizeof(DevicePointCharge),
                     cudaMemcpyHostToDevice);
  if (err != cudaSuccess) {
    detail =
        std::string("CUDA allocation/upload failed in external V_ext: ") + cudaGetErrorString(err);
    return false;
  }

  launch_vext_bucket<0>(n, offsets[1] - offsets[0], d_pairs + offsets[0], d_aos, d_prims,
                        d_atom_xyz, host_pcs.size(), d_pcs, d_vext);
  launch_vext_bucket<1>(n, offsets[2] - offsets[1], d_pairs + offsets[1], d_aos, d_prims,
                        d_atom_xyz, host_pcs.size(), d_pcs, d_vext);
  launch_vext_bucket<2>(n, offsets[3] - offsets[2], d_pairs + offsets[2], d_aos, d_prims,
                        d_atom_xyz, host_pcs.size(), d_pcs, d_vext);
  launch_vext_bucket<3>(n, offsets[4] - offsets[3], d_pairs + offsets[3], d_aos, d_prims,
                        d_atom_xyz, host_pcs.size(), d_pcs, d_vext);
  launch_vext_bucket<4>(n, offsets[5] - offsets[4], d_pairs + offsets[4], d_aos, d_prims,
                        d_atom_xyz, host_pcs.size(), d_pcs, d_vext);
  launch_vext_bucket<5>(n, offsets[6] - offsets[5], d_pairs + offsets[5], d_aos, d_prims,
                        d_atom_xyz, host_pcs.size(), d_pcs, d_vext);
  launch_vext_bucket<6>(n, offsets[7] - offsets[6], d_pairs + offsets[6], d_aos, d_prims,
                        d_atom_xyz, host_pcs.size(), d_pcs, d_vext);

  err = cudaGetLastError();
  if (err == cudaSuccess) err = cudaDeviceSynchronize();
  std::vector<double> host_vext(n * n, 0.0);
  if (err == cudaSuccess)
    err = cudaMemcpy(host_vext.data(), d_vext, n * n * sizeof(double), cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) {
    detail = std::string("CUDA kernel failed in external V_ext: ") + cudaGetErrorString(err);
    return false;
  }
  for (std::size_t k = 0; k < n * n; ++k) hcore_cartesian[k] += host_vext[k];
  nuclear_repulsion += nuclear_delta;
  return true;
}

bool evaluate_external_point_charge_gradients_cuda(int device_id, const core::System& system,
                                                   std::span<const double> total_density,
                                                   std::vector<double>& qm_gradient_add,
                                                   std::vector<double>& mm_gradient_out,
                                                   std::string& detail) {
  const auto& pcs = system.external_electrostatics.point_charges;
  const std::size_t natoms = system.atoms.size();
  const std::size_t n_mm = pcs.size();
  if (qm_gradient_add.size() != 3 * natoms) {
    detail = "QM gradient buffer size mismatch in CUDA external electrostatics";
    return false;
  }
  mm_gradient_out.assign(3 * n_mm, 0.0);
  if (n_mm == 0) return true;
  if (!validate_external_electrostatics(system, &detail)) return false;

  const auto packed = pack_ao_geometry(system);
  if (packed.max_angular > static_cast<unsigned>(ce::kMaximumAngularMomentum)) {
    evaluate_external_point_charge_gradients_cpu(system, total_density, qm_gradient_add,
                                                 mm_gradient_out);
    return true;
  }

  // 1. Nuclear-to-MM point-charge repulsion gradient (+dE/dR).
  // Accumulate into local staging buffers first so a CUDA error does not leave
  // caller-owned gradients partially mutated before CPU fallback.
  std::vector<double> nuclear_qm_grad(3 * natoms, 0.0);
  std::vector<double> nuclear_mm_grad(3 * n_mm, 0.0);
  for (std::size_t atom_idx = 0; atom_idx < natoms; ++atom_idx) {
    const auto& atom = system.atoms[atom_idx];
    const double zi = static_cast<double>(atom.ionic_charge());
    if (zi == 0.0) continue;
    for (std::size_t m = 0; m < n_mm; ++m) {
      const double qm = pcs[m].charge;
      if (qm == 0.0) continue;
      const double dx = atom.position[0] - pcs[m].position[0];
      const double dy = atom.position[1] - pcs[m].position[1];
      const double dz = atom.position[2] - pcs[m].position[2];
      const double r2 = dx * dx + dy * dy + dz * dz;
      const double r3 = r2 * std::sqrt(r2);
      const double factor = -zi * qm / r3;
      nuclear_qm_grad[3 * atom_idx + 0] += factor * dx;
      nuclear_qm_grad[3 * atom_idx + 1] += factor * dy;
      nuclear_qm_grad[3 * atom_idx + 2] += factor * dz;
      nuclear_mm_grad[3 * m + 0] -= factor * dx;
      nuclear_mm_grad[3 * m + 1] -= factor * dy;
      nuclear_mm_grad[3 * m + 2] -= factor * dz;
    }
  }

  // 2. Electronic-to-MM point-charge gradient (+d/dR Tr(D V_ext)) on CUDA.
  const std::size_t n = packed.aos.size();
  const auto d_cart = pullback_public_density_to_cartesian(system, total_density);
  std::vector<double> min_exp(n, 1.0e30);
  for (std::size_t i = 0; i < n; ++i) {
    const auto& ao = packed.aos[i];
    for (std::uint32_t k = 0; k < ao.prim_count; ++k) {
      min_exp[i] = std::min(min_exp[i], packed.primitives[ao.prim_offset + k].exponent);
    }
  }
  std::vector<DeviceActivePair> raw_pairs;
  raw_pairs.reserve(n * (n + 1) / 2);
  for (std::size_t i = 0; i < n; ++i) {
    const auto ai = packed.aos[i].atom_index;
    const double ax = packed.atom_xyz[3 * ai + 0];
    const double ay = packed.atom_xyz[3 * ai + 1];
    const double az = packed.atom_xyz[3 * ai + 2];
    const double ei = min_exp[i];
    for (std::size_t j = 0; j <= i; ++j) {
      const double dij = 0.5 * (d_cart[i * n + j] + d_cart[j * n + i]);
      const double w = (i == j) ? dij : (2.0 * dij);
      if (w == 0.0) continue;
      const auto aj = packed.aos[j].atom_index;
      if (ai != aj) {
        const double dx = ax - packed.atom_xyz[3 * aj + 0];
        const double dy = ay - packed.atom_xyz[3 * aj + 1];
        const double dz = az - packed.atom_xyz[3 * aj + 2];
        const double ej = min_exp[j];
        const double mu_min_r2 = (ei * ej / (ei + ej)) * (dx * dx + dy * dy + dz * dz);
        if (mu_min_r2 > 45.0) continue;
      }
      raw_pairs.push_back({static_cast<std::uint32_t>(i), static_cast<std::uint32_t>(j), w});
    }
  }
  if (raw_pairs.empty()) {
    for (std::size_t k = 0; k < 3 * natoms; ++k) qm_gradient_add[k] += nuclear_qm_grad[k];
    for (std::size_t k = 0; k < 3 * n_mm; ++k) mm_gradient_out[k] = nuclear_mm_grad[k];
    return true;
  }

  std::vector<DeviceActivePair> ordered_pairs;
  std::array<std::size_t, 8> offsets{};
  bucket_pairs_by_total_l(packed.aos, raw_pairs, ordered_pairs, offsets);

  std::vector<DevicePointCharge> host_pcs;
  host_pcs.reserve(n_mm);
  for (const auto& pc : pcs) {
    host_pcs.push_back({pc.position[0], pc.position[1], pc.position[2], pc.charge});
  }

  int previous_device = -1;
  const bool restore_device =
      cudaGetDevice(&previous_device) == cudaSuccess && previous_device != device_id;
  if (cudaSetDevice(device_id) != cudaSuccess) {
    detail = "cudaSetDevice failed in external gradient";
    return false;
  }

  DeviceActivePair* d_pairs = nullptr;
  DeviceCartesianAo* d_aos = nullptr;
  DevicePrimitive* d_prims = nullptr;
  double* d_atom_xyz = nullptr;
  DevicePointCharge* d_pcs = nullptr;
  double* d_qm_grad = nullptr;
  double* d_mm_grad = nullptr;
  const auto cleanup_guard = make_scope_exit([&]() noexcept {
    free_tracked(d_pairs);
    free_tracked(d_aos);
    free_tracked(d_prims);
    free_tracked(d_atom_xyz);
    free_tracked(d_pcs);
    free_tracked(d_qm_grad);
    free_tracked(d_mm_grad);
    if (restore_device) static_cast<void>(cudaSetDevice(previous_device));
  });

  cudaError_t err = alloc_tracked(d_pairs, ordered_pairs.size());
  if (err == cudaSuccess) err = alloc_tracked(d_aos, packed.aos.size());
  if (err == cudaSuccess) err = alloc_tracked(d_prims, packed.primitives.size());
  if (err == cudaSuccess) err = alloc_tracked(d_atom_xyz, packed.atom_xyz.size());
  if (err == cudaSuccess) err = alloc_tracked(d_pcs, host_pcs.size());
  if (err == cudaSuccess) err = alloc_tracked(d_qm_grad, 3 * natoms);
  if (err == cudaSuccess) err = alloc_tracked(d_mm_grad, 3 * n_mm);
  if (err == cudaSuccess)
    err = cudaMemcpy(d_pairs, ordered_pairs.data(), ordered_pairs.size() * sizeof(DeviceActivePair),
                     cudaMemcpyHostToDevice);
  if (err == cudaSuccess)
    err = cudaMemcpy(d_aos, packed.aos.data(), packed.aos.size() * sizeof(DeviceCartesianAo),
                     cudaMemcpyHostToDevice);
  if (err == cudaSuccess)
    err = cudaMemcpy(d_prims, packed.primitives.data(),
                     packed.primitives.size() * sizeof(DevicePrimitive), cudaMemcpyHostToDevice);
  if (err == cudaSuccess)
    err = cudaMemcpy(d_atom_xyz, packed.atom_xyz.data(), packed.atom_xyz.size() * sizeof(double),
                     cudaMemcpyHostToDevice);
  if (err == cudaSuccess)
    err = cudaMemcpy(d_pcs, host_pcs.data(), host_pcs.size() * sizeof(DevicePointCharge),
                     cudaMemcpyHostToDevice);
  if (err == cudaSuccess) err = cudaMemset(d_qm_grad, 0, 3 * natoms * sizeof(double));
  if (err == cudaSuccess) err = cudaMemset(d_mm_grad, 0, 3 * n_mm * sizeof(double));
  if (err != cudaSuccess) {
    detail = std::string("CUDA allocation/upload failed in external gradient: ") +
             cudaGetErrorString(err);
    return false;
  }

  launch_grad_bucket<0>(offsets[1] - offsets[0], d_pairs + offsets[0], d_aos, d_prims, d_atom_xyz,
                        n_mm, d_pcs, d_qm_grad, d_mm_grad);
  launch_grad_bucket<1>(offsets[2] - offsets[1], d_pairs + offsets[1], d_aos, d_prims, d_atom_xyz,
                        n_mm, d_pcs, d_qm_grad, d_mm_grad);
  launch_grad_bucket<2>(offsets[3] - offsets[2], d_pairs + offsets[2], d_aos, d_prims, d_atom_xyz,
                        n_mm, d_pcs, d_qm_grad, d_mm_grad);
  launch_grad_bucket<3>(offsets[4] - offsets[3], d_pairs + offsets[3], d_aos, d_prims, d_atom_xyz,
                        n_mm, d_pcs, d_qm_grad, d_mm_grad);
  launch_grad_bucket<4>(offsets[5] - offsets[4], d_pairs + offsets[4], d_aos, d_prims, d_atom_xyz,
                        n_mm, d_pcs, d_qm_grad, d_mm_grad);
  launch_grad_bucket<5>(offsets[6] - offsets[5], d_pairs + offsets[5], d_aos, d_prims, d_atom_xyz,
                        n_mm, d_pcs, d_qm_grad, d_mm_grad);
  launch_grad_bucket<6>(offsets[7] - offsets[6], d_pairs + offsets[6], d_aos, d_prims, d_atom_xyz,
                        n_mm, d_pcs, d_qm_grad, d_mm_grad);

  err = cudaGetLastError();
  if (err == cudaSuccess) err = cudaDeviceSynchronize();

  std::vector<double> host_qm_grad(3 * natoms, 0.0);
  std::vector<double> host_mm_grad(3 * n_mm, 0.0);
  if (err == cudaSuccess)
    err = cudaMemcpy(host_qm_grad.data(), d_qm_grad, 3 * natoms * sizeof(double),
                     cudaMemcpyDeviceToHost);
  if (err == cudaSuccess)
    err = cudaMemcpy(host_mm_grad.data(), d_mm_grad, 3 * n_mm * sizeof(double),
                     cudaMemcpyDeviceToHost);
  if (err != cudaSuccess) {
    detail = std::string("CUDA kernel failed in external gradient: ") + cudaGetErrorString(err);
    return false;
  }
  for (std::size_t k = 0; k < 3 * natoms; ++k)
    qm_gradient_add[k] += nuclear_qm_grad[k] + host_qm_grad[k];
  for (std::size_t k = 0; k < 3 * n_mm; ++k)
    mm_gradient_out[k] = nuclear_mm_grad[k] + host_mm_grad[k];
  return true;
}

}  // namespace generativeqc::integrals
