#ifndef GENERATIVEQC_INTEGRALS_DF_I_SHELL_ADAPTER_CUH
#define GENERATIVEQC_INTEGRALS_DF_I_SHELL_ADAPTER_CUH

// Shared bounded CUDA slab-streaming runtime adapter for build-time compiler-emitted
// l <= 6 Coulomb (`generated_df_auxiliary_i_derivatives`) and F12 geminal
// (`generated_f12_df_auxiliary_i_derivatives`) shell integrals & weighted nuclear derivatives.
// Included exclusively by `df_coulomb_i_cuda.cu` and `df_f12_i_cuda.cu` after defining
// `GQC_DF_I_OPERATOR_COULOMB` or `GQC_DF_I_OPERATOR_GEMINAL` and `namespace df_poly`.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/types.hpp"
#include "integrals/df_f12_cuda.hpp"
#include "integrals/f12_geminal.hpp"
#include "molecule/basis.hpp"
#include "runtime/cuda_device_scope.hpp"
#include "runtime/cuda_resources.cuh"
#include "runtime/f12_profile.hpp"

namespace generativeqc::integrals {
namespace {

using Index = std::int32_t;
using Size = std::uint64_t;

constexpr int kMaxL = 6;
constexpr int kChannels = 10;
constexpr int kShellThreads = 64;
constexpr int kFlatThreads = 256;
constexpr int kPrimBatch = 8;
constexpr int kMaxTransformTableSize = 1596;  // sum_{l=0..6} ((l+1)(l+2)/2)^2
constexpr Size kMinSlabDeviceBytes = Size(384) << 20;
constexpr Size kMaxSlabDeviceBytes = Size(768) << 20;
constexpr Size kRetainedArenaCapBytes = Size(256) << 20;
constexpr Size kRetainedPinnedCapBytes = Size(160) << 20;

inline Size compute_target_slab_bytes() noexcept {
  if (const char* env = std::getenv("GQC_DF_3C_MAX_SLAB_BYTES"); env != nullptr && env[0] != '\0') {
    char* end = nullptr;
    const unsigned long long v = std::strtoull(env, &end, 10);
    if (end != env && v > 0ULL) {
      return static_cast<Size>(v);
    }
  }
  std::size_t free_bytes = 0, total_bytes = 0;
  if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
    return kMinSlabDeviceBytes;
  }
  const Size quarter = static_cast<Size>(free_bytes / 4);
  return std::clamp<Size>(quarter, kMinSlabDeviceBytes, kMaxSlabDeviceBytes);
}

__host__ __device__ inline int cart_size(int l) { return (l + 1) * (l + 2) / 2; }
__host__ __device__ inline int pub_size(int l, int is_sph) {
  return is_sph ? (2 * l + 1) : cart_size(l);
}

__host__ __device__ inline int transform_offset(int l, int is_sph) {
  constexpr int kSphOffsets[7] = {0, 1, 10, 40, 110, 245, 476};
  constexpr int kCartOffsets[7] = {0, 1, 10, 46, 146, 371, 812};
  return is_sph ? kSphOffsets[l] : kCartOffsets[l];
}

inline void check_cuda(cudaError_t status, const char* context) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("df_i_cuda: ") + context + ": " +
                             cudaGetErrorString(status));
  }
}

struct DeviceArena {
  unsigned char* ptr{nullptr};
  ~DeviceArena() noexcept {
    if (ptr != nullptr) cudaFree(ptr);
  }
  DeviceArena() = default;
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;
};

template <class T>
struct PinnedHostBuf {
  T* ptr{nullptr};
  Size cap{0};
  bool is_pinned{false};
  std::vector<T> fallback;

  ~PinnedHostBuf() noexcept { reset(); }
  PinnedHostBuf() = default;
  PinnedHostBuf(const PinnedHostBuf&) = delete;
  PinnedHostBuf& operator=(const PinnedHostBuf&) = delete;

  void reset() noexcept {
    if (ptr != nullptr && is_pinned) {
      static_cast<void>(cudaFreeHost(ptr));
    }
    ptr = nullptr;
    cap = 0;
    is_pinned = false;
    fallback.clear();
  }

  T* ensure(Size elems) {
    if (elems == 0) return nullptr;
    if (elems <= cap) return is_pinned ? ptr : fallback.data();
    reset();
    void* raw = nullptr;
    if (cudaHostAlloc(&raw, elems * sizeof(T), cudaHostAllocDefault) == cudaSuccess) {
      ptr = static_cast<T*>(raw);
      cap = elems;
      is_pinned = true;
      return ptr;
    }
    (void)cudaGetLastError();
    fallback.assign(elems, T{});
    cap = elems;
    is_pinned = false;
    return fallback.data();
  }
};

struct Thread3cCache {
  int device_id{-1};
  cudaStream_t compute_stream{nullptr};
  cudaStream_t copy_stream{nullptr};
  cudaEvent_t ev_compute[2]{nullptr, nullptr};
  cudaEvent_t ev_copy[2]{nullptr, nullptr};
  unsigned char* d_arena{nullptr};
  Size d_arena_cap{0};
  PinnedHostBuf<double> h_pinned[2];
  PinnedHostBuf<Index> h_sac_pinned[2];

  ~Thread3cCache() noexcept { release(); }

  void release() noexcept {
    if (device_id >= 0) {
      (void)cudaSetDevice(device_id);
      if (compute_stream != nullptr) (void)cudaStreamSynchronize(compute_stream);
      if (copy_stream != nullptr) (void)cudaStreamSynchronize(copy_stream);
    }
    if (d_arena != nullptr) {
      (void)cudaFree(d_arena);
      d_arena = nullptr;
      d_arena_cap = 0;
    }
    h_pinned[0].reset();
    h_pinned[1].reset();
    h_sac_pinned[0].reset();
    h_sac_pinned[1].reset();
    for (int i = 0; i < 2; ++i) {
      if (ev_compute[i] != nullptr) {
        (void)cudaEventDestroy(ev_compute[i]);
        ev_compute[i] = nullptr;
      }
      if (ev_copy[i] != nullptr) {
        (void)cudaEventDestroy(ev_copy[i]);
        ev_copy[i] = nullptr;
      }
    }
    if (compute_stream != nullptr) {
      (void)cudaStreamDestroy(compute_stream);
      compute_stream = nullptr;
    }
    if (copy_stream != nullptr) {
      (void)cudaStreamDestroy(copy_stream);
      copy_stream = nullptr;
    }
    device_id = -1;
  }

  void ensure_device(int dev) {
    if (device_id == dev && compute_stream != nullptr && copy_stream != nullptr) return;
    release();
    check_cuda(cudaSetDevice(dev), "3c cache cudaSetDevice");
    check_cuda(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking),
               "3c cache compute_stream");
    check_cuda(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking),
               "3c cache copy_stream");
    for (int i = 0; i < 2; ++i) {
      check_cuda(cudaEventCreateWithFlags(&ev_compute[i], cudaEventDisableTiming),
                 "3c cache ev_compute");
      check_cuda(cudaEventCreateWithFlags(&ev_copy[i], cudaEventDisableTiming), "3c cache ev_copy");
    }
    device_id = dev;
  }

  unsigned char* acquire_arena(DeviceArena& tmp, Size bytes) {
    if (bytes <= d_arena_cap) return d_arena;
    if (bytes <= kRetainedArenaCapBytes) {
      if (d_arena != nullptr) {
        (void)cudaFree(d_arena);
        d_arena = nullptr;
        d_arena_cap = 0;
      }
      check_cuda(cudaMalloc(&d_arena, bytes), "cudaMalloc(3c retained arena)");
      d_arena_cap = bytes;
      return d_arena;
    }
    check_cuda(cudaMalloc(&tmp.ptr, bytes), "cudaMalloc(3c transient arena)");
    return tmp.ptr;
  }

  double* acquire_host_slab(int slot, PinnedHostBuf<double>& tmp, Size elems) {
    if (elems * sizeof(double) <= kRetainedPinnedCapBytes) {
      return h_pinned[slot].ensure(elems);
    }
    return tmp.ensure(elems);
  }

  Index* acquire_sac_host(int slot, Size elems) { return h_sac_pinned[slot].ensure(elems); }
};

inline Thread3cCache& thread_3c_cache() {
  static thread_local Thread3cCache cache;
  return cache;
}

struct ArenaLayout {
  Size length{0};
  template <class T>
  Size take(Size count) {
    constexpr Size align = alignof(T) > 16 ? alignof(T) : 16;
    length = (length + align - 1) & ~(align - 1);
    const Size start = length;
    length += sizeof(T) * count;
    return start;
  }
};

__device__ inline df_poly::Angular cca_component(int l, int index) {
  int degree_yz = 0;
  while (index > degree_yz) index -= ++degree_yz;
  return {static_cast<unsigned>(l - degree_yz), static_cast<unsigned>(degree_yz - index),
          static_cast<unsigned>(index)};
}

__device__ inline df_poly::Vec3 load_center(const double* centers, Index shell) {
  const double* xyz = centers + Size(3) * shell;
  return {xyz[0], xyz[1], xyz[2]};
}

__device__ inline bool pair_decay_zero(double alpha, df_poly::Vec3 A, double beta,
                                       df_poly::Vec3 B) {
  const double dx = A.x - B.x;
  const double dy = A.y - B.y;
  const double dz = A.z - B.z;
  const double ab2 = dx * dx + dy * dy + dz * dz;
  return (alpha * beta / (alpha + beta)) * ab2 > 746.0;
}

__device__ inline void compensated_add(double x, double& sum, double& corr) {
  const double adj = x - corr;
  const double next = sum + adj;
  corr = (next - sum) - adj;
  sum = next;
}

struct ShellBlockMeta {
  bool metric;
  Index sa, sb, sc;
  df_poly::Vec3 A, B, C;
  int la, lb, lc, ncart, first_a, first_b, first_c, count_a, count_b, count_c;

  __device__ void init(bool is_metric, Index shell_a, Index shell_b, Index shell_c,
                       const Index* angular, const Index* prim_offsets, const double* centers) {
    metric = is_metric;
    sa = shell_a;
    sb = is_metric ? shell_a : shell_b;
    sc = shell_c;
    A = load_center(centers, sa);
    B = load_center(centers, sb);
    C = load_center(centers, sc);
    la = angular[sa];
    lb = is_metric ? 0 : angular[sb];
    lc = angular[sc];
    ncart = cart_size(la) * cart_size(lb) * cart_size(lc);
    first_a = prim_offsets[sa];
    first_b = prim_offsets[sb];
    first_c = prim_offsets[sc];
    count_a = prim_offsets[sa + 1] - first_a;
    count_b = is_metric ? 1 : (prim_offsets[sb + 1] - first_b);
    count_c = prim_offsets[sc + 1] - first_c;
  }
};

__device__ __noinline__ bool prepare_shell_geometry(const ShellBlockMeta& shell, double alpha,
                                                    double beta_e, double gamma_e, int op,
                                                    const FittedSlater& fit,
                                                    df_poly::Geometry& geom) {
  const unsigned total = static_cast<unsigned>(shell.la + shell.lb + shell.lc);
#ifdef GQC_DF_I_OPERATOR_COULOMB
  (void)op;
  (void)fit;
  if (shell.metric) {
    // 2-center Coulomb metrics can reach cond(J) > 1e10 (e.g., diffuse Al RIFIT bases), where
    // CUDA rsqrt(p + q) + hoisted reciprocal multi-rounding (2-4 ULP) shifts inverse-Cholesky
    // DF energies by O(1e-9) Ha. Evaluate the tiny O(naux^2) 2-center geometry with IEEE-754
    // correctly rounded divisions and sqrt(p + q) matching the CPU reference.
    const double p = alpha;
    const double q = gamma_e;
    const double sum = p + q;
    const double rho = (p * q) / sum;
    geom.sx = q / sum;
    geom.sy = p / sum;
    geom.ip = 0.5 / p;
    geom.iq = 0.5 / q;
    geom.pa[0] = geom.pa[1] = geom.pa[2] = 0.0;
    geom.pb[0] = geom.pb[1] = geom.pb[2] = 0.0;
    geom.dx[0] = shell.A.x - shell.C.x;
    geom.dx[1] = shell.A.y - shell.C.y;
    geom.dx[2] = shell.A.z - shell.C.z;
    const double distance =
        geom.dx[0] * geom.dx[0] + geom.dx[1] * geom.dx[1] + geom.dx[2] * geom.dx[2];
    df_poly::boys_values(total + 1U, rho * distance, geom.f, nullptr);
    geom.prefactor = 34.986836655249725694 / (p * q * sqrt(sum));
    return true;
  }
  df_poly::prepare_geometry(alpha, shell.A, beta_e, shell.B, gamma_e, shell.C, total, geom, nullptr,
                            0.0);
  return true;
#else
  return df_poly::prepare_geometry(alpha, shell.A, beta_e, shell.B, gamma_e, shell.C, total, geom,
                                   static_cast<GeminalProduct>(op), fit);
#endif
}

template <bool Responses>
__device__ __noinline__ df_poly::Response evaluate_from_geometry(const ShellBlockMeta& shell,
                                                                 int cart, double alpha,
                                                                 double beta_e,
                                                                 const df_poly::Geometry& geom) {
  constexpr int max_slots = static_cast<int>(sizeof(df_poly::Geometry::f) / sizeof(double));
  const int nb = cart_size(shell.lb);
  const int nc = cart_size(shell.lc);
  const auto a = cca_component(shell.la, cart / (nc * nb));
  const auto b = cca_component(shell.lb, (cart / nc) % nb);
  const auto c = cca_component(shell.lc, cart % nc);

  const double sx = geom.sx, sy = geom.sy, ip = geom.ip, iq = geom.iq;
  const double prefactor = geom.prefactor;
  const auto& f = geom.f;

  double base[3][max_slots];
  unsigned d[3];
  for (unsigned axis = 0; axis < 3; ++axis) {
    const unsigned na = df_poly::power(a, axis);
    const unsigned nb_a = df_poly::power(b, axis);
    const unsigned nc_a = df_poly::power(c, axis);
    d[axis] = na + nb_a + nc_a;
    df_poly::axis_polynomial(na, nb_a, nc_a, geom.pa[axis], geom.pb[axis], geom.dx[axis], sx, sy,
                             ip, iq, base[axis]);
  }
  const unsigned d0 = d[0], d1 = d[1], d2 = d[2];
  df_poly::Response result{};

  if (shell.metric) {
    result.value = prefactor * df_poly::dot(d0, base[0], d1, base[1], d2, base[2], f);
    if constexpr (Responses) {
      double first[3]{};
      for (unsigned axis = 0; axis < 3; ++axis) {
        const unsigned other = (axis + 1) % 3, last = (axis + 2) % 3;
        const unsigned na = df_poly::power(a, axis), nb_a = df_poly::power(b, axis),
                       nc_a = df_poly::power(c, axis), deg = d[axis];
        double raised[max_slots], lowered[max_slots];
        df_poly::axis_polynomial(na + 1, nb_a, nc_a, geom.pa[axis], geom.pb[axis], geom.dx[axis],
                                 sx, sy, ip, iq, raised);
        if (na) {
          df_poly::axis_polynomial(na - 1, nb_a, nc_a, geom.pa[axis], geom.pb[axis], geom.dx[axis],
                                   sx, sy, ip, iq, lowered);
        }
        for (unsigned i = 0; i <= deg + 1U; ++i) {
          raised[i] = 2.0 * alpha * raised[i] - (na && i < deg ? na * lowered[i] : 0.0);
        }
        first[axis] = prefactor *
                      df_poly::dot(deg + 1, raised, d[other], base[other], d[last], base[last], f);
      }
      result.first = {first[0], first[1], first[2]};
      result.second = {0.0, 0.0, 0.0};
      result.third = {-first[0], -first[1], -first[2]};
    }
    return result;
  }

  // Factorized 3D Boys/geminal contraction: z -> y -> x.
  const unsigned gz_max = Responses ? (d0 + d1 + 1U) : (d0 + d1);
  double gz[max_slots];
  for (unsigned s = 0; s <= gz_max; ++s) {
    double acc = 0.0;
    for (unsigned k = 0; k <= d2; ++k) acc += base[2][k] * f[s + k];
    gz[s] = acc;
  }

  const unsigned fx_max = Responses ? (d0 + 1U) : d0;
  double fx[max_slots];
  for (unsigned u = 0; u <= fx_max; ++u) {
    double acc = 0.0;
    for (unsigned j = 0; j <= d1; ++j) acc += base[1][j] * gz[u + j];
    fx[u] = acc;
  }

  double val = 0.0;
  for (unsigned i = 0; i <= d0; ++i) val += base[0][i] * fx[i];
  result.value = prefactor * val;
  if constexpr (Responses) {
    double fy[max_slots];
    for (unsigned v = 0; v <= d1 + 1U; ++v) {
      double acc = 0.0;
      for (unsigned i = 0; i <= d0; ++i) acc += base[0][i] * gz[v + i];
      fy[v] = acc;
    }

    double gxy[max_slots]{};
    for (unsigned i = 0; i <= d0; ++i) {
      const double bi = base[0][i];
      for (unsigned j = 0; j <= d1; ++j) gxy[i + j] += bi * base[1][j];
    }

    double fz[max_slots];
    for (unsigned w = 0; w <= d2 + 1U; ++w) {
      double acc = 0.0;
      for (unsigned s = 0; s <= d0 + d1; ++s) acc += gxy[s] * f[s + w];
      fz[w] = acc;
    }

    const double* f_axis[3] = {fx, fy, fz};
    double first[3]{}, second[3]{};
    for (unsigned axis = 0; axis < 3; ++axis) {
      const unsigned na = df_poly::power(a, axis);
      const unsigned nb_a = df_poly::power(b, axis);
      const unsigned nc_a = df_poly::power(c, axis);
      const unsigned deg = d[axis];
      const double* fa = f_axis[axis];
      double raised[max_slots], lowered[max_slots];
      for (unsigned center = 0; center < 2U; ++center) {
        const unsigned n = (center == 0) ? na : nb_a;
        df_poly::axis_polynomial(na + (center == 0), nb_a + (center == 1), nc_a, geom.pa[axis],
                                 geom.pb[axis], geom.dx[axis], sx, sy, ip, iq, raised);
        if (n) {
          df_poly::axis_polynomial(na - (center == 0), nb_a - (center == 1), nc_a, geom.pa[axis],
                                   geom.pb[axis], geom.dx[axis], sx, sy, ip, iq, lowered);
        }
        const double two_exp = 2.0 * ((center == 0) ? alpha : beta_e);
        double acc = 0.0;
        for (unsigned i = 0; i <= deg + 1U; ++i) {
          const double r_i = two_exp * raised[i] - (n && i < deg ? n * lowered[i] : 0.0);
          acc += r_i * fa[i];
        }
        const double response = prefactor * acc;
        if (center == 0)
          first[axis] = response;
        else
          second[axis] = response;
      }
    }
    result.first = {first[0], first[1], first[2]};
    result.second = {second[0], second[1], second[2]};
    result.third = {-first[0] - second[0], -first[1] - second[1], -first[2] - second[2]};
  }
  return result;
}

__device__ __noinline__ void cartesian_block_device(const ShellBlockMeta& shell,
                                                    const double* exponents, const double* radial,
                                                    int op, const FittedSlater& fit,
                                                    double* out_ptr) {
  __shared__ df_poly::Geometry s_geom[kPrimBatch];
  __shared__ double s_coeff[kPrimBatch];
  __shared__ double s_alpha[kPrimBatch];
  __shared__ double s_beta[kPrimBatch];
  __shared__ double s_part[8][kShellThreads];

  const int lane = threadIdx.x;
  const Size nprim = Size(shell.count_a) * shell.count_b * shell.count_c;

  if (shell.ncart <= 8 && nprim >= 8) {
    double acc[8]{}, corr[8]{};
    for (Size prim = lane; prim < nprim; prim += kShellThreads) {
      const int k = shell.first_c + static_cast<int>(prim % shell.count_c);
      const int j = shell.first_b + static_cast<int>((prim / shell.count_c) % shell.count_b);
      const int i = shell.first_a + static_cast<int>(prim / (Size(shell.count_c) * shell.count_b));
      const double coeff = radial[i] * (shell.metric ? 1.0 : radial[j]) * radial[k];
      if (coeff == 0.0) continue;
      const double alpha = exponents[i];
      const double beta_e = shell.metric ? 0.0 : exponents[j];
      if (!shell.metric && pair_decay_zero(alpha, shell.A, beta_e, shell.B)) continue;
      df_poly::Geometry geom;
      if (!prepare_shell_geometry(shell, alpha, beta_e, exponents[k], op, fit, geom)) {
        for (int c = 0; c < shell.ncart; ++c) acc[c] = NAN;
        continue;
      }
      for (int c = 0; c < shell.ncart; ++c) {
        const double val = evaluate_from_geometry<false>(shell, c, alpha, beta_e, geom).value;
        compensated_add(coeff * val, acc[c], corr[c]);
      }
    }
    for (int c = 0; c < shell.ncart; ++c) s_part[c][lane] = acc[c];
    __syncthreads();
    for (int step = kShellThreads / 2; step > 0; step /= 2) {
      if (lane < step) {
        for (int c = 0; c < shell.ncart; ++c) s_part[c][lane] += s_part[c][lane + step];
      }
      __syncthreads();
    }
    if (lane < shell.ncart) out_ptr[lane] = s_part[lane][0];
    return;
  }

  if (shell.ncart <= kShellThreads) {
    double acc = 0.0, corr = 0.0;
    for (Size p0 = 0; p0 < nprim; p0 += kPrimBatch) {
      const int batch_n = static_cast<int>((nprim - p0) < kPrimBatch ? (nprim - p0) : kPrimBatch);
      if (lane < batch_n) {
        const Size prim = p0 + lane;
        const int k = shell.first_c + static_cast<int>(prim % shell.count_c);
        const int j = shell.first_b + static_cast<int>((prim / shell.count_c) % shell.count_b);
        const int i =
            shell.first_a + static_cast<int>(prim / (Size(shell.count_c) * shell.count_b));
        const double coeff = radial[i] * (shell.metric ? 1.0 : radial[j]) * radial[k];
        const double alpha = exponents[i];
        const double beta_e = shell.metric ? 0.0 : exponents[j];
        s_coeff[lane] = coeff;
        s_alpha[lane] = alpha;
        s_beta[lane] = beta_e;
        if (coeff != 0.0) {
          if (!shell.metric && pair_decay_zero(alpha, shell.A, beta_e, shell.B)) {
            s_coeff[lane] = 0.0;
          } else if (!prepare_shell_geometry(shell, alpha, beta_e, exponents[k], op, fit,
                                             s_geom[lane])) {
            s_geom[lane].prefactor = NAN;
          }
        }
      }
      __syncthreads();
      if (lane < shell.ncart) {
        for (int b = 0; b < batch_n; ++b) {
          const double coeff = s_coeff[b];
          if (coeff == 0.0) continue;
          const double val =
              evaluate_from_geometry<false>(shell, lane, s_alpha[b], s_beta[b], s_geom[b]).value;
          compensated_add(coeff * val, acc, corr);
        }
      }
      __syncthreads();
    }
    if (lane < shell.ncart) out_ptr[lane] = acc;
  } else {
    if (nprim > 1) {
      for (int cart = lane; cart < shell.ncart; cart += kShellThreads) out_ptr[cart] = 0.0;
    }
    for (Size p0 = 0; p0 < nprim; p0 += kPrimBatch) {
      const int batch_n = static_cast<int>((nprim - p0) < kPrimBatch ? (nprim - p0) : kPrimBatch);
      if (lane < batch_n) {
        const Size prim = p0 + lane;
        const int k = shell.first_c + static_cast<int>(prim % shell.count_c);
        const int j = shell.first_b + static_cast<int>((prim / shell.count_c) % shell.count_b);
        const int i =
            shell.first_a + static_cast<int>(prim / (Size(shell.count_c) * shell.count_b));
        const double coeff = radial[i] * (shell.metric ? 1.0 : radial[j]) * radial[k];
        const double alpha = exponents[i];
        const double beta_e = shell.metric ? 0.0 : exponents[j];
        s_coeff[lane] = coeff;
        s_alpha[lane] = alpha;
        s_beta[lane] = beta_e;
        if (coeff != 0.0) {
          if (!shell.metric && pair_decay_zero(alpha, shell.A, beta_e, shell.B)) {
            s_coeff[lane] = 0.0;
          } else if (!prepare_shell_geometry(shell, alpha, beta_e, exponents[k], op, fit,
                                             s_geom[lane])) {
            s_geom[lane].prefactor = NAN;
          }
        }
      }
      __syncthreads();
      if (nprim == 1) {
        const double coeff = s_coeff[0];
        if (coeff == 0.0) {
          for (int cart = lane; cart < shell.ncart; cart += kShellThreads) out_ptr[cart] = 0.0;
        } else {
          for (int cart = lane; cart < shell.ncart; cart += kShellThreads) {
            out_ptr[cart] =
                coeff *
                evaluate_from_geometry<false>(shell, cart, s_alpha[0], s_beta[0], s_geom[0]).value;
          }
        }
      } else {
        for (int b = 0; b < batch_n; ++b) {
          const double coeff = s_coeff[b];
          if (coeff == 0.0) continue;
          const double alpha = s_alpha[b];
          const double beta_e = s_beta[b];
          for (int cart = lane; cart < shell.ncart; cart += kShellThreads) {
            out_ptr[cart] +=
                coeff * evaluate_from_geometry<false>(shell, cart, alpha, beta_e, s_geom[b]).value;
          }
        }
      }
      __syncthreads();
    }
  }
}

__device__ __noinline__ bool weighted_block_device(const ShellBlockMeta& shell,
                                                   const double* exponents, const double* radial,
                                                   const double* weights, int op,
                                                   const FittedSlater& fit,
                                                   double (&reduced)[kChannels]) {
  __shared__ int s_any_nz;
  __shared__ df_poly::Geometry s_geom[kPrimBatch];
  __shared__ double s_coeff[kPrimBatch];
  __shared__ double s_alpha[kPrimBatch];
  __shared__ double s_beta[kPrimBatch];
  __shared__ double partial[kChannels][kShellThreads];

  const int lane = threadIdx.x;
  if (lane == 0) s_any_nz = 0;
  __syncthreads();
  int local_nz = 0;
  for (int cart = lane; cart < shell.ncart; cart += kShellThreads) {
    if (weights[cart] != 0.0) {
      local_nz = 1;
      break;
    }
  }
  if (local_nz) s_any_nz = 1;
  __syncthreads();
  if (!s_any_nz) {
    if (lane == 0) {
      for (int q = 0; q < kChannels; ++q) reduced[q] = 0.0;
    }
    return false;
  }

  const Size nprim = Size(shell.count_a) * shell.count_b * shell.count_c;
  double sum[kChannels]{}, corr[kChannels]{};

  if (shell.ncart < 16) {
    for (Size prim = lane; prim < nprim; prim += kShellThreads) {
      const int k = shell.first_c + static_cast<int>(prim % shell.count_c);
      const int j = shell.first_b + static_cast<int>((prim / shell.count_c) % shell.count_b);
      const int i = shell.first_a + static_cast<int>(prim / (Size(shell.count_c) * shell.count_b));
      const double coeff = radial[i] * (shell.metric ? 1.0 : radial[j]) * radial[k];
      if (coeff == 0.0) continue;
      const double alpha = exponents[i];
      const double beta_e = shell.metric ? 0.0 : exponents[j];
      if (!shell.metric && pair_decay_zero(alpha, shell.A, beta_e, shell.B)) continue;
      df_poly::Geometry geom;
      if (!prepare_shell_geometry(shell, alpha, beta_e, exponents[k], op, fit, geom)) {
        // Poison all value and derivative channels so failed geometry preparation
        // cannot scatter finite zeros or incomplete nuclear gradients.
        for (int q = 0; q < kChannels; ++q) sum[q] = NAN;
        continue;
      }
      for (int cart = 0; cart < shell.ncart; ++cart) {
        const double w = weights[cart] * coeff;
        if (w == 0.0) continue;
        const auto r = evaluate_from_geometry<true>(shell, cart, alpha, beta_e, geom);
        const double vals[kChannels] = {r.value,    r.first.x,  r.first.y, r.first.z, r.second.x,
                                        r.second.y, r.second.z, r.third.x, r.third.y, r.third.z};
        for (int q = 0; q < kChannels; ++q) compensated_add(w * vals[q], sum[q], corr[q]);
      }
    }
  } else {
    for (Size p0 = 0; p0 < nprim; p0 += kPrimBatch) {
      const int batch_n = static_cast<int>((nprim - p0) < kPrimBatch ? (nprim - p0) : kPrimBatch);
      if (lane < batch_n) {
        const Size prim = p0 + lane;
        const int k = shell.first_c + static_cast<int>(prim % shell.count_c);
        const int j = shell.first_b + static_cast<int>((prim / shell.count_c) % shell.count_b);
        const int i =
            shell.first_a + static_cast<int>(prim / (Size(shell.count_c) * shell.count_b));
        const double coeff = radial[i] * (shell.metric ? 1.0 : radial[j]) * radial[k];
        const double alpha = exponents[i];
        const double beta_e = shell.metric ? 0.0 : exponents[j];
        s_coeff[lane] = coeff;
        s_alpha[lane] = alpha;
        s_beta[lane] = beta_e;
        if (coeff != 0.0) {
          if (!shell.metric && pair_decay_zero(alpha, shell.A, beta_e, shell.B)) {
            s_coeff[lane] = 0.0;
          } else if (!prepare_shell_geometry(shell, alpha, beta_e, exponents[k], op, fit,
                                             s_geom[lane])) {
            s_geom[lane].prefactor = NAN;
          }
        }
      }
      __syncthreads();
      for (int b = 0; b < batch_n; ++b) {
        const double coeff = s_coeff[b];
        if (coeff == 0.0) continue;
        const double alpha = s_alpha[b];
        const double beta_e = s_beta[b];
        for (int cart = lane; cart < shell.ncart; cart += kShellThreads) {
          const double w = weights[cart] * coeff;
          if (w == 0.0) continue;
          const auto r = evaluate_from_geometry<true>(shell, cart, alpha, beta_e, s_geom[b]);
          const double vals[kChannels] = {r.value,    r.first.x,  r.first.y, r.first.z, r.second.x,
                                          r.second.y, r.second.z, r.third.x, r.third.y, r.third.z};
          for (int q = 0; q < kChannels; ++q) compensated_add(w * vals[q], sum[q], corr[q]);
        }
      }
      __syncthreads();
    }
  }

  for (int q = 0; q < kChannels; ++q) partial[q][lane] = sum[q];
  __syncthreads();
  for (int step = kShellThreads / 2; step > 0; step /= 2) {
    if (lane < step) {
      for (int q = 0; q < kChannels; ++q) partial[q][lane] += partial[q][lane + step];
    }
    __syncthreads();
  }
  if (lane == 0) {
    for (int q = 0; q < kChannels; ++q) reduced[q] = partial[q][0];
  }
  return true;
}

__global__ void k_metric_pack(int n_pairs, int naux_pub, int aux_is_sph, const Index* pair_sa,
                              const Index* pair_sc, const Index* pair_cart_offsets,
                              const Index* angular, const Index* pub_offsets,
                              const double* aux_table, const double* d_pub, double* d_cart,
                              int* d_nonfinite) {
  const int p = blockIdx.x;
  if (p >= n_pairs) return;
  const int sa = pair_sa[p];
  const int sc = pair_sc[p];
  const int la = angular[sa], lc = angular[sc];
  const int ma = pub_size(la, aux_is_sph), mc = pub_size(lc, aux_is_sph);
  const int na = cart_size(la), nc = cart_size(lc);
  const int a0 = pub_offsets[sa], c0 = pub_offsets[sc];
  const double* Ta = aux_table + transform_offset(la, aux_is_sph);
  const double* Tc = aux_table + transform_offset(lc, aux_is_sph);
  double* dst = d_cart + pair_cart_offsets[p];
  const bool diff = (sa != sc);

  for (int idx = threadIdx.x; idx < na * nc; idx += blockDim.x) {
    const int a_c = idx / nc, c_c = idx % nc;
    double acc = 0.0;
    for (int a = 0; a < ma; ++a) {
      const double ta = Ta[a * na + a_c];
      if (ta == 0.0) continue;
      double inner = 0.0;
      for (int c = 0; c < mc; ++c) {
        const double tc = Tc[c * nc + c_c];
        if (tc == 0.0) continue;
        const double w1 = d_pub[Size(a0 + a) * naux_pub + (c0 + c)];
        const double w = diff ? (w1 + d_pub[Size(c0 + c) * naux_pub + (a0 + a)]) : w1;
        if (!isfinite(w)) atomicExch(d_nonfinite, 1);
        inner += w * tc;
      }
      acc += ta * inner;
    }
    dst[idx] = acc;
  }
}

__global__ void k_metric_unpack(int n_pairs, int naux_pub, int aux_is_sph, const Index* pair_sa,
                                const Index* pair_sc, const Index* pair_cart_offsets,
                                const Index* angular, const Index* pub_offsets,
                                const double* aux_table, const double* d_cart, double* d_pub,
                                int* d_nonfinite) {
  const int p = blockIdx.x;
  if (p >= n_pairs) return;
  const int sa = pair_sa[p];
  const int sc = pair_sc[p];
  const int la = angular[sa], lc = angular[sc];
  const int ma = pub_size(la, aux_is_sph), mc = pub_size(lc, aux_is_sph);
  const int na = cart_size(la), nc = cart_size(lc);
  const int a0 = pub_offsets[sa], c0 = pub_offsets[sc];
  const double* Ta = aux_table + transform_offset(la, aux_is_sph);
  const double* Tc = aux_table + transform_offset(lc, aux_is_sph);
  const double* src = d_cart + pair_cart_offsets[p];
  const bool diff = (sa != sc);

  for (int idx = threadIdx.x; idx < ma * mc; idx += blockDim.x) {
    const int a = idx / mc, c = idx % mc;
    double acc = 0.0;
    for (int a_c = 0; a_c < na; ++a_c) {
      const double ta = Ta[a * na + a_c];
      if (ta == 0.0) continue;
      double inner = 0.0;
      for (int c_c = 0; c_c < nc; ++c_c) {
        inner += src[a_c * nc + c_c] * Tc[c * nc + c_c];
      }
      acc += ta * inner;
    }
    if (!isfinite(acc)) atomicExch(d_nonfinite, 1);
    d_pub[Size(a0 + a) * naux_pub + (c0 + c)] = acc;
    if (diff) d_pub[Size(c0 + c) * naux_pub + (a0 + a)] = acc;
  }
}

__global__ void k_ao_pack_b(int q_pub, int norb_pub, int norb_cart, int orb_is_sph,
                            const Index* angular, const Index* pub_offsets,
                            const Index* orb_pub_to_shell, const Index* orb_cart_to_shell,
                            const Index* orb_cart_local, const double* orb_table,
                            const double* d_pub, double* d_m1, int* d_nonfinite) {
  const Size total = Size(q_pub) * norb_pub * norb_cart;
  const Size idx = Size(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int B = static_cast<int>(idx % norb_cart);
  const Size rem = idx / norb_cart;
  const int mu = static_cast<int>(rem % norb_pub);
  const int q = static_cast<int>(rem / norb_pub);

  const int sa = orb_pub_to_shell[mu];
  const int sb = orb_cart_to_shell[B];
  if (sa < sb) return;

  const int lb = angular[sb];
  const int mb = pub_size(lb, orb_is_sph);
  const int nb = cart_size(lb);
  const int b0 = pub_offsets[sb];
  const int b_c = orb_cart_local[B];
  const double* Tb = orb_table + transform_offset(lb, orb_is_sph);
  const double* w_q = d_pub + Size(q) * norb_pub * norb_pub;
  const double* row_mu = w_q + Size(mu) * norb_pub + b0;

  double acc = 0.0;
  if (sa == sb) {
    for (int b = 0; b < mb; ++b) {
      const double tb = Tb[b * nb + b_c];
      if (tb == 0.0) continue;
      const double w = row_mu[b];
      if (!isfinite(w)) atomicExch(d_nonfinite, 1);
      acc += w * tb;
    }
  } else {
    for (int b = 0; b < mb; ++b) {
      const double tb = Tb[b * nb + b_c];
      if (tb == 0.0) continue;
      const double w = row_mu[b] + w_q[Size(b0 + b) * norb_pub + mu];
      if (!isfinite(w)) atomicExch(d_nonfinite, 1);
      acc += w * tb;
    }
  }
  d_m1[idx] = acc;
}

__global__ void k_ao_pack_a(int n_orb_pairs, int q_pub, int norb_pub, int norb_cart, int orb_is_sph,
                            Size n_pair_cart, const Index* pair_sa, const Index* pair_sb,
                            const Index* pair_cart_offsets, const Index* angular,
                            const Index* pub_offsets, const Index* orb_cart_offsets,
                            const double* orb_table, const double* d_m1, double* d_m2) {
  const int pair_idx = blockIdx.x;
  const int q = blockIdx.y;
  if (pair_idx >= n_orb_pairs || q >= q_pub) return;
  const int sa = pair_sa[pair_idx];
  const int sb = pair_sb[pair_idx];
  const int la = angular[sa], lb = angular[sb];
  const int ma = pub_size(la, orb_is_sph), na = cart_size(la), nb = cart_size(lb);
  const int a0 = pub_offsets[sa];
  const int B0 = orb_cart_offsets[sb];
  const double* Ta = orb_table + transform_offset(la, orb_is_sph);
  const double* m1_q = d_m1 + Size(q) * norb_pub * norb_cart;
  double* dst = d_m2 + Size(q) * n_pair_cart + pair_cart_offsets[pair_idx];

  for (int ab = threadIdx.x; ab < na * nb; ab += blockDim.x) {
    const int a_c = ab / nb;
    const int b_c = ab % nb;
    const int B = B0 + b_c;
    double acc = 0.0;
    for (int a = 0; a < ma; ++a) {
      const double ta = Ta[a * na + a_c];
      if (ta != 0.0) acc += ta * m1_q[Size(a0 + a) * norb_cart + B];
    }
    dst[ab] = acc;
  }
}

__global__ void k_ao_pack_c(int p0_shell, int n_slab_aux_sh, int q_pub_start, int aux_is_sph,
                            Size n_pair_cart, const Index* angular, const Index* pub_offsets,
                            const Index* slab_aux_cart_off, const double* aux_table,
                            const double* d_m2, double* d_cart) {
  const Size idx = Size(blockIdx.x) * blockDim.x + threadIdx.x;
  const int sc_local = blockIdx.y;
  if (idx >= n_pair_cart || sc_local >= n_slab_aux_sh) return;
  const int sc = p0_shell + sc_local;
  const int lc = angular[sc];
  const int mc = pub_size(lc, aux_is_sph);
  const int nc = cart_size(lc);
  const int q_local0 = pub_offsets[sc] - q_pub_start;
  const double* Tc = aux_table + transform_offset(lc, aux_is_sph);
  double* dst = d_cart + Size(slab_aux_cart_off[sc_local]) * n_pair_cart + idx * nc;

  for (int q_c = 0; q_c < nc; ++q_c) {
    double acc = 0.0;
    for (int p = 0; p < mc; ++p) {
      const double tc = Tc[p * nc + q_c];
      if (tc != 0.0) acc += tc * d_m2[Size(q_local0 + p) * n_pair_cart + idx];
    }
    dst[q_c] = acc;
  }
}

__global__ void k_ao_unpack_c(int p0_shell, int n_slab_aux_sh, int q_pub_start, int aux_is_sph,
                              Size n_pair_cart, const Index* angular, const Index* pub_offsets,
                              const Index* slab_aux_cart_off, const double* aux_table,
                              const double* d_cart, double* d_m2) {
  const Size idx = Size(blockIdx.x) * blockDim.x + threadIdx.x;
  const int sc_local = blockIdx.y;
  if (idx >= n_pair_cart || sc_local >= n_slab_aux_sh) return;
  const int sc = p0_shell + sc_local;
  const int lc = angular[sc];
  const int mc = pub_size(lc, aux_is_sph);
  const int nc = cart_size(lc);
  const int q_local0 = pub_offsets[sc] - q_pub_start;
  const double* Tc = aux_table + transform_offset(lc, aux_is_sph);
  const double* src = d_cart + Size(slab_aux_cart_off[sc_local]) * n_pair_cart + idx * nc;

  for (int p = 0; p < mc; ++p) {
    double acc = 0.0;
    for (int q_c = 0; q_c < nc; ++q_c) {
      const double tc = Tc[p * nc + q_c];
      if (tc != 0.0) acc += tc * src[q_c];
    }
    d_m2[Size(q_local0 + p) * n_pair_cart + idx] = acc;
  }
}

__global__ void k_ao_unpack_a(int n_orb_pairs, int q_pub, int norb_pub, int norb_cart,
                              int orb_is_sph, Size n_pair_cart, const Index* pair_sa,
                              const Index* pair_sb, const Index* pair_cart_offsets,
                              const Index* angular, const Index* pub_offsets,
                              const Index* orb_cart_offsets, const double* orb_table,
                              const double* d_m2, double* d_m1) {
  const int pair_idx = blockIdx.x;
  const int q = blockIdx.y;
  if (pair_idx >= n_orb_pairs || q >= q_pub) return;
  const int sa = pair_sa[pair_idx];
  const int sb = pair_sb[pair_idx];
  const int la = angular[sa], lb = angular[sb];
  const int ma = pub_size(la, orb_is_sph), na = cart_size(la), nb = cart_size(lb);
  const int a0 = pub_offsets[sa];
  const int B0 = orb_cart_offsets[sb];
  const double* Ta = orb_table + transform_offset(la, orb_is_sph);
  const double* src = d_m2 + Size(q) * n_pair_cart + pair_cart_offsets[pair_idx];
  double* m1_q = d_m1 + Size(q) * norb_pub * norb_cart;

  for (int ab = threadIdx.x; ab < ma * nb; ab += blockDim.x) {
    const int a = ab / nb;
    const int b_c = ab % nb;
    double acc = 0.0;
    for (int a_c = 0; a_c < na; ++a_c) {
      const double ta = Ta[a * na + a_c];
      if (ta != 0.0) acc += ta * src[a_c * nb + b_c];
    }
    m1_q[Size(a0 + a) * norb_cart + (B0 + b_c)] = acc;
  }
}

__global__ void k_ao_unpack_b(int q_pub, int norb_pub, int norb_cart, int orb_is_sph,
                              const Index* angular, const Index* orb_pub_to_shell,
                              const Index* orb_pub_local, const Index* orb_cart_offsets,
                              const double* orb_table, const double* d_m1, double* d_pub,
                              int* d_nonfinite) {
  const Size total = Size(q_pub) * norb_pub * norb_pub;
  const Size idx = Size(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int nu = static_cast<int>(idx % norb_pub);
  const Size rem = idx / norb_pub;
  const int mu = static_cast<int>(rem % norb_pub);
  const int q = static_cast<int>(rem / norb_pub);

  const int sa = orb_pub_to_shell[mu];
  const int sb = orb_pub_to_shell[nu];
  if (sa < sb) return;

  const int lb = angular[sb];
  const int nb = cart_size(lb);
  const int b_local = orb_pub_local[nu];
  const int B0 = orb_cart_offsets[sb];
  const double* Tb = orb_table + transform_offset(lb, orb_is_sph);
  const double* m1_row = d_m1 + (Size(q) * norb_pub + mu) * norb_cart + B0;

  double acc = 0.0;
  for (int b_c = 0; b_c < nb; ++b_c) {
    const double tb = Tb[b_local * nb + b_c];
    if (tb != 0.0) acc += tb * m1_row[b_c];
  }
  if (!isfinite(acc)) atomicExch(d_nonfinite, 1);
  double* out_q = d_pub + Size(q) * norb_pub * norb_pub;
  out_q[Size(mu) * norb_pub + nu] = acc;
  if (sa > sb) {
    out_q[Size(nu) * norb_pub + mu] = acc;
  }
}

__global__ void k_cartesian_ao_slab_blocks(int p0_shell, int n_orb_pairs, Size n_pair_cart, int op,
                                           FittedSlater fit, const Index* pair_sa,
                                           const Index* pair_sb, const Index* pair_cart_offsets,
                                           const Index* slab_aux_cart_off, const Index* angular,
                                           const Index* prim_offsets, const double* exponents,
                                           const double* radial, const double* centers,
                                           double* d_cart) {
  const int pair_idx = blockIdx.x;
  const int sc_local = blockIdx.y;
  if (pair_idx >= n_orb_pairs) return;
  const Index sa = pair_sa[pair_idx];
  const Index sb = pair_sb[pair_idx];
  const Index sc = p0_shell + sc_local;
  const int nc = cart_size(angular[sc]);
  const Size start =
      Size(slab_aux_cart_off[sc_local]) * n_pair_cart + Size(pair_cart_offsets[pair_idx]) * nc;
  ShellBlockMeta shell;
  shell.init(false, sa, sb, sc, angular, prim_offsets, centers);
  cartesian_block_device(shell, exponents, radial, op, fit, d_cart + start);
}

__global__ void k_weighted_ao_slab_blocks(
    int p0_shell, int n_orb_pairs, Size n_pair_cart, int op, FittedSlater fit, const Index* pair_sa,
    const Index* pair_sb, const Index* pair_cart_offsets, const Index* slab_aux_cart_off,
    const Index* angular, const Index* atom, const Index* prim_offsets, const double* exponents,
    const double* radial, const double* centers, const double* d_cart, double* d_grad) {
  const int pair_idx = blockIdx.x;
  const int sc_local = blockIdx.y;
  if (pair_idx >= n_orb_pairs) return;
  const Index sa = pair_sa[pair_idx];
  const Index sb = pair_sb[pair_idx];
  const Index sc = p0_shell + sc_local;
  const int nc = cart_size(angular[sc]);
  const Size start =
      Size(slab_aux_cart_off[sc_local]) * n_pair_cart + Size(pair_cart_offsets[pair_idx]) * nc;
  ShellBlockMeta shell;
  shell.init(false, sa, sb, sc, angular, prim_offsets, centers);
  double reduced[kChannels];
  if (!weighted_block_device(shell, exponents, radial, d_cart + start, op, fit, reduced)) return;
  if (threadIdx.x == 0) {
    const int aa = atom[sa], ab = atom[sb], ac = atom[sc];
    atomicAdd(&d_grad[3 * aa + 0], reduced[1]);
    atomicAdd(&d_grad[3 * aa + 1], reduced[2]);
    atomicAdd(&d_grad[3 * aa + 2], reduced[3]);
    atomicAdd(&d_grad[3 * ab + 0], reduced[4]);
    atomicAdd(&d_grad[3 * ab + 1], reduced[5]);
    atomicAdd(&d_grad[3 * ab + 2], reduced[6]);
    atomicAdd(&d_grad[3 * ac + 0], reduced[7]);
    atomicAdd(&d_grad[3 * ac + 1], reduced[8]);
    atomicAdd(&d_grad[3 * ac + 2], reduced[9]);
  }
}

__global__ void k_cartesian_metric_blocks(int n_pairs, int op, FittedSlater fit,
                                          const Index* pair_sa, const Index* pair_sc,
                                          const Index* pair_cart_offsets, const Index* angular,
                                          const Index* prim_offsets, const double* exponents,
                                          const double* radial, const double* centers,
                                          double* d_cart) {
  const int p = blockIdx.x;
  if (p >= n_pairs) return;
  ShellBlockMeta shell;
  shell.init(true, pair_sa[p], pair_sa[p], pair_sc[p], angular, prim_offsets, centers);
  cartesian_block_device(shell, exponents, radial, op, fit, d_cart + pair_cart_offsets[p]);
}

__global__ void k_weighted_metric_blocks(int n_pairs, int op, FittedSlater fit,
                                         const Index* pair_sa, const Index* pair_sc,
                                         const Index* pair_cart_offsets, const Index* angular,
                                         const Index* atom, const Index* prim_offsets,
                                         const double* exponents, const double* radial,
                                         const double* centers, const double* d_cart,
                                         double* d_grad) {
  const int p = blockIdx.x;
  if (p >= n_pairs) return;
  ShellBlockMeta shell;
  shell.init(true, pair_sa[p], pair_sa[p], pair_sc[p], angular, prim_offsets, centers);
  double reduced[kChannels];
  if (!weighted_block_device(shell, exponents, radial, d_cart + pair_cart_offsets[p], op, fit,
                             reduced)) {
    return;
  }
  if (threadIdx.x == 0) {
    const int aa = atom[shell.sa], ac = atom[shell.sc];
    atomicAdd(&d_grad[3 * aa + 0], reduced[1]);
    atomicAdd(&d_grad[3 * aa + 1], reduced[2]);
    atomicAdd(&d_grad[3 * aa + 2], reduced[3]);
    atomicAdd(&d_grad[3 * ac + 0], reduced[7]);
    atomicAdd(&d_grad[3 * ac + 1], reduced[8]);
    atomicAdd(&d_grad[3 * ac + 2], reduced[9]);
  }
}

inline std::array<double, kMaxTransformTableSize> build_transform_table(
    generativeqc_basis_representation repr) {
  std::array<double, kMaxTransformTableSize> table{};
  const int is_sph = (repr == GENERATIVEQC_BASIS_SPHERICAL) ? 1 : 0;
  for (unsigned l = 0; l <= static_cast<unsigned>(kMaxL); ++l) {
    const auto comps = molecule::cartesian_components(l);
    const auto exps = molecule::ao_expansions(l, repr);
    const int nc = static_cast<int>(comps.size());
    const int off = transform_offset(static_cast<int>(l), is_sph);
    for (int m = 0; m < static_cast<int>(exps.size()); ++m) {
      for (const auto& term : exps[m]) {
        const auto it = std::find(comps.begin(), comps.end(), term.component);
        if (it == comps.end()) {
          throw std::runtime_error("df_i_cuda: missing Cartesian component in ao_expansions");
        }
        const int c = static_cast<int>(std::distance(comps.begin(), it));
        table[static_cast<std::size_t>(off + m * nc + c)] +=
            term.coefficient * molecule::cartesian_component_normalization(term.component);
      }
    }
  }
  return table;
}

struct PackedSystemData {
  int n_orb_sh{0};
  int n_aux_sh{0};
  int nshell{0};
  int natoms{0};
  int norb_pub{0};
  int naux_pub{0};
  int norb_cart{0};
  int orb_is_sph{1};
  int aux_is_sph{1};
  std::vector<Index> angular;
  std::vector<Index> atom;
  std::vector<Index> prim_offsets;
  std::vector<Index> pub_offsets;
  std::vector<double> exponents;
  std::vector<double> radial;
  std::vector<double> centers;
  std::array<double, kMaxTransformTableSize> orb_table{};
  std::array<double, kMaxTransformTableSize> aux_table{};
};

inline PackedSystemData pack_systems(const core::System& orbital_system,
                                     const core::System& auxiliary_system) {
  if (orbital_system.atoms.size() != auxiliary_system.atoms.size()) {
    throw std::invalid_argument("df_i_cuda: orbital/auxiliary atom count mismatch");
  }
  for (std::size_t atom = 0; atom < orbital_system.atoms.size(); ++atom) {
    const core::Atom& orbital = orbital_system.atoms[atom];
    const core::Atom& auxiliary = auxiliary_system.atoms[atom];
    if (orbital.atomic_number != auxiliary.atomic_number ||
        orbital.position != auxiliary.position) {
      throw std::invalid_argument(
          "df_i_cuda: orbital and auxiliary systems must share exact geometry");
    }
  }
  PackedSystemData p;
  p.natoms = static_cast<int>(orbital_system.atoms.size());
  p.n_orb_sh = static_cast<int>(orbital_system.shells.size());
  p.n_aux_sh = static_cast<int>(auxiliary_system.shells.size());
  p.nshell = p.n_orb_sh + p.n_aux_sh;
  p.orb_is_sph = (orbital_system.basis_representation == core::kSphericalBasis) ? 1 : 0;
  p.aux_is_sph = (auxiliary_system.basis_representation == core::kSphericalBasis) ? 1 : 0;
  p.orb_table = build_transform_table(orbital_system.basis_representation);
  p.aux_table = build_transform_table(auxiliary_system.basis_representation);

  p.angular.reserve(p.nshell);
  p.atom.reserve(p.nshell);
  p.pub_offsets.reserve(p.nshell);
  p.centers.reserve(static_cast<std::size_t>(p.nshell) * 3);
  p.prim_offsets.push_back(0);

  auto append_shells = [&](const core::System& sys, int is_sph, int& pub_acc, int* cart_acc) {
    for (const auto& sh : sys.shells) {
      const int l = static_cast<int>(sh.angular_momentum);
      if (l < 0 || l > kMaxL) {
        throw std::invalid_argument("df_i_cuda: shell angular momentum exceeds l=6");
      }
      if (sh.atom_index >= sys.atoms.size()) {
        throw std::invalid_argument("df_i_cuda: shell atom index out of range");
      }
      p.angular.push_back(l);
      p.atom.push_back(static_cast<Index>(sh.atom_index));
      p.pub_offsets.push_back(pub_acc);
      pub_acc += pub_size(l, is_sph);
      if (cart_acc != nullptr) *cart_acc += cart_size(l);
      const auto& pos = sys.atoms[sh.atom_index].position;
      p.centers.push_back(pos[0]);
      p.centers.push_back(pos[1]);
      p.centers.push_back(pos[2]);
      for (const auto& pr : sh.primitives) {
        p.exponents.push_back(pr.exponent);
        p.radial.push_back(pr.coefficient);
      }
      p.prim_offsets.push_back(static_cast<Index>(p.exponents.size()));
    }
  };

  append_shells(orbital_system, p.orb_is_sph, p.norb_pub, &p.norb_cart);
  append_shells(auxiliary_system, p.aux_is_sph, p.naux_pub, nullptr);
  return p;
}

template <class Fn>
inline void run_host_parallel(std::size_t n_items, Fn&& fn) {
  if (n_items == 0) return;
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const unsigned workers =
      static_cast<unsigned>(std::min<std::size_t>({static_cast<std::size_t>(hw), 16u, n_items}));
  if (workers <= 1u || n_items < 16) {
    fn(0, n_items);
    return;
  }
  std::vector<std::thread> pool;
  struct JoinOnExit {
    std::vector<std::thread>& threads;
    ~JoinOnExit() noexcept {
      for (auto& th : threads) {
        if (th.joinable()) th.join();
      }
    }
  } join_guard{pool};
  pool.reserve(workers);
  const std::size_t chunk = (n_items + workers - 1) / workers;
  for (unsigned t = 0; t < workers; ++t) {
    const std::size_t lo = t * chunk;
    const std::size_t hi = std::min(n_items, lo + chunk);
    if (lo < hi) {
      pool.emplace_back([&, lo, hi]() { fn(lo, hi); });
    }
  }
}

// Scatter [q_count, nbf, nbf] -> three_center[nbf, nbf, naux] at column slice [q_start,
// q_start+q_count).
inline void scatter_slab_qmn_to_mnq(const double* slab_qmn, double* three_center_mnq,
                                    std::size_t nbf, std::size_t naux, std::size_t q_start,
                                    std::size_t q_count) {
  const std::size_t nbf_sq = nbf * nbf;
  run_host_parallel(nbf, [&](std::size_t mu_lo, std::size_t mu_hi) {
    constexpr std::size_t kTile = 64;
    for (std::size_t mu = mu_lo; mu < mu_hi; ++mu) {
      const std::size_t row_base = mu * nbf;
      for (std::size_t nu0 = 0; nu0 < nbf; nu0 += kTile) {
        const std::size_t nu_hi = std::min(nbf, nu0 + kTile);
        for (std::size_t nu = nu0; nu < nu_hi; ++nu) {
          const std::size_t mn = row_base + nu;
          double* dst = three_center_mnq + mn * naux + q_start;
          for (std::size_t q = 0; q < q_count; ++q) {
            dst[q] = slab_qmn[q * nbf_sq + mn];
          }
        }
      }
    }
  });
}

// Gather three_center_weights[nbf, nbf, naux] slice [q_start, q_start+q_count) -> [q_count, nbf,
// nbf].
inline void gather_slab_mnq_to_qmn(const double* three_center_mnq, double* slab_qmn,
                                   std::size_t nbf, std::size_t naux, std::size_t q_start,
                                   std::size_t q_count) {
  const std::size_t nbf_sq = nbf * nbf;
  run_host_parallel(nbf, [&](std::size_t mu_lo, std::size_t mu_hi) {
    constexpr std::size_t kTile = 64;
    for (std::size_t mu = mu_lo; mu < mu_hi; ++mu) {
      const std::size_t row_base = mu * nbf;
      for (std::size_t nu0 = 0; nu0 < nbf; nu0 += kTile) {
        const std::size_t nu_hi = std::min(nbf, nu0 + kTile);
        for (std::size_t nu = nu0; nu < nu_hi; ++nu) {
          const std::size_t mn = row_base + nu;
          const double* src = three_center_mnq + mn * naux + q_start;
          for (std::size_t q = 0; q < q_count; ++q) {
            slab_qmn[q * nbf_sq + mn] = src[q];
          }
        }
      }
    }
  });
}

template <bool Forward>
void run_metric_cuda(const PackedSystemData& p, cudaStream_t stream, int op,
                     const FittedSlater& fit, const double* metric_weights_in, double* metric_out,
                     double* grad_out) {
  const int n_aux_sh = p.n_aux_sh;
  const int n_pairs = n_aux_sh * (n_aux_sh + 1) / 2;
  std::vector<Index> pair_sa, pair_sc, pair_cart_off;
  pair_sa.reserve(n_pairs);
  pair_sc.reserve(n_pairs);
  pair_cart_off.reserve(n_pairs + 1);
  int cart_acc = 0;
  for (int i = 0; i < n_aux_sh; ++i) {
    const Index sa = p.n_orb_sh + i;
    const int na = cart_size(p.angular[sa]);
    for (int j = i; j < n_aux_sh; ++j) {
      const Index sc = p.n_orb_sh + j;
      pair_sa.push_back(sa);
      pair_sc.push_back(sc);
      pair_cart_off.push_back(cart_acc);
      cart_acc += na * cart_size(p.angular[sc]);
    }
  }
  pair_cart_off.push_back(cart_acc);

  const Size nprim = p.exponents.size();
  const Size pub_elems = Size(p.naux_pub) * p.naux_pub;
  ArenaLayout layout;
  const Size exp_pos = layout.take<double>(nprim);
  const Size rad_pos = layout.take<double>(nprim);
  const Size ctr_pos = layout.take<double>(Size(p.nshell) * 3);
  const Size tab_pos = layout.take<double>(kMaxTransformTableSize);
  const Size ang_pos = layout.take<Index>(p.nshell);
  const Size atm_pos = layout.take<Index>(Forward ? 0 : p.nshell);
  const Size prm_pos = layout.take<Index>(Size(p.nshell) + 1);
  const Size pof_pos = layout.take<Index>(p.nshell);
  const Size psa_pos = layout.take<Index>(n_pairs);
  const Size psc_pos = layout.take<Index>(n_pairs);
  const Size pco_pos = layout.take<Index>(Size(n_pairs) + 1);
  const Size cart_pos = layout.take<double>(cart_acc);
  const Size pub_pos = layout.take<double>(pub_elems);
  const Size nf_pos = layout.take<int>(1);
  const Size grd_pos = layout.take<double>(Forward ? 0 : Size(p.natoms) * 3);

  // Declare async D2H targets and device arena before the stream drain guard so
  // any thrown exception synchronizes the stream before buffers unwind.
  std::vector<double> g_tmp;
  if constexpr (!Forward) g_tmp.assign(static_cast<std::size_t>(p.natoms) * 3, 0.0);
  int nonfinite = 0;
  DeviceArena tmp_arena;
  unsigned char* const arena_ptr = thread_3c_cache().acquire_arena(tmp_arena, layout.length);
  runtime::CudaStreamDrainGuard stream_guard(stream, true);
  auto dbl = [&](Size pos) { return reinterpret_cast<double*>(arena_ptr + pos); };
  auto idx = [&](Size pos) { return reinterpret_cast<Index*>(arena_ptr + pos); };
  auto i32 = [&](Size pos) { return reinterpret_cast<int*>(arena_ptr + pos); };
  auto h2d = [&](void* dst, const void* src, Size bytes) {
    if (bytes > 0)
      check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), "h2d");
  };

  h2d(dbl(exp_pos), p.exponents.data(), nprim * sizeof(double));
  h2d(dbl(rad_pos), p.radial.data(), nprim * sizeof(double));
  h2d(dbl(ctr_pos), p.centers.data(), Size(p.nshell) * 3 * sizeof(double));
  h2d(dbl(tab_pos), p.aux_table.data(), kMaxTransformTableSize * sizeof(double));
  h2d(idx(ang_pos), p.angular.data(), Size(p.nshell) * sizeof(Index));
  if constexpr (!Forward) h2d(idx(atm_pos), p.atom.data(), Size(p.nshell) * sizeof(Index));
  h2d(idx(prm_pos), p.prim_offsets.data(), (Size(p.nshell) + 1) * sizeof(Index));
  h2d(idx(pof_pos), p.pub_offsets.data(), Size(p.nshell) * sizeof(Index));
  h2d(idx(psa_pos), pair_sa.data(), Size(n_pairs) * sizeof(Index));
  h2d(idx(psc_pos), pair_sc.data(), Size(n_pairs) * sizeof(Index));
  h2d(idx(pco_pos), pair_cart_off.data(), (Size(n_pairs) + 1) * sizeof(Index));
  check_cuda(cudaMemsetAsync(i32(nf_pos), 0, sizeof(int), stream), "memset(nf)");

  if constexpr (Forward) {
    k_cartesian_metric_blocks<<<static_cast<unsigned>(n_pairs), kShellThreads, 0, stream>>>(
        n_pairs, op, fit, idx(psa_pos), idx(psc_pos), idx(pco_pos), idx(ang_pos), idx(prm_pos),
        dbl(exp_pos), dbl(rad_pos), dbl(ctr_pos), dbl(cart_pos));
    k_metric_unpack<<<static_cast<unsigned>(n_pairs), kShellThreads, 0, stream>>>(
        n_pairs, p.naux_pub, p.aux_is_sph, idx(psa_pos), idx(psc_pos), idx(pco_pos), idx(ang_pos),
        idx(pof_pos), dbl(tab_pos), dbl(cart_pos), dbl(pub_pos), i32(nf_pos));
    check_cuda(cudaGetLastError(), "metric forward kernel");
    check_cuda(cudaMemcpyAsync(metric_out, dbl(pub_pos), pub_elems * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "d2h(metric)");
  } else {
    h2d(dbl(pub_pos), metric_weights_in, pub_elems * sizeof(double));
    check_cuda(cudaMemsetAsync(dbl(grd_pos), 0, Size(p.natoms) * 3 * sizeof(double), stream),
               "memset(grad)");
    k_metric_pack<<<static_cast<unsigned>(n_pairs), kShellThreads, 0, stream>>>(
        n_pairs, p.naux_pub, p.aux_is_sph, idx(psa_pos), idx(psc_pos), idx(pco_pos), idx(ang_pos),
        idx(pof_pos), dbl(tab_pos), dbl(pub_pos), dbl(cart_pos), i32(nf_pos));
    k_weighted_metric_blocks<<<static_cast<unsigned>(n_pairs), kShellThreads, 0, stream>>>(
        n_pairs, op, fit, idx(psa_pos), idx(psc_pos), idx(pco_pos), idx(ang_pos), idx(atm_pos),
        idx(prm_pos), dbl(exp_pos), dbl(rad_pos), dbl(ctr_pos), dbl(cart_pos), dbl(grd_pos));
    check_cuda(cudaGetLastError(), "metric weighted kernel");
    check_cuda(cudaMemcpyAsync(g_tmp.data(), dbl(grd_pos), g_tmp.size() * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "d2h(metric grad)");
    check_cuda(
        cudaMemcpyAsync(&nonfinite, i32(nf_pos), sizeof(int), cudaMemcpyDeviceToHost, stream),
        "d2h(nf)");
    check_cuda(cudaStreamSynchronize(stream), "sync(metric weighted)");
    stream_guard.disarm();
    if (nonfinite != 0) throw std::runtime_error("df_i_cuda: non-finite metric weights");
    for (std::size_t k = 0; k < g_tmp.size(); ++k) {
      if (!std::isfinite(g_tmp[k])) {
        throw std::runtime_error("df_i_cuda: non-finite metric nuclear derivative");
      }
      grad_out[k] += g_tmp[k];
    }
    return;
  }

  check_cuda(cudaMemcpyAsync(&nonfinite, i32(nf_pos), sizeof(int), cudaMemcpyDeviceToHost, stream),
             "d2h(nf)");
  check_cuda(cudaStreamSynchronize(stream), "sync(metric forward)");
  stream_guard.disarm();
  if (nonfinite != 0) throw std::runtime_error("df_i_cuda: non-finite metric integral");
}

template <bool Forward>
bool run_three_center_cuda(const PackedSystemData& p, cudaStream_t stream, int op,
                           const FittedSlater& fit, const double* three_center_weights_mnq,
                           double* three_center_out_mnq, double* grad_out) {
  const int n_orb_sh = p.n_orb_sh;
  const int n_aux_sh = p.n_aux_sh;
  const int n_orb_pairs = n_orb_sh * (n_orb_sh + 1) / 2;

  std::vector<Index> orb_cart_off(n_orb_sh + 1, 0);
  std::vector<Index> orb_cart_to_sh(p.norb_cart, 0);
  std::vector<Index> orb_cart_loc(p.norb_cart, 0);
  std::vector<Index> orb_pub_to_sh(p.norb_pub, 0);
  std::vector<Index> orb_pub_loc(p.norb_pub, 0);
  {
    int c_acc = 0, s_acc = 0;
    for (int s = 0; s < n_orb_sh; ++s) {
      orb_cart_off[s] = c_acc;
      const int nc = cart_size(p.angular[s]);
      const int mp = pub_size(p.angular[s], p.orb_is_sph);
      for (int c = 0; c < nc; ++c) {
        orb_cart_to_sh[c_acc + c] = s;
        orb_cart_loc[c_acc + c] = c;
      }
      for (int m = 0; m < mp; ++m) {
        orb_pub_to_sh[s_acc + m] = s;
        orb_pub_loc[s_acc + m] = m;
      }
      c_acc += nc;
      s_acc += mp;
    }
    orb_cart_off[n_orb_sh] = c_acc;
  }

  // Lower-triangle orbital shell pairs sa >= sb.
  std::vector<Index> pair_sa, pair_sb, pair_cart_off;
  pair_sa.reserve(n_orb_pairs);
  pair_sb.reserve(n_orb_pairs);
  pair_cart_off.reserve(n_orb_pairs + 1);
  Size n_pair_cart = 0;
  for (int sa = 0; sa < n_orb_sh; ++sa) {
    const int na = cart_size(p.angular[sa]);
    for (int sb = 0; sb <= sa; ++sb) {
      pair_sa.push_back(sa);
      pair_sb.push_back(sb);
      pair_cart_off.push_back(static_cast<Index>(n_pair_cart));
      n_pair_cart += static_cast<Size>(na) * cart_size(p.angular[sb]);
    }
  }
  pair_cart_off.push_back(static_cast<Index>(n_pair_cart));

  // Partition auxiliary shells into dynamic VRAM-bounded slabs whose combined
  // reusable arena footprint (max_q_slab * bytes_per_pub_q + max_c_slab * bytes_per_cart_q)
  // stays within `target_slab_bytes`. If any single auxiliary shell exceeds the budget,
  // return false so the caller falls back explicitly to the bounded CPU path.
  struct AuxSlab {
    int p0{0}, p1{0};
    int q_start{0}, q_count{0};
    int cart_count{0};
  };
  const Size target_slab_bytes = compute_target_slab_bytes();
  std::vector<AuxSlab> slabs;
  const Size bytes_per_pub_q =
      (Size(2) * p.norb_pub * p.norb_pub + Size(p.norb_pub) * p.norb_cart + n_pair_cart) *
      sizeof(double);
  const Size bytes_per_cart_q = n_pair_cart * sizeof(double);
  int max_q_slab = 0;
  int max_c_slab = 0;
  {
    int p0 = 0;
    while (p0 < n_aux_sh) {
      int p1 = p0;
      int q_cnt = 0;
      int c_cnt = 0;
      while (p1 < n_aux_sh) {
        const int lc = p.angular[n_orb_sh + p1];
        const int mc = pub_size(lc, p.aux_is_sph);
        const int nc = cart_size(lc);
        const int next_q = q_cnt + mc;
        const int next_c = c_cnt + nc;
        const int cand_max_q = std::max(max_q_slab, next_q);
        const int cand_max_c = std::max(max_c_slab, next_c);
        const Size combined_bytes =
            Size(cand_max_q) * bytes_per_pub_q + Size(cand_max_c) * bytes_per_cart_q;
        if (combined_bytes > target_slab_bytes) {
          if (p1 == p0) return false;
          break;
        }
        q_cnt = next_q;
        c_cnt = next_c;
        ++p1;
      }
      max_q_slab = std::max(max_q_slab, q_cnt);
      max_c_slab = std::max(max_c_slab, c_cnt);
      slabs.push_back({p0, p1, p.pub_offsets[n_orb_sh + p0], q_cnt, c_cnt});
      p0 = p1;
    }
  }

  const Size nprim = p.exponents.size();
  const Size pub_slot_elems = Size(max_q_slab) * p.norb_pub * p.norb_pub;
  const Size sac_slot_elems = Size(n_aux_sh) + 1;
  ArenaLayout layout;
  const Size exp_pos = layout.take<double>(nprim);
  const Size rad_pos = layout.take<double>(nprim);
  const Size ctr_pos = layout.take<double>(Size(p.nshell) * 3);
  const Size otab_pos = layout.take<double>(kMaxTransformTableSize);
  const Size atab_pos = layout.take<double>(kMaxTransformTableSize);
  const Size ang_pos = layout.take<Index>(p.nshell);
  const Size atm_pos = layout.take<Index>(Forward ? 0 : p.nshell);
  const Size prm_pos = layout.take<Index>(Size(p.nshell) + 1);
  const Size pof_pos = layout.take<Index>(p.nshell);
  const Size oco_pos = layout.take<Index>(Size(n_orb_sh) + 1);
  const Size ocs_pos = layout.take<Index>(p.norb_cart);
  const Size ocl_pos = layout.take<Index>(p.norb_cart);
  const Size ops_pos = layout.take<Index>(p.norb_pub);
  const Size opl_pos = layout.take<Index>(p.norb_pub);
  const Size psa_pos = layout.take<Index>(n_orb_pairs);
  const Size psb_pos = layout.take<Index>(n_orb_pairs);
  const Size pco_pos = layout.take<Index>(Size(n_orb_pairs) + 1);
  const Size sac_pos[2] = {layout.take<Index>(sac_slot_elems), layout.take<Index>(sac_slot_elems)};
  const Size cart_pos = layout.take<double>(Size(max_c_slab) * n_pair_cart);
  const Size m2_pos = layout.take<double>(Size(max_q_slab) * n_pair_cart);
  const Size m1_pos = layout.take<double>(Size(max_q_slab) * p.norb_pub * p.norb_cart);
  const Size pub_pos[2] = {layout.take<double>(pub_slot_elems),
                           layout.take<double>(pub_slot_elems)};
  const Size nf_pos = layout.take<int>(1);
  const Size grd_pos = layout.take<double>(Forward ? 0 : Size(p.natoms) * 3);

  auto& cache = thread_3c_cache();
  cudaStream_t copy_stream = cache.copy_stream;
  PinnedHostBuf<double> tmp_host[2];
  std::vector<double> g_tmp;
  if constexpr (!Forward) g_tmp.assign(static_cast<std::size_t>(p.natoms) * 3, 0.0);
  int nonfinite = 0;
  DeviceArena tmp_arena;
  unsigned char* const arena_ptr = cache.acquire_arena(tmp_arena, layout.length);
  runtime::CudaStreamDrainGuard stream_guard(stream, true);
  runtime::CudaStreamDrainGuard copy_stream_guard(copy_stream, true);
  auto dbl = [&](Size pos) { return reinterpret_cast<double*>(arena_ptr + pos); };
  auto idx = [&](Size pos) { return reinterpret_cast<Index*>(arena_ptr + pos); };
  auto i32 = [&](Size pos) { return reinterpret_cast<int*>(arena_ptr + pos); };
  auto h2d = [&](void* dst, const void* src, Size bytes) {
    if (bytes > 0)
      check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream), "h2d");
  };

  h2d(dbl(exp_pos), p.exponents.data(), nprim * sizeof(double));
  h2d(dbl(rad_pos), p.radial.data(), nprim * sizeof(double));
  h2d(dbl(ctr_pos), p.centers.data(), Size(p.nshell) * 3 * sizeof(double));
  h2d(dbl(otab_pos), p.orb_table.data(), kMaxTransformTableSize * sizeof(double));
  h2d(dbl(atab_pos), p.aux_table.data(), kMaxTransformTableSize * sizeof(double));
  h2d(idx(ang_pos), p.angular.data(), Size(p.nshell) * sizeof(Index));
  if constexpr (!Forward) h2d(idx(atm_pos), p.atom.data(), Size(p.nshell) * sizeof(Index));
  h2d(idx(prm_pos), p.prim_offsets.data(), (Size(p.nshell) + 1) * sizeof(Index));
  h2d(idx(pof_pos), p.pub_offsets.data(), Size(p.nshell) * sizeof(Index));
  h2d(idx(oco_pos), orb_cart_off.data(), (Size(n_orb_sh) + 1) * sizeof(Index));
  h2d(idx(ocs_pos), orb_cart_to_sh.data(), Size(p.norb_cart) * sizeof(Index));
  h2d(idx(ocl_pos), orb_cart_loc.data(), Size(p.norb_cart) * sizeof(Index));
  h2d(idx(ops_pos), orb_pub_to_sh.data(), Size(p.norb_pub) * sizeof(Index));
  h2d(idx(opl_pos), orb_pub_loc.data(), Size(p.norb_pub) * sizeof(Index));
  h2d(idx(psa_pos), pair_sa.data(), Size(n_orb_pairs) * sizeof(Index));
  h2d(idx(psb_pos), pair_sb.data(), Size(n_orb_pairs) * sizeof(Index));
  h2d(idx(pco_pos), pair_cart_off.data(), (Size(n_orb_pairs) + 1) * sizeof(Index));
  check_cuda(cudaMemsetAsync(i32(nf_pos), 0, sizeof(int), stream), "memset(nf)");
  if constexpr (!Forward) {
    check_cuda(cudaMemsetAsync(dbl(grd_pos), 0, Size(p.natoms) * 3 * sizeof(double), stream),
               "memset(grad)");
  }

  Index* const h_sac[2] = {cache.acquire_sac_host(0, sac_slot_elems),
                           cache.acquire_sac_host(1, sac_slot_elems)};
  double* const h_slab[2] = {cache.acquire_host_slab(0, tmp_host[0], pub_slot_elems),
                             cache.acquire_host_slab(1, tmp_host[1], pub_slot_elems)};

  {
    generativeqc::f12::F12ProfileScope prof_all(Forward ? "cuda_3c_forward_kernel"
                                                        : "cuda_3c_weighted_kernel");
    for (std::size_t s_idx = 0; s_idx < slabs.size(); ++s_idx) {
      const auto& slab = slabs[s_idx];
      const int slot = static_cast<int>(s_idx & 1U);
      const int n_slab_aux = slab.p1 - slab.p0;
      const int p0_shell = n_orb_sh + slab.p0;
      const Size slab_pub_elems = Size(slab.q_count) * p.norb_pub * p.norb_pub;

      if constexpr (Forward) {
        int run_c = 0;
        for (int s = 0; s < n_slab_aux; ++s) {
          h_sac[slot][s] = run_c;
          run_c += cart_size(p.angular[p0_shell + s]);
        }
        h_sac[slot][n_slab_aux] = run_c;
        check_cuda(
            cudaMemcpyAsync(idx(sac_pos[slot]), h_sac[slot], (Size(n_slab_aux) + 1) * sizeof(Index),
                            cudaMemcpyHostToDevice, stream),
            "h2d(sac)");

        dim3 grid_int(static_cast<unsigned>(n_orb_pairs), static_cast<unsigned>(n_slab_aux));
        k_cartesian_ao_slab_blocks<<<grid_int, kShellThreads, 0, stream>>>(
            p0_shell, n_orb_pairs, n_pair_cart, op, fit, idx(psa_pos), idx(psb_pos), idx(pco_pos),
            idx(sac_pos[slot]), idx(ang_pos), idx(prm_pos), dbl(exp_pos), dbl(rad_pos),
            dbl(ctr_pos), dbl(cart_pos));

        dim3 grid_c(static_cast<unsigned>((n_pair_cart + kFlatThreads - 1) / kFlatThreads),
                    static_cast<unsigned>(n_slab_aux));
        k_ao_unpack_c<<<grid_c, kFlatThreads, 0, stream>>>(
            p0_shell, n_slab_aux, slab.q_start, p.aux_is_sph, n_pair_cart, idx(ang_pos),
            idx(pof_pos), idx(sac_pos[slot]), dbl(atab_pos), dbl(cart_pos), dbl(m2_pos));

        dim3 grid_a(static_cast<unsigned>(n_orb_pairs), static_cast<unsigned>(slab.q_count));
        k_ao_unpack_a<<<grid_a, kShellThreads, 0, stream>>>(
            n_orb_pairs, slab.q_count, p.norb_pub, p.norb_cart, p.orb_is_sph, n_pair_cart,
            idx(psa_pos), idx(psb_pos), idx(pco_pos), idx(ang_pos), idx(pof_pos), idx(oco_pos),
            dbl(otab_pos), dbl(m2_pos), dbl(m1_pos));

        const unsigned grid_b =
            static_cast<unsigned>((slab_pub_elems + kFlatThreads - 1) / kFlatThreads);
        k_ao_unpack_b<<<grid_b, kFlatThreads, 0, stream>>>(
            slab.q_count, p.norb_pub, p.norb_cart, p.orb_is_sph, idx(ang_pos), idx(ops_pos),
            idx(opl_pos), idx(oco_pos), dbl(otab_pos), dbl(m1_pos), dbl(pub_pos[slot]),
            i32(nf_pos));
        check_cuda(cudaGetLastError(), "3c forward kernels");
        check_cuda(cudaEventRecord(cache.ev_compute[slot], stream), "record(3c fwd compute)");

        check_cuda(cudaStreamWaitEvent(copy_stream, cache.ev_compute[slot], 0),
                   "wait(3c fwd copy)");
        check_cuda(
            cudaMemcpyAsync(h_slab[slot], dbl(pub_pos[slot]), slab_pub_elems * sizeof(double),
                            cudaMemcpyDeviceToHost, copy_stream),
            "d2h(3c slab)");
        check_cuda(cudaEventRecord(cache.ev_copy[slot], copy_stream), "record(3c fwd d2h)");

        if (s_idx >= 1) {
          const int prev_slot = static_cast<int>((s_idx - 1) & 1U);
          const auto& prev_slab = slabs[s_idx - 1];
          check_cuda(cudaEventSynchronize(cache.ev_copy[prev_slot]), "sync(3c fwd prev d2h)");
          scatter_slab_qmn_to_mnq(
              h_slab[prev_slot], three_center_out_mnq, static_cast<std::size_t>(p.norb_pub),
              static_cast<std::size_t>(p.naux_pub), static_cast<std::size_t>(prev_slab.q_start),
              static_cast<std::size_t>(prev_slab.q_count));
        }
      } else {
        if (s_idx >= 2) {
          check_cuda(cudaEventSynchronize(cache.ev_copy[slot]), "sync(3c wgt host reuse)");
        }
        int run_c = 0;
        for (int s = 0; s < n_slab_aux; ++s) {
          h_sac[slot][s] = run_c;
          run_c += cart_size(p.angular[p0_shell + s]);
        }
        h_sac[slot][n_slab_aux] = run_c;

        gather_slab_mnq_to_qmn(
            three_center_weights_mnq, h_slab[slot], static_cast<std::size_t>(p.norb_pub),
            static_cast<std::size_t>(p.naux_pub), static_cast<std::size_t>(slab.q_start),
            static_cast<std::size_t>(slab.q_count));

        if (s_idx >= 2) {
          check_cuda(cudaStreamWaitEvent(copy_stream, cache.ev_compute[slot], 0),
                     "wait(3c wgt dev reuse)");
        }
        check_cuda(
            cudaMemcpyAsync(idx(sac_pos[slot]), h_sac[slot], (Size(n_slab_aux) + 1) * sizeof(Index),
                            cudaMemcpyHostToDevice, copy_stream),
            "h2d(sac wgt)");
        check_cuda(
            cudaMemcpyAsync(dbl(pub_pos[slot]), h_slab[slot], slab_pub_elems * sizeof(double),
                            cudaMemcpyHostToDevice, copy_stream),
            "h2d(3c weights slab)");
        check_cuda(cudaEventRecord(cache.ev_copy[slot], copy_stream), "record(3c wgt h2d)");

        check_cuda(cudaStreamWaitEvent(stream, cache.ev_copy[slot], 0), "wait(3c wgt compute)");
        const Size b_elems = Size(slab.q_count) * p.norb_pub * p.norb_cart;
        const unsigned grid_b = static_cast<unsigned>((b_elems + kFlatThreads - 1) / kFlatThreads);
        k_ao_pack_b<<<grid_b, kFlatThreads, 0, stream>>>(
            slab.q_count, p.norb_pub, p.norb_cart, p.orb_is_sph, idx(ang_pos), idx(pof_pos),
            idx(ops_pos), idx(ocs_pos), idx(ocl_pos), dbl(otab_pos), dbl(pub_pos[slot]),
            dbl(m1_pos), i32(nf_pos));

        dim3 grid_a(static_cast<unsigned>(n_orb_pairs), static_cast<unsigned>(slab.q_count));
        k_ao_pack_a<<<grid_a, kShellThreads, 0, stream>>>(
            n_orb_pairs, slab.q_count, p.norb_pub, p.norb_cart, p.orb_is_sph, n_pair_cart,
            idx(psa_pos), idx(psb_pos), idx(pco_pos), idx(ang_pos), idx(pof_pos), idx(oco_pos),
            dbl(otab_pos), dbl(m1_pos), dbl(m2_pos));

        dim3 grid_c(static_cast<unsigned>((n_pair_cart + kFlatThreads - 1) / kFlatThreads),
                    static_cast<unsigned>(n_slab_aux));
        k_ao_pack_c<<<grid_c, kFlatThreads, 0, stream>>>(
            p0_shell, n_slab_aux, slab.q_start, p.aux_is_sph, n_pair_cart, idx(ang_pos),
            idx(pof_pos), idx(sac_pos[slot]), dbl(atab_pos), dbl(m2_pos), dbl(cart_pos));

        dim3 grid_int(static_cast<unsigned>(n_orb_pairs), static_cast<unsigned>(n_slab_aux));
        k_weighted_ao_slab_blocks<<<grid_int, kShellThreads, 0, stream>>>(
            p0_shell, n_orb_pairs, n_pair_cart, op, fit, idx(psa_pos), idx(psb_pos), idx(pco_pos),
            idx(sac_pos[slot]), idx(ang_pos), idx(atm_pos), idx(prm_pos), dbl(exp_pos),
            dbl(rad_pos), dbl(ctr_pos), dbl(cart_pos), dbl(grd_pos));
        check_cuda(cudaGetLastError(), "3c weighted kernels");
        check_cuda(cudaEventRecord(cache.ev_compute[slot], stream), "record(3c wgt compute)");
      }
    }

    if constexpr (Forward) {
      if (!slabs.empty()) {
        const int last_slot = static_cast<int>((slabs.size() - 1) & 1U);
        const auto& last_slab = slabs.back();
        check_cuda(cudaEventSynchronize(cache.ev_copy[last_slot]), "sync(3c fwd last d2h)");
        scatter_slab_qmn_to_mnq(
            h_slab[last_slot], three_center_out_mnq, static_cast<std::size_t>(p.norb_pub),
            static_cast<std::size_t>(p.naux_pub), static_cast<std::size_t>(last_slab.q_start),
            static_cast<std::size_t>(last_slab.q_count));
      }
    } else {
      check_cuda(cudaStreamSynchronize(copy_stream), "sync(3c wgt copy final)");
      if (generativeqc::f12::F12Profiler::enabled()) {
        check_cuda(cudaStreamSynchronize(stream), "sync(3c wgt prof)");
      }
    }
  }

  runtime::CudaAsyncCopyScope final_d2h(stream);
  final_d2h.copy_d2h_scalar(nonfinite, i32(nf_pos));
  if constexpr (!Forward) {
    final_d2h.copy_d2h(g_tmp.data(), dbl(grd_pos), g_tmp.size());
    final_d2h.sync();
    stream_guard.disarm();
    copy_stream_guard.disarm();
    if (nonfinite != 0) throw std::runtime_error("df_i_cuda: non-finite 3c weights");
    for (std::size_t k = 0; k < g_tmp.size(); ++k) {
      if (!std::isfinite(g_tmp[k])) {
        throw std::runtime_error("df_i_cuda: non-finite 3c nuclear derivative");
      }
      grad_out[k] += g_tmp[k];
    }
  } else {
    final_d2h.sync();
    stream_guard.disarm();
    copy_stream_guard.disarm();
    if (nonfinite != 0) throw std::runtime_error("df_i_cuda: non-finite 3c integral");
  }
  return true;
}

inline DensityFittingIntegralData execute_forward_impl(int device_id,
                                                       const core::System& orbital_system,
                                                       const core::System& auxiliary_system, int op,
                                                       const FittedSlater& fit, bool compute_metric,
                                                       bool compute_three_center) {
  const PackedSystemData p = pack_systems(orbital_system, auxiliary_system);
  DensityFittingIntegralData out;
  out.nbf = static_cast<std::size_t>(p.norb_pub);
  out.naux = static_cast<std::size_t>(p.naux_pub);
  out.ncoord = 0;
  if (compute_metric) out.metric.assign(out.naux * out.naux, 0.0);
  if (compute_three_center) out.three_center.assign(out.nbf * out.nbf * out.naux, 0.0);
  if (!compute_metric && !compute_three_center) return out;

  bool three_center_ran_on_cuda = !compute_three_center;
  {
    runtime::CudaDeviceScope dev_scope(device_id);
    auto& cache = thread_3c_cache();
    cache.ensure_device(device_id);
    if (compute_metric) {
      run_metric_cuda<true>(p, cache.compute_stream, op, fit, nullptr, out.metric.data(), nullptr);
    }
    if (compute_three_center) {
      three_center_ran_on_cuda = run_three_center_cuda<true>(
          p, cache.compute_stream, op, fit, nullptr, out.three_center.data(), nullptr);
    }
  }
  if (!three_center_ran_on_cuda) {
    // Explicit bounded fallback when a single auxiliary shell exceeds the VRAM slab budget.
    // Release the unused pre-allocated output tensor first so host RAM is not held twice.
    std::vector<double>().swap(out.three_center);
#ifdef GQC_DF_I_OPERATOR_COULOMB
    auto cpu_data = build_density_fitting_integrals(orbital_system, auxiliary_system, false, 0.0);
#else
    auto cpu_data = build_f12_density_fitting_integrals(
        orbital_system, auxiliary_system, static_cast<GeminalProduct>(op), fit, fit, false);
#endif
    out.three_center = std::move(cpu_data.three_center);
  }
  return out;
}

inline std::vector<double> execute_weighted_impl(int device_id, const core::System& orbital_system,
                                                 const core::System& auxiliary_system, int op,
                                                 const FittedSlater& fit,
                                                 std::span<const double> metric_weights,
                                                 std::span<const double> three_center_weights) {
  const PackedSystemData p = pack_systems(orbital_system, auxiliary_system);
  const std::size_t nbf = static_cast<std::size_t>(p.norb_pub);
  const std::size_t naux = static_cast<std::size_t>(p.naux_pub);
  if (!metric_weights.empty() && metric_weights.size() != naux * naux) {
    throw std::invalid_argument("df_i_cuda: metric_weights size mismatch");
  }
  if (!three_center_weights.empty() && three_center_weights.size() != nbf * nbf * naux) {
    throw std::invalid_argument("df_i_cuda: three_center_weights size mismatch");
  }

  std::vector<double> grad(static_cast<std::size_t>(p.natoms) * 3, 0.0);
  if (metric_weights.empty() && three_center_weights.empty()) return grad;

  bool three_center_ran_on_cuda = three_center_weights.empty();
  {
    runtime::CudaDeviceScope dev_scope(device_id);
    auto& cache = thread_3c_cache();
    cache.ensure_device(device_id);
    if (!metric_weights.empty()) {
      run_metric_cuda<false>(p, cache.compute_stream, op, fit, metric_weights.data(), nullptr,
                             grad.data());
    }
    if (!three_center_weights.empty()) {
      three_center_ran_on_cuda = run_three_center_cuda<false>(
          p, cache.compute_stream, op, fit, three_center_weights.data(), nullptr, grad.data());
    }
  }
  if (!three_center_ran_on_cuda) {
    // Explicit bounded fallback when a single auxiliary shell exceeds the VRAM slab budget.
#ifdef GQC_DF_I_OPERATOR_COULOMB
    const std::vector<double> zero_metric_weights(naux * naux, 0.0);
    const std::vector<double> cpu_grad = contract_weighted_density_fitting_derivative(
        orbital_system, auxiliary_system, zero_metric_weights, three_center_weights);
#else
    const std::vector<double> cpu_grad = contract_weighted_f12_density_fitting_derivative(
        orbital_system, auxiliary_system, static_cast<GeminalProduct>(op), fit, fit, {},
        three_center_weights);
#endif
    for (std::size_t k = 0; k < grad.size(); ++k) grad[k] += cpu_grad[k];
  }
  return grad;
}

}  // namespace
}  // namespace generativeqc::integrals

#endif  // GENERATIVEQC_INTEGRALS_DF_I_SHELL_ADAPTER_CUH
