// Native C++17 / WebAssembly resident runtime helpers for TensorIR CPU AOT artifacts.
//
// Owns aligned arena allocation, finite/domain/quotient scalar diagnostics,
// row-major GEMM dispatch (Eigen SIMD when GENERATIVEQC_CPU_RESIDENT_USE_EIGEN
// is defined, with a portable C++17 scalar fallback), and external weight-blob
// loading. Generated code owns the exact tensor offsets, shapes, and schedule.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef GENERATIVEQC_CPU_RESIDENT_USE_EIGEN
#include <Eigen/Core>
#endif

namespace generativeqc_tensor_cpu_resident {

// 16-byte-aligned storage blocks guarantee safe SIMD128 (wasm32) and native
// vector alignment even when the arena holds mixed float32/float64/int64 slots.
struct alignas(16) AlignedBlock {
  unsigned char bytes[16];
};

struct BlobCopy {
  std::size_t arena_offset;
  std::size_t blob_offset;
  std::size_t nbytes;
};

struct ResidentContext {
  std::vector<AlignedBlock> arena_storage;
  bool weights_loaded = false;
  int last_error = 0;

  explicit ResidentContext(std::size_t arena_bytes) : arena_storage((arena_bytes + 15ULL) / 16ULL) {
    if (!arena_storage.empty()) {
      std::memset(arena_storage.data(), 0, arena_storage.size() * sizeof(AlignedBlock));
    }
  }

  unsigned char* arena() noexcept { return reinterpret_cast<unsigned char*>(arena_storage.data()); }

  const unsigned char* arena() const noexcept {
    return reinterpret_cast<const unsigned char*>(arena_storage.data());
  }
};

// Bitwise IEEE-754 exponent checks avoid libc calls and float->double promotion
// inside hot inner loops while catching every NaN and +/-Inf identically.
inline float check_finite(float x, int* error, int step) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7f800000u) == 0x7f800000u) {
    if (*error == 0) *error = step + 1;
    return 0.0f;
  }
  return x;
}

inline double check_finite(double x, int* error, int step) noexcept {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &x, sizeof(bits));
  if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL) {
    if (*error == 0) *error = step + 1;
    return 0.0;
  }
  return x;
}

template <class T>
inline T safe_quotient(T num, T den, int* error, int step) noexcept {
  if (den == static_cast<T>(0)) {
    if (*error == 0) *error = -(step + 1);
    return static_cast<T>(0);
  }
  return check_finite(num / den, error, step);
}

// Range-safe evaluation of (a * b - c * d) / (e * f) using frexp/ldexp/fma,
// matching TensorIR's scaled_bilinear arithmetic contract.
template <class T>
inline T scaled_bilinear(T a, T b, T c, T d, T e, T f, int* error, int step) noexcept {
  if (e == static_cast<T>(0) || f == static_cast<T>(0)) {
    if (*error == 0) *error = -(step + 1);
    return static_cast<T>(0);
  }
  int ea = 0, eb = 0, ec = 0, ed = 0, ee = 0, ef = 0;
  const T ma = std::frexp(a, &ea), mb = std::frexp(b, &eb);
  const T mc = std::frexp(c, &ec), md = std::frexp(d, &ed);
  const T me = std::frexp(e, &ee), mf = std::frexp(f, &ef);
  T p = ma * mb, pe = std::fma(ma, mb, -p);
  T q = mc * md, qe = std::fma(mc, md, -q);
  const int ep = ea + eb, eq = ec + ed;
  const int ex = (p == static_cast<T>(0)) ? eq : ((q == static_cast<T>(0)) ? ep : std::max(ep, eq));
  constexpr int limit = sizeof(T) == 4 ? 52 : 110;
  const int dp = ep - ex, dq = eq - ex;
  if (dp < -limit) {
    p = static_cast<T>(0);
    pe = static_cast<T>(0);
  } else {
    p = std::ldexp(p, dp);
    pe = std::ldexp(pe, dp);
  }
  if (dq < -limit) {
    q = static_cast<T>(0);
    qe = static_cast<T>(0);
  } else {
    q = std::ldexp(q, dq);
    qe = std::ldexp(qe, dq);
  }
  const T diff = p - q;
  const T tail = diff - p;
  const T err = (p - (diff - tail)) - (q + tail);
  const T num = diff + ((pe - qe) + err);
  return check_finite(std::ldexp(num / (me * mf), ex - ee - ef), error, step);
}

template <class T>
inline void validate_real_span(const unsigned char* arena, std::size_t offset, std::size_t count,
                               int* error, int step) noexcept {
  const auto* values = reinterpret_cast<const T*>(arena + offset);
  for (std::size_t z = 0; z < count; ++z) {
    check_finite(values[z], error, step);
  }
}

inline void validate_bool_span(const unsigned char* arena, std::size_t offset, std::size_t count,
                               int* error, int step) noexcept {
  const unsigned char* values = arena + offset;
  for (std::size_t z = 0; z < count; ++z) {
    if (values[z] > 1) {
      if (*error == 0) *error = step + 1;
    }
  }
}

template <class T, bool TransA, bool TransB>
inline void gemm_rowmajor(const T* A, const T* B, T* C, std::int64_t batch, std::int64_t m,
                          std::int64_t n, std::int64_t k, T alpha, int* error, int step) noexcept {
#ifdef GENERATIVEQC_CPU_RESIDENT_USE_EIGEN
  using MatRM = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using ConstMap = Eigen::Map<const MatRM>;
  using MutMap = Eigen::Map<MatRM>;
  const std::int64_t stride_a = m * k;
  const std::int64_t stride_b = k * n;
  const std::int64_t stride_c = m * n;
  for (std::int64_t b = 0; b < batch; ++b) {
    MutMap cm(C + b * stride_c, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n));
    if constexpr (!TransA && !TransB) {
      ConstMap am(A + b * stride_a, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(k));
      ConstMap bm(B + b * stride_b, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(n));
      cm.noalias() = alpha * (am * bm);
    } else if constexpr (!TransA && TransB) {
      ConstMap am(A + b * stride_a, static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(k));
      ConstMap bm(B + b * stride_b, static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
      cm.noalias() = alpha * (am * bm.transpose());
    } else if constexpr (TransA && !TransB) {
      ConstMap am(A + b * stride_a, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(m));
      ConstMap bm(B + b * stride_b, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(n));
      cm.noalias() = alpha * (am.transpose() * bm);
    } else {
      ConstMap am(A + b * stride_a, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(m));
      ConstMap bm(B + b * stride_b, static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
      cm.noalias() = alpha * (am.transpose() * bm.transpose());
    }
  }
#else
  const std::int64_t stride_a = m * k;
  const std::int64_t stride_b = k * n;
  const std::int64_t stride_c = m * n;
  for (std::int64_t b = 0; b < batch; ++b) {
    const T* ab = A + b * stride_a;
    const T* bb = B + b * stride_b;
    T* cb = C + b * stride_c;
    for (std::int64_t i = 0; i < m; ++i) {
      for (std::int64_t j = 0; j < n; ++j) {
        T acc = static_cast<T>(0);
        for (std::int64_t l = 0; l < k; ++l) {
          const T av = TransA ? ab[l * m + i] : ab[i * k + l];
          const T bv = TransB ? bb[j * k + l] : bb[l * n + j];
          acc += av * bv;
        }
        cb[i * n + j] = alpha * acc;
      }
    }
  }
#endif
  const std::int64_t total = batch * m * n;
  for (std::int64_t idx = 0; idx < total; ++idx) {
    check_finite(C[idx], error, step);
  }
}

inline int load_blob(ResidentContext* ctx, const unsigned char* blob, std::size_t nbytes,
                     std::size_t expected_bytes, const BlobCopy* copies,
                     std::size_t copy_count) noexcept {
  if (!ctx || nbytes != expected_bytes || (nbytes > 0 && !blob)) return -1;
  for (std::size_t i = 0; i < copy_count; ++i) {
    const auto& c = copies[i];
    if (c.nbytes > 0) {
      std::memcpy(ctx->arena() + c.arena_offset, blob + c.blob_offset, c.nbytes);
    }
  }
  ctx->weights_loaded = true;
  return 0;
}

}  // namespace generativeqc_tensor_cpu_resident
