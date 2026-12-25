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
#include <limits>
#include <new>
#include <vector>

#ifdef GENERATIVEQC_CPU_RESIDENT_THREADS
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#endif

#ifdef GENERATIVEQC_CPU_RESIDENT_USE_EIGEN
#include <Eigen/Core>
#endif

namespace generativeqc_tensor_cpu_resident {

#ifdef GENERATIVEQC_CPU_RESIDENT_THREADS
// Persistent lightweight thread pool for WASM-MT / native multi-threaded MLIP
// execution. Amortizes worker startup across evaluations and keeps dispatch
// overhead to tens of microseconds while preventing nested oversubscription.
class ResidentThreadPool {
 public:
  static ResidentThreadPool& instance() {
    static ResidentThreadPool pool;
    return pool;
  }

  unsigned thread_count() const noexcept { return static_cast<unsigned>(workers_.size() + 1u); }

  template <class Fn>
  void parallel_for(std::int64_t total, std::int64_t grain, Fn&& fn) noexcept {
    const unsigned nthreads = thread_count();
    if (total <= grain || nthreads <= 1u || in_worker_) {
      fn(0, total);
      return;
    }
    const std::int64_t max_chunks = std::max<std::int64_t>(1, (total + grain - 1) / grain);
    const unsigned active = static_cast<unsigned>(std::min<std::int64_t>(nthreads, max_chunks));
    if (active <= 1u) {
      fn(0, total);
      return;
    }
    // Serialize external host callers non-blockingly (mirroring PersistentPool::is_busy):
    // if another host thread currently owns the singleton worker team, run inline
    // instead of clobbering task_/remaining_/generation_ or oversubscribing threads.
    std::unique_lock<std::mutex> dispatch_lock(dispatch_mu_, std::try_to_lock);
    if (!dispatch_lock.owns_lock()) {
      fn(0, total);
      return;
    }
    std::function<void(std::int64_t, std::int64_t)> task = [&fn](std::int64_t a, std::int64_t b) {
      fn(a, b);
    };
    {
      std::unique_lock<std::mutex> lock(mu_);
      task_ = &task;
      total_ = total;
      active_ = active;
      remaining_.store(active - 1u, std::memory_order_release);
      ++generation_;
    }
    cv_start_.notify_all();
    // Calling thread executes chunk 0 while worker threads execute chunks 1..active-1.
    const std::int64_t c0 = 0;
    const std::int64_t c1 = total / active;
    if (c1 > c0) fn(c0, c1);
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_done_.wait(lock, [&] { return remaining_.load(std::memory_order_acquire) == 0u; });
      task_ = nullptr;
    }
  }

 private:
#ifndef GENERATIVEQC_CPU_RESIDENT_MAX_THREADS
#define GENERATIVEQC_CPU_RESIDENT_MAX_THREADS 8u
#endif

  ResidentThreadPool() {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0u) hw = 4u;
    const unsigned cap =
        std::max<unsigned>(1u, static_cast<unsigned>(GENERATIVEQC_CPU_RESIDENT_MAX_THREADS));
    const unsigned target = std::min<unsigned>(cap, hw);
    workers_.reserve(target > 1u ? target - 1u : 0u);
    for (unsigned wid = 1u; wid < target; ++wid) {
      workers_.emplace_back([this, wid] { worker_loop(wid); });
    }
  }

  ~ResidentThreadPool() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
      ++generation_;
    }
    cv_start_.notify_all();
    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
  }

  void worker_loop(unsigned wid) noexcept {
    in_worker_ = true;
    std::uint64_t seen = 0;
    for (;;) {
      std::function<void(std::int64_t, std::int64_t)>* task = nullptr;
      std::int64_t total = 0;
      unsigned active = 0;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_start_.wait(lock, [&] { return generation_ != seen || stop_; });
        if (stop_) return;
        seen = generation_;
        task = task_;
        total = total_;
        active = active_;
      }
      if (task && wid < active) {
        const std::int64_t begin = (total * wid) / active;
        const std::int64_t end = (total * (wid + 1u)) / active;
        if (end > begin) (*task)(begin, end);
        if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
          std::lock_guard<std::mutex> lock(mu_);
          cv_done_.notify_one();
        }
      }
    }
  }

  static inline thread_local bool in_worker_ = false;
  std::mutex dispatch_mu_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;
  std::function<void(std::int64_t, std::int64_t)>* task_ = nullptr;
  std::int64_t total_ = 0;
  unsigned active_ = 0;
  std::atomic<unsigned> remaining_{0};
  std::uint64_t generation_ = 0;
  bool stop_ = false;
};

inline unsigned resident_thread_count() noexcept {
  return ResidentThreadPool::instance().thread_count();
}

inline void record_parallel_error(int* error, int local_err) noexcept {
  if (!local_err || !error) return;
  static std::mutex err_mu;
  std::lock_guard<std::mutex> lock(err_mu);
  if (*error == 0) *error = local_err;
}

template <class Fn>
inline void run_indexed_loop(std::int64_t total, int* error, Fn&& body) noexcept {
  // Amortize Emscripten pthread futex wakeup (~50-150 us) by staying serial on
  // small elementwise tensors (e.g. <= 10-atom molecules).
  ResidentThreadPool::instance().parallel_for(total, 16384, [&](std::int64_t z0, std::int64_t z1) {
    int local_err = 0;
    for (std::int64_t z = z0; z < z1; ++z) {
      body(z, &local_err);
    }
    if (local_err) record_parallel_error(error, local_err);
  });
}
#else
inline unsigned resident_thread_count() noexcept { return 1u; }

template <class Fn>
inline void run_indexed_loop(std::int64_t total, int* error, Fn&& body) noexcept {
  for (std::int64_t z = 0; z < total; ++z) {
    body(z, error);
  }
}
#endif

struct BlobCopy {
  std::size_t arena_offset;
  std::size_t blob_offset;
  std::size_t nbytes;
};

struct BlobCopyEx {
  std::size_t arena_offset;
  std::size_t blob_offset;
  std::size_t blob_nbytes;
  // When true, blob_nbytes holds IEEE-754 binary16 values expanded into
  // float32 in the arena (arena_nbytes = 2 * blob_nbytes).
  bool fp16_to_fp32;
};

// Exact IEEE-754 binary16 -> binary32 conversion (normal, subnormal, zero, Inf/NaN).
inline float fp16_to_fp32(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = static_cast<std::uint32_t>((h >> 10) & 0x1fu);
  const std::uint32_t frac = static_cast<std::uint32_t>(h & 0x03ffu);
  std::uint32_t bits = 0u;
  if (exp == 0u) {
    if (frac == 0u) {
      bits = sign;
    } else {
      // Subnormal binary16 -> normalized binary32.
      std::uint32_t m = frac;
      int e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03ffu;
      bits = sign | (static_cast<std::uint32_t>(e + 127) << 23) | (m << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7f800000u | (frac << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (frac << 13);
  }
  float out = 0.0f;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// Byte-safe typed element loads/stores preserve object-lifetime and aliasing
// rules on raw arena byte storage, matching src/tensor/cpu_runtime.hpp.
template <class T>
inline T load_elem(const unsigned char* arena, std::size_t byte_offset,
                   std::size_t index = 0) noexcept {
  T value{};
  std::memcpy(&value, arena + byte_offset + index * sizeof(T), sizeof(T));
  return value;
}

template <class T>
inline void store_elem(unsigned char* arena, std::size_t byte_offset, std::size_t index,
                       T value) noexcept {
  std::memcpy(arena + byte_offset + index * sizeof(T), &value, sizeof(T));
}

// Single contiguous 16-byte-aligned byte storage for SIMD128 (wasm32) and
// native vector alignment across mixed float32/float64/int64 arena slots.
struct ResidentContext {
  unsigned char* arena_ptr = nullptr;
  std::size_t arena_alloc_bytes = 0;
  bool weights_loaded = false;
  int last_error = 0;

  explicit ResidentContext(std::size_t arena_bytes) {
    if (arena_bytes > 0) {
      const std::size_t rem = arena_bytes % 16u;
      const std::size_t pad = rem == 0u ? 0u : (16u - rem);
      arena_alloc_bytes = (arena_bytes <= std::numeric_limits<std::size_t>::max() - pad)
                              ? (arena_bytes + pad)
                              : arena_bytes;
      arena_ptr =
          static_cast<unsigned char*>(::operator new(arena_alloc_bytes, std::align_val_t{16}));
      std::memset(arena_ptr, 0, arena_alloc_bytes);
    }
  }

  ~ResidentContext() {
    if (arena_ptr) {
      ::operator delete(arena_ptr, std::align_val_t{16});
    }
  }

  ResidentContext(const ResidentContext&) = delete;
  ResidentContext& operator=(const ResidentContext&) = delete;

  unsigned char* arena() noexcept { return arena_ptr; }

  const unsigned char* arena() const noexcept { return arena_ptr; }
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
  for (std::size_t z = 0; z < count; ++z) {
    check_finite(load_elem<T>(arena, offset, z), error, step);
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

#ifdef GENERATIVEQC_CPU_RESIDENT_USE_EIGEN
// Implicitly start lifetime of a T[count] array in aligned raw byte storage
// (C++17 + DR P0593) while preserving exact element bit patterns.
template <class T>
inline T* start_typed_array(unsigned char* arena, std::size_t offset, std::size_t count) noexcept {
  void* dst = static_cast<void*>(arena + offset);
  if (count > 0) {
    std::memmove(dst, dst, count * sizeof(T));
  }
  return std::launder(static_cast<T*>(dst));
}
#endif

template <class T, bool TransA, bool TransB>
inline void gemm_rowmajor_ptrs(unsigned char* arena_a, std::size_t off_a, unsigned char* arena_b,
                               std::size_t off_b, unsigned char* arena_c, std::size_t off_c,
                               std::int64_t batch, std::int64_t m, std::int64_t n, std::int64_t k,
                               T alpha, int* error, int step) noexcept {
  const std::int64_t stride_a = m * k;
  const std::int64_t stride_b = k * n;
  const std::int64_t stride_c = m * n;
  const std::int64_t total = batch * stride_c;
  if (total == 0) return;
#ifdef GENERATIVEQC_CPU_RESIDENT_USE_EIGEN
  using MatRM = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
  using ConstMap = Eigen::Map<const MatRM>;
  using MutMap = Eigen::Map<MatRM>;
  const T* A = start_typed_array<T>(arena_a, off_a, static_cast<std::size_t>(batch * stride_a));
  const T* B = start_typed_array<T>(arena_b, off_b, static_cast<std::size_t>(batch * stride_b));
  T* C = ::new (static_cast<void*>(arena_c + off_c)) T[static_cast<std::size_t>(total)];
  const auto run_batch_item = [&](std::int64_t b, std::int64_t m0, std::int64_t m1) {
    const std::int64_t m_len = m1 - m0;
    if (m_len <= 0) return;
    MutMap cm(C + b * stride_c + m0 * n, static_cast<Eigen::Index>(m_len),
              static_cast<Eigen::Index>(n));
    if (k == 0) {
      cm.setZero();
      return;
    }
    if constexpr (!TransA && !TransB) {
      ConstMap am(A + b * stride_a + m0 * k, static_cast<Eigen::Index>(m_len),
                  static_cast<Eigen::Index>(k));
      ConstMap bm(B + b * stride_b, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(n));
      cm.noalias() = alpha * (am * bm);
    } else if constexpr (!TransA && TransB) {
      ConstMap am(A + b * stride_a + m0 * k, static_cast<Eigen::Index>(m_len),
                  static_cast<Eigen::Index>(k));
      ConstMap bm(B + b * stride_b, static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
      cm.noalias() = alpha * (am * bm.transpose());
    } else if constexpr (TransA && !TransB) {
      ConstMap am(A + b * stride_a, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(m));
      ConstMap bm(B + b * stride_b, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(n));
      cm.noalias() =
          alpha * (am.middleCols(static_cast<Eigen::Index>(m0), static_cast<Eigen::Index>(m_len))
                       .transpose() *
                   bm);
    } else {
      ConstMap am(A + b * stride_a, static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(m));
      ConstMap bm(B + b * stride_b, static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(k));
      cm.noalias() =
          alpha * (am.middleCols(static_cast<Eigen::Index>(m0), static_cast<Eigen::Index>(m_len))
                       .transpose() *
                   bm.transpose());
    }
  };
#ifdef GENERATIVEQC_CPU_RESIDENT_THREADS
  // Threshold on multiply-accumulate count (m*n*k) so small-molecule GEMMs stay
  // single-threaded without paying Emscripten pthread futex wakeup latency.
  const std::int64_t macs = batch * m * n * k;
  if (batch > 1 && macs >= 131072) {
    ResidentThreadPool::instance().parallel_for(batch, 1, [&](std::int64_t b0, std::int64_t b1) {
      for (std::int64_t b = b0; b < b1; ++b) run_batch_item(b, 0, m);
    });
  } else if (batch == 1 && m >= 16 && macs >= 524288) {
    ResidentThreadPool::instance().parallel_for(
        m, 8, [&](std::int64_t m0, std::int64_t m1) { run_batch_item(0, m0, m1); });
  } else {
    for (std::int64_t b = 0; b < batch; ++b) run_batch_item(b, 0, m);
  }
#else
  for (std::int64_t b = 0; b < batch; ++b) run_batch_item(b, 0, m);
#endif
  for (std::int64_t idx = 0; idx < total; ++idx) {
    check_finite(C[idx], error, step);
  }
#else
  for (std::int64_t b = 0; b < batch; ++b) {
    const std::size_t ab_base = static_cast<std::size_t>(b * stride_a);
    const std::size_t bb_base = static_cast<std::size_t>(b * stride_b);
    const std::size_t cb_base = static_cast<std::size_t>(b * stride_c);
    for (std::int64_t i = 0; i < m; ++i) {
      for (std::int64_t j = 0; j < n; ++j) {
        T acc = static_cast<T>(0);
        for (std::int64_t l = 0; l < k; ++l) {
          const std::size_t a_idx =
              ab_base + static_cast<std::size_t>(TransA ? l * m + i : i * k + l);
          const std::size_t b_idx =
              bb_base + static_cast<std::size_t>(TransB ? j * k + l : l * n + j);
          const T av = load_elem<T>(arena_a, off_a, a_idx);
          const T bv = load_elem<T>(arena_b, off_b, b_idx);
          acc += av * bv;
        }
        const T out_val = alpha * acc;
        store_elem<T>(arena_c, off_c, cb_base + static_cast<std::size_t>(i * n + j), out_val);
        check_finite(out_val, error, step);
      }
    }
  }
#endif
}

template <class T, bool TransA, bool TransB>
inline void gemm_rowmajor(unsigned char* arena, std::size_t off_a, std::size_t off_b,
                          std::size_t off_c, std::int64_t batch, std::int64_t m, std::int64_t n,
                          std::int64_t k, T alpha, int* error, int step) noexcept {
  gemm_rowmajor_ptrs<T, TransA, TransB>(arena, off_a, arena, off_b, arena, off_c, batch, m, n, k,
                                        alpha, error, step);
}

inline int copy_blob_into_arena(unsigned char* arena, const unsigned char* blob, std::size_t nbytes,
                                std::size_t expected_bytes, const BlobCopyEx* copies,
                                std::size_t copy_count) noexcept {
  if (nbytes != expected_bytes || (nbytes > 0 && !blob)) return -1;
  for (std::size_t i = 0; i < copy_count; ++i) {
    const auto& c = copies[i];
    if (c.blob_nbytes == 0) continue;
    if (c.fp16_to_fp32) {
      if ((c.blob_nbytes & 1u) != 0u) return -1;
      const std::size_t count = c.blob_nbytes >> 1;
      for (std::size_t k = 0; k < count; ++k) {
        std::uint16_t h = 0;
        std::memcpy(&h, blob + c.blob_offset + (k << 1), sizeof(h));
        const float f = fp16_to_fp32(h);
        std::memcpy(arena + c.arena_offset + (k << 2), &f, sizeof(f));
      }
    } else {
      std::memcpy(arena + c.arena_offset, blob + c.blob_offset, c.blob_nbytes);
    }
  }
  return 0;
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

inline int load_blob_ex(ResidentContext* ctx, const unsigned char* blob, std::size_t nbytes,
                        std::size_t expected_bytes, const BlobCopyEx* copies,
                        std::size_t copy_count) noexcept {
  if (!ctx) return -1;
  const int rc =
      copy_blob_into_arena(ctx->arena(), blob, nbytes, expected_bytes, copies, copy_count);
  if (rc == 0) ctx->weights_loaded = true;
  return rc;
}

// Compile-time descriptor of one dynamically sized tensor slot.
// Its runtime byte length is ``bytes_per_unit * sym_extents[sym_id]`` (16-byte aligned in arena).
struct DynSlotSpec {
  std::int32_t sym_id;
  std::size_t bytes_per_unit;
  std::int32_t first_step;
  std::int32_t last_step;
};

// Two-slab resident context for symbolic-extent TensorIR AOT plans:
// - static_arena holds weights, constants, and static-shape intermediates (allocated once);
// - dynamic_arena holds runtime-sized tensors (lazily grown, never shrinks, zero malloc on reuse).
struct DynamicResidentContext {
  unsigned char* static_arena = nullptr;
  std::size_t static_alloc_bytes = 0;
  unsigned char* dynamic_arena = nullptr;
  std::size_t dynamic_cap_bytes = 0;
  std::size_t dynamic_used_bytes = 0;
  std::vector<std::size_t> dyn_offsets;
  std::vector<std::size_t> dyn_nbytes;
  std::vector<std::int32_t> sym_extents;
  bool weights_loaded = false;
  bool prepared = false;
  int last_error = 0;

  DynamicResidentContext(std::size_t static_bytes, std::size_t num_dyn_slots, std::size_t num_syms)
      : dyn_offsets(num_dyn_slots, 0), dyn_nbytes(num_dyn_slots, 0), sym_extents(num_syms, 0) {
    if (static_bytes > 0) {
      const std::size_t rem = static_bytes % 16u;
      const std::size_t pad = rem == 0u ? 0u : (16u - rem);
      static_alloc_bytes = static_bytes + pad;
      static_arena =
          static_cast<unsigned char*>(::operator new(static_alloc_bytes, std::align_val_t{16}));
      std::memset(static_arena, 0, static_alloc_bytes);
    }
  }

  ~DynamicResidentContext() {
    if (static_arena) {
      ::operator delete(static_arena, std::align_val_t{16});
    }
    if (dynamic_arena) {
      ::operator delete(dynamic_arena, std::align_val_t{16});
    }
  }

  DynamicResidentContext(const DynamicResidentContext&) = delete;
  DynamicResidentContext& operator=(const DynamicResidentContext&) = delete;
};

inline int load_dynamic_blob_ex(DynamicResidentContext* ctx, const unsigned char* blob,
                                std::size_t nbytes, std::size_t expected_bytes,
                                const BlobCopyEx* copies, std::size_t copy_count) noexcept {
  if (!ctx) return -1;
  const int rc =
      copy_blob_into_arena(ctx->static_arena, blob, nbytes, expected_bytes, copies, copy_count);
  if (rc == 0) ctx->weights_loaded = true;
  return rc;
}

// Compute 16-byte-aligned lifetime-reused offsets for every dynamic tensor slot
// given concrete runtime symbol extents, growing ``dynamic_arena`` only if needed.
// Stage all metadata updates locally so validation/overflow failures preserve the
// previous valid layout, and arena-reallocation OOM cleanly invalidates the context.
inline int prepare_dynamic_arena(DynamicResidentContext* ctx, const std::int32_t* extents,
                                 std::size_t n_syms, const DynSlotSpec* specs,
                                 std::size_t n_slots) noexcept {
  if (!ctx || n_syms != ctx->sym_extents.size() || n_slots != ctx->dyn_offsets.size()) return -1;
  if (n_syms > 0 && !extents) return -1;
  for (std::size_t s = 0; s < n_syms; ++s) {
    if (extents[s] < 0) return -2;
  }

  // Deterministic first-fit interval packing matching cuda_plan's lifetime model.
  struct Interval {
    std::size_t begin;
    std::size_t end;
    std::int32_t last_step;
  };
  std::vector<std::int32_t> next_extents;
  std::vector<std::size_t> next_offsets;
  std::vector<std::size_t> next_nbytes;
  std::vector<Interval> live;
#if defined(__cpp_exceptions)
  try {
    next_extents.assign(extents, extents + n_syms);
    next_offsets.assign(n_slots, 0);
    next_nbytes.assign(n_slots, 0);
    live.reserve(n_slots);
  } catch (const std::bad_alloc&) {
    return -4;
  }
#else
  next_extents.assign(extents, extents + n_syms);
  next_offsets.assign(n_slots, 0);
  next_nbytes.assign(n_slots, 0);
  live.reserve(n_slots);
#endif
  std::size_t peak = 0;

  for (std::size_t i = 0; i < n_slots; ++i) {
    const auto& sp = specs[i];
    const std::size_t ext = static_cast<std::size_t>(next_extents[sp.sym_id]);
    if (ext > 0 && sp.bytes_per_unit > (std::numeric_limits<std::size_t>::max() - 16u) / ext) {
      return -3;
    }
    const std::size_t raw_bytes = ext * sp.bytes_per_unit;
    next_nbytes[i] = raw_bytes;
    if (raw_bytes == 0) {
      next_offsets[i] = 0;
      continue;
    }
    const std::size_t aligned = (raw_bytes + 15u) & ~static_cast<std::size_t>(15u);

    // Retire intervals whose last_step < sp.first_step.
    std::size_t write = 0;
    for (std::size_t k = 0; k < live.size(); ++k) {
      if (live[k].last_step >= sp.first_step) {
        live[write++] = live[k];
      }
    }
    live.resize(write);

    // Sort live intervals by start offset and pick first gap >= aligned.
    std::sort(live.begin(), live.end(),
              [](const Interval& a, const Interval& b) { return a.begin < b.begin; });
    std::size_t cursor = 0;
    for (const auto& iv : live) {
      if (iv.begin >= cursor && (iv.begin - cursor) >= aligned) break;
      if (iv.end > cursor) cursor = iv.end;
    }
    if (cursor > std::numeric_limits<std::size_t>::max() - aligned) return -3;
    next_offsets[i] = cursor;
    const std::size_t end = cursor + aligned;
    if (end > peak) peak = end;
    live.push_back(Interval{cursor, end, sp.last_step});
  }

  if (peak > ctx->dynamic_cap_bytes) {
    // Free the previous dynamic arena BEFORE allocating the larger one.
    // Every dynamic slot is overwritten/initialized on each evaluation, so
    // holding the old arena across reallocation only doubles peak heap usage
    // and triggers avoidable OOM (-4) on 32-bit WASM heaps when flexible
    // chains fold and neighbor edge counts grow mid-optimization.
    if (ctx->dynamic_arena) {
      ::operator delete(ctx->dynamic_arena, std::align_val_t{16});
      ctx->dynamic_arena = nullptr;
      ctx->dynamic_cap_bytes = 0;
    }
    // Request 25% growth headroom (16-byte aligned) to avoid step-by-step
    // heap fragmentation as neighbor counts climb, falling back to exact
    // `peak` if the padded request exceeds available memory.
    std::size_t target = peak;
    if (peak <= (std::numeric_limits<std::size_t>::max() / 5u) * 4u) {
      const std::size_t padded = ((peak + (peak / 4u)) + 15u) & ~static_cast<std::size_t>(15u);
      if (padded >= peak) target = padded;
    }
    unsigned char* next = nullptr;
    if (target > peak) {
      next =
          static_cast<unsigned char*>(::operator new(target, std::align_val_t{16}, std::nothrow));
    }
    if (!next) {
      target = peak;
      next =
          static_cast<unsigned char*>(::operator new(target, std::align_val_t{16}, std::nothrow));
    }
    if (!next) {
      // Old arena was freed; invalidate all prepared layout metadata cleanly.
      std::fill(ctx->dyn_offsets.begin(), ctx->dyn_offsets.end(), 0);
      std::fill(ctx->dyn_nbytes.begin(), ctx->dyn_nbytes.end(), 0);
      ctx->dynamic_used_bytes = 0;
      ctx->prepared = false;
      return -4;
    }
    std::memset(next, 0, target);
    ctx->dynamic_arena = next;
    ctx->dynamic_cap_bytes = target;
  }
  ctx->sym_extents = std::move(next_extents);
  ctx->dyn_offsets = std::move(next_offsets);
  ctx->dyn_nbytes = std::move(next_nbytes);
  ctx->dynamic_used_bytes = peak;
  ctx->prepared = true;
  return 0;
}

}  // namespace generativeqc_tensor_cpu_resident
