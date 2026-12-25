#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <cstddef>
#include <string>
#include <vector>

#include "generativeqc/generativeqc.h"

namespace generativeqc::scf::cuda_df {

/** Checked allocation and status helpers shared only by DF runtime owners. */
inline constexpr unsigned kThreads = 256;
inline unsigned blocks_for(std::size_t elements) {
  return static_cast<unsigned>((elements + kThreads - 1) / kThreads);
}

bool checked_multiply(std::size_t first, std::size_t second, std::size_t& product);
bool checked_bytes(std::size_t elements, std::size_t& bytes);
std::size_t saturating_bytes(long double bytes);
bool finite_values(const std::vector<double>& values);
generativeqc_status cuda_failure(cudaError_t error, const char* operation, std::string& detail);
generativeqc_status blas_failure(cublasStatus_t status, const char* operation, std::string& detail);
generativeqc_status solver_failure(cusolverStatus_t status, const char* operation,
                                   std::string& detail);
generativeqc_status allocate_device(void** pointer, std::size_t bytes, const char* description,
                                    std::string& detail);

/** Drain a CUDA stream on scope exit unless disarmed after a successful sync.
 *
 * Declare after every local host buffer (stack scalars or std::vector targets)
 * passed to cudaMemcpyAsync so early error returns or exception unwinds never
 * destroy host memory while an asynchronous DMA transfer is still in flight.
 */
class StreamDrainGuard {
 public:
  explicit StreamDrainGuard(cudaStream_t stream, bool active = false) noexcept
      : stream_(stream), active_(active) {}
  ~StreamDrainGuard() noexcept {
    if (active_ && stream_ != nullptr) {
      (void)cudaStreamSynchronize(stream_);
    }
  }
  StreamDrainGuard(const StreamDrainGuard&) = delete;
  StreamDrainGuard& operator=(const StreamDrainGuard&) = delete;

  void arm() noexcept { active_ = true; }
  void disarm() noexcept { active_ = false; }
  [[nodiscard]] bool active() const noexcept { return active_; }

 private:
  cudaStream_t stream_{nullptr};
  bool active_{false};
};

/** Cache-blocked host C = A * B^T (row-major: A is m x k, B is n x k, C is m x n).
 *
 * Self-contained inside cuda_df_runtime to respect shared SCF dependency
 * boundaries while avoiding unblocked scalar dot-product loops on host-backed
 * streamed DF tiles.
 */
inline void gemm_nt_host(std::size_t m, std::size_t n, std::size_t k, const double* a,
                         const double* b, double* c) noexcept {
  for (std::size_t i = 0; i < m * n; ++i) c[i] = 0.0;
  constexpr std::size_t kBlock = 64;
  for (std::size_t kb = 0; kb < k; kb += kBlock) {
    const std::size_t k_end = kb + kBlock < k ? kb + kBlock : k;
    std::size_t i = 0;
    for (; i + 4 <= m; i += 4) {
      const double* a0 = a + i * k;
      const double* a1 = a + (i + 1) * k;
      const double* a2 = a + (i + 2) * k;
      const double* a3 = a + (i + 3) * k;
      double* c0 = c + i * n;
      double* c1 = c + (i + 1) * n;
      double* c2 = c + (i + 2) * n;
      double* c3 = c + (i + 3) * n;
      for (std::size_t j = 0; j < n; ++j) {
        const double* bj = b + j * k;
        double s0 = c0[j], s1 = c1[j], s2 = c2[j], s3 = c3[j];
        for (std::size_t p = kb; p < k_end; ++p) {
          const double bp = bj[p];
          s0 += a0[p] * bp;
          s1 += a1[p] * bp;
          s2 += a2[p] * bp;
          s3 += a3[p] * bp;
        }
        c0[j] = s0;
        c1[j] = s1;
        c2[j] = s2;
        c3[j] = s3;
      }
    }
    for (; i < m; ++i) {
      const double* ai = a + i * k;
      double* ci = c + i * n;
      for (std::size_t j = 0; j < n; ++j) {
        const double* bj = b + j * k;
        double s = ci[j];
        for (std::size_t p = kb; p < k_end; ++p) s += ai[p] * bj[p];
        ci[j] = s;
      }
    }
  }
}

/** Count capacity, including allocator slack, without wrapping diagnostics. */
template <typename T>
std::size_t vector_capacity_bytes(const std::vector<T>& values) {
  return saturating_bytes(static_cast<long double>(values.capacity()) *
                          static_cast<long double>(sizeof(T)));
}

}  // namespace generativeqc::scf::cuda_df
