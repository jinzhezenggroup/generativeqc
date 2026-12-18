#pragma once

#include <cstddef>

#ifdef __EMSCRIPTEN__
#include <chrono>
#endif

namespace generativeqc::runtime::web_phase_profile {

#ifdef __EMSCRIPTEN__
struct Counters {
  double prep_seconds{0.0};
  double rij_prep_seconds{0.0};
  double rij_gpu_prep_seconds{0.0};
  double rij_build_seconds{0.0};
  double rij_pass1_seconds{0.0};
  double rij_metric_seconds{0.0};
  double rij_pass2_seconds{0.0};
  double eig_seconds{0.0};
  double gemm_seconds{0.0};
  double xc_total_seconds{0.0};
  double rik_build_seconds{0.0};
  double rik_gpu_prep_seconds{0.0};
  double xc_force_seconds{0.0};
  double xc_force_becke_seconds{0.0};
  double df_force_seconds{0.0};
  std::size_t rij_calls{0};
  std::size_t rij_gpu_calls{0};
  std::size_t rij_gpu_prep_calls{0};
  std::size_t rij_nbf{0};
  std::size_t rij_naux{0};
  std::size_t rij_screened_shell_pairs{0};
  std::size_t rij_screened_ao_pairs{0};
  std::size_t rik_calls{0};
  std::size_t rik_gpu_calls{0};
  std::size_t eig_calls{0};
  std::size_t gemm_calls{0};
  std::size_t xc_calls{0};
  std::size_t uks_xc_calls{0};
  std::size_t xc_force_gpu_calls{0};

  void reset() noexcept { *this = Counters{}; }
};

inline Counters& active() noexcept {
  static Counters c;
  return c;
}

class ScopedTimer {
 public:
  explicit ScopedTimer(double& acc) noexcept : acc_(acc), t0_(std::chrono::steady_clock::now()) {}
  ~ScopedTimer() noexcept {
    acc_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
  }
  ScopedTimer(const ScopedTimer&) = delete;
  ScopedTimer& operator=(const ScopedTimer&) = delete;

 private:
  double& acc_;
  std::chrono::steady_clock::time_point t0_;
};
#endif

}  // namespace generativeqc::runtime::web_phase_profile
