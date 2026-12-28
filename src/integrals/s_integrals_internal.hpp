#ifndef GENERATIVEQC_INTEGRALS_S_INTEGRALS_INTERNAL_HPP
#define GENERATIVEQC_INTEGRALS_S_INTEGRALS_INTERNAL_HPP

/**
 * Internal shared types and single-source-of-truth recurrence declarations
 * shared across the split CPU integral translation units:
 * - src/integrals/s_integrals.cpp (core 1e/ERI values, recurrence primitives, RawSource)
 * - src/integrals/s_integrals_df.cpp (density-fitting and F12 3-center integrals/derivatives)
 * - src/integrals/s_integrals_derivatives.cpp (packaged ERI & streamed 1e derivatives)
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>
#if !defined(__EMSCRIPTEN__)
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#endif

#include "integrals/generated_scalar_ad.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "runtime/web_threads.hpp"

namespace generativeqc::integrals::detail {

inline std::size_t checked_product(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("CPU integral tensor extent overflows size_t");
  return a * b;
}

inline std::size_t checked_sum(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::overflow_error("CPU integral tensor extent overflows size_t");
  return a + b;
}

inline std::size_t matrix_index(std::size_t i, std::size_t j, std::size_t n) { return i * n + j; }

inline std::size_t three_center_index(std::size_t i, std::size_t j, std::size_t auxiliary,
                                      std::size_t n, std::size_t naux) {
  return (i * n + j) * naux + auxiliary;
}

// Deterministic worker fan-out for CPU density-fitting and F12 3-center
// integral loops. Emscripten pthreads builds reuse the persistent web worker
// pool so PTHREAD_POOL_SIZE accounting stays exact; single-threaded Emscripten
// stays serial.
[[nodiscard]] inline unsigned df_host_worker_count(std::size_t item_count) noexcept {
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  if (item_count < 16) return 1U;
  return runtime::web_threads::worker_count(item_count);
#elif defined(__EMSCRIPTEN__)
  (void)item_count;
  return 1U;
#else
  if (item_count < 32) return 1U;
  const unsigned hw = std::thread::hardware_concurrency();
  const unsigned max_workers = hw > 1U ? std::min<unsigned>(hw, 32U) : 1U;
  return static_cast<unsigned>(std::min<std::size_t>(max_workers, item_count));
#endif
}

template <class Fn>
void run_df_host_parallel_workers(unsigned nthreads, Fn&& fn) {
  if (nthreads <= 1U) {
    fn(0U, 1U);
    return;
  }
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  runtime::web_threads::run_parallel(nthreads, std::forward<Fn>(fn));
#elif !defined(__EMSCRIPTEN__)
  std::exception_ptr first_exc;
  std::mutex exc_mutex;
  std::vector<std::thread> workers;
  workers.reserve(nthreads - 1U);
  // Join any started threads on scope exit before destroying exc_mutex/first_exc
  // so a worker exception or thread-launch failure cannot access destroyed state
  // or trigger std::terminate().
  struct WorkerJoinGuard {
    std::vector<std::thread>& threads;
    ~WorkerJoinGuard() {
      for (auto& worker : threads) {
        if (worker.joinable()) worker.join();
      }
    }
  } join_guard{workers};
  unsigned launched_end = nthreads;
  for (unsigned tid = 1U; tid < nthreads; ++tid) {
    try {
      workers.emplace_back([&, tid] {
        try {
          fn(tid, nthreads);
        } catch (...) {
          std::lock_guard<std::mutex> lock(exc_mutex);
          if (!first_exc) first_exc = std::current_exception();
        }
      });
    } catch (const std::system_error&) {
      // Host refused additional threads; finish partition 0 and all unstarted
      // partitions [tid, nthreads) on the calling thread with the same stride.
      launched_end = tid;
      break;
    }
  }
  try {
    fn(0U, nthreads);
    for (unsigned tid = launched_end; tid < nthreads; ++tid) {
      fn(tid, nthreads);
    }
  } catch (...) {
    std::lock_guard<std::mutex> lock(exc_mutex);
    if (!first_exc) first_exc = std::current_exception();
  }
  for (auto& worker : workers) {
    if (worker.joinable()) worker.join();
  }
  if (first_exc) std::rethrow_exception(first_exc);
#endif
}

template <class Fn>
void run_df_host_parallel(std::size_t item_count, Fn&& fn) {
  run_df_host_parallel_workers(df_host_worker_count(item_count), std::forward<Fn>(fn));
}

// Small-buffer derivative storage avoids billions of heap allocations in 2c/3c/4c
// nuclear derivative loops (ncoord <= 12) while keeping arbitrary ncoord > 12 exact
// and keeping n == 0 energy-only Jet copies/moves zero-overhead.
struct SmallDerivativeVec {
  static constexpr std::size_t kInlineCap = 12;
  struct UninitTag {};

  std::size_t n_{0};
  union {
    double inline_data_[kInlineCap];
    double* heap_data_;
  };

  SmallDerivativeVec() noexcept : n_(0), heap_data_(nullptr) {}

  SmallDerivativeVec(std::size_t n, UninitTag) : n_(n) {
    if (n_ > kInlineCap) {
      heap_data_ = new double[n_];
    }
  }

  SmallDerivativeVec(std::size_t n, double fill) : n_(n) {
    if (n_ == 0) {
      heap_data_ = nullptr;
      return;
    }
    if (n_ <= kInlineCap) {
      for (std::size_t i = 0; i < n_; ++i) inline_data_[i] = fill;
    } else {
      heap_data_ = new double[n_];
      std::fill(heap_data_, heap_data_ + n_, fill);
    }
  }

  ~SmallDerivativeVec() noexcept {
    if (n_ > kInlineCap) {
      delete[] heap_data_;
    }
  }

  SmallDerivativeVec(const SmallDerivativeVec& other) : n_(other.n_) {
    if (n_ == 0) return;
    if (n_ <= kInlineCap) {
      std::memcpy(inline_data_, other.inline_data_, n_ * sizeof(double));
    } else {
      heap_data_ = new double[n_];
      std::memcpy(heap_data_, other.heap_data_, n_ * sizeof(double));
    }
  }

  SmallDerivativeVec(SmallDerivativeVec&& other) noexcept : n_(other.n_) {
    if (n_ == 0) return;
    if (n_ <= kInlineCap) {
      std::memcpy(inline_data_, other.inline_data_, n_ * sizeof(double));
    } else {
      heap_data_ = other.heap_data_;
      other.n_ = 0;
    }
  }

  SmallDerivativeVec& operator=(const SmallDerivativeVec& other) {
    if (this == &other) return *this;
    if (other.n_ <= kInlineCap) {
      if (n_ > kInlineCap) {
        delete[] heap_data_;
      }
      n_ = other.n_;
      if (n_ > 0) {
        std::memcpy(inline_data_, other.inline_data_, n_ * sizeof(double));
      }
    } else {
      double* next = new double[other.n_];
      std::memcpy(next, other.heap_data_, other.n_ * sizeof(double));
      if (n_ > kInlineCap) {
        delete[] heap_data_;
      }
      heap_data_ = next;
      n_ = other.n_;
    }
    return *this;
  }

  SmallDerivativeVec& operator=(SmallDerivativeVec&& other) noexcept {
    if (this == &other) return *this;
    if (n_ > kInlineCap) {
      delete[] heap_data_;
    }
    n_ = other.n_;
    if (n_ == 0) return *this;
    if (n_ <= kInlineCap) {
      std::memcpy(inline_data_, other.inline_data_, n_ * sizeof(double));
    } else {
      heap_data_ = other.heap_data_;
      other.n_ = 0;
    }
    return *this;
  }

  [[nodiscard]] std::size_t size() const noexcept { return n_; }
  [[nodiscard]] bool empty() const noexcept { return n_ == 0; }
  double* data() noexcept { return n_ <= kInlineCap ? inline_data_ : heap_data_; }
  const double* data() const noexcept { return n_ <= kInlineCap ? inline_data_ : heap_data_; }
  double* begin() noexcept { return data(); }
  double* end() noexcept { return data() + n_; }
  const double* begin() const noexcept { return data(); }
  const double* end() const noexcept { return data() + n_; }
  double& operator[](std::size_t i) noexcept { return data()[i]; }
  const double& operator[](std::size_t i) const noexcept { return data()[i]; }
  operator std::vector<double>() const { return std::vector<double>(data(), data() + n_); }
};

struct Jet {
  double value{};
  SmallDerivativeVec derivative;

  Jet() = default;
  Jet(double v, std::size_t ncoord) : value(v), derivative(ncoord, 0.0) {}
  Jet(double v, std::size_t ncoord, SmallDerivativeVec::UninitTag tag)
      : value(v), derivative(ncoord, tag) {}

  static Jet variable(double v, std::size_t ncoord, std::size_t coordinate) {
    Jet result(v, ncoord);
    result.derivative[coordinate] = 1.0;
    return result;
  }
};
static_assert(sizeof(Jet) <= 112U,
              "Keep posthf/capacity.hpp kCoulombJetBytes aligned with sizeof(Jet)");

template <class Operation>
Jet binary_operation(const Jet& a, const Jet& b) {
  const std::size_t n = a.derivative.size();
  Jet out(Operation::primal(a.value, b.value), n, SmallDerivativeVec::UninitTag{});
  if (n > 0) {
    const Operation operation(a.value, b.value);
    const double* ad = a.derivative.data();
    const double* bd = b.derivative.data();
    double* od = out.derivative.data();
    for (std::size_t coordinate = 0; coordinate < n; ++coordinate) {
      od[coordinate] = operation.tangent(ad[coordinate], bd[coordinate]);
    }
  }
  return out;
}

template <class Operation>
Jet unary_operation(const Jet& input) {
  const std::size_t n = input.derivative.size();
  Jet out(Operation::primal(input.value), n, SmallDerivativeVec::UninitTag{});
  if (n > 0) {
    const Operation operation(input.value);
    const double* id = input.derivative.data();
    double* od = out.derivative.data();
    for (std::size_t coordinate = 0; coordinate < n; ++coordinate) {
      od[coordinate] = operation.tangent(id[coordinate]);
    }
  }
  return out;
}

inline Jet operator+(const Jet& a, const Jet& b) {
  return binary_operation<generated_scalar_ad::Add>(a, b);
}
inline Jet operator-(const Jet& a, const Jet& b) {
  return binary_operation<generated_scalar_ad::Subtract>(a, b);
}
inline Jet operator*(const Jet& a, const Jet& b) {
  return binary_operation<generated_scalar_ad::Multiply>(a, b);
}
inline Jet operator/(const Jet& a, const Jet& b) {
  return binary_operation<generated_scalar_ad::Divide>(a, b);
}

inline Jet operator*(double a, const Jet& b) {
  const std::size_t n = b.derivative.size();
  Jet out(a * b.value, n, SmallDerivativeVec::UninitTag{});
  if (n > 0) {
    const double* bd = b.derivative.data();
    double* od = out.derivative.data();
    for (std::size_t coordinate = 0; coordinate < n; ++coordinate)
      od[coordinate] = a * bd[coordinate];
  }
  return out;
}
inline Jet operator/(const Jet& a, double b) {
  const std::size_t n = a.derivative.size();
  Jet out(a.value / b, n, SmallDerivativeVec::UninitTag{});
  if (n > 0) {
    const double* ad = a.derivative.data();
    double* od = out.derivative.data();
    for (std::size_t coordinate = 0; coordinate < n; ++coordinate)
      od[coordinate] = ad[coordinate] / b;
  }
  return out;
}
inline Jet operator/(double a, const Jet& b) { return Jet(a, b.derivative.size()) / b; }

inline Jet exp(const Jet& input) { return unary_operation<generated_scalar_ad::Exp>(input); }
inline Jet sqrt(const Jet& input) { return unary_operation<generated_scalar_ad::Sqrt>(input); }

using Vec3 = std::array<Jet, 3>;

inline Jet distance_squared(const Vec3& a, const Vec3& b) {
  Jet result(0.0, a[0].derivative.size());
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const Jet delta = a[axis] - b[axis];
    result = result + delta * delta;
  }
  return result;
}

inline Vec3 product_center(double alpha, const Vec3& a, double beta, const Vec3& b) {
  const double p = alpha + beta;
  return {(alpha * a[0] + beta * b[0]) / p, (alpha * a[1] + beta * b[1]) / p,
          (alpha * a[2] + beta * b[2]) / p};
}

struct HermiteCoefficients {
  unsigned jdim{};
  unsigned tdim{};
  std::vector<Jet> data;

  Jet& at(unsigned i, unsigned j, unsigned t) {
    return data[(static_cast<std::size_t>(i) * jdim + j) * tdim + t];
  }
  const Jet& at(unsigned i, unsigned j, unsigned t) const {
    return data[(static_cast<std::size_t>(i) * jdim + j) * tdim + t];
  }
};

/** Return true iff scalar FP64 Boys evaluation of order `maximum_order` at `t` uses the series. */
inline bool boys_scalar_uses_series(unsigned maximum_order, double t) noexcept {
  return t < static_cast<double>(maximum_order) + 16.0;
}

/** Evaluate scalar FP64 Boys functions F_0(t)..F_{maximum_order}(t) into `out`. */
inline void fill_boys_scalar(unsigned maximum_order, double t, double* out) {
  const double exponential = std::exp(-t);
  if (boys_scalar_uses_series(maximum_order, t)) {
    for (unsigned n = 0; n <= maximum_order; ++n) {
      double term = 1.0 / (2.0 * n + 1.0);
      double sum = term;
      for (unsigned k = 1; k < 512; ++k) {
        term *= 2.0 * t / (2.0 * n + 2.0 * k + 1.0);
        sum += term;
        if (term <= sum * 2.0e-16) break;
      }
      out[n] = exponential * sum;
    }
  } else {
    out[0] = 0.5 * std::sqrt(std::numbers::pi / t) * std::erf(std::sqrt(t));
    for (unsigned n = 1; n <= maximum_order; ++n) {
      out[n] = ((2.0 * n - 1.0) * out[n - 1] - exponential) / (2.0 * t);
    }
  }
}

/** Pure-FP64 1D McMurchie-Davidson Hermite expansion table E_t^{i,j}. */
struct HermiteVal {
  unsigned jdim{};
  unsigned tdim{};
  std::vector<double> data;

  void fill(unsigned maximum_i, unsigned maximum_j, double product, double center_a,
            double center_b, double alpha, double beta) {
    const unsigned idim = maximum_i + 1;
    jdim = maximum_j + 1;
    tdim = maximum_i + maximum_j + 2;
    const std::size_t sz = static_cast<std::size_t>(idim) * jdim * tdim;
    data.assign(sz, 0.0);
    const double p = alpha + beta;
    const double mu = alpha * beta / p;
    const double ab = center_a - center_b;
    at(0, 0, 0) = std::exp(-mu * ab * ab);
    const double pa = product - center_a;
    const double pb = product - center_b;
    const double inv2p = 0.5 / p;
    for (unsigned i = 0; i <= maximum_i; ++i) {
      for (unsigned j = 0; j <= maximum_j; ++j) {
        if (i == 0 && j == 0) continue;
        if (i > 0) {
          at(i, j, 0) = pa * at(i - 1, j, 0) + at(i - 1, j, 1);
        } else {
          at(i, j, 0) = pb * at(i, j - 1, 0) + at(i, j - 1, 1);
        }
        for (unsigned t = 1; t <= i + j; ++t) {
          if (i > 0) {
            at(i, j, t) = pa * at(i - 1, j, t) + inv2p * at(i - 1, j, t - 1) +
                          static_cast<double>(t + 1) * at(i - 1, j, t + 1);
          } else {
            at(i, j, t) = pb * at(i, j - 1, t) + inv2p * at(i, j - 1, t - 1) +
                          static_cast<double>(t + 1) * at(i, j - 1, t + 1);
          }
        }
      }
    }
  }
  double& at(unsigned i, unsigned j, unsigned t) {
    return data[(static_cast<std::size_t>(i) * jdim + j) * tdim + t];
  }
  double at(unsigned i, unsigned j, unsigned t) const {
    return data[(static_cast<std::size_t>(i) * jdim + j) * tdim + t];
  }
};

/** Pure-FP64 3D McMurchie-Davidson Hermite Coulomb auxiliary table R_{n,t,u,v}. */
struct CoulombAuxVal {
  unsigned dim{};
  std::vector<double> data;

  void fill(unsigned maximum_angular, double exponent, double pcx, double pcy, double pcz,
            const double* radial) {
    dim = maximum_angular + 1;
    const std::size_t sz = static_cast<std::size_t>(dim) * dim * dim * dim;
    if (data.size() < sz) data.resize(sz);
    double factor = 1.0;
    for (unsigned n = 0; n <= maximum_angular; ++n) {
      at(n, 0, 0, 0) = factor * radial[n];
      factor *= -2.0 * exponent;
    }
    for (unsigned v = 1; v <= maximum_angular; ++v) {
      for (unsigned n = 0; n + v <= maximum_angular; ++n) {
        double val = pcz * at(n + 1, 0, 0, v - 1);
        if (v > 1) val += static_cast<double>(v - 1) * at(n + 1, 0, 0, v - 2);
        at(n, 0, 0, v) = val;
      }
    }
    for (unsigned v = 0; v <= maximum_angular; ++v) {
      for (unsigned u = 1; u + v <= maximum_angular; ++u) {
        for (unsigned n = 0; n + u + v <= maximum_angular; ++n) {
          double val = pcy * at(n + 1, 0, u - 1, v);
          if (u > 1) val += static_cast<double>(u - 1) * at(n + 1, 0, u - 2, v);
          at(n, 0, u, v) = val;
        }
      }
    }
    for (unsigned v = 0; v <= maximum_angular; ++v) {
      for (unsigned u = 0; u + v <= maximum_angular; ++u) {
        for (unsigned t = 1; t + u + v <= maximum_angular; ++t) {
          for (unsigned n = 0; n + t + u + v <= maximum_angular; ++n) {
            double val = pcx * at(n + 1, t - 1, u, v);
            if (t > 1) val += static_cast<double>(t - 1) * at(n + 1, t - 2, u, v);
            at(n, t, u, v) = val;
          }
        }
      }
    }
  }
  double& at(unsigned n, unsigned t, unsigned u, unsigned v) {
    return data[(((static_cast<std::size_t>(n) * dim + t) * dim + u) * dim) + v];
  }
  double at(unsigned n, unsigned t, unsigned u, unsigned v) const {
    return data[(((static_cast<std::size_t>(n) * dim + t) * dim + u) * dim) + v];
  }
};

struct CoulombAuxiliary {
  unsigned dim{};
  std::vector<Jet> data;

  Jet& at(unsigned n, unsigned t, unsigned u, unsigned v) {
    return data[(((static_cast<std::size_t>(n) * dim + t) * dim + u) * dim) + v];
  }
  const Jet& at(unsigned n, unsigned t, unsigned u, unsigned v) const {
    return data[(((static_cast<std::size_t>(n) * dim + t) * dim + u) * dim) + v];
  }
};

struct ProductionST {
  Jet overlap;
  Jet kinetic;
};

struct CartesianShellSpan {
  std::size_t shell_index{};
  std::size_t ao_begin{};
  std::size_t ao_count{};
  unsigned angular_momentum{};
};

inline std::vector<CartesianShellSpan> group_cartesian_shells(const core::System& system) {
  std::vector<CartesianShellSpan> spans;
  spans.reserve(system.shells.size());
  std::size_t offset = 0;
  for (std::size_t s = 0; s < system.shells.size(); ++s) {
    const unsigned l = system.shells[s].angular_momentum;
    const std::size_t count = molecule::cartesian_count(l);
    spans.push_back({s, offset, count, l});
    offset += count;
  }
  return spans;
}

// Single-source-of-truth recurrence and primitive evaluators defined in s_integrals.cpp.
HermiteCoefficients fill_hermite(unsigned maximum_i, unsigned maximum_j, const Jet& product,
                                 const Jet& center_a, const Jet& center_b, double alpha,
                                 double beta);
CoulombAuxiliary fill_coulomb(unsigned maximum_angular, double exponent, const Vec3& product,
                              const Vec3& center, double omega = 0.0);
CoulombAuxiliary fill_f12_geminal(unsigned maximum_angular, double exponent, const Vec3& product,
                                  const Vec3& center, GeminalProduct op, const FittedSlater& left,
                                  const FittedSlater& right);
Jet primitive_f12_eri_cartesian(double alpha, const Vec3& a,
                                const molecule::CartesianComponent& angular_a, double beta,
                                const Vec3& b, const molecule::CartesianComponent& angular_b,
                                double gamma, const Vec3& c,
                                const molecule::CartesianComponent& angular_c, double delta,
                                const Vec3& d, const molecule::CartesianComponent& angular_d,
                                GeminalProduct op, const FittedSlater& left,
                                const FittedSlater& right);
ProductionST production_overlap_kinetic_cartesian(double alpha, const Vec3& a,
                                                  const molecule::CartesianComponent& angular_a,
                                                  std::size_t atom_a, double beta, const Vec3& b,
                                                  const molecule::CartesianComponent& angular_b,
                                                  std::size_t atom_b);
Jet production_nuclear_attraction_cartesian(double alpha, const Vec3& a,
                                            const molecule::CartesianComponent& angular_a,
                                            std::size_t atom_a, double beta, const Vec3& b,
                                            const molecule::CartesianComponent& angular_b,
                                            std::size_t atom_b, const std::vector<Vec3>& atoms,
                                            const core::System& system);
Jet primitive_eri_cartesian(double alpha, const Vec3& a,
                            const molecule::CartesianComponent& angular_a, double beta,
                            const Vec3& b, const molecule::CartesianComponent& angular_b,
                            double gamma, const Vec3& c,
                            const molecule::CartesianComponent& angular_c, double delta,
                            const Vec3& d, const molecule::CartesianComponent& angular_d,
                            double omega = 0.0);
void require_matching_density_fitting_geometry(const core::System& orbital_system,
                                               const core::System& auxiliary_system);

}  // namespace generativeqc::integrals::detail

#endif  // GENERATIVEQC_INTEGRALS_S_INTEGRALS_INTERNAL_HPP
