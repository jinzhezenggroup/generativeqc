#include "integrals/s_integrals.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>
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

#include "generated_cpu_coulomb_derivative.hpp"
#include "generated_eri_cpu.hpp"
#include "generated_nuclear_repulsion.hpp"
#include "generated_one_electron_st_cpu.hpp"
#include "generated_stationary_cpu_derivative_dispatch.hpp"
#include "integrals/cross_overlap_registration.hpp"
#include "integrals/ecp.hpp"
#include "integrals/eri_symmetry.hpp"
#include "integrals/generated_df_cpu.hpp"
#include "integrals/generated_scalar_ad.hpp"
#include "integrals/host_factorized_primitives.hpp"
#include "integrals/range_moments.hpp"
#include "integrals/web_eri_scratch.hpp"
#include "integrals/x2c_1e.hpp"
#include "molecule/basis.hpp"
#include "molecule/nuclear_gradient.hpp"
#include "posthf/raw_source.hpp"
#ifdef __EMSCRIPTEN__
#include "runtime/df_progress_trace.hpp"
#include "runtime/web_threads.hpp"
#endif

namespace generativeqc::integrals {
namespace {

std::size_t checked_product(std::size_t a, std::size_t b) {
  if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("CPU integral tensor extent overflows size_t");
  return a * b;
}

// Native-host deterministic worker fan-out for CPU density-fitting and F12
// 3-center integral loops. Emscripten builds remain single-threaded here to
// respect WASM PTHREAD_POOL_SIZE accounting.
[[nodiscard]] unsigned df_host_worker_count(std::size_t item_count) noexcept {
#if defined(__EMSCRIPTEN__)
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
#if !defined(__EMSCRIPTEN__)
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

std::size_t checked_sum(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::overflow_error("CPU integral tensor extent overflows size_t");
  return a + b;
}

// The dynamic recurrence interpreter remains structurally independent of the
// unrolled integral DAG. Its scalar channels are compiler-differentiated too;
// storage and recurrence traversal do not own a second set of chain rules.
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

  SmallDerivativeVec() noexcept : n_(0) {}

  SmallDerivativeVec(std::size_t n, UninitTag) : n_(n) {
    if (n_ > kInlineCap) {
      heap_data_ = new double[n_];
    }
  }

  SmallDerivativeVec(std::size_t n, double fill) : n_(n) {
    if (n_ == 0) return;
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

Jet operator+(const Jet& a, const Jet& b) {
  return binary_operation<generated_scalar_ad::Add>(a, b);
}
Jet operator-(const Jet& a, const Jet& b) {
  return binary_operation<generated_scalar_ad::Subtract>(a, b);
}
Jet operator*(const Jet& a, const Jet& b) {
  return binary_operation<generated_scalar_ad::Multiply>(a, b);
}
Jet operator/(const Jet& a, const Jet& b) {
  return binary_operation<generated_scalar_ad::Divide>(a, b);
}

Jet operator*(double a, const Jet& b) {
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
Jet operator/(const Jet& a, double b) {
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
Jet operator/(double a, const Jet& b) { return Jet(a, b.derivative.size()) / b; }

Jet exp(const Jet& input) { return unary_operation<generated_scalar_ad::Exp>(input); }

Jet sqrt(const Jet& input) { return unary_operation<generated_scalar_ad::Sqrt>(input); }

using Vec3 = std::array<Jet, 3>;

Jet distance_squared(const Vec3& a, const Vec3& b) {
  Jet result(0.0, a[0].derivative.size());
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const Jet delta = a[axis] - b[axis];
    result = result + delta * delta;
  }
  return result;
}

Vec3 product_center(double alpha, const Vec3& a, double beta, const Vec3& b) {
  const double p = alpha + beta;
  return {(alpha * a[0] + beta * b[0]) / p, (alpha * a[1] + beta * b[1]) / p,
          (alpha * a[2] + beta * b[2]) / p};
}

std::vector<Jet> boys_values(unsigned maximum_order, const Jet& argument) {
  // A positive series avoids cancellation near T=0 and unstable upward
  // recurrence when the requested order exceeds T. Include F_(n+1) so
  // nuclear derivatives use the exact identity even at coincident centers.
  const double t = argument.value;
  std::vector<double> scalar(maximum_order + 2);
  const double exponential = std::exp(-t);
  if (t < static_cast<double>(maximum_order) + 16.0) {
    for (unsigned n = 0; n < scalar.size(); ++n) {
      double term = 1.0 / (2.0 * n + 1.0);
      double sum = term;
      for (unsigned k = 1; k < 512; ++k) {
        term *= 2.0 * t / (2.0 * n + 2.0 * k + 1.0);
        sum += term;
        if (term <= sum * 2.0e-16) break;
      }
      scalar[n] = exponential * sum;
    }
  } else {
    scalar[0] = 0.5 * std::sqrt(std::numbers::pi / t) * std::erf(std::sqrt(t));
    for (unsigned n = 1; n < scalar.size(); ++n)
      scalar[n] = ((2.0 * n - 1.0) * scalar[n - 1] - exponential) / (2.0 * t);
  }
  std::vector<Jet> values(maximum_order + 1, Jet(0.0, argument.derivative.size()));
  for (unsigned n = 0; n <= maximum_order; ++n) {
    values[n].value = scalar[n];
    for (std::size_t coordinate = 0; coordinate < argument.derivative.size(); ++coordinate)
      values[n].derivative[coordinate] =
          generated_scalar_ad::moment_tangent(scalar[n + 1], argument.derivative[coordinate]);
  }
  return values;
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

HermiteCoefficients fill_hermite(unsigned maximum_i, unsigned maximum_j, const Jet& product,
                                 const Jet& center_a, const Jet& center_b, double alpha,
                                 double beta) {
  HermiteCoefficients coefficients;
  const unsigned idim = maximum_i + 1;
  coefficients.jdim = maximum_j + 1;
  coefficients.tdim = maximum_i + maximum_j + 2;
  coefficients.data.assign(static_cast<std::size_t>(idim) * coefficients.jdim * coefficients.tdim,
                           Jet(0.0, center_a.derivative.size()));

  const double p = alpha + beta;
  const double mu = alpha * beta / p;
  const Jet ab = center_a - center_b;
  coefficients.at(0, 0, 0) = exp(-mu * ab * ab);
  const Jet pa = product - center_a;
  const Jet pb = product - center_b;
  const double inverse_two_p = 0.5 / p;

  for (unsigned i = 0; i <= maximum_i; ++i) {
    for (unsigned j = 0; j <= maximum_j; ++j) {
      if (i == 0 && j == 0) continue;
      if (i > 0) {
        coefficients.at(i, j, 0) = pa * coefficients.at(i - 1, j, 0) + coefficients.at(i - 1, j, 1);
      } else {
        coefficients.at(i, j, 0) = pb * coefficients.at(i, j - 1, 0) + coefficients.at(i, j - 1, 1);
      }
      for (unsigned t = 1; t <= i + j; ++t) {
        if (i > 0) {
          coefficients.at(i, j, t) = pa * coefficients.at(i - 1, j, t) +
                                     inverse_two_p * coefficients.at(i - 1, j, t - 1) +
                                     static_cast<double>(t + 1) * coefficients.at(i - 1, j, t + 1);
        } else {
          coefficients.at(i, j, t) = pb * coefficients.at(i, j - 1, t) +
                                     inverse_two_p * coefficients.at(i, j - 1, t - 1) +
                                     static_cast<double>(t + 1) * coefficients.at(i, j - 1, t + 1);
        }
      }
    }
  }
  return coefficients;
}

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

CoulombAuxiliary fill_coulomb_recurrence(unsigned maximum_angular, double exponent,
                                         const Vec3& product, const Vec3& center,
                                         const std::vector<Jet>& radial) {
  if (radial.size() != static_cast<std::size_t>(maximum_angular) + 1)
    throw std::invalid_argument("Coulomb radial moment count does not match angular order");
  CoulombAuxiliary auxiliary;
  auxiliary.dim = maximum_angular + 1;
  const std::size_t size =
      static_cast<std::size_t>(auxiliary.dim) * auxiliary.dim * auxiliary.dim * auxiliary.dim;
  auxiliary.data.assign(size, Jet(0.0, radial.front().derivative.size()));

  const Vec3 pc{product[0] - center[0], product[1] - center[1], product[2] - center[2]};
  double factor = 1.0;
  for (unsigned n = 0; n <= maximum_angular; ++n) {
    auxiliary.at(n, 0, 0, 0) = factor * radial[n];
    factor *= -2.0 * exponent;
  }

  for (unsigned v = 1; v <= maximum_angular; ++v) {
    for (unsigned n = 0; n + v <= maximum_angular; ++n) {
      Jet value = pc[2] * auxiliary.at(n + 1, 0, 0, v - 1);
      if (v > 1) value = value + static_cast<double>(v - 1) * auxiliary.at(n + 1, 0, 0, v - 2);
      auxiliary.at(n, 0, 0, v) = std::move(value);
    }
  }
  for (unsigned v = 0; v <= maximum_angular; ++v) {
    for (unsigned u = 1; u + v <= maximum_angular; ++u) {
      for (unsigned n = 0; n + u + v <= maximum_angular; ++n) {
        Jet value = pc[1] * auxiliary.at(n + 1, 0, u - 1, v);
        if (u > 1) value = value + static_cast<double>(u - 1) * auxiliary.at(n + 1, 0, u - 2, v);
        auxiliary.at(n, 0, u, v) = std::move(value);
      }
    }
  }
  for (unsigned v = 0; v <= maximum_angular; ++v) {
    for (unsigned u = 0; u + v <= maximum_angular; ++u) {
      for (unsigned t = 1; t + u + v <= maximum_angular; ++t) {
        for (unsigned n = 0; n + t + u + v <= maximum_angular; ++n) {
          Jet value = pc[0] * auxiliary.at(n + 1, t - 1, u, v);
          if (t > 1) value = value + static_cast<double>(t - 1) * auxiliary.at(n + 1, t - 2, u, v);
          auxiliary.at(n, t, u, v) = std::move(value);
        }
      }
    }
  }
  return auxiliary;
}

CoulombAuxiliary fill_coulomb(unsigned maximum_angular, double exponent, const Vec3& product,
                              const Vec3& center) {
  return fill_coulomb_recurrence(
      maximum_angular, exponent, product, center,
      boys_values(maximum_angular, exponent * distance_squared(product, center)));
}

CoulombAuxiliary fill_f12_geminal(unsigned maximum_angular, double exponent, const Vec3& product,
                                  const Vec3& center, GeminalProduct op, const FittedSlater& left,
                                  const FittedSlater& right) {
  constexpr unsigned kMaxGeminalOrder = 24;
  const std::size_t ncoord = product[0].derivative.size();
  const bool has_derivative = ncoord > 0;
  const unsigned needed_order = maximum_angular + (has_derivative ? 1U : 0U);
  if (needed_order > kMaxGeminalOrder) {
    throw std::invalid_argument("F12 geminal angular order exceeds supported moment bound");
  }
  const Jet t_jet = exponent * distance_squared(product, center);
  std::array<double, kMaxGeminalOrder + 1> moments{};
  if (!fitted_geminal_moments<kMaxGeminalOrder>(needed_order, t_jet.value, exponent, op, left,
                                                right, moments.data())) {
    throw std::runtime_error("failed to evaluate fitted Slater geminal radial moments");
  }
  std::vector<Jet> radial;
  radial.reserve(static_cast<std::size_t>(maximum_angular) + 1);
  for (unsigned n = 0; n <= maximum_angular; ++n) {
    Jet entry(moments[n], ncoord);
    if (has_derivative) {
      // Every fitted geminal moment family obeys dM_n/dT = -M_{n+1}.
      const double slope = -moments[n + 1];
      for (std::size_t k = 0; k < ncoord; ++k) {
        entry.derivative[k] = slope * t_jet.derivative[k];
      }
    }
    radial.push_back(std::move(entry));
  }
  return fill_coulomb_recurrence(maximum_angular, exponent, product, center, radial);
}

Jet primitive_f12_eri_cartesian(double alpha, const Vec3& a,
                                const molecule::CartesianComponent& angular_a, double beta,
                                const Vec3& b, const molecule::CartesianComponent& angular_b,
                                double gamma, const Vec3& c,
                                const molecule::CartesianComponent& angular_c, double delta,
                                const Vec3& d, const molecule::CartesianComponent& angular_d,
                                GeminalProduct op, const FittedSlater& left,
                                const FittedSlater& right) {
  const double p = alpha + beta;
  const double q = gamma + delta;
  const double rho = p * q / (p + q);
  const Vec3 product_p = product_center(alpha, a, beta, b);
  const Vec3 product_q = product_center(gamma, c, delta, d);
  std::array<HermiteCoefficients, 3> first_coefficients{
      fill_hermite(angular_a[0], angular_b[0], product_p[0], a[0], b[0], alpha, beta),
      fill_hermite(angular_a[1], angular_b[1], product_p[1], a[1], b[1], alpha, beta),
      fill_hermite(angular_a[2], angular_b[2], product_p[2], a[2], b[2], alpha, beta)};
  std::array<HermiteCoefficients, 3> second_coefficients{
      fill_hermite(angular_c[0], angular_d[0], product_q[0], c[0], d[0], gamma, delta),
      fill_hermite(angular_c[1], angular_d[1], product_q[1], c[1], d[1], gamma, delta),
      fill_hermite(angular_c[2], angular_d[2], product_q[2], c[2], d[2], gamma, delta)};
  const unsigned maximum = angular_a[0] + angular_a[1] + angular_a[2] + angular_b[0] +
                           angular_b[1] + angular_b[2] + angular_c[0] + angular_c[1] +
                           angular_c[2] + angular_d[0] + angular_d[1] + angular_d[2];
  const CoulombAuxiliary auxiliary =
      fill_f12_geminal(maximum, rho, product_p, product_q, op, left, right);

  Jet value(0.0, a[0].derivative.size());
  for (unsigned t = 0; t <= angular_a[0] + angular_b[0]; ++t) {
    for (unsigned u = 0; u <= angular_a[1] + angular_b[1]; ++u) {
      for (unsigned v = 0; v <= angular_a[2] + angular_b[2]; ++v) {
        const Jet first = first_coefficients[0].at(angular_a[0], angular_b[0], t) *
                          first_coefficients[1].at(angular_a[1], angular_b[1], u) *
                          first_coefficients[2].at(angular_a[2], angular_b[2], v);
        for (unsigned tau = 0; tau <= angular_c[0] + angular_d[0]; ++tau) {
          for (unsigned nu = 0; nu <= angular_c[1] + angular_d[1]; ++nu) {
            for (unsigned phi = 0; phi <= angular_c[2] + angular_d[2]; ++phi) {
              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
              value = value + sign * first *
                                  second_coefficients[0].at(angular_c[0], angular_d[0], tau) *
                                  second_coefficients[1].at(angular_c[1], angular_d[1], nu) *
                                  second_coefficients[2].at(angular_c[2], angular_d[2], phi) *
                                  auxiliary.at(0, t + tau, u + nu, v + phi);
            }
          }
        }
      }
    }
  }
  const double prefactor = 2.0 * std::pow(std::numbers::pi, 2.5) / (p * q * std::sqrt(p + q));
  return prefactor * value;
}

CoulombAuxiliary fill_range_coulomb(unsigned maximum_angular, double exponent, const Vec3& product,
                                    const Vec3& center, CoulombRange range, double omega) {
  if (range == CoulombRange::Full)
    throw std::invalid_argument("range ERI helper requires short- or long-range operator");
  if (product[0].derivative.size() != 0 || center[0].derivative.size() != 0)
    throw std::logic_error("value-only range ERI helper cannot publish nuclear derivatives");
  if (maximum_angular > 13)
    throw std::invalid_argument("range ERI angular order exceeds validated radial moments");

  std::array<double, 14> moments{};
  if (!range_moments(maximum_angular, exponent * distance_squared(product, center).value, exponent,
                     range, omega, moments.data()))
    throw std::invalid_argument("invalid range-separated ERI radial inputs");
  std::vector<Jet> radial;
  radial.reserve(static_cast<std::size_t>(maximum_angular) + 1);
  for (unsigned n = 0; n <= maximum_angular; ++n) radial.emplace_back(moments[n], 0);
  return fill_coulomb_recurrence(maximum_angular, exponent, product, center, radial);
}

// Retained as the structurally independent S/T oracle and the explicit g-shell
// CPU fallback. Production s/p/d/f S/T uses the compiler-owned generated DAG.
Jet reference_overlap_cartesian(double alpha, const Vec3& a,
                                const molecule::CartesianComponent& angular_a, double beta,
                                const Vec3& b, const molecule::CartesianComponent& angular_b) {
  const double p = alpha + beta;
  const Vec3 product = product_center(alpha, a, beta, b);
  Jet result(std::pow(std::numbers::pi / p, 1.5), a[0].derivative.size());
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const HermiteCoefficients coefficients = fill_hermite(
        angular_a[axis], angular_b[axis], product[axis], a[axis], b[axis], alpha, beta);
    result = result * coefficients.at(angular_a[axis], angular_b[axis], 0);
  }
  return result;
}

Jet reference_kinetic_cartesian(double alpha, const Vec3& a,
                                const molecule::CartesianComponent& angular_a, double beta,
                                const Vec3& b, const molecule::CartesianComponent& angular_b) {
  const unsigned total_b = angular_b[0] + angular_b[1] + angular_b[2];
  Jet result = beta * (2.0 * static_cast<double>(total_b) + 3.0) *
               reference_overlap_cartesian(alpha, a, angular_a, beta, b, angular_b);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    molecule::CartesianComponent raised = angular_b;
    raised[axis] += 2;
    result = result -
             2.0 * beta * beta * reference_overlap_cartesian(alpha, a, angular_a, beta, b, raised);
    if (angular_b[axis] >= 2) {
      molecule::CartesianComponent lowered = angular_b;
      lowered[axis] -= 2;
      result = result - 0.5 * static_cast<double>(angular_b[axis] * (angular_b[axis] - 1)) *
                            reference_overlap_cartesian(alpha, a, angular_a, beta, b, lowered);
    }
  }
  return result;
}

struct ProductionST {
  Jet overlap;
  Jet kinetic;
};

unsigned generated_component(const molecule::CartesianComponent& angular) {
  if (angular[0] + angular[1] + angular[2] > 3U) return 20U;
  return generated_one_electron_cpu::component_index(angular[0], angular[1], angular[2]);
}

ProductionST production_overlap_kinetic_cartesian(double alpha, const Vec3& a,
                                                  const molecule::CartesianComponent& angular_a,
                                                  std::size_t atom_a, double beta, const Vec3& b,
                                                  const molecule::CartesianComponent& angular_b,
                                                  std::size_t atom_b) {
  const unsigned first = generated_component(angular_a);
  const unsigned second = generated_component(angular_b);
  const std::size_t ncoord = a[0].derivative.size();
  if (first >= 20 || second >= 20) {
    return {reference_overlap_cartesian(alpha, a, angular_a, beta, b, angular_b),
            reference_kinetic_cartesian(alpha, a, angular_a, beta, b, angular_b)};
  }
  const auto pair = generated_one_electron_cpu::make_pair(
      alpha, beta, a[0].value, a[1].value, a[2].value, b[0].value, b[1].value, b[2].value);
  const auto values = generated_one_electron_cpu::overlap_kinetic(pair, first, second);
  ProductionST result{Jet(values.overlap, ncoord), Jet(values.kinetic, ncoord)};
  if (ncoord == 0) return result;

  const auto gradient = generated_one_electron_cpu::overlap_kinetic_gradient(pair, first, second);
  for (std::size_t axis = 0; axis < 3; ++axis) {
    const std::size_t ca = 3 * atom_a + axis, cb = 3 * atom_b + axis;
    result.overlap.derivative[ca] += gradient.first[axis];
    result.overlap.derivative[cb] -= gradient.first[axis];
    result.kinetic.derivative[ca] += gradient.second[axis];
    result.kinetic.derivative[cb] -= gradient.second[axis];
  }
  return result;
}

double production_overlap_value_cartesian(double alpha, const Vec3& a,
                                          const molecule::CartesianComponent& angular_a,
                                          double beta, const Vec3& b,
                                          const molecule::CartesianComponent& angular_b) {
  const unsigned first = generated_component(angular_a);
  const unsigned second = generated_component(angular_b);
  if (first >= 20 || second >= 20)
    return reference_overlap_cartesian(alpha, a, angular_a, beta, b, angular_b).value;
  const auto pair = generated_one_electron_cpu::make_pair(
      alpha, beta, a[0].value, a[1].value, a[2].value, b[0].value, b[1].value, b[2].value);
  return generated_one_electron_cpu::overlap_kinetic(pair, first, second).overlap;
}

Jet primitive_coulomb_potential_cartesian(double alpha, const Vec3& a,
                                          const molecule::CartesianComponent& angular_a,
                                          double beta, const Vec3& b,
                                          const molecule::CartesianComponent& angular_b,
                                          const Vec3& center) {
  const double p = alpha + beta;
  const Vec3 product = product_center(alpha, a, beta, b);
  std::array<HermiteCoefficients, 3> coefficients{
      fill_hermite(angular_a[0], angular_b[0], product[0], a[0], b[0], alpha, beta),
      fill_hermite(angular_a[1], angular_b[1], product[1], a[1], b[1], alpha, beta),
      fill_hermite(angular_a[2], angular_b[2], product[2], a[2], b[2], alpha, beta)};
  const unsigned maximum =
      angular_a[0] + angular_a[1] + angular_a[2] + angular_b[0] + angular_b[1] + angular_b[2];
  const CoulombAuxiliary auxiliary = fill_coulomb(maximum, p, product, center);
  Jet value(0.0, a[0].derivative.size());
  for (unsigned t = 0; t <= angular_a[0] + angular_b[0]; ++t) {
    for (unsigned u = 0; u <= angular_a[1] + angular_b[1]; ++u) {
      for (unsigned v = 0; v <= angular_a[2] + angular_b[2]; ++v) {
        value = value + coefficients[0].at(angular_a[0], angular_b[0], t) *
                            coefficients[1].at(angular_a[1], angular_b[1], u) *
                            coefficients[2].at(angular_a[2], angular_b[2], v) *
                            auxiliary.at(0, t, u, v);
      }
    }
  }
  return (2.0 * std::numbers::pi / p) * value;
}

Jet primitive_nuclear_attraction_cartesian(double alpha, const Vec3& a,
                                           const molecule::CartesianComponent& angular_a,
                                           double beta, const Vec3& b,
                                           const molecule::CartesianComponent& angular_b,
                                           const std::vector<Vec3>& atoms,
                                           const core::System& system) {
  Jet result(0.0, a[0].derivative.size());
  for (std::size_t atom = 0; atom < atoms.size(); ++atom) {
    result = result - static_cast<double>(system.atoms[atom].ionic_charge()) *
                          primitive_coulomb_potential_cartesian(alpha, a, angular_a, beta, b,
                                                                angular_b, atoms[atom]);
  }
  return result;
}

// Production s/p/d/f V reuses the compiler-owned one-electron DAG.  The
// dynamic-Jet implementation above remains the independent oracle and the
// explicit g-shell fallback.
Jet production_nuclear_attraction_cartesian(double alpha, const Vec3& a,
                                            const molecule::CartesianComponent& angular_a,
                                            std::size_t atom_a, double beta, const Vec3& b,
                                            const molecule::CartesianComponent& angular_b,
                                            std::size_t atom_b, const std::vector<Vec3>& atoms,
                                            const core::System& system) {
  const unsigned first = generated_component(angular_a);
  const unsigned second = generated_component(angular_b);
  const std::size_t ncoord = a[0].derivative.size();
  if (first >= 20 || second >= 20)
    return primitive_nuclear_attraction_cartesian(alpha, a, angular_a, beta, b, angular_b, atoms,
                                                  system);

  const auto pair = generated_one_electron_cpu::make_pair(
      alpha, beta, a[0].value, a[1].value, a[2].value, b[0].value, b[1].value, b[2].value);
  Jet result(0.0, ncoord);
  for (std::size_t atom = 0; atom < atoms.size(); ++atom) {
    const Vec3& center = atoms[atom];
    const double charge = static_cast<double>(system.atoms[atom].ionic_charge());
    const double value = generated_one_electron_cpu::attraction(
        pair, first, second, center[0].value, center[1].value, center[2].value);
    // The generated unit-charge V and its derivatives already include -1/r.
    result.value += charge * value;
    if (ncoord == 0) continue;

    const auto gradient = generated_one_electron_cpu::attraction_gradient(
        pair, first, second, center[0].value, center[1].value, center[2].value);
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double da = charge * gradient.first[axis];
      const double db = charge * gradient.second[axis];
      result.derivative[3 * atom_a + axis] += da;
      result.derivative[3 * atom_b + axis] += db;
      result.derivative[3 * atom + axis] -= da + db;
    }
  }
  return result;
}

Jet primitive_eri_cartesian(double alpha, const Vec3& a,
                            const molecule::CartesianComponent& angular_a, double beta,
                            const Vec3& b, const molecule::CartesianComponent& angular_b,
                            double gamma, const Vec3& c,
                            const molecule::CartesianComponent& angular_c, double delta,
                            const Vec3& d, const molecule::CartesianComponent& angular_d) {
  const double p = alpha + beta;
  const double q = gamma + delta;
  const double rho = p * q / (p + q);
  const Vec3 product_p = product_center(alpha, a, beta, b);
  const Vec3 product_q = product_center(gamma, c, delta, d);
  std::array<HermiteCoefficients, 3> first_coefficients{
      fill_hermite(angular_a[0], angular_b[0], product_p[0], a[0], b[0], alpha, beta),
      fill_hermite(angular_a[1], angular_b[1], product_p[1], a[1], b[1], alpha, beta),
      fill_hermite(angular_a[2], angular_b[2], product_p[2], a[2], b[2], alpha, beta)};
  std::array<HermiteCoefficients, 3> second_coefficients{
      fill_hermite(angular_c[0], angular_d[0], product_q[0], c[0], d[0], gamma, delta),
      fill_hermite(angular_c[1], angular_d[1], product_q[1], c[1], d[1], gamma, delta),
      fill_hermite(angular_c[2], angular_d[2], product_q[2], c[2], d[2], gamma, delta)};
  const unsigned maximum = angular_a[0] + angular_a[1] + angular_a[2] + angular_b[0] +
                           angular_b[1] + angular_b[2] + angular_c[0] + angular_c[1] +
                           angular_c[2] + angular_d[0] + angular_d[1] + angular_d[2];
  const CoulombAuxiliary auxiliary = fill_coulomb(maximum, rho, product_p, product_q);

  Jet value(0.0, a[0].derivative.size());
  for (unsigned t = 0; t <= angular_a[0] + angular_b[0]; ++t) {
    for (unsigned u = 0; u <= angular_a[1] + angular_b[1]; ++u) {
      for (unsigned v = 0; v <= angular_a[2] + angular_b[2]; ++v) {
        const Jet first = first_coefficients[0].at(angular_a[0], angular_b[0], t) *
                          first_coefficients[1].at(angular_a[1], angular_b[1], u) *
                          first_coefficients[2].at(angular_a[2], angular_b[2], v);
        for (unsigned tau = 0; tau <= angular_c[0] + angular_d[0]; ++tau) {
          for (unsigned nu = 0; nu <= angular_c[1] + angular_d[1]; ++nu) {
            for (unsigned phi = 0; phi <= angular_c[2] + angular_d[2]; ++phi) {
              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
              value = value + sign * first *
                                  second_coefficients[0].at(angular_c[0], angular_d[0], tau) *
                                  second_coefficients[1].at(angular_c[1], angular_d[1], nu) *
                                  second_coefficients[2].at(angular_c[2], angular_d[2], phi) *
                                  auxiliary.at(0, t + tau, u + nu, v + phi);
            }
          }
        }
      }
    }
  }
  const double prefactor = 2.0 * std::pow(std::numbers::pi, 2.5) / (p * q * std::sqrt(p + q));
  return prefactor * value;
}

// Values-only ERIs use the same scalar mathematical DAG as the generated
// CUDA shell-class kernels. Keep the dynamic recurrence above independent for
// derivative execution, unsupported angular momenta, and RawSource validation.
Jet production_eri_cartesian(double alpha, const Vec3& a,
                             const molecule::CartesianComponent& angular_a, double beta,
                             const Vec3& b, const molecule::CartesianComponent& angular_b,
                             double gamma, const Vec3& c,
                             const molecule::CartesianComponent& angular_c, double delta,
                             const Vec3& d, const molecule::CartesianComponent& angular_d) {
  const unsigned components[4]{
      generated_eri_cpu::component_index(angular_a[0], angular_a[1], angular_a[2]),
      generated_eri_cpu::component_index(angular_b[0], angular_b[1], angular_b[2]),
      generated_eri_cpu::component_index(angular_c[0], angular_c[1], angular_c[2]),
      generated_eri_cpu::component_index(angular_d[0], angular_d[1], angular_d[2])};
  if (a[0].derivative.empty() && components[0] < 10 && components[1] < 10 && components[2] < 10 &&
      components[3] < 10) {
    const double exponents[4]{alpha, beta, gamma, delta};
    const double centers[4][3]{{a[0].value, a[1].value, a[2].value},
                               {b[0].value, b[1].value, b[2].value},
                               {c[0].value, c[1].value, c[2].value},
                               {d[0].value, d[1].value, d[2].value}};
    return Jet(generated_eri_cpu::primitive(exponents, centers, components), 0);
  }
  return primitive_eri_cartesian(alpha, a, angular_a, beta, b, angular_b, gamma, c, angular_c,
                                 delta, d, angular_d);
}

double primitive_range_eri_cartesian(double alpha, const Vec3& a,
                                     const molecule::CartesianComponent& angular_a, double beta,
                                     const Vec3& b, const molecule::CartesianComponent& angular_b,
                                     double gamma, const Vec3& c,
                                     const molecule::CartesianComponent& angular_c, double delta,
                                     const Vec3& d, const molecule::CartesianComponent& angular_d,
                                     CoulombRange range, double omega) {
  const double p = alpha + beta;
  const double q = gamma + delta;
  const double rho = p * q / (p + q);
  const Vec3 product_p = product_center(alpha, a, beta, b);
  const Vec3 product_q = product_center(gamma, c, delta, d);
  std::array<HermiteCoefficients, 3> first_coefficients{
      fill_hermite(angular_a[0], angular_b[0], product_p[0], a[0], b[0], alpha, beta),
      fill_hermite(angular_a[1], angular_b[1], product_p[1], a[1], b[1], alpha, beta),
      fill_hermite(angular_a[2], angular_b[2], product_p[2], a[2], b[2], alpha, beta)};
  std::array<HermiteCoefficients, 3> second_coefficients{
      fill_hermite(angular_c[0], angular_d[0], product_q[0], c[0], d[0], gamma, delta),
      fill_hermite(angular_c[1], angular_d[1], product_q[1], c[1], d[1], gamma, delta),
      fill_hermite(angular_c[2], angular_d[2], product_q[2], c[2], d[2], gamma, delta)};
  const unsigned maximum = angular_a[0] + angular_a[1] + angular_a[2] + angular_b[0] +
                           angular_b[1] + angular_b[2] + angular_c[0] + angular_c[1] +
                           angular_c[2] + angular_d[0] + angular_d[1] + angular_d[2];
  const CoulombAuxiliary auxiliary =
      fill_range_coulomb(maximum, rho, product_p, product_q, range, omega);

  Jet value(0.0, 0);
  for (unsigned t = 0; t <= angular_a[0] + angular_b[0]; ++t) {
    for (unsigned u = 0; u <= angular_a[1] + angular_b[1]; ++u) {
      for (unsigned v = 0; v <= angular_a[2] + angular_b[2]; ++v) {
        const Jet first = first_coefficients[0].at(angular_a[0], angular_b[0], t) *
                          first_coefficients[1].at(angular_a[1], angular_b[1], u) *
                          first_coefficients[2].at(angular_a[2], angular_b[2], v);
        for (unsigned tau = 0; tau <= angular_c[0] + angular_d[0]; ++tau) {
          for (unsigned nu = 0; nu <= angular_c[1] + angular_d[1]; ++nu) {
            for (unsigned phi = 0; phi <= angular_c[2] + angular_d[2]; ++phi) {
              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
              value = value + sign * first *
                                  second_coefficients[0].at(angular_c[0], angular_d[0], tau) *
                                  second_coefficients[1].at(angular_c[1], angular_d[1], nu) *
                                  second_coefficients[2].at(angular_c[2], angular_d[2], phi) *
                                  auxiliary.at(0, t + tau, u + nu, v + phi);
            }
          }
        }
      }
    }
  }
  const double prefactor = 2.0 * std::pow(std::numbers::pi, 2.5) / (p * q * std::sqrt(p + q));
  return prefactor * value.value;
}

struct AoView {
  const core::Shell* shell{};
  molecule::CartesianComponent angular{};
  unsigned eri_component_index{};
  double component_normalization{};
};

std::vector<AoView> expand_cartesian_aos(const core::System& system) {
  std::vector<AoView> aos;
  aos.reserve(molecule::cartesian_ao_count(system));
  for (const core::Shell& shell : system.shells) {
    for (const molecule::CartesianComponent& component :
         molecule::cartesian_components(shell.angular_momentum)) {
      aos.push_back({&shell, component,
                     generated_eri_cpu::component_index(component[0], component[1], component[2]),
                     molecule::cartesian_component_normalization(component)});
    }
  }
  return aos;
}

struct GlobalExpansionTerm {
  std::size_t cartesian_ao{};
  double coefficient{};
};

using GlobalAoExpansion = std::vector<GlobalExpansionTerm>;

std::vector<GlobalAoExpansion> spherical_expansions(
    const core::System& system, std::vector<std::size_t>* shell_offsets = nullptr) {
  std::vector<GlobalAoExpansion> expansions;
  expansions.reserve(molecule::ao_count(system));
  if (shell_offsets != nullptr) {
    shell_offsets->clear();
    shell_offsets->reserve(system.shells.size() + 1);
    shell_offsets->push_back(0);
  }
  std::size_t cartesian_offset = 0;
  for (const core::Shell& shell : system.shells) {
    const std::vector<molecule::CartesianComponent> components =
        molecule::cartesian_components(shell.angular_momentum);
    for (const molecule::AoExpansion& shell_expansion :
         molecule::ao_expansions(shell.angular_momentum, GENERATIVEQC_BASIS_SPHERICAL)) {
      GlobalAoExpansion expansion;
      expansion.reserve(shell_expansion.size());
      for (const molecule::CartesianExpansionTerm& term : shell_expansion) {
        const auto component = std::find(components.begin(), components.end(), term.component);
        if (component == components.end()) {
          throw std::logic_error("spherical expansion references an unknown Cartesian AO");
        }
        expansion.push_back(
            {cartesian_offset + static_cast<std::size_t>(component - components.begin()),
             term.coefficient});
      }
      expansions.push_back(std::move(expansion));
    }
    cartesian_offset += components.size();
    if (shell_offsets != nullptr) shell_offsets->push_back(expansions.size());
  }
  return expansions;
}

std::vector<GlobalAoExpansion> public_ao_expansions(const core::System& system) {
  if (system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL) {
    return spherical_expansions(system);
  }
  std::vector<GlobalAoExpansion> expansions;
  const std::size_t count = molecule::cartesian_ao_count(system);
  expansions.reserve(count);
  for (std::size_t ao = 0; ao < count; ++ao) {
    expansions.push_back({{ao, 1.0}});
  }
  return expansions;
}

std::size_t matrix_index(std::size_t i, std::size_t j, std::size_t n) { return i * n + j; }

std::size_t three_center_index(std::size_t i, std::size_t j, std::size_t auxiliary, std::size_t n,
                               std::size_t naux) {
  return (i * n + j) * naux + auxiliary;
}

struct CartesianShellSpan {
  std::size_t shell_index{};
  std::size_t ao_begin{};
  std::size_t ao_count{};
  unsigned angular_momentum{};
};

std::vector<CartesianShellSpan> group_cartesian_shells(const core::System& system) {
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

// Contract one primitive shell triple (si, sj, sp) using hoisted Hermite and
// Coulomb/F12 auxiliary tables. Computes the exact same McMurchie-Davidson
// contraction as per-AO primitive_{f12_,}eri_cartesian while evaluating
// fill_hermite and fill_coulomb/fill_f12_geminal once per shell triple instead
// of once per Cartesian component triple (up to 21^3 = 9261x reduction for h).
template <class FillAuxFn>
void accumulate_shell_triple_3c(const std::vector<AoView>& orbital_aos,
                                const std::vector<AoView>& auxiliary_aos,
                                const CartesianShellSpan& span_i, const CartesianShellSpan& span_j,
                                const CartesianShellSpan& span_p, const Vec3& center_i,
                                const Vec3& center_j, const Vec3& center_p,
                                const core::Shell& shell_i, const core::Shell& shell_j,
                                const core::Shell& shell_p, std::size_t nbf, std::size_t naux,
                                std::size_t ncoord, FillAuxFn&& fill_aux,
                                std::vector<double>& out_val, std::vector<double>& out_deriv) {
  const unsigned la = span_i.angular_momentum;
  const unsigned lb = span_j.angular_momentum;
  const unsigned lc = span_p.angular_momentum;
  const unsigned lab = la + lb;
  const unsigned dim_ab = lab + 1;
  const std::size_t g_stride =
      static_cast<std::size_t>(dim_ab) * static_cast<std::size_t>(dim_ab) * dim_ab;
  const std::size_t tensor_size = nbf * nbf * naux;
  const bool same_shell = (span_i.shell_index == span_j.shell_index);

  std::vector<double> g_val(g_stride, 0.0);
  std::vector<double> g_deriv;
  std::vector<double> sum_deriv;
  if (ncoord > 0) {
    g_deriv.assign(g_stride * ncoord, 0.0);
    sum_deriv.assign(ncoord, 0.0);
  }

  for (const core::Primitive& prim_i : shell_i.primitives) {
    for (const core::Primitive& prim_j : shell_j.primitives) {
      const double p_exp = prim_i.exponent + prim_j.exponent;
      const Vec3 prod_p = product_center(prim_i.exponent, center_i, prim_j.exponent, center_j);
      const std::array<HermiteCoefficients, 3> h_ab{
          fill_hermite(la, lb, prod_p[0], center_i[0], center_j[0], prim_i.exponent,
                       prim_j.exponent),
          fill_hermite(la, lb, prod_p[1], center_i[1], center_j[1], prim_i.exponent,
                       prim_j.exponent),
          fill_hermite(la, lb, prod_p[2], center_i[2], center_j[2], prim_i.exponent,
                       prim_j.exponent)};
      const double cij = prim_i.coefficient * prim_j.coefficient;

      for (const core::Primitive& prim_p : shell_p.primitives) {
        const double q_exp = prim_p.exponent;
        const double rho = p_exp * q_exp / (p_exp + q_exp);
        const double prefactor =
            2.0 * std::pow(std::numbers::pi, 2.5) / (p_exp * q_exp * std::sqrt(p_exp + q_exp));
        const double prim_weight = prefactor * cij * prim_p.coefficient;
        const std::array<HermiteCoefficients, 3> h_c{
            fill_hermite(lc, 0, center_p[0], center_p[0], center_p[0], q_exp, 0.0),
            fill_hermite(lc, 0, center_p[1], center_p[1], center_p[1], q_exp, 0.0),
            fill_hermite(lc, 0, center_p[2], center_p[2], center_p[2], q_exp, 0.0)};
        const CoulombAuxiliary aux = fill_aux(lab + lc, rho, prod_p, center_p);

        for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
          const std::size_t p_idx = span_p.ao_begin + lp;
          const AoView& aux_ao = auxiliary_aos[p_idx];
          const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1], cz = aux_ao.angular[2];
          const double w_p = prim_weight * aux_ao.component_normalization;

          if (ncoord == 0) {
            for (unsigned t = 0; t <= lab; ++t) {
              for (unsigned u = 0; u + t <= lab; ++u) {
                for (unsigned v = 0; v + u + t <= lab; ++v) {
                  double acc = 0.0;
                  for (unsigned tau = 0; tau <= cx; ++tau) {
                    const double ex = h_c[0].at(cx, 0, tau).value;
                    if (ex == 0.0) continue;
                    for (unsigned nu = 0; nu <= cy; ++nu) {
                      const double ey = ex * h_c[1].at(cy, 0, nu).value;
                      if (ey == 0.0) continue;
                      for (unsigned phi = 0; phi <= cz; ++phi) {
                        const double ez = h_c[2].at(cz, 0, phi).value;
                        if (ez == 0.0) continue;
                        const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                        acc += sign * ey * ez * aux.at(0, t + tau, u + nu, v + phi).value;
                      }
                    }
                  }
                  g_val[(static_cast<std::size_t>(t) * dim_ab + u) * dim_ab + v] = acc;
                }
              }
            }
            for (std::size_t li = 0; li < span_i.ao_count; ++li) {
              const std::size_t i_idx = span_i.ao_begin + li;
              const AoView& ao_i = orbital_aos[i_idx];
              const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
              const double w_ip = w_p * ao_i.component_normalization;
              const std::size_t lj_start = same_shell ? li : 0;
              for (std::size_t lj = lj_start; lj < span_j.ao_count; ++lj) {
                const std::size_t j_idx = span_j.ao_begin + lj;
                const AoView& ao_j = orbital_aos[j_idx];
                const unsigned bx = ao_j.angular[0], by = ao_j.angular[1], bz = ao_j.angular[2];
                double sum = 0.0;
                for (unsigned t = 0; t <= ax + bx; ++t) {
                  const double ex = h_ab[0].at(ax, bx, t).value;
                  if (ex == 0.0) continue;
                  for (unsigned u = 0; u <= ay + by; ++u) {
                    const double ey = ex * h_ab[1].at(ay, by, u).value;
                    if (ey == 0.0) continue;
                    const double* g_row =
                        g_val.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                    for (unsigned v = 0; v <= az + bz; ++v) {
                      const double ez = h_ab[2].at(az, bz, v).value;
                      if (ez != 0.0) sum += ey * ez * g_row[v];
                    }
                  }
                }
                const double contrib = w_ip * ao_j.component_normalization * sum;
                out_val[three_center_index(i_idx, j_idx, p_idx, nbf, naux)] += contrib;
                if (i_idx != j_idx) {
                  out_val[three_center_index(j_idx, i_idx, p_idx, nbf, naux)] += contrib;
                }
              }
            }
          } else {
            // h_c is centered on (center_p, center_p) with beta=0, so its Hermite coefficients
            // are strictly constant with respect to nuclear coordinates (zero derivatives).
            // Flat preallocated buffers avoid O(L^6) per-iteration Jet heap allocations (#3602).
            for (unsigned t = 0; t <= lab; ++t) {
              for (unsigned u = 0; u + t <= lab; ++u) {
                for (unsigned v = 0; v + u + t <= lab; ++v) {
                  const std::size_t g_idx = (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab + v;
                  double acc_v = 0.0;
                  double* acc_d = g_deriv.data() + g_idx * ncoord;
                  std::fill_n(acc_d, ncoord, 0.0);
                  for (unsigned tau = 0; tau <= cx; ++tau) {
                    const double ex = h_c[0].at(cx, 0, tau).value;
                    if (ex == 0.0) continue;
                    for (unsigned nu = 0; nu <= cy; ++nu) {
                      const double ey = ex * h_c[1].at(cy, 0, nu).value;
                      if (ey == 0.0) continue;
                      for (unsigned phi = 0; phi <= cz; ++phi) {
                        const double ez = h_c[2].at(cz, 0, phi).value;
                        if (ez == 0.0) continue;
                        const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                        const double w_c = sign * ey * ez;
                        const Jet& aux_jet = aux.at(0, t + tau, u + nu, v + phi);
                        acc_v += w_c * aux_jet.value;
                        for (std::size_t c = 0; c < ncoord; ++c) {
                          acc_d[c] += w_c * aux_jet.derivative[c];
                        }
                      }
                    }
                  }
                  g_val[g_idx] = acc_v;
                }
              }
            }
            for (std::size_t li = 0; li < span_i.ao_count; ++li) {
              const std::size_t i_idx = span_i.ao_begin + li;
              const AoView& ao_i = orbital_aos[i_idx];
              const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
              const double w_ip = w_p * ao_i.component_normalization;
              const std::size_t lj_start = same_shell ? li : 0;
              for (std::size_t lj = lj_start; lj < span_j.ao_count; ++lj) {
                const std::size_t j_idx = span_j.ao_begin + lj;
                const AoView& ao_j = orbital_aos[j_idx];
                const unsigned bx = ao_j.angular[0], by = ao_j.angular[1], bz = ao_j.angular[2];
                double sum_v = 0.0;
                std::fill_n(sum_deriv.data(), ncoord, 0.0);
                for (unsigned t = 0; t <= ax + bx; ++t) {
                  const Jet& ex = h_ab[0].at(ax, bx, t);
                  const double ex_v = ex.value;
                  const double* ex_d = ex.derivative.data();
                  for (unsigned u = 0; u <= ay + by; ++u) {
                    const Jet& ey = h_ab[1].at(ay, by, u);
                    const double ey_v = ey.value;
                    const double* ey_d = ey.derivative.data();
                    const double exy_v = ex_v * ey_v;
                    const std::size_t row_base =
                        (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                    const double* gv_row = g_val.data() + row_base;
                    const double* gd_row = g_deriv.data() + row_base * ncoord;
                    for (unsigned v = 0; v <= az + bz; ++v) {
                      const Jet& ez = h_ab[2].at(az, bz, v);
                      const double ez_v = ez.value;
                      const double* ez_d = ez.derivative.data();
                      const double exyz_v = exy_v * ez_v;
                      const double gv = gv_row[v];
                      const double* gd = gd_row + v * ncoord;
                      sum_v += exyz_v * gv;
                      const double eyz_v = ey_v * ez_v;
                      const double exz_v = ex_v * ez_v;
                      for (std::size_t c = 0; c < ncoord; ++c) {
                        const double d_exyz = ex_d[c] * eyz_v + ey_d[c] * exz_v + ez_d[c] * exy_v;
                        sum_deriv[c] += d_exyz * gv + exyz_v * gd[c];
                      }
                    }
                  }
                }
                const double w_all = w_ip * ao_j.component_normalization;
                const std::size_t ijp = three_center_index(i_idx, j_idx, p_idx, nbf, naux);
                out_val[ijp] += w_all * sum_v;
                for (std::size_t c = 0; c < ncoord; ++c) {
                  out_deriv[c * tensor_size + ijp] += w_all * sum_deriv[c];
                }
                if (i_idx != j_idx) {
                  const std::size_t jip = three_center_index(j_idx, i_idx, p_idx, nbf, naux);
                  out_val[jip] += w_all * sum_v;
                  for (std::size_t c = 0; c < ncoord; ++c) {
                    out_deriv[c * tensor_size + jip] += w_all * sum_deriv[c];
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

std::size_t eri_index(std::size_t i, std::size_t j, std::size_t k, std::size_t l, std::size_t n) {
  return ((i * n + j) * n + k) * n + l;
}

template <typename Value>
void store_eri_symmetry(std::vector<Value>& eri, std::size_t n,
                        const std::array<std::size_t, 4>& indices, const Value& value) {
  for (const auto& permutation : eri_permutations(indices))
    eri[eri_index(permutation[0], permutation[1], permutation[2], permutation[3], n)] = value;
}

struct ValueEriComponent {
  std::array<std::size_t, 4> indices{};
  unsigned record{};
  double normalization{};
  double value{};
};

// Only scheduling/storage lives here. Product geometry, Boys values and every
// Cartesian component are lowered from the same compiler-owned scalar DAG.
// A dddd quartet has at most 6^4 components, independent of molecular size.
using ValueEriComponents = std::array<ValueEriComponent, 6 * 6 * 6 * 6>;

template <class Publish>
void for_each_shell_orbit(const std::vector<std::size_t>& offsets,
                          const std::array<std::size_t, 4>& shells, const Publish& publish) {
  const auto [si, sj, sk, sl] = shells;
  const bool same_pair = si == sk && sj == sl;
  for (std::size_t first = offsets[si]; first < offsets[si + 1]; ++first)
    for (std::size_t second = offsets[sj]; second < offsets[sj + 1]; ++second) {
      if (si == sj && second > first) continue;
      for (std::size_t third = offsets[sk]; third < offsets[sk + 1]; ++third)
        for (std::size_t fourth = offsets[sl]; fourth < offsets[sl + 1]; ++fourth) {
          if (sk == sl && fourth > third) continue;
          if (same_pair && (first < third || (first == third && second < fourth))) continue;
          publish(std::array{first, second, third, fourth});
        }
    }
}

std::size_t prepare_value_eri_components(const std::vector<AoView>& aos,
                                         const std::vector<std::size_t>& offsets,
                                         const std::array<std::size_t, 4>& shells,
                                         ValueEriComponents& components) {
  const auto [si, sj, sk, sl] = shells;
  const bool same_pair = si == sk && sj == sl;
  std::size_t count = 0;
  for (std::size_t i = offsets[si]; i < offsets[si + 1]; ++i) {
    for (std::size_t j = offsets[sj]; j < offsets[sj + 1]; ++j) {
      if (si == sj && j > i) continue;
      for (std::size_t k = offsets[sk]; k < offsets[sk + 1]; ++k) {
        for (std::size_t l = offsets[sl]; l < offsets[sl + 1]; ++l) {
          if (sk == sl && l > k) continue;
          if (same_pair && i * (i + 1) / 2 + j < k * (k + 1) / 2 + l) continue;
          const std::array<std::size_t, 4> indices{i, j, k, l};
          unsigned component_indices[4];
          for (unsigned slot = 0; slot < 4; ++slot) {
            component_indices[slot] = aos[indices[slot]].eri_component_index;
          }
          const double normalization =
              aos[i].component_normalization * aos[j].component_normalization *
              aos[k].component_normalization * aos[l].component_normalization;
          components[count++] = {indices, generated_eri_cpu::component_record(component_indices),
                                 normalization, 0.0};
        }
      }
    }
  }
  return count;
}

std::size_t build_value_eri_shell_quartet(const core::System& system,
                                          const std::vector<AoView>& aos,
                                          const std::vector<std::size_t>& offsets,
                                          const std::array<std::size_t, 4>& shell_indices,
                                          ValueEriComponents& components) {
  const std::size_t count = prepare_value_eri_components(aos, offsets, shell_indices, components);
  std::array<const core::Shell*, 4> shells;
  double centers[4][3];
  unsigned maximum_order = 0;
  for (unsigned slot = 0; slot < 4; ++slot) {
    shells[slot] = &system.shells[shell_indices[slot]];
    maximum_order += shells[slot]->angular_momentum;
    const auto& position = system.atoms[shells[slot]->atom_index].position;
    for (unsigned axis = 0; axis < 3; ++axis) centers[slot][axis] = position[axis];
  }
  generated_eri_cpu::CoulombValues coulomb;
  for (const core::Primitive& pi : shells[0]->primitives) {
    for (const core::Primitive& pj : shells[1]->primitives) {
      for (const core::Primitive& pk : shells[2]->primitives) {
        for (const core::Primitive& pl : shells[3]->primitives) {
          const double exponents[4]{pi.exponent, pj.exponent, pk.exponent, pl.exponent};
          const auto geometry = generated_eri_cpu::make_geometry(exponents, centers, maximum_order);
          generated_eri_cpu::prepare_coulomb(geometry, coulomb);
          for (std::size_t item = 0; item < count; ++item) {
            auto& component = components[item];
            const double weight = component.normalization * pi.coefficient * pj.coefficient *
                                  pk.coefficient * pl.coefficient;
            component.value +=
                weight * generated_eri_cpu::prepared_primitive(geometry, coulomb, component.record);
          }
        }
      }
    }
  }
  return count;
}

std::vector<std::size_t> cartesian_shell_offsets(const core::System& system) {
  std::vector<std::size_t> offsets{0};
  offsets.reserve(system.shells.size() + 1);
  for (const auto& shell : system.shells)
    offsets.push_back(offsets.back() + molecule::cartesian_count(shell.angular_momentum));
  return offsets;
}

template <typename Consumer>
void for_each_eri_shell_quartet(const core::System& system, Consumer&& consume) {
  for_each_unique_eri_quartet(system.shells.size(), consume);
}

template <typename Consumer>
void for_each_value_eri_shell_quartet(const core::System& system, const std::vector<AoView>& aos,
                                      const std::vector<std::size_t>& offsets, Consumer&& consume) {
  ValueEriComponents components;
  for_each_eri_shell_quartet(system, [&](const std::array<std::size_t, 4>& shells) {
    // Adding f/g must not make the remaining s/p/d quartets rebuild common
    // geometry and Boys values for every Cartesian component.
    if (std::any_of(shells.begin(), shells.end(),
                    [&](std::size_t shell) { return system.shells[shell].angular_momentum > 2; }))
      return;
    const std::size_t count =
        build_value_eri_shell_quartet(system, aos, offsets, shells, components);
    consume(shells, components, count);
  });
}

// Consume value-only recurrence tables in FP64 without allocating empty Jets.
// Keep the scalar/derivative primitive monolithic: factoring its Jet contraction
// changes compiler specialization and regresses complete force endpoints. Both
// consumers use fill_hermite/fill_coulomb as the sole recurrence owners.
double contract_prepared_eri_value(const std::array<HermiteCoefficients, 3>& first_coefficients,
                                   const std::array<HermiteCoefficients, 3>& second_coefficients,
                                   const CoulombAuxiliary& auxiliary,
                                   const molecule::CartesianComponent& angular_a,
                                   const molecule::CartesianComponent& angular_b,
                                   const molecule::CartesianComponent& angular_c,
                                   const molecule::CartesianComponent& angular_d) {
  double value = 0.0;
  for (unsigned bra_x = 0; bra_x <= angular_a[0] + angular_b[0]; ++bra_x) {
    for (unsigned bra_y = 0; bra_y <= angular_a[1] + angular_b[1]; ++bra_y) {
      for (unsigned bra_z = 0; bra_z <= angular_a[2] + angular_b[2]; ++bra_z) {
        const double first = first_coefficients[0].at(angular_a[0], angular_b[0], bra_x).value *
                             first_coefficients[1].at(angular_a[1], angular_b[1], bra_y).value *
                             first_coefficients[2].at(angular_a[2], angular_b[2], bra_z).value;
        for (unsigned ket_x = 0; ket_x <= angular_c[0] + angular_d[0]; ++ket_x) {
          for (unsigned ket_y = 0; ket_y <= angular_c[1] + angular_d[1]; ++ket_y) {
            for (unsigned ket_z = 0; ket_z <= angular_c[2] + angular_d[2]; ++ket_z) {
              const double sign = ((ket_x + ket_y + ket_z) & 1U) == 0 ? 1.0 : -1.0;
              value =
                  value + sign * first *
                              second_coefficients[0].at(angular_c[0], angular_d[0], ket_x).value *
                              second_coefficients[1].at(angular_c[1], angular_d[1], ket_y).value *
                              second_coefficients[2].at(angular_c[2], angular_d[2], ket_z).value *
                              auxiliary.at(0, bra_x + ket_x, bra_y + ket_y, bra_z + ket_z).value;
            }
          }
        }
      }
    }
  }
  return value;
}

struct PreparedCartesianEri {
  std::array<HermiteCoefficients, 3> first;
  std::array<HermiteCoefficients, 3> second;
  CoulombAuxiliary auxiliary;
  double prefactor{};
};

PreparedCartesianEri prepare_eri_cartesian(
    double alpha, const Vec3& center_a, const molecule::CartesianComponent& angular_a, double beta,
    const Vec3& center_b, const molecule::CartesianComponent& angular_b, double gamma,
    const Vec3& center_c, const molecule::CartesianComponent& angular_c, double delta,
    const Vec3& center_d, const molecule::CartesianComponent& angular_d, unsigned maximum) {
  const double bra_exponent = alpha + beta;
  const double ket_exponent = gamma + delta;
  const double coulomb_exponent = bra_exponent * ket_exponent / (bra_exponent + ket_exponent);
  const Vec3 product_p = product_center(alpha, center_a, beta, center_b);
  const Vec3 product_q = product_center(gamma, center_c, delta, center_d);
  std::array<HermiteCoefficients, 3> first_coefficients{
      fill_hermite(angular_a[0], angular_b[0], product_p[0], center_a[0], center_b[0], alpha, beta),
      fill_hermite(angular_a[1], angular_b[1], product_p[1], center_a[1], center_b[1], alpha, beta),
      fill_hermite(angular_a[2], angular_b[2], product_p[2], center_a[2], center_b[2], alpha,
                   beta)};
  std::array<HermiteCoefficients, 3> second_coefficients{
      fill_hermite(angular_c[0], angular_d[0], product_q[0], center_c[0], center_d[0], gamma,
                   delta),
      fill_hermite(angular_c[1], angular_d[1], product_q[1], center_c[1], center_d[1], gamma,
                   delta),
      fill_hermite(angular_c[2], angular_d[2], product_q[2], center_c[2], center_d[2], gamma,
                   delta)};
  auto auxiliary = fill_coulomb(maximum, coulomb_exponent, product_p, product_q);
  const double prefactor = 2.0 * std::pow(std::numbers::pi, 2.5) /
                           (bra_exponent * ket_exponent * std::sqrt(bra_exponent + ket_exponent));
  return {std::move(first_coefficients), std::move(second_coefficients), std::move(auxiliary),
          prefactor};
}

void build_f_value_eri_shell_quartet(const core::System& system, const std::vector<AoView>& aos,
                                     const std::vector<std::size_t>& offsets,
                                     const std::array<std::size_t, 4>& indices,
                                     std::vector<ValueEriComponent>& components) {
  std::array<const core::Shell*, 4> shells;
  std::array<Vec3, 4> centers;
  std::array<molecule::CartesianComponent, 4> maxima;
  unsigned maximum_order = 0;
  // Axis ceilings cover every component, but the radial order is the sum
  // of shell labels, not the sum of all three independent axis ceilings.
  for (unsigned slot = 0; slot < 4; ++slot) {
    shells[slot] = &system.shells[indices[slot]];
    maximum_order += shells[slot]->angular_momentum;
    maxima[slot].fill(shells[slot]->angular_momentum);
    const auto& position = system.atoms[shells[slot]->atom_index].position;
    for (unsigned axis = 0; axis < 3; ++axis) centers[slot][axis] = Jet(position[axis], 0);
  }
  // This invocation-local buffer holds at most 10^4 Cartesian components.
  // Only values use it; derivatives and g+ retain the scalar oracle schedule.
  components.clear();
  std::size_t component_bound = 1;
  for (unsigned slot = 0; slot < 4; ++slot)
    component_bound *= offsets[indices[slot] + 1] - offsets[indices[slot]];
  components.reserve(component_bound);
  for_each_shell_orbit(offsets, indices, [&](const auto& orbit) {
    const auto [first, second, third, fourth] = orbit;
    components.push_back({orbit, 0,
                          aos[first].component_normalization * aos[second].component_normalization *
                              aos[third].component_normalization *
                              aos[fourth].component_normalization,
                          0.0});
  });
  for (const auto& bra_first : shells[0]->primitives)
    for (const auto& bra_second : shells[1]->primitives)
      for (const auto& ket_first : shells[2]->primitives)
        for (const auto& ket_second : shells[3]->primitives) {
          // The existing recurrence is the scientific owner. Its full
          // Coulomb box and all Hermite prefixes are component-independent.
          const auto prepared = prepare_eri_cartesian(
              bra_first.exponent, centers[0], maxima[0], bra_second.exponent, centers[1], maxima[1],
              ket_first.exponent, centers[2], maxima[2], ket_second.exponent, centers[3], maxima[3],
              maximum_order);
          for (auto& component : components) {
            const auto& selected = component.indices;
            const double weight = component.normalization * bra_first.coefficient *
                                  bra_second.coefficient * ket_first.coefficient *
                                  ket_second.coefficient;
            component.value += weight * (prepared.prefactor *
                                         contract_prepared_eri_value(
                                             prepared.first, prepared.second, prepared.auxiliary,
                                             aos[selected[0]].angular, aos[selected[1]].angular,
                                             aos[selected[2]].angular, aos[selected[3]].angular));
          }
        }
}

template <typename Consumer>
void for_each_f_value_eri_shell_quartet(const core::System& system, const std::vector<AoView>& aos,
                                        Consumer&& consume) {
  const auto offsets = cartesian_shell_offsets(system);
  std::vector<ValueEriComponent> components;
  for_each_eri_shell_quartet(system, [&](const std::array<std::size_t, 4>& indices) {
    const auto maximum = std::max(
        {system.shells[indices[0]].angular_momentum, system.shells[indices[1]].angular_momentum,
         system.shells[indices[2]].angular_momentum, system.shells[indices[3]].angular_momentum});
    if (maximum != 3) return;
    build_f_value_eri_shell_quartet(system, aos, offsets, indices, components);
    consume(indices, std::span<const ValueEriComponent>(components), components.size());
  });
}

void build_f_value_eri_shell_quartets(const core::System& system, const std::vector<AoView>& aos,
                                      std::vector<double>& eri) {
  for_each_f_value_eri_shell_quartet(
      system, aos, [&](const auto&, auto components, std::size_t count) {
        for (std::size_t item = 0; item < count; ++item)
          store_eri_symmetry(eri, aos.size(), components[item].indices, components[item].value);
      });
}

void build_value_eri_shell_quartets(const core::System& system, const std::vector<AoView>& aos,
                                    std::vector<double>& eri) {
  const auto offsets = cartesian_shell_offsets(system);
  for_each_value_eri_shell_quartet(
      system, aos, offsets,
      [&](const auto&, const ValueEriComponents& components, std::size_t count) {
        for (std::size_t item = 0; item < count; ++item)
          store_eri_symmetry(eri, aos.size(), components[item].indices, components[item].value);
      });
}

// Invocation-local scratch, independent of molecular size. The unchanged scalar
// producer still evaluates each canonical Cartesian component exactly once.
using ValueEriCartesianBlock = std::array<double, 10 * 10 * 10 * 10>;
static_assert(sizeof(ValueEriCartesianBlock) == 80000);

std::size_t eri_block_index(const std::array<std::size_t, 4>& indices,
                            const std::array<std::size_t, 4>& begins,
                            const std::array<std::size_t, 4>& extents) {
  return (((indices[0] - begins[0]) * extents[1] + indices[1] - begins[1]) * extents[2] +
          indices[2] - begins[2]) *
             extents[3] +
         indices[3] - begins[3];
}

void assemble_value_eri_cartesian_block(std::span<const ValueEriComponent> components,
                                        std::size_t count, const std::array<std::size_t, 4>& begins,
                                        const std::array<std::size_t, 4>& extents,
                                        ValueEriCartesianBlock& block) {
  const std::size_t size = extents[0] * extents[1] * extents[2] * extents[3];
  std::fill_n(block.begin(), size, 0.0);
  for (std::size_t item = 0; item < count; ++item) {
    // Same-shell and identical-pair triangles omit components. Restore only
    // orbit members belonging to THIS ordered shell block, not other blocks.
    for (const auto& permutation : eri_permutations(components[item].indices)) {
      bool belongs = true;
      for (unsigned slot = 0; slot < 4; ++slot)
        belongs = belongs && permutation[slot] >= begins[slot] &&
                  permutation[slot] < begins[slot] + extents[slot];
      if (belongs) block[eri_block_index(permutation, begins, extents)] = components[item].value;
    }
  }
}

template <class Publish>
void project_value_eri_shell_quartet(const std::array<std::size_t, 4>& shells,
                                     const std::vector<std::size_t>& public_offsets,
                                     const std::vector<GlobalAoExpansion>& target_aos,
                                     const std::array<std::size_t, 4>& begins,
                                     const std::array<std::size_t, 4>& extents,
                                     const ValueEriCartesianBlock& block, const Publish& publish) {
  const auto [si, sj, sk, sl] = shells;
  const bool same_pair = si == sk && sj == sl;
  for (std::size_t p = public_offsets[si]; p < public_offsets[si + 1]; ++p) {
    for (std::size_t q = public_offsets[sj]; q < public_offsets[sj + 1]; ++q) {
      if (si == sj && q > p) continue;
      for (std::size_t r = public_offsets[sk]; r < public_offsets[sk + 1]; ++r) {
        for (std::size_t s = public_offsets[sl]; s < public_offsets[sl + 1]; ++s) {
          if (sk == sl && s > r) continue;
          // Shell-pair order need not be global AO-pair order. Apply the AO
          // triangle only to two IDENTICAL shell pairs, as the producer does.
          if (same_pair && p * (p + 1) / 2 + q < r * (r + 1) / 2 + s) continue;
          double value = 0.0;
          // Preserve transform_eri's expansion order and coefficient-product
          // association. Scattering one reduction can change the low bits of
          // other orbit members versus eight independently reduced outputs.
          for (const GlobalExpansionTerm& i : target_aos[p]) {
            for (const GlobalExpansionTerm& j : target_aos[q]) {
              for (const GlobalExpansionTerm& k : target_aos[r]) {
                for (const GlobalExpansionTerm& l : target_aos[s]) {
                  value += i.coefficient * j.coefficient * k.coefficient * l.coefficient *
                           block[eri_block_index(
                               {i.cartesian_ao, j.cartesian_ao, k.cartesian_ao, l.cartesian_ao},
                               begins, extents)];
                }
              }
            }
          }
          publish(std::array{p, q, r, s}, value);
        }
      }
    }
  }
}

template <class Publish>
void build_spherical_value_eri_shell_quartets(const core::System& system,
                                              const std::vector<AoView>& aos,
                                              const std::vector<GlobalAoExpansion>& target_aos,
                                              const std::vector<std::size_t>& public_offsets,
                                              const Publish& publish) {
  const auto offsets = cartesian_shell_offsets(system);
  ValueEriCartesianBlock block;
  const auto project = [&](const std::array<std::size_t, 4>& shells,
                           std::span<const ValueEriComponent> components, std::size_t count) {
    std::array<std::size_t, 4> begins, extents;
    for (unsigned slot = 0; slot < 4; ++slot) {
      begins[slot] = offsets[shells[slot]];
      extents[slot] = offsets[shells[slot] + 1] - begins[slot];
    }
    assemble_value_eri_cartesian_block(components, count, begins, extents, block);
    project_value_eri_shell_quartet(shells, public_offsets, target_aos, begins, extents, block,
                                    publish);
  };
  for_each_value_eri_shell_quartet(system, aos, offsets, project);
  for_each_f_value_eri_shell_quartet(system, aos, project);
}

void unpack_jets(const std::vector<Jet>& source, std::vector<double>& values,
                 std::vector<double>& derivatives, std::size_t ncoord) {
  values.resize(source.size());
  derivatives.resize(source.size() * ncoord);
  for (std::size_t item = 0; item < source.size(); ++item) {
    values[item] = source[item].value;
    for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate) {
      derivatives[coordinate * source.size() + item] = source[item].derivative[coordinate];
    }
  }
}

std::vector<double> transform_matrix(const double* source, std::size_t cartesian_count,
                                     const std::vector<GlobalAoExpansion>& target_aos) {
  const std::size_t target_count = target_aos.size();
  std::vector<double> transformed(target_count * target_count, 0.0);
  for (std::size_t p = 0; p < target_count; ++p) {
    for (std::size_t q = 0; q < target_count; ++q) {
      double value = 0.0;
      for (const GlobalExpansionTerm& i : target_aos[p]) {
        for (const GlobalExpansionTerm& j : target_aos[q]) {
          value += i.coefficient * j.coefficient *
                   source[matrix_index(i.cartesian_ao, j.cartesian_ao, cartesian_count)];
        }
      }
      transformed[matrix_index(p, q, target_count)] = value;
    }
  }
  return transformed;
}

std::vector<double> transform_eri(const double* source, std::size_t cartesian_count,
                                  const std::vector<GlobalAoExpansion>& target_aos,
                                  bool eightfold_symmetric = false) {
  const std::size_t target_count = target_aos.size();
  std::vector<double> transformed(target_count * target_count * target_count * target_count, 0.0);
  for (std::size_t p = 0; p < target_count; ++p) {
    const std::size_t second_end = eightfold_symmetric ? p + 1 : target_count;
    for (std::size_t q = 0; q < second_end; ++q) {
      for (std::size_t r = 0; r < second_end; ++r) {
        const std::size_t fourth_end =
            eightfold_symmetric ? (r == p ? q + 1 : r + 1) : target_count;
        for (std::size_t s = 0; s < fourth_end; ++s) {
          double value = 0.0;
          for (const GlobalExpansionTerm& i : target_aos[p]) {
            for (const GlobalExpansionTerm& j : target_aos[q]) {
              for (const GlobalExpansionTerm& k : target_aos[r]) {
                for (const GlobalExpansionTerm& l : target_aos[s]) {
                  value += i.coefficient * j.coefficient * k.coefficient * l.coefficient *
                           source[eri_index(i.cartesian_ao, j.cartesian_ao, k.cartesian_ao,
                                            l.cartesian_ao, cartesian_count)];
                }
              }
            }
          }
          // Only integral producers may assert this invariant. The generic
          // transform_integrals adapter must preserve arbitrary input tensors.
          // Physical-atom nuclear derivatives share the same eightfold orbit.
          if (eightfold_symmetric)
            store_eri_symmetry(transformed, target_count, {p, q, r, s}, value);
          else
            transformed[eri_index(p, q, r, s, target_count)] = value;
        }
      }
    }
  }
  return transformed;
}

std::vector<double> transform_three_center(
    const double* source, std::size_t cartesian_count, std::size_t cartesian_auxiliary_count,
    const std::vector<GlobalAoExpansion>& target_aos,
    const std::vector<GlobalAoExpansion>& target_auxiliary_aos) {
  const std::size_t target_count = target_aos.size();
  const std::size_t target_auxiliary_count = target_auxiliary_aos.size();
  std::vector<double> transformed(target_count * target_count * target_auxiliary_count, 0.0);
  for (std::size_t p = 0; p < target_count; ++p) {
    for (std::size_t q = 0; q < target_count; ++q) {
      for (std::size_t auxiliary = 0; auxiliary < target_auxiliary_count; ++auxiliary) {
        double value = 0.0;
        for (const GlobalExpansionTerm& i : target_aos[p]) {
          for (const GlobalExpansionTerm& j : target_aos[q]) {
            for (const GlobalExpansionTerm& item : target_auxiliary_aos[auxiliary]) {
              value += i.coefficient * j.coefficient * item.coefficient *
                       source[three_center_index(i.cartesian_ao, j.cartesian_ao, item.cartesian_ao,
                                                 cartesian_count, cartesian_auxiliary_count)];
            }
          }
        }
        transformed[three_center_index(p, q, auxiliary, target_count, target_auxiliary_count)] =
            value;
      }
    }
  }
  return transformed;
}

std::vector<double> pullback_matrix_weights(std::span<const double> source,
                                            std::size_t cartesian_count,
                                            const std::vector<GlobalAoExpansion>& public_aos) {
  std::vector<double> result(checked_product(cartesian_count, cartesian_count), 0.0);
  const std::size_t public_count = public_aos.size();
  for (std::size_t p = 0; p < public_count; ++p) {
    for (std::size_t q = 0; q < public_count; ++q) {
      const double weight = source[matrix_index(p, q, public_count)];
      if (weight == 0.0) continue;
      for (const GlobalExpansionTerm& i : public_aos[p]) {
        for (const GlobalExpansionTerm& j : public_aos[q]) {
          result[matrix_index(i.cartesian_ao, j.cartesian_ao, cartesian_count)] +=
              weight * i.coefficient * j.coefficient;
        }
      }
    }
  }
  return result;
}

std::vector<double> pullback_three_center_weights(
    std::span<const double> source, std::size_t cartesian_count,
    std::size_t cartesian_auxiliary_count, const std::vector<GlobalAoExpansion>& public_aos,
    const std::vector<GlobalAoExpansion>& public_auxiliary_aos) {
  const std::size_t cartesian_matrix = checked_product(cartesian_count, cartesian_count);
  std::vector<double> result(checked_product(cartesian_matrix, cartesian_auxiliary_count), 0.0);
  const std::size_t public_count = public_aos.size();
  const std::size_t public_auxiliary_count = public_auxiliary_aos.size();
  for (std::size_t p = 0; p < public_count; ++p) {
    for (std::size_t q = 0; q < public_count; ++q) {
      for (std::size_t auxiliary = 0; auxiliary < public_auxiliary_count; ++auxiliary) {
        const double weight =
            source[three_center_index(p, q, auxiliary, public_count, public_auxiliary_count)];
        if (weight == 0.0) continue;
        for (const GlobalExpansionTerm& i : public_aos[p]) {
          for (const GlobalExpansionTerm& j : public_aos[q]) {
            for (const GlobalExpansionTerm& item : public_auxiliary_aos[auxiliary]) {
              result[three_center_index(i.cartesian_ao, j.cartesian_ao, item.cartesian_ao,
                                        cartesian_count, cartesian_auxiliary_count)] +=
                  weight * i.coefficient * j.coefficient * item.coefficient;
            }
          }
        }
      }
    }
  }
  return result;
}
void require_matching_density_fitting_geometry(const core::System& orbital_system,
                                               const core::System& auxiliary_system) {
  if (orbital_system.atoms.size() != auxiliary_system.atoms.size()) {
    throw std::invalid_argument("orbital and auxiliary systems must contain the same atoms");
  }
  for (std::size_t atom = 0; atom < orbital_system.atoms.size(); ++atom) {
    const core::Atom& orbital = orbital_system.atoms[atom];
    const core::Atom& auxiliary = auxiliary_system.atoms[atom];
    if (orbital.atomic_number != auxiliary.atomic_number ||
        orbital.position != auxiliary.position) {
      throw std::invalid_argument("orbital and auxiliary systems must share exact geometry");
    }
  }
}

}  // namespace

namespace {

std::vector<double> contract_weighted_range_density_fitting_derivative_impl(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, std::span<const double> three_center_weights,
    double omega, [[maybe_unused]] std::size_t max_extra_doubles) {
  if (!std::isfinite(omega) || omega < 0.0)
    throw std::invalid_argument("DF range omega must be finite and nonnegative");
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);
  const std::size_t public_nbf = molecule::ao_count(orbital_system);
  const std::size_t public_naux = molecule::ao_count(auxiliary_system);
  const std::size_t public_matrix = checked_product(public_nbf, public_nbf);
  const std::size_t metric_size = checked_product(public_naux, public_naux);
  const std::size_t three_center_size = checked_product(public_matrix, public_naux);
  if (metric_weights.size() != metric_size || three_center_weights.size() != three_center_size) {
    throw std::invalid_argument("weighted DF derivative dimensions are inconsistent");
  }
  const auto finite = [](double value) { return std::isfinite(value); };
  if (!std::all_of(metric_weights.begin(), metric_weights.end(), finite) ||
      !std::all_of(three_center_weights.begin(), three_center_weights.end(), finite)) {
    throw std::invalid_argument("weighted DF derivative requires finite weights");
  }

  const bool generated_supported =
      std::all_of(orbital_system.shells.begin(), orbital_system.shells.end(),
                  [](const core::Shell& shell) { return shell.angular_momentum <= 3; }) &&
      std::all_of(auxiliary_system.shells.begin(), auxiliary_system.shells.end(),
                  [](const core::Shell& shell) { return shell.angular_momentum <= 3; });
  const std::size_t ncoord = checked_product(orbital_system.atoms.size(), std::size_t{3});
  if (!generated_supported) {
    const DensityFittingIntegralData full =
        build_density_fitting_integrals(orbital_system, auxiliary_system, true, omega);
    std::vector<double> result(ncoord, 0.0);
    for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate) {
      const double* dm = full.metric_derivative.data() + coordinate * metric_size;
      const double* db = full.three_center_derivative.data() + coordinate * three_center_size;
      double value = 0.0;
      for (std::size_t item = 0; item < metric_size; ++item)
        value += metric_weights[item] * dm[item];
      for (std::size_t item = 0; item < three_center_size; ++item)
        value += three_center_weights[item] * db[item];
      result[coordinate] = value;
    }
    return result;
  }

  const std::vector<GlobalAoExpansion> public_aos = public_ao_expansions(orbital_system);
  const std::vector<GlobalAoExpansion> public_auxiliary_aos =
      public_ao_expansions(auxiliary_system);
  const std::vector<AoView> orbital_aos = expand_cartesian_aos(orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(auxiliary_system);
  const std::size_t cartesian_nbf = orbital_aos.size();
  const std::size_t cartesian_naux = auxiliary_aos.size();
  const std::vector<double> cartesian_metric_weights =
      pullback_matrix_weights(metric_weights, cartesian_naux, public_auxiliary_aos);
  const std::vector<double> cartesian_three_center_weights = pullback_three_center_weights(
      three_center_weights, cartesian_nbf, cartesian_naux, public_aos, public_auxiliary_aos);

  using GeneratedAngular = generated_df_cpu::Angular;
  using GeneratedVec3 = generated_df_cpu::Vec3;
  const auto center = [&](std::size_t atom) {
    const auto& r = orbital_system.atoms[atom].position;
    return GeneratedVec3{r[0], r[1], r[2]};
  };
  const auto angular = [](const molecule::CartesianComponent& a) {
    return GeneratedAngular{a[0], a[1], a[2]};
  };
  std::vector<double> result(ncoord, 0.0);
  const auto scatter_into = [](std::vector<double>& target, std::size_t atom, double weight,
                               GeneratedVec3 value) {
    target[3 * atom] += weight * value.x;
    target[3 * atom + 1] += weight * value.y;
    target[3 * atom + 2] += weight * value.z;
  };
  const auto scatter = [&](std::size_t atom, double weight, GeneratedVec3 value) {
    scatter_into(result, atom, weight, value);
  };

#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  unsigned web_nthreads =
      runtime::web_threads::worker_count(std::max(cartesian_naux, cartesian_nbf));
  // Bound per-worker partial coordinate buffers to the caller's remaining
  // numeric budget, falling back to serial contraction when they do not fit.
  if (ncoord > 0) {
    const std::size_t budget_workers = max_extra_doubles / ncoord;
    if (budget_workers < web_nthreads) web_nthreads = static_cast<unsigned>(budget_workers);
  }
  if (web_nthreads > 1U) {
    std::vector<std::vector<double>> partials(web_nthreads, std::vector<double>(ncoord, 0.0));
    runtime::web_threads::run_parallel(web_nthreads, [&](unsigned tid, unsigned active) {
      auto& local = partials[tid];
      for (std::size_t p = tid; p < cartesian_naux; p += active) {
        const AoView& first = auxiliary_aos[p];
        const auto first_center = center(first.shell->atom_index);
        for (std::size_t q = 0; q < cartesian_naux; ++q) {
          const double external = cartesian_metric_weights[matrix_index(p, q, cartesian_naux)];
          if (external == 0.0) continue;
          const AoView& second = auxiliary_aos[q];
          const auto second_center = center(second.shell->atom_index);
          const double component_factor =
              first.component_normalization * second.component_normalization;
          for (const auto& first_primitive : first.shell->primitives) {
            for (const auto& second_primitive : second.shell->primitives) {
              const double weight = external * component_factor * first_primitive.coefficient *
                                    second_primitive.coefficient;
              const auto response = generated_df_cpu::metric_derivative(
                  first_primitive.exponent, first_center, angular(first.angular),
                  second_primitive.exponent, second_center, angular(second.angular), omega);
              scatter_into(local, first.shell->atom_index, weight, response.first);
              scatter_into(local, second.shell->atom_index, weight, response.third);
            }
          }
        }
      }
      for (std::size_t i = tid; i < cartesian_nbf; i += active) {
        const AoView& first = orbital_aos[i];
        const auto first_center = center(first.shell->atom_index);
        for (std::size_t j = 0; j < cartesian_nbf; ++j) {
          const AoView& second = orbital_aos[j];
          const auto second_center = center(second.shell->atom_index);
          for (std::size_t p = 0; p < cartesian_naux; ++p) {
            const double external = cartesian_three_center_weights[three_center_index(
                i, j, p, cartesian_nbf, cartesian_naux)];
            if (external == 0.0) continue;
            const AoView& auxiliary = auxiliary_aos[p];
            const auto auxiliary_center = center(auxiliary.shell->atom_index);
            const double component_factor = first.component_normalization *
                                            second.component_normalization *
                                            auxiliary.component_normalization;
            for (const auto& first_primitive : first.shell->primitives) {
              for (const auto& second_primitive : second.shell->primitives) {
                for (const auto& auxiliary_primitive : auxiliary.shell->primitives) {
                  const double weight = external * component_factor * first_primitive.coefficient *
                                        second_primitive.coefficient *
                                        auxiliary_primitive.coefficient;
                  const auto response = generated_df_cpu::three_center_derivative(
                      first_primitive.exponent, first_center, angular(first.angular),
                      second_primitive.exponent, second_center, angular(second.angular),
                      auxiliary_primitive.exponent, auxiliary_center, angular(auxiliary.angular),
                      omega);
                  scatter_into(local, first.shell->atom_index, weight, response.first);
                  scatter_into(local, second.shell->atom_index, weight, response.second);
                  scatter_into(local, auxiliary.shell->atom_index, weight, response.third);
                }
              }
            }
          }
        }
      }
    });
    for (const auto& local : partials)
      for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate)
        result[coordinate] += local[coordinate];
    return result;
  }
#endif

  for (std::size_t p = 0; p < cartesian_naux; ++p) {
    const AoView& first = auxiliary_aos[p];
    const auto first_center = center(first.shell->atom_index);
    for (std::size_t q = 0; q < cartesian_naux; ++q) {
      const double external = cartesian_metric_weights[matrix_index(p, q, cartesian_naux)];
      if (external == 0.0) continue;
      const AoView& second = auxiliary_aos[q];
      const auto second_center = center(second.shell->atom_index);
      const double component_factor =
          first.component_normalization * second.component_normalization;
      for (const auto& first_primitive : first.shell->primitives) {
        for (const auto& second_primitive : second.shell->primitives) {
          const double weight = external * component_factor * first_primitive.coefficient *
                                second_primitive.coefficient;
          const auto response = generated_df_cpu::metric_derivative(
              first_primitive.exponent, first_center, angular(first.angular),
              second_primitive.exponent, second_center, angular(second.angular), omega);
          scatter(first.shell->atom_index, weight, response.first);
          scatter(second.shell->atom_index, weight, response.third);
        }
      }
    }
  }

  for (std::size_t i = 0; i < cartesian_nbf; ++i) {
    const AoView& first = orbital_aos[i];
    const auto first_center = center(first.shell->atom_index);
    for (std::size_t j = 0; j < cartesian_nbf; ++j) {
      const AoView& second = orbital_aos[j];
      const auto second_center = center(second.shell->atom_index);
      for (std::size_t p = 0; p < cartesian_naux; ++p) {
        const double external = cartesian_three_center_weights[three_center_index(
            i, j, p, cartesian_nbf, cartesian_naux)];
        if (external == 0.0) continue;
        const AoView& auxiliary = auxiliary_aos[p];
        const auto auxiliary_center = center(auxiliary.shell->atom_index);
        const double component_factor = first.component_normalization *
                                        second.component_normalization *
                                        auxiliary.component_normalization;
        for (const auto& first_primitive : first.shell->primitives) {
          for (const auto& second_primitive : second.shell->primitives) {
            for (const auto& auxiliary_primitive : auxiliary.shell->primitives) {
              const double weight = external * component_factor * first_primitive.coefficient *
                                    second_primitive.coefficient * auxiliary_primitive.coefficient;
              const auto response = generated_df_cpu::three_center_derivative(
                  first_primitive.exponent, first_center, angular(first.angular),
                  second_primitive.exponent, second_center, angular(second.angular),
                  auxiliary_primitive.exponent, auxiliary_center, angular(auxiliary.angular),
                  omega);
              scatter(first.shell->atom_index, weight, response.first);
              scatter(second.shell->atom_index, weight, response.second);
              scatter(auxiliary.shell->atom_index, weight, response.third);
            }
          }
        }
      }
    }
  }
  return result;
}

}  // namespace

std::vector<double> contract_weighted_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, std::span<const double> three_center_weights) {
  return contract_weighted_range_density_fitting_derivative(
      orbital_system, auxiliary_system, metric_weights, three_center_weights, 0.0);
}

std::vector<double> contract_weighted_range_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> metric_weights, std::span<const double> three_center_weights,
    double omega) {
  return contract_weighted_range_density_fitting_derivative_impl(
      orbital_system, auxiliary_system, metric_weights, three_center_weights, omega,
      std::numeric_limits<std::size_t>::max());
}

DensityFittingIntegralData build_density_fitting_integrals(const core::System& orbital_system,
                                                           const core::System& auxiliary_system,
                                                           bool include_derivatives, double omega) {
  if (!std::isfinite(omega) || omega < 0.0)
    throw std::invalid_argument("DF range omega must be finite and nonnegative");
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);

  DensityFittingIntegralData cartesian;
  cartesian.nbf = molecule::cartesian_ao_count(orbital_system);
  cartesian.naux = molecule::cartesian_ao_count(auxiliary_system);
  cartesian.ncoord = include_derivatives ? orbital_system.atoms.size() * 3 : 0;
  const std::vector<AoView> orbital_aos = expand_cartesian_aos(orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(auxiliary_system);

  const bool generated_supported =
      std::all_of(orbital_aos.begin(), orbital_aos.end(),
                  [](const AoView& ao) { return ao.shell->angular_momentum <= 3; }) &&
      std::all_of(auxiliary_aos.begin(), auxiliary_aos.end(),
                  [](const AoView& ao) { return ao.shell->angular_momentum <= 3; });
  const bool generated_derivatives = include_derivatives && generated_supported;
  const bool generated_values = !include_derivatives && generated_supported;
  if (omega > 0.0 && !generated_supported)
    throw std::invalid_argument("long-range DF requires generated s/p/d/f coverage");
  if (generated_derivatives) {
    using GeneratedAngular = generated_df_cpu::Angular;
    using GeneratedVec3 = generated_df_cpu::Vec3;
    auto center = [&](std::size_t atom) {
      const auto& r = orbital_system.atoms[atom].position;
      return GeneratedVec3{r[0], r[1], r[2]};
    };
    auto angular = [](const molecule::CartesianComponent& a) {
      return GeneratedAngular{a[0], a[1], a[2]};
    };
    auto scatter = [](std::vector<double>& derivative, std::size_t stride, std::size_t item,
                      std::size_t atom, double weight, GeneratedVec3 value) {
      derivative[(3 * atom) * stride + item] += weight * value.x;
      derivative[(3 * atom + 1) * stride + item] += weight * value.y;
      derivative[(3 * atom + 2) * stride + item] += weight * value.z;
    };

    const std::size_t metric_size = cartesian.naux * cartesian.naux;
    cartesian.metric.assign(metric_size, 0.0);
    cartesian.metric_derivative.assign(cartesian.ncoord * metric_size, 0.0);
    for (std::size_t p = 0; p < cartesian.naux; ++p) {
      const AoView& first = auxiliary_aos[p];
      const auto first_center = center(first.shell->atom_index);
      for (std::size_t q = 0; q < cartesian.naux; ++q) {
        const AoView& second = auxiliary_aos[q];
        const auto second_center = center(second.shell->atom_index);
        const std::size_t item = matrix_index(p, q, cartesian.naux);
        const double component_factor =
            first.component_normalization * second.component_normalization;
        for (const auto& first_primitive : first.shell->primitives) {
          for (const auto& second_primitive : second.shell->primitives) {
            const double weight =
                component_factor * first_primitive.coefficient * second_primitive.coefficient;
            const auto response = generated_df_cpu::metric_derivative(
                first_primitive.exponent, first_center, angular(first.angular),
                second_primitive.exponent, second_center, angular(second.angular), omega);
            cartesian.metric[item] += weight * response.value;
            scatter(cartesian.metric_derivative, metric_size, item, first.shell->atom_index, weight,
                    response.first);
            scatter(cartesian.metric_derivative, metric_size, item, second.shell->atom_index,
                    weight, response.third);
          }
        }
      }
    }

    const std::size_t tensor_size = cartesian.nbf * cartesian.nbf * cartesian.naux;
    cartesian.three_center.assign(tensor_size, 0.0);
    cartesian.three_center_derivative.assign(cartesian.ncoord * tensor_size, 0.0);
    for (std::size_t i = 0; i < cartesian.nbf; ++i) {
      const AoView& first = orbital_aos[i];
      const auto first_center = center(first.shell->atom_index);
      for (std::size_t j = 0; j < cartesian.nbf; ++j) {
        const AoView& second = orbital_aos[j];
        const auto second_center = center(second.shell->atom_index);
        for (std::size_t p = 0; p < cartesian.naux; ++p) {
          const AoView& auxiliary = auxiliary_aos[p];
          const auto auxiliary_center = center(auxiliary.shell->atom_index);
          const std::size_t item = three_center_index(i, j, p, cartesian.nbf, cartesian.naux);
          const double component_factor = first.component_normalization *
                                          second.component_normalization *
                                          auxiliary.component_normalization;
          for (const auto& first_primitive : first.shell->primitives) {
            for (const auto& second_primitive : second.shell->primitives) {
              for (const auto& auxiliary_primitive : auxiliary.shell->primitives) {
                const double weight = component_factor * first_primitive.coefficient *
                                      second_primitive.coefficient *
                                      auxiliary_primitive.coefficient;
                const auto response = generated_df_cpu::three_center_derivative(
                    first_primitive.exponent, first_center, angular(first.angular),
                    second_primitive.exponent, second_center, angular(second.angular),
                    auxiliary_primitive.exponent, auxiliary_center, angular(auxiliary.angular),
                    omega);
                cartesian.three_center[item] += weight * response.value;
                scatter(cartesian.three_center_derivative, tensor_size, item,
                        first.shell->atom_index, weight, response.first);
                scatter(cartesian.three_center_derivative, tensor_size, item,
                        second.shell->atom_index, weight, response.second);
                scatter(cartesian.three_center_derivative, tensor_size, item,
                        auxiliary.shell->atom_index, weight, response.third);
              }
            }
          }
        }
      }
    }
  } else if (generated_values) {
    using GeneratedAngular = generated_df_cpu::Angular;
    using GeneratedVec3 = generated_df_cpu::Vec3;
    auto center = [&](std::size_t atom) {
      const auto& r = orbital_system.atoms[atom].position;
      return GeneratedVec3{r[0], r[1], r[2]};
    };
    auto angular = [](const molecule::CartesianComponent& a) {
      return GeneratedAngular{a[0], a[1], a[2]};
    };

    // Mirror the symmetric lower triangle to halve CPU 2c/3c generation work
    // and guarantee bit-exact symmetry before M^(-1/2) orthonormalization.
    const std::size_t metric_size = cartesian.naux * cartesian.naux;
    cartesian.metric.assign(metric_size, 0.0);
    for (std::size_t p = 0; p < cartesian.naux; ++p) {
      const AoView& first = auxiliary_aos[p];
      const auto first_center = center(first.shell->atom_index);
      for (std::size_t q = 0; q <= p; ++q) {
        const AoView& second = auxiliary_aos[q];
        const auto second_center = center(second.shell->atom_index);
        const double component_factor =
            first.component_normalization * second.component_normalization;
        double value = 0.0;
        for (const auto& first_primitive : first.shell->primitives) {
          for (const auto& second_primitive : second.shell->primitives) {
            const double weight =
                component_factor * first_primitive.coefficient * second_primitive.coefficient;
            value += weight * generated_df_cpu::metric_value(
                                  first_primitive.exponent, first_center, angular(first.angular),
                                  second_primitive.exponent, second_center, angular(second.angular),
                                  omega);
          }
        }
        cartesian.metric[matrix_index(p, q, cartesian.naux)] = value;
        if (q != p) cartesian.metric[matrix_index(q, p, cartesian.naux)] = value;
      }
    }

    const std::size_t tensor_size = cartesian.nbf * cartesian.nbf * cartesian.naux;
    cartesian.three_center.assign(tensor_size, 0.0);
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    pairs.reserve(cartesian.nbf * (cartesian.nbf + 1) / 2);
    for (std::size_t i = 0; i < cartesian.nbf; ++i) {
      for (std::size_t j = 0; j <= i; ++j) pairs.emplace_back(i, j);
    }
    run_df_host_parallel(pairs.size(), [&](unsigned tid, unsigned active) {
      for (std::size_t idx = tid; idx < pairs.size(); idx += active) {
        const auto [i, j] = pairs[idx];
        const AoView& first = orbital_aos[i];
        const auto first_center = center(first.shell->atom_index);
        const AoView& second = orbital_aos[j];
        const auto second_center = center(second.shell->atom_index);
        for (std::size_t p = 0; p < cartesian.naux; ++p) {
          const AoView& auxiliary = auxiliary_aos[p];
          const auto auxiliary_center = center(auxiliary.shell->atom_index);
          const double component_factor = first.component_normalization *
                                          second.component_normalization *
                                          auxiliary.component_normalization;
          double value = 0.0;
          for (const auto& first_primitive : first.shell->primitives) {
            for (const auto& second_primitive : second.shell->primitives) {
              for (const auto& auxiliary_primitive : auxiliary.shell->primitives) {
                const double weight = component_factor * first_primitive.coefficient *
                                      second_primitive.coefficient *
                                      auxiliary_primitive.coefficient;
                value +=
                    weight * generated_df_cpu::three_center_value(
                                 first_primitive.exponent, first_center, angular(first.angular),
                                 second_primitive.exponent, second_center, angular(second.angular),
                                 auxiliary_primitive.exponent, auxiliary_center,
                                 angular(auxiliary.angular), omega);
              }
            }
          }
          cartesian.three_center[three_center_index(i, j, p, cartesian.nbf, cartesian.naux)] =
              value;
          if (j != i)
            cartesian.three_center[three_center_index(j, i, p, cartesian.nbf, cartesian.naux)] =
                value;
        }
      }
    });
  } else {
    std::vector<Vec3> atom_coordinates;
    atom_coordinates.reserve(orbital_system.atoms.size());
    for (std::size_t atom = 0; atom < orbital_system.atoms.size(); ++atom) {
      Vec3 position;
      for (std::size_t axis = 0; axis < 3; ++axis) {
        const double coordinate = orbital_system.atoms[atom].position[axis];
        position[axis] = include_derivatives
                             ? Jet::variable(coordinate, cartesian.ncoord, atom * 3 + axis)
                             : Jet(coordinate, 0);
      }
      atom_coordinates.push_back(std::move(position));
    }

    const molecule::CartesianComponent zero_angular{0, 0, 0};
    const std::size_t metric_size = cartesian.naux * cartesian.naux;
    cartesian.metric.assign(metric_size, 0.0);
    if (cartesian.ncoord > 0) {
      cartesian.metric_derivative.assign(cartesian.ncoord * metric_size, 0.0);
    }
    std::vector<std::pair<std::size_t, std::size_t>> metric_pairs;
    metric_pairs.reserve(cartesian.naux * (cartesian.naux + 1) / 2);
    for (std::size_t p = 0; p < cartesian.naux; ++p) {
      for (std::size_t q = p; q < cartesian.naux; ++q) metric_pairs.emplace_back(p, q);
    }
    run_df_host_parallel(metric_pairs.size(), [&](unsigned tid, unsigned active) {
      for (std::size_t idx = tid; idx < metric_pairs.size(); idx += active) {
        const auto [p, q] = metric_pairs[idx];
        const AoView& first_auxiliary = auxiliary_aos[p];
        const Vec3& first_center = atom_coordinates[first_auxiliary.shell->atom_index];
        const AoView& second_auxiliary = auxiliary_aos[q];
        const Vec3& second_center = atom_coordinates[second_auxiliary.shell->atom_index];
        Jet value(0.0, cartesian.ncoord);
        const double component_factor =
            first_auxiliary.component_normalization * second_auxiliary.component_normalization;
        for (const core::Primitive& first_primitive : first_auxiliary.shell->primitives) {
          for (const core::Primitive& second_primitive : second_auxiliary.shell->primitives) {
            const double weight =
                component_factor * first_primitive.coefficient * second_primitive.coefficient;
            value =
                value + weight * primitive_eri_cartesian(first_primitive.exponent, first_center,
                                                         first_auxiliary.angular, 0.0, first_center,
                                                         zero_angular, second_primitive.exponent,
                                                         second_center, second_auxiliary.angular,
                                                         0.0, second_center, zero_angular);
          }
        }
        const std::size_t pq = matrix_index(p, q, cartesian.naux);
        cartesian.metric[pq] = value.value;
        for (std::size_t c = 0; c < cartesian.ncoord; ++c) {
          cartesian.metric_derivative[c * metric_size + pq] = value.derivative[c];
        }
        if (q != p) {
          const std::size_t qp = matrix_index(q, p, cartesian.naux);
          cartesian.metric[qp] = value.value;
          for (std::size_t c = 0; c < cartesian.ncoord; ++c) {
            cartesian.metric_derivative[c * metric_size + qp] = value.derivative[c];
          }
        }
      }
    });

    const std::size_t tensor_size = cartesian.nbf * cartesian.nbf * cartesian.naux;
    cartesian.three_center.assign(tensor_size, 0.0);
    if (cartesian.ncoord > 0) {
      cartesian.three_center_derivative.assign(cartesian.ncoord * tensor_size, 0.0);
    }
    const auto orb_spans = group_cartesian_shells(orbital_system);
    const auto aux_spans = group_cartesian_shells(auxiliary_system);
    std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
    shell_pairs.reserve(orb_spans.size() * (orb_spans.size() + 1) / 2);
    for (std::size_t si = 0; si < orb_spans.size(); ++si) {
      for (std::size_t sj = si; sj < orb_spans.size(); ++sj) shell_pairs.emplace_back(si, sj);
    }
    run_df_host_parallel(shell_pairs.size(), [&](unsigned tid, unsigned active) {
      for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
        const auto [si, sj] = shell_pairs[idx];
        const auto& span_i = orb_spans[si];
        const auto& span_j = orb_spans[sj];
        const core::Shell& shell_i = orbital_system.shells[si];
        const core::Shell& shell_j = orbital_system.shells[sj];
        const Vec3& center_i = atom_coordinates[shell_i.atom_index];
        const Vec3& center_j = atom_coordinates[shell_j.atom_index];
        for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
          const core::Shell& shell_p = auxiliary_system.shells[sp];
          const Vec3& center_p = atom_coordinates[shell_p.atom_index];
          accumulate_shell_triple_3c(
              orbital_aos, auxiliary_aos, span_i, span_j, aux_spans[sp], center_i, center_j,
              center_p, shell_i, shell_j, shell_p, cartesian.nbf, cartesian.naux, cartesian.ncoord,
              [](unsigned max_ang, double rho, const Vec3& prod_p, const Vec3& cen_p) {
                return fill_coulomb(max_ang, rho, prod_p, cen_p);
              },
              cartesian.three_center, cartesian.three_center_derivative);
        }
      }
    });
  }

  const std::vector<GlobalAoExpansion> target_orbital_aos = public_ao_expansions(orbital_system);
  const std::vector<GlobalAoExpansion> target_auxiliary_aos =
      public_ao_expansions(auxiliary_system);
  if (target_orbital_aos.size() == cartesian.nbf && target_auxiliary_aos.size() == cartesian.naux) {
    return cartesian;
  }

  DensityFittingIntegralData transformed;
  transformed.nbf = target_orbital_aos.size();
  transformed.naux = target_auxiliary_aos.size();
  transformed.ncoord = cartesian.ncoord;
  transformed.metric =
      transform_matrix(cartesian.metric.data(), cartesian.naux, target_auxiliary_aos);
  transformed.three_center =
      transform_three_center(cartesian.three_center.data(), cartesian.nbf, cartesian.naux,
                             target_orbital_aos, target_auxiliary_aos);
  const std::size_t cartesian_metric_size = cartesian.naux * cartesian.naux;
  const std::size_t cartesian_three_center_size = cartesian.nbf * cartesian.nbf * cartesian.naux;
  transformed.metric_derivative.reserve(transformed.ncoord * transformed.naux * transformed.naux);
  transformed.three_center_derivative.reserve(transformed.ncoord * transformed.nbf *
                                              transformed.nbf * transformed.naux);
  for (std::size_t coordinate = 0; coordinate < transformed.ncoord; ++coordinate) {
    std::vector<double> metric_derivative =
        transform_matrix(cartesian.metric_derivative.data() + coordinate * cartesian_metric_size,
                         cartesian.naux, target_auxiliary_aos);
    std::vector<double> three_center_derivative = transform_three_center(
        cartesian.three_center_derivative.data() + coordinate * cartesian_three_center_size,
        cartesian.nbf, cartesian.naux, target_orbital_aos, target_auxiliary_aos);
    transformed.metric_derivative.insert(transformed.metric_derivative.end(),
                                         metric_derivative.begin(), metric_derivative.end());
    transformed.three_center_derivative.insert(transformed.three_center_derivative.end(),
                                               three_center_derivative.begin(),
                                               three_center_derivative.end());
  }
  return transformed;
}

std::vector<double> contract_weighted_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system,
    std::span<const double> three_center_weights, std::span<const double> metric_weights,
    std::size_t maximum_bytes, double omega) {
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);
  if (!maximum_bytes)
    throw std::invalid_argument("density-fitting derivative contraction requires a memory budget");
  const auto supported = [](const core::Shell& shell) { return shell.angular_momentum <= 3; };
  if (!std::all_of(orbital_system.shells.begin(), orbital_system.shells.end(), supported) ||
      !std::all_of(auxiliary_system.shells.begin(), auxiliary_system.shells.end(), supported))
    throw std::invalid_argument("bounded DF derivative requires generated s/p/d/f coverage");
  const auto nc = molecule::cartesian_ao_count(orbital_system);
  const auto na = molecule::cartesian_ao_count(auxiliary_system);
  const auto three = checked_product(checked_product(nc, nc), na);
  const auto metric = checked_product(na, na);
  const auto coordinates = checked_product(orbital_system.atoms.size(), std::size_t{3});
  auto remaining = maximum_bytes / sizeof(double);
  for (const auto elements : {three, metric, coordinates}) {
    if (elements > remaining)
      throw std::length_error("density-fitting derivative weights exceed memory budget");
    remaining -= elements;
  }
  // The canonical entry consumes generated derivatives directly. Preserve its
  // metric-first argument order; this compatibility overload is three-center-first.
  return contract_weighted_range_density_fitting_derivative_impl(
      orbital_system, auxiliary_system, metric_weights, three_center_weights, omega, remaining);
}

DensityFittingIntegralData transform_density_fitting_integrals(
    const DensityFittingIntegralData& cartesian, const core::System& orbital_system,
    const core::System& auxiliary_system) {
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);
  const std::size_t cartesian_nbf = molecule::cartesian_ao_count(orbital_system);
  const std::size_t cartesian_naux = molecule::cartesian_ao_count(auxiliary_system);
  const std::size_t ncoord = orbital_system.atoms.size() * 3;
  const std::size_t metric_size = cartesian_naux * cartesian_naux;
  const std::size_t tensor_size = cartesian_nbf * cartesian_nbf * cartesian_naux;
  // A fused consumer may omit both derivative tensors. Partial omission is
  // invalid because the two arrays describe the same physical coordinate set.
  const bool derivatives =
      !cartesian.metric_derivative.empty() || !cartesian.three_center_derivative.empty();
  if (cartesian.nbf != cartesian_nbf || cartesian.naux != cartesian_naux ||
      cartesian.ncoord != ncoord || cartesian.metric.size() != metric_size ||
      cartesian.three_center.size() != tensor_size ||
      (derivatives && (cartesian.metric_derivative.size() != ncoord * metric_size ||
                       cartesian.three_center_derivative.size() != ncoord * tensor_size))) {
    throw std::invalid_argument("Cartesian density-fitting tensor dimensions are inconsistent");
  }

  const std::vector<GlobalAoExpansion> target_orbital_aos = public_ao_expansions(orbital_system);
  const std::vector<GlobalAoExpansion> target_auxiliary_aos =
      public_ao_expansions(auxiliary_system);
  if (target_orbital_aos.size() == cartesian_nbf && target_auxiliary_aos.size() == cartesian_naux) {
    return cartesian;
  }

  DensityFittingIntegralData transformed;
  transformed.nbf = target_orbital_aos.size();
  transformed.naux = target_auxiliary_aos.size();
  transformed.ncoord = ncoord;
  transformed.metric =
      transform_matrix(cartesian.metric.data(), cartesian_naux, target_auxiliary_aos);
  transformed.three_center =
      transform_three_center(cartesian.three_center.data(), cartesian_nbf, cartesian_naux,
                             target_orbital_aos, target_auxiliary_aos);
  if (!derivatives) return transformed;
  transformed.metric_derivative.reserve(ncoord * transformed.naux * transformed.naux);
  transformed.three_center_derivative.reserve(ncoord * transformed.nbf * transformed.nbf *
                                              transformed.naux);
  for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate) {
    const std::vector<double> metric_derivative =
        transform_matrix(cartesian.metric_derivative.data() + coordinate * metric_size,
                         cartesian_naux, target_auxiliary_aos);
    const std::vector<double> three_center_derivative = transform_three_center(
        cartesian.three_center_derivative.data() + coordinate * tensor_size, cartesian_nbf,
        cartesian_naux, target_orbital_aos, target_auxiliary_aos);
    transformed.metric_derivative.insert(transformed.metric_derivative.end(),
                                         metric_derivative.begin(), metric_derivative.end());
    transformed.three_center_derivative.insert(transformed.three_center_derivative.end(),
                                               three_center_derivative.begin(),
                                               three_center_derivative.end());
  }
  return transformed;
}

DensityFittingIntegralData build_f12_density_fitting_integrals(
    const core::System& orbital_system, const core::System& auxiliary_system, GeminalProduct op,
    const FittedSlater& left, const FittedSlater& right, bool include_derivatives) {
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);

  DensityFittingIntegralData cartesian;
  cartesian.nbf = molecule::cartesian_ao_count(orbital_system);
  cartesian.naux = molecule::cartesian_ao_count(auxiliary_system);
  const std::size_t jet_ncoord = include_derivatives ? orbital_system.atoms.size() * 3 : 0;
  cartesian.ncoord = orbital_system.atoms.size() * 3;
  const std::vector<AoView> orbital_aos = expand_cartesian_aos(orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(auxiliary_system);

  std::vector<Vec3> atom_coordinates;
  atom_coordinates.reserve(orbital_system.atoms.size());
  for (std::size_t atom = 0; atom < orbital_system.atoms.size(); ++atom) {
    Vec3 position;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double coordinate = orbital_system.atoms[atom].position[axis];
      position[axis] = include_derivatives ? Jet::variable(coordinate, jet_ncoord, atom * 3 + axis)
                                           : Jet(coordinate, 0);
    }
    atom_coordinates.push_back(std::move(position));
  }

  const molecule::CartesianComponent zero_angular{0, 0, 0};
  const std::size_t metric_size = cartesian.naux * cartesian.naux;
  cartesian.metric.assign(metric_size, 0.0);
  if (jet_ncoord > 0) {
    cartesian.metric_derivative.assign(jet_ncoord * metric_size, 0.0);
  }
  std::vector<std::pair<std::size_t, std::size_t>> metric_pairs;
  metric_pairs.reserve(cartesian.naux * (cartesian.naux + 1) / 2);
  for (std::size_t p = 0; p < cartesian.naux; ++p) {
    for (std::size_t q = p; q < cartesian.naux; ++q) metric_pairs.emplace_back(p, q);
  }
  run_df_host_parallel(metric_pairs.size(), [&](unsigned tid, unsigned active) {
    for (std::size_t idx = tid; idx < metric_pairs.size(); idx += active) {
      const auto [p, q] = metric_pairs[idx];
      const AoView& first_auxiliary = auxiliary_aos[p];
      const Vec3& first_center = atom_coordinates[first_auxiliary.shell->atom_index];
      const AoView& second_auxiliary = auxiliary_aos[q];
      const Vec3& second_center = atom_coordinates[second_auxiliary.shell->atom_index];
      Jet value(0.0, jet_ncoord);
      const double component_factor =
          first_auxiliary.component_normalization * second_auxiliary.component_normalization;
      for (const core::Primitive& first_primitive : first_auxiliary.shell->primitives) {
        for (const core::Primitive& second_primitive : second_auxiliary.shell->primitives) {
          const double weight =
              component_factor * first_primitive.coefficient * second_primitive.coefficient;
          value =
              value + weight * primitive_f12_eri_cartesian(
                                   first_primitive.exponent, first_center, first_auxiliary.angular,
                                   0.0, first_center, zero_angular, second_primitive.exponent,
                                   second_center, second_auxiliary.angular, 0.0, second_center,
                                   zero_angular, op, left, right);
        }
      }
      const std::size_t pq = matrix_index(p, q, cartesian.naux);
      cartesian.metric[pq] = value.value;
      for (std::size_t c = 0; c < jet_ncoord; ++c) {
        cartesian.metric_derivative[c * metric_size + pq] = value.derivative[c];
      }
      if (q != p) {
        const std::size_t qp = matrix_index(q, p, cartesian.naux);
        cartesian.metric[qp] = value.value;
        for (std::size_t c = 0; c < jet_ncoord; ++c) {
          cartesian.metric_derivative[c * metric_size + qp] = value.derivative[c];
        }
      }
    }
  });

  const std::size_t tensor_size = cartesian.nbf * cartesian.nbf * cartesian.naux;
  cartesian.three_center.assign(tensor_size, 0.0);
  if (jet_ncoord > 0) {
    cartesian.three_center_derivative.assign(jet_ncoord * tensor_size, 0.0);
  }
  const auto orb_spans = group_cartesian_shells(orbital_system);
  const auto aux_spans = group_cartesian_shells(auxiliary_system);
  std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
  shell_pairs.reserve(orb_spans.size() * (orb_spans.size() + 1) / 2);
  for (std::size_t si = 0; si < orb_spans.size(); ++si) {
    for (std::size_t sj = si; sj < orb_spans.size(); ++sj) shell_pairs.emplace_back(si, sj);
  }
  run_df_host_parallel(shell_pairs.size(), [&](unsigned tid, unsigned active) {
    for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
      const auto [si, sj] = shell_pairs[idx];
      const auto& span_i = orb_spans[si];
      const auto& span_j = orb_spans[sj];
      const core::Shell& shell_i = orbital_system.shells[si];
      const core::Shell& shell_j = orbital_system.shells[sj];
      const Vec3& center_i = atom_coordinates[shell_i.atom_index];
      const Vec3& center_j = atom_coordinates[shell_j.atom_index];
      for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
        const core::Shell& shell_p = auxiliary_system.shells[sp];
        const Vec3& center_p = atom_coordinates[shell_p.atom_index];
        accumulate_shell_triple_3c(
            orbital_aos, auxiliary_aos, span_i, span_j, aux_spans[sp], center_i, center_j, center_p,
            shell_i, shell_j, shell_p, cartesian.nbf, cartesian.naux, jet_ncoord,
            [&](unsigned max_ang, double rho, const Vec3& prod_p, const Vec3& cen_p) {
              return fill_f12_geminal(max_ang, rho, prod_p, cen_p, op, left, right);
            },
            cartesian.three_center, cartesian.three_center_derivative);
      }
    }
  });

  auto result = transform_density_fitting_integrals(cartesian, orbital_system, auxiliary_system);
  result.ncoord = jet_ncoord;
  return result;
}

std::vector<double> contract_weighted_f12_density_fitting_derivative(
    const core::System& orbital_system, const core::System& auxiliary_system, GeminalProduct op,
    const FittedSlater& left, const FittedSlater& right, std::span<const double> metric_weights,
    std::span<const double> three_center_weights) {
  require_matching_density_fitting_geometry(orbital_system, auxiliary_system);
  const std::size_t public_nbf = molecule::ao_count(orbital_system);
  const std::size_t public_naux = molecule::ao_count(auxiliary_system);
  const std::size_t public_matrix = checked_product(public_nbf, public_nbf);
  const std::size_t metric_size = checked_product(public_naux, public_naux);
  const std::size_t three_center_size = checked_product(public_matrix, public_naux);
  if ((!metric_weights.empty() && metric_weights.size() != metric_size) ||
      (!three_center_weights.empty() && three_center_weights.size() != three_center_size)) {
    throw std::invalid_argument("weighted F12 DF derivative dimensions are inconsistent");
  }
  const auto finite = [](double value) { return std::isfinite(value); };
  if (!std::all_of(metric_weights.begin(), metric_weights.end(), finite) ||
      !std::all_of(three_center_weights.begin(), three_center_weights.end(), finite)) {
    throw std::invalid_argument("weighted F12 DF derivative requires finite weights");
  }

  const std::size_t ncoord = checked_product(orbital_system.atoms.size(), std::size_t{3});
  std::vector<double> result(ncoord, 0.0);
  if (metric_weights.empty() && three_center_weights.empty()) {
    return result;
  }

  const std::vector<GlobalAoExpansion> public_aos = public_ao_expansions(orbital_system);
  const std::vector<GlobalAoExpansion> public_auxiliary_aos =
      public_ao_expansions(auxiliary_system);
  const std::vector<AoView> orbital_aos = expand_cartesian_aos(orbital_system);
  const std::vector<AoView> auxiliary_aos = expand_cartesian_aos(auxiliary_system);
  const std::size_t cartesian_nbf = orbital_aos.size();
  const std::size_t cartesian_naux = auxiliary_aos.size();
  const molecule::CartesianComponent zero_angular{0, 0, 0};

  auto make_local_center = [&](std::size_t atom, std::size_t local_ncoord,
                               std::size_t slot_offset) {
    Vec3 position;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      position[axis] = Jet::variable(orbital_system.atoms[atom].position[axis], local_ncoord,
                                     slot_offset + axis);
    }
    return position;
  };

  if (!metric_weights.empty()) {
    const std::vector<double> cartesian_metric_weights =
        pullback_matrix_weights(metric_weights, cartesian_naux, public_auxiliary_aos);
    for (std::size_t p = 0; p < cartesian_naux; ++p) {
      const AoView& first_aux = auxiliary_aos[p];
      const std::size_t atom_a = first_aux.shell->atom_index;
      for (std::size_t q = p; q < cartesian_naux; ++q) {
        const AoView& second_aux = auxiliary_aos[q];
        const std::size_t atom_b = second_aux.shell->atom_index;
        // Translation invariance: two-center integral on a single atom has zero nuclear gradient.
        if (atom_a == atom_b) continue;
        const double external =
            (p == q) ? cartesian_metric_weights[matrix_index(p, q, cartesian_naux)]
                     : (cartesian_metric_weights[matrix_index(p, q, cartesian_naux)] +
                        cartesian_metric_weights[matrix_index(q, p, cartesian_naux)]);
        if (external == 0.0) continue;

        const Vec3 first_center = make_local_center(atom_a, 6, 0);
        const Vec3 second_center = make_local_center(atom_b, 6, 3);
        Jet value(0.0, 6);
        const double component_factor =
            first_aux.component_normalization * second_aux.component_normalization;
        for (const core::Primitive& first_primitive : first_aux.shell->primitives) {
          for (const core::Primitive& second_primitive : second_aux.shell->primitives) {
            const double weight =
                component_factor * first_primitive.coefficient * second_primitive.coefficient;
            value = value + weight * primitive_f12_eri_cartesian(
                                         first_primitive.exponent, first_center, first_aux.angular,
                                         0.0, first_center, zero_angular, second_primitive.exponent,
                                         second_center, second_aux.angular, 0.0, second_center,
                                         zero_angular, op, left, right);
          }
        }
        for (std::size_t axis = 0; axis < 3; ++axis) {
          result[3 * atom_a + axis] += external * value.derivative[axis];
          result[3 * atom_b + axis] += external * value.derivative[3 + axis];
        }
      }
    }
  }

  if (!three_center_weights.empty()) {
    const std::vector<double> cartesian_three_center_weights = pullback_three_center_weights(
        three_center_weights, cartesian_nbf, cartesian_naux, public_aos, public_auxiliary_aos);
    const auto orb_spans = group_cartesian_shells(orbital_system);
    const auto aux_spans = group_cartesian_shells(auxiliary_system);
    std::vector<std::pair<std::size_t, std::size_t>> shell_pairs;
    shell_pairs.reserve(orb_spans.size() * (orb_spans.size() + 1) / 2);
    for (std::size_t si = 0; si < orb_spans.size(); ++si) {
      for (std::size_t sj = si; sj < orb_spans.size(); ++sj) shell_pairs.emplace_back(si, sj);
    }
    // Allocate per-worker coordinate buffers up front so workers touch disjoint slices.
    const unsigned nthreads = df_host_worker_count(shell_pairs.size());
    std::vector<std::vector<double>> partials(nthreads, std::vector<double>(ncoord, 0.0));
    run_df_host_parallel_workers(nthreads, [&](unsigned tid, unsigned active) {
      auto& local = partials[tid];
      std::vector<Jet> g_jet;
      for (std::size_t idx = tid; idx < shell_pairs.size(); idx += active) {
        const auto [si, sj] = shell_pairs[idx];
        const auto& span_i = orb_spans[si];
        const auto& span_j = orb_spans[sj];
        const core::Shell& shell_i = orbital_system.shells[si];
        const core::Shell& shell_j = orbital_system.shells[sj];
        const std::size_t atom_a = shell_i.atom_index;
        const std::size_t atom_b = shell_j.atom_index;
        const unsigned la = span_i.angular_momentum;
        const unsigned lb = span_j.angular_momentum;
        const unsigned lab = la + lb;
        const unsigned dim_ab = lab + 1;
        const bool same_shell = (si == sj);
        const std::size_t g_stride =
            static_cast<std::size_t>(dim_ab) * static_cast<std::size_t>(dim_ab) * dim_ab;
        if (g_jet.size() < g_stride) g_jet.resize(g_stride, Jet(0.0, 9));

        const Vec3 first_center = make_local_center(atom_a, 9, 0);
        const Vec3 second_center = make_local_center(atom_b, 9, 3);
        for (std::size_t sp = 0; sp < aux_spans.size(); ++sp) {
          const auto& span_p = aux_spans[sp];
          const core::Shell& shell_p = auxiliary_system.shells[sp];
          const std::size_t atom_c = shell_p.atom_index;
          if (atom_a == atom_b && atom_b == atom_c) continue;
          // Skip shell triple completely if all contracted weights vanish.
          bool any_nonzero = false;
          for (std::size_t li = 0; li < span_i.ao_count && !any_nonzero; ++li) {
            const std::size_t i = span_i.ao_begin + li;
            for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count && !any_nonzero; ++lj) {
              const std::size_t j = span_j.ao_begin + lj;
              for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
                const std::size_t p = span_p.ao_begin + lp;
                const double ext = (i == j) ? cartesian_three_center_weights[three_center_index(
                                                  i, j, p, cartesian_nbf, cartesian_naux)]
                                            : (cartesian_three_center_weights[three_center_index(
                                                   i, j, p, cartesian_nbf, cartesian_naux)] +
                                               cartesian_three_center_weights[three_center_index(
                                                   j, i, p, cartesian_nbf, cartesian_naux)]);
                if (ext != 0.0) {
                  any_nonzero = true;
                  break;
                }
              }
            }
          }
          if (!any_nonzero) continue;

          const unsigned lc = span_p.angular_momentum;
          const Vec3 auxiliary_center = make_local_center(atom_c, 9, 6);
          Jet triple_acc(0.0, 9);
          for (const core::Primitive& prim_i : shell_i.primitives) {
            for (const core::Primitive& prim_j : shell_j.primitives) {
              const double p_exp = prim_i.exponent + prim_j.exponent;
              const Vec3 prod_p =
                  product_center(prim_i.exponent, first_center, prim_j.exponent, second_center);
              const std::array<HermiteCoefficients, 3> h_ab{
                  fill_hermite(la, lb, prod_p[0], first_center[0], second_center[0],
                               prim_i.exponent, prim_j.exponent),
                  fill_hermite(la, lb, prod_p[1], first_center[1], second_center[1],
                               prim_i.exponent, prim_j.exponent),
                  fill_hermite(la, lb, prod_p[2], first_center[2], second_center[2],
                               prim_i.exponent, prim_j.exponent)};
              const double cij = prim_i.coefficient * prim_j.coefficient;
              for (const core::Primitive& prim_p : shell_p.primitives) {
                const double q_exp = prim_p.exponent;
                const double rho = p_exp * q_exp / (p_exp + q_exp);
                const double prefactor = 2.0 * std::pow(std::numbers::pi, 2.5) /
                                         (p_exp * q_exp * std::sqrt(p_exp + q_exp));
                const double prim_weight = prefactor * cij * prim_p.coefficient;
                const std::array<HermiteCoefficients, 3> h_c{
                    fill_hermite(lc, 0, auxiliary_center[0], auxiliary_center[0],
                                 auxiliary_center[0], q_exp, 0.0),
                    fill_hermite(lc, 0, auxiliary_center[1], auxiliary_center[1],
                                 auxiliary_center[1], q_exp, 0.0),
                    fill_hermite(lc, 0, auxiliary_center[2], auxiliary_center[2],
                                 auxiliary_center[2], q_exp, 0.0)};
                const CoulombAuxiliary aux =
                    fill_f12_geminal(lab + lc, rho, prod_p, auxiliary_center, op, left, right);

                for (std::size_t lp = 0; lp < span_p.ao_count; ++lp) {
                  const std::size_t p = span_p.ao_begin + lp;
                  const AoView& aux_ao = auxiliary_aos[p];
                  const unsigned cx = aux_ao.angular[0], cy = aux_ao.angular[1],
                                 cz = aux_ao.angular[2];
                  const double w_p = prim_weight * aux_ao.component_normalization;
                  // Build G_p(t,u,v) once for this auxiliary component.
                  for (unsigned t = 0; t <= lab; ++t) {
                    for (unsigned u = 0; u + t <= lab; ++u) {
                      for (unsigned v = 0; v + u + t <= lab; ++v) {
                        Jet acc(0.0, 9);
                        for (unsigned tau = 0; tau <= cx; ++tau) {
                          const Jet& ex = h_c[0].at(cx, 0, tau);
                          if (ex.value == 0.0) continue;
                          for (unsigned nu = 0; nu <= cy; ++nu) {
                            const Jet& ey = h_c[1].at(cy, 0, nu);
                            if (ey.value == 0.0) continue;
                            const Jet exy = ex * ey;
                            for (unsigned phi = 0; phi <= cz; ++phi) {
                              const Jet& ez = h_c[2].at(cz, 0, phi);
                              if (ez.value == 0.0) continue;
                              const double sign = ((tau + nu + phi) & 1U) == 0 ? 1.0 : -1.0;
                              acc = acc + sign * exy * ez * aux.at(0, t + tau, u + nu, v + phi);
                            }
                          }
                        }
                        g_jet[(static_cast<std::size_t>(t) * dim_ab + u) * dim_ab + v] =
                            std::move(acc);
                      }
                    }
                  }
                  for (std::size_t li = 0; li < span_i.ao_count; ++li) {
                    const std::size_t i = span_i.ao_begin + li;
                    const AoView& ao_i = orbital_aos[i];
                    const unsigned ax = ao_i.angular[0], ay = ao_i.angular[1], az = ao_i.angular[2];
                    const double w_ip = w_p * ao_i.component_normalization;
                    for (std::size_t lj = same_shell ? li : 0; lj < span_j.ao_count; ++lj) {
                      const std::size_t j = span_j.ao_begin + lj;
                      const double ext = (i == j)
                                             ? cartesian_three_center_weights[three_center_index(
                                                   i, j, p, cartesian_nbf, cartesian_naux)]
                                             : (cartesian_three_center_weights[three_center_index(
                                                    i, j, p, cartesian_nbf, cartesian_naux)] +
                                                cartesian_three_center_weights[three_center_index(
                                                    j, i, p, cartesian_nbf, cartesian_naux)]);
                      if (ext == 0.0) continue;
                      const AoView& ao_j = orbital_aos[j];
                      const unsigned bx = ao_j.angular[0], by = ao_j.angular[1],
                                     bz = ao_j.angular[2];
                      Jet sum(0.0, 9);
                      for (unsigned t = 0; t <= ax + bx; ++t) {
                        const Jet& ex = h_ab[0].at(ax, bx, t);
                        for (unsigned u = 0; u <= ay + by; ++u) {
                          const Jet exy = ex * h_ab[1].at(ay, by, u);
                          const Jet* g_row =
                              g_jet.data() + (static_cast<std::size_t>(t) * dim_ab + u) * dim_ab;
                          for (unsigned v = 0; v <= az + bz; ++v) {
                            sum = sum + exy * h_ab[2].at(az, bz, v) * g_row[v];
                          }
                        }
                      }
                      triple_acc = triple_acc + (ext * w_ip * ao_j.component_normalization) * sum;
                    }
                  }
                }
              }
            }
          }
          for (std::size_t axis = 0; axis < 3; ++axis) {
            local[3 * atom_a + axis] += triple_acc.derivative[axis];
            local[3 * atom_b + axis] += triple_acc.derivative[3 + axis];
            local[3 * atom_c + axis] += triple_acc.derivative[6 + axis];
          }
        }
      }
    });
    for (const auto& local : partials) {
      for (std::size_t c = 0; c < ncoord; ++c) result[c] += local[c];
    }
  }

  return result;
}

void position_integrals(const core::System& system, std::span<double> output) {
  const auto count = molecule::ao_count(system);
  const auto matrix_size = checked_product(count, count);
  if (!count || output.size() != checked_product(3, matrix_size))
    throw std::invalid_argument("position output must contain three square AO matrices");
  const auto cartesian = expand_cartesian_aos(system);
  const auto public_aos = public_ao_expansions(system);
  std::vector<Vec3> centers;
  for (const auto& atom : system.atoms)
    centers.push_back(
        {Jet(atom.position[0], 0), Jet(atom.position[1], 0), Jet(atom.position[2], 0)});
  for (std::size_t first = 0; first < count; ++first) {
    for (std::size_t second = 0; second <= first; ++second) {
      std::array<double, 3> values{};
      for (const auto& left : public_aos[first]) {
        const auto& bra = cartesian[left.cartesian_ao];
        const auto& bra_center = centers[bra.shell->atom_index];
        for (const auto& right : public_aos[second]) {
          const auto& ket = cartesian[right.cartesian_ao];
          const auto& ket_center = centers[ket.shell->atom_index];
          const auto factor = left.coefficient * right.coefficient * bra.component_normalization *
                              ket.component_normalization;
          for (const auto& bra_primitive : bra.shell->primitives) {
            for (const auto& ket_primitive : ket.shell->primitives) {
              const auto weight = factor * bra_primitive.coefficient * ket_primitive.coefficient;
              const auto overlap = production_overlap_value_cartesian(
                  bra_primitive.exponent, bra_center, bra.angular, ket_primitive.exponent,
                  ket_center, ket.angular);
              for (std::size_t axis = 0; axis < 3; ++axis) {
                auto raised = ket.angular;
                ++raised[axis];
                // r = (r - B) + B: raise the polynomial, not its normalization.
                values[axis] += weight * (production_overlap_value_cartesian(
                                              bra_primitive.exponent, bra_center, bra.angular,
                                              ket_primitive.exponent, ket_center, raised) +
                                          ket_center[axis].value * overlap);
              }
            }
          }
        }
      }
      for (std::size_t axis = 0; axis < 3; ++axis) {
        output[axis * matrix_size + first * count + second] = values[axis];
        output[axis * matrix_size + second * count + first] = values[axis];
      }
    }
  }
}

std::size_t cross_overlap_workspace_bytes(const core::System& target, const core::System& source) {
  struct Side {
    std::size_t payload, build_workspace, maximum_angular;
  };
  const auto describe = [](const core::System& system) {
    Side side{checked_product(system.atoms.size(), sizeof(Vec3)), 0, 0};
    const bool spherical = system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL;
    for (const auto& shell : system.shells) {
      const auto angular = shell.angular_momentum;
      side.maximum_angular = std::max(side.maximum_angular, std::size_t{angular});
      const auto cart = molecule::cartesian_count(angular);
      const auto public_aos = molecule::shell_ao_count(angular, system.basis_representation);
      const auto terms = spherical ? cart : 1;
      side.payload = checked_sum(side.payload, checked_product(cart, sizeof(AoView)));
      const auto expansion_bytes = sizeof(GlobalAoExpansion) + terms * sizeof(GlobalExpansionTerm);
      side.payload = checked_sum(side.payload, checked_product(public_aos, expansion_bytes));
      const auto components = checked_product(cart, sizeof(molecule::CartesianComponent));
      auto build = components;
      // Spherical construction temporarily owns both component lists and the
      // shell-local expansions before packing into the retained global map.
      if (spherical) {
        const auto shell_terms =
            angular > 5   ? std::max(terms, molecule::kMaximumF12AoExpansionTerms)
            : angular > 3 ? std::max(terms, molecule::kMaximumAuxiliaryAoExpansionTerms)
                          : terms;
        const auto local_expansion_bytes =
            sizeof(molecule::AoExpansion) + shell_terms * sizeof(molecule::CartesianExpansionTerm);
        build = checked_sum(checked_product(2, components),
                            checked_product(public_aos, local_expansion_bytes));
        if (angular > 3) build = checked_sum(build, checked_product(cart, sizeof(double)));
      }
      side.build_workspace = std::max(side.build_workspace, build);
    }
    return side;
  };
  const auto left = describe(target), right = describe(source);
  std::size_t recurrence_bytes{};
  if (left.maximum_angular > 3 || right.maximum_angular > 3) {
    // High-angular compatibility evaluates one Cartesian axis at a time.
    // Cross overlap uses value-only Jets, with no derivative arrays.
    const auto idim = checked_sum(left.maximum_angular, 1);
    const auto jdim = checked_sum(right.maximum_angular, 1);
    const auto entries = checked_product(checked_product(idim, jdim), checked_sum(idim, jdim));
    recurrence_bytes = checked_product(entries, sizeof(Jet));
  }
  return checked_sum(checked_sum(left.payload, right.payload),
                     std::max({left.build_workspace, right.build_workspace, recurrence_bytes}));
}

void cross_overlap(const core::System& target, const core::System& source,
                   std::span<double> output) {
  cross_overlap_registered(target, source, output, nullptr);
}

void cross_overlap_registered(const core::System& target, const core::System& source,
                              std::span<double> output,
                              const std::array<double, 3>* subtract_from_target) {
  const auto nt = molecule::ao_count(target), ns = molecule::ao_count(source);
  if (nt == 0 || ns == 0 || nt > std::numeric_limits<std::size_t>::max() / ns ||
      output.size() != nt * ns) {
    throw std::invalid_argument("cross-overlap output must match target/source AO dimensions");
  }
  const auto target_cartesian = expand_cartesian_aos(target);
  const auto source_cartesian = expand_cartesian_aos(source);
  const auto target_public = public_ao_expansions(target);
  const auto source_public = public_ao_expansions(source);
  auto centers = [](const core::System& system, const std::array<double, 3>* shift) {
    std::vector<Vec3> result;
    result.reserve(system.atoms.size());
    for (const auto& atom : system.atoms) {
      auto position = atom.position;
      if (shift) {
        for (std::size_t axis = 0; axis < position.size(); ++axis) {
          position[axis] -= (*shift)[axis];
          if (!std::isfinite(position[axis]))
            throw std::invalid_argument("cross-overlap registration produced nonfinite centres");
        }
      }
      result.push_back({Jet(position[0], 0), Jet(position[1], 0), Jet(position[2], 0)});
    }
    return result;
  };
  const auto target_centers = centers(target, subtract_from_target);
  const auto source_centers = centers(source, nullptr);
  // Expand only the AO pair being written. The bounded sparse spherical terms
  // avoid a second Cartesian rectangular matrix and preserve both AO orders.
  for (std::size_t i = 0; i < nt; ++i) {
    for (std::size_t j = 0; j < ns; ++j) {
      double value = 0;
      for (const auto& t : target_public[i]) {
        const auto& a = target_cartesian[t.cartesian_ao];
        for (const auto& s : source_public[j]) {
          const auto& b = source_cartesian[s.cartesian_ao];
          const double factor =
              t.coefficient * s.coefficient * a.component_normalization * b.component_normalization;
          for (const auto& p : a.shell->primitives) {
            for (const auto& q : b.shell->primitives) {
              value += factor * p.coefficient * q.coefficient *
                       production_overlap_value_cartesian(
                           p.exponent, target_centers[a.shell->atom_index], a.angular, q.exponent,
                           source_centers[b.shell->atom_index], b.angular);
            }
          }
        }
      }
      output[i * ns + j] = value;
    }
  }
}

namespace {

EspProbeDerivativeData build_esp_integrals_impl(const core::System& system,
                                                std::span<const double> points_xyz,
                                                bool include_probe_derivatives) {
  if (points_xyz.size() % 3 != 0) {
    throw std::invalid_argument("ESP probe coordinates must be xyz triples");
  }
  for (double coordinate : points_xyz) {
    if (!std::isfinite(coordinate)) throw std::invalid_argument("nonfinite ESP probe coordinate");
  }

  const auto cartesian_aos = expand_cartesian_aos(system);
  const auto public_aos = public_ao_expansions(system);
  if (cartesian_aos.empty() || public_aos.empty()) {
    throw std::invalid_argument("ESP integrals require a nonempty AO basis");
  }
  const std::size_t cartesian_nbf = cartesian_aos.size();
  const std::size_t nbf = public_aos.size();
  const std::size_t npoint = points_xyz.size() / 3;
  const std::size_t cartesian_matrix_size = checked_product(cartesian_nbf, cartesian_nbf);
  const std::size_t matrix_size = checked_product(nbf, nbf);
  const std::size_t derivative_count = include_probe_derivatives ? 3 : 0;

  std::vector<Vec3> centers;
  centers.reserve(system.atoms.size());
  for (const auto& atom : system.atoms) {
    centers.push_back({Jet(atom.position[0], derivative_count),
                       Jet(atom.position[1], derivative_count),
                       Jet(atom.position[2], derivative_count)});
  }

  EspProbeDerivativeData result;
  result.nbf = nbf;
  result.npoint = npoint;
  result.values.resize(checked_product(npoint, matrix_size));
  if (include_probe_derivatives)
    result.probe_derivative.resize(checked_product(checked_product(3, npoint), matrix_size));

  std::vector<double> cartesian(cartesian_matrix_size);
  std::vector<double> cartesian_derivative;
  if (include_probe_derivatives) cartesian_derivative.resize(3 * cartesian_matrix_size);

  for (std::size_t point = 0; point < npoint; ++point) {
    Vec3 probe;
    for (unsigned axis = 0; axis < 3; ++axis) {
      const double coordinate = points_xyz[3 * point + axis];
      probe[axis] =
          include_probe_derivatives ? Jet::variable(coordinate, 3, axis) : Jet(coordinate, 0);
    }

    for (std::size_t i = 0; i < cartesian_nbf; ++i) {
      const auto& first = cartesian_aos[i];
      const auto& first_center = centers[first.shell->atom_index];
      for (std::size_t j = 0; j <= i; ++j) {
        const auto& second = cartesian_aos[j];
        const auto& second_center = centers[second.shell->atom_index];
        Jet value(0.0, derivative_count);
        const double angular_normalization =
            first.component_normalization * second.component_normalization;
        for (const auto& p : first.shell->primitives) {
          for (const auto& q : second.shell->primitives) {
            value = value + angular_normalization * p.coefficient * q.coefficient *
                                primitive_coulomb_potential_cartesian(
                                    p.exponent, first_center, first.angular, q.exponent,
                                    second_center, second.angular, probe);
          }
        }
        const auto ij = matrix_index(i, j, cartesian_nbf);
        const auto ji = matrix_index(j, i, cartesian_nbf);
        cartesian[ij] = cartesian[ji] = value.value;
        if (include_probe_derivatives) {
          for (unsigned axis = 0; axis < 3; ++axis) {
            const auto offset = axis * cartesian_matrix_size;
            cartesian_derivative[offset + ij] = value.derivative[axis];
            cartesian_derivative[offset + ji] = value.derivative[axis];
          }
        }
      }
    }

    const double* source = cartesian.data();
    std::vector<double> transformed;
    if (nbf != cartesian_nbf) {
      transformed = transform_matrix(cartesian.data(), cartesian_nbf, public_aos);
      source = transformed.data();
    }
    std::copy(source, source + matrix_size, result.values.begin() + point * matrix_size);

    if (include_probe_derivatives) {
      for (unsigned axis = 0; axis < 3; ++axis) {
        const double* derivative_source =
            cartesian_derivative.data() + axis * cartesian_matrix_size;
        std::vector<double> transformed_derivative;
        if (nbf != cartesian_nbf) {
          transformed_derivative = transform_matrix(derivative_source, cartesian_nbf, public_aos);
          derivative_source = transformed_derivative.data();
        }
        std::copy(derivative_source, derivative_source + matrix_size,
                  result.probe_derivative.begin() + (3 * point + axis) * matrix_size);
      }
    }
  }
  return result;
}

}  // namespace

EspIntegralData build_esp_integrals(const core::System& system,
                                    std::span<const double> points_xyz) {
  auto result = build_esp_integrals_impl(system, points_xyz, false);
  return {result.nbf, result.npoint, std::move(result.values)};
}

EspProbeDerivativeData build_esp_integrals_with_probe_derivatives(
    const core::System& system, std::span<const double> points_xyz) {
  return build_esp_integrals_impl(system, points_xyz, true);
}

EspContractedGeometryDerivative contract_weighted_esp_geometry_derivative(
    const core::System& system, std::span<const double> point_xyz,
    std::span<const double> matrix_weights) {
  if (point_xyz.size() != 3 || !std::all_of(point_xyz.begin(), point_xyz.end(),
                                            [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("contracted ESP derivative requires one finite xyz probe");

  const auto cartesian_aos = expand_cartesian_aos(system);
  const auto public_aos = public_ao_expansions(system);
  const std::size_t cartesian_nbf = cartesian_aos.size();
  const std::size_t nbf = public_aos.size();
  if (cartesian_nbf == 0 || nbf == 0 || matrix_weights.size() != checked_product(nbf, nbf) ||
      !std::all_of(matrix_weights.begin(), matrix_weights.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("contracted ESP derivative weights do not match the AO basis");

  const auto cartesian_weights = pullback_matrix_weights(matrix_weights, cartesian_nbf, public_aos);
  const std::size_t ncoord = checked_product(system.atoms.size(), std::size_t{3});
  const std::size_t derivative_count = checked_sum(ncoord, std::size_t{3});
  std::vector<Vec3> centers(system.atoms.size());
  for (std::size_t atom = 0; atom < system.atoms.size(); ++atom)
    for (unsigned axis = 0; axis < 3; ++axis)
      centers[atom][axis] =
          Jet::variable(system.atoms[atom].position[axis], derivative_count, 3 * atom + axis);
  Vec3 probe;
  for (unsigned axis = 0; axis < 3; ++axis)
    probe[axis] = Jet::variable(point_xyz[axis], derivative_count, ncoord + axis);

  Jet contracted(0.0, derivative_count);
  for (std::size_t i = 0; i < cartesian_nbf; ++i) {
    const auto& first = cartesian_aos[i];
    const auto& first_center = centers[first.shell->atom_index];
    for (std::size_t j = 0; j < cartesian_nbf; ++j) {
      const double external = cartesian_weights[matrix_index(i, j, cartesian_nbf)];
      if (external == 0.0) continue;
      const auto& second = cartesian_aos[j];
      const auto& second_center = centers[second.shell->atom_index];
      const double angular_normalization =
          first.component_normalization * second.component_normalization;
      for (const auto& p : first.shell->primitives)
        for (const auto& q : second.shell->primitives)
          contracted = contracted + external * angular_normalization * p.coefficient *
                                        q.coefficient *
                                        primitive_coulomb_potential_cartesian(
                                            p.exponent, first_center, first.angular, q.exponent,
                                            second_center, second.angular, probe);
    }
  }
  if (!std::isfinite(contracted.value) ||
      !std::all_of(contracted.derivative.begin(), contracted.derivative.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::runtime_error("contracted ESP geometry derivative is nonfinite");

  EspContractedGeometryDerivative result;
  result.nuclear_derivative.assign(contracted.derivative.begin(),
                                   contracted.derivative.begin() + ncoord);
  for (unsigned axis = 0; axis < 3; ++axis)
    result.probe_derivative[axis] = contracted.derivative[ncoord + axis];
  return result;
}

IntegralData transform_integrals(const IntegralData& cartesian, const core::System& system) {
  const std::size_t cartesian_nbf = molecule::cartesian_ao_count(system);
  const std::size_t ncoord = system.atoms.size() * 3;
  const std::size_t matrix_size = cartesian_nbf * cartesian_nbf;
  const std::size_t eri_size = matrix_size * matrix_size;
  // A fused derivative consumer needs only transformed values. Both AO
  // derivative arrays may be absent; a partial or malformed pair is invalid.
  const bool one_electron_derivatives =
      !cartesian.overlap_derivative.empty() || !cartesian.hcore_derivative.empty();
  if (cartesian.nbf != cartesian_nbf || cartesian.ncoord != ncoord ||
      cartesian.overlap.size() != matrix_size || cartesian.hcore.size() != matrix_size ||
      (one_electron_derivatives && (cartesian.overlap_derivative.size() != ncoord * matrix_size ||
                                    cartesian.hcore_derivative.size() != ncoord * matrix_size)) ||
      (!cartesian.eri.empty() && cartesian.eri.size() != eri_size) ||
      (!cartesian.eri_derivative.empty() && cartesian.eri_derivative.size() != ncoord * eri_size)) {
    throw std::invalid_argument("Cartesian one-electron tensor dimensions are inconsistent");
  }
  const std::vector<GlobalAoExpansion> target_aos = public_ao_expansions(system);
  if (target_aos.size() == cartesian_nbf) return cartesian;

  IntegralData transformed;
  transformed.nbf = target_aos.size();
  transformed.ncoord = ncoord;
  transformed.overlap = transform_matrix(cartesian.overlap.data(), cartesian_nbf, target_aos);
  transformed.hcore = transform_matrix(cartesian.hcore.data(), cartesian_nbf, target_aos);
  if (!cartesian.eri.empty()) {
    transformed.eri = transform_eri(cartesian.eri.data(), cartesian_nbf, target_aos);
  }
  const std::size_t transformed_matrix_size = transformed.nbf * transformed.nbf;
  const std::size_t transformed_eri_size = transformed_matrix_size * transformed_matrix_size;
  if (one_electron_derivatives) {
    transformed.overlap_derivative.reserve(ncoord * transformed_matrix_size);
    transformed.hcore_derivative.reserve(ncoord * transformed_matrix_size);
  }
  if (!cartesian.eri_derivative.empty()) {
    transformed.eri_derivative.reserve(ncoord * transformed_eri_size);
  }
  for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate) {
    if (one_electron_derivatives) {
      const std::vector<double> overlap_derivative =
          transform_matrix(cartesian.overlap_derivative.data() + coordinate * matrix_size,
                           cartesian_nbf, target_aos);
      const std::vector<double> hcore_derivative = transform_matrix(
          cartesian.hcore_derivative.data() + coordinate * matrix_size, cartesian_nbf, target_aos);
      transformed.overlap_derivative.insert(transformed.overlap_derivative.end(),
                                            overlap_derivative.begin(), overlap_derivative.end());
      transformed.hcore_derivative.insert(transformed.hcore_derivative.end(),
                                          hcore_derivative.begin(), hcore_derivative.end());
    }
    if (!cartesian.eri_derivative.empty()) {
      const std::vector<double> eri_derivative = transform_eri(
          cartesian.eri_derivative.data() + coordinate * eri_size, cartesian_nbf, target_aos);
      transformed.eri_derivative.insert(transformed.eri_derivative.end(), eri_derivative.begin(),
                                        eri_derivative.end());
    }
  }
  transformed.nuclear_repulsion = cartesian.nuclear_repulsion;
  transformed.nuclear_repulsion_derivative = cartesian.nuclear_repulsion_derivative;
  return transformed;
}

PackedSphericalEri build_packed_coulomb_eri(const core::System& system, std::size_t maximum_bytes) {
  const bool spherical_output = system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL;
  if ((!spherical_output && system.basis_representation != GENERATIVEQC_BASIS_CARTESIAN) ||
      std::any_of(system.shells.begin(), system.shells.end(),
                  [](const core::Shell& shell) { return shell.angular_momentum > 3; }))
    throw std::invalid_argument("packed Coulomb ERIs require a real s/p/d/f basis");
  PackedSphericalEri packed(molecule::ao_count(system), maximum_bytes);
  const auto cartesian = expand_cartesian_aos(system);
  const auto store = [&](const auto& orbit, double value) {
    packed.store(orbit[0], orbit[1], orbit[2], orbit[3], value);
  };
  if (!spherical_output) {
    if (cartesian.size() != packed.basis())
      throw std::logic_error("packed Coulomb ERI basis count mismatch");
    const auto offsets = cartesian_shell_offsets(system);
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
    std::vector<std::array<std::size_t, 4>> quartets;
    for_each_eri_shell_quartet(system, [&](const auto& shells) { quartets.push_back(shells); });
    const unsigned nthreads = runtime::web_threads::worker_count(quartets.size());
    if (nthreads > 1U) {
      runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned total_workers) {
        ValueEriComponents spd;
        std::vector<ValueEriComponent> f;
        for (std::size_t idx = tid; idx < quartets.size(); idx += total_workers) {
          const auto& shells = quartets[idx];
          if (std::any_of(shells.begin(), shells.end(),
                          [&](auto shell) { return system.shells[shell].angular_momentum == 3; })) {
            build_f_value_eri_shell_quartet(system, cartesian, offsets, shells, f);
            for (const auto& item : f) store(item.indices, item.value);
          } else {
            const auto count =
                build_value_eri_shell_quartet(system, cartesian, offsets, shells, spd);
            for (std::size_t item = 0; item < count; ++item)
              store(spd[item].indices, spd[item].value);
          }
        }
      });
      return packed;
    }
#endif
    const auto publish = [&](const auto&, const auto& components, std::size_t count) {
      for (std::size_t item = 0; item < count; ++item)
        store(components[item].indices, components[item].value);
    };
    // The dense Cartesian sink scatters these same representatives to eight
    // permutations; packing changes only storage, not the integral producer.
    for_each_value_eri_shell_quartet(system, cartesian, offsets, publish);
    for_each_f_value_eri_shell_quartet(system, cartesian, publish);
    return packed;
  }
  std::vector<std::size_t> public_offsets;
  const auto spherical = spherical_expansions(system, &public_offsets);
  if (spherical.size() != packed.basis())
    throw std::logic_error("packed Coulomb ERI basis count mismatch");
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  {
    const auto cart_offsets = cartesian_shell_offsets(system);
    std::vector<std::array<std::size_t, 4>> quartets;
    for_each_eri_shell_quartet(system, [&](const auto& shells) { quartets.push_back(shells); });
    const unsigned nthreads = runtime::web_threads::worker_count(quartets.size());
    if (nthreads > 1U) {
      runtime::web_threads::run_parallel(nthreads, [&](unsigned tid, unsigned total_workers) {
        ValueEriComponents spd;
        std::vector<ValueEriComponent> f;
        ValueEriCartesianBlock projection;
        for (std::size_t idx = tid; idx < quartets.size(); idx += total_workers) {
          const auto& shells = quartets[idx];
          std::span<const ValueEriComponent> components;
          if (std::any_of(shells.begin(), shells.end(),
                          [&](auto shell) { return system.shells[shell].angular_momentum == 3; })) {
            build_f_value_eri_shell_quartet(system, cartesian, cart_offsets, shells, f);
            components = f;
          } else {
            const auto count =
                build_value_eri_shell_quartet(system, cartesian, cart_offsets, shells, spd);
            components = {spd.data(), count};
          }
          std::array<std::size_t, 4> begins{}, extents{};
          for (unsigned slot = 0; slot < 4; ++slot) {
            begins[slot] = cart_offsets[shells[slot]];
            extents[slot] = cart_offsets[shells[slot] + 1] - begins[slot];
          }
          assemble_value_eri_cartesian_block(components, components.size(), begins, extents,
                                             projection);
          project_value_eri_shell_quartet(shells, public_offsets, spherical, begins, extents,
                                          projection, store);
        }
      });
      return packed;
    }
  }
#endif
  build_spherical_value_eri_shell_quartets(system, cartesian, spherical, public_offsets, store);
  return packed;
}

struct CoulombShellStream::Impl {
  using Quartet = std::array<std::size_t, 4>;
  constexpr static std::size_t cost_classes = 2 * std::numeric_limits<std::size_t>::digits + 1;
#ifdef __EMSCRIPTEN__
  using CacheWord = std::uint64_t;
  // The cache only accepts finite integrals. A reserved NaN bit pattern can
  // identify sparse blocks without spending an extra word on dense blocks.
  constexpr static std::uint64_t sparse_tag = 0x7ff8000000000001ULL;
  constexpr static std::size_t mask_bits = 64;
  constexpr static std::size_t largest_block = 10 * 10 * 10 * 10;  // Cartesian ffff
#else
  using CacheWord = double;
#endif
  struct Pair {
    std::size_t high, low, ao_pairs, primitive_pairs, cost_class;
    double bound;
  };
  struct Scratch {
    ValueEriComponents spd;
    std::vector<ValueEriComponent> f;
    ValueEriCartesianBlock projection;
  };

  static std::size_t triangle(std::size_t extent) { return extent * (extent + 1) / 2; }

  static core::System validated_system(const core::System& system, double cutoff) {
    if (!(cutoff >= 0.0) || !std::isfinite(cutoff) || system.shells.empty() ||
        (system.basis_representation != GENERATIVEQC_BASIS_CARTESIAN &&
         system.basis_representation != GENERATIVEQC_BASIS_SPHERICAL) ||
        std::any_of(system.shells.begin(), system.shells.end(),
                    [](const auto& shell) { return shell.angular_momentum > 3; }))
      throw std::invalid_argument(
          "direct Coulomb ERIs require a real s/p/d/f basis and finite cutoff");
    return system;
  }

  explicit Impl(const core::System& system, double cutoff, std::size_t maximum_bytes)
      : geometry(validated_system(system, cutoff)),
        aos(expand_cartesian_aos(geometry)),
        cart_offsets(cartesian_shell_offsets(geometry)),
        cutoff(cutoff) {
    if (system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL)
      expansion = spherical_expansions(geometry, &public_offsets);
    else
      public_offsets = cart_offsets;
    const auto shell_count = system.shells.size();
    const auto pair_count = checked_product(shell_count, checked_sum(shell_count, 1)) / 2;
    pairs.resize(pair_count);
    std::vector<std::pair<std::size_t, std::size_t>> pair_indices;
    pair_indices.reserve(pair_count);
    for (std::size_t high = 0; high < shell_count; ++high)
      for (std::size_t low = 0; low <= high; ++low) pair_indices.emplace_back(high, low);
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
    const unsigned diag_threads = runtime::web_threads::worker_count(pair_count);
    if (diag_threads > 1U) {
      runtime::web_threads::run_parallel(diag_threads, [&](unsigned tid, unsigned total_workers) {
        Scratch scratch;
        for (std::size_t idx = tid; idx < pair_count; idx += total_workers) {
          const auto [high, low] = pair_indices[idx];
          const auto high_count = public_offsets[high + 1] - public_offsets[high];
          double norm_squared = 0.0;
          if (cutoff > 0.0) {
            evaluate({high, low, high, low}, scratch, [&](const auto& ao, double eri) {
              if (ao[0] == ao[2] && ao[1] == ao[3]) {
                if (!std::isfinite(eri)) throw std::runtime_error("nonfinite Schwarz diagonal");
                norm_squared = std::max(norm_squared, std::abs(eri));
              }
            });
          }
          const auto low_count = public_offsets[low + 1] - public_offsets[low];
          const auto primitive_pairs = checked_product(system.shells[high].primitives.size(),
                                                       system.shells[low].primitives.size());
          pairs[idx] = {high,
                        low,
                        high == low ? triangle(high_count) : high_count * low_count,
                        primitive_pairs,
                        static_cast<std::size_t>(std::bit_width(primitive_pairs)),
                        std::sqrt(norm_squared)};
        }
      });
    } else
#endif
    {
      Scratch scratch;
      for (std::size_t idx = 0; idx < pair_count; ++idx) {
        const auto [high, low] = pair_indices[idx];
        const auto high_count = public_offsets[high + 1] - public_offsets[high];
        double norm_squared = 0.0;
        if (cutoff > 0.0) {
          // The maximum (ab|ab) must be in the PUBLIC AO representation:
          // Cartesian diagonals need not bound a spherical linear combination.
          evaluate({high, low, high, low}, scratch, [&](const auto& ao, double eri) {
            if (ao[0] == ao[2] && ao[1] == ao[3]) {
              if (!std::isfinite(eri)) throw std::runtime_error("nonfinite Schwarz diagonal");
              norm_squared = std::max(norm_squared, std::abs(eri));
            }
          });
        }
        const auto low_count = public_offsets[low + 1] - public_offsets[low];
        const auto primitive_pairs = checked_product(system.shells[high].primitives.size(),
                                                     system.shells[low].primitives.size());
        pairs[idx] = {high,
                      low,
                      high == low ? triangle(high_count) : high_count * low_count,
                      primitive_pairs,
                      static_cast<std::size_t>(std::bit_width(primitive_pairs)),
                      std::sqrt(norm_squared)};
      }
    }
    // In decreasing norm order, a failing bound also excludes the rest of
    // that row. Retained blocks follow a density-independent orbit order.
    std::stable_sort(pairs.begin(), pairs.end(),
                     [](const Pair& left, const Pair& right) { return left.bound > right.bound; });
    plan_cache(maximum_bytes / sizeof(CacheWord));
    if (cache_capacity) {
      cache.reset(new (std::nothrow) CacheWord[cache_capacity]);
      if (!cache) cache_capacity = 0;
    }
  }

  std::size_t basis() const noexcept { return public_offsets.back(); }

  std::size_t live_end(std::size_t row) const {
    if (cutoff == 0.0) return pairs.size();
    const auto first = pairs.begin() + row;
    const auto end = std::partition_point(first, pairs.end(), [&](const Pair& ket) {
      return pairs[row].bound * ket.bound >= cutoff;
    });
    return static_cast<std::size_t>(end - pairs.begin());
  }

  std::size_t quartet_extent(std::size_t row, std::size_t column) const {
    const auto bra = pairs[row].ao_pairs;
    return row == column ? triangle(bra) : bra * pairs[column].ao_pairs;
  }

  std::size_t cache_extent(std::size_t limit) const {
    // Allocate only whole retained blocks, and only for actual live source
    // work. Sparse systems can require far less than the configured budget.
    if (!limit) return 0;
    std::size_t count = 0;
    for (std::size_t row = 0; row < pairs.size(); ++row)
      for (std::size_t column = row, end = live_end(row); column < end; ++column) {
        const auto elements = quartet_extent(row, column);
        if (elements > limit - count) return count;
        count += elements;
      }
    return count;
  }

  /** Keep high primitive-product cost per stored AO value. Buckets need no
   * per-quartet metadata, and traversal and summation order do not change.
   * For a very large live orbit domain, bound planning by retaining a prefix.
   */
  void plan_cache(std::size_t limit) {
    if (!limit) return;
    std::array<std::size_t, cost_classes> sizes{};
    std::size_t planning_work_left = 16U << 20;
    for (std::size_t row = 0; row < pairs.size(); ++row) {
      const auto end = live_end(row);
      if (end - row > planning_work_left) {
        sizes.fill(0);
        sizes[0] = cache_extent(limit);
        break;
      }
      planning_work_left -= end - row;
      for (std::size_t column = row; column < end; ++column) {
        auto& size = sizes[pairs[row].cost_class + pairs[column].cost_class];
        size += std::min(quartet_extent(row, column), limit - size);
      }
    }
    prefix_cache = sizes[0] != 0;
    for (std::size_t rank = cost_classes; rank-- > 0;) {
      const auto length = std::min(sizes[rank], limit - cache_capacity);
      cache_offsets[rank] = cache_capacity;
      cache_capacity += length;
      cache_ends[rank] = cache_capacity;
    }
  }

  template <class Publish>
  void evaluate(const Quartet& shells, Scratch& scratch, const Publish& publish) const {
    std::span<const ValueEriComponent> components;
    if (std::any_of(shells.begin(), shells.end(),
                    [&](auto shell) { return geometry.shells[shell].angular_momentum == 3; })) {
      build_f_value_eri_shell_quartet(geometry, aos, cart_offsets, shells, scratch.f);
      components = scratch.f;
    } else {
      const auto count =
          build_value_eri_shell_quartet(geometry, aos, cart_offsets, shells, scratch.spd);
      components = {scratch.spd.data(), count};
    }
    if (expansion.empty()) {
      for (const auto& component : components) publish(component.indices, component.value);
    } else {
      Quartet begins{}, extents{};
      for (unsigned slot = 0; slot < 4; ++slot) {
        begins[slot] = cart_offsets[shells[slot]];
        extents[slot] = cart_offsets[shells[slot] + 1] - begins[slot];
      }
      assemble_value_eri_cartesian_block(components, components.size(), begins, extents,
                                         scratch.projection);
      project_value_eri_shell_quartet(shells, public_offsets, expansion, begins, extents,
                                      scratch.projection, publish);
    }
  }

#ifdef __EMSCRIPTEN__
  /** Encode only exact +0.0; preserve every other FP64 bit pattern. The cold
   * and warm visits both admit blocks against their worst-case dense extent,
   * so they make identical capacity decisions even after sparse blocks shrink.
   */
  static std::size_t compress_block(std::uint64_t* data, std::size_t count) {
    if (count < 4) return count;
    const auto metadata = 1 + (count + mask_bits - 1) / mask_bits;
    const auto zeros = static_cast<std::size_t>(std::count(data, data + count, 0ULL));
    if (zeros <= metadata) return count;
    std::array<std::uint64_t, (largest_block + mask_bits - 1) / mask_bits> mask;
    std::fill_n(mask.begin(), metadata - 1, 0ULL);
    std::size_t nonzero = 0;
    for (std::size_t item = 0; item < count; ++item) {
      if (data[item] == 0) continue;
      mask[item / mask_bits] |= std::uint64_t{1} << (item % mask_bits);
      data[nonzero++] = data[item];
    }
    std::memmove(data + metadata, data, nonzero * sizeof(*data));
    data[0] = sparse_tag;
    std::copy_n(mask.begin(), metadata - 1, data + 1);
    return metadata + nonzero;
  }
#endif

  Work visit(const Sink& sink) const {
    Work work;
    Scratch scratch;
    auto cursors = cache_offsets;
#ifdef __EMSCRIPTEN__
    std::uint64_t spilled_quartets = 0;
    if (cache_ready)
      disk.rewind_read();
    else
      disk.restart_write();
#endif
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
    const unsigned nthreads = runtime::web_threads::worker_count(pairs.size());
    struct PendingQuartet {
      std::size_t row, column, count, rank;
      Quartet shells;
    };
    const std::size_t batch_limit = nthreads > 1U ? std::size_t{64} * nthreads : 0;
    std::vector<PendingQuartet> pending;
    std::vector<std::vector<double>> batch_values;
    if (batch_limit) {
      pending.reserve(batch_limit);
      batch_values.resize(batch_limit);
    }
    const auto flush_pending = [&] {
      if (pending.empty()) return;
      const std::size_t batch_size = pending.size();
      const unsigned active_workers = runtime::web_threads::worker_count(batch_size);
      runtime::web_threads::run_parallel(active_workers, [&](unsigned tid, unsigned total_workers) {
        Scratch local_scratch;
        for (std::size_t idx = tid; idx < batch_size; idx += total_workers) {
          auto& out = batch_values[idx];
          out.clear();
          out.reserve(pending[idx].count);
          evaluate(pending[idx].shells, local_scratch,
                   [&](const auto&, double eri) { out.push_back(eri); });
        }
      });
      for (std::size_t idx = 0; idx < batch_size; ++idx) {
        const auto& item = pending[idx];
        const auto& bra = pairs[item.row];
        const auto& ket = pairs[item.column];
        auto& cursor = cursors[item.rank];
        const bool retained = !cache_ready && cache && item.count <= cache_ends[item.rank] - cursor;
        std::span<double> spill;
        if (!retained && !cache_ready) spill = disk.append(item.count);
        const auto begin = cursor;
        const auto& vals = batch_values[idx];
        std::size_t pos = 0;
        for_each_shell_orbit(public_offsets, item.shells, [&](const auto& ao) {
          const double eri = vals[pos];
          if (retained) {
            cache[cursor++] = std::bit_cast<CacheWord>(eri);
            if (cache[cursor - 1] == sparse_tag)
              throw std::runtime_error("nonfinite shell direct Coulomb integral");
          }
          if (!spill.empty()) spill[pos] = eri;
          sink(ao, eri);
          ++pos;
        });
        if (retained) {
          const auto length = compress_block(cache.get() + begin, item.count);
          cursor = begin + length;
          if (length < item.count) ++work.compressed_quartets;
        }
        ++work.computed_quartets;
        work.computed_primitive_quartets +=
            std::uint64_t{bra.primitive_pairs} * ket.primitive_pairs;
      }
      pending.clear();
    };
#endif
    for (std::size_t row = 0; row < pairs.size(); ++row) {
      const auto& bra = pairs[row];
      const auto end = live_end(row);
      work.screened_quartets += pairs.size() - end;
      for (std::size_t column = row; column < end; ++column) {
        const auto& ket = pairs[column];
        const Quartet shells{bra.high, bra.low, ket.high, ket.low};
        const auto count = quartet_extent(row, column);
        const auto rank = prefix_cache ? 0 : bra.cost_class + ket.cost_class;
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
        if (batch_limit && !cache_ready) {
          pending.push_back({row, column, count, rank, shells});
          if (pending.size() == batch_limit) flush_pending();
          continue;
        }
#endif
        auto& cursor = cursors[rank];
        const bool retained = cache && count <= cache_ends[rank] - cursor;
#ifdef __EMSCRIPTEN__
        std::span<double> spill;
        if (!retained) {
          if (cache_ready) {
            const auto values = disk.take(count);
            if (!values.empty()) {
              std::size_t item = 0;
              for_each_shell_orbit(public_offsets, shells,
                                   [&](const auto& ao) { sink(ao, values[item++]); });
              ++spilled_quartets;
              continue;
            }
          } else {
            spill = disk.append(count);
          }
        }
        if (cache_ready && retained && cache[cursor] == sparse_tag) {
          const auto* block = cache.get() + cursor;
          const auto* masks = block + 1;
          cursor += 1 + (count + mask_bits - 1) / mask_bits;
          std::size_t item = 0;
          for_each_shell_orbit(public_offsets, shells, [&](const auto& ao) {
            const bool live = (masks[item / mask_bits] >> (item % mask_bits)) & 1U;
            ++item;
            sink(ao, live ? std::bit_cast<double>(cache[cursor++]) : 0.0);
          });
          ++work.compressed_quartets;
          ++work.cached_quartets;
          continue;
        }
#endif
        if (cache_ready && retained) {
          for_each_shell_orbit(public_offsets, shells, [&](const auto& ao) {
            sink(ao, std::bit_cast<double>(cache[cursor++]));
          });
          ++work.cached_quartets;
        } else {
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
          if (batch_limit) {
            pending.push_back({row, column, count, rank, shells});
            if (pending.size() == batch_limit) flush_pending();
            continue;
          }
#endif
#ifdef __EMSCRIPTEN__
          const auto begin = cursor;
          std::size_t item = 0;
#endif
          evaluate(shells, scratch, [&](const auto& ao, double eri) {
            if (retained) cache[cursor++] = std::bit_cast<CacheWord>(eri);
#ifdef __EMSCRIPTEN__
            if (retained && cache[cursor - 1] == sparse_tag)
              throw std::runtime_error("nonfinite shell direct Coulomb integral");
            if (!spill.empty()) spill[item++] = eri;
#endif
            sink(ao, eri);
          });
#ifdef __EMSCRIPTEN__
          if (retained) {
            const auto length = compress_block(cache.get() + begin, count);
            cursor = begin + length;
            if (length < count) ++work.compressed_quartets;
          }
#endif
          ++work.computed_quartets;
          work.computed_primitive_quartets +=
              std::uint64_t{bra.primitive_pairs} * ket.primitive_pairs;
        }
      }
    }
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
    flush_pending();
#endif
#ifdef __EMSCRIPTEN__
    if (!cache_ready) disk.finish_write();
    runtime::df_progress::number("disk_replayed_shell_quartets", spilled_quartets);
#endif
    cache_ready = true;
    return work;
  }

  core::System geometry;
  std::vector<AoView> aos;
  std::vector<std::size_t> cart_offsets, public_offsets;
  std::vector<GlobalAoExpansion> expansion;
  std::vector<Pair> pairs;
  double cutoff;
  std::size_t cache_capacity{};
  std::array<std::size_t, cost_classes> cache_offsets{}, cache_ends{};
  std::unique_ptr<CacheWord[]> cache;
  bool prefix_cache{};
  mutable bool cache_ready{};
#ifdef __EMSCRIPTEN__
  mutable web_eri_scratch::Blocks disk;
#endif
};

CoulombShellStream::CoulombShellStream(const core::System& system, double cutoff,
                                       std::size_t cache_bytes)
    : impl_(std::make_unique<Impl>(system, cutoff, cache_bytes)) {}
CoulombShellStream::~CoulombShellStream() = default;
std::size_t CoulombShellStream::basis() const noexcept { return impl_->basis(); }
std::size_t CoulombShellStream::capacity_bytes() const noexcept {
  auto bytes = impl_->cache_capacity * sizeof(Impl::CacheWord) +
               impl_->pairs.capacity() * sizeof(Impl::Pair);
#ifdef __EMSCRIPTEN__
  bytes += impl_->disk.resident_bytes();
#endif
  return bytes;
}
CoulombShellStream::Work CoulombShellStream::visit(const Sink& sink) const {
  return impl_->visit(sink);
}

IntegralData build_integrals(const core::System& system, bool include_derivatives,
                             bool include_eri) {
  IntegralData out;
  out.nbf = molecule::cartesian_ao_count(system);
  out.ncoord = include_derivatives ? system.atoms.size() * 3 : 0;
  const std::size_t n = out.nbf;
  const std::size_t n2 = checked_product(n, n);
  const std::size_t n4 = include_eri ? checked_product(n2, n2) : 0;
  if (include_eri) {
    checked_product(n4, include_derivatives ? sizeof(Jet) : sizeof(double));
    checked_product(checked_product(n4, out.ncoord), sizeof(double));
  }
  const std::vector<AoView> aos = expand_cartesian_aos(system);
  const bool shared_value_geometry =
      !include_derivatives &&
      std::all_of(system.shells.begin(), system.shells.end(),
                  [](const core::Shell& shell) { return shell.angular_momentum <= 3; });
  const bool spherical_output = system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL;
  const bool shell_local_spherical = include_eri && shared_value_geometry && spherical_output;
  std::vector<std::size_t> target_offsets;
  const std::vector<GlobalAoExpansion> target_aos =
      spherical_output ? spherical_expansions(system, &target_offsets)
                       : std::vector<GlobalAoExpansion>{};
  std::vector<double> spherical_eri;
  if (shell_local_spherical) {
    const std::size_t public_n2 = checked_product(target_aos.size(), target_aos.size());
    const std::size_t public_n4 = checked_product(public_n2, public_n2);
    checked_product(public_n4, sizeof(double));
    spherical_eri.assign(public_n4, 0.0);
  }

  std::vector<Vec3> atom_coordinates;
  atom_coordinates.reserve(system.atoms.size());
  for (std::size_t atom = 0; atom < system.atoms.size(); ++atom) {
    Vec3 position;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double coordinate = system.atoms[atom].position[axis];
      position[axis] = include_derivatives ? Jet::variable(coordinate, out.ncoord, atom * 3 + axis)
                                           : Jet(coordinate, 0);
    }
    atom_coordinates.push_back(std::move(position));
  }

  std::vector<Jet> overlap(n * n, Jet(0.0, out.ncoord));
  std::vector<Jet> hcore(n * n, Jet(0.0, out.ncoord));
  std::vector<Jet> eri;
  if (include_eri) {
    if (include_derivatives)
      eri.assign(n4, Jet(0.0, out.ncoord));
    else if (!shell_local_spherical)
      // Values share the public tensor's scalar storage directly. The
      // independent Jet recurrence remains available for f/g values without
      // retaining an empty derivative-vector object for every tensor entry.
      out.eri.assign(n4, 0.0);
  }

  for (std::size_t i = 0; i < n; ++i) {
    const AoView& ao_i = aos[i];
    const Vec3& a = atom_coordinates[ao_i.shell->atom_index];
    for (std::size_t j = 0; j < n; ++j) {
      const AoView& ao_j = aos[j];
      const Vec3& b = atom_coordinates[ao_j.shell->atom_index];
      Jet sij(0.0, out.ncoord);
      Jet hij(0.0, out.ncoord);
      const double component_factor = ao_i.component_normalization * ao_j.component_normalization;
      for (const core::Primitive& pi : ao_i.shell->primitives) {
        for (const core::Primitive& pj : ao_j.shell->primitives) {
          const double weight = component_factor * pi.coefficient * pj.coefficient;
          const ProductionST st = production_overlap_kinetic_cartesian(
              pi.exponent, a, ao_i.angular, ao_i.shell->atom_index, pj.exponent, b, ao_j.angular,
              ao_j.shell->atom_index);
          sij = sij + weight * st.overlap;
          hij =
              hij + weight * (st.kinetic + production_nuclear_attraction_cartesian(
                                               pi.exponent, a, ao_i.angular, ao_i.shell->atom_index,
                                               pj.exponent, b, ao_j.angular, ao_j.shell->atom_index,
                                               atom_coordinates, system));
        }
      }
      overlap[matrix_index(i, j, n)] = std::move(sij);
      hcore[matrix_index(i, j, n)] = std::move(hij);
    }
  }

  if (shell_local_spherical) {
    build_spherical_value_eri_shell_quartets(
        system, aos, target_aos, target_offsets, [&](const auto& orbit, double value) {
          store_eri_symmetry(spherical_eri, target_aos.size(), orbit, value);
        });
  } else if (include_eri && !include_derivatives) {
    build_value_eri_shell_quartets(system, aos, out.eri);
    build_f_value_eri_shell_quartets(system, aos, out.eri);
  }
  if (include_eri && !shared_value_geometry) {
    const auto compute_quartet = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t l) {
      const AoView& ao_i = aos[i];
      const AoView& ao_j = aos[j];
      const AoView& ao_k = aos[k];
      const AoView& ao_l = aos[l];
      // The generated shell pass owns these value-only orbits already.
      // Higher-l values and every derivative retain the exact fallback.
      if (!include_derivatives && ao_i.eri_component_index < 10 && ao_j.eri_component_index < 10 &&
          ao_k.eri_component_index < 10 && ao_l.eri_component_index < 10)
        return;
      if (!include_derivatives && ao_i.shell->angular_momentum <= 3 &&
          ao_j.shell->angular_momentum <= 3 && ao_k.shell->angular_momentum <= 3 &&
          ao_l.shell->angular_momentum <= 3)
        return;
      const Vec3& a = atom_coordinates[ao_i.shell->atom_index];
      const Vec3& b = atom_coordinates[ao_j.shell->atom_index];
      const Vec3& c = atom_coordinates[ao_k.shell->atom_index];
      const Vec3& d = atom_coordinates[ao_l.shell->atom_index];
      Jet value(0.0, out.ncoord);
      const double component_factor = ao_i.component_normalization * ao_j.component_normalization *
                                      ao_k.component_normalization * ao_l.component_normalization;
      for (const core::Primitive& pi : ao_i.shell->primitives) {
        for (const core::Primitive& pj : ao_j.shell->primitives) {
          for (const core::Primitive& pk : ao_k.shell->primitives) {
            for (const core::Primitive& pl : ao_l.shell->primitives) {
              const double weight = component_factor * pi.coefficient * pj.coefficient *
                                    pk.coefficient * pl.coefficient;
              value = value + weight * production_eri_cartesian(pi.exponent, a, ao_i.angular,
                                                                pj.exponent, b, ao_j.angular,
                                                                pk.exponent, c, ao_k.angular,
                                                                pl.exponent, d, ao_l.angular);
            }
          }
        }
      }
      // Eightfold ERI symmetry also holds for derivatives with respect
      // to physical atoms. Compute each expensive high-l recurrence once.
      if (include_derivatives)
        store_eri_symmetry(eri, n, {i, j, k, l}, value);
      else
        store_eri_symmetry(out.eri, n, {i, j, k, l}, value.value);
    };
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
    std::vector<std::array<std::size_t, 2>> ao_pairs;
    ao_pairs.reserve(n * (n + 1) / 2);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j <= i; ++j) ao_pairs.push_back({i, j});
    const unsigned web_nthreads = runtime::web_threads::worker_count(ao_pairs.size());
    if (web_nthreads > 1U) {
      // Each unique pair-of-pairs (p, q) with q <= p owns a disjoint 8-fold orbit in `eri`.
      runtime::web_threads::run_parallel(web_nthreads, [&](unsigned tid, unsigned active) {
        for (std::size_t p = tid; p < ao_pairs.size(); p += active) {
          const auto [i, j] = ao_pairs[p];
          for (std::size_t q = 0; q <= p; ++q) {
            const auto [k, l] = ao_pairs[q];
            compute_quartet(i, j, k, l);
          }
        }
      });
    } else
#endif
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j <= i; ++j)
          for (std::size_t k = 0; k < n; ++k)
            for (std::size_t l = 0; l <= k; ++l) {
              if (i * (i + 1) / 2 + j < k * (k + 1) / 2 + l) continue;
              compute_quartet(i, j, k, l);
            }
  }

  out.nuclear_repulsion = 0.0;
  for (std::size_t a = 0; a < system.atoms.size(); ++a) {
    for (std::size_t b = 0; b < a; ++b) {
      const auto& first = system.atoms[a];
      const auto& second = system.atoms[b];
      out.nuclear_repulsion += ::generativeqc::generated::nuclear_repulsion::energy(
          static_cast<double>(first.ionic_charge()) * second.ionic_charge(),
          first.position[0] - second.position[0], first.position[1] - second.position[1],
          first.position[2] - second.position[2]);
    }
  }
  out.nuclear_repulsion_derivative.assign(out.ncoord, 0.0);
  if (include_derivatives)
    molecule::add_nuclear_repulsion_gradient(system, out.nuclear_repulsion_derivative);

  unpack_jets(overlap, out.overlap, out.overlap_derivative, out.ncoord);
  unpack_jets(hcore, out.hcore, out.hcore_derivative, out.ncoord);
  if (include_eri && include_derivatives) unpack_jets(eri, out.eri, out.eri_derivative, out.ncoord);
  if (!system.ecp_terms.empty() && !spherical_output) {
    add_ecp(checked_ecp_integrals(system, include_derivatives), out.hcore, out.hcore_derivative);
  }
  if (spherical_output) {
    IntegralData spherical;
    spherical.nbf = target_aos.size();
    spherical.ncoord = out.ncoord;
    spherical.overlap = transform_matrix(out.overlap.data(), out.nbf, target_aos);
    spherical.hcore = transform_matrix(out.hcore.data(), out.nbf, target_aos);
    if (shell_local_spherical)
      spherical.eri = std::move(spherical_eri);
    else if (include_eri)
      spherical.eri = transform_eri(out.eri.data(), out.nbf, target_aos, true);
    const std::size_t cartesian_matrix_size = out.nbf * out.nbf;
    const std::size_t cartesian_eri_size =
        include_eri ? cartesian_matrix_size * cartesian_matrix_size : 0;
    const std::size_t spherical_matrix_size = spherical.nbf * spherical.nbf;
    const std::size_t spherical_eri_size =
        include_eri ? spherical_matrix_size * spherical_matrix_size : 0;
    spherical.overlap_derivative.reserve(spherical.ncoord * spherical_matrix_size);
    spherical.hcore_derivative.reserve(spherical.ncoord * spherical_matrix_size);
    if (include_eri) spherical.eri_derivative.reserve(spherical.ncoord * spherical_eri_size);
    for (std::size_t coordinate = 0; coordinate < spherical.ncoord; ++coordinate) {
      std::vector<double> overlap_derivative = transform_matrix(
          out.overlap_derivative.data() + coordinate * cartesian_matrix_size, out.nbf, target_aos);
      std::vector<double> hcore_derivative = transform_matrix(
          out.hcore_derivative.data() + coordinate * cartesian_matrix_size, out.nbf, target_aos);
      std::vector<double> eri_derivative;
      if (include_eri)
        eri_derivative = transform_eri(out.eri_derivative.data() + coordinate * cartesian_eri_size,
                                       out.nbf, target_aos, true);
      spherical.overlap_derivative.insert(spherical.overlap_derivative.end(),
                                          overlap_derivative.begin(), overlap_derivative.end());
      spherical.hcore_derivative.insert(spherical.hcore_derivative.end(), hcore_derivative.begin(),
                                        hcore_derivative.end());
      if (include_eri)
        spherical.eri_derivative.insert(spherical.eri_derivative.end(), eri_derivative.begin(),
                                        eri_derivative.end());
    }
    if (!system.ecp_terms.empty()) {
      // Evaluate spherical ECP directly on the public spherical system so qualified Br/I
      // spherical-g MDF ECPs (#3529) stay admitted while Cartesian g ECPs remain fail-closed.
      add_ecp(checked_ecp_integrals(system, include_derivatives), spherical.hcore,
              spherical.hcore_derivative);
    }
    spherical.nuclear_repulsion = out.nuclear_repulsion;
    spherical.nuclear_repulsion_derivative = std::move(out.nuclear_repulsion_derivative);
    return spherical;
  }
  return out;
}

RelativisticOneElectronData build_relativistic_one_electron_integrals(const core::System& system,
                                                                      bool include_derivatives,
                                                                      bool include_pvp) {
  const std::vector<AoView> aos = expand_cartesian_aos(system);
  const bool spherical_output = system.basis_representation == GENERATIVEQC_BASIS_SPHERICAL;
  const std::vector<GlobalAoExpansion> target_aos =
      spherical_output ? spherical_expansions(system) : std::vector<GlobalAoExpansion>{};
  const std::size_t n = aos.size();
  const std::size_t n2 = n * n;

  RelativisticOneElectronData out;
  out.nbf = n;
  out.ncoord = include_derivatives ? system.atoms.size() * 3 : 0;

  std::vector<Vec3> atom_coordinates;
  atom_coordinates.reserve(system.atoms.size());
  for (std::size_t atom = 0; atom < system.atoms.size(); ++atom) {
    Vec3 position;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const double coordinate = system.atoms[atom].position[axis];
      position[axis] = include_derivatives ? Jet::variable(coordinate, out.ncoord, atom * 3 + axis)
                                           : Jet(coordinate, 0);
    }
    atom_coordinates.push_back(std::move(position));
  }

  // Allocate coordinate-major output buffers directly and scatter each completed AO pair,
  // avoiding four full intermediate Jet matrices alongside the unpacked derivative tensors.
  out.overlap.assign(n2, 0.0);
  out.kinetic.assign(n2, 0.0);
  out.nuclear.assign(n2, 0.0);
  if (include_derivatives) {
    out.overlap_derivative.assign(out.ncoord * n2, 0.0);
    out.kinetic_derivative.assign(out.ncoord * n2, 0.0);
    out.nuclear_derivative.assign(out.ncoord * n2, 0.0);
  }
  if (include_pvp) {
    out.pvp.assign(n2, 0.0);
    if (include_derivatives) {
      out.pvp_derivative.assign(out.ncoord * n2, 0.0);
    }
  }

  auto store_pair = [&](std::size_t i, std::size_t j, const Jet& jet, std::vector<double>& values,
                        std::vector<double>& derivatives) {
    const std::size_t ij = matrix_index(i, j, n);
    values[ij] = jet.value;
    if (i != j) {
      values[matrix_index(j, i, n)] = jet.value;
    }
    if (include_derivatives) {
      for (std::size_t coord = 0; coord < out.ncoord; ++coord) {
        const double d = jet.derivative[coord];
        derivatives[coord * n2 + ij] = d;
        if (i != j) {
          derivatives[coord * n2 + matrix_index(j, i, n)] = d;
        }
      }
    }
  };

  // For a Cartesian Gaussian chi(l, alpha), d/dr_g chi = l_g chi(l-e_g) - 2*alpha chi(l+e_g).
  // Since d/dr_g commutes with nuclear coordinate differentiation d/dR_A, applying
  // Jet-propagated primitive_nuclear_attraction_cartesian to shifted angular momenta yields
  // exact W_{mu,nu} = sum_g <d_g mu | V | d_g nu> and exact dW_{mu,nu}/dR_A.
  auto eval_pvp_primitive = [&](double alpha, const Vec3& a, const molecule::CartesianComponent& la,
                                double beta, const Vec3& b,
                                const molecule::CartesianComponent& lb) -> Jet {
    Jet acc(0.0, out.ncoord);
    for (std::size_t axis = 0; axis < 3; ++axis) {
      molecule::CartesianComponent la_plus = la;
      ++la_plus[axis];
      molecule::CartesianComponent lb_plus = lb;
      ++lb_plus[axis];

      // (-2*alpha) * (-2*beta) * <la+1 | V | lb+1>
      acc = acc + (4.0 * alpha * beta) *
                      primitive_nuclear_attraction_cartesian(alpha, a, la_plus, beta, b, lb_plus,
                                                             atom_coordinates, system);
      if (la[axis] > 0) {
        molecule::CartesianComponent la_minus = la;
        --la_minus[axis];
        // (la) * (-2*beta) * <la-1 | V | lb+1>
        acc = acc - (2.0 * static_cast<double>(la[axis]) * beta) *
                        primitive_nuclear_attraction_cartesian(alpha, a, la_minus, beta, b, lb_plus,
                                                               atom_coordinates, system);
      }
      if (lb[axis] > 0) {
        molecule::CartesianComponent lb_minus = lb;
        --lb_minus[axis];
        // (-2*alpha) * (lb) * <la+1 | V | lb-1>
        acc = acc - (2.0 * alpha * static_cast<double>(lb[axis])) *
                        primitive_nuclear_attraction_cartesian(alpha, a, la_plus, beta, b, lb_minus,
                                                               atom_coordinates, system);
      }
      if (la[axis] > 0 && lb[axis] > 0) {
        molecule::CartesianComponent la_minus = la;
        --la_minus[axis];
        molecule::CartesianComponent lb_minus = lb;
        --lb_minus[axis];
        // (la * lb) * <la-1 | V | lb-1>
        acc = acc + (static_cast<double>(la[axis] * lb[axis])) *
                        primitive_nuclear_attraction_cartesian(alpha, a, la_minus, beta, b,
                                                               lb_minus, atom_coordinates, system);
      }
    }
    return acc;
  };

  for (std::size_t i = 0; i < n; ++i) {
    const AoView& ao_i = aos[i];
    const Vec3& a = atom_coordinates[ao_i.shell->atom_index];
    for (std::size_t j = i; j < n; ++j) {
      const AoView& ao_j = aos[j];
      const Vec3& b = atom_coordinates[ao_j.shell->atom_index];
      Jet sij(0.0, out.ncoord);
      Jet tij(0.0, out.ncoord);
      Jet vij(0.0, out.ncoord);
      Jet wij(0.0, out.ncoord);
      const double component_factor = ao_i.component_normalization * ao_j.component_normalization;
      for (const core::Primitive& pi : ao_i.shell->primitives) {
        for (const core::Primitive& pj : ao_j.shell->primitives) {
          const double weight = component_factor * pi.coefficient * pj.coefficient;
          const ProductionST st = production_overlap_kinetic_cartesian(
              pi.exponent, a, ao_i.angular, ao_i.shell->atom_index, pj.exponent, b, ao_j.angular,
              ao_j.shell->atom_index);
          const Jet v_prim = production_nuclear_attraction_cartesian(
              pi.exponent, a, ao_i.angular, ao_i.shell->atom_index, pj.exponent, b, ao_j.angular,
              ao_j.shell->atom_index, atom_coordinates, system);
          sij = sij + weight * st.overlap;
          tij = tij + weight * st.kinetic;
          vij = vij + weight * v_prim;
          if (include_pvp) {
            const Jet w_prim =
                eval_pvp_primitive(pi.exponent, a, ao_i.angular, pj.exponent, b, ao_j.angular);
            wij = wij + weight * w_prim;
          }
        }
      }
      store_pair(i, j, sij, out.overlap, out.overlap_derivative);
      store_pair(i, j, tij, out.kinetic, out.kinetic_derivative);
      store_pair(i, j, vij, out.nuclear, out.nuclear_derivative);
      if (include_pvp) {
        store_pair(i, j, wij, out.pvp, out.pvp_derivative);
      }
    }
  }

  out.nuclear_repulsion = 0.0;
  for (std::size_t a = 0; a < system.atoms.size(); ++a) {
    for (std::size_t b = 0; b < a; ++b) {
      const auto& first = system.atoms[a];
      const auto& second = system.atoms[b];
      out.nuclear_repulsion += ::generativeqc::generated::nuclear_repulsion::energy(
          static_cast<double>(first.ionic_charge()) * second.ionic_charge(),
          first.position[0] - second.position[0], first.position[1] - second.position[1],
          first.position[2] - second.position[2]);
    }
  }
  out.nuclear_repulsion_derivative.assign(out.ncoord, 0.0);
  if (include_derivatives) {
    molecule::add_nuclear_repulsion_gradient(system, out.nuclear_repulsion_derivative);
  }

  if (!system.ecp_terms.empty() && !spherical_output) {
    out.ecp.assign(n2, 0.0);
    if (include_derivatives) {
      out.ecp_derivative.assign(out.ncoord * n2, 0.0);
    }
    add_ecp(checked_ecp_integrals(system, include_derivatives), out.ecp, out.ecp_derivative);
  }

  if (spherical_output) {
    RelativisticOneElectronData spherical;
    spherical.nbf = target_aos.size();
    spherical.ncoord = out.ncoord;
    spherical.nuclear_repulsion = out.nuclear_repulsion;
    spherical.nuclear_repulsion_derivative = std::move(out.nuclear_repulsion_derivative);
    spherical.overlap = transform_matrix(out.overlap.data(), out.nbf, target_aos);
    spherical.kinetic = transform_matrix(out.kinetic.data(), out.nbf, target_aos);
    spherical.nuclear = transform_matrix(out.nuclear.data(), out.nbf, target_aos);
    if (!out.pvp.empty()) {
      spherical.pvp = transform_matrix(out.pvp.data(), out.nbf, target_aos);
    }
    if (!out.ecp.empty()) {
      spherical.ecp = transform_matrix(out.ecp.data(), out.nbf, target_aos);
    }
    const std::size_t sph_n2 = spherical.nbf * spherical.nbf;
    auto transform_deriv = [&](std::vector<double>& cart_d, std::vector<double>& sph_d) {
      if (cart_d.empty()) return;
      sph_d.reserve(spherical.ncoord * sph_n2);
      for (std::size_t c = 0; c < spherical.ncoord; ++c) {
        auto mat = transform_matrix(cart_d.data() + c * n2, out.nbf, target_aos);
        sph_d.insert(sph_d.end(), mat.begin(), mat.end());
      }
      // Release each Cartesian derivative tensor immediately after projecting it to spherical.
      std::vector<double>().swap(cart_d);
    };
    transform_deriv(out.overlap_derivative, spherical.overlap_derivative);
    transform_deriv(out.kinetic_derivative, spherical.kinetic_derivative);
    transform_deriv(out.nuclear_derivative, spherical.nuclear_derivative);
    transform_deriv(out.pvp_derivative, spherical.pvp_derivative);
    if (!system.ecp_terms.empty()) {
      spherical.ecp.assign(sph_n2, 0.0);
      if (include_derivatives) {
        spherical.ecp_derivative.assign(spherical.ncoord * sph_n2, 0.0);
      }
      add_ecp(checked_ecp_integrals(system, include_derivatives), spherical.ecp,
              spherical.ecp_derivative);
    }
    return spherical;
  }
  return out;
}

std::vector<double> build_range_eri(const core::System& system, CoulombRange range, double omega) {
  if (range == CoulombRange::Full || !std::isfinite(omega) || omega < 0.0)
    throw std::invalid_argument("range ERI requires a finite nonnegative short/long omega");

  const std::size_t cartesian_nbf = molecule::cartesian_ao_count(system);
  const std::size_t n2 = checked_product(cartesian_nbf, cartesian_nbf);
  std::vector<double> eri(checked_product(n2, n2), 0.0);
  const std::vector<AoView> aos = expand_cartesian_aos(system);
  std::vector<Vec3> atom_coordinates;
  atom_coordinates.reserve(system.atoms.size());
  for (const auto& atom : system.atoms)
    atom_coordinates.push_back(
        {Jet(atom.position[0], 0), Jet(atom.position[1], 0), Jet(atom.position[2], 0)});

  for (std::size_t i = 0; i < cartesian_nbf; ++i) {
    const AoView& ao_i = aos[i];
    const Vec3& a = atom_coordinates[ao_i.shell->atom_index];
    for (std::size_t j = 0; j <= i; ++j) {
      const AoView& ao_j = aos[j];
      const Vec3& b = atom_coordinates[ao_j.shell->atom_index];
      for (std::size_t k = 0; k < cartesian_nbf; ++k) {
        const AoView& ao_k = aos[k];
        const Vec3& c = atom_coordinates[ao_k.shell->atom_index];
        for (std::size_t l = 0; l <= k; ++l) {
          if (i * (i + 1) / 2 + j < k * (k + 1) / 2 + l) continue;
          const AoView& ao_l = aos[l];
          const Vec3& d = atom_coordinates[ao_l.shell->atom_index];
          double value = 0.0;
          const double component_factor =
              ao_i.component_normalization * ao_j.component_normalization *
              ao_k.component_normalization * ao_l.component_normalization;
          for (const core::Primitive& pi : ao_i.shell->primitives)
            for (const core::Primitive& pj : ao_j.shell->primitives)
              for (const core::Primitive& pk : ao_k.shell->primitives)
                for (const core::Primitive& pl : ao_l.shell->primitives) {
                  const double weight = component_factor * pi.coefficient * pj.coefficient *
                                        pk.coefficient * pl.coefficient;
                  value += weight * primitive_range_eri_cartesian(
                                        pi.exponent, a, ao_i.angular, pj.exponent, b, ao_j.angular,
                                        pk.exponent, c, ao_k.angular, pl.exponent, d, ao_l.angular,
                                        range, omega);
                }
          if (!std::isfinite(value))
            throw std::runtime_error("nonfinite range-separated ERI value");
          store_eri_symmetry(eri, cartesian_nbf, {i, j, k, l}, value);
        }
      }
    }
  }
  if (system.basis_representation != GENERATIVEQC_BASIS_SPHERICAL) return eri;
  return transform_eri(eri.data(), cartesian_nbf, spherical_expansions(system), true);
}

std::array<double, 12> contract_weighted_eri_shell_derivative(
    const core::System& system, const std::array<std::size_t, 4>& shell_indices,
    std::span<const double> weights) {
  const std::array<std::span<const double>, 1> channels{weights};
  return contract_weighted_eri_shell_derivatives(system, shell_indices, channels).front();
}

bool has_packaged_cpu_eri_shell_derivatives() noexcept {
  return generated_stationary_dispatch::available;
}

namespace {
bool packaged_cpu_eri_shell_supported(unsigned angular_momentum) noexcept {
  if (angular_momentum == 3) return generated_full_range_derivative_available;
  const auto expected = molecule::cartesian_count(angular_momentum);
  const auto available = static_cast<std::size_t>(std::count_if(
      std::begin(generated_stationary_dispatch::components),
      std::end(generated_stationary_dispatch::components), [&](const auto& component) {
        return component[0] + component[1] + component[2] == angular_momentum;
      }));
  return expected != 0 && available == expected;
}
}  // namespace

bool supports_packaged_cpu_eri_shell_derivatives(
    const core::System& system, const std::array<std::size_t, 4>& shell_indices) noexcept {
  return has_packaged_cpu_eri_shell_derivatives() &&
         std::all_of(shell_indices.begin(), shell_indices.end(), [&](std::size_t index) {
           return index < system.shells.size() &&
                  packaged_cpu_eri_shell_supported(system.shells[index].angular_momentum);
         });
}

namespace {
using PackagedEriBinding = std::array<int, 9>;

#if GENERATIVEQC_LINKED_HOST_ERI_FIRST
constexpr std::uint64_t packaged_f_passes = 1;
#else
constexpr std::uint64_t packaged_f_passes = 3;
#endif

const PackagedEriBinding* packaged_eri_binding(
    const std::array<molecule::CartesianComponent, 4>& components) {
  if (!generated_stationary_dispatch::available) return nullptr;
  std::size_t component_index = 0;
  for (const auto& component : components) {
    const auto label = std::find(std::begin(generated_stationary_dispatch::components),
                                 std::end(generated_stationary_dispatch::components), component);
    if (label == std::end(generated_stationary_dispatch::components)) return nullptr;
    component_index = generated_stationary_dispatch::component_count * component_index +
                      (label - std::begin(generated_stationary_dispatch::components));
  }
  return &generated_stationary_dispatch::bindings[generated_stationary_dispatch::eri_offset +
                                                  component_index];
}

/** One native owner restores the generated canonical shell and axis slots.
 * The record's final field is an explicit kernel weight, not AO normalization. */
bool evaluate_packaged_eri_derivative(const PackagedEriBinding& binding,
                                      const std::array<double, 17>& record,
                                      std::array<double, 12>& derivative) {
  std::array<double, 17> canonical{};
  canonical[16] = record[16];
  for (std::size_t slot = 0; slot < 4; ++slot) {
    const auto original_slot = static_cast<std::size_t>(binding[2 + slot]);
    canonical[slot] = record[original_slot];
    for (std::size_t axis = 0; axis < 3; ++axis)
      canonical[4 + 3 * slot + axis] = record[4 + 3 * original_slot + binding[6 + axis]];
  }
  std::array<double, 12> values{};
  if (generated_stationary_dispatch::evaluators[binding[0]](binding[1], canonical.data(), 1,
                                                            values.data()) != 0)
    return false;
  for (std::size_t slot = 0; slot < 4; ++slot)
    for (std::size_t axis = 0; axis < 3; ++axis)
      derivative[3 * binding[2 + slot] + binding[6 + axis]] = values[3 * slot + axis];
  return true;
}

/** Restore compiler-canonicalized slots before channel weighting. A unit
 * external weight evaluates the primitive once for every independent J/K
 * channel; coefficients and public-AO normalization stay in the shared loop. */
std::array<double, 12> packaged_f_eri_derivative(
    const std::array<const core::Primitive*, 4>& primitives,
    const std::array<const molecule::CartesianExpansionTerm*, 4>& terms,
    const std::array<Vec3, 4>& centers) {
#if GENERATIVEQC_LINKED_HOST_ERI_FIRST
  // The complete host Hessian core already links this compiler-owned leaf.
  // It provides all Cartesian slots in one pass, excluding external weights.
  std::array<unsigned, 4> angular{};
  std::array<double, 16> record{};
  unsigned component = 0;
  for (std::size_t slot = 0; slot < terms.size(); ++slot) {
    const auto& powers = terms[slot]->component;
    const auto degree = powers[0] + powers[1] + powers[2];
    angular[slot] = degree;
    // CCA orders descending x, then ascending z for a fixed x.
    const auto transverse = degree - powers[0];
    const auto local = transverse * (transverse + 1) / 2 + powers[2];
    component = component * static_cast<unsigned>(molecule::cartesian_count(degree)) + local;
    record[slot] = primitives[slot]->exponent;
    for (std::size_t axis = 0; axis < 3; ++axis)
      record[4 + 3 * slot + axis] = centers[slot][axis].value;
  }
  std::array<double, 13> first{};
  if (!full_range_primitive_first_cpu(angular.data(), component, record.data(), first.data()))
    throw std::runtime_error("factorized full-range f-shell ERI derivative failed");
  std::array<double, 12> values{};
  std::copy_n(first.begin() + 1, values.size(), values.begin());
  return values;
#else
  std::array<double, 4> exponents{};
  std::array<double, 12> positions{}, values{};
  std::array<unsigned, 12> powers{};
  for (std::size_t slot = 0; slot < terms.size(); ++slot) {
    exponents[slot] = primitives[slot]->exponent;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      positions[3 * slot + axis] = centers[slot][axis].value;
      powers[3 * slot + axis] = terms[slot]->component[axis];
    }
  }
  if (generativeqc_full_range_primitive_derivative_cpu(exponents.data(), positions.data(),
                                                       powers.data(), values.data()) != 0)
    throw std::runtime_error("generated full-range f-shell ERI derivative failed");
  return values;
#endif
}

/** Contract s/p/d primitive records in bounded pages. Resolve the shell/axis
 * permutation once per Cartesian component tuple, not once per primitive.
 * Radial coefficients are shared by all J/K channels; their separate AO
 * cotangents are applied by the caller after the primitive contraction. */
std::array<double, 12> packaged_spd_eri_derivative(
    const std::array<const core::Shell*, 4>& shells,
    const std::array<const molecule::CartesianExpansionTerm*, 4>& terms,
    const std::array<Vec3, 4>& centers, std::uint64_t& evaluations) {
  std::array<molecule::CartesianComponent, 4> components{};
  for (std::size_t slot = 0; slot < 4; ++slot) components[slot] = terms[slot]->component;
  const auto* binding = packaged_eri_binding(components);
  if (!binding) throw std::invalid_argument("packaged CPU ERI component is unsupported");
  std::array<double, 17> canonical{};
  for (std::size_t slot = 0; slot < 4; ++slot) {
    const auto original = static_cast<std::size_t>((*binding)[2 + slot]);
    for (std::size_t axis = 0; axis < 3; ++axis)
      canonical[4 + 3 * slot + axis] = centers[original][(*binding)[6 + axis]].value;
  }
  constexpr std::size_t record_width = 17, page_records = 16;
  std::array<double, record_width * page_records> page;
  std::array<double, 12> derivative{};
  std::size_t count = 0;
  const auto flush = [&] {
    std::array<double, 12> values{};
    if (generated_stationary_dispatch::evaluators[(*binding)[0]]((*binding)[1], page.data(), count,
                                                                 values.data()) != 0)
      throw std::runtime_error("packaged CPU ERI derivative failed");
    if (count > std::numeric_limits<std::uint64_t>::max() - evaluations)
      throw std::overflow_error("weighted ERI primitive count overflow");
    evaluations += count;
    count = 0;
    for (std::size_t slot = 0; slot < 4; ++slot)
      for (std::size_t axis = 0; axis < 3; ++axis)
        derivative[3 * (*binding)[2 + slot] + (*binding)[6 + axis]] += values[3 * slot + axis];
  };
  for (const auto& first : shells[0]->primitives)
    for (const auto& second : shells[1]->primitives)
      for (const auto& third : shells[2]->primitives)
        for (const auto& fourth : shells[3]->primitives) {
          const std::array exponents{first.exponent, second.exponent, third.exponent,
                                     fourth.exponent};
          for (std::size_t slot = 0; slot < 4; ++slot)
            canonical[slot] = exponents[(*binding)[2 + slot]];
          canonical[16] =
              first.coefficient * second.coefficient * third.coefficient * fourth.coefficient;
          std::copy(canonical.begin(), canonical.end(), page.begin() + record_width * count);
          if (++count == page_records) flush();
        }
  if (count) flush();
  return derivative;
}

/** Packaged leaves expose only tangents; their former Jet primal is zero.
 * Retain the generated scalar-AD multiply/add, including its zero tangent
 * term and nonfinite primal check, without allocating per primitive/channel.
 * Channel storage is already sized by the caller; publication remains final. */
void accumulate_packaged_eri_derivative(Jet& sum, double weight,
                                        const std::array<double, 12>& derivative) {
  const generated_scalar_ad::Multiply scale(weight, 0.0);
  const generated_scalar_ad::Add add(sum.value, scale.value);
  sum.value = add.value;
  for (std::size_t coordinate = 0; coordinate < derivative.size(); ++coordinate)
    sum.derivative[coordinate] =
        add.tangent(sum.derivative[coordinate], scale.tangent(0.0, derivative[coordinate]));
}
}  // namespace

PackagedEriGradientStatus packaged_eri_primitive_gradient(const unsigned* angular,
                                                          unsigned component, const double* record,
                                                          double* output) {
  if (!angular || !record || !output) return PackagedEriGradientStatus::EvaluationFailed;
  if (!generated_stationary_dispatch::available ||
      std::any_of(angular, angular + 4, [](unsigned order) { return order > 2; }))
    return PackagedEriGradientStatus::Unavailable;
  // This is the public CCA component order, not compiler-canonical shell order.
  constexpr unsigned powers[3][6][3] = {
      {{0, 0, 0}},
      {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}},
      {{2, 0, 0}, {1, 1, 0}, {1, 0, 1}, {0, 2, 0}, {0, 1, 1}, {0, 0, 2}}};
  std::array<molecule::CartesianComponent, 4> components{};
  unsigned remaining = component;
  for (int slot = 3; slot >= 0; --slot) {
    const auto count = (angular[slot] + 1) * (angular[slot] + 2) / 2;
    std::copy_n(powers[angular[slot]][remaining % count], 3, components[slot].begin());
    remaining /= count;
  }
  if (remaining) return PackagedEriGradientStatus::EvaluationFailed;
  const auto* binding = packaged_eri_binding(components);
  if (!binding) return PackagedEriGradientStatus::Unavailable;
  std::array<double, 17> unscaled{};
  unscaled[16] = 1.0;
  for (std::size_t slot = 0; slot < 4; ++slot) {
    unscaled[slot] = record[slot];
    for (std::size_t axis = 0; axis < 3; ++axis)
      // Keep small separations accurate near a large common origin. All four
      // independent partials still survive until the physical-owner projection.
      unscaled[4 + 3 * slot + axis] = record[4 + 3 * slot + axis] - record[13 + axis];
  }
  std::array<double, 12> gradient{};
  if (!evaluate_packaged_eri_derivative(*binding, unscaled, gradient))
    return PackagedEriGradientStatus::EvaluationFailed;
  std::copy(gradient.begin(), gradient.end(), output);
  return PackagedEriGradientStatus::Success;
}

std::vector<std::array<double, 12>> contract_weighted_eri_shell_derivatives(
    const core::System& system, const std::array<std::size_t, 4>& shell_indices,
    std::span<const std::span<const double>> weights, std::uint64_t* primitive_evaluations,
    WeightedEriDerivativeExecution execution) {
  if (weights.empty()) throw std::invalid_argument("weighted ERI shell channels are empty");
  const bool packaged = execution == WeightedEriDerivativeExecution::PackagedCpu;
  if (packaged && !has_packaged_cpu_eri_shell_derivatives())
    throw std::invalid_argument("packaged CPU ERI derivatives were disabled at build time");
  std::array<const core::Shell*, 4> shells{};
  std::array<std::vector<molecule::AoExpansion>, 4> expansions{};
  std::size_t expected = 1;
  for (std::size_t slot = 0; slot < shells.size(); ++slot) {
    if (shell_indices[slot] >= system.shells.size())
      throw std::invalid_argument("weighted ERI shell index is out of range");
    shells[slot] = &system.shells[shell_indices[slot]];
    if (packaged && !packaged_cpu_eri_shell_supported(shells[slot]->angular_momentum))
      throw std::invalid_argument(
          "packaged CPU ERI derivatives require supported shell components");
    expansions[slot] =
        molecule::ao_expansions(shells[slot]->angular_momentum, system.basis_representation);
    expected = checked_product(expected, expansions[slot].size());
  }
  for (const auto channel : weights)
    if (channel.size() != expected ||
        !std::all_of(channel.begin(), channel.end(),
                     [](double value) { return std::isfinite(value); }))
      throw std::invalid_argument("weighted ERI shell weights are inconsistent or nonfinite");

  constexpr std::size_t coordinates = 12;
  std::array<Vec3, 4> centers{};
  for (std::size_t slot = 0; slot < centers.size(); ++slot) {
    const auto atom = shells[slot]->atom_index;
    if (atom >= system.atoms.size())
      throw std::invalid_argument("weighted ERI shell atom is out of range");
    for (std::size_t axis = 0; axis < 3; ++axis)
      centers[slot][axis] =
          Jet::variable(system.atoms[atom].position[axis], coordinates, 3 * slot + axis);
  }

  std::vector<Jet> contracted(weights.size(), Jet(0.0, coordinates));
  std::uint64_t evaluations = 0;
  std::size_t cursor = 0;
  for (const auto& ao_i : expansions[0])
    for (const auto& ao_j : expansions[1])
      for (const auto& ao_k : expansions[2])
        for (const auto& ao_l : expansions[3]) {
          const auto weight_index = cursor++;
          if (std::all_of(weights.begin(), weights.end(),
                          [&](auto channel) { return channel[weight_index] == 0.0; }))
            continue;
          for (const auto& ei : ao_i)
            for (const auto& ej : ao_j)
              for (const auto& ek : ao_k)
                for (const auto& el : ao_l) {
                  const std::array<const molecule::CartesianExpansionTerm*, 4> terms{&ei, &ej, &ek,
                                                                                     &el};
                  const bool packaged_f =
                      packaged && std::any_of(terms.begin(), terms.end(), [](const auto* term) {
                        return term->component[0] + term->component[1] + term->component[2] == 3;
                      });
                  const auto component_weight = [&](std::size_t channel) {
                    double weight = weights[channel][weight_index];
                    for (const auto* term : terms)
                      weight *= term->coefficient *
                                molecule::cartesian_component_normalization(term->component);
                    return weight;
                  };
                  if (packaged && !packaged_f) {
                    const auto derivative =
                        packaged_spd_eri_derivative(shells, terms, centers, evaluations);
                    for (std::size_t channel = 0; channel < weights.size(); ++channel)
                      if (weights[channel][weight_index] != 0.0)
                        accumulate_packaged_eri_derivative(contracted[channel],
                                                           component_weight(channel), derivative);
                    continue;
                  }
                  const std::uint64_t recurrence_passes = packaged_f ? packaged_f_passes : 1;
                  for (const auto& pi : shells[0]->primitives)
                    for (const auto& pj : shells[1]->primitives)
                      for (const auto& pk : shells[2]->primitives)
                        for (const auto& pl : shells[3]->primitives) {
                          if (evaluations >
                              std::numeric_limits<std::uint64_t>::max() - recurrence_passes)
                            throw std::overflow_error("weighted ERI primitive count overflow");
                          evaluations += recurrence_passes;
                          Jet derivative;
                          std::array<double, coordinates> packaged_derivative{};
                          if (packaged)
                            packaged_derivative =
                                packaged_f_eri_derivative({&pi, &pj, &pk, &pl}, terms, centers);
                          else
                            derivative = primitive_eri_cartesian(
                                pi.exponent, centers[0], ei.component, pj.exponent, centers[1],
                                ej.component, pk.exponent, centers[2], ek.component, pl.exponent,
                                centers[3], el.component);
                          for (std::size_t channel = 0; channel < weights.size(); ++channel) {
                            if (weights[channel][weight_index] == 0.0) continue;
                            const double primitive_weight = component_weight(channel) *
                                                            pi.coefficient * pj.coefficient *
                                                            pk.coefficient * pl.coefficient;
                            if (packaged)
                              accumulate_packaged_eri_derivative(
                                  contracted[channel], primitive_weight, packaged_derivative);
                            else
                              contracted[channel] =
                                  contracted[channel] + primitive_weight * derivative;
                          }
                        }
                }
        }
  std::vector<std::array<double, coordinates>> result(weights.size());
  for (std::size_t channel = 0; channel < weights.size(); ++channel) {
    if (!std::isfinite(contracted[channel].value) ||
        !std::all_of(contracted[channel].derivative.begin(), contracted[channel].derivative.end(),
                     [](double value) { return std::isfinite(value); }))
      throw std::runtime_error("weighted ERI shell derivative is nonfinite");
    std::copy(contracted[channel].derivative.begin(), contracted[channel].derivative.end(),
              result[channel].begin());
  }
  if (primitive_evaluations) *primitive_evaluations = evaluations;
  return result;
}

std::vector<double> contract_weighted_one_electron_derivative(
    const core::System& system, std::span<const double> overlap_weights,
    std::span<const double> hcore_weights, bool include_nuclear_repulsion,
    bool include_ecp_residual) {
  const auto n = molecule::ao_count(system);
  const auto matrix_size = checked_product(n, n);
  if (overlap_weights.size() != matrix_size || hcore_weights.size() != matrix_size ||
      !std::all_of(overlap_weights.begin(), overlap_weights.end(),
                   [](double value) { return std::isfinite(value); }) ||
      !std::all_of(hcore_weights.begin(), hcore_weights.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::invalid_argument("streamed one-electron weights are inconsistent or nonfinite");

  const auto ncoord = checked_product(system.atoms.size(), std::size_t{3});
  std::vector<Vec3> atoms(system.atoms.size());
  for (std::size_t atom = 0; atom < system.atoms.size(); ++atom)
    for (std::size_t axis = 0; axis < 3; ++axis)
      atoms[atom][axis] = Jet::variable(system.atoms[atom].position[axis], ncoord, 3 * atom + axis);

  std::vector<std::size_t> offsets(system.shells.size() + 1, 0);
  std::vector<std::vector<molecule::AoExpansion>> expansions(system.shells.size());
  for (std::size_t shell = 0; shell < system.shells.size(); ++shell) {
    if (system.shells[shell].atom_index >= system.atoms.size())
      throw std::invalid_argument("streamed one-electron shell atom is out of range");
    expansions[shell] =
        molecule::ao_expansions(system.shells[shell].angular_momentum, system.basis_representation);
    offsets[shell + 1] = checked_sum(offsets[shell], expansions[shell].size());
  }
  if (offsets.back() != n)
    throw std::runtime_error("streamed one-electron shell offsets disagree with the system");

  Jet contracted(0.0, ncoord);
  const auto accumulate_shell_row = [&](std::size_t si, Jet& target) {
    const auto& shell_i = system.shells[si];
    const auto& center_i = atoms[shell_i.atom_index];
    for (std::size_t sj = 0; sj < system.shells.size(); ++sj) {
      const auto& shell_j = system.shells[sj];
      const auto& center_j = atoms[shell_j.atom_index];
      for (std::size_t i = 0; i < expansions[si].size(); ++i)
        for (std::size_t j = 0; j < expansions[sj].size(); ++j) {
          const auto index = (offsets[si] + i) * n + offsets[sj] + j;
          const double overlap_weight = overlap_weights[index];
          const double hcore_weight = hcore_weights[index];
          if (overlap_weight == 0.0 && hcore_weight == 0.0) continue;
          for (const auto& ei : expansions[si][i])
            for (const auto& ej : expansions[sj][j]) {
              const double component_weight =
                  ei.coefficient * molecule::cartesian_component_normalization(ei.component) *
                  ej.coefficient * molecule::cartesian_component_normalization(ej.component);
              for (const auto& pi : shell_i.primitives)
                for (const auto& pj : shell_j.primitives) {
                  const double primitive_weight =
                      component_weight * pi.coefficient * pj.coefficient;
                  const ProductionST st = production_overlap_kinetic_cartesian(
                      pi.exponent, center_i, ei.component, shell_i.atom_index, pj.exponent,
                      center_j, ej.component, shell_j.atom_index);
                  if (overlap_weight != 0.0)
                    target = target + overlap_weight * primitive_weight * st.overlap;
                  if (hcore_weight != 0.0)
                    target = target + hcore_weight * primitive_weight *
                                          (st.kinetic + production_nuclear_attraction_cartesian(
                                                            pi.exponent, center_i, ei.component,
                                                            shell_i.atom_index, pj.exponent,
                                                            center_j, ej.component,
                                                            shell_j.atom_index, atoms, system));
                }
            }
        }
    }
  };
  bool serial_required = true;
#if defined(__EMSCRIPTEN__) && defined(__EMSCRIPTEN_PTHREADS__)
  const unsigned web_nthreads = runtime::web_threads::worker_count(system.shells.size());
  if (web_nthreads > 1U) {
    std::vector<Jet> partials(web_nthreads, Jet(0.0, ncoord));
    runtime::web_threads::run_parallel(web_nthreads, [&](unsigned tid, unsigned active) {
      auto& local = partials[tid];
      for (std::size_t si = tid; si < system.shells.size(); si += active) {
        accumulate_shell_row(si, local);
      }
    });
    for (const auto& local : partials) contracted = contracted + local;
    const bool threaded_finite =
        std::isfinite(contracted.value) &&
        std::all_of(contracted.derivative.begin(), contracted.derivative.end(),
                    [](double value) { return std::isfinite(value); });
    if (threaded_finite) {
      serial_required = false;
    } else {
      // Different grouping across workers can overflow cancelling large weights;
      // retry in deterministic serial row order before failing.
      contracted = Jet(0.0, ncoord);
    }
  }
#endif
  if (serial_required) {
    for (std::size_t si = 0; si < system.shells.size(); ++si) {
      accumulate_shell_row(si, contracted);
    }
  }
  if (include_nuclear_repulsion)
    for (std::size_t a = 0; a < system.atoms.size(); ++a)
      for (std::size_t b = 0; b < a; ++b)
        contracted = contracted + static_cast<double>(system.atoms[a].ionic_charge() *
                                                      system.atoms[b].ionic_charge()) /
                                      sqrt(distance_squared(atoms[a], atoms[b]));
  // The Coulomb attraction above already uses ionic charges. Add only the
  // residual local/nonlocal operator from the same checked ECP provider as SCF.
  // Pure overlap/Pulay calls have no ECP cotangent and need no quadrature.
  if (include_ecp_residual && !system.ecp_terms.empty() &&
      std::any_of(hcore_weights.begin(), hcore_weights.end(), [](double x) { return x != 0; })) {
    const auto gradient = checked_ecp_gradient(system, hcore_weights);
    for (std::size_t coordinate = 0; coordinate < ncoord; ++coordinate)
      contracted.derivative[coordinate] += gradient[coordinate];
  }
  if (!std::isfinite(contracted.value) ||
      !std::all_of(contracted.derivative.begin(), contracted.derivative.end(),
                   [](double value) { return std::isfinite(value); }))
    throw std::runtime_error("streamed one-electron derivative is nonfinite");
  return contracted.derivative;
}

}  // namespace generativeqc::integrals

// Keep this adapter in the evaluator translation unit so it reuses the exact
// contracted primitive mathematics without exporting recurrence internals.
namespace generativeqc::posthf {
using namespace generativeqc::integrals;

struct RawSource::Impl {
  core::System orbital, auxiliary;
  std::vector<double> ecp_matrix;
  bool has_auxiliary = false;
  std::vector<AoView> aos, aux;
  std::vector<GlobalAoExpansion> public_aos, public_aux;
  std::vector<Vec3> centers;

  double cartesian(Operator op, const std::array<const AoView*, 4>& slots) const {
    const bool one = op == Operator::overlap || op == Operator::hcore;
    const unsigned rank = op == Operator::eri ? 4 : op == Operator::three_center ? 3 : 2;
    std::array<core::Primitive, 4> primitive{};
    double result = 0;
    auto evaluate = [&](auto&& self, unsigned slot, double weight) -> void {
      if (slot < rank) {
        for (const auto& p : slots[slot]->shell->primitives) {
          primitive[slot] = p;
          self(self, slot + 1, weight * p.coefficient * slots[slot]->component_normalization);
        }
        return;
      }
      const auto& a = centers[slots[0]->shell->atom_index];
      const auto& b = centers[slots[1]->shell->atom_index];
      if (one) {
        if (op == Operator::overlap) {
          result +=
              weight * reference_overlap_cartesian(primitive[0].exponent, a, slots[0]->angular,
                                                   primitive[1].exponent, b, slots[1]->angular)
                           .value;
        } else {
          result +=
              weight * (reference_kinetic_cartesian(primitive[0].exponent, a, slots[0]->angular,
                                                    primitive[1].exponent, b, slots[1]->angular) +
                        primitive_nuclear_attraction_cartesian(
                            primitive[0].exponent, a, slots[0]->angular, primitive[1].exponent, b,
                            slots[1]->angular, centers, orbital))
                           .value;
        }
        return;
      }
      const molecule::CartesianComponent zero{0, 0, 0};
      if (op == Operator::metric) {
        result += weight * primitive_eri_cartesian(primitive[0].exponent, a, slots[0]->angular, 0,
                                                   a, zero, primitive[1].exponent, b,
                                                   slots[1]->angular, 0, b, zero)
                               .value;
      } else {
        const auto& c = centers[slots[2]->shell->atom_index];
        const auto& d = rank == 4 ? centers[slots[3]->shell->atom_index] : c;
        result += weight * primitive_eri_cartesian(primitive[0].exponent, a, slots[0]->angular,
                                                   primitive[1].exponent, b, slots[1]->angular,
                                                   primitive[2].exponent, c, slots[2]->angular,
                                                   rank == 4 ? primitive[3].exponent : 0, d,
                                                   rank == 4 ? slots[3]->angular : zero)
                               .value;
      }
    };
    evaluate(evaluate, 0, 1);
    return result;
  }

  double value(Operator op, const std::array<std::size_t, 4>& indices) const {
    const unsigned rank = op == Operator::eri ? 4 : op == Operator::three_center ? 3 : 2;
    std::array<const AoView*, 4> slots{};
    double result = 0;
    auto expand = [&](auto&& self, unsigned slot, double weight) -> void {
      if (slot == rank) {
        result += weight * cartesian(op, slots);
        return;
      }
      const bool auxiliary_slot =
          op == Operator::metric || (op == Operator::three_center && slot == 2);
      const auto& expansion = (auxiliary_slot ? public_aux : public_aos)[indices[slot]];
      const auto& source = auxiliary_slot ? aux : aos;
      for (const auto& term : expansion) {
        slots[slot] = &source[term.cartesian_ao];
        self(self, slot + 1, weight * term.coefficient);
      }
    };
    expand(expand, 0, 1);
    if (op == Operator::hcore && !ecp_matrix.empty())
      result += ecp_matrix[indices[0] * public_aos.size() + indices[1]];
    return result;
  }
};

RawSource::RawSource(core::System orbital, const core::System* auxiliary)
    : impl_(std::make_unique<Impl>()) {
  impl_->orbital = std::move(orbital);
  for (const auto& shell : impl_->orbital.shells)
    if (shell.angular_momentum > 4)
      throw std::invalid_argument("raw post-HF source supports through g");
  impl_->aos = expand_cartesian_aos(impl_->orbital);
  impl_->public_aos = public_ao_expansions(impl_->orbital);
  if (!impl_->orbital.ecp_terms.empty()) {
    const auto ecp = checked_ecp_integrals(impl_->orbital, false);
    impl_->ecp_matrix = ecp.local;
    for (std::size_t i = 0; i < impl_->ecp_matrix.size(); ++i)
      impl_->ecp_matrix[i] += ecp.nonlocal[i];
  }
  for (const auto& atom : impl_->orbital.atoms) {
    Vec3 position;
    for (unsigned axis = 0; axis < 3; ++axis) position[axis] = Jet(atom.position[axis], 0);
    impl_->centers.push_back(std::move(position));
  }
  if (auxiliary) {
    require_matching_density_fitting_geometry(impl_->orbital, *auxiliary);
    for (const auto& shell : auxiliary->shells)
      if (shell.angular_momentum > 4)
        throw std::invalid_argument("raw auxiliary source supports through g");
    impl_->auxiliary = *auxiliary;
    impl_->has_auxiliary = true;
    impl_->aux = expand_cartesian_aos(impl_->auxiliary);
    impl_->public_aux = public_ao_expansions(impl_->auxiliary);
  }
}
RawSource::~RawSource() = default;
const core::System& RawSource::orbital() const { return impl_->orbital; }
const core::System& RawSource::auxiliary() const {
  if (!impl_->has_auxiliary) throw std::invalid_argument("auxiliary basis required");
  return impl_->auxiliary;
}
std::size_t RawSource::retained_numeric_bytes() const {
  auto bytes = source_capacity(impl_->orbital);
  if (impl_->has_auxiliary) bytes = checked_add(bytes, source_capacity(impl_->auxiliary));
  return checked_add(bytes, checked_mul(sizeof(double), impl_->ecp_matrix.capacity()));
}
std::size_t RawSource::nbf() const { return impl_->public_aos.size(); }
std::size_t RawSource::naux() const { return impl_->public_aux.size(); }
void RawSource::read(Operator op, const std::array<std::size_t, 4>& begin,
                     const std::array<std::size_t, 4>& count, double* out,
                     std::size_t elements) const {
  if (op < Operator::overlap || op > Operator::three_center)
    throw std::invalid_argument("unknown raw operator");
  const unsigned rank = op == Operator::eri ? 4 : op == Operator::three_center ? 3 : 2;
  if ((op == Operator::metric || op == Operator::three_center) && !impl_->has_auxiliary)
    throw std::invalid_argument("auxiliary basis required");
  std::size_t size = 1;
  for (unsigned slot = 0; slot < 4; ++slot) {
    const std::size_t dimension =
        slot >= rank
            ? 1
            : (op == Operator::metric || (op == Operator::three_center && slot == 2) ? naux()
                                                                                     : nbf());
    if (begin[slot] > dimension || count[slot] > dimension - begin[slot])
      throw std::invalid_argument("raw tile exceeds source bounds");
    if (count[slot] && size > SIZE_MAX / count[slot])
      throw std::overflow_error("raw tile size overflow");
    size *= count[slot];
  }
  if (size != elements || (size && !out)) throw std::invalid_argument("raw output size mismatch");
  std::size_t cursor = 0;
  std::array<std::size_t, 4> indices{};
  auto traverse = [&](auto&& self, unsigned slot) -> void {
    if (slot == 4) {
      out[cursor++] = impl_->value(op, indices);
      return;
    }
    for (std::size_t i = 0; i < count[slot]; ++i) {
      indices[slot] = begin[slot] + i;
      self(self, slot + 1);
    }
  };
  traverse(traverse, 0);
}
}  // namespace generativeqc::posthf
