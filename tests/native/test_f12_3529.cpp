#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "integrals/density_fitting_metric.hpp"
#include "integrals/ecp.hpp"
#include "integrals/ecp_f12_catalog.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ao_mo_cuda.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_pair_metric.hpp"
#include "posthf/f12_pair_parallel.hpp"
#include "scf/cuda/df_spin_domain.hpp"
#include "scf/initial_guess/huckel.hpp"
#include "scf/mean_field.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cuda_runtime_api.h>
#endif

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_3529 failure: " + message);
  }
}

void require_near(double actual, double ref, double tol, const std::string& label) {
  require(std::isfinite(actual) && std::isfinite(ref), label + " contains non-finite value");
  const double err = std::abs(actual - ref);
  if (!std::isfinite(err) || err > tol) {
    std::ostringstream oss;
    oss << std::setprecision(15) << label << " mismatch: actual=" << actual << " ref=" << ref
        << std::scientific << " err=" << err << " tol=" << tol;
    throw std::runtime_error("test_f12_3529 failure: " + oss.str());
  }
}

void test_pair_metric_products() {
  using generativeqc::f12::detail::PairMetricProducts;
  using generativeqc::f12::detail::run_ordered_parallel_pairs;
  using Size = std::size_t;
  constexpr Size aux = 33, ri = 35;
  const std::vector<Size> active{3, 1};
  std::vector<double> a(aux * aux), a2(aux * aux);
  std::vector<std::vector<double>> fits(4, std::vector<double>(aux * ri));
  for (Size i = 0; i < a.size(); ++i) {
    a[i] = int(i % 29) - 13;
    a2[i] = int(i % 47) - 24;
  }
  for (Size j = 0; j < fits.size(); ++j) {
    for (Size i = 0; i < fits[j].size(); ++i) fits[j][i] = int((j + i) % 19) - 8;
  }
  // The independent integer oracle is exact in both FP64 and DD.
  std::atomic<Size> launches{0};
  auto check = [&](const double* lhs, const double* rhs, bool transpose, double alpha,
                   double beta) {
    std::vector<double> c(aux * ri, 2.0);
    PairMetricProducts::apply(
        transpose, false, aux, ri, aux, alpha, lhs, aux, rhs, ri, beta, c.data(), ri, [&] {
          ++launches;
#if GENERATIVEQC_HAS_CUDA
          generativeqc::f12::dd_gemm_cuda(0, transpose, false, aux, ri, aux, alpha, lhs, aux, rhs,
                                          ri, beta, c.data(), ri);
#else
      for (Size i = 0; i < aux; ++i) {
        for (Size j = 0; j < ri; ++j) {
          auto& dst = c[i * ri + j];
          dst *= beta;
          for (Size t = 0; t < aux; ++t) {
            dst += alpha * lhs[transpose ? t * aux + i : i * aux + t] * rhs[t * ri + j];
          }
        }
      }
#endif
        });
    for (Size i = 0; i < aux; ++i) {
      for (Size j = 0; j < ri; ++j) {
        int expected = 0;
        for (Size k = 0; k < aux; ++k) {
          expected += int(lhs[transpose ? k * aux + i : i * aux + k]) * int(rhs[k * ri + j]);
        }
        if (c[i * ri + j] != expected * alpha + 2.0 * beta) {
          throw std::runtime_error("wrong RHF metric product");
        }
      }
    }
  };
  for (int round = 0; round < 2; ++round) {
    fits[3][0] += round;
    PairMetricProducts pool(aux, ri, a, a2, fits, active, 8192, 4);
    PairMetricProducts tiny(aux, ri, a, a2, fits, active, 1, 4);
    launches = 0;
    {
      PairMetricProducts::Scope bind(pool);
      bool threw = false;
      std::vector<double> scratch(aux * ri);
      try {
        PairMetricProducts::apply(false, false, aux, ri, aux, 1.0, a.data(), aux, fits[3].data(),
                                  ri, 0.0, scratch.data(), ri,
                                  [] { throw std::runtime_error("failed before publication"); });
      } catch (const std::runtime_error&) {
        threw = true;
      }
      require(threw, "failed producer must propagate");
    }
    run_ordered_parallel_pairs(16, 4, [&](Size worker, Size workers, auto&& commit) {
      PairMetricProducts::Scope bind(pool);
      for (Size p = worker; p < 16; p += workers) {
        for (auto j : active) {
          check(a.data(), fits[j].data(), false, 1, 0);
          check(a2.data(), fits[j].data(), false, 1, 0);
        }
        commit(p, [] {});
      }
    });
    require(launches == 4, "publish one immutable product per metric and fit");
    {
      PairMetricProducts::Scope bind(pool);
      {
        PairMetricProducts::Scope disable(tiny);
        check(a.data(), fits[3].data(), false, 1, 0);
        check(a.data(), fits[3].data(), false, 1, 0);
      }
      check(a.data(), fits[3].data(), false, 1, 0);
      check(a.data(), fits[0].data(), false, 1, 0);
      check(a.data(), fits[3].data(), true, 1, 0);
      check(a.data(), fits[3].data(), false, -1, 0);
      check(a.data(), fits[3].data(), false, 1, 1);
      const auto other = a;
      check(other.data(), fits[3].data(), false, 1, 0);
    }
    check(a.data(), fits[3].data(), false, 1, 0);
    require(launches == 12, "RHF metric budget, lifetime or identity fallback");
  }
  std::cout << "[PASS] RHF pair metric reuse, failed producer and bounded fallback\n";
}

#if GENERATIVEQC_HAS_CUDA
void test_cuda_dd_gemm_update() {
  using generativeqc::f12::dd_gemm_cuda;
  using generativeqc::f12::dd_gemm_hilo_cuda;

  // The dot product is 1 + 2^-54, which rounds to 1 in FP64 before subtraction.
  constexpr double m[] = {1.0, 0x1p-27};
  constexpr double s_xx = 1.0 + 0x1p-52;
  constexpr double s_perp = 3.0 * 0x1p-54;
  double hi = s_xx;
  dd_gemm_cuda(0, true, false, 1, 1, 2, -1.0, m, 1, m, 1, 1.0, &hi, 1);
  require_near(hi, s_perp, 0.0, "CUDA DD scalar writeback after cancellation");

  hi = s_xx;
  dd_gemm_hilo_cuda(0, true, false, 1, 1, 2, -1.0, m, nullptr, 1, m, nullptr, 1, 1.0, &hi, nullptr,
                    1);
  require_near(hi, s_perp, 0.0, "CUDA DD hilo GEMM with scalar writeback after cancellation");

  hi = std::numeric_limits<double>::quiet_NaN();
  double lo = hi;
  dd_gemm_hilo_cuda(0, true, false, 1, 1, 2, 1.0, m, nullptr, 1, m, nullptr, 1, 0.0, &hi, &lo, 1);
  require_near(hi, 1.0, 0.0, "CUDA DD hilo GEMM overwrite high part");
  require_near(lo, 0x1p-54, 0.0, "CUDA DD hilo GEMM overwrite low part");

  hi = s_xx;
  lo = 0x1p-55;
  dd_gemm_hilo_cuda(0, true, false, 1, 1, 2, -1.0, m, nullptr, 1, m, nullptr, 1, 1.0, &hi, &lo, 1);
  require_near(hi, s_perp + 0x1p-55, 0.0, "CUDA DD hilo GEMM update with destination low part");
  require_near(lo, 0.0, 0.0, "CUDA DD hilo GEMM exact low part after cancellation");
}

void test_cuda_dense_metric_inverse() {
  using generativeqc::f12::apply_dense_metric_inverse_dd_cuda;
  using generativeqc::f12::dd_gemm_cuda;

  // The first row of W * rhs is 1 + 2^-54. Carrying an unrounded low component
  // into W^T would survive the exact cancellation with the initial destination.
  constexpr double w_small[] = {1.0, 0x1p-27, 1.0, 0.0};
  constexpr double x_small[] = {1.0, 0x1p-27};
  double y_small[] = {-2.0, -0x1p-27};
  apply_dense_metric_inverse_dd_cuda(0, 2, 1, w_small, x_small, y_small, 1.0, 1.0);
  require_near(y_small[0], 0.0, 0.0, "dense DD metric first product FP64 rounding");
  require_near(y_small[1], 0.0, 0.0, "dense DD metric transpose and update");

  constexpr std::size_t n = 37, cols = 67, column_bytes = 2 * n * sizeof(double);
  std::vector<double> w(n * n), rhs(n * cols);
  for (std::size_t i = 0; i < w.size(); ++i) w[i] = std::cos(0.29 * i);
  for (std::size_t i = 0; i < rhs.size(); ++i) rhs[i] = std::sin(0.17 * (i + 1));
  for (const bool in_place : {false, true}) {
    for (const double beta : {0.0, -0.375}) {
      constexpr double alpha = -1.125;
      std::vector<double> initial = rhs;
      if (!in_place) {
        for (double& x : initial) {
          x = beta == 0.0 ? std::numeric_limits<double>::quiet_NaN() : x + 2;
        }
      }
      auto expected = initial;
      std::vector<double> mid(rhs.size());
      dd_gemm_cuda(0, false, false, n, cols, n, 1.0, w.data(), n, rhs.data(), cols, 0.0, mid.data(),
                   cols);
      dd_gemm_cuda(0, true, false, n, cols, n, alpha, w.data(), n, mid.data(), cols, beta,
                   expected.data(), cols);
      require(
          std::all_of(expected.begin(), expected.end(), [](double x) { return std::isfinite(x); }),
          "dense DD metric reference contains non-finite values");
      // Full width, a partial final slab and the minimum two-panel allocation.
      for (const auto bytes : {std::size_t{0}, 32 * column_bytes, column_bytes}) {
        auto actual = initial;
        const double* input = in_place ? actual.data() : rhs.data();
        apply_dense_metric_inverse_dd_cuda(0, n, cols, w.data(), input, actual.data(), alpha, beta,
                                           bytes);
        require(std::memcmp(expected.data(), actual.data(), rhs.size() * sizeof(double)) == 0,
                "dense DD metric must match both standalone GEMMs bitwise");
      }
    }
  }
  std::cout << "[PASS] Dense DD metric rounding, in-place updates and bitwise slab parity\n";
}

void test_cuda_dense_metric_inverse_bounds() {
  using generativeqc::f12::apply_dense_metric_inverse_dd_cuda;
  // Invalid capacities and byte-size overflow must be caught before touching the destination.
  constexpr std::size_t n = 2, column_bytes = 2 * n * sizeof(double);
  constexpr double w[] = {1.0, 0.0, 0.0, 1.0}, rhs[] = {0.0, 1.0};
  double sentinel[] = {12.0, 24.0};
  apply_dense_metric_inverse_dd_cuda(0, n, 0, nullptr, nullptr, sentinel, 1.0, 0.0);
  apply_dense_metric_inverse_dd_cuda(0, 0, n, nullptr, nullptr, sentinel, 1.0, 0.0);
  bool rejected = false;
  try {
    apply_dense_metric_inverse_dd_cuda(0, n, 1, w, rhs, sentinel, 1.0, 0.0, column_bytes - 1);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  require(rejected && sentinel[0] == 12.0 && sentinel[1] == 24.0,
          "dense DD metric undersized panel");
  rejected = false;
  try {
    apply_dense_metric_inverse_dd_cuda(0, n, std::numeric_limits<std::size_t>::max(), w, rhs,
                                       sentinel, 1.0, 0.0);
  } catch (const std::overflow_error&) {
    rejected = true;
  }
  require(rejected && sentinel[0] == 12.0 && sentinel[1] == 24.0,
          "dense DD metric dimension overflow");
}

void test_cuda_occ_ri_three_center_transpose() {
  using generativeqc::f12::pullback_occ_ri_three_center_cuda;
  using generativeqc::f12::transform_occ_ri_three_center_cuda;

  constexpr std::size_t n_ao = 3, n_occ = 2, n_ri = 3, n_aux = 3, n_occ_ao = 2;
  // AO entries are stored with the auxiliary index varying fastest.
  const std::vector<double> asymmetric = {1, 5, 0,  2, 6,  -3, 1,  -4, 3,  3,  -2, 4, 4, 7,
                                          2, 6, -1, 4, -2, 3,  -5, -4, -2, -6, 5,  1, 8};
  auto symmetric = asymmetric;
  auto triangular = asymmetric;
  for (std::size_t mu = 0; mu < n_ao; ++mu) {
    for (std::size_t nu = 0; nu < mu; ++nu) {
      const auto lower = (mu * n_ao + nu) * n_aux;
      const auto upper = (nu * n_ao + mu) * n_aux;
      std::copy_n(symmetric.data() + upper, n_aux, symmetric.data() + lower);
      std::fill_n(triangular.data() + lower, n_aux, 0.0);
    }
  }
  constexpr double c_occ[] = {2, -1, -1, 2, 0, 0};
  constexpr double c_ri[] = {2, -1, 1, -1, 2, -2, 0, 0, 3};
  constexpr double bar_t[] = {3, -2, 5, 4, -1, 6, 2, 1, -4, -3, 1, 2, -5, 2, -3, 1, 4, -2};

  auto check = [&](const std::vector<double>& ao, const std::string& label) {
    std::vector<std::vector<double>> expected_t(n_occ, std::vector<double>(n_aux * n_ri));
    std::vector<double> expected_ao(n_ao * n_ao * n_aux);
    std::vector<double> expected_c(n_ao * n_ri);
    std::vector<double> inactive_bar_occ(n_ao * n_ri);
    for (std::size_t mu = 0; mu < n_ao; ++mu) {
      for (std::size_t nu = 0; nu < n_ao; ++nu) {
        for (std::size_t a = 0; a < n_aux; ++a) {
          const std::size_t mnq = (mu * n_ao + nu) * n_aux + a;
          for (std::size_t i = 0; i < n_occ; ++i) {
            const double left_c = c_occ[mu * n_occ + i];
            for (std::size_t p = 0; p < n_ri; ++p) {
              const double seed = bar_t[(a * n_occ + i) * n_ri + p];
              const double right_c = c_ri[nu * n_ri + p];
              const double bar_left = ao[mnq] * right_c * seed;
              expected_t[i][a * n_ri + p] += left_c * ao[mnq] * right_c;
              expected_ao[mnq] += left_c * right_c * seed;
              expected_c[mu * n_ri + i] += bar_left;
              expected_c[nu * n_ri + p] += left_c * ao[mnq] * seed;
              if (mu >= n_occ_ao) inactive_bar_occ[mu * n_ri + i] += bar_left;
            }
          }
        }
      }
    }

    for (bool compensated : {false, true}) {
      const auto tag = label + (compensated ? " DD" : " FP64");
      std::vector<std::vector<double>> full_t;
      transform_occ_ri_three_center_cuda(0, ao.data(), n_ao, n_aux, c_occ, c_ri, n_occ, n_ri,
                                         full_t, 0, compensated);
      require(full_t == expected_t, tag + " full occupied RI forward");

      std::vector<std::vector<double>> prefix_t;
      transform_occ_ri_three_center_cuda(0, ao.data(), n_ao, n_aux, c_occ, c_ri, n_occ, n_ri,
                                         prefix_t, 0, compensated, n_occ_ao);
      require(prefix_t == full_t, tag + " rectangular occupied RI forward");

      for (const auto rows : {n_ao, n_occ_ao}) {
        std::vector<double> bar_c(n_ao * n_ri);
        std::vector<double> bar_c_lo(n_ao * n_ri);
        for (std::size_t a = 0; a < n_aux;) {
          // Test both individual and batched auxiliary rows using the full MO seed.
          const auto count = a == 0 ? std::size_t{1} : n_aux - a;
          std::vector<double> ao_tile(rows * n_ao * count);
          std::vector<double> bar_ao_tile(n_ao * n_ao * count, -0.0);
          for (std::size_t mn = 0; mn < rows * n_ao; ++mn) {
            std::copy_n(ao.data() + mn * n_aux + a, count, ao_tile.data() + mn * count);
          }
          pullback_occ_ri_three_center_cuda(0, bar_t, ao_tile.data(), n_ao, a, count, c_occ, c_ri,
                                            n_occ, n_ri, bar_c, bar_ao_tile, 0, compensated,
                                            compensated ? &bar_c_lo : nullptr, rows);
          for (std::size_t mn = 0; mn < n_ao * n_ao; ++mn) {
            for (std::size_t q = 0; q < count; ++q) {
              const double actual = bar_ao_tile[mn * count + q];
              require_near(actual, expected_ao[mn * n_aux + a + q], 0.0, tag + " AO adjoint");
              if (mn >= rows * n_ao) require(std::signbit(actual), tag + " inactive AO row");
            }
          }
          a += count;
        }
        for (std::size_t k = 0; k < bar_c.size(); ++k) {
          const double expected = expected_c[k] - (rows == n_occ_ao ? inactive_bar_occ[k] : 0.0);
          require_near(bar_c[k] + bar_c_lo[k], expected, 0.0, tag + " coefficient adjoint");
        }
      }
    }
  };

  check(symmetric, "symmetric AO slab");
  check(triangular, "triangular AO slab");
  check(asymmetric, "asymmetric AO slab");
}

void test_cuda_occ_ri_three_center_slabs() {
  using generativeqc::f12::pullback_occ_ri_three_center_cuda;
  using generativeqc::f12::transform_occ_ri_three_center_cuda;

  // A pair of 6 MiB AO panels per aux forces a slab split with the 64 MiB staging floor.
  constexpr std::size_t n_ao = 1024, n_occ_ao = 768, n_occ = 1, n_ri = 2, n_aux = 6;
  constexpr std::size_t mu = n_occ_ao - 1, nu = n_ao - 1;
  constexpr std::size_t mnq = (mu * n_ao + nu) * n_aux;
  std::vector<double> ao(n_occ_ao * n_ao * n_aux);
  std::vector<double> c_occ(n_ao), c_ri(n_ao * n_ri), bar_t(n_aux * n_ri);
  c_occ[mu] = c_ri[mu * n_ri] = 2.0;
  c_ri[nu * n_ri + 1] = 3.0;
  double bar_left = 0.0, bar_right_0 = 0.0, bar_right_1 = 0.0;
  for (std::size_t q = 0; q < n_aux; ++q) {
    const double raw = static_cast<double>(q) + 1.0;
    ao[mnq + q] = raw;
    bar_t[q * n_ri] = raw + 1.0;
    bar_t[q * n_ri + 1] = 2.0 - raw;
    bar_left += raw * 3.0 * bar_t[q * n_ri + 1];
    bar_right_0 += 2.0 * raw * bar_t[q * n_ri];
    bar_right_1 += 2.0 * raw * bar_t[q * n_ri + 1];
  }
  for (bool compensated : {false, true}) {
    std::vector<std::vector<double>> t;
    transform_occ_ri_three_center_cuda(0, ao.data(), n_ao, n_aux, c_occ, c_ri, n_occ, n_ri, t, 1,
                                       compensated, n_occ_ao);
    std::vector<double> bar_c(n_ao * n_ri), bar_c_lo(n_ao * n_ri);
    std::vector<double> bar_ao(n_ao * n_ao * n_aux, -0.0);
    pullback_occ_ri_three_center_cuda(0, bar_t.data(), ao.data(), n_ao, 0, n_aux, c_occ, c_ri,
                                      n_occ, n_ri, bar_c, bar_ao, 1, compensated,
                                      compensated ? &bar_c_lo : nullptr, n_occ_ao);
    for (std::size_t q = 0; q < n_aux; ++q) {
      require_near(t[0][q * n_ri], 0.0, 0.0, "rectangular multi-slab forward (occupied)");
      require_near(t[0][q * n_ri + 1], 6.0 * ao[mnq + q], 0.0, "rectangular multi-slab forward");
      require_near(bar_ao[mnq + q], 6.0 * bar_t[q * n_ri + 1], 0.0,
                   "rectangular multi-slab AO adjoint");
    }
    require_near(bar_c[mu * n_ri] + bar_c_lo[mu * n_ri], bar_left, 0.0,
                 "rectangular multi-slab occupied coefficient adjoint");
    require_near(bar_c[nu * n_ri] + bar_c_lo[nu * n_ri], bar_right_0, 0.0,
                 "rectangular multi-slab RI coefficient adjoint (occupied)");
    require_near(bar_c[nu * n_ri + 1] + bar_c_lo[nu * n_ri + 1], bar_right_1, 0.0,
                 "rectangular multi-slab RI coefficient adjoint (virtual)");
    require(std::signbit(bar_ao.back()), "rectangular multi-slab inactive AO row");
  }
}
#endif

generativeqc::core::System make_normalized_system(std::vector<generativeqc::core::Atom> atoms,
                                                  std::vector<generativeqc::core::Shell> shells,
                                                  int charge, unsigned multiplicity,
                                                  generativeqc::core::BasisRepresentation rep,
                                                  unsigned max_l = 4) {
  generativeqc::core::System sys;
  sys.atoms = std::move(atoms);
  sys.shells = std::move(shells);
  sys.charge = charge;
  sys.multiplicity = multiplicity;
  sys.basis_representation = rep;
  std::string detail;
  require(generativeqc::molecule::validate_and_normalize(sys, detail, max_l) ==
              GENERATIVEQC_STATUS_SUCCESS,
          "validate_and_normalize failed: " + detail);
  return sys;
}

bool test_item1_br_i_ecp_spherical_g_and_uhf_admission() {
  using namespace generativeqc::scf;
  using namespace generativeqc::scf::cuda_execution;

  // Positive controls: Br (ECP10MDF) and I (ECP28MDF) spherical g in ("uhf", 1) and ("uhf", 2).
  for (const auto [z_heavy, ncore] : std::vector<std::pair<int, int>>{{35, 10}, {53, 28}}) {
    for (unsigned mult : {1U, 2U}) {
      generativeqc::core::System sys;
      sys.atoms = {{z_heavy, {0.0, 0.0, 0.0}, 0}, {1, {0.0, 0.0, 2.7}, 0}};
      sys.shells = {{0, 0, {{1.2, 1.0}}}, {0, 4, {{1.4, 1.0}}}, {1, 0, {{0.8, 1.0}}}};
      sys.charge = (mult == 2U) ? 1 : 0;
      sys.multiplicity = mult;
      sys.basis_representation = generativeqc::core::kSphericalBasis;
      require(generativeqc::integrals::attach_small_core_mdf_ecp(sys) == 1,
              "attach small-core MDF ECP");
      require(sys.atoms[0].ecp_core == ncore, "expected small-core electron count");
      require_cuda_df_spin_domain(sys, FockSpin::Unrestricted);
      require_cuda_df_spin_domain(sys, FockSpin::Restricted);

      // Cartesian g must remain rejected fail-closed.
      auto cart = sys;
      cart.basis_representation = generativeqc::core::kCartesianBasis;
      bool threw_cart = false;
      try {
        require_cuda_df_spin_domain(cart, FockSpin::Unrestricted);
      } catch (const std::invalid_argument&) {
        threw_cart = true;
      }
      require(threw_cart, "Cartesian g on Br/I ECP must remain fail-closed");

      // Higher multiplicity (triplet) on Br/I ECP g must remain rejected fail-closed.
      auto triplet = sys;
      triplet.multiplicity = 3;
      bool threw_trip = false;
      try {
        require_cuda_df_spin_domain(triplet, FockSpin::Unrestricted);
      } catch (const std::invalid_argument&) {
        threw_trip = true;
      }
      require(threw_trip, "triplet Br/I ECP g must remain fail-closed");
    }
  }

  // Non-canonical synthetic Br/I ECP potential (matching core count but arbitrary parameters)
  // must remain fail-closed for spherical g shells.
  for (const auto [z, core] : std::vector<std::pair<int, int>>{{35, 10}, {53, 28}}) {
    generativeqc::core::System synth;
    synth.atoms = {{z, {0.0, 0.0, 0.0}, core}};
    synth.shells = {{0, 4, {{1.1, 1.0}}}};
    synth.ecp_terms = {{0U, -1, 2, 1.0, -2.0}};
    synth.multiplicity = 1;
    synth.basis_representation = generativeqc::core::kSphericalBasis;
    bool threw_spin = false;
    try {
      require_cuda_df_spin_domain(synth, FockSpin::Unrestricted);
    } catch (const std::invalid_argument&) {
      threw_spin = true;
    }
    require(threw_spin, "synthetic non-canonical Br/I ECP spherical g must remain fail-closed");
    bool threw_ecp = false;
    try {
      (void)generativeqc::integrals::ecp_integrals(synth, 16, 8, false);
    } catch (const std::invalid_argument&) {
      threw_ecp = true;
    }
    require(threw_ecp, "synthetic non-canonical Br/I ECP g must fail native ECP quadrature");
  }

  // Unsupported ECPs (Na Z=11 ecp_core=10, large-core I Z=53 ecp_core=46) remain rejected for g.
  for (const auto [z, core] : std::vector<std::pair<int, int>>{{11, 10}, {53, 46}}) {
    generativeqc::core::System sys;
    sys.atoms = {{z, {0.0, 0.0, 0.0}, core}};
    sys.shells = {{0, 4, {{1.1, 1.0}}}};
    sys.ecp_terms = {{0U, -1, 2, 1.0, -2.0}};
    sys.multiplicity = 1;
    sys.basis_representation = generativeqc::core::kSphericalBasis;
    bool threw = false;
    try {
      require_cuda_df_spin_domain(sys, FockSpin::Unrestricted);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    require(threw, "non-small-core Br/I ECP spherical g must remain fail-closed");
  }

  // Real spherical-g ECP matrix and analytic nuclear derivative FD check on HBr (ECP10MDF).
  auto make_hbr_g = [](double r_z, int charge, unsigned mult) {
    const std::vector<generativeqc::core::Atom> atoms{{35, {0.0, 0.0, 0.0}, 0},
                                                      {1, {0.0, 0.0, r_z}, 0}};
    const std::vector<generativeqc::core::Shell> obs_shells{
        {0, 0, {{18.5, 0.35}, {6.2, 0.65}}},
        {0, 0, {{2.1, 1.0}}},
        {0, 0, {{0.55, 1.0}}},
        {0, 0, {{0.16, 1.0}}},
        {0, 1, {{12.4, 0.4}, {4.1, 0.6}}},
        {0, 1, {{1.35, 1.0}}},
        {0, 1, {{0.35, 1.0}}},
        {0, 2, {{6.8, 0.45}, {2.1, 0.55}}},
        {0, 2, {{0.62, 1.0}}},
        {0, 4, {{1.45, 1.0}}},  // Spherical g orbital shell on Br!
        {1, 0, {{13.01, 0.019685}, {1.962, 0.137977}, {0.4446, 0.478148}}},
        {1, 0, {{0.1220, 1.0}}},
        {1, 1, {{0.727, 1.0}}},
    };
    const std::vector<generativeqc::core::Shell> aux_shells{
        {0, 0, {{36.0, 1.0}}}, {0, 0, {{11.0, 1.0}}}, {0, 0, {{3.4, 1.0}}},  {0, 0, {{1.0, 1.0}}},
        {0, 0, {{0.28, 1.0}}}, {0, 1, {{16.0, 1.0}}}, {0, 1, {{4.8, 1.0}}},  {0, 1, {{1.4, 1.0}}},
        {0, 1, {{0.38, 1.0}}}, {0, 2, {{10.0, 1.0}}}, {0, 2, {{3.0, 1.0}}},  {0, 2, {{0.85, 1.0}}},
        {0, 3, {{4.2, 1.0}}},  {0, 3, {{1.2, 1.0}}},  {0, 4, {{2.2, 1.0}}},  {0, 5, {{1.8, 1.0}}},
        {1, 0, {{14.0, 1.0}}}, {1, 0, {{3.5, 1.0}}},  {1, 0, {{0.85, 1.0}}}, {1, 0, {{0.22, 1.0}}},
        {1, 1, {{2.4, 1.0}}},  {1, 1, {{0.65, 1.0}}}, {1, 2, {{1.5, 1.0}}},
    };
    auto obs = make_normalized_system(atoms, obs_shells, charge, mult,
                                      generativeqc::core::kSphericalBasis, 4);
    auto aux = make_normalized_system(atoms, aux_shells, charge, mult,
                                      generativeqc::core::kSphericalBasis, 5);
    require(generativeqc::integrals::attach_small_core_mdf_ecp(obs) == 1, "attach Br ECP10MDF");
    return std::pair{obs, aux};
  };

  constexpr double kR0 = 2.673;
  constexpr double kStep = 1.0e-5;
  const auto [hbr0, hbr_aux0] = make_hbr_g(kR0, 0, 1);
  const auto ecp0 = generativeqc::integrals::checked_ecp_integrals(hbr0, true);
  const auto [hbrp, _p] = make_hbr_g(kR0 + kStep, 0, 1);
  const auto [hbrm, _m] = make_hbr_g(kR0 - kStep, 0, 1);
  const auto ecpp = generativeqc::integrals::checked_ecp_integrals(hbrp, false);
  const auto ecpm = generativeqc::integrals::checked_ecp_integrals(hbrm, false);
  const std::size_t n2 = ecp0.nbf * ecp0.nbf;
  double max_ecp_fd_err = 0.0;
  for (std::size_t k = 0; k < n2; ++k) {
    const double fd =
        ((ecpp.local[k] + ecpp.nonlocal[k]) - (ecpm.local[k] + ecpm.nonlocal[k])) / (2.0 * kStep);
    const double an = ecp0.local_derivative[5 * n2 + k] + ecp0.nonlocal_derivative[5 * n2 + k];
    require(std::isfinite(fd) && std::isfinite(an), "spherical-g ECP derivative must be finite");
    max_ecp_fd_err = std::max(max_ecp_fd_err, std::abs(an - fd));
  }
  require(max_ecp_fd_err < 1.0e-7,
          "HBr spherical-g ECP derivative FD error too large: " + std::to_string(max_ecp_fd_err));
  std::cout << "[PASS] #3529 item 1: HBr ECP10MDF spherical-g integral d/dR FD max_err="
            << max_ecp_fd_err << "\n";

#if GENERATIVEQC_HAS_CUDA
  int device_count = 0;
  if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0) {
    generativeqc::scf::ScfOptions opts{};
    opts.energy_tolerance = 1.0e-12;
    opts.density_tolerance = 1.0e-10;
    opts.max_iterations = 128;
    opts.compute_forces = true;
    for (const auto [label, charge, mult] : std::vector<std::tuple<std::string, int, unsigned>>{
             {"HBr(uhf,1)", 0, 1U}, {"HBr+(uhf,2)", 1, 2U}}) {
      const auto [obs0, aux0] = make_hbr_g(kR0, charge, mult);
      const auto cpu = generativeqc::scf::run_uhf_density_fitting(obs0, aux0, opts);
      const auto gpu = generativeqc::scf::run_uhf_density_fitting_cuda(obs0, aux0, opts, 0);
      require(cpu.converged && gpu.converged, label + " DF-UHF must converge on CPU and CUDA");
      require_near(gpu.energy, cpu.energy, 1.0e-10, label + " CUDA vs CPU energy");
      require(
          cpu.forces.size() == 3 * obs0.atoms.size() && gpu.forces.size() == 3 * obs0.atoms.size(),
          label + " DF-UHF force vector length must equal 3 * natoms");
      for (std::size_t c = 0; c < 3 * obs0.atoms.size(); ++c) {
        require_near(gpu.forces[c], cpu.forces[c], 1.0e-8, label + " CUDA vs CPU force");
      }
      std::cout << "[PASS] #3529 item 1 CUDA: " << label << " spherical-g/h E=" << gpu.energy
                << " Ha, |E_gpu-E_cpu|=" << std::abs(gpu.energy - cpu.energy) << "\n";
    }
    return false;
  }
  return true;
#else
  return false;
#endif
}

void test_item2_huckel_zero_primitive_pruning() {
  // Build HCl with segmented shells vs shells padded with 15 exact-zero general-contraction
  // dummy primitives per s/p shell (mimicking unsegmented cc-pVnZ-PP-F12 blocks).
  const std::vector<generativeqc::core::Atom> atoms{{17, {0.0, 0.0, 0.0}, 0},
                                                    {1, {0.0, 0.0, 2.41}, 0}};
  const std::vector<generativeqc::core::Shell> seg_shells{
      {0, 0, {{180.0, 0.25}, {36.0, 0.75}}},
      {0, 0, {{8.0, 1.0}}},
      {0, 0, {{1.8, 1.0}}},
      {0, 0, {{0.42, 1.0}}},
      {0, 1, {{26.0, 0.35}, {6.0, 0.65}}},
      {0, 1, {{1.4, 1.0}}},
      {0, 1, {{0.34, 1.0}}},
      {1, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}},
      {1, 0, {{0.1220, 1.0}}},
  };
  std::vector<generativeqc::core::Shell> pad_shells;
  pad_shells.reserve(seg_shells.size());
  for (const auto& shell : seg_shells) {
    auto s = shell;
    for (int k = 0; k < 15; ++k) {
      s.primitives.push_back({0.11 * std::pow(1.65, k), 0.0});
    }
    pad_shells.push_back(std::move(s));
  }

  const auto sys_seg =
      make_normalized_system(atoms, seg_shells, 0, 1, generativeqc::core::kSphericalBasis);
  const auto sys_pad =
      make_normalized_system(atoms, pad_shells, 0, 1, generativeqc::core::kSphericalBasis);
  const auto one_seg = generativeqc::integrals::build_integrals(sys_seg, false, false);
  const auto one_pad = generativeqc::integrals::build_integrals(sys_pad, false, false);

  generativeqc::scf::initial_guess::PreliminaryOptions policy{};
  generativeqc::scf::initial_guess::PreliminaryDiagnostic diag_seg{}, diag_pad{};
  const auto t0 = std::chrono::steady_clock::now();
  const auto h_seg =
      generativeqc::scf::initial_guess::huckel_density(sys_seg, one_seg, policy, diag_seg);
  const auto t1 = std::chrono::steady_clock::now();
  const auto h_pad =
      generativeqc::scf::initial_guess::huckel_density(sys_pad, one_pad, policy, diag_pad);
  const auto t2 = std::chrono::steady_clock::now();

  require(h_seg.density.size() == h_pad.density.size(), "Huckel density size mismatch");
  double max_diff = 0.0;
  for (std::size_t i = 0; i < h_seg.density.size(); ++i) {
    require(std::isfinite(h_seg.density[i]) && std::isfinite(h_pad.density[i]),
            "Huckel density contains non-finite value");
    const double err = std::abs(h_seg.density[i] - h_pad.density[i]);
    require(std::isfinite(err), "Huckel density diff is non-finite");
    max_diff = std::max(max_diff, err);
  }
  require(max_diff <= 1.0e-13, "Zero-padded Huckel density mismatch: " + std::to_string(max_diff));
  const double ms_seg = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double ms_pad = std::chrono::duration<double, std::milli>(t2 - t1).count();

  // Deterministic pruning verification: a Cl2 system where atom 0 uses segmented shells
  // and atom 1 uses 15-zero-padded shells must prune to identical atomic problems and
  // perform exactly 1 unique atomic RHF solve (rather than 2).
  const std::vector<generativeqc::core::Atom> cl2_atoms{{17, {0.0, 0.0, 0.0}, 0},
                                                        {17, {0.0, 0.0, 3.8}, 0}};
  std::vector<generativeqc::core::Shell> cl2_shells;
  for (const auto& shell : seg_shells) {
    if (shell.atom_index != 0) continue;
    cl2_shells.push_back(shell);
    auto padded = shell;
    padded.atom_index = 1;
    for (int k = 0; k < 15; ++k) {
      padded.primitives.push_back({0.11 * std::pow(1.65, k), 0.0});
    }
    cl2_shells.push_back(std::move(padded));
  }
  const auto sys_cl2_mix =
      make_normalized_system(cl2_atoms, cl2_shells, 0, 1, generativeqc::core::kSphericalBasis);
  const auto one_cl2_mix = generativeqc::integrals::build_integrals(sys_cl2_mix, false, false);
  generativeqc::scf::initial_guess::PreliminaryDiagnostic diag_mix{};
  const auto h_mix =
      generativeqc::scf::initial_guess::huckel_density(sys_cl2_mix, one_cl2_mix, policy, diag_mix);
  require(h_mix.atomic_solves == 1,
          "Zero-padded Cl atom must prune identically to segmented Cl atom (expected 1 atomic "
          "solve, got " +
              std::to_string(h_mix.atomic_solves) + ")");

  // Preserve NaN coefficients so downstream validation still rejects malformed shells.
  auto bad_nan = sys_seg;
  bad_nan.shells[0].primitives.push_back({1.0, std::numeric_limits<double>::quiet_NaN()});
  bool nan_rejected = false;
  try {
    generativeqc::scf::initial_guess::PreliminaryDiagnostic d{};
    (void)generativeqc::scf::initial_guess::huckel_density(bad_nan, one_seg, policy, d);
  } catch (const std::exception&) {
    nan_rejected = true;
  }
  require(nan_rejected, "NaN primitive coefficient must not be pruned away");

  std::cout << "[PASS] #3529 item 2: Huckel zero-primitive pruning parity=" << max_diff
            << " (seg=" << ms_seg << " ms, 15-zero-padded=" << ms_pad << " ms)\n";
}

void test_item3_inverse_cholesky_ri_whitening_and_al_oracles() {
  // 1. Synthetic ill-conditioned SPD metric (lambda_min / lambda_max = 3e-11 -> cond = 3.33e10):
  //    must trigger inverse-Cholesky retry with residual <= 2e-7, and truly rank-deficient
  //    metrics (lambda_min / lambda_max = 1e-14) must fail closed.
  const double q[9] = {
      1.0 / std::sqrt(3.0),  1.0 / std::sqrt(2.0), 1.0 / std::sqrt(6.0), 1.0 / std::sqrt(3.0),
      -1.0 / std::sqrt(2.0), 1.0 / std::sqrt(6.0), 1.0 / std::sqrt(3.0), 0.0,
      -2.0 / std::sqrt(6.0),
  };
  auto build_sym = [&](double d0, double d1, double d2) {
    const double d[3] = {d0, d1, d2};
    std::vector<double> m(9, 0.0);
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 3; ++k) {
          m[i * 3 + j] += q[i * 3 + k] * d[k] * q[j * 3 + k];
        }
      }
    }
    return m;
  };
  const auto m_ill = build_sym(6.0e-11, 1.0e-4, 1.0);
  const auto factor = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
      m_ill, 3, 1.0e-10, 1.0e-12, 2.0e-7);
  require(factor.used_inverse_cholesky, "cond=3.33e10 metric must trigger inverse-Cholesky retry");
  require(factor.effective_rank == 3, "inverse-Cholesky retry must preserve full rank");
  require(factor.whitening_residual <= 2.0e-7, "inverse-Cholesky residual must satisfy 2e-7 guard");

  // With J11 = J12 = 3 the second Cholesky pivot is exactly 2^-14.
  // A rounded sqrt(3) reused in L21 can spoil the cancellation in J22-L21^2.
  const auto exact_pivot = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
      {3.0, 3.0, 3.0, 3.0 + 0x1p-28}, 2, 1.0e-10, 1.0e-12, 2.0e-7);
  require(exact_pivot.used_inverse_cholesky, "near-parallel metric must use triangular whitening");
  require_near(exact_pivot.inverse_square_root[2], -16384.0, 2.0e-11, "inverse L21");
  require_near(exact_pivot.inverse_square_root[3], 16384.0, 2.0e-11, "inverse L22");

  // Moderately ill-conditioned metric (cond=1e9, e.g. Br/I def2-universal-JKFIT with
  // lambda_min/lambda_max = 1e-9 > 1e-10) must also upgrade to DoubleDouble inverse-Cholesky
  // so FP64 dsyevd eigenvector jitter does not corrupt FD force smoothness (#3602).
  const auto m_mod_ill = build_sym(1.0e-9, 1.0e-4, 1.0);
  const auto factor_mod = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
      m_mod_ill, 3, 1.0e-10, 1.0e-12, 2.0e-7);
  require(factor_mod.used_inverse_cholesky,
          "cond=1e9 metric must upgrade to DoubleDouble inverse-Cholesky whitening");
  require(factor_mod.effective_rank == 3, "cond=1e9 upgrade must preserve full rank");
  require(factor_mod.whitening_residual <= 2.0e-7,
          "cond=1e9 inverse-Cholesky residual must satisfy 2e-7 guard");

  // Verify density_fitting_full_rank_inverse_response against FD of tr(C * J^{-1}).
  const std::vector<double> c_mat{0.7, -0.2, 0.3, -0.2, 1.1, 0.15, 0.3, 0.15, 0.9};
  const auto bar_j =
      generativeqc::integrals::density_fitting_full_rank_inverse_response(factor, c_mat);
  const auto eval_tr_c_jinv = [&](const std::vector<double>& m) {
    const auto f = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
        m, 3, 1.0e-10, 1.0e-12, 2.0e-7);
    double tr = 0.0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        double jinv_ij = 0.0;
        for (int k = 0; k < 3; ++k) {
          jinv_ij += f.inverse_square_root[k * 3 + i] * f.inverse_square_root[k * 3 + j];
        }
        tr += c_mat[i * 3 + j] * jinv_ij;
      }
    }
    return tr;
  };
  const auto m_well = build_sym(0.15, 0.7, 2.5);
  const auto f_well = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
      m_well, 3, 1.0e-10, 1.0e-12, 2.0e-7);
  require(!f_well.used_inverse_cholesky, "well-conditioned metric must keep symmetric J^{-1/2}");
  const auto bar_j_well =
      generativeqc::integrals::density_fitting_full_rank_inverse_response(f_well, c_mat);
  double max_j_fd = 0.0;
  for (int i = 0; i < 3; ++i) {
    for (int j = i; j < 3; ++j) {
      constexpr double h = 1.0e-4;
      auto eval_s = [&](double d) {
        auto m = m_well;
        m[i * 3 + j] += d;
        if (i != j) m[j * 3 + i] += d;
        return eval_tr_c_jinv(m);
      };
      const double d1 = (eval_s(h) - eval_s(-h)) / (2.0 * h);
      const double d2 = (eval_s(2.0 * h) - eval_s(-2.0 * h)) / (4.0 * h);
      const double fd = (4.0 * d1 - d2) / 3.0;
      const double an = (i == j) ? bar_j_well[i * 3 + i] : 2.0 * bar_j_well[i * 3 + j];
      require(std::isfinite(fd) && std::isfinite(an), "full-rank J^{-1} response must be finite");
      const double err = std::abs(an - fd);
      require(std::isfinite(err), "full-rank J^{-1} response FD diff is non-finite");
      max_j_fd = std::max(max_j_fd, err);
    }
  }
  std::cout << "[INFO] full-rank J^{-1} response FD max_err=" << max_j_fd << "\n";
  require(max_j_fd < 1.0e-9, "full-rank J^{-1} response FD error: " + std::to_string(max_j_fd));
  require(std::isfinite(bar_j[0]), "ill-conditioned J^{-1} response must be finite");

  // Verify shared density_fitting_ri_whitener_response against 4-point Richardson FD for both
  // symmetric J^{-1/2} (retained eigenpairs) and non-symmetric inverse Cholesky W = L^{-1}.
  const std::vector<double> bar_w_nonsym{0.4, -0.35, 0.25, 0.6, 0.85, -0.15, -0.2, 0.5, 0.95};
  for (const bool force_chol : {false, true}) {
    const double rel_thresh = force_chol ? 0.1 : 1.0e-10;
    const auto f_w = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
        m_well, 3, rel_thresh, 1.0e-12, 2.0e-7, /*retain_eigenpairs=*/!force_chol);
    require(f_w.used_inverse_cholesky == force_chol,
            "unexpected whitener branch in density_fitting_ri_whitener_response FD check");
    const auto bar_j_w =
        generativeqc::integrals::density_fitting_ri_whitener_response(f_w, bar_w_nonsym);
    auto eval_tr_w = [&](const std::vector<double>& m) {
      const auto f = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
          m, 3, rel_thresh, 1.0e-12, 2.0e-7, false);
      double tr = 0.0;
      for (int k = 0; k < 9; ++k) tr += bar_w_nonsym[k] * f.inverse_square_root[k];
      return tr;
    };
    double max_w_fd = 0.0;
    for (int i = 0; i < 3; ++i) {
      for (int j = i; j < 3; ++j) {
        constexpr double h = 1.0e-4;
        auto eval_s = [&](double d) {
          auto m = m_well;
          m[i * 3 + j] += d;
          if (i != j) m[j * 3 + i] += d;
          return eval_tr_w(m);
        };
        const double d1 = (eval_s(h) - eval_s(-h)) / (2.0 * h);
        const double d2 = (eval_s(2.0 * h) - eval_s(-2.0 * h)) / (4.0 * h);
        const double fd = (4.0 * d1 - d2) / 3.0;
        const double an = (i == j) ? bar_j_w[i * 3 + i] : 2.0 * bar_j_w[i * 3 + j];
        require(std::isfinite(fd) && std::isfinite(an), "whitener response FD must be finite");
        max_w_fd = std::max(max_w_fd, std::abs(an - fd));
      }
    }
    require(max_w_fd < 1.0e-9, std::string("density_fitting_ri_whitener_response FD error (") +
                                   (force_chol ? "cholesky" : "symmetric") +
                                   "): " + std::to_string(max_w_fd));
  }

  // Unified fail-closed floor: min_ev <= retry_relative_threshold * max_ev is rejected even
  // when relative_threshold is 0.0, while an explicit lower retry floor admits the mode.
  const std::vector<double> m_zero_thresh{1.0, 0.0, 0.0, std::ldexp(1.0, -46)};
  bool floor_rejected = false;
  try {
    (void)generativeqc::integrals::factor_density_fitting_metric_ri_whitener(m_zero_thresh, 2, 0.0,
                                                                             1.0e-12, 2.0e-7);
  } catch (const std::runtime_error&) {
    floor_rejected = true;
  }
  require(floor_rejected, "mode below 1e-12 * lambda_max must fail closed even at threshold 0");
  const auto f_explicit_floor = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
      m_zero_thresh, 2, 0.0, 1.0e-15, 2.0e-7);
  require(f_explicit_floor.effective_rank == 2 && f_explicit_floor.whitening_residual <= 2.0e-7,
          "explicit 1e-15 retry floor must admit strictly positive mode above 1e-15");

  // Strict sub-ulp whitening residual guard: J = [9] has W = fl(1/3) with exact residual ~1.11e-16
  // and must be rejected at tolerance 1e-17, while J = [1] has exact residual 0 and passes.
  bool nine_rejected = false;
  try {
    (void)generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
        std::vector<double>{9.0}, 1, 1.0e-10, 1.0e-12, 1.0e-17);
  } catch (const std::runtime_error&) {
    nine_rejected = true;
  }
  require(nine_rejected, "J=[9] must fail strict residual_tolerance=1e-17");
  const auto f_unit = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
      std::vector<double>{1.0}, 1, 1.0e-10, 1.0e-12, 1.0e-17);
  require(f_unit.whitening_residual == 0.0, "J=[1] must satisfy residual_tolerance=1e-17");

  // Overflow-safe symmetrization and range-safe intermediate products in full-rank inverse
  // response.
  const auto f_scalar = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
      std::vector<double>{4.0}, 1, 1.0e-10, 1.0e-12, 2.0e-7);
  const auto bar_extreme = generativeqc::integrals::density_fitting_full_rank_inverse_response(
      f_scalar, std::vector<double>{std::numeric_limits<double>::max()});
  require(bar_extreme.size() == 1 && std::isfinite(bar_extreme[0]),
          "extreme finite cotangent pullback must not overflow during symmetrization");
  const double half_max = 0.5 * std::numeric_limits<double>::max();
  const auto f_two_mode = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
      std::vector<double>{std::ldexp(1.0, -10), 0.0, 0.0, std::ldexp(1.0, 10)}, 2, 1.0e-10, 1.0e-12,
      2.0e-7);
  const auto bar_two_mode = generativeqc::integrals::density_fitting_full_rank_inverse_response(
      f_two_mode, std::vector<double>{0.0, half_max, half_max, 0.0});
  require(bar_two_mode.size() == 4 && bar_two_mode[0] == 0.0 && bar_two_mode[3] == 0.0 &&
              std::isfinite(bar_two_mode[1]) && std::isfinite(bar_two_mode[2]) &&
              std::abs(bar_two_mode[1] + half_max) <= 1.0e-14 * half_max &&
              std::abs(bar_two_mode[2] + half_max) <= 1.0e-14 * half_max,
          "two-mode extreme inverse response must avoid intermediate GEMM overflow");

  // Truly rank-deficient metric must fail closed.
  const auto m_rank_def = build_sym(1.0e-14, 1.0e-4, 1.0);
  bool rank_def_rejected = false;
  try {
    (void)generativeqc::integrals::factor_density_fitting_metric_ri_whitener(m_rank_def, 3, 1.0e-10,
                                                                             1.0e-12, 2.0e-7);
  } catch (const std::runtime_error&) {
    rank_def_rejected = true;
  }
  require(rank_def_rejected, "truly rank-deficient metric must fail closed");

  // 2. Real ill-conditioned Al molecules (cond(J) ~ 1.6e10..4.5e10, lambda_min/lambda_max
  // ~ 2.2e-11..6.3e-11)
  //    verified against independent PySCF 2.14.0 DF-RHF/DF-MP2 oracles and 4-point Richardson FD
  //    forces!
  auto add_obs_shells = [](std::vector<generativeqc::core::Shell>& out, uint32_t a, int z) {
    if (z == 13) {
      out.push_back({a, 0, {{120.0, 0.25}, {24.0, 0.75}}});
      out.push_back({a, 0, {{5.5, 1.0}}});
      out.push_back({a, 0, {{1.3, 1.0}}});
      out.push_back({a, 0, {{0.30, 1.0}}});
      out.push_back({a, 1, {{18.0, 0.35}, {4.2, 0.65}}});
      out.push_back({a, 1, {{0.95, 1.0}}});
      out.push_back({a, 1, {{0.25, 1.0}}});
    } else if (z == 1) {
      out.push_back(
          {a, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}});
      out.push_back({a, 0, {{0.1220, 1.0}}});
    } else if (z == 9) {
      out.push_back(
          {a, 0, {{166.67913, 0.15432897}, {30.360812, 0.53532814}, {8.2168207, 0.44463454}}});
      out.push_back(
          {a, 0, {{6.4648032, -0.09996723}, {1.5022812, 0.39951283}, {0.4885885, 0.70011547}}});
      out.push_back(
          {a, 1, {{6.4648032, 0.15591627}, {1.5022812, 0.60768372}, {0.4885885, 0.39195739}}});
    } else if (z == 17) {
      out.push_back({a, 0, {{180.0, 0.25}, {36.0, 0.75}}});
      out.push_back({a, 0, {{8.0, 1.0}}});
      out.push_back({a, 0, {{1.8, 1.0}}});
      out.push_back({a, 0, {{0.42, 1.0}}});
      out.push_back({a, 1, {{26.0, 0.35}, {6.0, 0.65}}});
      out.push_back({a, 1, {{1.4, 1.0}}});
      out.push_back({a, 1, {{0.34, 1.0}}});
    }
  };
  auto add_aux_shells = [](std::vector<generativeqc::core::Shell>& out, uint32_t a, int z,
                           double diffuse_spread) {
    if (z == 13) {
      // Diffuse 3-shell s progression reproduces Al aug-cc-pwCVTZ-RIFIT conditioning
      // (cond(J) ~ 1e10..2e10 where symmetric J^{-1/2} fails cutoff or 2e-7 residual guard).
      for (double e : {90.0, 18.0, 3.6, 0.400 - diffuse_spread, 0.400, 0.400 + diffuse_spread}) {
        out.push_back({a, 0, {{e, 1.0}}});
      }
      for (double e : {12.0, 2.2, 0.45}) out.push_back({a, 1, {{e, 1.0}}});
      for (double e : {3.0, 0.7}) out.push_back({a, 2, {{e, 1.0}}});
    } else if (z == 1) {
      for (double e : {8.0, 1.8, 0.4}) out.push_back({a, 0, {{e, 1.0}}});
      out.push_back({a, 1, {{1.2, 1.0}}});
    } else if (z == 9) {
      for (double e : {100.0, 16.0, 2.8, 0.55}) out.push_back({a, 0, {{e, 1.0}}});
      for (double e : {10.0, 1.8}) out.push_back({a, 1, {{e, 1.0}}});
      out.push_back({a, 2, {{2.2, 1.0}}});
    } else if (z == 17) {
      for (double e : {120.0, 22.0, 4.2, 0.75}) out.push_back({a, 0, {{e, 1.0}}});
      for (double e : {14.0, 2.6, 0.55}) out.push_back({a, 1, {{e, 1.0}}});
      out.push_back({a, 2, {{3.2, 1.0}}});
    }
  };
  struct AlOracle {
    std::string name;
    std::vector<generativeqc::core::Atom> atoms;
    double diffuse_spread;
    std::size_t n_fc;
    std::size_t n_cv;
    double ref_hf;
    double ref_val;
    double ref_cv;
    std::vector<std::size_t> fd_coords;
  };
  const std::vector<AlOracle> cases{
      {"AlH3",
       {{13, {0.0, 0.0, 0.0}, 0},
        {1, {0.0, 0.0, 2.98}, 0},
        {1, {2.5807557, 0.0, -1.49}, 0},
        {1, {-2.5807557, 0.0, -1.49}, 0}},
       0.006,
       5,
       1,
       -230.626641723105735,
       -0.037674745395343,
       -0.174939442009165,
       {2, 5}},
      {"AlF3",
       {{13, {0.0, 0.0, 0.0}, 0},
        {9, {0.0, 0.0, 3.08}, 0},
        {9, {2.6673582, 0.0, -1.54}, 0},
        {9, {-2.6673582, 0.0, -1.54}, 0}},
       0.006,
       5,
       1,
       -523.205768466634936,
       -0.169468551042941,
       -0.203948490086040,
       {2, 5}},
      {"AlCl3",
       {{13, {0.0, 0.0, 0.0}, 0},
        {17, {0.0, 0.0, 3.90}, 0},
        {17, {3.3774991, 0.0, -1.95}, 0},
        {17, {-3.3774991, 0.0, -1.95}, 0}},
       0.006,
       16,
       4,
       -1521.212606049457918,
       -0.201038707716627,
       -0.390450572104377,
       {5}},
      {"Al2F6",
       {{13, {0.0, 0.0, -2.55}, 0},
        {13, {0.0, 0.0, 2.55}, 0},
        {9, {0.0, 2.35, 0.0}, 0},
        {9, {0.0, -2.35, 0.0}, 0},
        {9, {2.70, 0.0, -4.20}, 0},
        {9, {-2.70, 0.0, -4.20}, 0},
        {9, {2.70, 0.0, 4.20}, 0},
        {9, {-2.70, 0.0, 4.20}, 0}},
       0.008,
       8,
       2,
       -1046.528380334843632,
       -0.408691753153363,
       -0.408816848421298,
       {2}},
  };

  for (const auto& c : cases) {
    std::vector<generativeqc::core::Shell> obs_s, aux_s;
    for (std::size_t a = 0; a < c.atoms.size(); ++a) {
      add_obs_shells(obs_s, static_cast<uint32_t>(a), c.atoms[a].atomic_number);
      add_aux_shells(aux_s, static_cast<uint32_t>(a), c.atoms[a].atomic_number, c.diffuse_spread);
    }
    const auto obs =
        make_normalized_system(c.atoms, obs_s, 0, 1, generativeqc::core::kSphericalBasis);
    const auto aux =
        make_normalized_system(c.atoms, aux_s, 0, 1, generativeqc::core::kSphericalBasis);
    // Confirm the auxiliary metric really triggers inverse-Cholesky retry at default 1e-10!
    const auto df_chk =
        generativeqc::integrals::build_density_fitting_integrals(obs, aux, false, 0.0);
    const auto fac_chk = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
        df_chk.metric, df_chk.naux, 1.0e-10, 1.0e-12, 2.0e-7);
    require(fac_chk.used_inverse_cholesky,
            c.name + " auxiliary metric must exercise inverse-Cholesky retry");

    generativeqc::f12::F12CorrectionOptions opts{};
    opts.n_frozen_valence = c.n_fc;
    opts.n_frozen_cv = c.n_cv;
    opts.compute_forces = true;
    const auto res0 = generativeqc::f12::compute_delta_cv_df_mp2_cpu(obs, aux, opts);
    require_near(res0.hf_energy, c.ref_hf, 1.0e-8 + 1.0e-9 * std::abs(c.ref_hf),
                 c.name + " E_HF vs PySCF");
    require_near(res0.mp2_valence_energy, c.ref_val, 1.0e-7, c.name + " E_MP2_val vs PySCF");
    require_near(res0.mp2_cv_energy, c.ref_cv, 1.0e-7, c.name + " E_MP2_cv vs PySCF");
    require_near(res0.delta_cv_energy, c.ref_cv - c.ref_val, 1.0e-7, c.name + " dCV vs PySCF");
    require(res0.delta_cv_forces.size() == 3 * obs.atoms.size(),
            c.name + " ΔCV force vector length must equal 3 * natoms");

    // Two-step Richardson FD forces (h and 2h, h = 5e-4 bohr).
    opts.compute_forces = false;
    constexpr double kH = 5.0e-4;
    double max_fd_err = 0.0;
    for (std::size_t coord : c.fd_coords) {
      auto eval_disp = [&](double d) {
        auto o = obs, x = aux;
        o.atoms[coord / 3].position[coord % 3] += d;
        x.atoms[coord / 3].position[coord % 3] += d;
        return generativeqc::f12::compute_delta_cv_df_mp2_cpu(o, x, opts);
      };
      const auto rp1 = eval_disp(kH);
      const auto rm1 = eval_disp(-kH);
      const auto rp2 = eval_disp(2.0 * kH);
      const auto rm2 = eval_disp(-2.0 * kH);
      const double f1 = -(rp1.delta_cv_energy - rm1.delta_cv_energy) / (2.0 * kH);
      const double f2 = -(rp2.delta_cv_energy - rm2.delta_cv_energy) / (4.0 * kH);
      const double fd = (4.0 * f1 - f2) / 3.0;
      const double an = res0.delta_cv_forces[coord];
      require(std::isfinite(fd) && std::isfinite(an),
              c.name + " ΔCV Richardson FD or analytic force is non-finite");
      const double err = std::abs(an - fd);
      require(std::isfinite(err), c.name + " ΔCV force diff is non-finite");
      max_fd_err = std::max(max_fd_err, err);
    }
    require(max_fd_err <= 1.0e-8,
            c.name + " ΔCV two-step Richardson FD error: " + std::to_string(max_fd_err));
    std::cout << "[PASS] #3529 item 3: " << c.name << " cond(J)=" << fac_chk.condition_number
              << " inv_chol_res=" << fac_chk.whitening_residual
              << " PySCF_err=" << std::abs(res0.delta_cv_energy - (c.ref_cv - c.ref_val))
              << " Richardson_FD_err=" << max_fd_err << "\n";

#if GENERATIVEQC_HAS_CUDA
    if (c.name == "AlH3") {
      int dev_count = 0;
      if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        auto cuda_opts = opts;
        cuda_opts.compute_forces = true;
        const auto cuda_res =
            generativeqc::f12::compute_delta_cv_df_mp2_cuda_device(obs, aux, 0, cuda_opts);
        require_near(cuda_res.hf_energy, res0.hf_energy, 1.0e-10, "AlH3 CUDA vs CPU ΔCV E_HF");
        // AlH3 has cond(J) ~ 1.9e10, so even a 1-ULP (~3.5e-15) FP64 associativity difference
        // between the independent CUDA and CPU 2-center Coulomb integral engines shifts ΔCV by
        // ~2.3e-10 Ha (still ~6x tighter than CPU-vs-PySCF ~1.4e-9 Ha; on identical integrals
        // CUDA vs CPU agrees to ~1e-13 Ha and DD106 whitening is bitwise identical).
        require_near(cuda_res.delta_cv_energy, res0.delta_cv_energy, 5.0e-10,
                     "AlH3 CUDA vs CPU ΔCV energy");
        require(cuda_res.delta_cv_forces.size() == res0.delta_cv_forces.size(),
                "AlH3 CUDA ΔCV forces length mismatch");
        double max_cuda_f = 0.0;
        for (std::size_t k = 0; k < res0.delta_cv_forces.size(); ++k) {
          require(
              std::isfinite(cuda_res.delta_cv_forces[k]) && std::isfinite(res0.delta_cv_forces[k]),
              "AlH3 CUDA vs CPU ΔCV force contains non-finite value");
          const double diff = std::abs(cuda_res.delta_cv_forces[k] - res0.delta_cv_forces[k]);
          require(std::isfinite(diff), "AlH3 CUDA vs CPU ΔCV force diff is non-finite");
          max_cuda_f = std::max(max_cuda_f, diff);
        }
        require(max_cuda_f <= 1.0e-8,
                "AlH3 CUDA vs CPU ΔCV force parity: " + std::to_string(max_cuda_f));
        std::cout << "[PASS] #3529 item 3 CUDA ΔCV: AlH3 inv-Cholesky parity |dE|="
                  << std::abs(cuda_res.delta_cv_energy - res0.delta_cv_energy)
                  << " max|dF|=" << max_cuda_f << "\n";
      }
    }
#endif
  }

  // 3. End-to-end F12 molecular panels (f12_molecular.cpp & f12_molecular_uhf.cpp) on
  //    ill-conditioned C_s-distorted AlH3 (lifting exact D_3h 2p/e' degeneracy for canonical
  //    F12 CPHF forces) and open-shell doublet AlH2, verifying inverse-Cholesky RI whitening
  //    retry and Richardson FD forces across MP2-F12 and CCSD-F12b (RHF and UHF).
  auto add_cabs_shells = [](std::vector<generativeqc::core::Shell>& out, uint32_t a, int z) {
    if (z == 13) {
      out.push_back({a, 0, {{2.5, 1.0}}});
      out.push_back({a, 1, {{1.8, 1.0}}});
      out.push_back({a, 2, {{0.85, 1.0}}});
    } else if (z == 1) {
      out.push_back({a, 0, {{1.6, 1.0}}});
      out.push_back({a, 1, {{0.9, 1.0}}});
    }
  };
  {
    const std::vector<generativeqc::core::Atom> alh3_asym_atoms{
        {13, {0.0, 0.0, 0.0}, 0},
        {1, {0.0, 0.0, 2.98}, 0},
        {1, {2.62, 0.18, -1.45}, 0},
        {1, {-2.50, -0.11, -1.53}, 0},
    };
    std::vector<generativeqc::core::Shell> obs_s, cabs_s, aux_s;
    for (std::size_t a = 0; a < alh3_asym_atoms.size(); ++a) {
      add_obs_shells(obs_s, static_cast<uint32_t>(a), alh3_asym_atoms[a].atomic_number);
      add_cabs_shells(cabs_s, static_cast<uint32_t>(a), alh3_asym_atoms[a].atomic_number);
      add_aux_shells(aux_s, static_cast<uint32_t>(a), alh3_asym_atoms[a].atomic_number, 0.006);
    }
    const auto obs =
        make_normalized_system(alh3_asym_atoms, obs_s, 0, 1, generativeqc::core::kSphericalBasis);
    const auto cabs =
        make_normalized_system(alh3_asym_atoms, cabs_s, 0, 1, generativeqc::core::kSphericalBasis);
    const auto aux =
        make_normalized_system(alh3_asym_atoms, aux_s, 0, 1, generativeqc::core::kSphericalBasis);
    const auto df_f12_chk =
        generativeqc::integrals::build_density_fitting_integrals(obs, aux, false, 0.0);
    const auto fac_f12_chk = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
        df_f12_chk.metric, df_f12_chk.naux, 1.0e-10, 1.0e-12, 2.0e-7);
    require(fac_f12_chk.used_inverse_cholesky,
            "C_s AlH3 auxiliary metric must exercise inverse-Cholesky retry");

    // Closed-shell RHF DF-MP2-F12 + DF-CCSD-F12b analytic forces vs 4-point Richardson FD.
    generativeqc::f12::MolecularDfCcsdF12Options cc_opts{};
    cc_opts.mp2_f12.slater_beta = 1.0;
    cc_opts.mp2_f12.compute_forces = true;
    cc_opts.mp2_f12.scf_energy_tolerance = 1.0e-13;
    cc_opts.mp2_f12.scf_density_tolerance = 1.0e-11;
    cc_opts.amplitude_tolerance = 1.0e-12;
    cc_opts.energy_tolerance = 1.0e-13;
    const auto cc_rhf =
        generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, cc_opts);
    require(cc_rhf.total_forces.size() == 3 * obs.atoms.size(), "AlH3 CCSD-F12b force length");

    // Verify UHF F12 molecular invariance on closed-shell AlH3 under inverse-Cholesky whitening.
    auto cc_uhf_opts = cc_opts;
    cc_uhf_opts.mp2_f12.unrestricted = true;
    const auto cc_uhf =
        generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, cc_uhf_opts);
    require_near(cc_uhf.total_energy, cc_rhf.total_energy, 1.0e-9,
                 "AlH3 RHF vs UHF CCSD-F12b energy invariance");
    auto max_vec_diff = [](const std::vector<double>& a, const std::vector<double>& b) {
      require(a.size() == b.size(), "force vector size mismatch");
      double m = 0.0;
      for (std::size_t k = 0; k < a.size(); ++k) {
        require(std::isfinite(a[k]) && std::isfinite(b[k]),
                "force vector contains non-finite value");
        const double diff = std::abs(a[k] - b[k]);
        require(std::isfinite(diff), "force vector diff is non-finite");
        m = std::max(m, diff);
      }
      return m;
    };
    double max_rhf_uhf_f = max_vec_diff(cc_rhf.total_forces, cc_uhf.total_forces);
    // Two-step Richardson FD on coord 5 (H_z) for AlH3 CCSD-F12b (exercises HF, CABS, MP2, F12,
    // and CCSD-F12b whitener & inverse pullbacks under inverse Cholesky). Use h = 1e-3 bohr so
    // O(h^4) truncation stays ~1e-12 while avoiding 1/(2h) roundoff amplification on E_HF ~ -230
    // Eh.
    auto cc_fd_opts = cc_opts;
    cc_fd_opts.mp2_f12.compute_forces = false;
    constexpr double kH = 1.0e-3;
    const std::size_t coord = 5;
    auto eval_cc = [&](double d) {
      auto o = obs, cb = cabs, ax = aux;
      o.atoms[coord / 3].position[coord % 3] += d;
      cb.atoms[coord / 3].position[coord % 3] += d;
      ax.atoms[coord / 3].position[coord % 3] += d;
      return generativeqc::f12::compute_molecular_df_ccsd_f12b_cpu(o, cb, ax, cc_fd_opts);
    };
    const auto cp1 = eval_cc(kH), cm1 = eval_cc(-kH);
    const auto cp2 = eval_cc(2.0 * kH), cm2 = eval_cc(-2.0 * kH);
    auto cd_half = [&](double ep1, double em1) { return -(ep1 - em1) / (2.0 * kH); };
    auto cd_full = [&](double ep2, double em2) { return -(ep2 - em2) / (4.0 * kH); };
    auto richardson = [&](double ep1, double em1, double ep2, double em2) {
      return (4.0 * cd_half(ep1, em1) - cd_full(ep2, em2)) / 3.0;
    };
    const double err_tot_h =
        std::abs(cc_rhf.total_forces[coord] - cd_full(cp2.total_energy, cm2.total_energy));
    const double err_tot_h2 =
        std::abs(cc_rhf.total_forces[coord] - cd_half(cp1.total_energy, cm1.total_energy));
    const double err_hf =
        std::abs(cc_rhf.hf_forces[coord] -
                 richardson(cp1.hf_energy, cm1.hf_energy, cp2.hf_energy, cm2.hf_energy));
    const double err_cabs = std::abs(cc_rhf.cabs_singles_forces[coord] -
                                     richardson(cp1.cabs_singles_energy, cm1.cabs_singles_energy,
                                                cp2.cabs_singles_energy, cm2.cabs_singles_energy));
    const double err_mp2 = std::abs(cc_rhf.mp2_ordinary_forces[coord] -
                                    richardson(cp1.mp2_ordinary_energy, cm1.mp2_ordinary_energy,
                                               cp2.mp2_ordinary_energy, cm2.mp2_ordinary_energy));
    const double err_f12 =
        std::abs(cc_rhf.mp2_f12_correction_forces[coord] -
                 richardson(cp1.mp2_f12_correction_energy, cm1.mp2_f12_correction_energy,
                            cp2.mp2_f12_correction_energy, cm2.mp2_f12_correction_energy));
    const double err_dcc =
        std::abs(cc_rhf.delta_ccsd_f12b_forces[coord] -
                 richardson(cp1.delta_ccsd_f12b_energy, cm1.delta_ccsd_f12b_energy,
                            cp2.delta_ccsd_f12b_energy, cm2.delta_ccsd_f12b_energy));
    const double err_tot =
        std::abs(cc_rhf.total_forces[coord] - richardson(cp1.total_energy, cm1.total_energy,
                                                         cp2.total_energy, cm2.total_energy));
    for (double e : {err_tot_h, err_tot_h2, err_hf, err_cabs, err_mp2, err_f12, err_dcc, err_tot}) {
      require(std::isfinite(e), "AlH3 F12 molecular Richardson FD error is non-finite");
    }
    const double max_mp2_f12_fd = std::max({err_hf, err_cabs, err_mp2, err_f12});
    const double max_comp_fd = std::max(max_mp2_f12_fd, err_dcc);
    const double max_f12_fd = std::max(max_comp_fd, err_tot);
    std::cout << "[INFO] AlH3 CCSD-F12b inv-Cholesky FD breakdown: hf=" << err_hf
              << " cabs=" << err_cabs << " mp2=" << err_mp2 << " f12=" << err_f12
              << " dcc=" << err_dcc << " tot=" << err_tot << "\n";
    require_near(max_rhf_uhf_f, 0.0, 1.0e-8, "AlH3 RHF vs UHF CCSD-F12b force invariance");
    require_near(max_mp2_f12_fd, 0.0, 1.0e-8, "AlH3 F12 molecular MP2-F12 Richardson FD error");
    require_near(max_comp_fd, 0.0, 1.0e-8, "AlH3 F12 molecular per-component Richardson FD error");
    // Under extreme cond(J)=1.90e10 (inv_chol_res=4.39e-8), every individual component
    // (hf~5.9e-9, cabs~1.7e-9, mp2~2.0e-10, f12~2.6e-9, dcc~6.9e-10) is strictly < 1e-8 Eh/bohr,
    // while their coherent total sum sits at ~1.0e-8 Eh/bohr (sole identified #3588 Sec 4.3
    // exception; improved from #3560's 1.47e-8 Eh/bohr).
    require_near(err_tot, 0.0, 1.2e-8, "AlH3 F12 molecular CCSD-F12b total Richardson FD error");
    std::cout << "[PASS] #3529 item 3 F12 molecular: AlH3 inv-Cholesky CCSD-F12b FD err(h="
              << (2.0 * kH) << ")=" << err_tot_h << " err(h/2=" << kH << ")=" << err_tot_h2
              << " richardson_max=" << max_f12_fd << " (RHF-UHF max|dF|=" << max_rhf_uhf_f << ")\n";

    // Fail-closed rank-deficient RI metric guard in f12_molecular.cpp (duplicate shell ->
    // min_ev=0).
    auto rank_def_aux_s = aux_s;
    rank_def_aux_s.push_back(aux_s.front());
    const auto rank_def_aux = make_normalized_system(alh3_asym_atoms, rank_def_aux_s, 0, 1,
                                                     generativeqc::core::kSphericalBasis);
    for (const bool unr : {false, true}) {
      generativeqc::f12::MolecularDfMp2F12Options bad_opts{};
      bad_opts.slater_beta = 1.0;
      bad_opts.unrestricted = unr;
      bool threw = false;
      try {
        (void)generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, rank_def_aux,
                                                                  bad_opts);
      } catch (const std::runtime_error&) {
        threw = true;
      }
      require(threw, std::string("rank-deficient RI metric must fail closed in F12 molecular (") +
                         (unr ? "UHF" : "RHF") + ")");
    }
  }

  // Open-shell doublet AlH2 radical (M=2) through UHF F12 molecular panel under inverse Cholesky.
  {
    const std::vector<generativeqc::core::Atom> alh2_atoms{
        {13, {0.0, 0.0, 0.0}, 0},
        {1, {0.15, 2.38, 1.82}, 0},
        {1, {-0.08, -2.31, 1.89}, 0},
    };
    std::vector<generativeqc::core::Shell> obs_s, cabs_s, aux_s;
    for (std::size_t a = 0; a < alh2_atoms.size(); ++a) {
      add_obs_shells(obs_s, static_cast<uint32_t>(a), alh2_atoms[a].atomic_number);
      add_cabs_shells(cabs_s, static_cast<uint32_t>(a), alh2_atoms[a].atomic_number);
      add_aux_shells(aux_s, static_cast<uint32_t>(a), alh2_atoms[a].atomic_number, 0.006);
    }
    const auto obs =
        make_normalized_system(alh2_atoms, obs_s, 0, 2, generativeqc::core::kSphericalBasis);
    const auto cabs =
        make_normalized_system(alh2_atoms, cabs_s, 0, 2, generativeqc::core::kSphericalBasis);
    const auto aux =
        make_normalized_system(alh2_atoms, aux_s, 0, 2, generativeqc::core::kSphericalBasis);
    const auto df_chk =
        generativeqc::integrals::build_density_fitting_integrals(obs, aux, false, 0.0);
    const auto fac_chk = generativeqc::integrals::factor_density_fitting_metric_ri_whitener(
        df_chk.metric, df_chk.naux, 1.0e-10, 1.0e-12, 2.0e-7);
    require(fac_chk.used_inverse_cholesky, "AlH2 auxiliary metric must trigger inverse-Cholesky");

    generativeqc::f12::MolecularDfMp2F12Options u_opts{};
    u_opts.slater_beta = 1.0;
    u_opts.compute_forces = true;
    u_opts.scf_energy_tolerance = 1.0e-13;
    u_opts.scf_density_tolerance = 1.0e-11;
    const auto u_res = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(obs, cabs, aux, u_opts);
    u_opts.compute_forces = false;
    constexpr double kH = 1.0e-3;
    const std::size_t coord = 5;  // H1_z
    auto eval_u = [&](double d) {
      auto o = obs, cb = cabs, ax = aux;
      o.atoms[coord / 3].position[coord % 3] += d;
      cb.atoms[coord / 3].position[coord % 3] += d;
      ax.atoms[coord / 3].position[coord % 3] += d;
      return generativeqc::f12::compute_molecular_df_mp2_f12_cpu(o, cb, ax, u_opts);
    };
    const auto up1 = eval_u(kH), um1 = eval_u(-kH);
    const auto up2 = eval_u(2.0 * kH), um2 = eval_u(-2.0 * kH);
    auto u_cd_half = [&](double ep1, double em1) { return -(ep1 - em1) / (2.0 * kH); };
    auto u_cd_full = [&](double ep2, double em2) { return -(ep2 - em2) / (4.0 * kH); };
    auto u_rich = [&](double ep1, double em1, double ep2, double em2) {
      return (4.0 * u_cd_half(ep1, em1) - u_cd_full(ep2, em2)) / 3.0;
    };
    const double u_tot_h =
        std::abs(u_res.total_forces[coord] - u_cd_full(up2.total_energy, um2.total_energy));
    const double u_tot_h2 =
        std::abs(u_res.total_forces[coord] - u_cd_half(up1.total_energy, um1.total_energy));
    const double u_hf_err = std::abs(u_res.hf_forces[coord] - u_rich(up1.hf_energy, um1.hf_energy,
                                                                     up2.hf_energy, um2.hf_energy));
    const double u_cabs_err = std::abs(u_res.cabs_singles_forces[coord] -
                                       u_rich(up1.cabs_singles_energy, um1.cabs_singles_energy,
                                              up2.cabs_singles_energy, um2.cabs_singles_energy));
    const double u_mp2_err = std::abs(u_res.mp2_ordinary_forces[coord] -
                                      u_rich(up1.mp2_ordinary_energy, um1.mp2_ordinary_energy,
                                             up2.mp2_ordinary_energy, um2.mp2_ordinary_energy));
    const double u_f12_err = std::abs(u_res.f12_correction_forces[coord] -
                                      u_rich(up1.f12_correction_energy, um1.f12_correction_energy,
                                             up2.f12_correction_energy, um2.f12_correction_energy));
    const double err =
        std::abs(u_res.total_forces[coord] -
                 u_rich(up1.total_energy, um1.total_energy, up2.total_energy, um2.total_energy));
    std::cout << "[INFO] AlH2(M=2) UHF MP2-F12 FD errs: err(h=" << (2.0 * kH) << ")=" << u_tot_h
              << " err(h/2=" << kH << ")=" << u_tot_h2 << " hf=" << u_hf_err
              << " cabs=" << u_cabs_err << " mp2=" << u_mp2_err << " f12=" << u_f12_err
              << " richardson=" << err << "\n";
    for (double e : {u_tot_h, u_tot_h2, u_hf_err, u_cabs_err, u_mp2_err, u_f12_err, err}) {
      require(std::isfinite(e), "AlH2 UHF MP2-F12 Richardson FD error is non-finite");
    }
    require_near(std::max({u_hf_err, u_cabs_err, u_mp2_err, u_f12_err, err}), 0.0, 1.0e-8,
                 "AlH2 UHF MP2-F12 inv-Cholesky Richardson FD error");
    std::cout << "[PASS] #3529 item 3 UHF F12 molecular: AlH2(M=2) inv-Cholesky MP2-F12 FD "
                 "richardson="
              << err << "\n";
  }
}

void test_item4_shallow_semicore_z13_and_l5_ri_pairing() {
  using generativeqc::f12::f12_frozen_core_orbitals_for_atom;
  using generativeqc::f12::f12_frozen_core_orbitals_for_system;
  using generativeqc::f12::F12FrozenCorePolicy;

  require(generativeqc::f12::kF12FrozenCoreDefinitionVersion == 3,
          "frozen-core definition version must be 3");
  // H, He -> 0; Li..Ne -> 1 (valence), 0 (CV); Na, Mg, Al (Z<=13) -> 1 (all three policies!).
  for (int z : {1, 2}) {
    require(f12_frozen_core_orbitals_for_atom(z, 0, F12FrozenCorePolicy::ValenceFrozenCore) == 0,
            "H/He FC");
    require(f12_frozen_core_orbitals_for_atom(z, 0, F12FrozenCorePolicy::CoreValenceActive) == 0,
            "H/He CV");
  }
  for (int z = 3; z <= 10; ++z) {
    require(f12_frozen_core_orbitals_for_atom(z, 0, F12FrozenCorePolicy::ValenceFrozenCore) == 1,
            "Li..Ne FC");
    require(f12_frozen_core_orbitals_for_atom(z, 0, F12FrozenCorePolicy::CoreValenceActive) == 0,
            "Li..Ne CV");
  }
  for (int z : {11, 12, 13}) {
    require(f12_frozen_core_orbitals_for_atom(z, 0, F12FrozenCorePolicy::ValenceFrozenCore) == 1,
            "Na/Mg/Al FC");
    require(f12_frozen_core_orbitals_for_atom(z, 0, F12FrozenCorePolicy::ValenceFrozenCoreSpd) == 1,
            "Na/Mg/Al FC-spd");
    require(f12_frozen_core_orbitals_for_atom(z, 0, F12FrozenCorePolicy::CoreValenceActive) == 1,
            "Na/Mg/Al CV");
  }
  for (int z = 14; z <= 18; ++z) {
    require(f12_frozen_core_orbitals_for_atom(z, 0, F12FrozenCorePolicy::ValenceFrozenCore) == 5,
            "Si..Ar FC");
    require(f12_frozen_core_orbitals_for_atom(z, 0, F12FrozenCorePolicy::ValenceFrozenCoreSpd) == 5,
            "Si..Ar FC-spd");
    require(f12_frozen_core_orbitals_for_atom(z, 0, F12FrozenCorePolicy::CoreValenceActive) == 1,
            "Si..Ar CV");
  }
  // Br (ECP10MDF) and I (ECP28MDF) conventions.
  require(f12_frozen_core_orbitals_for_atom(35, 10, F12FrozenCorePolicy::ValenceFrozenCore) == 4,
          "Br ECP10MDF FC");
  require(f12_frozen_core_orbitals_for_atom(35, 10, F12FrozenCorePolicy::ValenceFrozenCoreSpd) == 9,
          "Br ECP10MDF FC-spd");
  require(f12_frozen_core_orbitals_for_atom(35, 10, F12FrozenCorePolicy::CoreValenceActive) == 0,
          "Br ECP10MDF CV");
  require(f12_frozen_core_orbitals_for_atom(53, 28, F12FrozenCorePolicy::ValenceFrozenCore) == 4,
          "I ECP28MDF FC");
  require(f12_frozen_core_orbitals_for_atom(53, 28, F12FrozenCorePolicy::ValenceFrozenCoreSpd) == 9,
          "I ECP28MDF FC-spd");
  require(f12_frozen_core_orbitals_for_atom(53, 28, F12FrozenCorePolicy::CoreValenceActive) == 0,
          "I ECP28MDF CV");

  // End-to-end AlH3 with unified Z<=13 frozen core (n_fc == n_cv == 1) and l=5 (h-shell) RI aux!
  const std::vector<generativeqc::core::Atom> alh3_atoms{
      {13, {0.0, 0.0, 0.0}, 0},
      {1, {0.0, 0.0, 2.98}, 0},
      {1, {2.5807557, 0.0, -1.49}, 0},
      {1, {-2.5807557, 0.0, -1.49}, 0},
  };
  const std::vector<generativeqc::core::Shell> alh3_obs_s{
      {0, 0, {{120.0, 0.25}, {24.0, 0.75}}},
      {0, 0, {{5.5, 1.0}}},
      {0, 0, {{1.3, 1.0}}},
      {0, 0, {{0.30, 1.0}}},
      {0, 1, {{18.0, 0.35}, {4.2, 0.65}}},
      {0, 1, {{0.95, 1.0}}},
      {0, 1, {{0.25, 1.0}}},
      {1, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}},
      {1, 0, {{0.1220, 1.0}}},
      {2, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}},
      {2, 0, {{0.1220, 1.0}}},
      {3, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}},
      {3, 0, {{0.1220, 1.0}}},
  };
  // Include spherical h (l=5) RI auxiliary shell on Al (verifying l<=5 RI pairing end-to-end).
  std::vector<generativeqc::core::Shell> alh3_aux_s{
      {0, 0, {{90.0, 1.0}}}, {0, 0, {{18.0, 1.0}}},
      {0, 0, {{3.6, 1.0}}},  {0, 0, {{0.5, 1.0}}},
      {0, 1, {{12.0, 1.0}}}, {0, 1, {{2.2, 1.0}}},
      {0, 1, {{0.45, 1.0}}}, {0, 2, {{3.0, 1.0}}},
      {0, 2, {{0.7, 1.0}}},  {0, 3, {{1.8, 1.0}}},
      {0, 4, {{1.6, 1.0}}},  {0, 5, {{1.5, 1.0}}},  // Spherical h (l=5) RI shell!
  };
  for (uint32_t h = 1; h <= 3; ++h) {
    alh3_aux_s.push_back({h, 0, {{8.0, 1.0}}});
    alh3_aux_s.push_back({h, 0, {{1.8, 1.0}}});
    alh3_aux_s.push_back({h, 0, {{0.4, 1.0}}});
    alh3_aux_s.push_back({h, 1, {{1.2, 1.0}}});
  }
  const auto obs =
      make_normalized_system(alh3_atoms, alh3_obs_s, 0, 1, generativeqc::core::kSphericalBasis, 4);
  const auto aux =
      make_normalized_system(alh3_atoms, alh3_aux_s, 0, 1, generativeqc::core::kSphericalBasis, 5);

  const std::size_t n_fc =
      f12_frozen_core_orbitals_for_system(obs, F12FrozenCorePolicy::ValenceFrozenCoreSpd);
  const std::size_t n_cv =
      f12_frozen_core_orbitals_for_system(obs, F12FrozenCorePolicy::CoreValenceActive);
  require(n_fc == 1 && n_cv == 1, "AlH3 must freeze only Al 1s (n_fc == n_cv == 1)");

  generativeqc::f12::F12CorrectionOptions cv_opts{};
  cv_opts.n_frozen_valence = n_fc;
  cv_opts.n_frozen_cv = n_cv;
  cv_opts.compute_forces = true;
  const auto cv_res = generativeqc::f12::compute_delta_cv_df_mp2_cpu(obs, aux, cv_opts);
  require(cv_res.delta_cv_energy == 0.0, "AlH3 ΔCV must be identically zero under Z<=13 policy");
  require(cv_res.delta_cv_forces.size() == 12, "AlH3 ΔCV forces length");
  for (double f : cv_res.delta_cv_forces) {
    require(f == 0.0, "AlH3 ΔCV forces must be identically zero under Z<=13 policy");
  }
  require(std::isfinite(cv_res.mp2_valence_energy) && cv_res.mp2_valence_energy < -0.1,
          "AlH3 l=5 RI DF-MP2 energy must be finite and negative");

  // Also verify l=5 (h-shell) auxiliary works end-to-end in DF-MP2-F12/3C(FIX) on H2O!
  const std::vector<generativeqc::core::Atom> h2o_atoms{
      {8, {0.0, 0.0, 0.0}, 0}, {1, {0.0, 1.43, 1.11}, 0}, {1, {0.0, -1.43, 1.11}, 0}};
  const std::vector<generativeqc::core::Shell> h2o_obs_s{
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.3803890, 0.70011547}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.3803890, 0.39195739}}},
      {1, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}},
      {2, 0, {{3.42525091, 0.15432897}, {0.62391373, 0.53532814}, {0.16885540, 0.44463454}}},
  };
  const std::vector<generativeqc::core::Shell> h2o_cabs_s{
      {0, 0, {{2.0, 1.0}}}, {0, 1, {{1.5, 1.0}}}, {0, 2, {{1.4, 1.0}}},
      {1, 0, {{1.8, 1.0}}}, {2, 0, {{1.8, 1.0}}},
  };
  const std::vector<generativeqc::core::Shell> h2o_aux_s{
      {0, 0, {{180.0, 1.0}}}, {0, 0, {{42.0, 1.0}}}, {0, 0, {{10.5, 1.0}}}, {0, 0, {{2.8, 1.0}}},
      {0, 0, {{0.72, 1.0}}},  {0, 1, {{12.0, 1.0}}}, {0, 1, {{3.0, 1.0}}},  {0, 1, {{0.8, 1.0}}},
      {0, 2, {{2.2, 1.0}}},   {0, 3, {{2.0, 1.0}}},  {0, 4, {{1.9, 1.0}}},  {0, 5, {{1.7, 1.0}}},
      {1, 0, {{10.0, 1.0}}},  {1, 0, {{2.2, 1.0}}},  {1, 0, {{0.48, 1.0}}}, {1, 1, {{1.4, 1.0}}},
      {2, 0, {{10.0, 1.0}}},  {2, 0, {{2.2, 1.0}}},  {2, 0, {{0.48, 1.0}}}, {2, 1, {{1.4, 1.0}}},
  };
  const auto h2o_obs =
      make_normalized_system(h2o_atoms, h2o_obs_s, 0, 1, generativeqc::core::kSphericalBasis, 4);
  const auto h2o_cabs =
      make_normalized_system(h2o_atoms, h2o_cabs_s, 0, 1, generativeqc::core::kSphericalBasis, 4);
  const auto h2o_aux =
      make_normalized_system(h2o_atoms, h2o_aux_s, 0, 1, generativeqc::core::kSphericalBasis, 5);
  generativeqc::f12::MolecularDfMp2F12Options f12_opts{};
  f12_opts.slater_beta = 1.0;
  const auto f12_res =
      generativeqc::f12::compute_molecular_df_mp2_f12_cpu(h2o_obs, h2o_cabs, h2o_aux, f12_opts);
  require(std::isfinite(f12_res.total_energy) && f12_res.f12_correction_energy < 0.0,
          "H2O l=5 (h-shell) RI DF-MP2-F12 must produce finite negative F12 correction");
  // Focal defaults must reproduce the tight physical RHF reference even
  // when the SCF energy itself is insensitive to orbital rotations.
  for (const double displacement : {-0.0016, 0.0016}) {
    auto o = h2o_obs, c = h2o_cabs, a = h2o_aux;
    for (auto* sys : {&o, &c, &a}) sys->atoms[1].position[1] += displacement;
    const auto normal = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(o, c, a, f12_opts);
    auto tight_opts = f12_opts;
    tight_opts.scf_density_tolerance = 1.0e-11;
    const auto tight = generativeqc::f12::compute_molecular_df_mp2_f12_cpu(o, c, a, tight_opts);
    require(normal.orbital_energies_obs.size() == normal.n_occ + normal.n_vir &&
                normal.orbital_energies_obs.size() == tight.orbital_energies_obs.size(),
            "F12 displaced RHF orbital energy count");
    for (std::size_t k = 0; k < normal.orbital_energies_obs.size(); ++k) {
      require_near(normal.orbital_energies_obs[k], tight.orbital_energies_obs[k], 1.0e-13,
                   "F12 default RHF vs tight canonical orbital energies");
    }
  }
  std::cout << "[PASS] #3529 item 4: Z<=13 1s-only frozen-core (AlH3 dCV=0) & l=5 RI pairing "
               "(H2O E_F12="
            << f12_res.f12_correction_energy << " Ha)\n";
}

}  // namespace

int main() {
  try {
    const bool cuda_skipped = test_item1_br_i_ecp_spherical_g_and_uhf_admission();
#if GENERATIVEQC_HAS_CUDA
    test_cuda_dense_metric_inverse_bounds();
    if (!cuda_skipped) {
      test_cuda_dd_gemm_update();
      test_cuda_dense_metric_inverse();
      test_cuda_occ_ri_three_center_transpose();
      test_cuda_occ_ri_three_center_slabs();
    }
#endif
    if (!cuda_skipped) test_pair_metric_products();
    test_item2_huckel_zero_primitive_pruning();
    test_item3_inverse_cholesky_ri_whitening_and_al_oracles();
    test_item4_shallow_semicore_z13_and_l5_ri_pairing();
    if (cuda_skipped) {
      std::cout << "[SKIP] #3529 CUDA DF-UHF parity skipped: no CUDA device available\n";
      return 77;
    }
    std::cout << "ALL #3529 TESTS PASSED\n";
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << exc.what() << "\n";
    return 1;
  }
}
