#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "posthf/f12_device_nonfinite.hpp"
#include "posthf/f12_runtime.hpp"
#include "tensor/cpu_gemm_compensated.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include "posthf/f12_ccsd_cuda_kernels.hpp"

void test_f12_finite_retry();
void test_f12_rhf_auxiliary_cuts();
#endif

namespace {

void require(bool condition, const std::string& message) {
  if (!condition) {
    throw std::runtime_error("test_f12_runtime failure: " + message);
  }
}

double finite_abs_diff(double a, double b, const char* label) {
  require(std::isfinite(a) && std::isfinite(b), std::string("non-finite operand in ") + label);
  const double diff = std::abs(a - b);
  require(std::isfinite(diff), std::string("non-finite difference in ") + label);
  return diff;
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  require(a.size() == b.size(), "vector size mismatch in max_abs_diff");
  double max_err = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    max_err = std::max(max_err, finite_abs_diff(a[i], b[i], "max_abs_diff"));
  }
  return max_err;
}

double dot_product(const std::vector<double>& a, const std::vector<double>& b) {
  require(a.size() == b.size(), "vector size mismatch in dot_product");
  double acc = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    acc += a[i] * b[i];
  }
  return acc;
}

std::vector<double> deterministic_vector(std::size_t n, double scale, std::size_t seed) {
  std::vector<double> out(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    const double x = static_cast<double>((i + 1) * (seed + 3));
    out[i] = scale * (std::sin(0.37 * x) + 0.25 * std::cos(0.71 * x));
  }
  return out;
}

std::vector<double> make_test_fock(std::size_t n_occ, std::size_t n_ri) {
  std::vector<double> fock(n_ri * n_ri, 0.0);
  for (std::size_t i = 0; i < n_ri; ++i) {
    const double diag = (i < n_occ) ? (-1.25 - 0.35 * static_cast<double>(i))
                                    : (0.65 + 0.42 * static_cast<double>(i - n_occ));
    fock[i * n_ri + i] = diag;
    for (std::size_t j = i + 1; j < n_ri; ++j) {
      const double coupling = 0.045 * std::sin(0.53 * static_cast<double>((i + 1) * (j + 2))) +
                              0.015 * std::cos(0.29 * static_cast<double>(i + 3 * j));
      fock[i * n_ri + j] = coupling;
      fock[j * n_ri + i] = coupling;
    }
  }
  return fock;
}

template <typename Fn>
void require_throws_invalid_argument(Fn&& fn, const std::string& label) {
  bool threw = false;
  try {
    fn();
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  require(threw, label + " should throw std::invalid_argument");
}

void test_cabs_singles_cpu(const std::vector<double>& fock, std::size_t n_occ, std::size_t n_ri) {
  const auto res = generativeqc::f12::solve_cabs_singles_cpu(n_occ, n_ri, fock, true);
  require(res.energy < 0.0, "CABS singles energy should be negative for gapped Fock matrix");
  require(res.contraction_work > 0, "CABS singles contraction_work must be positive");

  double max_residual = 0.0;
  for (double r : res.residual) {
    require(std::isfinite(r), "CABS singles residual contains non-finite entry");
    max_residual = std::max(max_residual, std::abs(r));
  }
  require(max_residual < 1e-13, "CABS singles residual too large: " + std::to_string(max_residual));

  // Verify stationary Fock reverse-mode adjoint against central finite differences
  // along a symmetric perturbation direction.
  auto dir = deterministic_vector(n_ri * n_ri, 1.0, 11);
  for (std::size_t i = 0; i < n_ri; ++i) {
    for (std::size_t j = i + 1; j < n_ri; ++j) {
      const double sym = 0.5 * (dir[i * n_ri + j] + dir[j * n_ri + i]);
      dir[i * n_ri + j] = sym;
      dir[j * n_ri + i] = sym;
    }
  }
  constexpr double kStep = 1e-6;
  std::vector<double> f_plus = fock;
  std::vector<double> f_minus = fock;
  for (std::size_t k = 0; k < fock.size(); ++k) {
    f_plus[k] += kStep * dir[k];
    f_minus[k] -= kStep * dir[k];
  }
  const double e_plus =
      generativeqc::f12::solve_cabs_singles_cpu(n_occ, n_ri, f_plus, false).energy;
  const double e_minus =
      generativeqc::f12::solve_cabs_singles_cpu(n_occ, n_ri, f_minus, false).energy;
  const double fd = (e_plus - e_minus) / (2.0 * kStep);
  const double analytic = dot_product(res.bar_fock_sym, dir);
  require(std::abs(analytic - fd) < 1e-9,
          "CABS singles Fock VJP FD mismatch: analytic=" + std::to_string(analytic) +
              " fd=" + std::to_string(fd));

  // Reject invalid shapes and non-finite entries.
  require_throws_invalid_argument(
      [&]() { (void)generativeqc::f12::solve_cabs_singles_cpu(0, n_ri, fock, false); },
      "zero n_occ");
  auto bad_fock = fock;
  bad_fock[0] = std::numeric_limits<double>::quiet_NaN();
  require_throws_invalid_argument(
      [&]() { (void)generativeqc::f12::solve_cabs_singles_cpu(n_occ, n_ri, bad_fock, false); },
      "NaN fock");
}

// The compensated residual alternates at its rounding floor for these two
// scalar Sylvester solves. One triggers refinement solely by the residual
// threshold, the other also exceeds the extended Fock eigenvalue threshold.
constexpr std::array<std::array<double, 4>, 2> kStiffSinglesFocks{{
    {394.09823, 1.681, 1.681, 394.1},
    {10281.59696, 1.6, 1.6, 10281.6},
}};

void check_refined_cabs_singles(const std::array<double, 4>& fock,
                                const generativeqc::f12::CabsSinglesResult& result) {
  using generativeqc::tensor::cpu_gemm_compensated;
  const double t = result.amplitudes.at(0);
  double r = fock[1];
  cpu_gemm_compensated(false, false, 1, 1, 1, 1.0, &t, 1, &fock[3], 1, 1.0, &r, 1);
  cpu_gemm_compensated(false, false, 1, 1, 1, -1.0, &fock[0], 1, &t, 1, 1.0, &r, 1);
  require(finite_abs_diff(r, result.residual.at(0), "refined singles residual") < 1.0e-14,
          "CABS singles residual must correspond to the final amplitude");

  const double energy = 2.0 * t * (fock[1] + r);
  const double energy_tol = 8.0 * std::numeric_limits<double>::epsilon() * std::abs(energy);
  require(finite_abs_diff(energy, result.energy, "refined singles energy") < energy_tol,
          "CABS singles stationary energy must use the final residual");
}

std::vector<double> make_spd_metric(std::size_t n) {
  std::vector<double> a = deterministic_vector(n * n, 0.25, 7);
  std::vector<double> metric(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double acc = (i == j) ? 2.5 : 0.0;
      for (std::size_t k = 0; k < n; ++k) {
        acc += a[i * n + k] * a[j * n + k];
      }
      metric[i * n + j] = acc;
    }
  }
  return metric;
}

std::vector<double> metric_inverse_sqrt(const std::vector<double>& metric, std::size_t n) {
  const auto eig = generativeqc::tensor::cpu_symmetric_eigen(metric, n);
  std::vector<double> w(n * n, 0.0);
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (std::size_t k = 0; k < n; ++k) {
        require(eig.values[k] > 0.0, "metric must be positive definite");
        acc += eig.vectors[i * n + k] * (1.0 / std::sqrt(eig.values[k])) * eig.vectors[j * n + k];
      }
      w[i * n + j] = acc;
    }
  }
  return w;
}

void test_coulomb_fit_response_cpu(std::size_t n_aux, std::size_t n_pairs,
                                   const std::vector<double>& fit_bar,
                                   const std::vector<double>& metric,
                                   const std::vector<double>& whitener,
                                   const std::vector<double>& three_center) {
  const auto res = generativeqc::f12::evaluate_coulomb_fit_response_cpu(n_aux, n_pairs, fit_bar,
                                                                        whitener, three_center);
  require(res.contraction_work > 0, "coulomb_fit_response contraction_work must be positive");

  // metric_bar is the symmetric full-Frobenius cotangent with respect to the
  // Coulomb metric J (where W^T W = J^{-1} and fit = J^{-1} three_center).
  auto d_metric = deterministic_vector(metric.size(), 1.0, 23);
  for (std::size_t i = 0; i < n_aux; ++i) {
    for (std::size_t j = i + 1; j < n_aux; ++j) {
      const double sym = 0.5 * (d_metric[i * n_aux + j] + d_metric[j * n_aux + i]);
      d_metric[i * n_aux + j] = sym;
      d_metric[j * n_aux + i] = sym;
    }
  }
  const auto d_three = deterministic_vector(three_center.size(), 1.0, 29);
  constexpr double kStep = 1e-6;
  std::vector<double> j_plus = metric;
  std::vector<double> j_minus = metric;
  for (std::size_t i = 0; i < metric.size(); ++i) {
    j_plus[i] += kStep * d_metric[i];
    j_minus[i] -= kStep * d_metric[i];
  }
  std::vector<double> t_plus = three_center;
  std::vector<double> t_minus = three_center;
  for (std::size_t i = 0; i < three_center.size(); ++i) {
    t_plus[i] += kStep * d_three[i];
    t_minus[i] -= kStep * d_three[i];
  }
  const auto w_plus = metric_inverse_sqrt(j_plus, n_aux);
  const auto w_minus = metric_inverse_sqrt(j_minus, n_aux);
  const auto p_plus =
      generativeqc::f12::evaluate_coulomb_fit_response_cpu(n_aux, n_pairs, fit_bar, w_plus, t_plus);
  const auto p_minus = generativeqc::f12::evaluate_coulomb_fit_response_cpu(n_aux, n_pairs, fit_bar,
                                                                            w_minus, t_minus);
  const double fd =
      (dot_product(fit_bar, p_plus.fit) - dot_product(fit_bar, p_minus.fit)) / (2.0 * kStep);
  const double analytic =
      dot_product(res.metric_bar, d_metric) + dot_product(res.three_center_bar, d_three);
  require(std::abs(analytic - fd) < 1e-9,
          "coulomb_fit_response VJP FD mismatch: analytic=" + std::to_string(analytic) +
              " fd=" + std::to_string(fd));
}

void test_ccsd_v_tile_cpu(std::size_t n_obs, std::size_t n_aux, std::size_t n_left,
                          std::size_t n_right, const std::vector<double>& fit_left,
                          const std::vector<double>& geminal_coulomb,
                          const std::vector<double>& geminal_obs,
                          const std::vector<double>& raw_coulomb_right,
                          const std::vector<double>& bar_v) {
  const auto primal = generativeqc::f12::evaluate_ccsd_f12_v_tile_cpu(
      n_obs, n_aux, n_left, n_right, fit_left, geminal_coulomb, geminal_obs, raw_coulomb_right);
  const auto vjp = generativeqc::f12::pullback_ccsd_f12_v_tile_cpu(
      n_obs, n_aux, n_left, n_right, bar_v, fit_left, geminal_obs, raw_coulomb_right);
  require(primal.contraction_work > 0 && vjp.contraction_work > 0,
          "CCSD-F12 V tile contraction_work must be positive");

  const auto d_fl = deterministic_vector(fit_left.size(), 1.0, 31);
  const auto d_gc = deterministic_vector(geminal_coulomb.size(), 1.0, 37);
  const auto d_go = deterministic_vector(geminal_obs.size(), 1.0, 41);
  const auto d_rr = deterministic_vector(raw_coulomb_right.size(), 1.0, 43);
  constexpr double kStep = 1e-6;
  auto shift = [&](const std::vector<double>& base, const std::vector<double>& dir, double s) {
    std::vector<double> out(base.size());
    for (std::size_t i = 0; i < base.size(); ++i) {
      out[i] = base[i] + s * dir[i];
    }
    return out;
  };
  const auto p_plus = generativeqc::f12::evaluate_ccsd_f12_v_tile_cpu(
      n_obs, n_aux, n_left, n_right, shift(fit_left, d_fl, kStep),
      shift(geminal_coulomb, d_gc, kStep), shift(geminal_obs, d_go, kStep),
      shift(raw_coulomb_right, d_rr, kStep));
  const auto p_minus = generativeqc::f12::evaluate_ccsd_f12_v_tile_cpu(
      n_obs, n_aux, n_left, n_right, shift(fit_left, d_fl, -kStep),
      shift(geminal_coulomb, d_gc, -kStep), shift(geminal_obs, d_go, -kStep),
      shift(raw_coulomb_right, d_rr, -kStep));
  const double fd = (dot_product(bar_v, p_plus.v) - dot_product(bar_v, p_minus.v)) / (2.0 * kStep);
  const double analytic =
      dot_product(vjp.bar_fit_left, d_fl) + dot_product(vjp.bar_geminal_coulomb, d_gc) +
      dot_product(vjp.bar_geminal_obs, d_go) + dot_product(vjp.bar_raw_coulomb_right, d_rr);
  require(std::abs(analytic - fd) < 1e-9,
          "CCSD-F12 V tile VJP FD mismatch: analytic=" + std::to_string(analytic) +
              " fd=" + std::to_string(fd));
}

void test_tplus_cpu() {
  const std::vector<double> mp2{-0.215, -0.078, -0.064};
  const std::vector<double> f12{-0.052, -0.019, -0.013};
  const std::vector<double> tri{-0.011, -0.004, -0.003};
  const auto res = generativeqc::f12::evaluate_tplus_cpu(mp2, f12, tri);
  require(res.active_channels == 3, "(T+) expected 3 active channels");

  // Exact analytical reference: sum_c (1 + f12_c / mp2_c) * tri_c.
  double ref_energy = 0.0;
  for (std::size_t c = 0; c < 3; ++c) {
    const double scale = 1.0 + f12[c] / mp2[c];
    ref_energy += scale * tri[c];
    require(std::abs(res.triples_cotangent[c] - scale) < 1e-14, "(T+) triples cotangent");
    require(std::abs(res.f12_cotangent[c] - (tri[c] / mp2[c])) < 1e-14, "(T+) f12 cotangent");
    require(std::abs(res.mp2_cotangent[c] - (-f12[c] * tri[c] / (mp2[c] * mp2[c]))) < 1e-14,
            "(T+) mp2 cotangent");
  }
  require(std::abs(res.energy - ref_energy) < 1e-14, "(T+) energy mismatch");

  // Scale invariance at extreme exponents (no artificial denominator threshold).
  for (double scale : {1e-180, 1e180}) {
    const std::vector<double> s_mp2{-2.0 * scale, -3.0 * scale};
    const std::vector<double> s_f12{-0.5 * scale, -0.75 * scale};
    const std::vector<double> s_tri{-0.1, -0.2};
    const auto s_res = generativeqc::f12::evaluate_tplus_cpu(s_mp2, s_f12, s_tri);
    require(std::abs(s_res.energy - (1.25 * (-0.1) + 1.25 * (-0.2))) < 1e-14,
            "(T+) extreme exponent scale invariance failed");
  }

  // Structural inactivity vs singular active channel.
  const std::vector<double> zero_mp2{-0.215, 0.0, -0.064};
  const std::vector<std::uint8_t> inactive{0, 1, 0};
  const auto masked = generativeqc::f12::evaluate_tplus_cpu(zero_mp2, f12, tri, inactive);
  require(masked.active_channels == 2, "(T+) masked active channel count");
  require(masked.mp2_cotangent[1] == 0.0 && masked.f12_cotangent[1] == 0.0 &&
              masked.triples_cotangent[1] == 0.0,
          "(T+) inactive channel cotangents must be identically zero");
  require_throws_invalid_argument(
      [&]() { (void)generativeqc::f12::evaluate_tplus_cpu(zero_mp2, f12, tri); },
      "active zero MP2 channel");

  // Energy-only evaluation must succeed even when unrequested cotangents overflow double.
  const std::vector<double> tiny_mp2{1e-310};
  const std::vector<double> tiny_f12{1e-310};
  const std::vector<double> unit_tri{0.1};
  const auto energy_only =
      generativeqc::f12::evaluate_tplus_cpu(tiny_mp2, tiny_f12, unit_tri, {}, false);
  require(std::isfinite(energy_only.energy) && std::abs(energy_only.energy - 0.2) < 1e-14,
          "(T+) energy-only extreme exponent evaluation failed");
  require(energy_only.mp2_cotangent.empty() && energy_only.f12_cotangent.empty() &&
              energy_only.triples_cotangent.empty(),
          "(T+) energy-only mode should leave cotangents empty");
}

void test_focal_combine_cpu(const std::vector<double>& weights, const std::vector<double>& energies,
                            const std::vector<double>& forces, std::size_t n_coords,
                            double ref_energy) {
  const auto res =
      generativeqc::f12::combine_focal_components_cpu(weights, energies, forces, n_coords);
  std::vector<double> ref_force(n_coords, 0.0);
  for (std::size_t m = 0; m < weights.size(); ++m) {
    for (std::size_t k = 0; k < n_coords; ++k) {
      ref_force[k] += weights[m] * forces[m * n_coords + k];
    }
  }
  require(std::abs(res.total_energy - ref_energy) < 1e-14, "focal combine total_energy mismatch");
  require(max_abs_diff(res.total_force, ref_force) < 1e-14, "focal combine total_force mismatch");
}

}  // namespace

int main() {
  try {
    constexpr std::size_t kOcc = 4;
    constexpr std::size_t kRi = 12;
    const auto fock = make_test_fock(kOcc, kRi);
    test_cabs_singles_cpu(fock, kOcc, kRi);
    for (const auto& stiff_fock : kStiffSinglesFocks) {
      check_refined_cabs_singles(stiff_fock,
                                 generativeqc::f12::solve_cabs_singles_cpu(1, 2, stiff_fock, true));
    }

    constexpr std::size_t kAux = 9;
    constexpr std::size_t kPairs = 15;
    const auto fit_bar = deterministic_vector(kAux * kPairs, 0.4, 5);
    const auto metric = make_spd_metric(kAux);
    const auto whitener = metric_inverse_sqrt(metric, kAux);
    const auto three_center = deterministic_vector(kAux * kPairs, 0.5, 9);
    test_coulomb_fit_response_cpu(kAux, kPairs, fit_bar, metric, whitener, three_center);

    constexpr std::size_t kObs = 5;
    constexpr std::size_t kVTileAux = 7;
    constexpr std::size_t kLeft = 4;
    constexpr std::size_t kRight = 6;
    const auto fit_left = deterministic_vector(kVTileAux * kLeft * kObs, 0.35, 13);
    const auto geminal_coulomb = deterministic_vector(kLeft * kRight, 0.25, 17);
    const auto geminal_obs = deterministic_vector(kObs * kObs, 0.3, 19);
    const auto raw_right = deterministic_vector(kVTileAux * kRight * kObs, 0.4, 21);
    const auto bar_v = deterministic_vector(kLeft * kRight, 0.5, 25);
    test_ccsd_v_tile_cpu(kObs, kVTileAux, kLeft, kRight, fit_left, geminal_coulomb, geminal_obs,
                         raw_right, bar_v);

    test_tplus_cpu();

    const std::vector<double> weights{1.0, 0.85, 1.0, -0.85};
    const std::vector<double> energies{-76.342, -76.289, -76.351, -76.294};
    constexpr std::size_t kCoords = 9;
    const auto forces = deterministic_vector(weights.size() * kCoords, 0.2, 53);
    // Correctly rounded exact dot of the binary64 inputs above. A naive
    // left-to-right sum is one ULP away, larger than the 1e-14 gate.
    test_focal_combine_cpu(weights, energies, forces, kCoords, -152.68875);
    test_focal_combine_cpu({1.0, 1.0, -1.0}, {0x1p54, 1.0, 0x1p54}, {0., 0., 0.}, 1, 1.0);

    std::cout << "[PASS] CPU F12 native runtime (CABS singles + VJP, Dunlap DF, CCSD-F12 V tile "
                 "+ VJP, (T+), focal combine)\n";

#if GENERATIVEQC_HAS_CUDA
    int device_count = 0;
    const cudaError_t dev_status = cudaGetDeviceCount(&device_count);
    if (dev_status == cudaSuccess && device_count > 0) {
      cudaDeviceProp prop{};
      require(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "cudaGetDeviceProperties");
      test_f12_finite_retry();
      std::cout << "[PASS] F12 rejected precision trial and finite retry\n";
      test_f12_rhf_auxiliary_cuts();
      std::cout << "[PASS] RHF auxiliary cuts FP32/FP64 ordered products and finite retry\n";
      cublasHandle_t handle = nullptr;
      cudaStream_t stream = nullptr;
      require(cublasCreate(&handle) == CUBLAS_STATUS_SUCCESS, "cublasCreate");
      require(cudaStreamCreate(&stream) == cudaSuccess, "cudaStreamCreate");
      require(cublasSetStream(handle, stream) == CUBLAS_STATUS_SUCCESS, "cublasSetStream");

      double worst_parity = 0.0;
      try {
        for (const auto& stiff_fock : kStiffSinglesFocks) {
          for (bool compute_vjp : {false, true}) {
            check_refined_cabs_singles(
                stiff_fock, generativeqc::f12::solve_cabs_singles_cuda(1, 2, stiff_fock, handle,
                                                                       stream, compute_vjp));
          }
        }
        const auto cpu_cabs = generativeqc::f12::solve_cabs_singles_cpu(kOcc, kRi, fock, true);
        const auto gpu_cabs =
            generativeqc::f12::solve_cabs_singles_cuda(kOcc, kRi, fock, handle, stream, true);
        worst_parity = std::max(worst_parity,
                                finite_abs_diff(cpu_cabs.energy, gpu_cabs.energy, "cabs.energy"));
        worst_parity =
            std::max(worst_parity, max_abs_diff(cpu_cabs.amplitudes, gpu_cabs.amplitudes));
        worst_parity = std::max(worst_parity, max_abs_diff(cpu_cabs.residual, gpu_cabs.residual));
        worst_parity =
            std::max(worst_parity, max_abs_diff(cpu_cabs.bar_fock_sym, gpu_cabs.bar_fock_sym));

        const auto cpu_df = generativeqc::f12::evaluate_coulomb_fit_response_cpu(
            kAux, kPairs, fit_bar, whitener, three_center);
        const auto gpu_df = generativeqc::f12::evaluate_coulomb_fit_response_cuda(
            kAux, kPairs, fit_bar, whitener, three_center, handle, stream);
        worst_parity = std::max(worst_parity, max_abs_diff(cpu_df.fit, gpu_df.fit));
        worst_parity = std::max(worst_parity, max_abs_diff(cpu_df.metric_bar, gpu_df.metric_bar));
        worst_parity =
            std::max(worst_parity, max_abs_diff(cpu_df.three_center_bar, gpu_df.three_center_bar));

        const auto cpu_v = generativeqc::f12::evaluate_ccsd_f12_v_tile_cpu(
            kObs, kVTileAux, kLeft, kRight, fit_left, geminal_coulomb, geminal_obs, raw_right);
        const auto gpu_v = generativeqc::f12::evaluate_ccsd_f12_v_tile_cuda(
            kObs, kVTileAux, kLeft, kRight, fit_left, geminal_coulomb, geminal_obs, raw_right,
            handle, stream);
        worst_parity = std::max(worst_parity, max_abs_diff(cpu_v.v, gpu_v.v));

        const auto cpu_vjp = generativeqc::f12::pullback_ccsd_f12_v_tile_cpu(
            kObs, kVTileAux, kLeft, kRight, bar_v, fit_left, geminal_obs, raw_right);
        const auto gpu_vjp = generativeqc::f12::pullback_ccsd_f12_v_tile_cuda(
            kObs, kVTileAux, kLeft, kRight, bar_v, fit_left, geminal_obs, raw_right, handle,
            stream);
        worst_parity =
            std::max(worst_parity, max_abs_diff(cpu_vjp.bar_fit_left, gpu_vjp.bar_fit_left));
        worst_parity = std::max(
            worst_parity, max_abs_diff(cpu_vjp.bar_geminal_coulomb, gpu_vjp.bar_geminal_coulomb));
        worst_parity =
            std::max(worst_parity, max_abs_diff(cpu_vjp.bar_geminal_obs, gpu_vjp.bar_geminal_obs));
        worst_parity = std::max(worst_parity, max_abs_diff(cpu_vjp.bar_raw_coulomb_right,
                                                           gpu_vjp.bar_raw_coulomb_right));

        const std::vector<double> t_mp2{-0.215, 0.0, -0.064};
        const std::vector<double> t_f12{-0.052, -0.019, -0.013};
        const std::vector<double> t_tri{-0.011, -0.004, -0.003};
        const std::vector<std::uint8_t> t_inactive{0, 1, 0};
        const auto cpu_tp = generativeqc::f12::evaluate_tplus_cpu(t_mp2, t_f12, t_tri, t_inactive);
        const auto gpu_tp =
            generativeqc::f12::evaluate_tplus_cuda(t_mp2, t_f12, t_tri, handle, stream, t_inactive);
        worst_parity =
            std::max(worst_parity, finite_abs_diff(cpu_tp.energy, gpu_tp.energy, "tplus.energy"));
        worst_parity =
            std::max(worst_parity, max_abs_diff(cpu_tp.mp2_cotangent, gpu_tp.mp2_cotangent));
        worst_parity =
            std::max(worst_parity, max_abs_diff(cpu_tp.f12_cotangent, gpu_tp.f12_cotangent));
        worst_parity = std::max(worst_parity,
                                max_abs_diff(cpu_tp.triples_cotangent, gpu_tp.triples_cotangent));

        // Verify extreme scale invariance on GPU as well.
        for (double scale : {1e-180, 1e180}) {
          const std::vector<double> s_mp2{-2.0 * scale, -3.0 * scale};
          const std::vector<double> s_f12{-0.5 * scale, -0.75 * scale};
          const std::vector<double> s_tri{-0.1, -0.2};
          const auto gpu_scaled =
              generativeqc::f12::evaluate_tplus_cuda(s_mp2, s_f12, s_tri, handle, stream);
          worst_parity = std::max(
              worst_parity, finite_abs_diff(gpu_scaled.energy, -0.375, "tplus_scaled.energy"));
        }

        const auto cpu_fc =
            generativeqc::f12::combine_focal_components_cpu(weights, energies, forces, kCoords);
        const auto gpu_fc = generativeqc::f12::combine_focal_components_cuda(
            weights, energies, forces, kCoords, handle, stream);
        worst_parity = std::max(
            worst_parity,
            finite_abs_diff(cpu_fc.total_energy, gpu_fc.total_energy, "focal.total_energy"));
        worst_parity = std::max(worst_parity, max_abs_diff(cpu_fc.total_force, gpu_fc.total_force));

        // Verify sticky DeviceNonfinite flag-and-clear contract on both runtime and CCSD streams:
        // finite inputs that overflow on device must throw DeviceNonfinite AND leave the stream /
        // engine unpoisoned for consecutive valid evaluations.
        {
          bool caught_runtime_nf = false;
          try {
            const std::vector<double> ov_w{1.0, 1.0};
            const std::vector<double> ov_e{1.0e308, 1.0e308};
            const std::vector<double> ov_f{0.0, 0.0};
            static_cast<void>(generativeqc::f12::combine_focal_components_cuda(ov_w, ov_e, ov_f, 1,
                                                                               handle, stream));
          } catch (const generativeqc::f12::detail::DeviceNonfinite&) {
            caught_runtime_nf = true;
          }
          require(caught_runtime_nf,
                  "combine_focal_components_cuda overflow must throw DeviceNonfinite");
          const auto gpu_fc_after = generativeqc::f12::combine_focal_components_cuda(
              weights, energies, forces, kCoords, handle, stream);
          require(finite_abs_diff(cpu_fc.total_energy, gpu_fc_after.total_energy,
                                  "focal_after_nf") < 1e-12,
                  "runtime stream must recover cleanly after DeviceNonfinite");
        }
        {
          const std::vector<double> foo{-0.5}, fov{0.0}, fvv{0.5};
          const std::vector<double> zero1{0.0}, ovov{0.1}, b_oo{0.1}, b_ov{0.1}, b_vv{0.1};
          generativeqc::f12::detail::RccsdDfIntegralsView view{};
          view.n_occ = 1;
          view.n_vir = 1;
          view.n_aux = 1;
          view.foo = foo;
          view.fov = fov;
          view.fvv = fvv;
          view.oooo = zero1;
          view.oovv = ovov;
          view.ovoo = zero1;
          view.ovov = ovov;
          view.ovvo = ovov;
          view.b_oo = b_oo;
          view.b_ov = b_ov;
          view.b_vv = b_vv;
          generativeqc::f12::detail::RhfCcsdCudaEngine engine(0, view);
          double e_cc = 0.0;
          std::vector<double> r1, r2;
          std::size_t work = 0;
          bool caught_ccsd_nf = false;
          try {
            const std::vector<double> bad_t1{1.0e200};
            const std::vector<double> bad_t2{1.0e200};
            engine.eval_residuals(bad_t1, bad_t2, e_cc, r1, r2, work);
          } catch (const generativeqc::f12::detail::DeviceNonfinite&) {
            caught_ccsd_nf = true;
          }
          require(caught_ccsd_nf,
                  "RhfCcsdCudaEngine::eval_residuals overflow must throw DeviceNonfinite");
          const std::vector<double> ok_t1{0.01};
          const std::vector<double> ok_t2{-0.02};
          engine.eval_residuals(ok_t1, ok_t2, e_cc, r1, r2, work);
          require(std::isfinite(e_cc) && r1.size() == 1 && std::isfinite(r1[0]) && r2.size() == 1 &&
                      std::isfinite(r2[0]),
                  "RhfCcsdCudaEngine must clear sticky nonfinite flag for consecutive evaluation");
        }
      } catch (...) {
        cudaStreamDestroy(stream);
        cublasDestroy(handle);
        throw;
      }
      cudaStreamDestroy(stream);
      cublasDestroy(handle);
      require(worst_parity < 1e-12,
              "CUDA vs CPU parity exceeded 1e-12: " + std::to_string(worst_parity));
      std::cout << "[PASS] CUDA F12 native runtime parity on " << prop.name
                << " (max_abs_diff=" << worst_parity << ")\n";
    } else {
      std::cout << "[SKIP] CUDA F12 runtime parity (no CUDA device visible)\n";
    }
#endif
    return 0;
  } catch (const std::exception& exc) {
    std::cerr << exc.what() << "\n";
    return 1;
  }
}
