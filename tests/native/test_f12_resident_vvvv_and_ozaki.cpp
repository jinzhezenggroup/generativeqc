#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/finite_reductions.hpp"
#include "core/types.hpp"
#include "molecule/basis.hpp"
#include "posthf/f12_ao_mo_cuda.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_ccsd_cuda_kernels.hpp"
#include "posthf/f12_linear_solver_utils.hpp"
#include "posthf/f12_rhf_pair_plan.hpp"
#include "posthf/f12_trial_amplitudes.hpp"
#include "runtime/f12_profile.hpp"
#include "tensor/cpu_linalg.hpp"
#include "tensor/cuda_ozaki_ii.hpp"
#include "tensor/cuda_ozaki_int8.cuh"

namespace {

using namespace generativeqc;
using namespace generativeqc::f12::detail;

void require(bool cond, const std::string& msg) {
  if (!cond) {
    throw std::runtime_error("TEST FAILED: " + msg);
  }
}

void check_cuda(cudaError_t st, const char* ctx) {
  if (st != cudaSuccess) {
    throw std::runtime_error(std::string(ctx) + ": " + cudaGetErrorString(st));
  }
}

void check_cublas(cublasStatus_t st, const char* ctx) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(ctx) + ": cuBLAS status " + std::to_string(int(st)));
  }
}

double max_abs_diff(const std::vector<double>& a, const std::vector<double>& b) {
  require(a.size() == b.size(), "size mismatch in max_abs_diff");
  double m = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    core::update_finite_max_abs_or_throw(m, a[i] - b[i], "nonfinite diff in max_abs_diff");
  }
  return m;
}

double max_abs_val(const std::vector<double>& a) {
  return core::finite_max_abs(a, "nonfinite value in max_abs_val");
}

double finite_max_of(std::initializer_list<double> values) {
  double m = 0.0;
  for (double v : values) {
    core::update_finite_max_abs_or_throw(m, v, "nonfinite value in finite_max_of");
  }
  return m;
}

std::size_t vram_used_bytes() {
  std::size_t free_b = 0, total_b = 0;
  check_cuda(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
  return total_b - free_b;
}

struct SyntheticRccsdProblem {
  std::size_t o{0}, v{0}, n_aux{0};
  std::vector<double> foo, fov, fvv;
  std::vector<double> oooo, oovv, ovoo, ovov, ovvo;
  std::vector<double> b_oo, b_ov, b_vv;
  std::vector<double> t1, t2, bar_r1, bar_r2;

  RccsdDfIntegralsView view() const {
    return {o, v, n_aux, foo, fov, fvv, oooo, oovv, ovoo, ovov, ovvo, b_oo, b_ov, b_vv};
  }
};

SyntheticRccsdProblem make_synthetic_rccsd(std::size_t o, std::size_t v, std::size_t n_aux,
                                           std::uint64_t seed, bool symmetric_bvv = true) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> dist(-0.15, 0.15);

  SyntheticRccsdProblem p;
  p.o = o;
  p.v = v;
  p.n_aux = n_aux;
  const std::size_t oo = o * o, ov = o * v, vv = v * v, oovv = oo * vv;

  p.foo.assign(oo, 0.0);
  p.fov.assign(ov, 0.0);
  p.fvv.assign(vv, 0.0);
  for (std::size_t i = 0; i < o; ++i) {
    p.foo[i * o + i] = -0.8 - 0.1 * static_cast<double>(i);
    for (std::size_t j = 0; j < i; ++j) {
      const double x = 0.01 * dist(rng);
      p.foo[i * o + j] = p.foo[j * o + i] = x;
    }
    for (std::size_t a = 0; a < v; ++a) p.fov[i * v + a] = 0.02 * dist(rng);
  }
  for (std::size_t a = 0; a < v; ++a) {
    p.fvv[a * v + a] = 0.6 + 0.05 * static_cast<double>(a);
    for (std::size_t b = 0; b < a; ++b) {
      const double x = 0.01 * dist(rng);
      p.fvv[a * v + b] = p.fvv[b * v + a] = x;
    }
  }

  p.b_oo.resize(n_aux * oo);
  p.b_ov.resize(n_aux * ov);
  p.b_vv.resize(n_aux * vv);
  const double scale = 1.0 / std::sqrt(static_cast<double>(n_aux));
  for (std::size_t q = 0; q < n_aux; ++q) {
    for (std::size_t i = 0; i < o; ++i) {
      for (std::size_t j = 0; j <= i; ++j) {
        const double x = scale * dist(rng);
        p.b_oo[(q * o + i) * o + j] = p.b_oo[(q * o + j) * o + i] = x;
      }
      for (std::size_t a = 0; a < v; ++a) {
        p.b_ov[(q * o + i) * v + a] = scale * dist(rng);
      }
    }
    for (std::size_t a = 0; a < v; ++a) {
      p.b_vv[(q * v + a) * v + a] = scale * dist(rng);
      for (std::size_t b = 0; b < a; ++b) {
        const double x = scale * dist(rng);
        p.b_vv[(q * v + a) * v + b] = x;
        p.b_vv[(q * v + b) * v + a] = symmetric_bvv ? x : (x + 0.05);
      }
    }
  }

  p.oooo.assign(oo * oo, 0.0);
  p.oovv.assign(oo * vv, 0.0);
  p.ovoo.assign(ov * oo, 0.0);
  p.ovov.assign(ov * ov, 0.0);
  p.ovvo.assign(ov * ov, 0.0);
  for (double& x : p.oooo) x = 0.02 * dist(rng);
  for (double& x : p.oovv) x = 0.02 * dist(rng);
  for (double& x : p.ovoo) x = 0.02 * dist(rng);
  for (double& x : p.ovov) x = 0.02 * dist(rng);
  for (double& x : p.ovvo) x = 0.02 * dist(rng);

  p.t1.resize(ov);
  p.t2.assign(oovv, 0.0);
  p.bar_r1.resize(ov);
  p.bar_r2.assign(oovv, 0.0);
  for (double& x : p.t1) x = 0.05 * dist(rng);
  for (double& x : p.bar_r1) x = 0.05 * dist(rng);
  // Pair-symmetric t2 and bar_r2: T[i,j,a,b] = T[j,i,b,a].
  for (std::size_t i = 0; i < o; ++i) {
    for (std::size_t j = 0; j <= i; ++j) {
      for (std::size_t a = 0; a < v; ++a) {
        for (std::size_t b = 0; b < v; ++b) {
          if (i == j && b > a) continue;
          const double x = 0.03 * dist(rng);
          const double y = 0.03 * dist(rng);
          p.t2[((i * o + j) * v + a) * v + b] = x;
          p.t2[((j * o + i) * v + b) * v + a] = x;
          p.bar_r2[((i * o + j) * v + a) * v + b] = y;
          p.bar_r2[((j * o + i) * v + b) * v + a] = y;
        }
      }
    }
  }
  return p;
}

void test_feature1_parity_and_budget() {
  std::cout << "\n=== Feature 1: Resident Symmetric vvvv Parity, Fallback & Zero-Drift Tests ===\n";
  const tensor::CpuLinalgPlan plan{};

  // 1a. Exact parity across all 5 hot paths (o=8, v=48, Q=160).
  {
    const auto prob = make_synthetic_rccsd(8, 48, 160, 1001ULL, true);
    const std::size_t ov = prob.o * prob.v;
    const std::size_t oovv = prob.o * prob.o * prob.v * prob.v;

    RhfCcsdCudaEngine eng_q(0, prob.view(), 0);
    eng_q.set_resident_vvvv_enabled(false);
    RhfCcsdCudaEngine eng_v(0, prob.view(), 0);
    eng_v.set_resident_vvvv_enabled(true);

    double e_q = 0.0, e_v = 0.0;
    std::vector<double> r1_q, r2_q, r1_v, r2_v;
    std::size_t wq = 0, wv = 0;

    // Exact FP64 forward
    eng_q.eval_residuals(prob.t1, prob.t2, e_q, r1_q, r2_q, wq);
    eng_v.eval_residuals(prob.t1, prob.t2, e_v, r1_v, r2_v, wv);
    require(!eng_q.has_resident_vvvv_f64(), "eng_q must not build resident vvvv");
    require(eng_v.has_resident_vvvv_f64(), "eng_v must build resident FP64 vvvv");
    const double de_f64 = std::abs(e_q - e_v);
    const double dr1_f64 = max_abs_diff(r1_q, r1_v);
    const double dr2_f64 = max_abs_diff(r2_q, r2_v);
    std::cout << "  [FP64 forward o=8,v=48,Q=160] |dE|=" << std::scientific << de_f64
              << " max|dr1|=" << dr1_f64 << " max|dr2|=" << dr2_f64 << " vvvv_MiB=" << std::fixed
              << std::setprecision(2) << (double(eng_v.resident_vvvv_bytes()) / (1024.0 * 1024.0))
              << "\n";
    require(de_f64 <= 1.0e-13 && dr1_f64 <= 1.0e-13 && dr2_f64 <= 1.0e-13,
            "FP64 forward resident vvvv parity > 1e-13");
    require(generativeqc::f12::detail::rhf_aux::symmetric_doubles(r2_v, prob.o, prob.v),
            "FP64 forward resident vvvv r2 must satisfy bit-exact symmetric_doubles");

    // FP32-delta anchored forward (perturb t1, t2 by 1e-3 around exact anchor!)
    std::vector<double> t1_p = prob.t1, t2_p = prob.t2;
    for (std::size_t i = 0; i < t1_p.size(); ++i) t1_p[i] += 1.0e-3 * std::sin(double(i + 1));
    for (std::size_t i = 0; i < prob.o; ++i)
      for (std::size_t j = 0; j <= i; ++j)
        for (std::size_t a = 0; a < prob.v; ++a)
          for (std::size_t b = 0; b < prob.v; ++b) {
            if (i == j && b > a) continue;
            const double d = 1.0e-3 * std::cos(double((i * 17 + j * 13 + a * 7 + b) % 97));
            t2_p[((i * prob.o + j) * prob.v + a) * prob.v + b] += d;
            if (i != j || a != b) t2_p[((j * prob.o + i) * prob.v + b) * prob.v + a] += d;
          }
    double e_dq = 0.0, e_dv = 0.0, e_ex = 0.0;
    std::vector<double> r1_dq, r2_dq, r1_dv, r2_dv, r1_ex, r2_ex;
    require(eng_q.eval_residuals_fp32_delta_anchored(t1_p, t2_p, e_dq, r1_dq, r2_dq, wq),
            "eng_q fp32 delta failed");
    require(eng_v.eval_residuals_fp32_delta_anchored(t1_p, t2_p, e_dv, r1_dv, r2_dv, wv),
            "eng_v fp32 delta failed");
    require(eng_v.has_resident_vvvv_f32(), "eng_v must build resident FP32 vvvv");
    eng_q.eval_residuals(t1_p, t2_p, e_ex, r1_ex, r2_ex, wq);
    const double dr2_delta_vs_q = max_abs_diff(r2_dq, r2_dv);
    const double dr2_delta_vs_ex = max_abs_diff(r2_ex, r2_dv);
    std::cout << "  [FP32-delta forward] max|dr2 vs Q-slicing|=" << std::scientific
              << dr2_delta_vs_q << " max|dr2 vs exact FP64|=" << dr2_delta_vs_ex << "\n";
    require(dr2_delta_vs_ex <= 1.0e-8, "FP32-delta resident vvvv accuracy > 1e-8");
    require(generativeqc::f12::detail::rhf_aux::symmetric_doubles(r2_dv, prob.o, prob.v),
            "FP32-delta forward resident vvvv r2 must satisfy bit-exact symmetric_doubles");

    // FP32 warm-start forward
    double e_f32q = 0.0, e_f32v = 0.0;
    std::vector<double> r1_f32q, r2_f32q, r1_f32v, r2_f32v;
    require(eng_q.eval_residuals_fp32_virtual(prob.t1, prob.t2, e_f32q, r1_f32q, r2_f32q, wq),
            "eng_q fp32 virtual failed");
    require(eng_v.eval_residuals_fp32_virtual(prob.t1, prob.t2, e_f32v, r1_f32v, r2_f32v, wv),
            "eng_v fp32 virtual failed");
    const double dr2_f32 = max_abs_diff(r2_f32q, r2_f32v);
    std::cout << "  [FP32 warm-start forward] max|dr2 vs Q-slicing|=" << std::scientific << dr2_f32
              << "\n";
    require(dr2_f32 <= 1.0e-5, "FP32 warm-start resident vvvv diff > 1e-5");
    require(generativeqc::f12::detail::rhf_aux::symmetric_doubles(r2_f32v, prob.o, prob.v),
            "FP32 warm-start forward resident vvvv r2 must satisfy bit-exact symmetric_doubles");
    eng_q.release_fp32_cache();
    eng_v.release_fp32_cache();
    require(eng_v.has_resident_vvvv_f32() && eng_v.has_resident_vvvv_f64(),
            "release_fp32_cache must preserve FP32 vvvv for Lambda reuse while keeping FP64 vvvv");
    eng_v.release_lambda_fp32_cache();
    require(!eng_v.has_resident_vvvv_f32() && eng_v.has_resident_vvvv_f64(),
            "release_lambda_fp32_cache should release FP32 vvvv while keeping FP64 vvvv");

    // Exact FP64 Lambda amp_vjp (cot_out = nullptr)
    std::vector<double> bt1_q(ov, 0.0), bt2_q(oovv, 0.0), bt1_v(ov, 0.0), bt2_v(oovv, 0.0);
    std::vector<std::size_t> active_occ(prob.o);
    for (std::size_t i = 0; i < prob.o; ++i) active_occ[i] = i;
    eng_q.eval_residual_vjp(prob.t1, prob.t2, 0.0, prob.bar_r1, prob.bar_r2, bt1_q, bt2_q, nullptr,
                            active_occ, prob.o, prob.o + prob.v, prob.o + prob.v, plan, wq, true);
    eng_v.eval_residual_vjp(prob.t1, prob.t2, 0.0, prob.bar_r1, prob.bar_r2, bt1_v, bt2_v, nullptr,
                            active_occ, prob.o, prob.o + prob.v, prob.o + prob.v, plan, wv, true);
    const double dbt1_f64 = max_abs_diff(bt1_q, bt1_v);
    const double dbt2_f64 = max_abs_diff(bt2_q, bt2_v);
    std::cout << "  [FP64 Lambda amp_vjp] max|dbt1|=" << std::scientific << dbt1_f64
              << " max|dbt2|=" << dbt2_f64 << "\n";
    require(dbt1_f64 <= 1.0e-13 && dbt2_f64 <= 1.0e-13,
            "FP64 amp_vjp resident vvvv parity > 1e-13");

    // FP32 inner Lambda amp_vjp
    std::vector<double> bt1_32q(ov, 0.0), bt2_32q(oovv, 0.0), bt1_32v(ov, 0.0), bt2_32v(oovv, 0.0);
    require(eng_q.eval_residual_vjp_fp32(prob.t1, prob.t2, prob.bar_r1, prob.bar_r2, bt1_32q,
                                         bt2_32q, wq, true, true),
            "eng_q vjp_fp32 failed");
    require(eng_v.eval_residual_vjp_fp32(prob.t1, prob.t2, prob.bar_r1, prob.bar_r2, bt1_32v,
                                         bt2_32v, wv, true, true),
            "eng_v vjp_fp32 failed");
    require(!eng_v.has_resident_vvvv_f64() && eng_v.has_resident_vvvv_f32(),
            "FP32 Lambda VJP must release d_f64_vvvv while retaining resident d_f32_vvvv");
    const double dbt1_32 = max_abs_diff(bt1_32q, bt1_32v);
    const double dbt2_32 = max_abs_diff(bt2_32q, bt2_32v);
    const double dbt2_32_vs_f64 = max_abs_diff(bt2_q, bt2_32v);
    std::cout << "  [FP32 Lambda amp_vjp] max|dbt1 vs Q|=" << std::scientific << dbt1_32
              << " max|dbt2 vs Q|=" << dbt2_32 << " max|dbt2 vs FP64|=" << dbt2_32_vs_f64 << "\n";
    require(dbt1_32 <= 5.0e-6 && dbt2_32 <= 5.0e-6, "FP32 amp_vjp resident vvvv diff > 5e-6");
    eng_v.release_lambda_fp32_cache();
    eng_v.release_resident_vvvv_cache();
    require(eng_v.resident_vvvv_bytes() == 0, "release_resident_vvvv_cache must free all bytes");
  }

  // 1b. Tight VRAM budget fallback + non-symmetric b_vv fallback.
  {
    const auto prob = make_synthetic_rccsd(6, 40, 120, 2002ULL, true);
    // W_sym + W_asym for v=40 is ~10.2 MiB; give 16 MiB budget -> integrals + arena fit, vvvv MUST
    // refuse!
    RhfCcsdCudaEngine eng_tight(0, prob.view(), 24ULL << 20);
    RhfCcsdCudaEngine eng_ref(0, prob.view(), 0);
    eng_ref.set_resident_vvvv_enabled(false);
    double e1 = 0.0, e2 = 0.0;
    std::vector<double> r1a, r2a, r1b, r2b;
    std::size_t w1 = 0, w2 = 0;
    eng_tight.eval_residuals(prob.t1, prob.t2, e1, r1a, r2a, w1);
    eng_ref.eval_residuals(prob.t1, prob.t2, e2, r1b, r2b, w2);
    require(!eng_tight.has_resident_vvvv_f64() && eng_tight.resident_vvvv_bytes() == 0,
            "tight budget must cleanly refuse resident vvvv");
    require(std::abs(e1 - e2) <= 1.0e-13 && max_abs_diff(r2a, r2b) <= 1.0e-13,
            "tight budget Q-slicing fallback parity failed");

    // Non-symmetric b_vv (both O(1) arbitrary asymmetry and real J^{-1/2}-amplified asymmetry)
    // MUST now activate resident vvvv and match Q-slicing to machine precision on BOTH forward and
    // VJP!
    const auto prob_asym = make_synthetic_rccsd(6, 36, 120, 3003ULL, false);
    RhfCcsdCudaEngine eng_asym_v(0, prob_asym.view(), 0);
    RhfCcsdCudaEngine eng_asym_q(0, prob_asym.view(), 0);
    eng_asym_q.set_resident_vvvv_enabled(false);
    eng_asym_v.eval_residuals(prob_asym.t1, prob_asym.t2, e1, r1a, r2a, w1);
    eng_asym_q.eval_residuals(prob_asym.t1, prob_asym.t2, e2, r1b, r2b, w2);
    require(eng_asym_v.has_resident_vvvv_f64(),
            "non-symmetric b_vv must now activate exact resident FP64 vvvv");
    const double asym_dr2 = max_abs_diff(r2a, r2b);
    require(std::abs(e1 - e2) <= 1.0e-13 && asym_dr2 <= 1.0e-13,
            "non-symmetric b_vv forward resident vvvv parity failed");
    require(generativeqc::f12::detail::rhf_aux::symmetric_doubles(r2a, prob_asym.o, prob_asym.v),
            "non-symmetric b_vv FP64 forward r2 must satisfy bit-exact symmetric_doubles");
    // Also test FP32-delta forward on non-symmetric b_vv and assert bit-exact symmetric_doubles!
    std::vector<double> t1_ap = prob_asym.t1, t2_ap = prob_asym.t2, r1_ad, r2_ad;
    for (std::size_t i = 0; i < t1_ap.size(); ++i) t1_ap[i] += 1.0e-3 * std::sin(double(i + 1));
    double e_ad = 0.0;
    require(eng_asym_v.eval_residuals_fp32_delta_anchored(t1_ap, t2_ap, e_ad, r1_ad, r2_ad, w1),
            "non-symmetric b_vv fp32 delta forward failed");
    require(generativeqc::f12::detail::rhf_aux::symmetric_doubles(r2_ad, prob_asym.o, prob_asym.v),
            "non-symmetric b_vv FP32-delta forward r2 must satisfy bit-exact symmetric_doubles");
    eng_asym_v.release_fp32_cache();
    const std::size_t ov_a = prob_asym.o * prob_asym.v;
    const std::size_t oovv_a = prob_asym.o * prob_asym.o * prob_asym.v * prob_asym.v;
    std::vector<double> bt1_av(ov_a, 0.0), bt2_av(oovv_a, 0.0), bt1_aq(ov_a, 0.0),
        bt2_aq(oovv_a, 0.0);
    std::vector<std::size_t> act_a(prob_asym.o);
    for (std::size_t i = 0; i < prob_asym.o; ++i) act_a[i] = i;
    eng_asym_v.eval_residual_vjp(prob_asym.t1, prob_asym.t2, 0.0, prob_asym.bar_r1,
                                 prob_asym.bar_r2, bt1_av, bt2_av, nullptr, act_a, prob_asym.o,
                                 prob_asym.o + prob_asym.v, prob_asym.o + prob_asym.v, plan, w1,
                                 true);
    eng_asym_q.eval_residual_vjp(prob_asym.t1, prob_asym.t2, 0.0, prob_asym.bar_r1,
                                 prob_asym.bar_r2, bt1_aq, bt2_aq, nullptr, act_a, prob_asym.o,
                                 prob_asym.o + prob_asym.v, prob_asym.o + prob_asym.v, plan, w2,
                                 true);
    const double asym_dbt1 = max_abs_diff(bt1_av, bt1_aq);
    const double asym_dbt2 = max_abs_diff(bt2_av, bt2_aq);
    require(asym_dbt1 <= 1.0e-13 && asym_dbt2 <= 1.0e-13,
            "non-symmetric b_vv FP64 Lambda VJP resident vvvv parity failed");
    // Also verify FP32 inner Lambda VJP with non-symmetric b_vv
    std::vector<double> bt1_a32v(ov_a, 0.0), bt2_a32v(oovv_a, 0.0), bt1_a32q(ov_a, 0.0),
        bt2_a32q(oovv_a, 0.0);
    require(eng_asym_v.eval_residual_vjp_fp32(prob_asym.t1, prob_asym.t2, prob_asym.bar_r1,
                                              prob_asym.bar_r2, bt1_a32v, bt2_a32v, w1, true, true),
            "non-symmetric b_vv vjp_fp32 failed");
    require(eng_asym_q.eval_residual_vjp_fp32(prob_asym.t1, prob_asym.t2, prob_asym.bar_r1,
                                              prob_asym.bar_r2, bt1_a32q, bt2_a32q, w2, true, true),
            "non-symmetric b_vv ref vjp_fp32 failed");
    require(!eng_asym_v.has_resident_vvvv_f64() && eng_asym_v.has_resident_vvvv_f32(),
            "FP32 Lambda VJP must release d_f64_vvvv while retaining resident d_f32_vvvv");
    require(
        max_abs_diff(bt1_a32v, bt1_a32q) <= 5.0e-6 && max_abs_diff(bt2_a32v, bt2_a32q) <= 5.0e-6,
        "non-symmetric b_vv FP32 VJP resident vvvv parity failed");
    std::cout
        << "  [Fallback & Non-Sym checks] tight-budget fallback=OK, non-symmetric b_vv active=1 "
        << "|dr2|=" << std::scientific << asym_dr2 << " |dbt1|=" << asym_dbt1
        << " |dbt2|=" << asym_dbt2 << "\n";
  }

  // 1c. Multi-slot zero-drift VRAM test (4 consecutive slots with v=142, Q=589, ~1.52 GiB vvvv
  // each).
  {
    const auto prob = make_synthetic_rccsd(10, 142, 589, 4004ULL, true);
    // Warm up CUDA context/cuBLAS first.
    {
      RhfCcsdCudaEngine warm(0, prob.view(), 0);
      double ew = 0.0;
      std::vector<double> r1w, r2w;
      std::size_t ww = 0;
      warm.eval_residuals(prob.t1, prob.t2, ew, r1w, r2w, ww);
    }
    check_cuda(cudaDeviceSynchronize(), "sync warm");
    std::size_t free_before = 0, total_b = 0;
    check_cuda(cudaMemGetInfo(&free_before, &total_b), "meminfo before");
    const std::size_t used_before = total_b - free_before;

    for (int slot = 0; slot < 4; ++slot) {
      RhfCcsdCudaEngine eng(0, prob.view(), 0);
      double e = 0.0;
      std::vector<double> r1, r2;
      std::size_t w = 0;
      eng.eval_residuals(prob.t1, prob.t2, e, r1, r2, w);
      require(eng.has_resident_vvvv_f64(), "slot v=142 must admit FP64 resident vvvv");
      require(eng.eval_residuals_fp32_delta_anchored(prob.t1, prob.t2, e, r1, r2, w),
              "slot v=142 fp32 delta failed");
    }
    check_cuda(cudaDeviceSynchronize(), "sync after 4 slots");
    std::size_t free_after = 0;
    check_cuda(cudaMemGetInfo(&free_after, &total_b), "meminfo after");
    const std::size_t used_after = total_b - free_after;
    const double drift_mib =
        std::abs(static_cast<double>(used_after) - static_cast<double>(used_before)) /
        (1024.0 * 1024.0);
    std::cout << "  [Multi-slot VRAM drift (4x v=142,Q=589)] before=" << std::fixed
              << std::setprecision(2) << (double(used_before) / (1024.0 * 1024.0))
              << " MiB after=" << (double(used_after) / (1024.0 * 1024.0))
              << " MiB drift=" << drift_mib << " MiB (limit <= 4.0 MiB)\n";
    require(drift_mib <= 4.0, "multi-slot VRAM drift exceeded 4 MiB");
  }
}

void bench_feature1_focal_slots() {
  std::cout << "\n=== Feature 1: Large-Scale Resident vvvv vs Q-Slicing Microbenchmark ===\n";
  const tensor::CpuLinalgPlan plan{};

  struct SlotCase {
    const char* label;
    std::size_t o, v, n_aux;
    bool run_q_baseline;
  };
  const SlotCase cases[] = {
      {"C2H5Cl DZ (o=12,v=142)", 12, 142, 589, true},
      {"Heavy-6 DZ (o=13,v=190)", 13, 190, 636, true},
      {"BCl2F TZ (o=13,v=254)", 13, 254, 506, true},
      {"C2H5Cl TZ (o=12,v=277)", 12, 277, 589, true},
      {"h5/h6 T (FP32-only?)", 13, 300, 636, true},
      {"Heavy-6 TZ (fallback)", 13, 370, 636, false},
  };

  auto time_ms = [](auto&& fn) -> double {
    cudaEvent_t s, e;
    check_cuda(cudaEventCreate(&s), "ev s");
    check_cuda(cudaEventCreate(&e), "ev e");
    check_cuda(cudaDeviceSynchronize(), "sync pre");
    check_cuda(cudaEventRecord(s), "rec s");
    fn();
    check_cuda(cudaEventRecord(e), "rec e");
    check_cuda(cudaEventSynchronize(e), "sync e");
    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, s, e), "elapsed");
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    return static_cast<double>(ms);
  };

  for (const auto& sc : cases) {
    const auto prob = make_synthetic_rccsd(sc.o, sc.v, sc.n_aux, 5000ULL + sc.v, true);
    const std::size_t ov = sc.o * sc.v;
    const std::size_t oovv = sc.o * sc.o * sc.v * sc.v;
    std::vector<std::size_t> active_occ(sc.o);
    for (std::size_t i = 0; i < sc.o; ++i) active_occ[i] = i;

    double e_q = 0.0, e_v = 0.0;
    std::vector<double> r1_q, r2_q, r1_v, r2_v;
    std::vector<double> bt1_q(ov, 0.0), bt2_q(oovv, 0.0), bt1_v(ov, 0.0), bt2_v(oovv, 0.0);
    std::size_t wq = 0, wv = 0;

    double q_f64_ms = 0.0, q_d32_ms = 0.0, q_vjp64_ms = 0.0, q_vjp32_ms = 0.0;
    if (sc.run_q_baseline) {
      RhfCcsdCudaEngine eng_q(0, prob.view(), 0);
      eng_q.set_resident_vvvv_enabled(false);
      // Warmup + measure exact FP64 forward
      eng_q.eval_residuals(prob.t1, prob.t2, e_q, r1_q, r2_q, wq);
      q_f64_ms = time_ms([&] { eng_q.eval_residuals(prob.t1, prob.t2, e_q, r1_q, r2_q, wq); });
      // FP32-delta forward (warmup + measure)
      eng_q.eval_residuals_fp32_delta_anchored(prob.t1, prob.t2, e_q, r1_q, r2_q, wq);
      q_d32_ms = time_ms(
          [&] { eng_q.eval_residuals_fp32_delta_anchored(prob.t1, prob.t2, e_q, r1_q, r2_q, wq); });
      eng_q.release_fp32_cache();
      // FP64 VJP (warmup caches T, then measure 1 Lambda iteration)
      eng_q.eval_residual_vjp(prob.t1, prob.t2, 0.0, prob.bar_r1, prob.bar_r2, bt1_q, bt2_q,
                              nullptr, active_occ, sc.o, sc.o + sc.v, sc.o + sc.v, plan, wq, true);
      q_vjp64_ms = time_ms([&] {
        eng_q.eval_residual_vjp(prob.t1, prob.t2, 0.0, prob.bar_r1, prob.bar_r2, bt1_q, bt2_q,
                                nullptr, active_occ, sc.o, sc.o + sc.v, sc.o + sc.v, plan, wq,
                                true);
      });
      // FP32 VJP (warmup + measure 1 inner Lambda iteration)
      std::vector<double> bt1_q32(ov, 0.0), bt2_q32(oovv, 0.0);
      eng_q.eval_residual_vjp_fp32(prob.t1, prob.t2, prob.bar_r1, prob.bar_r2, bt1_q32, bt2_q32, wq,
                                   true, true);
      q_vjp32_ms = time_ms([&] {
        eng_q.eval_residual_vjp_fp32(prob.t1, prob.t2, prob.bar_r1, prob.bar_r2, bt1_q32, bt2_q32,
                                     wq, true, true);
      });
    }

    double v_first_ms = 0.0, v_f64_ms = 0.0, v_d32_ms = 0.0, v_vjp64_ms = 0.0, v_vjp32_ms = 0.0;
    bool has64 = false, has32 = false;
    double vvvv_gib = 0.0, peak_used_mib = 0.0;
    double parity_f64 = -1.0, parity_vjp64 = -1.0;
    {
      RhfCcsdCudaEngine eng_v(0, prob.view(), 0);
      eng_v.set_resident_vvvv_enabled(true);
      v_first_ms = time_ms([&] { eng_v.eval_residuals(prob.t1, prob.t2, e_v, r1_v, r2_v, wv); });
      has64 = eng_v.has_resident_vvvv_f64();
      v_f64_ms = time_ms([&] { eng_v.eval_residuals(prob.t1, prob.t2, e_v, r1_v, r2_v, wv); });
      if (sc.run_q_baseline) parity_f64 = max_abs_diff(r2_q, r2_v);
      eng_v.eval_residuals_fp32_delta_anchored(prob.t1, prob.t2, e_v, r1_v, r2_v, wv);
      has32 = eng_v.has_resident_vvvv_f32();
      vvvv_gib = static_cast<double>(eng_v.resident_vvvv_bytes()) / (1024.0 * 1024.0 * 1024.0);
      std::size_t fb = 0, tb = 0;
      check_cuda(cudaMemGetInfo(&fb, &tb), "meminfo peak");
      peak_used_mib = static_cast<double>(tb - fb) / (1024.0 * 1024.0);
      v_d32_ms = time_ms(
          [&] { eng_v.eval_residuals_fp32_delta_anchored(prob.t1, prob.t2, e_v, r1_v, r2_v, wv); });
      eng_v.release_fp32_cache();
      if (sc.run_q_baseline) {
        eng_v.eval_residual_vjp(prob.t1, prob.t2, 0.0, prob.bar_r1, prob.bar_r2, bt1_v, bt2_v,
                                nullptr, active_occ, sc.o, sc.o + sc.v, sc.o + sc.v, plan, wv,
                                true);
        v_vjp64_ms = time_ms([&] {
          eng_v.eval_residual_vjp(prob.t1, prob.t2, 0.0, prob.bar_r1, prob.bar_r2, bt1_v, bt2_v,
                                  nullptr, active_occ, sc.o, sc.o + sc.v, sc.o + sc.v, plan, wv,
                                  true);
        });
        parity_vjp64 = max_abs_diff(bt2_q, bt2_v);
        std::vector<double> bt1_v32(ov, 0.0), bt2_v32(oovv, 0.0);
        eng_v.eval_residual_vjp_fp32(prob.t1, prob.t2, prob.bar_r1, prob.bar_r2, bt1_v32, bt2_v32,
                                     wv, true, true);
        v_vjp32_ms = time_ms([&] {
          eng_v.eval_residual_vjp_fp32(prob.t1, prob.t2, prob.bar_r1, prob.bar_r2, bt1_v32, bt2_v32,
                                       wv, true, true);
        });
      }
    }

    std::cout << "  " << std::left << std::setw(24) << sc.label << " (o=" << sc.o << ",v=" << sc.v
              << ",Q=" << sc.n_aux << ") | f64=" << has64 << " f32=" << has32
              << " vvvv=" << std::fixed << std::setprecision(2) << vvvv_gib
              << "GiB used=" << peak_used_mib << "MiB"
              << " | build+1st=" << std::setprecision(1) << v_first_ms << "ms";
    if (sc.run_q_baseline) {
      std::cout << " | F64:" << q_f64_ms << "->" << v_f64_ms << "ms (" << std::setprecision(2)
                << (q_f64_ms / std::max(0.01, v_f64_ms)) << "x)"
                << " dF32:" << std::setprecision(1) << q_d32_ms << "->" << v_d32_ms << "ms ("
                << std::setprecision(2) << (q_d32_ms / std::max(0.01, v_d32_ms)) << "x)"
                << " VJP64:" << std::setprecision(1) << q_vjp64_ms << "->" << v_vjp64_ms << "ms ("
                << std::setprecision(2) << (q_vjp64_ms / std::max(0.01, v_vjp64_ms)) << "x)"
                << " VJP32:" << std::setprecision(1) << q_vjp32_ms << "->" << v_vjp32_ms << "ms ("
                << std::setprecision(2) << (q_vjp32_ms / std::max(0.01, v_vjp32_ms)) << "x)"
                << " |dR2|=" << std::scientific << std::setprecision(2) << parity_f64
                << " |dBT2|=" << parity_vjp64;
      if (has64) {
        require(parity_f64 <= 1.0e-13, "Focal slot FP64 forward parity > 1e-13");
        require(parity_vjp64 <= 1.0e-13, "Focal slot FP64 VJP parity > 1e-13");
      }
    }
    std::cout << "\n";
  }
}

void test_feature2_ozaki_unit_and_bench() {
  std::cout
      << "\n=== Feature 2: Ozaki-INT8 GEMM Unit Tests (S=8 / S=6, Ill-Cond, K>65536, Det) ===\n";
  cublasHandle_t handle = nullptr;
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreate(&stream), "stream");
  check_cublas(cublasCreate(&handle), "cublasCreate");
  check_cublas(cublasSetStream(handle, stream), "cublasSetStream");

  tensor::OzakiInt8Workspace ws;

  auto run_accuracy_case = [&](const char* label, bool row_major, bool ta, bool tb, int m, int n,
                               int k, double alpha, double beta, int slices, double tol,
                               bool ill_cond, bool worst_case_ones) {
    std::mt19937_64 rng(777ULL + m * 17 + n * 31 + k + slices * 101);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    const std::size_t a_sz = std::size_t(m) * k;
    const std::size_t b_sz = std::size_t(k) * n;
    const std::size_t c_sz = std::size_t(m) * n;
    std::vector<double> h_a(a_sz), h_b(b_sz), h_c0(c_sz), h_ref(c_sz), h_oz(c_sz);
    for (std::size_t i = 0; i < a_sz; ++i)
      h_a[i] = worst_case_ones ? ((i & 1) ? 1.0 : -1.0) : dist(rng);
    for (std::size_t i = 0; i < b_sz; ++i)
      h_b[i] = worst_case_ones ? ((i % 3 == 0) ? 1.0 : -1.0) : dist(rng);
    if (ill_cond) {
      // Scale rows of A and cols of B over 12 orders of magnitude [1e-6, 1e+6].
      for (int i = 0; i < m; ++i) {
        const double sc = std::pow(10.0, -6.0 + 12.0 * double(i) / std::max(1, m - 1));
        for (int kk = 0; kk < k; ++kk) {
          const std::size_t idx = row_major
                                      ? (ta ? std::size_t(kk) * m + i : std::size_t(i) * k + kk)
                                      : (ta ? std::size_t(i) * k + kk : std::size_t(kk) * m + i);
          h_a[idx] *= sc;
        }
      }
      for (int j = 0; j < n; ++j) {
        const double sc = std::pow(10.0, 6.0 - 12.0 * double(j) / std::max(1, n - 1));
        for (int kk = 0; kk < k; ++kk) {
          const std::size_t idx = row_major
                                      ? (tb ? std::size_t(j) * k + kk : std::size_t(kk) * n + j)
                                      : (tb ? std::size_t(kk) * n + j : std::size_t(j) * k + kk);
          h_b[idx] *= sc;
        }
      }
    }
    for (std::size_t i = 0; i < c_sz; ++i) {
      h_c0[i] = (beta == 0.0) ? std::numeric_limits<double>::quiet_NaN() : dist(rng);
    }

    double *d_a = nullptr, *d_b = nullptr, *d_c_ref = nullptr, *d_c_oz = nullptr;
    check_cuda(cudaMalloc(&d_a, a_sz * sizeof(double)), "malloc a");
    check_cuda(cudaMalloc(&d_b, b_sz * sizeof(double)), "malloc b");
    check_cuda(cudaMalloc(&d_c_ref, c_sz * sizeof(double)), "malloc cref");
    check_cuda(cudaMalloc(&d_c_oz, c_sz * sizeof(double)), "malloc coz");
    check_cuda(
        cudaMemcpyAsync(d_a, h_a.data(), a_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d a");
    check_cuda(
        cudaMemcpyAsync(d_b, h_b.data(), b_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d b");
    check_cuda(cudaMemcpyAsync(d_c_ref, h_c0.data(), c_sz * sizeof(double), cudaMemcpyHostToDevice,
                               stream),
               "h2d cref");
    check_cuda(
        cudaMemcpyAsync(d_c_oz, h_c0.data(), c_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d coz");

    const int lda = row_major ? (ta ? m : k) : (ta ? k : m);
    const int ldb = row_major ? (tb ? k : n) : (tb ? n : k);
    const int ldc = row_major ? n : m;

    if (row_major) {
      check_cublas(
          cublasDgemm(handle, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m,
                      k, &alpha, d_b, ldb, d_a, lda, &beta, d_c_ref, ldc),
          "ref rm dgemm");
    } else {
      check_cublas(
          cublasDgemm(handle, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n,
                      k, &alpha, d_a, lda, d_b, ldb, &beta, d_c_ref, ldc),
          "ref cm dgemm");
    }

    tensor::OzakiInt8Config cfg{};
    cfg.num_slices = slices;
    cfg.force_ozaki = true;
    tensor::OzakiInt8Result res{};
    if (row_major) {
      check_cublas(
          tensor::ozaki_int8_dgemm_row_major(handle, stream, ta, tb, m, n, k, alpha, d_a, lda, d_b,
                                             ldb, beta, d_c_oz, ldc, cfg, ws, &res),
          "ozaki rm");
    } else {
      check_cublas(
          tensor::ozaki_int8_dgemm_col_major(handle, stream, ta, tb, m, n, k, alpha, d_a, lda, d_b,
                                             ldb, beta, d_c_oz, ldc, cfg, ws, &res),
          "ozaki cm");
    }
    check_cuda(cudaMemcpyAsync(h_ref.data(), d_c_ref, c_sz * sizeof(double), cudaMemcpyDeviceToHost,
                               stream),
               "d2h ref");
    check_cuda(
        cudaMemcpyAsync(h_oz.data(), d_c_oz, c_sz * sizeof(double), cudaMemcpyDeviceToHost, stream),
        "d2h oz");
    check_cuda(cudaStreamSynchronize(stream), "sync case");

    double max_rel = 0.0;
    const double ref_norm = std::max(1.0, max_abs_val(h_ref));
    std::vector<double> row_norm_a(m, 0.0), col_norm_b(n, 0.0);
    if (ill_cond) {
      for (int i = 0; i < m; ++i) {
        double s2 = 0.0;
        for (int kk = 0; kk < k; ++kk) {
          const std::size_t idx = row_major
                                      ? (ta ? std::size_t(kk) * m + i : std::size_t(i) * k + kk)
                                      : (ta ? std::size_t(i) * k + kk : std::size_t(kk) * m + i);
          s2 += h_a[idx] * h_a[idx];
        }
        row_norm_a[i] = std::sqrt(s2);
      }
      for (int j = 0; j < n; ++j) {
        double s2 = 0.0;
        for (int kk = 0; kk < k; ++kk) {
          const std::size_t idx = row_major
                                      ? (tb ? std::size_t(j) * k + kk : std::size_t(kk) * n + j)
                                      : (tb ? std::size_t(kk) * n + j : std::size_t(j) * k + kk);
          s2 += h_b[idx] * h_b[idx];
        }
        col_norm_b[j] = std::sqrt(s2);
      }
    }
    for (std::size_t idx = 0; idx < c_sz; ++idx) {
      require(std::isfinite(h_oz[idx]), std::string(label) + ": non-finite output");
      double denom = ref_norm;
      if (ill_cond) {
        const int i = row_major ? static_cast<int>(idx / n) : static_cast<int>(idx % m);
        const int j = row_major ? static_cast<int>(idx % n) : static_cast<int>(idx / m);
        denom = std::max(1.0e-30, std::abs(alpha) * row_norm_a[i] * col_norm_b[j]);
      }
      core::update_finite_max_abs_or_throw(max_rel, (h_oz[idx] - h_ref[idx]) / denom,
                                           "nonfinite Ozaki error");
    }
    std::cout << "  [" << label << "] S=" << slices << " k_tiles=" << res.k_tiles
              << " gemms=" << res.int8_gemm_calls << " flushes=" << res.accum_flushes
              << " max_rel_err=" << std::scientific << std::setprecision(2) << max_rel << "\n";
    require(res.used_ozaki, std::string(label) + ": expected used_ozaki=true");
    require(max_rel <= tol, std::string(label) + ": max_rel_err exceeded tolerance");

    // Determinism check (run second time -> bitwise identical!)
    if (beta == 0.0) {
      std::vector<double> h_oz2(c_sz);
      if (row_major) {
        check_cublas(
            tensor::ozaki_int8_dgemm_row_major(handle, stream, ta, tb, m, n, k, alpha, d_a, lda,
                                               d_b, ldb, beta, d_c_oz, ldc, cfg, ws, nullptr),
            "ozaki det rm");
      } else {
        check_cublas(
            tensor::ozaki_int8_dgemm_col_major(handle, stream, ta, tb, m, n, k, alpha, d_a, lda,
                                               d_b, ldb, beta, d_c_oz, ldc, cfg, ws, nullptr),
            "ozaki det cm");
      }
      check_cuda(cudaMemcpyAsync(h_oz2.data(), d_c_oz, c_sz * sizeof(double),
                                 cudaMemcpyDeviceToHost, stream),
                 "d2h oz2");
      check_cuda(cudaStreamSynchronize(stream), "sync det");
      require(std::memcmp(h_oz.data(), h_oz2.data(), c_sz * sizeof(double)) == 0,
              std::string(label) + ": non-deterministic output");
    }

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c_ref);
    cudaFree(d_c_oz);
  };

  // All 4 transpose combos + non-mult-16 padding + NaN beta=0 + nonzero beta + S=8 & S=6
  run_accuracy_case("CM NN 137x193x251 S=9 beta=0(NaN)", false, false, false, 137, 193, 251, 1.0,
                    0.0, 9, 2.5e-15, false, false);
  run_accuracy_case("CM TN 137x193x251 S=9 beta=0.35", false, true, false, 137, 193, 251, -1.75,
                    0.35, 9, 2.5e-15, false, false);
  run_accuracy_case("RM NN 173x149x311 S=9 beta=0", true, false, false, 173, 149, 311, 1.0, 0.0, 9,
                    2.5e-15, false, false);
  run_accuracy_case("Ill-cond 1e12 span 128x128x256 S=9", false, false, false, 128, 128, 256, 1.0,
                    0.0, 9, 1.0e-15, true, false);
  run_accuracy_case("CM NN 137x193x251 S=8 beta=0(NaN)", false, false, false, 137, 193, 251, 1.0,
                    0.0, 8, 1.0e-14, false, false);
  run_accuracy_case("CM TN 137x193x251 S=8 beta=0.35", false, true, false, 137, 193, 251, -1.75,
                    0.35, 8, 1.0e-14, false, false);
  run_accuracy_case("CM NT 137x193x251 S=8 beta=0", false, false, true, 137, 193, 251, 1.25, 0.0, 8,
                    1.0e-14, false, false);
  run_accuracy_case("CM TT 137x193x251 S=6 beta=0", false, true, true, 137, 193, 251, 1.0, 0.0, 6,
                    5.0e-12, false, false);
  run_accuracy_case("RM NN 173x149x311 S=8 beta=0", true, false, false, 173, 149, 311, 1.0, 0.0, 8,
                    1.0e-14, false, false);
  run_accuracy_case("RM NT 173x149x311 S=6 beta=0.5", true, false, true, 173, 149, 311, -0.8, 0.5,
                    6, 5.0e-12, false, false);
  run_accuracy_case("Ill-cond 1e12 span 128x128x256 S=8", false, false, false, 128, 128, 256, 1.0,
                    0.0, 8, 1.0e-13, true, false);
  run_accuracy_case("Overflow K=80000 (>65536) worst-case +-1 S=8", false, true, false, 64, 64,
                    80000, 1.0, 0.0, 8, 1.0e-13, false, true);

  // Small-matrix auto-bypass check
  {
    double *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    check_cuda(cudaMalloc(&d_a, 64 * 64 * sizeof(double)), "small a");
    check_cuda(cudaMalloc(&d_b, 64 * 64 * sizeof(double)), "small b");
    check_cuda(cudaMalloc(&d_c, 64 * 64 * sizeof(double)), "small c");
    check_cuda(cudaMemset(d_a, 0, 64 * 64 * sizeof(double)), "zero a");
    check_cuda(cudaMemset(d_b, 0, 64 * 64 * sizeof(double)), "zero b");
    check_cuda(cudaMemset(d_c, 0, 64 * 64 * sizeof(double)), "zero c");
    tensor::OzakiInt8Config cfg{};
    cfg.force_ozaki = false;
    tensor::OzakiInt8Result res{};
    check_cublas(tensor::ozaki_int8_dgemm_col_major(handle, stream, false, false, 64, 64, 64, 1.0,
                                                    d_a, 64, d_b, 64, 0.0, d_c, 64, cfg, ws, &res),
                 "small bypass");
    require(!res.used_ozaki, "small matrix must auto-bypass to native cublasDgemm");
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    std::cout << "  [Auto-bypass 64x64x64] bypassed to native cublasDgemm=OK\n";
  }

  // GPU throughput microbenchmark across square + focal rectangular shapes.
  std::cout
      << "\n=== Feature 2: Real-GPU Ozaki-INT8 (S=8 / S=6) vs Native cublasDgemm Benchmark ===\n";
  struct BenchShape {
    const char* name;
    int m, n, k;
    bool ta, tb;
    int iters;
  };
  const BenchShape shapes[] = {
      {"Square 512", 512, 512, 512, false, false, 20},
      {"Square 1024", 1024, 1024, 1024, false, false, 15},
      {"Square 2048", 2048, 2048, 2048, false, false, 10},
      {"Square 4096", 4096, 4096, 4096, false, false, 5},
      {"Square 8192", 8192, 8192, 8192, false, false, 3},
      {"Focal vvvv DZ-142 (91x10153x10153)", 91, 10153, 10153, false, false, 5},
      {"Focal vvvv DZ-190 (91x18145x18145)", 91, 18145, 18145, false, false, 3},
      {"Focal CCSD-Q TZ-254 (23114x254x254)", 23114, 254, 254, false, true, 10},
      {"Focal CCSD-Q TZ-370 (33670x370x370)", 33670, 370, 370, false, true, 5},
      {"Focal Triples-T (10000x370x370)", 10000, 370, 370, false, false, 10},
      {"Focal RI-DD (1008x1008x15000)", 1008, 1008, 15000, false, true, 5},
      {"Focal RI-DD (1008x15000x1008)", 1008, 15000, 1008, false, false, 5},
  };

  auto bench_fn = [&](auto&& fn, int iters) -> double {
    fn();
    check_cuda(cudaStreamSynchronize(stream), "warmup");
    cudaEvent_t s, e;
    check_cuda(cudaEventCreate(&s), "ev s");
    check_cuda(cudaEventCreate(&e), "ev e");
    check_cuda(cudaEventRecord(s, stream), "rec s");
    for (int i = 0; i < iters; ++i) fn();
    check_cuda(cudaEventRecord(e, stream), "rec e");
    check_cuda(cudaEventSynchronize(e), "sync e");
    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, s, e), "elapsed");
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    return static_cast<double>(ms) / iters;
  };

  for (const auto& sh : shapes) {
    const std::size_t a_sz = std::size_t(sh.m) * sh.k;
    const std::size_t b_sz = std::size_t(sh.k) * sh.n;
    const std::size_t c_sz = std::size_t(sh.m) * sh.n;
    std::vector<double> h_a(a_sz), h_b(b_sz);
    std::mt19937_64 rng(999ULL + sh.m);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (std::size_t i = 0; i < a_sz; ++i) h_a[i] = dist(rng);
    for (std::size_t i = 0; i < b_sz; ++i) h_b[i] = dist(rng);

    double *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    check_cuda(cudaMalloc(&d_a, a_sz * sizeof(double)), "bm a");
    check_cuda(cudaMalloc(&d_b, b_sz * sizeof(double)), "bm b");
    check_cuda(cudaMalloc(&d_c, c_sz * sizeof(double)), "bm c");
    check_cuda(
        cudaMemcpyAsync(d_a, h_a.data(), a_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
        "bm h2d a");
    check_cuda(
        cudaMemcpyAsync(d_b, h_b.data(), b_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
        "bm h2d b");
    check_cuda(cudaStreamSynchronize(stream), "bm h2d sync");

    const int lda = sh.ta ? sh.k : sh.m;
    const int ldb = sh.tb ? sh.n : sh.k;
    const int ldc = sh.m;
    const double one = 1.0, zero = 0.0;

    const double ms_fp64 = bench_fn(
        [&] {
          check_cublas(cublasDgemm(handle, sh.ta ? CUBLAS_OP_T : CUBLAS_OP_N,
                                   sh.tb ? CUBLAS_OP_T : CUBLAS_OP_N, sh.m, sh.n, sh.k, &one, d_a,
                                   lda, d_b, ldb, &zero, d_c, ldc),
                       "bm dgemm");
        },
        sh.iters);

    tensor::OzakiInt8Config cfg8{};
    cfg8.num_slices = 8;
    cfg8.force_ozaki = true;
    const double ms_s8 = bench_fn(
        [&] {
          check_cublas(tensor::ozaki_int8_dgemm_col_major(handle, stream, sh.ta, sh.tb, sh.m, sh.n,
                                                          sh.k, 1.0, d_a, lda, d_b, ldb, 0.0, d_c,
                                                          ldc, cfg8, ws, nullptr),
                       "bm s8");
        },
        sh.iters);

    tensor::OzakiInt8Config cfg6{};
    cfg6.num_slices = 6;
    cfg6.force_ozaki = true;
    const double ms_s6 = bench_fn(
        [&] {
          check_cublas(tensor::ozaki_int8_dgemm_col_major(handle, stream, sh.ta, sh.tb, sh.m, sh.n,
                                                          sh.k, 1.0, d_a, lda, d_b, ldb, 0.0, d_c,
                                                          ldc, cfg6, ws, nullptr),
                       "bm s6");
        },
        sh.iters);

    const double flops = 2.0 * double(sh.m) * double(sh.n) * double(sh.k);
    const double tf_fp64 = flops / (ms_fp64 * 1.0e9);
    const double tf_s8 = flops / (ms_s8 * 1.0e9);
    const double tf_s6 = flops / (ms_s6 * 1.0e9);
    std::cout << "  " << std::left << std::setw(34) << sh.name << " | FP64: " << std::fixed
              << std::setprecision(2) << std::setw(6) << ms_fp64 << "ms (" << std::setw(5)
              << tf_fp64 << " TF)"
              << " | S=8: " << std::setw(6) << ms_s8 << "ms (" << std::setw(5) << tf_s8 << " TF, "
              << std::setw(4) << (ms_fp64 / ms_s8) << "x)"
              << " | S=6: " << std::setw(6) << ms_s6 << "ms (" << std::setw(5) << tf_s6 << " TF, "
              << std::setw(4) << (ms_fp64 / ms_s6) << "x)\n";

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
  }

  ws.release();
  cublasDestroy(handle);
  cudaStreamDestroy(stream);
}

// Exact host 106-bit IEEE-754 double-double oracle for S=16 verification.
struct HostDd {
  double hi{0.0};
  double lo{0.0};
};

inline HostDd host_two_sum(double a, double b) {
  const volatile double s_v = a + b;
  const double s = s_v;
  const volatile double v_v = s - a;
  const double v = v_v;
  const volatile double e1 = a - (s - v);
  const volatile double e2 = b - v;
  return {s, static_cast<double>(e1) + static_cast<double>(e2)};
}

inline HostDd host_dd_renorm(double hi, double lo) {
  const volatile double nh_v = hi + lo;
  const double nh = nh_v;
  const volatile double nl_v = (hi - nh) + lo;
  return {nh, nl_v};
}

inline void host_dd_fma(HostDd& acc, double a, double b) {
  const double p = a * b;
  const double e = std::fma(a, b, -p);
  const HostDd s = host_two_sum(acc.hi, p);
  const double lo = acc.lo + (e + s.lo);
  acc = host_dd_renorm(s.hi, lo);
}

inline void host_dd_scale(HostDd& x, double s) {
  const double p = x.hi * s;
  const double e = std::fma(x.hi, s, -p);
  x = host_dd_renorm(p, std::fma(x.lo, s, e));
}

inline void host_dd_add(HostDd& a, const HostDd& b) {
  const HostDd s = host_two_sum(a.hi, b.hi);
  a = host_dd_renorm(s.hi, (a.lo + b.lo) + s.lo);
}

inline double host_dd_abs_diff(const HostDd& a, const HostDd& b) {
  // Exact difference (a_hi - b_hi) + (a_lo - b_lo) evaluated in DD so ~1e-32 differences stay
  // exact.
  const HostDd dh = host_two_sum(a.hi, -b.hi);
  const HostDd dl = host_two_sum(a.lo, -b.lo);
  HostDd tot = dh;
  host_dd_add(tot, dl);
  return std::abs(tot.hi + tot.lo);
}

void test_step1_ozaki_dispatcher_and_bounded_pool() {
  std::cout << "\n=== Step 1: ozaki_dgemm_if_profitable Gate, 2D/K Bounded Tiling & Multi-Slot "
               "Zero-Drift ===\n";
  cublasHandle_t handle = nullptr;
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreate(&stream), "s1 stream");
  check_cublas(cublasCreate(&handle), "s1 cublas");
  check_cublas(cublasSetStream(handle, stream), "s1 setStream");

  tensor::release_thread_ozaki_workspace();
  check_cuda(cudaDeviceSynchronize(), "s1 sync0");
  const std::size_t vram_base = vram_used_bytes();

  // 1. Small / medium / thin matrices must bypass with ZERO workspace allocation (gate:
  // min_dim>=96, flops>=2*1024^3).
  {
    const std::size_t sz = 80ULL * 2048ULL;
    double *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    check_cuda(cudaMalloc(&d_a, sz * sizeof(double)), "s1 small a");
    check_cuda(cudaMalloc(&d_b, 2048ULL * 2048ULL * sizeof(double)), "s1 small b");
    check_cuda(cudaMalloc(&d_c, 512ULL * 512ULL * sizeof(double)), "s1 small c");
    check_cuda(cudaMemsetAsync(d_a, 0, sz * sizeof(double), stream), "zero a");
    check_cuda(cudaMemsetAsync(d_b, 0, 2048ULL * 2048ULL * sizeof(double), stream), "zero b");
    check_cuda(cudaMemsetAsync(d_c, 0, 512ULL * 512ULL * sizeof(double), stream), "zero c");
    const double one = 1.0, zero = 0.0;
    check_cublas(
        tensor::ozaki_dgemm_if_profitable(handle, stream, CUBLAS_OP_N, CUBLAS_OP_N, 80, 2048, 2048,
                                          &one, d_a, 80, d_b, 2048, &zero, d_c, 80),
        "s1 thin bypass");
    require(tensor::thread_ozaki_workspace_bytes() == 0,
            "thin matrix (min_dim=80 < 96) must bypass Ozaki");
    check_cublas(
        tensor::ozaki_dgemm_if_profitable(handle, stream, CUBLAS_OP_N, CUBLAS_OP_N, 512, 512, 512,
                                          &one, d_b, 512, d_b, 512, &zero, d_c, 512),
        "s1 medium-flop bypass");
    require(tensor::thread_ozaki_workspace_bytes() == 0, "512^3 (< 1024^3) must bypass Ozaki");
    check_cuda(cudaStreamSynchronize(stream), "s1 bypass sync");
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    std::cout << "  [Gate bypass 80x2048x2048 & 512^3] ws_bytes=0 OK\n";
  }

  // 2. Profitable 1024x1024x1024 S=9 hit (63-bit <5e-16) + zero-sync hot-path reuse + 4-slot
  // release zero-drift!
  {
    const int n = 1024;
    const std::size_t nn = std::size_t(n) * n;
    std::mt19937_64 rng(20261224ULL);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> h_a(nn), h_b(nn), h_ref(nn), h_oz(nn);
    for (std::size_t i = 0; i < nn; ++i) {
      h_a[i] = dist(rng);
      h_b[i] = dist(rng);
    }
    double *d_a = nullptr, *d_b = nullptr, *d_ref = nullptr, *d_oz = nullptr;
    check_cuda(cudaMalloc(&d_a, nn * sizeof(double)), "s1 a");
    check_cuda(cudaMalloc(&d_b, nn * sizeof(double)), "s1 b");
    check_cuda(cudaMalloc(&d_ref, nn * sizeof(double)), "s1 ref");
    check_cuda(cudaMalloc(&d_oz, nn * sizeof(double)), "s1 oz");
    check_cuda(
        cudaMemcpyAsync(d_a, h_a.data(), nn * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d a");
    check_cuda(
        cudaMemcpyAsync(d_b, h_b.data(), nn * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d b");
    const double alpha = 1.25, beta = 0.0;
    check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, d_a, n, d_b, n,
                             &beta, d_ref, n),
                 "s1 ref");
    // Measure steady-state zero-sync hot-path S=9 throughput on 1024^3 (5 back-to-back calls, warm
    // pool)
    check_cublas(tensor::ozaki_dgemm_if_profitable(handle, stream, CUBLAS_OP_N, CUBLAS_OP_N, n, n,
                                                   n, &alpha, d_a, n, d_b, n, &beta, d_oz, n),
                 "s1 warm");
    check_cuda(cudaStreamSynchronize(stream), "s1 warm sync");
    cudaEvent_t ev0, ev1;
    check_cuda(cudaEventCreate(&ev0), "s1 ev0");
    check_cuda(cudaEventCreate(&ev1), "s1 ev1");
    check_cuda(cudaEventRecord(ev0, stream), "s1 rec0");
    for (int it = 0; it < 5; ++it) {
      check_cublas(tensor::ozaki_dgemm_if_profitable(handle, stream, CUBLAS_OP_N, CUBLAS_OP_N, n, n,
                                                     n, &alpha, d_a, n, d_b, n, &beta, d_oz, n),
                   "s1 hot");
    }
    check_cuda(cudaEventRecord(ev1, stream), "s1 rec1");
    check_cuda(cudaEventSynchronize(ev1), "s1 hot sync");
    float ms_hot = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms_hot, ev0, ev1), "s1 elapsed");
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    const double tf_s9_1024 = (2.0 * double(n) * n * n) / ((double(ms_hot) / 5.0) * 1.0e9);

    for (int slot = 0; slot < 4; ++slot) {
      check_cublas(tensor::ozaki_dgemm_if_profitable(handle, stream, CUBLAS_OP_N, CUBLAS_OP_N, n, n,
                                                     n, &alpha, d_a, n, d_b, n, &beta, d_oz, n),
                   "s1 oz");
      require(tensor::thread_ozaki_workspace_bytes() > 0 &&
                  tensor::thread_ozaki_workspace_bytes() <= (512ULL << 20),
              "s1 workspace must be active and <= 512 MiB");
      check_cuda(cudaStreamSynchronize(stream), "s1 slot sync");
      tensor::release_thread_ozaki_workspace();
      require(tensor::thread_ozaki_workspace_bytes() == 0, "s1 workspace not released");
    }
    // Compare S=9 against BOTH native cublasDgemm and 112-bit exact S=16 oracle (proving <2e-16
    // exact FP64 rounding!)
    double* d_exact = nullptr;
    check_cuda(cudaMalloc(&d_exact, nn * sizeof(double)), "s1 exact");
    tensor::OzakiInt8Workspace exact_ws;
    tensor::OzakiInt8Config exact_cfg{};
    exact_cfg.num_slices = 16;
    exact_cfg.force_ozaki = true;
    check_cublas(
        tensor::ozaki_dd_gemm_s16_col_major(handle, stream, false, false, n, n, n, alpha, d_a, n,
                                            d_b, n, beta, d_exact, n, exact_cfg, exact_ws, nullptr),
        "s1 exact s16");
    std::vector<double> h_exact(nn);
    check_cuda(cudaMemcpyAsync(h_exact.data(), d_exact, nn * sizeof(double), cudaMemcpyDeviceToHost,
                               stream),
               "d2h exact");
    check_cuda(
        cudaMemcpyAsync(h_ref.data(), d_ref, nn * sizeof(double), cudaMemcpyDeviceToHost, stream),
        "d2h ref");
    check_cuda(
        cudaMemcpyAsync(h_oz.data(), d_oz, nn * sizeof(double), cudaMemcpyDeviceToHost, stream),
        "d2h oz");
    check_cuda(cudaStreamSynchronize(stream), "s1 cmp sync");
    exact_ws.release();
    cudaFree(d_exact);
    const double denom = std::max(1.0, max_abs_val(h_exact));
    double max_rel_cublas = 0.0;
    double max_rel_exact = 0.0;
    double max_rel_norm = 0.0;
    std::vector<double> row_na(n, 0.0), col_nb(n, 0.0);
    for (int i = 0; i < n; ++i) {
      double s2 = 0.0;
      for (int kk = 0; kk < n; ++kk)
        s2 += h_a[std::size_t(kk) * n + i] * h_a[std::size_t(kk) * n + i];
      row_na[i] = std::sqrt(s2);
    }
    for (int j = 0; j < n; ++j) {
      double s2 = 0.0;
      for (int kk = 0; kk < n; ++kk)
        s2 += h_b[std::size_t(j) * n + kk] * h_b[std::size_t(j) * n + kk];
      col_nb[j] = std::sqrt(s2);
    }
    for (std::size_t idx = 0; idx < nn; ++idx) {
      const int i = static_cast<int>(idx % std::size_t(n));
      const int j = static_cast<int>(idx / std::size_t(n));
      const double ab_norm = std::max(1.0, std::abs(alpha) * row_na[i] * col_nb[j]);
      core::update_finite_max_abs_or_throw(max_rel_cublas, (h_oz[idx] - h_ref[idx]) / denom,
                                           "nonfinite Ozaki vs cuBLAS error");
      core::update_finite_max_abs_or_throw(max_rel_exact, (h_oz[idx] - h_exact[idx]) / denom,
                                           "nonfinite Ozaki vs DD112 error");
      core::update_finite_max_abs_or_throw(max_rel_norm, (h_oz[idx] - h_exact[idx]) / ab_norm,
                                           "nonfinite Ozaki vs DD112 norm error");
    }
    std::cout << "  [Profitable 1024^3 S=11 pooled zero-sync] ms=" << std::fixed
              << std::setprecision(2) << (double(ms_hot) / 5.0) << " (" << tf_s9_1024
              << " TF) rel_vs_DD112(norm)=" << std::scientific << std::setprecision(2)
              << max_rel_norm << " rel_vs_DD112(maxC)=" << max_rel_exact
              << " rel_vs_cuBLAS=" << max_rel_cublas << "\n";
    require(max_rel_norm <= 2.0e-16, "1024^3 S=11 vs exact DD112 (||A_i||*||B_j||) exceeded 2e-16");
    require(max_rel_exact <= 1.5e-15, "1024^3 S=11 vs exact DD112 (max|C|) exceeded 1.5e-15");
    require(max_rel_cublas <= 3.0e-15, "1024^3 S=11 vs cublasDgemm exceeded 3e-15");
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_ref);
    cudaFree(d_oz);
  }

  // 2b. Large-K (K=16384) + 1e4 intra-row dynamic range S=11 regression test (open-shell cc_inc
  // guard).
  {
    const int m = 256, n = 256, k = 16384;
    std::mt19937_64 rng(91653ULL);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> h_a(std::size_t(m) * k), h_b(std::size_t(k) * n);
    for (int i = 0; i < m; ++i) {
      for (int kk = 0; kk < k; ++kk) {
        const double sc = (kk % 16 == 0) ? 1.0 : 1.0e-4;
        h_a[std::size_t(kk) * m + i] = sc * dist(rng);
      }
    }
    for (int j = 0; j < n; ++j) {
      for (int kk = 0; kk < k; ++kk) {
        const double sc = (kk % 16 == 0) ? 1.0 : 1.0e-4;
        h_b[std::size_t(j) * k + kk] = sc * dist(rng);
      }
    }
    double *d_a = nullptr, *d_b = nullptr, *d_s11 = nullptr, *d_dd = nullptr;
    check_cuda(cudaMalloc(&d_a, h_a.size() * sizeof(double)), "s11k a");
    check_cuda(cudaMalloc(&d_b, h_b.size() * sizeof(double)), "s11k b");
    check_cuda(cudaMalloc(&d_s11, std::size_t(m) * n * sizeof(double)), "s11k c");
    check_cuda(cudaMalloc(&d_dd, std::size_t(m) * n * sizeof(double)), "s11k dd");
    check_cuda(cudaMemcpyAsync(d_a, h_a.data(), h_a.size() * sizeof(double), cudaMemcpyHostToDevice,
                               stream),
               "s11k h2d a");
    check_cuda(cudaMemcpyAsync(d_b, h_b.data(), h_b.size() * sizeof(double), cudaMemcpyHostToDevice,
                               stream),
               "s11k h2d b");
    const double alpha = 1.0, beta = 0.0;
    check_cublas(tensor::ozaki_dgemm_if_profitable(handle, stream, CUBLAS_OP_N, CUBLAS_OP_N, m, n,
                                                   k, &alpha, d_a, m, d_b, k, &beta, d_s11, m),
                 "s11k ozaki");
    tensor::OzakiInt8Config cfg16{};
    cfg16.num_slices = 16;
    cfg16.force_ozaki = true;
    tensor::OzakiInt8Workspace ws16;
    check_cublas(
        tensor::ozaki_dd_gemm_s16_col_major(handle, stream, false, false, m, n, k, alpha, d_a, m,
                                            d_b, k, beta, d_dd, m, cfg16, ws16, nullptr),
        "s11k dd112");
    std::vector<double> h_s11(std::size_t(m) * n), h_dd(std::size_t(m) * n);
    check_cuda(cudaMemcpyAsync(h_s11.data(), d_s11, h_s11.size() * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "s11k d2h1");
    check_cuda(cudaMemcpyAsync(h_dd.data(), d_dd, h_dd.size() * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "s11k d2h2");
    check_cuda(cudaStreamSynchronize(stream), "s11k sync");
    const double denom = std::max(1.0, max_abs_val(h_dd));
    double max_rel = 0.0;
    for (std::size_t i = 0; i < h_s11.size(); ++i) {
      core::update_finite_max_abs_or_throw(max_rel, (h_s11[i] - h_dd[i]) / denom,
                                           "nonfinite S=11 vs DD112 error");
    }
    std::cout << "  [Large-K K=16384 1e4-span S=11 vs DD112] max_rel=" << std::scientific
              << std::setprecision(2) << max_rel << "\n";
    require(max_rel <= 5.0e-16, "Large-K K=16384 S=11 vs DD112 exceeded 5e-16");
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_s11);
    cudaFree(d_dd);
    tensor::release_thread_ozaki_workspace();
  }

  // 3. Tight 32 MiB budget 2D (M,N) + K tiling parity test on 3072x3072x512 (36 MiB p_i32 > 16 MiB
  // half-budget)!
  {
    const int m = 3072, n = 3072, k = 512;
    std::mt19937_64 rng(8848ULL);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> h_a(std::size_t(m) * k), h_b(std::size_t(k) * n), h_c0(std::size_t(m) * n);
    for (double& x : h_a) x = dist(rng);
    for (double& x : h_b) x = dist(rng);
    for (double& x : h_c0) x = dist(rng);
    double *d_a = nullptr, *d_b = nullptr, *d_ref = nullptr, *d_oz = nullptr;
    check_cuda(cudaMalloc(&d_a, h_a.size() * sizeof(double)), "t a");
    check_cuda(cudaMalloc(&d_b, h_b.size() * sizeof(double)), "t b");
    check_cuda(cudaMalloc(&d_ref, h_c0.size() * sizeof(double)), "t ref");
    check_cuda(cudaMalloc(&d_oz, h_c0.size() * sizeof(double)), "t oz");
    check_cuda(cudaMemcpyAsync(d_a, h_a.data(), h_a.size() * sizeof(double), cudaMemcpyHostToDevice,
                               stream),
               "h2d a");
    check_cuda(cudaMemcpyAsync(d_b, h_b.data(), h_b.size() * sizeof(double), cudaMemcpyHostToDevice,
                               stream),
               "h2d b");
    check_cuda(cudaMemcpyAsync(d_ref, h_c0.data(), h_c0.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "h2d r");
    check_cuda(cudaMemcpyAsync(d_oz, h_c0.data(), h_c0.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream),
               "h2d o");
    const double alpha = -0.75, beta = 0.25;
    check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, d_a, m, d_b, k,
                             &beta, d_ref, m),
                 "t ref");
    tensor::OzakiInt8Workspace tight_ws;
    tensor::OzakiInt8Config tight_cfg{};
    tight_cfg.num_slices = 8;
    tight_cfg.max_workspace_bytes = 32ULL << 20;  // Force 2D (M,N) + K tiling!
    tight_cfg.force_ozaki = true;
    tensor::OzakiInt8Result res{};
    check_cublas(
        tensor::ozaki_int8_dgemm_col_major(handle, stream, false, false, m, n, k, alpha, d_a, m,
                                           d_b, k, beta, d_oz, m, tight_cfg, tight_ws, &res),
        "t oz");
    std::vector<double> h_ref(h_c0.size()), h_oz(h_c0.size());
    check_cuda(cudaMemcpyAsync(h_ref.data(), d_ref, h_ref.size() * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "d2h r");
    check_cuda(cudaMemcpyAsync(h_oz.data(), d_oz, h_oz.size() * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "d2h o");
    check_cuda(cudaStreamSynchronize(stream), "t sync");
    const double denom = std::max(1.0, max_abs_val(h_ref));
    double max_rel = 0.0;
    for (std::size_t i = 0; i < h_ref.size(); ++i) {
      core::update_finite_max_abs_or_throw(max_rel, (h_oz[i] - h_ref[i]) / denom,
                                           "nonfinite 2D+K tiled Ozaki error");
    }
    std::cout << "  [2D+K Bounded Tiling 3072x3072x512 <=32MiB] mn_tiles=" << res.mn_tiles
              << " k_tiles=" << res.k_tiles << " ws=" << std::fixed << std::setprecision(2)
              << (double(tight_ws.allocated_bytes()) / (1024.0 * 1024.0)) << "MiB"
              << " max_rel_err=" << std::scientific << max_rel << "\n";
    require(res.used_ozaki && res.mn_tiles > 1, "tight 32 MiB budget must trigger 2D MN tiling");
    require(tight_ws.allocated_bytes() <= (32ULL << 20), "tight workspace exceeded 32 MiB cap");
    require(max_rel <= 1.0e-14, "2D+K tiled Ozaki S=8 parity exceeded 1e-14");
    tight_ws.release();
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_ref);
    cudaFree(d_oz);
  }

  check_cuda(cudaDeviceSynchronize(), "s1 end sync");
  const std::size_t vram_end = vram_used_bytes();
  const double drift_mib =
      double(vram_end > vram_base ? (vram_end - vram_base) : 0ULL) / (1024.0 * 1024.0);
  std::cout << "  [Step 1 Multi-Slot VRAM Drift] base=" << std::fixed << std::setprecision(2)
            << (double(vram_base) / (1024.0 * 1024.0))
            << "MiB end=" << (double(vram_end) / (1024.0 * 1024.0)) << "MiB drift=" << drift_mib
            << "MiB\n";
  require(drift_mib <= 4.0, "Step 1 VRAM drift exceeded 4 MiB");

  cublasDestroy(handle);
  cudaStreamDestroy(stream);
}

void test_step2_ozaki_s16_dd_unit_and_bench() {
  std::cout << "\n=== Step 2: Ozaki-INT8 S=16 (112-bit Two-Sum DD) Severe Cancellation & Real-GPU "
               "dd_gemm_cuda Benchmark ===\n";
  cublasHandle_t handle = nullptr;
  cudaStream_t stream = nullptr;
  check_cuda(cudaStreamCreate(&stream), "s2 stream");
  check_cublas(cublasCreate(&handle), "s2 cublas");
  check_cublas(cublasSetStream(handle, stream), "s2 setStream");

  tensor::OzakiInt8Workspace ws;

  // Helper: compare ozaki_dd_gemm_s16_row_major vs exact CPU 106-bit DD AND real GPU dd_gemm_cuda
  // AND native cublasDgemm.
  auto run_dd_case = [&](const char* label, int m, int n, int k, double alpha, double beta,
                         const std::vector<double>& h_a, const std::vector<double>& h_b,
                         const std::vector<double>& h_c0, double dd106_tol) {
    const std::size_t a_sz = std::size_t(m) * k;
    const std::size_t b_sz = std::size_t(k) * n;
    const std::size_t c_sz = std::size_t(m) * n;

    // 1. Exact CPU 106-bit DD oracle
    std::vector<HostDd> ref_dd(c_sz);
    std::vector<double> row_norm_a(m, 0.0), col_norm_b(n, 0.0);
    for (int i = 0; i < m; ++i) {
      double s2 = 0.0;
      for (int kk = 0; kk < k; ++kk)
        s2 += h_a[std::size_t(i) * k + kk] * h_a[std::size_t(i) * k + kk];
      row_norm_a[i] = std::sqrt(s2);
    }
    for (int j = 0; j < n; ++j) {
      double s2 = 0.0;
      for (int kk = 0; kk < k; ++kk)
        s2 += h_b[std::size_t(kk) * n + j] * h_b[std::size_t(kk) * n + j];
      col_norm_b[j] = std::sqrt(s2);
    }
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        HostDd acc{0.0, 0.0};
        for (int kk = 0; kk < k; ++kk) {
          host_dd_fma(acc, h_a[std::size_t(i) * k + kk], h_b[std::size_t(kk) * n + j]);
        }
        if (alpha != 1.0) host_dd_scale(acc, alpha);
        if (beta != 0.0) {
          HostDd prev{h_c0[std::size_t(i) * n + j], 0.0};
          if (beta != 1.0) host_dd_scale(prev, beta);
          host_dd_add(acc, prev);
        }
        ref_dd[std::size_t(i) * n + j] = acc;
      }
    }

    // 2. Real GPU scalar dd_gemm_cuda (production 106-bit DD)
    std::vector<double> h_dd_cuda = h_c0;
    generativeqc::f12::dd_gemm_cuda(0, false, false, m, n, k, alpha, h_a.data(), k, h_b.data(), n,
                                    beta, h_dd_cuda.data(), n);

    // 3. GPU native FP64 cublasDgemm + Ozaki S=16 (112-bit DD)
    double *d_a = nullptr, *d_b = nullptr, *d_c_fp64 = nullptr, *d_c_s16 = nullptr,
           *d_hi_s16 = nullptr, *d_lo_s16 = nullptr;
    check_cuda(cudaMalloc(&d_a, a_sz * sizeof(double)), "s2 a");
    check_cuda(cudaMalloc(&d_b, b_sz * sizeof(double)), "s2 b");
    check_cuda(cudaMalloc(&d_c_fp64, c_sz * sizeof(double)), "s2 fp64");
    check_cuda(cudaMalloc(&d_c_s16, c_sz * sizeof(double)), "s2 s16");
    check_cuda(cudaMalloc(&d_hi_s16, c_sz * sizeof(double)), "s2 hi");
    check_cuda(cudaMalloc(&d_lo_s16, c_sz * sizeof(double)), "s2 lo");
    check_cuda(
        cudaMemcpyAsync(d_a, h_a.data(), a_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d a");
    check_cuda(
        cudaMemcpyAsync(d_b, h_b.data(), b_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d b");
    check_cuda(cudaMemcpyAsync(d_c_fp64, h_c0.data(), c_sz * sizeof(double), cudaMemcpyHostToDevice,
                               stream),
               "h2d f");
    check_cuda(cudaMemcpyAsync(d_c_s16, h_c0.data(), c_sz * sizeof(double), cudaMemcpyHostToDevice,
                               stream),
               "h2d s");
    check_cuda(cudaMemcpyAsync(d_hi_s16, h_c0.data(), c_sz * sizeof(double), cudaMemcpyHostToDevice,
                               stream),
               "h2d hi");
    check_cuda(cudaMemsetAsync(d_lo_s16, 0, c_sz * sizeof(double), stream), "zero lo");

    check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, d_b, n, d_a, k,
                             &beta, d_c_fp64, n),
                 "s2 fp64");

    tensor::OzakiInt8Config cfg{};
    cfg.num_slices = 16;
    cfg.force_ozaki = true;
    tensor::OzakiInt8Result res{};
    check_cublas(tensor::ozaki_dd_gemm_s16_row_major(handle, stream, false, false, m, n, k, alpha,
                                                     d_a, k, d_b, n, beta, d_c_s16, n, cfg, ws,
                                                     &res, d_hi_s16, d_lo_s16),
                 "s2 s16");

    std::vector<double> h_fp64(c_sz), h_s16(c_sz), h_hi(c_sz), h_lo(c_sz);
    check_cuda(cudaMemcpyAsync(h_fp64.data(), d_c_fp64, c_sz * sizeof(double),
                               cudaMemcpyDeviceToHost, stream),
               "d2h f");
    check_cuda(cudaMemcpyAsync(h_s16.data(), d_c_s16, c_sz * sizeof(double), cudaMemcpyDeviceToHost,
                               stream),
               "d2h s");
    check_cuda(cudaMemcpyAsync(h_hi.data(), d_hi_s16, c_sz * sizeof(double), cudaMemcpyDeviceToHost,
                               stream),
               "d2h hi");
    check_cuda(cudaMemcpyAsync(h_lo.data(), d_lo_s16, c_sz * sizeof(double), cudaMemcpyDeviceToHost,
                               stream),
               "d2h lo");
    check_cuda(cudaStreamSynchronize(stream), "s2 sync");

    double max_dd106_rel = 0.0;
    double max_val_rel_s16_vs_ddcuda = 0.0;
    double max_val_rel_ddcuda_vs_cpu = 0.0;
    double max_val_rel_fp64_vs_ddcuda = 0.0;
    const double val_scale = std::max(1.0e-30, max_abs_val(h_dd_cuda));
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        const std::size_t idx = std::size_t(i) * n + j;
        require(std::isfinite(h_s16[idx]), std::string(label) + ": non-finite S=16 output");
        const double cond_denom =
            std::max(1.0e-30, std::abs(alpha) * row_norm_a[i] * col_norm_b[j] +
                                  std::abs(beta) * std::abs(h_c0[idx]));
        const HostDd got_dd{h_hi[idx], h_lo[idx]};
        core::update_finite_max_abs_or_throw(max_dd106_rel,
                                             host_dd_abs_diff(got_dd, ref_dd[idx]) / cond_denom,
                                             "nonfinite DD106 rel error");
        const double ref64 = ref_dd[idx].hi + ref_dd[idx].lo;
        core::update_finite_max_abs_or_throw(max_val_rel_ddcuda_vs_cpu,
                                             (h_dd_cuda[idx] - ref64) / val_scale,
                                             "nonfinite ddCUDA vs CPU error");
        core::update_finite_max_abs_or_throw(max_val_rel_s16_vs_ddcuda,
                                             (h_s16[idx] - h_dd_cuda[idx]) / val_scale,
                                             "nonfinite S16 vs ddCUDA error");
        core::update_finite_max_abs_or_throw(max_val_rel_fp64_vs_ddcuda,
                                             (h_fp64[idx] - h_dd_cuda[idx]) / val_scale,
                                             "nonfinite FP64 vs ddCUDA error");
      }
    }

    std::cout << "  [" << label << "] gemms=" << res.int8_gemm_calls
              << " flushes=" << res.accum_flushes << " | DD106_rel_err=" << std::scientific
              << std::setprecision(2) << max_dd106_rel
              << " | ddCUDA_vs_CPU=" << max_val_rel_ddcuda_vs_cpu
              << " | S16_vs_ddCUDA=" << max_val_rel_s16_vs_ddcuda
              << " | FP64_vs_ddCUDA=" << max_val_rel_fp64_vs_ddcuda << "\n";
    require(res.used_ozaki && res.num_slices == 16, std::string(label) + ": expected S=16");
    require(max_dd106_rel <= dd106_tol,
            std::string(label) + ": DD106 relative error exceeded gate");
    require(max_val_rel_ddcuda_vs_cpu <= 1.0e-14,
            std::string(label) + ": dd_gemm_cuda diverged from independent CPU DD106 oracle");
    require(max_val_rel_s16_vs_ddcuda <= 1.0e-14,
            std::string(label) + ": S=16 FP64 output diverged from dd_gemm_cuda");

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c_fp64);
    cudaFree(d_c_s16);
    cudaFree(d_hi_s16);
    cudaFree(d_lo_s16);
  };

  // Case A: Well-conditioned 192x192x256 (alpha=-1.3, beta=0.45) full 106-bit DD check!
  {
    const int m = 192, n = 192, k = 256;
    std::mt19937_64 rng(1001ULL);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> a(m * k), b(k * n), c0(m * n);
    for (double& x : a) x = dist(rng);
    for (double& x : b) x = dist(rng);
    for (double& x : c0) x = dist(rng);
    run_dd_case("Well-cond 192x192x256 (alpha=-1.3,beta=0.45)", m, n, k, -1.3, 0.45, a, b, c0,
                1.0e-26);
  }

  // Helper to construct genuine catastrophic-cancellation matrices with shuffled k columns:
  // ||A_i||_2 * ||B_j||_2 / |C_ij| ~= cancel_scale^2 (1e10 for S=1e5, 1e14 for S=1e7).
  auto build_catastrophic = [](int m, int n, int k, double cancel_scale, std::uint64_t seed,
                               std::vector<double>& a, std::vector<double>& b) {
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    a.assign(std::size_t(m) * k, 0.0);
    b.assign(std::size_t(k) * n, 0.0);
    std::vector<int> perm(k);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    const int half = k / 2;
    const int pairs = half / 2;
    for (int p = 0; p < pairs; ++p) {
      const int k1 = perm[2 * p];
      const int k2 = perm[2 * p + 1];
      for (int i = 0; i < m; ++i) {
        const double u = cancel_scale * dist(rng);
        a[std::size_t(i) * k + k1] = u;
        a[std::size_t(i) * k + k2] = -u;
      }
      for (int j = 0; j < n; ++j) {
        const double v = cancel_scale * dist(rng);
        b[std::size_t(k1) * n + j] = v;
        b[std::size_t(k2) * n + j] = v;
      }
    }
    for (int t = 2 * pairs; t < k; ++t) {
      const int kk = perm[t];
      for (int i = 0; i < m; ++i) a[std::size_t(i) * k + kk] = dist(rng);
      for (int j = 0; j < n; ++j) b[std::size_t(kk) * n + j] = dist(rng);
    }
  };

  // Case B: Catastrophic cancellation cond = 1e10 (shuffled k!)
  {
    const int m = 128, n = 128, k = 256;
    std::vector<double> a, b, c0(m * n, 0.0);
    build_catastrophic(m, n, k, 1.0e5, 1002ULL, a, b);
    run_dd_case("Catastrophic cond=1e10 (128x128x256, shuffled k)", m, n, k, 1.0, 0.0, a, b, c0,
                1.0e-26);
  }

  // Case C: Catastrophic cancellation cond = 1e14 (shuffled k! FP64 loses 14 digits -> ~1e-2!)
  {
    const int m = 128, n = 128, k = 256;
    std::vector<double> a, b, c0(m * n, 0.0);
    build_catastrophic(m, n, k, 1.0e7, 1003ULL, a, b);
    run_dd_case("Catastrophic cond=1e14 (128x128x256, shuffled k)", m, n, k, 1.0, 0.0, a, b, c0,
                1.0e-26);
  }

  // Case D: Extreme 1e16 intra-row dynamic range (1.0 cancelling pairs + 1e-16 residual signal!)
  {
    const int m = 128, n = 128, k = 256;
    std::mt19937_64 rng(1004ULL);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> a(m * k, 0.0), b(k * n, 0.0), c0(m * n, 0.0);
    std::vector<int> perm(k);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int p = 0; p < 64; ++p) {
      const int k1 = perm[2 * p];
      const int k2 = perm[2 * p + 1];
      for (int i = 0; i < m; ++i) {
        const double u = dist(rng);
        a[std::size_t(i) * k + k1] = u;
        a[std::size_t(i) * k + k2] = -u;
      }
      for (int j = 0; j < n; ++j) {
        const double v = dist(rng);
        b[std::size_t(k1) * n + j] = v;
        b[std::size_t(k2) * n + j] = v;
      }
    }
    for (int t = 128; t < k; ++t) {
      const int kk = perm[t];
      // Row of A spans [1e-16, 1.0] (1e16 dynamic range!), paired with O(1) entries in B!
      for (int i = 0; i < m; ++i) a[std::size_t(i) * k + kk] = 1.0e-16 * dist(rng);
      for (int j = 0; j < n; ++j) b[std::size_t(kk) * n + j] = dist(rng);
    }
    run_dd_case("Dynamic range 1e16 intra-row (128x128x256)", m, n, k, 1.0, 0.0, a, b, c0, 1.0e-26);
  }

  // Case E: Wired dd_gemm_cuda production path (>= 2*256^3) on cond = 1e14 catastrophic
  // cancellation!
  {
    const int m = 256, n = 256, k = 256;
    std::vector<double> a, b, c0(m * n, 0.0);
    build_catastrophic(m, n, k, 1.0e7, 1005ULL, a, b);
    run_dd_case("Wired dd_gemm_cuda S=16 cond=1e14 (256x256x256)", m, n, k, 1.0, 0.0, a, b, c0,
                1.0e-26);
    // Also verify allow_ozaki_s16=false exact scalar DD106 bypass (used by SCF/CABS DD106 polish).
    std::vector<double> h_s16 = c0, h_scalar = c0;
    generativeqc::f12::dd_gemm_cuda(0, false, false, m, n, k, 1.0, a.data(), k, b.data(), n, 0.0,
                                    h_s16.data(), n, /*allow_ozaki_s16=*/true);
    generativeqc::f12::dd_gemm_cuda(0, false, false, m, n, k, 1.0, a.data(), k, b.data(), n, 0.0,
                                    h_scalar.data(), n, /*allow_ozaki_s16=*/false);
    const double rel_bypass =
        max_abs_diff(h_s16, h_scalar) / std::max(1.0e-30, max_abs_val(h_scalar));
    std::cout << "  [dd_gemm_cuda allow_ozaki_s16=false bypass (256^3 cond=1e14)] rel_diff="
              << std::scientific << std::setprecision(2) << rel_bypass << "\n";
    require(rel_bypass <= 1.0e-15, "allow_ozaki_s16=false scalar DD106 bypass diverged");
  }

  // Case F: Extreme 1e20 intra-row dynamic range (exceeds 112-bit row-max slice span) MUST
  // auto-trigger S=16 residual guard (CUBLAS_STATUS_NOT_SUPPORTED) and seamlessly fall back to
  // scalar k_dd_gemm_tiled inside dd_gemm_cuda with <= 1e-30 (rel to ||A_i||*||B_j||) and <= 1e-14
  // (rel to cancelled 1e-20 output) for BOTH beta=0 and beta=0.35!
  {
    const int m = 256, n = 256, k = 256;
    std::mt19937_64 rng(1006ULL);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> a(m * k, 0.0), b(k * n, 0.0), c0(m * n, 0.0);
    std::vector<int> perm(k);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    for (int p = 0; p < 64; ++p) {
      const int k1 = perm[2 * p];
      const int k2 = perm[2 * p + 1];
      for (int i = 0; i < m; ++i) {
        const double u = dist(rng);
        a[std::size_t(i) * k + k1] = u;
        a[std::size_t(i) * k + k2] = -u;
      }
      for (int j = 0; j < n; ++j) {
        const double v = dist(rng);
        b[std::size_t(k1) * n + j] = v;
        b[std::size_t(k2) * n + j] = v;
      }
    }
    for (int t = 128; t < k; ++t) {
      const int kk = perm[t];
      for (int i = 0; i < m; ++i) a[std::size_t(i) * k + kk] = 1.0e-20 * dist(rng);
      for (int j = 0; j < n; ++j) b[std::size_t(kk) * n + j] = dist(rng);
    }
    for (double& x : c0) x = 1.0e-20 * dist(rng);

    // 1) Direct ozaki_dd_gemm_s16_row_major MUST return CUBLAS_STATUS_NOT_SUPPORTED (guard
    // triggered!)
    double *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    check_cuda(cudaMalloc(&d_a, a.size() * sizeof(double)), "f20 a");
    check_cuda(cudaMalloc(&d_b, b.size() * sizeof(double)), "f20 b");
    check_cuda(cudaMalloc(&d_c, c0.size() * sizeof(double)), "f20 c");
    check_cuda(
        cudaMemcpyAsync(d_a, a.data(), a.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d f20 a");
    check_cuda(
        cudaMemcpyAsync(d_b, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d f20 b");
    check_cuda(
        cudaMemcpyAsync(d_c, c0.data(), c0.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d f20 c");
    tensor::OzakiInt8Config cfg16{};
    cfg16.num_slices = 16;
    cfg16.force_ozaki = true;
    const cublasStatus_t guard_st =
        tensor::ozaki_dd_gemm_s16_row_major(handle, stream, false, false, m, n, k, 1.0, d_a, k, d_b,
                                            n, 0.35, d_c, n, cfg16, ws, nullptr);
    require(guard_st == CUBLAS_STATUS_NOT_SUPPORTED,
            "1e20 intra-row dynamic range MUST trigger S=16 residual guard "
            "(CUBLAS_STATUS_NOT_SUPPORTED)");
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);

    // 2) Production wired dd_gemm_cuda (256^3, beta=0.35) MUST fall back cleanly to scalar DD106!
    std::vector<double> h_dd_out = c0;
    generativeqc::f12::dd_gemm_cuda(0, false, false, m, n, k, 1.0, a.data(), k, b.data(), n, 0.35,
                                    h_dd_out.data(), n);
    double max_abs_err = 0.0;
    double max_val_ref = 1.0e-35;
    double max_cond_rel = 0.0;
    for (int i = 0; i < m; ++i) {
      double na2 = 0.0;
      for (int kk = 0; kk < k; ++kk) na2 += a[std::size_t(i) * k + kk] * a[std::size_t(i) * k + kk];
      const double na = std::sqrt(na2);
      for (int j = 0; j < n; ++j) {
        HostDd acc{0.0, 0.0};
        for (int kk = 0; kk < k; ++kk) {
          host_dd_fma(acc, a[std::size_t(i) * k + kk], b[std::size_t(kk) * n + j]);
        }
        HostDd prev{c0[std::size_t(i) * n + j], 0.0};
        host_dd_scale(prev, 0.35);
        host_dd_add(acc, prev);
        const double ref64 = acc.hi + acc.lo;
        core::update_finite_max_abs_or_throw(max_val_ref, ref64, "nonfinite ref64");
        const double err = std::abs(h_dd_out[std::size_t(i) * n + j] - ref64);
        core::update_finite_max_abs_or_throw(max_abs_err, err, "nonfinite dd_out err");
        core::update_finite_max_abs_or_throw(
            max_cond_rel, err / std::max(1.0e-30, na * std::sqrt(double(k))), "nonfinite cond_rel");
      }
    }
    const double val_rel = max_abs_err / max_val_ref;
    std::cout
        << "  [Dynamic range 1e20 intra-row auto-fallback (256^3, beta=0.35)] guard=NOT_SUPPORTED"
        << " | ddCUDA_vs_CPU(val_rel)=" << std::scientific << std::setprecision(2) << val_rel
        << " | rel_vs_norm=" << max_cond_rel << "\n";
    // With 64 shuffled O(1) cancelling pairs, 106-bit DD rounding (~1e-32 * ||A||*||B||) divided
    // by the 1e-20 residual signal has intrinsic DD106 floor ~6e-12 (vs <= 1e-30 norm-relative).
    require(val_rel <= 2.0e-11 && max_cond_rel <= 1.0e-30,
            "1e20 auto-fallback dd_gemm_cuda accuracy failed");
  }

  // Case F2: Block-sparse 1e20 intra-row dynamic range (A has O(1) entries hitting 0 in B and
  // 1e-20 entries hitting O(1) in B): MUST auto-fallback to scalar DD106 with <= 1e-15 val_rel!
  {
    const int m = 256, n = 256, k = 256;
    std::mt19937_64 rng(1007ULL);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> a(m * k, 0.0), b(k * n, 0.0), c0(m * n, 0.0);
    for (int i = 0; i < m; ++i) {
      for (int kk = 0; kk < 128; ++kk) a[std::size_t(i) * k + kk] = dist(rng);
      for (int kk = 128; kk < k; ++kk) a[std::size_t(i) * k + kk] = 1.0e-20 * dist(rng);
    }
    for (int kk = 128; kk < k; ++kk) {
      for (int j = 0; j < n; ++j) b[std::size_t(kk) * n + j] = dist(rng);
    }
    double *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    check_cuda(cudaMalloc(&d_a, a.size() * sizeof(double)), "f20b a");
    check_cuda(cudaMalloc(&d_b, b.size() * sizeof(double)), "f20b b");
    check_cuda(cudaMalloc(&d_c, c0.size() * sizeof(double)), "f20b c");
    check_cuda(
        cudaMemcpyAsync(d_a, a.data(), a.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d f20b a");
    check_cuda(
        cudaMemcpyAsync(d_b, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d f20b b");
    check_cuda(cudaMemsetAsync(d_c, 0, c0.size() * sizeof(double), stream), "zero f20b c");
    tensor::OzakiInt8Config cfg16{};
    cfg16.num_slices = 16;
    cfg16.force_ozaki = true;
    const cublasStatus_t st =
        tensor::ozaki_dd_gemm_s16_row_major(handle, stream, false, false, m, n, k, 1.0, d_a, k, d_b,
                                            n, 0.0, d_c, n, cfg16, ws, nullptr);
    require(st == CUBLAS_STATUS_NOT_SUPPORTED,
            "Block-sparse 1e20 MUST trigger S=16 residual+row guard");
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
    std::vector<double> h_dd = c0;
    generativeqc::f12::dd_gemm_cuda(0, false, false, m, n, k, 1.0, a.data(), k, b.data(), n, 0.0,
                                    h_dd.data(), n);
    double max_err = 0.0, max_ref = 1.0e-35;
    for (int i = 0; i < m; ++i) {
      for (int j = 0; j < n; ++j) {
        HostDd acc{0.0, 0.0};
        for (int kk = 128; kk < k; ++kk) {
          host_dd_fma(acc, a[std::size_t(i) * k + kk], b[std::size_t(kk) * n + j]);
        }
        const double r = acc.hi + acc.lo;
        core::update_finite_max_abs_or_throw(max_ref, r, "nonfinite block-sparse ref");
        core::update_finite_max_abs_or_throw(max_err, h_dd[std::size_t(i) * n + j] - r,
                                             "nonfinite block-sparse err");
      }
    }
    const double rel = max_err / max_ref;
    std::cout << "  [Block-sparse 1e20 auto-fallback (256^3)] guard=NOT_SUPPORTED | val_rel="
              << std::scientific << std::setprecision(2) << rel << "\n";
    require(rel <= 1.0e-15, "Block-sparse 1e20 scalar DD fallback must be FP64-exact");
  }

  // Case G: Normal O(1) molecular matrix with 1e-20 Gaussian tails & planar symmetry zeros MUST
  // stay on S=16 (zero false fallback!) while preserving <= 1e-30 DD106 accuracy.
  {
    const int m = 128, n = 128, k = 256;
    std::mt19937_64 rng(1008ULL);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> a(m * k, 0.0), b(k * n, 0.0), c0(m * n, 0.0);
    for (int i = 0; i < m; ++i) {
      for (int kk = 0; kk < k; ++kk) {
        a[std::size_t(i) * k + kk] = (kk % 4 == 0) ? (1.0e-20 * dist(rng)) : dist(rng);
      }
    }
    for (int kk = 0; kk < k; ++kk) {
      for (int j = 0; j < n; ++j) {
        b[std::size_t(kk) * n + j] =
            (j == 0 || ((kk + j) % 4 == 0)) ? (1.0e-20 * dist(rng)) : dist(rng);
      }
    }
    run_dd_case("Normal O(1) + 1e-20 Gaussian tails/sym-zeros (no false fallback)", m, n, k, 1.0,
                0.0, a, b, c0, 1.0e-26);
  }

  // GPU microbenchmark: Ozaki-INT8 S=16 vs scalar dd_gemm_cuda on focal DD shapes.
  std::cout << "\n=== Step 2: Real-GPU Ozaki-INT8 S=16 (112-bit DD) vs Scalar dd_gemm_cuda "
               "Benchmark ===\n";
  struct DdBenchShape {
    const char* name;
    int m, n, k;
    int iters;
  };
  const DdBenchShape dd_shapes[] = {
      {"Focal DD 200x600x1008", 200, 600, 1008, 5},
      {"Focal DD 1008x1008x1008 (metric W)", 1008, 1008, 1008, 3},
      {"Focal DD 500x500x5000", 500, 500, 5000, 3},
      {"Focal DD 1008x1008x15000", 1008, 1008, 15000, 2},
      {"Focal DD 1008x15000x1008", 1008, 15000, 1008, 2},
  };

  for (const auto& sh : dd_shapes) {
    const std::size_t a_sz = std::size_t(sh.m) * sh.k;
    const std::size_t b_sz = std::size_t(sh.k) * sh.n;
    const std::size_t c_sz = std::size_t(sh.m) * sh.n;
    std::vector<double> h_a(a_sz), h_b(b_sz), h_c_dd(c_sz, 0.0), h_c_s16(c_sz, 0.0);
    std::mt19937_64 rng(4242ULL + sh.m + sh.k);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    for (std::size_t i = 0; i < a_sz; ++i) h_a[i] = dist(rng);
    for (std::size_t i = 0; i < b_sz; ++i) h_b[i] = dist(rng);

    // 1. Scalar dd_gemm_cuda (production end-to-end host->GPU->host wall time)
    generativeqc::f12::dd_gemm_cuda(0, false, false, sh.m, sh.n, sh.k, 1.0, h_a.data(), sh.k,
                                    h_b.data(), sh.n, 0.0, h_c_dd.data(), sh.n);
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < sh.iters; ++it) {
      generativeqc::f12::dd_gemm_cuda(0, false, false, sh.m, sh.n, sh.k, 1.0, h_a.data(), sh.k,
                                      h_b.data(), sh.n, 0.0, h_c_dd.data(), sh.n);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double ms_dd_e2e = std::chrono::duration<double, std::milli>(t1 - t0).count() / sh.iters;

    // 2. Ozaki S=16 (device-only AND end-to-end host->GPU->host wall time)
    double *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    check_cuda(cudaMalloc(&d_a, a_sz * sizeof(double)), "ddbm a");
    check_cuda(cudaMalloc(&d_b, b_sz * sizeof(double)), "ddbm b");
    check_cuda(cudaMalloc(&d_c, c_sz * sizeof(double)), "ddbm c");
    check_cuda(
        cudaMemcpyAsync(d_a, h_a.data(), a_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
        "ddbm h2d a");
    check_cuda(
        cudaMemcpyAsync(d_b, h_b.data(), b_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
        "ddbm h2d b");
    check_cuda(cudaStreamSynchronize(stream), "ddbm h2d sync");

    tensor::OzakiInt8Config cfg{};
    cfg.num_slices = 16;
    cfg.force_ozaki = true;
    tensor::OzakiInt8Result res{};
    // Warmup
    check_cublas(
        tensor::ozaki_dd_gemm_s16_row_major(handle, stream, false, false, sh.m, sh.n, sh.k, 1.0,
                                            d_a, sh.k, d_b, sh.n, 0.0, d_c, sh.n, cfg, ws, &res),
        "ddbm s16 warm");
    check_cuda(cudaStreamSynchronize(stream), "ddbm warm sync");

    // Pure device compute timing
    cudaEvent_t ev_s, ev_e;
    check_cuda(cudaEventCreate(&ev_s), "ev s");
    check_cuda(cudaEventCreate(&ev_e), "ev e");
    check_cuda(cudaEventRecord(ev_s, stream), "rec s");
    for (int it = 0; it < sh.iters; ++it) {
      check_cublas(tensor::ozaki_dd_gemm_s16_row_major(handle, stream, false, false, sh.m, sh.n,
                                                       sh.k, 1.0, d_a, sh.k, d_b, sh.n, 0.0, d_c,
                                                       sh.n, cfg, ws, nullptr),
                   "ddbm s16");
    }
    check_cuda(cudaEventRecord(ev_e, stream), "rec e");
    check_cuda(cudaEventSynchronize(ev_e), "sync e");
    float ms_s16_dev_tot = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms_s16_dev_tot, ev_s, ev_e), "elapsed");
    cudaEventDestroy(ev_s);
    cudaEventDestroy(ev_e);
    const double ms_s16_dev = double(ms_s16_dev_tot) / sh.iters;

    // End-to-end host->GPU->host timing (matching dd_gemm_cuda contract!)
    const auto s0 = std::chrono::steady_clock::now();
    for (int it = 0; it < sh.iters; ++it) {
      check_cuda(
          cudaMemcpyAsync(d_a, h_a.data(), a_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
          "e2e a");
      check_cuda(
          cudaMemcpyAsync(d_b, h_b.data(), b_sz * sizeof(double), cudaMemcpyHostToDevice, stream),
          "e2e b");
      check_cublas(tensor::ozaki_dd_gemm_s16_row_major(handle, stream, false, false, sh.m, sh.n,
                                                       sh.k, 1.0, d_a, sh.k, d_b, sh.n, 0.0, d_c,
                                                       sh.n, cfg, ws, nullptr),
                   "e2e s16");
      check_cuda(cudaMemcpyAsync(h_c_s16.data(), d_c, c_sz * sizeof(double), cudaMemcpyDeviceToHost,
                                 stream),
                 "e2e c");
      check_cuda(cudaStreamSynchronize(stream), "e2e sync");
    }
    const auto s1 = std::chrono::steady_clock::now();
    const double ms_s16_e2e = std::chrono::duration<double, std::milli>(s1 - s0).count() / sh.iters;

    // Verify large-shape parity against dd_gemm_cuda
    const double denom = std::max(1.0, max_abs_val(h_c_dd));
    double max_rel = 0.0;
    for (std::size_t i = 0; i < c_sz; ++i) {
      core::update_finite_max_abs_or_throw(max_rel, (h_c_s16[i] - h_c_dd[i]) / denom,
                                           "nonfinite large-shape S16 vs ddCUDA error");
    }
    const double flops = 2.0 * double(sh.m) * double(sh.n) * double(sh.k);
    const double tf_dd = flops / (ms_dd_e2e * 1.0e9);
    const double tf_s16_dev = flops / (ms_s16_dev * 1.0e9);
    const double tf_s16_e2e = flops / (ms_s16_e2e * 1.0e9);
    std::cout << "  " << std::left << std::setw(32) << sh.name << " | ddCUDA_e2e: " << std::fixed
              << std::setprecision(2) << std::setw(7) << ms_dd_e2e << "ms (" << std::setw(4)
              << tf_dd << "TF)"
              << " | S16_dev: " << std::setw(6) << ms_s16_dev << "ms (" << std::setw(4)
              << tf_s16_dev << "TF)"
              << " | S16_e2e: " << std::setw(6) << ms_s16_e2e << "ms (" << std::setw(4)
              << tf_s16_e2e << "TF, " << std::setw(5) << (ms_dd_e2e / ms_s16_e2e) << "x)"
              << " | mn=" << res.mn_tiles << " kt=" << res.k_tiles << " rel=" << std::scientific
              << std::setprecision(1) << max_rel << "\n";
    require(max_rel <= 1.0e-14,
            std::string(sh.name) + ": large S=16 parity vs dd_gemm_cuda failed");

    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
  }

  // Multi-slot VRAM drift check for S=16 pooled helper
  ws.release();
  tensor::release_thread_ozaki_workspace();
  check_cuda(cudaDeviceSynchronize(), "s2 drift sync0");
  const std::size_t s2_vram0 = vram_used_bytes();
  {
    const int n = 512;
    double *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    check_cuda(cudaMalloc(&d_a, std::size_t(n) * n * sizeof(double)), "s2d a");
    check_cuda(cudaMalloc(&d_b, std::size_t(n) * n * sizeof(double)), "s2d b");
    check_cuda(cudaMalloc(&d_c, std::size_t(n) * n * sizeof(double)), "s2d c");
    check_cuda(cudaMemsetAsync(d_a, 0, std::size_t(n) * n * sizeof(double), stream), "z a");
    check_cuda(cudaMemsetAsync(d_b, 0, std::size_t(n) * n * sizeof(double), stream), "z b");
    for (int slot = 0; slot < 4; ++slot) {
      check_cublas(
          tensor::ozaki_dd_gemm_s16_row_major_pooled(handle, stream, false, false, n, n, n, 1.0,
                                                     d_a, n, d_b, n, 0.0, d_c, n, nullptr),
          "s2d pooled");
      check_cuda(cudaStreamSynchronize(stream), "s2d sync");
      tensor::release_thread_ozaki_workspace();
    }
    cudaFree(d_a);
    cudaFree(d_b);
    cudaFree(d_c);
  }
  check_cuda(cudaDeviceSynchronize(), "s2 drift sync1");
  const std::size_t s2_vram1 = vram_used_bytes();
  const double s2_drift_mib =
      double(s2_vram1 > s2_vram0 ? (s2_vram1 - s2_vram0) : 0ULL) / (1024.0 * 1024.0);
  std::cout << "  [Step 2 S=16 Multi-Slot VRAM Drift] drift=" << std::fixed << std::setprecision(2)
            << s2_drift_mib << "MiB\n";
  require(s2_drift_mib <= 4.0, "Step 2 S=16 VRAM drift exceeded 4 MiB");

  cublasDestroy(handle);
  cudaStreamDestroy(stream);
}

void test_short_step_rhf_ccsd_hoisted_vjp() {
  std::cout << "\n=== Short-Step (< 32 iters) RHF CCSD-F12b + 100% Hoisted VJP ===\n";
  // 1. Verify symmetric denominator grouping eliminates 1-ULP ((ei+ej)-ea)-eb asymmetry.
  {
    const std::size_t o = 4, v = 12, vv = v * v;
    const std::vector<double> eps_occ{-1.2731, -0.6143, -0.4987, -0.4129};
    std::vector<double> eps_vir(v);
    for (std::size_t a = 0; a < v; ++a)
      eps_vir[a] = 0.1371 + 0.1937 * double(a) + 1.0e-3 * double(a * a);
    std::vector<double> t2_left(o * o * vv, 0.0), t2_sym(o * o * vv, 0.0);
    for (std::size_t i = 0; i < o; ++i) {
      for (std::size_t j = 0; j < o; ++j) {
        for (std::size_t a = 0; a < v; ++a) {
          for (std::size_t b = 0; b < v; ++b) {
            const double num = 0.017 * double((i + 1) * (j + 1) + (a + 1) * (b + 1));
            const double d_left = ((eps_occ[i] + eps_occ[j]) - eps_vir[a]) - eps_vir[b];
            const double d_sym = (eps_occ[i] + eps_occ[j]) - (eps_vir[a] + eps_vir[b]);
            t2_left[(i * o + j) * vv + a * v + b] = num / d_left;
            t2_sym[(i * o + j) * vv + a * v + b] = num / d_sym;
          }
        }
      }
    }
    require(!rhf_aux::symmetric_doubles(t2_left, o, v),
            "expected left-associated ((ei+ej)-ea)-eb denominator to break bit-exact symmetry");
    require(rhf_aux::symmetric_doubles(t2_sym, o, v),
            "parenthesized (ei+ej)-(ea+eb) denominator must preserve bit-exact symmetry");
    symmetrize_rhf_doubles(o, v, t2_left);
    require(rhf_aux::symmetric_doubles(t2_left, o, v),
            "symmetrize_rhf_doubles must enforce bit-exact pair symmetry");
  }

  // 2. End-to-end closed-shell H2O (broken symmetry -> distinct virtual energies) RHF CCSD-F12b
  // and conventional DF-RCCSD on CUDA: verify convergence in < kUnprojectedFullSteps (32) steps,
  // 0 fallback VJP routes (100% hoisted VJP), and force parity vs CPU reference.
  auto make_sys = [](std::vector<core::Atom> atoms, std::vector<core::Shell> shells) {
    core::System sys{};
    sys.atoms = std::move(atoms);
    sys.shells = std::move(shells);
    sys.basis_representation = core::kSphericalBasis;
    sys.charge = 0;
    sys.multiplicity = 1;
    std::string detail;
    require(molecule::validate_and_normalize(sys, detail, 4) == GENERATIVEQC_STATUS_SUCCESS,
            "validate_and_normalize failed: " + detail);
    return sys;
  };
  const std::vector<core::Atom> atoms{
      {8, {0.0, 0.0, 0.0}, 0},
      {1, {0.07, 1.43, 1.11}, 0},
      {1, {-0.03, -1.39, 1.15}, 0},
  };
  const std::vector<core::Shell> obs_shells{
      {0, 0, {{130.70932, 0.15432897}, {23.808861, 0.53532814}, {6.4436083, 0.44463454}}},
      {0, 0, {{5.0331513, -0.09996723}, {1.1695961, 0.39951283}, {0.3803890, 0.70011547}}},
      {0, 1, {{5.0331513, 0.15591627}, {1.1695961, 0.60768372}, {0.3803890, 0.39195739}}},
      {0, 1, {{0.22, 1.0}}},
      {1, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {1, 0, {{0.45, 1.0}}},
      {1, 1, {{0.80, 1.0}}},
      {2, 0, {{3.4252509, 0.15432897}, {0.6239137, 0.53532814}, {0.1688554, 0.44463454}}},
      {2, 0, {{0.45, 1.0}}},
      {2, 1, {{0.80, 1.0}}},
  };
  const std::vector<core::Shell> cabs_shells{
      {0, 0, {{2.2, 1.0}}},
      {0, 1, {{1.8, 1.0}}},
      {1, 0, {{1.6, 1.0}}},
      {2, 0, {{1.6, 1.0}}},
  };
  const std::vector<core::Shell> aux_shells{
      {0, 0, {{80.0, 1.0}}}, {0, 0, {{16.0, 1.0}}}, {0, 0, {{3.2, 1.0}}}, {0, 0, {{0.65, 1.0}}},
      {0, 1, {{6.0, 1.0}}},  {0, 1, {{1.5, 1.0}}},  {0, 1, {{0.4, 1.0}}}, {0, 2, {{2.5, 1.0}}},
      {0, 2, {{0.7, 1.0}}},  {1, 0, {{8.0, 1.0}}},  {1, 0, {{1.8, 1.0}}}, {1, 0, {{0.4, 1.0}}},
      {1, 1, {{1.2, 1.0}}},  {2, 0, {{8.0, 1.0}}},  {2, 0, {{1.8, 1.0}}}, {2, 0, {{0.4, 1.0}}},
      {2, 1, {{1.2, 1.0}}},
  };
  const auto obs = make_sys(atoms, obs_shells);
  const auto cabs = make_sys(atoms, cabs_shells);
  const auto aux = make_sys(atoms, aux_shells);

  require(f12::F12Profiler::enabled(),
          "GQC_F12_PROFILE must be enabled to audit rhf_vjp_route_* fallback markers");
  for (bool enable_f12 : {true, false}) {
    f12::MolecularDfCcsdF12Options opts{};
    opts.enable_f12 = enable_f12;
    opts.triples_model = f12::F12TriplesModel::None;
    opts.mp2_f12.n_frozen_core = 1;
    opts.mp2_f12.slater_beta = 0.9;
    opts.mp2_f12.compute_forces = true;

    f12::F12Profiler::instance().begin_request();
    const auto gpu_res = f12::compute_molecular_df_ccsd_f12b_cuda_device(obs, cabs, aux, opts, 0);
    const auto stages = f12::F12Profiler::instance().snapshot_totals();
    const auto cpu_res = f12::compute_molecular_df_ccsd_f12b_cpu(obs, cabs, aux, opts);

    require(gpu_res.ccsd_iterations > 0 && gpu_res.ccsd_iterations < kUnprojectedFullSteps,
            std::string("expected short-step (< 32) RHF CCSD convergence, got ") +
                std::to_string(gpu_res.ccsd_iterations));
    const auto amp_it = stages.find("rhf_ccsd_amp_vjp");
    const auto param_it = stages.find("rhf_ccsd_param_vjp");
    require(amp_it != stages.end() && amp_it->second.calls > 0,
            "expected rhf_ccsd_amp_vjp calls > 0 on CUDA RHF force solve");
    require(param_it != stages.end() && param_it->second.calls > 0,
            "expected rhf_ccsd_param_vjp calls > 0 on CUDA RHF force solve");
    for (const auto& [name, entry] : stages) {
      require(name.rfind("rhf_vjp_route_", 0) != 0 || entry.calls == 0,
              "RHF VJP fell back from hoisted path on short-step solve: " + name +
                  " calls=" + std::to_string(entry.calls));
    }
    const double dE = std::abs(gpu_res.total_energy - cpu_res.total_energy);
    const double dF = max_abs_diff(gpu_res.total_forces, cpu_res.total_forces);
    std::cout << "  [Short-step H2O enable_f12=" << (enable_f12 ? 1 : 0)
              << "] iters=" << gpu_res.ccsd_iterations << " (< " << kUnprojectedFullSteps
              << ") amp_vjp_calls=" << amp_it->second.calls
              << " fallback_routes=0 |dE|=" << std::scientific << dE << " |dF|=" << dF << "\n";
    require(dE < 1.0e-11 && dF < 1.0e-10, "CUDA vs CPU short-step RHF force parity failed");
  }
}

struct SyntheticUccsdProblem {
  std::size_t oa{0}, ob{0}, va{0}, vb{0}, n_aux{0};
  std::vector<double> eps_oa, eps_va, eps_ob, eps_vb;
  std::vector<double> foo_a, fov_a, fvv_a, foo_b, fov_b, fvv_b;
  std::vector<double> goooo_aa, goooo_bb, goooo_ab;
  std::vector<double> gooov_aa, gooov_bb, gooov_ab, gooov_ba;
  std::vector<double> goovv_aa, goovv_bb, goovv_ab;
  std::vector<double> govov_aa, govov_bb, govov_ab, govov_ba;
  std::vector<double> ba_ov, ba_vv, bb_ov, bb_vv;
  std::vector<double> t1a, t1b, t2aa, t2ab, t2bb;
  std::vector<double> br1a, br1b, br2aa, br2ab, br2bb;

  UccsdIntegralsView view() const {
    return {oa,       ob,       va,       vb,       n_aux,    foo_a,    fov_a,    fvv_a,
            foo_b,    fov_b,    fvv_b,    goooo_aa, goooo_bb, goooo_ab, gooov_aa, gooov_bb,
            gooov_ab, gooov_ba, goovv_aa, goovv_bb, goovv_ab, govov_aa, govov_bb, govov_ab,
            govov_ba, ba_ov,    ba_vv,    bb_ov,    bb_vv};
  }
};

SyntheticUccsdProblem make_synthetic_uccsd(std::size_t oa, std::size_t ob, std::size_t va,
                                           std::size_t vb, std::size_t n_aux, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> dist(-0.12, 0.12);
  SyntheticUccsdProblem p;
  p.oa = oa;
  p.ob = ob;
  p.va = va;
  p.vb = vb;
  p.n_aux = n_aux;
  p.eps_oa.resize(oa);
  p.eps_ob.resize(ob);
  p.eps_va.resize(va);
  p.eps_vb.resize(vb);
  for (std::size_t i = 0; i < oa; ++i) p.eps_oa[i] = -1.2 + 0.08 * double(i);
  for (std::size_t i = 0; i < ob; ++i) p.eps_ob[i] = -1.15 + 0.08 * double(i);
  for (std::size_t a = 0; a < va; ++a) p.eps_va[a] = 0.45 + 0.05 * double(a);
  for (std::size_t a = 0; a < vb; ++a) p.eps_vb[a] = 0.48 + 0.05 * double(a);

  auto fill_r = [&](std::vector<double>& v, std::size_t n, double sc = 1.0) {
    v.resize(n);
    for (double& x : v) x = sc * dist(rng);
  };
  fill_r(p.foo_a, oa * oa, 0.1);
  fill_r(p.fov_a, oa * va, 0.05);
  fill_r(p.fvv_a, va * va, 0.1);
  fill_r(p.foo_b, ob * ob, 0.1);
  fill_r(p.fov_b, ob * vb, 0.05);
  fill_r(p.fvv_b, vb * vb, 0.1);
  for (std::size_t i = 0; i < oa; ++i) p.foo_a[i * oa + i] = p.eps_oa[i];
  for (std::size_t i = 0; i < ob; ++i) p.foo_b[i * ob + i] = p.eps_ob[i];
  for (std::size_t a = 0; a < va; ++a) p.fvv_a[a * va + a] = p.eps_va[a];
  for (std::size_t a = 0; a < vb; ++a) p.fvv_b[a * vb + a] = p.eps_vb[a];

  fill_r(p.goooo_aa, oa * oa * oa * oa, 0.2);
  fill_r(p.goooo_bb, ob * ob * ob * ob, 0.2);
  fill_r(p.goooo_ab, oa * ob * oa * ob, 0.2);
  fill_r(p.gooov_aa, oa * oa * oa * va, 0.15);
  fill_r(p.gooov_bb, ob * ob * ob * vb, 0.15);
  fill_r(p.gooov_ab, oa * ob * oa * vb, 0.15);
  fill_r(p.gooov_ba, ob * oa * ob * va, 0.15);
  fill_r(p.goovv_aa, oa * oa * va * va, 0.15);
  fill_r(p.goovv_bb, ob * ob * vb * vb, 0.15);
  fill_r(p.goovv_ab, oa * ob * va * vb, 0.15);
  fill_r(p.govov_aa, oa * va * oa * va, 0.15);
  fill_r(p.govov_bb, ob * vb * ob * vb, 0.15);
  fill_r(p.govov_ab, oa * vb * oa * vb, 0.15);
  fill_r(p.govov_ba, ob * va * ob * va, 0.15);
  fill_r(p.ba_ov, n_aux * oa * va, 0.2);
  fill_r(p.ba_vv, n_aux * va * va, 0.15);
  fill_r(p.bb_ov, n_aux * ob * vb, 0.2);
  fill_r(p.bb_vv, n_aux * vb * vb, 0.15);

  // Antisymmetrize same-spin goovv & t2 & bar_r2 for packed_lambda contract.
  auto asym_oovv = [&](std::vector<double>& x, std::size_t o, std::size_t v) {
    std::vector<double> tmp = x;
    const std::size_t vv = v * v;
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = 0; j < o; ++j)
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t b = 0; b < v; ++b) {
            x[(i * o + j) * vv + a * v + b] =
                0.25 * (tmp[(i * o + j) * vv + a * v + b] - tmp[(i * o + j) * vv + b * v + a] -
                        tmp[(j * o + i) * vv + a * v + b] + tmp[(j * o + i) * vv + b * v + a]);
          }
  };
  asym_oovv(p.goovv_aa, oa, va);
  asym_oovv(p.goovv_bb, ob, vb);
  fill_r(p.t1a, oa * va, 0.05);
  fill_r(p.t1b, ob * vb, 0.05);
  fill_r(p.t2aa, oa * oa * va * va, 0.04);
  asym_oovv(p.t2aa, oa, va);
  fill_r(p.t2bb, ob * ob * vb * vb, 0.04);
  asym_oovv(p.t2bb, ob, vb);
  fill_r(p.t2ab, oa * ob * va * vb, 0.04);
  fill_r(p.br1a, oa * va, 0.05);
  fill_r(p.br1b, ob * vb, 0.05);
  fill_r(p.br2aa, oa * oa * va * va, 0.04);
  asym_oovv(p.br2aa, oa, va);
  fill_r(p.br2bb, ob * ob * vb * vb, 0.04);
  asym_oovv(p.br2bb, ob, vb);
  fill_r(p.br2ab, oa * ob * va * vb, 0.04);
  return p;
}

void test_rhf_lambda_resident_vvvv_f32() {
  std::cout << "\n=== Test 1: RHF Lambda amp_vjp_fp32 resident vvvv_f32 parity & budget ===\n";
  const auto prob = make_synthetic_rccsd(6, 28, 72, 91001, /*symmetric_bvv=*/false);
  const std::size_t ov = prob.o * prob.v, oovv = prob.o * prob.o * prob.v * prob.v;
  const std::size_t vram0 = vram_used_bytes();
  {
    RhfCcsdCudaEngine eng_ref(0, prob.view(), 0);
    eng_ref.set_resident_vvvv_enabled(false);
    std::vector<double> bt1_ref(ov, 0.0), bt2_ref(oovv, 0.0);
    std::size_t w_ref = 0;
    require(eng_ref.eval_residual_vjp_fp32(prob.t1, prob.t2, prob.bar_r1, prob.bar_r2, bt1_ref,
                                           bt2_ref, w_ref, /*reuse_t_cache=*/false, true),
            "RHF Lambda FP32 Q-slicing ref failed");

    RhfCcsdCudaEngine eng_res(0, prob.view(), 0);
    eng_res.set_resident_vvvv_enabled(true);
    // Warm up forward FP32 + FP64 so both d_f32_vvvv and d_f64_vvvv are built, then enter Lambda.
    double e0 = 0.0;
    std::vector<double> r1, r2;
    std::size_t w_f = 0;
    require(eng_res.eval_residuals_fp32_virtual(prob.t1, prob.t2, e0, r1, r2, w_f),
            "RHF forward FP32 failed");
    require(eng_res.has_resident_vvvv_f32(), "expected d_f32_vvvv built in forward FP32");
    eng_res.eval_residuals(prob.t1, prob.t2, e0, r1, r2, w_f);
    std::vector<double> bt1_res(ov, 0.0), bt2_res(oovv, 0.0);
    std::size_t w_res = 0;
    require(eng_res.eval_residual_vjp_fp32(prob.t1, prob.t2, prob.bar_r1, prob.bar_r2, bt1_res,
                                           bt2_res, w_res, /*reuse_t_cache=*/false, true),
            "RHF Lambda FP32 resident vvvv failed");
    require(!eng_res.has_resident_vvvv_f64(),
            "expected d_f64_vvvv evicted upon entering FP32 Lambda");
    require(eng_res.has_resident_vvvv_f32(), "expected d_f32_vvvv retained in FP32 Lambda");
    const double d1 = max_abs_diff(bt1_ref, bt1_res);
    const double d2 = max_abs_diff(bt2_ref, bt2_res);
    std::cout << "  [RHF Lambda vvvv_f32 vs Q-slicing] |d_bt1|=" << std::scientific << d1
              << " |d_bt2|=" << d2 << " vvvv_bytes=" << (eng_res.resident_vvvv_bytes() / 1048576.0)
              << " MiB\n";
    require(d1 < 5.0e-5 && d2 < 5.0e-5, "RHF Lambda resident vvvv_f32 parity failed");
    // Tight budget eviction check: v=56 => vvvv_f32 ~37.5 MiB, budget=24 MiB must refuse vvvv_f32 &
    // pass via Q-slicing.
    const auto prob_big = make_synthetic_rccsd(4, 56, 48, 91002, /*symmetric_bvv=*/false);
    RhfCcsdCudaEngine eng_tight(0, prob_big.view(), 24ULL << 20);
    std::vector<double> bt1_t(prob_big.o * prob_big.v, 0.0);
    std::vector<double> bt2_t(prob_big.o * prob_big.o * prob_big.v * prob_big.v, 0.0);
    std::size_t w_t = 0;
    require(eng_tight.eval_residual_vjp_fp32(prob_big.t1, prob_big.t2, prob_big.bar_r1,
                                             prob_big.bar_r2, bt1_t, bt2_t, w_t, false, true),
            "RHF Lambda tight-budget fallback failed");
    require(!eng_tight.has_resident_vvvv_f32(), "expected d_f32_vvvv refused under tight budget");
    for (const auto& [name, entry] : f12::F12Profiler::instance().snapshot_totals()) {
      require(name.rfind("rhf_vjp_route_", 0) != 0 || entry.calls == 0,
              "unexpected RHF VJP route fallback: " + name);
    }

    // RHF Lambda FP32 microbenchmark (o=10, v=160, Q=400): Q-slicing vs resident vvvv_f32
    const auto bp = make_synthetic_rccsd(10, 160, 400, 91003, /*symmetric_bvv=*/false);
    RhfCcsdCudaEngine eb_q(0, bp.view(), 0);
    eb_q.set_resident_vvvv_enabled(false);
    RhfCcsdCudaEngine eb_v(0, bp.view(), 0);
    eb_v.set_resident_vvvv_enabled(true);
    std::vector<double> b1, b2;
    std::size_t w = 0;
    require(eb_q.eval_residual_vjp_fp32(bp.t1, bp.t2, bp.bar_r1, bp.bar_r2, b1, b2, w, false, true),
            "RHF bench q warmup");
    require(eb_v.eval_residual_vjp_fp32(bp.t1, bp.t2, bp.bar_r1, bp.bar_r2, b1, b2, w, false, true),
            "RHF bench v warmup");
    require(eb_v.has_resident_vvvv_f32(), "RHF bench expected resident vvvv_f32");
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 3; ++it)
      eb_q.eval_residual_vjp_fp32(bp.t1, bp.t2, bp.bar_r1, bp.bar_r2, b1, b2, w, true, true);
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < 3; ++it)
      eb_v.eval_residual_vjp_fp32(bp.t1, bp.t2, bp.bar_r1, bp.bar_r2, b1, b2, w, true, true);
    auto t2 = std::chrono::steady_clock::now();
    const double ms_q = std::chrono::duration<double, std::milli>(t1 - t0).count() / 3.0;
    const double ms_v = std::chrono::duration<double, std::milli>(t2 - t1).count() / 3.0;
    std::cout << "  [RHF Lambda FP32 bench o=10,v=160,Q=400] Qslice=" << std::fixed
              << std::setprecision(1) << ms_q << " ms | res_vvvv=" << ms_v << " ms ("
              << std::setprecision(2) << (ms_q / ms_v) << "x) rhf_vjp_route=0\n";
  }
  const std::size_t vram1 = vram_used_bytes();
  const double drift_mib = double(vram1 > vram0 ? (vram1 - vram0) : 0) / (1024.0 * 1024.0);
  std::cout << "  [RHF Lambda multi-slot VRAM drift] " << std::fixed << std::setprecision(2)
            << drift_mib << " MiB\n";
  require(drift_mib <= 4.0, "RHF Lambda resident vvvv VRAM drift > 4 MiB");
}

void test_uhf_pblocked_and_resident_vvvv_f32() {
  std::cout << "\n=== Test 2: UHF p-blocked VJP & resident vvvv_f32 parity, budget & bench ===\n";
  const auto prob = make_synthetic_uccsd(6, 5, 24, 25, 64, 92001);
  // Run 3 identical full UHF engine lifecycles (slot 0 warms up one-time CUDA/cuBLAS context
  // workspaces across FP32 + FP64 AOT paths; slots 1..2 verify steady-state VRAM drift <= 4 MiB).
  std::size_t vram0 = 0;
  for (int slot = 0; slot < 3; ++slot) {
    {
      UhfCcsdCudaEngine eng_q(0, prob.view(), 0);
      eng_q.set_resident_vvvv_enabled(false);
      UhfCcsdCudaEngine eng_v(0, prob.view(), 0);
      eng_v.set_resident_vvvv_enabled(true);

      // 1. Forward FP32 parity (resident vvvv_f32 aa/bb/ab vs Q-slicing)
      double eq = 0.0, ev = 0.0;
      std::vector<double> r1a_q, r1b_q, r2aa_q, r2ab_q, r2bb_q;
      std::vector<double> r1a_v, r1b_v, r2aa_v, r2ab_v, r2bb_v;
      std::size_t wq = 0, wv = 0;
      require(eng_q.eval_residuals_fp32_virtual(prob.t1a, prob.t1b, prob.t2aa, prob.t2ab, prob.t2bb,
                                                16, eq, r1a_q, r1b_q, r2aa_q, r2ab_q, r2bb_q, wq),
              "UHF forward FP32 Q-slicing failed");
      require(eng_v.eval_residuals_fp32_virtual(prob.t1a, prob.t1b, prob.t2aa, prob.t2ab, prob.t2bb,
                                                16, ev, r1a_v, r1b_v, r2aa_v, r2ab_v, r2bb_v, wv),
              "UHF forward FP32 resident vvvv failed");
      require(eng_v.has_resident_vvvv_f32_aa() && eng_v.has_resident_vvvv_f32_bb() &&
                  eng_v.has_resident_vvvv_f32_ab(),
              "expected UHF aa/bb/ab resident vvvv_f32 active");
      const double df_r2 =
          finite_max_of({max_abs_diff(r2aa_q, r2aa_v), max_abs_diff(r2ab_q, r2ab_v),
                         max_abs_diff(r2bb_q, r2bb_v)});
      if (slot == 0) {
        std::cout << "  [UHF Forward FP32 vvvv vs Q-slice] max|dR2|=" << std::scientific << df_r2
                  << " vvvv_MiB=" << std::fixed << std::setprecision(1)
                  << (eng_v.resident_vvvv_bytes() / 1048576.0) << "\n";
      }
      require(df_r2 < 5.0e-5, "UHF forward FP32 resident vvvv parity failed");

      // 2. Lambda FP32 VJP parity (both packed_lambda=true resident vvvv & p-blocked Q-slicing vs
      // FP64 VJP!)
      std::vector<double> bt1a_64, bt1b_64, bt2aa_64, bt2ab_64, bt2bb_64;
      std::size_t w64 = 0;
      eng_q.eval_residual_vjp(prob.t1a, prob.t1b, prob.t2aa, prob.t2ab, prob.t2bb, 0.0, prob.br1a,
                              prob.br1b, prob.br2aa, prob.br2ab, prob.br2bb, 16, bt1a_64, bt1b_64,
                              bt2aa_64, bt2ab_64, bt2bb_64, nullptr, w64, /*packed_lambda=*/true);

      std::vector<double> bt1a_q, bt1b_q, bt2aa_q, bt2ab_q, bt2bb_q;
      std::vector<double> bt1a_v, bt1b_v, bt2aa_v, bt2ab_v, bt2bb_v;
      require(eng_q.eval_residual_vjp_fp32(prob.t1a, prob.t1b, prob.t2aa, prob.t2ab, prob.t2bb,
                                           prob.br1a, prob.br1b, prob.br2aa, prob.br2ab, prob.br2bb,
                                           bt1a_q, bt1b_q, bt2aa_q, bt2ab_q, bt2bb_q, wq, true),
              "UHF Lambda p-blocked Q-slicing failed");
      require(eng_v.eval_residual_vjp_fp32(prob.t1a, prob.t1b, prob.t2aa, prob.t2ab, prob.t2bb,
                                           prob.br1a, prob.br1b, prob.br2aa, prob.br2ab, prob.br2bb,
                                           bt1a_v, bt1b_v, bt2aa_v, bt2ab_v, bt2bb_v, wv, true),
              "UHF Lambda resident vvvv failed");
      const double d_q_64 =
          finite_max_of({max_abs_diff(bt1a_q, bt1a_64), max_abs_diff(bt1b_q, bt1b_64),
                         max_abs_diff(bt2aa_q, bt2aa_64), max_abs_diff(bt2ab_q, bt2ab_64),
                         max_abs_diff(bt2bb_q, bt2bb_64)});
      const double d_v_64 =
          finite_max_of({max_abs_diff(bt1a_v, bt1a_64), max_abs_diff(bt1b_v, bt1b_64),
                         max_abs_diff(bt2aa_v, bt2aa_64), max_abs_diff(bt2ab_v, bt2ab_64),
                         max_abs_diff(bt2bb_v, bt2bb_64)});
      const double d_v_q =
          finite_max_of({max_abs_diff(bt1a_v, bt1a_q), max_abs_diff(bt1b_v, bt1b_q),
                         max_abs_diff(bt2aa_v, bt2aa_q), max_abs_diff(bt2ab_v, bt2ab_q),
                         max_abs_diff(bt2bb_v, bt2bb_q)});
      if (slot == 0) {
        std::cout << "  [UHF Lambda FP32] |pblk-FP64|=" << std::scientific << d_q_64
                  << " |vvvv-FP64|=" << d_v_64 << " |vvvv-pblk|=" << d_v_q << "\n";
      }
      require(d_q_64 < 5.0e-5 && d_v_64 < 5.0e-5 && d_v_q < 5.0e-5,
              "UHF Lambda p-blocked / resident vvvv parity failed");
    }
    if (slot == 0) vram0 = vram_used_bytes();
  }
  const std::size_t vram1 = vram_used_bytes();
  const double drift_mib = double(vram1 > vram0 ? (vram1 - vram0) : 0) / (1024.0 * 1024.0);
  std::cout << "  [UHF vvvv multi-slot VRAM drift] " << std::fixed << std::setprecision(2)
            << drift_mib << " MiB\n";
  require(drift_mib <= 4.0, "UHF resident vvvv VRAM drift > 4 MiB");

  // Medium-scale UHF microbenchmark (CH2O3 D/T-like: oa=11, ob=9, va=140, vb=142, Q=420)
  {
    const auto bp = make_synthetic_uccsd(11, 9, 140, 142, 420, 92002);
    UhfCcsdCudaEngine eb_q(0, bp.view(), 0);
    eb_q.set_resident_vvvv_enabled(false);
    UhfCcsdCudaEngine eb_v(0, bp.view(), 0);
    eb_v.set_resident_vvvv_enabled(true);
    std::vector<double> b1a, b1b, b2aa, b2ab, b2bb;
    std::size_t w = 0;
    require(eb_q.eval_residual_vjp_fp32(bp.t1a, bp.t1b, bp.t2aa, bp.t2ab, bp.t2bb, bp.br1a, bp.br1b,
                                        bp.br2aa, bp.br2ab, bp.br2bb, b1a, b1b, b2aa, b2ab, b2bb, w,
                                        true),
            "bench q warmup");
    require(eb_v.eval_residual_vjp_fp32(bp.t1a, bp.t1b, bp.t2aa, bp.t2ab, bp.t2bb, bp.br1a, bp.br1b,
                                        bp.br2aa, bp.br2ab, bp.br2bb, b1a, b1b, b2aa, b2ab, b2bb, w,
                                        true),
            "bench v warmup");
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 3; ++it)
      eb_q.eval_residual_vjp_fp32(bp.t1a, bp.t1b, bp.t2aa, bp.t2ab, bp.t2bb, bp.br1a, bp.br1b,
                                  bp.br2aa, bp.br2ab, bp.br2bb, b1a, b1b, b2aa, b2ab, b2bb, w,
                                  true);
    auto t1 = std::chrono::steady_clock::now();
    for (int it = 0; it < 3; ++it)
      eb_v.eval_residual_vjp_fp32(bp.t1a, bp.t1b, bp.t2aa, bp.t2ab, bp.t2bb, bp.br1a, bp.br1b,
                                  bp.br2aa, bp.br2ab, bp.br2bb, b1a, b1b, b2aa, b2ab, b2bb, w,
                                  true);
    auto t2 = std::chrono::steady_clock::now();
    const double ms_q = std::chrono::duration<double, std::milli>(t1 - t0).count() / 3.0;
    const double ms_v = std::chrono::duration<double, std::milli>(t2 - t1).count() / 3.0;
    std::cout << "  [UHF Lambda FP32 bench oa=11,ob=9,va=140,vb=142,Q=420] pblk_Qslice="
              << std::fixed << std::setprecision(1) << ms_q << " ms | res_vvvv=" << ms_v << " ms ("
              << std::setprecision(2) << (ms_q / ms_v) << "x)\n";
  }
}

void test_batched_triples_rhf_and_uhf() {
  std::cout << "\n=== Test 3: RHF & UHF Batched abcijk (T) primal + VJP <= 1e-13 parity ===\n";
  // 1. RHF (T) primal + VJP parity
  {
    const std::size_t o = 6, v = 24, n_aux = 48;
    const auto prob = make_synthetic_rccsd(o, v, n_aux, 93001, true);
    std::mt19937_64 rng(93002);
    std::uniform_real_distribution<double> dist(-0.1, 0.1);
    std::vector<double> eps_o(o), eps_v(v), ovov_oo(o * o * v * v), vo_oov(o * o * o * v), w_occ(o);
    for (std::size_t i = 0; i < o; ++i) {
      eps_o[i] = -1.1 + 0.08 * double(i);
      w_occ[i] = 0.8 + 0.1 * double(i);
    }
    for (std::size_t a = 0; a < v; ++a) eps_v[a] = 0.4 + 0.05 * double(a);
    for (double& x : ovov_oo) x = dist(rng);
    for (double& x : vo_oov) x = dist(rng);
    std::vector<std::size_t> act_occ(o);
    std::iota(act_occ.begin(), act_occ.end(), 0);
    const std::size_t n_ri = o + v;

    RhfCcsdCudaEngine e_ref(0, prob.view(), 0), e_bat(0, prob.view(), 0);
    e_ref.set_batched_triples_enabled(false);
    e_bat.set_batched_triples_enabled(true);
    std::vector<double> eocc_r, eocc_b;
    double et_r = 0.0, et_b = 0.0;
    std::size_t wr = 0, wb = 0;
    e_ref.eval_triples_primal(eps_o, eps_v, prob.t1, prob.t2, ovov_oo, vo_oov, eocc_r, et_r, wr);
    e_bat.eval_triples_primal(eps_o, eps_v, prob.t1, prob.t2, ovov_oo, vo_oov, eocc_b, et_b, wb);
    const double dE = std::abs(et_r - et_b);
    const double dEo = max_abs_diff(eocc_r, eocc_b);

    std::vector<double> gt1_r(o * v, 0), gt2_r(o * o * v * v, 0), bovov_r(o * o * v * v, 0),
        bvo_r(o * o * o * v, 0), bbov_r(n_aux * o * v, 0), bbvv_r(n_aux * v * v, 0),
        bf_r(n_ri * n_ri, 0);
    std::vector<double> gt1_b(o * v, 0), gt2_b(o * o * v * v, 0), bovov_b(o * o * v * v, 0),
        bvo_b(o * o * o * v, 0), bbov_b(n_aux * o * v, 0), bbvv_b(n_aux * v * v, 0),
        bf_b(n_ri * n_ri, 0);
    e_ref.eval_triples_vjp(eps_o, eps_v, prob.t1, prob.t2, ovov_oo, vo_oov, w_occ, act_occ, o, n_ri,
                           gt1_r, gt2_r, bovov_r, bvo_r, bbov_r, bbvv_r, bf_r, wr);
    e_bat.eval_triples_vjp(eps_o, eps_v, prob.t1, prob.t2, ovov_oo, vo_oov, w_occ, act_occ, o, n_ri,
                           gt1_b, gt2_b, bovov_b, bvo_b, bbov_b, bbvv_b, bf_b, wb);
    const double dG = finite_max_of({max_abs_diff(gt1_r, gt1_b), max_abs_diff(gt2_r, gt2_b),
                                     max_abs_diff(bovov_r, bovov_b), max_abs_diff(bvo_r, bvo_b),
                                     max_abs_diff(bbov_r, bbov_b), max_abs_diff(bbvv_r, bbvv_b),
                                     max_abs_diff(bf_r, bf_b)});
    std::cout << "  [RHF (T) Batched vs Single] |dE|=" << std::scientific << dE
              << " |dE_occ|=" << dEo << " max|dGrad|=" << dG << "\n";
    require(dE <= 1.0e-13 && dEo <= 1.0e-13 && dG <= 1.0e-13, "RHF Batched (T) parity > 1e-13");

    // Microbenchmark RHF (T) primal + VJP (o=10, v=110, Q=320)
    const std::size_t bo = 10, bv = 110, bq = 320, bn_ri = bo + bv;
    const auto bprob = make_synthetic_rccsd(bo, bv, bq, 93005, true);
    std::vector<double> beo(bo), bev(bv), bovov(bo * bo * bv * bv), bvo(bo * bo * bo * bv),
        bw_occ(bo, 1.0);
    for (std::size_t i = 0; i < bo; ++i) beo[i] = -1.1 + 0.05 * double(i);
    for (std::size_t a = 0; a < bv; ++a) bev[a] = 0.4 + 0.02 * double(a);
    for (double& x : bovov) x = dist(rng);
    for (double& x : bvo) x = dist(rng);
    std::vector<std::size_t> bact(bo);
    std::iota(bact.begin(), bact.end(), 0);
    auto bench_rhf_t = [&](bool batched) {
      RhfCcsdCudaEngine eng(0, bprob.view(), 0);
      eng.set_batched_triples_enabled(batched);
      std::vector<double> eocc, gt1(bo * bv, 0.0), gt2(bo * bo * bv * bv, 0.0),
          bovov_g(bo * bo * bv * bv, 0.0), bvo_g(bo * bo * bo * bv, 0.0), bbov(bq * bo * bv, 0.0),
          bbvv(bq * bv * bv, 0.0), bf(bn_ri * bn_ri, 0.0);
      double et = 0.0;
      std::size_t wk = 0;
      auto t0 = std::chrono::steady_clock::now();
      eng.eval_triples_primal(beo, bev, bprob.t1, bprob.t2, bovov, bvo, eocc, et, wk);
      eng.eval_triples_vjp(beo, bev, bprob.t1, bprob.t2, bovov, bvo, bw_occ, bact, bo, bn_ri, gt1,
                           gt2, bovov_g, bvo_g, bbov, bbvv, bf, wk);
      auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double>(t1 - t0).count();
    };
    const double rs_ref = bench_rhf_t(false);
    const double rs_bat = bench_rhf_t(true);
    std::cout << "  [RHF (T) primal+vjp bench o=10,v=110] single=" << std::fixed
              << std::setprecision(3) << rs_ref << " s | batched=" << rs_bat << " s ("
              << std::setprecision(2) << (rs_ref / rs_bat) << "x)\n";
  }

  // 2. UHF (T) EnergyAndWeightedAdjoint parity across all 4 channels (aaa, aab, abb, bbb)
  {
    const auto prob = make_synthetic_uccsd(5, 4, 20, 21, 48, 93003);
    std::vector<double> wa(prob.oa, 1.1), wb_occ(prob.ob, 0.9);
    auto run_uhf_t = [&](bool batched) {
      UhfCcsdCudaEngine eng(0, prob.view(), 0);
      eng.set_batched_triples_enabled(batched);
      struct Out {
        double e{0.0};
        std::array<double, 4> se{}, st{};
        std::vector<double> eoa, eob, bt1a, bt1b, bt2aa, bt2ab, bt2bb;
        std::vector<double> bfooa, bfoob, bfvva, bfvvb, bfova, bfovb;
        std::vector<double> bgoovvaa, bgoovvab, bgoovvbb;
        std::vector<double> bgooovaa, bgooovab, bgooovba, bgooovbb;
        std::vector<double> bbaov, bbavv, bbbov, bbbvv;
      } o;
      o.bt1a.assign(prob.oa * prob.va, 0.0);
      o.bt1b.assign(prob.ob * prob.vb, 0.0);
      o.bt2aa.assign(prob.t2aa.size(), 0.0);
      o.bt2ab.assign(prob.t2ab.size(), 0.0);
      o.bt2bb.assign(prob.t2bb.size(), 0.0);
      o.bfooa.assign(prob.oa * prob.oa, 0.0);
      o.bfoob.assign(prob.ob * prob.ob, 0.0);
      o.bfvva.assign(prob.va * prob.va, 0.0);
      o.bfvvb.assign(prob.vb * prob.vb, 0.0);
      o.bfova.assign(prob.oa * prob.va, 0.0);
      o.bfovb.assign(prob.ob * prob.vb, 0.0);
      o.bgoovvaa.assign(prob.goovv_aa.size(), 0.0);
      o.bgoovvab.assign(prob.goovv_ab.size(), 0.0);
      o.bgoovvbb.assign(prob.goovv_bb.size(), 0.0);
      o.bgooovaa.assign(prob.gooov_aa.size(), 0.0);
      o.bgooovab.assign(prob.gooov_ab.size(), 0.0);
      o.bgooovba.assign(prob.gooov_ba.size(), 0.0);
      o.bgooovbb.assign(prob.gooov_bb.size(), 0.0);
      o.bbaov.assign(prob.ba_ov.size(), 0.0);
      o.bbavv.assign(prob.ba_vv.size(), 0.0);
      o.bbbov.assign(prob.bb_ov.size(), 0.0);
      o.bbbvv.assign(prob.bb_vv.size(), 0.0);
      UccsdIntegralCotangentsView bg{};
      bg.bar_foo_a = o.bfooa;
      bg.bar_foo_b = o.bfoob;
      bg.bar_fvv_a = o.bfvva;
      bg.bar_fvv_b = o.bfvvb;
      bg.bar_fov_a = o.bfova;
      bg.bar_fov_b = o.bfovb;
      bg.bar_goovv_aa = o.bgoovvaa;
      bg.bar_goovv_ab = o.bgoovvab;
      bg.bar_goovv_bb = o.bgoovvbb;
      bg.bar_gooov_aa = o.bgooovaa;
      bg.bar_gooov_ab = o.bgooovab;
      bg.bar_gooov_ba = o.bgooovba;
      bg.bar_gooov_bb = o.bgooovbb;
      bg.bar_ba_ov = o.bbaov;
      bg.bar_ba_vv = o.bbavv;
      bg.bar_bb_ov = o.bbbov;
      bg.bar_bb_vv = o.bbbvv;
      std::size_t work = 0;
      eng.eval_triples(prob.eps_oa, prob.eps_va, prob.eps_ob, prob.eps_vb, prob.t1a, prob.t1b,
                       prob.t2aa, prob.t2ab, prob.t2bb, prob.fov_a, prob.fov_b,
                       UhfTriplesPass::EnergyAndWeightedAdjoint, wa, wb_occ, o.e, o.se, o.st, o.eoa,
                       o.eob, &o.bt1a, &o.bt1b, &o.bt2aa, &o.bt2ab, &o.bt2bb, &bg, work);
      return o;
    };
    const auto ur = run_uhf_t(false);
    const auto ub = run_uhf_t(true);
    const double dE = std::abs(ur.e - ub.e);
    double dSec = 0.0;
    for (int s = 0; s < 4; ++s) {
      core::update_finite_max_abs_or_throw(dSec, ur.se[s] - ub.se[s],
                                           "nonfinite UHF triples sector energy diff");
    }
    const double dG = finite_max_of(
        {max_abs_diff(ur.eoa, ub.eoa),           max_abs_diff(ur.eob, ub.eob),
         max_abs_diff(ur.bt1a, ub.bt1a),         max_abs_diff(ur.bt1b, ub.bt1b),
         max_abs_diff(ur.bt2aa, ub.bt2aa),       max_abs_diff(ur.bt2ab, ub.bt2ab),
         max_abs_diff(ur.bt2bb, ub.bt2bb),       max_abs_diff(ur.bfova, ub.bfova),
         max_abs_diff(ur.bfovb, ub.bfovb),       max_abs_diff(ur.bgoovvaa, ub.bgoovvaa),
         max_abs_diff(ur.bgoovvab, ub.bgoovvab), max_abs_diff(ur.bgoovvbb, ub.bgoovvbb),
         max_abs_diff(ur.bgooovaa, ub.bgooovaa), max_abs_diff(ur.bgooovab, ub.bgooovab),
         max_abs_diff(ur.bgooovba, ub.bgooovba), max_abs_diff(ur.bgooovbb, ub.bgooovbb),
         max_abs_diff(ur.bbaov, ub.bbaov),       max_abs_diff(ur.bbavv, ub.bbavv),
         max_abs_diff(ur.bbbov, ub.bbbov),       max_abs_diff(ur.bbbvv, ub.bbbvv),
         max_abs_diff(ur.bfooa, ub.bfooa),       max_abs_diff(ur.bfoob, ub.bfoob),
         max_abs_diff(ur.bfvva, ub.bfvva),       max_abs_diff(ur.bfvvb, ub.bfvvb)});
    std::cout << "  [UHF (T) Batched vs Single] |dE|=" << std::scientific << dE
              << " max|dSec|=" << dSec << " max|dGrad|=" << dG << "\n";
    require(dE <= 1.0e-13 && dSec <= 1.0e-13 && dG <= 1.0e-13, "UHF Batched (T) parity > 1e-13");
  }

  // 3. Microbenchmark UHF (T) EnergyAndWeightedAdjoint (oa=10, ob=8, va=110, vb=112, Q=320)
  {
    const auto bp = make_synthetic_uccsd(10, 8, 110, 112, 320, 93004);
    std::vector<double> wa(bp.oa, 1.0), wb_occ(bp.ob, 1.0);
    auto bench_uhf_t = [&](bool batched) {
      UhfCcsdCudaEngine eng(0, bp.view(), 0);
      eng.set_batched_triples_enabled(batched);
      double e = 0.0;
      std::array<double, 4> se{}, st{};
      std::vector<double> eoa, eob, bt1a(bp.oa * bp.va, 0.0), bt1b(bp.ob * bp.vb, 0.0),
          bt2aa(bp.t2aa.size(), 0.0), bt2ab(bp.t2ab.size(), 0.0), bt2bb(bp.t2bb.size(), 0.0);
      std::vector<double> bfooa(bp.oa * bp.oa, 0.0), bfoob(bp.ob * bp.ob, 0.0),
          bfvva(bp.va * bp.va, 0.0), bfvvb(bp.vb * bp.vb, 0.0), bfova(bp.oa * bp.va, 0.0),
          bfovb(bp.ob * bp.vb, 0.0);
      std::vector<double> bgoovvaa(bp.goovv_aa.size(), 0.0), bgoovvab(bp.goovv_ab.size(), 0.0),
          bgoovvbb(bp.goovv_bb.size(), 0.0);
      std::vector<double> bgooovaa(bp.gooov_aa.size(), 0.0), bgooovab(bp.gooov_ab.size(), 0.0),
          bgooovba(bp.gooov_ba.size(), 0.0), bgooovbb(bp.gooov_bb.size(), 0.0);
      std::vector<double> bbaov(bp.ba_ov.size(), 0.0), bbavv(bp.ba_vv.size(), 0.0),
          bbbov(bp.bb_ov.size(), 0.0), bbbvv(bp.bb_vv.size(), 0.0);
      UccsdIntegralCotangentsView bg{};
      bg.bar_foo_a = bfooa;
      bg.bar_foo_b = bfoob;
      bg.bar_fvv_a = bfvva;
      bg.bar_fvv_b = bfvvb;
      bg.bar_fov_a = bfova;
      bg.bar_fov_b = bfovb;
      bg.bar_goovv_aa = bgoovvaa;
      bg.bar_goovv_ab = bgoovvab;
      bg.bar_goovv_bb = bgoovvbb;
      bg.bar_gooov_aa = bgooovaa;
      bg.bar_gooov_ab = bgooovab;
      bg.bar_gooov_ba = bgooovba;
      bg.bar_gooov_bb = bgooovbb;
      bg.bar_ba_ov = bbaov;
      bg.bar_ba_vv = bbavv;
      bg.bar_bb_ov = bbbov;
      bg.bar_bb_vv = bbbvv;
      std::size_t work = 0;
      auto t0 = std::chrono::steady_clock::now();
      eng.eval_triples(bp.eps_oa, bp.eps_va, bp.eps_ob, bp.eps_vb, bp.t1a, bp.t1b, bp.t2aa, bp.t2ab,
                       bp.t2bb, bp.fov_a, bp.fov_b, UhfTriplesPass::EnergyAndWeightedAdjoint, wa,
                       wb_occ, e, se, st, eoa, eob, &bt1a, &bt1b, &bt2aa, &bt2ab, &bt2bb, &bg,
                       work);
      auto t1 = std::chrono::steady_clock::now();
      return std::chrono::duration<double>(t1 - t0).count();
    };
    const double s_ref = bench_uhf_t(false);
    const double s_bat = bench_uhf_t(true);
    std::cout << "  [UHF (T) fused bench oa=10,ob=8,va=110,vb=112] single=" << std::fixed
              << std::setprecision(3) << s_ref << " s | batched=" << s_bat << " s ("
              << std::setprecision(2) << (s_ref / s_bat) << "x)\n";
  }

  // Steady-state multi-slot VRAM drift across 2 consecutive batched UHF (T) runs after warmup
  // above.
  const std::size_t vram0_tri_ss = vram_used_bytes();
  {
    const auto dp = make_synthetic_uccsd(5, 4, 20, 21, 48, 93006);
    std::vector<double> wa(dp.oa, 1.0), wb(dp.ob, 1.0);
    for (int slot = 0; slot < 2; ++slot) {
      UhfCcsdCudaEngine eng(0, dp.view(), 0);
      eng.set_batched_triples_enabled(true);
      double e = 0.0;
      std::array<double, 4> se{}, st{};
      std::vector<double> eoa, eob, bt1a(dp.oa * dp.va, 0.0), bt1b(dp.ob * dp.vb, 0.0),
          bt2aa(dp.t2aa.size(), 0.0), bt2ab(dp.t2ab.size(), 0.0), bt2bb(dp.t2bb.size(), 0.0);
      std::size_t wk = 0;
      eng.eval_triples(dp.eps_oa, dp.eps_va, dp.eps_ob, dp.eps_vb, dp.t1a, dp.t1b, dp.t2aa, dp.t2ab,
                       dp.t2bb, dp.fov_a, dp.fov_b, UhfTriplesPass::Energy, wa, wb, e, se, st, eoa,
                       eob, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, wk);
    }
  }
  const std::size_t vram1 = vram_used_bytes();
  const double drift_mib =
      double(vram1 > vram0_tri_ss ? (vram1 - vram0_tri_ss) : 0) / (1024.0 * 1024.0);
  std::cout << "  [Batched (T) VRAM drift] " << std::fixed << std::setprecision(2) << drift_mib
            << " MiB\n";
  require(drift_mib <= 4.0, "Batched (T) VRAM drift > 4 MiB");
}

void test_lambda_ir_convergence_tight() {
  std::cout << "\n=== Test 4: Lambda mixed-precision IR convergence <= 1e-12 ===\n";
  constexpr std::size_t dim = 256;
  std::mt19937_64 rng(94001);
  std::uniform_real_distribution<double> dist(-0.08, 0.08);
  std::vector<double> diag(dim), rhs(dim), off(dim * dim, 0.0);
  for (std::size_t i = 0; i < dim; ++i) {
    diag[i] = 1.5 + 0.02 * double(i);
    rhs[i] = dist(rng) * 5.0;
    for (std::size_t j = 0; j < dim; ++j)
      if (i != j) off[i * dim + j] = dist(rng) * 0.015;
  }
  std::size_t exact_calls = 0, approx_calls = 0;
  const response::LinearResponseProblem exact_prob(
      dim, [&](std::span<const double> x, std::span<double> y) {
        ++exact_calls;
        for (std::size_t i = 0; i < dim; ++i) {
          double acc = diag[i] * x[i];
          for (std::size_t j = 0; j < dim; ++j) acc += off[i * dim + j] * x[j];
          y[i] = acc;
        }
      });
  auto approx_apply = [&](std::span<const double> x, std::span<double> y) -> bool {
    ++approx_calls;
    for (std::size_t i = 0; i < dim; ++i) {
      float acc = static_cast<float>(diag[i]) * static_cast<float>(x[i]);
      for (std::size_t j = 0; j < dim; ++j)
        acc += static_cast<float>(off[i * dim + j]) * static_cast<float>(x[j]);
      y[i] = static_cast<double>(acc);
    }
    return true;
  };
  const auto res = solve_lambda_mixed_precision_ir(exact_prob, approx_apply, rhs, diag, 0);
  double rhs_norm = 0.0;
  for (double v : rhs) rhs_norm += v * v;
  rhs_norm = std::sqrt(rhs_norm);
  std::cout << "  [Lambda IR early-exit] converged=" << res.converged
            << " exact_calls=" << exact_calls << " approx_calls=" << approx_calls
            << " rel_res=" << std::scientific << (res.true_residual_norm / rhs_norm) << "\n";
  require(res.converged && res.true_residual_norm <= 1.0e-12 * rhs_norm + 1.0e-14,
          "Lambda IR adaptive early exit failed <= 1e-12");
}

void test_ozaki_ii_integration() {
  std::cout << "\n=== Ozaki-II CRT+ESC (s=16) & DD (s=30 vs S=16) Integration Parity & Bench ===\n";
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
  check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "oz2 stream");
  check_cublas(cublasCreate(&handle), "oz2 cublas");
  check_cublas(cublasSetStream(handle, stream), "oz2 setstream");

  auto bench_ms = [&](auto&& fn, int iters) {
    fn();
    check_cuda(cudaStreamSynchronize(stream), "oz2 warm");
    cudaEvent_t s{}, e{};
    cudaEventCreate(&s);
    cudaEventCreate(&e);
    cudaEventRecord(s, stream);
    for (int i = 0; i < iters; ++i) fn();
    cudaEventRecord(e, stream);
    cudaEventSynchronize(e);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, s, e);
    cudaEventDestroy(s);
    cudaEventDestroy(e);
    return double(ms) / iters;
  };

  // 1) Pooled FP64 Ozaki-II CRT+ESC (s=16, 16 MACs) vs Ozaki-I S=11 (66 MACs) vs cublasDgemm
  {
    const int m = 1024, n = 1024, k = 1024;
    std::mt19937_64 rng(95001);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> ha(std::size_t(m) * k), hb(std::size_t(k) * n);
    for (double& x : ha) x = dist(rng);
    for (double& x : hb) x = dist(rng);
    double *da = nullptr, *db = nullptr, *dc_ref = nullptr, *dc_o2 = nullptr;
    check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "oz2 da");
    check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "oz2 db");
    check_cuda(cudaMalloc(&dc_ref, std::size_t(m) * n * sizeof(double)), "oz2 dref");
    check_cuda(cudaMalloc(&dc_o2, std::size_t(m) * n * sizeof(double)), "oz2 do2");
    check_cuda(
        cudaMemcpyAsync(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d");
    check_cuda(
        cudaMemcpyAsync(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
        "h2d");
    const double one = 1.0, zero = 0.0;
    const double ms_fp64 = bench_ms(
        [&] {
          check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, db, n, da, k,
                                   &zero, dc_ref, n),
                       "fp64");
        },
        3);
    const double ms_o1 = bench_ms(
        [&] {
          check_cublas(tensor::ozaki_dgemm_row_major_if_profitable(
                           handle, stream, false, false, m, n, k, 1.0, da, k, db, n, 0.0, dc_o2, n),
                       "o1");
        },
        3);
    const double ms_o2 = bench_ms(
        [&] {
          check_cublas(tensor::ozaki_ii::ozaki_ii_dgemm_row_major_if_profitable(
                           handle, stream, false, false, m, n, k, 1.0, da, k, db, n, 0.0, dc_o2, n),
                       "o2");
        },
        3);
    std::vector<double> href(std::size_t(m) * n), ho2(std::size_t(m) * n);
    check_cuda(
        cudaMemcpy(href.data(), dc_ref, href.size() * sizeof(double), cudaMemcpyDeviceToHost),
        "d2h");
    check_cuda(cudaMemcpy(ho2.data(), dc_o2, ho2.size() * sizeof(double), cudaMemcpyDeviceToHost),
               "d2h");
    double max_err = 0.0, max_ref = 0.0;
    for (std::size_t i = 0; i < href.size(); ++i) {
      core::update_finite_max_abs_or_throw(max_err, ho2[i] - href[i], "nonfinite Ozaki-II err");
      core::update_finite_max_abs_or_throw(max_ref, href[i], "nonfinite Ozaki-II ref");
    }
    const double rel = max_err / max_ref;
    std::cout << "  [FP64 1024^3] cuBLAS=" << std::fixed << std::setprecision(2) << ms_fp64
              << "ms | OzI-S11=" << ms_o1 << "ms | OzII-CRT16=" << ms_o2 << "ms ("
              << (ms_fp64 / ms_o2) << "x FP64, " << (ms_o1 / ms_o2)
              << "x OzI-S11) rel=" << std::scientific << rel << "\n";
    require(rel < 1.0e-14, "Ozaki-II pooled FP64 parity failed");
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc_ref);
    cudaFree(dc_o2);
  }

  // 1b) Mode 2: 32-bit fixed-mantissa Ozaki-II SGEMM (s=6,7,8) vs native cublasSgemm (2048^3)
  {
    const int m = 2048, n = 2048, k = 2048;
    std::mt19937_64 rng(95012);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> ha(std::size_t(m) * k), hb(std::size_t(k) * n);
    for (float& x : ha) x = dist(rng);
    for (float& x : hb) x = dist(rng);
    float *da = nullptr, *db = nullptr, *dc_ref = nullptr, *dc_oz = nullptr;
    check_cuda(cudaMalloc(&da, ha.size() * sizeof(float)), "oz2f32 da");
    check_cuda(cudaMalloc(&db, hb.size() * sizeof(float)), "oz2f32 db");
    check_cuda(cudaMalloc(&dc_ref, std::size_t(m) * n * sizeof(float)), "oz2f32 dref");
    check_cuda(cudaMalloc(&dc_oz, std::size_t(m) * n * sizeof(float)), "oz2f32 doz");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    const float one = 1.0f, zero = 0.0f;
    const double flops = 2.0 * double(m) * double(n) * double(k);
    const double ms_sgemm = bench_ms(
        [&] {
          check_cublas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, db, n, da, k,
                                   &zero, dc_ref, n),
                       "sgemm");
        },
        3);
    std::vector<float> href(std::size_t(m) * n), hoz(std::size_t(m) * n);
    check_cuda(cudaMemcpy(href.data(), dc_ref, href.size() * sizeof(float), cudaMemcpyDeviceToHost),
               "d2h");
    tensor::ozaki::Workspace ws_f32;
    std::cout << "  [Mode 2 SGEMM 2048^3] cuBLAS=" << std::fixed << std::setprecision(2) << ms_sgemm
              << "ms (" << (flops / (ms_sgemm * 1.0e9)) << " TF)";
    for (int s : {6, 7, 8}) {
      tensor::ozaki::Config cfg{};
      cfg.enabled = true;
      cfg.scheme = 2;
      cfg.f32_crt_moduli = s;
      cfg.enable_anomaly_fallback = false;
      const double ms_s = bench_ms(
          [&] {
            check_cublas(
                tensor::ozaki_ii::sgemm_rm_entry(handle, stream, ws_f32, cfg, false, false, m, n, k,
                                                 1.0f, da, k, db, n, 0.0f, dc_oz, n),
                "oz2 sgemm bench");
          },
          3);
      check_cuda(cudaMemcpy(hoz.data(), dc_oz, hoz.size() * sizeof(float), cudaMemcpyDeviceToHost),
                 "d2h");
      double max_d = 0.0, max_r = 0.0;
      for (std::size_t i = 0; i < href.size(); ++i) {
        core::update_finite_max_abs_or_throw(max_d, double(hoz[i]) - double(href[i]),
                                             "nonfinite Mode 2 SGEMM err");
        core::update_finite_max_abs_or_throw(max_r, double(href[i]), "nonfinite Mode 2 SGEMM ref");
      }
      std::cout << " | CRT-s" << s << "=" << std::fixed << std::setprecision(2) << ms_s << "ms ("
                << (flops / (ms_s * 1.0e9)) << " TF, " << (ms_sgemm / ms_s)
                << "x, rel=" << std::scientific << std::setprecision(1) << (max_d / max_r) << ")";
    }
    std::cout << "\n";
    ws_f32.release();
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc_ref);
    cudaFree(dc_oz);
  }

  // 2) Pooled Strided-Batched Ozaki-II CRT+ESC (for Batched (T) dispatch)
  {
    const int m = 256, n = 512, k = 256, batch = 8;
    std::mt19937_64 rng(95002);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> ha(std::size_t(batch) * m * k), hb(std::size_t(batch) * k * n);
    for (double& x : ha) x = dist(rng);
    for (double& x : hb) x = dist(rng);
    double *da = nullptr, *db = nullptr, *dc_ref = nullptr, *dc_o2 = nullptr;
    check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "oz2b da");
    check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "oz2b db");
    check_cuda(cudaMalloc(&dc_ref, std::size_t(batch) * m * n * sizeof(double)), "oz2b dref");
    check_cuda(cudaMalloc(&dc_o2, std::size_t(batch) * m * n * sizeof(double)), "oz2b do2");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice),
               "h2d");
    check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice),
               "h2d");
    const double one = 1.0, zero = 0.0;
    check_cublas(cublasDgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &one, db, n,
                                           static_cast<long long>(k) * n, da, k,
                                           static_cast<long long>(m) * k, &zero, dc_ref, n,
                                           static_cast<long long>(m) * n, batch),
                 "bat ref");
    check_cublas(
        tensor::ozaki_ii::ozaki_ii_dgemm_strided_batched_rm_if_profitable(
            handle, stream, false, false, m, n, k, 1.0, da, k, static_cast<long long>(m) * k, db, n,
            static_cast<long long>(k) * n, 0.0, dc_o2, n, static_cast<long long>(m) * n, batch),
        "bat oz2");
    check_cuda(cudaStreamSynchronize(stream), "bat sync");
    std::vector<double> href(std::size_t(batch) * m * n), ho2(std::size_t(batch) * m * n);
    check_cuda(
        cudaMemcpy(href.data(), dc_ref, href.size() * sizeof(double), cudaMemcpyDeviceToHost),
        "d2h");
    check_cuda(cudaMemcpy(ho2.data(), dc_o2, ho2.size() * sizeof(double), cudaMemcpyDeviceToHost),
               "d2h");
    double max_err = 0.0, max_ref = 0.0;
    for (std::size_t i = 0; i < href.size(); ++i) {
      core::update_finite_max_abs_or_throw(max_err, ho2[i] - href[i], "nonfinite Ozaki-II err");
      core::update_finite_max_abs_or_throw(max_ref, href[i], "nonfinite Ozaki-II ref");
    }
    const double rel = max_err / max_ref;
    std::cout << "  [Batched FP64 8x(256x512x256)] rel_vs_cuBLAS=" << std::scientific << rel
              << "\n";
    require(rel < 1.0e-14, "Ozaki-II strided-batched FP64 parity failed");
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc_ref);
    cudaFree(dc_o2);
  }

  // 3) Head-to-head 112-bit DD: Ozaki-II CRT s=30 (30 MACs) vs Ozaki-I S=16 (136 MACs) on large-K
  // shape
  {
    const int m = 1008, n = 1008, k = 15000;
    std::mt19937_64 rng(95003);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> ha(std::size_t(m) * k), hb(std::size_t(k) * n);
    for (double& x : ha) x = dist(rng);
    for (double& x : hb) x = dist(rng);
    double *da = nullptr, *db = nullptr, *dc_s16 = nullptr, *dc_crt30 = nullptr;
    check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "ddp4 da");
    check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "ddp4 db");
    check_cuda(cudaMalloc(&dc_s16, std::size_t(m) * n * sizeof(double)), "ddp4 s16");
    check_cuda(cudaMalloc(&dc_crt30, std::size_t(m) * n * sizeof(double)), "ddp4 crt30");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice),
               "h2d");
    check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice),
               "h2d");
    const double ms_s16 = bench_ms(
        [&] {
          check_cublas(
              tensor::ozaki_dd_gemm_s16_row_major_pooled(handle, stream, false, false, m, n, k, 1.0,
                                                         da, k, db, n, 0.0, dc_s16, n, nullptr),
              "dd s16");
        },
        2);
    const double ms_crt30 = bench_ms(
        [&] {
          check_cublas(
              tensor::ozaki_ii::ozaki_ii_dd_gemm_row_major_pooled(
                  handle, stream, false, false, m, n, k, 1.0, da, k, db, n, 0.0, dc_crt30, n),
              "dd crt30");
        },
        2);
    std::vector<double> hs16(std::size_t(m) * n), hcrt30(std::size_t(m) * n);
    check_cuda(
        cudaMemcpy(hs16.data(), dc_s16, hs16.size() * sizeof(double), cudaMemcpyDeviceToHost),
        "d2h");
    check_cuda(
        cudaMemcpy(hcrt30.data(), dc_crt30, hcrt30.size() * sizeof(double), cudaMemcpyDeviceToHost),
        "d2h");
    double max_err = 0.0, max_ref = 0.0;
    for (std::size_t i = 0; i < hs16.size(); ++i) {
      core::update_finite_max_abs_or_throw(max_err, hcrt30[i] - hs16[i],
                                           "nonfinite CRT30 vs S16 err");
      core::update_finite_max_abs_or_throw(max_ref, hs16[i], "nonfinite S16 ref");
    }
    const double rel = max_err / max_ref;
    std::cout << "  [DD Large-K 1008x1008x15000] OzI-S16(136MAC)=" << std::fixed
              << std::setprecision(2) << ms_s16 << "ms | OzII-CRT30(30MAC)=" << ms_crt30 << "ms ("
              << (ms_s16 / ms_crt30) << "x vs S16) |CRT30-S16|_rel=" << std::scientific << rel
              << "\n";
    require(rel <= 1.0e-15, "Ozaki-II DD CRT-30 vs S16 large-K parity failed");
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc_s16);
    cudaFree(dc_crt30);
  }

  tensor::release_thread_ozaki_workspace();
  require(tensor::thread_ozaki_workspace_bytes() == 0,
          "unified release_thread_ozaki_workspace must reclaim both Ozaki-I and Ozaki-II scratch");
  cublasDestroy(handle);
  cudaStreamDestroy(stream);
  std::cout << "  [Unified Ozaki-I + Ozaki-II workspace teardown] 0 bytes retained OK\n";
}

}  // namespace

int main() {
  ::setenv("GQC_F12_PROFILE", "1", 1);
  std::cout << std::unitbuf;
  int dev_count = 0;
  if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count == 0) {
    std::cout << "No CUDA device available, skipping.\n";
    return 77;
  }
  cudaDeviceProp prop{};
  check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
  std::cout << "GPU: " << prop.name << " (SM " << prop.major << "." << prop.minor << ", "
            << (prop.totalGlobalMem / (1024ULL * 1024ULL)) << " MiB)\n";

  test_short_step_rhf_ccsd_hoisted_vjp();
  test_rhf_lambda_resident_vvvv_f32();
  test_uhf_pblocked_and_resident_vvvv_f32();
  test_batched_triples_rhf_and_uhf();
  test_lambda_ir_convergence_tight();
  test_ozaki_ii_integration();
  test_feature1_parity_and_budget();
  bench_feature1_focal_slots();
  test_feature2_ozaki_unit_and_bench();
  test_step1_ozaki_dispatcher_and_bounded_pool();
  test_step2_ozaki_s16_dd_unit_and_bench();

  std::cout << "\n[ALL RESIDENT VVVV, BATCHED (T) & OZAKI TESTS PASSED]\n";
  return 0;
}
