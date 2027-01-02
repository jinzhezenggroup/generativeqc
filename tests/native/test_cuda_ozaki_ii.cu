// Standalone + native unit, accuracy, overflow, fallback & L20 SM89 benchmark suite for
// Ozaki Scheme II (CRT, arXiv:2504.08009v4) and OzII-RescaleBE ("You Only Convert Twice",
// arXiv:2610.05059).
#define GQC_OZAKI_STANDALONE 1

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "tensor/cuda_ozaki_ii.cuh"
#include "tensor/cuda_ozaki_int8.cuh"

namespace {

using namespace generativeqc::tensor::ozaki;
using namespace generativeqc::tensor::ozaki_ii;

void check_cuda(cudaError_t err, const char* msg) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(msg) + ": " + cudaGetErrorString(err));
  }
}

void check_cublas(cublasStatus_t st, const char* msg) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(msg) + ": cublasStatus=" + std::to_string(int(st)));
  }
}

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("Assertion failed: " + msg);
}

struct ErrorMetrics {
  double rel_frob{0.0};
  double max_abs{0.0};
};

ErrorMetrics compute_error(const std::vector<double>& got, const std::vector<double>& ref) {
  require(got.size() == ref.size(), "size mismatch in compute_error");
  double scale = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
      return {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
    }
    scale = std::max(scale, std::max(std::abs(got[i]), std::abs(ref[i])));
  }
  if (scale == 0.0) return {0.0, 0.0};
  double diff_sq = 0.0;
  double ref_sq = 0.0;
  double max_abs = 0.0;
  for (std::size_t i = 0; i < got.size(); ++i) {
    const double d = got[i] - ref[i];
    const double ds = d / scale;
    const double rs = ref[i] / scale;
    diff_sq += ds * ds;
    ref_sq += rs * rs;
    max_abs = std::max(max_abs, std::abs(d));
  }
  const double rel = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq) * scale;
  return {rel, max_abs};
}

// ============================================================================
// PART A: Host-Executable Mathematical Proofs & Exact Reference Simulation
// ============================================================================

void run_host_algebraic_and_reference_tests() {
  std::cout << "=== Host Ozaki-II CRT & OzII-RescaleBE Mathematical Proof Suite ===\n";

  // 1) Verify pairwise coprimality & moduli bounds <= 256
  for (int i = 0; i < kMaxModuli; ++i) {
    require(kModuli[i] >= 191 && kModuli[i] <= 256, "modulus out of [191, 256]");
    require(kHalfMod[i] == (kModuli[i] - 1) / 2, "kHalfMod mismatch");
    for (int j = i + 1; j < kMaxModuli; ++j) {
      require(std::gcd(kModuli[i], kModuli[j]) == 1, "moduli not pairwise coprime");
    }
  }

  // 2) Verify zero-division Barrett modular reductions across extremal int32/uint32/int64 values
  std::mt19937_64 rng(20261225ULL);
  for (int p = 0; p < kMaxModuli; ++p) {
    const std::uint32_t m = static_cast<std::uint32_t>(kModuli[p]);
    const std::uint32_t u32_edges[] = {
        0U, 1U, m - 1, m, m + 1, 0x7FFFFFFFU, 0x80000000U, 0xFFFFFFFFU, 0xFFFFFFFFU - m};
    for (std::uint32_t x : u32_edges) {
      require(barrett_mod_u32(x, p) == (x % m), "barrett_mod_u32 edge mismatch");
    }
    const std::int32_t i32_edges[] = {0,
                                      1,
                                      -1,
                                      int(m),
                                      -int(m),
                                      int(m) - 1,
                                      -int(m) + 1,
                                      std::numeric_limits<std::int32_t>::max(),
                                      std::numeric_limits<std::int32_t>::min(),
                                      std::numeric_limits<std::int32_t>::min() + 1};
    for (std::int32_t x : i32_edges) {
      const std::int64_t ex = ((static_cast<std::int64_t>(x) % m) + m) % m;
      require(barrett_mod_i32(x, p) == static_cast<std::uint32_t>(ex),
              "barrett_mod_i32 edge mismatch");
    }
    for (int t = 0; t < 2000; ++t) {
      const std::int64_t q = static_cast<std::int64_t>(rng());
      const signed char c = centered_mod_i64(q, p);
      const int ci = static_cast<int>(c);
      require(ci >= -(kModuli[p] / 2) && ci <= kHalfMod[p],
              "centered_mod_i64 out of centered range");
      const __int128 diff = static_cast<__int128>(q) - static_cast<__int128>(c);
      require((diff % static_cast<__int128>(m)) == 0, "centered_mod_i64 congruence mismatch");
    }
  }
  std::cout << "[PASS] Pairwise coprimality & Barrett/64-bit centered modulo exactness\n";

  // 3) Verify ALL compile-time CRT & RescaleBE table algebraic identities (s = 14, 15, 16)
  for (int s : {14, 15, 16}) {
    const CrtTable& tbl = table_for_moduli(s);
    const RescaleBeTable& rtbl = rescale_be_table_for_moduli(s);
    require(tbl.s == s && rtbl.s == s, "table s mismatch");

    unsigned __int128 M = 1;
    for (int p = 0; p < s; ++p) M *= static_cast<unsigned __int128>(kModuli[p]);
    const unsigned __int128 M_tbl = (static_cast<unsigned __int128>(tbl.M_hi) << 64) | tbl.M_lo;
    const unsigned __int128 hM_tbl =
        (static_cast<unsigned __int128>(tbl.half_M_hi) << 64) | tbl.half_M_lo;
    require(M_tbl == M && hM_tbl == M / 2, "M or half_M table mismatch");

    for (int p = 0; p < s; ++p) {
      const unsigned __int128 m = static_cast<unsigned __int128>(kModuli[p]);
      const unsigned __int128 Mp =
          (static_cast<unsigned __int128>(tbl.Mp_hi[p]) << 64) | tbl.Mp_lo[p];
      require(Mp * m == M, "Mp * m_p != M");
      require(((Mp % m) * tbl.yp[p]) % m == 1, "(Mp * yp) % m_p != 1");
    }

    // RescaleBE base partition B1/B2 identities
    std::vector<bool> seen(static_cast<std::size_t>(s), false);
    unsigned __int128 P = 1, Q = 1;
    for (int k = 0; k < rtbl.s1; ++k) {
      const int idx = rtbl.b1_idx[k];
      require(idx >= 0 && idx < s && !seen[static_cast<std::size_t>(idx)], "bad b1_idx");
      seen[static_cast<std::size_t>(idx)] = true;
      P *= static_cast<unsigned __int128>(kModuli[idx]);
    }
    for (int k = 0; k < rtbl.s2; ++k) {
      const int idx = rtbl.b2_idx[k];
      require(idx >= 0 && idx < s && !seen[static_cast<std::size_t>(idx)], "bad b2_idx");
      seen[static_cast<std::size_t>(idx)] = true;
      Q *= static_cast<unsigned __int128>(kModuli[idx]);
    }
    require(rtbl.s1 + rtbl.s2 == s && P * Q == M, "P * Q != M");
    require(P == rtbl.P && P / 2 == rtbl.half_P && P < (static_cast<unsigned __int128>(1) << 62),
            "P bound");
    require(Q == rtbl.Q && Q / 2 == rtbl.half_Q, "Q bound");

    for (int k = 0; k < rtbl.s1; ++k) {
      const std::uint64_t m = static_cast<std::uint64_t>(kModuli[rtbl.b1_idx[k]]);
      require(rtbl.Pp[k] * m == rtbl.P, "Pp * m != P");
      require(((rtbl.Pp[k] % m) * rtbl.y1[k]) % m == 1, "y1 inverse mismatch");
    }
    for (int k = 0; k < rtbl.s2; ++k) {
      const std::uint64_t m = static_cast<std::uint64_t>(kModuli[rtbl.b2_idx[k]]);
      require(rtbl.Qq[k] * m == rtbl.Q, "Qq * m != Q");
      require(((rtbl.Qq[k] % m) * rtbl.y2[k]) % m == 1, "y2 inverse mismatch");
      require(((rtbl.P % m) * rtbl.P_inv_b2[k]) % m == 1, "P_inv_b2 mismatch");
    }

    // Check P_norm and P2_norm accuracy
    const long double p_exact = std::ldexp(static_cast<long double>(rtbl.P), -rtbl.e_P);
    const long double p_dd =
        static_cast<long double>(rtbl.P_norm_hi) + static_cast<long double>(rtbl.P_norm_lo);
    require(std::abs(p_exact - p_dd) < 1.0e-18L, "P_norm accuracy mismatch");

    // 4) Exact 128-bit CRT reconstruction across extremal & 5,000 random signed 125-bit integers
    const __int128 half_M_s = static_cast<__int128>((M - 1) / 2);
    const __int128 one128 = static_cast<__int128>(1);
    std::vector<__int128> crt_cases = {0,
                                       1,
                                       -1,
                                       2,
                                       -2,
                                       half_M_s,
                                       -half_M_s,
                                       half_M_s - 1,
                                       -(half_M_s - 1),
                                       (one128 << 64),
                                       -(one128 << 64),
                                       (one128 << 100),
                                       -(one128 << 100)};
    for (int t = 0; t < 5000; ++t) {
      unsigned __int128 r128 = (static_cast<unsigned __int128>(rng()) << 64) | rng();
      const __int128 val = static_cast<__int128>(r128 % static_cast<unsigned __int128>(half_M_s));
      crt_cases.push_back((t & 1) ? -val : val);
    }
    std::int32_t res_buf[kMaxModuli];
    for (__int128 C : crt_cases) {
      for (int p = 0; p < s; ++p) {
        const __int128 m = static_cast<__int128>(kModuli[p]);
        const __int128 rem = ((C % m) + m) % m;
        res_buf[p] = static_cast<std::int32_t>(rem);
      }
      const U128 got_u = crt_reconstruct_i128(res_buf, s);
      const __int128 got =
          static_cast<__int128>((static_cast<unsigned __int128>(got_u.hi) << 64) | got_u.lo);
      require(got == C, "exact 128-bit CRT reconstruction mismatch");
      const double d_got = s128_to_double(got_u);
      const double d_ref = static_cast<double>(C);
      require(d_got == d_ref, "s128_to_double must be bit-identical to IEEE-754 double(int128)");
    }

    // 5) Exact RescaleBE identity across 5,000 random Z in [-0.48*M, +0.48*M]
    const unsigned __int128 lim_rbe = (M * 48) / 100;
    signed char out_i8[kMaxModuli];
    for (int t = 0; t < 5000; ++t) {
      unsigned __int128 r128 = (static_cast<unsigned __int128>(rng()) << 64) | rng();
      const __int128 mag = static_cast<__int128>(r128 % lim_rbe);
      const __int128 Z = (t & 1) ? -mag : mag;
      for (int p = 0; p < s; ++p) {
        const __int128 m = static_cast<__int128>(kModuli[p]);
        res_buf[p] = static_cast<std::int32_t>(((Z % m) + m) % m);
      }
      const std::int64_t Zp = rescale_be_step(res_buf, 1, 0, rtbl, out_i8);
      const __int128 rem = Z - static_cast<__int128>(rtbl.P) * static_cast<__int128>(Zp);
      const __int128 abs_rem = (rem < 0) ? -rem : rem;
      require(abs_rem <= static_cast<__int128>(rtbl.half_P) + 1, "RescaleBE quotient bound");
      for (int p = 0; p < s; ++p) {
        const int ci = static_cast<int>(out_i8[p]);
        require(ci >= -(kModuli[p] / 2) && ci <= kHalfMod[p], "RescaleBE centered range");
        const __int128 diff = static_cast<__int128>(Zp) - static_cast<__int128>(out_i8[p]);
        require((diff % static_cast<__int128>(kModuli[p])) == 0, "RescaleBE base-ext congruence");
      }
    }
    std::cout << "[PASS] s=" << s << ": all CRT & RescaleBE table/128-bit/RNS identities exact\n";
  }

  // 6) Config & environment resolution check (`GQC_OZAKI_SCHEME=1|2`,
  // `GQC_OZAKI_CRT_MODULI=14..16`)
  {
    Config c1 = resolve_config_from_env(8);
    c1.scheme = 2;
    c1.crt_moduli = 15;
    require(should_use_ozaki(c1, 512, 512, 512), "scheme=2 large GEMM must admit");
    require(!should_use_ozaki(c1, 32, 32, 32), "scheme=2 tiny GEMM must decline");
    require(should_use_rescale_be(c1, 32, 128), "RescaleBE r=32..128 must admit");
    require(!should_use_rescale_be(c1, 8, 32), "RescaleBE r<16 must decline");
    c1.crt_moduli = 13;
    require(!should_use_ozaki(c1, 512, 512, 512), "invalid crt_moduli=13 must decline");
    require(!should_use_rescale_be(c1, 32, 128), "invalid crt_moduli=13 RescaleBE must decline");

    // Verify single-GEMM planner Mode 1 (4 MiB) vs Mode 2 compute-and-discard wave mode (768 KiB).
    std::size_t p_mt = 0, p_nt = 0, p_kt = 0;
    int p_wave = 0;
    require(generativeqc::tensor::ozaki_ii::detail::plan_single_crt_tiles(
                257, 389, 311, kHardMaxKTile, 15, 4ULL << 20, p_mt, p_nt, p_kt, p_wave) &&
                p_wave == 15,
            "4 MiB budget for 257x389x311 s=15 should fit tiled Mode 1 (wave == 15)");
    require(generativeqc::tensor::ozaki_ii::detail::plan_single_crt_tiles(
                257, 389, 311, kHardMaxKTile, 15, 768ULL << 10, p_mt, p_nt, p_kt, p_wave) &&
                p_wave < 15 && p_wave >= 1,
            "768 KiB budget for 257x389x311 s=15 must select compute-and-discard wave mode");
    const auto w_lay = generativeqc::tensor::ozaki_ii::detail::compute_crt_layout(
        p_mt, p_nt, p_kt, 1, 15, p_wave, false, false);
    require(w_lay.wave_mode && w_lay.total_bytes <= (768ULL << 10),
            "planned wave-mode layout must stay strictly within 768 KiB cap");
  }

  // 7) End-to-end host Ozaki-II CRT GEMM checks: random, illcond-1e7, K=80000, dynrange & NaN
  // fallback
  std::normal_distribution<double> nd(0.0, 1.0);
  for (int s : {14, 15, 16}) {
    // Random dense GEMM with general alpha/beta
    const std::size_t m = 24, n = 20, k = 128;
    std::vector<double> a(m * k), b(k * n), c0(m * n), c_got(m * n), c_ref(m * n);
    for (double& v : a) v = nd(rng);
    for (double& v : b) v = nd(rng);
    for (double& v : c0) v = nd(rng);
    c_got = c0;
    c_ref = c0;
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        long double acc = 0.0L;
        for (std::size_t p = 0; p < k; ++p)
          acc += static_cast<long double>(a[i * k + p]) * static_cast<long double>(b[p * n + j]);
        c_ref[i * n + j] = static_cast<double>(-1.25L * acc + 0.75L * c0[i * n + j]);
      }
    bool fb = false, ovf = false;
    cpu_ozaki_ii_gemm_rm(m, n, k, -1.25, a.data(), k, b.data(), n, 0.75, c_got.data(), n, s,
                         kHardMaxKTile, &fb, &ovf);
    require(!fb && !ovf, "random GEMM should not fall back or overflow");
    const auto err = compute_error(c_got, c_ref);
    require(err.rel_frob <= 1.0e-14, "host Ozaki-II GEMM rel_frob > 1e-14");

    // Ill-conditioned 1e7 cancellation
    const std::size_t mi = 12, ni = 12, ki = 128;
    std::vector<double> u(mi), v(ki), ai(mi * ki), bi(ki * ni), ci_got(mi * ni, 0.0),
        ci_ref(mi * ni, 0.0);
    for (double& x : u) x = nd(rng);
    for (double& x : v) x = nd(rng);
    double vsq = 0.0;
    for (double x : v) vsq += x * x;
    for (std::size_t i = 0; i < mi; ++i)
      for (std::size_t p = 0; p < ki; ++p) ai[i * ki + p] = u[i] * v[p] + 1.0e-7 * nd(rng);
    for (std::size_t p = 0; p < ki; ++p)
      for (std::size_t j = 0; j < ni; ++j) bi[p * ni + j] = nd(rng);
    for (std::size_t j = 0; j < ni; ++j) {
      double dot = 0.0;
      for (std::size_t p = 0; p < ki; ++p) dot += v[p] * bi[p * ni + j];
      const double coeff = dot / vsq;
      for (std::size_t p = 0; p < ki; ++p) bi[p * ni + j] -= coeff * v[p];
    }
    for (std::size_t i = 0; i < mi; ++i)
      for (std::size_t j = 0; j < ni; ++j) {
        long double acc = 0.0L;
        for (std::size_t p = 0; p < ki; ++p)
          acc +=
              static_cast<long double>(ai[i * ki + p]) * static_cast<long double>(bi[p * ni + j]);
        ci_ref[i * ni + j] = static_cast<double>(acc);
      }
    cpu_ozaki_ii_gemm_rm(mi, ni, ki, 1.0, ai.data(), ki, bi.data(), ni, 0.0, ci_got.data(), ni, s,
                         kHardMaxKTile, &fb, &ovf);
    require(!fb && !ovf, "illcond-1e7 should not fall back or overflow");
    const auto err_ill = compute_error(ci_got, ci_ref);
    require(err_ill.rel_frob <= 5.0e-8, "host Ozaki-II illcond-1e7 accuracy failed");

    // K = 80,000 all-ones strict INT32 overflow guard check
    const std::size_t k80 = 80000;
    std::vector<double> ones_a(2 * k80, 1.0), ones_b(k80 * 2, 1.0), c80(4, 0.0);
    cpu_ozaki_ii_gemm_rm(2, 2, k80, 1.0, ones_a.data(), k80, ones_b.data(), 2, 0.0, c80.data(), 2,
                         s, kHardMaxKTile, &fb, &ovf);
    require(!fb && !ovf, "K=80000 overflow detected!");
    for (double val : c80) require(val == 80000.0, "K=80000 all-ones exact value mismatch");

    // Extreme dynamic range 1e±150 stays on CRT, while 1e295 / NaN triggers fallback
    for (double sc : {1.0e-150, 1.0e150}) {
      std::vector<double> as(m * k), bs(k * n), cs_got(m * n, 0.0), cs_ref(m * n, 0.0);
      for (std::size_t idx = 0; idx < m * k; ++idx) as[idx] = a[idx] * sc;
      for (std::size_t idx = 0; idx < k * n; ++idx) bs[idx] = b[idx] * sc;
      for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
          double acc = 0.0;
          for (std::size_t p = 0; p < k; ++p) acc = std::fma(as[i * k + p], bs[p * n + j], acc);
          cs_ref[i * n + j] = acc;
        }
      cpu_ozaki_ii_gemm_rm(m, n, k, 1.0, as.data(), k, bs.data(), n, 0.0, cs_got.data(), n, s,
                           kHardMaxKTile, &fb, &ovf);
      require(!fb && !ovf, "1e+-150 should stay on Ozaki-II CRT");
      const auto es = compute_error(cs_got, cs_ref);
      require(es.rel_frob <= 1.0e-14, "1e+-150 accuracy mismatch");
    }

    // NaN / extreme exponent fallback check
    {
      std::vector<double> anan = a;
      anan[3] = std::numeric_limits<double>::quiet_NaN();
      std::vector<double> cnan(m * n, 1.0);
      cpu_ozaki_ii_gemm_rm(m, n, k, 1.0, anan.data(), k, b.data(), n, 0.5, cnan.data(), n, s,
                           kHardMaxKTile, &fb, &ovf);
      require(fb, "NaN input must trigger transparent fallback");
      require(std::isnan(cnan[0]), "NaN row must produce NaN after fallback");

      std::vector<double> aext = a;
      aext[0] = 1.0e295;
      std::vector<double> cext(m * n, 0.0);
      cpu_ozaki_ii_gemm_rm(m, n, k, 1.0, aext.data(), k, b.data(), n, 0.0, cext.data(), n, s,
                           kHardMaxKTile, &fb, &ovf);
      require(fb, "1e295 extreme exponent must trigger transparent fallback");
    }

    std::cout << "[PASS] Host Ozaki-II GEMM s=" << s << ": rand rel_frob=" << std::scientific
              << std::setprecision(2) << err.rel_frob << ", illcond-1e7 rel=" << err_ill.rel_frob
              << ", K=80k exact, dynrange & NaN fallback OK\n";
  }

  // 8) End-to-end host OzII-RescaleBE 2-mode (A X B^T) & 3-mode (X x1 A x2 B x3 C) checks
  for (int s : {14, 15, 16}) {
    // 2-mode (m1=32, m2=40, k1=36, k2=32)
    const std::size_t m1 = 32, m2 = 40, k1 = 36, k2 = 32;
    std::vector<double> a(m1 * k1), x(k1 * k2), b(m2 * k2), y0(m1 * m2), y_got(m1 * m2),
        y_ref(m1 * m2, 0.0);
    for (double& v : a) v = nd(rng);
    for (double& v : x) v = nd(rng);
    for (double& v : b) v = nd(rng);
    for (double& v : y0) v = nd(rng);
    y_got = y0;
    std::vector<long double> z_ld(m1 * k2, 0.0L);
    for (std::size_t i = 0; i < m1; ++i)
      for (std::size_t j = 0; j < k2; ++j)
        for (std::size_t p = 0; p < k1; ++p)
          z_ld[i * k2 + j] += static_cast<long double>(a[i * k1 + p]) * x[p * k2 + j];
    for (std::size_t i = 0; i < m1; ++i)
      for (std::size_t j = 0; j < m2; ++j) {
        long double acc = 0.0L;
        for (std::size_t p = 0; p < k2; ++p) acc += z_ld[i * k2 + p] * b[j * k2 + p];
        y_ref[i * m2 + j] = static_cast<double>(-0.75L * acc + 0.5L * y0[i * m2 + j]);
      }
    bool fb = false;
    cpu_mode2_rescalebe_rm(m1, m2, k1, k2, -0.75, a.data(), k1, x.data(), k2, b.data(), k2, 0.5,
                           y_got.data(), m2, s, &fb);
    require(!fb, "2-mode RescaleBE should not fall back on normal inputs");
    const auto err2 = compute_error(y_got, y_ref);
    require(err2.rel_frob <= 1.0e-14, "host 2-mode RescaleBE rel_frob > 1e-14");

    // 3-mode (m1=12, m2=14, m3=16, k1=14, k2=16, k3=12)
    const std::size_t tm1 = 12, tm2 = 14, tm3 = 16, tk1 = 14, tk2 = 16, tk3 = 12;
    std::vector<double> tx(tk1 * tk2 * tk3), ta(tm1 * tk1), tb(tm2 * tk2), tc(tm3 * tk3),
        ty0(tm1 * tm2 * tm3), ty_got(tm1 * tm2 * tm3), ty_ref(tm1 * tm2 * tm3, 0.0);
    for (double& v : tx) v = nd(rng);
    for (double& v : ta) v = nd(rng);
    for (double& v : tb) v = nd(rng);
    for (double& v : tc) v = nd(rng);
    for (double& v : ty0) v = nd(rng);
    ty_got = ty0;
    std::vector<long double> tz1(tk1 * tk2 * tm3, 0.0L), tz2(tk1 * tm2 * tm3, 0.0L);
    for (std::size_t j1 = 0; j1 < tk1; ++j1)
      for (std::size_t j2 = 0; j2 < tk2; ++j2)
        for (std::size_t i3 = 0; i3 < tm3; ++i3)
          for (std::size_t j3 = 0; j3 < tk3; ++j3)
            tz1[(j1 * tk2 + j2) * tm3 + i3] +=
                static_cast<long double>(tx[(j1 * tk2 + j2) * tk3 + j3]) * tc[i3 * tk3 + j3];
    for (std::size_t j1 = 0; j1 < tk1; ++j1)
      for (std::size_t i2 = 0; i2 < tm2; ++i2)
        for (std::size_t i3 = 0; i3 < tm3; ++i3)
          for (std::size_t j2 = 0; j2 < tk2; ++j2)
            tz2[(j1 * tm2 + i2) * tm3 + i3] +=
                static_cast<long double>(tb[i2 * tk2 + j2]) * tz1[(j1 * tk2 + j2) * tm3 + i3];
    for (std::size_t i1 = 0; i1 < tm1; ++i1)
      for (std::size_t i2 = 0; i2 < tm2; ++i2)
        for (std::size_t i3 = 0; i3 < tm3; ++i3) {
          long double acc = 0.0L;
          for (std::size_t j1 = 0; j1 < tk1; ++j1)
            acc += static_cast<long double>(ta[i1 * tk1 + j1]) * tz2[(j1 * tm2 + i2) * tm3 + i3];
          const std::size_t idx = (i1 * tm2 + i2) * tm3 + i3;
          ty_ref[idx] = static_cast<double>(1.25L * acc - 0.25L * ty0[idx]);
        }
    cpu_mode3_rescalebe_rm(tm1, tm2, tm3, tk1, tk2, tk3, 1.25, tx.data(), ta.data(), tk1, tb.data(),
                           tk2, tc.data(), tk3, -0.25, ty_got.data(), s, &fb);
    require(!fb, "3-mode RescaleBE should not fall back on normal inputs");
    const auto err3 = compute_error(ty_got, ty_ref);
    require(err3.rel_frob <= 1.0e-14, "host 3-mode RescaleBE rel_frob > 1e-14");

    // NaN fallback on 2-mode & 3-mode
    std::vector<double> x_nan = x;
    x_nan[5] = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> y_nan = y0;
    cpu_mode2_rescalebe_rm(m1, m2, k1, k2, 1.0, a.data(), k1, x_nan.data(), k2, b.data(), k2, 0.5,
                           y_nan.data(), m2, s, &fb);
    require(fb, "2-mode NaN must trigger fallback");

    std::vector<double> tx_nan = tx;
    tx_nan[7] = std::numeric_limits<double>::infinity();
    std::vector<double> ty_nan = ty0;
    cpu_mode3_rescalebe_rm(tm1, tm2, tm3, tk1, tk2, tk3, 1.0, tx_nan.data(), ta.data(), tk1,
                           tb.data(), tk2, tc.data(), tk3, 0.5, ty_nan.data(), s, &fb);
    require(fb, "3-mode Inf must trigger fallback");

    std::cout << "[PASS] Host OzII-RescaleBE s=" << s << ": 2-mode rel_frob=" << std::scientific
              << std::setprecision(2) << err2.rel_frob << ", 3-mode rel_frob=" << err3.rel_frob
              << ", NaN/Inf fallback OK\n";
  }
}

// ============================================================================
// PART B: Live CUDA / L20 SM89 Accuracy, Overflow, Fallback & Benchmark Suite
// ============================================================================

void run_gpu_single_accuracy(cublasHandle_t handle, cudaStream_t stream, Workspace& ws,
                             const std::string& label, bool trans_a, bool trans_b, std::size_t m,
                             std::size_t n, std::size_t k, double alpha, double beta,
                             const std::vector<double>& a, const std::vector<double>& b,
                             const std::vector<double>& c0, int moduli, double tol_rel,
                             std::size_t ws_cap = 256ULL << 20, bool expect_wave = false) {
  const std::size_t lda = trans_a ? m : k;
  const std::size_t ldb = trans_b ? k : n;
  const std::size_t ldc = n;

  double *da = nullptr, *db = nullptr, *dc_ref = nullptr, *dc_oz = nullptr;
  check_cuda(cudaMalloc(&da, a.size() * sizeof(double)), "malloc da");
  check_cuda(cudaMalloc(&db, b.size() * sizeof(double)), "malloc db");
  check_cuda(cudaMalloc(&dc_ref, c0.size() * sizeof(double)), "malloc dc_ref");
  check_cuda(cudaMalloc(&dc_oz, c0.size() * sizeof(double)), "malloc dc_oz");
  check_cuda(
      cudaMemcpyAsync(da, a.data(), a.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
      "H2D a");
  check_cuda(
      cudaMemcpyAsync(db, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
      "H2D b");
  check_cuda(cudaMemcpyAsync(dc_ref, c0.data(), c0.size() * sizeof(double), cudaMemcpyHostToDevice,
                             stream),
             "H2D c_ref");
  check_cuda(
      cudaMemcpyAsync(dc_oz, c0.data(), c0.size() * sizeof(double), cudaMemcpyHostToDevice, stream),
      "H2D c_oz");

  check_cublas(
      cublasDgemm(handle, trans_b ? CUBLAS_OP_T : CUBLAS_OP_N, trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,
                  static_cast<int>(n), static_cast<int>(m), static_cast<int>(k), &alpha, db,
                  static_cast<int>(ldb), da, static_cast<int>(lda), &beta, dc_ref,
                  static_cast<int>(ldc)),
      "cublasDgemm ref");

  Config cfg{};
  cfg.scheme = 2;
  cfg.crt_moduli = moduli;
  cfg.min_dim = 1;
  cfg.min_macs = 1;
  cfg.max_workspace_bytes = ws_cap;
  ws.release();
  ws.reset_stats();

  check_cublas(
      generativeqc::tensor::ozaki_ii::dgemm_rm(handle, stream, ws, cfg, trans_a, trans_b, m, n, k,
                                               alpha, da, lda, db, ldb, beta, dc_oz, ldc),
      "ozaki-ii dgemm_rm");
  check_cuda(cudaStreamSynchronize(stream), "sync single");

  std::vector<double> h_ref(c0.size()), h_oz(c0.size());
  check_cuda(cudaMemcpy(h_ref.data(), dc_ref, c0.size() * sizeof(double), cudaMemcpyDeviceToHost),
             "D2H ref");
  check_cuda(cudaMemcpy(h_oz.data(), dc_oz, c0.size() * sizeof(double), cudaMemcpyDeviceToHost),
             "D2H oz");

  cudaFree(da);
  cudaFree(db);
  cudaFree(dc_ref);
  cudaFree(dc_oz);

  require(ws.stats().crt_calls == 1, label + ": expected crt_calls == 1");
  if (expect_wave) {
    require(ws.stats().crt_wave_calls > 0, label + ": expected compute-and-discard wave mode");
  }
  require(ws.stats().workspace_peak_bytes <= ws_cap, label + ": workspace exceeded max cap");

  const auto err = compute_error(h_oz, h_ref);
  std::cout << "[PASS] GPU-CRT " << label << " s=" << moduli << " (" << (trans_a ? "T" : "N")
            << (trans_b ? "T" : "N") << ") " << m << "x" << n << "x" << k
            << " rel_frob=" << std::scientific << std::setprecision(2) << err.rel_frob
            << " ws=" << std::fixed << std::setprecision(1)
            << (static_cast<double>(ws.stats().workspace_peak_bytes) / (1024.0 * 1024.0))
            << "MiB\n";
  require(err.rel_frob <= tol_rel,
          label + " s=" + std::to_string(moduli) + " rel_frob=" + std::to_string(err.rel_frob));
}

void run_gpu_fallback_tests(cublasHandle_t handle, cudaStream_t stream, Workspace& ws) {
  const std::size_t m = 64, n = 64, k = 128;
  std::mt19937_64 rng(777ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> a(m * k), b(k * n), c0(m * n);
  for (double& v : a) v = nd(rng);
  for (double& v : b) v = nd(rng);
  for (double& v : c0) v = nd(rng);

  const auto run_case = [&](const char* name, std::vector<double> a_mod) {
    double *da = nullptr, *db = nullptr, *dc_ref = nullptr, *dc_oz = nullptr;
    check_cuda(cudaMalloc(&da, a_mod.size() * sizeof(double)), "fb malloc da");
    check_cuda(cudaMalloc(&db, b.size() * sizeof(double)), "fb malloc db");
    check_cuda(cudaMalloc(&dc_ref, c0.size() * sizeof(double)), "fb malloc dc_ref");
    check_cuda(cudaMalloc(&dc_oz, c0.size() * sizeof(double)), "fb malloc dc_oz");
    check_cuda(cudaMemcpy(da, a_mod.data(), a_mod.size() * sizeof(double), cudaMemcpyHostToDevice),
               "H2D a");
    check_cuda(cudaMemcpy(db, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice),
               "H2D b");
    check_cuda(cudaMemcpy(dc_ref, c0.data(), c0.size() * sizeof(double), cudaMemcpyHostToDevice),
               "H2D cref");
    check_cuda(cudaMemcpy(dc_oz, c0.data(), c0.size() * sizeof(double), cudaMemcpyHostToDevice),
               "H2D coz");
    const double alpha = 1.0, beta = 0.75;
    check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(m), int(k), &alpha, db,
                             int(n), da, int(k), &beta, dc_ref, int(n)),
                 "fb ref");
    Config cfg{};
    cfg.scheme = 2;
    cfg.crt_moduli = 15;
    cfg.min_dim = 1;
    cfg.min_macs = 1;
    ws.reset_stats();
    check_cublas(
        generativeqc::tensor::ozaki_ii::dgemm_rm(handle, stream, ws, cfg, false, false, m, n, k,
                                                 alpha, da, k, db, n, beta, dc_oz, n),
        "fb ozaki-ii");
    check_cuda(cudaStreamSynchronize(stream), "fb sync");
    std::vector<double> h_ref(c0.size()), h_oz(c0.size());
    check_cuda(cudaMemcpy(h_ref.data(), dc_ref, c0.size() * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H ref");
    check_cuda(cudaMemcpy(h_oz.data(), dc_oz, c0.size() * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H oz");
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc_ref);
    cudaFree(dc_oz);

    require(ws.stats().fallback_calls == 1, std::string(name) + ": expected fallback_calls == 1");
    for (std::size_t i = 0; i < h_ref.size(); ++i) {
      if (std::isnan(h_ref[i])) {
        require(std::isnan(h_oz[i]), std::string(name) + ": expected NaN parity");
      } else {
        require(h_oz[i] == h_ref[i], std::string(name) + ": expected bit-exact cuBLAS fallback");
      }
    }
    std::cout << "[PASS] GPU-CRT transparent cuBLAS fallback: " << name << " (bit-exact)\n";
  };

  auto a_nan = a;
  a_nan[17] = std::numeric_limits<double>::quiet_NaN();
  run_case("NaN-with-beta", a_nan);

  auto a_inf = a;
  a_inf[3] = std::numeric_limits<double>::infinity();
  run_case("Inf-with-beta", a_inf);

  auto a_ext = a;
  a_ext[0] = 1.0e295;
  run_case("ExtremeExp-1e295-with-beta", a_ext);
}

void run_gpu_batched_and_grouped_tests(cublasHandle_t handle, cudaStream_t stream, Workspace& ws) {
  std::mt19937_64 rng(999ULL);
  std::normal_distribution<double> nd(0.0, 1.0);

  // Strided-batched (including broadcast A) via scheme=2 dispatch
  for (bool bcast_a : {false, true}) {
    const std::size_t m = 64, n = 48, k = 192, batch = 16;
    const std::size_t a_cnt = bcast_a ? 1 : batch;
    std::vector<double> a(a_cnt * m * k), b(batch * k * n), c0(batch * m * n);
    for (double& v : a) v = nd(rng);
    for (double& v : b) v = nd(rng);
    for (double& v : c0) v = nd(rng);

    double *da = nullptr, *db = nullptr, *dc_ref = nullptr, *dc_oz = nullptr;
    check_cuda(cudaMalloc(&da, a.size() * sizeof(double)), "sb da");
    check_cuda(cudaMalloc(&db, b.size() * sizeof(double)), "sb db");
    check_cuda(cudaMalloc(&dc_ref, c0.size() * sizeof(double)), "sb dcref");
    check_cuda(cudaMalloc(&dc_oz, c0.size() * sizeof(double)), "sb dcoz");
    check_cuda(cudaMemcpy(da, a.data(), a.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D");
    check_cuda(cudaMemcpy(db, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D");
    check_cuda(cudaMemcpy(dc_ref, c0.data(), c0.size() * sizeof(double), cudaMemcpyHostToDevice),
               "H2D");
    check_cuda(cudaMemcpy(dc_oz, c0.data(), c0.size() * sizeof(double), cudaMemcpyHostToDevice),
               "H2D");

    const double alpha = 1.1, beta = -0.35;
    const long long sa = bcast_a ? 0LL : static_cast<long long>(m * k);
    const long long sb = static_cast<long long>(k * n);
    const long long sc = static_cast<long long>(m * n);
    check_cublas(cublasDgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(m), int(k),
                                           &alpha, db, int(n), sb, da, int(k), sa, &beta, dc_ref,
                                           int(n), sc, int(batch)),
                 "sb ref");

    Config cfg{};
    cfg.scheme = 2;
    cfg.crt_moduli = 15;
    cfg.min_batched_dim = 16;
    cfg.min_batched_max_dim = 32;
    cfg.min_batched_k = 32;
    cfg.min_batched_macs = 1;
    ws.reset_stats();
    check_cublas(generativeqc::tensor::ozaki_ii::dgemm_strided_batched_rm(
                     handle, stream, ws, cfg, false, false, m, n, k, alpha, da, k, sa, db, n, sb,
                     beta, dc_oz, n, sc, batch),
                 "sb ozaki-ii");
    check_cuda(cudaStreamSynchronize(stream), "sb sync");

    std::vector<double> h_ref(c0.size()), h_oz(c0.size());
    check_cuda(cudaMemcpy(h_ref.data(), dc_ref, c0.size() * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H");
    check_cuda(cudaMemcpy(h_oz.data(), dc_oz, c0.size() * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H");
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc_ref);
    cudaFree(dc_oz);

    require(ws.stats().crt_calls == 1 && ws.stats().batched_calls == 1, "sb crt stats");
    const auto err = compute_error(h_oz, h_ref);
    std::cout << "[" << ((err.rel_frob <= 1.0e-14) ? "PASS" : "FAIL")
              << "] GPU-CRT strided-batched (bcast_a=" << bcast_a
              << ") rel_frob=" << std::scientific << std::setprecision(2) << err.rel_frob << "\n";
    require(err.rel_frob <= 1.0e-14, "sb ozaki-ii rel_frob > 1e-14");
  }

  // Heterogeneous grouped GEMM via scheme=2 dispatch
  {
    const std::size_t count = 24;
    std::vector<std::size_t> ms(count), ns(count), ks(count);
    std::size_t max_m = 0, max_n = 0, max_k = 0;
    std::uint64_t total_macs = 0;
    std::size_t tot_a = 0, tot_b = 0, tot_c = 0;
    for (std::size_t i = 0; i < count; ++i) {
      ms[i] = 48 + (i % 4) * 8;
      ns[i] = 48 + ((i + 1) % 4) * 8;
      ks[i] = 160 + (i % 3) * 16;
      max_m = std::max(max_m, ms[i]);
      max_n = std::max(max_n, ns[i]);
      max_k = std::max(max_k, ks[i]);
      total_macs += static_cast<std::uint64_t>(ms[i]) * ns[i] * ks[i];
      tot_a += ms[i] * ks[i];
      tot_b += ks[i] * ns[i];
      tot_c += ms[i] * ns[i];
    }
    std::vector<double> ha(tot_a), hb(tot_b), hc0(tot_c);
    for (double& v : ha) v = nd(rng);
    for (double& v : hb) v = nd(rng);
    for (double& v : hc0) v = nd(rng);

    double *da = nullptr, *db = nullptr, *dc_ref = nullptr, *dc_oz = nullptr;
    check_cuda(cudaMalloc(&da, tot_a * sizeof(double)), "grp da");
    check_cuda(cudaMalloc(&db, tot_b * sizeof(double)), "grp db");
    check_cuda(cudaMalloc(&dc_ref, tot_c * sizeof(double)), "grp dcref");
    check_cuda(cudaMalloc(&dc_oz, tot_c * sizeof(double)), "grp dcoz");
    check_cuda(cudaMemcpy(da, ha.data(), tot_a * sizeof(double), cudaMemcpyHostToDevice), "H2D");
    check_cuda(cudaMemcpy(db, hb.data(), tot_b * sizeof(double), cudaMemcpyHostToDevice), "H2D");
    check_cuda(cudaMemcpy(dc_ref, hc0.data(), tot_c * sizeof(double), cudaMemcpyHostToDevice),
               "H2D");
    check_cuda(cudaMemcpy(dc_oz, hc0.data(), tot_c * sizeof(double), cudaMemcpyHostToDevice),
               "H2D");

    std::vector<GroupedGemmDesc> h_descs_ref(count), h_descs_oz(count);
    std::size_t oa = 0, ob = 0, oc = 0;
    for (std::size_t i = 0; i < count; ++i) {
      h_descs_ref[i] = {da + oa,
                        db + ob,
                        dc_ref + oc,
                        std::uint32_t(ms[i]),
                        std::uint32_t(ns[i]),
                        std::uint32_t(ks[i]),
                        std::uint32_t(ks[i]),
                        std::uint32_t(ns[i]),
                        std::uint32_t(ns[i])};
      h_descs_oz[i] = h_descs_ref[i];
      h_descs_oz[i].c = dc_oz + oc;
      oa += ms[i] * ks[i];
      ob += ks[i] * ns[i];
      oc += ms[i] * ns[i];
    }
    GroupedGemmDesc* d_descs = nullptr;
    check_cuda(cudaMalloc(&d_descs, count * sizeof(GroupedGemmDesc)), "grp descs");
    check_cuda(cudaMemcpy(d_descs, h_descs_oz.data(), count * sizeof(GroupedGemmDesc),
                          cudaMemcpyHostToDevice),
               "H2D descs");

    const double alpha = 1.0, beta = 0.25;
    for (std::size_t i = 0; i < count; ++i) {
      const auto& d = h_descs_ref[i];
      check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(d.n), int(d.m), int(d.k),
                               &alpha, d.b, int(d.ldb), d.a, int(d.lda), &beta, d.c, int(d.ldc)),
                   "grp ref");
    }

    Config cfg{};
    cfg.scheme = 2;
    cfg.crt_moduli = 15;
    cfg.min_grouped_k = 64;
    cfg.min_grouped_macs = 1;
    cfg.min_batched_dim = 16;
    cfg.min_batched_max_dim = 32;
    ws.reset_stats();
    check_cublas(generativeqc::tensor::ozaki_ii::dgemm_grouped_rm(
                     handle, stream, ws, cfg, false, false, d_descs, h_descs_oz.data(), count,
                     max_m, max_n, max_k, total_macs, alpha, beta),
                 "grp ozaki-ii");
    check_cuda(cudaStreamSynchronize(stream), "grp sync");

    std::vector<double> href(tot_c), hoz(tot_c);
    check_cuda(cudaMemcpy(href.data(), dc_ref, tot_c * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H");
    check_cuda(cudaMemcpy(hoz.data(), dc_oz, tot_c * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H");
    cudaFree(d_descs);
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc_ref);
    cudaFree(dc_oz);

    require(ws.stats().crt_calls == 1 && ws.stats().grouped_calls == 1, "grp crt stats");
    const auto err = compute_error(hoz, href);
    std::cout << "[" << ((err.rel_frob <= 1.0e-14) ? "PASS" : "FAIL") << "] GPU-CRT grouped DLPNO ("
              << count << " items) rel_frob=" << std::scientific << std::setprecision(2)
              << err.rel_frob << "\n";
    require(err.rel_frob <= 1.0e-14, "grp ozaki-ii rel_frob > 1e-14");
  }
}

void run_gpu_rescalebe_accuracy_tests(cublasHandle_t handle, cudaStream_t stream, Workspace& ws) {
  std::mt19937_64 rng(2026ULL);
  std::normal_distribution<double> nd(0.0, 1.0);

  // 2-mode batched (r = 32, 48, 64, 96, 128) + broadcast & NaN fallback
  for (int s : {14, 15, 16}) {
    for (std::size_t r : {32UL, 64UL, 128UL}) {
      const std::size_t batch = (r >= 128) ? 8 : 16;
      const std::size_t m1 = r, m2 = r, k1 = r, k2 = r;
      std::vector<double> a(batch * m1 * k1), x(batch * k1 * k2), b(batch * m2 * k2),
          y0(batch * m1 * m2);
      for (double& v : a) v = nd(rng);
      for (double& v : x) v = nd(rng);
      for (double& v : b) v = nd(rng);
      for (double& v : y0) v = nd(rng);

      double *da = nullptr, *dx = nullptr, *db = nullptr, *dy_ref = nullptr, *dy_oz = nullptr;
      check_cuda(cudaMalloc(&da, a.size() * sizeof(double)), "m2 da");
      check_cuda(cudaMalloc(&dx, x.size() * sizeof(double)), "m2 dx");
      check_cuda(cudaMalloc(&db, b.size() * sizeof(double)), "m2 db");
      check_cuda(cudaMalloc(&dy_ref, y0.size() * sizeof(double)), "m2 dyref");
      check_cuda(cudaMalloc(&dy_oz, y0.size() * sizeof(double)), "m2 dyoz");
      check_cuda(cudaMemcpy(da, a.data(), a.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "H2D");
      check_cuda(cudaMemcpy(dx, x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "H2D");
      check_cuda(cudaMemcpy(db, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "H2D");
      check_cuda(cudaMemcpy(dy_ref, y0.data(), y0.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "H2D");
      check_cuda(cudaMemcpy(dy_oz, y0.data(), y0.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "H2D");

      const double alpha = -1.25, beta = 0.75;
      Config cfg_ref{};
      cfg_ref.enabled = false;
      check_cublas(mode2_product_strided_batched_rm(handle, stream, ws, cfg_ref, m1, m2, k1, k2,
                                                    alpha, da, k1, static_cast<long long>(m1 * k1),
                                                    dx, k2, static_cast<long long>(k1 * k2), db, k2,
                                                    static_cast<long long>(m2 * k2), beta, dy_ref,
                                                    m2, static_cast<long long>(m1 * m2), batch),
                   "m2 ref");

      Config cfg{};
      cfg.scheme = 2;
      cfg.crt_moduli = s;
      ws.reset_stats();
      check_cublas(mode2_product_strided_batched_rm(handle, stream, ws, cfg, m1, m2, k1, k2, alpha,
                                                    da, k1, static_cast<long long>(m1 * k1), dx, k2,
                                                    static_cast<long long>(k1 * k2), db, k2,
                                                    static_cast<long long>(m2 * k2), beta, dy_oz,
                                                    m2, static_cast<long long>(m1 * m2), batch),
                   "m2 oz2");
      check_cuda(cudaStreamSynchronize(stream), "m2 sync");

      std::vector<double> href(y0.size()), hoz(y0.size());
      check_cuda(
          cudaMemcpy(href.data(), dy_ref, y0.size() * sizeof(double), cudaMemcpyDeviceToHost),
          "D2H");
      check_cuda(cudaMemcpy(hoz.data(), dy_oz, y0.size() * sizeof(double), cudaMemcpyDeviceToHost),
                 "D2H");
      cudaFree(da);
      cudaFree(dx);
      cudaFree(db);
      cudaFree(dy_ref);
      cudaFree(dy_oz);

      require(ws.stats().crt_calls == 1, "m2 expected crt_calls == 1");
      const auto err = compute_error(hoz, href);
      std::cout << "[" << ((err.rel_frob <= 1.0e-14) ? "PASS" : "FAIL")
                << "] GPU-RescaleBE 2-mode s=" << s << " r=" << r << " B=" << batch
                << " rel_frob=" << std::scientific << std::setprecision(2) << err.rel_frob << "\n";
      require(err.rel_frob <= 1.0e-14, "GPU 2-mode RescaleBE rel_frob > 1e-14");
    }
  }

  // 3-mode Tucker batched (r = 32, 64, 128) + forced tiny workspace fallback
  for (int s : {14, 15, 16}) {
    for (std::size_t r : {32UL, 64UL, 128UL}) {
      const std::size_t batch = (r >= 128) ? 2 : ((r >= 64) ? 4 : 8);
      std::vector<double> x(batch * r * r * r), a(batch * r * r), b(batch * r * r),
          c(batch * r * r), y0(batch * r * r * r);
      for (double& v : x) v = nd(rng);
      for (double& v : a) v = nd(rng);
      for (double& v : b) v = nd(rng);
      for (double& v : c) v = nd(rng);
      for (double& v : y0) v = nd(rng);

      double *dx = nullptr, *da = nullptr, *db = nullptr, *dc = nullptr, *dy_ref = nullptr,
             *dy_oz = nullptr;
      check_cuda(cudaMalloc(&dx, x.size() * sizeof(double)), "m3 dx");
      check_cuda(cudaMalloc(&da, a.size() * sizeof(double)), "m3 da");
      check_cuda(cudaMalloc(&db, b.size() * sizeof(double)), "m3 db");
      check_cuda(cudaMalloc(&dc, c.size() * sizeof(double)), "m3 dc");
      check_cuda(cudaMalloc(&dy_ref, y0.size() * sizeof(double)), "m3 dyref");
      check_cuda(cudaMalloc(&dy_oz, y0.size() * sizeof(double)), "m3 dyoz");
      check_cuda(cudaMemcpy(dx, x.data(), x.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "H2D");
      check_cuda(cudaMemcpy(da, a.data(), a.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "H2D");
      check_cuda(cudaMemcpy(db, b.data(), b.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "H2D");
      check_cuda(cudaMemcpy(dc, c.data(), c.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "H2D");
      check_cuda(cudaMemcpy(dy_ref, y0.data(), y0.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "H2D");
      check_cuda(cudaMemcpy(dy_oz, y0.data(), y0.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "H2D");

      const double alpha = 1.15, beta = -0.25;
      const long long sx = static_cast<long long>(r * r * r);
      const long long sm = static_cast<long long>(r * r);
      Config cfg_ref{};
      cfg_ref.enabled = false;
      check_cublas(mode3_tucker_strided_batched_rm(handle, stream, ws, cfg_ref, r, r, r, r, r, r,
                                                   alpha, dx, sx, da, r, sm, db, r, sm, dc, r, sm,
                                                   beta, dy_ref, sx, batch),
                   "m3 ref");

      Config cfg{};
      cfg.scheme = 2;
      cfg.crt_moduli = s;
      ws.reset_stats();
      check_cublas(
          mode3_tucker_strided_batched_rm(handle, stream, ws, cfg, r, r, r, r, r, r, alpha, dx, sx,
                                          da, r, sm, db, r, sm, dc, r, sm, beta, dy_oz, sx, batch),
          "m3 oz2");
      check_cuda(cudaStreamSynchronize(stream), "m3 sync");

      std::vector<double> href(y0.size()), hoz(y0.size());
      check_cuda(
          cudaMemcpy(href.data(), dy_ref, y0.size() * sizeof(double), cudaMemcpyDeviceToHost),
          "D2H");
      check_cuda(cudaMemcpy(hoz.data(), dy_oz, y0.size() * sizeof(double), cudaMemcpyDeviceToHost),
                 "D2H");
      cudaFree(dx);
      cudaFree(da);
      cudaFree(db);
      cudaFree(dc);
      cudaFree(dy_ref);
      cudaFree(dy_oz);

      require(ws.stats().crt_calls == 1, "m3 expected crt_calls == 1");
      const auto err = compute_error(hoz, href);
      // s=15 (default, Q~2^62.2) & s=16 (Q~2^63.6) guarantee <= 1e-14 across all r=32..128;
      // s=14 (Q~2^55.7) two-step RescaleBE floor is r^1.5/(sqrt(12)*0.47*Q) ~ 2.2e-14..2.6e-14 for
      // r>=64.
      const double tol = (s == 14 && r >= 64) ? 5.0e-14 : 1.0e-14;
      std::cout << "[" << ((err.rel_frob <= tol) ? "PASS" : "FAIL")
                << "] GPU-RescaleBE 3-mode s=" << s << " r=" << r << " B=" << batch
                << " rel_frob=" << std::scientific << std::setprecision(2) << err.rel_frob
                << " (tol=" << tol << ")\n";
      require(err.rel_frob <= tol, "GPU 3-mode RescaleBE rel_frob exceeded tolerance");
    }
  }
}

double time_gpu_ms(cudaStream_t stream, int warmup, int iters, auto&& fn) {
  for (int i = 0; i < warmup; ++i) fn();
  check_cuda(cudaStreamSynchronize(stream), "bench warmup sync");
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  check_cuda(cudaEventCreate(&ev0), "ev0");
  check_cuda(cudaEventCreate(&ev1), "ev1");
  check_cuda(cudaEventRecord(ev0, stream), "rec0");
  for (int i = 0; i < iters; ++i) fn();
  check_cuda(cudaEventRecord(ev1, stream), "rec1");
  check_cuda(cudaEventSynchronize(ev1), "ev1 sync");
  float ms = 0.0f;
  check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "elapsed");
  cudaEventDestroy(ev0);
  cudaEventDestroy(ev1);
  return static_cast<double>(ms) / static_cast<double>(iters);
}

void benchmark_gemm_shape(cublasHandle_t handle, cudaStream_t stream, Workspace& ws,
                          const std::string& name, std::size_t m, std::size_t n, std::size_t k,
                          int warmup, int iters) {
  std::mt19937_64 rng(1234ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<double> ha(m * k), hb(k * n);
  for (double& v : ha) v = nd(rng);
  for (double& v : hb) v = nd(rng);

  double *da = nullptr, *db = nullptr, *dc_ref = nullptr, *dc_oz = nullptr;
  check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "b da");
  check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "b db");
  check_cuda(cudaMalloc(&dc_ref, m * n * sizeof(double)), "b dcref");
  check_cuda(cudaMalloc(&dc_oz, m * n * sizeof(double)), "b dcoz");
  check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D");
  check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D");

  const double alpha = 1.0, beta = 0.0;
  const double flops = 2.0 * double(m) * double(n) * double(k);

  const double ms_cublas = time_gpu_ms(stream, warmup, iters, [&]() {
    check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(m), int(k), &alpha, db,
                             int(n), da, int(k), &beta, dc_ref, int(n)),
                 "cublas bench");
  });
  const double tf_cublas = (flops / (ms_cublas * 1e-3)) * 1e-12;

  std::vector<double> h_ref(m * n), h_oz(m * n);
  check_cuda(cudaMemcpy(h_ref.data(), dc_ref, m * n * sizeof(double), cudaMemcpyDeviceToHost),
             "D2H ref");

  auto bench_cfg = [&](Config cfg, double& tf_out, double& rel_out) {
    cfg.min_dim = 1;
    cfg.min_macs = 1;
    cfg.enable_anomaly_fallback = false;  // Measure steady-state async L20 kernel throughput
    ws.reset_stats();
    const double ms = time_gpu_ms(stream, warmup, iters, [&]() {
      check_cublas(
          generativeqc::tensor::ozaki_ii::dgemm_rm(handle, stream, ws, cfg, false, false, m, n, k,
                                                   alpha, da, k, db, n, beta, dc_oz, n),
          "oz bench");
    });
    tf_out = (flops / (ms * 1e-3)) * 1e-12;
    check_cuda(cudaMemcpy(h_oz.data(), dc_oz, m * n * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H oz");
    rel_out = compute_error(h_oz, h_ref).rel_frob;
  };

  std::cout << std::left << std::setw(18) << name << " | cuBLAS=" << std::fixed
            << std::setprecision(2) << std::setw(5) << tf_cublas << " TF";

  for (int s : {14, 15, 16}) {
    Config c2{};
    c2.scheme = 2;
    c2.crt_moduli = s;
    double tf2 = 0, rel2 = 0;
    bench_cfg(c2, tf2, rel2);
    std::cout << " | CRT-s" << s << "=" << std::fixed << std::setprecision(2) << std::setw(5) << tf2
              << " TF (" << std::setprecision(2) << (tf2 / tf_cublas)
              << "x FP64, err=" << std::scientific << std::setprecision(1) << rel2 << ")";
  }
  std::cout << "\n";

  cudaFree(da);
  cudaFree(db);
  cudaFree(dc_ref);
  cudaFree(dc_oz);
}

void benchmark_grouped_dlpno(cublasHandle_t handle, cudaStream_t stream, Workspace& ws) {
  const std::size_t count = 64;
  std::mt19937_64 rng(555ULL);
  std::normal_distribution<double> nd(0.0, 1.0);
  std::vector<std::size_t> ms(count), ns(count), ks(count);
  std::size_t max_m = 0, max_n = 0, max_k = 0, tot_a = 0, tot_b = 0, tot_c = 0;
  std::uint64_t total_macs = 0;
  for (std::size_t i = 0; i < count; ++i) {
    ms[i] = 64 + (i % 5) * 8;
    ns[i] = 64 + ((i + 2) % 5) * 8;
    ks[i] = 320 + (i % 5) * 16;
    max_m = std::max(max_m, ms[i]);
    max_n = std::max(max_n, ns[i]);
    max_k = std::max(max_k, ks[i]);
    total_macs += static_cast<std::uint64_t>(ms[i]) * ns[i] * ks[i];
    tot_a += ms[i] * ks[i];
    tot_b += ks[i] * ns[i];
    tot_c += ms[i] * ns[i];
  }
  std::vector<double> ha(tot_a), hb(tot_b);
  for (double& v : ha) v = nd(rng);
  for (double& v : hb) v = nd(rng);

  double *da = nullptr, *db = nullptr, *dc_ref = nullptr, *dc_oz = nullptr;
  check_cuda(cudaMalloc(&da, tot_a * sizeof(double)), "bg da");
  check_cuda(cudaMalloc(&db, tot_b * sizeof(double)), "bg db");
  check_cuda(cudaMalloc(&dc_ref, tot_c * sizeof(double)), "bg dcref");
  check_cuda(cudaMalloc(&dc_oz, tot_c * sizeof(double)), "bg dcoz");
  check_cuda(cudaMemcpy(da, ha.data(), tot_a * sizeof(double), cudaMemcpyHostToDevice), "H2D");
  check_cuda(cudaMemcpy(db, hb.data(), tot_b * sizeof(double), cudaMemcpyHostToDevice), "H2D");

  std::vector<GroupedGemmDesc> href_d(count), hoz_d(count);
  std::size_t oa = 0, ob = 0, oc = 0;
  for (std::size_t i = 0; i < count; ++i) {
    href_d[i] = {da + oa,
                 db + ob,
                 dc_ref + oc,
                 std::uint32_t(ms[i]),
                 std::uint32_t(ns[i]),
                 std::uint32_t(ks[i]),
                 std::uint32_t(ks[i]),
                 std::uint32_t(ns[i]),
                 std::uint32_t(ns[i])};
    hoz_d[i] = href_d[i];
    hoz_d[i].c = dc_oz + oc;
    oa += ms[i] * ks[i];
    ob += ks[i] * ns[i];
    oc += ms[i] * ns[i];
  }
  GroupedGemmDesc* d_descs = nullptr;
  check_cuda(cudaMalloc(&d_descs, count * sizeof(GroupedGemmDesc)), "bg d_descs");
  check_cuda(
      cudaMemcpy(d_descs, hoz_d.data(), count * sizeof(GroupedGemmDesc), cudaMemcpyHostToDevice),
      "H2D");

  const double alpha = 1.0, beta = 0.0;
  const double flops = 2.0 * static_cast<double>(total_macs);
  const double ms_cublas = time_gpu_ms(stream, 2, 10, [&]() {
    for (std::size_t i = 0; i < count; ++i) {
      const auto& d = href_d[i];
      check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(d.n), int(d.m), int(d.k),
                               &alpha, d.b, int(d.ldb), d.a, int(d.lda), &beta, d.c, int(d.ldc)),
                   "bg ref");
    }
  });
  const double tf_cublas = (flops / (ms_cublas * 1e-3)) * 1e-12;

  std::vector<double> h_ref(tot_c), h_oz(tot_c);
  check_cuda(cudaMemcpy(h_ref.data(), dc_ref, tot_c * sizeof(double), cudaMemcpyDeviceToHost),
             "D2H");

  auto bench_grp = [&](Config cfg, double& tf_out, double& rel_out) {
    cfg.min_grouped_k = 64;
    cfg.min_grouped_macs = 1;
    cfg.enable_anomaly_fallback = false;
    ws.reset_stats();
    const double ms = time_gpu_ms(stream, 2, 10, [&]() {
      check_cublas(generativeqc::tensor::ozaki_ii::dgemm_grouped_rm(
                       handle, stream, ws, cfg, false, false, d_descs, hoz_d.data(), count, max_m,
                       max_n, max_k, total_macs, alpha, beta),
                   "bg oz");
    });
    tf_out = (flops / (ms * 1e-3)) * 1e-12;
    check_cuda(cudaMemcpy(h_oz.data(), dc_oz, tot_c * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H");
    rel_out = compute_error(h_oz, h_ref).rel_frob;
  };

  std::cout << std::left << std::setw(18) << "Grouped-64"
            << " | cuBLAS=" << std::fixed << std::setprecision(2) << std::setw(5) << tf_cublas
            << " TF";
  for (int s : {14, 15, 16}) {
    Config c2{};
    c2.scheme = 2;
    c2.crt_moduli = s;
    double tf2 = 0, rel2 = 0;
    bench_grp(c2, tf2, rel2);
    std::cout << " | CRT-s" << s << "=" << std::fixed << std::setprecision(2) << std::setw(5) << tf2
              << " TF (" << (tf2 / tf_cublas) << "x FP64, err=" << std::scientific
              << std::setprecision(1) << rel2 << ")";
  }
  std::cout << "\n";

  cudaFree(d_descs);
  cudaFree(da);
  cudaFree(db);
  cudaFree(dc_ref);
  cudaFree(dc_oz);
}

void benchmark_rescalebe_mode2(cublasHandle_t handle, cudaStream_t stream, Workspace& ws,
                               std::size_t r, std::size_t batch, int warmup, int iters) {
  std::mt19937_64 rng(321ULL + r);
  std::normal_distribution<double> nd(0.0, 1.0);
  const std::size_t mat = r * r;
  std::vector<double> ha(batch * mat), hx(batch * mat), hb(batch * mat);
  for (double& v : ha) v = nd(rng);
  for (double& v : hx) v = nd(rng);
  for (double& v : hb) v = nd(rng);

  double *da = nullptr, *dx = nullptr, *db = nullptr, *dy_ref = nullptr, *dy_oz = nullptr;
  check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "bm2 da");
  check_cuda(cudaMalloc(&dx, hx.size() * sizeof(double)), "bm2 dx");
  check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "bm2 db");
  check_cuda(cudaMalloc(&dy_ref, batch * mat * sizeof(double)), "bm2 dyref");
  check_cuda(cudaMalloc(&dy_oz, batch * mat * sizeof(double)), "bm2 dyoz");
  check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D");
  check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D");
  check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D");

  const double flops = 4.0 * double(batch) * double(r) * double(r) * double(r);
  const long long sm = static_cast<long long>(mat);
  Config cfg_ref{};
  cfg_ref.enabled = false;
  const double ms_cublas = time_gpu_ms(stream, warmup, iters, [&]() {
    check_cublas(
        mode2_product_strided_batched_rm(handle, stream, ws, cfg_ref, r, r, r, r, 1.0, da, r, sm,
                                         dx, r, sm, db, r, sm, 0.0, dy_ref, r, sm, batch),
        "bm2 ref");
  });
  const double tf_cublas = (flops / (ms_cublas * 1e-3)) * 1e-12;

  std::vector<double> href(batch * mat), hoz(batch * mat);
  check_cuda(cudaMemcpy(href.data(), dy_ref, batch * mat * sizeof(double), cudaMemcpyDeviceToHost),
             "D2H");

  std::cout << "Mode2 AXB^T r=" << std::setw(3) << r << " B=" << std::setw(3) << batch
            << " | cuBLAS=" << std::fixed << std::setprecision(2) << std::setw(5) << tf_cublas
            << " TF";
  for (int s : {14, 15, 16}) {
    Config cfg{};
    cfg.scheme = 2;
    cfg.crt_moduli = s;
    cfg.enable_anomaly_fallback = false;
    ws.reset_stats();
    const double ms = time_gpu_ms(stream, warmup, iters, [&]() {
      check_cublas(
          mode2_product_strided_batched_rm(handle, stream, ws, cfg, r, r, r, r, 1.0, da, r, sm, dx,
                                           r, sm, db, r, sm, 0.0, dy_oz, r, sm, batch),
          "bm2 oz");
    });
    const double tf = (flops / (ms * 1e-3)) * 1e-12;
    check_cuda(cudaMemcpy(hoz.data(), dy_oz, batch * mat * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H");
    const double rel = compute_error(hoz, href).rel_frob;
    std::cout << " | s" << s << "=" << std::fixed << std::setprecision(2) << std::setw(5) << tf
              << " TF (" << (tf / tf_cublas) << "x, err=" << std::scientific << std::setprecision(1)
              << rel << ")";
  }
  std::cout << "\n";

  cudaFree(da);
  cudaFree(dx);
  cudaFree(db);
  cudaFree(dy_ref);
  cudaFree(dy_oz);
}

void benchmark_rescalebe_mode3(cublasHandle_t handle, cudaStream_t stream, Workspace& ws,
                               std::size_t r, std::size_t batch, int warmup, int iters) {
  std::mt19937_64 rng(654ULL + r);
  std::normal_distribution<double> nd(0.0, 1.0);
  const std::size_t tsz = r * r * r;
  const std::size_t msz = r * r;
  std::vector<double> hx(batch * tsz), ha(batch * msz), hb(batch * msz), hc(batch * msz);
  for (double& v : hx) v = nd(rng);
  for (double& v : ha) v = nd(rng);
  for (double& v : hb) v = nd(rng);
  for (double& v : hc) v = nd(rng);

  double *dx = nullptr, *da = nullptr, *db = nullptr, *dc = nullptr, *dy_ref = nullptr,
         *dy_oz = nullptr;
  check_cuda(cudaMalloc(&dx, hx.size() * sizeof(double)), "bm3 dx");
  check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "bm3 da");
  check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "bm3 db");
  check_cuda(cudaMalloc(&dc, hc.size() * sizeof(double)), "bm3 dc");
  check_cuda(cudaMalloc(&dy_ref, batch * tsz * sizeof(double)), "bm3 dyref");
  check_cuda(cudaMalloc(&dy_oz, batch * tsz * sizeof(double)), "bm3 dyoz");
  check_cuda(cudaMemcpy(dx, hx.data(), hx.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D");
  check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D");
  check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D");
  check_cuda(cudaMemcpy(dc, hc.data(), hc.size() * sizeof(double), cudaMemcpyHostToDevice), "H2D");

  const double flops = 6.0 * double(batch) * double(r) * double(r) * double(r) * double(r);
  const long long sx = static_cast<long long>(tsz);
  const long long sm = static_cast<long long>(msz);
  Config cfg_ref{};
  cfg_ref.enabled = false;
  const double ms_cublas = time_gpu_ms(stream, warmup, iters, [&]() {
    check_cublas(
        mode3_tucker_strided_batched_rm(handle, stream, ws, cfg_ref, r, r, r, r, r, r, 1.0, dx, sx,
                                        da, r, sm, db, r, sm, dc, r, sm, 0.0, dy_ref, sx, batch),
        "bm3 ref");
  });
  const double tf_cublas = (flops / (ms_cublas * 1e-3)) * 1e-12;

  std::vector<double> href(batch * tsz), hoz(batch * tsz);
  check_cuda(cudaMemcpy(href.data(), dy_ref, batch * tsz * sizeof(double), cudaMemcpyDeviceToHost),
             "D2H");

  std::cout << "Mode3 Tuck  r=" << std::setw(3) << r << " B=" << std::setw(3) << batch
            << " | cuBLAS=" << std::fixed << std::setprecision(2) << std::setw(5) << tf_cublas
            << " TF";
  for (int s : {14, 15, 16}) {
    Config cfg{};
    cfg.scheme = 2;
    cfg.crt_moduli = s;
    cfg.enable_anomaly_fallback = false;
    ws.reset_stats();
    const double ms = time_gpu_ms(stream, warmup, iters, [&]() {
      check_cublas(
          mode3_tucker_strided_batched_rm(handle, stream, ws, cfg, r, r, r, r, r, r, 1.0, dx, sx,
                                          da, r, sm, db, r, sm, dc, r, sm, 0.0, dy_oz, sx, batch),
          "bm3 oz");
    });
    const double tf = (flops / (ms * 1e-3)) * 1e-12;
    check_cuda(cudaMemcpy(hoz.data(), dy_oz, batch * tsz * sizeof(double), cudaMemcpyDeviceToHost),
               "D2H");
    const double rel = compute_error(hoz, href).rel_frob;
    std::cout << " | s" << s << "=" << std::fixed << std::setprecision(2) << std::setw(5) << tf
              << " TF (" << (tf / tf_cublas) << "x, err=" << std::scientific << std::setprecision(1)
              << rel << ")";
  }
  std::cout << "\n";

  cudaFree(dx);
  cudaFree(da);
  cudaFree(db);
  cudaFree(dc);
  cudaFree(dy_ref);
  cudaFree(dy_oz);
}

}  // namespace

void run_gpu_mode2_f32_and_mode3_dd_and_esc_tests(cublasHandle_t handle, cudaStream_t stream,
                                                  Workspace& ws) {
  std::cout << "\n=== Multi-Precision Extensions: Mode 2 (s=6..8 SGEMM), Mode 3 (s=30 112-bit DD), "
               "& ESC ===\n";
  // 1) Explicit ESC min_effective_bits guard
  {
    const std::size_t m = 128, n = 128, k = 256;
    std::mt19937_64 rng(77001);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    std::vector<double> ha(m * k), hb(k * n), hc(m * n, 0.0), h_ref(m * n, 0.0);
    for (double& x : ha) x = dist(rng);
    for (double& x : hb) x = dist(rng);
    double *da = nullptr, *db = nullptr, *dc = nullptr, *dref = nullptr;
    check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "esc a");
    check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "esc b");
    check_cuda(cudaMalloc(&dc, hc.size() * sizeof(double)), "esc c");
    check_cuda(cudaMalloc(&dref, hc.size() * sizeof(double)), "esc ref");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice),
               "h2d");
    check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice),
               "h2d");
    const double one = 1.0, zero = 0.0;
    check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(m), int(k), &one, db,
                             int(n), da, int(k), &zero, dref, int(n)),
                 "esc ref");
    check_cuda(
        cudaMemcpy(h_ref.data(), dref, h_ref.size() * sizeof(double), cudaMemcpyDeviceToHost),
        "d2h");

    // Normal ESC floor (55 bits with s=16) must execute on CRT with <= 1e-15 error
    Config c_ok{};
    c_ok.scheme = 2;
    c_ok.crt_moduli = 16;
    c_ok.min_dim = 1;
    c_ok.min_macs = 1;
    c_ok.min_effective_bits = 55;
    ws.reset_stats();
    check_cublas(
        dgemm_rm(handle, stream, ws, c_ok, false, false, m, n, k, 1.0, da, k, db, n, 0.0, dc, n),
        "esc ok");
    check_cuda(cudaMemcpy(hc.data(), dc, hc.size() * sizeof(double), cudaMemcpyDeviceToHost),
               "d2h");
    const double err_ok = compute_error(hc, h_ref).rel_frob;
    require(ws.stats().crt_calls == 1 && ws.stats().fallback_calls == 0 && err_ok < 1.0e-15,
            "ESC min_effective_bits=55 with s=16 should execute CRT cleanly");

    // Impossibly strict ESC floor (62 bits) must transparently fall back to cublasDgemm
    Config c_fb = c_ok;
    c_fb.min_effective_bits = 62;
    ws.reset_stats();
    check_cublas(
        dgemm_rm(handle, stream, ws, c_fb, false, false, m, n, k, 1.0, da, k, db, n, 0.0, dc, n),
        "esc fb");
    check_cuda(cudaMemcpy(hc.data(), dc, hc.size() * sizeof(double), cudaMemcpyDeviceToHost),
               "d2h");
    const double err_fb = compute_error(hc, h_ref).rel_frob;
    require(ws.stats().fallback_calls == 1 && err_fb == 0.0,
            "ESC guard must transparently fall back to cublasDgemm");
    std::cout << "  [PASS] ESC guard: s=16 min_bits=55 crt_err=" << std::scientific << err_ok
              << " | min_bits=62 fallback_err=" << err_fb << "\n";
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
    cudaFree(dref);
  }

  // 2) Mode 2: 32-bit fixed-mantissa SGEMM (s = 6, 7, 8; single uint64 CRT)
  {
    const std::size_t m = 137, n = 149, k = 512;
    std::mt19937_64 rng(77002);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> ha(m * k), hb(k * n), hc_gpu(m * n, 0.0f), hc_cpu(m * n, 0.0f);
    for (float& x : ha) x = dist(rng);
    for (float& x : hb) x = dist(rng);
    std::vector<double> h_ref(m * n, 0.0);
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t j = 0; j < n; ++j) {
        double s = 0.0;
        for (std::size_t p = 0; p < k; ++p) s += double(ha[i * k + p]) * double(hb[p * n + j]);
        h_ref[i * n + j] = 1.25 * s;
      }
    float *da = nullptr, *db = nullptr, *dc = nullptr;
    check_cuda(cudaMalloc(&da, ha.size() * sizeof(float)), "f32 a");
    check_cuda(cudaMalloc(&db, hb.size() * sizeof(float)), "f32 b");
    check_cuda(cudaMalloc(&dc, hc_gpu.size() * sizeof(float)), "f32 c");
    check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");
    check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(float), cudaMemcpyHostToDevice), "h2d");

    for (int s : {6, 7, 8}) {
      bool fb_cpu = false;
      cpu_ozaki_ii_sgemm_rm(m, n, k, 1.25f, ha.data(), k, hb.data(), n, 0.0f, hc_cpu.data(), n, s,
                            &fb_cpu);
      Config cfg{};
      cfg.enabled = true;
      cfg.scheme = 2;
      cfg.f32_crt_moduli = s;
      ws.reset_stats();
      check_cublas(sgemm_rm(handle, stream, ws, cfg, false, false, m, n, k, 1.25f, da, k, db, n,
                            0.0f, dc, n),
                   "mode2 sgemm");
      check_cuda(
          cudaMemcpy(hc_gpu.data(), dc, hc_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost),
          "d2h");
      double max_vs_f64 = 0.0, max_vs_cpu = 0.0, norm_ref = 0.0;
      for (std::size_t idx = 0; idx < m * n; ++idx) {
        max_vs_f64 = std::max(max_vs_f64, std::abs(double(hc_gpu[idx]) - h_ref[idx]));
        max_vs_cpu = std::max(max_vs_cpu, std::abs(double(hc_gpu[idx]) - double(hc_cpu[idx])));
        norm_ref = std::max(norm_ref, std::abs(h_ref[idx]));
      }
      const double rel = max_vs_f64 / norm_ref;
      std::cout << "  [PASS] Mode 2 SGEMM s=" << s << " (U64 CRT): rel_vs_FP64=" << std::scientific
                << rel << " max_gpu_vs_cpu=" << max_vs_cpu << "\n";
      require(!fb_cpu && ws.stats().crt_calls == 1 && rel < (s == 6 ? 1.0e-5 : 5.0e-7),
              "Mode 2 SGEMM accuracy failed");
    }
    cudaFree(da);
    cudaFree(db);
    cudaFree(dc);
  }

  // 3) Mode 3: 112-bit DD Ozaki-II CRT (s = 30, 30 INT8 GEMMs vs 136) — cond=1e14 & 1e20 fallback
  {
    const std::size_t m = 128, n = 128, k = 256;
    struct HostDD {
      double hi{0.0}, lo{0.0};
    };
    auto hdd_add = [](HostDD a, HostDD b) -> HostDD {
      double s = 0.0, e = 0.0;
      oz2_two_sum(a.hi, b.hi, s, e);
      double lo = a.lo + b.lo + e;
      oz2_two_sum(s, lo, s, lo);
      return {s, lo};
    };
    auto hdd_prod = [](double a, double b) -> HostDD {
      const double p = a * b;
      return {p, std::fma(a, b, -p)};
    };
    auto run_dd_case = [&](const char* label, const std::vector<double>& ha,
                           const std::vector<double>& hb, double tol_val, double tol_norm,
                           bool expect_not_supported) {
      // Exact 106-bit CPU TwoProd+TwoSum Double-Double oracle
      std::vector<HostDD> ref_dd(m * n);
      double abs_norm_max = 0.0;
      for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
          HostDD s{};
          double an = 0.0;
          for (std::size_t p = 0; p < k; ++p) {
            s = hdd_add(s, hdd_prod(ha[i * k + p], hb[p * n + j]));
            an += std::abs(ha[i * k + p]) * std::abs(hb[p * n + j]);
          }
          ref_dd[i * n + j] = s;
          abs_norm_max = std::max(abs_norm_max, an);
        }
      double *da = nullptr, *db = nullptr, *dc = nullptr, *dhi = nullptr, *dlo = nullptr;
      check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "dd a");
      check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "dd b");
      check_cuda(cudaMalloc(&dc, m * n * sizeof(double)), "dd c");
      check_cuda(cudaMalloc(&dhi, m * n * sizeof(double)), "dd hi");
      check_cuda(cudaMalloc(&dlo, m * n * sizeof(double)), "dd lo");
      std::vector<double> sentinel(m * n, 42.25);
      check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "h2d");
      check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice),
                 "h2d");
      check_cuda(
          cudaMemcpy(dc, sentinel.data(), sentinel.size() * sizeof(double), cudaMemcpyHostToDevice),
          "h2d");
      Config cfg{};
      cfg.enabled = true;
      cfg.scheme = 2;
      cfg.dd_crt_moduli = kDDModuli;
      cfg.max_workspace_bytes = 512ULL << 20;
      ws.reset_stats();
      const cublasStatus_t st = dd_gemm_rm(handle, stream, ws, cfg, false, false, m, n, k, 1.0, da,
                                           k, db, n, 0.0, dc, n, dhi, dlo);
      if (expect_not_supported) {
        require(st == CUBLAS_STATUS_NOT_SUPPORTED, std::string(label) + ": expected NOT_SUPPORTED");
        std::vector<double> h_chk(m * n);
        check_cuda(
            cudaMemcpy(h_chk.data(), dc, h_chk.size() * sizeof(double), cudaMemcpyDeviceToHost),
            "d2h");
        require(h_chk == sentinel, std::string(label) + ": fallback must leave C untouched");
        std::cout << "  [PASS] Mode 3 DD s=30 " << label
                  << ": clean NOT_SUPPORTED fallback (C untouched)\n";
      } else {
        check_cublas(st, label);
        std::vector<double> h_c(m * n), h_hi(m * n), h_lo(m * n);
        check_cuda(cudaMemcpy(h_c.data(), dc, h_c.size() * sizeof(double), cudaMemcpyDeviceToHost),
                   "d2h");
        check_cuda(
            cudaMemcpy(h_hi.data(), dhi, h_hi.size() * sizeof(double), cudaMemcpyDeviceToHost),
            "d2h");
        check_cuda(
            cudaMemcpy(h_lo.data(), dlo, h_lo.size() * sizeof(double), cudaMemcpyDeviceToHost),
            "d2h");
        double max_err = 0.0, max_ref = 0.0;
        for (std::size_t idx = 0; idx < m * n; ++idx) {
          const HostDD diff = hdd_add({h_hi[idx], h_lo[idx]}, {-ref_dd[idx].hi, -ref_dd[idx].lo});
          max_err = std::max(max_err, std::abs(diff.hi + diff.lo));
          max_ref = std::max(max_ref, std::abs(ref_dd[idx].hi + ref_dd[idx].lo));
        }
        const double rel_val = max_err / std::max(max_ref, 1.0e-300);
        const double rel_norm = max_err / std::max(abs_norm_max, 1.0e-300);
        std::cout << "  [PASS] Mode 3 DD s=30 " << label
                  << " (30 INT8 GEMMs): rel_val=" << std::scientific << rel_val
                  << " rel_norm=" << rel_norm << "\n";
        require(rel_val <= tol_val && rel_norm <= tol_norm,
                std::string(label) + ": Mode 3 DD accuracy exceeded tolerance");
      }
      cudaFree(da);
      cudaFree(db);
      cudaFree(dc);
      cudaFree(dhi);
      cudaFree(dlo);
    };

    std::mt19937_64 rng(77003);
    std::uniform_real_distribution<double> dist(-1.0, 1.0);
    // Case A: Well-conditioned (must achieve <= 1e-30 << 1e-26)
    std::vector<double> a_well(m * k), b_well(k * n);
    for (double& x : a_well) x = dist(rng);
    for (double& x : b_well) x = dist(rng);
    run_dd_case("well-cond", a_well, b_well, 1.0e-28, 1.0e-30, false);

    // Case B: Catastrophic cancellation cond = 1e14 (must achieve <= 1e-16 val & <= 1e-30 norm)
    std::vector<double> a_cat(m * k), b_cat(k * n);
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t p = 0; p < k; p += 2) {
        const double big = 1.0e7 * dist(rng);
        a_cat[i * k + p] = big;
        a_cat[i * k + p + 1] = -big + dist(rng) * 1.0e-7;
      }
    for (std::size_t p = 0; p < k; p += 2)
      for (std::size_t j = 0; j < n; ++j) {
        const double big = 1.0e7 * dist(rng);
        b_cat[p * n + j] = big;
        b_cat[(p + 1) * n + j] = big + dist(rng) * 1.0e-7;
      }
    run_dd_case("cond-1e14", a_cat, b_cat, 1.0e-16, 1.0e-30, false);

    // Case C: 1e20 intra-row dynamic range with catastrophic cancellation -> clean NOT_SUPPORTED
    std::vector<double> a_1e20(m * k, 0.0), b_1e20(k * n, 0.0);
    for (std::size_t i = 0; i < m; ++i) {
      a_1e20[i * k + 0] = 1.0e10;
      a_1e20[i * k + 1] = -1.0e10;
      a_1e20[i * k + 2] = 1.0e-10 * (1.0 + 0.1 * dist(rng));
    }
    for (std::size_t j = 0; j < n; ++j) {
      b_1e20[0 * n + j] = 1.0e10;
      b_1e20[1 * n + j] = 1.0e10;
      b_1e20[2 * n + j] = 1.0e-10 * (1.0 + 0.1 * dist(rng));
    }
    run_dd_case("dynrange-1e20-cancel", a_1e20, b_1e20, 0.0, 0.0, true);

    // Case D: Normal O(1) + 1e-20 Gaussian tails -> NO false fallback
    std::vector<double> a_tail = a_well, b_tail = b_well;
    for (std::size_t i = 0; i < m; ++i) a_tail[i * k + (i % k)] = 1.0e-20;
    run_dd_case("O1-plus-1e-20-tail", a_tail, b_tail, 1.0e-28, 1.0e-30, false);

    // Case E: Ozaki-I S=16 112-bit DD (row-major) vs exact 106-bit HostDD oracle (<= 1e-26)
    {
      std::vector<HostDD> ref_dd(m * n);
      double abs_norm_max = 0.0;
      for (std::size_t i = 0; i < m; ++i)
        for (std::size_t j = 0; j < n; ++j) {
          HostDD s{};
          double an = 0.0;
          for (std::size_t p = 0; p < k; ++p) {
            s = hdd_add(s, hdd_prod(a_well[i * k + p], b_well[p * n + j]));
            an += std::abs(a_well[i * k + p]) * std::abs(b_well[p * n + j]);
          }
          ref_dd[i * n + j] = s;
          abs_norm_max = std::max(abs_norm_max, an);
        }
      double *da = nullptr, *db = nullptr, *dc = nullptr, *dhi = nullptr, *dlo = nullptr;
      check_cuda(cudaMalloc(&da, a_well.size() * sizeof(double)), "oz1 dd a");
      check_cuda(cudaMalloc(&db, b_well.size() * sizeof(double)), "oz1 dd b");
      check_cuda(cudaMalloc(&dc, m * n * sizeof(double)), "oz1 dd c");
      check_cuda(cudaMalloc(&dhi, m * n * sizeof(double)), "oz1 dd hi");
      check_cuda(cudaMalloc(&dlo, m * n * sizeof(double)), "oz1 dd lo");
      check_cuda(
          cudaMemcpy(da, a_well.data(), a_well.size() * sizeof(double), cudaMemcpyHostToDevice),
          "oz1 dd h2d a");
      check_cuda(
          cudaMemcpy(db, b_well.data(), b_well.size() * sizeof(double), cudaMemcpyHostToDevice),
          "oz1 dd h2d b");
      check_cuda(cudaMemset(dc, 0, m * n * sizeof(double)), "oz1 dd zero c");

      generativeqc::tensor::OzakiInt8Config oz1_cfg{};
      oz1_cfg.num_slices = 16;
      oz1_cfg.force_ozaki = true;
      generativeqc::tensor::OzakiInt8Workspace oz1_ws;
      generativeqc::tensor::OzakiInt8Result oz1_res{};
      check_cublas(generativeqc::tensor::ozaki_dd_gemm_s16_row_major(
                       handle, stream, false, false, static_cast<int>(m), static_cast<int>(n),
                       static_cast<int>(k), 1.0, da, static_cast<int>(k), db, static_cast<int>(n),
                       0.0, dc, static_cast<int>(n), oz1_cfg, oz1_ws, &oz1_res, dhi, dlo),
                   "ozaki_dd_gemm_s16_row_major");
      check_cuda(cudaStreamSynchronize(stream), "oz1 dd sync");

      std::vector<double> h_hi(m * n), h_lo(m * n);
      check_cuda(cudaMemcpy(h_hi.data(), dhi, h_hi.size() * sizeof(double), cudaMemcpyDeviceToHost),
                 "oz1 dd d2h hi");
      check_cuda(cudaMemcpy(h_lo.data(), dlo, h_lo.size() * sizeof(double), cudaMemcpyDeviceToHost),
                 "oz1 dd d2h lo");
      double max_err = 0.0, max_ref = 0.0;
      for (std::size_t idx = 0; idx < m * n; ++idx) {
        const HostDD diff = hdd_add({h_hi[idx], h_lo[idx]}, {-ref_dd[idx].hi, -ref_dd[idx].lo});
        max_err = std::max(max_err, std::abs(diff.hi + diff.lo));
        max_ref = std::max(max_ref, std::abs(ref_dd[idx].hi + ref_dd[idx].lo));
      }
      const double rel_val = max_err / std::max(max_ref, 1.0e-300);
      const double rel_norm = max_err / std::max(abs_norm_max, 1.0e-300);
      oz1_ws.release();
      cudaFree(da);
      cudaFree(db);
      cudaFree(dc);
      cudaFree(dhi);
      cudaFree(dlo);
      std::cout << "  [PASS] Ozaki-I DD S=16 well-cond (" << oz1_res.int8_gemm_calls
                << " INT8 GEMMs): rel_val=" << std::scientific << rel_val
                << " rel_norm=" << rel_norm << "\n";
      require(oz1_res.used_ozaki && oz1_res.int8_gemm_calls == 136,
              "Ozaki-I S=16 DD must execute 136 INT8 GEMMs");
      require(rel_val <= 1.0e-26 && rel_norm <= 1.0e-28,
              "Ozaki-I S=16 DD error exceeded 1e-26 tolerance");
    }
  }
}

int main(int argc, char** argv) {
  bool require_cuda = false;
  bool run_bench = true;
  bool bench_only = false;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--require-cuda") require_cuda = true;
    if (arg == "--no-bench") run_bench = false;
    if (arg == "--bench-only") bench_only = true;
  }

  try {
    if (!bench_only) run_host_algebraic_and_reference_tests();

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
      if (require_cuda) {
        std::cerr << "FAIL: --require-cuda specified but no CUDA device is visible\n";
        return 1;
      }
      std::cout << "SKIP CUDA execution checks: no CUDA device visible on this host\n";
      return 0;
    }

    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "device props");
    std::cout << "\n=== Ozaki-II CRT & OzII-RescaleBE GPU Suite on " << prop.name << " (sm_"
              << prop.major << prop.minor << ") ===\n";

    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
    check_cuda(cudaStreamCreate(&stream), "create stream");
    check_cublas(cublasCreate(&handle), "create cublas");
    check_cublas(cublasSetStream(handle, stream), "bind stream");

    Workspace ws;
    std::mt19937_64 rng(42ULL);
    std::normal_distribution<double> nd(0.0, 1.0);

    if (!bench_only) {
      // 1) All 4 transpose combos + non-aligned dims + general alpha/beta across s = 14, 15, 16
      for (int t = 0; t < 4; ++t) {
        const bool ta = (t & 1) != 0;
        const bool tb = (t & 2) != 0;
        const std::size_t m = 131, n = 197, k = 259;
        std::vector<double> a(m * k), b(k * n), c0(m * n);
        for (double& x : a) x = nd(rng);
        for (double& x : b) x = nd(rng);
        for (double& x : c0) x = nd(rng);
        for (int s : {14, 15, 16}) {
          run_gpu_single_accuracy(handle, stream, ws, "rand", ta, tb, m, n, k, -1.25, 0.75, a, b,
                                  c0, s, 1.0e-14);
        }
      }

      // 2) Forced tight workspace tiling: Mode 1 (4 MiB) + Mode 2 compute-and-discard wave (768
      // KiB)
      //    with zero rows/cols & extreme 1e+-60 dynamic range
      {
        const std::size_t m = 257, n = 389, k = 311;
        std::vector<double> a(m * k, 0.0), b(k * n, 0.0), c0(m * n, 0.0);
        for (std::size_t i = 0; i < m; ++i) {
          if (i % 19 == 0) continue;
          const double rs = std::pow(10.0, -60.0 + 120.0 * double(i) / double(m));
          for (std::size_t p = 0; p < k; ++p) a[i * k + p] = rs * nd(rng);
        }
        for (std::size_t p = 0; p < k; ++p)
          for (std::size_t j = 0; j < n; ++j) {
            if (j % 23 == 0) continue;
            const double cs = std::pow(10.0, 40.0 - 80.0 * double(j) / double(n));
            b[p * n + j] = cs * nd(rng);
          }
        run_gpu_single_accuracy(handle, stream, ws, "tiled-dynrange", false, false, m, n, k, 1.0,
                                0.0, a, b, c0, 15, 1.0e-14, 4ULL << 20, /*expect_wave=*/false);
        run_gpu_single_accuracy(handle, stream, ws, "wave-dynrange", false, false, m, n, k, 1.0,
                                0.0, a, b, c0, 15, 1.0e-14, 768ULL << 10, /*expect_wave=*/true);
      }

      // 3) K = 80,000 all-ones strict INT32 overflow guard test
      {
        const std::size_t m = 64, n = 64, k = 80000;
        std::vector<double> a(m * k, 1.0), b(k * n, 1.0), c0(m * n, 0.0);
        run_gpu_single_accuracy(handle, stream, ws, "k80000-no-ovf", false, false, m, n, k, 1.0,
                                0.0, a, b, c0, 15, 1.0e-14, 64ULL << 20);
      }

      // 4) Transparent cuBLAS fallback on NaN / Inf / extreme exponent
      run_gpu_fallback_tests(handle, stream, ws);

      // 5) Strided-batched & grouped DLPNO tests
      run_gpu_batched_and_grouped_tests(handle, stream, ws);

      // 6) OzII-RescaleBE 2-mode & 3-mode GPU accuracy tests
      run_gpu_rescalebe_accuracy_tests(handle, stream, ws);

      // 7) Multi-precision extensions: ESC guard, Mode 2 (s=6..8 SGEMM), & Mode 3 (s=30 112-bit DD)
      run_gpu_mode2_f32_and_mode3_dd_and_esc_tests(handle, stream, ws);

      // 8) Thread-local ScopedExactFp64Gemm RAII guard for outer Lambda defect certification
      {
        require(!generativeqc::tensor::ozaki_ii::set_thread_ozaki_ii_exact_fp64(false),
                "exact_fp64 flag must default to false");
        {
          generativeqc::tensor::ozaki_ii::ScopedExactFp64Gemm outer_guard(true);
          require(generativeqc::tensor::ozaki_ii::set_thread_ozaki_ii_exact_fp64(true),
                  "ScopedExactFp64Gemm(true) must activate exact FP64 mode");
          {
            generativeqc::tensor::ozaki_ii::ScopedExactFp64Gemm noop_guard(false);
            require(generativeqc::tensor::ozaki_ii::set_thread_ozaki_ii_exact_fp64(true),
                    "ScopedExactFp64Gemm(false) must preserve outer exact FP64 state");
          }
        }
        require(!generativeqc::tensor::ozaki_ii::set_thread_ozaki_ii_exact_fp64(false),
                "ScopedExactFp64Gemm destructor must restore prior exact_fp64 state");
        std::cout << "[PASS] ScopedExactFp64Gemm nested RAII state restore verified\n";
      }

      // 9) Regression Test A & Test B: Unconditional per-tile ESC/anomaly local fallback with
      // beta=1.0
      {
        using generativeqc::tensor::ozaki_ii::process_ozaki_ii_local_fallback_count;
        using generativeqc::tensor::ozaki_ii::reset_process_ozaki_ii_local_fallback_count;
        std::mt19937_64 rng(99101);
        std::uniform_real_distribution<double> udist(-1.0, 1.0);

        // --- Test A: 64x64x65536, beta=1.0 (K-tile 1: 62-bit CRT; K-tile 2: 54-bit < 55 -> local
        // FB) ---
        {
          const std::size_t m = 64, n = 64, k = 65536;
          std::vector<double> ha(m * k, 0.0), hb(k * n, 0.0), hc0(m * n, 0.0);
          for (std::size_t i = 0; i < m; ++i) {
            // K-tile 1 [0, 32768): sparse O(1) entries -> gsq ~ 1.0 -> phi = 62 bits (>= 55, CRT!)
            ha[i * k + (i % 32768)] = 1.0 + 0.1 * udist(rng);
            ha[i * k + ((i * 17 + 5) % 32768)] = 0.25 * udist(rng);
            // K-tile 2 [32768, 65536): dense 1.0 entries on row 0 -> gsq = 32768 -> phi = 54 < 55!
            if (i == 0) {
              for (std::size_t p = 32768; p < k; ++p) ha[i * k + p] = 1.0;
            } else {
              ha[i * k + 32768 + (i % 32768)] = 0.5 * udist(rng);
            }
          }
          for (std::size_t j = 0; j < n; ++j) {
            hb[(j % 32768) * n + j] = 1.0 + 0.1 * udist(rng);
            hb[(32768 + (j % 32768)) * n + j] = 0.75 * udist(rng);
            for (std::size_t p = 32768; p < 32768 + 64; ++p) hb[p * n + j] += 0.05 * udist(rng);
          }
          for (double& v : hc0) v = 10.0 * udist(rng);

          double *da = nullptr, *db = nullptr, *dc_oz = nullptr, *dc_ref = nullptr;
          check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "testA a");
          check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "testA b");
          check_cuda(cudaMalloc(&dc_oz, hc0.size() * sizeof(double)), "testA coz");
          check_cuda(cudaMalloc(&dc_ref, hc0.size() * sizeof(double)), "testA cref");
          check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "testA h2d a");
          check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "testA h2d b");
          check_cuda(
              cudaMemcpy(dc_oz, hc0.data(), hc0.size() * sizeof(double), cudaMemcpyHostToDevice),
              "testA h2d c");
          check_cuda(
              cudaMemcpy(dc_ref, hc0.data(), hc0.size() * sizeof(double), cudaMemcpyHostToDevice),
              "testA h2d ref");

          const double alpha = 1.0, beta = 1.0;
          check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(m), int(k), &alpha,
                                   db, int(n), da, int(k), &beta, dc_ref, int(n)),
                       "testA ref");

          Config cfg{};
          cfg.enabled = true;
          cfg.scheme = 2;
          cfg.crt_moduli = 16;
          cfg.min_dim = 1;
          cfg.min_macs = 1;
          cfg.min_effective_bits = 55;
          cfg.max_k_tile = 32768;
          cfg.max_workspace_bytes = 256ULL << 20;
          cfg.enable_anomaly_fallback = true;
          ws.reset_stats();
          reset_process_ozaki_ii_local_fallback_count();
          check_cublas(dgemm_rm(handle, stream, ws, cfg, false, false, m, n, k, alpha, da, k, db, n,
                                beta, dc_oz, n),
                       "testA oz");

          std::vector<double> h_oz(m * n), h_ref(m * n);
          check_cuda(
              cudaMemcpy(h_oz.data(), dc_oz, h_oz.size() * sizeof(double), cudaMemcpyDeviceToHost),
              "testA d2h oz");
          check_cuda(cudaMemcpy(h_ref.data(), dc_ref, h_ref.size() * sizeof(double),
                                cudaMemcpyDeviceToHost),
                     "testA d2h ref");
          const auto err = compute_error(h_oz, h_ref);
          const auto lfb = ws.stats().local_fallback_calls;
          const auto gfb = process_ozaki_ii_local_fallback_count();
          cudaFree(da);
          cudaFree(db);
          cudaFree(dc_oz);
          cudaFree(dc_ref);

          std::cout << "[PASS] Test A (64x64x65536 beta=1.0 K-tile2 54-bit local FB): local_fb="
                    << lfb << " global_fb=" << gfb << " rel_frob=" << std::scientific
                    << std::setprecision(2) << err.rel_frob << "\n";
          require(lfb == 1 && gfb == 1, "Test A must trigger exactly 1 local fallback on K-tile 2");
          require(err.rel_frob <= 1.0e-13, "Test A parity vs native FP64 must be <= 1e-13");
        }

        // --- Test B1: Forced multi-MN-tile (m0>0 || n0>0) with beta=1.0 & 54-bit trailing tile ---
        {
          const std::size_t m = 256, n = 256, k = 16384;
          std::vector<double> ha(m * k, 0.0), hb(k * n, 0.0), hc0(m * n, 0.0);
          for (std::size_t i = 0; i < m; ++i) {
            ha[i * k + (i % k)] = 1.0 + 0.1 * udist(rng);
            ha[i * k + ((i * 31 + 7) % k)] = 0.25 * udist(rng);
          }
          for (std::size_t j = 0; j < n; ++j) {
            if (j >= 128 && j < 136) {
              // Trailing n0>=128 tile: dense 1.99 entries -> gsq = 16384*3.96 -> phi = 54 < 55!
              for (std::size_t p = 0; p < k; ++p) hb[p * n + j] = (p % 2 == 0) ? 1.99 : -1.99;
            } else {
              hb[(j % k) * n + j] = 1.0 + 0.1 * udist(rng);
              hb[((j * 19 + 3) % k) * n + j] = 0.3 * udist(rng);
            }
          }
          for (double& v : hc0) v = 5.0 * udist(rng);

          double *da = nullptr, *db = nullptr, *dc_oz = nullptr, *dc_ref = nullptr;
          check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "testB1 a");
          check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "testB1 b");
          check_cuda(cudaMalloc(&dc_oz, hc0.size() * sizeof(double)), "testB1 coz");
          check_cuda(cudaMalloc(&dc_ref, hc0.size() * sizeof(double)), "testB1 cref");
          check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "testB1 h2d a");
          check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "testB1 h2d b");
          check_cuda(
              cudaMemcpy(dc_oz, hc0.data(), hc0.size() * sizeof(double), cudaMemcpyHostToDevice),
              "testB1 h2d c");
          check_cuda(
              cudaMemcpy(dc_ref, hc0.data(), hc0.size() * sizeof(double), cudaMemcpyHostToDevice),
              "testB1 h2d ref");

          const double alpha = 1.0, beta = 1.0;
          check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(m), int(k), &alpha,
                                   db, int(n), da, int(k), &beta, dc_ref, int(n)),
                       "testB1 ref");

          // Cap workspace to 96 MiB so 256x256x16384 forces multi-MN tiling (mt<m or nt<n)
          Config cfg{};
          cfg.enabled = true;
          cfg.scheme = 2;
          cfg.crt_moduli = 16;
          cfg.min_dim = 1;
          cfg.min_macs = 1;
          cfg.min_effective_bits = 55;
          cfg.max_k_tile = 16384;
          cfg.max_workspace_bytes = 96ULL << 20;
          cfg.enable_anomaly_fallback = true;
          ws.reset_stats();
          reset_process_ozaki_ii_local_fallback_count();
          check_cublas(dgemm_rm(handle, stream, ws, cfg, false, false, m, n, k, alpha, da, k, db, n,
                                beta, dc_oz, n),
                       "testB1 oz");

          std::vector<double> h_oz(m * n), h_ref(m * n);
          check_cuda(
              cudaMemcpy(h_oz.data(), dc_oz, h_oz.size() * sizeof(double), cudaMemcpyDeviceToHost),
              "testB1 d2h oz");
          check_cuda(cudaMemcpy(h_ref.data(), dc_ref, h_ref.size() * sizeof(double),
                                cudaMemcpyDeviceToHost),
                     "testB1 d2h ref");
          const auto err = compute_error(h_oz, h_ref);
          const auto lfb = ws.stats().local_fallback_calls;
          const auto gfb = process_ozaki_ii_local_fallback_count();
          cudaFree(da);
          cudaFree(db);
          cudaFree(dc_oz);
          cudaFree(dc_ref);

          std::cout << "[PASS] Test B1 (256x256x16384 multi-MN-tile beta=1.0 trailing 54-bit local "
                       "FB): local_fb="
                    << lfb << " global_fb=" << gfb << " rel_frob=" << std::scientific
                    << std::setprecision(2) << err.rel_frob << "\n";
          require(lfb >= 1 && gfb >= 1, "Test B1 must trigger local fallback on trailing MN-tile");
          require(err.rel_frob <= 1.0e-13, "Test B1 parity vs native FP64 must be <= 1e-13");
        }

        // --- Test B2: Forced multi-batch-chunk (b0>0) with beta=1.0 & 54-bit trailing chunk ---
        {
          const std::size_t m = 64, n = 64, k = 16384, batch = 4;
          const long long sa = static_cast<long long>(m * k);
          const long long sb = static_cast<long long>(k * n);
          const long long sc = static_cast<long long>(m * n);
          std::vector<double> ha(batch * m * k, 0.0), hb(batch * k * n, 0.0),
              hc0(batch * m * n, 0.0);
          for (std::size_t b = 0; b < batch; ++b) {
            for (std::size_t i = 0; i < m; ++i) {
              if (b == batch - 1 && i == 0) {
                // Trailing batch chunk (b0 > 0): dense 1.99 -> phi = 54 < 55!
                for (std::size_t p = 0; p < k; ++p)
                  ha[b * m * k + i * k + p] = (p % 2 == 0) ? 1.99 : -1.99;
              } else {
                ha[b * m * k + i * k + ((i + b * 7) % k)] = 1.0 + 0.1 * udist(rng);
              }
            }
            for (std::size_t j = 0; j < n; ++j) {
              hb[b * k * n + ((j + b * 11) % k) * n + j] = 1.0 + 0.1 * udist(rng);
              for (std::size_t p = 0; p < 64; ++p) hb[b * k * n + p * n + j] += 0.05 * udist(rng);
            }
            for (std::size_t idx = 0; idx < m * n; ++idx) hc0[b * m * n + idx] = 7.0 * udist(rng);
          }

          double *da = nullptr, *db = nullptr, *dc_oz = nullptr, *dc_ref = nullptr;
          check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "testB2 a");
          check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "testB2 b");
          check_cuda(cudaMalloc(&dc_oz, hc0.size() * sizeof(double)), "testB2 coz");
          check_cuda(cudaMalloc(&dc_ref, hc0.size() * sizeof(double)), "testB2 cref");
          check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "testB2 h2d a");
          check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "testB2 h2d b");
          check_cuda(
              cudaMemcpy(dc_oz, hc0.data(), hc0.size() * sizeof(double), cudaMemcpyHostToDevice),
              "testB2 h2d c");
          check_cuda(
              cudaMemcpy(dc_ref, hc0.data(), hc0.size() * sizeof(double), cudaMemcpyHostToDevice),
              "testB2 h2d ref");

          const double alpha = 1.0, beta = 1.0;
          check_cublas(cublasDgemmStridedBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(m),
                                                 int(k), &alpha, db, int(n), sb, da, int(k), sa,
                                                 &beta, dc_ref, int(n), sc, int(batch)),
                       "testB2 ref");

          // Cap workspace to 48 MiB so batch=4 forces multi-batch chunking (chunk <= 2, b0 > 0)
          Config cfg{};
          cfg.enabled = true;
          cfg.scheme = 2;
          cfg.crt_moduli = 16;
          cfg.min_batched_dim = 1;
          cfg.min_batched_max_dim = 1;
          cfg.min_batched_k = 1;
          cfg.min_batched_macs = 1;
          cfg.min_effective_bits = 55;
          cfg.max_k_tile = 16384;
          cfg.max_workspace_bytes = 48ULL << 20;
          cfg.enable_anomaly_fallback = true;
          ws.reset_stats();
          reset_process_ozaki_ii_local_fallback_count();
          check_cublas(
              dgemm_strided_batched_rm(handle, stream, ws, cfg, false, false, m, n, k, alpha, da, k,
                                       sa, db, n, sb, beta, dc_oz, n, sc, batch),
              "testB2 oz");

          std::vector<double> h_oz(batch * m * n), h_ref(batch * m * n);
          check_cuda(
              cudaMemcpy(h_oz.data(), dc_oz, h_oz.size() * sizeof(double), cudaMemcpyDeviceToHost),
              "testB2 d2h oz");
          check_cuda(cudaMemcpy(h_ref.data(), dc_ref, h_ref.size() * sizeof(double),
                                cudaMemcpyDeviceToHost),
                     "testB2 d2h ref");
          const auto err = compute_error(h_oz, h_ref);
          const auto lfb = ws.stats().local_fallback_calls;
          const auto gfb = process_ozaki_ii_local_fallback_count();
          cudaFree(da);
          cudaFree(db);
          cudaFree(dc_oz);
          cudaFree(dc_ref);

          std::cout << "[PASS] Test B2 (64x64x16384 batch=4 multi-chunk beta=1.0 trailing 54-bit "
                       "local FB): local_fb="
                    << lfb << " global_fb=" << gfb << " rel_frob=" << std::scientific
                    << std::setprecision(2) << err.rel_frob << "\n";
          require(lfb >= 1 && gfb >= 1,
                  "Test B2 must trigger local fallback on trailing batch chunk");
          require(err.rel_frob <= 1.0e-13, "Test B2 parity vs native FP64 must be <= 1e-13");
        }

        // --- Test B3: Pointer-array batched (dgemm_ptr_batched_cm) parity + beta=1.0 ESC local FB
        // ---
        {
          const std::size_t m_cm = 64, n_cm = 64, k_cm = 128, batch = 4;
          std::vector<double> ha(batch * m_cm * k_cm), hb(batch * k_cm * n_cm),
              hc0(batch * m_cm * n_cm);
          for (double& v : ha) v = udist(rng);
          for (double& v : hb) v = udist(rng);
          for (double& v : hc0) v = 3.0 * udist(rng);

          double *da = nullptr, *db = nullptr, *dc_oz = nullptr, *dc_ref = nullptr;
          check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "ptr a");
          check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "ptr b");
          check_cuda(cudaMalloc(&dc_oz, hc0.size() * sizeof(double)), "ptr coz");
          check_cuda(cudaMalloc(&dc_ref, hc0.size() * sizeof(double)), "ptr cref");
          check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "ptr h2d a");
          check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "ptr h2d b");
          check_cuda(
              cudaMemcpy(dc_oz, hc0.data(), hc0.size() * sizeof(double), cudaMemcpyHostToDevice),
              "ptr h2d coz");
          check_cuda(
              cudaMemcpy(dc_ref, hc0.data(), hc0.size() * sizeof(double), cudaMemcpyHostToDevice),
              "ptr h2d cref");

          std::vector<const double*> h_pa(batch), h_pb(batch);
          std::vector<double*> h_pc_oz(batch), h_pc_ref(batch);
          for (std::size_t b = 0; b < batch; ++b) {
            h_pa[b] = da + b * m_cm * k_cm;
            h_pb[b] = db + b * k_cm * n_cm;
            h_pc_oz[b] = dc_oz + b * m_cm * n_cm;
            h_pc_ref[b] = dc_ref + b * m_cm * n_cm;
          }
          const double **d_pa = nullptr, **d_pb = nullptr;
          double **d_pc_oz = nullptr, **d_pc_ref = nullptr;
          check_cuda(cudaMalloc(&d_pa, batch * sizeof(const double*)), "ptr d_pa");
          check_cuda(cudaMalloc(&d_pb, batch * sizeof(const double*)), "ptr d_pb");
          check_cuda(cudaMalloc(&d_pc_oz, batch * sizeof(double*)), "ptr d_pcoz");
          check_cuda(cudaMalloc(&d_pc_ref, batch * sizeof(double*)), "ptr d_pcref");
          check_cuda(
              cudaMemcpy(d_pa, h_pa.data(), batch * sizeof(const double*), cudaMemcpyHostToDevice),
              "ptr h2d pa");
          check_cuda(
              cudaMemcpy(d_pb, h_pb.data(), batch * sizeof(const double*), cudaMemcpyHostToDevice),
              "ptr h2d pb");
          check_cuda(
              cudaMemcpy(d_pc_oz, h_pc_oz.data(), batch * sizeof(double*), cudaMemcpyHostToDevice),
              "ptr h2d pcoz");
          check_cuda(cudaMemcpy(d_pc_ref, h_pc_ref.data(), batch * sizeof(double*),
                                cudaMemcpyHostToDevice),
                     "ptr h2d pcref");

          const double alpha = -0.75, beta = 1.0;
          check_cublas(cublasDgemmBatched(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(m_cm), int(n_cm),
                                          int(k_cm), &alpha, d_pa, int(m_cm), d_pb, int(k_cm),
                                          &beta, d_pc_ref, int(m_cm), int(batch)),
                       "ptr ref");

          Config cfg{};
          cfg.enabled = true;
          cfg.enable_ptr_batched = true;
          cfg.scheme = 2;
          cfg.crt_moduli = 16;
          cfg.min_batched_dim = 1;
          cfg.min_batched_max_dim = 1;
          cfg.min_batched_k = 1;
          cfg.min_batched_macs = 1;
          cfg.min_effective_bits = 55;
          cfg.enable_anomaly_fallback = true;
          ws.reset_stats();
          reset_process_ozaki_ii_local_fallback_count();
          check_cublas(
              dgemm_ptr_batched_cm(handle, stream, ws, cfg, CUBLAS_OP_N, CUBLAS_OP_N, m_cm, n_cm,
                                   k_cm, alpha, d_pa, m_cm, d_pb, k_cm, beta, d_pc_oz, m_cm, batch),
              "ptr oz crt");

          std::vector<double> h_oz(hc0.size()), h_ref(hc0.size());
          check_cuda(
              cudaMemcpy(h_oz.data(), dc_oz, h_oz.size() * sizeof(double), cudaMemcpyDeviceToHost),
              "ptr d2h oz");
          check_cuda(cudaMemcpy(h_ref.data(), dc_ref, h_ref.size() * sizeof(double),
                                cudaMemcpyDeviceToHost),
                     "ptr d2h ref");
          const auto err_crt = compute_error(h_oz, h_ref);
          require(ws.stats().crt_calls == 1 && ws.stats().local_fallback_calls == 0,
                  "ptr-batched normal case must use CRT with 0 local fallbacks");
          require(err_crt.rel_frob <= 1.0e-14, "ptr-batched CRT rel_frob exceeded 1e-14");

          // Force ESC local fallback on ptr-batched with beta=1.0 (min_effective_bits = 62)
          check_cuda(
              cudaMemcpy(dc_oz, hc0.data(), hc0.size() * sizeof(double), cudaMemcpyHostToDevice),
              "ptr h2d coz2");
          cfg.min_effective_bits = 62;
          ws.reset_stats();
          reset_process_ozaki_ii_local_fallback_count();
          check_cublas(
              dgemm_ptr_batched_cm(handle, stream, ws, cfg, CUBLAS_OP_N, CUBLAS_OP_N, m_cm, n_cm,
                                   k_cm, alpha, d_pa, m_cm, d_pb, k_cm, beta, d_pc_oz, m_cm, batch),
              "ptr oz esc fb");
          check_cuda(
              cudaMemcpy(h_oz.data(), dc_oz, h_oz.size() * sizeof(double), cudaMemcpyDeviceToHost),
              "ptr d2h oz2");
          const auto err_fb = compute_error(h_oz, h_ref);
          const auto ptr_lfb = ws.stats().local_fallback_calls;
          const auto ptr_gfb = process_ozaki_ii_local_fallback_count();

          cudaFree(d_pa);
          cudaFree(d_pb);
          cudaFree(d_pc_oz);
          cudaFree(d_pc_ref);
          cudaFree(da);
          cudaFree(db);
          cudaFree(dc_oz);
          cudaFree(dc_ref);

          std::cout << "[PASS] GPU-CRT pointer-batched (batch=" << batch
                    << ", beta=1.0): crt rel_frob=" << std::scientific << std::setprecision(2)
                    << err_crt.rel_frob << " | esc-62 local_fb=" << ptr_lfb
                    << " global_fb=" << ptr_gfb << " fb rel_frob=" << err_fb.rel_frob << "\n";
          require(ptr_lfb >= 1 && ptr_gfb >= 1 && err_fb.rel_frob <= 1.0e-13,
                  "ptr-batched ESC local fallback with beta=1.0 failed");
        }

        // --- Test C1: Fail-closed has_device_anomaly (nullptr, normal zero/nonzero flag, active
        // CUDA Graph capture) ---
        {
          Config cfg{};
          cfg.enable_anomaly_fallback = true;
          require(generativeqc::tensor::ozaki_ii::detail::has_device_anomaly(nullptr, stream, cfg),
                  "Test C1: nullptr d_anomaly with fallback enabled must fail-closed (true)");
          Config cfg_off{};
          cfg_off.enable_anomaly_fallback = false;
          require(
              !generativeqc::tensor::ozaki_ii::detail::has_device_anomaly(nullptr, stream, cfg_off),
              "Test C1: disabled anomaly fallback must return false");

          int* d_flag = nullptr;
          check_cuda(cudaMalloc(&d_flag, sizeof(int)), "testC1 d_flag");
          check_cuda(cudaMemsetAsync(d_flag, 0, sizeof(int), stream), "testC1 zero");
          check_cuda(cudaStreamSynchronize(stream), "testC1 sync zero");
          require(!generativeqc::tensor::ozaki_ii::detail::has_device_anomaly(d_flag, stream, cfg),
                  "Test C1: zeroed valid d_anomaly on normal stream must return false");

          const int h_one = 1;
          check_cuda(cudaMemcpyAsync(d_flag, &h_one, sizeof(int), cudaMemcpyHostToDevice, stream),
                     "testC1 set 1");
          check_cuda(cudaStreamSynchronize(stream), "testC1 sync one");
          require(generativeqc::tensor::ozaki_ii::detail::has_device_anomaly(d_flag, stream, cfg),
                  "Test C1: nonzero valid d_anomaly on normal stream must return true");

          check_cuda(cudaMemsetAsync(d_flag, 0, sizeof(int), stream), "testC1 re-zero");
          check_cuda(cudaStreamSynchronize(stream), "testC1 sync re-zero");

          // Active CUDA Graph capture on a non-blocking stream must fail-closed (true) without
          // invalidating capture.
          cudaStream_t cap_stream = nullptr;
          check_cuda(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking),
                     "testC1 stream");
          check_cuda(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal),
                     "testC1 begin cap");
          const bool cap_res =
              generativeqc::tensor::ozaki_ii::detail::has_device_anomaly(d_flag, cap_stream, cfg);
          cudaGraph_t cap_graph = nullptr;
          check_cuda(cudaStreamEndCapture(cap_stream, &cap_graph), "testC1 end cap");
          cudaGraphDestroy(cap_graph);
          cudaStreamDestroy(cap_stream);
          cudaFree(d_flag);
          require(cap_res, "Test C1: active CUDA Graph capture must fail-closed (return true)");
          std::cout << "[PASS] Test C1 (has_device_anomaly fail-closed: nullptr, normal "
                       "zero/nonzero, active Graph capture)\n";
        }

        // --- Test C2: End-to-end dgemm_rm under CUDA Graph capture must fall back to native FP64
        // ---
        {
          const std::size_t m = 128, n = 128, k = 256;
          std::vector<double> ha(m * k), hb(k * n), hc0(m * n, 0.0);
          for (double& v : ha) v = udist(rng);
          for (double& v : hb) v = udist(rng);

          double *da = nullptr, *db = nullptr, *dc_oz = nullptr, *dc_ref = nullptr;
          check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "testC2 a");
          check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "testC2 b");
          check_cuda(cudaMalloc(&dc_oz, hc0.size() * sizeof(double)), "testC2 coz");
          check_cuda(cudaMalloc(&dc_ref, hc0.size() * sizeof(double)), "testC2 cref");
          check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "testC2 h2d a");
          check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "testC2 h2d b");
          check_cuda(cudaMemset(dc_oz, 0, hc0.size() * sizeof(double)), "testC2 zero oz");
          check_cuda(cudaMemset(dc_ref, 0, hc0.size() * sizeof(double)), "testC2 zero ref");

          const double alpha = 1.0, beta = 0.0;
          check_cublas(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, int(n), int(m), int(k), &alpha,
                                   db, int(n), da, int(k), &beta, dc_ref, int(n)),
                       "testC2 ref");
          check_cuda(cudaStreamSynchronize(stream), "testC2 ref sync");

          cudaStream_t cap_stream = nullptr;
          check_cuda(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking),
                     "testC2 cap_stream");
          check_cublas(cublasSetStream(handle, cap_stream), "testC2 set cap_stream");

          // Pre-warm workspace slab outside capture so allocation is not attempted inside capture.
          Config cfg{};
          cfg.enabled = true;
          cfg.scheme = 2;
          cfg.crt_moduli = 16;
          cfg.min_dim = 1;
          cfg.min_macs = 1;
          cfg.min_effective_bits = 55;
          cfg.max_workspace_bytes = 64ULL << 20;
          cfg.enable_anomaly_fallback = true;
          (void)ws.acquire(16ULL << 20, cfg.max_workspace_bytes, nullptr);
          ws.reset_stats();
          reset_process_ozaki_ii_local_fallback_count();

          check_cuda(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal),
                     "testC2 begin cap");
          const cublasStatus_t cap_st = dgemm_rm(handle, cap_stream, ws, cfg, false, false, m, n, k,
                                                 alpha, da, k, db, n, beta, dc_oz, n);
          cudaGraph_t graph = nullptr;
          check_cuda(cudaStreamEndCapture(cap_stream, &graph), "testC2 end cap");
          check_cublas(cublasSetStream(handle, stream), "testC2 restore stream");
          require(cap_st == CUBLAS_STATUS_SUCCESS,
                  "Test C2: dgemm_rm under capture must succeed via native FP64 fallback");

          cudaGraphExec_t exec = nullptr;
          check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "testC2 inst");
          check_cuda(cudaGraphLaunch(exec, cap_stream), "testC2 launch");
          check_cuda(cudaStreamSynchronize(cap_stream), "testC2 sync");
          cudaGraphExecDestroy(exec);
          cudaGraphDestroy(graph);
          cudaStreamDestroy(cap_stream);

          std::vector<double> h_oz(m * n), h_ref(m * n);
          check_cuda(
              cudaMemcpy(h_oz.data(), dc_oz, h_oz.size() * sizeof(double), cudaMemcpyDeviceToHost),
              "testC2 d2h oz");
          check_cuda(cudaMemcpy(h_ref.data(), dc_ref, h_ref.size() * sizeof(double),
                                cudaMemcpyDeviceToHost),
                     "testC2 d2h ref");
          const auto err = compute_error(h_oz, h_ref);
          const auto lfb = ws.stats().local_fallback_calls;
          const auto gfb = process_ozaki_ii_local_fallback_count();
          cudaFree(da);
          cudaFree(db);
          cudaFree(dc_oz);
          cudaFree(dc_ref);

          require(lfb >= 1 && gfb >= 1,
                  "Test C2 must trigger local fallback during CUDA Graph capture");
          require(err.rel_frob <= 1.0e-14, "Test C2 native FP64 fallback parity must be <= 1e-14");
          std::cout << "[PASS] Test C2 (CUDA Graph capture dgemm_rm fail-closed native FP64 FB): "
                       "local_fb="
                    << lfb << " global_fb=" << gfb << " rel_frob=" << std::scientific
                    << std::setprecision(2) << err.rel_frob << "\n";
        }

        // --- Test C3: dd_gemm_rm under active CUDA Graph capture must fail-closed with
        // CUBLAS_STATUS_NOT_SUPPORTED without invalidating capture ---
        {
          const std::size_t m = 64, n = 64, k = 64;
          std::vector<double> ha(m * k), hb(k * n);
          for (double& v : ha) v = udist(rng);
          for (double& v : hb) v = udist(rng);

          double *da = nullptr, *db = nullptr, *dc_dd = nullptr;
          check_cuda(cudaMalloc(&da, ha.size() * sizeof(double)), "testC3 a");
          check_cuda(cudaMalloc(&db, hb.size() * sizeof(double)), "testC3 b");
          check_cuda(cudaMalloc(&dc_dd, m * n * sizeof(double)), "testC3 c");
          check_cuda(cudaMemcpy(da, ha.data(), ha.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "testC3 h2d a");
          check_cuda(cudaMemcpy(db, hb.data(), hb.size() * sizeof(double), cudaMemcpyHostToDevice),
                     "testC3 h2d b");
          check_cuda(cudaMemset(dc_dd, 0, m * n * sizeof(double)), "testC3 zero c");

          cudaStream_t cap_stream = nullptr;
          check_cuda(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking),
                     "testC3 cap_stream");
          check_cublas(cublasSetStream(handle, cap_stream), "testC3 set cap_stream");

          // Pre-warm workspace outside capture so slab acquisition does not allocate during
          // capture.
          Config cfg{};
          cfg.enabled = true;
          cfg.scheme = 2;
          cfg.max_workspace_bytes = 64ULL << 20;
          cfg.enable_anomaly_fallback = true;
          (void)ws.acquire(16ULL << 20, cfg.max_workspace_bytes, nullptr);
          ws.reset_stats();

          check_cuda(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeThreadLocal),
                     "testC3 begin cap");
          const cublasStatus_t cap_st = dd_gemm_rm(handle, cap_stream, ws, cfg, false, false, m, n,
                                                   k, 1.0, da, k, db, n, 0.0, dc_dd, n);
          cudaGraph_t graph = nullptr;
          check_cuda(cudaStreamEndCapture(cap_stream, &graph), "testC3 end cap");
          check_cublas(cublasSetStream(handle, stream), "testC3 restore stream");
          const auto fb_calls = ws.stats().fallback_calls;

          cudaGraphDestroy(graph);
          cudaStreamDestroy(cap_stream);
          cudaFree(da);
          cudaFree(db);
          cudaFree(dc_dd);

          require(cap_st == CUBLAS_STATUS_NOT_SUPPORTED,
                  "Test C3: dd_gemm_rm under active CUDA Graph capture must return "
                  "CUBLAS_STATUS_NOT_SUPPORTED");
          require(fb_calls >= 1,
                  "Test C3: dd_gemm_rm under active CUDA Graph capture must increment "
                  "fallback_calls");
          std::cout << "[PASS] Test C3 (CUDA Graph capture dd_gemm_rm fail-closed "
                       "NOT_SUPPORTED): fallback_calls="
                    << fb_calls << "\n";
        }

        // --- Test D: Hardware-adaptive native FP64 policy (fp_ratio <= 4 bypasses CRT16,
        //             1:64 keeps CRT16), explicit-stream RAII guard across all 3 FP64 entry
        //             points, and 112-bit DD CRT30 preservation ---
        {
          cudaStream_t td_stream = nullptr;
          cudaStream_t alt_stream = nullptr;
          cublasHandle_t td_handle = nullptr;
          check_cuda(cudaStreamCreateWithFlags(&td_stream, cudaStreamNonBlocking), "testD stream");
          check_cuda(cudaStreamCreateWithFlags(&alt_stream, cudaStreamNonBlocking),
                     "testD alt stream");
          check_cublas(cublasCreate(&td_handle), "testD handle");
          check_cublas(cublasSetStream(td_handle, td_stream), "testD bind stream");

          int dev_id = -1, cc_major = 0, cc_minor = 0, fp_ratio = 0;
          check_cuda(cudaGetDevice(&dev_id), "testD get device");
          check_cuda(cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev_id),
                     "testD major");
          check_cuda(cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev_id),
                     "testD minor");
          check_cuda(cudaDeviceGetAttribute(&fp_ratio, cudaDevAttrSingleToDoublePrecisionPerfRatio,
                                            dev_id),
                     "testD fp_ratio");
          const bool expect_native_fp64 = (cc_major >= 8 && fp_ratio > 0 && fp_ratio <= 4);
          // Match ozaki2_env_disabled() in src/tensor/cuda_ozaki_ii.cu verbatim.
          const bool env_disabled = []() {
            for (const char* name : {"GQC_OZAKI_DISABLE", "GENERATIVEQC_OZAKI2_DISABLE"}) {
              const char* v = std::getenv(name);
              if (v != nullptr && v[0] != '\0') {
                const std::string_view sv(v);
                if (sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON") {
                  return true;
                }
              }
            }
            const char* m = std::getenv("GQC_OZAKI_MODE");
            if (m != nullptr && m[0] != '\0') {
              const std::string_view sv(m);
              if (sv == "0" || sv == "off" || sv == "OFF" || sv == "false" || sv == "FALSE") {
                return true;
              }
            }
            return false;
          }();

          const int m = 512, n = 512, k = 512;               // 134M MACs > 64M production threshold
          const int bm = 384, bn = 384, bk = 384, bcnt = 2;  // 113M MACs > 64M batched threshold
          const std::size_t sq_elems = std::size_t(m) * n;
          const std::size_t b_elems = std::size_t(bcnt) * std::size_t(bm) * bn;
          const std::size_t max_elems = std::max(sq_elems, b_elems);
          std::vector<double> ha(max_elems), hb(max_elems), h_prod(max_elems), h_ref(max_elems);
          for (double& v : ha) v = udist(rng);
          for (double& v : hb) v = udist(rng);
          double *da = nullptr, *db = nullptr, *dc_prod = nullptr, *dc_ref = nullptr;
          check_cuda(cudaMalloc(&da, max_elems * sizeof(double)), "testD a");
          check_cuda(cudaMalloc(&db, max_elems * sizeof(double)), "testD b");
          check_cuda(cudaMalloc(&dc_prod, max_elems * sizeof(double)), "testD cprod");
          check_cuda(cudaMalloc(&dc_ref, max_elems * sizeof(double)), "testD cref");
          check_cuda(cudaMemcpyAsync(da, ha.data(), max_elems * sizeof(double),
                                     cudaMemcpyHostToDevice, td_stream),
                     "testD h2d a");
          check_cuda(cudaMemcpyAsync(db, hb.data(), max_elems * sizeof(double),
                                     cudaMemcpyHostToDevice, td_stream),
                     "testD h2d b");
          check_cuda(cudaStreamSynchronize(td_stream), "testD sync h2d");

          const double alpha = 1.0, beta = 0.0;
          const long long b_stride = static_cast<long long>(bm) * bn;
          auto check_ws_policy = [&](std::size_t ws_b, const char* msg) {
            if (expect_native_fp64 || env_disabled) {
              require(ws_b == 0, msg);
            } else {
              require(ws_b > 0, msg);
            }
          };

          // 1a) Row-major FP64 entry point
          check_cuda(cudaMemsetAsync(dc_prod, 0, sq_elems * sizeof(double), td_stream),
                     "testD zero rm");
          check_cublas(cublasDgemm(td_handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, db, n, da,
                                   k, &beta, dc_ref, n),
                       "testD rm ref");
          generativeqc::tensor::ozaki_ii::release_thread_ozaki_ii_workspace();
          check_cublas(generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_row_major_if_profitable(
                           td_handle, td_stream, false, false, m, n, k, alpha, da, k, db, n, beta,
                           dc_prod, n),
                       "testD rm prod");
          check_cuda(cudaMemcpyAsync(h_prod.data(), dc_prod, sq_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, td_stream),
                     "testD d2h rm prod");
          check_cuda(cudaMemcpyAsync(h_ref.data(), dc_ref, sq_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, td_stream),
                     "testD d2h rm ref");
          check_cuda(cudaStreamSynchronize(td_stream), "testD sync rm");
          const std::size_t ws_after_fp64 =
              generativeqc::tensor::ozaki_ii::thread_ozaki_ii_workspace_bytes();
          const auto err_fp64 =
              compute_error(std::vector<double>(h_prod.begin(), h_prod.begin() + sq_elems),
                            std::vector<double>(h_ref.begin(), h_ref.begin() + sq_elems));
          require(err_fp64.rel_frob <= 1.0e-13, "Test D: row-major FP64 parity failed");
          check_ws_policy(ws_after_fp64, "Test D: row-major workspace policy mismatch");

          // 1b) Col-major FP64 entry point
          check_cuda(cudaMemsetAsync(dc_prod, 0, sq_elems * sizeof(double), td_stream),
                     "testD zero cm");
          check_cublas(cublasDgemm(td_handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, da, m, db,
                                   k, &beta, dc_ref, m),
                       "testD cm ref");
          generativeqc::tensor::ozaki_ii::release_thread_ozaki_ii_workspace();
          check_cublas(generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_if_profitable(
                           td_handle, td_stream, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, da, m,
                           db, k, &beta, dc_prod, m),
                       "testD cm prod");
          check_cuda(cudaMemcpyAsync(h_prod.data(), dc_prod, sq_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, td_stream),
                     "testD d2h cm prod");
          check_cuda(cudaMemcpyAsync(h_ref.data(), dc_ref, sq_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, td_stream),
                     "testD d2h cm ref");
          check_cuda(cudaStreamSynchronize(td_stream), "testD sync cm");
          const auto err_cm =
              compute_error(std::vector<double>(h_prod.begin(), h_prod.begin() + sq_elems),
                            std::vector<double>(h_ref.begin(), h_ref.begin() + sq_elems));
          require(err_cm.rel_frob <= 1.0e-13, "Test D: col-major FP64 parity failed");
          check_ws_policy(generativeqc::tensor::ozaki_ii::thread_ozaki_ii_workspace_bytes(),
                          "Test D: col-major workspace policy mismatch");

          // 1c) Strided-batched FP64 entry point
          check_cuda(cudaMemsetAsync(dc_prod, 0, b_elems * sizeof(double), td_stream),
                     "testD zero sb");
          check_cublas(cublasDgemmStridedBatched(td_handle, CUBLAS_OP_N, CUBLAS_OP_N, bn, bm, bk,
                                                 &alpha, db, bn, b_stride, da, bk, b_stride, &beta,
                                                 dc_ref, bn, b_stride, bcnt),
                       "testD sb ref");
          generativeqc::tensor::ozaki_ii::release_thread_ozaki_ii_workspace();
          check_cublas(
              generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_strided_batched_rm_if_profitable(
                  td_handle, td_stream, false, false, bm, bn, bk, alpha, da, bk, b_stride, db, bn,
                  b_stride, beta, dc_prod, bn, b_stride, bcnt),
              "testD sb prod");
          check_cuda(cudaMemcpyAsync(h_prod.data(), dc_prod, b_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, td_stream),
                     "testD d2h sb prod");
          check_cuda(cudaMemcpyAsync(h_ref.data(), dc_ref, b_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, td_stream),
                     "testD d2h sb ref");
          check_cuda(cudaStreamSynchronize(td_stream), "testD sync sb");
          const auto err_sb =
              compute_error(std::vector<double>(h_prod.begin(), h_prod.begin() + b_elems),
                            std::vector<double>(h_ref.begin(), h_ref.begin() + b_elems));
          require(err_sb.rel_frob <= 1.0e-13, "Test D: strided-batched FP64 parity failed");
          check_ws_policy(generativeqc::tensor::ozaki_ii::thread_ozaki_ii_workspace_bytes(),
                          "Test D: strided-batched workspace policy mismatch");

          // 2) Cross-stream alignment & RAII restoration across all 3 FP64 entry points:
          //    td_handle stays bound to td_stream while explicit calls execute on alt_stream.
          cudaStream_t restored_stream = nullptr;

          // 2a) Row-major on alt_stream
          check_cublas(cublasDgemm(td_handle, CUBLAS_OP_N, CUBLAS_OP_N, n, m, k, &alpha, db, n, da,
                                   k, &beta, dc_ref, n),
                       "testD alt rm ref");
          check_cuda(cudaMemcpyAsync(h_ref.data(), dc_ref, sq_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, td_stream),
                     "testD d2h alt rm ref");
          check_cuda(cudaStreamSynchronize(td_stream), "testD sync alt rm ref");
          check_cuda(cudaMemsetAsync(dc_prod, 0, sq_elems * sizeof(double), alt_stream),
                     "testD zero alt rm");
          check_cublas(generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_row_major_if_profitable(
                           td_handle, alt_stream, false, false, m, n, k, alpha, da, k, db, n, beta,
                           dc_prod, n),
                       "testD alt rm prod");
          check_cublas(cublasGetStream(td_handle, &restored_stream), "testD get restored rm");
          require(restored_stream == td_stream,
                  "Test D: ScopedCublasStreamGuard must restore handle stream (row-major)");
          check_cuda(cudaMemcpyAsync(h_prod.data(), dc_prod, sq_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, alt_stream),
                     "testD d2h alt rm prod");
          check_cuda(cudaStreamSynchronize(alt_stream), "testD sync alt rm");
          const auto err_alt_rm =
              compute_error(std::vector<double>(h_prod.begin(), h_prod.begin() + sq_elems),
                            std::vector<double>(h_ref.begin(), h_ref.begin() + sq_elems));
          require(err_alt_rm.rel_frob <= 1.0e-13,
                  "Test D: cross-stream explicit-stream row-major FP64 parity failed");

          // 2b) Col-major on alt_stream
          check_cublas(cublasDgemm(td_handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, da, m, db,
                                   k, &beta, dc_ref, m),
                       "testD alt cm ref");
          check_cuda(cudaMemcpyAsync(h_ref.data(), dc_ref, sq_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, td_stream),
                     "testD d2h alt cm ref");
          check_cuda(cudaStreamSynchronize(td_stream), "testD sync alt cm ref");
          check_cuda(cudaMemsetAsync(dc_prod, 0, sq_elems * sizeof(double), alt_stream),
                     "testD zero alt cm");
          check_cublas(generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_if_profitable(
                           td_handle, alt_stream, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha, da, m,
                           db, k, &beta, dc_prod, m),
                       "testD alt cm prod");
          check_cublas(cublasGetStream(td_handle, &restored_stream), "testD get restored cm");
          require(restored_stream == td_stream,
                  "Test D: ScopedCublasStreamGuard must restore handle stream (col-major)");
          check_cuda(cudaMemcpyAsync(h_prod.data(), dc_prod, sq_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, alt_stream),
                     "testD d2h alt cm prod");
          check_cuda(cudaStreamSynchronize(alt_stream), "testD sync alt cm");
          const auto err_alt_cm =
              compute_error(std::vector<double>(h_prod.begin(), h_prod.begin() + sq_elems),
                            std::vector<double>(h_ref.begin(), h_ref.begin() + sq_elems));
          require(err_alt_cm.rel_frob <= 1.0e-13,
                  "Test D: cross-stream explicit-stream col-major FP64 parity failed");

          // 2c) Strided-batched on alt_stream
          check_cublas(cublasDgemmStridedBatched(td_handle, CUBLAS_OP_N, CUBLAS_OP_N, bn, bm, bk,
                                                 &alpha, db, bn, b_stride, da, bk, b_stride, &beta,
                                                 dc_ref, bn, b_stride, bcnt),
                       "testD alt sb ref");
          check_cuda(cudaMemcpyAsync(h_ref.data(), dc_ref, b_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, td_stream),
                     "testD d2h alt sb ref");
          check_cuda(cudaStreamSynchronize(td_stream), "testD sync alt sb ref");
          check_cuda(cudaMemsetAsync(dc_prod, 0, b_elems * sizeof(double), alt_stream),
                     "testD zero alt sb");
          check_cublas(
              generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_strided_batched_rm_if_profitable(
                  td_handle, alt_stream, false, false, bm, bn, bk, alpha, da, bk, b_stride, db, bn,
                  b_stride, beta, dc_prod, bn, b_stride, bcnt),
              "testD alt sb prod");
          check_cublas(cublasGetStream(td_handle, &restored_stream), "testD get restored sb");
          require(restored_stream == td_stream,
                  "Test D: ScopedCublasStreamGuard must restore handle stream (strided-batched)");
          check_cuda(cudaMemcpyAsync(h_prod.data(), dc_prod, b_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, alt_stream),
                     "testD d2h alt sb prod");
          check_cuda(cudaStreamSynchronize(alt_stream), "testD sync alt sb");
          const auto err_alt_sb =
              compute_error(std::vector<double>(h_prod.begin(), h_prod.begin() + b_elems),
                            std::vector<double>(h_ref.begin(), h_ref.begin() + b_elems));
          require(err_alt_sb.rel_frob <= 1.0e-13,
                  "Test D: cross-stream explicit-stream strided-batched FP64 parity failed");

          // 3) Independent 112-bit DD CRT30 verification (random layout parity + catastrophic
          //    cancellation).
          const int dm = 128, dn = 128, dk = 128;
          const std::size_t dd_elems = std::size_t(dm) * dn;
          constexpr double kSentinel = -9876.54321;
          std::vector<double> h_dd_out(dd_elems), h_dd_ref(dd_elems),
              h_dd_sentinel(dd_elems, kSentinel);
          check_cublas(cublasDgemm(td_handle, CUBLAS_OP_N, CUBLAS_OP_N, dn, dm, dk, &alpha, db, dn,
                                   da, dk, &beta, dc_ref, dn),
                       "testD dd rand ref");
          check_cuda(cudaMemcpyAsync(h_dd_ref.data(), dc_ref, dd_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, td_stream),
                     "testD d2h dd rand ref");
          generativeqc::tensor::ozaki_ii::release_thread_ozaki_ii_workspace();
          check_cuda(cudaMemcpyAsync(dc_prod, h_dd_sentinel.data(), dd_elems * sizeof(double),
                                     cudaMemcpyHostToDevice, td_stream),
                     "testD h2d dd sentinel");
          const cublasStatus_t dd_rand_st =
              generativeqc::tensor::ozaki_ii::ozaki_ii_dd_gemm_row_major_pooled(
                  td_handle, td_stream, false, false, dm, dn, dk, 1.0, da, dk, db, dn, 0.0, dc_prod,
                  dn);
          check_cuda(cudaMemcpyAsync(h_dd_out.data(), dc_prod, dd_elems * sizeof(double),
                                     cudaMemcpyDeviceToHost, td_stream),
                     "testD d2h dd rand out");
          check_cuda(cudaStreamSynchronize(td_stream), "testD sync dd rand");
          const std::size_t ws_after_dd =
              generativeqc::tensor::ozaki_ii::thread_ozaki_ii_workspace_bytes();

          double dd_rand_rel = -1.0;
          double dd_cancel_rel = -1.0;
          double fp64_cancel_err = -1.0;
          if (!env_disabled) {
            require(dd_rand_st == CUBLAS_STATUS_SUCCESS && ws_after_dd > 0,
                    "Test D: DD CRT30 random GEMM must execute and succeed on all SM80+ GPUs");
            dd_rand_rel = compute_error(h_dd_out, h_dd_ref).rel_frob;
            require(dd_rand_rel <= 1.0e-14, "Test D: DD CRT30 random parity failed");

            // Catastrophic cancellation fixture:
            // A = [+2^28 x32, 2^-34 x64, -2^28 x32], B = +2^28 -> exact C = 1.0.
            const double big_v = std::ldexp(1.0, 28), tiny_v = std::ldexp(1.0, -34);
            std::vector<double> h_ca(std::size_t(dm) * dk, 0.0), h_cb(std::size_t(dk) * dn, big_v),
                h_ce(dd_elems, 1.0);
            for (int i = 0; i < dm; ++i) {
              for (int kk = 0; kk < 32; ++kk) h_ca[std::size_t(i) * dk + kk] = big_v;
              for (int kk = 32; kk < 96; ++kk) h_ca[std::size_t(i) * dk + kk] = tiny_v;
              for (int kk = 96; kk < 128; ++kk) h_ca[std::size_t(i) * dk + kk] = -big_v;
            }
            check_cuda(cudaMemcpyAsync(da, h_ca.data(), h_ca.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, td_stream),
                       "testD h2d ca");
            check_cuda(cudaMemcpyAsync(db, h_cb.data(), h_cb.size() * sizeof(double),
                                       cudaMemcpyHostToDevice, td_stream),
                       "testD h2d cb");
            check_cuda(cudaMemsetAsync(dc_ref, 0, dd_elems * sizeof(double), td_stream),
                       "testD zero cref");
            check_cublas(cublasDgemm(td_handle, CUBLAS_OP_N, CUBLAS_OP_N, dn, dm, dk, &alpha, db,
                                     dn, da, dk, &beta, dc_ref, dn),
                         "testD cancel fp64");
            check_cuda(cudaMemcpyAsync(h_dd_ref.data(), dc_ref, dd_elems * sizeof(double),
                                       cudaMemcpyDeviceToHost, td_stream),
                       "testD d2h cancel fp64");
            check_cuda(cudaMemsetAsync(dc_prod, 0, dd_elems * sizeof(double), td_stream),
                       "testD zero cprod");
            check_cublas(generativeqc::tensor::ozaki_ii::ozaki_ii_dd_gemm_row_major_pooled(
                             td_handle, td_stream, false, false, dm, dn, dk, 1.0, da, dk, db, dn,
                             0.0, dc_prod, dn),
                         "testD cancel dd");
            check_cuda(cudaMemcpyAsync(h_dd_out.data(), dc_prod, dd_elems * sizeof(double),
                                       cudaMemcpyDeviceToHost, td_stream),
                       "testD d2h cancel dd");
            check_cuda(cudaStreamSynchronize(td_stream), "testD sync cancel");
            for (double v : h_dd_ref) {
              require(std::isfinite(v), "Test D: FP64 cancel reference must be finite");
            }
            fp64_cancel_err = compute_error(h_dd_ref, h_ce).rel_frob;
            dd_cancel_rel = compute_error(h_dd_out, h_ce).rel_frob;
            require(fp64_cancel_err >= 0.5 && fp64_cancel_err <= 2.0,
                    "Test D: FP64 cancel reference must exhibit clean catastrophic cancellation");
            require(dd_cancel_rel <= 1.0e-14,
                    "Test D: DD CRT30 must recover exact 1.0 cancellation result");
          } else {
            require(dd_rand_st == CUBLAS_STATUS_NOT_SUPPORTED && ws_after_dd == 0,
                    "Test D: env-disabled DD CRT30 must return NOT_SUPPORTED without workspace");
            for (double v : h_dd_out) {
              require(v == kSentinel, "Test D: env-disabled DD must preserve sentinel");
            }
          }

          generativeqc::tensor::ozaki_ii::release_thread_ozaki_ii_workspace();
          check_cuda(cudaFree(da), "testD free da");
          check_cuda(cudaFree(db), "testD free db");
          check_cuda(cudaFree(dc_prod), "testD free dc_prod");
          check_cuda(cudaFree(dc_ref), "testD free dc_ref");
          check_cublas(cublasDestroy(td_handle), "testD destroy handle");
          check_cuda(cudaStreamDestroy(alt_stream), "testD destroy alt stream");
          check_cuda(cudaStreamDestroy(td_stream), "testD destroy stream");

          const char* fp64_path =
              (expect_native_fp64 || env_disabled)
                  ? (env_disabled ? "NATIVE_FP64(env_disabled)" : "NATIVE_FP64(hw_fp_ratio)")
                  : "CRT16";
          const char* dd_path = env_disabled ? "DISABLED_BY_ENV" : "CRT30_EXECUTED";
          std::cout << "[PASS] Test D (SM" << cc_major << cc_minor << " fp_ratio=" << fp_ratio
                    << " fp64_path=" << fp64_path << " ws_fp64=" << ws_after_fp64 << " B"
                    << " alt_stream_ok=1 dd_path=" << dd_path << " rel_fp64=" << std::scientific
                    << std::setprecision(2) << err_fp64.rel_frob;
          if (!env_disabled) {
            std::cout << " dd_rand=" << dd_rand_rel << " fp64_cancel=" << fp64_cancel_err
                      << " dd_cancel=" << dd_cancel_rel;
          } else {
            std::cout << " dd_rand=N/A dd_cancel=N/A";
          }
          std::cout << ")\n";
        }
      }
    }

    // 7) Live L20 SM89 Throughput Benchmarks
    if (run_bench) {
      std::cout
          << "\n=== Benchmark 1: Ozaki-II CRT (s=14..16) vs Ozaki-I (S=6,8) vs cuBLAS FP64 ===\n";
      benchmark_gemm_shape(handle, stream, ws, "sq-2048", 2048, 2048, 2048, 2, 5);
      benchmark_gemm_shape(handle, stream, ws, "sq-4096", 4096, 4096, 4096, 2, 5);
      benchmark_gemm_shape(handle, stream, ws, "LocalT1-W-fwd", 384, 384 * 384, 384, 1, 3);
      benchmark_gemm_shape(handle, stream, ws, "LocalT1-W-vjpK", 384, 384, 384 * 384, 1, 3);
      benchmark_gemm_shape(handle, stream, ws, "LocalT1-Qvjp", 384 * 384, 112, 384, 1, 3);
      benchmark_grouped_dlpno(handle, stream, ws);

      std::cout << "\n=== Benchmark 2: OzII-RescaleBE 2-Mode (AXB^T) Batched vs cuBLAS FP64 ===\n";
      benchmark_rescalebe_mode2(handle, stream, ws, 32, 256, 2, 10);
      benchmark_rescalebe_mode2(handle, stream, ws, 48, 256, 2, 10);
      benchmark_rescalebe_mode2(handle, stream, ws, 64, 256, 2, 10);
      benchmark_rescalebe_mode2(handle, stream, ws, 96, 128, 2, 10);
      benchmark_rescalebe_mode2(handle, stream, ws, 128, 64, 2, 10);

      std::cout << "\n=== Benchmark 3: OzII-RescaleBE 3-Mode Tucker Batched vs cuBLAS FP64 ===\n";
      benchmark_rescalebe_mode3(handle, stream, ws, 32, 32, 2, 10);
      benchmark_rescalebe_mode3(handle, stream, ws, 48, 16, 2, 10);
      benchmark_rescalebe_mode3(handle, stream, ws, 64, 16, 2, 10);
      benchmark_rescalebe_mode3(handle, stream, ws, 96, 4, 2, 10);
      benchmark_rescalebe_mode3(handle, stream, ws, 128, 2, 2, 10);
    }

    ws.release();
    cublasDestroy(handle);
    cudaStreamDestroy(stream);
    std::cout << "\nALL test_cuda_ozaki_ii CHECKS PASSED!\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
  }
}
