#include "posthf/f12_ccsd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_f12_cabs_singles_cpu.hpp"
#include "f12/generated_f12_ccsd_v_tile_cpu.hpp"
#include "f12/generated_f12_mp2_molecular_pair_cpu.hpp"
#include "f12/generated_f12_ucc_df_ladder_cpu.hpp"
#include "integrals/density_fitting_metric.hpp"
#include "integrals/f12_geminal.hpp"
#include "integrals/s_integrals.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_runtime.hpp"
#include "response/linear_problem.hpp"
#include "response/native_gmres.hpp"
#include "response/solve.hpp"

namespace generativeqc::f12 {

namespace detail {
// Implemented in src/posthf/f12_ccsd_uhf.cpp (#3530).
[[nodiscard]] MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_uhf_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options);
}  // namespace detail

namespace {

struct CompensatedDouble {
  double hi{0.0};
  double lo{0.0};
};

inline void dd_add(CompensatedDouble& acc, double b) noexcept {
  const double s = acc.hi + b;
  const double v = s - acc.hi;
  const double e = (acc.hi - (s - v)) + (b - v);
  const double t = acc.lo + e;
  const double hi = s + t;
  acc.lo = (s - hi) + t;
  acc.hi = hi;
}

inline void dd_fma(CompensatedDouble& acc, double a, double b) noexcept {
  const double p = a * b;
  const double err = std::fma(a, b, -p);
  dd_add(acc, p);
  dd_add(acc, err);
}

thread_local const tensor::CpuLinalgPlan* g_ccsd_linalg_plan = nullptr;
thread_local bool g_ccsd_use_compensated_pair_gemm = false;

class ScopedCcsdLinalgPlan {
 public:
  explicit ScopedCcsdLinalgPlan(const tensor::CpuLinalgPlan& plan,
                                bool use_compensated_pair_gemm = false) noexcept
      : previous_(g_ccsd_linalg_plan), previous_compensated_(g_ccsd_use_compensated_pair_gemm) {
    g_ccsd_linalg_plan = &plan;
    g_ccsd_use_compensated_pair_gemm = use_compensated_pair_gemm;
  }
  ~ScopedCcsdLinalgPlan() noexcept {
    g_ccsd_linalg_plan = previous_;
    g_ccsd_use_compensated_pair_gemm = previous_compensated_;
  }
  ScopedCcsdLinalgPlan(const ScopedCcsdLinalgPlan&) = delete;
  ScopedCcsdLinalgPlan& operator=(const ScopedCcsdLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
  bool previous_compensated_;
};

void dispatch_ccsd_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                        double alpha, const double* a, std::size_t lda, const double* b,
                        std::size_t ldb, double beta, double* c, std::size_t ldc) {
  const std::size_t expected_lda = trans_a ? m : k;
  const std::size_t expected_ldb = trans_b ? k : n;
  if (lda == expected_lda && ldb == expected_ldb && ldc == n) {
    const tensor::CpuLinalgPlan default_plan{};
    const tensor::CpuLinalgPlan& plan =
        g_ccsd_linalg_plan != nullptr ? *g_ccsd_linalg_plan : default_plan;
    tensor::cpu_gemm(trans_a ? 'T' : 'N', trans_b ? 'T' : 'N', m, n, k, a, b, c, alpha, beta, plan);
    return;
  }
  for (std::size_t i = 0; i < m; ++i) {
    for (std::size_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (std::size_t p = 0; p < k; ++p) {
        const double av = trans_a ? a[p * lda + i] : a[i * lda + p];
        const double bv = trans_b ? b[j * ldb + p] : b[p * ldb + j];
        acc += av * bv;
      }
      c[i * ldc + j] = (beta == 0.0 ? 0.0 : beta * c[i * ldc + j]) + alpha * acc;
    }
  }
}

// Compensated GEMM for robust-DF F12 pair / extended-Fock contractions under
// ill-conditioned inverse-Cholesky RI metrics (cond(J) ~ 1e10), leaving O(N^6)
// CCSD contractions on the standard fast BLAS path.
void dispatch_ccsd_pair_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                             std::size_t k, double alpha, const double* a, std::size_t lda,
                             const double* b, std::size_t ldb, double beta, double* c,
                             std::size_t ldc) {
  if (!g_ccsd_use_compensated_pair_gemm) {
    dispatch_ccsd_gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
    return;
  }
  std::vector<double> a_buf;
  const double* a_rows = a;
  std::size_t a_stride = lda;
  if (trans_a) {
    a_buf.resize(m * k);
    for (std::size_t i = 0; i < m; ++i) {
      for (std::size_t p = 0; p < k; ++p) {
        a_buf[i * k + p] = a[p * lda + i];
      }
    }
    a_rows = a_buf.data();
    a_stride = k;
  }
  std::vector<double> b_buf;
  const double* b_rows = b;
  std::size_t b_stride = ldb;
  if (!trans_b) {
    b_buf.resize(n * k);
    for (std::size_t j = 0; j < n; ++j) {
      for (std::size_t p = 0; p < k; ++p) {
        b_buf[j * k + p] = b[p * ldb + j];
      }
    }
    b_rows = b_buf.data();
    b_stride = k;
  }
  for (std::size_t i = 0; i < m; ++i) {
    const double* ar = a_rows + i * a_stride;
    for (std::size_t j = 0; j < n; ++j) {
      const double* br = b_rows + j * b_stride;
      CompensatedDouble acc{};
      for (std::size_t p = 0; p < k; ++p) {
        dd_fma(acc, ar[p], br[p]);
      }
      const double sum = acc.hi + acc.lo;
      c[i * ldc + j] = (beta == 0.0 ? 0.0 : beta * c[i * ldc + j]) + alpha * sum;
    }
  }
}

bool solve_linear_system(std::vector<double> a, std::vector<double>& b, std::size_t n) {
  for (std::size_t col = 0; col < n; ++col) {
    std::size_t pivot = col;
    double best = std::abs(a[col * n + col]);
    for (std::size_t row = col + 1; row < n; ++row) {
      const double cand = std::abs(a[row * n + col]);
      if (cand > best) {
        best = cand;
        pivot = row;
      }
    }
    if (!std::isfinite(best) || best < 1.0e-14) {
      return false;
    }
    if (pivot != col) {
      for (std::size_t j = col; j < n; ++j) {
        std::swap(a[col * n + j], a[pivot * n + j]);
      }
      std::swap(b[col], b[pivot]);
    }
    const double diag = a[col * n + col];
    for (std::size_t row = col + 1; row < n; ++row) {
      const double factor = a[row * n + col] / diag;
      a[row * n + col] = 0.0;
      for (std::size_t j = col + 1; j < n; ++j) {
        a[row * n + j] -= factor * a[col * n + j];
      }
      b[row] -= factor * b[col];
    }
  }
  for (std::size_t row = n; row-- > 0;) {
    double sum = b[row];
    for (std::size_t j = row + 1; j < n; ++j) {
      sum -= a[row * n + j] * b[j];
    }
    b[row] = sum / a[row * n + row];
    if (!std::isfinite(b[row])) {
      return false;
    }
  }
  return true;
}

// Evaluate Dunlap robust DF two-electron integral matrix M[p, q] = <p q | op | i j>
// for a given occupied pair (i, j) from (fit_i, fit_j, raw_op_i, raw_op_j, metric_op).
std::vector<double> build_robust_df_pair_matrix(
    std::size_t n_aux, std::size_t n_ri, std::size_t n_rows, std::size_t row_off,
    std::size_t n_cols, std::size_t col_off, const std::vector<double>& fit_i,
    const std::vector<double>& fit_j, const std::vector<double>& raw_op_i,
    const std::vector<double>& raw_op_j, const std::vector<double>& metric_op,
    const tensor::CpuLinalgPlan& plan) {
  std::vector<double> fit_i_sub(n_aux * n_rows, 0.0);
  std::vector<double> raw_i_sub(n_aux * n_rows, 0.0);
  std::vector<double> fit_j_sub(n_aux * n_cols, 0.0);
  std::vector<double> raw_j_sub(n_aux * n_cols, 0.0);
  for (std::size_t a = 0; a < n_aux; ++a) {
    std::copy_n(fit_i.data() + a * n_ri + row_off, n_rows, fit_i_sub.data() + a * n_rows);
    std::copy_n(raw_op_i.data() + a * n_ri + row_off, n_rows, raw_i_sub.data() + a * n_rows);
    std::copy_n(fit_j.data() + a * n_ri + col_off, n_cols, fit_j_sub.data() + a * n_cols);
    std::copy_n(raw_op_j.data() + a * n_ri + col_off, n_cols, raw_j_sub.data() + a * n_cols);
  }
  std::vector<double> mf_j(n_aux * n_cols, 0.0);
  tensor::cpu_gemm('N', 'N', n_aux, n_cols, n_aux, metric_op.data(), fit_j_sub.data(), mf_j.data(),
                   1.0, 0.0, plan);
  // M = fit_i^T * (raw_j - metric * fit_j) + raw_i^T * fit_j.
  for (std::size_t k = 0; k < n_aux * n_cols; ++k) {
    mf_j[k] = raw_j_sub[k] - mf_j[k];
  }
  std::vector<double> out(n_rows * n_cols, 0.0);
  tensor::cpu_gemm('T', 'N', n_rows, n_cols, n_aux, fit_i_sub.data(), mf_j.data(), out.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', n_rows, n_cols, n_aux, raw_i_sub.data(), fit_j_sub.data(), out.data(),
                   1.0, 1.0, plan);
  return out;
}

// Exact reverse-mode VJP of build_robust_df_pair_matrix: accumulates cotangents into
// bar_fit_corr [n_aux, n_occ, n_ri], bar_raw_op [n_aux, n_occ, n_ri], and bar_metric [n_aux,
// n_aux].
void pullback_robust_df_pair_matrix(
    std::size_t n_aux, std::size_t n_occ, std::size_t n_ri, std::size_t i_occ, std::size_t j_occ,
    std::size_t n_rows, std::size_t row_off, std::size_t n_cols, std::size_t col_off,
    const std::vector<double>& bar_m, const std::vector<double>& fit_i,
    const std::vector<double>& fit_j, const std::vector<double>& raw_op_i,
    const std::vector<double>& raw_op_j, const std::vector<double>& metric_op,
    std::vector<double>& bar_fit_corr, std::vector<double>& bar_raw_op,
    std::vector<double>& bar_metric_op, const tensor::CpuLinalgPlan& plan) {
  std::vector<double> fit_i_sub(n_aux * n_rows, 0.0);
  std::vector<double> raw_i_sub(n_aux * n_rows, 0.0);
  std::vector<double> fit_j_sub(n_aux * n_cols, 0.0);
  std::vector<double> raw_j_sub(n_aux * n_cols, 0.0);
  for (std::size_t a = 0; a < n_aux; ++a) {
    std::copy_n(fit_i.data() + a * n_ri + row_off, n_rows, fit_i_sub.data() + a * n_rows);
    std::copy_n(raw_op_i.data() + a * n_ri + row_off, n_rows, raw_i_sub.data() + a * n_rows);
    std::copy_n(fit_j.data() + a * n_ri + col_off, n_cols, fit_j_sub.data() + a * n_cols);
    std::copy_n(raw_op_j.data() + a * n_ri + col_off, n_cols, raw_j_sub.data() + a * n_cols);
  }
  std::vector<double> mf_j(n_aux * n_cols, 0.0);
  tensor::cpu_gemm('N', 'N', n_aux, n_cols, n_aux, metric_op.data(), fit_j_sub.data(), mf_j.data(),
                   1.0, 0.0, plan);
  for (std::size_t k = 0; k < n_aux * n_cols; ++k) {
    mf_j[k] = raw_j_sub[k] - mf_j[k];
  }
  // U = fit_i_sub * bar_m [n_aux, n_cols]
  std::vector<double> u_mat(n_aux * n_cols, 0.0);
  tensor::cpu_gemm('N', 'N', n_aux, n_cols, n_rows, fit_i_sub.data(), bar_m.data(), u_mat.data(),
                   1.0, 0.0, plan);
  // bar_fit_i_sub = (raw_j - metric * fit_j) * bar_m^T
  std::vector<double> bar_fi(n_aux * n_rows, 0.0);
  tensor::cpu_gemm('N', 'T', n_aux, n_rows, n_cols, mf_j.data(), bar_m.data(), bar_fi.data(), 1.0,
                   0.0, plan);
  // bar_raw_i_sub = fit_j_sub * bar_m^T
  std::vector<double> bar_ri(n_aux * n_rows, 0.0);
  tensor::cpu_gemm('N', 'T', n_aux, n_rows, n_cols, fit_j_sub.data(), bar_m.data(), bar_ri.data(),
                   1.0, 0.0, plan);
  // bar_fit_j_sub = raw_i_sub * bar_m - metric_op^T * U
  std::vector<double> bar_fj(n_aux * n_cols, 0.0);
  tensor::cpu_gemm('N', 'N', n_aux, n_cols, n_rows, raw_i_sub.data(), bar_m.data(), bar_fj.data(),
                   1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', n_aux, n_cols, n_aux, metric_op.data(), u_mat.data(), bar_fj.data(),
                   -1.0, 1.0, plan);
  // bar_metric_op -= U * fit_j_sub^T
  tensor::cpu_gemm('N', 'T', n_aux, n_aux, n_cols, u_mat.data(), fit_j_sub.data(),
                   bar_metric_op.data(), -1.0, 1.0, plan);
  // Scatter into [n_aux, n_occ, n_ri].
  for (std::size_t a = 0; a < n_aux; ++a) {
    double* dst_fi = bar_fit_corr.data() + (a * n_occ + i_occ) * n_ri + row_off;
    double* dst_ri = bar_raw_op.data() + (a * n_occ + i_occ) * n_ri + row_off;
    for (std::size_t r = 0; r < n_rows; ++r) {
      dst_fi[r] += bar_fi[a * n_rows + r];
      dst_ri[r] += bar_ri[a * n_rows + r];
    }
    double* dst_fj = bar_fit_corr.data() + (a * n_occ + j_occ) * n_ri + col_off;
    double* dst_rj = bar_raw_op.data() + (a * n_occ + j_occ) * n_ri + col_off;
    for (std::size_t c = 0; c < n_cols; ++c) {
      dst_fj[c] += bar_fj[a * n_cols + c];
      dst_rj[c] += u_mat[a * n_cols + c];
    }
  }
}

// Precomputed T1-dressed intermediates at converged (t1, t2) shared between the linear
// Lambda-solver and the one-shot parameter pullback (zero dense O(V^4) ERI tensor allocation).
struct DressedRccsdCache {
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_mo{0};
  std::size_t n_aux{0};
  std::vector<double> l_bra;
  std::vector<double> l_ket;
  std::vector<double> b_t;
  std::vector<double> f_t;
  std::vector<double> bt_oo;
  std::vector<double> bt_ov;
  std::vector<double> bt_vo;
  std::vector<double> bt_vv;
  std::vector<double> g_ovov;
  std::vector<double> g_vovo;
  std::vector<double> g_voov;
  std::vector<double> g_vvoo;
  std::vector<double> g_oooo;
  std::vector<double> g_ooov;
  std::vector<double> g_vvov;
  std::vector<double> u2;
  std::vector<double> f_vv;
  std::vector<double> f_oo;
  std::vector<double> w_oooo;
  std::vector<double> w1;
  std::vector<double> w2;
};

DressedRccsdCache build_dressed_rccsd_cache(std::size_t n_occ, std::size_t n_vir, std::size_t n_aux,
                                            const std::vector<double>& h_eff_mo,
                                            const std::vector<double>& b_mo,
                                            const std::vector<double>& t1,
                                            const std::vector<double>& t2,
                                            const tensor::CpuLinalgPlan& plan) {
  const std::size_t n_mo = n_occ + n_vir;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;

  DressedRccsdCache c;
  c.n_occ = n_occ;
  c.n_vir = n_vir;
  c.n_mo = n_mo;
  c.n_aux = n_aux;
  c.l_bra.assign(n_mo * n_mo, 0.0);
  c.l_ket.assign(n_mo * n_mo, 0.0);
  for (std::size_t p = 0; p < n_mo; ++p) {
    c.l_bra[p * n_mo + p] = 1.0;
    c.l_ket[p * n_mo + p] = 1.0;
  }
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      c.l_bra[i * n_mo + (n_occ + a)] = -t1[i * n_vir + a];
      c.l_ket[(n_occ + a) * n_mo + i] = t1[i * n_vir + a];
    }
  }

  std::vector<double> tmp_mo(n_mo * n_mo, 0.0);
  c.f_t.assign(n_mo * n_mo, 0.0);
  c.b_t.assign(n_aux * n_mo * n_mo, 0.0);
  tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, h_eff_mo.data(), c.l_ket.data(), tmp_mo.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), tmp_mo.data(), c.f_t.data(), 1.0,
                   0.0, plan);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* bp = b_mo.data() + p * n_mo * n_mo;
    double* btp = c.b_t.data() + p * n_mo * n_mo;
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bp, c.l_ket.data(), tmp_mo.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), tmp_mo.data(), btp, 1.0, 0.0,
                     plan);
    double tr_oo = 0.0;
    for (std::size_t k = 0; k < n_occ; ++k) tr_oo += btp[k * n_mo + k];
    for (std::size_t pq = 0; pq < n_mo * n_mo; ++pq) c.f_t[pq] += 2.0 * tr_oo * btp[pq];
    for (std::size_t r = 0; r < n_mo; ++r) {
      for (std::size_t s = 0; s < n_mo; ++s) {
        double acc = 0.0;
        for (std::size_t k = 0; k < n_occ; ++k) acc += btp[r * n_mo + k] * btp[k * n_mo + s];
        c.f_t[r * n_mo + s] -= acc;
      }
    }
  }

  c.bt_oo.assign(n_aux * oo, 0.0);
  c.bt_ov.assign(n_aux * ov, 0.0);
  c.bt_vo.assign(n_aux * ov, 0.0);
  c.bt_vv.assign(n_aux * vv, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* btp = c.b_t.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j)
        c.bt_oo[(p * n_occ + i) * n_occ + j] = btp[i * n_mo + j];
      for (std::size_t a = 0; a < n_vir; ++a) {
        c.bt_ov[(p * n_occ + i) * n_vir + a] = btp[i * n_mo + (n_occ + a)];
        c.bt_vo[(p * n_vir + a) * n_occ + i] = btp[(n_occ + a) * n_mo + i];
      }
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        c.bt_vv[(p * n_vir + a) * n_vir + b] = btp[(n_occ + a) * n_mo + (n_occ + b)];
      }
    }
  }

  c.g_ovov.assign(ov * ov, 0.0);
  c.g_vovo.assign(ov * ov, 0.0);
  c.g_voov.assign(ov * ov, 0.0);
  c.g_vvoo.assign(vv * oo, 0.0);
  c.g_oooo.assign(oo * oo, 0.0);
  c.g_ooov.assign(oo * ov, 0.0);
  c.g_vvov.assign(vv * ov, 0.0);
  tensor::cpu_gemm('T', 'N', ov, ov, n_aux, c.bt_ov.data(), c.bt_ov.data(), c.g_ovov.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', ov, ov, n_aux, c.bt_vo.data(), c.bt_vo.data(), c.g_vovo.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', ov, ov, n_aux, c.bt_vo.data(), c.bt_ov.data(), c.g_voov.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', vv, oo, n_aux, c.bt_vv.data(), c.bt_oo.data(), c.g_vvoo.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', oo, oo, n_aux, c.bt_oo.data(), c.bt_oo.data(), c.g_oooo.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', oo, ov, n_aux, c.bt_oo.data(), c.bt_ov.data(), c.g_ooov.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', vv, ov, n_aux, c.bt_vv.data(), c.bt_ov.data(), c.g_vvov.data(), 1.0,
                   0.0, plan);

  c.u2.assign(oo * vv, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          c.u2[(i * n_occ + j) * vv + a * n_vir + b] =
              2.0 * t2[(i * n_occ + j) * vv + a * n_vir + b] -
              t2[(i * n_occ + j) * vv + b * n_vir + a];
        }
      }
    }
  }

  c.f_vv.assign(vv, 0.0);
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t cc = 0; cc < n_vir; ++cc) {
      double val = c.f_t[(n_occ + a) * n_mo + (n_occ + cc)];
      for (std::size_t k = 0; k < n_occ; ++k) {
        for (std::size_t l = 0; l < n_occ; ++l) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            val -= c.g_ovov[(k * n_vir + cc) * ov + (l * n_vir + d)] *
                   c.u2[(k * n_occ + l) * vv + a * n_vir + d];
          }
        }
      }
      c.f_vv[a * n_vir + cc] = val;
    }
  }
  c.f_oo.assign(oo, 0.0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      double val = c.f_t[k * n_mo + i];
      for (std::size_t l = 0; l < n_occ; ++l) {
        for (std::size_t cc = 0; cc < n_vir; ++cc) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            val += c.g_ovov[(k * n_vir + cc) * ov + (l * n_vir + d)] *
                   c.u2[(i * n_occ + l) * vv + cc * n_vir + d];
          }
        }
      }
      c.f_oo[k * n_occ + i] = val;
    }
  }
  c.w_oooo.assign(oo * oo, 0.0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t l = 0; l < n_occ; ++l) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          double val = c.g_oooo[(k * n_occ + i) * oo + (l * n_occ + j)];
          for (std::size_t cc = 0; cc < n_vir; ++cc) {
            for (std::size_t d = 0; d < n_vir; ++d) {
              val += c.g_ovov[(k * n_vir + cc) * ov + (l * n_vir + d)] *
                     t2[(i * n_occ + j) * vv + cc * n_vir + d];
            }
          }
          c.w_oooo[(k * n_occ + l) * oo + (i * n_occ + j)] = val;
        }
      }
    }
  }
  c.w1.assign(ov * ov, 0.0);
  c.w2.assign(ov * ov, 0.0);
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      for (std::size_t cc = 0; cc < n_vir; ++cc) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          double v1 = c.g_voov[(b * n_occ + j) * ov + (k * n_vir + cc)];
          double v2 = c.g_vvoo[(b * n_vir + cc) * oo + (k * n_occ + j)];
          for (std::size_t l = 0; l < n_occ; ++l) {
            for (std::size_t d = 0; d < n_vir; ++d) {
              const double g_kcld = c.g_ovov[(k * n_vir + cc) * ov + (l * n_vir + d)];
              const double g_kdlc = c.g_ovov[(k * n_vir + d) * ov + (l * n_vir + cc)];
              v1 += 0.5 * (2.0 * g_kcld - g_kdlc) * t2[(j * n_occ + l) * vv + b * n_vir + d] -
                    0.5 * g_kcld * t2[(l * n_occ + j) * vv + b * n_vir + d];
              v2 -= 0.5 * g_kdlc * t2[(l * n_occ + j) * vv + b * n_vir + d];
            }
          }
          const std::size_t idx = ((k * n_vir + b) * n_vir + cc) * n_occ + j;
          c.w1[idx] = v1;
          c.w2[idx] = v2;
        }
      }
    }
  }
  return c;
}

// Exact reverse-mode VJP of the closed-shell T1-dressed CCSD residual (R1, R2) with respect to
// amplitudes (t1, t2) AND optionally Hamiltonian inputs (h_eff_mo, b_mo). Uses build-time AOT
// ucc_df_ladder_tau_vjp and ucc_df_ladder_factor_vjp so zero O(V^4) ERI tensor is ever allocated.
void rccsd_residual_vjp(const DressedRccsdCache& c, const std::vector<double>& h_eff_mo,
                        const std::vector<double>& b_mo, const std::vector<double>& t2,
                        std::span<const double> bar_r1, std::span<const double> bar_r2,
                        std::size_t max_aux_slice, std::span<double> bar_t1_out,
                        std::span<double> bar_t2_out, std::vector<double>* bar_h_eff_out,
                        std::vector<double>* bar_b_mo_out, const tensor::CpuLinalgPlan& plan,
                        std::size_t& work_acc) {
  const std::size_t n_occ = c.n_occ;
  const std::size_t n_vir = c.n_vir;
  const std::size_t n_mo = c.n_mo;
  const std::size_t n_aux = c.n_aux;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;

  std::fill(bar_t1_out.begin(), bar_t1_out.end(), 0.0);
  std::fill(bar_t2_out.begin(), bar_t2_out.end(), 0.0);

  std::vector<double> bar_u2(oo * vv, 0.0);
  std::vector<double> bar_f_t(n_mo * n_mo, 0.0);
  std::vector<double> bar_f_vv(vv, 0.0);
  std::vector<double> bar_f_oo(oo, 0.0);
  std::vector<double> bar_w_oooo(oo * oo, 0.0);
  std::vector<double> bar_w1(ov * ov, 0.0);
  std::vector<double> bar_w2(ov * ov, 0.0);
  std::vector<double> bar_g_ovov(ov * ov, 0.0);
  std::vector<double> bar_g_vovo(ov * ov, 0.0);
  std::vector<double> bar_g_voov(ov * ov, 0.0);
  std::vector<double> bar_g_vvoo(vv * oo, 0.0);
  std::vector<double> bar_g_oooo(oo * oo, 0.0);
  std::vector<double> bar_g_ooov(oo * ov, 0.0);
  std::vector<double> bar_g_vvov(vv * ov, 0.0);
  std::vector<double> bar_bt_vv(n_aux * vv, 0.0);

  // Step 14 VJP: r2 -> r2_half, g_vovo, w_oooo, t2.
  std::vector<double> bar_r2_half(oo * vv, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
          const std::size_t jiba = (j * n_occ + i) * vv + b * n_vir + a;
          const double br = bar_r2[ijab];
          bar_r2_half[ijab] += br;
          bar_r2_half[jiba] += br;
          bar_g_vovo[(a * n_occ + i) * ov + (b * n_occ + j)] += br;
        }
      }
    }
  }
  // oooo contraction via BLAS: bar_w_oooo[(kl), (ij)] += t2[(kl), (ab)] * bar_r2[(ij), (ab)]^T
  // and bar_t2[(kl), (ab)] += w_oooo[(kl), (ij)] * bar_r2[(ij), (ab)].
  tensor::cpu_gemm('N', 'T', oo, oo, vv, t2.data(), bar_r2.data(), bar_w_oooo.data(), 1.0, 0.0,
                   plan);
  tensor::cpu_gemm('N', 'N', oo, vv, oo, c.w_oooo.data(), bar_r2.data(), bar_t2_out.data(), 1.0,
                   1.0, plan);

  // Step 13 VJP: r2_half -> f_vv, f_oo, w1, w2, t2, u2.
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double bh = bar_r2_half[(i * n_occ + j) * vv + a * n_vir + b];
          if (bh == 0.0) continue;
          for (std::size_t cc = 0; cc < n_vir; ++cc) {
            bar_f_vv[a * n_vir + cc] += bh * t2[(i * n_occ + j) * vv + cc * n_vir + b];
            bar_t2_out[(i * n_occ + j) * vv + cc * n_vir + b] += bh * c.f_vv[a * n_vir + cc];
          }
          for (std::size_t k = 0; k < n_occ; ++k) {
            bar_f_oo[k * n_occ + i] -= bh * t2[(k * n_occ + j) * vv + a * n_vir + b];
            bar_t2_out[(k * n_occ + j) * vv + a * n_vir + b] -= bh * c.f_oo[k * n_occ + i];
          }
          for (std::size_t k = 0; k < n_occ; ++k) {
            for (std::size_t cc = 0; cc < n_vir; ++cc) {
              const std::size_t w_kbcj = ((k * n_vir + b) * n_vir + cc) * n_occ + j;
              const std::size_t w_kbci = ((k * n_vir + b) * n_vir + cc) * n_occ + i;
              const std::size_t ikac = (i * n_occ + k) * vv + a * n_vir + cc;
              const std::size_t kjac = (k * n_occ + j) * vv + a * n_vir + cc;
              bar_w1[w_kbcj] += bh * c.u2[ikac];
              bar_u2[ikac] += bh * c.w1[w_kbcj];
              bar_w2[w_kbcj] -= bh * t2[ikac];
              bar_t2_out[ikac] -= bh * c.w2[w_kbcj];
              bar_w2[w_kbci] -= bh * t2[kjac];
              bar_t2_out[kjac] -= bh * c.w2[w_kbci];
            }
          }
        }
      }
    }
  }

  // Step 12 VJP: streamed 4-virtual ladder via build-time AOT tau_vjp + factor_vjp (ZERO O(V^4)!).
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_aot;
  const std::size_t tau_arena_sz =
      ladder_aot::ucc_df_ladder_tau_vjp_arena_elements(n_occ, n_occ, n_vir, n_vir, max_aux_slice);
  const std::size_t fac_arena_sz = ladder_aot::ucc_df_ladder_factor_vjp_arena_elements(
      n_occ, n_occ, n_vir, n_vir, max_aux_slice);
  std::vector<double> ladder_arena(std::max(tau_arena_sz, fac_arena_sz), 0.0);
  const std::vector<double> zero_ss(oo * vv, 0.0);
  for (std::size_t a0 = 0; a0 < n_aux; a0 += max_aux_slice) {
    const std::size_t slice = std::min(max_aux_slice, n_aux - a0);
    const double* bt_slice = c.bt_vv.data() + a0 * vv;

    ladder_aot::ucc_df_ladder_tau_vjp_Inputs tin{};
    tin.bar_r2aa = zero_ss.data();
    tin.bar_r2ab = bar_r2.data();
    tin.bar_r2bb = zero_ss.data();
    tin.fit_left_alpha = bt_slice;
    tin.fit_left_beta = bt_slice;
    tin.raw_right_alpha = bt_slice;
    tin.raw_right_beta = bt_slice;
    const auto tout = ladder_aot::run_ucc_df_ladder_tau_vjp_cpu(
        n_occ, n_occ, n_vir, n_vir, slice, tin, ladder_arena.data(), ladder_arena.size(),
        &dispatch_ccsd_gemm);
    work_acc +=
        ladder_aot::ucc_df_ladder_tau_vjp_contraction_work(n_occ, n_occ, n_vir, n_vir, slice);
    for (std::size_t k = 0; k < oo * vv; ++k) bar_t2_out[k] += tout.bar_tau_ab[k];

    ladder_aot::ucc_df_ladder_factor_vjp_Inputs fin{};
    fin.bar_r2aa = zero_ss.data();
    fin.bar_r2ab = bar_r2.data();
    fin.bar_r2bb = zero_ss.data();
    fin.fit_left_alpha = bt_slice;
    fin.fit_left_beta = bt_slice;
    fin.raw_right_alpha = bt_slice;
    fin.raw_right_beta = bt_slice;
    fin.tau_aa = zero_ss.data();
    fin.tau_ab = t2.data();
    fin.tau_bb = zero_ss.data();
    const auto fout = ladder_aot::run_ucc_df_ladder_factor_vjp_cpu(
        n_occ, n_occ, n_vir, n_vir, slice, fin, ladder_arena.data(), ladder_arena.size(),
        &dispatch_ccsd_gemm);
    work_acc +=
        ladder_aot::ucc_df_ladder_factor_vjp_contraction_work(n_occ, n_occ, n_vir, n_vir, slice);
    double* dst = bar_bt_vv.data() + a0 * vv;
    for (std::size_t k = 0; k < slice * vv; ++k) {
      dst[k] += fout.bar_fit_left_alpha[k] + fout.bar_raw_right_beta[k];
    }
  }

  // Steps 7-11 VJP: w1, w2, w_oooo, f_oo, f_vv.
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t b = 0; b < n_vir; ++b) {
      for (std::size_t cc = 0; cc < n_vir; ++cc) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          const std::size_t idx = ((k * n_vir + b) * n_vir + cc) * n_occ + j;
          const double bw1 = bar_w1[idx];
          const double bw2 = bar_w2[idx];
          bar_g_voov[(b * n_occ + j) * ov + (k * n_vir + cc)] += bw1;
          bar_g_vvoo[(b * n_vir + cc) * oo + (k * n_occ + j)] += bw2;
          if (bw1 == 0.0 && bw2 == 0.0) continue;
          for (std::size_t l = 0; l < n_occ; ++l) {
            for (std::size_t d = 0; d < n_vir; ++d) {
              const std::size_t kcld = (k * n_vir + cc) * ov + (l * n_vir + d);
              const std::size_t kdlc = (k * n_vir + d) * ov + (l * n_vir + cc);
              const std::size_t jlbd = (j * n_occ + l) * vv + b * n_vir + d;
              const std::size_t ljbd = (l * n_occ + j) * vv + b * n_vir + d;
              const double g_kcld = c.g_ovov[kcld];
              const double g_kdlc = c.g_ovov[kdlc];
              bar_g_ovov[kcld] += bw1 * (t2[jlbd] - 0.5 * t2[ljbd]);
              bar_g_ovov[kdlc] += bw1 * (-0.5 * t2[jlbd]) + bw2 * (-0.5 * t2[ljbd]);
              bar_t2_out[jlbd] += bw1 * 0.5 * (2.0 * g_kcld - g_kdlc);
              bar_t2_out[ljbd] += bw1 * (-0.5 * g_kcld) + bw2 * (-0.5 * g_kdlc);
            }
          }
        }
      }
    }
  }
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t l = 0; l < n_occ; ++l) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          const double bw = bar_w_oooo[(k * n_occ + l) * oo + (i * n_occ + j)];
          bar_g_oooo[(k * n_occ + i) * oo + (l * n_occ + j)] += bw;
          if (bw == 0.0) continue;
          for (std::size_t cc = 0; cc < n_vir; ++cc) {
            for (std::size_t d = 0; d < n_vir; ++d) {
              const std::size_t kcld = (k * n_vir + cc) * ov + (l * n_vir + d);
              const std::size_t ijcd = (i * n_occ + j) * vv + cc * n_vir + d;
              bar_g_ovov[kcld] += bw * t2[ijcd];
              bar_t2_out[ijcd] += bw * c.g_ovov[kcld];
            }
          }
        }
      }
    }
  }
  for (std::size_t k = 0; k < n_occ; ++k) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      const double bf = bar_f_oo[k * n_occ + i];
      bar_f_t[k * n_mo + i] += bf;
      if (bf == 0.0) continue;
      for (std::size_t l = 0; l < n_occ; ++l) {
        for (std::size_t cc = 0; cc < n_vir; ++cc) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            const std::size_t kcld = (k * n_vir + cc) * ov + (l * n_vir + d);
            const std::size_t ilcd = (i * n_occ + l) * vv + cc * n_vir + d;
            bar_g_ovov[kcld] += bf * c.u2[ilcd];
            bar_u2[ilcd] += bf * c.g_ovov[kcld];
          }
        }
      }
    }
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    for (std::size_t cc = 0; cc < n_vir; ++cc) {
      const double bf = bar_f_vv[a * n_vir + cc];
      bar_f_t[(n_occ + a) * n_mo + (n_occ + cc)] += bf;
      if (bf == 0.0) continue;
      for (std::size_t k = 0; k < n_occ; ++k) {
        for (std::size_t l = 0; l < n_occ; ++l) {
          for (std::size_t d = 0; d < n_vir; ++d) {
            const std::size_t kcld = (k * n_vir + cc) * ov + (l * n_vir + d);
            const std::size_t klad = (k * n_occ + l) * vv + a * n_vir + d;
            bar_g_ovov[kcld] -= bf * c.u2[klad];
            bar_u2[klad] -= bf * c.g_ovov[kcld];
          }
        }
      }
    }
  }

  // Step 6 VJP: r1 -> f_t, g_vvov, g_ooov, u2.
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      const double br = bar_r1[i * n_vir + a];
      bar_f_t[(n_occ + a) * n_mo + i] += br;
      if (br == 0.0) continue;
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
          bar_f_t[j * n_mo + (n_occ + b)] += br * c.u2[ijab];
          bar_u2[ijab] += br * c.f_t[j * n_mo + (n_occ + b)];
          for (std::size_t cc = 0; cc < n_vir; ++cc) {
            const std::size_t abjc = (a * n_vir + b) * ov + (j * n_vir + cc);
            const std::size_t ijbc = (i * n_occ + j) * vv + b * n_vir + cc;
            bar_g_vvov[abjc] += br * c.u2[ijbc];
            bar_u2[ijbc] += br * c.g_vvov[abjc];
          }
          for (std::size_t k = 0; k < n_occ; ++k) {
            const std::size_t kijb = (k * n_occ + i) * ov + (j * n_vir + b);
            const std::size_t kjab = (k * n_occ + j) * vv + a * n_vir + b;
            bar_g_ooov[kijb] -= br * c.u2[kjab];
            bar_u2[kjab] -= br * c.g_ooov[kijb];
          }
        }
      }
    }
  }

  // Step 5 VJP: u2[i,j,a,b] = 2 t2[i,j,a,b] - t2[i,j,b,a].
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
          const std::size_t ijba = (i * n_occ + j) * vv + b * n_vir + a;
          bar_t2_out[ijab] += 2.0 * bar_u2[ijab] - bar_u2[ijba];
        }
      }
    }
  }

  // Step 4 VJP: dressed 2e blocks -> bar_bt_{oo,ov,vo,vv}.
  std::vector<double> bar_bt_oo(n_aux * oo, 0.0);
  std::vector<double> bar_bt_ov(n_aux * ov, 0.0);
  std::vector<double> bar_bt_vo(n_aux * ov, 0.0);

  auto sym_add = [](std::vector<double>& m, std::size_t d) {
    std::vector<double> s(d * d, 0.0);
    for (std::size_t p = 0; p < d; ++p) {
      for (std::size_t q = 0; q < d; ++q) s[p * d + q] = m[p * d + q] + m[q * d + p];
    }
    return s;
  };
  {
    const auto s_ovov = sym_add(bar_g_ovov, ov);
    const auto s_vovo = sym_add(bar_g_vovo, ov);
    const auto s_oooo = sym_add(bar_g_oooo, oo);
    tensor::cpu_gemm('N', 'N', n_aux, ov, ov, c.bt_ov.data(), s_ovov.data(), bar_bt_ov.data(), 1.0,
                     1.0, plan);
    tensor::cpu_gemm('N', 'N', n_aux, ov, ov, c.bt_vo.data(), s_vovo.data(), bar_bt_vo.data(), 1.0,
                     1.0, plan);
    tensor::cpu_gemm('N', 'N', n_aux, oo, oo, c.bt_oo.data(), s_oooo.data(), bar_bt_oo.data(), 1.0,
                     1.0, plan);
  }
  tensor::cpu_gemm('N', 'T', n_aux, ov, ov, c.bt_ov.data(), bar_g_voov.data(), bar_bt_vo.data(),
                   1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'N', n_aux, ov, ov, c.bt_vo.data(), bar_g_voov.data(), bar_bt_ov.data(),
                   1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'T', n_aux, vv, oo, c.bt_oo.data(), bar_g_vvoo.data(), bar_bt_vv.data(),
                   1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'N', n_aux, oo, vv, c.bt_vv.data(), bar_g_vvoo.data(), bar_bt_oo.data(),
                   1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'T', n_aux, oo, ov, c.bt_ov.data(), bar_g_ooov.data(), bar_bt_oo.data(),
                   1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'N', n_aux, ov, oo, c.bt_oo.data(), bar_g_ooov.data(), bar_bt_ov.data(),
                   1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'T', n_aux, vv, ov, c.bt_ov.data(), bar_g_vvov.data(), bar_bt_vv.data(),
                   1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'N', n_aux, ov, vv, c.bt_vv.data(), bar_g_vvov.data(), bar_bt_ov.data(),
                   1.0, 1.0, plan);

  // Step 3 VJP: scatter into bar_b_t [n_aux, n_mo, n_mo].
  std::vector<double> bar_b_t(n_aux * n_mo * n_mo, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    double* dst = bar_b_t.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j)
        dst[i * n_mo + j] += bar_bt_oo[(p * n_occ + i) * n_occ + j];
      for (std::size_t a = 0; a < n_vir; ++a) {
        dst[i * n_mo + (n_occ + a)] += bar_bt_ov[(p * n_occ + i) * n_vir + a];
        dst[(n_occ + a) * n_mo + i] += bar_bt_vo[(p * n_vir + a) * n_occ + i];
      }
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        dst[(n_occ + a) * n_mo + (n_occ + b)] += bar_bt_vv[(p * n_vir + a) * n_vir + b];
      }
    }
  }

  // Step 2 VJP: f_t and B_t -> bar_l_bra, bar_l_ket, and optionally bar_h_eff, bar_b_mo.
  std::vector<double> bar_l_bra(n_mo * n_mo, 0.0);
  std::vector<double> bar_l_ket(n_mo * n_mo, 0.0);
  std::vector<double> tmp1(n_mo * n_mo, 0.0);

  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* btp = c.b_t.data() + p * n_mo * n_mo;
    double* bbtp = bar_b_t.data() + p * n_mo * n_mo;
    double tr_oo = 0.0;
    for (std::size_t k = 0; k < n_occ; ++k) tr_oo += btp[k * n_mo + k];
    double dot_fb = 0.0;
    for (std::size_t pq = 0; pq < n_mo * n_mo; ++pq) {
      dot_fb += bar_f_t[pq] * btp[pq];
      bbtp[pq] += 2.0 * tr_oo * bar_f_t[pq];
    }
    for (std::size_t k = 0; k < n_occ; ++k) bbtp[k * n_mo + k] += 2.0 * dot_fb;
    for (std::size_t r = 0; r < n_mo; ++r) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        double acc = 0.0;
        for (std::size_t s = 0; s < n_mo; ++s) acc += bar_f_t[r * n_mo + s] * btp[k * n_mo + s];
        bbtp[r * n_mo + k] -= acc;
      }
    }
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t s = 0; s < n_mo; ++s) {
        double acc = 0.0;
        for (std::size_t r = 0; r < n_mo; ++r) acc += btp[r * n_mo + k] * bar_f_t[r * n_mo + s];
        bbtp[k * n_mo + s] -= acc;
      }
    }

    const double* bp = b_mo.data() + p * n_mo * n_mo;
    // B_t[p] = l_bra^T * bp * l_ket
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bp, c.l_ket.data(), tmp1.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp1.data(), bbtp, bar_l_bra.data(), 1.0, 1.0,
                     plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, bp, c.l_bra.data(), tmp1.data(), 1.0, 0.0, plan);
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, tmp1.data(), bbtp, bar_l_ket.data(), 1.0, 1.0,
                     plan);
    if (bar_b_mo_out != nullptr) {
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), bbtp, tmp1.data(), 1.0, 0.0,
                       plan);
      tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp1.data(), c.l_ket.data(),
                       bar_b_mo_out->data() + p * n_mo * n_mo, 1.0, 1.0, plan);
    }
  }

  // f_t_core = l_bra^T * h_eff_mo * l_ket
  tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, h_eff_mo.data(), c.l_ket.data(), tmp1.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp1.data(), bar_f_t.data(), bar_l_bra.data(), 1.0,
                   1.0, plan);
  tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, h_eff_mo.data(), c.l_bra.data(), tmp1.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, tmp1.data(), bar_f_t.data(), bar_l_ket.data(), 1.0,
                   1.0, plan);
  if (bar_h_eff_out != nullptr) {
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, c.l_bra.data(), bar_f_t.data(), tmp1.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', n_mo, n_mo, n_mo, tmp1.data(), c.l_ket.data(), bar_h_eff_out->data(),
                     1.0, 1.0, plan);
  }

  // Step 1 VJP: l_bra[i, no+a] = -t1[i, a], l_ket[no+a, i] = +t1[i, a].
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t a = 0; a < n_vir; ++a) {
      bar_t1_out[i * n_vir + a] =
          -bar_l_bra[i * n_mo + (n_occ + a)] + bar_l_ket[(n_occ + a) * n_mo + i];
    }
  }
}

// Compute Lee-Taylor T1, Janssen-Nielsen D1, max|t1|, max|t2| for closed-shell RHF amplitudes.
void compute_rhf_amplitude_diagnostics(std::size_t n_occ, std::size_t n_vir,
                                       const std::vector<double>& t1, const std::vector<double>& t2,
                                       const tensor::CpuLinalgPlan& plan, double& t1_diag,
                                       double& d1_diag, double& max_t1, double& max_t2) {
  double t1_sq = 0.0;
  max_t1 = 0.0;
  for (double v : t1) {
    t1_sq += v * v;
    max_t1 = std::max(max_t1, std::abs(v));
  }
  max_t2 = 0.0;
  for (double v : t2) max_t2 = std::max(max_t2, std::abs(v));
  t1_diag = n_occ > 0 ? std::sqrt(t1_sq / static_cast<double>(2 * n_occ)) : 0.0;
  d1_diag = 0.0;
  if (n_occ > 0 && n_vir > 0) {
    std::vector<double> gram(n_occ * n_occ, 0.0);
    tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, t1.data(), t1.data(), gram.data(), 1.0, 0.0,
                     plan);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = i + 1; j < n_occ; ++j) {
        const double sym = 0.5 * (gram[i * n_occ + j] + gram[j * n_occ + i]);
        gram[i * n_occ + j] = sym;
        gram[j * n_occ + i] = sym;
      }
    }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(gram), n_occ, plan);
    double max_ev = 0.0;
    for (double v : eig.values) max_ev = std::max(max_ev, v);
    d1_diag = std::sqrt(max_ev);
  }
}

}  // namespace

MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options) {
  if (options.ladder_aux_tile == 0 || options.v_tile_size == 0) {
    throw std::invalid_argument("CCSD-F12b tile sizes must be strictly positive");
  }
  if (options.mp2_f12.unrestricted || obs_system.multiplicity != 1) {
    return detail::compute_molecular_df_ccsd_f12b_uhf_cpu(obs_system, cabs_system, df_aux_system,
                                                          options);
  }
  if (options.mp2_f12.compute_forces &&
      options.triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
    throw std::invalid_argument(
        "Köhn (T)-F12 is energy-only and cannot be paired with analytic forces (#3202)");
  }

  const bool compute_forces = options.mp2_f12.compute_forces;

  // 1. Prepare shared closed-shell DF-RHF, CABS+ RI frame, OBS correlation DF, and F12 DF tensors.
  const auto session = MolecularF12ForceSession::prepare(obs_system, cabs_system, df_aux_system,
                                                         compute_forces, options.mp2_f12);
  const auto& state = session.state();
  const auto& raw_coul_obs = session.raw_coul_obs();
  const auto& b_mo = session.b_mo_corr();
  const auto& fit_coul_obs = session.fit_coul_obs();

  const std::size_t n_occ_full = state.n_occ;
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_mo_full = n_occ_full + n_vir;
  const std::size_t n_ext = n_vir + n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t n_aux_jk = state.n_aux_jk;
  const auto& plan = options.mp2_f12.linalg_plan;

  // Resolve active occupied indices (#3588 Part 1.2 / 2.2a): frozen core orbitals remain in HF,
  // extended Fock, CABS singles, P_OBS, and Q_12, while MP2, CC, and triples correlate active
  // occupied orbitals only.
  const auto occ_space = resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs, state.orbital_energies_obs,
      n_occ_full, options.mp2_f12.n_frozen_core, options.mp2_f12.frozen_occupied_indices,
      options.mp2_f12.frozen_core_policy, options.mp2_f12.use_shell_character_frozen_core,
      options.mp2_f12.frozen_core_min_shell_gap_eh, plan, "compute_molecular_df_ccsd_f12b_cpu",
      false, "rhf");
  const auto& active_occ = occ_space.active_indices;
  validate_frozen_core_orbital_gap(n_occ_full, active_occ, state.orbital_energies_obs, 1,
                                   "compute_molecular_df_ccsd_f12b_cpu");
  const std::size_t n_occ = active_occ.size();
  const std::size_t n_frz = occ_space.frozen_indices.size();
  const std::size_t n_mo = n_occ + n_vir;
  std::vector<std::size_t> act_to_full(n_mo, 0);
  for (std::size_t i = 0; i < n_occ; ++i) act_to_full[i] = active_occ[i];
  for (std::size_t a = 0; a < n_vir; ++a) act_to_full[n_occ + a] = n_occ_full + a;
  std::vector<std::size_t> vir_full(n_vir, 0);
  for (std::size_t a = 0; a < n_vir; ++a) vir_full[a] = n_occ_full + a;

  ScopedCcsdLinalgPlan scoped_plan(plan, state.used_inverse_cholesky_whitening);
  std::size_t total_work = 0;

  // 2. Extended DF Fock and CABS singles on the full shared RI frame (includes frozen core).
  namespace cabs_aot = generativeqc::f12::cabs_generated;
  std::vector<double> fock_arena(
      cabs_aot::extended_df_fock_arena_elements(n_occ_full, n_ext, n_aux_jk), 0.0);
  cabs_aot::extended_df_fock_Inputs fock_in{};
  fock_in.fit = state.fit_occ.data();
  fock_in.hcore = state.hcore_ri.data();
  fock_in.raw_coulomb_all = state.raw_coulomb_all.data();
  const auto fock_out =
      cabs_aot::run_extended_df_fock_cpu(n_occ_full, n_ext, n_aux_jk, fock_in, fock_arena.data(),
                                         fock_arena.size(), &dispatch_ccsd_pair_gemm);
  std::vector<double> fock_ri(fock_out.fock, fock_out.fock + n_ri * n_ri);
  validate_and_symmetrize_extended_df_fock_cpu(fock_ri, n_ri, n_occ_full,
                                               state.orbital_energies_obs);
  const std::vector<double> exchange_ri(fock_out.exchange, fock_out.exchange + n_ri * n_ri);
  total_work += cabs_aot::extended_df_fock_contraction_work(n_occ_full, n_ext, n_aux_jk);

  const auto cabs = solve_cabs_singles_cpu(n_occ_full, n_ri, fock_ri, compute_forces, plan);
  total_work += cabs.contraction_work;

  // Canonical active-occupied, virtual, and CABS orbital energies from diagonal of fock_ri.
  std::vector<double> eps_occ(n_occ, 0.0);
  std::vector<double> eps_vir(n_vir, 0.0);
  std::vector<double> eps_cabs(n_cabs, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i)
    eps_occ[i] = fock_ri[active_occ[i] * n_ri + active_occ[i]];
  for (std::size_t a = 0; a < n_vir; ++a) {
    eps_vir[a] = fock_ri[(n_occ_full + a) * n_ri + (n_occ_full + a)];
  }
  for (std::size_t x = 0; x < n_cabs; ++x) {
    eps_cabs[x] = fock_ri[(n_mo_full + x) * n_ri + (n_mo_full + x)];
  }

  // 3. Evaluate MP2-F12/3C(FIX) pair energies, per-occupied-orbital decompositions (for (T+)),
  //    uncoupled F12 geminal energy, and SP-weighted C_sp / V_sp / V_vo_sp couplings (#3201,
  //    #3588).
  namespace pair_aot = generativeqc::f12::mp2_pair_generated;
  namespace vtile_aot = generativeqc::f12::cc_v_tile_generated;
  const std::size_t diag_arena =
      pair_aot::mp2_f12_diag_arena_elements(n_occ_full, n_vir, n_cabs, n_aux);
  const std::size_t offdiag_arena =
      (n_occ_full > 1) ? pair_aot::mp2_f12_offdiag_arena_elements(n_occ_full, n_vir, n_cabs, n_aux)
                       : 0;
  std::size_t max_pair_arena = std::max(diag_arena, offdiag_arena);
  if (compute_forces) {
    max_pair_arena = std::max(max_pair_arena, pair_aot::mp2_f12_diag_vjp_arena_elements(
                                                  n_occ_full, n_vir, n_cabs, n_aux));
    if (n_occ_full > 1) {
      max_pair_arena = std::max(max_pair_arena, pair_aot::mp2_f12_offdiag_vjp_arena_elements(
                                                    n_occ_full, n_vir, n_cabs, n_aux));
    }
  }
  std::vector<double> pair_arena(max_pair_arena, 0.0);

  const std::size_t oo = n_occ * n_occ;
  const std::size_t vv = n_vir * n_vir;
  std::vector<double> c_sp(oo * vv, 0.0);
  std::vector<double> v_sp(oo * vv, 0.0);
  std::vector<double> v_vo_sp(oo * n_vir * n_occ, 0.0);
  std::vector<double> e_mp2_occ(n_occ, 0.0);
  std::vector<double> e_f12_occ(n_occ, 0.0);
  double mp2_energy = 0.0;
  double mp2_f12_energy = 0.0;
  double f12_uncoupled_energy = 0.0;

  std::optional<MolecularF12RiCotangents> mp2_ord_cot;
  std::optional<MolecularF12RiCotangents> mp2_f12_cot;
  std::optional<MolecularF12RiCotangents> delta_cc_cot;
  if (compute_forces) {
    mp2_ord_cot.emplace(n_occ_full, n_ri, n_aux);
    mp2_f12_cot.emplace(n_occ_full, n_ri, n_aux);
    delta_cc_cot.emplace(n_occ_full, n_ri, n_aux);
    delta_cc_cot->bar_b_mo_corr.assign(n_aux * n_mo_full * n_mo_full, 0.0);
    delta_cc_cot->bar_fit_coul_obs.assign(n_aux * n_mo_full * n_mo_full, 0.0);
    delta_cc_cot->bar_raw_coul_obs.assign(n_aux * n_mo_full * n_mo_full, 0.0);
  }
  std::vector<double> bar_c_sp_from_mp2(oo * vv, 0.0);

  auto add_occ_slice = [&](std::vector<double>& dst_all, std::size_t occ_idx, const double* src) {
    for (std::size_t a = 0; a < n_aux; ++a) {
      double* dst = dst_all.data() + (a * n_occ_full + occ_idx) * n_ri;
      const double* s = src + a * n_ri;
      for (std::size_t p = 0; p < n_ri; ++p) dst[p] += s[p];
    }
  };
  auto add_vec = [](std::vector<double>& dst, const double* src) {
    for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
  };

  std::vector<double> select_i(n_occ_full, 0.0);
  std::vector<double> select_j(n_occ_full, 0.0);
  const double bar_one = 1.0;

  const std::size_t tile_v = std::max<std::size_t>(1, options.v_tile_size);
  const std::size_t max_tile_dim =
      std::max<std::size_t>(1, std::min(tile_v, std::max(n_vir, n_occ)));
  std::size_t vtile_arena_sz =
      vtile_aot::cc_f12_v_tile_arena_elements(n_mo_full, n_aux, max_tile_dim, max_tile_dim);
  if (compute_forces) {
    vtile_arena_sz = std::max(vtile_arena_sz, vtile_aot::cc_f12_v_tile_vjp_arena_elements(
                                                  n_mo_full, n_aux, max_tile_dim, max_tile_dim));
  }
  std::vector<double> vtile_arena(vtile_arena_sz, 0.0);

  // Build projected V block (1 - P_OBS(1) P_OBS(2)) over arbitrary left/right OBS index subsets
  // using build-time AOT cc_f12_v_tile (zero O(V^4) allocation).
  auto eval_projected_v_block = [&](const std::vector<double>& gem_obs,
                                    const std::vector<double>& fg_obs,
                                    const std::vector<std::size_t>& left_idx,
                                    const std::vector<std::size_t>& right_idx) {
    const std::size_t nl = left_idx.size();
    const std::size_t nr = right_idx.size();
    std::vector<double> v_block(nl * nr, 0.0);
    for (std::size_t a0 = 0; a0 < nl; a0 += tile_v) {
      const std::size_t left = std::min(tile_v, nl - a0);
      std::vector<double> fit_left(n_aux * left * n_mo_full, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p) {
        for (std::size_t al = 0; al < left; ++al) {
          std::copy_n(fit_coul_obs.data() + (p * n_mo_full + left_idx[a0 + al]) * n_mo_full,
                      n_mo_full, fit_left.data() + (p * left + al) * n_mo_full);
        }
      }
      for (std::size_t b0 = 0; b0 < nr; b0 += tile_v) {
        const std::size_t right = std::min(tile_v, nr - b0);
        std::vector<double> raw_right(n_aux * right * n_mo_full, 0.0);
        for (std::size_t p = 0; p < n_aux; ++p) {
          for (std::size_t bl = 0; bl < right; ++bl) {
            std::copy_n(raw_coul_obs.data() + (p * n_mo_full + right_idx[b0 + bl]) * n_mo_full,
                        n_mo_full, raw_right.data() + (p * right + bl) * n_mo_full);
          }
        }
        std::vector<double> fg_tile(left * right, 0.0);
        for (std::size_t al = 0; al < left; ++al) {
          for (std::size_t bl = 0; bl < right; ++bl) {
            fg_tile[al * right + bl] = fg_obs[left_idx[a0 + al] * n_mo_full + right_idx[b0 + bl]];
          }
        }
        vtile_aot::cc_f12_v_tile_Inputs vin{};
        vin.fit_left = fit_left.data();
        vin.geminal_coulomb = fg_tile.data();
        vin.geminal_obs = gem_obs.data();
        vin.raw_coulomb_right = raw_right.data();
        const auto vout =
            vtile_aot::run_cc_f12_v_tile_cpu(n_mo_full, n_aux, left, right, vin, vtile_arena.data(),
                                             vtile_arena.size(), &dispatch_ccsd_pair_gemm);
        total_work += vtile_aot::cc_f12_v_tile_contraction_work(n_mo_full, n_aux, left, right);
        for (std::size_t al = 0; al < left; ++al) {
          for (std::size_t bl = 0; bl < right; ++bl) {
            v_block[(a0 + al) * nr + (b0 + bl)] = vout.v[al * right + bl];
          }
        }
      }
    }
    return v_block;
  };

  auto accum_bar_g_pair = [&](std::size_t i_full, std::size_t j_full,
                              const std::vector<double>& bar_g, MolecularF12RiCotangents& cot) {
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* fit_p = state.fit_by_occ[i_full].data() + p * n_ri + n_occ_full;
      const double* raw_p = state.raw_coulomb_by_occ[j_full].data() + p * n_ri + n_occ_full;
      double* bfit = cot.bar_fit_corr.data() + (p * n_occ_full + i_full) * n_ri + n_occ_full;
      double* braw = cot.bar_raw_coul_corr.data() + (p * n_occ_full + j_full) * n_ri + n_occ_full;
      for (std::size_t a = 0; a < n_vir; ++a) {
        double acc_f = 0.0;
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double bg = bar_g[a * n_vir + b];
          acc_f += bg * raw_p[b];
          braw[b] += fit_p[a] * bg;
        }
        bfit[a] += acc_f;
      }
    }
  };

  for (std::size_t i = 0; i < n_occ; ++i) {
    const std::size_t i_full = active_occ[i];
    std::fill(select_i.begin(), select_i.end(), 0.0);
    select_i[i_full] = 1.0;

    pair_aot::mp2_f12_diag_Inputs din{};
    din.exchange = exchange_ri.data();
    din.fit_i = state.fit_by_occ[i_full].data();
    din.fock = fock_ri.data();
    din.metric_double_commutator = state.metric_double_commutator.data();
    din.metric_f12 = state.metric_f12.data();
    din.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
    din.metric_f12_squared = state.metric_f12_squared.data();
    din.raw_coulomb_i = state.raw_coulomb_by_occ[i_full].data();
    din.raw_double_commutator_i = state.raw_double_commutator_by_occ[i_full].data();
    din.raw_f12_i = state.raw_f12_by_occ[i_full].data();
    din.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i_full].data();
    din.raw_f12_squared_i = state.raw_f12_squared_by_occ[i_full].data();
    din.select_i = select_i.data();

    const auto dout =
        pair_aot::run_mp2_f12_diag_cpu(n_occ_full, n_vir, n_cabs, n_aux, din, pair_arena.data(),
                                       pair_arena.size(), &dispatch_ccsd_pair_gemm);
    const double e_f12_ii = dout.pair_energy[0];
    mp2_f12_energy += e_f12_ii;
    e_f12_occ[i] += e_f12_ii;
    total_work += pair_aot::mp2_f12_diag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);

    double e_mp2_ii = 0.0;
    double mp2_c_couple_ii = 0.0;
    std::vector<double> bar_g_ord;
    std::vector<double> bar_g_sub;
    if (compute_forces) {
      bar_g_ord.assign(vv, 0.0);
      bar_g_sub.assign(vv, 0.0);
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        const std::size_t ab = a * n_vir + b;
        const double gab = dout.g[ab];
        const double inv_g = dout.inverse_gap[ab];
        e_mp2_ii -= gab * gab * inv_g;
        const double c_val = 0.5 * dout.c_direct[ab];
        c_sp[(i * n_occ + i) * vv + ab] = c_val;
        mp2_c_couple_ii += -(2.0 * gab * c_val + c_val * c_val) * inv_g;
        if (compute_forces) {
          bar_g_ord[ab] = -2.0 * gab * inv_g;
          const double bar_gap_ord = gab * gab * inv_g * inv_g;
          mp2_ord_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bar_gap_ord;
          mp2_ord_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bar_gap_ord;
          mp2_ord_cot->bar_fock[i_full * n_ri + i_full] -= 2.0 * bar_gap_ord;

          // Subtract E_MP2_ref = -(g + 1_f12 * c_sp)^2 * inv_g in delta_ccsd_f12b:
          // -E_MP2_ref = +(g + c_eff)^2 * inv_g.
          const double c_eff = options.enable_f12 ? c_val : 0.0;
          const double gc = gab + c_eff;
          bar_g_sub[ab] = 2.0 * gc * inv_g;
          if (options.enable_f12) {
            bar_c_sp_from_mp2[(i * n_occ + i) * vv + ab] += 2.0 * gc * inv_g;
          }
          const double bar_gap_sub = -gc * gc * inv_g * inv_g;
          delta_cc_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bar_gap_sub;
          delta_cc_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bar_gap_sub;
          delta_cc_cot->bar_fock[i_full * n_ri + i_full] -= 2.0 * bar_gap_sub;
        }
      }
    }
    mp2_energy += e_mp2_ii;
    e_mp2_occ[i] += e_mp2_ii;
    f12_uncoupled_energy += (e_f12_ii - mp2_c_couple_ii);

    if (compute_forces) {
      accum_bar_g_pair(i_full, i_full, bar_g_ord, *mp2_ord_cot);
      accum_bar_g_pair(i_full, i_full, bar_g_sub, *delta_cc_cot);
      if (options.enable_f12) {
        pair_aot::mp2_f12_diag_vjp_Inputs dv{};
        dv.bar_pair_energy = &bar_one;
        dv.exchange = din.exchange;
        dv.fit_i = din.fit_i;
        dv.fock = din.fock;
        dv.metric_double_commutator = din.metric_double_commutator;
        dv.metric_f12 = din.metric_f12;
        dv.metric_f12_over_coulomb = din.metric_f12_over_coulomb;
        dv.metric_f12_squared = din.metric_f12_squared;
        dv.raw_coulomb_i = din.raw_coulomb_i;
        dv.raw_double_commutator_i = din.raw_double_commutator_i;
        dv.raw_f12_i = din.raw_f12_i;
        dv.raw_f12_over_coulomb_i = din.raw_f12_over_coulomb_i;
        dv.raw_f12_squared_i = din.raw_f12_squared_i;
        dv.select_i = din.select_i;
        const auto dvo = pair_aot::run_mp2_f12_diag_vjp_cpu(n_occ_full, n_vir, n_cabs, n_aux, dv,
                                                            pair_arena.data(), pair_arena.size(),
                                                            &dispatch_ccsd_pair_gemm);
        total_work += pair_aot::mp2_f12_diag_vjp_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
        add_vec(mp2_f12_cot->bar_fock, dvo.bar_fock);
        add_vec(mp2_f12_cot->bar_exchange, dvo.bar_exchange);
        add_occ_slice(mp2_f12_cot->bar_fit_corr, i_full, dvo.bar_fit_i);
        add_occ_slice(mp2_f12_cot->bar_raw_coul_corr, i_full, dvo.bar_raw_coulomb_i);
        add_occ_slice(mp2_f12_cot->bar_raw_f12, i_full, dvo.bar_raw_f12_i);
        add_occ_slice(mp2_f12_cot->bar_raw_f12_sq, i_full, dvo.bar_raw_f12_squared_i);
        add_occ_slice(mp2_f12_cot->bar_raw_f12_over_r, i_full, dvo.bar_raw_f12_over_coulomb_i);
        add_occ_slice(mp2_f12_cot->bar_raw_comm, i_full, dvo.bar_raw_double_commutator_i);
        add_vec(mp2_f12_cot->bar_metric_f12, dvo.bar_metric_f12);
        add_vec(mp2_f12_cot->bar_metric_f12_sq, dvo.bar_metric_f12_squared);
        add_vec(mp2_f12_cot->bar_metric_f12_over_r, dvo.bar_metric_f12_over_coulomb);
        add_vec(mp2_f12_cot->bar_metric_comm, dvo.bar_metric_double_commutator);
      }
    }

    if (options.enable_f12) {
      const auto gem_obs = build_robust_df_pair_matrix(
          n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
          state.fit_by_occ[i_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[i_full],
          state.metric_f12, plan);
      const auto fg_obs = build_robust_df_pair_matrix(
          n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
          state.fit_by_occ[i_full], state.raw_f12_over_coulomb_by_occ[i_full],
          state.raw_f12_over_coulomb_by_occ[i_full], state.metric_f12_over_coulomb, plan);
      const auto v_ii = eval_projected_v_block(gem_obs, fg_obs, vir_full, vir_full);
      for (std::size_t ab = 0; ab < vv; ++ab) v_sp[(i * n_occ + i) * vv + ab] = 0.5 * v_ii[ab];
      const auto v_vo_ii = eval_projected_v_block(gem_obs, fg_obs, vir_full, active_occ);
      for (std::size_t ak = 0; ak < n_vir * n_occ; ++ak) {
        v_vo_sp[(i * n_occ + i) * (n_vir * n_occ) + ak] = 0.5 * v_vo_ii[ak];
      }
    }

    for (std::size_t j = i + 1; j < n_occ; ++j) {
      const std::size_t j_full = active_occ[j];
      std::fill(select_j.begin(), select_j.end(), 0.0);
      select_j[j_full] = 1.0;

      pair_aot::mp2_f12_offdiag_Inputs oin{};
      oin.exchange = exchange_ri.data();
      oin.fit_i = state.fit_by_occ[i_full].data();
      oin.fit_j = state.fit_by_occ[j_full].data();
      oin.fock = fock_ri.data();
      oin.metric_double_commutator = state.metric_double_commutator.data();
      oin.metric_f12 = state.metric_f12.data();
      oin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
      oin.metric_f12_squared = state.metric_f12_squared.data();
      oin.raw_coulomb_j = state.raw_coulomb_by_occ[j_full].data();
      oin.raw_double_commutator_i = state.raw_double_commutator_by_occ[i_full].data();
      oin.raw_double_commutator_j = state.raw_double_commutator_by_occ[j_full].data();
      oin.raw_f12_i = state.raw_f12_by_occ[i_full].data();
      oin.raw_f12_j = state.raw_f12_by_occ[j_full].data();
      oin.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i_full].data();
      oin.raw_f12_over_coulomb_j = state.raw_f12_over_coulomb_by_occ[j_full].data();
      oin.raw_f12_squared_i = state.raw_f12_squared_by_occ[i_full].data();
      oin.raw_f12_squared_j = state.raw_f12_squared_by_occ[j_full].data();
      oin.select_i = select_i.data();
      oin.select_j = select_j.data();

      const auto oout = pair_aot::run_mp2_f12_offdiag_cpu(n_occ_full, n_vir, n_cabs, n_aux, oin,
                                                          pair_arena.data(), pair_arena.size(),
                                                          &dispatch_ccsd_pair_gemm);
      const double e_f12_ij = oout.pair_energy[0];
      mp2_f12_energy += e_f12_ij;
      e_f12_occ[i] += 0.5 * e_f12_ij;
      e_f12_occ[j] += 0.5 * e_f12_ij;
      total_work += pair_aot::mp2_f12_offdiag_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);

      double e_mp2_ij = 0.0;
      double mp2_c_couple_ij = 0.0;
      if (compute_forces) {
        std::fill(bar_g_ord.begin(), bar_g_ord.end(), 0.0);
        std::fill(bar_g_sub.begin(), bar_g_sub.end(), 0.0);
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t ab = a * n_vir + b;
          const std::size_t ba = b * n_vir + a;
          const double gab = oout.g[ab];
          const double gba = oout.g[ba];
          const double inv_g = oout.inverse_gap[ab];
          e_mp2_ij -= 2.0 * (2.0 * gab - gba) * gab * inv_g;
          const double cab = 0.375 * oout.c_direct[ab] + 0.125 * oout.c_exchange[ab];
          const double cba = 0.375 * oout.c_direct[ba] + 0.125 * oout.c_exchange[ba];
          c_sp[(i * n_occ + j) * vv + ab] = cab;
          c_sp[(j * n_occ + i) * vv + ba] = cab;
          mp2_c_couple_ij -=
              2.0 * ((2.0 * (gab + cab) - (gba + cba)) * (gab + cab) - (2.0 * gab - gba) * gab) *
              inv_g;
          if (compute_forces) {
            bar_g_ord[ab] = -2.0 * (4.0 * gab - 2.0 * gba) * inv_g;
            const double bar_gap_ord = 2.0 * (2.0 * gab - gba) * gab * inv_g * inv_g;
            mp2_ord_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bar_gap_ord;
            mp2_ord_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bar_gap_ord;
            mp2_ord_cot->bar_fock[i_full * n_ri + i_full] -= bar_gap_ord;
            mp2_ord_cot->bar_fock[j_full * n_ri + j_full] -= bar_gap_ord;

            // -E_MP2_ref_ij = +2 * (2 * m_ab - m_ba) * m_ab * inv_g where m = g + 1_f12 * c_sp.
            const double mab = gab + (options.enable_f12 ? cab : 0.0);
            const double mba = gba + (options.enable_f12 ? cba : 0.0);
            const double dm = 2.0 * (4.0 * mab - 2.0 * mba) * inv_g;
            bar_g_sub[ab] = dm;
            if (options.enable_f12) {
              bar_c_sp_from_mp2[(i * n_occ + j) * vv + ab] += dm;
            }
            const double bar_gap_sub = -2.0 * (2.0 * mab - mba) * mab * inv_g * inv_g;
            delta_cc_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bar_gap_sub;
            delta_cc_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bar_gap_sub;
            delta_cc_cot->bar_fock[i_full * n_ri + i_full] -= bar_gap_sub;
            delta_cc_cot->bar_fock[j_full * n_ri + j_full] -= bar_gap_sub;
          }
        }
      }
      mp2_energy += e_mp2_ij;
      e_mp2_occ[i] += 0.5 * e_mp2_ij;
      e_mp2_occ[j] += 0.5 * e_mp2_ij;
      f12_uncoupled_energy += (e_f12_ij - mp2_c_couple_ij);

      if (compute_forces) {
        accum_bar_g_pair(i_full, j_full, bar_g_ord, *mp2_ord_cot);
        accum_bar_g_pair(i_full, j_full, bar_g_sub, *delta_cc_cot);
        if (options.enable_f12) {
          pair_aot::mp2_f12_offdiag_vjp_Inputs ov_in{};
          ov_in.bar_pair_energy = &bar_one;
          ov_in.exchange = oin.exchange;
          ov_in.fit_i = oin.fit_i;
          ov_in.fit_j = oin.fit_j;
          ov_in.fock = oin.fock;
          ov_in.metric_double_commutator = oin.metric_double_commutator;
          ov_in.metric_f12 = oin.metric_f12;
          ov_in.metric_f12_over_coulomb = oin.metric_f12_over_coulomb;
          ov_in.metric_f12_squared = oin.metric_f12_squared;
          ov_in.raw_coulomb_j = oin.raw_coulomb_j;
          ov_in.raw_double_commutator_i = oin.raw_double_commutator_i;
          ov_in.raw_double_commutator_j = oin.raw_double_commutator_j;
          ov_in.raw_f12_i = oin.raw_f12_i;
          ov_in.raw_f12_j = oin.raw_f12_j;
          ov_in.raw_f12_over_coulomb_i = oin.raw_f12_over_coulomb_i;
          ov_in.raw_f12_over_coulomb_j = oin.raw_f12_over_coulomb_j;
          ov_in.raw_f12_squared_i = oin.raw_f12_squared_i;
          ov_in.raw_f12_squared_j = oin.raw_f12_squared_j;
          ov_in.select_i = oin.select_i;
          ov_in.select_j = oin.select_j;
          const auto ovo = pair_aot::run_mp2_f12_offdiag_vjp_cpu(
              n_occ_full, n_vir, n_cabs, n_aux, ov_in, pair_arena.data(), pair_arena.size(),
              &dispatch_ccsd_pair_gemm);
          total_work +=
              pair_aot::mp2_f12_offdiag_vjp_contraction_work(n_occ_full, n_vir, n_cabs, n_aux);
          add_vec(mp2_f12_cot->bar_fock, ovo.bar_fock);
          add_vec(mp2_f12_cot->bar_exchange, ovo.bar_exchange);
          add_occ_slice(mp2_f12_cot->bar_fit_corr, i_full, ovo.bar_fit_i);
          add_occ_slice(mp2_f12_cot->bar_fit_corr, j_full, ovo.bar_fit_j);
          add_occ_slice(mp2_f12_cot->bar_raw_coul_corr, j_full, ovo.bar_raw_coulomb_j);
          add_occ_slice(mp2_f12_cot->bar_raw_f12, i_full, ovo.bar_raw_f12_i);
          add_occ_slice(mp2_f12_cot->bar_raw_f12, j_full, ovo.bar_raw_f12_j);
          add_occ_slice(mp2_f12_cot->bar_raw_f12_sq, i_full, ovo.bar_raw_f12_squared_i);
          add_occ_slice(mp2_f12_cot->bar_raw_f12_sq, j_full, ovo.bar_raw_f12_squared_j);
          add_occ_slice(mp2_f12_cot->bar_raw_f12_over_r, i_full, ovo.bar_raw_f12_over_coulomb_i);
          add_occ_slice(mp2_f12_cot->bar_raw_f12_over_r, j_full, ovo.bar_raw_f12_over_coulomb_j);
          add_occ_slice(mp2_f12_cot->bar_raw_comm, i_full, ovo.bar_raw_double_commutator_i);
          add_occ_slice(mp2_f12_cot->bar_raw_comm, j_full, ovo.bar_raw_double_commutator_j);
          add_vec(mp2_f12_cot->bar_metric_f12, ovo.bar_metric_f12);
          add_vec(mp2_f12_cot->bar_metric_f12_sq, ovo.bar_metric_f12_squared);
          add_vec(mp2_f12_cot->bar_metric_f12_over_r, ovo.bar_metric_f12_over_coulomb);
          add_vec(mp2_f12_cot->bar_metric_comm, ovo.bar_metric_double_commutator);
        }
      }

      if (options.enable_f12) {
        const auto gem_obs = build_robust_df_pair_matrix(
            n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
            state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[j_full],
            state.metric_f12, plan);
        const auto fg_obs = build_robust_df_pair_matrix(
            n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
            state.fit_by_occ[j_full], state.raw_f12_over_coulomb_by_occ[i_full],
            state.raw_f12_over_coulomb_by_occ[j_full], state.metric_f12_over_coulomb, plan);
        const auto v_ij = eval_projected_v_block(gem_obs, fg_obs, vir_full, vir_full);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double val = 0.375 * v_ij[a * n_vir + b] + 0.125 * v_ij[b * n_vir + a];
            v_sp[(i * n_occ + j) * vv + a * n_vir + b] = val;
            v_sp[(j * n_occ + i) * vv + b * n_vir + a] = val;
          }
        }
        const auto v_vo_ij = eval_projected_v_block(gem_obs, fg_obs, vir_full, active_occ);
        const auto v_ov_ij = eval_projected_v_block(gem_obs, fg_obs, active_occ, vir_full);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t k = 0; k < n_occ; ++k) {
            const double v_ak = v_vo_ij[a * n_occ + k];
            const double v_ka = v_ov_ij[k * n_vir + a];
            v_vo_sp[((i * n_occ + j) * n_vir + a) * n_occ + k] = 0.375 * v_ak + 0.125 * v_ka;
            v_vo_sp[((j * n_occ + i) * n_vir + a) * n_occ + k] = 0.125 * v_ak + 0.375 * v_ka;
          }
        }
      }
    }
  }

  // Build fixed-cusp singles F12 source R1_f12[i, a] = sum_j (2 W_vo[i,j,a,j] - W_vo[j,i,a,j])
  // matching Knizia Eq. (4.123) and generativeqc_compiler.cc.f12_residual (#3588 Part 1.1b).
  const std::size_t ov = n_occ * n_vir;
  std::vector<double> r1_f12(ov, 0.0);
  if (options.enable_f12) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        double acc = 0.0;
        for (std::size_t j = 0; j < n_occ; ++j) {
          acc += 2.0 * v_vo_sp[((i * n_occ + j) * n_vir + a) * n_occ + j] -
                 v_vo_sp[((j * n_occ + i) * n_vir + a) * n_occ + j];
        }
        r1_f12[i * n_vir + a] = acc;
      }
    }
  }

  // 4. Solve closed-shell T1-dressed DF-RCCSD / DF-CCSD-F12b amplitudes over the active MO space.
  // Reuse the session DF tensor directly when the active occupied set is the full occupied set.
  bool active_is_full = (n_occ == n_occ_full);
  for (std::size_t i = 0; active_is_full && i < n_occ; ++i) active_is_full = (active_occ[i] == i);
  std::vector<double> b_mo_act_gathered;
  if (!active_is_full) {
    b_mo_act_gathered.assign(n_aux * n_mo * n_mo, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* src_p = b_mo.data() + p * n_mo_full * n_mo_full;
      double* dst_p = b_mo_act_gathered.data() + p * n_mo * n_mo;
      for (std::size_t r = 0; r < n_mo; ++r) {
        const std::size_t rf = act_to_full[r];
        for (std::size_t s = 0; s < n_mo; ++s) {
          dst_p[r * n_mo + s] = src_p[rf * n_mo_full + act_to_full[s]];
        }
      }
    }
  }
  const std::vector<double>& b_mo_act = active_is_full ? b_mo : b_mo_act_gathered;
  std::vector<double> h_eff_mo(n_mo * n_mo, 0.0);
  for (std::size_t r = 0; r < n_mo; ++r) {
    const std::size_t rf = act_to_full[r];
    for (std::size_t s = 0; s < n_mo; ++s) {
      h_eff_mo[r * n_mo + s] = fock_ri[rf * n_ri + act_to_full[s]];
    }
  }
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* bp = b_mo_act.data() + p * n_mo * n_mo;
    double tr_oo = 0.0;
    for (std::size_t k = 0; k < n_occ; ++k) tr_oo += bp[k * n_mo + k];
    for (std::size_t pq = 0; pq < n_mo * n_mo; ++pq) h_eff_mo[pq] -= 2.0 * tr_oo * bp[pq];
    for (std::size_t r = 0; r < n_mo; ++r) {
      for (std::size_t s = 0; s < n_mo; ++s) {
        double acc = 0.0;
        for (std::size_t k = 0; k < n_occ; ++k) acc += bp[r * n_mo + k] * bp[k * n_mo + s];
        h_eff_mo[r * n_mo + s] += acc;
      }
    }
  }

  std::vector<double> b_ov(n_aux * ov, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* bp = b_mo_act.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        b_ov[(p * n_occ + i) * n_vir + a] = bp[i * n_mo + (n_occ + a)];
      }
    }
  }
  std::vector<double> bare_ovov(ov * ov, 0.0);
  tensor::cpu_gemm('T', 'N', ov, ov, n_aux, b_ov.data(), b_ov.data(), bare_ovov.data(), 1.0, 0.0,
                   plan);

  std::vector<double> t1(ov, 0.0);
  std::vector<double> t2(oo * vv, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const double denom = eps_occ[i] + eps_occ[j] - eps_vir[a] - eps_vir[b];
          const double num =
              bare_ovov[(i * n_vir + a) * ov + (j * n_vir + b)] +
              (options.enable_f12 ? c_sp[(i * n_occ + j) * vv + a * n_vir + b] : 0.0);
          t2[(i * n_occ + j) * vv + a * n_vir + b] = num / denom;
        }
      }
    }
  }

  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_aot;
  const std::size_t max_aux_slice = std::min(options.ladder_aux_tile, n_aux);
  std::vector<double> ladder_arena(
      ladder_aot::ucc_df_ladder_primal_arena_elements(n_occ, n_occ, n_vir, n_vir, max_aux_slice),
      0.0);
  const std::vector<double> zero_tau_ss(oo * vv, 0.0);

  constexpr std::size_t kMaxDiis = 8;
  std::vector<std::vector<double>> diis_vecs;
  std::vector<std::vector<double>> diis_errs;

  const double amp_tol =
      compute_forces ? std::min(options.amplitude_tolerance, 1.0e-11) : options.amplitude_tolerance;
  const double eng_tol =
      compute_forces ? std::min(options.energy_tolerance, 1.0e-12) : options.energy_tolerance;

  double prev_cc_e = std::numeric_limits<double>::quiet_NaN();
  double final_res_norm = 0.0;
  std::size_t iters_done = 0;
  bool converged = false;
  DressedRccsdCache final_cache;

  for (std::size_t iter = 1; iter <= options.max_iterations; ++iter) {
    auto cache = build_dressed_rccsd_cache(n_occ, n_vir, n_aux, h_eff_mo, b_mo_act, t1, t2, plan);

    std::vector<double> r1(ov, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        double val = cache.f_t[(n_occ + a) * n_mo + i];
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            val +=
                cache.f_t[j * n_mo + (n_occ + b)] * cache.u2[(i * n_occ + j) * vv + a * n_vir + b];
            for (std::size_t cc = 0; cc < n_vir; ++cc) {
              val += cache.g_vvov[(a * n_vir + b) * ov + (j * n_vir + cc)] *
                     cache.u2[(i * n_occ + j) * vv + b * n_vir + cc];
            }
            for (std::size_t k = 0; k < n_occ; ++k) {
              val -= cache.g_ooov[(k * n_occ + i) * ov + (j * n_vir + b)] *
                     cache.u2[(k * n_occ + j) * vv + a * n_vir + b];
            }
          }
        }
        if (options.enable_f12) {
          val += r1_f12[i * n_vir + a];
        }
        r1[i * n_vir + a] = val;
      }
    }

    std::vector<double> r2(oo * vv, 0.0);
    for (std::size_t a0 = 0; a0 < n_aux; a0 += max_aux_slice) {
      const std::size_t slice = std::min(max_aux_slice, n_aux - a0);
      const double* bt_slice = cache.bt_vv.data() + a0 * vv;
      ladder_aot::ucc_df_ladder_primal_Inputs lin{};
      lin.fit_left_alpha = bt_slice;
      lin.fit_left_beta = bt_slice;
      lin.raw_right_alpha = bt_slice;
      lin.raw_right_beta = bt_slice;
      lin.tau_aa = zero_tau_ss.data();
      lin.tau_ab = t2.data();
      lin.tau_bb = zero_tau_ss.data();
      const auto lout = ladder_aot::run_ucc_df_ladder_primal_cpu(
          n_occ, n_occ, n_vir, n_vir, slice, lin, ladder_arena.data(), ladder_arena.size(),
          &dispatch_ccsd_gemm);
      total_work +=
          ladder_aot::ucc_df_ladder_primal_contraction_work(n_occ, n_occ, n_vir, n_vir, slice);
      for (std::size_t idx = 0; idx < oo * vv; ++idx) r2[idx] += lout.r2ab[idx];
    }

    std::vector<double> r2_half(oo * vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            double h = 0.0;
            for (std::size_t cc = 0; cc < n_vir; ++cc) {
              h += cache.f_vv[a * n_vir + cc] * t2[(i * n_occ + j) * vv + cc * n_vir + b];
            }
            for (std::size_t k = 0; k < n_occ; ++k) {
              h -= cache.f_oo[k * n_occ + i] * t2[(k * n_occ + j) * vv + a * n_vir + b];
            }
            for (std::size_t k = 0; k < n_occ; ++k) {
              for (std::size_t cc = 0; cc < n_vir; ++cc) {
                const std::size_t w_kbcj = ((k * n_vir + b) * n_vir + cc) * n_occ + j;
                const std::size_t w_kbci = ((k * n_vir + b) * n_vir + cc) * n_occ + i;
                h += cache.w1[w_kbcj] * cache.u2[(i * n_occ + k) * vv + a * n_vir + cc];
                h -= cache.w2[w_kbcj] * t2[(i * n_occ + k) * vv + a * n_vir + cc];
                h -= cache.w2[w_kbci] * t2[(k * n_occ + j) * vv + a * n_vir + cc];
              }
            }
            r2_half[(i * n_occ + j) * vv + a * n_vir + b] = h;
          }
        }
      }
    }
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
            const std::size_t jiba = (j * n_occ + i) * vv + b * n_vir + a;
            double oooo_acc = 0.0;
            for (std::size_t k = 0; k < n_occ; ++k) {
              for (std::size_t l = 0; l < n_occ; ++l) {
                oooo_acc += cache.w_oooo[(k * n_occ + l) * oo + (i * n_occ + j)] *
                            t2[(k * n_occ + l) * vv + a * n_vir + b];
              }
            }
            double f12_r2_add = 0.0;
            if (options.enable_f12) {
              f12_r2_add = c_sp[ijab] + v_sp[ijab];
              for (std::size_t k = 0; k < n_occ; ++k) {
                f12_r2_add -=
                    v_vo_sp[((i * n_occ + j) * n_vir + a) * n_occ + k] * t1[k * n_vir + b] +
                    v_vo_sp[((j * n_occ + i) * n_vir + b) * n_occ + k] * t1[k * n_vir + a];
              }
            }
            r2[ijab] += cache.g_vovo[(a * n_occ + i) * ov + (b * n_occ + j)] + oooo_acc +
                        r2_half[ijab] + r2_half[jiba] + f12_r2_add;
          }
        }
      }
    }

    double res_sq = 0.0;
    for (double r : r1) res_sq += r * r;
    for (double r : r2) res_sq += r * r;
    double e_cc_conv = 0.0;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double tau_ab =
                t2[(i * n_occ + j) * vv + a * n_vir + b] + t1[i * n_vir + a] * t1[j * n_vir + b];
            const double tau_ba =
                t2[(i * n_occ + j) * vv + b * n_vir + a] + t1[i * n_vir + b] * t1[j * n_vir + a];
            e_cc_conv +=
                (2.0 * tau_ab - tau_ba) * bare_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
          }
        }
      }
    }

    final_res_norm = std::sqrt(res_sq / static_cast<double>(ov + oo * vv));
    const double delta_e = std::isfinite(prev_cc_e) ? std::abs(e_cc_conv - prev_cc_e) : 1.0;
    prev_cc_e = e_cc_conv;
    iters_done = iter;

    if (final_res_norm < amp_tol && delta_e < eng_tol) {
      converged = true;
      if (compute_forces) final_cache = std::move(cache);
      break;
    }

    std::vector<double> step(ov + oo * vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        const std::size_t ia = i * n_vir + a;
        const double dt = r1[ia] / (eps_occ[i] - eps_vir[a]);
        t1[ia] += dt;
        step[ia] = dt;
      }
    }
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
            const double dt = r2[ijab] / (eps_occ[i] + eps_occ[j] - eps_vir[a] - eps_vir[b]);
            t2[ijab] += dt;
            step[ov + ijab] = dt;
          }
        }
      }
    }

    std::vector<double> state_vec(ov + oo * vv, 0.0);
    std::copy(t1.begin(), t1.end(), state_vec.begin());
    std::copy(t2.begin(), t2.end(), state_vec.begin() + static_cast<std::ptrdiff_t>(ov));
    if (diis_vecs.size() == kMaxDiis) {
      diis_vecs.erase(diis_vecs.begin());
      diis_errs.erase(diis_errs.begin());
    }
    diis_vecs.push_back(state_vec);
    diis_errs.push_back(step);

    if (diis_vecs.size() >= 2) {
      const std::size_t m = diis_vecs.size();
      const std::size_t dim = m + 1;
      std::vector<double> bmat(dim * dim, 0.0);
      std::vector<double> rhs(dim, 0.0);
      double max_diag = 0.0;
      for (std::size_t p = 0; p < m; ++p) {
        for (std::size_t q = p; q < m; ++q) {
          double dot = 0.0;
          for (std::size_t k = 0; k < step.size(); ++k) dot += diis_errs[p][k] * diis_errs[q][k];
          bmat[p * dim + q] = dot;
          bmat[q * dim + p] = dot;
        }
        max_diag = std::max(max_diag, std::abs(bmat[p * dim + p]));
      }
      const double scale = max_diag > 1.0e-30 ? (1.0 / max_diag) : 1.0;
      for (std::size_t p = 0; p < m; ++p) {
        for (std::size_t q = 0; q < m; ++q) bmat[p * dim + q] *= scale;
        bmat[p * dim + m] = -1.0;
        bmat[m * dim + p] = -1.0;
      }
      rhs[m] = -1.0;
      if (solve_linear_system(bmat, rhs, dim)) {
        std::fill(t1.begin(), t1.end(), 0.0);
        std::fill(t2.begin(), t2.end(), 0.0);
        for (std::size_t p = 0; p < m; ++p) {
          const double w = rhs[p];
          for (std::size_t k = 0; k < ov; ++k) t1[k] += w * diis_vecs[p][k];
          for (std::size_t k = 0; k < oo * vv; ++k) t2[k] += w * diis_vecs[p][ov + k];
        }
      }
    }
  }
  if (!converged) {
    throw std::runtime_error("closed-shell DF-CCSD-F12b failed to converge within max_iterations");
  }

  // 5. Final CCSD-F12b correlation energy and direct amplitude/integral gradients (#3588 1.1a-b).
  // Knizia Eqs. (4.125)-(4.127):
  //   E_c_couple = sum_{ijab} (2 t2_ijab - t2_ijba) C_sp[ijab]        (connected t2 only, weight 1)
  //   E_v_couple = sum_{ijab} (2 tau_ijab - tau_ijba) V_vv_sp[ijab]
  //   E_s_couple = 2 * sum_{ia} R1_f12[i, a] * t1[i, a]
  double e_cc_conv = 0.0;
  double e_c_couple = 0.0;
  double e_v_couple = 0.0;
  double e_s_couple = 0.0;
  std::vector<double> grad_t1_cc(ov, 0.0);
  std::vector<double> grad_t2_cc(oo * vv, 0.0);
  std::vector<double> bar_ovov_cc;
  std::vector<double> bar_c_sp_cc;
  std::vector<double> bar_v_sp_cc;
  std::vector<double> bar_v_vo_sp_cc;
  if (compute_forces) {
    bar_ovov_cc.assign(ov * ov, 0.0);
    bar_c_sp_cc = bar_c_sp_from_mp2;
    bar_v_sp_cc.assign(oo * vv, 0.0);
    bar_v_vo_sp_cc.assign(oo * n_vir * n_occ, 0.0);
  }
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
          const std::size_t ijba = (i * n_occ + j) * vv + b * n_vir + a;
          const double t2_ab = t2[ijab];
          const double t2_ba = t2[ijba];
          const double l_t2 = 2.0 * t2_ab - t2_ba;
          const double tau_ab = t2_ab + t1[i * n_vir + a] * t1[j * n_vir + b];
          const double tau_ba = t2_ba + t1[i * n_vir + b] * t1[j * n_vir + a];
          const double l_tau = 2.0 * tau_ab - tau_ba;
          const double g_iajb = bare_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
          e_cc_conv += l_tau * g_iajb;
          double w_tau = g_iajb;
          double w_t2_only = 0.0;
          if (options.enable_f12) {
            e_c_couple += l_t2 * c_sp[ijab];
            e_v_couple += l_tau * v_sp[ijab];
            w_tau += v_sp[ijab];
            w_t2_only += c_sp[ijab];
          }
          if (compute_forces) {
            bar_ovov_cc[(i * n_vir + a) * ov + (j * n_vir + b)] += l_tau;
            if (options.enable_f12) {
              bar_c_sp_cc[ijab] += l_t2;
              bar_v_sp_cc[ijab] += l_tau;
            }
            const double w_t2 = w_tau + w_t2_only;
            grad_t2_cc[ijab] += 2.0 * w_t2;
            grad_t2_cc[ijba] -= w_t2;
            // Disconnected t1*t1 contracts with g + V_vv only (never with C_sp).
            grad_t1_cc[i * n_vir + a] += 2.0 * w_tau * t1[j * n_vir + b];
            grad_t1_cc[j * n_vir + b] += 2.0 * w_tau * t1[i * n_vir + a];
            grad_t1_cc[i * n_vir + b] -= w_tau * t1[j * n_vir + a];
            grad_t1_cc[j * n_vir + a] -= w_tau * t1[i * n_vir + b];
          }
        }
      }
    }
  }
  if (options.enable_f12) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        const std::size_t ia = i * n_vir + a;
        e_s_couple += 2.0 * r1_f12[ia] * t1[ia];
        if (compute_forces) {
          grad_t1_cc[ia] += 2.0 * r1_f12[ia];
          for (std::size_t j = 0; j < n_occ; ++j) {
            bar_v_vo_sp_cc[((i * n_occ + j) * n_vir + a) * n_occ + j] += 4.0 * t1[ia];
            bar_v_vo_sp_cc[((j * n_occ + i) * n_vir + a) * n_occ + j] -= 2.0 * t1[ia];
          }
        }
      }
    }
  }
  const double e_cc_f12b =
      options.enable_f12 ? (e_cc_conv + f12_uncoupled_energy + e_c_couple + e_v_couple + e_s_couple)
                         : e_cc_conv;
  const double e_mp2_ref = options.enable_f12 ? (mp2_energy + mp2_f12_energy) : mp2_energy;

  // 6. Optional perturbative triples: ConventionalT, TPlus, or energy-only Köhn (T)-F12 (#3202).
  // When F12 is disabled, TPlus reduces identically to ConventionalT (no MP2-F12 scaling).
  const F12TriplesModel effective_triples_model =
      (!options.enable_f12 && options.triples_model == F12TriplesModel::TPlus)
          ? F12TriplesModel::ConventionalT
          : options.triples_model;
  double e_t_conv = 0.0;
  double e_triples = 0.0;
  double kohn_vir_energy = 0.0;
  double kohn_cabs_energy = 0.0;
  std::string kohn_truncation;
  std::vector<double> tplus_triples_occ_out;
  std::vector<double> tplus_scales_out;
  std::vector<double> grad_t1_t;
  std::vector<double> grad_t2_t;
  std::optional<MolecularF12RiCotangents> triples_cot;
  std::vector<double> b_oo, b_vv, v_vvvo_raw, v_ooov_raw, v_vvvo;
  if (effective_triples_model != F12TriplesModel::None) {
    b_oo.assign(n_aux * oo, 0.0);
    b_vv.assign(n_aux * vv, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* bp = b_mo_act.data() + p * n_mo * n_mo;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j)
          b_oo[(p * n_occ + i) * n_occ + j] = bp[i * n_mo + j];
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          b_vv[(p * n_vir + a) * n_vir + b] = bp[(n_occ + a) * n_mo + (n_occ + b)];
        }
      }
    }
    v_vvvo_raw.assign(vv * ov, 0.0);
    v_ooov_raw.assign(oo * ov, 0.0);
    tensor::cpu_gemm('T', 'N', vv, ov, n_aux, b_vv.data(), b_ov.data(), v_vvvo_raw.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', oo, ov, n_aux, b_oo.data(), b_ov.data(), v_ooov_raw.data(), 1.0, 0.0,
                     plan);
    v_vvvo.assign(vv * n_vir * n_occ, 0.0);
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        for (std::size_t cc = 0; cc < n_vir; ++cc) {
          for (std::size_t i = 0; i < n_occ; ++i) {
            v_vvvo[((a * n_vir + b) * n_vir + cc) * n_occ + i] =
                v_vvvo_raw[(a * n_vir + b) * ov + (i * n_vir + cc)];
          }
        }
      }
    }

    if (effective_triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
      // Truncated RHF singlet Köhn (T)-F12 (#3202, #3588 1.3a):
      // Canonicalize the CABS-CABS Fock block so CABS triples denominators are invariant under
      // arbitrary CABS orbital rotations and rigid 3D motions, then assemble both:
      //  (1) virtual-triples F12 coupling (f_virt_cabs * c_tilde -> Delta W_ijk^abc), and
      //  (2) 1-CABS-index excited triples (w_cabs, v_cabs -> E_cabs_ijk using v_vvvo * c_tilde,
      //      v_oooc * t2, v_ooov * c_tilde, and disconnected CABS/OBS singles).
      // Truncation note: omits (xd|ai)*t2, multi-CABS excitations, and X/B/Bh/Z2 intermediates of
      // Köhn's full 33-term extended-SP CCPT-R12; reported explicitly via kohn_tf12_truncation.
      const std::size_t n_cabs_eff = options.enable_f12 ? n_cabs : 0;
      std::vector<double> eps_cabs_canon(n_cabs_eff, 0.0);
      std::vector<double> f_virt_cabs;
      std::vector<double> c_tilde;
      std::vector<double> v_oooc;
      std::vector<double> v_ovoc;
      std::vector<double> t1_cabs;
      KohnTf12CabsTripleProvider cabs_triple_provider;
      if (n_cabs_eff > 0) {
        std::vector<double> f_cc(n_cabs_eff * n_cabs_eff, 0.0);
        for (std::size_t x = 0; x < n_cabs_eff; ++x) {
          for (std::size_t y = 0; y < n_cabs_eff; ++y) {
            f_cc[x * n_cabs_eff + y] = 0.5 * (fock_ri[(n_mo_full + x) * n_ri + (n_mo_full + y)] +
                                              fock_ri[(n_mo_full + y) * n_ri + (n_mo_full + x)]);
          }
        }
        const auto eig_cabs = tensor::cpu_symmetric_eigen(std::move(f_cc), n_cabs_eff, plan);
        eps_cabs_canon = eig_cabs.values;
        const auto& u_c = eig_cabs.vectors;  // [raw_x, canon_x]

        // Build raw CABS intermediates then rotate CABS axis x -> x' by u_c.
        std::vector<double> f_virt_cabs_raw(n_occ * vv * n_cabs_eff, 0.0);
        std::vector<double> c_tilde_raw(oo * n_cabs_eff * n_vir, 0.0);
        std::vector<double> v_oooc_raw(oo * n_occ * n_cabs_eff, 0.0);
        std::vector<double> v_ovoc_raw(ov * n_occ * n_cabs_eff, 0.0);
        for (std::size_t i = 0; i < n_occ; ++i) {
          const std::size_t i_full = active_occ[i];
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t x = 0; x < n_cabs_eff; ++x) {
                double acc = 0.0;
                for (std::size_t p = 0; p < n_aux; ++p) {
                  acc += raw_coul_obs[(p * n_mo_full + (n_occ_full + a)) * n_mo_full +
                                      (n_occ_full + b)] *
                         state.fit_by_occ[i_full][p * n_ri + (n_mo_full + x)];
                }
                f_virt_cabs_raw[((i * n_vir + a) * n_vir + b) * n_cabs_eff + x] = acc;
              }
            }
          }
          for (std::size_t j = 0; j < n_occ; ++j) {
            const std::size_t j_full = active_occ[j];
            const auto f_xv = build_robust_df_pair_matrix(
                n_aux, n_ri, n_cabs_eff, n_mo_full, n_vir, n_occ_full, state.fit_by_occ[i_full],
                state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full],
                state.raw_f12_by_occ[j_full], state.metric_f12, plan);
            const auto f_vx = build_robust_df_pair_matrix(
                n_aux, n_ri, n_vir, n_occ_full, n_cabs_eff, n_mo_full, state.fit_by_occ[i_full],
                state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full],
                state.raw_f12_by_occ[j_full], state.metric_f12, plan);
            for (std::size_t x = 0; x < n_cabs_eff; ++x) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                const double val =
                    (i == j) ? (0.5 * f_xv[x * n_vir + a])
                             : (0.375 * f_xv[x * n_vir + a] + 0.125 * f_vx[a * n_cabs_eff + x]);
                c_tilde_raw[((i * n_occ + j) * n_cabs_eff + x) * n_vir + a] = val;
              }
            }
            for (std::size_t k = 0; k < n_occ; ++k) {
              const std::size_t k_full = active_occ[k];
              for (std::size_t x = 0; x < n_cabs_eff; ++x) {
                double acc = 0.0;
                for (std::size_t p = 0; p < n_aux; ++p) {
                  acc += raw_coul_obs[(p * n_mo_full + i_full) * n_mo_full + j_full] *
                         state.fit_by_occ[k_full][p * n_ri + (n_mo_full + x)];
                }
                v_oooc_raw[((i * n_occ + j) * n_occ + k) * n_cabs_eff + x] = acc;
              }
            }
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t k = 0; k < n_occ; ++k) {
              const std::size_t k_full = active_occ[k];
              for (std::size_t x = 0; x < n_cabs_eff; ++x) {
                double acc = 0.0;
                for (std::size_t p = 0; p < n_aux; ++p) {
                  acc += raw_coul_obs[(p * n_mo_full + i_full) * n_mo_full + (n_occ_full + a)] *
                         state.fit_by_occ[k_full][p * n_ri + (n_mo_full + x)];
                }
                v_ovoc_raw[((i * n_vir + a) * n_occ + k) * n_cabs_eff + x] = acc;
              }
            }
          }
        }

        // Rotate CABS index into canonical CABS eigenframe.
        f_virt_cabs.assign(n_occ * vv * n_cabs_eff, 0.0);
        c_tilde.assign(oo * n_cabs_eff * n_vir, 0.0);
        v_oooc.assign(oo * n_occ * n_cabs_eff, 0.0);
        v_ovoc.assign(ov * n_occ * n_cabs_eff, 0.0);
        t1_cabs.assign(n_occ * n_cabs_eff, 0.0);
        const std::size_t n_ext_cabs = n_vir + n_cabs_eff;
        for (std::size_t row = 0; row < n_occ * vv; ++row) {
          for (std::size_t xc = 0; xc < n_cabs_eff; ++xc) {
            double s = 0.0;
            for (std::size_t x = 0; x < n_cabs_eff; ++x) {
              s += f_virt_cabs_raw[row * n_cabs_eff + x] * u_c[x * n_cabs_eff + xc];
            }
            f_virt_cabs[row * n_cabs_eff + xc] = s;
          }
        }
        for (std::size_t ij = 0; ij < oo; ++ij) {
          for (std::size_t xc = 0; xc < n_cabs_eff; ++xc) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              double s = 0.0;
              for (std::size_t x = 0; x < n_cabs_eff; ++x) {
                s += c_tilde_raw[(ij * n_cabs_eff + x) * n_vir + a] * u_c[x * n_cabs_eff + xc];
              }
              c_tilde[(ij * n_cabs_eff + xc) * n_vir + a] = s;
            }
          }
        }
        for (std::size_t row = 0; row < oo * n_occ; ++row) {
          for (std::size_t xc = 0; xc < n_cabs_eff; ++xc) {
            double s = 0.0;
            for (std::size_t x = 0; x < n_cabs_eff; ++x) {
              s += v_oooc_raw[row * n_cabs_eff + x] * u_c[x * n_cabs_eff + xc];
            }
            v_oooc[row * n_cabs_eff + xc] = s;
          }
        }
        for (std::size_t row = 0; row < ov * n_occ; ++row) {
          for (std::size_t xc = 0; xc < n_cabs_eff; ++xc) {
            double s = 0.0;
            for (std::size_t x = 0; x < n_cabs_eff; ++x) {
              s += v_ovoc_raw[row * n_cabs_eff + x] * u_c[x * n_cabs_eff + xc];
            }
            v_ovoc[row * n_cabs_eff + xc] = s;
          }
        }
        for (std::size_t i = 0; i < n_occ; ++i) {
          const std::size_t i_full = active_occ[i];
          for (std::size_t xc = 0; xc < n_cabs_eff; ++xc) {
            double s = 0.0;
            for (std::size_t x = 0; x < n_cabs_eff; ++x) {
              s += cabs.amplitudes[i_full * n_ext_cabs + (n_vir + x)] * u_c[x * n_cabs_eff + xc];
            }
            t1_cabs[i * n_cabs_eff + xc] = s;
          }
        }

        // Stream 1-CABS-index excited triples one occupied triple (i, j, k) at a time with
        // O(n_vir^2 * n_cabs_eff) scratch instead of allocating full O(n_occ^3 * n_vir^2 * n_cabs):
        //   W_{ijk}^{abx} = sum_d [ (bd|ai) c_tilde[jk,x,d] + (ad|bj) c_tilde[ik,x,d] ]
        //                 - sum_l [ (lj|kx) t2[il,a,b] + (li|kx) t2[jl,b,a]
        //                         + (lj|kb) c_tilde[il,x,a] + (li|ka) c_tilde[jl,x,b] ]
        //   V_{ijk}^{abx} = W_{ijk}^{abx} + (ia|jb) t1_cabs[k,x]
        //                 + (ia|kx) t1[j,b] + (jb|kx) t1[i,a].
        cabs_triple_provider = [&](std::size_t i, std::size_t j, std::size_t k,
                                   std::span<double> w_slice, std::span<double> v_slice) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double g_iajb = bare_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
              for (std::size_t x = 0; x < n_cabs_eff; ++x) {
                double wv = 0.0;
                for (std::size_t d = 0; d < n_vir; ++d) {
                  wv += v_vvvo[((b * n_vir + d) * n_vir + a) * n_occ + i] *
                        c_tilde[((j * n_occ + k) * n_cabs_eff + x) * n_vir + d];
                  wv += v_vvvo[((a * n_vir + d) * n_vir + b) * n_occ + j] *
                        c_tilde[((i * n_occ + k) * n_cabs_eff + x) * n_vir + d];
                }
                for (std::size_t l = 0; l < n_occ; ++l) {
                  wv -= v_oooc[((l * n_occ + j) * n_occ + k) * n_cabs_eff + x] *
                        t2[(i * n_occ + l) * vv + a * n_vir + b];
                  wv -= v_oooc[((l * n_occ + i) * n_occ + k) * n_cabs_eff + x] *
                        t2[(j * n_occ + l) * vv + b * n_vir + a];
                  wv -= v_ooov_raw[(l * n_occ + j) * ov + (k * n_vir + b)] *
                        c_tilde[((i * n_occ + l) * n_cabs_eff + x) * n_vir + a];
                  wv -= v_ooov_raw[(l * n_occ + i) * ov + (k * n_vir + a)] *
                        c_tilde[((j * n_occ + l) * n_cabs_eff + x) * n_vir + b];
                }
                const double disc =
                    g_iajb * t1_cabs[k * n_cabs_eff + x] +
                    v_ovoc[((i * n_vir + a) * n_occ + k) * n_cabs_eff + x] * t1[j * n_vir + b] +
                    v_ovoc[((j * n_vir + b) * n_occ + k) * n_cabs_eff + x] * t1[i * n_vir + a];
                const std::size_t idx = (a * n_vir + b) * n_cabs_eff + x;
                w_slice[idx] = wv;
                v_slice[idx] = wv + disc;
              }
            }
          }
        };
      }
      const auto kohn = compute_kohn_tf12_energy_cpu(
          n_occ, n_vir, n_cabs_eff, eps_occ, eps_vir, eps_cabs_canon, t1, t2, bare_ovov, v_vvvo,
          v_ooov_raw, f_virt_cabs, c_tilde, {}, {}, true, false, plan, cabs_triple_provider);
      e_t_conv = kohn.conventional_triples_energy;
      e_triples = kohn.total_tf12_energy;
      kohn_vir_energy = kohn.f12_virtual_coupling_energy;
      kohn_cabs_energy = kohn.f12_cabs_triples_energy;
      kohn_truncation = kohn.truncation_name;
      total_work += kohn.contraction_work;
    } else {
      constexpr std::array<std::array<std::size_t, 3>, 6> kPerms{{
          {0, 1, 2},
          {0, 2, 1},
          {1, 0, 2},
          {1, 2, 0},
          {2, 0, 1},
          {2, 1, 0},
      }};
      const std::size_t vvv = vv * n_vir;
      std::vector<double> w_conv(vvv, 0.0);
      std::vector<double> v_conv(vvv, 0.0);
      std::vector<double> e_t_occ(n_occ, 0.0);

      auto eval_ijk_wv = [&](std::size_t i, std::size_t j, std::size_t k) {
        const std::array<std::size_t, 3> occ_idx{i, j, k};
        std::fill(w_conv.begin(), w_conv.end(), 0.0);
        for (const auto& perm : kPerms) {
          const std::size_t pi = occ_idx[perm[0]];
          const std::size_t pj = occ_idx[perm[1]];
          const std::size_t pk = occ_idx[perm[2]];
          for (std::size_t ap = 0; ap < n_vir; ++ap) {
            for (std::size_t bp = 0; bp < n_vir; ++bp) {
              for (std::size_t cp = 0; cp < n_vir; ++cp) {
                double val = 0.0;
                for (std::size_t d = 0; d < n_vir; ++d) {
                  val += v_vvvo[((bp * n_vir + d) * n_vir + ap) * n_occ + pi] *
                         t2[(pj * n_occ + pk) * vv + d * n_vir + cp];
                }
                for (std::size_t l = 0; l < n_occ; ++l) {
                  val -= v_ooov_raw[(l * n_occ + pj) * ov + (pk * n_vir + cp)] *
                         t2[(pi * n_occ + l) * vv + ap * n_vir + bp];
                }
                std::array<std::size_t, 3> dst{};
                dst[perm[0]] = ap;
                dst[perm[1]] = bp;
                dst[perm[2]] = cp;
                w_conv[(dst[0] * n_vir + dst[1]) * n_vir + dst[2]] += val;
              }
            }
          }
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            for (std::size_t cc = 0; cc < n_vir; ++cc) {
              const std::size_t idx = (a * n_vir + b) * n_vir + cc;
              const double disc =
                  bare_ovov[(i * n_vir + a) * ov + (j * n_vir + b)] * t1[k * n_vir + cc] +
                  bare_ovov[(i * n_vir + a) * ov + (k * n_vir + cc)] * t1[j * n_vir + b] +
                  bare_ovov[(j * n_vir + b) * ov + (k * n_vir + cc)] * t1[i * n_vir + a];
              v_conv[idx] = w_conv[idx] + disc;
            }
          }
        }
      };

      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t k = 0; k < n_occ; ++k) {
            eval_ijk_wv(i, j, k);
            const double e_ijk = eps_occ[i] + eps_occ[j] + eps_occ[k];
            double e_triple = 0.0;
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                for (std::size_t cc = 0; cc < n_vir; ++cc) {
                  const double denom = e_ijk - eps_vir[a] - eps_vir[b] - eps_vir[cc];
                  if (!std::isfinite(denom) || std::abs(denom) <= 1.0e-12) {
                    throw std::invalid_argument(
                        "singular or non-finite virtual triples energy denominator in "
                        "ConventionalT");
                  }
                  const std::size_t abc = (a * n_vir + b) * n_vir + cc;
                  const std::size_t bca = (b * n_vir + cc) * n_vir + a;
                  const std::size_t cab = (cc * n_vir + a) * n_vir + b;
                  const std::size_t cba = (cc * n_vir + b) * n_vir + a;
                  const double z = 4.0 * w_conv[abc] + w_conv[bca] + w_conv[cab];
                  e_triple += (1.0 / 3.0) * z * (v_conv[abc] - v_conv[cba]) / denom;
                }
              }
            }
            e_t_conv += e_triple;
            e_t_occ[i] += e_triple / 3.0;
            e_t_occ[j] += e_triple / 3.0;
            e_t_occ[k] += e_triple / 3.0;
          }
        }
      }

      TPlusResult tplus_res{};
      tplus_triples_occ_out = e_t_occ;
      if (effective_triples_model == F12TriplesModel::TPlus) {
        tplus_res = compute_tplus_correction_cpu(e_mp2_occ, e_f12_occ, e_t_occ);
        e_triples = tplus_res.energy;
        tplus_scales_out = tplus_res.triples_cotangent;
        total_work += tplus_res.contraction_work;
      } else {
        e_triples = e_t_conv;
        tplus_scales_out.assign(n_occ, 1.0);
      }

      if (compute_forces) {
        grad_t1_t.assign(ov, 0.0);
        grad_t2_t.assign(oo * vv, 0.0);
        triples_cot.emplace(n_occ_full, n_ri, n_aux);
        triples_cot->bar_b_mo_corr.assign(n_aux * n_mo_full * n_mo_full, 0.0);
        if (options.enable_f12) {
          triples_cot->bar_fit_coul_obs.assign(n_aux * n_mo_full * n_mo_full, 0.0);
          triples_cot->bar_raw_coul_obs.assign(n_aux * n_mo_full * n_mo_full, 0.0);
        }

        std::vector<double> bar_ovov_t(ov * ov, 0.0);
        std::vector<double> bar_v_vvvo(vv * n_vir * n_occ, 0.0);
        std::vector<double> bar_v_ooov(oo * ov, 0.0);
        std::vector<double> bar_w(vvv, 0.0);
        std::vector<double> bar_v(vvv, 0.0);

        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t j = 0; j < n_occ; ++j) {
            for (std::size_t k = 0; k < n_occ; ++k) {
              const double w_ijk =
                  (effective_triples_model == F12TriplesModel::TPlus)
                      ? ((tplus_res.triples_cotangent[i] + tplus_res.triples_cotangent[j] +
                          tplus_res.triples_cotangent[k]) /
                         3.0)
                      : 1.0;
              eval_ijk_wv(i, j, k);
              std::fill(bar_w.begin(), bar_w.end(), 0.0);
              std::fill(bar_v.begin(), bar_v.end(), 0.0);
              const double e_ijk = eps_occ[i] + eps_occ[j] + eps_occ[k];
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  for (std::size_t cc = 0; cc < n_vir; ++cc) {
                    const double denom = e_ijk - eps_vir[a] - eps_vir[b] - eps_vir[cc];
                    if (!std::isfinite(denom) || std::abs(denom) <= 1.0e-12) {
                      throw std::invalid_argument(
                          "singular or non-finite virtual triples energy denominator in "
                          "ConventionalT");
                    }
                    const std::size_t abc = (a * n_vir + b) * n_vir + cc;
                    const std::size_t bca = (b * n_vir + cc) * n_vir + a;
                    const std::size_t cab = (cc * n_vir + a) * n_vir + b;
                    const std::size_t cba = (cc * n_vir + b) * n_vir + a;
                    const double z = 4.0 * w_conv[abc] + w_conv[bca] + w_conv[cab];
                    const double dv = v_conv[abc] - v_conv[cba];
                    const double term = (1.0 / 3.0) * z * dv / denom;
                    const double bar_denom = -w_ijk * term / denom;
                    triples_cot->bar_fock[active_occ[i] * n_ri + active_occ[i]] += bar_denom;
                    triples_cot->bar_fock[active_occ[j] * n_ri + active_occ[j]] += bar_denom;
                    triples_cot->bar_fock[active_occ[k] * n_ri + active_occ[k]] += bar_denom;
                    triples_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] -= bar_denom;
                    triples_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] -= bar_denom;
                    triples_cot->bar_fock[(n_occ_full + cc) * n_ri + (n_occ_full + cc)] -=
                        bar_denom;

                    const double bar_dv = w_ijk * (1.0 / 3.0) * z / denom;
                    bar_v[abc] += bar_dv;
                    bar_v[cba] -= bar_dv;
                    const double bar_z = w_ijk * (1.0 / 3.0) * dv / denom;
                    bar_w[abc] += 4.0 * bar_z;
                    bar_w[bca] += bar_z;
                    bar_w[cab] += bar_z;
                  }
                }
              }
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  for (std::size_t cc = 0; cc < n_vir; ++cc) {
                    const std::size_t idx = (a * n_vir + b) * n_vir + cc;
                    const double bv = bar_v[idx];
                    bar_w[idx] += bv;
                    const std::size_t ia = i * n_vir + a;
                    const std::size_t jb = j * n_vir + b;
                    const std::size_t kc = k * n_vir + cc;
                    bar_ovov_t[ia * ov + jb] += bv * t1[kc];
                    grad_t1_t[kc] += bv * bare_ovov[ia * ov + jb];
                    bar_ovov_t[ia * ov + kc] += bv * t1[jb];
                    grad_t1_t[jb] += bv * bare_ovov[ia * ov + kc];
                    bar_ovov_t[jb * ov + kc] += bv * t1[ia];
                    grad_t1_t[ia] += bv * bare_ovov[jb * ov + kc];
                  }
                }
              }
              const std::array<std::size_t, 3> occ_idx{i, j, k};
              for (const auto& perm : kPerms) {
                const std::size_t pi = occ_idx[perm[0]];
                const std::size_t pj = occ_idx[perm[1]];
                const std::size_t pk = occ_idx[perm[2]];
                for (std::size_t ap = 0; ap < n_vir; ++ap) {
                  for (std::size_t bp = 0; bp < n_vir; ++bp) {
                    for (std::size_t cp = 0; cp < n_vir; ++cp) {
                      std::array<std::size_t, 3> dst{};
                      dst[perm[0]] = ap;
                      dst[perm[1]] = bp;
                      dst[perm[2]] = cp;
                      const double bw = bar_w[(dst[0] * n_vir + dst[1]) * n_vir + dst[2]];
                      if (bw == 0.0) continue;
                      for (std::size_t d = 0; d < n_vir; ++d) {
                        const std::size_t v_idx = ((bp * n_vir + d) * n_vir + ap) * n_occ + pi;
                        const std::size_t t_idx = (pj * n_occ + pk) * vv + d * n_vir + cp;
                        bar_v_vvvo[v_idx] += bw * t2[t_idx];
                        grad_t2_t[t_idx] += bw * v_vvvo[v_idx];
                      }
                      for (std::size_t l = 0; l < n_occ; ++l) {
                        const std::size_t v_idx = (l * n_occ + pj) * ov + (pk * n_vir + cp);
                        const std::size_t t_idx = (pi * n_occ + l) * vv + ap * n_vir + bp;
                        bar_v_ooov[v_idx] -= bw * t2[t_idx];
                        grad_t2_t[t_idx] -= bw * v_ooov_raw[v_idx];
                      }
                    }
                  }
                }
              }
            }
          }
        }

        // Pull back bar_ovov_t, bar_v_vvvo, bar_v_ooov into triples_cot->bar_b_mo_corr.
        std::vector<double> bar_v_vvvo_raw(vv * ov, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            for (std::size_t cc = 0; cc < n_vir; ++cc) {
              for (std::size_t i = 0; i < n_occ; ++i) {
                bar_v_vvvo_raw[(a * n_vir + b) * ov + (i * n_vir + cc)] =
                    bar_v_vvvo[((a * n_vir + b) * n_vir + cc) * n_occ + i];
              }
            }
          }
        }
        std::vector<double> bar_b_ov_t(n_aux * ov, 0.0);
        std::vector<double> bar_b_vv_t(n_aux * vv, 0.0);
        std::vector<double> bar_b_oo_t(n_aux * oo, 0.0);
        std::vector<double> sym_ovov_t(ov * ov, 0.0);
        for (std::size_t p = 0; p < ov; ++p) {
          for (std::size_t q = 0; q < ov; ++q) {
            sym_ovov_t[p * ov + q] = bar_ovov_t[p * ov + q] + bar_ovov_t[q * ov + p];
          }
        }
        tensor::cpu_gemm('N', 'N', n_aux, ov, ov, b_ov.data(), sym_ovov_t.data(), bar_b_ov_t.data(),
                         1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'T', n_aux, vv, ov, b_ov.data(), bar_v_vvvo_raw.data(),
                         bar_b_vv_t.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'N', n_aux, ov, vv, b_vv.data(), bar_v_vvvo_raw.data(),
                         bar_b_ov_t.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'T', n_aux, oo, ov, b_ov.data(), bar_v_ooov.data(), bar_b_oo_t.data(),
                         1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'N', n_aux, ov, oo, b_oo.data(), bar_v_ooov.data(), bar_b_ov_t.data(),
                         1.0, 1.0, plan);
        for (std::size_t p = 0; p < n_aux; ++p) {
          double* dst = triples_cot->bar_b_mo_corr.data() + p * n_mo_full * n_mo_full;
          for (std::size_t i = 0; i < n_occ; ++i) {
            const std::size_t i_f = active_occ[i];
            for (std::size_t j = 0; j < n_occ; ++j) {
              dst[i_f * n_mo_full + active_occ[j]] += bar_b_oo_t[(p * n_occ + i) * n_occ + j];
            }
            for (std::size_t a = 0; a < n_vir; ++a) {
              dst[i_f * n_mo_full + (n_occ_full + a)] += bar_b_ov_t[(p * n_occ + i) * n_vir + a];
            }
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              dst[(n_occ_full + a) * n_mo_full + (n_occ_full + b)] +=
                  bar_b_vv_t[(p * n_vir + a) * n_vir + b];
            }
          }
        }

        // For (T+), add orbital-weighted MP2 and F12 pair cotangents via existing AOT pair VJPs!
        if (effective_triples_model == F12TriplesModel::TPlus) {
          for (std::size_t i = 0; i < n_occ; ++i) {
            const std::size_t i_full = active_occ[i];
            std::fill(select_i.begin(), select_i.end(), 0.0);
            select_i[i_full] = 1.0;
            const double w_mp2_ii = tplus_res.mp2_cotangent[i];
            const double w_f12_ii = tplus_res.f12_cotangent[i];
            pair_aot::mp2_f12_diag_Inputs din{};
            din.exchange = exchange_ri.data();
            din.fit_i = state.fit_by_occ[i_full].data();
            din.fock = fock_ri.data();
            din.metric_double_commutator = state.metric_double_commutator.data();
            din.metric_f12 = state.metric_f12.data();
            din.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
            din.metric_f12_squared = state.metric_f12_squared.data();
            din.raw_coulomb_i = state.raw_coulomb_by_occ[i_full].data();
            din.raw_double_commutator_i = state.raw_double_commutator_by_occ[i_full].data();
            din.raw_f12_i = state.raw_f12_by_occ[i_full].data();
            din.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i_full].data();
            din.raw_f12_squared_i = state.raw_f12_squared_by_occ[i_full].data();
            din.select_i = select_i.data();
            const auto dout = pair_aot::run_mp2_f12_diag_cpu(n_occ_full, n_vir, n_cabs, n_aux, din,
                                                             pair_arena.data(), pair_arena.size(),
                                                             &dispatch_ccsd_pair_gemm);
            std::vector<double> bar_g(vv, 0.0);
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                const std::size_t ab = a * n_vir + b;
                const double gab = dout.g[ab];
                const double inv_g = dout.inverse_gap[ab];
                bar_g[ab] = w_mp2_ii * (-2.0 * gab * inv_g);
                const double bgap = w_mp2_ii * (gab * gab * inv_g * inv_g);
                triples_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bgap;
                triples_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bgap;
                triples_cot->bar_fock[i_full * n_ri + i_full] -= 2.0 * bgap;
              }
            }
            accum_bar_g_pair(i_full, i_full, bar_g, *triples_cot);

            pair_aot::mp2_f12_diag_vjp_Inputs dv{};
            dv.bar_pair_energy = &w_f12_ii;
            dv.exchange = din.exchange;
            dv.fit_i = din.fit_i;
            dv.fock = din.fock;
            dv.metric_double_commutator = din.metric_double_commutator;
            dv.metric_f12 = din.metric_f12;
            dv.metric_f12_over_coulomb = din.metric_f12_over_coulomb;
            dv.metric_f12_squared = din.metric_f12_squared;
            dv.raw_coulomb_i = din.raw_coulomb_i;
            dv.raw_double_commutator_i = din.raw_double_commutator_i;
            dv.raw_f12_i = din.raw_f12_i;
            dv.raw_f12_over_coulomb_i = din.raw_f12_over_coulomb_i;
            dv.raw_f12_squared_i = din.raw_f12_squared_i;
            dv.select_i = din.select_i;
            const auto dvo = pair_aot::run_mp2_f12_diag_vjp_cpu(
                n_occ_full, n_vir, n_cabs, n_aux, dv, pair_arena.data(), pair_arena.size(),
                &dispatch_ccsd_pair_gemm);
            add_vec(triples_cot->bar_fock, dvo.bar_fock);
            add_vec(triples_cot->bar_exchange, dvo.bar_exchange);
            add_occ_slice(triples_cot->bar_fit_corr, i_full, dvo.bar_fit_i);
            add_occ_slice(triples_cot->bar_raw_coul_corr, i_full, dvo.bar_raw_coulomb_i);
            add_occ_slice(triples_cot->bar_raw_f12, i_full, dvo.bar_raw_f12_i);
            add_occ_slice(triples_cot->bar_raw_f12_sq, i_full, dvo.bar_raw_f12_squared_i);
            add_occ_slice(triples_cot->bar_raw_f12_over_r, i_full, dvo.bar_raw_f12_over_coulomb_i);
            add_occ_slice(triples_cot->bar_raw_comm, i_full, dvo.bar_raw_double_commutator_i);
            add_vec(triples_cot->bar_metric_f12, dvo.bar_metric_f12);
            add_vec(triples_cot->bar_metric_f12_sq, dvo.bar_metric_f12_squared);
            add_vec(triples_cot->bar_metric_f12_over_r, dvo.bar_metric_f12_over_coulomb);
            add_vec(triples_cot->bar_metric_comm, dvo.bar_metric_double_commutator);

            for (std::size_t j = i + 1; j < n_occ; ++j) {
              const std::size_t j_full = active_occ[j];
              std::fill(select_j.begin(), select_j.end(), 0.0);
              select_j[j_full] = 1.0;
              const double w_mp2_ij =
                  0.5 * (tplus_res.mp2_cotangent[i] + tplus_res.mp2_cotangent[j]);
              const double w_f12_ij =
                  0.5 * (tplus_res.f12_cotangent[i] + tplus_res.f12_cotangent[j]);
              pair_aot::mp2_f12_offdiag_Inputs oin{};
              oin.exchange = exchange_ri.data();
              oin.fit_i = state.fit_by_occ[i_full].data();
              oin.fit_j = state.fit_by_occ[j_full].data();
              oin.fock = fock_ri.data();
              oin.metric_double_commutator = state.metric_double_commutator.data();
              oin.metric_f12 = state.metric_f12.data();
              oin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
              oin.metric_f12_squared = state.metric_f12_squared.data();
              oin.raw_coulomb_j = state.raw_coulomb_by_occ[j_full].data();
              oin.raw_double_commutator_i = state.raw_double_commutator_by_occ[i_full].data();
              oin.raw_double_commutator_j = state.raw_double_commutator_by_occ[j_full].data();
              oin.raw_f12_i = state.raw_f12_by_occ[i_full].data();
              oin.raw_f12_j = state.raw_f12_by_occ[j_full].data();
              oin.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i_full].data();
              oin.raw_f12_over_coulomb_j = state.raw_f12_over_coulomb_by_occ[j_full].data();
              oin.raw_f12_squared_i = state.raw_f12_squared_by_occ[i_full].data();
              oin.raw_f12_squared_j = state.raw_f12_squared_by_occ[j_full].data();
              oin.select_i = select_i.data();
              oin.select_j = select_j.data();
              const auto oout = pair_aot::run_mp2_f12_offdiag_cpu(
                  n_occ_full, n_vir, n_cabs, n_aux, oin, pair_arena.data(), pair_arena.size(),
                  &dispatch_ccsd_pair_gemm);
              std::fill(bar_g.begin(), bar_g.end(), 0.0);
              for (std::size_t a = 0; a < n_vir; ++a) {
                for (std::size_t b = 0; b < n_vir; ++b) {
                  const double gab = oout.g[a * n_vir + b];
                  const double gba = oout.g[b * n_vir + a];
                  const double inv_g = oout.inverse_gap[a * n_vir + b];
                  bar_g[a * n_vir + b] = w_mp2_ij * (-2.0 * (4.0 * gab - 2.0 * gba) * inv_g);
                  const double bgap = w_mp2_ij * (2.0 * (2.0 * gab - gba) * gab * inv_g * inv_g);
                  triples_cot->bar_fock[(n_occ_full + a) * n_ri + (n_occ_full + a)] += bgap;
                  triples_cot->bar_fock[(n_occ_full + b) * n_ri + (n_occ_full + b)] += bgap;
                  triples_cot->bar_fock[i_full * n_ri + i_full] -= bgap;
                  triples_cot->bar_fock[j_full * n_ri + j_full] -= bgap;
                }
              }
              accum_bar_g_pair(i_full, j_full, bar_g, *triples_cot);

              pair_aot::mp2_f12_offdiag_vjp_Inputs ov_in{};
              ov_in.bar_pair_energy = &w_f12_ij;
              ov_in.exchange = oin.exchange;
              ov_in.fit_i = oin.fit_i;
              ov_in.fit_j = oin.fit_j;
              ov_in.fock = oin.fock;
              ov_in.metric_double_commutator = oin.metric_double_commutator;
              ov_in.metric_f12 = oin.metric_f12;
              ov_in.metric_f12_over_coulomb = oin.metric_f12_over_coulomb;
              ov_in.metric_f12_squared = oin.metric_f12_squared;
              ov_in.raw_coulomb_j = oin.raw_coulomb_j;
              ov_in.raw_double_commutator_i = oin.raw_double_commutator_i;
              ov_in.raw_double_commutator_j = oin.raw_double_commutator_j;
              ov_in.raw_f12_i = oin.raw_f12_i;
              ov_in.raw_f12_j = oin.raw_f12_j;
              ov_in.raw_f12_over_coulomb_i = oin.raw_f12_over_coulomb_i;
              ov_in.raw_f12_over_coulomb_j = oin.raw_f12_over_coulomb_j;
              ov_in.raw_f12_squared_i = oin.raw_f12_squared_i;
              ov_in.raw_f12_squared_j = oin.raw_f12_squared_j;
              ov_in.select_i = oin.select_i;
              ov_in.select_j = oin.select_j;
              const auto ovo = pair_aot::run_mp2_f12_offdiag_vjp_cpu(
                  n_occ_full, n_vir, n_cabs, n_aux, ov_in, pair_arena.data(), pair_arena.size(),
                  &dispatch_ccsd_pair_gemm);
              add_vec(triples_cot->bar_fock, ovo.bar_fock);
              add_vec(triples_cot->bar_exchange, ovo.bar_exchange);
              add_occ_slice(triples_cot->bar_fit_corr, i_full, ovo.bar_fit_i);
              add_occ_slice(triples_cot->bar_fit_corr, j_full, ovo.bar_fit_j);
              add_occ_slice(triples_cot->bar_raw_coul_corr, j_full, ovo.bar_raw_coulomb_j);
              add_occ_slice(triples_cot->bar_raw_f12, i_full, ovo.bar_raw_f12_i);
              add_occ_slice(triples_cot->bar_raw_f12, j_full, ovo.bar_raw_f12_j);
              add_occ_slice(triples_cot->bar_raw_f12_sq, i_full, ovo.bar_raw_f12_squared_i);
              add_occ_slice(triples_cot->bar_raw_f12_sq, j_full, ovo.bar_raw_f12_squared_j);
              add_occ_slice(triples_cot->bar_raw_f12_over_r, i_full,
                            ovo.bar_raw_f12_over_coulomb_i);
              add_occ_slice(triples_cot->bar_raw_f12_over_r, j_full,
                            ovo.bar_raw_f12_over_coulomb_j);
              add_occ_slice(triples_cot->bar_raw_comm, i_full, ovo.bar_raw_double_commutator_i);
              add_occ_slice(triples_cot->bar_raw_comm, j_full, ovo.bar_raw_double_commutator_j);
              add_vec(triples_cot->bar_metric_f12, ovo.bar_metric_f12);
              add_vec(triples_cot->bar_metric_f12_sq, ovo.bar_metric_f12_squared);
              add_vec(triples_cot->bar_metric_f12_over_r, ovo.bar_metric_f12_over_coulomb);
              add_vec(triples_cot->bar_metric_comm, ovo.bar_metric_double_commutator);
            }
          }
        }
      }
    }
  }

  // 7. Amplitude diagnostics & 16-slot telemetry buffer (#3528, #3530).
  double t1_diag = 0.0, d1_diag = 0.0, max_t1 = 0.0, max_t2 = 0.0;
  compute_rhf_amplitude_diagnostics(n_occ, n_vir, t1, t2, plan, t1_diag, d1_diag, max_t1, max_t2);

  MolecularDfCcsdF12Result res;
  res.is_unrestricted = false;
  res.hf_energy = state.hf_energy;
  res.cabs_singles_energy = options.enable_f12 ? cabs.energy : 0.0;
  res.mp2_ordinary_energy = mp2_energy;
  res.mp2_f12_correction_energy = options.enable_f12 ? mp2_f12_energy : 0.0;
  res.ccsd_conventional_corr_energy = e_cc_conv;
  res.ccsd_f12b_corr_energy = e_cc_f12b;
  res.delta_ccsd_f12b_energy = e_cc_f12b - e_mp2_ref;
  res.conventional_triples_energy = e_t_conv;
  res.triples_energy = e_triples;
  res.kohn_tf12_vir_coupling_energy = kohn_vir_energy;
  res.kohn_tf12_cabs_triples_energy = kohn_cabs_energy;
  res.kohn_tf12_truncation = std::move(kohn_truncation);
  if (!tplus_triples_occ_out.empty()) {
    res.tplus_mp2_occ = e_mp2_occ;
    res.tplus_f12_occ = options.enable_f12 ? e_f12_occ : std::vector<double>(n_occ, 0.0);
    res.tplus_triples_occ = std::move(tplus_triples_occ_out);
    res.tplus_scale_factors = std::move(tplus_scales_out);
  }
  res.total_energy =
      res.hf_energy + res.cabs_singles_energy + res.ccsd_f12b_corr_energy + res.triples_energy;
  res.n_occ = n_occ_full;
  res.n_vir = n_vir;
  res.n_occ_alpha = n_occ_full;
  res.n_occ_beta = n_occ_full;
  res.n_vir_alpha = n_vir;
  res.n_vir_beta = n_vir;
  res.n_frozen_core = n_frz;
  res.n_frozen_core_alpha = n_frz;
  res.n_frozen_core_beta = n_frz;
  res.n_cabs = n_cabs;
  res.n_aux = n_aux;
  res.n_obs_ao = state.n_obs_ao;
  res.ccsd_iterations = iters_done;
  res.final_residual_norm = final_res_norm;
  res.t1_diagnostic = t1_diag;
  res.d1_diagnostic = d1_diag;
  res.max_abs_t1 = max_t1;
  res.max_abs_t2 = max_t2;
  res.triples_telemetry.fill(0.0);
  res.triples_telemetry[10] =
      (compute_forces && effective_triples_model != F12TriplesModel::None) ? 1.0 : 0.0;
  res.triples_telemetry[12] = t1_diag;
  res.triples_telemetry[13] = d1_diag;
  res.triples_telemetry[14] = max_t1;
  res.triples_telemetry[15] = max_t2;
  res.mo_coefficients_obs = state.mo_coefficients_obs;
  res.obs_overlap = state.obs_overlap;
  res.homo_energy = state.homo_energy;
  res.lumo_energy = state.lumo_energy;
  res.stability_restarts = state.stability_restarts;
  res.internal_stability = state.internal_stability;
  res.external_stability = state.external_stability;
  res.frozen_occupied_indices = occ_space.frozen_indices;

  // 8. Analytic nuclear forces via F12b Lambda-equations, AOT ladder/V-tile pullbacks, and CPHF!
  if (compute_forces) {
    const std::size_t amp_dim = ov + oo * vv;
    std::vector<double> diag_precond(amp_dim, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        diag_precond[i * n_vir + a] = std::max(std::abs(eps_vir[a] - eps_occ[i]), 1.0e-2);
      }
    }
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double gap = eps_vir[a] + eps_vir[b] - eps_occ[i] - eps_occ[j];
            diag_precond[ov + (i * n_occ + j) * vv + a * n_vir + b] =
                std::max(std::abs(gap), 1.0e-2);
          }
        }
      }
    }

    const response::LinearResponseProblem lambda_problem(
        amp_dim, [&](std::span<const double> x, std::span<double> y) {
          rccsd_residual_vjp(final_cache, h_eff_mo, b_mo_act, t2, x.subspan(0, ov),
                             x.subspan(ov, oo * vv), max_aux_slice, y.subspan(0, ov),
                             y.subspan(ov, oo * vv), nullptr, nullptr, plan, total_work);
          if (options.enable_f12) {
            // Exact t1-transpose contribution from R2_f12 = ... - W_vo[i,j,a,k] t1[k,b] -
            // W_vo[j,i,b,k] t1[k,a] (#3588 Part 1.1b).
            const auto l2 = x.subspan(ov, oo * vv);
            for (std::size_t i = 0; i < n_occ; ++i) {
              for (std::size_t j = 0; j < n_occ; ++j) {
                for (std::size_t a = 0; a < n_vir; ++a) {
                  for (std::size_t b = 0; b < n_vir; ++b) {
                    const double lv = l2[(i * n_occ + j) * vv + a * n_vir + b];
                    if (lv == 0.0) continue;
                    for (std::size_t k = 0; k < n_occ; ++k) {
                      y[k * n_vir + b] -= lv * v_vo_sp[((i * n_occ + j) * n_vir + a) * n_occ + k];
                      y[k * n_vir + a] -= lv * v_vo_sp[((j * n_occ + i) * n_vir + b) * n_occ + k];
                    }
                  }
                }
              }
            }
          }
        });
    response::GmresOptions gmres_opts{};
    gmres_opts.relative_tolerance = 1.0e-12;
    gmres_opts.absolute_tolerance = 1.0e-14;
    gmres_opts.restart = std::min<std::size_t>(std::max<std::size_t>(amp_dim, 1), 64);
    gmres_opts.max_iterations = std::max<std::size_t>(256, 4 * amp_dim);
    const auto lambda_plan = response::prepare_response(lambda_problem, gmres_opts);

    // Helper: scatter active-space bar_b_mo_act into full-OBS cot.bar_b_mo_corr.
    auto scatter_bar_b_mo_act = [&](const std::vector<double>& bar_b_act,
                                    MolecularF12RiCotangents& cot) {
      for (std::size_t p = 0; p < n_aux; ++p) {
        const double* src_p = bar_b_act.data() + p * n_mo * n_mo;
        double* dst_p = cot.bar_b_mo_corr.data() + p * n_mo_full * n_mo_full;
        for (std::size_t r = 0; r < n_mo; ++r) {
          const std::size_t rf = act_to_full[r];
          for (std::size_t s = 0; s < n_mo; ++s) {
            dst_p[rf * n_mo_full + act_to_full[s]] += src_p[r * n_mo + s];
          }
        }
      }
    };

    // Helper: pull back active-space h_eff_mo cotangent into bar_fock and bar_b_mo_act.
    auto pullback_h_eff = [&](const std::vector<double>& bar_h, MolecularF12RiCotangents& cot,
                              std::vector<double>& bar_b_act) {
      for (std::size_t r = 0; r < n_mo; ++r) {
        const std::size_t rf = act_to_full[r];
        for (std::size_t s = 0; s < n_mo; ++s) {
          cot.bar_fock[rf * n_ri + act_to_full[s]] += bar_h[r * n_mo + s];
        }
      }
      for (std::size_t p = 0; p < n_aux; ++p) {
        const double* bp = b_mo_act.data() + p * n_mo * n_mo;
        double* bbp = bar_b_act.data() + p * n_mo * n_mo;
        double tr_oo = 0.0;
        for (std::size_t k = 0; k < n_occ; ++k) tr_oo += bp[k * n_mo + k];
        double dot_hb = 0.0;
        for (std::size_t pq = 0; pq < n_mo * n_mo; ++pq) {
          dot_hb += bar_h[pq] * bp[pq];
          bbp[pq] -= 2.0 * tr_oo * bar_h[pq];
        }
        for (std::size_t k = 0; k < n_occ; ++k) bbp[k * n_mo + k] -= 2.0 * dot_hb;
        for (std::size_t r = 0; r < n_mo; ++r) {
          for (std::size_t k = 0; k < n_occ; ++k) {
            double acc = 0.0;
            for (std::size_t s = 0; s < n_mo; ++s) acc += bar_h[r * n_mo + s] * bp[k * n_mo + s];
            bbp[r * n_mo + k] += acc;
          }
        }
        for (std::size_t k = 0; k < n_occ; ++k) {
          for (std::size_t s = 0; s < n_mo; ++s) {
            double acc = 0.0;
            for (std::size_t r = 0; r < n_mo; ++r) acc += bp[r * n_mo + k] * bar_h[r * n_mo + s];
            bbp[k * n_mo + s] += acc;
          }
        }
      }
    };

    // Helper: pull back bar_c_sp [oo, vv] into bar_fock + bar_fit_corr + bar_raw_f12 +
    // bar_metric_f12.
    auto pullback_c_sp = [&](const std::vector<double>& bar_c_sp, MolecularF12RiCotangents& cot) {
      if (!options.enable_f12) return;
      std::vector<double> f_vc(n_vir * n_cabs, 0.0);
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t x = 0; x < n_cabs; ++x) {
          f_vc[a * n_cabs + x] = fock_ri[(n_occ_full + a) * n_ri + (n_mo_full + x)];
        }
      }
      std::vector<double> bar_f_vc(n_vir * n_cabs, 0.0);
      auto pullback_pair_c = [&](std::size_t i_full, std::size_t j_full,
                                 const std::vector<double>& bar_c_dir) {
        const auto gem_vc = build_robust_df_pair_matrix(
            n_aux, n_ri, n_vir, n_occ_full, n_cabs, n_mo_full, state.fit_by_occ[i_full],
            state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[j_full],
            state.metric_f12, plan);
        const auto gem_cv = build_robust_df_pair_matrix(
            n_aux, n_ri, n_cabs, n_mo_full, n_vir, n_occ_full, state.fit_by_occ[i_full],
            state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[j_full],
            state.metric_f12, plan);
        std::vector<double> bar_gem_vc(n_vir * n_cabs, 0.0);
        std::vector<double> bar_gem_cv(n_cabs * n_vir, 0.0);
        // c_dir[a, b] = sum_x gem_vc[a, x] * f_vc[b, x] + sum_x f_vc[a, x] * gem_cv[x, b]
        tensor::cpu_gemm('N', 'N', n_vir, n_cabs, n_vir, bar_c_dir.data(), f_vc.data(),
                         bar_gem_vc.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('T', 'N', n_vir, n_cabs, n_vir, bar_c_dir.data(), gem_vc.data(),
                         bar_f_vc.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_cabs, n_vir, bar_c_dir.data(), gem_cv.data(),
                         bar_f_vc.data(), 1.0, 1.0, plan);
        tensor::cpu_gemm('T', 'N', n_cabs, n_vir, n_vir, f_vc.data(), bar_c_dir.data(),
                         bar_gem_cv.data(), 1.0, 0.0, plan);
        pullback_robust_df_pair_matrix(n_aux, n_occ_full, n_ri, i_full, j_full, n_vir, n_occ_full,
                                       n_cabs, n_mo_full, bar_gem_vc, state.fit_by_occ[i_full],
                                       state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full],
                                       state.raw_f12_by_occ[j_full], state.metric_f12,
                                       cot.bar_fit_corr, cot.bar_raw_f12, cot.bar_metric_f12, plan);
        pullback_robust_df_pair_matrix(n_aux, n_occ_full, n_ri, i_full, j_full, n_cabs, n_mo_full,
                                       n_vir, n_occ_full, bar_gem_cv, state.fit_by_occ[i_full],
                                       state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full],
                                       state.raw_f12_by_occ[j_full], state.metric_f12,
                                       cot.bar_fit_corr, cot.bar_raw_f12, cot.bar_metric_f12, plan);
      };
      for (std::size_t i = 0; i < n_occ; ++i) {
        std::vector<double> bcd(vv, 0.0);
        for (std::size_t ab = 0; ab < vv; ++ab) bcd[ab] = 0.5 * bar_c_sp[(i * n_occ + i) * vv + ab];
        pullback_pair_c(active_occ[i], active_occ[i], bcd);
        for (std::size_t j = i + 1; j < n_occ; ++j) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double sab = bar_c_sp[(i * n_occ + j) * vv + a * n_vir + b] +
                                 bar_c_sp[(j * n_occ + i) * vv + b * n_vir + a];
              const double sba = bar_c_sp[(i * n_occ + j) * vv + b * n_vir + a] +
                                 bar_c_sp[(j * n_occ + i) * vv + a * n_vir + b];
              bcd[a * n_vir + b] = 0.375 * sab + 0.125 * sba;
            }
          }
          pullback_pair_c(active_occ[i], active_occ[j], bcd);
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t x = 0; x < n_cabs; ++x) {
          cot.bar_fock[(n_occ_full + a) * n_ri + (n_mo_full + x)] += bar_f_vc[a * n_cabs + x];
        }
      }
    };

    // Helper: pull back bar_v_sp [oo, vv] and bar_v_vo_sp [oo, nv, no] via build-time AOT
    // cc_f12_v_tile_vjp (ZERO O(V^4)!).
    auto pullback_v_sp_and_vo = [&](const std::vector<double>& bar_v_sp,
                                    const std::vector<double>& bar_v_vo_sp,
                                    MolecularF12RiCotangents& cot) {
      if (!options.enable_f12) return;
      auto pullback_v_block = [&](const std::vector<double>& gem_obs,
                                  const std::vector<std::size_t>& left_idx,
                                  const std::vector<std::size_t>& right_idx,
                                  const std::vector<double>& bar_v_block,
                                  std::vector<double>& bar_gem_obs,
                                  std::vector<double>& bar_fg_obs) {
        const std::size_t nl = left_idx.size();
        const std::size_t nr = right_idx.size();
        for (std::size_t a0 = 0; a0 < nl; a0 += tile_v) {
          const std::size_t left = std::min(tile_v, nl - a0);
          std::vector<double> fit_left(n_aux * left * n_mo_full, 0.0);
          for (std::size_t p = 0; p < n_aux; ++p) {
            for (std::size_t al = 0; al < left; ++al) {
              std::copy_n(fit_coul_obs.data() + (p * n_mo_full + left_idx[a0 + al]) * n_mo_full,
                          n_mo_full, fit_left.data() + (p * left + al) * n_mo_full);
            }
          }
          for (std::size_t b0 = 0; b0 < nr; b0 += tile_v) {
            const std::size_t right = std::min(tile_v, nr - b0);
            std::vector<double> raw_right(n_aux * right * n_mo_full, 0.0);
            for (std::size_t p = 0; p < n_aux; ++p) {
              for (std::size_t bl = 0; bl < right; ++bl) {
                std::copy_n(raw_coul_obs.data() + (p * n_mo_full + right_idx[b0 + bl]) * n_mo_full,
                            n_mo_full, raw_right.data() + (p * right + bl) * n_mo_full);
              }
            }
            std::vector<double> bar_v_tile(left * right, 0.0);
            for (std::size_t al = 0; al < left; ++al) {
              for (std::size_t bl = 0; bl < right; ++bl) {
                bar_v_tile[al * right + bl] = bar_v_block[(a0 + al) * nr + (b0 + bl)];
              }
            }
            vtile_aot::cc_f12_v_tile_vjp_Inputs vin{};
            vin.bar_v = bar_v_tile.data();
            vin.fit_left = fit_left.data();
            vin.geminal_obs = gem_obs.data();
            vin.raw_coulomb_right = raw_right.data();
            const auto vout = vtile_aot::run_cc_f12_v_tile_vjp_cpu(
                n_mo_full, n_aux, left, right, vin, vtile_arena.data(), vtile_arena.size(),
                &dispatch_ccsd_gemm);
            total_work +=
                vtile_aot::cc_f12_v_tile_vjp_contraction_work(n_mo_full, n_aux, left, right);
            for (std::size_t p = 0; p < n_aux; ++p) {
              for (std::size_t al = 0; al < left; ++al) {
                double* dst =
                    cot.bar_fit_coul_obs.data() + (p * n_mo_full + left_idx[a0 + al]) * n_mo_full;
                const double* src = vout.bar_fit_left + (p * left + al) * n_mo_full;
                for (std::size_t q = 0; q < n_mo_full; ++q) dst[q] += src[q];
              }
              for (std::size_t bl = 0; bl < right; ++bl) {
                double* dst =
                    cot.bar_raw_coul_obs.data() + (p * n_mo_full + right_idx[b0 + bl]) * n_mo_full;
                const double* src = vout.bar_raw_coulomb_right + (p * right + bl) * n_mo_full;
                for (std::size_t q = 0; q < n_mo_full; ++q) dst[q] += src[q];
              }
            }
            for (std::size_t k = 0; k < n_mo_full * n_mo_full; ++k) {
              bar_gem_obs[k] += vout.bar_geminal_obs[k];
            }
            for (std::size_t al = 0; al < left; ++al) {
              for (std::size_t bl = 0; bl < right; ++bl) {
                bar_fg_obs[left_idx[a0 + al] * n_mo_full + right_idx[b0 + bl]] +=
                    vout.bar_geminal_coulomb[al * right + bl];
              }
            }
          }
        }
      };

      for (std::size_t i = 0; i < n_occ; ++i) {
        const std::size_t i_full = active_occ[i];
        {
          const auto gem_obs = build_robust_df_pair_matrix(
              n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
              state.fit_by_occ[i_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[i_full],
              state.metric_f12, plan);
          std::vector<double> bar_gem_obs(n_mo_full * n_mo_full, 0.0);
          std::vector<double> bar_fg_obs(n_mo_full * n_mo_full, 0.0);
          std::vector<double> bvp(vv, 0.0);
          for (std::size_t ab = 0; ab < vv; ++ab) {
            bvp[ab] = 0.5 * bar_v_sp[(i * n_occ + i) * vv + ab];
          }
          pullback_v_block(gem_obs, vir_full, vir_full, bvp, bar_gem_obs, bar_fg_obs);
          std::vector<double> bvo(n_vir * n_occ, 0.0);
          for (std::size_t ak = 0; ak < n_vir * n_occ; ++ak) {
            bvo[ak] = 0.5 * bar_v_vo_sp[(i * n_occ + i) * (n_vir * n_occ) + ak];
          }
          pullback_v_block(gem_obs, vir_full, active_occ, bvo, bar_gem_obs, bar_fg_obs);
          pullback_robust_df_pair_matrix(
              n_aux, n_occ_full, n_ri, i_full, i_full, n_mo_full, 0, n_mo_full, 0, bar_gem_obs,
              state.fit_by_occ[i_full], state.fit_by_occ[i_full], state.raw_f12_by_occ[i_full],
              state.raw_f12_by_occ[i_full], state.metric_f12, cot.bar_fit_corr, cot.bar_raw_f12,
              cot.bar_metric_f12, plan);
          pullback_robust_df_pair_matrix(
              n_aux, n_occ_full, n_ri, i_full, i_full, n_mo_full, 0, n_mo_full, 0, bar_fg_obs,
              state.fit_by_occ[i_full], state.fit_by_occ[i_full],
              state.raw_f12_over_coulomb_by_occ[i_full], state.raw_f12_over_coulomb_by_occ[i_full],
              state.metric_f12_over_coulomb, cot.bar_fit_corr, cot.bar_raw_f12_over_r,
              cot.bar_metric_f12_over_r, plan);
        }
        for (std::size_t j = i + 1; j < n_occ; ++j) {
          const std::size_t j_full = active_occ[j];
          const auto gem_obs = build_robust_df_pair_matrix(
              n_aux, n_ri, n_mo_full, 0, n_mo_full, 0, state.fit_by_occ[i_full],
              state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full], state.raw_f12_by_occ[j_full],
              state.metric_f12, plan);
          std::vector<double> bar_gem_obs(n_mo_full * n_mo_full, 0.0);
          std::vector<double> bar_fg_obs(n_mo_full * n_mo_full, 0.0);
          std::vector<double> bvp(vv, 0.0);
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double sab = bar_v_sp[(i * n_occ + j) * vv + a * n_vir + b] +
                                 bar_v_sp[(j * n_occ + i) * vv + b * n_vir + a];
              const double sba = bar_v_sp[(i * n_occ + j) * vv + b * n_vir + a] +
                                 bar_v_sp[(j * n_occ + i) * vv + a * n_vir + b];
              bvp[a * n_vir + b] = 0.375 * sab + 0.125 * sba;
            }
          }
          pullback_v_block(gem_obs, vir_full, vir_full, bvp, bar_gem_obs, bar_fg_obs);
          std::vector<double> bvo(n_vir * n_occ, 0.0);
          std::vector<double> bov(n_occ * n_vir, 0.0);
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t k = 0; k < n_occ; ++k) {
              const double w_ij = bar_v_vo_sp[((i * n_occ + j) * n_vir + a) * n_occ + k];
              const double w_ji = bar_v_vo_sp[((j * n_occ + i) * n_vir + a) * n_occ + k];
              bvo[a * n_occ + k] = 0.375 * w_ij + 0.125 * w_ji;
              bov[k * n_vir + a] = 0.125 * w_ij + 0.375 * w_ji;
            }
          }
          pullback_v_block(gem_obs, vir_full, active_occ, bvo, bar_gem_obs, bar_fg_obs);
          pullback_v_block(gem_obs, active_occ, vir_full, bov, bar_gem_obs, bar_fg_obs);
          pullback_robust_df_pair_matrix(
              n_aux, n_occ_full, n_ri, i_full, j_full, n_mo_full, 0, n_mo_full, 0, bar_gem_obs,
              state.fit_by_occ[i_full], state.fit_by_occ[j_full], state.raw_f12_by_occ[i_full],
              state.raw_f12_by_occ[j_full], state.metric_f12, cot.bar_fit_corr, cot.bar_raw_f12,
              cot.bar_metric_f12, plan);
          pullback_robust_df_pair_matrix(
              n_aux, n_occ_full, n_ri, i_full, j_full, n_mo_full, 0, n_mo_full, 0, bar_fg_obs,
              state.fit_by_occ[i_full], state.fit_by_occ[j_full],
              state.raw_f12_over_coulomb_by_occ[i_full], state.raw_f12_over_coulomb_by_occ[j_full],
              state.metric_f12_over_coulomb, cot.bar_fit_corr, cot.bar_raw_f12_over_r,
              cot.bar_metric_f12_over_r, plan);
        }
      }
    };

    // Helper: accumulate lambda * d(R1_f12, R2_f12)/d(v_vo_sp) into bar_v_vo_sp.
    auto accum_lambda_v_vo_sp = [&](std::span<const double> l1, std::span<const double> l2,
                                    std::vector<double>& bar_v_vo) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double l1_ia = l1[i * n_vir + a];
          for (std::size_t j = 0; j < n_occ; ++j) {
            bar_v_vo[((i * n_occ + j) * n_vir + a) * n_occ + j] += 2.0 * l1_ia;
            bar_v_vo[((j * n_occ + i) * n_vir + a) * n_occ + j] -= l1_ia;
          }
        }
      }
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              const double lv = l2[(i * n_occ + j) * vv + a * n_vir + b];
              if (lv == 0.0) continue;
              for (std::size_t k = 0; k < n_occ; ++k) {
                bar_v_vo[((i * n_occ + j) * n_vir + a) * n_occ + k] -= lv * t1[k * n_vir + b];
                bar_v_vo[((j * n_occ + i) * n_vir + b) * n_occ + k] -= lv * t1[k * n_vir + a];
              }
            }
          }
        }
      }
    };

    // 8a. Solve CCSD-F12b Lambda-equations: A^T lambda_cc = -grad_t_cc.
    std::vector<double> rhs_cc(amp_dim, 0.0);
    for (std::size_t k = 0; k < ov; ++k) rhs_cc[k] = -grad_t1_cc[k];
    for (std::size_t k = 0; k < oo * vv; ++k) rhs_cc[ov + k] = -grad_t2_cc[k];
    const auto lam_cc_res =
        response::solve_response(lambda_plan, lambda_problem, rhs_cc, {}, diag_precond);
    if (!lam_cc_res.converged()) {
      throw std::runtime_error(
          std::string("closed-shell CCSD-F12b Lambda solver did not converge: ") +
          response::gmres_status_name(lam_cc_res.status));
    }
    std::vector<double> lam_cc(lam_cc_res.solution.begin(), lam_cc_res.solution.end());

    // One-shot parameter pullback for delta_ccsd_f12b.
    std::vector<double> dummy_t1(ov, 0.0), dummy_t2(oo * vv, 0.0);
    std::vector<double> bar_h_eff_cc(n_mo * n_mo, 0.0);
    std::vector<double> bar_b_act_cc(n_aux * n_mo * n_mo, 0.0);
    rccsd_residual_vjp(final_cache, h_eff_mo, b_mo_act, t2,
                       std::span<const double>(lam_cc).subspan(0, ov),
                       std::span<const double>(lam_cc).subspan(ov, oo * vv), max_aux_slice,
                       dummy_t1, dummy_t2, &bar_h_eff_cc, &bar_b_act_cc, plan, total_work);
    pullback_h_eff(bar_h_eff_cc, *delta_cc_cot, bar_b_act_cc);
    scatter_bar_b_mo_act(bar_b_act_cc, *delta_cc_cot);
    // Add direct bar_ovov_cc -> delta_cc_cot->bar_b_mo_corr.
    {
      std::vector<double> sym_ovov(ov * ov, 0.0);
      for (std::size_t p = 0; p < ov; ++p) {
        for (std::size_t q = 0; q < ov; ++q) {
          sym_ovov[p * ov + q] = bar_ovov_cc[p * ov + q] + bar_ovov_cc[q * ov + p];
        }
      }
      std::vector<double> bar_b_ov_cc(n_aux * ov, 0.0);
      tensor::cpu_gemm('N', 'N', n_aux, ov, ov, b_ov.data(), sym_ovov.data(), bar_b_ov_cc.data(),
                       1.0, 0.0, plan);
      for (std::size_t p = 0; p < n_aux; ++p) {
        double* dst = delta_cc_cot->bar_b_mo_corr.data() + p * n_mo_full * n_mo_full;
        for (std::size_t i = 0; i < n_occ; ++i) {
          const std::size_t i_f = active_occ[i];
          for (std::size_t a = 0; a < n_vir; ++a) {
            dst[i_f * n_mo_full + (n_occ_full + a)] += bar_b_ov_cc[(p * n_occ + i) * n_vir + a];
          }
        }
      }
    }
    if (options.enable_f12) {
      for (std::size_t k = 0; k < oo * vv; ++k) {
        bar_c_sp_cc[k] += lam_cc[ov + k];
        bar_v_sp_cc[k] += lam_cc[ov + k];
      }
      accum_lambda_v_vo_sp(std::span<const double>(lam_cc).subspan(0, ov),
                           std::span<const double>(lam_cc).subspan(ov, oo * vv), bar_v_vo_sp_cc);
      pullback_c_sp(bar_c_sp_cc, *delta_cc_cot);
      pullback_v_sp_and_vo(bar_v_sp_cc, bar_v_vo_sp_cc, *delta_cc_cot);
    }

    // 8b. Solve (T)/(T+) Lambda-equations if triples requested: A^T lambda_t = -grad_t_t.
    if (effective_triples_model == F12TriplesModel::ConventionalT ||
        effective_triples_model == F12TriplesModel::TPlus) {
      std::vector<double> rhs_t(amp_dim, 0.0);
      for (std::size_t k = 0; k < ov; ++k) rhs_t[k] = -grad_t1_t[k];
      for (std::size_t k = 0; k < oo * vv; ++k) rhs_t[ov + k] = -grad_t2_t[k];
      const auto lam_t_res =
          response::solve_response(lambda_plan, lambda_problem, rhs_t, {}, diag_precond);
      if (!lam_t_res.converged()) {
        throw std::runtime_error(
            std::string("closed-shell (T)/(T+) Lambda solver did not converge: ") +
            response::gmres_status_name(lam_t_res.status));
      }
      std::vector<double> lam_t(lam_t_res.solution.begin(), lam_t_res.solution.end());
      std::vector<double> bar_h_eff_t(n_mo * n_mo, 0.0);
      std::vector<double> bar_b_act_t(n_aux * n_mo * n_mo, 0.0);
      rccsd_residual_vjp(final_cache, h_eff_mo, b_mo_act, t2,
                         std::span<const double>(lam_t).subspan(0, ov),
                         std::span<const double>(lam_t).subspan(ov, oo * vv), max_aux_slice,
                         dummy_t1, dummy_t2, &bar_h_eff_t, &bar_b_act_t, plan, total_work);
      pullback_h_eff(bar_h_eff_t, *triples_cot, bar_b_act_t);
      scatter_bar_b_mo_act(bar_b_act_t, *triples_cot);
      if (options.enable_f12) {
        std::vector<double> bar_c_sp_t(lam_t.begin() + static_cast<std::ptrdiff_t>(ov),
                                       lam_t.end());
        std::vector<double> bar_v_sp_t = bar_c_sp_t;
        std::vector<double> bar_v_vo_sp_t(oo * n_vir * n_occ, 0.0);
        accum_lambda_v_vo_sp(std::span<const double>(lam_t).subspan(0, ov),
                             std::span<const double>(lam_t).subspan(ov, oo * vv), bar_v_vo_sp_t);
        pullback_c_sp(bar_c_sp_t, *triples_cot);
        pullback_v_sp_and_vo(bar_v_sp_t, bar_v_vo_sp_t, *triples_cot);
      }
    }

    // 8c. Pull back each component to exact Cartesian forces (-dE/dR).
    const std::size_t ncoord = session.ncoord();
    res.hf_forces = session.hf_forces();
    if (options.enable_f12) {
      MolecularF12RiCotangents cabs_cot(n_occ_full, n_ri, n_aux);
      cabs_cot.bar_fock = cabs.bar_fock;
      res.cabs_singles_forces = session.pullback_forces(cabs_cot, total_work);
      res.mp2_f12_correction_forces = session.pullback_forces(*mp2_f12_cot, total_work);
    } else {
      res.cabs_singles_forces.assign(ncoord, 0.0);
      res.mp2_f12_correction_forces.assign(ncoord, 0.0);
    }
    res.mp2_ordinary_forces = session.pullback_forces(*mp2_ord_cot, total_work);
    res.delta_ccsd_f12b_forces = session.pullback_forces(*delta_cc_cot, total_work);
    if (triples_cot.has_value()) {
      res.triples_forces = session.pullback_forces(*triples_cot, total_work);
    } else {
      res.triples_forces.assign(ncoord, 0.0);
    }
    res.total_forces.assign(ncoord, 0.0);
    for (std::size_t c = 0; c < ncoord; ++c) {
      res.total_forces[c] = res.hf_forces[c] + res.cabs_singles_forces[c] +
                            res.mp2_ordinary_forces[c] + res.mp2_f12_correction_forces[c] +
                            res.delta_ccsd_f12b_forces[c] + res.triples_forces[c];
    }
  }

  res.contraction_work = total_work;
  return res;
}

}  // namespace generativeqc::f12
