#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "f12/generated_f12_cabs_singles_cpu.hpp"
#include "f12/generated_f12_ccsd_v_tile_cpu.hpp"
#include "f12/generated_f12_mp2_opp_spin_cpu.hpp"
#include "f12/generated_f12_mp2_same_spin_cpu.hpp"
#include "f12/generated_f12_ucc_df_ladder_cpu.hpp"
#include "posthf/f12_ccsd.hpp"
#include "posthf/f12_corrections.hpp"
#include "posthf/f12_molecular.hpp"
#include "posthf/f12_runtime.hpp"
#include "response/linear_problem.hpp"
#include "response/native_gmres.hpp"
#include "response/solve.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12 {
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

thread_local const tensor::CpuLinalgPlan* g_uccsd_linalg_plan = nullptr;
thread_local bool g_uccsd_use_compensated_pair_gemm = false;

class ScopedUccsdLinalgPlan {
 public:
  explicit ScopedUccsdLinalgPlan(const tensor::CpuLinalgPlan& plan,
                                 bool use_compensated_pair_gemm = false) noexcept
      : previous_(g_uccsd_linalg_plan), previous_compensated_(g_uccsd_use_compensated_pair_gemm) {
    g_uccsd_linalg_plan = &plan;
    g_uccsd_use_compensated_pair_gemm = use_compensated_pair_gemm;
  }
  ~ScopedUccsdLinalgPlan() noexcept {
    g_uccsd_linalg_plan = previous_;
    g_uccsd_use_compensated_pair_gemm = previous_compensated_;
  }
  void set_compensated_pair_gemm(bool enable) noexcept {
    g_uccsd_use_compensated_pair_gemm = enable;
  }
  ScopedUccsdLinalgPlan(const ScopedUccsdLinalgPlan&) = delete;
  ScopedUccsdLinalgPlan& operator=(const ScopedUccsdLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
  bool previous_compensated_;
};

void dispatch_uccsd_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                         double alpha, const double* a, std::size_t lda, const double* b,
                         std::size_t ldb, double beta, double* c, std::size_t ldc) {
  const std::size_t expected_lda = trans_a ? m : k;
  const std::size_t expected_ldb = trans_b ? k : n;
  if (lda == expected_lda && ldb == expected_ldb && ldc == n) {
    const tensor::CpuLinalgPlan default_plan{};
    const tensor::CpuLinalgPlan& plan =
        g_uccsd_linalg_plan != nullptr ? *g_uccsd_linalg_plan : default_plan;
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

void dispatch_uccsd_pair_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                              std::size_t k, double alpha, const double* a, std::size_t lda,
                              const double* b, std::size_t ldb, double beta, double* c,
                              std::size_t ldc) {
  if (!g_uccsd_use_compensated_pair_gemm) {
    dispatch_uccsd_gemm(trans_a, trans_b, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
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

bool solve_linear_system_uhf(std::vector<double> a, std::vector<double>& b, std::size_t n) {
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
      for (std::size_t j = col; j < n; ++j) std::swap(a[col * n + j], a[pivot * n + j]);
      std::swap(b[col], b[pivot]);
    }
    const double diag = a[col * n + col];
    for (std::size_t row = col + 1; row < n; ++row) {
      const double factor = a[row * n + col] / diag;
      a[row * n + col] = 0.0;
      for (std::size_t j = col + 1; j < n; ++j) a[row * n + j] -= factor * a[col * n + j];
      b[row] -= factor * b[col];
    }
  }
  for (std::size_t row = n; row-- > 0;) {
    double sum = b[row];
    for (std::size_t j = row + 1; j < n; ++j) sum -= a[row * n + j] * b[j];
    b[row] = sum / a[row * n + row];
    if (!std::isfinite(b[row])) return false;
  }
  return true;
}

// Evaluate Dunlap robust DF two-electron integral matrix M[p, q] = <p_left q_right | op | i j>
// across arbitrary (possibly opposite-spin) left/right RI slices.
std::vector<double> build_robust_df_pair_matrix_uhf(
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
  for (std::size_t k = 0; k < n_aux * n_cols; ++k) mf_j[k] = raw_j_sub[k] - mf_j[k];
  std::vector<double> out(n_rows * n_cols, 0.0);
  tensor::cpu_gemm('T', 'N', n_rows, n_cols, n_aux, fit_i_sub.data(), mf_j.data(), out.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', n_rows, n_cols, n_aux, raw_i_sub.data(), fit_j_sub.data(), out.data(),
                   1.0, 1.0, plan);
  return out;
}

// Exact reverse-mode VJP of build_robust_df_pair_matrix_uhf across possibly distinct left/right
// spin channels (alpha/alpha, beta/beta, or alpha/beta).
void pullback_robust_df_pair_matrix_uhf(
    std::size_t n_aux, std::size_t n_occ_left, std::size_t n_occ_right, std::size_t n_ri,
    std::size_t i_occ, std::size_t j_occ, std::size_t n_rows, std::size_t row_off,
    std::size_t n_cols, std::size_t col_off, const std::vector<double>& bar_m,
    const std::vector<double>& fit_i, const std::vector<double>& fit_j,
    const std::vector<double>& raw_op_i, const std::vector<double>& raw_op_j,
    const std::vector<double>& metric_op, std::vector<double>& bar_fit_left,
    std::vector<double>& bar_fit_right, std::vector<double>& bar_raw_left,
    std::vector<double>& bar_raw_right, std::vector<double>& bar_metric_op,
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
  for (std::size_t k = 0; k < n_aux * n_cols; ++k) mf_j[k] = raw_j_sub[k] - mf_j[k];

  std::vector<double> u_mat(n_aux * n_cols, 0.0);
  tensor::cpu_gemm('N', 'N', n_aux, n_cols, n_rows, fit_i_sub.data(), bar_m.data(), u_mat.data(),
                   1.0, 0.0, plan);
  std::vector<double> bar_fi(n_aux * n_rows, 0.0);
  tensor::cpu_gemm('N', 'T', n_aux, n_rows, n_cols, mf_j.data(), bar_m.data(), bar_fi.data(), 1.0,
                   0.0, plan);
  std::vector<double> bar_ri(n_aux * n_rows, 0.0);
  tensor::cpu_gemm('N', 'T', n_aux, n_rows, n_cols, fit_j_sub.data(), bar_m.data(), bar_ri.data(),
                   1.0, 0.0, plan);
  std::vector<double> bar_fj(n_aux * n_cols, 0.0);
  tensor::cpu_gemm('N', 'N', n_aux, n_cols, n_rows, raw_i_sub.data(), bar_m.data(), bar_fj.data(),
                   1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', n_aux, n_cols, n_aux, metric_op.data(), u_mat.data(), bar_fj.data(),
                   -1.0, 1.0, plan);
  tensor::cpu_gemm('N', 'T', n_aux, n_aux, n_cols, u_mat.data(), fit_j_sub.data(),
                   bar_metric_op.data(), -1.0, 1.0, plan);

  for (std::size_t a = 0; a < n_aux; ++a) {
    double* dst_fi = bar_fit_left.data() + (a * n_occ_left + i_occ) * n_ri + row_off;
    double* dst_ri = bar_raw_left.data() + (a * n_occ_left + i_occ) * n_ri + row_off;
    for (std::size_t r = 0; r < n_rows; ++r) {
      dst_fi[r] += bar_fi[a * n_rows + r];
      dst_ri[r] += bar_ri[a * n_rows + r];
    }
    double* dst_fj = bar_fit_right.data() + (a * n_occ_right + j_occ) * n_ri + col_off;
    double* dst_rj = bar_raw_right.data() + (a * n_occ_right + j_occ) * n_ri + col_off;
    for (std::size_t c = 0; c < n_cols; ++c) {
      dst_fj[c] += bar_fj[a * n_cols + c];
      dst_rj[c] += u_mat[a * n_cols + c];
    }
  }
}

// Apply opposite-spin fixed-cusp dressing: 3/8 * M + 1/8 * S_ab * M^T * S_ab ([n_ri, n_ri]).
std::vector<double> dress_opp_spin_ri(std::size_t n_ri, const std::vector<double>& mat,
                                      const std::vector<double>& s_ab,
                                      const tensor::CpuLinalgPlan& plan) {
  std::vector<double> tmp(n_ri * n_ri, 0.0);
  tensor::cpu_gemm('N', 'T', n_ri, n_ri, n_ri, s_ab.data(), mat.data(), tmp.data(), 1.0, 0.0, plan);
  std::vector<double> swapped(n_ri * n_ri, 0.0);
  tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, tmp.data(), s_ab.data(), swapped.data(), 1.0, 0.0,
                   plan);
  std::vector<double> out(n_ri * n_ri, 0.0);
  for (std::size_t k = 0; k < n_ri * n_ri; ++k) out[k] = 0.375 * mat[k] + 0.125 * swapped[k];
  return out;
}

// Exact reverse-mode VJP of dress_opp_spin_ri: returns bar_mat and accumulates into bar_s_ab.
std::vector<double> pullback_dress_opp_spin_ri(std::size_t n_ri, const std::vector<double>& bar_out,
                                               const std::vector<double>& mat,
                                               const std::vector<double>& s_ab,
                                               std::vector<double>& bar_s_ab,
                                               const tensor::CpuLinalgPlan& plan) {
  std::vector<double> tmp(n_ri * n_ri, 0.0);
  tensor::cpu_gemm('N', 'T', n_ri, n_ri, n_ri, s_ab.data(), mat.data(), tmp.data(), 1.0, 0.0, plan);
  std::vector<double> bar_swapped(n_ri * n_ri, 0.0);
  for (std::size_t k = 0; k < n_ri * n_ri; ++k) bar_swapped[k] = 0.125 * bar_out[k];
  // swapped = tmp * s_ab -> bar_tmp = bar_swapped * s_ab^T, bar_s_ab += tmp^T * bar_swapped.
  std::vector<double> bar_tmp(n_ri * n_ri, 0.0);
  tensor::cpu_gemm('N', 'T', n_ri, n_ri, n_ri, bar_swapped.data(), s_ab.data(), bar_tmp.data(), 1.0,
                   0.0, plan);
  tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri, tmp.data(), bar_swapped.data(), bar_s_ab.data(), 1.0,
                   1.0, plan);
  // tmp = s_ab * mat^T -> bar_s_ab += bar_tmp * mat, bar_mat += bar_tmp^T * s_ab.
  tensor::cpu_gemm('N', 'N', n_ri, n_ri, n_ri, bar_tmp.data(), mat.data(), bar_s_ab.data(), 1.0,
                   1.0, plan);
  std::vector<double> bar_mat(n_ri * n_ri, 0.0);
  for (std::size_t k = 0; k < n_ri * n_ri; ++k) bar_mat[k] = 0.375 * bar_out[k];
  tensor::cpu_gemm('T', 'N', n_ri, n_ri, n_ri, bar_tmp.data(), s_ab.data(), bar_mat.data(), 1.0,
                   1.0, plan);
  return bar_mat;
}

// Compute Lee-Taylor UHF T1, Janssen-Nielsen D1, max|t1|, max|t2|.
void compute_uhf_amplitude_diagnostics(std::size_t oa, std::size_t ob, std::size_t va,
                                       std::size_t vb, const std::vector<double>& t1a,
                                       const std::vector<double>& t1b,
                                       const std::vector<double>& t2aa,
                                       const std::vector<double>& t2ab,
                                       const std::vector<double>& t2bb,
                                       const tensor::CpuLinalgPlan& plan, double& t1_diag,
                                       double& d1_diag, double& max_t1, double& max_t2) {
  double frob_sq = 0.0;
  max_t1 = 0.0;
  for (double v : t1a) {
    frob_sq += v * v;
    max_t1 = std::max(max_t1, std::abs(v));
  }
  for (double v : t1b) {
    frob_sq += v * v;
    max_t1 = std::max(max_t1, std::abs(v));
  }
  const std::size_t n_elec = oa + ob;
  t1_diag = n_elec > 0 ? std::sqrt(frob_sq / static_cast<double>(n_elec)) : 0.0;
  max_t2 = 0.0;
  for (double v : t2aa) max_t2 = std::max(max_t2, std::abs(v));
  for (double v : t2ab) max_t2 = std::max(max_t2, std::abs(v));
  for (double v : t2bb) max_t2 = std::max(max_t2, std::abs(v));

  auto spectral_norm = [&](std::size_t o, std::size_t v, const std::vector<double>& t1) -> double {
    if (o == 0 || v == 0) return 0.0;
    std::vector<double> gram(o * o, 0.0);
    tensor::cpu_gemm('N', 'T', o, o, v, t1.data(), t1.data(), gram.data(), 1.0, 0.0, plan);
    for (std::size_t i = 0; i < o; ++i) {
      for (std::size_t j = i + 1; j < o; ++j) {
        const double sym = 0.5 * (gram[i * o + j] + gram[j * o + i]);
        gram[i * o + j] = sym;
        gram[j * o + i] = sym;
      }
    }
    const auto eig = tensor::cpu_symmetric_eigen(std::move(gram), o, plan);
    double max_ev = 0.0;
    for (double ev : eig.values) max_ev = std::max(max_ev, ev);
    return std::sqrt(max_ev);
  };
  d1_diag = std::max(spectral_norm(oa, va, t1a), spectral_norm(ob, vb, t1b));
}

// Canonical antisymmetrized spin-orbital physicists' ERI blocks built from DF factors B_a, B_b
// (ZERO O(V^4) allocation: gvvvv is never formed; the 4-virtual ladder streams via AOT tiles).
struct UccsdIntegrals {
  std::size_t oa{0}, ob{0}, va{0}, vb{0}, oa_full{0}, ob_full{0}, n_mo{0}, n_aux{0};
  std::vector<std::size_t> active_occ_a, active_occ_b;
  // Subblocks of B_mo [n_aux, n_mo, n_mo].
  std::vector<double> ba_oo, ba_ov, ba_vv;
  std::vector<double> bb_oo, bb_ov, bb_vv;
  // Spin-blocked Fock matrices in OBS MO basis.
  std::vector<double> foo_a, fov_a, fvv_a;
  std::vector<double> foo_b, fov_b, fvv_b;
  // Antisymmetrized physicists' integrals <pq||rs> = (pr|qs) - (ps|qr).
  std::vector<double> goooo_aa, goooo_bb, goooo_ab;            // [o,o,o,o]
  std::vector<double> gooov_aa, gooov_bb, gooov_ab, gooov_ba;  // [o,o,o,v]
  std::vector<double> goovv_aa, goovv_bb, goovv_ab;            // [o,o,v,v]
  std::vector<double> govov_aa, govov_bb, govov_ab, govov_ba;  // [o,v,o,v]
  std::vector<double> govvv_aa, govvv_bb, govvv_ab, govvv_ba;  // [o,v,v,v]
};

UccsdIntegrals build_uccsd_integrals(
    const std::vector<std::size_t>& active_occ_a, const std::vector<std::size_t>& active_occ_b,
    std::size_t oa_full, std::size_t ob_full, std::size_t va, std::size_t vb, std::size_t n_aux,
    std::size_t n_ri, const std::vector<double>& fock_ri_a, const std::vector<double>& fock_ri_b,
    const std::vector<double>& b_mo_a, const std::vector<double>& b_mo_b,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t oa = active_occ_a.size();
  const std::size_t ob = active_occ_b.size();
  const std::size_t n_mo = oa_full + va;
  UccsdIntegrals g;
  g.oa = oa;
  g.ob = ob;
  g.va = va;
  g.vb = vb;
  g.oa_full = oa_full;
  g.ob_full = ob_full;
  g.n_mo = n_mo;
  g.n_aux = n_aux;
  g.active_occ_a = active_occ_a;
  g.active_occ_b = active_occ_b;

  g.foo_a.assign(oa * oa, 0.0);
  g.fov_a.assign(oa * va, 0.0);
  g.fvv_a.assign(va * va, 0.0);
  for (std::size_t i = 0; i < oa; ++i) {
    const std::size_t ifull = active_occ_a[i];
    for (std::size_t j = 0; j < oa; ++j) {
      g.foo_a[i * oa + j] = fock_ri_a[ifull * n_ri + active_occ_a[j]];
    }
    for (std::size_t a = 0; a < va; ++a) {
      g.fov_a[i * va + a] = fock_ri_a[ifull * n_ri + (oa_full + a)];
    }
  }
  for (std::size_t a = 0; a < va; ++a) {
    for (std::size_t b = 0; b < va; ++b) {
      g.fvv_a[a * va + b] = fock_ri_a[(oa_full + a) * n_ri + (oa_full + b)];
    }
  }
  g.foo_b.assign(ob * ob, 0.0);
  g.fov_b.assign(ob * vb, 0.0);
  g.fvv_b.assign(vb * vb, 0.0);
  for (std::size_t i = 0; i < ob; ++i) {
    const std::size_t ifull = active_occ_b[i];
    for (std::size_t j = 0; j < ob; ++j) {
      g.foo_b[i * ob + j] = fock_ri_b[ifull * n_ri + active_occ_b[j]];
    }
    for (std::size_t a = 0; a < vb; ++a) {
      g.fov_b[i * vb + a] = fock_ri_b[ifull * n_ri + (ob_full + a)];
    }
  }
  for (std::size_t a = 0; a < vb; ++a) {
    for (std::size_t b = 0; b < vb; ++b) {
      g.fvv_b[a * vb + b] = fock_ri_b[(ob_full + a) * n_ri + (ob_full + b)];
    }
  }

  g.ba_oo.assign(n_aux * oa * oa, 0.0);
  g.ba_ov.assign(n_aux * oa * va, 0.0);
  g.ba_vv.assign(n_aux * va * va, 0.0);
  g.bb_oo.assign(n_aux * ob * ob, 0.0);
  g.bb_ov.assign(n_aux * ob * vb, 0.0);
  g.bb_vv.assign(n_aux * vb * vb, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* pa = b_mo_a.data() + p * n_mo * n_mo;
    const double* pb = b_mo_b.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < oa; ++i) {
      const std::size_t ifull = active_occ_a[i];
      for (std::size_t j = 0; j < oa; ++j) {
        g.ba_oo[(p * oa + i) * oa + j] = pa[ifull * n_mo + active_occ_a[j]];
      }
      std::copy_n(pa + ifull * n_mo + oa_full, va, g.ba_ov.data() + (p * oa + i) * va);
    }
    for (std::size_t a = 0; a < va; ++a) {
      std::copy_n(pa + (oa_full + a) * n_mo + oa_full, va, g.ba_vv.data() + (p * va + a) * va);
    }
    for (std::size_t i = 0; i < ob; ++i) {
      const std::size_t ifull = active_occ_b[i];
      for (std::size_t j = 0; j < ob; ++j) {
        g.bb_oo[(p * ob + i) * ob + j] = pb[ifull * n_mo + active_occ_b[j]];
      }
      std::copy_n(pb + ifull * n_mo + ob_full, vb, g.bb_ov.data() + (p * ob + i) * vb);
    }
    for (std::size_t a = 0; a < vb; ++a) {
      std::copy_n(pb + (ob_full + a) * n_mo + ob_full, vb, g.bb_vv.data() + (p * vb + a) * vb);
    }
  }

  auto df_chem = [&](const std::vector<double>& lhs, std::size_t n1, const std::vector<double>& rhs,
                     std::size_t n2) {
    std::vector<double> out(n1 * n2, 0.0);
    if (n1 > 0 && n2 > 0) {
      tensor::cpu_gemm('T', 'N', n1, n2, n_aux, lhs.data(), rhs.data(), out.data(), 1.0, 0.0, plan);
    }
    return out;
  };

  // Chemists' integrals: (oo|oo), (oo|ov), (ov|ov), (oo|vv), (ov|vv).
  const auto c_oooo_aa = df_chem(g.ba_oo, oa * oa, g.ba_oo, oa * oa);
  const auto c_oooo_bb = df_chem(g.bb_oo, ob * ob, g.bb_oo, ob * ob);
  const auto c_oooo_ab = df_chem(g.ba_oo, oa * oa, g.bb_oo, ob * ob);

  const auto c_ooov_aa = df_chem(g.ba_oo, oa * oa, g.ba_ov, oa * va);
  const auto c_ooov_bb = df_chem(g.bb_oo, ob * ob, g.bb_ov, ob * vb);
  const auto c_ooov_ab = df_chem(g.ba_oo, oa * oa, g.bb_ov, ob * vb);
  const auto c_ooov_ba = df_chem(g.bb_oo, ob * ob, g.ba_ov, oa * va);

  const auto c_ovov_aa = df_chem(g.ba_ov, oa * va, g.ba_ov, oa * va);
  const auto c_ovov_bb = df_chem(g.bb_ov, ob * vb, g.bb_ov, ob * vb);
  const auto c_ovov_ab = df_chem(g.ba_ov, oa * va, g.bb_ov, ob * vb);

  const auto c_oovv_aa = df_chem(g.ba_oo, oa * oa, g.ba_vv, va * va);
  const auto c_oovv_bb = df_chem(g.bb_oo, ob * ob, g.bb_vv, vb * vb);
  const auto c_oovv_ab = df_chem(g.ba_oo, oa * oa, g.bb_vv, vb * vb);
  const auto c_oovv_ba = df_chem(g.bb_oo, ob * ob, g.ba_vv, va * va);

  const auto c_ovvv_aa = df_chem(g.ba_ov, oa * va, g.ba_vv, va * va);
  const auto c_ovvv_bb = df_chem(g.bb_ov, ob * vb, g.bb_vv, vb * vb);
  const auto c_ovvv_ab = df_chem(g.ba_ov, oa * va, g.bb_vv, vb * vb);
  const auto c_ovvv_ba = df_chem(g.bb_ov, ob * vb, g.ba_vv, va * va);

  // goooo: <mn||ij> = (mi|nj) - (mj|ni) for same spin, (mi|nj) for ab.
  g.goooo_aa.assign(oa * oa * oa * oa, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < oa; ++j)
          g.goooo_aa[((m * oa + n) * oa + i) * oa + j] =
              c_oooo_aa[(m * oa + i) * (oa * oa) + (n * oa + j)] -
              c_oooo_aa[(m * oa + j) * (oa * oa) + (n * oa + i)];

  g.goooo_bb.assign(ob * ob * ob * ob, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          g.goooo_bb[((m * ob + n) * ob + i) * ob + j] =
              c_oooo_bb[(m * ob + i) * (ob * ob) + (n * ob + j)] -
              c_oooo_bb[(m * ob + j) * (ob * ob) + (n * ob + i)];

  g.goooo_ab.assign(oa * ob * oa * ob, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          g.goooo_ab[((m * ob + n) * oa + i) * ob + j] =
              c_oooo_ab[(m * oa + i) * (ob * ob) + (n * ob + j)];

  // gooov: <mn||ie> = (mi|ne) - (me|ni) for same spin, (mi|ne) for ab/ba.
  g.gooov_aa.assign(oa * oa * oa * va, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t e = 0; e < va; ++e)
          g.gooov_aa[((m * oa + n) * oa + i) * va + e] =
              c_ooov_aa[(m * oa + i) * (oa * va) + (n * va + e)] -
              c_ooov_aa[(n * oa + i) * (oa * va) + (m * va + e)];

  g.gooov_bb.assign(ob * ob * ob * vb, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t e = 0; e < vb; ++e)
          g.gooov_bb[((m * ob + n) * ob + i) * vb + e] =
              c_ooov_bb[(m * ob + i) * (ob * vb) + (n * vb + e)] -
              c_ooov_bb[(n * ob + i) * (ob * vb) + (m * vb + e)];

  g.gooov_ab.assign(oa * ob * oa * vb, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t e = 0; e < vb; ++e)
          g.gooov_ab[((m * ob + n) * oa + i) * vb + e] =
              c_ooov_ab[(m * oa + i) * (ob * vb) + (n * vb + e)];

  g.gooov_ba.assign(ob * oa * ob * va, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t e = 0; e < va; ++e)
          g.gooov_ba[((m * oa + n) * ob + i) * va + e] =
              c_ooov_ba[(m * ob + i) * (oa * va) + (n * va + e)];

  // goovv: <ij||ab> = (ia|jb) - (ib|ja) for same spin, (ia|jb) for ab.
  g.goovv_aa.assign(oa * oa * va * va, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b)
          g.goovv_aa[((i * oa + j) * va + a) * va + b] =
              c_ovov_aa[(i * va + a) * (oa * va) + (j * va + b)] -
              c_ovov_aa[(i * va + b) * (oa * va) + (j * va + a)];

  g.goovv_bb.assign(ob * ob * vb * vb, 0.0);
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          g.goovv_bb[((i * ob + j) * vb + a) * vb + b] =
              c_ovov_bb[(i * vb + a) * (ob * vb) + (j * vb + b)] -
              c_ovov_bb[(i * vb + b) * (ob * vb) + (j * vb + a)];

  g.goovv_ab.assign(oa * ob * va * vb, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          g.goovv_ab[((i * ob + j) * va + a) * vb + b] =
              c_ovov_ab[(i * va + a) * (ob * vb) + (j * vb + b)];

  // govov: <mb||je> = (mj|be) - (me|bj) for same spin, (mj|be) for ab/ba.
  g.govov_aa.assign(oa * va * oa * va, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t e = 0; e < va; ++e)
          g.govov_aa[((m * va + b) * oa + j) * va + e] =
              c_oovv_aa[(m * oa + j) * (va * va) + (b * va + e)] -
              c_ovov_aa[(m * va + e) * (oa * va) + (j * va + b)];

  g.govov_bb.assign(ob * vb * ob * vb, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t e = 0; e < vb; ++e)
          g.govov_bb[((m * vb + b) * ob + j) * vb + e] =
              c_oovv_bb[(m * ob + j) * (vb * vb) + (b * vb + e)] -
              c_ovov_bb[(m * vb + e) * (ob * vb) + (j * vb + b)];

  g.govov_ab.assign(oa * vb * oa * vb, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t e = 0; e < vb; ++e)
          g.govov_ab[((m * vb + b) * oa + j) * vb + e] =
              c_oovv_ab[(m * oa + j) * (vb * vb) + (b * vb + e)];

  g.govov_ba.assign(ob * va * ob * va, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t e = 0; e < va; ++e)
          g.govov_ba[((m * va + b) * ob + j) * va + e] =
              c_oovv_ba[(m * ob + j) * (va * va) + (b * va + e)];

  // govvv: <mb||ef> = (me|bf) - (mf|be) for same spin, (me|bf) for ab/ba.
  g.govvv_aa.assign(oa * va * va * va, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t e = 0; e < va; ++e)
        for (std::size_t f = 0; f < va; ++f)
          g.govvv_aa[((m * va + b) * va + e) * va + f] =
              c_ovvv_aa[(m * va + e) * (va * va) + (b * va + f)] -
              c_ovvv_aa[(m * va + f) * (va * va) + (b * va + e)];

  g.govvv_bb.assign(ob * vb * vb * vb, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t e = 0; e < vb; ++e)
        for (std::size_t f = 0; f < vb; ++f)
          g.govvv_bb[((m * vb + b) * vb + e) * vb + f] =
              c_ovvv_bb[(m * vb + e) * (vb * vb) + (b * vb + f)] -
              c_ovvv_bb[(m * vb + f) * (vb * vb) + (b * vb + e)];

  g.govvv_ab.assign(oa * vb * va * vb, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t e = 0; e < va; ++e)
        for (std::size_t f = 0; f < vb; ++f)
          g.govvv_ab[((m * vb + b) * va + e) * vb + f] =
              c_ovvv_ab[(m * va + e) * (vb * vb) + (b * vb + f)];

  g.govvv_ba.assign(ob * va * vb * va, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t e = 0; e < vb; ++e)
        for (std::size_t f = 0; f < va; ++f)
          g.govvv_ba[((m * va + b) * vb + e) * va + f] =
              c_ovvv_ba[(m * vb + e) * (va * va) + (b * va + f)];

  return g;
}

struct UccsdIntegralCotangents {
  std::vector<double> bar_foo_a, bar_fov_a, bar_fvv_a;
  std::vector<double> bar_foo_b, bar_fov_b, bar_fvv_b;
  std::vector<double> bar_goooo_aa, bar_goooo_bb, bar_goooo_ab;
  std::vector<double> bar_gooov_aa, bar_gooov_bb, bar_gooov_ab, bar_gooov_ba;
  std::vector<double> bar_goovv_aa, bar_goovv_bb, bar_goovv_ab;
  std::vector<double> bar_govov_aa, bar_govov_bb, bar_govov_ab, bar_govov_ba;
  std::vector<double> bar_govvv_aa, bar_govvv_bb, bar_govvv_ab, bar_govvv_ba;
  std::vector<double> bar_ba_vv, bar_bb_vv;

  explicit UccsdIntegralCotangents(const UccsdIntegrals& g)
      : bar_foo_a(g.oa * g.oa, 0.0),
        bar_fov_a(g.oa * g.va, 0.0),
        bar_fvv_a(g.va * g.va, 0.0),
        bar_foo_b(g.ob * g.ob, 0.0),
        bar_fov_b(g.ob * g.vb, 0.0),
        bar_fvv_b(g.vb * g.vb, 0.0),
        bar_goooo_aa(g.goooo_aa.size(), 0.0),
        bar_goooo_bb(g.goooo_bb.size(), 0.0),
        bar_goooo_ab(g.goooo_ab.size(), 0.0),
        bar_gooov_aa(g.gooov_aa.size(), 0.0),
        bar_gooov_bb(g.gooov_bb.size(), 0.0),
        bar_gooov_ab(g.gooov_ab.size(), 0.0),
        bar_gooov_ba(g.gooov_ba.size(), 0.0),
        bar_goovv_aa(g.goovv_aa.size(), 0.0),
        bar_goovv_bb(g.goovv_bb.size(), 0.0),
        bar_goovv_ab(g.goovv_ab.size(), 0.0),
        bar_govov_aa(g.govov_aa.size(), 0.0),
        bar_govov_bb(g.govov_bb.size(), 0.0),
        bar_govov_ab(g.govov_ab.size(), 0.0),
        bar_govov_ba(g.govov_ba.size(), 0.0),
        bar_govvv_aa(g.govvv_aa.size(), 0.0),
        bar_govvv_bb(g.govvv_bb.size(), 0.0),
        bar_govvv_ab(g.govvv_ab.size(), 0.0),
        bar_govvv_ba(g.govvv_ba.size(), 0.0),
        bar_ba_vv(g.ba_vv.size(), 0.0),
        bar_bb_vv(g.bb_vv.size(), 0.0) {}
};

// Pull back UccsdIntegralCotangents into bar_fock_{alpha,beta} and bar_b_mo_corr_{alpha,beta}.
void pullback_uccsd_integrals(const UccsdIntegrals& g, const UccsdIntegralCotangents& bg,
                              std::size_t n_ri, MolecularF12UhfRiCotangents& cot,
                              const tensor::CpuLinalgPlan& plan) {
  const std::size_t oa = g.oa, ob = g.ob, va = g.va, vb = g.vb;
  const std::size_t oa_full = g.oa_full, ob_full = g.ob_full;
  const std::size_t n_mo = g.n_mo, n_aux = g.n_aux;
  for (std::size_t i = 0; i < oa; ++i) {
    const std::size_t ifull = g.active_occ_a[i];
    for (std::size_t j = 0; j < oa; ++j) {
      cot.bar_fock_alpha[ifull * n_ri + g.active_occ_a[j]] += bg.bar_foo_a[i * oa + j];
    }
    for (std::size_t a = 0; a < va; ++a) {
      cot.bar_fock_alpha[ifull * n_ri + (oa_full + a)] += bg.bar_fov_a[i * va + a];
    }
  }
  for (std::size_t a = 0; a < va; ++a) {
    for (std::size_t b = 0; b < va; ++b) {
      cot.bar_fock_alpha[(oa_full + a) * n_ri + (oa_full + b)] += bg.bar_fvv_a[a * va + b];
    }
  }
  for (std::size_t i = 0; i < ob; ++i) {
    const std::size_t ifull = g.active_occ_b[i];
    for (std::size_t j = 0; j < ob; ++j) {
      cot.bar_fock_beta[ifull * n_ri + g.active_occ_b[j]] += bg.bar_foo_b[i * ob + j];
    }
    for (std::size_t a = 0; a < vb; ++a) {
      cot.bar_fock_beta[ifull * n_ri + (ob_full + a)] += bg.bar_fov_b[i * vb + a];
    }
  }
  for (std::size_t a = 0; a < vb; ++a) {
    for (std::size_t b = 0; b < vb; ++b) {
      cot.bar_fock_beta[(ob_full + a) * n_ri + (ob_full + b)] += bg.bar_fvv_b[a * vb + b];
    }
  }

  std::vector<double> bar_c_oooo_aa(oa * oa * oa * oa, 0.0);
  std::vector<double> bar_c_oooo_bb(ob * ob * ob * ob, 0.0);
  std::vector<double> bar_c_oooo_ab(oa * oa * ob * ob, 0.0);
  std::vector<double> bar_c_ooov_aa(oa * oa * oa * va, 0.0);
  std::vector<double> bar_c_ooov_bb(ob * ob * ob * vb, 0.0);
  std::vector<double> bar_c_ooov_ab(oa * oa * ob * vb, 0.0);
  std::vector<double> bar_c_ooov_ba(ob * ob * oa * va, 0.0);
  std::vector<double> bar_c_ovov_aa(oa * va * oa * va, 0.0);
  std::vector<double> bar_c_ovov_bb(ob * vb * ob * vb, 0.0);
  std::vector<double> bar_c_ovov_ab(oa * va * ob * vb, 0.0);
  std::vector<double> bar_c_oovv_aa(oa * oa * va * va, 0.0);
  std::vector<double> bar_c_oovv_bb(ob * ob * vb * vb, 0.0);
  std::vector<double> bar_c_oovv_ab(oa * oa * vb * vb, 0.0);
  std::vector<double> bar_c_oovv_ba(ob * ob * va * va, 0.0);
  std::vector<double> bar_c_ovvv_aa(oa * va * va * va, 0.0);
  std::vector<double> bar_c_ovvv_bb(ob * vb * vb * vb, 0.0);
  std::vector<double> bar_c_ovvv_ab(oa * va * vb * vb, 0.0);
  std::vector<double> bar_c_ovvv_ba(ob * vb * va * va, 0.0);

  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < oa; ++j) {
          const double v = bg.bar_goooo_aa[((m * oa + n) * oa + i) * oa + j];
          bar_c_oooo_aa[(m * oa + i) * (oa * oa) + (n * oa + j)] += v;
          bar_c_oooo_aa[(m * oa + j) * (oa * oa) + (n * oa + i)] -= v;
        }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = 0; j < ob; ++j) {
          const double v = bg.bar_goooo_bb[((m * ob + n) * ob + i) * ob + j];
          bar_c_oooo_bb[(m * ob + i) * (ob * ob) + (n * ob + j)] += v;
          bar_c_oooo_bb[(m * ob + j) * (ob * ob) + (n * ob + i)] -= v;
        }
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          bar_c_oooo_ab[(m * oa + i) * (ob * ob) + (n * ob + j)] +=
              bg.bar_goooo_ab[((m * ob + n) * oa + i) * ob + j];

  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t e = 0; e < va; ++e) {
          const double v = bg.bar_gooov_aa[((m * oa + n) * oa + i) * va + e];
          bar_c_ooov_aa[(m * oa + i) * (oa * va) + (n * va + e)] += v;
          bar_c_ooov_aa[(n * oa + i) * (oa * va) + (m * va + e)] -= v;
        }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t e = 0; e < vb; ++e) {
          const double v = bg.bar_gooov_bb[((m * ob + n) * ob + i) * vb + e];
          bar_c_ooov_bb[(m * ob + i) * (ob * vb) + (n * vb + e)] += v;
          bar_c_ooov_bb[(n * ob + i) * (ob * vb) + (m * vb + e)] -= v;
        }
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t e = 0; e < vb; ++e)
          bar_c_ooov_ab[(m * oa + i) * (ob * vb) + (n * vb + e)] +=
              bg.bar_gooov_ab[((m * ob + n) * oa + i) * vb + e];
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t e = 0; e < va; ++e)
          bar_c_ooov_ba[(m * ob + i) * (oa * va) + (n * va + e)] +=
              bg.bar_gooov_ba[((m * oa + n) * ob + i) * va + e];

  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b) {
          const double v = bg.bar_goovv_aa[((i * oa + j) * va + a) * va + b];
          bar_c_ovov_aa[(i * va + a) * (oa * va) + (j * va + b)] += v;
          bar_c_ovov_aa[(i * va + b) * (oa * va) + (j * va + a)] -= v;
        }
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const double v = bg.bar_goovv_bb[((i * ob + j) * vb + a) * vb + b];
          bar_c_ovov_bb[(i * vb + a) * (ob * vb) + (j * vb + b)] += v;
          bar_c_ovov_bb[(i * vb + b) * (ob * vb) + (j * vb + a)] -= v;
        }
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          bar_c_ovov_ab[(i * va + a) * (ob * vb) + (j * vb + b)] +=
              bg.bar_goovv_ab[((i * ob + j) * va + a) * vb + b];

  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t e = 0; e < va; ++e) {
          const double v = bg.bar_govov_aa[((m * va + b) * oa + j) * va + e];
          bar_c_oovv_aa[(m * oa + j) * (va * va) + (b * va + e)] += v;
          bar_c_ovov_aa[(m * va + e) * (oa * va) + (j * va + b)] -= v;
        }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t e = 0; e < vb; ++e) {
          const double v = bg.bar_govov_bb[((m * vb + b) * ob + j) * vb + e];
          bar_c_oovv_bb[(m * ob + j) * (vb * vb) + (b * vb + e)] += v;
          bar_c_ovov_bb[(m * vb + e) * (ob * vb) + (j * vb + b)] -= v;
        }
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t e = 0; e < vb; ++e)
          bar_c_oovv_ab[(m * oa + j) * (vb * vb) + (b * vb + e)] +=
              bg.bar_govov_ab[((m * vb + b) * oa + j) * vb + e];
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t e = 0; e < va; ++e)
          bar_c_oovv_ba[(m * ob + j) * (va * va) + (b * va + e)] +=
              bg.bar_govov_ba[((m * va + b) * ob + j) * va + e];

  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t e = 0; e < va; ++e)
        for (std::size_t f = 0; f < va; ++f) {
          const double v = bg.bar_govvv_aa[((m * va + b) * va + e) * va + f];
          bar_c_ovvv_aa[(m * va + e) * (va * va) + (b * va + f)] += v;
          bar_c_ovvv_aa[(m * va + f) * (va * va) + (b * va + e)] -= v;
        }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t e = 0; e < vb; ++e)
        for (std::size_t f = 0; f < vb; ++f) {
          const double v = bg.bar_govvv_bb[((m * vb + b) * vb + e) * vb + f];
          bar_c_ovvv_bb[(m * vb + e) * (vb * vb) + (b * vb + f)] += v;
          bar_c_ovvv_bb[(m * vb + f) * (vb * vb) + (b * vb + e)] -= v;
        }
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t e = 0; e < va; ++e)
        for (std::size_t f = 0; f < vb; ++f)
          bar_c_ovvv_ab[(m * va + e) * (vb * vb) + (b * vb + f)] +=
              bg.bar_govvv_ab[((m * vb + b) * va + e) * vb + f];
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t e = 0; e < vb; ++e)
        for (std::size_t f = 0; f < va; ++f)
          bar_c_ovvv_ba[(m * vb + e) * (va * va) + (b * va + f)] +=
              bg.bar_govvv_ba[((m * va + b) * vb + e) * va + f];

  std::vector<double> bar_ba_oo(n_aux * oa * oa, 0.0);
  std::vector<double> bar_ba_ov(n_aux * oa * va, 0.0);
  std::vector<double> bar_ba_vv = bg.bar_ba_vv;
  std::vector<double> bar_bb_oo(n_aux * ob * ob, 0.0);
  std::vector<double> bar_bb_ov(n_aux * ob * vb, 0.0);
  std::vector<double> bar_bb_vv = bg.bar_bb_vv;

  auto pb_chem = [&](const std::vector<double>& lhs, std::size_t n1, const std::vector<double>& rhs,
                     std::size_t n2, const std::vector<double>& bar_c, std::vector<double>& bar_lhs,
                     std::vector<double>& bar_rhs) {
    if (n1 == 0 || n2 == 0) return;
    // C = lhs^T * rhs -> bar_lhs += rhs * bar_c^T, bar_rhs += lhs * bar_c.
    tensor::cpu_gemm('N', 'T', n_aux, n1, n2, rhs.data(), bar_c.data(), bar_lhs.data(), 1.0, 1.0,
                     plan);
    tensor::cpu_gemm('N', 'N', n_aux, n2, n1, lhs.data(), bar_c.data(), bar_rhs.data(), 1.0, 1.0,
                     plan);
  };
  pb_chem(g.ba_oo, oa * oa, g.ba_oo, oa * oa, bar_c_oooo_aa, bar_ba_oo, bar_ba_oo);
  pb_chem(g.bb_oo, ob * ob, g.bb_oo, ob * ob, bar_c_oooo_bb, bar_bb_oo, bar_bb_oo);
  pb_chem(g.ba_oo, oa * oa, g.bb_oo, ob * ob, bar_c_oooo_ab, bar_ba_oo, bar_bb_oo);

  pb_chem(g.ba_oo, oa * oa, g.ba_ov, oa * va, bar_c_ooov_aa, bar_ba_oo, bar_ba_ov);
  pb_chem(g.bb_oo, ob * ob, g.bb_ov, ob * vb, bar_c_ooov_bb, bar_bb_oo, bar_bb_ov);
  pb_chem(g.ba_oo, oa * oa, g.bb_ov, ob * vb, bar_c_ooov_ab, bar_ba_oo, bar_bb_ov);
  pb_chem(g.bb_oo, ob * ob, g.ba_ov, oa * va, bar_c_ooov_ba, bar_bb_oo, bar_ba_ov);

  pb_chem(g.ba_ov, oa * va, g.ba_ov, oa * va, bar_c_ovov_aa, bar_ba_ov, bar_ba_ov);
  pb_chem(g.bb_ov, ob * vb, g.bb_ov, ob * vb, bar_c_ovov_bb, bar_bb_ov, bar_bb_ov);
  pb_chem(g.ba_ov, oa * va, g.bb_ov, ob * vb, bar_c_ovov_ab, bar_ba_ov, bar_bb_ov);

  pb_chem(g.ba_oo, oa * oa, g.ba_vv, va * va, bar_c_oovv_aa, bar_ba_oo, bar_ba_vv);
  pb_chem(g.bb_oo, ob * ob, g.bb_vv, vb * vb, bar_c_oovv_bb, bar_bb_oo, bar_bb_vv);
  pb_chem(g.ba_oo, oa * oa, g.bb_vv, vb * vb, bar_c_oovv_ab, bar_ba_oo, bar_bb_vv);
  pb_chem(g.bb_oo, ob * ob, g.ba_vv, va * va, bar_c_oovv_ba, bar_bb_oo, bar_ba_vv);

  pb_chem(g.ba_ov, oa * va, g.ba_vv, va * va, bar_c_ovvv_aa, bar_ba_ov, bar_ba_vv);
  pb_chem(g.bb_ov, ob * vb, g.bb_vv, vb * vb, bar_c_ovvv_bb, bar_bb_ov, bar_bb_vv);
  pb_chem(g.ba_ov, oa * va, g.bb_vv, vb * vb, bar_c_ovvv_ab, bar_ba_ov, bar_bb_vv);
  pb_chem(g.bb_ov, ob * vb, g.ba_vv, va * va, bar_c_ovvv_ba, bar_bb_ov, bar_ba_vv);

  for (std::size_t p = 0; p < n_aux; ++p) {
    double* dsta = cot.bar_b_mo_corr_alpha.data() + p * n_mo * n_mo;
    double* dstb = cot.bar_b_mo_corr_beta.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < oa; ++i) {
      const std::size_t ifull = g.active_occ_a[i];
      for (std::size_t j = 0; j < oa; ++j) {
        dsta[ifull * n_mo + g.active_occ_a[j]] += bar_ba_oo[(p * oa + i) * oa + j];
      }
      for (std::size_t a = 0; a < va; ++a) {
        dsta[ifull * n_mo + (oa_full + a)] += bar_ba_ov[(p * oa + i) * va + a];
      }
    }
    for (std::size_t a = 0; a < va; ++a) {
      for (std::size_t b = 0; b < va; ++b) {
        dsta[(oa_full + a) * n_mo + (oa_full + b)] += bar_ba_vv[(p * va + a) * va + b];
      }
    }
    for (std::size_t i = 0; i < ob; ++i) {
      const std::size_t ifull = g.active_occ_b[i];
      for (std::size_t j = 0; j < ob; ++j) {
        dstb[ifull * n_mo + g.active_occ_b[j]] += bar_bb_oo[(p * ob + i) * ob + j];
      }
      for (std::size_t a = 0; a < vb; ++a) {
        dstb[ifull * n_mo + (ob_full + a)] += bar_bb_ov[(p * ob + i) * vb + a];
      }
    }
    for (std::size_t a = 0; a < vb; ++a) {
      for (std::size_t b = 0; b < vb; ++b) {
        dstb[(ob_full + a) * n_mo + (ob_full + b)] += bar_bb_vv[(p * vb + a) * vb + b];
      }
    }
  }
}

// Precomputed Stanton-Gauss UCCSD intermediates at amplitudes (t1a, t1b, t2aa, t2ab, t2bb).
// Shared between the primal residual and exact reverse-mode VJP (ZERO O(V^4) allocation!).
struct UccsdIntermediates {
  std::vector<double> tau_aa, tau_bb, tau_ab;
  std::vector<double> tauh_aa, tauh_bb, tauh_ab;
  std::vector<double> Fvv_a, Fvv_b, Foo_a, Foo_b, Fov_a, Fov_b;
  std::vector<double> Fvv_da, Fvv_db, Foo_da, Foo_db;
  std::vector<double> Woooo_aa, Woooo_bb,
      Woooo_ab;  // includes doubled quadratic tau*goovv from Wvvvv
  // Wovvo[m,b,e,j] in all 6 spin-conserving blocks.
  std::vector<double> Wovvo_aaaa, Wovvo_bbbb, Wovvo_abab, Wovvo_baba, Wovvo_abba, Wovvo_baab;
  // O(O^3 V) intermediates from the linear-in-t1 part of 1/2 tau * Wvvvv:
  // X_aa[i,j,m,b] = 1/2 sum_{ef} tau_aa[i,j,e,f] govvv_aa[m,b,e,f]
  // X_bb[i,j,m,b] = 1/2 sum_{ef} tau_bb[i,j,e,f] govvv_bb[m,b,e,f]
  // X_ab1[i,j,ma,bb] = sum_{ea,fb} tau_ab[i,j,ea,fb] govvv_ab[ma,bb,ea,fb]
  // X_ab2[i,j,mb,aa] = sum_{ea,fb} tau_ab[i,j,ea,fb] govvv_ba[mb,aa,fb,ea]
  std::vector<double> X_aa, X_bb, X_ab1, X_ab2;
};

UccsdIntermediates build_uccsd_intermediates(const UccsdIntegrals& g,
                                             const std::vector<double>& t1a,
                                             const std::vector<double>& t1b,
                                             const std::vector<double>& t2aa,
                                             const std::vector<double>& t2ab,
                                             const std::vector<double>& t2bb) {
  const std::size_t oa = g.oa, ob = g.ob, va = g.va, vb = g.vb;
  UccsdIntermediates c;
  c.tau_aa.assign(oa * oa * va * va, 0.0);
  c.tauh_aa.assign(oa * oa * va * va, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b) {
          const std::size_t idx = ((i * oa + j) * va + a) * va + b;
          const double d = t1a[i * va + a] * t1a[j * va + b] - t1a[i * va + b] * t1a[j * va + a];
          c.tau_aa[idx] = t2aa[idx] + d;
          c.tauh_aa[idx] = t2aa[idx] + 0.5 * d;
        }
  c.tau_bb.assign(ob * ob * vb * vb, 0.0);
  c.tauh_bb.assign(ob * ob * vb * vb, 0.0);
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
          const double d = t1b[i * vb + a] * t1b[j * vb + b] - t1b[i * vb + b] * t1b[j * vb + a];
          c.tau_bb[idx] = t2bb[idx] + d;
          c.tauh_bb[idx] = t2bb[idx] + 0.5 * d;
        }
  c.tau_ab.assign(oa * ob * va * vb, 0.0);
  c.tauh_ab.assign(oa * ob * va * vb, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
          const double d = t1a[i * va + a] * t1b[j * vb + b];
          c.tau_ab[idx] = t2ab[idx] + d;
          c.tauh_ab[idx] = t2ab[idx] + 0.5 * d;
        }

  // Fvv[a,e] = fvv[a,e] - 1/2 fov[m,e] t1[m,a] + t1[m,f] govvv[m,a,f,e] - 1/2 tauh[m,n,a,f]
  // goovv[m,n,e,f]
  c.Fvv_a = g.fvv_a;
  for (std::size_t a = 0; a < va; ++a) {
    for (std::size_t e = 0; e < va; ++e) {
      double acc = 0.0;
      for (std::size_t m = 0; m < oa; ++m) {
        acc -= 0.5 * g.fov_a[m * va + e] * t1a[m * va + a];
        for (std::size_t f = 0; f < va; ++f) {
          acc += t1a[m * va + f] * g.govvv_aa[((m * va + a) * va + f) * va + e];
        }
      }
      for (std::size_t m = 0; m < ob; ++m) {
        for (std::size_t f = 0; f < vb; ++f) {
          acc += t1b[m * vb + f] * g.govvv_ba[((m * va + a) * vb + f) * va + e];
        }
      }
      for (std::size_t m = 0; m < oa; ++m) {
        for (std::size_t n = 0; n < oa; ++n) {
          for (std::size_t f = 0; f < va; ++f) {
            acc -= 0.5 * c.tauh_aa[((m * oa + n) * va + a) * va + f] *
                   g.goovv_aa[((m * oa + n) * va + e) * va + f];
          }
        }
        for (std::size_t n = 0; n < ob; ++n) {
          for (std::size_t f = 0; f < vb; ++f) {
            acc -= c.tauh_ab[((m * ob + n) * va + a) * vb + f] *
                   g.goovv_ab[((m * ob + n) * va + e) * vb + f];
          }
        }
      }
      c.Fvv_a[a * va + e] += acc;
    }
  }
  c.Fvv_b = g.fvv_b;
  for (std::size_t a = 0; a < vb; ++a) {
    for (std::size_t e = 0; e < vb; ++e) {
      double acc = 0.0;
      for (std::size_t m = 0; m < ob; ++m) {
        acc -= 0.5 * g.fov_b[m * vb + e] * t1b[m * vb + a];
        for (std::size_t f = 0; f < vb; ++f) {
          acc += t1b[m * vb + f] * g.govvv_bb[((m * vb + a) * vb + f) * vb + e];
        }
      }
      for (std::size_t m = 0; m < oa; ++m) {
        for (std::size_t f = 0; f < va; ++f) {
          acc += t1a[m * va + f] * g.govvv_ab[((m * vb + a) * va + f) * vb + e];
        }
      }
      for (std::size_t m = 0; m < ob; ++m) {
        for (std::size_t n = 0; n < ob; ++n) {
          for (std::size_t f = 0; f < vb; ++f) {
            acc -= 0.5 * c.tauh_bb[((m * ob + n) * vb + a) * vb + f] *
                   g.goovv_bb[((m * ob + n) * vb + e) * vb + f];
          }
        }
        for (std::size_t n = 0; n < oa; ++n) {
          for (std::size_t f = 0; f < va; ++f) {
            acc -= c.tauh_ab[((n * ob + m) * va + f) * vb + a] *
                   g.goovv_ab[((n * ob + m) * va + f) * vb + e];
          }
        }
      }
      c.Fvv_b[a * vb + e] += acc;
    }
  }

  // Foo[m,i] = foo[m,i] + 1/2 fov[m,e] t1[i,e] + t1[n,e] gooov[m,n,i,e] + 1/2 tauh[i,n,e,f]
  // goovv[m,n,e,f]
  c.Foo_a = g.foo_a;
  for (std::size_t m = 0; m < oa; ++m) {
    for (std::size_t i = 0; i < oa; ++i) {
      double acc = 0.0;
      for (std::size_t e = 0; e < va; ++e) {
        acc += 0.5 * g.fov_a[m * va + e] * t1a[i * va + e];
        for (std::size_t n = 0; n < oa; ++n) {
          acc += t1a[n * va + e] * g.gooov_aa[((m * oa + n) * oa + i) * va + e];
        }
      }
      for (std::size_t n = 0; n < ob; ++n) {
        for (std::size_t e = 0; e < vb; ++e) {
          acc += t1b[n * vb + e] * g.gooov_ab[((m * ob + n) * oa + i) * vb + e];
        }
      }
      for (std::size_t n = 0; n < oa; ++n) {
        for (std::size_t e = 0; e < va; ++e) {
          for (std::size_t f = 0; f < va; ++f) {
            acc += 0.5 * c.tauh_aa[((i * oa + n) * va + e) * va + f] *
                   g.goovv_aa[((m * oa + n) * va + e) * va + f];
          }
        }
      }
      for (std::size_t n = 0; n < ob; ++n) {
        for (std::size_t e = 0; e < va; ++e) {
          for (std::size_t f = 0; f < vb; ++f) {
            acc += c.tauh_ab[((i * ob + n) * va + e) * vb + f] *
                   g.goovv_ab[((m * ob + n) * va + e) * vb + f];
          }
        }
      }
      c.Foo_a[m * oa + i] += acc;
    }
  }
  c.Foo_b = g.foo_b;
  for (std::size_t m = 0; m < ob; ++m) {
    for (std::size_t i = 0; i < ob; ++i) {
      double acc = 0.0;
      for (std::size_t e = 0; e < vb; ++e) {
        acc += 0.5 * g.fov_b[m * vb + e] * t1b[i * vb + e];
        for (std::size_t n = 0; n < ob; ++n) {
          acc += t1b[n * vb + e] * g.gooov_bb[((m * ob + n) * ob + i) * vb + e];
        }
      }
      for (std::size_t n = 0; n < oa; ++n) {
        for (std::size_t e = 0; e < va; ++e) {
          acc += t1a[n * va + e] * g.gooov_ba[((m * oa + n) * ob + i) * va + e];
        }
      }
      for (std::size_t n = 0; n < ob; ++n) {
        for (std::size_t e = 0; e < vb; ++e) {
          for (std::size_t f = 0; f < vb; ++f) {
            acc += 0.5 * c.tauh_bb[((i * ob + n) * vb + e) * vb + f] *
                   g.goovv_bb[((m * ob + n) * vb + e) * vb + f];
          }
        }
      }
      for (std::size_t n = 0; n < oa; ++n) {
        for (std::size_t e = 0; e < va; ++e) {
          for (std::size_t f = 0; f < vb; ++f) {
            acc += c.tauh_ab[((n * ob + i) * va + e) * vb + f] *
                   g.goovv_ab[((n * ob + m) * va + e) * vb + f];
          }
        }
      }
      c.Foo_b[m * ob + i] += acc;
    }
  }

  // Fov[m,e] = fov[m,e] + sum_{nf} t1[n,f] goovv[m,n,e,f]
  c.Fov_a = g.fov_a;
  for (std::size_t m = 0; m < oa; ++m) {
    for (std::size_t e = 0; e < va; ++e) {
      double acc = 0.0;
      for (std::size_t n = 0; n < oa; ++n)
        for (std::size_t f = 0; f < va; ++f)
          acc += t1a[n * va + f] * g.goovv_aa[((m * oa + n) * va + e) * va + f];
      for (std::size_t n = 0; n < ob; ++n)
        for (std::size_t f = 0; f < vb; ++f)
          acc += t1b[n * vb + f] * g.goovv_ab[((m * ob + n) * va + e) * vb + f];
      c.Fov_a[m * va + e] += acc;
    }
  }
  c.Fov_b = g.fov_b;
  for (std::size_t m = 0; m < ob; ++m) {
    for (std::size_t e = 0; e < vb; ++e) {
      double acc = 0.0;
      for (std::size_t n = 0; n < ob; ++n)
        for (std::size_t f = 0; f < vb; ++f)
          acc += t1b[n * vb + f] * g.goovv_bb[((m * ob + n) * vb + e) * vb + f];
      for (std::size_t n = 0; n < oa; ++n)
        for (std::size_t f = 0; f < va; ++f)
          acc += t1a[n * va + f] * g.goovv_ab[((n * ob + m) * va + f) * vb + e];
      c.Fov_b[m * vb + e] += acc;
    }
  }

  // Fvv_d[b,e] = Fvv[b,e] - 1/2 t1[m,b] Fov[m,e]; Foo_d[m,j] = Foo[m,j] + 1/2 t1[j,e] Fov[m,e].
  c.Fvv_da = c.Fvv_a;
  for (std::size_t b = 0; b < va; ++b)
    for (std::size_t e = 0; e < va; ++e)
      for (std::size_t m = 0; m < oa; ++m)
        c.Fvv_da[b * va + e] -= 0.5 * t1a[m * va + b] * c.Fov_a[m * va + e];
  c.Fvv_db = c.Fvv_b;
  for (std::size_t b = 0; b < vb; ++b)
    for (std::size_t e = 0; e < vb; ++e)
      for (std::size_t m = 0; m < ob; ++m)
        c.Fvv_db[b * vb + e] -= 0.5 * t1b[m * vb + b] * c.Fov_b[m * vb + e];

  c.Foo_da = c.Foo_a;
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t e = 0; e < va; ++e)
        c.Foo_da[m * oa + j] += 0.5 * t1a[j * va + e] * c.Fov_a[m * va + e];
  c.Foo_db = c.Foo_b;
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t e = 0; e < vb; ++e)
        c.Foo_db[m * ob + j] += 0.5 * t1b[j * vb + e] * c.Fov_b[m * vb + e];

  // Woooo_eff (includes doubled tau*goovv quadratic term from Wvvvv, avoiding O(V^4)!):
  // aa: goooo_aa + P(ij) t1a[j,e] gooov_aa[m,n,i,e] + 1/2 tau_aa[i,j,e,f] goovv_aa[m,n,e,f]
  c.Woooo_aa = g.goooo_aa;
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < oa; ++j) {
          double acc = 0.0;
          for (std::size_t e = 0; e < va; ++e) {
            acc += t1a[j * va + e] * g.gooov_aa[((m * oa + n) * oa + i) * va + e] -
                   t1a[i * va + e] * g.gooov_aa[((m * oa + n) * oa + j) * va + e];
          }
          for (std::size_t e = 0; e < va; ++e)
            for (std::size_t f = 0; f < va; ++f)
              acc += 0.5 * c.tau_aa[((i * oa + j) * va + e) * va + f] *
                     g.goovv_aa[((m * oa + n) * va + e) * va + f];
          c.Woooo_aa[((m * oa + n) * oa + i) * oa + j] += acc;
        }
  c.Woooo_bb = g.goooo_bb;
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = 0; j < ob; ++j) {
          double acc = 0.0;
          for (std::size_t e = 0; e < vb; ++e) {
            acc += t1b[j * vb + e] * g.gooov_bb[((m * ob + n) * ob + i) * vb + e] -
                   t1b[i * vb + e] * g.gooov_bb[((m * ob + n) * ob + j) * vb + e];
          }
          for (std::size_t e = 0; e < vb; ++e)
            for (std::size_t f = 0; f < vb; ++f)
              acc += 0.5 * c.tau_bb[((i * ob + j) * vb + e) * vb + f] *
                     g.goovv_bb[((m * ob + n) * vb + e) * vb + f];
          c.Woooo_bb[((m * ob + n) * ob + i) * ob + j] += acc;
        }
  // ab: goooo_ab[m,n,i,j] + t1b[j,e] gooov_ab[m,n,i,e] + t1a[i,e] gooov_ba[n,m,j,e]
  //     + 1.0 * tau_ab[i,j,e,f] goovv_ab[m,n,e,f] (0.5 from Woooo + 0.5 from Wvvvv).
  c.Woooo_ab = g.goooo_ab;
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j) {
          double acc = 0.0;
          for (std::size_t e = 0; e < vb; ++e)
            acc += t1b[j * vb + e] * g.gooov_ab[((m * ob + n) * oa + i) * vb + e];
          for (std::size_t e = 0; e < va; ++e)
            acc += t1a[i * va + e] * g.gooov_ba[((n * oa + m) * ob + j) * va + e];
          for (std::size_t e = 0; e < va; ++e)
            for (std::size_t f = 0; f < vb; ++f)
              acc += c.tau_ab[((i * ob + j) * va + e) * vb + f] *
                     g.goovv_ab[((m * ob + n) * va + e) * vb + f];
          c.Woooo_ab[((m * ob + n) * oa + i) * ob + j] += acc;
        }

  // Wovvo[m,b,e,j] = -govov[m,b,j,e] + t1[j,f] govvv[m,b,e,f] + t1[n,b] gooov[m,n,j,e]
  //                  - (1/2 t2[j,n,f,b] + t1[j,f] t1[n,b]) goovv[m,n,e,f]
  // 1) aaaa: [oa, va, va, oa]
  c.Wovvo_aaaa.assign(oa * va * va * oa, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t e = 0; e < va; ++e)
        for (std::size_t j = 0; j < oa; ++j) {
          double acc = -g.govov_aa[((m * va + b) * oa + j) * va + e];
          for (std::size_t f = 0; f < va; ++f)
            acc += t1a[j * va + f] * g.govvv_aa[((m * va + b) * va + e) * va + f];
          for (std::size_t n = 0; n < oa; ++n)
            acc += t1a[n * va + b] * g.gooov_aa[((m * oa + n) * oa + j) * va + e];
          for (std::size_t n = 0; n < oa; ++n)
            for (std::size_t f = 0; f < va; ++f)
              acc -= (0.5 * t2aa[((j * oa + n) * va + f) * va + b] +
                      t1a[j * va + f] * t1a[n * va + b]) *
                     g.goovv_aa[((m * oa + n) * va + e) * va + f];
          for (std::size_t n = 0; n < ob; ++n)
            for (std::size_t f = 0; f < vb; ++f)
              acc += 0.5 * t2ab[((j * ob + n) * va + b) * vb + f] *
                     g.goovv_ab[((m * ob + n) * va + e) * vb + f];
          c.Wovvo_aaaa[((m * va + b) * va + e) * oa + j] = acc;
        }
  // 2) bbbb: [ob, vb, vb, ob]
  c.Wovvo_bbbb.assign(ob * vb * vb * ob, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t e = 0; e < vb; ++e)
        for (std::size_t j = 0; j < ob; ++j) {
          double acc = -g.govov_bb[((m * vb + b) * ob + j) * vb + e];
          for (std::size_t f = 0; f < vb; ++f)
            acc += t1b[j * vb + f] * g.govvv_bb[((m * vb + b) * vb + e) * vb + f];
          for (std::size_t n = 0; n < ob; ++n)
            acc += t1b[n * vb + b] * g.gooov_bb[((m * ob + n) * ob + j) * vb + e];
          for (std::size_t n = 0; n < ob; ++n)
            for (std::size_t f = 0; f < vb; ++f)
              acc -= (0.5 * t2bb[((j * ob + n) * vb + f) * vb + b] +
                      t1b[j * vb + f] * t1b[n * vb + b]) *
                     g.goovv_bb[((m * ob + n) * vb + e) * vb + f];
          for (std::size_t n = 0; n < oa; ++n)
            for (std::size_t f = 0; f < va; ++f)
              acc += 0.5 * t2ab[((n * ob + j) * va + f) * vb + b] *
                     g.goovv_ab[((n * ob + m) * va + f) * vb + e];
          c.Wovvo_bbbb[((m * vb + b) * vb + e) * ob + j] = acc;
        }
  // 3) abab: m=a, b=b, e=a, j=b -> -govov_abba(m,b,j,e) = +goovv_ab(m,j,e,b)
  c.Wovvo_abab.assign(oa * vb * va * ob, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t e = 0; e < va; ++e)
        for (std::size_t j = 0; j < ob; ++j) {
          double acc = g.goovv_ab[((m * ob + j) * va + e) * vb + b];
          for (std::size_t f = 0; f < vb; ++f)
            acc += t1b[j * vb + f] * g.govvv_ab[((m * vb + b) * va + e) * vb + f];
          for (std::size_t n = 0; n < ob; ++n)
            acc -= t1b[n * vb + b] * g.gooov_ba[((n * oa + m) * ob + j) * va + e];
          for (std::size_t n = 0; n < ob; ++n)
            for (std::size_t f = 0; f < vb; ++f)
              acc -= (0.5 * t2bb[((j * ob + n) * vb + f) * vb + b] +
                      t1b[j * vb + f] * t1b[n * vb + b]) *
                     g.goovv_ab[((m * ob + n) * va + e) * vb + f];
          for (std::size_t n = 0; n < oa; ++n)
            for (std::size_t f = 0; f < va; ++f)
              acc += 0.5 * t2ab[((n * ob + j) * va + f) * vb + b] *
                     g.goovv_aa[((m * oa + n) * va + e) * va + f];
          c.Wovvo_abab[((m * vb + b) * va + e) * ob + j] = acc;
        }
  // 4) baba: m=b, b=a, e=b, j=a -> -govov_baab(m,b,j,e) = +goovv_ab(j,m,b,e)
  c.Wovvo_baba.assign(ob * va * vb * oa, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t e = 0; e < vb; ++e)
        for (std::size_t j = 0; j < oa; ++j) {
          double acc = g.goovv_ab[((j * ob + m) * va + b) * vb + e];
          for (std::size_t f = 0; f < va; ++f)
            acc += t1a[j * va + f] * g.govvv_ba[((m * va + b) * vb + e) * va + f];
          for (std::size_t n = 0; n < oa; ++n)
            acc -= t1a[n * va + b] * g.gooov_ab[((n * ob + m) * oa + j) * vb + e];
          for (std::size_t n = 0; n < oa; ++n)
            for (std::size_t f = 0; f < va; ++f)
              acc -= (0.5 * t2aa[((j * oa + n) * va + f) * va + b] +
                      t1a[j * va + f] * t1a[n * va + b]) *
                     g.goovv_ab[((n * ob + m) * va + f) * vb + e];
          for (std::size_t n = 0; n < ob; ++n)
            for (std::size_t f = 0; f < vb; ++f)
              acc += 0.5 * t2ab[((j * ob + n) * va + b) * vb + f] *
                     g.goovv_bb[((m * ob + n) * vb + e) * vb + f];
          c.Wovvo_baba[((m * va + b) * vb + e) * oa + j] = acc;
        }
  // 5) abba: m=a, b=b, e=b, j=a -> -govov_ab(m,b,j,e)
  c.Wovvo_abba.assign(oa * vb * vb * oa, 0.0);
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t e = 0; e < vb; ++e)
        for (std::size_t j = 0; j < oa; ++j) {
          double acc = -g.govov_ab[((m * vb + b) * oa + j) * vb + e];
          for (std::size_t f = 0; f < va; ++f)
            acc -= t1a[j * va + f] * g.govvv_ab[((m * vb + b) * va + f) * vb + e];
          for (std::size_t n = 0; n < ob; ++n)
            acc += t1b[n * vb + b] * g.gooov_ab[((m * ob + n) * oa + j) * vb + e];
          for (std::size_t n = 0; n < ob; ++n)
            for (std::size_t f = 0; f < va; ++f)
              acc += (0.5 * t2ab[((j * ob + n) * va + f) * vb + b] +
                      t1a[j * va + f] * t1b[n * vb + b]) *
                     g.goovv_ab[((m * ob + n) * va + f) * vb + e];
          c.Wovvo_abba[((m * vb + b) * vb + e) * oa + j] = acc;
        }
  // 6) baab: m=b, b=a, e=a, j=b -> -govov_ba(m,b,j,e)
  c.Wovvo_baab.assign(ob * va * va * ob, 0.0);
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t e = 0; e < va; ++e)
        for (std::size_t j = 0; j < ob; ++j) {
          double acc = -g.govov_ba[((m * va + b) * ob + j) * va + e];
          for (std::size_t f = 0; f < vb; ++f)
            acc -= t1b[j * vb + f] * g.govvv_ba[((m * va + b) * vb + f) * va + e];
          for (std::size_t n = 0; n < oa; ++n)
            acc += t1a[n * va + b] * g.gooov_ba[((m * oa + n) * ob + j) * va + e];
          for (std::size_t n = 0; n < oa; ++n)
            for (std::size_t f = 0; f < vb; ++f)
              acc += (0.5 * t2ab[((n * ob + j) * va + b) * vb + f] +
                      t1b[j * vb + f] * t1a[n * va + b]) *
                     g.goovv_ab[((n * ob + m) * va + e) * vb + f];
          c.Wovvo_baab[((m * va + b) * va + e) * ob + j] = acc;
        }

  // O(O^3 V) intermediates from linear-in-t1 Wvvvv term.
  c.X_aa.assign(oa * oa * oa * va, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t b = 0; b < va; ++b) {
          double acc = 0.0;
          for (std::size_t e = 0; e < va; ++e)
            for (std::size_t f = 0; f < va; ++f)
              acc += 0.5 * c.tau_aa[((i * oa + j) * va + e) * va + f] *
                     g.govvv_aa[((m * va + b) * va + e) * va + f];
          c.X_aa[((i * oa + j) * oa + m) * va + b] = acc;
        }
  c.X_bb.assign(ob * ob * ob * vb, 0.0);
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t b = 0; b < vb; ++b) {
          double acc = 0.0;
          for (std::size_t e = 0; e < vb; ++e)
            for (std::size_t f = 0; f < vb; ++f)
              acc += 0.5 * c.tau_bb[((i * ob + j) * vb + e) * vb + f] *
                     g.govvv_bb[((m * vb + b) * vb + e) * vb + f];
          c.X_bb[((i * ob + j) * ob + m) * vb + b] = acc;
        }
  c.X_ab1.assign(oa * ob * oa * vb, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t b = 0; b < vb; ++b) {
          double acc = 0.0;
          for (std::size_t e = 0; e < va; ++e)
            for (std::size_t f = 0; f < vb; ++f)
              acc += c.tau_ab[((i * ob + j) * va + e) * vb + f] *
                     g.govvv_ab[((m * vb + b) * va + e) * vb + f];
          c.X_ab1[((i * ob + j) * oa + m) * vb + b] = acc;
        }
  c.X_ab2.assign(oa * ob * ob * va, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t a = 0; a < va; ++a) {
          double acc = 0.0;
          for (std::size_t e = 0; e < va; ++e)
            for (std::size_t f = 0; f < vb; ++f)
              acc += c.tau_ab[((i * ob + j) * va + e) * vb + f] *
                     g.govvv_ba[((m * va + a) * vb + f) * va + e];
          c.X_ab2[((i * ob + j) * ob + m) * va + a] = acc;
        }

  return c;
}

// Compute Stanton-Gauss UCCSD primal residuals (r1a, r1b, r2aa, r2ab, r2bb) using build-time AOT
// `ucc_df_ladder_primal` for the bare 4-virtual ladder (ZERO dense O(V^4) ERI allocation!).
void eval_uccsd_residuals(const UccsdIntegrals& g, const UccsdIntermediates& c,
                          const std::vector<double>& t1a, const std::vector<double>& t1b,
                          const std::vector<double>& t2aa, const std::vector<double>& t2ab,
                          const std::vector<double>& t2bb, std::size_t aux_tile,
                          std::vector<double>& r1a, std::vector<double>& r1b,
                          std::vector<double>& r2aa, std::vector<double>& r2ab,
                          std::vector<double>& r2bb, std::size_t& work_acc) {
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_aot;
  const std::size_t oa = g.oa, ob = g.ob, va = g.va, vb = g.vb, n_aux = g.n_aux;

  // Singles residuals r1a, r1b.
  r1a = g.fov_a;
  for (std::size_t i = 0; i < oa; ++i) {
    for (std::size_t a = 0; a < va; ++a) {
      double acc = 0.0;
      for (std::size_t e = 0; e < va; ++e) acc += t1a[i * va + e] * c.Fvv_a[a * va + e];
      for (std::size_t m = 0; m < oa; ++m) acc -= t1a[m * va + a] * c.Foo_a[m * oa + i];
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t e = 0; e < va; ++e)
          acc += t2aa[((i * oa + m) * va + a) * va + e] * c.Fov_a[m * va + e] -
                 t1a[m * va + e] * g.govov_aa[((m * va + a) * oa + i) * va + e];
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t e = 0; e < vb; ++e)
          acc += t2ab[((i * ob + m) * va + a) * vb + e] * c.Fov_b[m * vb + e];
      for (std::size_t n = 0; n < ob; ++n)
        for (std::size_t f = 0; f < vb; ++f)
          acc += t1b[n * vb + f] * g.goovv_ab[((i * ob + n) * va + a) * vb + f];
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t e = 0; e < va; ++e)
          for (std::size_t f = 0; f < va; ++f)
            acc -= 0.5 * t2aa[((i * oa + m) * va + e) * va + f] *
                   g.govvv_aa[((m * va + a) * va + e) * va + f];
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t e = 0; e < va; ++e)
          for (std::size_t f = 0; f < vb; ++f)
            acc += t2ab[((i * ob + m) * va + e) * vb + f] *
                   g.govvv_ba[((m * va + a) * vb + f) * va + e];
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t n = 0; n < oa; ++n)
          for (std::size_t e = 0; e < va; ++e)
            acc -= 0.5 * t2aa[((m * oa + n) * va + a) * va + e] *
                   g.gooov_aa[((m * oa + n) * oa + i) * va + e];
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t n = 0; n < ob; ++n)
          for (std::size_t e = 0; e < vb; ++e)
            acc -= t2ab[((m * ob + n) * va + a) * vb + e] *
                   g.gooov_ab[((m * ob + n) * oa + i) * vb + e];
      r1a[i * va + a] += acc;
    }
  }

  r1b = g.fov_b;
  for (std::size_t i = 0; i < ob; ++i) {
    for (std::size_t a = 0; a < vb; ++a) {
      double acc = 0.0;
      for (std::size_t e = 0; e < vb; ++e) acc += t1b[i * vb + e] * c.Fvv_b[a * vb + e];
      for (std::size_t m = 0; m < ob; ++m) acc -= t1b[m * vb + a] * c.Foo_b[m * ob + i];
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t e = 0; e < vb; ++e)
          acc += t2bb[((i * ob + m) * vb + a) * vb + e] * c.Fov_b[m * vb + e] -
                 t1b[m * vb + e] * g.govov_bb[((m * vb + a) * ob + i) * vb + e];
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t e = 0; e < va; ++e)
          acc += t2ab[((m * ob + i) * va + e) * vb + a] * c.Fov_a[m * va + e] +
                 t1a[m * va + e] * g.goovv_ab[((m * ob + i) * va + e) * vb + a];
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t e = 0; e < vb; ++e)
          for (std::size_t f = 0; f < vb; ++f)
            acc -= 0.5 * t2bb[((i * ob + m) * vb + e) * vb + f] *
                   g.govvv_bb[((m * vb + a) * vb + e) * vb + f];
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t e = 0; e < va; ++e)
          for (std::size_t f = 0; f < vb; ++f)
            acc += t2ab[((m * ob + i) * va + e) * vb + f] *
                   g.govvv_ab[((m * vb + a) * va + e) * vb + f];
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t n = 0; n < ob; ++n)
          for (std::size_t e = 0; e < vb; ++e)
            acc -= 0.5 * t2bb[((m * ob + n) * vb + a) * vb + e] *
                   g.gooov_bb[((m * ob + n) * ob + i) * vb + e];
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t n = 0; n < oa; ++n)
          for (std::size_t e = 0; e < va; ++e)
            acc -= t2ab[((n * ob + m) * va + e) * vb + a] *
                   g.gooov_ba[((m * oa + n) * ob + i) * va + e];
      r1b[i * vb + a] += acc;
    }
  }

  // Bare DF 4-virtual ladder via build-time AOT ucc_df_ladder_primal (ZERO O(V^4)!).
  r2aa.assign(oa * oa * va * va, 0.0);
  r2ab.assign(oa * ob * va * vb, 0.0);
  r2bb.assign(ob * ob * vb * vb, 0.0);
  if (n_aux > 0) {
    const std::size_t slice_max = std::min(aux_tile, n_aux);
    std::vector<double> arena(
        ladder_aot::ucc_df_ladder_primal_arena_elements(oa, ob, va, vb, slice_max), 0.0);
    for (std::size_t p0 = 0; p0 < n_aux; p0 += aux_tile) {
      const std::size_t ps = std::min(aux_tile, n_aux - p0);
      ladder_aot::ucc_df_ladder_primal_Inputs lin{};
      lin.fit_left_alpha = g.ba_vv.data() + p0 * va * va;
      lin.fit_left_beta = g.bb_vv.data() + p0 * vb * vb;
      lin.raw_right_alpha = g.ba_vv.data() + p0 * va * va;
      lin.raw_right_beta = g.bb_vv.data() + p0 * vb * vb;
      lin.tau_aa = c.tau_aa.data();
      lin.tau_ab = c.tau_ab.data();
      lin.tau_bb = c.tau_bb.data();
      const auto lout = ladder_aot::run_ucc_df_ladder_primal_cpu(
          oa, ob, va, vb, ps, lin, arena.data(), arena.size(), &dispatch_uccsd_gemm);
      work_acc += ladder_aot::ucc_df_ladder_primal_contraction_work(oa, ob, va, vb, ps);
      for (std::size_t k = 0; k < r2aa.size(); ++k) r2aa[k] += lout.r2aa[k];
      for (std::size_t k = 0; k < r2ab.size(); ++k) r2ab[k] += lout.r2ab[k];
      for (std::size_t k = 0; k < r2bb.size(); ++k) r2bb[k] += lout.r2bb[k];
    }
  }

  // Doubles residual r2aa.
  for (std::size_t i = 0; i < oa; ++i) {
    for (std::size_t j = 0; j < oa; ++j) {
      for (std::size_t a = 0; a < va; ++a) {
        for (std::size_t b = 0; b < va; ++b) {
          const std::size_t ijab = ((i * oa + j) * va + a) * va + b;
          double acc = g.goovv_aa[ijab];
          for (std::size_t m = 0; m < oa; ++m)
            for (std::size_t n = 0; n < oa; ++n)
              acc += 0.5 * c.tau_aa[((m * oa + n) * va + a) * va + b] *
                     c.Woooo_aa[((m * oa + n) * oa + i) * oa + j];
          for (std::size_t m = 0; m < oa; ++m) {
            acc -= t1a[m * va + a] * c.X_aa[((i * oa + j) * oa + m) * va + b] -
                   t1a[m * va + b] * c.X_aa[((i * oa + j) * oa + m) * va + a];
          }
          for (std::size_t e = 0; e < va; ++e) {
            acc += t2aa[((i * oa + j) * va + a) * va + e] * c.Fvv_da[b * va + e] -
                   t2aa[((i * oa + j) * va + b) * va + e] * c.Fvv_da[a * va + e];
          }
          for (std::size_t m = 0; m < oa; ++m) {
            acc -= t2aa[((i * oa + m) * va + a) * va + b] * c.Foo_da[m * oa + j] -
                   t2aa[((j * oa + m) * va + a) * va + b] * c.Foo_da[m * oa + i];
          }
          for (std::size_t m = 0; m < oa; ++m) {
            for (std::size_t e = 0; e < va; ++e) {
              const double w_mbej = c.Wovvo_aaaa[((m * va + b) * va + e) * oa + j];
              const double w_mbei = c.Wovvo_aaaa[((m * va + b) * va + e) * oa + i];
              const double w_maej = c.Wovvo_aaaa[((m * va + a) * va + e) * oa + j];
              const double w_maei = c.Wovvo_aaaa[((m * va + a) * va + e) * oa + i];
              acc += t2aa[((i * oa + m) * va + a) * va + e] * w_mbej -
                     t2aa[((j * oa + m) * va + a) * va + e] * w_mbei -
                     t2aa[((i * oa + m) * va + b) * va + e] * w_maej +
                     t2aa[((j * oa + m) * va + b) * va + e] * w_maei;
              acc +=
                  t1a[i * va + e] * t1a[m * va + a] * g.govov_aa[((m * va + b) * oa + j) * va + e] -
                  t1a[j * va + e] * t1a[m * va + a] * g.govov_aa[((m * va + b) * oa + i) * va + e] -
                  t1a[i * va + e] * t1a[m * va + b] * g.govov_aa[((m * va + a) * oa + j) * va + e] +
                  t1a[j * va + e] * t1a[m * va + b] * g.govov_aa[((m * va + a) * oa + i) * va + e];
            }
          }
          for (std::size_t m = 0; m < ob; ++m) {
            for (std::size_t e = 0; e < vb; ++e) {
              acc += t2ab[((i * ob + m) * va + a) * vb + e] *
                         c.Wovvo_baba[((m * va + b) * vb + e) * oa + j] -
                     t2ab[((j * ob + m) * va + a) * vb + e] *
                         c.Wovvo_baba[((m * va + b) * vb + e) * oa + i] -
                     t2ab[((i * ob + m) * va + b) * vb + e] *
                         c.Wovvo_baba[((m * va + a) * vb + e) * oa + j] +
                     t2ab[((j * ob + m) * va + b) * vb + e] *
                         c.Wovvo_baba[((m * va + a) * vb + e) * oa + i];
            }
          }
          for (std::size_t e = 0; e < va; ++e) {
            acc += t1a[i * va + e] * g.govvv_aa[((j * va + e) * va + b) * va + a] -
                   t1a[j * va + e] * g.govvv_aa[((i * va + e) * va + b) * va + a];
          }
          for (std::size_t m = 0; m < oa; ++m) {
            acc -= t1a[m * va + a] * g.gooov_aa[((i * oa + j) * oa + m) * va + b] -
                   t1a[m * va + b] * g.gooov_aa[((i * oa + j) * oa + m) * va + a];
          }
          r2aa[ijab] += acc;
        }
      }
    }
  }

  // Doubles residual r2bb.
  for (std::size_t i = 0; i < ob; ++i) {
    for (std::size_t j = 0; j < ob; ++j) {
      for (std::size_t a = 0; a < vb; ++a) {
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t ijab = ((i * ob + j) * vb + a) * vb + b;
          double acc = g.goovv_bb[ijab];
          for (std::size_t m = 0; m < ob; ++m)
            for (std::size_t n = 0; n < ob; ++n)
              acc += 0.5 * c.tau_bb[((m * ob + n) * vb + a) * vb + b] *
                     c.Woooo_bb[((m * ob + n) * ob + i) * ob + j];
          for (std::size_t m = 0; m < ob; ++m) {
            acc -= t1b[m * vb + a] * c.X_bb[((i * ob + j) * ob + m) * vb + b] -
                   t1b[m * vb + b] * c.X_bb[((i * ob + j) * ob + m) * vb + a];
          }
          for (std::size_t e = 0; e < vb; ++e) {
            acc += t2bb[((i * ob + j) * vb + a) * vb + e] * c.Fvv_db[b * vb + e] -
                   t2bb[((i * ob + j) * vb + b) * vb + e] * c.Fvv_db[a * vb + e];
          }
          for (std::size_t m = 0; m < ob; ++m) {
            acc -= t2bb[((i * ob + m) * vb + a) * vb + b] * c.Foo_db[m * ob + j] -
                   t2bb[((j * ob + m) * vb + a) * vb + b] * c.Foo_db[m * ob + i];
          }
          for (std::size_t m = 0; m < ob; ++m) {
            for (std::size_t e = 0; e < vb; ++e) {
              const double w_mbej = c.Wovvo_bbbb[((m * vb + b) * vb + e) * ob + j];
              const double w_mbei = c.Wovvo_bbbb[((m * vb + b) * vb + e) * ob + i];
              const double w_maej = c.Wovvo_bbbb[((m * vb + a) * vb + e) * ob + j];
              const double w_maei = c.Wovvo_bbbb[((m * vb + a) * vb + e) * ob + i];
              acc += t2bb[((i * ob + m) * vb + a) * vb + e] * w_mbej -
                     t2bb[((j * ob + m) * vb + a) * vb + e] * w_mbei -
                     t2bb[((i * ob + m) * vb + b) * vb + e] * w_maej +
                     t2bb[((j * ob + m) * vb + b) * vb + e] * w_maei;
              acc +=
                  t1b[i * vb + e] * t1b[m * vb + a] * g.govov_bb[((m * vb + b) * ob + j) * vb + e] -
                  t1b[j * vb + e] * t1b[m * vb + a] * g.govov_bb[((m * vb + b) * ob + i) * vb + e] -
                  t1b[i * vb + e] * t1b[m * vb + b] * g.govov_bb[((m * vb + a) * ob + j) * vb + e] +
                  t1b[j * vb + e] * t1b[m * vb + b] * g.govov_bb[((m * vb + a) * ob + i) * vb + e];
            }
          }
          for (std::size_t m = 0; m < oa; ++m) {
            for (std::size_t e = 0; e < va; ++e) {
              acc += t2ab[((m * ob + i) * va + e) * vb + a] *
                         c.Wovvo_abab[((m * vb + b) * va + e) * ob + j] -
                     t2ab[((m * ob + j) * va + e) * vb + a] *
                         c.Wovvo_abab[((m * vb + b) * va + e) * ob + i] -
                     t2ab[((m * ob + i) * va + e) * vb + b] *
                         c.Wovvo_abab[((m * vb + a) * va + e) * ob + j] +
                     t2ab[((m * ob + j) * va + e) * vb + b] *
                         c.Wovvo_abab[((m * vb + a) * va + e) * ob + i];
            }
          }
          for (std::size_t e = 0; e < vb; ++e) {
            acc += t1b[i * vb + e] * g.govvv_bb[((j * vb + e) * vb + b) * vb + a] -
                   t1b[j * vb + e] * g.govvv_bb[((i * vb + e) * vb + b) * vb + a];
          }
          for (std::size_t m = 0; m < ob; ++m) {
            acc -= t1b[m * vb + a] * g.gooov_bb[((i * ob + j) * ob + m) * vb + b] -
                   t1b[m * vb + b] * g.gooov_bb[((i * ob + j) * ob + m) * vb + a];
          }
          r2bb[ijab] += acc;
        }
      }
    }
  }

  // Doubles residual r2ab (i=a, j=b, a=a, b=b).
  for (std::size_t i = 0; i < oa; ++i) {
    for (std::size_t j = 0; j < ob; ++j) {
      for (std::size_t a = 0; a < va; ++a) {
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t ijab = ((i * ob + j) * va + a) * vb + b;
          double acc = g.goovv_ab[ijab];
          for (std::size_t m = 0; m < oa; ++m)
            for (std::size_t n = 0; n < ob; ++n)
              acc += c.tau_ab[((m * ob + n) * va + a) * vb + b] *
                     c.Woooo_ab[((m * ob + n) * oa + i) * ob + j];
          for (std::size_t m = 0; m < oa; ++m)
            acc -= t1a[m * va + a] * c.X_ab1[((i * ob + j) * oa + m) * vb + b];
          for (std::size_t m = 0; m < ob; ++m)
            acc -= t1b[m * vb + b] * c.X_ab2[((i * ob + j) * ob + m) * va + a];
          for (std::size_t e = 0; e < vb; ++e)
            acc += t2ab[((i * ob + j) * va + a) * vb + e] * c.Fvv_db[b * vb + e];
          for (std::size_t e = 0; e < va; ++e)
            acc += t2ab[((i * ob + j) * va + e) * vb + b] * c.Fvv_da[a * va + e];
          for (std::size_t m = 0; m < ob; ++m)
            acc -= t2ab[((i * ob + m) * va + a) * vb + b] * c.Foo_db[m * ob + j];
          for (std::size_t m = 0; m < oa; ++m)
            acc -= t2ab[((m * ob + j) * va + a) * vb + b] * c.Foo_da[m * oa + i];
          // P(ij)P(ab) t2(i,m,a,e) Wovvo(m,b,e,j):
          // (i,j,a,b): m=a,e=a -> t2aa(i,m,a,e) Wovvo_abab(m,b,e,j); m=b,e=b -> t2ab(i,m,a,e)
          // Wovvo_bbbb(m,b,e,j)
          for (std::size_t m = 0; m < oa; ++m)
            for (std::size_t e = 0; e < va; ++e)
              acc += t2aa[((i * oa + m) * va + a) * va + e] *
                     c.Wovvo_abab[((m * vb + b) * va + e) * ob + j];
          for (std::size_t m = 0; m < ob; ++m)
            for (std::size_t e = 0; e < vb; ++e)
              acc += t2ab[((i * ob + m) * va + a) * vb + e] *
                     c.Wovvo_bbbb[((m * vb + b) * vb + e) * ob + j];
          // -(j,i,a,b): -t2(j_b, m, a_a, e) Wovvo(m, b_b, e, i_a) -> m=a,e=b: t2(j_b,m_a,a_a,e_b) =
          // -t2ab(m_a,j_b,a_a,e_b), so -(-) = +
          for (std::size_t m = 0; m < oa; ++m)
            for (std::size_t e = 0; e < vb; ++e)
              acc += t2ab[((m * ob + j) * va + a) * vb + e] *
                     c.Wovvo_abba[((m * vb + b) * vb + e) * oa + i];
          // -(i,j,b,a): -t2(i_a, m, b_b, e) Wovvo(m, a_a, e, j_b) -> m=b,e=a: t2(i_a,m_b,b_b,e_a) =
          // -t2ab(i_a,m_b,e_a,b_b), so -(-) = +
          for (std::size_t m = 0; m < ob; ++m)
            for (std::size_t e = 0; e < va; ++e)
              acc += t2ab[((i * ob + m) * va + e) * vb + b] *
                     c.Wovvo_baab[((m * va + a) * va + e) * ob + j];
          // +(j,i,b,a): +t2(j_b, m, b_b, e) Wovvo(m, a_a, e, i_a):
          //   m=b,e=b -> t2bb(j,m,b,e) Wovvo_baba(m,a,e,i); m=a,e=a -> t2ab(m,j,e,b)
          //   Wovvo_aaaa(m,a,e,i)
          for (std::size_t m = 0; m < ob; ++m)
            for (std::size_t e = 0; e < vb; ++e)
              acc += t2bb[((j * ob + m) * vb + b) * vb + e] *
                     c.Wovvo_baba[((m * va + a) * vb + e) * oa + i];
          for (std::size_t m = 0; m < oa; ++m)
            for (std::size_t e = 0; e < va; ++e)
              acc += t2ab[((m * ob + j) * va + e) * vb + b] *
                     c.Wovvo_aaaa[((m * va + a) * va + e) * oa + i];

          // P(ij)P(ab) t1(i,e) t1(m,a) govov(m,b,j,e):
          // (i,j,a,b): e=a,m=a -> govov_abba(m,b,j,e) = -goovv_ab(m,j,e,b)
          // -(j,i,a,b): e=b,m=a -> -t1b(j,e) t1a(m,a) govov_ab(m,b,i,e)
          // -(i,j,b,a): e=a,m=b -> -t1a(i,e) t1b(m,b) govov_ba(m,a,j,e)
          // +(j,i,b,a): e=b,m=b -> t1b(j,e) t1b(m,b) govov_baab(m,a,i,e) = -t1b(j,e) t1b(m,b)
          // goovv_ab(i,m,a,e)
          for (std::size_t m = 0; m < oa; ++m) {
            for (std::size_t e = 0; e < va; ++e) {
              acc -=
                  t1a[i * va + e] * t1a[m * va + a] * g.goovv_ab[((m * ob + j) * va + e) * vb + b];
            }
            for (std::size_t e = 0; e < vb; ++e) {
              acc -=
                  t1b[j * vb + e] * t1a[m * va + a] * g.govov_ab[((m * vb + b) * oa + i) * vb + e];
            }
          }
          for (std::size_t m = 0; m < ob; ++m) {
            for (std::size_t e = 0; e < va; ++e) {
              acc -=
                  t1a[i * va + e] * t1b[m * vb + b] * g.govov_ba[((m * va + a) * ob + j) * va + e];
            }
            for (std::size_t e = 0; e < vb; ++e) {
              acc -=
                  t1b[j * vb + e] * t1b[m * vb + b] * g.goovv_ab[((i * ob + m) * va + a) * vb + e];
            }
          }
          // P(ij) t1(i,e) govvv(j,e,b,a):
          // +t1a(i,e) govvv_baab(j_b, e_a, b_b, a_a) = -t1a(i,e) govvv_ba(j_b, e_a, b_b, a_a)?
          // Wait: <j_b e_a || b_b a_a> = (j_b b_b | e_a a_a) = +govvv_ba[j_b, e_a, b_b, a_a]!
          // -t1b(j,e) govvv_abba(i_a, e_b, b_b, a_a) = -(-(i_a a_a | e_b b_b)) = +t1b(j,e)
          // govvv_ab[i_a, e_b, a_a, b_b]!
          for (std::size_t e = 0; e < va; ++e)
            acc += t1a[i * va + e] * g.govvv_ba[((j * va + e) * vb + b) * va + a];
          for (std::size_t e = 0; e < vb; ++e)
            acc += t1b[j * vb + e] * g.govvv_ab[((i * vb + e) * va + a) * vb + b];
          // -P(ab) t1(m,a) gooov(i,j,m,b):
          // -t1a(m,a) gooov_ab(i,j,m,b) + t1b(m,b) gooov_abba(i_a,j_b,m_b,a_a)
          //   where gooov_abba(i_a,j_b,m_b,a_a) = -gooov_ba(j_b,i_a,m_b,a_a) -> -t1b(m,b)
          //   gooov_ba(j,i,m,a)!
          for (std::size_t m = 0; m < oa; ++m)
            acc -= t1a[m * va + a] * g.gooov_ab[((i * ob + j) * oa + m) * vb + b];
          for (std::size_t m = 0; m < ob; ++m)
            acc -= t1b[m * vb + b] * g.gooov_ba[((j * oa + i) * ob + m) * va + a];
          r2ab[ijab] += acc;
        }
      }
    }
  }
}

// Exact reverse-mode VJP of eval_uccsd_residuals wrt amplitudes (t1a, t1b, t2aa, t2ab, t2bb)
// and optionally wrt integrals (bg != nullptr). Uses build-time AOT `ucc_df_ladder_tau_vjp` and
// `ucc_df_ladder_factor_vjp` (ZERO dense O(V^4) ERI allocation!).
void uccsd_residual_vjp(const UccsdIntegrals& g, const UccsdIntermediates& c,
                        const std::vector<double>& t1a, const std::vector<double>& t1b,
                        const std::vector<double>& t2aa, const std::vector<double>& t2ab,
                        const std::vector<double>& t2bb, const std::vector<double>& bar_r1a,
                        const std::vector<double>& bar_r1b, const std::vector<double>& bar_r2aa,
                        const std::vector<double>& bar_r2ab, const std::vector<double>& bar_r2bb,
                        std::size_t aux_tile, std::vector<double>& bar_t1a,
                        std::vector<double>& bar_t1b, std::vector<double>& bar_t2aa,
                        std::vector<double>& bar_t2ab, std::vector<double>& bar_t2bb,
                        UccsdIntegralCotangents* bg, std::size_t& work_acc) {
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_aot;
  const std::size_t oa = g.oa, ob = g.ob, va = g.va, vb = g.vb, n_aux = g.n_aux;
  const bool do_p = (bg != nullptr);

  bar_t1a.assign(oa * va, 0.0);
  bar_t1b.assign(ob * vb, 0.0);
  bar_t2aa.assign(oa * oa * va * va, 0.0);
  bar_t2ab.assign(oa * ob * va * vb, 0.0);
  bar_t2bb.assign(ob * ob * vb * vb, 0.0);

  std::vector<double> bar_tau_aa(oa * oa * va * va, 0.0);
  std::vector<double> bar_tau_bb(ob * ob * vb * vb, 0.0);
  std::vector<double> bar_tau_ab(oa * ob * va * vb, 0.0);
  std::vector<double> bar_tauh_aa(oa * oa * va * va, 0.0);
  std::vector<double> bar_tauh_bb(ob * ob * vb * vb, 0.0);
  std::vector<double> bar_tauh_ab(oa * ob * va * vb, 0.0);

  std::vector<double> bar_Fvv_a(va * va, 0.0), bar_Fvv_b(vb * vb, 0.0);
  std::vector<double> bar_Foo_a(oa * oa, 0.0), bar_Foo_b(ob * ob, 0.0);
  std::vector<double> bar_Fov_a(oa * va, 0.0), bar_Fov_b(ob * vb, 0.0);
  std::vector<double> bar_Fvv_da(va * va, 0.0), bar_Fvv_db(vb * vb, 0.0);
  std::vector<double> bar_Foo_da(oa * oa, 0.0), bar_Foo_db(ob * ob, 0.0);
  std::vector<double> bar_Woooo_aa(c.Woooo_aa.size(), 0.0);
  std::vector<double> bar_Woooo_bb(c.Woooo_bb.size(), 0.0);
  std::vector<double> bar_Woooo_ab(c.Woooo_ab.size(), 0.0);
  std::vector<double> bar_Wovvo_aaaa(c.Wovvo_aaaa.size(), 0.0);
  std::vector<double> bar_Wovvo_bbbb(c.Wovvo_bbbb.size(), 0.0);
  std::vector<double> bar_Wovvo_abab(c.Wovvo_abab.size(), 0.0);
  std::vector<double> bar_Wovvo_baba(c.Wovvo_baba.size(), 0.0);
  std::vector<double> bar_Wovvo_abba(c.Wovvo_abba.size(), 0.0);
  std::vector<double> bar_Wovvo_baab(c.Wovvo_baab.size(), 0.0);
  std::vector<double> bar_X_aa(c.X_aa.size(), 0.0);
  std::vector<double> bar_X_bb(c.X_bb.size(), 0.0);
  std::vector<double> bar_X_ab1(c.X_ab1.size(), 0.0);
  std::vector<double> bar_X_ab2(c.X_ab2.size(), 0.0);

  // 1. Bare DF virtual ladder VJP via build-time AOT kernels (ZERO O(V^4)!).
  if (n_aux > 0) {
    const std::size_t slice_max = std::min(aux_tile, n_aux);
    const std::size_t arena_tau_sz =
        ladder_aot::ucc_df_ladder_tau_vjp_arena_elements(oa, ob, va, vb, slice_max);
    const std::size_t arena_fac_sz =
        do_p ? ladder_aot::ucc_df_ladder_factor_vjp_arena_elements(oa, ob, va, vb, slice_max) : 0;
    std::vector<double> arena(std::max(arena_tau_sz, arena_fac_sz), 0.0);
    for (std::size_t p0 = 0; p0 < n_aux; p0 += aux_tile) {
      const std::size_t ps = std::min(aux_tile, n_aux - p0);
      ladder_aot::ucc_df_ladder_tau_vjp_Inputs tin{};
      tin.bar_r2aa = bar_r2aa.data();
      tin.bar_r2ab = bar_r2ab.data();
      tin.bar_r2bb = bar_r2bb.data();
      tin.fit_left_alpha = g.ba_vv.data() + p0 * va * va;
      tin.fit_left_beta = g.bb_vv.data() + p0 * vb * vb;
      tin.raw_right_alpha = g.ba_vv.data() + p0 * va * va;
      tin.raw_right_beta = g.bb_vv.data() + p0 * vb * vb;
      const auto tout = ladder_aot::run_ucc_df_ladder_tau_vjp_cpu(
          oa, ob, va, vb, ps, tin, arena.data(), arena.size(), &dispatch_uccsd_gemm);
      work_acc += ladder_aot::ucc_df_ladder_tau_vjp_contraction_work(oa, ob, va, vb, ps);
      for (std::size_t k = 0; k < bar_tau_aa.size(); ++k) bar_tau_aa[k] += tout.bar_tau_aa[k];
      for (std::size_t k = 0; k < bar_tau_ab.size(); ++k) bar_tau_ab[k] += tout.bar_tau_ab[k];
      for (std::size_t k = 0; k < bar_tau_bb.size(); ++k) bar_tau_bb[k] += tout.bar_tau_bb[k];
      if (do_p) {
        ladder_aot::ucc_df_ladder_factor_vjp_Inputs fin{};
        fin.bar_r2aa = bar_r2aa.data();
        fin.bar_r2ab = bar_r2ab.data();
        fin.bar_r2bb = bar_r2bb.data();
        fin.fit_left_alpha = g.ba_vv.data() + p0 * va * va;
        fin.fit_left_beta = g.bb_vv.data() + p0 * vb * vb;
        fin.raw_right_alpha = g.ba_vv.data() + p0 * va * va;
        fin.raw_right_beta = g.bb_vv.data() + p0 * vb * vb;
        fin.tau_aa = c.tau_aa.data();
        fin.tau_ab = c.tau_ab.data();
        fin.tau_bb = c.tau_bb.data();
        const auto fout = ladder_aot::run_ucc_df_ladder_factor_vjp_cpu(
            oa, ob, va, vb, ps, fin, arena.data(), arena.size(), &dispatch_uccsd_gemm);
        work_acc += ladder_aot::ucc_df_ladder_factor_vjp_contraction_work(oa, ob, va, vb, ps);
        double* dsta = bg->bar_ba_vv.data() + p0 * va * va;
        for (std::size_t k = 0; k < ps * va * va; ++k) {
          dsta[k] += fout.bar_fit_left_alpha[k] + fout.bar_raw_right_alpha[k];
        }
        double* dstb = bg->bar_bb_vv.data() + p0 * vb * vb;
        for (std::size_t k = 0; k < ps * vb * vb; ++k) {
          dstb[k] += fout.bar_fit_left_beta[k] + fout.bar_raw_right_beta[k];
        }
      }
    }
  }

  // 2. Backprop r2aa.
  for (std::size_t i = 0; i < oa; ++i) {
    for (std::size_t j = 0; j < oa; ++j) {
      for (std::size_t a = 0; a < va; ++a) {
        for (std::size_t b = 0; b < va; ++b) {
          const std::size_t ijab = ((i * oa + j) * va + a) * va + b;
          const double w = bar_r2aa[ijab];
          if (w == 0.0) continue;
          if (do_p) bg->bar_goovv_aa[ijab] += w;
          for (std::size_t m = 0; m < oa; ++m)
            for (std::size_t n = 0; n < oa; ++n) {
              const std::size_t mnab = ((m * oa + n) * va + a) * va + b;
              const std::size_t mnij = ((m * oa + n) * oa + i) * oa + j;
              bar_tau_aa[mnab] += 0.5 * w * c.Woooo_aa[mnij];
              bar_Woooo_aa[mnij] += 0.5 * w * c.tau_aa[mnab];
            }
          for (std::size_t m = 0; m < oa; ++m) {
            const std::size_t ijmb = ((i * oa + j) * oa + m) * va + b;
            const std::size_t ijma = ((i * oa + j) * oa + m) * va + a;
            bar_t1a[m * va + a] -= w * c.X_aa[ijmb];
            bar_X_aa[ijmb] -= w * t1a[m * va + a];
            bar_t1a[m * va + b] += w * c.X_aa[ijma];
            bar_X_aa[ijma] += w * t1a[m * va + b];
          }
          for (std::size_t e = 0; e < va; ++e) {
            const std::size_t ijae = ((i * oa + j) * va + a) * va + e;
            const std::size_t ijbe = ((i * oa + j) * va + b) * va + e;
            bar_t2aa[ijae] += w * c.Fvv_da[b * va + e];
            bar_Fvv_da[b * va + e] += w * t2aa[ijae];
            bar_t2aa[ijbe] -= w * c.Fvv_da[a * va + e];
            bar_Fvv_da[a * va + e] -= w * t2aa[ijbe];
          }
          for (std::size_t m = 0; m < oa; ++m) {
            const std::size_t imab = ((i * oa + m) * va + a) * va + b;
            const std::size_t jmab = ((j * oa + m) * va + a) * va + b;
            bar_t2aa[imab] -= w * c.Foo_da[m * oa + j];
            bar_Foo_da[m * oa + j] -= w * t2aa[imab];
            bar_t2aa[jmab] += w * c.Foo_da[m * oa + i];
            bar_Foo_da[m * oa + i] += w * t2aa[jmab];
          }
          for (std::size_t m = 0; m < oa; ++m) {
            for (std::size_t e = 0; e < va; ++e) {
              const std::size_t imae = ((i * oa + m) * va + a) * va + e;
              const std::size_t jmae = ((j * oa + m) * va + a) * va + e;
              const std::size_t imbe = ((i * oa + m) * va + b) * va + e;
              const std::size_t jmbe = ((j * oa + m) * va + b) * va + e;
              const std::size_t wmbej = ((m * va + b) * va + e) * oa + j;
              const std::size_t wmbei = ((m * va + b) * va + e) * oa + i;
              const std::size_t wmaej = ((m * va + a) * va + e) * oa + j;
              const std::size_t wmaei = ((m * va + a) * va + e) * oa + i;
              bar_t2aa[imae] += w * c.Wovvo_aaaa[wmbej];
              bar_Wovvo_aaaa[wmbej] += w * t2aa[imae];
              bar_t2aa[jmae] -= w * c.Wovvo_aaaa[wmbei];
              bar_Wovvo_aaaa[wmbei] -= w * t2aa[jmae];
              bar_t2aa[imbe] -= w * c.Wovvo_aaaa[wmaej];
              bar_Wovvo_aaaa[wmaej] -= w * t2aa[imbe];
              bar_t2aa[jmbe] += w * c.Wovvo_aaaa[wmaei];
              bar_Wovvo_aaaa[wmaei] += w * t2aa[jmbe];

              const std::size_t gmbje = ((m * va + b) * oa + j) * va + e;
              const std::size_t gmbie = ((m * va + b) * oa + i) * va + e;
              const std::size_t gmaje = ((m * va + a) * oa + j) * va + e;
              const std::size_t gmaie = ((m * va + a) * oa + i) * va + e;
              bar_t1a[i * va + e] +=
                  w * t1a[m * va + a] * g.govov_aa[gmbje] - w * t1a[m * va + b] * g.govov_aa[gmaje];
              bar_t1a[j * va + e] -=
                  w * t1a[m * va + a] * g.govov_aa[gmbie] - w * t1a[m * va + b] * g.govov_aa[gmaie];
              bar_t1a[m * va + a] +=
                  w * t1a[i * va + e] * g.govov_aa[gmbje] - w * t1a[j * va + e] * g.govov_aa[gmbie];
              bar_t1a[m * va + b] -=
                  w * t1a[i * va + e] * g.govov_aa[gmaje] - w * t1a[j * va + e] * g.govov_aa[gmaie];
              if (do_p) {
                bg->bar_govov_aa[gmbje] += w * t1a[i * va + e] * t1a[m * va + a];
                bg->bar_govov_aa[gmbie] -= w * t1a[j * va + e] * t1a[m * va + a];
                bg->bar_govov_aa[gmaje] -= w * t1a[i * va + e] * t1a[m * va + b];
                bg->bar_govov_aa[gmaie] += w * t1a[j * va + e] * t1a[m * va + b];
              }
            }
          }
          for (std::size_t m = 0; m < ob; ++m) {
            for (std::size_t e = 0; e < vb; ++e) {
              const std::size_t imae = ((i * ob + m) * va + a) * vb + e;
              const std::size_t jmae = ((j * ob + m) * va + a) * vb + e;
              const std::size_t imbe = ((i * ob + m) * va + b) * vb + e;
              const std::size_t jmbe = ((j * ob + m) * va + b) * vb + e;
              const std::size_t wmbej = ((m * va + b) * vb + e) * oa + j;
              const std::size_t wmbei = ((m * va + b) * vb + e) * oa + i;
              const std::size_t wmaej = ((m * va + a) * vb + e) * oa + j;
              const std::size_t wmaei = ((m * va + a) * vb + e) * oa + i;
              bar_t2ab[imae] += w * c.Wovvo_baba[wmbej];
              bar_Wovvo_baba[wmbej] += w * t2ab[imae];
              bar_t2ab[jmae] -= w * c.Wovvo_baba[wmbei];
              bar_Wovvo_baba[wmbei] -= w * t2ab[jmae];
              bar_t2ab[imbe] -= w * c.Wovvo_baba[wmaej];
              bar_Wovvo_baba[wmaej] -= w * t2ab[imbe];
              bar_t2ab[jmbe] += w * c.Wovvo_baba[wmaei];
              bar_Wovvo_baba[wmaei] += w * t2ab[jmbe];
            }
          }
          for (std::size_t e = 0; e < va; ++e) {
            const std::size_t jeba = ((j * va + e) * va + b) * va + a;
            const std::size_t ieba = ((i * va + e) * va + b) * va + a;
            bar_t1a[i * va + e] += w * g.govvv_aa[jeba];
            bar_t1a[j * va + e] -= w * g.govvv_aa[ieba];
            if (do_p) {
              bg->bar_govvv_aa[jeba] += w * t1a[i * va + e];
              bg->bar_govvv_aa[ieba] -= w * t1a[j * va + e];
            }
          }
          for (std::size_t m = 0; m < oa; ++m) {
            const std::size_t ijmb = ((i * oa + j) * oa + m) * va + b;
            const std::size_t ijma = ((i * oa + j) * oa + m) * va + a;
            bar_t1a[m * va + a] -= w * g.gooov_aa[ijmb];
            bar_t1a[m * va + b] += w * g.gooov_aa[ijma];
            if (do_p) {
              bg->bar_gooov_aa[ijmb] -= w * t1a[m * va + a];
              bg->bar_gooov_aa[ijma] += w * t1a[m * va + b];
            }
          }
        }
      }
    }
  }

  // 3. Backprop r2bb.
  for (std::size_t i = 0; i < ob; ++i) {
    for (std::size_t j = 0; j < ob; ++j) {
      for (std::size_t a = 0; a < vb; ++a) {
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t ijab = ((i * ob + j) * vb + a) * vb + b;
          const double w = bar_r2bb[ijab];
          if (w == 0.0) continue;
          if (do_p) bg->bar_goovv_bb[ijab] += w;
          for (std::size_t m = 0; m < ob; ++m)
            for (std::size_t n = 0; n < ob; ++n) {
              const std::size_t mnab = ((m * ob + n) * vb + a) * vb + b;
              const std::size_t mnij = ((m * ob + n) * ob + i) * ob + j;
              bar_tau_bb[mnab] += 0.5 * w * c.Woooo_bb[mnij];
              bar_Woooo_bb[mnij] += 0.5 * w * c.tau_bb[mnab];
            }
          for (std::size_t m = 0; m < ob; ++m) {
            const std::size_t ijmb = ((i * ob + j) * ob + m) * vb + b;
            const std::size_t ijma = ((i * ob + j) * ob + m) * vb + a;
            bar_t1b[m * vb + a] -= w * c.X_bb[ijmb];
            bar_X_bb[ijmb] -= w * t1b[m * vb + a];
            bar_t1b[m * vb + b] += w * c.X_bb[ijma];
            bar_X_bb[ijma] += w * t1b[m * vb + b];
          }
          for (std::size_t e = 0; e < vb; ++e) {
            const std::size_t ijae = ((i * ob + j) * vb + a) * vb + e;
            const std::size_t ijbe = ((i * ob + j) * vb + b) * vb + e;
            bar_t2bb[ijae] += w * c.Fvv_db[b * vb + e];
            bar_Fvv_db[b * vb + e] += w * t2bb[ijae];
            bar_t2bb[ijbe] -= w * c.Fvv_db[a * vb + e];
            bar_Fvv_db[a * vb + e] -= w * t2bb[ijbe];
          }
          for (std::size_t m = 0; m < ob; ++m) {
            const std::size_t imab = ((i * ob + m) * vb + a) * vb + b;
            const std::size_t jmab = ((j * ob + m) * vb + a) * vb + b;
            bar_t2bb[imab] -= w * c.Foo_db[m * ob + j];
            bar_Foo_db[m * ob + j] -= w * t2bb[imab];
            bar_t2bb[jmab] += w * c.Foo_db[m * ob + i];
            bar_Foo_db[m * ob + i] += w * t2bb[jmab];
          }
          for (std::size_t m = 0; m < ob; ++m) {
            for (std::size_t e = 0; e < vb; ++e) {
              const std::size_t imae = ((i * ob + m) * vb + a) * vb + e;
              const std::size_t jmae = ((j * ob + m) * vb + a) * vb + e;
              const std::size_t imbe = ((i * ob + m) * vb + b) * vb + e;
              const std::size_t jmbe = ((j * ob + m) * vb + b) * vb + e;
              const std::size_t wmbej = ((m * vb + b) * vb + e) * ob + j;
              const std::size_t wmbei = ((m * vb + b) * vb + e) * ob + i;
              const std::size_t wmaej = ((m * vb + a) * vb + e) * ob + j;
              const std::size_t wmaei = ((m * vb + a) * vb + e) * ob + i;
              bar_t2bb[imae] += w * c.Wovvo_bbbb[wmbej];
              bar_Wovvo_bbbb[wmbej] += w * t2bb[imae];
              bar_t2bb[jmae] -= w * c.Wovvo_bbbb[wmbei];
              bar_Wovvo_bbbb[wmbei] -= w * t2bb[jmae];
              bar_t2bb[imbe] -= w * c.Wovvo_bbbb[wmaej];
              bar_Wovvo_bbbb[wmaej] -= w * t2bb[imbe];
              bar_t2bb[jmbe] += w * c.Wovvo_bbbb[wmaei];
              bar_Wovvo_bbbb[wmaei] += w * t2bb[jmbe];

              const std::size_t gmbje = ((m * vb + b) * ob + j) * vb + e;
              const std::size_t gmbie = ((m * vb + b) * ob + i) * vb + e;
              const std::size_t gmaje = ((m * vb + a) * ob + j) * vb + e;
              const std::size_t gmaie = ((m * vb + a) * ob + i) * vb + e;
              bar_t1b[i * vb + e] +=
                  w * t1b[m * vb + a] * g.govov_bb[gmbje] - w * t1b[m * vb + b] * g.govov_bb[gmaje];
              bar_t1b[j * vb + e] -=
                  w * t1b[m * vb + a] * g.govov_bb[gmbie] - w * t1b[m * vb + b] * g.govov_bb[gmaie];
              bar_t1b[m * vb + a] +=
                  w * t1b[i * vb + e] * g.govov_bb[gmbje] - w * t1b[j * vb + e] * g.govov_bb[gmbie];
              bar_t1b[m * vb + b] -=
                  w * t1b[i * vb + e] * g.govov_bb[gmaje] - w * t1b[j * vb + e] * g.govov_bb[gmaie];
              if (do_p) {
                bg->bar_govov_bb[gmbje] += w * t1b[i * vb + e] * t1b[m * vb + a];
                bg->bar_govov_bb[gmbie] -= w * t1b[j * vb + e] * t1b[m * vb + a];
                bg->bar_govov_bb[gmaje] -= w * t1b[i * vb + e] * t1b[m * vb + b];
                bg->bar_govov_bb[gmaie] += w * t1b[j * vb + e] * t1b[m * vb + b];
              }
            }
          }
          for (std::size_t m = 0; m < oa; ++m) {
            for (std::size_t e = 0; e < va; ++e) {
              const std::size_t miae = ((m * ob + i) * va + e) * vb + a;
              const std::size_t mjae = ((m * ob + j) * va + e) * vb + a;
              const std::size_t mibe = ((m * ob + i) * va + e) * vb + b;
              const std::size_t mjbe = ((m * ob + j) * va + e) * vb + b;
              const std::size_t wmbej = ((m * vb + b) * va + e) * ob + j;
              const std::size_t wmbei = ((m * vb + b) * va + e) * ob + i;
              const std::size_t wmaej = ((m * vb + a) * va + e) * ob + j;
              const std::size_t wmaei = ((m * vb + a) * va + e) * ob + i;
              bar_t2ab[miae] += w * c.Wovvo_abab[wmbej];
              bar_Wovvo_abab[wmbej] += w * t2ab[miae];
              bar_t2ab[mjae] -= w * c.Wovvo_abab[wmbei];
              bar_Wovvo_abab[wmbei] -= w * t2ab[mjae];
              bar_t2ab[mibe] -= w * c.Wovvo_abab[wmaej];
              bar_Wovvo_abab[wmaej] -= w * t2ab[mibe];
              bar_t2ab[mjbe] += w * c.Wovvo_abab[wmaei];
              bar_Wovvo_abab[wmaei] += w * t2ab[mjbe];
            }
          }
          for (std::size_t e = 0; e < vb; ++e) {
            const std::size_t jeba = ((j * vb + e) * vb + b) * vb + a;
            const std::size_t ieba = ((i * vb + e) * vb + b) * vb + a;
            bar_t1b[i * vb + e] += w * g.govvv_bb[jeba];
            bar_t1b[j * vb + e] -= w * g.govvv_bb[ieba];
            if (do_p) {
              bg->bar_govvv_bb[jeba] += w * t1b[i * vb + e];
              bg->bar_govvv_bb[ieba] -= w * t1b[j * vb + e];
            }
          }
          for (std::size_t m = 0; m < ob; ++m) {
            const std::size_t ijmb = ((i * ob + j) * ob + m) * vb + b;
            const std::size_t ijma = ((i * ob + j) * ob + m) * vb + a;
            bar_t1b[m * vb + a] -= w * g.gooov_bb[ijmb];
            bar_t1b[m * vb + b] += w * g.gooov_bb[ijma];
            if (do_p) {
              bg->bar_gooov_bb[ijmb] -= w * t1b[m * vb + a];
              bg->bar_gooov_bb[ijma] += w * t1b[m * vb + b];
            }
          }
        }
      }
    }
  }

  // 4. Backprop r2ab.
  for (std::size_t i = 0; i < oa; ++i) {
    for (std::size_t j = 0; j < ob; ++j) {
      for (std::size_t a = 0; a < va; ++a) {
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t ijab = ((i * ob + j) * va + a) * vb + b;
          const double w = bar_r2ab[ijab];
          if (w == 0.0) continue;
          if (do_p) bg->bar_goovv_ab[ijab] += w;
          for (std::size_t m = 0; m < oa; ++m)
            for (std::size_t n = 0; n < ob; ++n) {
              const std::size_t mnab = ((m * ob + n) * va + a) * vb + b;
              const std::size_t mnij = ((m * ob + n) * oa + i) * ob + j;
              bar_tau_ab[mnab] += w * c.Woooo_ab[mnij];
              bar_Woooo_ab[mnij] += w * c.tau_ab[mnab];
            }
          for (std::size_t m = 0; m < oa; ++m) {
            const std::size_t idx = ((i * ob + j) * oa + m) * vb + b;
            bar_t1a[m * va + a] -= w * c.X_ab1[idx];
            bar_X_ab1[idx] -= w * t1a[m * va + a];
          }
          for (std::size_t m = 0; m < ob; ++m) {
            const std::size_t idx = ((i * ob + j) * ob + m) * va + a;
            bar_t1b[m * vb + b] -= w * c.X_ab2[idx];
            bar_X_ab2[idx] -= w * t1b[m * vb + b];
          }
          for (std::size_t e = 0; e < vb; ++e) {
            const std::size_t idx = ((i * ob + j) * va + a) * vb + e;
            bar_t2ab[idx] += w * c.Fvv_db[b * vb + e];
            bar_Fvv_db[b * vb + e] += w * t2ab[idx];
          }
          for (std::size_t e = 0; e < va; ++e) {
            const std::size_t idx = ((i * ob + j) * va + e) * vb + b;
            bar_t2ab[idx] += w * c.Fvv_da[a * va + e];
            bar_Fvv_da[a * va + e] += w * t2ab[idx];
          }
          for (std::size_t m = 0; m < ob; ++m) {
            const std::size_t idx = ((i * ob + m) * va + a) * vb + b;
            bar_t2ab[idx] -= w * c.Foo_db[m * ob + j];
            bar_Foo_db[m * ob + j] -= w * t2ab[idx];
          }
          for (std::size_t m = 0; m < oa; ++m) {
            const std::size_t idx = ((m * ob + j) * va + a) * vb + b;
            bar_t2ab[idx] -= w * c.Foo_da[m * oa + i];
            bar_Foo_da[m * oa + i] -= w * t2ab[idx];
          }
          for (std::size_t m = 0; m < oa; ++m)
            for (std::size_t e = 0; e < va; ++e) {
              const std::size_t ti = ((i * oa + m) * va + a) * va + e;
              const std::size_t wi = ((m * vb + b) * va + e) * ob + j;
              bar_t2aa[ti] += w * c.Wovvo_abab[wi];
              bar_Wovvo_abab[wi] += w * t2aa[ti];
            }
          for (std::size_t m = 0; m < ob; ++m)
            for (std::size_t e = 0; e < vb; ++e) {
              const std::size_t ti = ((i * ob + m) * va + a) * vb + e;
              const std::size_t wi = ((m * vb + b) * vb + e) * ob + j;
              bar_t2ab[ti] += w * c.Wovvo_bbbb[wi];
              bar_Wovvo_bbbb[wi] += w * t2ab[ti];
            }
          for (std::size_t m = 0; m < oa; ++m)
            for (std::size_t e = 0; e < vb; ++e) {
              const std::size_t ti = ((m * ob + j) * va + a) * vb + e;
              const std::size_t wi = ((m * vb + b) * vb + e) * oa + i;
              bar_t2ab[ti] += w * c.Wovvo_abba[wi];
              bar_Wovvo_abba[wi] += w * t2ab[ti];
            }
          for (std::size_t m = 0; m < ob; ++m)
            for (std::size_t e = 0; e < va; ++e) {
              const std::size_t ti = ((i * ob + m) * va + e) * vb + b;
              const std::size_t wi = ((m * va + a) * va + e) * ob + j;
              bar_t2ab[ti] += w * c.Wovvo_baab[wi];
              bar_Wovvo_baab[wi] += w * t2ab[ti];
            }
          for (std::size_t m = 0; m < ob; ++m)
            for (std::size_t e = 0; e < vb; ++e) {
              const std::size_t ti = ((j * ob + m) * vb + b) * vb + e;
              const std::size_t wi = ((m * va + a) * vb + e) * oa + i;
              bar_t2bb[ti] += w * c.Wovvo_baba[wi];
              bar_Wovvo_baba[wi] += w * t2bb[ti];
            }
          for (std::size_t m = 0; m < oa; ++m)
            for (std::size_t e = 0; e < va; ++e) {
              const std::size_t ti = ((m * ob + j) * va + e) * vb + b;
              const std::size_t wi = ((m * va + a) * va + e) * oa + i;
              bar_t2ab[ti] += w * c.Wovvo_aaaa[wi];
              bar_Wovvo_aaaa[wi] += w * t2ab[ti];
            }
          for (std::size_t m = 0; m < oa; ++m) {
            for (std::size_t e = 0; e < va; ++e) {
              const std::size_t gi = ((m * ob + j) * va + e) * vb + b;
              bar_t1a[i * va + e] -= w * t1a[m * va + a] * g.goovv_ab[gi];
              bar_t1a[m * va + a] -= w * t1a[i * va + e] * g.goovv_ab[gi];
              if (do_p) bg->bar_goovv_ab[gi] -= w * t1a[i * va + e] * t1a[m * va + a];
            }
            for (std::size_t e = 0; e < vb; ++e) {
              const std::size_t gi = ((m * vb + b) * oa + i) * vb + e;
              bar_t1b[j * vb + e] -= w * t1a[m * va + a] * g.govov_ab[gi];
              bar_t1a[m * va + a] -= w * t1b[j * vb + e] * g.govov_ab[gi];
              if (do_p) bg->bar_govov_ab[gi] -= w * t1b[j * vb + e] * t1a[m * va + a];
            }
          }
          for (std::size_t m = 0; m < ob; ++m) {
            for (std::size_t e = 0; e < va; ++e) {
              const std::size_t gi = ((m * va + a) * ob + j) * va + e;
              bar_t1a[i * va + e] -= w * t1b[m * vb + b] * g.govov_ba[gi];
              bar_t1b[m * vb + b] -= w * t1a[i * va + e] * g.govov_ba[gi];
              if (do_p) bg->bar_govov_ba[gi] -= w * t1a[i * va + e] * t1b[m * vb + b];
            }
            for (std::size_t e = 0; e < vb; ++e) {
              const std::size_t gi = ((i * ob + m) * va + a) * vb + e;
              bar_t1b[j * vb + e] -= w * t1b[m * vb + b] * g.goovv_ab[gi];
              bar_t1b[m * vb + b] -= w * t1b[j * vb + e] * g.goovv_ab[gi];
              if (do_p) bg->bar_goovv_ab[gi] -= w * t1b[j * vb + e] * t1b[m * vb + b];
            }
          }
          for (std::size_t e = 0; e < va; ++e) {
            const std::size_t gi = ((j * va + e) * vb + b) * va + a;
            bar_t1a[i * va + e] += w * g.govvv_ba[gi];
            if (do_p) bg->bar_govvv_ba[gi] += w * t1a[i * va + e];
          }
          for (std::size_t e = 0; e < vb; ++e) {
            const std::size_t gi = ((i * vb + e) * va + a) * vb + b;
            bar_t1b[j * vb + e] += w * g.govvv_ab[gi];
            if (do_p) bg->bar_govvv_ab[gi] += w * t1b[j * vb + e];
          }
          for (std::size_t m = 0; m < oa; ++m) {
            const std::size_t gi = ((i * ob + j) * oa + m) * vb + b;
            bar_t1a[m * va + a] -= w * g.gooov_ab[gi];
            if (do_p) bg->bar_gooov_ab[gi] -= w * t1a[m * va + a];
          }
          for (std::size_t m = 0; m < ob; ++m) {
            const std::size_t gi = ((j * oa + i) * ob + m) * va + a;
            bar_t1b[m * vb + b] -= w * g.gooov_ba[gi];
            if (do_p) bg->bar_gooov_ba[gi] -= w * t1b[m * vb + b];
          }
        }
      }
    }
  }

  // 5. Backprop r1a and r1b.
  for (std::size_t i = 0; i < oa; ++i) {
    for (std::size_t a = 0; a < va; ++a) {
      const double w = bar_r1a[i * va + a];
      if (w == 0.0) continue;
      if (do_p) bg->bar_fov_a[i * va + a] += w;
      for (std::size_t e = 0; e < va; ++e) {
        bar_t1a[i * va + e] += w * c.Fvv_a[a * va + e];
        bar_Fvv_a[a * va + e] += w * t1a[i * va + e];
      }
      for (std::size_t m = 0; m < oa; ++m) {
        bar_t1a[m * va + a] -= w * c.Foo_a[m * oa + i];
        bar_Foo_a[m * oa + i] -= w * t1a[m * va + a];
      }
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t e = 0; e < va; ++e) {
          const std::size_t ti = ((i * oa + m) * va + a) * va + e;
          const std::size_t gi = ((m * va + a) * oa + i) * va + e;
          bar_t2aa[ti] += w * c.Fov_a[m * va + e];
          bar_Fov_a[m * va + e] += w * t2aa[ti];
          bar_t1a[m * va + e] -= w * g.govov_aa[gi];
          if (do_p) bg->bar_govov_aa[gi] -= w * t1a[m * va + e];
        }
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t e = 0; e < vb; ++e) {
          const std::size_t ti = ((i * ob + m) * va + a) * vb + e;
          bar_t2ab[ti] += w * c.Fov_b[m * vb + e];
          bar_Fov_b[m * vb + e] += w * t2ab[ti];
          bar_t1b[m * vb + e] += w * g.goovv_ab[ti];
          if (do_p) bg->bar_goovv_ab[ti] += w * t1b[m * vb + e];
        }
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t e = 0; e < va; ++e)
          for (std::size_t f = 0; f < va; ++f) {
            const std::size_t ti = ((i * oa + m) * va + e) * va + f;
            const std::size_t gi = ((m * va + a) * va + e) * va + f;
            bar_t2aa[ti] -= 0.5 * w * g.govvv_aa[gi];
            if (do_p) bg->bar_govvv_aa[gi] -= 0.5 * w * t2aa[ti];
          }
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t e = 0; e < va; ++e)
          for (std::size_t f = 0; f < vb; ++f) {
            const std::size_t ti = ((i * ob + m) * va + e) * vb + f;
            const std::size_t gi = ((m * va + a) * vb + f) * va + e;
            bar_t2ab[ti] += w * g.govvv_ba[gi];
            if (do_p) bg->bar_govvv_ba[gi] += w * t2ab[ti];
          }
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t n = 0; n < oa; ++n)
          for (std::size_t e = 0; e < va; ++e) {
            const std::size_t ti = ((m * oa + n) * va + a) * va + e;
            const std::size_t gi = ((m * oa + n) * oa + i) * va + e;
            bar_t2aa[ti] -= 0.5 * w * g.gooov_aa[gi];
            if (do_p) bg->bar_gooov_aa[gi] -= 0.5 * w * t2aa[ti];
          }
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t n = 0; n < ob; ++n)
          for (std::size_t e = 0; e < vb; ++e) {
            const std::size_t ti = ((m * ob + n) * va + a) * vb + e;
            const std::size_t gi = ((m * ob + n) * oa + i) * vb + e;
            bar_t2ab[ti] -= w * g.gooov_ab[gi];
            if (do_p) bg->bar_gooov_ab[gi] -= w * t2ab[ti];
          }
    }
  }

  for (std::size_t i = 0; i < ob; ++i) {
    for (std::size_t a = 0; a < vb; ++a) {
      const double w = bar_r1b[i * vb + a];
      if (w == 0.0) continue;
      if (do_p) bg->bar_fov_b[i * vb + a] += w;
      for (std::size_t e = 0; e < vb; ++e) {
        bar_t1b[i * vb + e] += w * c.Fvv_b[a * vb + e];
        bar_Fvv_b[a * vb + e] += w * t1b[i * vb + e];
      }
      for (std::size_t m = 0; m < ob; ++m) {
        bar_t1b[m * vb + a] -= w * c.Foo_b[m * ob + i];
        bar_Foo_b[m * ob + i] -= w * t1b[m * vb + a];
      }
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t e = 0; e < vb; ++e) {
          const std::size_t ti = ((i * ob + m) * vb + a) * vb + e;
          const std::size_t gi = ((m * vb + a) * ob + i) * vb + e;
          bar_t2bb[ti] += w * c.Fov_b[m * vb + e];
          bar_Fov_b[m * vb + e] += w * t2bb[ti];
          bar_t1b[m * vb + e] -= w * g.govov_bb[gi];
          if (do_p) bg->bar_govov_bb[gi] -= w * t1b[m * vb + e];
        }
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t e = 0; e < va; ++e) {
          const std::size_t ti = ((m * ob + i) * va + e) * vb + a;
          bar_t2ab[ti] += w * c.Fov_a[m * va + e];
          bar_Fov_a[m * va + e] += w * t2ab[ti];
          bar_t1a[m * va + e] += w * g.goovv_ab[ti];
          if (do_p) bg->bar_goovv_ab[ti] += w * t1a[m * va + e];
        }
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t e = 0; e < vb; ++e)
          for (std::size_t f = 0; f < vb; ++f) {
            const std::size_t ti = ((i * ob + m) * vb + e) * vb + f;
            const std::size_t gi = ((m * vb + a) * vb + e) * vb + f;
            bar_t2bb[ti] -= 0.5 * w * g.govvv_bb[gi];
            if (do_p) bg->bar_govvv_bb[gi] -= 0.5 * w * t2bb[ti];
          }
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t e = 0; e < va; ++e)
          for (std::size_t f = 0; f < vb; ++f) {
            const std::size_t ti = ((m * ob + i) * va + e) * vb + f;
            const std::size_t gi = ((m * vb + a) * va + e) * vb + f;
            bar_t2ab[ti] += w * g.govvv_ab[gi];
            if (do_p) bg->bar_govvv_ab[gi] += w * t2ab[ti];
          }
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t n = 0; n < ob; ++n)
          for (std::size_t e = 0; e < vb; ++e) {
            const std::size_t ti = ((m * ob + n) * vb + a) * vb + e;
            const std::size_t gi = ((m * ob + n) * ob + i) * vb + e;
            bar_t2bb[ti] -= 0.5 * w * g.gooov_bb[gi];
            if (do_p) bg->bar_gooov_bb[gi] -= 0.5 * w * t2bb[ti];
          }
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t n = 0; n < oa; ++n)
          for (std::size_t e = 0; e < va; ++e) {
            const std::size_t ti = ((n * ob + m) * va + e) * vb + a;
            const std::size_t gi = ((m * oa + n) * ob + i) * va + e;
            bar_t2ab[ti] -= w * g.gooov_ba[gi];
            if (do_p) bg->bar_gooov_ba[gi] -= w * t2ab[ti];
          }
    }
  }

  // 6. Backprop X_aa, X_bb, X_ab1, X_ab2.
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t b = 0; b < va; ++b) {
          const double w = bar_X_aa[((i * oa + j) * oa + m) * va + b];
          if (w == 0.0) continue;
          for (std::size_t e = 0; e < va; ++e)
            for (std::size_t f = 0; f < va; ++f) {
              const std::size_t ti = ((i * oa + j) * va + e) * va + f;
              const std::size_t gi = ((m * va + b) * va + e) * va + f;
              bar_tau_aa[ti] += 0.5 * w * g.govvv_aa[gi];
              if (do_p) bg->bar_govvv_aa[gi] += 0.5 * w * c.tau_aa[ti];
            }
        }
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t b = 0; b < vb; ++b) {
          const double w = bar_X_bb[((i * ob + j) * ob + m) * vb + b];
          if (w == 0.0) continue;
          for (std::size_t e = 0; e < vb; ++e)
            for (std::size_t f = 0; f < vb; ++f) {
              const std::size_t ti = ((i * ob + j) * vb + e) * vb + f;
              const std::size_t gi = ((m * vb + b) * vb + e) * vb + f;
              bar_tau_bb[ti] += 0.5 * w * g.govvv_bb[gi];
              if (do_p) bg->bar_govvv_bb[gi] += 0.5 * w * c.tau_bb[ti];
            }
        }
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t b = 0; b < vb; ++b) {
          const double w = bar_X_ab1[((i * ob + j) * oa + m) * vb + b];
          if (w == 0.0) continue;
          for (std::size_t e = 0; e < va; ++e)
            for (std::size_t f = 0; f < vb; ++f) {
              const std::size_t ti = ((i * ob + j) * va + e) * vb + f;
              const std::size_t gi = ((m * vb + b) * va + e) * vb + f;
              bar_tau_ab[ti] += w * g.govvv_ab[gi];
              if (do_p) bg->bar_govvv_ab[gi] += w * c.tau_ab[ti];
            }
        }
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t a = 0; a < va; ++a) {
          const double w = bar_X_ab2[((i * ob + j) * ob + m) * va + a];
          if (w == 0.0) continue;
          for (std::size_t e = 0; e < va; ++e)
            for (std::size_t f = 0; f < vb; ++f) {
              const std::size_t ti = ((i * ob + j) * va + e) * vb + f;
              const std::size_t gi = ((m * va + a) * vb + f) * va + e;
              bar_tau_ab[ti] += w * g.govvv_ba[gi];
              if (do_p) bg->bar_govvv_ba[gi] += w * c.tau_ab[ti];
            }
        }

  // 7. Backprop Wovvo (all 6 spin blocks).
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t e = 0; e < va; ++e)
        for (std::size_t j = 0; j < oa; ++j) {
          const double w = bar_Wovvo_aaaa[((m * va + b) * va + e) * oa + j];
          if (w == 0.0) continue;
          if (do_p) bg->bar_govov_aa[((m * va + b) * oa + j) * va + e] -= w;
          for (std::size_t f = 0; f < va; ++f) {
            const std::size_t gi = ((m * va + b) * va + e) * va + f;
            bar_t1a[j * va + f] += w * g.govvv_aa[gi];
            if (do_p) bg->bar_govvv_aa[gi] += w * t1a[j * va + f];
          }
          for (std::size_t n = 0; n < oa; ++n) {
            const std::size_t gi = ((m * oa + n) * oa + j) * va + e;
            bar_t1a[n * va + b] += w * g.gooov_aa[gi];
            if (do_p) bg->bar_gooov_aa[gi] += w * t1a[n * va + b];
          }
          for (std::size_t n = 0; n < oa; ++n)
            for (std::size_t f = 0; f < va; ++f) {
              const std::size_t gi = ((m * oa + n) * va + e) * va + f;
              const std::size_t ti = ((j * oa + n) * va + f) * va + b;
              const double gv = g.goovv_aa[gi];
              bar_t2aa[ti] -= 0.5 * w * gv;
              bar_t1a[j * va + f] -= w * t1a[n * va + b] * gv;
              bar_t1a[n * va + b] -= w * t1a[j * va + f] * gv;
              if (do_p)
                bg->bar_goovv_aa[gi] -= w * (0.5 * t2aa[ti] + t1a[j * va + f] * t1a[n * va + b]);
            }
          for (std::size_t n = 0; n < ob; ++n)
            for (std::size_t f = 0; f < vb; ++f) {
              const std::size_t gi = ((m * ob + n) * va + e) * vb + f;
              const std::size_t ti = ((j * ob + n) * va + b) * vb + f;
              bar_t2ab[ti] += 0.5 * w * g.goovv_ab[gi];
              if (do_p) bg->bar_goovv_ab[gi] += 0.5 * w * t2ab[ti];
            }
        }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t e = 0; e < vb; ++e)
        for (std::size_t j = 0; j < ob; ++j) {
          const double w = bar_Wovvo_bbbb[((m * vb + b) * vb + e) * ob + j];
          if (w == 0.0) continue;
          if (do_p) bg->bar_govov_bb[((m * vb + b) * ob + j) * vb + e] -= w;
          for (std::size_t f = 0; f < vb; ++f) {
            const std::size_t gi = ((m * vb + b) * vb + e) * vb + f;
            bar_t1b[j * vb + f] += w * g.govvv_bb[gi];
            if (do_p) bg->bar_govvv_bb[gi] += w * t1b[j * vb + f];
          }
          for (std::size_t n = 0; n < ob; ++n) {
            const std::size_t gi = ((m * ob + n) * ob + j) * vb + e;
            bar_t1b[n * vb + b] += w * g.gooov_bb[gi];
            if (do_p) bg->bar_gooov_bb[gi] += w * t1b[n * vb + b];
          }
          for (std::size_t n = 0; n < ob; ++n)
            for (std::size_t f = 0; f < vb; ++f) {
              const std::size_t gi = ((m * ob + n) * vb + e) * vb + f;
              const std::size_t ti = ((j * ob + n) * vb + f) * vb + b;
              const double gv = g.goovv_bb[gi];
              bar_t2bb[ti] -= 0.5 * w * gv;
              bar_t1b[j * vb + f] -= w * t1b[n * vb + b] * gv;
              bar_t1b[n * vb + b] -= w * t1b[j * vb + f] * gv;
              if (do_p)
                bg->bar_goovv_bb[gi] -= w * (0.5 * t2bb[ti] + t1b[j * vb + f] * t1b[n * vb + b]);
            }
          for (std::size_t n = 0; n < oa; ++n)
            for (std::size_t f = 0; f < va; ++f) {
              const std::size_t gi = ((n * ob + m) * va + f) * vb + e;
              const std::size_t ti = ((n * ob + j) * va + f) * vb + b;
              bar_t2ab[ti] += 0.5 * w * g.goovv_ab[gi];
              if (do_p) bg->bar_goovv_ab[gi] += 0.5 * w * t2ab[ti];
            }
        }
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t e = 0; e < va; ++e)
        for (std::size_t j = 0; j < ob; ++j) {
          const double w = bar_Wovvo_abab[((m * vb + b) * va + e) * ob + j];
          if (w == 0.0) continue;
          if (do_p) bg->bar_goovv_ab[((m * ob + j) * va + e) * vb + b] += w;
          for (std::size_t f = 0; f < vb; ++f) {
            const std::size_t gi = ((m * vb + b) * va + e) * vb + f;
            bar_t1b[j * vb + f] += w * g.govvv_ab[gi];
            if (do_p) bg->bar_govvv_ab[gi] += w * t1b[j * vb + f];
          }
          for (std::size_t n = 0; n < ob; ++n) {
            const std::size_t gi = ((n * oa + m) * ob + j) * va + e;
            bar_t1b[n * vb + b] -= w * g.gooov_ba[gi];
            if (do_p) bg->bar_gooov_ba[gi] -= w * t1b[n * vb + b];
          }
          for (std::size_t n = 0; n < ob; ++n)
            for (std::size_t f = 0; f < vb; ++f) {
              const std::size_t gi = ((m * ob + n) * va + e) * vb + f;
              const std::size_t ti = ((j * ob + n) * vb + f) * vb + b;
              const double gv = g.goovv_ab[gi];
              bar_t2bb[ti] -= 0.5 * w * gv;
              bar_t1b[j * vb + f] -= w * t1b[n * vb + b] * gv;
              bar_t1b[n * vb + b] -= w * t1b[j * vb + f] * gv;
              if (do_p)
                bg->bar_goovv_ab[gi] -= w * (0.5 * t2bb[ti] + t1b[j * vb + f] * t1b[n * vb + b]);
            }
          for (std::size_t n = 0; n < oa; ++n)
            for (std::size_t f = 0; f < va; ++f) {
              const std::size_t gi = ((m * oa + n) * va + e) * va + f;
              const std::size_t ti = ((n * ob + j) * va + f) * vb + b;
              bar_t2ab[ti] += 0.5 * w * g.goovv_aa[gi];
              if (do_p) bg->bar_goovv_aa[gi] += 0.5 * w * t2ab[ti];
            }
        }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t e = 0; e < vb; ++e)
        for (std::size_t j = 0; j < oa; ++j) {
          const double w = bar_Wovvo_baba[((m * va + b) * vb + e) * oa + j];
          if (w == 0.0) continue;
          if (do_p) bg->bar_goovv_ab[((j * ob + m) * va + b) * vb + e] += w;
          for (std::size_t f = 0; f < va; ++f) {
            const std::size_t gi = ((m * va + b) * vb + e) * va + f;
            bar_t1a[j * va + f] += w * g.govvv_ba[gi];
            if (do_p) bg->bar_govvv_ba[gi] += w * t1a[j * va + f];
          }
          for (std::size_t n = 0; n < oa; ++n) {
            const std::size_t gi = ((n * ob + m) * oa + j) * vb + e;
            bar_t1a[n * va + b] -= w * g.gooov_ab[gi];
            if (do_p) bg->bar_gooov_ab[gi] -= w * t1a[n * va + b];
          }
          for (std::size_t n = 0; n < oa; ++n)
            for (std::size_t f = 0; f < va; ++f) {
              const std::size_t gi = ((n * ob + m) * va + f) * vb + e;
              const std::size_t ti = ((j * oa + n) * va + f) * va + b;
              const double gv = g.goovv_ab[gi];
              bar_t2aa[ti] -= 0.5 * w * gv;
              bar_t1a[j * va + f] -= w * t1a[n * va + b] * gv;
              bar_t1a[n * va + b] -= w * t1a[j * va + f] * gv;
              if (do_p)
                bg->bar_goovv_ab[gi] -= w * (0.5 * t2aa[ti] + t1a[j * va + f] * t1a[n * va + b]);
            }
          for (std::size_t n = 0; n < ob; ++n)
            for (std::size_t f = 0; f < vb; ++f) {
              const std::size_t gi = ((m * ob + n) * vb + e) * vb + f;
              const std::size_t ti = ((j * ob + n) * va + b) * vb + f;
              bar_t2ab[ti] += 0.5 * w * g.goovv_bb[gi];
              if (do_p) bg->bar_goovv_bb[gi] += 0.5 * w * t2ab[ti];
            }
        }
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t e = 0; e < vb; ++e)
        for (std::size_t j = 0; j < oa; ++j) {
          const double w = bar_Wovvo_abba[((m * vb + b) * vb + e) * oa + j];
          if (w == 0.0) continue;
          if (do_p) bg->bar_govov_ab[((m * vb + b) * oa + j) * vb + e] -= w;
          for (std::size_t f = 0; f < va; ++f) {
            const std::size_t gi = ((m * vb + b) * va + f) * vb + e;
            bar_t1a[j * va + f] -= w * g.govvv_ab[gi];
            if (do_p) bg->bar_govvv_ab[gi] -= w * t1a[j * va + f];
          }
          for (std::size_t n = 0; n < ob; ++n) {
            const std::size_t gi = ((m * ob + n) * oa + j) * vb + e;
            bar_t1b[n * vb + b] += w * g.gooov_ab[gi];
            if (do_p) bg->bar_gooov_ab[gi] += w * t1b[n * vb + b];
          }
          for (std::size_t n = 0; n < ob; ++n)
            for (std::size_t f = 0; f < va; ++f) {
              const std::size_t gi = ((m * ob + n) * va + f) * vb + e;
              const std::size_t ti = ((j * ob + n) * va + f) * vb + b;
              const double gv = g.goovv_ab[gi];
              bar_t2ab[ti] += 0.5 * w * gv;
              bar_t1a[j * va + f] += w * t1b[n * vb + b] * gv;
              bar_t1b[n * vb + b] += w * t1a[j * va + f] * gv;
              if (do_p)
                bg->bar_goovv_ab[gi] += w * (0.5 * t2ab[ti] + t1a[j * va + f] * t1b[n * vb + b]);
            }
        }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t b = 0; b < va; ++b)
      for (std::size_t e = 0; e < va; ++e)
        for (std::size_t j = 0; j < ob; ++j) {
          const double w = bar_Wovvo_baab[((m * va + b) * va + e) * ob + j];
          if (w == 0.0) continue;
          if (do_p) bg->bar_govov_ba[((m * va + b) * ob + j) * va + e] -= w;
          for (std::size_t f = 0; f < vb; ++f) {
            const std::size_t gi = ((m * va + b) * vb + f) * va + e;
            bar_t1b[j * vb + f] -= w * g.govvv_ba[gi];
            if (do_p) bg->bar_govvv_ba[gi] -= w * t1b[j * vb + f];
          }
          for (std::size_t n = 0; n < oa; ++n) {
            const std::size_t gi = ((m * oa + n) * ob + j) * va + e;
            bar_t1a[n * va + b] += w * g.gooov_ba[gi];
            if (do_p) bg->bar_gooov_ba[gi] += w * t1a[n * va + b];
          }
          for (std::size_t n = 0; n < oa; ++n)
            for (std::size_t f = 0; f < vb; ++f) {
              const std::size_t gi = ((n * ob + m) * va + e) * vb + f;
              const std::size_t ti = ((n * ob + j) * va + b) * vb + f;
              const double gv = g.goovv_ab[gi];
              bar_t2ab[ti] += 0.5 * w * gv;
              bar_t1b[j * vb + f] += w * t1a[n * va + b] * gv;
              bar_t1a[n * va + b] += w * t1b[j * vb + f] * gv;
              if (do_p)
                bg->bar_goovv_ab[gi] += w * (0.5 * t2ab[ti] + t1b[j * vb + f] * t1a[n * va + b]);
            }
        }

  // 8. Backprop Woooo_aa, Woooo_bb, Woooo_ab.
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < oa; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < oa; ++j) {
          const double w = bar_Woooo_aa[((m * oa + n) * oa + i) * oa + j];
          if (w == 0.0) continue;
          if (do_p) bg->bar_goooo_aa[((m * oa + n) * oa + i) * oa + j] += w;
          for (std::size_t e = 0; e < va; ++e) {
            const std::size_t g_i = ((m * oa + n) * oa + i) * va + e;
            const std::size_t g_j = ((m * oa + n) * oa + j) * va + e;
            bar_t1a[j * va + e] += w * g.gooov_aa[g_i];
            bar_t1a[i * va + e] -= w * g.gooov_aa[g_j];
            if (do_p) {
              bg->bar_gooov_aa[g_i] += w * t1a[j * va + e];
              bg->bar_gooov_aa[g_j] -= w * t1a[i * va + e];
            }
          }
          for (std::size_t e = 0; e < va; ++e)
            for (std::size_t f = 0; f < va; ++f) {
              const std::size_t ti = ((i * oa + j) * va + e) * va + f;
              const std::size_t gi = ((m * oa + n) * va + e) * va + f;
              bar_tau_aa[ti] += 0.5 * w * g.goovv_aa[gi];
              if (do_p) bg->bar_goovv_aa[gi] += 0.5 * w * c.tau_aa[ti];
            }
        }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = 0; j < ob; ++j) {
          const double w = bar_Woooo_bb[((m * ob + n) * ob + i) * ob + j];
          if (w == 0.0) continue;
          if (do_p) bg->bar_goooo_bb[((m * ob + n) * ob + i) * ob + j] += w;
          for (std::size_t e = 0; e < vb; ++e) {
            const std::size_t g_i = ((m * ob + n) * ob + i) * vb + e;
            const std::size_t g_j = ((m * ob + n) * ob + j) * vb + e;
            bar_t1b[j * vb + e] += w * g.gooov_bb[g_i];
            bar_t1b[i * vb + e] -= w * g.gooov_bb[g_j];
            if (do_p) {
              bg->bar_gooov_bb[g_i] += w * t1b[j * vb + e];
              bg->bar_gooov_bb[g_j] -= w * t1b[i * vb + e];
            }
          }
          for (std::size_t e = 0; e < vb; ++e)
            for (std::size_t f = 0; f < vb; ++f) {
              const std::size_t ti = ((i * ob + j) * vb + e) * vb + f;
              const std::size_t gi = ((m * ob + n) * vb + e) * vb + f;
              bar_tau_bb[ti] += 0.5 * w * g.goovv_bb[gi];
              if (do_p) bg->bar_goovv_bb[gi] += 0.5 * w * c.tau_bb[ti];
            }
        }
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t n = 0; n < ob; ++n)
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j) {
          const double w = bar_Woooo_ab[((m * ob + n) * oa + i) * ob + j];
          if (w == 0.0) continue;
          if (do_p) bg->bar_goooo_ab[((m * ob + n) * oa + i) * ob + j] += w;
          for (std::size_t e = 0; e < vb; ++e) {
            const std::size_t gi = ((m * ob + n) * oa + i) * vb + e;
            bar_t1b[j * vb + e] += w * g.gooov_ab[gi];
            if (do_p) bg->bar_gooov_ab[gi] += w * t1b[j * vb + e];
          }
          for (std::size_t e = 0; e < va; ++e) {
            const std::size_t gi = ((n * oa + m) * ob + j) * va + e;
            bar_t1a[i * va + e] += w * g.gooov_ba[gi];
            if (do_p) bg->bar_gooov_ba[gi] += w * t1a[i * va + e];
          }
          for (std::size_t e = 0; e < va; ++e)
            for (std::size_t f = 0; f < vb; ++f) {
              const std::size_t ti = ((i * ob + j) * va + e) * vb + f;
              const std::size_t gi = ((m * ob + n) * va + e) * vb + f;
              bar_tau_ab[ti] += w * g.goovv_ab[gi];
              if (do_p) bg->bar_goovv_ab[gi] += w * c.tau_ab[ti];
            }
        }

  // 9. Backprop Fvv_d, Foo_d -> Fvv, Foo, Fov, t1.
  for (std::size_t b = 0; b < va; ++b)
    for (std::size_t e = 0; e < va; ++e) {
      const double w = bar_Fvv_da[b * va + e];
      bar_Fvv_a[b * va + e] += w;
      for (std::size_t m = 0; m < oa; ++m) {
        bar_t1a[m * va + b] -= 0.5 * w * c.Fov_a[m * va + e];
        bar_Fov_a[m * va + e] -= 0.5 * w * t1a[m * va + b];
      }
    }
  for (std::size_t b = 0; b < vb; ++b)
    for (std::size_t e = 0; e < vb; ++e) {
      const double w = bar_Fvv_db[b * vb + e];
      bar_Fvv_b[b * vb + e] += w;
      for (std::size_t m = 0; m < ob; ++m) {
        bar_t1b[m * vb + b] -= 0.5 * w * c.Fov_b[m * vb + e];
        bar_Fov_b[m * vb + e] -= 0.5 * w * t1b[m * vb + b];
      }
    }
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t j = 0; j < oa; ++j) {
      const double w = bar_Foo_da[m * oa + j];
      bar_Foo_a[m * oa + j] += w;
      for (std::size_t e = 0; e < va; ++e) {
        bar_t1a[j * va + e] += 0.5 * w * c.Fov_a[m * va + e];
        bar_Fov_a[m * va + e] += 0.5 * w * t1a[j * va + e];
      }
    }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t j = 0; j < ob; ++j) {
      const double w = bar_Foo_db[m * ob + j];
      bar_Foo_b[m * ob + j] += w;
      for (std::size_t e = 0; e < vb; ++e) {
        bar_t1b[j * vb + e] += 0.5 * w * c.Fov_b[m * vb + e];
        bar_Fov_b[m * vb + e] += 0.5 * w * t1b[j * vb + e];
      }
    }

  // 10. Backprop Fov_a, Fov_b.
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t e = 0; e < va; ++e) {
      const double w = bar_Fov_a[m * va + e];
      if (w == 0.0) continue;
      if (do_p) bg->bar_fov_a[m * va + e] += w;
      for (std::size_t n = 0; n < oa; ++n)
        for (std::size_t f = 0; f < va; ++f) {
          const std::size_t gi = ((m * oa + n) * va + e) * va + f;
          bar_t1a[n * va + f] += w * g.goovv_aa[gi];
          if (do_p) bg->bar_goovv_aa[gi] += w * t1a[n * va + f];
        }
      for (std::size_t n = 0; n < ob; ++n)
        for (std::size_t f = 0; f < vb; ++f) {
          const std::size_t gi = ((m * ob + n) * va + e) * vb + f;
          bar_t1b[n * vb + f] += w * g.goovv_ab[gi];
          if (do_p) bg->bar_goovv_ab[gi] += w * t1b[n * vb + f];
        }
    }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t e = 0; e < vb; ++e) {
      const double w = bar_Fov_b[m * vb + e];
      if (w == 0.0) continue;
      if (do_p) bg->bar_fov_b[m * vb + e] += w;
      for (std::size_t n = 0; n < ob; ++n)
        for (std::size_t f = 0; f < vb; ++f) {
          const std::size_t gi = ((m * ob + n) * vb + e) * vb + f;
          bar_t1b[n * vb + f] += w * g.goovv_bb[gi];
          if (do_p) bg->bar_goovv_bb[gi] += w * t1b[n * vb + f];
        }
      for (std::size_t n = 0; n < oa; ++n)
        for (std::size_t f = 0; f < va; ++f) {
          const std::size_t gi = ((n * ob + m) * va + f) * vb + e;
          bar_t1a[n * va + f] += w * g.goovv_ab[gi];
          if (do_p) bg->bar_goovv_ab[gi] += w * t1a[n * va + f];
        }
    }

  // 11. Backprop Foo_a, Foo_b.
  for (std::size_t m = 0; m < oa; ++m)
    for (std::size_t i = 0; i < oa; ++i) {
      const double w = bar_Foo_a[m * oa + i];
      if (w == 0.0) continue;
      if (do_p) bg->bar_foo_a[m * oa + i] += w;
      for (std::size_t e = 0; e < va; ++e) {
        bar_t1a[i * va + e] += 0.5 * w * g.fov_a[m * va + e];
        if (do_p) bg->bar_fov_a[m * va + e] += 0.5 * w * t1a[i * va + e];
        for (std::size_t n = 0; n < oa; ++n) {
          const std::size_t gi = ((m * oa + n) * oa + i) * va + e;
          bar_t1a[n * va + e] += w * g.gooov_aa[gi];
          if (do_p) bg->bar_gooov_aa[gi] += w * t1a[n * va + e];
        }
      }
      for (std::size_t n = 0; n < ob; ++n)
        for (std::size_t e = 0; e < vb; ++e) {
          const std::size_t gi = ((m * ob + n) * oa + i) * vb + e;
          bar_t1b[n * vb + e] += w * g.gooov_ab[gi];
          if (do_p) bg->bar_gooov_ab[gi] += w * t1b[n * vb + e];
        }
      for (std::size_t n = 0; n < oa; ++n)
        for (std::size_t e = 0; e < va; ++e)
          for (std::size_t f = 0; f < va; ++f) {
            const std::size_t ti = ((i * oa + n) * va + e) * va + f;
            const std::size_t gi = ((m * oa + n) * va + e) * va + f;
            bar_tauh_aa[ti] += 0.5 * w * g.goovv_aa[gi];
            if (do_p) bg->bar_goovv_aa[gi] += 0.5 * w * c.tauh_aa[ti];
          }
      for (std::size_t n = 0; n < ob; ++n)
        for (std::size_t e = 0; e < va; ++e)
          for (std::size_t f = 0; f < vb; ++f) {
            const std::size_t ti = ((i * ob + n) * va + e) * vb + f;
            const std::size_t gi = ((m * ob + n) * va + e) * vb + f;
            bar_tauh_ab[ti] += w * g.goovv_ab[gi];
            if (do_p) bg->bar_goovv_ab[gi] += w * c.tauh_ab[ti];
          }
    }
  for (std::size_t m = 0; m < ob; ++m)
    for (std::size_t i = 0; i < ob; ++i) {
      const double w = bar_Foo_b[m * ob + i];
      if (w == 0.0) continue;
      if (do_p) bg->bar_foo_b[m * ob + i] += w;
      for (std::size_t e = 0; e < vb; ++e) {
        bar_t1b[i * vb + e] += 0.5 * w * g.fov_b[m * vb + e];
        if (do_p) bg->bar_fov_b[m * vb + e] += 0.5 * w * t1b[i * vb + e];
        for (std::size_t n = 0; n < ob; ++n) {
          const std::size_t gi = ((m * ob + n) * ob + i) * vb + e;
          bar_t1b[n * vb + e] += w * g.gooov_bb[gi];
          if (do_p) bg->bar_gooov_bb[gi] += w * t1b[n * vb + e];
        }
      }
      for (std::size_t n = 0; n < oa; ++n)
        for (std::size_t e = 0; e < va; ++e) {
          const std::size_t gi = ((m * oa + n) * ob + i) * va + e;
          bar_t1a[n * va + e] += w * g.gooov_ba[gi];
          if (do_p) bg->bar_gooov_ba[gi] += w * t1a[n * va + e];
        }
      for (std::size_t n = 0; n < ob; ++n)
        for (std::size_t e = 0; e < vb; ++e)
          for (std::size_t f = 0; f < vb; ++f) {
            const std::size_t ti = ((i * ob + n) * vb + e) * vb + f;
            const std::size_t gi = ((m * ob + n) * vb + e) * vb + f;
            bar_tauh_bb[ti] += 0.5 * w * g.goovv_bb[gi];
            if (do_p) bg->bar_goovv_bb[gi] += 0.5 * w * c.tauh_bb[ti];
          }
      for (std::size_t n = 0; n < oa; ++n)
        for (std::size_t e = 0; e < va; ++e)
          for (std::size_t f = 0; f < vb; ++f) {
            const std::size_t ti = ((n * ob + i) * va + e) * vb + f;
            const std::size_t gi = ((n * ob + m) * va + e) * vb + f;
            bar_tauh_ab[ti] += w * g.goovv_ab[gi];
            if (do_p) bg->bar_goovv_ab[gi] += w * c.tauh_ab[ti];
          }
    }

  // 12. Backprop Fvv_a, Fvv_b.
  for (std::size_t a = 0; a < va; ++a)
    for (std::size_t e = 0; e < va; ++e) {
      const double w = bar_Fvv_a[a * va + e];
      if (w == 0.0) continue;
      if (do_p) bg->bar_fvv_a[a * va + e] += w;
      for (std::size_t m = 0; m < oa; ++m) {
        bar_t1a[m * va + a] -= 0.5 * w * g.fov_a[m * va + e];
        if (do_p) bg->bar_fov_a[m * va + e] -= 0.5 * w * t1a[m * va + a];
        for (std::size_t f = 0; f < va; ++f) {
          const std::size_t gi = ((m * va + a) * va + f) * va + e;
          bar_t1a[m * va + f] += w * g.govvv_aa[gi];
          if (do_p) bg->bar_govvv_aa[gi] += w * t1a[m * va + f];
        }
      }
      for (std::size_t m = 0; m < ob; ++m)
        for (std::size_t f = 0; f < vb; ++f) {
          const std::size_t gi = ((m * va + a) * vb + f) * va + e;
          bar_t1b[m * vb + f] += w * g.govvv_ba[gi];
          if (do_p) bg->bar_govvv_ba[gi] += w * t1b[m * vb + f];
        }
      for (std::size_t m = 0; m < oa; ++m) {
        for (std::size_t n = 0; n < oa; ++n)
          for (std::size_t f = 0; f < va; ++f) {
            const std::size_t ti = ((m * oa + n) * va + a) * va + f;
            const std::size_t gi = ((m * oa + n) * va + e) * va + f;
            bar_tauh_aa[ti] -= 0.5 * w * g.goovv_aa[gi];
            if (do_p) bg->bar_goovv_aa[gi] -= 0.5 * w * c.tauh_aa[ti];
          }
        for (std::size_t n = 0; n < ob; ++n)
          for (std::size_t f = 0; f < vb; ++f) {
            const std::size_t ti = ((m * ob + n) * va + a) * vb + f;
            const std::size_t gi = ((m * ob + n) * va + e) * vb + f;
            bar_tauh_ab[ti] -= w * g.goovv_ab[gi];
            if (do_p) bg->bar_goovv_ab[gi] -= w * c.tauh_ab[ti];
          }
      }
    }
  for (std::size_t a = 0; a < vb; ++a)
    for (std::size_t e = 0; e < vb; ++e) {
      const double w = bar_Fvv_b[a * vb + e];
      if (w == 0.0) continue;
      if (do_p) bg->bar_fvv_b[a * vb + e] += w;
      for (std::size_t m = 0; m < ob; ++m) {
        bar_t1b[m * vb + a] -= 0.5 * w * g.fov_b[m * vb + e];
        if (do_p) bg->bar_fov_b[m * vb + e] -= 0.5 * w * t1b[m * vb + a];
        for (std::size_t f = 0; f < vb; ++f) {
          const std::size_t gi = ((m * vb + a) * vb + f) * vb + e;
          bar_t1b[m * vb + f] += w * g.govvv_bb[gi];
          if (do_p) bg->bar_govvv_bb[gi] += w * t1b[m * vb + f];
        }
      }
      for (std::size_t m = 0; m < oa; ++m)
        for (std::size_t f = 0; f < va; ++f) {
          const std::size_t gi = ((m * vb + a) * va + f) * vb + e;
          bar_t1a[m * va + f] += w * g.govvv_ab[gi];
          if (do_p) bg->bar_govvv_ab[gi] += w * t1a[m * va + f];
        }
      for (std::size_t m = 0; m < ob; ++m) {
        for (std::size_t n = 0; n < ob; ++n)
          for (std::size_t f = 0; f < vb; ++f) {
            const std::size_t ti = ((m * ob + n) * vb + a) * vb + f;
            const std::size_t gi = ((m * ob + n) * vb + e) * vb + f;
            bar_tauh_bb[ti] -= 0.5 * w * g.goovv_bb[gi];
            if (do_p) bg->bar_goovv_bb[gi] -= 0.5 * w * c.tauh_bb[ti];
          }
        for (std::size_t n = 0; n < oa; ++n)
          for (std::size_t f = 0; f < va; ++f) {
            const std::size_t ti = ((n * ob + m) * va + f) * vb + a;
            const std::size_t gi = ((n * ob + m) * va + f) * vb + e;
            bar_tauh_ab[ti] -= w * g.goovv_ab[gi];
            if (do_p) bg->bar_goovv_ab[gi] -= w * c.tauh_ab[ti];
          }
      }
    }

  // 13. Backprop tau and tauh -> t2 and t1.
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b) {
          const std::size_t idx = ((i * oa + j) * va + a) * va + b;
          const double wt = bar_tau_aa[idx];
          const double wh = bar_tauh_aa[idx];
          bar_t2aa[idx] += wt + wh;
          const double wd = wt + 0.5 * wh;
          if (wd != 0.0) {
            bar_t1a[i * va + a] += wd * t1a[j * va + b];
            bar_t1a[j * va + b] += wd * t1a[i * va + a];
            bar_t1a[i * va + b] -= wd * t1a[j * va + a];
            bar_t1a[j * va + a] -= wd * t1a[i * va + b];
          }
        }
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
          const double wt = bar_tau_bb[idx];
          const double wh = bar_tauh_bb[idx];
          bar_t2bb[idx] += wt + wh;
          const double wd = wt + 0.5 * wh;
          if (wd != 0.0) {
            bar_t1b[i * vb + a] += wd * t1b[j * vb + b];
            bar_t1b[j * vb + b] += wd * t1b[i * vb + a];
            bar_t1b[i * vb + b] -= wd * t1b[j * vb + a];
            bar_t1b[j * vb + a] -= wd * t1b[i * vb + b];
          }
        }
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
          const double wt = bar_tau_ab[idx];
          const double wh = bar_tauh_ab[idx];
          bar_t2ab[idx] += wt + wh;
          const double wd = wt + 0.5 * wh;
          if (wd != 0.0) {
            bar_t1a[i * va + a] += wd * t1b[j * vb + b];
            bar_t1b[j * vb + b] += wd * t1a[i * va + a];
          }
        }
}

// Spin-blocked UHF (T) evaluator + exact reverse-mode VJP (aaa, bbb, aab, abb).
// Evaluates both per-occupied-spin-orbital energy partition (for (T+)) and optional reverse-mode
// cotangents wrt (t1a, t1b, t2aa, t2ab, t2bb) and UccsdIntegrals without storing O(O^3 V^3) T3!
struct UhfTriplesEvalResult {
  double e_total{0.0};
  std::array<double, 4> sector_energies{};  // aaa, aab, abb, bbb
  std::array<double, 4> sector_triples{};   // triple counts per sector
  std::vector<double> e_occ_alpha;          // [oa]
  std::vector<double> e_occ_beta;           // [ob]
  std::size_t work{0};
};

// Reverse-mode accumulation targets for UHF (T)/(T+). If null, forward-only energy/partition.
struct UhfTriplesAdjoint {
  std::vector<double> bar_t1a, bar_t1b;
  std::vector<double> bar_t2aa, bar_t2ab, bar_t2bb;
  UccsdIntegralCotangents* bg{nullptr};
  std::span<const double> w_occ_alpha;  // [oa] weight per alpha occupied orbital (1.0 for (T))
  std::span<const double> w_occ_beta;   // [ob] weight per beta occupied orbital (1.0 for (T))
};

UhfTriplesEvalResult run_uhf_spin_blocked_triples(
    const UccsdIntegrals& g, const std::vector<double>& eps_oa, const std::vector<double>& eps_va,
    const std::vector<double>& eps_ob, const std::vector<double>& eps_vb,
    const std::vector<double>& t1a, const std::vector<double>& t1b, const std::vector<double>& t2aa,
    const std::vector<double>& t2ab, const std::vector<double>& t2bb, UhfTriplesAdjoint* adj,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t oa = g.oa, ob = g.ob, va = g.va, vb = g.vb;
  UhfTriplesEvalResult out;
  out.e_occ_alpha.assign(oa, 0.0);
  out.e_occ_beta.assign(ob, 0.0);
  const bool do_rev = (adj != nullptr);

  // Helper for same-spin triple channels (aaa and bbb): iterates ordered i < j < k with BLAS GEMM.
  auto eval_same_spin_sector =
      [&](std::size_t o, std::size_t v, const std::vector<double>& eps_o,
          const std::vector<double>& eps_v, const std::vector<double>& t1,
          const std::vector<double>& t2, const std::vector<double>& fov,
          const std::vector<double>& goovv, const std::vector<double>& gooov,
          const std::vector<double>& govvv, std::vector<double>& e_occ_spin, std::size_t sec_idx,
          std::span<const double> w_occ, std::vector<double>* bt1, std::vector<double>* bt2,
          std::vector<double>* bfoo, std::vector<double>* bfov, std::vector<double>* bfvv,
          std::vector<double>* bgoovv, std::vector<double>* bgooov, std::vector<double>* bgovvv) {
        if (o < 3 || v < 3) return;
        const std::size_t vv = v * v;
        const std::size_t vvv = v * vv;
        std::vector<double> W(vvv, 0.0), V(vvv, 0.0), tmp_w(vvv, 0.0);
        std::vector<double> b_e(v * vv, 0.0), a_m(v * o, 0.0), b_m(o * vv, 0.0);
        std::vector<double> bar_W, bar_V, bw_cyc, bar_ae, bar_be, bar_am, bar_bm;
        if (do_rev) {
          bar_W.assign(vvv, 0.0);
          bar_V.assign(vvv, 0.0);
          bw_cyc.assign(vvv, 0.0);
          bar_ae.assign(vv, 0.0);
          bar_be.assign(v * vv, 0.0);
          bar_am.assign(v * o, 0.0);
          bar_bm.assign(o * vv, 0.0);
        }
        for (std::size_t i = 0; i < o; ++i) {
          for (std::size_t j = i + 1; j < o; ++j) {
            for (std::size_t k = j + 1; k < o; ++k) {
              out.sector_triples[sec_idx] += 1.0;
              std::fill(W.begin(), W.end(), 0.0);
              std::fill(V.begin(), V.end(), 0.0);
              const std::array<std::array<std::size_t, 3>, 3> occ_cyc = {
                  {{i, j, k}, {j, k, i}, {k, i, j}}};
              for (const auto& oc : occ_cyc) {
                const std::size_t oi = oc[0], oj = oc[1], ok = oc[2];
                const double* t2_jk = t2.data() + (oj * o + ok) * vv;
                for (std::size_t e = 0; e < v; ++e)
                  for (std::size_t b = 0; b < v; ++b)
                    for (std::size_t c = 0; c < v; ++c)
                      b_e[e * vv + b * v + c] = govvv[((oi * v + e) * v + c) * v + b];
                tensor::cpu_gemm('N', 'N', v, vv, v, t2_jk, b_e.data(), tmp_w.data(), 1.0, 0.0,
                                 plan);
                for (std::size_t a = 0; a < v; ++a)
                  for (std::size_t m = 0; m < o; ++m)
                    a_m[a * o + m] = gooov[((oj * o + ok) * o + m) * v + a];
                for (std::size_t m = 0; m < o; ++m)
                  std::copy_n(t2.data() + (oi * o + m) * vv, vv, b_m.data() + m * vv);
                tensor::cpu_gemm('N', 'N', v, vv, o, a_m.data(), b_m.data(), tmp_w.data(), -1.0,
                                 1.0, plan);
                const double* g_jk = goovv.data() + (oj * o + ok) * vv;
                for (std::size_t a = 0; a < v; ++a) {
                  const double t1_ia = t1[oi * v + a];
                  const double fov_ia = fov[oi * v + a];
                  for (std::size_t b = 0; b < v; ++b) {
                    for (std::size_t c = 0; c < v; ++c) {
                      const double w_term = tmp_w[(a * v + b) * v + c];
                      const double v_term = t1_ia * g_jk[b * v + c] + fov_ia * t2_jk[b * v + c];
                      W[(a * v + b) * v + c] += w_term;
                      W[(c * v + a) * v + b] += w_term;
                      W[(b * v + c) * v + a] += w_term;
                      V[(a * v + b) * v + c] += v_term;
                      V[(c * v + a) * v + b] += v_term;
                      V[(b * v + c) * v + a] += v_term;
                    }
                  }
                }
              }
              out.work += 3 * vvv * (v + o);

              double e_ijk = 0.0;
              const double w_ijk = do_rev ? ((w_occ[i] + w_occ[j] + w_occ[k]) / 3.0) : 1.0;
              const double e_o_sum = eps_o[i] + eps_o[j] + eps_o[k];
              for (std::size_t a = 0; a < v; ++a) {
                for (std::size_t b = 0; b < v; ++b) {
                  for (std::size_t c = 0; c < v; ++c) {
                    const std::size_t abc = (a * v + b) * v + c;
                    const double denom = e_o_sum - eps_v[a] - eps_v[b] - eps_v[c];
                    const double wv = W[abc];
                    const double vv_val = V[abc];
                    const double contrib = (1.0 / 6.0) * wv * (wv + vv_val) / denom;
                    e_ijk += contrib;
                    if (do_rev) {
                      const double fac = w_ijk * (1.0 / 6.0) / denom;
                      bar_W[abc] = fac * (2.0 * wv + vv_val);
                      bar_V[abc] = fac * wv;
                      const double bd = -w_ijk * contrib / denom;
                      (*bfoo)[i * o + i] += bd;
                      (*bfoo)[j * o + j] += bd;
                      (*bfoo)[k * o + k] += bd;
                      (*bfvv)[a * v + a] -= bd;
                      (*bfvv)[b * v + b] -= bd;
                      (*bfvv)[c * v + c] -= bd;
                    }
                  }
                }
              }
              out.sector_energies[sec_idx] += e_ijk;
              out.e_total += e_ijk;
              e_occ_spin[i] += e_ijk / 3.0;
              e_occ_spin[j] += e_ijk / 3.0;
              e_occ_spin[k] += e_ijk / 3.0;

              if (do_rev) {
                for (std::size_t a = 0; a < v; ++a)
                  for (std::size_t b = 0; b < v; ++b)
                    for (std::size_t c = 0; c < v; ++c)
                      bw_cyc[(a * v + b) * v + c] = bar_W[(a * v + b) * v + c] +
                                                    bar_W[(c * v + a) * v + b] +
                                                    bar_W[(b * v + c) * v + a];
                for (const auto& oc : occ_cyc) {
                  const std::size_t oi = oc[0], oj = oc[1], ok = oc[2];
                  const double* t2_jk = t2.data() + (oj * o + ok) * vv;
                  for (std::size_t e = 0; e < v; ++e)
                    for (std::size_t b = 0; b < v; ++b)
                      for (std::size_t c = 0; c < v; ++c)
                        b_e[e * vv + b * v + c] = govvv[((oi * v + e) * v + c) * v + b];
                  tensor::cpu_gemm('N', 'T', v, v, vv, bw_cyc.data(), b_e.data(), bar_ae.data(),
                                   1.0, 0.0, plan);
                  tensor::cpu_gemm('T', 'N', v, vv, v, t2_jk, bw_cyc.data(), bar_be.data(), 1.0,
                                   0.0, plan);
                  double* bt2_jk = bt2->data() + (oj * o + ok) * vv;
                  for (std::size_t k2 = 0; k2 < vv; ++k2) bt2_jk[k2] += bar_ae[k2];
                  for (std::size_t e = 0; e < v; ++e)
                    for (std::size_t b = 0; b < v; ++b)
                      for (std::size_t c = 0; c < v; ++c)
                        (*bgovvv)[((oi * v + e) * v + c) * v + b] += bar_be[e * vv + b * v + c];

                  for (std::size_t a = 0; a < v; ++a)
                    for (std::size_t m = 0; m < o; ++m)
                      a_m[a * o + m] = gooov[((oj * o + ok) * o + m) * v + a];
                  for (std::size_t m = 0; m < o; ++m)
                    std::copy_n(t2.data() + (oi * o + m) * vv, vv, b_m.data() + m * vv);
                  tensor::cpu_gemm('N', 'T', v, o, vv, bw_cyc.data(), b_m.data(), bar_am.data(),
                                   -1.0, 0.0, plan);
                  tensor::cpu_gemm('T', 'N', o, vv, v, a_m.data(), bw_cyc.data(), bar_bm.data(),
                                   -1.0, 0.0, plan);
                  for (std::size_t a = 0; a < v; ++a)
                    for (std::size_t m = 0; m < o; ++m)
                      (*bgooov)[((oj * o + ok) * o + m) * v + a] += bar_am[a * o + m];
                  for (std::size_t m = 0; m < o; ++m) {
                    double* dst = bt2->data() + (oi * o + m) * vv;
                    const double* src = bar_bm.data() + m * vv;
                    for (std::size_t k2 = 0; k2 < vv; ++k2) dst[k2] += src[k2];
                  }
                  const double* g_jk = goovv.data() + (oj * o + ok) * vv;
                  double* bg_jk = bgoovv->data() + (oj * o + ok) * vv;
                  for (std::size_t a = 0; a < v; ++a) {
                    double acc_t1 = 0.0, acc_fov = 0.0;
                    const double t1_ia = t1[oi * v + a];
                    const double fov_ia = fov[oi * v + a];
                    for (std::size_t b = 0; b < v; ++b) {
                      for (std::size_t c = 0; c < v; ++c) {
                        const double bv = bar_V[(a * v + b) * v + c] + bar_V[(c * v + a) * v + b] +
                                          bar_V[(b * v + c) * v + a];
                        const std::size_t bc = b * v + c;
                        acc_t1 += bv * g_jk[bc];
                        acc_fov += bv * t2_jk[bc];
                        bg_jk[bc] += bv * t1_ia;
                        bt2_jk[bc] += bv * fov_ia;
                      }
                    }
                    (*bt1)[oi * v + a] += acc_t1;
                    (*bfov)[oi * v + a] += acc_fov;
                  }
                }
              }
            }
          }
        }
      };

  // Channel 0: aaa
  eval_same_spin_sector(
      oa, va, eps_oa, eps_va, t1a, t2aa, g.fov_a, g.goovv_aa, g.gooov_aa, g.govvv_aa,
      out.e_occ_alpha, 0, do_rev ? adj->w_occ_alpha : std::span<const double>{},
      do_rev ? &adj->bar_t1a : nullptr, do_rev ? &adj->bar_t2aa : nullptr,
      do_rev ? &adj->bg->bar_foo_a : nullptr, do_rev ? &adj->bg->bar_fov_a : nullptr,
      do_rev ? &adj->bg->bar_fvv_a : nullptr, do_rev ? &adj->bg->bar_goovv_aa : nullptr,
      do_rev ? &adj->bg->bar_gooov_aa : nullptr, do_rev ? &adj->bg->bar_govvv_aa : nullptr);

  // Channel 3: bbb
  eval_same_spin_sector(
      ob, vb, eps_ob, eps_vb, t1b, t2bb, g.fov_b, g.goovv_bb, g.gooov_bb, g.govvv_bb,
      out.e_occ_beta, 3, do_rev ? adj->w_occ_beta : std::span<const double>{},
      do_rev ? &adj->bar_t1b : nullptr, do_rev ? &adj->bar_t2bb : nullptr,
      do_rev ? &adj->bg->bar_foo_b : nullptr, do_rev ? &adj->bg->bar_fov_b : nullptr,
      do_rev ? &adj->bg->bar_fvv_b : nullptr, do_rev ? &adj->bg->bar_goovv_bb : nullptr,
      do_rev ? &adj->bg->bar_gooov_bb : nullptr, do_rev ? &adj->bg->bar_govvv_bb : nullptr);

  // Channel 1: aab (i < j alpha, k beta; a, b alpha, c beta).
  // Exact factor over full (i,j,k,a,b,c) is 1/4; ordering i < j gives weight 1/2 over all (a,b,c)!
  // Let's list EVERY spin-conserving term of the 9 cyclic perms in `uccsd_triples.py` for
  // (i=a,j=a,k=b; a=a,b=a,c=b): Connected W(i,j,k; a,b,c) = sum_{cyc(ijk)} sum_{cyc(abc)} [
  // t2(J,K,A,e)<BC||eI> - t2(I,m,B,C)<mA||JK> ]: Since (i,j,k)=(a,a,b) and (a,b,c)=(a,a,b), the 9
  // terms split cleanly by which occupied/virtual slot is beta:
  //   (1) P_occ=(i,j,k)[a,a,b], P_vir=(a,b,c)[a,a,b]:
  //       +t2_ab(j,k,a,e_b) <b_a c_b | e_b i_a>? Wait: <b_a c_b||e_b i_a> = -(b_a i_a | c_b e_b) =
  //       -govvv_ab[i,c,b,e]? CHECK CAREFULLY! Let's write tiny spin-safe accessors matching
  //       uccsd_triples.py _resolve() 100%!
  auto eval_mixed_aab = [&]() {
    std::vector<double> W;
    std::vector<double> V;
    std::vector<double> bar_W;
    std::vector<double> bar_V;
    // Helper: evaluate W and V (and optionally accumulate adjoints) for one fixed triple (i<j
    // alpha, k beta). Spins of (i,j,k) are (0,0,1), spins of (a,b,c) are (0,0,1). (0=alpha,
    // 1=beta). Uses exact spin-orbital resolution from `uccsd_triples.py`:
    //   gvvvo(B,C,E,I) = govvv(I,E,C,B) = <I E || C B>
    //   govoo(M,A,J,K) = gooov(J,K,M,A) = <J K || M A>
    //   gvvoo(B,C,J,K) = goovv(J,K,B,C) = <J K || B C>
    auto get_t2 = [&](int s0, int s1, int s2, int s3, std::size_t p0, std::size_t p1,
                      std::size_t p2, std::size_t p3) -> double {
      if (s0 == 0 && s1 == 0 && s2 == 0 && s3 == 0)
        return t2aa[((p0 * oa + p1) * va + p2) * va + p3];
      if (s0 == 1 && s1 == 1 && s2 == 1 && s3 == 1)
        return t2bb[((p0 * ob + p1) * vb + p2) * vb + p3];
      if (s0 == 0 && s1 == 1 && s2 == 0 && s3 == 1)
        return t2ab[((p0 * ob + p1) * va + p2) * vb + p3];
      if (s0 == 1 && s1 == 0 && s2 == 0 && s3 == 1)
        return -t2ab[((p1 * ob + p0) * va + p2) * vb + p3];
      if (s0 == 0 && s1 == 1 && s2 == 1 && s3 == 0)
        return -t2ab[((p0 * ob + p1) * va + p3) * vb + p2];
      if (s0 == 1 && s1 == 0 && s2 == 1 && s3 == 0)
        return t2ab[((p1 * ob + p0) * va + p3) * vb + p2];
      return 0.0;
    };
    auto add_bt2 = [&](int s0, int s1, int s2, int s3, std::size_t p0, std::size_t p1,
                       std::size_t p2, std::size_t p3, double val) {
      if (s0 == 0 && s1 == 0 && s2 == 0 && s3 == 0)
        adj->bar_t2aa[((p0 * oa + p1) * va + p2) * va + p3] += val;
      else if (s0 == 1 && s1 == 1 && s2 == 1 && s3 == 1)
        adj->bar_t2bb[((p0 * ob + p1) * vb + p2) * vb + p3] += val;
      else if (s0 == 0 && s1 == 1 && s2 == 0 && s3 == 1)
        adj->bar_t2ab[((p0 * ob + p1) * va + p2) * vb + p3] += val;
      else if (s0 == 1 && s1 == 0 && s2 == 0 && s3 == 1)
        adj->bar_t2ab[((p1 * ob + p0) * va + p2) * vb + p3] -= val;
      else if (s0 == 0 && s1 == 1 && s2 == 1 && s3 == 0)
        adj->bar_t2ab[((p0 * ob + p1) * va + p3) * vb + p2] -= val;
      else if (s0 == 1 && s1 == 0 && s2 == 1 && s3 == 0)
        adj->bar_t2ab[((p1 * ob + p0) * va + p3) * vb + p2] += val;
    };
    auto get_govvv = [&](int si, int se, int sc, int sb, std::size_t pi, std::size_t pe,
                         std::size_t pc, std::size_t pb) -> double {
      // <I E || C B>
      if (si == 0 && se == 0 && sc == 0 && sb == 0)
        return g.govvv_aa[((pi * va + pe) * va + pc) * va + pb];
      if (si == 1 && se == 1 && sc == 1 && sb == 1)
        return g.govvv_bb[((pi * vb + pe) * vb + pc) * vb + pb];
      if (si == 0 && se == 1 && sc == 0 && sb == 1)
        return g.govvv_ab[((pi * vb + pe) * va + pc) * vb + pb];
      if (si == 0 && se == 1 && sc == 1 && sb == 0)
        return -g.govvv_ab[((pi * vb + pe) * va + pb) * vb + pc];
      if (si == 1 && se == 0 && sc == 1 && sb == 0)
        return g.govvv_ba[((pi * va + pe) * vb + pc) * va + pb];
      if (si == 1 && se == 0 && sc == 0 && sb == 1)
        return -g.govvv_ba[((pi * va + pe) * vb + pb) * va + pc];
      return 0.0;
    };
    auto add_bgovvv = [&](int si, int se, int sc, int sb, std::size_t pi, std::size_t pe,
                          std::size_t pc, std::size_t pb, double val) {
      if (si == 0 && se == 0 && sc == 0 && sb == 0)
        adj->bg->bar_govvv_aa[((pi * va + pe) * va + pc) * va + pb] += val;
      else if (si == 1 && se == 1 && sc == 1 && sb == 1)
        adj->bg->bar_govvv_bb[((pi * vb + pe) * vb + pc) * vb + pb] += val;
      else if (si == 0 && se == 1 && sc == 0 && sb == 1)
        adj->bg->bar_govvv_ab[((pi * vb + pe) * va + pc) * vb + pb] += val;
      else if (si == 0 && se == 1 && sc == 1 && sb == 0)
        adj->bg->bar_govvv_ab[((pi * vb + pe) * va + pb) * vb + pc] -= val;
      else if (si == 1 && se == 0 && sc == 1 && sb == 0)
        adj->bg->bar_govvv_ba[((pi * va + pe) * vb + pc) * va + pb] += val;
      else if (si == 1 && se == 0 && sc == 0 && sb == 1)
        adj->bg->bar_govvv_ba[((pi * va + pe) * vb + pb) * va + pc] -= val;
    };
    auto get_gooov = [&](int sj, int sk, int sm, int sa, std::size_t pj, std::size_t pk,
                         std::size_t pm, std::size_t pa) -> double {
      // <J K || M A>
      if (sj == 0 && sk == 0 && sm == 0 && sa == 0)
        return g.gooov_aa[((pj * oa + pk) * oa + pm) * va + pa];
      if (sj == 1 && sk == 1 && sm == 1 && sa == 1)
        return g.gooov_bb[((pj * ob + pk) * ob + pm) * vb + pa];
      if (sj == 0 && sk == 1 && sm == 0 && sa == 1)
        return g.gooov_ab[((pj * ob + pk) * oa + pm) * vb + pa];
      if (sj == 1 && sk == 0 && sm == 0 && sa == 1)
        return -g.gooov_ab[((pk * ob + pj) * oa + pm) * vb + pa];
      if (sj == 1 && sk == 0 && sm == 1 && sa == 0)
        return g.gooov_ba[((pj * oa + pk) * ob + pm) * va + pa];
      if (sj == 0 && sk == 1 && sm == 1 && sa == 0)
        return -g.gooov_ba[((pk * oa + pj) * ob + pm) * va + pa];
      return 0.0;
    };
    auto add_bgooov = [&](int sj, int sk, int sm, int sa, std::size_t pj, std::size_t pk,
                          std::size_t pm, std::size_t pa, double val) {
      if (sj == 0 && sk == 0 && sm == 0 && sa == 0)
        adj->bg->bar_gooov_aa[((pj * oa + pk) * oa + pm) * va + pa] += val;
      else if (sj == 1 && sk == 1 && sm == 1 && sa == 1)
        adj->bg->bar_gooov_bb[((pj * ob + pk) * ob + pm) * vb + pa] += val;
      else if (sj == 0 && sk == 1 && sm == 0 && sa == 1)
        adj->bg->bar_gooov_ab[((pj * ob + pk) * oa + pm) * vb + pa] += val;
      else if (sj == 1 && sk == 0 && sm == 0 && sa == 1)
        adj->bg->bar_gooov_ab[((pk * ob + pj) * oa + pm) * vb + pa] -= val;
      else if (sj == 1 && sk == 0 && sm == 1 && sa == 0)
        adj->bg->bar_gooov_ba[((pj * oa + pk) * ob + pm) * va + pa] += val;
      else if (sj == 0 && sk == 1 && sm == 1 && sa == 0)
        adj->bg->bar_gooov_ba[((pk * oa + pj) * ob + pm) * va + pa] -= val;
    };
    auto get_goovv = [&](int sj, int sk, int sb, int sc, std::size_t pj, std::size_t pk,
                         std::size_t pb, std::size_t pc) -> double {
      if (sj == 0 && sk == 0 && sb == 0 && sc == 0)
        return g.goovv_aa[((pj * oa + pk) * va + pb) * va + pc];
      if (sj == 1 && sk == 1 && sb == 1 && sc == 1)
        return g.goovv_bb[((pj * ob + pk) * vb + pb) * vb + pc];
      if (sj == 0 && sk == 1 && sb == 0 && sc == 1)
        return g.goovv_ab[((pj * ob + pk) * va + pb) * vb + pc];
      if (sj == 1 && sk == 0 && sb == 0 && sc == 1)
        return -g.goovv_ab[((pk * ob + pj) * va + pb) * vb + pc];
      if (sj == 0 && sk == 1 && sb == 1 && sc == 0)
        return -g.goovv_ab[((pj * ob + pk) * va + pc) * vb + pb];
      if (sj == 1 && sk == 0 && sb == 1 && sc == 0)
        return g.goovv_ab[((pk * ob + pj) * va + pc) * vb + pb];
      return 0.0;
    };
    auto add_bgoovv = [&](int sj, int sk, int sb, int sc, std::size_t pj, std::size_t pk,
                          std::size_t pb, std::size_t pc, double val) {
      if (sj == 0 && sk == 0 && sb == 0 && sc == 0)
        adj->bg->bar_goovv_aa[((pj * oa + pk) * va + pb) * va + pc] += val;
      else if (sj == 1 && sk == 1 && sb == 1 && sc == 1)
        adj->bg->bar_goovv_bb[((pj * ob + pk) * vb + pb) * vb + pc] += val;
      else if (sj == 0 && sk == 1 && sb == 0 && sc == 1)
        adj->bg->bar_goovv_ab[((pj * ob + pk) * va + pb) * vb + pc] += val;
      else if (sj == 1 && sk == 0 && sb == 0 && sc == 1)
        adj->bg->bar_goovv_ab[((pk * ob + pj) * va + pb) * vb + pc] -= val;
      else if (sj == 0 && sk == 1 && sb == 1 && sc == 0)
        adj->bg->bar_goovv_ab[((pj * ob + pk) * va + pc) * vb + pb] -= val;
      else if (sj == 1 && sk == 0 && sb == 1 && sc == 0)
        adj->bg->bar_goovv_ab[((pk * ob + pj) * va + pc) * vb + pb] += val;
    };

    const std::array<std::array<int, 3>, 3> cyc = {{{0, 1, 2}, {1, 2, 0}, {2, 0, 1}}};

    // Generic mixed-sector runner: s_occ = {s0, s1, s2}, s_vir = {s0, s1, s2}.
    auto run_mixed = [&](std::array<int, 3> sp, std::size_t sec_idx) {
      const std::size_t o0 = sp[0] == 0 ? oa : ob;
      const std::size_t o1 = sp[1] == 0 ? oa : ob;
      const std::size_t o2 = sp[2] == 0 ? oa : ob;
      const std::size_t v0 = sp[0] == 0 ? va : vb;
      const std::size_t v1 = sp[1] == 0 ? va : vb;
      const std::size_t v2 = sp[2] == 0 ? va : vb;
      const bool pair01 = (sp[0] == sp[1]);  // true for aab (i < j), false for abb (j < k)
      if ((pair01 && (o0 < 2 || o2 < 1 || v0 < 2 || v2 < 1)) ||
          (!pair01 && (o0 < 1 || o1 < 2 || v0 < 1 || v1 < 2))) {
        return;
      }
      W.assign(v0 * v1 * v2, 0.0);
      V.assign(v0 * v1 * v2, 0.0);
      if (do_rev) {
        bar_W.assign(v0 * v1 * v2, 0.0);
        bar_V.assign(v0 * v1 * v2, 0.0);
      }
      const auto& eo0 = sp[0] == 0 ? eps_oa : eps_ob;
      const auto& eo1 = sp[1] == 0 ? eps_oa : eps_ob;
      const auto& eo2 = sp[2] == 0 ? eps_oa : eps_ob;
      const auto& ev0 = sp[0] == 0 ? eps_va : eps_vb;
      const auto& ev1 = sp[1] == 0 ? eps_va : eps_vb;
      const auto& ev2 = sp[2] == 0 ? eps_va : eps_vb;
      auto& eocc0 = sp[0] == 0 ? out.e_occ_alpha : out.e_occ_beta;
      auto& eocc1 = sp[1] == 0 ? out.e_occ_alpha : out.e_occ_beta;
      auto& eocc2 = sp[2] == 0 ? out.e_occ_alpha : out.e_occ_beta;

      const std::size_t v_max = std::max(va, vb);
      const std::size_t o_max = std::max(oa, ob);
      std::vector<double> a_e(v_max * v_max, 0.0), b_e(v_max * v_max * v_max, 0.0);
      std::vector<double> a_m(v_max * o_max, 0.0), b_m(o_max * v_max * v_max, 0.0);
      std::vector<double> tmp_w(v0 * v1 * v2, 0.0);
      std::vector<double> bw_perm(v0 * v1 * v2, 0.0);
      std::vector<double> bar_ae(v_max * v_max, 0.0), bar_be(v_max * v_max * v_max, 0.0);
      std::vector<double> bar_am(v_max * o_max, 0.0), bar_bm(o_max * v_max * v_max, 0.0);
      const std::array<std::size_t, 3> vdims = {v0, v1, v2};

      for (std::size_t i = 0; i < o0; ++i) {
        const std::size_t j_start = pair01 ? (i + 1) : 0;
        for (std::size_t j = j_start; j < o1; ++j) {
          const std::size_t k_start = pair01 ? 0 : (j + 1);
          for (std::size_t k = k_start; k < o2; ++k) {
            out.sector_triples[sec_idx] += 1.0;
            std::fill(W.begin(), W.end(), 0.0);
            std::fill(V.begin(), V.end(), 0.0);
            const std::array<std::size_t, 3> oidx = {i, j, k};
            for (const auto& oc : cyc) {
              const int si = sp[oc[0]], sj = sp[oc[1]], sk = sp[oc[2]];
              const std::size_t pi = oidx[oc[0]], pj = oidx[oc[1]], pk = oidx[oc[2]];
              for (const auto& vc : cyc) {
                const int sa = sp[vc[0]], sb = sp[vc[1]], sc = sp[vc[2]];
                const std::size_t va_p = vdims[vc[0]], vb_p = vdims[vc[1]], vc_p = vdims[vc[2]];
                const std::size_t vbc = vb_p * vc_p;
                const int se = sj + sk - sa;
                const bool has_e = (se == 0 || se == 1) && (si + se == sc + sb);
                const int sm = sb + sc - si;
                const bool has_m = (sm == 0 || sm == 1) && (sj + sk == sm + sa);
                const bool has_v = (si == sa) && (sj + sk == sb + sc);
                const std::size_t ve_dim = (se == 0) ? va : vb;
                const std::size_t om_dim = (sm == 0) ? oa : ob;

                if (has_e || has_m) {
                  if (has_e) {
                    for (std::size_t pa = 0; pa < va_p; ++pa)
                      for (std::size_t e = 0; e < ve_dim; ++e)
                        a_e[pa * ve_dim + e] = get_t2(sj, sk, sa, se, pj, pk, pa, e);
                    for (std::size_t e = 0; e < ve_dim; ++e)
                      for (std::size_t pb = 0; pb < vb_p; ++pb)
                        for (std::size_t pc = 0; pc < vc_p; ++pc)
                          b_e[e * vbc + pb * vc_p + pc] = get_govvv(si, se, sc, sb, pi, e, pc, pb);
                    tensor::cpu_gemm('N', 'N', va_p, vbc, ve_dim, a_e.data(), b_e.data(),
                                     tmp_w.data(), 1.0, 0.0, plan);
                  }
                  if (has_m) {
                    for (std::size_t pa = 0; pa < va_p; ++pa)
                      for (std::size_t m = 0; m < om_dim; ++m)
                        a_m[pa * om_dim + m] = get_gooov(sj, sk, sm, sa, pj, pk, m, pa);
                    for (std::size_t m = 0; m < om_dim; ++m)
                      for (std::size_t pb = 0; pb < vb_p; ++pb)
                        for (std::size_t pc = 0; pc < vc_p; ++pc)
                          b_m[m * vbc + pb * vc_p + pc] = get_t2(si, sm, sb, sc, pi, m, pb, pc);
                    tensor::cpu_gemm('N', 'N', va_p, vbc, om_dim, a_m.data(), b_m.data(),
                                     tmp_w.data(), -1.0, has_e ? 1.0 : 0.0, plan);
                  }
                  for (std::size_t a = 0; a < v0; ++a)
                    for (std::size_t b = 0; b < v1; ++b)
                      for (std::size_t c = 0; c < v2; ++c) {
                        const std::array<std::size_t, 3> vidx = {a, b, c};
                        W[(a * v1 + b) * v2 + c] +=
                            tmp_w[(vidx[vc[0]] * vb_p + vidx[vc[1]]) * vc_p + vidx[vc[2]]];
                      }
                }
                if (has_v) {
                  for (std::size_t a = 0; a < v0; ++a)
                    for (std::size_t b = 0; b < v1; ++b)
                      for (std::size_t c = 0; c < v2; ++c) {
                        const std::array<std::size_t, 3> vidx = {a, b, c};
                        const std::size_t pa = vidx[vc[0]], pb = vidx[vc[1]], pc = vidx[vc[2]];
                        const double t1_val = (si == 0) ? t1a[pi * va + pa] : t1b[pi * vb + pa];
                        const double fov_val =
                            (si == 0) ? g.fov_a[pi * va + pa] : g.fov_b[pi * vb + pa];
                        V[(a * v1 + b) * v2 + c] +=
                            t1_val * get_goovv(sj, sk, sb, sc, pj, pk, pb, pc) +
                            fov_val * get_t2(sj, sk, sb, sc, pj, pk, pb, pc);
                      }
                }
              }
            }
            out.work += 9 * v0 * v1 * v2 * (va + vb + oa + ob) / 2;

            double e_ijk = 0.0;
            double w_ijk = 1.0;
            if (do_rev) {
              const double wi = sp[0] == 0 ? adj->w_occ_alpha[i] : adj->w_occ_beta[i];
              const double wj = sp[1] == 0 ? adj->w_occ_alpha[j] : adj->w_occ_beta[j];
              const double wk = sp[2] == 0 ? adj->w_occ_alpha[k] : adj->w_occ_beta[k];
              w_ijk = (wi + wj + wk) / 3.0;
            }
            const double eo_sum = eo0[i] + eo1[j] + eo2[k];
            for (std::size_t a = 0; a < v0; ++a) {
              for (std::size_t b = 0; b < v1; ++b) {
                for (std::size_t c = 0; c < v2; ++c) {
                  const std::size_t abc = (a * v1 + b) * v2 + c;
                  const double denom = eo_sum - ev0[a] - ev1[b] - ev2[c];
                  if (!std::isfinite(denom) || std::abs(denom) <= 1.0e-12) {
                    throw std::invalid_argument(
                        "singular or non-finite mixed-spin triples energy denominator");
                  }
                  const double wv = W[abc];
                  const double vv_val = V[abc];
                  const double contrib = 0.5 * wv * (wv + vv_val) / denom;
                  e_ijk += contrib;
                  if (do_rev) {
                    const double fac = w_ijk * 0.5 / denom;
                    bar_W[abc] = fac * (2.0 * wv + vv_val);
                    bar_V[abc] = fac * wv;
                    const double bd = -w_ijk * contrib / denom;
                    (sp[0] == 0 ? adj->bg->bar_foo_a[i * oa + i]
                                : adj->bg->bar_foo_b[i * ob + i]) += bd;
                    (sp[1] == 0 ? adj->bg->bar_foo_a[j * oa + j]
                                : adj->bg->bar_foo_b[j * ob + j]) += bd;
                    (sp[2] == 0 ? adj->bg->bar_foo_a[k * oa + k]
                                : adj->bg->bar_foo_b[k * ob + k]) += bd;
                    (sp[0] == 0 ? adj->bg->bar_fvv_a[a * va + a]
                                : adj->bg->bar_fvv_b[a * vb + a]) -= bd;
                    (sp[1] == 0 ? adj->bg->bar_fvv_a[b * va + b]
                                : adj->bg->bar_fvv_b[b * vb + b]) -= bd;
                    (sp[2] == 0 ? adj->bg->bar_fvv_a[c * va + c]
                                : adj->bg->bar_fvv_b[c * vb + c]) -= bd;
                  }
                }
              }
            }
            out.sector_energies[sec_idx] += e_ijk;
            out.e_total += e_ijk;
            eocc0[i] += e_ijk / 3.0;
            eocc1[j] += e_ijk / 3.0;
            eocc2[k] += e_ijk / 3.0;

            if (do_rev) {
              for (const auto& oc : cyc) {
                const int si = sp[oc[0]], sj = sp[oc[1]], sk = sp[oc[2]];
                const std::size_t pi = oidx[oc[0]], pj = oidx[oc[1]], pk = oidx[oc[2]];
                for (const auto& vc : cyc) {
                  const int sa = sp[vc[0]], sb = sp[vc[1]], sc = sp[vc[2]];
                  const std::size_t va_p = vdims[vc[0]], vb_p = vdims[vc[1]], vc_p = vdims[vc[2]];
                  const std::size_t vbc = vb_p * vc_p;
                  const int se = sj + sk - sa;
                  const bool has_e = (se == 0 || se == 1) && (si + se == sc + sb);
                  const int sm = sb + sc - si;
                  const bool has_m = (sm == 0 || sm == 1) && (sj + sk == sm + sa);
                  const bool has_v = (si == sa) && (sj + sk == sb + sc);
                  const std::size_t ve_dim = (se == 0) ? va : vb;
                  const std::size_t om_dim = (sm == 0) ? oa : ob;

                  if (has_e || has_m) {
                    for (std::size_t a = 0; a < v0; ++a)
                      for (std::size_t b = 0; b < v1; ++b)
                        for (std::size_t c = 0; c < v2; ++c) {
                          const std::array<std::size_t, 3> vidx = {a, b, c};
                          bw_perm[(vidx[vc[0]] * vb_p + vidx[vc[1]]) * vc_p + vidx[vc[2]]] =
                              bar_W[(a * v1 + b) * v2 + c];
                        }
                    if (has_e) {
                      for (std::size_t pa = 0; pa < va_p; ++pa)
                        for (std::size_t e = 0; e < ve_dim; ++e)
                          a_e[pa * ve_dim + e] = get_t2(sj, sk, sa, se, pj, pk, pa, e);
                      for (std::size_t e = 0; e < ve_dim; ++e)
                        for (std::size_t pb = 0; pb < vb_p; ++pb)
                          for (std::size_t pc = 0; pc < vc_p; ++pc)
                            b_e[e * vbc + pb * vc_p + pc] =
                                get_govvv(si, se, sc, sb, pi, e, pc, pb);
                      tensor::cpu_gemm('N', 'T', va_p, ve_dim, vbc, bw_perm.data(), b_e.data(),
                                       bar_ae.data(), 1.0, 0.0, plan);
                      tensor::cpu_gemm('T', 'N', ve_dim, vbc, va_p, a_e.data(), bw_perm.data(),
                                       bar_be.data(), 1.0, 0.0, plan);
                      for (std::size_t pa = 0; pa < va_p; ++pa)
                        for (std::size_t e = 0; e < ve_dim; ++e)
                          add_bt2(sj, sk, sa, se, pj, pk, pa, e, bar_ae[pa * ve_dim + e]);
                      for (std::size_t e = 0; e < ve_dim; ++e)
                        for (std::size_t pb = 0; pb < vb_p; ++pb)
                          for (std::size_t pc = 0; pc < vc_p; ++pc)
                            add_bgovvv(si, se, sc, sb, pi, e, pc, pb,
                                       bar_be[e * vbc + pb * vc_p + pc]);
                    }
                    if (has_m) {
                      for (std::size_t pa = 0; pa < va_p; ++pa)
                        for (std::size_t m = 0; m < om_dim; ++m)
                          a_m[pa * om_dim + m] = get_gooov(sj, sk, sm, sa, pj, pk, m, pa);
                      for (std::size_t m = 0; m < om_dim; ++m)
                        for (std::size_t pb = 0; pb < vb_p; ++pb)
                          for (std::size_t pc = 0; pc < vc_p; ++pc)
                            b_m[m * vbc + pb * vc_p + pc] = get_t2(si, sm, sb, sc, pi, m, pb, pc);
                      tensor::cpu_gemm('N', 'T', va_p, om_dim, vbc, bw_perm.data(), b_m.data(),
                                       bar_am.data(), -1.0, 0.0, plan);
                      tensor::cpu_gemm('T', 'N', om_dim, vbc, va_p, a_m.data(), bw_perm.data(),
                                       bar_bm.data(), -1.0, 0.0, plan);
                      for (std::size_t pa = 0; pa < va_p; ++pa)
                        for (std::size_t m = 0; m < om_dim; ++m)
                          add_bgooov(sj, sk, sm, sa, pj, pk, m, pa, bar_am[pa * om_dim + m]);
                      for (std::size_t m = 0; m < om_dim; ++m)
                        for (std::size_t pb = 0; pb < vb_p; ++pb)
                          for (std::size_t pc = 0; pc < vc_p; ++pc)
                            add_bt2(si, sm, sb, sc, pi, m, pb, pc,
                                    bar_bm[m * vbc + pb * vc_p + pc]);
                    }
                  }
                  if (has_v) {
                    for (std::size_t a = 0; a < v0; ++a)
                      for (std::size_t b = 0; b < v1; ++b)
                        for (std::size_t c = 0; c < v2; ++c) {
                          const double bv = bar_V[(a * v1 + b) * v2 + c];
                          if (bv == 0.0) continue;
                          const std::array<std::size_t, 3> vidx = {a, b, c};
                          const std::size_t pa = vidx[vc[0]], pb = vidx[vc[1]], pc = vidx[vc[2]];
                          const double g_val = get_goovv(sj, sk, sb, sc, pj, pk, pb, pc);
                          const double t2_val = get_t2(sj, sk, sb, sc, pj, pk, pb, pc);
                          if (si == 0) {
                            adj->bar_t1a[pi * va + pa] += bv * g_val;
                            adj->bg->bar_fov_a[pi * va + pa] += bv * t2_val;
                            add_bgoovv(sj, sk, sb, sc, pj, pk, pb, pc, bv * t1a[pi * va + pa]);
                            add_bt2(sj, sk, sb, sc, pj, pk, pb, pc, bv * g.fov_a[pi * va + pa]);
                          } else {
                            adj->bar_t1b[pi * vb + pa] += bv * g_val;
                            adj->bg->bar_fov_b[pi * vb + pa] += bv * t2_val;
                            add_bgoovv(sj, sk, sb, sc, pj, pk, pb, pc, bv * t1b[pi * vb + pa]);
                            add_bt2(sj, sk, sb, sc, pj, pk, pb, pc, bv * g.fov_b[pi * vb + pa]);
                          }
                        }
                  }
                }
              }
            }
          }
        }
      }
    };

    run_mixed({0, 0, 1}, 1);  // aab
    run_mixed({0, 1, 1}, 2);  // abb
  };
  eval_mixed_aab();
  return out;
}

}  // namespace

namespace detail {

MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_uhf_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options) {
  if (options.triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
    throw std::invalid_argument(
        "Köhn (T)-F12 is defined only for closed-shell RHF singlets (#3202); "
        "use ConventionalT or TPlus for open-shell UHF");
  }
  const bool compute_forces = options.mp2_f12.compute_forces;
  const auto& plan = options.mp2_f12.linalg_plan;
  ScopedUccsdLinalgPlan scoped_plan(plan);

  namespace same_aot = generativeqc::f12::same_spin_generated;
  namespace opp_aot = generativeqc::f12::opp_spin_generated;
  namespace vtile_aot = generativeqc::f12::cc_v_tile_generated;

  // 1. Prepare shared open-shell DF-UHF + CABS+ + correlation DF session.
  MolecularDfMp2F12Options mp2_opts = options.mp2_f12;
  mp2_opts.unrestricted = true;
  const auto session = MolecularUhfF12ForceSession::prepare(obs_system, cabs_system, df_aux_system,
                                                            compute_forces, mp2_opts);
  const auto& state = session.state();
  scoped_plan.set_compensated_pair_gemm(state.used_inverse_cholesky_whitening);
  const std::size_t oa_full = state.n_occ_alpha;
  const std::size_t ob_full = state.n_occ_beta;
  const std::size_t va = state.n_vir_alpha;
  const std::size_t vb = state.n_vir_beta;
  const std::size_t n_mo = state.n_mo_obs;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const auto& b_mo_a = session.b_mo_corr_alpha();
  const auto& b_mo_b = session.b_mo_corr_beta();
  const auto& fit_obs_a = session.fit_coul_obs_alpha();
  const auto& fit_obs_b = session.fit_coul_obs_beta();
  const auto& raw_obs_a = session.raw_coul_obs_alpha();
  const auto& raw_obs_b = session.raw_coul_obs_beta();

  // Resolve active occupied indices per spin channel (#3588 Part 1.2 / 2.2a): frozen core orbitals
  // stay in HF, extended Fock, CABS singles, P_OBS, and Q_12; MP2, CC, and triples correlate active
  // occupied orbitals only.
  const auto& frozen_b = options.mp2_f12.frozen_occupied_indices_beta.empty()
                             ? options.mp2_f12.frozen_occupied_indices
                             : options.mp2_f12.frozen_occupied_indices_beta;
  const auto occ_space_a = resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs_alpha,
      state.orbital_energies_obs_alpha, oa_full, options.mp2_f12.n_frozen_core,
      options.mp2_f12.frozen_occupied_indices, options.mp2_f12.frozen_core_policy,
      options.mp2_f12.use_shell_character_frozen_core, options.mp2_f12.frozen_core_min_shell_gap_eh,
      plan, "compute_molecular_df_ccsd_f12b_uhf_cpu(alpha)", /*allow_empty=*/true, "alpha");
  const auto occ_space_b = resolve_molecular_occupied_space_cpu(
      obs_system, state.obs_overlap, state.mo_coefficients_obs_beta,
      state.orbital_energies_obs_beta, ob_full, options.mp2_f12.n_frozen_core, frozen_b,
      options.mp2_f12.frozen_core_policy, options.mp2_f12.use_shell_character_frozen_core,
      options.mp2_f12.frozen_core_min_shell_gap_eh, plan,
      "compute_molecular_df_ccsd_f12b_uhf_cpu(beta)", /*allow_empty=*/true, "beta");
  const auto& active_occ_a = occ_space_a.active_indices;
  const auto& active_occ_b = occ_space_b.active_indices;
  if (active_occ_a.empty() && active_occ_b.empty()) {
    throw std::invalid_argument(
        "compute_molecular_df_ccsd_f12b_uhf_cpu: frozen-core selection leaves zero active occupied "
        "orbitals");
  }
  validate_frozen_core_orbital_gap(oa_full, active_occ_a, state.fock_ri_alpha, n_ri,
                                   "compute_molecular_df_ccsd_f12b_uhf_cpu(alpha)");
  validate_frozen_core_orbital_gap(ob_full, active_occ_b, state.fock_ri_beta, n_ri,
                                   "compute_molecular_df_ccsd_f12b_uhf_cpu(beta)");
  const std::size_t oa = active_occ_a.size();
  const std::size_t ob = active_occ_b.size();
  const std::size_t n_frz = occ_space_a.frozen_indices.size();
  const std::size_t n_frz_b = occ_space_b.frozen_indices.size();
  std::vector<std::size_t> vir_a_full(va, 0), vir_b_full(vb, 0);
  for (std::size_t a = 0; a < va; ++a) vir_a_full[a] = oa_full + a;
  for (std::size_t b = 0; b < vb; ++b) vir_b_full[b] = ob_full + b;

  std::size_t total_work = 0;

  // 2. Spin-resolved CABS singles (0.5 * spatial formula per spin channel, full occupied space).
  double e_cabs_total = 0.0;
  std::vector<double> bar_fock_cabs_a(n_ri * n_ri, 0.0);
  std::vector<double> bar_fock_cabs_b(n_ri * n_ri, 0.0);
  if (options.enable_f12 && n_cabs > 0) {
    if (oa_full > 0) {
      const auto ca =
          solve_cabs_singles_cpu(oa_full, n_ri, state.fock_ri_alpha, compute_forces, plan);
      e_cabs_total += 0.5 * ca.energy;
      total_work += ca.contraction_work;
      if (compute_forces) {
        for (std::size_t k = 0; k < n_ri * n_ri; ++k) bar_fock_cabs_a[k] = 0.5 * ca.bar_fock[k];
      }
    }
    if (ob_full > 0) {
      const auto cb =
          solve_cabs_singles_cpu(ob_full, n_ri, state.fock_ri_beta, compute_forces, plan);
      e_cabs_total += 0.5 * cb.energy;
      total_work += cb.contraction_work;
      if (compute_forces) {
        for (std::size_t k = 0; k < n_ri * n_ri; ++k) bar_fock_cabs_b[k] = 0.5 * cb.bar_fock[k];
      }
    }
  }

  // 3. Build canonical UCCSD integrals and orbital energies on the active occupied space.
  const UccsdIntegrals g =
      build_uccsd_integrals(active_occ_a, active_occ_b, oa_full, ob_full, va, vb, n_aux, n_ri,
                            state.fock_ri_alpha, state.fock_ri_beta, b_mo_a, b_mo_b, plan);
  std::vector<double> eps_oa(oa, 0.0), eps_va(va, 0.0), eps_ob(ob, 0.0), eps_vb(vb, 0.0);
  for (std::size_t i = 0; i < oa; ++i) {
    eps_oa[i] = state.fock_ri_alpha[active_occ_a[i] * n_ri + active_occ_a[i]];
  }
  for (std::size_t a = 0; a < va; ++a) {
    eps_va[a] = state.fock_ri_alpha[(oa_full + a) * n_ri + (oa_full + a)];
  }
  for (std::size_t i = 0; i < ob; ++i) {
    eps_ob[i] = state.fock_ri_beta[active_occ_b[i] * n_ri + active_occ_b[i]];
  }
  for (std::size_t a = 0; a < vb; ++a) {
    eps_vb[a] = state.fock_ri_beta[(ob_full + a) * n_ri + (ob_full + a)];
  }

  // 4. Spin-resolved UHF MP2-F12/3C(FIX) + C_sp + V_vv + V_vo/V_ov via AOT cc_f12_v_tile (#3588).
  std::vector<double> c_aa(oa * oa * va * va, 0.0);
  std::vector<double> c_bb(ob * ob * vb * vb, 0.0);
  std::vector<double> c_ab(oa * ob * va * vb, 0.0);
  std::vector<double> v_aa(oa * oa * va * va, 0.0);
  std::vector<double> v_bb(ob * ob * vb * vb, 0.0);
  std::vector<double> v_ab(oa * ob * va * vb, 0.0);
  std::vector<double> v_vo_aa(options.enable_f12 ? oa * oa * va * oa : 0, 0.0);
  std::vector<double> v_vo_bb(options.enable_f12 ? ob * ob * vb * ob : 0, 0.0);
  std::vector<double> v_vo_ab(options.enable_f12 ? oa * ob * va * ob : 0, 0.0);
  std::vector<double> v_ov_ab(options.enable_f12 ? oa * ob * oa * vb : 0, 0.0);

  const std::size_t tile_v = std::max<std::size_t>(1, options.v_tile_size);
  const std::size_t max_tile_v =
      std::max<std::size_t>(1, std::min(tile_v, std::max({va, vb, oa, ob})));
  std::vector<double> vtile_arena;
  if (options.enable_f12) {
    const std::size_t v_primal_sz =
        vtile_aot::cc_f12_v_tile_arena_elements(n_mo, n_aux, max_tile_v, max_tile_v);
    const std::size_t v_vjp_sz = compute_forces ? vtile_aot::cc_f12_v_tile_vjp_arena_elements(
                                                      n_mo, n_aux, max_tile_v, max_tile_v)
                                                : 0;
    vtile_arena.assign(std::max(v_primal_sz, v_vjp_sz), 0.0);
  }

  // Helper: evaluate projected V tile over arbitrary OBS left/right index subsets.
  auto eval_v_from_dressed =
      [&](const std::vector<std::size_t>& left_idx, const std::vector<std::size_t>& right_idx,
          const std::vector<double>& gem_obs, const std::vector<double>& fg_block,
          const std::vector<double>& fit_l_obs,
          const std::vector<double>& raw_r_obs) -> std::vector<double> {
    const std::size_t nl = left_idx.size();
    const std::size_t nr = right_idx.size();
    std::vector<double> v_out(nl * nr, 0.0);
    for (std::size_t a0 = 0; a0 < nl; a0 += tile_v) {
      const std::size_t left = std::min(tile_v, nl - a0);
      std::vector<double> fit_left(n_aux * left * n_mo, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p)
        for (std::size_t al = 0; al < left; ++al)
          std::copy_n(fit_l_obs.data() + (p * n_mo + left_idx[a0 + al]) * n_mo, n_mo,
                      fit_left.data() + (p * left + al) * n_mo);
      for (std::size_t b0 = 0; b0 < nr; b0 += tile_v) {
        const std::size_t right = std::min(tile_v, nr - b0);
        std::vector<double> raw_right(n_aux * right * n_mo, 0.0);
        for (std::size_t p = 0; p < n_aux; ++p)
          for (std::size_t bl = 0; bl < right; ++bl)
            std::copy_n(raw_r_obs.data() + (p * n_mo + right_idx[b0 + bl]) * n_mo, n_mo,
                        raw_right.data() + (p * right + bl) * n_mo);
        std::vector<double> fg_tile(left * right, 0.0);
        for (std::size_t al = 0; al < left; ++al)
          for (std::size_t bl = 0; bl < right; ++bl)
            fg_tile[al * right + bl] = fg_block[(a0 + al) * nr + (b0 + bl)];
        vtile_aot::cc_f12_v_tile_Inputs vin{};
        vin.fit_left = fit_left.data();
        vin.geminal_coulomb = fg_tile.data();
        vin.geminal_obs = gem_obs.data();
        vin.raw_coulomb_right = raw_right.data();
        const auto vout =
            vtile_aot::run_cc_f12_v_tile_cpu(n_mo, n_aux, left, right, vin, vtile_arena.data(),
                                             vtile_arena.size(), &dispatch_uccsd_gemm);
        total_work += vtile_aot::cc_f12_v_tile_contraction_work(n_mo, n_aux, left, right);
        for (std::size_t al = 0; al < left; ++al)
          for (std::size_t bl = 0; bl < right; ++bl)
            v_out[(a0 + al) * nr + (b0 + bl)] = vout.v[al * right + bl];
      }
    }
    return v_out;
  };

  // Build C_aa, V_aa, V_vo_aa, C_bb, V_bb, V_vo_bb, C_ab, V_ab, V_vo_ab, V_ov_ab when F12 enabled.
  if (options.enable_f12) {
    // Helper for same-spin C, V_vv, and V_vo (alpha or beta).
    auto build_same_spin_cv = [&](std::size_t o_full, const std::vector<std::size_t>& act_occ,
                                  const std::vector<std::size_t>& vir_idx, std::size_t v,
                                  const std::vector<double>& fock_ri,
                                  const std::vector<std::vector<double>>& fit_by_occ,
                                  const std::vector<std::vector<double>>& raw_f12,
                                  const std::vector<std::vector<double>>& raw_fg,
                                  const std::vector<double>& fit_obs,
                                  const std::vector<double>& raw_obs, std::vector<double>& c_ss,
                                  std::vector<double>& v_ss, std::vector<double>& v_vo_ss) {
      const std::size_t o = act_occ.size();
      std::vector<double> f_vc(v * n_cabs, 0.0);
      for (std::size_t a = 0; a < v; ++a)
        for (std::size_t x = 0; x < n_cabs; ++x)
          f_vc[a * n_cabs + x] = fock_ri[(o_full + a) * n_ri + (n_mo + x)];
      for (std::size_t i = 0; i < o; ++i) {
        const std::size_t ifull = act_occ[i];
        for (std::size_t j = i + 1; j < o; ++j) {
          const std::size_t jfull = act_occ[j];
          // C_ss = 1/4 (C_dir - C_dir^T) from f_vc, f_cv.
          const auto g_vc = build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, v, o_full, n_cabs, n_mo, fit_by_occ[ifull], fit_by_occ[jfull],
              raw_f12[ifull], raw_f12[jfull], state.metric_f12, plan);
          const auto g_cv = build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_cabs, n_mo, v, o_full, fit_by_occ[ifull], fit_by_occ[jfull],
              raw_f12[ifull], raw_f12[jfull], state.metric_f12, plan);
          std::vector<double> c_dir(v * v, 0.0);
          if (n_cabs > 0) {
            tensor::cpu_gemm('N', 'T', v, v, n_cabs, g_vc.data(), f_vc.data(), c_dir.data(), 1.0,
                             0.0, plan);
            tensor::cpu_gemm('N', 'N', v, v, n_cabs, f_vc.data(), g_cv.data(), c_dir.data(), 1.0,
                             1.0, plan);
          }
          for (std::size_t a = 0; a < v; ++a) {
            for (std::size_t b = 0; b < v; ++b) {
              const double cab = 0.25 * (c_dir[a * v + b] - c_dir[b * v + a]);
              c_ss[((i * o + j) * v + a) * v + b] = cab;
              c_ss[((j * o + i) * v + a) * v + b] = -cab;
            }
          }
          // V_ss and V_vo_ss = projected V on antisymmetrized (1/4 (M - M^T)) geminal & fg.
          const auto g_obs_raw = build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_mo, 0, n_mo, 0, fit_by_occ[ifull], fit_by_occ[jfull], raw_f12[ifull],
              raw_f12[jfull], state.metric_f12, plan);
          const auto fg_obs_raw = build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_mo, 0, n_mo, 0, fit_by_occ[ifull], fit_by_occ[jfull], raw_fg[ifull],
              raw_fg[jfull], state.metric_f12_over_coulomb, plan);
          std::vector<double> g_obs_as(n_mo * n_mo, 0.0);
          for (std::size_t p = 0; p < n_mo; ++p)
            for (std::size_t q = 0; q < n_mo; ++q)
              g_obs_as[p * n_mo + q] = 0.25 * (g_obs_raw[p * n_mo + q] - g_obs_raw[q * n_mo + p]);
          std::vector<double> fg_vv_as(v * v, 0.0);
          for (std::size_t a = 0; a < v; ++a)
            for (std::size_t b = 0; b < v; ++b)
              fg_vv_as[a * v + b] = 0.25 * (fg_obs_raw[(o_full + a) * n_mo + (o_full + b)] -
                                            fg_obs_raw[(o_full + b) * n_mo + (o_full + a)]);
          const auto v_pair =
              eval_v_from_dressed(vir_idx, vir_idx, g_obs_as, fg_vv_as, fit_obs, raw_obs);
          for (std::size_t a = 0; a < v; ++a) {
            for (std::size_t b = 0; b < v; ++b) {
              const double vab = v_pair[a * v + b];
              v_ss[((i * o + j) * v + a) * v + b] = vab;
              v_ss[((j * o + i) * v + a) * v + b] = -vab;
            }
          }
          std::vector<double> fg_vo_as(v * o, 0.0);
          for (std::size_t a = 0; a < v; ++a)
            for (std::size_t k = 0; k < o; ++k)
              fg_vo_as[a * o + k] = 0.25 * (fg_obs_raw[(o_full + a) * n_mo + act_occ[k]] -
                                            fg_obs_raw[act_occ[k] * n_mo + (o_full + a)]);
          const auto v_vo_pair =
              eval_v_from_dressed(vir_idx, act_occ, g_obs_as, fg_vo_as, fit_obs, raw_obs);
          for (std::size_t a = 0; a < v; ++a) {
            for (std::size_t k = 0; k < o; ++k) {
              const double vak = v_vo_pair[a * o + k];
              v_vo_ss[((i * o + j) * v + a) * o + k] = vak;
              v_vo_ss[((j * o + i) * v + a) * o + k] = -vak;
            }
          }
        }
      }
    };
    build_same_spin_cv(oa_full, active_occ_a, vir_a_full, va, state.fock_ri_alpha,
                       state.fit_by_occ_alpha, state.raw_f12_by_occ_alpha,
                       state.raw_f12_over_coulomb_by_occ_alpha, fit_obs_a, raw_obs_a, c_aa, v_aa,
                       v_vo_aa);
    build_same_spin_cv(ob_full, active_occ_b, vir_b_full, vb, state.fock_ri_beta,
                       state.fit_by_occ_beta, state.raw_f12_by_occ_beta,
                       state.raw_f12_over_coulomb_by_occ_beta, fit_obs_b, raw_obs_b, c_bb, v_bb,
                       v_vo_bb);

    // Opposite-spin C_ab, V_ab, V_vo_ab, and V_ov_ab with explicit S_ab spin-flipped dressing.
    std::vector<double> fa_vc(va * n_cabs, 0.0);
    for (std::size_t a = 0; a < va; ++a)
      for (std::size_t x = 0; x < n_cabs; ++x)
        fa_vc[a * n_cabs + x] = state.fock_ri_alpha[(oa_full + a) * n_ri + (n_mo + x)];
    std::vector<double> fb_vc(vb * n_cabs, 0.0);
    for (std::size_t b = 0; b < vb; ++b)
      for (std::size_t x = 0; x < n_cabs; ++x)
        fb_vc[b * n_cabs + x] = state.fock_ri_beta[(ob_full + b) * n_ri + (n_mo + x)];
    for (std::size_t i = 0; i < oa; ++i) {
      const std::size_t ifull = active_occ_a[i];
      for (std::size_t j = 0; j < ob; ++j) {
        const std::size_t jfull = active_occ_b[j];
        const auto f_raw_ri = build_robust_df_pair_matrix_uhf(
            n_aux, n_ri, n_ri, 0, n_ri, 0, state.fit_by_occ_alpha[ifull],
            state.fit_by_occ_beta[jfull], state.raw_f12_by_occ_alpha[ifull],
            state.raw_f12_by_occ_beta[jfull], state.metric_f12, plan);
        const auto f_dr = dress_opp_spin_ri(n_ri, f_raw_ri, state.cross_overlap_ri, plan);
        std::vector<double> f_vc(va * n_cabs, 0.0), f_cv(n_cabs * vb, 0.0);
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t x = 0; x < n_cabs; ++x)
            f_vc[a * n_cabs + x] = f_dr[(oa_full + a) * n_ri + (n_mo + x)];
        for (std::size_t x = 0; x < n_cabs; ++x)
          for (std::size_t b = 0; b < vb; ++b)
            f_cv[x * vb + b] = f_dr[(n_mo + x) * n_ri + (ob_full + b)];
        std::vector<double> c_pair(va * vb, 0.0);
        if (n_cabs > 0) {
          tensor::cpu_gemm('N', 'T', va, vb, n_cabs, f_vc.data(), fb_vc.data(), c_pair.data(), 1.0,
                           0.0, plan);
          tensor::cpu_gemm('N', 'N', va, vb, n_cabs, fa_vc.data(), f_cv.data(), c_pair.data(), 1.0,
                           1.0, plan);
        }
        std::copy_n(c_pair.data(), va * vb, c_ab.data() + (i * ob + j) * va * vb);

        const auto fg_raw_ri = build_robust_df_pair_matrix_uhf(
            n_aux, n_ri, n_ri, 0, n_ri, 0, state.fit_by_occ_alpha[ifull],
            state.fit_by_occ_beta[jfull], state.raw_f12_over_coulomb_by_occ_alpha[ifull],
            state.raw_f12_over_coulomb_by_occ_beta[jfull], state.metric_f12_over_coulomb, plan);
        const auto fg_dr = dress_opp_spin_ri(n_ri, fg_raw_ri, state.cross_overlap_ri, plan);
        std::vector<double> gem_obs(n_mo * n_mo, 0.0);
        for (std::size_t p = 0; p < n_mo; ++p)
          for (std::size_t q = 0; q < n_mo; ++q) gem_obs[p * n_mo + q] = f_dr[p * n_ri + q];
        std::vector<double> fg_vv(va * vb, 0.0);
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < vb; ++b)
            fg_vv[a * vb + b] = fg_dr[(oa_full + a) * n_ri + (ob_full + b)];
        const auto v_pair =
            eval_v_from_dressed(vir_a_full, vir_b_full, gem_obs, fg_vv, fit_obs_a, raw_obs_b);
        std::copy_n(v_pair.data(), va * vb, v_ab.data() + (i * ob + j) * va * vb);

        std::vector<double> fg_vo(va * ob, 0.0);
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t k = 0; k < ob; ++k)
            fg_vo[a * ob + k] = fg_dr[(oa_full + a) * n_ri + active_occ_b[k]];
        const auto v_vo_pair =
            eval_v_from_dressed(vir_a_full, active_occ_b, gem_obs, fg_vo, fit_obs_a, raw_obs_b);
        std::copy_n(v_vo_pair.data(), va * ob, v_vo_ab.data() + (i * ob + j) * va * ob);

        std::vector<double> fg_ov(oa * vb, 0.0);
        for (std::size_t k = 0; k < oa; ++k)
          for (std::size_t b = 0; b < vb; ++b)
            fg_ov[k * vb + b] = fg_dr[active_occ_a[k] * n_ri + (ob_full + b)];
        const auto v_ov_pair =
            eval_v_from_dressed(active_occ_a, vir_b_full, gem_obs, fg_ov, fit_obs_a, raw_obs_b);
        std::copy_n(v_ov_pair.data(), oa * vb, v_ov_ab.data() + (i * ob + j) * oa * vb);
      }
    }
  }

  // Build spin-resolved fixed-cusp singles F12 sources matching uccsd_f12_sources.py (#3588 1.1b):
  //   r1a_f12[i, a] = sum_j v_vo_aa[i, j, a, j] + sum_j v_vo_ab[i, j, a, j]
  //   r1b_f12[j, b] = sum_i v_vo_bb[j, i, b, i] + sum_i v_ov_ab[i, j, i, b]
  std::vector<double> r1a_f12(oa * va, 0.0);
  std::vector<double> r1b_f12(ob * vb, 0.0);
  if (options.enable_f12) {
    for (std::size_t i = 0; i < oa; ++i) {
      for (std::size_t a = 0; a < va; ++a) {
        double acc = 0.0;
        for (std::size_t j = 0; j < oa; ++j) acc += v_vo_aa[((i * oa + j) * va + a) * oa + j];
        for (std::size_t j = 0; j < ob; ++j) acc += v_vo_ab[((i * ob + j) * va + a) * ob + j];
        r1a_f12[i * va + a] = acc;
      }
    }
    for (std::size_t j = 0; j < ob; ++j) {
      for (std::size_t b = 0; b < vb; ++b) {
        double acc = 0.0;
        for (std::size_t i = 0; i < ob; ++i) acc += v_vo_bb[((j * ob + i) * vb + b) * ob + i];
        for (std::size_t i = 0; i < oa; ++i) acc += v_ov_ab[((i * ob + j) * oa + i) * vb + b];
        r1b_f12[j * vb + b] = acc;
      }
    }
  }

  // 5. Evaluate UHF MP2-F12/3C(FIX) pair energies, per-occ partitions, and MP2-F12 cotangents.
  double mp2_ord_energy = 0.0;
  double mp2_f12_energy = 0.0;
  double mp2_c_couple_energy = 0.0;
  std::vector<double> e_mp2_occ_a(oa, 0.0), e_mp2_occ_b(ob, 0.0);
  std::vector<double> e_f12_occ_a(oa, 0.0), e_f12_occ_b(ob, 0.0);

  std::optional<MolecularF12UhfRiCotangents> mp2_ord_cot;
  std::optional<MolecularF12UhfRiCotangents> mp2_f12_cot;
  std::optional<MolecularF12UhfRiCotangents> delta_cc_cot;
  if (compute_forces) {
    mp2_ord_cot.emplace(oa_full, ob_full, n_ri, n_aux);
    mp2_f12_cot.emplace(oa_full, ob_full, n_ri, n_aux);
    delta_cc_cot.emplace(oa_full, ob_full, n_ri, n_aux);
    delta_cc_cot->bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
    delta_cc_cot->bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
    delta_cc_cot->bar_fit_coul_obs_alpha.assign(n_aux * n_mo * n_mo, 0.0);
    delta_cc_cot->bar_fit_coul_obs_beta.assign(n_aux * n_mo * n_mo, 0.0);
    delta_cc_cot->bar_raw_coul_obs_alpha.assign(n_aux * n_mo * n_mo, 0.0);
    delta_cc_cot->bar_raw_coul_obs_beta.assign(n_aux * n_mo * n_mo, 0.0);
  }

  auto add_vec = [](std::vector<double>& dst, const double* src) {
    for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
  };
  auto add_occ_slice = [&](std::vector<double>& dst, std::size_t n_occ_spin, std::size_t occ_idx,
                           const double* src) {
    for (std::size_t a = 0; a < n_aux; ++a) {
      double* out_p = dst.data() + (a * n_occ_spin + occ_idx) * n_ri;
      const double* in_p = src + a * n_ri;
      for (std::size_t p = 0; p < n_ri; ++p) out_p[p] += in_p[p];
    }
  };

  // Helper: evaluate same-spin MP2-F12 (alpha or beta) via AOT mp2_f12_same_spin (+ VJP).
  const double bar_one = 1.0, bar_zero = 0.0;
  std::vector<double> bar_c_aa_from_mp2(oa * oa * va * va, 0.0);
  std::vector<double> bar_c_bb_from_mp2(ob * ob * vb * vb, 0.0);
  std::vector<double> bar_c_ab_from_mp2(oa * ob * va * vb, 0.0);
  UccsdIntegralCotangents bg_delta_cc(g);

  auto eval_mp2_same_spin = [&](bool is_alpha, std::size_t o_full,
                                const std::vector<std::size_t>& act_occ, std::size_t v,
                                const std::vector<double>& eps_o, const std::vector<double>& eps_v,
                                const std::vector<double>& g_oovv, const std::vector<double>& c_ss,
                                std::vector<double>& e_mp2_occ, std::vector<double>& e_f12_occ,
                                std::vector<double>& bar_c_from_mp2,
                                std::vector<double>& bar_goovv_delta) {
    const std::size_t o = act_occ.size();
    const auto& fock_ri = is_alpha ? state.fock_ri_alpha : state.fock_ri_beta;
    const auto& exch_ri = is_alpha ? state.exchange_ri_alpha : state.exchange_ri_beta;
    const auto& fit_occ = is_alpha ? state.fit_by_occ_alpha : state.fit_by_occ_beta;
    const auto& rc_occ = is_alpha ? state.raw_coulomb_by_occ_alpha : state.raw_coulomb_by_occ_beta;
    const auto& rf_occ = is_alpha ? state.raw_f12_by_occ_alpha : state.raw_f12_by_occ_beta;
    const auto& rfs_occ =
        is_alpha ? state.raw_f12_squared_by_occ_alpha : state.raw_f12_squared_by_occ_beta;
    const auto& rfg_occ =
        is_alpha ? state.raw_f12_over_coulomb_by_occ_alpha : state.raw_f12_over_coulomb_by_occ_beta;
    const auto& rcm_occ = is_alpha ? state.raw_double_commutator_by_occ_alpha
                                   : state.raw_double_commutator_by_occ_beta;

    std::vector<double> ss_arena;
    if (options.enable_f12 && o >= 2 && v >= 1 && n_cabs >= 1) {
      const std::size_t p_sz = same_aot::mp2_f12_same_spin_arena_elements(o_full, v, n_cabs, n_aux);
      const std::size_t v_sz =
          compute_forces ? same_aot::mp2_f12_same_spin_vjp_arena_elements(o_full, v, n_cabs, n_aux)
                         : 0;
      ss_arena.assign(std::max(p_sz, v_sz), 0.0);
    }
    std::vector<double> sel_i(o_full, 0.0), sel_j(o_full, 0.0);
    for (std::size_t i = 0; i < o; ++i) {
      const std::size_t ifull = act_occ[i];
      for (std::size_t j = i + 1; j < o; ++j) {
        const std::size_t jfull = act_occ[j];
        double e_ord_ij = 0.0;
        double e_cc_ij = 0.0;
        for (std::size_t a = 0; a < v; ++a) {
          for (std::size_t b = 0; b < v; ++b) {
            const std::size_t idx = ((i * o + j) * v + a) * v + b;
            const double gv = g_oovv[idx];
            const double cv = options.enable_f12 ? c_ss[idx] : 0.0;
            const double gap = eps_v[a] + eps_v[b] - eps_o[i] - eps_o[j];
            const double inv_g = 1.0 / gap;
            e_ord_ij -= 0.5 * gv * gv * inv_g;
            if (options.enable_f12) {
              e_cc_ij -= 0.5 * ((gv + cv) * (gv + cv) - gv * gv) * inv_g;
            }
            if (compute_forces) {
              // -E_mp2_ref_ij = +0.5 * (gv + cv)^2 / gap.
              const double mv = gv + cv;
              const double dmv = mv * inv_g;
              bar_goovv_delta[idx] += dmv;
              if (options.enable_f12) bar_c_from_mp2[idx] += dmv;
              const double bgap = -0.5 * mv * mv * inv_g * inv_g;
              auto& bf = is_alpha ? delta_cc_cot->bar_fock_alpha : delta_cc_cot->bar_fock_beta;
              bf[(o_full + a) * n_ri + (o_full + a)] += bgap;
              bf[(o_full + b) * n_ri + (o_full + b)] += bgap;
              bf[ifull * n_ri + ifull] -= bgap;
              bf[jfull * n_ri + jfull] -= bgap;
            }
          }
        }
        mp2_ord_energy += e_ord_ij;
        mp2_c_couple_energy += e_cc_ij;
        e_mp2_occ[i] += 0.5 * e_ord_ij;
        e_mp2_occ[j] += 0.5 * e_ord_ij;

        if (options.enable_f12 && n_cabs > 0) {
          std::fill(sel_i.begin(), sel_i.end(), 0.0);
          std::fill(sel_j.begin(), sel_j.end(), 0.0);
          sel_i[ifull] = 1.0;
          sel_j[jfull] = 1.0;
          same_aot::mp2_f12_same_spin_Inputs sin{};
          sin.exchange = exch_ri.data();
          sin.fit_i = fit_occ[ifull].data();
          sin.fit_j = fit_occ[jfull].data();
          sin.fock = fock_ri.data();
          sin.metric_double_commutator = state.metric_double_commutator.data();
          sin.metric_f12 = state.metric_f12.data();
          sin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
          sin.metric_f12_squared = state.metric_f12_squared.data();
          sin.raw_coulomb_j = rc_occ[jfull].data();
          sin.raw_double_commutator_i = rcm_occ[ifull].data();
          sin.raw_double_commutator_j = rcm_occ[jfull].data();
          sin.raw_f12_i = rf_occ[ifull].data();
          sin.raw_f12_j = rf_occ[jfull].data();
          sin.raw_f12_over_coulomb_i = rfg_occ[ifull].data();
          sin.raw_f12_over_coulomb_j = rfg_occ[jfull].data();
          sin.raw_f12_squared_i = rfs_occ[ifull].data();
          sin.raw_f12_squared_j = rfs_occ[jfull].data();
          sin.select_i = sel_i.data();
          sin.select_j = sel_j.data();
          const auto sout =
              same_aot::run_mp2_f12_same_spin_cpu(o_full, v, n_cabs, n_aux, sin, ss_arena.data(),
                                                  ss_arena.size(), &dispatch_uccsd_pair_gemm);
          total_work += same_aot::mp2_f12_same_spin_contraction_work(o_full, v, n_cabs, n_aux);
          const double ef = sout.pair_energy[0];
          mp2_f12_energy += ef;
          e_f12_occ[i] += 0.5 * ef;
          e_f12_occ[j] += 0.5 * ef;

          if (compute_forces) {
            auto run_ss_vjp = [&](double w_ord, double w_f12, MolecularF12UhfRiCotangents& dst) {
              same_aot::mp2_f12_same_spin_vjp_Inputs vin{};
              vin.bar_ordinary_pair_energy = &w_ord;
              vin.bar_pair_energy = &w_f12;
              vin.exchange = sin.exchange;
              vin.fit_i = sin.fit_i;
              vin.fit_j = sin.fit_j;
              vin.fock = sin.fock;
              vin.metric_double_commutator = sin.metric_double_commutator;
              vin.metric_f12 = sin.metric_f12;
              vin.metric_f12_over_coulomb = sin.metric_f12_over_coulomb;
              vin.metric_f12_squared = sin.metric_f12_squared;
              vin.raw_coulomb_j = sin.raw_coulomb_j;
              vin.raw_double_commutator_i = sin.raw_double_commutator_i;
              vin.raw_double_commutator_j = sin.raw_double_commutator_j;
              vin.raw_f12_i = sin.raw_f12_i;
              vin.raw_f12_j = sin.raw_f12_j;
              vin.raw_f12_over_coulomb_i = sin.raw_f12_over_coulomb_i;
              vin.raw_f12_over_coulomb_j = sin.raw_f12_over_coulomb_j;
              vin.raw_f12_squared_i = sin.raw_f12_squared_i;
              vin.raw_f12_squared_j = sin.raw_f12_squared_j;
              vin.select_i = sin.select_i;
              vin.select_j = sin.select_j;
              const auto vout = same_aot::run_mp2_f12_same_spin_vjp_cpu(
                  o_full, v, n_cabs, n_aux, vin, ss_arena.data(), ss_arena.size(),
                  &dispatch_uccsd_pair_gemm);
              total_work +=
                  same_aot::mp2_f12_same_spin_vjp_contraction_work(o_full, v, n_cabs, n_aux);
              add_vec(is_alpha ? dst.bar_fock_alpha : dst.bar_fock_beta, vout.bar_fock);
              add_vec(is_alpha ? dst.bar_exchange_alpha : dst.bar_exchange_beta, vout.bar_exchange);
              add_occ_slice(is_alpha ? dst.bar_fit_corr_alpha : dst.bar_fit_corr_beta, o_full,
                            ifull, vout.bar_fit_i);
              add_occ_slice(is_alpha ? dst.bar_fit_corr_alpha : dst.bar_fit_corr_beta, o_full,
                            jfull, vout.bar_fit_j);
              add_occ_slice(is_alpha ? dst.bar_raw_coul_corr_alpha : dst.bar_raw_coul_corr_beta,
                            o_full, jfull, vout.bar_raw_coulomb_j);
              add_occ_slice(is_alpha ? dst.bar_raw_f12_alpha : dst.bar_raw_f12_beta, o_full, ifull,
                            vout.bar_raw_f12_i);
              add_occ_slice(is_alpha ? dst.bar_raw_f12_alpha : dst.bar_raw_f12_beta, o_full, jfull,
                            vout.bar_raw_f12_j);
              add_occ_slice(is_alpha ? dst.bar_raw_f12_sq_alpha : dst.bar_raw_f12_sq_beta, o_full,
                            ifull, vout.bar_raw_f12_squared_i);
              add_occ_slice(is_alpha ? dst.bar_raw_f12_sq_alpha : dst.bar_raw_f12_sq_beta, o_full,
                            jfull, vout.bar_raw_f12_squared_j);
              add_occ_slice(is_alpha ? dst.bar_raw_f12_over_r_alpha : dst.bar_raw_f12_over_r_beta,
                            o_full, ifull, vout.bar_raw_f12_over_coulomb_i);
              add_occ_slice(is_alpha ? dst.bar_raw_f12_over_r_alpha : dst.bar_raw_f12_over_r_beta,
                            o_full, jfull, vout.bar_raw_f12_over_coulomb_j);
              add_occ_slice(is_alpha ? dst.bar_raw_comm_alpha : dst.bar_raw_comm_beta, o_full,
                            ifull, vout.bar_raw_double_commutator_i);
              add_occ_slice(is_alpha ? dst.bar_raw_comm_alpha : dst.bar_raw_comm_beta, o_full,
                            jfull, vout.bar_raw_double_commutator_j);
              add_vec(dst.bar_metric_f12, vout.bar_metric_f12);
              add_vec(dst.bar_metric_f12_sq, vout.bar_metric_f12_squared);
              add_vec(dst.bar_metric_f12_over_r, vout.bar_metric_f12_over_coulomb);
              add_vec(dst.bar_metric_comm, vout.bar_metric_double_commutator);
            };
            run_ss_vjp(bar_one, bar_zero, *mp2_ord_cot);
            run_ss_vjp(bar_zero, bar_one, *mp2_f12_cot);
          }
        } else if (compute_forces) {
          // Conventional MP2 (enable_f12 == false) ordinary pullback via OBS goovv.
          UccsdIntegralCotangents bg_ord(g);
          for (std::size_t a = 0; a < v; ++a)
            for (std::size_t b = 0; b < v; ++b) {
              const std::size_t idx = ((i * o + j) * v + a) * v + b;
              const double gv = g_oovv[idx];
              const double inv_g = 1.0 / (eps_v[a] + eps_v[b] - eps_o[i] - eps_o[j]);
              (is_alpha ? bg_ord.bar_goovv_aa[idx] : bg_ord.bar_goovv_bb[idx]) -= gv * inv_g;
              const double bgap = 0.5 * gv * gv * inv_g * inv_g;
              auto& bf = is_alpha ? mp2_ord_cot->bar_fock_alpha : mp2_ord_cot->bar_fock_beta;
              bf[(o_full + a) * n_ri + (o_full + a)] += bgap;
              bf[(o_full + b) * n_ri + (o_full + b)] += bgap;
              bf[ifull * n_ri + ifull] -= bgap;
              bf[jfull * n_ri + jfull] -= bgap;
            }
          if (mp2_ord_cot->bar_b_mo_corr_alpha.empty()) {
            mp2_ord_cot->bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
            mp2_ord_cot->bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
          }
          pullback_uccsd_integrals(g, bg_ord, n_ri, *mp2_ord_cot, plan);
        }
      }
    }
  };
  eval_mp2_same_spin(true, oa_full, active_occ_a, va, eps_oa, eps_va, g.goovv_aa, c_aa, e_mp2_occ_a,
                     e_f12_occ_a, bar_c_aa_from_mp2, bg_delta_cc.bar_goovv_aa);
  eval_mp2_same_spin(false, ob_full, active_occ_b, vb, eps_ob, eps_vb, g.goovv_bb, c_bb,
                     e_mp2_occ_b, e_f12_occ_b, bar_c_bb_from_mp2, bg_delta_cc.bar_goovv_bb);

  // Opposite-spin MP2-F12 via AOT mp2_f12_opp_spin (+ VJP).
  {
    std::vector<double> opp_arena;
    if (options.enable_f12 && oa >= 1 && ob >= 1 && va >= 1 && vb >= 1 && n_cabs >= 1) {
      const std::size_t p_sz =
          opp_aot::mp2_f12_opp_spin_arena_elements(oa_full, ob_full, n_mo, n_ri, n_aux);
      const std::size_t v_sz = compute_forces ? opp_aot::mp2_f12_opp_spin_vjp_arena_elements(
                                                    oa_full, ob_full, n_mo, n_ri, n_aux)
                                              : 0;
      opp_arena.assign(std::max(p_sz, v_sz), 0.0);
    }
    std::vector<double> sel_i(n_ri, 0.0), sel_j(n_ri, 0.0);
    for (std::size_t i = 0; i < oa; ++i) {
      const std::size_t ifull = active_occ_a[i];
      for (std::size_t j = 0; j < ob; ++j) {
        const std::size_t jfull = active_occ_b[j];
        double e_ord_ij = 0.0;
        double e_cc_ij = 0.0;
        for (std::size_t a = 0; a < va; ++a) {
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
            const double gv = g.goovv_ab[idx];
            const double cv = options.enable_f12 ? c_ab[idx] : 0.0;
            const double inv_g = 1.0 / (eps_va[a] + eps_vb[b] - eps_oa[i] - eps_ob[j]);
            e_ord_ij -= gv * gv * inv_g;
            if (options.enable_f12) {
              e_cc_ij -= ((gv + cv) * (gv + cv) - gv * gv) * inv_g;
            }
            if (compute_forces) {
              const double mv = gv + cv;
              const double dmv = 2.0 * mv * inv_g;
              bg_delta_cc.bar_goovv_ab[idx] += dmv;
              if (options.enable_f12) bar_c_ab_from_mp2[idx] += dmv;
              const double bgap = -mv * mv * inv_g * inv_g;
              delta_cc_cot->bar_fock_alpha[(oa_full + a) * n_ri + (oa_full + a)] += bgap;
              delta_cc_cot->bar_fock_beta[(ob_full + b) * n_ri + (ob_full + b)] += bgap;
              delta_cc_cot->bar_fock_alpha[ifull * n_ri + ifull] -= bgap;
              delta_cc_cot->bar_fock_beta[jfull * n_ri + jfull] -= bgap;
            }
          }
        }
        mp2_ord_energy += e_ord_ij;
        mp2_c_couple_energy += e_cc_ij;
        e_mp2_occ_a[i] += 0.5 * e_ord_ij;
        e_mp2_occ_b[j] += 0.5 * e_ord_ij;

        if (options.enable_f12 && n_cabs > 0) {
          std::fill(sel_i.begin(), sel_i.end(), 0.0);
          std::fill(sel_j.begin(), sel_j.end(), 0.0);
          sel_i[ifull] = 1.0;
          sel_j[jfull] = 1.0;
          opp_aot::mp2_f12_opp_spin_Inputs oin{};
          oin.cross_overlap = state.cross_overlap_ri.data();
          oin.exchange_alpha = state.exchange_ri_alpha.data();
          oin.exchange_beta = state.exchange_ri_beta.data();
          oin.fit_i_alpha = state.fit_by_occ_alpha[ifull].data();
          oin.fit_j_beta = state.fit_by_occ_beta[jfull].data();
          oin.fock_alpha = state.fock_ri_alpha.data();
          oin.fock_beta = state.fock_ri_beta.data();
          oin.metric_double_commutator = state.metric_double_commutator.data();
          oin.metric_geminal = state.metric_f12.data();
          oin.metric_geminal_coulomb = state.metric_f12_over_coulomb.data();
          oin.metric_squared_geminal = state.metric_f12_squared.data();
          oin.raw_coulomb_j_beta = state.raw_coulomb_by_occ_beta[jfull].data();
          oin.raw_double_commutator_i_alpha =
              state.raw_double_commutator_by_occ_alpha[ifull].data();
          oin.raw_double_commutator_j_beta = state.raw_double_commutator_by_occ_beta[jfull].data();
          oin.raw_geminal_coulomb_i_alpha = state.raw_f12_over_coulomb_by_occ_alpha[ifull].data();
          oin.raw_geminal_coulomb_j_beta = state.raw_f12_over_coulomb_by_occ_beta[jfull].data();
          oin.raw_geminal_i_alpha = state.raw_f12_by_occ_alpha[ifull].data();
          oin.raw_geminal_j_beta = state.raw_f12_by_occ_beta[jfull].data();
          oin.raw_squared_geminal_i_alpha = state.raw_f12_squared_by_occ_alpha[ifull].data();
          oin.raw_squared_geminal_j_beta = state.raw_f12_squared_by_occ_beta[jfull].data();
          oin.select_i = sel_i.data();
          oin.select_j = sel_j.data();
          const auto oout = opp_aot::run_mp2_f12_opp_spin_cpu(
              oa_full, ob_full, n_mo, n_ri, n_aux, oin, opp_arena.data(), opp_arena.size(),
              &dispatch_uccsd_pair_gemm);
          total_work +=
              opp_aot::mp2_f12_opp_spin_contraction_work(oa_full, ob_full, n_mo, n_ri, n_aux);
          const double ef = oout.pair_energy[0];
          mp2_f12_energy += ef;
          e_f12_occ_a[i] += 0.5 * ef;
          e_f12_occ_b[j] += 0.5 * ef;

          if (compute_forces) {
            auto run_opp_vjp = [&](double w_ord, double w_f12, MolecularF12UhfRiCotangents& dst) {
              opp_aot::mp2_f12_opp_spin_vjp_Inputs vin{};
              vin.bar_ordinary_pair_energy = &w_ord;
              vin.bar_pair_energy = &w_f12;
              vin.cross_overlap = oin.cross_overlap;
              vin.exchange_alpha = oin.exchange_alpha;
              vin.exchange_beta = oin.exchange_beta;
              vin.fit_i_alpha = oin.fit_i_alpha;
              vin.fit_j_beta = oin.fit_j_beta;
              vin.fock_alpha = oin.fock_alpha;
              vin.fock_beta = oin.fock_beta;
              vin.metric_double_commutator = oin.metric_double_commutator;
              vin.metric_geminal = oin.metric_geminal;
              vin.metric_geminal_coulomb = oin.metric_geminal_coulomb;
              vin.metric_squared_geminal = oin.metric_squared_geminal;
              vin.raw_coulomb_j_beta = oin.raw_coulomb_j_beta;
              vin.raw_double_commutator_i_alpha = oin.raw_double_commutator_i_alpha;
              vin.raw_double_commutator_j_beta = oin.raw_double_commutator_j_beta;
              vin.raw_geminal_coulomb_i_alpha = oin.raw_geminal_coulomb_i_alpha;
              vin.raw_geminal_coulomb_j_beta = oin.raw_geminal_coulomb_j_beta;
              vin.raw_geminal_i_alpha = oin.raw_geminal_i_alpha;
              vin.raw_geminal_j_beta = oin.raw_geminal_j_beta;
              vin.raw_squared_geminal_i_alpha = oin.raw_squared_geminal_i_alpha;
              vin.raw_squared_geminal_j_beta = oin.raw_squared_geminal_j_beta;
              vin.select_i = oin.select_i;
              vin.select_j = oin.select_j;
              const auto vout = opp_aot::run_mp2_f12_opp_spin_vjp_cpu(
                  oa_full, ob_full, n_mo, n_ri, n_aux, vin, opp_arena.data(), opp_arena.size(),
                  &dispatch_uccsd_pair_gemm);
              total_work += opp_aot::mp2_f12_opp_spin_vjp_contraction_work(oa_full, ob_full, n_mo,
                                                                           n_ri, n_aux);
              add_vec(dst.bar_cross_overlap, vout.bar_cross_overlap);
              add_vec(dst.bar_fock_alpha, vout.bar_fock_alpha);
              add_vec(dst.bar_fock_beta, vout.bar_fock_beta);
              add_vec(dst.bar_exchange_alpha, vout.bar_exchange_alpha);
              add_vec(dst.bar_exchange_beta, vout.bar_exchange_beta);
              add_occ_slice(dst.bar_fit_corr_alpha, oa_full, ifull, vout.bar_fit_i_alpha);
              add_occ_slice(dst.bar_fit_corr_beta, ob_full, jfull, vout.bar_fit_j_beta);
              add_occ_slice(dst.bar_raw_coul_corr_beta, ob_full, jfull,
                            vout.bar_raw_coulomb_j_beta);
              add_occ_slice(dst.bar_raw_f12_alpha, oa_full, ifull, vout.bar_raw_geminal_i_alpha);
              add_occ_slice(dst.bar_raw_f12_beta, ob_full, jfull, vout.bar_raw_geminal_j_beta);
              add_occ_slice(dst.bar_raw_f12_sq_alpha, oa_full, ifull,
                            vout.bar_raw_squared_geminal_i_alpha);
              add_occ_slice(dst.bar_raw_f12_sq_beta, ob_full, jfull,
                            vout.bar_raw_squared_geminal_j_beta);
              add_occ_slice(dst.bar_raw_f12_over_r_alpha, oa_full, ifull,
                            vout.bar_raw_geminal_coulomb_i_alpha);
              add_occ_slice(dst.bar_raw_f12_over_r_beta, ob_full, jfull,
                            vout.bar_raw_geminal_coulomb_j_beta);
              add_occ_slice(dst.bar_raw_comm_alpha, oa_full, ifull,
                            vout.bar_raw_double_commutator_i_alpha);
              add_occ_slice(dst.bar_raw_comm_beta, ob_full, jfull,
                            vout.bar_raw_double_commutator_j_beta);
              add_vec(dst.bar_metric_f12, vout.bar_metric_geminal);
              add_vec(dst.bar_metric_f12_sq, vout.bar_metric_squared_geminal);
              add_vec(dst.bar_metric_f12_over_r, vout.bar_metric_geminal_coulomb);
              add_vec(dst.bar_metric_comm, vout.bar_metric_double_commutator);
            };
            run_opp_vjp(bar_one, bar_zero, *mp2_ord_cot);
            run_opp_vjp(bar_zero, bar_one, *mp2_f12_cot);
          }
        } else if (compute_forces) {
          UccsdIntegralCotangents bg_ord(g);
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b) {
              const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
              const double gv = g.goovv_ab[idx];
              const double inv_g = 1.0 / (eps_va[a] + eps_vb[b] - eps_oa[i] - eps_ob[j]);
              bg_ord.bar_goovv_ab[idx] -= 2.0 * gv * inv_g;
              const double bgap = gv * gv * inv_g * inv_g;
              mp2_ord_cot->bar_fock_alpha[(oa_full + a) * n_ri + (oa_full + a)] += bgap;
              mp2_ord_cot->bar_fock_beta[(ob_full + b) * n_ri + (ob_full + b)] += bgap;
              mp2_ord_cot->bar_fock_alpha[ifull * n_ri + ifull] -= bgap;
              mp2_ord_cot->bar_fock_beta[jfull * n_ri + jfull] -= bgap;
            }
          if (mp2_ord_cot->bar_b_mo_corr_alpha.empty()) {
            mp2_ord_cot->bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
            mp2_ord_cot->bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
          }
          pullback_uccsd_integrals(g, bg_ord, n_ri, *mp2_ord_cot, plan);
        }
      }
    }
  }
  const double f12_uncoupled_energy = mp2_f12_energy - mp2_c_couple_energy;

  // 6. Solve open-shell DF-UCCSD(-F12b) amplitude equations with Pulay DIIS.
  std::vector<double> t1a(oa * va, 0.0);
  std::vector<double> t1b(ob * vb, 0.0);
  std::vector<double> t2aa(oa * oa * va * va, 0.0);
  std::vector<double> t2ab(oa * ob * va * vb, 0.0);
  std::vector<double> t2bb(ob * ob * vb * vb, 0.0);

  // Initialize from MP2(-F12) doubles.
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b) {
          const std::size_t idx = ((i * oa + j) * va + a) * va + b;
          const double num = g.goovv_aa[idx] + (options.enable_f12 ? c_aa[idx] : 0.0);
          t2aa[idx] = num / (eps_oa[i] + eps_oa[j] - eps_va[a] - eps_va[b]);
        }
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
          const double num = g.goovv_bb[idx] + (options.enable_f12 ? c_bb[idx] : 0.0);
          t2bb[idx] = num / (eps_ob[i] + eps_ob[j] - eps_vb[a] - eps_vb[b]);
        }
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
          const double num = g.goovv_ab[idx] + (options.enable_f12 ? c_ab[idx] : 0.0);
          t2ab[idx] = num / (eps_oa[i] + eps_ob[j] - eps_va[a] - eps_vb[b]);
        }

  const std::size_t aux_tile = std::max<std::size_t>(1, options.ladder_aux_tile);
  const double amp_tol =
      compute_forces ? std::min(options.amplitude_tolerance, 1.0e-11) : options.amplitude_tolerance;
  const double eng_tol =
      compute_forces ? std::min(options.energy_tolerance, 1.0e-12) : options.energy_tolerance;

  const std::size_t s_t1a = t1a.size(), s_t1b = t1b.size(), s_t2aa = t2aa.size(),
                    s_t2ab = t2ab.size(), s_t2bb = t2bb.size();
  const std::size_t full_amp_sz = s_t1a + s_t1b + s_t2aa + s_t2ab + s_t2bb;

  constexpr std::size_t kMaxDiis = 8;
  std::vector<std::vector<double>> diis_vecs;
  std::vector<std::vector<double>> diis_errs;
  double prev_e = std::numeric_limits<double>::quiet_NaN();
  double final_res_norm = 0.0;
  std::size_t iters_done = 0;
  bool converged = false;
  UccsdIntermediates final_inter;

  std::vector<double> r1a, r1b, r2aa, r2ab, r2bb;
  for (std::size_t iter = 1; iter <= options.max_iterations; ++iter) {
    auto inter = build_uccsd_intermediates(g, t1a, t1b, t2aa, t2ab, t2bb);
    eval_uccsd_residuals(g, inter, t1a, t1b, t2aa, t2ab, t2bb, aux_tile, r1a, r1b, r2aa, r2ab, r2bb,
                         total_work);
    if (options.enable_f12) {
      for (std::size_t k = 0; k < s_t1a; ++k) r1a[k] += r1a_f12[k];
      for (std::size_t k = 0; k < s_t1b; ++k) r1b[k] += r1b_f12[k];
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < oa; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < va; ++b) {
              const std::size_t idx = ((i * oa + j) * va + a) * va + b;
              double add = c_aa[idx] + v_aa[idx];
              for (std::size_t k = 0; k < oa; ++k) {
                add -= v_vo_aa[((i * oa + j) * va + a) * oa + k] * t1a[k * va + b];
                add += v_vo_aa[((i * oa + j) * va + b) * oa + k] * t1a[k * va + a];
              }
              r2aa[idx] += add;
            }
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          for (std::size_t a = 0; a < vb; ++a)
            for (std::size_t b = 0; b < vb; ++b) {
              const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
              double add = c_bb[idx] + v_bb[idx];
              for (std::size_t k = 0; k < ob; ++k) {
                add -= v_vo_bb[((i * ob + j) * vb + a) * ob + k] * t1b[k * vb + b];
                add += v_vo_bb[((i * ob + j) * vb + b) * ob + k] * t1b[k * vb + a];
              }
              r2bb[idx] += add;
            }
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b) {
              const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
              double add = c_ab[idx] + v_ab[idx];
              for (std::size_t k = 0; k < ob; ++k) {
                add -= v_vo_ab[((i * ob + j) * va + a) * ob + k] * t1b[k * vb + b];
              }
              for (std::size_t k = 0; k < oa; ++k) {
                add -= v_ov_ab[((i * ob + j) * oa + k) * vb + b] * t1a[k * va + a];
              }
              r2ab[idx] += add;
            }
    }

    double res_sq = 0.0;
    for (double v : r1a) res_sq += v * v;
    for (double v : r1b) res_sq += v * v;
    for (double v : r2aa) res_sq += v * v;
    for (double v : r2ab) res_sq += v * v;
    for (double v : r2bb) res_sq += v * v;
    final_res_norm = full_amp_sz > 0 ? std::sqrt(res_sq / static_cast<double>(full_amp_sz)) : 0.0;

    double e_conv = 0.0;
    for (std::size_t k = 0; k < s_t1a; ++k) e_conv += g.fov_a[k] * t1a[k];
    for (std::size_t k = 0; k < s_t1b; ++k) e_conv += g.fov_b[k] * t1b[k];
    for (std::size_t k = 0; k < s_t2aa; ++k) e_conv += 0.25 * inter.tau_aa[k] * g.goovv_aa[k];
    for (std::size_t k = 0; k < s_t2bb; ++k) e_conv += 0.25 * inter.tau_bb[k] * g.goovv_bb[k];
    for (std::size_t k = 0; k < s_t2ab; ++k) e_conv += inter.tau_ab[k] * g.goovv_ab[k];

    const double de = std::isfinite(prev_e) ? std::abs(e_conv - prev_e) : 1.0;
    prev_e = e_conv;
    iters_done = iter;

    if (final_res_norm < amp_tol && de < eng_tol) {
      converged = true;
      if (compute_forces) final_inter = std::move(inter);
      break;
    }

    std::vector<double> step(full_amp_sz, 0.0);
    std::size_t off = 0;
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t a = 0; a < va; ++a) {
        const std::size_t ia = i * va + a;
        const double dt = r1a[ia] / (eps_oa[i] - eps_va[a]);
        t1a[ia] += dt;
        step[off + ia] = dt;
      }
    off += s_t1a;
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t a = 0; a < vb; ++a) {
        const std::size_t ia = i * vb + a;
        const double dt = r1b[ia] / (eps_ob[i] - eps_vb[a]);
        t1b[ia] += dt;
        step[off + ia] = dt;
      }
    off += s_t1b;
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < va; ++b) {
            const std::size_t idx = ((i * oa + j) * va + a) * va + b;
            const double dt = r2aa[idx] / (eps_oa[i] + eps_oa[j] - eps_va[a] - eps_va[b]);
            t2aa[idx] += dt;
            step[off + idx] = dt;
          }
    off += s_t2aa;
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
            const double dt = r2ab[idx] / (eps_oa[i] + eps_ob[j] - eps_va[a] - eps_vb[b]);
            t2ab[idx] += dt;
            step[off + idx] = dt;
          }
    off += s_t2ab;
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < vb; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
            const double dt = r2bb[idx] / (eps_ob[i] + eps_ob[j] - eps_vb[a] - eps_vb[b]);
            t2bb[idx] += dt;
            step[off + idx] = dt;
          }

    std::vector<double> state_vec(full_amp_sz, 0.0);
    auto it = state_vec.begin();
    it = std::copy(t1a.begin(), t1a.end(), it);
    it = std::copy(t1b.begin(), t1b.end(), it);
    it = std::copy(t2aa.begin(), t2aa.end(), it);
    it = std::copy(t2ab.begin(), t2ab.end(), it);
    std::copy(t2bb.begin(), t2bb.end(), it);
    if (diis_vecs.size() == kMaxDiis) {
      diis_vecs.erase(diis_vecs.begin());
      diis_errs.erase(diis_errs.begin());
    }
    diis_vecs.push_back(std::move(state_vec));
    diis_errs.push_back(std::move(step));

    if (diis_vecs.size() >= 2) {
      const std::size_t m = diis_vecs.size();
      const std::size_t dim = m + 1;
      std::vector<double> bmat(dim * dim, 0.0), rhs(dim, 0.0);
      double max_diag = 0.0;
      for (std::size_t p = 0; p < m; ++p) {
        for (std::size_t q = p; q < m; ++q) {
          double dot = 0.0;
          for (std::size_t k = 0; k < full_amp_sz; ++k) dot += diis_errs[p][k] * diis_errs[q][k];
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
      if (solve_linear_system_uhf(bmat, rhs, dim)) {
        std::fill(t1a.begin(), t1a.end(), 0.0);
        std::fill(t1b.begin(), t1b.end(), 0.0);
        std::fill(t2aa.begin(), t2aa.end(), 0.0);
        std::fill(t2ab.begin(), t2ab.end(), 0.0);
        std::fill(t2bb.begin(), t2bb.end(), 0.0);
        for (std::size_t p = 0; p < m; ++p) {
          const double w = rhs[p];
          const double* sv = diis_vecs[p].data();
          std::size_t o2 = 0;
          for (std::size_t k = 0; k < s_t1a; ++k) t1a[k] += w * sv[o2 + k];
          o2 += s_t1a;
          for (std::size_t k = 0; k < s_t1b; ++k) t1b[k] += w * sv[o2 + k];
          o2 += s_t1b;
          for (std::size_t k = 0; k < s_t2aa; ++k) t2aa[k] += w * sv[o2 + k];
          o2 += s_t2aa;
          for (std::size_t k = 0; k < s_t2ab; ++k) t2ab[k] += w * sv[o2 + k];
          o2 += s_t2ab;
          for (std::size_t k = 0; k < s_t2bb; ++k) t2bb[k] += w * sv[o2 + k];
        }
      }
    }
  }
  if (!converged) {
    throw std::runtime_error("open-shell DF-UCCSD-F12b failed to converge within max_iterations");
  }
  if (!compute_forces) {
    final_inter = build_uccsd_intermediates(g, t1a, t1b, t2aa, t2ab, t2bb);
  }

  // 7. Final UCCSD-F12b correlation energy and direct amplitude/integral gradients (#3588 1.1a-b).
  // Exact spin-orbital equations matching uccsd_f12_sources.py:
  //   E_c_couple = 1/4 sum C_aa t2aa + 1/4 sum C_bb t2bb + sum C_ab t2ab   (connected t2 only!)
  //   E_v_couple = 1/4 sum V_aa tau_aa + 1/4 sum V_bb tau_bb + sum V_ab tau_ab
  //   E_s_couple = sum r1a_f12 * t1a + sum r1b_f12 * t1b
  double e_cc_conv = 0.0;
  double e_c_couple = 0.0;
  double e_v_couple = 0.0;
  double e_s_couple = 0.0;
  std::vector<double> grad_t1a(s_t1a, 0.0), grad_t1b(s_t1b, 0.0);
  std::vector<double> grad_t2aa(s_t2aa, 0.0), grad_t2ab(s_t2ab, 0.0), grad_t2bb(s_t2bb, 0.0);
  std::vector<double> bar_c_aa_cc = bar_c_aa_from_mp2;
  std::vector<double> bar_c_bb_cc = bar_c_bb_from_mp2;
  std::vector<double> bar_c_ab_cc = bar_c_ab_from_mp2;
  std::vector<double> bar_v_aa_cc(s_t2aa, 0.0), bar_v_bb_cc(s_t2bb, 0.0), bar_v_ab_cc(s_t2ab, 0.0);
  const bool f12_force_cot = options.enable_f12 && compute_forces;
  std::vector<double> bar_v_vo_aa_cc(f12_force_cot ? oa * oa * va * oa : 0, 0.0);
  std::vector<double> bar_v_vo_bb_cc(f12_force_cot ? ob * ob * vb * ob : 0, 0.0);
  std::vector<double> bar_v_vo_ab_cc(f12_force_cot ? oa * ob * va * ob : 0, 0.0);
  std::vector<double> bar_v_ov_ab_cc(f12_force_cot ? oa * ob * oa * vb : 0, 0.0);

  for (std::size_t k = 0; k < s_t1a; ++k) {
    e_cc_conv += g.fov_a[k] * t1a[k];
    if (compute_forces) {
      grad_t1a[k] += g.fov_a[k];
      bg_delta_cc.bar_fov_a[k] += t1a[k];
    }
  }
  for (std::size_t k = 0; k < s_t1b; ++k) {
    e_cc_conv += g.fov_b[k] * t1b[k];
    if (compute_forces) {
      grad_t1b[k] += g.fov_b[k];
      bg_delta_cc.bar_fov_b[k] += t1b[k];
    }
  }
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b) {
          const std::size_t idx = ((i * oa + j) * va + a) * va + b;
          const double tv = final_inter.tau_aa[idx];
          const double t2v = t2aa[idx];
          e_cc_conv += 0.25 * tv * g.goovv_aa[idx];
          double w_tau = 0.25 * g.goovv_aa[idx];
          double w_t2_only = 0.0;
          if (options.enable_f12) {
            e_c_couple += 0.25 * t2v * c_aa[idx];
            e_v_couple += 0.25 * tv * v_aa[idx];
            w_tau += 0.25 * v_aa[idx];
            w_t2_only += 0.25 * c_aa[idx];
          }
          if (compute_forces) {
            bg_delta_cc.bar_goovv_aa[idx] += 0.25 * tv;
            if (options.enable_f12) {
              bar_c_aa_cc[idx] += 0.25 * t2v;
              bar_v_aa_cc[idx] += 0.25 * tv;
            }
            grad_t2aa[idx] += w_tau + w_t2_only;
            grad_t1a[i * va + a] += w_tau * t1a[j * va + b];
            grad_t1a[j * va + b] += w_tau * t1a[i * va + a];
            grad_t1a[i * va + b] -= w_tau * t1a[j * va + a];
            grad_t1a[j * va + a] -= w_tau * t1a[i * va + b];
          }
        }
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
          const double tv = final_inter.tau_bb[idx];
          const double t2v = t2bb[idx];
          e_cc_conv += 0.25 * tv * g.goovv_bb[idx];
          double w_tau = 0.25 * g.goovv_bb[idx];
          double w_t2_only = 0.0;
          if (options.enable_f12) {
            e_c_couple += 0.25 * t2v * c_bb[idx];
            e_v_couple += 0.25 * tv * v_bb[idx];
            w_tau += 0.25 * v_bb[idx];
            w_t2_only += 0.25 * c_bb[idx];
          }
          if (compute_forces) {
            bg_delta_cc.bar_goovv_bb[idx] += 0.25 * tv;
            if (options.enable_f12) {
              bar_c_bb_cc[idx] += 0.25 * t2v;
              bar_v_bb_cc[idx] += 0.25 * tv;
            }
            grad_t2bb[idx] += w_tau + w_t2_only;
            grad_t1b[i * vb + a] += w_tau * t1b[j * vb + b];
            grad_t1b[j * vb + b] += w_tau * t1b[i * vb + a];
            grad_t1b[i * vb + b] -= w_tau * t1b[j * vb + a];
            grad_t1b[j * vb + a] -= w_tau * t1b[i * vb + b];
          }
        }
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
          const double tv = final_inter.tau_ab[idx];
          const double t2v = t2ab[idx];
          e_cc_conv += tv * g.goovv_ab[idx];
          double w_tau = g.goovv_ab[idx];
          double w_t2_only = 0.0;
          if (options.enable_f12) {
            e_c_couple += t2v * c_ab[idx];
            e_v_couple += tv * v_ab[idx];
            w_tau += v_ab[idx];
            w_t2_only += c_ab[idx];
          }
          if (compute_forces) {
            bg_delta_cc.bar_goovv_ab[idx] += tv;
            if (options.enable_f12) {
              bar_c_ab_cc[idx] += t2v;
              bar_v_ab_cc[idx] += tv;
            }
            grad_t2ab[idx] += w_tau + w_t2_only;
            grad_t1a[i * va + a] += w_tau * t1b[j * vb + b];
            grad_t1b[j * vb + b] += w_tau * t1a[i * va + a];
          }
        }
  if (options.enable_f12) {
    for (std::size_t i = 0; i < oa; ++i) {
      for (std::size_t a = 0; a < va; ++a) {
        const std::size_t ia = i * va + a;
        e_s_couple += r1a_f12[ia] * t1a[ia];
        if (compute_forces) {
          grad_t1a[ia] += r1a_f12[ia];
          for (std::size_t j = 0; j < oa; ++j) {
            bar_v_vo_aa_cc[((i * oa + j) * va + a) * oa + j] += t1a[ia];
          }
          for (std::size_t j = 0; j < ob; ++j) {
            bar_v_vo_ab_cc[((i * ob + j) * va + a) * ob + j] += t1a[ia];
          }
        }
      }
    }
    for (std::size_t j = 0; j < ob; ++j) {
      for (std::size_t b = 0; b < vb; ++b) {
        const std::size_t jb = j * vb + b;
        e_s_couple += r1b_f12[jb] * t1b[jb];
        if (compute_forces) {
          grad_t1b[jb] += r1b_f12[jb];
          for (std::size_t i = 0; i < ob; ++i) {
            bar_v_vo_bb_cc[((j * ob + i) * vb + b) * ob + i] += t1b[jb];
          }
          for (std::size_t i = 0; i < oa; ++i) {
            bar_v_ov_ab_cc[((i * ob + j) * oa + i) * vb + b] += t1b[jb];
          }
        }
      }
    }
  }

  const double e_cc_f12b =
      options.enable_f12 ? (e_cc_conv + f12_uncoupled_energy + e_c_couple + e_v_couple + e_s_couple)
                         : e_cc_conv;
  const double e_mp2_ref = options.enable_f12 ? (mp2_ord_energy + mp2_f12_energy) : mp2_ord_energy;

  // 8. Optional spin-blocked UHF perturbative triples: ConventionalT or TPlus (#3202, #3530).
  double e_t_conv = 0.0;
  double e_triples = 0.0;
  std::vector<double> tplus_mp2_out;
  std::vector<double> tplus_f12_out;
  std::vector<double> tplus_triples_out;
  std::vector<double> tplus_scales_out;
  std::array<double, 16> telemetry{};
  std::optional<MolecularF12UhfRiCotangents> triples_cot;
  std::vector<double> grad_t1a_t, grad_t1b_t, grad_t2aa_t, grad_t2ab_t, grad_t2bb_t;
  if (options.triples_model == F12TriplesModel::ConventionalT ||
      options.triples_model == F12TriplesModel::TPlus) {
    // Forward pass: get exact sector energies and per-occupied-orbital (T) partition.
    const auto t_fwd = run_uhf_spin_blocked_triples(g, eps_oa, eps_va, eps_ob, eps_vb, t1a, t1b,
                                                    t2aa, t2ab, t2bb, nullptr, plan);
    e_t_conv = t_fwd.e_total;
    total_work += t_fwd.work;
    for (std::size_t s = 0; s < 4; ++s) {
      telemetry[s] = t_fwd.sector_energies[s];
      telemetry[4 + s] = t_fwd.sector_triples[s];
    }
    telemetry[8] = static_cast<double>(t_fwd.work);

    std::vector<double> w_t_a(oa, 1.0), w_t_b(ob, 1.0);
    std::optional<TPlusResult> tplus_res;
    if (options.triples_model == F12TriplesModel::TPlus && options.enable_f12) {
      std::vector<double> mp2_all(oa + ob, 0.0), f12_all(oa + ob, 0.0), t_all(oa + ob, 0.0);
      std::unique_ptr<bool[]> inactive(new bool[oa + ob]{});
      for (std::size_t i = 0; i < oa; ++i) {
        mp2_all[i] = e_mp2_occ_a[i];
        f12_all[i] = e_f12_occ_a[i];
        t_all[i] = t_fwd.e_occ_alpha[i];
        if (mp2_all[i] == 0.0 && f12_all[i] == 0.0 && t_all[i] == 0.0) inactive[i] = true;
      }
      for (std::size_t i = 0; i < ob; ++i) {
        mp2_all[oa + i] = e_mp2_occ_b[i];
        f12_all[oa + i] = e_f12_occ_b[i];
        t_all[oa + i] = t_fwd.e_occ_beta[i];
        if (mp2_all[oa + i] == 0.0 && f12_all[oa + i] == 0.0 && t_all[oa + i] == 0.0) {
          inactive[oa + i] = true;
        }
      }
      tplus_res = compute_tplus_correction_cpu(mp2_all, f12_all, t_all,
                                               std::span<const bool>(inactive.get(), oa + ob));
      e_triples = tplus_res->energy;
      for (std::size_t i = 0; i < oa; ++i) w_t_a[i] = tplus_res->triples_cotangent[i];
      for (std::size_t i = 0; i < ob; ++i) w_t_b[i] = tplus_res->triples_cotangent[oa + i];
      telemetry[9] = std::abs(e_t_conv) > 1.0e-18 ? (e_triples / e_t_conv) : 1.0;
    } else {
      e_triples = e_t_conv;
      telemetry[9] = 1.0;
    }
    tplus_mp2_out.reserve(oa + ob);
    tplus_f12_out.reserve(oa + ob);
    tplus_triples_out.reserve(oa + ob);
    tplus_scales_out.reserve(oa + ob);
    for (std::size_t i = 0; i < oa; ++i) {
      tplus_mp2_out.push_back(e_mp2_occ_a[i]);
      tplus_f12_out.push_back(options.enable_f12 ? e_f12_occ_a[i] : 0.0);
      tplus_triples_out.push_back(t_fwd.e_occ_alpha[i]);
      tplus_scales_out.push_back(w_t_a[i]);
    }
    for (std::size_t i = 0; i < ob; ++i) {
      tplus_mp2_out.push_back(e_mp2_occ_b[i]);
      tplus_f12_out.push_back(options.enable_f12 ? e_f12_occ_b[i] : 0.0);
      tplus_triples_out.push_back(t_fwd.e_occ_beta[i]);
      tplus_scales_out.push_back(w_t_b[i]);
    }

    if (compute_forces) {
      triples_cot.emplace(oa_full, ob_full, n_ri, n_aux);
      triples_cot->bar_b_mo_corr_alpha.assign(n_aux * n_mo * n_mo, 0.0);
      triples_cot->bar_b_mo_corr_beta.assign(n_aux * n_mo * n_mo, 0.0);
      if (options.enable_f12) {
        triples_cot->bar_fit_coul_obs_alpha.assign(n_aux * n_mo * n_mo, 0.0);
        triples_cot->bar_fit_coul_obs_beta.assign(n_aux * n_mo * n_mo, 0.0);
        triples_cot->bar_raw_coul_obs_alpha.assign(n_aux * n_mo * n_mo, 0.0);
        triples_cot->bar_raw_coul_obs_beta.assign(n_aux * n_mo * n_mo, 0.0);
      }
      UccsdIntegralCotangents bg_t(g);
      UhfTriplesAdjoint t_adj;
      t_adj.bar_t1a.assign(s_t1a, 0.0);
      t_adj.bar_t1b.assign(s_t1b, 0.0);
      t_adj.bar_t2aa.assign(s_t2aa, 0.0);
      t_adj.bar_t2ab.assign(s_t2ab, 0.0);
      t_adj.bar_t2bb.assign(s_t2bb, 0.0);
      t_adj.bg = &bg_t;
      t_adj.w_occ_alpha = w_t_a;
      t_adj.w_occ_beta = w_t_b;
      (void)run_uhf_spin_blocked_triples(g, eps_oa, eps_va, eps_ob, eps_vb, t1a, t1b, t2aa, t2ab,
                                         t2bb, &t_adj, plan);
      grad_t1a_t = std::move(t_adj.bar_t1a);
      grad_t1b_t = std::move(t_adj.bar_t1b);
      grad_t2aa_t = std::move(t_adj.bar_t2aa);
      grad_t2ab_t = std::move(t_adj.bar_t2ab);
      grad_t2bb_t = std::move(t_adj.bar_t2bb);
      pullback_uccsd_integrals(g, bg_t, n_ri, *triples_cot, plan);

      // If (T+), pull back mp2_cotangent and f12_cotangent through AOT UHF MP2-F12 VJPs!
      if (tplus_res.has_value() && n_cabs > 0) {
        auto pb_tplus_same = [&](bool is_alpha, std::size_t o_full,
                                 const std::vector<std::size_t>& act_occ, std::size_t v,
                                 std::size_t occ_offset) {
          const std::size_t o = act_occ.size();
          if (o < 2 || v < 1) return;
          const auto& fock_ri = is_alpha ? state.fock_ri_alpha : state.fock_ri_beta;
          const auto& exch_ri = is_alpha ? state.exchange_ri_alpha : state.exchange_ri_beta;
          const auto& fit_occ = is_alpha ? state.fit_by_occ_alpha : state.fit_by_occ_beta;
          const auto& rc_occ =
              is_alpha ? state.raw_coulomb_by_occ_alpha : state.raw_coulomb_by_occ_beta;
          const auto& rf_occ = is_alpha ? state.raw_f12_by_occ_alpha : state.raw_f12_by_occ_beta;
          const auto& rfs_occ =
              is_alpha ? state.raw_f12_squared_by_occ_alpha : state.raw_f12_squared_by_occ_beta;
          const auto& rfg_occ = is_alpha ? state.raw_f12_over_coulomb_by_occ_alpha
                                         : state.raw_f12_over_coulomb_by_occ_beta;
          const auto& rcm_occ = is_alpha ? state.raw_double_commutator_by_occ_alpha
                                         : state.raw_double_commutator_by_occ_beta;
          std::vector<double> ss_arena(
              same_aot::mp2_f12_same_spin_vjp_arena_elements(o_full, v, n_cabs, n_aux), 0.0);
          std::vector<double> sel_i(o_full, 0.0), sel_j(o_full, 0.0);
          for (std::size_t i = 0; i < o; ++i) {
            const std::size_t ifull = act_occ[i];
            for (std::size_t j = i + 1; j < o; ++j) {
              const std::size_t jfull = act_occ[j];
              const double w_ord = 0.5 * (tplus_res->mp2_cotangent[occ_offset + i] +
                                          tplus_res->mp2_cotangent[occ_offset + j]);
              const double w_f12 = 0.5 * (tplus_res->f12_cotangent[occ_offset + i] +
                                          tplus_res->f12_cotangent[occ_offset + j]);
              std::fill(sel_i.begin(), sel_i.end(), 0.0);
              std::fill(sel_j.begin(), sel_j.end(), 0.0);
              sel_i[ifull] = 1.0;
              sel_j[jfull] = 1.0;
              same_aot::mp2_f12_same_spin_vjp_Inputs vin{};
              vin.bar_ordinary_pair_energy = &w_ord;
              vin.bar_pair_energy = &w_f12;
              vin.exchange = exch_ri.data();
              vin.fit_i = fit_occ[ifull].data();
              vin.fit_j = fit_occ[jfull].data();
              vin.fock = fock_ri.data();
              vin.metric_double_commutator = state.metric_double_commutator.data();
              vin.metric_f12 = state.metric_f12.data();
              vin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
              vin.metric_f12_squared = state.metric_f12_squared.data();
              vin.raw_coulomb_j = rc_occ[jfull].data();
              vin.raw_double_commutator_i = rcm_occ[ifull].data();
              vin.raw_double_commutator_j = rcm_occ[jfull].data();
              vin.raw_f12_i = rf_occ[ifull].data();
              vin.raw_f12_j = rf_occ[jfull].data();
              vin.raw_f12_over_coulomb_i = rfg_occ[ifull].data();
              vin.raw_f12_over_coulomb_j = rfg_occ[jfull].data();
              vin.raw_f12_squared_i = rfs_occ[ifull].data();
              vin.raw_f12_squared_j = rfs_occ[jfull].data();
              vin.select_i = sel_i.data();
              vin.select_j = sel_j.data();
              const auto vout = same_aot::run_mp2_f12_same_spin_vjp_cpu(
                  o_full, v, n_cabs, n_aux, vin, ss_arena.data(), ss_arena.size(),
                  &dispatch_uccsd_pair_gemm);
              add_vec(is_alpha ? triples_cot->bar_fock_alpha : triples_cot->bar_fock_beta,
                      vout.bar_fock);
              add_vec(is_alpha ? triples_cot->bar_exchange_alpha : triples_cot->bar_exchange_beta,
                      vout.bar_exchange);
              add_occ_slice(
                  is_alpha ? triples_cot->bar_fit_corr_alpha : triples_cot->bar_fit_corr_beta,
                  o_full, ifull, vout.bar_fit_i);
              add_occ_slice(
                  is_alpha ? triples_cot->bar_fit_corr_alpha : triples_cot->bar_fit_corr_beta,
                  o_full, jfull, vout.bar_fit_j);
              add_occ_slice(is_alpha ? triples_cot->bar_raw_coul_corr_alpha
                                     : triples_cot->bar_raw_coul_corr_beta,
                            o_full, jfull, vout.bar_raw_coulomb_j);
              add_occ_slice(
                  is_alpha ? triples_cot->bar_raw_f12_alpha : triples_cot->bar_raw_f12_beta, o_full,
                  ifull, vout.bar_raw_f12_i);
              add_occ_slice(
                  is_alpha ? triples_cot->bar_raw_f12_alpha : triples_cot->bar_raw_f12_beta, o_full,
                  jfull, vout.bar_raw_f12_j);
              add_occ_slice(
                  is_alpha ? triples_cot->bar_raw_f12_sq_alpha : triples_cot->bar_raw_f12_sq_beta,
                  o_full, ifull, vout.bar_raw_f12_squared_i);
              add_occ_slice(
                  is_alpha ? triples_cot->bar_raw_f12_sq_alpha : triples_cot->bar_raw_f12_sq_beta,
                  o_full, jfull, vout.bar_raw_f12_squared_j);
              add_occ_slice(is_alpha ? triples_cot->bar_raw_f12_over_r_alpha
                                     : triples_cot->bar_raw_f12_over_r_beta,
                            o_full, ifull, vout.bar_raw_f12_over_coulomb_i);
              add_occ_slice(is_alpha ? triples_cot->bar_raw_f12_over_r_alpha
                                     : triples_cot->bar_raw_f12_over_r_beta,
                            o_full, jfull, vout.bar_raw_f12_over_coulomb_j);
              add_occ_slice(
                  is_alpha ? triples_cot->bar_raw_comm_alpha : triples_cot->bar_raw_comm_beta,
                  o_full, ifull, vout.bar_raw_double_commutator_i);
              add_occ_slice(
                  is_alpha ? triples_cot->bar_raw_comm_alpha : triples_cot->bar_raw_comm_beta,
                  o_full, jfull, vout.bar_raw_double_commutator_j);
              add_vec(triples_cot->bar_metric_f12, vout.bar_metric_f12);
              add_vec(triples_cot->bar_metric_f12_sq, vout.bar_metric_f12_squared);
              add_vec(triples_cot->bar_metric_f12_over_r, vout.bar_metric_f12_over_coulomb);
              add_vec(triples_cot->bar_metric_comm, vout.bar_metric_double_commutator);
            }
          }
        };
        pb_tplus_same(true, oa_full, active_occ_a, va, 0);
        pb_tplus_same(false, ob_full, active_occ_b, vb, oa);
        if (oa >= 1 && ob >= 1 && va >= 1 && vb >= 1) {
          std::vector<double> opp_arena(
              opp_aot::mp2_f12_opp_spin_vjp_arena_elements(oa_full, ob_full, n_mo, n_ri, n_aux),
              0.0);
          std::vector<double> sel_i(n_ri, 0.0), sel_j(n_ri, 0.0);
          for (std::size_t i = 0; i < oa; ++i) {
            const std::size_t ifull = active_occ_a[i];
            for (std::size_t j = 0; j < ob; ++j) {
              const std::size_t jfull = active_occ_b[j];
              const double w_ord =
                  0.5 * (tplus_res->mp2_cotangent[i] + tplus_res->mp2_cotangent[oa + j]);
              const double w_f12 =
                  0.5 * (tplus_res->f12_cotangent[i] + tplus_res->f12_cotangent[oa + j]);
              std::fill(sel_i.begin(), sel_i.end(), 0.0);
              std::fill(sel_j.begin(), sel_j.end(), 0.0);
              sel_i[ifull] = 1.0;
              sel_j[jfull] = 1.0;
              opp_aot::mp2_f12_opp_spin_vjp_Inputs vin{};
              vin.bar_ordinary_pair_energy = &w_ord;
              vin.bar_pair_energy = &w_f12;
              vin.cross_overlap = state.cross_overlap_ri.data();
              vin.exchange_alpha = state.exchange_ri_alpha.data();
              vin.exchange_beta = state.exchange_ri_beta.data();
              vin.fit_i_alpha = state.fit_by_occ_alpha[ifull].data();
              vin.fit_j_beta = state.fit_by_occ_beta[jfull].data();
              vin.fock_alpha = state.fock_ri_alpha.data();
              vin.fock_beta = state.fock_ri_beta.data();
              vin.metric_double_commutator = state.metric_double_commutator.data();
              vin.metric_geminal = state.metric_f12.data();
              vin.metric_geminal_coulomb = state.metric_f12_over_coulomb.data();
              vin.metric_squared_geminal = state.metric_f12_squared.data();
              vin.raw_coulomb_j_beta = state.raw_coulomb_by_occ_beta[jfull].data();
              vin.raw_double_commutator_i_alpha =
                  state.raw_double_commutator_by_occ_alpha[ifull].data();
              vin.raw_double_commutator_j_beta =
                  state.raw_double_commutator_by_occ_beta[jfull].data();
              vin.raw_geminal_coulomb_i_alpha =
                  state.raw_f12_over_coulomb_by_occ_alpha[ifull].data();
              vin.raw_geminal_coulomb_j_beta = state.raw_f12_over_coulomb_by_occ_beta[jfull].data();
              vin.raw_geminal_i_alpha = state.raw_f12_by_occ_alpha[ifull].data();
              vin.raw_geminal_j_beta = state.raw_f12_by_occ_beta[jfull].data();
              vin.raw_squared_geminal_i_alpha = state.raw_f12_squared_by_occ_alpha[ifull].data();
              vin.raw_squared_geminal_j_beta = state.raw_f12_squared_by_occ_beta[jfull].data();
              vin.select_i = sel_i.data();
              vin.select_j = sel_j.data();
              const auto vout = opp_aot::run_mp2_f12_opp_spin_vjp_cpu(
                  oa_full, ob_full, n_mo, n_ri, n_aux, vin, opp_arena.data(), opp_arena.size(),
                  &dispatch_uccsd_pair_gemm);
              add_vec(triples_cot->bar_cross_overlap, vout.bar_cross_overlap);
              add_vec(triples_cot->bar_fock_alpha, vout.bar_fock_alpha);
              add_vec(triples_cot->bar_fock_beta, vout.bar_fock_beta);
              add_vec(triples_cot->bar_exchange_alpha, vout.bar_exchange_alpha);
              add_vec(triples_cot->bar_exchange_beta, vout.bar_exchange_beta);
              add_occ_slice(triples_cot->bar_fit_corr_alpha, oa_full, ifull, vout.bar_fit_i_alpha);
              add_occ_slice(triples_cot->bar_fit_corr_beta, ob_full, jfull, vout.bar_fit_j_beta);
              add_occ_slice(triples_cot->bar_raw_coul_corr_beta, ob_full, jfull,
                            vout.bar_raw_coulomb_j_beta);
              add_occ_slice(triples_cot->bar_raw_f12_alpha, oa_full, ifull,
                            vout.bar_raw_geminal_i_alpha);
              add_occ_slice(triples_cot->bar_raw_f12_beta, ob_full, jfull,
                            vout.bar_raw_geminal_j_beta);
              add_occ_slice(triples_cot->bar_raw_f12_sq_alpha, oa_full, ifull,
                            vout.bar_raw_squared_geminal_i_alpha);
              add_occ_slice(triples_cot->bar_raw_f12_sq_beta, ob_full, jfull,
                            vout.bar_raw_squared_geminal_j_beta);
              add_occ_slice(triples_cot->bar_raw_f12_over_r_alpha, oa_full, ifull,
                            vout.bar_raw_geminal_coulomb_i_alpha);
              add_occ_slice(triples_cot->bar_raw_f12_over_r_beta, ob_full, jfull,
                            vout.bar_raw_geminal_coulomb_j_beta);
              add_occ_slice(triples_cot->bar_raw_comm_alpha, oa_full, ifull,
                            vout.bar_raw_double_commutator_i_alpha);
              add_occ_slice(triples_cot->bar_raw_comm_beta, ob_full, jfull,
                            vout.bar_raw_double_commutator_j_beta);
              add_vec(triples_cot->bar_metric_f12, vout.bar_metric_geminal);
              add_vec(triples_cot->bar_metric_f12_sq, vout.bar_metric_squared_geminal);
              add_vec(triples_cot->bar_metric_f12_over_r, vout.bar_metric_geminal_coulomb);
              add_vec(triples_cot->bar_metric_comm, vout.bar_metric_double_commutator);
            }
          }
        }
      }
    }
  }

  // 9. Amplitude diagnostics & 16-slot triples telemetry buffer.
  double t1_diag = 0.0, d1_diag = 0.0, max_t1 = 0.0, max_t2 = 0.0;
  compute_uhf_amplitude_diagnostics(oa, ob, va, vb, t1a, t1b, t2aa, t2ab, t2bb, plan, t1_diag,
                                    d1_diag, max_t1, max_t2);
  telemetry[10] = (compute_forces && options.triples_model != F12TriplesModel::None) ? 1.0 : 0.0;
  telemetry[11] = 1.0;  // UHF spin-blocked path
  telemetry[12] = t1_diag;
  telemetry[13] = d1_diag;
  telemetry[14] = max_t1;
  telemetry[15] = max_t2;

  MolecularDfCcsdF12Result res;
  res.is_unrestricted = true;
  res.hf_energy = state.hf_energy;
  res.cabs_singles_energy = options.enable_f12 ? e_cabs_total : 0.0;
  res.mp2_ordinary_energy = mp2_ord_energy;
  res.mp2_f12_correction_energy = options.enable_f12 ? mp2_f12_energy : 0.0;
  res.ccsd_conventional_corr_energy = e_cc_conv;
  res.ccsd_f12b_corr_energy = e_cc_f12b;
  res.delta_ccsd_f12b_energy = e_cc_f12b - e_mp2_ref;
  res.conventional_triples_energy = e_t_conv;
  res.triples_energy = e_triples;
  res.tplus_mp2_occ = std::move(tplus_mp2_out);
  res.tplus_f12_occ = std::move(tplus_f12_out);
  res.tplus_triples_occ = std::move(tplus_triples_out);
  res.tplus_scale_factors = std::move(tplus_scales_out);
  res.total_energy =
      res.hf_energy + res.cabs_singles_energy + res.ccsd_f12b_corr_energy + res.triples_energy;
  res.n_occ = oa_full;
  res.n_vir = va;
  res.n_occ_alpha = oa_full;
  res.n_occ_beta = ob_full;
  res.n_vir_alpha = va;
  res.n_vir_beta = vb;
  res.n_frozen_core = n_frz;
  res.n_frozen_core_alpha = n_frz;
  res.n_frozen_core_beta = n_frz_b;
  res.n_cabs = n_cabs;
  res.n_aux = n_aux;
  res.n_obs_ao = state.n_obs_ao;
  res.ccsd_iterations = iters_done;
  res.final_residual_norm = final_res_norm;
  res.t1_diagnostic = t1_diag;
  res.d1_diagnostic = d1_diag;
  res.max_abs_t1 = max_t1;
  res.max_abs_t2 = max_t2;
  res.triples_telemetry = telemetry;
  res.mo_coefficients_obs = state.mo_coefficients_obs_alpha;
  res.mo_coefficients_obs_beta = state.mo_coefficients_obs_beta;
  res.obs_overlap = state.obs_overlap;
  res.homo_energy = state.homo_energy;
  res.lumo_energy = state.lumo_energy;
  res.s_squared = state.s_squared;
  res.spin_contamination = state.spin_contamination;
  res.stability_restarts = state.stability_restarts;
  res.internal_stability = state.internal_stability;
  res.frozen_occupied_indices = occ_space_a.frozen_indices;
  res.frozen_occupied_indices_beta = occ_space_b.frozen_indices;

  // 10. Analytic nuclear forces via antisymmetric-packed UHF Lambda-GMRES + AOT pullbacks + UHF
  // CPHF.
  if (compute_forces) {
    // Pack only independent antisymmetric coordinates for t2aa (i<j, a<b) and t2bb (i<j, a<b)
    // so the Lambda Jacobian is strictly nonsingular even on small/empty spin blocks!
    const std::size_t np_oa = oa >= 2 ? (oa * (oa - 1) / 2) : 0;
    const std::size_t np_va = va >= 2 ? (va * (va - 1) / 2) : 0;
    const std::size_t np_ob = ob >= 2 ? (ob * (ob - 1) / 2) : 0;
    const std::size_t np_vb = vb >= 2 ? (vb * (vb - 1) / 2) : 0;
    const std::size_t p_aa = np_oa * np_va;
    const std::size_t p_bb = np_ob * np_vb;
    const std::size_t pack_dim = s_t1a + s_t1b + p_aa + s_t2ab + p_bb;

    auto unpack_lambda = [&](std::span<const double> x, std::vector<double>& l1a,
                             std::vector<double>& l1b, std::vector<double>& l2aa,
                             std::vector<double>& l2ab, std::vector<double>& l2bb) {
      l1a.assign(x.begin(), x.begin() + static_cast<std::ptrdiff_t>(s_t1a));
      std::size_t off = s_t1a;
      l1b.assign(x.begin() + static_cast<std::ptrdiff_t>(off),
                 x.begin() + static_cast<std::ptrdiff_t>(off + s_t1b));
      off += s_t1b;
      l2aa.assign(s_t2aa, 0.0);
      std::size_t k = 0;
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = i + 1; j < oa; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = a + 1; b < va; ++b) {
              const double v = 0.25 * x[off + k++];
              l2aa[((i * oa + j) * va + a) * va + b] = v;
              l2aa[((j * oa + i) * va + a) * va + b] = -v;
              l2aa[((i * oa + j) * va + b) * va + a] = -v;
              l2aa[((j * oa + i) * va + b) * va + a] = v;
            }
      off += p_aa;
      l2ab.assign(x.begin() + static_cast<std::ptrdiff_t>(off),
                  x.begin() + static_cast<std::ptrdiff_t>(off + s_t2ab));
      off += s_t2ab;
      l2bb.assign(s_t2bb, 0.0);
      k = 0;
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = i + 1; j < ob; ++j)
          for (std::size_t a = 0; a < vb; ++a)
            for (std::size_t b = a + 1; b < vb; ++b) {
              const double v = 0.25 * x[off + k++];
              l2bb[((i * ob + j) * vb + a) * vb + b] = v;
              l2bb[((j * ob + i) * vb + a) * vb + b] = -v;
              l2bb[((i * ob + j) * vb + b) * vb + a] = -v;
              l2bb[((j * ob + i) * vb + b) * vb + a] = v;
            }
    };
    auto pack_grad = [&](const std::vector<double>& g1a, const std::vector<double>& g1b,
                         const std::vector<double>& g2aa, const std::vector<double>& g2ab,
                         const std::vector<double>& g2bb, std::span<double> out_v,
                         double scale = 1.0) {
      std::size_t off = 0;
      for (std::size_t k = 0; k < s_t1a; ++k) out_v[off + k] = scale * g1a[k];
      off += s_t1a;
      for (std::size_t k = 0; k < s_t1b; ++k) out_v[off + k] = scale * g1b[k];
      off += s_t1b;
      std::size_t idx = 0;
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = i + 1; j < oa; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = a + 1; b < va; ++b) {
              out_v[off + idx++] =
                  scale *
                  (g2aa[((i * oa + j) * va + a) * va + b] - g2aa[((j * oa + i) * va + a) * va + b] -
                   g2aa[((i * oa + j) * va + b) * va + a] + g2aa[((j * oa + i) * va + b) * va + a]);
            }
      off += p_aa;
      for (std::size_t k = 0; k < s_t2ab; ++k) out_v[off + k] = scale * g2ab[k];
      off += s_t2ab;
      idx = 0;
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = i + 1; j < ob; ++j)
          for (std::size_t a = 0; a < vb; ++a)
            for (std::size_t b = a + 1; b < vb; ++b) {
              out_v[off + idx++] =
                  scale *
                  (g2bb[((i * ob + j) * vb + a) * vb + b] - g2bb[((j * ob + i) * vb + a) * vb + b] -
                   g2bb[((i * ob + j) * vb + b) * vb + a] + g2bb[((j * ob + i) * vb + b) * vb + a]);
            }
    };

    std::vector<double> diag_precond(pack_dim, 0.0);
    {
      std::size_t off = 0;
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t a = 0; a < va; ++a)
          diag_precond[off++] = std::max(std::abs(eps_va[a] - eps_oa[i]), 1.0e-2);
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t a = 0; a < vb; ++a)
          diag_precond[off++] = std::max(std::abs(eps_vb[a] - eps_ob[i]), 1.0e-2);
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = i + 1; j < oa; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = a + 1; b < va; ++b)
              diag_precond[off++] =
                  std::max(std::abs(eps_va[a] + eps_va[b] - eps_oa[i] - eps_oa[j]), 1.0e-2);
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b)
              diag_precond[off++] =
                  std::max(std::abs(eps_va[a] + eps_vb[b] - eps_oa[i] - eps_ob[j]), 1.0e-2);
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = i + 1; j < ob; ++j)
          for (std::size_t a = 0; a < vb; ++a)
            for (std::size_t b = a + 1; b < vb; ++b)
              diag_precond[off++] =
                  std::max(std::abs(eps_vb[a] + eps_vb[b] - eps_ob[i] - eps_ob[j]), 1.0e-2);
    }

    const response::LinearResponseProblem lambda_problem(
        pack_dim, [&](std::span<const double> x, std::span<double> y) {
          std::vector<double> l1a, l1b, l2aa, l2ab, l2bb;
          unpack_lambda(x, l1a, l1b, l2aa, l2ab, l2bb);
          std::vector<double> bt1a, bt1b, bt2aa, bt2ab, bt2bb;
          uccsd_residual_vjp(g, final_inter, t1a, t1b, t2aa, t2ab, t2bb, l1a, l1b, l2aa, l2ab, l2bb,
                             aux_tile, bt1a, bt1b, bt2aa, bt2ab, bt2bb, nullptr, total_work);
          if (options.enable_f12) {
            // Exact t1-transpose contribution from F12b doubles residuals (#3588 Part 1.1b).
            for (std::size_t i = 0; i < oa; ++i)
              for (std::size_t j = 0; j < oa; ++j)
                for (std::size_t a = 0; a < va; ++a)
                  for (std::size_t b = 0; b < va; ++b) {
                    const double lv = l2aa[((i * oa + j) * va + a) * va + b];
                    if (lv == 0.0) continue;
                    for (std::size_t k = 0; k < oa; ++k) {
                      bt1a[k * va + b] -= lv * v_vo_aa[((i * oa + j) * va + a) * oa + k];
                      bt1a[k * va + a] += lv * v_vo_aa[((i * oa + j) * va + b) * oa + k];
                    }
                  }
            for (std::size_t i = 0; i < ob; ++i)
              for (std::size_t j = 0; j < ob; ++j)
                for (std::size_t a = 0; a < vb; ++a)
                  for (std::size_t b = 0; b < vb; ++b) {
                    const double lv = l2bb[((i * ob + j) * vb + a) * vb + b];
                    if (lv == 0.0) continue;
                    for (std::size_t k = 0; k < ob; ++k) {
                      bt1b[k * vb + b] -= lv * v_vo_bb[((i * ob + j) * vb + a) * ob + k];
                      bt1b[k * vb + a] += lv * v_vo_bb[((i * ob + j) * vb + b) * ob + k];
                    }
                  }
            for (std::size_t i = 0; i < oa; ++i)
              for (std::size_t j = 0; j < ob; ++j)
                for (std::size_t a = 0; a < va; ++a)
                  for (std::size_t b = 0; b < vb; ++b) {
                    const double lv = l2ab[((i * ob + j) * va + a) * vb + b];
                    if (lv == 0.0) continue;
                    for (std::size_t k = 0; k < ob; ++k) {
                      bt1b[k * vb + b] -= lv * v_vo_ab[((i * ob + j) * va + a) * ob + k];
                    }
                    for (std::size_t k = 0; k < oa; ++k) {
                      bt1a[k * va + a] -= lv * v_ov_ab[((i * ob + j) * oa + k) * vb + b];
                    }
                  }
          }
          pack_grad(bt1a, bt1b, bt2aa, bt2ab, bt2bb, y, 1.0);
        });
    response::GmresOptions gmres_opts{};
    gmres_opts.relative_tolerance = 1.0e-12;
    gmres_opts.absolute_tolerance = 1.0e-14;
    gmres_opts.restart = std::min<std::size_t>(std::max<std::size_t>(pack_dim, 1), 64);
    gmres_opts.max_iterations = std::max<std::size_t>(256, 4 * pack_dim);
    const auto lambda_plan = response::prepare_response(lambda_problem, gmres_opts);

    // Helper: pull back bar_c_aa, bar_c_bb, bar_c_ab into RI cotangents.
    auto pullback_c_uhf = [&](const std::vector<double>& bc_aa, const std::vector<double>& bc_bb,
                              const std::vector<double>& bc_ab, MolecularF12UhfRiCotangents& cot) {
      if (!options.enable_f12 || n_cabs == 0) return;
      auto pb_ss = [&](bool is_alpha, std::size_t o_full, const std::vector<std::size_t>& act_occ,
                       std::size_t v, const std::vector<double>& bc_ss) {
        const std::size_t o = act_occ.size();
        const auto& fock_ri = is_alpha ? state.fock_ri_alpha : state.fock_ri_beta;
        const auto& fit_occ = is_alpha ? state.fit_by_occ_alpha : state.fit_by_occ_beta;
        const auto& raw_f12 = is_alpha ? state.raw_f12_by_occ_alpha : state.raw_f12_by_occ_beta;
        auto& bf_ri = is_alpha ? cot.bar_fock_alpha : cot.bar_fock_beta;
        auto& bfit = is_alpha ? cot.bar_fit_corr_alpha : cot.bar_fit_corr_beta;
        auto& braw = is_alpha ? cot.bar_raw_f12_alpha : cot.bar_raw_f12_beta;
        std::vector<double> f_vc(v * n_cabs, 0.0), bar_f_vc(v * n_cabs, 0.0);
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t x = 0; x < n_cabs; ++x)
            f_vc[a * n_cabs + x] = fock_ri[(o_full + a) * n_ri + (n_mo + x)];
        for (std::size_t i = 0; i < o; ++i) {
          const std::size_t ifull = act_occ[i];
          for (std::size_t j = i + 1; j < o; ++j) {
            const std::size_t jfull = act_occ[j];
            std::vector<double> bar_c_dir(v * v, 0.0);
            for (std::size_t a = 0; a < v; ++a)
              for (std::size_t b = 0; b < v; ++b) {
                const double sab =
                    bc_ss[((i * o + j) * v + a) * v + b] - bc_ss[((j * o + i) * v + a) * v + b];
                const double sba =
                    bc_ss[((i * o + j) * v + b) * v + a] - bc_ss[((j * o + i) * v + b) * v + a];
                bar_c_dir[a * v + b] = 0.25 * (sab - sba);
              }
            const auto g_vc = build_robust_df_pair_matrix_uhf(
                n_aux, n_ri, v, o_full, n_cabs, n_mo, fit_occ[ifull], fit_occ[jfull],
                raw_f12[ifull], raw_f12[jfull], state.metric_f12, plan);
            const auto g_cv = build_robust_df_pair_matrix_uhf(
                n_aux, n_ri, n_cabs, n_mo, v, o_full, fit_occ[ifull], fit_occ[jfull],
                raw_f12[ifull], raw_f12[jfull], state.metric_f12, plan);
            std::vector<double> bg_vc(v * n_cabs, 0.0), bg_cv(n_cabs * v, 0.0);
            tensor::cpu_gemm('N', 'N', v, n_cabs, v, bar_c_dir.data(), f_vc.data(), bg_vc.data(),
                             1.0, 0.0, plan);
            tensor::cpu_gemm('T', 'N', v, n_cabs, v, bar_c_dir.data(), g_vc.data(), bar_f_vc.data(),
                             1.0, 1.0, plan);
            tensor::cpu_gemm('N', 'T', v, n_cabs, v, bar_c_dir.data(), g_cv.data(), bar_f_vc.data(),
                             1.0, 1.0, plan);
            tensor::cpu_gemm('T', 'N', n_cabs, v, v, f_vc.data(), bar_c_dir.data(), bg_cv.data(),
                             1.0, 0.0, plan);
            pullback_robust_df_pair_matrix_uhf(n_aux, o_full, o_full, n_ri, ifull, jfull, v, o_full,
                                               n_cabs, n_mo, bg_vc, fit_occ[ifull], fit_occ[jfull],
                                               raw_f12[ifull], raw_f12[jfull], state.metric_f12,
                                               bfit, bfit, braw, braw, cot.bar_metric_f12, plan);
            pullback_robust_df_pair_matrix_uhf(
                n_aux, o_full, o_full, n_ri, ifull, jfull, n_cabs, n_mo, v, o_full, bg_cv,
                fit_occ[ifull], fit_occ[jfull], raw_f12[ifull], raw_f12[jfull], state.metric_f12,
                bfit, bfit, braw, braw, cot.bar_metric_f12, plan);
          }
        }
        for (std::size_t a = 0; a < v; ++a)
          for (std::size_t x = 0; x < n_cabs; ++x)
            bf_ri[(o_full + a) * n_ri + (n_mo + x)] += bar_f_vc[a * n_cabs + x];
      };
      pb_ss(true, oa_full, active_occ_a, va, bc_aa);
      pb_ss(false, ob_full, active_occ_b, vb, bc_bb);

      // Opposite-spin C_ab pullback through dress_opp_spin_ri!
      std::vector<double> fa_vc(va * n_cabs, 0.0), fb_vc(vb * n_cabs, 0.0);
      std::vector<double> bar_fa_vc(va * n_cabs, 0.0), bar_fb_vc(vb * n_cabs, 0.0);
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t x = 0; x < n_cabs; ++x)
          fa_vc[a * n_cabs + x] = state.fock_ri_alpha[(oa_full + a) * n_ri + (n_mo + x)];
      for (std::size_t b = 0; b < vb; ++b)
        for (std::size_t x = 0; x < n_cabs; ++x)
          fb_vc[b * n_cabs + x] = state.fock_ri_beta[(ob_full + b) * n_ri + (n_mo + x)];
      for (std::size_t i = 0; i < oa; ++i) {
        const std::size_t ifull = active_occ_a[i];
        for (std::size_t j = 0; j < ob; ++j) {
          const std::size_t jfull = active_occ_b[j];
          const double* bc_pair = bc_ab.data() + (i * ob + j) * va * vb;
          const auto f_raw_ri = build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_ri, 0, n_ri, 0, state.fit_by_occ_alpha[ifull],
              state.fit_by_occ_beta[jfull], state.raw_f12_by_occ_alpha[ifull],
              state.raw_f12_by_occ_beta[jfull], state.metric_f12, plan);
          const auto f_dr = dress_opp_spin_ri(n_ri, f_raw_ri, state.cross_overlap_ri, plan);
          std::vector<double> f_vc(va * n_cabs, 0.0), f_cv(n_cabs * vb, 0.0);
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t x = 0; x < n_cabs; ++x)
              f_vc[a * n_cabs + x] = f_dr[(oa_full + a) * n_ri + (n_mo + x)];
          for (std::size_t x = 0; x < n_cabs; ++x)
            for (std::size_t b = 0; b < vb; ++b)
              f_cv[x * vb + b] = f_dr[(n_mo + x) * n_ri + (ob_full + b)];
          std::vector<double> bf_vc(va * n_cabs, 0.0), bf_cv(n_cabs * vb, 0.0);
          // c_pair = f_vc * fb_vc^T + fa_vc * f_cv
          tensor::cpu_gemm('N', 'N', va, n_cabs, vb, bc_pair, fb_vc.data(), bf_vc.data(), 1.0, 0.0,
                           plan);
          tensor::cpu_gemm('T', 'N', vb, n_cabs, va, bc_pair, f_vc.data(), bar_fb_vc.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('N', 'T', va, n_cabs, vb, bc_pair, f_cv.data(), bar_fa_vc.data(), 1.0,
                           1.0, plan);
          tensor::cpu_gemm('T', 'N', n_cabs, vb, va, fa_vc.data(), bc_pair, bf_cv.data(), 1.0, 0.0,
                           plan);
          std::vector<double> bar_f_dr(n_ri * n_ri, 0.0);
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t x = 0; x < n_cabs; ++x)
              bar_f_dr[(oa_full + a) * n_ri + (n_mo + x)] += bf_vc[a * n_cabs + x];
          for (std::size_t x = 0; x < n_cabs; ++x)
            for (std::size_t b = 0; b < vb; ++b)
              bar_f_dr[(n_mo + x) * n_ri + (ob_full + b)] += bf_cv[x * vb + b];
          const auto bar_f_raw = pullback_dress_opp_spin_ri(
              n_ri, bar_f_dr, f_raw_ri, state.cross_overlap_ri, cot.bar_cross_overlap, plan);
          pullback_robust_df_pair_matrix_uhf(
              n_aux, oa_full, ob_full, n_ri, ifull, jfull, n_ri, 0, n_ri, 0, bar_f_raw,
              state.fit_by_occ_alpha[ifull], state.fit_by_occ_beta[jfull],
              state.raw_f12_by_occ_alpha[ifull], state.raw_f12_by_occ_beta[jfull], state.metric_f12,
              cot.bar_fit_corr_alpha, cot.bar_fit_corr_beta, cot.bar_raw_f12_alpha,
              cot.bar_raw_f12_beta, cot.bar_metric_f12, plan);
        }
      }
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t x = 0; x < n_cabs; ++x)
          cot.bar_fock_alpha[(oa_full + a) * n_ri + (n_mo + x)] += bar_fa_vc[a * n_cabs + x];
      for (std::size_t b = 0; b < vb; ++b)
        for (std::size_t x = 0; x < n_cabs; ++x)
          cot.bar_fock_beta[(ob_full + b) * n_ri + (n_mo + x)] += bar_fb_vc[b * n_cabs + x];
    };

    // Helper: pull back bar_v_{aa,bb,ab} and bar_v_vo_{aa,bb,ab}, bar_v_ov_ab via AOT
    // cc_f12_v_tile_vjp (ZERO O(V^4)!).
    auto pullback_v_uhf = [&](const std::vector<double>& bv_aa, const std::vector<double>& bv_bb,
                              const std::vector<double>& bv_ab, const std::vector<double>& bv_vo_aa,
                              const std::vector<double>& bv_vo_bb,
                              const std::vector<double>& bv_vo_ab,
                              const std::vector<double>& bv_ov_ab,
                              MolecularF12UhfRiCotangents& cot) {
      if (!options.enable_f12) return;
      auto pb_v_tile = [&](const std::vector<std::size_t>& left_idx,
                           const std::vector<std::size_t>& right_idx,
                           const std::vector<double>& gem_obs, const std::vector<double>& fit_l_obs,
                           const std::vector<double>& raw_r_obs,
                           const std::vector<double>& bar_v_block, std::vector<double>& bar_gem_obs,
                           std::vector<double>& bar_fg_block, std::vector<double>& bar_fit_l,
                           std::vector<double>& bar_raw_r) {
        const std::size_t nl = left_idx.size();
        const std::size_t nr = right_idx.size();
        bar_fg_block.assign(nl * nr, 0.0);
        for (std::size_t a0 = 0; a0 < nl; a0 += tile_v) {
          const std::size_t left = std::min(tile_v, nl - a0);
          std::vector<double> fit_left(n_aux * left * n_mo, 0.0);
          for (std::size_t p = 0; p < n_aux; ++p)
            for (std::size_t al = 0; al < left; ++al)
              std::copy_n(fit_l_obs.data() + (p * n_mo + left_idx[a0 + al]) * n_mo, n_mo,
                          fit_left.data() + (p * left + al) * n_mo);
          for (std::size_t b0 = 0; b0 < nr; b0 += tile_v) {
            const std::size_t right = std::min(tile_v, nr - b0);
            std::vector<double> raw_right(n_aux * right * n_mo, 0.0);
            for (std::size_t p = 0; p < n_aux; ++p)
              for (std::size_t bl = 0; bl < right; ++bl)
                std::copy_n(raw_r_obs.data() + (p * n_mo + right_idx[b0 + bl]) * n_mo, n_mo,
                            raw_right.data() + (p * right + bl) * n_mo);
            std::vector<double> bar_vt(left * right, 0.0);
            for (std::size_t al = 0; al < left; ++al)
              for (std::size_t bl = 0; bl < right; ++bl)
                bar_vt[al * right + bl] = bar_v_block[(a0 + al) * nr + (b0 + bl)];
            vtile_aot::cc_f12_v_tile_vjp_Inputs vin{};
            vin.bar_v = bar_vt.data();
            vin.fit_left = fit_left.data();
            vin.geminal_obs = gem_obs.data();
            vin.raw_coulomb_right = raw_right.data();
            const auto vout = vtile_aot::run_cc_f12_v_tile_vjp_cpu(
                n_mo, n_aux, left, right, vin, vtile_arena.data(), vtile_arena.size(),
                &dispatch_uccsd_gemm);
            total_work += vtile_aot::cc_f12_v_tile_vjp_contraction_work(n_mo, n_aux, left, right);
            for (std::size_t p = 0; p < n_aux; ++p) {
              for (std::size_t al = 0; al < left; ++al) {
                double* dst = bar_fit_l.data() + (p * n_mo + left_idx[a0 + al]) * n_mo;
                const double* src = vout.bar_fit_left + (p * left + al) * n_mo;
                for (std::size_t q = 0; q < n_mo; ++q) dst[q] += src[q];
              }
              for (std::size_t bl = 0; bl < right; ++bl) {
                double* dst = bar_raw_r.data() + (p * n_mo + right_idx[b0 + bl]) * n_mo;
                const double* src = vout.bar_raw_coulomb_right + (p * right + bl) * n_mo;
                for (std::size_t q = 0; q < n_mo; ++q) dst[q] += src[q];
              }
            }
            for (std::size_t k = 0; k < n_mo * n_mo; ++k) bar_gem_obs[k] += vout.bar_geminal_obs[k];
            for (std::size_t al = 0; al < left; ++al)
              for (std::size_t bl = 0; bl < right; ++bl)
                bar_fg_block[(a0 + al) * nr + (b0 + bl)] +=
                    vout.bar_geminal_coulomb[al * right + bl];
          }
        }
      };

      auto pb_v_ss = [&](bool is_alpha, std::size_t o_full, const std::vector<std::size_t>& act_occ,
                         const std::vector<std::size_t>& vir_idx, std::size_t v,
                         const std::vector<double>& bv_ss, const std::vector<double>& bv_vo_ss) {
        const std::size_t o = act_occ.size();
        const auto& fit_occ = is_alpha ? state.fit_by_occ_alpha : state.fit_by_occ_beta;
        const auto& raw_f12 = is_alpha ? state.raw_f12_by_occ_alpha : state.raw_f12_by_occ_beta;
        const auto& raw_fg = is_alpha ? state.raw_f12_over_coulomb_by_occ_alpha
                                      : state.raw_f12_over_coulomb_by_occ_beta;
        const auto& fit_obs = is_alpha ? fit_obs_a : fit_obs_b;
        const auto& raw_obs = is_alpha ? raw_obs_a : raw_obs_b;
        auto& bfit_obs = is_alpha ? cot.bar_fit_coul_obs_alpha : cot.bar_fit_coul_obs_beta;
        auto& braw_obs = is_alpha ? cot.bar_raw_coul_obs_alpha : cot.bar_raw_coul_obs_beta;
        auto& bfit = is_alpha ? cot.bar_fit_corr_alpha : cot.bar_fit_corr_beta;
        auto& bf12 = is_alpha ? cot.bar_raw_f12_alpha : cot.bar_raw_f12_beta;
        auto& bfg = is_alpha ? cot.bar_raw_f12_over_r_alpha : cot.bar_raw_f12_over_r_beta;
        for (std::size_t i = 0; i < o; ++i) {
          const std::size_t ifull = act_occ[i];
          for (std::size_t j = i + 1; j < o; ++j) {
            const std::size_t jfull = act_occ[j];
            const auto g_obs_raw = build_robust_df_pair_matrix_uhf(
                n_aux, n_ri, n_mo, 0, n_mo, 0, fit_occ[ifull], fit_occ[jfull], raw_f12[ifull],
                raw_f12[jfull], state.metric_f12, plan);
            std::vector<double> g_obs_as(n_mo * n_mo, 0.0);
            for (std::size_t p = 0; p < n_mo; ++p)
              for (std::size_t q = 0; q < n_mo; ++q)
                g_obs_as[p * n_mo + q] = 0.25 * (g_obs_raw[p * n_mo + q] - g_obs_raw[q * n_mo + p]);
            std::vector<double> bv_pair(v * v, 0.0);
            for (std::size_t a = 0; a < v; ++a)
              for (std::size_t b = 0; b < v; ++b)
                bv_pair[a * v + b] =
                    bv_ss[((i * o + j) * v + a) * v + b] - bv_ss[((j * o + i) * v + a) * v + b];
            std::vector<double> bv_vo_pair(v * o, 0.0);
            for (std::size_t a = 0; a < v; ++a)
              for (std::size_t k = 0; k < o; ++k)
                bv_vo_pair[a * o + k] = bv_vo_ss[((i * o + j) * v + a) * o + k] -
                                        bv_vo_ss[((j * o + i) * v + a) * o + k];

            std::vector<double> bar_g_as(n_mo * n_mo, 0.0);
            std::vector<double> bar_fg_vv_as, bar_fg_vo_as;
            pb_v_tile(vir_idx, vir_idx, g_obs_as, fit_obs, raw_obs, bv_pair, bar_g_as, bar_fg_vv_as,
                      bfit_obs, braw_obs);
            pb_v_tile(vir_idx, act_occ, g_obs_as, fit_obs, raw_obs, bv_vo_pair, bar_g_as,
                      bar_fg_vo_as, bfit_obs, braw_obs);
            std::vector<double> bar_g_raw(n_mo * n_mo, 0.0);
            for (std::size_t p = 0; p < n_mo; ++p)
              for (std::size_t q = 0; q < n_mo; ++q)
                bar_g_raw[p * n_mo + q] = 0.25 * (bar_g_as[p * n_mo + q] - bar_g_as[q * n_mo + p]);
            std::vector<double> bar_fg_raw(n_mo * n_mo, 0.0);
            for (std::size_t a = 0; a < v; ++a)
              for (std::size_t b = 0; b < v; ++b) {
                const double val = 0.25 * bar_fg_vv_as[a * v + b];
                bar_fg_raw[(o_full + a) * n_mo + (o_full + b)] += val;
                bar_fg_raw[(o_full + b) * n_mo + (o_full + a)] -= val;
              }
            for (std::size_t a = 0; a < v; ++a)
              for (std::size_t k = 0; k < o; ++k) {
                const double val = 0.25 * bar_fg_vo_as[a * o + k];
                bar_fg_raw[(o_full + a) * n_mo + act_occ[k]] += val;
                bar_fg_raw[act_occ[k] * n_mo + (o_full + a)] -= val;
              }
            pullback_robust_df_pair_matrix_uhf(n_aux, o_full, o_full, n_ri, ifull, jfull, n_mo, 0,
                                               n_mo, 0, bar_g_raw, fit_occ[ifull], fit_occ[jfull],
                                               raw_f12[ifull], raw_f12[jfull], state.metric_f12,
                                               bfit, bfit, bf12, bf12, cot.bar_metric_f12, plan);
            pullback_robust_df_pair_matrix_uhf(n_aux, o_full, o_full, n_ri, ifull, jfull, n_mo, 0,
                                               n_mo, 0, bar_fg_raw, fit_occ[ifull], fit_occ[jfull],
                                               raw_fg[ifull], raw_fg[jfull],
                                               state.metric_f12_over_coulomb, bfit, bfit, bfg, bfg,
                                               cot.bar_metric_f12_over_r, plan);
          }
        }
      };
      pb_v_ss(true, oa_full, active_occ_a, vir_a_full, va, bv_aa, bv_vo_aa);
      pb_v_ss(false, ob_full, active_occ_b, vir_b_full, vb, bv_bb, bv_vo_bb);

      // Opposite-spin V_ab, V_vo_ab, V_ov_ab pullback through dress_opp_spin_ri!
      for (std::size_t i = 0; i < oa; ++i) {
        const std::size_t ifull = active_occ_a[i];
        for (std::size_t j = 0; j < ob; ++j) {
          const std::size_t jfull = active_occ_b[j];
          const auto f_raw_ri = build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_ri, 0, n_ri, 0, state.fit_by_occ_alpha[ifull],
              state.fit_by_occ_beta[jfull], state.raw_f12_by_occ_alpha[ifull],
              state.raw_f12_by_occ_beta[jfull], state.metric_f12, plan);
          const auto f_dr = dress_opp_spin_ri(n_ri, f_raw_ri, state.cross_overlap_ri, plan);
          const auto fg_raw_ri = build_robust_df_pair_matrix_uhf(
              n_aux, n_ri, n_ri, 0, n_ri, 0, state.fit_by_occ_alpha[ifull],
              state.fit_by_occ_beta[jfull], state.raw_f12_over_coulomb_by_occ_alpha[ifull],
              state.raw_f12_over_coulomb_by_occ_beta[jfull], state.metric_f12_over_coulomb, plan);
          std::vector<double> gem_obs(n_mo * n_mo, 0.0);
          for (std::size_t p = 0; p < n_mo; ++p)
            for (std::size_t q = 0; q < n_mo; ++q) gem_obs[p * n_mo + q] = f_dr[p * n_ri + q];

          std::vector<double> bv_pair(
              bv_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j) * va * vb),
              bv_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j + 1) * va * vb));
          std::vector<double> bv_vo_pair(
              bv_vo_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j) * va * ob),
              bv_vo_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j + 1) * va * ob));
          std::vector<double> bv_ov_pair(
              bv_ov_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j) * oa * vb),
              bv_ov_ab.begin() + static_cast<std::ptrdiff_t>((i * ob + j + 1) * oa * vb));

          std::vector<double> bar_gem_obs(n_mo * n_mo, 0.0);
          std::vector<double> bar_fg_vv, bar_fg_vo, bar_fg_ov;
          pb_v_tile(vir_a_full, vir_b_full, gem_obs, fit_obs_a, raw_obs_b, bv_pair, bar_gem_obs,
                    bar_fg_vv, cot.bar_fit_coul_obs_alpha, cot.bar_raw_coul_obs_beta);
          pb_v_tile(vir_a_full, active_occ_b, gem_obs, fit_obs_a, raw_obs_b, bv_vo_pair,
                    bar_gem_obs, bar_fg_vo, cot.bar_fit_coul_obs_alpha, cot.bar_raw_coul_obs_beta);
          pb_v_tile(active_occ_a, vir_b_full, gem_obs, fit_obs_a, raw_obs_b, bv_ov_pair,
                    bar_gem_obs, bar_fg_ov, cot.bar_fit_coul_obs_alpha, cot.bar_raw_coul_obs_beta);

          std::vector<double> bar_f_dr(n_ri * n_ri, 0.0), bar_fg_dr(n_ri * n_ri, 0.0);
          for (std::size_t p = 0; p < n_mo; ++p)
            for (std::size_t q = 0; q < n_mo; ++q)
              bar_f_dr[p * n_ri + q] = bar_gem_obs[p * n_mo + q];
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b)
              bar_fg_dr[(oa_full + a) * n_ri + (ob_full + b)] += bar_fg_vv[a * vb + b];
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t k = 0; k < ob; ++k)
              bar_fg_dr[(oa_full + a) * n_ri + active_occ_b[k]] += bar_fg_vo[a * ob + k];
          for (std::size_t k = 0; k < oa; ++k)
            for (std::size_t b = 0; b < vb; ++b)
              bar_fg_dr[active_occ_a[k] * n_ri + (ob_full + b)] += bar_fg_ov[k * vb + b];
          const auto bar_f_raw = pullback_dress_opp_spin_ri(
              n_ri, bar_f_dr, f_raw_ri, state.cross_overlap_ri, cot.bar_cross_overlap, plan);
          const auto bar_fg_raw = pullback_dress_opp_spin_ri(
              n_ri, bar_fg_dr, fg_raw_ri, state.cross_overlap_ri, cot.bar_cross_overlap, plan);
          pullback_robust_df_pair_matrix_uhf(
              n_aux, oa_full, ob_full, n_ri, ifull, jfull, n_ri, 0, n_ri, 0, bar_f_raw,
              state.fit_by_occ_alpha[ifull], state.fit_by_occ_beta[jfull],
              state.raw_f12_by_occ_alpha[ifull], state.raw_f12_by_occ_beta[jfull], state.metric_f12,
              cot.bar_fit_corr_alpha, cot.bar_fit_corr_beta, cot.bar_raw_f12_alpha,
              cot.bar_raw_f12_beta, cot.bar_metric_f12, plan);
          pullback_robust_df_pair_matrix_uhf(
              n_aux, oa_full, ob_full, n_ri, ifull, jfull, n_ri, 0, n_ri, 0, bar_fg_raw,
              state.fit_by_occ_alpha[ifull], state.fit_by_occ_beta[jfull],
              state.raw_f12_over_coulomb_by_occ_alpha[ifull],
              state.raw_f12_over_coulomb_by_occ_beta[jfull], state.metric_f12_over_coulomb,
              cot.bar_fit_corr_alpha, cot.bar_fit_corr_beta, cot.bar_raw_f12_over_r_alpha,
              cot.bar_raw_f12_over_r_beta, cot.bar_metric_f12_over_r, plan);
        }
      }
    };

    // Helper: accumulate lambda * d(R1_f12, R2_f12)/d(v_vo, v_ov) into cotangents.
    auto accum_lambda_v_vo_uhf = [&](const std::vector<double>& l1a, const std::vector<double>& l1b,
                                     const std::vector<double>& l2aa,
                                     const std::vector<double>& l2ab,
                                     const std::vector<double>& l2bb, std::vector<double>& bv_vo_aa,
                                     std::vector<double>& bv_vo_bb, std::vector<double>& bv_vo_ab,
                                     std::vector<double>& bv_ov_ab) {
      for (std::size_t i = 0; i < oa; ++i) {
        for (std::size_t a = 0; a < va; ++a) {
          const double la = l1a[i * va + a];
          for (std::size_t j = 0; j < oa; ++j) bv_vo_aa[((i * oa + j) * va + a) * oa + j] += la;
          for (std::size_t j = 0; j < ob; ++j) bv_vo_ab[((i * ob + j) * va + a) * ob + j] += la;
        }
      }
      for (std::size_t j = 0; j < ob; ++j) {
        for (std::size_t b = 0; b < vb; ++b) {
          const double lb = l1b[j * vb + b];
          for (std::size_t i = 0; i < ob; ++i) bv_vo_bb[((j * ob + i) * vb + b) * ob + i] += lb;
          for (std::size_t i = 0; i < oa; ++i) bv_ov_ab[((i * ob + j) * oa + i) * vb + b] += lb;
        }
      }
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < oa; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < va; ++b) {
              const double lv = l2aa[((i * oa + j) * va + a) * va + b];
              if (lv == 0.0) continue;
              for (std::size_t k = 0; k < oa; ++k) {
                bv_vo_aa[((i * oa + j) * va + a) * oa + k] -= lv * t1a[k * va + b];
                bv_vo_aa[((i * oa + j) * va + b) * oa + k] += lv * t1a[k * va + a];
              }
            }
      for (std::size_t i = 0; i < ob; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          for (std::size_t a = 0; a < vb; ++a)
            for (std::size_t b = 0; b < vb; ++b) {
              const double lv = l2bb[((i * ob + j) * vb + a) * vb + b];
              if (lv == 0.0) continue;
              for (std::size_t k = 0; k < ob; ++k) {
                bv_vo_bb[((i * ob + j) * vb + a) * ob + k] -= lv * t1b[k * vb + b];
                bv_vo_bb[((i * ob + j) * vb + b) * ob + k] += lv * t1b[k * vb + a];
              }
            }
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t j = 0; j < ob; ++j)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t b = 0; b < vb; ++b) {
              const double lv = l2ab[((i * ob + j) * va + a) * vb + b];
              if (lv == 0.0) continue;
              for (std::size_t k = 0; k < ob; ++k) {
                bv_vo_ab[((i * ob + j) * va + a) * ob + k] -= lv * t1b[k * vb + b];
              }
              for (std::size_t k = 0; k < oa; ++k) {
                bv_ov_ab[((i * ob + j) * oa + k) * vb + b] -= lv * t1a[k * va + a];
              }
            }
    };

    // 10a. Solve delta_ccsd_f12b Lambda-equations: A^T lambda_cc = -grad_t_cc.
    if (pack_dim > 0) {
      std::vector<double> rhs_cc(pack_dim, 0.0);
      pack_grad(grad_t1a, grad_t1b, grad_t2aa, grad_t2ab, grad_t2bb, rhs_cc, -1.0);
      const auto lam_cc_res =
          response::solve_response(lambda_plan, lambda_problem, rhs_cc, {}, diag_precond);
      if (!lam_cc_res.converged()) {
        throw std::runtime_error(
            std::string("open-shell UCCSD-F12b Lambda solver did not converge: ") +
            response::gmres_status_name(lam_cc_res.status));
      }
      std::vector<double> l1a, l1b, l2aa, l2ab, l2bb;
      unpack_lambda(lam_cc_res.solution, l1a, l1b, l2aa, l2ab, l2bb);
      std::vector<double> d1a, d1b, d2aa, d2ab, d2bb;
      uccsd_residual_vjp(g, final_inter, t1a, t1b, t2aa, t2ab, t2bb, l1a, l1b, l2aa, l2ab, l2bb,
                         aux_tile, d1a, d1b, d2aa, d2ab, d2bb, &bg_delta_cc, total_work);
      if (options.enable_f12) {
        for (std::size_t k = 0; k < s_t2aa; ++k) {
          bar_c_aa_cc[k] += l2aa[k];
          bar_v_aa_cc[k] += l2aa[k];
        }
        for (std::size_t k = 0; k < s_t2ab; ++k) {
          bar_c_ab_cc[k] += l2ab[k];
          bar_v_ab_cc[k] += l2ab[k];
        }
        for (std::size_t k = 0; k < s_t2bb; ++k) {
          bar_c_bb_cc[k] += l2bb[k];
          bar_v_bb_cc[k] += l2bb[k];
        }
        accum_lambda_v_vo_uhf(l1a, l1b, l2aa, l2ab, l2bb, bar_v_vo_aa_cc, bar_v_vo_bb_cc,
                              bar_v_vo_ab_cc, bar_v_ov_ab_cc);
      }
    }
    pullback_uccsd_integrals(g, bg_delta_cc, n_ri, *delta_cc_cot, plan);
    if (options.enable_f12) {
      pullback_c_uhf(bar_c_aa_cc, bar_c_bb_cc, bar_c_ab_cc, *delta_cc_cot);
      pullback_v_uhf(bar_v_aa_cc, bar_v_bb_cc, bar_v_ab_cc, bar_v_vo_aa_cc, bar_v_vo_bb_cc,
                     bar_v_vo_ab_cc, bar_v_ov_ab_cc, *delta_cc_cot);
    }

    // 10b. Solve (T)/(T+) Lambda-equations if triples requested.
    if (triples_cot.has_value() && pack_dim > 0) {
      std::vector<double> rhs_t(pack_dim, 0.0);
      pack_grad(grad_t1a_t, grad_t1b_t, grad_t2aa_t, grad_t2ab_t, grad_t2bb_t, rhs_t, -1.0);
      const auto lam_t_res =
          response::solve_response(lambda_plan, lambda_problem, rhs_t, {}, diag_precond);
      if (!lam_t_res.converged()) {
        throw std::runtime_error(
            std::string("open-shell UHF (T)/(T+) Lambda solver did not converge: ") +
            response::gmres_status_name(lam_t_res.status));
      }
      std::vector<double> l1a, l1b, l2aa, l2ab, l2bb;
      unpack_lambda(lam_t_res.solution, l1a, l1b, l2aa, l2ab, l2bb);
      std::vector<double> d1a, d1b, d2aa, d2ab, d2bb;
      UccsdIntegralCotangents bg_t_lam(g);
      uccsd_residual_vjp(g, final_inter, t1a, t1b, t2aa, t2ab, t2bb, l1a, l1b, l2aa, l2ab, l2bb,
                         aux_tile, d1a, d1b, d2aa, d2ab, d2bb, &bg_t_lam, total_work);
      pullback_uccsd_integrals(g, bg_t_lam, n_ri, *triples_cot, plan);
      if (options.enable_f12) {
        std::vector<double> bv_vo_aa_t(oa * oa * va * oa, 0.0);
        std::vector<double> bv_vo_bb_t(ob * ob * vb * ob, 0.0);
        std::vector<double> bv_vo_ab_t(oa * ob * va * ob, 0.0);
        std::vector<double> bv_ov_ab_t(oa * ob * oa * vb, 0.0);
        accum_lambda_v_vo_uhf(l1a, l1b, l2aa, l2ab, l2bb, bv_vo_aa_t, bv_vo_bb_t, bv_vo_ab_t,
                              bv_ov_ab_t);
        pullback_c_uhf(l2aa, l2bb, l2ab, *triples_cot);
        pullback_v_uhf(l2aa, l2bb, l2ab, bv_vo_aa_t, bv_vo_bb_t, bv_vo_ab_t, bv_ov_ab_t,
                       *triples_cot);
      }
    }

    // 10c. Pull back each component to exact Cartesian forces (-dE/dR).
    const std::size_t ncoord = session.ncoord();
    res.hf_forces = session.hf_forces();
    if (options.enable_f12) {
      MolecularF12UhfRiCotangents cabs_cot(oa_full, ob_full, n_ri, n_aux);
      cabs_cot.bar_fock_alpha = bar_fock_cabs_a;
      cabs_cot.bar_fock_beta = bar_fock_cabs_b;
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

}  // namespace detail
}  // namespace generativeqc::f12
