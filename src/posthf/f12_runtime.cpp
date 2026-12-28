#include "posthf/f12_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/finite_reductions.hpp"
#include "f12/generated_f12_cabs_singles_cpu.hpp"
#include "f12/generated_f12_ccsd_v_tile_cpu.hpp"
#include "f12/generated_f12_coulomb_fit_cpu.hpp"
#include "f12/generated_f12_focal_combine_cpu.hpp"
#include "f12/generated_f12_tplus_cpu.hpp"
#include "posthf/f12_cabs_singles_refine.hpp"
#include "tensor/cpu_gemm_compensated.hpp"

namespace generativeqc::f12 {
namespace {

// Thread-local CpuLinalgPlan binding so C-style HostGemmFn callbacks generated
// by runtime_aot.py can dispatch directly to generativeqc::tensor::cpu_gemm
// without adding closure overhead or breaking thread safety.
thread_local const tensor::CpuLinalgPlan* g_active_linalg_plan = nullptr;

class ScopedLinalgPlan {
 public:
  explicit ScopedLinalgPlan(const tensor::CpuLinalgPlan& plan) noexcept
      : previous_(g_active_linalg_plan) {
    g_active_linalg_plan = &plan;
  }
  ~ScopedLinalgPlan() noexcept { g_active_linalg_plan = previous_; }
  ScopedLinalgPlan(const ScopedLinalgPlan&) = delete;
  ScopedLinalgPlan& operator=(const ScopedLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
};

void dispatch_cpu_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                       double alpha, const double* a, std::size_t lda, const double* b,
                       std::size_t ldb, double beta, double* c, std::size_t ldc) {
  const std::size_t expected_lda = trans_a ? m : k;
  const std::size_t expected_ldb = trans_b ? k : n;
  if (lda == expected_lda && ldb == expected_ldb && ldc == n) {
    const tensor::CpuLinalgPlan default_plan{};
    const tensor::CpuLinalgPlan& plan =
        g_active_linalg_plan != nullptr ? *g_active_linalg_plan : default_plan;
    tensor::cpu_gemm(trans_a ? 'T' : 'N', trans_b ? 'T' : 'N', m, n, k, a, b, c, alpha, beta, plan);
    return;
  }
  // Exact row-major fallback for non-packed leading dimensions.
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

std::size_t checked_mul(std::size_t a, std::size_t b, const char* context) {
  if (a != 0 && b > std::numeric_limits<std::size_t>::max() / a) {
    throw std::length_error(std::string(context) + ": size overflow");
  }
  return a * b;
}

std::size_t checked_mul3(std::size_t a, std::size_t b, std::size_t c, const char* context) {
  return checked_mul(checked_mul(a, b, context), c, context);
}

void require_finite_inputs(std::span<const double> data, const char* name) {
  for (double value : data) {
    if (!std::isfinite(value)) {
      throw std::invalid_argument(std::string(name) + " contains non-finite values");
    }
  }
}

void require_finite_outputs(const double* data, std::size_t count, const char* name) {
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(data[i])) {
      throw std::runtime_error(std::string(name) + " produced non-finite values");
    }
  }
}

void require_size(std::span<const double> data, std::size_t expected, const char* name) {
  if (data.size() != expected) {
    throw std::invalid_argument(std::string(name) + " has size " + std::to_string(data.size()) +
                                ", expected " + std::to_string(expected));
  }
}

std::vector<double> extract_symmetric_block(std::span<const double> matrix, std::size_t dim,
                                            std::size_t offset, std::size_t block_size) {
  std::vector<double> block(checked_mul(block_size, block_size, "extract_symmetric_block"), 0.0);
  for (std::size_t i = 0; i < block_size; ++i) {
    for (std::size_t j = 0; j < block_size; ++j) {
      const double fij = matrix[(offset + i) * dim + (offset + j)];
      const double fji = matrix[(offset + j) * dim + (offset + i)];
      block[i * block_size + j] = 0.5 * (fij + fji);
    }
  }
  return block;
}

}  // namespace

bool detail::refine_cabs_singles_if_needed(std::size_t n_occ, std::size_t n_ri,
                                           std::span<const double> fock,
                                           const tensor::CpuSymmetricEigenResult& eig_occ,
                                           const tensor::CpuSymmetricEigenResult& eig_ext,
                                           CabsSinglesResult& result) {
  double max_foo = 0.0;
  if (!core::finite_max_abs(eig_occ.values, max_foo)) {
    throw std::runtime_error("cabs_singles_refine encountered non-finite occupied eigenvalue");
  }
  double max_fee = 0.0;
  if (!core::finite_max_abs(eig_ext.values, max_fee)) {
    throw std::runtime_error("cabs_singles_refine encountered non-finite external eigenvalue");
  }
  double max_res = 0.0;
  if (!core::finite_max_abs(result.residual, max_res)) {
    throw std::runtime_error("cabs_singles_refine encountered non-finite initial residual");
  }
  if (max_res <= 1.0e-12 && max_fee <= 1.0e3) return false;

  const std::size_t n_ext = n_ri - n_occ;
  const std::size_t occ_ext = n_occ * n_ext;
  std::vector<double> f_oo_blk(n_occ * n_occ, 0.0);
  std::vector<double> f_ee_blk(n_ext * n_ext, 0.0);
  std::vector<double> f_oe_blk(occ_ext, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) f_oo_blk[i * n_occ + j] = fock[i * n_ri + j];
    for (std::size_t a = 0; a < n_ext; ++a) f_oe_blk[i * n_ext + a] = fock[i * n_ri + n_occ + a];
  }
  for (std::size_t a = 0; a < n_ext; ++a) {
    for (std::size_t b = 0; b < n_ext; ++b) {
      f_ee_blk[a * n_ext + b] = fock[(n_occ + a) * n_ri + (n_occ + b)];
    }
  }
  std::vector<double> tmp_oe(occ_ext, 0.0);
  std::vector<double> r_tilde(occ_ext, 0.0);
  std::vector<double> dt_mat(occ_ext, 0.0);
  constexpr int kMaxUpdates = 4;
  // The last pass evaluates the residual of the returned amplitudes.
  for (int iter = 0; iter <= kMaxUpdates; ++iter) {
    result.residual = f_oe_blk;
    tensor::cpu_gemm_compensated(false, false, n_occ, n_ext, n_ext, 1.0, result.amplitudes.data(),
                                 n_ext, f_ee_blk.data(), n_ext, 1.0, result.residual.data(), n_ext);
    tensor::cpu_gemm_compensated(false, false, n_occ, n_ext, n_occ, -1.0, f_oo_blk.data(), n_occ,
                                 result.amplitudes.data(), n_ext, 1.0, result.residual.data(),
                                 n_ext);
    double rmax = 0.0;
    if (!core::finite_max_abs(result.residual, rmax)) {
      throw std::runtime_error("cabs_singles_refine.residual contains non-finite value");
    }
    if (iter == kMaxUpdates || rmax <= 1.0e-13) break;
    tensor::cpu_gemm_compensated(false, false, n_occ, n_ext, n_ext, 1.0, result.residual.data(),
                                 n_ext, eig_ext.vectors.data(), n_ext, 0.0, tmp_oe.data(), n_ext);
    tensor::cpu_gemm_compensated(true, false, n_occ, n_ext, n_occ, 1.0, eig_occ.vectors.data(),
                                 n_occ, tmp_oe.data(), n_ext, 0.0, r_tilde.data(), n_ext);
    for (std::size_t ic = 0; ic < n_occ; ++ic) {
      for (std::size_t ac = 0; ac < n_ext; ++ac) {
        const double denom = eig_occ.values[ic] - eig_ext.values[ac];
        r_tilde[ic * n_ext + ac] =
            (std::abs(denom) > 1.0e-14) ? (r_tilde[ic * n_ext + ac] / denom) : 0.0;
      }
    }
    tensor::cpu_gemm_compensated(false, true, n_occ, n_ext, n_ext, 1.0, r_tilde.data(), n_ext,
                                 eig_ext.vectors.data(), n_ext, 0.0, tmp_oe.data(), n_ext);
    tensor::cpu_gemm_compensated(false, false, n_occ, n_ext, n_occ, 1.0, eig_occ.vectors.data(),
                                 n_occ, tmp_oe.data(), n_ext, 0.0, dt_mat.data(), n_ext);
    for (std::size_t k = 0; k < occ_ext; ++k) result.amplitudes[k] += dt_mat[k];
  }
  // Recompute the variational energy E = 2 * <T, F_oe + R> for the returned amplitudes.
  double e_hi = 0.0, e_lo = 0.0;
  for (std::size_t k = 0; k < occ_ext; ++k) {
    const double rhs = f_oe_blk[k] + result.residual[k];
    const double p1 = result.amplitudes[k] * rhs;
    const double pe = std::fma(result.amplitudes[k], rhs, -p1);
    const double s = e_hi + p1;
    const double v = s - e_hi;
    const double se = (e_hi - (s - v)) + (p1 - v);
    const double t = e_lo + pe + se;
    e_hi = s + t;
    e_lo = t - (e_hi - s);
  }
  result.energy = 2.0 * (e_hi + e_lo);
  require_finite_outputs(&result.energy, 1, "cabs_singles_refine.energy");
  return true;
}

CabsSinglesResult solve_cabs_singles_cpu(std::size_t n_occ, std::size_t n_ri,
                                         std::span<const double> fock, bool compute_fock_vjp,
                                         const tensor::CpuLinalgPlan& plan) {
  if (n_occ == 0 || n_ri <= n_occ) {
    throw std::invalid_argument("solve_cabs_singles_cpu requires 0 < n_occ < n_ri");
  }
  const std::size_t n_ext = n_ri - n_occ;
  const std::size_t ri_sq = checked_mul(n_ri, n_ri, "solve_cabs_singles_cpu");
  const std::size_t occ_ext = checked_mul(n_occ, n_ext, "solve_cabs_singles_cpu");
  require_size(fock, ri_sq, "fock");
  require_finite_inputs(fock, "fock");

  // Diagonalize F_oo and F_ee blocks to construct the semicanonical orbital frames
  // required by the direct CABS singles AOT solver.
  auto f_oo = extract_symmetric_block(fock, n_ri, 0, n_occ);
  auto f_ee = extract_symmetric_block(fock, n_ri, n_occ, n_ext);
  const auto eig_occ = tensor::cpu_symmetric_eigen(std::move(f_oo), n_occ, plan);
  const auto eig_ext = tensor::cpu_symmetric_eigen(std::move(f_ee), n_ext, plan);

  namespace aot = generativeqc::f12::cabs_generated;
  constexpr std::size_t kUnusedAux = 1;
  const std::size_t solve_arena = aot::cabs_singles_solve_arena_elements(n_occ, n_ext, kUnusedAux);
  const std::size_t eval_arena = aot::cabs_singles_eval_arena_elements(n_occ, n_ext, kUnusedAux);
  const std::size_t vjp_arena =
      compute_fock_vjp ? aot::cabs_singles_fock_vjp_arena_elements(n_occ, n_ext, kUnusedAux) : 0;

  std::vector<double> arena(std::max({solve_arena, eval_arena, vjp_arena}), 0.0);
  ScopedLinalgPlan scoped_plan(plan);

  aot::cabs_singles_solve_Inputs solve_in{};
  solve_in.eps_ext = eig_ext.values.data();
  solve_in.eps_occ = eig_occ.values.data();
  solve_in.fock = fock.data();
  solve_in.u_ext = eig_ext.vectors.data();
  solve_in.u_occ = eig_occ.vectors.data();
  const auto solve_out = aot::run_cabs_singles_solve_cpu(
      n_occ, n_ext, kUnusedAux, solve_in, arena.data(), arena.size(), &dispatch_cpu_gemm);
  require_finite_outputs(solve_out.energy, 1, "cabs_singles_solve.energy");
  require_finite_outputs(solve_out.amplitudes, occ_ext, "cabs_singles_solve.amplitudes");

  CabsSinglesResult result;
  result.energy = solve_out.energy[0];
  result.amplitudes.assign(solve_out.amplitudes, solve_out.amplitudes + occ_ext);
  result.contraction_work = aot::cabs_singles_solve_contraction_work(n_occ, n_ext, kUnusedAux);

  // Verify residual using the compiler-emitted CABS singles evaluator.
  aot::cabs_singles_eval_Inputs eval_in{};
  eval_in.amplitudes = result.amplitudes.data();
  eval_in.fock = fock.data();
  const auto eval_out = aot::run_cabs_singles_eval_cpu(
      n_occ, n_ext, kUnusedAux, eval_in, arena.data(), arena.size(), &dispatch_cpu_gemm);
  require_finite_outputs(eval_out.residual, occ_ext, "cabs_singles_eval.residual");
  result.residual.assign(eval_out.residual, eval_out.residual + occ_ext);
  result.contraction_work += aot::cabs_singles_eval_contraction_work(n_occ, n_ext, kUnusedAux);

  (void)detail::refine_cabs_singles_if_needed(n_occ, n_ri, fock, eig_occ, eig_ext, result);

  if (compute_fock_vjp) {
    const double bar_energy = 1.0;
    aot::cabs_singles_fock_vjp_Inputs vjp_in{};
    vjp_in.amplitudes = result.amplitudes.data();
    vjp_in.bar_energy = &bar_energy;
    const auto vjp_out = aot::run_cabs_singles_fock_vjp_cpu(
        n_occ, n_ext, kUnusedAux, vjp_in, arena.data(), arena.size(), &dispatch_cpu_gemm);
    require_finite_outputs(vjp_out.bar_fock, ri_sq, "cabs_singles_fock_vjp.bar_fock");
    require_finite_outputs(vjp_out.bar_fock_sym, ri_sq, "cabs_singles_fock_vjp.bar_fock_sym");
    result.bar_fock.assign(vjp_out.bar_fock, vjp_out.bar_fock + ri_sq);
    result.bar_fock_sym.assign(vjp_out.bar_fock_sym, vjp_out.bar_fock_sym + ri_sq);
    result.contraction_work +=
        aot::cabs_singles_fock_vjp_contraction_work(n_occ, n_ext, kUnusedAux);
  }
  return result;
}

CoulombFitResponseResult evaluate_coulomb_fit_response_cpu(std::size_t n_aux, std::size_t n_pairs,
                                                           std::span<const double> fit_bar,
                                                           std::span<const double> metric_whitener,
                                                           std::span<const double> three_center,
                                                           const tensor::CpuLinalgPlan& plan) {
  if (n_aux == 0 || n_pairs == 0) {
    throw std::invalid_argument("evaluate_coulomb_fit_response_cpu requires positive dimensions");
  }
  const std::size_t aux_pairs = checked_mul(n_aux, n_pairs, "evaluate_coulomb_fit_response_cpu");
  const std::size_t aux_sq = checked_mul(n_aux, n_aux, "evaluate_coulomb_fit_response_cpu");
  require_size(fit_bar, aux_pairs, "fit_bar");
  require_size(metric_whitener, aux_sq, "metric_whitener");
  require_size(three_center, aux_pairs, "three_center");
  require_finite_inputs(fit_bar, "fit_bar");
  require_finite_inputs(metric_whitener, "metric_whitener");
  require_finite_inputs(three_center, "three_center");

  namespace aot = generativeqc::f12::coulomb_fit_aot;
  const std::size_t arena_size = aot::coulomb_fit_response_arena_elements(n_aux, n_pairs);
  std::vector<double> arena(arena_size, 0.0);
  ScopedLinalgPlan scoped_plan(plan);

  aot::coulomb_fit_response_Inputs inputs{};
  inputs.fit_bar = fit_bar.data();
  inputs.metric_whitener = metric_whitener.data();
  inputs.three_center = three_center.data();
  const auto out = aot::run_coulomb_fit_response_cpu(n_aux, n_pairs, inputs, arena.data(),
                                                     arena.size(), &dispatch_cpu_gemm);
  require_finite_outputs(out.fit, aux_pairs, "coulomb_fit_response.fit");
  require_finite_outputs(out.metric_bar, aux_sq, "coulomb_fit_response.metric_bar");
  require_finite_outputs(out.three_center_bar, aux_pairs, "coulomb_fit_response.three_center_bar");

  CoulombFitResponseResult result;
  result.fit.assign(out.fit, out.fit + aux_pairs);
  result.metric_bar.assign(out.metric_bar, out.metric_bar + aux_sq);
  result.three_center_bar.assign(out.three_center_bar, out.three_center_bar + aux_pairs);
  result.contraction_work = aot::coulomb_fit_response_contraction_work(n_aux, n_pairs);
  return result;
}

CcsdF12VTileResult evaluate_ccsd_f12_v_tile_cpu(std::size_t n_obs, std::size_t n_aux,
                                                std::size_t n_left, std::size_t n_right,
                                                std::span<const double> fit_left,
                                                std::span<const double> geminal_coulomb,
                                                std::span<const double> geminal_obs,
                                                std::span<const double> raw_coulomb_right,
                                                const tensor::CpuLinalgPlan& plan) {
  if (n_obs == 0 || n_aux == 0 || n_left == 0 || n_right == 0) {
    throw std::invalid_argument("evaluate_ccsd_f12_v_tile_cpu requires positive dimensions");
  }
  const std::size_t fit_left_size = checked_mul3(n_aux, n_left, n_obs, "ccsd_f12_v_tile");
  const std::size_t lr_size = checked_mul(n_left, n_right, "ccsd_f12_v_tile");
  const std::size_t obs_sq = checked_mul(n_obs, n_obs, "ccsd_f12_v_tile");
  const std::size_t raw_right_size = checked_mul3(n_aux, n_right, n_obs, "ccsd_f12_v_tile");
  require_size(fit_left, fit_left_size, "fit_left");
  require_size(geminal_coulomb, lr_size, "geminal_coulomb");
  require_size(geminal_obs, obs_sq, "geminal_obs");
  require_size(raw_coulomb_right, raw_right_size, "raw_coulomb_right");
  require_finite_inputs(fit_left, "fit_left");
  require_finite_inputs(geminal_coulomb, "geminal_coulomb");
  require_finite_inputs(geminal_obs, "geminal_obs");
  require_finite_inputs(raw_coulomb_right, "raw_coulomb_right");

  namespace aot = generativeqc::f12::cc_v_tile_generated;
  const std::size_t arena_size = aot::cc_f12_v_tile_arena_elements(n_obs, n_aux, n_left, n_right);
  std::vector<double> arena(arena_size, 0.0);
  ScopedLinalgPlan scoped_plan(plan);

  aot::cc_f12_v_tile_Inputs inputs{};
  inputs.fit_left = fit_left.data();
  inputs.geminal_coulomb = geminal_coulomb.data();
  inputs.geminal_obs = geminal_obs.data();
  inputs.raw_coulomb_right = raw_coulomb_right.data();
  const auto out = aot::run_cc_f12_v_tile_cpu(n_obs, n_aux, n_left, n_right, inputs, arena.data(),
                                              arena.size(), &dispatch_cpu_gemm);
  require_finite_outputs(out.v, lr_size, "cc_f12_v_tile.v");

  CcsdF12VTileResult result;
  result.v.assign(out.v, out.v + lr_size);
  result.contraction_work = aot::cc_f12_v_tile_contraction_work(n_obs, n_aux, n_left, n_right);
  return result;
}

CcsdF12VTileVjpResult pullback_ccsd_f12_v_tile_cpu(std::size_t n_obs, std::size_t n_aux,
                                                   std::size_t n_left, std::size_t n_right,
                                                   std::span<const double> bar_v,
                                                   std::span<const double> fit_left,
                                                   std::span<const double> geminal_obs,
                                                   std::span<const double> raw_coulomb_right,
                                                   const tensor::CpuLinalgPlan& plan) {
  if (n_obs == 0 || n_aux == 0 || n_left == 0 || n_right == 0) {
    throw std::invalid_argument("pullback_ccsd_f12_v_tile_cpu requires positive dimensions");
  }
  const std::size_t fit_left_size = checked_mul3(n_aux, n_left, n_obs, "ccsd_f12_v_tile_vjp");
  const std::size_t lr_size = checked_mul(n_left, n_right, "ccsd_f12_v_tile_vjp");
  const std::size_t obs_sq = checked_mul(n_obs, n_obs, "ccsd_f12_v_tile_vjp");
  const std::size_t raw_right_size = checked_mul3(n_aux, n_right, n_obs, "ccsd_f12_v_tile_vjp");
  require_size(bar_v, lr_size, "bar_v");
  require_size(fit_left, fit_left_size, "fit_left");
  require_size(geminal_obs, obs_sq, "geminal_obs");
  require_size(raw_coulomb_right, raw_right_size, "raw_coulomb_right");
  require_finite_inputs(bar_v, "bar_v");
  require_finite_inputs(fit_left, "fit_left");
  require_finite_inputs(geminal_obs, "geminal_obs");
  require_finite_inputs(raw_coulomb_right, "raw_coulomb_right");

  namespace aot = generativeqc::f12::cc_v_tile_generated;
  const std::size_t arena_size =
      aot::cc_f12_v_tile_vjp_arena_elements(n_obs, n_aux, n_left, n_right);
  std::vector<double> arena(arena_size, 0.0);
  ScopedLinalgPlan scoped_plan(plan);

  aot::cc_f12_v_tile_vjp_Inputs inputs{};
  inputs.bar_v = bar_v.data();
  inputs.fit_left = fit_left.data();
  inputs.geminal_obs = geminal_obs.data();
  inputs.raw_coulomb_right = raw_coulomb_right.data();
  const auto out = aot::run_cc_f12_v_tile_vjp_cpu(n_obs, n_aux, n_left, n_right, inputs,
                                                  arena.data(), arena.size(), &dispatch_cpu_gemm);
  require_finite_outputs(out.bar_fit_left, fit_left_size, "cc_f12_v_tile_vjp.bar_fit_left");
  require_finite_outputs(out.bar_geminal_coulomb, lr_size, "cc_f12_v_tile_vjp.bar_geminal_coulomb");
  require_finite_outputs(out.bar_geminal_obs, obs_sq, "cc_f12_v_tile_vjp.bar_geminal_obs");
  require_finite_outputs(out.bar_raw_coulomb_right, raw_right_size,
                         "cc_f12_v_tile_vjp.bar_raw_coulomb_right");

  CcsdF12VTileVjpResult result;
  result.bar_fit_left.assign(out.bar_fit_left, out.bar_fit_left + fit_left_size);
  result.bar_geminal_coulomb.assign(out.bar_geminal_coulomb, out.bar_geminal_coulomb + lr_size);
  result.bar_geminal_obs.assign(out.bar_geminal_obs, out.bar_geminal_obs + obs_sq);
  result.bar_raw_coulomb_right.assign(out.bar_raw_coulomb_right,
                                      out.bar_raw_coulomb_right + raw_right_size);
  result.contraction_work = aot::cc_f12_v_tile_vjp_contraction_work(n_obs, n_aux, n_left, n_right);
  return result;
}

TPlusResult evaluate_tplus_cpu(std::span<const double> mp2, std::span<const double> f12_increment,
                               std::span<const double> triples,
                               std::span<const std::uint8_t> inactive, bool compute_cotangents) {
  const std::size_t n_channels = mp2.size();
  if (n_channels == 0) {
    throw std::invalid_argument("evaluate_tplus_cpu requires at least one channel");
  }
  require_size(f12_increment, n_channels, "f12_increment");
  require_size(triples, n_channels, "triples");
  if (!inactive.empty() && inactive.size() != n_channels) {
    throw std::invalid_argument("inactive mask size must match channel count");
  }
  require_finite_inputs(mp2, "mp2");
  require_finite_inputs(f12_increment, "f12_increment");
  require_finite_inputs(triples, "triples");

  std::vector<std::size_t> active_indices;
  active_indices.reserve(n_channels);
  std::vector<double> active_mp2;
  std::vector<double> active_f12;
  std::vector<double> active_triples;
  for (std::size_t c = 0; c < n_channels; ++c) {
    const bool is_inactive = !inactive.empty() && inactive[c] != 0;
    if (is_inactive) {
      continue;
    }
    if (mp2[c] == 0.0) {
      throw std::invalid_argument("active (T+) channel has zero MP2 denominator");
    }
    active_indices.push_back(c);
    active_mp2.push_back(mp2[c]);
    active_f12.push_back(f12_increment[c]);
    active_triples.push_back(triples[c]);
  }

  TPlusResult result;
  if (compute_cotangents) {
    result.mp2_cotangent.assign(n_channels, 0.0);
    result.f12_cotangent.assign(n_channels, 0.0);
    result.triples_cotangent.assign(n_channels, 0.0);
  }
  result.active_channels = active_indices.size();
  if (active_indices.empty()) {
    return result;
  }

  namespace aot = generativeqc::cc::tplus_aot;
  const std::size_t n_active = active_indices.size();
  if (!compute_cotangents) {
    std::vector<double> arena(aot::tplus_energy_arena_elements(n_active), 0.0);
    aot::tplus_energy_Inputs inputs{};
    inputs.f12_increment = active_f12.data();
    inputs.mp2 = active_mp2.data();
    inputs.triples = active_triples.data();
    const auto out =
        aot::run_tplus_energy_cpu(n_active, inputs, arena.data(), arena.size(), &dispatch_cpu_gemm);
    require_finite_outputs(out.energy, 1, "tplus_energy.energy");
    result.energy = out.energy[0];
    result.contraction_work = aot::tplus_energy_contraction_work(n_active);
    return result;
  }

  std::vector<double> arena(aot::tplus_arena_elements(n_active), 0.0);
  aot::tplus_Inputs inputs{};
  inputs.f12_increment = active_f12.data();
  inputs.mp2 = active_mp2.data();
  inputs.triples = active_triples.data();
  const auto out =
      aot::run_tplus_cpu(n_active, inputs, arena.data(), arena.size(), &dispatch_cpu_gemm);
  require_finite_outputs(out.energy, 1, "tplus.energy");
  require_finite_outputs(out.mp2_cotangent, n_active, "tplus.mp2_cotangent");
  require_finite_outputs(out.f12_cotangent, n_active, "tplus.f12_cotangent");
  require_finite_outputs(out.triples_cotangent, n_active, "tplus.triples_cotangent");

  result.energy = out.energy[0];
  for (std::size_t k = 0; k < n_active; ++k) {
    const std::size_t c = active_indices[k];
    result.mp2_cotangent[c] = out.mp2_cotangent[k];
    result.f12_cotangent[c] = out.f12_cotangent[k];
    result.triples_cotangent[c] = out.triples_cotangent[k];
  }
  result.contraction_work = aot::tplus_contraction_work(n_active);
  return result;
}

FocalCombineResult combine_focal_components_cpu(std::span<const double> weights,
                                                std::span<const double> component_energies,
                                                std::span<const double> component_forces,
                                                std::size_t n_coords,
                                                const tensor::CpuLinalgPlan& plan) {
  const std::size_t n_components = weights.size();
  if (n_components == 0 || n_coords == 0) {
    throw std::invalid_argument("combine_focal_components_cpu requires positive dimensions");
  }
  const std::size_t forces_size = checked_mul(n_components, n_coords, "combine_focal_components");
  require_size(component_energies, n_components, "component_energies");
  require_size(component_forces, forces_size, "component_forces");
  require_finite_inputs(weights, "weights");
  require_finite_inputs(component_energies, "component_energies");
  require_finite_inputs(component_forces, "component_forces");

  namespace aot = generativeqc::method::f12_focal_aot;
  std::vector<double> arena(aot::f12_focal_combine_arena_elements(n_components, n_coords), 0.0);
  ScopedLinalgPlan scoped_plan(plan);

  aot::f12_focal_combine_Inputs inputs{};
  inputs.component_energies = component_energies.data();
  inputs.component_forces = component_forces.data();
  inputs.weights = weights.data();
  // A signed extrapolation of absolute energies is a short dot product.
  // Keep both product and sum errors until the final scalar writeback.
  const auto combine = [](bool ta, bool tb, std::size_t m, std::size_t n, std::size_t k,
                          double alpha, const double* a, std::size_t lda, const double* b,
                          std::size_t ldb, double beta, double* c, std::size_t ldc) {
    const auto gemm = (m == 1 && n == 1) ? &tensor::cpu_gemm_compensated : &dispatch_cpu_gemm;
    gemm(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc);
  };
  const auto out = aot::run_f12_focal_combine_cpu(n_components, n_coords, inputs, arena.data(),
                                                  arena.size(), combine);
  require_finite_outputs(out.total_energy, 1, "f12_focal_combine.total_energy");
  require_finite_outputs(out.total_force, n_coords, "f12_focal_combine.total_force");

  FocalCombineResult result;
  result.total_energy = out.total_energy[0];
  result.total_force.assign(out.total_force, out.total_force + n_coords);
  result.contraction_work = aot::f12_focal_combine_contraction_work(n_components, n_coords);
  return result;
}

}  // namespace generativeqc::f12
