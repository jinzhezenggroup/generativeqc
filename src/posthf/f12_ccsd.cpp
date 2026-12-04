#include "posthf/f12_ccsd.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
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

namespace generativeqc::f12 {
namespace {

thread_local const tensor::CpuLinalgPlan* g_ccsd_linalg_plan = nullptr;

class ScopedCcsdLinalgPlan {
 public:
  explicit ScopedCcsdLinalgPlan(const tensor::CpuLinalgPlan& plan) noexcept
      : previous_(g_ccsd_linalg_plan) {
    g_ccsd_linalg_plan = &plan;
  }
  ~ScopedCcsdLinalgPlan() noexcept { g_ccsd_linalg_plan = previous_; }
  ScopedCcsdLinalgPlan(const ScopedCcsdLinalgPlan&) = delete;
  ScopedCcsdLinalgPlan& operator=(const ScopedCcsdLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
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

}  // namespace

MolecularDfCcsdF12Result compute_molecular_df_ccsd_f12b_cpu(
    const core::System& obs_system, const core::System& cabs_system,
    const core::System& df_aux_system, const MolecularDfCcsdF12Options& options) {
  if (options.ladder_aux_tile == 0 || options.v_tile_size == 0) {
    throw std::invalid_argument("CCSD-F12b tile sizes must be strictly positive");
  }
  if (options.mp2_f12.compute_forces) {
    if (options.triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
      throw std::invalid_argument(
          "Köhn (T)-F12 is energy-only and cannot be paired with analytic forces (#3202)");
    }
    throw std::invalid_argument(
        "direct DF-CCSD-F12b analytic forces are not yet supported; set compute_forces=false "
        "or use evaluate_focal_richardson_fd_forces_cpu (#3201/#3206)");
  }

  // 1. Prepare shared closed-shell DF-RHF, CABS+ RI frame, and F12 DF tensors.
  MolecularDfMp2F12Options prep_opts = options.mp2_f12;
  prep_opts.compute_forces = false;
  const auto state =
      prepare_molecular_df_mp2_f12(obs_system, cabs_system, df_aux_system, prep_opts);
  const std::size_t n_occ = state.n_occ;
  const std::size_t n_vir = state.n_vir;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_mo = n_occ + n_vir;
  const std::size_t n_ext = n_vir + n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t n_aux_jk = state.n_aux_jk;
  const auto& plan = options.mp2_f12.linalg_plan;

  ScopedCcsdLinalgPlan scoped_plan(plan);
  std::size_t total_work = 0;

  // 2. Extended DF Fock and CABS singles on the shared RI frame.
  namespace cabs_aot = generativeqc::f12::cabs_generated;
  std::vector<double> fock_arena(cabs_aot::extended_df_fock_arena_elements(n_occ, n_ext, n_aux_jk),
                                 0.0);
  cabs_aot::extended_df_fock_Inputs fock_in{};
  fock_in.fit = state.fit_occ.data();
  fock_in.hcore = state.hcore_ri.data();
  fock_in.raw_coulomb_all = state.raw_coulomb_all.data();
  const auto fock_out = cabs_aot::run_extended_df_fock_cpu(
      n_occ, n_ext, n_aux_jk, fock_in, fock_arena.data(), fock_arena.size(), &dispatch_ccsd_gemm);
  std::vector<double> fock_ri(fock_out.fock, fock_out.fock + n_ri * n_ri);
  validate_and_symmetrize_extended_df_fock_cpu(fock_ri, n_ri, n_occ, state.orbital_energies_obs);
  const std::vector<double> exchange_ri(fock_out.exchange, fock_out.exchange + n_ri * n_ri);
  total_work += cabs_aot::extended_df_fock_contraction_work(n_occ, n_ext, n_aux_jk);

  const auto cabs = solve_cabs_singles_cpu(n_occ, n_ri, fock_ri, false, plan);
  total_work += cabs.contraction_work;

  // Canonical OBS orbital energies from diagonal of fock_ri.
  std::vector<double> eps_occ(n_occ, 0.0);
  std::vector<double> eps_vir(n_vir, 0.0);
  std::vector<double> eps_cabs(n_cabs, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    eps_occ[i] = fock_ri[i * n_ri + i];
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    eps_vir[a] = fock_ri[(n_occ + a) * n_ri + (n_occ + a)];
  }
  for (std::size_t x = 0; x < n_cabs; ++x) {
    eps_cabs[x] = fock_ri[(n_mo + x) * n_ri + (n_mo + x)];
  }

  // 3. Build whitened correlation 3-index DF tensor B_mo [n_aux, n_mo, n_mo] in canonical OBS MO
  //    basis and raw_coulomb_obs [n_aux, n_mo, n_mo] + fit_obs = J^{-1} raw_coulomb_obs.
  const auto df_obs_corr =
      integrals::build_density_fitting_integrals(obs_system, df_aux_system, false, 0.0);
  const auto metric_corr = integrals::factor_density_fitting_metric(
      df_obs_corr.metric, n_aux, options.mp2_f12.metric_relative_threshold);
  const std::size_t n_obs_ao = state.n_obs_ao;
  const std::size_t n_obs_ao_sq = n_obs_ao * n_obs_ao;

  std::vector<double> raw_coul_obs(n_aux * n_mo * n_mo, 0.0);
  {
    std::vector<double> ao_slice(n_obs_ao_sq, 0.0);
    std::vector<double> half(n_obs_ao * n_mo, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      for (std::size_t mu = 0; mu < n_obs_ao; ++mu) {
        for (std::size_t nu = 0; nu < n_obs_ao; ++nu) {
          ao_slice[mu * n_obs_ao + nu] = df_obs_corr.three_center[(mu * n_obs_ao + nu) * n_aux + p];
        }
      }
      tensor::cpu_gemm('N', 'N', n_obs_ao, n_mo, n_obs_ao, ao_slice.data(),
                       state.mo_coefficients_obs.data(), half.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_obs_ao, state.mo_coefficients_obs.data(),
                       half.data(), raw_coul_obs.data() + p * n_mo * n_mo, 1.0, 0.0, plan);
    }
  }
  std::vector<double> b_mo(n_aux * n_mo * n_mo, 0.0);
  tensor::cpu_gemm('N', 'N', n_aux, n_mo * n_mo, n_aux, metric_corr.inverse_square_root.data(),
                   raw_coul_obs.data(), b_mo.data(), 1.0, 0.0, plan);
  std::vector<double> fit_coul_obs(n_aux * n_mo * n_mo, 0.0);
  tensor::cpu_gemm('T', 'N', n_aux, n_mo * n_mo, n_aux, metric_corr.inverse_square_root.data(),
                   b_mo.data(), fit_coul_obs.data(), 1.0, 0.0, plan);

  // 4. Evaluate MP2-F12/3C(FIX) pair energies, per-occupied-orbital decompositions (for (T+)),
  //    uncoupled F12 geminal energy, and SP-weighted C_sp / V_sp couplings (#3201).
  namespace pair_aot = generativeqc::f12::mp2_pair_generated;
  namespace vtile_aot = generativeqc::f12::cc_v_tile_generated;
  const std::size_t diag_arena = pair_aot::mp2_f12_diag_arena_elements(n_occ, n_vir, n_cabs, n_aux);
  const std::size_t offdiag_arena =
      (n_occ > 1) ? pair_aot::mp2_f12_offdiag_arena_elements(n_occ, n_vir, n_cabs, n_aux) : 0;
  std::vector<double> pair_arena(std::max(diag_arena, offdiag_arena), 0.0);

  const std::size_t oo = n_occ * n_occ;
  const std::size_t vv = n_vir * n_vir;
  std::vector<double> c_sp(oo * vv, 0.0);
  std::vector<double> v_sp(oo * vv, 0.0);
  std::vector<double> e_mp2_occ(n_occ, 0.0);
  std::vector<double> e_f12_occ(n_occ, 0.0);
  double mp2_energy = 0.0;
  double mp2_f12_energy = 0.0;
  double f12_uncoupled_energy = 0.0;

  std::vector<double> select_i(n_occ, 0.0);
  std::vector<double> select_j(n_occ, 0.0);

  // Reusable virtual-tiled cc_f12_v_tile workspace (bounded O(v_tile^2), never O(V^4)!).
  const std::size_t tile_v = std::min(options.v_tile_size, n_vir);
  std::vector<double> vtile_arena(
      vtile_aot::cc_f12_v_tile_arena_elements(n_mo, n_aux, tile_v, tile_v), 0.0);

  auto build_projected_v_pair = [&](std::size_t i, std::size_t j) -> std::vector<double> {
    const auto gem_obs = build_robust_df_pair_matrix(
        n_aux, n_ri, n_mo, 0, n_mo, 0, state.fit_by_occ[i], state.fit_by_occ[j],
        state.raw_f12_by_occ[i], state.raw_f12_by_occ[j], state.metric_f12, plan);
    const auto fg_vv = build_robust_df_pair_matrix(
        n_aux, n_ri, n_vir, n_occ, n_vir, n_occ, state.fit_by_occ[i], state.fit_by_occ[j],
        state.raw_f12_over_coulomb_by_occ[i], state.raw_f12_over_coulomb_by_occ[j],
        state.metric_f12_over_coulomb, plan);

    std::vector<double> v_pair(vv, 0.0);
    for (std::size_t a0 = 0; a0 < n_vir; a0 += tile_v) {
      const std::size_t left = std::min(tile_v, n_vir - a0);
      std::vector<double> fit_left(n_aux * left * n_mo, 0.0);
      for (std::size_t p = 0; p < n_aux; ++p) {
        for (std::size_t al = 0; al < left; ++al) {
          std::copy_n(fit_coul_obs.data() + (p * n_mo + (n_occ + a0 + al)) * n_mo, n_mo,
                      fit_left.data() + (p * left + al) * n_mo);
        }
      }
      for (std::size_t b0 = 0; b0 < n_vir; b0 += tile_v) {
        const std::size_t right = std::min(tile_v, n_vir - b0);
        std::vector<double> raw_right(n_aux * right * n_mo, 0.0);
        for (std::size_t p = 0; p < n_aux; ++p) {
          for (std::size_t bl = 0; bl < right; ++bl) {
            std::copy_n(raw_coul_obs.data() + (p * n_mo + (n_occ + b0 + bl)) * n_mo, n_mo,
                        raw_right.data() + (p * right + bl) * n_mo);
          }
        }
        std::vector<double> fg_tile(left * right, 0.0);
        for (std::size_t al = 0; al < left; ++al) {
          for (std::size_t bl = 0; bl < right; ++bl) {
            fg_tile[al * right + bl] = fg_vv[(a0 + al) * n_vir + (b0 + bl)];
          }
        }
        vtile_aot::cc_f12_v_tile_Inputs vin{};
        vin.fit_left = fit_left.data();
        vin.geminal_coulomb = fg_tile.data();
        vin.geminal_obs = gem_obs.data();
        vin.raw_coulomb_right = raw_right.data();
        const auto vout =
            vtile_aot::run_cc_f12_v_tile_cpu(n_mo, n_aux, left, right, vin, vtile_arena.data(),
                                             vtile_arena.size(), &dispatch_ccsd_gemm);
        total_work += vtile_aot::cc_f12_v_tile_contraction_work(n_mo, n_aux, left, right);
        for (std::size_t al = 0; al < left; ++al) {
          for (std::size_t bl = 0; bl < right; ++bl) {
            v_pair[(a0 + al) * n_vir + (b0 + bl)] = vout.v[al * right + bl];
          }
        }
      }
    }
    return v_pair;
  };

  for (std::size_t i = 0; i < n_occ; ++i) {
    std::fill(select_i.begin(), select_i.end(), 0.0);
    select_i[i] = 1.0;

    pair_aot::mp2_f12_diag_Inputs din{};
    din.exchange = exchange_ri.data();
    din.fit_i = state.fit_by_occ[i].data();
    din.fock = fock_ri.data();
    din.metric_double_commutator = state.metric_double_commutator.data();
    din.metric_f12 = state.metric_f12.data();
    din.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
    din.metric_f12_squared = state.metric_f12_squared.data();
    din.raw_coulomb_i = state.raw_coulomb_by_occ[i].data();
    din.raw_double_commutator_i = state.raw_double_commutator_by_occ[i].data();
    din.raw_f12_i = state.raw_f12_by_occ[i].data();
    din.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i].data();
    din.raw_f12_squared_i = state.raw_f12_squared_by_occ[i].data();
    din.select_i = select_i.data();

    const auto dout =
        pair_aot::run_mp2_f12_diag_cpu(n_occ, n_vir, n_cabs, n_aux, din, pair_arena.data(),
                                       pair_arena.size(), &dispatch_ccsd_gemm);
    const double e_f12_ii = dout.pair_energy[0];
    mp2_f12_energy += e_f12_ii;
    e_f12_occ[i] += e_f12_ii;
    total_work += pair_aot::mp2_f12_diag_contraction_work(n_occ, n_vir, n_cabs, n_aux);

    double e_mp2_ii = 0.0;
    double mp2_c_couple_ii = 0.0;
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        const std::size_t ab = a * n_vir + b;
        const double gab = dout.g[ab];
        const double inv_g = dout.inverse_gap[ab];
        e_mp2_ii -= gab * gab * inv_g;
        const double c_val = 0.5 * dout.c_direct[ab];
        c_sp[(i * n_occ + i) * vv + ab] = c_val;
        // Separate the MP2 C-coupling from the pure geminal (2 V c + c B c) energy:
        mp2_c_couple_ii += -(2.0 * gab * c_val + c_val * c_val) * inv_g;
      }
    }
    mp2_energy += e_mp2_ii;
    e_mp2_occ[i] += e_mp2_ii;
    f12_uncoupled_energy += (e_f12_ii - mp2_c_couple_ii);

    if (options.enable_f12) {
      const auto v_ii = build_projected_v_pair(i, i);
      for (std::size_t ab = 0; ab < vv; ++ab) {
        v_sp[(i * n_occ + i) * vv + ab] = 0.5 * v_ii[ab];
      }
    }

    for (std::size_t j = i + 1; j < n_occ; ++j) {
      std::fill(select_j.begin(), select_j.end(), 0.0);
      select_j[j] = 1.0;

      pair_aot::mp2_f12_offdiag_Inputs oin{};
      oin.exchange = exchange_ri.data();
      oin.fit_i = state.fit_by_occ[i].data();
      oin.fit_j = state.fit_by_occ[j].data();
      oin.fock = fock_ri.data();
      oin.metric_double_commutator = state.metric_double_commutator.data();
      oin.metric_f12 = state.metric_f12.data();
      oin.metric_f12_over_coulomb = state.metric_f12_over_coulomb.data();
      oin.metric_f12_squared = state.metric_f12_squared.data();
      oin.raw_coulomb_j = state.raw_coulomb_by_occ[j].data();
      oin.raw_double_commutator_i = state.raw_double_commutator_by_occ[i].data();
      oin.raw_double_commutator_j = state.raw_double_commutator_by_occ[j].data();
      oin.raw_f12_i = state.raw_f12_by_occ[i].data();
      oin.raw_f12_j = state.raw_f12_by_occ[j].data();
      oin.raw_f12_over_coulomb_i = state.raw_f12_over_coulomb_by_occ[i].data();
      oin.raw_f12_over_coulomb_j = state.raw_f12_over_coulomb_by_occ[j].data();
      oin.raw_f12_squared_i = state.raw_f12_squared_by_occ[i].data();
      oin.raw_f12_squared_j = state.raw_f12_squared_by_occ[j].data();
      oin.select_i = select_i.data();
      oin.select_j = select_j.data();

      const auto oout =
          pair_aot::run_mp2_f12_offdiag_cpu(n_occ, n_vir, n_cabs, n_aux, oin, pair_arena.data(),
                                            pair_arena.size(), &dispatch_ccsd_gemm);
      const double e_f12_ij = oout.pair_energy[0];
      mp2_f12_energy += e_f12_ij;
      e_f12_occ[i] += 0.5 * e_f12_ij;
      e_f12_occ[j] += 0.5 * e_f12_ij;
      total_work += pair_aot::mp2_f12_offdiag_contraction_work(n_occ, n_vir, n_cabs, n_aux);

      double e_mp2_ij = 0.0;
      double mp2_c_couple_ij = 0.0;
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
        }
      }
      mp2_energy += e_mp2_ij;
      e_mp2_occ[i] += 0.5 * e_mp2_ij;
      e_mp2_occ[j] += 0.5 * e_mp2_ij;
      f12_uncoupled_energy += (e_f12_ij - mp2_c_couple_ij);

      if (options.enable_f12) {
        const auto v_ij = build_projected_v_pair(i, j);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double val = 0.375 * v_ij[a * n_vir + b] + 0.125 * v_ij[b * n_vir + a];
            v_sp[(i * n_occ + j) * vv + a * n_vir + b] = val;
            v_sp[(j * n_occ + i) * vv + b * n_vir + a] = val;
          }
        }
      }
    }
  }

  // 5. Solve closed-shell T1-dressed DF-RCCSD / DF-CCSD-F12b amplitudes with Pulay DIIS.
  //    Effective correlation-DF core Hamiltonian h_eff_mo = diag(eps) - (2 J_corr(D) - K_corr(D))
  //    guarantees exact canonical f_t = diag(eps) at t1 = 0 even with separate JK/corr DF bases.
  std::vector<double> h_eff_mo(n_mo * n_mo, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    h_eff_mo[i * n_mo + i] = eps_occ[i];
  }
  for (std::size_t a = 0; a < n_vir; ++a) {
    h_eff_mo[(n_occ + a) * n_mo + (n_occ + a)] = eps_vir[a];
  }
  {
    std::vector<double> tmp_k(n_mo * n_mo, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* bp = b_mo.data() + p * n_mo * n_mo;
      double tr_oo = 0.0;
      for (std::size_t k = 0; k < n_occ; ++k) {
        tr_oo += bp[k * n_mo + k];
      }
      for (std::size_t pq = 0; pq < n_mo * n_mo; ++pq) {
        h_eff_mo[pq] -= 2.0 * tr_oo * bp[pq];
      }
      // +K_corr(D)[p, q] = sum_k B[P, p, k] * B[P, k, q].
      for (std::size_t r = 0; r < n_mo; ++r) {
        for (std::size_t s = 0; s < n_mo; ++s) {
          double acc = 0.0;
          for (std::size_t k = 0; k < n_occ; ++k) {
            acc += bp[r * n_mo + k] * bp[k * n_mo + s];
          }
          h_eff_mo[r * n_mo + s] += acc;
        }
      }
    }
  }

  // Bare canonical (ia|jb) [n_occ, n_vir, n_occ, n_vir] for energy evaluation and MP2 guess.
  const std::size_t ov = n_occ * n_vir;
  std::vector<double> b_ov(n_aux * ov, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* bp = b_mo.data() + p * n_mo * n_mo;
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

  // Pre-allocate ladder AOT arena for bounded auxiliary chunks (ZERO O(V^4) ERI tensor!).
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_aot;
  const std::size_t max_aux_slice = std::min(options.ladder_aux_tile, n_aux);
  std::vector<double> ladder_arena(
      ladder_aot::ucc_df_ladder_primal_arena_elements(n_occ, n_occ, n_vir, n_vir, max_aux_slice),
      0.0);
  const std::vector<double> zero_tau_ss(oo * vv, 0.0);

  constexpr std::size_t kMaxDiis = 8;
  std::vector<std::vector<double>> diis_vecs;
  std::vector<std::vector<double>> diis_errs;

  double prev_cc_e = std::numeric_limits<double>::quiet_NaN();
  double final_res_norm = 0.0;
  std::size_t iters_done = 0;
  bool converged = false;

  std::vector<double> l_bra(n_mo * n_mo, 0.0);
  std::vector<double> l_ket(n_mo * n_mo, 0.0);
  std::vector<double> b_t(n_aux * n_mo * n_mo, 0.0);
  std::vector<double> tmp_mo(n_mo * n_mo, 0.0);
  std::vector<double> f_t(n_mo * n_mo, 0.0);

  for (std::size_t iter = 1; iter <= options.max_iterations; ++iter) {
    // Build T1-dressing matrices L_bra = I - T1_ov and L_ket = I + T1_vo.
    std::fill(l_bra.begin(), l_bra.end(), 0.0);
    std::fill(l_ket.begin(), l_ket.end(), 0.0);
    for (std::size_t p = 0; p < n_mo; ++p) {
      l_bra[p * n_mo + p] = 1.0;
      l_ket[p * n_mo + p] = 1.0;
    }
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        l_bra[i * n_mo + (n_occ + a)] = -t1[i * n_vir + a];
        l_ket[(n_occ + a) * n_mo + i] = t1[i * n_vir + a];
      }
    }

    // Dress 3-index DF tensor B_t[P] = L_bra^T * B_mo[P] * L_ket and dressed Fock f_t.
    tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, h_eff_mo.data(), l_ket.data(), tmp_mo.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, l_bra.data(), tmp_mo.data(), f_t.data(), 1.0, 0.0,
                     plan);
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* bp = b_mo.data() + p * n_mo * n_mo;
      double* btp = b_t.data() + p * n_mo * n_mo;
      tensor::cpu_gemm('N', 'N', n_mo, n_mo, n_mo, bp, l_ket.data(), tmp_mo.data(), 1.0, 0.0, plan);
      tensor::cpu_gemm('T', 'N', n_mo, n_mo, n_mo, l_bra.data(), tmp_mo.data(), btp, 1.0, 0.0,
                       plan);
      double tr_oo = 0.0;
      for (std::size_t k = 0; k < n_occ; ++k) {
        tr_oo += btp[k * n_mo + k];
      }
      for (std::size_t pq = 0; pq < n_mo * n_mo; ++pq) {
        f_t[pq] += 2.0 * tr_oo * btp[pq];
      }
      for (std::size_t r = 0; r < n_mo; ++r) {
        for (std::size_t s = 0; s < n_mo; ++s) {
          double acc = 0.0;
          for (std::size_t k = 0; k < n_occ; ++k) {
            acc += btp[r * n_mo + k] * btp[k * n_mo + s];
          }
          f_t[r * n_mo + s] -= acc;
        }
      }
    }

    // Extract dressed 3-index slices (oo, ov, vo, vv) for GEMM assembly of all <=3-virtual blocks.
    std::vector<double> bt_oo(n_aux * oo, 0.0);
    std::vector<double> bt_ov(n_aux * ov, 0.0);
    std::vector<double> bt_vo(n_aux * ov, 0.0);
    std::vector<double> bt_vv(n_aux * vv, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* btp = b_t.data() + p * n_mo * n_mo;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          bt_oo[(p * n_occ + i) * n_occ + j] = btp[i * n_mo + j];
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          bt_ov[(p * n_occ + i) * n_vir + a] = btp[i * n_mo + (n_occ + a)];
          bt_vo[(p * n_vir + a) * n_occ + i] = btp[(n_occ + a) * n_mo + i];
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          bt_vv[(p * n_vir + a) * n_vir + b] = btp[(n_occ + a) * n_mo + (n_occ + b)];
        }
      }
    }

    // Assemble <=3-virtual dressed integral blocks via BLAS GEMMs (ZERO O(V^4) block!).
    std::vector<double> g_ovov(ov * ov, 0.0);
    std::vector<double> g_vovo(ov * ov, 0.0);
    std::vector<double> g_voov(ov * ov, 0.0);
    std::vector<double> g_vvoo(vv * oo, 0.0);
    std::vector<double> g_oooo(oo * oo, 0.0);
    std::vector<double> g_ooov(oo * ov, 0.0);
    std::vector<double> g_vvov(vv * ov, 0.0);
    tensor::cpu_gemm('T', 'N', ov, ov, n_aux, bt_ov.data(), bt_ov.data(), g_ovov.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', ov, ov, n_aux, bt_vo.data(), bt_vo.data(), g_vovo.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', ov, ov, n_aux, bt_vo.data(), bt_ov.data(), g_voov.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', vv, oo, n_aux, bt_vv.data(), bt_oo.data(), g_vvoo.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', oo, oo, n_aux, bt_oo.data(), bt_oo.data(), g_oooo.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', oo, ov, n_aux, bt_oo.data(), bt_ov.data(), g_ooov.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', vv, ov, n_aux, bt_vv.data(), bt_ov.data(), g_vvov.data(), 1.0, 0.0,
                     plan);

    // Spin-adapted u2[i, j, a, b] = 2 t2[i, j, a, b] - t2[i, j, b, a].
    std::vector<double> u2(oo * vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            u2[(i * n_occ + j) * vv + a * n_vir + b] =
                2.0 * t2[(i * n_occ + j) * vv + a * n_vir + b] -
                t2[(i * n_occ + j) * vv + b * n_vir + a];
          }
        }
      }
    }

    // 1. Exact T1-dressed singles residual R1[i, a].
    std::vector<double> r1(ov, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        double val = f_t[(n_occ + a) * n_mo + i];
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            val += f_t[j * n_mo + (n_occ + b)] * u2[(i * n_occ + j) * vv + a * n_vir + b];
            for (std::size_t c = 0; c < n_vir; ++c) {
              val += g_vvov[(a * n_vir + b) * ov + (j * n_vir + c)] *
                     u2[(i * n_occ + j) * vv + b * n_vir + c];
            }
            for (std::size_t k = 0; k < n_occ; ++k) {
              val -= g_ooov[(k * n_occ + i) * ov + (j * n_vir + b)] *
                     u2[(k * n_occ + j) * vv + a * n_vir + b];
            }
          }
        }
        r1[i * n_vir + a] = val;
      }
    }

    // 2. Exact T1-dressed doubles intermediates: F_vv, F_oo, W_oooo, W1, W2.
    std::vector<double> f_vv(vv, 0.0);
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t c = 0; c < n_vir; ++c) {
        double val = f_t[(n_occ + a) * n_mo + (n_occ + c)];
        for (std::size_t k = 0; k < n_occ; ++k) {
          for (std::size_t l = 0; l < n_occ; ++l) {
            for (std::size_t d = 0; d < n_vir; ++d) {
              val -= g_ovov[(k * n_vir + c) * ov + (l * n_vir + d)] *
                     u2[(k * n_occ + l) * vv + a * n_vir + d];
            }
          }
        }
        f_vv[a * n_vir + c] = val;
      }
    }
    std::vector<double> f_oo(oo, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t i = 0; i < n_occ; ++i) {
        double val = f_t[k * n_mo + i];
        for (std::size_t l = 0; l < n_occ; ++l) {
          for (std::size_t c = 0; c < n_vir; ++c) {
            for (std::size_t d = 0; d < n_vir; ++d) {
              val += g_ovov[(k * n_vir + c) * ov + (l * n_vir + d)] *
                     u2[(i * n_occ + l) * vv + c * n_vir + d];
            }
          }
        }
        f_oo[k * n_occ + i] = val;
      }
    }
    std::vector<double> w_oooo(oo * oo, 0.0);
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t l = 0; l < n_occ; ++l) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          for (std::size_t j = 0; j < n_occ; ++j) {
            double val = g_oooo[(k * n_occ + i) * oo + (l * n_occ + j)];
            for (std::size_t c = 0; c < n_vir; ++c) {
              for (std::size_t d = 0; d < n_vir; ++d) {
                val += g_ovov[(k * n_vir + c) * ov + (l * n_vir + d)] *
                       t2[(i * n_occ + j) * vv + c * n_vir + d];
              }
            }
            w_oooo[(k * n_occ + l) * oo + (i * n_occ + j)] = val;
          }
        }
      }
    }
    std::vector<double> w1(ov * ov, 0.0);  // [k, b, c, j]
    std::vector<double> w2(ov * ov, 0.0);  // [k, b, c, j]
    for (std::size_t k = 0; k < n_occ; ++k) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        for (std::size_t c = 0; c < n_vir; ++c) {
          for (std::size_t j = 0; j < n_occ; ++j) {
            double v1 = g_voov[(b * n_occ + j) * ov + (k * n_vir + c)];
            double v2 = g_vvoo[(b * n_vir + c) * oo + (k * n_occ + j)];
            for (std::size_t l = 0; l < n_occ; ++l) {
              for (std::size_t d = 0; d < n_vir; ++d) {
                const double g_kcld = g_ovov[(k * n_vir + c) * ov + (l * n_vir + d)];
                const double g_kdlc = g_ovov[(k * n_vir + d) * ov + (l * n_vir + c)];
                v1 += 0.5 * (2.0 * g_kcld - g_kdlc) * t2[(j * n_occ + l) * vv + b * n_vir + d] -
                      0.5 * g_kcld * t2[(l * n_occ + j) * vv + b * n_vir + d];
                v2 -= 0.5 * g_kdlc * t2[(l * n_occ + j) * vv + b * n_vir + d];
              }
            }
            const std::size_t idx = ((k * n_vir + b) * n_vir + c) * n_occ + j;
            w1[idx] = v1;
            w2[idx] = v2;
          }
        }
      }
    }

    // 3. Particle-particle 4-virtual ladder via build-time AOT ucc_df_ladder_primal
    //    streamed in bounded auxiliary chunks (ZERO O(V^4) ERI tensor allocation!).
    std::vector<double> r2(oo * vv, 0.0);
    for (std::size_t a0 = 0; a0 < n_aux; a0 += max_aux_slice) {
      const std::size_t slice = std::min(max_aux_slice, n_aux - a0);
      const double* bt_slice = bt_vv.data() + a0 * vv;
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
      for (std::size_t idx = 0; idx < oo * vv; ++idx) {
        r2[idx] += lout.r2ab[idx];
      }
    }

    // 4. Assemble complete T1-dressed doubles residual R2[i, j, a, b] (+ F12b C_sp coupling).
    std::vector<double> r2_half(oo * vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            double h = 0.0;
            for (std::size_t c = 0; c < n_vir; ++c) {
              h += f_vv[a * n_vir + c] * t2[(i * n_occ + j) * vv + c * n_vir + b];
            }
            for (std::size_t k = 0; k < n_occ; ++k) {
              h -= f_oo[k * n_occ + i] * t2[(k * n_occ + j) * vv + a * n_vir + b];
            }
            for (std::size_t k = 0; k < n_occ; ++k) {
              for (std::size_t c = 0; c < n_vir; ++c) {
                const std::size_t w_kbcj = ((k * n_vir + b) * n_vir + c) * n_occ + j;
                const std::size_t w_kbci = ((k * n_vir + b) * n_vir + c) * n_occ + i;
                h += w1[w_kbcj] * u2[(i * n_occ + k) * vv + a * n_vir + c];
                h -= w2[w_kbcj] * t2[(i * n_occ + k) * vv + a * n_vir + c];
                h -= w2[w_kbci] * t2[(k * n_occ + j) * vv + a * n_vir + c];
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
                oooo_acc += w_oooo[(k * n_occ + l) * oo + (i * n_occ + j)] *
                            t2[(k * n_occ + l) * vv + a * n_vir + b];
              }
            }
            r2[ijab] += g_vovo[(a * n_occ + i) * ov + (b * n_occ + j)] + oooo_acc + r2_half[ijab] +
                        r2_half[jiba] + (options.enable_f12 ? c_sp[ijab] : 0.0);
          }
        }
      }
    }

    // Compute residual norm and correlation energy on the CURRENT (t1, t2) amplitudes before
    // applying the Jacobi/DIIS step, so final_res_norm always corresponds to the exact amplitudes
    // used for the returned correlation and triples energies.
    double res_sq = 0.0;
    for (double r : r1) {
      res_sq += r * r;
    }
    for (double r : r2) {
      res_sq += r * r;
    }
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

    if (final_res_norm < options.amplitude_tolerance && delta_e < options.energy_tolerance) {
      converged = true;
      break;
    }

    // Jacobi amplitude step + Pulay DIIS acceleration for the next iteration.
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
          for (std::size_t k = 0; k < step.size(); ++k) {
            dot += diis_errs[p][k] * diis_errs[q][k];
          }
          bmat[p * dim + q] = dot;
          bmat[q * dim + p] = dot;
        }
        max_diag = std::max(max_diag, std::abs(bmat[p * dim + p]));
      }
      const double scale = max_diag > 1.0e-30 ? (1.0 / max_diag) : 1.0;
      for (std::size_t p = 0; p < m; ++p) {
        for (std::size_t q = 0; q < m; ++q) {
          bmat[p * dim + q] *= scale;
        }
        bmat[p * dim + m] = -1.0;
        bmat[m * dim + p] = -1.0;
      }
      rhs[m] = -1.0;
      if (solve_linear_system(bmat, rhs, dim)) {
        std::fill(t1.begin(), t1.end(), 0.0);
        std::fill(t2.begin(), t2.end(), 0.0);
        for (std::size_t p = 0; p < m; ++p) {
          const double w = rhs[p];
          for (std::size_t k = 0; k < ov; ++k) {
            t1[k] += w * diis_vecs[p][k];
          }
          for (std::size_t k = 0; k < oo * vv; ++k) {
            t2[k] += w * diis_vecs[p][ov + k];
          }
        }
      }
    }
  }
  if (!converged) {
    throw std::runtime_error("closed-shell DF-CCSD-F12b failed to converge within max_iterations");
  }

  // 6. Final CCSD-F12b correlation energy and exact delta = E(CCSD-F12b) - E(MP2-F12).
  double e_cc_conv = 0.0;
  double e_c_couple = 0.0;
  double e_v_couple = 0.0;
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          const std::size_t ijab = (i * n_occ + j) * vv + a * n_vir + b;
          const std::size_t ijba = (i * n_occ + j) * vv + b * n_vir + a;
          const double tau_ab = t2[ijab] + t1[i * n_vir + a] * t1[j * n_vir + b];
          const double tau_ba = t2[ijba] + t1[i * n_vir + b] * t1[j * n_vir + a];
          const double l_tau = 2.0 * tau_ab - tau_ba;
          e_cc_conv += l_tau * bare_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
          if (options.enable_f12) {
            e_c_couple += 2.0 * l_tau * c_sp[ijab];
            e_v_couple += l_tau * v_sp[ijab];
          }
        }
      }
    }
  }
  const double e_cc_f12b =
      options.enable_f12 ? (e_cc_conv + f12_uncoupled_energy + e_c_couple + e_v_couple) : e_cc_conv;
  const double e_mp2_ref = options.enable_f12 ? (mp2_energy + mp2_f12_energy) : mp2_energy;

  // 7. Optional perturbative triples: ConventionalT, TPlus, or KohnTf12EnergyOnly (#3202).
  double e_t_conv = 0.0;
  double e_triples = 0.0;
  if (options.triples_model != F12TriplesModel::None) {
    // Assemble canonical v_vvvo [a, b, c, i] = (ab|ci) and v_ooov [i, j, k, a] = (ij|ka) from b_mo.
    std::vector<double> b_oo(n_aux * oo, 0.0);
    std::vector<double> b_vv(n_aux * vv, 0.0);
    for (std::size_t p = 0; p < n_aux; ++p) {
      const double* bp = b_mo.data() + p * n_mo * n_mo;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          b_oo[(p * n_occ + i) * n_occ + j] = bp[i * n_mo + j];
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          b_vv[(p * n_vir + a) * n_vir + b] = bp[(n_occ + a) * n_mo + (n_occ + b)];
        }
      }
    }
    std::vector<double> v_vvvo_raw(vv * ov, 0.0);  // [(a,b), (i,c)]
    std::vector<double> v_ooov_raw(oo * ov, 0.0);  // [(i,j), (k,a)]
    tensor::cpu_gemm('T', 'N', vv, ov, n_aux, b_vv.data(), b_ov.data(), v_vvvo_raw.data(), 1.0, 0.0,
                     plan);
    tensor::cpu_gemm('T', 'N', oo, ov, n_aux, b_oo.data(), b_ov.data(), v_ooov_raw.data(), 1.0, 0.0,
                     plan);
    std::vector<double> v_vvvo(vv * n_vir * n_occ, 0.0);
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        for (std::size_t c = 0; c < n_vir; ++c) {
          for (std::size_t i = 0; i < n_occ; ++i) {
            v_vvvo[((a * n_vir + b) * n_vir + c) * n_occ + i] =
                v_vvvo_raw[(a * n_vir + b) * ov + (i * n_vir + c)];
          }
        }
      }
    }

    if (options.triples_model == F12TriplesModel::KohnTf12EnergyOnly) {
      // Build virtual-CABS coupling f_virt_cabs [n_occ, n_vir, n_vir, n_cabs] and SP-projected
      // geminal amplitudes c_tilde [n_occ, n_occ, n_cabs, n_vir] in the shared RI frame.
      std::vector<double> f_virt_cabs(n_occ * vv * n_cabs, 0.0);
      std::vector<double> c_tilde(oo * n_cabs * n_vir, 0.0);
      if (options.enable_f12 && n_cabs > 0) {
        for (std::size_t i = 0; i < n_occ; ++i) {
          // (b x | a i) = sum_P fit_i[P, a] * raw_coul_vc[P, b, x]; reuse robust DF on OBS/CABS:
          // Here we evaluate f_virt_cabs[i, a, b, x] = <a b | f12 | i x>? No, in Köhn (T)-F12
          // delta W_{ijk}^{abc} = P sum_x (a b | x i) c_tilde[j, k, x, c] where (a b | x i) is
          // the Coulomb integral (b x | a i) = sum_P raw_coul_obs[P, a, b] * fit_i[P, x]!
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t x = 0; x < n_cabs; ++x) {
                double acc = 0.0;
                for (std::size_t p = 0; p < n_aux; ++p) {
                  acc += raw_coul_obs[(p * n_mo + (n_occ + a)) * n_mo + (n_occ + b)] *
                         state.fit_by_occ[i][p * n_ri + (n_mo + x)];
                }
                f_virt_cabs[((i * n_vir + a) * n_vir + b) * n_cabs + x] = acc;
              }
            }
          }
          for (std::size_t j = 0; j < n_occ; ++j) {
            const auto f_xv = build_robust_df_pair_matrix(
                n_aux, n_ri, n_cabs, n_mo, n_vir, n_occ, state.fit_by_occ[i], state.fit_by_occ[j],
                state.raw_f12_by_occ[i], state.raw_f12_by_occ[j], state.metric_f12, plan);
            const auto f_vx = build_robust_df_pair_matrix(
                n_aux, n_ri, n_vir, n_occ, n_cabs, n_mo, state.fit_by_occ[i], state.fit_by_occ[j],
                state.raw_f12_by_occ[i], state.raw_f12_by_occ[j], state.metric_f12, plan);
            for (std::size_t x = 0; x < n_cabs; ++x) {
              for (std::size_t a = 0; a < n_vir; ++a) {
                const double val =
                    (i == j) ? (0.5 * f_xv[x * n_vir + a])
                             : (0.375 * f_xv[x * n_vir + a] + 0.125 * f_vx[a * n_cabs + x]);
                c_tilde[((i * n_occ + j) * n_cabs + x) * n_vir + a] = val;
              }
            }
          }
        }
      }
      const auto kohn = compute_kohn_tf12_energy_cpu(
          n_occ, n_vir, options.enable_f12 ? n_cabs : 0, eps_occ, eps_vir, eps_cabs, t1, t2,
          bare_ovov, v_vvvo, v_ooov_raw, f_virt_cabs, c_tilde, {}, {}, true, false, plan);
      e_t_conv = kohn.conventional_triples_energy;
      e_triples = kohn.total_tf12_energy;
      total_work += kohn.contraction_work;
    } else if (options.triples_model == F12TriplesModel::ConventionalT) {
      const auto kohn =
          compute_kohn_tf12_energy_cpu(n_occ, n_vir, 0, eps_occ, eps_vir, {}, t1, t2, bare_ovov,
                                       v_vvvo, v_ooov_raw, {}, {}, {}, {}, true, false, plan);
      e_t_conv = kohn.conventional_triples_energy;
      e_triples = e_t_conv;
    } else if (options.triples_model == F12TriplesModel::TPlus) {
      // Evaluate exact per-occupied-orbital (T) decomposition for scale-invariant AOT (T+).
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
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          for (std::size_t k = 0; k < n_occ; ++k) {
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
                for (std::size_t c = 0; c < n_vir; ++c) {
                  const std::size_t idx = (a * n_vir + b) * n_vir + c;
                  const double disc =
                      bare_ovov[(i * n_vir + a) * ov + (j * n_vir + b)] * t1[k * n_vir + c] +
                      bare_ovov[(i * n_vir + a) * ov + (k * n_vir + c)] * t1[j * n_vir + b] +
                      bare_ovov[(j * n_vir + b) * ov + (k * n_vir + c)] * t1[i * n_vir + a];
                  v_conv[idx] = w_conv[idx] + disc;
                }
              }
            }
            const double e_ijk = eps_occ[i] + eps_occ[j] + eps_occ[k];
            double e_triple = 0.0;
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                for (std::size_t c = 0; c < n_vir; ++c) {
                  const double denom = e_ijk - eps_vir[a] - eps_vir[b] - eps_vir[c];
                  const std::size_t abc = (a * n_vir + b) * n_vir + c;
                  const std::size_t bca = (b * n_vir + c) * n_vir + a;
                  const std::size_t cab = (c * n_vir + a) * n_vir + b;
                  const std::size_t cba = (c * n_vir + b) * n_vir + a;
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
      const auto tplus = compute_tplus_correction_cpu(e_mp2_occ, e_f12_occ, e_t_occ);
      e_triples = tplus.energy;
      total_work += tplus.contraction_work;
    }
  }

  // Zero-iteration multireference amplitude diagnostics from converged (t1, t2) (#3528).
  // Lee-Taylor T1 for closed-shell RHF: ||T1_spinorb||_F / sqrt(2*n_occ) = ||t1||_F / sqrt(n_occ).
  // Janssen-Nielsen D1: largest singular value sigma_max(t1) = sqrt(lambda_max(t1 t1^T)).
  double t1_sq_sum = 0.0;
  double max_abs_t1 = 0.0;
  for (double v : t1) {
    t1_sq_sum += v * v;
    max_abs_t1 = std::max(max_abs_t1, std::abs(v));
  }
  double max_abs_t2 = 0.0;
  for (double v : t2) {
    max_abs_t2 = std::max(max_abs_t2, std::abs(v));
  }
  const double t1_diag = (n_occ > 0) ? std::sqrt(t1_sq_sum / static_cast<double>(n_occ)) : 0.0;
  double d1_diag = 0.0;
  if (n_occ > 0 && n_vir > 0) {
    std::vector<double> t1_gram(n_occ * n_occ, 0.0);
    tensor::cpu_gemm('N', 'T', n_occ, n_occ, n_vir, t1.data(), t1.data(), t1_gram.data(), 1.0, 0.0,
                     plan);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = i + 1; j < n_occ; ++j) {
        const double sym = 0.5 * (t1_gram[i * n_occ + j] + t1_gram[j * n_occ + i]);
        t1_gram[i * n_occ + j] = sym;
        t1_gram[j * n_occ + i] = sym;
      }
    }
    const auto eig_t1 = tensor::cpu_symmetric_eigen(std::move(t1_gram), n_occ, plan);
    if (!eig_t1.values.empty()) {
      d1_diag = std::sqrt(std::max(0.0, eig_t1.values.back()));
    }
  }

  MolecularDfCcsdF12Result res;
  res.hf_energy = state.hf_energy;
  res.cabs_singles_energy = options.enable_f12 ? cabs.energy : 0.0;
  res.mp2_ordinary_energy = mp2_energy;
  res.mp2_f12_correction_energy = options.enable_f12 ? mp2_f12_energy : 0.0;
  res.ccsd_conventional_corr_energy = e_cc_conv;
  res.ccsd_f12b_corr_energy = e_cc_f12b;
  res.delta_ccsd_f12b_energy = e_cc_f12b - e_mp2_ref;
  res.conventional_triples_energy = e_t_conv;
  res.triples_energy = e_triples;
  res.total_energy =
      res.hf_energy + res.cabs_singles_energy + res.ccsd_f12b_corr_energy + res.triples_energy;
  res.n_occ = n_occ;
  res.n_vir = n_vir;
  res.n_cabs = n_cabs;
  res.n_aux = n_aux;
  res.n_obs_ao = state.n_obs_ao;
  res.ccsd_iterations = iters_done;
  res.final_residual_norm = final_res_norm;
  res.contraction_work = total_work;
  res.mo_coefficients_obs = state.mo_coefficients_obs;
  res.obs_overlap = state.obs_overlap;
  res.homo_energy = state.homo_energy;
  res.lumo_energy = state.lumo_energy;
  res.t1_diagnostic = t1_diag;
  res.d1_diagnostic = d1_diag;
  res.max_abs_t1 = max_abs_t1;
  res.max_abs_t2 = max_abs_t2;
  return res;
}

}  // namespace generativeqc::f12
