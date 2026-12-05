#include "posthf/smooth_dlpno_triples.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

#include "f12/generated_smooth_local_triples_cpu.hpp"
#include "posthf/smooth_dlpno_internal.hpp"

namespace generativeqc::local_cc {
namespace {

using namespace detail;

// Apply full S_3 simultaneous permutation sum P_6 over ((i,a), (j,b), (k,c)).
// Because S_3 is closed under inversion, P_6 is exactly self-adjoint (P_6^T = P_6).
std::vector<double> apply_p6_sym(const std::vector<double>& src, std::size_t n_occ,
                                 std::size_t n_vir) {
  const std::size_t oo = n_occ * n_occ;
  const std::size_t vv = n_vir * n_vir;
  const std::size_t vvv = vv * n_vir;
  std::vector<double> dst(oo * n_occ * vvv, 0.0);
  auto idx = [&](std::size_t i, std::size_t j, std::size_t k, std::size_t a, std::size_t b,
                 std::size_t c) {
    return ((i * n_occ + j) * n_occ + k) * vvv + (a * n_vir + b) * n_vir + c;
  };
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            for (std::size_t c = 0; c < n_vir; ++c) {
              dst[ijk * vvv + (a * n_vir + b) * n_vir + c] =
                  src[idx(i, j, k, a, b, c)] + src[idx(i, k, j, a, c, b)] +
                  src[idx(j, i, k, b, a, c)] + src[idx(j, k, i, b, c, a)] +
                  src[idx(k, i, j, c, a, b)] + src[idx(k, j, i, c, b, a)];
            }
          }
        }
      }
    }
  }
  return dst;
}

SmoothTriplesHookOutput evaluate_local_triples(const SmoothTriplesHookInput& in,
                                               const SmoothLocalTriplesOptions& opts,
                                               bool need_adjoints) {
  SmoothTriplesHookOutput out{};
  if (opts.model == SmoothTriplesModel::None) {
    return out;
  }

  const std::size_t n_atoms = in.n_atoms;
  const std::size_t n_occ = in.n_occ;
  const std::size_t n_vir = in.n_vir;
  const std::size_t naux = in.naux;
  const std::size_t n_mo = n_occ + n_vir;
  const std::size_t oo = n_occ * n_occ;
  const std::size_t ooo = oo * n_occ;
  const std::size_t ov = n_occ * n_vir;
  const std::size_t vv = n_vir * n_vir;
  const std::size_t vvv = vv * n_vir;
  const auto& plan = *in.plan;
  std::size_t& work_acc = *in.work_acc;
  const auto& d_atom = *in.d_atom;
  const auto& pair_dens = *in.pair_densities;
  const auto& w_eff = *in.w_eff;
  const auto& b_loc = *in.b_loc;
  const auto& f_loc = *in.f_loc;
  const auto& t1 = *in.t1;
  const auto& t2 = *in.t2;

  namespace t_aot = generativeqc::cc::smooth_local_triples_aot;
  const std::size_t t_arena_sz = std::max({
      t_aot::smooth_triples_apply_q_arena_elements(n_vir),
      t_aot::smooth_triples_apply_q_vjp_arena_elements(n_vir),
      t_aot::smooth_triples_spin_energy_arena_elements(n_vir),
      t_aot::smooth_triples_spin_energy_vjp_arena_elements(n_vir),
  });
  std::vector<double> t_arena(t_arena_sz, 0.0);

  // 1. Extract localized DF factors b_oo, b_ov, b_vv and form g_ovov, g_vvov, g_ooov.
  std::vector<double> b_oo(naux * oo, 0.0), b_ov(naux * ov, 0.0), b_vv(naux * vv, 0.0);
  for (std::size_t p = 0; p < naux; ++p) {
    const double* bp = b_loc.data() + p * n_mo * n_mo;
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        b_oo[(p * n_occ + i) * n_occ + j] = bp[i * n_mo + j];
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        b_ov[(p * n_occ + i) * n_vir + a] = bp[i * n_mo + (n_occ + a)];
      }
    }
    for (std::size_t a = 0; a < n_vir; ++a) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        b_vv[(p * n_vir + a) * n_vir + b] = bp[(n_occ + a) * n_mo + (n_occ + b)];
      }
    }
  }
  std::vector<double> g_ovov(ov * ov, 0.0), g_vvov(vv * ov, 0.0), g_ooov(oo * ov, 0.0);
  tensor::cpu_gemm('T', 'N', ov, ov, naux, b_ov.data(), b_ov.data(), g_ovov.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', vv, ov, naux, b_vv.data(), b_ov.data(), g_vvov.data(), 1.0, 0.0, plan);
  tensor::cpu_gemm('T', 'N', oo, ov, naux, b_oo.data(), b_ov.data(), g_ooov.data(), 1.0, 0.0, plan);

  // 2. Smooth occupied-triple screening w_trip[i, j, k] on SO(3)-invariant
  //    s_trip[ijk] = sum_A d_atom[i, A] * d_atom[j, A] * d_atom[k, A] >= 0.
  std::vector<double> s_trip(ooo, 0.0);
  std::vector<double> w_trip(ooo, 1.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        double acc = 0.0;
        for (std::size_t atom = 0; atom < n_atoms; ++atom) {
          acc +=
              d_atom[i * n_atoms + atom] * d_atom[j * n_atoms + atom] * d_atom[k * n_atoms + atom];
        }
        s_trip[ijk] = acc;
        if (opts.enable_triple_screening) {
          w_trip[ijk] = quintic_smoothstep(acc, opts.triple_lo, opts.triple_hi);
        }
        if (w_trip[ijk] > 0.0) ++out.active_triple_count;
        if (!opts.enable_triple_screening || acc >= opts.triple_hi) ++out.hard_triple_count;
      }
    }
  }

  // 3. Build triple natural orbital (TNO) density D_ijk = (D_ij + D_ik + D_jk)/3, smooth TNO
  //    filter W_tno[ijk], pair-union U_pair[ijk] = (W_eff_ij + W_eff_ik + W_eff_jk)/3, and
  //    combined symmetric triple virtual filter Q_ijk = U_pair * W_tno * U_pair.
  //    At the pure-MP2 endpoint (W_eff == 0), U_pair == 0 => Q_ijk == 0 => E_3 == 0 & F_3 == 0!
  std::vector<tensor::CpuSymmetricEigenResult> tno_eigs(ooo);
  std::vector<std::vector<double>> u_pair(ooo, std::vector<double>(vv, 0.0));
  std::vector<std::vector<double>> w_tno(ooo, std::vector<double>(vv, 0.0));
  std::vector<std::vector<double>> q_trip(ooo, std::vector<double>(vv, 0.0));
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        const std::size_t ij = i * n_occ + j;
        const std::size_t ik = i * n_occ + k;
        const std::size_t jk = j * n_occ + k;

        for (std::size_t ab = 0; ab < vv; ++ab) {
          u_pair[ijk][ab] = (w_eff[ij][ab] + w_eff[ik][ab] + w_eff[jk][ab]) / 3.0;
        }

        if (!opts.enable_tno_filter) {
          for (std::size_t a = 0; a < n_vir; ++a) w_tno[ijk][a * n_vir + a] = 1.0;
          out.hard_tno_rank_sum += n_vir;
        } else {
          std::vector<double> d_tno(vv, 0.0);
          for (std::size_t ab = 0; ab < vv; ++ab) {
            d_tno[ab] = (pair_dens[ij][ab] + pair_dens[ik][ab] + pair_dens[jk][ab]) / 3.0;
          }
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = a + 1; b < n_vir; ++b) {
              const double s = 0.5 * (d_tno[a * n_vir + b] + d_tno[b * n_vir + a]);
              d_tno[a * n_vir + b] = s;
              d_tno[b * n_vir + a] = s;
            }
          }
          tno_eigs[ijk] = tensor::cpu_symmetric_eigen(std::move(d_tno), n_vir, plan);
          std::vector<double> vw(vv, 0.0);
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t p = 0; p < n_vir; ++p) {
              const double occ_n = tno_eigs[ijk].values[p];
              const double wv = quintic_smoothstep(occ_n, opts.tno_lo, opts.tno_hi);
              vw[a * n_vir + p] = tno_eigs[ijk].vectors[a * n_vir + p] * wv;
            }
          }
          for (std::size_t p = 0; p < n_vir; ++p) {
            const double occ_n = tno_eigs[ijk].values[p];
            if (occ_n >= opts.tno_hi) ++out.hard_tno_rank_sum;
            const double wv = quintic_smoothstep(occ_n, opts.tno_lo, opts.tno_hi);
            if (wv > 1.0e-3 && wv < 1.0 - 1.0e-3) ++out.partial_tno_count;
          }
          tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, vw.data(), tno_eigs[ijk].vectors.data(),
                           w_tno[ijk].data(), 1.0, 0.0, plan);
        }

        // Q_ijk = U_pair * W_tno * U_pair^T (symmetric PSD, spectrum in [0, 1]).
        std::vector<double> tmp(vv, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, u_pair[ijk].data(), w_tno[ijk].data(),
                         tmp.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, tmp.data(), u_pair[ijk].data(),
                         q_trip[ijk].data(), 1.0, 0.0, plan);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = a + 1; b < n_vir; ++b) {
            const double s = 0.5 * (q_trip[ijk][a * n_vir + b] + q_trip[ijk][b * n_vir + a]);
            q_trip[ijk][a * n_vir + b] = s;
            q_trip[ijk][b * n_vir + a] = s;
          }
        }
      }
    }
  }

  // 4. Raw connected numerator w_raw[i,j,k,a,b,c] -> W = P_6(w_raw) and V = W + disconnected T1.
  std::vector<double> w_raw(ooo * vvv, 0.0);
  {
    // Term 1: sum_d t2[i, j, a, d] * g_vvov[b, d, k, c].
    // Repack g_vvov -> g_bd_kc [V, V, OV] as g_kc_bd [OV, V, V] for fast BLAS DGEMM!
    std::vector<double> g_kc_bd(ov * vv, 0.0);
    for (std::size_t kc = 0; kc < ov; ++kc) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        for (std::size_t d = 0; d < n_vir; ++d) {
          g_kc_bd[kc * vv + b * n_vir + d] = g_vvov[(b * n_vir + d) * ov + kc];
        }
      }
    }
    std::vector<double> tmp_ab(vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const double* t_ij = t2.data() + (i * n_occ + j) * vv;
        for (std::size_t k = 0; k < n_occ; ++k) {
          double* wr_ijk = w_raw.data() + ((i * n_occ + j) * n_occ + k) * vvv;
          for (std::size_t c = 0; c < n_vir; ++c) {
            const double* g_bd = g_kc_bd.data() + (k * n_vir + c) * vv;
            tensor::cpu_gemm('N', 'T', n_vir, n_vir, n_vir, t_ij, g_bd, tmp_ab.data(), 1.0, 0.0,
                             plan);
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                wr_ijk[(a * n_vir + b) * n_vir + c] += tmp_ab[a * n_vir + b];
              }
            }
          }
          // Term 2: -sum_l t2[i, l, a, b] * g_ooov[l, j, k, c].
          for (std::size_t l = 0; l < n_occ; ++l) {
            const double* t_il = t2.data() + (i * n_occ + l) * vv;
            for (std::size_t c = 0; c < n_vir; ++c) {
              const double g_ljkc = g_ooov[(l * n_occ + j) * ov + (k * n_vir + c)];
              for (std::size_t ab = 0; ab < vv; ++ab) {
                wr_ijk[ab * n_vir + c] -= t_il[ab] * g_ljkc;
              }
            }
          }
        }
      }
    }
  }

  const std::vector<double> w_full = apply_p6_sym(w_raw, n_occ, n_vir);
  std::vector<double> v_full = w_full;
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        double* v_ijk = v_full.data() + ((i * n_occ + j) * n_occ + k) * vvv;
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double t1_ia = t1[i * n_vir + a];
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double t1_jb = t1[j * n_vir + b];
            const double g_iajb = g_ovov[(i * n_vir + a) * ov + (j * n_vir + b)];
            for (std::size_t c = 0; c < n_vir; ++c) {
              v_ijk[(a * n_vir + b) * n_vir + c] +=
                  g_iajb * t1[k * n_vir + c] +
                  g_ovov[(i * n_vir + a) * ov + (k * n_vir + c)] * t1_jb +
                  g_ovov[(j * n_vir + b) * ov + (k * n_vir + c)] * t1_ia;
            }
          }
        }
      }
    }
  }

  // 5. Apply three-leg smooth triple filter Q_ijk via build-time AOT smooth_triples_apply_q!
  std::vector<double> w_bar(ooo * vvv, 0.0), v_bar(ooo * vvv, 0.0);
  for (std::size_t ijk = 0; ijk < ooo; ++ijk) {
    t_aot::smooth_triples_apply_q_Inputs qin_w{q_trip[ijk].data(), w_full.data() + ijk * vvv};
    const auto qw = t_aot::run_smooth_triples_apply_q_cpu(n_vir, qin_w, t_arena.data(),
                                                          t_arena.size(), &dispatch_smooth_gemm);
    work_acc += t_aot::smooth_triples_apply_q_contraction_work(n_vir);
    std::copy_n(qw.y, vvv, w_bar.data() + ijk * vvv);

    t_aot::smooth_triples_apply_q_Inputs qin_v{q_trip[ijk].data(), v_full.data() + ijk * vvv};
    const auto qv = t_aot::run_smooth_triples_apply_q_cpu(n_vir, qin_v, t_arena.data(),
                                                          t_arena.size(), &dispatch_smooth_gemm);
    work_acc += t_aot::smooth_triples_apply_q_contraction_work(n_vir);
    std::copy_n(qv.y, vvv, v_bar.data() + ijk * vvv);
  }

  // Diagonal denominators D[ijk, abc] = f_ii + f_jj + f_kk - eps_a - eps_b - eps_c < 0.
  std::vector<double> denom(ooo * vvv, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    const double fi = f_loc[i * n_mo + i];
    for (std::size_t j = 0; j < n_occ; ++j) {
      const double fj = f_loc[j * n_mo + j];
      for (std::size_t k = 0; k < n_occ; ++k) {
        const double fk = f_loc[k * n_mo + k];
        double* d_ijk = denom.data() + ((i * n_occ + j) * n_occ + k) * vvv;
        for (std::size_t a = 0; a < n_vir; ++a) {
          const double ea = f_loc[(n_occ + a) * n_mo + (n_occ + a)];
          for (std::size_t b = 0; b < n_vir; ++b) {
            const double eb = f_loc[(n_occ + b) * n_mo + (n_occ + b)];
            for (std::size_t c = 0; c < n_vir; ++c) {
              const double ec = f_loc[(n_occ + c) * n_mo + (n_occ + c)];
              d_ijk[(a * n_vir + b) * n_vir + c] = fi + fj + fk - ea - eb - ec;
            }
          }
        }
      }
    }
  }

  // 6. Solve triples amplitudes T_3: closed-form (T0) or iterative (T1) with full off-diagonal
  // f_oo!
  std::vector<double> t3(ooo * vvv, 0.0);
  for (std::size_t k = 0; k < ooo * vvv; ++k) {
    t3[k] = w_bar[k] / denom[k];
  }

  auto build_offdiag_coupling = [&](const std::vector<double>& x3) {
    std::vector<double> coup(ooo * vvv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t k = 0; k < n_occ; ++k) {
          double* dst = coup.data() + ((i * n_occ + j) * n_occ + k) * vvv;
          for (std::size_t m = 0; m < n_occ; ++m) {
            if (m != i) {
              const double fmi = f_loc[m * n_mo + i];
              if (std::abs(fmi) > 1.0e-15) {
                const double* src = x3.data() + ((m * n_occ + j) * n_occ + k) * vvv;
                for (std::size_t v = 0; v < vvv; ++v) dst[v] += fmi * src[v];
              }
            }
            if (m != j) {
              const double fmj = f_loc[m * n_mo + j];
              if (std::abs(fmj) > 1.0e-15) {
                const double* src = x3.data() + ((i * n_occ + m) * n_occ + k) * vvv;
                for (std::size_t v = 0; v < vvv; ++v) dst[v] += fmj * src[v];
              }
            }
            if (m != k) {
              const double fmk = f_loc[m * n_mo + k];
              if (std::abs(fmk) > 1.0e-15) {
                const double* src = x3.data() + ((i * n_occ + j) * n_occ + m) * vvv;
                for (std::size_t v = 0; v < vvv; ++v) dst[v] += fmk * src[v];
              }
            }
          }
        }
      }
    }
    return coup;
  };

  std::vector<double> final_t1_coupling;
  if (opts.model == SmoothTriplesModel::LocalT1) {
    constexpr std::size_t kMaxDiis = 8;
    std::vector<std::vector<double>> d_vecs, d_errs;
    std::vector<double> empty_v;
    bool ok = false;
    for (std::size_t iter = 1; iter <= opts.t1_max_iterations; ++iter) {
      final_t1_coupling = build_offdiag_coupling(t3);
      std::vector<double> res3(ooo * vvv, 0.0);
      double rsq = 0.0;
      for (std::size_t ijk = 0; ijk < ooo; ++ijk) {
        t_aot::smooth_triples_apply_q_Inputs qin{q_trip[ijk].data(),
                                                 final_t1_coupling.data() + ijk * vvv};
        const auto qout = t_aot::run_smooth_triples_apply_q_cpu(
            n_vir, qin, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
        work_acc += t_aot::smooth_triples_apply_q_contraction_work(n_vir);
        for (std::size_t v = 0; v < vvv; ++v) {
          const std::size_t pos = ijk * vvv + v;
          const double rval = w_bar[pos] - denom[pos] * t3[pos] - qout.y[v];
          res3[pos] = rval;
          rsq += rval * rval;
        }
      }
      out.triples_iterations = iter;
      if (std::sqrt(rsq / static_cast<double>(ooo * vvv)) < opts.t1_tolerance) {
        ok = true;
        break;
      }
      std::vector<double> dt(ooo * vvv, 0.0);
      for (std::size_t pos = 0; pos < ooo * vvv; ++pos) {
        dt[pos] = res3[pos] / denom[pos];
        t3[pos] += dt[pos];
      }
      if (d_vecs.size() == kMaxDiis) {
        d_vecs.erase(d_vecs.begin());
        d_errs.erase(d_errs.begin());
      }
      d_vecs.push_back(t3);
      d_errs.push_back(std::move(dt));
      extrapolate_pulay_diis(d_vecs, d_errs, t3, empty_v, ooo * vvv, 0);
    }
    if (!ok) {
      throw std::runtime_error("SmoothLocalTriples iterative (T1) failed to converge");
    }
  }

  // 7. Evaluate spin-adapted triples energy E_3 and per-active-orbital allocation T_i via AOT!
  double e3 = 0.0;
  std::vector<double> e3_per_triple(ooo, 0.0);
  out.orbital_triples_energies.assign(n_occ, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        t_aot::smooth_triples_spin_energy_Inputs ein{t3.data() + ijk * vvv,
                                                     v_bar.data() + ijk * vvv};
        const auto eout = t_aot::run_smooth_triples_spin_energy_cpu(
            n_vir, ein, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
        work_acc += t_aot::smooth_triples_spin_energy_contraction_work(n_vir);
        e3_per_triple[ijk] = eout.energy[0];
        const double contrib = w_trip[ijk] * eout.energy[0];
        e3 += contrib;
        out.orbital_triples_energies[i] += contrib / 3.0;
        out.orbital_triples_energies[j] += contrib / 3.0;
        out.orbital_triples_energies[k] += contrib / 3.0;
      }
    }
  }
  out.triples_energy = e3;

  if (!need_adjoints) {
    return out;
  }

  // =========================================================================
  // EXACT REVERSE-MODE AD OF LOCAL (T0) AND ITERATIVE (T1) TRIPLES
  // =========================================================================
  out.bar_t1.assign(ov, 0.0);
  out.bar_t2.assign(oo * vv, 0.0);
  out.bar_b_loc.assign(naux * n_mo * n_mo, 0.0);
  out.bar_f_loc.assign(n_mo * n_mo, 0.0);
  out.bar_w_eff.assign(oo * vv, 0.0);
  out.bar_d_pair.assign(oo * vv, 0.0);
  out.bar_d_atom.assign(n_occ * n_atoms, 0.0);

  // Step 7 pullback: AOT smooth_triples_spin_energy_vjp -> bar_t3_direct, bar_v_bar, bar_w_trip!
  // Supports optional per-occupied-orbital Kállay (T+) cotangent weights (c_i + c_j + c_k) / 3.
  const double* w_orb =
      (in.triples_orbital_weights != nullptr && in.triples_orbital_weights->size() == n_occ)
          ? in.triples_orbital_weights->data()
          : nullptr;
  std::vector<double> bar_t3_direct(ooo * vvv, 0.0);
  std::vector<double> bar_v_bar(ooo * vvv, 0.0);
  std::vector<double> bar_w_trip(ooo, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        const double scale_ijk = w_orb ? ((w_orb[i] + w_orb[j] + w_orb[k]) / 3.0) : 1.0;
        bar_w_trip[ijk] = scale_ijk * e3_per_triple[ijk];
        const double be = scale_ijk * w_trip[ijk];
        t_aot::smooth_triples_spin_energy_vjp_Inputs evin{&be, t3.data() + ijk * vvv,
                                                          v_bar.data() + ijk * vvv};
        const auto evout = t_aot::run_smooth_triples_spin_energy_vjp_cpu(
            n_vir, evin, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
        work_acc += t_aot::smooth_triples_spin_energy_vjp_contraction_work(n_vir);
        std::copy_n(evout.bar_t, vvv, bar_t3_direct.data() + ijk * vvv);
        std::copy_n(evout.bar_v, vvv, bar_v_bar.data() + ijk * vvv);
      }
    }
  }

  // Step 6 pullback: (T0) direct OR (T1) iterative Lambda_3 linear adjoint!
  std::vector<double> bar_w_bar(ooo * vvv, 0.0);
  std::vector<std::vector<double>> bar_q(ooo, std::vector<double>(vv, 0.0));
  if (opts.model == SmoothTriplesModel::LocalT0) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t k = 0; k < n_occ; ++k) {
          const std::size_t ijk = (i * n_occ + j) * n_occ + k;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t c = 0; c < n_vir; ++c) {
                const std::size_t pos = ijk * vvv + (a * n_vir + b) * n_vir + c;
                const double inv_d = 1.0 / denom[pos];
                const double bt = bar_t3_direct[pos];
                bar_w_bar[pos] = bt * inv_d;
                const double bar_d = -bt * t3[pos] * inv_d;
                out.bar_f_loc[i * n_mo + i] += bar_d;
                out.bar_f_loc[j * n_mo + j] += bar_d;
                out.bar_f_loc[k * n_mo + k] += bar_d;
                out.bar_f_loc[(n_occ + a) * n_mo + (n_occ + a)] -= bar_d;
                out.bar_f_loc[(n_occ + b) * n_mo + (n_occ + b)] -= bar_d;
                out.bar_f_loc[(n_occ + c) * n_mo + (n_occ + c)] -= bar_d;
              }
            }
          }
        }
      }
    }
  } else {
    // Iterative Lambda_3 for (T1):
    //   bar_t3_direct[pqr] - D[pqr] lam3[pqr]
    //     - sum_{i!=p} f_pi Phi[iqr] - sum_{j!=q} f_qj Phi[pjr] - sum_{k!=r} f_rk Phi[pqk] = 0
    // where Phi[ijk] = Q_ijk(lam3[ijk]).
    std::vector<double> lam3(ooo * vvv, 0.0);
    for (std::size_t pos = 0; pos < ooo * vvv; ++pos) {
      lam3[pos] = bar_t3_direct[pos] / denom[pos];
    }
    constexpr std::size_t kMaxDiis = 8;
    std::vector<std::vector<double>> l_vecs, l_errs;
    std::vector<double> empty_v;
    bool lam3_ok = false;
    std::vector<double> phi3(ooo * vvv, 0.0);
    for (std::size_t iter = 1; iter <= opts.t1_max_iterations; ++iter) {
      for (std::size_t ijk = 0; ijk < ooo; ++ijk) {
        t_aot::smooth_triples_apply_q_Inputs qin{q_trip[ijk].data(), lam3.data() + ijk * vvv};
        const auto qout = t_aot::run_smooth_triples_apply_q_cpu(
            n_vir, qin, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
        work_acc += t_aot::smooth_triples_apply_q_contraction_work(n_vir);
        std::copy_n(qout.y, vvv, phi3.data() + ijk * vvv);
      }
      // Since f_loc is symmetric, transpose coupling on Phi is identical to
      // build_offdiag_coupling(Phi)!
      const auto coup_t = build_offdiag_coupling(phi3);
      std::vector<double> rlam(ooo * vvv, 0.0);
      double rsq = 0.0;
      for (std::size_t pos = 0; pos < ooo * vvv; ++pos) {
        const double rv = bar_t3_direct[pos] - denom[pos] * lam3[pos] - coup_t[pos];
        rlam[pos] = rv;
        rsq += rv * rv;
      }
      out.triples_lambda_iterations = iter;
      if (std::sqrt(rsq / static_cast<double>(ooo * vvv)) < opts.t1_tolerance) {
        lam3_ok = true;
        break;
      }
      std::vector<double> dl(ooo * vvv, 0.0);
      for (std::size_t pos = 0; pos < ooo * vvv; ++pos) {
        dl[pos] = rlam[pos] / denom[pos];
        lam3[pos] += dl[pos];
      }
      if (l_vecs.size() == kMaxDiis) {
        l_vecs.erase(l_vecs.begin());
        l_errs.erase(l_errs.begin());
      }
      l_vecs.push_back(lam3);
      l_errs.push_back(std::move(dl));
      extrapolate_pulay_diis(l_vecs, l_errs, lam3, empty_v, ooo * vvv, 0);
    }
    if (!lam3_ok) {
      throw std::runtime_error("SmoothLocalTriples iterative (T1) Lambda_3 failed to converge");
    }

    // Pull back converged Lambda_3 through R^{(T1)}:
    //   bar_w_bar += lam3
    //   bar_D = -lam3 * t3
    //   -<lam3[ijk], Q_ijk(final_t1_coupling[ijk])> -> bar_Q[ijk] & bar_f_loc[m, i/j/k]!
    bar_w_bar = lam3;
    std::vector<double> neg_lam(vvv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t k = 0; k < n_occ; ++k) {
          const std::size_t ijk = (i * n_occ + j) * n_occ + k;
          for (std::size_t a = 0; a < n_vir; ++a) {
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t c = 0; c < n_vir; ++c) {
                const std::size_t pos = ijk * vvv + (a * n_vir + b) * n_vir + c;
                const double bar_d = -lam3[pos] * t3[pos];
                out.bar_f_loc[i * n_mo + i] += bar_d;
                out.bar_f_loc[j * n_mo + j] += bar_d;
                out.bar_f_loc[k * n_mo + k] += bar_d;
                out.bar_f_loc[(n_occ + a) * n_mo + (n_occ + a)] -= bar_d;
                out.bar_f_loc[(n_occ + b) * n_mo + (n_occ + b)] -= bar_d;
                out.bar_f_loc[(n_occ + c) * n_mo + (n_occ + c)] -= bar_d;
                neg_lam[(a * n_vir + b) * n_vir + c] = -lam3[pos];
              }
            }
          }
          t_aot::smooth_triples_apply_q_vjp_Inputs qvin{neg_lam.data(), q_trip[ijk].data(),
                                                        final_t1_coupling.data() + ijk * vvv};
          const auto qvout = t_aot::run_smooth_triples_apply_q_vjp_cpu(
              n_vir, qvin, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
          work_acc += t_aot::smooth_triples_apply_q_vjp_contraction_work(n_vir);
          for (std::size_t ab = 0; ab < vv; ++ab) bar_q[ijk][ab] += qvout.bar_q[ab];
          // bar_x[v] multiplies final_t1_coupling[ijk, v] = sum f_mi t3[mjk] + ...
          for (std::size_t m = 0; m < n_occ; ++m) {
            if (m != i) {
              const double* src = t3.data() + ((m * n_occ + j) * n_occ + k) * vvv;
              double dot = 0.0;
              for (std::size_t v = 0; v < vvv; ++v) dot += qvout.bar_x[v] * src[v];
              out.bar_f_loc[m * n_mo + i] += dot;
            }
            if (m != j) {
              const double* src = t3.data() + ((i * n_occ + m) * n_occ + k) * vvv;
              double dot = 0.0;
              for (std::size_t v = 0; v < vvv; ++v) dot += qvout.bar_x[v] * src[v];
              out.bar_f_loc[m * n_mo + j] += dot;
            }
            if (m != k) {
              const double* src = t3.data() + ((i * n_occ + j) * n_occ + m) * vvv;
              double dot = 0.0;
              for (std::size_t v = 0; v < vvv; ++v) dot += qvout.bar_x[v] * src[v];
              out.bar_f_loc[m * n_mo + k] += dot;
            }
          }
        }
      }
    }
  }

  // Step 5 pullback: AOT smooth_triples_apply_q_vjp for w_bar = Q(w_full) and v_bar = Q(v_full)!
  std::vector<double> bar_w_full(ooo * vvv, 0.0), bar_v_full(ooo * vvv, 0.0);
  for (std::size_t ijk = 0; ijk < ooo; ++ijk) {
    t_aot::smooth_triples_apply_q_vjp_Inputs qvin_w{bar_w_bar.data() + ijk * vvv,
                                                    q_trip[ijk].data(), w_full.data() + ijk * vvv};
    const auto qvw = t_aot::run_smooth_triples_apply_q_vjp_cpu(
        n_vir, qvin_w, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
    work_acc += t_aot::smooth_triples_apply_q_vjp_contraction_work(n_vir);
    for (std::size_t ab = 0; ab < vv; ++ab) bar_q[ijk][ab] += qvw.bar_q[ab];
    std::copy_n(qvw.bar_x, vvv, bar_w_full.data() + ijk * vvv);

    t_aot::smooth_triples_apply_q_vjp_Inputs qvin_v{bar_v_bar.data() + ijk * vvv,
                                                    q_trip[ijk].data(), v_full.data() + ijk * vvv};
    const auto qvv = t_aot::run_smooth_triples_apply_q_vjp_cpu(
        n_vir, qvin_v, t_arena.data(), t_arena.size(), &dispatch_smooth_gemm);
    work_acc += t_aot::smooth_triples_apply_q_vjp_contraction_work(n_vir);
    for (std::size_t ab = 0; ab < vv; ++ab) bar_q[ijk][ab] += qvv.bar_q[ab];
    std::copy_n(qvv.bar_x, vvv, bar_v_full.data() + ijk * vvv);
  }

  // Step 4 pullback: V = W + disconnected T1 -> W = P_6(w_raw) -> (bar_t1, bar_t2, bar_g_*)!
  std::vector<double> bar_g_ovov(ov * ov, 0.0), bar_g_vvov(vv * ov, 0.0), bar_g_ooov(oo * ov, 0.0);
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        const double* bv = bar_v_full.data() + ijk * vvv;
        double* bw = bar_w_full.data() + ijk * vvv;
        for (std::size_t a = 0; a < n_vir; ++a) {
          const std::size_t ia = i * n_vir + a;
          for (std::size_t b = 0; b < n_vir; ++b) {
            const std::size_t jb = j * n_vir + b;
            const double g_iajb = g_ovov[ia * ov + jb];
            for (std::size_t c = 0; c < n_vir; ++c) {
              const std::size_t kc = k * n_vir + c;
              const double bv_val = bv[(a * n_vir + b) * n_vir + c];
              bw[(a * n_vir + b) * n_vir + c] += bv_val;
              out.bar_t1[kc] += bv_val * g_iajb;
              bar_g_ovov[ia * ov + jb] += bv_val * t1[kc];
              out.bar_t1[jb] += bv_val * g_ovov[ia * ov + kc];
              bar_g_ovov[ia * ov + kc] += bv_val * t1[jb];
              out.bar_t1[ia] += bv_val * g_ovov[jb * ov + kc];
              bar_g_ovov[jb * ov + kc] += bv_val * t1[ia];
            }
          }
        }
      }
    }
  }

  const std::vector<double> bar_w_raw = apply_p6_sym(bar_w_full, n_occ, n_vir);
  {
    std::vector<double> g_kc_bd(ov * vv, 0.0);
    for (std::size_t kc = 0; kc < ov; ++kc) {
      for (std::size_t b = 0; b < n_vir; ++b) {
        for (std::size_t d = 0; d < n_vir; ++d) {
          g_kc_bd[kc * vv + b * n_vir + d] = g_vvov[(b * n_vir + d) * ov + kc];
        }
      }
    }
    std::vector<double> bwr_ab(vv, 0.0), bg_bd(vv, 0.0);
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        const double* t_ij = t2.data() + (i * n_occ + j) * vv;
        double* bt_ij = out.bar_t2.data() + (i * n_occ + j) * vv;
        for (std::size_t k = 0; k < n_occ; ++k) {
          const double* bwr = bar_w_raw.data() + ((i * n_occ + j) * n_occ + k) * vvv;
          for (std::size_t c = 0; c < n_vir; ++c) {
            for (std::size_t a = 0; a < n_vir; ++a) {
              for (std::size_t b = 0; b < n_vir; ++b) {
                bwr_ab[a * n_vir + b] = bwr[(a * n_vir + b) * n_vir + c];
              }
            }
            const std::size_t kc = k * n_vir + c;
            const double* g_bd = g_kc_bd.data() + kc * vv;
            // bt_ij[a, d] += sum_b bwr_ab[a, b] * g_bd[b, d]
            tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bwr_ab.data(), g_bd, bt_ij, 1.0, 1.0,
                             plan);
            // bg_bd[b, d] = sum_a bwr_ab[a, b] * t_ij[a, d]
            tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, bwr_ab.data(), t_ij, bg_bd.data(), 1.0,
                             0.0, plan);
            for (std::size_t b = 0; b < n_vir; ++b) {
              for (std::size_t d = 0; d < n_vir; ++d) {
                bar_g_vvov[(b * n_vir + d) * ov + kc] += bg_bd[b * n_vir + d];
              }
            }
          }
          // Term 2 pullback: -sum_l t2[i, l, a, b] * g_ooov[l, j, k, c].
          for (std::size_t l = 0; l < n_occ; ++l) {
            const double* t_il = t2.data() + (i * n_occ + l) * vv;
            double* bt_il = out.bar_t2.data() + (i * n_occ + l) * vv;
            for (std::size_t c = 0; c < n_vir; ++c) {
              const std::size_t lj_kc = (l * n_occ + j) * ov + (k * n_vir + c);
              const double g_ljkc = g_ooov[lj_kc];
              double g_acc = 0.0;
              for (std::size_t ab = 0; ab < vv; ++ab) {
                const double bwv = bwr[ab * n_vir + c];
                bt_il[ab] -= bwv * g_ljkc;
                g_acc -= bwv * t_il[ab];
              }
              bar_g_ooov[lj_kc] += g_acc;
            }
          }
        }
      }
    }
  }

  // Step 3 pullback: Q_ijk = U_pair * W_tno * U_pair^T -> bar_w_eff & bar_d_pair (TNO Frechet)!
  for (std::size_t i = 0; i < n_occ; ++i) {
    for (std::size_t j = 0; j < n_occ; ++j) {
      for (std::size_t k = 0; k < n_occ; ++k) {
        const std::size_t ijk = (i * n_occ + j) * n_occ + k;
        const std::size_t ij = i * n_occ + j;
        const std::size_t ik = i * n_occ + k;
        const std::size_t jk = j * n_occ + k;

        // Symmetrize bar_q[ijk] since Q_ijk was symmetrized.
        std::vector<double> bq_sym(vv, 0.0);
        for (std::size_t a = 0; a < n_vir; ++a) {
          for (std::size_t b = 0; b < n_vir; ++b) {
            bq_sym[a * n_vir + b] = 0.5 * (bar_q[ijk][a * n_vir + b] + bar_q[ijk][b * n_vir + a]);
          }
        }
        // bar_U_pair = bq_sym * U_pair * W_tno + W_tno * U_pair * bq_sym
        // (symmetric since bq_sym, U_pair, W_tno are symmetric).
        std::vector<double> u_wt(vv, 0.0), wt_u(vv, 0.0), bar_u_pair(vv, 0.0);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, u_pair[ijk].data(), w_tno[ijk].data(),
                         u_wt.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, w_tno[ijk].data(), u_pair[ijk].data(),
                         wt_u.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, bq_sym.data(), u_wt.data(),
                         bar_u_pair.data(), 1.0, 0.0, plan);
        tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, wt_u.data(), bq_sym.data(),
                         bar_u_pair.data(), 1.0, 1.0, plan);
        for (std::size_t ab = 0; ab < vv; ++ab) {
          const double v = bar_u_pair[ab] / 3.0;
          out.bar_w_eff[ij * vv + ab] += v;
          out.bar_w_eff[ik * vv + ab] += v;
          out.bar_w_eff[jk * vv + ab] += v;
        }

        if (opts.enable_tno_filter &&
            !opts.spatial_cc_options.ccsd_options.omit_filter_response_for_test) {
          std::vector<double> tmp(vv, 0.0), bar_wtno(vv, 0.0);
          tensor::cpu_gemm('T', 'N', n_vir, n_vir, n_vir, u_pair[ijk].data(), bq_sym.data(),
                           tmp.data(), 1.0, 0.0, plan);
          tensor::cpu_gemm('N', 'N', n_vir, n_vir, n_vir, tmp.data(), u_pair[ijk].data(),
                           bar_wtno.data(), 1.0, 0.0, plan);
          const auto bar_dtno =
              frechet_filter_vjp(tno_eigs[ijk], bar_wtno, n_vir, opts.tno_lo, opts.tno_hi, plan);
          for (std::size_t ab = 0; ab < vv; ++ab) {
            const double v = bar_dtno[ab] / 3.0;
            out.bar_d_pair[ij * vv + ab] += v;
            out.bar_d_pair[ik * vv + ab] += v;
            out.bar_d_pair[jk * vv + ab] += v;
          }
        }
      }
    }
  }

  // Step 2 pullback: bar_w_trip[ijk] -> bar_d_atom!
  if (opts.enable_triple_screening) {
    for (std::size_t i = 0; i < n_occ; ++i) {
      for (std::size_t j = 0; j < n_occ; ++j) {
        for (std::size_t k = 0; k < n_occ; ++k) {
          const std::size_t ijk = (i * n_occ + j) * n_occ + k;
          const double bs = bar_w_trip[ijk] *
                            quintic_smoothstep_deriv(s_trip[ijk], opts.triple_lo, opts.triple_hi);
          if (bs == 0.0) continue;
          for (std::size_t atom = 0; atom < n_atoms; ++atom) {
            const double di = d_atom[i * n_atoms + atom];
            const double dj = d_atom[j * n_atoms + atom];
            const double dk = d_atom[k * n_atoms + atom];
            out.bar_d_atom[i * n_atoms + atom] += bs * dj * dk;
            out.bar_d_atom[j * n_atoms + atom] += bs * di * dk;
            out.bar_d_atom[k * n_atoms + atom] += bs * di * dj;
          }
        }
      }
    }
  }

  // Step 1 pullback: bar_g_ovov, bar_g_vvov, bar_g_ooov -> bar_b_loc!
  {
    std::vector<double> bg_ovov_s(ov * ov, 0.0);
    for (std::size_t p = 0; p < ov; ++p) {
      for (std::size_t q = 0; q < ov; ++q) {
        bg_ovov_s[p * ov + q] = bar_g_ovov[p * ov + q] + bar_g_ovov[q * ov + p];
      }
    }
    std::vector<double> bar_b_oo(naux * oo, 0.0), bar_b_ov(naux * ov, 0.0),
        bar_b_vv(naux * vv, 0.0);
    tensor::cpu_gemm('N', 'N', naux, ov, ov, b_ov.data(), bg_ovov_s.data(), bar_b_ov.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'T', naux, vv, ov, b_ov.data(), bar_g_vvov.data(), bar_b_vv.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', naux, ov, vv, b_vv.data(), bar_g_vvov.data(), bar_b_ov.data(), 1.0,
                     1.0, plan);
    tensor::cpu_gemm('N', 'T', naux, oo, ov, b_ov.data(), bar_g_ooov.data(), bar_b_oo.data(), 1.0,
                     0.0, plan);
    tensor::cpu_gemm('N', 'N', naux, ov, oo, b_oo.data(), bar_g_ooov.data(), bar_b_ov.data(), 1.0,
                     1.0, plan);
    for (std::size_t p = 0; p < naux; ++p) {
      double* bbp = out.bar_b_loc.data() + p * n_mo * n_mo;
      for (std::size_t i = 0; i < n_occ; ++i) {
        for (std::size_t j = 0; j < n_occ; ++j) {
          bbp[i * n_mo + j] += bar_b_oo[(p * n_occ + i) * n_occ + j];
        }
        for (std::size_t a = 0; a < n_vir; ++a) {
          bbp[i * n_mo + (n_occ + a)] += bar_b_ov[(p * n_occ + i) * n_vir + a];
        }
      }
      for (std::size_t a = 0; a < n_vir; ++a) {
        for (std::size_t b = 0; b < n_vir; ++b) {
          bbp[(n_occ + a) * n_mo + (n_occ + b)] += bar_b_vv[(p * n_vir + a) * n_vir + b];
        }
      }
    }
  }

  return out;
}

}  // namespace

SmoothLocalTriplesResult compute_smooth_local_triples_cpu(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothLocalTriplesOptions& options) {
  return detail::compute_smooth_local_triples_with_tplus_hook(obs_system, df_aux_system, options,
                                                              nullptr);
}

namespace detail {

SmoothLocalTriplesResult compute_smooth_local_triples_with_tplus_hook(
    const core::System& obs_system, const core::System& df_aux_system,
    const SmoothLocalTriplesOptions& options, const SmoothFocalTPlusHookFn* tplus_hook) {
  if (options.enable_tno_filter &&
      (!std::isfinite(options.tno_lo) || !std::isfinite(options.tno_hi) ||
       options.tno_hi <= options.tno_lo)) {
    throw std::invalid_argument("SmoothLocalTriples requires finite tno_lo < tno_hi");
  }
  if (options.enable_triple_screening &&
      (!std::isfinite(options.triple_lo) || !std::isfinite(options.triple_hi) ||
       options.triple_hi <= options.triple_lo)) {
    throw std::invalid_argument("SmoothLocalTriples requires finite triple_lo < triple_hi");
  }

  SmoothSpatialDlpnoOptions sp_opts = options.spatial_cc_options;
  sp_opts.include_ccsd = true;

  SmoothTriplesHookFn hook = [&options](const SmoothTriplesHookInput& hin, bool need_adjoints) {
    return evaluate_local_triples(hin, options, need_adjoints);
  };

  SmoothTriplesHookOutput t_summary{};
  std::vector<double> triples_forces;
  const bool run_triples = (options.model != SmoothTriplesModel::None);
  const auto base = compute_smooth_spatial_dlpno_with_triples_hook(
      obs_system, df_aux_system, sp_opts, run_triples ? &hook : nullptr,
      run_triples ? &t_summary : nullptr,
      (run_triples && sp_opts.ccsd_options.compute_forces) ? &triples_forces : nullptr,
      run_triples ? tplus_hook : nullptr);

  SmoothLocalTriplesResult res{};
  res.hf_energy = base.hf_energy;
  res.mp2_corr_energy = base.mp2_corr_energy;
  res.local_cc_increment_energy = base.local_cc_increment_energy;
  res.ccsd_corr_energy = base.corr_energy;
  res.triples_energy = t_summary.triples_energy;
  res.total_corr_energy = res.ccsd_corr_energy + res.triples_energy;
  res.total_energy = res.hf_energy + res.total_corr_energy;

  res.model = options.model;
  res.n_occ = base.n_occ;
  res.n_frozen_core = base.n_frozen_core;
  res.n_active_occ = base.n_active_occ;
  res.n_vir = base.n_vir;
  res.n_aux = base.n_aux;
  res.orbital_mp2_energies = base.orbital_mp2_energies;
  res.orbital_triples_energies = t_summary.orbital_triples_energies;
  res.localization_rotation = base.localization_rotation;
  res.canonical_mo_coeffs = base.canonical_mo_coeffs;
  res.obs_overlap = base.obs_overlap;
  res.scf_density = base.scf_density;
  res.ccsd_iterations = base.ccsd_iterations;
  res.lambda_iterations = base.lambda_iterations;
  res.triples_iterations = t_summary.triples_iterations;
  res.triples_lambda_iterations = t_summary.triples_lambda_iterations;
  res.active_triple_count = t_summary.active_triple_count;
  res.hard_triple_count = t_summary.hard_triple_count;
  res.hard_tno_rank_sum = t_summary.hard_tno_rank_sum;
  res.partial_tno_count = t_summary.partial_tno_count;
  res.cpl_residual_norm = base.cpl_residual_norm;
  res.contraction_work = base.contraction_work;

  if (sp_opts.ccsd_options.compute_forces) {
    const std::size_t ncoord = base.total_forces.size();
    res.hf_forces = base.hf_forces;
    res.mp2_forces = base.mp2_forces;
    res.cc_increment_forces = base.cc_increment_forces;
    res.triples_forces = run_triples ? std::move(triples_forces) : std::vector<double>(ncoord, 0.0);
    res.total_forces.assign(ncoord, 0.0);
    for (std::size_t c = 0; c < ncoord; ++c) {
      res.total_forces[c] = base.total_forces[c] + res.triples_forces[c];
    }
  }
  return res;
}

}  // namespace detail

}  // namespace generativeqc::local_cc
