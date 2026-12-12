// Spin-blocked UHF (T) and per-orbital (T+) evaluator with exact reverse-mode VJP.
// Isolated in a dedicated translation unit so generated UHF triples headers
// compile independently of the DF-UCCSD core and F12 solver driver (#3632).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include "f12/generated_f12_uhf_triples_aab_cpu.hpp"
#include "f12/generated_f12_uhf_triples_ss_cpu.hpp"
#include "posthf/f12_ccsd_uhf_internal.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12::detail {

// Spin-blocked UHF (T) evaluator + exact reverse-mode VJP (aaa, bbb, aab, abb).
// Evaluates both per-occupied-spin-orbital energy partition (for (T+)) and optional reverse-mode
// cotangents wrt (t1a, t1b, t2aa, t2ab, t2bb) and UccsdIntegrals without storing O(O^3 V^3) T3!
UhfTriplesEvalResult run_uhf_spin_blocked_triples(
    const UccsdIntegrals& g, const std::vector<double>& eps_oa, const std::vector<double>& eps_va,
    const std::vector<double>& eps_ob, const std::vector<double>& eps_vb,
    const std::vector<double>& t1a, const std::vector<double>& t1b, const std::vector<double>& t2aa,
    const std::vector<double>& t2ab, const std::vector<double>& t2bb, UhfTriplesAdjoint* adj,
    const tensor::CpuLinalgPlan& plan) {
  const std::size_t oa = g.oa, ob = g.ob, va = g.va, vb = g.vb, n_aux = g.n_aux;
  UhfTriplesEvalResult out;
  out.e_occ_alpha.assign(oa, 0.0);
  out.e_occ_beta.assign(ob, 0.0);
  const bool do_rev = (adj != nullptr);
  auto axpy = [](double* dst, const double* src, std::size_t n) {
    for (std::size_t idx = 0; idx < n; ++idx) dst[idx] += src[idx];
  };
  auto check_denom_3d = [](double eo_sum, const std::vector<double>& ev0,
                           const std::vector<double>& ev1, const std::vector<double>& ev2,
                           const char* msg) {
    for (double a : ev0) {
      for (double b : ev1) {
        for (double c : ev2) {
          const double d = eo_sum - a - b - c;
          if (!std::isfinite(d) || std::abs(d) <= 1.0e-12) throw std::invalid_argument(msg);
        }
      }
    }
  };

  // Stream single-occupied O(V^3) govvv slab directly from DF factors (b_ov_s, b_vv_t) without
  // materializing any O(OV^3) tensor:
  //   same_spin: g_m[b, e, f] = (m e | b f) - (m f | b e), shape [v, v, v]
  //   opp_spin:  g_m[b, e, f] = (m_s e_s | b_t f_t),      shape [v_t, v_s, v_t]
  auto build_govvv_slab = [&](std::size_t o_s, std::size_t v_s, std::size_t v_t, std::size_t m,
                              bool same_spin, const std::vector<double>& b_ov_s,
                              const std::vector<double>& b_vv_t, std::vector<double>& b_ov_m,
                              std::vector<double>& c_m, std::vector<double>& g_m) {
    b_ov_m.resize(n_aux * v_s);
    for (std::size_t p = 0; p < n_aux; ++p) {
      std::copy_n(b_ov_s.data() + (p * o_s + m) * v_s, v_s, b_ov_m.data() + p * v_s);
    }
    const std::size_t vtt = v_t * v_t;
    c_m.assign(v_s * vtt, 0.0);
    if (v_s > 0 && vtt > 0 && n_aux > 0) {
      tensor::cpu_gemm('T', 'N', v_s, vtt, n_aux, b_ov_m.data(), b_vv_t.data(), c_m.data(), 1.0,
                       0.0, plan);
    }
    g_m.resize(v_t * v_s * v_t);
    if (same_spin) {
      for (std::size_t b = 0; b < v_t; ++b) {
        for (std::size_t e = 0; e < v_s; ++e) {
          for (std::size_t f = 0; f < v_t; ++f) {
            g_m[(b * v_s + e) * v_t + f] =
                c_m[(e * v_t + b) * v_t + f] - c_m[(f * v_t + b) * v_t + e];
          }
        }
      }
    } else {
      for (std::size_t b = 0; b < v_t; ++b) {
        for (std::size_t e = 0; e < v_s; ++e) {
          for (std::size_t f = 0; f < v_t; ++f) {
            g_m[(b * v_s + e) * v_t + f] = c_m[(e * v_t + b) * v_t + f];
          }
        }
      }
    }
  };

  auto pullback_govvv_slab = [&](std::size_t o_s, std::size_t v_s, std::size_t v_t, std::size_t m,
                                 bool same_spin, const std::vector<double>& bar_g_m,
                                 const std::vector<double>& b_ov_m,
                                 const std::vector<double>& b_vv_t, std::vector<double>& bar_c_m,
                                 std::vector<double>& bar_b_ov_m, std::vector<double>& bar_b_ov_s,
                                 std::vector<double>& bar_b_vv_t) {
    const std::size_t vtt = v_t * v_t;
    bar_c_m.assign(v_s * vtt, 0.0);
    if (same_spin) {
      for (std::size_t b = 0; b < v_t; ++b) {
        for (std::size_t e = 0; e < v_s; ++e) {
          for (std::size_t f = 0; f < v_t; ++f) {
            const double val = bar_g_m[(b * v_s + e) * v_t + f];
            bar_c_m[(e * v_t + b) * v_t + f] += val;
            bar_c_m[(f * v_t + b) * v_t + e] -= val;
          }
        }
      }
    } else {
      for (std::size_t b = 0; b < v_t; ++b) {
        for (std::size_t e = 0; e < v_s; ++e) {
          for (std::size_t f = 0; f < v_t; ++f) {
            bar_c_m[(e * v_t + b) * v_t + f] = bar_g_m[(b * v_s + e) * v_t + f];
          }
        }
      }
    }
    if (v_s == 0 || vtt == 0 || n_aux == 0) return;
    bar_b_ov_m.assign(n_aux * v_s, 0.0);
    tensor::cpu_gemm('N', 'T', n_aux, v_s, vtt, b_vv_t.data(), bar_c_m.data(), bar_b_ov_m.data(),
                     1.0, 0.0, plan);
    for (std::size_t p = 0; p < n_aux; ++p) {
      double* dst = bar_b_ov_s.data() + (p * o_s + m) * v_s;
      const double* src = bar_b_ov_m.data() + p * v_s;
      for (std::size_t e = 0; e < v_s; ++e) dst[e] += src[e];
    }
    tensor::cpu_gemm('N', 'N', n_aux, vtt, v_s, b_ov_m.data(), bar_c_m.data(), bar_b_vv_t.data(),
                     1.0, 1.0, plan);
  };

  // Channels 0 (aaa) and 3 (bbb): compiler-emitted TensorIR AOT same-spin triples + VJP.
  namespace ss_aot = generativeqc::cc::uhf_triples_ss_aot;
  auto eval_same_spin_sector = [&](std::size_t o, std::size_t v, const std::vector<double>& eps_o,
                                   const std::vector<double>& eps_v, const std::vector<double>& t1,
                                   const std::vector<double>& t2, const std::vector<double>& fov,
                                   const std::vector<double>& goovv,
                                   const std::vector<double>& gooov,
                                   const std::vector<double>& b_ov, const std::vector<double>& b_vv,
                                   std::vector<double>& e_occ_spin, std::size_t sec_idx,
                                   std::span<const double> w_occ, std::vector<double>* bt1,
                                   std::vector<double>* bt2, std::vector<double>* bfoo,
                                   std::vector<double>* bfov, std::vector<double>* bfvv,
                                   std::vector<double>* bgoovv, std::vector<double>* bgooov,
                                   std::vector<double>* bar_b_ov, std::vector<double>* bar_b_vv) {
    if (o < 3 || v < 3) return;
    const std::size_t vv = v * v;
    const std::size_t vvv = v * vv;
    const std::size_t ov = o * v;
    std::vector<double> p_arena(ss_aot::uhf_triple_ss_primal_arena_elements(o, v), 0.0);
    std::vector<double> v_arena(do_rev ? ss_aot::uhf_triple_ss_vjp_arena_elements(o, v) : 0, 0.0);
    const std::size_t p_work = ss_aot::uhf_triple_ss_primal_contraction_work(o, v);
    const std::size_t v_work = do_rev ? ss_aot::uhf_triple_ss_vjp_contraction_work(o, v) : 0;

    // Per-occupied O(V^3) scratch slabs (never allocate O(OV^3)).
    std::vector<double> b_ov_i, b_ov_j, b_ov_k, c_tmp, bar_c_tmp, bar_b_ov_tmp;
    std::vector<double> g_i, g_j, g_k;
    std::vector<double> bg_i(do_rev ? vvv : 0, 0.0);
    std::vector<double> bg_j(do_rev ? vvv : 0, 0.0);
    std::vector<double> bg_k(do_rev ? vvv : 0, 0.0);

    for (std::size_t i = 0; i < o; ++i) {
      build_govvv_slab(o, v, v, i, true, b_ov, b_vv, b_ov_i, c_tmp, g_i);
      if (do_rev) std::fill(bg_i.begin(), bg_i.end(), 0.0);
      for (std::size_t j = i + 1; j < o; ++j) {
        build_govvv_slab(o, v, v, j, true, b_ov, b_vv, b_ov_j, c_tmp, g_j);
        if (do_rev) std::fill(bg_j.begin(), bg_j.end(), 0.0);
        for (std::size_t k = j + 1; k < o; ++k) {
          build_govvv_slab(o, v, v, k, true, b_ov, b_vv, b_ov_k, c_tmp, g_k);
          out.sector_triples[sec_idx] += 1.0;
          const double e_o_sum = eps_o[i] + eps_o[j] + eps_o[k];
          check_denom_3d(e_o_sum, eps_v, eps_v, eps_v,
                         "singular or non-finite same-spin triples energy denominator");
          ss_aot::uhf_triple_ss_primal_Inputs pin{};
          pin.e_o_sum = &e_o_sum;
          pin.eps_v = eps_v.data();
          pin.fov_i = fov.data() + i * v;
          pin.fov_j = fov.data() + j * v;
          pin.fov_k = fov.data() + k * v;
          pin.gooov_ij = gooov.data() + (i * o + j) * ov;
          pin.gooov_jk = gooov.data() + (j * o + k) * ov;
          pin.gooov_ki = gooov.data() + (k * o + i) * ov;
          pin.goovv_ij = goovv.data() + (i * o + j) * vv;
          pin.goovv_jk = goovv.data() + (j * o + k) * vv;
          pin.goovv_ki = goovv.data() + (k * o + i) * vv;
          pin.govvv_i = g_i.data();
          pin.govvv_j = g_j.data();
          pin.govvv_k = g_k.data();
          pin.t1_i = t1.data() + i * v;
          pin.t1_j = t1.data() + j * v;
          pin.t1_k = t1.data() + k * v;
          pin.t2_i = t2.data() + i * o * vv;
          pin.t2_j = t2.data() + j * o * vv;
          pin.t2_k = t2.data() + k * o * vv;
          pin.t2_ij = t2.data() + (i * o + j) * vv;
          pin.t2_jk = t2.data() + (j * o + k) * vv;
          pin.t2_ki = t2.data() + (k * o + i) * vv;
          const auto pout = ss_aot::run_uhf_triple_ss_primal_cpu(
              o, v, pin, p_arena.data(), p_arena.size(), &dispatch_uccsd_gemm);
          out.work += p_work;
          const double e_ijk = pout.e_triple[0];
          out.sector_energies[sec_idx] += e_ijk;
          out.e_total += e_ijk;
          e_occ_spin[i] += e_ijk / 3.0;
          e_occ_spin[j] += e_ijk / 3.0;
          e_occ_spin[k] += e_ijk / 3.0;

          if (do_rev) {
            const double w_ijk = (w_occ[i] + w_occ[j] + w_occ[k]) / 3.0;
            ss_aot::uhf_triple_ss_vjp_Inputs vin{};
            vin.bar_e_triple = &w_ijk;
            vin.e_o_sum = pin.e_o_sum;
            vin.eps_v = pin.eps_v;
            vin.fov_i = pin.fov_i;
            vin.fov_j = pin.fov_j;
            vin.fov_k = pin.fov_k;
            vin.gooov_ij = pin.gooov_ij;
            vin.gooov_jk = pin.gooov_jk;
            vin.gooov_ki = pin.gooov_ki;
            vin.goovv_ij = pin.goovv_ij;
            vin.goovv_jk = pin.goovv_jk;
            vin.goovv_ki = pin.goovv_ki;
            vin.govvv_i = pin.govvv_i;
            vin.govvv_j = pin.govvv_j;
            vin.govvv_k = pin.govvv_k;
            vin.t1_i = pin.t1_i;
            vin.t1_j = pin.t1_j;
            vin.t1_k = pin.t1_k;
            vin.t2_i = pin.t2_i;
            vin.t2_j = pin.t2_j;
            vin.t2_k = pin.t2_k;
            vin.t2_ij = pin.t2_ij;
            vin.t2_jk = pin.t2_jk;
            vin.t2_ki = pin.t2_ki;
            const auto vout = ss_aot::run_uhf_triple_ss_vjp_cpu(
                o, v, vin, v_arena.data(), v_arena.size(), &dispatch_uccsd_gemm);
            out.work += v_work;
            const double be = vout.bar_e_o_sum[0];
            (*bfoo)[i * o + i] += be;
            (*bfoo)[j * o + j] += be;
            (*bfoo)[k * o + k] += be;
            for (std::size_t a = 0; a < v; ++a) (*bfvv)[a * v + a] += vout.bar_eps_v[a];
            axpy(bfov->data() + i * v, vout.bar_fov_i, v);
            axpy(bfov->data() + j * v, vout.bar_fov_j, v);
            axpy(bfov->data() + k * v, vout.bar_fov_k, v);
            axpy(bgooov->data() + (i * o + j) * ov, vout.bar_gooov_ij, ov);
            axpy(bgooov->data() + (j * o + k) * ov, vout.bar_gooov_jk, ov);
            axpy(bgooov->data() + (k * o + i) * ov, vout.bar_gooov_ki, ov);
            axpy(bgoovv->data() + (i * o + j) * vv, vout.bar_goovv_ij, vv);
            axpy(bgoovv->data() + (j * o + k) * vv, vout.bar_goovv_jk, vv);
            axpy(bgoovv->data() + (k * o + i) * vv, vout.bar_goovv_ki, vv);
            axpy(bg_i.data(), vout.bar_govvv_i, vvv);
            axpy(bg_j.data(), vout.bar_govvv_j, vvv);
            std::copy_n(vout.bar_govvv_k, vvv, bg_k.data());
            pullback_govvv_slab(o, v, v, k, true, bg_k, b_ov_k, b_vv, bar_c_tmp, bar_b_ov_tmp,
                                *bar_b_ov, *bar_b_vv);
            axpy(bt1->data() + i * v, vout.bar_t1_i, v);
            axpy(bt1->data() + j * v, vout.bar_t1_j, v);
            axpy(bt1->data() + k * v, vout.bar_t1_k, v);
            axpy(bt2->data() + i * o * vv, vout.bar_t2_i, o * vv);
            axpy(bt2->data() + j * o * vv, vout.bar_t2_j, o * vv);
            axpy(bt2->data() + k * o * vv, vout.bar_t2_k, o * vv);
            axpy(bt2->data() + (i * o + j) * vv, vout.bar_t2_ij, vv);
            axpy(bt2->data() + (j * o + k) * vv, vout.bar_t2_jk, vv);
            axpy(bt2->data() + (k * o + i) * vv, vout.bar_t2_ki, vv);
          }
        }
        if (do_rev) {
          pullback_govvv_slab(o, v, v, j, true, bg_j, b_ov_j, b_vv, bar_c_tmp, bar_b_ov_tmp,
                              *bar_b_ov, *bar_b_vv);
        }
      }
      if (do_rev) {
        pullback_govvv_slab(o, v, v, i, true, bg_i, b_ov_i, b_vv, bar_c_tmp, bar_b_ov_tmp,
                            *bar_b_ov, *bar_b_vv);
      }
    }
  };

  // Channel 0: aaa
  eval_same_spin_sector(
      oa, va, eps_oa, eps_va, t1a, t2aa, g.fov_a, g.goovv_aa, g.gooov_aa, g.ba_ov, g.ba_vv,
      out.e_occ_alpha, 0, do_rev ? adj->w_occ_alpha : std::span<const double>{},
      do_rev ? &adj->bar_t1a : nullptr, do_rev ? &adj->bar_t2aa : nullptr,
      do_rev ? &adj->bg->bar_foo_a : nullptr, do_rev ? &adj->bg->bar_fov_a : nullptr,
      do_rev ? &adj->bg->bar_fvv_a : nullptr, do_rev ? &adj->bg->bar_goovv_aa : nullptr,
      do_rev ? &adj->bg->bar_gooov_aa : nullptr, do_rev ? &adj->bg->bar_ba_ov : nullptr,
      do_rev ? &adj->bg->bar_ba_vv : nullptr);

  // Channel 3: bbb
  eval_same_spin_sector(
      ob, vb, eps_ob, eps_vb, t1b, t2bb, g.fov_b, g.goovv_bb, g.gooov_bb, g.bb_ov, g.bb_vv,
      out.e_occ_beta, 3, do_rev ? adj->w_occ_beta : std::span<const double>{},
      do_rev ? &adj->bar_t1b : nullptr, do_rev ? &adj->bar_t2bb : nullptr,
      do_rev ? &adj->bg->bar_foo_b : nullptr, do_rev ? &adj->bg->bar_fov_b : nullptr,
      do_rev ? &adj->bg->bar_fvv_b : nullptr, do_rev ? &adj->bg->bar_goovv_bb : nullptr,
      do_rev ? &adj->bg->bar_gooov_bb : nullptr, do_rev ? &adj->bg->bar_bb_ov : nullptr,
      do_rev ? &adj->bg->bar_bb_vv : nullptr);

  // Channels 1 (aab) and 2 (abb via exact alpha<->beta spin flip): compiler-emitted TensorIR AOT
  // mixed-spin triples + VJP (`generated_f12_uhf_triples_aab_cpu.hpp`).
  namespace aab_aot = generativeqc::cc::uhf_triples_aab_aot;
  auto eval_mixed_sector =
      [&](std::size_t omaj, std::size_t omin, std::size_t vmaj, std::size_t vmin,
          const std::vector<double>& eps_omaj, const std::vector<double>& eps_omin,
          const std::vector<double>& eps_vmaj, const std::vector<double>& eps_vmin,
          const std::vector<double>& t1_maj, const std::vector<double>& t1_min,
          const std::vector<double>& fov_maj, const std::vector<double>& fov_min,
          const std::vector<double>& t2_mm, const std::vector<double>& t2_mn,
          const std::vector<double>& goovv_mm, const std::vector<double>& goovv_mn,
          const std::vector<double>& gooov_mm, const std::vector<double>& gooov_mn,
          const std::vector<double>& gooov_nm, const std::vector<double>& b_ov_maj,
          const std::vector<double>& b_vv_maj, const std::vector<double>& b_ov_min,
          const std::vector<double>& b_vv_min, std::vector<double>& e_occ_maj,
          std::vector<double>& e_occ_min, std::size_t sec_idx, std::span<const double> w_maj,
          std::span<const double> w_min, std::vector<double>* bt1_maj, std::vector<double>* bt1_min,
          std::vector<double>* bfov_maj, std::vector<double>* bfov_min,
          std::vector<double>* bfoo_maj, std::vector<double>* bfoo_min,
          std::vector<double>* bfvv_maj, std::vector<double>* bfvv_min, std::vector<double>* bt2_mm,
          std::vector<double>* bt2_mn, std::vector<double>* bgoovv_mm,
          std::vector<double>* bgoovv_mn, std::vector<double>* bgooov_mm,
          std::vector<double>* bgooov_mn, std::vector<double>* bgooov_nm,
          std::vector<double>* bar_b_ov_maj, std::vector<double>* bar_b_vv_maj,
          std::vector<double>* bar_b_ov_min, std::vector<double>* bar_b_vv_min) {
        if (omaj < 2 || omin < 1 || vmaj < 2 || vmin < 1) return;
        const std::size_t vmm = vmaj * vmaj;
        const std::size_t vmn = vmaj * vmin;
        const std::size_t vmmm = vmm * vmaj;
        const std::size_t vmn_n = vmin * vmn;
        const std::size_t vnm_m = vmaj * vmin * vmaj;
        const std::size_t om_vm = omaj * vmaj;
        const std::size_t om_vn = omaj * vmin;
        const std::size_t on_vm = omin * vmaj;

        // Pre-pack t2_mn[i_maj, k_min, a_maj, c_min] -> t2_mn_by_k[k_min, i_maj, a_maj, c_min].
        std::vector<double> t2_mn_by_k(omin * omaj * vmn, 0.0);
        for (std::size_t i = 0; i < omaj; ++i) {
          for (std::size_t k = 0; k < omin; ++k) {
            std::copy_n(t2_mn.data() + (i * omin + k) * vmn, vmn,
                        t2_mn_by_k.data() + (k * omaj + i) * vmn);
          }
        }
        std::vector<double> bt2_mn_by_k(do_rev ? omin * omaj * vmn : 0, 0.0);

        std::vector<double> p_arena(
            aab_aot::uhf_triple_aab_primal_arena_elements(omaj, omin, vmaj, vmin), 0.0);
        std::vector<double> v_arena(
            do_rev ? aab_aot::uhf_triple_aab_vjp_arena_elements(omaj, omin, vmaj, vmin) : 0, 0.0);
        const std::size_t p_work =
            aab_aot::uhf_triple_aab_primal_contraction_work(omaj, omin, vmaj, vmin);
        const std::size_t v_work =
            do_rev ? aab_aot::uhf_triple_aab_vjp_contraction_work(omaj, omin, vmaj, vmin) : 0;

        // Per-occupied O(V^3) scratch slabs (ZERO O(OV^3) storage!).
        std::vector<double> b_ov_i, b_ov_j, b_ov_k, c_tmp, bar_c_tmp, bar_b_ov_tmp;
        std::vector<double> g_aa_i, g_ab_i, g_aa_j, g_ab_j, g_ba_k;
        std::vector<double> bg_aa_i(do_rev ? vmmm : 0, 0.0);
        std::vector<double> bg_ab_i(do_rev ? vmn_n : 0, 0.0);
        std::vector<double> bg_aa_j(do_rev ? vmmm : 0, 0.0);
        std::vector<double> bg_ab_j(do_rev ? vmn_n : 0, 0.0);
        std::vector<double> bg_ba_k(do_rev ? vnm_m : 0, 0.0);

        for (std::size_t i = 0; i < omaj; ++i) {
          build_govvv_slab(omaj, vmaj, vmaj, i, true, b_ov_maj, b_vv_maj, b_ov_i, c_tmp, g_aa_i);
          build_govvv_slab(omaj, vmaj, vmin, i, false, b_ov_maj, b_vv_min, b_ov_i, c_tmp, g_ab_i);
          if (do_rev) {
            std::fill(bg_aa_i.begin(), bg_aa_i.end(), 0.0);
            std::fill(bg_ab_i.begin(), bg_ab_i.end(), 0.0);
          }
          for (std::size_t j = i + 1; j < omaj; ++j) {
            build_govvv_slab(omaj, vmaj, vmaj, j, true, b_ov_maj, b_vv_maj, b_ov_j, c_tmp, g_aa_j);
            build_govvv_slab(omaj, vmaj, vmin, j, false, b_ov_maj, b_vv_min, b_ov_j, c_tmp, g_ab_j);
            if (do_rev) {
              std::fill(bg_aa_j.begin(), bg_aa_j.end(), 0.0);
              std::fill(bg_ab_j.begin(), bg_ab_j.end(), 0.0);
            }
            for (std::size_t k = 0; k < omin; ++k) {
              build_govvv_slab(omin, vmin, vmaj, k, false, b_ov_min, b_vv_maj, b_ov_k, c_tmp,
                               g_ba_k);
              out.sector_triples[sec_idx] += 1.0;
              const double eo_sum = eps_omaj[i] + eps_omaj[j] + eps_omin[k];
              check_denom_3d(eo_sum, eps_vmaj, eps_vmaj, eps_vmin,
                             "singular or non-finite mixed-spin triples energy denominator");
              aab_aot::uhf_triple_aab_primal_Inputs pin{};
              pin.e_o_sum = &eo_sum;
              pin.eps_va = eps_vmaj.data();
              pin.eps_vb = eps_vmin.data();
              pin.fov_a_i = fov_maj.data() + i * vmaj;
              pin.fov_a_j = fov_maj.data() + j * vmaj;
              pin.fov_b_k = fov_min.data() + k * vmin;
              pin.gooov_aa_ij = gooov_mm.data() + (i * omaj + j) * om_vm;
              pin.gooov_ab_ik = gooov_mn.data() + (i * omin + k) * om_vn;
              pin.gooov_ab_jk = gooov_mn.data() + (j * omin + k) * om_vn;
              pin.gooov_ba_ki = gooov_nm.data() + (k * omaj + i) * on_vm;
              pin.gooov_ba_kj = gooov_nm.data() + (k * omaj + j) * on_vm;
              pin.goovv_aa_ij = goovv_mm.data() + (i * omaj + j) * vmm;
              pin.goovv_ab_ik = goovv_mn.data() + (i * omin + k) * vmn;
              pin.goovv_ab_jk = goovv_mn.data() + (j * omin + k) * vmn;
              pin.govvv_aa_i = g_aa_i.data();
              pin.govvv_aa_j = g_aa_j.data();
              pin.govvv_ab_i = g_ab_i.data();
              pin.govvv_ab_j = g_ab_j.data();
              pin.govvv_ba_k = g_ba_k.data();
              pin.t1a_i = t1_maj.data() + i * vmaj;
              pin.t1a_j = t1_maj.data() + j * vmaj;
              pin.t1b_k = t1_min.data() + k * vmin;
              pin.t2aa_i = t2_mm.data() + i * omaj * vmm;
              pin.t2aa_ij = t2_mm.data() + (i * omaj + j) * vmm;
              pin.t2aa_j = t2_mm.data() + j * omaj * vmm;
              pin.t2ab_i = t2_mn.data() + i * omin * vmn;
              pin.t2ab_ik = t2_mn.data() + (i * omin + k) * vmn;
              pin.t2ab_j = t2_mn.data() + j * omin * vmn;
              pin.t2ab_jk = t2_mn.data() + (j * omin + k) * vmn;
              pin.t2ab_k = t2_mn_by_k.data() + k * omaj * vmn;

              const auto pout = aab_aot::run_uhf_triple_aab_primal_cpu(
                  omaj, omin, vmaj, vmin, pin, p_arena.data(), p_arena.size(),
                  &dispatch_uccsd_gemm);
              out.work += p_work;
              const double e_ijk = pout.e_triple[0];
              out.sector_energies[sec_idx] += e_ijk;
              out.e_total += e_ijk;
              e_occ_maj[i] += e_ijk / 3.0;
              e_occ_maj[j] += e_ijk / 3.0;
              e_occ_min[k] += e_ijk / 3.0;

              if (do_rev) {
                const double w_ijk = (w_maj[i] + w_maj[j] + w_min[k]) / 3.0;
                aab_aot::uhf_triple_aab_vjp_Inputs vin{};
                vin.bar_e_triple = &w_ijk;
                vin.e_o_sum = pin.e_o_sum;
                vin.eps_va = pin.eps_va;
                vin.eps_vb = pin.eps_vb;
                vin.fov_a_i = pin.fov_a_i;
                vin.fov_a_j = pin.fov_a_j;
                vin.fov_b_k = pin.fov_b_k;
                vin.gooov_aa_ij = pin.gooov_aa_ij;
                vin.gooov_ab_ik = pin.gooov_ab_ik;
                vin.gooov_ab_jk = pin.gooov_ab_jk;
                vin.gooov_ba_ki = pin.gooov_ba_ki;
                vin.gooov_ba_kj = pin.gooov_ba_kj;
                vin.goovv_aa_ij = pin.goovv_aa_ij;
                vin.goovv_ab_ik = pin.goovv_ab_ik;
                vin.goovv_ab_jk = pin.goovv_ab_jk;
                vin.govvv_aa_i = pin.govvv_aa_i;
                vin.govvv_aa_j = pin.govvv_aa_j;
                vin.govvv_ab_i = pin.govvv_ab_i;
                vin.govvv_ab_j = pin.govvv_ab_j;
                vin.govvv_ba_k = pin.govvv_ba_k;
                vin.t1a_i = pin.t1a_i;
                vin.t1a_j = pin.t1a_j;
                vin.t1b_k = pin.t1b_k;
                vin.t2aa_i = pin.t2aa_i;
                vin.t2aa_ij = pin.t2aa_ij;
                vin.t2aa_j = pin.t2aa_j;
                vin.t2ab_i = pin.t2ab_i;
                vin.t2ab_ik = pin.t2ab_ik;
                vin.t2ab_j = pin.t2ab_j;
                vin.t2ab_jk = pin.t2ab_jk;
                vin.t2ab_k = pin.t2ab_k;
                const auto vout =
                    aab_aot::run_uhf_triple_aab_vjp_cpu(omaj, omin, vmaj, vmin, vin, v_arena.data(),
                                                        v_arena.size(), &dispatch_uccsd_gemm);
                out.work += v_work;

                const double be = vout.bar_e_o_sum[0];
                (*bfoo_maj)[i * omaj + i] += be;
                (*bfoo_maj)[j * omaj + j] += be;
                (*bfoo_min)[k * omin + k] += be;
                for (std::size_t a = 0; a < vmaj; ++a)
                  (*bfvv_maj)[a * vmaj + a] += vout.bar_eps_va[a];
                for (std::size_t c = 0; c < vmin; ++c)
                  (*bfvv_min)[c * vmin + c] += vout.bar_eps_vb[c];
                axpy(bfov_maj->data() + i * vmaj, vout.bar_fov_a_i, vmaj);
                axpy(bfov_maj->data() + j * vmaj, vout.bar_fov_a_j, vmaj);
                axpy(bfov_min->data() + k * vmin, vout.bar_fov_b_k, vmin);
                axpy(bgooov_mm->data() + (i * omaj + j) * om_vm, vout.bar_gooov_aa_ij, om_vm);
                axpy(bgooov_mn->data() + (i * omin + k) * om_vn, vout.bar_gooov_ab_ik, om_vn);
                axpy(bgooov_mn->data() + (j * omin + k) * om_vn, vout.bar_gooov_ab_jk, om_vn);
                axpy(bgooov_nm->data() + (k * omaj + i) * on_vm, vout.bar_gooov_ba_ki, on_vm);
                axpy(bgooov_nm->data() + (k * omaj + j) * on_vm, vout.bar_gooov_ba_kj, on_vm);
                axpy(bgoovv_mm->data() + (i * omaj + j) * vmm, vout.bar_goovv_aa_ij, vmm);
                axpy(bgoovv_mn->data() + (i * omin + k) * vmn, vout.bar_goovv_ab_ik, vmn);
                axpy(bgoovv_mn->data() + (j * omin + k) * vmn, vout.bar_goovv_ab_jk, vmn);
                axpy(bg_aa_i.data(), vout.bar_govvv_aa_i, vmmm);
                axpy(bg_aa_j.data(), vout.bar_govvv_aa_j, vmmm);
                axpy(bg_ab_i.data(), vout.bar_govvv_ab_i, vmn_n);
                axpy(bg_ab_j.data(), vout.bar_govvv_ab_j, vmn_n);
                std::copy_n(vout.bar_govvv_ba_k, vnm_m, bg_ba_k.data());
                pullback_govvv_slab(omin, vmin, vmaj, k, false, bg_ba_k, b_ov_k, b_vv_maj,
                                    bar_c_tmp, bar_b_ov_tmp, *bar_b_ov_min, *bar_b_vv_maj);
                axpy(bt1_maj->data() + i * vmaj, vout.bar_t1a_i, vmaj);
                axpy(bt1_maj->data() + j * vmaj, vout.bar_t1a_j, vmaj);
                axpy(bt1_min->data() + k * vmin, vout.bar_t1b_k, vmin);
                axpy(bt2_mm->data() + i * omaj * vmm, vout.bar_t2aa_i, omaj * vmm);
                axpy(bt2_mm->data() + (i * omaj + j) * vmm, vout.bar_t2aa_ij, vmm);
                axpy(bt2_mm->data() + j * omaj * vmm, vout.bar_t2aa_j, omaj * vmm);
                axpy(bt2_mn->data() + i * omin * vmn, vout.bar_t2ab_i, omin * vmn);
                axpy(bt2_mn->data() + (i * omin + k) * vmn, vout.bar_t2ab_ik, vmn);
                axpy(bt2_mn->data() + j * omin * vmn, vout.bar_t2ab_j, omin * vmn);
                axpy(bt2_mn->data() + (j * omin + k) * vmn, vout.bar_t2ab_jk, vmn);
                axpy(bt2_mn_by_k.data() + k * omaj * vmn, vout.bar_t2ab_k, omaj * vmn);
              }
            }
            if (do_rev) {
              pullback_govvv_slab(omaj, vmaj, vmaj, j, true, bg_aa_j, b_ov_j, b_vv_maj, bar_c_tmp,
                                  bar_b_ov_tmp, *bar_b_ov_maj, *bar_b_vv_maj);
              pullback_govvv_slab(omaj, vmaj, vmin, j, false, bg_ab_j, b_ov_j, b_vv_min, bar_c_tmp,
                                  bar_b_ov_tmp, *bar_b_ov_maj, *bar_b_vv_min);
            }
          }
          if (do_rev) {
            pullback_govvv_slab(omaj, vmaj, vmaj, i, true, bg_aa_i, b_ov_i, b_vv_maj, bar_c_tmp,
                                bar_b_ov_tmp, *bar_b_ov_maj, *bar_b_vv_maj);
            pullback_govvv_slab(omaj, vmaj, vmin, i, false, bg_ab_i, b_ov_i, b_vv_min, bar_c_tmp,
                                bar_b_ov_tmp, *bar_b_ov_maj, *bar_b_vv_min);
          }
        }
        if (do_rev) {
          for (std::size_t i = 0; i < omaj; ++i) {
            for (std::size_t k = 0; k < omin; ++k) {
              axpy(bt2_mn->data() + (i * omin + k) * vmn, bt2_mn_by_k.data() + (k * omaj + i) * vmn,
                   vmn);
            }
          }
        }
      };

  // Channel 1: aab (direct)
  eval_mixed_sector(
      oa, ob, va, vb, eps_oa, eps_ob, eps_va, eps_vb, t1a, t1b, g.fov_a, g.fov_b, t2aa, t2ab,
      g.goovv_aa, g.goovv_ab, g.gooov_aa, g.gooov_ab, g.gooov_ba, g.ba_ov, g.ba_vv, g.bb_ov,
      g.bb_vv, out.e_occ_alpha, out.e_occ_beta, 1,
      do_rev ? adj->w_occ_alpha : std::span<const double>{},
      do_rev ? adj->w_occ_beta : std::span<const double>{}, do_rev ? &adj->bar_t1a : nullptr,
      do_rev ? &adj->bar_t1b : nullptr, do_rev ? &adj->bg->bar_fov_a : nullptr,
      do_rev ? &adj->bg->bar_fov_b : nullptr, do_rev ? &adj->bg->bar_foo_a : nullptr,
      do_rev ? &adj->bg->bar_foo_b : nullptr, do_rev ? &adj->bg->bar_fvv_a : nullptr,
      do_rev ? &adj->bg->bar_fvv_b : nullptr, do_rev ? &adj->bar_t2aa : nullptr,
      do_rev ? &adj->bar_t2ab : nullptr, do_rev ? &adj->bg->bar_goovv_aa : nullptr,
      do_rev ? &adj->bg->bar_goovv_ab : nullptr, do_rev ? &adj->bg->bar_gooov_aa : nullptr,
      do_rev ? &adj->bg->bar_gooov_ab : nullptr, do_rev ? &adj->bg->bar_gooov_ba : nullptr,
      do_rev ? &adj->bg->bar_ba_ov : nullptr, do_rev ? &adj->bg->bar_ba_vv : nullptr,
      do_rev ? &adj->bg->bar_bb_ov : nullptr, do_rev ? &adj->bg->bar_bb_vv : nullptr);

  // Channel 2: abb via exact alpha<->beta spin-flip of the aab AOT kernel.
  if (ob >= 2 && oa >= 1 && vb >= 2 && va >= 1) {
    std::vector<double> t2ba(ob * oa * vb * va, 0.0);
    std::vector<double> goovv_ba(ob * oa * vb * va, 0.0);
    for (std::size_t i = 0; i < oa; ++i) {
      for (std::size_t k = 0; k < ob; ++k) {
        for (std::size_t a = 0; a < va; ++a) {
          for (std::size_t c = 0; c < vb; ++c) {
            const std::size_t ab_idx = ((i * ob + k) * va + a) * vb + c;
            const std::size_t ba_idx = ((k * oa + i) * vb + c) * va + a;
            t2ba[ba_idx] = t2ab[ab_idx];
            goovv_ba[ba_idx] = g.goovv_ab[ab_idx];
          }
        }
      }
    }
    std::vector<double> bt2_ba(do_rev ? ob * oa * vb * va : 0, 0.0);
    std::vector<double> bgoovv_ba(do_rev ? ob * oa * vb * va : 0, 0.0);
    eval_mixed_sector(
        ob, oa, vb, va, eps_ob, eps_oa, eps_vb, eps_va, t1b, t1a, g.fov_b, g.fov_a, t2bb, t2ba,
        g.goovv_bb, goovv_ba, g.gooov_bb, g.gooov_ba, g.gooov_ab, g.bb_ov, g.bb_vv, g.ba_ov,
        g.ba_vv, out.e_occ_beta, out.e_occ_alpha, 2,
        do_rev ? adj->w_occ_beta : std::span<const double>{},
        do_rev ? adj->w_occ_alpha : std::span<const double>{}, do_rev ? &adj->bar_t1b : nullptr,
        do_rev ? &adj->bar_t1a : nullptr, do_rev ? &adj->bg->bar_fov_b : nullptr,
        do_rev ? &adj->bg->bar_fov_a : nullptr, do_rev ? &adj->bg->bar_foo_b : nullptr,
        do_rev ? &adj->bg->bar_foo_a : nullptr, do_rev ? &adj->bg->bar_fvv_b : nullptr,
        do_rev ? &adj->bg->bar_fvv_a : nullptr, do_rev ? &adj->bar_t2bb : nullptr,
        do_rev ? &bt2_ba : nullptr, do_rev ? &adj->bg->bar_goovv_bb : nullptr,
        do_rev ? &bgoovv_ba : nullptr, do_rev ? &adj->bg->bar_gooov_bb : nullptr,
        do_rev ? &adj->bg->bar_gooov_ba : nullptr, do_rev ? &adj->bg->bar_gooov_ab : nullptr,
        do_rev ? &adj->bg->bar_bb_ov : nullptr, do_rev ? &adj->bg->bar_bb_vv : nullptr,
        do_rev ? &adj->bg->bar_ba_ov : nullptr, do_rev ? &adj->bg->bar_ba_vv : nullptr);
    if (do_rev) {
      for (std::size_t i = 0; i < oa; ++i) {
        for (std::size_t k = 0; k < ob; ++k) {
          for (std::size_t a = 0; a < va; ++a) {
            for (std::size_t c = 0; c < vb; ++c) {
              const std::size_t ab_idx = ((i * ob + k) * va + a) * vb + c;
              const std::size_t ba_idx = ((k * oa + i) * vb + c) * va + a;
              adj->bar_t2ab[ab_idx] += bt2_ba[ba_idx];
              adj->bg->bar_goovv_ab[ab_idx] += bgoovv_ba[ba_idx];
            }
          }
        }
      }
    }
  }
  return out;
}


}  // namespace generativeqc::f12::detail
