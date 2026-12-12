// Compiler-owned DF-UCCSD primal residual and reverse-mode VJP evaluators.
// Isolated in a dedicated translation unit so the 30k-line generated
// DF-UCCSD core header compiles in parallel with the UHF triples and
// F12 driver translation units (#3632).

#include <algorithm>
#include <cstddef>
#include <vector>

#include "f12/generated_f12_df_uccsd_core_cpu.hpp"
#include "f12/generated_f12_ucc_df_ladder_cpu.hpp"
#include "posthf/f12_ccsd_uhf_internal.hpp"

namespace generativeqc::f12::detail {

// Evaluate Stanton-Gauss DF-UCCSD primal energy and residuals via compiler-owned AOT kernels:
//   - `df_uccsd_core_primal` (Stanton-Gauss core without O(V^4) gvvvv, BLAS-backed), plus
//   - `ucc_df_ladder_primal` (tiled bare 4-virtual DF ladder, ZERO O(V^4) allocation).
void build_uhf_tau(std::size_t oa, std::size_t ob, std::size_t va, std::size_t vb,
                   const std::vector<double>& t1a, const std::vector<double>& t1b,
                   const std::vector<double>& t2aa, const std::vector<double>& t2ab,
                   const std::vector<double>& t2bb, std::vector<double>& tau_aa,
                   std::vector<double>& tau_ab, std::vector<double>& tau_bb) {
  tau_aa = t2aa;
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b)
          tau_aa[((i * oa + j) * va + a) * va + b] +=
              t1a[i * va + a] * t1a[j * va + b] - t1a[i * va + b] * t1a[j * va + a];
  tau_bb = t2bb;
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          tau_bb[((i * ob + j) * vb + a) * vb + b] +=
              t1b[i * vb + a] * t1b[j * vb + b] - t1b[i * vb + b] * t1b[j * vb + a];
  tau_ab = t2ab;
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          tau_ab[((i * ob + j) * va + a) * vb + b] += t1a[i * va + a] * t1b[j * vb + b];
}

void eval_uccsd_residuals_aot(const UccsdIntegrals& g, const std::vector<double>& t1a,
                              const std::vector<double>& t1b, const std::vector<double>& t2aa,
                              const std::vector<double>& t2ab, const std::vector<double>& t2bb,
                              std::size_t aux_tile, double& e_conv_out, std::vector<double>& r1a,
                              std::vector<double>& r1b, std::vector<double>& r2aa,
                              std::vector<double>& r2ab, std::vector<double>& r2bb,
                              std::size_t& work_acc) {
  namespace core_aot = generativeqc::cc::df_uccsd_core_aot;
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_aot;
  const std::size_t oa = g.oa, ob = g.ob, va = g.va, vb = g.vb, n_aux = g.n_aux;

  std::vector<double> core_arena(core_aot::df_uccsd_core_primal_arena_elements(oa, ob, va, vb, 0),
                                 0.0);
  core_aot::df_uccsd_core_primal_Inputs cin{};
  cin.foo_a = g.foo_a.data();
  cin.foo_b = g.foo_b.data();
  cin.fov_a = g.fov_a.data();
  cin.fov_b = g.fov_b.data();
  cin.fvv_a = g.fvv_a.data();
  cin.fvv_b = g.fvv_b.data();
  cin.goooo_aa = g.goooo_aa.data();
  cin.goooo_ab = g.goooo_ab.data();
  cin.goooo_bb = g.goooo_bb.data();
  cin.gooov_aa = g.gooov_aa.data();
  cin.gooov_ab = g.gooov_ab.data();
  cin.gooov_ba = g.gooov_ba.data();
  cin.gooov_bb = g.gooov_bb.data();
  cin.goovv_aa = g.goovv_aa.data();
  cin.goovv_ab = g.goovv_ab.data();
  cin.goovv_bb = g.goovv_bb.data();
  cin.govov_aa = g.govov_aa.data();
  cin.govov_ab = g.govov_ab.data();
  cin.govov_ba = g.govov_ba.data();
  cin.govov_bb = g.govov_bb.data();
  cin.t1a = t1a.data();
  cin.t1b = t1b.data();
  cin.t2aa = t2aa.data();
  cin.t2ab = t2ab.data();
  cin.t2bb = t2bb.data();
  const auto cout = core_aot::run_df_uccsd_core_primal_cpu(
      oa, ob, va, vb, 0, cin, core_arena.data(), core_arena.size(), &dispatch_uccsd_gemm);
  work_acc += core_aot::df_uccsd_core_primal_contraction_work(oa, ob, va, vb, 0);
  e_conv_out = *cout.correlation_energy;
  r1a.assign(cout.r1a, cout.r1a + oa * va);
  r1b.assign(cout.r1b, cout.r1b + ob * vb);
  r2aa.assign(cout.r2aa, cout.r2aa + oa * oa * va * va);
  r2ab.assign(cout.r2ab, cout.r2ab + oa * ob * va * vb);
  r2bb.assign(cout.r2bb, cout.r2bb + ob * ob * vb * vb);

  if (n_aux > 0) {
    std::vector<double> tau_aa, tau_ab, tau_bb;
    build_uhf_tau(oa, ob, va, vb, t1a, t1b, t2aa, t2ab, t2bb, tau_aa, tau_ab, tau_bb);
    const std::size_t slice_max = std::min(aux_tile, n_aux);
    const std::size_t tile_arena_sz =
        std::max(ladder_aot::ucc_df_ladder_primal_arena_elements(oa, ob, va, vb, slice_max),
                 core_aot::df_uccsd_ovvv_tile_primal_arena_elements(oa, ob, va, vb, slice_max));
    std::vector<double> arena(tile_arena_sz, 0.0);
    for (std::size_t p0 = 0; p0 < n_aux; p0 += aux_tile) {
      const std::size_t ps = std::min(aux_tile, n_aux - p0);
      // 1. Auxiliary-tiled DF-factorized govvv terms (ZERO O(O V^3) allocation, #3602 §5.3).
      core_aot::df_uccsd_ovvv_tile_primal_Inputs oin{};
      oin.ba_ov = g.ba_ov.data() + p0 * oa * va;
      oin.ba_vv = g.ba_vv.data() + p0 * va * va;
      oin.bb_ov = g.bb_ov.data() + p0 * ob * vb;
      oin.bb_vv = g.bb_vv.data() + p0 * vb * vb;
      oin.t1a = t1a.data();
      oin.t1b = t1b.data();
      oin.t2aa = t2aa.data();
      oin.t2ab = t2ab.data();
      oin.t2bb = t2bb.data();
      const auto oout = core_aot::run_df_uccsd_ovvv_tile_primal_cpu(
          oa, ob, va, vb, ps, oin, arena.data(), arena.size(), &dispatch_uccsd_gemm);
      work_acc += core_aot::df_uccsd_ovvv_tile_primal_contraction_work(oa, ob, va, vb, ps);
      for (std::size_t k = 0; k < r1a.size(); ++k) r1a[k] += oout.r1a[k];
      for (std::size_t k = 0; k < r1b.size(); ++k) r1b[k] += oout.r1b[k];
      for (std::size_t k = 0; k < r2aa.size(); ++k) r2aa[k] += oout.r2aa[k];
      for (std::size_t k = 0; k < r2ab.size(); ++k) r2ab[k] += oout.r2ab[k];
      for (std::size_t k = 0; k < r2bb.size(); ++k) r2bb[k] += oout.r2bb[k];

      // 2. Auxiliary-tiled bare 4-virtual gvvvv ladder (ZERO O(V^4) allocation).
      ladder_aot::ucc_df_ladder_primal_Inputs lin{};
      lin.fit_left_alpha = g.ba_vv.data() + p0 * va * va;
      lin.fit_left_beta = g.bb_vv.data() + p0 * vb * vb;
      lin.raw_right_alpha = g.ba_vv.data() + p0 * va * va;
      lin.raw_right_beta = g.bb_vv.data() + p0 * vb * vb;
      lin.tau_aa = tau_aa.data();
      lin.tau_ab = tau_ab.data();
      lin.tau_bb = tau_bb.data();
      const auto lout = ladder_aot::run_ucc_df_ladder_primal_cpu(
          oa, ob, va, vb, ps, lin, arena.data(), arena.size(), &dispatch_uccsd_gemm);
      work_acc += ladder_aot::ucc_df_ladder_primal_contraction_work(oa, ob, va, vb, ps);
      for (std::size_t k = 0; k < r2aa.size(); ++k) r2aa[k] += lout.r2aa[k];
      for (std::size_t k = 0; k < r2ab.size(); ++k) r2ab[k] += lout.r2ab[k];
      for (std::size_t k = 0; k < r2bb.size(); ++k) r2bb[k] += lout.r2bb[k];
    }
  }
}

// Exact compiler-derived reverse-mode VJP of DF-UCCSD energy and residuals wrt amplitudes
// and optionally canonical integrals (`bg != nullptr`), using `df_uccsd_core_{amp,param}_vjp`
// and `ucc_df_ladder_{tau,factor}_vjp` (ZERO hand-written adjoints, ZERO O(V^4)!).
void uccsd_residual_vjp_aot(const UccsdIntegrals& g, const std::vector<double>& t1a,
                            const std::vector<double>& t1b, const std::vector<double>& t2aa,
                            const std::vector<double>& t2ab, const std::vector<double>& t2bb,
                            double bar_energy, const std::vector<double>& bar_r1a,
                            const std::vector<double>& bar_r1b, const std::vector<double>& bar_r2aa,
                            const std::vector<double>& bar_r2ab,
                            const std::vector<double>& bar_r2bb, std::size_t aux_tile,
                            std::vector<double>& bar_t1a, std::vector<double>& bar_t1b,
                            std::vector<double>& bar_t2aa, std::vector<double>& bar_t2ab,
                            std::vector<double>& bar_t2bb, UccsdIntegralCotangents* bg,
                            std::size_t& work_acc) {
  namespace core_aot = generativeqc::cc::df_uccsd_core_aot;
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_aot;
  const std::size_t oa = g.oa, ob = g.ob, va = g.va, vb = g.vb, n_aux = g.n_aux;
  const bool do_p = (bg != nullptr);

  {
    std::vector<double> amp_arena(core_aot::df_uccsd_core_amp_vjp_arena_elements(oa, ob, va, vb, 0),
                                  0.0);
    core_aot::df_uccsd_core_amp_vjp_Inputs ain{};
    ain.bar_correlation_energy = &bar_energy;
    ain.bar_r1a = bar_r1a.data();
    ain.bar_r1b = bar_r1b.data();
    ain.bar_r2aa = bar_r2aa.data();
    ain.bar_r2ab = bar_r2ab.data();
    ain.bar_r2bb = bar_r2bb.data();
    ain.foo_a = g.foo_a.data();
    ain.foo_b = g.foo_b.data();
    ain.fov_a = g.fov_a.data();
    ain.fov_b = g.fov_b.data();
    ain.fvv_a = g.fvv_a.data();
    ain.fvv_b = g.fvv_b.data();
    ain.goooo_aa = g.goooo_aa.data();
    ain.goooo_ab = g.goooo_ab.data();
    ain.goooo_bb = g.goooo_bb.data();
    ain.gooov_aa = g.gooov_aa.data();
    ain.gooov_ab = g.gooov_ab.data();
    ain.gooov_ba = g.gooov_ba.data();
    ain.gooov_bb = g.gooov_bb.data();
    ain.goovv_aa = g.goovv_aa.data();
    ain.goovv_ab = g.goovv_ab.data();
    ain.goovv_bb = g.goovv_bb.data();
    ain.govov_aa = g.govov_aa.data();
    ain.govov_ab = g.govov_ab.data();
    ain.govov_ba = g.govov_ba.data();
    ain.govov_bb = g.govov_bb.data();
    ain.t1a = t1a.data();
    ain.t1b = t1b.data();
    ain.t2aa = t2aa.data();
    ain.t2ab = t2ab.data();
    ain.t2bb = t2bb.data();
    const auto aout = core_aot::run_df_uccsd_core_amp_vjp_cpu(
        oa, ob, va, vb, 0, ain, amp_arena.data(), amp_arena.size(), &dispatch_uccsd_gemm);
    work_acc += core_aot::df_uccsd_core_amp_vjp_contraction_work(oa, ob, va, vb, 0);
    bar_t1a.assign(aout.bar_t1a, aout.bar_t1a + oa * va);
    bar_t1b.assign(aout.bar_t1b, aout.bar_t1b + ob * vb);
    bar_t2aa.assign(aout.bar_t2aa, aout.bar_t2aa + oa * oa * va * va);
    bar_t2ab.assign(aout.bar_t2ab, aout.bar_t2ab + oa * ob * va * vb);
    bar_t2bb.assign(aout.bar_t2bb, aout.bar_t2bb + ob * ob * vb * vb);
  }

  if (do_p) {
    std::vector<double> param_arena(
        core_aot::df_uccsd_core_param_vjp_arena_elements(oa, ob, va, vb, 0), 0.0);
    core_aot::df_uccsd_core_param_vjp_Inputs pin{};
    pin.bar_correlation_energy = &bar_energy;
    pin.bar_r1a = bar_r1a.data();
    pin.bar_r1b = bar_r1b.data();
    pin.bar_r2aa = bar_r2aa.data();
    pin.bar_r2ab = bar_r2ab.data();
    pin.bar_r2bb = bar_r2bb.data();
    pin.t1a = t1a.data();
    pin.t1b = t1b.data();
    pin.t2aa = t2aa.data();
    pin.t2ab = t2ab.data();
    pin.t2bb = t2bb.data();
    const auto pout = core_aot::run_df_uccsd_core_param_vjp_cpu(
        oa, ob, va, vb, 0, pin, param_arena.data(), param_arena.size(), &dispatch_uccsd_gemm);
    work_acc += core_aot::df_uccsd_core_param_vjp_contraction_work(oa, ob, va, vb, 0);
    auto accum = [](std::vector<double>& dst, const double* src) {
      for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
    };
    accum(bg->bar_foo_a, pout.bar_foo_a);
    accum(bg->bar_foo_b, pout.bar_foo_b);
    accum(bg->bar_fov_a, pout.bar_fov_a);
    accum(bg->bar_fov_b, pout.bar_fov_b);
    accum(bg->bar_fvv_a, pout.bar_fvv_a);
    accum(bg->bar_fvv_b, pout.bar_fvv_b);
    accum(bg->bar_goooo_aa, pout.bar_goooo_aa);
    accum(bg->bar_goooo_ab, pout.bar_goooo_ab);
    accum(bg->bar_goooo_bb, pout.bar_goooo_bb);
    accum(bg->bar_gooov_aa, pout.bar_gooov_aa);
    accum(bg->bar_gooov_ab, pout.bar_gooov_ab);
    accum(bg->bar_gooov_ba, pout.bar_gooov_ba);
    accum(bg->bar_gooov_bb, pout.bar_gooov_bb);
    accum(bg->bar_goovv_aa, pout.bar_goovv_aa);
    accum(bg->bar_goovv_ab, pout.bar_goovv_ab);
    accum(bg->bar_goovv_bb, pout.bar_goovv_bb);
    accum(bg->bar_govov_aa, pout.bar_govov_aa);
    accum(bg->bar_govov_ab, pout.bar_govov_ab);
    accum(bg->bar_govov_ba, pout.bar_govov_ba);
    accum(bg->bar_govov_bb, pout.bar_govov_bb);
  }

  if (n_aux > 0) {
    std::vector<double> tau_aa, tau_ab, tau_bb;
    if (do_p) {
      build_uhf_tau(oa, ob, va, vb, t1a, t1b, t2aa, t2ab, t2bb, tau_aa, tau_ab, tau_bb);
    }
    const std::size_t slice_max = std::min(aux_tile, n_aux);
    std::size_t tile_arena_sz =
        std::max(ladder_aot::ucc_df_ladder_tau_vjp_arena_elements(oa, ob, va, vb, slice_max),
                 core_aot::df_uccsd_ovvv_tile_amp_vjp_arena_elements(oa, ob, va, vb, slice_max));
    if (do_p) {
      tile_arena_sz = std::max(tile_arena_sz, ladder_aot::ucc_df_ladder_factor_vjp_arena_elements(
                                                  oa, ob, va, vb, slice_max));
      tile_arena_sz = std::max(
          tile_arena_sz,
          core_aot::df_uccsd_ovvv_tile_factor_vjp_arena_elements(oa, ob, va, vb, slice_max));
    }
    std::vector<double> arena(tile_arena_sz, 0.0);
    std::vector<double> bar_tau_aa(oa * oa * va * va, 0.0);
    std::vector<double> bar_tau_ab(oa * ob * va * vb, 0.0);
    std::vector<double> bar_tau_bb(ob * ob * vb * vb, 0.0);
    for (std::size_t p0 = 0; p0 < n_aux; p0 += aux_tile) {
      const std::size_t ps = std::min(aux_tile, n_aux - p0);
      // 1. Auxiliary-tiled DF-factorized govvv amplitude & factor VJPs (ZERO O(O V^3)).
      core_aot::df_uccsd_ovvv_tile_amp_vjp_Inputs oain{};
      oain.ba_ov = g.ba_ov.data() + p0 * oa * va;
      oain.ba_vv = g.ba_vv.data() + p0 * va * va;
      oain.bb_ov = g.bb_ov.data() + p0 * ob * vb;
      oain.bb_vv = g.bb_vv.data() + p0 * vb * vb;
      oain.bar_r1a = bar_r1a.data();
      oain.bar_r1b = bar_r1b.data();
      oain.bar_r2aa = bar_r2aa.data();
      oain.bar_r2ab = bar_r2ab.data();
      oain.bar_r2bb = bar_r2bb.data();
      oain.t1a = t1a.data();
      oain.t1b = t1b.data();
      oain.t2aa = t2aa.data();
      oain.t2ab = t2ab.data();
      oain.t2bb = t2bb.data();
      const auto oaout = core_aot::run_df_uccsd_ovvv_tile_amp_vjp_cpu(
          oa, ob, va, vb, ps, oain, arena.data(), arena.size(), &dispatch_uccsd_gemm);
      work_acc += core_aot::df_uccsd_ovvv_tile_amp_vjp_contraction_work(oa, ob, va, vb, ps);
      for (std::size_t k = 0; k < bar_t1a.size(); ++k) bar_t1a[k] += oaout.bar_t1a[k];
      for (std::size_t k = 0; k < bar_t1b.size(); ++k) bar_t1b[k] += oaout.bar_t1b[k];
      for (std::size_t k = 0; k < bar_t2aa.size(); ++k) bar_t2aa[k] += oaout.bar_t2aa[k];
      for (std::size_t k = 0; k < bar_t2ab.size(); ++k) bar_t2ab[k] += oaout.bar_t2ab[k];
      for (std::size_t k = 0; k < bar_t2bb.size(); ++k) bar_t2bb[k] += oaout.bar_t2bb[k];
      if (do_p) {
        core_aot::df_uccsd_ovvv_tile_factor_vjp_Inputs ofin{};
        ofin.ba_ov = oain.ba_ov;
        ofin.ba_vv = oain.ba_vv;
        ofin.bb_ov = oain.bb_ov;
        ofin.bb_vv = oain.bb_vv;
        ofin.bar_r1a = bar_r1a.data();
        ofin.bar_r1b = bar_r1b.data();
        ofin.bar_r2aa = bar_r2aa.data();
        ofin.bar_r2ab = bar_r2ab.data();
        ofin.bar_r2bb = bar_r2bb.data();
        ofin.t1a = t1a.data();
        ofin.t1b = t1b.data();
        ofin.t2aa = t2aa.data();
        ofin.t2ab = t2ab.data();
        ofin.t2bb = t2bb.data();
        const auto ofout = core_aot::run_df_uccsd_ovvv_tile_factor_vjp_cpu(
            oa, ob, va, vb, ps, ofin, arena.data(), arena.size(), &dispatch_uccsd_gemm);
        work_acc += core_aot::df_uccsd_ovvv_tile_factor_vjp_contraction_work(oa, ob, va, vb, ps);
        for (std::size_t k = 0; k < ps * oa * va; ++k) {
          bg->bar_ba_ov[p0 * oa * va + k] += ofout.bar_ba_ov[k];
        }
        for (std::size_t k = 0; k < ps * va * va; ++k) {
          bg->bar_ba_vv[p0 * va * va + k] += ofout.bar_ba_vv[k];
        }
        for (std::size_t k = 0; k < ps * ob * vb; ++k) {
          bg->bar_bb_ov[p0 * ob * vb + k] += ofout.bar_bb_ov[k];
        }
        for (std::size_t k = 0; k < ps * vb * vb; ++k) {
          bg->bar_bb_vv[p0 * vb * vb + k] += ofout.bar_bb_vv[k];
        }
      }

      // 2. Auxiliary-tiled bare 4-virtual gvvvv ladder VJPs.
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
        fin.tau_aa = tau_aa.data();
        fin.tau_ab = tau_ab.data();
        fin.tau_bb = tau_bb.data();
        const auto fout = ladder_aot::run_ucc_df_ladder_factor_vjp_cpu(
            oa, ob, va, vb, ps, fin, arena.data(), arena.size(), &dispatch_uccsd_gemm);
        work_acc += ladder_aot::ucc_df_ladder_factor_vjp_contraction_work(oa, ob, va, vb, ps);
        for (std::size_t k = 0; k < ps * va * va; ++k) {
          bg->bar_ba_vv[p0 * va * va + k] +=
              fout.bar_fit_left_alpha[k] + fout.bar_raw_right_alpha[k];
        }
        for (std::size_t k = 0; k < ps * vb * vb; ++k) {
          bg->bar_bb_vv[p0 * vb * vb + k] += fout.bar_fit_left_beta[k] + fout.bar_raw_right_beta[k];
        }
      }
    }
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < va; ++b) {
            const std::size_t idx = ((i * oa + j) * va + a) * va + b;
            const double wt = bar_tau_aa[idx];
            bar_t2aa[idx] += wt;
            if (wt != 0.0) {
              bar_t1a[i * va + a] += wt * t1a[j * va + b];
              bar_t1a[j * va + b] += wt * t1a[i * va + a];
              bar_t1a[i * va + b] -= wt * t1a[j * va + a];
              bar_t1a[j * va + a] -= wt * t1a[i * va + b];
            }
          }
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < vb; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
            const double wt = bar_tau_bb[idx];
            bar_t2bb[idx] += wt;
            if (wt != 0.0) {
              bar_t1b[i * vb + a] += wt * t1b[j * vb + b];
              bar_t1b[j * vb + b] += wt * t1b[i * vb + a];
              bar_t1b[i * vb + b] -= wt * t1b[j * vb + a];
              bar_t1b[j * vb + a] -= wt * t1b[i * vb + b];
            }
          }
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
            const double wt = bar_tau_ab[idx];
            bar_t2ab[idx] += wt;
            if (wt != 0.0) {
              bar_t1a[i * va + a] += wt * t1b[j * vb + b];
              bar_t1b[j * vb + b] += wt * t1a[i * va + a];
            }
          }
  }
}


}  // namespace generativeqc::f12::detail
