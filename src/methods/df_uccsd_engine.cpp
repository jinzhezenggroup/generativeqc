#include "methods/df_uccsd_engine.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/work_budget.hpp"
#include "integrals/s_integrals.hpp"
#include "molecule/nuclear_gradient.hpp"
#include "posthf/capacity.hpp"
#include "posthf/f12_ccsd_uhf_internal.hpp"
#include "posthf/f12_linear_solver_utils.hpp"
#include "posthf/f12_molecular.hpp"
#include "response/unrestricted.hpp"
#include "solver/diis.hpp"
#include "tensor/cpu_linalg.hpp"
#if GENERATIVEQC_HAS_CUDA
#include "posthf/f12_ccsd_cuda_kernels.hpp"
#endif

namespace generativeqc::methods::detail {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_seconds(Clock::time_point started) {
  return std::chrono::duration<double>(Clock::now() - started).count();
}

bool all_finite(std::span<const double> values) {
  return std::all_of(values.begin(), values.end(),
                     [](double value) { return std::isfinite(value); });
}

std::size_t choose_aux_tile(std::size_t n_aux) noexcept {
  if (n_aux == 0) return 1;
  return std::min<std::size_t>(n_aux, 64);
}

struct ActiveSpace {
  std::size_t oa{}, ob{}, va{}, vb{}, oa_full{}, ob_full{}, n_mo{}, n_aux{};
  std::vector<std::size_t> active_occ_a, active_occ_b;
  std::vector<double> eps_oa, eps_va, eps_ob, eps_vb;
  double minimum_denominator{std::numeric_limits<double>::infinity()};
};

/** Validate frozen-core bounds and every active 1e/2e orbital denominator. */
ActiveSpace validate_active_space(const hf::UnrestrictedPhysicalReference& ref,
                                  std::size_t frozen_core, std::size_t n_aux,
                                  double denominator_threshold) {
  ActiveSpace space;
  space.n_mo = ref.nbf;
  space.n_aux = n_aux;
  space.oa_full = ref.nocc[0];
  space.ob_full = ref.nocc[1];
  if (frozen_core > space.oa_full || frozen_core > space.ob_full)
    throw std::invalid_argument("frozen-core orbitals exceed occupied spin count");
  space.oa = space.oa_full - frozen_core;
  space.ob = space.ob_full - frozen_core;
  space.va = space.n_mo - space.oa_full;
  space.vb = space.n_mo - space.ob_full;
  space.active_occ_a.resize(space.oa);
  space.active_occ_b.resize(space.ob);
  std::iota(space.active_occ_a.begin(), space.active_occ_a.end(), frozen_core);
  std::iota(space.active_occ_b.begin(), space.active_occ_b.end(), frozen_core);
  space.eps_oa.resize(space.oa);
  space.eps_va.resize(space.va);
  space.eps_ob.resize(space.ob);
  space.eps_vb.resize(space.vb);
  for (std::size_t i = 0; i < space.oa; ++i)
    space.eps_oa[i] = ref.orbital_energies[0][space.active_occ_a[i]];
  for (std::size_t a = 0; a < space.va; ++a)
    space.eps_va[a] = ref.orbital_energies[0][space.oa_full + a];
  for (std::size_t i = 0; i < space.ob; ++i)
    space.eps_ob[i] = ref.orbital_energies[1][space.active_occ_b[i]];
  for (std::size_t a = 0; a < space.vb; ++a)
    space.eps_vb[a] = ref.orbital_energies[1][space.ob_full + a];

  auto check_denom = [&](double value) {
    if (!std::isfinite(value) || !(value < -denominator_threshold))
      throw std::invalid_argument("near-zero or non-negative DF-UCCSD orbital denominator");
    space.minimum_denominator = std::min(space.minimum_denominator, std::abs(value));
  };
  for (std::size_t i = 0; i < space.oa; ++i)
    for (std::size_t a = 0; a < space.va; ++a) check_denom(space.eps_oa[i] - space.eps_va[a]);
  for (std::size_t i = 0; i < space.ob; ++i)
    for (std::size_t a = 0; a < space.vb; ++a) check_denom(space.eps_ob[i] - space.eps_vb[a]);
  for (std::size_t i = 0; i < space.oa; ++i)
    for (std::size_t j = i + 1; j < space.oa; ++j)
      for (std::size_t a = 0; a < space.va; ++a)
        for (std::size_t b = a + 1; b < space.va; ++b)
          check_denom(space.eps_oa[i] + space.eps_oa[j] - space.eps_va[a] - space.eps_va[b]);
  for (std::size_t i = 0; i < space.ob; ++i)
    for (std::size_t j = i + 1; j < space.ob; ++j)
      for (std::size_t a = 0; a < space.vb; ++a)
        for (std::size_t b = a + 1; b < space.vb; ++b)
          check_denom(space.eps_ob[i] + space.eps_ob[j] - space.eps_vb[a] - space.eps_vb[b]);
  for (std::size_t i = 0; i < space.oa; ++i)
    for (std::size_t j = 0; j < space.ob; ++j)
      for (std::size_t a = 0; a < space.va; ++a)
        for (std::size_t b = 0; b < space.vb; ++b)
          check_denom(space.eps_oa[i] + space.eps_ob[j] - space.eps_va[a] - space.eps_vb[b]);
  if (!std::isfinite(space.minimum_denominator)) space.minimum_denominator = 0.0;
  return space;
}

/** Transpose [n_mo, n_mo, n_aux] -> [n_aux, n_mo, n_mo] for build_uccsd_integrals. */
std::vector<double> transpose_mo_aux_to_aux_mo(const std::vector<double>& factors, std::size_t n_mo,
                                               std::size_t n_aux) {
  const std::size_t nn = n_mo * n_mo;
  std::vector<double> out(n_aux * nn, 0.0);
  for (std::size_t pq = 0; pq < nn; ++pq) {
    const double* src = factors.data() + pq * n_aux;
    for (std::size_t p = 0; p < n_aux; ++p) out[p * nn + pq] = src[p];
  }
  return out;
}

/** Transpose [n_aux, n_mo, n_mo] -> [n_mo, n_mo, n_aux] for DensityFittedInteractionSource. */
std::vector<double> transpose_aux_mo_to_mo_aux(const std::vector<double>& cot, std::size_t n_mo,
                                               std::size_t n_aux) {
  const std::size_t nn = n_mo * n_mo;
  std::vector<double> out(nn * n_aux, 0.0);
  for (std::size_t p = 0; p < n_aux; ++p) {
    const double* src = cot.data() + p * nn;
    for (std::size_t pq = 0; pq < nn; ++pq) out[pq * n_aux + p] = src[pq];
  }
  return out;
}

/** Build active-space antisymmetrized spin-orbital DF-UCCSD integrals (no O(V^4) gvvvv). */
f12::detail::UccsdIntegrals build_active_integrals(
    const hf::UnrestrictedPhysicalReference& ref,
    const posthf::DensityFittedInteractionSource& fitted, const ActiveSpace& space,
    const tensor::CpuLinalgPlan& plan, std::array<std::vector<double>, 2>& fock_mo_out) {
  const std::size_t n = space.n_mo;
  std::vector<double> scratch(n * n, 0.0);
  for (unsigned s = 0; s < 2; ++s) {
    fock_mo_out[s].assign(n * n, 0.0);
    tensor::cpu_congruence('T', n, ref.coefficients[s].data(), ref.fock[s].data(),
                           fock_mo_out[s].data(), scratch.data());
  }
  const auto b_mo_a = transpose_mo_aux_to_aux_mo(fitted.spin_factors(0), n, space.n_aux);
  const auto b_mo_b = transpose_mo_aux_to_aux_mo(fitted.spin_factors(1), n, space.n_aux);
  return f12::detail::build_uccsd_integrals(space.active_occ_a, space.active_occ_b, space.oa_full,
                                            space.ob_full, space.va, space.vb, space.n_aux, n,
                                            fock_mo_out[0], fock_mo_out[1], b_mo_a, b_mo_b, plan);
}

#if GENERATIVEQC_HAS_CUDA
f12::detail::UccsdIntegralsView make_integrals_view(const f12::detail::UccsdIntegrals& g) {
  f12::detail::UccsdIntegralsView view{};
  view.oa = g.oa;
  view.ob = g.ob;
  view.va = g.va;
  view.vb = g.vb;
  view.n_aux = g.n_aux;
  view.foo_a = g.foo_a;
  view.fov_a = g.fov_a;
  view.fvv_a = g.fvv_a;
  view.foo_b = g.foo_b;
  view.fov_b = g.fov_b;
  view.fvv_b = g.fvv_b;
  view.goooo_aa = g.goooo_aa;
  view.goooo_bb = g.goooo_bb;
  view.goooo_ab = g.goooo_ab;
  view.gooov_aa = g.gooov_aa;
  view.gooov_bb = g.gooov_bb;
  view.gooov_ab = g.gooov_ab;
  view.gooov_ba = g.gooov_ba;
  view.goovv_aa = g.goovv_aa;
  view.goovv_bb = g.goovv_bb;
  view.goovv_ab = g.goovv_ab;
  view.govov_aa = g.govov_aa;
  view.govov_bb = g.govov_bb;
  view.govov_ab = g.govov_ab;
  view.govov_ba = g.govov_ba;
  view.ba_ov = g.ba_ov;
  view.ba_vv = g.ba_vv;
  view.bb_ov = g.bb_ov;
  view.bb_vv = g.bb_vv;
  return view;
}

f12::detail::UccsdIntegralCotangentsView make_cotangent_view(
    f12::detail::UccsdIntegralCotangents& bg) {
  f12::detail::UccsdIntegralCotangentsView view{};
  view.bar_foo_a = bg.bar_foo_a;
  view.bar_fov_a = bg.bar_fov_a;
  view.bar_fvv_a = bg.bar_fvv_a;
  view.bar_foo_b = bg.bar_foo_b;
  view.bar_fov_b = bg.bar_fov_b;
  view.bar_fvv_b = bg.bar_fvv_b;
  view.bar_goooo_aa = bg.bar_goooo_aa;
  view.bar_goooo_bb = bg.bar_goooo_bb;
  view.bar_goooo_ab = bg.bar_goooo_ab;
  view.bar_gooov_aa = bg.bar_gooov_aa;
  view.bar_gooov_bb = bg.bar_gooov_bb;
  view.bar_gooov_ab = bg.bar_gooov_ab;
  view.bar_gooov_ba = bg.bar_gooov_ba;
  view.bar_goovv_aa = bg.bar_goovv_aa;
  view.bar_goovv_bb = bg.bar_goovv_bb;
  view.bar_goovv_ab = bg.bar_goovv_ab;
  view.bar_govov_aa = bg.bar_govov_aa;
  view.bar_govov_bb = bg.bar_govov_bb;
  view.bar_govov_ab = bg.bar_govov_ab;
  view.bar_govov_ba = bg.bar_govov_ba;
  view.bar_ba_ov = bg.bar_ba_ov;
  view.bar_ba_vv = bg.bar_ba_vv;
  view.bar_bb_ov = bg.bar_bb_ov;
  view.bar_bb_vv = bg.bar_bb_vv;
  return view;
}
#endif

struct SpinAmplitudes {
  std::vector<double> t1a, t1b, t2aa, t2ab, t2bb;
};

double max_abs(const std::vector<double>& values) {
  double best = 0.0;
  for (double value : values) {
    if (!std::isfinite(value)) throw std::runtime_error("nonfinite DF-UCCSD residual");
    best = std::max(best, std::abs(value));
  }
  return best;
}

/** Packed antisymmetric amplitude vector layout for the Lambda linear solver. */
struct PackedLambdaLayout {
  std::size_t oa{}, ob{}, va{}, vb{};
  std::size_t s_t1a{}, s_t1b{}, p_aa{}, s_t2ab{}, p_bb{}, dim{};

  explicit PackedLambdaLayout(const ActiveSpace& s)
      : oa(s.oa),
        ob(s.ob),
        va(s.va),
        vb(s.vb),
        s_t1a(oa * va),
        s_t1b(ob * vb),
        p_aa((oa * (oa > 0 ? oa - 1 : 0) / 2) * (va * (va > 0 ? va - 1 : 0) / 2)),
        s_t2ab(oa * ob * va * vb),
        p_bb((ob * (ob > 0 ? ob - 1 : 0) / 2) * (vb * (vb > 0 ? vb - 1 : 0) / 2)),
        dim(s_t1a + s_t1b + p_aa + s_t2ab + p_bb) {}

  void unpack(std::span<const double> x, SpinAmplitudes& l) const {
    std::size_t off = 0;
    l.t1a.assign(x.begin() + static_cast<std::ptrdiff_t>(off),
                 x.begin() + static_cast<std::ptrdiff_t>(off + s_t1a));
    off += s_t1a;
    l.t1b.assign(x.begin() + static_cast<std::ptrdiff_t>(off),
                 x.begin() + static_cast<std::ptrdiff_t>(off + s_t1b));
    off += s_t1b;
    l.t2aa.assign(oa * oa * va * va, 0.0);
    std::size_t k = 0;
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = i + 1; j < oa; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = a + 1; b < va; ++b) {
            const double v = 0.25 * x[off + k++];
            l.t2aa[((i * oa + j) * va + a) * va + b] = v;
            l.t2aa[((j * oa + i) * va + a) * va + b] = -v;
            l.t2aa[((i * oa + j) * va + b) * va + a] = -v;
            l.t2aa[((j * oa + i) * va + b) * va + a] = v;
          }
    off += p_aa;
    l.t2ab.assign(x.begin() + static_cast<std::ptrdiff_t>(off),
                  x.begin() + static_cast<std::ptrdiff_t>(off + s_t2ab));
    off += s_t2ab;
    l.t2bb.assign(ob * ob * vb * vb, 0.0);
    k = 0;
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = i + 1; j < ob; ++j)
        for (std::size_t a = 0; a < vb; ++a)
          for (std::size_t b = a + 1; b < vb; ++b) {
            const double v = 0.25 * x[off + k++];
            l.t2bb[((i * ob + j) * vb + a) * vb + b] = v;
            l.t2bb[((j * ob + i) * vb + a) * vb + b] = -v;
            l.t2bb[((i * ob + j) * vb + b) * vb + a] = -v;
            l.t2bb[((j * ob + i) * vb + b) * vb + a] = v;
          }
  }

  void pack_grad(const SpinAmplitudes& g, std::span<double> out, double scale = 1.0) const {
    std::size_t off = 0;
    for (std::size_t k = 0; k < s_t1a; ++k) out[off + k] = scale * g.t1a[k];
    off += s_t1a;
    for (std::size_t k = 0; k < s_t1b; ++k) out[off + k] = scale * g.t1b[k];
    off += s_t1b;
    std::size_t idx = 0;
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = i + 1; j < oa; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = a + 1; b < va; ++b) {
            out[off + idx++] = scale * (g.t2aa[((i * oa + j) * va + a) * va + b] -
                                        g.t2aa[((j * oa + i) * va + a) * va + b] -
                                        g.t2aa[((i * oa + j) * va + b) * va + a] +
                                        g.t2aa[((j * oa + i) * va + b) * va + a]);
          }
    off += p_aa;
    for (std::size_t k = 0; k < s_t2ab; ++k) out[off + k] = scale * g.t2ab[k];
    off += s_t2ab;
    idx = 0;
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = i + 1; j < ob; ++j)
        for (std::size_t a = 0; a < vb; ++a)
          for (std::size_t b = a + 1; b < vb; ++b) {
            out[off + idx++] = scale * (g.t2bb[((i * ob + j) * vb + a) * vb + b] -
                                        g.t2bb[((j * ob + i) * vb + a) * vb + b] -
                                        g.t2bb[((i * ob + j) * vb + b) * vb + a] +
                                        g.t2bb[((j * ob + i) * vb + b) * vb + a]);
          }
  }

  std::vector<double> diagonal_preconditioner(const ActiveSpace& s) const {
    std::vector<double> diag(dim, 0.0);
    std::size_t off = 0;
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t a = 0; a < va; ++a)
        diag[off++] = std::max(std::abs(s.eps_va[a] - s.eps_oa[i]), 1.0e-2);
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t a = 0; a < vb; ++a)
        diag[off++] = std::max(std::abs(s.eps_vb[a] - s.eps_ob[i]), 1.0e-2);
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = i + 1; j < oa; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = a + 1; b < va; ++b)
            diag[off++] =
                std::max(std::abs(s.eps_va[a] + s.eps_va[b] - s.eps_oa[i] - s.eps_oa[j]), 1.0e-2);
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < vb; ++b)
            diag[off++] =
                std::max(std::abs(s.eps_va[a] + s.eps_vb[b] - s.eps_oa[i] - s.eps_ob[j]), 1.0e-2);
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = i + 1; j < ob; ++j)
        for (std::size_t a = 0; a < vb; ++a)
          for (std::size_t b = a + 1; b < vb; ++b)
            diag[off++] =
                std::max(std::abs(s.eps_vb[a] + s.eps_vb[b] - s.eps_ob[i] - s.eps_ob[j]), 1.0e-2);
    return diag;
  }
};

/** Compute symmetrized AO density D_corr[s] = symm(C_s * w_s * C_s^T). */
std::array<std::vector<double>, 2> symmetrized_ao_from_mo(
    const hf::UnrestrictedPhysicalReference& ref, const std::array<std::vector<double>, 2>& w_mo) {
  const std::size_t n = ref.nbf, n2 = n * n;
  std::array<std::vector<double>, 2> ao{std::vector<double>(n2, 0.0), std::vector<double>(n2, 0.0)};
  std::vector<double> tmp(n2, 0.0), scratch(n2, 0.0);
  for (unsigned s = 0; s < 2; ++s) {
    tensor::cpu_congruence('N', n, ref.coefficients[s].data(), w_mo[s].data(), tmp.data(),
                           scratch.data());
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = 0; q < n; ++q)
        ao[s][p * n + q] = 0.5 * (tmp[p * n + q] + tmp[q * n + p]);
  }
  return ao;
}

/** Assemble MO rotation gradient G[s][t, p] = (C_s^T dL/dC_s)[t, p] from DF factor
 * cotangents, explicit MO Fock weights w_corr, and optional HF reference weights. */
std::array<std::vector<double>, 2> build_mo_rotation_gradient(
    const hf::UnrestrictedPhysicalReference& ref, const scf::PreparedFockPlan& reference_plan,
    const std::array<std::vector<double>, 2>& fock_mo,
    const std::array<std::vector<double>, 2>& g_df_mo,
    const std::array<std::vector<double>, 2>& w_corr, bool include_hf_reference) {
  const std::size_t n = ref.nbf, n2 = n * n;
  auto grad = g_df_mo;
  // 1. Explicit C dependence of tr(w_corr^T C^T F_AO C): F_MO * (w_corr + w_corr^T).
  for (unsigned s = 0; s < 2; ++s) {
    for (std::size_t t = 0; t < n; ++t) {
      for (std::size_t p = 0; p < n; ++p) {
        double sum = 0.0;
        for (std::size_t q = 0; q < n; ++q)
          sum += fock_mo[s][t * n + q] * (w_corr[s][q * n + p] + w_corr[s][p * n + q]);
        grad[s][t * n + p] += sum;
      }
    }
    if (include_hf_reference) {
      const std::size_t no = ref.nocc[s];
      for (std::size_t t = 0; t < n; ++t)
        for (std::size_t i = 0; i < no; ++i) grad[s][t * n + i] += 2.0 * fock_mo[s][t * n + i];
    }
  }
  // 2. Occupied-density P(C_occ) dependence of tr(D_corr * (J(P) - K(P))).
  const auto d_corr_ao = symmetrized_ao_from_mo(ref, w_corr);
  auto jk = reference_plan.build(d_corr_ao[0], d_corr_ao[1]);
  std::array<std::vector<double>, 2> v_ao{std::vector<double>(n2, 0.0),
                                          std::vector<double>(n2, 0.0)};
  for (std::size_t k = 0; k < n2; ++k) {
    v_ao[0][k] = jk.coulomb[k] - jk.exchange_alpha[k];
    v_ao[1][k] = jk.coulomb[k] - jk.exchange_beta[k];
  }
  std::vector<double> v_mo(n2, 0.0), scratch(n2, 0.0);
  for (unsigned s = 0; s < 2; ++s) {
    tensor::cpu_congruence('T', n, ref.coefficients[s].data(), v_ao[s].data(), v_mo.data(),
                           scratch.data());
    const std::size_t no = ref.nocc[s];
    for (std::size_t t = 0; t < n; ++t)
      for (std::size_t i = 0; i < no; ++i) grad[s][t * n + i] += 2.0 * v_mo[t * n + i];
  }
  return grad;
}

/** Pull back DF-UCCSD(T) Fock & factor cotangents through UHF CPHF to nuclear forces (-dE/dR).
 *
 * Uses the polarization identity on `reference_plan.energy_derivative` so the
 * reference + Fock-response 2e derivative works identically for both DF-UHF
 * (`full_cuda`) and exact UHF (`correlation_cuda`) with zero O(N^4) AO tensors.
 */
std::vector<double> pullback_nuclear_forces(const DfUccsdRequest& req,
                                            const std::array<std::vector<double>, 2>& fock_mo,
                                            const f12::MolecularF12UhfRiCotangents& cot,
                                            const tensor::CpuLinalgPlan& plan,
                                            response::GmresResult& orbital_response_out) {
  const auto& ref = req.reference;
  const std::size_t n = ref.nbf, n2 = n * n, n_aux = req.fitted.naux();
  const auto& system = req.fitted.orbital();

  // 1. Pull back correlation DF factor cotangents B_MO -> raw A, metric root, and bar_C_df.
  std::vector<double> raw_bar(n2 * n_aux, 0.0), root_bar(n_aux * n_aux, 0.0);
  std::array<std::vector<double>, 2> g_df_mo{std::vector<double>(n2, 0.0),
                                             std::vector<double>(n2, 0.0)};
  for (unsigned s = 0; s < 2; ++s) {
    const auto seed = transpose_aux_mo_to_mo_aux(
        s == 0 ? cot.bar_b_mo_corr_alpha : cot.bar_b_mo_corr_beta, n, n_aux);
    const auto pb = req.fitted.pullback_factors(s, seed);
    for (std::size_t k = 0; k < raw_bar.size(); ++k) raw_bar[k] += pb.three_center[k];
    for (std::size_t k = 0; k < root_bar.size(); ++k) root_bar[k] += pb.inverse_root[k];
    // g_df_mo[s] = C_s^T * bar_C_df[s]
    tensor::cpu_gemm('T', 'N', n, n, n, ref.coefficients[s].data(), pb.coefficients.data(),
                     g_df_mo[s].data(), 1.0, 0.0, plan);
  }

  // 2. Start correlation MO Fock weights w_corr from pullback_uccsd_integrals.
  std::array<std::vector<double>, 2> w_corr{cot.bar_fock_alpha, cot.bar_fock_beta};

  // 3. Solve canonical same-space (oo & vv, including frozen-active oo) multipliers
  // before CPHF so their occupied-block J-K contributions enter the vo CPHF RHS.
  auto grad = build_mo_rotation_gradient(ref, req.reference_plan, fock_mo, g_df_mo, w_corr, false);
  for (unsigned s = 0; s < 2; ++s) {
    const std::size_t no = ref.nocc[s];
    for (auto block : std::array<std::array<std::size_t, 2>, 2>{{{0, no}, {no, n}}}) {
      for (std::size_t p = block[0]; p < block[1]; ++p) {
        for (std::size_t q = p + 1; q < block[1]; ++q) {
          const double gap = ref.orbital_energies[s][p] - ref.orbital_energies[s][q];
          const double asym = grad[s][p * n + q] - grad[s][q * n + p];
          if (std::abs(gap) <= 1.0e-9) {
            if (std::abs(asym) > 1.0e-8)
              throw std::runtime_error("nonstationary degenerate DF-UCCSD orbital subspace");
            continue;
          }
          const double z_pq = asym / gap;
          w_corr[s][p * n + q] -= 0.5 * z_pq;
          w_corr[s][q * n + p] -= 0.5 * z_pq;
        }
      }
    }
  }

  // 4. Recompute MO rotation gradient after same-space multipliers and solve CPHF Z-vector.
  grad = build_mo_rotation_gradient(ref, req.reference_plan, fock_mo, g_df_mo, w_corr, false);
  const std::size_t dim = ref.nocc[0] * (n - ref.nocc[0]) + ref.nocc[1] * (n - ref.nocc[1]);
  orbital_response_out = {};
  orbital_response_out.status = response::GmresStatus::initial_residual;
  if (dim > 0) {
    if (!req.orbital_problem || req.orbital_problem->dimension() != dim)
      throw std::invalid_argument("DF-UCCSD orbital response owner/dimension mismatch");
    std::vector<double> rhs(dim, 0.0), diag(dim, 0.0);
    std::size_t off = 0;
    for (unsigned s = 0; s < 2; ++s) {
      const std::size_t no = ref.nocc[s], nv = n - no;
      for (std::size_t i = 0; i < no; ++i)
        for (std::size_t a = 0; a < nv; ++a) {
          rhs[off + i * nv + a] = grad[s][(no + a) * n + i] - grad[s][i * n + (no + a)];
          diag[off + i * nv + a] = ref.orbital_energies[s][no + a] - ref.orbital_energies[s][i];
        }
      off += no * nv;
    }
    response::GmresOptions gmres_opts;
    gmres_opts.absolute_tolerance = 1.0e-12;
    gmres_opts.relative_tolerance = 1.0e-11;
    gmres_opts.max_workspace_bytes = req.options.max_bytes;
    const auto gmres_plan = response::prepare_response(*req.orbital_problem, gmres_opts);
    orbital_response_out =
        response::solve_response(gmres_plan, *req.orbital_problem, rhs, {}, diag);
    if (!orbital_response_out.converged())
      throw std::runtime_error("DF-UCCSD orbital CPHF response did not converge");
    off = 0;
    for (unsigned s = 0; s < 2; ++s) {
      const std::size_t no = ref.nocc[s], nv = n - no;
      for (std::size_t i = 0; i < no; ++i)
        for (std::size_t a = 0; a < nv; ++a)
          w_corr[s][(no + a) * n + i] -= orbital_response_out.solution[off + i * nv + a];
      off += no * nv;
    }
  }

  // 5. Verify full relaxed Lagrangian stationarity and form energy-weighted overlap W.
  grad = build_mo_rotation_gradient(ref, req.reference_plan, fock_mo, g_df_mo, w_corr, true);
  std::array<std::vector<double>, 2> overlap_mo{std::vector<double>(n2, 0.0),
                                                std::vector<double>(n2, 0.0)};
  double stationarity_residual = 0.0;
  for (unsigned s = 0; s < 2; ++s) {
    for (std::size_t p = 0; p < n; ++p)
      for (std::size_t q = 0; q < n; ++q) {
        const double g_pq = grad[s][p * n + q];
        const double g_qp = grad[s][q * n + p];
        if (!std::isfinite(g_pq) || !std::isfinite(g_qp))
          throw std::runtime_error("nonfinite DF-UCCSD relaxed Lagrangian gradient");
        overlap_mo[s][p * n + q] = -0.25 * (g_pq + g_qp);
        stationarity_residual = std::max(stationarity_residual, std::abs(g_pq - g_qp));
      }
  }
  if (!std::isfinite(stationarity_residual) || stationarity_residual > 1.0e-7)
    throw std::runtime_error("DF-UCCSD relaxed Lagrangian is not stationary");

  // 6. Contract 1e + overlap + nuclear repulsion derivatives.
  const auto d_corr_ao = symmetrized_ao_from_mo(ref, w_corr);
  std::vector<double> one_ao(n2, 0.0), ov_ao(n2, 0.0), tmp(n2, 0.0), scratch(n2, 0.0);
  for (unsigned s = 0; s < 2; ++s) {
    for (std::size_t k = 0; k < n2; ++k) one_ao[k] += ref.density[s][k] + d_corr_ao[s][k];
    tensor::cpu_congruence('N', n, ref.coefficients[s].data(), overlap_mo[s].data(), tmp.data(),
                           scratch.data());
    for (std::size_t k = 0; k < n2; ++k) ov_ao[k] += tmp[k];
  }
  std::vector<double> gradient;
  const std::size_t deriv_budget =
      req.cuda ? posthf::one_electron_response_capacity(system) : posthf::source_scratch_bytes;
  if (req.cuda) {
#if GENERATIVEQC_HAS_CUDA
    if (!req.backend.one_electron_gradient)
      throw std::invalid_argument("CUDA DF-UCCSD forces require an explicit integral backend");
    gradient = req.backend.one_electron_gradient(req.device, system, ov_ao, one_ao, deriv_budget);
    molecule::add_nuclear_repulsion_gradient(system, gradient);
#else
    throw std::invalid_argument("CUDA DF-UCCSD forces require a CUDA build");
#endif
  } else {
    gradient = integrals::contract_weighted_one_electron_derivative(system, ov_ao, one_ao, true);
  }

  // 7. Correlation 2e DF derivative (streamed on CUDA via DensityFittedInteractionSource).
  const auto df_corr_grad = req.fitted.nuclear_derivative(raw_bar, root_bar);
  for (std::size_t c = 0; c < gradient.size(); ++c) gradient[c] += df_corr_grad.at(c);

  // 8. Reference UHF + relaxed Fock 2e derivative via the exact polarization identity:
  //    Q_ref(P + D_corr) - Q_ref(D_corr) = Q_ref(P) + tr(D_corr * (J_ref(P) - K_ref(P))).
  std::vector<double> p_plus_d_a(n2, 0.0), p_plus_d_b(n2, 0.0);
  for (std::size_t k = 0; k < n2; ++k) {
    p_plus_d_a[k] = ref.density[0][k] + d_corr_ao[0][k];
    p_plus_d_b[k] = ref.density[1][k] + d_corr_ao[1][k];
  }
  const auto q_sum = req.reference_plan.energy_derivative(p_plus_d_a, p_plus_d_b);
  const auto q_d = req.reference_plan.energy_derivative(d_corr_ao[0], d_corr_ao[1]);
  for (std::size_t c = 0; c < gradient.size(); ++c) gradient[c] += q_sum.at(c) - q_d.at(c);

  if (!all_finite(gradient)) throw std::runtime_error("nonfinite DF-UCCSD analytic force");
  for (double& value : gradient) value = -value;
  return gradient;
}

/** Active-space antisymmetrized DF-UCCSD ERI + factor element count (zero O(V^4)/O(OV^3)). */
std::size_t df_uccsd_integral_elements(std::size_t oa, std::size_t ob, std::size_t va,
                                       std::size_t vb, std::size_t naux) {
  std::size_t int_elems = 0;
  auto add_e = [&](std::size_t v) { int_elems = posthf::checked_add(int_elems, v); };
  auto mul = [](std::size_t a, std::size_t b) { return posthf::checked_mul(a, b); };
  add_e(mul(oa, oa) + mul(oa, va) + mul(va, va) + mul(ob, ob) + mul(ob, vb) + mul(vb, vb));
  add_e(mul(mul(oa, oa), mul(oa, oa)) + mul(mul(ob, ob), mul(ob, ob)) +
        mul(mul(oa, ob), mul(oa, ob)));
  add_e(mul(mul(oa, oa), mul(oa, va)) + mul(mul(ob, ob), mul(ob, vb)) +
        mul(mul(oa, ob), mul(oa, vb)) + mul(mul(ob, oa), mul(ob, va)));
  add_e(mul(mul(oa, oa), mul(va, va)) + mul(mul(ob, ob), mul(vb, vb)) +
        mul(mul(oa, ob), mul(va, vb)));
  add_e(mul(mul(oa, va), mul(oa, va)) + mul(mul(ob, vb), mul(ob, vb)) +
        mul(mul(oa, vb), mul(oa, vb)) + mul(mul(ob, va), mul(ob, va)));
  add_e(
      mul(naux, mul(oa, oa) + mul(oa, va) + mul(va, va) + mul(ob, ob) + mul(ob, vb) + mul(vb, vb)));
  return int_elems;
}

/** Active-space T1/T2 spin-amplitude element count. */
std::size_t df_uccsd_amplitude_elements(std::size_t oa, std::size_t ob, std::size_t va,
                                        std::size_t vb) {
  auto mul = [](std::size_t a, std::size_t b) { return posthf::checked_mul(a, b); };
  return posthf::checked_add(posthf::checked_add(mul(oa, va), mul(ob, vb)),
                             posthf::checked_add(posthf::checked_add(mul(mul(oa, oa), mul(va, va)),
                                                                     mul(mul(ob, ob), mul(vb, vb))),
                                                 mul(mul(oa, ob), mul(va, vb))));
}

/** Peak temporary numeric workspace (bytes) owned by the active (T) backend sectors. */
std::size_t df_uccsd_triples_workspace_bytes(std::size_t oa, std::size_t ob, std::size_t va,
                                             std::size_t vb, bool compute_forces, bool cuda) {
  auto mul = [](std::size_t a, std::size_t b) { return posthf::checked_mul(a, b); };
  std::size_t peak_slab = 0;
  if (oa >= 3 && va >= 3) peak_slab = std::max(peak_slab, mul(mul(va, va), va));
  if (ob >= 3 && vb >= 3) peak_slab = std::max(peak_slab, mul(mul(vb, vb), vb));
  if (oa >= 2 && ob >= 1 && va >= 2 && vb >= 1)
    peak_slab = std::max(peak_slab, mul(mul(va, va), vb));
  if (oa >= 1 && ob >= 2 && va >= 1 && vb >= 2)
    peak_slab = std::max(peak_slab, mul(mul(va, vb), vb));
  if (peak_slab == 0) return 0U;
  // CPU spin-blocked sectors hold 3 occupied integral slabs + 1 transform slab
  // (excluding generated AOT arenas and force cotangents); CUDA holds 1 (primal)
  // or 2 (forward+VJP) device V^3 scratch slabs.
  const std::size_t slabs = cuda ? (compute_forces ? 2U : 1U) : 4U;
  return mul(sizeof(double), mul(slabs, peak_slab));
}

/** Semantic contraction work for the DF-UCCSD / spin-blocked (T) schedule. */
std::uint64_t df_uccsd_contraction_work(std::size_t oa, std::size_t ob, std::size_t va,
                                        std::size_t vb, std::size_t naux,
                                        const cc::SolverOptions& options, bool triples,
                                        bool compute_forces) {
  auto add = [](std::uint64_t a, std::uint64_t b) { return core::checked_work_add(a, b); };
  auto mul = [](std::uint64_t a, std::uint64_t b) { return core::checked_work_mul(a, b); };
  const std::uint64_t oa2 = mul(oa, oa), ob2 = mul(ob, ob), oab = mul(oa, ob);
  const std::uint64_t va2 = mul(va, va), vb2 = mul(vb, vb), vab = mul(va, vb);
  // Per-iteration DF-UCCSD work: factorized PPL + ring/ladder contractions.
  std::uint64_t per_iter =
      add(add(mul(oa2, mul(va2, va2)), mul(ob2, mul(vb2, vb2))), mul(oab, mul(va2, vb2)));
  per_iter = add(per_iter, mul(naux, add(add(mul(oa2, va2), mul(ob2, vb2)), mul(oab, vab))));
  const std::uint64_t eval_ceiling = add(options.max_iterations, 1U);
  std::uint64_t work = mul(per_iter, compute_forces ? mul(2U, eval_ceiling) : eval_ceiling);
  if (triples) {
    std::uint64_t triples_work = 0;
    if (oa >= 3 && va >= 3) {
      const std::uint64_t n_aaa = (static_cast<std::uint64_t>(oa) * (oa - 1) * (oa - 2)) / 6;
      triples_work = add(triples_work, mul(mul(n_aaa, mul(va2, va)), add(oa, va)));
    }
    if (ob >= 3 && vb >= 3) {
      const std::uint64_t n_bbb = (static_cast<std::uint64_t>(ob) * (ob - 1) * (ob - 2)) / 6;
      triples_work = add(triples_work, mul(mul(n_bbb, mul(vb2, vb)), add(ob, vb)));
    }
    if (oa >= 2 && ob >= 1 && va >= 2 && vb >= 1) {
      const std::uint64_t n_aab = mul((static_cast<std::uint64_t>(oa) * (oa - 1)) / 2, ob);
      triples_work =
          add(triples_work, mul(mul(n_aab, mul(va2, vb)), add(add(oa, ob), add(va, vb))));
    }
    if (oa >= 1 && ob >= 2 && va >= 1 && vb >= 2) {
      const std::uint64_t n_abb = mul(oa, (static_cast<std::uint64_t>(ob) * (ob - 1)) / 2);
      triples_work =
          add(triples_work, mul(mul(n_abb, mul(va, vb2)), add(add(oa, ob), add(va, vb))));
    }
    work = add(work, compute_forces ? mul(2U, triples_work) : triples_work);
  }
  return work;
}

}  // namespace

std::size_t estimate_df_uccsd_capacity(std::size_t nbf, std::size_t naux, std::size_t alpha,
                                       std::size_t beta, std::size_t frozen_core,
                                       const cc::SolverOptions& options, bool triples,
                                       bool compute_forces, bool cuda,
                                       std::size_t reference_capacity) {
  if (!nbf || !naux || alpha > nbf || beta > nbf || frozen_core > alpha || frozen_core > beta)
    throw std::invalid_argument("invalid DF-UCCSD spin/frozen-core populations");
  cc::validate_options(options);
  const std::size_t oa = alpha - frozen_core;
  const std::size_t ob = beta - frozen_core;
  const std::size_t va = nbf - alpha;
  const std::size_t vb = nbf - beta;
  const std::size_t aux_tile = choose_aux_tile(naux);
  auto mul = [](std::size_t a, std::size_t b) { return posthf::checked_mul(a, b); };

  const std::size_t int_elems = df_uccsd_integral_elements(oa, ob, va, vb, naux);
  const std::size_t amp_elems = df_uccsd_amplitude_elements(oa, ob, va, vb);
  const std::size_t diis_depth = options.diis_size ? options.diis_size : 8U;
  const std::size_t host_amp_elems = mul(amp_elems, posthf::checked_add(6, 2 * diis_depth));
  const std::size_t ladder_tile_elems =
      mul(aux_tile, posthf::checked_add(mul(va, va), mul(vb, vb)));
  const std::size_t triples_elems =
      triples ? (df_uccsd_triples_workspace_bytes(oa, ob, va, vb, compute_forces, cuda) /
                 sizeof(double))
              : 0U;
  const std::size_t factor_transpose_elems = mul(2U, mul(naux, mul(nbf, nbf)));
  std::size_t total_elems = posthf::checked_add(
      mul(compute_forces ? 2U : 1U, int_elems),
      posthf::checked_add(
          host_amp_elems,
          posthf::checked_add(ladder_tile_elems,
                              posthf::checked_add(triples_elems, factor_transpose_elems))));
  if (cuda) {
    // Device-resident copy of integrals, amplitudes, and active AOT/triples scratch.
    total_elems = posthf::checked_add(
        total_elems,
        posthf::checked_add(
            mul(compute_forces ? 2U : 1U, int_elems),
            posthf::checked_add(mul(compute_forces ? 5U : 3U, amp_elems), triples_elems)));
  }
  const std::size_t capacity =
      posthf::checked_add(reference_capacity, posthf::checked_mul(sizeof(double), total_elems));
  if (capacity > options.max_bytes)
    throw std::length_error("DF-UCCSD endpoint exceeds numeric memory budget");
  const std::uint64_t estimated_work =
      df_uccsd_contraction_work(oa, ob, va, vb, naux, options, triples, compute_forces);
  core::admit_correlation_work(triples ? "df_uccsd_t" : "df_uccsd", estimated_work, capacity, nbf,
                               alpha, beta, options.max_iterations);
  return capacity;
}

DfUccsdResult run_df_uccsd(const DfUccsdRequest& req) {
  const auto started = Clock::now();
  const auto& ref = req.reference;
  const std::size_t n_aux = req.fitted.naux();
  const auto space =
      validate_active_space(ref, req.frozen_core, n_aux, req.options.denominator_threshold);
  const std::size_t aux_tile = choose_aux_tile(n_aux);

  DfUccsdResult out;
  out.minimum_denominator = space.minimum_denominator;
  out.numeric_capacity_bytes = estimate_df_uccsd_capacity(
      ref.nbf, n_aux, ref.nocc[0], ref.nocc[1], req.frozen_core, req.options, req.triples,
      req.compute_forces, req.cuda, req.charged_reference_capacity);

  const tensor::CpuLinalgPlan plan{};
  f12::detail::ScopedUccsdLinalgPlan scoped_plan(plan);

  // Zero-correlation edge cases (zero active electrons or zero virtual orbitals):
  // exact CCSD(T) correlation energy is 0 and forces equal the UHF reference force.
  const bool has_doubles = (space.oa >= 2 && space.va >= 2) || (space.ob >= 2 && space.vb >= 2) ||
                           (space.oa >= 1 && space.ob >= 1 && space.va >= 1 && space.vb >= 1);
  const bool has_singles = (space.oa >= 1 && space.va >= 1) || (space.ob >= 1 && space.vb >= 1);
  if (!has_singles && !has_doubles) {
    out.converged = true;
    out.t1_diagnostic = cc::compute_unrestricted_t1_diagnostic(space.oa, space.ob, {}, {});
    out.problem_seconds = elapsed_seconds(started);
    if (req.compute_forces) {
      std::array<std::vector<double>, 2> fock_mo;
      std::vector<double> scratch(ref.nbf * ref.nbf, 0.0);
      for (unsigned s = 0; s < 2; ++s) {
        fock_mo[s].assign(ref.nbf * ref.nbf, 0.0);
        tensor::cpu_congruence('T', ref.nbf, ref.coefficients[s].data(), ref.fock[s].data(),
                               fock_mo[s].data(), scratch.data());
      }
      f12::MolecularF12UhfRiCotangents zero_cot;
      zero_cot.bar_fock_alpha.assign(ref.nbf * ref.nbf, 0.0);
      zero_cot.bar_fock_beta.assign(ref.nbf * ref.nbf, 0.0);
      zero_cot.bar_b_mo_corr_alpha.assign(n_aux * ref.nbf * ref.nbf, 0.0);
      zero_cot.bar_b_mo_corr_beta.assign(n_aux * ref.nbf * ref.nbf, 0.0);
      out.forces = pullback_nuclear_forces(req, fock_mo, zero_cot, plan, out.orbital_response);
    }
    return out;
  }

  std::array<std::vector<double>, 2> fock_mo;
  const auto g = build_active_integrals(ref, req.fitted, space, plan, fock_mo);
  out.problem_seconds = elapsed_seconds(started);

#if GENERATIVEQC_HAS_CUDA
  std::unique_ptr<f12::detail::UhfCcsdCudaEngine> cuda_engine;
  if (req.cuda) {
    const auto view = make_integrals_view(g);
    const std::size_t dev_bytes = f12::detail::UhfCcsdCudaEngine::estimate_device_bytes(
        view, aux_tile, req.compute_forces, req.triples);
    const std::size_t total_cap = posthf::checked_add(req.charged_reference_capacity, dev_bytes);
    if (total_cap > req.options.max_bytes)
      throw std::length_error("CUDA DF-UCCSD engine exceeds numeric memory budget");
    out.numeric_capacity_bytes = std::max(out.numeric_capacity_bytes, total_cap);
    cuda_engine = std::make_unique<f12::detail::UhfCcsdCudaEngine>(req.device, view);
    // build_active_integrals assembled MO blocks on host and UhfCcsdCudaEngine uploaded them.
    out.mo_host_staged = true;
  }
#endif

  std::size_t work_acc = 0;
  auto eval_res = [&](const SpinAmplitudes& amp, double& e_out, SpinAmplitudes& res) {
    ++out.graph_calls;
#if GENERATIVEQC_HAS_CUDA
    if (cuda_engine) {
      cuda_engine->eval_residuals(amp.t1a, amp.t1b, amp.t2aa, amp.t2ab, amp.t2bb, aux_tile, e_out,
                                  res.t1a, res.t1b, res.t2aa, res.t2ab, res.t2bb, work_acc);
      return;
    }
#endif
    f12::detail::eval_uccsd_residuals_aot(g, amp.t1a, amp.t1b, amp.t2aa, amp.t2ab, amp.t2bb,
                                          aux_tile, e_out, res.t1a, res.t1b, res.t2aa, res.t2ab,
                                          res.t2bb, work_acc);
  };

  auto eval_vjp = [&](const SpinAmplitudes& amp, double bar_e, const SpinAmplitudes& bar_r,
                      SpinAmplitudes& bar_t, f12::detail::UccsdIntegralCotangents* bg) {
#if GENERATIVEQC_HAS_CUDA
    if (cuda_engine) {
      std::optional<f12::detail::UccsdIntegralCotangentsView> bg_v;
      if (bg != nullptr) bg_v.emplace(make_cotangent_view(*bg));
      cuda_engine->eval_residual_vjp(amp.t1a, amp.t1b, amp.t2aa, amp.t2ab, amp.t2bb, bar_e,
                                     bar_r.t1a, bar_r.t1b, bar_r.t2aa, bar_r.t2ab, bar_r.t2bb,
                                     aux_tile, bar_t.t1a, bar_t.t1b, bar_t.t2aa, bar_t.t2ab,
                                     bar_t.t2bb, bg_v ? &(*bg_v) : nullptr, work_acc);
      return;
    }
#endif
    f12::detail::uccsd_residual_vjp_aot(g, amp.t1a, amp.t1b, amp.t2aa, amp.t2ab, amp.t2bb, bar_e,
                                        bar_r.t1a, bar_r.t1b, bar_r.t2aa, bar_r.t2ab, bar_r.t2bb,
                                        aux_tile, bar_t.t1a, bar_t.t1b, bar_t.t2aa, bar_t.t2ab,
                                        bar_t.t2bb, bg, work_acc);
  };

  // Initialize T1 = 0 and T2 = MP2 amplitudes on the active space.
  const std::size_t oa = space.oa, ob = space.ob, va = space.va, vb = space.vb;
  SpinAmplitudes amp;
  amp.t1a.assign(oa * va, 0.0);
  amp.t1b.assign(ob * vb, 0.0);
  amp.t2aa.assign(oa * oa * va * va, 0.0);
  amp.t2ab.assign(oa * ob * va * vb, 0.0);
  amp.t2bb.assign(ob * ob * vb * vb, 0.0);
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b) {
          const std::size_t idx = ((i * oa + j) * va + a) * va + b;
          amp.t2aa[idx] = g.goovv_aa[idx] /
                          (space.eps_oa[i] + space.eps_oa[j] - space.eps_va[a] - space.eps_va[b]);
        }
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
          amp.t2ab[idx] = g.goovv_ab[idx] /
                          (space.eps_oa[i] + space.eps_ob[j] - space.eps_va[a] - space.eps_vb[b]);
        }
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b) {
          const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
          amp.t2bb[idx] = g.goovv_bb[idx] /
                          (space.eps_ob[i] + space.eps_ob[j] - space.eps_vb[a] - space.eps_vb[b]);
        }

  // Primal DF-UCCSD Jacobi + DIIS iterations.
  const auto solve_started = Clock::now();
  const std::size_t full_sz =
      amp.t1a.size() + amp.t1b.size() + amp.t2aa.size() + amp.t2ab.size() + amp.t2bb.size();
  const std::size_t max_diis = req.options.diis_size;
  const double mix = 1.0 - req.options.damping;
  const double shift = req.options.level_shift;
  std::optional<solver::Diis> diis;
  if (max_diis >= 2 && full_sz > 0) diis.emplace(static_cast<unsigned>(max_diis), full_sz);
  double prev_e = std::numeric_limits<double>::quiet_NaN();
  SpinAmplitudes res;

  // Primal DF-UCCSD Jacobi + DIIS iterations: evaluate the initial state and
  // re-evaluate after every permitted update (including update #max_iterations).
  for (std::size_t update = 0;; ++update) {
    const auto iter_started = Clock::now();
    double e_conv = 0.0;
    eval_res(amp, e_conv, res);
    out.iteration_seconds += elapsed_seconds(iter_started);
    if (!std::isfinite(e_conv)) throw std::runtime_error("nonfinite DF-UCCSD energy");

    out.singles_residual = std::max(max_abs(res.t1a), max_abs(res.t1b));
    out.doubles_residual = std::max({max_abs(res.t2aa), max_abs(res.t2ab), max_abs(res.t2bb)});
    out.energy_change =
        std::isfinite(prev_e) ? std::abs(e_conv - prev_e) : std::numeric_limits<double>::infinity();
    prev_e = e_conv;
    out.correlation_energy = e_conv;

    if (std::max(out.singles_residual, out.doubles_residual) <= req.options.residual_tolerance &&
        out.energy_change <= req.options.energy_tolerance) {
      out.converged = true;
      break;
    }
    if (update == req.options.max_iterations) break;
    out.iterations = update + 1;

    std::vector<double> step(full_sz, 0.0);
    std::size_t off = 0;
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t a = 0; a < va; ++a) {
        const std::size_t ia = i * va + a;
        const double dt = mix * res.t1a[ia] / (space.eps_oa[i] - space.eps_va[a] - shift);
        amp.t1a[ia] += dt;
        step[off + ia] = dt;
      }
    off += amp.t1a.size();
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t a = 0; a < vb; ++a) {
        const std::size_t ia = i * vb + a;
        const double dt = mix * res.t1b[ia] / (space.eps_ob[i] - space.eps_vb[a] - shift);
        amp.t1b[ia] += dt;
        step[off + ia] = dt;
      }
    off += amp.t1b.size();
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < va; ++b) {
            const std::size_t idx = ((i * oa + j) * va + a) * va + b;
            const double dt =
                mix * res.t2aa[idx] /
                (space.eps_oa[i] + space.eps_oa[j] - space.eps_va[a] - space.eps_va[b] - shift);
            amp.t2aa[idx] += dt;
            step[off + idx] = dt;
          }
    off += amp.t2aa.size();
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
            const double dt =
                mix * res.t2ab[idx] /
                (space.eps_oa[i] + space.eps_ob[j] - space.eps_va[a] - space.eps_vb[b] - shift);
            amp.t2ab[idx] += dt;
            step[off + idx] = dt;
          }
    off += amp.t2ab.size();
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < vb; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
            const double dt =
                mix * res.t2bb[idx] /
                (space.eps_ob[i] + space.eps_ob[j] - space.eps_vb[a] - space.eps_vb[b] - shift);
            amp.t2bb[idx] += dt;
            step[off + idx] = dt;
          }

    if (!all_finite(step)) throw std::runtime_error("nonfinite DF-UCCSD amplitude update");

    if (diis) {
      std::vector<double> state_vec(full_sz, 0.0);
      auto it = state_vec.begin();
      it = std::copy(amp.t1a.begin(), amp.t1a.end(), it);
      it = std::copy(amp.t1b.begin(), amp.t1b.end(), it);
      it = std::copy(amp.t2aa.begin(), amp.t2aa.end(), it);
      it = std::copy(amp.t2ab.begin(), amp.t2ab.end(), it);
      std::copy(amp.t2bb.begin(), amp.t2bb.end(), it);
      const auto updated = diis->update_with_status(std::move(state_vec), std::move(step));
      if (updated.modified) {
        const double* sv = updated.vector.data();
        std::size_t k = 0;
        for (double& v : amp.t1a) v = sv[k++];
        for (double& v : amp.t1b) v = sv[k++];
        for (double& v : amp.t2aa) v = sv[k++];
        for (double& v : amp.t2ab) v = sv[k++];
        for (double& v : amp.t2bb) v = sv[k++];
      }
    }
  }
  diis.reset();
  out.solver_seconds = elapsed_seconds(solve_started);
  if (!out.converged) return out;
  out.t1_diagnostic = cc::compute_unrestricted_t1_diagnostic(oa, ob, amp.t1a, amp.t1b);

  // Spin-blocked perturbative (T) triples (and optional triples VJP in one pass for forces).
  std::optional<f12::detail::UccsdIntegralCotangents> bg;
  SpinAmplitudes grad_t;
  if (req.compute_forces) {
    bg.emplace(g);
    grad_t.t1a.assign(amp.t1a.size(), 0.0);
    grad_t.t1b.assign(amp.t1b.size(), 0.0);
    grad_t.t2aa.assign(amp.t2aa.size(), 0.0);
    grad_t.t2ab.assign(amp.t2ab.size(), 0.0);
    grad_t.t2bb.assign(amp.t2bb.size(), 0.0);
  }

  if (req.triples) {
    const auto triples_started = Clock::now();
    out.triples_workspace_bytes =
        df_uccsd_triples_workspace_bytes(oa, ob, va, vb, req.compute_forces, req.cuda);
    f12::detail::UhfTriplesEvalResult t_res{};
    std::vector<double> w_occ_a(oa, 1.0), w_occ_b(ob, 1.0);
    f12::detail::UhfTriplesAdjoint t_adj{};
    if (req.compute_forces) {
      t_adj.bar_t1a.assign(amp.t1a.size(), 0.0);
      t_adj.bar_t1b.assign(amp.t1b.size(), 0.0);
      t_adj.bar_t2aa.assign(amp.t2aa.size(), 0.0);
      t_adj.bar_t2ab.assign(amp.t2ab.size(), 0.0);
      t_adj.bar_t2bb.assign(amp.t2bb.size(), 0.0);
      t_adj.bg = &(*bg);
      t_adj.w_occ_alpha = w_occ_a;
      t_adj.w_occ_beta = w_occ_b;
    }
#if GENERATIVEQC_HAS_CUDA
    if (cuda_engine) {
      std::optional<f12::detail::UccsdIntegralCotangentsView> bg_v;
      if (req.compute_forces) bg_v.emplace(make_cotangent_view(*bg));
      cuda_engine->eval_triples(
          space.eps_oa, space.eps_va, space.eps_ob, space.eps_vb, amp.t1a, amp.t1b, amp.t2aa,
          amp.t2ab, amp.t2bb, g.fov_a, g.fov_b,
          req.compute_forces ? f12::detail::UhfTriplesPass::EnergyAndWeightedAdjoint
                             : f12::detail::UhfTriplesPass::Energy,
          req.compute_forces ? std::span<const double>(w_occ_a) : std::span<const double>{},
          req.compute_forces ? std::span<const double>(w_occ_b) : std::span<const double>{},
          t_res.e_total, t_res.sector_energies, t_res.sector_triples, t_res.e_occ_alpha,
          t_res.e_occ_beta, req.compute_forces ? &t_adj.bar_t1a : nullptr,
          req.compute_forces ? &t_adj.bar_t1b : nullptr,
          req.compute_forces ? &t_adj.bar_t2aa : nullptr,
          req.compute_forces ? &t_adj.bar_t2ab : nullptr,
          req.compute_forces ? &t_adj.bar_t2bb : nullptr, bg_v ? &(*bg_v) : nullptr, t_res.work);
    } else
#endif
    {
      t_res = f12::detail::run_uhf_spin_blocked_triples(
          g, space.eps_oa, space.eps_va, space.eps_ob, space.eps_vb, amp.t1a, amp.t1b, amp.t2aa,
          amp.t2ab, amp.t2bb, req.compute_forces ? &t_adj : nullptr, plan);
    }
    out.triples_seconds = elapsed_seconds(triples_started);
    if (!std::isfinite(t_res.e_total))
      throw std::runtime_error("nonfinite DF-UCCSD(T) triples energy");
    out.triples_energy = t_res.e_total;
    double total_triples = 0.0;
    for (double count : t_res.sector_triples) total_triples += count;
    out.triples_count = static_cast<std::size_t>(total_triples);
    if (req.compute_forces) {
      for (std::size_t k = 0; k < grad_t.t1a.size(); ++k) grad_t.t1a[k] += t_adj.bar_t1a[k];
      for (std::size_t k = 0; k < grad_t.t1b.size(); ++k) grad_t.t1b[k] += t_adj.bar_t1b[k];
      for (std::size_t k = 0; k < grad_t.t2aa.size(); ++k) grad_t.t2aa[k] += t_adj.bar_t2aa[k];
      for (std::size_t k = 0; k < grad_t.t2ab.size(); ++k) grad_t.t2ab[k] += t_adj.bar_t2ab[k];
      for (std::size_t k = 0; k < grad_t.t2bb.size(); ++k) grad_t.t2bb[k] += t_adj.bar_t2bb[k];
    }
  }

  if (!req.compute_forces) return out;

  // Analytic forces: energy VJP -> Lambda solve -> integral VJP -> CPHF -> nuclear derivatives.
  SpinAmplitudes zero_r;
  zero_r.t1a.assign(amp.t1a.size(), 0.0);
  zero_r.t1b.assign(amp.t1b.size(), 0.0);
  zero_r.t2aa.assign(amp.t2aa.size(), 0.0);
  zero_r.t2ab.assign(amp.t2ab.size(), 0.0);
  zero_r.t2bb.assign(amp.t2bb.size(), 0.0);
  SpinAmplitudes grad_cc;
  eval_vjp(amp, 1.0, zero_r, grad_cc, &(*bg));
  for (std::size_t k = 0; k < grad_t.t1a.size(); ++k) grad_t.t1a[k] += grad_cc.t1a[k];
  for (std::size_t k = 0; k < grad_t.t1b.size(); ++k) grad_t.t1b[k] += grad_cc.t1b[k];
  for (std::size_t k = 0; k < grad_t.t2aa.size(); ++k) grad_t.t2aa[k] += grad_cc.t2aa[k];
  for (std::size_t k = 0; k < grad_t.t2ab.size(); ++k) grad_t.t2ab[k] += grad_cc.t2ab[k];
  for (std::size_t k = 0; k < grad_t.t2bb.size(); ++k) grad_t.t2bb[k] += grad_cc.t2bb[k];

  const PackedLambdaLayout layout(space);
  if (layout.dim > 0) {
    const response::LinearResponseProblem lambda_problem(
        layout.dim, [&](std::span<const double> x, std::span<double> y) {
          SpinAmplitudes lam, bt;
          layout.unpack(x, lam);
          eval_vjp(amp, 0.0, lam, bt, nullptr);
          layout.pack_grad(bt, y, 1.0);
        });
    std::vector<double> rhs_lam(layout.dim, 0.0);
    layout.pack_grad(grad_t, rhs_lam, -1.0);
    const auto diag = layout.diagonal_preconditioner(space);
    // Reserve integral/cotangent and amplitude tensors that remain live on the
    // host throughout the Lambda solve before sizing the solver budget.
    const std::size_t int_elems = df_uccsd_integral_elements(oa, ob, va, vb, n_aux);
    const std::size_t amp_elems = df_uccsd_amplitude_elements(oa, ob, va, vb);
    const std::size_t live_host_bytes = posthf::checked_add(
        req.charged_reference_capacity,
        posthf::checked_mul(sizeof(double),
                            posthf::checked_add(posthf::checked_mul(2U, int_elems),
                                                posthf::checked_mul(4U, amp_elems))));
    const std::size_t host_budget =
        req.options.max_bytes > live_host_bytes ? (req.options.max_bytes - live_host_bytes) : 0U;
    const auto lam_res = f12::detail::solve_lambda_budgeted_diis_or_gmres(lambda_problem, rhs_lam,
                                                                          diag, host_budget);
    if (!lam_res.converged)
      throw std::runtime_error(std::string("DF-UCCSD Lambda solver did not converge: ") +
                               lam_res.status_detail);
    SpinAmplitudes lam, dummy_bt;
    layout.unpack(lam_res.solution, lam);
    eval_vjp(amp, 0.0, lam, dummy_bt, &(*bg));
  }

  // Release the device-resident DF-UCCSD engine and host amplitude buffers before
  // nuclear-derivative evaluation allocates its own GPU/host derivative scratch.
#if GENERATIVEQC_HAS_CUDA
  cuda_engine.reset();
#endif
  amp = SpinAmplitudes{};
  res = SpinAmplitudes{};
  grad_t = SpinAmplitudes{};
  zero_r = SpinAmplitudes{};
  grad_cc = SpinAmplitudes{};

  f12::MolecularF12UhfRiCotangents cot;
  cot.bar_fock_alpha.assign(ref.nbf * ref.nbf, 0.0);
  cot.bar_fock_beta.assign(ref.nbf * ref.nbf, 0.0);
  cot.bar_b_mo_corr_alpha.assign(n_aux * ref.nbf * ref.nbf, 0.0);
  cot.bar_b_mo_corr_beta.assign(n_aux * ref.nbf * ref.nbf, 0.0);
  f12::detail::pullback_uccsd_integrals(g, *bg, ref.nbf, cot, plan);
  bg.reset();

  out.forces = pullback_nuclear_forces(req, fock_mo, cot, plan, out.orbital_response);
  return out;
}

}  // namespace generativeqc::methods::detail
