// Shared out-of-line CPU wrapper around compiler-emitted DF-RCCSD core AOT kernels.
// Isolating the 14.5k-line generated_f12_df_rccsd_core_cpu.hpp header into this
// single translation unit avoids compiling it redundantly in both f12_ccsd.cpp and
// smooth_dlpno_local_f12.cpp while deduplicating primal/VJP dispatch (#3632).

#include <algorithm>
#include <cstddef>
#include <vector>

#include "f12/generated_f12_df_rccsd_core_cpu.hpp"
#include "posthf/f12_ccsd_rhf_core_internal.hpp"

namespace generativeqc::f12::detail {

namespace {

void ensure_arena(std::vector<double>& arena, std::size_t needed) {
  if (arena.size() < needed) {
    arena.assign(needed, 0.0);
  }
}

}  // namespace

DfRccsdCoreArenaSizes df_rccsd_core_arena_sizes(std::size_t o, std::size_t v,
                                                bool include_forces) noexcept {
  namespace core_aot = generativeqc::cc::df_rccsd_core_aot;
  DfRccsdCoreArenaSizes sizes{};
  sizes.virt_arena_elements = std::max({
      core_aot::df_rccsd_virtual_primal_arena_elements(o, v),
      core_aot::df_rccsd_virtual_amplitude_vjp_arena_elements(o, v),
      core_aot::df_rccsd_virtual_factor_vjp_arena_elements(o, v),
  });
  sizes.core_arena_elements = std::max({
      core_aot::df_rccsd_core_primal_arena_elements(o, v),
      core_aot::df_rccsd_core_rhs_arena_elements(o, v),
      core_aot::df_rccsd_core_transpose_arena_elements(o, v),
      core_aot::df_rccsd_core_parameter_foo_arena_elements(o, v),
      core_aot::df_rccsd_core_parameter_fov_arena_elements(o, v),
      core_aot::df_rccsd_core_parameter_fvv_arena_elements(o, v),
      core_aot::df_rccsd_core_parameter_ovov_arena_elements(o, v),
      core_aot::df_rccsd_core_parameter_ovvo_arena_elements(o, v),
      core_aot::df_rccsd_core_parameter_oovv_arena_elements(o, v),
      core_aot::df_rccsd_core_parameter_ovoo_arena_elements(o, v),
      core_aot::df_rccsd_core_parameter_oooo_arena_elements(o, v),
  });
  sizes.cuda_dense_work_elements = std::max({
      core_aot::df_rccsd_virtual_primal_arena_elements(o, v),
      core_aot::df_rccsd_core_primal_arena_elements(o, v),
      include_forces ? core_aot::df_rccsd_core_transpose_arena_elements(o, v) : std::size_t{0},
      include_forces ? core_aot::df_rccsd_virtual_amplitude_vjp_arena_elements(o, v)
                     : std::size_t{0},
  });
  return sizes;
}

void eval_df_rccsd_core_primal_cpu(const DfRccsdCoreView& g, const double* t1, const double* t2,
                                   double& e_conv_out, std::vector<double>& r1_out,
                                   std::vector<double>& r2_out, std::vector<double>& virt_arena,
                                   std::vector<double>& core_arena, DfRccsdGemmFn gemm,
                                   std::size_t& work_acc) {
  namespace core_aot = generativeqc::cc::df_rccsd_core_aot;
  const std::size_t o = g.n_occ, v = g.n_vir, n_aux = g.n_aux;
  const std::size_t ov = o * v, vv = v * v, oovv_sz = o * o * vv;

  ensure_arena(virt_arena, core_aot::df_rccsd_virtual_primal_arena_elements(o, v));
  std::vector<double> df_s(ov, 0.0), df_d(oovv_sz, 0.0);
  for (std::size_t q = 0; q < n_aux; ++q) {
    core_aot::df_rccsd_virtual_primal_Inputs vin{};
    vin.bov = g.b_ov + q * ov;
    vin.bvv = g.b_vv + q * vv;
    vin.t1 = t1;
    vin.t2 = t2;
    const auto vout = core_aot::run_df_rccsd_virtual_primal_cpu(o, v, vin, virt_arena.data(),
                                                                virt_arena.size(), gemm);
    for (std::size_t k = 0; k < ov; ++k) df_s[k] += vout.df_virtual_singles[k];
    for (std::size_t k = 0; k < oovv_sz; ++k) df_d[k] += vout.df_virtual_doubles[k];
  }
  work_acc += n_aux * core_aot::df_rccsd_virtual_primal_contraction_work(o, v);

  ensure_arena(core_arena, core_aot::df_rccsd_core_primal_arena_elements(o, v));
  core_aot::df_rccsd_core_primal_Inputs cin{};
  cin.df_virtual_doubles = df_d.data();
  cin.df_virtual_singles = df_s.data();
  cin.foo = g.foo;
  cin.fov = g.fov;
  cin.fvv = g.fvv;
  cin.oooo = g.oooo;
  cin.oovv = g.oovv;
  cin.ovoo = g.ovoo;
  cin.ovov = g.ovov;
  cin.ovvo = g.ovvo;
  cin.t1 = t1;
  cin.t2 = t2;
  const auto cout =
      core_aot::run_df_rccsd_core_primal_cpu(o, v, cin, core_arena.data(), core_arena.size(), gemm);
  work_acc += core_aot::df_rccsd_core_primal_contraction_work(o, v);
  e_conv_out = *cout.correlation_energy;
  r1_out.assign(cout.singles_residual, cout.singles_residual + ov);
  r2_out.assign(cout.doubles_residual, cout.doubles_residual + oovv_sz);
}

void eval_df_rccsd_core_rhs_cpu(std::size_t o, std::size_t v, double bar_energy, const double* fov,
                                const double* ovov, const double* t1, std::span<double> bar_t1_acc,
                                std::span<double> bar_t2_acc, std::vector<double>& core_arena,
                                DfRccsdGemmFn gemm, std::size_t& work_acc) {
  namespace core_aot = generativeqc::cc::df_rccsd_core_aot;
  const std::size_t ov = o * v, oovv_sz = o * o * v * v;
  ensure_arena(core_arena, core_aot::df_rccsd_core_rhs_arena_elements(o, v));
  core_aot::df_rccsd_core_rhs_Inputs rin{};
  rin.bar_correlation_energy = &bar_energy;
  rin.fov = fov;
  rin.ovov = ovov;
  rin.t1 = t1;
  const auto rout =
      core_aot::run_df_rccsd_core_rhs_cpu(o, v, rin, core_arena.data(), core_arena.size(), gemm);
  work_acc += core_aot::df_rccsd_core_rhs_contraction_work(o, v);
  for (std::size_t k = 0; k < ov; ++k) bar_t1_acc[k] += rout.bar_t1[k];
  for (std::size_t k = 0; k < oovv_sz; ++k) bar_t2_acc[k] += rout.bar_t2[k];
}

void eval_df_rccsd_core_amplitude_vjp_cpu(const DfRccsdCoreView& g, const double* t1,
                                          const double* t2, const double* bar_r1,
                                          const double* bar_r2, std::span<double> bar_t1_acc,
                                          std::span<double> bar_t2_acc,
                                          std::vector<double>& virt_arena,
                                          std::vector<double>& core_arena, DfRccsdGemmFn gemm,
                                          std::size_t& work_acc) {
  namespace core_aot = generativeqc::cc::df_rccsd_core_aot;
  const std::size_t o = g.n_occ, v = g.n_vir, n_aux = g.n_aux;
  const std::size_t ov = o * v, vv = v * v, oovv_sz = o * o * vv;

  ensure_arena(core_arena, core_aot::df_rccsd_core_transpose_arena_elements(o, v));
  core_aot::df_rccsd_core_transpose_Inputs tin{};
  tin.bar_doubles_residual = bar_r2;
  tin.bar_singles_residual = bar_r1;
  tin.foo = g.foo;
  tin.fov = g.fov;
  tin.fvv = g.fvv;
  tin.oooo = g.oooo;
  tin.oovv = g.oovv;
  tin.ovoo = g.ovoo;
  tin.ovov = g.ovov;
  tin.ovvo = g.ovvo;
  tin.t1 = t1;
  tin.t2 = t2;
  const auto tout = core_aot::run_df_rccsd_core_transpose_cpu(o, v, tin, core_arena.data(),
                                                              core_arena.size(), gemm);
  work_acc += core_aot::df_rccsd_core_transpose_contraction_work(o, v);
  for (std::size_t k = 0; k < ov; ++k) bar_t1_acc[k] += tout.bar_t1[k];
  for (std::size_t k = 0; k < oovv_sz; ++k) bar_t2_acc[k] += tout.bar_t2[k];

  ensure_arena(virt_arena, core_aot::df_rccsd_virtual_amplitude_vjp_arena_elements(o, v));
  for (std::size_t q = 0; q < n_aux; ++q) {
    core_aot::df_rccsd_virtual_amplitude_vjp_Inputs din{};
    din.bar_df_virtual_doubles = bar_r2;
    din.bar_df_virtual_singles = bar_r1;
    din.bov = g.b_ov + q * ov;
    din.bvv = g.b_vv + q * vv;
    din.t1 = t1;
    din.t2 = t2;
    const auto dout = core_aot::run_df_rccsd_virtual_amplitude_vjp_cpu(o, v, din, virt_arena.data(),
                                                                       virt_arena.size(), gemm);
    for (std::size_t k = 0; k < ov; ++k) bar_t1_acc[k] += dout.bar_t1[k];
    for (std::size_t k = 0; k < oovv_sz; ++k) bar_t2_acc[k] += dout.bar_t2[k];
  }
  work_acc += n_aux * core_aot::df_rccsd_virtual_amplitude_vjp_contraction_work(o, v);
}

void eval_df_rccsd_core_parameter_vjp_cpu(
    const DfRccsdCoreView& g, const double* t1, const double* t2, double bar_energy,
    const double* bar_r1, const double* bar_r2, bool has_bar_r, DfRccsdCoreParamCotangents& out,
    std::vector<double>& virt_arena, std::vector<double>& core_arena,
    const tensor::CpuLinalgPlan& plan, DfRccsdGemmFn gemm, std::size_t& work_acc) {
  namespace core_aot = generativeqc::cc::df_rccsd_core_aot;
  const std::size_t o = g.n_occ, v = g.n_vir, n_aux = g.n_aux;
  const std::size_t oo = o * o, ov = o * v, vv = v * v;

  const auto sizes = df_rccsd_core_arena_sizes(o, v, /*include_forces=*/true);
  ensure_arena(core_arena, sizes.core_arena_elements);
  ensure_arena(virt_arena, sizes.virt_arena_elements);

  out.bar_foo.assign(oo, 0.0);
  out.bar_fov.assign(ov, 0.0);
  out.bar_fvv.assign(vv, 0.0);
  out.bar_ovov.assign(ov * ov, 0.0);
  out.bar_ovvo.assign(ov * ov, 0.0);
  out.bar_b_oo.assign(n_aux * oo, 0.0);
  out.bar_b_ov.assign(n_aux * ov, 0.0);
  out.bar_b_vv.assign(n_aux * vv, 0.0);

  if (has_bar_r) {
    core_aot::df_rccsd_core_parameter_foo_Inputs in{};
    in.bar_doubles_residual = bar_r2;
    in.bar_singles_residual = bar_r1;
    in.t1 = t1;
    in.t2 = t2;
    const auto res = core_aot::run_df_rccsd_core_parameter_foo_cpu(o, v, in, core_arena.data(),
                                                                   core_arena.size(), gemm);
    work_acc += core_aot::df_rccsd_core_parameter_foo_contraction_work(o, v);
    std::copy_n(res.bar_foo, oo, out.bar_foo.data());
  }
  {
    core_aot::df_rccsd_core_parameter_fov_Inputs in{};
    in.bar_correlation_energy = &bar_energy;
    in.bar_doubles_residual = bar_r2;
    in.bar_singles_residual = bar_r1;
    in.t1 = t1;
    in.t2 = t2;
    const auto res = core_aot::run_df_rccsd_core_parameter_fov_cpu(o, v, in, core_arena.data(),
                                                                   core_arena.size(), gemm);
    work_acc += core_aot::df_rccsd_core_parameter_fov_contraction_work(o, v);
    std::copy_n(res.bar_fov, ov, out.bar_fov.data());
  }
  if (has_bar_r) {
    core_aot::df_rccsd_core_parameter_fvv_Inputs in{};
    in.bar_doubles_residual = bar_r2;
    in.bar_singles_residual = bar_r1;
    in.t1 = t1;
    in.t2 = t2;
    const auto res = core_aot::run_df_rccsd_core_parameter_fvv_cpu(o, v, in, core_arena.data(),
                                                                   core_arena.size(), gemm);
    work_acc += core_aot::df_rccsd_core_parameter_fvv_contraction_work(o, v);
    std::copy_n(res.bar_fvv, vv, out.bar_fvv.data());
  }
  {
    core_aot::df_rccsd_core_parameter_ovov_Inputs in{};
    in.bar_correlation_energy = &bar_energy;
    in.bar_doubles_residual = bar_r2;
    in.bar_singles_residual = bar_r1;
    in.t1 = t1;
    in.t2 = t2;
    const auto res = core_aot::run_df_rccsd_core_parameter_ovov_cpu(o, v, in, core_arena.data(),
                                                                    core_arena.size(), gemm);
    work_acc += core_aot::df_rccsd_core_parameter_ovov_contraction_work(o, v);
    std::copy_n(res.bar_ovov, ov * ov, out.bar_ovov.data());
  }
  if (has_bar_r) {
    core_aot::df_rccsd_core_parameter_ovvo_Inputs in{};
    in.bar_doubles_residual = bar_r2;
    in.bar_singles_residual = bar_r1;
    in.t1 = t1;
    in.t2 = t2;
    const auto res = core_aot::run_df_rccsd_core_parameter_ovvo_cpu(o, v, in, core_arena.data(),
                                                                    core_arena.size(), gemm);
    work_acc += core_aot::df_rccsd_core_parameter_ovvo_contraction_work(o, v);
    std::copy_n(res.bar_ovvo, ov * ov, out.bar_ovvo.data());
  }
  if (has_bar_r && n_aux > 0) {
    {
      core_aot::df_rccsd_core_parameter_oovv_Inputs in{};
      in.bar_doubles_residual = bar_r2;
      in.bar_singles_residual = bar_r1;
      in.t1 = t1;
      in.t2 = t2;
      const auto res = core_aot::run_df_rccsd_core_parameter_oovv_cpu(o, v, in, core_arena.data(),
                                                                      core_arena.size(), gemm);
      work_acc += core_aot::df_rccsd_core_parameter_oovv_contraction_work(o, v);
      tensor::cpu_gemm('N', 'T', n_aux, oo, vv, g.b_vv, res.bar_oovv, out.bar_b_oo.data(), 1.0, 1.0,
                       plan);
      tensor::cpu_gemm('N', 'N', n_aux, vv, oo, g.b_oo, res.bar_oovv, out.bar_b_vv.data(), 1.0, 1.0,
                       plan);
    }
    {
      core_aot::df_rccsd_core_parameter_ovoo_Inputs in{};
      in.bar_doubles_residual = bar_r2;
      in.bar_singles_residual = bar_r1;
      in.t1 = t1;
      in.t2 = t2;
      const auto res = core_aot::run_df_rccsd_core_parameter_ovoo_cpu(o, v, in, core_arena.data(),
                                                                      core_arena.size(), gemm);
      work_acc += core_aot::df_rccsd_core_parameter_ovoo_contraction_work(o, v);
      tensor::cpu_gemm('N', 'T', n_aux, ov, oo, g.b_oo, res.bar_ovoo, out.bar_b_ov.data(), 1.0, 1.0,
                       plan);
      tensor::cpu_gemm('N', 'N', n_aux, oo, ov, g.b_ov, res.bar_ovoo, out.bar_b_oo.data(), 1.0, 1.0,
                       plan);
    }
    {
      core_aot::df_rccsd_core_parameter_oooo_Inputs in{};
      in.bar_doubles_residual = bar_r2;
      in.t1 = t1;
      in.t2 = t2;
      const auto res = core_aot::run_df_rccsd_core_parameter_oooo_cpu(o, v, in, core_arena.data(),
                                                                      core_arena.size(), gemm);
      work_acc += core_aot::df_rccsd_core_parameter_oooo_contraction_work(o, v);
      std::vector<double> sym_oooo(oo * oo, 0.0);
      for (std::size_t p = 0; p < oo; ++p)
        for (std::size_t q = 0; q < oo; ++q)
          sym_oooo[p * oo + q] = res.bar_oooo[p * oo + q] + res.bar_oooo[q * oo + p];
      tensor::cpu_gemm('N', 'N', n_aux, oo, oo, g.b_oo, sym_oooo.data(), out.bar_b_oo.data(), 1.0,
                       1.0, plan);
    }
    for (std::size_t q = 0; q < n_aux; ++q) {
      core_aot::df_rccsd_virtual_factor_vjp_Inputs din{};
      din.bar_df_virtual_doubles = bar_r2;
      din.bar_df_virtual_singles = bar_r1;
      din.bov = g.b_ov + q * ov;
      din.bvv = g.b_vv + q * vv;
      din.t1 = t1;
      din.t2 = t2;
      const auto dout = core_aot::run_df_rccsd_virtual_factor_vjp_cpu(o, v, din, virt_arena.data(),
                                                                      virt_arena.size(), gemm);
      for (std::size_t k = 0; k < ov; ++k) out.bar_b_ov[q * ov + k] += dout.bar_bov[k];
      for (std::size_t k = 0; k < vv; ++k) out.bar_b_vv[q * vv + k] += dout.bar_bvv[k];
    }
    work_acc += n_aux * core_aot::df_rccsd_virtual_factor_vjp_contraction_work(o, v);
  }
}

}  // namespace generativeqc::f12::detail
