#include "posthf/smooth_dlpno_local_f12_pair_aot.hpp"

#include "f12/generated_f12_mp2_molecular_pair_cpu.hpp"

namespace generativeqc::local_cc::local_f12_pair_aot {
namespace gen = generativeqc::f12::mp2_pair_generated;

std::size_t mp2_f12_diag_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                        std::size_t aux) {
  return gen::mp2_f12_diag_arena_elements(occ, vir, cabs, aux);
}
std::size_t mp2_f12_diag_contraction_work(std::size_t occ, std::size_t vir, std::size_t cabs,
                                          std::size_t aux) {
  return gen::mp2_f12_diag_contraction_work(occ, vir, cabs, aux);
}
mp2_f12_diag_Outputs run_mp2_f12_diag_cpu(std::size_t occ, std::size_t vir, std::size_t cabs,
                                          std::size_t aux, const mp2_f12_diag_Inputs& in,
                                          double* arena, std::size_t arena_elements,
                                          HostGemmFn gemm) {
  gen::mp2_f12_diag_Inputs g{in.exchange,
                             in.fit_i,
                             in.fock,
                             in.metric_double_commutator,
                             in.metric_f12,
                             in.metric_f12_over_coulomb,
                             in.metric_f12_squared,
                             in.raw_coulomb_i,
                             in.raw_double_commutator_i,
                             in.raw_f12_i,
                             in.raw_f12_over_coulomb_i,
                             in.raw_f12_squared_i,
                             in.select_i};
  const auto o = gen::run_mp2_f12_diag_cpu(occ, vir, cabs, aux, g, arena, arena_elements, gemm);
  return {o.b_direct,          o.c_direct,    o.g,        o.inverse_gap,
          o.occupied_fock_sum, o.pair_energy, o.v_direct, o.x_direct};
}

std::size_t mp2_f12_diag_vjp_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                            std::size_t aux) {
  return gen::mp2_f12_diag_vjp_arena_elements(occ, vir, cabs, aux);
}
std::size_t mp2_f12_diag_vjp_contraction_work(std::size_t occ, std::size_t vir, std::size_t cabs,
                                              std::size_t aux) {
  return gen::mp2_f12_diag_vjp_contraction_work(occ, vir, cabs, aux);
}
mp2_f12_diag_vjp_Outputs run_mp2_f12_diag_vjp_cpu(std::size_t occ, std::size_t vir,
                                                  std::size_t cabs, std::size_t aux,
                                                  const mp2_f12_diag_vjp_Inputs& in, double* arena,
                                                  std::size_t arena_elements, HostGemmFn gemm) {
  gen::mp2_f12_diag_vjp_Inputs g{in.bar_pair_energy,
                                 in.exchange,
                                 in.fit_i,
                                 in.fock,
                                 in.metric_double_commutator,
                                 in.metric_f12,
                                 in.metric_f12_over_coulomb,
                                 in.metric_f12_squared,
                                 in.raw_coulomb_i,
                                 in.raw_double_commutator_i,
                                 in.raw_f12_i,
                                 in.raw_f12_over_coulomb_i,
                                 in.raw_f12_squared_i,
                                 in.select_i};
  const auto o = gen::run_mp2_f12_diag_vjp_cpu(occ, vir, cabs, aux, g, arena, arena_elements, gemm);
  return {o.bar_exchange,
          o.bar_fit_i,
          o.bar_fock,
          o.bar_metric_double_commutator,
          o.bar_metric_f12,
          o.bar_metric_f12_over_coulomb,
          o.bar_metric_f12_squared,
          o.bar_raw_coulomb_i,
          o.bar_raw_double_commutator_i,
          o.bar_raw_f12_i,
          o.bar_raw_f12_over_coulomb_i,
          o.bar_raw_f12_squared_i};
}

std::size_t mp2_f12_offdiag_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                           std::size_t aux) {
  return gen::mp2_f12_offdiag_arena_elements(occ, vir, cabs, aux);
}
std::size_t mp2_f12_offdiag_contraction_work(std::size_t occ, std::size_t vir, std::size_t cabs,
                                             std::size_t aux) {
  return gen::mp2_f12_offdiag_contraction_work(occ, vir, cabs, aux);
}
mp2_f12_offdiag_Outputs run_mp2_f12_offdiag_cpu(std::size_t occ, std::size_t vir, std::size_t cabs,
                                                std::size_t aux, const mp2_f12_offdiag_Inputs& in,
                                                double* arena, std::size_t arena_elements,
                                                HostGemmFn gemm) {
  gen::mp2_f12_offdiag_Inputs g{in.exchange,
                                in.fit_i,
                                in.fit_j,
                                in.fock,
                                in.metric_double_commutator,
                                in.metric_f12,
                                in.metric_f12_over_coulomb,
                                in.metric_f12_squared,
                                in.raw_coulomb_j,
                                in.raw_double_commutator_i,
                                in.raw_double_commutator_j,
                                in.raw_f12_i,
                                in.raw_f12_j,
                                in.raw_f12_over_coulomb_i,
                                in.raw_f12_over_coulomb_j,
                                in.raw_f12_squared_i,
                                in.raw_f12_squared_j,
                                in.select_i,
                                in.select_j};
  const auto o = gen::run_mp2_f12_offdiag_cpu(occ, vir, cabs, aux, g, arena, arena_elements, gemm);
  return {o.b_direct,          o.b_exchange,  o.c_direct, o.c_exchange, o.g,        o.inverse_gap,
          o.occupied_fock_sum, o.pair_energy, o.v_direct, o.v_exchange, o.x_direct, o.x_exchange};
}

std::size_t mp2_f12_offdiag_vjp_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                               std::size_t aux) {
  return gen::mp2_f12_offdiag_vjp_arena_elements(occ, vir, cabs, aux);
}
std::size_t mp2_f12_offdiag_vjp_contraction_work(std::size_t occ, std::size_t vir, std::size_t cabs,
                                                 std::size_t aux) {
  return gen::mp2_f12_offdiag_vjp_contraction_work(occ, vir, cabs, aux);
}
mp2_f12_offdiag_vjp_Outputs run_mp2_f12_offdiag_vjp_cpu(std::size_t occ, std::size_t vir,
                                                        std::size_t cabs, std::size_t aux,
                                                        const mp2_f12_offdiag_vjp_Inputs& in,
                                                        double* arena, std::size_t arena_elements,
                                                        HostGemmFn gemm) {
  gen::mp2_f12_offdiag_vjp_Inputs g{in.bar_pair_energy,
                                    in.exchange,
                                    in.fit_i,
                                    in.fit_j,
                                    in.fock,
                                    in.metric_double_commutator,
                                    in.metric_f12,
                                    in.metric_f12_over_coulomb,
                                    in.metric_f12_squared,
                                    in.raw_coulomb_j,
                                    in.raw_double_commutator_i,
                                    in.raw_double_commutator_j,
                                    in.raw_f12_i,
                                    in.raw_f12_j,
                                    in.raw_f12_over_coulomb_i,
                                    in.raw_f12_over_coulomb_j,
                                    in.raw_f12_squared_i,
                                    in.raw_f12_squared_j,
                                    in.select_i,
                                    in.select_j};
  const auto o =
      gen::run_mp2_f12_offdiag_vjp_cpu(occ, vir, cabs, aux, g, arena, arena_elements, gemm);
  return {o.bar_exchange,
          o.bar_fit_i,
          o.bar_fit_j,
          o.bar_fock,
          o.bar_metric_double_commutator,
          o.bar_metric_f12,
          o.bar_metric_f12_over_coulomb,
          o.bar_metric_f12_squared,
          o.bar_raw_coulomb_j,
          o.bar_raw_double_commutator_i,
          o.bar_raw_double_commutator_j,
          o.bar_raw_f12_i,
          o.bar_raw_f12_j,
          o.bar_raw_f12_over_coulomb_i,
          o.bar_raw_f12_over_coulomb_j,
          o.bar_raw_f12_squared_i,
          o.bar_raw_f12_squared_j};
}

}  // namespace generativeqc::local_cc::local_f12_pair_aot
