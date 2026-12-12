#include "posthf/smooth_dlpno_local_f12_uhf_pair_aot.hpp"

#include "f12/generated_f12_mp2_opp_spin_cpu.hpp"
#include "f12/generated_f12_mp2_same_spin_cpu.hpp"

namespace generativeqc::local_cc::local_f12_uhf_pair_aot {
namespace ss_gen = generativeqc::f12::same_spin_generated;
namespace ab_gen = generativeqc::f12::opp_spin_generated;

std::size_t mp2_f12_same_spin_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                             std::size_t aux) {
  return ss_gen::mp2_f12_same_spin_arena_elements(occ, vir, cabs, aux);
}
std::size_t mp2_f12_same_spin_contraction_work(std::size_t occ, std::size_t vir, std::size_t cabs,
                                               std::size_t aux) {
  return ss_gen::mp2_f12_same_spin_contraction_work(occ, vir, cabs, aux);
}
mp2_f12_same_spin_Outputs run_mp2_f12_same_spin_cpu(std::size_t occ, std::size_t vir,
                                                    std::size_t cabs, std::size_t aux,
                                                    const mp2_f12_same_spin_Inputs& in,
                                                    double* arena, std::size_t arena_elements,
                                                    HostGemmFn gemm) {
  ss_gen::mp2_f12_same_spin_Inputs g{in.exchange,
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
      ss_gen::run_mp2_f12_same_spin_cpu(occ, vir, cabs, aux, g, arena, arena_elements, gemm);
  return {o.ordinary_pair_energy, o.pair_energy};
}

std::size_t mp2_f12_same_spin_vjp_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                                 std::size_t aux) {
  return ss_gen::mp2_f12_same_spin_vjp_arena_elements(occ, vir, cabs, aux);
}
std::size_t mp2_f12_same_spin_vjp_contraction_work(std::size_t occ, std::size_t vir,
                                                   std::size_t cabs, std::size_t aux) {
  return ss_gen::mp2_f12_same_spin_vjp_contraction_work(occ, vir, cabs, aux);
}
mp2_f12_same_spin_vjp_Outputs run_mp2_f12_same_spin_vjp_cpu(std::size_t occ, std::size_t vir,
                                                            std::size_t cabs, std::size_t aux,
                                                            const mp2_f12_same_spin_vjp_Inputs& in,
                                                            double* arena,
                                                            std::size_t arena_elements,
                                                            HostGemmFn gemm) {
  ss_gen::mp2_f12_same_spin_vjp_Inputs g{in.bar_ordinary_pair_energy,
                                         in.bar_pair_energy,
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
      ss_gen::run_mp2_f12_same_spin_vjp_cpu(occ, vir, cabs, aux, g, arena, arena_elements, gemm);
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

std::size_t mp2_f12_opp_spin_arena_elements(std::size_t na, std::size_t nb, std::size_t obs,
                                            std::size_t ri, std::size_t aux) {
  return ab_gen::mp2_f12_opp_spin_arena_elements(na, nb, obs, ri, aux);
}
std::size_t mp2_f12_opp_spin_contraction_work(std::size_t na, std::size_t nb, std::size_t obs,
                                              std::size_t ri, std::size_t aux) {
  return ab_gen::mp2_f12_opp_spin_contraction_work(na, nb, obs, ri, aux);
}
mp2_f12_opp_spin_Outputs run_mp2_f12_opp_spin_cpu(std::size_t na, std::size_t nb, std::size_t obs,
                                                  std::size_t ri, std::size_t aux,
                                                  const mp2_f12_opp_spin_Inputs& in, double* arena,
                                                  std::size_t arena_elements, HostGemmFn gemm) {
  ab_gen::mp2_f12_opp_spin_Inputs g{in.cross_overlap,
                                    in.exchange_alpha,
                                    in.exchange_beta,
                                    in.fit_i_alpha,
                                    in.fit_j_beta,
                                    in.fock_alpha,
                                    in.fock_beta,
                                    in.metric_double_commutator,
                                    in.metric_geminal,
                                    in.metric_geminal_coulomb,
                                    in.metric_squared_geminal,
                                    in.raw_coulomb_j_beta,
                                    in.raw_double_commutator_i_alpha,
                                    in.raw_double_commutator_j_beta,
                                    in.raw_geminal_coulomb_i_alpha,
                                    in.raw_geminal_coulomb_j_beta,
                                    in.raw_geminal_i_alpha,
                                    in.raw_geminal_j_beta,
                                    in.raw_squared_geminal_i_alpha,
                                    in.raw_squared_geminal_j_beta,
                                    in.select_i,
                                    in.select_j};
  const auto o =
      ab_gen::run_mp2_f12_opp_spin_cpu(na, nb, obs, ri, aux, g, arena, arena_elements, gemm);
  return {o.ordinary_pair_energy, o.pair_energy};
}

std::size_t mp2_f12_opp_spin_vjp_arena_elements(std::size_t na, std::size_t nb, std::size_t obs,
                                                std::size_t ri, std::size_t aux) {
  return ab_gen::mp2_f12_opp_spin_vjp_arena_elements(na, nb, obs, ri, aux);
}
std::size_t mp2_f12_opp_spin_vjp_contraction_work(std::size_t na, std::size_t nb, std::size_t obs,
                                                  std::size_t ri, std::size_t aux) {
  return ab_gen::mp2_f12_opp_spin_vjp_contraction_work(na, nb, obs, ri, aux);
}
mp2_f12_opp_spin_vjp_Outputs run_mp2_f12_opp_spin_vjp_cpu(std::size_t na, std::size_t nb,
                                                          std::size_t obs, std::size_t ri,
                                                          std::size_t aux,
                                                          const mp2_f12_opp_spin_vjp_Inputs& in,
                                                          double* arena, std::size_t arena_elements,
                                                          HostGemmFn gemm) {
  ab_gen::mp2_f12_opp_spin_vjp_Inputs g{in.bar_ordinary_pair_energy,
                                        in.bar_pair_energy,
                                        in.cross_overlap,
                                        in.exchange_alpha,
                                        in.exchange_beta,
                                        in.fit_i_alpha,
                                        in.fit_j_beta,
                                        in.fock_alpha,
                                        in.fock_beta,
                                        in.metric_double_commutator,
                                        in.metric_geminal,
                                        in.metric_geminal_coulomb,
                                        in.metric_squared_geminal,
                                        in.raw_coulomb_j_beta,
                                        in.raw_double_commutator_i_alpha,
                                        in.raw_double_commutator_j_beta,
                                        in.raw_geminal_coulomb_i_alpha,
                                        in.raw_geminal_coulomb_j_beta,
                                        in.raw_geminal_i_alpha,
                                        in.raw_geminal_j_beta,
                                        in.raw_squared_geminal_i_alpha,
                                        in.raw_squared_geminal_j_beta,
                                        in.select_i,
                                        in.select_j};
  const auto o =
      ab_gen::run_mp2_f12_opp_spin_vjp_cpu(na, nb, obs, ri, aux, g, arena, arena_elements, gemm);
  return {o.bar_cross_overlap,
          o.bar_exchange_alpha,
          o.bar_exchange_beta,
          o.bar_fit_i_alpha,
          o.bar_fit_j_beta,
          o.bar_fock_alpha,
          o.bar_fock_beta,
          o.bar_metric_double_commutator,
          o.bar_metric_geminal,
          o.bar_metric_geminal_coulomb,
          o.bar_metric_squared_geminal,
          o.bar_raw_coulomb_j_beta,
          o.bar_raw_double_commutator_i_alpha,
          o.bar_raw_double_commutator_j_beta,
          o.bar_raw_geminal_coulomb_i_alpha,
          o.bar_raw_geminal_coulomb_j_beta,
          o.bar_raw_geminal_i_alpha,
          o.bar_raw_geminal_j_beta,
          o.bar_raw_squared_geminal_i_alpha,
          o.bar_raw_squared_geminal_j_beta};
}

}  // namespace generativeqc::local_cc::local_f12_uhf_pair_aot
