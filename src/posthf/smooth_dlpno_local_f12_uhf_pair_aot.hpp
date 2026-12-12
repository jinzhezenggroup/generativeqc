#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_UHF_PAIR_AOT_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_UHF_PAIR_AOT_HPP

/**
 * Out-of-line compilation boundary isolating the ~9.5k-LOC compiler-emitted
 * `f12/generated_f12_mp2_same_spin_cpu.hpp` and `generated_f12_mp2_opp_spin_cpu.hpp`
 * AOT kernels from `smooth_dlpno_local_f12_uhf.cpp`.
 */

#include <cstddef>

namespace generativeqc::local_cc::local_f12_uhf_pair_aot {

using HostGemmFn = void (*)(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                            double alpha, const double* a, std::size_t lda, const double* b,
                            std::size_t ldb, double beta, double* c, std::size_t ldc);

struct mp2_f12_same_spin_Inputs {
  const double* exchange{};
  const double* fit_i{};
  const double* fit_j{};
  const double* fock{};
  const double* metric_double_commutator{};
  const double* metric_f12{};
  const double* metric_f12_over_coulomb{};
  const double* metric_f12_squared{};
  const double* raw_coulomb_j{};
  const double* raw_double_commutator_i{};
  const double* raw_double_commutator_j{};
  const double* raw_f12_i{};
  const double* raw_f12_j{};
  const double* raw_f12_over_coulomb_i{};
  const double* raw_f12_over_coulomb_j{};
  const double* raw_f12_squared_i{};
  const double* raw_f12_squared_j{};
  const double* select_i{};
  const double* select_j{};
};

struct mp2_f12_same_spin_Outputs {
  const double* ordinary_pair_energy{};
  const double* pair_energy{};
};

struct mp2_f12_same_spin_vjp_Inputs {
  const double* bar_ordinary_pair_energy{};
  const double* bar_pair_energy{};
  const double* exchange{};
  const double* fit_i{};
  const double* fit_j{};
  const double* fock{};
  const double* metric_double_commutator{};
  const double* metric_f12{};
  const double* metric_f12_over_coulomb{};
  const double* metric_f12_squared{};
  const double* raw_coulomb_j{};
  const double* raw_double_commutator_i{};
  const double* raw_double_commutator_j{};
  const double* raw_f12_i{};
  const double* raw_f12_j{};
  const double* raw_f12_over_coulomb_i{};
  const double* raw_f12_over_coulomb_j{};
  const double* raw_f12_squared_i{};
  const double* raw_f12_squared_j{};
  const double* select_i{};
  const double* select_j{};
};

struct mp2_f12_same_spin_vjp_Outputs {
  const double* bar_exchange{};
  const double* bar_fit_i{};
  const double* bar_fit_j{};
  const double* bar_fock{};
  const double* bar_metric_double_commutator{};
  const double* bar_metric_f12{};
  const double* bar_metric_f12_over_coulomb{};
  const double* bar_metric_f12_squared{};
  const double* bar_raw_coulomb_j{};
  const double* bar_raw_double_commutator_i{};
  const double* bar_raw_double_commutator_j{};
  const double* bar_raw_f12_i{};
  const double* bar_raw_f12_j{};
  const double* bar_raw_f12_over_coulomb_i{};
  const double* bar_raw_f12_over_coulomb_j{};
  const double* bar_raw_f12_squared_i{};
  const double* bar_raw_f12_squared_j{};
};

struct mp2_f12_opp_spin_Inputs {
  const double* cross_overlap{};
  const double* exchange_alpha{};
  const double* exchange_beta{};
  const double* fit_i_alpha{};
  const double* fit_j_beta{};
  const double* fock_alpha{};
  const double* fock_beta{};
  const double* metric_double_commutator{};
  const double* metric_geminal{};
  const double* metric_geminal_coulomb{};
  const double* metric_squared_geminal{};
  const double* raw_coulomb_j_beta{};
  const double* raw_double_commutator_i_alpha{};
  const double* raw_double_commutator_j_beta{};
  const double* raw_geminal_coulomb_i_alpha{};
  const double* raw_geminal_coulomb_j_beta{};
  const double* raw_geminal_i_alpha{};
  const double* raw_geminal_j_beta{};
  const double* raw_squared_geminal_i_alpha{};
  const double* raw_squared_geminal_j_beta{};
  const double* select_i{};
  const double* select_j{};
};

struct mp2_f12_opp_spin_Outputs {
  const double* ordinary_pair_energy{};
  const double* pair_energy{};
};

struct mp2_f12_opp_spin_vjp_Inputs {
  const double* bar_ordinary_pair_energy{};
  const double* bar_pair_energy{};
  const double* cross_overlap{};
  const double* exchange_alpha{};
  const double* exchange_beta{};
  const double* fit_i_alpha{};
  const double* fit_j_beta{};
  const double* fock_alpha{};
  const double* fock_beta{};
  const double* metric_double_commutator{};
  const double* metric_geminal{};
  const double* metric_geminal_coulomb{};
  const double* metric_squared_geminal{};
  const double* raw_coulomb_j_beta{};
  const double* raw_double_commutator_i_alpha{};
  const double* raw_double_commutator_j_beta{};
  const double* raw_geminal_coulomb_i_alpha{};
  const double* raw_geminal_coulomb_j_beta{};
  const double* raw_geminal_i_alpha{};
  const double* raw_geminal_j_beta{};
  const double* raw_squared_geminal_i_alpha{};
  const double* raw_squared_geminal_j_beta{};
  const double* select_i{};
  const double* select_j{};
};

struct mp2_f12_opp_spin_vjp_Outputs {
  const double* bar_cross_overlap{};
  const double* bar_exchange_alpha{};
  const double* bar_exchange_beta{};
  const double* bar_fit_i_alpha{};
  const double* bar_fit_j_beta{};
  const double* bar_fock_alpha{};
  const double* bar_fock_beta{};
  const double* bar_metric_double_commutator{};
  const double* bar_metric_geminal{};
  const double* bar_metric_geminal_coulomb{};
  const double* bar_metric_squared_geminal{};
  const double* bar_raw_coulomb_j_beta{};
  const double* bar_raw_double_commutator_i_alpha{};
  const double* bar_raw_double_commutator_j_beta{};
  const double* bar_raw_geminal_coulomb_i_alpha{};
  const double* bar_raw_geminal_coulomb_j_beta{};
  const double* bar_raw_geminal_i_alpha{};
  const double* bar_raw_geminal_j_beta{};
  const double* bar_raw_squared_geminal_i_alpha{};
  const double* bar_raw_squared_geminal_j_beta{};
};

std::size_t mp2_f12_same_spin_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                             std::size_t aux);
std::size_t mp2_f12_same_spin_contraction_work(std::size_t occ, std::size_t vir, std::size_t cabs,
                                               std::size_t aux);
mp2_f12_same_spin_Outputs run_mp2_f12_same_spin_cpu(std::size_t occ, std::size_t vir,
                                                    std::size_t cabs, std::size_t aux,
                                                    const mp2_f12_same_spin_Inputs& in,
                                                    double* arena, std::size_t arena_elements,
                                                    HostGemmFn gemm);

std::size_t mp2_f12_same_spin_vjp_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                                 std::size_t aux);
std::size_t mp2_f12_same_spin_vjp_contraction_work(std::size_t occ, std::size_t vir,
                                                   std::size_t cabs, std::size_t aux);
mp2_f12_same_spin_vjp_Outputs run_mp2_f12_same_spin_vjp_cpu(std::size_t occ, std::size_t vir,
                                                            std::size_t cabs, std::size_t aux,
                                                            const mp2_f12_same_spin_vjp_Inputs& in,
                                                            double* arena,
                                                            std::size_t arena_elements,
                                                            HostGemmFn gemm);

std::size_t mp2_f12_opp_spin_arena_elements(std::size_t na, std::size_t nb, std::size_t obs,
                                            std::size_t ri, std::size_t aux);
std::size_t mp2_f12_opp_spin_contraction_work(std::size_t na, std::size_t nb, std::size_t obs,
                                              std::size_t ri, std::size_t aux);
mp2_f12_opp_spin_Outputs run_mp2_f12_opp_spin_cpu(std::size_t na, std::size_t nb, std::size_t obs,
                                                  std::size_t ri, std::size_t aux,
                                                  const mp2_f12_opp_spin_Inputs& in, double* arena,
                                                  std::size_t arena_elements, HostGemmFn gemm);

std::size_t mp2_f12_opp_spin_vjp_arena_elements(std::size_t na, std::size_t nb, std::size_t obs,
                                                std::size_t ri, std::size_t aux);
std::size_t mp2_f12_opp_spin_vjp_contraction_work(std::size_t na, std::size_t nb, std::size_t obs,
                                                  std::size_t ri, std::size_t aux);
mp2_f12_opp_spin_vjp_Outputs run_mp2_f12_opp_spin_vjp_cpu(std::size_t na, std::size_t nb,
                                                          std::size_t obs, std::size_t ri,
                                                          std::size_t aux,
                                                          const mp2_f12_opp_spin_vjp_Inputs& in,
                                                          double* arena, std::size_t arena_elements,
                                                          HostGemmFn gemm);

}  // namespace generativeqc::local_cc::local_f12_uhf_pair_aot

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_UHF_PAIR_AOT_HPP
