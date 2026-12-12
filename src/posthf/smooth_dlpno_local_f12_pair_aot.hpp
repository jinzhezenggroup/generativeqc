#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_PAIR_AOT_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_PAIR_AOT_HPP

/**
 * Out-of-line compilation boundary isolating the 11k-LOC compiler-emitted
 * `f12/generated_f12_mp2_molecular_pair_cpu.hpp` AOT kernels from the
 * 10k-LOC `smooth_dlpno_local_f12.cpp` driver TU.
 */

#include <cstddef>

namespace generativeqc::local_cc::local_f12_pair_aot {

using HostGemmFn = void (*)(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                            double alpha, const double* a, std::size_t lda, const double* b,
                            std::size_t ldb, double beta, double* c, std::size_t ldc);

struct mp2_f12_diag_Inputs {
  const double* exchange{};
  const double* fit_i{};
  const double* fock{};
  const double* metric_double_commutator{};
  const double* metric_f12{};
  const double* metric_f12_over_coulomb{};
  const double* metric_f12_squared{};
  const double* raw_coulomb_i{};
  const double* raw_double_commutator_i{};
  const double* raw_f12_i{};
  const double* raw_f12_over_coulomb_i{};
  const double* raw_f12_squared_i{};
  const double* select_i{};
};

struct mp2_f12_diag_Outputs {
  const double* b_direct{};
  const double* c_direct{};
  const double* g{};
  const double* inverse_gap{};
  const double* occupied_fock_sum{};
  const double* pair_energy{};
  const double* v_direct{};
  const double* x_direct{};
};

struct mp2_f12_diag_vjp_Inputs {
  const double* bar_pair_energy{};
  const double* exchange{};
  const double* fit_i{};
  const double* fock{};
  const double* metric_double_commutator{};
  const double* metric_f12{};
  const double* metric_f12_over_coulomb{};
  const double* metric_f12_squared{};
  const double* raw_coulomb_i{};
  const double* raw_double_commutator_i{};
  const double* raw_f12_i{};
  const double* raw_f12_over_coulomb_i{};
  const double* raw_f12_squared_i{};
  const double* select_i{};
};

struct mp2_f12_diag_vjp_Outputs {
  const double* bar_exchange{};
  const double* bar_fit_i{};
  const double* bar_fock{};
  const double* bar_metric_double_commutator{};
  const double* bar_metric_f12{};
  const double* bar_metric_f12_over_coulomb{};
  const double* bar_metric_f12_squared{};
  const double* bar_raw_coulomb_i{};
  const double* bar_raw_double_commutator_i{};
  const double* bar_raw_f12_i{};
  const double* bar_raw_f12_over_coulomb_i{};
  const double* bar_raw_f12_squared_i{};
};

struct mp2_f12_offdiag_Inputs {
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

struct mp2_f12_offdiag_Outputs {
  const double* b_direct{};
  const double* b_exchange{};
  const double* c_direct{};
  const double* c_exchange{};
  const double* g{};
  const double* inverse_gap{};
  const double* occupied_fock_sum{};
  const double* pair_energy{};
  const double* v_direct{};
  const double* v_exchange{};
  const double* x_direct{};
  const double* x_exchange{};
};

struct mp2_f12_offdiag_vjp_Inputs {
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

struct mp2_f12_offdiag_vjp_Outputs {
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

std::size_t mp2_f12_diag_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                        std::size_t aux);
std::size_t mp2_f12_diag_contraction_work(std::size_t occ, std::size_t vir, std::size_t cabs,
                                          std::size_t aux);
mp2_f12_diag_Outputs run_mp2_f12_diag_cpu(std::size_t occ, std::size_t vir, std::size_t cabs,
                                          std::size_t aux, const mp2_f12_diag_Inputs& in,
                                          double* arena, std::size_t arena_elements,
                                          HostGemmFn gemm);

std::size_t mp2_f12_diag_vjp_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                            std::size_t aux);
std::size_t mp2_f12_diag_vjp_contraction_work(std::size_t occ, std::size_t vir, std::size_t cabs,
                                              std::size_t aux);
mp2_f12_diag_vjp_Outputs run_mp2_f12_diag_vjp_cpu(std::size_t occ, std::size_t vir,
                                                  std::size_t cabs, std::size_t aux,
                                                  const mp2_f12_diag_vjp_Inputs& in, double* arena,
                                                  std::size_t arena_elements, HostGemmFn gemm);

std::size_t mp2_f12_offdiag_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                           std::size_t aux);
std::size_t mp2_f12_offdiag_contraction_work(std::size_t occ, std::size_t vir, std::size_t cabs,
                                             std::size_t aux);
mp2_f12_offdiag_Outputs run_mp2_f12_offdiag_cpu(std::size_t occ, std::size_t vir, std::size_t cabs,
                                                std::size_t aux, const mp2_f12_offdiag_Inputs& in,
                                                double* arena, std::size_t arena_elements,
                                                HostGemmFn gemm);

std::size_t mp2_f12_offdiag_vjp_arena_elements(std::size_t occ, std::size_t vir, std::size_t cabs,
                                               std::size_t aux);
std::size_t mp2_f12_offdiag_vjp_contraction_work(std::size_t occ, std::size_t vir, std::size_t cabs,
                                                 std::size_t aux);
mp2_f12_offdiag_vjp_Outputs run_mp2_f12_offdiag_vjp_cpu(std::size_t occ, std::size_t vir,
                                                        std::size_t cabs, std::size_t aux,
                                                        const mp2_f12_offdiag_vjp_Inputs& in,
                                                        double* arena, std::size_t arena_elements,
                                                        HostGemmFn gemm);

}  // namespace generativeqc::local_cc::local_f12_pair_aot

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_LOCAL_F12_PAIR_AOT_HPP
