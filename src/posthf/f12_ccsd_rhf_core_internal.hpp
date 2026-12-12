#ifndef GENERATIVEQC_POSTHF_F12_CCSD_RHF_CORE_INTERNAL_HPP
#define GENERATIVEQC_POSTHF_F12_CCSD_RHF_CORE_INTERNAL_HPP

#include <cstddef>
#include <span>
#include <vector>

#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12::detail {

/** Callback signature matching compiler-emitted DF-RCCSD CPU AOT GEMM hooks. */
using DfRccsdGemmFn = void (*)(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                               std::size_t k, double alpha, const double* a, std::size_t lda,
                               const double* b, std::size_t ldb, double beta, double* c,
                               std::size_t ldc);

/** Non-owning view of active-space DF-RCCSD Fock, 2e, and DF-factor tensors. */
struct DfRccsdCoreView {
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_aux{0};
  const double* foo{nullptr};
  const double* fov{nullptr};
  const double* fvv{nullptr};
  const double* oooo{nullptr};
  const double* oovv{nullptr};
  const double* ovoo{nullptr};
  const double* ovov{nullptr};
  const double* ovvo{nullptr};
  const double* b_oo{nullptr};
  const double* b_ov{nullptr};
  const double* b_vv{nullptr};
};

/** Scratch arena element counts required across DF-RCCSD primal and VJP passes. */
struct DfRccsdCoreArenaSizes {
  std::size_t virt_arena_elements{0};
  std::size_t core_arena_elements{0};
  std::size_t cuda_dense_work_elements{0};
};

/** Parameter cotangent buffers accumulated by eval_df_rccsd_core_parameter_vjp_cpu. */
struct DfRccsdCoreParamCotangents {
  std::vector<double> bar_foo;   // [o * o]
  std::vector<double> bar_fov;   // [o * v]
  std::vector<double> bar_fvv;   // [v * v]
  std::vector<double> bar_ovov;  // [ov * ov]
  std::vector<double> bar_ovvo;  // [o * v * v * o]
  std::vector<double> bar_b_oo;  // [n_aux * o * o]
  std::vector<double> bar_b_ov;  // [n_aux * o * v]
  std::vector<double> bar_b_vv;  // [n_aux * v * v]
};

/** Return required scratch element counts for DF-RCCSD CPU/CUDA core AOT kernels. */
DfRccsdCoreArenaSizes df_rccsd_core_arena_sizes(std::size_t n_occ, std::size_t n_vir,
                                                bool include_forces) noexcept;

/** Evaluate DF-RCCSD primal correlation energy and singles/doubles residuals on CPU. */
void eval_df_rccsd_core_primal_cpu(const DfRccsdCoreView& g, const double* t1, const double* t2,
                                   double& e_conv_out, std::vector<double>& r1_out,
                                   std::vector<double>& r2_out, std::vector<double>& virt_arena,
                                   std::vector<double>& core_arena, DfRccsdGemmFn gemm,
                                   std::size_t& work_acc);

/** Accumulate direct energy gradient wrt (t1, t2) via compiler-derived df_rccsd_core_rhs. */
void eval_df_rccsd_core_rhs_cpu(std::size_t n_occ, std::size_t n_vir, double bar_energy,
                                const double* fov, const double* ovov, const double* t1,
                                std::span<double> bar_t1_acc, std::span<double> bar_t2_acc,
                                std::vector<double>& core_arena, DfRccsdGemmFn gemm,
                                std::size_t& work_acc);

/** Accumulate residual transpose + DF virtual amplitude VJP wrt (t1, t2). */
void eval_df_rccsd_core_amplitude_vjp_cpu(const DfRccsdCoreView& g, const double* t1,
                                          const double* t2, const double* bar_r1,
                                          const double* bar_r2, std::span<double> bar_t1_acc,
                                          std::span<double> bar_t2_acc,
                                          std::vector<double>& virt_arena,
                                          std::vector<double>& core_arena, DfRccsdGemmFn gemm,
                                          std::size_t& work_acc);

/** Evaluate DF-RCCSD parameter/integral cotangents wrt Fock, ovov/ovvo, and DF factors. */
void eval_df_rccsd_core_parameter_vjp_cpu(const DfRccsdCoreView& g, const double* t1,
                                          const double* t2, double bar_energy, const double* bar_r1,
                                          const double* bar_r2, bool has_bar_r,
                                          DfRccsdCoreParamCotangents& out,
                                          std::vector<double>& virt_arena,
                                          std::vector<double>& core_arena,
                                          const tensor::CpuLinalgPlan& plan, DfRccsdGemmFn gemm,
                                          std::size_t& work_acc);

}  // namespace generativeqc::f12::detail

#endif  // GENERATIVEQC_POSTHF_F12_CCSD_RHF_CORE_INTERNAL_HPP
