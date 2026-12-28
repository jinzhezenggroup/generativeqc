#ifndef GENERATIVEQC_POSTHF_F12_CCSD_UHF_INTERNAL_HPP
#define GENERATIVEQC_POSTHF_F12_CCSD_UHF_INTERNAL_HPP

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include "posthf/f12_molecular.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12::detail {

#if GENERATIVEQC_HAS_CUDA
class RobustDfPairCudaEvaluator;
#endif

/** RAII thread-local CPU BLAS plan binder for UHF DF-UCCSD / F12 AOT GEMM callbacks. */
class ScopedUccsdLinalgPlan {
 public:
  explicit ScopedUccsdLinalgPlan(const tensor::CpuLinalgPlan& plan,
                                 bool use_compensated_pair_gemm = false) noexcept;
  ~ScopedUccsdLinalgPlan() noexcept;
  void set_compensated_pair_gemm(bool enable) noexcept;
#if GENERATIVEQC_HAS_CUDA
  void set_cuda_rdf(RobustDfPairCudaEvaluator* eval) noexcept;
  void set_cuda_device(int dev) noexcept;
#endif
  ScopedUccsdLinalgPlan(const ScopedUccsdLinalgPlan&) = delete;
  ScopedUccsdLinalgPlan& operator=(const ScopedUccsdLinalgPlan&) = delete;

 private:
  const tensor::CpuLinalgPlan* previous_;
  bool previous_compensated_;
#if GENERATIVEQC_HAS_CUDA
  RobustDfPairCudaEvaluator* previous_cuda_rdf_;
  int previous_cuda_device_;
#endif
};

void dispatch_uccsd_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n, std::size_t k,
                         double alpha, const double* a, std::size_t lda, const double* b,
                         std::size_t ldb, double beta, double* c, std::size_t ldc);

void dispatch_uccsd_pair_gemm(bool trans_a, bool trans_b, std::size_t m, std::size_t n,
                              std::size_t k, double alpha, const double* a, std::size_t lda,
                              const double* b, std::size_t ldb, double beta, double* c,
                              std::size_t ldc);

std::vector<double> build_robust_df_pair_matrix_uhf(
    std::size_t n_aux, std::size_t n_ri, std::size_t n_rows, std::size_t row_off,
    std::size_t n_cols, std::size_t col_off, const std::vector<double>& fit_i,
    const std::vector<double>& fit_j, const std::vector<double>& raw_op_i,
    const std::vector<double>& raw_op_j, const std::vector<double>& metric_op,
    const tensor::CpuLinalgPlan& plan);

void pullback_robust_df_pair_matrix_uhf(
    std::size_t n_aux, std::size_t n_occ_left, std::size_t n_occ_right, std::size_t n_ri,
    std::size_t i_occ, std::size_t j_occ, std::size_t n_rows, std::size_t row_off,
    std::size_t n_cols, std::size_t col_off, const std::vector<double>& bar_m,
    const std::vector<double>& fit_i, const std::vector<double>& fit_j,
    const std::vector<double>& raw_op_i, const std::vector<double>& raw_op_j,
    const std::vector<double>& metric_op, std::vector<double>& bar_fit_left,
    std::vector<double>& bar_fit_right, std::vector<double>& bar_raw_left,
    std::vector<double>& bar_raw_right, std::vector<double>& bar_metric_op,
    const tensor::CpuLinalgPlan& plan);

std::vector<double> dress_opp_spin_ri(std::size_t n_ri, const std::vector<double>& mat,
                                      const std::vector<double>& s_ab,
                                      const tensor::CpuLinalgPlan& plan);

std::vector<double> pullback_dress_opp_spin_ri(std::size_t n_ri, const std::vector<double>& bar_out,
                                               const std::vector<double>& mat,
                                               const std::vector<double>& s_ab,
                                               std::vector<double>& bar_s_ab,
                                               const tensor::CpuLinalgPlan& plan);

/** Antisymmetrized spin-orbital physicists' ERI blocks built from DF factors B_a, B_b
 * (ZERO O(V^4) allocation; works in both canonical and localized active occupied frames). */
struct UccsdIntegrals {
  std::size_t oa{0}, ob{0}, va{0}, vb{0}, oa_full{0}, ob_full{0}, n_mo{0}, n_aux{0};
  std::vector<std::size_t> active_occ_a, active_occ_b;
  std::vector<double> ba_oo, ba_ov, ba_vv;
  std::vector<double> bb_oo, bb_ov, bb_vv;
  std::vector<double> foo_a, fov_a, fvv_a;
  std::vector<double> foo_b, fov_b, fvv_b;
  std::vector<double> goooo_aa, goooo_bb, goooo_ab;
  std::vector<double> gooov_aa, gooov_bb, gooov_ab, gooov_ba;
  std::vector<double> goovv_aa, goovv_bb, goovv_ab;
  std::vector<double> govov_aa, govov_bb, govov_ab, govov_ba;
};

struct UccsdIntegralCotangents {
  std::vector<double> bar_foo_a, bar_fov_a, bar_fvv_a;
  std::vector<double> bar_foo_b, bar_fov_b, bar_fvv_b;
  std::vector<double> bar_goooo_aa, bar_goooo_bb, bar_goooo_ab;
  std::vector<double> bar_gooov_aa, bar_gooov_bb, bar_gooov_ab, bar_gooov_ba;
  std::vector<double> bar_goovv_aa, bar_goovv_bb, bar_goovv_ab;
  std::vector<double> bar_govov_aa, bar_govov_bb, bar_govov_ab, bar_govov_ba;
  std::vector<double> bar_ba_ov, bar_bb_ov;
  std::vector<double> bar_ba_vv, bar_bb_vv;

  explicit UccsdIntegralCotangents(const UccsdIntegrals& g)
      : bar_foo_a(g.oa * g.oa, 0.0),
        bar_fov_a(g.oa * g.va, 0.0),
        bar_fvv_a(g.va * g.va, 0.0),
        bar_foo_b(g.ob * g.ob, 0.0),
        bar_fov_b(g.ob * g.vb, 0.0),
        bar_fvv_b(g.vb * g.vb, 0.0),
        bar_goooo_aa(g.goooo_aa.size(), 0.0),
        bar_goooo_bb(g.goooo_bb.size(), 0.0),
        bar_goooo_ab(g.goooo_ab.size(), 0.0),
        bar_gooov_aa(g.gooov_aa.size(), 0.0),
        bar_gooov_bb(g.gooov_bb.size(), 0.0),
        bar_gooov_ab(g.gooov_ab.size(), 0.0),
        bar_gooov_ba(g.gooov_ba.size(), 0.0),
        bar_goovv_aa(g.goovv_aa.size(), 0.0),
        bar_goovv_bb(g.goovv_bb.size(), 0.0),
        bar_goovv_ab(g.goovv_ab.size(), 0.0),
        bar_govov_aa(g.govov_aa.size(), 0.0),
        bar_govov_bb(g.govov_bb.size(), 0.0),
        bar_govov_ab(g.govov_ab.size(), 0.0),
        bar_govov_ba(g.govov_ba.size(), 0.0),
        bar_ba_ov(g.ba_ov.size(), 0.0),
        bar_bb_ov(g.bb_ov.size(), 0.0),
        bar_ba_vv(g.ba_vv.size(), 0.0),
        bar_bb_vv(g.bb_vv.size(), 0.0) {}
};

UccsdIntegrals build_uccsd_integrals(
    const std::vector<std::size_t>& active_occ_a, const std::vector<std::size_t>& active_occ_b,
    std::size_t oa_full, std::size_t ob_full, std::size_t va, std::size_t vb, std::size_t n_aux,
    std::size_t n_ri, const std::vector<double>& fock_ri_a, const std::vector<double>& fock_ri_b,
    const std::vector<double>& b_mo_a, const std::vector<double>& b_mo_b,
    const tensor::CpuLinalgPlan& plan);

void pullback_uccsd_integrals(const UccsdIntegrals& g, const UccsdIntegralCotangents& bg,
                              std::size_t n_ri, MolecularF12UhfRiCotangents& cot,
                              const tensor::CpuLinalgPlan& plan);

void eval_uccsd_residuals_aot(const UccsdIntegrals& g, const std::vector<double>& t1a,
                              const std::vector<double>& t1b, const std::vector<double>& t2aa,
                              const std::vector<double>& t2ab, const std::vector<double>& t2bb,
                              std::size_t aux_tile, double& e_conv_out, std::vector<double>& r1a,
                              std::vector<double>& r1b, std::vector<double>& r2aa,
                              std::vector<double>& r2ab, std::vector<double>& r2bb,
                              std::size_t& work_acc);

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
                            std::size_t& work_acc);

struct UhfTriplesEvalResult {
  double e_total{0.0};
  std::array<double, 4> sector_energies{};  // aaa, aab, abb, bbb
  std::array<double, 4> sector_triples{};   // triple counts per sector
  std::vector<double> e_occ_alpha;          // [oa]
  std::vector<double> e_occ_beta;           // [ob]
  std::size_t work{0};
};

struct UhfTriplesAdjoint {
  std::vector<double> bar_t1a, bar_t1b;
  std::vector<double> bar_t2aa, bar_t2ab, bar_t2bb;
  UccsdIntegralCotangents* bg{nullptr};
  std::span<const double> w_occ_alpha;  // [oa] weight per alpha occupied orbital (1.0 for (T))
  std::span<const double> w_occ_beta;   // [ob] weight per beta occupied orbital (1.0 for (T))
};

UhfTriplesEvalResult run_uhf_spin_blocked_triples(
    const UccsdIntegrals& g, const std::vector<double>& eps_oa, const std::vector<double>& eps_va,
    const std::vector<double>& eps_ob, const std::vector<double>& eps_vb,
    const std::vector<double>& t1a, const std::vector<double>& t1b, const std::vector<double>& t2aa,
    const std::vector<double>& t2ab, const std::vector<double>& t2bb, UhfTriplesAdjoint* adj,
    const tensor::CpuLinalgPlan& plan);

}  // namespace generativeqc::f12::detail

#endif  // GENERATIVEQC_POSTHF_F12_CCSD_UHF_INTERNAL_HPP
