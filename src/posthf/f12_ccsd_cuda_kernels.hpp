#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "posthf/f12_molecular.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::f12::detail {

/** Non-owning view of canonical DF-RCCSD integral blocks for CUDA engine upload. */
struct RccsdDfIntegralsView {
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_aux{0};
  std::span<const double> foo;
  std::span<const double> fov;
  std::span<const double> fvv;
  std::span<const double> oooo;
  std::span<const double> oovv;
  std::span<const double> ovoo;
  std::span<const double> ovov;
  std::span<const double> ovvo;
  std::span<const double> b_oo;
  std::span<const double> b_ov;
  std::span<const double> b_vv;
};

/** Non-owning view of canonical antisymmetrized DF-UCCSD integral blocks (ZERO govvv!). */
struct UccsdIntegralsView {
  std::size_t oa{0};
  std::size_t ob{0};
  std::size_t va{0};
  std::size_t vb{0};
  std::size_t n_aux{0};
  std::span<const double> foo_a, fov_a, fvv_a;
  std::span<const double> foo_b, fov_b, fvv_b;
  std::span<const double> goooo_aa, goooo_bb, goooo_ab;
  std::span<const double> gooov_aa, gooov_bb, gooov_ab, gooov_ba;
  std::span<const double> goovv_aa, goovv_bb, goovv_ab;
  std::span<const double> govov_aa, govov_bb, govov_ab, govov_ba;
  std::span<const double> ba_ov, ba_vv;
  std::span<const double> bb_ov, bb_vv;
};

/** Mutable view of canonical DF-UCCSD integral cotangents (ZERO bar_govvv!). */
struct UccsdIntegralCotangentsView {
  std::span<double> bar_foo_a, bar_fov_a, bar_fvv_a;
  std::span<double> bar_foo_b, bar_fov_b, bar_fvv_b;
  std::span<double> bar_goooo_aa, bar_goooo_bb, bar_goooo_ab;
  std::span<double> bar_gooov_aa, bar_gooov_bb, bar_gooov_ab, bar_gooov_ba;
  std::span<double> bar_goovv_aa, bar_goovv_bb, bar_goovv_ab;
  std::span<double> bar_govov_aa, bar_govov_bb, bar_govov_ab, bar_govov_ba;
  std::span<double> bar_ba_ov, bar_ba_vv;
  std::span<double> bar_bb_ov, bar_bb_vv;
};

#if GENERATIVEQC_HAS_CUDA

/** Outputs of compiler-generated CUDA MP2-F12 pair primal evaluation for RHF CCSD-F12b. */
struct RhfMp2F12PairsCudaOutput {
  std::vector<double> pair_energy;
  std::vector<std::vector<double>> g;
  std::vector<std::vector<double>> inv_gap;
  std::vector<std::vector<double>> c_direct;
  std::vector<std::vector<double>> c_exchange;
};

/**
 * Evaluate all active closed-shell MP2-F12/3C(FIX) diagonal and off-diagonal pairs (and
 * optionally their orbital-weighted VJPs accumulated on device) using the build-time
 * compiler-generated CUDA AOT kernels (`generated_f12_mp2_cuda.cuh`).
 *
 * When `w_f12_occ` is empty every pair VJP uses unit weight `1.0`; otherwise diagonal pair
 * `(i,i)` uses `w_f12_occ[i]` and off-diagonal pair `(i,j)` uses
 * `0.5 * (w_f12_occ[i] + w_f12_occ[j])` (for Kállay (T+) nuclear gradients).
 */
RhfMp2F12PairsCudaOutput eval_rhf_mp2_f12_pairs_cuda(
    int device_id, const PreparedMolecularF12State& state, std::span<const double> fock_ri,
    std::span<const double> exchange_ri, const std::vector<std::size_t>& active_occ,
    std::span<const double> w_f12_occ, bool need_primal_blocks, bool run_vjp,
    MolecularF12RiCotangents* vjp_cot_out, std::size_t device_memory_budget_bytes,
    std::size_t& work_acc);

/** Cumulative GPU telemetry for a device-resident dense CC CUDA engine (#3621 §5). */
struct DenseCcsdCudaTelemetry {
  std::size_t batches{0};
  std::size_t kernels{0};
  std::size_t flops{0};
  std::size_t h2d_bytes{0};
  std::size_t d2h_bytes{0};
  std::size_t sync_count{0};
  double h2d_sec{0.0};
  double kernel_sec{0.0};
  double d2h_sec{0.0};
  double sync_sec{0.0};
};

/**
 * Device-resident CUDA engine for closed-shell DF-RCCSD, Lambda Jacobian-transpose-vector
 * products, parameter VJPs, and S3-symmetric (T)/(T+) triples + VJP (#3602 §4).
 *
 * Uses build-time compiler-generated CUDA AOT kernels (`generated_f12_df_rccsd_core_cuda.cuh`,
 * `generated_f12_rhf_triples_cuda.cuh`) and cuBLAS, with zero dense O(V^4) or O(OV^3) device
 * buffers and zero per-triple or per-auxiliary-slice host synchronization.
 */
class RhfCcsdCudaEngine {
 public:
  RhfCcsdCudaEngine(int device_id, const RccsdDfIntegralsView& g,
                    std::size_t device_memory_budget_bytes = 0);
  ~RhfCcsdCudaEngine() noexcept;

  RhfCcsdCudaEngine(const RhfCcsdCudaEngine&) = delete;
  RhfCcsdCudaEngine& operator=(const RhfCcsdCudaEngine&) = delete;

  void eval_residuals(std::span<const double> t1, std::span<const double> t2, double& e_conv_out,
                      std::vector<double>& r1_out, std::vector<double>& r2_out,
                      std::size_t& work_acc);

  void eval_residual_vjp(std::span<const double> t1, std::span<const double> t2, double bar_energy,
                         std::span<const double> bar_r1, std::span<const double> bar_r2,
                         std::span<double> bar_t1_out, std::span<double> bar_t2_out,
                         MolecularF12RiCotangents* cot_out,
                         const std::vector<std::size_t>& active_occ, std::size_t n_occ_full,
                         std::size_t n_mo_full, std::size_t n_ri, const tensor::CpuLinalgPlan& plan,
                         std::size_t& work_acc);

  void eval_triples_primal(std::span<const double> eps_occ, std::span<const double> eps_vir,
                           std::span<const double> t1, std::span<const double> t2,
                           std::span<const double> ovov_oo, std::span<const double> vo_oov,
                           std::vector<double>& e_t_occ_out, double& e_total_out,
                           std::size_t& work_acc);

  void eval_triples_vjp(std::span<const double> eps_occ, std::span<const double> eps_vir,
                        std::span<const double> t1, std::span<const double> t2,
                        std::span<const double> ovov_oo, std::span<const double> vo_oov,
                        std::span<const double> w_occ, const std::vector<std::size_t>& active_occ,
                        std::size_t n_occ_full, std::size_t n_ri, std::vector<double>& grad_t1_t,
                        std::vector<double>& grad_t2_t, std::vector<double>& bar_ovov_oo,
                        std::vector<double>& bar_vo_oov, std::vector<double>& bar_b_ov_t,
                        std::vector<double>& bar_b_vv_t, std::vector<double>& bar_fock_ri,
                        std::size_t& work_acc);

  /** Observed peak device bytes allocated by this engine across forward residual/triples calls
   *  (0 if no forward method has executed yet). */
  [[nodiscard]] std::size_t peak_forward_device_bytes() const noexcept;

  /** Observed peak device bytes allocated by this engine across reverse VJP calls
   *  (0 if no reverse method has executed yet). */
  [[nodiscard]] std::size_t peak_reverse_device_bytes() const noexcept;

  /** Cumulative forward CUDA telemetry (initial integral upload + residual evaluations). */
  [[nodiscard]] DenseCcsdCudaTelemetry forward_telemetry() const noexcept;

  /** Cumulative reverse CUDA telemetry (residual/parameter VJP evaluations). */
  [[nodiscard]] DenseCcsdCudaTelemetry reverse_telemetry() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/**
 * Device-resident CUDA engine for open-shell DF-UCCSD, Lambda Jacobian-transpose-vector products,
 * parameter VJPs, and spin-blocked (T)/(T+) triples + VJP across aaa, bbb, aab, abb (#3602 §4).
 *
 * Uses build-time compiler-generated CUDA AOT kernels (`generated_f12_df_uccsd_core_cuda.cuh`,
 * `generated_f12_ucc_df_ladder_cuda.cuh`, `generated_f12_uhf_triples_ss_cuda.cuh`,
 * `generated_f12_uhf_triples_aab_cuda.cuh`) and cuBLAS, with zero dense O(V^4) or O(OV^3) device
 * allocations and zero per-triple or per-tile host synchronization.
 */
class UhfCcsdCudaEngine {
 public:
  UhfCcsdCudaEngine(int device_id, const UccsdIntegralsView& g);
  ~UhfCcsdCudaEngine() noexcept;

  UhfCcsdCudaEngine(const UhfCcsdCudaEngine&) = delete;
  UhfCcsdCudaEngine& operator=(const UhfCcsdCudaEngine&) = delete;

  void eval_residuals(std::span<const double> t1a, std::span<const double> t1b,
                      std::span<const double> t2aa, std::span<const double> t2ab,
                      std::span<const double> t2bb, std::size_t aux_tile, double& e_conv_out,
                      std::vector<double>& r1a, std::vector<double>& r1b, std::vector<double>& r2aa,
                      std::vector<double>& r2ab, std::vector<double>& r2bb, std::size_t& work_acc);

  void eval_residual_vjp(std::span<const double> t1a, std::span<const double> t1b,
                         std::span<const double> t2aa, std::span<const double> t2ab,
                         std::span<const double> t2bb, double bar_energy,
                         std::span<const double> bar_r1a, std::span<const double> bar_r1b,
                         std::span<const double> bar_r2aa, std::span<const double> bar_r2ab,
                         std::span<const double> bar_r2bb, std::size_t aux_tile,
                         std::vector<double>& bar_t1a, std::vector<double>& bar_t1b,
                         std::vector<double>& bar_t2aa, std::vector<double>& bar_t2ab,
                         std::vector<double>& bar_t2bb, UccsdIntegralCotangentsView* bg,
                         std::size_t& work_acc);

  void eval_triples(std::span<const double> eps_oa, std::span<const double> eps_va,
                    std::span<const double> eps_ob, std::span<const double> eps_vb,
                    std::span<const double> t1a, std::span<const double> t1b,
                    std::span<const double> t2aa, std::span<const double> t2ab,
                    std::span<const double> t2bb, std::span<const double> fov_a,
                    std::span<const double> fov_b, bool do_rev, std::span<const double> w_occ_a,
                    std::span<const double> w_occ_b, double& e_total_out,
                    std::array<double, 4>& sector_energies_out,
                    std::array<double, 4>& sector_triples_out, std::vector<double>& e_occ_a_out,
                    std::vector<double>& e_occ_b_out, std::vector<double>* bar_t1a,
                    std::vector<double>* bar_t1b, std::vector<double>* bar_t2aa,
                    std::vector<double>* bar_t2ab, std::vector<double>* bar_t2bb,
                    UccsdIntegralCotangentsView* bg, std::size_t& work_acc);

  /** Conservative upper bound (bytes) on peak device allocations required by this engine for the
   *  requested forward/reverse/triples stages, including resident integrals, generated AOT arenas,
   *  triples O(V^3) scratch, and optional cuBLAS workspace (#3621 §2c). */
  [[nodiscard]] static std::size_t estimate_device_bytes(const UccsdIntegralsView& g,
                                                         std::size_t aux_tile, bool with_forces,
                                                         bool with_triples) noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#endif  // GENERATIVEQC_HAS_CUDA

}  // namespace generativeqc::f12::detail
