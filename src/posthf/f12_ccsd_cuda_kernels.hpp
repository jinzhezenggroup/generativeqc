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

// For small blocks the generated Q-tiled ladder amortizes launches much
// better than one matmul per auxiliary. Choose once for the full solve,
// including its workspace and anchor policy. Nine same-spin orbitals
// already exceed 32 distinct pairs. Short-circuit before multiplying sizes.
constexpr bool use_large_uhf_ccsd_primal(std::size_t oa, std::size_t ob, std::size_t va,
                                         std::size_t vb) noexcept {
  return va >= 128 || vb >= 128 || oa >= 9 || ob >= 9 || oa * ob >= 32;
}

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

/** Outputs of compiler-generated CUDA UHF MP2-F12 pair primal evaluation. */
struct UhfMp2F12PairsCudaOutput {
  double f12_energy{0.0};
  std::vector<double> e_f12_occ_alpha;
  std::vector<double> e_f12_occ_beta;
};

/**
 * Evaluate active open-shell UHF MP2-F12/3C(FIX) same-spin (aa, bb) and opposite-spin (ab)
 * pair energies and/or VJPs on GPU using build-time compiler-generated CUDA AOT kernels
 * (`generated_f12_mp2_same_spin_cuda.cuh`, `generated_f12_mp2_opp_spin_cuda.cuh`).
 */
UhfMp2F12PairsCudaOutput eval_uhf_mp2_f12_pairs_cuda(
    int device_id, const PreparedMolecularUhfF12State& state,
    const std::vector<std::size_t>& active_occ_a, const std::vector<std::size_t>& active_occ_b,
    bool run_primal, std::span<const double> w_ord_a, std::span<const double> w_ord_b,
    std::span<const double> w_f12_a, std::span<const double> w_f12_b,
    MolecularF12UhfRiCotangents* mp2_ord_cot_out, MolecularF12UhfRiCotangents* mp2_f12_cot_out,
    MolecularF12UhfRiCotangents* weighted_cot_out, std::size_t& work_acc);

/**
 * Device-resident CUDA AOT evaluator for UHF CCSD-F12b coupling residuals, coupling energy,
 * and exact reverse-mode VJPs (`generated_f12_ucc_f12_ss_cuda.cuh`,
 * `generated_f12_ucc_f12_ab_cuda.cuh`).
 */
class UhfF12CouplingCudaEvaluator {
 public:
  UhfF12CouplingCudaEvaluator(int device_id, std::size_t oa, std::size_t ob, std::size_t va,
                              std::size_t vb, std::span<const double> c_aa,
                              std::span<const double> v_aa, std::span<const double> v_vo_aa,
                              std::span<const double> c_bb, std::span<const double> v_bb,
                              std::span<const double> v_vo_bb, std::span<const double> c_ab,
                              std::span<const double> v_ab, std::span<const double> v_vo_ab,
                              std::span<const double> v_ov_ab);
  ~UhfF12CouplingCudaEvaluator() noexcept;

  UhfF12CouplingCudaEvaluator(const UhfF12CouplingCudaEvaluator&) = delete;
  UhfF12CouplingCudaEvaluator& operator=(const UhfF12CouplingCudaEvaluator&) = delete;

  void eval_res(std::span<const double> t1a, std::span<const double> t1b, std::vector<double>& r1a,
                std::vector<double>& r1b, std::vector<double>& r2aa, std::vector<double>& r2ab,
                std::vector<double>& r2bb, std::size_t& work_acc);

  void eval_ene(std::span<const double> t1a, std::span<const double> t1b,
                std::span<const double> t2aa, std::span<const double> t2ab,
                std::span<const double> t2bb, bool do_vjp, double& e_c_out, double& e_v_out,
                double& e_s_out, std::vector<double>* grad_t1a, std::vector<double>* grad_t1b,
                std::vector<double>* grad_t2aa, std::vector<double>* grad_t2ab,
                std::vector<double>* grad_t2bb, std::vector<double>* bar_c_aa,
                std::vector<double>* bar_c_bb, std::vector<double>* bar_c_ab,
                std::vector<double>* bar_v_aa, std::vector<double>* bar_v_bb,
                std::vector<double>* bar_v_ab, std::vector<double>* bar_v_vo_aa,
                std::vector<double>* bar_v_vo_bb, std::vector<double>* bar_v_vo_ab,
                std::vector<double>* bar_v_ov_ab, std::size_t& work_acc);

  void eval_res_vjp(std::span<const double> t1a, std::span<const double> t1b,
                    std::span<const double> l1a, std::span<const double> l1b,
                    std::span<const double> l2aa, std::span<const double> l2ab,
                    std::span<const double> l2bb, std::vector<double>* bt1a,
                    std::vector<double>* bt1b, std::vector<double>* bc_aa,
                    std::vector<double>* bc_bb, std::vector<double>* bc_ab,
                    std::vector<double>* bv_aa, std::vector<double>* bv_bb,
                    std::vector<double>* bv_ab, std::vector<double>* bv_vo_aa,
                    std::vector<double>* bv_vo_bb, std::vector<double>* bv_vo_ab,
                    std::vector<double>* bv_ov_ab, std::size_t& work_acc);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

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

  /**
   * Evaluate DF-RCCSD residuals using the compiler-generated FP32 mixed-precision auxiliary
   * reduction (`dfhoist::run_mixed_auxiliary_cuda`) accumulated in FP64 followed by the FP64
   * core residual (`dfhoist::run_iteration_cuda`). Intended strictly as a warm-start
   * preconverger before exact FP64 polishing to full tolerance.
   * Returns false without modifying outputs if mixed precision is unavailable within budget.
   */
  bool eval_residuals_fp32_virtual(std::span<const double> t1, std::span<const double> t2,
                                   double& e_conv_out, std::vector<double>& r1_out,
                                   std::vector<double>& r2_out, std::size_t& work_acc);

  /**
   * Exact-anchored FP32-delta refinement: keeps all non-D05, H_p, and dt1 cross-terms in exact
   * FP64 and evaluates only the O(O^2 Q V^3) linear increment M_0 * (tau_p - tau_p0) * M_0^T in
   * batched FP32 around the most recent exact FP64 anchor (error <= 1e-7 * ||dtau||).
   * Callers must always certify final convergence with an exact full-FP64 `eval_residuals` call.
   */
  bool eval_residuals_fp32_delta_anchored(std::span<const double> t1, std::span<const double> t2,
                                          double& e_conv_out, std::vector<double>& r1_out,
                                          std::vector<double>& r2_out, std::size_t& work_acc);

  /** Release temporary FP32 warm-start device caches prior to FP64 polishing / (T) / Lambda. */
  void release_fp32_cache() noexcept;

  void eval_residual_vjp(std::span<const double> t1, std::span<const double> t2, double bar_energy,
                         std::span<const double> bar_r1, std::span<const double> bar_r2,
                         std::span<double> bar_t1_out, std::span<double> bar_t2_out,
                         MolecularF12RiCotangents* cot_out,
                         const std::vector<std::size_t>& active_occ, std::size_t n_occ_full,
                         std::size_t n_mo_full, std::size_t n_ri, const tensor::CpuLinalgPlan& plan,
                         std::size_t& work_acc, bool allow_hoisted = true);

  /**
   * Evaluate amplitude-only DF-RCCSD Lambda Jacobian-transpose action (`bar_energy == 0`,
   * `cot_out == nullptr`) using strict IEEE FP32 (`CUBLAS_PEDANTIC_MATH`) AOT kernels with
   * FP64 accumulation across auxiliary tiles. Intended strictly for inner defect-correction
   * solves whose outer residual and convergence certificate remain full FP64.
   * Returns false without poisoning device state if budget/memory or finiteness fails.
   */
  bool eval_residual_vjp_fp32(std::span<const double> t1, std::span<const double> t2,
                              std::span<const double> bar_r1, std::span<const double> bar_r2,
                              std::span<double> bar_t1_out, std::span<double> bar_t2_out,
                              std::size_t& work_acc, bool reuse_t_cache = false,
                              bool allow_hoisted = true);

  /** Release temporary FP32 Lambda device caches immediately after Lambda convergence. */
  void release_lambda_fp32_cache() noexcept;

  /** Enable or disable budget-adaptive resident symmetric 4-center vvvv contraction. */
  void set_resident_vvvv_enabled(bool enabled) noexcept;
  [[nodiscard]] bool has_resident_vvvv_f64() const noexcept;
  [[nodiscard]] bool has_resident_vvvv_f32() const noexcept;
  [[nodiscard]] std::size_t resident_vvvv_bytes() const noexcept;
  void release_resident_vvvv_cache() noexcept;

  /** Enable or disable batched abcijk tiling for RHF (T) triples primal & VJP. */
  void set_batched_triples_enabled(bool enabled) noexcept;
  [[nodiscard]] bool batched_triples_enabled() const noexcept;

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

// The E+F driver already has the forward result before it forms the occupied weights.
// WeightedAdjoint returns zero energy outputs. The combined pass is a parity reference.
enum class UhfTriplesPass { Energy, WeightedAdjoint, EnergyAndWeightedAdjoint };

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
  UhfCcsdCudaEngine(int device_id, const UccsdIntegralsView& g,
                    std::size_t device_memory_budget_bytes = 0);
  ~UhfCcsdCudaEngine() noexcept;

  UhfCcsdCudaEngine(const UhfCcsdCudaEngine&) = delete;
  UhfCcsdCudaEngine& operator=(const UhfCcsdCudaEngine&) = delete;

  void eval_residuals(std::span<const double> t1a, std::span<const double> t1b,
                      std::span<const double> t2aa, std::span<const double> t2ab,
                      std::span<const double> t2bb, std::size_t aux_tile, double& e_conv_out,
                      std::vector<double>& r1a, std::vector<double>& r1b, std::vector<double>& r2aa,
                      std::vector<double>& r2ab, std::vector<double>& r2bb, std::size_t& work_acc);

  bool eval_residuals_fp32_virtual(std::span<const double> t1a, std::span<const double> t1b,
                                   std::span<const double> t2aa, std::span<const double> t2ab,
                                   std::span<const double> t2bb, std::size_t aux_tile,
                                   double& e_conv_out, std::vector<double>& r1a,
                                   std::vector<double>& r1b, std::vector<double>& r2aa,
                                   std::vector<double>& r2ab, std::vector<double>& r2bb,
                                   std::size_t& work_acc);

  bool eval_residuals_fp32_delta_anchored(std::span<const double> t1a, std::span<const double> t1b,
                                          std::span<const double> t2aa,
                                          std::span<const double> t2ab,
                                          std::span<const double> t2bb, std::size_t aux_tile,
                                          double& e_conv_out, std::vector<double>& r1a,
                                          std::vector<double>& r1b, std::vector<double>& r2aa,
                                          std::vector<double>& r2ab, std::vector<double>& r2bb,
                                          std::size_t& work_acc);

  void release_fp32_cache() noexcept;

  // parameters_only requests the final residual-to-integral pullback with zero
  // energy seed. Clears amplitude outputs even on the bounded full-VJP fallback.
  // packed_lambda requires the same-spin doubles seeds from the antisymmetric Lambda unpack.
  void eval_residual_vjp(std::span<const double> t1a, std::span<const double> t1b,
                         std::span<const double> t2aa, std::span<const double> t2ab,
                         std::span<const double> t2bb, double bar_energy,
                         std::span<const double> bar_r1a, std::span<const double> bar_r1b,
                         std::span<const double> bar_r2aa, std::span<const double> bar_r2ab,
                         std::span<const double> bar_r2bb, std::size_t aux_tile,
                         std::vector<double>& bar_t1a, std::vector<double>& bar_t1b,
                         std::vector<double>& bar_t2aa, std::vector<double>& bar_t2ab,
                         std::vector<double>& bar_t2bb, UccsdIntegralCotangentsView* bg,
                         std::size_t& work_acc, bool packed_lambda = false,
                         bool parameters_only = false);

  /**
   * Evaluate amplitude-only DF-UCCSD Lambda Jacobian-transpose action (`bar_energy == 0`,
   * `bg == nullptr`) using strict IEEE FP32 (`CUBLAS_PEDANTIC_MATH`) hoisted AOT kernels and
   * batched SGEMM same-spin/opposite-spin ladders with FP64 accumulation across tiles.
   * Returns false without poisoning device state on budget refusal or non-finite values.
   */
  bool eval_residual_vjp_fp32(std::span<const double> t1a, std::span<const double> t1b,
                              std::span<const double> t2aa, std::span<const double> t2ab,
                              std::span<const double> t2bb, std::span<const double> bar_r1a,
                              std::span<const double> bar_r1b, std::span<const double> bar_r2aa,
                              std::span<const double> bar_r2ab, std::span<const double> bar_r2bb,
                              std::vector<double>& bar_t1a, std::vector<double>& bar_t1b,
                              std::vector<double>& bar_t2aa, std::vector<double>& bar_t2ab,
                              std::vector<double>& bar_t2bb, std::size_t& work_acc,
                              bool packed_lambda = false);

  void release_lambda_fp32_cache() noexcept;

  /** Enable or disable budget-adaptive resident FP32 vvvv (aa/bb antisym + ab) contractions. */
  void set_resident_vvvv_enabled(bool enabled) noexcept;
  [[nodiscard]] bool has_resident_vvvv_f32_aa() const noexcept;
  [[nodiscard]] bool has_resident_vvvv_f32_bb() const noexcept;
  [[nodiscard]] bool has_resident_vvvv_f32_ab() const noexcept;
  [[nodiscard]] std::size_t resident_vvvv_bytes() const noexcept;
  void release_resident_vvvv_cache() noexcept;

  /** Enable or disable batched abcijk tiling for UHF (T) triples (aaa/bbb/aab/abb). */
  void set_batched_triples_enabled(bool enabled) noexcept;
  [[nodiscard]] bool batched_triples_enabled() const noexcept;

  void eval_triples(std::span<const double> eps_oa, std::span<const double> eps_va,
                    std::span<const double> eps_ob, std::span<const double> eps_vb,
                    std::span<const double> t1a, std::span<const double> t1b,
                    std::span<const double> t2aa, std::span<const double> t2ab,
                    std::span<const double> t2bb, std::span<const double> fov_a,
                    std::span<const double> fov_b, UhfTriplesPass pass,
                    std::span<const double> w_occ_a, std::span<const double> w_occ_b,
                    double& e_total_out, std::array<double, 4>& sector_energies_out,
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

/**
 * GPU-accelerated projected V-block evaluator and reverse-mode VJP for RHF/UHF CCSD-F12b.
 *
 * Scientific approximation disclosure (#4025):
 * Evaluates the CCSD-F12b V-coupling block under the OBS-only two-electron projector
 *   Q_12^{OBS} = 1 - P_OBS(1) P_OBS(2),
 * i.e. V[u, v] = fg_obs[u, v] - sum_{p,r,s} b_left[p, u, r] * gem_obs[r, s] * b_right[p, v, s],
 * omitting the occupied x CABS cross terms (-O(1) P_CABS(2) - P_CABS(1) O(2)) of the full
 * strong-orthogonality projector (MP2-F12/3C(FIX) pair blocks remain on the full OBS+CABS RI
 * projector). Forward evaluation and `pullback_full` are exact derivatives of this same functional.
 * Uses symmetrically whitened OBS Coulomb DF factors `b_mo_corr` (cond ~ sqrt(cond(J))),
 * auxiliary-tiled to strictly bound device memory while staying resident when small.
 */
class ProjectedVBlockCudaEvaluator {
 public:
  ProjectedVBlockCudaEvaluator(int device_id, std::size_t n_aux, std::size_t n_mo_l,
                               std::size_t n_mo_r, std::span<const double> b_left,
                               std::span<const double> b_right,
                               std::size_t device_memory_budget_bytes = 0);
  ~ProjectedVBlockCudaEvaluator() noexcept;

  ProjectedVBlockCudaEvaluator(const ProjectedVBlockCudaEvaluator&) = delete;
  ProjectedVBlockCudaEvaluator& operator=(const ProjectedVBlockCudaEvaluator&) = delete;

  [[nodiscard]] bool usable() const noexcept;

  void eval_full(std::span<const double> gem_obs, std::span<const double> fg_obs,
                 std::vector<double>& v_full_out, std::size_t& work_acc);

  void pullback_full(std::span<const double> gem_obs, std::span<const double> bar_v_full,
                     std::span<double> bar_gem_obs_acc, std::span<double> bar_fg_obs_acc,
                     std::span<double> bar_b_left_host_acc, std::span<double> bar_b_right_host_acc,
                     std::size_t& work_acc);

  void flush_bar_b(std::span<double> bar_b_left_host_acc, std::span<double> bar_b_right_host_acc);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/**
 * GPU-accelerated Dunlap robust DF pair matrix evaluator and reverse-mode VJP,
 * automatically using exact IEEE-754 double-double GEMM under ill-conditioned
 * inverse-Cholesky whitening and standard cuBLAS DGEMM otherwise.
 */
class RobustDfPairCudaEvaluator {
 public:
  explicit RobustDfPairCudaEvaluator(int device_id, bool use_compensated = false);
  ~RobustDfPairCudaEvaluator() noexcept;

  RobustDfPairCudaEvaluator(const RobustDfPairCudaEvaluator&) = delete;
  RobustDfPairCudaEvaluator& operator=(const RobustDfPairCudaEvaluator&) = delete;

  std::vector<double> eval(std::size_t n_aux, std::size_t n_rows, std::size_t n_cols,
                           std::span<const double> fit_i, std::span<const double> fit_j,
                           std::span<const double> raw_i, std::span<const double> raw_j,
                           std::span<const double> metric);

  void pullback(std::size_t n_aux, std::size_t n_rows, std::size_t n_cols,
                std::span<const double> bar_m, std::span<const double> fit_i,
                std::span<const double> fit_j, std::span<const double> raw_i,
                std::span<const double> raw_j, std::span<const double> metric,
                std::vector<double>& bar_fit_i, std::vector<double>& bar_raw_i,
                std::vector<double>& bar_fit_j, std::vector<double>& bar_raw_j,
                std::vector<double>& bar_metric);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

#endif  // GENERATIVEQC_HAS_CUDA

}  // namespace generativeqc::f12::detail
