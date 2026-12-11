#ifndef GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPARSE_HPP
#define GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPARSE_HPP

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/types.hpp"
#include "posthf/smooth_dlpno.hpp"
#include "posthf/smooth_dlpno_triples.hpp"
#include "tensor/cpu_linalg.hpp"

namespace generativeqc::local_cc {

/** Configuration for the unified sparse-block Smooth/Hard DLPNO-MP2/CCSD/(T0)/(T1) molecular
 * driver (Issue #183 / single-stack local-CC execution core).
 *
 * Eliminates all O^2 V^2 and O^3 V^3 dense allocations when spatial/PNO/TNO locality is active:
 * - Only active occupied pairs (w_pair > 0) are materialized, stored in compressed per-pair
 *   PAO (d_ij = O(1)) and PNO (r_ij = O(1)) virtual subspaces.
 * - Local DF integrals and CCSD contractions run in pair/triple-local active auxiliary domains
 *   (m_aux(ij) = O(1)) and active PNO/TNO bases.
 * - Local (T0) streams active triples (enumerated via active-pair adjacency, never O^3) with
 *   O(r_tno^3) scratch memory and zero persistent T3 storage; iterative (T1) stores only active
 *   compressed r_tno^3 blocks bounded by host_memory_budget_bytes.
 * - Supports both SmoothQuintic (C2 smooth weights) and HardPnoMp2Recovery / FullCanonical on
 *   the same sparse engine, with optional bucketed CUDA/cuBLAS execution on GPU.
 */
struct SparseDlpnoOptions {
  /** PNO filtering mode: FullCanonical, HardPnoMp2Recovery, or SmoothQuintic. */
  SmoothPnoMode mode{SmoothPnoMode::SmoothQuintic};
  /** Optional calibrated PNO window preset (Custom uses explicit pno_lo / pno_hi). */
  SmoothPnoPreset preset{SmoothPnoPreset::Custom};
  double pno_lo{1.0e-7};
  double pno_hi{3.33e-7};
  /** Positive energy scale kappa (Hartree) for smooth MP2-pinning residual term. */
  double kappa{1.0};

  /** Number of lowest canonical occupied spatial orbitals frozen from correlation. */
  std::size_t n_frozen_core{0};
  /** Pipek-Mezey occupied orbital localization (disable for canonical controls). */
  bool localize_occupied{true};

  // (A) Atom-summed PAO virtual domain compression (strictly SO(3)-invariant on real-spherical
  //     AO shells; Cartesian l >= 2 shells do not preserve unmetricized component squares):
  bool enable_pao_domain{true};
  double pao_lo{1.0e-4};
  double pao_hi{1.0e-2};
  /** Linear-dependency eigenvalue floor for compressed PAO basis P_ij [V, d_ij]. */
  double pao_ortho_threshold{1.0e-10};
  /** Smooth C2 spectral attenuation window [pao_spec_lo, pao_spec_hi] on PAO Gram eigenvalues
   *  prior to numerical rank drop at max(pao_ortho_threshold, pao_spec_lo). Modes with
   *  lambda <= effective_spec_lo have s(lambda) = 0 and decouple C2-smoothly before dropping;
   *  modes with lambda >= pao_spec_hi retain full unit weight s(lambda) = 1. */
  double pao_spec_lo{1.0e-10};
  double pao_spec_hi{1.0e-4};

  /** Hard spatial-domain control (energy-only): replaces C2 quintic spatial weights (PAO atom
   *  weights, PAO spectral filter, local fitting weights, occupied-pair screening, pair-energy
   *  screening, and triple screening) with step indicators at the upper thresholds. Analytic
   *  force requests fail closed when hard_spatial_domain == true. */
  bool hard_spatial_domain{false};

  // (A2) Optional independent MP2-PNO spectral compression on low-order LMP2 pair energies:
  /** Apply an independent spectral filter W_mp2 = U diag(w_mp2) U^T to the parent LMP2 pair
   *  amplitudes T0_pao before forming mp2_corr_energy and mp2_forces. Changing only the CC-PNO
   *  window [pno_lo, pno_hi] leaves the raw PNO spectrum and low-order MP2 E/F strictly
   *  invariant. */
  bool enable_mp2_pno{false};
  double mp2_pno_lo{5.0e-9};
  double mp2_pno_hi{1.0e-8};
  /** Hard MP2-PNO step control at mp2_pno_hi (energy-only; fails closed with compute_forces). */
  bool hard_mp2_pno{false};

  // (B) Smooth local density-fitting metric M_ij = W_ij J W_ij + gamma (I - W_ij^2):
  bool enable_local_fitting{true};
  double fit_lo{1.0e-4};
  double fit_hi{1.0e-2};
  double fit_gamma{1.0};

  // (C) Atom-summed occupied-pair screening (strictly SO(3)-invariant on real-spherical AO shells)
  //     & smooth MP2 pair-energy screening:
  bool enable_pair_screening{true};
  double pair_lo{1.0e-6};
  double pair_hi{1.0e-3};
  /** Smooth C2 MP2 pair-energy screening (DLPNO T_CutPairs analogue): pairs with
   *  |E_MP2(i,j)| <= pair_energy_lo retain 100% of their LMP2 dispersion energy in
   *  mp2_pno_recovery_energy and are excluded from coupled CCSD and triples contractions. */
  bool enable_pair_energy_screening{true};
  double pair_energy_lo{3.0e-5};
  double pair_energy_hi{1.0e-4};

  // (D) Coupled local DF-CCSD & local perturbative triples:
  bool include_ccsd{true};
  bool filter_singles{true};
  SmoothTriplesModel triples_model{SmoothTriplesModel::None};
  bool enable_tno_filter{true};
  double tno_lo{1.0e-7};
  double tno_hi{1.0e-5};
  bool enable_triple_screening{true};
  double triple_lo{1.0e-7};
  double triple_hi{1.0e-4};
  /** Minimum eigenvalue kept when building compressed PNO/TNO bases (drops exact zeros). */
  double zero_weight_threshold{0.0};

  // Explicit memory budgets (0 = unlimited; positive values fail closed before allocation):
  std::size_t host_memory_budget_bytes{0};
  std::size_t device_memory_budget_bytes{0};

  // Bucketed CUDA execution controls:
  bool use_cuda{false};
  /** Pad bucket PNO/TNO dimensions to multiples of this alignment for batched GPU GEMMs. */
  std::size_t gpu_bucket_alignment{4};

  // Convergence & numerical tolerances:
  double metric_relative_threshold{1.0e-10};
  double scf_energy_tolerance{1.0e-12};
  double scf_density_tolerance{1.0e-11};
  std::size_t scf_max_iterations{128};
  /** Explicit opt-in FP64 commutator-floor fallback for large scalar-FP64 DF-RHF solves. */
  bool allow_scf_fp64_floor_fallback{false};
  double localization_tolerance{1.0e-12};
  std::size_t localization_max_sweeps{400};
  double lmp2_tolerance{1.0e-10};
  std::size_t lmp2_max_iterations{80};
  double ccsd_amplitude_tolerance{1.0e-9};
  double ccsd_energy_tolerance{1.0e-10};
  std::size_t ccsd_max_iterations{100};
  double t1_tolerance{1.0e-9};
  std::size_t t1_max_iterations{60};
  /** Compute exact relaxed analytic Cartesian nuclear forces (-dE/dR, Eh/bohr) of the sparse
   *  molecular energy (including HF, local MP2, sparse CCSD Lambda, and sparse (T0)/(T1)). */
  bool compute_forces{false};
  double lmp2_adjoint_tolerance{1.0e-11};
  std::size_t lmp2_adjoint_max_iterations{100};
  double ccsd_lambda_tolerance{1.0e-9};
  std::size_t ccsd_lambda_max_iterations{120};
  double t1_adjoint_tolerance{1.0e-9};
  std::size_t t1_adjoint_max_iterations{80};
  /** Export per-pair local domains, integral blocks, LMP2 amplitudes, and pair energies for
   *  matched-dense parity audits (disabled by default to avoid extra host memory on large runs). */
  bool export_pair_diagnostics{false};
  /** Export converged localized CCSD operands, residuals, intermediate Fock blocks, and
   *  cross-pair transfer adjacency needed for adjoint/Lambda differentiation (#3605 §6.3-§6.4). */
  bool export_ccsd_adjoint_state{false};
  tensor::CpuLinalgPlan linalg_plan{};
};

/** Per-stage wall-clock timing breakdown (seconds) emitted with every sparse DLPNO run. */
struct SparseDlpnoTimingBreakdown {
  double df_rhf_sec{0.0};
  double localization_sec{0.0};
  double candidate_gen_sec{0.0};
  double global_setup_sec{0.0};
  double local_3c_build_sec{0.0};
  double domain_and_fit_sec{0.0};
  double lmp2_and_pno_sec{0.0};
  double ccsd_sec{0.0};
  double triples_sec{0.0};
  double reverse_triples_sec{0.0};
  double rev_tri_lfit_sec{0.0};
  double rev_tri_ov_sec{0.0};
  double rev_tri_vv_sec{0.0};
  double rev_tri_oo_sec{0.0};
  double rev_tri_tno_sec{0.0};
  double rev_tri_ao_sweep_sec{0.0};
  double reverse_ccsd_lambda_sec{0.0};
  double reverse_lmp2_sec{0.0};
  double reverse_cphf_cpl_sec{0.0};
  double reverse_total_sec{0.0};
  double cuda_h2d_sec{0.0};
  double cuda_kernel_sec{0.0};
  double cuda_d2h_sec{0.0};
  double cuda_sync_sec{0.0};
  double total_sec{0.0};
};

/** Semantic work counts, local block dimensions, and bounded memory telemetry. */
struct SparseDlpnoWorkStats {
  std::size_t n_bf{0};
  std::size_t n_aux{0};
  std::size_t n_occ_total{0};
  std::size_t n_frozen_core{0};
  std::size_t n_act_occ{0};
  std::size_t n_vir{0};
  std::size_t total_unique_pairs{0};
  std::size_t candidate_unique_pairs{0};
  std::size_t visited_candidate_pairs{0};
  std::size_t active_unique_pairs{0};
  std::size_t strong_ccsd_pairs{0};
  std::size_t weak_mp2_pairs{0};
  std::size_t screened_out_pairs{0};
  std::size_t max_occ_neighbors{0};
  double mean_occ_neighbors{0.0};
  std::size_t candidate_unique_triples{0};
  std::size_t active_unique_triples{0};
  std::size_t max_pao_dim{0};
  double mean_pao_dim{0.0};
  std::size_t max_fit_dim{0};
  double mean_fit_dim{0.0};
  std::size_t max_pno_rank{0};
  double mean_pno_rank{0.0};
  std::size_t max_tno_rank{0};
  double mean_tno_rank{0.0};
  std::size_t local_3c_blocks_built{0};
  std::size_t local_3c_storage_bytes{0};
  std::size_t global_setup_bytes{0};
  std::size_t ccsd_transferred_elements{0};
  std::size_t ccsd_local_contraction_flops{0};
  double ccsd_sec_per_iter{0.0};
  std::size_t ccsd_max_active_aux{0};
  double ccsd_mean_active_aux{0.0};
  std::size_t ccsd_max_active_occ_loc{0};
  double ccsd_mean_active_occ_loc{0.0};
  std::size_t ccsd_max_pno_overlap_neighbors{0};
  double ccsd_mean_pno_overlap_neighbors{0.0};
  bool ccsd_used_localized_dressing{false};
  std::size_t peak_pair_state_bytes{0};
  std::size_t peak_triples_bytes{0};
  std::size_t gpu_bucket_count{0};
  std::size_t gpu_triples_batches{0};
  double gpu_padding_overhead_ratio{1.0};
  std::size_t cuda_forward_batches{0};
  std::size_t cuda_forward_kernels{0};
  std::size_t cuda_forward_flops{0};
  std::size_t cuda_reverse_batches{0};
  std::size_t cuda_reverse_kernels{0};
  std::size_t cuda_reverse_flops{0};
  std::size_t cuda_h2d_bytes{0};
  std::size_t cuda_d2h_bytes{0};
  std::size_t cuda_sync_count{0};
  std::size_t cuda_peak_device_bytes{0};
  std::size_t cuda_device_budget_bytes{0};
  std::string cpu_reference_stages{"df_rhf_scf"};
  std::string cuda_fallback_reason;
  std::size_t contraction_flops{0};
  std::size_t reverse_contraction_flops{0};
  std::size_t reverse_peak_bytes{0};
  double cpl_residual_norm{0.0};
  std::string execution_backend{"cpu"};
  bool used_cuda{false};
};

/** Optional per-pair local block export (populated only when export_pair_diagnostics == true). */
struct SparsePairDiagnostic {
  std::size_t i{0};
  std::size_t j{0};
  double w_pair{1.0};
  double w_cc_pair{1.0};
  std::size_t d_pao{0};
  std::size_t m_fit{0};
  std::size_t r_pno{0};
  bool use_global_df{false};
  bool is_weak_mp2_only{false};
  std::vector<std::size_t> active_pao_atoms;
  std::vector<std::size_t> active_fit_aux;
  std::vector<double> p_pao;                 // [n_vir, d_pao]
  std::vector<double> pao_gram_eigenvalues;  // full Gram/A_ij eigenvalues (ascending)
  std::vector<double> pao_spec_weights;      // [d_pao] smooth spectral weights s_k
  std::vector<double> k_pao;                 // [d_pao, d_pao]
  std::vector<double> t0_pao;                // [d_pao, d_pao]
  std::vector<double> raw_pno_occ;           // [d_pao] full raw PNO occupation spectrum
  std::vector<double> mp2_w_pno;             // [d_pao] MP2-PNO weights (when enable_mp2_pno)
  std::vector<double> pno_occ;
  std::vector<double> w_pno;
  double mp2_pair_energy_pao{0.0};
  double mp2_pair_energy_pno{0.0};
};

/** Optional per-triple TNO/screening diagnostic record (populated when export_pair_diagnostics). */
struct SparseTripleDiagnostic {
  std::size_t i{0};
  std::size_t j{0};
  std::size_t k{0};
  double s_ijk{0.0};
  double w_ijk{1.0};
  double w_topo{1.0};
  double w_trip{1.0};
  std::size_t r_tno{0};
  std::vector<double> tno_gram_eigenvalues;  // full compact-Gram eigenvalues (ascending)
  std::vector<double> tno_w_kept;            // [r_tno] kept smooth/hard TNO weights
};

/** Converged localized CCSD operands, intermediate blocks, residuals, and cross-pair transfer
 *  maps exposed for matched-dense parity audits and reverse-mode Lambda differentiation. */
struct SparseCcsdAdjointState {
  std::size_t n_occ{0};
  std::size_t n_vir{0};
  std::size_t n_aux{0};
  std::vector<double> t1;                                   // [n_occ, n_vir]
  std::vector<double> r1_final;                             // [n_occ, n_vir]
  std::vector<double> f_oo_final;                           // [n_occ, n_occ]
  std::vector<std::vector<double>> f_vv_pairs;              // per pair [r_p, r_p] = Q_p^T F_vv Q_p
  std::vector<std::vector<double>> t2_pno;                  // per pair [r_p, r_p]
  std::vector<std::vector<double>> r2_pno_final;            // per pair [r_p, r_p]
  std::vector<std::vector<double>> q_pno;                   // per pair [n_vir, r_p]
  std::vector<std::vector<std::size_t>> overlapping_pairs;  // cross-pair PNO transfer graph
};

/** Complete energy breakdown, convergence telemetry, timings, and work statistics. */
struct SparseDlpnoResult {
  double hf_energy{0.0};
  double mp2_corr_energy{0.0};
  double mp2_pno_recovery_energy{0.0};
  double local_cc_increment_energy{0.0};
  double ccsd_corr_energy{0.0};
  double triples_energy{0.0};
  double total_corr_energy{0.0};
  double total_energy{0.0};

  std::size_t scf_iterations{0};
  std::size_t localization_sweeps{0};
  std::size_t lmp2_iterations{0};
  std::size_t ccsd_iterations{0};
  double ccsd_residual_norm{0.0};
  std::size_t triples_iterations{0};
  std::size_t lmp2_adjoint_iterations{0};
  std::size_t ccsd_lambda_iterations{0};
  double ccsd_lambda_residual_norm{0.0};
  std::size_t triples_lambda_iterations{0};

  // Relaxed analytic Cartesian nuclear forces (-dE/dR, Eh/bohr, length 3*natoms when computed):
  std::vector<double> hf_forces;
  std::vector<double> mp2_forces;
  std::vector<double> cc_increment_forces;
  std::vector<double> triples_forces;
  std::vector<double> corr_forces;
  std::vector<double> total_forces;

  SparseDlpnoTimingBreakdown timing{};
  SparseDlpnoWorkStats stats{};
  std::vector<SparsePairDiagnostic> pair_diagnostics;
  std::vector<SparseTripleDiagnostic> triple_diagnostics;
  SparseCcsdAdjointState ccsd_adjoint_state{};
};

/** Execute bounded sparse-block Smooth/Hard DLPNO-MP2/CCSD/(T0)/(T1) on CPU. */
[[nodiscard]] SparseDlpnoResult compute_sparse_dlpno_cpu(const core::System& obs_system,
                                                         const core::System& df_aux_system,
                                                         const SparseDlpnoOptions& options = {});

#if GENERATIVEQC_HAS_CUDA
/** Opaque RAII owner of a prepared stream-bound CudaContractionContext reused across sparse
 *  CCSD iterations so direct cuBLAS ownership stays inside src/tensor/. */
struct SparseCudaContext;
struct SparseCudaContextDeleter {
  void operator()(SparseCudaContext* ptr) const noexcept;
};
using SparseCudaContextPtr = std::unique_ptr<SparseCudaContext, SparseCudaContextDeleter>;

/** Create a prepared stream-bound CUDA contraction context for sparse DLPNO execution.
 *  When `device_memory_budget_bytes > 0`, selects the zero-workspace cuBLAS configuration unless
 *  ample headroom remains above the optional workspace. */
[[nodiscard]] SparseCudaContextPtr create_sparse_cuda_context(
    std::size_t device_memory_budget_bytes = 0);

/** Return exact live allocated device bytes held by `ctx` (including cuBLAS workspace). */
[[nodiscard]] std::size_t allocated_bytes_sparse_cuda(const SparseCudaContext* ctx) noexcept;

/** Runtime probe returning true iff at least one CUDA device is currently visible. */
[[nodiscard]] bool has_visible_cuda_device_sparse() noexcept;

/** Return true when `ctx` currently retains device-resident PP-ladder `b_vv`/`b_vv_perm` buffers
 *  matching `generation` (> 0), allowing callers to skip host packing and H2D upload of `b_vv`. */
[[nodiscard]] bool has_resident_ladder_cuda(const SparseCudaContext* ctx,
                                            std::uint64_t generation) noexcept;

/** Return true when `ctx` retains device-resident PP-ladder factors for `generation` AND the
 *  requested VJP scratch (`need_bar_bt_vv`) fits alongside resident storage within
 *  `device_memory_budget_bytes` (0 = unlimited). When false, callers must pack host `b_vv` so
 *  the VJP path can evict resident storage and execute in streaming mode. */
[[nodiscard]] bool has_resident_ladder_vjp_cuda(
    const SparseCudaContext* ctx, std::uint64_t generation, bool need_bar_bt_vv,
    std::size_t device_memory_budget_bytes = 0) noexcept;

/** Cumulative device execution telemetry for stream-ordered forward or reverse CUDA batches. */
struct SparseCudaTelemetry {
  std::size_t batches{0};
  std::size_t kernels{0};
  std::size_t flops{0};
  std::size_t h2d_bytes{0};
  std::size_t d2h_bytes{0};
  std::size_t sync_count{0};
  std::size_t peak_device_bytes{0};
  double h2d_sec{0.0};
  double kernel_sec{0.0};
  double d2h_sec{0.0};
  double sync_sec{0.0};
};

/** Bucketed CUDA batch payload for sparse particle-particle DF ladder:
 *   For each active pair p in a bucket (padded to rank r_pad, aux m_pad):
 *     R_pp[p] = sum_{q=0}^{m_pad-1} B_vv[p, q] * T[p] * B_vv[p, q]^T.
 */
struct SparseCudaLadderBucket {
  std::size_t n_pairs{0};
  std::size_t r_pad{0};
  std::size_t m_pad{0};
  /** Optional persistent-cache key (>0). When >0 and `has_resident_ladder_cuda(ctx, gen)` is true,
   *  `b_vv` may be omitted (empty) and the device-resident `b_vv`/`b_vv_perm` are reused across
   *  CCSD/Lambda iterations with zero H2D transfer of `b_vv`. */
  std::uint64_t b_vv_generation{0};
  std::vector<double> b_vv;  // [n_pairs, m_pad, r_pad, r_pad] row-major (optional if resident)
  std::vector<double> t2;    // [n_pairs, r_pad, r_pad] row-major
  std::vector<double> r_pp;  // [n_pairs, r_pad, r_pad] output
};

/** Execute bucketed sparse particle-particle DF ladder contractions on GPU via the shared
 * tensor batched-GEMM provider, enforcing device_memory_budget_bytes (0 = unlimited). All H2D
 * transfers, transpose kernels, batched GEMMs, and D2H transfers execute on the same context
 * stream and synchronize before returning. Optional caller-owned SparseCudaContext avoids
 * per-iteration context creation overhead and retains resident `b_vv` buffers when
 * `b_vv_generation` > 0 fits within budget. Returns contraction FLOPs executed. */
[[nodiscard]] std::size_t run_sparse_dlpno_ladder_buckets_cuda(
    std::vector<SparseCudaLadderBucket>& buckets, std::size_t device_memory_budget_bytes = 0,
    SparseCudaContext* existing_context = nullptr, SparseCudaTelemetry* telemetry = nullptr);

/** Bucketed CUDA batch payload for sparse particle-particle DF ladder reverse-mode VJP:
 *   Given forward R_pp[p] = sum_q B[p,q] * T[p] * B[p,q]^T and cotangent bar_R_pp[p]:
 *   - Always computes bar_T[p] = sum_q B[p,q]^T * bar_R_pp[p] * B[p,q] (2 batched GEMMs).
 *   - When `need_bar_bt_vv == true`, also computes bar_B[p,q] = bar_R_pp[p]*B[p,q]*T[p]^T
 *     + bar_R_pp[p]^T*B[p,q]*T[p] (4 batched GEMMs + 1 transpose).
 *   Reuses persistent device-resident `B_perm` across Lambda iterations when `b_vv_generation` > 0.
 */
struct SparseCudaLadderVjpBucket {
  std::size_t n_pairs{0};
  std::size_t r_pad{0};
  std::size_t m_pad{0};
  std::uint64_t b_vv_generation{0};
  bool need_bar_bt_vv{true};
  std::vector<double> b_vv;       // [n_pairs, m_pad, r_pad, r_pad] (optional if resident)
  std::vector<double> bar_r_pp;   // [n_pairs, r_pad, r_pad]
  std::vector<double> t2;         // [n_pairs, r_pad, r_pad] (required when need_bar_bt_vv)
  std::vector<double> bar_t2;     // [n_pairs, r_pad, r_pad] output
  std::vector<double> bar_bt_vv;  // [n_pairs, m_pad, r_pad, r_pad] output (if need_bar_bt_vv)
};

[[nodiscard]] std::size_t run_sparse_dlpno_ladder_vjp_buckets_cuda(
    std::vector<SparseCudaLadderVjpBucket>& buckets, std::size_t device_memory_budget_bytes = 0,
    SparseCudaContext* existing_context = nullptr, SparseCudaTelemetry* telemetry = nullptr);

/** Generic strided-batched row-major GEMM payload on GPU (used for local MP2 exchange K_pao,
 *  correlation integral transforms, and reverse triples numerator contractions). */
struct SparseCudaStridedGemmBatch {
  char trans_a{'N'};
  char trans_b{'N'};
  std::size_t n_items{0};
  std::size_t m{0};
  std::size_t n{0};
  std::size_t k{0};
  double alpha{1.0};
  std::vector<double> lhs;  // [n_items, (trans_a=='N'? m*k : k*m)]
  std::vector<double> rhs;  // [n_items, (trans_b=='N'? k*n : n*k)]
  std::vector<double> out;  // [n_items, m*n]
};

[[nodiscard]] std::size_t run_sparse_dlpno_strided_gemm_batch_cuda(
    SparseCudaStridedGemmBatch& batch, std::size_t device_memory_budget_bytes = 0,
    SparseCudaContext* existing_context = nullptr, SparseCudaTelemetry* telemetry = nullptr);

/** Metadata entry for persistent device-resident static exchange-ring E_kl[m, r] factors. */
struct SparseCudaExchKey {
  std::size_t m{0};
  std::size_t r{0};
  const double* e_kl{nullptr};  // [m * r] row-major
};

/** Variable-size exchange-ring GEMM item sharing resident E_kl[key_idx] across CC & Lambda:
 *  - transpose_e == true  (forward): out[r, n_cols] = E_kl[m, r]^T * rhs[m, n_cols]
 *  - transpose_e == false (reverse): out[m, n_cols] = E_kl[m, r]   * rhs[r, n_cols] */
struct SparseCudaExchGemmItem {
  std::size_t key_idx{0};
  std::size_t m{0};
  std::size_t r{0};
  std::size_t n_cols{0};
  const double* e_kl{nullptr};  // [m * r] (used for streaming fallback when resident cache evicted)
  const double* rhs{nullptr};   // [transpose_e ? m : r, n_cols]
  double* out{nullptr};         // [transpose_e ? r : m, n_cols]
};

/** Execute batched variable-shape exchange-ring E_kl GEMMs on GPU with persistent resident E_kl
 *  caching keyed by `exch_e_generation`, enforcing `device_memory_budget_bytes` (0 = unlimited). */
[[nodiscard]] std::size_t run_sparse_dlpno_exch_ring_batch_cuda(
    bool transpose_e, std::uint64_t exch_e_generation,
    const std::vector<SparseCudaExchKey>& resident_keys,
    const std::vector<SparseCudaExchGemmItem>& items, std::size_t device_memory_budget_bytes = 0,
    SparseCudaContext* existing_context = nullptr, SparseCudaTelemetry* telemetry = nullptr);

/** Compiler-generated CUDA AOT batch for localized CCSD forward Coulomb ring:
 *  computes h_coul[item] via smooth_sparse_cc_cuda_aot::run_sparse_cc_pair_coulomb_ring_cuda. */
struct SparseCudaCoulombRingItem {
  std::size_t n_aux{0};
  std::size_t r{0};
  const double* bvo_q{nullptr};  // [n_aux, r]
  const double* xa_q{nullptr};   // [n_aux, r]
  const double* xb_q{nullptr};   // [n_aux, r]
  double* h_coul_out{nullptr};   // [r, r] (accumulated +=)
};

[[nodiscard]] std::size_t run_sparse_dlpno_coulomb_ring_batch_cuda(
    const std::vector<SparseCudaCoulombRingItem>& items, std::size_t device_memory_budget_bytes = 0,
    SparseCudaContext* existing_context = nullptr, SparseCudaTelemetry* telemetry = nullptr);

/** Compiler-generated CUDA AOT batch for localized CCSD reverse PP ladder VJP:
 *  computes (bar_bt_vv, bar_t2) via
 * smooth_sparse_cc_cuda_aot::run_sparse_cc_pair_pp_ladder_vjp_cuda. */
struct SparseCudaPpLadderVjpItem {
  std::size_t m_aux{0};
  std::size_t r{0};
  const double* bar_r_pp{nullptr};  // [r, r]
  const double* bt_vv{nullptr};     // [m_aux, r, r]
  const double* t2{nullptr};        // [r, r]
  double* bar_bt_vv_out{nullptr};   // [m_aux, r, r] (written)
  double* bar_t2_out{nullptr};      // [r, r] (written)
};

[[nodiscard]] std::size_t run_sparse_dlpno_pp_ladder_vjp_batch_cuda(
    const std::vector<SparseCudaPpLadderVjpItem>& items, std::size_t device_memory_budget_bytes = 0,
    SparseCudaContext* existing_context = nullptr, SparseCudaTelemetry* telemetry = nullptr);

/** Compiler-generated CUDA AOT batch for localized CCSD reverse Coulomb ring VJP:
 *  computes (bar_bvo_q, bar_xa_q, bar_xb_q) via
 *  smooth_sparse_cc_cuda_aot::run_sparse_cc_pair_coulomb_ring_vjp_cuda. */
struct SparseCudaCoulombRingVjpItem {
  std::size_t n_aux{0};
  std::size_t r{0};
  const double* bar_h_coul{nullptr};  // [r, r]
  const double* bvo_q{nullptr};       // [n_aux, r]
  const double* xa_q{nullptr};        // [n_aux, r]
  const double* xb_q{nullptr};        // [n_aux, r]
  double* bar_bvo_q_out{nullptr};     // [n_aux, r] (accumulated +=)
  double* bar_xa_q_out{nullptr};      // [n_aux, r] (accumulated +=)
  double* bar_xb_q_out{nullptr};      // [n_aux, r] (accumulated +=)
};

[[nodiscard]] std::size_t run_sparse_dlpno_coulomb_ring_vjp_batch_cuda(
    const std::vector<SparseCudaCoulombRingVjpItem>& items,
    std::size_t device_memory_budget_bytes = 0, SparseCudaContext* existing_context = nullptr,
    SparseCudaTelemetry* telemetry = nullptr);

/** Compiler-generated CUDA AOT batch for localized CCSD reverse X-block VJP:
 *  computes (bar_b_ov_q, bar_t_c) via
 * smooth_sparse_cc_cuda_aot::run_sparse_cc_pair_x_block_vjp_cuda. */
struct SparseCudaXBlockVjpItem {
  std::size_t n_aux{0};
  std::size_t r{0};
  const double* b_ov_q{nullptr};     // [n_aux, r]
  const double* bar_x_dir{nullptr};  // [n_aux, r]
  const double* bar_x_rev{nullptr};  // [n_aux, r]
  const double* t_c{nullptr};        // [r, r]
  double* bar_b_ov_q_out{nullptr};   // [n_aux, r] (written)
  double* bar_t_c_out{nullptr};      // [r, r] (written)
};

[[nodiscard]] std::size_t run_sparse_dlpno_x_block_vjp_batch_cuda(
    const std::vector<SparseCudaXBlockVjpItem>& items, std::size_t device_memory_budget_bytes = 0,
    SparseCudaContext* existing_context = nullptr, SparseCudaTelemetry* telemetry = nullptr);

/** Compiler-generated CUDA AOT batch for smooth local triples (T0)/(T1) spin energy & VJP:
 *  dispatches smooth_local_triples_cuda_aot::run_smooth_triples_spin_energy_cuda (and VJP). */
struct SparseCudaTriplesSpinEnergyVjpItem {
  std::size_t rt{0};
  double bar_energy{0.0};
  const double* t3{nullptr};  // [rt^3]
  const double* v3{nullptr};  // [rt^3]
  double* energy_out{nullptr};
  double* bar_t3_out{nullptr};  // [rt^3] (optional; nullptr skips VJP)
  double* bar_v3_out{nullptr};  // [rt^3] (optional; nullptr skips VJP)
};

[[nodiscard]] std::size_t run_sparse_dlpno_triples_spin_energy_batch_cuda(
    const std::vector<SparseCudaTriplesSpinEnergyVjpItem>& items,
    std::size_t device_memory_budget_bytes = 0, SparseCudaContext* existing_context = nullptr,
    SparseCudaTelemetry* telemetry = nullptr);

/** Compiler-generated CUDA AOT batch for smooth local triples 3-leg Q/W_tno_semi forward & VJP. */
struct SparseCudaTriplesApplyQItem {
  std::size_t rt{0};
  const double* q{nullptr};      // [rt^2]
  const double* x{nullptr};      // [rt^3]
  const double* bar_y{nullptr};  // [rt^3] (nullptr -> forward apply_q; non-null -> apply_q_vjp)
  double* y_out{nullptr};        // [rt^3] (used when bar_y == nullptr)
  double* bar_q_out{nullptr};    // [rt^2] (accumulated += when bar_y != nullptr)
  double* bar_x_out{nullptr};    // [rt^3] (written when bar_y != nullptr)
};

[[nodiscard]] std::size_t run_sparse_dlpno_triples_apply_q_batch_cuda(
    const std::vector<SparseCudaTriplesApplyQItem>& items,
    std::size_t device_memory_budget_bytes = 0, SparseCudaContext* existing_context = nullptr,
    SparseCudaTelemetry* telemetry = nullptr);

/** Bucketed CUDA batch payload for sparse local TNO (T0)/(T1) numerator contractions:
 *   For each active triple t (padded to TNO rank r_pad, pair rank r_pair_pad), contracts local
 *   factors with projected pair amplitudes via strided-batched GPU GEMMs.
 */
struct SparseCudaTriplesContractionBatch {
  std::size_t n_triples{0};
  std::size_t r_pad{0};
  std::size_t r_pair_pad{0};
  std::vector<double> lhs;  // [n_triples, r_pad * r_pad, r_pair_pad]
  std::vector<double> rhs;  // [n_triples, r_pair_pad, r_pad]
  std::vector<double> out;  // [n_triples, r_pad * r_pad, r_pad]
};

/** Execute batched triples contractions on GPU via the shared tensor batched-GEMM provider with
 * stream-ordered transfers and explicit device_memory_budget_bytes preflight. Optional caller-owned
 * SparseCudaContext avoids per-call context creation overhead. */
[[nodiscard]] std::size_t run_sparse_dlpno_triples_gemm_batch_cuda(
    SparseCudaTriplesContractionBatch& batch, std::size_t device_memory_budget_bytes = 0,
    SparseCudaContext* existing_context = nullptr, SparseCudaTelemetry* telemetry = nullptr);
#endif

}  // namespace generativeqc::local_cc

#endif  // GENERATIVEQC_POSTHF_SMOOTH_DLPNO_SPARSE_HPP
