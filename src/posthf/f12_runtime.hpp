#ifndef GENERATIVEQC_POSTHF_F12_RUNTIME_HPP
#define GENERATIVEQC_POSTHF_F12_RUNTIME_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "tensor/cpu_linalg.hpp"

#if GENERATIVEQC_HAS_CUDA
#include <cublas_v2.h>
#include <cuda_runtime_api.h>
#endif

namespace generativeqc::f12 {

/** Result of solving the restricted CABS singles linear system and optional
 * stationary Fock reverse-mode adjoint (#3199).
 *
 * The solver diagonalizes the symmetric occupied-occupied (`F_oo`) and
 * external-external (`F_ee`, virtual + CABS) Fock blocks and executes the
 * compiler-emitted dynamic-dimension AOT contractions.
 */
struct CabsSinglesResult {
  double energy{0.0};
  std::vector<double> amplitudes;    // [n_occ, n_ext], row-major
  std::vector<double> residual;      // [n_occ, n_ext], row-major
  std::vector<double> bar_fock;      // [n_ri, n_ri] when compute_fock_vjp is true
  std::vector<double> bar_fock_sym;  // [n_ri, n_ri] symmetrized Fock cotangent
  std::size_t contraction_work{0};   // semantic contraction summands from AOT metadata
};

/** Result of evaluating Dunlap's robust density-fitting Coulomb response (#3199/#3200). */
struct CoulombFitResponseResult {
  std::vector<double> fit;               // [n_aux, n_pairs], row-major
  std::vector<double> metric_bar;        // [n_aux, n_aux], row-major
  std::vector<double> three_center_bar;  // [n_aux, n_pairs], row-major
  std::size_t contraction_work{0};
};

/** Result of evaluating a virtual-bounded CCSD-F12b projected V tile (#3201). */
struct CcsdF12VTileResult {
  std::vector<double> v;  // [n_left, n_right], row-major
  std::size_t contraction_work{0};
};

/** Reverse-mode cotangents of a virtual-bounded CCSD-F12b projected V tile (#3201). */
struct CcsdF12VTileVjpResult {
  std::vector<double> bar_fit_left;           // [n_aux, n_left, n_obs]
  std::vector<double> bar_geminal_coulomb;    // [n_left, n_right]
  std::vector<double> bar_geminal_obs;        // [n_obs, n_obs]
  std::vector<double> bar_raw_coulomb_right;  // [n_aux, n_right, n_obs]
  std::size_t contraction_work{0};
};

/** Result of evaluating the scaled bilinear (T+) triples correction and its
 * exact energy cotangents (#3202).
 */
struct TPlusResult {
  double energy{0.0};
  std::vector<double> mp2_cotangent;      // [n_channels]
  std::vector<double> f12_cotangent;      // [n_channels]
  std::vector<double> triples_cotangent;  // [n_channels]
  std::size_t active_channels{0};
  std::size_t contraction_work{0};
};

/** Result of linearly combining focal-point energies and Cartesian forces (#3206). */
struct FocalCombineResult {
  double total_energy{0.0};
  std::vector<double> total_force;  // [n_coords]
  std::size_t contraction_work{0};
};

/** Solve restricted CABS singles on CPU using build-time AOT BLAS contractions.
 *
 * Requires `n_occ > 0`, `n_ri > n_occ`, `fock.size() == n_ri * n_ri`, and
 * finite Fock entries. Throws `std::invalid_argument` on invalid shapes or
 * non-finite inputs, and `std::runtime_error` on non-finite results.
 */
[[nodiscard]] CabsSinglesResult solve_cabs_singles_cpu(std::size_t n_occ, std::size_t n_ri,
                                                       std::span<const double> fock,
                                                       bool compute_fock_vjp = true,
                                                       const tensor::CpuLinalgPlan& plan = {});

/** Evaluate Dunlap's robust DF Coulomb response on CPU via build-time AOT kernels. */
[[nodiscard]] CoulombFitResponseResult evaluate_coulomb_fit_response_cpu(
    std::size_t n_aux, std::size_t n_pairs, std::span<const double> fit_bar,
    std::span<const double> metric_whitener, std::span<const double> three_center,
    const tensor::CpuLinalgPlan& plan = {});

/** Evaluate a virtual-bounded CCSD-F12b projected V tile on CPU via AOT kernels. */
[[nodiscard]] CcsdF12VTileResult evaluate_ccsd_f12_v_tile_cpu(
    std::size_t n_obs, std::size_t n_aux, std::size_t n_left, std::size_t n_right,
    std::span<const double> fit_left, std::span<const double> geminal_coulomb,
    std::span<const double> geminal_obs, std::span<const double> raw_coulomb_right,
    const tensor::CpuLinalgPlan& plan = {});

/** Pull back a virtual-bounded CCSD-F12b projected V tile cotangent on CPU. */
[[nodiscard]] CcsdF12VTileVjpResult pullback_ccsd_f12_v_tile_cpu(
    std::size_t n_obs, std::size_t n_aux, std::size_t n_left, std::size_t n_right,
    std::span<const double> bar_v, std::span<const double> fit_left,
    std::span<const double> geminal_obs, std::span<const double> raw_coulomb_right,
    const tensor::CpuLinalgPlan& plan = {});

/** Evaluate the scaled bilinear (T+) correction and optional cotangents on CPU.
 *
 * `inactive` is optional; when non-empty it must match `mp2.size()` and any
 * non-zero entry marks a structurally inactive spin channel whose energy and
 * cotangents are strictly zero even when `mp2[c] == 0.0`. Active channels with
 * `mp2[c] == 0.0` are rejected as singular without introducing fixed thresholds,
 * preserving full floating-point scale invariance across extreme exponents.
 * When `compute_cotangents` is false, the energy-only AOT kernel is used so
 * extreme-scale energy requests are not rejected due to unrepresentable
 * cotangent intermediates (and cotangent vectors remain empty).
 */
[[nodiscard]] TPlusResult evaluate_tplus_cpu(std::span<const double> mp2,
                                             std::span<const double> f12_increment,
                                             std::span<const double> triples,
                                             std::span<const std::uint8_t> inactive = {},
                                             bool compute_cotangents = true);

/** Combine focal-point component energies and forces linearly on CPU. */
[[nodiscard]] FocalCombineResult combine_focal_components_cpu(
    std::span<const double> weights, std::span<const double> component_energies,
    std::span<const double> component_forces, std::size_t n_coords,
    const tensor::CpuLinalgPlan& plan = {});

#if GENERATIVEQC_HAS_CUDA

/** Solve restricted CABS singles on CUDA using a caller-owned cuBLAS handle.
 *
 * The borrowed `handle` must use `CUBLAS_POINTER_MODE_HOST` and must already be
 * bound to `stream` so caller-owned custom cuBLAS workspaces are never cleared
 * by `cublasSetStream`.
 *
 * Small `F_oo`/`F_ee` block eigendecompositions run on host using `eigen_plan`,
 * while all contractions, residual evaluations, and reverse-mode Fock VJP
 * reductions run on device via build-time CUDA/cuBLAS AOT kernels with
 * `device_nonfinite_flag` auditing.
 */
[[nodiscard]] CabsSinglesResult solve_cabs_singles_cuda(
    std::size_t n_occ, std::size_t n_ri, std::span<const double> fock, cublasHandle_t handle,
    cudaStream_t stream = nullptr, bool compute_fock_vjp = true,
    const tensor::CpuLinalgPlan& eigen_plan = {});

/** Evaluate Dunlap's robust DF Coulomb response on CUDA via AOT kernels. */
[[nodiscard]] CoulombFitResponseResult evaluate_coulomb_fit_response_cuda(
    std::size_t n_aux, std::size_t n_pairs, std::span<const double> fit_bar,
    std::span<const double> metric_whitener, std::span<const double> three_center,
    cublasHandle_t handle, cudaStream_t stream = nullptr);

/** Evaluate a virtual-bounded CCSD-F12b projected V tile on CUDA via AOT kernels. */
[[nodiscard]] CcsdF12VTileResult evaluate_ccsd_f12_v_tile_cuda(
    std::size_t n_obs, std::size_t n_aux, std::size_t n_left, std::size_t n_right,
    std::span<const double> fit_left, std::span<const double> geminal_coulomb,
    std::span<const double> geminal_obs, std::span<const double> raw_coulomb_right,
    cublasHandle_t handle, cudaStream_t stream = nullptr);

/** Pull back a virtual-bounded CCSD-F12b projected V tile cotangent on CUDA. */
[[nodiscard]] CcsdF12VTileVjpResult pullback_ccsd_f12_v_tile_cuda(
    std::size_t n_obs, std::size_t n_aux, std::size_t n_left, std::size_t n_right,
    std::span<const double> bar_v, std::span<const double> fit_left,
    std::span<const double> geminal_obs, std::span<const double> raw_coulomb_right,
    cublasHandle_t handle, cudaStream_t stream = nullptr);

/** Evaluate the scaled bilinear (T+) correction and optional cotangents on CUDA. */
[[nodiscard]] TPlusResult evaluate_tplus_cuda(std::span<const double> mp2,
                                              std::span<const double> f12_increment,
                                              std::span<const double> triples,
                                              cublasHandle_t handle, cudaStream_t stream = nullptr,
                                              std::span<const std::uint8_t> inactive = {},
                                              bool compute_cotangents = true);

/** Combine focal-point component energies and forces linearly on CUDA. */
[[nodiscard]] FocalCombineResult combine_focal_components_cuda(
    std::span<const double> weights, std::span<const double> component_energies,
    std::span<const double> component_forces, std::size_t n_coords, cublasHandle_t handle,
    cudaStream_t stream = nullptr);

/** Device-owning wrapper around `combine_focal_components_cuda` using compiler AOT kernels. */
[[nodiscard]] FocalCombineResult combine_focal_components_cuda_device(
    std::span<const double> weights, std::span<const double> component_energies,
    std::span<const double> component_forces, std::size_t n_coords, int device_id = 0);

#endif  // GENERATIVEQC_HAS_CUDA

}  // namespace generativeqc::f12

#endif  // GENERATIVEQC_POSTHF_F12_RUNTIME_HPP
