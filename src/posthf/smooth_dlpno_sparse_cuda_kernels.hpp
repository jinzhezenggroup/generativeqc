#pragma once

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <cstddef>

namespace generativeqc::local_cc::detail {

/** Launch fused [B, m, r, r] -> [B, r, m, r] transpose for a pair of tensors. */
cudaError_t launch_transpose_bmrr_to_brmr_pair(const double* b_in, const double* x_in,
                                               double* b_out, double* x_out, std::size_t n_pairs,
                                               std::size_t m, std::size_t r, int grid, int block,
                                               cudaStream_t stream) noexcept;

/** Launch single-tensor [B, m, r, r] -> [B, r, m, r] transpose. */
cudaError_t launch_transpose_bmrr_to_brmr_single(const double* in, double* out, std::size_t n_pairs,
                                                 std::size_t m, std::size_t r, int grid, int block,
                                                 cudaStream_t stream) noexcept;

/** Launch inverse single-tensor [B, r, m, r] -> [B, m, r, r] transpose. */
cudaError_t launch_transpose_brmr_to_bmrr_single(const double* in, double* out, std::size_t n_pairs,
                                                 std::size_t m, std::size_t r, int grid, int block,
                                                 cudaStream_t stream) noexcept;

// Thin host-callable adapters over build-time generated Smooth DLPNO sparse CC
// and local triples CUDA AOT kernels so the ~2,900-LOC host orchestration TU
// compiles with the host C++ compiler instead of nvcc.
std::size_t sparse_cc_pair_coulomb_ring_arena(std::size_t n_aux, std::size_t r);
std::size_t sparse_cc_pair_coulomb_ring_work(std::size_t n_aux, std::size_t r);
const double* run_sparse_cc_pair_coulomb_ring_aot(std::size_t n_aux, std::size_t r,
                                                  const double* bvo_q, const double* xa_q,
                                                  const double* xb_q, double* arena,
                                                  std::size_t arena_elements, cublasHandle_t handle,
                                                  cudaStream_t stream, int* nonfinite);

struct PpLadderVjpAotOut {
  const double* bar_bt_vv{};
  const double* bar_t2{};
};
std::size_t sparse_cc_pair_pp_ladder_vjp_arena(std::size_t m_aux, std::size_t r);
std::size_t sparse_cc_pair_pp_ladder_vjp_work(std::size_t m_aux, std::size_t r);
PpLadderVjpAotOut run_sparse_cc_pair_pp_ladder_vjp_aot(std::size_t m_aux, std::size_t r,
                                                       const double* bar_r_pp, const double* bt_vv,
                                                       const double* t2, double* arena,
                                                       std::size_t arena_elements,
                                                       cublasHandle_t handle, cudaStream_t stream,
                                                       int* nonfinite);

struct CoulombRingVjpAotOut {
  const double* bar_bvo_q{};
  const double* bar_xa_q{};
  const double* bar_xb_q{};
};
std::size_t sparse_cc_pair_coulomb_ring_vjp_arena(std::size_t n_aux, std::size_t r);
std::size_t sparse_cc_pair_coulomb_ring_vjp_work(std::size_t n_aux, std::size_t r);
CoulombRingVjpAotOut run_sparse_cc_pair_coulomb_ring_vjp_aot(
    std::size_t n_aux, std::size_t r, const double* bar_h_coul, const double* bvo_q,
    const double* xa_q, const double* xb_q, double* arena, std::size_t arena_elements,
    cublasHandle_t handle, cudaStream_t stream, int* nonfinite);

struct XBlockVjpAotOut {
  const double* bar_b_ov_q{};
  const double* bar_t_c{};
};
std::size_t sparse_cc_pair_x_block_vjp_arena(std::size_t n_aux, std::size_t r);
std::size_t sparse_cc_pair_x_block_vjp_work(std::size_t n_aux, std::size_t r);
XBlockVjpAotOut run_sparse_cc_pair_x_block_vjp_aot(std::size_t n_aux, std::size_t r,
                                                   const double* b_ov_q, const double* bar_x_dir,
                                                   const double* bar_x_rev, const double* t_c,
                                                   double* arena, std::size_t arena_elements,
                                                   cublasHandle_t handle, cudaStream_t stream,
                                                   int* nonfinite);

struct TriplesSpinEnergyVjpAotOut {
  const double* bar_t{};
  const double* bar_v{};
};
std::size_t smooth_triples_spin_energy_arena(std::size_t rt);
std::size_t smooth_triples_spin_energy_vjp_arena(std::size_t rt);
std::size_t smooth_triples_spin_energy_work(std::size_t rt);
std::size_t smooth_triples_spin_energy_vjp_work(std::size_t rt);
const double* run_smooth_triples_spin_energy_aot(std::size_t rt, const double* t, const double* v,
                                                 double* arena, std::size_t arena_elements,
                                                 cublasHandle_t handle, cudaStream_t stream,
                                                 int* nonfinite);
TriplesSpinEnergyVjpAotOut run_smooth_triples_spin_energy_vjp_aot(
    std::size_t rt, const double* bar_energy, const double* t, const double* v, double* arena,
    std::size_t arena_elements, cublasHandle_t handle, cudaStream_t stream, int* nonfinite);

struct TriplesApplyQVjpAotOut {
  const double* bar_q{};
  const double* bar_x{};
};
std::size_t smooth_triples_apply_q_arena(std::size_t rt);
std::size_t smooth_triples_apply_q_vjp_arena(std::size_t rt);
std::size_t smooth_triples_apply_q_work(std::size_t rt);
std::size_t smooth_triples_apply_q_vjp_work(std::size_t rt);
const double* run_smooth_triples_apply_q_aot(std::size_t rt, const double* q, const double* x,
                                             double* arena, std::size_t arena_elements,
                                             cublasHandle_t handle, cudaStream_t stream,
                                             int* nonfinite);
TriplesApplyQVjpAotOut run_smooth_triples_apply_q_vjp_aot(std::size_t rt, const double* bar_y,
                                                          const double* q, const double* x,
                                                          double* arena, std::size_t arena_elements,
                                                          cublasHandle_t handle,
                                                          cudaStream_t stream, int* nonfinite);

}  // namespace generativeqc::local_cc::detail
