#include "f12/generated_smooth_local_triples_cuda.cuh"
#include "f12/generated_smooth_sparse_cc_cuda.cuh"
#include "posthf/smooth_dlpno_sparse_cuda_kernels.hpp"

namespace generativeqc::local_cc::detail {
namespace {

/** Fused transpose of two batched [B, m, r, r] row-major tensors into [B, r, m, r] row-major
 *  layout so the second PP-ladder contraction sum_q X[p,q] * B[p,q]^T executes as a single
 *  strided-batched GEMM across all B pairs and all m auxiliary indices. */
__global__ void transpose_bmrr_to_brmr_pair_kernel(const double* __restrict__ b_in,
                                                   const double* __restrict__ x_in,
                                                   double* __restrict__ b_out,
                                                   double* __restrict__ x_out, std::size_t n_pairs,
                                                   std::size_t m, std::size_t r) {
  const std::size_t total = n_pairs * m * r * r;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;

  const std::size_t rr = r * r;
  const std::size_t mrr = m * rr;
  const std::size_t p = tid / mrr;
  const std::size_t rem1 = tid % mrr;
  const std::size_t q = rem1 / rr;
  const std::size_t rem2 = rem1 % rr;
  const std::size_t a = rem2 / r;
  const std::size_t d = rem2 % r;

  const std::size_t dst_idx = p * mrr + (a * m + q) * r + d;
  b_out[dst_idx] = b_in[tid];
  x_out[dst_idx] = x_in[tid];
}

/** Single-tensor transpose [B, m, r, r] -> [B, r, m, r] (used when caching resident B_perm once
 *  or transposing only X during forward resident PP-ladder). */
__global__ void transpose_bmrr_to_brmr_single_kernel(const double* __restrict__ in,
                                                     double* __restrict__ out, std::size_t n_pairs,
                                                     std::size_t m, std::size_t r) {
  const std::size_t total = n_pairs * m * r * r;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;

  const std::size_t rr = r * r;
  const std::size_t mrr = m * rr;
  const std::size_t p = tid / mrr;
  const std::size_t rem1 = tid % mrr;
  const std::size_t q = rem1 / rr;
  const std::size_t rem2 = rem1 % rr;
  const std::size_t a = rem2 / r;
  const std::size_t d = rem2 % r;

  const std::size_t dst_idx = p * mrr + (a * m + q) * r + d;
  out[dst_idx] = in[tid];
}

/** Inverse single-tensor transpose [B, r, m, r] -> [B, m, r, r] (used for final bar_B VJP). */
__global__ void transpose_brmr_to_bmrr_single_kernel(const double* __restrict__ in,
                                                     double* __restrict__ out, std::size_t n_pairs,
                                                     std::size_t m, std::size_t r) {
  const std::size_t total = n_pairs * m * r * r;
  const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (tid >= total) return;

  const std::size_t rr = r * r;
  const std::size_t mrr = m * rr;
  const std::size_t p = tid / mrr;
  const std::size_t rem1 = tid % mrr;
  const std::size_t q = rem1 / rr;
  const std::size_t rem2 = rem1 % rr;
  const std::size_t a = rem2 / r;
  const std::size_t d = rem2 % r;

  const std::size_t src_idx = p * mrr + (a * m + q) * r + d;
  out[tid] = in[src_idx];
}

}  // namespace

cudaError_t launch_transpose_bmrr_to_brmr_pair(const double* b_in, const double* x_in,
                                               double* b_out, double* x_out, std::size_t n_pairs,
                                               std::size_t m, std::size_t r, int grid, int block,
                                               cudaStream_t stream) noexcept {
  transpose_bmrr_to_brmr_pair_kernel<<<grid, block, 0, stream>>>(b_in, x_in, b_out, x_out, n_pairs,
                                                                 m, r);
  return cudaGetLastError();
}

cudaError_t launch_transpose_bmrr_to_brmr_single(const double* in, double* out, std::size_t n_pairs,
                                                 std::size_t m, std::size_t r, int grid, int block,
                                                 cudaStream_t stream) noexcept {
  transpose_bmrr_to_brmr_single_kernel<<<grid, block, 0, stream>>>(in, out, n_pairs, m, r);
  return cudaGetLastError();
}

cudaError_t launch_transpose_brmr_to_bmrr_single(const double* in, double* out, std::size_t n_pairs,
                                                 std::size_t m, std::size_t r, int grid, int block,
                                                 cudaStream_t stream) noexcept {
  transpose_brmr_to_bmrr_single_kernel<<<grid, block, 0, stream>>>(in, out, n_pairs, m, r);
  return cudaGetLastError();
}

namespace cc_cuda = generativeqc::cc::smooth_sparse_cc_cuda_aot;
namespace tr_cuda = generativeqc::cc::smooth_local_triples_cuda_aot;

std::size_t sparse_cc_pair_coulomb_ring_arena(std::size_t n_aux, std::size_t r) {
  return cc_cuda::sparse_cc_pair_coulomb_ring_arena_elements(n_aux, 1, r, 1);
}
std::size_t sparse_cc_pair_coulomb_ring_work(std::size_t n_aux, std::size_t r) {
  return cc_cuda::sparse_cc_pair_coulomb_ring_contraction_work(n_aux, 1, r, 1);
}
const double* run_sparse_cc_pair_coulomb_ring_aot(std::size_t n_aux, std::size_t r,
                                                  const double* bvo_q, const double* xa_q,
                                                  const double* xb_q, double* arena,
                                                  std::size_t arena_elements, cublasHandle_t handle,
                                                  cudaStream_t stream, int* nonfinite) {
  const auto out = cc_cuda::run_sparse_cc_pair_coulomb_ring_cuda(
      n_aux, 1, r, 1,
      cc_cuda::sparse_cc_pair_coulomb_ring_Inputs{.bvo_q = bvo_q, .xa_q = xa_q, .xb_q = xb_q},
      arena, arena_elements, handle, stream, nonfinite);
  return out.h_coul;
}

std::size_t sparse_cc_pair_pp_ladder_vjp_arena(std::size_t m_aux, std::size_t r) {
  return cc_cuda::sparse_cc_pair_pp_ladder_vjp_arena_elements(m_aux, 1, r, 1);
}
std::size_t sparse_cc_pair_pp_ladder_vjp_work(std::size_t m_aux, std::size_t r) {
  return cc_cuda::sparse_cc_pair_pp_ladder_vjp_contraction_work(m_aux, 1, r, 1);
}
PpLadderVjpAotOut run_sparse_cc_pair_pp_ladder_vjp_aot(std::size_t m_aux, std::size_t r,
                                                       const double* bar_r_pp, const double* bt_vv,
                                                       const double* t2, double* arena,
                                                       std::size_t arena_elements,
                                                       cublasHandle_t handle, cudaStream_t stream,
                                                       int* nonfinite) {
  const auto out = cc_cuda::run_sparse_cc_pair_pp_ladder_vjp_cuda(
      m_aux, 1, r, 1,
      cc_cuda::sparse_cc_pair_pp_ladder_vjp_Inputs{.bar_r_pp = bar_r_pp, .bt_vv = bt_vv, .t2 = t2},
      arena, arena_elements, handle, stream, nonfinite);
  return {out.bar_bt_vv, out.bar_t2};
}

std::size_t sparse_cc_pair_coulomb_ring_vjp_arena(std::size_t n_aux, std::size_t r) {
  return cc_cuda::sparse_cc_pair_coulomb_ring_vjp_arena_elements(n_aux, 1, r, 1);
}
std::size_t sparse_cc_pair_coulomb_ring_vjp_work(std::size_t n_aux, std::size_t r) {
  return cc_cuda::sparse_cc_pair_coulomb_ring_vjp_contraction_work(n_aux, 1, r, 1);
}
CoulombRingVjpAotOut run_sparse_cc_pair_coulomb_ring_vjp_aot(
    std::size_t n_aux, std::size_t r, const double* bar_h_coul, const double* bvo_q,
    const double* xa_q, const double* xb_q, double* arena, std::size_t arena_elements,
    cublasHandle_t handle, cudaStream_t stream, int* nonfinite) {
  const auto out = cc_cuda::run_sparse_cc_pair_coulomb_ring_vjp_cuda(
      n_aux, 1, r, 1,
      cc_cuda::sparse_cc_pair_coulomb_ring_vjp_Inputs{
          .bar_h_coul = bar_h_coul, .bvo_q = bvo_q, .xa_q = xa_q, .xb_q = xb_q},
      arena, arena_elements, handle, stream, nonfinite);
  return {out.bar_bvo_q, out.bar_xa_q, out.bar_xb_q};
}

std::size_t sparse_cc_pair_x_block_vjp_arena(std::size_t n_aux, std::size_t r) {
  return cc_cuda::sparse_cc_pair_x_block_vjp_arena_elements(n_aux, 1, r, 1);
}
std::size_t sparse_cc_pair_x_block_vjp_work(std::size_t n_aux, std::size_t r) {
  return cc_cuda::sparse_cc_pair_x_block_vjp_contraction_work(n_aux, 1, r, 1);
}
XBlockVjpAotOut run_sparse_cc_pair_x_block_vjp_aot(std::size_t n_aux, std::size_t r,
                                                   const double* b_ov_q, const double* bar_x_dir,
                                                   const double* bar_x_rev, const double* t_c,
                                                   double* arena, std::size_t arena_elements,
                                                   cublasHandle_t handle, cudaStream_t stream,
                                                   int* nonfinite) {
  const auto out = cc_cuda::run_sparse_cc_pair_x_block_vjp_cuda(
      n_aux, 1, r, 1,
      cc_cuda::sparse_cc_pair_x_block_vjp_Inputs{
          .b_ov_q = b_ov_q, .bar_x_dir = bar_x_dir, .bar_x_rev = bar_x_rev, .t_c = t_c},
      arena, arena_elements, handle, stream, nonfinite);
  return {out.bar_b_ov_q, out.bar_t_c};
}

std::size_t smooth_triples_spin_energy_arena(std::size_t rt) {
  return tr_cuda::smooth_triples_spin_energy_arena_elements(rt);
}
std::size_t smooth_triples_spin_energy_vjp_arena(std::size_t rt) {
  return tr_cuda::smooth_triples_spin_energy_vjp_arena_elements(rt);
}
std::size_t smooth_triples_spin_energy_work(std::size_t rt) {
  return tr_cuda::smooth_triples_spin_energy_contraction_work(rt);
}
std::size_t smooth_triples_spin_energy_vjp_work(std::size_t rt) {
  return tr_cuda::smooth_triples_spin_energy_vjp_contraction_work(rt);
}
const double* run_smooth_triples_spin_energy_aot(std::size_t rt, const double* t, const double* v,
                                                 double* arena, std::size_t arena_elements,
                                                 cublasHandle_t handle, cudaStream_t stream,
                                                 int* nonfinite) {
  const auto out = tr_cuda::run_smooth_triples_spin_energy_cuda(
      rt, tr_cuda::smooth_triples_spin_energy_Inputs{.t = t, .v = v}, arena, arena_elements, handle,
      stream, nonfinite);
  return out.energy;
}
TriplesSpinEnergyVjpAotOut run_smooth_triples_spin_energy_vjp_aot(
    std::size_t rt, const double* bar_energy, const double* t, const double* v, double* arena,
    std::size_t arena_elements, cublasHandle_t handle, cudaStream_t stream, int* nonfinite) {
  const auto out = tr_cuda::run_smooth_triples_spin_energy_vjp_cuda(
      rt, tr_cuda::smooth_triples_spin_energy_vjp_Inputs{.bar_energy = bar_energy, .t = t, .v = v},
      arena, arena_elements, handle, stream, nonfinite);
  return {out.bar_t, out.bar_v};
}

std::size_t smooth_triples_apply_q_arena(std::size_t rt) {
  return tr_cuda::smooth_triples_apply_q_arena_elements(rt);
}
std::size_t smooth_triples_apply_q_vjp_arena(std::size_t rt) {
  return tr_cuda::smooth_triples_apply_q_vjp_arena_elements(rt);
}
std::size_t smooth_triples_apply_q_work(std::size_t rt) {
  return tr_cuda::smooth_triples_apply_q_contraction_work(rt);
}
std::size_t smooth_triples_apply_q_vjp_work(std::size_t rt) {
  return tr_cuda::smooth_triples_apply_q_vjp_contraction_work(rt);
}
const double* run_smooth_triples_apply_q_aot(std::size_t rt, const double* q, const double* x,
                                             double* arena, std::size_t arena_elements,
                                             cublasHandle_t handle, cudaStream_t stream,
                                             int* nonfinite) {
  const auto out = tr_cuda::run_smooth_triples_apply_q_cuda(
      rt, tr_cuda::smooth_triples_apply_q_Inputs{.q = q, .x = x}, arena, arena_elements, handle,
      stream, nonfinite);
  return out.y;
}
TriplesApplyQVjpAotOut run_smooth_triples_apply_q_vjp_aot(std::size_t rt, const double* bar_y,
                                                          const double* q, const double* x,
                                                          double* arena, std::size_t arena_elements,
                                                          cublasHandle_t handle,
                                                          cudaStream_t stream, int* nonfinite) {
  const auto out = tr_cuda::run_smooth_triples_apply_q_vjp_cuda(
      rt, tr_cuda::smooth_triples_apply_q_vjp_Inputs{.bar_y = bar_y, .q = q, .x = x}, arena,
      arena_elements, handle, stream, nonfinite);
  return {out.bar_q, out.bar_x};
}

}  // namespace generativeqc::local_cc::detail
