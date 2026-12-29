#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>

// clang-format off
// Keep unbatched tall-skinny AOT (T) fallback and MP2-F12 on native FP64; UCCSD/Lambda core,
// ladder, F12, and batched (T) route large FP64 GEMMs through Ozaki-II CRT+ESC (s=16, >=55-bit
// ESC guard + transparent native FP64 fallback) on NVIDIA CUDA, while CuMetal retains direct
// tensor::borrowed_* dispatch.
#include "f12/generated_f12_mp2_opp_spin_cuda.cuh"
#include "f12/generated_f12_mp2_same_spin_cuda.cuh"
#include "f12/generated_f12_uhf_triples_aab_cuda.cuh"
#include "f12/generated_f12_uhf_triples_ss_cuda.cuh"
#include "tensor/cuda_ozaki_ii.hpp"
#include "tensor/cuda_ozaki_int8.cuh"
#if !defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL) || !GENERATIVEQC_CUDA_PROVIDER_CUMETAL
#define GENERATIVEQC_AOT_CUDA_DGEMM_HOOK generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_if_profitable
#endif
#include "f12/generated_f12_df_uccsd_core_cuda.cuh"
#include "f12/generated_f12_ucc_df_ladder_cuda.cuh"
#include "f12/generated_f12_ucc_f12_ab_cuda.cuh"
#include "f12/generated_f12_ucc_f12_ss_cuda.cuh"
#include "posthf/f12_ccsd_cuda_common.cuh"
#include "posthf/f12_ccsd_cuda_kernels.hpp"
#include "runtime/f12_profile.hpp"
// clang-format on

namespace generativeqc::f12::detail {
using namespace cc_cuda;
namespace {

__global__ void k_cc_accum_uhf_triple_energy(const double* e_triple, std::size_t i, std::size_t j,
                                             std::size_t k, double* d_sector, double* d_occ_maj,
                                             double* d_occ_min) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const double val = e_triple[0];
    *d_sector += val;
    const double share = val / 3.0;
    d_occ_maj[i] += share;
    d_occ_maj[j] += share;
    d_occ_min[k] += share;
  }
}

__global__ void k_c_to_govvv_slab(const double* c_m, double* g_m, std::size_t v_s, std::size_t v_t,
                                  bool same_spin) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = v_t * v_s * v_t;
  if (idx < total) {
    const std::size_t b = idx / (v_s * v_t);
    const std::size_t rem = idx - b * (v_s * v_t);
    const std::size_t e = rem / v_t;
    const std::size_t f = rem - e * v_t;
    if (same_spin) {
      g_m[idx] = c_m[(e * v_t + b) * v_t + f] - c_m[(f * v_t + b) * v_t + e];
    } else {
      g_m[idx] = c_m[(e * v_t + b) * v_t + f];
    }
  }
}

__global__ void k_bar_govvv_to_bar_c_slab(const double* bar_g_m, double* bar_c_m, std::size_t v_s,
                                          std::size_t v_t, bool same_spin) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t total = v_s * v_t * v_t;
  if (idx < total) {
    const std::size_t e = idx / (v_t * v_t);
    const std::size_t rem = idx - e * (v_t * v_t);
    const std::size_t b = rem / v_t;
    const std::size_t f = rem - b * v_t;
    if (same_spin) {
      bar_c_m[idx] = bar_g_m[(b * v_t + e) * v_t + f] - bar_g_m[(b * v_t + f) * v_t + e];
    } else {
      bar_c_m[idx] = bar_g_m[(b * v_s + e) * v_t + f];
    }
  }
}

__device__ inline void decode_strict_upper_pair(std::size_t p, std::size_t o, std::size_t& i_out,
                                                std::size_t& j_out) {
  // 0 <= i < j < o is isomorphic to 0 <= i <= j' < o - 1 with j = j' + 1.
  const std::size_t om1 = o - 1;
  const std::size_t n_pair = om1 * (om1 + 1) / 2;
  const std::size_t k = n_pair - 1 - p;
  std::size_t r = static_cast<std::size_t>((sqrt(8.0 * static_cast<double>(k) + 1.0) - 1.0) * 0.5);
  while ((r + 1) * (r + 2) / 2 <= k) ++r;
  while (r * (r + 1) / 2 > k) --r;
  const std::size_t i = om1 - 1 - r;
  const std::size_t row_start = i * om1 - i * (i - 1) / 2;
  i_out = i;
  j_out = i + 1 + (p - row_start);
}

__device__ inline std::size_t encode_strict_upper_pair(std::size_t i, std::size_t j,
                                                       std::size_t o) {
  const std::size_t om1 = o - 1;
  return i * om1 - i * (i - 1) / 2 + (j - i - 1);
}

__global__ void k_uhf_cast_f64_to_f32(const double* src, float* dst, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (i < n) dst[i] = static_cast<float>(src[i]);
}

// --- UHF resident FP32 vvvv (aa/bb antisymmetric + ab) & q-batched cross kernels ---

__global__ void k_uhf_transpose_q_vv_to_vv_q(const float* src, float* dst, std::size_t n_aux,
                                             std::size_t vv) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= n_aux * vv) return;
  const std::size_t q = idx / vv;
  const std::size_t ab = idx - q * vv;
  dst[ab * n_aux + q] = src[idx];
}

// Given K_a[(b - a) * v + c, d] = sum_q B_vv[q, a, c] * B_vv[q, b, d] for b in [a+1, v-1],
// scatter W_asym[(a<b), (c<d)] = K_a[(b-a)*v + d, c] - K_a[(b-a)*v + c, d].
__global__ void k_uhf_scatter_ka_to_vvvv_asym(const float* ka, float* w_asym, std::size_t a,
                                              std::size_t v, std::size_t n_asym) {
  const std::size_t n_b = v - 1 - a;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= n_b * n_asym) return;
  const std::size_t db = idx / n_asym;
  const std::size_t col = idx - db * n_asym;
  const std::size_t b = a + 1 + db;
  std::size_t c = 0, d = 0;
  decode_strict_upper_pair(col, v, c, d);
  const std::size_t row = encode_strict_upper_pair(a, b, v);
  const std::size_t base = (db + 1) * v * v;
  w_asym[row * n_asym + col] = ka[base + d * v + c] - ka[base + c * v + d];
}

// Pack antisymmetric [pblk, v, v] -> [pblk, n_asym] via 0.5 * (x[c,d] - x[d,c]).
__global__ void k_uhf_pack_vv_asym(const float* x_p, float* x_asym, std::size_t pblk, std::size_t v,
                                   std::size_t n_asym) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= pblk * n_asym) return;
  const std::size_t p = idx / n_asym;
  const std::size_t col = idx - p * n_asym;
  std::size_t c = 0, d = 0;
  decode_strict_upper_pair(col, v, c, d);
  const std::size_t base = p * v * v;
  x_asym[idx] = 0.5f * (x_p[base + c * v + d] - x_p[base + d * v + c]);
}

// Unpack antisymmetric [pblk, n_asym] -> FP64 [pblk, v, v] (a<b: +val, b<a: -val, a==b: 0).
__global__ void k_uhf_unpack_vv_asym_to_f64(const float* y_asym, double* y_p, std::size_t pblk,
                                            std::size_t v, std::size_t n_asym, bool accum) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= pblk * n_asym) return;
  const std::size_t p = idx / n_asym;
  const std::size_t col = idx - p * n_asym;
  std::size_t a = 0, b = 0;
  decode_strict_upper_pair(col, v, a, b);
  const double val = static_cast<double>(y_asym[idx]);
  const std::size_t base = p * v * v;
  if (accum) {
    y_p[base + a * v + b] += val;
    y_p[base + b * v + a] -= val;
  } else {
    y_p[base + a * v + b] = val;
    y_p[base + b * v + a] = -val;
  }
}

// Scatter K_ab_a[c, b, d] = sum_q B_vv_a[q, a, c] * B_vv_b[q, b, d] into W_ab[(a*vb+b), (c*vb+d)].
__global__ void k_uhf_scatter_ab_slice(const float* kab_a, float* w_ab, std::size_t a,
                                       std::size_t va, std::size_t vb) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t vab = va * vb;
  const std::size_t total = va * vb * vb;
  if (idx >= total) return;
  const std::size_t c = idx / (vb * vb);
  const std::size_t rem = idx - c * (vb * vb);
  const std::size_t b = rem / vb;
  const std::size_t d = rem - b * vb;
  w_ab[(a * vb + b) * vab + (c * vb + d)] = kab_a[idx];
}

__global__ void k_uhf_tr_q_p_ov_to_p_q_ov(const float* src, float* dst, std::size_t qblk,
                                          std::size_t pblk, std::size_t ov) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= qblk * pblk * ov) return;
  const std::size_t q = idx / (pblk * ov);
  const std::size_t rem = idx - q * (pblk * ov);
  const std::size_t p = rem / ov;
  const std::size_t x = rem - p * ov;
  dst[(p * qblk + q) * ov + x] = src[idx];
}

__global__ void k_uhf_tr_p_v_o_to_v_p_o(const float* src, float* dst, std::size_t pblk,
                                        std::size_t v, std::size_t o) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= pblk * v * o) return;
  const std::size_t k = idx % o;
  const std::size_t rem = idx / o;
  const std::size_t a = rem % v;
  const std::size_t p = rem / v;
  dst[(a * pblk + p) * o + k] = src[idx];
}

__global__ void k_uhf_tr_q_v_p_o_to_p_v_q_o(const float* src, float* dst, std::size_t qblk,
                                            std::size_t v, std::size_t pblk, std::size_t o) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= qblk * v * pblk * o) return;
  const std::size_t k = idx % o;
  const std::size_t r1 = idx / o;
  const std::size_t p = r1 % pblk;
  const std::size_t r2 = r1 / pblk;
  const std::size_t c = r2 % v;
  const std::size_t q = r2 / v;
  dst[((p * v + c) * qblk + q) * o + k] = src[idx];
}

// --- Batched abcijk UHF (T) kernels (aaa/bbb and aab/abb) ---

// Pack B matrices X[k_b, r, c] (strided by k_stride) contiguously into [B * r, c].
__global__ void k_uhf_tri_pack_k_rows(const double* base, std::size_t k_stride, double* dst,
                                      std::size_t B, std::size_t rows, std::size_t cols,
                                      bool transpose_rc) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t rc = rows * cols;
  if (idx >= B * rc) return;
  const std::size_t b = idx / rc;
  const std::size_t rem = idx - b * rc;
  if (!transpose_rc) {
    dst[idx] = base[b * k_stride + rem];
  } else {
    // src is [rows, cols], dst is [B * cols, rows]
    const std::size_t c = rem / rows;
    const std::size_t r = rem - c * rows;
    dst[idx] = base[b * k_stride + r * cols + c];
  }
}

__global__ void k_uhf_tri_unpack_k_rows_add(const double* src, double* base, std::size_t k_stride,
                                            std::size_t B, std::size_t rows, std::size_t cols,
                                            bool transpose_rc) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t rc = rows * cols;
  if (idx >= B * rc) return;
  const std::size_t b = idx / rc;
  const std::size_t rem = idx - b * rc;
  if (!transpose_rc) {
    base[b * k_stride + rem] += src[idx];
  } else {
    const std::size_t c = rem / rows;
    const std::size_t r = rem - c * rows;
    base[b * k_stride + r * cols + c] += src[idx];
  }
}

// UHF same-spin (aaa/bbb): scatter src[bk, a, c, b] (swap_bc=true) or src[bk, a, b, c] into
// w_sum[bk, a, b, c].
__global__ void k_uhf_tri_ss_accum_w(const double* src, double* w_sum, std::size_t B, std::size_t v,
                                     double sign, bool swap_bc, bool overwrite) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t vv = v * v;
  const std::size_t vvv = vv * v;
  if (idx >= B * vvv) return;
  const std::size_t bk = idx / vvv;
  const std::size_t r0 = idx - bk * vvv;
  const std::size_t a = r0 / vv;
  const std::size_t r1 = r0 - a * vv;
  const std::size_t b = r1 / v;
  const std::size_t c = r1 - b * v;
  const std::size_t sidx = swap_bc ? (((bk * v + a) * v + c) * v + b) : idx;
  const double val = sign * src[sidx];
  if (overwrite) {
    w_sum[idx] = val;
  } else {
    w_sum[idx] += val;
  }
}

// Transpose [B, v0, v1, v2] along (b, c): dst[bk, a, c, b] = src[bk, a, b, c].
__global__ void k_uhf_tri_swap_bc(const double* src, double* dst, std::size_t B, std::size_t v0,
                                  std::size_t v1, std::size_t v2) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t cube = v0 * v1 * v2;
  if (idx >= B * cube) return;
  const std::size_t bk = idx / cube;
  const std::size_t r0 = idx - bk * cube;
  const std::size_t a = r0 / (v1 * v2);
  const std::size_t r1 = r0 - a * (v1 * v2);
  const std::size_t b = r1 / v2;
  const std::size_t c = r1 - b * v2;
  dst[((bk * v0 + a) * v2 + c) * v1 + b] = src[idx];
}

__global__ void k_det_reduce_uhf_tri_ss_e_batch(const double* blk_e, const double* blk_bd,
                                                std::size_t n_blk, std::size_t B, std::size_t i_occ,
                                                std::size_t j_occ, std::size_t k0_occ,
                                                bool do_energy, bool do_rev, double* d_sec_e,
                                                double* d_e_occ, double* d_beo) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (std::size_t bk = 0; bk < B; ++bk) {
    if (do_energy) {
      double se = 0.0;
      const double* row = blk_e + bk * n_blk;
      for (std::size_t b = 0; b < n_blk; ++b) se += row[b];
      *d_sec_e += se;
      const double sh = se / 3.0;
      d_e_occ[i_occ] += sh;
      d_e_occ[j_occ] += sh;
      d_e_occ[k0_occ + bk] += sh;
    }
    if (do_rev) {
      double sbd = 0.0;
      const double* row = blk_bd + bk * n_blk;
      for (std::size_t b = 0; b < n_blk; ++b) sbd += row[b];
      d_beo[i_occ] += sbd;
      d_beo[j_occ] += sbd;
      d_beo[k0_occ + bk] += sbd;
    }
  }
}

__global__ void k_det_reduce_uhf_tri_aab_e_batch(
    const double* blk_e, const double* blk_bd, std::size_t n_blk, std::size_t B, std::size_t i_occ,
    std::size_t j_occ, std::size_t k0_occ, bool do_energy, bool do_rev, double* d_sec_e,
    double* d_e_occ_maj, double* d_e_occ_min, double* d_beo_maj, double* d_beo_min) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  for (std::size_t bk = 0; bk < B; ++bk) {
    if (do_energy) {
      double se = 0.0;
      const double* row = blk_e + bk * n_blk;
      for (std::size_t b = 0; b < n_blk; ++b) se += row[b];
      *d_sec_e += se;
      const double sh = se / 3.0;
      d_e_occ_maj[i_occ] += sh;
      d_e_occ_maj[j_occ] += sh;
      d_e_occ_min[k0_occ + bk] += sh;
    }
    if (do_rev) {
      double sbd = 0.0;
      const double* row = blk_bd + bk * n_blk;
      for (std::size_t b = 0; b < n_blk; ++b) sbd += row[b];
      d_beo_maj[i_occ] += sbd;
      d_beo_maj[j_occ] += sbd;
      d_beo_min[k0_occ + bk] += sbd;
    }
  }
}

// Fused batched UHF same-spin (aaa/bbb) energy + VJP kernel over B triples (i < j < k0..k0+B-1).
// Grid = (blocks_per_triple, B), blockDim = 256.
__global__ void k_uhf_tri_ss_energy_vjp_batch(
    const double* w_sum_b, const double* eps_v, const double* eo_sum_b, const double* w_wt_b,
    const double* t1_i, const double* t1_j, const double* t1_k_b, const double* fov_i,
    const double* fov_j, const double* fov_k_b, const double* goovv_ij, const double* goovv_jk_b,
    const double* goovv_ki_b, std::size_t ki_stride, const double* t2_ij, const double* t2_jk_b,
    const double* t2_ki_b, std::size_t t2ki_stride, std::size_t B, std::size_t v, bool do_energy,
    bool do_rev, double* d_blk_e, double* d_blk_bd, double* bar_w_sum_b, double* d_bev,
    double* d_bt1_i, double* d_bt1_j, double* d_bt1_k_b, double* d_bfov_i, double* d_bfov_j,
    double* d_bfov_k_b, double* d_bgoovv_ij, double* d_bgoovv_jk_b, double* d_bgoovv_ki_b,
    double* d_bt2_ij, double* d_bt2_jk_b, double* d_bt2_ki_b) {
  const std::size_t bk = static_cast<std::size_t>(blockIdx.y);
  const std::size_t r0 =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t vv = v * v;
  const std::size_t vvv = vv * v;
  __shared__ double sh_e[256];
  __shared__ double sh_bd[256];
  double my_e = 0.0;
  double my_bd = 0.0;

  if (bk < B && r0 < vvv) {
    const std::size_t idx = bk * vvv + r0;
    const std::size_t a = r0 / vv;
    const std::size_t r1 = r0 - a * vv;
    const std::size_t b = r1 / v;
    const std::size_t c = r1 - b * v;

    const double* ws = w_sum_b + bk * vvv;
    const double* t1k = t1_k_b + bk * v;
    const double* fovk = fov_k_b + bk * v;
    const double* gjk = goovv_jk_b + bk * vv;
    const double* gki = goovv_ki_b + bk * ki_stride;
    const double* t2jk = t2_jk_b + bk * vv;
    const double* t2ki = t2_ki_b + bk * t2ki_stride;

    const double denom = eo_sum_b[bk] - eps_v[a] - eps_v[b] - eps_v[c];
    const double inv_d = 1.0 / denom;

    const double w_abc =
        ws[(a * v + b) * v + c] + ws[(b * v + c) * v + a] + ws[(c * v + a) * v + b];
    auto v_sum_at = [&](std::size_t p, std::size_t q, std::size_t r) -> double {
      const std::size_t qr = q * v + r;
      return t1_i[p] * gjk[qr] + fov_i[p] * t2jk[qr] + t1_j[p] * gki[qr] + fov_j[p] * t2ki[qr] +
             t1k[p] * goovv_ij[qr] + fovk[p] * t2_ij[qr];
    };
    const double v_abc = v_sum_at(a, b, c) + v_sum_at(b, c, a) + v_sum_at(c, a, b);

    if (do_energy) {
      my_e = (1.0 / 6.0) * w_abc * (w_abc + v_abc) * inv_d;
    }
    if (do_rev) {
      const double wt6 = w_wt_b[bk] / 6.0;
      // Cyclic symmetry: denom(a,b,c) == denom(b,c,a) == denom(c,a,b), W(a,b,c) == W(b,c,a) ==
      // W(c,a,b), and V(a,b,c) == V(b,c,a) == V(c,a,b). Hence bar_W and bar_V are cyclic-invariant,
      // giving bar_w_sum = 3 * bar_W and bar_v_sum = 3 * bar_V.
      const double bar_w = wt6 * (2.0 * w_abc + v_abc) * inv_d;
      const double bar_v = wt6 * w_abc * inv_d;
      bar_w_sum_b[idx] = 3.0 * bar_w;
      const double bvs = 3.0 * bar_v;

      my_bd = -wt6 * w_abc * (w_abc + v_abc) * inv_d * inv_d;
      atomicAdd(d_bev + a, -my_bd);
      atomicAdd(d_bev + b, -my_bd);
      atomicAdd(d_bev + c, -my_bd);

      const std::size_t bc = b * v + c;
      atomicAdd(d_bt1_i + a, bvs * gjk[bc]);
      atomicAdd(d_bgoovv_jk_b + bk * vv + bc, bvs * t1_i[a]);
      atomicAdd(d_bfov_i + a, bvs * t2jk[bc]);
      atomicAdd(d_bt2_jk_b + bk * vv + bc, bvs * fov_i[a]);

      atomicAdd(d_bt1_j + a, bvs * gki[bc]);
      atomicAdd(d_bgoovv_ki_b + bk * ki_stride + bc, bvs * t1_j[a]);
      atomicAdd(d_bfov_j + a, bvs * t2ki[bc]);
      atomicAdd(d_bt2_ki_b + bk * t2ki_stride + bc, bvs * fov_j[a]);

      atomicAdd(d_bt1_k_b + bk * v + a, bvs * goovv_ij[bc]);
      atomicAdd(d_bgoovv_ij + bc, bvs * t1k[a]);
      atomicAdd(d_bfov_k_b + bk * v + a, bvs * t2_ij[bc]);
      atomicAdd(d_bt2_ij + bc, bvs * fovk[a]);
    }
  }
  sh_e[threadIdx.x] = my_e;
  sh_bd[threadIdx.x] = my_bd;
  __syncthreads();
  for (unsigned int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh_e[threadIdx.x] += sh_e[threadIdx.x + s];
      sh_bd[threadIdx.x] += sh_bd[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && bk < B) {
    const std::size_t bidx =
        bk * static_cast<std::size_t>(gridDim.x) + static_cast<std::size_t>(blockIdx.x);
    if (do_energy) d_blk_e[bidx] = sh_e[0];
    if (do_rev) d_blk_bd[bidx] = sh_bd[0];
  }
}

// UHF mixed-spin (aab/abb): scatter into W[bk, a, b, c] (shape [B, vmaj, vmaj, vmin]).
// mode 0: W[bk,a,b,c] += sign * (src[bk,a,b,c] - src[bk,b,a,c])       (src shape [B, va, va, vb])
// mode 1: W[bk,a,b,c] += sign * src[bk,c,b,a]                         (src shape [B, vb, va, va])
// mode 2: W[bk,a,b,c] += sign * (src[bk,a,c,b] - src[bk,b,c,a])       (src shape [B, va, vb, va])
// mode 3: W[bk,a,b,c] += sign * src[bk,c,a,b]                         (src shape [B, vb, va, va])
__global__ void k_uhf_tri_aab_accum_w(const double* src, double* w_b, std::size_t B, std::size_t va,
                                      std::size_t vb, double sign, int mode, bool overwrite) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t vab = va * vb;
  const std::size_t cube = va * vab;
  if (idx >= B * cube) return;
  const std::size_t bk = idx / cube;
  const std::size_t r0 = idx - bk * cube;
  const std::size_t a = r0 / vab;
  const std::size_t r1 = r0 - a * vab;
  const std::size_t b = r1 / vb;
  const std::size_t c = r1 - b * vb;
  double val = 0.0;
  if (mode == 0) {
    const double* sb = src + bk * cube;
    val = sign * (sb[(a * va + b) * vb + c] - sb[(b * va + a) * vb + c]);
  } else if (mode == 1) {
    const double* sb = src + bk * (vb * va * va);
    val = sign * sb[(c * va + b) * va + a];
  } else if (mode == 2) {
    const double* sb = src + bk * (va * vb * va);
    val = sign * (sb[(a * vb + c) * va + b] - sb[(b * vb + c) * va + a]);
  } else {
    const double* sb = src + bk * (vb * va * va);
    val = sign * sb[(c * va + a) * va + b];
  }
  if (overwrite) {
    w_b[idx] = val;
  } else {
    w_b[idx] += val;
  }
}

// Gather bar_W[bk, a, b, c] for UHF aab reverse GEMMs (exact even when input t2aa is
// non-antisymmetric):
// mode 0: dst[bk, a, b, c] = scale * (bar_W[bk, a, b, c] - bar_W[bk, b, a, c])  (shape
// [B,va,va,vb]) mode 1: dst[bk, c, b, a] = scale * bar_W[bk, a, b, c] (shape [B,vb,va,va]) mode 2:
// dst[bk, a, c, b] = scale * (bar_W[bk, a, b, c] - bar_W[bk, b, a, c])  (shape [B,va,vb,va]) mode
// 3: dst[bk, c, a, b] = scale * bar_W[bk, a, b, c]                          (shape [B,vb,va,va])
__global__ void k_uhf_tri_aab_gather_barw(const double* bar_w, double* dst, std::size_t B,
                                          std::size_t va, std::size_t vb, double scale, int mode) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t vab = va * vb;
  const std::size_t cube = va * vab;
  if (idx >= B * cube) return;
  const std::size_t bk = idx / cube;
  const std::size_t r0 = idx - bk * cube;
  const std::size_t a = r0 / vab;
  const std::size_t r1 = r0 - a * vab;
  const std::size_t b = r1 / vb;
  const std::size_t c = r1 - b * vb;
  const double* bw = bar_w + bk * cube;
  if (mode == 0) {
    dst[idx] = scale * (bw[(a * va + b) * vb + c] - bw[(b * va + a) * vb + c]);
  } else if (mode == 1) {
    dst[bk * (vb * va * va) + (c * va + b) * va + a] = scale * bw[r0];
  } else if (mode == 2) {
    dst[bk * (va * vb * va) + (a * vb + c) * va + b] =
        scale * (bw[(a * va + b) * vb + c] - bw[(b * va + a) * vb + c]);
  } else {
    dst[bk * (vb * va * va) + (c * va + a) * va + b] = scale * bw[r0];
  }
}

// Fused batched UHF mixed-spin (aab/abb) energy + VJP kernel over B triples (i < j, k =
// k0..k0+B-1). Grid = (blocks_per_triple, B), blockDim = 256.
__global__ void k_uhf_tri_aab_energy_vjp_batch(
    const double* w_b, const double* eps_va, const double* eps_vb, const double* eo_sum_b,
    const double* w_wt_b, const double* t1a_i, const double* t1a_j, const double* t1b_k_b,
    const double* fov_a_i, const double* fov_a_j, const double* fov_b_k_b,
    const double* goovv_aa_ij, const double* goovv_ab_ik_b, const double* goovv_ab_jk_b,
    const double* t2aa_ij, const double* t2ab_ik_b, const double* t2ab_jk_b, std::size_t B,
    std::size_t va, std::size_t vb, bool do_energy, bool do_rev, double* d_blk_e, double* d_blk_bd,
    double* bar_w_b, double* d_bev_maj, double* d_bev_min, double* d_bt1a_i, double* d_bt1a_j,
    double* d_bt1b_k_b, double* d_bfov_a_i, double* d_bfov_a_j, double* d_bfov_b_k_b,
    double* d_bgoovv_aa_ij, double* d_bgoovv_ab_ik_b, double* d_bgoovv_ab_jk_b, double* d_bt2aa_ij,
    double* d_bt2ab_ik_b, double* d_bt2ab_jk_b) {
  const std::size_t bk = static_cast<std::size_t>(blockIdx.y);
  const std::size_t r0 =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  const std::size_t vab = va * vb;
  const std::size_t cube = va * vab;
  __shared__ double sh_e[256];
  __shared__ double sh_bd[256];
  double my_e = 0.0;
  double my_bd = 0.0;

  if (bk < B && r0 < cube) {
    const std::size_t idx = bk * cube + r0;
    const std::size_t a = r0 / vab;
    const std::size_t r1 = r0 - a * vab;
    const std::size_t b = r1 / vb;
    const std::size_t c = r1 - b * vb;

    const double* gik = goovv_ab_ik_b + bk * vab;
    const double* gjk = goovv_ab_jk_b + bk * vab;
    const double* t2ik = t2ab_ik_b + bk * vab;
    const double* t2jk = t2ab_jk_b + bk * vab;
    const double* t1bk = t1b_k_b + bk * vb;
    const double* fovbk = fov_b_k_b + bk * vb;

    const double denom = eo_sum_b[bk] - eps_va[a] - eps_va[b] - eps_vb[c];
    const double inv_d = 1.0 / denom;
    const double w_val = w_b[idx];
    const std::size_t bc = b * vb + c;
    const std::size_t ac = a * vb + c;
    const std::size_t ab = a * va + b;
    const double v_val = (t1a_i[a] * gjk[bc] + fov_a_i[a] * t2jk[bc]) -
                         (t1a_i[b] * gjk[ac] + fov_a_i[b] * t2jk[ac]) -
                         (t1a_j[a] * gik[bc] + fov_a_j[a] * t2ik[bc]) +
                         (t1a_j[b] * gik[ac] + fov_a_j[b] * t2ik[ac]) + t1bk[c] * goovv_aa_ij[ab] +
                         fovbk[c] * t2aa_ij[ab];

    if (do_energy) {
      my_e = 0.5 * w_val * (w_val + v_val) * inv_d;
    }
    if (do_rev) {
      const double wt2 = 0.5 * w_wt_b[bk];
      const double bar_w = wt2 * (2.0 * w_val + v_val) * inv_d;
      const double bar_v = wt2 * w_val * inv_d;
      bar_w_b[idx] = bar_w;

      my_bd = -wt2 * w_val * (w_val + v_val) * inv_d * inv_d;
      atomicAdd(d_bev_maj + a, -my_bd);
      atomicAdd(d_bev_maj + b, -my_bd);
      atomicAdd(d_bev_min + c, -my_bd);

      atomicAdd(d_bt1a_i + a, bar_v * gjk[bc]);
      atomicAdd(d_bt1a_i + b, -bar_v * gjk[ac]);
      atomicAdd(d_bgoovv_ab_jk_b + bk * vab + bc, bar_v * t1a_i[a]);
      atomicAdd(d_bgoovv_ab_jk_b + bk * vab + ac, -bar_v * t1a_i[b]);
      atomicAdd(d_bfov_a_i + a, bar_v * t2jk[bc]);
      atomicAdd(d_bfov_a_i + b, -bar_v * t2jk[ac]);
      atomicAdd(d_bt2ab_jk_b + bk * vab + bc, bar_v * fov_a_i[a]);
      atomicAdd(d_bt2ab_jk_b + bk * vab + ac, -bar_v * fov_a_i[b]);

      atomicAdd(d_bt1a_j + a, -bar_v * gik[bc]);
      atomicAdd(d_bt1a_j + b, bar_v * gik[ac]);
      atomicAdd(d_bgoovv_ab_ik_b + bk * vab + bc, -bar_v * t1a_j[a]);
      atomicAdd(d_bgoovv_ab_ik_b + bk * vab + ac, bar_v * t1a_j[b]);
      atomicAdd(d_bfov_a_j + a, -bar_v * t2ik[bc]);
      atomicAdd(d_bfov_a_j + b, bar_v * t2ik[ac]);
      atomicAdd(d_bt2ab_ik_b + bk * vab + bc, -bar_v * fov_a_j[a]);
      atomicAdd(d_bt2ab_ik_b + bk * vab + ac, bar_v * fov_a_j[b]);

      atomicAdd(d_bt1b_k_b + bk * vb + c, bar_v * goovv_aa_ij[ab]);
      atomicAdd(d_bgoovv_aa_ij + ab, bar_v * t1bk[c]);
      atomicAdd(d_bfov_b_k_b + bk * vb + c, bar_v * t2aa_ij[ab]);
      atomicAdd(d_bt2aa_ij + ab, bar_v * fovbk[c]);
    }
  }
  sh_e[threadIdx.x] = my_e;
  sh_bd[threadIdx.x] = my_bd;
  __syncthreads();
  for (unsigned int s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) {
      sh_e[threadIdx.x] += sh_e[threadIdx.x + s];
      sh_bd[threadIdx.x] += sh_bd[threadIdx.x + s];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 && bk < B) {
    const std::size_t bidx =
        bk * static_cast<std::size_t>(gridDim.x) + static_cast<std::size_t>(blockIdx.x);
    if (do_energy) d_blk_e[bidx] = sh_e[0];
    if (do_rev) d_blk_bd[bidx] = sh_bd[0];
  }
}

__global__ void k_uhf_accum_f32_to_f64(double* dst, const float* src, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (i < n) dst[i] += static_cast<double>(src[i]);
}

__global__ void k_uhf_sub_f64(const double* a, const double* b, double* dst, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (i < n) dst[i] = a[i] - b[i];
}

__global__ void k_uhf_sub_f64_to_f32(const double* a, const double* b, float* dst, std::size_t n) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (i < n) dst[i] = static_cast<float>(a[i] - b[i]);
}

__global__ void k_uhf_reduce_sum_p(const double* src, double* dst, std::size_t p_count,
                                   std::size_t inner_len) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= inner_len) return;
  double acc = 0.0;
  for (std::size_t p = 0; p < p_count; ++p) acc += src[p * inner_len + idx];
  dst[idx] += acc;
}

__global__ void k_uhf_reduce_sum_p_f32_to_f64(const float* src, double* dst, std::size_t p_count,
                                              std::size_t inner_len) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= inner_len) return;
  double acc = 0.0;
  for (std::size_t p = 0; p < p_count; ++p) acc += static_cast<double>(src[p * inner_len + idx]);
  dst[idx] += acc;
}

inline void launch_uhf_reduce_sum_p_f32_to_f64(const float* src, double* dst, std::size_t p_count,
                                               std::size_t inner_len, cudaStream_t stream) {
  if (p_count == 0 || inner_len == 0) return;
  constexpr unsigned int kT = 256;
  k_uhf_reduce_sum_p_f32_to_f64<<<static_cast<unsigned int>((inner_len + kT - 1) / kT), kT, 0,
                                  stream>>>(src, dst, p_count, inner_len);
}

inline void launch_uhf_sub_f64(const double* a, const double* b, double* dst, std::size_t n,
                               cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kT = 256;
  k_uhf_sub_f64<<<static_cast<unsigned int>((n + kT - 1) / kT), kT, 0, stream>>>(a, b, dst, n);
}

inline void launch_uhf_sub_f64_to_f32(const double* a, const double* b, float* dst, std::size_t n,
                                      cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kT = 256;
  k_uhf_sub_f64_to_f32<<<static_cast<unsigned int>((n + kT - 1) / kT), kT, 0, stream>>>(a, b, dst,
                                                                                        n);
}

inline void launch_uhf_reduce_sum_p(const double* src, double* dst, std::size_t p_count,
                                    std::size_t inner_len, cudaStream_t stream) {
  if (p_count == 0 || inner_len == 0) return;
  constexpr unsigned int kT = 256;
  k_uhf_reduce_sum_p<<<static_cast<unsigned int>((inner_len + kT - 1) / kT), kT, 0, stream>>>(
      src, dst, p_count, inner_len);
}

inline void uhf_rm_gemm_f64(cublasHandle_t handle, bool trans_a, bool trans_b, std::size_t m,
                            std::size_t n, std::size_t k, double alpha, const double* a,
                            const double* b, double beta, double* c, const char* context) {
  if (m == 0 || n == 0 || k == 0) return;
  const int lda = static_cast<int>(trans_a ? m : k);
  const int ldb = static_cast<int>(trans_b ? k : n);
  const int ldc = static_cast<int>(n);
#if defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL) && GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  check_cublas(tensor::borrowed_dgemm(handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m),
                                      static_cast<int>(k), alpha, b, ldb, a, lda, beta, c, ldc),
               context);
#else
  check_cublas(generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_row_major_if_profitable(
                   handle, nullptr, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
                   static_cast<int>(k), alpha, a, lda, b, ldb, beta, c, ldc),
               context);
#endif
}

inline void uhf_rm_gemm_f32(cublasHandle_t handle, bool trans_a, bool trans_b, std::size_t m,
                            std::size_t n, std::size_t k, float alpha, const float* a,
                            const float* b, float beta, float* c, const char* context) {
  if (m == 0 || n == 0 || k == 0) return;
  const int lda = static_cast<int>(trans_a ? m : k);
  const int ldb = static_cast<int>(trans_b ? k : n);
  const int ldc = static_cast<int>(n);
#if defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL) && GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  check_cublas(tensor::borrowed_sgemm(handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m),
                                      static_cast<int>(k), alpha, b, ldb, a, lda, beta, c, ldc),
               context);
#else
  check_cublas(generativeqc::tensor::ozaki_ii::ozaki_ii_sgemm_row_major_if_enabled(
                   handle, nullptr, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
                   static_cast<int>(k), alpha, a, lda, b, ldb, beta, c, ldc),
               context);
#endif
}

inline void uhf_rm_gemm_batched_f64(cublasHandle_t handle, bool trans_a, bool trans_b,
                                    std::size_t m, std::size_t n, std::size_t k, double alpha,
                                    const double* a, long long stride_a, const double* b,
                                    long long stride_b, double beta, double* c, long long stride_c,
                                    std::size_t batch, const char* context, int row_pitch_a = 0,
                                    int row_pitch_b = 0) {
  if (m == 0 || n == 0 || k == 0 || batch == 0) return;
  const int lda = row_pitch_a ? row_pitch_a : static_cast<int>(trans_a ? m : k);
  const int ldb = row_pitch_b ? row_pitch_b : static_cast<int>(trans_b ? k : n);
  const int ldc = static_cast<int>(n);
#if defined(GENERATIVEQC_CUDA_PROVIDER_CUMETAL) && GENERATIVEQC_CUDA_PROVIDER_CUMETAL
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  check_cublas(
      tensor::borrowed_dgemm_strided_batched(
          handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m), static_cast<int>(k), alpha,
          b, ldb, stride_b, a, lda, stride_a, beta, c, ldc, stride_c, static_cast<int>(batch)),
      context);
#else
  check_cublas(generativeqc::tensor::ozaki_ii::ozaki_ii_dgemm_strided_batched_rm_if_profitable(
                   handle, nullptr, trans_a, trans_b, static_cast<int>(m), static_cast<int>(n),
                   static_cast<int>(k), alpha, a, lda, stride_a, b, ldb, stride_b, beta, c, ldc,
                   stride_c, static_cast<int>(batch)),
               context);
#endif
}

// [Q, row, col] -> [row, Q, col]. Inputs are resident DF slices. Outputs
// occupy disjoint arena regions, with no extra allocation for the transpose.
__global__ void k_uhf_pack_aux_rows(const double* src, double* dst, std::size_t rows,
                                    std::size_t cols, std::size_t q) {
  const std::size_t row = blockIdx.x % rows;
  const std::size_t aux = blockIdx.x / rows;
  for (std::size_t col = threadIdx.x; col < cols; col += blockDim.x) {
    dst[(row * q + aux) * cols + col] = src[(aux * rows + row) * cols + col];
  }
}

inline void uhf_rm_gemm_batched_f32(cublasHandle_t handle, bool trans_a, bool trans_b,
                                    std::size_t m, std::size_t n, std::size_t k, float alpha,
                                    const float* a, long long stride_a, const float* b,
                                    long long stride_b, float beta, float* c, long long stride_c,
                                    std::size_t batch, const char* context) {
  if (m == 0 || n == 0 || k == 0 || batch == 0) return;
  const cublasOperation_t op_b = trans_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t op_a = trans_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int lda = static_cast<int>(trans_a ? m : k);
  const int ldb = static_cast<int>(trans_b ? k : n);
  const int ldc = static_cast<int>(n);
  check_cublas(
      tensor::borrowed_sgemm_strided_batched(
          handle, op_b, op_a, static_cast<int>(n), static_cast<int>(m), static_cast<int>(k), alpha,
          b, ldb, stride_b, a, lda, stride_a, beta, c, ldc, stride_c, static_cast<int>(batch)),
      context);
}

// Accumulate the upper triangle of lhs^T * rhs in wide column panels. The
// matrices use row-major stride v on both sides, including the offset panels.
constexpr std::size_t kUhfSkewLadderPanel = 32;

std::size_t uhf_accumulate_skew_ladder(cublasHandle_t handle, std::size_t v, std::size_t k,
                                       const double* lhs, const double* rhs, double* out) {
  const int ld = static_cast<int>(v);
  std::size_t work = 0;
  for (std::size_t first = 0; first < v; first += kUhfSkewLadderPanel) {
    const std::size_t width = std::min(kUhfSkewLadderPanel, v - first);
    const std::size_t end = first + width;
    cc_col_gemm(handle, false, true, static_cast<int>(width), static_cast<int>(end),
                static_cast<int>(k), 1.0, rhs + first, ld, lhs, ld, 1.0, out + first, ld,
                "uhf_ss_vjp upper btau_y");
    work += end * width * k;
  }
  return work;
}

template <typename DstScalar>
__global__ void k_uhf_pack_tau_ss_strict(const double* t1, const double* t2, DstScalar* tau_p,
                                         std::size_t n_pair, std::size_t o, std::size_t v) {
  const std::size_t vv = v * v;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= n_pair * vv) return;
  const std::size_t p = idx / vv;
  const std::size_t ef = idx % vv;
  const std::size_t e = ef / v;
  const std::size_t f = ef % v;
  std::size_t i = 0, j = 0;
  decode_strict_upper_pair(p, o, i, j);
  const double t2_val = 0.25 * (t2[(i * o + j) * vv + ef] - t2[(i * o + j) * vv + f * v + e] -
                                t2[(j * o + i) * vv + ef] + t2[(j * o + i) * vv + f * v + e]);
  const double t1_val = t1[i * v + e] * t1[j * v + f] - t1[i * v + f] * t1[j * v + e];
  tau_p[idx] = static_cast<DstScalar>(t2_val + t1_val);
}

template <typename DstScalar>
__global__ void k_uhf_pack_tau_ab(const double* t1a, const double* t1b, const double* t2ab,
                                  DstScalar* tau_ab, std::size_t oa, std::size_t ob, std::size_t va,
                                  std::size_t vb) {
  const std::size_t vab = va * vb;
  const std::size_t total = oa * ob * vab;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= total) return;
  const std::size_t ij = idx / vab;
  const std::size_t ef = idx % vab;
  const std::size_t i = ij / ob;
  const std::size_t j = ij % ob;
  const std::size_t e = ef / vb;
  const std::size_t f = ef % vb;
  tau_ab[idx] = static_cast<DstScalar>(t2ab[idx] + t1a[i * va + e] * t1b[j * vb + f]);
}

__global__ void k_uhf_unpack_r2_ss_strict_slice(const double* r2_slice, double* r2_full,
                                                std::size_t p0, std::size_t pb, std::size_t o,
                                                std::size_t vv) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= pb * vv) return;
  const std::size_t p_loc = idx / vv;
  const std::size_t ab = idx % vv;
  std::size_t i = 0, j = 0;
  decode_strict_upper_pair(p0 + p_loc, o, i, j);
  const double val = r2_slice[idx];
  r2_full[(i * o + j) * vv + ab] += val;
  r2_full[(j * o + i) * vv + ab] -= val;
}

template <typename Scalar>
__global__ void k_uhf_pack_bar_r2_ss_strict(const Scalar* bar_r2, Scalar* bar_r2_p,
                                            std::size_t n_pair, std::size_t o, std::size_t vv) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= n_pair * vv) return;
  const std::size_t p = idx / vv;
  const std::size_t ab = idx % vv;
  std::size_t i = 0, j = 0;
  decode_strict_upper_pair(p, o, i, j);
  bar_r2_p[idx] = bar_r2[(i * o + j) * vv + ab] - bar_r2[(j * o + i) * vv + ab];
}

template <typename Scalar>
__global__ void k_uhf_tau_minus_transpose(const Scalar* tau_p, Scalar* difference,
                                          std::size_t n_pair, std::size_t v) {
  const std::size_t vv = v * v;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= n_pair * vv) return;
  const std::size_t ef = idx % vv;
  const std::size_t fe = (ef % v) * v + ef / v;
  difference[idx] = tau_p[idx] - tau_p[idx - ef + fe];
}

__global__ void k_uhf_complete_skew_tau(double* bar_tau, std::size_t n_pair, std::size_t v) {
  const std::size_t vv = v * v;
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n_pair * vv) return;
  const std::size_t ef = idx % vv;
  const std::size_t e = ef / v;
  const std::size_t f = ef % v;
  if (e > f) bar_tau[idx] = -bar_tau[idx - ef + f * v + e];
}

__global__ void k_uhf_pullback_bar_tau_ss_t2(const double* bar_tau_p, double* bar_t2,
                                             std::size_t n_pair, std::size_t o, std::size_t v) {
  const std::size_t vv = v * v;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= n_pair * vv) return;
  const std::size_t p = idx / vv;
  const std::size_t ef = idx % vv;
  const std::size_t e = ef / v;
  const std::size_t f = ef % v;
  std::size_t i = 0, j = 0;
  decode_strict_upper_pair(p, o, i, j);
  const double a_val = 0.25 * (bar_tau_p[idx] - bar_tau_p[p * vv + f * v + e]);
  bar_t2[(i * o + j) * vv + ef] += a_val;
  bar_t2[(j * o + i) * vv + ef] -= a_val;
}

__global__ void k_uhf_pullback_bar_tau_ss_t1(const double* bar_tau_p, const double* t1,
                                             double* bar_t1, std::size_t o, std::size_t v) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= o * v) return;
  const std::size_t k = idx / v;
  const std::size_t e = idx % v;
  const std::size_t vv = v * v;
  double acc = 0.0;
  for (std::size_t j = 0; j < o; ++j) {
    if (j == k) continue;
    const std::size_t p =
        (k < j) ? encode_strict_upper_pair(k, j, o) : encode_strict_upper_pair(j, k, o);
    const double sgn = (k < j) ? 1.0 : -1.0;
    const double* bp = bar_tau_p + p * vv;
    const double* tj = t1 + j * v;
    double inner = 0.0;
    for (std::size_t f = 0; f < v; ++f) {
      inner += (bp[e * v + f] - bp[f * v + e]) * tj[f];
    }
    acc += sgn * inner;
  }
  bar_t1[idx] += acc;
}

__global__ void k_uhf_pullback_bar_tau_ab_t1a(const double* bar_tau_ab, const double* t1b,
                                              double* bar_t1a, std::size_t oa, std::size_t ob,
                                              std::size_t va, std::size_t vb) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= oa * va) return;
  const std::size_t i = idx / va;
  const std::size_t e = idx % va;
  const std::size_t vab = va * vb;
  double acc = 0.0;
  for (std::size_t j = 0; j < ob; ++j) {
    const double* row = bar_tau_ab + (i * ob + j) * vab + e * vb;
    const double* tb = t1b + j * vb;
    for (std::size_t f = 0; f < vb; ++f) acc += row[f] * tb[f];
  }
  bar_t1a[idx] += acc;
}

__global__ void k_uhf_pullback_bar_tau_ab_t1b(const double* bar_tau_ab, const double* t1a,
                                              double* bar_t1b, std::size_t oa, std::size_t ob,
                                              std::size_t va, std::size_t vb) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx >= ob * vb) return;
  const std::size_t j = idx / vb;
  const std::size_t f = idx % vb;
  const std::size_t vab = va * vb;
  double acc = 0.0;
  for (std::size_t i = 0; i < oa; ++i) {
    const double* base = bar_tau_ab + (i * ob + j) * vab;
    const double* ta = t1a + i * va;
    for (std::size_t e = 0; e < va; ++e) acc += base[e * vb + f] * ta[e];
  }
  bar_t1b[idx] += acc;
}

inline void launch_uhf_cast_f64_to_f32(const double* src, float* dst, std::size_t n,
                                       cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  k_uhf_cast_f64_to_f32<<<blocks, kThreads, 0, stream>>>(src, dst, n);
}

inline void launch_uhf_accum_f32_to_f64(double* dst, const float* src, std::size_t n,
                                        cudaStream_t stream) {
  if (n == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((n + kThreads - 1) / kThreads);
  k_uhf_accum_f32_to_f64<<<blocks, kThreads, 0, stream>>>(dst, src, n);
}

void build_uhf_tau_host(std::size_t oa, std::size_t ob, std::size_t va, std::size_t vb,
                        std::span<const double> t1a, std::span<const double> t1b,
                        std::span<const double> t2aa, std::span<const double> t2ab,
                        std::span<const double> t2bb, std::vector<double>& tau_aa,
                        std::vector<double>& tau_ab, std::vector<double>& tau_bb) {
  tau_aa.assign(t2aa.begin(), t2aa.end());
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < oa; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < va; ++b)
          tau_aa[((i * oa + j) * va + a) * va + b] +=
              t1a[i * va + a] * t1a[j * va + b] - t1a[i * va + b] * t1a[j * va + a];
  tau_bb.assign(t2bb.begin(), t2bb.end());
  for (std::size_t i = 0; i < ob; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < vb; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          tau_bb[((i * ob + j) * vb + a) * vb + b] +=
              t1b[i * vb + a] * t1b[j * vb + b] - t1b[i * vb + b] * t1b[j * vb + a];
  tau_ab.assign(t2ab.begin(), t2ab.end());
  for (std::size_t i = 0; i < oa; ++i)
    for (std::size_t j = 0; j < ob; ++j)
      for (std::size_t a = 0; a < va; ++a)
        for (std::size_t b = 0; b < vb; ++b)
          tau_ab[((i * ob + j) * va + a) * vb + b] += t1a[i * va + a] * t1b[j * vb + b];
}

}  // namespace

// ===========================================================================
// 2. Open-shell UHF DF-UCCSD / Lambda / (T) / (T+) CUDA Engine
// ===========================================================================

struct UhfCcsdCudaEngine::Impl {
  CudaStreamContext ctx;
  std::size_t oa{0}, ob{0}, va{0}, vb{0}, n_aux{0};
  std::size_t device_memory_budget_bytes{0};
  CcDeviceBuffer<double> d_foo_a, d_fov_a, d_fvv_a;
  CcDeviceBuffer<double> d_foo_b, d_fov_b, d_fvv_b;
  CcDeviceBuffer<double> d_goooo_aa, d_goooo_bb, d_goooo_ab;
  CcDeviceBuffer<double> d_gooov_aa, d_gooov_bb, d_gooov_ab, d_gooov_ba;
  CcDeviceBuffer<double> d_goovv_aa, d_goovv_bb, d_goovv_ab;
  CcDeviceBuffer<double> d_govov_aa, d_govov_bb, d_govov_ab, d_govov_ba;
  CcDeviceBuffer<double> d_ba_ov, d_ba_vv, d_bb_ov, d_bb_vv;
  CcDeviceBuffer<double> d_t1a, d_t1b, d_t2aa, d_t2ab, d_t2bb;
  CcDeviceBuffer<double> d_tau_aa, d_tau_ab, d_tau_bb;
  CcDeviceBuffer<double> d_br1a, d_br1b, d_br2aa, d_br2ab, d_br2bb, d_bar_e;
  CcDeviceBuffer<double> d_arena;

  // Hoisted DF-UCCSD + strict i<j symmetric ladder buffers (FP64) & optional FP32 warm-start cache.
  CcDeviceBuffer<double> d_h_fvv_a, d_h_fvv_b;
  CcDeviceBuffer<double> d_h_wex_aa, d_h_wex_bb, d_h_wex_ba_b, d_h_wex_ab_a;
  CcDeviceBuffer<double> d_h_tau_aa_p, d_h_tau_bb_p, d_h_tau_ab;
  CcDeviceBuffer<double> d_h_y_aa_p, d_h_y_bb_p, d_h_y_ab;
  CcDeviceBuffer<double> d_h_h_aa_p, d_h_h_bb_p, d_h_h_ab;
  CcDeviceBuffer<float> d_f32_ba_ov, d_f32_ba_vv, d_f32_bb_ov, d_f32_bb_vv;
  CcDeviceBuffer<float> d_f32_t1a, d_f32_t1b, d_f32_t2aa, d_f32_t2ab, d_f32_t2bb;
  CcDeviceBuffer<float> d_f32_tau_aa_p, d_f32_tau_bb_p, d_f32_tau_ab, d_f32_arena;
  CcDeviceBuffer<float> d_f32_dtau_aa, d_f32_dtau_bb, d_f32_dtau_ab;
  // Exact FP64 anchor & dt1 cross-term buffers for FP32-delta refinement (released before
  // Lambda/(T)).
  CcDeviceBuffer<double> d_anch_t1a, d_anch_t1b, d_dt1a, d_dt1b;
  CcDeviceBuffer<double> d_anch_tau_aa, d_anch_y_aa, d_anch_h_aa;
  CcDeviceBuffer<double> d_anch_tau_bb, d_anch_y_bb, d_anch_h_bb;
  CcDeviceBuffer<double> d_anch_tau_ab, d_anch_y_ab, d_anch_h_ab;
  CcDeviceBuffer<double> d_u_l_aa, d_u_r_aa, d_u_l_bb, d_u_r_bb, d_u_l_ab, d_u_r_ab;
  bool f32_cache_ready{false};
  bool anchor_ready{false};
  bool anchor_delta_prep_ready{false};

  // Cached (fvv, wex, h_p, tau_p) state for zero-recomputation Lambda VJP iterations.
  bool hoist_state_valid{false};
  std::vector<double> cached_t1a, cached_t1b, cached_t2aa, cached_t2ab, cached_t2bb;

  // Optional FP32 Lambda inner defect-correction caches (released immediately after Lambda solve).
  CcDeviceBuffer<float> d_lam_f32_foo_a, d_lam_f32_fov_a, d_lam_f32_fvv_a;
  CcDeviceBuffer<float> d_lam_f32_foo_b, d_lam_f32_fov_b, d_lam_f32_fvv_b;
  CcDeviceBuffer<float> d_lam_f32_goooo_aa, d_lam_f32_goooo_bb, d_lam_f32_goooo_ab;
  CcDeviceBuffer<float> d_lam_f32_gooov_aa, d_lam_f32_gooov_bb, d_lam_f32_gooov_ab,
      d_lam_f32_gooov_ba;
  CcDeviceBuffer<float> d_lam_f32_goovv_aa, d_lam_f32_goovv_bb, d_lam_f32_goovv_ab;
  CcDeviceBuffer<float> d_lam_f32_govov_aa, d_lam_f32_govov_bb, d_lam_f32_govov_ab,
      d_lam_f32_govov_ba;
  CcDeviceBuffer<float> d_lam_f32_ba_ov, d_lam_f32_ba_vv, d_lam_f32_bb_ov, d_lam_f32_bb_vv;
  CcDeviceBuffer<float> d_lam_f32_bar_e;
  CcDeviceBuffer<float> d_lam_f32_t1a, d_lam_f32_t1b, d_lam_f32_t2aa, d_lam_f32_t2ab,
      d_lam_f32_t2bb;
  CcDeviceBuffer<float> d_lam_f32_h_fvv_a, d_lam_f32_h_fvv_b;
  CcDeviceBuffer<float> d_lam_f32_h_wex_aa, d_lam_f32_h_wex_bb, d_lam_f32_h_wex_ba_b,
      d_lam_f32_h_wex_ab_a;
  CcDeviceBuffer<float> d_lam_f32_h_tau_aa_p, d_lam_f32_h_tau_bb_p, d_lam_f32_h_tau_ab;
  CcDeviceBuffer<float> d_lam_f32_h_h_aa_p, d_lam_f32_h_h_bb_p, d_lam_f32_h_h_ab;
  CcDeviceBuffer<float> d_lam_f32_br1a, d_lam_f32_br1b, d_lam_f32_br2aa, d_lam_f32_br2ab,
      d_lam_f32_br2bb;
  CcDeviceBuffer<float> d_lam_f32_bfvv_a, d_lam_f32_bfvv_b;
  CcDeviceBuffer<float> d_lam_f32_bwex_aa, d_lam_f32_bwex_bb, d_lam_f32_bwex_ba_b,
      d_lam_f32_bwex_ab_a;
  CcDeviceBuffer<float> d_lam_f32_arena;
  CcDeviceBuffer<float> d_lam_f32_ul_eff_aa, d_lam_f32_ul_eff_bb;
  CcDeviceBuffer<float> d_lam_f32_ul_eff_ab, d_lam_f32_ur_eff_ab;
  CcDeviceBuffer<double> d_lam_bt1a, d_lam_bt1b, d_lam_bt2aa, d_lam_bt2ab, d_lam_bt2bb;
  bool lam_f32_integrals_ready{false};
  bool lam_f32_state_ready{false};
  bool lam_f32_u_eff_aa_ready{false};
  bool lam_f32_u_eff_bb_ready{false};
  bool lam_f32_u_eff_ab_ready{false};

  // Budget-adaptive UHF resident FP32 vvvv caches (aa/bb antisymmetric + ab).
  CcDeviceBuffer<float> d_f32_vvvv_aa_asym;
  CcDeviceBuffer<float> d_f32_vvvv_bb_asym;
  CcDeviceBuffer<float> d_f32_vvvv_ab;
  bool resident_vvvv_enabled{true};
  bool batched_triples_enabled{true};
  bool vvvv_f32_aa_attempted{false};
  bool vvvv_f32_aa_ready{false};
  bool vvvv_f32_bb_attempted{false};
  bool vvvv_f32_bb_ready{false};
  bool vvvv_f32_ab_attempted{false};
  bool vvvv_f32_ab_ready{false};

  struct HoistPlan {
    std::size_t q_aux{0};
    std::size_t q_ss{0};
    std::size_t p_ss{0};
    std::size_t q_ab{0};
    std::size_t p_ab{0};
    std::size_t fp64_arena{0};
    std::size_t fp32_arena{0};
    bool generated_primal{false};
  };

  void release_resident_vvvv_cache() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
    d_f32_vvvv_aa_asym = {};
    d_f32_vvvv_bb_asym = {};
    d_f32_vvvv_ab = {};
    vvvv_f32_aa_ready = false;
    vvvv_f32_aa_attempted = false;
    vvvv_f32_bb_ready = false;
    vvvv_f32_bb_attempted = false;
    vvvv_f32_ab_ready = false;
    vvvv_f32_ab_attempted = false;
  }

  std::size_t resident_vvvv_bytes() const noexcept {
    return (d_f32_vvvv_aa_asym.size() + d_f32_vvvv_bb_asym.size() + d_f32_vvvv_ab.size()) *
           sizeof(float);
  }

  bool check_uhf_vvvv_admission(std::size_t vvvv_bytes,
                                std::size_t build_scratch_bytes) const noexcept {
    constexpr std::size_t kHardTotalVramCapBytes = 40000ULL * (1ULL << 20);
    constexpr std::size_t kSafetyReserveBytes = 3ULL << 30;
    const std::size_t peak_need = vvvv_bytes + build_scratch_bytes;
    std::size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    if (peak_need > (free_b * 80) / 100) return false;
    const std::size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
    if (used_b + peak_need + kSafetyReserveBytes > kHardTotalVramCapBytes) return false;
    if (device_memory_budget_bytes > 0) {
      const std::size_t margin =
          std::min<std::size_t>(256ULL << 20, device_memory_budget_bytes / 10);
      if (used_b + peak_need + margin > device_memory_budget_bytes) return false;
    }
    return true;
  }

  bool ensure_uhf_vvvv_ss_f32(bool is_alpha, const float* d_bvv_f32) {
    if (!resident_vvvv_enabled || d_bvv_f32 == nullptr) return false;
    bool& ready = is_alpha ? vvvv_f32_aa_ready : vvvv_f32_bb_ready;
    bool& attempted = is_alpha ? vvvv_f32_aa_attempted : vvvv_f32_bb_attempted;
    CcDeviceBuffer<float>& dst = is_alpha ? d_f32_vvvv_aa_asym : d_f32_vvvv_bb_asym;
    if (ready) return true;
    if (attempted) return false;
    attempted = true;
    const std::size_t v_s = is_alpha ? va : vb;
    if (v_s < 12 || n_aux == 0 || 2 * n_aux <= v_s) return false;
    const std::size_t vv_s = v_s * v_s;
    const std::size_t n_asym = v_s * (v_s - 1) / 2;
    if (n_asym > std::numeric_limits<std::size_t>::max() / n_asym) return false;
    const std::size_t elems = n_asym * n_asym;
    if (elems > std::numeric_limits<std::size_t>::max() / sizeof(float)) return false;
    const std::size_t vvvv_bytes = elems * sizeof(float);
    const std::size_t scratch_bytes = (n_aux * vv_s + v_s * vv_s) * sizeof(float);
    if (!check_uhf_vvvv_admission(vvvv_bytes, scratch_bytes)) return false;
    F12ProfileScope prof_vb(is_alpha ? "uhf_vvvv_f32_aa_build" : "uhf_vvvv_f32_bb_build",
                            /*gpu_sync=*/false);
    try {
      CcDeviceBuffer<float> w_asym(elems);
      CcDeviceBuffer<float> d_bt(vv_s * n_aux);
      CcDeviceBuffer<float> d_ka(v_s * vv_s);
      StreamSyncOnUnwind build_guard(ctx.stream);
      constexpr unsigned int kThreads = 256;
      k_uhf_transpose_q_vv_to_vv_q<<<static_cast<unsigned>((n_aux * vv_s + kThreads - 1) /
                                                           kThreads),
                                     kThreads, 0, ctx.stream>>>(d_bvv_f32, d_bt.data(), n_aux,
                                                                vv_s);
      cublasHandle_t bh = ctx.blas_ctx.handle();
      for (std::size_t a = 0; a + 1 < v_s; ++a) {
        const std::size_t n_b = v_s - a;
        const float* bt_a = d_bt.data() + a * v_s * n_aux;
        uhf_rm_gemm_f32(bh, false, true, n_b * v_s, v_s, n_aux, 1.0f, bt_a, bt_a, 0.0f, d_ka.data(),
                        "uhf_build_vvvv_ss K_a");
        const std::size_t n_out = (v_s - 1 - a) * n_asym;
        k_uhf_scatter_ka_to_vvvv_asym<<<static_cast<unsigned>((n_out + kThreads - 1) / kThreads),
                                        kThreads, 0, ctx.stream>>>(d_ka.data(), w_asym.data(), a,
                                                                   v_s, n_asym);
      }
      check_cuda(cudaStreamSynchronize(ctx.stream), "sync uhf_build_vvvv_ss");
      build_guard.dismiss();
      dst = std::move(w_asym);
      ready = true;
      return true;
    } catch (...) {
      (void)cudaGetLastError();
      dst = {};
      ready = false;
      return false;
    }
  }

  bool ensure_uhf_vvvv_ab_f32(const float* d_ba_vv_f32, const float* d_bb_vv_f32) {
    if (!resident_vvvv_enabled || d_ba_vv_f32 == nullptr || d_bb_vv_f32 == nullptr) return false;
    if (vvvv_f32_ab_ready) return true;
    if (vvvv_f32_ab_attempted) return false;
    vvvv_f32_ab_attempted = true;
    if (va < 12 || vb < 12 || n_aux == 0 || 2 * n_aux <= std::min(va, vb)) return false;
    const std::size_t vaa = va * va, vbb = vb * vb, vab = va * vb;
    if (vab > std::numeric_limits<std::size_t>::max() / vab) return false;
    const std::size_t elems = vab * vab;
    if (elems > std::numeric_limits<std::size_t>::max() / sizeof(float)) return false;
    const std::size_t vvvv_bytes = elems * sizeof(float);
    const std::size_t scratch_bytes = (n_aux * (vaa + vbb) + va * vbb) * sizeof(float);
    if (!check_uhf_vvvv_admission(vvvv_bytes, scratch_bytes)) return false;
    F12ProfileScope prof_vb("uhf_vvvv_f32_ab_build", /*gpu_sync=*/false);
    try {
      CcDeviceBuffer<float> w_ab(elems);
      CcDeviceBuffer<float> d_bta(vaa * n_aux);
      CcDeviceBuffer<float> d_btb(vbb * n_aux);
      CcDeviceBuffer<float> d_kab_a(va * vbb);
      StreamSyncOnUnwind build_guard(ctx.stream);
      constexpr unsigned int kThreads = 256;
      k_uhf_transpose_q_vv_to_vv_q<<<static_cast<unsigned>((n_aux * vaa + kThreads - 1) / kThreads),
                                     kThreads, 0, ctx.stream>>>(d_ba_vv_f32, d_bta.data(), n_aux,
                                                                vaa);
      k_uhf_transpose_q_vv_to_vv_q<<<static_cast<unsigned>((n_aux * vbb + kThreads - 1) / kThreads),
                                     kThreads, 0, ctx.stream>>>(d_bb_vv_f32, d_btb.data(), n_aux,
                                                                vbb);
      cublasHandle_t bh = ctx.blas_ctx.handle();
      const unsigned int blk_s = static_cast<unsigned>((va * vbb + kThreads - 1) / kThreads);
      for (std::size_t a = 0; a < va; ++a) {
        const float* bta_a = d_bta.data() + a * va * n_aux;
        uhf_rm_gemm_f32(bh, false, true, va, vbb, n_aux, 1.0f, bta_a, d_btb.data(), 0.0f,
                        d_kab_a.data(), "uhf_build_vvvv_ab K_a");
        k_uhf_scatter_ab_slice<<<blk_s, kThreads, 0, ctx.stream>>>(d_kab_a.data(), w_ab.data(), a,
                                                                   va, vb);
      }
      check_cuda(cudaStreamSynchronize(ctx.stream), "sync uhf_build_vvvv_ab");
      build_guard.dismiss();
      d_f32_vvvv_ab = std::move(w_ab);
      vvvv_f32_ab_ready = true;
      return true;
    } catch (...) {
      (void)cudaGetLastError();
      d_f32_vvvv_ab = {};
      vvvv_f32_ab_ready = false;
      return false;
    }
  }

  void contract_uhf_vvvv_ss_f32_to_f64(const float* w_asym, const float* x_p, double* y_p_f64,
                                       std::size_t n_p, std::size_t v_s, bool accum,
                                       bool transpose_w) {
    if (n_p == 0 || v_s < 2) return;
    F12ProfileScope prof_vc("uhf_vvvv_f32_ss_contract", /*gpu_sync=*/false);
    const std::size_t vv_s = v_s * v_s;
    const std::size_t n_asym = v_s * (v_s - 1) / 2;
    constexpr std::size_t kScratchCap = 192ULL << 20;
    const std::size_t p_chunk =
        std::max<std::size_t>(1, std::min(n_p, kScratchCap / (2 * n_asym * sizeof(float))));
    CcDeviceBuffer<float> d_xa(p_chunk * n_asym);
    CcDeviceBuffer<float> d_ya(p_chunk * n_asym);
    StreamSyncOnUnwind contract_guard(ctx.stream);
    cublasHandle_t bh = ctx.blas_ctx.handle();
    constexpr unsigned int kThreads = 256;
    for (std::size_t p0 = 0; p0 < n_p; p0 += p_chunk) {
      const std::size_t pb = std::min(p_chunk, n_p - p0);
      const unsigned int blk = static_cast<unsigned>((pb * n_asym + kThreads - 1) / kThreads);
      k_uhf_pack_vv_asym<<<blk, kThreads, 0, ctx.stream>>>(x_p + p0 * vv_s, d_xa.data(), pb, v_s,
                                                           n_asym);
      uhf_rm_gemm_f32(bh, false, transpose_w, pb, n_asym, n_asym, 1.0f, d_xa.data(), w_asym, 0.0f,
                      d_ya.data(), "uhf_vvvv_f32 ss");
      if (!accum) {
        check_cuda(cudaMemsetAsync(y_p_f64 + p0 * vv_s, 0, pb * vv_s * sizeof(double), ctx.stream),
                   "zero uhf_vvvv_ss diag");
      }
      k_uhf_unpack_vv_asym_to_f64<<<blk, kThreads, 0, ctx.stream>>>(
          d_ya.data(), y_p_f64 + p0 * vv_s, pb, v_s, n_asym, accum);
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync uhf_vvvv_f32 ss");
    contract_guard.dismiss();
  }

  void contract_uhf_vvvv_ab_f32_to_f64(const float* x_p, double* y_p_f64, std::size_t n_p,
                                       bool accum, bool transpose_w) {
    if (n_p == 0 || va == 0 || vb == 0) return;
    F12ProfileScope prof_vc("uhf_vvvv_f32_ab_contract", /*gpu_sync=*/false);
    const std::size_t vab = va * vb;
    constexpr std::size_t kScratchCap = 192ULL << 20;
    const std::size_t p_chunk =
        std::max<std::size_t>(1, std::min(n_p, kScratchCap / (vab * sizeof(float))));
    CcDeviceBuffer<float> d_y_tmp(p_chunk * vab);
    StreamSyncOnUnwind contract_guard(ctx.stream);
    cublasHandle_t bh = ctx.blas_ctx.handle();
    for (std::size_t p0 = 0; p0 < n_p; p0 += p_chunk) {
      const std::size_t pb = std::min(p_chunk, n_p - p0);
      uhf_rm_gemm_f32(bh, false, transpose_w, pb, vab, vab, 1.0f, x_p + p0 * vab,
                      d_f32_vvvv_ab.data(), 0.0f, d_y_tmp.data(), "uhf_vvvv_f32 ab");
      if (!accum) {
        check_cuda(cudaMemsetAsync(y_p_f64 + p0 * vab, 0, pb * vab * sizeof(double), ctx.stream),
                   "zero uhf_vvvv_ab");
      }
      launch_uhf_accum_f32_to_f64(y_p_f64 + p0 * vab, d_y_tmp.data(), pb * vab, ctx.stream);
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync uhf_vvvv_f32 ab");
    contract_guard.dismiss();
  }

  // O(Q P O V^2) t1 cross-terms + H_p for UHF same-spin forward resident-vvvv_f32.
  void accum_uhf_ss_cross_and_hp_f32(std::size_t o_s, std::size_t v_s, std::size_t p_tot,
                                     const float* tau_p, const float* t1, const float* bov_f32,
                                     const float* bvv_f32, double* yp_f64, double* hp_f64,
                                     std::size_t p_tile) {
    if (p_tot == 0 || o_s == 0 || v_s == 0) return;
    const std::size_t oo_s = o_s * o_s, ov_s = o_s * v_s, vv_s = v_s * v_s;
    const std::size_t pblk_max = std::min(p_tot, std::max<std::size_t>(1, p_tile));
    CcDeviceBuffer<float> d_gl(pblk_max * ov_s);
    CcDeviceBuffer<float> d_gr(pblk_max * ov_s);
    CcDeviceBuffer<float> d_ul(pblk_max * ov_s);
    CcDeviceBuffer<float> d_ur(pblk_max * ov_s);
    CcDeviceBuffer<float> d_dh(pblk_max * oo_s);
    CcDeviceBuffer<float> d_dy(pblk_max * vv_s);
    StreamSyncOnUnwind cross_guard(ctx.stream);
    cublasHandle_t bh = ctx.blas_ctx.handle();
    for (std::size_t p0 = 0; p0 < p_tot; p0 += pblk_max) {
      const std::size_t pb = std::min(pblk_max, p_tot - p0);
      const float* tp = tau_p + p0 * vv_s;
      check_cuda(cudaMemsetAsync(d_ul.data(), 0, pb * ov_s * sizeof(float), ctx.stream), "zero ul");
      check_cuda(cudaMemsetAsync(d_ur.data(), 0, pb * ov_s * sizeof(float), ctx.stream), "zero ur");
      check_cuda(cudaMemsetAsync(d_dh.data(), 0, pb * oo_s * sizeof(float), ctx.stream), "zero dh");
      for (std::size_t q = 0; q < n_aux; ++q) {
        const float* bov_q = bov_f32 + q * ov_s;
        const float* bvv_q = bvv_f32 + q * vv_s;
        uhf_rm_gemm_batched_f32(bh, false, false, o_s, v_s, v_s, 1.0f, bov_q, 0, tp,
                                static_cast<long long>(vv_s), 0.0f, d_gl.data(),
                                static_cast<long long>(ov_s), pb, "uhf_vvvv_ss GL");
        uhf_rm_gemm_f32(bh, false, true, pb * o_s, o_s, v_s, 1.0f, d_gl.data(), bov_q, 1.0f,
                        d_dh.data(), "uhf_vvvv_ss dH");
        uhf_rm_gemm_f32(bh, false, true, pb * o_s, v_s, v_s, 1.0f, d_gl.data(), bvv_q, 1.0f,
                        d_ul.data(), "uhf_vvvv_ss UL");
        uhf_rm_gemm_f32(bh, false, true, pb * v_s, o_s, v_s, 1.0f, tp, bov_q, 0.0f, d_gr.data(),
                        "uhf_vvvv_ss GR");
        uhf_rm_gemm_batched_f32(bh, false, false, v_s, o_s, v_s, 1.0f, bvv_q, 0, d_gr.data(),
                                static_cast<long long>(ov_s), 1.0f, d_ur.data(),
                                static_cast<long long>(ov_s), pb, "uhf_vvvv_ss UR");
      }
      launch_uhf_accum_f32_to_f64(hp_f64 + p0 * oo_s, d_dh.data(), pb * oo_s, ctx.stream);
      uhf_rm_gemm_batched_f32(bh, true, false, v_s, v_s, o_s, -1.0f, t1, 0, d_ul.data(),
                              static_cast<long long>(ov_s), 0.0f, d_dy.data(),
                              static_cast<long long>(vv_s), pb, "uhf_vvvv_ss -t1T*UL");
      uhf_rm_gemm_f32(bh, false, false, pb * v_s, v_s, o_s, -1.0f, d_ur.data(), t1, 1.0f,
                      d_dy.data(), "uhf_vvvv_ss -UR*t1");
      uhf_rm_gemm_f32(bh, false, false, pb * o_s, v_s, o_s, 1.0f, d_dh.data(), t1, 0.0f,
                      d_gl.data(), "uhf_vvvv_ss dH*t1");
      uhf_rm_gemm_batched_f32(bh, true, false, v_s, v_s, o_s, 1.0f, t1, 0, d_gl.data(),
                              static_cast<long long>(ov_s), 1.0f, d_dy.data(),
                              static_cast<long long>(vv_s), pb, "uhf_vvvv_ss +t1T*dH*t1");
      launch_uhf_accum_f32_to_f64(yp_f64 + p0 * vv_s, d_dy.data(), pb * vv_s, ctx.stream);
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync uhf_vvvv_ss cross");
    cross_guard.dismiss();
  }

  // O(Q P O V^2) t1 cross-terms + H_p for UHF opposite-spin (ab) forward resident-vvvv_f32.
  void accum_uhf_ab_cross_and_hp_f32(const float* tau_ab, const float* t1a, const float* t1b,
                                     const float* ba_ov, const float* ba_vv, const float* bb_ov,
                                     const float* bb_vv, double* yp_f64, double* hp_f64,
                                     std::size_t p_tile) {
    const std::size_t pab = oa * ob;
    if (pab == 0 || va == 0 || vb == 0) return;
    const std::size_t oaob = oa * ob, oavb = oa * vb, vaob = va * ob;
    const std::size_t s1a = oa * va, s1b = ob * vb, vaa = va * va, vbb = vb * vb, vab = va * vb;
    const std::size_t pblk_max = std::min(pab, std::max<std::size_t>(1, p_tile));
    CcDeviceBuffer<float> d_gl(pblk_max * oavb);
    CcDeviceBuffer<float> d_gr(pblk_max * vaob);
    CcDeviceBuffer<float> d_ul(pblk_max * oavb);
    CcDeviceBuffer<float> d_ur(pblk_max * vaob);
    CcDeviceBuffer<float> d_dh(pblk_max * oaob);
    CcDeviceBuffer<float> d_dy(pblk_max * vab);
    StreamSyncOnUnwind cross_guard(ctx.stream);
    cublasHandle_t bh = ctx.blas_ctx.handle();
    for (std::size_t p0 = 0; p0 < pab; p0 += pblk_max) {
      const std::size_t pb = std::min(pblk_max, pab - p0);
      const float* tp = tau_ab + p0 * vab;
      check_cuda(cudaMemsetAsync(d_ul.data(), 0, pb * oavb * sizeof(float), ctx.stream),
                 "zero ab ul");
      check_cuda(cudaMemsetAsync(d_ur.data(), 0, pb * vaob * sizeof(float), ctx.stream),
                 "zero ab ur");
      check_cuda(cudaMemsetAsync(d_dh.data(), 0, pb * oaob * sizeof(float), ctx.stream),
                 "zero ab dh");
      for (std::size_t q = 0; q < n_aux; ++q) {
        const float* ba_q = ba_ov + q * s1a;
        const float* bva_q = ba_vv + q * vaa;
        const float* bb_q = bb_ov + q * s1b;
        const float* bvb_q = bb_vv + q * vbb;
        uhf_rm_gemm_batched_f32(bh, false, false, oa, vb, va, 1.0f, ba_q, 0, tp,
                                static_cast<long long>(vab), 0.0f, d_gl.data(),
                                static_cast<long long>(oavb), pb, "uhf_vvvv_ab GL");
        uhf_rm_gemm_f32(bh, false, true, pb * oa, ob, vb, 1.0f, d_gl.data(), bb_q, 1.0f,
                        d_dh.data(), "uhf_vvvv_ab dH");
        uhf_rm_gemm_f32(bh, false, true, pb * oa, vb, vb, 1.0f, d_gl.data(), bvb_q, 1.0f,
                        d_ul.data(), "uhf_vvvv_ab UL");
        uhf_rm_gemm_f32(bh, false, true, pb * va, ob, vb, 1.0f, tp, bb_q, 0.0f, d_gr.data(),
                        "uhf_vvvv_ab GR");
        uhf_rm_gemm_batched_f32(bh, false, false, va, ob, va, 1.0f, bva_q, 0, d_gr.data(),
                                static_cast<long long>(vaob), 1.0f, d_ur.data(),
                                static_cast<long long>(vaob), pb, "uhf_vvvv_ab UR");
      }
      launch_uhf_accum_f32_to_f64(hp_f64 + p0 * oaob, d_dh.data(), pb * oaob, ctx.stream);
      uhf_rm_gemm_batched_f32(bh, true, false, va, vb, oa, -1.0f, t1a, 0, d_ul.data(),
                              static_cast<long long>(oavb), 0.0f, d_dy.data(),
                              static_cast<long long>(vab), pb, "uhf_vvvv_ab -t1aT*UL");
      uhf_rm_gemm_f32(bh, false, false, pb * va, vb, ob, -1.0f, d_ur.data(), t1b, 1.0f, d_dy.data(),
                      "uhf_vvvv_ab -UR*t1b");
      uhf_rm_gemm_f32(bh, false, false, pb * oa, vb, ob, 1.0f, d_dh.data(), t1b, 0.0f, d_gl.data(),
                      "uhf_vvvv_ab dH*t1b");
      uhf_rm_gemm_batched_f32(bh, true, false, va, vb, oa, 1.0f, t1a, 0, d_gl.data(),
                              static_cast<long long>(oavb), 1.0f, d_dy.data(),
                              static_cast<long long>(vab), pb, "uhf_vvvv_ab +t1aT*dH*t1b");
      launch_uhf_accum_f32_to_f64(yp_f64 + p0 * vab, d_dy.data(), pb * vab, ctx.stream);
    }
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync uhf_vvvv_ab cross");
    cross_guard.dismiss();
  }

  std::size_t resident_integral_bytes() const noexcept {
    std::size_t elems = 0;
    for (std::size_t sz :
         {d_foo_a.size(),    d_fov_a.size(),    d_fvv_a.size(),    d_foo_b.size(),
          d_fov_b.size(),    d_fvv_b.size(),    d_goooo_aa.size(), d_goooo_bb.size(),
          d_goooo_ab.size(), d_gooov_aa.size(), d_gooov_bb.size(), d_gooov_ab.size(),
          d_gooov_ba.size(), d_goovv_aa.size(), d_goovv_bb.size(), d_goovv_ab.size(),
          d_govov_aa.size(), d_govov_bb.size(), d_govov_ab.size(), d_govov_ba.size(),
          d_ba_ov.size(),    d_ba_vv.size(),    d_bb_ov.size(),    d_bb_vv.size(),
          d_bar_e.size()}) {
      elems += sz;
    }
    return elems * sizeof(double);
  }

  void release_fp32_cache() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
    d_f32_ba_ov = {};
    d_f32_ba_vv = {};
    d_f32_bb_ov = {};
    d_f32_bb_vv = {};
    d_f32_t1a = {};
    d_f32_t1b = {};
    d_f32_t2aa = {};
    d_f32_t2ab = {};
    d_f32_t2bb = {};
    d_f32_tau_aa_p = {};
    d_f32_tau_bb_p = {};
    d_f32_tau_ab = {};
    d_f32_dtau_aa = {};
    d_f32_dtau_bb = {};
    d_f32_dtau_ab = {};
    d_f32_arena = {};
    d_anch_t1a = {};
    d_anch_t1b = {};
    d_dt1a = {};
    d_dt1b = {};
    d_anch_tau_aa = {};
    d_anch_y_aa = {};
    d_anch_h_aa = {};
    d_anch_tau_bb = {};
    d_anch_y_bb = {};
    d_anch_h_bb = {};
    d_anch_tau_ab = {};
    d_anch_y_ab = {};
    d_anch_h_ab = {};
    d_u_l_aa = {};
    d_u_r_aa = {};
    d_u_l_bb = {};
    d_u_r_bb = {};
    d_u_l_ab = {};
    d_u_r_ab = {};
    f32_cache_ready = false;
    anchor_ready = false;
    anchor_delta_prep_ready = false;
  }

  void release_lambda_fp32_cache() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
    d_lam_f32_foo_a = {};
    d_lam_f32_fov_a = {};
    d_lam_f32_fvv_a = {};
    d_lam_f32_foo_b = {};
    d_lam_f32_fov_b = {};
    d_lam_f32_fvv_b = {};
    d_lam_f32_goooo_aa = {};
    d_lam_f32_goooo_bb = {};
    d_lam_f32_goooo_ab = {};
    d_lam_f32_gooov_aa = {};
    d_lam_f32_gooov_bb = {};
    d_lam_f32_gooov_ab = {};
    d_lam_f32_gooov_ba = {};
    d_lam_f32_goovv_aa = {};
    d_lam_f32_goovv_bb = {};
    d_lam_f32_goovv_ab = {};
    d_lam_f32_govov_aa = {};
    d_lam_f32_govov_bb = {};
    d_lam_f32_govov_ab = {};
    d_lam_f32_govov_ba = {};
    d_lam_f32_ba_ov = {};
    d_lam_f32_ba_vv = {};
    d_lam_f32_bb_ov = {};
    d_lam_f32_bb_vv = {};
    d_lam_f32_bar_e = {};
    d_lam_f32_t1a = {};
    d_lam_f32_t1b = {};
    d_lam_f32_t2aa = {};
    d_lam_f32_t2ab = {};
    d_lam_f32_t2bb = {};
    d_lam_f32_h_fvv_a = {};
    d_lam_f32_h_fvv_b = {};
    d_lam_f32_h_wex_aa = {};
    d_lam_f32_h_wex_bb = {};
    d_lam_f32_h_wex_ba_b = {};
    d_lam_f32_h_wex_ab_a = {};
    d_lam_f32_h_tau_aa_p = {};
    d_lam_f32_h_tau_bb_p = {};
    d_lam_f32_h_tau_ab = {};
    d_lam_f32_h_h_aa_p = {};
    d_lam_f32_h_h_bb_p = {};
    d_lam_f32_h_h_ab = {};
    d_lam_f32_br1a = {};
    d_lam_f32_br1b = {};
    d_lam_f32_br2aa = {};
    d_lam_f32_br2ab = {};
    d_lam_f32_br2bb = {};
    d_lam_f32_bfvv_a = {};
    d_lam_f32_bfvv_b = {};
    d_lam_f32_bwex_aa = {};
    d_lam_f32_bwex_bb = {};
    d_lam_f32_bwex_ba_b = {};
    d_lam_f32_bwex_ab_a = {};
    d_lam_f32_arena = {};
    d_lam_f32_ul_eff_aa = {};
    d_lam_f32_ul_eff_bb = {};
    d_lam_f32_ul_eff_ab = {};
    d_lam_f32_ur_eff_ab = {};
    d_lam_bt1a = {};
    d_lam_bt1b = {};
    d_lam_bt2aa = {};
    d_lam_bt2ab = {};
    d_lam_bt2bb = {};
    lam_f32_integrals_ready = false;
    lam_f32_state_ready = false;
    lam_f32_u_eff_aa_ready = false;
    lam_f32_u_eff_bb_ready = false;
    lam_f32_u_eff_ab_ready = false;
  }

  void release_hoist_scratch() noexcept {
    release_fp32_cache();
    release_lambda_fp32_cache();
    d_h_fvv_a = {};
    d_h_fvv_b = {};
    d_h_wex_aa = {};
    d_h_wex_bb = {};
    d_h_wex_ba_b = {};
    d_h_wex_ab_a = {};
    d_h_tau_aa_p = {};
    d_h_tau_bb_p = {};
    d_h_tau_ab = {};
    d_h_y_aa_p = {};
    d_h_y_bb_p = {};
    d_h_y_ab = {};
    d_h_h_aa_p = {};
    d_h_h_bb_p = {};
    d_h_h_ab = {};
    hoist_state_valid = false;
    cached_t1a.clear();
    cached_t1b.clear();
    cached_t2aa.clear();
    cached_t2ab.clear();
    cached_t2bb.clear();
  }

  bool state_matches_cache(std::span<const double> t1a, std::span<const double> t1b,
                           std::span<const double> t2aa, std::span<const double> t2ab,
                           std::span<const double> t2bb) const noexcept {
    if (!hoist_state_valid) return false;
    auto eq = [](const std::vector<double>& v, std::span<const double> s) {
      return v.size() == s.size() &&
             (v.empty() || std::memcmp(v.data(), s.data(), v.size() * sizeof(double)) == 0);
    };
    return eq(cached_t1a, t1a) && eq(cached_t1b, t1b) && eq(cached_t2aa, t2aa) &&
           eq(cached_t2ab, t2ab) && eq(cached_t2bb, t2bb);
  }

  void record_cached_state(std::span<const double> t1a, std::span<const double> t1b,
                           std::span<const double> t2aa, std::span<const double> t2ab,
                           std::span<const double> t2bb) {
    cached_t1a.assign(t1a.begin(), t1a.end());
    cached_t1b.assign(t1b.begin(), t1b.end());
    cached_t2aa.assign(t2aa.begin(), t2aa.end());
    cached_t2ab.assign(t2ab.begin(), t2ab.end());
    cached_t2bb.assign(t2bb.begin(), t2bb.end());
    hoist_state_valid = true;
  }

  HoistPlan select_hoist_plan(bool fp32_aux, bool is_vjp, bool do_p,
                              bool delta_anchored = false) const {
    namespace core_aot = generativeqc::cc::df_uccsd_core_cuda_aot;
    namespace hoist_aot = generativeqc::cc::df_uccsd_core_cuda_aot::hoist;
    namespace hoist_f32 = generativeqc::cc::df_uccsd_core_cuda_aot::hoist_fp32;
    namespace ss_aot = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ss;
    namespace ss_f32 = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ss_fp32;
    namespace ab_aot = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ab;
    namespace ab_f32 = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ab_fp32;

    HoistPlan plan{};
    const bool large_primal = use_large_uhf_ccsd_primal(oa, ob, va, vb);
    if (n_aux == 0 || (delta_anchored && !large_primal)) return plan;
    const bool generated_primal = !is_vjp && !large_primal;
    const std::size_t s1a = oa * va, s1b = ob * vb;
    const std::size_t vaa = va * va, vbb = vb * vb, vab = va * vb;
    const std::size_t s2aa = oa * oa * vaa, s2ab = oa * ob * vab, s2bb = ob * ob * vbb;
    const std::size_t paa = (oa >= 2) ? (oa * (oa - 1) / 2) : 0;
    const std::size_t pbb = (ob >= 2) ? (ob * (ob - 1) / 2) : 0;
    const std::size_t pab = oa * ob;
    const std::size_t max_ss_p = std::max(paa, pbb);

    // Extra persistent + per-call double buffers for hoisted path
    const std::size_t cuts_elems = vaa + vbb + s2aa + s2bb + ob * ob * vaa + oa * oa * vbb;
    const std::size_t ladder_elems =
        2 * (paa * vaa + pbb * vbb + pab * vab) + paa * oa * oa + pbb * ob * ob + pab * oa * ob;
    const std::size_t amp_elems = s1a + s1b + s2aa + s2ab + s2bb;
    std::size_t extra_d_elems = cuts_elems + ladder_elems + 2 * amp_elems;
    if (delta_anchored) {
      extra_d_elems +=
          2 * (s1a + s1b) + ladder_elems + 2 * (paa * s1a + pbb * s1b) + pab * (oa * vb + va * ob);
    }
    if (is_vjp) {
      extra_d_elems += cuts_elems + 2 * amp_elems + paa * vaa + pbb * vbb + pab * vab;
      if (do_p) {
        extra_d_elems += n_aux * (s1a + vaa + s1b + vbb);
      }
    }
    const std::size_t f32_cache_elems =
        delta_anchored ? (n_aux * (s1a + vaa + s1b + vbb) + s1a + s1b +
                          2 * (paa * vaa + pbb * vbb + pab * vab))
                       : (fp32_aux ? (n_aux * (s1a + vaa + s1b + vbb) + amp_elems + paa * vaa +
                                      pbb * vbb + pab * vab)
                                   : 0);

    std::size_t base_fp64 =
        is_vjp
            ? std::max(core_aot::df_uccsd_core_amp_vjp_arena_elements(oa, ob, va, vb, 0),
                       hoist_aot::df_uccsd_hoist_core_combine_vjp_arena_elements(oa, ob, va, vb, 1))
            : std::max(core_aot::df_uccsd_core_primal_arena_elements(oa, ob, va, vb, 0),
                       hoist_aot::df_uccsd_hoist_core_combine_arena_elements(oa, ob, va, vb, 1));
    if (is_vjp && do_p) {
      base_fp64 =
          std::max(base_fp64, core_aot::df_uccsd_core_param_vjp_arena_elements(oa, ob, va, vb, 0));
    }

    std::size_t tile_arena_cap_bytes = 768ULL << 20;
    std::size_t free_b = 0, total_b = 0;
    const bool have_meminfo = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
    if (have_meminfo) {
      tile_arena_cap_bytes = std::clamp<std::size_t>(free_b / 4, 768ULL << 20, 3072ULL << 20);
    }
    const std::size_t owned_f64_arena_bytes = d_arena.size() * sizeof(double);
    const std::size_t owned_f64_work_bytes =
        (d_t1a.size() + d_t1b.size() + d_t2aa.size() + d_t2ab.size() + d_t2bb.size() +
         d_br1a.size() + d_br1b.size() + d_br2aa.size() + d_br2ab.size() + d_br2bb.size() +
         d_h_fvv_a.size() + d_h_fvv_b.size() + d_h_wex_aa.size() + d_h_wex_bb.size() +
         d_h_wex_ba_b.size() + d_h_wex_ab_a.size() + d_h_tau_aa_p.size() + d_h_tau_bb_p.size() +
         d_h_tau_ab.size() + d_h_y_aa_p.size() + d_h_y_bb_p.size() + d_h_y_ab.size() +
         d_h_h_aa_p.size() + d_h_h_bb_p.size() + d_h_h_ab.size() + d_anch_t1a.size() +
         d_anch_t1b.size() + d_dt1a.size() + d_dt1b.size() + d_anch_tau_aa.size() +
         d_anch_y_aa.size() + d_anch_h_aa.size() + d_anch_tau_bb.size() + d_anch_y_bb.size() +
         d_anch_h_bb.size() + d_anch_tau_ab.size() + d_anch_y_ab.size() + d_anch_h_ab.size() +
         d_u_l_aa.size() + d_u_r_aa.size() + d_u_l_bb.size() + d_u_r_bb.size() + d_u_l_ab.size() +
         d_u_r_ab.size()) *
        sizeof(double);
    const std::size_t owned_f32_bytes =
        (d_f32_ba_ov.size() + d_f32_ba_vv.size() + d_f32_bb_ov.size() + d_f32_bb_vv.size() +
         d_f32_t1a.size() + d_f32_t1b.size() + d_f32_t2aa.size() + d_f32_t2ab.size() +
         d_f32_t2bb.size() + d_f32_tau_aa_p.size() + d_f32_tau_bb_p.size() + d_f32_tau_ab.size() +
         d_f32_dtau_aa.size() + d_f32_dtau_bb.size() + d_f32_dtau_ab.size() + d_f32_arena.size()) *
        sizeof(float);

    auto fits_budget = [&](std::size_t fp64_a, std::size_t fp32_a) {
      const std::size_t req_f64_arena = fp64_a * sizeof(double);
      const std::size_t req_f64_work = extra_d_elems * sizeof(double);
      const std::size_t req_f32 = (f32_cache_elems + fp32_a) * sizeof(float);
      if (device_memory_budget_bytes > 0) {
        const std::size_t tot = resident_integral_bytes() + req_f64_work + req_f64_arena + req_f32;
        if (tot > device_memory_budget_bytes) return false;
      }
      if (have_meminfo) {
        const std::size_t add_f64_arena =
            (req_f64_arena > owned_f64_arena_bytes) ? (req_f64_arena - owned_f64_arena_bytes) : 0;
        const std::size_t add_f64_work =
            (req_f64_work > owned_f64_work_bytes) ? (req_f64_work - owned_f64_work_bytes) : 0;
        const std::size_t add_f32 = (req_f32 > owned_f32_bytes) ? (req_f32 - owned_f32_bytes) : 0;
        constexpr std::size_t kMinVramHeadroomBytes = 512ULL << 20;
        const std::size_t usable_free =
            (free_b > kMinVramHeadroomBytes)
                ? std::min((free_b * 7) / 8, free_b - kMinVramHeadroomBytes)
                : 0;
        if (add_f64_arena + add_f64_work + add_f32 > usable_free) return false;
      }
      return true;
    };

    // 1. Choose q_aux in {64, 32, 16, 8, 4, 2, 1}
    std::size_t qa_sel = 0, qa_fp64 = base_fp64, qa_fp32 = 0;
    const std::size_t max_qa = std::min<std::size_t>(n_aux, 64);
    for (std::size_t qa = max_qa; qa >= 1; qa = (qa > 1) ? (qa / 2) : 0) {
      std::size_t a64 = base_fp64, a32 = 0, tile_b = 0;
      if (fp32_aux && !delta_anchored) {
        a32 = hoist_f32::df_uccsd_hoist_aux_tiled_fp32_arena_elements(oa, ob, va, vb, qa);
        tile_b = a32 * sizeof(float);
      } else {
        std::size_t aux_a = hoist_aot::df_uccsd_hoist_aux_tiled_arena_elements(oa, ob, va, vb, qa);
        if (is_vjp) {
          aux_a = std::max(
              aux_a, hoist_aot::df_uccsd_hoist_aux_amp_vjp_arena_elements(oa, ob, va, vb, qa));
          if (do_p) {
            aux_a = std::max(
                aux_a, hoist_aot::df_uccsd_hoist_aux_factor_vjp_arena_elements(oa, ob, va, vb, qa));
          }
        }
        a64 = std::max(a64, aux_a);
        tile_b = aux_a * sizeof(double);
      }
      if ((qa == 1 || tile_b <= tile_arena_cap_bytes) && fits_budget(a64, a32)) {
        qa_sel = qa;
        qa_fp64 = a64;
        qa_fp32 = a32;
        break;
      }
    }
    if (qa_sel == 0) return plan;

    // Zero-transpose batched ladders need only O(p*v^2) scratch (no 4D q*p*v*v transposes);
    // q-batched amp_vjp (!do_p) uses larger q tiles (up to 128) for giant M^T*T_y DGEMMs and
    // 15x-40x fewer cuBLAS launches on small/medium open-shell systems like H2O+ and CH2O3.
    const std::size_t q_cands_vjp[] = {128, 64, 32, 16, 8, 4, 2, 1};
    const std::size_t q_cands_std[] = {32, 16, 8, 4, 2, 1};
    const std::size_t q_cands_generated[] = {64, 48, 32, 24, 16, 8, 4, 2, 1};
    std::span<const std::size_t> q_cands = q_cands_std;
    if (is_vjp && !do_p) q_cands = q_cands_vjp;
    if (generated_primal) q_cands = q_cands_generated;
    const std::size_t vjp_tile_cap = std::min<std::size_t>(tile_arena_cap_bytes, 512ULL << 20);

    // 2. Choose (q_ss, p_ss) for same-spin ladder
    std::size_t qss_sel = 1, pss_sel = 1;
    std::size_t cur_fp64 = qa_fp64, cur_fp32 = qa_fp32;
    if (max_ss_p > 0) {
      qss_sel = 0;
      const std::size_t p_ss_cands[] = {max_ss_p, 128, 64, 32, 16, 8, 4, 2, 1};
      for (std::size_t cp : p_ss_cands) {
        const std::size_t pd = std::min(max_ss_p, cp);
        if (pd == 0) continue;
        bool picked = false;
        for (const std::size_t cq : q_cands) {
          const std::size_t qd = std::min(n_aux, cq);
          if (qd == 0) continue;
          std::size_t a64 = cur_fp64, a32 = cur_fp32, tile_b = 0;
          auto add_ss = [&](std::size_t o_s, std::size_t v_s, std::size_t p_s) {
            if (p_s == 0 || v_s == 0) return;
            const std::size_t pd_s = std::min(p_s, pd);
            const std::size_t vv_s = v_s * v_s, ov_s = o_s * v_s, oo_s = o_s * o_s;
            a64 = std::max(a64,
                           ss_aot::df_uccsd_ladder_ss_finalize_arena_elements(pd_s, o_s, v_s, 1));
            if (delta_anchored) {
              const std::size_t d64 = pd_s * ov_s;
              const std::size_t d32 = qd * vv_s + pd_s * std::max(2 * vv_s + ov_s + oo_s, 4 * ov_s);
              a64 = std::max(a64, d64);
              a32 = std::max(a32, d32);
              tile_b = std::max(tile_b, d64 * sizeof(double) + d32 * sizeof(float));
            } else if (fp32_aux) {
              const std::size_t d32 =
                  generated_primal
                      ? ss_f32::df_uccsd_ladder_ss_tile_fp32_arena_elements(pd_s, o_s, v_s, qd)
                      : (qd + 2 * pd_s) * vv_s + pd_s * (ov_s + oo_s);
              a32 = std::max(a32, d32);
              tile_b = std::max(tile_b, d32 * sizeof(float));
            } else if (is_vjp) {
              std::size_t t64 =
                  ss_aot::df_uccsd_ladder_ss_finalize_vjp_arena_elements(pd_s, o_s, v_s, 1);
              t64 = std::max(t64, std::max(pd_s * ov_s, qd * (2 * vv_s + 3 * ov_s)));
              if (do_p) {
                t64 = std::max(t64, ss_aot::df_uccsd_ladder_ss_tile_factor_vjp_arena_elements(
                                        pd_s, o_s, v_s, qd));
              }
              a64 = std::max(a64, t64);
              tile_b = std::max(tile_b, t64 * sizeof(double));
            } else {
              const std::size_t d64 =
                  generated_primal
                      ? ss_aot::df_uccsd_ladder_ss_tile_arena_elements(pd_s, o_s, v_s, qd)
                      : (qd + pd_s) * vv_s + pd_s * ov_s;
              a64 = std::max(a64, d64);
              tile_b = std::max(tile_b, d64 * sizeof(double));
            }
          };
          add_ss(oa, va, paa);
          add_ss(ob, vb, pbb);
          const bool is_last = (pd == 1 && qd == 1);
          const std::size_t eff_cap = is_vjp ? vjp_tile_cap : tile_arena_cap_bytes;
          if ((is_last || tile_b <= eff_cap) && fits_budget(a64, a32)) {
            qss_sel = qd;
            pss_sel = pd;
            cur_fp64 = a64;
            cur_fp32 = a32;
            picked = true;
            break;
          }
        }
        if (picked) break;
      }
      if (qss_sel == 0) return plan;
    }

    // 3. Choose (q_ab, p_ab) for opposite-spin ladder
    std::size_t qab_sel = 1, pab_sel = 1;
    if (pab > 0 && va > 0 && vb > 0) {
      qab_sel = 0;
      const std::size_t p_ab_cands[] = {pab, 128, 64, 32, 16, 8, 4, 2, 1};
      const std::size_t oaob = oa * ob, oavb = oa * vb, vaob = va * ob;
      for (std::size_t cp : p_ab_cands) {
        const std::size_t pd = std::min(pab, cp);
        if (pd == 0) continue;
        bool picked = false;
        for (const std::size_t cq : q_cands) {
          const std::size_t qd = std::min(n_aux, cq);
          if (qd == 0) continue;
          std::size_t a64 = cur_fp64, a32 = cur_fp32, tile_b = 0;
          a64 = std::max(a64,
                         ab_aot::df_uccsd_ladder_ab_finalize_arena_elements(pd, oa, ob, va, vb, 1));
          if (delta_anchored) {
            const std::size_t d64 = pd * oavb;
            const std::size_t d32 =
                qd * (vaa + vbb) + pd * std::max(2 * vab + oavb + oaob, 2 * oavb + 2 * vaob);
            a64 = std::max(a64, d64);
            a32 = std::max(a32, d32);
            tile_b = d64 * sizeof(double) + d32 * sizeof(float);
          } else if (fp32_aux) {
            const std::size_t d32 =
                generated_primal
                    ? ab_f32::df_uccsd_ladder_ab_tile_fp32_arena_elements(pd, oa, ob, va, vb, qd)
                    : qd * (vaa + vbb) + pd * (2 * vab + oavb + oaob);
            a32 = std::max(a32, d32);
            tile_b = d32 * sizeof(float);
          } else if (is_vjp) {
            std::size_t t64 =
                ab_aot::df_uccsd_ladder_ab_finalize_vjp_arena_elements(pd, oa, ob, va, vb, 1);
            t64 = std::max(
                t64, std::max(pd * oavb, qd * (vaa + vbb + vab + oavb + 2 * vaob + s1a + s1b)));
            if (do_p) {
              t64 = std::max(t64, ab_aot::df_uccsd_ladder_ab_tile_factor_vjp_arena_elements(
                                      pd, oa, ob, va, vb, qd));
            }
            a64 = std::max(a64, t64);
            tile_b = t64 * sizeof(double);
          } else {
            const std::size_t d64 =
                generated_primal
                    ? ab_aot::df_uccsd_ladder_ab_tile_arena_elements(pd, oa, ob, va, vb, qd)
                    : qd * (vaa + vbb) + pd * (vab + oavb);
            a64 = std::max(a64, d64);
            tile_b = d64 * sizeof(double);
          }
          const bool is_last = (pd == 1 && qd == 1);
          const std::size_t eff_cap = is_vjp ? vjp_tile_cap : tile_arena_cap_bytes;
          if ((is_last || tile_b <= eff_cap) && fits_budget(a64, a32)) {
            qab_sel = qd;
            pab_sel = pd;
            cur_fp64 = a64;
            cur_fp32 = a32;
            picked = true;
            break;
          }
        }
        if (picked) break;
      }
      if (qab_sel == 0) return plan;
    }

    plan.q_aux = qa_sel;
    plan.q_ss = qss_sel;
    plan.p_ss = pss_sel;
    plan.q_ab = qab_sel;
    plan.p_ab = pab_sel;
    plan.fp64_arena = cur_fp64;
    plan.fp32_arena = cur_fp32;
    plan.generated_primal = generated_primal;
    return plan;
  }

  void ensure_hoist_buffers_and_zero_cuts() {
    const std::size_t vaa = va * va, vbb = vb * vb;
    const std::size_t s2aa = oa * oa * vaa, s2bb = ob * ob * vbb;
    const std::size_t paa = (oa >= 2) ? (oa * (oa - 1) / 2) : 0;
    const std::size_t pbb = (ob >= 2) ? (ob * (ob - 1) / 2) : 0;
    const std::size_t pab = oa * ob;
    auto zero_buf = [&](CcDeviceBuffer<double>& b, std::size_t n) {
      b.ensure_capacity(n);
      if (n > 0)
        check_cuda(cudaMemsetAsync(b.data(), 0, n * sizeof(double), ctx.stream), "zero hoist");
    };
    zero_buf(d_h_fvv_a, vaa);
    zero_buf(d_h_fvv_b, vbb);
    zero_buf(d_h_wex_aa, s2aa);
    zero_buf(d_h_wex_bb, s2bb);
    zero_buf(d_h_wex_ba_b, ob * ob * vaa);
    zero_buf(d_h_wex_ab_a, oa * oa * vbb);
    zero_buf(d_h_h_aa_p, paa * oa * oa);
    zero_buf(d_h_h_bb_p, pbb * ob * ob);
    zero_buf(d_h_h_ab, pab * oa * ob);
  }

  void run_hoisted_primal(std::span<const double> t1a, std::span<const double> t1b,
                          std::span<const double> t2aa, std::span<const double> t2ab,
                          std::span<const double> t2bb, bool fp32_aux, const HoistPlan& plan,
                          double& e_conv_out, std::vector<double>& r1a, std::vector<double>& r1b,
                          std::vector<double>& r2aa, std::vector<double>& r2ab,
                          std::vector<double>& r2bb, std::size_t& work_acc,
                          bool delta_anchored = false) {
    namespace core_aot = generativeqc::cc::df_uccsd_core_cuda_aot;
    namespace hoist_aot = generativeqc::cc::df_uccsd_core_cuda_aot::hoist;
    namespace hoist_f32 = generativeqc::cc::df_uccsd_core_cuda_aot::hoist_fp32;
    namespace ss_aot = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ss;
    namespace ss_f32 = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ss_fp32;
    namespace ab_aot = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ab;
    namespace ab_f32 = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ab_fp32;

    const std::size_t s1a = oa * va, s1b = ob * vb;
    const std::size_t vaa = va * va, vbb = vb * vb, vab = va * vb;
    const std::size_t s2aa = oa * oa * vaa, s2ab = oa * ob * vab, s2bb = ob * ob * vbb;
    const std::size_t paa = (oa >= 2) ? (oa * (oa - 1) / 2) : 0;
    const std::size_t pbb = (ob >= 2) ? (ob * (ob - 1) / 2) : 0;
    const std::size_t pab = oa * ob;
    cublasHandle_t bh = ctx.blas_ctx.handle();

    std::vector<double> e_host(1, 0.0);
    StreamSyncOnUnwind entry_sync_guard(ctx.stream);
    upload_into(d_t1a, t1a, ctx.stream);
    upload_into(d_t1b, t1b, ctx.stream);
    upload_into(d_t2aa, t2aa, ctx.stream);
    upload_into(d_t2ab, t2ab, ctx.stream);
    upload_into(d_t2bb, t2bb, ctx.stream);
    d_arena.ensure_capacity(plan.fp64_arena);

    auto d_r1a = make_zero_buf(s1a, ctx.stream);
    auto d_r1b = make_zero_buf(s1b, ctx.stream);
    auto d_r2aa = make_zero_buf(s2aa, ctx.stream);
    auto d_r2ab = make_zero_buf(s2ab, ctx.stream);
    auto d_r2bb = make_zero_buf(s2bb, ctx.stream);
    StreamSyncOnUnwind sync_guard(ctx.stream);

    // 1. Evaluate retained core once in FP64.
    core_aot::df_uccsd_core_primal_Inputs cin{};
    cin.foo_a = d_foo_a.data();
    cin.foo_b = d_foo_b.data();
    cin.fov_a = d_fov_a.data();
    cin.fov_b = d_fov_b.data();
    cin.fvv_a = d_fvv_a.data();
    cin.fvv_b = d_fvv_b.data();
    cin.goooo_aa = d_goooo_aa.data();
    cin.goooo_ab = d_goooo_ab.data();
    cin.goooo_bb = d_goooo_bb.data();
    cin.gooov_aa = d_gooov_aa.data();
    cin.gooov_ab = d_gooov_ab.data();
    cin.gooov_ba = d_gooov_ba.data();
    cin.gooov_bb = d_gooov_bb.data();
    cin.goovv_aa = d_goovv_aa.data();
    cin.goovv_ab = d_goovv_ab.data();
    cin.goovv_bb = d_goovv_bb.data();
    cin.govov_aa = d_govov_aa.data();
    cin.govov_ab = d_govov_ab.data();
    cin.govov_ba = d_govov_ba.data();
    cin.govov_bb = d_govov_bb.data();
    cin.t1a = d_t1a.data();
    cin.t1b = d_t1b.data();
    cin.t2aa = d_t2aa.data();
    cin.t2ab = d_t2ab.data();
    cin.t2bb = d_t2bb.data();
    const auto cout = core_aot::run_df_uccsd_core_primal_cuda(
        oa, ob, va, vb, 0, cin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(), ctx.stream,
        ctx.d_nonfinite.data());
    work_acc += core_aot::df_uccsd_core_primal_contraction_work(oa, ob, va, vb, 0);
    download_into(e_host, cout.correlation_energy, ctx.stream);
    launch_axpy(d_r1a.data(), cout.r1a, s1a, ctx.stream);
    launch_axpy(d_r1b.data(), cout.r1b, s1b, ctx.stream);
    launch_axpy(d_r2aa.data(), cout.r2aa, s2aa, ctx.stream);
    launch_axpy(d_r2ab.data(), cout.r2ab, s2ab, ctx.stream);
    launch_axpy(d_r2bb.data(), cout.r2bb, s2bb, ctx.stream);

    // 2. Pack strict i<j tau_aa_p, tau_bb_p and full tau_ab directly on GPU.
    ensure_hoist_buffers_and_zero_cuts();
    d_h_y_aa_p.ensure_capacity(paa * vaa);
    d_h_y_bb_p.ensure_capacity(pbb * vbb);
    d_h_y_ab.ensure_capacity(pab * vab);
    if (paa * vaa > 0)
      check_cuda(cudaMemsetAsync(d_h_y_aa_p.data(), 0, paa * vaa * sizeof(double), ctx.stream),
                 "zero y_aa");
    if (pbb * vbb > 0)
      check_cuda(cudaMemsetAsync(d_h_y_bb_p.data(), 0, pbb * vbb * sizeof(double), ctx.stream),
                 "zero y_bb");
    if (pab * vab > 0)
      check_cuda(cudaMemsetAsync(d_h_y_ab.data(), 0, pab * vab * sizeof(double), ctx.stream),
                 "zero y_ab");

    constexpr unsigned int kThreads = 256;
    if (delta_anchored) {
      if (!f32_cache_ready) {
        d_f32_ba_ov.ensure_capacity(n_aux * s1a);
        d_f32_ba_vv.ensure_capacity(n_aux * vaa);
        d_f32_bb_ov.ensure_capacity(n_aux * s1b);
        d_f32_bb_vv.ensure_capacity(n_aux * vbb);
        launch_uhf_cast_f64_to_f32(d_ba_ov.data(), d_f32_ba_ov.data(), n_aux * s1a, ctx.stream);
        launch_uhf_cast_f64_to_f32(d_ba_vv.data(), d_f32_ba_vv.data(), n_aux * vaa, ctx.stream);
        launch_uhf_cast_f64_to_f32(d_bb_ov.data(), d_f32_bb_ov.data(), n_aux * s1b, ctx.stream);
        launch_uhf_cast_f64_to_f32(d_bb_vv.data(), d_f32_bb_vv.data(), n_aux * vbb, ctx.stream);
        f32_cache_ready = true;
      }
      d_h_tau_aa_p.ensure_capacity(paa * vaa);
      d_h_tau_bb_p.ensure_capacity(pbb * vbb);
      d_h_tau_ab.ensure_capacity(pab * vab);
      d_f32_arena.ensure_capacity(plan.fp32_arena);
      d_dt1a.ensure_capacity(s1a);
      d_dt1b.ensure_capacity(s1b);
      d_f32_t1a.ensure_capacity(s1a);
      d_f32_t1b.ensure_capacity(s1b);
      if (paa * vaa > 0) {
        k_uhf_pack_tau_ss_strict<double>
            <<<static_cast<unsigned>((paa * vaa + kThreads - 1) / kThreads), kThreads, 0,
               ctx.stream>>>(d_t1a.data(), d_t2aa.data(), d_h_tau_aa_p.data(), paa, oa, va);
      }
      if (pbb * vbb > 0) {
        k_uhf_pack_tau_ss_strict<double>
            <<<static_cast<unsigned>((pbb * vbb + kThreads - 1) / kThreads), kThreads, 0,
               ctx.stream>>>(d_t1b.data(), d_t2bb.data(), d_h_tau_bb_p.data(), pbb, ob, vb);
      }
      if (pab * vab > 0) {
        k_uhf_pack_tau_ab<double><<<static_cast<unsigned>((pab * vab + kThreads - 1) / kThreads),
                                    kThreads, 0, ctx.stream>>>(
            d_t1a.data(), d_t1b.data(), d_t2ab.data(), d_h_tau_ab.data(), oa, ob, va, vb);
      }

      // 3a. Hoisted Q-tiled non-ladder auxiliary cuts stay exact FP64 (O(Q O^3 V^2)), avoiding
      // any O(1e-7) C_fp32(t0+dt) - C_fp32(t0) quantization noise floor when ||dt|| << ||t0||.
      for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_aux) {
        const std::size_t qblk = std::min(plan.q_aux, n_aux - q0);
        hoist_aot::df_uccsd_hoist_aux_tiled_Inputs ain{};
        ain.ba_ov = d_ba_ov.data() + q0 * s1a;
        ain.ba_vv = d_ba_vv.data() + q0 * vaa;
        ain.bb_ov = d_bb_ov.data() + q0 * s1b;
        ain.bb_vv = d_bb_vv.data() + q0 * vbb;
        ain.t1a = d_t1a.data();
        ain.t1b = d_t1b.data();
        ain.t2aa = d_t2aa.data();
        ain.t2ab = d_t2ab.data();
        ain.t2bb = d_t2bb.data();
        const auto aout = hoist_aot::run_df_uccsd_hoist_aux_tiled_cuda(
            oa, ob, va, vb, qblk, ain, d_arena.data(), d_arena.size(), bh, ctx.stream,
            ctx.d_nonfinite.data());
        work_acc += hoist_aot::df_uccsd_hoist_aux_tiled_contraction_work(oa, ob, va, vb, qblk);
        launch_axpy(d_h_fvv_a.data(), aout.fvv_a, vaa, ctx.stream);
        launch_axpy(d_h_fvv_b.data(), aout.fvv_b, vbb, ctx.stream);
        launch_axpy(d_r1a.data(), aout.r1a_ovvv, s1a, ctx.stream);
        launch_axpy(d_r1b.data(), aout.r1b_ovvv, s1b, ctx.stream);
        launch_axpy(d_r2aa.data(), aout.r2aa_lin_wc, s2aa, ctx.stream);
        launch_axpy(d_r2ab.data(), aout.r2ab_lin_wc, s2ab, ctx.stream);
        launch_axpy(d_r2bb.data(), aout.r2bb_lin_wc, s2bb, ctx.stream);
        launch_axpy(d_h_wex_aa.data(), aout.wex_aa, s2aa, ctx.stream);
        launch_axpy(d_h_wex_bb.data(), aout.wex_bb, s2bb, ctx.stream);
        launch_axpy(d_h_wex_ba_b.data(), aout.wex_ba_b, ob * ob * vaa, ctx.stream);
        launch_axpy(d_h_wex_ab_a.data(), aout.wex_ab_a, oa * oa * vbb, ctx.stream);
      }

      {
        // One-time per-anchor prep: build U_{L,0}/U_{R,0} in FP32 (multiplied by dt1,
        // O(eps_f32*||dt1||)).
        if (!anchor_delta_prep_ready) {
          launch_uhf_cast_f64_to_f32(d_anch_t1a.data(), d_f32_t1a.data(), s1a, ctx.stream);
          launch_uhf_cast_f64_to_f32(d_anch_t1b.data(), d_f32_t1b.data(), s1b, ctx.stream);

          auto prep_ss_u0 = [&](std::size_t o_s, std::size_t v_s, std::size_t p_tot,
                                const float* bov_f32, const float* bvv_f32, const float* t1_0_f32,
                                const double* anch_tau, CcDeviceBuffer<float>& tau32_buf,
                                CcDeviceBuffer<double>& ul_buf) {
            if (p_tot == 0 || v_s == 0) return;
            const std::size_t vv_s = v_s * v_s, ov_s = o_s * v_s;
            tau32_buf.ensure_capacity(p_tot * vv_s);
            ul_buf.ensure_capacity(p_tot * ov_s);
            launch_uhf_cast_f64_to_f32(anch_tau, tau32_buf.data(), p_tot * vv_s, ctx.stream);
            check_cuda(cudaMemsetAsync(ul_buf.data(), 0, p_tot * ov_s * sizeof(double), ctx.stream),
                       "zero ss ul0");
            const std::size_t p_max = std::min(plan.p_ss, p_tot);
            float* const m0_f32 = d_f32_arena.data();
            float* const g_f32 = m0_f32 + plan.q_ss * vv_s;
            float* const ul_tile = g_f32 + p_max * ov_s;
            for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ss) {
              const std::size_t qblk = std::min(plan.q_ss, n_aux - q0);
              check_cuda(cudaMemcpyAsync(m0_f32, bvv_f32 + q0 * vv_s, qblk * vv_s * sizeof(float),
                                         cudaMemcpyDeviceToDevice, ctx.stream),
                         "copy ss m0_prep");
              uhf_rm_gemm_batched_f32(bh, true, false, v_s, v_s, o_s, -1.0f, t1_0_f32, 0,
                                      bov_f32 + q0 * ov_s, static_cast<long long>(ov_s), 1.0f,
                                      m0_f32, static_cast<long long>(vv_s), qblk,
                                      "uhf_ss_delta m0_prep");
              for (std::size_t p0 = 0; p0 < p_tot; p0 += plan.p_ss) {
                const std::size_t pblk = std::min(plan.p_ss, p_tot - p0);
                check_cuda(cudaMemsetAsync(ul_tile, 0, pblk * ov_s * sizeof(float), ctx.stream),
                           "zero ss ul_tile");
                const float* const tau0_sl = tau32_buf.data() + p0 * vv_s;
                for (std::size_t qi = 0; qi < qblk; ++qi) {
                  const float* const m32 = m0_f32 + qi * vv_s;
                  const float* const bov_q = bov_f32 + (q0 + qi) * ov_s;
                  uhf_rm_gemm_batched_f32(bh, false, false, o_s, v_s, v_s, 1.0f, bov_q, 0, tau0_sl,
                                          static_cast<long long>(vv_s), 0.0f, g_f32,
                                          static_cast<long long>(ov_s), pblk, "uhf_ss_delta GL0");
                  uhf_rm_gemm_f32(bh, false, true, pblk * o_s, v_s, v_s, 1.0f, g_f32, m32, 1.0f,
                                  ul_tile, "uhf_ss_delta UL0");
                }
                launch_uhf_accum_f32_to_f64(ul_buf.data() + p0 * ov_s, ul_tile, pblk * ov_s,
                                            ctx.stream);
              }
            }
          };
          prep_ss_u0(oa, va, paa, d_f32_ba_ov.data(), d_f32_ba_vv.data(), d_f32_t1a.data(),
                     d_anch_tau_aa.data(), d_f32_tau_aa_p, d_u_l_aa);
          prep_ss_u0(ob, vb, pbb, d_f32_bb_ov.data(), d_f32_bb_vv.data(), d_f32_t1b.data(),
                     d_anch_tau_bb.data(), d_f32_tau_bb_p, d_u_l_bb);
          if (pab > 0 && va > 0 && vb > 0) {
            const std::size_t oavb = oa * vb, vaob = va * ob;
            d_f32_tau_ab.ensure_capacity(pab * vab);
            d_u_l_ab.ensure_capacity(pab * oavb);
            d_u_r_ab.ensure_capacity(pab * vaob);
            launch_uhf_cast_f64_to_f32(d_anch_tau_ab.data(), d_f32_tau_ab.data(), pab * vab,
                                       ctx.stream);
            check_cuda(cudaMemsetAsync(d_u_l_ab.data(), 0, pab * oavb * sizeof(double), ctx.stream),
                       "zero ab ul0");
            check_cuda(cudaMemsetAsync(d_u_r_ab.data(), 0, pab * vaob * sizeof(double), ctx.stream),
                       "zero ab ur0");
            const std::size_t p_max = std::min(plan.p_ab, pab);
            float* const ma0_f32 = d_f32_arena.data();
            float* const mb0_f32 = ma0_f32 + plan.q_ab * vaa;
            float* const gl_f32 = mb0_f32 + plan.q_ab * vbb;
            float* const ul_tile = gl_f32 + p_max * oavb;
            float* const gr_f32 = ul_tile + p_max * oavb;
            float* const ur_tile = gr_f32 + p_max * vaob;
            for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ab) {
              const std::size_t qblk = std::min(plan.q_ab, n_aux - q0);
              check_cuda(
                  cudaMemcpyAsync(ma0_f32, d_f32_ba_vv.data() + q0 * vaa,
                                  qblk * vaa * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream),
                  "copy ab ma0_prep");
              check_cuda(
                  cudaMemcpyAsync(mb0_f32, d_f32_bb_vv.data() + q0 * vbb,
                                  qblk * vbb * sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream),
                  "copy ab mb0_prep");
              uhf_rm_gemm_batched_f32(bh, true, false, va, va, oa, -1.0f, d_f32_t1a.data(), 0,
                                      d_f32_ba_ov.data() + q0 * s1a, static_cast<long long>(s1a),
                                      1.0f, ma0_f32, static_cast<long long>(vaa), qblk,
                                      "uhf_ab_delta ma0_prep");
              uhf_rm_gemm_batched_f32(bh, true, false, vb, vb, ob, -1.0f, d_f32_t1b.data(), 0,
                                      d_f32_bb_ov.data() + q0 * s1b, static_cast<long long>(s1b),
                                      1.0f, mb0_f32, static_cast<long long>(vbb), qblk,
                                      "uhf_ab_delta mb0_prep");
              for (std::size_t p0 = 0; p0 < pab; p0 += plan.p_ab) {
                const std::size_t pblk = std::min(plan.p_ab, pab - p0);
                check_cuda(cudaMemsetAsync(ul_tile, 0, pblk * oavb * sizeof(float), ctx.stream),
                           "zero ab ul_tile");
                check_cuda(cudaMemsetAsync(ur_tile, 0, pblk * vaob * sizeof(float), ctx.stream),
                           "zero ab ur_tile");
                const float* const tau0_sl = d_f32_tau_ab.data() + p0 * vab;
                for (std::size_t qi = 0; qi < qblk; ++qi) {
                  const float* const ma32 = ma0_f32 + qi * vaa;
                  const float* const mb32 = mb0_f32 + qi * vbb;
                  const float* const ba_q = d_f32_ba_ov.data() + (q0 + qi) * s1a;
                  const float* const bb_q = d_f32_bb_ov.data() + (q0 + qi) * s1b;
                  uhf_rm_gemm_batched_f32(bh, false, false, oa, vb, va, 1.0f, ba_q, 0, tau0_sl,
                                          static_cast<long long>(vab), 0.0f, gl_f32,
                                          static_cast<long long>(oavb), pblk, "uhf_ab_delta GL0");
                  uhf_rm_gemm_f32(bh, false, true, pblk * oa, vb, vb, 1.0f, gl_f32, mb32, 1.0f,
                                  ul_tile, "uhf_ab_delta UL0");
                  uhf_rm_gemm_f32(bh, false, true, pblk * va, ob, vb, 1.0f, tau0_sl, bb_q, 0.0f,
                                  gr_f32, "uhf_ab_delta GR0");
                  uhf_rm_gemm_batched_f32(bh, false, false, va, ob, va, 1.0f, ma32, 0, gr_f32,
                                          static_cast<long long>(vaob), 1.0f, ur_tile,
                                          static_cast<long long>(vaob), pblk, "uhf_ab_delta UR0");
                }
                launch_uhf_accum_f32_to_f64(d_u_l_ab.data() + p0 * oavb, ul_tile, pblk * oavb,
                                            ctx.stream);
                launch_uhf_accum_f32_to_f64(d_u_r_ab.data() + p0 * vaob, ur_tile, pblk * vaob,
                                            ctx.stream);
              }
            }
          }
          anchor_delta_prep_ready = true;
        }

        // 3b. Exact-anchored 4-GEMM FP32-delta zero-transpose batched ss & ab ladders
        // (error strictly O(eps_f32 * ||dt||) with zero cancellation floor).
        launch_uhf_cast_f64_to_f32(d_t1a.data(), d_f32_t1a.data(), s1a, ctx.stream);
        launch_uhf_cast_f64_to_f32(d_t1b.data(), d_f32_t1b.data(), s1b, ctx.stream);
        auto run_ss_delta_f32 = [&](bool is_alpha, std::size_t o_s, std::size_t v_s,
                                    std::size_t p_tot, const float* bov_f32, const float* bvv_f32,
                                    const float* t1_f32, const double* tau_p,
                                    const double* anch_tau, CcDeviceBuffer<float>& dtau32_buf,
                                    const double* anch_y, const double* anch_h, double* yp,
                                    double* hp) {
          if (p_tot == 0 || v_s == 0) return;
          const std::size_t vv_s = v_s * v_s, oo_s = o_s * o_s, ov_s = o_s * v_s;
          check_cuda(cudaMemcpyAsync(yp, anch_y, p_tot * vv_s * sizeof(double),
                                     cudaMemcpyDeviceToDevice, ctx.stream),
                     "copy ss anch_y");
          check_cuda(cudaMemcpyAsync(hp, anch_h, p_tot * oo_s * sizeof(double),
                                     cudaMemcpyDeviceToDevice, ctx.stream),
                     "copy ss anch_h");
          dtau32_buf.ensure_capacity(p_tot * vv_s);
          launch_uhf_sub_f64_to_f32(tau_p, anch_tau, dtau32_buf.data(), p_tot * vv_s, ctx.stream);

          if (ensure_uhf_vvvv_ss_f32(is_alpha, bvv_f32)) {
            const float* w_asym = is_alpha ? d_f32_vvvv_aa_asym.data() : d_f32_vvvv_bb_asym.data();
            contract_uhf_vvvv_ss_f32_to_f64(w_asym, dtau32_buf.data(), yp, p_tot, v_s,
                                            /*accum=*/true, /*transpose_w=*/true);
            accum_uhf_ss_cross_and_hp_f32(o_s, v_s, p_tot, dtau32_buf.data(), t1_f32, bov_f32,
                                          bvv_f32, yp, hp, plan.p_ss);
            work_acc += ss_aot::df_uccsd_ladder_ss_tile_contraction_work(p_tot, o_s, v_s, n_aux);
            return;
          }

          const std::size_t p_max = std::min(plan.p_ss, p_tot);
          float* const m_cur_f32 = d_f32_arena.data();
          float* const z_f32 = m_cur_f32 + plan.q_ss * vv_s;
          float* const yp_tile = z_f32 + p_max * vv_s;
          float* const g_f32 = yp_tile + p_max * vv_s;
          float* const hp_tile = g_f32 + p_max * ov_s;
          for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ss) {
            const std::size_t qblk = std::min(plan.q_ss, n_aux - q0);
            check_cuda(cudaMemcpyAsync(m_cur_f32, bvv_f32 + q0 * vv_s, qblk * vv_s * sizeof(float),
                                       cudaMemcpyDeviceToDevice, ctx.stream),
                       "copy ss m_cur");
            uhf_rm_gemm_batched_f32(bh, true, false, v_s, v_s, o_s, -1.0f, t1_f32, 0,
                                    bov_f32 + q0 * ov_s, static_cast<long long>(ov_s), 1.0f,
                                    m_cur_f32, static_cast<long long>(vv_s), qblk,
                                    "uhf_ss_delta m_cur");
            for (std::size_t p0 = 0; p0 < p_tot; p0 += plan.p_ss) {
              const std::size_t pblk = std::min(plan.p_ss, p_tot - p0);
              check_cuda(cudaMemsetAsync(yp_tile, 0, pblk * vv_s * sizeof(float), ctx.stream),
                         "zero ss yp_tile");
              check_cuda(cudaMemsetAsync(hp_tile, 0, pblk * oo_s * sizeof(float), ctx.stream),
                         "zero ss hp_tile");
              const float* const dtau_sl = dtau32_buf.data() + p0 * vv_s;
              for (std::size_t qi = 0; qi < qblk; ++qi) {
                const float* const m32 = m_cur_f32 + qi * vv_s;
                const float* const bov_q = bov_f32 + (q0 + qi) * ov_s;
                uhf_rm_gemm_f32(bh, false, true, pblk * v_s, v_s, v_s, 1.0f, dtau_sl, m32, 0.0f,
                                z_f32, "uhf_ss_delta Z");
                uhf_rm_gemm_batched_f32(bh, false, false, v_s, v_s, v_s, 1.0f, m32, 0, z_f32,
                                        static_cast<long long>(vv_s), 1.0f, yp_tile,
                                        static_cast<long long>(vv_s), pblk, "uhf_ss_delta Y");
                uhf_rm_gemm_batched_f32(bh, false, false, o_s, v_s, v_s, 1.0f, bov_q, 0, dtau_sl,
                                        static_cast<long long>(vv_s), 0.0f, g_f32,
                                        static_cast<long long>(ov_s), pblk, "uhf_ss_delta Gd");
                uhf_rm_gemm_f32(bh, false, true, pblk * o_s, o_s, v_s, 1.0f, g_f32, bov_q, 1.0f,
                                hp_tile, "uhf_ss_delta dH");
              }
              launch_uhf_accum_f32_to_f64(yp + p0 * vv_s, yp_tile, pblk * vv_s, ctx.stream);
              launch_uhf_accum_f32_to_f64(hp + p0 * oo_s, hp_tile, pblk * oo_s, ctx.stream);
              work_acc += ss_aot::df_uccsd_ladder_ss_tile_contraction_work(pblk, o_s, v_s, qblk);
            }
          }
        };

        run_ss_delta_f32(true, oa, va, paa, d_f32_ba_ov.data(), d_f32_ba_vv.data(),
                         d_f32_t1a.data(), d_h_tau_aa_p.data(), d_anch_tau_aa.data(), d_f32_dtau_aa,
                         d_anch_y_aa.data(), d_anch_h_aa.data(), d_h_y_aa_p.data(),
                         d_h_h_aa_p.data());
        run_ss_delta_f32(false, ob, vb, pbb, d_f32_bb_ov.data(), d_f32_bb_vv.data(),
                         d_f32_t1b.data(), d_h_tau_bb_p.data(), d_anch_tau_bb.data(), d_f32_dtau_bb,
                         d_anch_y_bb.data(), d_anch_h_bb.data(), d_h_y_bb_p.data(),
                         d_h_h_bb_p.data());

        if (pab > 0 && va > 0 && vb > 0) {
          const std::size_t oaob = oa * ob, oavb = oa * vb;
          check_cuda(
              cudaMemcpyAsync(d_h_y_ab.data(), d_anch_y_ab.data(), pab * vab * sizeof(double),
                              cudaMemcpyDeviceToDevice, ctx.stream),
              "copy ab anch_y");
          check_cuda(
              cudaMemcpyAsync(d_h_h_ab.data(), d_anch_h_ab.data(), pab * oaob * sizeof(double),
                              cudaMemcpyDeviceToDevice, ctx.stream),
              "copy ab anch_h");
          d_f32_dtau_ab.ensure_capacity(pab * vab);
          launch_uhf_sub_f64_to_f32(d_h_tau_ab.data(), d_anch_tau_ab.data(), d_f32_dtau_ab.data(),
                                    pab * vab, ctx.stream);

          if (ensure_uhf_vvvv_ab_f32(d_f32_ba_vv.data(), d_f32_bb_vv.data())) {
            contract_uhf_vvvv_ab_f32_to_f64(d_f32_dtau_ab.data(), d_h_y_ab.data(), pab,
                                            /*accum=*/true, /*transpose_w=*/true);
            accum_uhf_ab_cross_and_hp_f32(d_f32_dtau_ab.data(), d_f32_t1a.data(), d_f32_t1b.data(),
                                          d_f32_ba_ov.data(), d_f32_ba_vv.data(),
                                          d_f32_bb_ov.data(), d_f32_bb_vv.data(), d_h_y_ab.data(),
                                          d_h_h_ab.data(), plan.p_ab);
            work_acc +=
                ab_aot::df_uccsd_ladder_ab_tile_contraction_work(pab, oa, ob, va, vb, n_aux);
          } else {
            const std::size_t p_max = std::min(plan.p_ab, pab);
            float* const ma_cur = d_f32_arena.data();
            float* const mb_cur = ma_cur + plan.q_ab * vaa;
            float* const z_f32 = mb_cur + plan.q_ab * vbb;
            float* const yp_tile = z_f32 + p_max * vab;
            float* const g_f32 = yp_tile + p_max * vab;
            float* const hp_tile = g_f32 + p_max * oavb;
            for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ab) {
              const std::size_t qblk = std::min(plan.q_ab, n_aux - q0);
              check_cuda(
                  cudaMemcpyAsync(ma_cur, d_f32_ba_vv.data() + q0 * vaa, qblk * vaa * sizeof(float),
                                  cudaMemcpyDeviceToDevice, ctx.stream),
                  "copy ab ma_cur");
              check_cuda(
                  cudaMemcpyAsync(mb_cur, d_f32_bb_vv.data() + q0 * vbb, qblk * vbb * sizeof(float),
                                  cudaMemcpyDeviceToDevice, ctx.stream),
                  "copy ab mb_cur");
              uhf_rm_gemm_batched_f32(bh, true, false, va, va, oa, -1.0f, d_f32_t1a.data(), 0,
                                      d_f32_ba_ov.data() + q0 * s1a, static_cast<long long>(s1a),
                                      1.0f, ma_cur, static_cast<long long>(vaa), qblk,
                                      "uhf_ab_delta ma_cur");
              uhf_rm_gemm_batched_f32(bh, true, false, vb, vb, ob, -1.0f, d_f32_t1b.data(), 0,
                                      d_f32_bb_ov.data() + q0 * s1b, static_cast<long long>(s1b),
                                      1.0f, mb_cur, static_cast<long long>(vbb), qblk,
                                      "uhf_ab_delta mb_cur");
              for (std::size_t p0 = 0; p0 < pab; p0 += plan.p_ab) {
                const std::size_t pblk = std::min(plan.p_ab, pab - p0);
                check_cuda(cudaMemsetAsync(yp_tile, 0, pblk * vab * sizeof(float), ctx.stream),
                           "zero ab yp_tile");
                check_cuda(cudaMemsetAsync(hp_tile, 0, pblk * oaob * sizeof(float), ctx.stream),
                           "zero ab hp_tile");
                const float* const dtau_sl = d_f32_dtau_ab.data() + p0 * vab;
                for (std::size_t qi = 0; qi < qblk; ++qi) {
                  const float* const ma32 = ma_cur + qi * vaa;
                  const float* const mb32 = mb_cur + qi * vbb;
                  const float* const ba_q = d_f32_ba_ov.data() + (q0 + qi) * s1a;
                  const float* const bb_q = d_f32_bb_ov.data() + (q0 + qi) * s1b;
                  uhf_rm_gemm_f32(bh, false, true, pblk * va, vb, vb, 1.0f, dtau_sl, mb32, 0.0f,
                                  z_f32, "uhf_ab_delta Z");
                  uhf_rm_gemm_batched_f32(bh, false, false, va, vb, va, 1.0f, ma32, 0, z_f32,
                                          static_cast<long long>(vab), 1.0f, yp_tile,
                                          static_cast<long long>(vab), pblk, "uhf_ab_delta Y");
                  uhf_rm_gemm_batched_f32(bh, false, false, oa, vb, va, 1.0f, ba_q, 0, dtau_sl,
                                          static_cast<long long>(vab), 0.0f, g_f32,
                                          static_cast<long long>(oavb), pblk, "uhf_ab_delta Gd");
                  uhf_rm_gemm_f32(bh, false, true, pblk * oa, ob, vb, 1.0f, g_f32, bb_q, 1.0f,
                                  hp_tile, "uhf_ab_delta dH");
                }
                launch_uhf_accum_f32_to_f64(d_h_y_ab.data() + p0 * vab, yp_tile, pblk * vab,
                                            ctx.stream);
                launch_uhf_accum_f32_to_f64(d_h_h_ab.data() + p0 * oaob, hp_tile, pblk * oaob,
                                            ctx.stream);
                work_acc +=
                    ab_aot::df_uccsd_ladder_ab_tile_contraction_work(pblk, oa, ob, va, vb, qblk);
              }
            }
          }
        }
      }

      // Exact FP64 dt1 cross-terms against cached anchor (U_{L,0}, U_{R,0}, H_0).
      // For antisymmetric same-spin tau_0 (tau_0^T = -tau_0), U_{R,0} == -U_{L,0}^T identically.
      launch_uhf_sub_f64(d_t1a.data(), d_anch_t1a.data(), d_dt1a.data(), s1a, ctx.stream);
      launch_uhf_sub_f64(d_t1b.data(), d_anch_t1b.data(), d_dt1b.data(), s1b, ctx.stream);
      auto finish_ss_cross = [&](std::size_t o_s, std::size_t v_s, std::size_t p_tot,
                                 const double* dt1, const double* anch_h, double* yp,
                                 const double* ul0) {
        if (p_tot == 0 || v_s == 0) return;
        const std::size_t vv_s = v_s * v_s, oo_s = o_s * o_s, ov_s = o_s * v_s;
        uhf_rm_gemm_batched_f64(bh, true, false, v_s, v_s, o_s, -1.0, dt1, 0, ul0,
                                static_cast<long long>(ov_s), 1.0, yp, static_cast<long long>(vv_s),
                                p_tot, "uhf_ss_delta -dt1T*UL0");
        uhf_rm_gemm_batched_f64(bh, true, false, v_s, v_s, o_s, 1.0, ul0,
                                static_cast<long long>(ov_s), dt1, 0, 1.0, yp,
                                static_cast<long long>(vv_s), p_tot, "uhf_ss_delta +UL0T*dt1");
        double* const g_tmp_f64 = d_arena.data();
        for (std::size_t p0 = 0; p0 < p_tot; p0 += plan.p_ss) {
          const std::size_t pblk = std::min(plan.p_ss, p_tot - p0);
          uhf_rm_gemm_f64(bh, false, false, pblk * o_s, v_s, o_s, 1.0, anch_h + p0 * oo_s, dt1, 0.0,
                          g_tmp_f64, "uhf_ss_delta H0*dt1");
          uhf_rm_gemm_batched_f64(bh, true, false, v_s, v_s, o_s, 1.0, dt1, 0, g_tmp_f64,
                                  static_cast<long long>(ov_s), 1.0, yp + p0 * vv_s,
                                  static_cast<long long>(vv_s), pblk, "uhf_ss_delta +dt1T*H0*dt1");
        }
      };
      finish_ss_cross(oa, va, paa, d_dt1a.data(), d_anch_h_aa.data(), d_h_y_aa_p.data(),
                      d_u_l_aa.data());
      finish_ss_cross(ob, vb, pbb, d_dt1b.data(), d_anch_h_bb.data(), d_h_y_bb_p.data(),
                      d_u_l_bb.data());
      if (pab > 0 && va > 0 && vb > 0) {
        const std::size_t oaob = oa * ob, oavb = oa * vb;
        uhf_rm_gemm_batched_f64(bh, true, false, va, vb, oa, -1.0, d_dt1a.data(), 0,
                                d_u_l_ab.data(), static_cast<long long>(oavb), 1.0, d_h_y_ab.data(),
                                static_cast<long long>(vab), pab, "uhf_ab_delta -dt1aT*UL0");
        uhf_rm_gemm_f64(bh, false, false, pab * va, vb, ob, -1.0, d_u_r_ab.data(), d_dt1b.data(),
                        1.0, d_h_y_ab.data(), "uhf_ab_delta -UR0*dt1b");
        double* const g_tmp_f64 = d_arena.data();
        for (std::size_t p0 = 0; p0 < pab; p0 += plan.p_ab) {
          const std::size_t pblk = std::min(plan.p_ab, pab - p0);
          uhf_rm_gemm_f64(bh, false, false, pblk * oa, vb, ob, 1.0, d_anch_h_ab.data() + p0 * oaob,
                          d_dt1b.data(), 0.0, g_tmp_f64, "uhf_ab_delta H0*dt1b");
          uhf_rm_gemm_batched_f64(bh, true, false, va, vb, oa, 1.0, d_dt1a.data(), 0, g_tmp_f64,
                                  static_cast<long long>(oavb), 1.0, d_h_y_ab.data() + p0 * vab,
                                  static_cast<long long>(vab), pblk, "uhf_ab_delta +dt1aT*H0*dt1b");
        }
      }
      hoist_state_valid = false;
    } else if (fp32_aux) {
      if (!f32_cache_ready) {
        d_f32_ba_ov.ensure_capacity(n_aux * s1a);
        d_f32_ba_vv.ensure_capacity(n_aux * vaa);
        d_f32_bb_ov.ensure_capacity(n_aux * s1b);
        d_f32_bb_vv.ensure_capacity(n_aux * vbb);
        d_f32_t1a.ensure_capacity(s1a);
        d_f32_t1b.ensure_capacity(s1b);
        d_f32_t2aa.ensure_capacity(s2aa);
        d_f32_t2ab.ensure_capacity(s2ab);
        d_f32_t2bb.ensure_capacity(s2bb);
        d_f32_tau_aa_p.ensure_capacity(paa * vaa);
        d_f32_tau_bb_p.ensure_capacity(pbb * vbb);
        d_f32_tau_ab.ensure_capacity(pab * vab);
        launch_uhf_cast_f64_to_f32(d_ba_ov.data(), d_f32_ba_ov.data(), n_aux * s1a, ctx.stream);
        launch_uhf_cast_f64_to_f32(d_ba_vv.data(), d_f32_ba_vv.data(), n_aux * vaa, ctx.stream);
        launch_uhf_cast_f64_to_f32(d_bb_ov.data(), d_f32_bb_ov.data(), n_aux * s1b, ctx.stream);
        launch_uhf_cast_f64_to_f32(d_bb_vv.data(), d_f32_bb_vv.data(), n_aux * vbb, ctx.stream);
        f32_cache_ready = true;
      }
      d_f32_arena.ensure_capacity(plan.fp32_arena);
      launch_uhf_cast_f64_to_f32(d_t1a.data(), d_f32_t1a.data(), s1a, ctx.stream);
      launch_uhf_cast_f64_to_f32(d_t1b.data(), d_f32_t1b.data(), s1b, ctx.stream);
      launch_uhf_cast_f64_to_f32(d_t2aa.data(), d_f32_t2aa.data(), s2aa, ctx.stream);
      launch_uhf_cast_f64_to_f32(d_t2ab.data(), d_f32_t2ab.data(), s2ab, ctx.stream);
      launch_uhf_cast_f64_to_f32(d_t2bb.data(), d_f32_t2bb.data(), s2bb, ctx.stream);
      if (paa * vaa > 0) {
        k_uhf_pack_tau_ss_strict<float>
            <<<static_cast<unsigned>((paa * vaa + kThreads - 1) / kThreads), kThreads, 0,
               ctx.stream>>>(d_t1a.data(), d_t2aa.data(), d_f32_tau_aa_p.data(), paa, oa, va);
      }
      if (pbb * vbb > 0) {
        k_uhf_pack_tau_ss_strict<float>
            <<<static_cast<unsigned>((pbb * vbb + kThreads - 1) / kThreads), kThreads, 0,
               ctx.stream>>>(d_t1b.data(), d_t2bb.data(), d_f32_tau_bb_p.data(), pbb, ob, vb);
      }
      if (pab * vab > 0) {
        k_uhf_pack_tau_ab<float><<<static_cast<unsigned>((pab * vab + kThreads - 1) / kThreads),
                                   kThreads, 0, ctx.stream>>>(
            d_t1a.data(), d_t1b.data(), d_t2ab.data(), d_f32_tau_ab.data(), oa, ob, va, vb);
      }

      // 3a. Hoisted Q-tiled auxiliary cuts in FP32 -> FP64 accumulators (zero O(Q O^2 V^3))
      for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_aux) {
        const std::size_t qblk = std::min(plan.q_aux, n_aux - q0);
        hoist_f32::df_uccsd_hoist_aux_tiled_fp32_Inputs ain{};
        ain.ba_ov = d_f32_ba_ov.data() + q0 * s1a;
        ain.ba_vv = d_f32_ba_vv.data() + q0 * vaa;
        ain.bb_ov = d_f32_bb_ov.data() + q0 * s1b;
        ain.bb_vv = d_f32_bb_vv.data() + q0 * vbb;
        ain.t1a = d_f32_t1a.data();
        ain.t1b = d_f32_t1b.data();
        ain.t2aa = d_f32_t2aa.data();
        ain.t2ab = d_f32_t2ab.data();
        ain.t2bb = d_f32_t2bb.data();
        const auto aout = hoist_f32::run_df_uccsd_hoist_aux_tiled_fp32_cuda(
            oa, ob, va, vb, qblk, ain, d_f32_arena.data(), d_f32_arena.size(), bh, ctx.stream,
            ctx.d_nonfinite.data());
        work_acc += hoist_f32::df_uccsd_hoist_aux_tiled_fp32_contraction_work(oa, ob, va, vb, qblk);
        launch_uhf_accum_f32_to_f64(d_h_fvv_a.data(), aout.fvv_a, vaa, ctx.stream);
        launch_uhf_accum_f32_to_f64(d_h_fvv_b.data(), aout.fvv_b, vbb, ctx.stream);
        launch_uhf_accum_f32_to_f64(d_r1a.data(), aout.r1a_ovvv, s1a, ctx.stream);
        launch_uhf_accum_f32_to_f64(d_r1b.data(), aout.r1b_ovvv, s1b, ctx.stream);
        launch_uhf_accum_f32_to_f64(d_r2aa.data(), aout.r2aa_lin_wc, s2aa, ctx.stream);
        launch_uhf_accum_f32_to_f64(d_r2ab.data(), aout.r2ab_lin_wc, s2ab, ctx.stream);
        launch_uhf_accum_f32_to_f64(d_r2bb.data(), aout.r2bb_lin_wc, s2bb, ctx.stream);
        launch_uhf_accum_f32_to_f64(d_h_wex_aa.data(), aout.wex_aa, s2aa, ctx.stream);
        launch_uhf_accum_f32_to_f64(d_h_wex_bb.data(), aout.wex_bb, s2bb, ctx.stream);
        launch_uhf_accum_f32_to_f64(d_h_wex_ba_b.data(), aout.wex_ba_b, ob * ob * vaa, ctx.stream);
        launch_uhf_accum_f32_to_f64(d_h_wex_ab_a.data(), aout.wex_ab_a, oa * oa * vbb, ctx.stream);
      }
      // 3b. Zero-transpose batched FP32 symmetric ss & ab ladders -> FP64 accumulators
      auto run_ss_f32 = [&](bool is_alpha, std::size_t o_s, std::size_t v_s, std::size_t p_tot,
                            const float* bov, const float* bvv, const float* t1, const float* tau_p,
                            double* yp, double* hp) {
        if (p_tot == 0 || v_s == 0) return;
        const std::size_t vv_s = v_s * v_s, oo_s = o_s * o_s, ov_s = o_s * v_s;
        if (ensure_uhf_vvvv_ss_f32(is_alpha, bvv)) {
          const float* w_asym = is_alpha ? d_f32_vvvv_aa_asym.data() : d_f32_vvvv_bb_asym.data();
          contract_uhf_vvvv_ss_f32_to_f64(w_asym, tau_p, yp, p_tot, v_s, /*accum=*/false,
                                          /*transpose_w=*/true);
          accum_uhf_ss_cross_and_hp_f32(o_s, v_s, p_tot, tau_p, t1, bov, bvv, yp, hp, plan.p_ss);
          work_acc += ss_f32::df_uccsd_ladder_ss_tile_fp32_contraction_work(p_tot, o_s, v_s, n_aux);
          return;
        }
        if (plan.generated_primal) {
          for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ss) {
            const std::size_t qblk = std::min(plan.q_ss, n_aux - q0);
            for (std::size_t p0 = 0; p0 < p_tot; p0 += plan.p_ss) {
              const std::size_t pblk = std::min(plan.p_ss, p_tot - p0);
              ss_f32::df_uccsd_ladder_ss_tile_fp32_Inputs lin{};
              lin.bov = bov + q0 * ov_s;
              lin.bvv = bvv + q0 * vv_s;
              lin.t1 = t1;
              lin.tau_p = tau_p + p0 * vv_s;
              const auto lout = ss_f32::run_df_uccsd_ladder_ss_tile_fp32_cuda(
                  pblk, o_s, v_s, qblk, lin, d_f32_arena.data(), d_f32_arena.size(),
                  ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
              work_acc +=
                  ss_f32::df_uccsd_ladder_ss_tile_fp32_contraction_work(pblk, o_s, v_s, qblk);
              launch_uhf_accum_f32_to_f64(yp + p0 * vv_s, lout.y_p, pblk * vv_s, ctx.stream);
              launch_uhf_accum_f32_to_f64(hp + p0 * oo_s, lout.h_p, pblk * oo_s, ctx.stream);
            }
          }
          return;
        }
        const std::size_t p_max = std::min(plan.p_ss, p_tot);
        float* const m_eff = d_f32_arena.data();
        float* const z_buf = m_eff + plan.q_ss * vv_s;
        float* const g_buf = z_buf + p_max * vv_s;
        float* const yp_tile = g_buf + p_max * ov_s;
        float* const hp_tile = yp_tile + p_max * vv_s;
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ss) {
          const std::size_t qblk = std::min(plan.q_ss, n_aux - q0);
          check_cuda(cudaMemcpyAsync(m_eff, bvv + q0 * vv_s, qblk * vv_s * sizeof(float),
                                     cudaMemcpyDeviceToDevice, ctx.stream),
                     "copy ss m_eff_f32");
          uhf_rm_gemm_batched_f32(bh, true, false, v_s, v_s, o_s, -1.0f, t1, 0, bov + q0 * ov_s,
                                  static_cast<long long>(ov_s), 1.0f, m_eff,
                                  static_cast<long long>(vv_s), qblk, "uhf_ss_f32 m_eff");
          for (std::size_t p0 = 0; p0 < p_tot; p0 += plan.p_ss) {
            const std::size_t pblk = std::min(plan.p_ss, p_tot - p0);
            check_cuda(cudaMemsetAsync(yp_tile, 0, pblk * vv_s * sizeof(float), ctx.stream),
                       "zero ss yp_f32");
            check_cuda(cudaMemsetAsync(hp_tile, 0, pblk * oo_s * sizeof(float), ctx.stream),
                       "zero ss hp_f32");
            const float* const tp = tau_p + p0 * vv_s;
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const float* const mq = m_eff + qi * vv_s;
              const float* const bov_q = bov + (q0 + qi) * ov_s;
              uhf_rm_gemm_f32(bh, false, true, pblk * v_s, v_s, v_s, 1.0f, tp, mq, 0.0f, z_buf,
                              "uhf_ss_f32 Z");
              uhf_rm_gemm_batched_f32(bh, false, false, v_s, v_s, v_s, 1.0f, mq, 0, z_buf,
                                      static_cast<long long>(vv_s), 1.0f, yp_tile,
                                      static_cast<long long>(vv_s), pblk, "uhf_ss_f32 Y");
              uhf_rm_gemm_batched_f32(bh, false, false, o_s, v_s, v_s, 1.0f, bov_q, 0, tp,
                                      static_cast<long long>(vv_s), 0.0f, g_buf,
                                      static_cast<long long>(ov_s), pblk, "uhf_ss_f32 G");
              uhf_rm_gemm_f32(bh, false, true, pblk * o_s, o_s, v_s, 1.0f, g_buf, bov_q, 1.0f,
                              hp_tile, "uhf_ss_f32 H");
            }
            launch_uhf_accum_f32_to_f64(yp + p0 * vv_s, yp_tile, pblk * vv_s, ctx.stream);
            launch_uhf_accum_f32_to_f64(hp + p0 * oo_s, hp_tile, pblk * oo_s, ctx.stream);
            work_acc += ss_f32::df_uccsd_ladder_ss_tile_fp32_contraction_work(pblk, o_s, v_s, qblk);
          }
        }
      };
      run_ss_f32(true, oa, va, paa, d_f32_ba_ov.data(), d_f32_ba_vv.data(), d_f32_t1a.data(),
                 d_f32_tau_aa_p.data(), d_h_y_aa_p.data(), d_h_h_aa_p.data());
      run_ss_f32(false, ob, vb, pbb, d_f32_bb_ov.data(), d_f32_bb_vv.data(), d_f32_t1b.data(),
                 d_f32_tau_bb_p.data(), d_h_y_bb_p.data(), d_h_h_bb_p.data());
      if (pab > 0 && va > 0 && vb > 0 &&
          ensure_uhf_vvvv_ab_f32(d_f32_ba_vv.data(), d_f32_bb_vv.data())) {
        contract_uhf_vvvv_ab_f32_to_f64(d_f32_tau_ab.data(), d_h_y_ab.data(), pab, /*accum=*/false,
                                        /*transpose_w=*/true);
        accum_uhf_ab_cross_and_hp_f32(d_f32_tau_ab.data(), d_f32_t1a.data(), d_f32_t1b.data(),
                                      d_f32_ba_ov.data(), d_f32_ba_vv.data(), d_f32_bb_ov.data(),
                                      d_f32_bb_vv.data(), d_h_y_ab.data(), d_h_h_ab.data(),
                                      plan.p_ab);
        work_acc +=
            ab_f32::df_uccsd_ladder_ab_tile_fp32_contraction_work(pab, oa, ob, va, vb, n_aux);
      } else if (pab > 0 && va > 0 && vb > 0 && plan.generated_primal) {
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ab) {
          const std::size_t qblk = std::min(plan.q_ab, n_aux - q0);
          for (std::size_t p0 = 0; p0 < pab; p0 += plan.p_ab) {
            const std::size_t pblk = std::min(plan.p_ab, pab - p0);
            ab_f32::df_uccsd_ladder_ab_tile_fp32_Inputs lin{};
            lin.ba_ov = d_f32_ba_ov.data() + q0 * s1a;
            lin.ba_vv = d_f32_ba_vv.data() + q0 * vaa;
            lin.bb_ov = d_f32_bb_ov.data() + q0 * s1b;
            lin.bb_vv = d_f32_bb_vv.data() + q0 * vbb;
            lin.t1a = d_f32_t1a.data();
            lin.t1b = d_f32_t1b.data();
            lin.tau_p = d_f32_tau_ab.data() + p0 * vab;
            const auto lout = ab_f32::run_df_uccsd_ladder_ab_tile_fp32_cuda(
                pblk, oa, ob, va, vb, qblk, lin, d_f32_arena.data(), d_f32_arena.size(),
                ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
            work_acc +=
                ab_f32::df_uccsd_ladder_ab_tile_fp32_contraction_work(pblk, oa, ob, va, vb, qblk);
            launch_uhf_accum_f32_to_f64(d_h_y_ab.data() + p0 * vab, lout.y_p, pblk * vab,
                                        ctx.stream);
            launch_uhf_accum_f32_to_f64(d_h_h_ab.data() + p0 * oa * ob, lout.h_p, pblk * oa * ob,
                                        ctx.stream);
          }
        }
      } else if (pab > 0 && va > 0 && vb > 0) {
        const std::size_t oaob = oa * ob, oavb = oa * vb;
        const std::size_t p_max = std::min(plan.p_ab, pab);
        float* const ma = d_f32_arena.data();
        float* const mb = ma + plan.q_ab * vaa;
        float* const z_buf = mb + plan.q_ab * vbb;
        float* const g_buf = z_buf + p_max * vab;
        float* const yp_tile = g_buf + p_max * oavb;
        float* const hp_tile = yp_tile + p_max * vab;
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ab) {
          const std::size_t qblk = std::min(plan.q_ab, n_aux - q0);
          check_cuda(cudaMemcpyAsync(ma, d_f32_ba_vv.data() + q0 * vaa, qblk * vaa * sizeof(float),
                                     cudaMemcpyDeviceToDevice, ctx.stream),
                     "copy ab ma_f32");
          check_cuda(cudaMemcpyAsync(mb, d_f32_bb_vv.data() + q0 * vbb, qblk * vbb * sizeof(float),
                                     cudaMemcpyDeviceToDevice, ctx.stream),
                     "copy ab mb_f32");
          uhf_rm_gemm_batched_f32(bh, true, false, va, va, oa, -1.0f, d_f32_t1a.data(), 0,
                                  d_f32_ba_ov.data() + q0 * s1a, static_cast<long long>(s1a), 1.0f,
                                  ma, static_cast<long long>(vaa), qblk, "uhf_ab_f32 ma");
          uhf_rm_gemm_batched_f32(bh, true, false, vb, vb, ob, -1.0f, d_f32_t1b.data(), 0,
                                  d_f32_bb_ov.data() + q0 * s1b, static_cast<long long>(s1b), 1.0f,
                                  mb, static_cast<long long>(vbb), qblk, "uhf_ab_f32 mb");
          for (std::size_t p0 = 0; p0 < pab; p0 += plan.p_ab) {
            const std::size_t pblk = std::min(plan.p_ab, pab - p0);
            check_cuda(cudaMemsetAsync(yp_tile, 0, pblk * vab * sizeof(float), ctx.stream),
                       "zero ab yp_f32");
            check_cuda(cudaMemsetAsync(hp_tile, 0, pblk * oaob * sizeof(float), ctx.stream),
                       "zero ab hp_f32");
            const float* const tp = d_f32_tau_ab.data() + p0 * vab;
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const float* const maq = ma + qi * vaa;
              const float* const mbq = mb + qi * vbb;
              const float* const ba_q = d_f32_ba_ov.data() + (q0 + qi) * s1a;
              const float* const bb_q = d_f32_bb_ov.data() + (q0 + qi) * s1b;
              uhf_rm_gemm_f32(bh, false, true, pblk * va, vb, vb, 1.0f, tp, mbq, 0.0f, z_buf,
                              "uhf_ab_f32 Z");
              uhf_rm_gemm_batched_f32(bh, false, false, va, vb, va, 1.0f, maq, 0, z_buf,
                                      static_cast<long long>(vab), 1.0f, yp_tile,
                                      static_cast<long long>(vab), pblk, "uhf_ab_f32 Y");
              uhf_rm_gemm_batched_f32(bh, false, false, oa, vb, va, 1.0f, ba_q, 0, tp,
                                      static_cast<long long>(vab), 0.0f, g_buf,
                                      static_cast<long long>(oavb), pblk, "uhf_ab_f32 G");
              uhf_rm_gemm_f32(bh, false, true, pblk * oa, ob, vb, 1.0f, g_buf, bb_q, 1.0f, hp_tile,
                              "uhf_ab_f32 H");
            }
            launch_uhf_accum_f32_to_f64(d_h_y_ab.data() + p0 * vab, yp_tile, pblk * vab,
                                        ctx.stream);
            launch_uhf_accum_f32_to_f64(d_h_h_ab.data() + p0 * oaob, hp_tile, pblk * oaob,
                                        ctx.stream);
            work_acc +=
                ab_f32::df_uccsd_ladder_ab_tile_fp32_contraction_work(pblk, oa, ob, va, vb, qblk);
          }
        }
      }
      hoist_state_valid = false;
    } else {
      d_h_tau_aa_p.ensure_capacity(paa * vaa);
      d_h_tau_bb_p.ensure_capacity(pbb * vbb);
      d_h_tau_ab.ensure_capacity(pab * vab);
      if (paa * vaa > 0) {
        k_uhf_pack_tau_ss_strict<double>
            <<<static_cast<unsigned>((paa * vaa + kThreads - 1) / kThreads), kThreads, 0,
               ctx.stream>>>(d_t1a.data(), d_t2aa.data(), d_h_tau_aa_p.data(), paa, oa, va);
      }
      if (pbb * vbb > 0) {
        k_uhf_pack_tau_ss_strict<double>
            <<<static_cast<unsigned>((pbb * vbb + kThreads - 1) / kThreads), kThreads, 0,
               ctx.stream>>>(d_t1b.data(), d_t2bb.data(), d_h_tau_bb_p.data(), pbb, ob, vb);
      }
      if (pab * vab > 0) {
        k_uhf_pack_tau_ab<double><<<static_cast<unsigned>((pab * vab + kThreads - 1) / kThreads),
                                    kThreads, 0, ctx.stream>>>(
            d_t1a.data(), d_t1b.data(), d_t2ab.data(), d_h_tau_ab.data(), oa, ob, va, vb);
      }

      // 3a. Hoisted Q-tiled auxiliary cuts in FP64 (zero O(Q O^2 V^3))
      for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_aux) {
        const std::size_t qblk = std::min(plan.q_aux, n_aux - q0);
        hoist_aot::df_uccsd_hoist_aux_tiled_Inputs ain{};
        ain.ba_ov = d_ba_ov.data() + q0 * s1a;
        ain.ba_vv = d_ba_vv.data() + q0 * vaa;
        ain.bb_ov = d_bb_ov.data() + q0 * s1b;
        ain.bb_vv = d_bb_vv.data() + q0 * vbb;
        ain.t1a = d_t1a.data();
        ain.t1b = d_t1b.data();
        ain.t2aa = d_t2aa.data();
        ain.t2ab = d_t2ab.data();
        ain.t2bb = d_t2bb.data();
        const auto aout = hoist_aot::run_df_uccsd_hoist_aux_tiled_cuda(
            oa, ob, va, vb, qblk, ain, d_arena.data(), d_arena.size(), bh, ctx.stream,
            ctx.d_nonfinite.data());
        work_acc += hoist_aot::df_uccsd_hoist_aux_tiled_contraction_work(oa, ob, va, vb, qblk);
        launch_axpy(d_h_fvv_a.data(), aout.fvv_a, vaa, ctx.stream);
        launch_axpy(d_h_fvv_b.data(), aout.fvv_b, vbb, ctx.stream);
        launch_axpy(d_r1a.data(), aout.r1a_ovvv, s1a, ctx.stream);
        launch_axpy(d_r1b.data(), aout.r1b_ovvv, s1b, ctx.stream);
        launch_axpy(d_r2aa.data(), aout.r2aa_lin_wc, s2aa, ctx.stream);
        launch_axpy(d_r2ab.data(), aout.r2ab_lin_wc, s2ab, ctx.stream);
        launch_axpy(d_r2bb.data(), aout.r2bb_lin_wc, s2bb, ctx.stream);
        launch_axpy(d_h_wex_aa.data(), aout.wex_aa, s2aa, ctx.stream);
        launch_axpy(d_h_wex_bb.data(), aout.wex_bb, s2bb, ctx.stream);
        launch_axpy(d_h_wex_ba_b.data(), aout.wex_ba_b, ob * ob * vaa, ctx.stream);
        launch_axpy(d_h_wex_ab_a.data(), aout.wex_ab_a, oa * oa * vbb, ctx.stream);
      }
      // Check anchor eligibility before FP64 ladder so U_{L,0}/U_{R,0} can be fused directly
      // into the FP64 anchor pass (reusing m_eff and g_buf in cache with zero second Q pass).
      bool can_save_anchor = !plan.generated_primal && std::max(va, vb) >= 32 && n_aux >= 48;
      const std::size_t ulr_elems = paa * oa * va + pbb * ob * vb + pab * (oa * vb + va * ob);
      if (can_save_anchor && device_memory_budget_bytes > 0) {
        const std::size_t cuts_e = vaa + vbb + s2aa + s2bb + ob * ob * vaa + oa * oa * vbb;
        const std::size_t lad_e =
            2 * (paa * vaa + pbb * vbb + pab * vab) + paa * oa * oa + pbb * ob * ob + pab * oa * ob;
        const std::size_t amp_e = s1a + s1b + s2aa + s2ab + s2bb;
        const std::size_t anch_e = s1a + s1b + lad_e + ulr_elems;
        const std::size_t f32_b_bytes =
            (d_f32_ba_ov.size() + d_f32_ba_vv.size() + d_f32_bb_ov.size() + d_f32_bb_vv.size()) *
            sizeof(float);
        const std::size_t tot_b =
            resident_integral_bytes() +
            (cuts_e + lad_e + 2 * amp_e + plan.fp64_arena + anch_e) * sizeof(double) + f32_b_bytes;
        can_save_anchor = (tot_b <= device_memory_budget_bytes);
      }
      const bool fuse_anchor_ulr = can_save_anchor && (ob <= vb);
      if (fuse_anchor_ulr) {
        auto prep_zero = [&](CcDeviceBuffer<double>& buf, std::size_t n, const char* tag) {
          buf.ensure_capacity(n);
          if (n > 0) {
            check_cuda(cudaMemsetAsync(buf.data(), 0, n * sizeof(double), ctx.stream), tag);
          }
        };
        prep_zero(d_u_l_aa, paa * oa * va, "zero fused ul_aa");
        prep_zero(d_u_l_bb, pbb * ob * vb, "zero fused ul_bb");
        prep_zero(d_u_l_ab, pab * oa * vb, "zero fused ul_ab");
        prep_zero(d_u_r_ab, pab * va * ob, "zero fused ur_ab");
      }

      // 3b. Zero-transpose batched FP64 symmetric ss & ab ladders
      auto run_ss_f64 = [&](std::size_t o_s, std::size_t v_s, std::size_t p_tot, const double* bov,
                            const double* bvv, const double* t1, const double* tau_p, double* yp,
                            double* hp, double* ul_out) {
        if (p_tot == 0 || v_s == 0) return;
        const std::size_t vv_s = v_s * v_s, oo_s = o_s * o_s, ov_s = o_s * v_s;
        if (plan.generated_primal) {
          for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ss) {
            const std::size_t qblk = std::min(plan.q_ss, n_aux - q0);
            for (std::size_t p0 = 0; p0 < p_tot; p0 += plan.p_ss) {
              const std::size_t pblk = std::min(plan.p_ss, p_tot - p0);
              ss_aot::df_uccsd_ladder_ss_tile_Inputs lin{};
              lin.bov = bov + q0 * ov_s;
              lin.bvv = bvv + q0 * vv_s;
              lin.t1 = t1;
              lin.tau_p = tau_p + p0 * vv_s;
              const auto lout = ss_aot::run_df_uccsd_ladder_ss_tile_cuda(
                  pblk, o_s, v_s, qblk, lin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
                  ctx.stream, ctx.d_nonfinite.data());
              work_acc += ss_aot::df_uccsd_ladder_ss_tile_contraction_work(pblk, o_s, v_s, qblk);
              launch_axpy(yp + p0 * vv_s, lout.y_p, pblk * vv_s, ctx.stream);
              launch_axpy(hp + p0 * oo_s, lout.h_p, pblk * oo_s, ctx.stream);
            }
          }
          return;
        }
        const std::size_t p_max = std::min(plan.p_ss, p_tot);
        double* const m_eff = d_arena.data();
        double* const z_buf = m_eff + plan.q_ss * vv_s;
        double* const g_buf = z_buf + p_max * vv_s;
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ss) {
          const std::size_t qblk = std::min(plan.q_ss, n_aux - q0);
          check_cuda(cudaMemcpyAsync(m_eff, bvv + q0 * vv_s, qblk * vv_s * sizeof(double),
                                     cudaMemcpyDeviceToDevice, ctx.stream),
                     "copy ss m_eff_f64");
          uhf_rm_gemm_batched_f64(bh, true, false, v_s, v_s, o_s, -1.0, t1, 0, bov + q0 * ov_s,
                                  static_cast<long long>(ov_s), 1.0, m_eff,
                                  static_cast<long long>(vv_s), qblk, "uhf_ss_f64 m_eff");
          for (std::size_t p0 = 0; p0 < p_tot; p0 += plan.p_ss) {
            const std::size_t pblk = std::min(plan.p_ss, p_tot - p0);
            const double* const tp = tau_p + p0 * vv_s;
            double* const yp_sl = yp + p0 * vv_s;
            double* const hp_sl = hp + p0 * oo_s;
            double* const ul_sl = ul_out ? (ul_out + p0 * ov_s) : nullptr;
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const double* const mq = m_eff + qi * vv_s;
              const double* const bov_q = bov + (q0 + qi) * ov_s;
              uhf_rm_gemm_f64(bh, false, true, pblk * v_s, v_s, v_s, 1.0, tp, mq, 0.0, z_buf,
                              "uhf_ss_f64 Z");
              uhf_rm_gemm_batched_f64(bh, false, false, v_s, v_s, v_s, 1.0, mq, 0, z_buf,
                                      static_cast<long long>(vv_s), 1.0, yp_sl,
                                      static_cast<long long>(vv_s), pblk, "uhf_ss_f64 Y");
              uhf_rm_gemm_batched_f64(bh, false, false, o_s, v_s, v_s, 1.0, bov_q, 0, tp,
                                      static_cast<long long>(vv_s), 0.0, g_buf,
                                      static_cast<long long>(ov_s), pblk, "uhf_ss_f64 G");
              uhf_rm_gemm_f64(bh, false, true, pblk * o_s, o_s, v_s, 1.0, g_buf, bov_q, 1.0, hp_sl,
                              "uhf_ss_f64 H");
              if (ul_sl != nullptr) {
                uhf_rm_gemm_f64(bh, false, true, pblk * o_s, v_s, v_s, 1.0, g_buf, mq, 1.0, ul_sl,
                                "uhf_ss_f64 UL0");
              }
            }
            work_acc += ss_aot::df_uccsd_ladder_ss_tile_contraction_work(pblk, o_s, v_s, qblk);
          }
        }
      };
      run_ss_f64(oa, va, paa, d_ba_ov.data(), d_ba_vv.data(), d_t1a.data(), d_h_tau_aa_p.data(),
                 d_h_y_aa_p.data(), d_h_h_aa_p.data(), fuse_anchor_ulr ? d_u_l_aa.data() : nullptr);
      run_ss_f64(ob, vb, pbb, d_bb_ov.data(), d_bb_vv.data(), d_t1b.data(), d_h_tau_bb_p.data(),
                 d_h_y_bb_p.data(), d_h_h_bb_p.data(), fuse_anchor_ulr ? d_u_l_bb.data() : nullptr);
      if (pab > 0 && va > 0 && vb > 0 && plan.generated_primal) {
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ab) {
          const std::size_t qblk = std::min(plan.q_ab, n_aux - q0);
          for (std::size_t p0 = 0; p0 < pab; p0 += plan.p_ab) {
            const std::size_t pblk = std::min(plan.p_ab, pab - p0);
            ab_aot::df_uccsd_ladder_ab_tile_Inputs lin{};
            lin.ba_ov = d_ba_ov.data() + q0 * s1a;
            lin.ba_vv = d_ba_vv.data() + q0 * vaa;
            lin.bb_ov = d_bb_ov.data() + q0 * s1b;
            lin.bb_vv = d_bb_vv.data() + q0 * vbb;
            lin.t1a = d_t1a.data();
            lin.t1b = d_t1b.data();
            lin.tau_p = d_h_tau_ab.data() + p0 * vab;
            const auto lout = ab_aot::run_df_uccsd_ladder_ab_tile_cuda(
                pblk, oa, ob, va, vb, qblk, lin, d_arena.data(), d_arena.size(),
                ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
            work_acc +=
                ab_aot::df_uccsd_ladder_ab_tile_contraction_work(pblk, oa, ob, va, vb, qblk);
            launch_axpy(d_h_y_ab.data() + p0 * vab, lout.y_p, pblk * vab, ctx.stream);
            launch_axpy(d_h_h_ab.data() + p0 * oa * ob, lout.h_p, pblk * oa * ob, ctx.stream);
          }
        }
      } else if (pab > 0 && va > 0 && vb > 0) {
        const std::size_t oaob = oa * ob, oavb = oa * vb, vaob = va * ob;
        const std::size_t p_max = std::min(plan.p_ab, pab);
        double* const ma = d_arena.data();
        double* const mb = ma + plan.q_ab * vaa;
        double* const z_buf = mb + plan.q_ab * vbb;
        double* const g_buf = z_buf + p_max * vab;
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ab) {
          const std::size_t qblk = std::min(plan.q_ab, n_aux - q0);
          check_cuda(cudaMemcpyAsync(ma, d_ba_vv.data() + q0 * vaa, qblk * vaa * sizeof(double),
                                     cudaMemcpyDeviceToDevice, ctx.stream),
                     "copy ab ma_f64");
          check_cuda(cudaMemcpyAsync(mb, d_bb_vv.data() + q0 * vbb, qblk * vbb * sizeof(double),
                                     cudaMemcpyDeviceToDevice, ctx.stream),
                     "copy ab mb_f64");
          uhf_rm_gemm_batched_f64(bh, true, false, va, va, oa, -1.0, d_t1a.data(), 0,
                                  d_ba_ov.data() + q0 * s1a, static_cast<long long>(s1a), 1.0, ma,
                                  static_cast<long long>(vaa), qblk, "uhf_ab_f64 ma");
          uhf_rm_gemm_batched_f64(bh, true, false, vb, vb, ob, -1.0, d_t1b.data(), 0,
                                  d_bb_ov.data() + q0 * s1b, static_cast<long long>(s1b), 1.0, mb,
                                  static_cast<long long>(vbb), qblk, "uhf_ab_f64 mb");
          for (std::size_t p0 = 0; p0 < pab; p0 += plan.p_ab) {
            const std::size_t pblk = std::min(plan.p_ab, pab - p0);
            const double* const tp = d_h_tau_ab.data() + p0 * vab;
            double* const yp_sl = d_h_y_ab.data() + p0 * vab;
            double* const hp_sl = d_h_h_ab.data() + p0 * oaob;
            double* const ul_sl = fuse_anchor_ulr ? (d_u_l_ab.data() + p0 * oavb) : nullptr;
            double* const ur_sl = fuse_anchor_ulr ? (d_u_r_ab.data() + p0 * vaob) : nullptr;
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const double* const maq = ma + qi * vaa;
              const double* const mbq = mb + qi * vbb;
              const double* const ba_q = d_ba_ov.data() + (q0 + qi) * s1a;
              const double* const bb_q = d_bb_ov.data() + (q0 + qi) * s1b;
              uhf_rm_gemm_f64(bh, false, true, pblk * va, vb, vb, 1.0, tp, mbq, 0.0, z_buf,
                              "uhf_ab_f64 Z");
              uhf_rm_gemm_batched_f64(bh, false, false, va, vb, va, 1.0, maq, 0, z_buf,
                                      static_cast<long long>(vab), 1.0, yp_sl,
                                      static_cast<long long>(vab), pblk, "uhf_ab_f64 Y");
              uhf_rm_gemm_batched_f64(bh, false, false, oa, vb, va, 1.0, ba_q, 0, tp,
                                      static_cast<long long>(vab), 0.0, g_buf,
                                      static_cast<long long>(oavb), pblk, "uhf_ab_f64 G");
              uhf_rm_gemm_f64(bh, false, true, pblk * oa, ob, vb, 1.0, g_buf, bb_q, 1.0, hp_sl,
                              "uhf_ab_f64 H");
              if (fuse_anchor_ulr) {
                uhf_rm_gemm_f64(bh, false, true, pblk * oa, vb, vb, 1.0, g_buf, mbq, 1.0, ul_sl,
                                "uhf_ab_f64 UL0");
                uhf_rm_gemm_f64(bh, false, true, pblk * va, ob, vb, 1.0, tp, bb_q, 0.0, z_buf,
                                "uhf_ab_f64 GR0");
                uhf_rm_gemm_batched_f64(bh, false, false, va, ob, va, 1.0, maq, 0, z_buf,
                                        static_cast<long long>(vaob), 1.0, ur_sl,
                                        static_cast<long long>(vaob), pblk, "uhf_ab_f64 UR0");
              }
            }
            work_acc +=
                ab_aot::df_uccsd_ladder_ab_tile_contraction_work(pblk, oa, ob, va, vb, qblk);
          }
        }
      }
      record_cached_state(t1a, t1b, t2aa, t2ab, t2bb);

      // Record exact FP64 anchor for subsequent FP32-delta refinement when budget permits.
      if (can_save_anchor) {
        auto copy_anch = [&](CcDeviceBuffer<double>& dst, const double* src, std::size_t n) {
          dst.ensure_capacity(n);
          if (n > 0) {
            check_cuda(cudaMemcpyAsync(dst.data(), src, n * sizeof(double),
                                       cudaMemcpyDeviceToDevice, ctx.stream),
                       "save uhf anchor");
          }
        };
        copy_anch(d_anch_t1a, d_t1a.data(), s1a);
        copy_anch(d_anch_t1b, d_t1b.data(), s1b);
        copy_anch(d_anch_tau_aa, d_h_tau_aa_p.data(), paa * vaa);
        copy_anch(d_anch_y_aa, d_h_y_aa_p.data(), paa * vaa);
        copy_anch(d_anch_h_aa, d_h_h_aa_p.data(), paa * oa * oa);
        copy_anch(d_anch_tau_bb, d_h_tau_bb_p.data(), pbb * vbb);
        copy_anch(d_anch_y_bb, d_h_y_bb_p.data(), pbb * vbb);
        copy_anch(d_anch_h_bb, d_h_h_bb_p.data(), pbb * ob * ob);
        copy_anch(d_anch_tau_ab, d_h_tau_ab.data(), pab * vab);
        copy_anch(d_anch_y_ab, d_h_y_ab.data(), pab * vab);
        copy_anch(d_anch_h_ab, d_h_h_ab.data(), pab * oa * ob);
        anchor_ready = true;
        anchor_delta_prep_ready = fuse_anchor_ulr;
      } else {
        anchor_ready = false;
        anchor_delta_prep_ready = false;
      }
    }

    // 4. Finalize hoisted core combine (fvv + wex) ONCE in FP64.
    {
      hoist_aot::df_uccsd_hoist_core_combine_Inputs hin{};
      hin.fvv_a = d_h_fvv_a.data();
      hin.fvv_b = d_h_fvv_b.data();
      hin.t1a = d_t1a.data();
      hin.t1b = d_t1b.data();
      hin.t2aa = d_t2aa.data();
      hin.t2ab = d_t2ab.data();
      hin.t2bb = d_t2bb.data();
      hin.wex_aa = d_h_wex_aa.data();
      hin.wex_ab_a = d_h_wex_ab_a.data();
      hin.wex_ba_b = d_h_wex_ba_b.data();
      hin.wex_bb = d_h_wex_bb.data();
      const auto hout = hoist_aot::run_df_uccsd_hoist_core_combine_cuda(
          oa, ob, va, vb, 1, hin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(), ctx.stream,
          ctx.d_nonfinite.data());
      work_acc += hoist_aot::df_uccsd_hoist_core_combine_contraction_work(oa, ob, va, vb, 1);
      launch_axpy(d_r1a.data(), hout.r1a, s1a, ctx.stream);
      launch_axpy(d_r1b.data(), hout.r1b, s1b, ctx.stream);
      launch_axpy(d_r2aa.data(), hout.r2aa, s2aa, ctx.stream);
      launch_axpy(d_r2ab.data(), hout.r2ab, s2ab, ctx.stream);
      launch_axpy(d_r2bb.data(), hout.r2bb, s2bb, ctx.stream);
    }

    // 5. Finalize ladder rank-O correction and unpack strict i<j -> full r2aa/r2bb + r2ab.
    auto finalize_ss = [&](std::size_t o_s, std::size_t v_s, std::size_t p_tot, const double* yp,
                           const double* hp, const double* t1, double* r2_full) {
      if (p_tot == 0 || v_s == 0) return;
      const std::size_t vv_s = v_s * v_s, oo_s = o_s * o_s;
      for (std::size_t p0 = 0; p0 < p_tot; p0 += plan.p_ss) {
        const std::size_t pblk = std::min(plan.p_ss, p_tot - p0);
        ss_aot::df_uccsd_ladder_ss_finalize_Inputs fin{};
        fin.h_p = hp + p0 * oo_s;
        fin.t1 = t1;
        fin.y_p = yp + p0 * vv_s;
        const auto fout = ss_aot::run_df_uccsd_ladder_ss_finalize_cuda(
            pblk, o_s, v_s, 1, fin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
            ctx.stream, ctx.d_nonfinite.data());
        work_acc += ss_aot::df_uccsd_ladder_ss_finalize_contraction_work(pblk, o_s, v_s, 1);
        k_uhf_unpack_r2_ss_strict_slice<<<static_cast<unsigned>((pblk * vv_s + kThreads - 1) /
                                                                kThreads),
                                          kThreads, 0, ctx.stream>>>(fout.r2_p, r2_full, p0, pblk,
                                                                     o_s, vv_s);
      }
    };
    finalize_ss(oa, va, paa, d_h_y_aa_p.data(), d_h_h_aa_p.data(), d_t1a.data(), d_r2aa.data());
    finalize_ss(ob, vb, pbb, d_h_y_bb_p.data(), d_h_h_bb_p.data(), d_t1b.data(), d_r2bb.data());
    if (pab > 0 && va > 0 && vb > 0) {
      for (std::size_t p0 = 0; p0 < pab; p0 += plan.p_ab) {
        const std::size_t pblk = std::min(plan.p_ab, pab - p0);
        ab_aot::df_uccsd_ladder_ab_finalize_Inputs fin{};
        fin.h_p = d_h_h_ab.data() + p0 * oa * ob;
        fin.t1a = d_t1a.data();
        fin.t1b = d_t1b.data();
        fin.y_p = d_h_y_ab.data() + p0 * vab;
        const auto fout = ab_aot::run_df_uccsd_ladder_ab_finalize_cuda(
            pblk, oa, ob, va, vb, 1, fin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
            ctx.stream, ctx.d_nonfinite.data());
        work_acc += ab_aot::df_uccsd_ladder_ab_finalize_contraction_work(pblk, oa, ob, va, vb, 1);
        launch_axpy(d_r2ab.data() + p0 * vab, fout.r2_p, pblk * vab, ctx.stream);
      }
    }

    r1a.assign(s1a, 0.0);
    r1b.assign(s1b, 0.0);
    r2aa.assign(s2aa, 0.0);
    r2ab.assign(s2ab, 0.0);
    r2bb.assign(s2bb, 0.0);
    download_into(r1a, d_r1a.data(), ctx.stream);
    download_into(r1b, d_r1b.data(), ctx.stream);
    download_into(r2aa, d_r2aa.data(), ctx.stream);
    download_into(r2ab, d_r2ab.data(), ctx.stream);
    download_into(r2bb, d_r2bb.data(), ctx.stream);
    ctx.sync_and_check_finite(delta_anchored
                                  ? "UhfCcsdCudaEngine::eval_residuals_fp32_delta_anchored"
                                  : (fp32_aux ? "UhfCcsdCudaEngine::eval_residuals_fp32_virtual"
                                              : "UhfCcsdCudaEngine::eval_residuals"));
    sync_guard.dismiss();
    entry_sync_guard.dismiss();
    e_conv_out = e_host[0];
  }

  void run_hoisted_vjp(std::span<const double> t1a, std::span<const double> t1b,
                       std::span<const double> t2aa, std::span<const double> t2ab,
                       std::span<const double> t2bb, double bar_energy,
                       std::span<const double> bar_r1a, std::span<const double> bar_r1b,
                       std::span<const double> bar_r2aa, std::span<const double> bar_r2ab,
                       std::span<const double> bar_r2bb, const HoistPlan& plan,
                       std::vector<double>& bar_t1a, std::vector<double>& bar_t1b,
                       std::vector<double>& bar_t2aa, std::vector<double>& bar_t2ab,
                       std::vector<double>& bar_t2bb, UccsdIntegralCotangentsView* bg,
                       std::size_t& work_acc, bool packed_ladder, bool need_amplitudes) {
    namespace core_aot = generativeqc::cc::df_uccsd_core_cuda_aot;
    namespace hoist_aot = generativeqc::cc::df_uccsd_core_cuda_aot::hoist;
    namespace ss_aot = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ss;
    namespace ab_aot = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ab;

    const std::size_t s1a = oa * va, s1b = ob * vb;
    const std::size_t vaa = va * va, vbb = vb * vb, vab = va * vb;
    const std::size_t s2aa = oa * oa * vaa, s2ab = oa * ob * vab, s2bb = ob * ob * vbb;
    const std::size_t paa = (oa >= 2) ? (oa * (oa - 1) / 2) : 0;
    const std::size_t pbb = (ob >= 2) ? (ob * (ob - 1) / 2) : 0;
    const std::size_t pab = oa * ob;
    const bool do_p = (bg != nullptr);
    constexpr unsigned int kThreads = 256;

    // Only the ordinary core contributes to the energy. Test the exact residual
    // seeds once for an energy derivative, never during a Lambda iteration.
    const auto zero = [](std::span<const double> seed) {
      return std::all_of(seed.begin(), seed.end(), [](double x) { return x == 0.0; });
    };
    const bool energy_only = do_p && bar_energy != 0.0 && zero(bar_r1a) && zero(bar_r1b) &&
                             zero(bar_r2aa) && zero(bar_r2ab) && zero(bar_r2bb);

    release_fp32_cache();
    StreamSyncOnUnwind entry_sync_guard(ctx.stream);
    upload_into(d_t1a, t1a, ctx.stream);
    upload_into(d_t1b, t1b, ctx.stream);
    upload_into(d_t2aa, t2aa, ctx.stream);
    upload_into(d_t2ab, t2ab, ctx.stream);
    upload_into(d_t2bb, t2bb, ctx.stream);
    upload_into(d_br1a, bar_r1a, ctx.stream);
    upload_into(d_br1b, bar_r1b, ctx.stream);
    upload_into(d_br2aa, bar_r2aa, ctx.stream);
    upload_into(d_br2ab, bar_r2ab, ctx.stream);
    upload_into(d_br2bb, bar_r2bb, ctx.stream);
    check_cuda(cudaMemcpy(d_bar_e.data(), &bar_energy, sizeof(double), cudaMemcpyHostToDevice),
               "cudaMemcpy bar_energy");
    d_arena.ensure_capacity(plan.fp64_arena);

    // Ensure cached (fvv, wex, h_p, tau_p) match current (t1, t2); zero V^3 recomputation if miss.
    if (!energy_only && !state_matches_cache(t1a, t1b, t2aa, t2ab, t2bb)) {
      ensure_hoist_buffers_and_zero_cuts();
      d_h_tau_aa_p.ensure_capacity(paa * vaa);
      d_h_tau_bb_p.ensure_capacity(pbb * vbb);
      d_h_tau_ab.ensure_capacity(pab * vab);
      if (paa * vaa > 0) {
        k_uhf_pack_tau_ss_strict<double>
            <<<static_cast<unsigned>((paa * vaa + kThreads - 1) / kThreads), kThreads, 0,
               ctx.stream>>>(d_t1a.data(), d_t2aa.data(), d_h_tau_aa_p.data(), paa, oa, va);
      }
      if (pbb * vbb > 0) {
        k_uhf_pack_tau_ss_strict<double>
            <<<static_cast<unsigned>((pbb * vbb + kThreads - 1) / kThreads), kThreads, 0,
               ctx.stream>>>(d_t1b.data(), d_t2bb.data(), d_h_tau_bb_p.data(), pbb, ob, vb);
      }
      if (pab * vab > 0) {
        k_uhf_pack_tau_ab<double><<<static_cast<unsigned>((pab * vab + kThreads - 1) / kThreads),
                                    kThreads, 0, ctx.stream>>>(
            d_t1a.data(), d_t1b.data(), d_t2ab.data(), d_h_tau_ab.data(), oa, ob, va, vb);
      }
      for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_aux) {
        const std::size_t qblk = std::min(plan.q_aux, n_aux - q0);
        hoist_aot::df_uccsd_hoist_aux_tiled_Inputs ain{};
        ain.ba_ov = d_ba_ov.data() + q0 * s1a;
        ain.ba_vv = d_ba_vv.data() + q0 * vaa;
        ain.bb_ov = d_bb_ov.data() + q0 * s1b;
        ain.bb_vv = d_bb_vv.data() + q0 * vbb;
        ain.t1a = d_t1a.data();
        ain.t1b = d_t1b.data();
        ain.t2aa = d_t2aa.data();
        ain.t2ab = d_t2ab.data();
        ain.t2bb = d_t2bb.data();
        const auto aout = hoist_aot::run_df_uccsd_hoist_aux_tiled_cuda(
            oa, ob, va, vb, qblk, ain, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
            ctx.stream, ctx.d_nonfinite.data());
        launch_axpy(d_h_fvv_a.data(), aout.fvv_a, vaa, ctx.stream);
        launch_axpy(d_h_fvv_b.data(), aout.fvv_b, vbb, ctx.stream);
        launch_axpy(d_h_wex_aa.data(), aout.wex_aa, s2aa, ctx.stream);
        launch_axpy(d_h_wex_bb.data(), aout.wex_bb, s2bb, ctx.stream);
        launch_axpy(d_h_wex_ba_b.data(), aout.wex_ba_b, ob * ob * vaa, ctx.stream);
        launch_axpy(d_h_wex_ab_a.data(), aout.wex_ab_a, oa * oa * vbb, ctx.stream);
      }
      cublasHandle_t bh_hp = ctx.blas_ctx.handle();
      auto build_hp_ss = [&](std::size_t o_s, std::size_t v_s, std::size_t p_tot, const double* bov,
                             const double* tau_p, double* hp) {
        if (p_tot == 0 || v_s == 0) return;
        const std::size_t vv_s = v_s * v_s, oo_s = o_s * o_s, ov_s = o_s * v_s;
        double* const g_buf = d_arena.data();
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ss) {
          const std::size_t qblk = std::min(plan.q_ss, n_aux - q0);
          for (std::size_t p0 = 0; p0 < p_tot; p0 += plan.p_ss) {
            const std::size_t pblk = std::min(plan.p_ss, p_tot - p0);
            const double* const tp = tau_p + p0 * vv_s;
            double* const hp_sl = hp + p0 * oo_s;
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const double* const bov_q = bov + (q0 + qi) * ov_s;
              uhf_rm_gemm_batched_f64(bh_hp, false, false, o_s, v_s, v_s, 1.0, bov_q, 0, tp,
                                      static_cast<long long>(vv_s), 0.0, g_buf,
                                      static_cast<long long>(ov_s), pblk, "uhf_hp_ss G");
              uhf_rm_gemm_f64(bh_hp, false, true, pblk * o_s, o_s, v_s, 1.0, g_buf, bov_q, 1.0,
                              hp_sl, "uhf_hp_ss H");
            }
          }
        }
      };
      build_hp_ss(oa, va, paa, d_ba_ov.data(), d_h_tau_aa_p.data(), d_h_h_aa_p.data());
      build_hp_ss(ob, vb, pbb, d_bb_ov.data(), d_h_tau_bb_p.data(), d_h_h_bb_p.data());
      if (pab > 0 && va > 0 && vb > 0) {
        const std::size_t oaob = oa * ob, oavb = oa * vb;
        double* const g_buf = d_arena.data();
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ab) {
          const std::size_t qblk = std::min(plan.q_ab, n_aux - q0);
          for (std::size_t p0 = 0; p0 < pab; p0 += plan.p_ab) {
            const std::size_t pblk = std::min(plan.p_ab, pab - p0);
            const double* const tp = d_h_tau_ab.data() + p0 * vab;
            double* const hp_sl = d_h_h_ab.data() + p0 * oaob;
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const double* const ba_q = d_ba_ov.data() + (q0 + qi) * s1a;
              const double* const bb_q = d_bb_ov.data() + (q0 + qi) * s1b;
              uhf_rm_gemm_batched_f64(bh_hp, false, false, oa, vb, va, 1.0, ba_q, 0, tp,
                                      static_cast<long long>(vab), 0.0, g_buf,
                                      static_cast<long long>(oavb), pblk, "uhf_hp_ab G");
              uhf_rm_gemm_f64(bh_hp, false, true, pblk * oa, ob, vb, 1.0, g_buf, bb_q, 1.0, hp_sl,
                              "uhf_hp_ab H");
            }
          }
        }
      }
      record_cached_state(t1a, t1b, t2aa, t2ab, t2bb);
    }

    auto d_bt1a = make_zero_buf(need_amplitudes ? s1a : 0, ctx.stream);
    auto d_bt1b = make_zero_buf(need_amplitudes ? s1b : 0, ctx.stream);
    auto d_bt2aa = make_zero_buf(need_amplitudes ? s2aa : 0, ctx.stream);
    auto d_bt2ab = make_zero_buf(need_amplitudes ? s2ab : 0, ctx.stream);
    auto d_bt2bb = make_zero_buf(need_amplitudes ? s2bb : 0, ctx.stream);

    // The converged Lambda pullback consumes integral cotangents alone.
    // The combine and ladder finalize kernels also produce seeds for the
    // factor VJPs. Keep those kernels and the copies out of their shared arena.
    if (need_amplitudes) {
      core_aot::df_uccsd_core_amp_vjp_Inputs ain{};
      ain.bar_correlation_energy = d_bar_e.data();
      ain.bar_r1a = d_br1a.data();
      ain.bar_r1b = d_br1b.data();
      ain.bar_r2aa = d_br2aa.data();
      ain.bar_r2ab = d_br2ab.data();
      ain.bar_r2bb = d_br2bb.data();
      ain.foo_a = d_foo_a.data();
      ain.foo_b = d_foo_b.data();
      ain.fov_a = d_fov_a.data();
      ain.fov_b = d_fov_b.data();
      ain.fvv_a = d_fvv_a.data();
      ain.fvv_b = d_fvv_b.data();
      ain.goooo_aa = d_goooo_aa.data();
      ain.goooo_ab = d_goooo_ab.data();
      ain.goooo_bb = d_goooo_bb.data();
      ain.gooov_aa = d_gooov_aa.data();
      ain.gooov_ab = d_gooov_ab.data();
      ain.gooov_ba = d_gooov_ba.data();
      ain.gooov_bb = d_gooov_bb.data();
      ain.goovv_aa = d_goovv_aa.data();
      ain.goovv_ab = d_goovv_ab.data();
      ain.goovv_bb = d_goovv_bb.data();
      ain.govov_aa = d_govov_aa.data();
      ain.govov_ab = d_govov_ab.data();
      ain.govov_ba = d_govov_ba.data();
      ain.govov_bb = d_govov_bb.data();
      ain.t1a = d_t1a.data();
      ain.t1b = d_t1b.data();
      ain.t2aa = d_t2aa.data();
      ain.t2ab = d_t2ab.data();
      ain.t2bb = d_t2bb.data();
      const auto aout = core_aot::run_df_uccsd_core_amp_vjp_cuda(
          oa, ob, va, vb, 0, ain, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(), ctx.stream,
          ctx.d_nonfinite.data());
      work_acc += core_aot::df_uccsd_core_amp_vjp_contraction_work(oa, ob, va, vb, 0);
      launch_axpy(d_bt1a.data(), aout.bar_t1a, s1a, ctx.stream);
      launch_axpy(d_bt1b.data(), aout.bar_t1b, s1b, ctx.stream);
      launch_axpy(d_bt2aa.data(), aout.bar_t2aa, s2aa, ctx.stream);
      launch_axpy(d_bt2ab.data(), aout.bar_t2ab, s2ab, ctx.stream);
      launch_axpy(d_bt2bb.data(), aout.bar_t2bb, s2bb, ctx.stream);
    }

    std::vector<double> h_foo_a, h_foo_b, h_fov_a, h_fov_b, h_fvv_a, h_fvv_b;
    std::vector<double> h_goooo_aa, h_goooo_ab, h_goooo_bb;
    std::vector<double> h_gooov_aa, h_gooov_ab, h_gooov_ba, h_gooov_bb;
    std::vector<double> h_goovv_aa, h_goovv_ab, h_goovv_bb;
    std::vector<double> h_govov_aa, h_govov_ab, h_govov_ba, h_govov_bb;
    std::vector<double> h_bba_ov, h_bba_vv, h_bbb_ov, h_bbb_vv;
    StreamSyncOnUnwind sync_guard(ctx.stream);
    if (do_p) {
      core_aot::df_uccsd_core_param_vjp_Inputs pin{};
      pin.bar_correlation_energy = d_bar_e.data();
      pin.bar_r1a = d_br1a.data();
      pin.bar_r1b = d_br1b.data();
      pin.bar_r2aa = d_br2aa.data();
      pin.bar_r2ab = d_br2ab.data();
      pin.bar_r2bb = d_br2bb.data();
      pin.t1a = d_t1a.data();
      pin.t1b = d_t1b.data();
      pin.t2aa = d_t2aa.data();
      pin.t2ab = d_t2ab.data();
      pin.t2bb = d_t2bb.data();
      const auto pout = core_aot::run_df_uccsd_core_param_vjp_cuda(
          oa, ob, va, vb, 0, pin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(), ctx.stream,
          ctx.d_nonfinite.data());
      work_acc += core_aot::df_uccsd_core_param_vjp_contraction_work(oa, ob, va, vb, 0);
      auto dl = [&](std::vector<double>& h, const double* d, std::size_t n) {
        h.assign(n, 0.0);
        download_into(h, d, ctx.stream);
      };
      dl(h_foo_a, pout.bar_foo_a, bg->bar_foo_a.size());
      dl(h_foo_b, pout.bar_foo_b, bg->bar_foo_b.size());
      dl(h_fov_a, pout.bar_fov_a, bg->bar_fov_a.size());
      dl(h_fov_b, pout.bar_fov_b, bg->bar_fov_b.size());
      dl(h_fvv_a, pout.bar_fvv_a, bg->bar_fvv_a.size());
      dl(h_fvv_b, pout.bar_fvv_b, bg->bar_fvv_b.size());
      dl(h_goooo_aa, pout.bar_goooo_aa, bg->bar_goooo_aa.size());
      dl(h_goooo_ab, pout.bar_goooo_ab, bg->bar_goooo_ab.size());
      dl(h_goooo_bb, pout.bar_goooo_bb, bg->bar_goooo_bb.size());
      dl(h_gooov_aa, pout.bar_gooov_aa, bg->bar_gooov_aa.size());
      dl(h_gooov_ab, pout.bar_gooov_ab, bg->bar_gooov_ab.size());
      dl(h_gooov_ba, pout.bar_gooov_ba, bg->bar_gooov_ba.size());
      dl(h_gooov_bb, pout.bar_gooov_bb, bg->bar_gooov_bb.size());
      dl(h_goovv_aa, pout.bar_goovv_aa, bg->bar_goovv_aa.size());
      dl(h_goovv_ab, pout.bar_goovv_ab, bg->bar_goovv_ab.size());
      dl(h_goovv_bb, pout.bar_goovv_bb, bg->bar_goovv_bb.size());
      dl(h_govov_aa, pout.bar_govov_aa, bg->bar_govov_aa.size());
      dl(h_govov_ab, pout.bar_govov_ab, bg->bar_govov_ab.size());
      dl(h_govov_ba, pout.bar_govov_ba, bg->bar_govov_ba.size());
      dl(h_govov_bb, pout.bar_govov_bb, bg->bar_govov_bb.size());
    }

    const auto download_amplitudes = [&] {
      bar_t1a.assign(s1a, 0.0);
      bar_t1b.assign(s1b, 0.0);
      bar_t2aa.assign(s2aa, 0.0);
      bar_t2ab.assign(s2ab, 0.0);
      bar_t2bb.assign(s2bb, 0.0);
      download_into(bar_t1a, d_bt1a.data(), ctx.stream);
      download_into(bar_t1b, d_bt1b.data(), ctx.stream);
      download_into(bar_t2aa, d_bt2aa.data(), ctx.stream);
      download_into(bar_t2ab, d_bt2ab.data(), ctx.stream);
      download_into(bar_t2bb, d_bt2bb.data(), ctx.stream);
    };
    const auto acc = [](std::span<double> dst, const std::vector<double>& src) {
      for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
    };
    const auto accumulate_core = [&] {
      acc(bg->bar_foo_a, h_foo_a);
      acc(bg->bar_foo_b, h_foo_b);
      acc(bg->bar_fov_a, h_fov_a);
      acc(bg->bar_fov_b, h_fov_b);
      acc(bg->bar_fvv_a, h_fvv_a);
      acc(bg->bar_fvv_b, h_fvv_b);
      acc(bg->bar_goooo_aa, h_goooo_aa);
      acc(bg->bar_goooo_ab, h_goooo_ab);
      acc(bg->bar_goooo_bb, h_goooo_bb);
      acc(bg->bar_gooov_aa, h_gooov_aa);
      acc(bg->bar_gooov_ab, h_gooov_ab);
      acc(bg->bar_gooov_ba, h_gooov_ba);
      acc(bg->bar_gooov_bb, h_gooov_bb);
      acc(bg->bar_goovv_aa, h_goovv_aa);
      acc(bg->bar_goovv_ab, h_goovv_ab);
      acc(bg->bar_goovv_bb, h_goovv_bb);
      acc(bg->bar_govov_aa, h_govov_aa);
      acc(bg->bar_govov_ab, h_govov_ab);
      acc(bg->bar_govov_ba, h_govov_ba);
      acc(bg->bar_govov_bb, h_govov_bb);
    };
    if (energy_only) {
      // The four independent DF factors have zero cotangents here. Preserve any
      // contributions already present in the caller's accumulation buffers.
      download_amplitudes();
      ctx.sync_and_check_finite("UhfCcsdCudaEngine::eval_residual_vjp(energy)");
      sync_guard.dismiss();
      entry_sync_guard.dismiss();
      accumulate_core();
      if (F12Profiler::enabled()) {
        F12Profiler::instance().record_hierarchical("uhf_energy_core_vjp", 0.0, 0.0, false);
      }
      return;
    }

    // 2. Hoisted core combine VJP ONCE -> bar_{fvv_a, fvv_b, wex_aa, wex_bb, wex_ba_b, wex_ab_a}.
    auto d_bfvv_a = make_zero_buf(vaa, ctx.stream);
    auto d_bfvv_b = make_zero_buf(vbb, ctx.stream);
    auto d_bwex_aa = make_zero_buf(s2aa, ctx.stream);
    auto d_bwex_bb = make_zero_buf(s2bb, ctx.stream);
    auto d_bwex_ba_b = make_zero_buf(ob * ob * vaa, ctx.stream);
    auto d_bwex_ab_a = make_zero_buf(oa * oa * vbb, ctx.stream);
    StreamSyncOnUnwind cut_buf_guard(ctx.stream);
    {
      hoist_aot::df_uccsd_hoist_core_combine_vjp_Inputs hvin{};
      hvin.bar_r1a = d_br1a.data();
      hvin.bar_r1b = d_br1b.data();
      hvin.bar_r2aa = d_br2aa.data();
      hvin.bar_r2ab = d_br2ab.data();
      hvin.bar_r2bb = d_br2bb.data();
      hvin.fvv_a = d_h_fvv_a.data();
      hvin.fvv_b = d_h_fvv_b.data();
      hvin.t1a = d_t1a.data();
      hvin.t1b = d_t1b.data();
      hvin.t2aa = d_t2aa.data();
      hvin.t2ab = d_t2ab.data();
      hvin.t2bb = d_t2bb.data();
      hvin.wex_aa = d_h_wex_aa.data();
      hvin.wex_ab_a = d_h_wex_ab_a.data();
      hvin.wex_ba_b = d_h_wex_ba_b.data();
      hvin.wex_bb = d_h_wex_bb.data();
      const auto hvout = hoist_aot::run_df_uccsd_hoist_core_combine_vjp_cuda(
          oa, ob, va, vb, 1, hvin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
          ctx.stream, ctx.d_nonfinite.data());
      work_acc += hoist_aot::df_uccsd_hoist_core_combine_vjp_contraction_work(oa, ob, va, vb, 1);
      if (need_amplitudes) {
        launch_axpy(d_bt1a.data(), hvout.bar_t1a, s1a, ctx.stream);
        launch_axpy(d_bt1b.data(), hvout.bar_t1b, s1b, ctx.stream);
        launch_axpy(d_bt2aa.data(), hvout.bar_t2aa, s2aa, ctx.stream);
        launch_axpy(d_bt2ab.data(), hvout.bar_t2ab, s2ab, ctx.stream);
        launch_axpy(d_bt2bb.data(), hvout.bar_t2bb, s2bb, ctx.stream);
      }
      auto copy_d2d = [&](double* dst, const double* src, std::size_t n) {
        if (n > 0)
          check_cuda(
              cudaMemcpyAsync(dst, src, n * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream),
              "copy hoisted bar cut");
      };
      copy_d2d(d_bfvv_a.data(), hvout.bar_fvv_a, vaa);
      copy_d2d(d_bfvv_b.data(), hvout.bar_fvv_b, vbb);
      copy_d2d(d_bwex_aa.data(), hvout.bar_wex_aa, s2aa);
      copy_d2d(d_bwex_bb.data(), hvout.bar_wex_bb, s2bb);
      copy_d2d(d_bwex_ba_b.data(), hvout.bar_wex_ba_b, ob * ob * vaa);
      copy_d2d(d_bwex_ab_a.data(), hvout.bar_wex_ab_a, oa * oa * vbb);
    }

    CcDeviceBuffer<double> d_bar_ba_ov, d_bar_ba_vv, d_bar_bb_ov, d_bar_bb_vv;
    if (do_p) {
      d_bar_ba_ov = make_zero_buf(n_aux * s1a, ctx.stream);
      d_bar_ba_vv = make_zero_buf(n_aux * vaa, ctx.stream);
      d_bar_bb_ov = make_zero_buf(n_aux * s1b, ctx.stream);
      d_bar_bb_vv = make_zero_buf(n_aux * vbb, ctx.stream);
    }
    StreamSyncOnUnwind param_buf_guard(ctx.stream);

    // 3. Hoisted Q-tiled auxiliary VJP (zero O(Q O^2 V^3)!)
    for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_aux) {
      const std::size_t qblk = std::min(plan.q_aux, n_aux - q0);
      if (need_amplitudes) {
        hoist_aot::df_uccsd_hoist_aux_amp_vjp_Inputs avin{};
        avin.ba_ov = d_ba_ov.data() + q0 * s1a;
        avin.ba_vv = d_ba_vv.data() + q0 * vaa;
        avin.bar_fvv_a = d_bfvv_a.data();
        avin.bar_fvv_b = d_bfvv_b.data();
        avin.bar_r1a_ovvv = d_br1a.data();
        avin.bar_r1b_ovvv = d_br1b.data();
        avin.bar_r2aa_lin_wc = d_br2aa.data();
        avin.bar_r2ab_lin_wc = d_br2ab.data();
        avin.bar_r2bb_lin_wc = d_br2bb.data();
        avin.bar_wex_aa = d_bwex_aa.data();
        avin.bar_wex_ab_a = d_bwex_ab_a.data();
        avin.bar_wex_ba_b = d_bwex_ba_b.data();
        avin.bar_wex_bb = d_bwex_bb.data();
        avin.bb_ov = d_bb_ov.data() + q0 * s1b;
        avin.bb_vv = d_bb_vv.data() + q0 * vbb;
        avin.t1a = d_t1a.data();
        avin.t1b = d_t1b.data();
        avin.t2aa = d_t2aa.data();
        avin.t2ab = d_t2ab.data();
        avin.t2bb = d_t2bb.data();
        const auto avout = hoist_aot::run_df_uccsd_hoist_aux_amp_vjp_cuda(
            oa, ob, va, vb, qblk, avin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
            ctx.stream, ctx.d_nonfinite.data());
        work_acc += hoist_aot::df_uccsd_hoist_aux_amp_vjp_contraction_work(oa, ob, va, vb, qblk);
        launch_axpy(d_bt1a.data(), avout.bar_t1a, s1a, ctx.stream);
        launch_axpy(d_bt1b.data(), avout.bar_t1b, s1b, ctx.stream);
        launch_axpy(d_bt2aa.data(), avout.bar_t2aa, s2aa, ctx.stream);
        launch_axpy(d_bt2ab.data(), avout.bar_t2ab, s2ab, ctx.stream);
        launch_axpy(d_bt2bb.data(), avout.bar_t2bb, s2bb, ctx.stream);
      }
      if (do_p) {
        hoist_aot::df_uccsd_hoist_aux_factor_vjp_Inputs fvin{};
        fvin.ba_ov = d_ba_ov.data() + q0 * s1a;
        fvin.ba_vv = d_ba_vv.data() + q0 * vaa;
        fvin.bar_fvv_a = d_bfvv_a.data();
        fvin.bar_fvv_b = d_bfvv_b.data();
        fvin.bar_r1a_ovvv = d_br1a.data();
        fvin.bar_r1b_ovvv = d_br1b.data();
        fvin.bar_r2aa_lin_wc = d_br2aa.data();
        fvin.bar_r2ab_lin_wc = d_br2ab.data();
        fvin.bar_r2bb_lin_wc = d_br2bb.data();
        fvin.bar_wex_aa = d_bwex_aa.data();
        fvin.bar_wex_ab_a = d_bwex_ab_a.data();
        fvin.bar_wex_ba_b = d_bwex_ba_b.data();
        fvin.bar_wex_bb = d_bwex_bb.data();
        fvin.bb_ov = d_bb_ov.data() + q0 * s1b;
        fvin.bb_vv = d_bb_vv.data() + q0 * vbb;
        fvin.t1a = d_t1a.data();
        fvin.t1b = d_t1b.data();
        fvin.t2aa = d_t2aa.data();
        fvin.t2ab = d_t2ab.data();
        fvin.t2bb = d_t2bb.data();
        const auto fvout = hoist_aot::run_df_uccsd_hoist_aux_factor_vjp_cuda(
            oa, ob, va, vb, qblk, fvin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
            ctx.stream, ctx.d_nonfinite.data());
        work_acc += hoist_aot::df_uccsd_hoist_aux_factor_vjp_contraction_work(oa, ob, va, vb, qblk);
        launch_axpy(d_bar_ba_ov.data() + q0 * s1a, fvout.bar_ba_ov, qblk * s1a, ctx.stream);
        launch_axpy(d_bar_ba_vv.data() + q0 * vaa, fvout.bar_ba_vv, qblk * vaa, ctx.stream);
        launch_axpy(d_bar_bb_ov.data() + q0 * s1b, fvout.bar_bb_ov, qblk * s1b, ctx.stream);
        launch_axpy(d_bar_bb_vv.data() + q0 * vbb, fvout.bar_bb_vv, qblk * vbb, ctx.stream);
      }
    }

    // 4. Symmetric strict-i<j same-spin ladder + Xooov VJP (aa & bb).
    auto run_ss_vjp = [&](std::size_t o_s, std::size_t v_s, std::size_t p_tot, const double* bov,
                          const double* bvv, const double* t1, const double* tau_p,
                          const double* hp, const double* bar_r2, double* d_bt1_dst,
                          double* d_bt2_dst, double* d_bbov_dst, double* d_bbvv_dst) {
      if (p_tot == 0 || v_s == 0 || (packed_ladder && v_s == 1)) return;
      const std::size_t vv_s = v_s * v_s, oo_s = o_s * o_s, ov_s = o_s * v_s;
      const bool skew_tau = packed_ladder && v_s >= 128;
      CcDeviceBuffer<double> d_br2_p(p_tot * vv_s);
      CcDeviceBuffer<double> d_ladder_scratch(p_tot * vv_s);
      // Finalize adds y directly into r2, so bar_y can read the packed seed itself.
      const double* const bar_y = packed_ladder ? d_br2_p.data() : d_ladder_scratch.data();
      CcDeviceBuffer<double> d_bhp(p_tot * oo_s);
      auto d_btau_p = make_zero_buf(need_amplitudes ? p_tot * vv_s : 0, ctx.stream);
      StreamSyncOnUnwind ss_buf_guard(ctx.stream);
      k_uhf_pack_bar_r2_ss_strict<<<static_cast<unsigned>((p_tot * vv_s + kThreads - 1) / kThreads),
                                    kThreads, 0, ctx.stream>>>(bar_r2, d_br2_p.data(), p_tot, o_s,
                                                               vv_s);
      for (std::size_t p0 = 0; p0 < p_tot; p0 += plan.p_ss) {
        const std::size_t pblk = std::min(plan.p_ss, p_tot - p0);
        ss_aot::df_uccsd_ladder_ss_finalize_vjp_Inputs fvin{};
        fvin.bar_r2_p = d_br2_p.data() + p0 * vv_s;
        fvin.h_p = hp + p0 * oo_s;
        fvin.t1 = t1;
        const auto fvout = ss_aot::run_df_uccsd_ladder_ss_finalize_vjp_cuda(
            pblk, o_s, v_s, 1, fvin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
            ctx.stream, ctx.d_nonfinite.data());
        work_acc += ss_aot::df_uccsd_ladder_ss_finalize_vjp_contraction_work(pblk, o_s, v_s, 1);
        if (!packed_ladder) {
          check_cuda(
              cudaMemcpyAsync(d_ladder_scratch.data() + p0 * vv_s, fvout.bar_y_p,
                              pblk * vv_s * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream),
              "copy ss bar_y_p");
        }
        check_cuda(
            cudaMemcpyAsync(d_bhp.data() + p0 * oo_s, fvout.bar_h_p, pblk * oo_s * sizeof(double),
                            cudaMemcpyDeviceToDevice, ctx.stream),
            "copy ss bar_h_p");
        if (need_amplitudes) launch_axpy(d_bt1_dst, fvout.bar_t1, ov_s, ctx.stream);
      }
      const double* tau_for_t1 = tau_p;
      if (packed_ladder) {
        k_uhf_tau_minus_transpose<<<static_cast<unsigned>((p_tot * vv_s + kThreads - 1) / kThreads),
                                    kThreads, 0, ctx.stream>>>(tau_p, d_ladder_scratch.data(),
                                                               p_tot, v_s);
        check_cuda(cudaGetLastError(), "form same-spin tau minus transpose");
        tau_for_t1 = d_ladder_scratch.data();
      }
      // Zero-transpose q-batched factored same-spin (aa/bb) ladder amplitude VJP:
      // contracts across all qblk simultaneously via giant M^T*T_y / Bov^T*T_h / Bov*tau DGEMMs,
      // eliminating 4D transposes and cutting cuBLAS kernel launches by 15x-40x on H2O+/CH2O3.
      if (need_amplitudes) {
        cublasHandle_t bh = ctx.blas_ctx.handle();
        double* const m_eff = d_arena.data();
        double* const t_y = m_eff + plan.q_ss * vv_s;
        double* const buf_ov_1 = t_y + plan.q_ss * vv_s;
        double* const bt1_q = buf_ov_1 + plan.q_ss * ov_s;
        double* const buf_ov_2 = bt1_q + plan.q_ss * ov_s;
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ss) {
          const std::size_t qblk = std::min(plan.q_ss, n_aux - q0);
          const double* const bov_q0 = bov + q0 * ov_s;
          check_cuda(cudaMemcpyAsync(m_eff, bvv + q0 * vv_s, qblk * vv_s * sizeof(double),
                                     cudaMemcpyDeviceToDevice, ctx.stream),
                     "copy ss_vjp m_eff");
          uhf_rm_gemm_batched_f64(bh, true, false, v_s, v_s, o_s, -1.0, t1, 0, bov_q0,
                                  static_cast<long long>(ov_s), 1.0, m_eff,
                                  static_cast<long long>(vv_s), qblk, "uhf_ss_vjp m_eff");
          check_cuda(cudaMemsetAsync(bt1_q, 0, qblk * ov_s * sizeof(double), ctx.stream),
                     "zero ss_vjp bt1_q");
          for (std::size_t p = 0; p < p_tot; ++p) {
            const double* const byp_p = bar_y + p * vv_s;
            const double* const bhp_p = d_bhp.data() + p * oo_s;
            const double* const tau_sl = tau_for_t1 + p * vv_s;
            double* const btau_p = d_btau_p.data() + p * vv_s;
            // bar_tau_p += sum_q (M_q^T * bar_y_p * M_q + Bov_q^T * bar_h_p * Bov_q)
            uhf_rm_gemm_batched_f64(bh, false, false, v_s, v_s, v_s, 1.0, byp_p, 0, m_eff,
                                    static_cast<long long>(vv_s), 0.0, t_y,
                                    static_cast<long long>(vv_s), qblk, "uhf_ss_vjp T_y");
            if (skew_tau) {
              work_acc += uhf_accumulate_skew_ladder(bh, v_s, qblk * v_s, m_eff, t_y, btau_p);
            } else {
              uhf_rm_gemm_f64(bh, true, false, v_s, v_s, qblk * v_s, 1.0, m_eff, t_y, 1.0, btau_p,
                              "uhf_ss_vjp btau_y");
              work_acc += qblk * v_s * vv_s;
            }
            uhf_rm_gemm_batched_f64(bh, false, false, o_s, v_s, o_s, 1.0, bhp_p, 0, bov_q0,
                                    static_cast<long long>(ov_s), 0.0, buf_ov_1,
                                    static_cast<long long>(ov_s), qblk, "uhf_ss_vjp T_h");
            uhf_rm_gemm_f64(bh, true, false, v_s, v_s, qblk * o_s, 1.0, bov_q0, buf_ov_1, 1.0,
                            btau_p, "uhf_ss_vjp btau_h");
            // For skew bar_y_p the two terms combine into -Bov (tau - tau^T) T_y^T.
            uhf_rm_gemm_f64(bh, false, false, qblk * o_s, v_s, v_s, 1.0, bov_q0, tau_sl, 0.0,
                            buf_ov_1, "uhf_ss_vjp GL");
            uhf_rm_gemm_batched_f64(bh, false, true, o_s, v_s, v_s, -1.0, buf_ov_1,
                                    static_cast<long long>(ov_s), t_y, static_cast<long long>(vv_s),
                                    1.0, bt1_q, static_cast<long long>(ov_s), qblk,
                                    "uhf_ss_vjp bt1_1");
            if (!packed_ladder) {
              uhf_rm_gemm_batched_f64(bh, false, true, v_s, o_s, v_s, 1.0, tau_sl, 0, bov_q0,
                                      static_cast<long long>(ov_s), 0.0, buf_ov_1,
                                      static_cast<long long>(ov_s), qblk, "uhf_ss_vjp GR");
              uhf_rm_gemm_batched_f64(bh, false, false, v_s, o_s, v_s, 1.0, m_eff,
                                      static_cast<long long>(vv_s), buf_ov_1,
                                      static_cast<long long>(ov_s), 0.0, buf_ov_2,
                                      static_cast<long long>(ov_s), qblk, "uhf_ss_vjp S2");
              uhf_rm_gemm_batched_f64(bh, true, false, o_s, v_s, v_s, -1.0, buf_ov_2,
                                      static_cast<long long>(ov_s), byp_p, 0, 1.0, bt1_q,
                                      static_cast<long long>(ov_s), qblk, "uhf_ss_vjp bt1_2");
            }
          }
          launch_uhf_reduce_sum_p(bt1_q, d_bt1_dst, qblk, ov_s, ctx.stream);
          // Count GEMM summands for M, bar_tau, and the singles pullback.
          const std::size_t ovv = o_s * vv_s;
          work_acc +=
              qblk * (ovv + p_tot * (v_s * vv_s + oo_s * v_s + (packed_ladder ? 3 : 6) * ovv));
        }
      }
      if (skew_tau) {
        // Both cotangents are skew: M^T Y M and Bov^T (-t1 Y t1^T) Bov.
        // Restore the signs before the shared tau pullback reads both triangles.
        k_uhf_complete_skew_tau<<<static_cast<unsigned>((p_tot * vv_s + kThreads - 1) / kThreads),
                                  kThreads, 0, ctx.stream>>>(d_btau_p.data(), p_tot, v_s);
        check_cuda(cudaGetLastError(), "complete skew same-spin tau cotangent");
        if (F12Profiler::enabled()) {
          F12Profiler::instance().record_hierarchical("uhf_lambda_skew_tau", 0.0, 0.0, false);
        }
      }
      if (do_p) {
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ss) {
          const std::size_t qblk = std::min(plan.q_ss, n_aux - q0);
          for (std::size_t p0 = 0; p0 < p_tot; p0 += plan.p_ss) {
            const std::size_t pblk = std::min(plan.p_ss, p_tot - p0);
            ss_aot::df_uccsd_ladder_ss_tile_factor_vjp_Inputs fvin{};
            fvin.bar_h_p = d_bhp.data() + p0 * oo_s;
            fvin.bar_y_p = bar_y + p0 * vv_s;
            fvin.bov = bov + q0 * ov_s;
            fvin.bvv = bvv + q0 * vv_s;
            fvin.t1 = t1;
            fvin.tau_p = tau_p + p0 * vv_s;
            const auto fvout = ss_aot::run_df_uccsd_ladder_ss_tile_factor_vjp_cuda(
                pblk, o_s, v_s, qblk, fvin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
                ctx.stream, ctx.d_nonfinite.data());
            work_acc +=
                ss_aot::df_uccsd_ladder_ss_tile_factor_vjp_contraction_work(pblk, o_s, v_s, qblk);
            launch_axpy(d_bbov_dst + q0 * ov_s, fvout.bar_bov, qblk * ov_s, ctx.stream);
            launch_axpy(d_bbvv_dst + q0 * vv_s, fvout.bar_bvv, qblk * vv_s, ctx.stream);
          }
        }
      }
      if (!need_amplitudes) return;
      // Pull back bar_tau_p -> (bar_t2, bar_t1) directly on GPU!
      k_uhf_pullback_bar_tau_ss_t2<<<static_cast<unsigned>((p_tot * vv_s + kThreads - 1) /
                                                           kThreads),
                                     kThreads, 0, ctx.stream>>>(d_btau_p.data(), d_bt2_dst, p_tot,
                                                                o_s, v_s);
      k_uhf_pullback_bar_tau_ss_t1<<<static_cast<unsigned>((ov_s + kThreads - 1) / kThreads),
                                     kThreads, 0, ctx.stream>>>(d_btau_p.data(), t1, d_bt1_dst, o_s,
                                                                v_s);
      check_cuda(cudaStreamSynchronize(ctx.stream), "run_hoisted_vjp ss sync");
      ss_buf_guard.dismiss();
    };
    run_ss_vjp(oa, va, paa, d_ba_ov.data(), d_ba_vv.data(), d_t1a.data(), d_h_tau_aa_p.data(),
               d_h_h_aa_p.data(), d_br2aa.data(), d_bt1a.data(), d_bt2aa.data(),
               do_p ? d_bar_ba_ov.data() : nullptr, do_p ? d_bar_ba_vv.data() : nullptr);
    run_ss_vjp(ob, vb, pbb, d_bb_ov.data(), d_bb_vv.data(), d_t1b.data(), d_h_tau_bb_p.data(),
               d_h_h_bb_p.data(), d_br2bb.data(), d_bt1b.data(), d_bt2bb.data(),
               do_p ? d_bar_bb_ov.data() : nullptr, do_p ? d_bar_bb_vv.data() : nullptr);

    // 5. Opposite-spin (ab) ladder + Xooov VJP.
    if (pab > 0 && va > 0 && vb > 0) {
      CcDeviceBuffer<double> d_byp(packed_ladder ? 0 : pab * vab);
      const double* const bar_y = packed_ladder ? d_br2ab.data() : d_byp.data();
      CcDeviceBuffer<double> d_bhp(pab * oa * ob);
      auto d_btau_ab = make_zero_buf(need_amplitudes ? pab * vab : 0, ctx.stream);
      StreamSyncOnUnwind ab_buf_guard(ctx.stream);
      for (std::size_t p0 = 0; p0 < pab; p0 += plan.p_ab) {
        const std::size_t pblk = std::min(plan.p_ab, pab - p0);
        ab_aot::df_uccsd_ladder_ab_finalize_vjp_Inputs fvin{};
        fvin.bar_r2_p = d_br2ab.data() + p0 * vab;
        fvin.h_p = d_h_h_ab.data() + p0 * oa * ob;
        fvin.t1a = d_t1a.data();
        fvin.t1b = d_t1b.data();
        const auto fvout = ab_aot::run_df_uccsd_ladder_ab_finalize_vjp_cuda(
            pblk, oa, ob, va, vb, 1, fvin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
            ctx.stream, ctx.d_nonfinite.data());
        work_acc +=
            ab_aot::df_uccsd_ladder_ab_finalize_vjp_contraction_work(pblk, oa, ob, va, vb, 1);
        if (!packed_ladder) {
          check_cuda(
              cudaMemcpyAsync(d_byp.data() + p0 * vab, fvout.bar_y_p, pblk * vab * sizeof(double),
                              cudaMemcpyDeviceToDevice, ctx.stream),
              "copy ab bar_y_p");
        }
        check_cuda(
            cudaMemcpyAsync(d_bhp.data() + p0 * oa * ob, fvout.bar_h_p,
                            pblk * oa * ob * sizeof(double), cudaMemcpyDeviceToDevice, ctx.stream),
            "copy ab bar_h_p");
        if (need_amplitudes) {
          launch_axpy(d_bt1a.data(), fvout.bar_t1a, s1a, ctx.stream);
          launch_axpy(d_bt1b.data(), fvout.bar_t1b, s1b, ctx.stream);
        }
      }
      // Factored opposite-spin ladder. Full wide tiles may fuse Q into a GEMM dimension.
      if (need_amplitudes) {
        cublasHandle_t bh = ctx.blas_ctx.handle();
        const std::size_t oaob = oa * ob, oavb = oa * vb, vaob = va * ob;
        double* const ma = d_arena.data();
        double* const mb = ma + plan.q_ab * vaa;
        double* const t_y = mb + plan.q_ab * vbb;
        double* const buf_oavb = t_y + plan.q_ab * vab;
        double* const buf_vaob_1 = buf_oavb + plan.q_ab * oavb;
        double* const buf_vaob_2 = buf_vaob_1 + plan.q_ab * vaob;
        double* const bt1a_q = buf_vaob_2 + plan.q_ab * vaob;
        double* const bt1b_q = bt1a_q + plan.q_ab * s1a;
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ab) {
          const std::size_t qblk = std::min(plan.q_ab, n_aux - q0);
          // All GEMM leading dimensions and the concatenated reduction
          // in this block use the provider's signed 32-bit interface.
          constexpr auto max_dim = static_cast<std::size_t>(std::numeric_limits<int>::max());
          if (va > max_dim / qblk || oa > max_dim / qblk || vb > max_dim || ob > max_dim) {
            throw std::length_error("UHF opposite-spin ladder GEMM extent exceeds int");
          }
          const bool rectangular = packed_ladder && va >= 128 && vb >= 128 && qblk == 128;
          const double* const ba_q0 = d_ba_ov.data() + q0 * s1a;
          const double* const bb_q0 = d_bb_ov.data() + q0 * s1b;
          // Scratch T_y is free until the pair loop. Borrow it for one occupied
          // block at a time only when both shapes fit. Keep the exact original
          // layout for short tiles, general VJPs and small virtual spaces.
          const bool fused_q = rectangular && oa <= vb && ob <= va && vb <= max_dim / qblk;
          if (fused_q) {
            const auto form_m = [&](std::size_t o, std::size_t v, const double* vv,
                                    const double* ov, const double* t1, double* m) {
              k_uhf_pack_aux_rows<<<static_cast<unsigned>(qblk * v), kThreads, 0, ctx.stream>>>(
                  vv, m, v, v, qblk);
              check_cuda(cudaGetLastError(), "pack ab virtual factors");
              k_uhf_pack_aux_rows<<<static_cast<unsigned>(qblk * o), kThreads, 0, ctx.stream>>>(
                  ov, t_y, o, v, qblk);
              check_cuda(cudaGetLastError(), "pack ab occupied factors");
              uhf_rm_gemm_f64(bh, true, false, v, qblk * v, o, -1.0, t1, t_y, 1.0, m,
                              "uhf_ab_vjp packed M");
            };
            form_m(oa, va, d_ba_vv.data() + q0 * vaa, ba_q0, d_t1a.data(), ma);
            form_m(ob, vb, d_bb_vv.data() + q0 * vbb, bb_q0, d_t1b.data(), mb);
          } else {
            check_cuda(cudaMemcpyAsync(ma, d_ba_vv.data() + q0 * vaa, qblk * vaa * sizeof(double),
                                       cudaMemcpyDeviceToDevice, ctx.stream),
                       "copy ab_vjp ma");
            check_cuda(cudaMemcpyAsync(mb, d_bb_vv.data() + q0 * vbb, qblk * vbb * sizeof(double),
                                       cudaMemcpyDeviceToDevice, ctx.stream),
                       "copy ab_vjp mb");
            uhf_rm_gemm_batched_f64(bh, true, false, va, va, oa, -1.0, d_t1a.data(), 0, ba_q0,
                                    static_cast<long long>(s1a), 1.0, ma,
                                    static_cast<long long>(vaa), qblk, "uhf_ab_vjp ma");
            uhf_rm_gemm_batched_f64(bh, true, false, vb, vb, ob, -1.0, d_t1b.data(), 0, bb_q0,
                                    static_cast<long long>(s1b), 1.0, mb,
                                    static_cast<long long>(vbb), qblk, "uhf_ab_vjp mb");
          }
          check_cuda(cudaMemsetAsync(bt1a_q, 0, qblk * s1a * sizeof(double), ctx.stream),
                     "zero ab_vjp bt1a_q");
          check_cuda(cudaMemsetAsync(bt1b_q, 0, qblk * s1b * sizeof(double), ctx.stream),
                     "zero ab_vjp bt1b_q");
          for (std::size_t p = 0; p < pab; ++p) {
            const double* const byp_p = bar_y + p * vab;
            const double* const bhp_p = d_bhp.data() + p * oaob;
            const double* const tau_sl = d_h_tau_ab.data() + p * vab;
            double* const btau_p = d_btau_ab.data() + p * vab;
            // bar_tau_p += sum_q (Ma_q^T * bar_y_p * Mb_q + Ba_q^T * bar_h_p * Bb_q)
            // With packed factors, T_y[a,Q,b] and Ma[a,Q,c] share the
            // same flattened (a,Q) reduction in the subsequent tau panels.
            if (fused_q) {
              uhf_rm_gemm_f64(bh, false, false, va, qblk * vb, vb, 1.0, byp_p, mb, 0.0, t_y,
                              "uhf_ab_vjp packed T_y");
            } else {
              uhf_rm_gemm_batched_f64(bh, false, false, va, vb, vb, 1.0, byp_p, 0, mb,
                                      static_cast<long long>(vbb), 0.0, t_y,
                                      static_cast<long long>(vab), qblk, "uhf_ab_vjp T_y");
            }
            if (rectangular) {
              // No skew symmetry across spins. Each panel uses all alpha rows
              // and the entire auxiliary reduction, preserving the physical strides.
              constexpr std::size_t panel = 32;
              for (std::size_t first = 0; first < vb; first += panel) {
                const int width = static_cast<int>(std::min(panel, vb - first));
                cc_col_gemm(bh, false, true, width, static_cast<int>(va),
                            static_cast<int>(qblk * va), 1.0, t_y + first, static_cast<int>(vb), ma,
                            static_cast<int>(va), 1.0, btau_p + first, static_cast<int>(vb),
                            "uhf_ab_vjp rectangular btau_y");
              }
            } else {
              uhf_rm_gemm_f64(bh, true, false, va, vb, qblk * va, 1.0, ma, t_y, 1.0, btau_p,
                              "uhf_ab_vjp btau_y");
            }
            uhf_rm_gemm_batched_f64(bh, false, false, oa, vb, ob, 1.0, bhp_p, 0, bb_q0,
                                    static_cast<long long>(s1b), 0.0, buf_oavb,
                                    static_cast<long long>(oavb), qblk, "uhf_ab_vjp T_h");
            uhf_rm_gemm_f64(bh, true, false, va, vb, qblk * oa, 1.0, ba_q0, buf_oavb, 1.0, btau_p,
                            "uhf_ab_vjp btau_h");
            // Factored O(O^3 Q V^2) bar_t1a = -G_L * T_y^T, bar_t1b = -S_b^T * bar_y_p
            uhf_rm_gemm_f64(bh, false, false, qblk * oa, vb, va, 1.0, ba_q0, tau_sl, 0.0, buf_oavb,
                            "uhf_ab_vjp GL");
            uhf_rm_gemm_batched_f64(bh, false, true, oa, va, vb, -1.0, buf_oavb,
                                    static_cast<long long>(oavb), t_y,
                                    static_cast<long long>(fused_q ? vb : vab), 1.0, bt1a_q,
                                    static_cast<long long>(s1a), qblk, "uhf_ab_vjp bt1a", 0,
                                    fused_q ? static_cast<int>(qblk * vb) : 0);
            uhf_rm_gemm_batched_f64(bh, false, true, va, ob, vb, 1.0, tau_sl, 0, bb_q0,
                                    static_cast<long long>(s1b), 0.0, buf_vaob_1,
                                    static_cast<long long>(vaob), qblk, "uhf_ab_vjp GR");
            uhf_rm_gemm_batched_f64(bh, false, false, va, ob, va, 1.0, ma,
                                    static_cast<long long>(fused_q ? va : vaa), buf_vaob_1,
                                    static_cast<long long>(vaob), 0.0, buf_vaob_2,
                                    static_cast<long long>(vaob), qblk, "uhf_ab_vjp Sb",
                                    fused_q ? static_cast<int>(qblk * va) : 0);
            uhf_rm_gemm_batched_f64(bh, true, false, ob, vb, va, -1.0, buf_vaob_2,
                                    static_cast<long long>(vaob), byp_p, 0, 1.0, bt1b_q,
                                    static_cast<long long>(s1b), qblk, "uhf_ab_vjp bt1b");
          }
          if (fused_q && F12Profiler::enabled()) {
            F12Profiler::instance().record_hierarchical("uhf_lambda_packed_aux_rows", 0.0, 0.0,
                                                        false);
          }
          if (rectangular && F12Profiler::enabled()) {
            const char* marker =
                q0 == 0 ? "uhf_lambda_rectangular_tau" : "uhf_lambda_rectangular_tau_accumulate";
            F12Profiler::instance().record_hierarchical(marker, 0.0, 0.0, false);
          }
          launch_uhf_reduce_sum_p(bt1a_q, d_bt1a.data(), qblk, s1a, ctx.stream);
          launch_uhf_reduce_sum_p(bt1b_q, d_bt1b.data(), qblk, s1b, ctx.stream);
          work_acc +=
              ab_aot::df_uccsd_ladder_ab_tile_amp_vjp_contraction_work(pab, oa, ob, va, vb, qblk);
        }
      }
      if (do_p) {
        for (std::size_t q0 = 0; q0 < n_aux; q0 += plan.q_ab) {
          const std::size_t qblk = std::min(plan.q_ab, n_aux - q0);
          for (std::size_t p0 = 0; p0 < pab; p0 += plan.p_ab) {
            const std::size_t pblk = std::min(plan.p_ab, pab - p0);
            ab_aot::df_uccsd_ladder_ab_tile_factor_vjp_Inputs fvin{};
            fvin.ba_ov = d_ba_ov.data() + q0 * s1a;
            fvin.ba_vv = d_ba_vv.data() + q0 * vaa;
            fvin.bar_h_p = d_bhp.data() + p0 * oa * ob;
            fvin.bar_y_p = bar_y + p0 * vab;
            fvin.bb_ov = d_bb_ov.data() + q0 * s1b;
            fvin.bb_vv = d_bb_vv.data() + q0 * vbb;
            fvin.t1a = d_t1a.data();
            fvin.t1b = d_t1b.data();
            fvin.tau_p = d_h_tau_ab.data() + p0 * vab;
            const auto fvout = ab_aot::run_df_uccsd_ladder_ab_tile_factor_vjp_cuda(
                pblk, oa, ob, va, vb, qblk, fvin, d_arena.data(), d_arena.size(),
                ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
            work_acc += ab_aot::df_uccsd_ladder_ab_tile_factor_vjp_contraction_work(pblk, oa, ob,
                                                                                    va, vb, qblk);
            launch_axpy(d_bar_ba_ov.data() + q0 * s1a, fvout.bar_ba_ov, qblk * s1a, ctx.stream);
            launch_axpy(d_bar_ba_vv.data() + q0 * vaa, fvout.bar_ba_vv, qblk * vaa, ctx.stream);
            launch_axpy(d_bar_bb_ov.data() + q0 * s1b, fvout.bar_bb_ov, qblk * s1b, ctx.stream);
            launch_axpy(d_bar_bb_vv.data() + q0 * vbb, fvout.bar_bb_vv, qblk * vbb, ctx.stream);
          }
        }
      }
      if (need_amplitudes) {
        launch_axpy(d_bt2ab.data(), d_btau_ab.data(), s2ab, ctx.stream);
        k_uhf_pullback_bar_tau_ab_t1a<<<static_cast<unsigned>((s1a + kThreads - 1) / kThreads),
                                        kThreads, 0, ctx.stream>>>(d_btau_ab.data(), d_t1b.data(),
                                                                   d_bt1a.data(), oa, ob, va, vb);
        k_uhf_pullback_bar_tau_ab_t1b<<<static_cast<unsigned>((s1b + kThreads - 1) / kThreads),
                                        kThreads, 0, ctx.stream>>>(d_btau_ab.data(), d_t1a.data(),
                                                                   d_bt1b.data(), oa, ob, va, vb);
      }
      check_cuda(cudaStreamSynchronize(ctx.stream), "run_hoisted_vjp ab sync");
      ab_buf_guard.dismiss();
    }

    if (need_amplitudes) download_amplitudes();

    if (do_p) {
      h_bba_ov.assign(n_aux * s1a, 0.0);
      h_bba_vv.assign(n_aux * vaa, 0.0);
      h_bbb_ov.assign(n_aux * s1b, 0.0);
      h_bbb_vv.assign(n_aux * vbb, 0.0);
      download_into(h_bba_ov, d_bar_ba_ov.data(), ctx.stream);
      download_into(h_bba_vv, d_bar_ba_vv.data(), ctx.stream);
      download_into(h_bbb_ov, d_bar_bb_ov.data(), ctx.stream);
      download_into(h_bbb_vv, d_bar_bb_vv.data(), ctx.stream);
    }
    ctx.sync_and_check_finite("UhfCcsdCudaEngine::eval_residual_vjp(hoisted)");
    param_buf_guard.dismiss();
    cut_buf_guard.dismiss();
    sync_guard.dismiss();
    entry_sync_guard.dismiss();

    if (do_p) {
      accumulate_core();
      acc(bg->bar_ba_ov, h_bba_ov);
      acc(bg->bar_ba_vv, h_bba_vv);
      acc(bg->bar_bb_ov, h_bbb_ov);
      acc(bg->bar_bb_vv, h_bbb_vv);
    }
  }

  Impl(int device_id, const UccsdIntegralsView& g, std::size_t budget_bytes)
      : ctx(device_id),
        oa(g.oa),
        ob(g.ob),
        va(g.va),
        vb(g.vb),
        n_aux(g.n_aux),
        device_memory_budget_bytes(budget_bytes) {
    // Upload in the constructor body behind StreamSyncOnUnwind so partial-init
    // exceptions drain ctx.stream before any CcDeviceBuffer member is freed, and
    // synchronize before returning so caller-owned host spans in g may be freed.
    StreamSyncOnUnwind ctor_guard(ctx.stream);
    d_foo_a = upload_span(g.foo_a, ctx.stream);
    d_fov_a = upload_span(g.fov_a, ctx.stream);
    d_fvv_a = upload_span(g.fvv_a, ctx.stream);
    d_foo_b = upload_span(g.foo_b, ctx.stream);
    d_fov_b = upload_span(g.fov_b, ctx.stream);
    d_fvv_b = upload_span(g.fvv_b, ctx.stream);
    d_goooo_aa = upload_span(g.goooo_aa, ctx.stream);
    d_goooo_bb = upload_span(g.goooo_bb, ctx.stream);
    d_goooo_ab = upload_span(g.goooo_ab, ctx.stream);
    d_gooov_aa = upload_span(g.gooov_aa, ctx.stream);
    d_gooov_bb = upload_span(g.gooov_bb, ctx.stream);
    d_gooov_ab = upload_span(g.gooov_ab, ctx.stream);
    d_gooov_ba = upload_span(g.gooov_ba, ctx.stream);
    d_goovv_aa = upload_span(g.goovv_aa, ctx.stream);
    d_goovv_bb = upload_span(g.goovv_bb, ctx.stream);
    d_goovv_ab = upload_span(g.goovv_ab, ctx.stream);
    d_govov_aa = upload_span(g.govov_aa, ctx.stream);
    d_govov_bb = upload_span(g.govov_bb, ctx.stream);
    d_govov_ab = upload_span(g.govov_ab, ctx.stream);
    d_govov_ba = upload_span(g.govov_ba, ctx.stream);
    d_ba_ov = upload_span(g.ba_ov, ctx.stream);
    d_ba_vv = upload_span(g.ba_vv, ctx.stream);
    d_bb_ov = upload_span(g.bb_ov, ctx.stream);
    d_bb_vv = upload_span(g.bb_vv, ctx.stream);
    d_bar_e = CcDeviceBuffer<double>(1);
    check_cuda(cudaStreamSynchronize(ctx.stream), "UhfCcsdCudaEngine::Impl upload");
    ctor_guard.dismiss();
  }

  ~Impl() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
  }
};

UhfCcsdCudaEngine::UhfCcsdCudaEngine(int device_id, const UccsdIntegralsView& g,
                                     std::size_t device_memory_budget_bytes)
    : impl_(std::make_unique<Impl>(device_id, g, device_memory_budget_bytes)) {}

UhfCcsdCudaEngine::~UhfCcsdCudaEngine() noexcept {
  if (impl_) {
    (void)cudaStreamSynchronize(impl_->ctx.stream);
  }
  generativeqc::tensor::release_thread_ozaki_workspace();
  impl_.reset();
}

std::size_t UhfCcsdCudaEngine::estimate_device_bytes(const UccsdIntegralsView& g,
                                                     std::size_t aux_tile, bool with_forces,
                                                     bool with_triples) noexcept {
  namespace core_aot = generativeqc::cc::df_uccsd_core_cuda_aot;
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_cuda_aot;
  namespace ss_aot = generativeqc::cc::uhf_triples_ss_cuda_aot;
  namespace aab_aot = generativeqc::cc::uhf_triples_aab_cuda_aot;

  const std::size_t oa = g.oa, ob = g.ob, va = g.va, vb = g.vb, n_aux = g.n_aux;
  const std::size_t slice_max = std::min(aux_tile, n_aux);
  const std::size_t int_elems =
      g.foo_a.size() + g.fov_a.size() + g.fvv_a.size() + g.foo_b.size() + g.fov_b.size() +
      g.fvv_b.size() + g.goooo_aa.size() + g.goooo_bb.size() + g.goooo_ab.size() +
      g.gooov_aa.size() + g.gooov_bb.size() + g.gooov_ab.size() + g.gooov_ba.size() +
      g.goovv_aa.size() + g.goovv_bb.size() + g.goovv_ab.size() + g.govov_aa.size() +
      g.govov_bb.size() + g.govov_ab.size() + g.govov_ba.size() + g.ba_ov.size() + g.ba_vv.size() +
      g.bb_ov.size() + g.bb_vv.size() + 1;
  const std::size_t doubles_elems = oa * oa * va * va + ob * ob * vb * vb + oa * ob * va * vb;
  const std::size_t amp_elems = oa * va + ob * vb + doubles_elems;
  // When n_aux > 0, eval_residuals allocates d_tau_{aa,ab,bb} inside Impl and keeps them resident
  // across subsequent VJP and triples calls on the same engine.
  const std::size_t tau_elems = (n_aux > 0) ? doubles_elems : 0;

  std::size_t arena_elems = core_aot::df_uccsd_core_primal_arena_elements(oa, ob, va, vb, 0);
  if (n_aux > 0) {
    arena_elems = std::max(
        arena_elems, core_aot::df_uccsd_ovvv_tile_primal_arena_elements(oa, ob, va, vb, slice_max));
    arena_elems = std::max(
        arena_elems, ladder_aot::ucc_df_ladder_primal_arena_elements(oa, ob, va, vb, slice_max));
  }
  if (with_forces) {
    arena_elems =
        std::max(arena_elems, core_aot::df_uccsd_core_amp_vjp_arena_elements(oa, ob, va, vb, 0));
    arena_elems =
        std::max(arena_elems, core_aot::df_uccsd_core_param_vjp_arena_elements(oa, ob, va, vb, 0));
    if (n_aux > 0) {
      arena_elems = std::max(arena_elems, core_aot::df_uccsd_ovvv_tile_amp_vjp_arena_elements(
                                              oa, ob, va, vb, slice_max));
      arena_elems = std::max(
          arena_elems, ladder_aot::ucc_df_ladder_tau_vjp_arena_elements(oa, ob, va, vb, slice_max));
      arena_elems = std::max(arena_elems, core_aot::df_uccsd_ovvv_tile_factor_vjp_arena_elements(
                                              oa, ob, va, vb, slice_max));
      arena_elems = std::max(arena_elems, ladder_aot::ucc_df_ladder_factor_vjp_arena_elements(
                                              oa, ob, va, vb, slice_max));
    }
  }

  std::size_t stage_extra_elems =
      (with_forces ? 5 : 2) * amp_elems + tau_elems + (with_forces ? int_elems : 0);
  if (with_triples) {
    if (oa >= 3 && va > 0) {
      arena_elems = std::max(arena_elems, ss_aot::uhf_triple_ss_primal_arena_elements(oa, va));
      if (with_forces) {
        arena_elems = std::max(arena_elems, ss_aot::uhf_triple_ss_vjp_arena_elements(oa, va));
      }
    }
    if (ob >= 3 && vb > 0) {
      arena_elems = std::max(arena_elems, ss_aot::uhf_triple_ss_primal_arena_elements(ob, vb));
      if (with_forces) {
        arena_elems = std::max(arena_elems, ss_aot::uhf_triple_ss_vjp_arena_elements(ob, vb));
      }
    }
    if (oa >= 2 && ob >= 1 && va > 0 && vb > 0) {
      arena_elems =
          std::max(arena_elems, aab_aot::uhf_triple_aab_primal_arena_elements(oa, ob, va, vb));
      if (with_forces) {
        arena_elems =
            std::max(arena_elems, aab_aot::uhf_triple_aab_vjp_arena_elements(oa, ob, va, vb));
      }
    }
    if (ob >= 2 && oa >= 1 && vb > 0 && va > 0) {
      arena_elems =
          std::max(arena_elems, aab_aot::uhf_triple_aab_primal_arena_elements(ob, oa, vb, va));
      if (with_forces) {
        arena_elems =
            std::max(arena_elems, aab_aot::uhf_triple_aab_vjp_arena_elements(ob, oa, vb, va));
      }
    }
    const std::size_t vmax = std::max(va, vb);
    const std::size_t s2ab = oa * ob * va * vb;
    std::size_t channel_extra = 0;
    if (oa >= 3 && va >= 3) {
      const std::size_t n_aaa = (oa * (oa - 1) * (oa - 2)) / 6;
      const std::size_t ch = (with_forces ? 5 : 3) * (va * va * va) + (with_forces ? 2 : 1) * n_aaa;
      channel_extra = std::max(channel_extra, ch);
    }
    if (ob >= 3 && vb >= 3) {
      const std::size_t n_bbb = (ob * (ob - 1) * (ob - 2)) / 6;
      const std::size_t ch = (with_forces ? 5 : 3) * (vb * vb * vb) + (with_forces ? 2 : 1) * n_bbb;
      channel_extra = std::max(channel_extra, ch);
    }
    if (oa >= 2 && ob >= 1 && va >= 2 && vb >= 1) {
      const std::size_t n_aab = (oa * (oa - 1) / 2) * ob;
      // Live mixed-spin slabs: d_gaa_i/j (2*va^3), d_gab_i/j (2*va*vb^2), d_gba_k (va^2*vb),
      // plus reverse d_bgaa_i/j and d_bgab_i/j, plus d_t2_mn_by_k / d_bt2_mn_by_k and d_eo_sum/d_w.
      const std::size_t slabs = (with_forces ? 4 : 2) * (va * va * va) +
                                (with_forces ? 4 : 2) * (va * vb * vb) + (va * va * vb);
      const std::size_t ch = slabs + (with_forces ? 2 : 1) * (s2ab + n_aab);
      channel_extra = std::max(channel_extra, ch);
    }
    if (ob >= 2 && oa >= 1 && vb >= 2 && va >= 1) {
      const std::size_t n_abb = (ob * (ob - 1) / 2) * oa;
      // Same mixed-spin slabs with alpha<->beta swapped, plus outer d_t2ba/d_goovv_ba
      // (+ d_bt2_ba/d_bgoovv_ba in reverse) alongside d_t2_mn_by_k (+ d_bt2_mn_by_k).
      const std::size_t slabs = (with_forces ? 4 : 2) * (vb * vb * vb) +
                                (with_forces ? 4 : 2) * (vb * va * va) + (vb * vb * va);
      const std::size_t ch = slabs + (with_forces ? 6 : 3) * s2ab + (with_forces ? 2 : 1) * n_abb;
      channel_extra = std::max(channel_extra, ch);
    }
    const std::size_t triples_scratch_elems =
        (with_forces ? 2 : 1) * (vmax * vmax * vmax) + oa + ob + va + vb + 4 + channel_extra +
        (with_forces ? (amp_elems + int_elems + oa + ob + va + vb) : 0);
    stage_extra_elems = std::max(stage_extra_elems, triples_scratch_elems + amp_elems + tau_elems);
  }

  constexpr std::size_t kFixedOverheadBytes =
      tensor::CudaContractionContext::kOptionalWorkspaceBytes + sizeof(int);
  const std::size_t total_elems = int_elems + arena_elems + stage_extra_elems;
  if (total_elems >
      (std::numeric_limits<std::size_t>::max() - kFixedOverheadBytes) / sizeof(double)) {
    return std::numeric_limits<std::size_t>::max();
  }
  return total_elems * sizeof(double) + kFixedOverheadBytes;
}

void UhfCcsdCudaEngine::eval_residuals(std::span<const double> t1a, std::span<const double> t1b,
                                       std::span<const double> t2aa, std::span<const double> t2ab,
                                       std::span<const double> t2bb, std::size_t aux_tile,
                                       double& e_conv_out, std::vector<double>& r1a,
                                       std::vector<double>& r1b, std::vector<double>& r2aa,
                                       std::vector<double>& r2ab, std::vector<double>& r2bb,
                                       std::size_t& work_acc) {
  namespace core_aot = generativeqc::cc::df_uccsd_core_cuda_aot;
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_cuda_aot;
  auto& st = *impl_;
  const auto hplan = st.select_hoist_plan(/*fp32_aux=*/false, /*is_vjp=*/false, /*do_p=*/false);
  if (hplan.q_aux >= 1) {
    st.run_hoisted_primal(t1a, t1b, t2aa, t2ab, t2bb, /*fp32_aux=*/false, hplan, e_conv_out, r1a,
                          r1b, r2aa, r2ab, r2bb, work_acc);
    return;
  }
  const std::size_t oa = st.oa, ob = st.ob, va = st.va, vb = st.vb, n_aux = st.n_aux;
  const std::size_t s1a = oa * va, s1b = ob * vb;
  const std::size_t s2aa = oa * oa * va * va, s2ab = oa * ob * va * vb, s2bb = ob * ob * vb * vb;

  // Declare all host and local device buffers before sync_guard so exception
  // unwinding always drains st.ctx.stream before any buffer is freed.
  std::vector<double> e_host(1, 0.0);
  std::vector<double> tau_aa, tau_ab, tau_bb;
  CcDeviceBuffer<double> d_r1a, d_r1b, d_r2aa, d_r2ab, d_r2bb;
  StreamSyncOnUnwind sync_guard(st.ctx.stream);

  upload_into(st.d_t1a, t1a, st.ctx.stream);
  upload_into(st.d_t1b, t1b, st.ctx.stream);
  upload_into(st.d_t2aa, t2aa, st.ctx.stream);
  upload_into(st.d_t2ab, t2ab, st.ctx.stream);
  upload_into(st.d_t2bb, t2bb, st.ctx.stream);

  const std::size_t slice_max = std::min(aux_tile, n_aux);
  std::size_t need_arena = core_aot::df_uccsd_core_primal_arena_elements(oa, ob, va, vb, 0);
  if (n_aux > 0) {
    need_arena = std::max(
        need_arena, core_aot::df_uccsd_ovvv_tile_primal_arena_elements(oa, ob, va, vb, slice_max));
    need_arena = std::max(
        need_arena, ladder_aot::ucc_df_ladder_primal_arena_elements(oa, ob, va, vb, slice_max));
  }
  st.d_arena.ensure_capacity(need_arena);

  d_r1a = make_zero_buf(s1a, st.ctx.stream);
  d_r1b = make_zero_buf(s1b, st.ctx.stream);
  d_r2aa = make_zero_buf(s2aa, st.ctx.stream);
  d_r2ab = make_zero_buf(s2ab, st.ctx.stream);
  d_r2bb = make_zero_buf(s2bb, st.ctx.stream);

  core_aot::df_uccsd_core_primal_Inputs cin{};
  cin.foo_a = st.d_foo_a.data();
  cin.foo_b = st.d_foo_b.data();
  cin.fov_a = st.d_fov_a.data();
  cin.fov_b = st.d_fov_b.data();
  cin.fvv_a = st.d_fvv_a.data();
  cin.fvv_b = st.d_fvv_b.data();
  cin.goooo_aa = st.d_goooo_aa.data();
  cin.goooo_ab = st.d_goooo_ab.data();
  cin.goooo_bb = st.d_goooo_bb.data();
  cin.gooov_aa = st.d_gooov_aa.data();
  cin.gooov_ab = st.d_gooov_ab.data();
  cin.gooov_ba = st.d_gooov_ba.data();
  cin.gooov_bb = st.d_gooov_bb.data();
  cin.goovv_aa = st.d_goovv_aa.data();
  cin.goovv_ab = st.d_goovv_ab.data();
  cin.goovv_bb = st.d_goovv_bb.data();
  cin.govov_aa = st.d_govov_aa.data();
  cin.govov_ab = st.d_govov_ab.data();
  cin.govov_ba = st.d_govov_ba.data();
  cin.govov_bb = st.d_govov_bb.data();
  cin.t1a = st.d_t1a.data();
  cin.t1b = st.d_t1b.data();
  cin.t2aa = st.d_t2aa.data();
  cin.t2ab = st.d_t2ab.data();
  cin.t2bb = st.d_t2bb.data();
  const auto cout = core_aot::run_df_uccsd_core_primal_cuda(
      oa, ob, va, vb, 0, cin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
      st.ctx.stream, st.ctx.d_nonfinite.data());
  work_acc += core_aot::df_uccsd_core_primal_contraction_work(oa, ob, va, vb, 0);

  download_into(e_host, cout.correlation_energy, st.ctx.stream);
  launch_axpy(d_r1a.data(), cout.r1a, s1a, st.ctx.stream);
  launch_axpy(d_r1b.data(), cout.r1b, s1b, st.ctx.stream);
  launch_axpy(d_r2aa.data(), cout.r2aa, s2aa, st.ctx.stream);
  launch_axpy(d_r2ab.data(), cout.r2ab, s2ab, st.ctx.stream);
  launch_axpy(d_r2bb.data(), cout.r2bb, s2bb, st.ctx.stream);

  if (n_aux > 0) {
    build_uhf_tau_host(oa, ob, va, vb, t1a, t1b, t2aa, t2ab, t2bb, tau_aa, tau_ab, tau_bb);
    upload_into(st.d_tau_aa, tau_aa, st.ctx.stream);
    upload_into(st.d_tau_ab, tau_ab, st.ctx.stream);
    upload_into(st.d_tau_bb, tau_bb, st.ctx.stream);

    for (std::size_t p0 = 0; p0 < n_aux; p0 += aux_tile) {
      const std::size_t ps = std::min(aux_tile, n_aux - p0);
      core_aot::df_uccsd_ovvv_tile_primal_Inputs oin{};
      oin.ba_ov = st.d_ba_ov.data() + p0 * s1a;
      oin.ba_vv = st.d_ba_vv.data() + p0 * va * va;
      oin.bb_ov = st.d_bb_ov.data() + p0 * s1b;
      oin.bb_vv = st.d_bb_vv.data() + p0 * vb * vb;
      oin.t1a = st.d_t1a.data();
      oin.t1b = st.d_t1b.data();
      oin.t2aa = st.d_t2aa.data();
      oin.t2ab = st.d_t2ab.data();
      oin.t2bb = st.d_t2bb.data();
      const auto oout = core_aot::run_df_uccsd_ovvv_tile_primal_cuda(
          oa, ob, va, vb, ps, oin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
          st.ctx.stream, st.ctx.d_nonfinite.data());
      work_acc += core_aot::df_uccsd_ovvv_tile_primal_contraction_work(oa, ob, va, vb, ps);
      launch_axpy(d_r1a.data(), oout.r1a, s1a, st.ctx.stream);
      launch_axpy(d_r1b.data(), oout.r1b, s1b, st.ctx.stream);
      launch_axpy(d_r2aa.data(), oout.r2aa, s2aa, st.ctx.stream);
      launch_axpy(d_r2ab.data(), oout.r2ab, s2ab, st.ctx.stream);
      launch_axpy(d_r2bb.data(), oout.r2bb, s2bb, st.ctx.stream);

      ladder_aot::ucc_df_ladder_primal_Inputs lin{};
      lin.fit_left_alpha = st.d_ba_vv.data() + p0 * va * va;
      lin.fit_left_beta = st.d_bb_vv.data() + p0 * vb * vb;
      lin.raw_right_alpha = st.d_ba_vv.data() + p0 * va * va;
      lin.raw_right_beta = st.d_bb_vv.data() + p0 * vb * vb;
      lin.tau_aa = st.d_tau_aa.data();
      lin.tau_ab = st.d_tau_ab.data();
      lin.tau_bb = st.d_tau_bb.data();
      const auto lout = ladder_aot::run_ucc_df_ladder_primal_cuda(
          oa, ob, va, vb, ps, lin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
          st.ctx.stream, st.ctx.d_nonfinite.data());
      work_acc += ladder_aot::ucc_df_ladder_primal_contraction_work(oa, ob, va, vb, ps);
      launch_axpy(d_r2aa.data(), lout.r2aa, s2aa, st.ctx.stream);
      launch_axpy(d_r2ab.data(), lout.r2ab, s2ab, st.ctx.stream);
      launch_axpy(d_r2bb.data(), lout.r2bb, s2bb, st.ctx.stream);
    }
  }

  r1a.assign(s1a, 0.0);
  r1b.assign(s1b, 0.0);
  r2aa.assign(s2aa, 0.0);
  r2ab.assign(s2ab, 0.0);
  r2bb.assign(s2bb, 0.0);
  download_into(r1a, d_r1a.data(), st.ctx.stream);
  download_into(r1b, d_r1b.data(), st.ctx.stream);
  download_into(r2aa, d_r2aa.data(), st.ctx.stream);
  download_into(r2ab, d_r2ab.data(), st.ctx.stream);
  download_into(r2bb, d_r2bb.data(), st.ctx.stream);
  st.ctx.sync_and_check_finite("UhfCcsdCudaEngine::eval_residuals");
  sync_guard.dismiss();
  e_conv_out = e_host[0];
}

bool UhfCcsdCudaEngine::eval_residuals_fp32_virtual(
    std::span<const double> t1a, std::span<const double> t1b, std::span<const double> t2aa,
    std::span<const double> t2ab, std::span<const double> t2bb, std::size_t aux_tile,
    double& e_conv_out, std::vector<double>& r1a, std::vector<double>& r1b,
    std::vector<double>& r2aa, std::vector<double>& r2ab, std::vector<double>& r2bb,
    std::size_t& work_acc) {
  (void)aux_tile;
  auto& st = *impl_;
  try {
    const auto hplan = st.select_hoist_plan(/*fp32_aux=*/true, /*is_vjp=*/false, /*do_p=*/false);
    if (hplan.q_aux == 0) {
      st.release_fp32_cache();
      return false;
    }
    st.run_hoisted_primal(t1a, t1b, t2aa, t2ab, t2bb, /*fp32_aux=*/true, hplan, e_conv_out, r1a,
                          r1b, r2aa, r2ab, r2bb, work_acc);
    return true;
  } catch (...) {
    (void)cudaGetLastError();
    if (st.ctx.stream != nullptr && st.ctx.d_nonfinite.data() != nullptr) {
      (void)cudaMemsetAsync(st.ctx.d_nonfinite.data(), 0, sizeof(int), st.ctx.stream);
      (void)cudaStreamSynchronize(st.ctx.stream);
    }
    st.release_fp32_cache();
    return false;
  }
}

bool UhfCcsdCudaEngine::eval_residuals_fp32_delta_anchored(
    std::span<const double> t1a, std::span<const double> t1b, std::span<const double> t2aa,
    std::span<const double> t2ab, std::span<const double> t2bb, std::size_t aux_tile,
    double& e_conv_out, std::vector<double>& r1a, std::vector<double>& r1b,
    std::vector<double>& r2aa, std::vector<double>& r2ab, std::vector<double>& r2bb,
    std::size_t& work_acc) {
  (void)aux_tile;
  auto& st = *impl_;
  if (!st.anchor_ready) return false;
  try {
    const auto hplan = st.select_hoist_plan(/*fp32_aux=*/false, /*is_vjp=*/false, /*do_p=*/false,
                                            /*delta_anchored=*/true);
    if (hplan.q_aux == 0) return false;
    st.run_hoisted_primal(t1a, t1b, t2aa, t2ab, t2bb, /*fp32_aux=*/false, hplan, e_conv_out, r1a,
                          r1b, r2aa, r2ab, r2bb, work_acc, /*delta_anchored=*/true);
    return true;
  } catch (const DeviceNonfinite&) {
    (void)cudaGetLastError();
    if (st.ctx.stream != nullptr && st.ctx.d_nonfinite.data() != nullptr) {
      (void)cudaMemsetAsync(st.ctx.d_nonfinite.data(), 0, sizeof(int), st.ctx.stream);
      (void)cudaStreamSynchronize(st.ctx.stream);
    }
    st.release_fp32_cache();
    throw;
  } catch (...) {
    (void)cudaGetLastError();
    if (st.ctx.stream != nullptr && st.ctx.d_nonfinite.data() != nullptr) {
      (void)cudaMemsetAsync(st.ctx.d_nonfinite.data(), 0, sizeof(int), st.ctx.stream);
      (void)cudaStreamSynchronize(st.ctx.stream);
    }
    st.release_fp32_cache();
    return false;
  }
}

void UhfCcsdCudaEngine::release_fp32_cache() noexcept { impl_->release_fp32_cache(); }

void UhfCcsdCudaEngine::eval_residual_vjp(
    std::span<const double> t1a, std::span<const double> t1b, std::span<const double> t2aa,
    std::span<const double> t2ab, std::span<const double> t2bb, double bar_energy,
    std::span<const double> bar_r1a, std::span<const double> bar_r1b,
    std::span<const double> bar_r2aa, std::span<const double> bar_r2ab,
    std::span<const double> bar_r2bb, std::size_t aux_tile, std::vector<double>& bar_t1a,
    std::vector<double>& bar_t1b, std::vector<double>& bar_t2aa, std::vector<double>& bar_t2ab,
    std::vector<double>& bar_t2bb, UccsdIntegralCotangentsView* bg, std::size_t& work_acc,
    bool packed_lambda, bool parameters_only) {
  if (parameters_only && (!bg || bar_energy != 0.0 || packed_lambda)) {
    throw std::invalid_argument("UHF parameter-only VJP requires a residual and integral outputs");
  }
  const auto discard_amplitudes = [&] {
    bar_t1a.clear();
    bar_t1b.clear();
    bar_t2aa.clear();
    bar_t2ab.clear();
    bar_t2bb.clear();
  };
  namespace core_aot = generativeqc::cc::df_uccsd_core_cuda_aot;
  namespace ladder_aot = generativeqc::cc::ucc_df_ladder_cuda_aot;
  auto& st = *impl_;
  if (bg != nullptr) {
    st.release_lambda_fp32_cache();
    st.release_resident_vvvv_cache();
  }
  const auto hplan = st.select_hoist_plan(/*fp32_aux=*/false, /*is_vjp=*/true, bg != nullptr);
  if (hplan.q_aux >= 1) {
    const bool packed_ladder = packed_lambda && bg == nullptr &&
                               use_large_uhf_ccsd_primal(st.oa, st.ob, st.va, st.vb) &&
                               ((st.oa >= 2 && st.va >= 2) || (st.ob >= 2 && st.vb >= 2) ||
                                (st.oa > 0 && st.ob > 0 && st.va > 0 && st.vb > 0));
    st.run_hoisted_vjp(t1a, t1b, t2aa, t2ab, t2bb, bar_energy, bar_r1a, bar_r1b, bar_r2aa, bar_r2ab,
                       bar_r2bb, hplan, bar_t1a, bar_t1b, bar_t2aa, bar_t2ab, bar_t2bb, bg,
                       work_acc, packed_ladder, !parameters_only);
    if (parameters_only) discard_amplitudes();
    if (packed_ladder && F12Profiler::enabled()) {
      F12Profiler::instance().record_hierarchical("uhf_lambda_packed_ladder", 0.0, 0.0, false);
    }
    return;
  }
  st.release_hoist_scratch();
  const std::size_t oa = st.oa, ob = st.ob, va = st.va, vb = st.vb, n_aux = st.n_aux;
  const std::size_t s1a = oa * va, s1b = ob * vb;
  const std::size_t s2aa = oa * oa * va * va, s2ab = oa * ob * va * vb, s2bb = ob * ob * vb * vb;
  const bool do_p = (bg != nullptr);

  // Declare all local host and device DMA buffers before entry_sync_guard so
  // exception unwinding drains st.ctx.stream before freeing any buffer.
  std::vector<double> h_foo_a, h_foo_b, h_fov_a, h_fov_b, h_fvv_a, h_fvv_b;
  std::vector<double> h_goooo_aa, h_goooo_ab, h_goooo_bb;
  std::vector<double> h_gooov_aa, h_gooov_ab, h_gooov_ba, h_gooov_bb;
  std::vector<double> h_goovv_aa, h_goovv_ab, h_goovv_bb;
  std::vector<double> h_govov_aa, h_govov_ab, h_govov_ba, h_govov_bb;
  std::vector<double> tau_aa, tau_ab, tau_bb;
  std::vector<double> bar_tau_aa, bar_tau_ab, bar_tau_bb;
  std::vector<double> h_bba_ov, h_bba_vv, h_bbb_ov, h_bbb_vv;
  CcDeviceBuffer<double> d_bt1a, d_bt1b, d_bt2aa, d_bt2ab, d_bt2bb;
  CcDeviceBuffer<double> d_bar_tau_aa, d_bar_tau_ab, d_bar_tau_bb;
  CcDeviceBuffer<double> d_bar_ba_ov, d_bar_ba_vv, d_bar_bb_ov, d_bar_bb_vv;
  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1a, t1a, st.ctx.stream);
  upload_into(st.d_t1b, t1b, st.ctx.stream);
  upload_into(st.d_t2aa, t2aa, st.ctx.stream);
  upload_into(st.d_t2ab, t2ab, st.ctx.stream);
  upload_into(st.d_t2bb, t2bb, st.ctx.stream);
  upload_into(st.d_br1a, bar_r1a, st.ctx.stream);
  upload_into(st.d_br1b, bar_r1b, st.ctx.stream);
  upload_into(st.d_br2aa, bar_r2aa, st.ctx.stream);
  upload_into(st.d_br2ab, bar_r2ab, st.ctx.stream);
  upload_into(st.d_br2bb, bar_r2bb, st.ctx.stream);
  // Upload scalar bar_energy synchronously so the stack parameter is never read asynchronously.
  check_cuda(cudaMemcpy(st.d_bar_e.data(), &bar_energy, sizeof(double), cudaMemcpyHostToDevice),
             "cudaMemcpy bar_energy");

  const std::size_t slice_max = std::min(aux_tile, n_aux);
  std::size_t need_arena = core_aot::df_uccsd_core_amp_vjp_arena_elements(oa, ob, va, vb, 0);
  if (do_p) {
    need_arena =
        std::max(need_arena, core_aot::df_uccsd_core_param_vjp_arena_elements(oa, ob, va, vb, 0));
  }
  if (n_aux > 0) {
    need_arena = std::max(
        need_arena, core_aot::df_uccsd_ovvv_tile_amp_vjp_arena_elements(oa, ob, va, vb, slice_max));
    need_arena = std::max(
        need_arena, ladder_aot::ucc_df_ladder_tau_vjp_arena_elements(oa, ob, va, vb, slice_max));
    if (do_p) {
      need_arena = std::max(need_arena, core_aot::df_uccsd_ovvv_tile_factor_vjp_arena_elements(
                                            oa, ob, va, vb, slice_max));
      need_arena = std::max(need_arena, ladder_aot::ucc_df_ladder_factor_vjp_arena_elements(
                                            oa, ob, va, vb, slice_max));
    }
  }
  st.d_arena.ensure_capacity(need_arena);

  d_bt1a = make_zero_buf(s1a, st.ctx.stream);
  d_bt1b = make_zero_buf(s1b, st.ctx.stream);
  d_bt2aa = make_zero_buf(s2aa, st.ctx.stream);
  d_bt2ab = make_zero_buf(s2ab, st.ctx.stream);
  d_bt2bb = make_zero_buf(s2bb, st.ctx.stream);

  {
    core_aot::df_uccsd_core_amp_vjp_Inputs ain{};
    ain.bar_correlation_energy = st.d_bar_e.data();
    ain.bar_r1a = st.d_br1a.data();
    ain.bar_r1b = st.d_br1b.data();
    ain.bar_r2aa = st.d_br2aa.data();
    ain.bar_r2ab = st.d_br2ab.data();
    ain.bar_r2bb = st.d_br2bb.data();
    ain.foo_a = st.d_foo_a.data();
    ain.foo_b = st.d_foo_b.data();
    ain.fov_a = st.d_fov_a.data();
    ain.fov_b = st.d_fov_b.data();
    ain.fvv_a = st.d_fvv_a.data();
    ain.fvv_b = st.d_fvv_b.data();
    ain.goooo_aa = st.d_goooo_aa.data();
    ain.goooo_ab = st.d_goooo_ab.data();
    ain.goooo_bb = st.d_goooo_bb.data();
    ain.gooov_aa = st.d_gooov_aa.data();
    ain.gooov_ab = st.d_gooov_ab.data();
    ain.gooov_ba = st.d_gooov_ba.data();
    ain.gooov_bb = st.d_gooov_bb.data();
    ain.goovv_aa = st.d_goovv_aa.data();
    ain.goovv_ab = st.d_goovv_ab.data();
    ain.goovv_bb = st.d_goovv_bb.data();
    ain.govov_aa = st.d_govov_aa.data();
    ain.govov_ab = st.d_govov_ab.data();
    ain.govov_ba = st.d_govov_ba.data();
    ain.govov_bb = st.d_govov_bb.data();
    ain.t1a = st.d_t1a.data();
    ain.t1b = st.d_t1b.data();
    ain.t2aa = st.d_t2aa.data();
    ain.t2ab = st.d_t2ab.data();
    ain.t2bb = st.d_t2bb.data();
    const auto aout = core_aot::run_df_uccsd_core_amp_vjp_cuda(
        oa, ob, va, vb, 0, ain, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
        st.ctx.stream, st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_uccsd_core_amp_vjp_contraction_work(oa, ob, va, vb, 0);
    launch_axpy(d_bt1a.data(), aout.bar_t1a, s1a, st.ctx.stream);
    launch_axpy(d_bt1b.data(), aout.bar_t1b, s1b, st.ctx.stream);
    launch_axpy(d_bt2aa.data(), aout.bar_t2aa, s2aa, st.ctx.stream);
    launch_axpy(d_bt2ab.data(), aout.bar_t2ab, s2ab, st.ctx.stream);
    launch_axpy(d_bt2bb.data(), aout.bar_t2bb, s2bb, st.ctx.stream);
  }

  if (do_p) {
    core_aot::df_uccsd_core_param_vjp_Inputs pin{};
    pin.bar_correlation_energy = st.d_bar_e.data();
    pin.bar_r1a = st.d_br1a.data();
    pin.bar_r1b = st.d_br1b.data();
    pin.bar_r2aa = st.d_br2aa.data();
    pin.bar_r2ab = st.d_br2ab.data();
    pin.bar_r2bb = st.d_br2bb.data();
    pin.t1a = st.d_t1a.data();
    pin.t1b = st.d_t1b.data();
    pin.t2aa = st.d_t2aa.data();
    pin.t2ab = st.d_t2ab.data();
    pin.t2bb = st.d_t2bb.data();
    const auto pout = core_aot::run_df_uccsd_core_param_vjp_cuda(
        oa, ob, va, vb, 0, pin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
        st.ctx.stream, st.ctx.d_nonfinite.data());
    work_acc += core_aot::df_uccsd_core_param_vjp_contraction_work(oa, ob, va, vb, 0);
    auto dl = [&](std::vector<double>& h, const double* d, std::size_t n) {
      h.assign(n, 0.0);
      download_into(h, d, st.ctx.stream);
    };
    dl(h_foo_a, pout.bar_foo_a, bg->bar_foo_a.size());
    dl(h_foo_b, pout.bar_foo_b, bg->bar_foo_b.size());
    dl(h_fov_a, pout.bar_fov_a, bg->bar_fov_a.size());
    dl(h_fov_b, pout.bar_fov_b, bg->bar_fov_b.size());
    dl(h_fvv_a, pout.bar_fvv_a, bg->bar_fvv_a.size());
    dl(h_fvv_b, pout.bar_fvv_b, bg->bar_fvv_b.size());
    dl(h_goooo_aa, pout.bar_goooo_aa, bg->bar_goooo_aa.size());
    dl(h_goooo_ab, pout.bar_goooo_ab, bg->bar_goooo_ab.size());
    dl(h_goooo_bb, pout.bar_goooo_bb, bg->bar_goooo_bb.size());
    dl(h_gooov_aa, pout.bar_gooov_aa, bg->bar_gooov_aa.size());
    dl(h_gooov_ab, pout.bar_gooov_ab, bg->bar_gooov_ab.size());
    dl(h_gooov_ba, pout.bar_gooov_ba, bg->bar_gooov_ba.size());
    dl(h_gooov_bb, pout.bar_gooov_bb, bg->bar_gooov_bb.size());
    dl(h_goovv_aa, pout.bar_goovv_aa, bg->bar_goovv_aa.size());
    dl(h_goovv_ab, pout.bar_goovv_ab, bg->bar_goovv_ab.size());
    dl(h_goovv_bb, pout.bar_goovv_bb, bg->bar_goovv_bb.size());
    dl(h_govov_aa, pout.bar_govov_aa, bg->bar_govov_aa.size());
    dl(h_govov_ab, pout.bar_govov_ab, bg->bar_govov_ab.size());
    dl(h_govov_ba, pout.bar_govov_ba, bg->bar_govov_ba.size());
    dl(h_govov_bb, pout.bar_govov_bb, bg->bar_govov_bb.size());
  }

  d_bar_tau_aa = make_zero_buf(s2aa, st.ctx.stream);
  d_bar_tau_ab = make_zero_buf(s2ab, st.ctx.stream);
  d_bar_tau_bb = make_zero_buf(s2bb, st.ctx.stream);
  if (do_p && n_aux > 0) {
    d_bar_ba_ov = make_zero_buf(n_aux * s1a, st.ctx.stream);
    d_bar_ba_vv = make_zero_buf(n_aux * va * va, st.ctx.stream);
    d_bar_bb_ov = make_zero_buf(n_aux * s1b, st.ctx.stream);
    d_bar_bb_vv = make_zero_buf(n_aux * vb * vb, st.ctx.stream);
    build_uhf_tau_host(oa, ob, va, vb, t1a, t1b, t2aa, t2ab, t2bb, tau_aa, tau_ab, tau_bb);
    upload_into(st.d_tau_aa, tau_aa, st.ctx.stream);
    upload_into(st.d_tau_ab, tau_ab, st.ctx.stream);
    upload_into(st.d_tau_bb, tau_bb, st.ctx.stream);
  }

  if (n_aux > 0) {
    for (std::size_t p0 = 0; p0 < n_aux; p0 += aux_tile) {
      const std::size_t ps = std::min(aux_tile, n_aux - p0);
      // 1. Auxiliary-tiled ovvv amplitude VJP
      {
        core_aot::df_uccsd_ovvv_tile_amp_vjp_Inputs oin{};
        oin.ba_ov = st.d_ba_ov.data() + p0 * s1a;
        oin.ba_vv = st.d_ba_vv.data() + p0 * va * va;
        oin.bar_r1a = st.d_br1a.data();
        oin.bar_r1b = st.d_br1b.data();
        oin.bar_r2aa = st.d_br2aa.data();
        oin.bar_r2ab = st.d_br2ab.data();
        oin.bar_r2bb = st.d_br2bb.data();
        oin.bb_ov = st.d_bb_ov.data() + p0 * s1b;
        oin.bb_vv = st.d_bb_vv.data() + p0 * vb * vb;
        oin.t1a = st.d_t1a.data();
        oin.t1b = st.d_t1b.data();
        oin.t2aa = st.d_t2aa.data();
        oin.t2ab = st.d_t2ab.data();
        oin.t2bb = st.d_t2bb.data();
        const auto oout = core_aot::run_df_uccsd_ovvv_tile_amp_vjp_cuda(
            oa, ob, va, vb, ps, oin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_uccsd_ovvv_tile_amp_vjp_contraction_work(oa, ob, va, vb, ps);
        launch_axpy(d_bt1a.data(), oout.bar_t1a, s1a, st.ctx.stream);
        launch_axpy(d_bt1b.data(), oout.bar_t1b, s1b, st.ctx.stream);
        launch_axpy(d_bt2aa.data(), oout.bar_t2aa, s2aa, st.ctx.stream);
        launch_axpy(d_bt2ab.data(), oout.bar_t2ab, s2ab, st.ctx.stream);
        launch_axpy(d_bt2bb.data(), oout.bar_t2bb, s2bb, st.ctx.stream);
      }
      if (do_p) {
        core_aot::df_uccsd_ovvv_tile_factor_vjp_Inputs fin{};
        fin.ba_ov = st.d_ba_ov.data() + p0 * s1a;
        fin.ba_vv = st.d_ba_vv.data() + p0 * va * va;
        fin.bar_r1a = st.d_br1a.data();
        fin.bar_r1b = st.d_br1b.data();
        fin.bar_r2aa = st.d_br2aa.data();
        fin.bar_r2ab = st.d_br2ab.data();
        fin.bar_r2bb = st.d_br2bb.data();
        fin.bb_ov = st.d_bb_ov.data() + p0 * s1b;
        fin.bb_vv = st.d_bb_vv.data() + p0 * vb * vb;
        fin.t1a = st.d_t1a.data();
        fin.t1b = st.d_t1b.data();
        fin.t2aa = st.d_t2aa.data();
        fin.t2ab = st.d_t2ab.data();
        fin.t2bb = st.d_t2bb.data();
        const auto fout = core_aot::run_df_uccsd_ovvv_tile_factor_vjp_cuda(
            oa, ob, va, vb, ps, fin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += core_aot::df_uccsd_ovvv_tile_factor_vjp_contraction_work(oa, ob, va, vb, ps);
        launch_axpy(d_bar_ba_ov.data() + p0 * s1a, fout.bar_ba_ov, ps * s1a, st.ctx.stream);
        launch_axpy(d_bar_ba_vv.data() + p0 * va * va, fout.bar_ba_vv, ps * va * va, st.ctx.stream);
        launch_axpy(d_bar_bb_ov.data() + p0 * s1b, fout.bar_bb_ov, ps * s1b, st.ctx.stream);
        launch_axpy(d_bar_bb_vv.data() + p0 * vb * vb, fout.bar_bb_vv, ps * vb * vb, st.ctx.stream);
      }

      // 2. Auxiliary-tiled bare 4-virtual DF ladder tau & factor VJPs
      {
        ladder_aot::ucc_df_ladder_tau_vjp_Inputs lin{};
        lin.bar_r2aa = st.d_br2aa.data();
        lin.bar_r2ab = st.d_br2ab.data();
        lin.bar_r2bb = st.d_br2bb.data();
        lin.fit_left_alpha = st.d_ba_vv.data() + p0 * va * va;
        lin.fit_left_beta = st.d_bb_vv.data() + p0 * vb * vb;
        lin.raw_right_alpha = st.d_ba_vv.data() + p0 * va * va;
        lin.raw_right_beta = st.d_bb_vv.data() + p0 * vb * vb;
        const auto lout = ladder_aot::run_ucc_df_ladder_tau_vjp_cuda(
            oa, ob, va, vb, ps, lin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += ladder_aot::ucc_df_ladder_tau_vjp_contraction_work(oa, ob, va, vb, ps);
        launch_axpy(d_bar_tau_aa.data(), lout.bar_tau_aa, s2aa, st.ctx.stream);
        launch_axpy(d_bar_tau_ab.data(), lout.bar_tau_ab, s2ab, st.ctx.stream);
        launch_axpy(d_bar_tau_bb.data(), lout.bar_tau_bb, s2bb, st.ctx.stream);
      }
      if (do_p) {
        ladder_aot::ucc_df_ladder_factor_vjp_Inputs fin{};
        fin.bar_r2aa = st.d_br2aa.data();
        fin.bar_r2ab = st.d_br2ab.data();
        fin.bar_r2bb = st.d_br2bb.data();
        fin.fit_left_alpha = st.d_ba_vv.data() + p0 * va * va;
        fin.fit_left_beta = st.d_bb_vv.data() + p0 * vb * vb;
        fin.raw_right_alpha = st.d_ba_vv.data() + p0 * va * va;
        fin.raw_right_beta = st.d_bb_vv.data() + p0 * vb * vb;
        fin.tau_aa = st.d_tau_aa.data();
        fin.tau_ab = st.d_tau_ab.data();
        fin.tau_bb = st.d_tau_bb.data();
        const auto fout = ladder_aot::run_ucc_df_ladder_factor_vjp_cuda(
            oa, ob, va, vb, ps, fin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc += ladder_aot::ucc_df_ladder_factor_vjp_contraction_work(oa, ob, va, vb, ps);
        launch_axpy(d_bar_ba_vv.data() + p0 * va * va, fout.bar_fit_left_alpha, ps * va * va,
                    st.ctx.stream);
        launch_axpy(d_bar_ba_vv.data() + p0 * va * va, fout.bar_raw_right_alpha, ps * va * va,
                    st.ctx.stream);
        launch_axpy(d_bar_bb_vv.data() + p0 * vb * vb, fout.bar_fit_left_beta, ps * vb * vb,
                    st.ctx.stream);
        launch_axpy(d_bar_bb_vv.data() + p0 * vb * vb, fout.bar_raw_right_beta, ps * vb * vb,
                    st.ctx.stream);
      }
    }
  }

  bar_t1a.assign(s1a, 0.0);
  bar_t1b.assign(s1b, 0.0);
  bar_t2aa.assign(s2aa, 0.0);
  bar_t2ab.assign(s2ab, 0.0);
  bar_t2bb.assign(s2bb, 0.0);
  bar_tau_aa.assign(s2aa, 0.0);
  bar_tau_ab.assign(s2ab, 0.0);
  bar_tau_bb.assign(s2bb, 0.0);
  download_into(bar_t1a, d_bt1a.data(), st.ctx.stream);
  download_into(bar_t1b, d_bt1b.data(), st.ctx.stream);
  download_into(bar_t2aa, d_bt2aa.data(), st.ctx.stream);
  download_into(bar_t2ab, d_bt2ab.data(), st.ctx.stream);
  download_into(bar_t2bb, d_bt2bb.data(), st.ctx.stream);
  download_into(bar_tau_aa, d_bar_tau_aa.data(), st.ctx.stream);
  download_into(bar_tau_ab, d_bar_tau_ab.data(), st.ctx.stream);
  download_into(bar_tau_bb, d_bar_tau_bb.data(), st.ctx.stream);
  if (do_p && n_aux > 0) {
    h_bba_ov.assign(n_aux * s1a, 0.0);
    h_bba_vv.assign(n_aux * va * va, 0.0);
    h_bbb_ov.assign(n_aux * s1b, 0.0);
    h_bbb_vv.assign(n_aux * vb * vb, 0.0);
    download_into(h_bba_ov, d_bar_ba_ov.data(), st.ctx.stream);
    download_into(h_bba_vv, d_bar_ba_vv.data(), st.ctx.stream);
    download_into(h_bbb_ov, d_bar_bb_ov.data(), st.ctx.stream);
    download_into(h_bbb_vv, d_bar_bb_vv.data(), st.ctx.stream);
  }
  st.ctx.sync_and_check_finite("UhfCcsdCudaEngine::eval_residual_vjp");
  entry_sync_guard.dismiss();

  // Pull back bar_tau -> (bar_t1, bar_t2).
  if (n_aux > 0) {
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < oa; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < va; ++b) {
            const std::size_t idx = ((i * oa + j) * va + a) * va + b;
            const double wt = bar_tau_aa[idx];
            bar_t2aa[idx] += wt;
            if (wt != 0.0) {
              bar_t1a[i * va + a] += wt * t1a[j * va + b];
              bar_t1a[j * va + b] += wt * t1a[i * va + a];
              bar_t1a[i * va + b] -= wt * t1a[j * va + a];
              bar_t1a[j * va + a] -= wt * t1a[i * va + b];
            }
          }
    for (std::size_t i = 0; i < ob; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < vb; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * vb + a) * vb + b;
            const double wt = bar_tau_bb[idx];
            bar_t2bb[idx] += wt;
            if (wt != 0.0) {
              bar_t1b[i * vb + a] += wt * t1b[j * vb + b];
              bar_t1b[j * vb + b] += wt * t1b[i * vb + a];
              bar_t1b[i * vb + b] -= wt * t1b[j * vb + a];
              bar_t1b[j * vb + a] -= wt * t1b[i * vb + b];
            }
          }
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t j = 0; j < ob; ++j)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t b = 0; b < vb; ++b) {
            const std::size_t idx = ((i * ob + j) * va + a) * vb + b;
            const double wt = bar_tau_ab[idx];
            bar_t2ab[idx] += wt;
            if (wt != 0.0) {
              bar_t1a[i * va + a] += wt * t1b[j * vb + b];
              bar_t1b[j * vb + b] += wt * t1a[i * va + a];
            }
          }
  }

  if (do_p) {
    auto acc = [](std::span<double> dst, const std::vector<double>& src) {
      for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += src[k];
    };
    acc(bg->bar_foo_a, h_foo_a);
    acc(bg->bar_foo_b, h_foo_b);
    acc(bg->bar_fov_a, h_fov_a);
    acc(bg->bar_fov_b, h_fov_b);
    acc(bg->bar_fvv_a, h_fvv_a);
    acc(bg->bar_fvv_b, h_fvv_b);
    acc(bg->bar_goooo_aa, h_goooo_aa);
    acc(bg->bar_goooo_ab, h_goooo_ab);
    acc(bg->bar_goooo_bb, h_goooo_bb);
    acc(bg->bar_gooov_aa, h_gooov_aa);
    acc(bg->bar_gooov_ab, h_gooov_ab);
    acc(bg->bar_gooov_ba, h_gooov_ba);
    acc(bg->bar_gooov_bb, h_gooov_bb);
    acc(bg->bar_goovv_aa, h_goovv_aa);
    acc(bg->bar_goovv_ab, h_goovv_ab);
    acc(bg->bar_goovv_bb, h_goovv_bb);
    acc(bg->bar_govov_aa, h_govov_aa);
    acc(bg->bar_govov_ab, h_govov_ab);
    acc(bg->bar_govov_ba, h_govov_ba);
    acc(bg->bar_govov_bb, h_govov_bb);
    if (n_aux > 0) {
      acc(bg->bar_ba_ov, h_bba_ov);
      acc(bg->bar_ba_vv, h_bba_vv);
      acc(bg->bar_bb_ov, h_bbb_ov);
      acc(bg->bar_bb_vv, h_bbb_vv);
    }
  }
  if (parameters_only) discard_amplitudes();
}

void UhfCcsdCudaEngine::release_lambda_fp32_cache() noexcept { impl_->release_lambda_fp32_cache(); }

void UhfCcsdCudaEngine::set_resident_vvvv_enabled(bool enabled) noexcept {
  impl_->resident_vvvv_enabled = enabled;
  if (!enabled) impl_->release_resident_vvvv_cache();
}

bool UhfCcsdCudaEngine::has_resident_vvvv_f32_aa() const noexcept {
  return impl_->vvvv_f32_aa_ready;
}

bool UhfCcsdCudaEngine::has_resident_vvvv_f32_bb() const noexcept {
  return impl_->vvvv_f32_bb_ready;
}

bool UhfCcsdCudaEngine::has_resident_vvvv_f32_ab() const noexcept {
  return impl_->vvvv_f32_ab_ready;
}

std::size_t UhfCcsdCudaEngine::resident_vvvv_bytes() const noexcept {
  return impl_->resident_vvvv_bytes();
}

void UhfCcsdCudaEngine::release_resident_vvvv_cache() noexcept {
  impl_->release_resident_vvvv_cache();
}

void UhfCcsdCudaEngine::set_batched_triples_enabled(bool enabled) noexcept {
  impl_->batched_triples_enabled = enabled;
}

bool UhfCcsdCudaEngine::batched_triples_enabled() const noexcept {
  return impl_->batched_triples_enabled;
}

bool UhfCcsdCudaEngine::eval_residual_vjp_fp32(
    std::span<const double> t1a, std::span<const double> t1b, std::span<const double> t2aa,
    std::span<const double> t2ab, std::span<const double> t2bb, std::span<const double> bar_r1a,
    std::span<const double> bar_r1b, std::span<const double> bar_r2aa,
    std::span<const double> bar_r2ab, std::span<const double> bar_r2bb,
    std::vector<double>& bar_t1a, std::vector<double>& bar_t1b, std::vector<double>& bar_t2aa,
    std::vector<double>& bar_t2ab, std::vector<double>& bar_t2bb, std::size_t& work_acc,
    bool packed_lambda) {
  namespace core_f32 = generativeqc::cc::df_uccsd_core_cuda_aot::fp32;
  namespace hoist_aot = generativeqc::cc::df_uccsd_core_cuda_aot::hoist;
  namespace hoist_f32 = generativeqc::cc::df_uccsd_core_cuda_aot::hoist_fp32;
  namespace ss_aot = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ss;
  namespace ss_f32 = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ss_fp32;
  namespace ab_aot = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ab;
  namespace ab_f32 = generativeqc::cc::df_uccsd_core_cuda_aot::ladder_ab_fp32;

  auto& st = *impl_;
  const std::size_t oa = st.oa, ob = st.ob, va = st.va, vb = st.vb, n_aux = st.n_aux;
  const std::size_t s1a = oa * va, s1b = ob * vb;
  const std::size_t vaa = va * va, vbb = vb * vb, vab = va * vb;
  const std::size_t s2aa = oa * oa * vaa, s2ab = oa * ob * vab, s2bb = ob * ob * vbb;
  if (n_aux == 0 || (s1a == 0 && s1b == 0)) return false;

  const auto is_nonzero = [](std::span<const double> s) {
    return std::any_of(s.begin(), s.end(), [](double x) { return x != 0.0; });
  };
  if (!is_nonzero(bar_r1a) && !is_nonzero(bar_r1b) && !is_nonzero(bar_r2aa) &&
      !is_nonzero(bar_r2ab) && !is_nonzero(bar_r2bb)) {
    bar_t1a.assign(s1a, 0.0);
    bar_t1b.assign(s1b, 0.0);
    bar_t2aa.assign(s2aa, 0.0);
    bar_t2ab.assign(s2ab, 0.0);
    bar_t2bb.assign(s2bb, 0.0);
    return true;
  }

  try {
    st.release_fp32_cache();
    // Enforce strict IEEE FP32 (CUBLAS_PEDANTIC_MATH, no TF32 truncation) on the shared handle.
    check_cublas(tensor::borrowed_set_pedantic_math(st.ctx.blas_ctx.handle()),
                 "borrowed_set_pedantic_math (UHF Lambda FP32)");

    const std::size_t paa = (oa >= 2) ? (oa * (oa - 1) / 2) : 0;
    const std::size_t pbb = (ob >= 2) ? (ob * (ob - 1) / 2) : 0;
    const std::size_t pab = oa * ob;
    const std::size_t max_ss_p = std::max(paa, pbb);
    const std::size_t amp_elems = s1a + s1b + s2aa + s2ab + s2bb;
    const std::size_t cuts_elems = vaa + vbb + s2aa + s2bb + ob * ob * vaa + oa * oa * vbb;
    const std::size_t h_ladder_elems =
        paa * vaa + pbb * vbb + pab * vab + paa * oa * oa + pbb * ob * ob + pab * oa * ob;

    // Ensure FP64 hoisted state cuts match (t1, t2) once before casting to FP32.
    const bool state_ok = st.state_matches_cache(t1a, t1b, t2aa, t2ab, t2bb);
    const auto hplan64 = st.select_hoist_plan(/*fp32_aux=*/false, /*is_vjp=*/true, /*do_p=*/false);
    if (hplan64.q_aux == 0) {
      st.release_lambda_fp32_cache();
      return false;
    }

    // Account for all FP32 cached + working buffers and FP64 accumulators under caller & VRAM
    // limits.
    const std::size_t integral_f32_elems =
        st.d_foo_a.size() + st.d_fov_a.size() + st.d_fvv_a.size() + st.d_foo_b.size() +
        st.d_fov_b.size() + st.d_fvv_b.size() + st.d_goooo_aa.size() + st.d_goooo_bb.size() +
        st.d_goooo_ab.size() + st.d_gooov_aa.size() + st.d_gooov_bb.size() + st.d_gooov_ab.size() +
        st.d_gooov_ba.size() + st.d_goovv_aa.size() + st.d_goovv_bb.size() + st.d_goovv_ab.size() +
        st.d_govov_aa.size() + st.d_govov_bb.size() + st.d_govov_ab.size() + st.d_govov_ba.size() +
        st.d_ba_ov.size() + st.d_ba_vv.size() + st.d_bb_ov.size() + st.d_bb_vv.size() + 1;
    const std::size_t state_f32_elems = amp_elems + cuts_elems + h_ladder_elems;
    const std::size_t work_f32_elems = amp_elems + cuts_elems +
                                       2 * (paa * vaa + pbb * vbb + pab * vab) + paa * oa * oa +
                                       pbb * ob * ob + pab * oa * ob;
    const std::size_t needed_fp64_arena =
        state_ok ? st.d_arena.size() : std::max(st.d_arena.size(), hplan64.fp64_arena);
    const std::size_t new_fp64_arena_bytes =
        (needed_fp64_arena > st.d_arena.size())
            ? (needed_fp64_arena - st.d_arena.size()) * sizeof(double)
            : 0;
    const std::size_t fp64_bytes =
        st.resident_integral_bytes() + (cuts_elems + h_ladder_elems + 3 * amp_elems + paa * vaa +
                                        pbb * vbb + pab * vab + needed_fp64_arena) *
                                           sizeof(double);

    std::size_t free_bytes = 0, total_bytes = 0;
    const bool have_meminfo = (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess);
    const std::size_t already_f32_bytes =
        (st.d_lam_f32_foo_a.size() + st.d_lam_f32_fov_a.size() + st.d_lam_f32_fvv_a.size() +
         st.d_lam_f32_foo_b.size() + st.d_lam_f32_fov_b.size() + st.d_lam_f32_fvv_b.size() +
         st.d_lam_f32_goooo_aa.size() + st.d_lam_f32_goooo_bb.size() +
         st.d_lam_f32_goooo_ab.size() + st.d_lam_f32_gooov_aa.size() +
         st.d_lam_f32_gooov_bb.size() + st.d_lam_f32_gooov_ab.size() +
         st.d_lam_f32_gooov_ba.size() + st.d_lam_f32_goovv_aa.size() +
         st.d_lam_f32_goovv_bb.size() + st.d_lam_f32_goovv_ab.size() +
         st.d_lam_f32_govov_aa.size() + st.d_lam_f32_govov_bb.size() +
         st.d_lam_f32_govov_ab.size() + st.d_lam_f32_govov_ba.size() + st.d_lam_f32_ba_ov.size() +
         st.d_lam_f32_ba_vv.size() + st.d_lam_f32_bb_ov.size() + st.d_lam_f32_bb_vv.size() +
         st.d_lam_f32_bar_e.size() + st.d_lam_f32_t1a.size() + st.d_lam_f32_t1b.size() +
         st.d_lam_f32_t2aa.size() + st.d_lam_f32_t2ab.size() + st.d_lam_f32_t2bb.size() +
         st.d_lam_f32_h_fvv_a.size() + st.d_lam_f32_h_fvv_b.size() + st.d_lam_f32_h_wex_aa.size() +
         st.d_lam_f32_h_wex_bb.size() + st.d_lam_f32_h_wex_ba_b.size() +
         st.d_lam_f32_h_wex_ab_a.size() + st.d_lam_f32_h_tau_aa_p.size() +
         st.d_lam_f32_h_tau_bb_p.size() + st.d_lam_f32_h_tau_ab.size() +
         st.d_lam_f32_h_h_aa_p.size() + st.d_lam_f32_h_h_bb_p.size() + st.d_lam_f32_h_h_ab.size() +
         st.d_lam_f32_br1a.size() + st.d_lam_f32_br1b.size() + st.d_lam_f32_br2aa.size() +
         st.d_lam_f32_br2ab.size() + st.d_lam_f32_br2bb.size() + st.d_lam_f32_bfvv_a.size() +
         st.d_lam_f32_bfvv_b.size() + st.d_lam_f32_bwex_aa.size() + st.d_lam_f32_bwex_bb.size() +
         st.d_lam_f32_bwex_ba_b.size() + st.d_lam_f32_bwex_ab_a.size() +
         st.d_lam_f32_arena.size()) *
        sizeof(float);

    constexpr std::size_t kMaxF32TileBytes = 512ULL << 20;
    auto fits_f32 = [&](std::size_t arena_elems) {
      const std::size_t total_f32_bytes =
          (integral_f32_elems + state_f32_elems + work_f32_elems + arena_elems) * sizeof(float);
      if (st.device_memory_budget_bytes > 0 &&
          fp64_bytes + total_f32_bytes > st.device_memory_budget_bytes) {
        return false;
      }
      if (have_meminfo) {
        const std::size_t need_extra =
            new_fp64_arena_bytes +
            (total_f32_bytes > already_f32_bytes ? (total_f32_bytes - already_f32_bytes) : 0);
        if (need_extra > (free_bytes * 3) / 4) return false;
      }
      return true;
    };

    std::size_t base_f32_arena =
        std::max(core_f32::df_uccsd_core_amp_vjp_fp32_arena_elements(oa, ob, va, vb, 0),
                 hoist_f32::df_uccsd_hoist_core_combine_vjp_fp32_arena_elements(oa, ob, va, vb, 1));
    if (!fits_f32(base_f32_arena)) {
      st.release_lambda_fp32_cache();
      return false;
    }

    // Select q_aux, (q_ss, p_ss), (q_ab, p_ab) for FP32 tiles within budget.
    std::size_t q_aux = 0;
    std::size_t cur_arena = base_f32_arena;
    for (std::size_t qa = std::min<std::size_t>(n_aux, 64); qa >= 1; qa = (qa > 1) ? qa / 2 : 0) {
      const std::size_t a =
          hoist_f32::df_uccsd_hoist_aux_amp_vjp_fp32_arena_elements(oa, ob, va, vb, qa);
      const std::size_t cand = std::max(cur_arena, a);
      if ((qa == 1 || a * sizeof(float) <= kMaxF32TileBytes) && fits_f32(cand)) {
        q_aux = qa;
        cur_arena = cand;
        break;
      }
    }
    if (q_aux == 0) {
      st.release_lambda_fp32_cache();
      return false;
    }

    std::size_t q_ss = 1, p_ss = 1;
    if (max_ss_p > 0) {
      q_ss = 0;
      for (std::size_t cp :
           {max_ss_p, std::size_t{128}, std::size_t{64}, std::size_t{32}, std::size_t{16},
            std::size_t{8}, std::size_t{4}, std::size_t{2}, std::size_t{1}}) {
        const std::size_t pd = std::min(max_ss_p, cp);
        if (pd == 0) continue;
        bool picked = false;
        for (std::size_t cq : {std::size_t{128}, std::size_t{64}, std::size_t{32}, std::size_t{16},
                               std::size_t{8}, std::size_t{4}, std::size_t{2}, std::size_t{1}}) {
          const std::size_t qd = std::min(n_aux, cq);
          if (qd == 0) continue;
          std::size_t t32 = 0;
          auto add_ss = [&](std::size_t o_s, std::size_t v_s, std::size_t p_s) {
            if (p_s == 0 || v_s == 0) return;
            const std::size_t pds = std::min(p_s, pd);
            const std::size_t vv_s = v_s * v_s, ov_s = o_s * v_s;
            t32 = std::max(
                t32, ss_f32::df_uccsd_ladder_ss_finalize_vjp_fp32_arena_elements(pds, o_s, v_s, 1));
            t32 = std::max(t32, qd * (2 * vv_s + 3 * ov_s) + vv_s);
          };
          add_ss(oa, va, paa);
          add_ss(ob, vb, pbb);
          const std::size_t cand = std::max(cur_arena, t32);
          if (((pd == 1 && qd == 1) || t32 * sizeof(float) <= kMaxF32TileBytes) && fits_f32(cand)) {
            q_ss = qd;
            p_ss = pd;
            cur_arena = cand;
            picked = true;
            break;
          }
        }
        if (picked) break;
      }
      if (q_ss == 0) {
        st.release_lambda_fp32_cache();
        return false;
      }
    }

    std::size_t q_ab = 1, p_ab = 1;
    if (pab > 0 && va > 0 && vb > 0) {
      q_ab = 0;
      const std::size_t oavb = oa * vb, vaob = va * ob;
      for (std::size_t cp :
           {pab, std::size_t{128}, std::size_t{64}, std::size_t{32}, std::size_t{16},
            std::size_t{8}, std::size_t{4}, std::size_t{2}, std::size_t{1}}) {
        const std::size_t pd = std::min(pab, cp);
        if (pd == 0) continue;
        bool picked = false;
        for (std::size_t cq : {std::size_t{128}, std::size_t{64}, std::size_t{32}, std::size_t{16},
                               std::size_t{8}, std::size_t{4}, std::size_t{2}, std::size_t{1}}) {
          const std::size_t qd = std::min(n_aux, cq);
          if (qd == 0) continue;
          std::size_t t32 =
              ab_f32::df_uccsd_ladder_ab_finalize_vjp_fp32_arena_elements(pd, oa, ob, va, vb, 1);
          t32 = std::max(t32, qd * (vaa + vbb + vab + oavb + 2 * vaob + s1a + s1b) + vab);
          const std::size_t cand = std::max(cur_arena, t32);
          if (((pd == 1 && qd == 1) || t32 * sizeof(float) <= kMaxF32TileBytes) && fits_f32(cand)) {
            q_ab = qd;
            p_ab = pd;
            cur_arena = cand;
            picked = true;
            break;
          }
        }
        if (picked) break;
      }
      if (q_ab == 0) {
        st.release_lambda_fp32_cache();
        return false;
      }
    }

    constexpr unsigned int kThreads = 256;
    if (!state_ok) {
      upload_into(st.d_t1a, t1a, st.ctx.stream);
      upload_into(st.d_t1b, t1b, st.ctx.stream);
      upload_into(st.d_t2aa, t2aa, st.ctx.stream);
      upload_into(st.d_t2ab, t2ab, st.ctx.stream);
      upload_into(st.d_t2bb, t2bb, st.ctx.stream);
      st.d_arena.ensure_capacity(hplan64.fp64_arena);
      st.ensure_hoist_buffers_and_zero_cuts();
      st.d_h_tau_aa_p.ensure_capacity(paa * vaa);
      st.d_h_tau_bb_p.ensure_capacity(pbb * vbb);
      st.d_h_tau_ab.ensure_capacity(pab * vab);
      if (paa * vaa > 0) {
        k_uhf_pack_tau_ss_strict<double>
            <<<static_cast<unsigned>((paa * vaa + kThreads - 1) / kThreads), kThreads, 0,
               st.ctx.stream>>>(st.d_t1a.data(), st.d_t2aa.data(), st.d_h_tau_aa_p.data(), paa, oa,
                                va);
      }
      if (pbb * vbb > 0) {
        k_uhf_pack_tau_ss_strict<double>
            <<<static_cast<unsigned>((pbb * vbb + kThreads - 1) / kThreads), kThreads, 0,
               st.ctx.stream>>>(st.d_t1b.data(), st.d_t2bb.data(), st.d_h_tau_bb_p.data(), pbb, ob,
                                vb);
      }
      if (pab * vab > 0) {
        k_uhf_pack_tau_ab<double>
            <<<static_cast<unsigned>((pab * vab + kThreads - 1) / kThreads), kThreads, 0,
               st.ctx.stream>>>(st.d_t1a.data(), st.d_t1b.data(), st.d_t2ab.data(),
                                st.d_h_tau_ab.data(), oa, ob, va, vb);
      }
      for (std::size_t q0 = 0; q0 < n_aux; q0 += hplan64.q_aux) {
        const std::size_t qblk = std::min(hplan64.q_aux, n_aux - q0);
        hoist_aot::df_uccsd_hoist_aux_tiled_Inputs ain{};
        ain.ba_ov = st.d_ba_ov.data() + q0 * s1a;
        ain.ba_vv = st.d_ba_vv.data() + q0 * vaa;
        ain.bb_ov = st.d_bb_ov.data() + q0 * s1b;
        ain.bb_vv = st.d_bb_vv.data() + q0 * vbb;
        ain.t1a = st.d_t1a.data();
        ain.t1b = st.d_t1b.data();
        ain.t2aa = st.d_t2aa.data();
        ain.t2ab = st.d_t2ab.data();
        ain.t2bb = st.d_t2bb.data();
        const auto aout = hoist_aot::run_df_uccsd_hoist_aux_tiled_cuda(
            oa, ob, va, vb, qblk, ain, st.d_arena.data(), st.d_arena.size(),
            st.ctx.blas_ctx.handle(), st.ctx.stream, st.ctx.d_nonfinite.data());
        launch_axpy(st.d_h_fvv_a.data(), aout.fvv_a, vaa, st.ctx.stream);
        launch_axpy(st.d_h_fvv_b.data(), aout.fvv_b, vbb, st.ctx.stream);
        launch_axpy(st.d_h_wex_aa.data(), aout.wex_aa, s2aa, st.ctx.stream);
        launch_axpy(st.d_h_wex_bb.data(), aout.wex_bb, s2bb, st.ctx.stream);
        launch_axpy(st.d_h_wex_ba_b.data(), aout.wex_ba_b, ob * ob * vaa, st.ctx.stream);
        launch_axpy(st.d_h_wex_ab_a.data(), aout.wex_ab_a, oa * oa * vbb, st.ctx.stream);
      }
      cublasHandle_t bh_hp = st.ctx.blas_ctx.handle();
      auto build_hp_ss = [&](std::size_t o_s, std::size_t v_s, std::size_t p_tot, const double* bov,
                             const double* tau_p, double* hp) {
        if (p_tot == 0 || v_s == 0) return;
        const std::size_t vv_s = v_s * v_s, oo_s = o_s * o_s, ov_s = o_s * v_s;
        double* const g_buf = st.d_arena.data();
        for (std::size_t q0 = 0; q0 < n_aux; q0 += hplan64.q_ss) {
          const std::size_t qblk = std::min(hplan64.q_ss, n_aux - q0);
          for (std::size_t p0 = 0; p0 < p_tot; p0 += hplan64.p_ss) {
            const std::size_t pblk = std::min(hplan64.p_ss, p_tot - p0);
            const double* const tp = tau_p + p0 * vv_s;
            double* const hp_sl = hp + p0 * oo_s;
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const double* const bov_q = bov + (q0 + qi) * ov_s;
              uhf_rm_gemm_batched_f64(bh_hp, false, false, o_s, v_s, v_s, 1.0, bov_q, 0, tp,
                                      static_cast<long long>(vv_s), 0.0, g_buf,
                                      static_cast<long long>(ov_s), pblk, "uhf_hp_ss G");
              uhf_rm_gemm_f64(bh_hp, false, true, pblk * o_s, o_s, v_s, 1.0, g_buf, bov_q, 1.0,
                              hp_sl, "uhf_hp_ss H");
            }
          }
        }
      };
      build_hp_ss(oa, va, paa, st.d_ba_ov.data(), st.d_h_tau_aa_p.data(), st.d_h_h_aa_p.data());
      build_hp_ss(ob, vb, pbb, st.d_bb_ov.data(), st.d_h_tau_bb_p.data(), st.d_h_h_bb_p.data());
      if (pab > 0 && va > 0 && vb > 0) {
        const std::size_t oaob = oa * ob, oavb = oa * vb;
        double* const g_buf = st.d_arena.data();
        for (std::size_t q0 = 0; q0 < n_aux; q0 += hplan64.q_ab) {
          const std::size_t qblk = std::min(hplan64.q_ab, n_aux - q0);
          for (std::size_t p0 = 0; p0 < pab; p0 += hplan64.p_ab) {
            const std::size_t pblk = std::min(hplan64.p_ab, pab - p0);
            const double* const tp = st.d_h_tau_ab.data() + p0 * vab;
            double* const hp_sl = st.d_h_h_ab.data() + p0 * oaob;
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const double* const ba_q = st.d_ba_ov.data() + (q0 + qi) * s1a;
              const double* const bb_q = st.d_bb_ov.data() + (q0 + qi) * s1b;
              uhf_rm_gemm_batched_f64(bh_hp, false, false, oa, vb, va, 1.0, ba_q, 0, tp,
                                      static_cast<long long>(vab), 0.0, g_buf,
                                      static_cast<long long>(oavb), pblk, "uhf_hp_ab G");
              uhf_rm_gemm_f64(bh_hp, false, true, pblk * oa, ob, vb, 1.0, g_buf, bb_q, 1.0, hp_sl,
                              "uhf_hp_ab H");
            }
          }
        }
      }
      st.record_cached_state(t1a, t1b, t2aa, t2ab, t2bb);
      st.lam_f32_state_ready = false;
    }

    auto cast_buf = [&](const CcDeviceBuffer<double>& src, CcDeviceBuffer<float>& dst) {
      dst.ensure_capacity(src.size());
      launch_uhf_cast_f64_to_f32(src.data(), dst.data(), src.size(), st.ctx.stream);
    };

    if (!st.lam_f32_integrals_ready) {
      cast_buf(st.d_foo_a, st.d_lam_f32_foo_a);
      cast_buf(st.d_fov_a, st.d_lam_f32_fov_a);
      cast_buf(st.d_fvv_a, st.d_lam_f32_fvv_a);
      cast_buf(st.d_foo_b, st.d_lam_f32_foo_b);
      cast_buf(st.d_fov_b, st.d_lam_f32_fov_b);
      cast_buf(st.d_fvv_b, st.d_lam_f32_fvv_b);
      cast_buf(st.d_goooo_aa, st.d_lam_f32_goooo_aa);
      cast_buf(st.d_goooo_bb, st.d_lam_f32_goooo_bb);
      cast_buf(st.d_goooo_ab, st.d_lam_f32_goooo_ab);
      cast_buf(st.d_gooov_aa, st.d_lam_f32_gooov_aa);
      cast_buf(st.d_gooov_bb, st.d_lam_f32_gooov_bb);
      cast_buf(st.d_gooov_ab, st.d_lam_f32_gooov_ab);
      cast_buf(st.d_gooov_ba, st.d_lam_f32_gooov_ba);
      cast_buf(st.d_goovv_aa, st.d_lam_f32_goovv_aa);
      cast_buf(st.d_goovv_bb, st.d_lam_f32_goovv_bb);
      cast_buf(st.d_goovv_ab, st.d_lam_f32_goovv_ab);
      cast_buf(st.d_govov_aa, st.d_lam_f32_govov_aa);
      cast_buf(st.d_govov_bb, st.d_lam_f32_govov_bb);
      cast_buf(st.d_govov_ab, st.d_lam_f32_govov_ab);
      cast_buf(st.d_govov_ba, st.d_lam_f32_govov_ba);
      cast_buf(st.d_ba_ov, st.d_lam_f32_ba_ov);
      cast_buf(st.d_ba_vv, st.d_lam_f32_ba_vv);
      cast_buf(st.d_bb_ov, st.d_lam_f32_bb_ov);
      cast_buf(st.d_bb_vv, st.d_lam_f32_bb_vv);
      st.d_lam_f32_bar_e.ensure_capacity(1);
      check_cuda(cudaMemsetAsync(st.d_lam_f32_bar_e.data(), 0, sizeof(float), st.ctx.stream),
                 "zero d_lam_f32_bar_e");
      st.lam_f32_integrals_ready = true;
    }

    if (!st.lam_f32_state_ready) {
      upload_into(st.d_t1a, t1a, st.ctx.stream);
      upload_into(st.d_t1b, t1b, st.ctx.stream);
      upload_into(st.d_t2aa, t2aa, st.ctx.stream);
      upload_into(st.d_t2ab, t2ab, st.ctx.stream);
      upload_into(st.d_t2bb, t2bb, st.ctx.stream);
      cast_buf(st.d_t1a, st.d_lam_f32_t1a);
      cast_buf(st.d_t1b, st.d_lam_f32_t1b);
      cast_buf(st.d_t2aa, st.d_lam_f32_t2aa);
      cast_buf(st.d_t2ab, st.d_lam_f32_t2ab);
      cast_buf(st.d_t2bb, st.d_lam_f32_t2bb);
      cast_buf(st.d_h_fvv_a, st.d_lam_f32_h_fvv_a);
      cast_buf(st.d_h_fvv_b, st.d_lam_f32_h_fvv_b);
      cast_buf(st.d_h_wex_aa, st.d_lam_f32_h_wex_aa);
      cast_buf(st.d_h_wex_bb, st.d_lam_f32_h_wex_bb);
      cast_buf(st.d_h_wex_ba_b, st.d_lam_f32_h_wex_ba_b);
      cast_buf(st.d_h_wex_ab_a, st.d_lam_f32_h_wex_ab_a);
      cast_buf(st.d_h_tau_aa_p, st.d_lam_f32_h_tau_aa_p);
      cast_buf(st.d_h_tau_bb_p, st.d_lam_f32_h_tau_bb_p);
      cast_buf(st.d_h_tau_ab, st.d_lam_f32_h_tau_ab);
      cast_buf(st.d_h_h_aa_p, st.d_lam_f32_h_h_aa_p);
      cast_buf(st.d_h_h_bb_p, st.d_lam_f32_h_h_bb_p);
      cast_buf(st.d_h_h_ab, st.d_lam_f32_h_h_ab);
      st.lam_f32_state_ready = true;
      st.lam_f32_u_eff_aa_ready = false;
      st.lam_f32_u_eff_bb_ready = false;
      st.lam_f32_u_eff_ab_ready = false;
    }

    // Budget- and VRAM-aware temporary scratch cap for UHF Lambda FP32 ladder work buffers.
    const std::size_t lam_base_owned_bytes =
        fp64_bytes +
        (integral_f32_elems + state_f32_elems + work_f32_elems + cur_arena) * sizeof(float);
    auto lam_current_owned_bytes = [&](std::size_t extra_live_bytes) -> std::size_t {
      return lam_base_owned_bytes + st.resident_vvvv_bytes() +
             (st.d_lam_f32_ul_eff_aa.size() + st.d_lam_f32_ul_eff_bb.size() +
              st.d_lam_f32_ul_eff_ab.size() + st.d_lam_f32_ur_eff_ab.size()) *
                 sizeof(float) +
             extra_live_bytes;
    };
    auto compute_lam_scratch_cap = [&](std::size_t hard_cap_bytes,
                                       std::size_t extra_live_bytes) -> std::size_t {
      constexpr std::size_t kHardTotalVramCapBytes = 40000ULL * (1ULL << 20);
      constexpr std::size_t kSafetyReserveBytes = 2560ULL << 20;
      std::size_t cap = hard_cap_bytes;
      if (st.device_memory_budget_bytes > 0) {
        const std::size_t owned = lam_current_owned_bytes(extra_live_bytes);
        cap = std::min(cap, (st.device_memory_budget_bytes > owned)
                                ? (st.device_memory_budget_bytes - owned)
                                : 0);
      }
      std::size_t cur_free = 0, cur_total = 0;
      if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
        cap = std::min(cap, (cur_free * 3) / 4);
        const std::size_t used_b = (cur_total > cur_free) ? (cur_total - cur_free) : 0;
        const std::size_t vram_rem = (used_b + kSafetyReserveBytes < kHardTotalVramCapBytes)
                                         ? (kHardTotalVramCapBytes - used_b - kSafetyReserveBytes)
                                         : 0;
        cap = std::min(cap, vram_rem);
      } else {
        (void)cudaGetLastError();
      }
      return cap;
    };
    auto has_lam_vvvv_headroom = [&](std::size_t min_need_bytes,
                                     std::size_t extra_live_bytes) -> bool {
      constexpr std::size_t kHardTotalVramCapBytes = 40000ULL * (1ULL << 20);
      constexpr std::size_t kSafetyReserveBytes = 2560ULL << 20;
      if (st.device_memory_budget_bytes > 0 &&
          lam_current_owned_bytes(extra_live_bytes) + min_need_bytes >
              st.device_memory_budget_bytes) {
        return false;
      }
      std::size_t cur_free = 0, cur_total = 0;
      if (cudaMemGetInfo(&cur_free, &cur_total) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
      }
      const std::size_t used_b = (cur_total > cur_free) ? (cur_total - cur_free) : 0;
      return min_need_bytes <= (cur_free * 3) / 4 &&
             used_b + min_need_bytes + kSafetyReserveBytes <= kHardTotalVramCapBytes;
    };

    upload_into(st.d_br1a, bar_r1a, st.ctx.stream);
    upload_into(st.d_br1b, bar_r1b, st.ctx.stream);
    upload_into(st.d_br2aa, bar_r2aa, st.ctx.stream);
    upload_into(st.d_br2ab, bar_r2ab, st.ctx.stream);
    upload_into(st.d_br2bb, bar_r2bb, st.ctx.stream);
    cast_buf(st.d_br1a, st.d_lam_f32_br1a);
    cast_buf(st.d_br1b, st.d_lam_f32_br1b);
    cast_buf(st.d_br2aa, st.d_lam_f32_br2aa);
    cast_buf(st.d_br2ab, st.d_lam_f32_br2ab);
    cast_buf(st.d_br2bb, st.d_lam_f32_br2bb);

    st.d_lam_f32_arena.ensure_capacity(cur_arena);
    auto zero_out64 = [&](CcDeviceBuffer<double>& buf, std::size_t n) {
      buf.ensure_capacity(n);
      if (n > 0) {
        check_cuda(cudaMemsetAsync(buf.data(), 0, n * sizeof(double), st.ctx.stream),
                   "zero d_lam_bt");
      }
    };
    zero_out64(st.d_lam_bt1a, s1a);
    zero_out64(st.d_lam_bt1b, s1b);
    zero_out64(st.d_lam_bt2aa, s2aa);
    zero_out64(st.d_lam_bt2ab, s2ab);
    zero_out64(st.d_lam_bt2bb, s2bb);

    cublasHandle_t bh = st.ctx.blas_ctx.handle();

    // 1. Core amplitude VJP in IEEE FP32 -> FP64 accumulators.
    {
      core_f32::df_uccsd_core_amp_vjp_fp32_Inputs ain{};
      ain.bar_correlation_energy = st.d_lam_f32_bar_e.data();
      ain.bar_r1a = st.d_lam_f32_br1a.data();
      ain.bar_r1b = st.d_lam_f32_br1b.data();
      ain.bar_r2aa = st.d_lam_f32_br2aa.data();
      ain.bar_r2ab = st.d_lam_f32_br2ab.data();
      ain.bar_r2bb = st.d_lam_f32_br2bb.data();
      ain.foo_a = st.d_lam_f32_foo_a.data();
      ain.foo_b = st.d_lam_f32_foo_b.data();
      ain.fov_a = st.d_lam_f32_fov_a.data();
      ain.fov_b = st.d_lam_f32_fov_b.data();
      ain.fvv_a = st.d_lam_f32_fvv_a.data();
      ain.fvv_b = st.d_lam_f32_fvv_b.data();
      ain.goooo_aa = st.d_lam_f32_goooo_aa.data();
      ain.goooo_ab = st.d_lam_f32_goooo_ab.data();
      ain.goooo_bb = st.d_lam_f32_goooo_bb.data();
      ain.gooov_aa = st.d_lam_f32_gooov_aa.data();
      ain.gooov_ab = st.d_lam_f32_gooov_ab.data();
      ain.gooov_ba = st.d_lam_f32_gooov_ba.data();
      ain.gooov_bb = st.d_lam_f32_gooov_bb.data();
      ain.goovv_aa = st.d_lam_f32_goovv_aa.data();
      ain.goovv_ab = st.d_lam_f32_goovv_ab.data();
      ain.goovv_bb = st.d_lam_f32_goovv_bb.data();
      ain.govov_aa = st.d_lam_f32_govov_aa.data();
      ain.govov_ab = st.d_lam_f32_govov_ab.data();
      ain.govov_ba = st.d_lam_f32_govov_ba.data();
      ain.govov_bb = st.d_lam_f32_govov_bb.data();
      ain.t1a = st.d_lam_f32_t1a.data();
      ain.t1b = st.d_lam_f32_t1b.data();
      ain.t2aa = st.d_lam_f32_t2aa.data();
      ain.t2ab = st.d_lam_f32_t2ab.data();
      ain.t2bb = st.d_lam_f32_t2bb.data();
      const auto aout = core_f32::run_df_uccsd_core_amp_vjp_fp32_cuda(
          oa, ob, va, vb, 0, ain, st.d_lam_f32_arena.data(), st.d_lam_f32_arena.size(), bh,
          st.ctx.stream, st.ctx.d_nonfinite.data());
      work_acc += core_f32::df_uccsd_core_amp_vjp_fp32_contraction_work(oa, ob, va, vb, 0);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt1a.data(), aout.bar_t1a, s1a, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt1b.data(), aout.bar_t1b, s1b, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt2aa.data(), aout.bar_t2aa, s2aa, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt2ab.data(), aout.bar_t2ab, s2ab, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt2bb.data(), aout.bar_t2bb, s2bb, st.ctx.stream);
    }

    // 2. Hoisted core combine VJP in IEEE FP32.
    st.d_lam_f32_bfvv_a.ensure_capacity(vaa);
    st.d_lam_f32_bfvv_b.ensure_capacity(vbb);
    st.d_lam_f32_bwex_aa.ensure_capacity(s2aa);
    st.d_lam_f32_bwex_bb.ensure_capacity(s2bb);
    st.d_lam_f32_bwex_ba_b.ensure_capacity(ob * ob * vaa);
    st.d_lam_f32_bwex_ab_a.ensure_capacity(oa * oa * vbb);
    {
      hoist_f32::df_uccsd_hoist_core_combine_vjp_fp32_Inputs hvin{};
      hvin.bar_r1a = st.d_lam_f32_br1a.data();
      hvin.bar_r1b = st.d_lam_f32_br1b.data();
      hvin.bar_r2aa = st.d_lam_f32_br2aa.data();
      hvin.bar_r2ab = st.d_lam_f32_br2ab.data();
      hvin.bar_r2bb = st.d_lam_f32_br2bb.data();
      hvin.fvv_a = st.d_lam_f32_h_fvv_a.data();
      hvin.fvv_b = st.d_lam_f32_h_fvv_b.data();
      hvin.t1a = st.d_lam_f32_t1a.data();
      hvin.t1b = st.d_lam_f32_t1b.data();
      hvin.t2aa = st.d_lam_f32_t2aa.data();
      hvin.t2ab = st.d_lam_f32_t2ab.data();
      hvin.t2bb = st.d_lam_f32_t2bb.data();
      hvin.wex_aa = st.d_lam_f32_h_wex_aa.data();
      hvin.wex_ab_a = st.d_lam_f32_h_wex_ab_a.data();
      hvin.wex_ba_b = st.d_lam_f32_h_wex_ba_b.data();
      hvin.wex_bb = st.d_lam_f32_h_wex_bb.data();
      const auto hvout = hoist_f32::run_df_uccsd_hoist_core_combine_vjp_fp32_cuda(
          oa, ob, va, vb, 1, hvin, st.d_lam_f32_arena.data(), st.d_lam_f32_arena.size(), bh,
          st.ctx.stream, st.ctx.d_nonfinite.data());
      work_acc +=
          hoist_f32::df_uccsd_hoist_core_combine_vjp_fp32_contraction_work(oa, ob, va, vb, 1);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt1a.data(), hvout.bar_t1a, s1a, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt1b.data(), hvout.bar_t1b, s1b, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt2aa.data(), hvout.bar_t2aa, s2aa, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt2ab.data(), hvout.bar_t2ab, s2ab, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt2bb.data(), hvout.bar_t2bb, s2bb, st.ctx.stream);
      auto copy_f32 = [&](float* dst, const float* src, std::size_t n) {
        if (n > 0) {
          check_cuda(
              cudaMemcpyAsync(dst, src, n * sizeof(float), cudaMemcpyDeviceToDevice, st.ctx.stream),
              "copy f32 bar cut");
        }
      };
      copy_f32(st.d_lam_f32_bfvv_a.data(), hvout.bar_fvv_a, vaa);
      copy_f32(st.d_lam_f32_bfvv_b.data(), hvout.bar_fvv_b, vbb);
      copy_f32(st.d_lam_f32_bwex_aa.data(), hvout.bar_wex_aa, s2aa);
      copy_f32(st.d_lam_f32_bwex_bb.data(), hvout.bar_wex_bb, s2bb);
      copy_f32(st.d_lam_f32_bwex_ba_b.data(), hvout.bar_wex_ba_b, ob * ob * vaa);
      copy_f32(st.d_lam_f32_bwex_ab_a.data(), hvout.bar_wex_ab_a, oa * oa * vbb);
    }

    // 3. Hoisted Q-tiled auxiliary VJP in IEEE FP32.
    for (std::size_t q0 = 0; q0 < n_aux; q0 += q_aux) {
      const std::size_t qblk = std::min(q_aux, n_aux - q0);
      hoist_f32::df_uccsd_hoist_aux_amp_vjp_fp32_Inputs avin{};
      avin.ba_ov = st.d_lam_f32_ba_ov.data() + q0 * s1a;
      avin.ba_vv = st.d_lam_f32_ba_vv.data() + q0 * vaa;
      avin.bar_fvv_a = st.d_lam_f32_bfvv_a.data();
      avin.bar_fvv_b = st.d_lam_f32_bfvv_b.data();
      avin.bar_r1a_ovvv = st.d_lam_f32_br1a.data();
      avin.bar_r1b_ovvv = st.d_lam_f32_br1b.data();
      avin.bar_r2aa_lin_wc = st.d_lam_f32_br2aa.data();
      avin.bar_r2ab_lin_wc = st.d_lam_f32_br2ab.data();
      avin.bar_r2bb_lin_wc = st.d_lam_f32_br2bb.data();
      avin.bar_wex_aa = st.d_lam_f32_bwex_aa.data();
      avin.bar_wex_ab_a = st.d_lam_f32_bwex_ab_a.data();
      avin.bar_wex_ba_b = st.d_lam_f32_bwex_ba_b.data();
      avin.bar_wex_bb = st.d_lam_f32_bwex_bb.data();
      avin.bb_ov = st.d_lam_f32_bb_ov.data() + q0 * s1b;
      avin.bb_vv = st.d_lam_f32_bb_vv.data() + q0 * vbb;
      avin.t1a = st.d_lam_f32_t1a.data();
      avin.t1b = st.d_lam_f32_t1b.data();
      avin.t2aa = st.d_lam_f32_t2aa.data();
      avin.t2ab = st.d_lam_f32_t2ab.data();
      avin.t2bb = st.d_lam_f32_t2bb.data();
      const auto avout = hoist_f32::run_df_uccsd_hoist_aux_amp_vjp_fp32_cuda(
          oa, ob, va, vb, qblk, avin, st.d_lam_f32_arena.data(), st.d_lam_f32_arena.size(), bh,
          st.ctx.stream, st.ctx.d_nonfinite.data());
      work_acc += hoist_f32::df_uccsd_hoist_aux_amp_vjp_fp32_contraction_work(oa, ob, va, vb, qblk);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt1a.data(), avout.bar_t1a, s1a, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt1b.data(), avout.bar_t1b, s1b, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt2aa.data(), avout.bar_t2aa, s2aa, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt2ab.data(), avout.bar_t2ab, s2ab, st.ctx.stream);
      launch_uhf_accum_f32_to_f64(st.d_lam_bt2bb.data(), avout.bar_t2bb, s2bb, st.ctx.stream);
    }

    // 4. Strict i<j same-spin (aa & bb) ladder + Xooov VJP in IEEE FP32 -> FP64 accumulators.
    auto run_ss_vjp_f32 = [&](bool is_alpha, std::size_t o_s, std::size_t v_s, std::size_t p_tot,
                              const float* bov, const float* bvv, const float* t1_f32,
                              const double* t1_f64, const float* tau_p, const float* hp,
                              const float* bar_r2, double* d_bt1_dst, double* d_bt2_dst,
                              CcDeviceBuffer<float>& d_ul_eff) {
      if (p_tot == 0 || v_s == 0 || (packed_lambda && v_s == 1)) return;
      const std::size_t vv_s = v_s * v_s, oo_s = o_s * o_s, ov_s = o_s * v_s;
      CcDeviceBuffer<float> d_br2_p(p_tot * vv_s);
      CcDeviceBuffer<float> d_scratch(p_tot * vv_s);
      const float* const bar_y = packed_lambda ? d_br2_p.data() : d_scratch.data();
      CcDeviceBuffer<float> d_bhp(p_tot * oo_s);
      auto d_btau_p = make_zero_buf(p_tot * vv_s, st.ctx.stream);
      StreamSyncOnUnwind ss_f32_guard(st.ctx.stream);

      k_uhf_pack_bar_r2_ss_strict<float>
          <<<static_cast<unsigned>((p_tot * vv_s + kThreads - 1) / kThreads), kThreads, 0,
             st.ctx.stream>>>(bar_r2, d_br2_p.data(), p_tot, o_s, vv_s);
      for (std::size_t p0 = 0; p0 < p_tot; p0 += p_ss) {
        const std::size_t pblk = std::min(p_ss, p_tot - p0);
        ss_f32::df_uccsd_ladder_ss_finalize_vjp_fp32_Inputs fvin{};
        fvin.bar_r2_p = d_br2_p.data() + p0 * vv_s;
        fvin.h_p = hp + p0 * oo_s;
        fvin.t1 = t1_f32;
        const auto fvout = ss_f32::run_df_uccsd_ladder_ss_finalize_vjp_fp32_cuda(
            pblk, o_s, v_s, 1, fvin, st.d_lam_f32_arena.data(), st.d_lam_f32_arena.size(), bh,
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc +=
            ss_f32::df_uccsd_ladder_ss_finalize_vjp_fp32_contraction_work(pblk, o_s, v_s, 1);
        if (!packed_lambda) {
          check_cuda(
              cudaMemcpyAsync(d_scratch.data() + p0 * vv_s, fvout.bar_y_p,
                              pblk * vv_s * sizeof(float), cudaMemcpyDeviceToDevice, st.ctx.stream),
              "copy ss f32 bar_y_p");
        }
        check_cuda(
            cudaMemcpyAsync(d_bhp.data() + p0 * oo_s, fvout.bar_h_p, pblk * oo_s * sizeof(float),
                            cudaMemcpyDeviceToDevice, st.ctx.stream),
            "copy ss f32 bar_h_p");
        launch_uhf_accum_f32_to_f64(d_bt1_dst, fvout.bar_t1, ov_s, st.ctx.stream);
      }

      const float* tau_for_t1 = tau_p;
      if (packed_lambda) {
        k_uhf_tau_minus_transpose<float>
            <<<static_cast<unsigned>((p_tot * vv_s + kThreads - 1) / kThreads), kThreads, 0,
               st.ctx.stream>>>(tau_p, d_scratch.data(), p_tot, v_s);
        tau_for_t1 = d_scratch.data();
      }

      // Resident antisymmetric vvvv_f32 fast path for packed_lambda UHF Lambda.
      const std::size_t ss_live_bytes =
          (d_br2_p.size() + d_bhp.size() + d_scratch.size()) * sizeof(float) +
          d_btau_p.size() * sizeof(double);
      const bool ss_need_ueff =
          !(is_alpha ? st.lam_f32_u_eff_aa_ready : st.lam_f32_u_eff_bb_ready) ||
          d_ul_eff.size() < p_tot * ov_s;
      const std::size_t ss_ueff_grow =
          (d_ul_eff.size() < p_tot * ov_s) ? (p_tot * ov_s - d_ul_eff.size()) : 0;
      const std::size_t ss_phase_scratch =
          std::max(ss_need_ueff ? (vv_s + p_tot * ov_s) : std::size_t{0}, vv_s + 6 * ov_s + oo_s);
      const std::size_t ss_min_vvvv_scratch = (ss_ueff_grow + ss_phase_scratch) * sizeof(float);
      const bool ss_vvvv_ok = packed_lambda &&
                              has_lam_vvvv_headroom(ss_min_vvvv_scratch, ss_live_bytes) &&
                              st.ensure_uhf_vvvv_ss_f32(is_alpha, bvv) &&
                              has_lam_vvvv_headroom(ss_min_vvvv_scratch, ss_live_bytes);
      if (ss_vvvv_ok) {
        const float* const w_asym =
            is_alpha ? st.d_f32_vvvv_aa_asym.data() : st.d_f32_vvvv_bb_asym.data();
        bool& u_eff_ss_ready = is_alpha ? st.lam_f32_u_eff_aa_ready : st.lam_f32_u_eff_bb_ready;
        // Build cached U_{L,eff}[p, o, v] = sum_q (B_ov[q]*tau_for_t1[p]) * M_eff[q]^T once per
        // state.
        if (!u_eff_ss_ready || d_ul_eff.size() < p_tot * ov_s) {
          d_ul_eff.ensure_capacity(p_tot * ov_s);
          check_cuda(
              cudaMemsetAsync(d_ul_eff.data(), 0, p_tot * ov_s * sizeof(float), st.ctx.stream),
              "zero uhf ul_eff");
          CcDeviceBuffer<float> d_mq(vv_s);
          CcDeviceBuffer<float> d_gl(p_tot * ov_s);
          StreamSyncOnUnwind ueff_guard(st.ctx.stream);
          for (std::size_t q = 0; q < n_aux; ++q) {
            const float* bov_q = bov + q * ov_s;
            check_cuda(cudaMemcpyAsync(d_mq.data(), bvv + q * vv_s, vv_s * sizeof(float),
                                       cudaMemcpyDeviceToDevice, st.ctx.stream),
                       "copy bvv -> d_mq");
            uhf_rm_gemm_f32(bh, true, false, v_s, v_s, o_s, -1.0f, t1_f32, bov_q, 1.0f, d_mq.data(),
                            "uhf_ul_eff M_q");
            uhf_rm_gemm_batched_f32(bh, false, false, o_s, v_s, v_s, 1.0f, bov_q, 0, tau_for_t1,
                                    static_cast<long long>(vv_s), 0.0f, d_gl.data(),
                                    static_cast<long long>(ov_s), p_tot, "uhf_ul_eff GL");
            uhf_rm_gemm_f32(bh, false, true, p_tot * o_s, v_s, v_s, 1.0f, d_gl.data(), d_mq.data(),
                            1.0f, d_ul_eff.data(), "uhf_ul_eff accum");
          }
          check_cuda(cudaStreamSynchronize(st.ctx.stream), "sync uhf ul_eff");
          ueff_guard.dismiss();
          u_eff_ss_ready = true;
        }
        // Pure O(P V^4) contraction via 1 large SGEMM on resident antisymmetric vvvv_f32.
        st.contract_uhf_vvvv_ss_f32_to_f64(w_asym, bar_y, d_btau_p.data(), p_tot, v_s,
                                           /*accum=*/false, /*transpose_w=*/false);
        // Zero-Q-loop bar_t1 + q-batched O(Q P O V^2) cross & bar_h terms (budget-clamped).
        const std::size_t per_p_cross_bytes = (vv_s + 4 * ov_s + oo_s) * sizeof(float);
        const std::size_t ss_pblk_cap = compute_lam_scratch_cap(128ULL << 20, ss_live_bytes);
        const std::size_t pblk_c = std::min<std::size_t>(
            p_tot,
            std::max<std::size_t>(1, ss_pblk_cap / std::max<std::size_t>(1, per_p_cross_bytes)));
        const std::size_t ss_q_cap =
            compute_lam_scratch_cap(96ULL << 20, ss_live_bytes + pblk_c * per_p_cross_bytes);
        const std::size_t q_cross = std::min<std::size_t>(
            n_aux, std::max<std::size_t>(
                       1, ss_q_cap / std::max<std::size_t>(1, 2 * pblk_c * ov_s * sizeof(float))));
        CcDeviceBuffer<float> d_btau_c(pblk_c * vv_s);
        CcDeviceBuffer<float> d_tul(pblk_c * ov_s);
        CcDeviceBuffer<float> d_tur(pblk_c * ov_s);
        CcDeviceBuffer<float> d_tur_t(pblk_c * ov_s);
        CcDeviceBuffer<float> d_heff(pblk_c * oo_s);
        CcDeviceBuffer<float> d_z1(q_cross * pblk_c * ov_s);
        CcDeviceBuffer<float> d_z1_t(q_cross * pblk_c * ov_s);
        StreamSyncOnUnwind ss_vvvv_guard(st.ctx.stream);
        for (std::size_t p0 = 0; p0 < p_tot; p0 += pblk_c) {
          const std::size_t pblk = std::min(pblk_c, p_tot - p0);
          const float* const byp = bar_y + p0 * vv_s;
          // bar_t1 -= sum_p U_{L,eff}[p] * bar_y[p]^T
          uhf_rm_gemm_batched_f32(bh, false, true, o_s, v_s, v_s, -1.0f,
                                  d_ul_eff.data() + p0 * ov_s, static_cast<long long>(ov_s), byp,
                                  static_cast<long long>(vv_s), 0.0f, d_tul.data(),
                                  static_cast<long long>(ov_s), pblk, "uhf_ss_vjp_vvvv bt1");
          launch_uhf_reduce_sum_p_f32_to_f64(d_tul.data(), d_bt1_dst, pblk, ov_s, st.ctx.stream);

          // tilde_UL = t1 * byp, tilde_UR = byp * t1^T, bar_h_eff = d_bhp + tilde_UL * t1^T
          uhf_rm_gemm_batched_f32(bh, false, false, o_s, v_s, v_s, 1.0f, t1_f32, 0, byp,
                                  static_cast<long long>(vv_s), 0.0f, d_tul.data(),
                                  static_cast<long long>(ov_s), pblk, "uhf_ss_vjp_vvvv tilde_UL");
          uhf_rm_gemm_f32(bh, false, true, pblk * v_s, o_s, v_s, 1.0f, byp, t1_f32, 0.0f,
                          d_tur.data(), "uhf_ss_vjp_vvvv tilde_UR");
          k_uhf_tr_p_v_o_to_v_p_o<<<static_cast<unsigned>((pblk * ov_s + kThreads - 1) / kThreads),
                                    kThreads, 0, st.ctx.stream>>>(d_tur.data(), d_tur_t.data(),
                                                                  pblk, v_s, o_s);
          check_cuda(
              cudaMemcpyAsync(d_heff.data(), d_bhp.data() + p0 * oo_s, pblk * oo_s * sizeof(float),
                              cudaMemcpyDeviceToDevice, st.ctx.stream),
              "copy d_bhp -> d_heff");
          uhf_rm_gemm_f32(bh, false, true, pblk * o_s, o_s, v_s, 1.0f, d_tul.data(), t1_f32, 1.0f,
                          d_heff.data(), "uhf_ss_vjp_vvvv bar_h_eff");

          check_cuda(
              cudaMemsetAsync(d_btau_c.data(), 0, pblk * vv_s * sizeof(float), st.ctx.stream),
              "zero uhf_ss d_btau_c");
          for (std::size_t q0 = 0; q0 < n_aux; q0 += q_cross) {
            const std::size_t qblk = std::min(q_cross, n_aux - q0);
            const float* const bov_q0 = bov + q0 * ov_s;
            const float* const bvv_q0 = bvv + q0 * vv_s;
            const unsigned int blk_qpo =
                static_cast<unsigned>((qblk * pblk * ov_s + kThreads - 1) / kThreads);
            // Term 1: -B_ov^T * (tilde_UL * B_vv)
            uhf_rm_gemm_batched_f32(bh, false, false, pblk * o_s, v_s, v_s, 1.0f, d_tul.data(), 0,
                                    bvv_q0, static_cast<long long>(vv_s), 0.0f, d_z1.data(),
                                    static_cast<long long>(pblk * ov_s), qblk,
                                    "uhf_ss_vjp_vvvv UL*Bvv");
            k_uhf_tr_q_p_ov_to_p_q_ov<<<blk_qpo, kThreads, 0, st.ctx.stream>>>(
                d_z1.data(), d_z1_t.data(), qblk, pblk, ov_s);
            uhf_rm_gemm_batched_f32(bh, true, false, v_s, v_s, qblk * o_s, -1.0f, bov_q0, 0,
                                    d_z1_t.data(), static_cast<long long>(qblk * ov_s), 1.0f,
                                    d_btau_c.data(), static_cast<long long>(vv_s), pblk,
                                    "uhf_ss_vjp_vvvv -BovT*Z1");
            // Term 2: -(B_vv^T * tilde_UR) * B_ov
            uhf_rm_gemm_batched_f32(bh, true, false, v_s, pblk * o_s, v_s, 1.0f, bvv_q0,
                                    static_cast<long long>(vv_s), d_tur_t.data(), 0, 0.0f,
                                    d_z1.data(), static_cast<long long>(pblk * ov_s), qblk,
                                    "uhf_ss_vjp_vvvv BvvT*UR");
            k_uhf_tr_q_v_p_o_to_p_v_q_o<<<blk_qpo, kThreads, 0, st.ctx.stream>>>(
                d_z1.data(), d_z1_t.data(), qblk, v_s, pblk, o_s);
            uhf_rm_gemm_f32(bh, false, false, pblk * v_s, v_s, qblk * o_s, -1.0f, d_z1_t.data(),
                            bov_q0, 1.0f, d_btau_c.data(), "uhf_ss_vjp_vvvv -Z2*Bov");
            // Term 3: +B_ov^T * (bar_h_eff * B_ov)
            uhf_rm_gemm_batched_f32(bh, false, false, pblk * o_s, v_s, o_s, 1.0f, d_heff.data(), 0,
                                    bov_q0, static_cast<long long>(ov_s), 0.0f, d_z1.data(),
                                    static_cast<long long>(pblk * ov_s), qblk,
                                    "uhf_ss_vjp_vvvv heff*Bov");
            k_uhf_tr_q_p_ov_to_p_q_ov<<<blk_qpo, kThreads, 0, st.ctx.stream>>>(
                d_z1.data(), d_z1_t.data(), qblk, pblk, ov_s);
            uhf_rm_gemm_batched_f32(bh, true, false, v_s, v_s, qblk * o_s, 1.0f, bov_q0, 0,
                                    d_z1_t.data(), static_cast<long long>(qblk * ov_s), 1.0f,
                                    d_btau_c.data(), static_cast<long long>(vv_s), pblk,
                                    "uhf_ss_vjp_vvvv +BovT*Z3");
          }
          launch_uhf_accum_f32_to_f64(d_btau_p.data() + p0 * vv_s, d_btau_c.data(), pblk * vv_s,
                                      st.ctx.stream);
        }
        check_cuda(cudaStreamSynchronize(st.ctx.stream), "sync uhf_ss_vjp_vvvv");
        ss_vvvv_guard.dismiss();
        work_acc += n_aux * (ov_s + p_tot * (2 * v_s * vv_s + oo_s * v_s + 3 * o_s * vv_s));
      } else {
        // p-blocked Q-slicing (replaces p=1 single-pair loop with large SGEMMs, budget-clamped).
        const std::size_t per_p_f32 = 2 * vv_s + 3 * ov_s;
        const std::size_t ss_pwork_cap = compute_lam_scratch_cap(256ULL << 20, ss_live_bytes);
        const std::size_t pblk_ss = std::min<std::size_t>(
            p_tot, std::max<std::size_t>(
                       1, ss_pwork_cap / std::max<std::size_t>(1, per_p_f32 * sizeof(float))));
        CcDeviceBuffer<float> d_pwork(pblk_ss * per_p_f32);
        StreamSyncOnUnwind ss_pblk_guard(st.ctx.stream);
        float* const t_y_p = d_pwork.data();
        float* const btau_tile_p = t_y_p + pblk_ss * vv_s;
        float* const buf_ov1_p = btau_tile_p + pblk_ss * vv_s;
        float* const buf_ov2_p = buf_ov1_p + pblk_ss * ov_s;
        float* const bt1_p = buf_ov2_p + pblk_ss * ov_s;

        float* const m_eff = st.d_lam_f32_arena.data();
        for (std::size_t q0 = 0; q0 < n_aux; q0 += q_ss) {
          const std::size_t qblk = std::min(q_ss, n_aux - q0);
          const float* const bov_q0 = bov + q0 * ov_s;
          check_cuda(cudaMemcpyAsync(m_eff, bvv + q0 * vv_s, qblk * vv_s * sizeof(float),
                                     cudaMemcpyDeviceToDevice, st.ctx.stream),
                     "copy ss_vjp_f32 m_eff");
          uhf_rm_gemm_batched_f32(bh, true, false, v_s, v_s, o_s, -1.0f, t1_f32, 0, bov_q0,
                                  static_cast<long long>(ov_s), 1.0f, m_eff,
                                  static_cast<long long>(vv_s), qblk, "uhf_ss_vjp_f32 m_eff");
          for (std::size_t p0 = 0; p0 < p_tot; p0 += pblk_ss) {
            const std::size_t pblk = std::min(pblk_ss, p_tot - p0);
            const float* const byp = bar_y + p0 * vv_s;
            const float* const bhp = d_bhp.data() + p0 * oo_s;
            const float* const tau_sl = tau_for_t1 + p0 * vv_s;
            check_cuda(cudaMemsetAsync(btau_tile_p, 0, pblk * vv_s * sizeof(float), st.ctx.stream),
                       "zero ss_vjp btau_tile_p");
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const float* const mq = m_eff + qi * vv_s;
              const float* const bov_q = bov_q0 + qi * ov_s;
              uhf_rm_gemm_f32(bh, false, false, pblk * v_s, v_s, v_s, 1.0f, byp, mq, 0.0f, t_y_p,
                              "uhf_ss_vjp_f32 pblk T_y");
              uhf_rm_gemm_batched_f32(bh, true, false, v_s, v_s, v_s, 1.0f, mq, 0, t_y_p,
                                      static_cast<long long>(vv_s), 1.0f, btau_tile_p,
                                      static_cast<long long>(vv_s), pblk,
                                      "uhf_ss_vjp_f32 pblk btau_y");
              uhf_rm_gemm_f32(bh, false, false, pblk * o_s, v_s, o_s, 1.0f, bhp, bov_q, 0.0f,
                              buf_ov1_p, "uhf_ss_vjp_f32 pblk T_h");
              uhf_rm_gemm_batched_f32(bh, true, false, v_s, v_s, o_s, 1.0f, bov_q, 0, buf_ov1_p,
                                      static_cast<long long>(ov_s), 1.0f, btau_tile_p,
                                      static_cast<long long>(vv_s), pblk,
                                      "uhf_ss_vjp_f32 pblk btau_h");
              uhf_rm_gemm_batched_f32(bh, false, false, o_s, v_s, v_s, 1.0f, bov_q, 0, tau_sl,
                                      static_cast<long long>(vv_s), 0.0f, buf_ov1_p,
                                      static_cast<long long>(ov_s), pblk, "uhf_ss_vjp_f32 pblk GL");
              uhf_rm_gemm_batched_f32(
                  bh, false, true, o_s, v_s, v_s, -1.0f, buf_ov1_p, static_cast<long long>(ov_s),
                  t_y_p, static_cast<long long>(vv_s), 0.0f, bt1_p, static_cast<long long>(ov_s),
                  pblk, "uhf_ss_vjp_f32 pblk bt1_1");
              if (!packed_lambda) {
                uhf_rm_gemm_f32(bh, false, true, pblk * v_s, o_s, v_s, 1.0f, tau_sl, bov_q, 0.0f,
                                buf_ov1_p, "uhf_ss_vjp_f32 pblk GR");
                uhf_rm_gemm_batched_f32(bh, false, false, v_s, o_s, v_s, 1.0f, mq, 0, buf_ov1_p,
                                        static_cast<long long>(ov_s), 0.0f, buf_ov2_p,
                                        static_cast<long long>(ov_s), pblk,
                                        "uhf_ss_vjp_f32 pblk S2");
                uhf_rm_gemm_batched_f32(
                    bh, true, false, o_s, v_s, v_s, -1.0f, buf_ov2_p, static_cast<long long>(ov_s),
                    byp, static_cast<long long>(vv_s), 1.0f, bt1_p, static_cast<long long>(ov_s),
                    pblk, "uhf_ss_vjp_f32 pblk bt1_2");
              }
              launch_uhf_reduce_sum_p_f32_to_f64(bt1_p, d_bt1_dst, pblk, ov_s, st.ctx.stream);
            }
            launch_uhf_accum_f32_to_f64(d_btau_p.data() + p0 * vv_s, btau_tile_p, pblk * vv_s,
                                        st.ctx.stream);
          }
          const std::size_t ovv = o_s * vv_s;
          work_acc +=
              qblk * (ovv + p_tot * (2 * v_s * vv_s + oo_s * v_s + (packed_lambda ? 3 : 6) * ovv));
        }
        check_cuda(cudaStreamSynchronize(st.ctx.stream), "sync uhf_ss_vjp_f32 pblk");
        ss_pblk_guard.dismiss();
      }

      k_uhf_pullback_bar_tau_ss_t2<<<static_cast<unsigned>((p_tot * vv_s + kThreads - 1) /
                                                           kThreads),
                                     kThreads, 0, st.ctx.stream>>>(d_btau_p.data(), d_bt2_dst,
                                                                   p_tot, o_s, v_s);
      k_uhf_pullback_bar_tau_ss_t1<<<static_cast<unsigned>((ov_s + kThreads - 1) / kThreads),
                                     kThreads, 0, st.ctx.stream>>>(d_btau_p.data(), t1_f64,
                                                                   d_bt1_dst, o_s, v_s);
      check_cuda(cudaStreamSynchronize(st.ctx.stream), "eval_residual_vjp_fp32 ss sync");
      ss_f32_guard.dismiss();
    };

    run_ss_vjp_f32(true, oa, va, paa, st.d_lam_f32_ba_ov.data(), st.d_lam_f32_ba_vv.data(),
                   st.d_lam_f32_t1a.data(), st.d_t1a.data(), st.d_lam_f32_h_tau_aa_p.data(),
                   st.d_lam_f32_h_h_aa_p.data(), st.d_lam_f32_br2aa.data(), st.d_lam_bt1a.data(),
                   st.d_lam_bt2aa.data(), st.d_lam_f32_ul_eff_aa);
    run_ss_vjp_f32(false, ob, vb, pbb, st.d_lam_f32_bb_ov.data(), st.d_lam_f32_bb_vv.data(),
                   st.d_lam_f32_t1b.data(), st.d_t1b.data(), st.d_lam_f32_h_tau_bb_p.data(),
                   st.d_lam_f32_h_h_bb_p.data(), st.d_lam_f32_br2bb.data(), st.d_lam_bt1b.data(),
                   st.d_lam_bt2bb.data(), st.d_lam_f32_ul_eff_bb);

    // 5. Opposite-spin (ab) ladder + Xooov VJP in IEEE FP32 -> FP64 accumulators.
    if (pab > 0 && va > 0 && vb > 0) {
      CcDeviceBuffer<float> d_byp(packed_lambda ? 0 : pab * vab);
      const float* const bar_y = packed_lambda ? st.d_lam_f32_br2ab.data() : d_byp.data();
      CcDeviceBuffer<float> d_bhp(pab * oa * ob);
      auto d_btau_ab = make_zero_buf(pab * vab, st.ctx.stream);
      StreamSyncOnUnwind ab_f32_guard(st.ctx.stream);
      for (std::size_t p0 = 0; p0 < pab; p0 += p_ab) {
        const std::size_t pblk = std::min(p_ab, pab - p0);
        ab_f32::df_uccsd_ladder_ab_finalize_vjp_fp32_Inputs fvin{};
        fvin.bar_r2_p = st.d_lam_f32_br2ab.data() + p0 * vab;
        fvin.h_p = st.d_lam_f32_h_h_ab.data() + p0 * oa * ob;
        fvin.t1a = st.d_lam_f32_t1a.data();
        fvin.t1b = st.d_lam_f32_t1b.data();
        const auto fvout = ab_f32::run_df_uccsd_ladder_ab_finalize_vjp_fp32_cuda(
            pblk, oa, ob, va, vb, 1, fvin, st.d_lam_f32_arena.data(), st.d_lam_f32_arena.size(), bh,
            st.ctx.stream, st.ctx.d_nonfinite.data());
        work_acc +=
            ab_f32::df_uccsd_ladder_ab_finalize_vjp_fp32_contraction_work(pblk, oa, ob, va, vb, 1);
        if (!packed_lambda) {
          check_cuda(
              cudaMemcpyAsync(d_byp.data() + p0 * vab, fvout.bar_y_p, pblk * vab * sizeof(float),
                              cudaMemcpyDeviceToDevice, st.ctx.stream),
              "copy ab f32 bar_y_p");
        }
        check_cuda(cudaMemcpyAsync(d_bhp.data() + p0 * oa * ob, fvout.bar_h_p,
                                   pblk * oa * ob * sizeof(float), cudaMemcpyDeviceToDevice,
                                   st.ctx.stream),
                   "copy ab f32 bar_h_p");
        launch_uhf_accum_f32_to_f64(st.d_lam_bt1a.data(), fvout.bar_t1a, s1a, st.ctx.stream);
        launch_uhf_accum_f32_to_f64(st.d_lam_bt1b.data(), fvout.bar_t1b, s1b, st.ctx.stream);
      }

      const std::size_t oaob = oa * ob, oavb = oa * vb, vaob = va * ob;
      const std::size_t ab_live_bytes =
          (d_byp.size() + d_bhp.size()) * sizeof(float) + d_btau_ab.size() * sizeof(double);
      const std::size_t ab_max_ov = std::max(oavb, vaob);
      const bool ab_need_ueff = !st.lam_f32_u_eff_ab_ready ||
                                st.d_lam_f32_ul_eff_ab.size() < pab * oavb ||
                                st.d_lam_f32_ur_eff_ab.size() < pab * vaob;
      const std::size_t ab_ueff_need =
          (st.d_lam_f32_ul_eff_ab.size() < pab * oavb ? (pab * oavb - st.d_lam_f32_ul_eff_ab.size())
                                                      : 0) +
          (st.d_lam_f32_ur_eff_ab.size() < pab * vaob ? (pab * vaob - st.d_lam_f32_ur_eff_ab.size())
                                                      : 0);
      const std::size_t ab_phase_scratch =
          std::max(ab_need_ueff ? (vaa + vbb + pab * (oavb + vaob)) : std::size_t{0},
                   vab + 2 * oavb + 2 * vaob + oaob + std::max(s1a, s1b) + 2 * ab_max_ov);
      const std::size_t ab_min_vvvv_scratch = (ab_ueff_need + ab_phase_scratch) * sizeof(float);
      const bool ab_vvvv_ok =
          has_lam_vvvv_headroom(ab_min_vvvv_scratch, ab_live_bytes) &&
          st.ensure_uhf_vvvv_ab_f32(st.d_lam_f32_ba_vv.data(), st.d_lam_f32_bb_vv.data()) &&
          has_lam_vvvv_headroom(ab_min_vvvv_scratch, ab_live_bytes);
      if (ab_vvvv_ok) {
        // Build cached U_{La,eff}[p, oa, vb] & U_{Rb,eff}[p, va, ob] once per (t1, t2) state.
        if (!st.lam_f32_u_eff_ab_ready || st.d_lam_f32_ul_eff_ab.size() < pab * oavb ||
            st.d_lam_f32_ur_eff_ab.size() < pab * vaob) {
          st.d_lam_f32_ul_eff_ab.ensure_capacity(pab * oavb);
          st.d_lam_f32_ur_eff_ab.ensure_capacity(pab * vaob);
          check_cuda(cudaMemsetAsync(st.d_lam_f32_ul_eff_ab.data(), 0, pab * oavb * sizeof(float),
                                     st.ctx.stream),
                     "zero uhf ul_eff_ab");
          check_cuda(cudaMemsetAsync(st.d_lam_f32_ur_eff_ab.data(), 0, pab * vaob * sizeof(float),
                                     st.ctx.stream),
                     "zero uhf ur_eff_ab");
          CcDeviceBuffer<float> d_ma(vaa);
          CcDeviceBuffer<float> d_mb(vbb);
          CcDeviceBuffer<float> d_gl(pab * oavb);
          CcDeviceBuffer<float> d_gr(pab * vaob);
          StreamSyncOnUnwind ab_ueff_guard(st.ctx.stream);
          for (std::size_t q = 0; q < n_aux; ++q) {
            const float* ba_q = st.d_lam_f32_ba_ov.data() + q * s1a;
            const float* bb_q = st.d_lam_f32_bb_ov.data() + q * s1b;
            check_cuda(
                cudaMemcpyAsync(d_ma.data(), st.d_lam_f32_ba_vv.data() + q * vaa,
                                vaa * sizeof(float), cudaMemcpyDeviceToDevice, st.ctx.stream),
                "copy bva -> d_ma");
            check_cuda(
                cudaMemcpyAsync(d_mb.data(), st.d_lam_f32_bb_vv.data() + q * vbb,
                                vbb * sizeof(float), cudaMemcpyDeviceToDevice, st.ctx.stream),
                "copy bvb -> d_mb");
            uhf_rm_gemm_f32(bh, true, false, va, va, oa, -1.0f, st.d_lam_f32_t1a.data(), ba_q, 1.0f,
                            d_ma.data(), "uhf_ab_ueff ma");
            uhf_rm_gemm_f32(bh, true, false, vb, vb, ob, -1.0f, st.d_lam_f32_t1b.data(), bb_q, 1.0f,
                            d_mb.data(), "uhf_ab_ueff mb");
            uhf_rm_gemm_batched_f32(bh, false, false, oa, vb, va, 1.0f, ba_q, 0,
                                    st.d_lam_f32_h_tau_ab.data(), static_cast<long long>(vab), 0.0f,
                                    d_gl.data(), static_cast<long long>(oavb), pab,
                                    "uhf_ab_ueff GL");
            uhf_rm_gemm_f32(bh, false, true, pab * oa, vb, vb, 1.0f, d_gl.data(), d_mb.data(), 1.0f,
                            st.d_lam_f32_ul_eff_ab.data(), "uhf_ab_ueff UL");
            uhf_rm_gemm_f32(bh, false, true, pab * va, ob, vb, 1.0f, st.d_lam_f32_h_tau_ab.data(),
                            bb_q, 0.0f, d_gr.data(), "uhf_ab_ueff GR");
            uhf_rm_gemm_batched_f32(bh, false, false, va, ob, va, 1.0f, d_ma.data(), 0, d_gr.data(),
                                    static_cast<long long>(vaob), 1.0f,
                                    st.d_lam_f32_ur_eff_ab.data(), static_cast<long long>(vaob),
                                    pab, "uhf_ab_ueff UR");
          }
          check_cuda(cudaStreamSynchronize(st.ctx.stream), "sync uhf_ab_ueff");
          ab_ueff_guard.dismiss();
          st.lam_f32_u_eff_ab_ready = true;
        }
        st.contract_uhf_vvvv_ab_f32_to_f64(bar_y, d_btau_ab.data(), pab, /*accum=*/false,
                                           /*transpose_w=*/false);
        const std::size_t per_p_ab_cross_bytes =
            (vab + 2 * oavb + 2 * vaob + oaob + std::max(s1a, s1b)) * sizeof(float);
        const std::size_t ab_pblk_cap = compute_lam_scratch_cap(128ULL << 20, ab_live_bytes);
        const std::size_t pblk_c = std::min<std::size_t>(
            pab,
            std::max<std::size_t>(1, ab_pblk_cap / std::max<std::size_t>(1, per_p_ab_cross_bytes)));
        const std::size_t max_ov_ab = ab_max_ov;
        const std::size_t ab_q_cap =
            compute_lam_scratch_cap(96ULL << 20, ab_live_bytes + pblk_c * per_p_ab_cross_bytes);
        const std::size_t q_cross = std::min<std::size_t>(
            n_aux,
            std::max<std::size_t>(
                1, ab_q_cap / std::max<std::size_t>(1, 2 * pblk_c * max_ov_ab * sizeof(float))));
        CcDeviceBuffer<float> d_btau_c(pblk_c * vab);
        CcDeviceBuffer<float> d_tul(pblk_c * oavb);
        CcDeviceBuffer<float> d_tur(pblk_c * vaob);
        CcDeviceBuffer<float> d_tur_t(pblk_c * vaob);
        CcDeviceBuffer<float> d_heff(pblk_c * oaob);
        CcDeviceBuffer<float> d_bt1_tmp(pblk_c * std::max(s1a, s1b));
        CcDeviceBuffer<float> d_z1(q_cross * pblk_c * max_ov_ab);
        CcDeviceBuffer<float> d_z1_t(q_cross * pblk_c * max_ov_ab);
        StreamSyncOnUnwind ab_vvvv_guard(st.ctx.stream);
        for (std::size_t p0 = 0; p0 < pab; p0 += pblk_c) {
          const std::size_t pblk = std::min(pblk_c, pab - p0);
          const float* const byp = bar_y + p0 * vab;
          // Zero-Q-loop bar_t1a & bar_t1b
          uhf_rm_gemm_batched_f32(
              bh, false, true, oa, va, vb, -1.0f, st.d_lam_f32_ul_eff_ab.data() + p0 * oavb,
              static_cast<long long>(oavb), byp, static_cast<long long>(vab), 0.0f,
              d_bt1_tmp.data(), static_cast<long long>(s1a), pblk, "uhf_ab_vjp_vvvv bt1a");
          launch_uhf_reduce_sum_p_f32_to_f64(d_bt1_tmp.data(), st.d_lam_bt1a.data(), pblk, s1a,
                                             st.ctx.stream);
          uhf_rm_gemm_batched_f32(
              bh, true, false, ob, vb, va, -1.0f, st.d_lam_f32_ur_eff_ab.data() + p0 * vaob,
              static_cast<long long>(vaob), byp, static_cast<long long>(vab), 0.0f,
              d_bt1_tmp.data(), static_cast<long long>(s1b), pblk, "uhf_ab_vjp_vvvv bt1b");
          launch_uhf_reduce_sum_p_f32_to_f64(d_bt1_tmp.data(), st.d_lam_bt1b.data(), pblk, s1b,
                                             st.ctx.stream);
          // tilde_UL = t1a * byp, tilde_UR = byp * t1b^T, bar_h_eff = d_bhp + tilde_UL * t1b^T
          uhf_rm_gemm_batched_f32(bh, false, false, oa, vb, va, 1.0f, st.d_lam_f32_t1a.data(), 0,
                                  byp, static_cast<long long>(vab), 0.0f, d_tul.data(),
                                  static_cast<long long>(oavb), pblk, "uhf_ab_vjp_vvvv tilde_UL");
          uhf_rm_gemm_f32(bh, false, true, pblk * va, ob, vb, 1.0f, byp, st.d_lam_f32_t1b.data(),
                          0.0f, d_tur.data(), "uhf_ab_vjp_vvvv tilde_UR");
          k_uhf_tr_p_v_o_to_v_p_o<<<static_cast<unsigned>((pblk * vaob + kThreads - 1) / kThreads),
                                    kThreads, 0, st.ctx.stream>>>(d_tur.data(), d_tur_t.data(),
                                                                  pblk, va, ob);
          check_cuda(
              cudaMemcpyAsync(d_heff.data(), d_bhp.data() + p0 * oaob, pblk * oaob * sizeof(float),
                              cudaMemcpyDeviceToDevice, st.ctx.stream),
              "copy ab d_bhp -> d_heff");
          uhf_rm_gemm_f32(bh, false, true, pblk * oa, ob, vb, 1.0f, d_tul.data(),
                          st.d_lam_f32_t1b.data(), 1.0f, d_heff.data(),
                          "uhf_ab_vjp_vvvv bar_h_eff");

          check_cuda(cudaMemsetAsync(d_btau_c.data(), 0, pblk * vab * sizeof(float), st.ctx.stream),
                     "zero uhf_ab d_btau_c");
          for (std::size_t q0 = 0; q0 < n_aux; q0 += q_cross) {
            const std::size_t qblk = std::min(q_cross, n_aux - q0);
            const float* const ba_q0 = st.d_lam_f32_ba_ov.data() + q0 * s1a;
            const float* const bb_q0 = st.d_lam_f32_bb_ov.data() + q0 * s1b;
            const float* const bva_q0 = st.d_lam_f32_ba_vv.data() + q0 * vaa;
            const float* const bvb_q0 = st.d_lam_f32_bb_vv.data() + q0 * vbb;
            const unsigned int blk_oavb =
                static_cast<unsigned>((qblk * pblk * oavb + kThreads - 1) / kThreads);
            const unsigned int blk_vaob =
                static_cast<unsigned>((qblk * pblk * vaob + kThreads - 1) / kThreads);
            // Term 1: -ba_ov^T * (tilde_UL * bb_vv)
            uhf_rm_gemm_batched_f32(bh, false, false, pblk * oa, vb, vb, 1.0f, d_tul.data(), 0,
                                    bvb_q0, static_cast<long long>(vbb), 0.0f, d_z1.data(),
                                    static_cast<long long>(pblk * oavb), qblk,
                                    "uhf_ab_vjp_vvvv UL*Bvb");
            k_uhf_tr_q_p_ov_to_p_q_ov<<<blk_oavb, kThreads, 0, st.ctx.stream>>>(
                d_z1.data(), d_z1_t.data(), qblk, pblk, oavb);
            uhf_rm_gemm_batched_f32(bh, true, false, va, vb, qblk * oa, -1.0f, ba_q0, 0,
                                    d_z1_t.data(), static_cast<long long>(qblk * oavb), 1.0f,
                                    d_btau_c.data(), static_cast<long long>(vab), pblk,
                                    "uhf_ab_vjp_vvvv -Bov_aT*Z1");
            // Term 2: -(ba_vv^T * tilde_UR) * bb_ov
            uhf_rm_gemm_batched_f32(bh, true, false, va, pblk * ob, va, 1.0f, bva_q0,
                                    static_cast<long long>(vaa), d_tur_t.data(), 0, 0.0f,
                                    d_z1.data(), static_cast<long long>(pblk * vaob), qblk,
                                    "uhf_ab_vjp_vvvv BvaT*UR");
            k_uhf_tr_q_v_p_o_to_p_v_q_o<<<blk_vaob, kThreads, 0, st.ctx.stream>>>(
                d_z1.data(), d_z1_t.data(), qblk, va, pblk, ob);
            uhf_rm_gemm_f32(bh, false, false, pblk * va, vb, qblk * ob, -1.0f, d_z1_t.data(), bb_q0,
                            1.0f, d_btau_c.data(), "uhf_ab_vjp_vvvv -Z2*Bov_b");
            // Term 3: +ba_ov^T * (bar_h_eff * bb_ov)
            uhf_rm_gemm_batched_f32(bh, false, false, pblk * oa, vb, ob, 1.0f, d_heff.data(), 0,
                                    bb_q0, static_cast<long long>(s1b), 0.0f, d_z1.data(),
                                    static_cast<long long>(pblk * oavb), qblk,
                                    "uhf_ab_vjp_vvvv heff*Bov_b");
            k_uhf_tr_q_p_ov_to_p_q_ov<<<blk_oavb, kThreads, 0, st.ctx.stream>>>(
                d_z1.data(), d_z1_t.data(), qblk, pblk, oavb);
            uhf_rm_gemm_batched_f32(bh, true, false, va, vb, qblk * oa, 1.0f, ba_q0, 0,
                                    d_z1_t.data(), static_cast<long long>(qblk * oavb), 1.0f,
                                    d_btau_c.data(), static_cast<long long>(vab), pblk,
                                    "uhf_ab_vjp_vvvv +Bov_aT*Z3");
          }
          launch_uhf_accum_f32_to_f64(d_btau_ab.data() + p0 * vab, d_btau_c.data(), pblk * vab,
                                      st.ctx.stream);
        }
        check_cuda(cudaStreamSynchronize(st.ctx.stream), "sync uhf_ab_vjp_vvvv");
        ab_vvvv_guard.dismiss();
        work_acc +=
            ab_aot::df_uccsd_ladder_ab_tile_amp_vjp_contraction_work(pab, oa, ob, va, vb, n_aux);
      } else {
        // p-blocked Q-slicing for ab (replaces p=1 single-pair loop with large SGEMMs,
        // budget-clamped).
        const std::size_t per_p_f32 = 2 * vab + oavb + 2 * vaob + std::max(s1a, s1b);
        const std::size_t ab_pwork_cap = compute_lam_scratch_cap(256ULL << 20, ab_live_bytes);
        const std::size_t pblk_ab = std::min<std::size_t>(
            pab, std::max<std::size_t>(
                     1, ab_pwork_cap / std::max<std::size_t>(1, per_p_f32 * sizeof(float))));
        CcDeviceBuffer<float> d_pwork(pblk_ab * per_p_f32);
        StreamSyncOnUnwind ab_pblk_guard(st.ctx.stream);
        float* const t_y_p = d_pwork.data();
        float* const btau_tile_p = t_y_p + pblk_ab * vab;
        float* const buf_oavb_p = btau_tile_p + pblk_ab * vab;
        float* const buf_vaob1_p = buf_oavb_p + pblk_ab * oavb;
        float* const buf_vaob2_p = buf_vaob1_p + pblk_ab * vaob;
        float* const bt1_p = buf_vaob2_p + pblk_ab * vaob;

        float* const ma = st.d_lam_f32_arena.data();
        float* const mb = ma + q_ab * vaa;
        for (std::size_t q0 = 0; q0 < n_aux; q0 += q_ab) {
          const std::size_t qblk = std::min(q_ab, n_aux - q0);
          const float* const ba_q0 = st.d_lam_f32_ba_ov.data() + q0 * s1a;
          const float* const bb_q0 = st.d_lam_f32_bb_ov.data() + q0 * s1b;
          check_cuda(
              cudaMemcpyAsync(ma, st.d_lam_f32_ba_vv.data() + q0 * vaa, qblk * vaa * sizeof(float),
                              cudaMemcpyDeviceToDevice, st.ctx.stream),
              "copy ab_vjp_f32 ma");
          check_cuda(
              cudaMemcpyAsync(mb, st.d_lam_f32_bb_vv.data() + q0 * vbb, qblk * vbb * sizeof(float),
                              cudaMemcpyDeviceToDevice, st.ctx.stream),
              "copy ab_vjp_f32 mb");
          uhf_rm_gemm_batched_f32(bh, true, false, va, va, oa, -1.0f, st.d_lam_f32_t1a.data(), 0,
                                  ba_q0, static_cast<long long>(s1a), 1.0f, ma,
                                  static_cast<long long>(vaa), qblk, "uhf_ab_vjp_f32 ma");
          uhf_rm_gemm_batched_f32(bh, true, false, vb, vb, ob, -1.0f, st.d_lam_f32_t1b.data(), 0,
                                  bb_q0, static_cast<long long>(s1b), 1.0f, mb,
                                  static_cast<long long>(vbb), qblk, "uhf_ab_vjp_f32 mb");
          for (std::size_t p0 = 0; p0 < pab; p0 += pblk_ab) {
            const std::size_t pblk = std::min(pblk_ab, pab - p0);
            const float* const byp = bar_y + p0 * vab;
            const float* const bhp = d_bhp.data() + p0 * oaob;
            const float* const tau_sl = st.d_lam_f32_h_tau_ab.data() + p0 * vab;
            check_cuda(cudaMemsetAsync(btau_tile_p, 0, pblk * vab * sizeof(float), st.ctx.stream),
                       "zero ab_vjp btau_tile_p");
            for (std::size_t qi = 0; qi < qblk; ++qi) {
              const float* const ma_q = ma + qi * vaa;
              const float* const mb_q = mb + qi * vbb;
              const float* const ba_q = ba_q0 + qi * s1a;
              const float* const bb_q = bb_q0 + qi * s1b;
              uhf_rm_gemm_f32(bh, false, false, pblk * va, vb, vb, 1.0f, byp, mb_q, 0.0f, t_y_p,
                              "uhf_ab_vjp_f32 pblk T_y");
              uhf_rm_gemm_batched_f32(bh, true, false, va, vb, va, 1.0f, ma_q, 0, t_y_p,
                                      static_cast<long long>(vab), 1.0f, btau_tile_p,
                                      static_cast<long long>(vab), pblk,
                                      "uhf_ab_vjp_f32 pblk btau_y");
              uhf_rm_gemm_f32(bh, false, false, pblk * oa, vb, ob, 1.0f, bhp, bb_q, 0.0f,
                              buf_oavb_p, "uhf_ab_vjp_f32 pblk T_h");
              uhf_rm_gemm_batched_f32(bh, true, false, va, vb, oa, 1.0f, ba_q, 0, buf_oavb_p,
                                      static_cast<long long>(oavb), 1.0f, btau_tile_p,
                                      static_cast<long long>(vab), pblk,
                                      "uhf_ab_vjp_f32 pblk btau_h");
              uhf_rm_gemm_batched_f32(bh, false, false, oa, vb, va, 1.0f, ba_q, 0, tau_sl,
                                      static_cast<long long>(vab), 0.0f, buf_oavb_p,
                                      static_cast<long long>(oavb), pblk, "uhf_ab_vjp_f32 pblk GL");
              uhf_rm_gemm_batched_f32(
                  bh, false, true, oa, va, vb, -1.0f, buf_oavb_p, static_cast<long long>(oavb),
                  t_y_p, static_cast<long long>(vab), 0.0f, bt1_p, static_cast<long long>(s1a),
                  pblk, "uhf_ab_vjp_f32 pblk bt1a");
              launch_uhf_reduce_sum_p_f32_to_f64(bt1_p, st.d_lam_bt1a.data(), pblk, s1a,
                                                 st.ctx.stream);
              uhf_rm_gemm_f32(bh, false, true, pblk * va, ob, vb, 1.0f, tau_sl, bb_q, 0.0f,
                              buf_vaob1_p, "uhf_ab_vjp_f32 pblk GR");
              uhf_rm_gemm_batched_f32(bh, false, false, va, ob, va, 1.0f, ma_q, 0, buf_vaob1_p,
                                      static_cast<long long>(vaob), 0.0f, buf_vaob2_p,
                                      static_cast<long long>(vaob), pblk, "uhf_ab_vjp_f32 pblk Sb");
              uhf_rm_gemm_batched_f32(
                  bh, true, false, ob, vb, va, -1.0f, buf_vaob2_p, static_cast<long long>(vaob),
                  byp, static_cast<long long>(vab), 0.0f, bt1_p, static_cast<long long>(s1b), pblk,
                  "uhf_ab_vjp_f32 pblk bt1b");
              launch_uhf_reduce_sum_p_f32_to_f64(bt1_p, st.d_lam_bt1b.data(), pblk, s1b,
                                                 st.ctx.stream);
            }
            launch_uhf_accum_f32_to_f64(d_btau_ab.data() + p0 * vab, btau_tile_p, pblk * vab,
                                        st.ctx.stream);
          }
          work_acc +=
              ab_aot::df_uccsd_ladder_ab_tile_amp_vjp_contraction_work(pab, oa, ob, va, vb, qblk);
        }
        check_cuda(cudaStreamSynchronize(st.ctx.stream), "sync uhf_ab_vjp_f32 pblk");
        ab_pblk_guard.dismiss();
      }

      launch_axpy(st.d_lam_bt2ab.data(), d_btau_ab.data(), s2ab, st.ctx.stream);
      k_uhf_pullback_bar_tau_ab_t1a<<<static_cast<unsigned>((s1a + kThreads - 1) / kThreads),
                                      kThreads, 0, st.ctx.stream>>>(
          d_btau_ab.data(), st.d_t1b.data(), st.d_lam_bt1a.data(), oa, ob, va, vb);
      k_uhf_pullback_bar_tau_ab_t1b<<<static_cast<unsigned>((s1b + kThreads - 1) / kThreads),
                                      kThreads, 0, st.ctx.stream>>>(
          d_btau_ab.data(), st.d_t1a.data(), st.d_lam_bt1b.data(), oa, ob, va, vb);
      check_cuda(cudaStreamSynchronize(st.ctx.stream), "eval_residual_vjp_fp32 ab sync");
      ab_f32_guard.dismiss();
    }

    bar_t1a.assign(s1a, 0.0);
    bar_t1b.assign(s1b, 0.0);
    bar_t2aa.assign(s2aa, 0.0);
    bar_t2ab.assign(s2ab, 0.0);
    bar_t2bb.assign(s2bb, 0.0);
    download_into(bar_t1a, st.d_lam_bt1a.data(), st.ctx.stream);
    download_into(bar_t1b, st.d_lam_bt1b.data(), st.ctx.stream);
    download_into(bar_t2aa, st.d_lam_bt2aa.data(), st.ctx.stream);
    download_into(bar_t2ab, st.d_lam_bt2ab.data(), st.ctx.stream);
    download_into(bar_t2bb, st.d_lam_bt2bb.data(), st.ctx.stream);
    st.ctx.sync_and_check_finite("UhfCcsdCudaEngine::eval_residual_vjp_fp32");

    auto all_finite = [](const std::vector<double>& v) {
      return std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); });
    };
    if (!all_finite(bar_t1a) || !all_finite(bar_t1b) || !all_finite(bar_t2aa) ||
        !all_finite(bar_t2ab) || !all_finite(bar_t2bb)) {
      st.release_lambda_fp32_cache();
      return false;
    }
    return true;
  } catch (...) {
    (void)cudaGetLastError();
    if (st.ctx.stream != nullptr && st.ctx.d_nonfinite.data() != nullptr) {
      (void)cudaMemsetAsync(st.ctx.d_nonfinite.data(), 0, sizeof(int), st.ctx.stream);
      (void)cudaStreamSynchronize(st.ctx.stream);
    }
    st.release_lambda_fp32_cache();
    return false;
  }
}

void UhfCcsdCudaEngine::eval_triples(
    std::span<const double> eps_oa, std::span<const double> eps_va, std::span<const double> eps_ob,
    std::span<const double> eps_vb, std::span<const double> t1a, std::span<const double> t1b,
    std::span<const double> t2aa, std::span<const double> t2ab, std::span<const double> t2bb,
    std::span<const double> fov_a, std::span<const double> fov_b, UhfTriplesPass pass,
    std::span<const double> w_occ_a, std::span<const double> w_occ_b, double& e_total_out,
    std::array<double, 4>& sector_energies_out, std::array<double, 4>& sector_triples_out,
    std::vector<double>& e_occ_a_out, std::vector<double>& e_occ_b_out,
    std::vector<double>* bar_t1a, std::vector<double>* bar_t1b, std::vector<double>* bar_t2aa,
    std::vector<double>* bar_t2ab, std::vector<double>* bar_t2bb, UccsdIntegralCotangentsView* bg,
    std::size_t& work_acc) {
  const bool do_rev = pass != UhfTriplesPass::Energy;
  const bool do_energy = pass != UhfTriplesPass::WeightedAdjoint;
  (void)fov_a;
  (void)fov_b;
  namespace ss_aot = generativeqc::cc::uhf_triples_ss_cuda_aot;
  namespace aab_aot = generativeqc::cc::uhf_triples_aab_cuda_aot;
  auto& st = *impl_;
  st.release_hoist_scratch();
  st.release_fp32_cache();
  st.release_lambda_fp32_cache();
  st.release_resident_vvvv_cache();
  const std::size_t oa = st.oa, ob = st.ob, va = st.va, vb = st.vb, n_aux = st.n_aux;

  e_total_out = 0.0;
  sector_energies_out.fill(0.0);
  sector_triples_out.fill(0.0);
  e_occ_a_out.assign(oa, 0.0);
  e_occ_b_out.assign(ob, 0.0);

  // Declare all local device buffers and host DMA buffers before entry_sync_guard
  // so unwinding drains st.ctx.stream before freeing any device or host storage.
  CcDeviceBuffer<double> d_eps_va, d_eps_vb;
  CcDeviceBuffer<double> d_sec_e, d_e_occ_a, d_e_occ_b;
  CcDeviceBuffer<double> d_bt1a, d_bt1b, d_bt2aa, d_bt2ab, d_bt2bb;
  CcDeviceBuffer<double> d_beoa, d_beob, d_beva, d_bevb;
  CcDeviceBuffer<double> d_bfov_a, d_bfov_b;
  CcDeviceBuffer<double> d_bgoovv_aa, d_bgoovv_ab, d_bgoovv_bb;
  CcDeviceBuffer<double> d_bgooov_aa, d_bgooov_ab, d_bgooov_ba, d_bgooov_bb;
  CcDeviceBuffer<double> d_bba_ov, d_bba_vv, d_bbb_ov, d_bbb_vv;
  CcDeviceBuffer<double> d_c_tmp, d_bar_c_tmp;
  CcDeviceBuffer<double> d_t2ba, d_goovv_ba, d_bt2_ba, d_bgoovv_ba;
  std::vector<double> t2ba, goovv_ba;
  std::vector<double> sec_e_h(4, 0.0);
  std::vector<double> h_bt1a, h_bt1b, h_bt2aa, h_bt2ab, h_bt2bb, h_bt2ba;
  std::vector<double> h_beoa, h_beob, h_beva, h_bevb, h_bfov_a, h_bfov_b;
  std::vector<double> h_bgoovv_aa, h_bgoovv_ab, h_bgoovv_bb, h_bgoovv_ba;
  std::vector<double> h_bgooov_aa, h_bgooov_ab, h_bgooov_ba, h_bgooov_bb;
  std::vector<double> h_bba_ov, h_bba_vv, h_bbb_ov, h_bbb_vv;
  StreamSyncOnUnwind entry_sync_guard(st.ctx.stream);
  upload_into(st.d_t1a, t1a, st.ctx.stream);
  upload_into(st.d_t1b, t1b, st.ctx.stream);
  upload_into(st.d_t2aa, t2aa, st.ctx.stream);
  upload_into(st.d_t2ab, t2ab, st.ctx.stream);
  upload_into(st.d_t2bb, t2bb, st.ctx.stream);
  d_eps_va = upload_span(eps_va, st.ctx.stream);
  d_eps_vb = upload_span(eps_vb, st.ctx.stream);

  const double min_eva =
      min_finite_val(eps_va, "singular or non-finite triples energy denominator");
  const double min_evb =
      min_finite_val(eps_vb, "singular or non-finite triples energy denominator");

  d_sec_e = make_zero_buf(4, st.ctx.stream);
  d_e_occ_a = make_zero_buf(oa, st.ctx.stream);
  d_e_occ_b = make_zero_buf(ob, st.ctx.stream);

  if (do_rev) {
    d_bt1a = make_zero_buf(oa * va, st.ctx.stream);
    d_bt1b = make_zero_buf(ob * vb, st.ctx.stream);
    d_bt2aa = make_zero_buf(oa * oa * va * va, st.ctx.stream);
    d_bt2ab = make_zero_buf(oa * ob * va * vb, st.ctx.stream);
    d_bt2bb = make_zero_buf(ob * ob * vb * vb, st.ctx.stream);
    d_beoa = make_zero_buf(oa, st.ctx.stream);
    d_beob = make_zero_buf(ob, st.ctx.stream);
    d_beva = make_zero_buf(va, st.ctx.stream);
    d_bevb = make_zero_buf(vb, st.ctx.stream);
    d_bfov_a = make_zero_buf(oa * va, st.ctx.stream);
    d_bfov_b = make_zero_buf(ob * vb, st.ctx.stream);
    d_bgoovv_aa = make_zero_buf(oa * oa * va * va, st.ctx.stream);
    d_bgoovv_ab = make_zero_buf(oa * ob * va * vb, st.ctx.stream);
    d_bgoovv_bb = make_zero_buf(ob * ob * vb * vb, st.ctx.stream);
    d_bgooov_aa = make_zero_buf(oa * oa * oa * va, st.ctx.stream);
    d_bgooov_ab = make_zero_buf(oa * ob * oa * vb, st.ctx.stream);
    d_bgooov_ba = make_zero_buf(ob * oa * ob * va, st.ctx.stream);
    d_bgooov_bb = make_zero_buf(ob * ob * ob * vb, st.ctx.stream);
    d_bba_ov = make_zero_buf(n_aux * oa * va, st.ctx.stream);
    d_bba_vv = make_zero_buf(n_aux * va * va, st.ctx.stream);
    d_bbb_ov = make_zero_buf(n_aux * ob * vb, st.ctx.stream);
    d_bbb_vv = make_zero_buf(n_aux * vb * vb, st.ctx.stream);
  }

  // Reusable per-occupied O(V^3) chemists' scratch on GPU.
  const std::size_t vmax = std::max(va, vb);
  d_c_tmp = CcDeviceBuffer<double>(vmax * vmax * vmax);
  d_bar_c_tmp = CcDeviceBuffer<double>(do_rev ? vmax * vmax * vmax : 0);

  const std::size_t rev_accum_bytes =
      do_rev ? (oa * va + ob * vb + oa * oa * va * va + oa * ob * va * vb + ob * ob * vb * vb + oa +
                ob + va + vb + oa * va + ob * vb + oa * oa * va * va + oa * ob * va * vb +
                ob * ob * vb * vb + oa * oa * oa * va + oa * ob * oa * vb + ob * oa * ob * va +
                ob * ob * ob * vb + n_aux * (oa * va + va * va + ob * vb + vb * vb)) *
                   sizeof(double)
             : 0;
  auto compute_triples_cache_cap = [&](std::size_t channel_extra_bytes) -> std::size_t {
    constexpr std::size_t kMaxTriplesSlabCacheBytes = 9216ULL
                                                      << 20;  // 9 GiB cap (strictly budget-bounded)
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return 0;
    std::size_t cap = std::min<std::size_t>(free_bytes / 2, kMaxTriplesSlabCacheBytes);
    if (st.device_memory_budget_bytes > 0) {
      const std::size_t base_bytes = st.resident_integral_bytes() + rev_accum_bytes +
                                     (do_rev ? 2ULL : 1ULL) * vmax * vmax * vmax * sizeof(double) +
                                     channel_extra_bytes;
      const std::size_t rem = (st.device_memory_budget_bytes > base_bytes)
                                  ? (st.device_memory_budget_bytes - base_bytes)
                                  : 0;
      cap = std::min(cap, rem);
    }
    return cap;
  };

  const double one = 1.0, zero = 0.0;
  auto build_govvv_slab_gpu = [&](std::size_t o_s, std::size_t v_s, std::size_t v_t, std::size_t m,
                                  bool same_spin, const double* d_b_ov_s, const double* d_b_vv_t,
                                  double* d_g_dst) {
    const std::size_t vtt = v_t * v_t;
    if (v_s == 0 || vtt == 0 || n_aux == 0) return;
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, true, static_cast<int>(vtt), static_cast<int>(v_s),
                static_cast<int>(n_aux), one, d_b_vv_t, static_cast<int>(vtt), d_b_ov_s + m * v_s,
                static_cast<int>(o_s * v_s), zero, d_c_tmp.data(), static_cast<int>(vtt),
                "cc_col_gemm uhf triples govvv slab");
    const std::size_t total = v_t * v_s * v_t;
    constexpr unsigned int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    k_c_to_govvv_slab<<<blocks, kThreads, 0, st.ctx.stream>>>(d_c_tmp.data(), d_g_dst, v_s, v_t,
                                                              same_spin);
  };

  auto pullback_govvv_slab_gpu = [&](std::size_t o_s, std::size_t v_s, std::size_t v_t,
                                     std::size_t m, bool same_spin, const double* d_bar_g,
                                     const double* d_b_ov_s, const double* d_b_vv_t,
                                     double* d_bar_b_ov_s, double* d_bar_b_vv_t) {
    const std::size_t vtt = v_t * v_t;
    if (v_s == 0 || vtt == 0 || n_aux == 0) return;
    const std::size_t total = v_s * vtt;
    constexpr unsigned int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    k_bar_govvv_to_bar_c_slab<<<blocks, kThreads, 0, st.ctx.stream>>>(d_bar_g, d_bar_c_tmp.data(),
                                                                      v_s, v_t, same_spin);
    cc_col_gemm(st.ctx.blas_ctx.handle(), true, false, static_cast<int>(v_s),
                static_cast<int>(n_aux), static_cast<int>(vtt), one, d_bar_c_tmp.data(),
                static_cast<int>(vtt), d_b_vv_t, static_cast<int>(vtt), one, d_bar_b_ov_s + m * v_s,
                static_cast<int>(o_s * v_s), "cc_col_gemm uhf triples pullback bar_b_ov");
    cc_col_gemm(st.ctx.blas_ctx.handle(), false, false, static_cast<int>(vtt),
                static_cast<int>(n_aux), static_cast<int>(v_s), one, d_bar_c_tmp.data(),
                static_cast<int>(vtt), d_b_ov_s + m * v_s, static_cast<int>(o_s * v_s), one,
                d_bar_b_vv_t, static_cast<int>(vtt), "cc_col_gemm uhf triples pullback bar_b_vv");
  };

  // Same-spin channels: 0 (aaa) and 3 (bbb).
  auto eval_same_spin_gpu = [&](std::size_t o, std::size_t v, std::span<const double> eps_o,
                                std::span<const double> eps_v, double min_ev, const double* d_eps_v,
                                const double* d_t1, const double* d_t2, const double* d_fov,
                                const double* d_goovv, const double* d_gooov, const double* d_b_ov,
                                const double* d_b_vv, double* d_e_occ_s, std::size_t sec_idx,
                                std::span<const double> w_occ, double* d_bt1, double* d_bt2,
                                double* d_beo, double* d_bev, double* d_bfov, double* d_bgoovv,
                                double* d_bgooov, double* d_bar_b_ov, double* d_bar_b_vv) {
    if (o < 3 || v < 3) return;
    const std::size_t vv = v * v, vvv = v * vv, ov = o * v;
    std::vector<double> eo_sum_h, w_h;
    for (std::size_t i = 0; i < o; ++i)
      for (std::size_t j = i + 1; j < o; ++j)
        for (std::size_t k = j + 1; k < o; ++k) {
          const double es = eps_o[i] + eps_o[j] + eps_o[k];
          check_denom_3d_fast(es, eps_v, eps_v, eps_v, min_ev, min_ev, min_ev,
                              "singular or non-finite same-spin triples energy denominator");
          eo_sum_h.push_back(es);
          if (do_rev) {
            w_h.push_back(w_occ.empty() ? 1.0 : ((w_occ[i] + w_occ[j] + w_occ[k]) / 3.0));
          }
        }
    sector_triples_out[sec_idx] = static_cast<double>(eo_sum_h.size());
    CcDeviceBuffer<double> d_eo_sum, d_w;
    CcDeviceBuffer<double> d_g_cache, d_bg_cache;
    CcDeviceBuffer<double> d_gi, d_gj, d_gk, d_bgi, d_bgj;
    StreamSyncOnUnwind channel_guard(st.ctx.stream);
    d_eo_sum = upload_span(eo_sum_h, st.ctx.stream);
    if (do_rev) d_w = upload_span(w_h, st.ctx.stream);

    std::size_t arena_sz = ss_aot::uhf_triple_ss_primal_arena_elements(o, v);
    if (do_rev) arena_sz = std::max(arena_sz, ss_aot::uhf_triple_ss_vjp_arena_elements(o, v));
    st.d_arena.ensure_capacity(arena_sz);
    const std::size_t p_work = ss_aot::uhf_triple_ss_primal_contraction_work(o, v);
    const std::size_t v_work = do_rev ? ss_aot::uhf_triple_ss_vjp_contraction_work(o, v) : 0;

    // Dynamic memory-budgeted (V, bar_V) slab cache supporting partial-slot fallback.
    // Caches highest-index occupied orbitals [ss_cache_start, o) first because inner k/j
    // loops access larger indices O(o^2) times. RAII buffers free immediately on channel exit.
    const std::size_t ss_slot_bytes = vvv * sizeof(double) * (do_rev ? 2ULL : 1ULL);
    const std::size_t ss_fallback_bytes = vvv * sizeof(double) * (do_rev ? 5ULL : 3ULL);
    const std::size_t ss_cap_bytes = compute_triples_cache_cap(arena_sz * sizeof(double));
    std::size_t ss_cache_slots = 0;
    if (ss_slot_bytes > 0 && ss_cap_bytes >= o * ss_slot_bytes) {
      ss_cache_slots = o;
    } else if (ss_slot_bytes > 0 && ss_cap_bytes > ss_fallback_bytes) {
      ss_cache_slots = std::min<std::size_t>(o, (ss_cap_bytes - ss_fallback_bytes) / ss_slot_bytes);
    }
    const bool need_ss_fallback = (ss_cache_slots < o);
    const std::size_t ss_cache_start = o - ss_cache_slots;

    d_g_cache = CcDeviceBuffer<double>(ss_cache_slots * vvv);
    d_bg_cache = CcDeviceBuffer<double>((ss_cache_slots > 0 && do_rev) ? ss_cache_slots * vvv : 0);
    d_gi = CcDeviceBuffer<double>(need_ss_fallback ? vvv : 0);
    d_gj = CcDeviceBuffer<double>(need_ss_fallback ? vvv : 0);
    d_gk = CcDeviceBuffer<double>(need_ss_fallback ? vvv : 0);
    d_bgi = CcDeviceBuffer<double>((need_ss_fallback && do_rev) ? vvv : 0);
    d_bgj = CcDeviceBuffer<double>((need_ss_fallback && do_rev) ? vvv : 0);

    if (ss_cache_slots > 0) {
      for (std::size_t m = ss_cache_start; m < o; ++m) {
        build_govvv_slab_gpu(o, v, v, m, true, d_b_ov, d_b_vv,
                             d_g_cache.data() + (m - ss_cache_start) * vvv);
      }
      if (do_rev) {
        check_cuda(cudaMemsetAsync(d_bg_cache.data(), 0, ss_cache_slots * vvv * sizeof(double),
                                   st.ctx.stream),
                   "zero d_bg_cache");
      }
    }

    // Batched abcijk tiling for UHF same-spin (aaa/bbb) triples via triples_dgemm_dispatch.
    std::size_t B_k_ss = 0;
    if (st.batched_triples_enabled && ss_cache_slots == o && o >= 3 && v >= 2) {
      constexpr std::size_t kHardVramCap = 40000ULL * (1ULL << 20);
      constexpr std::size_t kSafety = 2560ULL << 20;
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const std::size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
        std::size_t avail =
            (used_b + kSafety < kHardVramCap) ? (kHardVramCap - used_b - kSafety) : 0;
        avail = std::min(avail, (free_b * 3) / 4);
        if (st.device_memory_budget_bytes > 0) {
          const std::size_t owned = st.resident_integral_bytes() + rev_accum_bytes +
                                    (do_rev ? 2ULL : 1ULL) * vmax * vmax * vmax * sizeof(double) +
                                    arena_sz * sizeof(double) + ss_cache_slots * ss_slot_bytes;
          avail = std::min(avail, (st.device_memory_budget_bytes > owned)
                                      ? (st.device_memory_budget_bytes - owned)
                                      : 0);
        }
        const std::size_t per_b = (3ULL * vvv + 4 * vv + 4 * ov) * sizeof(double);
        const std::size_t cand_b =
            std::min<std::size_t>(std::min<std::size_t>(o, 8), avail / per_b);
        if (cand_b >= 2) B_k_ss = cand_b;
      }
    }

    if (B_k_ss >= 2) {
      constexpr unsigned int kThreads = 256;
      const std::size_t n_blk_ss = (vvv + kThreads - 1) / kThreads;
      CcDeviceBuffer<double> d_wsum_b(B_k_ss * vvv);
      CcDeviceBuffer<double> d_tmp_b(B_k_ss * vvv);
      CcDeviceBuffer<double> d_barw_b(do_rev ? B_k_ss * vvv : 0);
      CcDeviceBuffer<double> d_blk_e(do_energy ? B_k_ss * n_blk_ss : 0);
      CcDeviceBuffer<double> d_blk_bd(do_rev ? B_k_ss * n_blk_ss : 0);
      CcDeviceBuffer<double> d_t2_pack(B_k_ss * vv);
      CcDeviceBuffer<double> d_go_pack(B_k_ss * ov);
      CcDeviceBuffer<double> d_bt2_pack(do_rev ? B_k_ss * vv : 0);
      CcDeviceBuffer<double> d_bgo_pack(do_rev ? B_k_ss * ov : 0);
      StreamSyncOnUnwind ss_batch_guard(st.ctx.stream);
      cublasHandle_t bh = st.ctx.blas_ctx.handle();
      std::size_t idx = 0;
      for (std::size_t i = 0; i < o; ++i) {
        const double* const gi_p = d_g_cache.data() + i * vvv;
        double* const bgi_p = do_rev ? (d_bg_cache.data() + i * vvv) : nullptr;
        const double* const t2i_p = d_t2 + i * o * vv;
        double* const bt2i_p = do_rev ? (d_bt2 + i * o * vv) : nullptr;
        for (std::size_t j = i + 1; j < o; ++j) {
          const double* const gj_p = d_g_cache.data() + j * vvv;
          double* const bgj_p = do_rev ? (d_bg_cache.data() + j * vvv) : nullptr;
          const double* const t2j_p = d_t2 + j * o * vv;
          double* const bt2j_p = do_rev ? (d_bt2 + j * o * vv) : nullptr;
          for (std::size_t k0 = j + 1; k0 < o; k0 += B_k_ss) {
            const std::size_t B = std::min(B_k_ss, o - k0);
            const unsigned int blk_bvvv =
                static_cast<unsigned int>((B * vvv + kThreads - 1) / kThreads);
            const unsigned int blk_bvv =
                static_cast<unsigned int>((B * vv + kThreads - 1) / kThreads);
            const unsigned int blk_bov =
                static_cast<unsigned int>((B * ov + kThreads - 1) / kThreads);

            // Term 1 (i; j,k): t2_jk[B*v, v] * govvv_i[v, vv] (swap_bc) - gooov_jk^T[B*v, o] *
            // t2_i[o, vv]
            triples_dgemm_dispatch(bh, false, false, B * v, vv, v, 1.0, d_t2 + (j * o + k0) * vv, v,
                                   gi_p, vv, 0.0, d_tmp_b.data(), vv, "uhf_tri_ss_b fwd t2_jk*gi");
            k_uhf_tri_ss_accum_w<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_wsum_b.data(), B, v, 1.0, /*swap_bc=*/true, /*overwrite=*/true);
            k_uhf_tri_pack_k_rows<<<blk_bov, kThreads, 0, st.ctx.stream>>>(
                d_gooov + (j * o + k0) * ov, ov, d_go_pack.data(), B, o, v, /*transpose_rc=*/true);
            triples_dgemm_dispatch(bh, false, false, B * v, vv, o, -1.0, d_go_pack.data(), o, t2i_p,
                                   vv, 0.0, d_tmp_b.data(), vv, "uhf_tri_ss_b fwd go_jk*t2i");
            k_uhf_tri_ss_accum_w<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_wsum_b.data(), B, v, 1.0, /*swap_bc=*/false, false);

            // Term 2 (j; k,i): t2_ki[B*v, v] * govvv_j[v, vv] (swap_bc) - gooov_ki^T[B*v, o] *
            // t2_j[o, vv]
            k_uhf_tri_pack_k_rows<<<blk_bvv, kThreads, 0, st.ctx.stream>>>(
                d_t2 + (k0 * o + i) * vv, o * vv, d_t2_pack.data(), B, v, v, false);
            triples_dgemm_dispatch(bh, false, false, B * v, vv, v, 1.0, d_t2_pack.data(), v, gj_p,
                                   vv, 0.0, d_tmp_b.data(), vv, "uhf_tri_ss_b fwd t2_ki*gj");
            k_uhf_tri_ss_accum_w<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_wsum_b.data(), B, v, 1.0, /*swap_bc=*/true, false);
            k_uhf_tri_pack_k_rows<<<blk_bov, kThreads, 0, st.ctx.stream>>>(
                d_gooov + (k0 * o + i) * ov, o * ov, d_go_pack.data(), B, o, v, true);
            triples_dgemm_dispatch(bh, false, false, B * v, vv, o, -1.0, d_go_pack.data(), o, t2j_p,
                                   vv, 0.0, d_tmp_b.data(), vv, "uhf_tri_ss_b fwd go_ki*t2j");
            k_uhf_tri_ss_accum_w<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_wsum_b.data(), B, v, 1.0, /*swap_bc=*/false, false);

            // Term 3 (k; i,j): batched(t2_ij[v, v] * govvv_k[v, vv]) (swap_bc) -
            // batched(gooov_ij^T[v, o] * t2_k[o, vv])
            triples_dgemm_batched_dispatch(
                bh, false, false, v, vv, v, 1.0, d_t2 + (i * o + j) * vv, v, 0,
                d_g_cache.data() + k0 * vvv, vv, static_cast<long long>(vvv), 0.0, d_tmp_b.data(),
                vv, static_cast<long long>(vvv), B, "uhf_tri_ss_b fwd t2_ij*gk");
            k_uhf_tri_ss_accum_w<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_wsum_b.data(), B, v, 1.0, /*swap_bc=*/true, false);
            triples_dgemm_batched_dispatch(
                bh, true, false, v, vv, o, -1.0, d_gooov + (i * o + j) * ov, v, 0,
                d_t2 + k0 * o * vv, vv, static_cast<long long>(o * vv), 0.0, d_tmp_b.data(), vv,
                static_cast<long long>(vvv), B, "uhf_tri_ss_b fwd go_ij*t2k");
            k_uhf_tri_ss_accum_w<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_wsum_b.data(), B, v, 1.0, /*swap_bc=*/false, false);

            const dim3 grid_e(static_cast<unsigned int>(n_blk_ss), static_cast<unsigned int>(B));
            k_uhf_tri_ss_energy_vjp_batch<<<grid_e, kThreads, 0, st.ctx.stream>>>(
                d_wsum_b.data(), d_eps_v, d_eo_sum.data() + idx,
                do_rev ? (d_w.data() + idx) : nullptr, d_t1 + i * v, d_t1 + j * v, d_t1 + k0 * v,
                d_fov + i * v, d_fov + j * v, d_fov + k0 * v, d_goovv + (i * o + j) * vv,
                d_goovv + (j * o + k0) * vv, d_goovv + (k0 * o + i) * vv, o * vv,
                d_t2 + (i * o + j) * vv, d_t2 + (j * o + k0) * vv, d_t2 + (k0 * o + i) * vv, o * vv,
                B, v, do_energy, do_rev, do_energy ? d_blk_e.data() : nullptr,
                do_rev ? d_blk_bd.data() : nullptr, do_rev ? d_barw_b.data() : nullptr, d_bev,
                do_rev ? (d_bt1 + i * v) : nullptr, do_rev ? (d_bt1 + j * v) : nullptr,
                do_rev ? (d_bt1 + k0 * v) : nullptr, do_rev ? (d_bfov + i * v) : nullptr,
                do_rev ? (d_bfov + j * v) : nullptr, do_rev ? (d_bfov + k0 * v) : nullptr,
                do_rev ? (d_bgoovv + (i * o + j) * vv) : nullptr,
                do_rev ? (d_bgoovv + (j * o + k0) * vv) : nullptr,
                do_rev ? (d_bgoovv + (k0 * o + i) * vv) : nullptr,
                do_rev ? (d_bt2 + (i * o + j) * vv) : nullptr,
                do_rev ? (d_bt2 + (j * o + k0) * vv) : nullptr,
                do_rev ? (d_bt2 + (k0 * o + i) * vv) : nullptr);
            k_det_reduce_uhf_tri_ss_e_batch<<<1, 1, 0, st.ctx.stream>>>(
                do_energy ? d_blk_e.data() : nullptr, do_rev ? d_blk_bd.data() : nullptr, n_blk_ss,
                B, i, j, k0, do_energy, do_rev, d_sec_e.data() + sec_idx, d_e_occ_s, d_beo);

            if (do_rev) {
              // d_tmp_b = swap_bc(d_barw_b) for the 3 O(V^4) reverse contractions
              k_uhf_tri_swap_bc<<<blk_bvvv, kThreads, 0, st.ctx.stream>>>(
                  d_barw_b.data(), d_tmp_b.data(), B, v, v, v);
              // Rev Term 1 (i; j,k):
              triples_dgemm_dispatch(bh, false, true, B * v, v, vv, 1.0, d_tmp_b.data(), vv, gi_p,
                                     vv, 1.0, d_bt2 + (j * o + k0) * vv, v,
                                     "uhf_tri_ss_b rev bt2_jk");
              triples_dgemm_dispatch(bh, true, false, v, vv, B * v, 1.0, d_t2 + (j * o + k0) * vv,
                                     v, d_tmp_b.data(), vv, 1.0, bgi_p, vv, "uhf_tri_ss_b rev bgi");
              k_uhf_tri_pack_k_rows<<<blk_bov, kThreads, 0, st.ctx.stream>>>(
                  d_gooov + (j * o + k0) * ov, ov, d_go_pack.data(), B, o, v, true);
              triples_dgemm_dispatch(bh, true, false, o, vv, B * v, -1.0, d_go_pack.data(), o,
                                     d_barw_b.data(), vv, 1.0, bt2i_p, vv, "uhf_tri_ss_b rev bt2i");
              triples_dgemm_dispatch(bh, false, true, B * v, o, vv, -1.0, d_barw_b.data(), vv,
                                     t2i_p, vv, 0.0, d_bgo_pack.data(), o,
                                     "uhf_tri_ss_b rev bgo_jk");
              k_uhf_tri_unpack_k_rows_add<<<blk_bov, kThreads, 0, st.ctx.stream>>>(
                  d_bgo_pack.data(), d_bgooov + (j * o + k0) * ov, ov, B, o, v, true);

              // Rev Term 2 (j; k,i):
              k_uhf_tri_pack_k_rows<<<blk_bvv, kThreads, 0, st.ctx.stream>>>(
                  d_t2 + (k0 * o + i) * vv, o * vv, d_t2_pack.data(), B, v, v, false);
              triples_dgemm_dispatch(bh, false, true, B * v, v, vv, 1.0, d_tmp_b.data(), vv, gj_p,
                                     vv, 0.0, d_bt2_pack.data(), v, "uhf_tri_ss_b rev bt2_ki");
              k_uhf_tri_unpack_k_rows_add<<<blk_bvv, kThreads, 0, st.ctx.stream>>>(
                  d_bt2_pack.data(), d_bt2 + (k0 * o + i) * vv, o * vv, B, v, v, false);
              triples_dgemm_dispatch(bh, true, false, v, vv, B * v, 1.0, d_t2_pack.data(), v,
                                     d_tmp_b.data(), vv, 1.0, bgj_p, vv, "uhf_tri_ss_b rev bgj");
              k_uhf_tri_pack_k_rows<<<blk_bov, kThreads, 0, st.ctx.stream>>>(
                  d_gooov + (k0 * o + i) * ov, o * ov, d_go_pack.data(), B, o, v, true);
              triples_dgemm_dispatch(bh, true, false, o, vv, B * v, -1.0, d_go_pack.data(), o,
                                     d_barw_b.data(), vv, 1.0, bt2j_p, vv, "uhf_tri_ss_b rev bt2j");
              triples_dgemm_dispatch(bh, false, true, B * v, o, vv, -1.0, d_barw_b.data(), vv,
                                     t2j_p, vv, 0.0, d_bgo_pack.data(), o,
                                     "uhf_tri_ss_b rev bgo_ki");
              k_uhf_tri_unpack_k_rows_add<<<blk_bov, kThreads, 0, st.ctx.stream>>>(
                  d_bgo_pack.data(), d_bgooov + (k0 * o + i) * ov, o * ov, B, o, v, true);

              // Rev Term 3 (k; i,j):
              triples_dgemm_batched_dispatch(
                  bh, true, false, v, vv, v, 1.0, d_t2 + (i * o + j) * vv, v, 0, d_tmp_b.data(), vv,
                  static_cast<long long>(vvv), 1.0, d_bg_cache.data() + k0 * vvv, vv,
                  static_cast<long long>(vvv), B, "uhf_tri_ss_b rev bgk");
              triples_dgemm_batched_dispatch(
                  bh, false, false, o, vv, v, -1.0, d_gooov + (i * o + j) * ov, v, 0,
                  d_barw_b.data(), vv, static_cast<long long>(vvv), 1.0, d_bt2 + k0 * o * vv, vv,
                  static_cast<long long>(o * vv), B, "uhf_tri_ss_b rev bt2k");
              for (std::size_t bk = 0; bk < B; ++bk) {
                triples_dgemm_dispatch(bh, false, true, v, v, vv, 1.0, d_tmp_b.data() + bk * vvv,
                                       vv, d_g_cache.data() + (k0 + bk) * vvv, vv, 1.0,
                                       d_bt2 + (i * o + j) * vv, v, "uhf_tri_ss_b rev bt2_ij");
                triples_dgemm_dispatch(bh, false, true, o, v, vv, -1.0, d_t2 + (k0 + bk) * o * vv,
                                       vv, d_barw_b.data() + bk * vvv, vv, 1.0,
                                       d_bgooov + (i * o + j) * ov, v, "uhf_tri_ss_b rev bgo_ij");
              }
            }
            idx += B;
            work_acc += B * (do_rev ? v_work : p_work);
          }
        }
      }
      check_cuda(cudaStreamSynchronize(st.ctx.stream), "sync uhf_tri_ss_batched");
      ss_batch_guard.dismiss();
    } else {
      std::size_t idx = 0;
      for (std::size_t i = 0; i < o; ++i) {
        const bool i_cached = (i >= ss_cache_start);
        const double* gi_ptr =
            i_cached ? (d_g_cache.data() + (i - ss_cache_start) * vvv) : d_gi.data();
        double* bgi_ptr =
            do_rev ? (i_cached ? (d_bg_cache.data() + (i - ss_cache_start) * vvv) : d_bgi.data())
                   : nullptr;
        if (!i_cached) {
          build_govvv_slab_gpu(o, v, v, i, true, d_b_ov, d_b_vv, d_gi.data());
          if (do_rev)
            check_cuda(cudaMemsetAsync(d_bgi.data(), 0, vvv * sizeof(double), st.ctx.stream),
                       "zero d_bgi");
        }
        for (std::size_t j = i + 1; j < o; ++j) {
          const bool j_cached = (j >= ss_cache_start);
          const double* gj_ptr =
              j_cached ? (d_g_cache.data() + (j - ss_cache_start) * vvv) : d_gj.data();
          double* bgj_ptr =
              do_rev ? (j_cached ? (d_bg_cache.data() + (j - ss_cache_start) * vvv) : d_bgj.data())
                     : nullptr;
          if (!j_cached) {
            build_govvv_slab_gpu(o, v, v, j, true, d_b_ov, d_b_vv, d_gj.data());
            if (do_rev)
              check_cuda(cudaMemsetAsync(d_bgj.data(), 0, vvv * sizeof(double), st.ctx.stream),
                         "zero d_bgj");
          }
          for (std::size_t k = j + 1; k < o; ++k) {
            const bool k_cached = (k >= ss_cache_start);
            const double* gk_ptr =
                k_cached ? (d_g_cache.data() + (k - ss_cache_start) * vvv) : d_gk.data();
            if (!k_cached) {
              build_govvv_slab_gpu(o, v, v, k, true, d_b_ov, d_b_vv, d_gk.data());
            }
            ss_aot::uhf_triple_ss_primal_Inputs pin{};
            pin.e_o_sum = d_eo_sum.data() + idx;
            pin.eps_v = d_eps_v;
            pin.fov_i = d_fov + i * v;
            pin.fov_j = d_fov + j * v;
            pin.fov_k = d_fov + k * v;
            pin.gooov_ij = d_gooov + (i * o + j) * ov;
            pin.gooov_jk = d_gooov + (j * o + k) * ov;
            pin.gooov_ki = d_gooov + (k * o + i) * ov;
            pin.goovv_ij = d_goovv + (i * o + j) * vv;
            pin.goovv_jk = d_goovv + (j * o + k) * vv;
            pin.goovv_ki = d_goovv + (k * o + i) * vv;
            pin.govvv_i = gi_ptr;
            pin.govvv_j = gj_ptr;
            pin.govvv_k = gk_ptr;
            pin.t1_i = d_t1 + i * v;
            pin.t1_j = d_t1 + j * v;
            pin.t1_k = d_t1 + k * v;
            pin.t2_i = d_t2 + i * o * vv;
            pin.t2_j = d_t2 + j * o * vv;
            pin.t2_k = d_t2 + k * o * vv;
            pin.t2_ij = d_t2 + (i * o + j) * vv;
            pin.t2_jk = d_t2 + (j * o + k) * vv;
            pin.t2_ki = d_t2 + (k * o + i) * vv;
            if (do_energy && !do_rev) {
              const auto pout = ss_aot::run_uhf_triple_ss_primal_cuda(
                  o, v, pin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
                  st.ctx.stream, st.ctx.d_nonfinite.data());
              k_cc_accum_uhf_triple_energy<<<1, 1, 0, st.ctx.stream>>>(
                  pout.e_triple, i, j, k, d_sec_e.data() + sec_idx, d_e_occ_s, d_e_occ_s);
              work_acc += p_work;
            }

            if (do_rev) {
              ss_aot::uhf_triple_ss_vjp_Inputs vin{};
              vin.bar_e_triple = d_w.data() + idx;
              vin.e_o_sum = pin.e_o_sum;
              vin.eps_v = pin.eps_v;
              vin.fov_i = pin.fov_i;
              vin.fov_j = pin.fov_j;
              vin.fov_k = pin.fov_k;
              vin.gooov_ij = pin.gooov_ij;
              vin.gooov_jk = pin.gooov_jk;
              vin.gooov_ki = pin.gooov_ki;
              vin.goovv_ij = pin.goovv_ij;
              vin.goovv_jk = pin.goovv_jk;
              vin.goovv_ki = pin.goovv_ki;
              vin.govvv_i = pin.govvv_i;
              vin.govvv_j = pin.govvv_j;
              vin.govvv_k = pin.govvv_k;
              vin.t1_i = pin.t1_i;
              vin.t1_j = pin.t1_j;
              vin.t1_k = pin.t1_k;
              vin.t2_i = pin.t2_i;
              vin.t2_j = pin.t2_j;
              vin.t2_k = pin.t2_k;
              vin.t2_ij = pin.t2_ij;
              vin.t2_jk = pin.t2_jk;
              vin.t2_ki = pin.t2_ki;
              const auto vout = ss_aot::run_uhf_triple_ss_vjp_cuda(
                  o, v, vin, st.d_arena.data(), st.d_arena.size(), st.ctx.blas_ctx.handle(),
                  st.ctx.stream, st.ctx.d_nonfinite.data());
              work_acc += v_work;
              if (do_energy) {
                k_cc_accum_uhf_triple_energy<<<1, 1, 0, st.ctx.stream>>>(
                    vout.e_triple, i, j, k, d_sec_e.data() + sec_idx, d_e_occ_s, d_e_occ_s);
              }
              k_cc_accum_diag_o_triple<<<1, 1, 0, st.ctx.stream>>>(vout.bar_e_o_sum, i, j, k, d_beo,
                                                                   d_beo);
              launch_axpy(d_bev, vout.bar_eps_v, v, st.ctx.stream);
              launch_axpy(d_bfov + i * v, vout.bar_fov_i, v, st.ctx.stream);
              launch_axpy(d_bfov + j * v, vout.bar_fov_j, v, st.ctx.stream);
              launch_axpy(d_bfov + k * v, vout.bar_fov_k, v, st.ctx.stream);
              launch_axpy(d_bgooov + (i * o + j) * ov, vout.bar_gooov_ij, ov, st.ctx.stream);
              launch_axpy(d_bgooov + (j * o + k) * ov, vout.bar_gooov_jk, ov, st.ctx.stream);
              launch_axpy(d_bgooov + (k * o + i) * ov, vout.bar_gooov_ki, ov, st.ctx.stream);
              launch_axpy(d_bgoovv + (i * o + j) * vv, vout.bar_goovv_ij, vv, st.ctx.stream);
              launch_axpy(d_bgoovv + (j * o + k) * vv, vout.bar_goovv_jk, vv, st.ctx.stream);
              launch_axpy(d_bgoovv + (k * o + i) * vv, vout.bar_goovv_ki, vv, st.ctx.stream);
              launch_axpy(bgi_ptr, vout.bar_govvv_i, vvv, st.ctx.stream);
              launch_axpy(bgj_ptr, vout.bar_govvv_j, vvv, st.ctx.stream);
              if (k_cached) {
                launch_axpy(d_bg_cache.data() + (k - ss_cache_start) * vvv, vout.bar_govvv_k, vvv,
                            st.ctx.stream);
              } else {
                pullback_govvv_slab_gpu(o, v, v, k, true, vout.bar_govvv_k, d_b_ov, d_b_vv,
                                        d_bar_b_ov, d_bar_b_vv);
              }
              launch_axpy(d_bt1 + i * v, vout.bar_t1_i, v, st.ctx.stream);
              launch_axpy(d_bt1 + j * v, vout.bar_t1_j, v, st.ctx.stream);
              launch_axpy(d_bt1 + k * v, vout.bar_t1_k, v, st.ctx.stream);
              launch_axpy(d_bt2 + i * o * vv, vout.bar_t2_i, o * vv, st.ctx.stream);
              launch_axpy(d_bt2 + j * o * vv, vout.bar_t2_j, o * vv, st.ctx.stream);
              launch_axpy(d_bt2 + k * o * vv, vout.bar_t2_k, o * vv, st.ctx.stream);
              launch_axpy(d_bt2 + (i * o + j) * vv, vout.bar_t2_ij, vv, st.ctx.stream);
              launch_axpy(d_bt2 + (j * o + k) * vv, vout.bar_t2_jk, vv, st.ctx.stream);
              launch_axpy(d_bt2 + (k * o + i) * vv, vout.bar_t2_ki, vv, st.ctx.stream);
            }
            ++idx;
          }
          if (do_rev && !j_cached) {
            pullback_govvv_slab_gpu(o, v, v, j, true, d_bgj.data(), d_b_ov, d_b_vv, d_bar_b_ov,
                                    d_bar_b_vv);
          }
        }
        if (do_rev && !i_cached) {
          pullback_govvv_slab_gpu(o, v, v, i, true, d_bgi.data(), d_b_ov, d_b_vv, d_bar_b_ov,
                                  d_bar_b_vv);
        }
      }
    }
    if (do_rev && ss_cache_slots > 0) {
      for (std::size_t m = ss_cache_start; m < o; ++m) {
        pullback_govvv_slab_gpu(o, v, v, m, true, d_bg_cache.data() + (m - ss_cache_start) * vvv,
                                d_b_ov, d_b_vv, d_bar_b_ov, d_bar_b_vv);
      }
    }
    // Drain queued kernels and H2D DMAs before channel-local device and host
    // buffers (d_eo_sum, d_w, d_g_cache/d_bg_cache, d_gi/gj/gk/bgi/bgj, eo_sum_h, w_h) are freed.
    check_cuda(cudaStreamSynchronize(st.ctx.stream), "UhfCcsdCudaEngine::eval_triples(same-spin)");
    channel_guard.dismiss();
  };

  // Channel 0: aaa
  eval_same_spin_gpu(oa, va, eps_oa, eps_va, min_eva, d_eps_va.data(), st.d_t1a.data(),
                     st.d_t2aa.data(), st.d_fov_a.data(), st.d_goovv_aa.data(),
                     st.d_gooov_aa.data(), st.d_ba_ov.data(), st.d_ba_vv.data(), d_e_occ_a.data(),
                     0, w_occ_a, d_bt1a.data(), d_bt2aa.data(), d_beoa.data(), d_beva.data(),
                     d_bfov_a.data(), d_bgoovv_aa.data(), d_bgooov_aa.data(), d_bba_ov.data(),
                     d_bba_vv.data());

  // Channel 3: bbb
  eval_same_spin_gpu(ob, vb, eps_ob, eps_vb, min_evb, d_eps_vb.data(), st.d_t1b.data(),
                     st.d_t2bb.data(), st.d_fov_b.data(), st.d_goovv_bb.data(),
                     st.d_gooov_bb.data(), st.d_bb_ov.data(), st.d_bb_vv.data(), d_e_occ_b.data(),
                     3, w_occ_b, d_bt1b.data(), d_bt2bb.data(), d_beob.data(), d_bevb.data(),
                     d_bfov_b.data(), d_bgoovv_bb.data(), d_bgooov_bb.data(), d_bbb_ov.data(),
                     d_bbb_vv.data());

  // Mixed-spin channels: 1 (aab) and 2 (abb via spin-flip).
  auto eval_mixed_gpu = [&](std::size_t omaj, std::size_t omin, std::size_t vmaj, std::size_t vmin,
                            std::span<const double> eps_omaj, std::span<const double> eps_omin,
                            std::span<const double> eps_vmaj, std::span<const double> eps_vmin,
                            double min_evmaj, double min_evmin, const double* d_eps_vmaj,
                            const double* d_eps_vmin, const double* d_t1_maj,
                            const double* d_t1_min, const double* d_fov_maj,
                            const double* d_fov_min, const double* d_t2_mm,
                            std::span<const double> t2_mn_host, const double* d_t2_mn,
                            const double* d_goovv_mm, const double* d_goovv_mn,
                            const double* d_gooov_mm, const double* d_gooov_mn,
                            const double* d_gooov_nm, const double* d_b_ov_maj,
                            const double* d_b_vv_maj, const double* d_b_ov_min,
                            const double* d_b_vv_min, double* d_e_occ_maj, double* d_e_occ_min,
                            std::size_t sec_idx, std::span<const double> w_maj,
                            std::span<const double> w_min, double* d_bt1_maj, double* d_bt1_min,
                            double* d_bfov_maj, double* d_bfov_min, double* d_beo_maj,
                            double* d_beo_min, double* d_bev_maj, double* d_bev_min,
                            double* d_bt2_mm, double* d_bt2_mn, double* d_bgoovv_mm,
                            double* d_bgoovv_mn, double* d_bgooov_mm, double* d_bgooov_mn,
                            double* d_bgooov_nm, double* d_bar_b_ov_maj, double* d_bar_b_vv_maj,
                            double* d_bar_b_ov_min, double* d_bar_b_vv_min) {
    if (omaj < 2 || omin < 1 || vmaj < 2 || vmin < 1) return;
    const std::size_t vmm = vmaj * vmaj, vmn = vmaj * vmin;
    const std::size_t vmmm = vmm * vmaj, vmn_n = vmin * vmn, vnm_m = vmaj * vmin * vmaj;
    const std::size_t om_vm = omaj * vmaj, om_vn = omaj * vmin, on_vm = omin * vmaj;

    std::vector<double> eo_sum_h, w_h;
    for (std::size_t i = 0; i < omaj; ++i)
      for (std::size_t j = i + 1; j < omaj; ++j)
        for (std::size_t k = 0; k < omin; ++k) {
          const double es = eps_omaj[i] + eps_omaj[j] + eps_omin[k];
          check_denom_3d_fast(es, eps_vmaj, eps_vmaj, eps_vmin, min_evmaj, min_evmaj, min_evmin,
                              "singular or non-finite mixed-spin triples energy denominator");
          eo_sum_h.push_back(es);
          if (do_rev) {
            w_h.push_back(
                (w_maj.empty() || w_min.empty()) ? 1.0 : ((w_maj[i] + w_maj[j] + w_min[k]) / 3.0));
          }
        }
    sector_triples_out[sec_idx] = static_cast<double>(eo_sum_h.size());
    std::vector<double> t2_mn_by_k(omin * omaj * vmn, 0.0);
    for (std::size_t i = 0; i < omaj; ++i)
      for (std::size_t k = 0; k < omin; ++k)
        std::copy_n(t2_mn_host.data() + (i * omin + k) * vmn, vmn,
                    t2_mn_by_k.data() + (k * omaj + i) * vmn);

    CcDeviceBuffer<double> d_eo_sum, d_w, d_t2_mn_by_k, d_bt2_mn_by_k;
    CcDeviceBuffer<double> d_gaa_cache, d_gab_cache, d_gba_cache;
    CcDeviceBuffer<double> d_bgaa_cache, d_bgab_cache, d_bgba_cache;
    CcDeviceBuffer<double> d_gaa_i, d_gab_i, d_gaa_j, d_gab_j, d_gba_k;
    CcDeviceBuffer<double> d_bgaa_i, d_bgab_i, d_bgaa_j, d_bgab_j;
    StreamSyncOnUnwind channel_guard(st.ctx.stream);
    d_eo_sum = upload_span(eo_sum_h, st.ctx.stream);
    if (do_rev) d_w = upload_span(w_h, st.ctx.stream);
    d_t2_mn_by_k = upload_span(t2_mn_by_k, st.ctx.stream);
    if (do_rev) d_bt2_mn_by_k = make_zero_buf(omin * omaj * vmn, st.ctx.stream);

    std::size_t arena_sz = aab_aot::uhf_triple_aab_primal_arena_elements(omaj, omin, vmaj, vmin);
    if (do_rev) {
      arena_sz =
          std::max(arena_sz, aab_aot::uhf_triple_aab_vjp_arena_elements(omaj, omin, vmaj, vmin));
    }
    st.d_arena.ensure_capacity(arena_sz);
    const std::size_t p_work =
        aab_aot::uhf_triple_aab_primal_contraction_work(omaj, omin, vmaj, vmin);
    const std::size_t v_work =
        do_rev ? aab_aot::uhf_triple_aab_vjp_contraction_work(omaj, omin, vmaj, vmin) : 0;

    // Dynamic memory-budgeted (V, bar_V) slab cache for mixed-spin triples (aab/abb).
    // Prioritize innermost k-loop slabs (gba_k) first, then highest-index majority orbitals
    // [maj_cache_start, omaj) for j-loop reuse. RAII frees all cache buffers on channel exit.
    const std::size_t k_slot_bytes = vnm_m * sizeof(double) * (do_rev ? 2ULL : 1ULL);
    const std::size_t maj_slot_bytes = (vmmm + vmn_n) * sizeof(double) * (do_rev ? 2ULL : 1ULL);
    const std::size_t full_mix_bytes = omaj * maj_slot_bytes + omin * k_slot_bytes;
    const std::size_t k_fb_bytes = vnm_m * sizeof(double);
    const std::size_t maj_fb_bytes =
        2ULL * (vmmm + vmn_n) * sizeof(double) * (do_rev ? 2ULL : 1ULL);
    const std::size_t mix_extra_bytes =
        (arena_sz + (do_rev ? 2ULL : 1ULL) * omin * omaj * vmn) * sizeof(double);
    const std::size_t mix_cap_bytes = compute_triples_cache_cap(mix_extra_bytes);

    std::size_t k_cache_slots = 0;
    std::size_t maj_cache_slots = 0;
    if (full_mix_bytes <= mix_cap_bytes) {
      k_cache_slots = omin;
      maj_cache_slots = omaj;
    } else if (k_slot_bytes > 0 && omin * k_slot_bytes + maj_fb_bytes <= mix_cap_bytes) {
      k_cache_slots = omin;
      const std::size_t rem_bytes = mix_cap_bytes - omin * k_slot_bytes - maj_fb_bytes;
      if (maj_slot_bytes > 0) {
        maj_cache_slots = std::min<std::size_t>(omaj, rem_bytes / maj_slot_bytes);
      }
    } else if (k_slot_bytes > 0 && mix_cap_bytes > k_fb_bytes + maj_fb_bytes) {
      const std::size_t rem_bytes = mix_cap_bytes - k_fb_bytes - maj_fb_bytes;
      k_cache_slots = std::min<std::size_t>(omin, rem_bytes / k_slot_bytes);
    }
    const bool need_k_fb = (k_cache_slots < omin);
    const bool need_maj_fb = (maj_cache_slots < omaj);
    const std::size_t maj_cache_start = omaj - maj_cache_slots;

    d_gaa_cache = CcDeviceBuffer<double>(maj_cache_slots * vmmm);
    d_gab_cache = CcDeviceBuffer<double>(maj_cache_slots * vmn_n);
    d_gba_cache = CcDeviceBuffer<double>(k_cache_slots * vnm_m);
    d_bgaa_cache =
        CcDeviceBuffer<double>((maj_cache_slots > 0 && do_rev) ? maj_cache_slots * vmmm : 0);
    d_bgab_cache =
        CcDeviceBuffer<double>((maj_cache_slots > 0 && do_rev) ? maj_cache_slots * vmn_n : 0);
    d_bgba_cache =
        CcDeviceBuffer<double>((k_cache_slots > 0 && do_rev) ? k_cache_slots * vnm_m : 0);

    d_gaa_i = CcDeviceBuffer<double>(need_maj_fb ? vmmm : 0);
    d_gab_i = CcDeviceBuffer<double>(need_maj_fb ? vmn_n : 0);
    d_gaa_j = CcDeviceBuffer<double>(need_maj_fb ? vmmm : 0);
    d_gab_j = CcDeviceBuffer<double>(need_maj_fb ? vmn_n : 0);
    d_gba_k = CcDeviceBuffer<double>(need_k_fb ? vnm_m : 0);
    d_bgaa_i = CcDeviceBuffer<double>((need_maj_fb && do_rev) ? vmmm : 0);
    d_bgab_i = CcDeviceBuffer<double>((need_maj_fb && do_rev) ? vmn_n : 0);
    d_bgaa_j = CcDeviceBuffer<double>((need_maj_fb && do_rev) ? vmmm : 0);
    d_bgab_j = CcDeviceBuffer<double>((need_maj_fb && do_rev) ? vmn_n : 0);

    if (maj_cache_slots > 0) {
      for (std::size_t m = maj_cache_start; m < omaj; ++m) {
        const std::size_t slot = m - maj_cache_start;
        build_govvv_slab_gpu(omaj, vmaj, vmaj, m, true, d_b_ov_maj, d_b_vv_maj,
                             d_gaa_cache.data() + slot * vmmm);
        build_govvv_slab_gpu(omaj, vmaj, vmin, m, false, d_b_ov_maj, d_b_vv_min,
                             d_gab_cache.data() + slot * vmn_n);
      }
      if (do_rev) {
        check_cuda(cudaMemsetAsync(d_bgaa_cache.data(), 0, maj_cache_slots * vmmm * sizeof(double),
                                   st.ctx.stream),
                   "zero d_bgaa_cache");
        check_cuda(cudaMemsetAsync(d_bgab_cache.data(), 0, maj_cache_slots * vmn_n * sizeof(double),
                                   st.ctx.stream),
                   "zero d_bgab_cache");
      }
    }
    if (k_cache_slots > 0) {
      for (std::size_t k = 0; k < k_cache_slots; ++k) {
        build_govvv_slab_gpu(omin, vmin, vmaj, k, false, d_b_ov_min, d_b_vv_maj,
                             d_gba_cache.data() + k * vnm_m);
      }
      if (do_rev) {
        check_cuda(cudaMemsetAsync(d_bgba_cache.data(), 0, k_cache_slots * vnm_m * sizeof(double),
                                   st.ctx.stream),
                   "zero d_bgba_cache");
      }
    }

    // Batched abcijk tiling for UHF mixed-spin (aab/abb) triples via triples_dgemm_dispatch
    // exploiting exact a<->b antisymmetry (5 O(V^4) GEMMs instead of 8 = -37.5% FLOPs).
    std::size_t B_k_mix = 0;
    if (st.batched_triples_enabled && k_cache_slots == omin && omin >= 2 && vmaj >= 2 &&
        vmin >= 1) {
      constexpr std::size_t kHardVramCap = 40000ULL * (1ULL << 20);
      constexpr std::size_t kSafety = 2560ULL << 20;
      std::size_t free_b = 0, total_b = 0;
      if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        const std::size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
        std::size_t avail =
            (used_b + kSafety < kHardVramCap) ? (kHardVramCap - used_b - kSafety) : 0;
        avail = std::min(avail, (free_b * 3) / 4);
        if (st.device_memory_budget_bytes > 0) {
          const std::size_t owned = st.resident_integral_bytes() + rev_accum_bytes +
                                    (do_rev ? 2ULL : 1ULL) * vmax * vmax * vmax * sizeof(double) +
                                    mix_extra_bytes + maj_cache_slots * maj_slot_bytes +
                                    k_cache_slots * k_slot_bytes + (need_maj_fb ? maj_fb_bytes : 0);
          avail = std::min(avail, (st.device_memory_budget_bytes > owned)
                                      ? (st.device_memory_budget_bytes - owned)
                                      : 0);
        }
        const std::size_t cube = vmaj * vmn;
        const std::size_t per_b =
            (3ULL * cube + 4 * vmn + 4 * std::max(om_vn, on_vm)) * sizeof(double);
        const std::size_t cand_b =
            std::min<std::size_t>(std::min<std::size_t>(omin, 8), avail / per_b);
        if (cand_b >= 2) B_k_mix = cand_b;
      }
    }

    if (B_k_mix >= 2) {
      constexpr unsigned int kThreads = 256;
      const std::size_t cube = vmaj * vmn;
      const std::size_t n_blk_mix = (cube + kThreads - 1) / kThreads;
      CcDeviceBuffer<double> d_w_b(B_k_mix * cube);
      CcDeviceBuffer<double> d_tmp_b(B_k_mix * cube);
      CcDeviceBuffer<double> d_barw_b(do_rev ? B_k_mix * cube : 0);
      CcDeviceBuffer<double> d_blk_e(do_energy ? B_k_mix * n_blk_mix : 0);
      CcDeviceBuffer<double> d_blk_bd(do_rev ? B_k_mix * n_blk_mix : 0);
      CcDeviceBuffer<double> d_t2_pack(B_k_mix * vmn);
      CcDeviceBuffer<double> d_go_pack(B_k_mix * std::max(om_vn, on_vm));
      CcDeviceBuffer<double> d_bt2_pack(do_rev ? B_k_mix * vmn : 0);
      CcDeviceBuffer<double> d_bgo_pack(do_rev ? B_k_mix * std::max(om_vn, on_vm) : 0);
      StreamSyncOnUnwind mix_batch_guard(st.ctx.stream);
      cublasHandle_t bh = st.ctx.blas_ctx.handle();
      std::size_t idx = 0;

      for (std::size_t i = 0; i < omaj; ++i) {
        const bool i_cached = (i >= maj_cache_start);
        const std::size_t i_slot = i_cached ? (i - maj_cache_start) : 0;
        const double* gaa_i_p = i_cached ? (d_gaa_cache.data() + i_slot * vmmm) : d_gaa_i.data();
        const double* gab_i_p = i_cached ? (d_gab_cache.data() + i_slot * vmn_n) : d_gab_i.data();
        double* bgaa_i_p =
            do_rev ? (i_cached ? (d_bgaa_cache.data() + i_slot * vmmm) : d_bgaa_i.data()) : nullptr;
        double* bgab_i_p =
            do_rev ? (i_cached ? (d_bgab_cache.data() + i_slot * vmn_n) : d_bgab_i.data())
                   : nullptr;
        if (!i_cached) {
          build_govvv_slab_gpu(omaj, vmaj, vmaj, i, true, d_b_ov_maj, d_b_vv_maj, d_gaa_i.data());
          build_govvv_slab_gpu(omaj, vmaj, vmin, i, false, d_b_ov_maj, d_b_vv_min, d_gab_i.data());
          if (do_rev) {
            check_cuda(cudaMemsetAsync(d_bgaa_i.data(), 0, vmmm * sizeof(double), st.ctx.stream),
                       "zero d_bgaa_i");
            check_cuda(cudaMemsetAsync(d_bgab_i.data(), 0, vmn_n * sizeof(double), st.ctx.stream),
                       "zero d_bgab_i");
          }
        }
        for (std::size_t j = i + 1; j < omaj; ++j) {
          const bool j_cached = (j >= maj_cache_start);
          const std::size_t j_slot = j_cached ? (j - maj_cache_start) : 0;
          const double* gaa_j_p = j_cached ? (d_gaa_cache.data() + j_slot * vmmm) : d_gaa_j.data();
          const double* gab_j_p = j_cached ? (d_gab_cache.data() + j_slot * vmn_n) : d_gab_j.data();
          double* bgaa_j_p =
              do_rev ? (j_cached ? (d_bgaa_cache.data() + j_slot * vmmm) : d_bgaa_j.data())
                     : nullptr;
          double* bgab_j_p =
              do_rev ? (j_cached ? (d_bgab_cache.data() + j_slot * vmn_n) : d_bgab_j.data())
                     : nullptr;
          if (!j_cached) {
            build_govvv_slab_gpu(omaj, vmaj, vmaj, j, true, d_b_ov_maj, d_b_vv_maj, d_gaa_j.data());
            build_govvv_slab_gpu(omaj, vmaj, vmin, j, false, d_b_ov_maj, d_b_vv_min,
                                 d_gab_j.data());
            if (do_rev) {
              check_cuda(cudaMemsetAsync(d_bgaa_j.data(), 0, vmmm * sizeof(double), st.ctx.stream),
                         "zero d_bgaa_j");
              check_cuda(cudaMemsetAsync(d_bgab_j.data(), 0, vmn_n * sizeof(double), st.ctx.stream),
                         "zero d_bgab_j");
            }
          }
          const double* const t2aa_i_p = d_t2_mm + i * omaj * vmm;
          const double* const t2aa_j_p = d_t2_mm + j * omaj * vmm;
          const double* const t2ab_i_p = d_t2_mn + i * omin * vmn;
          const double* const t2ab_j_p = d_t2_mn + j * omin * vmn;
          double* const bt2aa_i_p = do_rev ? (d_bt2_mm + i * omaj * vmm) : nullptr;
          double* const bt2aa_j_p = do_rev ? (d_bt2_mm + j * omaj * vmm) : nullptr;
          double* const bt2ab_i_p = do_rev ? (d_bt2_mn + i * omin * vmn) : nullptr;
          double* const bt2ab_j_p = do_rev ? (d_bt2_mn + j * omin * vmn) : nullptr;

          for (std::size_t k0 = 0; k0 < omin; k0 += B_k_mix) {
            const std::size_t B = std::min(B_k_mix, omin - k0);
            const unsigned int blk_cube =
                static_cast<unsigned int>((B * cube + kThreads - 1) / kThreads);
            const unsigned int blk_vmn =
                static_cast<unsigned int>((B * vmn + kThreads - 1) / kThreads);
            const unsigned int blk_omvn =
                static_cast<unsigned int>((B * om_vn + kThreads - 1) / kThreads);
            const unsigned int blk_onvm =
                static_cast<unsigned int>((B * on_vm + kThreads - 1) / kThreads);

            // --- 5 O(V^4) forward GEMMs -> d_w_b[B, va, va, vb] ---
            // T1: -asym(t2ab_jk[B*va, vb] * govvv_ab_i[vb, va*vb])
            triples_dgemm_dispatch(bh, false, false, B * vmaj, vmn, vmin, 1.0,
                                   d_t2_mn + (j * omin + k0) * vmn, vmin, gab_i_p, vmn, 0.0,
                                   d_tmp_b.data(), vmn, "uhf_tri_aab_b fwd T1");
            k_uhf_tri_aab_accum_w<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_w_b.data(), B, vmaj, vmin, -1.0, /*mode=*/0, /*overwrite=*/true);
            // T2: +asym(t2ab_ik[B*va, vb] * govvv_ab_j[vb, va*vb])
            triples_dgemm_dispatch(bh, false, false, B * vmaj, vmn, vmin, 1.0,
                                   d_t2_mn + (i * omin + k0) * vmn, vmin, gab_j_p, vmn, 0.0,
                                   d_tmp_b.data(), vmn, "uhf_tri_aab_b fwd T2");
            k_uhf_tri_aab_accum_w<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_w_b.data(), B, vmaj, vmin, 1.0, /*mode=*/0, false);
            // T3: -t2ab_jk^T[B*vb, va] * govvv_aa_i[va, va*va] (mode 1: [c,b,a]->[a,b,c])
            k_uhf_tri_pack_k_rows<<<blk_vmn, kThreads, 0, st.ctx.stream>>>(
                d_t2_mn + (j * omin + k0) * vmn, vmn, d_t2_pack.data(), B, vmaj, vmin, true);
            triples_dgemm_dispatch(bh, false, false, B * vmin, vmm, vmaj, 1.0, d_t2_pack.data(),
                                   vmaj, gaa_i_p, vmm, 0.0, d_tmp_b.data(), vmm,
                                   "uhf_tri_aab_b fwd T3");
            k_uhf_tri_aab_accum_w<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_w_b.data(), B, vmaj, vmin, -1.0, /*mode=*/1, false);
            // T4: +t2ab_ik^T[B*vb, va] * govvv_aa_j[va, va*va] (mode 1)
            k_uhf_tri_pack_k_rows<<<blk_vmn, kThreads, 0, st.ctx.stream>>>(
                d_t2_mn + (i * omin + k0) * vmn, vmn, d_t2_pack.data(), B, vmaj, vmin, true);
            triples_dgemm_dispatch(bh, false, false, B * vmin, vmm, vmaj, 1.0, d_t2_pack.data(),
                                   vmaj, gaa_j_p, vmm, 0.0, d_tmp_b.data(), vmm,
                                   "uhf_tri_aab_b fwd T4");
            k_uhf_tri_aab_accum_w<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_w_b.data(), B, vmaj, vmin, 1.0, /*mode=*/1, false);
            // T5: +asym(batched(t2aa_ij[va, va] * govvv_ba_k[va, vb*va])) (mode 2:
            // [a,c,b]->[a,b,c])
            triples_dgemm_batched_dispatch(
                bh, false, false, vmaj, vmn, vmaj, 1.0, d_t2_mm + (i * omaj + j) * vmm, vmaj, 0,
                d_gba_cache.data() + k0 * vnm_m, vmn, static_cast<long long>(vnm_m), 0.0,
                d_tmp_b.data(), vmn, static_cast<long long>(cube), B, "uhf_tri_aab_b fwd T5");
            k_uhf_tri_aab_accum_w<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_w_b.data(), B, vmaj, vmin, 1.0, /*mode=*/2, false);

            // --- 5 O(O V^3) forward W_m GEMMs -> d_w_b ---
            // M1: +asym(gooov_ba_kj^T[B*va, omin] * t2ab_i[omin, va*vb])
            k_uhf_tri_pack_k_rows<<<blk_onvm, kThreads, 0, st.ctx.stream>>>(
                d_gooov_nm + (k0 * omaj + j) * on_vm, omaj * on_vm, d_go_pack.data(), B, omin, vmaj,
                true);
            triples_dgemm_dispatch(bh, false, false, B * vmaj, vmn, omin, 1.0, d_go_pack.data(),
                                   omin, t2ab_i_p, vmn, 0.0, d_tmp_b.data(), vmn,
                                   "uhf_tri_aab_b fwd M1");
            k_uhf_tri_aab_accum_w<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_w_b.data(), B, vmaj, vmin, 1.0, /*mode=*/0, false);
            // M2: -asym(gooov_ba_ki^T[B*va, omin] * t2ab_j[omin, va*vb])
            k_uhf_tri_pack_k_rows<<<blk_onvm, kThreads, 0, st.ctx.stream>>>(
                d_gooov_nm + (k0 * omaj + i) * on_vm, omaj * on_vm, d_go_pack.data(), B, omin, vmaj,
                true);
            triples_dgemm_dispatch(bh, false, false, B * vmaj, vmn, omin, 1.0, d_go_pack.data(),
                                   omin, t2ab_j_p, vmn, 0.0, d_tmp_b.data(), vmn,
                                   "uhf_tri_aab_b fwd M2");
            k_uhf_tri_aab_accum_w<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_w_b.data(), B, vmaj, vmin, -1.0, /*mode=*/0, false);
            // M3: +asym(batched(gooov_aa_ij^T[va, omaj] * t2ab_k[omaj, va*vb]))
            triples_dgemm_batched_dispatch(
                bh, true, false, vmaj, vmn, omaj, 1.0, d_gooov_mm + (i * omaj + j) * om_vm, vmaj, 0,
                d_t2_mn_by_k.data() + k0 * omaj * vmn, vmn, static_cast<long long>(omaj * vmn), 0.0,
                d_tmp_b.data(), vmn, static_cast<long long>(cube), B, "uhf_tri_aab_b fwd M3");
            k_uhf_tri_aab_accum_w<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_w_b.data(), B, vmaj, vmin, 1.0, /*mode=*/0, false);
            // M4: -gooov_ab_jk^T[B*vb, omaj] * t2aa_i[omaj, va*va] (mode 3: [c,a,b]->[a,b,c])
            k_uhf_tri_pack_k_rows<<<blk_omvn, kThreads, 0, st.ctx.stream>>>(
                d_gooov_mn + (j * omin + k0) * om_vn, om_vn, d_go_pack.data(), B, omaj, vmin, true);
            triples_dgemm_dispatch(bh, false, false, B * vmin, vmm, omaj, 1.0, d_go_pack.data(),
                                   omaj, t2aa_i_p, vmm, 0.0, d_tmp_b.data(), vmm,
                                   "uhf_tri_aab_b fwd M4");
            k_uhf_tri_aab_accum_w<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_w_b.data(), B, vmaj, vmin, -1.0, /*mode=*/3, false);
            // M5: +gooov_ab_ik^T[B*vb, omaj] * t2aa_j[omaj, va*va] (mode 3)
            k_uhf_tri_pack_k_rows<<<blk_omvn, kThreads, 0, st.ctx.stream>>>(
                d_gooov_mn + (i * omin + k0) * om_vn, om_vn, d_go_pack.data(), B, omaj, vmin, true);
            triples_dgemm_dispatch(bh, false, false, B * vmin, vmm, omaj, 1.0, d_go_pack.data(),
                                   omaj, t2aa_j_p, vmm, 0.0, d_tmp_b.data(), vmm,
                                   "uhf_tri_aab_b fwd M5");
            k_uhf_tri_aab_accum_w<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                d_tmp_b.data(), d_w_b.data(), B, vmaj, vmin, 1.0, /*mode=*/3, false);

            // --- Fused energy + VJP kernel ---
            const dim3 grid_e(static_cast<unsigned int>(n_blk_mix), static_cast<unsigned int>(B));
            k_uhf_tri_aab_energy_vjp_batch<<<grid_e, kThreads, 0, st.ctx.stream>>>(
                d_w_b.data(), d_eps_vmaj, d_eps_vmin, d_eo_sum.data() + idx,
                do_rev ? (d_w.data() + idx) : nullptr, d_t1_maj + i * vmaj, d_t1_maj + j * vmaj,
                d_t1_min + k0 * vmin, d_fov_maj + i * vmaj, d_fov_maj + j * vmaj,
                d_fov_min + k0 * vmin, d_goovv_mm + (i * omaj + j) * vmm,
                d_goovv_mn + (i * omin + k0) * vmn, d_goovv_mn + (j * omin + k0) * vmn,
                d_t2_mm + (i * omaj + j) * vmm, d_t2_mn + (i * omin + k0) * vmn,
                d_t2_mn + (j * omin + k0) * vmn, B, vmaj, vmin, do_energy, do_rev,
                do_energy ? d_blk_e.data() : nullptr, do_rev ? d_blk_bd.data() : nullptr,
                do_rev ? d_barw_b.data() : nullptr, d_bev_maj, d_bev_min,
                do_rev ? (d_bt1_maj + i * vmaj) : nullptr,
                do_rev ? (d_bt1_maj + j * vmaj) : nullptr,
                do_rev ? (d_bt1_min + k0 * vmin) : nullptr,
                do_rev ? (d_bfov_maj + i * vmaj) : nullptr,
                do_rev ? (d_bfov_maj + j * vmaj) : nullptr,
                do_rev ? (d_bfov_min + k0 * vmin) : nullptr,
                do_rev ? (d_bgoovv_mm + (i * omaj + j) * vmm) : nullptr,
                do_rev ? (d_bgoovv_mn + (i * omin + k0) * vmn) : nullptr,
                do_rev ? (d_bgoovv_mn + (j * omin + k0) * vmn) : nullptr,
                do_rev ? (d_bt2_mm + (i * omaj + j) * vmm) : nullptr,
                do_rev ? (d_bt2_mn + (i * omin + k0) * vmn) : nullptr,
                do_rev ? (d_bt2_mn + (j * omin + k0) * vmn) : nullptr);
            k_det_reduce_uhf_tri_aab_e_batch<<<1, 1, 0, st.ctx.stream>>>(
                do_energy ? d_blk_e.data() : nullptr, do_rev ? d_blk_bd.data() : nullptr, n_blk_mix,
                B, i, j, k0, do_energy, do_rev, d_sec_e.data() + sec_idx, d_e_occ_maj, d_e_occ_min,
                d_beo_maj, d_beo_min);

            if (do_rev) {
              // d_tmp_b = bar_W_asym[bk,a,b,c] = bar_W[bk,a,b,c] - bar_W[bk,b,a,c] (exact for all
              // inputs).
              k_uhf_tri_aab_gather_barw<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                  d_barw_b.data(), d_tmp_b.data(), B, vmaj, vmin, 1.0, /*mode=*/0);
              // Rev T1 (-bar_W_asym):
              triples_dgemm_dispatch(bh, false, true, B * vmaj, vmin, vmn, -1.0, d_tmp_b.data(),
                                     vmn, gab_i_p, vmn, 1.0, d_bt2_mn + (j * omin + k0) * vmn, vmin,
                                     "uhf_tri_aab_b rev T1 bt2ab_jk");
              triples_dgemm_dispatch(bh, true, false, vmin, vmn, B * vmaj, -1.0,
                                     d_t2_mn + (j * omin + k0) * vmn, vmin, d_tmp_b.data(), vmn,
                                     1.0, bgab_i_p, vmn, "uhf_tri_aab_b rev T1 bgab_i");
              // Rev T2 (+bar_W_asym):
              triples_dgemm_dispatch(bh, false, true, B * vmaj, vmin, vmn, 1.0, d_tmp_b.data(), vmn,
                                     gab_j_p, vmn, 1.0, d_bt2_mn + (i * omin + k0) * vmn, vmin,
                                     "uhf_tri_aab_b rev T2 bt2ab_ik");
              triples_dgemm_dispatch(bh, true, false, vmin, vmn, B * vmaj, 1.0,
                                     d_t2_mn + (i * omin + k0) * vmn, vmin, d_tmp_b.data(), vmn,
                                     1.0, bgab_j_p, vmn, "uhf_tri_aab_b rev T2 bgab_j");
              // Rev M1 (+bar_W_asym):
              k_uhf_tri_pack_k_rows<<<blk_onvm, kThreads, 0, st.ctx.stream>>>(
                  d_gooov_nm + (k0 * omaj + j) * on_vm, omaj * on_vm, d_go_pack.data(), B, omin,
                  vmaj, true);
              triples_dgemm_dispatch(bh, true, false, omin, vmn, B * vmaj, 1.0, d_go_pack.data(),
                                     omin, d_tmp_b.data(), vmn, 1.0, bt2ab_i_p, vmn,
                                     "uhf_tri_aab_b rev M1 bt2ab_i");
              triples_dgemm_dispatch(bh, false, true, B * vmaj, omin, vmn, 1.0, d_tmp_b.data(), vmn,
                                     t2ab_i_p, vmn, 0.0, d_bgo_pack.data(), omin,
                                     "uhf_tri_aab_b rev M1 bgo_ba_kj");
              k_uhf_tri_unpack_k_rows_add<<<blk_onvm, kThreads, 0, st.ctx.stream>>>(
                  d_bgo_pack.data(), d_bgooov_nm + (k0 * omaj + j) * on_vm, omaj * on_vm, B, omin,
                  vmaj, true);
              // Rev M2 (-bar_W_asym):
              k_uhf_tri_pack_k_rows<<<blk_onvm, kThreads, 0, st.ctx.stream>>>(
                  d_gooov_nm + (k0 * omaj + i) * on_vm, omaj * on_vm, d_go_pack.data(), B, omin,
                  vmaj, true);
              triples_dgemm_dispatch(bh, true, false, omin, vmn, B * vmaj, -1.0, d_go_pack.data(),
                                     omin, d_tmp_b.data(), vmn, 1.0, bt2ab_j_p, vmn,
                                     "uhf_tri_aab_b rev M2 bt2ab_j");
              triples_dgemm_dispatch(bh, false, true, B * vmaj, omin, vmn, -1.0, d_tmp_b.data(),
                                     vmn, t2ab_j_p, vmn, 0.0, d_bgo_pack.data(), omin,
                                     "uhf_tri_aab_b rev M2 bgo_ba_ki");
              k_uhf_tri_unpack_k_rows_add<<<blk_onvm, kThreads, 0, st.ctx.stream>>>(
                  d_bgo_pack.data(), d_bgooov_nm + (k0 * omaj + i) * on_vm, omaj * on_vm, B, omin,
                  vmaj, true);
              // Rev M3 (+bar_W_asym):
              triples_dgemm_batched_dispatch(
                  bh, false, false, omaj, vmn, vmaj, 1.0, d_gooov_mm + (i * omaj + j) * om_vm, vmaj,
                  0, d_tmp_b.data(), vmn, static_cast<long long>(cube), 1.0,
                  d_bt2_mn_by_k.data() + k0 * omaj * vmn, vmn, static_cast<long long>(omaj * vmn),
                  B, "uhf_tri_aab_b rev M3 bt2ab_k");
              for (std::size_t bk = 0; bk < B; ++bk) {
                triples_dgemm_dispatch(bh, false, true, omaj, vmaj, vmn, 1.0,
                                       d_t2_mn_by_k.data() + (k0 + bk) * omaj * vmn, vmn,
                                       d_tmp_b.data() + bk * cube, vmn, 1.0,
                                       d_bgooov_mm + (i * omaj + j) * om_vm, vmaj,
                                       "uhf_tri_aab_b rev M3 bgo_aa_ij");
              }
              // Rev T3 & T4 (mode 1: d_tmp_b[bk, c, b, a] = bar_W[bk, a, b, c]):
              k_uhf_tri_aab_gather_barw<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                  d_barw_b.data(), d_tmp_b.data(), B, vmaj, vmin, 1.0, /*mode=*/1);
              k_uhf_tri_pack_k_rows<<<blk_vmn, kThreads, 0, st.ctx.stream>>>(
                  d_t2_mn + (j * omin + k0) * vmn, vmn, d_t2_pack.data(), B, vmaj, vmin, true);
              triples_dgemm_dispatch(bh, false, true, B * vmin, vmaj, vmm, -1.0, d_tmp_b.data(),
                                     vmm, gaa_i_p, vmm, 0.0, d_bt2_pack.data(), vmaj,
                                     "uhf_tri_aab_b rev T3 bt2ab_jk");
              k_uhf_tri_unpack_k_rows_add<<<blk_vmn, kThreads, 0, st.ctx.stream>>>(
                  d_bt2_pack.data(), d_bt2_mn + (j * omin + k0) * vmn, vmn, B, vmaj, vmin, true);
              triples_dgemm_dispatch(bh, true, false, vmaj, vmm, B * vmin, -1.0, d_t2_pack.data(),
                                     vmaj, d_tmp_b.data(), vmm, 1.0, bgaa_i_p, vmm,
                                     "uhf_tri_aab_b rev T3 bgaa_i");
              k_uhf_tri_pack_k_rows<<<blk_vmn, kThreads, 0, st.ctx.stream>>>(
                  d_t2_mn + (i * omin + k0) * vmn, vmn, d_t2_pack.data(), B, vmaj, vmin, true);
              triples_dgemm_dispatch(bh, false, true, B * vmin, vmaj, vmm, 1.0, d_tmp_b.data(), vmm,
                                     gaa_j_p, vmm, 0.0, d_bt2_pack.data(), vmaj,
                                     "uhf_tri_aab_b rev T4 bt2ab_ik");
              k_uhf_tri_unpack_k_rows_add<<<blk_vmn, kThreads, 0, st.ctx.stream>>>(
                  d_bt2_pack.data(), d_bt2_mn + (i * omin + k0) * vmn, vmn, B, vmaj, vmin, true);
              triples_dgemm_dispatch(bh, true, false, vmaj, vmm, B * vmin, 1.0, d_t2_pack.data(),
                                     vmaj, d_tmp_b.data(), vmm, 1.0, bgaa_j_p, vmm,
                                     "uhf_tri_aab_b rev T4 bgaa_j");
              // Rev T5 (mode 2: d_tmp_b[bk, a, c, b] = bar_W[bk, a, b, c] - bar_W[bk, b, a, c]):
              k_uhf_tri_aab_gather_barw<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                  d_barw_b.data(), d_tmp_b.data(), B, vmaj, vmin, 1.0, /*mode=*/2);
              triples_dgemm_batched_dispatch(
                  bh, true, false, vmaj, vmn, vmaj, 1.0, d_t2_mm + (i * omaj + j) * vmm, vmaj, 0,
                  d_tmp_b.data(), vmn, static_cast<long long>(cube), 1.0,
                  d_bgba_cache.data() + k0 * vnm_m, vmn, static_cast<long long>(vnm_m), B,
                  "uhf_tri_aab_b rev T5 bgba_k");
              for (std::size_t bk = 0; bk < B; ++bk) {
                triples_dgemm_dispatch(
                    bh, false, true, vmaj, vmaj, vmn, 1.0, d_tmp_b.data() + bk * cube, vmn,
                    d_gba_cache.data() + (k0 + bk) * vnm_m, vmn, 1.0,
                    d_bt2_mm + (i * omaj + j) * vmm, vmaj, "uhf_tri_aab_b rev T5 bt2aa_ij");
              }
              // Rev M4 & M5 (mode 3: d_tmp_b[bk, c, a, b] = bar_W[bk, a, b, c]):
              k_uhf_tri_aab_gather_barw<<<blk_cube, kThreads, 0, st.ctx.stream>>>(
                  d_barw_b.data(), d_tmp_b.data(), B, vmaj, vmin, 1.0, /*mode=*/3);
              k_uhf_tri_pack_k_rows<<<blk_omvn, kThreads, 0, st.ctx.stream>>>(
                  d_gooov_mn + (j * omin + k0) * om_vn, om_vn, d_go_pack.data(), B, omaj, vmin,
                  true);
              triples_dgemm_dispatch(bh, true, false, omaj, vmm, B * vmin, -1.0, d_go_pack.data(),
                                     omaj, d_tmp_b.data(), vmm, 1.0, bt2aa_i_p, vmm,
                                     "uhf_tri_aab_b rev M4 bt2aa_i");
              triples_dgemm_dispatch(bh, false, true, B * vmin, omaj, vmm, -1.0, d_tmp_b.data(),
                                     vmm, t2aa_i_p, vmm, 0.0, d_bgo_pack.data(), omaj,
                                     "uhf_tri_aab_b rev M4 bgo_ab_jk");
              k_uhf_tri_unpack_k_rows_add<<<blk_omvn, kThreads, 0, st.ctx.stream>>>(
                  d_bgo_pack.data(), d_bgooov_mn + (j * omin + k0) * om_vn, om_vn, B, omaj, vmin,
                  true);
              k_uhf_tri_pack_k_rows<<<blk_omvn, kThreads, 0, st.ctx.stream>>>(
                  d_gooov_mn + (i * omin + k0) * om_vn, om_vn, d_go_pack.data(), B, omaj, vmin,
                  true);
              triples_dgemm_dispatch(bh, true, false, omaj, vmm, B * vmin, 1.0, d_go_pack.data(),
                                     omaj, d_tmp_b.data(), vmm, 1.0, bt2aa_j_p, vmm,
                                     "uhf_tri_aab_b rev M5 bt2aa_j");
              triples_dgemm_dispatch(bh, false, true, B * vmin, omaj, vmm, 1.0, d_tmp_b.data(), vmm,
                                     t2aa_j_p, vmm, 0.0, d_bgo_pack.data(), omaj,
                                     "uhf_tri_aab_b rev M5 bgo_ab_ik");
              k_uhf_tri_unpack_k_rows_add<<<blk_omvn, kThreads, 0, st.ctx.stream>>>(
                  d_bgo_pack.data(), d_bgooov_mn + (i * omin + k0) * om_vn, om_vn, B, omaj, vmin,
                  true);
            }
            idx += B;
            work_acc += B * (do_rev ? v_work : p_work);
          }
          if (do_rev && !j_cached) {
            pullback_govvv_slab_gpu(omaj, vmaj, vmaj, j, true, d_bgaa_j.data(), d_b_ov_maj,
                                    d_b_vv_maj, d_bar_b_ov_maj, d_bar_b_vv_maj);
            pullback_govvv_slab_gpu(omaj, vmaj, vmin, j, false, d_bgab_j.data(), d_b_ov_maj,
                                    d_b_vv_min, d_bar_b_ov_maj, d_bar_b_vv_min);
          }
        }
        if (do_rev && !i_cached) {
          pullback_govvv_slab_gpu(omaj, vmaj, vmaj, i, true, d_bgaa_i.data(), d_b_ov_maj,
                                  d_b_vv_maj, d_bar_b_ov_maj, d_bar_b_vv_maj);
          pullback_govvv_slab_gpu(omaj, vmaj, vmin, i, false, d_bgab_i.data(), d_b_ov_maj,
                                  d_b_vv_min, d_bar_b_ov_maj, d_bar_b_vv_min);
        }
      }
      check_cuda(cudaStreamSynchronize(st.ctx.stream), "sync uhf_tri_aab_batched");
      mix_batch_guard.dismiss();
    } else {
      std::size_t idx = 0;
      for (std::size_t i = 0; i < omaj; ++i) {
        const bool i_cached = (i >= maj_cache_start);
        const std::size_t i_slot = i_cached ? (i - maj_cache_start) : 0;
        const double* gaa_i_p = i_cached ? (d_gaa_cache.data() + i_slot * vmmm) : d_gaa_i.data();
        const double* gab_i_p = i_cached ? (d_gab_cache.data() + i_slot * vmn_n) : d_gab_i.data();
        double* bgaa_i_p =
            do_rev ? (i_cached ? (d_bgaa_cache.data() + i_slot * vmmm) : d_bgaa_i.data()) : nullptr;
        double* bgab_i_p =
            do_rev ? (i_cached ? (d_bgab_cache.data() + i_slot * vmn_n) : d_bgab_i.data())
                   : nullptr;
        if (!i_cached) {
          build_govvv_slab_gpu(omaj, vmaj, vmaj, i, true, d_b_ov_maj, d_b_vv_maj, d_gaa_i.data());
          build_govvv_slab_gpu(omaj, vmaj, vmin, i, false, d_b_ov_maj, d_b_vv_min, d_gab_i.data());
          if (do_rev) {
            check_cuda(cudaMemsetAsync(d_bgaa_i.data(), 0, vmmm * sizeof(double), st.ctx.stream),
                       "zero d_bgaa_i");
            check_cuda(cudaMemsetAsync(d_bgab_i.data(), 0, vmn_n * sizeof(double), st.ctx.stream),
                       "zero d_bgab_i");
          }
        }
        for (std::size_t j = i + 1; j < omaj; ++j) {
          const bool j_cached = (j >= maj_cache_start);
          const std::size_t j_slot = j_cached ? (j - maj_cache_start) : 0;
          const double* gaa_j_p = j_cached ? (d_gaa_cache.data() + j_slot * vmmm) : d_gaa_j.data();
          const double* gab_j_p = j_cached ? (d_gab_cache.data() + j_slot * vmn_n) : d_gab_j.data();
          double* bgaa_j_p =
              do_rev ? (j_cached ? (d_bgaa_cache.data() + j_slot * vmmm) : d_bgaa_j.data())
                     : nullptr;
          double* bgab_j_p =
              do_rev ? (j_cached ? (d_bgab_cache.data() + j_slot * vmn_n) : d_bgab_j.data())
                     : nullptr;
          if (!j_cached) {
            build_govvv_slab_gpu(omaj, vmaj, vmaj, j, true, d_b_ov_maj, d_b_vv_maj, d_gaa_j.data());
            build_govvv_slab_gpu(omaj, vmaj, vmin, j, false, d_b_ov_maj, d_b_vv_min,
                                 d_gab_j.data());
            if (do_rev) {
              check_cuda(cudaMemsetAsync(d_bgaa_j.data(), 0, vmmm * sizeof(double), st.ctx.stream),
                         "zero d_bgaa_j");
              check_cuda(cudaMemsetAsync(d_bgab_j.data(), 0, vmn_n * sizeof(double), st.ctx.stream),
                         "zero d_bgab_j");
            }
          }
          for (std::size_t k = 0; k < omin; ++k) {
            const bool k_cached = (k < k_cache_slots);
            const double* gba_k_p = k_cached ? (d_gba_cache.data() + k * vnm_m) : d_gba_k.data();
            if (!k_cached) {
              build_govvv_slab_gpu(omin, vmin, vmaj, k, false, d_b_ov_min, d_b_vv_maj,
                                   d_gba_k.data());
            }
            aab_aot::uhf_triple_aab_primal_Inputs pin{};
            pin.e_o_sum = d_eo_sum.data() + idx;
            pin.eps_va = d_eps_vmaj;
            pin.eps_vb = d_eps_vmin;
            pin.fov_a_i = d_fov_maj + i * vmaj;
            pin.fov_a_j = d_fov_maj + j * vmaj;
            pin.fov_b_k = d_fov_min + k * vmin;
            pin.gooov_aa_ij = d_gooov_mm + (i * omaj + j) * om_vm;
            pin.gooov_ab_ik = d_gooov_mn + (i * omin + k) * om_vn;
            pin.gooov_ab_jk = d_gooov_mn + (j * omin + k) * om_vn;
            pin.gooov_ba_ki = d_gooov_nm + (k * omaj + i) * on_vm;
            pin.gooov_ba_kj = d_gooov_nm + (k * omaj + j) * on_vm;
            pin.goovv_aa_ij = d_goovv_mm + (i * omaj + j) * vmm;
            pin.goovv_ab_ik = d_goovv_mn + (i * omin + k) * vmn;
            pin.goovv_ab_jk = d_goovv_mn + (j * omin + k) * vmn;
            pin.govvv_aa_i = gaa_i_p;
            pin.govvv_aa_j = gaa_j_p;
            pin.govvv_ab_i = gab_i_p;
            pin.govvv_ab_j = gab_j_p;
            pin.govvv_ba_k = gba_k_p;
            pin.t1a_i = d_t1_maj + i * vmaj;
            pin.t1a_j = d_t1_maj + j * vmaj;
            pin.t1b_k = d_t1_min + k * vmin;
            pin.t2aa_i = d_t2_mm + i * omaj * vmm;
            pin.t2aa_ij = d_t2_mm + (i * omaj + j) * vmm;
            pin.t2aa_j = d_t2_mm + j * omaj * vmm;
            pin.t2ab_i = d_t2_mn + i * omin * vmn;
            pin.t2ab_ik = d_t2_mn + (i * omin + k) * vmn;
            pin.t2ab_j = d_t2_mn + j * omin * vmn;
            pin.t2ab_jk = d_t2_mn + (j * omin + k) * vmn;
            pin.t2ab_k = d_t2_mn_by_k.data() + k * omaj * vmn;

            if (do_energy && !do_rev) {
              const auto pout = aab_aot::run_uhf_triple_aab_primal_cuda(
                  omaj, omin, vmaj, vmin, pin, st.d_arena.data(), st.d_arena.size(),
                  st.ctx.blas_ctx.handle(), st.ctx.stream, st.ctx.d_nonfinite.data());
              k_cc_accum_uhf_triple_energy<<<1, 1, 0, st.ctx.stream>>>(
                  pout.e_triple, i, j, k, d_sec_e.data() + sec_idx, d_e_occ_maj, d_e_occ_min);
              work_acc += p_work;
            }

            if (do_rev) {
              aab_aot::uhf_triple_aab_vjp_Inputs vin{};
              vin.bar_e_triple = d_w.data() + idx;
              vin.e_o_sum = pin.e_o_sum;
              vin.eps_va = pin.eps_va;
              vin.eps_vb = pin.eps_vb;
              vin.fov_a_i = pin.fov_a_i;
              vin.fov_a_j = pin.fov_a_j;
              vin.fov_b_k = pin.fov_b_k;
              vin.gooov_aa_ij = pin.gooov_aa_ij;
              vin.gooov_ab_ik = pin.gooov_ab_ik;
              vin.gooov_ab_jk = pin.gooov_ab_jk;
              vin.gooov_ba_ki = pin.gooov_ba_ki;
              vin.gooov_ba_kj = pin.gooov_ba_kj;
              vin.goovv_aa_ij = pin.goovv_aa_ij;
              vin.goovv_ab_ik = pin.goovv_ab_ik;
              vin.goovv_ab_jk = pin.goovv_ab_jk;
              vin.govvv_aa_i = pin.govvv_aa_i;
              vin.govvv_aa_j = pin.govvv_aa_j;
              vin.govvv_ab_i = pin.govvv_ab_i;
              vin.govvv_ab_j = pin.govvv_ab_j;
              vin.govvv_ba_k = pin.govvv_ba_k;
              vin.t1a_i = pin.t1a_i;
              vin.t1a_j = pin.t1a_j;
              vin.t1b_k = pin.t1b_k;
              vin.t2aa_i = pin.t2aa_i;
              vin.t2aa_ij = pin.t2aa_ij;
              vin.t2aa_j = pin.t2aa_j;
              vin.t2ab_i = pin.t2ab_i;
              vin.t2ab_ik = pin.t2ab_ik;
              vin.t2ab_j = pin.t2ab_j;
              vin.t2ab_jk = pin.t2ab_jk;
              vin.t2ab_k = pin.t2ab_k;
              const auto vout = aab_aot::run_uhf_triple_aab_vjp_cuda(
                  omaj, omin, vmaj, vmin, vin, st.d_arena.data(), st.d_arena.size(),
                  st.ctx.blas_ctx.handle(), st.ctx.stream, st.ctx.d_nonfinite.data());
              work_acc += v_work;
              if (do_energy) {
                k_cc_accum_uhf_triple_energy<<<1, 1, 0, st.ctx.stream>>>(
                    vout.e_triple, i, j, k, d_sec_e.data() + sec_idx, d_e_occ_maj, d_e_occ_min);
              }
              k_cc_accum_diag_o_triple<<<1, 1, 0, st.ctx.stream>>>(vout.bar_e_o_sum, i, j, k,
                                                                   d_beo_maj, d_beo_min);
              launch_axpy(d_bev_maj, vout.bar_eps_va, vmaj, st.ctx.stream);
              launch_axpy(d_bev_min, vout.bar_eps_vb, vmin, st.ctx.stream);
              launch_axpy(d_bfov_maj + i * vmaj, vout.bar_fov_a_i, vmaj, st.ctx.stream);
              launch_axpy(d_bfov_maj + j * vmaj, vout.bar_fov_a_j, vmaj, st.ctx.stream);
              launch_axpy(d_bfov_min + k * vmin, vout.bar_fov_b_k, vmin, st.ctx.stream);
              launch_axpy(d_bgooov_mm + (i * omaj + j) * om_vm, vout.bar_gooov_aa_ij, om_vm,
                          st.ctx.stream);
              launch_axpy(d_bgooov_mn + (i * omin + k) * om_vn, vout.bar_gooov_ab_ik, om_vn,
                          st.ctx.stream);
              launch_axpy(d_bgooov_mn + (j * omin + k) * om_vn, vout.bar_gooov_ab_jk, om_vn,
                          st.ctx.stream);
              launch_axpy(d_bgooov_nm + (k * omaj + i) * on_vm, vout.bar_gooov_ba_ki, on_vm,
                          st.ctx.stream);
              launch_axpy(d_bgooov_nm + (k * omaj + j) * on_vm, vout.bar_gooov_ba_kj, on_vm,
                          st.ctx.stream);
              launch_axpy(d_bgoovv_mm + (i * omaj + j) * vmm, vout.bar_goovv_aa_ij, vmm,
                          st.ctx.stream);
              launch_axpy(d_bgoovv_mn + (i * omin + k) * vmn, vout.bar_goovv_ab_ik, vmn,
                          st.ctx.stream);
              launch_axpy(d_bgoovv_mn + (j * omin + k) * vmn, vout.bar_goovv_ab_jk, vmn,
                          st.ctx.stream);
              launch_axpy(bgaa_i_p, vout.bar_govvv_aa_i, vmmm, st.ctx.stream);
              launch_axpy(bgaa_j_p, vout.bar_govvv_aa_j, vmmm, st.ctx.stream);
              launch_axpy(bgab_i_p, vout.bar_govvv_ab_i, vmn_n, st.ctx.stream);
              launch_axpy(bgab_j_p, vout.bar_govvv_ab_j, vmn_n, st.ctx.stream);
              if (k_cached) {
                launch_axpy(d_bgba_cache.data() + k * vnm_m, vout.bar_govvv_ba_k, vnm_m,
                            st.ctx.stream);
              } else {
                pullback_govvv_slab_gpu(omin, vmin, vmaj, k, false, vout.bar_govvv_ba_k, d_b_ov_min,
                                        d_b_vv_maj, d_bar_b_ov_min, d_bar_b_vv_maj);
              }
              launch_axpy(d_bt1_maj + i * vmaj, vout.bar_t1a_i, vmaj, st.ctx.stream);
              launch_axpy(d_bt1_maj + j * vmaj, vout.bar_t1a_j, vmaj, st.ctx.stream);
              launch_axpy(d_bt1_min + k * vmin, vout.bar_t1b_k, vmin, st.ctx.stream);
              launch_axpy(d_bt2_mm + i * omaj * vmm, vout.bar_t2aa_i, omaj * vmm, st.ctx.stream);
              launch_axpy(d_bt2_mm + (i * omaj + j) * vmm, vout.bar_t2aa_ij, vmm, st.ctx.stream);
              launch_axpy(d_bt2_mm + j * omaj * vmm, vout.bar_t2aa_j, omaj * vmm, st.ctx.stream);
              launch_axpy(d_bt2_mn + i * omin * vmn, vout.bar_t2ab_i, omin * vmn, st.ctx.stream);
              launch_axpy(d_bt2_mn + (i * omin + k) * vmn, vout.bar_t2ab_ik, vmn, st.ctx.stream);
              launch_axpy(d_bt2_mn + j * omin * vmn, vout.bar_t2ab_j, omin * vmn, st.ctx.stream);
              launch_axpy(d_bt2_mn + (j * omin + k) * vmn, vout.bar_t2ab_jk, vmn, st.ctx.stream);
              launch_axpy(d_bt2_mn_by_k.data() + k * omaj * vmn, vout.bar_t2ab_k, omaj * vmn,
                          st.ctx.stream);
            }
            ++idx;
          }
          if (do_rev && !j_cached) {
            pullback_govvv_slab_gpu(omaj, vmaj, vmaj, j, true, d_bgaa_j.data(), d_b_ov_maj,
                                    d_b_vv_maj, d_bar_b_ov_maj, d_bar_b_vv_maj);
            pullback_govvv_slab_gpu(omaj, vmaj, vmin, j, false, d_bgab_j.data(), d_b_ov_maj,
                                    d_b_vv_min, d_bar_b_ov_maj, d_bar_b_vv_min);
          }
        }
        if (do_rev && !i_cached) {
          pullback_govvv_slab_gpu(omaj, vmaj, vmaj, i, true, d_bgaa_i.data(), d_b_ov_maj,
                                  d_b_vv_maj, d_bar_b_ov_maj, d_bar_b_vv_maj);
          pullback_govvv_slab_gpu(omaj, vmaj, vmin, i, false, d_bgab_i.data(), d_b_ov_maj,
                                  d_b_vv_min, d_bar_b_ov_maj, d_bar_b_vv_min);
        }
      }
    }
    if (do_rev && maj_cache_slots > 0) {
      for (std::size_t m = maj_cache_start; m < omaj; ++m) {
        const std::size_t slot = m - maj_cache_start;
        pullback_govvv_slab_gpu(omaj, vmaj, vmaj, m, true, d_bgaa_cache.data() + slot * vmmm,
                                d_b_ov_maj, d_b_vv_maj, d_bar_b_ov_maj, d_bar_b_vv_maj);
        pullback_govvv_slab_gpu(omaj, vmaj, vmin, m, false, d_bgab_cache.data() + slot * vmn_n,
                                d_b_ov_maj, d_b_vv_min, d_bar_b_ov_maj, d_bar_b_vv_min);
      }
    }
    if (do_rev && k_cache_slots > 0) {
      for (std::size_t k = 0; k < k_cache_slots; ++k) {
        pullback_govvv_slab_gpu(omin, vmin, vmaj, k, false, d_bgba_cache.data() + k * vnm_m,
                                d_b_ov_min, d_b_vv_maj, d_bar_b_ov_min, d_bar_b_vv_maj);
      }
    }
    if (do_rev) {
      for (std::size_t i = 0; i < omaj; ++i)
        for (std::size_t k = 0; k < omin; ++k)
          launch_axpy(d_bt2_mn + (i * omin + k) * vmn, d_bt2_mn_by_k.data() + (k * omaj + i) * vmn,
                      vmn, st.ctx.stream);
    }
    // Drain queued kernels and H2D DMAs before channel-local device and host
    // buffers are freed on lambda return.
    check_cuda(cudaStreamSynchronize(st.ctx.stream), "UhfCcsdCudaEngine::eval_triples(mixed-spin)");
    channel_guard.dismiss();
  };

  // Channel 1: aab (direct)
  eval_mixed_gpu(
      oa, ob, va, vb, eps_oa, eps_ob, eps_va, eps_vb, min_eva, min_evb, d_eps_va.data(),
      d_eps_vb.data(), st.d_t1a.data(), st.d_t1b.data(), st.d_fov_a.data(), st.d_fov_b.data(),
      st.d_t2aa.data(), t2ab, st.d_t2ab.data(), st.d_goovv_aa.data(), st.d_goovv_ab.data(),
      st.d_gooov_aa.data(), st.d_gooov_ab.data(), st.d_gooov_ba.data(), st.d_ba_ov.data(),
      st.d_ba_vv.data(), st.d_bb_ov.data(), st.d_bb_vv.data(), d_e_occ_a.data(), d_e_occ_b.data(),
      1, w_occ_a, w_occ_b, d_bt1a.data(), d_bt1b.data(), d_bfov_a.data(), d_bfov_b.data(),
      d_beoa.data(), d_beob.data(), d_beva.data(), d_bevb.data(), d_bt2aa.data(), d_bt2ab.data(),
      d_bgoovv_aa.data(), d_bgoovv_ab.data(), d_bgooov_aa.data(), d_bgooov_ab.data(),
      d_bgooov_ba.data(), d_bba_ov.data(), d_bba_vv.data(), d_bbb_ov.data(), d_bbb_vv.data());

  // Channel 2: abb via exact alpha<->beta spin flip.
  // Host and device spin-flipped buffers are declared above entry_sync_guard so
  // async transfers and eval_mixed_gpu kernels never outlive them.
  if (ob >= 2 && oa >= 1 && vb >= 2 && va >= 1) {
    t2ba.assign(ob * oa * vb * va, 0.0);
    std::vector<double> goovv_ab_host(oa * ob * va * vb, 0.0);
    {
      StreamSyncOnUnwind pre_abb_guard(st.ctx.stream);
      download_into(goovv_ab_host, st.d_goovv_ab.data(), st.ctx.stream);
      st.ctx.sync_and_check_finite("UhfCcsdCudaEngine::eval_triples(pre-abb)");
      pre_abb_guard.dismiss();
    }
    goovv_ba.assign(ob * oa * vb * va, 0.0);
    for (std::size_t i = 0; i < oa; ++i)
      for (std::size_t k = 0; k < ob; ++k)
        for (std::size_t a = 0; a < va; ++a)
          for (std::size_t c = 0; c < vb; ++c) {
            const std::size_t ab_idx = ((i * ob + k) * va + a) * vb + c;
            const std::size_t ba_idx = ((k * oa + i) * vb + c) * va + a;
            t2ba[ba_idx] = t2ab[ab_idx];
            goovv_ba[ba_idx] = goovv_ab_host[ab_idx];
          }
    d_t2ba = upload_span(t2ba, st.ctx.stream);
    d_goovv_ba = upload_span(goovv_ba, st.ctx.stream);
    if (do_rev) {
      d_bt2_ba = make_zero_buf(ob * oa * vb * va, st.ctx.stream);
      d_bgoovv_ba = make_zero_buf(ob * oa * vb * va, st.ctx.stream);
    }
    eval_mixed_gpu(
        ob, oa, vb, va, eps_ob, eps_oa, eps_vb, eps_va, min_evb, min_eva, d_eps_vb.data(),
        d_eps_va.data(), st.d_t1b.data(), st.d_t1a.data(), st.d_fov_b.data(), st.d_fov_a.data(),
        st.d_t2bb.data(), t2ba, d_t2ba.data(), st.d_goovv_bb.data(), d_goovv_ba.data(),
        st.d_gooov_bb.data(), st.d_gooov_ba.data(), st.d_gooov_ab.data(), st.d_bb_ov.data(),
        st.d_bb_vv.data(), st.d_ba_ov.data(), st.d_ba_vv.data(), d_e_occ_b.data(), d_e_occ_a.data(),
        2, w_occ_b, w_occ_a, d_bt1b.data(), d_bt1a.data(), d_bfov_b.data(), d_bfov_a.data(),
        d_beob.data(), d_beoa.data(), d_bevb.data(), d_beva.data(), d_bt2bb.data(), d_bt2_ba.data(),
        d_bgoovv_bb.data(), d_bgoovv_ba.data(), d_bgooov_bb.data(), d_bgooov_ba.data(),
        d_bgooov_ab.data(), d_bbb_ov.data(), d_bbb_vv.data(), d_bba_ov.data(), d_bba_vv.data());
  }

  if (do_energy) {
    download_into(sec_e_h, d_sec_e.data(), st.ctx.stream);
    download_into(e_occ_a_out, d_e_occ_a.data(), st.ctx.stream);
    download_into(e_occ_b_out, d_e_occ_b.data(), st.ctx.stream);
  }
  if (do_rev) {
    auto dl = [&](std::vector<double>& h, const CcDeviceBuffer<double>& d) {
      h.assign(d.size(), 0.0);
      download_into(h, d.data(), st.ctx.stream);
    };
    dl(h_bt1a, d_bt1a);
    dl(h_bt1b, d_bt1b);
    dl(h_bt2aa, d_bt2aa);
    dl(h_bt2ab, d_bt2ab);
    dl(h_bt2bb, d_bt2bb);
    dl(h_bt2ba, d_bt2_ba);
    dl(h_beoa, d_beoa);
    dl(h_beob, d_beob);
    dl(h_beva, d_beva);
    dl(h_bevb, d_bevb);
    dl(h_bfov_a, d_bfov_a);
    dl(h_bfov_b, d_bfov_b);
    dl(h_bgoovv_aa, d_bgoovv_aa);
    dl(h_bgoovv_ab, d_bgoovv_ab);
    dl(h_bgoovv_bb, d_bgoovv_bb);
    dl(h_bgoovv_ba, d_bgoovv_ba);
    dl(h_bgooov_aa, d_bgooov_aa);
    dl(h_bgooov_ab, d_bgooov_ab);
    dl(h_bgooov_ba, d_bgooov_ba);
    dl(h_bgooov_bb, d_bgooov_bb);
    dl(h_bba_ov, d_bba_ov);
    dl(h_bba_vv, d_bba_vv);
    dl(h_bbb_ov, d_bbb_ov);
    dl(h_bbb_vv, d_bbb_vv);
  }
  st.ctx.sync_and_check_finite("UhfCcsdCudaEngine::eval_triples");
  entry_sync_guard.dismiss();

  // Enforce DeviceNonfinite parity between batched and unbatched UHF (T) paths before
  // mutating caller outputs or accumulators.
  auto all_finite_span = [](std::span<const double> vals) {
    return std::all_of(vals.begin(), vals.end(), [](double x) { return std::isfinite(x); });
  };
  if (do_energy && (!all_finite_span(sec_e_h) || !all_finite_span(e_occ_a_out) ||
                    !all_finite_span(e_occ_b_out))) {
    throw DeviceNonfinite("UhfCcsdCudaEngine::eval_triples: non-finite device value detected");
  }
  if (do_rev &&
      (!all_finite_span(h_bt1a) || !all_finite_span(h_bt1b) || !all_finite_span(h_bt2aa) ||
       !all_finite_span(h_bt2ab) || !all_finite_span(h_bt2bb) || !all_finite_span(h_bt2ba) ||
       !all_finite_span(h_beoa) || !all_finite_span(h_beob) || !all_finite_span(h_beva) ||
       !all_finite_span(h_bevb) || !all_finite_span(h_bfov_a) || !all_finite_span(h_bfov_b) ||
       !all_finite_span(h_bgoovv_aa) || !all_finite_span(h_bgoovv_ab) ||
       !all_finite_span(h_bgoovv_bb) || !all_finite_span(h_bgoovv_ba) ||
       !all_finite_span(h_bgooov_aa) || !all_finite_span(h_bgooov_ab) ||
       !all_finite_span(h_bgooov_ba) || !all_finite_span(h_bgooov_bb) ||
       !all_finite_span(h_bba_ov) || !all_finite_span(h_bba_vv) || !all_finite_span(h_bbb_ov) ||
       !all_finite_span(h_bbb_vv))) {
    throw DeviceNonfinite("UhfCcsdCudaEngine::eval_triples: non-finite device value detected");
  }

  for (std::size_t s = 0; s < 4; ++s) {
    sector_energies_out[s] = sec_e_h[s];
    e_total_out += sec_e_h[s];
  }

  if (do_rev) {
    auto acc_vec = [](std::vector<double>& dst, const std::vector<double>& src) {
      for (std::size_t k = 0; k < src.size(); ++k) dst[k] += src[k];
    };
    auto acc_span = [](std::span<double> dst, const std::vector<double>& src) {
      for (std::size_t k = 0; k < src.size(); ++k) dst[k] += src[k];
    };
    acc_vec(*bar_t1a, h_bt1a);
    acc_vec(*bar_t1b, h_bt1b);
    acc_vec(*bar_t2aa, h_bt2aa);
    acc_vec(*bar_t2ab, h_bt2ab);
    acc_vec(*bar_t2bb, h_bt2bb);
    for (std::size_t i = 0; i < oa; ++i) bg->bar_foo_a[i * oa + i] += h_beoa[i];
    for (std::size_t i = 0; i < ob; ++i) bg->bar_foo_b[i * ob + i] += h_beob[i];
    for (std::size_t a = 0; a < va; ++a) bg->bar_fvv_a[a * va + a] += h_beva[a];
    for (std::size_t c = 0; c < vb; ++c) bg->bar_fvv_b[c * vb + c] += h_bevb[c];
    acc_span(bg->bar_fov_a, h_bfov_a);
    acc_span(bg->bar_fov_b, h_bfov_b);
    acc_span(bg->bar_goovv_aa, h_bgoovv_aa);
    acc_span(bg->bar_goovv_ab, h_bgoovv_ab);
    acc_span(bg->bar_goovv_bb, h_bgoovv_bb);
    acc_span(bg->bar_gooov_aa, h_bgooov_aa);
    acc_span(bg->bar_gooov_ab, h_bgooov_ab);
    acc_span(bg->bar_gooov_ba, h_bgooov_ba);
    acc_span(bg->bar_gooov_bb, h_bgooov_bb);
    acc_span(bg->bar_ba_ov, h_bba_ov);
    acc_span(bg->bar_ba_vv, h_bba_vv);
    acc_span(bg->bar_bb_ov, h_bbb_ov);
    acc_span(bg->bar_bb_vv, h_bbb_vv);
    if (!h_bt2ba.empty()) {
      for (std::size_t i = 0; i < oa; ++i)
        for (std::size_t k = 0; k < ob; ++k)
          for (std::size_t a = 0; a < va; ++a)
            for (std::size_t c = 0; c < vb; ++c) {
              const std::size_t ab_idx = ((i * ob + k) * va + a) * vb + c;
              const std::size_t ba_idx = ((k * oa + i) * vb + c) * va + a;
              (*bar_t2ab)[ab_idx] += h_bt2ba[ba_idx];
              bg->bar_goovv_ab[ab_idx] += h_bgoovv_ba[ba_idx];
            }
    }
  }
}

namespace {

__global__ void k_uhf_accum_occ_slice(double* dst_aux_occ_ri, const double* src_aux_ri,
                                      std::size_t n_aux, std::size_t n_occ_full, std::size_t n_ri,
                                      std::size_t occ_idx) {
  const std::size_t total = n_aux * n_ri;
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + static_cast<std::size_t>(threadIdx.x);
  if (idx < total) {
    const std::size_t p = idx / n_ri;
    const std::size_t r = idx % n_ri;
    dst_aux_occ_ri[(p * n_occ_full + occ_idx) * n_ri + r] += src_aux_ri[idx];
  }
}

__global__ void k_uhf_accum_pair_occ(const double* pair_e, double* tot_e, double* occ_i,
                                     double* occ_j) {
  if (threadIdx.x == 0 && blockIdx.x == 0) {
    const double v = pair_e[0];
    *tot_e += v;
    if (occ_i != nullptr) *occ_i += 0.5 * v;
    if (occ_j != nullptr) *occ_j += 0.5 * v;
  }
}

inline void launch_uhf_accum_occ_slice(double* dst, const double* src, std::size_t n_aux,
                                       std::size_t n_occ_full, std::size_t n_ri,
                                       std::size_t occ_idx, cudaStream_t stream) {
  const std::size_t total = n_aux * n_ri;
  if (total == 0) return;
  constexpr unsigned int kThreads = 256;
  const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
  k_uhf_accum_occ_slice<<<blocks, kThreads, 0, stream>>>(dst, src, n_aux, n_occ_full, n_ri,
                                                         occ_idx);
  check_cuda(cudaGetLastError(), "k_uhf_accum_occ_slice");
}

struct DevUhfRiCot {
  CcDeviceBuffer<double> bar_cross_overlap;
  CcDeviceBuffer<double> bar_fock_alpha, bar_fock_beta;
  CcDeviceBuffer<double> bar_exchange_alpha, bar_exchange_beta;
  CcDeviceBuffer<double> bar_fit_corr_alpha, bar_fit_corr_beta;
  CcDeviceBuffer<double> bar_raw_coul_corr_alpha, bar_raw_coul_corr_beta;
  CcDeviceBuffer<double> bar_raw_f12_alpha, bar_raw_f12_beta;
  CcDeviceBuffer<double> bar_raw_f12_sq_alpha, bar_raw_f12_sq_beta;
  CcDeviceBuffer<double> bar_raw_f12_over_r_alpha, bar_raw_f12_over_r_beta;
  CcDeviceBuffer<double> bar_raw_comm_alpha, bar_raw_comm_beta;
  CcDeviceBuffer<double> bar_metric_f12, bar_metric_f12_sq, bar_metric_f12_over_r, bar_metric_comm;

  DevUhfRiCot(std::size_t oa_full, std::size_t ob_full, std::size_t n_ri, std::size_t n_aux,
              cudaStream_t stream)
      : bar_cross_overlap(make_zero_buf(n_ri * n_ri, stream)),
        bar_fock_alpha(make_zero_buf(n_ri * n_ri, stream)),
        bar_fock_beta(make_zero_buf(n_ri * n_ri, stream)),
        bar_exchange_alpha(make_zero_buf(n_ri * n_ri, stream)),
        bar_exchange_beta(make_zero_buf(n_ri * n_ri, stream)),
        bar_fit_corr_alpha(make_zero_buf(n_aux * oa_full * n_ri, stream)),
        bar_fit_corr_beta(make_zero_buf(n_aux * ob_full * n_ri, stream)),
        bar_raw_coul_corr_alpha(make_zero_buf(n_aux * oa_full * n_ri, stream)),
        bar_raw_coul_corr_beta(make_zero_buf(n_aux * ob_full * n_ri, stream)),
        bar_raw_f12_alpha(make_zero_buf(n_aux * oa_full * n_ri, stream)),
        bar_raw_f12_beta(make_zero_buf(n_aux * ob_full * n_ri, stream)),
        bar_raw_f12_sq_alpha(make_zero_buf(n_aux * oa_full * n_ri, stream)),
        bar_raw_f12_sq_beta(make_zero_buf(n_aux * ob_full * n_ri, stream)),
        bar_raw_f12_over_r_alpha(make_zero_buf(n_aux * oa_full * n_ri, stream)),
        bar_raw_f12_over_r_beta(make_zero_buf(n_aux * ob_full * n_ri, stream)),
        bar_raw_comm_alpha(make_zero_buf(n_aux * oa_full * n_ri, stream)),
        bar_raw_comm_beta(make_zero_buf(n_aux * ob_full * n_ri, stream)),
        bar_metric_f12(make_zero_buf(n_aux * n_aux, stream)),
        bar_metric_f12_sq(make_zero_buf(n_aux * n_aux, stream)),
        bar_metric_f12_over_r(make_zero_buf(n_aux * n_aux, stream)),
        bar_metric_comm(make_zero_buf(n_aux * n_aux, stream)) {}

  void download_and_add_into(MolecularF12UhfRiCotangents& dst, CudaStreamContext& ctx) {
    auto dl_add = [&](std::vector<double>& h_dst, const CcDeviceBuffer<double>& d_src) {
      if (h_dst.empty() || d_src.size() == 0) return;
      std::vector<double> tmp(d_src.size(), 0.0);
      StreamSyncOnUnwind dl_guard(ctx.stream);
      download_into(tmp, d_src.data(), ctx.stream);
      ctx.sync_and_check_finite("eval_uhf_mp2_f12_pairs_cuda(cot)");
      dl_guard.dismiss();
      for (std::size_t k = 0; k < h_dst.size(); ++k) h_dst[k] += tmp[k];
    };
    dl_add(dst.bar_cross_overlap, bar_cross_overlap);
    dl_add(dst.bar_fock_alpha, bar_fock_alpha);
    dl_add(dst.bar_fock_beta, bar_fock_beta);
    dl_add(dst.bar_exchange_alpha, bar_exchange_alpha);
    dl_add(dst.bar_exchange_beta, bar_exchange_beta);
    dl_add(dst.bar_fit_corr_alpha, bar_fit_corr_alpha);
    dl_add(dst.bar_fit_corr_beta, bar_fit_corr_beta);
    dl_add(dst.bar_raw_coul_corr_alpha, bar_raw_coul_corr_alpha);
    dl_add(dst.bar_raw_coul_corr_beta, bar_raw_coul_corr_beta);
    dl_add(dst.bar_raw_f12_alpha, bar_raw_f12_alpha);
    dl_add(dst.bar_raw_f12_beta, bar_raw_f12_beta);
    dl_add(dst.bar_raw_f12_sq_alpha, bar_raw_f12_sq_alpha);
    dl_add(dst.bar_raw_f12_sq_beta, bar_raw_f12_sq_beta);
    dl_add(dst.bar_raw_f12_over_r_alpha, bar_raw_f12_over_r_alpha);
    dl_add(dst.bar_raw_f12_over_r_beta, bar_raw_f12_over_r_beta);
    dl_add(dst.bar_raw_comm_alpha, bar_raw_comm_alpha);
    dl_add(dst.bar_raw_comm_beta, bar_raw_comm_beta);
    dl_add(dst.bar_metric_f12, bar_metric_f12);
    dl_add(dst.bar_metric_f12_sq, bar_metric_f12_sq);
    dl_add(dst.bar_metric_f12_over_r, bar_metric_f12_over_r);
    dl_add(dst.bar_metric_comm, bar_metric_comm);
  }
};

}  // namespace

UhfMp2F12PairsCudaOutput eval_uhf_mp2_f12_pairs_cuda(
    int device_id, const PreparedMolecularUhfF12State& state,
    const std::vector<std::size_t>& active_occ_a, const std::vector<std::size_t>& active_occ_b,
    bool run_primal, std::span<const double> w_ord_a, std::span<const double> w_ord_b,
    std::span<const double> w_f12_a, std::span<const double> w_f12_b,
    MolecularF12UhfRiCotangents* mp2_ord_cot_out, MolecularF12UhfRiCotangents* mp2_f12_cot_out,
    MolecularF12UhfRiCotangents* weighted_cot_out, std::size_t& work_acc) {
  namespace ss_aot = generativeqc::f12::same_spin_cuda_generated;
  namespace os_aot = generativeqc::f12::opp_spin_cuda_generated;

  const std::size_t oa_full = state.n_occ_alpha;
  const std::size_t ob_full = state.n_occ_beta;
  const std::size_t va = state.n_vir_alpha;
  const std::size_t vb = state.n_vir_beta;
  const std::size_t n_mo = state.n_mo_obs;
  const std::size_t n_cabs = state.n_cabs;
  const std::size_t n_ri = state.n_ri;
  const std::size_t n_aux = state.n_aux;
  const std::size_t n_ri_sq = n_ri * n_ri;
  const std::size_t aux_sq = n_aux * n_aux;
  const std::size_t oa = active_occ_a.size();
  const std::size_t ob = active_occ_b.size();

  UhfMp2F12PairsCudaOutput out{};
  out.e_f12_occ_alpha.assign(oa, 0.0);
  out.e_f12_occ_beta.assign(ob, 0.0);
  if (n_cabs == 0 || n_aux == 0 || (oa < 2 && ob < 2 && (oa == 0 || ob == 0))) {
    return out;
  }

  CudaStreamContext ctx(device_id);
  StreamSyncOnUnwind init_sync_guard(ctx.stream);
  const auto d_fock_a = upload_span(state.fock_ri_alpha, ctx.stream);
  const auto d_fock_b = upload_span(state.fock_ri_beta, ctx.stream);
  const auto d_ex_a = upload_span(state.exchange_ri_alpha, ctx.stream);
  const auto d_ex_b = upload_span(state.exchange_ri_beta, ctx.stream);
  const auto d_cross = upload_span(state.cross_overlap_ri, ctx.stream);
  const auto d_metric_f12 = upload_span(state.metric_f12, ctx.stream);
  const auto d_metric_f12_sq = upload_span(state.metric_f12_squared, ctx.stream);
  const auto d_metric_f12_over_r = upload_span(state.metric_f12_over_coulomb, ctx.stream);
  const auto d_metric_comm = upload_span(state.metric_double_commutator, ctx.stream);

  struct DevSpinOcc {
    std::vector<CcDeviceBuffer<double>> fit, rc, rf, rfs, rfg, rcm, sel_occ, sel_ri;
  };
  auto upload_spin =
      [&](std::size_t o_full, const std::vector<std::vector<double>>& fit,
          const std::vector<std::vector<double>>& rc, const std::vector<std::vector<double>>& rf,
          const std::vector<std::vector<double>>& rfs, const std::vector<std::vector<double>>& rfg,
          const std::vector<std::vector<double>>& rcm) {
        DevSpinOcc d;
        d.fit.reserve(o_full);
        d.rc.reserve(o_full);
        d.rf.reserve(o_full);
        d.rfs.reserve(o_full);
        d.rfg.reserve(o_full);
        d.rcm.reserve(o_full);
        d.sel_occ.reserve(o_full);
        d.sel_ri.reserve(o_full);
        // Allocate disjoint host selector rows and drain ctx.stream before returning so async H2D
        // never observes overwritten or destroyed host memory.
        std::vector<double> h_sel_o(o_full * o_full, 0.0);
        std::vector<double> h_sel_r(o_full * n_ri, 0.0);
        for (std::size_t i = 0; i < o_full; ++i) {
          h_sel_o[i * o_full + i] = 1.0;
          h_sel_r[i * n_ri + i] = 1.0;
        }
        StreamSyncOnUnwind sel_guard(ctx.stream);
        for (std::size_t i = 0; i < o_full; ++i) {
          d.fit.push_back(upload_span(fit[i], ctx.stream));
          d.rc.push_back(upload_span(rc[i], ctx.stream));
          d.rf.push_back(upload_span(rf[i], ctx.stream));
          d.rfs.push_back(upload_span(rfs[i], ctx.stream));
          d.rfg.push_back(upload_span(rfg[i], ctx.stream));
          d.rcm.push_back(upload_span(rcm[i], ctx.stream));
          d.sel_occ.push_back(upload_span(
              std::span<const double>(h_sel_o.data() + i * o_full, o_full), ctx.stream));
          d.sel_ri.push_back(
              upload_span(std::span<const double>(h_sel_r.data() + i * n_ri, n_ri), ctx.stream));
        }
        check_cuda(cudaStreamSynchronize(ctx.stream), "sync upload_spin selectors");
        sel_guard.dismiss();
        return d;
      };
  const auto dev_a = upload_spin(oa_full, state.fit_by_occ_alpha, state.raw_coulomb_by_occ_alpha,
                                 state.raw_f12_by_occ_alpha, state.raw_f12_squared_by_occ_alpha,
                                 state.raw_f12_over_coulomb_by_occ_alpha,
                                 state.raw_double_commutator_by_occ_alpha);
  const auto dev_b =
      upload_spin(ob_full, state.fit_by_occ_beta, state.raw_coulomb_by_occ_beta,
                  state.raw_f12_by_occ_beta, state.raw_f12_squared_by_occ_beta,
                  state.raw_f12_over_coulomb_by_occ_beta, state.raw_double_commutator_by_occ_beta);

  auto d_f12_tot = make_zero_buf(1, ctx.stream);
  auto d_e_occ_a = make_zero_buf(std::max<std::size_t>(1, oa), ctx.stream);
  auto d_e_occ_b = make_zero_buf(std::max<std::size_t>(1, ob), ctx.stream);

  const bool need_vjp =
      (mp2_ord_cot_out != nullptr) || (mp2_f12_cot_out != nullptr) || (weighted_cot_out != nullptr);
  std::optional<DevUhfRiCot> d_ord_cot;
  std::optional<DevUhfRiCot> d_f12_cot;
  std::optional<DevUhfRiCot> d_w_cot;
  if (mp2_ord_cot_out != nullptr) d_ord_cot.emplace(oa_full, ob_full, n_ri, n_aux, ctx.stream);
  if (mp2_f12_cot_out != nullptr) d_f12_cot.emplace(oa_full, ob_full, n_ri, n_aux, ctx.stream);
  if (weighted_cot_out != nullptr) d_w_cot.emplace(oa_full, ob_full, n_ri, n_aux, ctx.stream);

  const double h_one = 1.0, h_zero = 0.0;
  CcDeviceBuffer<double> d_one(1);
  CcDeviceBuffer<double> d_zero(1);
  check_cuda(cudaMemcpy(d_one.data(), &h_one, sizeof(double), cudaMemcpyHostToDevice), "H2D one");
  check_cuda(cudaMemcpy(d_zero.data(), &h_zero, sizeof(double), cudaMemcpyHostToDevice),
             "H2D zero");
  StreamSyncOnUnwind dev_sync_guard(ctx.stream);

  auto run_same_spin = [&](bool is_alpha, std::size_t o_full, std::size_t v,
                           const std::vector<std::size_t>& act_occ, const DevSpinOcc& dev_s,
                           const CcDeviceBuffer<double>& d_fock, const CcDeviceBuffer<double>& d_ex,
                           std::span<const double> w_o, std::span<const double> w_f,
                           double* d_e_occ_spin) {
    const std::size_t o = act_occ.size();
    if (o < 2 || v == 0) return;
    std::size_t arena_sz = ss_aot::mp2_f12_same_spin_arena_elements(o_full, v, n_cabs, n_aux);
    if (need_vjp) {
      arena_sz = std::max(arena_sz,
                          ss_aot::mp2_f12_same_spin_vjp_arena_elements(o_full, v, n_cabs, n_aux));
    }
    CcDeviceBuffer<double> d_arena(arena_sz);

    // Pre-upload all pair weights before the loop to avoid async H2D from loop stack variables.
    std::vector<double> h_w_ord_ss, h_w_f12_ss;
    CcDeviceBuffer<double> d_w_ord_ss, d_w_f12_ss;
    StreamSyncOnUnwind ss_guard(ctx.stream);
    if (d_w_cot.has_value()) {
      const std::size_t npairs = (o * (o - 1)) / 2;
      h_w_ord_ss.reserve(npairs);
      h_w_f12_ss.reserve(npairs);
      for (std::size_t i = 0; i < o; ++i) {
        for (std::size_t j = i + 1; j < o; ++j) {
          h_w_ord_ss.push_back(0.5 * (w_o[i] + w_o[j]));
          h_w_f12_ss.push_back(0.5 * (w_f[i] + w_f[j]));
        }
      }
      d_w_ord_ss = upload_span(h_w_ord_ss, ctx.stream);
      d_w_f12_ss = upload_span(h_w_f12_ss, ctx.stream);
    }

    std::size_t pair_idx = 0;
    for (std::size_t i = 0; i < o; ++i) {
      const std::size_t ifull = act_occ[i];
      for (std::size_t j = i + 1; j < o; ++j, ++pair_idx) {
        const std::size_t jfull = act_occ[j];
        ss_aot::mp2_f12_same_spin_Inputs in{};
        in.exchange = d_ex.data();
        in.fit_i = dev_s.fit[ifull].data();
        in.fit_j = dev_s.fit[jfull].data();
        in.fock = d_fock.data();
        in.metric_double_commutator = d_metric_comm.data();
        in.metric_f12 = d_metric_f12.data();
        in.metric_f12_over_coulomb = d_metric_f12_over_r.data();
        in.metric_f12_squared = d_metric_f12_sq.data();
        in.raw_coulomb_j = dev_s.rc[jfull].data();
        in.raw_double_commutator_i = dev_s.rcm[ifull].data();
        in.raw_double_commutator_j = dev_s.rcm[jfull].data();
        in.raw_f12_i = dev_s.rf[ifull].data();
        in.raw_f12_j = dev_s.rf[jfull].data();
        in.raw_f12_over_coulomb_i = dev_s.rfg[ifull].data();
        in.raw_f12_over_coulomb_j = dev_s.rfg[jfull].data();
        in.raw_f12_squared_i = dev_s.rfs[ifull].data();
        in.raw_f12_squared_j = dev_s.rfs[jfull].data();
        in.select_i = dev_s.sel_occ[ifull].data();
        in.select_j = dev_s.sel_occ[jfull].data();

        if (run_primal) {
          const auto po = ss_aot::run_mp2_f12_same_spin_cuda(
              o_full, v, n_cabs, n_aux, in, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
              ctx.stream, ctx.d_nonfinite.data());
          k_uhf_accum_pair_occ<<<1, 1, 0, ctx.stream>>>(po.pair_energy, d_f12_tot.data(),
                                                        d_e_occ_spin + i, d_e_occ_spin + j);
          check_cuda(cudaGetLastError(), "k_uhf_accum_pair_occ(ss)");
          work_acc += ss_aot::mp2_f12_same_spin_contraction_work(o_full, v, n_cabs, n_aux);
        }

        auto exec_ss_vjp = [&](const double* d_bo, const double* d_bf, DevUhfRiCot& cot) {
          ss_aot::mp2_f12_same_spin_vjp_Inputs vin{};
          vin.bar_ordinary_pair_energy = d_bo;
          vin.bar_pair_energy = d_bf;
          vin.exchange = in.exchange;
          vin.fit_i = in.fit_i;
          vin.fit_j = in.fit_j;
          vin.fock = in.fock;
          vin.metric_double_commutator = in.metric_double_commutator;
          vin.metric_f12 = in.metric_f12;
          vin.metric_f12_over_coulomb = in.metric_f12_over_coulomb;
          vin.metric_f12_squared = in.metric_f12_squared;
          vin.raw_coulomb_j = in.raw_coulomb_j;
          vin.raw_double_commutator_i = in.raw_double_commutator_i;
          vin.raw_double_commutator_j = in.raw_double_commutator_j;
          vin.raw_f12_i = in.raw_f12_i;
          vin.raw_f12_j = in.raw_f12_j;
          vin.raw_f12_over_coulomb_i = in.raw_f12_over_coulomb_i;
          vin.raw_f12_over_coulomb_j = in.raw_f12_over_coulomb_j;
          vin.raw_f12_squared_i = in.raw_f12_squared_i;
          vin.raw_f12_squared_j = in.raw_f12_squared_j;
          vin.select_i = in.select_i;
          vin.select_j = in.select_j;
          const auto vo = ss_aot::run_mp2_f12_same_spin_vjp_cuda(
              o_full, v, n_cabs, n_aux, vin, d_arena.data(), d_arena.size(), ctx.blas_ctx.handle(),
              ctx.stream, ctx.d_nonfinite.data());
          work_acc += ss_aot::mp2_f12_same_spin_vjp_contraction_work(o_full, v, n_cabs, n_aux);
          auto& bfock = is_alpha ? cot.bar_fock_alpha : cot.bar_fock_beta;
          auto& bex = is_alpha ? cot.bar_exchange_alpha : cot.bar_exchange_beta;
          auto& bfit = is_alpha ? cot.bar_fit_corr_alpha : cot.bar_fit_corr_beta;
          auto& bcoul = is_alpha ? cot.bar_raw_coul_corr_alpha : cot.bar_raw_coul_corr_beta;
          auto& bf12 = is_alpha ? cot.bar_raw_f12_alpha : cot.bar_raw_f12_beta;
          auto& bf12sq = is_alpha ? cot.bar_raw_f12_sq_alpha : cot.bar_raw_f12_sq_beta;
          auto& bfg = is_alpha ? cot.bar_raw_f12_over_r_alpha : cot.bar_raw_f12_over_r_beta;
          auto& bcm = is_alpha ? cot.bar_raw_comm_alpha : cot.bar_raw_comm_beta;
          launch_axpy(bfock.data(), vo.bar_fock, n_ri_sq, ctx.stream);
          launch_axpy(bex.data(), vo.bar_exchange, n_ri_sq, ctx.stream);
          launch_uhf_accum_occ_slice(bfit.data(), vo.bar_fit_i, n_aux, o_full, n_ri, ifull,
                                     ctx.stream);
          launch_uhf_accum_occ_slice(bfit.data(), vo.bar_fit_j, n_aux, o_full, n_ri, jfull,
                                     ctx.stream);
          launch_uhf_accum_occ_slice(bcoul.data(), vo.bar_raw_coulomb_j, n_aux, o_full, n_ri, jfull,
                                     ctx.stream);
          launch_uhf_accum_occ_slice(bf12.data(), vo.bar_raw_f12_i, n_aux, o_full, n_ri, ifull,
                                     ctx.stream);
          launch_uhf_accum_occ_slice(bf12.data(), vo.bar_raw_f12_j, n_aux, o_full, n_ri, jfull,
                                     ctx.stream);
          launch_uhf_accum_occ_slice(bf12sq.data(), vo.bar_raw_f12_squared_i, n_aux, o_full, n_ri,
                                     ifull, ctx.stream);
          launch_uhf_accum_occ_slice(bf12sq.data(), vo.bar_raw_f12_squared_j, n_aux, o_full, n_ri,
                                     jfull, ctx.stream);
          launch_uhf_accum_occ_slice(bfg.data(), vo.bar_raw_f12_over_coulomb_i, n_aux, o_full, n_ri,
                                     ifull, ctx.stream);
          launch_uhf_accum_occ_slice(bfg.data(), vo.bar_raw_f12_over_coulomb_j, n_aux, o_full, n_ri,
                                     jfull, ctx.stream);
          launch_uhf_accum_occ_slice(bcm.data(), vo.bar_raw_double_commutator_i, n_aux, o_full,
                                     n_ri, ifull, ctx.stream);
          launch_uhf_accum_occ_slice(bcm.data(), vo.bar_raw_double_commutator_j, n_aux, o_full,
                                     n_ri, jfull, ctx.stream);
          launch_axpy(cot.bar_metric_f12.data(), vo.bar_metric_f12, aux_sq, ctx.stream);
          launch_axpy(cot.bar_metric_f12_sq.data(), vo.bar_metric_f12_squared, aux_sq, ctx.stream);
          launch_axpy(cot.bar_metric_f12_over_r.data(), vo.bar_metric_f12_over_coulomb, aux_sq,
                      ctx.stream);
          launch_axpy(cot.bar_metric_comm.data(), vo.bar_metric_double_commutator, aux_sq,
                      ctx.stream);
        };

        if (d_ord_cot.has_value()) exec_ss_vjp(d_one.data(), d_zero.data(), *d_ord_cot);
        if (d_f12_cot.has_value()) exec_ss_vjp(d_zero.data(), d_one.data(), *d_f12_cot);
        if (d_w_cot.has_value()) {
          exec_ss_vjp(d_w_ord_ss.data() + pair_idx, d_w_f12_ss.data() + pair_idx, *d_w_cot);
        }
      }
    }
    // Always drain ctx.stream before destroying block-local d_arena and pair weight buffers.
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync ss pair loop");
    ss_guard.dismiss();
  };

  run_same_spin(true, oa_full, va, active_occ_a, dev_a, d_fock_a, d_ex_a, w_ord_a, w_f12_a,
                d_e_occ_a.data());
  run_same_spin(false, ob_full, vb, active_occ_b, dev_b, d_fock_b, d_ex_b, w_ord_b, w_f12_b,
                d_e_occ_b.data());

  // Opposite-spin alpha-beta pairs on GPU.
  if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
    std::size_t arena_sz =
        os_aot::mp2_f12_opp_spin_arena_elements(oa_full, ob_full, n_mo, n_ri, n_aux);
    if (need_vjp) {
      arena_sz = std::max(arena_sz, os_aot::mp2_f12_opp_spin_vjp_arena_elements(oa_full, ob_full,
                                                                                n_mo, n_ri, n_aux));
    }
    CcDeviceBuffer<double> d_arena(arena_sz);

    std::vector<double> h_w_ord_os, h_w_f12_os;
    CcDeviceBuffer<double> d_w_ord_os, d_w_f12_os;
    StreamSyncOnUnwind os_guard(ctx.stream);
    if (d_w_cot.has_value()) {
      h_w_ord_os.reserve(oa * ob);
      h_w_f12_os.reserve(oa * ob);
      for (std::size_t i = 0; i < oa; ++i) {
        for (std::size_t j = 0; j < ob; ++j) {
          h_w_ord_os.push_back(0.5 * (w_ord_a[i] + w_ord_b[j]));
          h_w_f12_os.push_back(0.5 * (w_f12_a[i] + w_f12_b[j]));
        }
      }
      d_w_ord_os = upload_span(h_w_ord_os, ctx.stream);
      d_w_f12_os = upload_span(h_w_f12_os, ctx.stream);
    }

    std::size_t pair_idx = 0;
    for (std::size_t i = 0; i < oa; ++i) {
      const std::size_t ifull = active_occ_a[i];
      for (std::size_t j = 0; j < ob; ++j, ++pair_idx) {
        const std::size_t jfull = active_occ_b[j];
        os_aot::mp2_f12_opp_spin_Inputs in{};
        in.cross_overlap = d_cross.data();
        in.exchange_alpha = d_ex_a.data();
        in.exchange_beta = d_ex_b.data();
        in.fit_i_alpha = dev_a.fit[ifull].data();
        in.fit_j_beta = dev_b.fit[jfull].data();
        in.fock_alpha = d_fock_a.data();
        in.fock_beta = d_fock_b.data();
        in.metric_double_commutator = d_metric_comm.data();
        in.metric_geminal = d_metric_f12.data();
        in.metric_geminal_coulomb = d_metric_f12_over_r.data();
        in.metric_squared_geminal = d_metric_f12_sq.data();
        in.raw_coulomb_j_beta = dev_b.rc[jfull].data();
        in.raw_double_commutator_i_alpha = dev_a.rcm[ifull].data();
        in.raw_double_commutator_j_beta = dev_b.rcm[jfull].data();
        in.raw_geminal_coulomb_i_alpha = dev_a.rfg[ifull].data();
        in.raw_geminal_coulomb_j_beta = dev_b.rfg[jfull].data();
        in.raw_geminal_i_alpha = dev_a.rf[ifull].data();
        in.raw_geminal_j_beta = dev_b.rf[jfull].data();
        in.raw_squared_geminal_i_alpha = dev_a.rfs[ifull].data();
        in.raw_squared_geminal_j_beta = dev_b.rfs[jfull].data();
        in.select_i = dev_a.sel_ri[ifull].data();
        in.select_j = dev_b.sel_ri[jfull].data();

        if (run_primal) {
          const auto po = os_aot::run_mp2_f12_opp_spin_cuda(
              oa_full, ob_full, n_mo, n_ri, n_aux, in, d_arena.data(), d_arena.size(),
              ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
          k_uhf_accum_pair_occ<<<1, 1, 0, ctx.stream>>>(po.pair_energy, d_f12_tot.data(),
                                                        d_e_occ_a.data() + i, d_e_occ_b.data() + j);
          check_cuda(cudaGetLastError(), "k_uhf_accum_pair_occ(os)");
          work_acc +=
              os_aot::mp2_f12_opp_spin_contraction_work(oa_full, ob_full, n_mo, n_ri, n_aux);
        }

        auto exec_os_vjp = [&](const double* d_bo, const double* d_bf, DevUhfRiCot& cot) {
          os_aot::mp2_f12_opp_spin_vjp_Inputs vin{};
          vin.bar_ordinary_pair_energy = d_bo;
          vin.bar_pair_energy = d_bf;
          vin.cross_overlap = in.cross_overlap;
          vin.exchange_alpha = in.exchange_alpha;
          vin.exchange_beta = in.exchange_beta;
          vin.fit_i_alpha = in.fit_i_alpha;
          vin.fit_j_beta = in.fit_j_beta;
          vin.fock_alpha = in.fock_alpha;
          vin.fock_beta = in.fock_beta;
          vin.metric_double_commutator = in.metric_double_commutator;
          vin.metric_geminal = in.metric_geminal;
          vin.metric_geminal_coulomb = in.metric_geminal_coulomb;
          vin.metric_squared_geminal = in.metric_squared_geminal;
          vin.raw_coulomb_j_beta = in.raw_coulomb_j_beta;
          vin.raw_double_commutator_i_alpha = in.raw_double_commutator_i_alpha;
          vin.raw_double_commutator_j_beta = in.raw_double_commutator_j_beta;
          vin.raw_geminal_coulomb_i_alpha = in.raw_geminal_coulomb_i_alpha;
          vin.raw_geminal_coulomb_j_beta = in.raw_geminal_coulomb_j_beta;
          vin.raw_geminal_i_alpha = in.raw_geminal_i_alpha;
          vin.raw_geminal_j_beta = in.raw_geminal_j_beta;
          vin.raw_squared_geminal_i_alpha = in.raw_squared_geminal_i_alpha;
          vin.raw_squared_geminal_j_beta = in.raw_squared_geminal_j_beta;
          vin.select_i = in.select_i;
          vin.select_j = in.select_j;
          const auto vo = os_aot::run_mp2_f12_opp_spin_vjp_cuda(
              oa_full, ob_full, n_mo, n_ri, n_aux, vin, d_arena.data(), d_arena.size(),
              ctx.blas_ctx.handle(), ctx.stream, ctx.d_nonfinite.data());
          work_acc +=
              os_aot::mp2_f12_opp_spin_vjp_contraction_work(oa_full, ob_full, n_mo, n_ri, n_aux);
          launch_axpy(cot.bar_cross_overlap.data(), vo.bar_cross_overlap, n_ri_sq, ctx.stream);
          launch_axpy(cot.bar_fock_alpha.data(), vo.bar_fock_alpha, n_ri_sq, ctx.stream);
          launch_axpy(cot.bar_fock_beta.data(), vo.bar_fock_beta, n_ri_sq, ctx.stream);
          launch_axpy(cot.bar_exchange_alpha.data(), vo.bar_exchange_alpha, n_ri_sq, ctx.stream);
          launch_axpy(cot.bar_exchange_beta.data(), vo.bar_exchange_beta, n_ri_sq, ctx.stream);
          launch_uhf_accum_occ_slice(cot.bar_fit_corr_alpha.data(), vo.bar_fit_i_alpha, n_aux,
                                     oa_full, n_ri, ifull, ctx.stream);
          launch_uhf_accum_occ_slice(cot.bar_fit_corr_beta.data(), vo.bar_fit_j_beta, n_aux,
                                     ob_full, n_ri, jfull, ctx.stream);
          launch_uhf_accum_occ_slice(cot.bar_raw_coul_corr_beta.data(), vo.bar_raw_coulomb_j_beta,
                                     n_aux, ob_full, n_ri, jfull, ctx.stream);
          launch_uhf_accum_occ_slice(cot.bar_raw_f12_alpha.data(), vo.bar_raw_geminal_i_alpha,
                                     n_aux, oa_full, n_ri, ifull, ctx.stream);
          launch_uhf_accum_occ_slice(cot.bar_raw_f12_beta.data(), vo.bar_raw_geminal_j_beta, n_aux,
                                     ob_full, n_ri, jfull, ctx.stream);
          launch_uhf_accum_occ_slice(cot.bar_raw_f12_sq_alpha.data(),
                                     vo.bar_raw_squared_geminal_i_alpha, n_aux, oa_full, n_ri,
                                     ifull, ctx.stream);
          launch_uhf_accum_occ_slice(cot.bar_raw_f12_sq_beta.data(),
                                     vo.bar_raw_squared_geminal_j_beta, n_aux, ob_full, n_ri, jfull,
                                     ctx.stream);
          launch_uhf_accum_occ_slice(cot.bar_raw_f12_over_r_alpha.data(),
                                     vo.bar_raw_geminal_coulomb_i_alpha, n_aux, oa_full, n_ri,
                                     ifull, ctx.stream);
          launch_uhf_accum_occ_slice(cot.bar_raw_f12_over_r_beta.data(),
                                     vo.bar_raw_geminal_coulomb_j_beta, n_aux, ob_full, n_ri, jfull,
                                     ctx.stream);
          launch_uhf_accum_occ_slice(cot.bar_raw_comm_alpha.data(),
                                     vo.bar_raw_double_commutator_i_alpha, n_aux, oa_full, n_ri,
                                     ifull, ctx.stream);
          launch_uhf_accum_occ_slice(cot.bar_raw_comm_beta.data(),
                                     vo.bar_raw_double_commutator_j_beta, n_aux, ob_full, n_ri,
                                     jfull, ctx.stream);
          launch_axpy(cot.bar_metric_f12.data(), vo.bar_metric_geminal, aux_sq, ctx.stream);
          launch_axpy(cot.bar_metric_f12_sq.data(), vo.bar_metric_squared_geminal, aux_sq,
                      ctx.stream);
          launch_axpy(cot.bar_metric_f12_over_r.data(), vo.bar_metric_geminal_coulomb, aux_sq,
                      ctx.stream);
          launch_axpy(cot.bar_metric_comm.data(), vo.bar_metric_double_commutator, aux_sq,
                      ctx.stream);
        };

        if (d_ord_cot.has_value()) exec_os_vjp(d_one.data(), d_zero.data(), *d_ord_cot);
        if (d_f12_cot.has_value()) exec_os_vjp(d_zero.data(), d_one.data(), *d_f12_cot);
        if (d_w_cot.has_value()) {
          exec_os_vjp(d_w_ord_os.data() + pair_idx, d_w_f12_os.data() + pair_idx, *d_w_cot);
        }
      }
    }
    // Always drain ctx.stream before destroying block-local d_arena and pair weight buffers.
    check_cuda(cudaStreamSynchronize(ctx.stream), "sync os pair loop");
    os_guard.dismiss();
  }

  if (run_primal) {
    std::vector<double> h_tot(1, 0.0);
    StreamSyncOnUnwind primal_dl_guard(ctx.stream);
    download_into(h_tot, d_f12_tot.data(), ctx.stream);
    if (oa > 0) download_into(out.e_f12_occ_alpha, d_e_occ_a.data(), ctx.stream);
    if (ob > 0) download_into(out.e_f12_occ_beta, d_e_occ_b.data(), ctx.stream);
    ctx.sync_and_check_finite("eval_uhf_mp2_f12_pairs_cuda(primal)");
    primal_dl_guard.dismiss();
    out.f12_energy = h_tot[0];
  }
  if (d_ord_cot.has_value()) d_ord_cot->download_and_add_into(*mp2_ord_cot_out, ctx);
  if (d_f12_cot.has_value()) d_f12_cot->download_and_add_into(*mp2_f12_cot_out, ctx);
  if (d_w_cot.has_value()) d_w_cot->download_and_add_into(*weighted_cot_out, ctx);
  check_cuda(cudaStreamSynchronize(ctx.stream), "eval_uhf_mp2_f12_pairs_cuda final sync");
  dev_sync_guard.dismiss();
  init_sync_guard.dismiss();
  return out;
}

struct UhfF12CouplingCudaEvaluator::Impl {
  CudaStreamContext ctx;
  std::size_t oa{0}, ob{0}, va{0}, vb{0};
  CcDeviceBuffer<double> d_c_aa, d_v_aa, d_v_vo_aa;
  CcDeviceBuffer<double> d_c_bb, d_v_bb, d_v_vo_bb;
  CcDeviceBuffer<double> d_c_ab, d_v_ab, d_v_vo_ab, d_v_ov_ab;
  CcDeviceBuffer<double> d_t1a, d_t1b, d_t2aa, d_t2ab, d_t2bb;
  CcDeviceBuffer<double> d_l1a, d_l1b, d_l2aa, d_l2ab, d_l2bb;
  CcDeviceBuffer<double> d_one;
  CcDeviceBuffer<double> d_arena;

  Impl(int device_id, std::size_t oa_in, std::size_t ob_in, std::size_t va_in, std::size_t vb_in,
       std::span<const double> c_aa, std::span<const double> v_aa, std::span<const double> v_vo_aa,
       std::span<const double> c_bb, std::span<const double> v_bb, std::span<const double> v_vo_bb,
       std::span<const double> c_ab, std::span<const double> v_ab, std::span<const double> v_vo_ab,
       std::span<const double> v_ov_ab)
      : ctx(device_id), oa(oa_in), ob(ob_in), va(va_in), vb(vb_in) {
    const double one = 1.0;
    StreamSyncOnUnwind ctor_guard(ctx.stream);
    if (!c_aa.empty()) d_c_aa = upload_span(c_aa, ctx.stream);
    if (!v_aa.empty()) d_v_aa = upload_span(v_aa, ctx.stream);
    if (!v_vo_aa.empty()) d_v_vo_aa = upload_span(v_vo_aa, ctx.stream);
    if (!c_bb.empty()) d_c_bb = upload_span(c_bb, ctx.stream);
    if (!v_bb.empty()) d_v_bb = upload_span(v_bb, ctx.stream);
    if (!v_vo_bb.empty()) d_v_vo_bb = upload_span(v_vo_bb, ctx.stream);
    if (!c_ab.empty()) d_c_ab = upload_span(c_ab, ctx.stream);
    if (!v_ab.empty()) d_v_ab = upload_span(v_ab, ctx.stream);
    if (!v_vo_ab.empty()) d_v_vo_ab = upload_span(v_vo_ab, ctx.stream);
    if (!v_ov_ab.empty()) d_v_ov_ab = upload_span(v_ov_ab, ctx.stream);
    d_one = upload_span(std::span<const double>(&one, 1), ctx.stream);
    // Synchronize before returning so stack-local `one` and caller-owned host
    // spans are fully consumed by async H2D DMA.
    check_cuda(cudaStreamSynchronize(ctx.stream), "UhfF12CouplingCudaEvaluator::Impl upload");
    ctor_guard.dismiss();
  }

  ~Impl() noexcept {
    if (ctx.stream != nullptr) (void)cudaStreamSynchronize(ctx.stream);
  }
};

UhfF12CouplingCudaEvaluator::UhfF12CouplingCudaEvaluator(
    int device_id, std::size_t oa, std::size_t ob, std::size_t va, std::size_t vb,
    std::span<const double> c_aa, std::span<const double> v_aa, std::span<const double> v_vo_aa,
    std::span<const double> c_bb, std::span<const double> v_bb, std::span<const double> v_vo_bb,
    std::span<const double> c_ab, std::span<const double> v_ab, std::span<const double> v_vo_ab,
    std::span<const double> v_ov_ab)
    : impl_(std::make_unique<Impl>(device_id, oa, ob, va, vb, c_aa, v_aa, v_vo_aa, c_bb, v_bb,
                                   v_vo_bb, c_ab, v_ab, v_vo_ab, v_ov_ab)) {}

UhfF12CouplingCudaEvaluator::~UhfF12CouplingCudaEvaluator() noexcept = default;

void UhfF12CouplingCudaEvaluator::eval_res(std::span<const double> t1a, std::span<const double> t1b,
                                           std::vector<double>& r1a, std::vector<double>& r1b,
                                           std::vector<double>& r2aa, std::vector<double>& r2ab,
                                           std::vector<double>& r2bb, std::size_t& work_acc) {
  namespace ss = generativeqc::f12::ucc_f12_ss_cuda_aot;
  namespace ab = generativeqc::f12::ucc_f12_ab_cuda_aot;
  auto& st = *impl_;
  const std::size_t oa = st.oa, ob = st.ob, va = st.va, vb = st.vb;
  std::size_t need = 0;
  if (oa > 0 && va > 0) need = std::max(need, ss::ucc_f12_ss_res_arena_elements(oa, va));
  if (ob > 0 && vb > 0) need = std::max(need, ss::ucc_f12_ss_res_arena_elements(ob, vb));
  if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
    need = std::max(need, ab::ucc_f12_ab_res_arena_elements(oa, ob, va, vb));
  }
  st.d_arena.ensure_capacity(need);
  StreamSyncOnUnwind entry_guard(st.ctx.stream);
  if (!t1a.empty()) upload_into(st.d_t1a, t1a, st.ctx.stream);
  if (!t1b.empty()) upload_into(st.d_t1b, t1b, st.ctx.stream);

  auto dl_add = [&](std::vector<double>& dst, const double* d_src) {
    if (dst.empty()) return;
    std::vector<double> tmp(dst.size(), 0.0);
    StreamSyncOnUnwind dl_guard(st.ctx.stream);
    download_into(tmp, d_src, st.ctx.stream);
    st.ctx.sync_and_check_finite("UhfF12CouplingCudaEvaluator::eval_res");
    dl_guard.dismiss();
    for (std::size_t k = 0; k < dst.size(); ++k) dst[k] += tmp[k];
  };

  if (oa > 0 && va > 0) {
    ss::ucc_f12_ss_res_Inputs in{};
    in.c_ss = st.d_c_aa.data();
    in.t1 = st.d_t1a.data();
    in.v_ss = st.d_v_aa.data();
    in.v_vo_ss = st.d_v_vo_aa.data();
    const auto out = ss::run_ucc_f12_ss_res_cuda(oa, va, in, st.d_arena.data(), st.d_arena.size(),
                                                 st.ctx.blas_ctx.handle(), st.ctx.stream,
                                                 st.ctx.d_nonfinite.data());
    work_acc += ss::ucc_f12_ss_res_contraction_work(oa, va);
    dl_add(r1a, out.r1_f12);
    dl_add(r2aa, out.r2_f12);
  }
  if (ob > 0 && vb > 0) {
    ss::ucc_f12_ss_res_Inputs in{};
    in.c_ss = st.d_c_bb.data();
    in.t1 = st.d_t1b.data();
    in.v_ss = st.d_v_bb.data();
    in.v_vo_ss = st.d_v_vo_bb.data();
    const auto out = ss::run_ucc_f12_ss_res_cuda(ob, vb, in, st.d_arena.data(), st.d_arena.size(),
                                                 st.ctx.blas_ctx.handle(), st.ctx.stream,
                                                 st.ctx.d_nonfinite.data());
    work_acc += ss::ucc_f12_ss_res_contraction_work(ob, vb);
    dl_add(r1b, out.r1_f12);
    dl_add(r2bb, out.r2_f12);
  }
  if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
    ab::ucc_f12_ab_res_Inputs in{};
    in.c_ab = st.d_c_ab.data();
    in.t1a = st.d_t1a.data();
    in.t1b = st.d_t1b.data();
    in.v_ab = st.d_v_ab.data();
    in.v_ov_ab = st.d_v_ov_ab.data();
    in.v_vo_ab = st.d_v_vo_ab.data();
    const auto out = ab::run_ucc_f12_ab_res_cuda(oa, ob, va, vb, in, st.d_arena.data(),
                                                 st.d_arena.size(), st.ctx.blas_ctx.handle(),
                                                 st.ctx.stream, st.ctx.d_nonfinite.data());
    work_acc += ab::ucc_f12_ab_res_contraction_work(oa, ob, va, vb);
    dl_add(r1a, out.r1a_f12);
    dl_add(r1b, out.r1b_f12);
    dl_add(r2ab, out.r2ab_f12);
  }
  check_cuda(cudaStreamSynchronize(st.ctx.stream), "UhfF12CouplingCudaEvaluator::eval_res sync");
  entry_guard.dismiss();
}

void UhfF12CouplingCudaEvaluator::eval_ene(
    std::span<const double> t1a, std::span<const double> t1b, std::span<const double> t2aa,
    std::span<const double> t2ab, std::span<const double> t2bb, bool do_vjp, double& e_c_out,
    double& e_v_out, double& e_s_out, std::vector<double>* grad_t1a, std::vector<double>* grad_t1b,
    std::vector<double>* grad_t2aa, std::vector<double>* grad_t2ab, std::vector<double>* grad_t2bb,
    std::vector<double>* bar_c_aa, std::vector<double>* bar_c_bb, std::vector<double>* bar_c_ab,
    std::vector<double>* bar_v_aa, std::vector<double>* bar_v_bb, std::vector<double>* bar_v_ab,
    std::vector<double>* bar_v_vo_aa, std::vector<double>* bar_v_vo_bb,
    std::vector<double>* bar_v_vo_ab, std::vector<double>* bar_v_ov_ab, std::size_t& work_acc) {
  namespace ss = generativeqc::f12::ucc_f12_ss_cuda_aot;
  namespace ab = generativeqc::f12::ucc_f12_ab_cuda_aot;
  auto& st = *impl_;
  const std::size_t oa = st.oa, ob = st.ob, va = st.va, vb = st.vb;
  std::size_t need = 0;
  if (oa > 0 && va > 0) {
    need = std::max(need, ss::ucc_f12_ss_ene_arena_elements(oa, va));
    if (do_vjp) need = std::max(need, ss::ucc_f12_ss_ene_vjp_arena_elements(oa, va));
  }
  if (ob > 0 && vb > 0) {
    need = std::max(need, ss::ucc_f12_ss_ene_arena_elements(ob, vb));
    if (do_vjp) need = std::max(need, ss::ucc_f12_ss_ene_vjp_arena_elements(ob, vb));
  }
  if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
    need = std::max(need, ab::ucc_f12_ab_ene_arena_elements(oa, ob, va, vb));
    if (do_vjp) need = std::max(need, ab::ucc_f12_ab_ene_vjp_arena_elements(oa, ob, va, vb));
  }
  st.d_arena.ensure_capacity(need);
  StreamSyncOnUnwind entry_guard(st.ctx.stream);
  if (!t1a.empty()) upload_into(st.d_t1a, t1a, st.ctx.stream);
  if (!t1b.empty()) upload_into(st.d_t1b, t1b, st.ctx.stream);
  if (!t2aa.empty()) upload_into(st.d_t2aa, t2aa, st.ctx.stream);
  if (!t2ab.empty()) upload_into(st.d_t2ab, t2ab, st.ctx.stream);
  if (!t2bb.empty()) upload_into(st.d_t2bb, t2bb, st.ctx.stream);

  auto dl_add_opt = [&](std::vector<double>* dst, const double* d_src) {
    if (dst == nullptr || dst->empty()) return;
    std::vector<double> tmp(dst->size(), 0.0);
    StreamSyncOnUnwind dl_guard(st.ctx.stream);
    download_into(tmp, d_src, st.ctx.stream);
    st.ctx.sync_and_check_finite("UhfF12CouplingCudaEvaluator::eval_ene(vjp)");
    dl_guard.dismiss();
    for (std::size_t k = 0; k < dst->size(); ++k) (*dst)[k] += tmp[k];
  };
  auto dl_scalar_add = [&](double& dst, const double* d_src) {
    double v = 0.0;
    StreamSyncOnUnwind dl_guard(st.ctx.stream);
    check_cuda(cudaMemcpyAsync(&v, d_src, sizeof(double), cudaMemcpyDeviceToHost, st.ctx.stream),
               "D2H scalar");
    st.ctx.sync_and_check_finite("UhfF12CouplingCudaEvaluator::eval_ene");
    dl_guard.dismiss();
    dst += v;
  };

  if (oa > 0 && va > 0) {
    ss::ucc_f12_ss_ene_Inputs ein{};
    ein.c_ss = st.d_c_aa.data();
    ein.t1 = st.d_t1a.data();
    ein.t2 = st.d_t2aa.data();
    ein.v_ss = st.d_v_aa.data();
    ein.v_vo_ss = st.d_v_vo_aa.data();
    const auto eout = ss::run_ucc_f12_ss_ene_cuda(oa, va, ein, st.d_arena.data(), st.d_arena.size(),
                                                  st.ctx.blas_ctx.handle(), st.ctx.stream,
                                                  st.ctx.d_nonfinite.data());
    work_acc += ss::ucc_f12_ss_ene_contraction_work(oa, va);
    dl_scalar_add(e_c_out, eout.e_c);
    dl_scalar_add(e_v_out, eout.e_v);
    dl_scalar_add(e_s_out, eout.e_s);
    if (do_vjp) {
      ss::ucc_f12_ss_ene_vjp_Inputs vin{};
      vin.bar_e_c = st.d_one.data();
      vin.bar_e_s = st.d_one.data();
      vin.bar_e_v = st.d_one.data();
      vin.c_ss = st.d_c_aa.data();
      vin.t1 = st.d_t1a.data();
      vin.t2 = st.d_t2aa.data();
      vin.v_ss = st.d_v_aa.data();
      vin.v_vo_ss = st.d_v_vo_aa.data();
      const auto vout = ss::run_ucc_f12_ss_ene_vjp_cuda(oa, va, vin, st.d_arena.data(),
                                                        st.d_arena.size(), st.ctx.blas_ctx.handle(),
                                                        st.ctx.stream, st.ctx.d_nonfinite.data());
      work_acc += ss::ucc_f12_ss_ene_vjp_contraction_work(oa, va);
      dl_add_opt(grad_t1a, vout.bar_t1);
      dl_add_opt(grad_t2aa, vout.bar_t2);
      dl_add_opt(bar_c_aa, vout.bar_c_ss);
      dl_add_opt(bar_v_aa, vout.bar_v_ss);
      dl_add_opt(bar_v_vo_aa, vout.bar_v_vo_ss);
    }
  }
  if (ob > 0 && vb > 0) {
    ss::ucc_f12_ss_ene_Inputs ein{};
    ein.c_ss = st.d_c_bb.data();
    ein.t1 = st.d_t1b.data();
    ein.t2 = st.d_t2bb.data();
    ein.v_ss = st.d_v_bb.data();
    ein.v_vo_ss = st.d_v_vo_bb.data();
    const auto eout = ss::run_ucc_f12_ss_ene_cuda(ob, vb, ein, st.d_arena.data(), st.d_arena.size(),
                                                  st.ctx.blas_ctx.handle(), st.ctx.stream,
                                                  st.ctx.d_nonfinite.data());
    work_acc += ss::ucc_f12_ss_ene_contraction_work(ob, vb);
    dl_scalar_add(e_c_out, eout.e_c);
    dl_scalar_add(e_v_out, eout.e_v);
    dl_scalar_add(e_s_out, eout.e_s);
    if (do_vjp) {
      ss::ucc_f12_ss_ene_vjp_Inputs vin{};
      vin.bar_e_c = st.d_one.data();
      vin.bar_e_s = st.d_one.data();
      vin.bar_e_v = st.d_one.data();
      vin.c_ss = st.d_c_bb.data();
      vin.t1 = st.d_t1b.data();
      vin.t2 = st.d_t2bb.data();
      vin.v_ss = st.d_v_bb.data();
      vin.v_vo_ss = st.d_v_vo_bb.data();
      const auto vout = ss::run_ucc_f12_ss_ene_vjp_cuda(ob, vb, vin, st.d_arena.data(),
                                                        st.d_arena.size(), st.ctx.blas_ctx.handle(),
                                                        st.ctx.stream, st.ctx.d_nonfinite.data());
      work_acc += ss::ucc_f12_ss_ene_vjp_contraction_work(ob, vb);
      dl_add_opt(grad_t1b, vout.bar_t1);
      dl_add_opt(grad_t2bb, vout.bar_t2);
      dl_add_opt(bar_c_bb, vout.bar_c_ss);
      dl_add_opt(bar_v_bb, vout.bar_v_ss);
      dl_add_opt(bar_v_vo_bb, vout.bar_v_vo_ss);
    }
  }
  if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
    ab::ucc_f12_ab_ene_Inputs ein{};
    ein.c_ab = st.d_c_ab.data();
    ein.t1a = st.d_t1a.data();
    ein.t1b = st.d_t1b.data();
    ein.t2ab = st.d_t2ab.data();
    ein.v_ab = st.d_v_ab.data();
    ein.v_ov_ab = st.d_v_ov_ab.data();
    ein.v_vo_ab = st.d_v_vo_ab.data();
    const auto eout = ab::run_ucc_f12_ab_ene_cuda(oa, ob, va, vb, ein, st.d_arena.data(),
                                                  st.d_arena.size(), st.ctx.blas_ctx.handle(),
                                                  st.ctx.stream, st.ctx.d_nonfinite.data());
    work_acc += ab::ucc_f12_ab_ene_contraction_work(oa, ob, va, vb);
    dl_scalar_add(e_c_out, eout.e_c);
    dl_scalar_add(e_v_out, eout.e_v);
    dl_scalar_add(e_s_out, eout.e_s);
    if (do_vjp) {
      ab::ucc_f12_ab_ene_vjp_Inputs vin{};
      vin.bar_e_c = st.d_one.data();
      vin.bar_e_s = st.d_one.data();
      vin.bar_e_v = st.d_one.data();
      vin.c_ab = st.d_c_ab.data();
      vin.t1a = st.d_t1a.data();
      vin.t1b = st.d_t1b.data();
      vin.t2ab = st.d_t2ab.data();
      vin.v_ab = st.d_v_ab.data();
      vin.v_ov_ab = st.d_v_ov_ab.data();
      vin.v_vo_ab = st.d_v_vo_ab.data();
      const auto vout = ab::run_ucc_f12_ab_ene_vjp_cuda(oa, ob, va, vb, vin, st.d_arena.data(),
                                                        st.d_arena.size(), st.ctx.blas_ctx.handle(),
                                                        st.ctx.stream, st.ctx.d_nonfinite.data());
      work_acc += ab::ucc_f12_ab_ene_vjp_contraction_work(oa, ob, va, vb);
      dl_add_opt(grad_t1a, vout.bar_t1a);
      dl_add_opt(grad_t1b, vout.bar_t1b);
      dl_add_opt(grad_t2ab, vout.bar_t2ab);
      dl_add_opt(bar_c_ab, vout.bar_c_ab);
      dl_add_opt(bar_v_ab, vout.bar_v_ab);
      dl_add_opt(bar_v_vo_ab, vout.bar_v_vo_ab);
      dl_add_opt(bar_v_ov_ab, vout.bar_v_ov_ab);
    }
  }
  check_cuda(cudaStreamSynchronize(st.ctx.stream), "UhfF12CouplingCudaEvaluator::eval_ene sync");
  entry_guard.dismiss();
}

void UhfF12CouplingCudaEvaluator::eval_res_vjp(
    std::span<const double> t1a, std::span<const double> t1b, std::span<const double> l1a,
    std::span<const double> l1b, std::span<const double> l2aa, std::span<const double> l2ab,
    std::span<const double> l2bb, std::vector<double>* bt1a, std::vector<double>* bt1b,
    std::vector<double>* bc_aa, std::vector<double>* bc_bb, std::vector<double>* bc_ab,
    std::vector<double>* bv_aa, std::vector<double>* bv_bb, std::vector<double>* bv_ab,
    std::vector<double>* bv_vo_aa, std::vector<double>* bv_vo_bb, std::vector<double>* bv_vo_ab,
    std::vector<double>* bv_ov_ab, std::size_t& work_acc) {
  namespace ss = generativeqc::f12::ucc_f12_ss_cuda_aot;
  namespace ab = generativeqc::f12::ucc_f12_ab_cuda_aot;
  auto& st = *impl_;
  const std::size_t oa = st.oa, ob = st.ob, va = st.va, vb = st.vb;
  std::size_t need = 0;
  if (oa > 0 && va > 0) need = std::max(need, ss::ucc_f12_ss_res_vjp_arena_elements(oa, va));
  if (ob > 0 && vb > 0) need = std::max(need, ss::ucc_f12_ss_res_vjp_arena_elements(ob, vb));
  if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
    need = std::max(need, ab::ucc_f12_ab_res_vjp_arena_elements(oa, ob, va, vb));
  }
  st.d_arena.ensure_capacity(need);
  StreamSyncOnUnwind entry_guard(st.ctx.stream);
  if (!t1a.empty()) upload_into(st.d_t1a, t1a, st.ctx.stream);
  if (!t1b.empty()) upload_into(st.d_t1b, t1b, st.ctx.stream);
  if (!l1a.empty()) upload_into(st.d_l1a, l1a, st.ctx.stream);
  if (!l1b.empty()) upload_into(st.d_l1b, l1b, st.ctx.stream);
  if (!l2aa.empty()) upload_into(st.d_l2aa, l2aa, st.ctx.stream);
  if (!l2ab.empty()) upload_into(st.d_l2ab, l2ab, st.ctx.stream);
  if (!l2bb.empty()) upload_into(st.d_l2bb, l2bb, st.ctx.stream);

  auto dl_add_opt = [&](std::vector<double>* dst, const double* d_src) {
    if (dst == nullptr || dst->empty()) return;
    std::vector<double> tmp(dst->size(), 0.0);
    StreamSyncOnUnwind dl_guard(st.ctx.stream);
    download_into(tmp, d_src, st.ctx.stream);
    st.ctx.sync_and_check_finite("UhfF12CouplingCudaEvaluator::eval_res_vjp");
    dl_guard.dismiss();
    for (std::size_t k = 0; k < dst->size(); ++k) (*dst)[k] += tmp[k];
  };

  if (oa > 0 && va > 0) {
    ss::ucc_f12_ss_res_vjp_Inputs vin{};
    vin.bar_r1_f12 = st.d_l1a.data();
    vin.bar_r2_f12 = st.d_l2aa.data();
    vin.t1 = st.d_t1a.data();
    vin.v_vo_ss = st.d_v_vo_aa.data();
    const auto vout = ss::run_ucc_f12_ss_res_vjp_cuda(oa, va, vin, st.d_arena.data(),
                                                      st.d_arena.size(), st.ctx.blas_ctx.handle(),
                                                      st.ctx.stream, st.ctx.d_nonfinite.data());
    work_acc += ss::ucc_f12_ss_res_vjp_contraction_work(oa, va);
    dl_add_opt(bt1a, vout.bar_t1);
    dl_add_opt(bc_aa, vout.bar_c_ss);
    dl_add_opt(bv_aa, vout.bar_v_ss);
    dl_add_opt(bv_vo_aa, vout.bar_v_vo_ss);
  }
  if (ob > 0 && vb > 0) {
    ss::ucc_f12_ss_res_vjp_Inputs vin{};
    vin.bar_r1_f12 = st.d_l1b.data();
    vin.bar_r2_f12 = st.d_l2bb.data();
    vin.t1 = st.d_t1b.data();
    vin.v_vo_ss = st.d_v_vo_bb.data();
    const auto vout = ss::run_ucc_f12_ss_res_vjp_cuda(ob, vb, vin, st.d_arena.data(),
                                                      st.d_arena.size(), st.ctx.blas_ctx.handle(),
                                                      st.ctx.stream, st.ctx.d_nonfinite.data());
    work_acc += ss::ucc_f12_ss_res_vjp_contraction_work(ob, vb);
    dl_add_opt(bt1b, vout.bar_t1);
    dl_add_opt(bc_bb, vout.bar_c_ss);
    dl_add_opt(bv_bb, vout.bar_v_ss);
    dl_add_opt(bv_vo_bb, vout.bar_v_vo_ss);
  }
  if (oa > 0 && ob > 0 && va > 0 && vb > 0) {
    ab::ucc_f12_ab_res_vjp_Inputs vin{};
    vin.bar_r1a_f12 = st.d_l1a.data();
    vin.bar_r1b_f12 = st.d_l1b.data();
    vin.bar_r2ab_f12 = st.d_l2ab.data();
    vin.t1a = st.d_t1a.data();
    vin.t1b = st.d_t1b.data();
    vin.v_ov_ab = st.d_v_ov_ab.data();
    vin.v_vo_ab = st.d_v_vo_ab.data();
    const auto vout = ab::run_ucc_f12_ab_res_vjp_cuda(oa, ob, va, vb, vin, st.d_arena.data(),
                                                      st.d_arena.size(), st.ctx.blas_ctx.handle(),
                                                      st.ctx.stream, st.ctx.d_nonfinite.data());
    work_acc += ab::ucc_f12_ab_res_vjp_contraction_work(oa, ob, va, vb);
    dl_add_opt(bt1a, vout.bar_t1a);
    dl_add_opt(bt1b, vout.bar_t1b);
    dl_add_opt(bc_ab, vout.bar_c_ab);
    dl_add_opt(bv_ab, vout.bar_v_ab);
    dl_add_opt(bv_vo_ab, vout.bar_v_vo_ab);
    dl_add_opt(bv_ov_ab, vout.bar_v_ov_ab);
  }
  check_cuda(cudaStreamSynchronize(st.ctx.stream),
             "UhfF12CouplingCudaEvaluator::eval_res_vjp sync");
  entry_guard.dismiss();
}

}  // namespace generativeqc::f12::detail
