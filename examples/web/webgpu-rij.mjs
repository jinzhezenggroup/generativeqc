/**
 * Resident-VRAM WebGPU Metric-Orthonormalized Screened FP32 Incremental RI-J Engine.
 *
 * Accelerates large-molecule pure-Coulomb density fitting (RI-J) during SCF:
 *   1. Streams the Cauchy-Schwarz-screened upper-triangular three-center matrix
 *      A[nPairs, naux] in bounded Dekker double-single [hi, lo] chunks (<= 8 MiB
 *      per chunk, zero full-tensor WASM32 RAM spike) ONCE per geometry.
 *   2. On the GPU, multiplies each chunk by the Coulomb metric inverse square
 *      root R = M^(-1/2) in Dekker double-single (~48-bit) precision via
 *      RIJ_ORTHO_CHUNK_DS_WGSL BEFORE rounding to FP32:
 *        B[pairOffset + r, c] = f32(sum_p A_ds[r, p] * R_ds[p, c]).
 *      Metric orthonormalization eliminates Coulomb-metric condition-number
 *      amplification (kappa(M) ~ 1e5-1e6 -> sqrt(kappa(M)) ~ 1e2), reducing
 *      FP32 contraction error by > 30x AND eliminating the CPU metric solve!
 *   3. On every subsequent SCF iteration, evaluates incremental Coulomb updates
 *      J[D] = J[D_ref] + J[ΔD] in a SINGLE GPU round-trip (one command buffer,
 *      one submit, one mapAsync):
 *        Pass 1 (RIJ_GAMMA_F32_WGSL):          partials[s, Q] = sum_{k in s} B[k, Q] * ΔD_pair[k]
 *        Pass 2 (RIJ_REDUCE_STRIPES_F32_WGSL): q[Q] = sum_s partials[s, Q] (Knuth two_sum)
 *        Pass 3 (RIJ_POT_F32_WGSL):            ΔJ_pair[k] = sum_Q B[k, Q] * q[Q]
 *      Because ΔD = D - D_ref shrinks geometrically with exact FP64 CPU anchors
 *      as SCF tightens, FP32 contraction error O(1e-7 * ||ΔD||) drops below
 *      1e-13 Ha at convergence!
 *
 * WebGPU 1.0 & Mobile Safety Invariants:
 *   - Every shader uses <= 3 storage buffers (<= 8 limit) and <= 8 KiB
 *     workgroup memory (<= 16 KiB limit).
 *   - Pass 3 uses a 2D workgroup grid (wx <= 65535, wy) so nPairs > 65535
 *     (e.g. 56-atom C18H38 with 70,069 screened pairs) stays within WebGPU's
 *     maxComputeWorkgroupsPerDimension = 65535.
 *   - Explicit VRAM budget check (`maxRijVramBytes`, clamped to device limits
 *     on both desktop and mobile/iOS) fails closed cleanly to CPU streaming
 *     MARI-J before building any integrals.
 *   - Supports both Dekker DS orthonormalization (`RIJ_ORTHO_CHUNK_DS_WGSL`) on
 *     discrete GPUs and fast pure-FP32 orthonormalization
 *     (`RIJ_ORTHO_CHUNK_F32_WGSL`, 4 KiB workgroup storage, 2x smaller staging
 *     buffers) on mobile/iGPU devices where Dekker DS is disabled.
 *   - Temporary orthonormalization buffers (A_chunk, R) are destroyed
 *     immediately in finishUpload() after the one-time setup completes.
 */

import {DEKKER_XC_DS_WGSL_HELPERS, GEMM_64X64_F32_WGSL} from "./webgpu-xc.mjs";

const BUF_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
};

const MAP_READ = 0x0001;

// ---------------------------------------------------------------------------
// WGSL Compute Shaders (WebGPU 1.0 compliant: <= 3 storage bufs, <= 8 KiB)
// ---------------------------------------------------------------------------

/**
 * Fast pure-FP32 chunk orthonormalization for mobile/iGPU devices where Dekker
 * DS is disabled:
 *   b_mat[(pair_offset + r) * naux + c] = sum_k a_chunk_f32[r, k] * r_f32[k, c]
 *
 * 2x2 register-blocked 32x32x16 shared-memory tiled FP32 GEMM:
 *   - Workgroup storage: 2 * 512 * 4 B = 4 KiB (<= 16 KiB WebGPU 1.0 minimum).
 *   - Storage buffers: 3 (<= 8 WebGPU 1.0 minimum).
 */
export const RIJ_ORTHO_CHUNK_F32_WGSL = /* wgsl */ `
struct RijOrthoF32Params {
  pair_offset: u32,
  pair_count: u32,
  naux: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> params: RijOrthoF32Params;
@group(0) @binding(1) var<storage, read> a_chunk_f32: array<f32>;
@group(0) @binding(2) var<storage, read> r_f32: array<f32>;
@group(0) @binding(3) var<storage, read_write> b_mat: array<f32>;

var<workgroup> sh_a: array<f32, 512>; // 32 x 16
var<workgroup> sh_r: array<f32, 512>; // 16 x 32

@compute @workgroup_size(16, 16, 1)
fn rij_ortho_chunk_f32(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let tid: u32 = lid.y * 16u + lid.x;
  let row_base: u32 = wg_id.y * 32u;
  let col_base: u32 = wg_id.x * 32u;
  let naux: u32 = params.naux;
  let pair_count: u32 = params.pair_count;

  var acc00: f32 = 0.0;
  var acc01: f32 = 0.0;
  var acc10: f32 = 0.0;
  var acc11: f32 = 0.0;

  let num_k_tiles: u32 = (naux + 15u) / 16u;
  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k0: u32 = kt * 16u;

    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
      let lin: u32 = tid + s * 256u;
      let a_r: u32 = lin >> 4u;
      let a_k: u32 = lin & 15u;
      let g_r: u32 = row_base + a_r;
      let g_k: u32 = k0 + a_k;
      var va: f32 = 0.0;
      if (g_r < pair_count && g_k < naux) {
        va = a_chunk_f32[g_r * naux + g_k];
      }
      sh_a[lin] = va;

      let r_k: u32 = lin >> 5u;
      let r_c: u32 = lin & 31u;
      let gr_k: u32 = k0 + r_k;
      let gr_c: u32 = col_base + r_c;
      var vr: f32 = 0.0;
      if (gr_k < naux && gr_c < naux) {
        vr = r_f32[gr_k * naux + gr_c];
      }
      sh_r[lin] = vr;
    }
    workgroupBarrier();

    let lr0: u32 = lid.y * 2u;
    let lc0: u32 = lid.x * 2u;
    for (var k: u32 = 0u; k < 16u; k = k + 1u) {
      let a0: f32 = sh_a[lr0 * 16u + k];
      let a1: f32 = sh_a[(lr0 + 1u) * 16u + k];
      let r0: f32 = sh_r[k * 32u + lc0];
      let r1: f32 = sh_r[k * 32u + lc0 + 1u];
      acc00 = fma(a0, r0, acc00);
      acc01 = fma(a0, r1, acc01);
      acc10 = fma(a1, r0, acc10);
      acc11 = fma(a1, r1, acc11);
    }
    workgroupBarrier();
  }

  let out_r0: u32 = row_base + lid.y * 2u;
  let out_c0: u32 = col_base + lid.x * 2u;
  if (out_r0 < pair_count && out_c0 < naux) {
    b_mat[(params.pair_offset + out_r0) * naux + out_c0] = acc00;
  }
  if (out_r0 < pair_count && (out_c0 + 1u) < naux) {
    b_mat[(params.pair_offset + out_r0) * naux + out_c0 + 1u] = acc01;
  }
  if ((out_r0 + 1u) < pair_count && out_c0 < naux) {
    b_mat[(params.pair_offset + out_r0 + 1u) * naux + out_c0] = acc10;
  }
  if ((out_r0 + 1u) < pair_count && (out_c0 + 1u) < naux) {
    b_mat[(params.pair_offset + out_r0 + 1u) * naux + out_c0 + 1u] = acc11;
  }
}
`;

/**
 * One-time chunk orthonormalization in Dekker Double-Single (~48-bit):
 *   b_mat[(pair_offset + r) * naux + c] = f32(sum_k a_chunk_ds[r, k] * r_ds[k, c])
 *
 * 2x2 register-blocked 32x32x16 shared-memory tiled GEMM:
 *   - Workgroup storage: 2 * 512 * 8 B = 8 KiB (<= 16 KiB WebGPU 1.0 minimum).
 *   - Storage buffers: 3 (<= 8 WebGPU 1.0 minimum).
 */
export const RIJ_ORTHO_CHUNK_DS_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct RijOrthoParams {
  pair_offset: u32,
  pair_count: u32,
  naux: u32,
  zero_mask: u32,
};

@group(0) @binding(0) var<uniform> params: RijOrthoParams;
@group(0) @binding(1) var<storage, read> a_chunk_ds: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> r_ds: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> b_mat: array<f32>;

var<workgroup> sh_a: array<vec2<f32>, 512>; // 32 x 16
var<workgroup> sh_r: array<vec2<f32>, 512>; // 16 x 32

@compute @workgroup_size(16, 16, 1)
fn rij_ortho_chunk_ds(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let z: u32 = params.zero_mask;
  let tid: u32 = lid.y * 16u + lid.x;
  let row_base: u32 = wg_id.y * 32u;
  let col_base: u32 = wg_id.x * 32u;
  let naux: u32 = params.naux;
  let pair_count: u32 = params.pair_count;
  let zero_ds: vec2<f32> = vec2<f32>(0.0, 0.0);

  var acc00: vec2<f32> = zero_ds;
  var acc01: vec2<f32> = zero_ds;
  var acc10: vec2<f32> = zero_ds;
  var acc11: vec2<f32> = zero_ds;

  let num_k_tiles: u32 = (naux + 15u) / 16u;
  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k0: u32 = kt * 16u;

    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
      let lin: u32 = tid + s * 256u;
      let a_r: u32 = lin >> 4u;
      let a_k: u32 = lin & 15u;
      let g_r: u32 = row_base + a_r;
      let g_k: u32 = k0 + a_k;
      var va: vec2<f32> = zero_ds;
      if (g_r < pair_count && g_k < naux) {
        va = a_chunk_ds[g_r * naux + g_k];
      }
      sh_a[lin] = va;

      let r_k: u32 = lin >> 5u;
      let r_c: u32 = lin & 31u;
      let gr_k: u32 = k0 + r_k;
      let gr_c: u32 = col_base + r_c;
      var vr: vec2<f32> = zero_ds;
      if (gr_k < naux && gr_c < naux) {
        vr = r_ds[gr_k * naux + gr_c];
      }
      sh_r[lin] = vr;
    }
    workgroupBarrier();

    let lr0: u32 = lid.y * 2u;
    let lc0: u32 = lid.x * 2u;
    for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
      let a0: vec2<f32> = sh_a[lr0 * 16u + kk];
      let a1: vec2<f32> = sh_a[(lr0 + 1u) * 16u + kk];
      let r0: vec2<f32> = sh_r[kk * 32u + lc0];
      let r1: vec2<f32> = sh_r[kk * 32u + lc0 + 1u];
      acc00 = ds_add(acc00, ds_mul(a0, r0, z), z);
      acc01 = ds_add(acc01, ds_mul(a0, r1, z), z);
      acc10 = ds_add(acc10, ds_mul(a1, r0, z), z);
      acc11 = ds_add(acc11, ds_mul(a1, r1, z), z);
    }
    workgroupBarrier();
  }

  let r0: u32 = row_base + lid.y * 2u;
  let c0: u32 = col_base + lid.x * 2u;
  if (r0 < pair_count && c0 < naux) {
    b_mat[(params.pair_offset + r0) * naux + c0] = acc00.x + acc00.y;
  }
  if (r0 < pair_count && c0 + 1u < naux) {
    b_mat[(params.pair_offset + r0) * naux + c0 + 1u] = acc01.x + acc01.y;
  }
  if (r0 + 1u < pair_count && c0 < naux) {
    b_mat[(params.pair_offset + r0 + 1u) * naux + c0] = acc10.x + acc10.y;
  }
  if (r0 + 1u < pair_count && c0 + 1u < naux) {
    b_mat[(params.pair_offset + r0 + 1u) * naux + c0 + 1u] = acc11.x + acc11.y;
  }
}
`;

/**
 * Pass 1: Striped coalesced transpose GEMV (supports multi-slab sharded B):
 *   partials[(stripe_offset + stripe) * naux + p] =
 *     sum_{k = k0}^{k1 - 1} B_slab[k * naux + p] * d_pair[d_pair_offset + k]
 *
 * Each workgroup (wg_p, stripe) processes 64 contiguous auxiliary indices `p`
 * for 100% coalesced reads across the inner dimension of row-major B_slab[nPairs, naux],
 * broadcasting scalar d_pair[d_pair_offset + k] across all 64 lanes.
 */
export const RIJ_GAMMA_F32_WGSL = /* wgsl */ `
struct RijGammaParams {
  n_pairs: u32,
  naux: u32,
  n_stripes: u32,
  d_pair_offset: u32,
  stripe_offset: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: RijGammaParams;
@group(0) @binding(1) var<storage, read> b_mat: array<f32>;
@group(0) @binding(2) var<storage, read> d_pair: array<f32>;
@group(0) @binding(3) var<storage, read_write> partials: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn rij_gamma_f32(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let p: u32 = wg_id.x * 64u + lid.x;
  let stripe: u32 = wg_id.y;
  if (p >= params.naux || stripe >= params.n_stripes) {
    return;
  }
  let n_pairs: u32 = params.n_pairs;
  let naux: u32 = params.naux;
  let d_off: u32 = params.d_pair_offset;
  let chunk: u32 = (n_pairs + params.n_stripes - 1u) / params.n_stripes;
  let k0: u32 = stripe * chunk;
  let k1: u32 = min(n_pairs, k0 + chunk);

  var acc0: f32 = 0.0;
  var acc1: f32 = 0.0;
  var k: u32 = k0;
  var row_off: u32 = k * naux + p;
  let stride2: u32 = 2u * naux;
  while (k + 1u < k1) {
    let d0: f32 = d_pair[d_off + k];
    let d1: f32 = d_pair[d_off + k + 1u];
    acc0 = fma(b_mat[row_off], d0, acc0);
    acc1 = fma(b_mat[row_off + naux], d1, acc1);
    k = k + 2u;
    row_off = row_off + stride2;
  }
  if (k < k1) {
    acc0 = fma(b_mat[row_off], d_pair[d_off + k], acc0);
  }
  partials[(params.stripe_offset + stripe) * naux + p] = acc0 + acc1;
}
`;

/**
 * Pass 2: In-GPU stripe reduction with Knuth two_sum compensated summation:
 *   q_vec[p] = sum_{stripe = 0}^{n_stripes - 1} partials[stripe * naux + p]
 *
 * Eliminates host readback between Pass 1 and Pass 3 so the entire RI-J
 * contraction executes in ONE command buffer and ONE mapAsync round-trip.
 */
export const RIJ_REDUCE_STRIPES_F32_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct RijReduceParams {
  naux: u32,
  n_stripes: u32,
  zero_mask: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: RijReduceParams;
@group(0) @binding(1) var<storage, read> partials: array<f32>;
@group(0) @binding(2) var<storage, read_write> q_vec: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn rij_reduce_stripes_f32(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let p: u32 = wg_id.x * 64u + lid.x;
  if (p >= params.naux) {
    return;
  }
  let z: u32 = params.zero_mask;
  let naux: u32 = params.naux;
  var acc: vec2<f32> = vec2<f32>(0.0, 0.0);
  for (var s: u32 = 0u; s < params.n_stripes; s = s + 1u) {
    acc = ds_add(acc, vec2<f32>(partials[s * naux + p], 0.0), z);
  }
  q_vec[p] = acc.x + acc.y;
}
`;

/**
 * Pass 3: Coalesced row dot-product GEMV (supports multi-slab sharded B):
 *   j_pair[j_pair_offset + k] = sum_{p = 0}^{naux - 1} B_slab[k * naux + p] * q_vec[p]
 *
 * Uses a 2D workgroup grid (row_idx = wg_id.y * grid_x + wg_id.x) so large
 * molecules with nPairs > 65535 stay strictly inside WebGPU 1.0's 65535
 * workgroup-per-dimension limit. Each 64-thread workgroup streams one row
 * with coalesced stride-64 reads and a 256-byte shared-memory tree reduction.
 */
export const RIJ_POT_F32_WGSL = /* wgsl */ `
struct RijPotParams {
  n_pairs: u32,
  naux: u32,
  grid_x: u32,
  j_pair_offset: u32,
};

@group(0) @binding(0) var<uniform> params: RijPotParams;
@group(0) @binding(1) var<storage, read> b_mat: array<f32>;
@group(0) @binding(2) var<storage, read> q_vec: array<f32>;
@group(0) @binding(3) var<storage, read_write> j_pair: array<f32>;

var<workgroup> sh_dot: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn rij_pot_f32(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let k: u32 = wg_id.y * params.grid_x + wg_id.x;
  let tid: u32 = lid.x;
  var acc: f32 = 0.0;
  if (k < params.n_pairs) {
    let naux: u32 = params.naux;
    let base: u32 = k * naux;
    var p: u32 = tid;
    while (p < naux) {
      acc = fma(b_mat[base + p], q_vec[p], acc);
      p = p + 64u;
    }
  }
  sh_dot[tid] = acc;
  workgroupBarrier();

  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      sh_dot[tid] = sh_dot[tid] + sh_dot[tid + s];
    }
    workgroupBarrier();
  }

  if (tid == 0u && k < params.n_pairs) {
    j_pair[params.j_pair_offset + k] = sh_dot[0u];
  }
}
`;

/**
 * Unpack one Q-batch of screened symmetric upper-triangular B_slab[slab_pairs, naux]
 * into dense symmetric matrices B_dense_batch[q_count, nbf, nbf] for tiled RI-K GEMM.
 *
 * Each unique (mu, nu) with mu <= nu appears at most once across all B slabs, so
 * scattering to (dq, mu, nu) and (dq, nu, mu) is 100% race-free. Uses 16x16 workgroups
 * with lid.x along dq for coalesced reads across the inner naux dimension of B_slab.
 * Storage buffers: 3 (<= 8 WebGPU 1.0 minimum), workgroup memory: 0 B.
 */
export const RIK_UNPACK_SLAB_Q_BATCH_F32_WGSL = /* wgsl */ `
struct RikUnpackParams {
  slab_pairs: u32,
  naux: u32,
  nbf: u32,
  q_offset: u32,
  q_count: u32,
  pair_offset: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: RikUnpackParams;
@group(0) @binding(1) var<storage, read> b_slab: array<f32>;
@group(0) @binding(2) var<storage, read> packed_pairs: array<u32>;
@group(0) @binding(3) var<storage, read_write> b_dense_batch: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn rik_unpack_slab_q_batch_f32(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let dq: u32 = wg_id.x * 16u + lid.x;
  let k: u32 = wg_id.y * 16u + lid.y;
  if (dq >= params.q_count || k >= params.slab_pairs) {
    return;
  }
  let q: u32 = params.q_offset + dq;
  let val: f32 = b_slab[k * params.naux + q];
  let packed: u32 = packed_pairs[params.pair_offset + k];
  let mu: u32 = packed >> 16u;
  let nu: u32 = packed & 0xffffu;
  let nbf: u32 = params.nbf;
  let q_base: u32 = dq * nbf * nbf;
  b_dense_batch[q_base + mu * nbf + nu] = val;
  if (mu != nu) {
    b_dense_batch[q_base + nu * nbf + mu] = val;
  }
}
`;

/**
 * Rearrange half-transformed RI-K tensor W[q_count, nbf, rank] -> W_t[nbf, q_count * rank]
 * so the final exchange accumulation K += alpha * W_t * W_t^T is a single 64x64 tiled GEMM.
 * Storage buffers: 2 (<= 8 WebGPU 1.0 minimum), workgroup memory: 0 B.
 */
export const RIK_TRANSPOSE_W_F32_WGSL = /* wgsl */ `
struct RikTransposeParams {
  q_count: u32,
  nbf: u32,
  rank: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> params: RikTransposeParams;
@group(0) @binding(1) var<storage, read> w_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> w_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn rik_transpose_w_f32(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let col: u32 = wg_id.x * 16u + lid.x;
  let mu: u32 = wg_id.y * 16u + lid.y;
  let cols: u32 = params.q_count * params.rank;
  if (col >= cols || mu >= params.nbf) {
    return;
  }
  let dq: u32 = col / params.rank;
  let r: u32 = col - dq * params.rank;
  w_out[mu * cols + col] = w_in[(dq * params.nbf + mu) * params.rank + r];
}
`;

function align4(bytes) {
  return Math.max(4, Math.ceil(bytes / 4) * 4);
}

function align256(bytes) {
  return Math.max(256, Math.ceil(bytes / 256) * 256);
}

/**
 * Pure-JS reference mirror of signed-factor RI-K exchange:
 *   K = sum_Q (B_Q U_+)(B_Q U_+)^T - sum_Q (B_Q U_-)(B_Q U_-)^T
 * for unit-test verification against WebGPU RI-K shaders.
 */
export function rikExchangeReference(bF32, packedPairs, nbf, naux, factorsF32, rankPos, rankNeg = 0) {
  const nPairs = packedPairs.length;
  const kOut = new Float64Array(nbf * nbf);
  const bq = new Float64Array(nbf * nbf);
  const runSign = (rank, factorOff, sign) => {
    if (rank <= 0) return;
    const w = new Float64Array(nbf * rank);
    for (let q = 0; q < naux; q++) {
      bq.fill(0);
      for (let p = 0; p < nPairs; p++) {
        const pk = packedPairs[p];
        const mu = pk >>> 16;
        const nu = pk & 0xffff;
        const val = bF32[p * naux + q];
        bq[mu * nbf + nu] = val;
        if (mu !== nu) bq[nu * nbf + mu] = val;
      }
      for (let mu = 0; mu < nbf; mu++) {
        for (let r = 0; r < rank; r++) {
          let sum = 0;
          for (let nu = 0; nu < nbf; nu++) {
            sum += bq[mu * nbf + nu] * factorsF32[factorOff + nu * rank + r];
          }
          w[mu * rank + r] = sum;
        }
      }
      for (let mu = 0; mu < nbf; mu++) {
        for (let nu = 0; nu < nbf; nu++) {
          let acc = 0;
          for (let r = 0; r < rank; r++) acc += w[mu * rank + r] * w[nu * rank + r];
          kOut[mu * nbf + nu] += sign * acc;
        }
      }
    }
  };
  runSign(rankPos, 0, 1.0);
  runSign(rankNeg, nbf * rankPos, -1.0);
  return kOut;
}

/**
 * Pure-JS reference mirror of metric orthonormalization B = f32(A * R) and
 * single-round-trip contraction J_pair = B * (B^T * dPair) for unit-test parity.
 */
export function rijContractionReference(aF64, rF64, dPairF32, nPairs, naux) {
  const bF32 = new Float32Array(nPairs * naux);
  for (let k = 0; k < nPairs; k++) {
    const aBase = k * naux;
    for (let c = 0; c < naux; c++) {
      let sum = 0;
      for (let p = 0; p < naux; p++) {
        sum += aF64[aBase + p] * rF64[p * naux + c];
      }
      bF32[aBase + c] = Math.fround(sum);
    }
  }
  const qVec = new Float64Array(naux);
  for (let k = 0; k < nPairs; k++) {
    const dk = dPairF32[k];
    const base = k * naux;
    for (let p = 0; p < naux; p++) {
      qVec[p] += bF32[base + p] * dk;
    }
  }
  const qF32 = Float32Array.from(qVec);
  const jPair = new Float32Array(nPairs);
  for (let k = 0; k < nPairs; k++) {
    const base = k * naux;
    let acc = 0;
    for (let p = 0; p < naux; p++) {
      acc += bF32[base + p] * qF32[p];
    }
    jPair[k] = Math.fround(acc);
  }
  return {bF32, qF32, jPair};
}

/**
 * Resident-VRAM WebGPU metric-orthonormalized RI-J contraction engine.
 * Owns one screened B[nPairs, naux] FP32 storage buffer and lightweight
 * reusable vector scratch/readback buffers.
 */
export class WebGpuResidentRijEngine {
  constructor(deviceHandle, {maxVramBytes = 512 * 1024 * 1024, useFp32Ortho = false} = {}) {
    if (!deviceHandle?.device) {
      throw new TypeError("WebGpuResidentRijEngine requires a valid WebGpuDeviceHandle.");
    }
    this.handle = deviceHandle;
    this.device = deviceHandle.device;
    this.maxVramBytes = Math.max(0, Math.floor(maxVramBytes));
    this.useFp32Ortho = Boolean(useFp32Ortho);
    this.pipelines = new Map();
    this.state = null;
    this._pendingErrorChecks = [];
    this.statsCounters = {prepares: 0, chunksUploaded: 0, contractCalls: 0, exchangeCalls: 0};
  }

  _checkActive() {
    if (this.handle.lost) throw new Error("WebGPU device lost");
  }

  _supportsErrorScopes() {
    return (
      typeof this.device.pushErrorScope === "function" &&
      typeof this.device.popErrorScope === "function"
    );
  }

  _pushErrorScopes() {
    if (!this._supportsErrorScopes()) return false;
    this.device.pushErrorScope("out-of-memory");
    this.device.pushErrorScope("validation");
    return true;
  }

  _popErrorScopes(active, label = "webgpu-rij") {
    if (!active) return Promise.resolve(null);
    const valP = Promise.resolve(this.device.popErrorScope()).catch(err => err);
    const oomP = Promise.resolve(this.device.popErrorScope()).catch(err => err);
    const check = Promise.all([valP, oomP]).then(([valErr, oomErr]) => {
      const err = oomErr || valErr;
      if (!err) return null;
      return new Error(`${label}: ${err.message || String(err)}`);
    });
    this._pendingErrorChecks.push(check);
    return check;
  }

  /** Await and drain all pending WebGPU validation/allocation error scopes.
   * Returns the first captured Error, or null if all GPU operations succeeded cleanly. */
  async verifyPendingErrors() {
    if (!this._pendingErrorChecks.length) return null;
    const checks = this._pendingErrorChecks.splice(0);
    const results = await Promise.all(checks);
    return results.find(Boolean) ?? null;
  }

  _getPipeline(name) {
    let pipe = this.pipelines.get(name);
    if (pipe) return pipe;
    const specs = {
      rij_ortho_chunk_f32: {code: RIJ_ORTHO_CHUNK_F32_WGSL, entryPoint: "rij_ortho_chunk_f32"},
      rij_ortho_chunk_ds: {code: RIJ_ORTHO_CHUNK_DS_WGSL, entryPoint: "rij_ortho_chunk_ds"},
      rij_gamma_f32: {code: RIJ_GAMMA_F32_WGSL, entryPoint: "rij_gamma_f32"},
      rij_reduce_stripes_f32: {
        code: RIJ_REDUCE_STRIPES_F32_WGSL,
        entryPoint: "rij_reduce_stripes_f32",
      },
      rij_pot_f32: {code: RIJ_POT_F32_WGSL, entryPoint: "rij_pot_f32"},
      rik_unpack_slab_q_batch_f32: {
        code: RIK_UNPACK_SLAB_Q_BATCH_F32_WGSL,
        entryPoint: "rik_unpack_slab_q_batch_f32",
      },
      rik_transpose_w_f32: {
        code: RIK_TRANSPOSE_W_F32_WGSL,
        entryPoint: "rik_transpose_w_f32",
      },
      gemm_64x64_f32: {code: GEMM_64X64_F32_WGSL, entryPoint: "gemm_64x64_f32"},
    };
    const spec = specs[name];
    if (!spec) throw new Error(`Unknown RI-J pipeline: ${name}`);
    const module = this.device.createShaderModule({label: `gqc-${name}`, code: spec.code});
    pipe = this.device.createComputePipeline({
      label: `gqc-${name}-pipe`,
      layout: "auto",
      compute: {module, entryPoint: spec.entryPoint},
    });
    this.pipelines.set(name, pipe);
    return pipe;
  }

  _makeBuffer(bytes, usage, label) {
    return this.device.createBuffer({label, size: align4(bytes), usage});
  }

  async _readbackF32(readbackBuf, bytes) {
    await readbackBuf.mapAsync(MAP_READ, 0, bytes);
    try {
      return new Float32Array(readbackBuf.getMappedRange(0, bytes).slice(0));
    } finally {
      readbackBuf.unmap();
    }
  }

  _releaseStaging() {
    if (!this.state?.staging) return;
    for (const buf of Object.values(this.state.staging.buffers)) {
      buf?.destroy?.();
    }
    this.state.staging = null;
  }

  _releaseExchange() {
    if (!this.state?.exchange) return;
    for (const buf of Object.values(this.state.exchange.buffers)) {
      buf?.destroy?.();
    }
    this.state.exchange = null;
  }

  release() {
    this._pendingErrorChecks.length = 0;
    if (!this.state) return;
    this._releaseStaging();
    this._releaseExchange();
    for (const slab of this.state.slabs ?? []) {
      slab.bBuf?.destroy?.();
      slab.gammaParamBuf?.destroy?.();
      slab.potParamBuf?.destroy?.();
    }
    for (const buf of Object.values(this.state.buffers)) {
      buf?.destroy?.();
    }
    this.state = null;
  }

  /**
   * Allocate resident VRAM for orthonormalized B[nPairs, naux] (FP32, automatically
   * sharded into slabs <= maxStorageBufferBindingSize so Safari's 128 MiB binding
   * cap still handles 204 MiB Ibuprofen seamlessly!) and temporary staging buffers
   * for R[naux, naux] and A_chunk[maxChunkPairs, naux] after verifying device
   * limits and mobile/desktop VRAM budget.
   * Fails closed (`{ok: false}`) cleanly without throwing when capacity is exceeded.
   *
   * When `fp32Ortho` is true (mobile/iGPU), uploads pure FP32 `rData` and uses
   * `RIJ_ORTHO_CHUNK_F32_WGSL` (half the staging VRAM & 20x faster upload).
   * Otherwise expects Dekker DS `rData` (2 * naux * naux floats) and uses
   * `RIJ_ORTHO_CHUNK_DS_WGSL`.
   */
  prepare(nPairs, naux, maxChunkPairs, rData, {fp32Ortho = false} = {}) {
    this._checkActive();
    this.release();
    const elemFloats = fp32Ortho ? 1 : 2;
    const elemBytes = elemFloats * 4;
    if (
      !(nPairs > 0) ||
      !(naux > 0) ||
      !(maxChunkPairs > 0) ||
      this.maxVramBytes <= 0 ||
      !rData ||
      rData.length < elemFloats * naux * naux
    ) {
      return {ok: false, reason: "disabled-or-empty"};
    }
    const rowBytes = naux * 4;
    const bBytes = nPairs * rowBytes;
    const rBytes = naux * naux * elemBytes;
    const aChunkBytes = Math.min(nPairs, maxChunkPairs) * naux * elemBytes;
    const totalPeakBytes = bBytes + rBytes + aChunkBytes;
    const maxStorage = this.handle.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
    const maxBuf = this.handle.limits?.maxBufferSize ?? maxStorage;
    const singleBufLimit = Math.min(this.maxVramBytes, maxStorage, maxBuf);
    const maxPairsPerSlab = Math.floor(singleBufLimit / rowBytes);
    if (
      !Number.isFinite(totalPeakBytes) ||
      maxPairsPerSlab < 1 ||
      rBytes > singleBufLimit ||
      aChunkBytes > singleBufLimit ||
      totalPeakBytes > this.maxVramBytes
    ) {
      return {
        ok: false,
        reason: "exceeds-vram-limit",
        requiredBytes: totalPeakBytes,
        limitBytes: Math.min(this.maxVramBytes, singleBufLimit),
      };
    }

    const maxWg = this.handle.limits?.maxComputeWorkgroupsPerDimension ?? 65535;
    if (
      Math.ceil(naux / 64) > maxWg ||
      Math.ceil(naux / 32) > maxWg ||
      Math.ceil(Math.min(nPairs, maxChunkPairs) / 32) > maxWg
    ) {
      return {ok: false, reason: "exceeds-workgroup-limit"};
    }

    // Partition B[nPairs, naux] into K slabs (K=1 when bBytes <= singleBufLimit;
    // K=2 for 204 MiB Ibuprofen on Safari's 128 MiB maxStorageBufferBindingSize).
    const slabDefs = [];
    let totalStripes = 0;
    for (let off = 0; off < nPairs; off += maxPairsPerSlab) {
      const cnt = Math.min(maxPairsPerSlab, nPairs - off);
      const slabStripes = Math.min(64, Math.max(1, Math.ceil(cnt / 1024)));
      const potGridX = Math.min(cnt, maxWg);
      const potGridY = Math.ceil(cnt / potGridX);
      if (potGridY > maxWg) {
        return {ok: false, reason: "exceeds-workgroup-limit"};
      }
      slabDefs.push({
        pairOffset: off,
        pairCount: cnt,
        bBytes: cnt * rowBytes,
        nStripes: slabStripes,
        stripeOffset: totalStripes,
        potGridX,
        potGridY,
      });
      totalStripes += slabStripes;
    }

    const partialsBytes = totalStripes * naux * 4;
    const dPairBytes = nPairs * 4;
    const qVecBytes = naux * 4;
    if (partialsBytes > singleBufLimit || dPairBytes > singleBufLimit || qVecBytes > singleBufLimit) {
      return {ok: false, reason: "exceeds-vram-limit"};
    }

    const scopeActive = this._pushErrorScopes();
    let buffers;
    let stagingBuffers;
    let orthoPipe;
    let gammaPipe;
    let reducePipe;
    let potPipe;
    let reduceBg;
    let slabs;
    try {
      buffers = {
        dPairBuf: this._makeBuffer(dPairBytes, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, "rij-d-pair"),
        partialsBuf: this._makeBuffer(partialsBytes, BUF_USAGE.STORAGE, "rij-partials"),
        qVecBuf: this._makeBuffer(qVecBytes, BUF_USAGE.STORAGE, "rij-q-vec"),
        jPairBuf: this._makeBuffer(dPairBytes, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC, "rij-j-pair"),
        jPairReadback: this._makeBuffer(
          dPairBytes,
          BUF_USAGE.MAP_READ | BUF_USAGE.COPY_DST,
          "rij-j-pair-rb",
        ),
        reduceParamBuf: this._makeBuffer(16, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, "rij-reduce-u"),
      };

      stagingBuffers = {
        aChunkBuf: this._makeBuffer(
          aChunkBytes,
          BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST,
          fp32Ortho ? "rij-a-chunk-f32" : "rij-a-chunk-ds",
        ),
        rBuf: this._makeBuffer(
          rBytes,
          BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST,
          fp32Ortho ? "rij-r-f32" : "rij-r-ds",
        ),
        orthoParamBuf: this._makeBuffer(16, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, "rij-ortho-u"),
      };

      this.device.queue.writeBuffer(
        stagingBuffers.rBuf,
        0,
        rData.buffer,
        rData.byteOffset,
        rBytes,
      );
      this.device.queue.writeBuffer(
        buffers.reduceParamBuf,
        0,
        new Uint32Array([naux, totalStripes, 0, 0]),
      );

      orthoPipe = this._getPipeline(fp32Ortho ? "rij_ortho_chunk_f32" : "rij_ortho_chunk_ds");
      gammaPipe = this._getPipeline("rij_gamma_f32");
      reducePipe = this._getPipeline("rij_reduce_stripes_f32");
      potPipe = this._getPipeline("rij_pot_f32");

      reduceBg = this.device.createBindGroup({
        layout: reducePipe.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: buffers.reduceParamBuf}},
          {binding: 1, resource: {buffer: buffers.partialsBuf}},
          {binding: 2, resource: {buffer: buffers.qVecBuf}},
        ],
      });

      slabs = slabDefs.map((def, idx) => {
        const bBuf = this._makeBuffer(def.bBytes, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, `rij-b-slab-${idx}`);
        const gammaParamBuf = this._makeBuffer(32, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, `rij-gamma-u-${idx}`);
        const potParamBuf = this._makeBuffer(16, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, `rij-pot-u-${idx}`);
        this.device.queue.writeBuffer(
          gammaParamBuf,
          0,
          new Uint32Array([def.pairCount, naux, def.nStripes, def.pairOffset, def.stripeOffset, 0, 0, 0]),
        );
        this.device.queue.writeBuffer(
          potParamBuf,
          0,
          new Uint32Array([def.pairCount, naux, def.potGridX, def.pairOffset]),
        );
        const orthoBg = this.device.createBindGroup({
          layout: orthoPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: stagingBuffers.orthoParamBuf}},
            {binding: 1, resource: {buffer: stagingBuffers.aChunkBuf}},
            {binding: 2, resource: {buffer: stagingBuffers.rBuf}},
            {binding: 3, resource: {buffer: bBuf}},
          ],
        });
        const gammaBg = this.device.createBindGroup({
          layout: gammaPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: gammaParamBuf}},
            {binding: 1, resource: {buffer: bBuf}},
            {binding: 2, resource: {buffer: buffers.dPairBuf}},
            {binding: 3, resource: {buffer: buffers.partialsBuf}},
          ],
        });
        const potBg = this.device.createBindGroup({
          layout: potPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: potParamBuf}},
            {binding: 1, resource: {buffer: bBuf}},
            {binding: 2, resource: {buffer: buffers.qVecBuf}},
            {binding: 3, resource: {buffer: buffers.jPairBuf}},
          ],
        });
        return {...def, bBuf, gammaParamBuf, potParamBuf, orthoBg, gammaBg, potBg};
      });
    } catch (err) {
      this._popErrorScopes(scopeActive, "rij-prepare");
      for (const buf of Object.values(buffers ?? {})) buf?.destroy?.();
      for (const buf of Object.values(stagingBuffers ?? {})) buf?.destroy?.();
      for (const slab of slabs ?? []) {
        slab.bBuf?.destroy?.();
        slab.gammaParamBuf?.destroy?.();
        slab.potParamBuf?.destroy?.();
      }
      throw err;
    }
    this._popErrorScopes(scopeActive, "rij-prepare");

    this.state = {
      nPairs,
      naux,
      maxChunkPairs: Math.min(nPairs, maxChunkPairs),
      totalStripes,
      bBytes,
      fp32Ortho: Boolean(fp32Ortho),
      slabs,
      buffers,
      staging: {
        buffers: stagingBuffers,
        orthoPipe,
      },
      gammaPipe,
      reducePipe,
      potPipe,
      reduceBg,
    };
    this.statsCounters.prepares++;
    return {ok: true, vramBytes: bBytes, fp32Ortho: Boolean(fp32Ortho), slabCount: slabs.length};
  }

  /** Convenience wrapper for pure-FP32 orthonormalization on mobile/iGPU devices. */
  prepareF32(nPairs, naux, maxChunkPairs, rF32) {
    return this.prepare(nPairs, naux, maxChunkPairs, rF32, {fp32Ortho: true});
  }

  /**
   * Stream one pair chunk A[pairCount, naux] (DS or FP32) and orthonormalize
   * on the GPU directly into the overlapping resident B slab(s).
   */
  _uploadChunk(pairOffset, pairCount, aChunkData, fp32Ortho) {
    this._checkActive();
    const st = this.state;
    if (
      !st?.staging ||
      st.fp32Ortho !== fp32Ortho ||
      pairCount > st.maxChunkPairs ||
      pairOffset + pairCount > st.nPairs
    ) {
      throw new RangeError("RI-J chunk exceeds prepared buffer bounds or precision mode mismatch.");
    }
    const floatsPerPair = (fp32Ortho ? 1 : 2) * st.naux;
    const expectedFloats = pairCount * floatsPerPair;
    if (aChunkData.length < expectedFloats) {
      throw new RangeError(
        `RI-J ${fp32Ortho ? "FP32" : "DS"} chunk shorter than expected float count.`,
      );
    }
    const {buffers: sb, orthoPipe} = st.staging;
    const chunkEnd = pairOffset + pairCount;
    const scopeActive = this._pushErrorScopes();
    try {
      for (const slab of st.slabs) {
        const slabEnd = slab.pairOffset + slab.pairCount;
        const subStart = Math.max(pairOffset, slab.pairOffset);
        const subEnd = Math.min(chunkEnd, slabEnd);
        if (subStart >= subEnd) continue;
        const subCount = subEnd - subStart;
        const srcPairOff = subStart - pairOffset;
        const dstPairOff = subStart - slab.pairOffset;
        this.device.queue.writeBuffer(
          sb.aChunkBuf,
          0,
          aChunkData.buffer,
          aChunkData.byteOffset + srcPairOff * floatsPerPair * 4,
          subCount * floatsPerPair * 4,
        );
        this.device.queue.writeBuffer(
          sb.orthoParamBuf,
          0,
          new Uint32Array([dstPairOff, subCount, st.naux, 0]),
        );

        const enc = this.device.createCommandEncoder({label: "rij-ortho-enc"});
        const pass = enc.beginComputePass();
        pass.setPipeline(orthoPipe);
        pass.setBindGroup(0, slab.orthoBg);
        pass.dispatchWorkgroups(Math.ceil(st.naux / 32), Math.ceil(subCount / 32), 1);
        pass.end();
        this.device.queue.submit([enc.finish()]);
      }
    } finally {
      this._popErrorScopes(scopeActive, "rij-upload-chunk");
    }
    this.statsCounters.chunksUploaded++;
  }

  /**
   * Stream one Dekker DS pair chunk A_ds[pairCount, naux] and orthonormalize
   * on the GPU directly into resident B[pairOffset .. pairOffset + pairCount).
   */
  uploadChunkDs(pairOffset, pairCount, aChunkDsF32) {
    this._uploadChunk(pairOffset, pairCount, aChunkDsF32, false);
  }

  /**
   * Stream one pure-FP32 pair chunk A_f32[pairCount, naux] and orthonormalize
   * on the GPU directly into resident B[pairOffset .. pairOffset + pairCount).
   */
  uploadChunkF32(pairOffset, pairCount, aChunkF32) {
    this._uploadChunk(pairOffset, pairCount, aChunkF32, true);
  }

  /** Wait for all orthonormalization chunks to complete and free temporary staging VRAM. */
  async finishUpload() {
    this._checkActive();
    if (!this.state) return;
    if (this.device.queue.onSubmittedWorkDone) {
      await this.device.queue.onSubmittedWorkDone();
    }
    const gpuErr = await this.verifyPendingErrors();
    if (gpuErr) {
      this.release();
      throw gpuErr;
    }
    this._releaseStaging();
  }

  /**
   * Single-round-trip incremental RI-J contraction:
   *   q = B^T * dPairF32  ->  jPairF32 = B * q
   * Executes Pass 1 + Knuth stripe reduction + Pass 3 inside ONE command buffer,
   * ONE queue.submit, and ONE mapAsync readback.
   */
  async evalContract(dPairF32) {
    this._checkActive();
    const st = this.state;
    if (!st) throw new Error("RI-J engine not prepared.");
    const t0 = performance.now();
    const b = st.buffers;
    const jBytes = st.nPairs * 4;
    const scopeActive = this._pushErrorScopes();
    try {
      this.device.queue.writeBuffer(
        b.dPairBuf,
        0,
        dPairF32.buffer,
        dPairF32.byteOffset,
        st.nPairs * 4,
      );

      const enc = this.device.createCommandEncoder({label: "rij-contract-enc"});
      const p1 = enc.beginComputePass();
      p1.setPipeline(st.gammaPipe);
      for (const slab of st.slabs) {
        p1.setBindGroup(0, slab.gammaBg);
        p1.dispatchWorkgroups(Math.ceil(st.naux / 64), slab.nStripes, 1);
      }
      p1.end();

      const p2 = enc.beginComputePass();
      p2.setPipeline(st.reducePipe);
      p2.setBindGroup(0, st.reduceBg);
      p2.dispatchWorkgroups(Math.ceil(st.naux / 64), 1, 1);
      p2.end();

      const p3 = enc.beginComputePass();
      p3.setPipeline(st.potPipe);
      for (const slab of st.slabs) {
        p3.setBindGroup(0, slab.potBg);
        p3.dispatchWorkgroups(slab.potGridX, slab.potGridY, 1);
      }
      p3.end();

      enc.copyBufferToBuffer(b.jPairBuf, 0, b.jPairReadback, 0, jBytes);
      this.device.queue.submit([enc.finish()]);
    } finally {
      this._popErrorScopes(scopeActive, "rij-contract");
    }

    const gpuErr = await this.verifyPendingErrors();
    if (gpuErr) {
      this.release();
      throw gpuErr;
    }
    const jPairF32 = await this._readbackF32(b.jPairReadback, jBytes);
    this.statsCounters.contractCalls++;
    return {jPairF32, elapsedMs: performance.now() - t0};
  }

  /**
   * Enable Resident-VRAM WebGPU RI-K exact exchange on the ALREADY uploaded
   * sharded B[nPairs, naux] slabs (zero duplicate B VRAM!).
   *
   * Uploads `packedAoPairsU32` (nPairs uint32s: `(mu << 16) | nu`) once and
   * allocates a bounded Q-batch scratch buffer `B_dense_batch[qBatch, nbf, nbf]`
   * (<= 16 MiB on mobile / <= 32 MiB on desktop) so Safari's 128 MiB binding cap
   * and mobile VRAM limits are strictly respected.
   */
  enableExchange(nbf, packedAoPairsU32, {maxBatchesPerSubmit = 16} = {}) {
    this._checkActive();
    const st = this.state;
    if (!st || !(nbf > 0) || !packedAoPairsU32 || packedAoPairsU32.length < st.nPairs) {
      return {ok: false, reason: "not-prepared"};
    }
    this._releaseExchange();
    const maxStorage = this.handle.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
    const maxBuf = this.handle.limits?.maxBufferSize ?? maxStorage;
    const maxWg = this.handle.limits?.maxComputeWorkgroupsPerDimension ?? 65535;
    const singleBufLimit = Math.min(this.maxVramBytes, maxStorage, maxBuf);
    for (const slab of st.slabs) {
      if (Math.ceil(slab.pairCount / 16) > maxWg) {
        return {ok: false, reason: "exceeds-workgroup-limit"};
      }
    }

    const matBytes = nbf * nbf * 4;
    const targetBatchBytes = Math.min(singleBufLimit, this.useFp32Ortho ? 16 * 1024 * 1024 : 32 * 1024 * 1024);
    const qBatch = Math.max(1, Math.min(64, st.naux, Math.floor(targetBatchBytes / matBytes)));
    const bDenseBytes = qBatch * matBytes;
    const pairIndexBytes = st.nPairs * 4;
    if (bDenseBytes > singleBufLimit || matBytes > singleBufLimit || pairIndexBytes > singleBufLimit) {
      return {ok: false, reason: "exceeds-vram-limit"};
    }

    const numBatches = Math.ceil(st.naux / qBatch);
    const unpackSlots = numBatches * st.slabs.length;
    const unpackUniformBytes = align256(unpackSlots * 256);
    // 2 sign passes (pos/neg) * (2 GEMM + 1 transpose) uniform slots per batch.
    const opUniformBytes = align256(numBatches * 6 * 256);

    const scopeActive = this._pushErrorScopes();
    let buffers;
    let unpackPipe;
    let transposePipe;
    let gemmPipe;
    let batchUnpacks;
    try {
      buffers = {
        packedPairsBuf: this._makeBuffer(pairIndexBytes, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, "rik-pairs"),
        bDenseBatchBuf: this._makeBuffer(bDenseBytes, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, "rik-b-dense"),
        kBuf: this._makeBuffer(matBytes, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC | BUF_USAGE.COPY_DST, "rik-k"),
        kReadbackBuf: this._makeBuffer(matBytes, BUF_USAGE.MAP_READ | BUF_USAGE.COPY_DST, "rik-k-rb"),
        unpackUniformBuf: this._makeBuffer(unpackUniformBytes, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, "rik-unpack-u"),
        opUniformBuf: this._makeBuffer(opUniformBytes, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, "rik-op-u"),
        factorBuf: null,
        wBuf: null,
        wtBuf: null,
      };

      this.device.queue.writeBuffer(
        buffers.packedPairsBuf,
        0,
        packedAoPairsU32.buffer,
        packedAoPairsU32.byteOffset,
        pairIndexBytes,
      );

      unpackPipe = this._getPipeline("rik_unpack_slab_q_batch_f32");
      transposePipe = this._getPipeline("rik_transpose_w_f32");
      gemmPipe = this._getPipeline("gemm_64x64_f32");

      // Pre-populate unpack uniforms & bind groups for all (batch, slab) pairs.
      const unpackData = new Uint32Array((unpackSlots * 256) / 4);
      batchUnpacks = [];
      let slot = 0;
      for (let bIdx = 0; bIdx < numBatches; bIdx++) {
        const qOffset = bIdx * qBatch;
        const qCount = Math.min(qBatch, st.naux - qOffset);
        const slabEntries = [];
        for (const slab of st.slabs) {
          const uOff = slot * 64; // 64 uint32s = 256 bytes
          unpackData[uOff + 0] = slab.pairCount;
          unpackData[uOff + 1] = st.naux;
          unpackData[uOff + 2] = nbf;
          unpackData[uOff + 3] = qOffset;
          unpackData[uOff + 4] = qCount;
          unpackData[uOff + 5] = slab.pairOffset;
          const bg = this.device.createBindGroup({
            layout: unpackPipe.getBindGroupLayout(0),
            entries: [
              {binding: 0, resource: {buffer: buffers.unpackUniformBuf, offset: slot * 256, size: 32}},
              {binding: 1, resource: {buffer: slab.bBuf}},
              {binding: 2, resource: {buffer: buffers.packedPairsBuf}},
              {binding: 3, resource: {buffer: buffers.bDenseBatchBuf}},
            ],
          });
          slabEntries.push({
            bg,
            wgX: Math.ceil(qCount / 16),
            wgY: Math.ceil(slab.pairCount / 16),
          });
          slot++;
        }
        batchUnpacks.push({qOffset, qCount, slabEntries});
      }
      this.device.queue.writeBuffer(buffers.unpackUniformBuf, 0, unpackData);
    } catch (err) {
      this._popErrorScopes(scopeActive, "rik-enable");
      for (const buf of Object.values(buffers ?? {})) buf?.destroy?.();
      throw err;
    }
    this._popErrorScopes(scopeActive, "rik-enable");

    st.exchange = {
      nbf,
      qBatch,
      numBatches,
      singleBufLimit,
      maxBatchesPerSubmit: Math.max(1, this.useFp32Ortho ? Math.min(4, maxBatchesPerSubmit) : maxBatchesPerSubmit),
      capRank: 0,
      buffers,
      unpackPipe,
      transposePipe,
      gemmPipe,
      batchUnpacks,
    };
    return {ok: true, qBatch, numBatches, scratchBytes: bDenseBytes + 2 * matBytes};
  }

  _ensureExchangeRankBuffers(ex, totalRank) {
    if (totalRank <= ex.capRank && ex.buffers.factorBuf) return true;
    const newRank = Math.max(totalRank, Math.min(ex.nbf, Math.max(64, totalRank)));
    const factorBytes = ex.nbf * newRank * 4;
    const wBytes = ex.qBatch * ex.nbf * newRank * 4;
    if (factorBytes > ex.singleBufLimit || wBytes > ex.singleBufLimit) return false;
    ex.buffers.factorBuf?.destroy?.();
    ex.buffers.wBuf?.destroy?.();
    ex.buffers.wtBuf?.destroy?.();
    ex.buffers.factorBuf = this._makeBuffer(factorBytes, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, "rik-factor");
    ex.buffers.wBuf = this._makeBuffer(wBytes, BUF_USAGE.STORAGE, "rik-w");
    ex.buffers.wtBuf = this._makeBuffer(wBytes, BUF_USAGE.STORAGE, "rik-wt");
    ex.capRank = newRank;
    return true;
  }

  /**
   * Evaluate exact-exchange matrix K[nbf, nbf] for any symmetric (including
   * indefinite DIIS or Delta-D) matrix represented as D = U_+ U_+^T - U_- U_-^T:
   *   K = sum_Q (B_Q U_+)(B_Q U_+)^T - sum_Q (B_Q U_-)(B_Q U_-)^T
   *
   * `factorsF32` packs row-major U_+ (nbf * rankPos) followed by U_- (nbf * rankNeg).
   * Runs inside bounded command buffers (mobile Metal watchdog safe) with ONE readback.
   */
  async evalExchangeSigned(factorsF32, rankPos, rankNeg = 0) {
    this._checkActive();
    const st = this.state;
    const ex = st?.exchange;
    if (!ex) throw new Error("RI-K exchange not enabled on RI-J engine.");
    const nbf = ex.nbf;
    const rPos = Math.max(0, rankPos | 0);
    const rNeg = Math.max(0, rankNeg | 0);
    const totalRank = rPos + rNeg;
    if (totalRank === 0) {
      return {kF32: new Float32Array(nbf * nbf), elapsedMs: 0};
    }
    if (factorsF32.length < nbf * totalRank) {
      throw new RangeError("RI-K factorsF32 shorter than nbf * (rankPos + rankNeg).");
    }
    const t0 = performance.now();
    const kBytes = nbf * nbf * 4;
    const scopeActive = this._pushErrorScopes();
    try {
      if (!this._ensureExchangeRankBuffers(ex, totalRank)) {
        throw new RangeError("RI-K rank scratch exceeds WebGPU single-buffer limit.");
      }

      const b = ex.buffers;
      this.device.queue.writeBuffer(
        b.factorBuf,
        0,
        factorsF32.buffer,
        factorsF32.byteOffset,
        nbf * totalRank * 4,
      );

      // Pre-write all GEMM & transpose uniforms into opUniformBuf (256 B stride).
      const opBytes = ex.numBatches * 6 * 256;
      const opU32 = new Uint32Array(opBytes / 4);
      const opF32 = new Float32Array(opU32.buffer);
      const writeGemmSlot = (slotIdx, m, n, k, flags, offA, offB, alpha, beta) => {
        const o = slotIdx * 64;
        opU32[o + 0] = m;
        opU32[o + 1] = n;
        opU32[o + 2] = k;
        opU32[o + 3] = flags;
        opU32[o + 4] = offA;
        opU32[o + 5] = offB;
        opF32[o + 6] = alpha;
        opF32[o + 7] = beta;
      };
      const writeTransSlot = (slotIdx, qCount, rank) => {
        const o = slotIdx * 64;
        opU32[o + 0] = qCount;
        opU32[o + 1] = nbf;
        opU32[o + 2] = rank;
        opU32[o + 3] = 0;
      };

      const signPasses = [];
      if (rPos > 0) signPasses.push({rank: rPos, factorOff: 0, alpha: 1.0, idx: 0});
      if (rNeg > 0) signPasses.push({rank: rNeg, factorOff: nbf * rPos, alpha: -1.0, idx: 1});

      for (let bIdx = 0; bIdx < ex.numBatches; bIdx++) {
        const {qCount} = ex.batchUnpacks[bIdx];
        for (const sp of signPasses) {
          const baseSlot = bIdx * 6 + sp.idx * 3;
          writeGemmSlot(baseSlot + 0, qCount * nbf, sp.rank, nbf, 0, 0, sp.factorOff, 1.0, 0.0);
          writeTransSlot(baseSlot + 1, qCount, sp.rank);
          writeGemmSlot(baseSlot + 2, nbf, nbf, qCount * sp.rank, 2, 0, 0, sp.alpha, 1.0);
        }
      }
      this.device.queue.writeBuffer(b.opUniformBuf, 0, opU32);

      let enc = this.device.createCommandEncoder({label: "rik-eval-enc-0"});
      enc.clearBuffer(b.kBuf, 0, kBytes);
      let batchesInEnc = 0;

      for (let bIdx = 0; bIdx < ex.numBatches; bIdx++) {
        const bu = ex.batchUnpacks[bIdx];
        const denseBytes = bu.qCount * nbf * nbf * 4;
        enc.clearBuffer(b.bDenseBatchBuf, 0, denseBytes);

        const pUnpack = enc.beginComputePass();
        pUnpack.setPipeline(ex.unpackPipe);
        for (const se of bu.slabEntries) {
          pUnpack.setBindGroup(0, se.bg);
          pUnpack.dispatchWorkgroups(se.wgX, se.wgY, 1);
        }
        pUnpack.end();

        for (const sp of signPasses) {
          const baseSlot = bIdx * 6 + sp.idx * 3;
          const g1Bg = this.device.createBindGroup({
            layout: ex.gemmPipe.getBindGroupLayout(0),
            entries: [
              {binding: 0, resource: {buffer: b.opUniformBuf, offset: (baseSlot + 0) * 256, size: 32}},
              {binding: 1, resource: {buffer: b.bDenseBatchBuf}},
              {binding: 2, resource: {buffer: b.factorBuf}},
              {binding: 3, resource: {buffer: b.wBuf}},
            ],
          });
          const tBg = this.device.createBindGroup({
            layout: ex.transposePipe.getBindGroupLayout(0),
            entries: [
              {binding: 0, resource: {buffer: b.opUniformBuf, offset: (baseSlot + 1) * 256, size: 16}},
              {binding: 1, resource: {buffer: b.wBuf}},
              {binding: 2, resource: {buffer: b.wtBuf}},
            ],
          });
          const g2Bg = this.device.createBindGroup({
            layout: ex.gemmPipe.getBindGroupLayout(0),
            entries: [
              {binding: 0, resource: {buffer: b.opUniformBuf, offset: (baseSlot + 2) * 256, size: 32}},
              {binding: 1, resource: {buffer: b.wtBuf}},
              {binding: 2, resource: {buffer: b.wtBuf}},
              {binding: 3, resource: {buffer: b.kBuf}},
            ],
          });

          const pGemm1 = enc.beginComputePass();
          pGemm1.setPipeline(ex.gemmPipe);
          pGemm1.setBindGroup(0, g1Bg);
          pGemm1.dispatchWorkgroups(Math.ceil(sp.rank / 64), Math.ceil((bu.qCount * nbf) / 64), 1);
          pGemm1.end();

          const pTrans = enc.beginComputePass();
          pTrans.setPipeline(ex.transposePipe);
          pTrans.setBindGroup(0, tBg);
          pTrans.dispatchWorkgroups(Math.ceil((bu.qCount * sp.rank) / 16), Math.ceil(nbf / 16), 1);
          pTrans.end();

          const pGemm2 = enc.beginComputePass();
          pGemm2.setPipeline(ex.gemmPipe);
          pGemm2.setBindGroup(0, g2Bg);
          pGemm2.dispatchWorkgroups(Math.ceil(nbf / 64), Math.ceil(nbf / 64), 1);
          pGemm2.end();
        }

        batchesInEnc++;
        if (batchesInEnc >= ex.maxBatchesPerSubmit && bIdx + 1 < ex.numBatches) {
          this.device.queue.submit([enc.finish()]);
          enc = this.device.createCommandEncoder({label: `rik-eval-enc-${bIdx + 1}`});
          batchesInEnc = 0;
        }
      }

      enc.copyBufferToBuffer(b.kBuf, 0, b.kReadbackBuf, 0, kBytes);
      this.device.queue.submit([enc.finish()]);
    } finally {
      this._popErrorScopes(scopeActive, "rik-eval-signed");
    }

    const gpuErr = await this.verifyPendingErrors();
    if (gpuErr) {
      this._releaseExchange();
      throw gpuErr;
    }
    const kF32 = await this._readbackF32(ex.buffers.kReadbackBuf, kBytes);
    this.statsCounters.exchangeCalls++;
    return {kF32, elapsedMs: performance.now() - t0};
  }

  destroy() {
    this.release();
    this.pipelines.clear();
  }
}
