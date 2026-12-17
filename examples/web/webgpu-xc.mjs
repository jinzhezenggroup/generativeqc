/**
 * Resident-VRAM WebGPU DFT/XC Engine (Zero Phi PCIe Upload).
 *
 * Solves the PCIe bandwidth bottleneck measured in PR #3721 (where uploading
 * CPU-evaluated Phi[npts, nao] = 16-67 MiB per tile overwhelmed GPU compute):
 *
 *  1. Upload ONCE per geometry:
 *     - Compact normalized AoBasis descriptor (centers, primitives, shells, AOs: ~20-60 KB)
 *     - Molecular quadrature grid points & weights (npts x vec4<f32>: ~1.6 MB for 100k pts)
 *     - ZERO Phi upload over PCIe!
 *
 *  2. Evaluate AO values Phi and gradients dPhi_{x,y,z} ON THE GPU in WGSL:
 *     - Supports s, p, d, f shells (both spherical and Cartesian via AoBasis::packed terms).
 *     - Automatically caches Phi/dPhi in VRAM when the full grid fits within the VRAM cache
 *       budget; otherwise streams GPU-resident tiles (B = 1024..2048 pts, ~15-65 MB VRAM)
 *       with zero CPU readback of Phi/dPhi ever.
 *
 *  3. Two verified execution modes:
 *     - Mode 1 (1-Round-Trip In-GPU LDA PW92 / GGA PBE):
 *       Upload D (nao^2 f32) -> 1 queue.submit over all tiles -> read back ONLY V_xc + [E_xc, N].
 *     - Mode 2 (Hybrid Resident-VRAM GPU AO+GEMM + WASM-FP64 Point XC — 100% functional coverage):
 *       Pass A: Upload D (or low-rank B_occ [nao, nocc], 10x faster for mGGA!) -> GPU computes
 *       (rho, gx, gy, gz, tau) in VRAM -> read back ONLY 5 * npts floats (~2 MB for 100k pts).
 *       Point XC: Exact FP64 GenerativeQC point evaluator (LDA/PBE/B3LYP/r2SCAN/wB97M-V) on
 *       WASM-MT CPU (~3-6 ms).
 *       Pass B: Upload 5 * npts weighted XC derivatives -> GPU contracts V_xc in VRAM ->
 *       read back ONLY V_xc (nao^2 f32).
 */

import {WebGpuCapacityError} from "./webgpu-compute.mjs";

export const XC_FUNCTIONAL = Object.freeze({
  LDA: 0,
  PBE: 1,
  B3LYP: 2,
  R2SCAN: 3,
  WB97MV: 4,
});

export const XC_AO_WORKGROUP_SIZE = 64;
export const XC_GEMM_TILE_M = 64;
export const XC_GEMM_TILE_N = 64;
export const XC_GEMM_TILE_K = 16;

const BUFFER_USAGE = Object.freeze({
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
});
const MAP_MODE_READ = 0x0001;

// ---------------------------------------------------------------------------
// WGSL Kernels
// ---------------------------------------------------------------------------

/**
 * GPU-resident AO values & spatial gradients (order 0 or 1) for s, p, d, f shells
 * (both spherical solid harmonics and Cartesian Gaussians via AoBasis::packed).
 *
 * Dispatched 2D: (ceil(tile_count / 64), nshell, 1).
 * All 64 threads in a workgroup evaluate the SAME shell across 64 consecutive
 * grid points, eliminating warp divergence on shell primitive/AO/term loops.
 */
export const AO_EVAL_TILE_WGSL = /* wgsl */ `
struct AoTileParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  nshell: u32,
  need_grad: u32,
  out_row_offset: u32,
  jet_stride: u32, // elements per jet (= ao_rows * nao)
  _pad0: u32,
};

struct XcShellMeta {
  atom: u32,
  prim_begin: u32,
  prim_count: u32,
  ao_begin: u32,
  ao_count: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

struct XcAoRecord {
  term_count: u32,
  l0: u32, // lx | (ly << 2) | (lz << 4)
  l1: u32,
  l2: u32,
  w0: f32,
  w1: f32,
  w2: f32,
  _pad: f32,
};

@group(0) @binding(0) var<uniform> params: AoTileParams;
@group(0) @binding(1) var<storage, read> grid_points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> centers: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> primitives: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> shells: array<XcShellMeta>;
@group(0) @binding(5) var<storage, read> aos: array<XcAoRecord>;
// Jet-major [jet, row, ao]: jet 0=Phi, 1=dPhi_x, 2=dPhi_y, 3=dPhi_z.
// Keeps total storage bindings at 6 (<= WebGPU 1.0 guaranteed minimum of 8).
@group(0) @binding(6) var<storage, read_write> ao_jets_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn ao_eval_tile(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g_local: u32 = gid.x;
  let s: u32 = gid.y;
  if (g_local >= params.tile_count || s >= params.nshell) {
    return;
  }

  let sh = shells[s];
  let pt = grid_points[params.point_offset + g_local];
  let center = centers[sh.atom];
  let dx: f32 = pt.x - center.x;
  let dy: f32 = pt.y - center.y;
  let dz: f32 = pt.z - center.z;
  let r2: f32 = dx * dx + dy * dy + dz * dz;

  var r0: f32 = 0.0;
  var r1: f32 = 0.0;
  let p_end: u32 = sh.prim_begin + sh.prim_count;
  for (var p: u32 = sh.prim_begin; p < p_end; p = p + 1u) {
    let prim = primitives[p];
    let arg: f32 = -prim.x * r2;
    if (arg > -87.0) {
      let e: f32 = prim.y * exp(arg);
      r0 = r0 + e;
      r1 = r1 + (-2.0 * prim.x) * e;
    }
  }

  let row_base: u32 = (params.out_row_offset + g_local) * params.nao;
  let ao_end: u32 = sh.ao_begin + sh.ao_count;
  let do_grad: bool = params.need_grad != 0u;
  let stride: u32 = params.jet_stride;

  if (r0 == 0.0 && r1 == 0.0) {
    for (var ao: u32 = sh.ao_begin; ao < ao_end; ao = ao + 1u) {
      let idx: u32 = row_base + ao;
      ao_jets_out[idx] = 0.0;
      if (do_grad) {
        ao_jets_out[stride + idx] = 0.0;
        ao_jets_out[2u * stride + idx] = 0.0;
        ao_jets_out[3u * stride + idx] = 0.0;
      }
    }
    return;
  }

  let dx2: f32 = dx * dx;
  let dy2: f32 = dy * dy;
  let dz2: f32 = dz * dz;
  var xp: array<f32, 5> = array<f32, 5>(1.0, dx, dx2, dx2 * dx, dx2 * dx2);
  var yp: array<f32, 5> = array<f32, 5>(1.0, dy, dy2, dy2 * dy, dy2 * dy2);
  var zp: array<f32, 5> = array<f32, 5>(1.0, dz, dz2, dz2 * dz, dz2 * dz2);

  for (var ao: u32 = sh.ao_begin; ao < ao_end; ao = ao + 1u) {
    let rec = aos[ao];
    var val: f32 = 0.0;
    var gx: f32 = 0.0;
    var gy: f32 = 0.0;
    var gz: f32 = 0.0;

    for (var t: u32 = 0u; t < rec.term_count; t = t + 1u) {
      var packed_l: u32 = rec.l0;
      var w: f32 = rec.w0;
      if (t == 1u) {
        packed_l = rec.l1;
        w = rec.w1;
      } else if (t == 2u) {
        packed_l = rec.l2;
        w = rec.w2;
      }
      let lx: u32 = packed_l & 3u;
      let ly: u32 = (packed_l >> 2u) & 3u;
      let lz: u32 = (packed_l >> 4u) & 3u;

      let px: f32 = xp[lx];
      let py: f32 = yp[ly];
      let pz: f32 = zp[lz];
      val = val + w * r0 * px * py * pz;

      if (do_grad) {
        let lx_m1: u32 = select(0u, lx - 1u, lx > 0u);
        let ly_m1: u32 = select(0u, ly - 1u, ly > 0u);
        let lz_m1: u32 = select(0u, lz - 1u, lz > 0u);
        let dpx: f32 = select(0.0, f32(lx) * xp[lx_m1], lx > 0u) * r0 + xp[lx + 1u] * r1;
        let dpy: f32 = select(0.0, f32(ly) * yp[ly_m1], ly > 0u) * r0 + yp[ly + 1u] * r1;
        let dpz: f32 = select(0.0, f32(lz) * zp[lz_m1], lz > 0u) * r0 + zp[lz + 1u] * r1;
        gx = gx + w * dpx * py * pz;
        gy = gy + w * px * dpy * pz;
        gz = gz + w * px * py * dpz;
      }
    }

    let idx: u32 = row_base + ao;
    ao_jets_out[idx] = val;
    if (do_grad) {
      ao_jets_out[stride + idx] = gx;
      ao_jets_out[2u * stride + idx] = gy;
      ao_jets_out[3u * stride + idx] = gz;
    }
  }
}
`;

/**
 * 4x4 register-blocked 64x64x16 shared-memory tiled FP32 GEMM:
 *   C = alpha * op(A) * op(B) + beta * C
 *
 * Uses 8 KiB shared memory (tile_a 64x16 + tile_b 16x64) per 16x16 workgroup,
 * achieving 16 FMAs per 8 shared-memory loads and 100% coalesced global accesses.
 * Supports optional buffer offsets (offset_a, offset_b) for zero-copy VRAM slices.
 */
export const GEMM_64X64_F32_WGSL = /* wgsl */ `
struct GemmTileParams {
  m: u32,
  n: u32,
  k: u32,
  flags: u32, // bit 0: transA, bit 1: transB
  offset_a: u32,
  offset_b: u32,
  alpha: f32,
  beta: f32,
};

@group(0) @binding(0) var<uniform> params: GemmTileParams;
@group(0) @binding(1) var<storage, read> mat_a: array<f32>;
@group(0) @binding(2) var<storage, read> mat_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> mat_c: array<f32>;

var<workgroup> tile_a: array<f32, 1024>; // 64 x 16
var<workgroup> tile_b: array<f32, 1024>; // 16 x 64

@compute @workgroup_size(16, 16, 1)
fn gemm_64x64_f32(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let lx: u32 = lid.x;
  let ly: u32 = lid.y;
  let block_row: u32 = wg_id.y * 64u;
  let block_col: u32 = wg_id.x * 64u;
  let trans_a: bool = (params.flags & 1u) != 0u;
  let trans_b: bool = (params.flags & 2u) != 0u;

  var c00: f32 = 0.0; var c01: f32 = 0.0; var c02: f32 = 0.0; var c03: f32 = 0.0;
  var c10: f32 = 0.0; var c11: f32 = 0.0; var c12: f32 = 0.0; var c13: f32 = 0.0;
  var c20: f32 = 0.0; var c21: f32 = 0.0; var c22: f32 = 0.0; var c23: f32 = 0.0;
  var c30: f32 = 0.0; var c31: f32 = 0.0; var c32: f32 = 0.0; var c33: f32 = 0.0;

  let num_tiles: u32 = (params.k + 15u) / 16u;
  for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
    let k_base: u32 = t * 16u;

    // Load 64x16 tile of op(A): each thread loads 4 rows at k = lx.
    let a_k: u32 = k_base + lx;
    for (var r: u32 = 0u; r < 4u; r = r + 1u) {
      let local_row: u32 = r * 16u + ly;
      let a_row: u32 = block_row + local_row;
      var a_val: f32 = 0.0;
      if (a_row < params.m && a_k < params.k) {
        let idx: u32 = params.offset_a + select(a_row * params.k + a_k, a_k * params.m + a_row, trans_a);
        a_val = mat_a[idx];
      }
      tile_a[local_row * 16u + lx] = a_val;
    }

    // Load 16x64 tile of op(B): each thread loads 4 cols at k = ly.
    let b_k: u32 = k_base + ly;
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
      let local_col: u32 = c * 16u + lx;
      let b_col: u32 = block_col + local_col;
      var b_val: f32 = 0.0;
      if (b_k < params.k && b_col < params.n) {
        let idx: u32 = params.offset_b + select(b_k * params.n + b_col, b_col * params.k + b_k, trans_b);
        b_val = mat_b[idx];
      }
      tile_b[ly * 64u + local_col] = b_val;
    }

    workgroupBarrier();

    let row0_base: u32 = ly * 16u;
    let row1_base: u32 = (ly + 16u) * 16u;
    let row2_base: u32 = (ly + 32u) * 16u;
    let row3_base: u32 = (ly + 48u) * 16u;

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
      let a0: f32 = tile_a[row0_base + i];
      let a1: f32 = tile_a[row1_base + i];
      let a2: f32 = tile_a[row2_base + i];
      let a3: f32 = tile_a[row3_base + i];

      let b_row: u32 = i * 64u + lx;
      let b0: f32 = tile_b[b_row];
      let b1: f32 = tile_b[b_row + 16u];
      let b2: f32 = tile_b[b_row + 32u];
      let b3: f32 = tile_b[b_row + 48u];

      c00 = fma(a0, b0, c00); c01 = fma(a0, b1, c01); c02 = fma(a0, b2, c02); c03 = fma(a0, b3, c03);
      c10 = fma(a1, b0, c10); c11 = fma(a1, b1, c11); c12 = fma(a1, b2, c12); c13 = fma(a1, b3, c13);
      c20 = fma(a2, b0, c20); c21 = fma(a2, b1, c21); c22 = fma(a2, b2, c22); c23 = fma(a2, b3, c23);
      c30 = fma(a3, b0, c30); c31 = fma(a3, b1, c31); c32 = fma(a3, b2, c32); c33 = fma(a3, b3, c33);
    }

    workgroupBarrier();
  }

  let rows = array<u32, 4>(block_row + ly, block_row + ly + 16u, block_row + ly + 32u, block_row + ly + 48u);
  let cols = array<u32, 4>(block_col + lx, block_col + lx + 16u, block_col + lx + 32u, block_col + lx + 48u);
  let vals = array<vec4<f32>, 4>(
    vec4<f32>(c00, c01, c02, c03),
    vec4<f32>(c10, c11, c12, c13),
    vec4<f32>(c20, c21, c22, c23),
    vec4<f32>(c30, c31, c32, c33),
  );

  for (var r: u32 = 0u; r < 4u; r = r + 1u) {
    let gr: u32 = rows[r];
    if (gr >= params.m) {
      continue;
    }
    let row_off: u32 = gr * params.n;
    let rv: vec4<f32> = vals[r];
    for (var c: u32 = 0u; c < 4u; c = c + 1u) {
      let gc: u32 = cols[c];
      if (gc >= params.n) {
        continue;
      }
      var acc: f32 = rv.x;
      if (c == 1u) { acc = rv.y; }
      else if (c == 2u) { acc = rv.z; }
      else if (c == 3u) { acc = rv.w; }
      let idx: u32 = row_off + gc;
      let scaled: f32 = params.alpha * acc;
      if (params.beta == 0.0) {
        mat_c[idx] = scaled;
      } else {
        mat_c[idx] = scaled + params.beta * mat_c[idx];
      }
    }
  }
}
`;

/**
 * Compute GGA density features (rho, gx, gy, gz) from Phi, dPhi_{x,y,z} and P0 = Phi * D.
 * Exploits D = D^T so grad_k rho = 2 * sum_mu P0[g, mu] * dPhi_k[g, mu] (1 GEMM total for GGA!).
 */
export const XC_FEATURES_DENSITY_WGSL = /* wgsl */ `
struct FeatParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  need_grad: u32,
  ao_row_offset: u32,
  jet_stride: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: FeatParams;
@group(0) @binding(1) var<storage, read> ao_jets: array<f32>;
@group(0) @binding(2) var<storage, read> p0: array<f32>;
@group(0) @binding(3) var<storage, read_write> features: array<f32>; // [npts * 5]

@compute @workgroup_size(64, 1, 1)
fn xc_features_density(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g_local: u32 = gid.x;
  if (g_local >= params.tile_count) {
    return;
  }
  let ao_base: u32 = (params.ao_row_offset + g_local) * params.nao;
  let p0_base: u32 = g_local * params.nao;
  let do_grad: bool = params.need_grad != 0u;
  let stride: u32 = params.jet_stride;

  var rho: f32 = 0.0;
  var gx: f32 = 0.0;
  var gy: f32 = 0.0;
  var gz: f32 = 0.0;

  for (var mu: u32 = 0u; mu < params.nao; mu = mu + 1u) {
    let pv: f32 = p0[p0_base + mu];
    let a_idx: u32 = ao_base + mu;
    rho = fma(pv, ao_jets[a_idx], rho);
    if (do_grad) {
      gx = fma(pv, ao_jets[stride + a_idx], gx);
      gy = fma(pv, ao_jets[2u * stride + a_idx], gy);
      gz = fma(pv, ao_jets[3u * stride + a_idx], gz);
    }
  }

  let out_base: u32 = (params.point_offset + g_local) * 5u;
  features[out_base + 0u] = max(0.0, rho);
  features[out_base + 1u] = 2.0 * gx;
  features[out_base + 2u] = 2.0 * gy;
  features[out_base + 3u] = 2.0 * gz;
  features[out_base + 4u] = 0.0;
}
`;

/**
 * Accumulate one axis of kinetic energy density tau += 0.5 * sum_mu P_k[g, mu] * dPhi_k[g, mu].
 * Reuses a single P_tmp buffer across k = x, y, z to minimize VRAM footprint.
 */
export const XC_FEATURES_TAU_AXIS_WGSL = /* wgsl */ `
struct TauAxisParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  ao_elem_offset: u32, // jet_k * jet_stride + ao_row_offset * nao
};

@group(0) @binding(0) var<uniform> params: TauAxisParams;
@group(0) @binding(1) var<storage, read> ao_jets: array<f32>;
@group(0) @binding(2) var<storage, read> pk: array<f32>;
@group(0) @binding(3) var<storage, read_write> features: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn xc_features_tau_axis(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g_local: u32 = gid.x;
  if (g_local >= params.tile_count) {
    return;
  }
  let ao_base: u32 = params.ao_elem_offset + g_local * params.nao;
  let pk_base: u32 = g_local * params.nao;
  var acc: f32 = 0.0;
  for (var mu: u32 = 0u; mu < params.nao; mu = mu + 1u) {
    acc = fma(pk[pk_base + mu], ao_jets[ao_base + mu], acc);
  }
  let idx: u32 = (params.point_offset + g_local) * 5u + 4u;
  features[idx] = max(0.0, features[idx] + 0.5 * acc);
}
`;

/**
 * Compute all 5 density features (rho, gx, gy, gz, tau) from occupied orbital factor
 * projections M0 = Phi * B_occ, Mk = dPhi_k * B_occ (shape [B, nocc]).
 * Guarantees exact rho >= 0 and von Weizsacker tau >= |grad rho|^2 / (8 rho) even in f32!
 */
export const XC_FEATURES_FACTOR_WGSL = /* wgsl */ `
struct FactorFeatParams {
  point_offset: u32,
  tile_count: u32,
  nocc: u32,
  flags: u32, // bit 0: need_grad, bit 1: need_tau
};

@group(0) @binding(0) var<uniform> params: FactorFeatParams;
@group(0) @binding(1) var<storage, read> m0: array<f32>;
@group(0) @binding(2) var<storage, read> mx: array<f32>;
@group(0) @binding(3) var<storage, read> my: array<f32>;
@group(0) @binding(4) var<storage, read> mz: array<f32>;
@group(0) @binding(5) var<storage, read_write> features: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn xc_features_factor(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g_local: u32 = gid.x;
  if (g_local >= params.tile_count) {
    return;
  }
  let base: u32 = g_local * params.nocc;
  let do_grad: bool = (params.flags & 1u) != 0u;
  let do_tau: bool = (params.flags & 2u) != 0u;

  var rho: f32 = 0.0;
  var gx: f32 = 0.0;
  var gy: f32 = 0.0;
  var gz: f32 = 0.0;
  var tau: f32 = 0.0;

  for (var i: u32 = 0u; i < params.nocc; i = i + 1u) {
    let idx: u32 = base + i;
    let v0: f32 = m0[idx];
    rho = fma(v0, v0, rho);
    if (do_grad) {
      let vx: f32 = mx[idx];
      let vy: f32 = my[idx];
      let vz: f32 = mz[idx];
      gx = fma(v0, vx, gx);
      gy = fma(v0, vy, gy);
      gz = fma(v0, vz, gz);
      if (do_tau) {
        tau = fma(vx, vx, fma(vy, vy, fma(vz, vz, tau)));
      }
    }
  }

  let out_base: u32 = (params.point_offset + g_local) * 5u;
  features[out_base + 0u] = rho;
  features[out_base + 1u] = 2.0 * gx;
  features[out_base + 2u] = 2.0 * gy;
  features[out_base + 3u] = 2.0 * gz;
  features[out_base + 4u] = 0.5 * tau;
}
`;

/**
 * Form combined weighted GGA/LDA AO matrix:
 *   W0[g, mu] = 0.5 * w_rho * Phi[g, mu] + sum_k w_gk * dPhi_k[g, mu]
 * Followed by M += Phi^T * W0 and V_xc = M + M^T (1 single GEMM for all of LDA+GGA!).
 */
export const XC_WEIGHT_GGA_WGSL = /* wgsl */ `
struct WeightParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  need_grad: u32,
  ao_row_offset: u32,
  jet_stride: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: WeightParams;
@group(0) @binding(1) var<storage, read> ao_jets: array<f32>;
@group(0) @binding(2) var<storage, read> xc_weights: array<f32>; // [npts * 5]
@group(0) @binding(3) var<storage, read_write> w0_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn xc_weight_gga(@builtin(global_invocation_id) gid: vec3<u32>) {
  let mu: u32 = gid.x;
  let g_local: u32 = gid.y;
  if (g_local >= params.tile_count || mu >= params.nao) {
    return;
  }
  let w_base: u32 = (params.point_offset + g_local) * 5u;
  let ao_idx: u32 = (params.ao_row_offset + g_local) * params.nao + mu;
  let stride: u32 = params.jet_stride;
  var acc: f32 = 0.5 * xc_weights[w_base + 0u] * ao_jets[ao_idx];
  if (params.need_grad != 0u) {
    acc = fma(xc_weights[w_base + 1u], ao_jets[stride + ao_idx], acc);
    acc = fma(xc_weights[w_base + 2u], ao_jets[2u * stride + ao_idx], acc);
    acc = fma(xc_weights[w_base + 3u], ao_jets[3u * stride + ao_idx], acc);
  }
  w0_out[g_local * params.nao + mu] = acc;
}
`;

/**
 * Form weighted kinetic AO matrix for mGGA:
 *   Wk[g, mu] = w_tau[g] * dPhi_k[g, mu]
 * Followed by V_kin += dPhi_k^T * Wk.
 */
export const XC_WEIGHT_TAU_WGSL = /* wgsl */ `
struct WeightTauParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  ao_elem_offset: u32, // jet_k * jet_stride + ao_row_offset * nao
};

@group(0) @binding(0) var<uniform> params: WeightTauParams;
@group(0) @binding(1) var<storage, read> ao_jets: array<f32>;
@group(0) @binding(2) var<storage, read> xc_weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> wk_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn xc_weight_tau(@builtin(global_invocation_id) gid: vec3<u32>) {
  let mu: u32 = gid.x;
  let g_local: u32 = gid.y;
  if (g_local >= params.tile_count || mu >= params.nao) {
    return;
  }
  let w_tau: f32 = xc_weights[(params.point_offset + g_local) * 5u + 4u];
  let ao_idx: u32 = params.ao_elem_offset + g_local * params.nao + mu;
  wk_out[g_local * params.nao + mu] = w_tau * ao_jets[ao_idx];
}
`;

/**
 * Symmetrize accumulated M = Phi^T * W0 and optionally add kinetic V_kin:
 *   V_xc[r, c] = M[r, c] + M[c, r] + (add_kin ? V_kin[r, c] : 0)
 */
export const XC_SYMMETRIZE_VXC_WGSL = /* wgsl */ `
struct SymParams {
  nao: u32,
  add_kin: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: SymParams;
@group(0) @binding(1) var<storage, read> mat_m: array<f32>;
@group(0) @binding(2) var<storage, read> mat_kin: array<f32>;
@group(0) @binding(3) var<storage, read_write> vxc_out: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn xc_symmetrize_vxc(@builtin(global_invocation_id) gid: vec3<u32>) {
  let col: u32 = gid.x;
  let row: u32 = gid.y;
  if (row >= params.nao || col >= params.nao) {
    return;
  }
  let idx: u32 = row * params.nao + col;
  let idx_t: u32 = col * params.nao + row;
  var val: f32 = mat_m[idx] + mat_m[idx_t];
  if (params.add_kin != 0u) {
    val = val + 0.5 * (mat_kin[idx] + mat_kin[idx_t]);
  }
  vxc_out[idx] = val;
}
`;

/**
 * In-GPU unpolarized LDA (PW92) and GGA (PBE) point functional matching
 * src/dft/xc_point.hpp constants, enabling true 1-round-trip SCF XC evaluation
 * (upload D -> 1 submit -> read back V_xc + [E_xc, electrons]).
 */
export const XC_EVAL_LDA_PBE_WGSL = /* wgsl */ `
struct PointXcParams {
  point_offset: u32,
  tile_count: u32,
  is_pbe: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: PointXcParams;
@group(0) @binding(1) var<storage, read> grid_points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> features: array<f32>; // [npts * 5]
@group(0) @binding(3) var<storage, read_write> xc_weights: array<f32>; // [npts * 5]
@group(0) @binding(4) var<storage, read_write> point_scalars: array<vec2<f32>>; // (w*e_xc, w*rho)

const PI: f32 = 3.14159265358979323846;
const CX_LDA: f32 = 0.7385587663820224;       // 0.75 * (3/pi)^(1/3)
const THREE_PI2_13: f32 = 3.093667726280136;  // (3*pi^2)^(1/3)
const THREE_PI2_23: f32 = 9.570780000496617;  // (3*pi^2)^(2/3)
const RS_FACTOR: f32 = 0.6203504908994001;    // (3/(4*pi))^(1/3)
const PBE_KAPPA: f32 = 0.804;
const PBE_BETA: f32 = 0.06672455060314922;
const PBE_GAMMA: f32 = 0.031090690869654895;  // (1 - ln(2)) / pi^2
const PBE_MU: f32 = 0.2195149727645171;       // beta * pi^2 / 3

@compute @workgroup_size(64, 1, 1)
fn xc_eval_lda_pbe(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g_local: u32 = gid.x;
  if (g_local >= params.tile_count) {
    return;
  }
  let g: u32 = params.point_offset + g_local;
  let w: f32 = grid_points[g].w;
  let base: u32 = g * 5u;
  let rho: f32 = max(0.0, features[base + 0u]);
  let gx: f32 = features[base + 1u];
  let gy: f32 = features[base + 2u];
  let gz: f32 = features[base + 3u];

  if (rho <= 1e-18) {
    xc_weights[base + 0u] = 0.0;
    xc_weights[base + 1u] = 0.0;
    xc_weights[base + 2u] = 0.0;
    xc_weights[base + 3u] = 0.0;
    xc_weights[base + 4u] = 0.0;
    point_scalars[g] = vec2<f32>(0.0, w * rho);
    return;
  }

  let is_pbe: bool = params.is_pbe != 0u;
  let rho13: f32 = pow(rho, 1.0 / 3.0);
  let rho43: f32 = rho * rho13;

  // Exchange (LDA Slater + optional PBE enhancement)
  let ex_lda: f32 = -CX_LDA * rho43;
  var ex: f32 = ex_lda;
  var vx_rho: f32 = -(4.0 / 3.0) * CX_LDA * rho13;
  var vx_g_scale: f32 = 0.0;

  let g2: f32 = gx * gx + gy * gy + gz * gz;
  if (is_pbe && g2 > 0.0) {
    let denom_s2: f32 = 4.0 * THREE_PI2_23 * rho43 * rho43;
    if (denom_s2 > 1e-36) {
      let s2: f32 = g2 / denom_s2;
      let u: f32 = (PBE_MU / PBE_KAPPA) * s2;
      let inv_1pu: f32 = 1.0 / (1.0 + u);
      let fx: f32 = 1.0 + PBE_KAPPA * (1.0 - inv_1pu);
      let dfx_ds2: f32 = PBE_MU * inv_1pu * inv_1pu;
      ex = ex_lda * fx;
      vx_rho = -(4.0 / 3.0) * CX_LDA * rho13 * (fx - 2.0 * s2 * dfx_ds2);
      vx_g_scale = (-CX_LDA / (2.0 * THREE_PI2_23 * rho43)) * dfx_ds2;
    }
  }

  // Correlation (unpolarized PW92)
  let pw_a: f32 = select(0.031091, 0.0310907, is_pbe);
  let rs: f32 = RS_FACTOR / rho13;
  let rs_sqrt: f32 = sqrt(rs);
  let rs_32: f32 = rs * rs_sqrt;
  let q0: f32 = -2.0 * pw_a * (1.0 + 0.21370 * rs);
  let q1: f32 = 2.0 * pw_a * (7.5957 * rs_sqrt + 3.5876 * rs + 1.6382 * rs_32 + 0.49294 * rs * rs);
  let q1p: f32 = 2.0 * pw_a * (0.5 * 7.5957 / rs_sqrt + 3.5876 + 1.5 * 1.6382 * rs_sqrt + 2.0 * 0.49294 * rs);
  let log_term: f32 = log(1.0 + 1.0 / q1);
  let eps_c: f32 = q0 * log_term;
  let deps_drs: f32 = -2.0 * pw_a * 0.21370 * log_term - (q0 * q1p) / (q1 * (q1 + 1.0));
  let deps_drho: f32 = -(rs / (3.0 * rho)) * deps_drs;

  var ec: f32 = rho * eps_c;
  var vc_rho: f32 = eps_c + rho * deps_drho;
  var vc_g_scale: f32 = 0.0;

  if (is_pbe && g2 > 0.0) {
    let rho73: f32 = rho * rho43;
    let t2_factor: f32 = PI / (16.0 * THREE_PI2_13 * rho73);
    let t2: f32 = g2 * t2_factor;
    let neg_ec_over_g: f32 = -eps_c / PBE_GAMMA;
    if (neg_ec_over_g < 80.0 && neg_ec_over_g > 1e-7) {
      let exp_val: f32 = exp(neg_ec_over_g);
      let expm1_val: f32 = exp_val - 1.0;
      let a_pbe: f32 = PBE_BETA / (PBE_GAMMA * expm1_val);
      let y: f32 = a_pbe * t2;
      let y2: f32 = y * y;
      let denom: f32 = 1.0 + y + y2;
      let num: f32 = 1.0 + y;
      let frac: f32 = num / denom;
      let q_h: f32 = 1.0 + (PBE_BETA / PBE_GAMMA) * t2 * frac;
      let h_val: f32 = PBE_GAMMA * log(q_h);

      let denom2: f32 = denom * denom;
      let dh_dt2: f32 = (PBE_BETA / q_h) * ((1.0 + 2.0 * y) / denom2);
      let dh_da: f32 = (PBE_BETA * t2 * t2 / q_h) * (-y * (2.0 + y) / denom2);
      let da_deps: f32 = (a_pbe * a_pbe / PBE_BETA) * exp_val;
      let dt2_drho: f32 = -(7.0 / 3.0) * t2 / rho;

      ec = rho * (eps_c + h_val);
      vc_rho = (eps_c + h_val) + rho * ((1.0 + dh_da * da_deps) * deps_drho + dh_dt2 * dt2_drho);
      vc_g_scale = rho * dh_dt2 * (2.0 * t2_factor);
    }
  }

  let v_rho: f32 = vx_rho + vc_rho;
  let v_g_scale: f32 = vx_g_scale + vc_g_scale;

  xc_weights[base + 0u] = w * v_rho;
  xc_weights[base + 1u] = w * v_g_scale * gx;
  xc_weights[base + 2u] = w * v_g_scale * gy;
  xc_weights[base + 3u] = w * v_g_scale * gz;
  xc_weights[base + 4u] = 0.0;
  point_scalars[g] = vec2<f32>(w * (ex + ec), w * rho);
}
`;

/**
 * Parallel workgroup reduction of point_scalars[npts] = (w*e_xc, w*rho) into
 * compact per-workgroup partial sums (only ~400 vec2<f32> = 3.2 KB for 100k pts,
 * summed in FP64 on the host for zero accumulation drift).
 */
export const XC_REDUCE_SCALARS_WGSL = /* wgsl */ `
struct ReduceParams {
  npts: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: ReduceParams;
@group(0) @binding(1) var<storage, read> point_scalars: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read_write> partials: array<vec2<f32>>;

var<workgroup> sh_sum: array<vec2<f32>, 256>;

@compute @workgroup_size(256, 1, 1)
fn xc_reduce_scalars(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let idx: u32 = wg_id.x * 256u + lid.x;
  var acc: vec2<f32> = vec2<f32>(0.0, 0.0);
  if (idx < params.npts) {
    acc = point_scalars[idx];
  }
  sh_sum[lid.x] = acc;
  workgroupBarrier();

  for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
    if (lid.x < stride) {
      sh_sum[lid.x] = sh_sum[lid.x] + sh_sum[lid.x + stride];
    }
    workgroupBarrier();
  }

  if (lid.x == 0u) {
    partials[wg_id.x] = sh_sum[0u];
  }
}
`;

// ---------------------------------------------------------------------------
// Basis & Grid Packing + Pure-JS Reference Mirror (for unit tests)
// ---------------------------------------------------------------------------

/** Pack AoBasis JSON descriptor into GPU-ready typed arrays (~20-60 KB). */
export function packXcBasisForGpu(basisJson) {
  if (!basisJson || !Array.isArray(basisJson.shells) || !Array.isArray(basisJson.aos)) {
    throw new Error("Invalid XC basis JSON.");
  }
  const {natom, nprimitive, nao, centers, primitives, shells, aos} = basisJson;
  if (!natom || !nprimitive || !nao || centers.length !== 3 * natom || primitives.length !== 2 * nprimitive || aos.length !== nao) {
    throw new Error("Malformed XC basis dimensions.");
  }

  const centersF32 = new Float32Array(natom * 4);
  for (let a = 0; a < natom; a++) {
    centersF32[4 * a + 0] = centers[3 * a + 0];
    centersF32[4 * a + 1] = centers[3 * a + 1];
    centersF32[4 * a + 2] = centers[3 * a + 2];
    centersF32[4 * a + 3] = 0;
  }

  const primitivesF32 = new Float32Array(nprimitive * 2);
  for (let i = 0; i < 2 * nprimitive; i++) primitivesF32[i] = primitives[i];

  const nshell = shells.length;
  const shellsU32 = new Uint32Array(nshell * 8);
  for (let s = 0; s < nshell; s++) {
    const sh = shells[s];
    shellsU32[8 * s + 0] = sh.atom;
    shellsU32[8 * s + 1] = sh.primitiveBegin;
    shellsU32[8 * s + 2] = sh.primitiveCount;
    shellsU32[8 * s + 3] = sh.aoBegin;
    shellsU32[8 * s + 4] = sh.aoCount;
  }

  const aosRaw = new ArrayBuffer(nao * 32);
  const aosU32 = new Uint32Array(aosRaw);
  const aosF32 = new Float32Array(aosRaw);
  for (let ao = 0; ao < nao; ao++) {
    const terms = aos[ao].terms;
    const base = ao * 8;
    aosU32[base + 0] = terms.length;
    for (let t = 0; t < terms.length && t < 3; t++) {
      const [lx, ly, lz, w] = terms[t];
      aosU32[base + 1 + t] = (lx & 3) | ((ly & 3) << 2) | ((lz & 3) << 4);
      aosF32[base + 4 + t] = w;
    }
  }

  return {natom, nprimitive, nao, nshell, centersF32, primitivesF32, shellsU32, aosRaw};
}

/** Pack molecular quadrature grid points[3*npts] and weights[npts] into vec4<f32>. */
export function packXcGridForGpu(points, weights, npts) {
  const gridF32 = new Float32Array(npts * 4);
  for (let g = 0; g < npts; g++) {
    gridF32[4 * g + 0] = points[3 * g + 0];
    gridF32[4 * g + 1] = points[3 * g + 1];
    gridF32[4 * g + 2] = points[3 * g + 2];
    gridF32[4 * g + 3] = weights[g];
  }
  return gridF32;
}

/**
 * Pure-JS FP32 (Math.fround) mirror of AO_EVAL_TILE_WGSL for unit-test parity
 * checks without a GPU driver. Returns {phi, dphiX, dphiY, dphiZ}.
 */
export function evaluateAoGradTileFp32Reference(basisJson, gridPointsF32, pointOffset, tileCount, needGrad = true) {
  const f = Math.fround;
  const packed = packXcBasisForGpu(basisJson);
  const {nao, nshell, centersF32, primitivesF32, shellsU32, aosRaw} = packed;
  const aosU32 = new Uint32Array(aosRaw);
  const aosF32 = new Float32Array(aosRaw);

  const phi = new Float32Array(tileCount * nao);
  const dphiX = needGrad ? new Float32Array(tileCount * nao) : null;
  const dphiY = needGrad ? new Float32Array(tileCount * nao) : null;
  const dphiZ = needGrad ? new Float32Array(tileCount * nao) : null;

  for (let s = 0; s < nshell; s++) {
    const atom = shellsU32[8 * s + 0];
    const pBeg = shellsU32[8 * s + 1];
    const pCnt = shellsU32[8 * s + 2];
    const aoBeg = shellsU32[8 * s + 3];
    const aoCnt = shellsU32[8 * s + 4];
    const cx = centersF32[4 * atom + 0];
    const cy = centersF32[4 * atom + 1];
    const cz = centersF32[4 * atom + 2];

    for (let g = 0; g < tileCount; g++) {
      const pIdx = (pointOffset + g) * 4;
      const dx = f(gridPointsF32[pIdx + 0] - cx);
      const dy = f(gridPointsF32[pIdx + 1] - cy);
      const dz = f(gridPointsF32[pIdx + 2] - cz);
      const r2 = f(f(f(dx * dx) + f(dy * dy)) + f(dz * dz));

      let r0 = f(0);
      let r1 = f(0);
      for (let p = pBeg; p < pBeg + pCnt; p++) {
        const alpha = primitivesF32[2 * p];
        const coeff = primitivesF32[2 * p + 1];
        const arg = f(-alpha * r2);
        if (arg > -87.0) {
          const e = f(coeff * f(Math.exp(arg)));
          r0 = f(r0 + e);
          r1 = f(r1 + f(f(-2.0 * alpha) * e));
        }
      }
      if (r0 === 0 && r1 === 0) continue;

      const dx2 = f(dx * dx), dy2 = f(dy * dy), dz2 = f(dz * dz);
      const xp = [f(1), dx, dx2, f(dx2 * dx), f(dx2 * dx2)];
      const yp = [f(1), dy, dy2, f(dy2 * dy), f(dy2 * dy2)];
      const zp = [f(1), dz, dz2, f(dz2 * dz), f(dz2 * dz2)];
      const rowBase = g * nao;

      for (let ao = aoBeg; ao < aoBeg + aoCnt; ao++) {
        const recBase = ao * 8;
        const tCnt = aosU32[recBase + 0];
        let val = f(0), gx = f(0), gy = f(0), gz = f(0);
        for (let t = 0; t < tCnt; t++) {
          const pl = aosU32[recBase + 1 + t];
          const w = aosF32[recBase + 4 + t];
          const lx = pl & 3, ly = (pl >> 2) & 3, lz = (pl >> 4) & 3;
          const px = xp[lx], py = yp[ly], pz = zp[lz];
          val = f(val + f(f(f(w * r0) * px) * f(py * pz)));
          if (needGrad) {
            const dpx = f(f((lx > 0 ? f(lx * xp[lx - 1]) : f(0)) * r0) + f(xp[lx + 1] * r1));
            const dpy = f(f((ly > 0 ? f(ly * yp[ly - 1]) : f(0)) * r0) + f(yp[ly + 1] * r1));
            const dpz = f(f((lz > 0 ? f(lz * zp[lz - 1]) : f(0)) * r0) + f(zp[lz + 1] * r1));
            gx = f(gx + f(f(w * dpx) * f(py * pz)));
            gy = f(gy + f(f(w * px) * f(dpy * pz)));
            gz = f(gz + f(f(w * px) * f(py * dpz)));
          }
        }
        phi[rowBase + ao] = val;
        if (needGrad) {
          dphiX[rowBase + ao] = gx;
          dphiY[rowBase + ao] = gy;
          dphiZ[rowBase + ao] = gz;
        }
      }
    }
  }
  return {phi, dphiX, dphiY, dphiZ};
}

// ---------------------------------------------------------------------------
// Resident-VRAM WebGPU DFT/XC Engine
// ---------------------------------------------------------------------------

const XC_KERNEL_SPECS = Object.freeze({
  ao_eval_tile: {code: AO_EVAL_TILE_WGSL, entryPoint: "ao_eval_tile"},
  gemm_64x64_f32: {code: GEMM_64X64_F32_WGSL, entryPoint: "gemm_64x64_f32"},
  xc_features_density: {code: XC_FEATURES_DENSITY_WGSL, entryPoint: "xc_features_density"},
  xc_features_tau_axis: {code: XC_FEATURES_TAU_AXIS_WGSL, entryPoint: "xc_features_tau_axis"},
  xc_features_factor: {code: XC_FEATURES_FACTOR_WGSL, entryPoint: "xc_features_factor"},
  xc_weight_gga: {code: XC_WEIGHT_GGA_WGSL, entryPoint: "xc_weight_gga"},
  xc_weight_tau: {code: XC_WEIGHT_TAU_WGSL, entryPoint: "xc_weight_tau"},
  xc_symmetrize_vxc: {code: XC_SYMMETRIZE_VXC_WGSL, entryPoint: "xc_symmetrize_vxc"},
  xc_eval_lda_pbe: {code: XC_EVAL_LDA_PBE_WGSL, entryPoint: "xc_eval_lda_pbe"},
  xc_reduce_scalars: {code: XC_REDUCE_SCALARS_WGSL, entryPoint: "xc_reduce_scalars"},
});

function align4(bytes) {
  return Math.max(4, Math.ceil(bytes / 4) * 4);
}

/**
 * Select safe VRAM cache and Metal GPU watchdog batching limits for the active
 * platform. On iOS/iPadOS/Android (or adapters exposing <= 256 MiB maxBufferSize),
 * cap resident AO VRAM caching to 48 MiB (safely under iOS Safari's ~1.5 GiB tab
 * ceiling) and flush command buffers every 4 tiles (8,192 pts, ~10-30 ms per
 * submit) so no single GPU submission approaches iOS Metal's 2-5 s watchdog.
 */
export function detectWebGpuXcProfile(deviceHandle, {
  userAgent = globalThis.navigator?.userAgent ?? "",
  maxTouchPoints = globalThis.navigator?.maxTouchPoints ?? 0,
} = {}) {
  const ua = String(userAgent || "");
  const isTouchMac = maxTouchPoints > 1 && /Macintosh/i.test(ua);
  const isMobileUa = /iPhone|iPad|iPod|Android/i.test(ua) || isTouchMac;
  const rawAdapterMaxBuffer = deviceHandle?.adapter?.limits?.maxBufferSize;
  const isSmallBufferAdapter =
    typeof rawAdapterMaxBuffer === "number" &&
    Number.isFinite(rawAdapterMaxBuffer) &&
    rawAdapterMaxBuffer > 0 &&
    rawAdapterMaxBuffer <= 256 * 1024 * 1024;
  const isMobile = isMobileUa || isSmallBufferAdapter;
  if (isMobile) {
    return Object.freeze({
      isMobile: true,
      tilePoints: 2048,
      maxVramCacheBytes: 48 * 1024 * 1024,
      maxMemoryBytes: 128 * 1024 * 1024,
      maxTilesPerSubmit: 4,
      sharedBufferBytes: 8 * 1024 * 1024,
    });
  }
  return Object.freeze({
    isMobile: false,
    tilePoints: 2048,
    maxVramCacheBytes: 192 * 1024 * 1024,
    maxMemoryBytes: 384 * 1024 * 1024,
    maxTilesPerSubmit: 0,
    sharedBufferBytes: 16 * 1024 * 1024,
  });
}

/**
 * Resident-VRAM WebGPU DFT/XC Engine.
 *
 * Upload basis (~20-60 KB) + quadrature grid (~1.6 MB) ONCE per geometry via
 * `prepareGeometry(...)`, then evaluate any number of SCF iterations via:
 *   - `evaluateInGpuLdaPbe(density, {isPbe, factorB})` (1 submit, 1 readback!)
 *   - `evaluateHybrid(density, pointEvaluator, {needGrad, needTau, factorB})` (all functionals!)
 *   - `evaluateHybridPassA(...)` + `evaluateHybridPassB(...)` (synchronous SAB C++ SCF hook!)
 */
export class WebGpuResidentXcEngine {
  constructor(deviceHandle, {
    tilePoints = 2048,
    maxVramCacheBytes = 192 * 1024 * 1024,
    maxMemoryBytes = 384 * 1024 * 1024,
    maxTilesPerSubmit = 0,
  } = {}) {
    if (!deviceHandle?.device || deviceHandle.lost) {
      throw new Error("WebGpuResidentXcEngine requires an active WebGPU device handle.");
    }
    this.deviceHandle = deviceHandle;
    this.device = deviceHandle.device;
    const bindingCap = deviceHandle.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
    const bufferCap = deviceHandle.limits?.maxBufferSize ?? bindingCap;
    this.maxBindingBytes = Math.min(bindingCap, bufferCap);
    this.maxMemoryBytes = maxMemoryBytes;
    this.maxVramCacheBytes = Math.min(maxVramCacheBytes, this.maxBindingBytes);
    this.defaultTilePoints = tilePoints;
    this.maxTilesPerSubmit = Number.isInteger(maxTilesPerSubmit) && maxTilesPerSubmit > 0 ? maxTilesPerSubmit : 0;
    this.pipelines = new Map();
    this.geometry = null;
    this.scratch = null;
    this.statsCounters = {
      aoDispatches: 0,
      gemmDispatches: 0,
      submits: 0,
      iterations: 0,
    };
  }

  _checkActive() {
    if (this.deviceHandle.lost) throw new Error("WebGPU device is lost.");
  }

  _getPipeline(name) {
    this._checkActive();
    let pipe = this.pipelines.get(name);
    if (pipe) return pipe;
    const spec = XC_KERNEL_SPECS[name];
    const module = this.device.createShaderModule({label: `gqc-xc-${name}`, code: spec.code});
    pipe = this.device.createComputePipeline({
      label: `gqc-xc-${name}-pipeline`,
      layout: "auto",
      compute: {module, entryPoint: spec.entryPoint},
    });
    this.pipelines.set(name, pipe);
    return pipe;
  }

  _createBuffer(size, usage, label) {
    const bytes = align4(size);
    if (bytes > this.maxBindingBytes || !this.deviceHandle.fitsStorageBuffer(bytes)) {
      throw new WebGpuCapacityError(`XC GPU buffer ${label} (${bytes} B) exceeds binding limit (${this.maxBindingBytes} B).`);
    }
    return this.device.createBuffer({label, size: bytes, usage});
  }

  _uploadBuffer(data, usage, label) {
    const buf = this._createBuffer(data.byteLength, usage, label);
    this.device.queue.writeBuffer(buf, 0, data);
    return buf;
  }

  _releaseGeometry() {
    if (this.geometry) {
      for (const buf of Object.values(this.geometry.buffers)) buf?.destroy?.();
      for (const buf of this.geometry.initUniforms ?? []) buf?.destroy?.();
      this.geometry = null;
    }
    if (this.scratch) {
      for (const buf of Object.values(this.scratch.buffers)) buf?.destroy?.();
      this.scratch = null;
    }
  }

  /**
   * Upload compact basis descriptor + quadrature grid ONCE per geometry.
   * Automatically chooses resident full-grid AO cache in VRAM when all 4 jet
   * arrays fit inside maxVramCacheBytes and single-binding limits; otherwise
   * allocates compact tile-streaming VRAM scratch (B = tilePoints).
   */
  prepareGeometry(basisJson, points, weights, npts, {needGrad = true, tilePoints = this.defaultTilePoints, allowVramCache = true} = {}) {
    this._checkActive();
    this._releaseGeometry();

    const started = performance.now();
    const packed = packXcBasisForGpu(basisJson);
    const gridF32 = packXcGridForGpu(points, weights, npts);
    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const storageIn = u.STORAGE | u.COPY_DST;
    const storageRw = u.STORAGE | u.COPY_DST | u.COPY_SRC;

    const centersBuf = this._uploadBuffer(packed.centersF32, storageIn, "xc-centers");
    const primsBuf = this._uploadBuffer(packed.primitivesF32, storageIn, "xc-primitives");
    const shellsBuf = this._uploadBuffer(packed.shellsU32, storageIn, "xc-shells");
    const aosBuf = this._uploadBuffer(packed.aosRaw, storageIn, "xc-aos");
    const gridBuf = this._uploadBuffer(gridF32, storageIn, "xc-grid-points");

    // Decide whether full-grid AO jets fit comfortably in ONE storage buffer in VRAM.
    const jetCount = needGrad ? 4 : 1;
    const fullAllJetsBytes = npts * packed.nao * jetCount * 4;
    const cacheAOsInVram =
      allowVramCache &&
      fullAllJetsBytes <= this.maxBindingBytes &&
      fullAllJetsBytes <= this.maxVramCacheBytes;

    const effTile = Math.min(npts, Math.max(64, tilePoints));
    const aoRows = cacheAOsInVram ? npts : effTile;
    const jetStride = aoRows * packed.nao;
    const aoAllJetsBytes = Math.max(4, jetStride * jetCount * 4);

    // Single jet-major AO buffer in VRAM (keeps all shaders <= 6 storage bindings!).
    const aoJetsBuf = this._createBuffer(aoAllJetsBytes, storageRw, "xc-ao-jets");

    const tileWorkBytes = Math.max(4, effTile * packed.nao * 4);
    const workBuf = this._createBuffer(tileWorkBytes, storageRw, "xc-tile-work");
    const nao2Bytes = Math.max(4, packed.nao * packed.nao * 4);
    const densityBuf = this._createBuffer(nao2Bytes, storageIn, "xc-density");
    const matMBuf = this._createBuffer(nao2Bytes, storageRw, "xc-mat-m");
    const matKinBuf = this._createBuffer(nao2Bytes, storageRw, "xc-mat-kin");
    const vxcBuf = this._createBuffer(nao2Bytes, storageRw, "xc-vxc");
    const vxcReadback = this._createBuffer(nao2Bytes, u.MAP_READ | u.COPY_DST, "xc-vxc-readback");

    const featuresBytes = Math.max(4, npts * 5 * 4);
    const featuresBuf = this._createBuffer(featuresBytes, storageRw, "xc-features");
    const featuresReadback = this._createBuffer(featuresBytes, u.MAP_READ | u.COPY_DST, "xc-features-readback");
    const xcWeightsBuf = this._createBuffer(featuresBytes, storageRw, "xc-weights");
    const pointScalarsBuf = this._createBuffer(Math.max(4, npts * 8), storageRw, "xc-point-scalars");
    const reduceGroups = Math.ceil(npts / 256);
    const partialsBuf = this._createBuffer(Math.max(4, reduceGroups * 8), storageRw, "xc-partials");
    const partialsReadback = this._createBuffer(Math.max(4, reduceGroups * 8), u.MAP_READ | u.COPY_DST, "xc-partials-readback");

    const uniformUsage = u.UNIFORM | u.COPY_DST;
    const symParamBuf = this._createBuffer(16, uniformUsage, "xc-sym-params");
    const pointXcParamBuf = this._createBuffer(16, uniformUsage, "xc-point-params");
    const reduceParamBuf = this._createBuffer(16, uniformUsage, "xc-reduce-params");

    const uploadBytes =
      packed.centersF32.byteLength +
      packed.primitivesF32.byteLength +
      packed.shellsU32.byteLength +
      packed.aosRaw.byteLength +
      gridF32.byteLength;

    this.geometry = {
      basisJson,
      packed,
      npts,
      nao: packed.nao,
      nshell: packed.nshell,
      needGrad,
      tilePoints: effTile,
      jetStride,
      cacheAOsInVram,
      aoCached: false,
      weightsF32: Float32Array.from(weights.slice ? weights.slice(0, npts) : Array.from({length: npts}, (_, i) => weights[i])),
      uploadBytes,
      vramAoBytes: aoAllJetsBytes,
      buffers: {centersBuf, primsBuf, shellsBuf, aosBuf, gridBuf},
    };
    this.scratch = {
      reduceGroups,
      factorCapacity: 0,
      buffers: {
        aoJetsBuf,
        workBuf,
        densityBuf,
        matMBuf,
        matKinBuf,
        vxcBuf,
        vxcReadback,
        featuresBuf,
        featuresReadback,
        xcWeightsBuf,
        pointScalarsBuf,
        partialsBuf,
        partialsReadback,
        symParamBuf,
        pointXcParamBuf,
        reduceParamBuf,
        factorBuf: null,
        m0Buf: null,
        mxBuf: null,
        myBuf: null,
        mzBuf: null,
      },
    };

    // If full AO cache fits in VRAM, evaluate Phi & dPhi ONCE right now!
    if (cacheAOsInVram) {
      this._populateVramAoCache();
    }

    return {
      nao: packed.nao,
      nshell: packed.nshell,
      npts,
      tilePoints: effTile,
      cacheAOsInVram,
      uploadBytes,
      vramAoBytes: this.geometry.vramAoBytes,
      setupMs: performance.now() - started,
    };
  }

  _ensureFactorBuffers(nocc) {
    if (this.scratch.factorCapacity >= nocc && this.scratch.buffers.factorBuf) return;
    const {nao, tilePoints} = this.geometry;
    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const b = this.scratch.buffers;
    b.factorBuf?.destroy?.();
    b.m0Buf?.destroy?.();
    b.mxBuf?.destroy?.();
    b.myBuf?.destroy?.();
    b.mzBuf?.destroy?.();
    b.factorBuf = this._createBuffer(nao * nocc * 4, u.STORAGE | u.COPY_DST, "xc-factor-b");
    const mBytes = tilePoints * nocc * 4;
    b.m0Buf = this._createBuffer(mBytes, u.STORAGE | u.COPY_DST | u.COPY_SRC, "xc-m0");
    b.mxBuf = this._createBuffer(mBytes, u.STORAGE | u.COPY_DST | u.COPY_SRC, "xc-mx");
    b.myBuf = this._createBuffer(mBytes, u.STORAGE | u.COPY_DST | u.COPY_SRC, "xc-my");
    b.mzBuf = this._createBuffer(mBytes, u.STORAGE | u.COPY_DST | u.COPY_SRC, "xc-mz");
    this.scratch.factorCapacity = nocc;
  }

  _makeUniformBuffer(data, label) {
    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    return this._uploadBuffer(data, u.UNIFORM | u.COPY_DST, label);
  }

  _encodeAoEvalTile(encoder, pointOffset, tileCount, outRowOffset, tempUniforms) {
    const g = this.geometry;
    const b = this.scratch.buffers;
    const uBuf = this._makeUniformBuffer(
      new Uint32Array([pointOffset, tileCount, g.nao, g.nshell, g.needGrad ? 1 : 0, outRowOffset, g.jetStride, 0]),
      "xc-ao-u",
    );
    tempUniforms.push(uBuf);
    const pipe = this._getPipeline("ao_eval_tile");
    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: uBuf}},
        {binding: 1, resource: {buffer: g.buffers.gridBuf}},
        {binding: 2, resource: {buffer: g.buffers.centersBuf}},
        {binding: 3, resource: {buffer: g.buffers.primsBuf}},
        {binding: 4, resource: {buffer: g.buffers.shellsBuf}},
        {binding: 5, resource: {buffer: g.buffers.aosBuf}},
        {binding: 6, resource: {buffer: b.aoJetsBuf}},
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(tileCount / XC_AO_WORKGROUP_SIZE), g.nshell, 1);
    pass.end();
    this.statsCounters.aoDispatches++;
  }

  _encodeGemm(encoder, bufA, bufB, bufC, m, n, k, {transA = false, transB = false, offsetA = 0, offsetB = 0, alpha = 1, beta = 0}, tempUniforms) {
    const raw = new ArrayBuffer(32);
    const u32 = new Uint32Array(raw, 0, 6);
    const f32 = new Float32Array(raw, 24, 2);
    u32[0] = m;
    u32[1] = n;
    u32[2] = k;
    u32[3] = (transA ? 1 : 0) | (transB ? 2 : 0);
    u32[4] = offsetA;
    u32[5] = offsetB;
    f32[0] = alpha;
    f32[1] = beta;
    const uBuf = this._makeUniformBuffer(raw, "xc-gemm-u");
    tempUniforms.push(uBuf);
    const pipe = this._getPipeline("gemm_64x64_f32");
    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: uBuf}},
        {binding: 1, resource: {buffer: bufA}},
        {binding: 2, resource: {buffer: bufB}},
        {binding: 3, resource: {buffer: bufC}},
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(n / XC_GEMM_TILE_N), Math.ceil(m / XC_GEMM_TILE_M), 1);
    pass.end();
    this.statsCounters.gemmDispatches++;
  }

  _populateVramAoCache() {
    const g = this.geometry;
    const tempUniforms = [];
    let encoder = this.device.createCommandEncoder({label: "xc-ao-cache-init"});
    let tilesInBatch = 0;
    for (let off = 0; off < g.npts; off += g.tilePoints) {
      const cnt = Math.min(g.tilePoints, g.npts - off);
      this._encodeAoEvalTile(encoder, off, cnt, off, tempUniforms);
      tilesInBatch++;
      if (this.maxTilesPerSubmit > 0 && tilesInBatch >= this.maxTilesPerSubmit && off + cnt < g.npts) {
        this.device.queue.submit([encoder.finish()]);
        this.statsCounters.submits++;
        encoder = this.device.createCommandEncoder({label: "xc-ao-cache-init"});
        tilesInBatch = 0;
      }
    }
    this.device.queue.submit([encoder.finish()]);
    this.statsCounters.submits++;
    // Keep init uniform buffers alive until geometry release so Apple Metal
    // never sees destroyed uniforms on in-flight AO cache command buffers.
    g.initUniforms = tempUniforms;
    g.aoCached = true;
  }

  async _readbackF32(readbackBuf, byteLength) {
    const mapMode = globalThis.GPUMapMode?.READ ?? MAP_MODE_READ;
    await readbackBuf.mapAsync(mapMode, 0, byteLength);
    try {
      return new Float32Array(readbackBuf.getMappedRange(0, byteLength)).slice();
    } finally {
      readbackBuf.unmap();
    }
  }

  /**
   * Diagnostic / parity verification helper: evaluate GPU AO values & gradients
   * on a slice [pointOffset, pointOffset + count) and read back for comparison
   * against WASM FP64 AoBasis::evaluate.
   */
  async evaluateAoSliceForVerification(pointOffset, count) {
    this._checkActive();
    const g = this.geometry;
    const b = this.scratch.buffers;
    if (count > g.tilePoints) throw new RangeError(`Verification slice ${count} exceeds tilePoints ${g.tilePoints}`);

    const tempUniforms = [];
    const outRow = g.cacheAOsInVram ? pointOffset : 0;
    const encoder = this.device.createCommandEncoder({label: "xc-ao-verify"});
    if (!g.cacheAOsInVram || !g.aoCached) {
      this._encodeAoEvalTile(encoder, pointOffset, count, outRow, tempUniforms);
    }
    const bytes = count * g.nao * 4;
    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const rPhi = this._createBuffer(bytes, u.MAP_READ | u.COPY_DST, "verify-phi");
    const rDx = g.needGrad ? this._createBuffer(bytes, u.MAP_READ | u.COPY_DST, "verify-dx") : null;
    const rDy = g.needGrad ? this._createBuffer(bytes, u.MAP_READ | u.COPY_DST, "verify-dy") : null;
    const rDz = g.needGrad ? this._createBuffer(bytes, u.MAP_READ | u.COPY_DST, "verify-dz") : null;
    const srcByteOffset = outRow * g.nao * 4;
    const jetStrideBytes = g.jetStride * 4;
    encoder.copyBufferToBuffer(b.aoJetsBuf, srcByteOffset, rPhi, 0, bytes);
    if (g.needGrad) {
      encoder.copyBufferToBuffer(b.aoJetsBuf, jetStrideBytes + srcByteOffset, rDx, 0, bytes);
      encoder.copyBufferToBuffer(b.aoJetsBuf, 2 * jetStrideBytes + srcByteOffset, rDy, 0, bytes);
      encoder.copyBufferToBuffer(b.aoJetsBuf, 3 * jetStrideBytes + srcByteOffset, rDz, 0, bytes);
    }
    this.device.queue.submit([encoder.finish()]);
    this.statsCounters.submits++;
    for (const buf of tempUniforms) buf.destroy?.();

    try {
      const phi = await this._readbackF32(rPhi, bytes);
      const dphiX = g.needGrad ? await this._readbackF32(rDx, bytes) : null;
      const dphiY = g.needGrad ? await this._readbackF32(rDy, bytes) : null;
      const dphiZ = g.needGrad ? await this._readbackF32(rDz, bytes) : null;
      return {phi, dphiX, dphiY, dphiZ};
    } finally {
      rPhi.destroy?.();
      rDx?.destroy?.();
      rDy?.destroy?.();
      rDz?.destroy?.();
    }
  }

  /**
   * Mode 1: True 1-Round-Trip In-GPU LDA (PW92) or GGA (PBE) XC evaluation.
   *
   * Uploads ONLY D (or low-rank B_occ), runs ALL tiles (AO eval + features +
   * in-GPU PBE/LDA + potential contraction + symmetrization + E_xc reduction)
   * inside ONE device.queue.submit(), and reads back ONLY V_xc + [E_xc, electrons].
   */
  async evaluateInGpuLdaPbe(density, {isPbe = true, factorB = null, nocc = 0} = {}) {
    this._checkActive();
    const t0 = performance.now();
    const g = this.geometry;
    const b = this.scratch.buffers;
    const useFactor = Boolean(factorB && nocc > 0);
    const needGrad = isPbe && g.needGrad;

    if (useFactor) {
      this._ensureFactorBuffers(nocc);
      const f32 = factorB instanceof Float32Array ? factorB : Float32Array.from(factorB);
      this.device.queue.writeBuffer(b.factorBuf, 0, f32);
    } else {
      const d32 = density instanceof Float32Array ? density : Float32Array.from(density);
      this.device.queue.writeBuffer(b.densityBuf, 0, d32);
    }

    this.device.queue.writeBuffer(b.reduceParamBuf, 0, new Uint32Array([g.npts, 0, 0, 0]));
    this.device.queue.writeBuffer(b.symParamBuf, 0, new Uint32Array([g.nao, 0, 0, 0]));

    const tempUniforms = [];
    try {
      let encoder = this.device.createCommandEncoder({label: "xc-1rt-lda-pbe"});

      const featDensPipe = this._getPipeline("xc_features_density");
      const featFactPipe = this._getPipeline("xc_features_factor");
      const pointXcPipe = this._getPipeline("xc_eval_lda_pbe");
      const weightGgaPipe = this._getPipeline("xc_weight_gga");
      const reducePipe = this._getPipeline("xc_reduce_scalars");
      const symPipe = this._getPipeline("xc_symmetrize_vxc");

      let tileIdx = 0;
      let tilesInBatch = 0;
      for (let off = 0; off < g.npts; off += g.tilePoints) {
        const cnt = Math.min(g.tilePoints, g.npts - off);
        const aoRowOff = g.cacheAOsInVram ? off : 0;
        const aoElemOff = aoRowOff * g.nao;

        // Single AO evaluation per tile (never recomputed for Pass B in 1-RT mode!).
        if (!g.cacheAOsInVram) {
          this._encodeAoEvalTile(encoder, off, cnt, 0, tempUniforms);
        }

        if (useFactor) {
          this._encodeGemm(encoder, b.aoJetsBuf, b.factorBuf, b.m0Buf, cnt, nocc, g.nao, {offsetA: aoElemOff}, tempUniforms);
          if (needGrad) {
            this._encodeGemm(encoder, b.aoJetsBuf, b.factorBuf, b.mxBuf, cnt, nocc, g.nao, {offsetA: g.jetStride + aoElemOff}, tempUniforms);
            this._encodeGemm(encoder, b.aoJetsBuf, b.factorBuf, b.myBuf, cnt, nocc, g.nao, {offsetA: 2 * g.jetStride + aoElemOff}, tempUniforms);
            this._encodeGemm(encoder, b.aoJetsBuf, b.factorBuf, b.mzBuf, cnt, nocc, g.nao, {offsetA: 3 * g.jetStride + aoElemOff}, tempUniforms);
          }
          const fU = this._makeUniformBuffer(new Uint32Array([off, cnt, nocc, needGrad ? 1 : 0]), "xc-ff-u");
          tempUniforms.push(fU);
          const fBg = this.device.createBindGroup({
            layout: featFactPipe.getBindGroupLayout(0),
            entries: [
              {binding: 0, resource: {buffer: fU}},
              {binding: 1, resource: {buffer: b.m0Buf}},
              {binding: 2, resource: {buffer: b.mxBuf}},
              {binding: 3, resource: {buffer: b.myBuf}},
              {binding: 4, resource: {buffer: b.mzBuf}},
              {binding: 5, resource: {buffer: b.featuresBuf}},
            ],
          });
          const fPass = encoder.beginComputePass();
          fPass.setPipeline(featFactPipe);
          fPass.setBindGroup(0, fBg);
          fPass.dispatchWorkgroups(Math.ceil(cnt / 64), 1, 1);
          fPass.end();
        } else {
          this._encodeGemm(encoder, b.aoJetsBuf, b.densityBuf, b.workBuf, cnt, g.nao, g.nao, {offsetA: aoElemOff}, tempUniforms);
          const fU = this._makeUniformBuffer(
            new Uint32Array([off, cnt, g.nao, needGrad ? 1 : 0, aoRowOff, g.jetStride, 0, 0]),
            "xc-fd-u",
          );
          tempUniforms.push(fU);
          const fBg = this.device.createBindGroup({
            layout: featDensPipe.getBindGroupLayout(0),
            entries: [
              {binding: 0, resource: {buffer: fU}},
              {binding: 1, resource: {buffer: b.aoJetsBuf}},
              {binding: 2, resource: {buffer: b.workBuf}},
              {binding: 3, resource: {buffer: b.featuresBuf}},
            ],
          });
          const fPass = encoder.beginComputePass();
          fPass.setPipeline(featDensPipe);
          fPass.setBindGroup(0, fBg);
          fPass.dispatchWorkgroups(Math.ceil(cnt / 64), 1, 1);
          fPass.end();
        }

        // Inline point LDA/PBE evaluation on this tile so Phi/dPhi stay live in VRAM!
        const pU = this._makeUniformBuffer(new Uint32Array([off, cnt, isPbe ? 1 : 0, 0]), "xc-pt-u");
        tempUniforms.push(pU);
        const xcBg = this.device.createBindGroup({
          layout: pointXcPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: pU}},
            {binding: 1, resource: {buffer: g.buffers.gridBuf}},
            {binding: 2, resource: {buffer: b.featuresBuf}},
            {binding: 3, resource: {buffer: b.xcWeightsBuf}},
            {binding: 4, resource: {buffer: b.pointScalarsBuf}},
          ],
        });
        const xcPass = encoder.beginComputePass();
        xcPass.setPipeline(pointXcPipe);
        xcPass.setBindGroup(0, xcBg);
        xcPass.dispatchWorkgroups(Math.ceil(cnt / 64), 1, 1);
        xcPass.end();

        // Immediately weight & accumulate M += Phi^T * W0 using the live tile Phi/dPhi!
        const wU = this._makeUniformBuffer(
          new Uint32Array([off, cnt, g.nao, needGrad ? 1 : 0, aoRowOff, g.jetStride, 0, 0]),
          "xc-wg-u",
        );
        tempUniforms.push(wU);
        const wBg = this.device.createBindGroup({
          layout: weightGgaPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: wU}},
            {binding: 1, resource: {buffer: b.aoJetsBuf}},
            {binding: 2, resource: {buffer: b.xcWeightsBuf}},
            {binding: 3, resource: {buffer: b.workBuf}},
          ],
        });
        const wPass = encoder.beginComputePass();
        wPass.setPipeline(weightGgaPipe);
        wPass.setBindGroup(0, wBg);
        wPass.dispatchWorkgroups(Math.ceil(g.nao / 16), Math.ceil(cnt / 16), 1);
        wPass.end();

        this._encodeGemm(
          encoder,
          b.aoJetsBuf,
          b.workBuf,
          b.matMBuf,
          g.nao,
          g.nao,
          cnt,
          {transA: true, offsetA: aoElemOff, beta: tileIdx === 0 ? 0 : 1},
          tempUniforms,
        );
        tileIdx++;
        tilesInBatch++;
        // iOS Metal GPU watchdog guard: flush bounded batches on mobile devices.
        if (this.maxTilesPerSubmit > 0 && tilesInBatch >= this.maxTilesPerSubmit && off + cnt < g.npts) {
          this.device.queue.submit([encoder.finish()]);
          this.statsCounters.submits++;
          encoder = this.device.createCommandEncoder({label: "xc-1rt-lda-pbe"});
          tilesInBatch = 0;
        }
      }

      // Reduce (w*e_xc, w*rho) on GPU.
      const redBg = this.device.createBindGroup({
        layout: reducePipe.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: b.reduceParamBuf}},
          {binding: 1, resource: {buffer: b.pointScalarsBuf}},
          {binding: 2, resource: {buffer: b.partialsBuf}},
        ],
      });
      const redPass = encoder.beginComputePass();
      redPass.setPipeline(reducePipe);
      redPass.setBindGroup(0, redBg);
      redPass.dispatchWorkgroups(this.scratch.reduceGroups, 1, 1);
      redPass.end();

      // Symmetrize V_xc = M + M^T.
      const symBg = this.device.createBindGroup({
        layout: symPipe.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: b.symParamBuf}},
          {binding: 1, resource: {buffer: b.matMBuf}},
          {binding: 2, resource: {buffer: b.matKinBuf}},
          {binding: 3, resource: {buffer: b.vxcBuf}},
        ],
      });
      const symPass = encoder.beginComputePass();
      symPass.setPipeline(symPipe);
      symPass.setBindGroup(0, symBg);
      symPass.dispatchWorkgroups(Math.ceil(g.nao / 16), Math.ceil(g.nao / 16), 1);
      symPass.end();

      const vxcBytes = g.nao * g.nao * 4;
      const partialBytes = this.scratch.reduceGroups * 8;
      encoder.copyBufferToBuffer(b.vxcBuf, 0, b.vxcReadback, 0, vxcBytes);
      encoder.copyBufferToBuffer(b.partialsBuf, 0, b.partialsReadback, 0, partialBytes);
      this.device.queue.submit([encoder.finish()]);
      this.statsCounters.submits++;
      this.statsCounters.iterations++;

      const [vxcF32, partialsF32] = await Promise.all([
        this._readbackF32(b.vxcReadback, vxcBytes),
        this._readbackF32(b.partialsReadback, partialBytes),
      ]);

      let energy = 0;
      let electrons = 0;
      for (let i = 0; i < this.scratch.reduceGroups; i++) {
        energy += partialsF32[2 * i + 0];
        electrons += partialsF32[2 * i + 1];
      }

      return {
        energy,
        electrons,
        potential: vxcF32,
        elapsedMs: performance.now() - t0,
        mode: "gpu-1rt-lda-pbe",
      };
    } finally {
      for (const buf of tempUniforms) buf.destroy?.();
    }
  }

  /**
   * Hybrid Pass A: GPU-resident AO + GEMM -> compact point features [5 * npts].
   * Used both by `evaluateHybrid(...)` and by the synchronous C++ SCF SAB bridge.
   */
  async evaluateHybridPassA(density, {needGrad = true, needTau = false, factorB = null, nocc = 0} = {}) {
    this._checkActive();
    const tPassA0 = performance.now();
    const g = this.geometry;
    const b = this.scratch.buffers;
    const useFactor = Boolean(factorB && nocc > 0);
    const effGrad = needGrad && g.needGrad;

    if (useFactor) {
      this._ensureFactorBuffers(nocc);
      const f32 = factorB instanceof Float32Array ? factorB : Float32Array.from(factorB);
      this.device.queue.writeBuffer(b.factorBuf, 0, f32);
    } else {
      const d32 = density instanceof Float32Array ? density : Float32Array.from(density);
      this.device.queue.writeBuffer(b.densityBuf, 0, d32);
    }

    const tempA = [];
    try {
      let encA = this.device.createCommandEncoder({label: "xc-hybrid-pass-a"});
      const featDensPipe = this._getPipeline("xc_features_density");
      const featTauPipe = this._getPipeline("xc_features_tau_axis");
      const featFactPipe = this._getPipeline("xc_features_factor");

      let tilesInBatch = 0;
      for (let off = 0; off < g.npts; off += g.tilePoints) {
        const cnt = Math.min(g.tilePoints, g.npts - off);
        const aoRowOff = g.cacheAOsInVram ? off : 0;
        const aoElemOff = aoRowOff * g.nao;

        if (!g.cacheAOsInVram) {
          this._encodeAoEvalTile(encA, off, cnt, 0, tempA);
        }

        if (useFactor) {
          this._encodeGemm(encA, b.aoJetsBuf, b.factorBuf, b.m0Buf, cnt, nocc, g.nao, {offsetA: aoElemOff}, tempA);
          if (effGrad) {
            this._encodeGemm(encA, b.aoJetsBuf, b.factorBuf, b.mxBuf, cnt, nocc, g.nao, {offsetA: g.jetStride + aoElemOff}, tempA);
            this._encodeGemm(encA, b.aoJetsBuf, b.factorBuf, b.myBuf, cnt, nocc, g.nao, {offsetA: 2 * g.jetStride + aoElemOff}, tempA);
            this._encodeGemm(encA, b.aoJetsBuf, b.factorBuf, b.mzBuf, cnt, nocc, g.nao, {offsetA: 3 * g.jetStride + aoElemOff}, tempA);
          }
          const fU = this._makeUniformBuffer(
            new Uint32Array([off, cnt, nocc, (effGrad ? 1 : 0) | (needTau ? 2 : 0)]),
            "xc-ff-u",
          );
          tempA.push(fU);
          const fBg = this.device.createBindGroup({
            layout: featFactPipe.getBindGroupLayout(0),
            entries: [
              {binding: 0, resource: {buffer: fU}},
              {binding: 1, resource: {buffer: b.m0Buf}},
              {binding: 2, resource: {buffer: b.mxBuf}},
              {binding: 3, resource: {buffer: b.myBuf}},
              {binding: 4, resource: {buffer: b.mzBuf}},
              {binding: 5, resource: {buffer: b.featuresBuf}},
            ],
          });
          const fPass = encA.beginComputePass();
          fPass.setPipeline(featFactPipe);
          fPass.setBindGroup(0, fBg);
          fPass.dispatchWorkgroups(Math.ceil(cnt / 64), 1, 1);
          fPass.end();
        } else {
          this._encodeGemm(encA, b.aoJetsBuf, b.densityBuf, b.workBuf, cnt, g.nao, g.nao, {offsetA: aoElemOff}, tempA);
          const fU = this._makeUniformBuffer(
            new Uint32Array([off, cnt, g.nao, effGrad ? 1 : 0, aoRowOff, g.jetStride, 0, 0]),
            "xc-fd-u",
          );
          tempA.push(fU);
          const fBg = this.device.createBindGroup({
            layout: featDensPipe.getBindGroupLayout(0),
            entries: [
              {binding: 0, resource: {buffer: fU}},
              {binding: 1, resource: {buffer: b.aoJetsBuf}},
              {binding: 2, resource: {buffer: b.workBuf}},
              {binding: 3, resource: {buffer: b.featuresBuf}},
            ],
          });
          const fPass = encA.beginComputePass();
          fPass.setPipeline(featDensPipe);
          fPass.setBindGroup(0, fBg);
          fPass.dispatchWorkgroups(Math.ceil(cnt / 64), 1, 1);
          fPass.end();

          if (needTau && effGrad) {
            for (let jetK = 1; jetK <= 3; jetK++) {
              const jetElemOff = jetK * g.jetStride + aoElemOff;
              this._encodeGemm(encA, b.aoJetsBuf, b.densityBuf, b.workBuf, cnt, g.nao, g.nao, {offsetA: jetElemOff}, tempA);
              const tU = this._makeUniformBuffer(new Uint32Array([off, cnt, g.nao, jetElemOff]), "xc-tau-u");
              tempA.push(tU);
              const tBg = this.device.createBindGroup({
                layout: featTauPipe.getBindGroupLayout(0),
                entries: [
                  {binding: 0, resource: {buffer: tU}},
                  {binding: 1, resource: {buffer: b.aoJetsBuf}},
                  {binding: 2, resource: {buffer: b.workBuf}},
                  {binding: 3, resource: {buffer: b.featuresBuf}},
                ],
              });
              const tPass = encA.beginComputePass();
              tPass.setPipeline(featTauPipe);
              tPass.setBindGroup(0, tBg);
              tPass.dispatchWorkgroups(Math.ceil(cnt / 64), 1, 1);
              tPass.end();
            }
          }
        }

        tilesInBatch++;
        if (this.maxTilesPerSubmit > 0 && tilesInBatch >= this.maxTilesPerSubmit && off + cnt < g.npts) {
          this.device.queue.submit([encA.finish()]);
          this.statsCounters.submits++;
          encA = this.device.createCommandEncoder({label: "xc-hybrid-pass-a"});
          tilesInBatch = 0;
        }
      }

      const featBytes = g.npts * 5 * 4;
      encA.copyBufferToBuffer(b.featuresBuf, 0, b.featuresReadback, 0, featBytes);
      this.device.queue.submit([encA.finish()]);
      this.statsCounters.submits++;

      const featuresF32 = await this._readbackF32(b.featuresReadback, featBytes);
      return {
        featuresF32,
        passAMs: performance.now() - tPassA0,
        mode: useFactor ? "gpu-hybrid-factor" : "gpu-hybrid-density",
      };
    } finally {
      for (const buf of tempA) buf.destroy?.();
    }
  }

  /**
   * Hybrid Pass B: Upload compact XC weights [5 * npts] -> GPU contracts V_xc
   * in VRAM -> read back symmetric V_xc [nao * nao].
   */
  async evaluateHybridPassB(xcWeightsF32, {needGrad = true, needTau = false} = {}) {
    this._checkActive();
    const tPassB0 = performance.now();
    const g = this.geometry;
    const b = this.scratch.buffers;
    const effGrad = needGrad && g.needGrad;

    const w32 = xcWeightsF32 instanceof Float32Array ? xcWeightsF32 : Float32Array.from(xcWeightsF32);
    this.device.queue.writeBuffer(b.xcWeightsBuf, 0, w32);
    this.device.queue.writeBuffer(b.symParamBuf, 0, new Uint32Array([g.nao, needTau && effGrad ? 1 : 0, 0, 0]));

    const tempB = [];
    try {
      let encB = this.device.createCommandEncoder({label: "xc-hybrid-pass-b"});
      const weightGgaPipe = this._getPipeline("xc_weight_gga");
      const weightTauPipe = this._getPipeline("xc_weight_tau");
      const symPipe = this._getPipeline("xc_symmetrize_vxc");

      let tileIdx = 0;
      let tilesInBatch = 0;
      for (let off = 0; off < g.npts; off += g.tilePoints) {
        const cnt = Math.min(g.tilePoints, g.npts - off);
        const aoRowOff = g.cacheAOsInVram ? off : 0;
        const aoElemOff = aoRowOff * g.nao;

        if (!g.cacheAOsInVram) {
          this._encodeAoEvalTile(encB, off, cnt, 0, tempB);
        }

        const wU = this._makeUniformBuffer(
          new Uint32Array([off, cnt, g.nao, effGrad ? 1 : 0, aoRowOff, g.jetStride, 0, 0]),
          "xc-wg-u",
        );
        tempB.push(wU);
        const wBg = this.device.createBindGroup({
          layout: weightGgaPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: wU}},
            {binding: 1, resource: {buffer: b.aoJetsBuf}},
            {binding: 2, resource: {buffer: b.xcWeightsBuf}},
            {binding: 3, resource: {buffer: b.workBuf}},
          ],
        });
        const wPass = encB.beginComputePass();
        wPass.setPipeline(weightGgaPipe);
        wPass.setBindGroup(0, wBg);
        wPass.dispatchWorkgroups(Math.ceil(g.nao / 16), Math.ceil(cnt / 16), 1);
        wPass.end();

        this._encodeGemm(
          encB,
          b.aoJetsBuf,
          b.workBuf,
          b.matMBuf,
          g.nao,
          g.nao,
          cnt,
          {transA: true, offsetA: aoElemOff, beta: tileIdx === 0 ? 0 : 1},
          tempB,
        );

        if (needTau && effGrad) {
          for (let jetK = 1; jetK <= 3; jetK++) {
            const jetElemOff = jetK * g.jetStride + aoElemOff;
            const wtU = this._makeUniformBuffer(new Uint32Array([off, cnt, g.nao, jetElemOff]), "xc-wt-u");
            tempB.push(wtU);
            const wtBg = this.device.createBindGroup({
              layout: weightTauPipe.getBindGroupLayout(0),
              entries: [
                {binding: 0, resource: {buffer: wtU}},
                {binding: 1, resource: {buffer: b.aoJetsBuf}},
                {binding: 2, resource: {buffer: b.xcWeightsBuf}},
                {binding: 3, resource: {buffer: b.workBuf}},
              ],
            });
            const wtPass = encB.beginComputePass();
            wtPass.setPipeline(weightTauPipe);
            wtPass.setBindGroup(0, wtBg);
            wtPass.dispatchWorkgroups(Math.ceil(g.nao / 16), Math.ceil(cnt / 16), 1);
            wtPass.end();

            this._encodeGemm(
              encB,
              b.aoJetsBuf,
              b.workBuf,
              b.matKinBuf,
              g.nao,
              g.nao,
              cnt,
              {transA: true, offsetA: jetElemOff, beta: tileIdx === 0 && jetK === 1 ? 0 : 1},
              tempB,
            );
          }
        }
        tileIdx++;
        tilesInBatch++;
        if (this.maxTilesPerSubmit > 0 && tilesInBatch >= this.maxTilesPerSubmit && off + cnt < g.npts) {
          this.device.queue.submit([encB.finish()]);
          this.statsCounters.submits++;
          encB = this.device.createCommandEncoder({label: "xc-hybrid-pass-b"});
          tilesInBatch = 0;
        }
      }

      const symBg = this.device.createBindGroup({
        layout: symPipe.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: b.symParamBuf}},
          {binding: 1, resource: {buffer: b.matMBuf}},
          {binding: 2, resource: {buffer: b.matKinBuf}},
          {binding: 3, resource: {buffer: b.vxcBuf}},
        ],
      });
      const symPass = encB.beginComputePass();
      symPass.setPipeline(symPipe);
      symPass.setBindGroup(0, symBg);
      symPass.dispatchWorkgroups(Math.ceil(g.nao / 16), Math.ceil(g.nao / 16), 1);
      symPass.end();

      const vxcBytes = g.nao * g.nao * 4;
      encB.copyBufferToBuffer(b.vxcBuf, 0, b.vxcReadback, 0, vxcBytes);
      this.device.queue.submit([encB.finish()]);
      this.statsCounters.submits++;
      this.statsCounters.iterations++;

      const vxcF32 = await this._readbackF32(b.vxcReadback, vxcBytes);
      return {
        potential: vxcF32,
        passBMs: performance.now() - tPassB0,
      };
    } finally {
      for (const buf of tempB) buf.destroy?.();
    }
  }

  /**
   * Mode 2: Hybrid Resident-VRAM GPU AO+GEMM + Exact FP64 Point XC (ALL functionals:
   * LDA, PBE, B3LYP, r2SCAN, r2SCAN-3c, wB97M-V).
   *
   * `evaluatePointXc(featuresF32, weightsF32, npts)` must return:
   *   `{xcWeightsF32: Float32Array(5 * npts), energy: number, electrons: number}`
   */
  async evaluateHybrid(density, evaluatePointXc, {needGrad = true, needTau = false, factorB = null, nocc = 0} = {}) {
    this._checkActive();
    const tTotal0 = performance.now();
    const g = this.geometry;

    const {featuresF32, passAMs, mode} = await this.evaluateHybridPassA(density, {
      needGrad,
      needTau,
      factorB,
      nocc,
    });

    // --- Point XC on WASM-MT FP64 CPU (~2-6 ms for 100k pts, 100% functional coverage!) ---
    const tPoint0 = performance.now();
    const {xcWeightsF32, energy, electrons} = await evaluatePointXc(featuresF32, g.weightsF32, g.npts);
    const pointXcMs = performance.now() - tPoint0;

    const {potential, passBMs} = await this.evaluateHybridPassB(xcWeightsF32, {needGrad, needTau});

    return {
      energy,
      electrons,
      potential,
      elapsedMs: performance.now() - tTotal0,
      breakdown: {passAMs, pointXcMs, passBMs},
      mode,
    };
  }

  stats() {
    return {
      ...this.statsCounters,
      pipelineCount: this.pipelines.size,
      cacheAOsInVram: this.geometry?.cacheAOsInVram ?? false,
      uploadBytes: this.geometry?.uploadBytes ?? 0,
      vramAoBytes: this.geometry?.vramAoBytes ?? 0,
    };
  }

  destroy() {
    this._releaseGeometry();
    this.pipelines.clear();
  }
}

/**
 * Helper wrapping WASM `_gqc_web_xc_eval_points` with reusable WASM heap buffers
 * for zero-allocation hybrid GPU-AO/GEMM + WASM-FP64 point XC evaluation.
 */
export function createWasmPointXcEvaluator(wasmModule, functionalId, maxNpts) {
  const featPtr = wasmModule._malloc(maxNpts * 5 * 4);
  const wPtr = wasmModule._malloc(maxNpts * 4);
  const outWPtr = wasmModule._malloc(maxNpts * 5 * 4);
  const sumPtr = wasmModule._malloc(2 * 8);
  if (!featPtr || !wPtr || !outWPtr || !sumPtr) {
    throw new Error("WASM memory allocation failed for XC point evaluator.");
  }
  return {
    evaluate(featuresF32, weightsF32, npts) {
      wasmModule.HEAPF32.set(featuresF32, featPtr / 4);
      wasmModule.HEAPF32.set(weightsF32, wPtr / 4);
      const rc = wasmModule._gqc_web_xc_eval_points(functionalId, npts, featPtr, wPtr, outWPtr, sumPtr);
      if (rc) throw new Error(wasmModule.UTF8ToString(wasmModule._gqc_web_last_error()));
      const xcWeightsF32 = wasmModule.HEAPF32.slice(outWPtr / 4, outWPtr / 4 + npts * 5);
      const [energy, electrons] = wasmModule.HEAPF64.slice(sumPtr / 8, sumPtr / 8 + 2);
      return {xcWeightsF32, energy, electrons};
    },
    destroy() {
      wasmModule._free(sumPtr);
      wasmModule._free(outWPtr);
      wasmModule._free(wPtr);
      wasmModule._free(featPtr);
    },
  };
}
