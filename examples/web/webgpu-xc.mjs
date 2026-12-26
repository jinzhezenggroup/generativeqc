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
 * Order-2 AO evaluation shader for DFT XC analytic forces (Phi, dPhi_{x,y,z},
 * d2Phi_{xx,xy,xz,yy,yz,zz} through l <= 3 spherical/Cartesian).
 *
 * Output layout matches src/dft/xc.cpp (`hessian = {{4,5,6},{5,7,8},{6,8,9}}`):
 *   jet 0: Phi, 1..3: d_x, d_y, d_z, 4..9: d_xx, d_xy, d_xz, d_yy, d_yz, d_zz
 * Storage buffers: 6 (<= 8 WebGPU 1.0 minimum), workgroup memory: 0 B.
 */
export const AO_EVAL_ORDER2_TILE_WGSL = /* wgsl */ `
struct AoOrder2Params {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  nshell: u32,
  jet_stride: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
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
  l0: u32,
  l1: u32,
  l2: u32,
  w0: f32,
  w1: f32,
  w2: f32,
  _pad: f32,
};

@group(0) @binding(0) var<uniform> params: AoOrder2Params;
@group(0) @binding(1) var<storage, read> grid_points: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> centers: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> primitives: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> shells: array<XcShellMeta>;
@group(0) @binding(5) var<storage, read> aos: array<XcAoRecord>;
@group(0) @binding(6) var<storage, read_write> ao_jets_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn ao_eval_order2_tile(@builtin(global_invocation_id) gid: vec3<u32>) {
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
  var r2_rad: f32 = 0.0;
  let p_end: u32 = sh.prim_begin + sh.prim_count;
  for (var p: u32 = sh.prim_begin; p < p_end; p = p + 1u) {
    let prim = primitives[p];
    let arg: f32 = -prim.x * r2;
    if (arg > -87.0) {
      let e: f32 = prim.y * exp(arg);
      let m2a: f32 = -2.0 * prim.x;
      let t1: f32 = m2a * e;
      r0 = r0 + e;
      r1 = r1 + t1;
      r2_rad = r2_rad + m2a * t1;
    }
  }

  let row_base: u32 = g_local * params.nao;
  let ao_end: u32 = sh.ao_begin + sh.ao_count;
  let stride: u32 = params.jet_stride;

  if (r0 == 0.0 && r1 == 0.0 && r2_rad == 0.0) {
    for (var ao: u32 = sh.ao_begin; ao < ao_end; ao = ao + 1u) {
      let idx: u32 = row_base + ao;
      for (var j: u32 = 0u; j < 10u; j = j + 1u) {
        ao_jets_out[j * stride + idx] = 0.0;
      }
    }
    return;
  }

  let dx2: f32 = dx * dx;
  let dy2: f32 = dy * dy;
  let dz2: f32 = dz * dz;
  let dx3: f32 = dx2 * dx;
  let dy3: f32 = dy2 * dy;
  let dz3: f32 = dz2 * dz;
  let dx4: f32 = dx2 * dx2;
  let dy4: f32 = dy2 * dy2;
  let dz4: f32 = dz2 * dz2;
  var xp: array<f32, 6> = array<f32, 6>(1.0, dx, dx2, dx3, dx4, dx4 * dx);
  var yp: array<f32, 6> = array<f32, 6>(1.0, dy, dy2, dy3, dy4, dy4 * dy);
  var zp: array<f32, 6> = array<f32, 6>(1.0, dz, dz2, dz3, dz4, dz4 * dz);

  for (var ao: u32 = sh.ao_begin; ao < ao_end; ao = ao + 1u) {
    let rec = aos[ao];
    var val: f32 = 0.0;
    var gx: f32 = 0.0; var gy: f32 = 0.0; var gz: f32 = 0.0;
    var hxx: f32 = 0.0; var hxy: f32 = 0.0; var hxz: f32 = 0.0;
    var hyy: f32 = 0.0; var hyz: f32 = 0.0; var hzz: f32 = 0.0;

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
      let px1: f32 = xp[lx + 1u];
      let py1: f32 = yp[ly + 1u];
      let pz1: f32 = zp[lz + 1u];
      let px2: f32 = xp[lx + 2u];
      let py2: f32 = yp[ly + 2u];
      let pz2: f32 = zp[lz + 2u];

      let lx_m1: u32 = select(0u, lx - 1u, lx > 0u);
      let ly_m1: u32 = select(0u, ly - 1u, ly > 0u);
      let lz_m1: u32 = select(0u, lz - 1u, lz > 0u);
      let lx_m2: u32 = select(0u, lx - 2u, lx > 1u);
      let ly_m2: u32 = select(0u, ly - 2u, ly > 1u);
      let lz_m2: u32 = select(0u, lz - 2u, lz > 1u);

      let fx1: f32 = select(0.0, f32(lx) * xp[lx_m1], lx > 0u);
      let fy1: f32 = select(0.0, f32(ly) * yp[ly_m1], ly > 0u);
      let fz1: f32 = select(0.0, f32(lz) * zp[lz_m1], lz > 0u);
      let fx2: f32 = select(0.0, f32(lx * (lx - 1u)) * xp[lx_m2], lx > 1u);
      let fy2: f32 = select(0.0, f32(ly * (ly - 1u)) * yp[ly_m2], ly > 1u);
      let fz2: f32 = select(0.0, f32(lz * (lz - 1u)) * zp[lz_m2], lz > 1u);

      val = val + w * r0 * px * py * pz;
      gx = gx + w * (fx1 * r0 + px1 * r1) * py * pz;
      gy = gy + w * px * (fy1 * r0 + py1 * r1) * pz;
      gz = gz + w * px * py * (fz1 * r0 + pz1 * r1);

      hxx = hxx + w * (fx2 * r0 + f32(2u * lx + 1u) * px * r1 + px2 * r2_rad) * py * pz;
      hyy = hyy + w * px * (fy2 * r0 + f32(2u * ly + 1u) * py * r1 + py2 * r2_rad) * pz;
      hzz = hzz + w * px * py * (fz2 * r0 + f32(2u * lz + 1u) * pz * r1 + pz2 * r2_rad);

      hxy = hxy + w * (fx1 * fy1 * r0 + (fx1 * py1 + px1 * fy1) * r1 + px1 * py1 * r2_rad) * pz;
      hxz = hxz + w * (fx1 * fz1 * r0 + (fx1 * pz1 + px1 * fz1) * r1 + px1 * pz1 * r2_rad) * py;
      hyz = hyz + w * px * (fy1 * fz1 * r0 + (fy1 * pz1 + py1 * fz1) * r1 + py1 * pz1 * r2_rad);
    }

    let idx: u32 = row_base + ao;
    ao_jets_out[idx] = val;
    ao_jets_out[stride + idx] = gx;
    ao_jets_out[2u * stride + idx] = gy;
    ao_jets_out[3u * stride + idx] = gz;
    ao_jets_out[4u * stride + idx] = hxx;
    ao_jets_out[5u * stride + idx] = hxy;
    ao_jets_out[6u * stride + idx] = hxz;
    ao_jets_out[7u * stride + idx] = hyy;
    ao_jets_out[8u * stride + idx] = hyz;
    ao_jets_out[9u * stride + idx] = hzz;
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

  // Keep signed bilinear outputs (no max(0, ...) clamp) so Pass A is strictly linear in D
  // for Delta-FP32 iterative polish on indefinite ΔD = D - D_ref. Downstream point XC
  // evaluators clamp negative numerical noise on total (rho, tau) before functional eval.
  let out_base: u32 = (params.point_offset + g_local) * 5u;
  features[out_base + 0u] = rho;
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
  features[idx] = features[idx] + 0.5 * acc;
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
 *   V_xc[r, c] = scale_gga * (M[r, c] + M[c, r])
 *              + (add_kin ? 0.5 * scale_tau * (V_kin[r, c] + V_kin[c, r]) : 0)
 *
 * Independent `scale_gga` / `scale_tau` factors allow Delta-FP32 iterative
 * polish to scale GGA and mGGA kinetic weight channels independently to full
 * 24-bit f32 dynamic range before combining into V_xc.
 */
export const XC_SYMMETRIZE_VXC_WGSL = /* wgsl */ `
struct SymParams {
  nao: u32,
  add_kin: u32,
  scale_gga: f32,
  scale_tau: f32,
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
  var val: f32 = params.scale_gga * (mat_m[idx] + mat_m[idx_t]);
  if (params.add_kin != 0u) {
    val = val + 0.5 * params.scale_tau * (mat_kin[idx] + mat_kin[idx_t]);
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
  let inv_q1: f32 = 1.0 / q1;
  let log_term: f32 = select(log(1.0 + inv_q1), inv_q1 * (1.0 - 0.5 * inv_q1), inv_q1 < 1.0e-3);
  let eps_c: f32 = q0 * log_term;
  let deps_drs: f32 = -2.0 * pw_a * 0.21370 * log_term - (q0 * q1p) / (q1 * (q1 + 1.0));
  let deps_drho: f32 = -(rs / (3.0 * rho)) * deps_drs;

  var ec: f32 = rho * eps_c;
  var vc_rho: f32 = eps_c + rho * deps_drho;
  var vc_g_scale: f32 = 0.0;

  if (is_pbe && g2 > 0.0) {
    let neg_ec_over_g: f32 = -eps_c / PBE_GAMMA;
    if (neg_ec_over_g < 80.0 && neg_ec_over_g > 1e-7) {
      let exp_val: f32 = exp(neg_ec_over_g);
      let expm1_val: f32 = select(
        exp_val - 1.0,
        neg_ec_over_g * (1.0 + 0.5 * neg_ec_over_g),
        neg_ec_over_g < 1.0e-3,
      );
      let a_pbe: f32 = PBE_BETA / (PBE_GAMMA * expm1_val);
      // Avoid FP32 underflow/overflow in rho^(7/3) and y^4 on low-density /
      // near-nodal grid tails by factoring g2 / rho^(4/3) and switching to the
      // algebraically exact 1/y formulation when y > 1e4.
      let t2_num: f32 = PI / (16.0 * THREE_PI2_13);
      let g2_over_rho43: f32 = g2 / rho43;
      let y_num_over_rho43: f32 = a_pbe * t2_num * g2_over_rho43;
      if (y_num_over_rho43 <= 1.0e4 * rho) {
        let t2: f32 = (t2_num * g2_over_rho43) / rho;
        let y: f32 = a_pbe * t2;
        let y2: f32 = y * y;
        let denom: f32 = 1.0 + y + y2;
        let frac: f32 = (1.0 + y) / denom;
        let q_h: f32 = 1.0 + (PBE_BETA / PBE_GAMMA) * t2 * frac;
        let h_val: f32 = PBE_GAMMA * log(q_h);

        let denom2: f32 = denom * denom;
        let dh_dt2: f32 = (PBE_BETA / q_h) * ((1.0 + 2.0 * y) / denom2);
        let dh_da_da_deps: f32 = -(exp_val / q_h) * (y * y2 * (2.0 + y) / denom2);
        let rho_dh_dt2_dt2_drho: f32 = -(7.0 / 3.0) * dh_dt2 * t2;

        ec = rho * (eps_c + h_val);
        vc_rho = (eps_c + h_val) + rho * (1.0 + dh_da_da_deps) * deps_drho + rho_dh_dt2_dt2_drho;
        vc_g_scale = 2.0 * dh_dt2 * (t2_num / rho43);
      } else {
        let inv_y: f32 = select(0.0, rho / y_num_over_rho43, y_num_over_rho43 < 1.0e35);
        let u: f32 = 1.0 + inv_y + inv_y * inv_y;
        let q_h: f32 = 1.0 + expm1_val * ((1.0 + inv_y) / u);
        let h_val: f32 = PBE_GAMMA * log(q_h);

        let inv_y2: f32 = inv_y * inv_y;
        let u2: f32 = u * u;
        let dh_da_da_deps: f32 = -(exp_val / q_h) * ((1.0 + 2.0 * inv_y) / u2);
        let c_fac: f32 = (PBE_GAMMA * expm1_val / q_h) * (inv_y2 * (2.0 + inv_y) / u2);

        ec = rho * (eps_c + h_val);
        vc_rho = (eps_c + h_val) + rho * (1.0 + dh_da_da_deps) * deps_drho - (7.0 / 3.0) * c_fac;
        vc_g_scale = 2.0 * (rho / g2) * c_fac;
      }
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
 * In-GPU closed-shell RKS r2SCAN (Furness et al., J. Phys. Chem. Lett. 2020)
 * point functional evaluator for early FP32 SCF proposal iterations (1 round-trip,
 * zero CPU feature/weight transfers).
 *
 * Matches GenerativeQC's compiled Libxc-7.0 `evaluate_r2scan_point` convention:
 *   - Input features[5*g + 0..4] = (rho, gx, gy, gz, tau) (total RKS quantities)
 *   - Output xc_weights[5*g + 0..4] = (w*v_rho, w*v_g_scale*gx, ..., w*0.5*v_tau)
 *   - Output point_scalars[g] = (w * e_xc, w * rho)
 *
 * WebGPU 1.0 compliant: 4 storage buffers (<= 8), 0 workgroup storage.
 */
export const XC_EVAL_R2SCAN_WGSL = /* wgsl */ `
struct R2scanEvalParams {
  point_offset: u32,
  tile_count: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: R2scanEvalParams;
@group(0) @binding(1) var<storage, read> grid_pts: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> features: array<f32>;
@group(0) @binding(3) var<storage, read_write> xc_weights: array<f32>;
@group(0) @binding(4) var<storage, read_write> point_scalars: array<vec2<f32>>;

const R2_PI: f32 = 3.141592653589793;
const R2_CX: f32 = 0.7385587663820224;       // (3/4) * (3/pi)^(1/3)
const R2_CK: f32 = 2.871234000188191;        // (3/10) * (3*pi^2)^(2/3)
const R2_K1: f32 = 0.065;
const R2_MU_GE: f32 = 0.12345679012345678;   // 10/81
const R2_H0X: f32 = 1.174;
const R2_A1: f32 = 4.9479;
const R2_ETA: f32 = 0.001;
const R2_DP2_4: f32 = 0.016983563041;        // 0.361^4
const R2_C1X: f32 = 0.667;
const R2_C2X: f32 = 0.8;
const R2_DX: f32 = 1.24;
const R2_CN_C2: f32 = -0.12082102611960825;  // (20/27 + 5*eta/3) * C2
const R2_P_DENOM: f32 = 38.28312000250922;   // 4 * (3*pi^2)^(2/3)
const R2_T2_NUM: f32 = 0.06346651825433926;  // pi / (16 * (3*pi^2)^(1/3))
const R2_RS_C: f32 = 0.6203504908994000;     // (3 / (4*pi))^(1/3)

// PW92 modified LSDA1 parameters (unpolarized)
const R2_PW_A: f32 = 0.0310907;
const R2_PW_ALPHA1: f32 = 0.21370;
const R2_PW_B1: f32 = 7.5957;
const R2_PW_B2: f32 = 3.5876;
const R2_PW_B3: f32 = 1.6382;
const R2_PW_B4: f32 = 0.49294;

// SCAN / r2SCAN correlation parameters
const R2_B1C: f32 = 0.0285764;
const R2_B2C: f32 = 0.0889;
const R2_B3C: f32 = 0.125541;
const R2_CHI_INF: f32 = 0.12802585262625815;
const R2_GAMMA: f32 = 0.031090690869654895;  // (1 - ln 2) / pi^2
const R2_BETA_A: f32 = 0.06672455060314922;
const R2_BETA_B: f32 = 0.1;
const R2_BETA_C: f32 = 0.1778;
const R2_C1C: f32 = 0.64;
const R2_C2C: f32 = 1.5;
const R2_DC: f32 = 0.7;
const R2_K_DY: f32 = -0.8473594772512028;    // f_c'(1) / (27 * gamma)

fn r2scan_expm1_pos(x: f32) -> f32 {
  if (x < 1.0e-3) {
    return x * (1.0 + x * (0.5 + x * (0.16666667 + x * 0.041666668)));
  }
  return exp(x) - 1.0;
}

fn r2scan_log1p_pos(x: f32) -> f32 {
  if (x < 1.0e-3) {
    return x * (1.0 - x * (0.5 - x * (0.33333334 - x * 0.25)));
  }
  return log(1.0 + x);
}

fn r2scan_f_alpha_x(a: f32) -> vec2<f32> {
  if (a <= 0.0) {
    let inv: f32 = 1.0 / (1.0 - a);
    let arg: f32 = -R2_C1X * a * inv;
    let e: f32 = select(0.0, exp(arg), arg > -80.0);
    return vec2<f32>(e, e * (-R2_C1X * inv * inv));
  }
  if (a <= 2.5) {
    // Horner evaluation of degree-7 rSCAN exchange switching polynomial & derivative.
    var v: f32 = -0.023185843322;
    var dv: f32 = 0.0;
    dv = fma(dv, a, v); v = fma(v, a, 0.234528941479);
    dv = fma(dv, a, v); v = fma(v, a, -0.887998041597);
    dv = fma(dv, a, v); v = fma(v, a, 1.451297044490);
    dv = fma(dv, a, v); v = fma(v, a, -0.663086601049);
    dv = fma(dv, a, v); v = fma(v, a, -0.4445555);
    dv = fma(dv, a, v); v = fma(v, a, -0.667);
    dv = fma(dv, a, v); v = fma(v, a, 1.0);
    return vec2<f32>(v, dv);
  }
  let inv: f32 = 1.0 / (1.0 - a);
  let arg: f32 = R2_C2X * inv;
  let e: f32 = select(0.0, exp(arg), arg > -80.0);
  let v: f32 = -R2_DX * e;
  return vec2<f32>(v, v * (R2_C2X * inv * inv));
}

fn r2scan_f_alpha_c(a: f32) -> vec2<f32> {
  if (a <= 0.0) {
    let inv: f32 = 1.0 / (1.0 - a);
    let arg: f32 = -R2_C1C * a * inv;
    let e: f32 = select(0.0, exp(arg), arg > -80.0);
    return vec2<f32>(e, e * (-R2_C1C * inv * inv));
  }
  if (a <= 2.5) {
    // Horner evaluation of degree-7 rSCAN correlation switching polynomial & derivative.
    var v: f32 = -0.051848879792;
    var dv: f32 = 0.0;
    dv = fma(dv, a, v); v = fma(v, a, 0.516884468372);
    dv = fma(dv, a, v); v = fma(v, a, -1.915710236206);
    dv = fma(dv, a, v); v = fma(v, a, 3.061560252175);
    dv = fma(dv, a, v); v = fma(v, a, -1.535685604549);
    dv = fma(dv, a, v); v = fma(v, a, -0.4352);
    dv = fma(dv, a, v); v = fma(v, a, -0.64);
    dv = fma(dv, a, v); v = fma(v, a, 1.0);
    return vec2<f32>(v, dv);
  }
  let inv: f32 = 1.0 / (1.0 - a);
  let arg: f32 = R2_C2C * inv;
  let e: f32 = select(0.0, exp(arg), arg > -80.0);
  let v: f32 = -R2_DC * e;
  return vec2<f32>(v, v * (R2_C2C * inv * inv));
}

@compute @workgroup_size(64, 1, 1)
fn xc_eval_r2scan(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g_local: u32 = gid.x;
  if (g_local >= params.tile_count) {
    return;
  }
  let g: u32 = params.point_offset + g_local;
  let base: u32 = g * 5u;
  let w: f32 = grid_pts[g].w;
  let raw_rho: f32 = features[base + 0u];
  let rho: f32 = max(raw_rho, 0.0);

  if (rho <= 1.0e-14) {
    xc_weights[base + 0u] = 0.0;
    xc_weights[base + 1u] = 0.0;
    xc_weights[base + 2u] = 0.0;
    xc_weights[base + 3u] = 0.0;
    xc_weights[base + 4u] = 0.0;
    point_scalars[g] = vec2<f32>(0.0, w * rho);
    return;
  }

  let gx: f32 = features[base + 1u];
  let gy: f32 = features[base + 2u];
  let gz: f32 = features[base + 3u];
  let sigma: f32 = fma(gx, gx, fma(gy, gy, gz * gz));
  let tau: f32 = max(features[base + 4u], 0.0);

  let rho13: f32 = pow(rho, 1.0 / 3.0);
  let rho23: f32 = rho13 * rho13;
  let rho43: f32 = rho23 * rho23;
  let rho53: f32 = rho * rho23;

  // Dimensionless reduced gradient squared p = s^2 (computed via s to avoid rho^(8/3) underflow).
  let s_scale: f32 = 1.0 / (sqrt(R2_P_DENOM) * rho43);
  let s_val: f32 = min(sqrt(sigma) * s_scale, 1.0e18);
  let p: f32 = s_val * s_val;
  let dp_dsigma: f32 = s_scale * s_scale;
  let dp_drho: f32 = -(8.0 / 3.0) * p / rho;

  // Regularized iso-orbital indicator alpha_bar (Eq. S6 of Furness et al. 2020).
  let tau_w: f32 = sigma / (8.0 * rho);
  let tau_u: f32 = R2_CK * rho53;
  let d_alpha: f32 = tau_u + R2_ETA * tau_w;
  let alpha: f32 = (tau - tau_w) / d_alpha;
  let da_dtau: f32 = 1.0 / d_alpha;
  let da_dsigma: f32 = -(1.0 + R2_ETA * alpha) / (8.0 * rho * d_alpha);
  let da_drho: f32 = ((1.0 + R2_ETA * alpha) * tau_w - (5.0 / 3.0) * alpha * tau_u) / (rho * d_alpha);

  // --- r2SCAN Exchange ---
  // Guard p^2 / R2_DP2_4 before squaring: for p >= 1.2, p^2 / 0.361^4 > 84.7 > 80 so
  // exp(-p2_dp) underflows to 0; computing p * p at extreme near-node p (~1e36) would
  // overflow f32 to +Inf and turn exp_p * (1 - 2 * p2_dp) into 0 * (-Inf) = NaN.
  let ex_u: f32 = -R2_CX * rho * rho13;
  let dex_u_drho: f32 = -(4.0 / 3.0) * R2_CX * rho13;
  var exp_p: f32 = 0.0;
  var ep: f32 = 0.0;
  var dep_dp: f32 = 0.0;
  if (p < 1.2) {
    let p2_dp: f32 = (p * p) / R2_DP2_4;
    if (p2_dp < 80.0) {
      exp_p = exp(-p2_dp);
      ep = p * exp_p;
      dep_dp = (1.0 - 2.0 * p2_dp) * exp_p;
    }
  }
  let x_val: f32 = R2_CN_C2 * ep + R2_MU_GE * p;
  let dx_dp: f32 = R2_CN_C2 * dep_dp + R2_MU_GE;
  let k1_px: f32 = R2_K1 + x_val;
  let h1x: f32 = 1.0 + R2_K1 * (1.0 - R2_K1 / k1_px);
  let dh1x_dp: f32 = ((R2_K1 * R2_K1) / (k1_px * k1_px)) * dx_dp;

  var gx_val: f32 = 1.0;
  var dgx_dp: f32 = 0.0;
  if (s_val > 1.0e-12) {
    let p14: f32 = sqrt(s_val);
    let arg_g: f32 = -R2_A1 / p14;
    if (arg_g > -80.0) {
      let eg: f32 = exp(arg_g);
      gx_val = 1.0 - eg;
      dgx_dp = -eg * (0.25 * R2_A1 / (p * p14));
    }
  }

  let fx_pair: vec2<f32> = r2scan_f_alpha_x(alpha);
  let fx_a: f32 = fx_pair.x;
  let dfx_da: f32 = fx_pair.y;
  let hx: f32 = h1x + fx_a * (R2_H0X - h1x);
  let fx_enh: f32 = hx * gx_val;
  let dfx_dp: f32 = (1.0 - fx_a) * dh1x_dp * gx_val + hx * dgx_dp;
  let dfx_da_tot: f32 = dfx_da * (R2_H0X - h1x) * gx_val;

  let ex: f32 = ex_u * fx_enh;
  let vx_rho: f32 = dex_u_drho * fx_enh + ex_u * (dfx_dp * dp_drho + dfx_da_tot * da_drho);
  let vx_sigma: f32 = ex_u * (dfx_dp * dp_dsigma + dfx_da_tot * da_dsigma);
  let vx_tau: f32 = ex_u * (dfx_da_tot * da_dtau);

  // --- r2SCAN Correlation ---
  let rs: f32 = R2_RS_C / rho13;
  let srs: f32 = sqrt(rs);
  let drs_drho: f32 = -rs / (3.0 * rho);

  // LSDA1 (PW92 modified) + 1st & 2nd rs derivatives
  let q0: f32 = -2.0 * R2_PW_A * (1.0 + R2_PW_ALPHA1 * rs);
  let dq0: f32 = -2.0 * R2_PW_A * R2_PW_ALPHA1;
  let q1: f32 = 2.0 * R2_PW_A * (R2_PW_B1 * srs + R2_PW_B2 * rs + R2_PW_B3 * rs * srs + R2_PW_B4 * rs * rs);
  let dq1: f32 = 2.0 * R2_PW_A * (0.5 * R2_PW_B1 / srs + R2_PW_B2 + 1.5 * R2_PW_B3 * srs + 2.0 * R2_PW_B4 * rs);
  let ddq1: f32 = 2.0 * R2_PW_A * (-0.25 * R2_PW_B1 / (rs * srs) + 0.75 * R2_PW_B3 / srs + 2.0 * R2_PW_B4);
  let l1: f32 = r2scan_log1p_pos(1.0 / q1);
  let u1: f32 = q1 * (q1 + 1.0);
  let du1: f32 = (2.0 * q1 + 1.0) * dq1;
  let e_lsda1: f32 = q0 * l1;
  let de_lsda1: f32 = dq0 * l1 - q0 * dq1 / u1;
  let dde_lsda1: f32 = (q0 * dq1 * du1 - (2.0 * dq0 * dq1 + q0 * ddq1) * u1) / (u1 * u1);

  // LSDA0 (SCAN e_c^LDA0) + 1st & 2nd rs derivatives
  let d0: f32 = 1.0 + R2_B2C * srs + R2_B3C * rs;
  let dd0: f32 = 0.5 * R2_B2C / srs + R2_B3C;
  let ddd0: f32 = -0.25 * R2_B2C / (rs * srs);
  let e_lsda0: f32 = -R2_B1C / d0;
  let de_lsda0: f32 = R2_B1C * dd0 / (d0 * d0);
  let dde_lsda0: f32 = R2_B1C * (ddd0 * d0 - 2.0 * dd0 * dd0) / (d0 * d0 * d0);

  // ec0 (single-orbital correlation branch)
  let g_inf: f32 = pow(1.0 + 4.0 * R2_CHI_INF * p, -0.25);
  let g_inf2: f32 = g_inf * g_inf;
  let dg_inf_dp: f32 = -R2_CHI_INF * g_inf2 * g_inf2 * g_inf;
  let w0: f32 = r2scan_expm1_pos(-e_lsda0 / R2_B1C);
  let dw0: f32 = -(w0 + 1.0) * de_lsda0 / R2_B1C;
  let den0: f32 = 1.0 + w0 * (1.0 - g_inf);
  let ec0: f32 = e_lsda0 + R2_B1C * r2scan_log1p_pos(w0 * (1.0 - g_inf));
  let dec0_drs: f32 = de_lsda0 + (R2_B1C * (1.0 - g_inf) / den0) * dw0;
  let dec0_dp: f32 = -(R2_B1C * w0 / den0) * dg_inf_dp;

  // ec1 (uniform-gas gradient expansion branch)
  let t_scale: f32 = sqrt(R2_T2_NUM) / (rho * sqrt(rho13));
  let t_val: f32 = min(sqrt(sigma) * t_scale, 1.0e18);
  let t2: f32 = t_val * t_val;
  let dt2_dsigma: f32 = t_scale * t_scale;
  let dt2_drho: f32 = -(7.0 / 3.0) * t2 / rho;

  var ec1: f32 = e_lsda1;
  var dec1_drs: f32 = de_lsda1;
  var dec1_dp: f32 = 0.0;
  var dec1_dt2: f32 = 0.0;
  let x1: f32 = -e_lsda1 / R2_GAMMA;
  if (x1 < 80.0 && x1 > 1.0e-7) {
    let w1: f32 = r2scan_expm1_pos(x1);
    let dw1: f32 = -(w1 + 1.0) * de_lsda1 / R2_GAMMA;
    let b_den: f32 = 1.0 + R2_BETA_C * rs;
    let beta: f32 = R2_BETA_A * (1.0 + R2_BETA_B * rs) / b_den;
    let dbeta: f32 = R2_BETA_A * (R2_BETA_B - R2_BETA_C) / (b_den * b_den);

    let y: f32 = beta * t2 / (R2_GAMMA * w1);
    let dy_dt2: f32 = beta / (R2_GAMMA * w1);
    let dy_drs: f32 = y * (dbeta / beta - dw1 / w1);

    let de01: f32 = e_lsda0 - e_lsda1;
    let dde01: f32 = de_lsda0 - de_lsda1;
    let ddde01: f32 = dde_lsda0 - dde_lsda1;
    let m_rs: f32 = 20.0 * rs * dde01 - 45.0 * R2_ETA * de01;
    let dm_rs: f32 = 20.0 * dde01 + 20.0 * rs * ddde01 - 45.0 * R2_ETA * dde01;

    let dy_corr: f32 = (R2_K_DY / w1) * m_rs * ep;
    let ddy_dp: f32 = (R2_K_DY / w1) * m_rs * dep_dp;
    let ddy_drs: f32 = (R2_K_DY / w1) * (dm_rs - m_rs * (dw1 / w1)) * ep;

    let ag: f32 = max(1.0 + 4.0 * (y - dy_corr), 1.0e-30);
    let g_c: f32 = pow(ag, -0.25);
    let g_c2: f32 = g_c * g_c;
    let g_c5: f32 = g_c2 * g_c2 * g_c;
    let den1: f32 = 1.0 + w1 * (1.0 - g_c);
    ec1 = e_lsda1 + R2_GAMMA * r2scan_log1p_pos(w1 * (1.0 - g_c));
    dec1_drs = de_lsda1 + (R2_GAMMA / den1) * (dw1 * (1.0 - g_c) + w1 * g_c5 * (dy_drs - ddy_drs));
    dec1_dp = (R2_GAMMA / den1) * (-w1 * g_c5 * ddy_dp);
    dec1_dt2 = (R2_GAMMA / den1) * (w1 * g_c5 * dy_dt2);
  }

  let fc_pair: vec2<f32> = r2scan_f_alpha_c(alpha);
  let fc_a: f32 = fc_pair.x;
  let dfc_da: f32 = fc_pair.y;
  let eps_c: f32 = ec1 + fc_a * (ec0 - ec1);
  let deps_drs: f32 = (1.0 - fc_a) * dec1_drs + fc_a * dec0_drs;
  let deps_dp: f32 = (1.0 - fc_a) * dec1_dp + fc_a * dec0_dp;
  let deps_dt2: f32 = (1.0 - fc_a) * dec1_dt2;
  let deps_da: f32 = dfc_da * (ec0 - ec1);

  let ec: f32 = rho * eps_c;
  let vc_rho: f32 = eps_c + rho * (deps_drs * drs_drho + deps_dp * dp_drho + deps_dt2 * dt2_drho + deps_da * da_drho);
  let vc_sigma: f32 = rho * (deps_dp * dp_dsigma + deps_dt2 * dt2_dsigma + deps_da * da_dsigma);
  let vc_tau: f32 = rho * (deps_da * da_dtau);

  let v_rho: f32 = vx_rho + vc_rho;
  let v_g_scale: f32 = 2.0 * (vx_sigma + vc_sigma);
  let v_kin: f32 = 0.5 * (vx_tau + vc_tau);

  xc_weights[base + 0u] = w * v_rho;
  xc_weights[base + 1u] = w * v_g_scale * gx;
  xc_weights[base + 2u] = w * v_g_scale * gy;
  xc_weights[base + 3u] = w * v_g_scale * gz;
  xc_weights[base + 4u] = w * v_kin;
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
// Dekker Double-Single (vec2<f32>) High-Precision Anchor WGSL Kernels (~48-bit)
// ---------------------------------------------------------------------------

/**
 * Portable Dekker/Knuth Double-Single (vec2<f32> = (hi, lo)) arithmetic helpers
 * for WebGPU 1.0 (~48-bit significand, ~1e-13..1e-14 relative accuracy).
 *
 * Uses `fp_barrier(x, z)` (bitcast XOR with runtime uniform `0u`) to prevent
 * SPIR-V/NVVM/MSL/DXC algebraic reassociation of Knuth `two_sum`, and portable
 * Veltkamp splitting (`4097.0 * a`) for `two_prod` so accuracy holds on 100% of
 * GPUs (NVIDIA, AMD, Intel, Apple Silicon / iPhone Metal) without assuming
 * single-rounded hardware `fma`.
 */
export const DEKKER_XC_DS_WGSL_HELPERS = /* wgsl */ `
fn fp_barrier(x: f32, z: u32) -> f32 {
  return bitcast<f32>(bitcast<u32>(x) ^ z);
}

fn quick_two_sum(a: f32, b: f32, z: u32) -> vec2<f32> {
  let s: f32 = fp_barrier(a + b, z);
  let e: f32 = fp_barrier(b - fp_barrier(s - a, z), z);
  return vec2<f32>(s, e);
}

fn two_sum(a: f32, b: f32, z: u32) -> vec2<f32> {
  let s: f32 = fp_barrier(a + b, z);
  let v: f32 = fp_barrier(s - a, z);
  let e: f32 = fp_barrier(fp_barrier(a - fp_barrier(s - v, z), z) + fp_barrier(b - v, z), z);
  return vec2<f32>(s, e);
}

fn veltkamp_split(a: f32, z: u32) -> vec2<f32> {
  let c: f32 = fp_barrier(4097.0 * a, z);
  let a_big: f32 = fp_barrier(c - a, z);
  let a_hi: f32 = fp_barrier(c - a_big, z);
  let a_lo: f32 = fp_barrier(a - a_hi, z);
  return vec2<f32>(a_hi, a_lo);
}

fn two_prod(a: f32, b: f32, z: u32) -> vec2<f32> {
  let p: f32 = fp_barrier(a * b, z);
  if (abs(a) > 1.0e18 || abs(b) > 1.0e18) {
    return vec2<f32>(p, 0.0);
  }
  let sa: vec2<f32> = veltkamp_split(a, z);
  let sb: vec2<f32> = veltkamp_split(b, z);
  let e0: f32 = fp_barrier(fp_barrier(sa.x * sb.x, z) - p, z);
  let e1: f32 = fp_barrier(e0 + fp_barrier(sa.x * sb.y, z), z);
  let e2: f32 = fp_barrier(e1 + fp_barrier(sa.y * sb.x, z), z);
  let err: f32 = fp_barrier(e2 + fp_barrier(sa.y * sb.y, z), z);
  return vec2<f32>(p, err);
}

fn ds_add(a: vec2<f32>, b: vec2<f32>, z: u32) -> vec2<f32> {
  let s: vec2<f32> = two_sum(a.x, b.x, z);
  let t: vec2<f32> = two_sum(a.y, b.y, z);
  let c: f32 = fp_barrier(s.y + t.x, z);
  let vh: vec2<f32> = quick_two_sum(s.x, c, z);
  let vl: f32 = fp_barrier(t.y + vh.y, z);
  return quick_two_sum(vh.x, vl, z);
}

fn ds_sub(a: vec2<f32>, b: vec2<f32>, z: u32) -> vec2<f32> {
  return ds_add(a, vec2<f32>(-b.x, -b.y), z);
}

fn ds_mul(a: vec2<f32>, b: vec2<f32>, z: u32) -> vec2<f32> {
  let p: vec2<f32> = two_prod(a.x, b.x, z);
  let cross: f32 = fp_barrier(fp_barrier(a.x * b.y, z) + fp_barrier(a.y * b.x, z), z);
  let c: f32 = fp_barrier(p.y + cross, z);
  return quick_two_sum(p.x, c, z);
}

fn ds_mul_f32(a: vec2<f32>, s: f32, z: u32) -> vec2<f32> {
  let p: vec2<f32> = two_prod(a.x, s, z);
  let c: f32 = fp_barrier(p.y + fp_barrier(a.y * s, z), z);
  return quick_two_sum(p.x, c, z);
}

/**
 * Range-reduced Dekker DS exponential for Gaussian arguments x = -alpha * r^2 <= 0:
 *   x = k * ln(2) + r, |r| <= ln(2)/2
 *   exp(x) = ldexp(sum_{m=0}^{12} r^m / m!, k)
 * Truncation error at |r| <= 0.3466 is < 2e-16 (full 48-bit DS accuracy).
 */
fn ds_exp_neg(x: vec2<f32>, z: u32) -> vec2<f32> {
  if (x.x <= -86.0) {
    return vec2<f32>(0.0, 0.0);
  }
  let kf: f32 = round(x.x * 1.4426950408889634);
  let k: i32 = i32(kf);
  let ln2_ds: vec2<f32> = vec2<f32>(0.6931471824645996, -1.9046542121259336e-9);
  let r: vec2<f32> = ds_sub(x, ds_mul_f32(ln2_ds, kf, z), z);

  var p: vec2<f32> = vec2<f32>(2.0876755879584152e-9, 1.1082839809204342e-16); // 1/12!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(2.5052107943679403e-8, 4.4176230446483665e-16), z); // 1/11!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(2.755731998149713e-7, -7.575112209051195e-15), z);  // 1/10!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(2.7557318844628753e-6, 3.793571224297229e-14), z);  // 1/9!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(2.4801587642286904e-5, -3.40699609366682e-13), z);  // 1/8!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(1.9841270113829523e-4, -2.725596874933456e-12), z); // 1/7!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(1.3888889225199819e-3, -3.3631094437103215e-11), z);// 1/6!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(8.333333767950535e-3, -4.34617203337595e-10), z);   // 1/5!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(4.16666679084301e-2, -1.2417634698280722e-9), z);   // 1/4!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(1.666666716337204e-1, -4.967053879312289e-9), z);   // 1/3!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(0.5, 0.0), z);                                      // 1/2!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(1.0, 0.0), z);                                      // 1/1!
  p = ds_add(ds_mul(p, r, z), vec2<f32>(1.0, 0.0), z);                                      // 1/0!
  return vec2<f32>(ldexp(p.x, k), ldexp(p.y, k));
}
`;

/**
 * Dekker DS AO value & gradient evaluator for streaming tiles (6 storage buffers,
 * 0 workgroup storage). Evaluates Phi and (dPhi_x, dPhi_y, dPhi_z) through f-shells
 * to ~1e-13 relative error vs FP64 AoBasis::evaluate.
 */
export const AO_EVAL_TILE_DS_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct AoEvalDsParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  nshell: u32,
  need_grad: u32,
  out_row_offset: u32,
  jet_stride: u32,
  zero_mask: u32,
};

struct ShellRecDs {
  atom: u32,
  prim_begin: u32,
  prim_count: u32,
  ao_begin: u32,
  ao_count: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

struct AoRecDs {
  term_count: u32,
  l0: u32,
  l1: u32,
  l2: u32,
  w0: vec2<f32>,
  w1: vec2<f32>,
  w2: vec2<f32>,
  _pad: vec2<f32>,
};

@group(0) @binding(0) var<uniform> params: AoEvalDsParams;
@group(0) @binding(1) var<storage, read> grid_points_ds: array<vec2<f32>>; // [3 * npts]
@group(0) @binding(2) var<storage, read> centers_ds: array<vec2<f32>>;     // [3 * natom]
@group(0) @binding(3) var<storage, read> primitives_ds: array<vec2<f32>>;  // [2 * nprimitive]
@group(0) @binding(4) var<storage, read> shells: array<ShellRecDs>;
@group(0) @binding(5) var<storage, read> aos_ds: array<AoRecDs>;
@group(0) @binding(6) var<storage, read_write> ao_jets_ds: array<vec2<f32>>; // [4 * jet_stride]

@compute @workgroup_size(64, 1, 1)
fn ao_eval_tile_ds(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g_local: u32 = gid.x;
  let s_idx: u32 = gid.y;
  if (g_local >= params.tile_count || s_idx >= params.nshell) {
    return;
  }

  let z: u32 = params.zero_mask;
  let sh: ShellRecDs = shells[s_idx];
  let g_abs: u32 = params.point_offset + g_local;
  let p_base: u32 = g_abs * 3u;
  let c_base: u32 = sh.atom * 3u;

  let dx: vec2<f32> = ds_sub(grid_points_ds[p_base + 0u], centers_ds[c_base + 0u], z);
  let dy: vec2<f32> = ds_sub(grid_points_ds[p_base + 1u], centers_ds[c_base + 1u], z);
  let dz: vec2<f32> = ds_sub(grid_points_ds[p_base + 2u], centers_ds[c_base + 2u], z);
  let dx2: vec2<f32> = ds_mul(dx, dx, z);
  let dy2: vec2<f32> = ds_mul(dy, dy, z);
  let dz2: vec2<f32> = ds_mul(dz, dz, z);
  let r2: vec2<f32> = ds_add(ds_add(dx2, dy2, z), dz2, z);

  var r0: vec2<f32> = vec2<f32>(0.0, 0.0);
  var r1: vec2<f32> = vec2<f32>(0.0, 0.0);
  let p_end: u32 = sh.prim_begin + sh.prim_count;
  for (var p: u32 = sh.prim_begin; p < p_end; p = p + 1u) {
    let alpha: vec2<f32> = primitives_ds[2u * p + 0u];
    let coeff: vec2<f32> = primitives_ds[2u * p + 1u];
    let neg_arg: vec2<f32> = ds_mul(vec2<f32>(-alpha.x, -alpha.y), r2, z);
    if (neg_arg.x > -86.0) {
      let e_raw: vec2<f32> = ds_exp_neg(neg_arg, z);
      let e: vec2<f32> = ds_mul(coeff, e_raw, z);
      r0 = ds_add(r0, e, z);
      if (params.need_grad != 0u) {
        let m2a: vec2<f32> = ds_mul_f32(alpha, -2.0, z);
        r1 = ds_add(r1, ds_mul(m2a, e, z), z);
      }
    }
  }

  let row_base: u32 = (params.out_row_offset + g_local) * params.nao;
  let stride: u32 = params.jet_stride;
  let zero_ds: vec2<f32> = vec2<f32>(0.0, 0.0);

  if (r0.x == 0.0 && r0.y == 0.0 && r1.x == 0.0 && r1.y == 0.0) {
    for (var ao: u32 = sh.ao_begin; ao < sh.ao_begin + sh.ao_count; ao = ao + 1u) {
      let idx: u32 = row_base + ao;
      ao_jets_ds[idx] = zero_ds;
      if (params.need_grad != 0u) {
        ao_jets_ds[stride + idx] = zero_ds;
        ao_jets_ds[2u * stride + idx] = zero_ds;
        ao_jets_ds[3u * stride + idx] = zero_ds;
      }
    }
    return;
  }

  var xp: array<vec2<f32>, 5>;
  var yp: array<vec2<f32>, 5>;
  var zp: array<vec2<f32>, 5>;
  let one_ds: vec2<f32> = vec2<f32>(1.0, 0.0);
  xp[0] = one_ds; xp[1] = dx; xp[2] = dx2; xp[3] = ds_mul(dx2, dx, z); xp[4] = ds_mul(dx2, dx2, z);
  yp[0] = one_ds; yp[1] = dy; yp[2] = dy2; yp[3] = ds_mul(dy2, dy, z); yp[4] = ds_mul(dy2, dy2, z);
  zp[0] = one_ds; zp[1] = dz; zp[2] = dz2; zp[3] = ds_mul(dz2, dz, z); zp[4] = ds_mul(dz2, dz2, z);

  for (var ao: u32 = sh.ao_begin; ao < sh.ao_begin + sh.ao_count; ao = ao + 1u) {
    let rec: AoRecDs = aos_ds[ao];
    var val: vec2<f32> = zero_ds;
    var gx: vec2<f32> = zero_ds;
    var gy: vec2<f32> = zero_ds;
    var gz: vec2<f32> = zero_ds;

    for (var t: u32 = 0u; t < rec.term_count; t = t + 1u) {
      var pl: u32 = rec.l0;
      var w: vec2<f32> = rec.w0;
      if (t == 1u) { pl = rec.l1; w = rec.w1; }
      else if (t == 2u) { pl = rec.l2; w = rec.w2; }
      let lx: u32 = pl & 3u;
      let ly: u32 = (pl >> 2u) & 3u;
      let lz: u32 = (pl >> 4u) & 3u;

      let px: vec2<f32> = xp[lx];
      let py: vec2<f32> = yp[ly];
      let pz: vec2<f32> = zp[lz];
      let pyz: vec2<f32> = ds_mul(py, pz, z);
      let wr0: vec2<f32> = ds_mul(w, r0, z);
      val = ds_add(val, ds_mul(ds_mul(wr0, px, z), pyz, z), z);

      if (params.need_grad != 0u) {
        var dpx: vec2<f32> = ds_mul(xp[lx + 1u], r1, z);
        if (lx > 0u) {
          dpx = ds_add(ds_mul(ds_mul_f32(xp[lx - 1u], f32(lx), z), r0, z), dpx, z);
        }
        var dpy: vec2<f32> = ds_mul(yp[ly + 1u], r1, z);
        if (ly > 0u) {
          dpy = ds_add(ds_mul(ds_mul_f32(yp[ly - 1u], f32(ly), z), r0, z), dpy, z);
        }
        var dpz: vec2<f32> = ds_mul(zp[lz + 1u], r1, z);
        if (lz > 0u) {
          dpz = ds_add(ds_mul(ds_mul_f32(zp[lz - 1u], f32(lz), z), r0, z), dpz, z);
        }
        gx = ds_add(gx, ds_mul(ds_mul(w, dpx, z), pyz, z), z);
        gy = ds_add(gy, ds_mul(ds_mul(w, px, z), ds_mul(dpy, pz, z), z), z);
        gz = ds_add(gz, ds_mul(ds_mul(w, px, z), ds_mul(py, dpz, z), z), z);
      }
    }

    let idx: u32 = row_base + ao;
    ao_jets_ds[idx] = val;
    if (params.need_grad != 0u) {
      ao_jets_ds[stride + idx] = gx;
      ao_jets_ds[2u * stride + idx] = gy;
      ao_jets_ds[3u * stride + idx] = gz;
    }
  }
}
`;

/**
 * 2x2 register-blocked 32x32x16 shared-memory tiled Dekker DS GEMM (vec2<f32>):
 *   C = op(A) * op(B) + (beta_add ? C : 0)
 * Workgroup storage: 2 * 512 * 8 B = 8 KiB (<= 16 KiB WebGPU 1.0 minimum).
 * Storage buffers: 3 (<= 8 WebGPU 1.0 minimum).
 */
export const GEMM_DS_32X32_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct GemmDs32Params {
  m: u32,
  n: u32,
  k: u32,
  flags: u32,     // bit 0: transA, bit 1: transB
  offset_a: u32,  // element offset in vec2<f32>
  offset_b: u32,  // element offset in vec2<f32>
  beta_add: u32,  // 0: overwrite C, 1: add to C
  zero_mask: u32, // runtime 0u
};

@group(0) @binding(0) var<uniform> params: GemmDs32Params;
@group(0) @binding(1) var<storage, read> mat_a: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> mat_b: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> mat_c: array<vec2<f32>>;

var<workgroup> sh_a: array<vec2<f32>, 512>; // 32 x 16
var<workgroup> sh_b: array<vec2<f32>, 512>; // 16 x 32

@compute @workgroup_size(16, 16, 1)
fn gemm_ds_32x32(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let z: u32 = params.zero_mask;
  let tid: u32 = lid.y * 16u + lid.x;
  let row_base: u32 = wg_id.y * 32u;
  let col_base: u32 = wg_id.x * 32u;
  let trans_a: bool = (params.flags & 1u) != 0u;
  let trans_b: bool = (params.flags & 2u) != 0u;
  let zero_ds: vec2<f32> = vec2<f32>(0.0, 0.0);

  var acc00: vec2<f32> = zero_ds;
  var acc01: vec2<f32> = zero_ds;
  var acc10: vec2<f32> = zero_ds;
  var acc11: vec2<f32> = zero_ds;

  let num_k_tiles: u32 = (params.k + 15u) / 16u;
  for (var kt: u32 = 0u; kt < num_k_tiles; kt = kt + 1u) {
    let k0: u32 = kt * 16u;

    for (var s: u32 = 0u; s < 2u; s = s + 1u) {
      let lin: u32 = tid + s * 256u;
      let a_r: u32 = lin >> 4u;
      let a_k: u32 = lin & 15u;
      let g_r: u32 = row_base + a_r;
      let g_k: u32 = k0 + a_k;
      var va: vec2<f32> = zero_ds;
      if (g_r < params.m && g_k < params.k) {
        let a_idx: u32 = params.offset_a + select(g_r * params.k + g_k, g_k * params.m + g_r, trans_a);
        va = mat_a[a_idx];
      }
      sh_a[lin] = va;

      let b_k: u32 = lin >> 5u;
      let b_c: u32 = lin & 31u;
      let gb_k: u32 = k0 + b_k;
      let gb_c: u32 = col_base + b_c;
      var vb: vec2<f32> = zero_ds;
      if (gb_k < params.k && gb_c < params.n) {
        let b_idx: u32 = params.offset_b + select(gb_k * params.n + gb_c, gb_c * params.k + gb_k, trans_b);
        vb = mat_b[b_idx];
      }
      sh_b[lin] = vb;
    }

    workgroupBarrier();

    let r_off: u32 = lid.y * 2u;
    let c_off: u32 = lid.x * 2u;
    for (var kk: u32 = 0u; kk < 16u; kk = kk + 1u) {
      let a0: vec2<f32> = sh_a[(r_off + 0u) * 16u + kk];
      let a1: vec2<f32> = sh_a[(r_off + 1u) * 16u + kk];
      let b0: vec2<f32> = sh_b[kk * 32u + (c_off + 0u)];
      let b1: vec2<f32> = sh_b[kk * 32u + (c_off + 1u)];
      acc00 = ds_add(acc00, ds_mul(a0, b0, z), z);
      acc01 = ds_add(acc01, ds_mul(a0, b1, z), z);
      acc10 = ds_add(acc10, ds_mul(a1, b0, z), z);
      acc11 = ds_add(acc11, ds_mul(a1, b1, z), z);
    }

    workgroupBarrier();
  }

  let r0: u32 = row_base + lid.y * 2u;
  let c0: u32 = col_base + lid.x * 2u;
  if (r0 < params.m && c0 < params.n) {
    let idx: u32 = r0 * params.n + c0;
    mat_c[idx] = select(acc00, ds_add(mat_c[idx], acc00, z), params.beta_add != 0u);
  }
  if (r0 < params.m && c0 + 1u < params.n) {
    let idx: u32 = r0 * params.n + c0 + 1u;
    mat_c[idx] = select(acc01, ds_add(mat_c[idx], acc01, z), params.beta_add != 0u);
  }
  if (r0 + 1u < params.m && c0 < params.n) {
    let idx: u32 = (r0 + 1u) * params.n + c0;
    mat_c[idx] = select(acc10, ds_add(mat_c[idx], acc10, z), params.beta_add != 0u);
  }
  if (r0 + 1u < params.m && c0 + 1u < params.n) {
    let idx: u32 = (r0 + 1u) * params.n + c0 + 1u;
    mat_c[idx] = select(acc11, ds_add(mat_c[idx], acc11, z), params.beta_add != 0u);
  }
}
`;

export const XC_FEATURES_DENSITY_DS_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct FeatDensDsParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  need_grad: u32,
  ao_row_offset: u32,
  jet_stride: u32,
  zero_mask: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: FeatDensDsParams;
@group(0) @binding(1) var<storage, read> ao_jets_ds: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> p0_ds: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> features_ds: array<vec2<f32>>; // [npts * 5]

@compute @workgroup_size(64, 1, 1)
fn xc_features_density_ds(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g_local: u32 = gid.x;
  if (g_local >= params.tile_count) {
    return;
  }
  let z: u32 = params.zero_mask;
  let ao_base: u32 = (params.ao_row_offset + g_local) * params.nao;
  let p_base: u32 = g_local * params.nao;
  let stride: u32 = params.jet_stride;
  let zero_ds: vec2<f32> = vec2<f32>(0.0, 0.0);

  var rho: vec2<f32> = zero_ds;
  var gx: vec2<f32> = zero_ds;
  var gy: vec2<f32> = zero_ds;
  var gz: vec2<f32> = zero_ds;
  for (var mu: u32 = 0u; mu < params.nao; mu = mu + 1u) {
    let pv: vec2<f32> = p0_ds[p_base + mu];
    let idx: u32 = ao_base + mu;
    rho = ds_add(rho, ds_mul(ao_jets_ds[idx], pv, z), z);
    if (params.need_grad != 0u) {
      gx = ds_add(gx, ds_mul(ao_jets_ds[stride + idx], pv, z), z);
      gy = ds_add(gy, ds_mul(ao_jets_ds[2u * stride + idx], pv, z), z);
      gz = ds_add(gz, ds_mul(ao_jets_ds[3u * stride + idx], pv, z), z);
    }
  }

  let out_base: u32 = (params.point_offset + g_local) * 5u;
  features_ds[out_base + 0u] = rho;
  features_ds[out_base + 1u] = ds_mul_f32(gx, 2.0, z);
  features_ds[out_base + 2u] = ds_mul_f32(gy, 2.0, z);
  features_ds[out_base + 3u] = ds_mul_f32(gz, 2.0, z);
  features_ds[out_base + 4u] = zero_ds;
}
`;

export const XC_FEATURES_TAU_AXIS_DS_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct TauAxisDsParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  ao_elem_offset: u32,
  zero_mask: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: TauAxisDsParams;
@group(0) @binding(1) var<storage, read> ao_jets_ds: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> pk_ds: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> features_ds: array<vec2<f32>>;

@compute @workgroup_size(64, 1, 1)
fn xc_features_tau_axis_ds(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g_local: u32 = gid.x;
  if (g_local >= params.tile_count) {
    return;
  }
  let z: u32 = params.zero_mask;
  let ao_base: u32 = params.ao_elem_offset + g_local * params.nao;
  let p_base: u32 = g_local * params.nao;
  var acc: vec2<f32> = vec2<f32>(0.0, 0.0);
  for (var mu: u32 = 0u; mu < params.nao; mu = mu + 1u) {
    acc = ds_add(acc, ds_mul(ao_jets_ds[ao_base + mu], pk_ds[p_base + mu], z), z);
  }
  let out_idx: u32 = (params.point_offset + g_local) * 5u + 4u;
  features_ds[out_idx] = ds_add(features_ds[out_idx], ds_mul_f32(acc, 0.5, z), z);
}
`;

export const XC_FEATURES_FACTOR_DS_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct FactorFeatDsParams {
  point_offset: u32,
  tile_count: u32,
  nocc: u32,
  flags: u32, // bit 0: need_grad, bit 1: need_tau
  zero_mask: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: FactorFeatDsParams;
@group(0) @binding(1) var<storage, read> m0_ds: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> mx_ds: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> my_ds: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read> mz_ds: array<vec2<f32>>;
@group(0) @binding(5) var<storage, read_write> features_ds: array<vec2<f32>>;

@compute @workgroup_size(64, 1, 1)
fn xc_features_factor_ds(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g_local: u32 = gid.x;
  if (g_local >= params.tile_count) {
    return;
  }
  let z: u32 = params.zero_mask;
  let base: u32 = g_local * params.nocc;
  let do_grad: bool = (params.flags & 1u) != 0u;
  let do_tau: bool = (params.flags & 2u) != 0u;
  let zero_ds: vec2<f32> = vec2<f32>(0.0, 0.0);

  var rho: vec2<f32> = zero_ds;
  var gx: vec2<f32> = zero_ds;
  var gy: vec2<f32> = zero_ds;
  var gz: vec2<f32> = zero_ds;
  var tau: vec2<f32> = zero_ds;

  for (var i: u32 = 0u; i < params.nocc; i = i + 1u) {
    let idx: u32 = base + i;
    let v0: vec2<f32> = m0_ds[idx];
    rho = ds_add(rho, ds_mul(v0, v0, z), z);
    if (do_grad) {
      let vx: vec2<f32> = mx_ds[idx];
      let vy: vec2<f32> = my_ds[idx];
      let vz: vec2<f32> = mz_ds[idx];
      gx = ds_add(gx, ds_mul(v0, vx, z), z);
      gy = ds_add(gy, ds_mul(v0, vy, z), z);
      gz = ds_add(gz, ds_mul(v0, vz, z), z);
      if (do_tau) {
        let t2: vec2<f32> = ds_add(ds_add(ds_mul(vx, vx, z), ds_mul(vy, vy, z), z), ds_mul(vz, vz, z), z);
        tau = ds_add(tau, t2, z);
      }
    }
  }

  let out_base: u32 = (params.point_offset + g_local) * 5u;
  features_ds[out_base + 0u] = rho;
  features_ds[out_base + 1u] = ds_mul_f32(gx, 2.0, z);
  features_ds[out_base + 2u] = ds_mul_f32(gy, 2.0, z);
  features_ds[out_base + 3u] = ds_mul_f32(gz, 2.0, z);
  features_ds[out_base + 4u] = ds_mul_f32(tau, 0.5, z);
}
`;

export const XC_WEIGHT_GGA_DS_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct WeightDsParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  need_grad: u32,
  ao_row_offset: u32,
  jet_stride: u32,
  zero_mask: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: WeightDsParams;
@group(0) @binding(1) var<storage, read> ao_jets_ds: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> xc_weights_ds: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> w0_out_ds: array<vec2<f32>>;

@compute @workgroup_size(16, 16, 1)
fn xc_weight_gga_ds(@builtin(global_invocation_id) gid: vec3<u32>) {
  let mu: u32 = gid.x;
  let g_local: u32 = gid.y;
  if (g_local >= params.tile_count || mu >= params.nao) {
    return;
  }
  let z: u32 = params.zero_mask;
  let w_base: u32 = (params.point_offset + g_local) * 5u;
  let ao_idx: u32 = (params.ao_row_offset + g_local) * params.nao + mu;
  let stride: u32 = params.jet_stride;

  var acc: vec2<f32> = ds_mul(ds_mul_f32(xc_weights_ds[w_base + 0u], 0.5, z), ao_jets_ds[ao_idx], z);
  if (params.need_grad != 0u) {
    acc = ds_add(acc, ds_mul(xc_weights_ds[w_base + 1u], ao_jets_ds[stride + ao_idx], z), z);
    acc = ds_add(acc, ds_mul(xc_weights_ds[w_base + 2u], ao_jets_ds[2u * stride + ao_idx], z), z);
    acc = ds_add(acc, ds_mul(xc_weights_ds[w_base + 3u], ao_jets_ds[3u * stride + ao_idx], z), z);
  }
  w0_out_ds[g_local * params.nao + mu] = acc;
}
`;

export const XC_WEIGHT_TAU_DS_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct WeightTauDsParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  ao_elem_offset: u32,
  zero_mask: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: WeightTauDsParams;
@group(0) @binding(1) var<storage, read> ao_jets_ds: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> xc_weights_ds: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> wk_out_ds: array<vec2<f32>>;

@compute @workgroup_size(16, 16, 1)
fn xc_weight_tau_ds(@builtin(global_invocation_id) gid: vec3<u32>) {
  let mu: u32 = gid.x;
  let g_local: u32 = gid.y;
  if (g_local >= params.tile_count || mu >= params.nao) {
    return;
  }
  let z: u32 = params.zero_mask;
  let w_tau: vec2<f32> = xc_weights_ds[(params.point_offset + g_local) * 5u + 4u];
  let ao_idx: u32 = params.ao_elem_offset + g_local * params.nao + mu;
  wk_out_ds[g_local * params.nao + mu] = ds_mul(w_tau, ao_jets_ds[ao_idx], z);
}
`;

export const XC_SYMMETRIZE_VXC_DS_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct SymDsParams {
  nao: u32,
  add_kin: u32,
  zero_mask: u32,
  _pad0: u32,
};

@group(0) @binding(0) var<uniform> params: SymDsParams;
@group(0) @binding(1) var<storage, read> mat_m_ds: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> mat_kin_ds: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> vxc_out_ds: array<vec2<f32>>;

@compute @workgroup_size(16, 16, 1)
fn xc_symmetrize_vxc_ds(@builtin(global_invocation_id) gid: vec3<u32>) {
  let col: u32 = gid.x;
  let row: u32 = gid.y;
  if (row >= params.nao || col >= params.nao) {
    return;
  }
  let z: u32 = params.zero_mask;
  let idx: u32 = row * params.nao + col;
  let idx_t: u32 = col * params.nao + row;
  var val: vec2<f32> = ds_add(mat_m_ds[idx], mat_m_ds[idx_t], z);
  if (params.add_kin != 0u) {
    let kin_sym: vec2<f32> = ds_mul_f32(ds_add(mat_kin_ds[idx], mat_kin_ds[idx_t], z), 0.5, z);
    val = ds_add(val, kin_sym, z);
  }
  vxc_out_ds[idx] = val;
}
`;

/**
 * Per-point DFT XC stationary force contraction (grid-owner translation leg):
 *   point_grad_ds[g, axis] = sum_{mu: split || center(mu) != owner(g)} contrib(g, mu, axis)
 *
 * Uses Knuth two_sum (vec2<f32>) across AOs so summing hundreds of valence terms
 * preserves full precision and matches XC_FORCE_AO_REDUCE_WGSL for exact sum(F) = 0.
 * Storage buffers: 6 (<= 8 WebGPU 1.0 minimum), workgroup memory: 0 B.
 */
export const XC_FORCE_POINT_SUM_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct XcForceParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  jet_stride: u32,
  p_stride: u32,
  split_mode: u32,
  zero_mask: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> params: XcForceParams;
@group(0) @binding(1) var<storage, read> ao_jets: array<f32>;
@group(0) @binding(2) var<storage, read> p_jets: array<f32>;
@group(0) @binding(3) var<storage, read> xc_derivs: array<f32>;
@group(0) @binding(4) var<storage, read> ao_centers: array<u32>;
@group(0) @binding(5) var<storage, read> point_owners: array<u32>;
@group(0) @binding(6) var<storage, read_write> point_grad_ds: array<vec2<f32>>;

@compute @workgroup_size(64, 1, 1)
fn xc_force_point_sum(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g_local: u32 = gid.x;
  if (g_local >= params.tile_count) {
    return;
  }
  let g: u32 = params.point_offset + g_local;
  let owner: u32 = point_owners[g];
  let z: u32 = params.zero_mask;
  let c_base: u32 = 5u * g;
  let c0: f32 = xc_derivs[c_base + 0u];
  let c1: f32 = xc_derivs[c_base + 1u];
  let c2: f32 = xc_derivs[c_base + 2u];
  let c3: f32 = xc_derivs[c_base + 3u];
  let c4: f32 = xc_derivs[c_base + 4u];

  let row_base: u32 = g_local * params.nao;
  let js: u32 = params.jet_stride;
  let ps: u32 = params.p_stride;
  let include_owner: bool = params.split_mode != 0u;

  var ax: vec2<f32> = vec2<f32>(0.0, 0.0);
  var ay: vec2<f32> = vec2<f32>(0.0, 0.0);
  var az: vec2<f32> = vec2<f32>(0.0, 0.0);

  for (var mu: u32 = 0u; mu < params.nao; mu = mu + 1u) {
    if (!include_owner && ao_centers[mu] == owner) {
      continue;
    }
    let idx: u32 = row_base + mu;
    let p0: f32 = p_jets[idx];
    let p1: f32 = p_jets[ps + idx];
    let p2: f32 = p_jets[2u * ps + idx];
    let p3: f32 = p_jets[3u * ps + idx];

    let d1: f32 = ao_jets[js + idx];
    let d2: f32 = ao_jets[2u * js + idx];
    let d3: f32 = ao_jets[3u * js + idx];
    let hxx: f32 = ao_jets[4u * js + idx];
    let hxy: f32 = ao_jets[5u * js + idx];
    let hxz: f32 = ao_jets[6u * js + idx];
    let hyy: f32 = ao_jets[7u * js + idx];
    let hyz: f32 = ao_jets[8u * js + idx];
    let hzz: f32 = ao_jets[9u * js + idx];

    let fx: f32 = c0 * d1 * p0
      + c1 * (hxx * p0 + d1 * p1)
      + c2 * (hxy * p0 + d1 * p2)
      + c3 * (hxz * p0 + d1 * p3)
      + c4 * (hxx * p1 + hxy * p2 + hxz * p3);
    let fy: f32 = c0 * d2 * p0
      + c1 * (hxy * p0 + d2 * p1)
      + c2 * (hyy * p0 + d2 * p2)
      + c3 * (hyz * p0 + d2 * p3)
      + c4 * (hxy * p1 + hyy * p2 + hyz * p3);
    let fz: f32 = c0 * d3 * p0
      + c1 * (hxz * p0 + d3 * p1)
      + c2 * (hyz * p0 + d3 * p2)
      + c3 * (hzz * p0 + d3 * p3)
      + c4 * (hxz * p1 + hyz * p2 + hzz * p3);

    ax = ds_add(ax, vec2<f32>(fx, 0.0), z);
    ay = ds_add(ay, vec2<f32>(fy, 0.0), z);
    az = ds_add(az, vec2<f32>(fz, 0.0), z);
  }

  let out_base: u32 = 3u * g;
  point_grad_ds[out_base + 0u] = ax;
  point_grad_ds[out_base + 1u] = ay;
  point_grad_ds[out_base + 2u] = az;
}
`;

/**
 * Per-AO DFT XC stationary force contraction (AO-center leg):
 *   ao_grad_ds[mu, axis] += sum_{g in tile: split || owner(g) != center(mu)} contrib(g, mu, axis)
 *
 * One 64-thread workgroup per AO reduces across all tile points in 1.5 KiB shared
 * memory using Knuth two_sum (vec2<f32>) and accumulates directly into ao_grad_ds
 * (zero atomics, zero races). Storage buffers: 6 (<= 8), workgroup memory: 1.5 KiB.
 */
export const XC_FORCE_AO_REDUCE_WGSL = /* wgsl */ `
${DEKKER_XC_DS_WGSL_HELPERS}

struct XcForceParams {
  point_offset: u32,
  tile_count: u32,
  nao: u32,
  jet_stride: u32,
  p_stride: u32,
  split_mode: u32,
  zero_mask: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> params: XcForceParams;
@group(0) @binding(1) var<storage, read> ao_jets: array<f32>;
@group(0) @binding(2) var<storage, read> p_jets: array<f32>;
@group(0) @binding(3) var<storage, read> xc_derivs: array<f32>;
@group(0) @binding(4) var<storage, read> ao_centers: array<u32>;
@group(0) @binding(5) var<storage, read> point_owners: array<u32>;
@group(0) @binding(6) var<storage, read_write> ao_grad_ds: array<vec2<f32>>;

var<workgroup> sh_x: array<vec2<f32>, 64>;
var<workgroup> sh_y: array<vec2<f32>, 64>;
var<workgroup> sh_z: array<vec2<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn xc_force_ao_reduce(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
) {
  let mu: u32 = wg_id.x;
  if (mu >= params.nao) {
    return;
  }
  let tid: u32 = lid.x;
  let center: u32 = ao_centers[mu];
  let z: u32 = params.zero_mask;
  let js: u32 = params.jet_stride;
  let ps: u32 = params.p_stride;
  let include_owner: bool = params.split_mode != 0u;

  var ax: vec2<f32> = vec2<f32>(0.0, 0.0);
  var ay: vec2<f32> = vec2<f32>(0.0, 0.0);
  var az: vec2<f32> = vec2<f32>(0.0, 0.0);

  var g_local: u32 = tid;
  while (g_local < params.tile_count) {
    let g: u32 = params.point_offset + g_local;
    if (include_owner || point_owners[g] != center) {
      let c_base: u32 = 5u * g;
      let c0: f32 = xc_derivs[c_base + 0u];
      let c1: f32 = xc_derivs[c_base + 1u];
      let c2: f32 = xc_derivs[c_base + 2u];
      let c3: f32 = xc_derivs[c_base + 3u];
      let c4: f32 = xc_derivs[c_base + 4u];

      let idx: u32 = g_local * params.nao + mu;
      let p0: f32 = p_jets[idx];
      let p1: f32 = p_jets[ps + idx];
      let p2: f32 = p_jets[2u * ps + idx];
      let p3: f32 = p_jets[3u * ps + idx];

      let d1: f32 = ao_jets[js + idx];
      let d2: f32 = ao_jets[2u * js + idx];
      let d3: f32 = ao_jets[3u * js + idx];
      let hxx: f32 = ao_jets[4u * js + idx];
      let hxy: f32 = ao_jets[5u * js + idx];
      let hxz: f32 = ao_jets[6u * js + idx];
      let hyy: f32 = ao_jets[7u * js + idx];
      let hyz: f32 = ao_jets[8u * js + idx];
      let hzz: f32 = ao_jets[9u * js + idx];

      let fx: f32 = c0 * d1 * p0
        + c1 * (hxx * p0 + d1 * p1)
        + c2 * (hxy * p0 + d1 * p2)
        + c3 * (hxz * p0 + d1 * p3)
        + c4 * (hxx * p1 + hxy * p2 + hxz * p3);
      let fy: f32 = c0 * d2 * p0
        + c1 * (hxy * p0 + d2 * p1)
        + c2 * (hyy * p0 + d2 * p2)
        + c3 * (hyz * p0 + d2 * p3)
        + c4 * (hxy * p1 + hyy * p2 + hyz * p3);
      let fz: f32 = c0 * d3 * p0
        + c1 * (hxz * p0 + d3 * p1)
        + c2 * (hyz * p0 + d3 * p2)
        + c3 * (hzz * p0 + d3 * p3)
        + c4 * (hxz * p1 + hyz * p2 + hzz * p3);

      ax = ds_add(ax, vec2<f32>(fx, 0.0), z);
      ay = ds_add(ay, vec2<f32>(fy, 0.0), z);
      az = ds_add(az, vec2<f32>(fz, 0.0), z);
    }
    g_local = g_local + 64u;
  }

  sh_x[tid] = ax;
  sh_y[tid] = ay;
  sh_z[tid] = az;
  workgroupBarrier();

  for (var s: u32 = 32u; s > 0u; s = s >> 1u) {
    if (tid < s) {
      sh_x[tid] = ds_add(sh_x[tid], sh_x[tid + s], z);
      sh_y[tid] = ds_add(sh_y[tid], sh_y[tid + s], z);
      sh_z[tid] = ds_add(sh_z[tid], sh_z[tid + s], z);
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    let out_base: u32 = 3u * mu;
    ao_grad_ds[out_base + 0u] = ds_add(ao_grad_ds[out_base + 0u], sh_x[0u], z);
    ao_grad_ds[out_base + 1u] = ds_add(ao_grad_ds[out_base + 1u], sh_y[0u], z);
    ao_grad_ds[out_base + 2u] = ds_add(ao_grad_ds[out_base + 2u], sh_z[0u], z);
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

/**
 * Pure-JS FP32 mirror of AO_EVAL_ORDER2_TILE_WGSL for unit-test parity against
 * finite differences and C++ AoBasis::evaluate(..., order=2).
 */
export function evaluateAoOrder2TileFp32Reference(basisJson, gridPointsF32, pointOffset, tileCount) {
  const f = Math.fround;
  const packed = packXcBasisForGpu(basisJson);
  const {nao, nshell, centersF32, primitivesF32, shellsU32, aosRaw} = packed;
  const aosU32 = new Uint32Array(aosRaw);
  const aosF32 = new Float32Array(aosRaw);
  const jetStride = tileCount * nao;
  const jets = new Float32Array(10 * jetStride);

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

      let r0 = f(0), r1 = f(0), r2Rad = f(0);
      for (let p = pBeg; p < pBeg + pCnt; p++) {
        const alpha = primitivesF32[2 * p];
        const coeff = primitivesF32[2 * p + 1];
        const arg = f(-alpha * r2);
        if (arg > -87.0) {
          const e = f(coeff * f(Math.exp(arg)));
          const m2a = f(-2.0 * alpha);
          const t1 = f(m2a * e);
          r0 = f(r0 + e);
          r1 = f(r1 + t1);
          r2Rad = f(r2Rad + f(m2a * t1));
        }
      }
      if (r0 === 0 && r1 === 0 && r2Rad === 0) continue;

      const dx2 = f(dx * dx), dy2 = f(dy * dy), dz2 = f(dz * dz);
      const dx3 = f(dx2 * dx), dy3 = f(dy2 * dy), dz3 = f(dz2 * dz);
      const dx4 = f(dx2 * dx2), dy4 = f(dy2 * dy2), dz4 = f(dz2 * dz2);
      const xp = [f(1), dx, dx2, dx3, dx4, f(dx4 * dx)];
      const yp = [f(1), dy, dy2, dy3, dy4, f(dy4 * dy)];
      const zp = [f(1), dz, dz2, dz3, dz4, f(dz4 * dz)];
      const rowBase = g * nao;

      for (let ao = aoBeg; ao < aoBeg + aoCnt; ao++) {
        const recBase = ao * 8;
        const tCnt = aosU32[recBase + 0];
        let val = f(0), gx = f(0), gy = f(0), gz = f(0);
        let hxx = f(0), hxy = f(0), hxz = f(0), hyy = f(0), hyz = f(0), hzz = f(0);
        for (let t = 0; t < tCnt; t++) {
          const pl = aosU32[recBase + 1 + t];
          const w = aosF32[recBase + 4 + t];
          const lx = pl & 3, ly = (pl >> 2) & 3, lz = (pl >> 4) & 3;
          const px = xp[lx], py = yp[ly], pz = zp[lz];
          const px1 = xp[lx + 1], py1 = yp[ly + 1], pz1 = zp[lz + 1];
          const px2 = xp[lx + 2], py2 = yp[ly + 2], pz2 = zp[lz + 2];
          const fx1 = lx > 0 ? f(lx * xp[lx - 1]) : f(0);
          const fy1 = ly > 0 ? f(ly * yp[ly - 1]) : f(0);
          const fz1 = lz > 0 ? f(lz * zp[lz - 1]) : f(0);
          const fx2 = lx > 1 ? f((lx * (lx - 1)) * xp[lx - 2]) : f(0);
          const fy2 = ly > 1 ? f((ly * (ly - 1)) * yp[ly - 2]) : f(0);
          const fz2 = lz > 1 ? f((lz * (lz - 1)) * zp[lz - 2]) : f(0);

          val = f(val + f(f(f(w * r0) * px) * f(py * pz)));
          gx = f(gx + f(f(w * f(f(fx1 * r0) + f(px1 * r1))) * f(py * pz)));
          gy = f(gy + f(f(w * px) * f(f(f(fy1 * r0) + f(py1 * r1)) * pz)));
          gz = f(gz + f(f(w * f(px * py)) * f(f(fz1 * r0) + f(pz1 * r1))));

          hxx = f(hxx + f(f(w * f(f(f(fx2 * r0) + f(f((2 * lx + 1) * px) * r1)) + f(px2 * r2Rad))) * f(py * pz)));
          hyy = f(hyy + f(f(w * px) * f(f(f(f(fy2 * r0) + f(f((2 * ly + 1) * py) * r1)) + f(py2 * r2Rad)) * pz)));
          hzz = f(hzz + f(f(w * f(px * py)) * f(f(f(fz2 * r0) + f(f((2 * lz + 1) * pz) * r1)) + f(pz2 * r2Rad))));

          hxy = f(hxy + f(f(w * f(f(f(fx1 * fy1) * r0) + f(f(f(fx1 * py1) + f(px1 * fy1)) * r1) + f(f(px1 * py1) * r2Rad))) * pz));
          hxz = f(hxz + f(f(w * f(f(f(fx1 * fz1) * r0) + f(f(f(fx1 * pz1) + f(px1 * fz1)) * r1) + f(f(px1 * pz1) * r2Rad))) * py));
          hyz = f(hyz + f(f(w * px) * f(f(f(fy1 * fz1) * r0) + f(f(f(fy1 * pz1) + f(py1 * fz1)) * r1) + f(f(py1 * pz1) * r2Rad))));
        }
        const idx = rowBase + ao;
        jets[0 * jetStride + idx] = val;
        jets[1 * jetStride + idx] = gx;
        jets[2 * jetStride + idx] = gy;
        jets[3 * jetStride + idx] = gz;
        jets[4 * jetStride + idx] = hxx;
        jets[5 * jetStride + idx] = hxy;
        jets[6 * jetStride + idx] = hxz;
        jets[7 * jetStride + idx] = hyy;
        jets[8 * jetStride + idx] = hyz;
        jets[9 * jetStride + idx] = hzz;
      }
    }
  }
  return jets;
}

/** Split an FP64 array (or array-like) into interleaved Dekker DS vec2<f32> [hi, lo, ...]. */
export function splitFloat64ArrayToDs(src, count = src.length) {
  const out = new Float32Array(count * 2);
  for (let i = 0; i < count; i++) {
    const v = src[i];
    const hi = Math.fround(v);
    out[2 * i + 0] = hi;
    out[2 * i + 1] = Math.fround(v - hi);
  }
  return out;
}

/** Recombine interleaved Dekker DS vec2<f32> [hi, lo, ...] back into exact FP64. */
export function joinDsToFloat64Array(dsF32, count = dsF32.length >> 1) {
  const out = new Float64Array(count);
  for (let i = 0; i < count; i++) {
    out[i] = dsF32[2 * i + 0] + dsF32[2 * i + 1];
  }
  return out;
}

/** Pack AoBasis JSON descriptor into Dekker DS (vec2<f32>) GPU buffers (~40-120 KB). */
export function packXcBasisDsForGpu(basisJson) {
  const {natom, nprimitive, nao, centers, primitives, aos} = basisJson;
  const centersDsF32 = splitFloat64ArrayToDs(centers, 3 * natom);
  const primitivesDsF32 = splitFloat64ArrayToDs(primitives, 2 * nprimitive);
  const aosDsRaw = new ArrayBuffer(nao * 48);
  const aosU32 = new Uint32Array(aosDsRaw);
  const aosF32 = new Float32Array(aosDsRaw);
  for (let ao = 0; ao < nao; ao++) {
    const terms = aos[ao].terms;
    const base = ao * 12; // 48 bytes = 12 u32/f32 words
    aosU32[base + 0] = terms.length;
    for (let t = 0; t < terms.length && t < 3; t++) {
      const [lx, ly, lz, w] = terms[t];
      aosU32[base + 1 + t] = (lx & 3) | ((ly & 3) << 2) | ((lz & 3) << 4);
      const hi = Math.fround(w);
      aosF32[base + 4 + 2 * t + 0] = hi;
      aosF32[base + 4 + 2 * t + 1] = Math.fround(w - hi);
    }
  }
  return {centersDsF32, primitivesDsF32, aosDsRaw};
}

/** Pack exact FP64 molecular grid points [3 * npts] into Dekker DS vec2<f32>. */
export function packXcGridPointsDsForGpu(pointsF64, npts) {
  return splitFloat64ArrayToDs(pointsF64, 3 * npts);
}

/** Pure-JS reference mirror of WGSL `ds_exp_neg` for unit-test verification. */
export function dsExpNegReference(x) {
  const f = Math.fround;
  const quickTwoSum = (a, b) => {
    const s = f(a + b);
    return [s, f(b - f(s - a))];
  };
  const twoSum = (a, b) => {
    const s = f(a + b);
    const v = f(s - a);
    return [s, f(f(a - f(s - v)) + f(b - v))];
  };
  const split = a => {
    const c = f(4097.0 * a);
    const ab = f(c - a);
    const ahi = f(c - ab);
    return [ahi, f(a - ahi)];
  };
  const twoProd = (a, b) => {
    const p = f(a * b);
    if (Math.abs(a) > 1e18 || Math.abs(b) > 1e18) return [p, 0];
    const [ah, al] = split(a);
    const [bh, bl] = split(b);
    let e = f(f(ah * bh) - p);
    e = f(e + f(ah * bl));
    e = f(e + f(al * bh));
    e = f(e + f(al * bl));
    return [p, e];
  };
  const dsAdd = (a, b) => {
    const s = twoSum(a[0], b[0]);
    const t = twoSum(a[1], b[1]);
    const vh = quickTwoSum(s[0], f(s[1] + t[0]));
    return quickTwoSum(vh[0], f(t[1] + vh[1]));
  };
  const dsMul = (a, b) => {
    const p = twoProd(a[0], b[0]);
    return quickTwoSum(p[0], f(p[1] + f(f(a[0] * b[1]) + f(a[1] * b[0]))));
  };
  const dsMulF32 = (a, s) => {
    const p = twoProd(a[0], s);
    return quickTwoSum(p[0], f(p[1] + f(a[1] * s)));
  };
  const xHi = f(x);
  const xDs = [xHi, f(x - xHi)];
  if (xDs[0] <= -86.0) return 0.0;
  const k = Math.round(xDs[0] * f(1.4426950408889634));
  const ln2 = [f(0.6931471824645996), f(-1.9046542121259336e-9)];
  const kLn2 = dsMulF32(ln2, f(k));
  const r = dsAdd(xDs, [-kLn2[0], -kLn2[1]]);
  const coeffs = [
    [f(2.0876755879584152e-9), f(1.1082839809204342e-16)],
    [f(2.5052107943679403e-8), f(4.4176230446483665e-16)],
    [f(2.755731998149713e-7), f(-7.575112209051195e-15)],
    [f(2.7557318844628753e-6), f(3.793571224297229e-14)],
    [f(2.4801587642286904e-5), f(-3.40699609366682e-13)],
    [f(1.9841270113829523e-4), f(-2.725596874933456e-12)],
    [f(1.3888889225199819e-3), f(-3.3631094437103215e-11)],
    [f(8.333333767950535e-3), f(-4.34617203337595e-10)],
    [f(4.16666679084301e-2), f(-1.2417634698280722e-9)],
    [f(1.666666716337204e-1), f(-4.967053879312289e-9)],
    [f(0.5), f(0)],
    [f(1.0), f(0)],
    [f(1.0), f(0)],
  ];
  let p = coeffs[0];
  for (let i = 1; i < coeffs.length; i++) p = dsAdd(dsMul(p, r), coeffs[i]);
  const scale = Math.pow(2, k);
  return f(p[0] * scale) + f(p[1] * scale);
}

/**
 * Pure-JS reference mirror of `XC_EVAL_R2SCAN_WGSL` (closed-shell RKS r2SCAN,
 * Furness et al. 2020) for unit-testing numerical parity in both FP64 and FP32.
 * Returns `{energy, vRho, vGScale, vKin}` matching `xc_eval_r2scan` outputs.
 */
export function evaluateR2scanPointReference(rhoIn, sigmaIn, tauIn, {fp32 = false} = {}) {
  const f = fp32 ? Math.fround : x => x;
  const rho = Math.max(f(rhoIn), 0);
  if (!(rho > 1e-14)) return {energy: 0, vRho: 0, vGScale: 0, vKin: 0};
  const sigma = Math.max(f(sigmaIn), 0);
  const tau = Math.max(f(tauIn), 0);

  const PI = f(Math.PI);
  const CX = f(0.75 * Math.cbrt(3 / Math.PI));
  const CK = f(0.3 * Math.pow(3 * Math.PI * Math.PI, 2 / 3));
  const K1 = f(0.065);
  const MU_GE = f(10 / 81);
  const H0X = f(1.174);
  const A1 = f(4.9479);
  const ETA = f(0.001);
  const DP2_4 = f(0.361 ** 4);
  const C1X = f(0.667), C2X = f(0.8), DX = f(1.24);
  const FX_POLY = [1, -0.667, -0.4445555, -0.663086601049, 1.45129704449, -0.887998041597, 0.234528941479, -0.023185843322].map(f);
  const CN_C2 = f(-0.12082102611960825);
  const P_DENOM = f(4 * Math.pow(3 * Math.PI * Math.PI, 2 / 3));
  const T2_NUM = f(Math.PI / (16 * Math.cbrt(3 * Math.PI * Math.PI)));
  const RS_C = f(Math.cbrt(3 / (4 * Math.PI)));
  const PW_A = f(0.0310907), PW_ALPHA1 = f(0.2137), PW_B1 = f(7.5957), PW_B2 = f(3.5876), PW_B3 = f(1.6382), PW_B4 = f(0.49294);
  const B1C = f(0.0285764), B2C = f(0.0889), B3C = f(0.125541), CHI_INF = f(0.12802585262625815);
  const GAMMA = f((1 - Math.LN2) / (Math.PI * Math.PI));
  const BETA_A = f(0.06672455060314922), BETA_B = f(0.1), BETA_C = f(0.1778);
  const C1C = f(0.64), C2C = f(1.5), DC = f(0.7);
  const FC_POLY = [1, -0.64, -0.4352, -1.535685604549, 3.061560252175, -1.915710236206, 0.516884468372, -0.051848879792].map(f);
  const K_DY = f(-0.8473594772512028);

  const expm1Pos = x => x < 1e-3 ? f(x * f(1 + f(x * f(0.5 + f(x * f(1 / 6 + f(x / 24))))))) : f(f(Math.exp(x)) - 1);
  const log1pPos = x => x < 1e-3 ? f(x * f(1 - f(x * f(0.5 - f(x * f(1 / 3 - f(x * 0.25))))))) : f(Math.log(f(1 + x)));
  const evalFAlpha = (a, c1, c2, d, poly) => {
    if (a <= 0) {
      const inv = f(1 / f(1 - a));
      const arg = f(f(-c1 * a) * inv);
      const e = arg > -80 ? f(Math.exp(arg)) : 0;
      return [e, f(e * f(-c1 * f(inv * inv)))];
    }
    if (a <= 2.5) {
      let v = poly[7], dv = 0;
      for (let i = 6; i >= 0; i--) {
        dv = f(f(dv * a) + v);
        v = f(f(v * a) + poly[i]);
      }
      return [v, dv];
    }
    const inv = f(1 / f(1 - a));
    const arg = f(c2 * inv);
    const e = arg > -80 ? f(Math.exp(arg)) : 0;
    const v = f(-d * e);
    return [v, f(v * f(c2 * f(inv * inv)))];
  };

  const rho13 = f(Math.pow(rho, 1 / 3));
  const rho23 = f(rho13 * rho13);
  const rho43 = f(rho23 * rho23);
  const rho53 = f(rho * rho23);

  const sScale = f(1 / f(f(Math.sqrt(P_DENOM)) * rho43));
  const sVal = Math.min(f(f(Math.sqrt(sigma)) * sScale), f(1e18));
  const p = f(sVal * sVal);
  const dpDsigma = f(sScale * sScale);
  const dpDrho = f(f(f(-(8 / 3)) * p) / rho);

  const tauW = f(sigma / f(8 * rho));
  const tauU = f(CK * rho53);
  const dAlpha = f(tauU + f(ETA * tauW));
  const alpha = f(f(tau - tauW) / dAlpha);
  const daDtau = f(1 / dAlpha);
  const daDsigma = f(-f(1 + f(ETA * alpha)) / f(f(8 * rho) * dAlpha));
  const daDrho = f(f(f(f(1 + f(ETA * alpha)) * tauW) - f(f(f(5 / 3) * alpha) * tauU)) / f(rho * dAlpha));

  const exU = f(f(-CX * rho) * rho13);
  const dexUDrho = f(f(f(-(4 / 3)) * CX) * rho13);
  let expP = f(0);
  let ep = f(0);
  let depDp = f(0);
  if (p < 1.2) {
    const p2Dp = f(f(p * p) / DP2_4);
    if (p2Dp < 80) {
      expP = f(Math.exp(-p2Dp));
      ep = f(p * expP);
      depDp = f(f(1 - f(2 * p2Dp)) * expP);
    }
  }
  const xVal = f(f(CN_C2 * ep) + f(MU_GE * p));
  const dxDp = f(f(CN_C2 * depDp) + MU_GE);
  const k1Px = f(K1 + xVal);
  const h1x = f(1 + f(K1 * f(1 - f(K1 / k1Px))));
  const dh1xDp = f(f(f(K1 * K1) / f(k1Px * k1Px)) * dxDp);

  let gxVal = f(1), dgxDp = f(0);
  if (sVal > 1e-12) {
    const p14 = f(Math.sqrt(sVal));
    const argG = f(-A1 / p14);
    if (argG > -80) {
      const eg = f(Math.exp(argG));
      gxVal = f(1 - eg);
      dgxDp = f(-eg * f(f(0.25 * A1) / f(p * p14)));
    }
  }
  const [fxA, dfxDa] = evalFAlpha(alpha, C1X, C2X, DX, FX_POLY);
  const hx = f(h1x + f(fxA * f(H0X - h1x)));
  const fxEnh = f(hx * gxVal);
  const dfxDp = f(f(f(f(1 - fxA) * dh1xDp) * gxVal) + f(hx * dgxDp));
  const dfxDaTot = f(f(dfxDa * f(H0X - h1x)) * gxVal);
  const ex = f(exU * fxEnh);
  const vxRho = f(f(dexUDrho * fxEnh) + f(exU * f(f(dfxDp * dpDrho) + f(dfxDaTot * daDrho))));
  const vxSigma = f(exU * f(f(dfxDp * dpDsigma) + f(dfxDaTot * daDsigma)));
  const vxTau = f(exU * f(dfxDaTot * daDtau));

  const rs = f(RS_C / rho13);
  const srs = f(Math.sqrt(rs));
  const drsDrho = f(-rs / f(3 * rho));
  const q0 = f(f(-2 * PW_A) * f(1 + f(PW_ALPHA1 * rs)));
  const dq0 = f(f(-2 * PW_A) * PW_ALPHA1);
  const q1 = f(f(2 * PW_A) * f(f(f(PW_B1 * srs) + f(PW_B2 * rs)) + f(f(f(PW_B3 * rs) * srs) + f(f(PW_B4 * rs) * rs))));
  const dq1 = f(f(2 * PW_A) * f(f(f(f(0.5 * PW_B1) / srs) + PW_B2) + f(f(f(1.5 * PW_B3) * srs) + f(f(2 * PW_B4) * rs))));
  const ddq1 = f(f(2 * PW_A) * f(f(f(-0.25 * PW_B1) / f(rs * srs)) + f(f(f(0.75 * PW_B3) / srs) + f(2 * PW_B4))));
  const l1 = log1pPos(f(1 / q1));
  const u1 = f(q1 * f(q1 + 1));
  const du1 = f(f(f(2 * q1) + 1) * dq1);
  const eLsda1 = f(q0 * l1);
  const deLsda1 = f(f(dq0 * l1) - f(f(q0 * dq1) / u1));
  const ddeLsda1 = f(f(f(f(q0 * dq1) * du1) - f(f(f(f(2 * dq0) * dq1) + f(q0 * ddq1)) * u1)) / f(u1 * u1));

  const d0 = f(1 + f(f(B2C * srs) + f(B3C * rs)));
  const dd0 = f(f(f(0.5 * B2C) / srs) + B3C);
  const ddd0 = f(f(-0.25 * B2C) / f(rs * srs));
  const eLsda0 = f(-B1C / d0);
  const deLsda0 = f(f(B1C * dd0) / f(d0 * d0));
  const ddeLsda0 = f(f(B1C * f(f(ddd0 * d0) - f(f(2 * dd0) * dd0))) / f(f(d0 * d0) * d0));

  const gInf = f(Math.pow(f(1 + f(f(4 * CHI_INF) * p)), -0.25));
  const gInf2 = f(gInf * gInf);
  const dgInfDp = f(f(f(-CHI_INF * gInf2) * gInf2) * gInf);
  const w0 = expm1Pos(f(-eLsda0 / B1C));
  const dw0 = f(f(-f(w0 + 1) * deLsda0) / B1C);
  const den0 = f(1 + f(w0 * f(1 - gInf)));
  const ec0 = f(eLsda0 + f(B1C * log1pPos(f(w0 * f(1 - gInf)))));
  const dec0Drs = f(deLsda0 + f(f(f(B1C * f(1 - gInf)) / den0) * dw0));
  const dec0Dp = f(-f(f(B1C * w0) / den0) * dgInfDp);

  const tScale = f(f(Math.sqrt(T2_NUM)) / f(rho * f(Math.sqrt(rho13))));
  const tVal = Math.min(f(f(Math.sqrt(sigma)) * tScale), f(1e18));
  const t2 = f(tVal * tVal);
  const dt2Dsigma = f(tScale * tScale);
  const dt2Drho = f(f(f(-(7 / 3)) * t2) / rho);

  let ec1 = eLsda1, dec1Drs = deLsda1, dec1Dp = f(0), dec1Dt2 = f(0);
  const x1 = f(-eLsda1 / GAMMA);
  if (x1 < 80 && x1 > 1e-7) {
    const w1 = expm1Pos(x1);
    const dw1 = f(f(-f(w1 + 1) * deLsda1) / GAMMA);
    const bDen = f(1 + f(BETA_C * rs));
    const beta = f(f(BETA_A * f(1 + f(BETA_B * rs))) / bDen);
    const dbeta = f(f(BETA_A * f(BETA_B - BETA_C)) / f(bDen * bDen));
    const y = f(f(beta * t2) / f(GAMMA * w1));
    const dyDt2 = f(beta / f(GAMMA * w1));
    const dyDrs = f(y * f(f(dbeta / beta) - f(dw1 / w1)));
    const de01 = f(eLsda0 - eLsda1);
    const dde01 = f(deLsda0 - deLsda1);
    const ddde01 = f(ddeLsda0 - ddeLsda1);
    const mRs = f(f(f(20 * rs) * dde01) - f(f(45 * ETA) * de01));
    const dmRs = f(f(f(20 * dde01) + f(f(20 * rs) * ddde01)) - f(f(45 * ETA) * dde01));
    const dyCorr = f(f(f(K_DY / w1) * mRs) * ep);
    const ddyDp = f(f(f(K_DY / w1) * mRs) * depDp);
    const ddyDrs = f(f(f(K_DY / w1) * f(dmRs - f(mRs * f(dw1 / w1)))) * ep);
    const ag = Math.max(f(1 + f(4 * f(y - dyCorr))), f(1e-30));
    const gC = f(Math.pow(ag, -0.25));
    const gC2 = f(gC * gC);
    const gC5 = f(f(gC2 * gC2) * gC);
    const den1 = f(1 + f(w1 * f(1 - gC)));
    ec1 = f(eLsda1 + f(GAMMA * log1pPos(f(w1 * f(1 - gC)))));
    dec1Drs = f(deLsda1 + f(f(GAMMA / den1) * f(f(dw1 * f(1 - gC)) + f(f(w1 * gC5) * f(dyDrs - ddyDrs)))));
    dec1Dp = f(f(GAMMA / den1) * f(f(-w1 * gC5) * ddyDp));
    dec1Dt2 = f(f(GAMMA / den1) * f(f(w1 * gC5) * dyDt2));
  }

  const [fcA, dfcDa] = evalFAlpha(alpha, C1C, C2C, DC, FC_POLY);
  const epsC = f(ec1 + f(fcA * f(ec0 - ec1)));
  const depsDrs = f(f(f(1 - fcA) * dec1Drs) + f(fcA * dec0Drs));
  const depsDp = f(f(f(1 - fcA) * dec1Dp) + f(fcA * dec0Dp));
  const depsDt2 = f(f(1 - fcA) * dec1Dt2);
  const depsDa = f(dfcDa * f(ec0 - ec1));

  const ec = f(rho * epsC);
  const vcRho = f(epsC + f(rho * f(f(f(depsDrs * drsDrho) + f(depsDp * dpDrho)) + f(f(depsDt2 * dt2Drho) + f(depsDa * daDrho)))));
  const vcSigma = f(rho * f(f(f(depsDp * dpDsigma) + f(depsDt2 * dt2Dsigma)) + f(depsDa * daDsigma)));
  const vcTau = f(rho * f(depsDa * daDtau));
  return {
    energy: f(ex + ec),
    vRho: f(vxRho + vcRho),
    vGScale: f(2 * f(vxSigma + vcSigma)),
    vKin: f(0.5 * f(vxTau + vcTau)),
  };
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
  xc_eval_r2scan: {code: XC_EVAL_R2SCAN_WGSL, entryPoint: "xc_eval_r2scan"},
  xc_reduce_scalars: {code: XC_REDUCE_SCALARS_WGSL, entryPoint: "xc_reduce_scalars"},
  // Dekker Double-Single (vec2<f32>) high-precision anchor kernels:
  ao_eval_tile_ds: {code: AO_EVAL_TILE_DS_WGSL, entryPoint: "ao_eval_tile_ds"},
  gemm_ds_32x32: {code: GEMM_DS_32X32_WGSL, entryPoint: "gemm_ds_32x32"},
  xc_features_density_ds: {code: XC_FEATURES_DENSITY_DS_WGSL, entryPoint: "xc_features_density_ds"},
  xc_features_tau_axis_ds: {code: XC_FEATURES_TAU_AXIS_DS_WGSL, entryPoint: "xc_features_tau_axis_ds"},
  xc_features_factor_ds: {code: XC_FEATURES_FACTOR_DS_WGSL, entryPoint: "xc_features_factor_ds"},
  xc_weight_gga_ds: {code: XC_WEIGHT_GGA_DS_WGSL, entryPoint: "xc_weight_gga_ds"},
  xc_weight_tau_ds: {code: XC_WEIGHT_TAU_DS_WGSL, entryPoint: "xc_weight_tau_ds"},
  xc_symmetrize_vxc_ds: {code: XC_SYMMETRIZE_VXC_DS_WGSL, entryPoint: "xc_symmetrize_vxc_ds"},
  // DFT XC analytic nuclear force kernels (order-2 AO jets + Knuth DS reductions):
  ao_eval_order2_tile: {code: AO_EVAL_ORDER2_TILE_WGSL, entryPoint: "ao_eval_order2_tile"},
  xc_force_point_sum: {code: XC_FORCE_POINT_SUM_WGSL, entryPoint: "xc_force_point_sum"},
  xc_force_ao_reduce: {code: XC_FORCE_AO_REDUCE_WGSL, entryPoint: "xc_force_ao_reduce"},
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
    rawAdapterMaxBuffer < 128 * 1024 * 1024;
  const isMobile = isMobileUa || isSmallBufferAdapter;
  if (isMobile) {
    const mobileMaxBuf =
      typeof rawAdapterMaxBuffer === "number" && Number.isFinite(rawAdapterMaxBuffer) && rawAdapterMaxBuffer > 0
        ? rawAdapterMaxBuffer
        : typeof deviceHandle?.limits?.maxBufferSize === "number" &&
            Number.isFinite(deviceHandle.limits.maxBufferSize) &&
            deviceHandle.limits.maxBufferSize > 0
          ? deviceHandle.limits.maxBufferSize
          : 256 * 1024 * 1024;
    // WebGPU RI-J shards B[nPairs, naux] into slabs <= singleBufLimit (e.g. 128 MiB
    // on iOS Safari WebKit), so total RI-J VRAM across slabs can safely use up to
    // 256 MiB on >=128 MiB mobile devices (fitting 33-atom Ibuprofen's 204 MiB B
    // matrix in 2 slabs) while clamping strictly on smaller adapters.
    const mobileRijBudget =
      mobileMaxBuf >= 128 * 1024 * 1024
        ? Math.min(320 * 1024 * 1024, Math.max(256 * 1024 * 1024, Math.floor(mobileMaxBuf * 0.5)))
        : Math.floor(mobileMaxBuf * 0.5);
    return Object.freeze({
      isMobile: true,
      isIntegrated: false,
      preferCpuDsFallback: true,
      minWorkScore: 500_000,
      tilePoints: 2048,
      dsTilePoints: 512,
      maxVramCacheBytes: Math.min(160 * 1024 * 1024, Math.floor(mobileMaxBuf * 0.4)),
      maxMemoryBytes: Math.min(320 * 1024 * 1024, Math.floor(mobileMaxBuf * 0.65)),
      maxRijVramBytes: mobileRijBudget,
      maxTilesPerSubmit: 8,
      dsMaxTilesPerSubmit: 2,
      sharedBufferBytes: 8 * 1024 * 1024,
    });
  }
  const info = deviceHandle?.info ?? {};
  const vendor = String(info.vendor ?? "");
  const desc = [info.description, info.device, info.architecture].filter(Boolean).join(" ");
  const isIntelDiscrete = /\b(?:arc(?:\(tm\))?\s*[ab]\d{3}\b|arc(?:\(tm\))?\s*pro\b|data\s*center|flex\b|max\b)/i.test(desc);
  const isIntelIntegrated =
    (/intel/i.test(vendor) || /\bintel\b|\barc(?:\(tm\))?\s*\d{3}[tv]\b|\biris\b|\buhd\b/i.test(desc)) &&
    !isIntelDiscrete;
  const isAmdIntegrated =
    /amd/i.test(vendor) &&
    /\bradeon(?:\(tm\))?\s*graphics\b|\b\d{3}m\b|\bvega\b/i.test(desc) &&
    !/\brx\s*\d{3,4}\b/i.test(desc);
  const isAppleDesktop = /apple/i.test(vendor) || /\bapple\b/i.test(desc);
  const isIntegrated = isIntelIntegrated || isAmdIntegrated || isAppleDesktop;
  const maxBuf =
    typeof rawAdapterMaxBuffer === "number" && Number.isFinite(rawAdapterMaxBuffer) && rawAdapterMaxBuffer > 0
      ? rawAdapterMaxBuffer
      : 512 * 1024 * 1024;
  if (isIntegrated) {
    // Integrated laptop/desktop GPUs (Apple Silicon M1-M4, Intel Arc 140T / Iris,
    // AMD 780M/890M): Pure FP32 XC & sharded FP32-ortho RI-J are fast, while
    // 120-inst/FMA emulated Dekker DS GEMMs can stall on shared queues; gate DS
    // dynamically on `calibrateDsThroughput()` and rely on CPU FP64 anchors +
    // pure-FP32 GPU Delta-XC + sharded FP32-ortho GPU RI-J when DS is disabled.
    const integratedRijBudget =
      maxBuf >= 128 * 1024 * 1024
        ? Math.min(384 * 1024 * 1024, Math.max(256 * 1024 * 1024, Math.floor(maxBuf * 0.25)))
        : Math.floor(maxBuf * 0.5);
    return Object.freeze({
      isMobile: false,
      isIntegrated: true,
      preferCpuDsFallback: true,
      minWorkScore: 500_000,
      tilePoints: 2048,
      dsTilePoints: 512,
      maxVramCacheBytes: 192 * 1024 * 1024,
      maxMemoryBytes: 384 * 1024 * 1024,
      maxRijVramBytes: integratedRijBudget,
      maxTilesPerSubmit: 6,
      dsMaxTilesPerSubmit: 2,
      sharedBufferBytes: 16 * 1024 * 1024,
    });
  }
  return Object.freeze({
    isMobile: false,
    isIntegrated: false,
    preferCpuDsFallback: false,
    minWorkScore: 150_000,
    tilePoints: 2048,
    dsTilePoints: 2048,
    maxVramCacheBytes: 192 * 1024 * 1024,
    maxMemoryBytes: 384 * 1024 * 1024,
    maxRijVramBytes: Math.min(512 * 1024 * 1024, Math.floor(maxBuf * 0.5)),
    maxTilesPerSubmit: 0,
    dsMaxTilesPerSubmit: 0,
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
 *   - `evaluateHybridPassA(...)` + `evaluateHybridPassB(...)` (FP32 proposal & Delta-FP32 polish!)
 *   - `evaluateHybridDsPassA(...)` + `evaluateHybridDsPassB(...)` (Dekker DS ~48-bit anchor!)
 */
export class WebGpuResidentXcEngine {
  constructor(deviceHandle, {
    tilePoints = 2048,
    dsTilePoints = 1024,
    maxVramCacheBytes = 192 * 1024 * 1024,
    maxMemoryBytes = 384 * 1024 * 1024,
    maxTilesPerSubmit = 0,
    dsMaxTilesPerSubmit = 0,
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
    this.defaultDsTilePoints = dsTilePoints;
    this.maxTilesPerSubmit = Number.isInteger(maxTilesPerSubmit) && maxTilesPerSubmit > 0 ? maxTilesPerSubmit : 0;
    this.dsMaxTilesPerSubmit = Number.isInteger(dsMaxTilesPerSubmit) && dsMaxTilesPerSubmit > 0 ? dsMaxTilesPerSubmit : 0;
    this.pipelines = new Map();
    this.geometry = null;
    this.scratch = null;
    this.dsState = null;
    this.statsCounters = {
      aoDispatches: 0,
      gemmDispatches: 0,
      submits: 0,
      iterations: 0,
      dsAnchors: 0,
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
    if (this.dsState) {
      for (const buf of Object.values(this.dsState.buffers)) buf?.destroy?.();
      this.dsState = null;
    }
  }

  _writeSymParams(buf, nao, addKin, scaleGga = 1.0, scaleTau = 1.0) {
    const raw = new ArrayBuffer(16);
    const u32 = new Uint32Array(raw, 0, 2);
    const f32 = new Float32Array(raw, 8, 2);
    u32[0] = nao;
    u32[1] = addKin ? 1 : 0;
    f32[0] = scaleGga;
    f32[1] = scaleTau;
    this.device.queue.writeBuffer(buf, 0, raw);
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
      pointsF64: points instanceof Float64Array ? points.slice(0, 3 * npts) : null,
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
   * Mode 1: True 1-Round-Trip In-GPU LDA (PW92), GGA (PBE), or mGGA (r2SCAN) XC evaluation.
   *
   * Uploads ONLY D (or low-rank B_occ), runs ALL tiles (AO eval + features +
   * in-GPU LDA/PBE/r2SCAN + potential contraction + symmetrization + E_xc reduction)
   * inside ONE device.queue.submit() (or bounded mobile batches), and reads back
   * ONLY V_xc + [E_xc, electrons].
   */
  async evaluateInGpuLdaPbe(density, {isPbe = true, functionalId = null, factorB = null, nocc = 0} = {}) {
    this._checkActive();
    const t0 = performance.now();
    const g = this.geometry;
    const b = this.scratch.buffers;
    const useFactor = Boolean(factorB && nocc > 0);
    const effFuncId =
      functionalId !== null && functionalId !== undefined
        ? Number(functionalId)
        : isPbe
          ? XC_FUNCTIONAL.PBE
          : XC_FUNCTIONAL.LDA;
    const isR2scan = effFuncId === XC_FUNCTIONAL.R2SCAN;
    const effIsPbe = effFuncId === XC_FUNCTIONAL.PBE;
    const needGrad = (effIsPbe || isR2scan) && g.needGrad;
    const needTau = isR2scan && g.needGrad;

    if (useFactor) {
      this._ensureFactorBuffers(nocc);
      const f32 = factorB instanceof Float32Array ? factorB : Float32Array.from(factorB);
      this.device.queue.writeBuffer(b.factorBuf, 0, f32);
    } else {
      const d32 = density instanceof Float32Array ? density : Float32Array.from(density);
      this.device.queue.writeBuffer(b.densityBuf, 0, d32);
    }

    this.device.queue.writeBuffer(b.reduceParamBuf, 0, new Uint32Array([g.npts, 0, 0, 0]));
    this._writeSymParams(b.symParamBuf, g.nao, needTau, 1.0, 1.0);

    const tempUniforms = [];
    try {
      let encoder = this.device.createCommandEncoder({label: isR2scan ? "xc-1rt-r2scan" : "xc-1rt-lda-pbe"});

      const featDensPipe = this._getPipeline("xc_features_density");
      const featTauPipe = needTau && !useFactor ? this._getPipeline("xc_features_tau_axis") : null;
      const featFactPipe = this._getPipeline("xc_features_factor");
      const pointXcPipe = this._getPipeline(isR2scan ? "xc_eval_r2scan" : "xc_eval_lda_pbe");
      const weightGgaPipe = this._getPipeline("xc_weight_gga");
      const weightTauPipe = needTau ? this._getPipeline("xc_weight_tau") : null;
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
          const fU = this._makeUniformBuffer(
            new Uint32Array([off, cnt, nocc, (needGrad ? 1 : 0) | (needTau ? 2 : 0)]),
            "xc-ff-u",
          );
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

          if (needTau) {
            for (let jetK = 1; jetK <= 3; jetK++) {
              const jetElemOff = jetK * g.jetStride + aoElemOff;
              this._encodeGemm(encoder, b.aoJetsBuf, b.densityBuf, b.workBuf, cnt, g.nao, g.nao, {offsetA: jetElemOff}, tempUniforms);
              const tU = this._makeUniformBuffer(new Uint32Array([off, cnt, g.nao, jetElemOff]), "xc-tau-u");
              tempUniforms.push(tU);
              const tBg = this.device.createBindGroup({
                layout: featTauPipe.getBindGroupLayout(0),
                entries: [
                  {binding: 0, resource: {buffer: tU}},
                  {binding: 1, resource: {buffer: b.aoJetsBuf}},
                  {binding: 2, resource: {buffer: b.workBuf}},
                  {binding: 3, resource: {buffer: b.featuresBuf}},
                ],
              });
              const tPass = encoder.beginComputePass();
              tPass.setPipeline(featTauPipe);
              tPass.setBindGroup(0, tBg);
              tPass.dispatchWorkgroups(Math.ceil(cnt / 64), 1, 1);
              tPass.end();
            }
          }
        }

        // Inline point LDA/PBE/r2SCAN evaluation on this tile so Phi/dPhi stay live in VRAM!
        const pU = this._makeUniformBuffer(new Uint32Array([off, cnt, effIsPbe ? 1 : 0, 0]), "xc-pt-u");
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

        if (needTau) {
          for (let jetK = 1; jetK <= 3; jetK++) {
            const jetElemOff = jetK * g.jetStride + aoElemOff;
            const wtU = this._makeUniformBuffer(new Uint32Array([off, cnt, g.nao, jetElemOff]), "xc-wt-u");
            tempUniforms.push(wtU);
            const wtBg = this.device.createBindGroup({
              layout: weightTauPipe.getBindGroupLayout(0),
              entries: [
                {binding: 0, resource: {buffer: wtU}},
                {binding: 1, resource: {buffer: b.aoJetsBuf}},
                {binding: 2, resource: {buffer: b.xcWeightsBuf}},
                {binding: 3, resource: {buffer: b.workBuf}},
              ],
            });
            const wtPass = encoder.beginComputePass();
            wtPass.setPipeline(weightTauPipe);
            wtPass.setBindGroup(0, wtBg);
            wtPass.dispatchWorkgroups(Math.ceil(g.nao / 16), Math.ceil(cnt / 16), 1);
            wtPass.end();

            this._encodeGemm(
              encoder,
              b.aoJetsBuf,
              b.workBuf,
              b.matKinBuf,
              g.nao,
              g.nao,
              cnt,
              {transA: true, offsetA: jetElemOff, beta: tileIdx === 0 && jetK === 1 ? 0 : 1},
              tempUniforms,
            );
          }
        }
        tileIdx++;
        tilesInBatch++;
        // iOS Metal GPU watchdog guard: flush bounded batches on mobile devices.
        if (this.maxTilesPerSubmit > 0 && tilesInBatch >= this.maxTilesPerSubmit && off + cnt < g.npts) {
          this.device.queue.submit([encoder.finish()]);
          this.statsCounters.submits++;
          encoder = this.device.createCommandEncoder({label: isR2scan ? "xc-1rt-r2scan" : "xc-1rt-lda-pbe"});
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
        mode: isR2scan ? "gpu-1rt-r2scan" : "gpu-1rt-lda-pbe",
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
  async evaluateHybridPassB(xcWeightsF32, {needGrad = true, needTau = false, scaleGga = 1.0, scaleTau = 1.0} = {}) {
    this._checkActive();
    const tPassB0 = performance.now();
    const g = this.geometry;
    const b = this.scratch.buffers;
    const effGrad = needGrad && g.needGrad;

    const w32 = xcWeightsF32 instanceof Float32Array ? xcWeightsF32 : Float32Array.from(xcWeightsF32);
    this.device.queue.writeBuffer(b.xcWeightsBuf, 0, w32);
    this._writeSymParams(b.symParamBuf, g.nao, needTau && effGrad, scaleGga, scaleTau);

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

  /**
   * Lazily allocate compact streaming Dekker Double-Single (vec2<f32>) GPU
   * buffers for the prepared geometry. Always streams compact dsTilePoints
   * (512 on mobile/iOS, 1024 on desktop) so VRAM stays bounded well under
   * iOS Safari's 48 MiB budget even on 56-atom C18H38.
   */
  _ensureDsResources() {
    this._checkActive();
    if (this.dsState) return this.dsState;
    const g = this.geometry;
    if (!g) throw new Error("prepareGeometry() must be called before Dekker DS XC evaluation.");
    if (!g.pointsF64) {
      throw new Error("Dekker DS XC requires exact FP64 grid points from prepareGeometry().");
    }
    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const storageIn = u.STORAGE | u.COPY_DST;
    const storageRw = u.STORAGE | u.COPY_DST | u.COPY_SRC;

    const packedDs = packXcBasisDsForGpu(g.basisJson);
    const gridPointsDsF32 = packXcGridPointsDsForGpu(g.pointsF64, g.npts);
    const centersDsBuf = this._uploadBuffer(packedDs.centersDsF32, storageIn, "xc-centers-ds");
    const primsDsBuf = this._uploadBuffer(packedDs.primitivesDsF32, storageIn, "xc-primitives-ds");
    const aosDsBuf = this._uploadBuffer(packedDs.aosDsRaw, storageIn, "xc-aos-ds");
    const gridPointsDsBuf = this._uploadBuffer(gridPointsDsF32, storageIn, "xc-grid-points-ds");

    // Stream compact tiles in DS mode to stay well inside mobile & binding caps.
    const dsTile = Math.min(g.npts, Math.max(64, this.defaultDsTilePoints));
    const jetCount = g.needGrad ? 4 : 1;
    const jetStride = dsTile * g.nao;
    const aoJetsDsBytes = Math.max(8, jetStride * jetCount * 8);
    const workDsBytes = Math.max(8, dsTile * g.nao * 8);
    const nao2DsBytes = Math.max(8, g.nao * g.nao * 8);
    const featDsBytes = Math.max(8, g.npts * 5 * 8);

    const aoJetsDsBuf = this._createBuffer(aoJetsDsBytes, storageRw, "xc-ao-jets-ds");
    const workDsBuf = this._createBuffer(workDsBytes, storageRw, "xc-tile-work-ds");
    const densityDsBuf = this._createBuffer(nao2DsBytes, storageIn, "xc-density-ds");
    const matMDsBuf = this._createBuffer(nao2DsBytes, storageRw, "xc-mat-m-ds");
    const matKinDsBuf = this._createBuffer(nao2DsBytes, storageRw, "xc-mat-kin-ds");
    const vxcDsBuf = this._createBuffer(nao2DsBytes, storageRw, "xc-vxc-ds");
    const vxcDsReadback = this._createBuffer(nao2DsBytes, u.MAP_READ | u.COPY_DST, "xc-vxc-ds-readback");
    const featuresDsBuf = this._createBuffer(featDsBytes, storageRw, "xc-features-ds");
    const featuresDsReadback = this._createBuffer(featDsBytes, u.MAP_READ | u.COPY_DST, "xc-features-ds-readback");
    const xcWeightsDsBuf = this._createBuffer(featDsBytes, storageIn, "xc-weights-ds");
    const symDsParamBuf = this._createBuffer(16, u.UNIFORM | u.COPY_DST, "xc-sym-ds-params");

    this.dsState = {
      tilePoints: dsTile,
      jetStride,
      factorCapacity: 0,
      vramBytes: aoJetsDsBytes + workDsBytes + 4 * nao2DsBytes + 2 * featDsBytes + gridPointsDsF32.byteLength,
      buffers: {
        centersDsBuf,
        primsDsBuf,
        aosDsBuf,
        gridPointsDsBuf,
        aoJetsDsBuf,
        workDsBuf,
        densityDsBuf,
        matMDsBuf,
        matKinDsBuf,
        vxcDsBuf,
        vxcDsReadback,
        featuresDsBuf,
        featuresDsReadback,
        xcWeightsDsBuf,
        symDsParamBuf,
        factorDsBuf: null,
        m0DsBuf: null,
        mxDsBuf: null,
        myDsBuf: null,
        mzDsBuf: null,
      },
    };
    return this.dsState;
  }

  _ensureDsFactorBuffers(nocc) {
    const ds = this._ensureDsResources();
    if (ds.factorCapacity >= nocc && ds.buffers.factorDsBuf) return;
    const {nao} = this.geometry;
    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const b = ds.buffers;
    b.factorDsBuf?.destroy?.();
    b.m0DsBuf?.destroy?.();
    b.mxDsBuf?.destroy?.();
    b.myDsBuf?.destroy?.();
    b.mzDsBuf?.destroy?.();
    b.factorDsBuf = this._createBuffer(nao * nocc * 8, u.STORAGE | u.COPY_DST, "xc-factor-b-ds");
    const mBytes = ds.tilePoints * nocc * 8;
    b.m0DsBuf = this._createBuffer(mBytes, u.STORAGE | u.COPY_DST | u.COPY_SRC, "xc-m0-ds");
    b.mxDsBuf = this._createBuffer(mBytes, u.STORAGE | u.COPY_DST | u.COPY_SRC, "xc-mx-ds");
    b.myDsBuf = this._createBuffer(mBytes, u.STORAGE | u.COPY_DST | u.COPY_SRC, "xc-my-ds");
    b.mzDsBuf = this._createBuffer(mBytes, u.STORAGE | u.COPY_DST | u.COPY_SRC, "xc-mz-ds");
    ds.factorCapacity = nocc;
  }

  _encodeAoEvalTileDs(encoder, pointOffset, tileCount, outRowOffset, tempUniforms) {
    const g = this.geometry;
    const ds = this.dsState;
    const b = ds.buffers;
    const uBuf = this._makeUniformBuffer(
      new Uint32Array([pointOffset, tileCount, g.nao, g.nshell, g.needGrad ? 1 : 0, outRowOffset, ds.jetStride, 0]),
      "xc-ao-ds-u",
    );
    tempUniforms.push(uBuf);
    const pipe = this._getPipeline("ao_eval_tile_ds");
    const bg = this.device.createBindGroup({
      layout: pipe.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: uBuf}},
        {binding: 1, resource: {buffer: b.gridPointsDsBuf}},
        {binding: 2, resource: {buffer: b.centersDsBuf}},
        {binding: 3, resource: {buffer: b.primsDsBuf}},
        {binding: 4, resource: {buffer: g.buffers.shellsBuf}},
        {binding: 5, resource: {buffer: b.aosDsBuf}},
        {binding: 6, resource: {buffer: b.aoJetsDsBuf}},
      ],
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(tileCount / XC_AO_WORKGROUP_SIZE), g.nshell, 1);
    pass.end();
    this.statsCounters.aoDispatches++;
  }

  _encodeGemmDs(encoder, bufA, bufB, bufC, m, n, k, {transA = false, transB = false, offsetA = 0, offsetB = 0, betaAdd = false}, tempUniforms) {
    const uBuf = this._makeUniformBuffer(
      new Uint32Array([m, n, k, (transA ? 1 : 0) | (transB ? 2 : 0), offsetA, offsetB, betaAdd ? 1 : 0, 0]),
      "xc-gemm-ds-u",
    );
    tempUniforms.push(uBuf);
    const pipe = this._getPipeline("gemm_ds_32x32");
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
    pass.dispatchWorkgroups(Math.ceil(n / 32), Math.ceil(m / 32), 1);
    pass.end();
    this.statsCounters.gemmDispatches++;
  }

  /**
   * Measure real-hardware Dekker Double-Single (vec2<f32>) GEMM throughput via a
   * compact 192x192x128 calibration dispatch (~9.44M DS FMAs). Integrated GPUs
   * whose emulated DS throughput trails multi-core native FP64 CPU SIMD128 use
   * fast FP32 GPU proposal + CPU-MT FP64 closure instead of stalling on DS shaders.
   */
  async calibrateDsThroughput({m = 192, n = 192, k = 128} = {}) {
    this._checkActive();
    if (typeof this.device.queue?.onSubmittedWorkDone !== "function") {
      return {supported: false, elapsedMs: 0, gflops: 0};
    }
    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const storageRw = u.STORAGE | u.COPY_DST;
    const bufA = this._createBuffer(m * k * 8, storageRw, "xc-ds-cal-a");
    const bufB = this._createBuffer(k * n * 8, storageRw, "xc-ds-cal-b");
    const bufC = this._createBuffer(m * n * 8, storageRw, "xc-ds-cal-c");
    const tempUniforms = [];
    try {
      // Warmup dispatch compiles pipeline & ramps GPU clock.
      let enc = this.device.createCommandEncoder({label: "xc-ds-cal-warmup"});
      this._encodeGemmDs(enc, bufA, bufB, bufC, m, n, k, {}, tempUniforms);
      this.device.queue.submit([enc.finish()]);
      await this.device.queue.onSubmittedWorkDone();

      const t0 = performance.now();
      enc = this.device.createCommandEncoder({label: "xc-ds-cal-bench"});
      this._encodeGemmDs(enc, bufA, bufB, bufC, m, n, k, {}, tempUniforms);
      this.device.queue.submit([enc.finish()]);
      await this.device.queue.onSubmittedWorkDone();
      const elapsedMs = Math.max(0.05, performance.now() - t0);
      const flops = 2 * m * n * k;
      const gflops = flops / (elapsedMs * 1e6);
      return {supported: true, elapsedMs, gflops};
    } finally {
      for (const ub of tempUniforms) ub?.destroy?.();
      bufA?.destroy?.();
      bufB?.destroy?.();
      bufC?.destroy?.();
    }
  }

  /**
   * Diagnostic / parity verification helper: evaluate Dekker DS GPU AO values &
   * gradients on [pointOffset, pointOffset + count) and read back as Float64Array.
   */
  async evaluateAoSliceDsForVerification(pointOffset, count) {
    const ds = this._ensureDsResources();
    const g = this.geometry;
    const b = ds.buffers;
    if (count > ds.tilePoints) throw new RangeError(`DS verification slice ${count} exceeds dsTilePoints ${ds.tilePoints}`);

    const tempUniforms = [];
    const bytes = count * g.nao * 8;
    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const rPhi = this._createBuffer(bytes, u.MAP_READ | u.COPY_DST, "verify-phi-ds");
    const rDx = g.needGrad ? this._createBuffer(bytes, u.MAP_READ | u.COPY_DST, "verify-dx-ds") : null;
    const rDy = g.needGrad ? this._createBuffer(bytes, u.MAP_READ | u.COPY_DST, "verify-dy-ds") : null;
    const rDz = g.needGrad ? this._createBuffer(bytes, u.MAP_READ | u.COPY_DST, "verify-dz-ds") : null;
    try {
      const encoder = this.device.createCommandEncoder({label: "xc-ao-ds-verify"});
      this._encodeAoEvalTileDs(encoder, pointOffset, count, 0, tempUniforms);
      const jetStrideBytes = ds.jetStride * 8;
      encoder.copyBufferToBuffer(b.aoJetsDsBuf, 0, rPhi, 0, bytes);
      if (g.needGrad) {
        encoder.copyBufferToBuffer(b.aoJetsDsBuf, jetStrideBytes, rDx, 0, bytes);
        encoder.copyBufferToBuffer(b.aoJetsDsBuf, 2 * jetStrideBytes, rDy, 0, bytes);
        encoder.copyBufferToBuffer(b.aoJetsDsBuf, 3 * jetStrideBytes, rDz, 0, bytes);
      }
      this.device.queue.submit([encoder.finish()]);
      this.statsCounters.submits++;

      const phi = joinDsToFloat64Array(await this._readbackF32(rPhi, bytes), count * g.nao);
      const dphiX = g.needGrad ? joinDsToFloat64Array(await this._readbackF32(rDx, bytes), count * g.nao) : null;
      const dphiY = g.needGrad ? joinDsToFloat64Array(await this._readbackF32(rDy, bytes), count * g.nao) : null;
      const dphiZ = g.needGrad ? joinDsToFloat64Array(await this._readbackF32(rDz, bytes), count * g.nao) : null;
      return {phi, dphiX, dphiY, dphiZ};
    } finally {
      for (const buf of tempUniforms) buf.destroy?.();
      rPhi.destroy?.();
      rDx?.destroy?.();
      rDy?.destroy?.();
      rDz?.destroy?.();
    }
  }

  /**
   * Dekker Double-Single (~48-bit) Pass A: GPU-resident DS AO + DS GEMM ->
   * exact-precision point features [5 * npts] as Float64Array.
   */
  async evaluateHybridDsPassA(densityF64, {needGrad = true, needTau = false, factorBF64 = null, nocc = 0} = {}) {
    const ds = this._ensureDsResources();
    const tPassA0 = performance.now();
    const g = this.geometry;
    const b = ds.buffers;
    const useFactor = Boolean(factorBF64 && nocc > 0);
    const effGrad = needGrad && g.needGrad;

    if (useFactor) {
      this._ensureDsFactorBuffers(nocc);
      this.device.queue.writeBuffer(b.factorDsBuf, 0, splitFloat64ArrayToDs(factorBF64, g.nao * nocc));
    } else {
      this.device.queue.writeBuffer(b.densityDsBuf, 0, splitFloat64ArrayToDs(densityF64, g.nao * g.nao));
    }

    const tempA = [];
    try {
      let encA = this.device.createCommandEncoder({label: "xc-ds-pass-a"});
      const featDensPipe = this._getPipeline("xc_features_density_ds");
      const featTauPipe = this._getPipeline("xc_features_tau_axis_ds");
      const featFactPipe = this._getPipeline("xc_features_factor_ds");

      let tilesInBatch = 0;
      for (let off = 0; off < g.npts; off += ds.tilePoints) {
        const cnt = Math.min(ds.tilePoints, g.npts - off);
        this._encodeAoEvalTileDs(encA, off, cnt, 0, tempA);

        if (useFactor) {
          this._encodeGemmDs(encA, b.aoJetsDsBuf, b.factorDsBuf, b.m0DsBuf, cnt, nocc, g.nao, {offsetA: 0}, tempA);
          if (effGrad) {
            this._encodeGemmDs(encA, b.aoJetsDsBuf, b.factorDsBuf, b.mxDsBuf, cnt, nocc, g.nao, {offsetA: ds.jetStride}, tempA);
            this._encodeGemmDs(encA, b.aoJetsDsBuf, b.factorDsBuf, b.myDsBuf, cnt, nocc, g.nao, {offsetA: 2 * ds.jetStride}, tempA);
            this._encodeGemmDs(encA, b.aoJetsDsBuf, b.factorDsBuf, b.mzDsBuf, cnt, nocc, g.nao, {offsetA: 3 * ds.jetStride}, tempA);
          }
          const fU = this._makeUniformBuffer(
            new Uint32Array([off, cnt, nocc, (effGrad ? 1 : 0) | (needTau ? 2 : 0), 0, 0, 0, 0]),
            "xc-ff-ds-u",
          );
          tempA.push(fU);
          const fBg = this.device.createBindGroup({
            layout: featFactPipe.getBindGroupLayout(0),
            entries: [
              {binding: 0, resource: {buffer: fU}},
              {binding: 1, resource: {buffer: b.m0DsBuf}},
              {binding: 2, resource: {buffer: b.mxDsBuf}},
              {binding: 3, resource: {buffer: b.myDsBuf}},
              {binding: 4, resource: {buffer: b.mzDsBuf}},
              {binding: 5, resource: {buffer: b.featuresDsBuf}},
            ],
          });
          const fPass = encA.beginComputePass();
          fPass.setPipeline(featFactPipe);
          fPass.setBindGroup(0, fBg);
          fPass.dispatchWorkgroups(Math.ceil(cnt / 64), 1, 1);
          fPass.end();
        } else {
          this._encodeGemmDs(encA, b.aoJetsDsBuf, b.densityDsBuf, b.workDsBuf, cnt, g.nao, g.nao, {offsetA: 0}, tempA);
          const fU = this._makeUniformBuffer(
            new Uint32Array([off, cnt, g.nao, effGrad ? 1 : 0, 0, ds.jetStride, 0, 0]),
            "xc-fd-ds-u",
          );
          tempA.push(fU);
          const fBg = this.device.createBindGroup({
            layout: featDensPipe.getBindGroupLayout(0),
            entries: [
              {binding: 0, resource: {buffer: fU}},
              {binding: 1, resource: {buffer: b.aoJetsDsBuf}},
              {binding: 2, resource: {buffer: b.workDsBuf}},
              {binding: 3, resource: {buffer: b.featuresDsBuf}},
            ],
          });
          const fPass = encA.beginComputePass();
          fPass.setPipeline(featDensPipe);
          fPass.setBindGroup(0, fBg);
          fPass.dispatchWorkgroups(Math.ceil(cnt / 64), 1, 1);
          fPass.end();

          if (needTau && effGrad) {
            for (let jetK = 1; jetK <= 3; jetK++) {
              const jetElemOff = jetK * ds.jetStride;
              this._encodeGemmDs(encA, b.aoJetsDsBuf, b.densityDsBuf, b.workDsBuf, cnt, g.nao, g.nao, {offsetA: jetElemOff}, tempA);
              const tU = this._makeUniformBuffer(new Uint32Array([off, cnt, g.nao, jetElemOff, 0, 0, 0, 0]), "xc-tau-ds-u");
              tempA.push(tU);
              const tBg = this.device.createBindGroup({
                layout: featTauPipe.getBindGroupLayout(0),
                entries: [
                  {binding: 0, resource: {buffer: tU}},
                  {binding: 1, resource: {buffer: b.aoJetsDsBuf}},
                  {binding: 2, resource: {buffer: b.workDsBuf}},
                  {binding: 3, resource: {buffer: b.featuresDsBuf}},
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
        if (this.dsMaxTilesPerSubmit > 0 && tilesInBatch >= this.dsMaxTilesPerSubmit && off + cnt < g.npts) {
          this.device.queue.submit([encA.finish()]);
          this.statsCounters.submits++;
          encA = this.device.createCommandEncoder({label: "xc-ds-pass-a"});
          tilesInBatch = 0;
        }
      }

      const featDsBytes = g.npts * 5 * 8;
      encA.copyBufferToBuffer(b.featuresDsBuf, 0, b.featuresDsReadback, 0, featDsBytes);
      this.device.queue.submit([encA.finish()]);
      this.statsCounters.submits++;

      const featuresDsF32 = await this._readbackF32(b.featuresDsReadback, featDsBytes);
      return {
        featuresF64: joinDsToFloat64Array(featuresDsF32, g.npts * 5),
        passAMs: performance.now() - tPassA0,
        mode: useFactor ? "gpu-ds-anchor-factor" : "gpu-ds-anchor-density",
      };
    } finally {
      for (const buf of tempA) buf.destroy?.();
    }
  }

  /**
   * Dekker Double-Single (~48-bit) Pass B: Upload exact FP64 XC weights [5 * npts]
   * split into DS -> GPU DS AO + DS GEMM contracts V_xc -> read back Float64Array.
   */
  async evaluateHybridDsPassB(xcWeightsF64, {needGrad = true, needTau = false} = {}) {
    const ds = this._ensureDsResources();
    const tPassB0 = performance.now();
    const g = this.geometry;
    const b = ds.buffers;
    const effGrad = needGrad && g.needGrad;

    this.device.queue.writeBuffer(b.xcWeightsDsBuf, 0, splitFloat64ArrayToDs(xcWeightsF64, g.npts * 5));
    this.device.queue.writeBuffer(b.symDsParamBuf, 0, new Uint32Array([g.nao, needTau && effGrad ? 1 : 0, 0, 0]));

    const tempB = [];
    try {
      let encB = this.device.createCommandEncoder({label: "xc-ds-pass-b"});
      const weightGgaPipe = this._getPipeline("xc_weight_gga_ds");
      const weightTauPipe = this._getPipeline("xc_weight_tau_ds");
      const symPipe = this._getPipeline("xc_symmetrize_vxc_ds");

      let tileIdx = 0;
      let tilesInBatch = 0;
      for (let off = 0; off < g.npts; off += ds.tilePoints) {
        const cnt = Math.min(ds.tilePoints, g.npts - off);
        this._encodeAoEvalTileDs(encB, off, cnt, 0, tempB);

        const wU = this._makeUniformBuffer(
          new Uint32Array([off, cnt, g.nao, effGrad ? 1 : 0, 0, ds.jetStride, 0, 0]),
          "xc-wg-ds-u",
        );
        tempB.push(wU);
        const wBg = this.device.createBindGroup({
          layout: weightGgaPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: wU}},
            {binding: 1, resource: {buffer: b.aoJetsDsBuf}},
            {binding: 2, resource: {buffer: b.xcWeightsDsBuf}},
            {binding: 3, resource: {buffer: b.workDsBuf}},
          ],
        });
        const wPass = encB.beginComputePass();
        wPass.setPipeline(weightGgaPipe);
        wPass.setBindGroup(0, wBg);
        wPass.dispatchWorkgroups(Math.ceil(g.nao / 16), Math.ceil(cnt / 16), 1);
        wPass.end();

        this._encodeGemmDs(
          encB,
          b.aoJetsDsBuf,
          b.workDsBuf,
          b.matMDsBuf,
          g.nao,
          g.nao,
          cnt,
          {transA: true, offsetA: 0, betaAdd: tileIdx !== 0},
          tempB,
        );

        if (needTau && effGrad) {
          for (let jetK = 1; jetK <= 3; jetK++) {
            const jetElemOff = jetK * ds.jetStride;
            const wtU = this._makeUniformBuffer(new Uint32Array([off, cnt, g.nao, jetElemOff, 0, 0, 0, 0]), "xc-wt-ds-u");
            tempB.push(wtU);
            const wtBg = this.device.createBindGroup({
              layout: weightTauPipe.getBindGroupLayout(0),
              entries: [
                {binding: 0, resource: {buffer: wtU}},
                {binding: 1, resource: {buffer: b.aoJetsDsBuf}},
                {binding: 2, resource: {buffer: b.xcWeightsDsBuf}},
                {binding: 3, resource: {buffer: b.workDsBuf}},
              ],
            });
            const wtPass = encB.beginComputePass();
            wtPass.setPipeline(weightTauPipe);
            wtPass.setBindGroup(0, wtBg);
            wtPass.dispatchWorkgroups(Math.ceil(g.nao / 16), Math.ceil(cnt / 16), 1);
            wtPass.end();

            this._encodeGemmDs(
              encB,
              b.aoJetsDsBuf,
              b.workDsBuf,
              b.matKinDsBuf,
              g.nao,
              g.nao,
              cnt,
              {transA: true, offsetA: jetElemOff, betaAdd: !(tileIdx === 0 && jetK === 1)},
              tempB,
            );
          }
        }
        tileIdx++;
        tilesInBatch++;
        if (this.dsMaxTilesPerSubmit > 0 && tilesInBatch >= this.dsMaxTilesPerSubmit && off + cnt < g.npts) {
          this.device.queue.submit([encB.finish()]);
          this.statsCounters.submits++;
          encB = this.device.createCommandEncoder({label: "xc-ds-pass-b"});
          tilesInBatch = 0;
        }
      }

      const symBg = this.device.createBindGroup({
        layout: symPipe.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: b.symDsParamBuf}},
          {binding: 1, resource: {buffer: b.matMDsBuf}},
          {binding: 2, resource: {buffer: b.matKinDsBuf}},
          {binding: 3, resource: {buffer: b.vxcDsBuf}},
        ],
      });
      const symPass = encB.beginComputePass();
      symPass.setPipeline(symPipe);
      symPass.setBindGroup(0, symBg);
      symPass.dispatchWorkgroups(Math.ceil(g.nao / 16), Math.ceil(g.nao / 16), 1);
      symPass.end();

      const vxcDsBytes = g.nao * g.nao * 8;
      encB.copyBufferToBuffer(b.vxcDsBuf, 0, b.vxcDsReadback, 0, vxcDsBytes);
      this.device.queue.submit([encB.finish()]);
      this.statsCounters.submits++;
      this.statsCounters.iterations++;
      this.statsCounters.dsAnchors++;

      const vxcDsF32 = await this._readbackF32(b.vxcDsReadback, vxcDsBytes);
      return {
        potentialF64: joinDsToFloat64Array(vxcDsF32, g.nao * g.nao),
        passBMs: performance.now() - tPassB0,
      };
    } finally {
      for (const buf of tempB) buf.destroy?.();
    }
  }

  /**
   * Convenience wrapper: Full Dekker Double-Single (~48-bit) GPU AO+GEMM +
   * Exact FP64 Point XC evaluation for single-call benchmarks & anchor tests.
   */
  async evaluateHybridDs(densityF64, evaluatePointXcF64, {needGrad = true, needTau = false, factorBF64 = null, nocc = 0} = {}) {
    this._checkActive();
    const tTotal0 = performance.now();
    const g = this.geometry;

    const {featuresF64, passAMs, mode} = await this.evaluateHybridDsPassA(densityF64, {
      needGrad,
      needTau,
      factorBF64,
      nocc,
    });

    const tPoint0 = performance.now();
    const {xcWeightsF64, energy, electrons} = await evaluatePointXcF64(featuresF64, g.npts);
    const pointXcMs = performance.now() - tPoint0;

    const {potentialF64, passBMs} = await this.evaluateHybridDsPassB(xcWeightsF64, {needGrad, needTau});

    return {
      energy,
      electrons,
      potential: potentialF64,
      featuresF64,
      xcWeightsF64,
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

  /**
   * Evaluate the stationary DFT XC nuclear gradient (AO-center + grid-translation
   * legs, excluding the CPU Becke weight derivative) for one spin density matrix
   * using GPU order-2 AO jets, 4 tiled FP32 GEMMs P_j = (d_j Phi) * D, and Knuth
   * double-single (vec2<f32>) reductions so sum(F) = 0 holds to < 1e-12.
   *
   * Temporary order-2 VRAM (~15-25 MiB) is destroyed immediately on completion.
   */
  async evaluateXcForces(densityF32, xcDerivsF32, pointOwnersU32, {split = false} = {}) {
    this._checkActive();
    if (!this.geometry) throw new Error("Call prepareGeometry() before evaluateXcForces().");
    const t0 = performance.now();
    const g = this.geometry;
    const {nao, nshell, npts} = g;
    const natom = g.packed.natom;
    const ncoord = 3 * natom;
    if (
      densityF32.length < nao * nao ||
      xcDerivsF32.length < 5 * npts ||
      pointOwnersU32.length < npts
    ) {
      throw new RangeError("XC force input array shorter than expected dimensions.");
    }

    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const storageIn = u.STORAGE | u.COPY_DST;
    const storageRw = u.STORAGE | u.COPY_DST | u.COPY_SRC;

    const aoCentersU32 = new Uint32Array(nao);
    for (let mu = 0; mu < nao; mu++) aoCentersU32[mu] = g.basisJson.aos[mu].atom >>> 0;

    // Choose a compact tile size B so 10-jet AO + 4-plane P buffers stay <= 24 MiB.
    const bytesPerPt = 14 * nao * 4;
    const maxForceTile = Math.max(
      64,
      Math.min(1024, npts, Math.floor((24 * 1024 * 1024) / Math.max(4, bytesPerPt))),
    );
    // Align each plane stride to 64 floats (256 bytes = minStorageBufferOffsetAlignment).
    const jetStride = Math.ceil((maxForceTile * nao) / 64) * 64;
    const pStride = jetStride;
    const aoOrder2Bytes = 10 * jetStride * 4;
    const pJetsBytes = 4 * pStride * 4;
    const xcDerivsBytes = 5 * npts * 4;
    const pointGradBytes = 3 * npts * 8; // vec2<f32>
    const aoGradBytes = 3 * nao * 8; // vec2<f32>

    const tempBuffers = [];
    const tempUniforms = [];
    const trackBuf = buf => {
      tempBuffers.push(buf);
      return buf;
    };

    try {
      const aoOrder2Buf = trackBuf(this._createBuffer(aoOrder2Bytes, storageRw, "xc-f-ao2"));
      const pJetsBuf = trackBuf(this._createBuffer(pJetsBytes, storageRw, "xc-f-p"));
      const densBuf = trackBuf(this._uploadBuffer(densityF32.subarray(0, nao * nao), storageIn, "xc-f-d"));
      const xcDerivsBuf = trackBuf(this._uploadBuffer(xcDerivsF32.subarray(0, 5 * npts), storageIn, "xc-f-w"));
      const aoCentersBuf = trackBuf(this._uploadBuffer(aoCentersU32, storageIn, "xc-f-aoc"));
      const ownersBuf = trackBuf(this._uploadBuffer(pointOwnersU32.subarray(0, npts), storageIn, "xc-f-own"));
      const pointGradBuf = trackBuf(this._createBuffer(pointGradBytes, storageRw, "xc-f-pg"));
      const aoGradBuf = trackBuf(this._createBuffer(aoGradBytes, storageRw, "xc-f-aog"));
      const pointGradRb = trackBuf(this._createBuffer(pointGradBytes, u.MAP_READ | u.COPY_DST, "xc-f-pg-rb"));
      const aoGradRb = trackBuf(this._createBuffer(aoGradBytes, u.MAP_READ | u.COPY_DST, "xc-f-aog-rb"));

      const ao2Pipe = this._getPipeline("ao_eval_order2_tile");
      const gemmPipe = this._getPipeline("gemm_64x64_f32");
      const ptPipe = this._getPipeline("xc_force_point_sum");
      const aoPipe = this._getPipeline("xc_force_ao_reduce");

      let enc = this.device.createCommandEncoder({label: "xc-force-enc-0"});
      enc.clearBuffer(aoGradBuf, 0, aoGradBytes);
      let tilesInEnc = 0;
      const submitCap = this.maxTilesPerSubmit > 0 ? this.maxTilesPerSubmit : 0;

      for (let offset = 0; offset < npts; offset += maxForceTile) {
        const count = Math.min(maxForceTile, npts - offset);

        // 1. Evaluate 10 order-2 AO jets for this tile.
        const aoU = this._makeUniformBuffer(
          new Uint32Array([offset, count, nao, nshell, jetStride, 0, 0, 0]),
          "xc-f-ao2-u",
        );
        tempUniforms.push(aoU);
        const aoBg = this.device.createBindGroup({
          layout: ao2Pipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: aoU}},
            {binding: 1, resource: {buffer: g.buffers.gridBuf}},
            {binding: 2, resource: {buffer: g.buffers.centersBuf}},
            {binding: 3, resource: {buffer: g.buffers.primsBuf}},
            {binding: 4, resource: {buffer: g.buffers.shellsBuf}},
            {binding: 5, resource: {buffer: g.buffers.aosBuf}},
            {binding: 6, resource: {buffer: aoOrder2Buf}},
          ],
        });
        const pAo = enc.beginComputePass();
        pAo.setPipeline(ao2Pipe);
        pAo.setBindGroup(0, aoBg);
        pAo.dispatchWorkgroups(Math.ceil(count / XC_AO_WORKGROUP_SIZE), nshell, 1);
        pAo.end();

        // 2. Project P_j = (d_j Phi) * D for j in {0, x, y, z}.
        for (let j = 0; j < 4; j++) {
          const gRaw = new ArrayBuffer(32);
          const gu = new Uint32Array(gRaw, 0, 6);
          const gf = new Float32Array(gRaw, 24, 2);
          gu[0] = count;
          gu[1] = nao;
          gu[2] = nao;
          gu[3] = 0;
          gu[4] = j * jetStride;
          gu[5] = 0;
          gf[0] = 1.0;
          gf[1] = 0.0;
          const gU = this._makeUniformBuffer(gRaw, `xc-f-gemm-u-${j}`);
          tempUniforms.push(gU);
          const gBg = this.device.createBindGroup({
            layout: gemmPipe.getBindGroupLayout(0),
            entries: [
              {binding: 0, resource: {buffer: gU}},
              {binding: 1, resource: {buffer: aoOrder2Buf}},
              {binding: 2, resource: {buffer: densBuf}},
              {
                binding: 3,
                resource: {
                  buffer: pJetsBuf,
                  offset: j * pStride * 4,
                  size: pStride * 4,
                },
              },
            ],
          });
          const pGemm = enc.beginComputePass();
          pGemm.setPipeline(gemmPipe);
          pGemm.setBindGroup(0, gBg);
          pGemm.dispatchWorkgroups(Math.ceil(nao / XC_GEMM_TILE_N), Math.ceil(count / XC_GEMM_TILE_M), 1);
          pGemm.end();
        }

        // 3. Contract per-point (owner) and per-AO (center) force legs in Knuth DS.
        const fU = this._makeUniformBuffer(
          new Uint32Array([offset, count, nao, jetStride, pStride, split ? 1 : 0, 0, 0]),
          "xc-f-u",
        );
        tempUniforms.push(fU);
        const ptBg = this.device.createBindGroup({
          layout: ptPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: fU}},
            {binding: 1, resource: {buffer: aoOrder2Buf}},
            {binding: 2, resource: {buffer: pJetsBuf}},
            {binding: 3, resource: {buffer: xcDerivsBuf}},
            {binding: 4, resource: {buffer: aoCentersBuf}},
            {binding: 5, resource: {buffer: ownersBuf}},
            {binding: 6, resource: {buffer: pointGradBuf}},
          ],
        });
        const aoRedBg = this.device.createBindGroup({
          layout: aoPipe.getBindGroupLayout(0),
          entries: [
            {binding: 0, resource: {buffer: fU}},
            {binding: 1, resource: {buffer: aoOrder2Buf}},
            {binding: 2, resource: {buffer: pJetsBuf}},
            {binding: 3, resource: {buffer: xcDerivsBuf}},
            {binding: 4, resource: {buffer: aoCentersBuf}},
            {binding: 5, resource: {buffer: ownersBuf}},
            {binding: 6, resource: {buffer: aoGradBuf}},
          ],
        });

        const pPt = enc.beginComputePass();
        pPt.setPipeline(ptPipe);
        pPt.setBindGroup(0, ptBg);
        pPt.dispatchWorkgroups(Math.ceil(count / 64), 1, 1);
        pPt.end();

        const pRed = enc.beginComputePass();
        pRed.setPipeline(aoPipe);
        pRed.setBindGroup(0, aoRedBg);
        pRed.dispatchWorkgroups(nao, 1, 1);
        pRed.end();

        tilesInEnc++;
        if (submitCap > 0 && tilesInEnc >= submitCap && offset + maxForceTile < npts) {
          this.device.queue.submit([enc.finish()]);
          enc = this.device.createCommandEncoder({label: `xc-force-enc-${offset}`});
          tilesInEnc = 0;
        }
      }

      enc.copyBufferToBuffer(pointGradBuf, 0, pointGradRb, 0, pointGradBytes);
      enc.copyBufferToBuffer(aoGradBuf, 0, aoGradRb, 0, aoGradBytes);
      this.device.queue.submit([enc.finish()]);

      const [pointGradDs, aoGradDs] = await Promise.all([
        this._readbackF32(pointGradRb, pointGradBytes),
        this._readbackF32(aoGradRb, aoGradBytes),
      ]);

      const gradient = new Float64Array(ncoord);
      const aoComp = split ? new Float64Array(ncoord) : null;
      const ownerComp = split ? new Float64Array(ncoord) : null;
      for (let gIdx = 0; gIdx < npts; gIdx++) {
        const owner = pointOwnersU32[gIdx];
        const dst = 3 * owner;
        const src = 6 * gIdx;
        const vx = pointGradDs[src + 0] + pointGradDs[src + 1];
        const vy = pointGradDs[src + 2] + pointGradDs[src + 3];
        const vz = pointGradDs[src + 4] + pointGradDs[src + 5];
        gradient[dst + 0] += vx;
        gradient[dst + 1] += vy;
        gradient[dst + 2] += vz;
        if (split) {
          ownerComp[dst + 0] += vx;
          ownerComp[dst + 1] += vy;
          ownerComp[dst + 2] += vz;
        }
      }
      for (let mu = 0; mu < nao; mu++) {
        const center = aoCentersU32[mu];
        const dst = 3 * center;
        const src = 6 * mu;
        const vx = aoGradDs[src + 0] + aoGradDs[src + 1];
        const vy = aoGradDs[src + 2] + aoGradDs[src + 3];
        const vz = aoGradDs[src + 4] + aoGradDs[src + 5];
        gradient[dst + 0] -= vx;
        gradient[dst + 1] -= vy;
        gradient[dst + 2] -= vz;
        if (split) {
          aoComp[dst + 0] -= vx;
          aoComp[dst + 1] -= vy;
          aoComp[dst + 2] -= vz;
        }
      }
      return {gradient, aoComp, ownerComp, elapsedMs: performance.now() - t0};
    } finally {
      for (const ub of tempUniforms) ub?.destroy?.();
      for (const tb of tempBuffers) tb?.destroy?.();
    }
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
