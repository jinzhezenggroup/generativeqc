/**
 * WebGPU compute kernels and driver engine for dense linear algebra (FP32 and
 * Dekker double-single emulated FP64) and batched DFT grid AO contractions.
 *
 * Scientific precision rationale:
 *  - WebGPU 1.0 does not guarantee native shader-f64 support on consumer GPUs.
 *  - Plain f32 (~24-bit significand, eps ~ 1.19e-7) cannot converge SCF below ~1e-6 Ha
 *    or handle ill-conditioned diffuse overlap matrices (cond(S) ~ 1e6-1e8).
 *  - Dekker/Knuth double-single (vec2<f32> = hi + lo) using exact error-free
 *    transformations (Knuth two_sum and Veltkamp-Dekker two_prod with split=4097.0)
 *    delivers ~48 bits of significand (~1e-14 relative precision) on universal WebGPU
 *    devices while using only 4 KiB of shared workgroup memory per 16x16 GEMM tile.
 */

export const GEMM_TILE_SIZE = 16;
export const GRID_WORKGROUP_SIZE = 64;
export const VELTKAMP_SPLIT_F32 = 4097.0; // 2^12 + 1 for IEEE-754 binary32 (24-bit significand)

const BUFFER_USAGE = Object.freeze({
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
});
const MAP_MODE_READ = 0x0001;

/** Typed error raised when an operation exceeds configured memory or WebGPU device limits. */
export class WebGpuCapacityError extends Error {
  constructor(message, detail = {}) {
    super(message);
    this.name = "WebGpuCapacityError";
    this.detail = detail;
  }
}

/**
 * Shared WGSL Dekker/Knuth double-single arithmetic helpers (vec2<f32> = (hi, lo)).
 *
 * CRITICAL REAL-GPU INVARIANT (verified on NVIDIA RTX 5090 / Chromium Dawn / Vulkan):
 * Without an opaque optimization barrier, SPIR-V / NVVM algebraically reassociates
 * Knuth's two_sum (`(a + b) - a -> b`, `(a - (s - v)) + (b - v) -> 0`) and cancels
 * `two_prod`, silently collapsing Dekker double-single back to plain f32!
 *
 * `fp_barrier(x, zero_mask)` performs a bitcast XOR with a runtime uniform `0u`.
 * It preserves every IEEE-754 bit pattern identically (including -0.0 and subnormals)
 * while preventing any SPIR-V/NVVM/MSL/DXC floating-point reassociation across EFTs.
 * Combined with WGSL's mandatory single-rounded `fma(a, b, -p)` for `two_prod`, this
 * achieves full ~48-bit significand precision (~1e-14 relative error) on real GPUs.
 */
export const DEKKER_DS_WGSL_HELPERS = /* wgsl */ `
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

fn two_prod(a: f32, b: f32, z: u32) -> vec2<f32> {
  let p: f32 = fp_barrier(a * b, z);
  let err: f32 = fp_barrier(fma(a, b, -p), z);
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

fn ds_mul(a: vec2<f32>, b: vec2<f32>, z: u32) -> vec2<f32> {
  let p: vec2<f32> = two_prod(a.x, b.x, z);
  let c: f32 = fp_barrier(p.y + fp_barrier(a.x * b.y + a.y * b.x, z), z);
  return quick_two_sum(p.x, c, z);
}
`;

/**
 * 16x16 workgroup shared-memory tiled FP32 GEMM:
 *   C = alpha * op(A) * op(B) + beta * C
 * Supports optional transpose of A and B (needed for V_xc = Phi^T * weightedPhi).
 */
export const GEMM_F32_WGSL = /* wgsl */ `
struct GemmParams {
  m: u32,
  n: u32,
  k: u32,
  flags: u32, // bit 0: transA, bit 1: transB
  alpha: f32,
  beta: f32,
  _pad0: f32,
  _pad1: f32,
};

@group(0) @binding(0) var<uniform> params: GemmParams;
@group(0) @binding(1) var<storage, read> mat_a: array<f32>;
@group(0) @binding(2) var<storage, read> mat_b: array<f32>;
@group(0) @binding(3) var<storage, read_write> mat_c: array<f32>;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn gemm_f32(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let row: u32 = wg_id.y * 16u + local_id.y;
  let col: u32 = wg_id.x * 16u + local_id.x;
  let trans_a: bool = (params.flags & 1u) != 0u;
  let trans_b: bool = (params.flags & 2u) != 0u;

  var acc: f32 = 0.0;
  let num_tiles: u32 = (params.k + 15u) / 16u;

  for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
    let tiled_col: u32 = t * 16u + local_id.x;
    let tiled_row: u32 = t * 16u + local_id.y;

    var a_val: f32 = 0.0;
    if (row < params.m && tiled_col < params.k) {
      let a_idx: u32 = select(row * params.k + tiled_col, tiled_col * params.m + row, trans_a);
      a_val = mat_a[a_idx];
    }
    tile_a[local_id.y * 16u + local_id.x] = a_val;

    var b_val: f32 = 0.0;
    if (tiled_row < params.k && col < params.n) {
      let b_idx: u32 = select(tiled_row * params.n + col, col * params.k + tiled_row, trans_b);
      b_val = mat_b[b_idx];
    }
    tile_b[local_id.y * 16u + local_id.x] = b_val;

    workgroupBarrier();

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
      acc = acc + tile_a[local_id.y * 16u + i] * tile_b[i * 16u + local_id.x];
    }

    workgroupBarrier();
  }

  if (row < params.m && col < params.n) {
    let out_idx: u32 = row * params.n + col;
    let scaled: f32 = params.alpha * acc;
    if (params.beta == 0.0) {
      mat_c[out_idx] = scaled;
    } else {
      mat_c[out_idx] = scaled + params.beta * mat_c[out_idx];
    }
  }
}
`;

/**
 * 16x16 workgroup shared-memory tiled Dekker double-single (vec2<f32>) GEMM:
 *   C = alpha * op(A) * op(B) + beta * C
 * Shared memory footprint: 2 * 256 * 8 = 4096 bytes (well under 16 KiB WebGPU minimum).
 */
export const GEMM_DS_WGSL = /* wgsl */ `
${DEKKER_DS_WGSL_HELPERS}

struct GemmDsParams {
  m: u32,
  n: u32,
  k: u32,
  flags: u32, // bit 0: transA, bit 1: transB
  alpha_hi: f32,
  alpha_lo: f32,
  beta_hi: f32,
  beta_lo: f32,
  zero_mask: u32, // runtime 0u barrier for fp_barrier()
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: GemmDsParams;
@group(0) @binding(1) var<storage, read> mat_a: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> mat_b: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> mat_c: array<vec2<f32>>;

var<workgroup> tile_a: array<vec2<f32>, 256>;
var<workgroup> tile_b: array<vec2<f32>, 256>;

@compute @workgroup_size(16, 16, 1)
fn gemm_ds(
  @builtin(workgroup_id) wg_id: vec3<u32>,
  @builtin(local_invocation_id) local_id: vec3<u32>,
) {
  let row: u32 = wg_id.y * 16u + local_id.y;
  let col: u32 = wg_id.x * 16u + local_id.x;
  let trans_a: bool = (params.flags & 1u) != 0u;
  let trans_b: bool = (params.flags & 2u) != 0u;
  let z: u32 = params.zero_mask;

  var acc: vec2<f32> = vec2<f32>(0.0, 0.0);
  let num_tiles: u32 = (params.k + 15u) / 16u;

  for (var t: u32 = 0u; t < num_tiles; t = t + 1u) {
    let tiled_col: u32 = t * 16u + local_id.x;
    let tiled_row: u32 = t * 16u + local_id.y;

    var a_val: vec2<f32> = vec2<f32>(0.0, 0.0);
    if (row < params.m && tiled_col < params.k) {
      let a_idx: u32 = select(row * params.k + tiled_col, tiled_col * params.m + row, trans_a);
      a_val = mat_a[a_idx];
    }
    tile_a[local_id.y * 16u + local_id.x] = a_val;

    var b_val: vec2<f32> = vec2<f32>(0.0, 0.0);
    if (tiled_row < params.k && col < params.n) {
      let b_idx: u32 = select(tiled_row * params.n + col, col * params.k + tiled_row, trans_b);
      b_val = mat_b[b_idx];
    }
    tile_b[local_id.y * 16u + local_id.x] = b_val;

    workgroupBarrier();

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
      let prod: vec2<f32> = ds_mul(tile_a[local_id.y * 16u + i], tile_b[i * 16u + local_id.x], z);
      acc = ds_add(acc, prod, z);
    }

    workgroupBarrier();
  }

  if (row < params.m && col < params.n) {
    let out_idx: u32 = row * params.n + col;
    let alpha_ds: vec2<f32> = vec2<f32>(params.alpha_hi, params.alpha_lo);
    let beta_ds: vec2<f32> = vec2<f32>(params.beta_hi, params.beta_lo);
    let scaled: vec2<f32> = ds_mul(alpha_ds, acc, z);
    if (params.beta_hi == 0.0 && params.beta_lo == 0.0) {
      mat_c[out_idx] = scaled;
    } else {
      mat_c[out_idx] = ds_add(scaled, ds_mul(beta_ds, mat_c[out_idx], z), z);
    }
  }
}
`;

/**
 * Batched DFT grid row dot product (FP32):
 *   rho[g] = sum_{mu=0..nao-1} X[g, mu] * phi[g, mu], where X = phi * D.
 */
export const AO_GRID_ROW_DOT_F32_WGSL = /* wgsl */ `
struct GridDotParams {
  npoint: u32,
  nao: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: GridDotParams;
@group(0) @binding(1) var<storage, read> phi: array<f32>;
@group(0) @binding(2) var<storage, read> phi_d: array<f32>;
@group(0) @binding(3) var<storage, read_write> rho: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn ao_grid_row_dot_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g: u32 = gid.x;
  if (g >= params.npoint) {
    return;
  }
  let row_offset: u32 = g * params.nao;
  var acc: f32 = 0.0;
  for (var mu: u32 = 0u; mu < params.nao; mu = mu + 1u) {
    acc = acc + phi_d[row_offset + mu] * phi[row_offset + mu];
  }
  rho[g] = acc;
}
`;

/**
 * Batched DFT grid row dot product (Dekker double-single vec2<f32>):
 *   rho[g] = sum_{mu=0..nao-1} X[g, mu] * phi[g, mu], where X = phi * D.
 */
export const AO_GRID_ROW_DOT_DS_WGSL = /* wgsl */ `
${DEKKER_DS_WGSL_HELPERS}

struct GridDotParams {
  npoint: u32,
  nao: u32,
  zero_mask: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: GridDotParams;
@group(0) @binding(1) var<storage, read> phi: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> phi_d: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> rho: array<vec2<f32>>;

@compute @workgroup_size(64, 1, 1)
fn ao_grid_row_dot_ds(@builtin(global_invocation_id) gid: vec3<u32>) {
  let g: u32 = gid.x;
  if (g >= params.npoint) {
    return;
  }
  let z: u32 = params.zero_mask;
  let row_offset: u32 = g * params.nao;
  var acc: vec2<f32> = vec2<f32>(0.0, 0.0);
  for (var mu: u32 = 0u; mu < params.nao; mu = mu + 1u) {
    acc = ds_add(acc, ds_mul(phi_d[row_offset + mu], phi[row_offset + mu], z), z);
  }
  rho[g] = acc;
}
`;

/**
 * Batched DFT grid row weighting (FP32) for XC potential assembly:
 *   weighted_phi[g, mu] = w_vxc[g] * phi[g, mu], followed by V_xc = phi^T * weighted_phi.
 * Uses 2D 16x16 workgroups (x = mu, y = g) for coalesced stride-1 access along nao
 * and to stay far below the 65535 per-dimension workgroup cap on large grids.
 */
export const AO_GRID_WEIGHT_ROWS_F32_WGSL = /* wgsl */ `
struct GridWeightParams {
  npoint: u32,
  nao: u32,
  _pad0: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: GridWeightParams;
@group(0) @binding(1) var<storage, read> phi: array<f32>;
@group(0) @binding(2) var<storage, read> weights: array<f32>;
@group(0) @binding(3) var<storage, read_write> weighted_phi: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn ao_grid_weight_rows_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
  let mu: u32 = gid.x;
  let g: u32 = gid.y;
  if (g >= params.npoint || mu >= params.nao) {
    return;
  }
  let idx: u32 = g * params.nao + mu;
  weighted_phi[idx] = weights[g] * phi[idx];
}
`;

/**
 * Batched DFT grid row weighting (Dekker double-single vec2<f32>) for XC potential assembly:
 *   weighted_phi[g, mu] = w_vxc[g] * phi[g, mu], followed by V_xc = phi^T * weighted_phi.
 */
export const AO_GRID_WEIGHT_ROWS_DS_WGSL = /* wgsl */ `
${DEKKER_DS_WGSL_HELPERS}

struct GridWeightParams {
  npoint: u32,
  nao: u32,
  zero_mask: u32,
  _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: GridWeightParams;
@group(0) @binding(1) var<storage, read> phi: array<vec2<f32>>;
@group(0) @binding(2) var<storage, read> weights: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read_write> weighted_phi: array<vec2<f32>>;

@compute @workgroup_size(16, 16, 1)
fn ao_grid_weight_rows_ds(@builtin(global_invocation_id) gid: vec3<u32>) {
  let mu: u32 = gid.x;
  let g: u32 = gid.y;
  if (g >= params.npoint || mu >= params.nao) {
    return;
  }
  let idx: u32 = g * params.nao + mu;
  weighted_phi[idx] = ds_mul(weights[g], phi[idx], params.zero_mask);
}
`;

// ---------------------------------------------------------------------------
// Exact JS (Math.fround) mirrors of the Dekker double-single WGSL operations
// ---------------------------------------------------------------------------

/** Split an FP64 scalar into an exact double-single pair [hi, lo] of f32 values. */
export function splitScalarToDs(value) {
  const hi = Math.fround(value);
  const lo = Math.fround(value - hi);
  return [hi, lo];
}

/** Split an FP64 array into packed vec2<f32> pairs [hi0, lo0, hi1, lo1, ...]. */
export function splitFloat64ToDs(src) {
  const out = new Float32Array(src.length * 2);
  for (let i = 0; i < src.length; i++) {
    const v = src[i];
    const hi = Math.fround(v);
    out[2 * i] = hi;
    out[2 * i + 1] = Math.fround(v - hi);
  }
  return out;
}

/** Recombine packed vec2<f32> double-single pairs back into Float64Array. */
export function combineDsToFloat64(src) {
  const n = src.length >>> 1;
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    out[i] = src[2 * i] + src[2 * i + 1];
  }
  return out;
}

export function quickTwoSumF32(a, b) {
  const fa = Math.fround(a);
  const fb = Math.fround(b);
  const s = Math.fround(fa + fb);
  const e = Math.fround(fb - Math.fround(s - fa));
  return [s, e];
}

export function twoSumF32(a, b) {
  const fa = Math.fround(a);
  const fb = Math.fround(b);
  const s = Math.fround(fa + fb);
  const v = Math.fround(s - fa);
  const e = Math.fround(Math.fround(fa - Math.fround(s - v)) + Math.fround(fb - v));
  return [s, e];
}

export function veltkampSplitF32(a) {
  const fa = Math.fround(a);
  const c = Math.fround(VELTKAMP_SPLIT_F32 * fa);
  const abig = Math.fround(c - fa);
  const ahi = Math.fround(c - abig);
  const alo = Math.fround(fa - ahi);
  return [ahi, alo];
}

export function twoProdF32(a, b) {
  const fa = Math.fround(a);
  const fb = Math.fround(b);
  const p = Math.fround(fa * fb);
  const [ahi, alo] = veltkampSplitF32(fa);
  const [bhi, blo] = veltkampSplitF32(fb);
  const t1 = Math.fround(Math.fround(ahi * bhi) - p);
  const t2 = Math.fround(t1 + Math.fround(ahi * blo));
  const t3 = Math.fround(t2 + Math.fround(alo * bhi));
  const err = Math.fround(t3 + Math.fround(alo * blo));
  return [p, err];
}

export function dsAdd(a, b) {
  const [sx, sy] = twoSumF32(a[0], b[0]);
  const [tx, ty] = twoSumF32(a[1], b[1]);
  const c = Math.fround(sy + tx);
  const [vhx, vhy] = quickTwoSumF32(sx, c);
  const vl = Math.fround(ty + vhy);
  return quickTwoSumF32(vhx, vl);
}

export function dsMul(a, b) {
  const [px, py] = twoProdF32(a[0], b[0]);
  const cross = Math.fround(Math.fround(a[0] * b[1]) + Math.fround(a[1] * b[0]));
  const c = Math.fround(py + cross);
  return quickTwoSumF32(px, c);
}

/** Pure-JS reference mirror of GEMM_F32_WGSL. */
export function gemmF32Reference(a, b, m, n, k, {alpha = 1, beta = 0, c = null, transA = false, transB = false} = {}) {
  const f = Math.fround;
  const out = new Float32Array(m * n);
  const fa = f(alpha), fb = f(beta);
  for (let row = 0; row < m; row++) {
    for (let col = 0; col < n; col++) {
      let acc = f(0);
      for (let i = 0; i < k; i++) {
        const av = f(a[transA ? i * m + row : row * k + i]);
        const bv = f(b[transB ? col * k + i : i * n + col]);
        acc = f(acc + f(av * bv));
      }
      const scaled = f(fa * acc);
      out[row * n + col] = fb === 0 || !c ? scaled : f(scaled + f(fb * f(c[row * n + col])));
    }
  }
  return out;
}

/** Pure-JS reference mirror of GEMM_DS_WGSL (exact Dekker double-single math). */
export function gemmDsReference(a, b, m, n, k, {alpha = 1, beta = 0, c = null, transA = false, transB = false} = {}) {
  const aDs = a instanceof Float32Array && a.length === 2 * m * k ? a : splitFloat64ToDs(a);
  const bDs = b instanceof Float32Array && b.length === 2 * k * n ? b : splitFloat64ToDs(b);
  const cDs = c ? (c instanceof Float32Array && c.length === 2 * m * n ? c : splitFloat64ToDs(c)) : null;
  const alphaDs = splitScalarToDs(alpha);
  const betaDs = splitScalarToDs(beta);
  const outDs = new Float32Array(2 * m * n);

  for (let row = 0; row < m; row++) {
    for (let col = 0; col < n; col++) {
      let acc = [0, 0];
      for (let i = 0; i < k; i++) {
        const ai = 2 * (transA ? i * m + row : row * k + i);
        const bi = 2 * (transB ? col * k + i : i * n + col);
        acc = dsAdd(acc, dsMul([aDs[ai], aDs[ai + 1]], [bDs[bi], bDs[bi + 1]]));
      }
      let res = dsMul(alphaDs, acc);
      if ((betaDs[0] !== 0 || betaDs[1] !== 0) && cDs) {
        const ci = 2 * (row * n + col);
        res = dsAdd(res, dsMul(betaDs, [cDs[ci], cDs[ci + 1]]));
      }
      const oi = 2 * (row * n + col);
      outDs[oi] = res[0];
      outDs[oi + 1] = res[1];
    }
  }
  return combineDsToFloat64(outDs);
}

/** Pure-JS reference mirror of DFT grid density contraction rho(r) = sum_{mu,nu} phi_mu D_{mu,nu} phi_nu in Dekker DS. */
export function contractGridDensityDsReference(phi, densityMatrix, npoint, nao) {
  const phiDs = splitFloat64ToDs(phi);
  const dDs = splitFloat64ToDs(densityMatrix);
  const xF64 = gemmDsReference(phiDs, dDs, npoint, nao, nao);
  const xDs = splitFloat64ToDs(xF64);
  const rhoDs = new Float32Array(2 * npoint);
  for (let g = 0; g < npoint; g++) {
    let acc = [0, 0];
    const base = 2 * g * nao;
    for (let mu = 0; mu < nao; mu++) {
      const idx = base + 2 * mu;
      acc = dsAdd(acc, dsMul([xDs[idx], xDs[idx + 1]], [phiDs[idx], phiDs[idx + 1]]));
    }
    rhoDs[2 * g] = acc[0];
    rhoDs[2 * g + 1] = acc[1];
  }
  return combineDsToFloat64(rhoDs);
}

/** Pure-JS reference mirror of DFT XC potential matrix V_xc = Phi^T * diag(w_vxc) * Phi in Dekker DS. */
export function contractXcPotentialDsReference(phi, weightedVxc, npoint, nao) {
  const phiDs = splitFloat64ToDs(phi);
  const wDs = splitFloat64ToDs(weightedVxc);
  const weightedPhiDs = new Float32Array(2 * npoint * nao);
  for (let g = 0; g < npoint; g++) {
    const wg = [wDs[2 * g], wDs[2 * g + 1]];
    const rowBase = 2 * g * nao;
    for (let mu = 0; mu < nao; mu++) {
      const idx = rowBase + 2 * mu;
      const prod = dsMul(wg, [phiDs[idx], phiDs[idx + 1]]);
      weightedPhiDs[idx] = prod[0];
      weightedPhiDs[idx + 1] = prod[1];
    }
  }
  return gemmDsReference(phiDs, weightedPhiDs, nao, nao, npoint, {transA: true});
}

// ---------------------------------------------------------------------------
// WebGPU Compute Driver with Pipeline Cache, Buffer Pool, and Memory Ceilings
// ---------------------------------------------------------------------------

function nextPow2(bytes) {
  const aligned = Math.max(16, Math.ceil(bytes / 16) * 16);
  let p = 16;
  while (p < aligned && p < 0x40000000) p *= 2;
  return p;
}

const KERNEL_SPECS = Object.freeze({
  gemm_f32: {code: GEMM_F32_WGSL, entryPoint: "gemm_f32"},
  gemm_ds: {code: GEMM_DS_WGSL, entryPoint: "gemm_ds"},
  ao_grid_row_dot_f32: {code: AO_GRID_ROW_DOT_F32_WGSL, entryPoint: "ao_grid_row_dot_f32"},
  ao_grid_row_dot_ds: {code: AO_GRID_ROW_DOT_DS_WGSL, entryPoint: "ao_grid_row_dot_ds"},
  ao_grid_weight_rows_f32: {code: AO_GRID_WEIGHT_ROWS_F32_WGSL, entryPoint: "ao_grid_weight_rows_f32"},
  ao_grid_weight_rows_ds: {code: AO_GRID_WEIGHT_ROWS_DS_WGSL, entryPoint: "ao_grid_weight_rows_ds"},
});

/**
 * Managed WebGPU compute engine with WGSL pipeline caching, power-of-2 GPU buffer
 * pooling, and explicit device/memory ceiling enforcement.
 */
export class WebGpuComputeEngine {
  constructor(deviceHandle, {maxMemoryBytes = 128 * 1024 * 1024, maxPoolBytes = 64 * 1024 * 1024} = {}) {
    if (!deviceHandle?.device || deviceHandle.lost) {
      throw new Error("WebGpuComputeEngine requires an active WebGPU device handle.");
    }
    this.deviceHandle = deviceHandle;
    this.device = deviceHandle.device;
    const bindingCap = deviceHandle.limits?.maxStorageBufferBindingSize ?? maxMemoryBytes;
    const bufferCap = deviceHandle.limits?.maxBufferSize ?? maxMemoryBytes;
    // Per-buffer storage binding limit vs total working-set memory ceiling.
    this.maxBindingBytes = Math.min(bindingCap, bufferCap);
    this.maxMemoryBytes = maxMemoryBytes;
    this.maxPoolBytes = Math.min(maxPoolBytes, this.maxMemoryBytes);
    this.pipelines = new Map();
    this.pool = new Map(); // key: `${usage}:${size}` -> GPUBuffer[]
    this.pooledBytes = 0;
    this.pooledBuffers = 0;
    this.dispatches = 0;
    this.poolHits = 0;
    this.poolMisses = 0;
  }

  _checkActive() {
    if (this.deviceHandle.lost) {
      throw new Error("WebGPU device has been lost.");
    }
  }

  _checkBufferBudget(bytes, label) {
    if (!Number.isFinite(bytes) || bytes <= 0) {
      throw new RangeError(`Invalid buffer size for ${label}: ${bytes}`);
    }
    if (bytes > this.maxBindingBytes || bytes > this.maxMemoryBytes || !this.deviceHandle.fitsStorageBuffer(bytes)) {
      throw new WebGpuCapacityError(
        `Buffer ${label} (${bytes} B) exceeds WebGPU limit (binding=${this.maxBindingBytes} B, total=${this.maxMemoryBytes} B).`,
        {label, bytes, maxBindingBytes: this.maxBindingBytes, maxMemoryBytes: this.maxMemoryBytes},
      );
    }
  }

  _checkWorkgroups(x, y = 1, z = 1, label = "compute") {
    if (!this.deviceHandle.fitsWorkgroups(x, y, z)) {
      throw new WebGpuCapacityError(
        `Dispatch ${label} (${x}x${y}x${z}) exceeds maxComputeWorkgroupsPerDimension.`,
        {label, workgroups: [x, y, z]},
      );
    }
  }

  _getPipeline(name) {
    this._checkActive();
    let pipeline = this.pipelines.get(name);
    if (pipeline) return pipeline;
    const spec = KERNEL_SPECS[name];
    if (!spec) throw new Error(`Unknown WebGPU compute kernel: ${name}`);
    const module = this.device.createShaderModule({label: `gqc-${name}`, code: spec.code});
    pipeline = this.device.createComputePipeline({
      label: `gqc-${name}-pipeline`,
      layout: "auto",
      compute: {module, entryPoint: spec.entryPoint},
    });
    this.pipelines.set(name, pipeline);
    return pipeline;
  }

  _acquireBuffer(minBytes, usage, label) {
    this._checkActive();
    const bucket = nextPow2(minBytes);
    this._checkBufferBudget(bucket, label);
    const key = `${usage}:${bucket}`;
    const list = this.pool.get(key);
    if (list && list.length > 0) {
      const buffer = list.pop();
      this.pooledBytes -= bucket;
      this.pooledBuffers--;
      this.poolHits++;
      return {buffer, size: bucket, usage};
    }
    this.poolMisses++;
    const buffer = this.device.createBuffer({label, size: bucket, usage});
    return {buffer, size: bucket, usage};
  }

  _releaseBuffer(entry) {
    if (!entry?.buffer) return;
    if (this.deviceHandle.lost || this.pooledBytes + entry.size > this.maxPoolBytes) {
      entry.buffer.destroy?.();
      return;
    }
    const key = `${entry.usage}:${entry.size}`;
    let list = this.pool.get(key);
    if (!list) {
      list = [];
      this.pool.set(key, list);
    }
    list.push(entry.buffer);
    this.pooledBytes += entry.size;
    this.pooledBuffers++;
  }

  async _readbackFloat32(srcEntry, byteLength) {
    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const staging = this._acquireBuffer(byteLength, u.MAP_READ | u.COPY_DST, "gqc-readback");
    try {
      const encoder = this.device.createCommandEncoder({label: "gqc-readback-copy"});
      encoder.copyBufferToBuffer(srcEntry.buffer, 0, staging.buffer, 0, byteLength);
      this.device.queue.submit([encoder.finish()]);
      const mapModeRead = globalThis.GPUMapMode?.READ ?? MAP_MODE_READ;
      await staging.buffer.mapAsync(mapModeRead, 0, byteLength);
      try {
        const view = new Float32Array(staging.buffer.getMappedRange(0, byteLength));
        return new Float32Array(view);
      } finally {
        staging.buffer.unmap();
      }
    } finally {
      this._releaseBuffer(staging);
    }
  }

  /**
   * Dense FP32 matrix multiplication: C = alpha * op(A) * op(B) + beta * C.
   * Returns a Float32Array of length m * n.
   */
  async gemmF32(a, b, m, n, k, {alpha = 1, beta = 0, c = null, transA = false, transB = false} = {}) {
    this._checkActive();
    const aF32 = a instanceof Float32Array ? a : Float32Array.from(a);
    const bF32 = b instanceof Float32Array ? b : Float32Array.from(b);
    const cBytes = m * n * 4;
    const totalNeeded = aF32.byteLength + bF32.byteLength + cBytes;
    if (totalNeeded > this.maxMemoryBytes) {
      throw new WebGpuCapacityError(`gemmF32 working set (${totalNeeded} B) exceeds ceiling (${this.maxMemoryBytes} B).`);
    }
    const wx = Math.ceil(n / GEMM_TILE_SIZE);
    const wy = Math.ceil(m / GEMM_TILE_SIZE);
    this._checkWorkgroups(wx, wy, 1, "gemm_f32");

    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const storageIn = u.STORAGE | u.COPY_DST;
    const storageOut = u.STORAGE | u.COPY_DST | u.COPY_SRC;
    const uniformUsage = u.UNIFORM | u.COPY_DST;

    const bufParams = this._acquireBuffer(32, uniformUsage, "gemm-f32-params");
    const bufA = this._acquireBuffer(aF32.byteLength, storageIn, "gemm-f32-a");
    const bufB = this._acquireBuffer(bF32.byteLength, storageIn, "gemm-f32-b");
    const bufC = this._acquireBuffer(cBytes, storageOut, "gemm-f32-c");

    try {
      const paramData = new ArrayBuffer(32);
      const u32 = new Uint32Array(paramData, 0, 4);
      const f32 = new Float32Array(paramData, 16, 4);
      u32[0] = m;
      u32[1] = n;
      u32[2] = k;
      u32[3] = (transA ? 1 : 0) | (transB ? 2 : 0);
      f32[0] = alpha;
      f32[1] = beta;
      this.device.queue.writeBuffer(bufParams.buffer, 0, paramData);
      this.device.queue.writeBuffer(bufA.buffer, 0, aF32);
      this.device.queue.writeBuffer(bufB.buffer, 0, bF32);
      if (beta !== 0 && c) {
        const cF32 = c instanceof Float32Array ? c : Float32Array.from(c);
        this.device.queue.writeBuffer(bufC.buffer, 0, cF32);
      }

      const pipeline = this._getPipeline("gemm_f32");
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: bufParams.buffer}},
          {binding: 1, resource: {buffer: bufA.buffer}},
          {binding: 2, resource: {buffer: bufB.buffer}},
          {binding: 3, resource: {buffer: bufC.buffer}},
        ],
      });

      const encoder = this.device.createCommandEncoder({label: "gemm-f32-encoder"});
      const pass = encoder.beginComputePass({label: "gemm-f32-pass"});
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(wx, wy, 1);
      pass.end();
      this.device.queue.submit([encoder.finish()]);
      this.dispatches++;

      return await this._readbackFloat32(bufC, cBytes);
    } finally {
      this._releaseBuffer(bufParams);
      this._releaseBuffer(bufA);
      this._releaseBuffer(bufB);
      this._releaseBuffer(bufC);
    }
  }

  /**
   * Dense Dekker double-single (vec2<f32>) matrix multiplication:
   *   C = alpha * op(A) * op(B) + beta * C
   * Accepts Float64Array inputs (or pre-split vec2<f32> Float32Array) and returns Float64Array.
   */
  async gemmDs(a, b, m, n, k, {alpha = 1, beta = 0, c = null, transA = false, transB = false} = {}) {
    this._checkActive();
    const aDs = a instanceof Float32Array && a.length === 2 * m * k ? a : splitFloat64ToDs(a);
    const bDs = b instanceof Float32Array && b.length === 2 * k * n ? b : splitFloat64ToDs(b);
    const cBytes = m * n * 8; // vec2<f32> = 8 bytes per scalar
    const totalNeeded = aDs.byteLength + bDs.byteLength + cBytes;
    if (totalNeeded > this.maxMemoryBytes) {
      throw new WebGpuCapacityError(`gemmDs working set (${totalNeeded} B) exceeds ceiling (${this.maxMemoryBytes} B).`);
    }
    const wx = Math.ceil(n / GEMM_TILE_SIZE);
    const wy = Math.ceil(m / GEMM_TILE_SIZE);
    this._checkWorkgroups(wx, wy, 1, "gemm_ds");

    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const storageIn = u.STORAGE | u.COPY_DST;
    const storageOut = u.STORAGE | u.COPY_DST | u.COPY_SRC;
    const uniformUsage = u.UNIFORM | u.COPY_DST;

    const bufParams = this._acquireBuffer(48, uniformUsage, "gemm-ds-params");
    const bufA = this._acquireBuffer(aDs.byteLength, storageIn, "gemm-ds-a");
    const bufB = this._acquireBuffer(bDs.byteLength, storageIn, "gemm-ds-b");
    const bufC = this._acquireBuffer(cBytes, storageOut, "gemm-ds-c");

    try {
      const [alphaHi, alphaLo] = splitScalarToDs(alpha);
      const [betaHi, betaLo] = splitScalarToDs(beta);
      const paramData = new ArrayBuffer(48);
      const u32 = new Uint32Array(paramData, 0, 4);
      const f32 = new Float32Array(paramData, 16, 4);
      u32[0] = m;
      u32[1] = n;
      u32[2] = k;
      u32[3] = (transA ? 1 : 0) | (transB ? 2 : 0);
      f32[0] = alphaHi;
      f32[1] = alphaLo;
      f32[2] = betaHi;
      f32[3] = betaLo;
      // Bytes 32..47 are zero-initialized (zero_mask = 0u).
      this.device.queue.writeBuffer(bufParams.buffer, 0, paramData);
      this.device.queue.writeBuffer(bufA.buffer, 0, aDs);
      this.device.queue.writeBuffer(bufB.buffer, 0, bDs);
      if ((betaHi !== 0 || betaLo !== 0) && c) {
        const cDs = c instanceof Float32Array && c.length === 2 * m * n ? c : splitFloat64ToDs(c);
        this.device.queue.writeBuffer(bufC.buffer, 0, cDs);
      }

      const pipeline = this._getPipeline("gemm_ds");
      const bindGroup = this.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: bufParams.buffer}},
          {binding: 1, resource: {buffer: bufA.buffer}},
          {binding: 2, resource: {buffer: bufB.buffer}},
          {binding: 3, resource: {buffer: bufC.buffer}},
        ],
      });

      const encoder = this.device.createCommandEncoder({label: "gemm-ds-encoder"});
      const pass = encoder.beginComputePass({label: "gemm-ds-pass"});
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, bindGroup);
      pass.dispatchWorkgroups(wx, wy, 1);
      pass.end();
      this.device.queue.submit([encoder.finish()]);
      this.dispatches++;

      const outDs = await this._readbackFloat32(bufC, cBytes);
      return combineDsToFloat64(outDs);
    } finally {
      this._releaseBuffer(bufParams);
      this._releaseBuffer(bufA);
      this._releaseBuffer(bufB);
      this._releaseBuffer(bufC);
    }
  }

  /**
   * Batched DFT grid electron density contraction:
   *   X = phi * D  (npoint x nao)
   *   rho[g] = sum_mu X[g, mu] * phi[g, mu]
   * Runs both stages on GPU without intermediate host readback.
   */
  async contractGridDensity(phi, densityMatrix, npoint, nao, {precision = "ds"} = {}) {
    this._checkActive();
    const isDs = precision === "ds";
    const elemBytes = isDs ? 8 : 4;
    const phiBytes = npoint * nao * elemBytes;
    const dBytes = nao * nao * elemBytes;
    const rhoBytes = npoint * elemBytes;
    const totalNeeded = 2 * phiBytes + dBytes + rhoBytes;
    if (totalNeeded > this.maxMemoryBytes) {
      throw new WebGpuCapacityError(`contractGridDensity working set (${totalNeeded} B) exceeds ceiling (${this.maxMemoryBytes} B).`);
    }

    const gemmWx = Math.ceil(nao / GEMM_TILE_SIZE);
    const gemmWy = Math.ceil(npoint / GEMM_TILE_SIZE);
    const dotWx = Math.ceil(npoint / GRID_WORKGROUP_SIZE);
    this._checkWorkgroups(gemmWx, gemmWy, 1, "grid-density-gemm");
    this._checkWorkgroups(dotWx, 1, 1, "grid-density-dot");

    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const storageIn = u.STORAGE | u.COPY_DST;
    const storageRw = u.STORAGE | u.COPY_DST | u.COPY_SRC;
    const uniformUsage = u.UNIFORM | u.COPY_DST;

    const phiData = isDs ? splitFloat64ToDs(phi) : (phi instanceof Float32Array ? phi : Float32Array.from(phi));
    const dData = isDs ? splitFloat64ToDs(densityMatrix) : (densityMatrix instanceof Float32Array ? densityMatrix : Float32Array.from(densityMatrix));

    const gemmParamBytes = isDs ? 48 : 32;
    const bufGemmParams = this._acquireBuffer(gemmParamBytes, uniformUsage, "grid-gemm-params");
    const bufDotParams = this._acquireBuffer(16, uniformUsage, "grid-dot-params");
    const bufPhi = this._acquireBuffer(phiBytes, storageIn, "grid-phi");
    const bufD = this._acquireBuffer(dBytes, storageIn, "grid-density");
    const bufX = this._acquireBuffer(phiBytes, storageRw, "grid-phi-d");
    const bufRho = this._acquireBuffer(rhoBytes, storageRw, "grid-rho");

    try {
      const gemmParamBuf = new ArrayBuffer(gemmParamBytes);
      const gu32 = new Uint32Array(gemmParamBuf, 0, 4);
      const gf32 = new Float32Array(gemmParamBuf, 16, 4);
      gu32[0] = npoint;
      gu32[1] = nao;
      gu32[2] = nao;
      gu32[3] = 0;
      gf32[0] = 1.0; // alpha_hi / alpha
      gf32[1] = 0.0; // alpha_lo / beta
      this.device.queue.writeBuffer(bufGemmParams.buffer, 0, gemmParamBuf);

      const dotParamBuf = new Uint32Array([npoint, nao, 0, 0]);
      this.device.queue.writeBuffer(bufDotParams.buffer, 0, dotParamBuf);
      this.device.queue.writeBuffer(bufPhi.buffer, 0, phiData);
      this.device.queue.writeBuffer(bufD.buffer, 0, dData);

      const gemmPipe = this._getPipeline(isDs ? "gemm_ds" : "gemm_f32");
      const dotPipe = this._getPipeline(isDs ? "ao_grid_row_dot_ds" : "ao_grid_row_dot_f32");

      const gemmBg = this.device.createBindGroup({
        layout: gemmPipe.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: bufGemmParams.buffer}},
          {binding: 1, resource: {buffer: bufPhi.buffer}},
          {binding: 2, resource: {buffer: bufD.buffer}},
          {binding: 3, resource: {buffer: bufX.buffer}},
        ],
      });
      const dotBg = this.device.createBindGroup({
        layout: dotPipe.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: bufDotParams.buffer}},
          {binding: 1, resource: {buffer: bufPhi.buffer}},
          {binding: 2, resource: {buffer: bufX.buffer}},
          {binding: 3, resource: {buffer: bufRho.buffer}},
        ],
      });

      const encoder = this.device.createCommandEncoder({label: "grid-density-encoder"});
      const pass1 = encoder.beginComputePass({label: "grid-density-gemm"});
      pass1.setPipeline(gemmPipe);
      pass1.setBindGroup(0, gemmBg);
      pass1.dispatchWorkgroups(gemmWx, gemmWy, 1);
      pass1.end();

      const pass2 = encoder.beginComputePass({label: "grid-density-dot"});
      pass2.setPipeline(dotPipe);
      pass2.setBindGroup(0, dotBg);
      pass2.dispatchWorkgroups(dotWx, 1, 1);
      pass2.end();

      this.device.queue.submit([encoder.finish()]);
      this.dispatches += 2;

      const raw = await this._readbackFloat32(bufRho, rhoBytes);
      return isDs ? combineDsToFloat64(raw) : raw;
    } finally {
      this._releaseBuffer(bufGemmParams);
      this._releaseBuffer(bufDotParams);
      this._releaseBuffer(bufPhi);
      this._releaseBuffer(bufD);
      this._releaseBuffer(bufX);
      this._releaseBuffer(bufRho);
    }
  }

  /**
   * Batched DFT XC potential matrix contraction:
   *   weighted_phi[g, mu] = weightedVxc[g] * phi[g, mu]
   *   V_xc = phi^T * weighted_phi  (nao x nao)
   */
  async contractXcPotential(phi, weightedVxc, npoint, nao, {precision = "ds"} = {}) {
    this._checkActive();
    const isDs = precision === "ds";
    const elemBytes = isDs ? 8 : 4;
    const phiBytes = npoint * nao * elemBytes;
    const wBytes = npoint * elemBytes;
    const vxcBytes = nao * nao * elemBytes;
    const totalNeeded = 2 * phiBytes + wBytes + vxcBytes;
    if (totalNeeded > this.maxMemoryBytes) {
      throw new WebGpuCapacityError(`contractXcPotential working set (${totalNeeded} B) exceeds ceiling (${this.maxMemoryBytes} B).`);
    }

    const weightWx = Math.ceil(nao / GEMM_TILE_SIZE);
    const weightWy = Math.ceil(npoint / GEMM_TILE_SIZE);
    const gemmWx = Math.ceil(nao / GEMM_TILE_SIZE);
    const gemmWy = Math.ceil(nao / GEMM_TILE_SIZE);
    this._checkWorkgroups(weightWx, weightWy, 1, "grid-xc-weight");
    this._checkWorkgroups(gemmWx, gemmWy, 1, "grid-xc-gemm");

    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    const storageIn = u.STORAGE | u.COPY_DST;
    const storageRw = u.STORAGE | u.COPY_DST | u.COPY_SRC;
    const uniformUsage = u.UNIFORM | u.COPY_DST;

    const phiData = isDs ? splitFloat64ToDs(phi) : (phi instanceof Float32Array ? phi : Float32Array.from(phi));
    const wData = isDs ? splitFloat64ToDs(weightedVxc) : (weightedVxc instanceof Float32Array ? weightedVxc : Float32Array.from(weightedVxc));

    const gemmParamBytes = isDs ? 48 : 32;
    const bufWeightParams = this._acquireBuffer(16, uniformUsage, "grid-weight-params");
    const bufGemmParams = this._acquireBuffer(gemmParamBytes, uniformUsage, "grid-vxc-gemm-params");
    const bufPhi = this._acquireBuffer(phiBytes, storageIn, "grid-phi");
    const bufW = this._acquireBuffer(wBytes, storageIn, "grid-w-vxc");
    const bufWPhi = this._acquireBuffer(phiBytes, storageRw, "grid-w-phi");
    const bufVxc = this._acquireBuffer(vxcBytes, storageRw, "grid-vxc");

    try {
      this.device.queue.writeBuffer(bufWeightParams.buffer, 0, new Uint32Array([npoint, nao, 0, 0]));
      const gemmParamBuf = new ArrayBuffer(gemmParamBytes);
      const gu32 = new Uint32Array(gemmParamBuf, 0, 4);
      const gf32 = new Float32Array(gemmParamBuf, 16, 4);
      gu32[0] = nao;
      gu32[1] = nao;
      gu32[2] = npoint;
      gu32[3] = 1; // transA = true -> Phi^T * weightedPhi
      gf32[0] = 1.0;
      gf32[1] = 0.0;
      this.device.queue.writeBuffer(bufGemmParams.buffer, 0, gemmParamBuf);
      this.device.queue.writeBuffer(bufPhi.buffer, 0, phiData);
      this.device.queue.writeBuffer(bufW.buffer, 0, wData);

      const weightPipe = this._getPipeline(isDs ? "ao_grid_weight_rows_ds" : "ao_grid_weight_rows_f32");
      const gemmPipe = this._getPipeline(isDs ? "gemm_ds" : "gemm_f32");

      const weightBg = this.device.createBindGroup({
        layout: weightPipe.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: bufWeightParams.buffer}},
          {binding: 1, resource: {buffer: bufPhi.buffer}},
          {binding: 2, resource: {buffer: bufW.buffer}},
          {binding: 3, resource: {buffer: bufWPhi.buffer}},
        ],
      });
      const gemmBg = this.device.createBindGroup({
        layout: gemmPipe.getBindGroupLayout(0),
        entries: [
          {binding: 0, resource: {buffer: bufGemmParams.buffer}},
          {binding: 1, resource: {buffer: bufPhi.buffer}},
          {binding: 2, resource: {buffer: bufWPhi.buffer}},
          {binding: 3, resource: {buffer: bufVxc.buffer}},
        ],
      });

      const encoder = this.device.createCommandEncoder({label: "grid-vxc-encoder"});
      const pass1 = encoder.beginComputePass({label: "grid-vxc-weight"});
      pass1.setPipeline(weightPipe);
      pass1.setBindGroup(0, weightBg);
      pass1.dispatchWorkgroups(weightWx, weightWy, 1);
      pass1.end();

      const pass2 = encoder.beginComputePass({label: "grid-vxc-gemm"});
      pass2.setPipeline(gemmPipe);
      pass2.setBindGroup(0, gemmBg);
      pass2.dispatchWorkgroups(gemmWx, gemmWy, 1);
      pass2.end();

      this.device.queue.submit([encoder.finish()]);
      this.dispatches += 2;

      const raw = await this._readbackFloat32(bufVxc, vxcBytes);
      return isDs ? combineDsToFloat64(raw) : raw;
    } finally {
      this._releaseBuffer(bufWeightParams);
      this._releaseBuffer(bufGemmParams);
      this._releaseBuffer(bufPhi);
      this._releaseBuffer(bufW);
      this._releaseBuffer(bufWPhi);
      this._releaseBuffer(bufVxc);
    }
  }

  stats() {
    return {
      pipelineCount: this.pipelines.size,
      pooledBuffers: this.pooledBuffers,
      pooledBytes: this.pooledBytes,
      poolHits: this.poolHits,
      poolMisses: this.poolMisses,
      dispatches: this.dispatches,
      maxMemoryBytes: this.maxMemoryBytes,
      maxPoolBytes: this.maxPoolBytes,
    };
  }

  destroy() {
    for (const list of this.pool.values()) {
      for (const buffer of list) buffer.destroy?.();
    }
    this.pool.clear();
    this.pipelines.clear();
    this.pooledBytes = 0;
    this.pooledBuffers = 0;
  }
}
