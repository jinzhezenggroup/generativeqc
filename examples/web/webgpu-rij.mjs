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
 *   - Explicit VRAM budget check (`maxRijVramBytes`, 0 on mobile/iOS) fails
 *     closed cleanly to CPU streaming MARI-J before building any integrals.
 *   - Temporary orthonormalization buffers (A_chunk_ds, R_ds) are destroyed
 *     immediately in finishUpload() after the one-time setup completes.
 */

import {DEKKER_XC_DS_WGSL_HELPERS} from "./webgpu-xc.mjs";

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
 * Pass 1: Striped coalesced transpose GEMV:
 *   partials[stripe * naux + p] = sum_{k = k0}^{k1 - 1} B[k * naux + p] * d_pair[k]
 *
 * Each workgroup (wg_p, stripe) processes 64 contiguous auxiliary indices `p`
 * for 100% coalesced reads across the inner dimension of row-major B[nPairs, naux],
 * broadcasting scalar d_pair[k] across all 64 lanes.
 */
export const RIJ_GAMMA_F32_WGSL = /* wgsl */ `
struct RijGammaParams {
  n_pairs: u32,
  naux: u32,
  n_stripes: u32,
  _pad0: u32,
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
  let chunk: u32 = (n_pairs + params.n_stripes - 1u) / params.n_stripes;
  let k0: u32 = stripe * chunk;
  let k1: u32 = min(n_pairs, k0 + chunk);

  var acc0: f32 = 0.0;
  var acc1: f32 = 0.0;
  var k: u32 = k0;
  var row_off: u32 = k * naux + p;
  let stride2: u32 = 2u * naux;
  while (k + 1u < k1) {
    let d0: f32 = d_pair[k];
    let d1: f32 = d_pair[k + 1u];
    acc0 = fma(b_mat[row_off], d0, acc0);
    acc1 = fma(b_mat[row_off + naux], d1, acc1);
    k = k + 2u;
    row_off = row_off + stride2;
  }
  if (k < k1) {
    acc0 = fma(b_mat[row_off], d_pair[k], acc0);
  }
  partials[stripe * naux + p] = acc0 + acc1;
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
 * Pass 3: Coalesced row dot-product GEMV:
 *   j_pair[k] = sum_{p = 0}^{naux - 1} B[k * naux + p] * q_vec[p]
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
  _pad0: u32,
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
    j_pair[k] = sh_dot[0u];
  }
}
`;

function align4(bytes) {
  return Math.max(4, Math.ceil(bytes / 4) * 4);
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
  constructor(deviceHandle, {maxVramBytes = 512 * 1024 * 1024} = {}) {
    if (!deviceHandle?.device) {
      throw new TypeError("WebGpuResidentRijEngine requires a valid WebGpuDeviceHandle.");
    }
    this.handle = deviceHandle;
    this.device = deviceHandle.device;
    this.maxVramBytes = Math.max(0, Math.floor(maxVramBytes));
    this.pipelines = new Map();
    this.state = null;
    this.statsCounters = {prepares: 0, chunksUploaded: 0, contractCalls: 0};
  }

  _checkActive() {
    if (this.handle.lost) throw new Error("WebGPU device lost");
  }

  _getPipeline(name) {
    let pipe = this.pipelines.get(name);
    if (pipe) return pipe;
    const specs = {
      rij_ortho_chunk_ds: {code: RIJ_ORTHO_CHUNK_DS_WGSL, entryPoint: "rij_ortho_chunk_ds"},
      rij_gamma_f32: {code: RIJ_GAMMA_F32_WGSL, entryPoint: "rij_gamma_f32"},
      rij_reduce_stripes_f32: {
        code: RIJ_REDUCE_STRIPES_F32_WGSL,
        entryPoint: "rij_reduce_stripes_f32",
      },
      rij_pot_f32: {code: RIJ_POT_F32_WGSL, entryPoint: "rij_pot_f32"},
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

  release() {
    if (!this.state) return;
    this._releaseStaging();
    for (const buf of Object.values(this.state.buffers)) {
      buf?.destroy?.();
    }
    this.state = null;
  }

  /**
   * Allocate resident VRAM for orthonormalized B[nPairs, naux] (FP32) and
   * temporary staging buffers for R_ds[naux, naux] and A_chunk_ds[maxChunkPairs, naux]
   * after verifying device limits and mobile/desktop VRAM budget.
   * Fails closed (`{ok: false}`) cleanly without throwing when capacity is exceeded.
   */
  prepare(nPairs, naux, maxChunkPairs, rDsF32) {
    this._checkActive();
    this.release();
    if (
      !(nPairs > 0) ||
      !(naux > 0) ||
      !(maxChunkPairs > 0) ||
      this.maxVramBytes <= 0 ||
      !rDsF32 ||
      rDsF32.length < 2 * naux * naux
    ) {
      return {ok: false, reason: "disabled-or-empty"};
    }
    const bBytes = nPairs * naux * 4;
    const rDsBytes = naux * naux * 8;
    const aChunkDsBytes = Math.min(nPairs, maxChunkPairs) * naux * 8;
    const totalPeakBytes = bBytes + rDsBytes + aChunkDsBytes;
    const maxStorage = this.handle.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
    const maxBuf = this.handle.limits?.maxBufferSize ?? maxStorage;
    const singleBufLimit = Math.min(this.maxVramBytes, maxStorage, maxBuf);
    if (
      !Number.isFinite(totalPeakBytes) ||
      bBytes > singleBufLimit ||
      rDsBytes > singleBufLimit ||
      aChunkDsBytes > singleBufLimit ||
      totalPeakBytes > this.maxVramBytes
    ) {
      return {
        ok: false,
        reason: "exceeds-vram-limit",
        requiredBytes: totalPeakBytes,
        limitBytes: Math.min(this.maxVramBytes, singleBufLimit),
      };
    }

    const nStripes = Math.min(64, Math.max(1, Math.ceil(nPairs / 1024)));
    const partialsBytes = nStripes * naux * 4;
    const dPairBytes = nPairs * 4;
    const qVecBytes = naux * 4;
    const maxWg = this.handle.limits?.maxComputeWorkgroupsPerDimension ?? 65535;
    const potGridX = Math.min(nPairs, maxWg);
    const potGridY = Math.ceil(nPairs / potGridX);
    if (
      potGridY > maxWg ||
      Math.ceil(naux / 64) > maxWg ||
      Math.ceil(naux / 32) > maxWg ||
      Math.ceil(Math.min(nPairs, maxChunkPairs) / 32) > maxWg
    ) {
      return {ok: false, reason: "exceeds-workgroup-limit"};
    }

    const buffers = {
      bBuf: this._makeBuffer(bBytes, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, "rij-b-mat"),
      dPairBuf: this._makeBuffer(dPairBytes, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, "rij-d-pair"),
      partialsBuf: this._makeBuffer(partialsBytes, BUF_USAGE.STORAGE, "rij-partials"),
      qVecBuf: this._makeBuffer(qVecBytes, BUF_USAGE.STORAGE, "rij-q-vec"),
      jPairBuf: this._makeBuffer(dPairBytes, BUF_USAGE.STORAGE | BUF_USAGE.COPY_SRC, "rij-j-pair"),
      jPairReadback: this._makeBuffer(
        dPairBytes,
        BUF_USAGE.MAP_READ | BUF_USAGE.COPY_DST,
        "rij-j-pair-rb",
      ),
      gammaParamBuf: this._makeBuffer(16, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, "rij-gamma-u"),
      reduceParamBuf: this._makeBuffer(16, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, "rij-reduce-u"),
      potParamBuf: this._makeBuffer(16, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, "rij-pot-u"),
    };

    const stagingBuffers = {
      aChunkDsBuf: this._makeBuffer(
        aChunkDsBytes,
        BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST,
        "rij-a-chunk-ds",
      ),
      rDsBuf: this._makeBuffer(rDsBytes, BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST, "rij-r-ds"),
      orthoParamBuf: this._makeBuffer(16, BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST, "rij-ortho-u"),
    };

    this.device.queue.writeBuffer(
      stagingBuffers.rDsBuf,
      0,
      rDsF32.buffer,
      rDsF32.byteOffset,
      rDsBytes,
    );
    this.device.queue.writeBuffer(
      buffers.gammaParamBuf,
      0,
      new Uint32Array([nPairs, naux, nStripes, 0]),
    );
    this.device.queue.writeBuffer(
      buffers.reduceParamBuf,
      0,
      new Uint32Array([naux, nStripes, 0, 0]),
    );
    this.device.queue.writeBuffer(
      buffers.potParamBuf,
      0,
      new Uint32Array([nPairs, naux, potGridX, 0]),
    );

    const orthoPipe = this._getPipeline("rij_ortho_chunk_ds");
    const gammaPipe = this._getPipeline("rij_gamma_f32");
    const reducePipe = this._getPipeline("rij_reduce_stripes_f32");
    const potPipe = this._getPipeline("rij_pot_f32");

    const orthoBg = this.device.createBindGroup({
      layout: orthoPipe.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: stagingBuffers.orthoParamBuf}},
        {binding: 1, resource: {buffer: stagingBuffers.aChunkDsBuf}},
        {binding: 2, resource: {buffer: stagingBuffers.rDsBuf}},
        {binding: 3, resource: {buffer: buffers.bBuf}},
      ],
    });
    const gammaBg = this.device.createBindGroup({
      layout: gammaPipe.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: buffers.gammaParamBuf}},
        {binding: 1, resource: {buffer: buffers.bBuf}},
        {binding: 2, resource: {buffer: buffers.dPairBuf}},
        {binding: 3, resource: {buffer: buffers.partialsBuf}},
      ],
    });
    const reduceBg = this.device.createBindGroup({
      layout: reducePipe.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: buffers.reduceParamBuf}},
        {binding: 1, resource: {buffer: buffers.partialsBuf}},
        {binding: 2, resource: {buffer: buffers.qVecBuf}},
      ],
    });
    const potBg = this.device.createBindGroup({
      layout: potPipe.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: buffers.potParamBuf}},
        {binding: 1, resource: {buffer: buffers.bBuf}},
        {binding: 2, resource: {buffer: buffers.qVecBuf}},
        {binding: 3, resource: {buffer: buffers.jPairBuf}},
      ],
    });

    this.state = {
      nPairs,
      naux,
      maxChunkPairs: Math.min(nPairs, maxChunkPairs),
      nStripes,
      bBytes,
      potGridX,
      potGridY,
      buffers,
      staging: {
        buffers: stagingBuffers,
        orthoPipe,
        orthoBg,
      },
      gammaPipe,
      reducePipe,
      potPipe,
      gammaBg,
      reduceBg,
      potBg,
    };
    this.statsCounters.prepares++;
    return {ok: true, vramBytes: bBytes};
  }

  /**
   * Stream one Dekker DS pair chunk A_ds[pairCount, naux] and orthonormalize
   * on the GPU directly into resident B[pairOffset .. pairOffset + pairCount).
   */
  uploadChunkDs(pairOffset, pairCount, aChunkDsF32) {
    this._checkActive();
    const st = this.state;
    if (!st?.staging || pairCount > st.maxChunkPairs || pairOffset + pairCount > st.nPairs) {
      throw new RangeError("RI-J DS chunk exceeds prepared buffer bounds.");
    }
    const expectedFloats = 2 * pairCount * st.naux;
    if (aChunkDsF32.length < expectedFloats) {
      throw new RangeError("RI-J DS chunk shorter than 2 * pairCount * naux.");
    }
    const {buffers: sb, orthoPipe, orthoBg} = st.staging;
    this.device.queue.writeBuffer(
      sb.aChunkDsBuf,
      0,
      aChunkDsF32.buffer,
      aChunkDsF32.byteOffset,
      expectedFloats * 4,
    );
    this.device.queue.writeBuffer(
      sb.orthoParamBuf,
      0,
      new Uint32Array([pairOffset, pairCount, st.naux, 0]),
    );

    const enc = this.device.createCommandEncoder({label: "rij-ortho-enc"});
    const pass = enc.beginComputePass();
    pass.setPipeline(orthoPipe);
    pass.setBindGroup(0, orthoBg);
    pass.dispatchWorkgroups(Math.ceil(st.naux / 32), Math.ceil(pairCount / 32), 1);
    pass.end();
    this.device.queue.submit([enc.finish()]);
    this.statsCounters.chunksUploaded++;
  }

  /** Wait for all orthonormalization chunks to complete and free temporary staging VRAM. */
  async finishUpload() {
    this._checkActive();
    if (!this.state) return;
    if (this.device.queue.onSubmittedWorkDone) {
      await this.device.queue.onSubmittedWorkDone();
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
    p1.setBindGroup(0, st.gammaBg);
    p1.dispatchWorkgroups(Math.ceil(st.naux / 64), st.nStripes, 1);
    p1.end();

    const p2 = enc.beginComputePass();
    p2.setPipeline(st.reducePipe);
    p2.setBindGroup(0, st.reduceBg);
    p2.dispatchWorkgroups(Math.ceil(st.naux / 64), 1, 1);
    p2.end();

    const p3 = enc.beginComputePass();
    p3.setPipeline(st.potPipe);
    p3.setBindGroup(0, st.potBg);
    p3.dispatchWorkgroups(st.potGridX, st.potGridY, 1);
    p3.end();

    const jBytes = st.nPairs * 4;
    enc.copyBufferToBuffer(b.jPairBuf, 0, b.jPairReadback, 0, jBytes);
    this.device.queue.submit([enc.finish()]);

    const jPairF32 = await this._readbackF32(b.jPairReadback, jBytes);
    this.statsCounters.contractCalls++;
    return {jPairF32, elapsedMs: performance.now() - t0};
  }

  destroy() {
    this.release();
    this.pipelines.clear();
  }
}
