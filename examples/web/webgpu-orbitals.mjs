/**
 * WebGPU compute shader and reference evaluator for 3D molecular orbital grid sampling.
 *
 * Matches GenerativeQC's AoBasis::evaluate (src/dft/ao_grid.cpp) conventions through
 * f shells (l <= 3) for both spherical solid harmonics and Cartesian Gaussians.
 *
 * Key algorithmic design:
 *  - AoBasis::packed already folds radial primitive normalization, contraction weights,
 *    Cartesian component normalization 1/sqrt((2lx-1)!!(2ly-1)!!(2lz-1)!!), and
 *    libcint/PySCF Cartesian-to-real-spherical expansion coefficients into each AO record.
 *  - For a selected MO column C_mu, all AOs belonging to a shell s share the exact same
 *    center and radial sum R_s(r^2) = sum_p c_p * exp(-alpha_p * r^2). Pre-contracting
 *    C_mu * w_{mu,t} in FP64 into the shell's 1/3/6/10 CCA Cartesian monomial slots before
 *    uploading to the GPU eliminates per-AO spherical indirection in WGSL, preserves full
 *    cancellation accuracy in the spherical transformation, and allows clicking any MO to
 *    reuse static geometry/primitive GPU buffers with a tiny (~1-2 KB) coefficient upload.
 */

export const ANGSTROM_PER_BOHR = 0.529177210903;
export const ORBITAL_WORKGROUP_SIZE = 64;

/** GPU buffer usage constants safe in environments without global GPUBufferUsage (e.g., Node). */
const BUFFER_USAGE = Object.freeze({
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
});
const MAP_MODE_READ = 0x0001;

/** Number of Cartesian Gaussian monomials for angular momentum l <= 3. */
export function cartesianCount(l) {
  if (l === 0) return 1;
  if (l === 1) return 3;
  if (l === 2) return 6;
  if (l === 3) return 10;
  throw new RangeError(`Orbital grid evaluator supports angular momentum l <= 3, got ${l}`);
}

/**
 * CCA/libcint Cartesian exponent ordering matching src/molecule/basis.cpp:
 *   l=0: (0,0,0)
 *   l=1: (1,0,0), (0,1,0), (0,0,1)
 *   l=2: (2,0,0), (1,1,0), (1,0,1), (0,2,0), (0,1,1), (0,0,2)
 *   l=3: (3,0,0), (2,1,0), (2,0,1), (1,2,0), (1,1,1), (1,0,2), (0,3,0), (0,2,1), (0,1,2), (0,0,3)
 */
export function cartesianComponentIndex(lx, ly, lz) {
  const l = lx + ly + lz;
  if (l === 0) return 0;
  if (l === 1) {
    if (lx === 1) return 0;
    if (ly === 1) return 1;
    return 2;
  }
  if (l === 2) {
    if (lx === 2) return 0;
    if (lx === 1 && ly === 1) return 1;
    if (lx === 1 && lz === 1) return 2;
    if (ly === 2) return 3;
    if (ly === 1 && lz === 1) return 4;
    return 5;
  }
  if (l === 3) {
    if (lx === 3) return 0;
    if (lx === 2 && ly === 1) return 1;
    if (lx === 2 && lz === 1) return 2;
    if (lx === 1 && ly === 2) return 3;
    if (lx === 1 && ly === 1 && lz === 1) return 4;
    if (lx === 1 && lz === 2) return 5;
    if (ly === 3) return 6;
    if (ly === 2 && lz === 1) return 7;
    if (ly === 1 && lz === 2) return 8;
    return 9;
  }
  throw new RangeError(`Unsupported Cartesian exponents (${lx}, ${ly}, ${lz})`);
}

/**
 * WGSL compute shader evaluating a canonical MO on an orthogonal z-fastest 3D Bohr grid.
 *
 * Each thread evaluates one grid point across all contracted shells (l <= 3).
 * Exp underflow guard (-87.0) matches FP32 normal range and skips far-field vacuum shells.
 */
export const ORBITAL_SAMPLE_WGSL = /* wgsl */ `
struct GridParams {
  origin_x: f32,
  origin_y: f32,
  origin_z: f32,
  step: f32,
  nx: u32,
  ny: u32,
  nz: u32,
  nshell: u32,
};

struct ShellMeta {
  atom: u32,
  angular_momentum: u32,
  prim_begin: u32,
  prim_count: u32,
  coeff_offset: u32,
  _pad0: u32,
  _pad1: u32,
  _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: GridParams;
@group(0) @binding(1) var<storage, read> centers: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> primitives: array<vec2<f32>>;
@group(0) @binding(3) var<storage, read> shells: array<ShellMeta>;
@group(0) @binding(4) var<storage, read> shell_coeffs: array<f32>;
@group(0) @binding(5) var<storage, read_write> output: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn sample_orbital(@builtin(global_invocation_id) gid: vec3<u32>) {
  let total_points: u32 = params.nx * params.ny * params.nz;
  let idx: u32 = gid.x;
  if (idx >= total_points) {
    return;
  }

  let ny_nz: u32 = params.ny * params.nz;
  let ix: u32 = idx / ny_nz;
  let iy: u32 = (idx / params.nz) % params.ny;
  let iz: u32 = idx % params.nz;

  let px: f32 = params.origin_x + f32(ix) * params.step;
  let py: f32 = params.origin_y + f32(iy) * params.step;
  let pz: f32 = params.origin_z + f32(iz) * params.step;

  var psi: f32 = 0.0;

  for (var s: u32 = 0u; s < params.nshell; s = s + 1u) {
    let sh = shells[s];
    let center = centers[sh.atom];
    let dx: f32 = px - center.x;
    let dy: f32 = py - center.y;
    let dz: f32 = pz - center.z;
    let r2: f32 = dx * dx + dy * dy + dz * dz;

    var radial: f32 = 0.0;
    let p_end: u32 = sh.prim_begin + sh.prim_count;
    for (var p: u32 = sh.prim_begin; p < p_end; p = p + 1u) {
      let prim = primitives[p];
      let arg: f32 = -prim.x * r2;
      if (arg > -87.0) {
        radial = radial + prim.y * exp(arg);
      }
    }

    if (radial == 0.0) {
      continue;
    }

    let c0: u32 = sh.coeff_offset;
    var angular: f32 = 0.0;
    if (sh.angular_momentum == 0u) {
      angular = shell_coeffs[c0];
    } else if (sh.angular_momentum == 1u) {
      angular = shell_coeffs[c0] * dx +
                shell_coeffs[c0 + 1u] * dy +
                shell_coeffs[c0 + 2u] * dz;
    } else if (sh.angular_momentum == 2u) {
      let dx2: f32 = dx * dx;
      let dy2: f32 = dy * dy;
      let dz2: f32 = dz * dz;
      angular = shell_coeffs[c0] * dx2 +
                shell_coeffs[c0 + 1u] * (dx * dy) +
                shell_coeffs[c0 + 2u] * (dx * dz) +
                shell_coeffs[c0 + 3u] * dy2 +
                shell_coeffs[c0 + 4u] * (dy * dz) +
                shell_coeffs[c0 + 5u] * dz2;
    } else {
      let dx2: f32 = dx * dx;
      let dy2: f32 = dy * dy;
      let dz2: f32 = dz * dz;
      angular = shell_coeffs[c0] * (dx2 * dx) +
                shell_coeffs[c0 + 1u] * (dx2 * dy) +
                shell_coeffs[c0 + 2u] * (dx2 * dz) +
                shell_coeffs[c0 + 3u] * (dx * dy2) +
                shell_coeffs[c0 + 4u] * (dx * dy * dz) +
                shell_coeffs[c0 + 5u] * (dx * dz2) +
                shell_coeffs[c0 + 6u] * (dy2 * dy) +
                shell_coeffs[c0 + 7u] * (dy2 * dz) +
                shell_coeffs[c0 + 8u] * (dy * dz2) +
                shell_coeffs[c0 + 9u] * (dz2 * dz);
    }

    psi = psi + radial * angular;
  }

  output[idx] = psi;
}
`;

/** Read the compact normalized basis + MO JSON snapshot from a loaded WASM module. */
export function readOrbitalBasis(wasmModule) {
  if (!wasmModule || typeof wasmModule._gqc_web_orbital_basis_json !== "function") {
    return null;
  }
  const ptr = wasmModule._gqc_web_orbital_basis_json();
  if (!ptr) return null;
  const text = wasmModule.UTF8ToString(ptr);
  if (!text || text === "null") return null;
  const parsed = JSON.parse(text);
  if (!parsed || !Number.isInteger(parsed.nao) || parsed.nao <= 0) return null;
  return parsed;
}

/**
 * Pack static atomic centers, Gaussian primitives, and shell metadata for GPU upload.
 * Reused across every MO selection within the same converged calculation.
 */
export function packBasisGeometryForGpu(basisJson) {
  if (!basisJson || !Array.isArray(basisJson.shells) || !Array.isArray(basisJson.aos)) {
    throw new Error("Invalid orbital basis snapshot.");
  }
  const {natom, nprimitive, nao, centers, primitives, shells} = basisJson;
  if (!natom || !nprimitive || !nao || centers.length !== 3 * natom || primitives.length !== 2 * nprimitive) {
    throw new Error("Malformed orbital basis dimensions.");
  }

  const centersF32 = new Float32Array(natom * 4);
  for (let a = 0; a < natom; a++) {
    centersF32[4 * a] = centers[3 * a];
    centersF32[4 * a + 1] = centers[3 * a + 1];
    centersF32[4 * a + 2] = centers[3 * a + 2];
    centersF32[4 * a + 3] = 0;
  }

  const primitivesF32 = new Float32Array(nprimitive * 2);
  for (let p = 0; p < 2 * nprimitive; p++) {
    primitivesF32[p] = primitives[p];
  }

  const nshell = shells.length;
  const shellMetaU32 = new Uint32Array(nshell * 8);
  const coeffOffsets = new Uint32Array(nshell);
  let totalShellCoeffs = 0;
  for (let s = 0; s < nshell; s++) {
    const sh = shells[s];
    if (sh.angularMomentum > 3) {
      throw new RangeError(`Shell ${s} has angular momentum ${sh.angularMomentum} > 3.`);
    }
    coeffOffsets[s] = totalShellCoeffs;
    shellMetaU32[8 * s] = sh.atom;
    shellMetaU32[8 * s + 1] = sh.angularMomentum;
    shellMetaU32[8 * s + 2] = sh.primitiveBegin;
    shellMetaU32[8 * s + 3] = sh.primitiveCount;
    shellMetaU32[8 * s + 4] = totalShellCoeffs;
    totalShellCoeffs += cartesianCount(sh.angularMomentum);
  }

  return {
    natom,
    nprimitive,
    nao,
    nshell,
    totalShellCoeffs,
    coeffOffsets,
    centersF32,
    primitivesF32,
    shellMetaU32,
  };
}

/**
 * Contract MO coefficients C_mu with each AO's normalized spherical-to-Cartesian
 * expansion weights in FP64, producing flat per-shell CCA Cartesian coefficients.
 */
export function contractMoShellCoefficients(basisJson, spin, moIndex, packedGeometry = packBasisGeometryForGpu(basisJson)) {
  const channel = basisJson.channels?.[spin];
  if (!channel) throw new RangeError(`Invalid spin channel ${spin}.`);
  const {nao, shells, aos} = basisJson;
  if (!Number.isInteger(moIndex) || moIndex < 0 || moIndex >= nao) {
    throw new RangeError(`Invalid orbital index ${moIndex} for nao=${nao}.`);
  }

  const moOffset = moIndex * nao;
  const coeffsF64 = new Float64Array(packedGeometry.totalShellCoeffs);

  for (let s = 0; s < shells.length; s++) {
    const sh = shells[s];
    const baseOffset = packedGeometry.coeffOffsets[s];
    for (let k = 0; k < sh.aoCount; k++) {
      const aoIndex = sh.aoBegin + k;
      const moCoeff = channel.moVectors[moOffset + aoIndex];
      if (moCoeff === 0) continue;
      const terms = aos[aoIndex].terms;
      for (let t = 0; t < terms.length; t++) {
        const [lx, ly, lz, weight] = terms[t];
        const cartIdx = cartesianComponentIndex(lx, ly, lz);
        coeffsF64[baseOffset + cartIdx] += moCoeff * weight;
      }
    }
  }

  const coeffsF32 = new Float32Array(coeffsF64.length);
  for (let i = 0; i < coeffsF64.length; i++) {
    coeffsF32[i] = Math.fround(coeffsF64[i]);
  }
  return {coeffsF64, coeffsF32};
}

/**
 * Pure-JS FP64 reference mirror of the shell-contracted orbital evaluator.
 * Used to verify exact algebraic/normalization/ordering parity (< 1e-12) against
 * WASM FP64 gqc_web_sample_orbital across s, p, d, and f shells.
 */
export function evaluateOrbitalGridFp64Reference(basisJson, spin, moIndex, {originBohr, stepBohr, sizes}) {
  const packed = packBasisGeometryForGpu(basisJson);
  const {coeffsF64} = contractMoShellCoefficients(basisJson, spin, moIndex, packed);
  const [nx, ny, nz] = sizes;
  const total = nx * ny * nz;
  const nyNz = ny * nz;
  const out = new Float64Array(total);
  const {centers, primitives, shells} = basisJson;

  for (let idx = 0; idx < total; idx++) {
    const ix = Math.floor(idx / nyNz);
    const iy = Math.floor(idx / nz) % ny;
    const iz = idx % nz;
    const px = originBohr[0] + ix * stepBohr;
    const py = originBohr[1] + iy * stepBohr;
    const pz = originBohr[2] + iz * stepBohr;

    let psi = 0;
    for (let s = 0; s < shells.length; s++) {
      const sh = shells[s];
      const a3 = 3 * sh.atom;
      const dx = px - centers[a3];
      const dy = py - centers[a3 + 1];
      const dz = pz - centers[a3 + 2];
      const r2 = dx * dx + dy * dy + dz * dz;

      let radial = 0;
      const pEnd = sh.primitiveBegin + sh.primitiveCount;
      for (let p = sh.primitiveBegin; p < pEnd; p++) {
        const alpha = primitives[2 * p];
        const coeff = primitives[2 * p + 1];
        const term = coeff * Math.exp(-alpha * r2);
        if (term !== 0) radial += term;
      }
      if (radial === 0) continue;

      const c0 = packed.coeffOffsets[s];
      let angular = 0;
      if (sh.angularMomentum === 0) {
        angular = coeffsF64[c0];
      } else if (sh.angularMomentum === 1) {
        angular = coeffsF64[c0] * dx + coeffsF64[c0 + 1] * dy + coeffsF64[c0 + 2] * dz;
      } else if (sh.angularMomentum === 2) {
        const dx2 = dx * dx, dy2 = dy * dy, dz2 = dz * dz;
        angular =
          coeffsF64[c0] * dx2 +
          coeffsF64[c0 + 1] * (dx * dy) +
          coeffsF64[c0 + 2] * (dx * dz) +
          coeffsF64[c0 + 3] * dy2 +
          coeffsF64[c0 + 4] * (dy * dz) +
          coeffsF64[c0 + 5] * dz2;
      } else {
        const dx2 = dx * dx, dy2 = dy * dy, dz2 = dz * dz;
        angular =
          coeffsF64[c0] * (dx2 * dx) +
          coeffsF64[c0 + 1] * (dx2 * dy) +
          coeffsF64[c0 + 2] * (dx2 * dz) +
          coeffsF64[c0 + 3] * (dx * dy2) +
          coeffsF64[c0 + 4] * (dx * dy * dz) +
          coeffsF64[c0 + 5] * (dx * dz2) +
          coeffsF64[c0 + 6] * (dy2 * dy) +
          coeffsF64[c0 + 7] * (dy2 * dz) +
          coeffsF64[c0 + 8] * (dy * dz2) +
          coeffsF64[c0 + 9] * (dz2 * dz);
      }
      psi += radial * angular;
    }
    out[idx] = psi;
  }
  return out;
}

/**
 * Pure-JS FP32 (Math.fround) line-for-line mirror of ORBITAL_SAMPLE_WGSL.
 * Verifies exact WGSL shader FP32 math parity against WASM FP64 without requiring
 * a headless GPU driver in CI/Node environments.
 */
export function evaluateOrbitalGridFp32Reference(basisJson, spin, moIndex, {originBohr, stepBohr, sizes}) {
  const f = Math.fround;
  const packed = packBasisGeometryForGpu(basisJson);
  const {coeffsF32} = contractMoShellCoefficients(basisJson, spin, moIndex, packed);
  const [nx, ny, nz] = sizes;
  const total = nx * ny * nz;
  const nyNz = ny * nz;
  const out = new Float32Array(total);
  const ox = f(originBohr[0]), oy = f(originBohr[1]), oz = f(originBohr[2]);
  const step = f(stepBohr);
  const {centersF32, primitivesF32, shellMetaU32, nshell} = packed;

  for (let idx = 0; idx < total; idx++) {
    const ix = Math.floor(idx / nyNz);
    const iy = Math.floor(idx / nz) % ny;
    const iz = idx % nz;
    const px = f(ox + f(f(ix) * step));
    const py = f(oy + f(f(iy) * step));
    const pz = f(oz + f(f(iz) * step));

    let psi = f(0);
    for (let s = 0; s < nshell; s++) {
      const atom = shellMetaU32[8 * s];
      const l = shellMetaU32[8 * s + 1];
      const primBegin = shellMetaU32[8 * s + 2];
      const primCount = shellMetaU32[8 * s + 3];
      const c0 = shellMetaU32[8 * s + 4];

      const dx = f(px - centersF32[4 * atom]);
      const dy = f(py - centersF32[4 * atom + 1]);
      const dz = f(pz - centersF32[4 * atom + 2]);
      const r2 = f(f(f(dx * dx) + f(dy * dy)) + f(dz * dz));

      let radial = f(0);
      const pEnd = primBegin + primCount;
      for (let p = primBegin; p < pEnd; p++) {
        const alpha = primitivesF32[2 * p];
        const coeff = primitivesF32[2 * p + 1];
        const arg = f(-alpha * r2);
        if (arg > -87.0) {
          radial = f(radial + f(coeff * f(Math.exp(arg))));
        }
      }
      if (radial === 0) continue;

      let angular = f(0);
      if (l === 0) {
        angular = coeffsF32[c0];
      } else if (l === 1) {
        angular = f(
          f(f(coeffsF32[c0] * dx) + f(coeffsF32[c0 + 1] * dy)) +
          f(coeffsF32[c0 + 2] * dz),
        );
      } else if (l === 2) {
        const dx2 = f(dx * dx), dy2 = f(dy * dy), dz2 = f(dz * dz);
        angular = f(
          f(f(f(f(f(coeffsF32[c0] * dx2) + f(coeffsF32[c0 + 1] * f(dx * dy))) +
              f(coeffsF32[c0 + 2] * f(dx * dz))) +
              f(coeffsF32[c0 + 3] * dy2)) +
              f(coeffsF32[c0 + 4] * f(dy * dz))) +
          f(coeffsF32[c0 + 5] * dz2),
        );
      } else {
        const dx2 = f(dx * dx), dy2 = f(dy * dy), dz2 = f(dz * dz);
        angular = f(
          f(f(f(f(f(f(f(f(f(coeffsF32[c0] * f(dx2 * dx)) +
              f(coeffsF32[c0 + 1] * f(dx2 * dy))) +
              f(coeffsF32[c0 + 2] * f(dx2 * dz))) +
              f(coeffsF32[c0 + 3] * f(dx * dy2))) +
              f(coeffsF32[c0 + 4] * f(f(dx * dy) * dz))) +
              f(coeffsF32[c0 + 5] * f(dx * dz2))) +
              f(coeffsF32[c0 + 6] * f(dy2 * dy))) +
              f(coeffsF32[c0 + 7] * f(dy2 * dz))) +
              f(coeffsF32[c0 + 8] * f(dy * dz2))) +
          f(coeffsF32[c0 + 9] * f(dz2 * dz)),
        );
      }
      psi = f(psi + f(radial * angular));
    }
    out[idx] = psi;
  }
  return out;
}

/**
 * Stateful WebGPU orbital volume sampler caching the compute pipeline and static
 * basis buffers across multiple MO selections within the same calculation.
 */
export class WebGpuOrbitalSampler {
  constructor(deviceHandle) {
    if (!deviceHandle?.device || deviceHandle.lost) {
      throw new Error("WebGpuOrbitalSampler requires an active WebGPU device handle.");
    }
    this.deviceHandle = deviceHandle;
    this.device = deviceHandle.device;
    this.pipeline = null;
    this.basisKey = null;
    this.basisJson = null;
    this.packedGeometry = null;
    this.gpuBuffers = null;
    this.outputCapacity = 0;
    this.outputBuffer = null;
    this.readbackBuffer = null;
    this.paramsBuffer = null;
    this.uploadCount = 0;
    this.dispatchCount = 0;
  }

  _ensurePipeline() {
    if (this.pipeline) return this.pipeline;
    const module = this.device.createShaderModule({
      label: "generativeqc-orbital-sample-wgsl",
      code: ORBITAL_SAMPLE_WGSL,
    });
    this.pipeline = this.device.createComputePipeline({
      label: "generativeqc-orbital-sample-pipeline",
      layout: "auto",
      compute: {module, entryPoint: "sample_orbital"},
    });
    return this.pipeline;
  }

  _createStorageBuffer(typedArray, label) {
    const byteLength = Math.max(4, Math.ceil(typedArray.byteLength / 4) * 4);
    if (!this.deviceHandle.fitsStorageBuffer(byteLength)) {
      throw new Error(`Storage buffer ${label} (${byteLength} B) exceeds WebGPU device limits.`);
    }
    const usage = (globalThis.GPUBufferUsage?.STORAGE ?? BUFFER_USAGE.STORAGE) |
      (globalThis.GPUBufferUsage?.COPY_DST ?? BUFFER_USAGE.COPY_DST);
    const buffer = this.device.createBuffer({label, size: byteLength, usage});
    this.device.queue.writeBuffer(buffer, 0, typedArray);
    return buffer;
  }

  _releaseBasisBuffers() {
    if (!this.gpuBuffers) return;
    this.gpuBuffers.centers.destroy?.();
    this.gpuBuffers.primitives.destroy?.();
    this.gpuBuffers.shells.destroy?.();
    this.gpuBuffers.coeffs.destroy?.();
    this.gpuBuffers = null;
  }

  _ensureOutputBuffers(count) {
    if (this.outputCapacity >= count && this.outputBuffer && this.readbackBuffer) return;
    const bytes = Math.max(4, count * 4);
    if (!this.deviceHandle.fitsStorageBuffer(bytes)) {
      throw new Error(`Orbital grid buffer (${bytes} B) exceeds WebGPU device limits.`);
    }
    this.outputBuffer?.destroy?.();
    this.readbackBuffer?.destroy?.();
    const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
    this.outputBuffer = this.device.createBuffer({
      label: "orbital-output",
      size: bytes,
      usage: u.STORAGE | u.COPY_SRC,
    });
    this.readbackBuffer = this.device.createBuffer({
      label: "orbital-readback",
      size: bytes,
      usage: u.MAP_READ | u.COPY_DST,
    });
    this.outputCapacity = count;
  }

  /** Upload static centers, primitives, and shell metadata once per converged calculation. */
  uploadBasis(basisJson, basisKey = Symbol("basis")) {
    if (this.deviceHandle.lost) throw new Error("WebGPU device is lost.");
    if (this.basisKey === basisKey && this.gpuBuffers) return this.packedGeometry;

    this._releaseBasisBuffers();
    const packed = packBasisGeometryForGpu(basisJson);
    const centers = this._createStorageBuffer(packed.centersF32, "orbital-centers");
    const primitives = this._createStorageBuffer(packed.primitivesF32, "orbital-primitives");
    const shells = this._createStorageBuffer(packed.shellMetaU32, "orbital-shells");
    const coeffs = this._createStorageBuffer(
      new Float32Array(Math.max(1, packed.totalShellCoeffs)),
      "orbital-shell-coeffs",
    );

    if (!this.paramsBuffer) {
      const u = globalThis.GPUBufferUsage ?? BUFFER_USAGE;
      this.paramsBuffer = this.device.createBuffer({
        label: "orbital-grid-params",
        size: 32,
        usage: u.UNIFORM | u.COPY_DST,
      });
    }

    this.basisKey = basisKey;
    this.basisJson = basisJson;
    this.packedGeometry = packed;
    this.gpuBuffers = {centers, primitives, shells, coeffs};
    this.uploadCount++;
    return packed;
  }

  /**
   * Sample one canonical MO across a 3D orthogonal grid (origin/step in Å, matching engine.mjs).
   * Returns the exact volume object shape expected by marching-cubes.mjs and webgl-view.mjs.
   */
  async sample(spin, moIndex, {origin, step, sizes}, {numbers, coordinates, outputPrecision = "f32"} = {}) {
    if (this.deviceHandle.lost) throw new Error("WebGPU device is lost.");
    if (!this.basisJson || !this.packedGeometry || !this.gpuBuffers) {
      throw new Error("No orbital basis uploaded to WebGpuOrbitalSampler.");
    }
    const [nx, ny, nz] = sizes;
    const count = nx * ny * nz;
    if (sizes.length !== 3 || sizes.some(s => !Number.isInteger(s) || s < 2 || s > 64)) {
      throw new RangeError("Invalid orbital grid dimensions.");
    }
    const workgroups = Math.ceil(count / ORBITAL_WORKGROUP_SIZE);
    if (!this.deviceHandle.fitsWorkgroups(workgroups, 1, 1)) {
      throw new Error(`Workgroup count ${workgroups} exceeds WebGPU device limits.`);
    }

    const pipeline = this._ensurePipeline();
    this._ensureOutputBuffers(count);

    const {coeffsF32} = contractMoShellCoefficients(this.basisJson, spin, moIndex, this.packedGeometry);
    this.device.queue.writeBuffer(this.gpuBuffers.coeffs, 0, coeffsF32);

    const paramBuf = new ArrayBuffer(32);
    const paramF32 = new Float32Array(paramBuf, 0, 4);
    const paramU32 = new Uint32Array(paramBuf, 16, 4);
    paramF32[0] = origin[0] / ANGSTROM_PER_BOHR;
    paramF32[1] = origin[1] / ANGSTROM_PER_BOHR;
    paramF32[2] = origin[2] / ANGSTROM_PER_BOHR;
    paramF32[3] = step / ANGSTROM_PER_BOHR;
    paramU32[0] = nx;
    paramU32[1] = ny;
    paramU32[2] = nz;
    paramU32[3] = this.packedGeometry.nshell;
    this.device.queue.writeBuffer(this.paramsBuffer, 0, paramBuf);

    const bindGroup = this.device.createBindGroup({
      label: "orbital-sample-bind-group",
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        {binding: 0, resource: {buffer: this.paramsBuffer}},
        {binding: 1, resource: {buffer: this.gpuBuffers.centers}},
        {binding: 2, resource: {buffer: this.gpuBuffers.primitives}},
        {binding: 3, resource: {buffer: this.gpuBuffers.shells}},
        {binding: 4, resource: {buffer: this.gpuBuffers.coeffs}},
        {binding: 5, resource: {buffer: this.outputBuffer}},
      ],
    });

    const encoder = this.device.createCommandEncoder({label: "orbital-sample-encoder"});
    const pass = encoder.beginComputePass({label: "orbital-sample-pass"});
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroups, 1, 1);
    pass.end();
    encoder.copyBufferToBuffer(this.outputBuffer, 0, this.readbackBuffer, 0, count * 4);
    this.device.queue.submit([encoder.finish()]);
    this.dispatchCount++;

    const mapModeRead = globalThis.GPUMapMode?.READ ?? MAP_MODE_READ;
    await this.readbackBuffer.mapAsync(mapModeRead, 0, count * 4);
    let values;
    try {
      const mapped = new Float32Array(this.readbackBuffer.getMappedRange(0, count * 4));
      values = outputPrecision === "f64" ? Float64Array.from(mapped) : new Float32Array(mapped);
    } finally {
      this.readbackBuffer.unmap();
    }

    let maximum = 0;
    let minimum = 0;
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      if (!Number.isFinite(v)) {
        throw new Error("WebGPU orbital evaluator produced a non-finite value.");
      }
      if (v > maximum) maximum = v;
      if (v < minimum) minimum = v;
    }
    if (maximum === 0 && minimum === 0) {
      throw new Error("The orbital is zero on this preview grid.");
    }

    return {
      numbers,
      coordinates,
      origin,
      sizes,
      axes: [[step, 0, 0], [0, step, 0], [0, 0, step]],
      values,
      maximum,
      minimum,
      backend: "webgpu",
    };
  }

  destroy() {
    this._releaseBasisBuffers();
    this.outputBuffer?.destroy?.();
    this.readbackBuffer?.destroy?.();
    this.paramsBuffer?.destroy?.();
    this.outputBuffer = null;
    this.readbackBuffer = null;
    this.paramsBuffer = null;
    this.outputCapacity = 0;
    this.basisKey = null;
    this.basisJson = null;
    this.packedGeometry = null;
  }
}
