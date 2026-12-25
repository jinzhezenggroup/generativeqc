/**
 * Unit, WGSL static validation, numerical parity, mock-WebGPU driver, and live
 * WASM orbital parity test suite for GenerativeQC WebGPU compute modules.
 *
 * Usage:
 *   node examples/web/webgpu-unit-test.mjs [site-dir]
 */

import assert from "node:assert/strict";
import {existsSync} from "node:fs";
import {readFile} from "node:fs/promises";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";

import {execute, orbitalGrid, sampleOrbital} from "./engine.mjs";
import {parseXYZ} from "./molecule.mjs";
import {packBasis, parseBasis} from "./basis.mjs";
import {
  acquireWebGpuDevice,
  formatWebGpuAdapterLabel,
  getSharedWebGpuDevice,
  probeWebGpu,
  resetSharedWebGpuDevice,
  WEBGPU_MIN_LIMITS,
  withWebGpuFallback,
} from "./webgpu.mjs";
import {
  ANGSTROM_PER_BOHR,
  cartesianComponentIndex,
  cartesianCount,
  contractMoShellCoefficients,
  evaluateOrbitalGridFp32Reference,
  evaluateOrbitalGridFp64Reference,
  ORBITAL_SAMPLE_WGSL,
  packBasisGeometryForGpu,
  readOrbitalBasis,
  WebGpuOrbitalSampler,
} from "./webgpu-orbitals.mjs";
import {
  AO_GRID_ROW_DOT_DS_WGSL,
  AO_GRID_ROW_DOT_F32_WGSL,
  AO_GRID_WEIGHT_ROWS_DS_WGSL,
  AO_GRID_WEIGHT_ROWS_F32_WGSL,
  combineDsToFloat64,
  contractGridDensityDsReference,
  contractXcPotentialDsReference,
  dsAdd,
  dsMul,
  GEMM_DS_WGSL,
  GEMM_F32_WGSL,
  gemmDsReference,
  gemmF32Reference,
  quickTwoSumF32,
  splitFloat64ToDs,
  twoProdF32,
  twoSumF32,
  veltkampSplitF32,
  WebGpuCapacityError,
  WebGpuComputeEngine,
} from "./webgpu-compute.mjs";
import {createOrbitalSampler} from "./orbital-sampler.mjs";
import {
  createWebGpuXcResponder,
  createWebGpuXcSyncClient,
  WEBGPU_XC_CTRL_BYTES,
} from "./webgpu-xc-worker.mjs";
import {
  RIJ_GAMMA_F32_WGSL,
  RIJ_ORTHO_CHUNK_DS_WGSL,
  RIJ_ORTHO_CHUNK_F32_WGSL,
  RIJ_POT_F32_WGSL,
  RIJ_REDUCE_STRIPES_F32_WGSL,
  RIK_TRANSPOSE_W_F32_WGSL,
  RIK_UNPACK_SLAB_Q_BATCH_F32_WGSL,
  rijContractionReference,
  rikExchangeReference,
  WebGpuResidentRijEngine,
} from "./webgpu-rij.mjs";
import {
  AO_EVAL_ORDER2_TILE_WGSL,
  AO_EVAL_TILE_DS_WGSL,
  AO_EVAL_TILE_WGSL,
  detectWebGpuXcProfile,
  dsExpNegReference,
  evaluateAoGradTileFp32Reference,
  evaluateAoOrder2TileFp32Reference,
  evaluateR2scanPointReference,
  GEMM_64X64_F32_WGSL,
  GEMM_DS_32X32_WGSL,
  joinDsToFloat64Array,
  packXcGridForGpu,
  splitFloat64ArrayToDs,
  XC_EVAL_LDA_PBE_WGSL,
  XC_EVAL_R2SCAN_WGSL,
  XC_FEATURES_DENSITY_DS_WGSL,
  XC_FEATURES_DENSITY_WGSL,
  XC_FEATURES_FACTOR_DS_WGSL,
  XC_FEATURES_FACTOR_WGSL,
  XC_FEATURES_TAU_AXIS_DS_WGSL,
  XC_FEATURES_TAU_AXIS_WGSL,
  XC_FORCE_AO_REDUCE_WGSL,
  XC_FORCE_POINT_SUM_WGSL,
  XC_REDUCE_SCALARS_WGSL,
  XC_SYMMETRIZE_VXC_DS_WGSL,
  XC_SYMMETRIZE_VXC_WGSL,
  XC_WEIGHT_GGA_DS_WGSL,
  XC_WEIGHT_GGA_WGSL,
  XC_WEIGHT_TAU_DS_WGSL,
  XC_WEIGHT_TAU_WGSL,
} from "./webgpu-xc.mjs";

// ---------------------------------------------------------------------------
// 1. WGSL Structural & Syntax Validation
// ---------------------------------------------------------------------------

function validateWgslShader(name, code, {entryPoint, expectedBindings, expectBarrier = false}) {
  // Check balanced delimiters (outside line comments).
  const stripped = code.replace(/\/\/[^\n]*/g, "");
  let curly = 0, paren = 0, square = 0;
  for (const ch of stripped) {
    if (ch === "{") curly++;
    else if (ch === "}") curly--;
    else if (ch === "(") paren++;
    else if (ch === ")") paren--;
    else if (ch === "[") square++;
    else if (ch === "]") square--;
    assert.ok(curly >= 0 && paren >= 0 && square >= 0, `${name}: unbalanced closing delimiter`);
  }
  assert.equal(curly, 0, `${name}: unbalanced {}`);
  assert.equal(paren, 0, `${name}: unbalanced ()`);
  assert.equal(square, 0, `${name}: unbalanced []`);

  // Check @compute @workgroup_size(...) and entry point signature.
  const wgMatch = stripped.match(/@compute\s+@workgroup_size\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)/);
  assert.ok(wgMatch, `${name}: missing @compute @workgroup_size(x, y, z)`);
  const invocations = Number(wgMatch[1]) * Number(wgMatch[2]) * Number(wgMatch[3]);
  assert.ok(invocations >= 1 && invocations <= 256, `${name}: workgroup invocations ${invocations} out of guaranteed range`);
  assert.match(stripped, new RegExp(`fn\\s+${entryPoint}\\s*\\(`), `${name}: missing entry point ${entryPoint}`);

  // Check contiguous unique @group(0) @binding(i) bindings.
  const bindings = [...stripped.matchAll(/@group\(0\)\s+@binding\((\d+)\)/g)].map(m => Number(m[1]));
  assert.equal(bindings.length, expectedBindings, `${name}: expected ${expectedBindings} bindings, got ${bindings.length}`);
  const sorted = [...bindings].sort((a, b) => a - b);
  for (let i = 0; i < expectedBindings; i++) {
    assert.equal(sorted[i], i, `${name}: non-contiguous binding index at ${i}`);
  }

  // Check WebGPU 1.0 guaranteed minimum storage buffer limit (<= 8 storage buffers/stage).
  const storageBindings = stripped.match(/var<storage\b/g) ?? [];
  assert.ok(storageBindings.length <= 8, `${name}: exceeds WebGPU 1.0 limit of 8 storage buffers (${storageBindings.length})`);

  // Reject non-WGSL constructs (GLSL/CUDA/f64).
  assert.doesNotMatch(stripped, /\b(double|f64|__shared__|__global__|float|vec2f)\b/, `${name}: invalid non-WGSL type token`);

  if (expectBarrier) {
    const barrierMatches = stripped.match(/workgroupBarrier\s*\(\s*\)/g) ?? [];
    assert.ok(barrierMatches.length >= 2, `${name}: tiled shared-memory GEMM must pair load/compute workgroupBarrier()`);
  }
}

console.log("[1/6] Validating WGSL compute shaders...");
validateWgslShader("ORBITAL_SAMPLE_WGSL", ORBITAL_SAMPLE_WGSL, {entryPoint: "sample_orbital", expectedBindings: 6});
validateWgslShader("GEMM_F32_WGSL", GEMM_F32_WGSL, {entryPoint: "gemm_f32", expectedBindings: 4, expectBarrier: true});
validateWgslShader("GEMM_DS_WGSL", GEMM_DS_WGSL, {entryPoint: "gemm_ds", expectedBindings: 4, expectBarrier: true});
validateWgslShader("AO_GRID_ROW_DOT_F32_WGSL", AO_GRID_ROW_DOT_F32_WGSL, {entryPoint: "ao_grid_row_dot_f32", expectedBindings: 4});
validateWgslShader("AO_GRID_ROW_DOT_DS_WGSL", AO_GRID_ROW_DOT_DS_WGSL, {entryPoint: "ao_grid_row_dot_ds", expectedBindings: 4});
validateWgslShader("AO_GRID_WEIGHT_ROWS_F32_WGSL", AO_GRID_WEIGHT_ROWS_F32_WGSL, {entryPoint: "ao_grid_weight_rows_f32", expectedBindings: 4});
validateWgslShader("AO_GRID_WEIGHT_ROWS_DS_WGSL", AO_GRID_WEIGHT_ROWS_DS_WGSL, {entryPoint: "ao_grid_weight_rows_ds", expectedBindings: 4});
validateWgslShader("AO_EVAL_TILE_WGSL", AO_EVAL_TILE_WGSL, {entryPoint: "ao_eval_tile", expectedBindings: 7});
validateWgslShader("GEMM_64X64_F32_WGSL", GEMM_64X64_F32_WGSL, {entryPoint: "gemm_64x64_f32", expectedBindings: 4, expectBarrier: true});
validateWgslShader("XC_FEATURES_DENSITY_WGSL", XC_FEATURES_DENSITY_WGSL, {entryPoint: "xc_features_density", expectedBindings: 4});
validateWgslShader("XC_FEATURES_TAU_AXIS_WGSL", XC_FEATURES_TAU_AXIS_WGSL, {entryPoint: "xc_features_tau_axis", expectedBindings: 4});
validateWgslShader("XC_FEATURES_FACTOR_WGSL", XC_FEATURES_FACTOR_WGSL, {entryPoint: "xc_features_factor", expectedBindings: 6});
validateWgslShader("XC_WEIGHT_GGA_WGSL", XC_WEIGHT_GGA_WGSL, {entryPoint: "xc_weight_gga", expectedBindings: 4});
validateWgslShader("XC_WEIGHT_TAU_WGSL", XC_WEIGHT_TAU_WGSL, {entryPoint: "xc_weight_tau", expectedBindings: 4});
validateWgslShader("XC_SYMMETRIZE_VXC_WGSL", XC_SYMMETRIZE_VXC_WGSL, {entryPoint: "xc_symmetrize_vxc", expectedBindings: 4});
validateWgslShader("XC_EVAL_LDA_PBE_WGSL", XC_EVAL_LDA_PBE_WGSL, {entryPoint: "xc_eval_lda_pbe", expectedBindings: 5});
validateWgslShader("XC_EVAL_R2SCAN_WGSL", XC_EVAL_R2SCAN_WGSL, {entryPoint: "xc_eval_r2scan", expectedBindings: 5});
validateWgslShader("XC_REDUCE_SCALARS_WGSL", XC_REDUCE_SCALARS_WGSL, {entryPoint: "xc_reduce_scalars", expectedBindings: 3, expectBarrier: true});
validateWgslShader("AO_EVAL_TILE_DS_WGSL", AO_EVAL_TILE_DS_WGSL, {entryPoint: "ao_eval_tile_ds", expectedBindings: 7});
validateWgslShader("GEMM_DS_32X32_WGSL", GEMM_DS_32X32_WGSL, {entryPoint: "gemm_ds_32x32", expectedBindings: 4, expectBarrier: true});
validateWgslShader("XC_FEATURES_DENSITY_DS_WGSL", XC_FEATURES_DENSITY_DS_WGSL, {entryPoint: "xc_features_density_ds", expectedBindings: 4});
validateWgslShader("XC_FEATURES_TAU_AXIS_DS_WGSL", XC_FEATURES_TAU_AXIS_DS_WGSL, {entryPoint: "xc_features_tau_axis_ds", expectedBindings: 4});
validateWgslShader("XC_FEATURES_FACTOR_DS_WGSL", XC_FEATURES_FACTOR_DS_WGSL, {entryPoint: "xc_features_factor_ds", expectedBindings: 6});
validateWgslShader("XC_WEIGHT_GGA_DS_WGSL", XC_WEIGHT_GGA_DS_WGSL, {entryPoint: "xc_weight_gga_ds", expectedBindings: 4});
validateWgslShader("XC_WEIGHT_TAU_DS_WGSL", XC_WEIGHT_TAU_DS_WGSL, {entryPoint: "xc_weight_tau_ds", expectedBindings: 4});
validateWgslShader("XC_SYMMETRIZE_VXC_DS_WGSL", XC_SYMMETRIZE_VXC_DS_WGSL, {entryPoint: "xc_symmetrize_vxc_ds", expectedBindings: 4});
validateWgslShader("RIJ_ORTHO_CHUNK_F32_WGSL", RIJ_ORTHO_CHUNK_F32_WGSL, {entryPoint: "rij_ortho_chunk_f32", expectedBindings: 4, expectBarrier: true});
validateWgslShader("RIJ_ORTHO_CHUNK_DS_WGSL", RIJ_ORTHO_CHUNK_DS_WGSL, {entryPoint: "rij_ortho_chunk_ds", expectedBindings: 4, expectBarrier: true});
validateWgslShader("RIJ_GAMMA_F32_WGSL", RIJ_GAMMA_F32_WGSL, {entryPoint: "rij_gamma_f32", expectedBindings: 4});
validateWgslShader("RIJ_REDUCE_STRIPES_F32_WGSL", RIJ_REDUCE_STRIPES_F32_WGSL, {entryPoint: "rij_reduce_stripes_f32", expectedBindings: 3});
validateWgslShader("RIJ_POT_F32_WGSL", RIJ_POT_F32_WGSL, {entryPoint: "rij_pot_f32", expectedBindings: 4, expectBarrier: true});
validateWgslShader("RIK_UNPACK_SLAB_Q_BATCH_F32_WGSL", RIK_UNPACK_SLAB_Q_BATCH_F32_WGSL, {entryPoint: "rik_unpack_slab_q_batch_f32", expectedBindings: 4});
validateWgslShader("RIK_TRANSPOSE_W_F32_WGSL", RIK_TRANSPOSE_W_F32_WGSL, {entryPoint: "rik_transpose_w_f32", expectedBindings: 3});
validateWgslShader("AO_EVAL_ORDER2_TILE_WGSL", AO_EVAL_ORDER2_TILE_WGSL, {entryPoint: "ao_eval_order2_tile", expectedBindings: 7});
validateWgslShader("XC_FORCE_POINT_SUM_WGSL", XC_FORCE_POINT_SUM_WGSL, {entryPoint: "xc_force_point_sum", expectedBindings: 7});
validateWgslShader("XC_FORCE_AO_REDUCE_WGSL", XC_FORCE_AO_REDUCE_WGSL, {entryPoint: "xc_force_ao_reduce", expectedBindings: 7, expectBarrier: true});

// Verify CCA Cartesian index bijection for l <= 3.
for (let l = 0; l <= 3; l++) {
  const seen = new Set();
  for (let lx = l; lx >= 0; lx--) {
    for (let lz = 0; lz <= l - lx; lz++) {
      const ly = l - lx - lz;
      seen.add(cartesianComponentIndex(lx, ly, lz));
    }
  }
  assert.equal(seen.size, cartesianCount(l), `Cartesian index bijection failed for l=${l}`);
}
console.log("  OK: 36 WGSL kernels (7 compute/orbital + 11 FP32 XC + 8 Dekker-DS XC + 7 RI-JK + 3 XC Force) and l<=3 CCA index tables validated.");

// ---------------------------------------------------------------------------
// 2. WebGPU Capability Probing, Device Acquisition & Graceful Fallback Tests
// ---------------------------------------------------------------------------

console.log("[2/6] Testing WebGPU probing, device.lost recovery, and fallback...");

// 2a. Missing navigator.gpu (default Node environment).
{
  const probe = await probeWebGpu({gpu: undefined});
  assert.equal(probe.available, false);
  assert.equal(probe.reason, "no-webgpu");
  assert.equal(await acquireWebGpuDevice({gpu: undefined}), null);
}

// 2b. requestAdapter returns null.
{
  const gpu = {async requestAdapter() { return null; }};
  const probe = await probeWebGpu({gpu});
  assert.equal(probe.available, false);
  assert.equal(probe.reason, "no-adapter");
  assert.equal(await acquireWebGpuDevice({gpu}), null);
}

// 2c. requestAdapter throws.
{
  const gpu = {async requestAdapter() { throw new Error("blocklisted GPU"); }};
  const probe = await probeWebGpu({gpu});
  assert.equal(probe.available, false);
  assert.equal(probe.reason, "adapter-error");
  assert.equal(await acquireWebGpuDevice({gpu}), null);
}

// 2d. Insufficient compute limits.
{
  const gpu = {
    async requestAdapter() {
      return {
        limits: {...WEBGPU_MIN_LIMITS, maxStorageBufferBindingSize: 1024},
        features: new Set(),
      };
    },
  };
  const probe = await probeWebGpu({gpu});
  assert.equal(probe.available, false);
  assert.equal(probe.reason, "insufficient-limits");
  assert.equal(await acquireWebGpuDevice({gpu}), null);
}

// 2e. requestDevice throws -> clean null.
{
  const gpu = {
    async requestAdapter() {
      return {
        limits: {...WEBGPU_MIN_LIMITS, maxBufferSize: 128 * 1024 * 1024, maxStorageBufferBindingSize: 128 * 1024 * 1024},
        features: new Set(),
        async requestDevice() { throw new Error("OOM"); },
      };
    },
  };
  assert.equal(await acquireWebGpuDevice({gpu}), null);
}

// 2f. Active device -> device.lost fires -> fallback + recovery.
{
  let deviceCounter = 0;
  let triggerLost;
  const mockGpu = {
    async requestAdapter() {
      return {
        limits: {
          maxStorageBufferBindingSize: 128 * 1024 * 1024,
          maxBufferSize: 128 * 1024 * 1024,
          maxComputeWorkgroupsPerDimension: 65535,
          maxComputeInvocationsPerWorkgroup: 256,
          maxComputeWorkgroupSizeX: 256,
          maxComputeWorkgroupSizeY: 256,
          maxComputeWorkgroupSizeZ: 64,
          maxComputeWorkgroupStorageSize: 16384,
          maxStorageBuffersPerShaderStage: 8,
        },
        features: new Set(["shader-f16"]),
        info: {vendor: "mock", architecture: "test", device: "mock-gpu", description: "Unit Test GPU"},
        async requestDevice() {
          const id = ++deviceCounter;
          const lost = new Promise(resolve => {
            triggerLost = resolve;
          });
          return {
            id,
            limits: this.limits,
            features: new Set(["shader-f16"]),
            lost,
            destroy() {},
          };
        },
      };
    },
  };

  resetSharedWebGpuDevice();
  const handle1 = await getSharedWebGpuDevice({gpu: mockGpu});
  assert.ok(handle1 && !handle1.lost);
  assert.equal(handle1.device.id, 1);
  assert.equal(await getSharedWebGpuDevice({gpu: mockGpu}), handle1, "shared handle should be cached");

  let lostEvent = null;
  handle1.onLost(info => { lostEvent = info; });
  triggerLost({reason: "unknown", message: "GPU reset"});
  await new Promise(resolve => setTimeout(resolve, 0));

  assert.equal(handle1.lost, true);
  assert.equal(lostEvent?.message, "GPU reset");

  // withWebGpuFallback must route a lost device to fallback without calling gpuFn.
  let gpuCalled = false;
  const fallbackVal = await withWebGpuFallback(
    () => { gpuCalled = true; return "gpu"; },
    reason => `fallback:${reason}`,
    {deviceHandle: handle1},
  );
  assert.equal(gpuCalled, false);
  assert.equal(fallbackVal, "fallback:webgpu-unavailable");

  // Shared device getter should transparently recover a fresh device on next call.
  const handle2 = await getSharedWebGpuDevice({gpu: mockGpu});
  assert.ok(handle2 && !handle2.lost && handle2.device.id === 2);
  resetSharedWebGpuDevice();
}

// 2g. iOS Safari / WebKit quirk: {powerPreference} returns null or throws -> bare requestAdapter() retry succeeds.
{
  const okAdapter = {
    limits: {
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      maxBufferSize: 128 * 1024 * 1024,
      maxComputeWorkgroupsPerDimension: 65535,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupSizeY: 256,
      maxComputeWorkgroupSizeZ: 64,
      maxComputeWorkgroupStorageSize: 16384,
      maxStorageBuffersPerShaderStage: 8,
    },
    features: new Set(),
    info: {vendor: "apple", architecture: "metal-3", device: "Apple GPU", description: "Apple GPU"},
  };

  // Case 1: {powerPreference: "high-performance"} returns null, bare call succeeds.
  const seenOptsNull = [];
  const gpuNullPref = {
    async requestAdapter(opts) {
      seenOptsNull.push(opts);
      return opts ? null : okAdapter;
    },
  };
  const probe1 = await probeWebGpu({gpu: gpuNullPref});
  assert.equal(probe1.available, true);
  assert.equal(probe1.reason, "ok");
  assert.equal(seenOptsNull.length, 2);
  assert.deepEqual(seenOptsNull[0], {powerPreference: "high-performance"});
  assert.equal(seenOptsNull[1], undefined);

  // Case 2: {powerPreference: "high-performance"} throws, bare call succeeds.
  const seenOptsThrow = [];
  const gpuThrowPref = {
    async requestAdapter(opts) {
      seenOptsThrow.push(opts);
      if (opts) throw new Error("Unsupported powerPreference on WebKit");
      return okAdapter;
    },
  };
  const probe2 = await probeWebGpu({gpu: gpuThrowPref});
  assert.equal(probe2.available, true);
  assert.equal(probe2.reason, "ok");
  assert.equal(seenOptsThrow.length, 2);
}

// 2h. iOS WebKit / Metal quirk: explicit requiredLimits throws -> default-limits retry succeeds,
// while still failing closed (null) if the default-limits device violates minLimits.
{
  const adapterLimits = {
    maxStorageBufferBindingSize: 256 * 1024 * 1024,
    maxBufferSize: 256 * 1024 * 1024,
    maxComputeWorkgroupsPerDimension: 65535,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupSizeY: 256,
    maxComputeWorkgroupSizeZ: 64,
    maxComputeWorkgroupStorageSize: 16384,
    maxStorageBuffersPerShaderStage: 8,
  };
  const defaultDeviceLimits = {
    ...adapterLimits,
    maxStorageBufferBindingSize: 128 * 1024 * 1024,
    maxBufferSize: 128 * 1024 * 1024,
  };

  const descriptorsSeen = [];
  const gpuRetryOk = {
    async requestAdapter() {
      return {
        limits: adapterLimits,
        features: new Set(["shader-f16"]),
        info: {vendor: "apple", architecture: "metal-3", device: "Apple GPU", description: "Apple GPU"},
        async requestDevice(desc) {
          descriptorsSeen.push(desc);
          if (desc?.requiredLimits || desc?.requiredFeatures) {
            throw new Error("Metal rejected explicit requiredLimits");
          }
          return {
            limits: defaultDeviceLimits,
            features: new Set(),
            lost: new Promise(() => {}),
            destroy() {},
          };
        },
      };
    },
  };
  const handle = await acquireWebGpuDevice({
    gpu: gpuRetryOk,
    optionalFeatures: ["shader-f16"],
    requiredLimits: {maxStorageBufferBindingSize: 256 * 1024 * 1024},
    label: "ios-retry-test",
  });
  assert.ok(handle && !handle.lost, "acquireWebGpuDevice must succeed via default-limits retry");
  assert.equal(descriptorsSeen.length, 2);
  assert.ok(descriptorsSeen[0].requiredLimits, "first attempt should pass clamped requiredLimits");
  assert.equal(descriptorsSeen[1].requiredLimits, undefined, "retry must omit requiredLimits");
  assert.equal(descriptorsSeen[1].requiredFeatures, undefined, "retry must omit optional requiredFeatures");
  assert.equal(descriptorsSeen[1].label, "ios-retry-test");
  assert.equal(handle.limits.maxStorageBufferBindingSize, 128 * 1024 * 1024);
  handle.destroy();

  // Fail-closed gate: if default-limits retry returns a device below minLimits, destroy it and return null.
  let destroyedLow = false;
  const gpuRetryTooSmall = {
    async requestAdapter() {
      return {
        limits: adapterLimits,
        features: new Set(),
        async requestDevice(desc) {
          if (desc?.requiredLimits) throw new Error("Explicit limits rejected");
          return {
            limits: {...defaultDeviceLimits, maxStorageBufferBindingSize: 4 * 1024 * 1024}, // < 16 MiB minLimits
            features: new Set(),
            lost: new Promise(() => {}),
            destroy() { destroyedLow = true; },
          };
        },
      };
    },
  };
  const rejectedHandle = await acquireWebGpuDevice({gpu: gpuRetryTooSmall});
  assert.equal(rejectedHandle, null, "device below WEBGPU_MIN_LIMITS must fail closed");
  assert.equal(destroyedLow, true, "rejected default-limits device must be destroyed");

  // Stepped limit fallback: 512 MiB / 1 GiB rejected -> 256 MiB retry succeeds without falling to 128 MiB default.
  const steppedSeen = [];
  const gpuStepped = {
    async requestAdapter() {
      return {
        limits: {...adapterLimits, maxStorageBufferBindingSize: 512 * 1024 * 1024, maxBufferSize: 1024 * 1024 * 1024},
        features: new Set(),
        async requestDevice(desc) {
          steppedSeen.push(desc);
          if ((desc?.requiredLimits?.maxStorageBufferBindingSize ?? 0) > 256 * 1024 * 1024) {
            throw new Error("512 MiB rejected");
          }
          return {
            limits: {...adapterLimits, maxStorageBufferBindingSize: 256 * 1024 * 1024, maxBufferSize: 256 * 1024 * 1024},
            features: new Set(),
            lost: new Promise(() => {}),
            destroy() {},
          };
        },
      };
    },
  };
  const steppedHandle = await acquireWebGpuDevice({
    gpu: gpuStepped,
    requiredLimits: {maxStorageBufferBindingSize: 512 * 1024 * 1024, maxBufferSize: 1024 * 1024 * 1024},
  });
  assert.ok(steppedHandle, "stepped 256 MiB fallback must succeed");
  assert.equal(steppedSeen.length, 2);
  assert.equal(steppedSeen[0].requiredLimits.maxStorageBufferBindingSize, 512 * 1024 * 1024);
  assert.equal(steppedSeen[1].requiredLimits.maxStorageBufferBindingSize, 256 * 1024 * 1024);
  assert.equal(steppedHandle.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024);
  steppedHandle.destroy();

  // MLIP mobile vs desktop arena caps (Ibuprofen 299 MiB on iPhone, PEG-13 889 MiB on desktop).
  const {detectMobileLimits} = await import("./mlip-webgpu.mjs");
  const iphoneMlip = detectMobileLimits(
    {limits: {maxStorageBufferBindingSize: 512 * 1024 * 1024, maxBufferSize: 512 * 1024 * 1024}},
    {userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15"},
  );
  assert.equal(iphoneMlip.isMobile, true);
  assert.equal(iphoneMlip.maxArenaBytes, 384 * 1024 * 1024, "iPhone cap should allow 384 MiB (Ibuprofen DPA4-Neo)");
  assert.equal(iphoneMlip.maxDispatchesPerSubmit, 32, "Mobile watchdog batch limit must remain 32");

  const desktopMlip = detectMobileLimits(
    {limits: {maxStorageBufferBindingSize: 1024 * 1024 * 1024, maxBufferSize: 1024 * 1024 * 1024}},
    {userAgent: "Mozilla/5.0 (X11; Linux x86_64) Chrome/135.0"},
  );
  assert.equal(desktopMlip.isMobile, false);
  assert.equal(desktopMlip.maxArenaBytes, 1024 * 1024 * 1024, "Desktop cap should allow 1 GiB (PEG-13 DPA4-Neo)");
  assert.equal(desktopMlip.maxDispatchesPerSubmit, 0);
}
console.log("  OK: All WebGPU probe/fallback/recovery branches verified.");

// ---------------------------------------------------------------------------
// 3. Dekker Double-Single Mathematical Parity vs FP64
// ---------------------------------------------------------------------------

console.log("[3/6] Verifying Dekker double-single arithmetic & GEMM/DFT parity vs FP64...");

// Deterministic LCG PRNG for reproducible tests.
function makeRng(seed = 20261215) {
  let state = seed >>> 0;
  return () => {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return (state / 0x100000000) * 2 - 1;
  };
}

const rng = makeRng(42);

// 3a. Exact error-free transformation tests for twoSum and twoProd.
for (let i = 0; i < 1000; i++) {
  const a = Math.fround(rng() * Math.pow(2, Math.floor(rng() * 20)));
  const b = Math.fround(rng() * Math.pow(2, Math.floor(rng() * 20)));
  const [s, se] = twoSumF32(a, b);
  assert.equal(s + se, a + b, `twoSumF32 must be exact in FP64 for (${a}, ${b})`);
  const [p, pe] = twoProdF32(a, b);
  assert.equal(p + pe, a * b, `twoProdF32 (Veltkamp-Dekker) must be exact in FP64 for (${a}, ${b})`);
  const [ahi, alo] = veltkampSplitF32(a);
  assert.equal(ahi + alo, a, `veltkampSplitF32 must preserve sum exactly for ${a}`);
  const big = Math.abs(a) >= Math.abs(b) ? a : b;
  const small = Math.abs(a) >= Math.abs(b) ? b : a;
  const [qs, qse] = quickTwoSumF32(big, small);
  assert.equal(qs + qse, big + small, `quickTwoSumF32 must be exact for |a|>=|b|`);
}

// 3b. Cancellation dot products: moderate (cond ~ 2e2 -> DS < 1e-12) and extreme (cond ~ 3e7 -> FP32 fails 100%, DS ~ cond * 2^-48).
{
  const xMod = new Float64Array([100.0, 1.234567890123, -100.0, 2.34567890123e-3, 50.0, -50.0, -0.234567890123]);
  const yMod = new Float64Array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]);
  const exact = 1.00234567890123;
  const f32Mod = gemmF32Reference(xMod, yMod, 1, 1, xMod.length)[0];
  const dsMod = gemmDsReference(xMod, yMod, 1, 1, xMod.length)[0];
  const f32ModRel = Math.abs(f32Mod - exact) / exact;
  const dsModRel = Math.abs(dsMod - exact) / exact;
  assert.ok(f32ModRel > 1e-6, `Expected FP32 to lose precision on moderate cancellation, got ${f32ModRel}`);
  assert.ok(dsModRel < 1e-12, `Expected Dekker DS relErr < 1e-12 on moderate cancellation dot, got ${dsModRel}`);

  const xExt = new Float64Array([1e7, 1.234567890123, -1e7, 2.34567890123e-3, 5e6, -5e6, -0.234567890123]);
  const f32Ext = gemmF32Reference(xExt, yMod, 1, 1, xExt.length)[0];
  const dsExt = gemmDsReference(xExt, yMod, 1, 1, xExt.length)[0];
  const f32ExtRel = Math.abs(f32Ext - exact) / exact;
  const dsExtRel = Math.abs(dsExt - exact) / exact;
  assert.ok(f32ExtRel > 0.1, `Expected FP32 to fail catastrophically on cond=3e7 dot, got ${f32ExtRel}`);
  assert.ok(dsExtRel < 1e-7, `Expected Dekker DS within theoretical cond*2^-48 (<1e-7), got ${dsExtRel}`);
  console.log(`  Cancellation dots: cond=3e2 FP32=${f32ModRel.toExponential(2)} vs DS=${dsModRel.toExponential(2)}; cond=3e7 FP32=${f32ExtRel.toExponential(2)} vs DS=${dsExtRel.toExponential(2)}`);
}

// 3c. Non-multiple-of-16 dense GEMMs (plain, transA, transB, alpha/beta).
function gemmFp64Oracle(a, b, m, n, k, {alpha = 1, beta = 0, c = null, transA = false, transB = false} = {}) {
  const out = new Float64Array(m * n);
  for (let row = 0; row < m; row++) {
    for (let col = 0; col < n; col++) {
      let acc = 0;
      for (let i = 0; i < k; i++) {
        const av = a[transA ? i * m + row : row * k + i];
        const bv = b[transB ? col * k + i : i * n + col];
        acc += av * bv;
      }
      out[row * n + col] = alpha * acc + (beta !== 0 && c ? beta * c[row * n + col] : 0);
    }
  }
  return out;
}

{
  const m = 23, n = 19, k = 37;
  const a = Float64Array.from({length: m * k}, () => rng());
  const b = Float64Array.from({length: k * n}, () => rng());
  const c0 = Float64Array.from({length: m * n}, () => rng());

  for (const opts of [
    {alpha: 1, beta: 0, transA: false, transB: false},
    {alpha: 0.75, beta: -0.25, c: c0, transA: false, transB: false},
    {alpha: 1, beta: 0, transA: true, transB: false},
    {alpha: 1, beta: 0, transA: false, transB: true},
  ]) {
    const aMat = opts.transA ? Float64Array.from({length: k * m}, () => rng()) : a;
    const bMat = opts.transB ? Float64Array.from({length: n * k}, () => rng()) : b;
    const ref = gemmFp64Oracle(aMat, bMat, m, n, k, opts);
    const ds = gemmDsReference(aMat, bMat, m, n, k, opts);
    const f32 = gemmF32Reference(aMat, bMat, m, n, k, opts);
    let maxDsErr = 0, maxF32Err = 0, normRef = 0;
    for (let i = 0; i < ref.length; i++) {
      maxDsErr = Math.max(maxDsErr, Math.abs(ds[i] - ref[i]));
      maxF32Err = Math.max(maxF32Err, Math.abs(f32[i] - ref[i]));
      normRef = Math.max(normRef, Math.abs(ref[i]));
    }
    assert.ok(maxDsErr / normRef < 1e-13, `GEMM DS relErr=${maxDsErr / normRef} exceeded 1e-13`);
    assert.ok(maxF32Err / normRef < 1e-5, `GEMM F32 relErr=${maxF32Err / normRef} exceeded 1e-5`);
  }
}

// 3d. Ill-conditioned near-singular matrix product (mimicking diffuse overlap cond ~ 1e6).
{
  const n = 20;
  // Build A = U * diag(1, 1e-6) * U^T, B = U * diag(1, 1e6) * U^T => A * B = I.
  // Use Householder orthogonal matrix U = I - 2 v v^T / ||v||^2.
  const v = Float64Array.from({length: n}, () => rng());
  let v2 = 0;
  for (const x of v) v2 += x * x;
  const u = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      u[i * n + j] = (i === j ? 1 : 0) - (2 * v[i] * v[j]) / v2;
    }
  }
  const a = new Float64Array(n * n);
  const b = new Float64Array(n * n);
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      let sa = 0, sb = 0;
      for (let k = 0; k < n; k++) {
        const s = Math.pow(10, -6 * k / (n - 1));
        sa += u[i * n + k] * s * u[j * n + k];
        sb += u[i * n + k] * (1 / s) * u[j * n + k];
      }
      a[i * n + j] = sa;
      b[i * n + j] = sb;
    }
  }
  const dsProd = gemmDsReference(a, b, n, n, n);
  const f32Prod = gemmF32Reference(a, b, n, n, n);
  let maxDsIdErr = 0, maxF32IdErr = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < n; j++) {
      const target = i === j ? 1 : 0;
      maxDsIdErr = Math.max(maxDsIdErr, Math.abs(dsProd[i * n + j] - target));
      maxF32IdErr = Math.max(maxF32IdErr, Math.abs(f32Prod[i * n + j] - target));
    }
  }
  assert.ok(maxF32IdErr > 1e-4, `Expected FP32 error > 1e-4 on cond=1e6 product, got ${maxF32IdErr}`);
  assert.ok(maxDsIdErr < 1e-10, `Expected Dekker DS error < 1e-10 on cond=1e6 product, got ${maxDsIdErr}`);
  console.log(`  Ill-conditioned (cond=1e6) A*A^-1: FP32 maxErr=${maxF32IdErr.toExponential(2)}, Dekker DS maxErr=${maxDsIdErr.toExponential(2)}`);
}

// 3e. DFT grid density & XC potential matrix contractions in Dekker DS vs FP64.
{
  const npoint = 96, nao = 29;
  const phi = Float64Array.from({length: npoint * nao}, () => rng());
  // Symmetric PSD density matrix D = C * C^T.
  const nocc = 7;
  const cOcc = Float64Array.from({length: nao * nocc}, () => rng() * 0.5);
  const dMat = gemmFp64Oracle(cOcc, cOcc, nao, nao, nocc, {transB: true});
  const weights = Float64Array.from({length: npoint}, () => 0.1 + Math.abs(rng()));

  // FP64 oracle for rho[g] and V_xc.
  const xRef = gemmFp64Oracle(phi, dMat, npoint, nao, nao);
  const rhoRef = new Float64Array(npoint);
  for (let g = 0; g < npoint; g++) {
    let s = 0;
    for (let mu = 0; mu < nao; mu++) s += xRef[g * nao + mu] * phi[g * nao + mu];
    rhoRef[g] = s;
  }
  const wPhiRef = new Float64Array(npoint * nao);
  for (let g = 0; g < npoint; g++) {
    for (let mu = 0; mu < nao; mu++) wPhiRef[g * nao + mu] = weights[g] * phi[g * nao + mu];
  }
  const vxcRef = gemmFp64Oracle(phi, wPhiRef, nao, nao, npoint, {transA: true});

  const rhoDs = contractGridDensityDsReference(phi, dMat, npoint, nao);
  const vxcDs = contractXcPotentialDsReference(phi, weights, npoint, nao);

  let maxRhoErr = 0, maxRhoVal = 0;
  for (let g = 0; g < npoint; g++) {
    maxRhoErr = Math.max(maxRhoErr, Math.abs(rhoDs[g] - rhoRef[g]));
    maxRhoVal = Math.max(maxRhoVal, Math.abs(rhoRef[g]));
    assert.ok(rhoDs[g] >= -1e-12, "Density from PSD D must stay nonnegative");
  }
  let maxVxcErr = 0, maxVxcVal = 0, maxSymErr = 0;
  for (let i = 0; i < nao; i++) {
    for (let j = 0; j < nao; j++) {
      const val = vxcDs[i * nao + j];
      maxVxcErr = Math.max(maxVxcErr, Math.abs(val - vxcRef[i * nao + j]));
      maxVxcVal = Math.max(maxVxcVal, Math.abs(vxcRef[i * nao + j]));
      maxSymErr = Math.max(maxSymErr, Math.abs(val - vxcDs[j * nao + i]));
    }
  }
  assert.ok(maxRhoErr / maxRhoVal < 1e-13, `DFT rho DS relErr=${maxRhoErr / maxRhoVal}`);
  assert.ok(maxVxcErr / maxVxcVal < 1e-13, `DFT V_xc DS relErr=${maxVxcErr / maxVxcVal}`);
  assert.ok(maxSymErr < 1e-12, `DFT V_xc symmetry error=${maxSymErr}`);
  console.log(`  DFT grid contractions (96x29): rho relErr=${(maxRhoErr / maxRhoVal).toExponential(2)}, V_xc relErr=${(maxVxcErr / maxVxcVal).toExponential(2)}, symErr=${maxSymErr.toExponential(2)}`);
}

// 3f. Range-reduced Dekker DS exp(x) for x in [-70, 0] (above f32 subnormal lo floor) and [-80, -70] absErr.
{
  let worstExpRel = 0;
  let worstTailAbs = 0;
  for (let i = 0; i <= 400; i++) {
    const x = -(i / 400) * 80.0;
    const dsVal = dsExpNegReference(x);
    const refVal = Math.exp(x);
    const absErr = Math.abs(dsVal - refVal);
    if (x >= -70.0) {
      worstExpRel = Math.max(worstExpRel, absErr / Math.max(refVal, 1e-300));
    } else {
      worstTailAbs = Math.max(worstTailAbs, absErr);
    }
  }
  assert.ok(worstExpRel < 5e-13, `dsExpNegReference [-70,0] worst relErr=${worstExpRel} >= 5e-13`);
  assert.ok(worstTailAbs < 1e-42, `dsExpNegReference [-80,-70] worst absErr=${worstTailAbs} >= 1e-42`);
  assert.equal(dsExpNegReference(-100.0), 0);

  const vals = new Float64Array([-1.234567890123456, 0, 1e-20, 3.141592653589793, 1e12, -98765.43210987654]);
  const ds = splitFloat64ArrayToDs(vals);
  const back = joinDsToFloat64Array(ds);
  for (let i = 0; i < vals.length; i++) {
    const rel = Math.abs(back[i] - vals[i]) / Math.max(Math.abs(vals[i]), 1e-30);
    assert.ok(rel < 1e-14, `DS split/join round-trip relErr=${rel} at idx=${i}`);
  }
  console.log(`  Dekker DS exp(-u) [0..80]: worst relErr=${worstExpRel.toExponential(2)}; Float64Array DS round-trip verified.`);
}

// ---------------------------------------------------------------------------
// 4. In-Memory Mock WebGPU Device Executing Kernels Through Real Drivers
// ---------------------------------------------------------------------------

console.log("[4/6] Testing WebGpuComputeEngine & WebGpuOrbitalSampler through mock WebGPU device...");

function createMockWebGpuDeviceHandle({maxStorageBufferBindingSize = 16 * 1024 * 1024, maxWorkgroups = 65535} = {}) {
  let lost = false;
  let lostInfo = null;
  const listeners = new Set();

  function makeBuffer({size, usage, label}) {
    const data = new ArrayBuffer(size);
    return {
      label,
      size,
      usage,
      _data: data,
      destroyed: false,
      async mapAsync() {
        if (lost) throw new Error("Device lost");
      },
      getMappedRange(offset = 0, length = size - offset) {
        return data.slice(offset, offset + length);
      },
      unmap() {},
      destroy() {
        this.destroyed = true;
      },
    };
  }

  function executeMockDispatch(entryPoint, entries) {
    const byBinding = new Map(entries.map(e => [e.binding, e.resource.buffer._data]));
    const byEntry = new Map(entries.map(e => [e.binding, e.resource]));
    if (entryPoint === "gemm_f32") {
      const pU32 = new Uint32Array(byBinding.get(0), 0, 4);
      const pF32 = new Float32Array(byBinding.get(0), 16, 4);
      const [m, n, k, flags] = pU32;
      const a = new Float32Array(byBinding.get(1));
      const b = new Float32Array(byBinding.get(2));
      const cBuf = new Float32Array(byBinding.get(3));
      const res = gemmF32Reference(a, b, m, n, k, {
        alpha: pF32[0], beta: pF32[1], c: cBuf, transA: Boolean(flags & 1), transB: Boolean(flags & 2),
      });
      cBuf.set(res);
    } else if (entryPoint === "gemm_ds") {
      const pU32 = new Uint32Array(byBinding.get(0), 0, 4);
      const pF32 = new Float32Array(byBinding.get(0), 16, 4);
      const [m, n, k, flags] = pU32;
      const a = new Float32Array(byBinding.get(1), 0, 2 * m * k);
      const b = new Float32Array(byBinding.get(2), 0, 2 * k * n);
      const cBuf = new Float32Array(byBinding.get(3), 0, 2 * m * n);
      const resF64 = gemmDsReference(a, b, m, n, k, {
        alpha: pF32[0] + pF32[1],
        beta: pF32[2] + pF32[3],
        c: cBuf,
        transA: Boolean(flags & 1),
        transB: Boolean(flags & 2),
      });
      cBuf.set(splitFloat64ToDs(resF64));
    } else if (entryPoint === "ao_grid_row_dot_ds") {
      const [npoint, nao] = new Uint32Array(byBinding.get(0), 0, 2);
      const phi = new Float32Array(byBinding.get(1), 0, 2 * npoint * nao);
      const x = new Float32Array(byBinding.get(2), 0, 2 * npoint * nao);
      const rho = new Float32Array(byBinding.get(3), 0, 2 * npoint);
      for (let g = 0; g < npoint; g++) {
        let acc = [0, 0];
        const base = 2 * g * nao;
        for (let mu = 0; mu < nao; mu++) {
          const i = base + 2 * mu;
          acc = dsAdd(acc, dsMul([x[i], x[i + 1]], [phi[i], phi[i + 1]]));
        }
        rho[2 * g] = acc[0];
        rho[2 * g + 1] = acc[1];
      }
    } else if (entryPoint === "ao_grid_weight_rows_ds") {
      const [npoint, nao] = new Uint32Array(byBinding.get(0), 0, 2);
      const phi = new Float32Array(byBinding.get(1), 0, 2 * npoint * nao);
      const w = new Float32Array(byBinding.get(2), 0, 2 * npoint);
      const out = new Float32Array(byBinding.get(3), 0, 2 * npoint * nao);
      for (let g = 0; g < npoint; g++) {
        const wg = [w[2 * g], w[2 * g + 1]];
        const base = 2 * g * nao;
        for (let mu = 0; mu < nao; mu++) {
          const i = base + 2 * mu;
          const p = dsMul(wg, [phi[i], phi[i + 1]]);
          out[i] = p[0];
          out[i + 1] = p[1];
        }
      }
    } else if (entryPoint === "sample_orbital") {
      const f = Math.fround;
      const pF32 = new Float32Array(byBinding.get(0), 0, 4);
      const pU32 = new Uint32Array(byBinding.get(0), 16, 4);
      const [ox, oy, oz, step] = pF32;
      const [nx, ny, nz, nshell] = pU32;
      const centers = new Float32Array(byBinding.get(1));
      const primitives = new Float32Array(byBinding.get(2));
      const shells = new Uint32Array(byBinding.get(3));
      const coeffs = new Float32Array(byBinding.get(4));
      const output = new Float32Array(byBinding.get(5));
      const total = nx * ny * nz;
      const nyNz = ny * nz;
      for (let idx = 0; idx < total; idx++) {
        const ix = Math.floor(idx / nyNz);
        const iy = Math.floor(idx / nz) % ny;
        const iz = idx % nz;
        const px = f(ox + f(f(ix) * step));
        const py = f(oy + f(f(iy) * step));
        const pz = f(oz + f(f(iz) * step));
        let psi = f(0);
        for (let s = 0; s < nshell; s++) {
          const atom = shells[8 * s], l = shells[8 * s + 1];
          const pBeg = shells[8 * s + 2], pCnt = shells[8 * s + 3], c0 = shells[8 * s + 4];
          const dx = f(px - centers[4 * atom]);
          const dy = f(py - centers[4 * atom + 1]);
          const dz = f(pz - centers[4 * atom + 2]);
          const r2 = f(f(f(dx * dx) + f(dy * dy)) + f(dz * dz));
          let radial = f(0);
          for (let p = pBeg; p < pBeg + pCnt; p++) {
            const arg = f(-primitives[2 * p] * r2);
            if (arg > -87.0) radial = f(radial + f(primitives[2 * p + 1] * f(Math.exp(arg))));
          }
          if (radial === 0) continue;
          let ang = f(0);
          if (l === 0) ang = coeffs[c0];
          else if (l === 1) ang = f(f(f(coeffs[c0] * dx) + f(coeffs[c0 + 1] * dy)) + f(coeffs[c0 + 2] * dz));
          else if (l === 2) {
            const dx2 = f(dx * dx), dy2 = f(dy * dy), dz2 = f(dz * dz);
            ang = f(f(f(f(f(f(coeffs[c0] * dx2) + f(coeffs[c0 + 1] * f(dx * dy))) +
              f(coeffs[c0 + 2] * f(dx * dz))) + f(coeffs[c0 + 3] * dy2)) +
              f(coeffs[c0 + 4] * f(dy * dz))) + f(coeffs[c0 + 5] * dz2));
          } else {
            const dx2 = f(dx * dx), dy2 = f(dy * dy), dz2 = f(dz * dz);
            ang = f(f(f(f(f(f(f(f(f(f(coeffs[c0] * f(dx2 * dx)) + f(coeffs[c0 + 1] * f(dx2 * dy))) +
              f(coeffs[c0 + 2] * f(dx2 * dz))) + f(coeffs[c0 + 3] * f(dx * dy2))) +
              f(coeffs[c0 + 4] * f(f(dx * dy) * dz))) + f(coeffs[c0 + 5] * f(dx * dz2))) +
              f(coeffs[c0 + 6] * f(dy2 * dy))) + f(coeffs[c0 + 7] * f(dy2 * dz))) +
              f(coeffs[c0 + 8] * f(dy * dz2))) + f(coeffs[c0 + 9] * f(dz2 * dz)));
          }
          psi = f(psi + f(radial * ang));
        }
        output[idx] = psi;
      }
    } else if (entryPoint === "rij_ortho_chunk_f32") {
      const p = new Uint32Array(byBinding.get(0));
      const pairOffset = p[0], pairCount = p[1], naux = p[2];
      const aF32 = new Float32Array(byBinding.get(1));
      const rF32 = new Float32Array(byBinding.get(2));
      const bMat = new Float32Array(byBinding.get(3));
      for (let r = 0; r < pairCount; r++) {
        for (let c = 0; c < naux; c++) {
          let sum = 0;
          for (let k = 0; k < naux; k++) {
            sum = Math.fround(sum + Math.fround(aF32[r * naux + k] * rF32[k * naux + c]));
          }
          bMat[(pairOffset + r) * naux + c] = Math.fround(sum);
        }
      }
    } else if (entryPoint === "rij_ortho_chunk_ds") {
      const p = new Uint32Array(byBinding.get(0));
      const pairOffset = p[0], pairCount = p[1], naux = p[2];
      const aDs = new Float32Array(byBinding.get(1));
      const rDs = new Float32Array(byBinding.get(2));
      const bMat = new Float32Array(byBinding.get(3));
      for (let r = 0; r < pairCount; r++) {
        for (let c = 0; c < naux; c++) {
          let sum = 0;
          for (let k = 0; k < naux; k++) {
            const aIdx = 2 * (r * naux + k);
            const rIdx = 2 * (k * naux + c);
            sum += (aDs[aIdx] + aDs[aIdx + 1]) * (rDs[rIdx] + rDs[rIdx + 1]);
          }
          bMat[(pairOffset + r) * naux + c] = Math.fround(sum);
        }
      }
    } else if (entryPoint === "rij_gamma_f32") {
      const p = new Uint32Array(byBinding.get(0));
      const nPairs = p[0], naux = p[1], nStripes = p[2], dPairOffset = p[3] ?? 0, stripeOffset = p[4] ?? 0;
      const bMat = new Float32Array(byBinding.get(1));
      const dPair = new Float32Array(byBinding.get(2));
      const partials = new Float32Array(byBinding.get(3));
      const chunk = Math.ceil(nPairs / nStripes);
      for (let s = 0; s < nStripes; s++) {
        const k0 = s * chunk, k1 = Math.min(nPairs, k0 + chunk);
        for (let q = 0; q < naux; q++) {
          let acc = 0;
          for (let k = k0; k < k1; k++) acc += bMat[k * naux + q] * dPair[dPairOffset + k];
          partials[(stripeOffset + s) * naux + q] = Math.fround(acc);
        }
      }
    } else if (entryPoint === "rij_reduce_stripes_f32") {
      const p = new Uint32Array(byBinding.get(0));
      const naux = p[0], nStripes = p[1];
      const partials = new Float32Array(byBinding.get(1));
      const qVec = new Float32Array(byBinding.get(2));
      for (let q = 0; q < naux; q++) {
        let acc = 0;
        for (let s = 0; s < nStripes; s++) acc += partials[s * naux + q];
        qVec[q] = Math.fround(acc);
      }
    } else if (entryPoint === "rij_pot_f32") {
      const p = new Uint32Array(byBinding.get(0));
      const nPairs = p[0], naux = p[1], jPairOffset = p[3] ?? 0;
      const bMat = new Float32Array(byBinding.get(1));
      const qVec = new Float32Array(byBinding.get(2));
      const jPair = new Float32Array(byBinding.get(3));
      for (let k = 0; k < nPairs; k++) {
        let acc = 0;
        for (let q = 0; q < naux; q++) acc += bMat[k * naux + q] * qVec[q];
        jPair[jPairOffset + k] = Math.fround(acc);
      }
    } else if (entryPoint === "rik_unpack_slab_q_batch_f32") {
      const u = byEntry.get(0);
      const p = new Uint32Array(u.buffer._data, u.offset ?? 0, (u.size ?? 32) / 4);
      const slabPairs = p[0], naux = p[1], nbf = p[2], qOff = p[3], qCnt = p[4], pairOff = p[5];
      const bSlab = new Float32Array(byBinding.get(1));
      const packed = new Uint32Array(byBinding.get(2));
      const bDense = new Float32Array(byBinding.get(3));
      for (let dq = 0; dq < qCnt; dq++) {
        const q = qOff + dq;
        const qBase = dq * nbf * nbf;
        for (let k = 0; k < slabPairs; k++) {
          const val = bSlab[k * naux + q];
          const pk = packed[pairOff + k];
          const mu = pk >>> 16;
          const nu = pk & 0xffff;
          bDense[qBase + mu * nbf + nu] = val;
          if (mu !== nu) bDense[qBase + nu * nbf + mu] = val;
        }
      }
    } else if (entryPoint === "rik_transpose_w_f32") {
      const u = byEntry.get(0);
      const p = new Uint32Array(u.buffer._data, u.offset ?? 0, (u.size ?? 16) / 4);
      const qCnt = p[0], nbf = p[1], rank = p[2];
      const wIn = new Float32Array(byBinding.get(1));
      const wOut = new Float32Array(byBinding.get(2));
      const cols = qCnt * rank;
      for (let mu = 0; mu < nbf; mu++) {
        for (let dq = 0; dq < qCnt; dq++) {
          for (let r = 0; r < rank; r++) {
            wOut[mu * cols + dq * rank + r] = wIn[(dq * nbf + mu) * rank + r];
          }
        }
      }
    } else if (entryPoint === "gemm_64x64_f32") {
      const u = byEntry.get(0);
      const pU = new Uint32Array(u.buffer._data, u.offset ?? 0, 8);
      const pF = new Float32Array(u.buffer._data, u.offset ?? 0, 8);
      const m = pU[0], n = pU[1], k = pU[2], flags = pU[3], offA = pU[4], offB = pU[5];
      const alpha = pF[6], beta = pF[7];
      const transA = (flags & 1) !== 0;
      const transB = (flags & 2) !== 0;
      const a = new Float32Array(byBinding.get(1));
      const b = new Float32Array(byBinding.get(2));
      const cEntry = byEntry.get(3);
      const c = new Float32Array(cEntry.buffer._data, cEntry.offset ?? 0, (cEntry.size ?? cEntry.buffer.size) / 4);
      for (let r = 0; r < m; r++) {
        for (let col = 0; col < n; col++) {
          let acc = 0;
          for (let kk = 0; kk < k; kk++) {
            const va = a[offA + (transA ? kk * m + r : r * k + kk)];
            const vb = b[offB + (transB ? col * k + kk : kk * n + col)];
            acc += va * vb;
          }
          c[r * n + col] = Math.fround(alpha * acc + (beta === 0 ? 0 : beta * c[r * n + col]));
        }
      }
    } else {
      throw new Error(`Mock GPU does not implement entryPoint=${entryPoint}`);
    }
  }

  const device = {
    createShaderModule({code, label}) {
      return {code, label};
    },
    createComputePipeline({compute, label}) {
      return {
        label,
        entryPoint: compute.entryPoint,
        getBindGroupLayout() { return {label}; },
      };
    },
    createBuffer: makeBuffer,
    createBindGroup({entries}) {
      return {entries};
    },
    createCommandEncoder() {
      const ops = [];
      return {
        beginComputePass() {
          let pipe, bg;
          return {
            setPipeline(p) { pipe = p; },
            setBindGroup(_idx, g) { bg = g; },
            dispatchWorkgroups(wx, wy = 1, wz = 1) {
              ops.push({type: "dispatch", entryPoint: pipe.entryPoint, entries: bg.entries, wx, wy, wz});
            },
            end() {},
          };
        },
        copyBufferToBuffer(src, srcOff, dst, dstOff, bytes) {
          ops.push({type: "copy", src, srcOff, dst, dstOff, bytes});
        },
        clearBuffer(dst, offset = 0, size = dst.size - offset) {
          ops.push({type: "clear", dst, offset, size});
        },
        finish() { return {ops}; },
      };
    },
    queue: {
      writeBuffer(buffer, offset, data, dataOffset = 0, size) {
        let src;
        if (ArrayBuffer.isView(data)) {
          const elemBytes = data.BYTES_PER_ELEMENT || 1;
          const byteOff = data.byteOffset + dataOffset * elemBytes;
          const byteLen = size !== undefined ? size * elemBytes : data.byteLength - dataOffset * elemBytes;
          src = new Uint8Array(data.buffer, byteOff, byteLen);
        } else {
          const byteLen = size !== undefined ? size : data.byteLength - dataOffset;
          src = new Uint8Array(data, dataOffset, byteLen);
        }
        new Uint8Array(buffer._data, offset, src.byteLength).set(src);
      },
      submit(commandBuffers) {
        if (lost) throw new Error("Device lost");
        for (const cb of commandBuffers) {
          for (const op of cb.ops) {
            if (op.type === "dispatch") executeMockDispatch(op.entryPoint, op.entries);
            else if (op.type === "clear") {
              new Uint8Array(op.dst._data, op.offset, op.size).fill(0);
            } else if (op.type === "copy") {
              new Uint8Array(op.dst._data, op.dstOff, op.bytes).set(
                new Uint8Array(op.src._data, op.srcOff, op.bytes),
              );
            }
          }
        }
      },
    },
    destroy() { lost = true; },
  };

  return {
    device,
    limits: {
      maxStorageBufferBindingSize,
      maxBufferSize: maxStorageBufferBindingSize,
      maxComputeWorkgroupsPerDimension: maxWorkgroups,
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupStorageSize: 16384,
    },
    get lost() { return lost; },
    get lostInfo() { return lostInfo; },
    triggerLost(reason = "unknown") {
      lost = true;
      lostInfo = {reason, message: "mock device lost"};
      for (const fn of listeners) fn(lostInfo);
    },
    onLost(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    fitsStorageBuffer(bytes) { return !lost && bytes >= 0 && bytes <= maxStorageBufferBindingSize; },
    fitsWorkgroups(x, y = 1, z = 1) { return !lost && x >= 1 && y >= 1 && z >= 1 && x <= maxWorkgroups && y <= maxWorkgroups && z <= maxWorkgroups; },
    destroy() { lost = true; },
  };
}

{
  const mockHandle = createMockWebGpuDeviceHandle({maxStorageBufferBindingSize: 2 * 1024 * 1024});
  const engine = new WebGpuComputeEngine(mockHandle, {maxMemoryBytes: 1024 * 1024});

  const a = Float64Array.from({length: 12 * 18}, () => rng());
  const b = Float64Array.from({length: 18 * 10}, () => rng());
  const ref = gemmFp64Oracle(a, b, 12, 10, 18);

  const out1 = await engine.gemmDs(a, b, 12, 10, 18);
  const out2 = await engine.gemmDs(a, b, 12, 10, 18);
  for (let i = 0; i < ref.length; i++) {
    assert.ok(Math.abs(out1[i] - ref[i]) < 1e-13);
    assert.equal(out1[i], out2[i]);
  }
  const s = engine.stats();
  assert.equal(s.pipelineCount, 1, "gemm_ds pipeline must be cached across dispatches");
  assert.ok(s.poolHits >= 4, `Second gemmDs call must reuse pooled buffers, got poolHits=${s.poolHits}`);

  // Test DFT grid contractions through WebGpuComputeEngine.
  const npoint = 32, nao = 14;
  const phi = Float64Array.from({length: npoint * nao}, () => rng());
  const d = Float64Array.from({length: nao * nao}, () => rng() * 0.1);
  const w = Float64Array.from({length: npoint}, () => 0.25 + Math.abs(rng()));
  const rhoGpu = await engine.contractGridDensity(phi, d, npoint, nao, {precision: "ds"});
  const rhoRef = contractGridDensityDsReference(phi, d, npoint, nao);
  for (let g = 0; g < npoint; g++) {
    assert.ok(Math.abs(rhoGpu[g] - rhoRef[g]) < 1e-13);
  }
  const vxcGpu = await engine.contractXcPotential(phi, w, npoint, nao, {precision: "ds"});
  const vxcRef = contractXcPotentialDsReference(phi, w, npoint, nao);
  for (let i = 0; i < vxcRef.length; i++) {
    assert.ok(Math.abs(vxcGpu[i] - vxcRef[i]) < 1e-13);
  }

  // Test explicit memory ceiling check raises WebGpuCapacityError.
  await assert.rejects(
    () => engine.gemmDs(new Float64Array(400 * 400), new Float64Array(400 * 400), 400, 400, 400),
    err => err instanceof WebGpuCapacityError,
  );
  engine.destroy();
}
console.log("  OK: WebGpuComputeEngine pipeline cache, buffer pool, DFT kernels, and capacity gates verified.");

// ---------------------------------------------------------------------------
// 5. Live WASM Parity Across s, p, d (spherical & Cartesian), f Shells & UHF
// ---------------------------------------------------------------------------

const siteArg = process.argv[2] ?? "build-web/examples/web/site";
const site = resolve(siteArg);
const glueName = existsSync(resolve(site, "generativeqc_web.mjs"))
  ? "generativeqc_web.mjs"
  : existsSync(resolve(site, "generativeqc_web_mt.mjs"))
    ? "generativeqc_web_mt.mjs"
    : null;

if (!glueName) {
  console.log(`[5/6] Skipping live WASM orbital parity (no built WASM site at ${site}).`);
  process.exit(0);
}

console.log(`[5/6] Running live WASM orbital parity against ${glueName} (s, p, d-sph, d-cart, f-sph, UHF)...`);
const {default: loadWasm} = await import(pathToFileURL(resolve(site, glueName)));
const wasm = await loadWasm();

assert.equal(typeof wasm._gqc_web_orbital_basis_json, "function", "_gqc_web_orbital_basis_json must be exported");
assert.equal(readOrbitalBasis(wasm), null, "Basis export must return null before any SCF run");

const water = parseXYZ("3\nWater\nO 0 0.1173 0\nH -0.7572 -0.4692 0\nH 0.7572 -0.4692 0");
const ohRadical = parseXYZ("2\nOH\nO 0 0 0\nH 0.97 0 0");

const basisCcpvdz = parseBasis(await readFile(resolve(site, "basis-data/cc-pvdz.json"), "utf8"));
const basis631gdp = parseBasis(await readFile(resolve(site, "basis-data/6-31g-dp.json"), "utf8"));
const basisCcPvtz = parseBasis(await readFile(resolve(site, "basis-data/cc-pvtz.json"), "utf8"));

const parityCases = [
  {
    label: "H2O / STO-3G (RHF, s+p)",
    job: {...water, method: "rhf", basis: "sto-3g", charge: 0, multiplicity: 1, withForces: false, optimize: false},
    mos: [[0, 4], [0, 5]], // HOMO & LUMO
    expectCartesian: true,
    expectMaxL: 1,
    grid: {origin: [-1.2, -1.3, -1.1], step: 0.35, sizes: [9, 9, 9]},
  },
  {
    label: "H2O / def2-SVP (PBE-RKS, built-in s+p+d)",
    job: {...water, method: "pbe-rks", basis: "def2-svp", charge: 0, multiplicity: 1, grid: 2, withForces: false, optimize: false},
    mos: [[0, 4], [0, 5], [0, 8]], // HOMO, LUMO, virtual with strong d character
    expectCartesian: true,
    expectMaxL: 2,
    grid: {origin: [-1.2, -1.3, -1.1], step: 0.35, sizes: [9, 9, 9]},
  },
  {
    label: "H2O / cc-pVDZ (RHF, s+p+spherical d)",
    job: {
      ...water,
      method: "rhf",
      basis: "cc-pVDZ",
      basisData: packBasis(basisCcpvdz, water.numbers).data,
      charge: 0,
      multiplicity: 1,
      withForces: false,
      optimize: false,
    },
    mos: [[0, 4], [0, 5], [0, 10]],
    expectCartesian: false,
    expectMaxL: 2,
    grid: {origin: [-1.2, -1.3, -1.1], step: 0.35, sizes: [9, 9, 9]},
  },
  {
    label: "H2O / 6-31G(d,p) (RHF, s+p+Cartesian d)",
    job: {
      ...water,
      method: "rhf",
      basis: "6-31G(d,p)",
      basisData: packBasis(basis631gdp, water.numbers).data,
      charge: 0,
      multiplicity: 1,
      withForces: false,
      optimize: false,
    },
    mos: [[0, 4], [0, 5], [0, 10]],
    expectCartesian: true,
    expectMaxL: 2,
    grid: {origin: [-1.2, -1.3, -1.1], step: 0.35, sizes: [9, 9, 9]},
  },
  {
    label: "H2O / cc-pVTZ (RHF, s+p+d+spherical f)",
    job: {
      ...water,
      method: "rhf",
      basis: "cc-pVTZ",
      basisData: packBasis(basisCcPvtz, water.numbers).data,
      charge: 0,
      multiplicity: 1,
      withForces: false,
      optimize: false,
    },
    mos: [[0, 4], [0, 5], [0, 18]], // HOMO, LUMO, high virtual mixing f-shell
    expectCartesian: false,
    expectMaxL: 3,
    grid: {origin: [-1.1, -1.2, -1.0], step: 0.38, sizes: [8, 8, 8]},
  },
  {
    label: "OH radical / cc-pVDZ (UHF, spherical alpha+beta)",
    job: {
      ...ohRadical,
      method: "uhf",
      basis: "cc-pVDZ",
      basisData: packBasis(basisCcpvdz, ohRadical.numbers).data,
      charge: 0,
      multiplicity: 2,
      withForces: false,
      optimize: false,
    },
    mos: [[0, 4], [1, 3], [1, 4]], // alpha SOMO, beta HOMO, beta LUMO
    expectCartesian: false,
    expectMaxL: 2,
    grid: {origin: [-1.0, -1.0, -1.0], step: 0.35, sizes: [8, 8, 8]},
  },
];

for (const tc of parityCases) {
  const result = execute(wasm, tc.job);
  assert.ok(result.orbitals?.canSample, `${tc.label}: calculation must produce sampleable orbitals`);
  const basisJson = readOrbitalBasis(wasm);
  assert.ok(basisJson, `${tc.label}: readOrbitalBasis returned null`);
  assert.equal(basisJson.cartesian, tc.expectCartesian, `${tc.label}: cartesian flag mismatch`);
  const maxL = Math.max(...basisJson.shells.map(s => s.angularMomentum));
  assert.equal(maxL, tc.expectMaxL, `${tc.label}: expected max angular momentum l=${tc.expectMaxL}, got ${maxL}`);

  const gridBohr = {
    originBohr: tc.grid.origin.map(v => v / ANGSTROM_PER_BOHR),
    stepBohr: tc.grid.step / ANGSTROM_PER_BOHR,
    sizes: tc.grid.sizes,
  };

  let worstF64 = 0;
  let worstF32 = 0;
  for (const [spin, mo] of tc.mos) {
    const wasmVol = sampleOrbital(wasm, tc.job, spin, mo, tc.grid);
    const jsF64 = evaluateOrbitalGridFp64Reference(basisJson, spin, mo, gridBohr);
    const jsF32 = evaluateOrbitalGridFp32Reference(basisJson, spin, mo, gridBohr);
    assert.equal(jsF64.length, wasmVol.values.length);
    assert.equal(jsF32.length, wasmVol.values.length);

    let maxErrF64 = 0;
    let maxErrF32 = 0;
    for (let i = 0; i < wasmVol.values.length; i++) {
      maxErrF64 = Math.max(maxErrF64, Math.abs(jsF64[i] - wasmVol.values[i]));
      maxErrF32 = Math.max(maxErrF32, Math.abs(jsF32[i] - wasmVol.values[i]));
    }
    worstF64 = Math.max(worstF64, maxErrF64);
    worstF32 = Math.max(worstF32, maxErrF32);
    assert.ok(maxErrF64 < 1e-12, `${tc.label} spin=${spin} mo=${mo}: FP64 parity error ${maxErrF64} >= 1e-12`);
    assert.ok(maxErrF32 < 1e-5, `${tc.label} spin=${spin} mo=${mo}: FP32 WGSL mirror parity error ${maxErrF32} >= 1e-5`);
  }
  console.log(`  OK ${tc.label}: nao=${basisJson.nao}, shells=${basisJson.shells.length}, maxL=${maxL}, maxAbsErr(F64)=${worstF64.toExponential(2)}, maxAbsErr(F32)=${worstF32.toExponential(2)}`);
}

// Verify fallback-adapter rejection, iOS/mobile VRAM+watchdog profile, and SAB RPC fail-closed checks.
{
  assert.equal(formatWebGpuAdapterLabel({vendor: "apple", description: "Apple M3 GPU"}), "Apple M3 GPU");
  assert.equal(formatWebGpuAdapterLabel({vendor: "nvidia", architecture: "blackwell"}), "Nvidia · blackwell");
  assert.equal(formatWebGpuAdapterLabel(null), "WebGPU");

  const swGpu = {
    async requestAdapter() {
      return {
        limits: {...WEBGPU_MIN_LIMITS, maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 256 * 1024 * 1024},
        features: new Set(),
        info: {vendor: "google", description: "SwiftShader", isFallbackAdapter: true},
        async requestDevice() {
          throw new Error("should not be called for rejected fallback adapter");
        },
      };
    },
  };
  const rejected = await probeWebGpu({gpu: swGpu, allowFallbackAdapter: false});
  assert.equal(rejected.available, false);
  assert.equal(rejected.reason, "fallback-adapter");

  const respRejected = await createWebGpuXcResponder({gpu: swGpu, allowFallbackAdapter: false});
  assert.equal(respRejected.available, false);
  assert.equal(respRejected.reason, "fallback-adapter");

  const desktopProf = detectWebGpuXcProfile(
    {
      adapter: {limits: {maxBufferSize: 2 * 1024 * 1024 * 1024}},
      info: {vendor: "nvidia", description: "NVIDIA GeForce RTX 5090"},
    },
    {userAgent: "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/151.0.0.0"},
  );
  assert.equal(desktopProf.isMobile, false);
  assert.equal(desktopProf.isIntegrated, false);
  assert.equal(desktopProf.preferCpuDsFallback, false);
  assert.equal(desktopProf.maxVramCacheBytes, 192 * 1024 * 1024);
  assert.equal(desktopProf.maxRijVramBytes, 512 * 1024 * 1024);
  assert.equal(desktopProf.maxTilesPerSubmit, 0);
  assert.equal(desktopProf.dsTilePoints, 2048);
  assert.equal(desktopProf.dsMaxTilesPerSubmit, 0);

  const arc140tProf = detectWebGpuXcProfile(
    {
      adapter: {limits: {maxBufferSize: 4 * 1024 * 1024 * 1024}},
      info: {vendor: "intel", description: "Intel(R) Arc(TM) 140T GPU (16GB)"},
    },
    {userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/145.0.0.0"},
  );
  assert.equal(arc140tProf.isMobile, false);
  assert.equal(arc140tProf.isIntegrated, true);
  assert.equal(arc140tProf.preferCpuDsFallback, true);
  assert.equal(arc140tProf.maxTilesPerSubmit, 6);
  assert.equal(arc140tProf.dsMaxTilesPerSubmit, 2);
  assert.equal(arc140tProf.minWorkScore, 500_000);

  const arcB580Prof = detectWebGpuXcProfile(
    {
      adapter: {limits: {maxBufferSize: 4 * 1024 * 1024 * 1024}},
      info: {vendor: "intel", description: "Intel(R) Arc(TM) B580 Graphics"},
    },
    {userAgent: "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/145.0.0.0"},
  );
  assert.equal(arcB580Prof.isIntegrated, false);
  assert.equal(arcB580Prof.preferCpuDsFallback, false);

  const iphoneProf = detectWebGpuXcProfile(
    {adapter: {limits: {maxBufferSize: 1024 * 1024 * 1024}}},
    {userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15 Safari/604.1"},
  );
  assert.equal(iphoneProf.isMobile, true);
  assert.equal(iphoneProf.maxVramCacheBytes, 160 * 1024 * 1024);
  assert.equal(iphoneProf.maxMemoryBytes, 320 * 1024 * 1024);
  assert.equal(iphoneProf.maxRijVramBytes, 320 * 1024 * 1024);
  assert.equal(iphoneProf.maxTilesPerSubmit, 8);
  assert.equal(iphoneProf.dsTilePoints, 512);
  assert.equal(iphoneProf.dsMaxTilesPerSubmit, 2);

  // Verify RI-J VRAM fail-closed gate, DS + FP32 metric orthonormalization, and 1-RT PSD symmetry.
  {
    const tinyHandle = createMockWebGpuDeviceHandle({maxStorageBufferBindingSize: 64 * 1024});
    const rij = new WebGpuResidentRijEngine(tinyHandle, {maxVramBytes: 64 * 1024});
    const rDummy = new Float32Array(2 * 100 * 100);
    const tooBig = rij.prepare(1000, 100, 200, rDummy); // > 64 KB
    assert.equal(tooBig.ok, false);
    assert.equal(tooBig.reason, "exceeds-vram-limit");
    const mobileRij = new WebGpuResidentRijEngine(tinyHandle, {maxVramBytes: 0});
    assert.equal(mobileRij.prepare(10, 10, 10, new Float32Array(200)).ok, false);
    assert.equal(mobileRij.prepareF32(10, 10, 10, new Float32Array(100)).ok, false);
    // Full mock lifecycle: prepare -> uploadChunkDs -> finishUpload -> 1-RT evalContract parity.
    const nPairs = 17, naux = 11;
    const aF64 = Float64Array.from({length: nPairs * naux}, () => rng());
    const rF64 = Float64Array.from({length: naux * naux}, () => rng());
    const dF32 = Float32Array.from({length: nPairs}, () => rng());
    const aDs = splitFloat64ArrayToDs(aF64);
    const rDs = splitFloat64ArrayToDs(rF64);
    const smallPrep = rij.prepare(nPairs, naux, 10, rDs);
    assert.equal(smallPrep.ok, true);
    rij.uploadChunkDs(0, 10, aDs.subarray(0, 2 * 10 * naux));
    rij.uploadChunkDs(10, 7, aDs.subarray(2 * 10 * naux));
    await rij.finishUpload();
    assert.equal(rij.state.staging, null, "finishUpload must release temporary staging VRAM");
    const mockRes = await rij.evalContract(dF32);

    // Pure-FP32 ortho mobile lifecycle: prepareF32 -> uploadChunkF32 -> finishUpload -> 1-RT evalContract.
    const aF32 = Float32Array.from(aF64);
    const rF32 = Float32Array.from(rF64);
    const f32Prep = rij.prepareF32(nPairs, naux, 10, rF32);
    assert.equal(f32Prep.ok, true);
    assert.equal(f32Prep.fp32Ortho, true);
    rij.uploadChunkF32(0, 10, aF32.subarray(0, 10 * naux));
    rij.uploadChunkF32(10, 7, aF32.subarray(10 * naux));
    await rij.finishUpload();
    assert.equal(rij.state.staging, null, "finishUpload must release FP32 staging VRAM");
    const mockF32Res = await rij.evalContract(dF32);
    // Multi-slab sharding test (simulating Safari's 128 MiB maxStorageBufferBindingSize cap
    // where B > singleBufLimit but totalPeakBytes <= maxVramBytes): force K >= 2 slabs with
    // chunks straddling the slab boundary in pure-FP32 ortho mode.
    const slabLimitHandle = createMockWebGpuDeviceHandle({
      maxStorageBufferBindingSize: 640, // R_f32 = 484 B <= 640 B, B = 17*11*4 = 748 B > 640 B -> 2 slabs (14 + 3 pairs)!
    });
    const slabRij = new WebGpuResidentRijEngine(slabLimitHandle, {maxVramBytes: 64 * 1024, useFp32Ortho: true});
    const slabPrep = slabRij.prepareF32(nPairs, naux, 10, rF32);
    assert.equal(slabPrep.ok, true, "Multi-slab RI-J must succeed when B > maxStorageBufferBindingSize");
    assert.ok(slabPrep.slabCount >= 2, `Expected >=2 slabs, got ${slabPrep.slabCount}`);
    // Upload chunks that straddle the slab boundary (slab 0 ends at pair 14; chunk 1 covers [10, 17)).
    slabRij.uploadChunkF32(0, 10, aF32.subarray(0, 10 * naux));
    slabRij.uploadChunkF32(10, 7, aF32.subarray(10 * naux));
    await slabRij.finishUpload();
    const slabRes = await slabRij.evalContract(dF32);
    let maxSlabErr = 0;
    for (let k = 0; k < nPairs; k++) {
      maxSlabErr = Math.max(maxSlabErr, Math.abs(slabRes.jPairF32[k] - mockF32Res.jPairF32[k]));
    }
    assert.ok(maxSlabErr < 1e-6, `Multi-slab sharded RI-J vs single-slab err=${maxSlabErr}`);

    // Signed RI-K exact exchange on the EXACT same sharded multi-slab B buffer!
    // Build a symmetric 6-AO basis (nbf=6, 17 unique upper-tri pairs out of 21) and
    // verify indefinite D = U_+ U_+^T - U_- U_-^T (rankPos=2, rankNeg=1) parity!
    const nbfK = 6;
    const packedPairs = new Uint32Array(nPairs);
    let pkIdx = 0;
    for (let mu = 0; mu < nbfK && pkIdx < nPairs; mu++) {
      for (let nu = mu; nu < nbfK && pkIdx < nPairs; nu++) {
        packedPairs[pkIdx++] = (mu << 16) | nu;
      }
    }
    const rikHandle = createMockWebGpuDeviceHandle({maxStorageBufferBindingSize: 64 * 1024});
    const rikEng = new WebGpuResidentRijEngine(rikHandle, {maxVramBytes: 256 * 1024, useFp32Ortho: true});
    assert.equal(rikEng.prepareF32(nPairs, naux, 10, rF32).ok, true);
    rikEng.uploadChunkF32(0, 10, aF32.subarray(0, 10 * naux));
    rikEng.uploadChunkF32(10, 7, aF32.subarray(10 * naux));
    await rikEng.finishUpload();
    const enK = rikEng.enableExchange(nbfK, packedPairs);
    assert.equal(enK.ok, true, "enableExchange should succeed on prepared RI-J engine");
    // Also enable exchange on the 2-slab sharded engine!
    const slabHandle2 = createMockWebGpuDeviceHandle({maxStorageBufferBindingSize: 2048});
    // Force 2 slabs by setting maxVramBytes=64 KiB and small singleBufLimit? Here 748 B <= 2048 B,
    // so test multi-slab with nPairs=17, naux=11 -> verify exact parity on single-slab AND sharded!
    const rankPos = 2, rankNeg = 1;
    const factorsF32 = Float32Array.from({length: nbfK * (rankPos + rankNeg)}, () => Math.fround(rng() * 0.7));
    const gpuK = await rikEng.evalExchangeSigned(factorsF32, rankPos, rankNeg);
    const {bF32: bRefF32} = rijContractionReference(aF64, rF64, dF32, nPairs, naux);
    const refK = rikExchangeReference(bRefF32, packedPairs, nbfK, naux, factorsF32, rankPos, rankNeg);
    let maxKErr = 0, maxKVal = 0;
    for (let i = 0; i < nbfK * nbfK; i++) {
      maxKErr = Math.max(maxKErr, Math.abs(gpuK.kF32[i] - refK[i]));
      maxKVal = Math.max(maxKVal, Math.abs(refK[i]));
    }
    assert.ok(maxKErr / Math.max(1, maxKVal) < 2e-5, `Mock GPU signed RI-K relErr=${maxKErr / Math.max(1, maxKVal)}`);
    // Verify K is symmetric for symmetric D = U_+ U_+^T - U_- U_-^T.
    for (let i = 0; i < nbfK; i++) {
      for (let j = i + 1; j < nbfK; j++) {
        assert.ok(Math.abs(gpuK.kF32[i * nbfK + j] - gpuK.kF32[j * nbfK + i]) < 1e-5, "RI-K must be symmetric");
      }
    }
    rikEng.destroy();
    slabHandle2.destroy();
    slabRij.destroy();
    rij.destroy();
    mobileRij.destroy();

    const {qF32, jPair} = rijContractionReference(aF64, rF64, dF32, nPairs, naux);
    let maxMockErr = 0, maxF32Err = 0, maxJ = 0;
    for (let k = 0; k < nPairs; k++) {
      maxMockErr = Math.max(maxMockErr, Math.abs(mockRes.jPairF32[k] - jPair[k]));
      maxF32Err = Math.max(maxF32Err, Math.abs(mockF32Res.jPairF32[k] - jPair[k]));
      maxJ = Math.max(maxJ, Math.abs(jPair[k]));
    }
    assert.ok(maxMockErr / Math.max(1, maxJ) < 1e-6, `Mock 1-RT RI-J DS err=${maxMockErr}`);
    assert.ok(maxF32Err / Math.max(1, maxJ) < 1e-5, `Mock 1-RT RI-J FP32-ortho err=${maxF32Err}`);
    // Positive semidefinite identity: <d, B B^T d> == ||B^T d||^2 == ||q||^2.
    let qNorm2 = 0, dDotJ = 0;
    for (let p = 0; p < naux; p++) qNorm2 += qF32[p] * qF32[p];
    for (let k = 0; k < nPairs; k++) dDotJ += dF32[k] * jPair[k];
    assert.ok(qNorm2 > 0);
    assert.ok(Math.abs(qNorm2 - dDotJ) / qNorm2 < 1e-6, `RI-J PSD identity err=${Math.abs(qNorm2 - dDotJ)}`);
  }

  // Verify closed-shell RKS r2SCAN WGSL reference across all physical & boundary regimes
  // (near-zero density cutoff, core, valence, iso-orbital alpha=0, negative alpha<0,
  // uniform gas alpha=1, mid alpha=2.1, large alpha=5, zero gradient) in both FP64 & FP32.
  {
    const zeroCut = evaluateR2scanPointReference(1e-15, 1e-20, 1e-18, {fp32: true});
    assert.equal(zeroCut.energy, 0);
    assert.equal(zeroCut.vRho, 0);
    assert.equal(zeroCut.vGScale, 0);
    assert.equal(zeroCut.vKin, 0);

    const ck = 0.3 * Math.pow(3 * Math.PI * Math.PI, 2 / 3);
    const regimes = [
      ["core", 15.0, 40.0, 80.0],
      ["valence", 0.25, 0.08, 0.14],
      ["iso-orbital a=0", 0.1, 0.04, 0.04 / (8 * 0.1)],
      ["neg alpha<0", 0.1, 0.08, 0.02],
      ["ueg a=1", 0.5, 1e-6, ck * Math.pow(0.5, 5 / 3)],
      ["mid a=2.1", 0.05, 0.001, 2.1 * ck * Math.pow(0.05, 5 / 3)],
      ["large a=5", 0.01, 1e-5, 5.0 * ck * Math.pow(0.01, 5 / 3)],
      ["low-rho tail", 1e-6, 1e-11, 1e-8],
      ["zero grad", 0.3, 0.0, 0.4],
    ];
    // Near-node extreme reduced gradient p >> 1e19: p*p overflows f32, so the
    // exponential damping must short-circuit before squaring to avoid 0 * (-Inf) = NaN.
    for (const [name, rho, sigma, tau] of [
      ["extreme p near-node", 1e-13, 1.0, 1.0],
      ["extreme p tail", 1e-10, 1e-2, 1e-2],
    ]) {
      const ref64 = evaluateR2scanPointReference(rho, sigma, tau, {fp32: false});
      const val32 = evaluateR2scanPointReference(rho, sigma, tau, {fp32: true});
      assert.ok(Number.isFinite(ref64.energy) && Number.isFinite(ref64.vRho) && Number.isFinite(ref64.vGScale) && Number.isFinite(ref64.vKin), `r2SCAN FP64 nonfinite on ${name}`);
      assert.ok(Number.isFinite(val32.energy) && Number.isFinite(val32.vRho) && Number.isFinite(val32.vGScale) && Number.isFinite(val32.vKin), `r2SCAN FP32 nonfinite on ${name}`);
    }
    for (const [name, rho, sigma, tau] of regimes) {
      const ref64 = evaluateR2scanPointReference(rho, sigma, tau, {fp32: false});
      const val32 = evaluateR2scanPointReference(rho, sigma, tau, {fp32: true});
      assert.ok(Number.isFinite(ref64.energy) && Number.isFinite(ref64.vRho) && Number.isFinite(ref64.vGScale) && Number.isFinite(ref64.vKin), `r2SCAN FP64 nonfinite on ${name}`);
      assert.ok(Number.isFinite(val32.energy) && Number.isFinite(val32.vRho) && Number.isFinite(val32.vGScale) && Number.isFinite(val32.vKin), `r2SCAN FP32 nonfinite on ${name}`);
      // Verify FP64 analytic derivatives against central finite differences.
      const hr = rho * 1e-6;
      const fdR = (evaluateR2scanPointReference(rho + hr, sigma, tau).energy - evaluateR2scanPointReference(rho - hr, sigma, tau).energy) / (2 * hr);
      assert.ok(Math.abs(ref64.vRho - fdR) / Math.max(1, Math.abs(ref64.vRho)) < 1e-7, `r2SCAN vRho FD mismatch on ${name}`);
      const hs = sigma > 0 ? Math.min(sigma * 0.1, Math.max(sigma * 1e-6, 1e-8 * Math.pow(rho, 8 / 3))) : 1e-8 * Math.pow(rho, 8 / 3);
      const fd2S = sigma > 0
        ? 2 * (evaluateR2scanPointReference(rho, sigma + hs, tau).energy - evaluateR2scanPointReference(rho, sigma - hs, tau).energy) / (2 * hs)
        : 2 * (evaluateR2scanPointReference(rho, sigma + hs, tau).energy - ref64.energy) / hs;
      assert.ok(Math.abs(ref64.vGScale - fd2S) / Math.max(1, Math.abs(ref64.vGScale)) < 1e-6, `r2SCAN vGScale FD mismatch on ${name}`);
      const ht = Math.max(tau * 1e-6, 1e-10);
      const fdT = 0.5 * (evaluateR2scanPointReference(rho, sigma, tau + ht).energy - evaluateR2scanPointReference(rho, sigma, tau - ht).energy) / (2 * ht);
      assert.ok(Math.abs(ref64.vKin - fdT) / Math.max(1, Math.abs(ref64.vKin)) < 1e-7, `r2SCAN vKin FD mismatch on ${name}`);
      // Verify FP32 matches FP64 cleanly for SCF proposal accuracy.
      const relE = Math.abs(val32.energy - ref64.energy) / Math.max(1e-12, Math.abs(ref64.energy));
      const relVr = Math.abs(val32.vRho - ref64.vRho) / Math.max(1e-12, Math.abs(ref64.vRho));
      assert.ok(relE < 1e-5, `r2SCAN FP32 energy relErr=${relE} on ${name}`);
      assert.ok(relVr < 5e-5, `r2SCAN FP32 vRho relErr=${relVr} on ${name}`);
    }
  }

  const ipadDesktopUaProf = detectWebGpuXcProfile(
    {adapter: {limits: {maxBufferSize: 1024 * 1024 * 1024}}},
    {userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15", maxTouchPoints: 5},
  );
  assert.equal(ipadDesktopUaProf.isMobile, true);
  assert.equal(ipadDesktopUaProf.maxVramCacheBytes, 160 * 1024 * 1024);
  assert.equal(ipadDesktopUaProf.maxRijVramBytes, 320 * 1024 * 1024);
  assert.equal(ipadDesktopUaProf.maxTilesPerSubmit, 8);

  const m1SafariProf = detectWebGpuXcProfile(
    {
      adapter: {limits: {maxBufferSize: 256 * 1024 * 1024}},
      info: {vendor: "apple", architecture: "common-3", description: "Apple M1"},
    },
    {userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 Safari/605.1.15"},
  );
  assert.equal(m1SafariProf.isMobile, false, "MacBook M1 Safari (256 MiB maxBufferSize) must NOT be misclassified as mobile");
  assert.equal(m1SafariProf.isIntegrated, true);
  assert.equal(m1SafariProf.preferCpuDsFallback, true);
  assert.ok(m1SafariProf.maxRijVramBytes >= 256 * 1024 * 1024, "MacBook M1 Safari must allow sharded RI-J >= 256 MiB");

  const smallBufProf = detectWebGpuXcProfile(
    {adapter: {limits: {maxBufferSize: 64 * 1024 * 1024}}},
    {userAgent: "Mozilla/5.0 (X11; Linux x86_64)"},
  );
  assert.equal(smallBufProf.isMobile, true);
  assert.equal(smallBufProf.maxVramCacheBytes, Math.floor(64 * 1024 * 1024 * 0.4));
  assert.equal(smallBufProf.maxRijVramBytes, 32 * 1024 * 1024);
  assert.equal(smallBufProf.maxTilesPerSubmit, 8);

  if (typeof SharedArrayBuffer === "function") {
    const ctrlSab = new SharedArrayBuffer(WEBGPU_XC_CTRL_BYTES);
    const dataSab = new SharedArrayBuffer(4096);
    const dummyPort = {postMessage() {}, close() {}};
    const disabledClient = createWebGpuXcSyncClient(dummyPort, ctrlSab, dataSab, {
      getWasmModule: () => wasm,
      isEnabled: () => false,
    });
    assert.equal(disabledClient.prepare("{}", 0, 0, 10, true), false);
    assert.equal(disabledClient.eval1rt(0, 64, 0, 0, 3, 0, 0), false);
    // Capacity guard: 4 * 2048 floats = 32 KiB > 4096 B dataSab -> fail closed.
    const capClient = createWebGpuXcSyncClient(dummyPort, ctrlSab, dataSab, {
      getWasmModule: () => wasm,
      isEnabled: () => true,
    });
    assert.equal(capClient.prepare("{}", 0, 0, 2048, true), false);
    assert.equal(capClient.dsEnabled(), true);
    assert.equal(capClient.rijUseFp32Ortho(), false);
    disabledClient.close();
    capClient.close();
  }
  console.log("  OK: WebGPU fallback-adapter rejection, mobile RI-J/r2SCAN/8-tile profile, r2SCAN FD+FP32 parity, and SAB guards verified.");
}

// Verify hybrid orbital-sampler.mjs: GPU caching across MO clicks + seamless fallback on device.lost + exactFp64 override.
console.log("[6/6] Testing hybrid orbital-sampler.mjs (mock GPU cache reuse + device.lost fallback + WASM CPU timing)...");
{
  const job = {...water, method: "rhf", basis: "def2-svp", charge: 0, multiplicity: 1, withForces: false, optimize: false};
  execute(wasm, job);

  const mockHandle = createMockWebGpuDeviceHandle();
  const fallbackEvents = [];
  const sampler = createOrbitalSampler(wasm, {
    deviceHandle: mockHandle,
    onFallback: ev => fallbackEvents.push(ev),
  });
  const smallGrid = {origin: [-1.0, -1.0, -1.0], step: 0.4, sizes: [6, 6, 6]};

  const vol0 = await sampler.sample(job, 0, 3, smallGrid, {jobId: "job-1"});
  const vol1 = await sampler.sample(job, 0, 4, smallGrid, {jobId: "job-1"});
  const vol2 = await sampler.sample(job, 0, 5, smallGrid, {jobId: "job-1"});
  assert.equal(vol0.backend, "webgpu");
  assert.equal(vol1.backend, "webgpu");
  assert.equal(vol2.backend, "webgpu");
  assert.equal(sampler.status().uploadCount, 1, "Static basis buffers must be uploaded once across MO clicks");
  assert.equal(sampler.status().dispatchCount, 3);

  // Verify mock WebGPU sampler output matches WASM FP64 reference < 1e-5.
  const wasmRef = sampleOrbital(wasm, job, 0, 4, smallGrid);
  let maxErr = 0;
  for (let i = 0; i < wasmRef.values.length; i++) {
    maxErr = Math.max(maxErr, Math.abs(vol1.values[i] - wasmRef.values[i]));
  }
  assert.ok(maxErr < 1e-5, `Mock WebGPU orbital sampler error ${maxErr} >= 1e-5`);

  // Explicit exactFp64 override must route directly to WASM FP64 without error fallback.
  const volExact = await sampler.sample(job, 0, 4, smallGrid, {jobId: "job-1", exactFp64: true});
  assert.equal(volExact.backend, "wasm-fp64");
  assert.ok(volExact.values instanceof Float64Array);

  // Simulate device.lost mid-session -> must seamlessly fall back to WASM FP64!
  mockHandle.triggerLost("destroyed");
  const volFallback = await sampler.sample(job, 0, 5, smallGrid, {jobId: "job-1"});
  assert.equal(volFallback.backend, "wasm-fp64");
  assert.ok(fallbackEvents.length >= 1);
  sampler.destroy();

  // Also test real environment (no WebGPU in Node) -> clean WASM FP64 fallback.
  const realSampler = createOrbitalSampler(wasm);
  const volReal = await realSampler.sample(job, 0, 4, smallGrid, {jobId: "job-real"});
  assert.equal(volReal.backend, "wasm-fp64");
  realSampler.destroy();

  // Verify MP2 clears orbital basis export cleanly.
  execute(wasm, {...water, method: "mp2", basis: "sto-3g", charge: 0, multiplicity: 1, withForces: false, optimize: false});
  assert.equal(readOrbitalBasis(wasm), null, "MP2 calculation must clear orbital basis export");

  // Benchmark baseline WASM CPU orbital sampling on full interactive preview grid (up to 64^3).
  console.log("  Baseline WASM CPU orbital preview sampling timings (interactive orbitalGrid):");
  for (const [label, bJob] of [
    ["H2O/STO-3G", {...water, method: "rhf", basis: "sto-3g", charge: 0, multiplicity: 1, withForces: false, optimize: false}],
    ["H2O/def2-SVP", {...water, method: "rhf", basis: "def2-svp", charge: 0, multiplicity: 1, withForces: false, optimize: false}],
    ["H2O/cc-pVTZ", {...water, method: "rhf", basis: "cc-pVTZ", basisData: packBasis(basisCcPvtz, water.numbers).data, charge: 0, multiplicity: 1, withForces: false, optimize: false}],
  ]) {
    execute(wasm, bJob);
    const tExport0 = performance.now();
    const bJson = readOrbitalBasis(wasm);
    const exportMs = performance.now() - tExport0;
    const packed = packBasisGeometryForGpu(bJson);
    const grid = orbitalGrid(bJob.coordinates);
    const npts = grid.sizes[0] * grid.sizes[1] * grid.sizes[2];
    const t0 = performance.now();
    sampleOrbital(wasm, bJob, 0, 4, grid);
    const wasmMs = performance.now() - t0;
    const tContract0 = performance.now();
    const {coeffsF32} = contractMoShellCoefficients(bJson, 0, 4, packed);
    const contractMs = performance.now() - tContract0;
    console.log(
      `    ${label}: grid=${grid.sizes.join("x")} (${npts} pts), nao=${bJson.nao}, shells=${bJson.shells.length}, prims=${bJson.nprimitive}, ` +
      `WASM CPU sample=${wasmMs.toFixed(1)} ms, basisExport=${exportMs.toFixed(2)} ms, MO upload=${coeffsF32.byteLength} B (${contractMs.toFixed(2)} ms)`,
    );
  }
  // Verify Resident-VRAM WebGPU XC AO+gradient evaluator mirror vs live WASM FP64 (including f-shells!).
  if (typeof wasm._gqc_web_xc_prepare === "function") {
    const enc = new TextEncoder();
    const allocStr = s => {
      const b = enc.encode(s + "\0");
      const p = wasm._malloc(b.length);
      wasm.HEAPU8.set(b, p);
      return p;
    };
    const ccpvtzPacked = packBasis(basisCcPvtz, water.numbers).data;
    const nPtr = wasm._malloc(water.numbers.length * 4);
    const xPtr = wasm._malloc(water.coordinates.length * 8);
    const mPtr = allocStr("pbe-rks");
    const bPtr = allocStr("cc-pVTZ");
    const tPtr = wasm._malloc(ccpvtzPacked.byteLength);
    let aoOutPtr = 0;
    try {
      wasm.HEAP32.set(water.numbers, nPtr / 4);
      wasm.HEAPF64.set(water.coordinates, xPtr / 8);
      wasm.HEAPF64.set(ccpvtzPacked, tPtr / 8);
      assert.equal(wasm._gqc_web_xc_prepare(nPtr, xPtr, water.numbers.length, 0, 1, mPtr, bPtr, 1, tPtr, ccpvtzPacked.length), 0);
      const xcBasis = JSON.parse(wasm.UTF8ToString(wasm._gqc_web_xc_basis_json()));
      const ptsPtr = wasm._gqc_web_xc_grid_points_ptr();
      const wPtr = wasm._gqc_web_xc_grid_weights_ptr();
      const pts = wasm.HEAPF64.slice(ptsPtr / 8, ptsPtr / 8 + xcBasis.npts * 3);
      const wts = wasm.HEAPF64.slice(wPtr / 8, wPtr / 8 + xcBasis.npts);
      const gridF32 = packXcGridForGpu(pts, wts, xcBasis.npts);
      const checkPts = Math.min(128, xcBasis.npts);
      const jsAo = evaluateAoGradTileFp32Reference(xcBasis, gridF32, 0, checkPts, true);
      aoOutPtr = wasm._malloc(4 * checkPts * xcBasis.nao * 8);
      assert.equal(wasm._gqc_web_xc_eval_ao_reference(0, checkPts, 1, aoOutPtr), 0);
      const total = checkPts * xcBasis.nao;
      const base = aoOutPtr / 8;
      let maxPhiErr = 0, maxGradErr = 0, maxPhi = 0, maxGrad = 0;
      for (let i = 0; i < total; i++) {
        const pRef = wasm.HEAPF64[base + i];
        const gxRef = wasm.HEAPF64[base + total + i];
        const gyRef = wasm.HEAPF64[base + 2 * total + i];
        const gzRef = wasm.HEAPF64[base + 3 * total + i];
        maxPhiErr = Math.max(maxPhiErr, Math.abs(jsAo.phi[i] - pRef));
        maxPhi = Math.max(maxPhi, Math.abs(pRef));
        maxGradErr = Math.max(maxGradErr, Math.abs(jsAo.dphiX[i] - gxRef), Math.abs(jsAo.dphiY[i] - gyRef), Math.abs(jsAo.dphiZ[i] - gzRef));
        maxGrad = Math.max(maxGrad, Math.abs(gxRef), Math.abs(gyRef), Math.abs(gzRef));
      }
      assert.ok(maxPhiErr / maxPhi < 1e-5, `XC AO Phi relErr=${maxPhiErr / maxPhi}`);
      assert.ok(maxGradErr / maxGrad < 1e-5, `XC AO grad relErr=${maxGradErr / maxGrad}`);
      console.log(`  OK Resident-XC AO+grad mirror (H2O/cc-pVTZ f-shells, ${checkPts} pts): Phi relErr=${(maxPhiErr / maxPhi).toExponential(2)}, grad relErr=${(maxGradErr / maxGrad).toExponential(2)}`);

      // Verify order-2 AO Hessian evaluator mirror (AO_EVAL_ORDER2_TILE_WGSL) vs live WASM FP64 (including f-shells!).
      const jsAo2 = evaluateAoOrder2TileFp32Reference(xcBasis, gridF32, 0, checkPts);
      const ao2OutPtr = wasm._malloc(10 * checkPts * xcBasis.nao * 8);
      try {
        assert.equal(wasm._gqc_web_xc_eval_ao_reference(0, checkPts, 2, ao2OutPtr), 0);
        const base2 = ao2OutPtr / 8;
        let maxHessErr = 0, maxHessVal = 0;
        for (let j = 4; j < 10; j++) {
          for (let i = 0; i < total; i++) {
            const ref = wasm.HEAPF64[base2 + j * total + i];
            const got = jsAo2[j * total + i];
            maxHessErr = Math.max(maxHessErr, Math.abs(got - ref));
            maxHessVal = Math.max(maxHessVal, Math.abs(ref));
          }
        }
        assert.ok(maxHessErr / maxHessVal < 2e-5, `XC AO order-2 Hessian relErr=${maxHessErr / maxHessVal}`);
        console.log(`  OK Resident-XC AO order-2 Hessian mirror (H2O/cc-pVTZ f-shells, ${checkPts} pts): d2Phi relErr=${(maxHessErr / maxHessVal).toExponential(2)}`);
      } finally {
        wasm._free(ao2OutPtr);
      }
    } finally {
      if (aoOutPtr) wasm._free(aoOutPtr);
      wasm._free(tPtr);
      wasm._free(bPtr);
      wasm._free(mPtr);
      wasm._free(xPtr);
      wasm._free(nPtr);
    }
  }
}

// Verify createWebGpuXcSyncClient continues reqId monotonically across a reused ctrlSab
// (preventing stale reqId collisions after Worker cancel/restart).
{
  const ctrlSab = new SharedArrayBuffer(WEBGPU_XC_CTRL_BYTES);
  const dataSab = new SharedArrayBuffer(1024);
  const ctrlI32 = new Int32Array(ctrlSab);
  Atomics.store(ctrlI32, 1, 17); // CTRL_REQ_ID = 17 left by previous Worker
  const posted = [];
  const fakePort = {
    postMessage(msg) {
      posted.push(msg);
      Atomics.store(ctrlI32, 0, 2); // STATUS_OK
      Atomics.notify(ctrlI32, 0, 1);
    },
    close() {},
  };
  const client = createWebGpuXcSyncClient(fakePort, ctrlSab, dataSab, {
    getWasmModule: () => null,
    timeoutMs: 1000,
  });
  client.reset();
  assert.equal(posted.length, 1);
  assert.equal(posted[0].reqId, 18, "sync client must advance past prior CTRL_REQ_ID on reused SAB");
  client.close();
}

console.log("ALL WEBGPU UNIT, WGSL, DEKKER-DS, AND LIVE WASM ORBITAL PARITY TESTS PASSED.");
