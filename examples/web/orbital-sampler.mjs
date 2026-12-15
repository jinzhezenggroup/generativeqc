/**
 * Thin hybrid orbital volume sampler combining optional WebGPU acceleration with
 * guaranteed WASM FP64 fallback.
 *
 * Designed as a clean drop-in wrapper for worker.mjs (or any web workbench caller):
 *   const sampler = createOrbitalSampler(wasmModule);
 *   const volume = await sampler.sample(orbitalSource, spin, index);
 *
 * Behavior contract:
 *  - Uses WebGPU FP32 grid sampling when a device is available, the calculation exported
 *    a normalized through-f basis snapshot (_gqc_web_orbital_basis_json), and the caller
 *    did not explicitly request exactFp64 (e.g., for downloadable FP64 Cube export).
 *  - Caches static GPU basis buffers per jobId so switching MOs reuses the uploaded
 *    centers/primitives/shells without re-parsing JSON or re-uploading geometry.
 *  - Automatically and silently falls back to WASM FP64 engine.mjs::sampleOrbital on
 *    missing WebGPU, lost GPUDevice, basis export absence, or any GPU dispatch error.
 */

import {orbitalGrid, sampleOrbital} from "./engine.mjs";
import {getSharedWebGpuDevice} from "./webgpu.mjs";
import {readOrbitalBasis, WebGpuOrbitalSampler} from "./webgpu-orbitals.mjs";

export function createOrbitalSampler(wasmModule, {
  preferWebGpu = true,
  gpu,
  deviceHandle: explicitDeviceHandle = null,
  onFallback,
} = {}) {
  let gpuSampler = null;
  let activeDeviceHandle = null;
  let cachedJobKey = null;
  let cachedBasis = null;
  let fallbackCount = 0;
  let gpuSampleCount = 0;
  let lastBackend = null;

  async function ensureGpuSampler() {
    if (!preferWebGpu) return null;
    if (gpuSampler && activeDeviceHandle && !activeDeviceHandle.lost) {
      return gpuSampler;
    }
    if (gpuSampler) {
      gpuSampler.destroy();
      gpuSampler = null;
    }
    const handle = explicitDeviceHandle ?? await getSharedWebGpuDevice({gpu});
    if (!handle || handle.lost) {
      activeDeviceHandle = null;
      return null;
    }
    activeDeviceHandle = handle;
    gpuSampler = new WebGpuOrbitalSampler(handle);
    return gpuSampler;
  }

  function loadBasis(jobKey) {
    if (cachedJobKey === jobKey && cachedBasis) return cachedBasis;
    const basis = readOrbitalBasis(wasmModule);
    if (!basis) return null;
    cachedJobKey = jobKey;
    cachedBasis = basis;
    return basis;
  }

  return {
    /**
     * Sample one canonical MO volume using WebGPU when available, falling back
     * seamlessly to WASM FP64 otherwise.
     */
    async sample(source, spin, index, grid = orbitalGrid(source.coordinates), {
      jobId = source?.id ?? "default",
      exactFp64 = false,
      outputPrecision = "f32",
    } = {}) {
      const started = performance.now();
      const wasmFallback = reason => {
        fallbackCount++;
        lastBackend = "wasm-fp64";
        if (reason) onFallback?.(reason);
        const volume = sampleOrbital(wasmModule, source, spin, index, grid);
        return {...volume, backend: "wasm-fp64", elapsedMs: performance.now() - started};
      };

      if (exactFp64 || !preferWebGpu) {
        return wasmFallback(exactFp64 ? null : {reason: "webgpu-disabled"});
      }

      try {
        const sampler = await ensureGpuSampler();
        if (!sampler) return wasmFallback({reason: "webgpu-unavailable"});
        const basis = loadBasis(jobId);
        if (!basis) return wasmFallback({reason: "basis-export-unavailable"});
        sampler.uploadBasis(basis, jobId);
        const volume = await sampler.sample(spin, index, grid, {
          numbers: source.numbers,
          coordinates: source.coordinates,
          outputPrecision,
        });
        gpuSampleCount++;
        lastBackend = "webgpu";
        return {...volume, elapsedMs: performance.now() - started};
      } catch (error) {
        if (gpuSampler && activeDeviceHandle?.lost) {
          gpuSampler.destroy();
          gpuSampler = null;
          activeDeviceHandle = null;
        }
        return wasmFallback({reason: "webgpu-error", error});
      }
    },

    /** Drop cached basis/MO data when a new electronic calculation starts. */
    invalidate() {
      cachedJobKey = null;
      cachedBasis = null;
      if (gpuSampler) {
        gpuSampler.basisKey = null;
        gpuSampler.basisJson = null;
      }
    },

    status() {
      return {
        webgpuPreferred: preferWebGpu,
        webgpuActive: Boolean(gpuSampler && activeDeviceHandle && !activeDeviceHandle.lost),
        gpuSampleCount,
        fallbackCount,
        lastBackend,
        cachedJobKey,
        uploadCount: gpuSampler?.uploadCount ?? 0,
        dispatchCount: gpuSampler?.dispatchCount ?? 0,
      };
    },

    destroy() {
      cachedJobKey = null;
      cachedBasis = null;
      gpuSampler?.destroy();
      gpuSampler = null;
      activeDeviceHandle = null;
    },
  };
}

/** One-shot helper for callers that do not manage a long-lived sampler instance. */
export async function sampleOrbitalAuto(wasmModule, source, spin, index, grid, options = {}) {
  const sampler = createOrbitalSampler(wasmModule, options);
  try {
    return await sampler.sample(source, spin, index, grid, options);
  } finally {
    sampler.destroy();
  }
}
