/**
 * WebGPU device discovery, capability probing, and fail-closed fallback helpers.
 *
 * Every entrypoint in this module fails closed (returning null or {available: false})
 * when WebGPU is absent, blocked by browser policy, below compute limits, or loses
 * its GPUDevice. Callers always keep the WASM FP64 CPU path as the guaranteed fallback.
 */

export const WEBGPU_MIN_LIMITS = Object.freeze({
  maxStorageBufferBindingSize: 16 * 1024 * 1024, // 16 MiB
  maxBufferSize: 16 * 1024 * 1024,
  maxComputeWorkgroupsPerDimension: 256,
  maxComputeInvocationsPerWorkgroup: 64,
  maxComputeWorkgroupSizeX: 64,
  maxComputeWorkgroupStorageSize: 4096, // 4 KiB covers 16x16 Dekker vec2<f32> GEMM tiles
});

const TRACKED_LIMIT_KEYS = Object.freeze([
  "maxStorageBufferBindingSize",
  "maxBufferSize",
  "maxComputeWorkgroupsPerDimension",
  "maxComputeInvocationsPerWorkgroup",
  "maxComputeWorkgroupSizeX",
  "maxComputeWorkgroupSizeY",
  "maxComputeWorkgroupSizeZ",
  "maxComputeWorkgroupStorageSize",
  "maxStorageBuffersPerShaderStage",
]);

function snapshotLimits(rawLimits) {
  const limits = {};
  for (const key of TRACKED_LIMIT_KEYS) {
    const value = rawLimits?.[key];
    limits[key] = typeof value === "number" && Number.isFinite(value) ? value : 0;
  }
  return Object.freeze(limits);
}

function checkMinimumLimits(limits, minLimits) {
  const unmet = [];
  for (const [key, minimum] of Object.entries(minLimits)) {
    const actual = limits[key] ?? 0;
    if (actual < minimum) {
      unmet.push({key, actual, minimum});
    }
  }
  return unmet;
}

async function readAdapterInfo(adapter) {
  try {
    if (adapter?.info && typeof adapter.info === "object") {
      return Object.freeze({
        vendor: String(adapter.info.vendor ?? ""),
        architecture: String(adapter.info.architecture ?? ""),
        device: String(adapter.info.device ?? ""),
        description: String(adapter.info.description ?? ""),
        isFallbackAdapter: Boolean(adapter.info.isFallbackAdapter ?? adapter.isFallbackAdapter),
      });
    }
    if (typeof adapter?.requestAdapterInfo === "function") {
      const info = await adapter.requestAdapterInfo();
      return Object.freeze({
        vendor: String(info?.vendor ?? ""),
        architecture: String(info?.architecture ?? ""),
        device: String(info?.device ?? ""),
        description: String(info?.description ?? ""),
        isFallbackAdapter: Boolean(info?.isFallbackAdapter ?? adapter.isFallbackAdapter),
      });
    }
  } catch {
    // Adapter info is purely diagnostic; never block compute probing on it.
  }
  return null;
}

/**
 * Format a compact, user-facing WebGPU adapter label (e.g. "Apple GPU",
 * "NVIDIA · Blackwell", "AMD · RDNA") without leaking empty fields.
 */
export function formatWebGpuAdapterLabel(info) {
  if (!info || typeof info !== "object") return "WebGPU";
  const desc = String(info.description ?? "").trim();
  const device = String(info.device ?? "").trim();
  const vendor = String(info.vendor ?? "").trim();
  const arch = String(info.architecture ?? "").trim();
  if (/apple/i.test(vendor) || /apple/i.test(desc)) {
    return desc && desc.length <= 32 ? desc : "Apple GPU";
  }
  if (desc && desc.length <= 36) return desc;
  const parts = [];
  if (vendor) parts.push(vendor.toUpperCase() === vendor ? vendor : vendor.replace(/^\w/, c => c.toUpperCase()));
  if (arch && arch.toLowerCase() !== vendor.toLowerCase()) parts.push(arch);
  else if (device && device.toLowerCase() !== vendor.toLowerCase()) parts.push(device);
  return parts.length > 0 ? parts.join(" · ") : "WebGPU";
}

/**
 * Probe WebGPU availability and compute limits without throwing.
 * Safe in browsers, Dedicated Workers, and Node.js.
 */
export async function probeWebGpu({
  gpu = globalThis.navigator?.gpu,
  powerPreference = "high-performance",
  minLimits = WEBGPU_MIN_LIMITS,
  allowFallbackAdapter = true,
} = {}) {
  if (!gpu || typeof gpu.requestAdapter !== "function") {
    return {
      available: false,
      reason: "no-webgpu",
      adapter: null,
      limits: null,
      features: [],
      hasShaderF16: false,
      hasTimestampQuery: false,
      info: null,
    };
  }

  let adapter = null;
  let lastError = null;
  if (powerPreference) {
    try {
      adapter = await gpu.requestAdapter({powerPreference});
    } catch (error) {
      lastError = error;
    }
  }
  // iOS Safari / WebKit (e.g. Low Power Mode or option-validation quirks) can reject
  // or return null for {powerPreference}; retry a bare requestAdapter() before giving up.
  if (!adapter) {
    try {
      adapter = await gpu.requestAdapter();
      if (adapter) lastError = null;
    } catch (error) {
      lastError = error;
    }
  }

  if (!adapter) {
    if (lastError) {
      return {
        available: false,
        reason: "adapter-error",
        error: lastError?.message ?? String(lastError),
        adapter: null,
        limits: null,
        features: [],
        hasShaderF16: false,
        hasTimestampQuery: false,
        info: null,
      };
    }
    return {
      available: false,
      reason: "no-adapter",
      adapter: null,
      limits: null,
      features: [],
      hasShaderF16: false,
      hasTimestampQuery: false,
      info: null,
    };
  }

  const limits = snapshotLimits(adapter.limits);
  const features = adapter.features ? Array.from(adapter.features) : [];
  const info = await readAdapterInfo(adapter);
  if (!allowFallbackAdapter && info?.isFallbackAdapter) {
    return {
      available: false,
      reason: "fallback-adapter",
      adapter,
      limits,
      features,
      hasShaderF16: features.includes("shader-f16"),
      hasTimestampQuery: features.includes("timestamp-query"),
      info,
    };
  }
  const unmetLimits = checkMinimumLimits(limits, minLimits);
  if (unmetLimits.length > 0) {
    return {
      available: false,
      reason: "insufficient-limits",
      unmetLimits,
      adapter,
      limits,
      features,
      hasShaderF16: features.includes("shader-f16"),
      hasTimestampQuery: features.includes("timestamp-query"),
      info,
    };
  }

  return {
    available: true,
    reason: "ok",
    adapter,
    limits,
    features,
    hasShaderF16: features.includes("shader-f16"),
    hasTimestampQuery: features.includes("timestamp-query"),
    info,
  };
}

/**
 * Acquire a WebGPU device handle with device.lost tracking and safe limit checks.
 * Returns null cleanly whenever WebGPU is unavailable or device creation fails.
 */
export async function acquireWebGpuDevice({
  gpu = globalThis.navigator?.gpu,
  powerPreference = "high-performance",
  minLimits = WEBGPU_MIN_LIMITS,
  allowFallbackAdapter = true,
  optionalFeatures = [],
  requiredLimits = {},
  label = "generativeqc-webgpu",
  onLost,
} = {}) {
  const probe = await probeWebGpu({gpu, powerPreference, minLimits, allowFallbackAdapter});
  if (!probe.available || !probe.adapter || typeof probe.adapter.requestDevice !== "function") {
    return null;
  }

  const grantedFeatures = optionalFeatures.filter(feature => probe.features.includes(feature));
  // Request up to 256 MiB storage bindings when the adapter supports it so
  // larger DFT grid contractions are not capped at the 128 MiB spec default.
  const defaultLimitTargets = {
    maxStorageBufferBindingSize: 256 * 1024 * 1024,
    maxBufferSize: 256 * 1024 * 1024,
  };
  const mergedLimits = {...defaultLimitTargets, ...requiredLimits};
  const clampedLimits = {};
  for (const [key, requested] of Object.entries(mergedLimits)) {
    const adapterMax = probe.limits[key];
    if (typeof requested === "number" && Number.isFinite(requested) && adapterMax > 0) {
      clampedLimits[key] = Math.min(requested, adapterMax);
    }
  }

  let device = null;
  const hasExplicitRequest = grantedFeatures.length > 0 || Object.keys(clampedLimits).length > 0;
  try {
    const descriptor = {label};
    if (grantedFeatures.length > 0) descriptor.requiredFeatures = grantedFeatures;
    if (Object.keys(clampedLimits).length > 0) descriptor.requiredLimits = clampedLimits;
    device = await probe.adapter.requestDevice(descriptor);
  } catch {
    device = null;
  }

  // Stepped fallback for WebKit/Metal: if a >256 MiB limit (e.g. 512 MiB / 1 GiB)
  // was rejected, retry clamped to 256 MiB before falling all the way back to spec defaults.
  const STEP_CAP_BYTES = 256 * 1024 * 1024;
  if (!device && Object.keys(clampedLimits).length > 0) {
    const steppedLimits = {};
    let shrunk = false;
    for (const [key, val] of Object.entries(clampedLimits)) {
      if ((key === "maxStorageBufferBindingSize" || key === "maxBufferSize") && val > STEP_CAP_BYTES) {
        steppedLimits[key] = STEP_CAP_BYTES;
        shrunk = true;
      } else {
        steppedLimits[key] = val;
      }
    }
    if (shrunk) {
      try {
        device = await probe.adapter.requestDevice({label, requiredLimits: steppedLimits});
      } catch {
        device = null;
      }
    }
  }

  // On iOS WebKit / Metal, requesting any explicit requiredLimits near adapter.limits
  // (or optional features) can fail requestDevice even when default spec limits succeed.
  // Retry once with default limits and still enforce checkMinimumLimits below.
  if (!device && hasExplicitRequest) {
    try {
      device = await probe.adapter.requestDevice({label});
    } catch {
      device = null;
    }
  }

  if (!device) return null;

  const deviceLimits = snapshotLimits(device.limits ?? probe.limits);
  const unmet = checkMinimumLimits(deviceLimits, minLimits);
  if (unmet.length > 0) {
    try {
      device.destroy?.();
    } catch {
      // Ignore cleanup errors on rejected device.
    }
    return null;
  }

  let isLost = false;
  let lostInfo = null;
  let destroyed = false;
  const lostListeners = new Set();
  if (typeof onLost === "function") lostListeners.add(onLost);

  const notifyLost = info => {
    if (isLost) return;
    isLost = true;
    lostInfo = info ?? {reason: "unknown", message: "WebGPU device lost"};
    for (const listener of lostListeners) {
      try {
        listener(lostInfo);
      } catch {
        // Never allow a user callback to create an unhandled rejection.
      }
    }
  };

  if (device.lost && typeof device.lost.then === "function") {
    device.lost.then(notifyLost, error => {
      notifyLost({reason: "unknown", message: error?.message ?? String(error)});
    });
  }

  return {
    device,
    adapter: probe.adapter,
    limits: deviceLimits,
    features: device.features ? Array.from(device.features) : grantedFeatures,
    info: probe.info,
    get lost() {
      return isLost || destroyed;
    },
    get destroyed() {
      return destroyed;
    },
    get lostInfo() {
      return lostInfo;
    },
    onLost(listener) {
      if (typeof listener !== "function") return () => {};
      if (isLost) {
        try {
          listener(lostInfo);
        } catch {
          // Ignore callback error.
        }
        return () => {};
      }
      lostListeners.add(listener);
      return () => lostListeners.delete(listener);
    },
    fitsStorageBuffer(byteLength) {
      return (
        !isLost &&
        !destroyed &&
        Number.isFinite(byteLength) &&
        byteLength >= 0 &&
        byteLength <= deviceLimits.maxStorageBufferBindingSize &&
        byteLength <= deviceLimits.maxBufferSize
      );
    },
    fitsWorkgroups(x, y = 1, z = 1) {
      const cap = deviceLimits.maxComputeWorkgroupsPerDimension;
      return (
        !isLost &&
        !destroyed &&
        x >= 1 &&
        y >= 1 &&
        z >= 1 &&
        x <= cap &&
        y <= cap &&
        z <= cap
      );
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      isLost = true;
      lostInfo ??= {reason: "destroyed", message: "Device destroyed by caller"};
      try {
        device.destroy?.();
      } catch {
        // Ignore teardown failures.
      }
    },
  };
}

let sharedHandle = null;
let sharedPending = null;

/**
 * Obtain a process/worker-shared WebGPU device handle. If the cached device was
 * lost unexpectedly, transparently attempts re-acquisition once on the next call.
 */
export async function getSharedWebGpuDevice(options = {}) {
  if (sharedHandle && !sharedHandle.lost) return sharedHandle;
  if (sharedHandle && sharedHandle.lost) sharedHandle = null;
  if (sharedPending) return sharedPending;

  sharedPending = acquireWebGpuDevice({
    ...options,
    onLost(info) {
      if (sharedHandle?.lostInfo === info || sharedHandle?.lost) {
        sharedHandle = null;
      }
      options.onLost?.(info);
    },
  }).then(
    handle => {
      sharedPending = null;
      if (handle && !handle.lost) sharedHandle = handle;
      return handle;
    },
    () => {
      sharedPending = null;
      return null;
    },
  );
  return sharedPending;
}

/** Destroy and forget the shared WebGPU device handle (useful for cleanup/tests). */
export function resetSharedWebGpuDevice() {
  if (sharedHandle) {
    sharedHandle.destroy();
    sharedHandle = null;
  }
  sharedPending = null;
}

/**
 * Run a WebGPU compute operation with guaranteed fail-closed fallback to a CPU/WASM path.
 */
export async function withWebGpuFallback(gpuFn, fallbackFn, {deviceHandle, onFallback} = {}) {
  if (!deviceHandle || deviceHandle.lost) {
    onFallback?.({reason: "webgpu-unavailable"});
    return fallbackFn("webgpu-unavailable");
  }
  try {
    const result = await gpuFn(deviceHandle);
    if (deviceHandle.lost) {
      throw new Error("WebGPU device was lost during compute execution.");
    }
    return result;
  } catch (error) {
    onFallback?.({reason: "webgpu-error", error});
    return fallbackFn(error);
  }
}
