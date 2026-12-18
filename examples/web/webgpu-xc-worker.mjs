/**
 * Resident-VRAM WebGPU DFT/XC Synchronous RPC Worker & Protocol.
 *
 * Architecture (iPhone iOS 26+ Safari & Desktop GPU safe):
 *   - Spawned by app.mjs as a sibling top-level Dedicated Worker (NO nested
 *     Workers inside worker.mjs, keeping WebKit/iOS Safari safe).
 *   - Connected directly to worker.mjs via MessageChannel + SharedArrayBuffer:
 *     worker.mjs (WASM C++ thread) parks synchronously in Atomics.wait() with
 *     a finite 30 s timeout while this responder executes async WebGPU passes
 *     and wakes it via Atomics.notify().
 *   - If a WebKit/Safari build exposes navigator.gpu only on window and not in
 *     Dedicated Workers, app.mjs imports `createWebGpuXcResponder` from this
 *     exact module and hosts the async responder on the main thread using the
 *     identical SAB + Atomics.notify protocol (never blocking the main thread).
 *   - Rejects software fallback adapters (isFallbackAdapter === true) by
 *     default so systems without hardware WebGPU fail closed to WASM CPU.
 */

import {acquireWebGpuDevice, formatWebGpuAdapterLabel, probeWebGpu} from "./webgpu.mjs";
import {WebGpuResidentRijEngine} from "./webgpu-rij.mjs";
import {WebGpuResidentXcEngine, detectWebGpuXcProfile} from "./webgpu-xc.mjs";

export const WEBGPU_XC_CTRL_BYTES = 64;
export const CTRL_STATUS = 0;      // Int32[0]: STATUS_*
export const CTRL_REQ_ID = 1;      // Int32[1]: monotonic sequence ID
export const CTRL_OUT_FLOATS = 2;  // Int32[2]: output Float32 count in dataSab
export const CTRL_ERR_CODE = 3;    // Int32[3]: ERR_*
export const CTRL_ENERGY_F64 = 2;  // Float64[2] (byte 16): E_xc (FP64)
export const CTRL_ELEC_F64 = 3;    // Float64[3] (byte 24): integrated electrons (FP64)
export const CTRL_GPU_MS_F64 = 4;  // Float64[4] (byte 32): GPU elapsed ms
export const CTRL_CAP_FLAGS = 10;  // Int32[10] (byte 40): responder capability bitmask

export const CAP_FLAG_READY = 1 << 0;
export const CAP_FLAG_DS_ENABLED = 1 << 1;
export const CAP_FLAG_RIJ_FP32_ORTHO = 1 << 2;

export const STATUS_IDLE = 0;
export const STATUS_PENDING = 1;
export const STATUS_OK = 2;
export const STATUS_ERROR = 3;

export const ERR_NONE = 0;
export const ERR_DEVICE_LOST = 1;
export const ERR_CAPACITY = 2;
export const ERR_RUNTIME = 3;

export const WEBGPU_XC_DEFAULT_TIMEOUT_MS = 30000;

/**
 * Create an async WebGPU XC responder that services synchronous SharedArrayBuffer
 * RPC requests from worker.mjs. Safe to run in either a sibling Dedicated Worker
 * or on the main thread (Safari fallback where Worker lacks navigator.gpu).
 */
export async function createWebGpuXcResponder({
  gpu = globalThis.navigator?.gpu,
  allowFallbackAdapter = false,
  simulateMobile = false,
  onDeviceLost,
} = {}) {
  const probe = await probeWebGpu({gpu, allowFallbackAdapter});
  if (!probe.available) {
    return {
      available: false,
      reason: probe.reason,
      adapterLabel: probe.info ? formatWebGpuAdapterLabel(probe.info) : "",
      info: probe.info ?? null,
      profile: null,
      attachPort() {},
      destroy() {},
    };
  }

  let deviceHandle = null;
  let engine = null;
  let rijEngine = null;
  let profile = null;
  let adapterLabel = formatWebGpuAdapterLabel(probe.info);
  let destroyed = false;
  let activePort = null;

  const acquireFreshEngine = async () => {
    rijEngine?.destroy();
    rijEngine = null;
    engine?.destroy();
    engine = null;
    deviceHandle?.destroy?.();
    deviceHandle = await acquireWebGpuDevice({
      gpu,
      allowFallbackAdapter,
      requiredLimits: simulateMobile
        ? {
            maxStorageBufferBindingSize: 128 * 1024 * 1024,
            maxBufferSize: 256 * 1024 * 1024,
          }
        : {
            maxStorageBufferBindingSize: 512 * 1024 * 1024,
            maxBufferSize: 1024 * 1024 * 1024,
          },
      label: "generativeqc-webgpu-xc",
      onLost: lostInfo => {
        if (!destroyed) onDeviceLost?.(lostInfo);
      },
    });
    if (!deviceHandle) return false;
    adapterLabel = formatWebGpuAdapterLabel(deviceHandle.info ?? probe.info);
    const baseProfile = simulateMobile
      ? detectWebGpuXcProfile(deviceHandle, {
          userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 26_0 like Mac OS X) AppleWebKit/605.1.15",
          maxTouchPoints: 5,
        })
      : detectWebGpuXcProfile(deviceHandle);
    engine = new WebGpuResidentXcEngine(deviceHandle, {
      tilePoints: baseProfile.tilePoints,
      dsTilePoints: baseProfile.dsTilePoints,
      maxVramCacheBytes: baseProfile.maxVramCacheBytes,
      maxMemoryBytes: baseProfile.maxMemoryBytes,
      maxTilesPerSubmit: baseProfile.maxTilesPerSubmit,
      dsMaxTilesPerSubmit: baseProfile.dsMaxTilesPerSubmit,
    });
    let dsAllowed = !baseProfile.preferCpuDsFallback;
    let dsProbeGflops = null;
    if (simulateMobile) {
      dsAllowed = false;
    } else {
      try {
        const cal = await engine.calibrateDsThroughput();
        if (cal?.supported && Number.isFinite(cal.gflops)) {
          dsProbeGflops = cal.gflops;
          const minGflops = baseProfile.preferCpuDsFallback ? 3.0 : 0.8;
          dsAllowed = cal.gflops >= minGflops;
        }
      } catch {
        dsAllowed = !baseProfile.preferCpuDsFallback;
      }
    }
    // Decouple WebGPU RI-J VRAM availability from Dekker DS support: on mobile
    // and iGPU devices with dsEnabled === false, RI-J uses fast pure-FP32
    // upload orthonormalization (`useFp32Ortho: true`) + pure-FP32 1-RT contractions.
    const rijFp32Ortho = !dsAllowed;
    profile = Object.freeze({
      ...baseProfile,
      dsEnabled: dsAllowed,
      dsProbeGflops,
      maxRijVramBytes: baseProfile.maxRijVramBytes,
      rijFp32Ortho,
    });
    rijEngine = new WebGpuResidentRijEngine(deviceHandle, {
      maxVramBytes: profile.maxRijVramBytes,
      useFp32Ortho: rijFp32Ortho,
    });
    return true;
  };

  const ok = await acquireFreshEngine();
  if (!ok) {
    return {
      available: false,
      reason: "device-error",
      adapterLabel,
      info: probe.info ?? null,
      profile: null,
      attachPort() {},
      destroy() {},
    };
  }

  const attachPort = (port, ctrlSab, dataSab) => {
    if (activePort && activePort !== port) {
      try {
        activePort.onmessage = null;
        activePort.close?.();
      } catch {
        // Ignore cleanup errors on previous port.
      }
    }
    activePort = port;
    if (!port || !ctrlSab || !dataSab) return;

    const ctrlI32 = new Int32Array(ctrlSab);
    const ctrlF64 = new Float64Array(ctrlSab);
    const dataF32 = new Float32Array(dataSab);
    const dataF64 = new Float64Array(dataSab);
    const maxFloats = dataF32.length;
    const maxDoubles = dataF64.length;
    let queue = Promise.resolve();

    const publishCapabilities = () => {
      let flags = CAP_FLAG_READY;
      if (profile?.dsEnabled) flags |= CAP_FLAG_DS_ENABLED;
      if (profile?.rijFp32Ortho) flags |= CAP_FLAG_RIJ_FP32_ORTHO;
      Atomics.store(ctrlI32, CTRL_CAP_FLAGS, flags);
    };
    publishCapabilities();

    const finishRequest = (reqId, status, {outFloats = 0, errCode = ERR_NONE, energy = 0, electrons = 0, gpuMs = 0} = {}) => {
      // Guard against writing into the SAB if the caller already timed out and moved on.
      if (Atomics.load(ctrlI32, CTRL_REQ_ID) !== reqId) return;
      ctrlI32[CTRL_OUT_FLOATS] = outFloats;
      ctrlI32[CTRL_ERR_CODE] = errCode;
      ctrlF64[CTRL_ENERGY_F64] = energy;
      ctrlF64[CTRL_ELEC_F64] = electrons;
      ctrlF64[CTRL_GPU_MS_F64] = gpuMs;
      Atomics.store(ctrlI32, CTRL_STATUS, status);
      Atomics.notify(ctrlI32, CTRL_STATUS, 1);
    };

    const handleMessage = async msg => {
      if (!msg || typeof msg.reqId !== "number") return;
      const {op, reqId} = msg;
      if (destroyed) {
        finishRequest(reqId, STATUS_ERROR, {errCode: ERR_DEVICE_LOST});
        return;
      }
      try {
        if (op === "reset") {
          rijEngine?.destroy();
          engine?.destroy();
          if (deviceHandle && !deviceHandle.lost) {
            engine = new WebGpuResidentXcEngine(deviceHandle, {
              tilePoints: profile.tilePoints,
              dsTilePoints: profile.dsTilePoints,
              maxVramCacheBytes: profile.maxVramCacheBytes,
              maxMemoryBytes: profile.maxMemoryBytes,
              maxTilesPerSubmit: profile.maxTilesPerSubmit,
              dsMaxTilesPerSubmit: profile.dsMaxTilesPerSubmit,
            });
            rijEngine = new WebGpuResidentRijEngine(deviceHandle, {
              maxVramBytes: profile.maxRijVramBytes,
              useFp32Ortho: Boolean(profile.rijFp32Ortho),
            });
          }
          publishCapabilities();
          finishRequest(reqId, STATUS_OK);
          return;
        }

        // Recover transparently if the GPU device was lost between jobs/iterations.
        if (!deviceHandle || deviceHandle.lost || !engine || !rijEngine) {
          const recovered = await acquireFreshEngine();
          if (!recovered) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_DEVICE_LOST});
            return;
          }
          publishCapabilities();
          // After device recovery, geometry VRAM buffers are gone; only `prepare`,
          // `rijPrepare`, or `rijPrepareF32` can proceed directly, while eval ops fail closed so C++ re-prepares.
          if (op !== "prepare" && op !== "rijPrepare" && op !== "rijPrepareF32") {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_DEVICE_LOST});
            return;
          }
        }

        if (op === "prepare") {
          const {basisJson, npts, needGrad, pointsF64} = msg;
          const neededFloats = pointsF64 ? 7 * npts : 4 * npts;
          if (!basisJson || !Number.isInteger(npts) || npts <= 0 || neededFloats > maxFloats) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          // Skip tiny grids where GPU submit/mapAsync latency exceeds multi-core CPU SIMD128.
          if (profile?.minWorkScore > 0) {
            try {
              const parsedBasis = typeof basisJson === "string" ? JSON.parse(basisJson) : basisJson;
              const nao = Number(parsedBasis?.nao ?? 0);
              if (nao > 0 && npts * nao < profile.minWorkScore) {
                finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
                return;
              }
            } catch { /* Let prepareGeometry validate malformed JSON. */ }
          }
          const points = pointsF64 ? dataF64.subarray(0, 3 * npts) : dataF32.subarray(0, 3 * npts);
          const weights = pointsF64 ? dataF32.subarray(6 * npts, 7 * npts) : dataF32.subarray(3 * npts, 4 * npts);
          const info = engine.prepareGeometry(basisJson, points, weights, npts, {needGrad: Boolean(needGrad)});
          finishRequest(reqId, STATUS_OK, {gpuMs: info.setupMs});
          return;
        }

        if (op === "eval1rt") {
          const {nao, nocc, isPbe, functionalId} = msg;
          const effFuncId =
            Number.isInteger(functionalId) ? functionalId : isPbe ? 1 : 0;
          const useFactor = Number.isInteger(nocc) && nocc > 0;
          const inCount = useFactor ? nao * nocc : nao * nao;
          const outCount = nao * nao;
          if (inCount > maxFloats || outCount > maxFloats || !engine.geometry) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const inputCopy = dataF32.slice(0, inCount);
          const res = await engine.evaluateInGpuLdaPbe(useFactor ? null : inputCopy, {
            isPbe: effFuncId === 1,
            functionalId: effFuncId,
            factorB: useFactor ? inputCopy : null,
            nocc: useFactor ? nocc : 0,
          });
          if (Atomics.load(ctrlI32, CTRL_REQ_ID) !== reqId) return;
          dataF32.set(res.potential, 0);
          finishRequest(reqId, STATUS_OK, {
            outFloats: res.potential.length,
            energy: res.energy,
            electrons: res.electrons,
            gpuMs: res.elapsedMs,
          });
          return;
        }

        if (op === "passA") {
          const {nao, nocc, needGrad, needTau, npts} = msg;
          const useFactor = Number.isInteger(nocc) && nocc > 0;
          const inCount = useFactor ? nao * nocc : nao * nao;
          const outCount = 5 * npts;
          if (inCount > maxFloats || outCount > maxFloats || !engine.geometry) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const inputCopy = dataF32.slice(0, inCount);
          const res = await engine.evaluateHybridPassA(useFactor ? null : inputCopy, {
            needGrad: Boolean(needGrad),
            needTau: Boolean(needTau),
            factorB: useFactor ? inputCopy : null,
            nocc: useFactor ? nocc : 0,
          });
          if (Atomics.load(ctrlI32, CTRL_REQ_ID) !== reqId) return;
          dataF32.set(res.featuresF32, 0);
          finishRequest(reqId, STATUS_OK, {
            outFloats: res.featuresF32.length,
            gpuMs: res.passAMs,
          });
          return;
        }

        if (op === "passB") {
          const {npts, nao, needGrad, needTau, scaleGga, scaleTau} = msg;
          const inCount = 5 * npts;
          const outCount = nao * nao;
          if (inCount > maxFloats || outCount > maxFloats || !engine.geometry) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const weightsCopy = dataF32.slice(0, inCount);
          const res = await engine.evaluateHybridPassB(weightsCopy, {
            needGrad: Boolean(needGrad),
            needTau: Boolean(needTau),
            scaleGga: Number.isFinite(scaleGga) ? scaleGga : 1.0,
            scaleTau: Number.isFinite(scaleTau) ? scaleTau : 1.0,
          });
          if (Atomics.load(ctrlI32, CTRL_REQ_ID) !== reqId) return;
          dataF32.set(res.potential, 0);
          finishRequest(reqId, STATUS_OK, {
            outFloats: res.potential.length,
            gpuMs: res.passBMs,
          });
          return;
        }

        if (op === "passADs") {
          if (profile && profile.dsEnabled === false) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const {nao, nocc, needGrad, needTau, npts} = msg;
          const useFactor = Number.isInteger(nocc) && nocc > 0;
          const inCount = useFactor ? nao * nocc : nao * nao;
          const outCount = 5 * npts;
          if (inCount > maxDoubles || outCount > maxDoubles || !engine.geometry?.pointsF64) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const inputCopy = dataF64.slice(0, inCount);
          const res = await engine.evaluateHybridDsPassA(useFactor ? null : inputCopy, {
            needGrad: Boolean(needGrad),
            needTau: Boolean(needTau),
            factorBF64: useFactor ? inputCopy : null,
            nocc: useFactor ? nocc : 0,
          });
          if (Atomics.load(ctrlI32, CTRL_REQ_ID) !== reqId) return;
          dataF64.set(res.featuresF64, 0);
          finishRequest(reqId, STATUS_OK, {
            outFloats: res.featuresF64.length,
            gpuMs: res.passAMs,
          });
          return;
        }

        if (op === "passBDs") {
          if (profile && profile.dsEnabled === false) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const {npts, nao, needGrad, needTau} = msg;
          const inCount = 5 * npts;
          const outCount = nao * nao;
          if (inCount > maxDoubles || outCount > maxDoubles || !engine.geometry?.pointsF64) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const weightsCopy = dataF64.slice(0, inCount);
          const res = await engine.evaluateHybridDsPassB(weightsCopy, {
            needGrad: Boolean(needGrad),
            needTau: Boolean(needTau),
          });
          if (Atomics.load(ctrlI32, CTRL_REQ_ID) !== reqId) return;
          dataF64.set(res.potentialF64, 0);
          finishRequest(reqId, STATUS_OK, {
            outFloats: res.potentialF64.length,
            gpuMs: res.passBMs,
          });
          return;
        }

        if (op === "rijPrepare") {
          const {nPairs, naux, maxChunkPairs} = msg;
          const rFloats = 2 * naux * naux;
          if (!Number.isInteger(rFloats) || rFloats <= 0 || rFloats > maxFloats) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const rDsCopy = dataF32.slice(0, rFloats);
          const prep = rijEngine.prepare(nPairs, naux, maxChunkPairs, rDsCopy);
          if (!prep.ok) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          finishRequest(reqId, STATUS_OK, {outFloats: 0});
          return;
        }

        if (op === "rijPrepareF32") {
          const {nPairs, naux, maxChunkPairs} = msg;
          const rFloats = naux * naux;
          if (!Number.isInteger(rFloats) || rFloats <= 0 || rFloats > maxFloats) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const rF32Copy = dataF32.slice(0, rFloats);
          const prep = rijEngine.prepareF32(nPairs, naux, maxChunkPairs, rF32Copy);
          if (!prep.ok) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          finishRequest(reqId, STATUS_OK, {outFloats: 0});
          return;
        }

        if (op === "rijUploadChunkDs") {
          const {pairOffset, pairCount, naux} = msg;
          const count = 2 * pairCount * naux;
          if (!Number.isInteger(count) || count <= 0 || count > maxFloats || !rijEngine.state) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const chunkCopy = dataF32.slice(0, count);
          rijEngine.uploadChunkDs(pairOffset, pairCount, chunkCopy);
          finishRequest(reqId, STATUS_OK, {outFloats: 0});
          return;
        }

        if (op === "rijUploadChunkF32") {
          const {pairOffset, pairCount, naux} = msg;
          const count = pairCount * naux;
          if (!Number.isInteger(count) || count <= 0 || count > maxFloats || !rijEngine.state) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const chunkCopy = dataF32.slice(0, count);
          rijEngine.uploadChunkF32(pairOffset, pairCount, chunkCopy);
          finishRequest(reqId, STATUS_OK, {outFloats: 0});
          return;
        }

        if (op === "rijFinishUpload") {
          if (!rijEngine.state) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_RUNTIME});
            return;
          }
          await rijEngine.finishUpload();
          finishRequest(reqId, STATUS_OK, {outFloats: 0});
          return;
        }

        if (op === "rijContract") {
          const {nPairs} = msg;
          if (nPairs > maxFloats || !rijEngine.state) {
            finishRequest(reqId, STATUS_ERROR, {errCode: ERR_CAPACITY});
            return;
          }
          const dPairCopy = dataF32.slice(0, nPairs);
          const res = await rijEngine.evalContract(dPairCopy);
          if (Atomics.load(ctrlI32, CTRL_REQ_ID) !== reqId) return;
          dataF32.set(res.jPairF32, 0);
          finishRequest(reqId, STATUS_OK, {outFloats: res.jPairF32.length, gpuMs: res.elapsedMs});
          return;
        }

        finishRequest(reqId, STATUS_ERROR, {errCode: ERR_RUNTIME});
      } catch (error) {
        const isCapacity = error?.name === "WebGpuCapacityError";
        const isLost = Boolean(deviceHandle?.lost);
        finishRequest(reqId, STATUS_ERROR, {
          errCode: isLost ? ERR_DEVICE_LOST : isCapacity ? ERR_CAPACITY : ERR_RUNTIME,
        });
      }
    };

    port.onmessage = event => {
      queue = queue.then(() => handleMessage(event.data));
    };
    port.start?.();
  };

  return {
    available: true,
    reason: "ok",
    get adapterLabel() {
      return adapterLabel;
    },
    info: deviceHandle.info ?? probe.info ?? null,
    profile,
    attachPort,
    destroy() {
      destroyed = true;
      try {
        if (activePort) {
          activePort.onmessage = null;
          activePort.close?.();
          activePort = null;
        }
      } catch {
        // Ignore port close failures.
      }
      rijEngine?.destroy();
      rijEngine = null;
      engine?.destroy();
      engine = null;
      deviceHandle?.destroy?.();
      deviceHandle = null;
    },
  };
}

/**
 * Create the synchronous WASM-side client (`Module.__gqcWebGpuXcBridge`) that
 * invokes the WebGPU XC responder via MessagePort + SharedArrayBuffer +
 * Atomics.wait() with finite timeout and fail-closed fallback.
 */
export function createWebGpuXcSyncClient(port, ctrlSab, dataSab, {
  getWasmModule,
  timeoutMs = WEBGPU_XC_DEFAULT_TIMEOUT_MS,
  isEnabled = () => true,
  onFatalError,
} = {}) {
  const ctrlI32 = new Int32Array(ctrlSab);
  const ctrlF64 = new Float64Array(ctrlSab);
  const dataF32 = new Float32Array(dataSab);
  const dataF64 = new Float64Array(dataSab);
  const maxFloats = dataF32.length;
  const maxDoubles = dataF64.length;
  let nextReqId = 1;
  let closed = false;
  let unhealthy = false;

  const callSync = payload => {
    if (closed || unhealthy || !isEnabled()) return null;
    const reqId = (nextReqId = (nextReqId & 0x3fffffff) + 1);
    Atomics.store(ctrlI32, CTRL_REQ_ID, reqId);
    Atomics.store(ctrlI32, CTRL_ERR_CODE, ERR_NONE);
    Atomics.store(ctrlI32, CTRL_STATUS, STATUS_PENDING);
    try {
      port.postMessage({...payload, reqId});
    } catch {
      unhealthy = true;
      return null;
    }
    const waitResult = Atomics.wait(ctrlI32, CTRL_STATUS, STATUS_PENDING, timeoutMs);
    if (waitResult === "timed-out") {
      // Advance reqId so a late responder reply cannot clobber the buffer.
      Atomics.store(ctrlI32, CTRL_REQ_ID, (nextReqId = (nextReqId & 0x3fffffff) + 1));
      unhealthy = true;
      onFatalError?.("timeout");
      return null;
    }
    const status = Atomics.load(ctrlI32, CTRL_STATUS);
    if (status !== STATUS_OK || Atomics.load(ctrlI32, CTRL_REQ_ID) !== reqId) {
      const errCode = Atomics.load(ctrlI32, CTRL_ERR_CODE);
      if (errCode === ERR_DEVICE_LOST) onFatalError?.("device-lost");
      return null;
    }
    return {
      outFloats: ctrlI32[CTRL_OUT_FLOATS],
      energy: ctrlF64[CTRL_ENERGY_F64],
      electrons: ctrlF64[CTRL_ELEC_F64],
      gpuMs: ctrlF64[CTRL_GPU_MS_F64],
    };
  };

  return {
    dsEnabled() {
      const flags = Atomics.load(ctrlI32, CTRL_CAP_FLAGS);
      return (flags & CAP_FLAG_READY) !== 0 ? (flags & CAP_FLAG_DS_ENABLED) !== 0 : true;
    },

    rijUseFp32Ortho() {
      const flags = Atomics.load(ctrlI32, CTRL_CAP_FLAGS);
      return (flags & CAP_FLAG_RIJ_FP32_ORTHO) !== 0;
    },

    prepare(basisJsonStr, ptsPtr, wtsPtr, npts, needGrad) {
      if (closed || unhealthy || !isEnabled()) return false;
      const wasm = getWasmModule?.();
      if (!wasm || !Number.isInteger(npts) || npts <= 0 || 4 * npts > maxFloats) return false;
      let basisJson;
      try {
        basisJson = JSON.parse(basisJsonStr);
      } catch {
        return false;
      }
      // Read dynamically from HEAPF64 so WASM memory growth never leaves stale views.
      const heapF64 = wasm.HEAPF64;
      const ptsOff = ptsPtr >>> 3;
      const wtsOff = wtsPtr >>> 3;
      const ptsLen = 3 * npts;
      const sendF64 = 7 * npts <= maxFloats;
      if (sendF64) {
        dataF64.set(heapF64.subarray(ptsOff, ptsOff + ptsLen), 0);
        const wtsBase = 6 * npts;
        for (let i = 0; i < npts; i++) dataF32[wtsBase + i] = heapF64[wtsOff + i];
      } else {
        for (let i = 0; i < ptsLen; i++) dataF32[i] = heapF64[ptsOff + i];
        for (let i = 0; i < npts; i++) dataF32[ptsLen + i] = heapF64[wtsOff + i];
      }
      return callSync({op: "prepare", basisJson, npts, needGrad: Boolean(needGrad), pointsF64: sendF64}) !== null;
    },

    eval1rt(densityPtr, nao, factorPtr, nocc, functionalIdOrIsPbe, outVxcPtr, outSummaryPtr) {
      if (closed || unhealthy || !isEnabled()) return false;
      const wasm = getWasmModule?.();
      if (!wasm) return false;
      const useFactor = factorPtr !== 0 && nocc > 0;
      const inCount = useFactor ? nao * nocc : nao * nao;
      const outCount = nao * nao;
      if (inCount > maxFloats || outCount > maxFloats) return false;
      const srcOff = (useFactor ? factorPtr : densityPtr) >>> 2;
      dataF32.set(wasm.HEAPF32.subarray(srcOff, srcOff + inCount), 0);
      const functionalId =
        typeof functionalIdOrIsPbe === "boolean"
          ? functionalIdOrIsPbe
            ? 1
            : 0
          : Number(functionalIdOrIsPbe) | 0;
      const reply = callSync({
        op: "eval1rt",
        nao,
        nocc: useFactor ? nocc : 0,
        isPbe: functionalId === 1,
        functionalId,
      });
      if (!reply || reply.outFloats !== outCount) return false;
      wasm.HEAPF32.set(dataF32.subarray(0, outCount), outVxcPtr >>> 2);
      const sumOff = outSummaryPtr >>> 3;
      wasm.HEAPF64[sumOff + 0] = reply.energy;
      wasm.HEAPF64[sumOff + 1] = reply.electrons;
      return true;
    },

    passA(densityPtr, nao, factorPtr, nocc, needGrad, needTau, npts, outFeaturesPtr) {
      if (closed || unhealthy || !isEnabled()) return false;
      const wasm = getWasmModule?.();
      if (!wasm) return false;
      const useFactor = factorPtr !== 0 && nocc > 0;
      const inCount = useFactor ? nao * nocc : nao * nao;
      const outCount = 5 * npts;
      if (inCount > maxFloats || outCount > maxFloats) return false;
      const srcOff = (useFactor ? factorPtr : densityPtr) >>> 2;
      dataF32.set(wasm.HEAPF32.subarray(srcOff, srcOff + inCount), 0);
      const reply = callSync({
        op: "passA",
        nao,
        nocc: useFactor ? nocc : 0,
        needGrad: Boolean(needGrad),
        needTau: Boolean(needTau),
        npts,
      });
      if (!reply || reply.outFloats !== outCount) return false;
      wasm.HEAPF32.set(dataF32.subarray(0, outCount), outFeaturesPtr >>> 2);
      return true;
    },

    passB(xcWeightsPtr, npts, nao, needGrad, needTau, scaleGga, scaleTau, outVxcPtr) {
      if (closed || unhealthy || !isEnabled()) return false;
      const wasm = getWasmModule?.();
      if (!wasm) return false;
      const inCount = 5 * npts;
      const outCount = nao * nao;
      if (inCount > maxFloats || outCount > maxFloats) return false;
      const srcOff = xcWeightsPtr >>> 2;
      dataF32.set(wasm.HEAPF32.subarray(srcOff, srcOff + inCount), 0);
      const reply = callSync({
        op: "passB",
        npts,
        nao,
        needGrad: Boolean(needGrad),
        needTau: Boolean(needTau),
        scaleGga: Number.isFinite(scaleGga) ? scaleGga : 1.0,
        scaleTau: Number.isFinite(scaleTau) ? scaleTau : 1.0,
      });
      if (!reply || reply.outFloats !== outCount) return false;
      wasm.HEAPF32.set(dataF32.subarray(0, outCount), outVxcPtr >>> 2);
      return true;
    },

    passADs(densityF64Ptr, nao, factorF64Ptr, nocc, needGrad, needTau, npts, outFeaturesF64Ptr) {
      if (closed || unhealthy || !isEnabled()) return false;
      const wasm = getWasmModule?.();
      if (!wasm) return false;
      const useFactor = factorF64Ptr !== 0 && nocc > 0;
      const inCount = useFactor ? nao * nocc : nao * nao;
      const outCount = 5 * npts;
      if (inCount > maxDoubles || outCount > maxDoubles) return false;
      const srcOff = (useFactor ? factorF64Ptr : densityF64Ptr) >>> 3;
      dataF64.set(wasm.HEAPF64.subarray(srcOff, srcOff + inCount), 0);
      const reply = callSync({
        op: "passADs",
        nao,
        nocc: useFactor ? nocc : 0,
        needGrad: Boolean(needGrad),
        needTau: Boolean(needTau),
        npts,
      });
      if (!reply || reply.outFloats !== outCount) return false;
      wasm.HEAPF64.set(dataF64.subarray(0, outCount), outFeaturesF64Ptr >>> 3);
      return true;
    },

    passBDs(xcWeightsF64Ptr, npts, nao, needGrad, needTau, outVxcF64Ptr) {
      if (closed || unhealthy || !isEnabled()) return false;
      const wasm = getWasmModule?.();
      if (!wasm) return false;
      const inCount = 5 * npts;
      const outCount = nao * nao;
      if (inCount > maxDoubles || outCount > maxDoubles) return false;
      const srcOff = xcWeightsF64Ptr >>> 3;
      dataF64.set(wasm.HEAPF64.subarray(srcOff, srcOff + inCount), 0);
      const reply = callSync({
        op: "passBDs",
        npts,
        nao,
        needGrad: Boolean(needGrad),
        needTau: Boolean(needTau),
      });
      if (!reply || reply.outFloats !== outCount) return false;
      wasm.HEAPF64.set(dataF64.subarray(0, outCount), outVxcF64Ptr >>> 3);
      return true;
    },

    rijPrepare(nPairs, naux, maxChunkPairs, rDsPtr) {
      if (closed || unhealthy || !isEnabled()) return false;
      const wasm = getWasmModule?.();
      if (!wasm || !Number.isInteger(nPairs) || nPairs <= 0 || !Number.isInteger(naux) || naux <= 0) {
        return false;
      }
      const rFloats = 2 * naux * naux;
      if (nPairs > maxFloats || rFloats > maxFloats) return false;
      const srcOff = rDsPtr >>> 2;
      dataF32.set(wasm.HEAPF32.subarray(srcOff, srcOff + rFloats), 0);
      return callSync({op: "rijPrepare", nPairs, naux, maxChunkPairs}) !== null;
    },

    rijPrepareF32(nPairs, naux, maxChunkPairs, rF32Ptr) {
      if (closed || unhealthy || !isEnabled()) return false;
      const wasm = getWasmModule?.();
      if (!wasm || !Number.isInteger(nPairs) || nPairs <= 0 || !Number.isInteger(naux) || naux <= 0) {
        return false;
      }
      const rFloats = naux * naux;
      if (nPairs > maxFloats || rFloats > maxFloats) return false;
      const srcOff = rF32Ptr >>> 2;
      dataF32.set(wasm.HEAPF32.subarray(srcOff, srcOff + rFloats), 0);
      return callSync({op: "rijPrepareF32", nPairs, naux, maxChunkPairs}) !== null;
    },

    rijUploadChunkDs(pairOffset, pairCount, naux, chunkDsPtr) {
      if (closed || unhealthy || !isEnabled()) return false;
      const wasm = getWasmModule?.();
      if (!wasm) return false;
      const count = 2 * pairCount * naux;
      if (!Number.isInteger(count) || count <= 0 || count > maxFloats) return false;
      const srcOff = chunkDsPtr >>> 2;
      dataF32.set(wasm.HEAPF32.subarray(srcOff, srcOff + count), 0);
      return callSync({op: "rijUploadChunkDs", pairOffset, pairCount, naux}) !== null;
    },

    rijUploadChunkF32(pairOffset, pairCount, naux, chunkF32Ptr) {
      if (closed || unhealthy || !isEnabled()) return false;
      const wasm = getWasmModule?.();
      if (!wasm) return false;
      const count = pairCount * naux;
      if (!Number.isInteger(count) || count <= 0 || count > maxFloats) return false;
      const srcOff = chunkF32Ptr >>> 2;
      dataF32.set(wasm.HEAPF32.subarray(srcOff, srcOff + count), 0);
      return callSync({op: "rijUploadChunkF32", pairOffset, pairCount, naux}) !== null;
    },

    rijFinishUpload() {
      if (closed || unhealthy || !isEnabled()) return false;
      return callSync({op: "rijFinishUpload"}) !== null;
    },

    rijContract(dPairPtr, nPairs, outJPairPtr) {
      if (closed || unhealthy || !isEnabled()) return false;
      const wasm = getWasmModule?.();
      if (!wasm || nPairs > maxFloats) return false;
      const srcOff = dPairPtr >>> 2;
      dataF32.set(wasm.HEAPF32.subarray(srcOff, srcOff + nPairs), 0);
      const reply = callSync({op: "rijContract", nPairs});
      if (!reply || reply.outFloats !== nPairs) return false;
      wasm.HEAPF32.set(dataF32.subarray(0, nPairs), outJPairPtr >>> 2);
      return true;
    },

    rijMaxChunkFloats() {
      return Math.min(maxFloats, 3 * 1024 * 1024); // <= 12 MiB per streaming DS chunk
    },

    reset() {
      unhealthy = false;
      if (!closed && isEnabled()) callSync({op: "reset"});
    },

    close() {
      closed = true;
      try {
        port.close?.();
      } catch {
        // Ignore port close failures.
      }
    },
  };
}

// ---------------------------------------------------------------------------
// Dedicated Worker entrypoint (ONLY when executed as the top-level worker script,
// never when imported by worker.mjs, app.mjs, or Node.js unit tests).
// ---------------------------------------------------------------------------
const isEntrypointWorker = (() => {
  try {
    if (typeof globalThis.DedicatedWorkerGlobalScope === "undefined") return false;
    if (!(globalThis.self instanceof globalThis.DedicatedWorkerGlobalScope)) return false;
    const loc = globalThis.self.location?.href;
    if (!loc || !import.meta?.url) return false;
    return new URL(loc).pathname === new URL(import.meta.url).pathname;
  } catch {
    return false;
  }
})();

if (isEntrypointWorker) {
  let responder = null;
  self.onmessage = async event => {
    const data = event.data ?? {};
    if (data.type === "init") {
      responder?.destroy();
      responder = null;
      try {
        responder = await createWebGpuXcResponder({
          allowFallbackAdapter: Boolean(data.allowFallbackAdapter),
          simulateMobile: Boolean(data.simulateMobile),
          onDeviceLost: lostInfo => {
            self.postMessage({
              type: "webgpu-xc-lost",
              reason: lostInfo?.reason ?? "unknown",
              message: lostInfo?.message ?? "WebGPU device lost",
            });
          },
        });
        self.postMessage({
          type: "webgpu-xc-ready",
          available: responder.available,
          reason: responder.reason,
          error: responder.error ?? "",
          adapterLabel: responder.adapterLabel,
          info: responder.info,
          profile: responder.profile,
          host: "worker",
        });
      } catch (err) {
        responder = null;
        self.postMessage({
          type: "webgpu-xc-ready",
          available: false,
          reason: "init-error",
          error: err?.message ?? String(err),
          adapterLabel: "",
          info: null,
          profile: null,
          host: "worker",
        });
      }
      return;
    }
    if (data.type === "attach-port") {
      const port = event.ports?.[0];
      if (responder && port && data.ctrlSab && data.dataSab) {
        responder.attachPort(port, data.ctrlSab, data.dataSab);
      }
      return;
    }
    if (data.type === "destroy") {
      responder?.destroy();
      responder = null;
    }
  };
}
