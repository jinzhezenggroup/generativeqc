/** Lazy-loaded external-weight WASM / WASM-MT / WebGPU MLIP loader, SHA-256
 * verifier, Cache API manager, and L-BFGS / harmonic-frequency runtime for
 * browser Web Workers.
 *
 * Keeps the core GenerativeQC static site lightweight by fetching compiled
 * Array-API -> TensorIR -> WASM32 SIMD / WASM-MT / WebGPU WGSL operator
 * modules and external ``weights.bin`` shards on demand from Hugging Face Hub,
 * ModelScope, a custom HTTPS host, or a user-selected local exported bundle
 * (100% offline).
 */

import {
  buildDpa3SparseNeaInputs,
  createWebGpuMlipHvpRuntime,
  createWebGpuMlipRuntime,
  estimateWebGpuWorkArenaBytes,
} from "./mlip-webgpu.mjs";
import {
  computeSymmetryReducedFdHessian,
  computeSymmetryReducedFdHessianAsync,
  runInternalCoordRfoOptimization,
  runInternalCoordRfoOptimizationAsync,
  symmetricEigenHouseholder,
} from "./mlip-opt.mjs";

export {runInternalCoordRfoOptimization, runInternalCoordRfoOptimizationAsync};

export const MLIP_CACHE_NAME = "generativeqc-mlip-v1";
export const MLIP_PREOPT_PRIORITY = Object.freeze([
  "dpa4-neo-omol25",
  "dpa4-mini-omol25",
  "dpa4-nano-omol25",
]);
export const EV_PER_HARTREE = 27.211386245988;
export const ANGSTROM_PER_BOHR = 0.529177210903;
export const HARTREE_PER_EV = 1 / EV_PER_HARTREE;
export const FORCE_EV_ANG_TO_HARTREE_BOHR = ANGSTROM_PER_BOHR / EV_PER_HARTREE;
export const HESSIAN_EV_ANG2_TO_HARTREE_BOHR2 = FORCE_EV_ANG_TO_HARTREE_BOHR * ANGSTROM_PER_BOHR;

// Atomic masses (amu) for harmonic vibrational analysis (Z=1..118 fallback).
const STANDARD_MASSES = {
  1: 1.007825032, 2: 4.002603254, 3: 7.016003437, 4: 9.012183065, 5: 11.00930536,
  6: 12.0, 7: 14.003074004, 8: 15.99491462, 9: 18.998403163, 10: 19.992440176,
  11: 22.989769282, 12: 23.985041697, 13: 26.98153853, 14: 27.976926535,
  15: 30.973761998, 16: 31.972071174, 17: 34.968852682, 18: 39.962383124,
  19: 38.963706486, 20: 39.962590863, 22: 47.94794198, 24: 51.94050623,
  25: 54.93804391, 26: 55.93493633, 27: 58.93319429, 28: 57.93534241,
  29: 62.92959772, 30: 63.92914201, 35: 78.9183376, 46: 105.9034804,
  47: 106.9050916, 53: 126.9044719, 78: 194.9647917, 79: 196.9665687,
};

export const MLIP_REGISTRY = Object.freeze([
  Object.freeze({
    id: "dpa4-nano-omol25",
    label: "DPA4-Nano (OMol25)",
    architecture: "dpa4",
    trainingLevel: "ωB97M-V/def2-TZVPD (OMol25-100M)",
    license: "CC-BY-NC-4.0",
    approxSizeMb: 2.7,
    paramsLabel: "0.51M",
    elementsLabel: "H–Og (1–118)",
    sourceRepo: "jinzhezenggroup/DPA4-OMol-WASM",
    mirrors: Object.freeze({
      huggingface: "https://huggingface.co/jinzhezenggroup/DPA4-OMol-WASM/resolve/main/dpa4-nano-omol25",
      modelscope: "https://modelscope.cn/models/jzzeng/DPA4-OMol-WASM/resolve/master/dpa4-nano-omol25",
      "hf-mirror": "https://hf-mirror.com/jinzhezenggroup/DPA4-OMol-WASM/resolve/main/dpa4-nano-omol25",
    }),
  }),
  Object.freeze({
    id: "dpa4-mini-omol25",
    label: "DPA4-Mini (OMol25)",
    architecture: "dpa4",
    trainingLevel: "ωB97M-V/def2-TZVPD (OMol25-100M)",
    license: "CC-BY-NC-4.0",
    approxSizeMb: 3.6,
    paramsLabel: "0.72M",
    elementsLabel: "H–Og (1–118)",
    sourceRepo: "jinzhezenggroup/DPA4-OMol-WASM",
    mirrors: Object.freeze({
      huggingface: "https://huggingface.co/jinzhezenggroup/DPA4-OMol-WASM/resolve/main/dpa4-mini-omol25",
      modelscope: "https://modelscope.cn/models/jzzeng/DPA4-OMol-WASM/resolve/master/dpa4-mini-omol25",
      "hf-mirror": "https://hf-mirror.com/jinzhezenggroup/DPA4-OMol-WASM/resolve/main/dpa4-mini-omol25",
    }),
  }),
  Object.freeze({
    id: "dpa4-neo-omol25",
    label: "DPA4-Neo (OMol25)",
    architecture: "dpa4",
    trainingLevel: "ωB97M-V/def2-TZVPD (OMol25-100M)",
    license: "CC-BY-NC-4.0",
    approxSizeMb: 5.8,
    paramsLabel: "1.28M",
    elementsLabel: "H–Og (1–118)",
    sourceRepo: "jinzhezenggroup/DPA4-OMol-WASM",
    mirrors: Object.freeze({
      huggingface: "https://huggingface.co/jinzhezenggroup/DPA4-OMol-WASM/resolve/main/dpa4-neo-omol25",
      modelscope: "https://modelscope.cn/models/jzzeng/DPA4-OMol-WASM/resolve/master/dpa4-neo-omol25",
      "hf-mirror": "https://hf-mirror.com/jinzhezenggroup/DPA4-OMol-WASM/resolve/main/dpa4-neo-omol25",
    }),
  }),
  Object.freeze({
    id: "harp",
    label: "HARP (DPA3-EFH)",
    architecture: "dpa3",
    trainingLevel: "ωB97X/6-31G(d) (HORM Transition1x)",
    license: "LGPL-3.0-or-later",
    approxSizeMb: 46,
    paramsLabel: "18.3M",
    elementsLabel: "H, C, N, O (neutral singlet)",
    validatedElements: Object.freeze([1, 6, 7, 8]),
    validatedCharge: 0,
    validatedMultiplicity: 1,
    recommendWebGpu: true,
    supportsAnalyticHessian: true,
    recommendedForTs: true,
    sourceRepo: "jinzhezenggroup/HARP-WASM",
    mirrors: Object.freeze({
      huggingface: "https://huggingface.co/jinzhezenggroup/HARP-WASM/resolve/main/harp-v2",
      modelscope: "https://modelscope.cn/models/jzzeng/HARP-WASM/resolve/master/harp-v2",
      "hf-mirror": "https://hf-mirror.com/jinzhezenggroup/HARP-WASM/resolve/main/harp-v2",
    }),
  }),
]);

const mlipById = new Map(MLIP_REGISTRY.map(item => [item.id, item]));
const sha256Re = /^[a-f0-9]{64}$/;
const safeFileRe = /^[A-Za-z0-9._-]+$/;

export function isMlipMethod(methodOrGroup) {
  const id = typeof methodOrGroup === "string" ? methodOrGroup : methodOrGroup?.id;
  return Boolean(id && mlipById.has(String(id).toLowerCase()));
}

export function getMlipPreset(id) {
  return mlipById.get(String(id ?? "").toLowerCase()) ?? null;
}

/** Check whether a molecule lies within an MLIP preset's validated chemical domain
 * (e.g. HARP is fine-tuned on neutral singlet H/C/N/O reactive geometries). */
export function assessMlipDomain(presetOrId, {numbers = [], charge = 0, multiplicity = 1} = {}) {
  const preset = typeof presetOrId === "string" ? getMlipPreset(presetOrId) : presetOrId;
  if (!preset) {
    return {inDomain: true, outOfDomainElements: [], chargeMismatch: false, multiplicityMismatch: false};
  }
  const allowed = Array.isArray(preset.validatedElements) ? new Set(preset.validatedElements) : null;
  const outSet = new Set();
  if (allowed && Array.isArray(numbers)) {
    for (const z of numbers) {
      if (Number.isInteger(z) && !allowed.has(z)) outSet.add(z);
    }
  }
  const outOfDomainElements = [...outSet].sort((a, b) => a - b);
  const chargeMismatch =
    preset.validatedCharge !== undefined && Number(charge) !== Number(preset.validatedCharge);
  const multiplicityMismatch =
    preset.validatedMultiplicity !== undefined && Number(multiplicity) !== Number(preset.validatedMultiplicity);
  return {
    inDomain: outOfDomainElements.length === 0 && !chargeMismatch && !multiplicityMismatch,
    outOfDomainElements,
    chargeMismatch,
    multiplicityMismatch,
  };
}

/** Build synthetic catalog entries for MLIP presets so methods.mjs treats them uniformly. */
export function buildMlipCatalogEntries() {
  return MLIP_REGISTRY.map(preset => ({
    name: preset.id,
    dft: false,
    cpu: true,
    cuda: false,
    forces: true,
    mlip: true,
    basis: "",
    auxiliary: false,
    reason: "",
  }));
}

/** Compute lowercase hex SHA-256 digest of a Uint8Array / ArrayBuffer. */
export async function sha256Hex(bytes, subtle = globalThis.crypto?.subtle) {
  if (!subtle) {
    throw new Error("Web Crypto API (crypto.subtle) is required for SHA-256 verification.");
  }
  const view = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const digest = new Uint8Array(await subtle.digest("SHA-256", view));
  let hex = "";
  for (let i = 0; i < digest.length; i++) {
    hex += digest[i].toString(16).padStart(2, "0");
  }
  return hex;
}

/** Return true when this environment supports SharedArrayBuffer + pthreads for WASM-MT MLIPs. */
export function canUseMlipWasmMt() {
  if (typeof SharedArrayBuffer !== "function") return false;
  const isNode = typeof process !== "undefined" && Boolean(process.versions?.node);
  if (isNode) return true;
  return Boolean(globalThis.crossOriginIsolated && typeof Worker === "function");
}

/** Return true on mobile/tablet browsers (iOS, iPadOS, Android) where compiling large
 * multi-thousand-shader HVP WGSL bundles or downloading ~42 MB extra HVP binaries hurts UX. */
export function isMobileWebEnvironment(env = globalThis.navigator ?? {}) {
  const ua = String(env?.userAgent ?? "");
  return (
    /iPhone|iPad|iPod|Android|Mobile/i.test(ua) ||
    (/Macintosh/i.test(ua) && Number(env?.maxTouchPoints ?? 0) > 1)
  );
}

/** Decide whether to use analytic HVP by default for Hessian / TS / vibrations.
 *
 * Analytic HVP (3*(N-1) calls) excels on desktop WebGPU, whereas on mobile WebGPU
 * (where compiling 10k+ HVP WGSL shaders stalls 30-90s and hits 384 MiB limits) and
 * on CPU WASM (where 6*(N-1) central-FD is ~1.5x faster on TS and 10-20x faster with
 * symmetry-reduced FD on vibrations at 3x-4x lower RAM), central-FD is faster and leaner.
 * Callers can always override explicitly with ``allowAnalyticHessian: true/false``. */
export function shouldUseAnalyticHvpByDefault({
  backend = "",
  isMobile = false,
  hasAnalyticHessian = false,
} = {}) {
  return Boolean(hasAnalyticHessian && backend === "webgpu" && !isMobile);
}

/** Strictly validate a ``gqc-mlip-wasm-v1`` manifest before fetching or executing bytes. */
export function validateMlipManifest(manifest) {
  if (!manifest || typeof manifest !== "object") {
    throw new Error("MLIP manifest must be a JSON object.");
  }
  if (manifest.format !== "gqc-mlip-wasm-v1") {
    throw new Error(`Unsupported MLIP manifest format: ${manifest.format}`);
  }
  if (typeof manifest.model_id !== "string" || !safeFileRe.test(manifest.model_id)) {
    throw new Error("Invalid MLIP manifest model_id.");
  }
  const wasm = manifest.wasm;
  if (
    !wasm || typeof wasm !== "object" ||
    typeof wasm.file !== "string" || !safeFileRe.test(wasm.file) ||
    typeof wasm.js_glue !== "string" || !safeFileRe.test(wasm.js_glue) ||
    !Number.isSafeInteger(wasm.bytes) || wasm.bytes <= 0 ||
    !sha256Re.test(String(wasm.sha256 ?? "")) ||
    !sha256Re.test(String(wasm.js_sha256 ?? ""))
  ) {
    throw new Error("Invalid MLIP manifest wasm section.");
  }
  if (manifest.wasm_mt !== undefined) {
    const wmt = manifest.wasm_mt;
    if (
      !wmt || typeof wmt !== "object" ||
      typeof wmt.file !== "string" || !safeFileRe.test(wmt.file) ||
      typeof wmt.js_glue !== "string" || !safeFileRe.test(wmt.js_glue) ||
      !Number.isSafeInteger(wmt.bytes) || wmt.bytes <= 0 ||
      !sha256Re.test(String(wmt.sha256 ?? "")) ||
      !sha256Re.test(String(wmt.js_sha256 ?? "")) ||
      (wmt.max_threads !== undefined && (!Number.isSafeInteger(wmt.max_threads) || wmt.max_threads <= 0))
    ) {
      throw new Error("Invalid MLIP manifest wasm_mt section.");
    }
  }
  if (manifest.webgpu !== undefined) {
    const wgpu = manifest.webgpu;
    if (
      !wgpu || typeof wgpu !== "object" ||
      typeof wgpu.plan_file !== "string" || !safeFileRe.test(wgpu.plan_file) ||
      !Number.isSafeInteger(wgpu.plan_bytes) || wgpu.plan_bytes <= 0 ||
      !sha256Re.test(String(wgpu.plan_sha256 ?? "")) ||
      typeof wgpu.wgsl_file !== "string" || !safeFileRe.test(wgpu.wgsl_file) ||
      !Number.isSafeInteger(wgpu.wgsl_bytes) || wgpu.wgsl_bytes <= 0 ||
      !sha256Re.test(String(wgpu.wgsl_sha256 ?? ""))
    ) {
      throw new Error("Invalid MLIP manifest webgpu section.");
    }
  }
  if (manifest.hvp !== undefined && manifest.hvp !== null) {
    const hvp = manifest.hvp;
    if (!hvp || typeof hvp !== "object" || hvp.format !== "gqc-mlip-hvp-v1") {
      throw new Error("Invalid MLIP manifest hvp section.");
    }
    if (hvp.wasm !== undefined && hvp.wasm !== null) {
      const hw = hvp.wasm;
      if (
        !hw || typeof hw !== "object" ||
        typeof hw.file !== "string" || !safeFileRe.test(hw.file) ||
        typeof hw.js_glue !== "string" || !safeFileRe.test(hw.js_glue) ||
        !Number.isSafeInteger(hw.bytes) || hw.bytes <= 0 ||
        !sha256Re.test(String(hw.sha256 ?? "")) ||
        !sha256Re.test(String(hw.js_sha256 ?? ""))
      ) {
        throw new Error("Invalid MLIP manifest hvp.wasm section.");
      }
    }
    if (hvp.wasm_mt !== undefined && hvp.wasm_mt !== null) {
      const hmt = hvp.wasm_mt;
      if (
        !hmt || typeof hmt !== "object" ||
        typeof hmt.file !== "string" || !safeFileRe.test(hmt.file) ||
        typeof hmt.js_glue !== "string" || !safeFileRe.test(hmt.js_glue) ||
        !Number.isSafeInteger(hmt.bytes) || hmt.bytes <= 0 ||
        !sha256Re.test(String(hmt.sha256 ?? "")) ||
        !sha256Re.test(String(hmt.js_sha256 ?? "")) ||
        (hmt.max_threads !== undefined && (!Number.isSafeInteger(hmt.max_threads) || hmt.max_threads <= 0))
      ) {
        throw new Error("Invalid MLIP manifest hvp.wasm_mt section.");
      }
    }
    if (hvp.webgpu !== undefined && hvp.webgpu !== null) {
      const hg = hvp.webgpu;
      if (
        !hg || typeof hg !== "object" ||
        typeof hg.plan_file !== "string" || !safeFileRe.test(hg.plan_file) ||
        !Number.isSafeInteger(hg.plan_bytes) || hg.plan_bytes <= 0 ||
        !sha256Re.test(String(hg.plan_sha256 ?? "")) ||
        typeof hg.wgsl_file !== "string" || !safeFileRe.test(hg.wgsl_file) ||
        !Number.isSafeInteger(hg.wgsl_bytes) || hg.wgsl_bytes <= 0 ||
        !sha256Re.test(String(hg.wgsl_sha256 ?? ""))
      ) {
        throw new Error("Invalid MLIP manifest hvp.webgpu section.");
      }
    }
  }
  const weights = manifest.weights;
  if (
    !weights || typeof weights !== "object" ||
    !Number.isSafeInteger(weights.total_bytes) || weights.total_bytes <= 0 ||
    !sha256Re.test(String(weights.sha256 ?? "")) ||
    !Array.isArray(weights.shards) || weights.shards.length === 0 || weights.shards.length > 256
  ) {
    throw new Error("Invalid MLIP manifest weights section.");
  }
  let shardSum = 0;
  for (const shard of weights.shards) {
    if (
      !shard || typeof shard !== "object" ||
      typeof shard.file !== "string" || !safeFileRe.test(shard.file) ||
      !Number.isSafeInteger(shard.bytes) || shard.bytes <= 0 ||
      !sha256Re.test(String(shard.sha256 ?? ""))
    ) {
      throw new Error("Invalid MLIP manifest weight shard entry.");
    }
    shardSum += shard.bytes;
  }
  if (shardSum !== weights.total_bytes) {
    throw new Error(`MLIP weight shards sum (${shardSum}) != total_bytes (${weights.total_bytes}).`);
  }
  if (
    manifest.architecture === "dpa3" ||
    manifest.neighbor_layout === "dpa3_nlist" ||
    manifest.neighbor_layout === "dpa3_sparse_nea"
  ) {
    if (!Number.isSafeInteger(manifest.e_sel) || manifest.e_sel <= 0) {
      throw new Error("Invalid DPA3 MLIP manifest: e_sel must be a positive integer.");
    }
    if (
      manifest.a_sel !== undefined &&
      (!Number.isSafeInteger(manifest.a_sel) || manifest.a_sel <= 0)
    ) {
      throw new Error("Invalid DPA3 MLIP manifest: a_sel must be a positive integer.");
    }
  }
  return manifest;
}

/** Return true when an MLIP runtime error indicates GPU/WASM memory exhaustion,
 * buffer-limit overflow, or WebGPU device loss (eligible for automatic tier fallback).
 * Non-memory errors such as unsupported elements or invalid inputs return false. */
export function isMlipMemoryOrDeviceError(err) {
  if (!err) return false;
  const msg = String(err?.message ?? err);
  if (/not supported by|runtime code -10\b|Empty molecule|tangent vector|SHA-256/i.test(msg)) {
    return false;
  }
  if (err?.name === "RangeError") return true;
  return /exceeds device limit|device (?:was )?lost|out of memory|\bOOM\b|runtime code -(?:3|4)\b|Memory\.grow|memory access out of bounds|Failed to allocate WASM|Aborted\(OOM\)|Array buffer allocation failed|createBuffer|maxStorageBufferBindingSize|maxBufferSize|allocation failed/i.test(
    msg,
  );
}

/** Estimate runtime dynamic workspace byte requirements (E+F and HVP) for a molecule
 * against a loaded MLIP bundle's compiled WebGPU plans (also predictive of WASM arena). */
export function estimateMlipMemoryProfile(bundle, coordsBohr) {
  const manifest = bundle?.manifest;
  const nAtoms = Math.floor((coordsBohr?.length ?? 0) / 3);
  if (!manifest || nAtoms <= 0) {
    return {
      nAtoms: 0,
      symExtents: [],
      efArenaBytes: 0,
      hvpArenaBytes: 0,
      weightsBytes: bundle?.weightsBytes?.byteLength ?? 0,
    };
  }
  const coordsAng = new Float64Array(nAtoms * 3);
  for (let i = 0; i < nAtoms * 3; i++) coordsAng[i] = coordsBohr[i] * ANGSTROM_PER_BOHR;

  const plan = bundle?.webgpuPlan ?? bundle?.hvpWebgpuPlan ?? null;
  const rcut = Number(manifest.rcut_angstrom ?? 6.0);
  const aRcut = Number(manifest.a_rcut_angstrom ?? 4.5);
  const isSparseNea =
    manifest.neighbor_layout === "dpa3_sparse_nea" || Boolean(plan?.inputs?.edge_i);
  const isDpa3Nlist =
    !isSparseNea &&
    (manifest.neighbor_layout === "dpa3_nlist" ||
      Boolean(plan?.inputs?.nlist) ||
      manifest.architecture === "dpa3");

  let symExtents;
  if (isSparseNea) {
    const eSel = Number(manifest.e_sel ?? 30);
    const aSel = Number(manifest.a_sel ?? 15);
    const sparse = buildDpa3SparseNeaInputs(coordsAng, nAtoms, rcut, aRcut, eSel, aSel);
    symExtents = [nAtoms, sparse.nEdges, sparse.nAngles];
  } else if (isDpa3Nlist) {
    symExtents = [nAtoms];
  } else {
    const rcut2 = rcut * rcut;
    let nEdges = 0;
    for (let i = 0; i < nAtoms; i++) {
      const xi = coordsAng[i * 3 + 0];
      const yi = coordsAng[i * 3 + 1];
      const zi = coordsAng[i * 3 + 2];
      for (let j = 0; j < nAtoms; j++) {
        if (i === j) continue;
        const dx = coordsAng[j * 3 + 0] - xi;
        const dy = coordsAng[j * 3 + 1] - yi;
        const dz = coordsAng[j * 3 + 2] - zi;
        if (dx * dx + dy * dy + dz * dz < rcut2) nEdges += 1;
      }
    }
    symExtents = [nAtoms, nEdges];
  }

  return {
    nAtoms,
    symExtents,
    efArenaBytes: bundle?.webgpuPlan ? estimateWebGpuWorkArenaBytes(bundle.webgpuPlan, symExtents) : 0,
    hvpArenaBytes: bundle?.hvpWebgpuPlan
      ? estimateWebGpuWorkArenaBytes(bundle.hvpWebgpuPlan, symExtents)
      : 0,
    weightsBytes: bundle?.weightsBytes?.byteLength ?? 0,
  };
}

/** Resolve and validate a mirror base URL for Hugging Face, ModelScope, or custom host. */
export function resolveMlipMirrorUrl(preset, mirror = "huggingface", customUrl = "") {
  let raw = "";
  if (mirror === "custom") {
    raw = String(customUrl ?? "").trim();
  } else if (preset?.mirrors?.[mirror]) {
    raw = preset.mirrors[mirror];
  } else {
    throw new Error(`No mirror URL configured for ${mirror}.`);
  }
  if (!raw) throw new Error("Custom MLIP bundle URL is empty.");
  const normalized = raw.replace(/\/+$/, "");
  // Allow HTTPS anywhere, or HTTP strictly for loopback development/testing.
  let parsed;
  try {
    parsed = new URL(normalized, globalThis.location?.href ?? "https://localhost/");
  } catch {
    throw new Error(`Invalid MLIP bundle URL: ${raw}`);
  }
  const isLoopback = parsed.hostname === "localhost" || parsed.hostname === "127.0.0.1" || parsed.hostname === "[::1]";
  if (parsed.protocol !== "https:" && !(parsed.protocol === "http:" && isLoopback)) {
    throw new Error("External MLIP bundle URL must use HTTPS (or HTTP on localhost).");
  }
  return normalized;
}

function mlipArtifactCacheKey(modelId, expectedSha256, filename) {
  return `https://gqc-mlip-cache.local/${modelId}/${expectedSha256}/${filename}`;
}

function mlipManifestCacheKey(modelId) {
  return `https://gqc-mlip-cache.local/${modelId}/manifest.json`;
}

async function openMlipCache(cacheStorage, cacheName) {
  if (!cacheStorage || typeof cacheStorage.open !== "function") return null;
  try {
    return await cacheStorage.open(cacheName);
  } catch {
    return null;
  }
}

export async function clearMlipCache(cacheStorage = globalThis.caches, cacheName = MLIP_CACHE_NAME) {
  if (!cacheStorage || typeof cacheStorage.delete !== "function") return false;
  try {
    return await cacheStorage.delete(cacheName);
  } catch {
    return false;
  }
}

/** Check Cache API (strictly offline, zero network fetches) for the highest-priority
 * completely cached MLIP model id, or null if none is cached locally. */
export async function findCachedMlipModelId(options = {}) {
  const cacheStorage = options.caches === undefined ? globalThis.caches : options.caches;
  const cacheName = options.cacheName ?? MLIP_CACHE_NAME;
  const preferredIds = Array.isArray(options.preferredIds) && options.preferredIds.length
    ? options.preferredIds
    : MLIP_PREOPT_PRIORITY;
  const cache = await openMlipCache(cacheStorage, cacheName);
  if (!cache || typeof cache.match !== "function") return null;

  for (const modelId of preferredIds) {
    try {
      const manifestResp = await cache.match(mlipManifestCacheKey(modelId));
      if (!manifestResp) continue;
      const manifest = validateMlipManifest(await manifestResp.json());
      if (manifest.model_id !== modelId || !manifest.wasm.js_sha256) continue;
      const requiredKeys = [
        mlipArtifactCacheKey(modelId, manifest.wasm.sha256, manifest.wasm.file),
        mlipArtifactCacheKey(modelId, manifest.wasm.js_sha256, manifest.wasm.js_glue),
        ...manifest.weights.shards.map(shard =>
          mlipArtifactCacheKey(modelId, shard.sha256, shard.file),
        ),
      ];
      let complete = true;
      for (const key of requiredKeys) {
        if (!(await cache.match(key))) {
          complete = false;
          break;
        }
      }
      if (complete) return modelId;
    } catch {
      // Ignore malformed cache entries and check lower-priority cached models.
    }
  }
  return null;
}

/** Load and SHA-256 verify a complete MLIP bundle strictly from Cache API without
 * touching the network. Returns null if the model is not completely cached or fails
 * integrity verification. */
export async function loadCachedMlipBundle(modelId, options = {}) {
  const cacheStorage = options.caches === undefined ? globalThis.caches : options.caches;
  const cacheName = options.cacheName ?? MLIP_CACHE_NAME;
  const subtle = options.subtle ?? globalThis.crypto?.subtle;
  const cache = await openMlipCache(cacheStorage, cacheName);
  if (!cache || typeof cache.match !== "function") return null;

  const manifestKey = mlipManifestCacheKey(modelId);
  let manifest;
  try {
    const manifestResp = await cache.match(manifestKey);
    if (!manifestResp) return null;
    manifest = validateMlipManifest(await manifestResp.json());
    if (manifest.model_id !== modelId || !manifest.wasm.js_sha256) return null;
  } catch {
    await cache.delete?.(manifestKey).catch?.(() => {});
    return null;
  }

  async function readVerifiedArtifact(filename, expectedBytes, expectedSha256) {
    const key = mlipArtifactCacheKey(modelId, expectedSha256, filename);
    const resp = await cache.match(key);
    if (!resp) return null;
    const data = new Uint8Array(await resp.arrayBuffer());
    if (expectedBytes > 0 && data.byteLength !== expectedBytes) {
      await cache.delete?.(key).catch?.(() => {});
      return null;
    }
    if ((await sha256Hex(data, subtle)) !== expectedSha256) {
      await cache.delete?.(key).catch?.(() => {});
      return null;
    }
    return data;
  }

  try {
    const wasmBytes = await readVerifiedArtifact(
      manifest.wasm.file, manifest.wasm.bytes, manifest.wasm.sha256,
    );
    const glueBytes = await readVerifiedArtifact(
      manifest.wasm.js_glue, manifest.wasm.js_bytes ?? 0, manifest.wasm.js_sha256,
    );
    if (!wasmBytes || !glueBytes) return null;

    const weightsBytes = new Uint8Array(manifest.weights.total_bytes);
    let offset = 0;
    for (const shard of manifest.weights.shards) {
      const chunk = await readVerifiedArtifact(shard.file, shard.bytes, shard.sha256);
      if (!chunk) return null;
      weightsBytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
    if ((await sha256Hex(weightsBytes, subtle)) !== manifest.weights.sha256) {
      await cache.delete?.(manifestKey).catch?.(() => {});
      return null;
    }
    let hvpWasmBytes = null;
    let hvpGlueSource = null;
    let hvpWasmMtBytes = null;
    let hvpGlueMtSource = null;
    let hvpWebgpuPlan = null;
    let hvpWebgpuWgsl = null;
    if (manifest.hvp?.wasm) {
      const hw = await readVerifiedArtifact(
        manifest.hvp.wasm.file, manifest.hvp.wasm.bytes, manifest.hvp.wasm.sha256,
      );
      const hg = await readVerifiedArtifact(
        manifest.hvp.wasm.js_glue, manifest.hvp.wasm.js_bytes ?? 0, manifest.hvp.wasm.js_sha256,
      );
      if (hw && hg) {
        hvpWasmBytes = hw;
        hvpGlueSource = new TextDecoder("utf-8").decode(hg);
      }
    }
    if (manifest.hvp?.wasm_mt) {
      const hmt = await readVerifiedArtifact(
        manifest.hvp.wasm_mt.file, manifest.hvp.wasm_mt.bytes, manifest.hvp.wasm_mt.sha256,
      );
      const hmtg = await readVerifiedArtifact(
        manifest.hvp.wasm_mt.js_glue, manifest.hvp.wasm_mt.js_bytes ?? 0, manifest.hvp.wasm_mt.js_sha256,
      );
      if (hmt && hmtg) {
        hvpWasmMtBytes = hmt;
        hvpGlueMtSource = new TextDecoder("utf-8").decode(hmtg);
      }
    }
    if (manifest.hvp?.webgpu) {
      const hp = await readVerifiedArtifact(
        manifest.hvp.webgpu.plan_file, manifest.hvp.webgpu.plan_bytes, manifest.hvp.webgpu.plan_sha256,
      );
      const hwg = await readVerifiedArtifact(
        manifest.hvp.webgpu.wgsl_file, manifest.hvp.webgpu.wgsl_bytes, manifest.hvp.webgpu.wgsl_sha256,
      );
      if (hp && hwg) {
        hvpWebgpuPlan = JSON.parse(new TextDecoder("utf-8").decode(hp));
        hvpWebgpuWgsl = new TextDecoder("utf-8").decode(hwg);
      }
    }
    return {
      manifest,
      wasmBytes,
      glueSource: new TextDecoder("utf-8").decode(glueBytes),
      ...(hvpWasmBytes && hvpGlueSource ? {hvpWasmBytes, hvpGlueSource} : {}),
      ...(hvpWasmMtBytes && hvpGlueMtSource ? {hvpWasmMtBytes, hvpGlueMtSource} : {}),
      ...(hvpWebgpuPlan && hvpWebgpuWgsl ? {hvpWebgpuPlan, hvpWebgpuWgsl} : {}),
      weightsBytes,
      cacheHit: true,
      sourceUrl: "cache",
    };
  } catch {
    return null;
  }
}

async function fetchStreamBytes(response, expectedBytes, onChunk) {
  if (!response.body || typeof response.body.getReader !== "function") {
    const buf = new Uint8Array(await response.arrayBuffer());
    onChunk?.(buf.byteLength);
    return buf;
  }
  const reader = response.body.getReader();
  const chunks = [];
  let total = 0;
  try {
    while (true) {
      const {done, value} = await reader.read();
      if (done) break;
      total += value.byteLength;
      if (expectedBytes > 0 && total > expectedBytes) {
        throw new Error(`Downloaded payload exceeds declared size (${expectedBytes} bytes).`);
      }
      chunks.push(value);
      onChunk?.(value.byteLength);
    }
  } finally {
    reader.releaseLock();
  }
  const out = new Uint8Array(total);
  let off = 0;
  for (const chunk of chunks) {
    out.set(chunk, off);
    off += chunk.byteLength;
  }
  return out;
}

/** Download, SHA-256 verify, and Cache API persist an external MLIP bundle from a URL. */
export async function loadMlipBundleFromUrl(baseUrl, options = {}) {
  const fetchImpl = options.fetch ?? globalThis.fetch;
  const subtle = options.subtle ?? globalThis.crypto?.subtle;
  const cacheStorage = options.caches === undefined ? globalThis.caches : options.caches;
  const cacheName = options.cacheName ?? MLIP_CACHE_NAME;
  const onProgress = options.onProgress ?? (() => {});
  const signal = options.signal;

  if (typeof fetchImpl !== "function") {
    throw new Error("fetch() is unavailable in this environment.");
  }

  const root = String(baseUrl).replace(/\/+$/, "");
  let manifest;
  if (options.prefetchedManifest) {
    manifest = validateMlipManifest(options.prefetchedManifest);
  } else {
    onProgress({stage: "manifest", loaded: 0, total: 0, cacheHit: false});
    // Bound manifest probe timeout so unreachable mirrors fall back promptly.
    const manifestSignal = signal ?? (typeof AbortSignal?.timeout === "function" ? AbortSignal.timeout(12_000) : undefined);
    const manifestResp = await fetchImpl(`${root}/manifest.json`, {cache: "no-cache", signal: manifestSignal});
    if (!manifestResp.ok) {
      throw new Error(`Failed to fetch MLIP manifest.json (HTTP ${manifestResp.status}).`);
    }
    manifest = validateMlipManifest(await manifestResp.json());
  }

  const cache = await openMlipCache(cacheStorage, cacheName);
  const cacheWrites = [];
  const isMobileEnv = options.isMobile ?? isMobileWebEnvironment(options.navigator);
  const hasWebGpuEnv = Boolean(
    options.forceFetchWebGpu || options.device || options.gpu || globalThis.navigator?.gpu,
  );
  const shouldFetchWasmMt = Boolean(
    manifest.wasm_mt && (options.preferThreads ?? canUseMlipWasmMt()),
  );
  const shouldFetchWebGpu = Boolean(
    manifest.webgpu && options.preferWebGpu !== false && hasWebGpuEnv,
  );
  // Only fetch heavy HVP bundles (~42 MB for HARP) automatically on desktop WebGPU where
  // analytic HVP is used by default (and only its WebGPU plan+WGSL unless includeHvp=true).
  // Mobile and CPU-only browsers skip downloading unused HVP blobs and use fast central-FD.
  const includeHvpExplicit = options.includeHvp === true;
  const includeHvpAuto =
    options.includeHvp === undefined && options.preferWebGpu !== false && hasWebGpuEnv && !isMobileEnv;
  const shouldFetchHvpWasm = Boolean(includeHvpExplicit && manifest.hvp?.wasm);
  const shouldFetchHvpWasmMt = Boolean(
    includeHvpExplicit && manifest.hvp?.wasm_mt && (options.preferThreads ?? canUseMlipWasmMt()),
  );
  const shouldFetchHvpWebGpu = Boolean(
    (includeHvpExplicit || includeHvpAuto) &&
    manifest.hvp?.webgpu &&
    options.preferWebGpu !== false &&
    hasWebGpuEnv,
  );
  const totalBytes =
    manifest.wasm.bytes + (manifest.wasm.js_bytes ?? 0) + manifest.weights.total_bytes +
    (shouldFetchWasmMt ? manifest.wasm_mt.bytes + (manifest.wasm_mt.js_bytes ?? 0) : 0) +
    (shouldFetchWebGpu ? manifest.webgpu.plan_bytes + manifest.webgpu.wgsl_bytes : 0) +
    (shouldFetchHvpWasm ? manifest.hvp.wasm.bytes + (manifest.hvp.wasm.js_bytes ?? 0) : 0) +
    (shouldFetchHvpWasmMt ? manifest.hvp.wasm_mt.bytes + (manifest.hvp.wasm_mt.js_bytes ?? 0) : 0) +
    (shouldFetchHvpWebGpu ? manifest.hvp.webgpu.plan_bytes + manifest.hvp.webgpu.wgsl_bytes : 0);
  let loadedBytes = 0;
  let cacheHits = 0;
  let totalItems =
    2 + manifest.weights.shards.length +
    (shouldFetchWasmMt ? 2 : 0) +
    (shouldFetchWebGpu ? 2 : 0) +
    (shouldFetchHvpWasm ? 2 : 0) +
    (shouldFetchHvpWasmMt ? 2 : 0) +
    (shouldFetchHvpWebGpu ? 2 : 0);
  onProgress({stage: "download", loaded: 0, total: totalBytes, cacheHit: false});

  async function fetchVerifiedArtifact(filename, expectedBytes, expectedSha256) {
    if (!sha256Re.test(String(expectedSha256 ?? ""))) {
      throw new Error(`Missing or invalid SHA-256 digest for ${filename}.`);
    }
    // Content-addressed cache key so Hugging Face and ModelScope share cached weights!
    const cacheKey = mlipArtifactCacheKey(manifest.model_id, expectedSha256, filename);
    if (cache && typeof cache.match === "function") {
      try {
        const cached = await cache.match(cacheKey);
        if (cached) {
          const data = new Uint8Array(await cached.arrayBuffer());
          if (expectedBytes <= 0 || data.byteLength === expectedBytes) {
            const actualSha = await sha256Hex(data, subtle);
            if (actualSha === expectedSha256) {
              cacheHits += 1;
              loadedBytes += data.byteLength;
              onProgress({stage: "download", loaded: loadedBytes, total: totalBytes, cacheHit: true});
              return data;
            }
          }
          await cache.delete?.(cacheKey);
        }
      } catch {
        // Ignore cache read failures and fall back to network.
      }
    }

    const resp = await fetchImpl(`${root}/${filename}`, {signal});
    if (!resp.ok) {
      throw new Error(`Failed to fetch ${filename} (HTTP ${resp.status}).`);
    }
    const data = await fetchStreamBytes(resp, expectedBytes, delta => {
      loadedBytes += delta;
      onProgress({stage: "download", loaded: loadedBytes, total: totalBytes, cacheHit: false});
    });
    if (expectedBytes > 0 && data.byteLength !== expectedBytes) {
      throw new Error(`${filename} byte length mismatch: expected ${expectedBytes}, got ${data.byteLength}.`);
    }
    const actualSha = await sha256Hex(data, subtle);
    if (actualSha !== expectedSha256) {
      throw new Error(`SHA-256 verification failed for ${filename}.`);
    }
    if (cache && typeof cache.put === "function") {
      cacheWrites.push(
        Promise.resolve(cache.put(cacheKey, new Response(data, {
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(data.byteLength),
          },
        }))).catch(() => {}),
      );
    }
    return data;
  }

  const wasmBytes = await fetchVerifiedArtifact(
    manifest.wasm.file, manifest.wasm.bytes, manifest.wasm.sha256,
  );
  const glueBytes = await fetchVerifiedArtifact(
    manifest.wasm.js_glue, manifest.wasm.js_bytes ?? 0, manifest.wasm.js_sha256,
  );
  let wasmMtBytes = null;
  let glueMtSource = null;
  if (shouldFetchWasmMt) {
    try {
      const mtBin = await fetchVerifiedArtifact(
        manifest.wasm_mt.file, manifest.wasm_mt.bytes, manifest.wasm_mt.sha256,
      );
      const mtGlue = await fetchVerifiedArtifact(
        manifest.wasm_mt.js_glue, manifest.wasm_mt.js_bytes ?? 0, manifest.wasm_mt.js_sha256,
      );
      wasmMtBytes = mtBin;
      glueMtSource = new TextDecoder("utf-8").decode(mtGlue);
    } catch (err) {
      // SHA-256 verification failures always abort; missing optional MT files fail closed to ST.
      if (String(err?.message ?? "").includes("SHA-256")) throw err;
    }
  }
  let webgpuPlan = null;
  let webgpuWgsl = null;
  if (shouldFetchWebGpu) {
    try {
      const planBytes = await fetchVerifiedArtifact(
        manifest.webgpu.plan_file, manifest.webgpu.plan_bytes, manifest.webgpu.plan_sha256,
      );
      const wgslBytes = await fetchVerifiedArtifact(
        manifest.webgpu.wgsl_file, manifest.webgpu.wgsl_bytes, manifest.webgpu.wgsl_sha256,
      );
      webgpuPlan = JSON.parse(new TextDecoder("utf-8").decode(planBytes));
      webgpuWgsl = new TextDecoder("utf-8").decode(wgslBytes);
    } catch (err) {
      if (String(err?.message ?? "").includes("SHA-256")) throw err;
    }
  }
  let hvpWasmBytes = null;
  let hvpGlueSource = null;
  if (shouldFetchHvpWasm) {
    try {
      const hwBin = await fetchVerifiedArtifact(
        manifest.hvp.wasm.file, manifest.hvp.wasm.bytes, manifest.hvp.wasm.sha256,
      );
      const hwGlue = await fetchVerifiedArtifact(
        manifest.hvp.wasm.js_glue, manifest.hvp.wasm.js_bytes ?? 0, manifest.hvp.wasm.js_sha256,
      );
      hvpWasmBytes = hwBin;
      hvpGlueSource = new TextDecoder("utf-8").decode(hwGlue);
    } catch (err) {
      if (String(err?.message ?? "").includes("SHA-256")) throw err;
    }
  }
  let hvpWasmMtBytes = null;
  let hvpGlueMtSource = null;
  if (shouldFetchHvpWasmMt) {
    try {
      const hmtBin = await fetchVerifiedArtifact(
        manifest.hvp.wasm_mt.file, manifest.hvp.wasm_mt.bytes, manifest.hvp.wasm_mt.sha256,
      );
      const hmtGlue = await fetchVerifiedArtifact(
        manifest.hvp.wasm_mt.js_glue, manifest.hvp.wasm_mt.js_bytes ?? 0, manifest.hvp.wasm_mt.js_sha256,
      );
      hvpWasmMtBytes = hmtBin;
      hvpGlueMtSource = new TextDecoder("utf-8").decode(hmtGlue);
    } catch (err) {
      if (String(err?.message ?? "").includes("SHA-256")) throw err;
    }
  }
  let hvpWebgpuPlan = null;
  let hvpWebgpuWgsl = null;
  if (shouldFetchHvpWebGpu) {
    try {
      const hPlanBytes = await fetchVerifiedArtifact(
        manifest.hvp.webgpu.plan_file, manifest.hvp.webgpu.plan_bytes, manifest.hvp.webgpu.plan_sha256,
      );
      const hWgslBytes = await fetchVerifiedArtifact(
        manifest.hvp.webgpu.wgsl_file, manifest.hvp.webgpu.wgsl_bytes, manifest.hvp.webgpu.wgsl_sha256,
      );
      hvpWebgpuPlan = JSON.parse(new TextDecoder("utf-8").decode(hPlanBytes));
      hvpWebgpuWgsl = new TextDecoder("utf-8").decode(hWgslBytes);
    } catch (err) {
      if (String(err?.message ?? "").includes("SHA-256")) throw err;
    }
  }
  const weightsBytes = new Uint8Array(manifest.weights.total_bytes);
  let wOffset = 0;
  for (const shard of manifest.weights.shards) {
    const chunk = await fetchVerifiedArtifact(shard.file, shard.bytes, shard.sha256);
    weightsBytes.set(chunk, wOffset);
    wOffset += chunk.byteLength;
  }
  onProgress({stage: "verify", loaded: totalBytes, total: totalBytes, cacheHit: cacheHits === totalItems});
  const fullWeightsSha = await sha256Hex(weightsBytes, subtle);
  if (fullWeightsSha !== manifest.weights.sha256) {
    throw new Error("Reassembled weights.bin SHA-256 verification failed.");
  }
  if (cache && typeof cache.put === "function" && manifest.wasm.js_sha256) {
    await Promise.allSettled(cacheWrites);
    await Promise.resolve(cache.put(mlipManifestCacheKey(manifest.model_id), new Response(JSON.stringify(manifest), {
      headers: {"Content-Type": "application/json"},
    }))).catch(() => {});
  }

  return {
    manifest,
    wasmBytes,
    glueSource: new TextDecoder("utf-8").decode(glueBytes),
    ...(wasmMtBytes && glueMtSource ? {wasmMtBytes, glueMtSource} : {}),
    ...(webgpuPlan && webgpuWgsl ? {webgpuPlan, webgpuWgsl} : {}),
    ...(hvpWasmBytes && hvpGlueSource ? {hvpWasmBytes, hvpGlueSource} : {}),
    ...(hvpWasmMtBytes && hvpGlueMtSource ? {hvpWasmMtBytes, hvpGlueMtSource} : {}),
    ...(hvpWebgpuPlan && hvpWebgpuWgsl ? {hvpWebgpuPlan, hvpWebgpuWgsl} : {}),
    weightsBytes,
    cacheHit: cacheHits === totalItems,
    sourceUrl: root,
  };
}

/** Race tiny manifest.json probes across configured mirrors and return the fastest valid mirror.
 * Losers are aborted immediately as soon as the first valid manifest arrives. */
export async function selectFastestMlipMirror(preset, options = {}) {
  const fetchImpl = options.fetch ?? globalThis.fetch;
  if (typeof fetchImpl !== "function") {
    throw new Error("fetch() is unavailable in this environment.");
  }
  const mirrors = Array.isArray(options.mirrors) && options.mirrors.length
    ? options.mirrors
    : Object.keys(preset?.mirrors ?? {});
  if (!mirrors.length) {
    throw new Error(`No mirrors configured for MLIP preset ${preset?.id ?? "unknown"}.`);
  }
  const timeoutMs = Number.isFinite(options.timeoutMs) && options.timeoutMs > 0 ? options.timeoutMs : 12_000;
  const controllers = new Map();
  const timers = [];

  const cleanup = (winnerMirror = null) => {
    for (const timer of timers) clearTimeout(timer);
    timers.length = 0;
    for (const [name, controller] of controllers.entries()) {
      if (name !== winnerMirror) {
        try {
          controller.abort();
        } catch {
          // Ignore abort errors on settled controllers.
        }
      }
    }
  };

  const probes = mirrors.map(mirror => {
    const url = resolveMlipMirrorUrl(preset, mirror);
    const controller = typeof AbortController === "function" ? new AbortController() : null;
    if (controller) {
      controllers.set(mirror, controller);
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      timers.push(timer);
    }
    const started = performance.now();
    return (async () => {
      const resp = await fetchImpl(`${url}/manifest.json`, {
        cache: "no-cache",
        signal: controller?.signal,
      });
      if (!resp.ok) {
        throw new Error(`${mirror}: HTTP ${resp.status}`);
      }
      const manifest = validateMlipManifest(await resp.json());
      return {
        mirror,
        url,
        manifest,
        latencyMs: Math.max(0, performance.now() - started),
      };
    })();
  });

  try {
    const winner = await Promise.any(probes);
    cleanup(winner.mirror);
    return winner;
  } catch (err) {
    cleanup(null);
    const reasons = Array.isArray(err?.errors)
      ? err.errors.map(e => e?.message || String(e)).join("; ")
      : (err?.message || String(err));
    throw new Error(`All MLIP mirrors failed (${reasons}).`);
  }
}

/** Load an MLIP bundle from "auto" (fastest reachable mirror), a named mirror, or a custom URL,
 * automatically falling back to remaining mirrors if a download fails mid-transfer. */
export async function loadMlipBundleFromMirrors(preset, options = {}) {
  const mirror = options.mirror || "auto";
  const customUrl = options.customUrl || "";
  const onProgress = options.onProgress ?? (() => {});
  const configuredMirrors = Object.keys(preset?.mirrors ?? {});

  let orderedMirrors;
  let prefetchedByMirror = new Map();

  if (mirror === "custom") {
    orderedMirrors = ["custom"];
  } else if (mirror === "auto") {
    onProgress({stage: "manifest", loaded: 0, total: 0, cacheHit: false, mirror: "auto"});
    const fastest = await selectFastestMlipMirror(preset, {
      mirrors: configuredMirrors,
      fetch: options.fetch,
      timeoutMs: options.timeoutMs,
    });
    prefetchedByMirror.set(fastest.mirror, fastest.manifest);
    orderedMirrors = [fastest.mirror, ...configuredMirrors.filter(m => m !== fastest.mirror)];
  } else {
    orderedMirrors = [mirror, ...configuredMirrors.filter(m => m !== mirror)];
  }

  let lastError;
  for (const candidate of orderedMirrors) {
    try {
      const url = resolveMlipMirrorUrl(preset, candidate, customUrl);
      const bundle = await loadMlipBundleFromUrl(url, {
        ...options,
        prefetchedManifest: prefetchedByMirror.get(candidate),
        onProgress: evt => onProgress({...evt, mirror: candidate}),
      });
      return {bundle, mirror: candidate};
    } catch (error) {
      lastError = error;
    }
  }
  throw lastError ?? new Error(`Failed to load MLIP model ${preset?.id ?? "unknown"}.`);
}

/** Load and SHA-256 verify an offline local MLIP bundle from a filename -> Uint8Array map. */
export async function loadMlipBundleFromFiles(fileMap, options = {}) {
  const subtle = options.subtle ?? globalThis.crypto?.subtle;
  const lookup = new Map();
  for (const [name, data] of Object.entries(fileMap ?? {})) {
    const base = String(name).split(/[\\/]/).pop();
    lookup.set(base, data instanceof Uint8Array ? data : new Uint8Array(data));
  }
  const manifestBytes = lookup.get("manifest.json");
  if (!manifestBytes) {
    throw new Error("Local MLIP bundle must include manifest.json.");
  }
  const manifest = validateMlipManifest(JSON.parse(new TextDecoder("utf-8").decode(manifestBytes)));

  const wasmBytes = lookup.get(manifest.wasm.file);
  if (!wasmBytes) throw new Error(`Local MLIP bundle is missing ${manifest.wasm.file}.`);
  if (wasmBytes.byteLength !== manifest.wasm.bytes) {
    throw new Error(`${manifest.wasm.file} size mismatch.`);
  }
  if ((await sha256Hex(wasmBytes, subtle)) !== manifest.wasm.sha256) {
    throw new Error(`SHA-256 verification failed for ${manifest.wasm.file}.`);
  }

  const glueBytes = lookup.get(manifest.wasm.js_glue);
  if (!glueBytes) throw new Error(`Local MLIP bundle is missing ${manifest.wasm.js_glue}.`);
  if ((await sha256Hex(glueBytes, subtle)) !== manifest.wasm.js_sha256) {
    throw new Error(`SHA-256 verification failed for ${manifest.wasm.js_glue}.`);
  }

  let wasmMtBytes = null;
  let glueMtSource = null;
  if (manifest.wasm_mt) {
    const mtBin = lookup.get(manifest.wasm_mt.file);
    const mtGlue = lookup.get(manifest.wasm_mt.js_glue);
    if (mtBin && mtGlue) {
      if (mtBin.byteLength !== manifest.wasm_mt.bytes) {
        throw new Error(`${manifest.wasm_mt.file} size mismatch.`);
      }
      if ((await sha256Hex(mtBin, subtle)) !== manifest.wasm_mt.sha256) {
        throw new Error(`SHA-256 verification failed for ${manifest.wasm_mt.file}.`);
      }
      if ((await sha256Hex(mtGlue, subtle)) !== manifest.wasm_mt.js_sha256) {
        throw new Error(`SHA-256 verification failed for ${manifest.wasm_mt.js_glue}.`);
      }
      wasmMtBytes = mtBin;
      glueMtSource = new TextDecoder("utf-8").decode(mtGlue);
    }
  }

  let webgpuPlan = null;
  let webgpuWgsl = null;
  if (manifest.webgpu) {
    const planBytes = lookup.get(manifest.webgpu.plan_file);
    const wgslBytes = lookup.get(manifest.webgpu.wgsl_file);
    if (planBytes && wgslBytes) {
      if (planBytes.byteLength !== manifest.webgpu.plan_bytes) {
        throw new Error(`${manifest.webgpu.plan_file} size mismatch.`);
      }
      if ((await sha256Hex(planBytes, subtle)) !== manifest.webgpu.plan_sha256) {
        throw new Error(`SHA-256 verification failed for ${manifest.webgpu.plan_file}.`);
      }
      if (wgslBytes.byteLength !== manifest.webgpu.wgsl_bytes) {
        throw new Error(`${manifest.webgpu.wgsl_file} size mismatch.`);
      }
      if ((await sha256Hex(wgslBytes, subtle)) !== manifest.webgpu.wgsl_sha256) {
        throw new Error(`SHA-256 verification failed for ${manifest.webgpu.wgsl_file}.`);
      }
      webgpuPlan = JSON.parse(new TextDecoder("utf-8").decode(planBytes));
      webgpuWgsl = new TextDecoder("utf-8").decode(wgslBytes);
    }
  }

  let hvpWasmBytes = null;
  let hvpGlueSource = null;
  if (manifest.hvp?.wasm) {
    const hwBin = lookup.get(manifest.hvp.wasm.file);
    const hwGlue = lookup.get(manifest.hvp.wasm.js_glue);
    if (hwBin && hwGlue) {
      if (hwBin.byteLength !== manifest.hvp.wasm.bytes) {
        throw new Error(`${manifest.hvp.wasm.file} size mismatch.`);
      }
      if ((await sha256Hex(hwBin, subtle)) !== manifest.hvp.wasm.sha256) {
        throw new Error(`SHA-256 verification failed for ${manifest.hvp.wasm.file}.`);
      }
      if ((await sha256Hex(hwGlue, subtle)) !== manifest.hvp.wasm.js_sha256) {
        throw new Error(`SHA-256 verification failed for ${manifest.hvp.wasm.js_glue}.`);
      }
      hvpWasmBytes = hwBin;
      hvpGlueSource = new TextDecoder("utf-8").decode(hwGlue);
    }
  }
  let hvpWasmMtBytes = null;
  let hvpGlueMtSource = null;
  if (manifest.hvp?.wasm_mt) {
    const hmtBin = lookup.get(manifest.hvp.wasm_mt.file);
    const hmtGlue = lookup.get(manifest.hvp.wasm_mt.js_glue);
    if (hmtBin && hmtGlue) {
      if (hmtBin.byteLength !== manifest.hvp.wasm_mt.bytes) {
        throw new Error(`${manifest.hvp.wasm_mt.file} size mismatch.`);
      }
      if ((await sha256Hex(hmtBin, subtle)) !== manifest.hvp.wasm_mt.sha256) {
        throw new Error(`SHA-256 verification failed for ${manifest.hvp.wasm_mt.file}.`);
      }
      if ((await sha256Hex(hmtGlue, subtle)) !== manifest.hvp.wasm_mt.js_sha256) {
        throw new Error(`SHA-256 verification failed for ${manifest.hvp.wasm_mt.js_glue}.`);
      }
      hvpWasmMtBytes = hmtBin;
      hvpGlueMtSource = new TextDecoder("utf-8").decode(hmtGlue);
    }
  }
  let hvpWebgpuPlan = null;
  let hvpWebgpuWgsl = null;
  if (manifest.hvp?.webgpu) {
    const hPlanBytes = lookup.get(manifest.hvp.webgpu.plan_file);
    const hWgslBytes = lookup.get(manifest.hvp.webgpu.wgsl_file);
    if (hPlanBytes && hWgslBytes) {
      if (hPlanBytes.byteLength !== manifest.hvp.webgpu.plan_bytes) {
        throw new Error(`${manifest.hvp.webgpu.plan_file} size mismatch.`);
      }
      if ((await sha256Hex(hPlanBytes, subtle)) !== manifest.hvp.webgpu.plan_sha256) {
        throw new Error(`SHA-256 verification failed for ${manifest.hvp.webgpu.plan_file}.`);
      }
      if (hWgslBytes.byteLength !== manifest.hvp.webgpu.wgsl_bytes) {
        throw new Error(`${manifest.hvp.webgpu.wgsl_file} size mismatch.`);
      }
      if ((await sha256Hex(hWgslBytes, subtle)) !== manifest.hvp.webgpu.wgsl_sha256) {
        throw new Error(`SHA-256 verification failed for ${manifest.hvp.webgpu.wgsl_file}.`);
      }
      hvpWebgpuPlan = JSON.parse(new TextDecoder("utf-8").decode(hPlanBytes));
      hvpWebgpuWgsl = new TextDecoder("utf-8").decode(hWgslBytes);
    }
  }

  const weightsBytes = new Uint8Array(manifest.weights.total_bytes);
  let offset = 0;
  for (const shard of manifest.weights.shards) {
    const chunk = lookup.get(shard.file);
    if (!chunk) throw new Error(`Local MLIP bundle is missing ${shard.file}.`);
    if (chunk.byteLength !== shard.bytes) throw new Error(`${shard.file} size mismatch.`);
    if ((await sha256Hex(chunk, subtle)) !== shard.sha256) {
      throw new Error(`SHA-256 verification failed for ${shard.file}.`);
    }
    weightsBytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  if ((await sha256Hex(weightsBytes, subtle)) !== manifest.weights.sha256) {
    throw new Error("Reassembled weights.bin SHA-256 verification failed.");
  }

  return {
    manifest,
    wasmBytes,
    glueSource: new TextDecoder("utf-8").decode(glueBytes),
    ...(wasmMtBytes && glueMtSource ? {wasmMtBytes, glueMtSource} : {}),
    ...(webgpuPlan && webgpuWgsl ? {webgpuPlan, webgpuWgsl} : {}),
    ...(hvpWasmBytes && hvpGlueSource ? {hvpWasmBytes, hvpGlueSource} : {}),
    ...(hvpWasmMtBytes && hvpGlueMtSource ? {hvpWasmMtBytes, hvpGlueMtSource} : {}),
    ...(hvpWebgpuPlan && hvpWebgpuWgsl ? {hvpWebgpuPlan, hvpWebgpuWgsl} : {}),
    weightsBytes,
    cacheHit: false,
    sourceUrl: "local",
  };
}

/** Pure-JS L-BFGS geometry optimizer over any analytic (coordsBohr -> {energy, forces}) evaluator. */
export function runLbfgsOptimization(initialCoordsBohr, evaluateFn, options = {}) {
  const maxSteps = Math.max(1, Math.min(500, Number(options.maxOptSteps) || 60));
  const forceTol = Number.isFinite(options.optForceTol) && options.optForceTol > 0 ? options.optForceTol : 3e-4;
  const historyLimit = 8;
  const maxStepBohr = 0.25;
  const n = initialCoordsBohr.length;
  let x = Float64Array.from(initialCoordsBohr);

  let evalCount = 0;
  const evaluationsList = [];
  const maxAbs = arr => {
    let m = 0;
    for (let i = 0; i < arr.length; i++) {
      const a = Math.abs(arr[i]);
      if (a > m) m = a;
    }
    return m;
  };
  const evalAt = pos => {
    evalCount += 1;
    const ev = evaluateFn(pos);
    evaluationsList.push([ev.energy, maxAbs(ev.forces)]);
    return ev;
  };

  let cur = evalAt(x);
  const rms = arr => {
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
    return Math.sqrt(s / Math.max(1, arr.length));
  };
  const dot = (a, b) => {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  };

  let g = new Float64Array(n);
  for (let i = 0; i < n; i++) g[i] = -cur.forces[i];
  let maxForce = maxAbs(cur.forces);
  const steps = [{
    step: 0,
    energy: cur.energy,
    maxForce,
    rmsForce: rms(cur.forces),
    coordinates: Array.from(x),
  }];
  options.onStep?.(0, cur.energy, maxForce);

  const sHist = [];
  const yHist = [];
  const rhoHist = [];
  let converged = maxForce <= forceTol;

  for (let iter = 1; iter <= maxSteps && !converged; iter++) {
    // Two-loop L-BFGS recursion for search direction d = -H * g.
    const q = Float64Array.from(g);
    const m = sHist.length;
    const alpha = new Float64Array(m);
    for (let k = m - 1; k >= 0; k--) {
      alpha[k] = rhoHist[k] * dot(sHist[k], q);
      for (let i = 0; i < n; i++) q[i] -= alpha[k] * yHist[k][i];
    }
    let gamma = 1.0;
    if (m > 0) {
      const yy = dot(yHist[m - 1], yHist[m - 1]);
      if (yy > 1e-24) gamma = dot(sHist[m - 1], yHist[m - 1]) / yy;
    }
    const r = new Float64Array(n);
    for (let i = 0; i < n; i++) r[i] = gamma * q[i];
    for (let k = 0; k < m; k++) {
      const beta = rhoHist[k] * dot(yHist[k], r);
      const diff = alpha[k] - beta;
      for (let i = 0; i < n; i++) r[i] += sHist[k][i] * diff;
    }
    const d = new Float64Array(n);
    for (let i = 0; i < n; i++) d[i] = -r[i];

    // Guard descent direction and clamp maximum atomic displacement.
    let slope = dot(g, d);
    if (!Number.isFinite(slope) || slope >= 0) {
      for (let i = 0; i < n; i++) d[i] = -g[i];
      slope = dot(g, d);
      sHist.length = yHist.length = rhoHist.length = 0;
    }
    const dMax = maxAbs(d);
    let stepScale = dMax > maxStepBohr ? maxStepBohr / dMax : 1.0;

    // Backtracking line search with weak Armijo condition.
    let nextX = null;
    let nextEval = null;
    for (let ls = 0; ls < 12; ls++) {
      const cand = new Float64Array(n);
      for (let i = 0; i < n; i++) cand[i] = x[i] + stepScale * d[i];
      const ev = evalAt(cand);
      if (Number.isFinite(ev.energy) && ev.energy <= cur.energy + 1e-4 * stepScale * slope) {
        nextX = cand;
        nextEval = ev;
        break;
      }
      stepScale *= 0.5;
    }
    if (!nextEval) {
      // Accept tiny steepest-descent microstep if line search stalled due to FP32 noise.
      const cand = new Float64Array(n);
      const scale = Math.min(0.01, maxStepBohr / Math.max(1e-12, maxAbs(g)));
      for (let i = 0; i < n; i++) cand[i] = x[i] - scale * g[i];
      const ev = evalAt(cand);
      if (!Number.isFinite(ev.energy) || ev.energy >= cur.energy) break;
      nextX = cand;
      nextEval = ev;
    }

    const nextG = new Float64Array(n);
    for (let i = 0; i < n; i++) nextG[i] = -nextEval.forces[i];
    const s = new Float64Array(n);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      s[i] = nextX[i] - x[i];
      y[i] = nextG[i] - g[i];
    }
    const sy = dot(s, y);
    if (sy > 1e-14) {
      if (sHist.length >= historyLimit) {
        sHist.shift(); yHist.shift(); rhoHist.shift();
      }
      sHist.push(s);
      yHist.push(y);
      rhoHist.push(1.0 / sy);
    }

    x = nextX;
    cur = nextEval;
    g = nextG;
    maxForce = maxAbs(cur.forces);
    steps.push({
      step: iter,
      energy: cur.energy,
      maxForce,
      rmsForce: rms(cur.forces),
      coordinates: Array.from(x),
    });
    options.onStep?.(iter, cur.energy, maxForce);
    if (maxForce <= forceTol) converged = true;
  }

  return {
    coordinates: Array.from(x),
    energy: cur.energy,
    forces: cur.forces,
    converged,
    iterations: steps.length - 1,
    stepCount: steps.length - 1,
    evaluations: evalCount,
    evaluationsList,
    residual: maxForce,
    maxForce,
    rmsForce: rms(cur.forces),
    optimizer: "lbfgs",
    steps,
  };
}

/** Async L-BFGS geometry optimizer supporting WebGPU / async evaluators (and sync evaluators). */
export async function runLbfgsOptimizationAsync(initialCoordsBohr, evaluateFn, options = {}) {
  const maxSteps = Math.max(1, Math.min(500, Number(options.maxOptSteps) || 60));
  const forceTol = Number.isFinite(options.optForceTol) && options.optForceTol > 0 ? options.optForceTol : 3e-4;
  const historyLimit = 8;
  const maxStepBohr = 0.25;
  const n = initialCoordsBohr.length;
  let x = Float64Array.from(initialCoordsBohr);

  let evalCount = 0;
  const evaluationsList = [];
  const maxAbs = arr => {
    let m = 0;
    for (let i = 0; i < arr.length; i++) {
      const a = Math.abs(arr[i]);
      if (a > m) m = a;
    }
    return m;
  };
  const evalAt = async pos => {
    evalCount += 1;
    const ev = await evaluateFn(pos);
    evaluationsList.push([ev.energy, maxAbs(ev.forces)]);
    return ev;
  };

  let cur = await evalAt(x);
  const rms = arr => {
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
    return Math.sqrt(s / Math.max(1, arr.length));
  };
  const dot = (a, b) => {
    let s = 0;
    for (let i = 0; i < a.length; i++) s += a[i] * b[i];
    return s;
  };

  let g = new Float64Array(n);
  for (let i = 0; i < n; i++) g[i] = -cur.forces[i];
  let maxForce = maxAbs(cur.forces);
  const steps = [{
    step: 0,
    energy: cur.energy,
    maxForce,
    rmsForce: rms(cur.forces),
    coordinates: Array.from(x),
  }];
  options.onStep?.(0, cur.energy, maxForce);

  const sHist = [];
  const yHist = [];
  const rhoHist = [];
  let converged = maxForce <= forceTol;

  for (let iter = 1; iter <= maxSteps && !converged; iter++) {
    const q = Float64Array.from(g);
    const m = sHist.length;
    const alpha = new Float64Array(m);
    for (let k = m - 1; k >= 0; k--) {
      alpha[k] = rhoHist[k] * dot(sHist[k], q);
      for (let i = 0; i < n; i++) q[i] -= alpha[k] * yHist[k][i];
    }
    let gamma = 1.0;
    if (m > 0) {
      const yy = dot(yHist[m - 1], yHist[m - 1]);
      if (yy > 1e-24) gamma = dot(sHist[m - 1], yHist[m - 1]) / yy;
    }
    const r = new Float64Array(n);
    for (let i = 0; i < n; i++) r[i] = gamma * q[i];
    for (let k = 0; k < m; k++) {
      const beta = rhoHist[k] * dot(yHist[k], r);
      const diff = alpha[k] - beta;
      for (let i = 0; i < n; i++) r[i] += sHist[k][i] * diff;
    }
    const d = new Float64Array(n);
    for (let i = 0; i < n; i++) d[i] = -r[i];

    let slope = dot(g, d);
    if (!Number.isFinite(slope) || slope >= 0) {
      for (let i = 0; i < n; i++) d[i] = -g[i];
      slope = dot(g, d);
      sHist.length = yHist.length = rhoHist.length = 0;
    }
    const dMax = maxAbs(d);
    let stepScale = dMax > maxStepBohr ? maxStepBohr / dMax : 1.0;

    let nextX = null;
    let nextEval = null;
    for (let ls = 0; ls < 12; ls++) {
      const cand = new Float64Array(n);
      for (let i = 0; i < n; i++) cand[i] = x[i] + stepScale * d[i];
      const ev = await evalAt(cand);
      if (Number.isFinite(ev.energy) && ev.energy <= cur.energy + 1e-4 * stepScale * slope) {
        nextX = cand;
        nextEval = ev;
        break;
      }
      stepScale *= 0.5;
    }
    if (!nextEval) {
      const cand = new Float64Array(n);
      const scale = Math.min(0.01, maxStepBohr / Math.max(1e-12, maxAbs(g)));
      for (let i = 0; i < n; i++) cand[i] = x[i] - scale * g[i];
      const ev = await evalAt(cand);
      if (!Number.isFinite(ev.energy) || ev.energy >= cur.energy) break;
      nextX = cand;
      nextEval = ev;
    }

    const nextG = new Float64Array(n);
    for (let i = 0; i < n; i++) nextG[i] = -nextEval.forces[i];
    const s = new Float64Array(n);
    const y = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      s[i] = nextX[i] - x[i];
      y[i] = nextG[i] - g[i];
    }
    const sy = dot(s, y);
    if (sy > 1e-14) {
      if (sHist.length >= historyLimit) {
        sHist.shift(); yHist.shift(); rhoHist.shift();
      }
      sHist.push(s);
      yHist.push(y);
      rhoHist.push(1.0 / sy);
    }

    x = nextX;
    cur = nextEval;
    g = nextG;
    maxForce = maxAbs(cur.forces);
    steps.push({
      step: iter,
      energy: cur.energy,
      maxForce,
      rmsForce: rms(cur.forces),
      coordinates: Array.from(x),
    });
    options.onStep?.(iter, cur.energy, maxForce);
    if (maxForce <= forceTol) converged = true;
  }

  return {
    coordinates: Array.from(x),
    energy: cur.energy,
    forces: cur.forces,
    converged,
    iterations: steps.length - 1,
    evaluations: evalCount,
    evaluationsList,
    residual: maxForce,
    steps,
  };
}

function finalizeNumericalVibrations(numbers, coordsBohr, fd, maxForceEhBohr, stepBohr, masses, options = {}) {
  const nAtoms = numbers.length;
  const dof = nAtoms * 3;
  const temperatureK = Number(options.temperatureK) || 298.15;
  const forceToleranceEhBohr = Number.isFinite(options.forceToleranceEhBohr) && options.forceToleranceEhBohr > 0
    ? options.forceToleranceEhBohr : 5e-3;
  const invSqrtM = masses.map(m => 1 / Math.sqrt(m));
  const hessian = fd.hessian;
  const asymmetry = fd.asymmetry;
  // Symmetrize and mass-weight (Eh / (Bohr^2 * amu)).
  const mw = new Float64Array(dof * dof);
  for (let i = 0; i < dof; i++) {
    for (let j = 0; j < dof; j++) {
      const h = 0.5 * (hessian[i * dof + j] + hessian[j * dof + i]);
      mw[i * dof + j] = h * invSqrtM[Math.floor(i / 3)] * invSqrtM[Math.floor(j / 3)];
    }
  }

  // Project out rigid translations & rotations (Eckart frame) via Gram-Schmidt.
  let totalMass = 0;
  const com = [0, 0, 0];
  for (let a = 0; a < nAtoms; a++) {
    totalMass += masses[a];
    for (let k = 0; k < 3; k++) com[k] += masses[a] * coordsBohr[a * 3 + k];
  }
  for (let k = 0; k < 3; k++) com[k] /= totalMass;

  const basis = [];
  for (let axis = 0; axis < 3; axis++) {
    const t = new Float64Array(dof);
    for (let a = 0; a < nAtoms; a++) t[a * 3 + axis] = Math.sqrt(masses[a]);
    basis.push(t);
  }
  for (let axis = 0; axis < 3; axis++) {
    const r = new Float64Array(dof);
    for (let a = 0; a < nAtoms; a++) {
      const sm = Math.sqrt(masses[a]);
      const dx = coordsBohr[a * 3 + 0] - com[0];
      const dy = coordsBohr[a * 3 + 1] - com[1];
      const dz = coordsBohr[a * 3 + 2] - com[2];
      if (axis === 0) { r[a * 3 + 1] = -dz * sm; r[a * 3 + 2] = dy * sm; }
      else if (axis === 1) { r[a * 3 + 0] = dz * sm; r[a * 3 + 2] = -dx * sm; }
      else { r[a * 3 + 0] = -dy * sm; r[a * 3 + 1] = dx * sm; }
    }
    basis.push(r);
  }
  const ortho = [];
  for (const vec of basis) {
    const u = Float64Array.from(vec);
    for (const prev of ortho) {
      let d = 0;
      for (let i = 0; i < dof; i++) d += u[i] * prev[i];
      for (let i = 0; i < dof; i++) u[i] -= d * prev[i];
    }
    let norm = 0;
    for (let i = 0; i < dof; i++) norm += u[i] * u[i];
    norm = Math.sqrt(norm);
    if (norm > 1e-8) {
      for (let i = 0; i < dof; i++) u[i] /= norm;
      ortho.push(u);
    }
  }
  // Low-rank Eckart projection in O(r * dof^2) (r <= 6) instead of two dense O(dof^3) products:
  //   (I - Q Q^T) H (I - Q Q^T) = H - Q (H Q)^T - (H Q) Q^T + Q (Q^T H Q) Q^T.
  const nRigid = ortho.length;
  const hq = Array.from({length: nRigid}, () => new Float64Array(dof));
  for (let a = 0; a < nRigid; a++) {
    const qa = ortho[a];
    const hqa = hq[a];
    for (let i = 0; i < dof; i++) {
      let s = 0;
      const rowOff = i * dof;
      for (let k = 0; k < dof; k++) s += mw[rowOff + k] * qa[k];
      hqa[i] = s;
    }
  }
  const qthq = new Float64Array(nRigid * nRigid);
  for (let a = 0; a < nRigid; a++) {
    const qa = ortho[a];
    for (let b = a; b < nRigid; b++) {
      const hqb = hq[b];
      let s = 0;
      for (let i = 0; i < dof; i++) s += qa[i] * hqb[i];
      qthq[a * nRigid + b] = s;
      qthq[b * nRigid + a] = s;
    }
  }
  const mwProj = new Float64Array(dof * dof);
  for (let i = 0; i < dof; i++) {
    for (let j = i; j < dof; j++) {
      let val = mw[i * dof + j];
      for (let a = 0; a < nRigid; a++) {
        val -= ortho[a][i] * hq[a][j] + hq[a][i] * ortho[a][j];
        const qai = ortho[a][i];
        let inner = 0;
        for (let b = 0; b < nRigid; b++) inner += qthq[a * nRigid + b] * ortho[b][j];
        val += qai * inner;
      }
      mwProj[i * dof + j] = val;
      mwProj[j * dof + i] = val;
    }
  }

  const eig = symmetricEigenHouseholder(mwProj, dof);
  if (!eig.ok) throw new Error("Vibrational Hessian eigensolver did not converge.");
  const values = eig.values;
  const vectors = Array.from({length: dof}, (_, col) =>
    Array.from({length: dof}, (_, row) => eig.q[row * dof + col]),
  );
  // Conversion factor: sqrt(Eh / (Bohr^2 * amu)) -> cm^-1 (CODATA 2018)
  const AU_TO_CM1 = 5140.48714376;
  // Filter out the projected zero-frequency rigid modes (dot product with ortho > 0.5).
  const modes = [];
  let imaginaryCount = 0;
  let zpeHartree = 0;
  const CM1_TO_HARTREE = 4.556335252912e-6;
  for (let k = 0; k < dof; k++) {
    const vec = vectors[k];
    let rigidOverlap = 0;
    for (const q of ortho) {
      let d = 0;
      for (let i = 0; i < dof; i++) d += vec[i] * q[i];
      rigidOverlap += d * d;
    }
    if (rigidOverlap > 0.5) continue;
    const ev = values[k];
    const freq = (ev < 0 ? -1 : 1) * Math.sqrt(Math.abs(ev)) * AU_TO_CM1;
    if (freq < 0) imaginaryCount += 1;
    else zpeHartree += 0.5 * freq * CM1_TO_HARTREE;
    // Un-mass-weight Cartesian displacement vector and normalize.
    const disp = new Array(dof);
    let norm2 = 0;
    for (let i = 0; i < dof; i++) {
      const val = vec[i] * invSqrtM[Math.floor(i / 3)];
      disp[i] = val;
      norm2 += val * val;
    }
    const invN = norm2 > 0 ? 1 / Math.sqrt(norm2) : 1;
    for (let i = 0; i < dof; i++) disp[i] *= invN;
    modes.push({
      frequencyCm1: freq,
      imaginary: freq < 0,
      irIntensityKmMol: null,
      displacements: disp,
    });
  }
  const stationary = maxForceEhBohr <= forceToleranceEhBohr;
  let thermo = null;
  if (stationary && imaginaryCount === 0 && modes.length > 0 && temperatureK > 0) {
    // Harmonic vibrational partition function (CODATA 2018 constants).
    const HC_OVER_KB_K_CM = 1.438776877;
    const R_J_MOL_K = 8.31446261815324;
    let zpeKJMol = 0;
    let internalKJMol = 0;
    let entropyJMolK = 0;
    let cvJMolK = 0;
    let validThermo = true;
    for (const mode of modes) {
      if (mode.frequencyCm1 <= 1e-3) { validThermo = false; break; }
      const theta = HC_OVER_KB_K_CM * mode.frequencyCm1;
      const x = theta / temperatureK;
      zpeKJMol += 0.5 * R_J_MOL_K * theta / 1000;
      if (x > 700) {
        internalKJMol += 0.5 * R_J_MOL_K * theta / 1000;
      } else {
        const expX = Math.exp(x);
        const expNegX = Math.exp(-x);
        const denom = expX - 1;
        internalKJMol += R_J_MOL_K * theta * (0.5 + 1 / denom) / 1000;
        entropyJMolK += R_J_MOL_K * (x / denom - Math.log(1 - expNegX));
        cvJMolK += R_J_MOL_K * (x * x * expX) / (denom * denom);
      }
    }
    if (validThermo) {
      thermo = {
        zpeKJMol,
        internalKJMol,
        helmholtzKJMol: internalKJMol - (temperatureK * entropyJMolK) / 1000,
        entropyJMolK,
        cvJMolK,
      };
    }
  }
  return {
    temperatureK,
    stepBohr,
    rigidCount: ortho.length,
    asymmetry,
    evaluatedDisplacements: fd.evaluatedDisplacements,
    fullDisplacements: fd.fullDisplacements,
    symmetryOrder: fd.symmetryOrder,
    hessianMethod: fd.hessianMethod,
    stationary,
    maxForceEhBohr,
    forceToleranceEhBohr,
    modeCount: modes.length,
    imaginaryCount,
    zpeHartree,
    thermo,
    modes,
  };
}

/** Adapter over Householder tridiagonal QR returning `{values, vectors}` (column arrays) for P-RFO saddle search. */
function symmetricEigen(matrix, n) {
  const eig = symmetricEigenHouseholder(matrix, n);
  const values = Array.from(eig.values);
  const vectors = new Array(n);
  for (let col = 0; col < n; col++) {
    const v = new Array(n);
    for (let row = 0; row < n; row++) v[row] = eig.q[row * n + col];
    vectors[col] = v;
  }
  return {values, vectors};
}

/** Build an orthonormal basis for the complement of rigid translations & rotations (3N molecular coords).
 * When `masses` is provided, constructs exact mass-weighted Eckart rigid modes from the original
 * Cartesian geometry and atomic masses (required for projecting the mass-weighted Hessian). */
function buildActiveSubspaceBasis(coordsBohr, masses = null) {
  const dof = coordsBohr.length;
  const nAtoms = Math.floor(dof / 3);
  const com = [0, 0, 0];
  let totalWeight = 0;
  for (let a = 0; a < nAtoms; a++) {
    const w = masses ? masses[a] : 1;
    totalWeight += w;
    com[0] += w * coordsBohr[3 * a];
    com[1] += w * coordsBohr[3 * a + 1];
    com[2] += w * coordsBohr[3 * a + 2];
  }
  com[0] /= totalWeight; com[1] /= totalWeight; com[2] /= totalWeight;

  const rigidRaw = [];
  for (let axis = 0; axis < 3; axis++) {
    const t = new Float64Array(dof);
    for (let a = 0; a < nAtoms; a++) t[3 * a + axis] = masses ? Math.sqrt(masses[a]) : 1;
    rigidRaw.push(t);
  }
  for (let axis = 0; axis < 3; axis++) {
    const r = new Float64Array(dof);
    for (let a = 0; a < nAtoms; a++) {
      const sm = masses ? Math.sqrt(masses[a]) : 1;
      const dx = coordsBohr[3 * a] - com[0];
      const dy = coordsBohr[3 * a + 1] - com[1];
      const dz = coordsBohr[3 * a + 2] - com[2];
      if (axis === 0) { r[3 * a + 1] = -dz * sm; r[3 * a + 2] = dy * sm; }
      else if (axis === 1) { r[3 * a] = dz * sm; r[3 * a + 2] = -dx * sm; }
      else { r[3 * a] = -dy * sm; r[3 * a + 1] = dx * sm; }
    }
    rigidRaw.push(r);
  }

  const rigidOrtho = [];
  for (const vec of rigidRaw) {
    const u = Float64Array.from(vec);
    for (const prev of rigidOrtho) {
      let d = 0;
      for (let i = 0; i < dof; i++) d += u[i] * prev[i];
      for (let i = 0; i < dof; i++) u[i] -= d * prev[i];
    }
    let n2 = 0;
    for (let i = 0; i < dof; i++) n2 += u[i] * u[i];
    const nrm = Math.sqrt(n2);
    if (nrm > 1e-8) {
      for (let i = 0; i < dof; i++) u[i] /= nrm;
      rigidOrtho.push(u);
    }
  }

  // Complete orthonormal basis in the complement of rigidOrtho via modified Gram-Schmidt on unit vectors.
  const activeBasis = [];
  for (let e = 0; e < dof && activeBasis.length < dof - rigidOrtho.length; e++) {
    const u = new Float64Array(dof);
    u[e] = 1;
    for (const q of rigidOrtho) {
      const d = u[e] * q[e] !== 0 ? q[e] : 0;
      let proj = 0;
      for (let i = 0; i < dof; i++) proj += u[i] * q[i];
      for (let i = 0; i < dof; i++) u[i] -= proj * q[i];
      void d;
    }
    for (const prev of activeBasis) {
      let proj = 0;
      for (let i = 0; i < dof; i++) proj += u[i] * prev[i];
      for (let i = 0; i < dof; i++) u[i] -= proj * prev[i];
    }
    let n2 = 0;
    for (let i = 0; i < dof; i++) n2 += u[i] * u[i];
    const nrm = Math.sqrt(n2);
    if (nrm > 1e-6) {
      for (let i = 0; i < dof; i++) u[i] /= nrm;
      activeBasis.push(u);
    }
  }
  return {rigidCount: rigidOrtho.length, activeBasis};
}

/**
 * Pure-JS P-RFO / mode-tracking trust-radius first-order saddle corrector matching
 * src/geometry/saddle_optimizer.hpp's exact stepping, mode overlap, and verification contract.
 * Works on both 3N molecular potentials (with rigid-motion projection) and general N-D surfaces.
 */
export function runSaddleOptimization(coordsBohr, evaluateFn, options = {}) {
  const dof = coordsBohr.length;
  const projectRigid = options.projectRigidMotions !== undefined
    ? Boolean(options.projectRigidMotions)
    : Boolean(options.numbers && options.numbers.length >= 2 && dof === options.numbers.length * 3);
  const maxAttempts = Math.max(1, Math.min(100, Number(options.maxAttempts ?? options.maxOptSteps ?? 60)));
  const energyChangeTol = options.energyChange ?? 1e-6;
  const gradRmsTol = options.gradientRms ?? options.optForceTol ?? 3e-4;
  const gradMaxTol = options.gradientMax ?? (options.optForceTol ? options.optForceTol * 1.5 : 4.5e-4);
  const dispRmsTol = options.displacementRmsAngstrom ?? 1.2e-3;
  const dispMaxTol = options.displacementMaxAngstrom ?? 1.8e-3;
  const initialRadius = options.initialRadius ?? 0.1;
  const minRadius = options.minimumRadius ?? 1e-8;
  const maxRadius = options.maximumRadius ?? 0.5;
  const curvTol = options.curvatureTolerance ?? 1e-7;
  const minOverlap = options.minimumModeOverlap ?? 0.5;
  const acceptRatio = options.acceptanceRatio ?? 0.1;
  const stepBohr = options.stepBohr ?? 0.01;

  const dotVec = (a, b) => {
    let s = 0;
    for (let i = 0; i < dof; i++) s += a[i] * b[i];
    return s;
  };
  const rmsVec = a => Math.sqrt(dotVec(a, a) / dof);
  const maxVec = a => {
    let m = 0;
    for (let i = 0; i < dof; i++) m = Math.max(m, Math.abs(a[i]));
    return m;
  };

  let energyGradCalls = 0;
  let hessianCalls = 0;
  const evaluationsList = [];
  const trajectory = [];

  const evalState = pos => {
    energyGradCalls += 1;
    const ev = evaluateFn(pos);
    const grad = new Float64Array(dof);
    for (let i = 0; i < dof; i++) grad[i] = -ev.forces[i];
    evaluationsList.push([ev.energy, maxVec(grad)]);
    return {energy: ev.energy, gradient: grad, forces: Array.from(ev.forces)};
  };

  const evalHessian = pos => {
    hessianCalls += 1;
    let raw;
    if (typeof options.hessianFn === "function") {
      raw = Float64Array.from(options.hessianFn(pos));
    } else {
      raw = new Float64Array(dof * dof);
      const work = Float64Array.from(pos);
      for (let j = 0; j < dof; j++) {
        const base = work[j];
        work[j] = base + stepBohr;
        const fp = evaluateFn(work).forces;
        work[j] = base - stepBohr;
        const fm = evaluateFn(work).forces;
        work[j] = base;
        for (let i = 0; i < dof; i++) {
          raw[i * dof + j] = (fm[i] - fp[i]) / (2 * stepBohr);
        }
      }
    }
    for (let i = 0; i < dof; i++) {
      for (let j = i + 1; j < dof; j++) {
        const avg = 0.5 * (raw[i * dof + j] + raw[j * dof + i]);
        raw[i * dof + j] = avg;
        raw[j * dof + i] = avg;
      }
    }
    return raw;
  };

  const computeSpectrum = (pos, rawHessian) => {
    if (!projectRigid) {
      return symmetricEigen(rawHessian, dof);
    }
    const {activeBasis} = buildActiveSubspaceBasis(pos);
    const active = activeBasis.length;
    if (!active) throw new Error("Molecular saddle requires vibrational coordinates.");
    const reduced = new Float64Array(active * active);
    const tmp = new Float64Array(dof);
    for (let j = 0; j < active; j++) {
      const bj = activeBasis[j];
      for (let r = 0; r < dof; r++) {
        let s = 0;
        for (let c = 0; c < dof; c++) s += rawHessian[r * dof + c] * bj[c];
        tmp[r] = s;
      }
      for (let i = 0; i <= j; i++) {
        let s = 0;
        const bi = activeBasis[i];
        for (let r = 0; r < dof; r++) s += bi[r] * tmp[r];
        reduced[i * active + j] = s;
        reduced[j * active + i] = s;
      }
    }
    const {values, vectors: redVecs} = symmetricEigen(reduced, active);
    const fullVectors = redVecs.map(rv => {
      const fv = new Array(dof).fill(0);
      for (let k = 0; k < active; k++) {
        const bk = activeBasis[k];
        const coeff = rv[k];
        for (let r = 0; r < dof; r++) fv[r] += bk[r] * coeff;
      }
      return fv;
    });
    return {values, vectors: fullVectors};
  };

  const selectMode = (spectrum, prevMode) => {
    let selected = 0;
    let overlap = prevMode ? 0 : 1;
    let signedOverlap = 1;
    if (prevMode) {
      const pNorm = Math.sqrt(dotVec(prevMode, prevMode));
      for (let k = 0; k < spectrum.values.length; k++) {
        const cand = dotVec(spectrum.vectors[k], prevMode) / pNorm;
        if (Math.abs(cand) > overlap) {
          overlap = Math.abs(cand);
          signedOverlap = cand;
          selected = k;
        }
      }
    }
    if (overlap < minOverlap) return null;
    const sign = signedOverlap < 0 ? -1 : 1;
    const mode = spectrum.vectors[selected].map(v => sign * v);
    return {selected, mode, overlap};
  };

  let x = Float64Array.from(coordsBohr);
  let trustRadius = initialRadius;
  let attempts = 0;
  let acceptedSteps = 0;
  let energyChange = Infinity;
  let dispRmsAng = Infinity;
  let dispMaxAng = Infinity;
  let status = "attempt_limit";
  let stationaryVerified = false;
  let failure = "";

  let current = evalState(x);
  let hessian = evalHessian(x);
  let spectrum = computeSpectrum(x, hessian);
  let tracked = selectMode(spectrum, options.initialMode || null);
  if (!tracked) {
    status = "mode_tracking_lost";
  }

  const recordTraj = () => {
    trajectory.push({
      step: acceptedSteps,
      attempts,
      energy: current.energy,
      gradRms: rmsVec(current.gradient),
      gradMax: maxVec(current.gradient),
      targetCurvature: tracked ? spectrum.values[tracked.selected] : NaN,
      targetOverlap: tracked ? tracked.overlap : 0,
      trustRadius,
      coordinates: Array.from(x, v => v * ANGSTROM_PER_BOHR),
    });
    options.onStep?.(attempts, current.energy, maxVec(current.gradient));
  };

  if (tracked) recordTraj();

  while (tracked) {
    // Match src/geometry/saddle_optimizer.hpp: keep the last accepted state at the attempt
    // cap without running fresh-final verification.
    if (attempts >= maxAttempts) {
      status = "attempt_limit";
      break;
    }
    const gradRms = rmsVec(current.gradient);
    const gradMax = maxVec(current.gradient);
    const fiveTests = (
      (acceptedSteps === 0 ? gradRms <= gradRmsTol && gradMax <= gradMaxTol
        : energyChange <= energyChangeTol && dispRmsAng <= dispRmsTol && dispMaxAng <= dispMaxTol
          && gradRms <= gradRmsTol && gradMax <= gradMaxTol)
    );
    if (fiveTests) {
      // Fresh final verification: recompute energy, gradient, Hessian, and mode overlap at x
      // before setting stationaryVerified, retaining the last accepted state if verification fails.
      const finalState = evalState(x);
      const finalHess = evalHessian(x);
      const finalSpec = computeSpectrum(x, finalHess);
      const finalTracked = selectMode(finalSpec, tracked.mode);
      if (!finalTracked) {
        status = "mode_tracking_lost";
        break;
      }
      const verifiedEnergyChange = Math.max(
        acceptedSteps === 0 ? 0 : energyChange,
        Math.abs(finalState.energy - current.energy),
      );
      if (
        verifiedEnergyChange > energyChangeTol ||
        rmsVec(finalState.gradient) > gradRmsTol ||
        maxVec(finalState.gradient) > gradMaxTol
      ) {
        status = "evaluation_failed";
        failure = "fresh final verification changed the stationary state";
        break;
      }
      energyChange = verifiedEnergyChange;
      current = finalState;
      hessian = finalHess;
      spectrum = finalSpec;
      tracked = finalTracked;
      const negCount = spectrum.values.filter(v => v < -curvTol).length;
      const nearZero = spectrum.values.filter(v => Math.abs(v) <= curvTol).length;
      stationaryVerified = true;
      status = nearZero > 0 ? "ambiguous_curvature"
        : (negCount === 1 && spectrum.values[tracked.selected] < -curvTol ? "first_order_saddle" : "other_index");
      recordTraj();
      break;
    }
    if (spectrum.values[tracked.selected] >= -curvTol) {
      status = "target_not_negative";
      break;
    }

    // Rational eigenvector-following (P-RFO) step matching saddle_optimizer.hpp.
    const step = new Float64Array(dof);
    for (let k = 0; k < spectrum.values.length; k++) {
      const comp = dotVec(spectrum.vectors[k], current.gradient);
      const stiff = Math.max(Math.abs(spectrum.values[k]), curvTol);
      const amp = (k === tracked.selected ? 1 : -1) * (comp / (0.5 * stiff + 0.5 * Math.hypot(stiff, 2 * comp)));
      const vk = spectrum.vectors[k];
      for (let i = 0; i < dof; i++) step[i] += vk[i] * amp;
    }
    const stepNorm = Math.sqrt(dotVec(step, step));
    if (stepNorm > trustRadius) {
      const s = trustRadius / stepNorm;
      for (let i = 0; i < dof; i++) step[i] *= s;
    }

    const trialX = new Float64Array(dof);
    const predGrad = Float64Array.from(current.gradient);
    for (let i = 0; i < dof; i++) {
      trialX[i] = x[i] + step[i];
      let hs = 0;
      for (let j = 0; j < dof; j++) hs += hessian[i * dof + j] * step[j];
      predGrad[i] += hs;
    }

    attempts += 1;
    const trial = evalState(trialX);
    const merit = 0.5 * dotVec(current.gradient, current.gradient);
    const predRed = merit - 0.5 * dotVec(predGrad, predGrad);
    const actRed = merit - 0.5 * dotVec(trial.gradient, trial.gradient);
    const ratio = predRed > 0 ? actRed / predRed : 0;
    const stepRmsAng = rmsVec(step) * ANGSTROM_PER_BOHR;
    const stepMaxAng = maxVec(step) * ANGSTROM_PER_BOHR;
    const smallStationary = (
      maxVec(trial.gradient) <= gradMaxTol && rmsVec(trial.gradient) <= gradRmsTol
      && stepMaxAng <= dispMaxTol && stepRmsAng <= dispRmsTol
      && Math.abs(trial.energy - current.energy) <= energyChangeTol && actRed >= -1e-24
    );
    if (!(predRed > 0 && ratio >= acceptRatio) && !smallStationary) {
      trustRadius *= 0.5;
      if (trustRadius < minRadius) {
        status = "trust_exhausted";
        break;
      }
      recordTraj();
      continue;
    }

    const trialHess = evalHessian(trialX);
    const trialSpec = computeSpectrum(trialX, trialHess);
    const nextTracked = selectMode(trialSpec, tracked.mode);
    if (!nextTracked) {
      status = "mode_tracking_lost";
      break;
    }

    energyChange = Math.abs(trial.energy - current.energy);
    dispRmsAng = stepRmsAng;
    dispMaxAng = stepMaxAng;
    x = trialX;
    current = trial;
    hessian = trialHess;
    spectrum = trialSpec;
    tracked = nextTracked;
    acceptedSteps += 1;

    if (ratio > 0.75 && stepNorm >= 0.8 * trustRadius) trustRadius = Math.min(maxRadius, 2 * trustRadius);
    else if (ratio < 0.25) trustRadius = Math.max(minRadius, 0.5 * trustRadius);
    recordTraj();
  }

  const negCurv = spectrum.values.filter(v => v < -curvTol).length;
  const nearZeroCurv = spectrum.values.filter(v => Math.abs(v) <= curvTol).length;
  let vibrations = null;
  let imaginaryCount = 0;
  let imaginaryModeIndex = -1;
  let imaginaryFreqCm1 = null;
  if (Array.isArray(options.numbers) && options.numbers.length >= 2 && dof === options.numbers.length * 3) {
    // Reuse converged Hessian via numerical vibrations helper without recomputing 6N forces.
    const masses = options.numbers.map(z => STANDARD_MASSES[z] ?? Math.max(1, z * 2));
    const invSqrtM = masses.map(m => 1 / Math.sqrt(m));
    const mw = new Float64Array(dof * dof);
    for (let i = 0; i < dof; i++) {
      for (let j = 0; j < dof; j++) {
        mw[i * dof + j] = hessian[i * dof + j] * invSqrtM[Math.floor(i / 3)] * invSqrtM[Math.floor(j / 3)];
      }
    }
    const {rigidCount, activeBasis} = buildActiveSubspaceBasis(x, masses);
    const active = activeBasis.length;
    const red = new Float64Array(active * active);
    const tmp = new Float64Array(dof);
    for (let j = 0; j < active; j++) {
      const bj = activeBasis[j];
      for (let r = 0; r < dof; r++) {
        let s = 0;
        for (let c = 0; c < dof; c++) s += mw[r * dof + c] * bj[c];
        tmp[r] = s;
      }
      for (let i = 0; i <= j; i++) {
        let s = 0;
        for (let r = 0; r < dof; r++) s += activeBasis[i][r] * tmp[r];
        red[i * active + j] = s;
        red[j * active + i] = s;
      }
    }
    const eig = symmetricEigen(red, active);
    const AU_TO_CM1 = 5140.48714376;
    const modes = eig.values.map((ev, idx) => {
      const freq = (ev < 0 ? -1 : 1) * Math.sqrt(Math.abs(ev)) * AU_TO_CM1;
      if (freq < -10.0) {
        imaginaryCount += 1;
        if (imaginaryModeIndex < 0 || freq < imaginaryFreqCm1) {
          imaginaryModeIndex = idx;
          imaginaryFreqCm1 = freq;
        }
      }
      const disp = new Array(dof).fill(0);
      for (let k = 0; k < active; k++) {
        const bk = activeBasis[k];
        const coeff = eig.vectors[idx][k];
        for (let r = 0; r < dof; r++) disp[r] += bk[r] * coeff * invSqrtM[Math.floor(r / 3)];
      }
      let n2 = 0;
      for (let r = 0; r < dof; r++) n2 += disp[r] * disp[r];
      const invN = n2 > 0 ? 1 / Math.sqrt(n2) : 1;
      for (let r = 0; r < dof; r++) disp[r] *= invN;
      return {frequencyCm1: freq, imaginary: freq < 0, irIntensityKmMol: null, displacements: disp};
    });
    const maxForceAtom = maxVec(current.forces);
    vibrations = {
      temperatureK: Number(options.temperatureK) || 298.15,
      stepBohr,
      rigidCount,
      asymmetry: 0,
      stationary: maxForceAtom <= 5e-3,
      maxForceEhBohr: maxForceAtom,
      forceToleranceEhBohr: 5e-3,
      modeCount: modes.length,
      imaginaryCount,
      thermo: null,
      modes,
    };
  }

  return {
    coordinates: Array.from(x),
    energy: current.energy,
    forces: current.forces,
    iterations: acceptedSteps,
    residual: maxVec(current.gradient),
    evaluationsList,
    vibrations,
    ts: {
      status,
      stationaryVerified,
      negativeCurvatures: negCurv,
      nearZeroCurvatures: nearZeroCurv,
      targetCurvature: tracked ? spectrum.values[tracked.selected] : NaN,
      targetOverlap: tracked ? tracked.overlap : 0,
      gradientRms: rmsVec(current.gradient),
      gradientMax: maxVec(current.gradient),
      trustRadius,
      acceptedSteps,
      attempts,
      hessianCalls,
      energyGradientCalls: energyGradCalls,
      imaginaryCount,
      imaginaryModeIndex,
      imaginaryFreqCm1,
      failure,
      trajectory,
    },
  };
}

/** Assemble an exact 3N x 3N Cartesian Hessian (Hartree / Bohr^2) from analytic HVP calls.
 * Exploits exact translational invariance (sum_b H_{a,b} = 0) to reduce HVP evaluations
 * from 3N to 3(N - 1) columns (more than 2x fewer evaluations than 6N central FD, with zero
 * step-size truncation error). */
export function computeAnalyticHvpHessian(nAtoms, hvpFn, options = {}) {
  const dof = nAtoms * 3;
  const hessian = new Float64Array(dof * dof);
  if (nAtoms <= 1) {
    return {
      hessian,
      asymmetry: 0,
      evaluatedDisplacements: 0,
      fullDisplacements: 6 * nAtoms,
      symmetryOrder: 1,
      hessianMethod: "analytic-hvp",
    };
  }
  const nCols = (nAtoms - 1) * 3;
  const tangent = new Float64Array(dof);
  for (let col = 0; col < nCols; col++) {
    tangent[col] = 1.0;
    const hvp = hvpFn(tangent);
    tangent[col] = 0.0;
    if (!hvp || hvp.length !== dof) {
      throw new Error("Analytic HVP evaluator returned invalid vector length.");
    }
    for (let row = 0; row < dof; row++) {
      const v = Number(hvp[row]);
      if (!Number.isFinite(v)) {
        throw new Error("Analytic HVP evaluator produced non-finite entry.");
      }
      hessian[row * dof + col] = v;
    }
    options.onProgress?.(col + 1, nCols);
  }
  // Last atom columns via exact translational invariance: sum_{b=0}^{N-1} H_{i, 3b + c} = 0.
  const lastBase = (nAtoms - 1) * 3;
  for (let row = 0; row < dof; row++) {
    for (let axis = 0; axis < 3; axis++) {
      let s = 0;
      for (let b = 0; b < nAtoms - 1; b++) {
        s += hessian[row * dof + b * 3 + axis];
      }
      hessian[row * dof + lastBase + axis] = -s;
    }
  }
  let asymmetry = 0;
  for (let i = 0; i < dof; i++) {
    for (let j = i + 1; j < dof; j++) {
      const a = hessian[i * dof + j];
      const b = hessian[j * dof + i];
      const diff = Math.abs(a - b);
      if (diff > asymmetry) asymmetry = diff;
      const avg = 0.5 * (a + b);
      hessian[i * dof + j] = avg;
      hessian[j * dof + i] = avg;
    }
  }
  return {
    hessian,
    asymmetry,
    evaluatedDisplacements: nCols,
    fullDisplacements: 6 * nAtoms,
    symmetryOrder: 1,
    hessianMethod: "analytic-hvp",
  };
}

/** Async version of ``computeAnalyticHvpHessian`` for WebGPU or async HVP evaluators. */
export async function computeAnalyticHvpHessianAsync(nAtoms, hvpFn, options = {}) {
  const dof = nAtoms * 3;
  const hessian = new Float64Array(dof * dof);
  if (nAtoms <= 1) {
    return {
      hessian,
      asymmetry: 0,
      evaluatedDisplacements: 0,
      fullDisplacements: 6 * nAtoms,
      symmetryOrder: 1,
      hessianMethod: "analytic-hvp",
    };
  }
  const nCols = (nAtoms - 1) * 3;
  const tangent = new Float64Array(dof);
  options.onProgress?.(0, nCols, "analytic-hvp");
  for (let col = 0; col < nCols; col++) {
    tangent[col] = 1.0;
    const hvp = await hvpFn(tangent);
    tangent[col] = 0.0;
    if (!hvp || hvp.length !== dof) {
      throw new Error("Analytic HVP evaluator returned invalid vector length.");
    }
    for (let row = 0; row < dof; row++) {
      const v = Number(hvp[row]);
      if (!Number.isFinite(v)) {
        throw new Error("Analytic HVP evaluator produced non-finite entry.");
      }
      hessian[row * dof + col] = v;
    }
    options.onProgress?.(col + 1, nCols, "analytic-hvp");
  }
  const lastBase = (nAtoms - 1) * 3;
  for (let row = 0; row < dof; row++) {
    for (let axis = 0; axis < 3; axis++) {
      let s = 0;
      for (let b = 0; b < nAtoms - 1; b++) {
        s += hessian[row * dof + b * 3 + axis];
      }
      hessian[row * dof + lastBase + axis] = -s;
    }
  }
  let asymmetry = 0;
  for (let i = 0; i < dof; i++) {
    for (let j = i + 1; j < dof; j++) {
      const a = hessian[i * dof + j];
      const b = hessian[j * dof + i];
      const diff = Math.abs(a - b);
      if (diff > asymmetry) asymmetry = diff;
      const avg = 0.5 * (a + b);
      hessian[i * dof + j] = avg;
      hessian[j * dof + i] = avg;
    }
  }
  return {
    hessian,
    asymmetry,
    evaluatedDisplacements: nCols,
    fullDisplacements: 6 * nAtoms,
    symmetryOrder: 1,
    hessianMethod: "analytic-hvp",
  };
}

/** Singularity-free Bofill (1994) symmetric rank-2 Hessian update for indefinite TS Hessians.
 * Combines SR1 and Powell-Symmetric-Broyden with weight phi = (s^T dg)^2 / (||s||^2 ||dg||^2),
 * preserving negative curvature while satisfying the secant equation H_new * s = y identically. */
export function applyBofillHessianUpdate(hessian, step, gradDiff, dof) {
  const next = Float64Array.from(hessian);
  let s2 = 0;
  for (let i = 0; i < dof; i++) s2 += step[i] * step[i];
  if (!(s2 > 1e-24)) return next;

  const dg = new Float64Array(dof);
  let d2 = 0;
  let sd = 0;
  for (let i = 0; i < dof; i++) {
    let hs = 0;
    const rowOff = i * dof;
    for (let j = 0; j < dof; j++) hs += hessian[rowOff + j] * step[j];
    const d = gradDiff[i] - hs;
    dg[i] = d;
    d2 += d * d;
    sd += step[i] * d;
  }
  if (!(d2 > 1e-24)) return next;

  const phi = (sd * sd) / (s2 * d2);
  const oneMinusPhi = 1 - phi;
  const invS2 = 1 / s2;
  const sdOverS2Sq = sd * invS2 * invS2;
  // phi * (dg dg^T / sd) simplifies identically to (sd / (s2 * d2)) * dg dg^T (zero singularity).
  const sr1Coeff = sd / (s2 * d2);

  for (let i = 0; i < dof; i++) {
    const si = step[i];
    const dgi = dg[i];
    for (let j = i; j < dof; j++) {
      const sj = step[j];
      const dgj = dg[j];
      const dPsb = (dgi * sj + si * dgj) * invS2 - sdOverS2Sq * si * sj;
      const delta = sr1Coeff * dgi * dgj + oneMinusPhi * dPsb;
      const val = next[i * dof + j] + delta;
      next[i * dof + j] = val;
      next[j * dof + i] = val;
    }
  }
  return next;
}

/** Async P-RFO / mode-tracking first-order saddle optimizer supporting async energy/force
 * and analytic HVP Hessian evaluators with Bofill quasi-Newton Hessian updates and exact
 * fresh final saddle verification. */
export async function runSaddleOptimizationAsync(coordsBohr, evaluateFn, options = {}) {
  const dof = coordsBohr.length;
  const projectRigid = options.projectRigidMotions !== undefined
    ? Boolean(options.projectRigidMotions)
    : Boolean(options.numbers && options.numbers.length >= 2 && dof === options.numbers.length * 3);
  const maxAttempts = Math.max(1, Math.min(100, Number(options.maxAttempts ?? options.maxOptSteps ?? 60)));
  const energyChangeTol = options.energyChange ?? 1e-6;
  const gradRmsTol = options.gradientRms ?? options.optForceTol ?? 3e-4;
  const gradMaxTol = options.gradientMax ?? (options.optForceTol ? options.optForceTol * 1.5 : 4.5e-4);
  const dispRmsTol = options.displacementRmsAngstrom ?? 1.2e-3;
  const dispMaxTol = options.displacementMaxAngstrom ?? 1.8e-3;
  const initialRadius = options.initialRadius ?? 0.1;
  const minRadius = options.minimumRadius ?? 1e-8;
  const maxRadius = options.maximumRadius ?? 0.5;
  const curvTol = options.curvatureTolerance ?? 1e-7;
  const minOverlap = options.minimumModeOverlap ?? 0.5;
  const acceptRatio = options.acceptanceRatio ?? 0.1;
  const stepBohr = options.stepBohr ?? 0.01;
  const hessianRecalc = Math.max(1, Math.round(Number(options.hessianRecalc ?? 5)));

  const dotVec = (a, b) => {
    let s = 0;
    for (let i = 0; i < dof; i++) s += a[i] * b[i];
    return s;
  };
  const rmsVec = a => Math.sqrt(dotVec(a, a) / dof);
  const maxVec = a => {
    let m = 0;
    for (let i = 0; i < dof; i++) m = Math.max(m, Math.abs(a[i]));
    return m;
  };

  let energyGradCalls = 0;
  let hessianCalls = 0;
  let hvpUnavailable = false;
  let hessianFallbackReason = "";
  let lastHessianMethod = typeof options.hessianFn === "function"
    ? (options.hessianMethod || "analytic-hvp")
    : "central-fd";
  const evaluationsList = [];
  const trajectory = [];

  const evalState = async pos => {
    energyGradCalls += 1;
    const ev = await evaluateFn(pos);
    const grad = new Float64Array(dof);
    for (let i = 0; i < dof; i++) grad[i] = -ev.forces[i];
    evaluationsList.push([ev.energy, maxVec(grad)]);
    return {energy: ev.energy, gradient: grad, forces: Array.from(ev.forces)};
  };

  const evalHessian = async pos => {
    hessianCalls += 1;
    let raw = null;
    if (typeof options.hessianFn === "function" && !hvpUnavailable) {
      try {
        const res = await options.hessianFn(pos);
        raw = Float64Array.from(res?.hessian ?? res);
        lastHessianMethod = res?.hessianMethod || options.hessianMethod || "analytic-hvp";
      } catch (err) {
        if (options.requireAnalyticHessian) throw err;
        // Latch analytic HVP unavailable so subsequent TS steps do not repeatedly
        // trigger doomed OOM/device-limit allocations before falling back to FD.
        hvpUnavailable = true;
        hessianFallbackReason = err?.message || String(err);
        options.onHessianFallback?.(hessianFallbackReason);
        raw = null;
      }
    }
    if (!raw) {
      lastHessianMethod = "central-fd";
      raw = new Float64Array(dof * dof);
      const work = Float64Array.from(pos);
      const nAtoms = Math.floor(dof / 3);
      // Exploit exact translational invariance (sum_b H_{i, 3b+c} = 0) when rigid
      // motions are projected: 6*(N-1) force calls instead of 6*N.
      const useTransSumRule = projectRigid && nAtoms >= 2 && dof === nAtoms * 3;
      const nCols = useTransSumRule ? (nAtoms - 1) * 3 : dof;
      options.onHessianProgress?.(0, nCols, "central-fd");
      for (let j = 0; j < nCols; j++) {
        const base = work[j];
        work[j] = base + stepBohr;
        const fp = (await evaluateFn(work)).forces;
        work[j] = base - stepBohr;
        const fm = (await evaluateFn(work)).forces;
        work[j] = base;
        for (let i = 0; i < dof; i++) {
          raw[i * dof + j] = (fm[i] - fp[i]) / (2 * stepBohr);
        }
        options.onHessianProgress?.(j + 1, nCols, "central-fd");
      }
      if (useTransSumRule) {
        const lastBase = (nAtoms - 1) * 3;
        for (let i = 0; i < dof; i++) {
          for (let axis = 0; axis < 3; axis++) {
            let s = 0;
            for (let b = 0; b < nAtoms - 1; b++) {
              s += raw[i * dof + b * 3 + axis];
            }
            raw[i * dof + lastBase + axis] = -s;
          }
        }
      }
    }
    for (let i = 0; i < dof; i++) {
      for (let j = i + 1; j < dof; j++) {
        const avg = 0.5 * (raw[i * dof + j] + raw[j * dof + i]);
        raw[i * dof + j] = avg;
        raw[j * dof + i] = avg;
      }
    }
    return raw;
  };

  const computeSpectrum = (pos, rawHessian) => {
    if (!projectRigid) {
      return symmetricEigen(rawHessian, dof);
    }
    const {activeBasis} = buildActiveSubspaceBasis(pos);
    const active = activeBasis.length;
    if (!active) throw new Error("Molecular saddle requires vibrational coordinates.");
    const reduced = new Float64Array(active * active);
    const tmp = new Float64Array(dof);
    for (let j = 0; j < active; j++) {
      const bj = activeBasis[j];
      for (let r = 0; r < dof; r++) {
        let s = 0;
        for (let c = 0; c < dof; c++) s += rawHessian[r * dof + c] * bj[c];
        tmp[r] = s;
      }
      for (let i = 0; i <= j; i++) {
        let s = 0;
        const bi = activeBasis[i];
        for (let r = 0; r < dof; r++) s += bi[r] * tmp[r];
        reduced[i * active + j] = s;
        reduced[j * active + i] = s;
      }
    }
    const {values, vectors: redVecs} = symmetricEigen(reduced, active);
    const fullVectors = redVecs.map(rv => {
      const fv = new Array(dof).fill(0);
      for (let k = 0; k < active; k++) {
        const bk = activeBasis[k];
        const coeff = rv[k];
        for (let r = 0; r < dof; r++) fv[r] += bk[r] * coeff;
      }
      return fv;
    });
    return {values, vectors: fullVectors};
  };

  const selectMode = (spectrum, prevMode) => {
    let selected = 0;
    let overlap = prevMode ? 0 : 1;
    let signedOverlap = 1;
    if (prevMode) {
      const pNorm = Math.sqrt(dotVec(prevMode, prevMode));
      for (let k = 0; k < spectrum.values.length; k++) {
        const cand = dotVec(spectrum.vectors[k], prevMode) / pNorm;
        if (Math.abs(cand) > overlap) {
          overlap = Math.abs(cand);
          signedOverlap = cand;
          selected = k;
        }
      }
    }
    if (overlap < minOverlap) return null;
    const sign = signedOverlap < 0 ? -1 : 1;
    const mode = spectrum.vectors[selected].map(v => sign * v);
    return {selected, mode, overlap};
  };

  let x = Float64Array.from(coordsBohr);
  let trustRadius = initialRadius;
  let attempts = 0;
  let acceptedSteps = 0;
  let stepsSinceExactHess = 0;
  let consecutiveRejects = 0;
  let energyChange = Infinity;
  let dispRmsAng = Infinity;
  let dispMaxAng = Infinity;
  let status = "attempt_limit";
  let stationaryVerified = false;
  let failure = "";

  let current = await evalState(x);
  let hessian = await evalHessian(x);
  let spectrum = computeSpectrum(x, hessian);
  let tracked = selectMode(spectrum, options.initialMode || null);
  if (!tracked) status = "mode_tracking_lost";

  const recordTraj = () => {
    trajectory.push({
      step: acceptedSteps,
      attempts,
      energy: current.energy,
      gradRms: rmsVec(current.gradient),
      gradMax: maxVec(current.gradient),
      targetCurvature: tracked ? spectrum.values[tracked.selected] : NaN,
      targetOverlap: tracked ? tracked.overlap : 0,
      trustRadius,
      coordinates: Array.from(x, v => v * ANGSTROM_PER_BOHR),
    });
    options.onStep?.(attempts, current.energy, maxVec(current.gradient));
  };
  if (tracked) recordTraj();

  while (tracked) {
    if (attempts >= maxAttempts) {
      status = "attempt_limit";
      break;
    }
    const gradRms = rmsVec(current.gradient);
    const gradMax = maxVec(current.gradient);
    const fiveTests = (
      (acceptedSteps === 0 ? gradRms <= gradRmsTol && gradMax <= gradMaxTol
        : energyChange <= energyChangeTol && dispRmsAng <= dispRmsTol && dispMaxAng <= dispMaxTol
          && gradRms <= gradRmsTol && gradMax <= gradMaxTol)
    );
    if (fiveTests) {
      const finalState = await evalState(x);
      const finalHess = await evalHessian(x);
      const finalSpec = computeSpectrum(x, finalHess);
      const finalTracked = selectMode(finalSpec, tracked.mode);
      if (!finalTracked) {
        status = "mode_tracking_lost";
        break;
      }
      const verifiedEnergyChange = Math.max(
        acceptedSteps === 0 ? 0 : energyChange,
        Math.abs(finalState.energy - current.energy),
      );
      if (
        verifiedEnergyChange > energyChangeTol ||
        rmsVec(finalState.gradient) > gradRmsTol ||
        maxVec(finalState.gradient) > gradMaxTol
      ) {
        status = "evaluation_failed";
        failure = "fresh final verification changed the stationary state";
        break;
      }
      energyChange = verifiedEnergyChange;
      current = finalState;
      hessian = finalHess;
      spectrum = finalSpec;
      tracked = finalTracked;
      const negCount = spectrum.values.filter(v => v < -curvTol).length;
      const nearZero = spectrum.values.filter(v => Math.abs(v) <= curvTol).length;
      stationaryVerified = true;
      status = nearZero > 0 ? "ambiguous_curvature"
        : (negCount === 1 && spectrum.values[tracked.selected] < -curvTol ? "first_order_saddle" : "other_index");
      recordTraj();
      break;
    }
    if (spectrum.values[tracked.selected] >= -curvTol) {
      if (stepsSinceExactHess > 0) {
        // Verify with an exact Hessian before aborting on an approximate Bofill curvature.
        hessian = await evalHessian(x);
        stepsSinceExactHess = 0;
        spectrum = computeSpectrum(x, hessian);
        const refreshed = selectMode(spectrum, tracked.mode);
        if (!refreshed) {
          status = "mode_tracking_lost";
          break;
        }
        tracked = refreshed;
        if (spectrum.values[tracked.selected] >= -curvTol) {
          status = "target_not_negative";
          break;
        }
      } else {
        status = "target_not_negative";
        break;
      }
    }

    // Baker (1986) Partitioned Rational Function Optimization (P-RFO) step:
    //   - Maximize along tracked mode `sel` with positive shift lambda_p > max(0, lambda_sel).
    //   - Minimize along all orthogonal modes k != sel with shift lambda_n < min(0, min_{k!=sel} lambda_k),
    //     solving sum_{k!=sel} g_k^2 / (lambda_k - lambda_n) + lambda_n = 0 via safeguarded bisection.
    //     This slides downhill off higher-order ridges (extra negative eigenvalues) into the
    //     first-order saddle basin instead of stalling on negative orthogonal curvature.
    const nModes = spectrum.values.length;
    const gProj = new Float64Array(nModes);
    let minOtherLam = Infinity;
    let otherG2Sum = 0;
    for (let k = 0; k < nModes; k++) {
      gProj[k] = dotVec(spectrum.vectors[k], current.gradient);
      if (k !== tracked.selected) {
        if (spectrum.values[k] < minOtherLam) minOtherLam = spectrum.values[k];
        otherG2Sum += gProj[k] * gProj[k];
      }
    }
    let lambdaN = 0;
    if (nModes > 1) {
      const upperBase = Math.min(0, minOtherLam);
      const epsShift = Math.max(curvTol, 1e-10 * (1 + Math.abs(minOtherLam)));
      const evalSecular = lam => {
        let s = lam;
        for (let k = 0; k < nModes; k++) {
          if (k === tracked.selected) continue;
          const denom = spectrum.values[k] - lam;
          if (denom <= 0) return Infinity;
          s += (gProj[k] * gProj[k]) / denom;
        }
        return s;
      };
      // Analytic lower bound where f(lo) <= 0 is guaranteed.
      let lo = 0.5 * (minOtherLam - Math.hypot(minOtherLam, 2 * Math.sqrt(otherG2Sum))) - epsShift;
      while (evalSecular(lo) > 0) lo = lo * 2 - 1;
      let hi = upperBase - 1e-14;
      if (evalSecular(hi) <= 0) {
        // Exact zero gradient projection on lowest negative non-target mode (symmetry plane).
        lambdaN = upperBase - epsShift;
      } else {
        for (let it = 0; it < 64; it++) {
          const mid = 0.5 * (lo + hi);
          if (evalSecular(mid) > 0) hi = mid;
          else lo = mid;
          if (hi - lo <= 1e-13 * (1 + Math.abs(mid))) break;
        }
        lambdaN = 0.5 * (lo + hi);
      }
    }
    const step = new Float64Array(dof);
    for (let k = 0; k < nModes; k++) {
      const comp = gProj[k];
      let amp;
      if (k === tracked.selected) {
        const stiff = Math.max(Math.abs(spectrum.values[k]), curvTol);
        amp = comp / (0.5 * stiff + 0.5 * Math.hypot(stiff, 2 * comp));
      } else {
        const denom = Math.max(spectrum.values[k] - lambdaN, curvTol);
        amp = -comp / denom;
      }
      const vk = spectrum.vectors[k];
      for (let i = 0; i < dof; i++) step[i] += vk[i] * amp;
    }
    const stepNorm = Math.sqrt(dotVec(step, step));
    if (stepNorm > trustRadius) {
      const s = trustRadius / stepNorm;
      for (let i = 0; i < dof; i++) step[i] *= s;
    }

    const trialX = new Float64Array(dof);
    const predGrad = Float64Array.from(current.gradient);
    let predDeltaE = 0;
    for (let i = 0; i < dof; i++) {
      trialX[i] = x[i] + step[i];
      let hs = 0;
      for (let j = 0; j < dof; j++) hs += hessian[i * dof + j] * step[j];
      predGrad[i] += hs;
      predDeltaE += current.gradient[i] * step[i] + 0.5 * step[i] * hs;
    }

    attempts += 1;
    const trial = await evalState(trialX);
    const actDeltaE = trial.energy - current.energy;
    const merit = 0.5 * dotVec(current.gradient, current.gradient);
    const predRed = merit - 0.5 * dotVec(predGrad, predGrad);
    const actRed = merit - 0.5 * dotVec(trial.gradient, trial.gradient);
    const gradRatio = predRed > 0 ? actRed / predRed : 0;
    const energyRatio = Math.abs(predDeltaE) > 1e-10 ? actDeltaE / predDeltaE : NaN;
    const stepRmsAng = rmsVec(step) * ANGSTROM_PER_BOHR;
    const stepMaxAng = maxVec(step) * ANGSTROM_PER_BOHR;
    const smallStationary = (
      maxVec(trial.gradient) <= gradMaxTol && rmsVec(trial.gradient) <= gradRmsTol
      && stepMaxAng <= dispMaxTol && stepRmsAng <= dispRmsTol
      && Math.abs(actDeltaE) <= energyChangeTol && actRed >= -1e-24
    );
    // Accept on quadratic energy-model agreement (required when descending off higher-order
    // ridges where ||g||^2 temporarily grows), on gradient-merit decrease (covers crossover
    // steps where uphill + downhill energy terms cancel), or on tiny near-stationary steps.
    const energyModelAccepted = Number.isFinite(energyRatio) && energyRatio >= 0.1 && energyRatio <= 3.0;
    const gradMeritAccepted = predRed > 0 && gradRatio >= acceptRatio;
    const crossoverAccepted = !Number.isFinite(energyRatio)
      && Math.abs(actDeltaE) <= Math.max(1e-6, 10 * energyChangeTol)
      && maxVec(trial.gradient) <= maxVec(current.gradient) * 1.05;
    if (!(energyModelAccepted || gradMeritAccepted || crossoverAccepted || smallStationary)) {
      consecutiveRejects += 1;
      trustRadius *= 0.5;
      if (stepsSinceExactHess > 0 && consecutiveRejects >= 2) {
        // Refresh stale Bofill Hessian at the current geometry before shrinking further.
        hessian = await evalHessian(x);
        stepsSinceExactHess = 0;
        consecutiveRejects = 0;
        spectrum = computeSpectrum(x, hessian);
        const refreshed = selectMode(spectrum, tracked.mode);
        if (!refreshed) {
          status = "mode_tracking_lost";
          break;
        }
        tracked = refreshed;
      }
      if (trustRadius < minRadius) {
        status = "trust_exhausted";
        break;
      }
      recordTraj();
      continue;
    }
    consecutiveRejects = 0;

    let trialHess;
    let trialSpec;
    let nextTracked;
    if (stepsSinceExactHess + 1 < hessianRecalc) {
      const gradDiff = new Float64Array(dof);
      for (let i = 0; i < dof; i++) gradDiff[i] = trial.gradient[i] - current.gradient[i];
      const updatedHess = applyBofillHessianUpdate(hessian, step, gradDiff, dof);
      const updatedSpec = computeSpectrum(trialX, updatedHess);
      const updatedTracked = selectMode(updatedSpec, tracked.mode);
      if (
        updatedTracked &&
        updatedTracked.overlap >= 0.7 &&
        updatedSpec.values[updatedTracked.selected] < -curvTol
      ) {
        trialHess = updatedHess;
        trialSpec = updatedSpec;
        nextTracked = updatedTracked;
        stepsSinceExactHess += 1;
      }
    }
    if (!trialHess) {
      trialHess = await evalHessian(trialX);
      trialSpec = computeSpectrum(trialX, trialHess);
      nextTracked = selectMode(trialSpec, tracked.mode);
      stepsSinceExactHess = 0;
    }
    if (!nextTracked) {
      status = "mode_tracking_lost";
      break;
    }

    energyChange = Math.abs(trial.energy - current.energy);
    dispRmsAng = stepRmsAng;
    dispMaxAng = stepMaxAng;
    x = trialX;
    current = trial;
    hessian = trialHess;
    spectrum = trialSpec;
    tracked = nextTracked;
    acceptedSteps += 1;

    const goodQuality = (Number.isFinite(energyRatio) && energyRatio >= 0.75 && energyRatio <= 1.25)
      || (predRed > 0 && gradRatio > 0.75);
    const poorQuality = (Number.isFinite(energyRatio) && (energyRatio < 0.25 || energyRatio > 2.0))
      && !(predRed > 0 && gradRatio >= 0.5);
    if (goodQuality && stepNorm >= 0.8 * trustRadius) trustRadius = Math.min(maxRadius, 2 * trustRadius);
    else if (poorQuality) trustRadius = Math.max(minRadius, 0.5 * trustRadius);
    recordTraj();
  }

  const negCurv = spectrum.values.filter(v => v < -curvTol).length;
  const nearZeroCurv = spectrum.values.filter(v => Math.abs(v) <= curvTol).length;
  let vibrations = null;
  let imaginaryCount = 0;
  let imaginaryModeIndex = -1;
  let imaginaryFreqCm1 = null;
  if (Array.isArray(options.numbers) && options.numbers.length >= 2 && dof === options.numbers.length * 3) {
    const masses = options.numbers.map(z => STANDARD_MASSES[z] ?? Math.max(1, z * 2));
    const invSqrtM = masses.map(m => 1 / Math.sqrt(m));
    const mw = new Float64Array(dof * dof);
    for (let i = 0; i < dof; i++) {
      for (let j = 0; j < dof; j++) {
        mw[i * dof + j] = hessian[i * dof + j] * invSqrtM[Math.floor(i / 3)] * invSqrtM[Math.floor(j / 3)];
      }
    }
    const {rigidCount, activeBasis} = buildActiveSubspaceBasis(x, masses);
    const active = activeBasis.length;
    const red = new Float64Array(active * active);
    const tmp = new Float64Array(dof);
    for (let j = 0; j < active; j++) {
      const bj = activeBasis[j];
      for (let r = 0; r < dof; r++) {
        let s = 0;
        for (let c = 0; c < dof; c++) s += mw[r * dof + c] * bj[c];
        tmp[r] = s;
      }
      for (let i = 0; i <= j; i++) {
        let s = 0;
        for (let r = 0; r < dof; r++) s += activeBasis[i][r] * tmp[r];
        red[i * active + j] = s;
        red[j * active + i] = s;
      }
    }
    const eig = symmetricEigen(red, active);
    const AU_TO_CM1 = 5140.48714376;
    const modes = eig.values.map((ev, idx) => {
      const freq = (ev < 0 ? -1 : 1) * Math.sqrt(Math.abs(ev)) * AU_TO_CM1;
      if (freq < -10.0) {
        imaginaryCount += 1;
        if (imaginaryModeIndex < 0 || freq < imaginaryFreqCm1) {
          imaginaryModeIndex = idx;
          imaginaryFreqCm1 = freq;
        }
      }
      const disp = new Array(dof).fill(0);
      for (let k = 0; k < active; k++) {
        const bk = activeBasis[k];
        const coeff = eig.vectors[idx][k];
        for (let r = 0; r < dof; r++) disp[r] += bk[r] * coeff * invSqrtM[Math.floor(r / 3)];
      }
      let n2 = 0;
      for (let r = 0; r < dof; r++) n2 += disp[r] * disp[r];
      const invN = n2 > 0 ? 1 / Math.sqrt(n2) : 1;
      for (let r = 0; r < dof; r++) disp[r] *= invN;
      return {frequencyCm1: freq, imaginary: freq < 0, irIntensityKmMol: null, displacements: disp};
    });
    const maxForceAtom = maxVec(current.forces);
    vibrations = {
      temperatureK: Number(options.temperatureK) || 298.15,
      stepBohr: lastHessianMethod === "analytic-hvp" ? 0 : stepBohr,
      rigidCount,
      asymmetry: 0,
      hessianMethod: lastHessianMethod,
      ...(hessianFallbackReason ? {hessianFallbackReason} : {}),
      stationary: maxForceAtom <= 5e-3,
      maxForceEhBohr: maxForceAtom,
      forceToleranceEhBohr: 5e-3,
      modeCount: modes.length,
      imaginaryCount,
      thermo: null,
      modes,
    };
  }

  return {
    coordinates: Array.from(x),
    energy: current.energy,
    forces: current.forces,
    iterations: acceptedSteps,
    residual: maxVec(current.gradient),
    evaluationsList,
    vibrations,
    ts: {
      status,
      stationaryVerified,
      negativeCurvatures: negCurv,
      nearZeroCurvatures: nearZeroCurv,
      targetCurvature: tracked ? spectrum.values[tracked.selected] : NaN,
      targetOverlap: tracked ? tracked.overlap : 0,
      gradientRms: rmsVec(current.gradient),
      gradientMax: maxVec(current.gradient),
      trustRadius,
      acceptedSteps,
      attempts,
      hessianCalls,
      hessianMethod: lastHessianMethod,
      ...(hessianFallbackReason ? {hessianFallbackReason} : {}),
      energyGradientCalls: energyGradCalls,
      imaginaryCount,
      imaginaryModeIndex,
      imaginaryFreqCm1,
      failure,
      trajectory,
    },
  };
}

/** Compute harmonic vibrational frequencies via exact analytic HVP Hessian. */
export function runAnalyticVibrations(numbers, coordsBohr, evaluateFn, hvpFn, options = {}) {
  const masses = numbers.map(z => STANDARD_MASSES[z] ?? Math.max(1, z * 2));
  const centerForces = options.centerForces ?? evaluateFn(coordsBohr).forces;
  let maxForceEhBohr = 0;
  for (let i = 0; i < centerForces.length; i++) {
    const a = Math.abs(centerForces[i]);
    if (a > maxForceEhBohr) maxForceEhBohr = a;
  }
  const hvpRes = computeAnalyticHvpHessian(numbers.length, hvpFn, {
    onProgress: options.onProgress,
  });
  return finalizeNumericalVibrations(numbers, coordsBohr, hvpRes, maxForceEhBohr, 0, masses, options);
}

/** Async harmonic vibrational frequencies via exact analytic HVP Hessian. */
export async function runAnalyticVibrationsAsync(numbers, coordsBohr, evaluateFn, hvpFn, options = {}) {
  const masses = numbers.map(z => STANDARD_MASSES[z] ?? Math.max(1, z * 2));
  const centerForces = options.centerForces ?? (await evaluateFn(coordsBohr)).forces;
  let maxForceEhBohr = 0;
  for (let i = 0; i < centerForces.length; i++) {
    const a = Math.abs(centerForces[i]);
    if (a > maxForceEhBohr) maxForceEhBohr = a;
  }
  const hvpRes = await computeAnalyticHvpHessianAsync(numbers.length, hvpFn, {
    onProgress: options.onProgress,
  });
  return finalizeNumericalVibrations(numbers, coordsBohr, hvpRes, maxForceEhBohr, 0, masses, options);
}

/** Compute harmonic vibrational frequencies via symmetry + translational-invariance
 * reduced central-difference Hessian of analytic forces (failing closed to full 6N). */
export function runNumericalVibrations(numbers, coordsBohr, evaluateFn, options = {}) {
  const stepBohr = Number.isFinite(options.stepBohr) && options.stepBohr > 0
    ? options.stepBohr : 0.01; // ~0.0053 A (optimal for float32 MLIP analytic forces)
  const masses = numbers.map(z => STANDARD_MASSES[z] ?? Math.max(1, z * 2));
  const centerForces = options.centerForces ?? evaluateFn(coordsBohr).forces;
  let maxForceEhBohr = 0;
  for (let i = 0; i < centerForces.length; i++) {
    const a = Math.abs(centerForces[i]);
    if (a > maxForceEhBohr) maxForceEhBohr = a;
  }
  const fd = computeSymmetryReducedFdHessian(
    numbers,
    coordsBohr,
    centerForces,
    masses,
    evaluateFn,
    {
      stepBohr,
      allowSymmetry: options.allowSymmetry !== false,
      symmetryAsymmetryGate: options.symmetryAsymmetryGate ?? 1e-4,
      onProgress: options.onProgress,
    },
  );
  return finalizeNumericalVibrations(numbers, coordsBohr, fd, maxForceEhBohr, stepBohr, masses, options);
}

/** Async symmetry-reduced central-difference harmonic vibrational analysis for WebGPU / async evaluators. */
export async function runNumericalVibrationsAsync(numbers, coordsBohr, evaluateFn, options = {}) {
  const stepBohr = Number.isFinite(options.stepBohr) && options.stepBohr > 0
    ? options.stepBohr : 0.01;
  const masses = numbers.map(z => STANDARD_MASSES[z] ?? Math.max(1, z * 2));
  const centerForces = options.centerForces ?? (await evaluateFn(coordsBohr)).forces;
  let maxForceEhBohr = 0;
  for (let i = 0; i < centerForces.length; i++) {
    const a = Math.abs(centerForces[i]);
    if (a > maxForceEhBohr) maxForceEhBohr = a;
  }
  const fd = await computeSymmetryReducedFdHessianAsync(
    numbers,
    coordsBohr,
    centerForces,
    masses,
    evaluateFn,
    {
      stepBohr,
      allowSymmetry: options.allowSymmetry !== false,
      symmetryAsymmetryGate: options.symmetryAsymmetryGate ?? 1e-4,
      onProgress: options.onProgress,
    },
  );
  return finalizeNumericalVibrations(numbers, coordsBohr, fd, maxForceEhBohr, stepBohr, masses, options);
}

export function formatMlipRuntimeError(
  rc,
  {displayName = "MLIP", nAtoms = 0, backend = "", arenaBytes = 0} = {},
) {
  const atomsNote = nAtoms > 0 ? ` for ${nAtoms} atoms` : "";
  const backendNote = backend ? ` on ${backend}` : "";
  const sizeNote = arenaBytes > 0 ? ` (~${(arenaBytes / (1024 * 1024)).toFixed(0)} MiB workspace)` : "";
  if (rc === -4) {
    return (
      `MLIP evaluation failed with runtime code -4 (WASM dynamic workspace out of memory${atomsNote}${backendNote}${sizeNote} in ${displayName}). ` +
      "Large or densely folded molecules can exceed browser WASM memory (2 GiB MT / 4 GiB ST); try connecting the local native engine (generativeqc-serve) or using a WebGPU-enabled desktop browser."
    );
  }
  if (rc === -3) {
    return `MLIP evaluation failed with runtime code -3 (workspace byte-size overflow${atomsNote}${backendNote} in ${displayName}).`;
  }
  if (rc === -10) {
    return `MLIP evaluation failed with runtime code -10 (unsupported atomic number in ${displayName}).`;
  }
  if (rc === -1 || rc === -2) {
    return `MLIP evaluation failed with runtime code ${rc} (invalid runtime input or tensor extent in ${displayName}).`;
  }
  return `MLIP evaluation failed with runtime code ${rc}.`;
}

export function createWasmMlipRuntimeFromModule(manifest, mod, weightsBytes, meta = {}) {
  const threaded = Boolean(meta.threaded);
  const cleanupGlue = typeof meta.cleanupGlue === "function" ? meta.cleanupGlue : () => {};

  const expectedWeights = Number(mod._mlip_weights_bytes());
  if (expectedWeights !== weightsBytes.byteLength) {
    mod.PThread?.terminateAllThreads?.();
    cleanupGlue();
    throw new Error(`MLIP weights byte mismatch: WASM expects ${expectedWeights}, got ${weightsBytes.byteLength}.`);
  }

  function createAndLoadContext() {
    const nextCtx = mod._mlip_create();
    if (!nextCtx) {
      throw new Error("Failed to allocate MLIP WASM context.");
    }
    const wPtr = mod._malloc(weightsBytes.byteLength);
    if (!wPtr) {
      mod._mlip_destroy(nextCtx);
      throw new Error("Failed to allocate WASM heap buffer for MLIP weights.");
    }
    try {
      mod.HEAPU8.set(weightsBytes, wPtr);
      const rc = mod._mlip_load_weights(nextCtx, wPtr, weightsBytes.byteLength);
      if (rc !== 0) {
        mod._mlip_destroy(nextCtx);
        throw new Error(`mlip_load_weights failed with status ${rc}.`);
      }
    } finally {
      mod._free(wPtr);
    }
    return nextCtx;
  }

  let ctx = 0;
  try {
    ctx = createAndLoadContext();
  } catch (err) {
    mod.PThread?.terminateAllThreads?.();
    cleanupGlue();
    throw err;
  }

  let destroyed = false;
  const threadCount = typeof mod._mlip_thread_count === "function"
    ? Math.max(1, Number(mod._mlip_thread_count()))
    : 1;

  function evaluateBohr(numbers, coordsBohr, charge = 0, multiplicity = 1) {
    if (destroyed) throw new Error("MLIP runtime has been destroyed.");
    if (!ctx) {
      ctx = createAndLoadContext();
    }
    const nAtoms = numbers.length;
    const cPtr = mod._malloc(nAtoms * 3 * 8);
    const zPtr = mod._malloc(nAtoms * 4);
    const ePtr = mod._malloc(8);
    const fPtr = mod._malloc(nAtoms * 3 * 8);
    if (!cPtr || !zPtr || !ePtr || !fPtr) {
      if (cPtr) mod._free(cPtr);
      if (zPtr) mod._free(zPtr);
      if (ePtr) mod._free(ePtr);
      if (fPtr) mod._free(fPtr);
      throw new Error("Failed to allocate WASM buffers for MLIP evaluation.");
    }
    try {
      const cBase = cPtr >> 3;
      const zBase = zPtr >> 2;
      for (let i = 0; i < nAtoms; i++) {
        if (!mod._mlip_supports_atomic_number(numbers[i])) {
          throw new Error(`Atomic number Z=${numbers[i]} is not supported by ${manifest.display_name}.`);
        }
        mod.HEAP32[zBase + i] = numbers[i];
        mod.HEAPF64[cBase + i * 3 + 0] = coordsBohr[i * 3 + 0] * ANGSTROM_PER_BOHR;
        mod.HEAPF64[cBase + i * 3 + 1] = coordsBohr[i * 3 + 1] * ANGSTROM_PER_BOHR;
        mod.HEAPF64[cBase + i * 3 + 2] = coordsBohr[i * 3 + 2] * ANGSTROM_PER_BOHR;
      }
      const t0 = performance.now();
      let rc = mod._mlip_eval(ctx, nAtoms, cPtr, zPtr, Number(charge), Number(multiplicity), ePtr, fPtr);
      if (rc === -4) {
        // Older prebuilt WASM bundles allocated the grown dynamic_arena before
        // freeing the old one, transiently doubling peak memory during flexible
        // chain folding. Destroying and recreating the context releases the old
        // arena first so a single-copy allocation can succeed in the same heap.
        mod._mlip_destroy(ctx);
        ctx = 0;
        try {
          ctx = createAndLoadContext();
        } catch {
          throw new Error(formatMlipRuntimeError(-4, {
            displayName: manifest.display_name,
            nAtoms,
            backend: threaded ? "wasm-mt" : "wasm-st",
          }));
        }
        rc = mod._mlip_eval(ctx, nAtoms, cPtr, zPtr, Number(charge), Number(multiplicity), ePtr, fPtr);
      }
      const elapsedMs = performance.now() - t0;
      if (rc !== 0) {
        throw new Error(formatMlipRuntimeError(rc, {
          displayName: manifest.display_name,
          nAtoms,
          backend: threaded ? "wasm-mt" : "wasm-st",
        }));
      }
      const energyEv = mod.HEAPF64[ePtr >> 3];
      const fBase = fPtr >> 3;
      const forces = new Array(nAtoms * 3);
      for (let i = 0; i < nAtoms * 3; i++) {
        forces[i] = mod.HEAPF64[fBase + i] * FORCE_EV_ANG_TO_HARTREE_BOHR;
      }
      return {
        energy: energyEv * HARTREE_PER_EV,
        energyEv,
        forces,
        elapsedMs,
      };
    } finally {
      mod._free(cPtr);
      mod._free(zPtr);
      mod._free(ePtr);
      mod._free(fPtr);
    }
  }

  return {
    manifest,
    backend: threaded ? "wasm-mt" : "wasm-st",
    threads: threadCount,
    adapterLabel: "",
    isAsync: false,
    cacheHit: Boolean(meta.cacheHit),
    sourceUrl: meta.sourceUrl,
    evaluate: evaluateBohr,
    optimize(numbers, coordsBohr, charge, multiplicity, opts = {}) {
      const evalFn = pos => evaluateBohr(numbers, pos, charge, multiplicity);
      if (opts.optimizer === "lbfgs") {
        return runLbfgsOptimization(coordsBohr, evalFn, opts);
      }
      return runInternalCoordRfoOptimization(numbers, coordsBohr, evalFn, {
        ...opts,
        fallbackOptimizer: runLbfgsOptimization,
      });
    },
    optimizeTs(numbers, coordsBohr, charge, multiplicity, opts = {}) {
      return runSaddleOptimization(
        coordsBohr,
        pos => evaluateBohr(numbers, pos, charge, multiplicity),
        {...opts, numbers, projectRigidMotions: true},
      );
    },
    vibrations(numbers, coordsBohr, charge, multiplicity, opts = {}) {
      return runNumericalVibrations(
        numbers,
        coordsBohr,
        pos => evaluateBohr(numbers, pos, charge, multiplicity),
        opts,
      );
    },
    destroy() {
      if (!destroyed) {
        destroyed = true;
        if (ctx) {
          mod._mlip_destroy(ctx);
          ctx = 0;
        }
        mod.PThread?.terminateAllThreads?.();
        cleanupGlue();
      }
    },
  };
}

async function instantiateWasmMlipRuntime(manifest, wasmBytes, glueSource, weightsBytes, meta = {}) {
  const threaded = Boolean(meta.threaded);
  // Emscripten >=5 ES6 pthread builds spawn sub-workers with
  // `new URL("<stem>.mjs", import.meta.url)`, which fails when the glue is
  // loaded from a Blob URL (browser) or a temp filename (Node). Rewriting it
  // to `new URL(import.meta.url)` preserves self-spawning in both environments.
  const effectiveGlueSource = threaded
    ? String(glueSource).replace(
        /new URL\((["'])[^"']+\.mjs\1\s*,\s*import\.meta\.url\)/g,
        "new URL(import.meta.url)",
      )
    : glueSource;
  let glueUrl;
  let revokeUrl = false;
  let tempGluePath = null;
  const isNode = typeof process !== "undefined" && Boolean(process.versions?.node);
  if (!isNode && typeof Blob === "function" && typeof URL.createObjectURL === "function") {
    glueUrl = URL.createObjectURL(new Blob([effectiveGlueSource], {type: "text/javascript"}));
    revokeUrl = true;
  } else if (isNode) {
    // Emscripten's Node branch calls createRequire(import.meta.url), which requires a file:// URL.
    const {writeFile} = await import("node:fs/promises");
    const {tmpdir} = await import("node:os");
    const {join} = await import("node:path");
    const {pathToFileURL} = await import("node:url");
    const suffix = threaded ? "-mt" : "";
    tempGluePath = join(
      tmpdir(),
      `gqc-mlip-${manifest.model_id}${suffix}-${Date.now()}-${Math.random().toString(36).slice(2)}.mjs`,
    );
    await writeFile(tempGluePath, effectiveGlueSource, "utf8");
    glueUrl = pathToFileURL(tempGluePath).href;
  } else {
    const b64 = btoa(unescape(encodeURIComponent(effectiveGlueSource)));
    glueUrl = `data:text/javascript;base64,${b64}`;
  }

  const cleanupGlue = () => {
    if (revokeUrl && glueUrl) {
      URL.revokeObjectURL(glueUrl);
      revokeUrl = false;
    }
    if (tempGluePath) {
      const target = tempGluePath;
      tempGluePath = null;
      import("node:fs/promises").then(({unlink}) => unlink(target).catch(() => {})).catch(() => {});
    }
  };

  let mod;
  try {
    const compiled = await WebAssembly.compile(wasmBytes);
    const {default: createModule} = await import(/* @vite-ignore */ glueUrl);
    const moduleConfig = {
      instantiateWasm(imports, receiveInstance) {
        const instance = new WebAssembly.Instance(compiled, imports);
        receiveInstance(instance, compiled);
        return instance.exports;
      },
    };
    if (threaded) {
      // Emscripten pthread sub-workers import mainScriptUrlOrBlob; keep the URL alive until destroy().
      moduleConfig.mainScriptUrlOrBlob = glueUrl;
    }
    mod = await createModule(moduleConfig);
  } catch (err) {
    cleanupGlue();
    throw err;
  } finally {
    // Single-threaded modules never spawn sub-workers, so release temp glue immediately.
    if (!threaded) cleanupGlue();
  }

  return createWasmMlipRuntimeFromModule(manifest, mod, weightsBytes, {
    ...meta,
    threaded,
    cleanupGlue,
  });
}

/** Wrap a compiled Emscripten MLIP HVP module (``mlip_hvp_*`` C ABI) sharing ``weightsBytes``. */
export function createWasmMlipHvpRuntimeFromModule(manifest, mod, weightsBytes, meta = {}) {
  const threaded = Boolean(meta.threaded);
  const cleanupGlue = typeof meta.cleanupGlue === "function" ? meta.cleanupGlue : () => {};

  const expectedWeights = Number(mod._mlip_hvp_weights_bytes());
  if (expectedWeights !== weightsBytes.byteLength) {
    mod.PThread?.terminateAllThreads?.();
    cleanupGlue();
    throw new Error(
      `MLIP HVP weights byte mismatch: WASM expects ${expectedWeights}, got ${weightsBytes.byteLength}.`,
    );
  }

  function createAndLoadContext() {
    const nextCtx = mod._mlip_hvp_create();
    if (!nextCtx) {
      throw new Error("Failed to allocate MLIP HVP WASM context.");
    }
    const wPtr = mod._malloc(weightsBytes.byteLength);
    if (!wPtr) {
      mod._mlip_hvp_destroy(nextCtx);
      throw new Error("Failed to allocate WASM heap buffer for MLIP HVP weights.");
    }
    try {
      mod.HEAPU8.set(weightsBytes, wPtr);
      const rc = mod._mlip_hvp_load_weights(nextCtx, wPtr, weightsBytes.byteLength);
      if (rc !== 0) {
        mod._mlip_hvp_destroy(nextCtx);
        throw new Error(`mlip_hvp_load_weights failed with status ${rc}.`);
      }
    } finally {
      mod._free(wPtr);
    }
    return nextCtx;
  }

  let ctx = 0;
  try {
    ctx = createAndLoadContext();
  } catch (err) {
    mod.PThread?.terminateAllThreads?.();
    cleanupGlue();
    throw err;
  }

  let destroyed = false;
  const threadCount = typeof mod._mlip_hvp_thread_count === "function"
    ? Math.max(1, Number(mod._mlip_hvp_thread_count()))
    : 1;

  function evaluateHvpBohr(numbers, coordsBohr, tangentUnit, charge = 0, multiplicity = 1) {
    if (destroyed) throw new Error("MLIP HVP runtime has been destroyed.");
    if (!ctx) ctx = createAndLoadContext();
    const nAtoms = numbers.length;
    const dof = nAtoms * 3;
    const cPtr = mod._malloc(dof * 8);
    const vPtr = mod._malloc(dof * 8);
    const zPtr = mod._malloc(nAtoms * 4);
    const hPtr = mod._malloc(dof * 8);
    if (!cPtr || !vPtr || !zPtr || !hPtr) {
      if (cPtr) mod._free(cPtr);
      if (vPtr) mod._free(vPtr);
      if (zPtr) mod._free(zPtr);
      if (hPtr) mod._free(hPtr);
      throw new Error("Failed to allocate WASM buffers for MLIP HVP evaluation.");
    }
    try {
      const cBase = cPtr >> 3;
      const vBase = vPtr >> 3;
      const zBase = zPtr >> 2;
      for (let i = 0; i < nAtoms; i++) {
        if (!mod._mlip_hvp_supports_atomic_number(numbers[i])) {
          throw new Error(`Atomic number Z=${numbers[i]} is not supported by ${manifest.display_name}.`);
        }
        mod.HEAP32[zBase + i] = numbers[i];
        mod.HEAPF64[cBase + i * 3 + 0] = coordsBohr[i * 3 + 0] * ANGSTROM_PER_BOHR;
        mod.HEAPF64[cBase + i * 3 + 1] = coordsBohr[i * 3 + 1] * ANGSTROM_PER_BOHR;
        mod.HEAPF64[cBase + i * 3 + 2] = coordsBohr[i * 3 + 2] * ANGSTROM_PER_BOHR;
        mod.HEAPF64[vBase + i * 3 + 0] = tangentUnit[i * 3 + 0];
        mod.HEAPF64[vBase + i * 3 + 1] = tangentUnit[i * 3 + 1];
        mod.HEAPF64[vBase + i * 3 + 2] = tangentUnit[i * 3 + 2];
      }
      let rc = mod._mlip_hvp_eval(ctx, nAtoms, cPtr, zPtr, Number(charge), Number(multiplicity), vPtr, hPtr);
      if (rc === -4) {
        mod._mlip_hvp_destroy(ctx);
        ctx = 0;
        try {
          ctx = createAndLoadContext();
        } catch {
          throw new Error(formatMlipRuntimeError(-4, {
            displayName: manifest.display_name,
            nAtoms,
            backend: threaded ? "wasm-mt" : "wasm-st",
          }));
        }
        rc = mod._mlip_hvp_eval(ctx, nAtoms, cPtr, zPtr, Number(charge), Number(multiplicity), vPtr, hPtr);
      }
      if (rc !== 0) {
        throw new Error(formatMlipRuntimeError(rc, {
          displayName: manifest.display_name,
          nAtoms,
          backend: threaded ? "wasm-mt" : "wasm-st",
        }));
      }
      const hBase = hPtr >> 3;
      const out = new Float64Array(dof);
      for (let i = 0; i < dof; i++) {
        const val = mod.HEAPF64[hBase + i] * HESSIAN_EV_ANG2_TO_HARTREE_BOHR2;
        if (!Number.isFinite(val)) throw new Error("WASM MLIP HVP produced non-finite value.");
        out[i] = val;
      }
      return out;
    } finally {
      mod._free(cPtr);
      mod._free(vPtr);
      mod._free(zPtr);
      mod._free(hPtr);
    }
  }

  return {
    manifest,
    backend: threaded ? "wasm-mt" : "wasm-st",
    threads: threadCount,
    isAsync: false,
    evaluateHvp: evaluateHvpBohr,
    destroy() {
      if (!destroyed) {
        destroyed = true;
        if (ctx) {
          mod._mlip_hvp_destroy(ctx);
          ctx = 0;
        }
        mod.PThread?.terminateAllThreads?.();
        cleanupGlue();
      }
    },
  };
}

async function instantiateWasmMlipHvpRuntime(manifest, wasmBytes, glueSource, weightsBytes, meta = {}) {
  const threaded = Boolean(meta.threaded);
  const effectiveGlueSource = threaded
    ? String(glueSource).replace(
        /new URL\((["'])[^"']+\.mjs\1\s*,\s*import\.meta\.url\)/g,
        "new URL(import.meta.url)",
      )
    : glueSource;
  let glueUrl;
  let revokeUrl = false;
  let tempGluePath = null;
  const isNode = typeof process !== "undefined" && Boolean(process.versions?.node);
  if (!isNode && typeof Blob === "function" && typeof URL.createObjectURL === "function") {
    glueUrl = URL.createObjectURL(new Blob([effectiveGlueSource], {type: "text/javascript"}));
    revokeUrl = true;
  } else if (isNode) {
    const {writeFile} = await import("node:fs/promises");
    const {tmpdir} = await import("node:os");
    const {join} = await import("node:path");
    const {pathToFileURL} = await import("node:url");
    const suffix = threaded ? "-hvp-mt" : "-hvp";
    tempGluePath = join(
      tmpdir(),
      `gqc-mlip-${manifest.model_id}${suffix}-${Date.now()}-${Math.random().toString(36).slice(2)}.mjs`,
    );
    await writeFile(tempGluePath, effectiveGlueSource, "utf8");
    glueUrl = pathToFileURL(tempGluePath).href;
  } else {
    const b64 = btoa(unescape(encodeURIComponent(effectiveGlueSource)));
    glueUrl = `data:text/javascript;base64,${b64}`;
  }

  const cleanupGlue = () => {
    if (revokeUrl && glueUrl) {
      URL.revokeObjectURL(glueUrl);
      revokeUrl = false;
    }
    if (tempGluePath) {
      const target = tempGluePath;
      tempGluePath = null;
      import("node:fs/promises").then(({unlink}) => unlink(target).catch(() => {})).catch(() => {});
    }
  };

  let mod;
  try {
    const compiled = await WebAssembly.compile(wasmBytes);
    const {default: createModule} = await import(/* @vite-ignore */ glueUrl);
    const moduleConfig = {
      instantiateWasm(imports, receiveInstance) {
        const instance = new WebAssembly.Instance(compiled, imports);
        receiveInstance(instance, compiled);
        return instance.exports;
      },
    };
    if (threaded) {
      moduleConfig.mainScriptUrlOrBlob = glueUrl;
    }
    mod = await createModule(moduleConfig);
  } catch (err) {
    cleanupGlue();
    throw err;
  } finally {
    if (!threaded) cleanupGlue();
  }

  return createWasmMlipHvpRuntimeFromModule(manifest, mod, weightsBytes, {
    ...meta,
    threaded,
    cleanupGlue,
  });
}

function createLazyBundleHvpController(
  bundle,
  options = {},
  deviceHandleProvider = null,
  onFallback = null,
) {
  const createGpuHvp = options._createWebGpuHvpRuntime ?? createWebGpuMlipHvpRuntime;
  const createWasmHvp = options._createWasmHvpRuntime ?? instantiateWasmMlipHvpRuntime;
  const hasHvpWasm = Boolean(bundle?.hvpWasmBytes && bundle?.hvpGlueSource);
  const hasHvpWasmMt = Boolean(bundle?.hvpWasmMtBytes && bundle?.hvpGlueMtSource);
  const hasHvpWebGpu = Boolean(bundle?.hvpWebgpuPlan && bundle?.hvpWebgpuWgsl);
  const hasAny = hasHvpWasm || hasHvpWasmMt || hasHvpWebGpu;

  let gpuHvpPromise = null;
  let gpuHvpRt = null;
  let gpuHvpDisabled = false;
  let mtHvpPromise = null;
  let mtHvpRt = null;
  let mtHvpDisabled = false;
  let stHvpPromise = null;
  let stHvpRt = null;
  let activeBackend = "";
  let destroyed = false;

  const getGpuHvp = async () => {
    if (destroyed || !hasHvpWebGpu || gpuHvpDisabled) return null;
    const allowWebGpu =
      options.forceBackend === "webgpu" ||
      (options.forceBackend == null && options.preferWebGpu !== false);
    if (!allowWebGpu) return null;
    if (gpuHvpRt) return gpuHvpRt;
    if (!gpuHvpPromise) {
      gpuHvpPromise = (async () => {
        try {
          const sharedHandle = typeof deviceHandleProvider === "function" ? deviceHandleProvider() : null;
          gpuHvpRt = await createGpuHvp(bundle, {
            ...options,
            ...(sharedHandle ? {deviceHandle: sharedHandle} : {}),
          });
          return gpuHvpRt;
        } catch {
          return null;
        }
      })();
    }
    return gpuHvpPromise;
  };

  const getMtHvp = async () => {
    if (destroyed || !hasHvpWasmMt || mtHvpDisabled) return null;
    const allowMt =
      options.forceBackend === "wasm-mt" ||
      (options.forceBackend == null && (options.preferThreads ?? canUseMlipWasmMt()));
    if (!allowMt) return null;
    if (mtHvpRt) return mtHvpRt;
    if (!mtHvpPromise) {
      mtHvpPromise = (async () => {
        try {
          mtHvpRt = await createWasmHvp(
            bundle.manifest,
            bundle.hvpWasmMtBytes,
            bundle.hvpGlueMtSource,
            bundle.weightsBytes,
            {threaded: true},
          );
          return mtHvpRt;
        } catch {
          mtHvpDisabled = true;
          return null;
        }
      })();
    }
    return mtHvpPromise;
  };

  const getStHvp = async () => {
    if (destroyed || !hasHvpWasm) return null;
    if (options.forceBackend === "webgpu" || options.forceBackend === "wasm-mt") return null;
    if (stHvpRt) return stHvpRt;
    if (!stHvpPromise) {
      stHvpPromise = (async () => {
        stHvpRt = await createWasmHvp(
          bundle.manifest,
          bundle.hvpWasmBytes,
          bundle.hvpGlueSource,
          bundle.weightsBytes,
          {threaded: false},
        );
        return stHvpRt;
      })();
    }
    return stHvpPromise;
  };

  async function evaluateHvp(numbers, coordsBohr, tangentUnit, charge = 0, multiplicity = 1) {
    if (!hasAny) throw new Error("MLIP bundle does not include analytic HVP artifacts.");
    // Tier 1: WebGPU HVP (releases VRAM arena immediately if device limit / OOM is hit).
    const gpuRt = await getGpuHvp();
    if (gpuRt) {
      try {
        const res = await gpuRt.evaluateHvp(numbers, coordsBohr, tangentUnit, charge, multiplicity);
        activeBackend = "webgpu";
        return res;
      } catch (err) {
        if (options.forceBackend === "webgpu" || !isMlipMemoryOrDeviceError(err)) throw err;
        gpuRt.releaseWorkArena?.();
        gpuHvpDisabled = true;
        onFallback?.({
          stage: "hvp",
          from: "webgpu",
          to: hasHvpWasmMt && (options.preferThreads ?? canUseMlipWasmMt()) ? "wasm-mt" : "wasm-st",
          reason: err?.message || String(err),
        });
      }
    }
    // Tier 2: 2 GiB WASM-MT HVP (destroys 2 GiB SharedArrayBuffer heap immediately on OOM
    // so Tier 3 4 GiB WASM-ST HVP has clean headroom).
    const mtRt = await getMtHvp();
    if (mtRt) {
      try {
        const res = mtRt.evaluateHvp(numbers, coordsBohr, tangentUnit, charge, multiplicity);
        activeBackend = "wasm-mt";
        return res;
      } catch (err) {
        if (options.forceBackend === "wasm-mt" || !isMlipMemoryOrDeviceError(err)) throw err;
        mtRt.destroy?.();
        mtHvpRt = null;
        mtHvpPromise = null;
        mtHvpDisabled = true;
        onFallback?.({
          stage: "hvp",
          from: "wasm-mt",
          to: "wasm-st",
          reason: err?.message || String(err),
        });
      }
    }
    // Tier 3: 4 GiB WASM-ST HVP (destroys heap cleanly on OOM before falling back to Central-FD).
    const stRt = await getStHvp();
    if (!stRt) throw new Error("Analytic HVP runtime unavailable.");
    try {
      const res = stRt.evaluateHvp(numbers, coordsBohr, tangentUnit, charge, multiplicity);
      activeBackend = "wasm-st";
      return res;
    } catch (err) {
      if (isMlipMemoryOrDeviceError(err)) {
        stRt.destroy?.();
        stHvpRt = null;
        stHvpPromise = null;
      }
      throw err;
    }
  }

  return {
    hasAnalyticHessian: hasAny,
    getActiveBackend: () => activeBackend,
    releaseGpuArena() {
      gpuHvpRt?.releaseWorkArena?.();
    },
    evaluateHvp,
    destroy() {
      destroyed = true;
      gpuHvpRt?.destroy?.();
      mtHvpRt?.destroy?.();
      stHvpRt?.destroy?.();
      gpuHvpRt = null;
      mtHvpRt = null;
      stHvpRt = null;
    },
  };
}

/** Instantiate a verified MLIP bundle with automatic fail-closed multi-tier priority:
 *  E+F:     WebGPU WGSL -> WASM-MT (2 GiB pthreads) -> WASM-ST (4 GiB SIMD128)
 *  Hessian: Analytic HVP (WebGPU -> WASM-MT -> WASM-ST) -> Central-FD (WebGPU -> WASM-MT -> WASM-ST). */
export async function instantiateMlipRuntime(bundle, options = {}) {
  const forceBackend = options.forceBackend ?? null;
  const createGpuRt = options._createWebGpuRuntime ?? createWebGpuMlipRuntime;
  const createWasmRt = options._createWasmRuntime ?? instantiateWasmMlipRuntime;
  const allowWebGpu =
    forceBackend === "webgpu" ||
    (forceBackend === null && options.preferWebGpu !== false);

  const fallbackHistory = [];
  const recordFallback = evt => {
    if (!evt) return;
    const prev = fallbackHistory[fallbackHistory.length - 1];
    if (prev && prev.stage === evt.stage && prev.from === evt.from && prev.to === evt.to) return;
    fallbackHistory.push(evt);
    options.onFallback?.(evt);
  };

  if (allowWebGpu && bundle.webgpuPlan && bundle.webgpuWgsl) {
    try {
      const gpuRt = await createGpuRt(bundle, options);
      if (gpuRt) {
        let cpuFallbackPromise = null;
        let cpuFallbackRt = null;
        let gpuEvalLatchedOff = false;
        let activeBackend = "webgpu";
        let activeThreads = 0;

        const hvpCtrl = createLazyBundleHvpController(
          bundle,
          options,
          () => gpuRt.getDeviceHandle?.() ?? null,
          recordFallback,
        );
        const getCpuFallback = async () => {
          if (cpuFallbackRt) return cpuFallbackRt;
          if (!cpuFallbackPromise) {
            cpuFallbackPromise = instantiateMlipRuntime(bundle, {
              ...options,
              preferWebGpu: false,
              forceBackend: null,
              onFallback: recordFallback,
            }).then(rt => {
              cpuFallbackRt = rt;
              return rt;
            });
          }
          return cpuFallbackPromise;
        };
        const evalWithFallback = async (numbers, pos, charge, multiplicity) => {
          if (!gpuEvalLatchedOff) {
            try {
              const res = await gpuRt.evaluate(numbers, pos, charge, multiplicity);
              activeBackend = "webgpu";
              activeThreads = 0;
              return res;
            } catch (err) {
              if (forceBackend === "webgpu" || !isMlipMemoryOrDeviceError(err)) throw err;
              // Free VRAM work_arena immediately before allocating CPU WASM heap.
              gpuRt.releaseWorkArena?.();
              const msg = String(err?.message ?? err);
              if (/device (?:was )?lost/i.test(msg)) gpuEvalLatchedOff = true;
              const fb = await getCpuFallback();
              const fbTel = fb.getRuntimeTelemetry?.();
              const targetBackend = fbTel?.backend || fb.backend || "wasm-st";
              recordFallback({stage: "eval", from: "webgpu", to: targetBackend, reason: msg});
              const out = await fb.evaluate(numbers, pos, charge, multiplicity);
              const postTel = fb.getRuntimeTelemetry?.();
              activeBackend = postTel?.backend || fb.backend || targetBackend;
              activeThreads = postTel?.threads ?? fb.threads ?? 1;
              return out;
            }
          }
          const fb = await getCpuFallback();
          const out = await fb.evaluate(numbers, pos, charge, multiplicity);
          const postTel = fb.getRuntimeTelemetry?.();
          activeBackend = postTel?.backend || fb.backend || "wasm-st";
          activeThreads = postTel?.threads ?? fb.threads ?? 1;
          return out;
        };
        const evalHvpWithVramGuard = async (numbers, pos, tangent, charge, multiplicity) => {
          // Release E+F GPU work_arena before running HVP so VRAM does not hold both
          // E+F and HVP arenas simultaneously on memory-constrained GPUs.
          gpuRt.releaseWorkArena?.();
          return hvpCtrl.evaluateHvp(numbers, pos, tangent, charge, multiplicity);
        };
        const getRuntimeTelemetry = () => {
          const fbTel = cpuFallbackRt?.getRuntimeTelemetry?.();
          return {
            backend: activeBackend,
            threads: activeThreads,
            hvpBackend: hvpCtrl.getActiveBackend() || fbTel?.hvpBackend || "",
            lastArenaBytes: gpuRt.getLastArenaBytes?.() ?? 0,
            fallbackHistory: fallbackHistory.slice(),
            fallbackReason: fallbackHistory.length
              ? fallbackHistory.map(f => `${f.stage}: ${f.from} -> ${f.to} (${f.reason})`).join("; ")
              : "",
          };
        };
        return {
          ...gpuRt,
          threads: 0,
          hasAnalyticHessian: hvpCtrl.hasAnalyticHessian,
          getRuntimeTelemetry,
          evaluate: evalWithFallback,
          ...(hvpCtrl.hasAnalyticHessian ? {evaluateHvp: evalHvpWithVramGuard} : {}),
          optimize(numbers, coordsBohr, charge, multiplicity, opts = {}) {
            const evalFn = pos => evalWithFallback(numbers, pos, charge, multiplicity);
            if (opts.optimizer === "lbfgs") {
              return runLbfgsOptimizationAsync(coordsBohr, evalFn, opts);
            }
            return runInternalCoordRfoOptimizationAsync(numbers, coordsBohr, evalFn, {
              ...opts,
              fallbackOptimizer: runLbfgsOptimizationAsync,
            });
          },
          async optimizeTs(numbers, coordsBohr, charge, multiplicity, opts = {}) {
            const useAnalytic =
              hvpCtrl.hasAnalyticHessian &&
              (opts.allowAnalyticHessian === true ||
                opts.requireAnalyticHessian === true ||
                (opts.allowAnalyticHessian !== false &&
                  shouldUseAnalyticHvpByDefault({
                    backend: activeBackend,
                    isMobile: Boolean(gpuRt.isMobile),
                    hasAnalyticHessian: hvpCtrl.hasAnalyticHessian,
                  })));
            try {
              return await runSaddleOptimizationAsync(
                coordsBohr,
                pos => evalWithFallback(numbers, pos, charge, multiplicity),
                {
                  ...opts,
                  numbers,
                  projectRigidMotions: true,
                  ...(useAnalytic
                    ? {
                        hessianMethod: "analytic-hvp",
                        hessianFn: pos =>
                          computeAnalyticHvpHessianAsync(
                            numbers.length,
                            tangent => evalHvpWithVramGuard(numbers, pos, tangent, charge, multiplicity),
                            {onProgress: opts.onHessianProgress},
                          ),
                        onHessianFallback: reason => {
                          hvpCtrl.releaseGpuArena();
                          recordFallback({
                            stage: "hessian",
                            from: "analytic-hvp",
                            to: "central-fd",
                            reason,
                          });
                        },
                      }
                    : {}),
                },
              );
            } finally {
              hvpCtrl.releaseGpuArena();
            }
          },
          async vibrations(numbers, coordsBohr, charge, multiplicity, opts = {}) {
            const evalFn = pos => evalWithFallback(numbers, pos, charge, multiplicity);
            const useAnalytic =
              hvpCtrl.hasAnalyticHessian &&
              (opts.allowAnalyticHessian === true ||
                opts.requireAnalyticHessian === true ||
                (opts.allowAnalyticHessian !== false &&
                  shouldUseAnalyticHvpByDefault({
                    backend: activeBackend,
                    isMobile: Boolean(gpuRt.isMobile),
                    hasAnalyticHessian: hvpCtrl.hasAnalyticHessian,
                  })));
            if (useAnalytic) {
              try {
                return await runAnalyticVibrationsAsync(
                  numbers,
                  coordsBohr,
                  evalFn,
                  tangent => evalHvpWithVramGuard(numbers, coordsBohr, tangent, charge, multiplicity),
                  opts,
                );
              } catch (err) {
                if (opts.requireAnalyticHessian) throw err;
                hvpCtrl.releaseGpuArena();
                recordFallback({
                  stage: "hessian",
                  from: "analytic-hvp",
                  to: "central-fd",
                  reason: err?.message || String(err),
                });
              } finally {
                hvpCtrl.releaseGpuArena();
              }
            }
            return runNumericalVibrationsAsync(numbers, coordsBohr, evalFn, opts);
          },
          destroy() {
            hvpCtrl.destroy();
            gpuRt.destroy();
            cpuFallbackRt?.destroy?.();
          },
        };
      }
      if (forceBackend === "webgpu") {
        throw new Error("WebGPU MLIP runtime unavailable (no hardware WebGPU adapter).");
      }
    } catch (err) {
      if (forceBackend === "webgpu") throw err;
      recordFallback({
        stage: "init",
        from: "webgpu",
        to: "wasm",
        reason: err?.message || String(err),
      });
    }
  } else if (forceBackend === "webgpu") {
    throw new Error("MLIP bundle does not include WebGPU WGSL artifacts.");
  }

  // Build WASM runtime with automatic 2 GiB WASM-MT -> 4 GiB WASM-ST OOM failover.
  const instantiateSt = () =>
    createWasmRt(
      bundle.manifest,
      bundle.wasmBytes,
      bundle.glueSource,
      bundle.weightsBytes,
      {threaded: false, cacheHit: bundle.cacheHit, sourceUrl: bundle.sourceUrl},
    );

  let activeWasmRt = null;
  let isMtActive = false;
  let stFallbackPromise = null;

  const allowMt =
    forceBackend === "wasm-mt" ||
    (forceBackend === null && (options.preferThreads ?? canUseMlipWasmMt()));
  if (allowMt && bundle.wasmMtBytes && bundle.glueMtSource) {
    try {
      activeWasmRt = await createWasmRt(
        bundle.manifest,
        bundle.wasmMtBytes,
        bundle.glueMtSource,
        bundle.weightsBytes,
        {threaded: true, cacheHit: bundle.cacheHit, sourceUrl: bundle.sourceUrl},
      );
      isMtActive = true;
    } catch (err) {
      if (forceBackend === "wasm-mt") throw err;
      recordFallback({
        stage: "init",
        from: "wasm-mt",
        to: "wasm-st",
        reason: err?.message || String(err),
      });
    }
  } else if (forceBackend === "wasm-mt") {
    throw new Error("MLIP bundle does not include WASM-MT artifacts.");
  }

  if (!activeWasmRt) {
    activeWasmRt = await instantiateSt();
    isMtActive = false;
  }

  const failoverMtToSt = async reason => {
    if (!isMtActive) return activeWasmRt;
    if (!stFallbackPromise) {
      stFallbackPromise = (async () => {
        // Destroy the 2 GiB SharedArrayBuffer MT instance first so the browser
        // reclaims its heap before allocating the 4 GiB WASM-ST instance.
        const oldRt = activeWasmRt;
        activeWasmRt = null;
        isMtActive = false;
        oldRt?.destroy?.();
        const stRt = await instantiateSt();
        activeWasmRt = stRt;
        recordFallback({stage: "eval", from: "wasm-mt", to: "wasm-st", reason});
        return stRt;
      })();
    }
    return stFallbackPromise;
  };

  const evaluateWasmWithFailover = async (numbers, coordsBohr, charge = 0, multiplicity = 1) => {
    if (!activeWasmRt && stFallbackPromise) await stFallbackPromise;
    if (!activeWasmRt) throw new Error("MLIP WASM runtime has been destroyed.");
    try {
      return activeWasmRt.evaluate(numbers, coordsBohr, charge, multiplicity);
    } catch (err) {
      if (isMtActive && forceBackend !== "wasm-mt" && isMlipMemoryOrDeviceError(err)) {
        const stRt = await failoverMtToSt(err?.message || String(err));
        return stRt.evaluate(numbers, coordsBohr, charge, multiplicity);
      }
      throw err;
    }
  };

  const hvpCtrl = createLazyBundleHvpController(
    bundle,
    {...options, preferWebGpu: false},
    null,
    recordFallback,
  );
  const getRuntimeTelemetry = () => ({
    backend: activeWasmRt?.backend ?? (isMtActive ? "wasm-mt" : "wasm-st"),
    threads: activeWasmRt?.threads ?? (isMtActive ? 4 : 1),
    hvpBackend: hvpCtrl.getActiveBackend(),
    lastArenaBytes: 0,
    fallbackHistory: fallbackHistory.slice(),
    fallbackReason: fallbackHistory.length
      ? fallbackHistory.map(f => `${f.stage}: ${f.from} -> ${f.to} (${f.reason})`).join("; ")
      : "",
  });

  // Preserve synchronous fast path when already on WASM-ST without HVP, while using
  // async failover wrappers whenever MT -> ST failover or analytic HVP is possible.
  const needsAsyncWrapper = isMtActive || hvpCtrl.hasAnalyticHessian;
  if (!needsAsyncWrapper) {
    return {
      ...activeWasmRt,
      hasAnalyticHessian: false,
      getRuntimeTelemetry,
      destroy() {
        hvpCtrl.destroy();
        activeWasmRt?.destroy?.();
        activeWasmRt = null;
      },
    };
  }

  return {
    manifest: activeWasmRt.manifest,
    get backend() {
      return activeWasmRt?.backend ?? (isMtActive ? "wasm-mt" : "wasm-st");
    },
    get threads() {
      return activeWasmRt?.threads ?? 1;
    },
    adapterLabel: "",
    isAsync: true,
    cacheHit: Boolean(bundle.cacheHit),
    sourceUrl: bundle.sourceUrl,
    hasAnalyticHessian: hvpCtrl.hasAnalyticHessian,
    getRuntimeTelemetry,
    evaluate: evaluateWasmWithFailover,
    ...(hvpCtrl.hasAnalyticHessian ? {evaluateHvp: hvpCtrl.evaluateHvp} : {}),
    optimize(numbers, coordsBohr, charge, multiplicity, opts = {}) {
      const evalFn = pos => evaluateWasmWithFailover(numbers, pos, charge, multiplicity);
      if (opts.optimizer === "lbfgs") {
        return runLbfgsOptimizationAsync(coordsBohr, evalFn, opts);
      }
      return runInternalCoordRfoOptimizationAsync(numbers, coordsBohr, evalFn, {
        ...opts,
        fallbackOptimizer: runLbfgsOptimizationAsync,
      });
    },
    async optimizeTs(numbers, coordsBohr, charge, multiplicity, opts = {}) {
      // On CPU WASM, 6*(N-1) central-FD is faster and uses 3x-4x less RAM than 3*(N-1)
      // analytic HVP; still honor explicit allowAnalyticHessian: true / requireAnalyticHessian.
      const useAnalytic =
        hvpCtrl.hasAnalyticHessian &&
        (opts.allowAnalyticHessian === true ||
          opts.requireAnalyticHessian === true ||
          (opts.allowAnalyticHessian !== false &&
            shouldUseAnalyticHvpByDefault({
              backend: activeWasmRt?.backend ?? "wasm-st",
              isMobile: false,
              hasAnalyticHessian: hvpCtrl.hasAnalyticHessian,
            })));
      return runSaddleOptimizationAsync(
        coordsBohr,
        pos => evaluateWasmWithFailover(numbers, pos, charge, multiplicity),
        {
          ...opts,
          numbers,
          projectRigidMotions: true,
          ...(useAnalytic
            ? {
                hessianMethod: "analytic-hvp",
                hessianFn: pos =>
                  computeAnalyticHvpHessianAsync(
                    numbers.length,
                    tangent => hvpCtrl.evaluateHvp(numbers, pos, tangent, charge, multiplicity),
                    {onProgress: opts.onHessianProgress},
                  ),
                onHessianFallback: reason =>
                  recordFallback({
                    stage: "hessian",
                    from: "analytic-hvp",
                    to: "central-fd",
                    reason,
                  }),
              }
            : {}),
        },
      );
    },
    async vibrations(numbers, coordsBohr, charge, multiplicity, opts = {}) {
      const evalFn = pos => evaluateWasmWithFailover(numbers, pos, charge, multiplicity);
      const useAnalytic =
        hvpCtrl.hasAnalyticHessian &&
        (opts.allowAnalyticHessian === true ||
          opts.requireAnalyticHessian === true ||
          (opts.allowAnalyticHessian !== false &&
            shouldUseAnalyticHvpByDefault({
              backend: activeWasmRt?.backend ?? "wasm-st",
              isMobile: false,
              hasAnalyticHessian: hvpCtrl.hasAnalyticHessian,
            })));
      if (useAnalytic) {
        try {
          return await runAnalyticVibrationsAsync(
            numbers,
            coordsBohr,
            evalFn,
            tangent => hvpCtrl.evaluateHvp(numbers, coordsBohr, tangent, charge, multiplicity),
            opts,
          );
        } catch (err) {
          if (opts.requireAnalyticHessian) throw err;
          recordFallback({
            stage: "hessian",
            from: "analytic-hvp",
            to: "central-fd",
            reason: err?.message || String(err),
          });
        }
      }
      return runNumericalVibrationsAsync(numbers, coordsBohr, evalFn, opts);
    },
    destroy() {
      hvpCtrl.destroy();
      activeWasmRt?.destroy?.();
      activeWasmRt = null;
    },
  };
}

/** Execute a full workbench job (single point, forces, optimization, vibrations) on an MLIP runtime.
 * Expects ``job.coordinates`` in Angstroms (matching ``engine.mjs``) and returns coordinates in
 * Angstroms, energy in Hartree, and forces in Hartree/Bohr. */
export async function runMlipJob(runtime, job, onProgress = () => {}) {
  const started = performance.now();
  const coordsBohr = job.coordinates.map(v => v / ANGSTROM_PER_BOHR);
  const solver = job.solverOptions ?? {};
  const mlipDiagnostics = {
    modelId: runtime.manifest.model_id,
    displayName: runtime.manifest.display_name,
    architecture: runtime.manifest.architecture,
    weightDtype: runtime.manifest.weight_storage_dtype ?? runtime.manifest.weights?.dtype ?? "float32",
    backend: runtime.backend ?? "wasm-st",
    threads: runtime.threads ?? 1,
    hasAnalyticHessian: Boolean(runtime.hasAnalyticHessian),
    ...(runtime.adapterLabel ? {adapter: runtime.adapterLabel} : {}),
    source: runtime.sourceUrl || "local",
    cacheHit: Boolean(runtime.cacheHit),
  };

  let energy;
  let iterations;
  let residual;
  let finalCoordsBohr;
  let finalForces;
  let geometryEvaluations;
  let trajectory;
  let tsMeta;
  let tsVibrations;
  let converged = true;

  if (job.task === "ts") {
    onProgress("geometry", 0);
    const tsRes = await runtime.optimizeTs(job.numbers, coordsBohr, job.charge, job.multiplicity, {
      maxOptSteps: solver.maxOptSteps,
      optForceTol: solver.optForceTolerance,
      temperatureK: job.vibrationTemperature ?? 298.15,
      onStep: step => onProgress("geometry", step + 1),
      onHessianProgress: (col, total, kind) =>
        onProgress("ts-hessian", col, kind ? `${total}|${kind}` : total),
    });
    energy = tsRes.energy;
    iterations = tsRes.iterations;
    residual = tsRes.residual;
    finalCoordsBohr = tsRes.coordinates;
    finalForces = tsRes.forces;
    geometryEvaluations = tsRes.evaluationsList;
    tsMeta = tsRes.ts;
    tsVibrations = tsRes.vibrations;
    converged = Boolean(tsMeta?.stationaryVerified && tsMeta?.status === "first_order_saddle");
    if (Array.isArray(tsMeta?.trajectory) && tsMeta.trajectory.length > 1) {
      trajectory = tsMeta.trajectory.slice(0, 500).map(frame => ({
        step: frame.step,
        energy: frame.energy,
        maxForce: frame.gradMax,
        coordinates: frame.coordinates,
      }));
    }
  } else if (job.optimize) {
    onProgress("geometry", 0);
    const opt = await runtime.optimize(job.numbers, coordsBohr, job.charge, job.multiplicity, {
      maxOptSteps: solver.maxOptSteps,
      optForceTol: solver.optForceTolerance,
      onStep: step => onProgress("geometry", step + 1),
    });
    energy = opt.energy;
    iterations = opt.iterations;
    residual = opt.residual;
    finalCoordsBohr = opt.coordinates;
    finalForces = opt.forces;
    geometryEvaluations = opt.evaluationsList;
    converged = Boolean(opt.converged);
    trajectory = (opt.steps ?? []).slice(0, 500).map(frame => ({
      step: frame.step,
      energy: frame.energy,
      maxForce: frame.maxForce,
      coordinates: frame.coordinates.map(v => v * ANGSTROM_PER_BOHR),
    }));
  } else {
    onProgress("forces", 0);
    const ev = await runtime.evaluate(job.numbers, coordsBohr, job.charge, job.multiplicity);
    energy = ev.energy;
    iterations = 1;
    residual = 0;
    finalCoordsBohr = coordsBohr;
    finalForces = ev.forces;
  }

  const refreshTelemetry = () => {
    const tel = runtime.getRuntimeTelemetry?.();
    if (!tel) return;
    if (tel.backend) mlipDiagnostics.backend = tel.backend;
    if (Number.isFinite(tel.threads)) mlipDiagnostics.threads = tel.threads;
    if (tel.hvpBackend) mlipDiagnostics.hvpBackend = tel.hvpBackend;
    if (tel.lastArenaBytes > 0) mlipDiagnostics.lastArenaBytes = tel.lastArenaBytes;
    if (Array.isArray(tel.fallbackHistory) && tel.fallbackHistory.length) {
      mlipDiagnostics.fallbackHistory = tel.fallbackHistory;
    }
    if (tel.fallbackReason) mlipDiagnostics.fallbackReason = tel.fallbackReason;
  };
  refreshTelemetry();

  const finalCoordsAng = finalCoordsBohr.map(v => v * ANGSTROM_PER_BOHR);
  const isOpt = Boolean(job.optimize) || job.task === "ts";
  const result = {
    energy,
    iterations,
    residual,
    converged,
    // Keep optimized=false when geometry optimization fails to converge so callers
    // preserve the last accepted geometry/diagnostics without claiming convergence.
    optimized: job.task === "ts" ? true : (job.optimize ? converged : false),
    task: job.task === "ts" ? "ts" : (job.optimize ? "optimize" : "singlepoint"),
    coordinates: finalCoordsAng,
    forces: (isOpt || job.withForces) ? finalForces : null,
    diagnostics: {
      electronicIterations: 0,
      ...(geometryEvaluations ? {geometryEvaluations} : {}),
      mlip: mlipDiagnostics,
    },
    orbitals: null,
    properties: null,
    ...(trajectory?.length ? {trajectory} : {}),
    ...(tsMeta ? {ts: tsMeta} : {}),
    ...(tsVibrations ? {vibrations: tsVibrations} : {}),
  };

  if (job.task !== "ts" && job.vibrationTemperature !== undefined) {
    try {
      onProgress("vibrations", 0);
      result.vibrations = await runtime.vibrations(
        job.numbers,
        finalCoordsBohr,
        job.charge,
        job.multiplicity,
        {
          temperatureK: job.vibrationTemperature,
          centerForces: finalForces,
          onProgress: step => onProgress("vibrations", step * 2),
        },
      );
    } catch (error) {
      result.vibrationError = error?.message || String(error);
    } finally {
      refreshTelemetry();
    }
  }

  result.wasmSeconds = (performance.now() - started) / 1000;
  return result;
}

/** Normalize a custom MLIP bundle URL for source-identity comparison. */
function normalizeSourceCustomUrl(url) {
  return String(url ?? "").trim().replace(/\/+$/, "");
}

/**
 * Registry managing loaded MLIP runtimes with safe alias replacement/destruction
 * and source-configuration matching so:
 *  - replacing any model ID purges all aliases pointing to the old runtime before destroying it;
 *  - switching custom bundle URLs (A -> B) reloads from B instead of reusing A;
 *  - deliberately loaded local offline bundles remain reusable unless an explicit custom URL is requested.
 */
export function createMlipRuntimeRegistry() {
  const entries = new Map();

  function register(ids, runtime, source = {}) {
    const keys = [...new Set((Array.isArray(ids) ? ids : [ids]).filter(Boolean))];
    const entry = {
      runtime,
      sourceKind: source.sourceKind || "remote",
      mirror: source.mirror || "auto",
      resolvedMirror: source.resolvedMirror || source.mirror || "",
      customUrl: source.mirror === "custom" ? normalizeSourceCustomUrl(source.customUrl) : "",
    };
    const toDestroy = new Set();
    for (const key of keys) {
      const prev = entries.get(key);
      if (prev && prev.runtime !== runtime) toDestroy.add(prev.runtime);
    }
    for (const oldRuntime of toDestroy) {
      for (const [k, v] of entries.entries()) {
        if (v.runtime === oldRuntime) entries.delete(k);
      }
      oldRuntime.destroy();
    }
    for (const key of keys) {
      entries.set(key, entry);
    }
    return entry;
  }

  function getLoaded(modelId) {
    return entries.get(modelId)?.runtime ?? null;
  }

  function getForSource(modelId, cfg = {}) {
    const entry = entries.get(modelId);
    if (!entry) return null;
    const reqMirror = cfg?.mirror || "auto";
    const reqCustomUrl = reqMirror === "custom" ? normalizeSourceCustomUrl(cfg?.customUrl) : "";
    if (entry.sourceKind === "local") {
      // Preserve offline local bundle reuse unless the caller explicitly requests a custom URL.
      if (reqMirror === "custom" && reqCustomUrl) return null;
      return entry.runtime;
    }
    if (entry.sourceKind === "cache") {
      if (reqMirror === "custom") return null;
      return entry.runtime;
    }
    if (reqMirror === "custom") {
      return entry.mirror === "custom" && entry.customUrl === reqCustomUrl ? entry.runtime : null;
    }
    if (reqMirror === "auto") {
      return entry.mirror !== "custom" ? entry.runtime : null;
    }
    return (entry.mirror === reqMirror || entry.resolvedMirror === reqMirror) ? entry.runtime : null;
  }

  function clear() {
    const distinct = new Set();
    for (const entry of entries.values()) distinct.add(entry.runtime);
    entries.clear();
    for (const rt of distinct) rt.destroy();
  }

  return {register, getLoaded, getForSource, clear};
}
