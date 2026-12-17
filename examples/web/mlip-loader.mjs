/** Lazy-loaded external-weight WASM MLIP loader, SHA-256 verifier, Cache API
 * manager, and L-BFGS / harmonic-frequency runtime for browser Web Workers.
 *
 * Keeps the core GenerativeQC static site lightweight by fetching compiled
 * Array-API -> TensorIR -> WASM32 SIMD operator modules and external
 * ``weights.bin`` shards on demand from Hugging Face Hub, ModelScope, a custom
 * HTTPS host, or a user-selected local exported bundle (100% offline).
 */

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
    (wasm.js_sha256 !== undefined && !sha256Re.test(String(wasm.js_sha256)))
  ) {
    throw new Error("Invalid MLIP manifest wasm section.");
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
  return manifest;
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
    return {
      manifest,
      wasmBytes,
      glueSource: new TextDecoder("utf-8").decode(glueBytes),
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
  const totalBytes = manifest.wasm.bytes + (manifest.wasm.js_bytes ?? 0) + manifest.weights.total_bytes;
  let loadedBytes = 0;
  let cacheHits = 0;
  let totalItems = 2 + manifest.weights.shards.length;
  onProgress({stage: "download", loaded: 0, total: totalBytes, cacheHit: false});

  async function fetchVerifiedArtifact(filename, expectedBytes, expectedSha256) {
    // Content-addressed cache key so Hugging Face and ModelScope share cached weights!
    const cacheKey = mlipArtifactCacheKey(manifest.model_id, expectedSha256, filename);
    if (cache && typeof cache.match === "function") {
      try {
        const cached = await cache.match(cacheKey);
        if (cached) {
          const data = new Uint8Array(await cached.arrayBuffer());
          if (expectedBytes <= 0 || data.byteLength === expectedBytes) {
            const actualSha = await sha256Hex(data, subtle);
            if (!expectedSha256 || actualSha === expectedSha256) {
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
    if (expectedSha256) {
      const actualSha = await sha256Hex(data, subtle);
      if (actualSha !== expectedSha256) {
        throw new Error(`SHA-256 verification failed for ${filename}.`);
      }
    }
    if (cache && typeof cache.put === "function" && expectedSha256) {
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
    manifest.wasm.js_glue, manifest.wasm.js_bytes ?? 0, manifest.wasm.js_sha256 ?? "",
  );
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
  if (manifest.wasm.js_sha256 && (await sha256Hex(glueBytes, subtle)) !== manifest.wasm.js_sha256) {
    throw new Error(`SHA-256 verification failed for ${manifest.wasm.js_glue}.`);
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
    evaluations: evalCount,
    evaluationsList,
    residual: maxForce,
    steps,
  };
}

/** Symmetric Jacobi eigensolver for small dense N x N matrices (harmonic Hessian). */
function symmetricEigen(matrix, n) {
  const a = Float64Array.from(matrix);
  const v = new Float64Array(n * n);
  for (let i = 0; i < n; i++) v[i * n + i] = 1;
  const maxSweeps = 100 * n * n;
  for (let sweep = 0; sweep < maxSweeps; sweep++) {
    let p = 0, q = 1, maxOff = 0;
    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const val = Math.abs(a[i * n + j]);
        if (val > maxOff) { maxOff = val; p = i; q = j; }
      }
    }
    if (maxOff < 1e-13) break;
    const app = a[p * n + p], aqq = a[q * n + q], apq = a[p * n + q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;
    a[p * n + p] = app - t * apq;
    a[q * n + q] = aqq + t * apq;
    a[p * n + q] = a[q * n + p] = 0;
    for (let k = 0; k < n; k++) {
      if (k !== p && k !== q) {
        const akp = a[k * n + p], akq = a[k * n + q];
        a[k * n + p] = a[p * n + k] = c * akp - s * akq;
        a[k * n + q] = a[q * n + k] = s * akp + c * akq;
      }
      const vkp = v[k * n + p], vkq = v[k * n + q];
      v[k * n + p] = c * vkp - s * vkq;
      v[k * n + q] = s * vkp + c * vkq;
    }
  }
  const order = Array.from({length: n}, (_, i) => i).sort((i, j) => a[i * n + i] - a[j * n + j]);
  const values = order.map(i => a[i * n + i]);
  const vectors = order.map(col => Array.from({length: n}, (_, row) => v[row * n + col]));
  return {values, vectors};
}

/** Compute harmonic vibrational frequencies via central-difference Hessian of analytic forces. */
export function runNumericalVibrations(numbers, coordsBohr, evaluateFn, options = {}) {
  const nAtoms = numbers.length;
  const dof = nAtoms * 3;
  const stepBohr = 0.01; // ~0.0053 A (optimal for float32 MLIP analytic forces)
  const temperatureK = Number(options.temperatureK) || 298.15;
  const forceToleranceEhBohr = Number.isFinite(options.forceToleranceEhBohr) && options.forceToleranceEhBohr > 0
    ? options.forceToleranceEhBohr : 5e-3;
  const masses = numbers.map(z => STANDARD_MASSES[z] ?? Math.max(1, z * 2));
  const invSqrtM = masses.map(m => 1 / Math.sqrt(m));

  const centerForces = options.centerForces ?? evaluateFn(coordsBohr).forces;
  let maxForceEhBohr = 0;
  for (let i = 0; i < centerForces.length; i++) {
    const a = Math.abs(centerForces[i]);
    if (a > maxForceEhBohr) maxForceEhBohr = a;
  }

  const hessian = new Float64Array(dof * dof);
  const pos = Float64Array.from(coordsBohr);
  for (let j = 0; j < dof; j++) {
    const base = pos[j];
    pos[j] = base + stepBohr;
    const fp = evaluateFn(pos).forces;
    pos[j] = base - stepBohr;
    const fm = evaluateFn(pos).forces;
    pos[j] = base;
    for (let i = 0; i < dof; i++) {
      // H_ij = d^2E / (dx_i dx_j) = -dF_i / dx_j
      hessian[i * dof + j] = -(fp[i] - fm[i]) / (2 * stepBohr);
    }
    options.onProgress?.(j + 1, dof);
  }
  // Symmetrize, measure asymmetry, and mass-weight (Eh / (Bohr^2 * amu)).
  const mw = new Float64Array(dof * dof);
  let asymmetry = 0;
  for (let i = 0; i < dof; i++) {
    for (let j = 0; j < dof; j++) {
      const hij = hessian[i * dof + j];
      const hji = hessian[j * dof + i];
      const diff = Math.abs(hij - hji);
      if (diff > asymmetry) asymmetry = diff;
      const h = 0.5 * (hij + hji);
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
  // P = I - Q Q^T; projected H_mw = P H_mw P
  const proj = new Float64Array(dof * dof);
  for (let i = 0; i < dof; i++) {
    for (let j = 0; j < dof; j++) {
      let s = i === j ? 1 : 0;
      for (const q of ortho) s -= q[i] * q[j];
      proj[i * dof + j] = s;
    }
  }
  const tmp = new Float64Array(dof * dof);
  for (let i = 0; i < dof; i++) {
    for (let j = 0; j < dof; j++) {
      let s = 0;
      for (let k = 0; k < dof; k++) s += proj[i * dof + k] * mw[k * dof + j];
      tmp[i * dof + j] = s;
    }
  }
  const mwProj = new Float64Array(dof * dof);
  for (let i = 0; i < dof; i++) {
    for (let j = 0; j < dof; j++) {
      let s = 0;
      for (let k = 0; k < dof; k++) s += tmp[i * dof + k] * proj[k * dof + j];
      mwProj[i * dof + j] = s;
    }
  }

  const {values, vectors} = symmetricEigen(mwProj, dof);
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

/** Instantiate a verified MLIP WASM bundle and return a reusable evaluation handle. */
export async function instantiateMlipRuntime(bundle) {
  const {manifest, wasmBytes, glueSource, weightsBytes} = bundle;
  let glueUrl;
  let revokeUrl = false;
  let tempGluePath = null;
  const isNode = typeof process !== "undefined" && Boolean(process.versions?.node);
  if (!isNode && typeof Blob === "function" && typeof URL.createObjectURL === "function") {
    glueUrl = URL.createObjectURL(new Blob([glueSource], {type: "text/javascript"}));
    revokeUrl = true;
  } else if (isNode) {
    // Emscripten's Node branch calls createRequire(import.meta.url), which requires a file:// URL.
    const {writeFile, unlink} = await import("node:fs/promises");
    const {tmpdir} = await import("node:os");
    const {join} = await import("node:path");
    const {pathToFileURL} = await import("node:url");
    tempGluePath = join(tmpdir(), `gqc-mlip-${manifest.model_id}-${Date.now()}-${Math.random().toString(36).slice(2)}.mjs`);
    await writeFile(tempGluePath, glueSource, "utf8");
    glueUrl = pathToFileURL(tempGluePath).href;
  } else {
    const b64 = btoa(unescape(encodeURIComponent(glueSource)));
    glueUrl = `data:text/javascript;base64,${b64}`;
  }

  let mod;
  try {
    const compiled = await WebAssembly.compile(wasmBytes);
    const {default: createModule} = await import(/* @vite-ignore */ glueUrl);
    mod = await createModule({
      instantiateWasm(imports, receiveInstance) {
        const instance = new WebAssembly.Instance(compiled, imports);
        receiveInstance(instance, compiled);
        return instance.exports;
      },
    });
  } finally {
    if (revokeUrl && glueUrl) URL.revokeObjectURL(glueUrl);
    if (tempGluePath) {
      const {unlink} = await import("node:fs/promises");
      await unlink(tempGluePath).catch(() => {});
    }
  }

  const ctx = mod._mlip_create();
  if (!ctx) throw new Error("Failed to allocate MLIP WASM context.");
  const expectedWeights = Number(mod._mlip_weights_bytes());
  if (expectedWeights !== weightsBytes.byteLength) {
    mod._mlip_destroy(ctx);
    throw new Error(`MLIP weights byte mismatch: WASM expects ${expectedWeights}, got ${weightsBytes.byteLength}.`);
  }
  const wPtr = mod._malloc(weightsBytes.byteLength);
  if (!wPtr) {
    mod._mlip_destroy(ctx);
    throw new Error("Failed to allocate WASM heap buffer for MLIP weights.");
  }
  try {
    mod.HEAPU8.set(weightsBytes, wPtr);
    const rc = mod._mlip_load_weights(ctx, wPtr, weightsBytes.byteLength);
    if (rc !== 0) {
      mod._mlip_destroy(ctx);
      throw new Error(`mlip_load_weights failed with status ${rc}.`);
    }
  } finally {
    mod._free(wPtr);
  }

  let destroyed = false;

  function evaluateBohr(numbers, coordsBohr, charge = 0, multiplicity = 1) {
    if (destroyed) throw new Error("MLIP runtime has been destroyed.");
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
      const rc = mod._mlip_eval(ctx, nAtoms, cPtr, zPtr, Number(charge), Number(multiplicity), ePtr, fPtr);
      const elapsedMs = performance.now() - t0;
      if (rc !== 0) {
        throw new Error(`MLIP evaluation failed with runtime code ${rc}.`);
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
    cacheHit: Boolean(bundle.cacheHit),
    sourceUrl: bundle.sourceUrl,
    evaluate: evaluateBohr,
    optimize(numbers, coordsBohr, charge, multiplicity, opts = {}) {
      return runLbfgsOptimization(
        coordsBohr,
        pos => evaluateBohr(numbers, pos, charge, multiplicity),
        opts,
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
        mod._mlip_destroy(ctx);
      }
    },
  };
}

/** Execute a full workbench job (single point, forces, optimization, vibrations) on an MLIP runtime.
 * Expects ``job.coordinates`` in Angstroms (matching ``engine.mjs``) and returns coordinates in
 * Angstroms, energy in Hartree, and forces in Hartree/Bohr. */
export function runMlipJob(runtime, job, onProgress = () => {}) {
  const started = performance.now();
  const coordsBohr = job.coordinates.map(v => v / ANGSTROM_PER_BOHR);
  const solver = job.solverOptions ?? {};
  const mlipDiagnostics = {
    modelId: runtime.manifest.model_id,
    displayName: runtime.manifest.display_name,
    architecture: runtime.manifest.architecture,
    weightDtype: runtime.manifest.weight_storage_dtype ?? runtime.manifest.weights?.dtype ?? "float32",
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

  if (job.optimize) {
    onProgress("geometry", 0);
    const opt = runtime.optimize(job.numbers, coordsBohr, job.charge, job.multiplicity, {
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
    trajectory = (opt.steps ?? []).slice(0, 500).map(frame => ({
      step: frame.step,
      energy: frame.energy,
      maxForce: frame.maxForce,
      coordinates: frame.coordinates.map(v => v * ANGSTROM_PER_BOHR),
    }));
  } else {
    onProgress("forces", 0);
    const ev = runtime.evaluate(job.numbers, coordsBohr, job.charge, job.multiplicity);
    energy = ev.energy;
    iterations = 1;
    residual = 0;
    finalCoordsBohr = coordsBohr;
    finalForces = ev.forces;
  }

  const finalCoordsAng = finalCoordsBohr.map(v => v * ANGSTROM_PER_BOHR);
  const result = {
    energy,
    iterations,
    residual,
    optimized: Boolean(job.optimize),
    coordinates: finalCoordsAng,
    forces: (job.optimize || job.withForces) ? finalForces : null,
    diagnostics: {
      electronicIterations: 0,
      ...(geometryEvaluations ? {geometryEvaluations} : {}),
      mlip: mlipDiagnostics,
    },
    orbitals: null,
    properties: null,
    ...(trajectory?.length ? {trajectory} : {}),
  };

  if (job.vibrationTemperature !== undefined) {
    try {
      onProgress("vibrations", 0);
      result.vibrations = runtime.vibrations(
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
    }
  }

  result.wasmSeconds = (performance.now() - started) / 1000;
  return result;
}
