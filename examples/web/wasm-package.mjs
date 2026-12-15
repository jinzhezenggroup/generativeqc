const partLimit = 16 * 1024 * 1024;
const prefetchConcurrency = 4;

export const WASM_CACHE_NAME = "generativeqc-wasm-v1";

/** Validate a version-locked manifest and return its paired glue URL when present. */
export function resolveManifestGlue(manifest) {
  if (manifest?.glue === undefined) return new URL("./generativeqc_web.mjs", import.meta.url).href;
  const pattern = new RegExp(`^engine/${manifest.version}/generativeqc_web(?:_mt)?\\.mjs$`);
  if (typeof manifest.glue !== "string" || !pattern.test(manifest.glue)) {
    throw new Error("WASM 版本清单中的胶水脚本路径无效。");
  }
  return new URL(`./${manifest.glue}`, import.meta.url).href;
}

/** Remove shards belonging to superseded engine/<hash>/ deployments so browser
 * Cache API storage stays bounded across site updates. */
export async function pruneStaleWasmCache(cache, activeVersion) {
  if (!cache || typeof cache.keys !== "function" || typeof cache.delete !== "function") return 0;
  let removed = 0;
  try {
    const requests = await cache.keys();
    const versionPattern = /\/engine\/([a-f0-9]{64})\/part-\d+$/;
    await Promise.all(requests.map(async request => {
      const url = typeof request === "string" ? request : request?.url;
      const match = versionPattern.exec(url ?? "");
      if (match && match[1] !== activeVersion) {
        if (await cache.delete(request)) removed += 1;
      }
    }));
  } catch {
    // Cache pruning is best-effort and must never fail startup.
  }
  return removed;
}

/** Open the persistent Cache API store when available (browsers over HTTPS/localhost).
 * Returns null cleanly in Node.js or restricted private-browsing contexts. */
async function openWasmCache(cacheStorage, cacheName) {
  if (!cacheStorage || typeof cacheStorage.open !== "function") return null;
  try {
    return await cacheStorage.open(cacheName);
  } catch {
    return null;
  }
}

/** Download shards concurrently (up to prefetchConcurrency in flight), persist
 * SHA-256-verified shards in Cache API keyed by their immutable versioned URL,
 * serve repeat loads directly from Cache API, and stream shards in order. */
export async function loadWasmPackage(manifest, onProgress, onDownloaded, onFailure, options = {}) {
  const subtle = options.subtle ?? globalThis.crypto?.subtle;
  if (!subtle) throw new Error("请通过 HTTPS 打开网页，以校验 WASM 分片。");
  const fetchImpl = options.fetch ?? globalThis.fetch;
  const baseUrl = options.baseUrl ?? import.meta.url;
  const cacheName = options.cacheName ?? WASM_CACHE_NAME;
  const cacheStorage = options.caches === undefined ? globalThis.caches : options.caches;

  const {schema, version, encoding, decodedBytes, parts} = manifest ?? {};
  if (schema !== 1 || !/^[a-f0-9]{64}$/.test(version) || encoding !== "gzip" ||
      !Number.isSafeInteger(decodedBytes) || decodedBytes < 8 ||
      !Array.isArray(parts) || !parts.length || parts.length > 64 ||
      parts.some(part => !Number.isSafeInteger(part?.bytes) || part.bytes <= 0 || part.bytes > partLimit ||
        !/^sha256-[A-Za-z0-9+/]{43}=$/.test(part.integrity))) {
    throw new Error("WASM 版本清单无效。");
  }
  const glueUrl = resolveManifestGlue(manifest);
  const total = parts.reduce((sum, part) => sum + part.bytes, 0);
  const cache = await openWasmCache(cacheStorage, cacheName);
  const cacheStats = {hits: 0, misses: 0, totalParts: parts.length, cacheHit: false};
  let nextEnqueue = 0, nextFetch = 0, received = 0;
  const abort = new AbortController();
  const inflight = new Map();
  onProgress(received, total);

  async function tryReadCachedPart(urlHref, expectedBytes) {
    if (!cache || typeof cache.match !== "function") return null;
    try {
      const cached = await cache.match(urlHref);
      if (!cached) return null;
      const payload = new Uint8Array(await cached.arrayBuffer());
      // Shards are persisted only after SHA-256 verification and addressed by
      // immutable content hash (engine/<version>/part-XX). Validate byte length
      // to guard against truncated storage and fall back cleanly on mismatch.
      if (payload.byteLength !== expectedBytes) {
        cache.delete?.(urlHref)?.catch?.(() => {});
        return null;
      }
      return payload;
    } catch {
      return null;
    }
  }

  async function fetchVerifiedPart(partIndex) {
    const name = `part-${String(partIndex).padStart(2, "0")}`;
    const part = parts[partIndex];
    const url = new URL(`./engine/${version}/${name}`, baseUrl);
    const cachedPayload = await tryReadCachedPart(url.href, part.bytes);
    if (cachedPayload) {
      cacheStats.hits += 1;
      received += cachedPayload.byteLength;
      onProgress(received, total);
      return cachedPayload;
    }
    cacheStats.misses += 1;
    const result = await fetchImpl(url, {signal: abort.signal});
    if (!result.ok) throw new Error(`分片 ${partIndex + 1}/${parts.length} HTTP ${result.status}`);
    const reader = result.body.getReader();
    const payload = new Uint8Array(part.bytes);
    let offset = 0;
    try {
      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        if (offset + value.byteLength > payload.byteLength) {
          throw new Error(`分片 ${partIndex + 1} 大小不符。`);
        }
        payload.set(value, offset);
        offset += value.byteLength;
        received += value.byteLength;
        onProgress(received, total);
      }
    } finally {
      reader.releaseLock();
    }
    if (offset !== part.bytes) throw new Error(`分片 ${partIndex + 1} 大小不符。`);
    const digest = new Uint8Array(await subtle.digest("SHA-256", payload));
    if (`sha256-${btoa(String.fromCharCode(...digest))}` !== part.integrity) {
      throw new Error(`分片 ${partIndex + 1} 校验失败，请重试。`);
    }
    // Persist verified shards only after SHA-256 succeeds; storage quota errors
    // are swallowed so private/full-disk browsers still boot normally.
    if (cache && typeof cache.put === "function") {
      Promise.resolve(cache.put(url.href, new Response(payload, {
        headers: {
          "Content-Type": "application/octet-stream",
          "Content-Length": String(payload.byteLength),
        },
      }))).catch(() => {});
    }
    return payload;
  }

  function schedulePrefetch() {
    while (nextFetch < parts.length && nextFetch - nextEnqueue < prefetchConcurrency && !abort.signal.aborted) {
      const idx = nextFetch++;
      const promise = fetchVerifiedPart(idx);
      // Prevent unhandled rejection if a later shard fails before pull awaits it.
      promise.catch(() => {});
      inflight.set(idx, promise);
    }
  }

  async function pullPart(controller) {
    schedulePrefetch();
    const promise = inflight.get(nextEnqueue);
    inflight.delete(nextEnqueue);
    const payload = await promise;
    controller.enqueue(payload);
    if (++nextEnqueue === parts.length) {
      cacheStats.cacheHit = cacheStats.hits === parts.length && parts.length > 0;
      if (cache && cacheStats.misses > 0) {
        // Prune older deployments only after the new version finishes cleanly.
        pruneStaleWasmCache(cache, version);
      }
      onDownloaded({...cacheStats});
      controller.close();
    } else {
      schedulePrefetch();
    }
  }

  const compressed = new ReadableStream({
    start() { schedulePrefetch(); },
    pull: controller => pullPart(controller).catch(error => {
      if (!abort.signal.aborted) onFailure(error);
      abort.abort();
      controller.error(error);
    }),
    cancel() { abort.abort(); },
  }, {highWaterMark: 0});
  return {
    stream: compressed.pipeThrough(new DecompressionStream("gzip")),
    decodedBytes,
    glueUrl,
    cacheStats,
  };
}
