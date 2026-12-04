const partLimit = 16 * 1024 * 1024;
const prefetchConcurrency = 3;

/** Validate a version-locked manifest and return its paired glue URL when present. */
export function resolveManifestGlue(manifest) {
  if (manifest?.glue === undefined) return new URL("./generativeqc_web.mjs", import.meta.url).href;
  const pattern = new RegExp(`^engine/${manifest.version}/generativeqc_web(?:_mt)?\\.mjs$`);
  if (typeof manifest.glue !== "string" || !pattern.test(manifest.glue)) {
    throw new Error("WASM 版本清单中的胶水脚本路径无效。");
  }
  return new URL(`./${manifest.glue}`, import.meta.url).href;
}

/** Download shards concurrently (up to prefetchConcurrency in flight), verify
 * each piece's exact size and SHA-256 integrity, and stream them in order. */
export async function loadWasmPackage(manifest, onProgress, onDownloaded, onFailure) {
  if (!globalThis.crypto?.subtle) throw new Error("请通过 HTTPS 打开网页，以校验 WASM 分片。");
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
  let nextEnqueue = 0, nextFetch = 0, received = 0;
  const abort = new AbortController();
  const inflight = new Map();
  onProgress(received, total);

  async function fetchVerifiedPart(partIndex) {
    const name = `part-${String(partIndex).padStart(2, "0")}`;
    const part = parts[partIndex];
    const url = new URL(`./engine/${version}/${name}`, import.meta.url);
    const result = await fetch(url, {signal: abort.signal});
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
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", payload));
    if (`sha256-${btoa(String.fromCharCode(...digest))}` !== part.integrity) {
      throw new Error(`分片 ${partIndex + 1} 校验失败，请重试。`);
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
      onDownloaded();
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
  return {stream: compressed.pipeThrough(new DecompressionStream("gzip")), decodedBytes, glueUrl};
}
