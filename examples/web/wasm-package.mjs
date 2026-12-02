const partLimit = 16 * 1024 * 1024;

/** Count network bytes as they arrive, then verify each piece before decoding it. */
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
  const total = parts.reduce((sum, part) => sum + part.bytes, 0);
  let index = 0, received = 0;
  const abort = new AbortController();
  onProgress(received, total);
  async function pullPart(controller) {
    const name = `part-${String(index).padStart(2, "0")}`;
    const part = parts[index];
    const url = new URL(`./engine/${version}/${name}`, import.meta.url);
    const result = await fetch(url, {signal: abort.signal});
    if (!result.ok) throw new Error(`分片 ${index + 1}/${parts.length} HTTP ${result.status}`);
    const reader = result.body.getReader();
    const payload = new Uint8Array(part.bytes);
    let offset = 0;
    try {
      while (true) {
        const {done, value} = await reader.read();
        if (done) break;
        if (offset + value.byteLength > payload.byteLength) {
          throw new Error(`分片 ${index + 1} 大小不符。`);
        }
        payload.set(value, offset);
        offset += value.byteLength;
        received += value.byteLength;
        onProgress(received, total);
      }
    } finally {
      reader.releaseLock();
    }
    if (offset !== part.bytes) throw new Error(`分片 ${index + 1} 大小不符。`);
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", payload));
    if (`sha256-${btoa(String.fromCharCode(...digest))}` !== part.integrity) {
      throw new Error(`分片 ${index + 1} 校验失败，请重试。`);
    }
    controller.enqueue(payload);
    if (++index === parts.length) {
      onDownloaded();
      controller.close();
    }
  }
  const compressed = new ReadableStream({
    pull: controller => pullPart(controller).catch(error => {
      if (!abort.signal.aborted) onFailure(error);
      abort.abort();
      controller.error(error);
    }),
    cancel() { abort.abort(); },
  }, {highWaterMark: 0});
  return {stream: compressed.pipeThrough(new DecompressionStream("gzip")), decodedBytes};
}
