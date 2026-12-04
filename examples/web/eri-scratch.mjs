const scratchName = "generativeqc-eri-scratch-v1.bin";

/** An exclusive, origin-local spool, never used as a cache across jobs. The
 * fixed filename bounds stale files after a terminated Worker to one per site.
 */
export async function openEriScratch(storage = globalThis.navigator?.storage) {
  if (typeof storage?.getDirectory !== "function") return null;
  let handle;
  try {
    const root = await storage.getDirectory();
    const file = await root.getFileHandle(scratchName, {create: true});
    handle = await file.createSyncAccessHandle();
    handle.truncate(0);
  } catch {
    if (handle) try { handle.close(); } catch { /* Optional storage. */ }
    return null;
  }

  let held = false, closed = false;
  let staging = new Uint8Array(0);
  const stats = {writtenBytes: 0, readBytes: 0, failures: 0};
  const isSharedView = view => typeof SharedArrayBuffer === "function" && view.buffer instanceof SharedArrayBuffer;
  const ensureStaging = size => {
    if (staging.byteLength < size) staging = new Uint8Array(size);
    return staging.subarray(0, size);
  };
  return {
    stats,
    lease(acquire) {
      if (closed) return 0;
      if (acquire && held) return 0;
      held = acquire;
      return 1;
    },
    transfer(read, bytes, offset) {
      if (!held || closed) return 0;
      try {
        // FileSystemSyncAccessHandle rejects SharedArrayBuffer-backed views
        // (used by WASM pthreads); bounce through a reusable local staging view.
        if (isSharedView(bytes)) {
          const local = ensureStaging(bytes.byteLength);
          if (!read) local.set(bytes);
          const size = read ? handle.read(local, {at: offset}) : handle.write(local, {at: offset});
          if (size === bytes.byteLength) {
            if (read) bytes.set(local);
            stats[read ? "readBytes" : "writtenBytes"] += size;
            return 1;
          }
        } else {
          const size = read ? handle.read(bytes, {at: offset}) : handle.write(bytes, {at: offset});
          if (size === bytes.byteLength) {
            stats[read ? "readBytes" : "writtenBytes"] += size;
            return 1;
          }
        }
      } catch { /* Quota, permissions, or a disconnected backing store. */ }
      ++stats.failures;
      return 0;
    },
    close() {
      if (closed) return;
      closed = true;
      try { handle.truncate(0); } catch { /* Clear on the next acquisition. */ }
      try { handle.close(); } catch { /* Optional storage. */ }
    },
  };
}
