import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {gzipSync} from "node:zlib";
import {loadWasmPackage, pruneStaleWasmCache, WASM_CACHE_NAME} from "./wasm-package.mjs";

function makeMemoryCacheStorage() {
  const stores = new Map();
  return {
    stores,
    async open(name) {
      if (!stores.has(name)) stores.set(name, new Map());
      const entries = stores.get(name);
      return {
        async match(key) {
          const url = typeof key === "string" ? key : key.url;
          const bytes = entries.get(url);
          return bytes ? new Response(bytes.slice()) : undefined;
        },
        async put(key, response) {
          const url = typeof key === "string" ? key : key.url;
          const buf = new Uint8Array(await response.arrayBuffer());
          entries.set(url, buf);
        },
        async delete(key) {
          const url = typeof key === "string" ? key : key.url;
          return entries.delete(url);
        },
        async keys() {
          return [...entries.keys()].map(url => ({url}));
        },
      };
    },
  };
}

function sha256Integrity(bytes) {
  return `sha256-${createHash("sha256").update(bytes).digest("base64")}`;
}

function makeManifest(version, rawPayload, shardCount = 3) {
  const compressed = new Uint8Array(gzipSync(rawPayload));
  const chunkSize = Math.ceil(compressed.byteLength / shardCount);
  const shards = [];
  const parts = [];
  for (let i = 0; i < compressed.byteLength; i += chunkSize) {
    const slice = compressed.subarray(i, Math.min(i + chunkSize, compressed.byteLength));
    shards.push(slice);
    parts.push({bytes: slice.byteLength, integrity: sha256Integrity(slice)});
  }
  return {
    manifest: {
      schema: 1,
      version,
      encoding: "gzip",
      decodedBytes: rawPayload.byteLength,
      glue: `engine/${version}/generativeqc_web.mjs`,
      parts,
    },
    shards,
  };
}

async function consumeStream(stream) {
  const buf = await new Response(stream).arrayBuffer();
  return new Uint8Array(buf);
}

const rawWasm = new Uint8Array(65536);
for (let i = 0; i < rawWasm.length; i += 1) rawWasm[i] = (i * 31 + 7) & 0xff;
const v1 = "a".repeat(64);
const v2 = "b".repeat(64);
const {manifest: m1, shards: shards1} = makeManifest(v1, rawWasm, 4);
const {manifest: m2, shards: shards2} = makeManifest(v2, rawWasm, 4);
const baseUrl = "https://workbench.example/app/wasm-package.mjs";

// 1. Cold load fetches shards, verifies SHA-256, decompresses identically, and populates Cache API.
const cacheStorage = makeMemoryCacheStorage();
let fetchCount = 0;
let digestCount = 0;
const instrumentedSubtle = {
  async digest(algo, data) {
    digestCount += 1;
    return globalThis.crypto.subtle.digest(algo, data);
  },
};
const makeFetch = (version, shards) => async url => {
  fetchCount += 1;
  const match = /\/part-(\d+)$/.exec(String(url));
  assert.ok(match, `unexpected URL: ${url}`);
  const idx = Number(match[1]);
  assert.ok(String(url).includes(`/engine/${version}/`));
  return new Response(shards[idx].slice());
};

let downloadedStats;
const pkgCold = await loadWasmPackage(
  m1,
  () => {},
  stats => { downloadedStats = stats; },
  err => { throw err; },
  {caches: cacheStorage, fetch: makeFetch(v1, shards1), subtle: instrumentedSubtle, baseUrl},
);
const decodedCold = await consumeStream(pkgCold.stream);
assert.deepEqual(decodedCold, rawWasm);
assert.equal(fetchCount, shards1.length);
assert.equal(digestCount, shards1.length);
assert.equal(downloadedStats.cacheHit, false);
assert.equal(downloadedStats.hits, 0);
assert.equal(downloadedStats.misses, shards1.length);
// Give async cache.put microtasks a tick to complete.
await new Promise(resolve => setTimeout(resolve, 10));
assert.equal(cacheStorage.stores.get(WASM_CACHE_NAME).size, shards1.length);

// 2. Warm reload serves every shard directly from Cache API with zero fetches and zero SHA-256 hashes.
fetchCount = 0;
digestCount = 0;
downloadedStats = null;
const pkgWarm = await loadWasmPackage(
  m1,
  () => {},
  stats => { downloadedStats = stats; },
  err => { throw err; },
  {
    caches: cacheStorage,
    fetch: () => { throw new Error("network must not be called on full Cache API hit"); },
    subtle: instrumentedSubtle,
    baseUrl,
  },
);
const decodedWarm = await consumeStream(pkgWarm.stream);
assert.deepEqual(decodedWarm, rawWasm);
assert.equal(fetchCount, 0);
assert.equal(digestCount, 0);
assert.equal(downloadedStats.cacheHit, true);
assert.equal(downloadedStats.hits, shards1.length);
assert.equal(downloadedStats.misses, 0);

// 3. Truncated/corrupted cached shard automatically falls back to network and re-verifies.
const cachedStore = cacheStorage.stores.get(WASM_CACHE_NAME);
const firstKey = [...cachedStore.keys()][0];
cachedStore.set(firstKey, new Uint8Array(1));
fetchCount = 0;
digestCount = 0;
const pkgHeal = await loadWasmPackage(
  m1,
  () => {},
  stats => { downloadedStats = stats; },
  err => { throw err; },
  {caches: cacheStorage, fetch: makeFetch(v1, shards1), subtle: instrumentedSubtle, baseUrl},
);
const decodedHeal = await consumeStream(pkgHeal.stream);
assert.deepEqual(decodedHeal, rawWasm);
assert.equal(fetchCount, 1);
assert.equal(digestCount, 1);
assert.equal(downloadedStats.hits, shards1.length - 1);
assert.equal(downloadedStats.misses, 1);

// 4. Upgrading to a new manifest version prunes stale shards from Cache API.
fetchCount = 0;
const pkgUpgrade = await loadWasmPackage(
  m2,
  () => {},
  () => {},
  err => { throw err; },
  {caches: cacheStorage, fetch: makeFetch(v2, shards2), subtle: instrumentedSubtle, baseUrl},
);
assert.deepEqual(await consumeStream(pkgUpgrade.stream), rawWasm);
await new Promise(resolve => setTimeout(resolve, 20));
const remainingKeys = [...cacheStorage.stores.get(WASM_CACHE_NAME).keys()];
assert.equal(remainingKeys.length, shards2.length);
assert.ok(remainingKeys.every(url => url.includes(`/engine/${v2}/`)));

// Explicit pruneStaleWasmCache helper check.
const cacheObj = await cacheStorage.open(WASM_CACHE_NAME);
await cacheObj.put(`https://workbench.example/app/engine/${v1}/part-00`, new Response(new Uint8Array([1, 2])));
const pruned = await pruneStaleWasmCache(cacheObj, v2);
assert.equal(pruned, 1);

// 5. Tampered network shard fails SHA-256 and is NEVER cached (valid sibling prefetches may cache safely).
const freshStorage = makeMemoryCacheStorage();
const badShards = shards1.map(s => s.slice());
badShards[0][0] ^= 0xff;
let failureSeen = null;
const pkgBad = await loadWasmPackage(
  m1,
  () => {},
  () => {},
  err => { failureSeen = err; },
  {caches: freshStorage, fetch: makeFetch(v1, badShards), subtle: instrumentedSubtle, baseUrl},
);
await assert.rejects(() => consumeStream(pkgBad.stream), /校验失败/);
assert.ok(failureSeen);
await new Promise(resolve => setTimeout(resolve, 10));
const badStore = freshStorage.stores.get(WASM_CACHE_NAME);
assert.equal(badStore.has(`https://workbench.example/app/engine/${v1}/part-00`), false);

// 6. Graceful fallback when caches API is absent or throws SecurityError (e.g. Node / Private Browsing).
const throwingStorage = {
  async open() { throw new Error("SecurityError: CacheStorage blocked"); },
};
for (const storage of [null, throwingStorage]) {
  const pkgFallback = await loadWasmPackage(
    m1,
    () => {},
    () => {},
    err => { throw err; },
    {caches: storage, fetch: makeFetch(v1, shards1), subtle: instrumentedSubtle, baseUrl},
  );
  assert.deepEqual(await consumeStream(pkgFallback.stream), rawWasm);
}

console.log("WASM package Cache API unit tests passed.");
