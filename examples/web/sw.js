/** GenerativeQC Browser Workbench Service Worker.
 *
 * Precaches the static app shell and bundled basis/vendor assets into a
 * release-stamped `generativeqc-shell-<version>` cache while coordinating with
 * `generativeqc-wasm-v1` (owned by wasm-package.mjs) so the entire workbench +
 * WASM engine runs 100% offline once cached AND auto-upgrades cleanly whenever
 * a new release is deployed.
 *
 * Cloned cached responses preserve Cross-Origin-Opener-Policy and
 * Cross-Origin-Embedder-Policy headers so installed desktop PWAs retain
 * `crossOriginIsolated` and multi-threaded WASM-MT pthreads offline.
 */

// Stamped automatically by CMakeLists.txt and package-pages.py on every build;
// remains valid standalone ("dev") when served directly via dev-server.py.
const SW_BUILD_VERSION = "__GQC_SW_VERSION__";
const CACHE_VERSION = SW_BUILD_VERSION.startsWith("__") ? "dev" : SW_BUILD_VERSION;
const SHELL_CACHE_PREFIX = "generativeqc-shell-";
const SHELL_CACHE_NAME = `${SHELL_CACHE_PREFIX}${CACHE_VERSION}`;
const WASM_CACHE_NAME = "generativeqc-wasm-v1";
const MLIP_CACHE_NAME = "generativeqc-mlip-v1";
const PRESERVED_CACHES = new Set([SHELL_CACHE_NAME, WASM_CACHE_NAME, MLIP_CACHE_NAME]);

const SHELL_ASSETS = [
  "./",
  "./index.html",
  "./style.css",
  "./manifest.webmanifest",
  "./icons/icon.svg",
  "./icons/icon-192.png",
  "./icons/icon-512.png",
  "./agent.mjs",
  "./agent-history.mjs",
  "./agent-skills.mjs",
  "./agent-tools.mjs",
  "./agent-ui.mjs",
  "./app.mjs",
  "./basis.mjs",
  "./builder.mjs",
  "./charts.mjs",
  "./citation.mjs",
  "./command-palette.mjs",
  "./cube.mjs",
  "./engine.mjs",
  "./eri-scratch.mjs",
  "./history-store.mjs",
  "./i18n.mjs",
  "./interop-formats.mjs",
  "./job-log.mjs",
  "./marching-cubes.mjs",
  "./methods.mjs",
  "./mlip-loader.mjs",
  "./mlip-opt.mjs",
  "./mlip-webgpu.mjs",
  "./molecule.mjs",
  "./multiwfn-kit.mjs",
  "./orbital-sampler.mjs",
  "./orbitals.mjs",
  "./presets.mjs",
  "./properties.mjs",
  "./pub-view.mjs",
  "./pwa-update.mjs",
  "./qc-diagnostics.mjs",
  "./reaction-diagram.mjs",
  "./reaction-path.mjs",
  "./realspace.mjs",
  "./remote-engine.mjs",
  "./scan-conformers.mjs",
  "./si-export.mjs",
  "./sketcher2d.mjs",
  "./smiles.mjs",
  "./smiles-worker.mjs",
  "./solvation.mjs",
  "./spectra-excited.mjs",
  "./structure-gen.mjs",
  "./symmetry.mjs",
  "./thermo.mjs",
  "./trajectory.mjs",
  "./wasm-package.mjs",
  "./wavefunction-analysis.mjs",
  "./webgl-view.mjs",
  "./webgpu.mjs",
  "./webgpu-compute.mjs",
  "./webgpu-orbitals.mjs",
  "./webgpu-rij.mjs",
  "./webgpu-xc.mjs",
  "./webgpu-xc-worker.mjs",
  "./worker.mjs",
  "./basis-data/6-31g.json",
  "./basis-data/6-31g-d.json",
  "./basis-data/6-31g-dp.json",
  "./basis-data/6-31+g-d.json",
  "./basis-data/6-311++g-dp.json",
  "./basis-data/cc-pvdz.json",
  "./basis-data/cc-pvtz.json",
  "./basis-data/aug-cc-pvdz.json",
  "./basis-data/aug-cc-pvtz.json",
  "./basis-data/aug-cc-pvqz.json",
  "./basis-data/def2-svp.json",
  "./basis-data/def2-tzvp.json",
  "./basis-data/def2-tzvpp.json",
  "./basis-data/sto-3g.json",
  "./basis-data/cc-pvdz-rifit.json",
  "./basis-data/def2-svp-rifit.json",
  "./basis-data/def2-tzvp-rifit.json",
  "./basis-data/def2-universal-jfit.json",
  "./basis-data/def2-universal-jkfit.json",
  "./basis-data/provenance.json",
  "./openchemlib-9.21.0/openchemlib.js",
  "./openchemlib-9.21.0/resources.json",
];

/** Ensure COOP/COEP/CORP headers survive Cache API round-trips so offline
 * installed PWAs keep SharedArrayBuffer / WASM-MT pthreads enabled. */
function withIsolationHeaders(response) {
  if (!response || response.type === "opaque" || response.status === 0) return response;
  const headers = new Headers(response.headers);
  if (!headers.has("Cross-Origin-Opener-Policy")) {
    headers.set("Cross-Origin-Opener-Policy", "same-origin");
  }
  if (!headers.has("Cross-Origin-Embedder-Policy")) {
    headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  }
  if (!headers.has("Cross-Origin-Resource-Policy")) {
    headers.set("Cross-Origin-Resource-Policy", "same-origin");
  }
  return new Response(response.body, {
    status: response.status,
    statusText: response.statusText,
    headers,
  });
}

function isVersionedEngineAsset(pathname) {
  return /\/engine\/[a-f0-9]{64}\//.test(pathname);
}

/** Always-fresh entry points & manifests use network-first with `cache: "no-cache"`
 * so online users immediately discover new deployments instead of staying pinned. */
function isNetworkFirstAsset(pathname) {
  return pathname.endsWith("/") ||
    pathname.endsWith("/index.html") ||
    pathname.endsWith("/engine-manifest.json") ||
    pathname.endsWith("/manifest.webmanifest") ||
    /\/wasm-size(?:-mt)?\.json$/.test(pathname) ||
    /\/generativeqc_web(?:_mt)?\.(?:wasm|mjs)$/.test(pathname);
}

async function precacheShell() {
  const cache = await caches.open(SHELL_CACHE_NAME);
  // Precache each asset individually so an optional missing file (e.g. dev vs
  // packaged layouts) never aborts Service Worker installation.
  await Promise.allSettled(SHELL_ASSETS.map(async asset => {
    try {
      const response = await fetch(asset, {cache: "no-cache"});
      if (response.ok) {
        await cache.put(asset, withIsolationHeaders(response));
      }
    } catch {
      // Skip offline/unavailable optional assets cleanly.
    }
  }));
}

/** Remove all obsolete shell caches (e.g. older `generativeqc-shell-*` versions)
 * while preserving the active shell cache and `generativeqc-wasm-v1`. */
async function cleanupObsoleteCaches(cacheStorage = caches) {
  const names = await cacheStorage.keys();
  const removed = [];
  await Promise.all(names.map(async name => {
    if (!PRESERVED_CACHES.has(name)) {
      if (await cacheStorage.delete(name)) removed.push(name);
    }
  }));
  return removed;
}

async function matchAcrossCaches(request) {
  const wasmCache = await caches.open(WASM_CACHE_NAME);
  const fromWasm = await wasmCache.match(request, {ignoreSearch: false});
  if (fromWasm) return withIsolationHeaders(fromWasm);
  const shellCache = await caches.open(SHELL_CACHE_NAME);
  const fromShell = await shellCache.match(request, {ignoreSearch: true});
  if (fromShell) return withIsolationHeaders(fromShell);
  return null;
}

async function handleVersionedEngine(request) {
  const cached = await matchAcrossCaches(request);
  if (cached) return cached;
  const response = await fetch(request);
  if (response.ok) {
    const cache = await caches.open(WASM_CACHE_NAME);
    cache.put(request, withIsolationHeaders(response.clone())).catch(() => {});
  }
  return withIsolationHeaders(response);
}

async function handleNetworkFirst(request) {
  const url = new URL(request.url);
  const targetCacheName = /\/generativeqc_web(?:_mt)?\.(?:wasm|mjs)$/.test(url.pathname)
    ? WASM_CACHE_NAME
    : SHELL_CACHE_NAME;
  const cache = await caches.open(targetCacheName);
  try {
    // Revalidate entry points & manifests against the origin so deployed updates
    // are never masked by the browser's HTTP cache.
    const response = await fetch(request.url, {cache: "no-cache", credentials: "same-origin"});
    if (response.ok) {
      cache.put(request, withIsolationHeaders(response.clone())).catch(() => {});
    }
    return withIsolationHeaders(response);
  } catch (error) {
    const cached = await matchAcrossCaches(request);
    if (cached) return cached;
    if (request.mode === "navigate") {
      const shellCache = await caches.open(SHELL_CACHE_NAME);
      const fallback = await shellCache.match("./index.html", {ignoreSearch: true});
      if (fallback) return withIsolationHeaders(fallback);
    }
    throw error;
  }
}

async function handleStaleWhileRevalidate(request) {
  const cache = await caches.open(SHELL_CACHE_NAME);
  const cached = await cache.match(request, {ignoreSearch: true});
  const networkPromise = fetch(request.url, {cache: "no-cache", credentials: "same-origin"}).then(response => {
    if (response.ok) {
      cache.put(request, withIsolationHeaders(response.clone())).catch(() => {});
    }
    return withIsolationHeaders(response);
  }).catch(() => null);
  if (cached) return withIsolationHeaders(cached);
  const networkResponse = await networkPromise;
  if (networkResponse) return networkResponse;
  return new Response("Offline", {status: 503, statusText: "Offline"});
}

if (typeof self !== "undefined" && typeof self.addEventListener === "function") {
  self.addEventListener("install", event => {
    event.waitUntil(precacheShell().then(() => self.skipWaiting?.()));
  });

  self.addEventListener("activate", event => {
    event.waitUntil((async () => {
      await cleanupObsoleteCaches();
      await self.clients?.claim?.();
    })());
  });

  self.addEventListener("message", event => {
    if (event.data?.type === "SKIP_WAITING") {
      self.skipWaiting?.();
      return;
    }
    if (event.data?.type === "GET_VERSION") {
      event.ports?.[0]?.postMessage({version: CACHE_VERSION, cacheName: SHELL_CACHE_NAME});
    }
  });

  self.addEventListener("fetch", event => {
    const {request} = event;
    if (request.method !== "GET") return;
    const url = new URL(request.url);
    if (url.origin !== self.location.origin) return;
    if (isVersionedEngineAsset(url.pathname)) {
      event.respondWith(handleVersionedEngine(request));
    } else if (isNetworkFirstAsset(url.pathname)) {
      event.respondWith(handleNetworkFirst(request));
    } else {
      event.respondWith(handleStaleWhileRevalidate(request));
    }
  });
}

// Expose pure helpers for Node unit testing when loaded outside ServiceWorkerGlobalScope.
if (typeof globalThis !== "undefined") {
  globalThis.__gqcSwTestHooks = {
    CACHE_VERSION,
    SHELL_CACHE_PREFIX,
    SHELL_CACHE_NAME,
    WASM_CACHE_NAME,
    SHELL_ASSETS,
    withIsolationHeaders,
    isVersionedEngineAsset,
    isNetworkFirstAsset,
    cleanupObsoleteCaches,
  };
}
