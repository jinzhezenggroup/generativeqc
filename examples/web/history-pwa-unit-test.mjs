import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import vm from "node:vm";
import {fileURLToPath} from "node:url";

import {
  computeHillFormula,
  createHistoryStore,
  normalizeFormulaSearch,
  sanitizeResultSnapshot,
} from "./history-store.mjs";
import {
  SW_RELOAD_GUARD_KEY,
  decideSwUpdateAction,
  readReloadGuard,
  writeReloadGuard,
} from "./pwa-update.mjs";
import {translations} from "./i18n.mjs";

const webDir = path.dirname(fileURLToPath(import.meta.url));

async function testHistoryStore() {
  assert.equal(computeHillFormula([8, 1, 1]), "H₂O");
  assert.equal(computeHillFormula([6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1]), "C₆H₆");
  assert.equal(computeHillFormula([6, 6, 8, 1, 1, 1, 1, 1, 1]), "C₂H₆O");
  assert.equal(computeHillFormula([]), "");

  assert.equal(normalizeFormulaSearch("H₂O · r²SCAN-3c"), "h2o · r2scan-3c");
  assert.equal(normalizeFormulaSearch("ωB97M-V"), "wb97m-v");

  const bulky = {
    energy: -76.38542,
    numbers: [8, 1, 1],
    coordinates: [0, 0, 0, 0.75, 0.58, 0, -0.75, 0.58, 0],
    forces: new Float64Array([0, 0, 0, 0.001, -0.001, 0, -0.001, -0.001, 0]),
    values: new Float32Array(200000),
    densityVolume: {values: new Float32Array(128000)},
    cube: {values: new Float32Array(64000)},
    basisData: {huge: true},
    orbitals: {
      canSample: true,
      channels: [{energies: [-20.5, -1.3, -0.6, -0.5, -0.4, 0.2], occupations: [2, 2, 2, 2, 2, 0]}],
    },
    properties: {
      dipoleNormDebye: 1.85,
      mullikenCharges: [-0.62, 0.31, 0.31],
    },
  };
  const sanitized = sanitizeResultSnapshot(bulky);
  assert.equal(sanitized.energy, -76.38542);
  assert.equal(sanitized.values, undefined);
  assert.equal(sanitized.densityVolume, undefined);
  assert.equal(sanitized.cube, undefined);
  assert.equal(sanitized.basisData, undefined);
  assert.equal(sanitized.orbitals.canSample, false);
  assert.equal(sanitized.orbitals.channels[0].energies.length, 6);
  assert.deepEqual(sanitized.properties.mullikenCharges, [-0.62, 0.31, 0.31]);
  assert.equal(sanitized.forces.length, 9);

  // Explicit null indexedDB verifies the graceful in-memory fallback used in Node & private mode.
  const store = createHistoryStore({indexedDB: null, maxRecords: 3});
  assert.equal(store.isMemoryFallback(), true);

  const first = await store.save({
    numbers: [8, 1, 1],
    method: "r2scan-3c",
    basis: null,
    energy: -76.41,
    createdAt: 1000,
    xyz: "3\nwater\nO 0 0 0\nH 0.75 0.58 0\nH -0.75 0.58 0\n",
    resultSnapshot: bulky,
    jobLogEntry: "log-1",
  });
  assert.equal(first.formula, "H₂O");
  assert.match(first.title, /H₂O/);
  assert.equal(first.resultSnapshot.values, undefined);

  const second = await store.save({
    numbers: [6, 1, 1, 1, 1],
    method: "rpbe",
    basis: "def2-svp",
    energy: -40.48,
    createdAt: 2000,
    xyz: "5\nmethane\nC 0 0 0\nH 0.6 0.6 0.6\nH -0.6 -0.6 0.6\nH -0.6 0.6 -0.6\nH 0.6 -0.6 -0.6\n",
  });
  const third = await store.save({
    numbers: [7, 1, 1, 1],
    method: "rhf",
    basis: "sto-3g",
    energy: -55.45,
    createdAt: 3000,
    xyz: "4\nammonia\nN 0 0 0\nH 0.9 0 0\nH -0.4 0.8 0\nH -0.4 -0.8 0\n",
  });

  const listed = await store.list();
  assert.deepEqual(listed.map(r => r.id), [third.id, second.id, first.id]);

  // Search supports ASCII "H2O" matching Unicode subscript "H₂O" and method/basis filters.
  assert.equal((await store.search("H2O")).length, 1);
  assert.equal((await store.search("def2-svp")).length, 1);
  assert.equal((await store.search("r2scan")).length, 1);
  assert.equal((await store.search("nonexistent")).length, 0);

  const renamed = await store.rename(first.id, "Water benchmark run");
  assert.equal(renamed.title, "Water benchmark run");
  assert.equal((await store.get(first.id)).title, "Water benchmark run");
  assert.equal((await store.search("benchmark")).length, 1);

  // Capacity pruning enforces maxRecords=3 (saving a 4th drops the oldest).
  await store.save({
    numbers: [1, 1],
    method: "gfn2-xtb",
    basis: null,
    energy: -0.98,
    createdAt: 4000,
    xyz: "2\nH2\nH 0 0 0\nH 0 0 0.74\n",
  });
  const pruned = await store.list();
  assert.equal(pruned.length, 3);

  const exported = JSON.parse(await store.exportAllJson());
  assert.equal(exported.schema, 1);
  assert.equal(exported.count, 3);
  assert.equal(exported.records.length, 3);

  assert.equal(await store.remove(third.id), true);
  assert.equal((await store.list()).length, 2);

  await store.clear();
  assert.equal((await store.list()).length, 0);
}

function testManifestAndAssets() {
  const manifestPath = path.join(webDir, "manifest.webmanifest");
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  assert.equal(manifest.name, "GenerativeQC Workbench");
  assert.equal(manifest.short_name, "GenerativeQC");
  assert.equal(manifest.display, "standalone");
  assert.equal(manifest.start_url, "./");
  assert.equal(manifest.scope, "./");
  assert.equal(manifest.theme_color, "#1e4026");
  assert.equal(manifest.background_color, "#f4f7f1");
  assert.ok(Array.isArray(manifest.icons) && manifest.icons.length >= 3);

  for (const icon of manifest.icons) {
    const iconPath = path.join(webDir, icon.src);
    assert.ok(fs.existsSync(iconPath), `Missing manifest icon: ${icon.src}`);
    const bytes = fs.readFileSync(iconPath);
    assert.ok(bytes.length > 100, `Icon too small: ${icon.src}`);
    if (icon.type === "image/png") {
      // Standard PNG signature: 89 50 4E 47 0D 0A 1A 0A.
      assert.deepEqual([...bytes.subarray(0, 8)], [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
    }
  }

  const cmake = fs.readFileSync(path.join(webDir, "CMakeLists.txt"), "utf8");
  for (const asset of [
    "history-store.mjs",
    "pwa-update.mjs",
    "manifest.webmanifest",
    "sw.js",
    "__GQC_SW_VERSION__",
    "icon.svg",
    "icon-192.png",
    "icon-512.png",
  ]) {
    assert.ok(cmake.includes(asset), `CMakeLists.txt must package/stamp ${asset}`);
  }

  const headers = fs.readFileSync(path.join(webDir, "_headers"), "utf8");
  assert.match(headers, /\/sw\.js\s+Cache-Control:\s*no-cache/);
  assert.match(headers, /\/manifest\.webmanifest\s+Cache-Control:\s*no-cache/);

  const packagePages = fs.readFileSync(path.join(webDir, "package-pages.py"), "utf8");
  assert.match(packagePages, /SW_BUILD_VERSION/);

  const appSource = fs.readFileSync(path.join(webDir, "app.mjs"), "utf8");
  assert.match(appSource, /updateViaCache:\s*"none"/);
}

async function testServiceWorkerHooks() {
  const swSource = fs.readFileSync(path.join(webDir, "sw.js"), "utf8");
  const listeners = new Map();
  let skipWaitingCalled = 0;
  let claimCalled = 0;
  const mockCacheNames = new Set([
    "generativeqc-shell-old111",
    "generativeqc-shell-v1",
    "generativeqc-shell-dev",
    "generativeqc-wasm-v1",
  ]);
  const mockCaches = {
    keys: async () => [...mockCacheNames],
    delete: async name => mockCacheNames.delete(name),
    open: async () => ({
      put: async () => {},
      match: async () => null,
      keys: async () => [],
    }),
  };
  const sandbox = {
    self: {
      addEventListener: (event, fn) => listeners.set(event, fn),
      skipWaiting: () => { skipWaitingCalled += 1; return Promise.resolve(); },
      clients: {claim: () => { claimCalled += 1; return Promise.resolve(); }},
    },
    Headers,
    Response,
    URL,
    caches: mockCaches,
    fetch: () => Promise.reject(new Error("no network in unit test")),
  };
  sandbox.globalThis = sandbox;
  vm.runInNewContext(swSource, sandbox, {filename: "sw.js"});

  const hooks = sandbox.__gqcSwTestHooks;
  assert.ok(hooks, "sw.js should export test hooks");
  assert.equal(hooks.SHELL_CACHE_PREFIX, "generativeqc-shell-");
  assert.equal(hooks.SHELL_CACHE_NAME, "generativeqc-shell-dev");
  assert.equal(hooks.WASM_CACHE_NAME, "generativeqc-wasm-v1");
  assert.ok(listeners.has("install"));
  assert.ok(listeners.has("activate"));
  assert.ok(listeners.has("message"));
  assert.ok(listeners.has("fetch"));

  // Verify install invokes skipWaiting and activate prunes obsolete shell caches + calls clients.claim.
  let waitPromise = null;
  listeners.get("install")({waitUntil: p => { waitPromise = p; }});
  await waitPromise;
  assert.equal(skipWaitingCalled, 1, "install should call skipWaiting()");

  listeners.get("activate")({waitUntil: p => { waitPromise = p; }});
  await waitPromise;
  assert.equal(claimCalled, 1, "activate should call clients.claim()");
  assert.equal(mockCacheNames.has("generativeqc-shell-old111"), false, "obsolete shell cache must be pruned");
  assert.equal(mockCacheNames.has("generativeqc-shell-v1"), false, "superseded shell cache must be pruned");
  assert.equal(mockCacheNames.has("generativeqc-shell-dev"), true, "active shell cache must be preserved");
  assert.equal(mockCacheNames.has("generativeqc-wasm-v1"), true, "WASM shard cache must be preserved");

  // Verify SKIP_WAITING and GET_VERSION message handlers.
  listeners.get("message")({data: {type: "SKIP_WAITING"}});
  assert.equal(skipWaitingCalled, 2, "SKIP_WAITING message should call skipWaiting()");
  let versionReply = null;
  listeners.get("message")({
    data: {type: "GET_VERSION"},
    ports: [{postMessage: msg => { versionReply = msg; }}],
  });
  assert.equal(versionReply?.version, "dev");
  assert.equal(versionReply?.cacheName, "generativeqc-shell-dev");

  const plain = new Response("ok", {status: 200, headers: {"Content-Type": "text/plain"}});
  const isolated = hooks.withIsolationHeaders(plain);
  assert.equal(isolated.headers.get("Cross-Origin-Opener-Policy"), "same-origin");
  assert.equal(isolated.headers.get("Cross-Origin-Embedder-Policy"), "require-corp");
  assert.equal(isolated.headers.get("Cross-Origin-Resource-Policy"), "same-origin");
  assert.equal(isolated.headers.get("Content-Type"), "text/plain");

  const hash = "a".repeat(64);
  assert.equal(hooks.isVersionedEngineAsset(`/engine/${hash}/part-00`), true);
  assert.equal(hooks.isVersionedEngineAsset("/app.mjs"), false);
  assert.equal(hooks.isNetworkFirstAsset("/"), true);
  assert.equal(hooks.isNetworkFirstAsset("/index.html"), true);
  assert.equal(hooks.isNetworkFirstAsset("/engine-manifest.json"), true);
  assert.equal(hooks.isNetworkFirstAsset("/manifest.webmanifest"), true);
  assert.equal(hooks.isNetworkFirstAsset("/generativeqc_web_mt.wasm"), true);
  assert.equal(hooks.isNetworkFirstAsset("/style.css"), false);
}

function testSafePwaAutoUpgradeLogic() {
  // First-ever SW activation must never trigger a reload.
  assert.equal(decideSwUpdateAction({
    hadInitialController: false,
    isBusy: false,
    nextVersion: "abc123def456",
  }), "ignore");

  // Replacing an older controller while idle reloads automatically once.
  assert.equal(decideSwUpdateAction({
    hadInitialController: true,
    isBusy: false,
    nextVersion: "abc123def456",
    lastReloadRecord: null,
    nowMs: 100_000,
  }), "reload");

  // Active calculation must NEVER be interrupted; show non-blocking banner instead.
  assert.equal(decideSwUpdateAction({
    hadInitialController: true,
    isBusy: true,
    nextVersion: "abc123def456",
    lastReloadRecord: null,
    nowMs: 100_000,
  }), "banner");

  // Loop guard: same stamped version already reloaded -> banner, never loop.
  assert.equal(decideSwUpdateAction({
    hadInitialController: true,
    isBusy: false,
    nextVersion: "abc123def456",
    lastReloadRecord: {version: "abc123def456", timestamp: 10_000},
    nowMs: 100_000,
  }), "banner");

  // Loop guard: rapid reload within cooldown window -> banner, never loop.
  assert.equal(decideSwUpdateAction({
    hadInitialController: true,
    isBusy: false,
    nextVersion: "fff999eee888",
    lastReloadRecord: {version: "abc123def456", timestamp: 95_000},
    nowMs: 100_000,
  }), "banner");

  // Storage round-trip helper.
  const storeMap = new Map();
  const mockStorage = {
    getItem: k => storeMap.get(k) ?? null,
    setItem: (k, v) => storeMap.set(k, v),
  };
  writeReloadGuard(mockStorage, "v123", 42_000);
  assert.ok(storeMap.has(SW_RELOAD_GUARD_KEY));
  assert.deepEqual(readReloadGuard(mockStorage), {version: "v123", timestamp: 42_000});
}

function testI18nParity() {
  const zhKeys = new Set(Object.keys(translations.zh));
  const enKeys = new Set(Object.keys(translations.en));
  const missingInEn = [...zhKeys].filter(k => !enKeys.has(k));
  const missingInZh = [...enKeys].filter(k => !zhKeys.has(k));
  assert.deepEqual(missingInEn, [], `Keys missing in en: ${missingInEn.join(", ")}`);
  assert.deepEqual(missingInZh, [], `Keys missing in zh: ${missingInZh.join(", ")}`);

  const leakedChinese = [];
  for (const [key, val] of Object.entries(translations.en)) {
    if (key === "langButton") continue; // Intentional language-switcher button ("中文").
    if (/[\u4e00-\u9fff]/.test(String(val))) {
      leakedChinese.push(`${key}: ${val}`);
    }
  }
  assert.deepEqual(leakedChinese, [], `Leaked CJK in English translations: ${leakedChinese.join("; ")}`);
}

await testHistoryStore();
testManifestAndAssets();
await testServiceWorkerHooks();
testSafePwaAutoUpgradeLogic();
testI18nParity();
console.log("history-pwa-unit-test: all assertions passed");
