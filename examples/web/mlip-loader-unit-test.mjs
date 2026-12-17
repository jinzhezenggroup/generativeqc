import assert from "node:assert/strict";
import {readdir, readFile} from "node:fs/promises";
import path from "node:path";
import {
  ANGSTROM_PER_BOHR,
  MLIP_REGISTRY,
  buildMlipCatalogEntries,
  clearMlipCache,
  findCachedMlipModelId,
  getMlipPreset,
  instantiateMlipRuntime,
  isMlipMethod,
  loadCachedMlipBundle,
  loadMlipBundleFromFiles,
  loadMlipBundleFromMirrors,
  loadMlipBundleFromUrl,
  resolveMlipMirrorUrl,
  runLbfgsOptimization,
  runMlipJob,
  runNumericalVibrations,
  selectFastestMlipMirror,
  sha256Hex,
  validateMlipManifest,
} from "./mlip-loader.mjs";
import {
  chooseMethod,
  formatMethodLabel,
  groupMethods,
  isBuiltinBasisMethod,
  methodCategory,
  organizeMethods,
} from "./methods.mjs";
import {buildCitationLogLines, buildCitationMetadata, usesMlipMethod} from "./citation.mjs";
import {makeJobLog} from "./job-log.mjs";

const enc = new TextEncoder();

// 1. Registry, method categorization, and citation integration.
assert.ok(MLIP_REGISTRY.length >= 3);
assert.equal(isMlipMethod("dpa4-nano-omol25"), true);
assert.equal(isMlipMethod("pbe"), false);
assert.equal(isBuiltinBasisMethod("dpa4-nano-omol25"), true);
assert.equal(formatMethodLabel("dpa4-nano-omol25"), "DPA4-Nano (OMol25)");
assert.equal(usesMlipMethod("dpa4-nano-omol25"), true);
assert.equal(usesMlipMethod("pbe"), false);

const grouped = groupMethods([
  {name: "pbe-rks", cpu: true, cuda: false, dft: true, forces: true, basis: "", reason: ""},
  ...buildMlipCatalogEntries(),
]);
const nanoGroup = grouped.get("dpa4-nano-omol25");
assert.ok(nanoGroup);
assert.equal(methodCategory(nanoGroup, chooseMethod(nanoGroup, 1)), "mlip");
assert.equal(chooseMethod(nanoGroup, 2)?.cpu, true, "MLIP models must support arbitrary spin multiplicities");
const organized = organizeMethods(grouped, 1, "", "en");
assert.deepEqual(
  organized.buckets.mlip.map(item => item.group.id),
  ["dpa4-nano-omol25", "dpa4-mini-omol25", "dpa4-neo-omol25"],
);

const mlipMeta = buildCitationMetadata({method: "dpa4-nano-omol25"});
assert.ok(mlipMeta.related?.some(entry => entry.component.includes("DPA4-OMol")));
assert.ok(buildCitationLogLines({method: "dpa4-nano-omol25"}).some(line => line.includes("OMol25")));

// 2. Mirror URL validation (HTTPS anywhere, HTTP only on loopback).
const nanoPreset = getMlipPreset("dpa4-nano-omol25");
assert.ok(resolveMlipMirrorUrl(nanoPreset, "huggingface").startsWith("https://huggingface.co/jinzhezenggroup/DPA4-OMol-WASM/"));
assert.ok(resolveMlipMirrorUrl(nanoPreset, "modelscope").startsWith("https://modelscope.cn/models/jzzeng/DPA4-OMol-WASM/"));
assert.ok(resolveMlipMirrorUrl(nanoPreset, "hf-mirror").startsWith("https://hf-mirror.com/jinzhezenggroup/DPA4-OMol-WASM/"));
assert.equal(resolveMlipMirrorUrl(nanoPreset, "custom", "http://127.0.0.1:8080/bundle/"), "http://127.0.0.1:8080/bundle");
assert.throws(() => resolveMlipMirrorUrl(nanoPreset, "custom", "http://evil.example/bundle"), /HTTPS/);
assert.throws(() => resolveMlipMirrorUrl(nanoPreset, "custom", ""), /empty/);

// 3. Manifest validation, sharded remote fetch + Cache API hit + tamper rejection.
const wasmBytes = enc.encode("fake-wasm-binary-payload-v1");
const glueBytes = enc.encode("export default async function () { return {}; }\n");
const shard0 = enc.encode("weight-shard-000-data");
const shard1 = enc.encode("weight-shard-001-more-data");
const fullWeights = new Uint8Array(shard0.byteLength + shard1.byteLength);
fullWeights.set(shard0, 0);
fullWeights.set(shard1, shard0.byteLength);

const validManifest = {
  format: "gqc-mlip-wasm-v1",
  model_id: "dpa4-nano-omol25",
  display_name: "DPA4-Nano (OMol25)",
  architecture: "dpa4",
  wasm: {
    file: "dpa4-nano-omol25.wasm",
    bytes: wasmBytes.byteLength,
    sha256: await sha256Hex(wasmBytes),
    js_glue: "dpa4-nano-omol25.mjs",
    js_bytes: glueBytes.byteLength,
    js_sha256: await sha256Hex(glueBytes),
  },
  weights: {
    dtype: "float32",
    total_bytes: fullWeights.byteLength,
    sha256: await sha256Hex(fullWeights),
    shards: [
      {file: "weights-000.bin", bytes: shard0.byteLength, sha256: await sha256Hex(shard0)},
      {file: "weights-001.bin", bytes: shard1.byteLength, sha256: await sha256Hex(shard1)},
    ],
  },
};
assert.equal(validateMlipManifest(validManifest).model_id, "dpa4-nano-omol25");
assert.throws(
  () => validateMlipManifest({...validManifest, wasm: {...validManifest.wasm, file: "../escape.wasm"}}),
  /Invalid MLIP manifest wasm/,
);
assert.throws(
  () => validateMlipManifest({...validManifest, weights: {...validManifest.weights, total_bytes: 9999}}),
  /shards sum/,
);

const mockFiles = new Map([
  ["manifest.json", enc.encode(JSON.stringify(validManifest))],
  ["dpa4-nano-omol25.wasm", wasmBytes],
  ["dpa4-nano-omol25.mjs", glueBytes],
  ["weights-000.bin", shard0],
  ["weights-001.bin", shard1],
]);

// In-memory CacheStorage mock.
const cacheStore = new Map();
const mockCaches = {
  async open(name) {
    if (!cacheStore.has(name)) cacheStore.set(name, new Map());
    const bucket = cacheStore.get(name);
    return {
      async match(key) {
        const entry = bucket.get(key);
        return entry ? new Response(entry) : undefined;
      },
      async put(key, response) {
        bucket.set(key, new Uint8Array(await response.arrayBuffer()));
      },
      async delete(key) {
        return bucket.delete(key);
      },
    };
  },
  async delete(name) {
    return cacheStore.delete(name);
  },
};

let networkFetches = 0;
const mockFetch = async url => {
  networkFetches += 1;
  const name = url.split("/").pop();
  const payload = mockFiles.get(name);
  if (!payload) return new Response("not found", {status: 404});
  return new Response(payload, {status: 200});
};

const progressStages = [];
assert.equal(await findCachedMlipModelId({caches: mockCaches}), null, "empty cache must return null");
const firstLoad = await loadMlipBundleFromUrl("https://models.example/dpa4-nano", {
  fetch: mockFetch,
  caches: mockCaches,
  onProgress: evt => progressStages.push(evt.stage),
});
assert.equal(firstLoad.cacheHit, false);
assert.equal(networkFetches, 5, "first load fetches manifest + wasm + glue + 2 shards");
assert.deepEqual(firstLoad.weightsBytes, fullWeights);
assert.ok(progressStages.includes("manifest") && progressStages.includes("download") && progressStages.includes("verify"));

// Offline cache inspection and zero-network bundle loading after initial fetch.
assert.equal(await findCachedMlipModelId({caches: mockCaches}), "dpa4-nano-omol25");
const offlineCachedBundle = await loadCachedMlipBundle("dpa4-nano-omol25", {caches: mockCaches});
assert.ok(offlineCachedBundle, "cached bundle must load offline with zero network requests");
assert.equal(offlineCachedBundle.cacheHit, true);
assert.equal(offlineCachedBundle.sourceUrl, "cache");
assert.deepEqual(offlineCachedBundle.weightsBytes, fullWeights);

// Priority order: if dpa4-neo-omol25 is also cached, findCachedMlipModelId prefers Neo over Nano.
const neoManifest = {
  ...validManifest,
  model_id: "dpa4-neo-omol25",
  display_name: "DPA4-Neo (OMol25)",
};
const neoMockFiles = new Map([
  ...mockFiles,
  ["manifest.json", enc.encode(JSON.stringify(neoManifest))],
]);
await loadMlipBundleFromUrl("https://models.example/dpa4-neo", {
  fetch: async url => new Response(neoMockFiles.get(url.split("/").pop()), {status: 200}),
  caches: mockCaches,
});
assert.equal(await findCachedMlipModelId({caches: mockCaches}), "dpa4-neo-omol25");

// Job log formatting for cached DPA4 pre-optimization vs GFN2-xTB fallback.
const cachedPreOptLog = makeJobLog(
  {method: "r2scan-3c-rks", basis: "def2-mtzvpp", charge: 0, multiplicity: 1, numbers: [8, 1, 1], coordinates: [0, 0, 0, 0, 0, 1, 0, 1, 0], optimize: true},
  {
    result: {
      energy: -76.4,
      iterations: 3,
      residual: 1e-4,
      optimized: true,
      coordinates: [0, 0, 0, 0, 0, 0.96, 0, 0.96, 0],
      wasmSeconds: 0.42,
      diagnostics: {
        electronicIterations: 9,
        geometryEvaluations: [[-76.4, 1e-4]],
        xtbPreOpt: {status: "completed", engine: "mlip", modelId: "dpa4-neo-omol25", label: "DPA4-Neo (cached)", steps: 6, maxForce: 2.1e-4, seconds: 0.08},
      },
    },
    duration: 0.45,
    state: "Converged",
  },
);
assert.match(cachedPreOptLog, /Stage 1 DPA4-Neo \(cached\) pre-optimization: completed in 6 steps/);

// Second load should only fetch manifest.json; every verified binary artifact hits Cache API!
networkFetches = 0;
const secondLoad = await loadMlipBundleFromUrl("https://mirror2.example/dpa4-nano", {
  fetch: mockFetch,
  caches: mockCaches,
});
assert.equal(secondLoad.cacheHit, true, "content-addressed cache must hit even across mirrors");
assert.equal(networkFetches, 1, "only manifest.json should be fetched on cache hit");

// Clearing cache removes stored artifacts.
assert.equal(await clearMlipCache(mockCaches), true);
assert.equal(await findCachedMlipModelId({caches: mockCaches}), null);
assert.equal(await loadCachedMlipBundle("dpa4-nano-omol25", {caches: mockCaches}), null);

// Tampered shard must be rejected by SHA-256 verification.
const tamperedFiles = new Map(mockFiles);
const badShard = new Uint8Array(shard1);
badShard[0] ^= 0xff;
tamperedFiles.set("weights-001.bin", badShard);
await assert.rejects(
  loadMlipBundleFromUrl("https://models.example/dpa4-nano", {
    fetch: async url => new Response(tamperedFiles.get(url.split("/").pop()), {status: 200}),
    caches: mockCaches,
  }),
  /SHA-256 verification failed/,
);

// Offline local bundle loading.
const localBundle = await loadMlipBundleFromFiles(Object.fromEntries(mockFiles));
assert.equal(localBundle.sourceUrl, "local");
assert.deepEqual(localBundle.weightsBytes, fullWeights);

// 4. L-BFGS optimizer & harmonic vibrational frequency oracle (analytic H2 spring).
const kHarmonic = 0.35; // Eh / Bohr^2
const rEqBohr = 1.4;
const harmonicEval = coordsBohr => {
  const dx = coordsBohr[3] - coordsBohr[0];
  const dy = coordsBohr[4] - coordsBohr[1];
  const dz = coordsBohr[5] - coordsBohr[2];
  const r = Math.hypot(dx, dy, dz);
  const diff = r - rEqBohr;
  const energy = 0.5 * kHarmonic * diff * diff;
  const fMag = -kHarmonic * diff / r;
  return {
    energy,
    forces: [-fMag * dx, -fMag * dy, -fMag * dz, fMag * dx, fMag * dy, fMag * dz],
  };
};

const opt = runLbfgsOptimization([0, 0, 0, 0, 0, 1.9], harmonicEval, {maxOptSteps: 50, optForceTol: 1e-8});
assert.equal(opt.converged, true);
assert.ok(opt.evaluationsList.length >= 2);
const rFinal = Math.hypot(
  opt.coordinates[3] - opt.coordinates[0],
  opt.coordinates[4] - opt.coordinates[1],
  opt.coordinates[5] - opt.coordinates[2],
);
assert.ok(Math.abs(rFinal - rEqBohr) < 1e-6, `L-BFGS converged bond length ${rFinal} vs ${rEqBohr}`);

const vib = runNumericalVibrations([1, 1], opt.coordinates, harmonicEval, {temperatureK: 298.15});
assert.equal(vib.modeCount, 1, "linear diatomic has 3N-5 = 1 vibrational mode");
assert.equal(vib.rigidCount, 5);
assert.equal(vib.stationary, true);
assert.equal(vib.imaginaryCount, 0);
assert.ok(vib.asymmetry < 1e-9);
assert.ok(vib.thermo && vib.thermo.zpeKJMol > 0);
assert.equal(vib.modes[0].displacements.length, 6);
const muH2 = 1.007825032 / 2;
const expectedFreqCm1 = Math.sqrt(kHarmonic / muH2) * 5140.48714376;
assert.ok(
  Math.abs(vib.modes[0].frequencyCm1 - expectedFreqCm1) < 1e-3,
  `Harmonic freq ${vib.modes[0].frequencyCm1} vs analytic ${expectedFreqCm1}`,
);

// 5. Optional live real-WASM DPA4-OMol verification when GQC_MLIP_BUNDLE_DIR is set.
if (process.env.GQC_MLIP_BUNDLE_DIR) {
  const dir = process.env.GQC_MLIP_BUNDLE_DIR;
  const entries = await readdir(dir);
  const fileMap = {};
  for (const name of entries) {
    if (/\.(json|wasm|mjs|bin)$/.test(name)) {
      fileMap[name] = new Uint8Array(await readFile(path.join(dir, name)));
    }
  }
  const bundle = await loadMlipBundleFromFiles(fileMap);
  const runtime = await instantiateMlipRuntime(bundle);
  try {
    // Distorted water molecule (in Angstroms).
    const job = {
      method: "dpa4-nano-omol25",
      basis: "",
      charge: 0,
      multiplicity: 1,
      numbers: [8, 1, 1],
      coordinates: [0, 0.12, 0, -0.82, -0.50, 0, 0.82, -0.50, 0],
      optimize: true,
      withForces: true,
      vibrationTemperature: 298.15,
      solverOptions: {maxOptSteps: 30, optForceTolerance: 5e-4},
    };
    const res = runMlipJob(runtime, job);
    assert.equal(res.optimized, true);
    assert.ok(Number.isFinite(res.energy) && res.energy < -70, `Unexpected H2O energy: ${res.energy}`);
    assert.ok(res.residual < 5e-4, `DPA4 H2O opt residual ${res.residual} did not converge`);
    const oh1 = Math.hypot(
      res.coordinates[3] - res.coordinates[0],
      res.coordinates[4] - res.coordinates[1],
      res.coordinates[5] - res.coordinates[2],
    );
    assert.ok(oh1 > 0.90 && oh1 < 1.02, `Unexpected optimized O-H bond length: ${oh1} A`);
    assert.equal(res.vibrations?.modeCount, 3, "H2O must have 3 vibrational modes");
    assert.equal(res.vibrations?.imaginaryCount, 0, "Optimized H2O must have 0 imaginary frequencies");
    const freqs = res.vibrations.modes.map(m => m.frequencyCm1);
    assert.ok(freqs[0] > 1400 && freqs[0] < 1850, `Unexpected H2O bend frequency: ${freqs[0]} cm^-1`);
    assert.ok(freqs[1] > 3400 && freqs[2] > 3500, `Unexpected H2O stretch frequencies: ${freqs.join(", ")} cm^-1`);
    const log = makeJobLog(job, {result: res, duration: res.wasmSeconds, state: "Converged"});
    assert.match(log, /MLIP WASM bundle:/);
    assert.match(log, /OMol25/);
    console.log(
      `Live DPA4-Nano WASM test passed: E=${res.energy.toFixed(6)} Eh, r(OH)=${oh1.toFixed(4)} A, ` +
      `freqs=[${freqs.map(f => f.toFixed(1)).join(", ")}] cm^-1`,
    );
  } finally {
    runtime.destroy();
  }
}

// 7. Auto fastest-mirror probing: fastest valid mirror wins, losers are aborted, mid-transfer falls back.
{
  const abortedUrls = [];
  const delay = (ms, signal) => new Promise((resolve, reject) => {
    const t = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => {
      clearTimeout(t);
      reject(new DOMException("Aborted", "AbortError"));
    }, {once: true});
  });
  const raceFetch = async (url, init = {}) => {
    if (url.includes("huggingface.co")) {
      init.signal?.addEventListener("abort", () => abortedUrls.push(url), {once: true});
      await delay(150, init.signal);
    } else if (url.includes("hf-mirror.com")) {
      return new Response("gateway error", {status: 502});
    } else if (url.includes("modelscope.cn")) {
      await delay(5, init.signal);
    }
    const name = url.split("/").pop();
    const bytes = mockFiles.get(name);
    if (!bytes) return new Response("not found", {status: 404});
    return new Response(bytes, {status: 200});
  };
  const winner = await selectFastestMlipMirror(nanoPreset, {fetch: raceFetch, timeoutMs: 2000});
  assert.equal(winner.mirror, "modelscope", "Fastest valid mirror must win over slow and 502 mirrors");
  assert.ok(abortedUrls.some(u => u.includes("huggingface.co")), "Losing slow probe must be aborted immediately");

  // Full auto load: fails on winner's weights shard -> seamlessly falls back to huggingface.
  const fetchedMirrors = [];
  const fallbackFetch = async (url, init = {}) => {
    const isMs = url.includes("modelscope.cn");
    const isHf = url.includes("huggingface.co");
    if (isHf && url.endsWith("/manifest.json")) {
      await delay(30, init.signal);
    } else if (url.includes("hf-mirror.com")) {
      return new Response("unavailable", {status: 503});
    }
    if (isMs && url.endsWith("weights-000.bin")) {
      fetchedMirrors.push("modelscope-fail");
      return new Response("truncated", {status: 500});
    }
    const name = url.split("/").pop();
    if (name === "weights-000.bin") fetchedMirrors.push(isHf ? "huggingface-ok" : "other");
    const bytes = mockFiles.get(name);
    if (!bytes) return new Response("not found", {status: 404});
    return new Response(bytes, {status: 200});
  };
  const autoRes = await loadMlipBundleFromMirrors(nanoPreset, {
    mirror: "auto",
    fetch: fallbackFetch,
    caches: null,
  });
  assert.equal(autoRes.mirror, "huggingface");
  assert.deepEqual(fetchedMirrors, ["modelscope-fail", "huggingface-ok"]);
}

console.log("mlip-loader-unit-test passed");
