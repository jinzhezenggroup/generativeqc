import assert from "node:assert/strict";
import {existsSync} from "node:fs";
import {readdir, readFile} from "node:fs/promises";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {
  ANGSTROM_PER_BOHR,
  MLIP_REGISTRY,
  applyBofillHessianUpdate,
  assessMlipDomain,
  buildMlipCatalogEntries,
  canUseMlipWasmMt,
  clearMlipCache,
  computeAnalyticHvpHessian,
  computeAnalyticHvpHessianAsync,
  createMlipRuntimeRegistry,
  createWasmMlipHvpRuntimeFromModule,
  createWasmMlipRuntimeFromModule,
  estimateMlipMemoryProfile,
  findCachedMlipModelId,
  formatMlipRuntimeError,
  getMlipPreset,
  instantiateMlipRuntime,
  isMlipMemoryOrDeviceError,
  isMlipMethod,
  isMobileWebEnvironment,
  loadCachedMlipBundle,
  loadMlipBundleFromFiles,
  loadMlipBundleFromMirrors,
  loadMlipBundleFromUrl,
  resolveMlipMirrorUrl,
  runAnalyticVibrations,
  runAnalyticVibrationsAsync,
  runInternalCoordRfoOptimization,
  runInternalCoordRfoOptimizationAsync,
  runLbfgsOptimization,
  runLbfgsOptimizationAsync,
  runMlipJob,
  runNumericalVibrations,
  runNumericalVibrationsAsync,
  runSaddleOptimizationAsync,
  selectFastestMlipMirror,
  sha256Hex,
  shouldUseAnalyticHvpByDefault,
  validateMlipManifest,
} from "./mlip-loader.mjs";
import {
  buildDpa3SparseNeaInputs,
  createWebGpuMlipRuntime,
  estimateWebGpuWorkArenaBytes,
  fp16BitsToF32,
  packWorkArenaSlots,
  partitionWgslModuleForEntryPoints,
  splitMlipWgslModules,
  unpackWeightsToGpuWords,
} from "./mlip-webgpu.mjs";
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
assert.ok(MLIP_REGISTRY.length >= 4);
assert.equal(isMlipMethod("dpa4-nano-omol25"), true);
assert.equal(isMlipMethod("harp"), true);
assert.equal(isMlipMethod("pbe"), false);
assert.equal(isBuiltinBasisMethod("dpa4-nano-omol25"), true);
assert.equal(isBuiltinBasisMethod("harp"), true);
assert.equal(formatMethodLabel("dpa4-nano-omol25"), "DPA4-Nano (OMol25)");
assert.equal(formatMethodLabel("harp"), "HARP (DPA3-EFH)");
assert.equal(usesMlipMethod("dpa4-nano-omol25"), true);
assert.equal(usesMlipMethod("harp"), true);
assert.equal(usesMlipMethod("pbe"), false);

// HARP domain advisory: validated on neutral singlet H/C/N/O reactive structures.
assert.equal(assessMlipDomain("harp", {numbers: [6, 8, 7, 1], charge: 0, multiplicity: 1}).inDomain, true);
assert.equal(assessMlipDomain("harp", {numbers: [6, 1, 1, 1, 17], charge: 0, multiplicity: 1}).inDomain, false);
assert.deepEqual(assessMlipDomain("harp", {numbers: [6, 17, 16], charge: 0, multiplicity: 1}).outOfDomainElements, [16, 17]);
assert.equal(assessMlipDomain("harp", {numbers: [8, 1, 1], charge: 1, multiplicity: 1}).chargeMismatch, true);
assert.equal(assessMlipDomain("harp", {numbers: [8, 1, 1], charge: 0, multiplicity: 2}).multiplicityMismatch, true);
assert.equal(assessMlipDomain("dpa4-neo-omol25", {numbers: [26, 17], charge: -1, multiplicity: 3}).inDomain, true);

const grouped = groupMethods([
  {name: "pbe-rks", cpu: true, cuda: false, dft: true, forces: true, basis: "", reason: ""},
  ...buildMlipCatalogEntries(),
]);
const nanoGroup = grouped.get("dpa4-nano-omol25");
assert.ok(nanoGroup);
assert.equal(methodCategory(nanoGroup, chooseMethod(nanoGroup, 1)), "mlip");
assert.equal(chooseMethod(nanoGroup, 2)?.cpu, true, "MLIP models must support arbitrary spin multiplicities");
const harpGroup = grouped.get("harp");
assert.ok(harpGroup);
assert.equal(methodCategory(harpGroup, chooseMethod(harpGroup, 1)), "original");
const organized = organizeMethods(grouped, 1, "", "en");
assert.deepEqual(
  organized.buckets.original.map(item => item.group.id),
  ["harp"],
);
assert.deepEqual(
  organized.buckets.mlip.map(item => item.group.id),
  ["dpa4-nano-omol25", "dpa4-mini-omol25", "dpa4-neo-omol25"],
);

const mlipMeta = buildCitationMetadata({method: "dpa4-nano-omol25"});
assert.ok(mlipMeta.related?.some(entry => entry.component.includes("DPA4-OMol")));
assert.ok(buildCitationLogLines({method: "dpa4-nano-omol25"}).some(line => line.includes("OMol25")));
const harpMeta = buildCitationMetadata({method: "harp"});
assert.ok(harpMeta.related?.some(entry => entry.component.includes("HARP")));
assert.ok(buildCitationLogLines({method: "harp"}).some(line => line.includes("jinzhezenggroup/HARP")));

// 2. Mirror URL validation (HTTPS anywhere, HTTP only on loopback).
const nanoPreset = getMlipPreset("dpa4-nano-omol25");
assert.ok(resolveMlipMirrorUrl(nanoPreset, "huggingface").startsWith("https://huggingface.co/jinzhezenggroup/DPA4-OMol-WASM/"));
assert.ok(resolveMlipMirrorUrl(nanoPreset, "modelscope").startsWith("https://modelscope.cn/models/jzzeng/DPA4-OMol-WASM/"));
assert.ok(resolveMlipMirrorUrl(nanoPreset, "hf-mirror").startsWith("https://hf-mirror.com/jinzhezenggroup/DPA4-OMol-WASM/"));
const harpPreset = getMlipPreset("harp");
assert.equal(harpPreset.architecture, "dpa3");
assert.ok(resolveMlipMirrorUrl(harpPreset, "huggingface").startsWith("https://huggingface.co/jinzhezenggroup/HARP-WASM/"));
assert.ok(resolveMlipMirrorUrl(harpPreset, "modelscope").startsWith("https://modelscope.cn/models/jzzeng/HARP-WASM/"));
assert.ok(resolveMlipMirrorUrl(harpPreset, "hf-mirror").startsWith("https://hf-mirror.com/jinzhezenggroup/HARP-WASM/"));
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
    const res = await runMlipJob(runtime, job);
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

// 8. Optional wasm_mt + webgpu manifest validation, loading, async optimizers, and WebGPU helpers.
{
  const mtWasmBytes = enc.encode("fake-wasm-mt-binary-v1");
  const mtGlueBytes = enc.encode("export default async function () { return {}; }\n");
  const gpuPlanObj = {
    format: "gqc-webgpu-tensorir-v1",
    symbols: ["N", "E"],
    weights_arena_words: 8,
    weights_blob_bytes: 20,
    weights_copies: [],
    work_slots: [],
    inputs: {},
    outputs: {},
    dispatches: [],
  };
  const gpuPlanBytes = enc.encode(JSON.stringify(gpuPlanObj));
  const gpuWgslBytes = enc.encode(
    "// === GQC_WGSL_MODULE: main ===\n@compute @workgroup_size(64,1,1) fn main() {}\n" +
    "// === GQC_WGSL_MODULE: atomic ===\n@compute @workgroup_size(64,1,1) fn scatter() {}\n",
  );
  const extManifest = {
    ...validManifest,
    wasm_mt: {
      file: "dpa4-nano-omol25_mt.wasm",
      bytes: mtWasmBytes.byteLength,
      sha256: await sha256Hex(mtWasmBytes),
      js_glue: "dpa4-nano-omol25_mt.mjs",
      js_bytes: mtGlueBytes.byteLength,
      js_sha256: await sha256Hex(mtGlueBytes),
      max_threads: 4,
    },
    webgpu: {
      plan_file: "webgpu_plan.json",
      plan_bytes: gpuPlanBytes.byteLength,
      plan_sha256: await sha256Hex(gpuPlanBytes),
      wgsl_file: "kernels.wgsl",
      wgsl_bytes: gpuWgslBytes.byteLength,
      wgsl_sha256: await sha256Hex(gpuWgslBytes),
    },
  };
  assert.equal(validateMlipManifest(extManifest).wasm_mt.max_threads, 4);
  assert.throws(
    () => validateMlipManifest({...extManifest, wasm_mt: {...extManifest.wasm_mt, max_threads: 0}}),
    /wasm_mt/,
  );
  assert.throws(
    () => validateMlipManifest({...extManifest, webgpu: {...extManifest.webgpu, wgsl_file: "../bad.wgsl"}}),
    /webgpu/,
  );
  assert.equal(typeof canUseMlipWasmMt(), "boolean");

  const extFiles = new Map([
    ...mockFiles,
    ["manifest.json", enc.encode(JSON.stringify(extManifest))],
    ["dpa4-nano-omol25_mt.wasm", mtWasmBytes],
    ["dpa4-nano-omol25_mt.mjs", mtGlueBytes],
    ["webgpu_plan.json", gpuPlanBytes],
    ["kernels.wgsl", gpuWgslBytes],
  ]);
  const loadedExt = await loadMlipBundleFromUrl("https://models.example/dpa4-ext", {
    fetch: async url => {
      const payload = extFiles.get(url.split("/").pop());
      return payload ? new Response(payload, {status: 200}) : new Response("not found", {status: 404});
    },
    caches: null,
    preferThreads: true,
    forceFetchWebGpu: true,
  });
  assert.deepEqual(loadedExt.wasmMtBytes, mtWasmBytes);
  assert.equal(loadedExt.webgpuPlan.format, "gqc-webgpu-tensorir-v1");
  assert.ok(loadedExt.webgpuWgsl.includes("GQC_WGSL_MODULE: atomic"));

  const localExt = await loadMlipBundleFromFiles(Object.fromEntries(extFiles));
  assert.deepEqual(localExt.wasmMtBytes, mtWasmBytes);
  assert.equal(localExt.webgpuPlan.format, "gqc-webgpu-tensorir-v1");

  // fp16 -> f32 exact IEEE-754 parity.
  assert.equal(fp16BitsToF32(0x0000), 0);
  assert.ok(Object.is(fp16BitsToF32(0x8000), -0));
  assert.equal(fp16BitsToF32(0x3c00), 1.0);
  assert.equal(fp16BitsToF32(0xbe00), -1.5);
  assert.equal(fp16BitsToF32(0x7bff), 65504);
  assert.ok(Math.abs(fp16BitsToF32(0x0001) - 5.960464477539063e-8) < 1e-14);

  // WGSL module splitting and per-chunk helper extraction.
  const mods = splitMlipWgslModules(new TextDecoder().decode(gpuWgslBytes));
  assert.ok(mods.main.includes("fn main()"));
  assert.ok(mods.atomic.includes("fn scatter()"));
  const synthWgsl = [
    "struct StepParams { u0: u32 };",
    "var<workgroup> sh_a: array<f32, 4>;",
    "@compute @workgroup_size(16, 16, 1)\nfn gqc_gemm_f32() { _ = sh_a[0]; }",
    "fn read_0(z: u32) -> f32 { return f32(z); }",
    "fn read_1(z: u32) -> f32 { return read_0(z) + 1.0; }",
    "fn eval_2(z: u32) -> f32 { return read_1(z) * 2.0; }",
    "@compute @workgroup_size(128, 1, 1)\nfn gqc_step_2() { _ = eval_2(0u); }",
    "@compute @workgroup_size(128, 1, 1)\nfn gqc_step_3() { _ = read_0(0u); }",
  ].join("\n\n");
  const partChunks = partitionWgslModuleForEntryPoints(synthWgsl, ["gqc_gemm_f32", "gqc_step_2", "gqc_step_3"], 1);
  assert.equal(partChunks.length, 3);
  const gemmChunk = partChunks.find(c => c.entryPoints.includes("gqc_gemm_f32"));
  const step2Chunk = partChunks.find(c => c.entryPoints.includes("gqc_step_2"));
  const step3Chunk = partChunks.find(c => c.entryPoints.includes("gqc_step_3"));
  assert.ok(gemmChunk.code.includes("var<workgroup> sh_a"));
  assert.ok(!step2Chunk.code.includes("var<workgroup> sh_a"));
  assert.ok(step2Chunk.code.includes("fn read_0") && step2Chunk.code.includes("fn read_1") && step2Chunk.code.includes("fn eval_2"));
  assert.ok(step3Chunk.code.includes("fn read_0") && !step3Chunk.code.includes("fn eval_2"));

  // Weight unpacking: float32, float16 -> f32, and float64 -> Dekker DS vec2<f32>.
  const wBlob = new ArrayBuffer(20);
  const wDv = new DataView(wBlob);
  wDv.setFloat32(0, 3.25, true);
  wDv.setUint16(4, 0xbe00, true); // -1.5 in fp16
  wDv.setUint16(6, 0x3c00, true); // +1.0 in fp16
  wDv.setFloat64(8, -1029.6123456789012, true);
  const unpacked = unpackWeightsToGpuWords(
    {
      weights_arena_words: 8,
      weights_blob_bytes: 16,
      weights_copies: [
        {blob_byte_offset: 0, src_dtype: "float32", dst_dtype: "f32", arena_word_offset: 0, count: 1},
        {blob_byte_offset: 4, src_dtype: "float16", dst_dtype: "f32", arena_word_offset: 1, count: 2},
        {blob_byte_offset: 8, src_dtype: "float64", dst_dtype: "ds_f32", arena_word_offset: 4, count: 1},
      ],
    },
    new Uint8Array(wBlob, 0, 16),
  );
  const unpackedF32 = new Float32Array(unpacked.buffer);
  assert.equal(unpackedF32[0], 3.25);
  assert.equal(unpackedF32[1], -1.5);
  assert.equal(unpackedF32[2], 1.0);
  assert.ok(Math.abs((unpackedF32[4] + unpackedF32[5]) - (-1029.6123456789012)) < 1e-11);

  // Lifetime-reused work arena slot packer (16-byte aligned, non-overlapping lifetimes share offset).
  const packed = packWorkArenaSlots(
    {
      work_slots: [
        {slot: 0, sym_id: 0, words_per_unit: 3, first_step: 0, last_step: 2},
        {slot: 1, sym_id: 0, words_per_unit: 3, first_step: 1, last_step: 4},
        {slot: 2, sym_id: 0, words_per_unit: 3, first_step: 3, last_step: 5},
      ],
    },
    [10, 20],
  );
  assert.equal(packed.offsets[0] % 4, 0);
  assert.equal(packed.offsets[2], packed.offsets[0], "slot 2 should reuse freed slot 0 offset");

  // WebGPU runtime must fail closed cleanly when navigator.gpu is absent or adapter is fallback.
  assert.equal(await createWebGpuMlipRuntime(loadedExt, {gpu: undefined}), null);
  assert.equal(
    await createWebGpuMlipRuntime(loadedExt, {
      gpu: {
        async requestAdapter() {
          return {
            info: {vendor: "google", description: "SwiftShader", isFallbackAdapter: true},
            limits: {maxStorageBufferBindingSize: 128 * 1024 * 1024, maxBufferSize: 128 * 1024 * 1024},
            features: new Set(),
            async requestDevice() { throw new Error("should not request device on fallback adapter"); },
          };
        },
      },
    }),
    null,
  );

  // Async L-BFGS & harmonic vibration oracles match sync results.
  const optAsync = await runLbfgsOptimizationAsync(
    [0, 0, 0, 0, 0, 1.9],
    async pos => harmonicEval(pos),
    {maxOptSteps: 50, optForceTol: 1e-8},
  );
  assert.equal(optAsync.converged, true);
  assert.ok(Math.abs(optAsync.energy - opt.energy) < 1e-12);
  const vibAsync = await runNumericalVibrationsAsync(
    [1, 1],
    optAsync.coordinates,
    async pos => harmonicEval(pos),
    {temperatureK: 298.15},
  );
  assert.equal(vibAsync.modeCount, 1);
  assert.ok(Math.abs(vibAsync.modes[0].frequencyCm1 - vib.modes[0].frequencyCm1) < 1e-6);
  // Async IC-RFO matches sync IC-RFO on H2 and converges cleanly.
  const rfoSyncH2 = runInternalCoordRfoOptimization([1, 1], [0, 0, 0, 0, 0, 1.9], harmonicEval, {
    maxOptSteps: 50,
    optForceTol: 1e-8,
    fallbackOptimizer: runLbfgsOptimization,
  });
  const rfoAsyncH2 = await runInternalCoordRfoOptimizationAsync(
    [1, 1],
    [0, 0, 0, 0, 0, 1.9],
    async pos => harmonicEval(pos),
    {
      maxOptSteps: 50,
      optForceTol: 1e-8,
      fallbackOptimizer: runLbfgsOptimizationAsync,
    },
  );
  assert.equal(rfoAsyncH2.converged, true);
  assert.equal(rfoAsyncH2.evaluations, rfoSyncH2.evaluations);
  assert.ok(Math.abs(rfoAsyncH2.energy - rfoSyncH2.energy) < 1e-12);
  // Async symmetry-reduced vibrations must achieve exact same displacement reduction as sync.
  assert.equal(vibAsync.evaluatedDisplacements, vib.evaluatedDisplacements);
  assert.equal(vibAsync.hessianMethod, vib.hessianMethod);
}

// 9. Redundant Internal-Coordinate RFO + Lindh Hessian vs Cartesian L-BFGS (analytical coupled potentials).
{
  const BOHR_PER_ANG = 1 / ANGSTROM_PER_BOHR;
  const toBohr = coordsAng => coordsAng.map(v => v * BOHR_PER_ANG);

  // Build an exact rotation/translation-invariant coupled molecular potential (stiff bonds + bends + soft nonbonded
  // pair springs) centered around a reference equilibrium geometry in Bohr, mimicking real QM Hessian anisotropy.
  function makeCoupledPotential(numbers, eqCoordsBohr, bondedPairs) {
    const nAtoms = numbers.length;
    const eqDist = (i, j) => Math.hypot(
      eqCoordsBohr[3 * i] - eqCoordsBohr[3 * j],
      eqCoordsBohr[3 * i + 1] - eqCoordsBohr[3 * j + 1],
      eqCoordsBohr[3 * i + 2] - eqCoordsBohr[3 * j + 2],
    );
    const bondSet = new Set(bondedPairs.map(([i, j]) => `${Math.min(i, j)}-${Math.max(i, j)}`));
    const pairs = [];
    for (let i = 0; i < nAtoms; i++) {
      for (let j = i + 1; j < nAtoms; j++) {
        const key = `${i}-${j}`;
        const r0 = eqDist(i, j);
        const isBond = bondSet.has(key);
        // Stiff bonds (~0.45 Eh/Bohr^2), softer 1-3/1-4/nonbonded couplings (~0.02-0.06) create strong ill-conditioning.
        const k = isBond ? 0.45 : (r0 < 5.0 ? 0.04 : 0.008);
        pairs.push({i, j, r0, k, isBond});
      }
    }
    return coords => {
      let energy = 0;
      const forces = new Float64Array(nAtoms * 3);
      for (const {i, j, r0, k, isBond} of pairs) {
        const dx = coords[3 * i] - coords[3 * j];
        const dy = coords[3 * i + 1] - coords[3 * j + 1];
        const dz = coords[3 * i + 2] - coords[3 * j + 2];
        const r = Math.hypot(dx, dy, dz);
        if (isBond) {
          // Anharmonic Morse bond: D * (1 - exp(-a*(r - r0)))^2, k = 2 * D * a^2
          const a = 1.05;
          const D = k / (2 * a * a);
          const e = Math.exp(-a * (r - r0));
          const u = 1 - e;
          energy += D * u * u;
          const dEdr = 2 * D * u * a * e;
          const s = -dEdr / r;
          forces[3 * i] += s * dx; forces[3 * i + 1] += s * dy; forces[3 * i + 2] += s * dz;
          forces[3 * j] -= s * dx; forces[3 * j + 1] -= s * dy; forces[3 * j + 2] -= s * dz;
        } else {
          const diff = r - r0;
          energy += 0.5 * k * diff * diff;
          const s = (-k * diff) / r;
          forces[3 * i] += s * dx; forces[3 * i + 1] += s * dy; forces[3 * i + 2] += s * dz;
          forces[3 * j] -= s * dx; forces[3 * j + 1] -= s * dy; forces[3 * j + 2] -= s * dz;
        }
      }
      return {energy, forces: Array.from(forces)};
    };
  }

  function perturb(coordsBohr, seed = 1, amp = 0.14) {
    let s = seed >>> 0;
    const next = () => {
      s = (1664525 * s + 1013904223) >>> 0;
      return (s / 0xffffffff) * 2 - 1;
    };
    return coordsBohr.map(v => v + amp * next());
  }

  // Reference geometries (Angstrom)
  const ethanolEq = toBohr([
    -0.747, 0.021, 0.0,
     0.768, -0.025, 0.0,
     1.186, 1.330, 0.0,
    -1.132, -0.491, 0.889,
    -1.132, -0.491, -0.889,
    -1.124, 1.049, 0.0,
     1.148, -0.548, 0.889,
     1.148, -0.548, -0.889,
     2.148, 1.355, 0.0,
  ]);
  const ethanolNums = [6, 6, 8, 1, 1, 1, 1, 1, 1];
  const ethanolBonds = [[0, 1], [1, 2], [0, 3], [0, 4], [0, 5], [1, 6], [1, 7], [2, 8]];

  const butaneEq = toBohr([
    -1.950, -0.250, 0.0,
    -0.650,  0.550, 0.0,
     0.650, -0.250, 0.0,
     1.950,  0.550, 0.0,
    -2.820,  0.410, 0.0,
    -2.010, -0.890, 0.890,
    -2.010, -0.890, -0.890,
    -0.650,  1.200, 0.890,
    -0.650,  1.200, -0.890,
     0.650, -0.900, 0.890,
     0.650, -0.900, -0.890,
     2.820, -0.110, 0.0,
     2.010,  1.190, 0.890,
     2.010,  1.190, -0.890,
  ]);
  const butaneNums = [6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
  const butaneBonds = [[0, 1], [1, 2], [2, 3], [0, 4], [0, 5], [0, 6], [1, 7], [1, 8], [2, 9], [2, 10], [3, 11], [3, 12], [3, 13]];

  const benzeneAng = [];
  for (let k = 0; k < 6; k++) {
    const th = (k * Math.PI) / 3;
    benzeneAng.push(1.395 * Math.cos(th), 1.395 * Math.sin(th), 0);
  }
  for (let k = 0; k < 6; k++) {
    const th = (k * Math.PI) / 3;
    benzeneAng.push(2.482 * Math.cos(th), 2.482 * Math.sin(th), 0);
  }
  const benzeneEq = toBohr(benzeneAng);
  const benzeneNums = [6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1];
  const benzeneBonds = [[0, 1], [1, 2], [2, 3], [3, 4], [4, 5], [5, 0], [0, 6], [1, 7], [2, 8], [3, 9], [4, 10], [5, 11]];

  const waterDimerEq = toBohr([
    0.0, 0.0, 0.0,
    0.957, 0.0, 0.0,
    -0.240, 0.927, 0.0,
    2.90, 0.0, 0.0,
    3.25, 0.76, 0.45,
    3.25, -0.76, 0.45,
  ]);
  const waterDimerNums = [8, 1, 1, 8, 1, 1];
  const waterDimerBonds = [[0, 1], [0, 2], [3, 4], [3, 5]];

  const co2Eq = toBohr([0, 0, 0, 0, 0, 1.162, 0, 0, -1.162]);
  const co2Nums = [6, 8, 8];
  const co2Bonds = [[0, 1], [0, 2]];

  const analyticalBench = [
    {name: "Ethanol (9a)", numbers: ethanolNums, eq: ethanolEq, bonds: ethanolBonds, seed: 11, amp: 0.16},
    {name: "n-Butane (14a)", numbers: butaneNums, eq: butaneEq, bonds: butaneBonds, seed: 22, amp: 0.16},
    {name: "Benzene (12a)", numbers: benzeneNums, eq: benzeneEq, bonds: benzeneBonds, seed: 33, amp: 0.14},
    {name: "Water Dimer (6a)", numbers: waterDimerNums, eq: waterDimerEq, bonds: waterDimerBonds, seed: 44, amp: 0.16},
    {name: "Linear CO2 (3a)", numbers: co2Nums, eq: co2Eq, bonds: co2Bonds, seed: 55, amp: 0.12},
  ];

  let totalLbfgsEvals = 0;
  let totalRfoEvals = 0;
  for (const tc of analyticalBench) {
    const evalFn = makeCoupledPotential(tc.numbers, tc.eq, tc.bonds);
    const start = perturb(tc.eq, tc.seed, tc.amp);
    const lbfgs = runLbfgsOptimization(start, evalFn, {maxOptSteps: 250, optForceTol: 1e-6});
    const rfo = runInternalCoordRfoOptimization(tc.numbers, start, evalFn, {
      maxOptSteps: 250,
      optForceTol: 1e-6,
      fallbackOptimizer: runLbfgsOptimization,
    });
    assert.equal(rfo.converged, true, `IC-RFO did not converge on ${tc.name}`);
    assert.equal(rfo.optimizer, "ic-rfo", `Expected IC-RFO (not fallback) on ${tc.name}`);
    assert.ok(rfo.maxForce <= 1e-6, `IC-RFO maxForce ${rfo.maxForce} > 1e-6 on ${tc.name}`);
    assert.ok(Math.abs(rfo.energy - 0.0) < 1e-7, `IC-RFO energy ${rfo.energy} not at minimum on ${tc.name}`);
    if (lbfgs.converged) {
      assert.ok(Math.abs(rfo.energy - lbfgs.energy) < 1e-7,
        `IC-RFO vs L-BFGS energy mismatch on ${tc.name}: ${rfo.energy} vs ${lbfgs.energy}`);
    }
    totalLbfgsEvals += lbfgs.evaluations;
    totalRfoEvals += rfo.evaluations;
    if (tc.numbers.length > 3) {
      assert.ok(rfo.evaluations < lbfgs.evaluations,
        `Expected IC-RFO (${rfo.evaluations}) < L-BFGS (${lbfgs.evaluations}) on ${tc.name}`);
    }
    console.log(
      `[Analytical ${tc.name.padEnd(16)}] L-BFGS=${String(lbfgs.evaluations).padStart(3)} evals (${lbfgs.iterations} steps, conv=${lbfgs.converged})` +
      ` -> IC-RFO=${String(rfo.evaluations).padStart(2)} evals (${rfo.iterations} steps) | ${(lbfgs.evaluations / rfo.evaluations).toFixed(2)}x fewer | E=${rfo.energy.toExponential(2)}`,
    );
  }
  assert.ok(totalLbfgsEvals / totalRfoEvals >= 1.9,
    `Expected >= 1.9x aggregate evaluation speedup across coupled benchmarks, got ${(totalLbfgsEvals / totalRfoEvals).toFixed(2)}x`);

  // Single-atom fallback must cleanly delegate to L-BFGS and converge in 0 steps.
  const arOpt = runInternalCoordRfoOptimization([18], [0, 0, 0], () => ({energy: -1.0, forces: [0, 0, 0]}), {
    fallbackOptimizer: runLbfgsOptimization,
  });
  assert.equal(arOpt.converged, true);
  assert.equal(arOpt.iterations, 0);

  // 9. Symmetry + translational-invariance reduced numerical vibrations vs brute-force 6N.
  const h2oEq = toBohr([0, 0, 0, 0, 0.75716, 0.58626, 0, -0.75716, 0.58626]);
  const chA = 1.089 / Math.sqrt(3);
  const ch4Eq = toBohr([0, 0, 0, chA, chA, chA, chA, -chA, -chA, -chA, chA, -chA, -chA, -chA, chA]);
  const ethanolC1Eq = ethanolEq.slice();
  ethanolC1Eq[8 * 3 + 2] = 0.65 * BOHR_PER_ANG;

  const vibCases = [
    {name: "H2O (C2v)", numbers: [8, 1, 1], eq: h2oEq, bonds: [[0, 1], [0, 2]], expEval: 5, expSym: 4},
    {name: "CH4 (Td)", numbers: [6, 1, 1, 1, 1], eq: ch4Eq, bonds: [[0, 1], [0, 2], [0, 3], [0, 4]], expEval: 5, expSym: 24},
    {name: "C6H6 (D6h)", numbers: benzeneNums, eq: benzeneEq, bonds: benzeneBonds, expEval: 8, expSym: 24},
    {name: "CO2 (Dinfh)", numbers: co2Nums, eq: co2Eq, bonds: co2Bonds, expEval: 3, expSym: 16},
    {name: "C2H5OH (Cs)", numbers: ethanolNums, eq: ethanolEq, bonds: ethanolBonds, expEval: 32, expSym: 2},
    {name: "C2H5OH (C1)", numbers: ethanolNums, eq: ethanolC1Eq, bonds: ethanolBonds, expEval: 48, expSym: 1},
  ];
  for (const vc of vibCases) {
    const evalFn = makeCoupledPotential(vc.numbers, vc.eq, vc.bonds);
    const acc = runNumericalVibrations(vc.numbers, vc.eq, evalFn, {allowSymmetry: true, stepBohr: 0.001});
    const ref = runNumericalVibrations(vc.numbers, vc.eq, evalFn, {allowSymmetry: false, stepBohr: 0.001});
    assert.equal(acc.evaluatedDisplacements, vc.expEval,
      `${vc.name}: expected ${vc.expEval} evals, got ${acc.evaluatedDisplacements}`);
    assert.equal(acc.fullDisplacements, 6 * vc.numbers.length);
    assert.equal(acc.symmetryOrder, vc.expSym, `${vc.name}: expected |G|=${vc.expSym}, got ${acc.symmetryOrder}`);
    assert.equal(acc.hessianMethod, "symmetry-fd");
    assert.equal(ref.hessianMethod, "full-fd");
    assert.equal(acc.modes.length, ref.modes.length);
    let maxDf = 0;
    for (let i = 0; i < ref.modes.length; i++) {
      maxDf = Math.max(maxDf, Math.abs(acc.modes[i].frequencyCm1 - ref.modes[i].frequencyCm1));
    }
    assert.ok(maxDf < 0.05, `${vc.name}: symmetry vib max |Δω| = ${maxDf.toFixed(4)} cm^-1 >= 0.05`);
  }

  // Fail-closed gate check: breaking rotational symmetry artificially must fall back to full-fd.
  const baseH2oEval = makeCoupledPotential([8, 1, 1], h2oEq, [[0, 1], [0, 2]]);
  const brokenSymEval = coords => {
    const res = baseH2oEval(coords);
    // Anisotropic non-symmetric spring on atom 1 only -> violates C2v & translation sum rule on H.
    const dz = coords[3 * 1 + 2] - h2oEq[3 * 1 + 2];
    res.forces[3 * 1 + 2] -= 0.05 * dz;
    return res;
  };
  const guarded = runNumericalVibrations([8, 1, 1], h2oEq, brokenSymEval, {allowSymmetry: true, stepBohr: 0.005});
  assert.equal(guarded.hessianMethod, "full-fd", "Asymmetry > 1e-4 must fail closed to full-fd");
  assert.equal(guarded.evaluatedDisplacements, 18);

  // Verify async WebGPU-style evaluator paths match sync IC-RFO and symmetry-reduced vibrations identically.
  const ethEval = makeCoupledPotential(ethanolNums, ethanolEq, ethanolBonds);
  const ethStart = ethanolEq.map((v, idx) => v + (idx % 3 === 0 ? 0.14 : -0.10));
  const ethSync = runInternalCoordRfoOptimization(ethanolNums, ethStart, ethEval, {
    maxOptSteps: 60,
    optForceTol: 1e-5,
    fallbackOptimizer: runLbfgsOptimization,
  });
  const ethAsync = await runInternalCoordRfoOptimizationAsync(
    ethanolNums,
    ethStart,
    async pos => ethEval(pos),
    {
      maxOptSteps: 60,
      optForceTol: 1e-5,
      fallbackOptimizer: runLbfgsOptimizationAsync,
    },
  );
  assert.equal(ethAsync.converged, true);
  assert.equal(ethAsync.optimizer, "ic-rfo");
  assert.equal(ethAsync.evaluations, ethSync.evaluations);
  assert.ok(Math.abs(ethAsync.energy - ethSync.energy) < 1e-12);

  const benzEval = makeCoupledPotential(benzeneNums, benzeneEq, benzeneBonds);
  const benzVibAsync = await runNumericalVibrationsAsync(
    benzeneNums,
    benzeneEq,
    async pos => benzEval(pos),
    {allowSymmetry: true, stepBohr: 0.001},
  );
  const benzVibRef = runNumericalVibrations(benzeneNums, benzeneEq, benzEval, {
    allowSymmetry: false,
    stepBohr: 0.001,
  });
  assert.equal(benzVibAsync.evaluatedDisplacements, 8, "Async Benzene D6h must reduce 72 -> 8 displacements (9.0x)");
  assert.equal(benzVibAsync.hessianMethod, "symmetry-fd");
  for (let i = 0; i < benzVibRef.modes.length; i++) {
    assert.ok(Math.abs(benzVibAsync.modes[i].frequencyCm1 - benzVibRef.modes[i].frequencyCm1) < 0.05);
  }
}

// 10. Optional real quantum oracle (live WASM GFN2-xTB) before-vs-after benchmarks.
const wasmSiteDir = process.argv[2] || process.env.GQC_WASM_SITE_DIR || "";
if (wasmSiteDir && existsSync(path.join(wasmSiteDir, "generativeqc_web_mt.mjs"))) {
  const {execute} = await import("./engine.mjs");
  const {default: createModule} = await import(
    pathToFileURL(path.join(wasmSiteDir, "generativeqc_web_mt.mjs")).href,
  );
  const mod = await createModule();
  const BOHR_PER_ANG = 1 / ANGSTROM_PER_BOHR;
  const makeXtbEval = numbers => coordsBohr => {
    const res = execute(mod, {
      numbers,
      coordinates: Array.from(coordsBohr, v => v * ANGSTROM_PER_BOHR),
      charge: 0,
      multiplicity: 1,
      method: "gfn2-xtb",
      basis: "",
      withForces: true,
      optimize: false,
    });
    return {energy: res.energy, forces: res.forces};
  };

  function perturbBohr(coordsAng, seed, ampBohr) {
    let s = seed >>> 0;
    const next = () => {
      s = (1664525 * s + 1013904223) >>> 0;
      return (s / 0xffffffff) * 2 - 1;
    };
    return coordsAng.map(v => v * BOHR_PER_ANG + ampBohr * next());
  }

  const ethanolAng = [
    -0.747, 0.021, 0.0, 0.768, -0.025, 0.0, 1.186, 1.330, 0.0,
    -1.132, -0.491, 0.889, -1.132, -0.491, -0.889, -1.124, 1.049, 0.0,
     1.148, -0.548, 0.889, 1.148, -0.548, -0.889, 2.148, 1.355, 0.0,
  ];
  const butaneAng = [
    -1.950, -0.250, 0.0, -0.650, 0.550, 0.0, 0.650, -0.250, 0.0, 1.950, 0.550, 0.0,
    -2.820, 0.410, 0.0, -2.010, -0.890, 0.890, -2.010, -0.890, -0.890,
    -0.650, 1.200, 0.890, -0.650, 1.200, -0.890, 0.650, -0.900, 0.890, 0.650, -0.900, -0.890,
     2.820, -0.110, 0.0, 2.010, 1.190, 0.890, 2.010, 1.190, -0.890,
  ];
  const benzeneAng = [];
  for (let k = 0; k < 6; k++) {
    const th = (k * Math.PI) / 3;
    benzeneAng.push(1.395 * Math.cos(th), 1.395 * Math.sin(th), 0);
  }
  for (let k = 0; k < 6; k++) {
    const th = (k * Math.PI) / 3;
    benzeneAng.push(2.482 * Math.cos(th), 2.482 * Math.sin(th), 0);
  }
  const waterDimerAng = [
    0.0, 0.0, 0.0, 0.96, 0.0, 0.0, -0.24, 0.93, 0.0,
    2.90, 0.0, 0.0, 3.25, 0.76, 0.45, 3.25, -0.76, 0.45,
  ];
  // Aspirin (21 atoms, C9H8O4)
  const aspirinNums = [6, 6, 6, 6, 6, 6, 6, 8, 8, 8, 6, 8, 6, 1, 1, 1, 1, 1, 1, 1, 1];
  const aspirinAng = [
     0.916, -0.145, -0.025,
     1.090,  1.239, -0.025,
     2.382,  1.762, -0.015,
     3.489,  0.915, -0.005,
     3.309, -0.464, -0.005,
     2.023, -1.007, -0.015,
     1.894, -2.495, -0.015,
     2.852, -3.251, -0.005,
     0.630, -2.976, -0.025,
    -0.369, -0.668, -0.035,
    -1.425,  0.193, -0.045,
    -1.260,  1.392, -0.045,
    -2.752, -0.517, -0.055,
     0.220,  1.885, -0.035,
     2.518,  2.839, -0.015,
     4.492,  1.326,  0.005,
     4.162, -1.132,  0.005,
     0.638, -3.949, -0.025,
    -3.556,  0.218, -0.065,
    -2.826, -1.150,  0.835,
    -2.826, -1.150, -0.945,
  ];

  // Ibuprofen (33 atoms, C13H18O2)
  const ibuprofenNums = [6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 8, 8, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1];
  const ibuprofenAng = [
    -1.26,  0.07, -0.04,  -0.55,  1.26,  0.14,   0.84,  1.25,  0.14,   1.55,  0.06, -0.04,
     0.83, -1.12, -0.22,  -0.56, -1.12, -0.22,  -2.77,  0.08, -0.04,  -3.36, -0.60,  1.20,
    -4.88, -0.53,  1.15,  -2.86, -2.04,  1.34,   3.06,  0.05, -0.04,   3.61,  1.27, -0.78,
     3.60, -1.21, -0.70,   4.12, -2.14, -0.10,   3.47, -1.26, -2.04,  -1.09,  2.19,  0.29,
     1.37,  2.18,  0.29,   1.36, -2.05, -0.37,  -1.10, -2.04, -0.37,  -3.15,  1.10, -0.10,
    -3.14, -0.45, -0.92,  -3.04, -0.06,  2.10,  -5.28, -1.03,  2.03,  -5.22,  0.50,  1.11,
    -5.27, -1.02,  0.25,  -3.25, -2.51,  2.24,  -3.20, -2.62,  0.49,  -1.77, -2.08,  1.37,
     3.41,  0.04,  1.00,   4.70,  1.26, -0.77,   3.28,  2.19, -0.29,   3.27,  1.29, -1.82,
     3.84, -2.09, -2.41,
  ];

  // Realistic chemical distortion of ethanol (C-C stretch + C-O stretch + OH torsion twist).
  const ethanolDistAng = ethanolAng.slice();
  ethanolDistAng[0] -= 0.15;
  ethanolDistAng[3 * 2 + 1] += 0.12;
  ethanolDistAng[3 * 8 + 2] += 0.35;

  const xtbBench = [
    {name: "Ethanol (9a)", numbers: [6, 6, 8, 1, 1, 1, 1, 1, 1], coords: ethanolDistAng.map(v => v * BOHR_PER_ANG)},
    {name: "n-Butane (14a)", numbers: [6, 6, 6, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], coords: perturbBohr(butaneAng, 202, 0.14)},
    {name: "Benzene (12a)", numbers: [6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1], coords: perturbBohr(benzeneAng, 303, 0.12)},
    {name: "Water Dimer (6a)", numbers: [8, 1, 1, 8, 1, 1], coords: perturbBohr(waterDimerAng, 404, 0.14)},
    {name: "Aspirin (21a)", numbers: aspirinNums, coords: perturbBohr(aspirinAng, 505, 0.10)},
    {name: "Ibuprofen (33a)", numbers: ibuprofenNums, coords: ibuprofenAng.map(v => v * BOHR_PER_ANG)},
  ];

  console.log("\n=== Live Quantum GFN2-xTB Optimization: Cartesian L-BFGS vs Redundant IC-RFO + Lindh ===");
  for (const tc of xtbBench) {
    const evalFn = makeXtbEval(tc.numbers);
    const t0 = performance.now();
    const lbfgs = runLbfgsOptimization(tc.coords, evalFn, {maxOptSteps: 120, optForceTol: 3e-4});
    const tLbfgs = (performance.now() - t0) / 1000;
    const t1 = performance.now();
    const rfo = runInternalCoordRfoOptimization(tc.numbers, tc.coords, evalFn, {
      maxOptSteps: 120,
      optForceTol: 3e-4,
      fallbackOptimizer: runLbfgsOptimization,
    });
    const tRfo = (performance.now() - t1) / 1000;
    assert.equal(rfo.converged, true, `GFN2-xTB IC-RFO did not converge on ${tc.name}`);
    assert.ok(rfo.maxForce <= 3e-4, `GFN2-xTB IC-RFO maxForce ${rfo.maxForce} > 3e-4 on ${tc.name}`);
    if (lbfgs.converged) {
      assert.ok(rfo.energy <= lbfgs.energy + 1e-5,
        `GFN2-xTB IC-RFO energy higher than L-BFGS on ${tc.name}: ${rfo.energy} vs ${lbfgs.energy}`);
    }
    const speedup = (lbfgs.evaluations / rfo.evaluations).toFixed(2);
    console.log(
      `PASS  ${tc.name.padEnd(18)} | L-BFGS: ${String(lbfgs.iterations).padStart(3)} steps / ${String(lbfgs.evaluations).padStart(3)} evals (${tLbfgs.toFixed(2)}s, conv=${lbfgs.converged})` +
      ` -> IC-RFO: ${String(rfo.iterations).padStart(3)} steps / ${String(rfo.evaluations).padStart(3)} evals (${tRfo.toFixed(2)}s) | ${speedup}x fewer evals | ΔE=${(rfo.energy - lbfgs.energy).toExponential(2)} Ha`,
    );
  }

  console.log("\n=== Live Quantum GFN2-xTB Numerical Vibrations: Symmetry-Reduced vs Full 6N ===");
  const h2oAng = [0, 0, 0, 0, 0.75716, 0.58626, 0, -0.75716, 0.58626];
  const chA = 1.089 / Math.sqrt(3);
  const ch4Ang = [0, 0, 0, chA, chA, chA, chA, -chA, -chA, -chA, chA, -chA, -chA, -chA, chA];
  const xtbVibs = [
    {name: "H2O (C2v)", numbers: [8, 1, 1], coords: h2oAng.map(v => v * BOHR_PER_ANG), expEval: 5},
    {name: "CH4 (Td)", numbers: [6, 1, 1, 1, 1], coords: ch4Ang.map(v => v * BOHR_PER_ANG), expEval: 5},
    {name: "C6H6 (D6h)", numbers: [6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1], coords: benzeneAng.map(v => v * BOHR_PER_ANG), expEval: 8},
    {name: "C2H5OH (Cs)", numbers: [6, 6, 8, 1, 1, 1, 1, 1, 1], coords: ethanolAng.map(v => v * BOHR_PER_ANG), expEval: 32},
  ];
  for (const vc of xtbVibs) {
    const evalFn = makeXtbEval(vc.numbers);
    const t0 = performance.now();
    const ref = runNumericalVibrations(vc.numbers, vc.coords, evalFn, {allowSymmetry: false, stepBohr: 0.002});
    const tRef = (performance.now() - t0) / 1000;
    const t1 = performance.now();
    const acc = runNumericalVibrations(vc.numbers, vc.coords, evalFn, {allowSymmetry: true, stepBohr: 0.002});
    const tAcc = (performance.now() - t1) / 1000;
    assert.equal(acc.evaluatedDisplacements, vc.expEval);
    let maxDf = 0;
    for (let i = 0; i < ref.modes.length; i++) {
      maxDf = Math.max(maxDf, Math.abs(acc.modes[i].frequencyCm1 - ref.modes[i].frequencyCm1));
    }
    assert.ok(maxDf < 0.05, `GFN2-xTB symmetry vib ${vc.name} max |Δω| = ${maxDf.toFixed(4)} cm^-1`);
    console.log(
      `PASS  ${vc.name.padEnd(14)} | evals=${String(acc.evaluatedDisplacements).padStart(2)}/${acc.fullDisplacements} (|G|=${String(acc.symmetryOrder).padStart(2)})` +
      ` | max|Δω|=${maxDf.toFixed(4)} cm⁻¹ | acc=${tAcc.toFixed(3)}s vs ref=${tRef.toFixed(3)}s (${(tRef / Math.max(tAcc, 1e-4)).toFixed(1)}x)`,
    );
  }
  console.log("mlip-loader-unit-test passed");
  process.exit(0);
}

// 14. WASM runtime code -4 (dynamic_arena OOM) recovery via context reset + clear error reporting.
{
  const makeMockWasmMod = ({evalCodes}) => {
    const buf = new ArrayBuffer(65536);
    const HEAPU8 = new Uint8Array(buf);
    const HEAP32 = new Int32Array(buf);
    const HEAPF64 = new Float64Array(buf);
    let allocCursor = 64;
    let nextCtxId = 100;
    const stats = {creates: 0, destroys: 0, loads: 0, evals: 0};
    return {
      stats,
      HEAPU8,
      HEAP32,
      HEAPF64,
      _mlip_weights_bytes: () => 8,
      _mlip_thread_count: () => 1,
      _mlip_supports_atomic_number: z => z === 1 || z === 6 || z === 8,
      _malloc(bytes) {
        const ptr = (allocCursor + 7) & ~7;
        allocCursor = ptr + Math.max(8, bytes);
        return ptr;
      },
      _free() {},
      _mlip_create() {
        stats.creates += 1;
        return ++nextCtxId;
      },
      _mlip_destroy(ctx) {
        assert.ok(ctx > 0);
        stats.destroys += 1;
      },
      _mlip_load_weights(ctx, ptr, len) {
        assert.ok(ctx > 0 && ptr > 0 && len === 8);
        stats.loads += 1;
        return 0;
      },
      _mlip_eval(ctx, nAtoms, _cPtr, _zPtr, _chg, _mult, ePtr, fPtr) {
        assert.ok(ctx > 0);
        const rc = evalCodes[Math.min(stats.evals, evalCodes.length - 1)];
        stats.evals += 1;
        if (rc === 0) {
          HEAPF64[ePtr >> 3] = -12.5;
          for (let i = 0; i < nAtoms * 3; i++) HEAPF64[(fPtr >> 3) + i] = 0.25 * (i + 1);
        }
        return rc;
      },
    };
  };

  const mockManifest = {model_id: "dpa4-neo-omol25", display_name: "DPA4-Neo (OMol25)"};
  const mockWeights = new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8]);

  // Case A: First eval hits -4 (2x realloc spike in older bundle), destroy+recreate frees old arena and retry succeeds.
  const recoveringMod = makeMockWasmMod({evalCodes: [-4, 0]});
  const rtRecover = createWasmMlipRuntimeFromModule(mockManifest, recoveringMod, mockWeights);
  const res = rtRecover.evaluate([1, 1], [0, 0, 0, 0, 0, 1.4], 0, 1);
  assert.equal(recoveringMod.stats.creates, 2, "must recreate context after -4");
  assert.equal(recoveringMod.stats.destroys, 1, "must destroy old context before recreating");
  assert.equal(recoveringMod.stats.loads, 2, "must reload weights into fresh context");
  assert.equal(recoveringMod.stats.evals, 2, "must retry evaluation once after -4");
  assert.ok(Math.abs(res.energyEv - (-12.5)) < 1e-12);
  rtRecover.destroy();
  assert.equal(recoveringMod.stats.destroys, 2);

  // Case B: Persistent -4 throws a clear actionable OOM error mentioning code -4 and native fallback.
  const oomMod = makeMockWasmMod({evalCodes: [-4, -4]});
  const rtOom = createWasmMlipRuntimeFromModule(mockManifest, oomMod, mockWeights);
  assert.throws(
    () => rtOom.evaluate([6, 8], [0, 0, 0, 0, 0, 2.2], 0, 1),
    err => /runtime code -4/.test(err.message) && /out of memory/i.test(err.message) && /2 atoms/.test(err.message) && /generativeqc-serve/.test(err.message),
  );
  rtOom.destroy();
  assert.equal(oomMod.stats.destroys, 2);
  assert.match(formatMlipRuntimeError(-3, {displayName: "DPA4", nAtoms: 93}), /overflow/i);
}

// 13. Regression: required glue js_sha256, unconverged optimization flag, low-rank Eckart
//     vibration accuracy, and MLIP runtime registry alias-cleanup & source-matched reuse.
{
  // (a) validateMlipManifest must reject missing wasm.js_sha256 and missing wasm_mt.js_sha256.
  const noGlueSha = {
    ...validManifest,
    wasm: {...validManifest.wasm},
  };
  delete noGlueSha.wasm.js_sha256;
  assert.throws(() => validateMlipManifest(noGlueSha), /Invalid MLIP manifest wasm/);

  const noMtGlueSha = {
    ...validManifest,
    wasm_mt: {
      file: "dpa4-nano-omol25-mt.wasm",
      bytes: wasmBytes.byteLength,
      sha256: await sha256Hex(wasmBytes),
      js_glue: "dpa4-nano-omol25-mt.mjs",
    },
  };
  assert.throws(() => validateMlipManifest(noMtGlueSha), /Invalid MLIP manifest wasm_mt/);

  // (b) runMlipJob must preserve converged:false (and not mark optimized:true) when optimizer hits step cap.
  const stubRuntime = {
    manifest: {model_id: "dpa4-nano-omol25", display_name: "DPA4-Nano", architecture: "dpa4"},
    backend: "wasm-st",
    threads: 1,
    sourceUrl: "local",
    cacheHit: false,
    optimize() {
      return {
        coordinates: [0, 0, 0, 0, 0, 2.0],
        energy: -1.23,
        forces: [0, 0, 0.05, 0, 0, -0.05],
        converged: false,
        iterations: 5,
        residual: 0.05,
        evaluationsList: [[-1.23, 0.05]],
        steps: [{step: 0, energy: -1.23, maxForce: 0.05, coordinates: [0, 0, 0, 0, 0, 2.0]}],
      };
    },
  };
  const unconvRes = await runMlipJob(stubRuntime, {
    numbers: [1, 1],
    coordinates: [0, 0, 0, 0, 0, 1.0],
    charge: 0,
    multiplicity: 1,
    optimize: true,
    withForces: true,
    solverOptions: {maxOptSteps: 5, optForceTolerance: 1e-4},
  });
  assert.equal(unconvRes.converged, false);
  assert.equal(unconvRes.optimized, false);
  assert.equal(unconvRes.task, "optimize");
  assert.equal(unconvRes.coordinates.length, 6);
  assert.equal(unconvRes.forces.length, 6);

  // (c) Low-rank O(r * dof^2) Eckart projection in runNumericalVibrations matches exact H-Cl stretch.
  const kHCl = 0.35;
  const r0HCl = 2.41;
  const mH = 1.007825032;
  const mCl = 34.968852682;
  const muHCl = (mH * mCl) / (mH + mCl);
  const expectedHClCm1 = Math.sqrt(kHCl / muHCl) * 5140.48714376;
  const vibHCl = runNumericalVibrations(
    [1, 17],
    [0, 0, 0, 0, 0, r0HCl],
    pos => {
      const dx = pos[3] - pos[0], dy = pos[4] - pos[1], dz = pos[5] - pos[2];
      const r = Math.hypot(dx, dy, dz);
      const dr = r - r0HCl;
      const f = -kHCl * dr / r;
      return {energy: 0.5 * kHCl * dr * dr, forces: [-f * dx, -f * dy, -f * dz, f * dx, f * dy, f * dz]};
    },
    {allowSymmetry: false},
  );
  assert.equal(vibHCl.modeCount, 1);
  assert.ok(
    Math.abs(vibHCl.modes[0].frequencyCm1 - expectedHClCm1) < 1e-2,
    `Low-rank Eckart H-Cl freq mismatch: got ${vibHCl.modes[0].frequencyCm1}, expected ${expectedHClCm1}`,
  );

  // (d) MlipRuntimeRegistry: alias cleanup before destruction + source-matched reuse.
  const registry = createMlipRuntimeRegistry();
  let rt1Destroyed = 0;
  let rt2Destroyed = 0;
  const rt1 = {id: "mini-local", destroy() { rt1Destroyed += 1; }};
  const rt2 = {id: "nano-url-a", destroy() { rt2Destroyed += 1; }};
  const rt3 = {id: "nano-url-b", destroy() {}};

  // Import Mini while Nano selected -> both IDs alias rt1.
  registry.register(["dpa4-nano-omol25", "dpa4-mini-omol25"], rt1, {sourceKind: "local"});
  // Offline reuse preserved for local bundle when mirror is auto / huggingface.
  assert.equal(registry.getForSource("dpa4-nano-omol25", {mirror: "auto"}), rt1);
  assert.equal(registry.getForSource("dpa4-mini-omol25", {mirror: "huggingface"}), rt1);
  // Reloading Nano must destroy rt1 AND purge the stale Mini alias so Mini never sees a destroyed runtime.
  registry.register(["dpa4-nano-omol25"], rt2, {
    sourceKind: "remote",
    mirror: "custom",
    customUrl: "https://a.example/bundle/",
  });
  assert.equal(rt1Destroyed, 1);
  assert.equal(registry.getLoaded("dpa4-mini-omol25"), null, "stale alias must be removed when runtime is destroyed");
  // Same custom URL reuses rt2; changed custom URL B or mirror=auto must miss and trigger reload.
  assert.equal(registry.getForSource("dpa4-nano-omol25", {mirror: "custom", customUrl: "https://a.example/bundle"}), rt2);
  assert.equal(registry.getForSource("dpa4-nano-omol25", {mirror: "custom", customUrl: "https://b.example/bundle"}), null);
  assert.equal(registry.getForSource("dpa4-nano-omol25", {mirror: "auto"}), null);
  registry.register(["dpa4-nano-omol25"], rt3, {
    sourceKind: "remote",
    mirror: "custom",
    customUrl: "https://b.example/bundle",
  });
  assert.equal(rt2Destroyed, 1);
  assert.equal(registry.getForSource("dpa4-nano-omol25", {mirror: "custom", customUrl: "https://b.example/bundle"}), rt3);
  registry.clear();

  // (e) Analytic HVP manifest validation, translational-invariance Hessian assembly,
  // analytic vibrations, and async P-RFO saddle search with analytic Hessian.
  const hvpWasm = enc.encode("fake-hvp-wasm-v1");
  const hvpGlue = enc.encode("export default async function () { return {}; }\n");
  const hvpPlanBytes = enc.encode(JSON.stringify({format: "gqc-webgpu-tensorir-v1"}));
  const hvpWgslBytes = enc.encode("// hvp wgsl\n");
  const hvpManifest = {
    ...validManifest,
    hvp: {
      format: "gqc-mlip-hvp-v1",
      emitted_steps: 10,
      gemm_steps: 2,
      static_arena_bytes: 64,
      wasm: {
        file: "dpa4-nano-omol25_hvp.wasm",
        bytes: hvpWasm.byteLength,
        sha256: await sha256Hex(hvpWasm),
        js_glue: "dpa4-nano-omol25_hvp.mjs",
        js_bytes: hvpGlue.byteLength,
        js_sha256: await sha256Hex(hvpGlue),
      },
      webgpu: {
        plan_file: "hvp_webgpu_plan.json",
        plan_bytes: hvpPlanBytes.byteLength,
        plan_sha256: await sha256Hex(hvpPlanBytes),
        wgsl_file: "hvp_kernels.wgsl",
        wgsl_bytes: hvpWgslBytes.byteLength,
        wgsl_sha256: await sha256Hex(hvpWgslBytes),
      },
    },
  };
  assert.equal(validateMlipManifest(hvpManifest).hvp.format, "gqc-mlip-hvp-v1");
  assert.throws(
    () => validateMlipManifest({...validManifest, hvp: {format: "bad-format"}}),
    /Invalid MLIP manifest hvp/,
  );
  assert.throws(
    () => validateMlipManifest({
      ...hvpManifest,
      hvp: {...hvpManifest.hvp, wasm: {...hvpManifest.hvp.wasm, file: "../bad.wasm"}},
    }),
    /Invalid MLIP manifest hvp\.wasm/,
  );

  // Verify translational-invariance HVP Hessian assembly on exact harmonic H-Cl stretch (3*(2-1)=3 calls).
  let hvpCallCount = 0;
  const hclHvp = v => {
    hvpCallCount += 1;
    // Spring along z between atom 0 (0,0,0) and atom 1 (0,0,r0): H_{z0,z0}=k, H_{z0,z1}=-k, H_{z1,z1}=k.
    const dz = v[2] - v[5];
    return new Float64Array([0, 0, kHCl * dz, 0, 0, -kHCl * dz]);
  };
  const hvpRes = computeAnalyticHvpHessian(2, hclHvp);
  assert.equal(hvpCallCount, 3, "Translational invariance must use 3*(N-1) HVP calls");
  assert.equal(hvpRes.hessianMethod, "analytic-hvp");
  assert.ok(hvpRes.asymmetry < 1e-12);
  assert.ok(Math.abs(hvpRes.hessian[2 * 6 + 2] - kHCl) < 1e-12);
  assert.ok(Math.abs(hvpRes.hessian[2 * 6 + 5] + kHCl) < 1e-12);
  assert.ok(Math.abs(hvpRes.hessian[5 * 6 + 5] - kHCl) < 1e-12);

  const vibHClAnalytic = runAnalyticVibrations(
    [1, 17],
    [0, 0, 0, 0, 0, r0HCl],
    () => ({energy: 0, forces: [0, 0, 0, 0, 0, 0]}),
    hclHvp,
  );
  assert.equal(vibHClAnalytic.hessianMethod, "analytic-hvp");
  assert.equal(vibHClAnalytic.modeCount, 1);
  assert.ok(Math.abs(vibHClAnalytic.modes[0].frequencyCm1 - expectedHClCm1) < 1e-6);

  const vibHClAsync = await runAnalyticVibrationsAsync(
    [1, 17],
    [0, 0, 0, 0, 0, r0HCl],
    async () => ({energy: 0, forces: [0, 0, 0, 0, 0, 0]}),
    async v => hclHvp(v),
  );
  assert.equal(vibHClAsync.hessianMethod, "analytic-hvp");
  assert.ok(Math.abs(vibHClAsync.modes[0].frequencyCm1 - expectedHClCm1) < 1e-6);

  // Verify async P-RFO saddle search converges on a 2D analytic saddle E = -0.5*x^2 + 0.5*y^2.
  const saddleAsync = await runSaddleOptimizationAsync(
    [0.12, -0.15],
    async pos => ({
      energy: -0.5 * pos[0] * pos[0] + 0.5 * pos[1] * pos[1],
      forces: [pos[0], -pos[1]],
    }),
    {
      projectRigidMotions: false,
      hessianMethod: "analytic-hvp",
      hessianFn: async () => new Float64Array([-1, 0, 0, 1]),
    },
  );
  assert.equal(saddleAsync.ts.status, "first_order_saddle");
  assert.equal(saddleAsync.ts.stationaryVerified, true);
  assert.equal(saddleAsync.ts.hessianMethod, "analytic-hvp");
  assert.ok(Math.hypot(saddleAsync.coordinates[0], saddleAsync.coordinates[1]) < 1e-6);

  // Verify Bofill (1994) Hessian update satisfies symmetry and exact secant equation H_new * s = y,
  // and accelerates anharmonic Müller-Brown P-RFO saddle convergence with fewer exact Hessians.
  {
    const H0 = new Float64Array([-1.2, 0.3, 0.3, 2.5]);
    const s = new Float64Array([0.1, -0.05]);
    const y = new Float64Array([-0.15, -0.09]);
    const H1 = applyBofillHessianUpdate(H0, s, y, 2);
    assert.ok(Math.abs(H1[1] - H1[2]) < 1e-14, "Bofill update must remain symmetric");
    assert.ok(Math.abs((H1[0] * s[0] + H1[1] * s[1]) - y[0]) < 1e-12, "Bofill secant row 0");
    assert.ok(Math.abs((H1[2] * s[0] + H1[3] * s[1]) - y[1]) < 1e-12, "Bofill secant row 1");

    const A = [-200, -100, -170, 15];
    const a = [-1, -1, -6.5, 0.7];
    const b = [0, 0, 11, 0.6];
    const c = [-10, -10, -6.5, 0.7];
    const x0 = [1, 0, -0.5, -1];
    const y0 = [0, 0.5, 1.5, 1];
    const evalMb = async ([mx, my]) => {
      let e = 0, gx = 0, gy = 0;
      for (let k = 0; k < 4; ++k) {
        const dx = mx - x0[k], dy = my - y0[k];
        const term = A[k] * Math.exp(a[k] * dx * dx + b[k] * dx * dy + c[k] * dy * dy);
        e += term;
        gx += term * (2 * a[k] * dx + b[k] * dy);
        gy += term * (b[k] * dx + 2 * c[k] * dy);
      }
      return {energy: e * 1e-3, forces: [-gx * 1e-3, -gy * 1e-3]};
    };
    const hessMb = async ([mx, my]) => {
      let hxx = 0, hxy = 0, hyy = 0;
      for (let k = 0; k < 4; ++k) {
        const dx = mx - x0[k], dy = my - y0[k];
        const term = A[k] * Math.exp(a[k] * dx * dx + b[k] * dx * dy + c[k] * dy * dy);
        const px = 2 * a[k] * dx + b[k] * dy;
        const py = b[k] * dx + 2 * c[k] * dy;
        hxx += term * (px * px + 2 * a[k]);
        hxy += term * (px * py + b[k]);
        hyy += term * (py * py + 2 * c[k]);
      }
      return new Float64Array([hxx * 1e-3, hxy * 1e-3, hxy * 1e-3, hyy * 1e-3]);
    };
    const mbRes = await runSaddleOptimizationAsync([-0.75, 0.68], evalMb, {
      projectRigidMotions: false,
      hessianMethod: "analytic-hvp",
      hessianFn: hessMb,
      hessianRecalc: 5,
      gradientRms: 1e-9,
      gradientMax: 1e-9,
      energyChange: 1e-12,
      displacementRmsAngstrom: 1e-8,
      displacementMaxAngstrom: 1e-8,
      maxAttempts: 40,
    });
    assert.equal(mbRes.ts.status, "first_order_saddle");
    assert.equal(mbRes.ts.stationaryVerified, true);
    assert.ok(mbRes.ts.hessianCalls <= 4, `Expected Bofill to cut exact Hessians, got ${mbRes.ts.hessianCalls}`);
    assert.ok(Math.abs(mbRes.coordinates[0] - (-0.822001558732732)) < 1e-8);
    assert.ok(Math.abs(mbRes.coordinates[1] - 0.624312802814871) < 1e-8);

    // Baker P-RFO + energy-model trust region must escape a 2nd-order ridge (two negative
    // eigenvalues at the start) and converge to the true 1st-order saddle at (0, +1):
    //   E(x, y) = -0.5 * x^2 - 0.5 * y^2 + 0.25 * y^4
    // At (0.08, 0.05), H = diag(-1, -0.9925) has TWO negative eigenvalues; gradient-norm-only
    // trust regions reject every downhill step off the ridge, whereas Baker P-RFO escapes cleanly.
    const evalRidge = async pos => {
      const [rx, ry] = pos;
      return {
        energy: -0.5 * rx * rx - 0.5 * ry * ry + 0.25 * ry * ry * ry * ry,
        forces: [rx, ry - ry * ry * ry],
      };
    };
    const hessRidge = async pos => {
      const [, ry] = pos;
      return new Float64Array([-1, 0, 0, -1 + 3 * ry * ry]);
    };
    const ridgeRes = await runSaddleOptimizationAsync([0.08, 0.05], evalRidge, {
      projectRigidMotions: false,
      hessianMethod: "analytic-hvp",
      hessianFn: hessRidge,
      hessianRecalc: 5,
      initialMode: [1, 0],
      gradientRms: 1e-9,
      gradientMax: 1e-9,
      energyChange: 1e-12,
      displacementRmsAngstrom: 1e-8,
      displacementMaxAngstrom: 1e-8,
      maxAttempts: 40,
    });
    assert.equal(ridgeRes.ts.status, "first_order_saddle");
    assert.equal(ridgeRes.ts.stationaryVerified, true);
    assert.ok(Math.abs(ridgeRes.coordinates[0]) < 1e-8);
    assert.ok(Math.abs(ridgeRes.coordinates[1] - 1.0) < 1e-8);
  }

  // Verify unpackWeightsToGpuWords handles inline_static_copies alongside shared weights_copies.
  const sampleWeights = new Uint8Array(8);
  new DataView(sampleWeights.buffer).setFloat32(0, 1.5, true);
  new DataView(sampleWeights.buffer).setFloat32(4, -2.25, true);
  const inlineIdxBuf = new ArrayBuffer(16);
  const inlineIdxDv = new DataView(inlineIdxBuf);
  inlineIdxDv.setInt32(0, 7, true);
  inlineIdxDv.setInt32(8, 13, true);
  const inlineB64 = Buffer.from(inlineIdxBuf).toString("base64");
  const gpuWords = unpackWeightsToGpuWords(
    {
      weights_arena_words: 8,
      weights_blob_bytes: 8,
      weights_copies: [
        {kind: "weight", arena_word_offset: 0, blob_byte_offset: 0, src_dtype: "float32", dst_dtype: "f32", count: 2},
      ],
      inline_static_copies: [
        {kind: "index_table", arena_word_offset: 4, src_dtype: "int64", dst_dtype: "i32", count: 2, data_b64: inlineB64},
      ],
    },
    sampleWeights,
  );
  const gpuF32 = new Float32Array(gpuWords.buffer);
  const gpuI32 = new Int32Array(gpuWords.buffer);
  assert.equal(gpuF32[0], 1.5);
  assert.equal(gpuF32[1], -2.25);
  assert.equal(gpuI32[4], 7);
  assert.equal(gpuI32[5], 13);

  // Sanity check that exported helpers are wired up.
  assert.equal(typeof computeAnalyticHvpHessianAsync, "function");
  assert.equal(typeof createWasmMlipHvpRuntimeFromModule, "function");
}

// 15. Sparse DPA3 (N, E, A) neighbor/angle builder, memory estimator, error classifier,
//     3-tier E+F failover (WebGPU -> WASM-MT -> WASM-ST), and latched 6*(N-1) FD TS fallback.
{
  // (a) buildDpa3SparseNeaInputs: bonded H2O (3 atoms, all within 6.0 A & 4.5 A -> 6 edges, 6 angles).
  const h2oAng = new Float64Array([0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0]);
  const sparseH2o = buildDpa3SparseNeaInputs(h2oAng, 3, 6.0, 4.5, 30, 15);
  assert.equal(sparseH2o.nEdges, 6);
  assert.equal(sparseH2o.nAngles, 6);
  assert.ok(Array.from(sparseH2o.edgeMask).every(v => v === 1.0));
  assert.ok(Array.from(sparseH2o.angleMask).every(v => v === 1.0));

  // Isolated distant pair (10 A apart > 6.0 A cutoff) must produce 1-element zero-masked sentinels.
  const isoAng = new Float64Array([0, 0, 0, 10.0, 0, 0]);
  const sparseIso = buildDpa3SparseNeaInputs(isoAng, 2, 6.0, 4.5, 30, 15);
  assert.equal(sparseIso.nEdges, 1);
  assert.equal(sparseIso.nAngles, 1);
  assert.equal(sparseIso.edgeMask[0], 0.0);
  assert.equal(sparseIso.angleMask[0], 0.0);

  // estimateMlipMemoryProfile + estimateWebGpuWorkArenaBytes for dpa3_sparse_nea.
  const fakeSparseBundle = {
    manifest: {
      model_id: "harp",
      architecture: "dpa3",
      neighbor_layout: "dpa3_sparse_nea",
      rcut_angstrom: 6.0,
      a_rcut_angstrom: 4.5,
      e_sel: 30,
      a_sel: 15,
    },
    weightsBytes: new Uint8Array(1024),
    webgpuPlan: {
      work_slots: [
        {sym_id: 0, words_per_unit: 64, first_step: 0, last_step: 2},
        {sym_id: 1, words_per_unit: 32, first_step: 0, last_step: 1},
        {sym_id: 2, words_per_unit: 16, first_step: 1, last_step: 2},
      ],
    },
    hvpWebgpuPlan: {
      work_slots: [
        {sym_id: 0, words_per_unit: 128, first_step: 0, last_step: 2},
        {sym_id: 2, words_per_unit: 64, first_step: 0, last_step: 2},
      ],
    },
  };
  const h2oBohr = Array.from(h2oAng, v => v / ANGSTROM_PER_BOHR);
  const memProf = estimateMlipMemoryProfile(fakeSparseBundle, h2oBohr);
  assert.deepEqual(memProf.symExtents, [3, 6, 6]);
  assert.ok(memProf.efArenaBytes > 0);
  assert.ok(memProf.hvpArenaBytes > memProf.efArenaBytes);
  assert.equal(memProf.efArenaBytes, estimateWebGpuWorkArenaBytes(fakeSparseBundle.webgpuPlan, [3, 6, 6]));

  // (b) isMlipMemoryOrDeviceError classification.
  assert.equal(isMlipMemoryOrDeviceError(new Error("WebGPU MLIP work_arena (3000000000 B) exceeds device limit")), true);
  assert.equal(isMlipMemoryOrDeviceError(new Error("WebGPU device lost during MLIP evaluation.")), true);
  assert.equal(isMlipMemoryOrDeviceError(new Error("MLIP evaluation failed with runtime code -4 (out of memory)")), true);
  assert.equal(isMlipMemoryOrDeviceError(new Error("MLIP evaluation failed with runtime code -3 (overflow)")), true);
  assert.equal(isMlipMemoryOrDeviceError(new RangeError("WebAssembly.Memory.grow(): Unable to grow")), true);
  assert.equal(isMlipMemoryOrDeviceError(new Error("Aborted(OOM)")), true);
  assert.equal(isMlipMemoryOrDeviceError(new Error("Atomic number Z=99 is not supported by HARP.")), false);
  assert.equal(isMlipMemoryOrDeviceError(new Error("MLIP evaluation failed with runtime code -10")), false);
  assert.equal(isMlipMemoryOrDeviceError(new Error("SHA-256 verification failed")), false);

  // (c) Full 3-tier E+F failover (WebGPU -> WASM-MT -> WASM-ST) + live telemetry + job log.
  const events = [];
  let gpuArenaReleased = 0;
  let mtDestroyed = 0;
  let stEvaluations = 0;
  const mockBundle = {
    manifest: {
      model_id: "harp",
      display_name: "HARP (DPA3-EFH)",
      architecture: "dpa3",
      neighbor_layout: "dpa3_sparse_nea",
      weight_storage_dtype: "float16",
      e_sel: 30,
      a_sel: 15,
    },
    wasmBytes: new Uint8Array([1]),
    glueSource: "// st",
    wasmMtBytes: new Uint8Array([2]),
    glueMtSource: "// mt",
    webgpuPlan: {format: "gqc-webgpu-tensorir-v1"},
    webgpuWgsl: "// wgsl",
    hvpWasmBytes: new Uint8Array([3]),
    hvpGlueSource: "// hvp st",
    hvpWasmMtBytes: new Uint8Array([4]),
    hvpGlueMtSource: "// hvp mt",
    hvpWebgpuPlan: {format: "gqc-webgpu-tensorir-v1"},
    hvpWebgpuWgsl: "// hvp wgsl",
    weightsBytes: new Uint8Array(16),
    cacheHit: true,
    sourceUrl: "cache",
  };
  let hvpGpuArenaReleased = 0;
  let hvpMtDestroyed = 0;
  let hvpStCalls = 0;
  const rtFallback = await instantiateMlipRuntime(mockBundle, {
    preferWebGpu: true,
    preferThreads: true,
    onFallback: evt => events.push(evt),
    _createWebGpuRuntime: async () => ({
      manifest: mockBundle.manifest,
      backend: "webgpu",
      adapterLabel: "Mock GPU",
      isAsync: true,
      getDeviceHandle: () => ({device: {}}),
      getLastArenaBytes: () => 2500 * 1024 * 1024,
      releaseWorkArena() { gpuArenaReleased += 1; },
      async evaluate() {
        throw new Error("WebGPU MLIP work_arena (2621440000 B) exceeds device limit (2147483648 B).");
      },
      destroy() {},
    }),
    _createWasmRuntime: async (_manifest, _wb, _gs, _w, meta) => {
      if (meta.threaded) {
        return {
          manifest: mockBundle.manifest,
          backend: "wasm-mt",
          threads: 4,
          isAsync: false,
          evaluate() {
            throw new Error(formatMlipRuntimeError(-4, {displayName: "HARP", nAtoms: 200, backend: "wasm-mt"}));
          },
          destroy() { mtDestroyed += 1; },
        };
      }
      return {
        manifest: mockBundle.manifest,
        backend: "wasm-st",
        threads: 1,
        isAsync: false,
        evaluate(_nums, pos) {
          stEvaluations += 1;
          return {energy: -76.4, energyEv: -2078.9, forces: new Array(pos.length).fill(0), elapsedMs: 1.5};
        },
        destroy() {},
      };
    },
    _createWebGpuHvpRuntime: async () => ({
      manifest: mockBundle.manifest,
      backend: "webgpu",
      releaseWorkArena() { hvpGpuArenaReleased += 1; },
      async evaluateHvp() {
        throw new Error("WebGPU MLIP HVP work_arena exceeds device limit");
      },
      destroy() {},
    }),
    _createWasmHvpRuntime: async (_manifest, _wb, _gs, _w, meta) => {
      if (meta.threaded) {
        return {
          manifest: mockBundle.manifest,
          backend: "wasm-mt",
          threads: 4,
          evaluateHvp() {
            throw new Error(formatMlipRuntimeError(-4, {displayName: "HARP", nAtoms: 80, backend: "wasm-mt"}));
          },
          destroy() { hvpMtDestroyed += 1; },
        };
      }
      return {
        manifest: mockBundle.manifest,
        backend: "wasm-st",
        threads: 1,
        evaluateHvp(_n, _p, v) {
          hvpStCalls += 1;
          return new Float64Array(v.length);
        },
        destroy() {},
      };
    },
  });

  const jobRes = await runMlipJob(rtFallback, {
    numbers: [8, 1, 1],
    coordinates: [0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0],
    charge: 0,
    multiplicity: 1,
    optimize: false,
    withForces: true,
  });
  assert.equal(stEvaluations, 1, "must fall through WebGPU -> WASM-MT -> WASM-ST");
  assert.ok(gpuArenaReleased >= 1, "must release WebGPU arena before CPU failover");
  assert.equal(mtDestroyed, 1, "must destroy 2 GiB WASM-MT instance before allocating 4 GiB WASM-ST");
  assert.equal(jobRes.diagnostics.mlip.backend, "wasm-st", "telemetry must report executed backend");
  assert.ok(jobRes.diagnostics.mlip.fallbackReason.includes("webgpu -> wasm-mt"));
  assert.ok(jobRes.diagnostics.mlip.fallbackReason.includes("wasm-mt -> wasm-st"));
  const logText = makeJobLog(
    {numbers: [8, 1, 1], coordinates: [0, 0, 0, 0.96, 0, 0, -0.24, 0.93, 0], charge: 0, multiplicity: 1, method: "harp", basis: ""},
    {result: jobRes, duration: 0.1, state: "done"},
  );
  assert.ok(logText.includes("backend: wasm-st"), "job log must show actual executed backend");
  assert.ok(logText.includes("automatic runtime fallback"), "job log must record runtime fallback");

  // Exercise 3-tier HVP failover (WebGPU HVP -> WASM-MT HVP -> WASM-ST HVP).
  const hvpVec = await rtFallback.evaluateHvp(
    [8, 1, 1],
    h2oBohr,
    new Float64Array([1, 0, 0, 0, 0, 0, 0, 0, 0]),
    0,
    1,
  );
  assert.equal(hvpVec.length, 9);
  assert.equal(hvpGpuArenaReleased, 1, "must release WebGPU HVP arena on limit error");
  assert.equal(hvpMtDestroyed, 1, "must destroy 2 GiB WASM-MT HVP before allocating 4 GiB WASM-ST HVP");
  assert.equal(hvpStCalls, 1, "must succeed on 4 GiB WASM-ST HVP");
  assert.equal(rtFallback.getRuntimeTelemetry().hvpBackend, "wasm-st");
  rtFallback.destroy();

  // (d) Latched HVP -> 6*(N-1) Central-FD fallback in runSaddleOptimizationAsync.
  let hvpAttempts = 0;
  const progressCalls = [];
  const fallbackReasons = [];
  const evalSaddle2D = async pos => ({
    energy: -0.5 * pos[0] * pos[0] + 0.5 * pos[1] * pos[1],
    forces: [pos[0], -pos[1]],
  });
  const fdFallbackSaddle = await runSaddleOptimizationAsync([0.12, -0.15], evalSaddle2D, {
    projectRigidMotions: false,
    hessianMethod: "analytic-hvp",
    hessianFn: async () => {
      hvpAttempts += 1;
      throw new Error("MLIP evaluation failed with runtime code -4 (WASM OOM)");
    },
    onHessianFallback: reason => fallbackReasons.push(reason),
    onHessianProgress: (col, total) => progressCalls.push([col, total]),
  });
  assert.equal(fdFallbackSaddle.ts.status, "first_order_saddle");
  assert.equal(fdFallbackSaddle.ts.stationaryVerified, true);
  assert.equal(fdFallbackSaddle.ts.hessianMethod, "central-fd");
  assert.equal(hvpAttempts, 1, "HVP OOM must be latched so subsequent TS steps skip doomed HVP retries");
  assert.equal(fallbackReasons.length, 1);
  assert.ok(fdFallbackSaddle.ts.hessianFallbackReason.includes("runtime code -4"));
  assert.ok(progressCalls.length >= 2, "FD fallback must emit onHessianProgress updates");
  assert.deepEqual(progressCalls[0].slice(0, 2), [0, 2], "FD must emit 0/total progress before column 1");
}

// 16. Mobile & CPU-WASM smart HVP policy (skip ~42 MB HVP download & prefer faster central-FD).
{
  assert.equal(isMobileWebEnvironment({userAgent: "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X)"}), true);
  assert.equal(isMobileWebEnvironment({userAgent: "Mozilla/5.0 (Linux; Android 15; Pixel 9) Mobile"}), true);
  assert.equal(isMobileWebEnvironment({userAgent: "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)", maxTouchPoints: 5}), true);
  assert.equal(isMobileWebEnvironment({userAgent: "Mozilla/5.0 (X11; Linux x86_64)", maxTouchPoints: 0}), false);

  assert.equal(shouldUseAnalyticHvpByDefault({backend: "webgpu", isMobile: false, hasAnalyticHessian: true}), true);
  assert.equal(shouldUseAnalyticHvpByDefault({backend: "webgpu", isMobile: true, hasAnalyticHessian: true}), false);
  assert.equal(shouldUseAnalyticHvpByDefault({backend: "wasm-mt", isMobile: false, hasAnalyticHessian: true}), false);
  assert.equal(shouldUseAnalyticHvpByDefault({backend: "wasm-st", isMobile: false, hasAnalyticHessian: true}), false);
  assert.equal(shouldUseAnalyticHvpByDefault({backend: "webgpu", isMobile: false, hasAnalyticHessian: false}), false);

  // Verify loadMlipBundleFromUrl skips HVP downloads on mobile & non-WebGPU browsers,
  // fetches only hvp.webgpu on desktop WebGPU, and fetches all HVP files when includeHvp=true.
  const hvpWasmB = enc.encode("hvp-wasm-bin");
  const hvpGlueB = enc.encode("export default async function(){return{};}\n");
  const hvpPlanB = enc.encode(JSON.stringify({format: "gqc-webgpu-tensorir-v1"}));
  const hvpWgslB = enc.encode("// hvp wgsl\n");
  const gpuPlanB = enc.encode(JSON.stringify({format: "gqc-webgpu-tensorir-v1"}));
  const gpuWgslB = enc.encode("// ef wgsl\n");
  const hvpTestManifest = {
    ...validManifest,
    webgpu: {
      format: "gqc-webgpu-tensorir-v1",
      plan_file: "webgpu_plan.json",
      plan_bytes: gpuPlanB.byteLength,
      plan_sha256: await sha256Hex(gpuPlanB),
      wgsl_file: "kernels.wgsl",
      wgsl_bytes: gpuWgslB.byteLength,
      wgsl_sha256: await sha256Hex(gpuWgslB),
    },
    hvp: {
      format: "gqc-mlip-hvp-v1",
      wasm: {
        file: "dpa4-nano-omol25_hvp.wasm",
        bytes: hvpWasmB.byteLength,
        sha256: await sha256Hex(hvpWasmB),
        js_glue: "dpa4-nano-omol25_hvp.mjs",
        js_bytes: hvpGlueB.byteLength,
        js_sha256: await sha256Hex(hvpGlueB),
      },
      webgpu: {
        plan_file: "hvp_webgpu_plan.json",
        plan_bytes: hvpPlanB.byteLength,
        plan_sha256: await sha256Hex(hvpPlanB),
        wgsl_file: "hvp_kernels.wgsl",
        wgsl_bytes: hvpWgslB.byteLength,
        wgsl_sha256: await sha256Hex(hvpWgslB),
      },
    },
  };
  const hvpTestFiles = new Map([
    ...mockFiles,
    ["manifest.json", enc.encode(JSON.stringify(hvpTestManifest))],
    ["webgpu_plan.json", gpuPlanB],
    ["kernels.wgsl", gpuWgslB],
    ["dpa4-nano-omol25_hvp.wasm", hvpWasmB],
    ["dpa4-nano-omol25_hvp.mjs", hvpGlueB],
    ["hvp_webgpu_plan.json", hvpPlanB],
    ["hvp_kernels.wgsl", hvpWgslB],
  ]);
  const makeTrackedFetch = requested => async url => {
    const name = url.split("/").pop();
    requested.push(name);
    const data = hvpTestFiles.get(name);
    return data ? new Response(data, {status: 200}) : new Response("not found", {status: 404});
  };

  // Mobile with WebGPU: skips all HVP files to avoid ~42 MB download & 10k-shader compile stall.
  const reqMobile = [];
  const bMobile = await loadMlipBundleFromUrl("https://models.example/harp", {
    fetch: makeTrackedFetch(reqMobile),
    caches: null,
    forceFetchWebGpu: true,
    isMobile: true,
  });
  assert.equal(bMobile.hvpWebgpuPlan, undefined);
  assert.equal(bMobile.hvpWasmBytes, undefined);
  assert.ok(!reqMobile.some(f => f.includes("hvp")), `Mobile must skip HVP downloads, fetched: ${reqMobile}`);

  // Desktop WebGPU: fetches hvp.webgpu only (skips 25 MB HVP WASM).
  const reqDesktopGpu = [];
  const bDesktopGpu = await loadMlipBundleFromUrl("https://models.example/harp", {
    fetch: makeTrackedFetch(reqDesktopGpu),
    caches: null,
    forceFetchWebGpu: true,
    isMobile: false,
  });
  assert.ok(bDesktopGpu.hvpWebgpuPlan, "Desktop WebGPU must fetch hvp.webgpu");
  assert.equal(bDesktopGpu.hvpWasmBytes, undefined, "Desktop WebGPU auto mode should skip HVP WASM");

  // Explicit includeHvp=true: fetches full HVP artifacts.
  const reqExplicit = [];
  const bExplicit = await loadMlipBundleFromUrl("https://models.example/harp", {
    fetch: makeTrackedFetch(reqExplicit),
    caches: null,
    includeHvp: true,
    forceFetchWebGpu: true,
    isMobile: false,
  });
  assert.ok(bExplicit.hvpWasmBytes && bExplicit.hvpWebgpuPlan);
}

console.log("mlip-loader-unit-test passed");
