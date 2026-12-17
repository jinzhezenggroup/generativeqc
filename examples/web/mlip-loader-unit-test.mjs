import assert from "node:assert/strict";
import {readdir, readFile} from "node:fs/promises";
import path from "node:path";
import {
  ANGSTROM_PER_BOHR,
  MLIP_REGISTRY,
  buildMlipCatalogEntries,
  canUseMlipWasmMt,
  clearMlipCache,
  getMlipPreset,
  instantiateMlipRuntime,
  isMlipMethod,
  loadMlipBundleFromFiles,
  loadMlipBundleFromMirrors,
  loadMlipBundleFromUrl,
  resolveMlipMirrorUrl,
  runLbfgsOptimization,
  runLbfgsOptimizationAsync,
  runMlipJob,
  runNumericalVibrations,
  runNumericalVibrationsAsync,
  selectFastestMlipMirror,
  sha256Hex,
  validateMlipManifest,
} from "./mlip-loader.mjs";
import {
  createWebGpuMlipRuntime,
  fp16BitsToF32,
  packWorkArenaSlots,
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
const firstLoad = await loadMlipBundleFromUrl("https://models.example/dpa4-nano", {
  fetch: mockFetch,
  caches: mockCaches,
  onProgress: evt => progressStages.push(evt.stage),
});
assert.equal(firstLoad.cacheHit, false);
assert.equal(networkFetches, 5, "first load fetches manifest + wasm + glue + 2 shards");
assert.deepEqual(firstLoad.weightsBytes, fullWeights);
assert.ok(progressStages.includes("manifest") && progressStages.includes("download") && progressStages.includes("verify"));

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

  // WGSL module splitting.
  const mods = splitMlipWgslModules(new TextDecoder().decode(gpuWgslBytes));
  assert.ok(mods.main.includes("fn main()"));
  assert.ok(mods.atomic.includes("fn scatter()"));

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
}

console.log("mlip-loader-unit-test passed");
