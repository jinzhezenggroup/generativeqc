import {
  checkWavefunctionStability,
  evaluateEspPoints,
  execute,
  readCatalog,
  runAdvancedCharges,
  runBondOrders,
  runCdft,
  runNmr,
  runPolarizability,
  runQtaim,
  runRaman,
  runTddft,
  sampleDensity,
  sampleDualDescriptor,
  sampleIgmh,
  sampleNciGrid,
  sampleNto,
  samplePlane,
} from "./engine.mjs";
import {
  BUILTIN_BASIS_MAX_Z,
  extendedBuiltinBases,
  packBasis,
  parseBasis,
  validateBasisElementCoverage,
} from "./basis.mjs";
import {isBuiltinBasisMethod} from "./methods.mjs";
import {openEriScratch} from "./eri-scratch.mjs";
import {loadWasmPackage} from "./wasm-package.mjs";
import {createOrbitalSampler} from "./orbital-sampler.mjs";
import {readOrbitalBasis} from "./webgpu-orbitals.mjs";
import {createWebGpuXcSyncClient} from "./webgpu-xc-worker.mjs";
import {
  MLIP_PREOPT_PRIORITY,
  buildMlipCatalogEntries,
  clearMlipCache,
  createMlipRuntimeRegistry,
  findCachedMlipModelId,
  getMlipPreset,
  instantiateMlipRuntime,
  isMlipMethod,
  loadCachedMlipBundle,
  loadMlipBundleFromFiles,
  loadMlipBundleFromMirrors,
  runMlipJob,
} from "./mlip-loader.mjs";

const fittingBases = new Set([
  "def2-universal-jfit",
  "def2-universal-jkfit",
  "def2-svp-rifit",
  "def2-tzvp-rifit",
  "cc-pvdz-rifit",
]);
const fittingData = new Map();
const extendedOrbitalData = new Map();

/** Load a pinned auxiliary fitting basis only when it is requested. */
async function loadFittingBasis(name) {
  if (!fittingBases.has(name)) throw new Error("请选择支持的辅助拟合基组。");
  if (!fittingData.has(name)) {
    const response = await fetch(new URL(`./basis-data/${name}.json`, import.meta.url));
    if (!response.ok) throw new Error(`不能加载辅助基组 ${name} (HTTP ${response.status})。`);
    fittingData.set(name, parseBasis(await response.text(), name));
  }
  return fittingData.get(name);
}

/** Auto-load H–Kr (Z=1..36) BSE orbital basis JSON when a built-in WASM basis (H–Ar only)
 * is requested for a molecule containing Z > 18 elements (e.g., Fe in ferrocene). */
async function loadExtendedOrbitalBasis(name) {
  const key = String(name ?? "").trim().toLowerCase();
  if (!extendedBuiltinBases.has(key)) return null;
  if (!extendedOrbitalData.has(key)) {
    const response = await fetch(new URL(`./basis-data/${key}.json`, import.meta.url));
    if (!response.ok) throw new Error(`不能加载扩展基组 ${key} (HTTP ${response.status})。`);
    extendedOrbitalData.set(key, parseBasis(await response.text(), extendedBuiltinBases.get(key)));
  }
  return extendedOrbitalData.get(key);
}

const progress = (stage, bytes = 0, total) => self.postMessage({type: "startup", stage, bytes, total});
const validSize = size => Number.isSafeInteger(size) && size > 0 ? size : undefined;

/** Compile verified, gzip-compressed shards without retaining the decoded binary. */
async function compilePackage(manifest) {
  const startedAt = performance.now();
  let downloadedAt = startedAt;
  let received = 0, total, last = -Infinity, updateTimer, transferError;
  let packageCacheStats = {hits: 0, misses: 0, totalParts: manifest?.parts?.length ?? 0, cacheHit: false};
  const publish = () => {
    clearTimeout(updateTimer); updateTimer = undefined;
    last = performance.now();
    progress("download", received, total);
  };
  try {
    const {stream, decodedBytes, glueUrl, cacheStats} = await loadWasmPackage(manifest, (bytes, expected) => {
      received = bytes; total = expected;
      const delay = 250 - (performance.now() - last);
      if (delay <= 0) publish();
      else updateTimer ??= setTimeout(publish, delay);
    }, stats => {
      downloadedAt = performance.now();
      if (stats) packageCacheStats = stats;
      publish();
      progress("compile");
    }, error => { transferError = error; });
    packageCacheStats = cacheStats ?? packageCacheStats;
    let decoded = 0;
    const checked = stream.pipeThrough(new TransformStream({
      transform(chunk, controller) {
        decoded += chunk.byteLength;
        if (decoded > decodedBytes) throw new Error("WASM 解压大小不符。");
        controller.enqueue(chunk);
      },
      flush() { if (decoded !== decodedBytes) throw new Error("WASM 解压大小不符。"); },
    }));
    const compiled = typeof WebAssembly.compileStreaming === "function"
      ? await WebAssembly.compileStreaming(new Response(checked, {headers: {"Content-Type": "application/wasm"}}))
      : await WebAssembly.compile(await new Response(checked).arrayBuffer());
    const compiledAt = performance.now();
    return {
      compiled,
      glueUrl,
      timing: {
        downloadMs: Math.max(0, downloadedAt - startedAt),
        compileMs: Math.max(0, compiledAt - downloadedAt),
        cacheHit: Boolean(packageCacheStats.cacheHit),
        cachedParts: packageCacheStats.hits ?? 0,
        totalParts: packageCacheStats.totalParts ?? 0,
      },
    };
  } catch (error) {
    // compileStreaming can mask the precise stream failure.
    throw transferError ?? error;
  } finally {
    clearTimeout(updateTimer);
  }
}

// Emscripten pthreads inside this Dedicated Worker requires nested Workers
// in addition to cross-origin isolation and SharedArrayBuffer (Safari <15.5
// and some embedded WebViews expose SAB without nested Worker support).
const canUseThreads = Boolean(
  self.crossOriginIsolated &&
  typeof SharedArrayBuffer === "function" &&
  typeof Worker === "function"
);

/** Extract a startup error payload and optional localized hint code for the page. */
function formatStartupError(error) {
  const message = error?.message || String(error);
  const isLinkError = typeof WebAssembly !== "undefined" &&
    typeof WebAssembly.LinkError === "function" &&
    error instanceof WebAssembly.LinkError;
  return {message, hint: isLinkError ? "cacheRefresh" : undefined};
}

/** Stream the binary once and count the decoded bytes passed to the compiler. */
async function compile({allowThreads = canUseThreads, onVariant} = {}) {
  if (typeof WebAssembly === "undefined") throw new Error("此浏览器未启用 WebAssembly。");
  progress("download");
  const manifestResponse = await fetch(new URL("./engine-manifest.json", import.meta.url), {cache: "no-cache"});
  if (manifestResponse.ok) {
    const manifest = await manifestResponse.json();
    const threaded = Boolean(allowThreads && manifest?.threaded);
    onVariant?.(threaded);
    const chosen = threaded ? manifest.threaded : manifest;
    return {...await compilePackage(chosen), threaded};
  }
  // The unbundled CMake output intentionally has no manifest.
  if (manifestResponse.status !== 404) throw new Error(`WASM 清单 HTTP ${manifestResponse.status}`);
  let wasmFile = "./generativeqc_web.wasm";
  let glueFile = "./generativeqc_web.mjs";
  let sizeFile = "./wasm-size.json";
  let threaded = false;
  let response;
  if (allowThreads) {
    let mtResponse;
    try {
      mtResponse = await fetch(new URL("./generativeqc_web_mt.wasm", import.meta.url), {cache: "no-cache"});
    } catch {
      // Treat network rejection on the optional MT binary like HTTP 404 so ST can load.
      mtResponse = null;
    }
    if (mtResponse?.ok) {
      response = mtResponse;
      wasmFile = "./generativeqc_web_mt.wasm";
      glueFile = "./generativeqc_web_mt.mjs";
      sizeFile = "./wasm-size-mt.json";
      threaded = true;
    }
  }
  onVariant?.(threaded);
  const glueUrl = new URL(glueFile, import.meta.url).href;
  const unbundledStart = performance.now();
  response ??= await fetch(new URL(wasmFile, import.meta.url), {cache: "no-cache"});
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  if (response.body && typeof TransformStream === "function" && typeof WebAssembly.compileStreaming === "function") {
    const encoding = response.headers.get("Content-Encoding")?.toLowerCase();
    const length = Number(response.headers.get("Content-Length"));
    let total = !encoding || encoding === "identity" ? validSize(length) : undefined;
    let bytes = 0, last = -Infinity, finished = false, updateTimer;
    let downloadedAt = unbundledStart;
    const publish = () => {
      clearTimeout(updateTimer); updateTimer = undefined;
      last = performance.now();
      progress("download", bytes, total);
    };
    const stopProgress = () => { finished = true; clearTimeout(updateTimer); };
    if (total) publish();
    else {
      // A compressed Content-Length is not comparable to browser-decoded chunks.
      // The size file is optional and must never block the download or compiler.
      fetch(new URL(sizeFile, import.meta.url), {cache: "no-cache"})
        .then(metadata => metadata.ok ? metadata.json() : null)
        .then(metadata => {
          const decodedSize = validSize(metadata?.bytes);
          if (!finished && decodedSize >= bytes) {
            total = decodedSize;
            publish();
          }
        })
        .catch(() => {});
    }
    const stream = response.body.pipeThrough(new TransformStream({
      transform(chunk, controller) {
        bytes += chunk.byteLength;
        // If files from different deployments are mixed, drop an invalid total.
        if (total && bytes > total) {
          total = undefined;
          publish();
        } else {
          const delay = 250 - (performance.now() - last);
          if (delay <= 0) publish();
          // Publish the last chunk of a burst even if no more chunks arrive.
          else updateTimer ??= setTimeout(publish, delay);
        }
        controller.enqueue(chunk);
      },
      flush() { downloadedAt = performance.now(); stopProgress(); progress("compile", bytes); },
    }));
    try {
      const compiled = await WebAssembly.compileStreaming(new Response(stream, {headers: {"Content-Type": "application/wasm"}}));
      const compiledAt = performance.now();
      return {
        compiled,
        glueUrl,
        threaded,
        timing: {
          downloadMs: Math.max(0, downloadedAt - unbundledStart),
          compileMs: Math.max(0, compiledAt - downloadedAt),
          cacheHit: false,
          cachedParts: 0,
          totalParts: 0,
        },
      };
    } finally {
      stopProgress();
    }
  }
  const binary = await response.arrayBuffer();
  const downloadedAt = performance.now();
  progress("compile", binary.byteLength);
  const compiled = await WebAssembly.compile(binary);
  const compiledAt = performance.now();
  return {
    compiled,
    glueUrl,
    threaded,
    timing: {
      downloadMs: Math.max(0, downloadedAt - unbundledStart),
      compileMs: Math.max(0, compiledAt - downloadedAt),
      cacheHit: false,
      cachedParts: 0,
      totalParts: 0,
    },
  };
}

/** Instantiate Emscripten using either a freshly compiled or cached WebAssembly.Module. */
async function instantiate(compiled, glueUrl, {threaded = false} = {}) {
  progress("runtime");
  const {default: createModule} = await import(glueUrl);
  progress("instantiate");
  const createPromise = createModule({instantiateWasm(imports, receiveInstance) {
    const instance = new WebAssembly.Instance(compiled, imports);
    receiveInstance(instance, compiled);
    return instance.exports;
  }});
  if (!threaded) return createPromise;
  // Emscripten's pthread loader rethrows each sub-worker error from worker.onerror
  // instead of rejecting createModule(). Keep the listener active on rejection so
  // late sibling pthread errors cannot escape to the page before it terminates this
  // worker and starts a clean single-threaded replacement.
  let onError;
  let succeeded = false;
  try {
    const instance = await new Promise((resolve, reject) => {
      onError = event => {
        event.preventDefault?.();
        reject(event.error ?? new Error(event.message || "WASM 多线程 Worker 初始化失败。"));
      };
      self.addEventListener("error", onError);
      createPromise.then(resolve, reject);
    });
    succeeded = true;
    return instance;
  } finally {
    if (succeeded && onError) self.removeEventListener("error", onError);
  }
}

function publishReady(instance, compiled, glueUrl, startup) {
  const rawCatalog = readCatalog(instance);
  const catalog = {
    ...rawCatalog,
    methods: [...rawCatalog.methods, ...buildMlipCatalogEntries()],
  };
  const threads = typeof instance._gqc_web_thread_count === "function" ? instance._gqc_web_thread_count() : 1;
  const telemetry = startup ? {...startup, threadCount: threads} : undefined;
  try {
    self.postMessage({type: "ready", catalog, compiledModule: compiled, glueUrl, threads, startup: telemetry});
  } catch {
    // Some environments disallow structured cloning of WebAssembly.Module.
    self.postMessage({type: "ready", catalog, threads, startup: telemetry});
  }
}

let module;
let webgpuAccelEnabled = true;
let webgpuXcClient = null;
let webgpuXcAdapterLabel = "";

function syncWebGpuXcModuleState() {
  if (!module) return;
  const active = Boolean(webgpuAccelEnabled && webgpuXcClient);
  module.__gqcWebGpuXcBridge = active ? webgpuXcClient : null;
  if (typeof module._gqc_web_set_webgpu_xc_enabled === "function") {
    module._gqc_web_set_webgpu_xc_enabled(active ? 1 : 0);
  }
}

const workerParams = new URL(import.meta.url).searchParams;
const waitForInit = workerParams.get("reuse") === "1";
const allowThreadsDefault = canUseThreads && workerParams.get("threads") !== "0";
const reportVariant = threaded => self.postMessage({type: "startup-variant", threaded});

async function bootFresh() {
  let attemptedThreaded = false;
  try {
    const {compiled, glueUrl, threaded, timing} = await compile({
      allowThreads: allowThreadsDefault,
      onVariant: usedThreads => {
        attemptedThreaded = usedThreads;
        reportVariant(usedThreads);
      },
    });
    const instStart = performance.now();
    module = await instantiate(compiled, glueUrl, {threaded});
    syncWebGpuXcModuleState();
    const instantiateMs = Math.max(0, performance.now() - instStart);
    const startup = {
      downloadMs: Math.round(timing?.downloadMs ?? 0),
      compileMs: Math.round(timing?.compileMs ?? 0),
      instantiateMs: Math.round(instantiateMs),
      cacheHit: Boolean(timing?.cacheHit),
      cachedParts: timing?.cachedParts ?? 0,
      totalParts: timing?.totalParts ?? 0,
      threaded: Boolean(threaded),
      moduleReused: false,
    };
    publishReady(module, compiled, glueUrl, startup);
  } catch (error) {
    if (attemptedThreaded) {
      // Ask the page to terminate this tainted worker (tearing down any spawned
      // sibling pthread workers) and launch a clean single-threaded worker.
      self.postMessage({type: "mt-fallback", ...formatStartupError(error)});
      return;
    }
    self.postMessage({type: "startup-error", ...formatStartupError(error)});
  }
}

if (!waitForInit) {
  await bootFresh();
}

// A single Worker serializes jobs; cancellation terminates its native instance.
let orbitalSource;
let lastJobSolvation = null;
let orbitalSampler;
let orbitalSamplerModule;
const mlipRuntimes = createMlipRuntimeRegistry();

async function loadRemoteMlipWithFallback(modelId, mirror = "auto", customUrl = "", onProgress = () => {}) {
  const preset = getMlipPreset(modelId);
  if (!preset) throw new Error(`Unknown MLIP model: ${modelId}`);
  const {bundle, mirror: resolvedMirror} = await loadMlipBundleFromMirrors(preset, {
    mirror,
    customUrl,
    preferWebGpu: webgpuAccelEnabled,
    onProgress: evt => onProgress({...evt, modelId}),
  });
  onProgress({stage: "instantiate", loaded: 1, total: 1, cacheHit: bundle.cacheHit, mirror: resolvedMirror, modelId});
  const runtime = await instantiateMlipRuntime(bundle, {preferWebGpu: webgpuAccelEnabled});
  mlipRuntimes.register([modelId], runtime, {
    sourceKind: "remote",
    mirror: mirror || "auto",
    resolvedMirror,
    customUrl,
  });
  return {runtime, mirror: resolvedMirror};
}

/** Resolve an already-loaded or offline-cached DPA4-OMol25 runtime for DFT pre-optimization.
 * Strictly never triggers network fetches; returns null if no DPA4 model is locally cached. */
async function resolveCachedMlipPreOptRuntime() {
  for (const modelId of MLIP_PREOPT_PRIORITY) {
    const existing = mlipRuntimes.getLoaded(modelId);
    if (existing) return {modelId, runtime: existing};
  }
  const cachedId = await findCachedMlipModelId();
  if (!cachedId) return null;
  const bundle = await loadCachedMlipBundle(cachedId);
  if (!bundle) return null;
  const runtime = await instantiateMlipRuntime(bundle);
  mlipRuntimes.register([cachedId], runtime, {sourceKind: "cache", mirror: "auto"});
  self.postMessage({
    type: "mlip-loaded",
    modelId: cachedId,
    manifest: runtime.manifest,
    source: "cache",
    cacheHit: true,
  });
  return {modelId: cachedId, runtime};
}

function getOrbitalSampler() {
  if (!orbitalSampler || orbitalSamplerModule !== module) {
    orbitalSampler?.destroy();
    orbitalSampler = createOrbitalSampler(module);
    orbitalSamplerModule = module;
  }
  return orbitalSampler;
}

self.onmessage = async event => {
  const {data} = event;
  if (data.type === "webgpu-xc-channel") {
    webgpuXcClient?.close();
    webgpuXcClient = null;
    webgpuXcAdapterLabel = "";
    if (typeof data.enabled === "boolean") webgpuAccelEnabled = data.enabled;
    const port = event.ports?.[0];
    if (port && data.ctrlSab && data.dataSab) {
      webgpuXcAdapterLabel = String(data.adapterLabel ?? "");
      webgpuXcClient = createWebGpuXcSyncClient(port, data.ctrlSab, data.dataSab, {
        getWasmModule: () => module,
        isEnabled: () => webgpuAccelEnabled,
        onFatalError: reason => self.postMessage({type: "webgpu-xc-fallback", reason}),
      });
    }
    syncWebGpuXcModuleState();
    return;
  }
  if (data.type === "webgpu-config") {
    const nextEnabled = Boolean(data.enabled);
    if (nextEnabled !== webgpuAccelEnabled) {
      webgpuAccelEnabled = nextEnabled;
      // Release cached MLIP runtimes so the next job honours the updated WebGPU toggle.
      mlipRuntimes.clear();
    }
    syncWebGpuXcModuleState();
    return;
  }
  if (data.type === "init") {
    if (typeof WebAssembly !== "undefined" && data.compiledModule instanceof WebAssembly.Module &&
        typeof data.glueUrl === "string") {
      const threaded = /generativeqc_web_mt\.mjs(?:$|[?#])/.test(data.glueUrl);
      if (!threaded || allowThreadsDefault) {
        reportVariant(threaded);
        try {
          const instStart = performance.now();
          module = await instantiate(data.compiledModule, data.glueUrl, {threaded});
          syncWebGpuXcModuleState();
          const instantiateMs = Math.max(0, performance.now() - instStart);
          publishReady(module, data.compiledModule, data.glueUrl, {
            downloadMs: 0,
            compileMs: 0,
            instantiateMs: Math.round(instantiateMs),
            cacheHit: true,
            cachedParts: 0,
            totalParts: 0,
            threaded: Boolean(threaded),
            moduleReused: true,
          });
          return;
        } catch (error) {
          if (threaded) {
            self.postMessage({type: "mt-fallback", ...formatStartupError(error)});
            return;
          }
          // Fall back to a fresh startup if reusing a cloned ST module fails.
        }
      }
    }
    await bootFresh();
    return;
  }
  if (data.type === "orbital") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的轨道已失效，请重新运行。");
      const exactFp64 = Boolean(data.exactFp64);
      const volume = await getOrbitalSampler().sample(orbitalSource, data.spin, data.index, undefined, {
        jobId: data.jobId,
        exactFp64: exactFp64 || !webgpuAccelEnabled,
      });
      self.postMessage({
        type: "orbital",
        id: data.id,
        volume,
        exactFp64,
        backend: volume.backend,
        elapsedMs: volume.elapsedMs,
      }, [volume.values.buffer]);
    } catch (error) {
      self.postMessage({type: "orbital-error", id: data.id, message: error.message});
    }
    return;
  }
  if (data.type === "density") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的电子密度已失效，请重新运行。");
      const started = performance.now();
      const volume = sampleDensity(module, orbitalSource, data.mode ?? 0);
      const elapsedMs = performance.now() - started;
      self.postMessage({
        type: "density",
        id: data.id,
        mode: data.mode ?? 0,
        volume,
        elapsedMs,
      }, [volume.values.buffer]);
    } catch (error) {
      self.postMessage({type: "density-error", id: data.id, message: error.message});
    }
    return;
  }
  if (data.type === "esp") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的静电势已失效，请重新运行。");
      const started = performance.now();
      const positions = data.positions instanceof Float64Array
        ? data.positions : new Float64Array(data.positions);
      const values = evaluateEspPoints(module, positions);
      const elapsedMs = performance.now() - started;
      self.postMessage({
        type: "esp",
        id: data.id,
        values,
        elapsedMs,
      }, [values.buffer]);
    } catch (error) {
      self.postMessage({type: "esp-error", id: data.id, message: error.message});
    }
    return;
  }
  if (data.type === "sample-plane") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const started = performance.now();
      const values = samplePlane(module, data.planeSpec, data.fieldKind ?? 1, data.orbitalIndex ?? 0);
      const elapsedMs = performance.now() - started;
      self.postMessage({
        type: "plane",
        id: data.id,
        fieldKind: data.fieldKind ?? 1,
        orbitalIndex: data.orbitalIndex ?? 0,
        planeSpec: data.planeSpec,
        values,
        elapsedMs,
      }, [values.buffer]);
    } catch (error) {
      self.postMessage({type: "plane-error", id: data.id, message: error.message});
    }
    return;
  }
  if (data.type === "sample-nci") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const started = performance.now();
      const nciData = sampleNciGrid(module, data.gridSpec);
      const elapsedMs = performance.now() - started;
      self.postMessage({
        type: "nci",
        id: data.id,
        nciData,
        elapsedMs,
      }, [nciData.rdg.buffer, nciData.signLambda2Rho.buffer]);
    } catch (error) {
      self.postMessage({type: "nci-error", id: data.id, message: error.message});
    }
    return;
  }
  if (data.type === "orbital-basis") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数基组已失效，请重新运行。");
      const basis = readOrbitalBasis(module);
      if (!basis) throw new Error("当前计算未提供可导出的轨道基组与 MO 系数。");
      self.postMessage({type: "orbital-basis", id: data.id, jobId: data.jobId, basis});
    } catch (error) {
      self.postMessage({type: "orbital-basis-error", id: data.id, jobId: data.jobId, message: error.message});
    }
    return;
  }
  if (data.type === "tddft") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const result = runTddft(module, {
        nRoots: data.nRoots ?? 6,
        rpa: data.rpa !== false,
        triplet: Boolean(data.triplet),
      });
      self.postMessage({type: "tddft", id: data.id, result});
    } catch (error) {
      self.postMessage({type: "tddft-error", id: data.id, message: error?.message || String(error)});
    }
    return;
  }
  if (data.type === "nto") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const started = performance.now();
      const volume = sampleNto(module, orbitalSource, data.stateIndex, data.kind ?? 0, data.pairIndex ?? 0);
      const elapsedMs = performance.now() - started;
      self.postMessage({
        type: "nto",
        id: data.id,
        stateIndex: data.stateIndex,
        kind: data.kind ?? 0,
        volume,
        elapsedMs,
      }, [volume.values.buffer]);
    } catch (error) {
      self.postMessage({type: "nto-error", id: data.id, message: error?.message || String(error)});
    }
    return;
  }
  if (data.type === "polarizability") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const result = runPolarizability(module);
      self.postMessage({type: "polarizability", id: data.id, result});
    } catch (error) {
      self.postMessage({type: "polarizability-error", id: data.id, message: error?.message || String(error)});
    }
    return;
  }
  if (data.type === "nmr") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const result = runNmr(module);
      self.postMessage({type: "nmr", id: data.id, result});
    } catch (error) {
      self.postMessage({type: "nmr-error", id: data.id, message: error?.message || String(error)});
    }
    return;
  }
  if (data.type === "raman") {
    try {
      let ramanJob = data.job;
      if (ramanJob?.auxiliaryBasis && !ramanJob.auxiliaryData) {
        const basis = await loadFittingBasis(ramanJob.auxiliaryBasis);
        ramanJob = {...ramanJob, auxiliaryData: packBasis(basis, ramanJob.numbers).data};
      }
      // Forward the parent calculation's C-PCM solvation when not already carried on the request
      // so displaced Raman SCF evaluations match the solvated vibrational modes.
      const parentSolvation = ramanJob?.solvation ?? orbitalSource?.solvation ?? lastJobSolvation;
      if (ramanJob && parentSolvation && !ramanJob.solvation) {
        ramanJob = {...ramanJob, solvation: parentSolvation};
      }
      const result = runRaman(module, ramanJob, data.modes);
      self.postMessage({type: "raman", id: data.id, result});
    } catch (error) {
      self.postMessage({type: "raman-error", id: data.id, message: error?.message || String(error)});
    }
    return;
  }
  if (data.type === "bond-orders") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const started = performance.now();
      const result = runBondOrders(module);
      self.postMessage({type: "bond-orders", id: data.id, result, elapsedMs: performance.now() - started});
    } catch (error) {
      self.postMessage({type: "bond-orders-error", id: data.id, message: error.message});
    }
    return;
  }
  if (data.type === "advanced-charges") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const started = performance.now();
      const result = runAdvancedCharges(module);
      self.postMessage({type: "advanced-charges", id: data.id, result, elapsedMs: performance.now() - started});
    } catch (error) {
      self.postMessage({type: "advanced-charges-error", id: data.id, message: error.message});
    }
    return;
  }
  if (data.type === "qtaim") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const started = performance.now();
      const result = runQtaim(module);
      self.postMessage({type: "qtaim", id: data.id, result, elapsedMs: performance.now() - started});
    } catch (error) {
      self.postMessage({type: "qtaim-error", id: data.id, message: error.message});
    }
    return;
  }
  if (data.type === "sample-igmh") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const started = performance.now();
      const flags = data.fragAFlags instanceof Int32Array
        ? data.fragAFlags : new Int32Array(data.fragAFlags);
      const igmhData = sampleIgmh(module, flags, data.gridSpec);
      self.postMessage({
        type: "igmh",
        id: data.id,
        igmhData,
        elapsedMs: performance.now() - started,
      }, [igmhData.dgInter.buffer, igmhData.signLambda2Rho.buffer]);
    } catch (error) {
      self.postMessage({type: "igmh-error", id: data.id, message: error.message});
    }
    return;
  }
  if (data.type === "cdft") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const started = performance.now();
      let job = data.job ?? null;
      if (data.exact3State && job?.auxiliaryBasis && !job.auxiliaryData) {
        const basis = await loadFittingBasis(job.auxiliaryBasis);
        job = {...job, auxiliaryData: packBasis(basis, job.numbers).data};
      }
      // Ensure E(N+1) and E(N-1) use the same C-PCM solvent model as E(N).
      if (data.exact3State && job && !job.solvation && orbitalSource?.solvation) {
        job = {...job, solvation: orbitalSource.solvation};
      }
      const result = runCdft(module, Boolean(data.exact3State), job, data.energyNHa ?? 0);
      self.postMessage({type: "cdft", id: data.id, result, elapsedMs: performance.now() - started});
    } catch (error) {
      self.postMessage({type: "cdft-error", id: data.id, message: error.message});
    }
    return;
  }
  if (data.type === "sample-dual-descriptor") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const started = performance.now();
      const volume = sampleDualDescriptor(module, orbitalSource, Boolean(data.use3State));
      self.postMessage({
        type: "dual-descriptor",
        id: data.id,
        volume,
        elapsedMs: performance.now() - started,
      }, [volume.values.buffer]);
    } catch (error) {
      self.postMessage({type: "dual-descriptor-error", id: data.id, message: error.message});
    }
    return;
  }
  if (data.type === "stability") {
    try {
      if (orbitalSource?.id !== data.jobId) throw new Error("该计算的波函数已失效，请重新运行。");
      const started = performance.now();
      const stability = checkWavefunctionStability(module);
      const elapsedMs = performance.now() - started;
      self.postMessage({type: "stability", id: data.id, jobId: data.jobId, stability, elapsedMs});
    } catch (error) {
      self.postMessage({type: "stability-error", id: data.id, jobId: data.jobId, message: error.message});
    }
    return;
  }
  if (data.type === "mlip-load-local") {
    try {
      const bundle = await loadMlipBundleFromFiles(data.files);
      const runtime = await instantiateMlipRuntime(bundle, {preferWebGpu: webgpuAccelEnabled});
      const targetId = data.modelId || bundle.manifest.model_id;
      const ids = [targetId];
      // Also register under the manifest's own model_id when different; replacing either key
      // later purges all aliases pointing to this runtime before destruction.
      if (bundle.manifest.model_id && bundle.manifest.model_id !== targetId) {
        ids.push(bundle.manifest.model_id);
      }
      mlipRuntimes.register(ids, runtime, {sourceKind: "local"});
      self.postMessage({
        type: "mlip-loaded",
        modelId: targetId,
        manifest: bundle.manifest,
        backend: runtime.backend,
        threads: runtime.threads,
        adapter: runtime.adapterLabel,
        source: "local",
        cacheHit: false,
      });
    } catch (error) {
      self.postMessage({type: "mlip-error", modelId: data.modelId, message: error?.message || String(error)});
    }
    return;
  }
  if (data.type === "mlip-load-remote") {
    try {
      const {runtime, mirror} = await loadRemoteMlipWithFallback(
        data.modelId,
        data.mirror,
        data.customUrl,
        progressEvent => self.postMessage({type: "mlip-progress", ...progressEvent}),
      );
      self.postMessage({
        type: "mlip-loaded",
        modelId: data.modelId,
        manifest: runtime.manifest,
        backend: runtime.backend,
        threads: runtime.threads,
        adapter: runtime.adapterLabel,
        source: mirror,
        cacheHit: runtime.cacheHit,
      });
    } catch (error) {
      self.postMessage({type: "mlip-error", modelId: data.modelId, message: error?.message || String(error)});
    }
    return;
  }
  if (data.type === "mlip-clear-cache") {
    try {
      mlipRuntimes.clear();
      await clearMlipCache();
      self.postMessage({type: "mlip-cache-cleared"});
    } catch (error) {
      self.postMessage({type: "mlip-error", message: error?.message || String(error)});
    }
    return;
  }
  orbitalSource = undefined;
  lastJobSolvation = null;
  orbitalSampler?.invalidate();
  const publish = (phase, count = 0, detail) => self.postMessage({type: "job-progress", id: data.id, phase, count, detail});
  if (isMlipMethod(data.job?.method)) {
    try {
      const modelId = data.job.method;
      const cfg = data.job.mlipConfig ?? {};
      let runtime = mlipRuntimes.getForSource(modelId, cfg);
      if (!runtime) {
        publish("mlip-load", 0);
        const loaded = await loadRemoteMlipWithFallback(
          modelId,
          cfg.mirror || "auto",
          cfg.customUrl || "",
          progressEvent => self.postMessage({type: "mlip-progress", ...progressEvent}),
        );
        runtime = loaded.runtime;
        self.postMessage({
          type: "mlip-loaded",
          modelId,
          manifest: runtime.manifest,
          backend: runtime.backend,
          threads: runtime.threads,
          adapter: runtime.adapterLabel,
          source: loaded.mirror,
          cacheHit: runtime.cacheHit,
        });
      }
      const result = await runMlipJob(runtime, data.job, (phase, count, detail) => publish(phase, count, detail));
      self.postMessage({type: "result", id: data.id, result});
    } catch (error) {
      self.postMessage({type: "error", id: data.id, message: error?.message || String(error)});
    }
    return;
  }
  let scratch;
  try {
    let stage2Job = data.job;
    let xtbPreOptMeta;
    let xtbTrajectory = null;
    const shouldPreOpt = Boolean(
      data.job.optimize &&
      data.job.task !== "ts" &&
      data.job.xtbPreOptimize &&
      !isBuiltinBasisMethod(data.job.method),
    );
    if (shouldPreOpt) {
      let preOptCompleted = false;
      let mlipFallbackReason = "";
      if (data.job.preOptEngine !== "xtb") {
        let cachedMlip = null;
        try {
          cachedMlip = await resolveCachedMlipPreOptRuntime();
        } catch (cacheErr) {
          mlipFallbackReason = cacheErr?.message || String(cacheErr);
        }
        if (cachedMlip) {
          const shortLabel = (getMlipPreset(cachedMlip.modelId)?.label || cachedMlip.modelId)
            .replace(/\s*\(OMol25\)$/i, "");
          publish("mlip-preopt", 0, shortLabel);
          try {
            const preOptResult = await runMlipJob(
              cachedMlip.runtime,
              {
                numbers: data.job.numbers,
                coordinates: data.job.coordinates,
                charge: data.job.charge,
                multiplicity: data.job.multiplicity,
                method: cachedMlip.modelId,
                basis: "",
                withForces: false,
                optimize: true,
                solverOptions: {maxOptSteps: 30, optForceTolerance: 3e-4},
              },
              (phase, count) => {
                if (phase === "geometry") publish("mlip-preopt", count, shortLabel);
              },
            );
            if (
              Array.isArray(preOptResult.coordinates) &&
              preOptResult.coordinates.length === data.job.coordinates.length &&
              preOptResult.coordinates.every(Number.isFinite)
            ) {
              stage2Job = {...data.job, coordinates: preOptResult.coordinates};
              if (Array.isArray(preOptResult.trajectory) && preOptResult.trajectory.length > 1) {
                xtbTrajectory = preOptResult.trajectory.map(frame => ({...frame, stage: "mlip"}));
              }
              xtbPreOptMeta = {
                status: "completed",
                engine: "mlip",
                modelId: cachedMlip.modelId,
                label: `${shortLabel} (cached)`,
                steps: preOptResult.iterations,
                energy: preOptResult.energy,
                maxForce: preOptResult.residual,
                seconds: preOptResult.wasmSeconds,
              };
              preOptCompleted = true;
            } else {
              mlipFallbackReason = `${shortLabel} returned non-finite coordinates.`;
              publish("mlip-preopt-fallback", 0, shortLabel);
            }
          } catch (mlipPreOptErr) {
            // Fail-closed fallback: any MLIP pre-opt error falls back cleanly to GFN2-xTB.
            mlipFallbackReason = mlipPreOptErr?.message || String(mlipPreOptErr);
            publish("mlip-preopt-fallback", 0, shortLabel);
          }
        }
      }
      if (!preOptCompleted) {
        publish("xtb-preopt", 0);
        let preOptLastEval = 0;
        module.onJobProgress = (code, count) => {
          // Phase 5 is Geometry evaluation inside native geometry::minimize.
          if (code === 5 && count !== preOptLastEval) {
            preOptLastEval = count;
            publish("xtb-preopt", count);
          }
        };
        try {
          const preOptResult = execute(module, {
            numbers: data.job.numbers,
            coordinates: data.job.coordinates,
            charge: data.job.charge,
            multiplicity: data.job.multiplicity,
            method: "gfn2-xtb",
            basis: "",
            withForces: false,
            optimize: true,
            ...(data.job.solvation ? {solvation: data.job.solvation} : {}),
            solverOptions: {maxOptSteps: 30},
          });
          if (
            Array.isArray(preOptResult.coordinates) &&
            preOptResult.coordinates.length === data.job.coordinates.length &&
            preOptResult.coordinates.every(Number.isFinite)
          ) {
            stage2Job = {...data.job, coordinates: preOptResult.coordinates};
            if (Array.isArray(preOptResult.trajectory) && preOptResult.trajectory.length > 1) {
              xtbTrajectory = preOptResult.trajectory.map(frame => ({...frame, stage: "xtb"}));
            }
            xtbPreOptMeta = {
              status: "completed",
              engine: "xtb",
              label: "GFN2-xTB",
              steps: preOptResult.iterations,
              energy: preOptResult.energy,
              maxForce: preOptResult.residual,
              seconds: preOptResult.wasmSeconds,
              ...(mlipFallbackReason ? {mlipFallbackReason} : {}),
            };
          } else {
            xtbPreOptMeta = {
              status: "skipped",
              engine: "xtb",
              label: "GFN2-xTB",
              reason: "GFN2-xTB returned non-finite coordinates.",
              ...(mlipFallbackReason ? {mlipFallbackReason} : {}),
            };
            publish("xtb-preopt-fallback", 0, xtbPreOptMeta.reason);
          }
        } catch (preOptError) {
          // Safety fallback: unsupported elements/spin or xTB failure never blocks Stage 2 DFT.
          xtbPreOptMeta = {
            status: "skipped",
            engine: "xtb",
            label: "GFN2-xTB",
            reason: preOptError?.message || String(preOptError),
            ...(mlipFallbackReason ? {mlipFallbackReason} : {}),
          };
          publish("xtb-preopt-fallback", 0, xtbPreOptMeta.reason);
        } finally {
          module.onJobProgress = undefined;
        }
      }
      publish("stage2-opt", 0);
    }
    // Seamless Z > 18 orbital basis fallback: when a built-in H–Ar basis (def2-svp, def2-tzvp,
    // sto-3g) is requested for 4th-row / 1st-row transition metals (Z=19..36, e.g. Fe), load its
    // full H–Kr BSE JSON asset and pass packed basisData directly into WASM.
    if (
      !stage2Job.basisData &&
      !isBuiltinBasisMethod(stage2Job.method) &&
      Array.isArray(stage2Job.numbers) &&
      stage2Job.numbers.some(z => z > BUILTIN_BASIS_MAX_Z)
    ) {
      const normMethod = String(stage2Job.method ?? "").trim().toLowerCase();
      const isBoundComposite = normMethod.startsWith("r2scan-3c");
      const normBasis = String(stage2Job.basis ?? "").trim().toLowerCase();
      if (!isBoundComposite && extendedBuiltinBases.has(normBasis)) {
        const extBasis = await loadExtendedOrbitalBasis(normBasis);
        const coverageErr = validateBasisElementCoverage({
          methodId: stage2Job.method,
          basisId: normBasis,
          basisLabel: extendedBuiltinBases.get(normBasis),
          numbers: stage2Job.numbers,
          parsedBasis: extBasis,
          lang: stage2Job.lang || "zh",
        });
        if (coverageErr) throw new Error(coverageErr);
        const packed = packBasis(extBasis, stage2Job.numbers);
        stage2Job = {
          ...stage2Job,
          basisData: packed.data,
          basisRepresentation: packed.representation,
          basisVersion: extBasis.version,
        };
      } else {
        const coverageErr = validateBasisElementCoverage({
          methodId: stage2Job.method,
          methodFixedBasis: isBoundComposite ? "def2-mTZVPP" : "",
          basisId: normBasis,
          numbers: stage2Job.numbers,
          lang: stage2Job.lang || "zh",
        });
        if (coverageErr) throw new Error(coverageErr);
      }
    }
    if (stage2Job.auxiliaryBasis) {
      publish("auxiliary");
      let auxName = stage2Job.auxiliaryBasis;
      let auxBasis = await loadFittingBasis(auxName);
      const missingAux = stage2Job.numbers.some(z => !auxBasis.elements.has(z));
      if (missingAux && auxName !== "def2-svp-rifit") {
        // Fall back to Z=1..86 -rifit set when custom heavy-element (Z > 36) basis is used.
        const fallbackAux = await loadFittingBasis("def2-svp-rifit");
        if (!stage2Job.numbers.some(z => !fallbackAux.elements.has(z))) {
          auxName = "def2-svp-rifit";
          auxBasis = fallbackAux;
        }
      }
      stage2Job = {
        ...stage2Job,
        auxiliaryBasis: auxName,
        auxiliaryData: packBasis(auxBasis, stage2Job.numbers).data,
      };
    }
    if (stage2Job.integralScratch !== false && !stage2Job.optimize && stage2Job.task !== "ts" && !stage2Job.auxiliaryBasis &&
        stage2Job.vibrationTemperature === undefined && !isBuiltinBasisMethod(stage2Job.method)) {
      scratch = await openEriScratch();
      module.eriScratch = scratch;
    }
    // Called synchronously from Wasm. postMessage can reach the main thread
    // while the Worker is busy; a Worker-side timer cannot run in that interval.
    const phases = [null, "preparation", "electronic", "scf", "forces", "geometry", "results", "vibrations"];
    let lastPhase, lastScf = -Infinity;
    module.onJobProgress = (code, count) => {
      const phase = phases[code];
      if (!phase) return;
      if (phase === "scf") {
        const now = performance.now();
        if (lastPhase === phase && now - lastScf < 250) return;
        lastScf = now;
      }
      lastPhase = phase;
      publish(phase, count);
    };
    if (typeof module._gqc_web_set_webgpu_xc_enabled === "function") {
      const jobWantsWebGpu = stage2Job.webgpuXcEnabled !== false;
      const enableForJob = Boolean(webgpuAccelEnabled && webgpuXcClient && jobWantsWebGpu);
      module.__gqcWebGpuXcBridge = enableForJob ? webgpuXcClient : null;
      module._gqc_web_set_webgpu_xc_enabled(enableForJob ? 1 : 0);
    }
    const result = execute(module, stage2Job);
    syncWebGpuXcModuleState();
    if (result.diagnostics?.webgpuXcCalls > 0 && webgpuXcAdapterLabel) {
      result.diagnostics.webgpuAdapter = webgpuXcAdapterLabel;
    }
    if (xtbPreOptMeta) {
      result.diagnostics.xtbPreOpt = xtbPreOptMeta;
      if (xtbPreOptMeta.status === "completed" && Number.isFinite(xtbPreOptMeta.seconds)) {
        result.wasmSeconds += xtbPreOptMeta.seconds;
      }
      // Keep Stage 2's energy-consistent trajectory whenever it took >= 1 step;
      // fall back to Stage 1 xTB trajectory if Stage 2 converged immediately at step 0.
      if ((!Array.isArray(result.trajectory) || result.trajectory.length <= 1) && xtbTrajectory) {
        result.trajectory = xtbTrajectory;
      }
    }
    if (scratch?.stats.writtenBytes || scratch?.stats.failures) {
      result.diagnostics.integralScratch = {...scratch.stats};
    }
    lastJobSolvation = stage2Job.solvation ?? null;
    if (result.orbitals?.canSample) {
      orbitalSource = {
        id: data.id,
        numbers: stage2Job.numbers,
        coordinates: result.coordinates,
        solvation: lastJobSolvation,
      };
    }
    self.postMessage({type: "result", id: data.id, result});
  } catch (error) {
    self.postMessage({type: "error", id: data.id, message: error.message});
  } finally {
    if (module) module.onJobProgress = module.eriScratch = undefined;
    scratch?.close();
  }
};
