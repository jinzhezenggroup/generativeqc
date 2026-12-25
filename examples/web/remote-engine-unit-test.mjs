import assert from "node:assert/strict";
import {
  checkServerHealth,
  executeRemoteJob,
  fetchServerCatalog,
  normalizeServerUrl,
  parseBackendHash,
  probeLocalEngine,
  serializeRemoteJob,
} from "./remote-engine.mjs";

// 1. URL validation and normalization.
assert.equal(normalizeServerUrl("http://127.0.0.1:8787/"), "http://127.0.0.1:8787");
assert.equal(normalizeServerUrl("  https://qc.example.org/api/// "), "https://qc.example.org/api");
assert.throws(() => normalizeServerUrl(""), /请输入/);
assert.throws(() => normalizeServerUrl("not a url"), /无效/);
assert.throws(() => normalizeServerUrl("file:///etc/passwd"), /仅支持 http/);

// 2. Health check and catalog retrieval forward Bearer token and validate shape.
const calls = [];
const mockFetch = async (url, init) => {
  calls.push({url, method: init.method, headers: init.headers, body: init.body ? JSON.parse(init.body) : undefined});
  if (url.endsWith("/health")) {
    return new Response(JSON.stringify({ok: true, device: "cuda", threads: 16}), {status: 200});
  }
  if (url.endsWith("/catalog")) {
    return new Response(JSON.stringify({
      methods: [{name: "rhf", cpu: true, cuda: true, dft: false, forces: true, basis: "", reason: ""}],
      bases: ["sto-3g", "def2-svp"],
    }), {status: 200});
  }
  if (url.endsWith("/run")) {
    return new Response(JSON.stringify({
      energy: -1.1167143,
      iterations: 2,
      residual: 0.0,
      optimized: false,
      coordinates: [0, 0, 0, 0, 0, 0.74],
      forces: null,
      diagnostics: {electronicIterations: 2},
      orbitals: null,
      backendSeconds: 0.012,
      serverDevice: "cuda",
    }), {status: 200});
  }
  if (url.endsWith("/optimize")) {
    return new Response(JSON.stringify({
      energy: -1.1175,
      iterations: 3,
      residual: 1e-5,
      optimized: true,
      coordinates: [0, 0, 0, 0, 0, 0.712],
      forces: [0, 0, 0, 0, 0, 0],
      diagnostics: {electronicIterations: 2, geometryEvaluations: [[-1.1, 0.05], [-1.1175, 1e-5]]},
      orbitals: null,
      backendSeconds: 0.045,
      serverDevice: "cpu",
    }), {status: 200});
  }
  if (url.endsWith("/vibrations")) {
    return new Response(JSON.stringify({
      temperatureK: 298.15,
      stepBohr: 0.005,
      rigidCount: 5,
      asymmetry: 1e-9,
      stationary: true,
      maxForceEhBohr: 1e-5,
      forceToleranceEhBohr: 1e-3,
      modes: [{frequencyCm1: 4400.0, displacements: [0, 0, -1, 0, 0, 1]}],
      thermo: {zpeKJMol: 26.3},
    }), {status: 200});
  }
  return new Response(JSON.stringify({error: "not found"}), {status: 404});
};

const health = await checkServerHealth("http://127.0.0.1:8787/", {token: "secret-123", fetchImpl: mockFetch});
assert.equal(health.device, "cuda");
assert.equal(calls.at(-1).headers.Authorization, "Bearer secret-123");

const catalog = await fetchServerCatalog("http://127.0.0.1:8787", {token: "secret-123", fetchImpl: mockFetch});
assert.equal(catalog.methods.length, 1);
assert.deepEqual(catalog.bases, ["sto-3g", "def2-svp"]);

// 3. Serialization converts typed arrays cleanly and omits extraneous internal fields.
const serialized = serializeRemoteJob({
  numbers: new Int32Array([1, 1]),
  coordinates: new Float64Array([0, 0, 0, 0, 0, 0.74]),
  charge: 0,
  multiplicity: 1,
  method: "pbe-rks",
  basis: "def2-svp",
  grid: 3,
  auxiliaryBasis: "def2-universal-jfit",
  scfDensityFitting: true,
  withForces: false,
  optimize: false,
});
assert.deepEqual(serialized.numbers, [1, 1]);
assert.equal(serialized.auxiliaryBasis, "def2-universal-jfit");

// 4. Single-point execution and optimization + vibration follow-up.
const sp = await executeRemoteJob("http://127.0.0.1:8787", {
  numbers: [1, 1], coordinates: [0, 0, 0, 0, 0, 0.74], charge: 0, multiplicity: 1,
  method: "rhf", basis: "sto-3g", withForces: false, optimize: false,
}, {fetchImpl: mockFetch});
assert.equal(sp.remoteBackend, true);
assert.equal(sp.serverDevice, "cuda");
assert.equal(sp.wasmSeconds, 0.012);

const optVib = await executeRemoteJob("http://127.0.0.1:8787", {
  numbers: [1, 1], coordinates: [0, 0, 0, 0, 0, 1.0], charge: 0, multiplicity: 1,
  method: "rhf", basis: "sto-3g", withForces: false, optimize: true, vibrationTemperature: 298.15,
}, {fetchImpl: mockFetch});
assert.equal(optVib.optimized, true);
assert.equal(optVib.vibrations.modes.length, 1);
assert.equal(calls.at(-1).body.coordinates[5], 0.712, "vibrations must evaluate optimized coordinates");

// 5. Vibration failure preserves primary single-point result in vibrationError.
const vibFailFetch = async (url, init) => {
  if (url.endsWith("/vibrations")) {
    return new Response(JSON.stringify({error: "Analytic forces unavailable"}), {status: 500});
  }
  return mockFetch(url, init);
};
const spVibFail = await executeRemoteJob("http://127.0.0.1:8787", {
  numbers: [1, 1], coordinates: [0, 0, 0, 0, 0, 0.74], charge: 0, multiplicity: 1,
  method: "rhf", basis: "sto-3g", optimize: false, vibrationTemperature: 298.15,
}, {fetchImpl: vibFailFetch});
assert.equal(spVibFail.energy, -1.1167143);
assert.match(spVibFail.vibrationError, /Analytic forces unavailable/);

// 5b. Two-stage GFN2-xTB -> DFT pre-optimization (success path and graceful fallback path).
const stageCalls = [];
const stagesSeen = [];
const twoStageFetch = async (url, init) => {
  const body = init.body ? JSON.parse(init.body) : undefined;
  stageCalls.push({url, method: body?.method, coords: body?.coordinates});
  if (body?.method === "gfn2-xtb") {
    return new Response(JSON.stringify({
      energy: -0.95, iterations: 4, residual: 5e-4, optimized: true,
      coordinates: [0, 0, 0, 0, 0, 0.73], forces: [0, 0, 0, 0, 0, 0],
      diagnostics: {electronicIterations: 3}, backendSeconds: 0.005, serverDevice: "cpu",
    }), {status: 200});
  }
  return new Response(JSON.stringify({
    energy: -1.16, iterations: 2, residual: 1e-5, optimized: true,
    coordinates: [0, 0, 0, 0, 0, 0.74], forces: [0, 0, 0, 0, 0, 0],
    diagnostics: {electronicIterations: 5}, backendSeconds: 0.02, serverDevice: "cpu",
  }), {status: 200});
};
const twoStageRes = await executeRemoteJob("http://127.0.0.1:8787", {
  numbers: [1, 1], coordinates: [0, 0, 0, 0, 0, 1.2], charge: 0, multiplicity: 1,
  method: "pbe-rks", basis: "def2-svp", optimize: true, xtbPreOptimize: true,
}, {fetchImpl: twoStageFetch, onProgress: p => stagesSeen.push(p.phase)});
assert.equal(stageCalls.length, 2);
assert.equal(stageCalls[0].method, "gfn2-xtb");
assert.equal(stageCalls[1].method, "pbe-rks");
assert.equal(stageCalls[1].coords[5], 0.73, "Stage 2 must start from Stage 1 xTB coordinates");
assert.equal(twoStageRes.diagnostics.xtbPreOpt.status, "completed");
assert.deepEqual(stagesSeen, ["xtb-preopt", "stage2-opt"]);

// Fallback when GFN2-xTB fails: Stage 2 still runs on original coordinates without aborting.
const fallbackCalls = [];
const fallbackStages = [];
const xtbFailFetch = async (url, init) => {
  const body = init.body ? JSON.parse(init.body) : undefined;
  fallbackCalls.push({method: body?.method, coords: body?.coordinates});
  if (body?.method === "gfn2-xtb") {
    return new Response(JSON.stringify({error: "Unsupported element in GFN2-xTB"}), {status: 500});
  }
  return twoStageFetch(url, init);
};
const fallbackRes = await executeRemoteJob("http://127.0.0.1:8787", {
  numbers: [1, 1], coordinates: [0, 0, 0, 0, 0, 1.2], charge: 0, multiplicity: 1,
  method: "pbe-rks", basis: "def2-svp", optimize: true, xtbPreOptimize: true,
}, {fetchImpl: xtbFailFetch, onProgress: p => fallbackStages.push(p.phase)});
assert.equal(fallbackCalls.length, 2);
assert.equal(fallbackCalls[1].coords[5], 1.2, "Fallback Stage 2 must keep original coordinates");
assert.equal(fallbackRes.diagnostics.xtbPreOpt.status, "skipped");
assert.match(fallbackRes.diagnostics.xtbPreOpt.reason, /Unsupported element/);
assert.deepEqual(fallbackStages, ["xtb-preopt", "xtb-preopt-fallback", "stage2-opt"]);

// 6. Unauthorized / HTTP errors surface server message cleanly.
await assert.rejects(
  () => checkServerHealth("http://127.0.0.1:8787", {
    fetchImpl: async () => new Response(JSON.stringify({error: "Unauthorized Bearer token."}), {status: 401}),
  }),
  /Unauthorized Bearer token/,
);

// 7. AbortController cancels in-flight requests cleanly.
const ac = new AbortController();
ac.abort();
await assert.rejects(
  () => executeRemoteJob("http://127.0.0.1:8787", {
    numbers: [1, 1], coordinates: [0, 0, 0, 0, 0, 0.74], charge: 0, multiplicity: 1,
    method: "rhf", basis: "sto-3g", optimize: false,
  }, {
    signal: ac.signal,
    fetchImpl: async (_url, init) => {
      if (init.signal?.aborted) {
        const err = new Error("aborted");
        err.name = "AbortError";
        throw err;
      }
      return mockFetch(_url, init);
    },
  }),
  err => err.name === "AbortError",
);

// 8. One-click URL hash parsing (#backend=...&token=...) and local server probe.
assert.deepEqual(
  parseBackendHash("#backend=http://127.0.0.1:8787&token=tok_abc-123"),
  {url: "http://127.0.0.1:8787", token: "tok_abc-123"},
);
assert.deepEqual(
  parseBackendHash("#backend=http%3A%2F%2F127.0.0.1%3A9999%2F"),
  {url: "http://127.0.0.1:9999", token: ""},
);
assert.equal(parseBackendHash("#share=eyJ4eXo"), null);
assert.equal(parseBackendHash("#backend=javascript:alert(1)&token=x"), null);
assert.equal(parseBackendHash(""), null);

const probeReady = await probeLocalEngine("http://127.0.0.1:8787/", {
  fetchImpl: async () => new Response(JSON.stringify({ok: true, device: "cuda", threads: 8}), {status: 200}),
});
assert.equal(probeReady.status, "ready");
assert.equal(probeReady.url, "http://127.0.0.1:8787");
assert.equal(probeReady.health.device, "cuda");

const probeAuth = await probeLocalEngine("http://127.0.0.1:8787", {
  fetchImpl: async () => new Response(JSON.stringify({error: "Missing token"}), {status: 401}),
});
assert.equal(probeAuth.status, "auth-required");
assert.equal(probeAuth.url, "http://127.0.0.1:8787");

const probeDown = await probeLocalEngine("http://127.0.0.1:8787", {
  fetchImpl: async () => { throw new TypeError("Failed to fetch"); },
});
assert.equal(probeDown.status, "unreachable");

// 9. Fail closed when unsupported C-PCM solvation or internal-coordinate constraints are requested.
assert.throws(
  () => serializeRemoteJob({
    numbers: [1, 1], coordinates: [0, 0, 0, 0, 0, 0.74], charge: 0, multiplicity: 1,
    method: "pbe-rks", basis: "def2-svp",
    solvation: {active: true, id: "water", dielectric: 78.39},
  }),
  /C-PCM/,
);
assert.throws(
  () => serializeRemoteJob({
    numbers: [1, 1], coordinates: [0, 0, 0, 0, 0, 0.74], charge: 0, multiplicity: 1,
    method: "pbe-rks", basis: "def2-svp", optimize: true,
    constraints: [{kind: "distance", atoms: [0, 1], value: 0.74}],
  }),
  /约束/,
);
// Inactive solvation and empty constraint lists remain accepted.
const noSolvNoConst = serializeRemoteJob({
  numbers: [1, 1], coordinates: [0, 0, 0, 0, 0, 0.74], charge: 0, multiplicity: 1,
  method: "pbe-rks", basis: "def2-svp",
  solvation: {active: false, dielectric: 78.39},
  constraints: [],
});
assert.equal(noSolvNoConst.method, "pbe-rks");

console.log("Remote native engine unit tests passed.");
