import assert from "node:assert/strict";
import {
  checkServerHealth,
  executeRemoteJob,
  fetchServerCatalog,
  normalizeServerUrl,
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

console.log("Remote native engine unit tests passed.");
