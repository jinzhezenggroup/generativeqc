/** Optional HTTP client for a local or remote native GenerativeQC compute server.
 *
 * The Web Workbench defaults to 100% client-side Browser WASM (zero network calls).
 * Only when a user explicitly selects "Local / Remote Native Server" does the UI
 * talk to this module, speaking a tiny JSON API (/health, /catalog, /run,
 * /optimize, /vibrations) that returns the exact same result schema as worker.mjs.
 */

/** Validate and normalize a user-entered compute server base URL. */
export function normalizeServerUrl(rawUrl) {
  const trimmed = String(rawUrl ?? "").trim();
  if (!trimmed) throw new Error("请输入原生计算服务器地址（例如 http://127.0.0.1:8787）。");
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    throw new Error("无效的服务器 URL；请使用 http:// 或 https:// 地址。");
  }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    throw new Error("仅支持 http:// 或 https:// 原生计算服务器。");
  }
  parsed.hash = "";
  parsed.search = "";
  return parsed.href.replace(/\/+$/, "");
}

/** Parse a one-click connect URL fragment (`#backend=http://127.0.0.1:8787&token=...`).
 *
 * Returns `{url, token}` for valid http/https backend URLs, or `null` when the
 * hash does not carry a `backend` parameter (e.g. molecule `#share=` links).
 */
export function parseBackendHash(rawHash) {
  const cleaned = String(rawHash ?? "").replace(/^#/, "").trim();
  if (!cleaned || !cleaned.includes("backend=")) return null;
  const params = new URLSearchParams(cleaned);
  const rawBackend = params.get("backend");
  if (!rawBackend) return null;
  try {
    const url = normalizeServerUrl(rawBackend);
    const token = String(params.get("token") ?? "").trim();
    return {url, token};
  } catch {
    return null;
  }
}

/** Probe a local native compute server (`GET /health`) without credentials to
 * distinguish ready (200), token-protected (401), and unreachable states. */
export async function probeLocalEngine(
  baseUrl = "http://127.0.0.1:8787",
  {fetchImpl = globalThis.fetch, signal} = {},
) {
  const url = normalizeServerUrl(baseUrl);
  let response;
  try {
    response = await fetchImpl(`${url}/health`, {
      method: "GET",
      headers: {Accept: "application/json"},
      signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    return {status: "unreachable", url, error: error?.message || String(error)};
  }
  if (response.status === 401) {
    return {status: "auth-required", url};
  }
  if (response.ok) {
    try {
      const health = await response.json();
      if (health?.ok === true) return {status: "ready", url, health};
    } catch {
      // Fall through to unreachable.
    }
  }
  return {status: "unreachable", url, error: `HTTP ${response.status}`};
}

function buildHeaders(token, hasBody = false) {
  const headers = {Accept: "application/json"};
  if (hasBody) headers["Content-Type"] = "application/json";
  const cleaned = String(token ?? "").trim();
  if (cleaned) headers.Authorization = `Bearer ${cleaned}`;
  return headers;
}

async function requestJson(baseUrl, path, {method = "GET", body, token, signal, fetchImpl = globalThis.fetch} = {}) {
  const root = normalizeServerUrl(baseUrl);
  const url = `${root}${path}`;
  let response;
  try {
    response = await fetchImpl(url, {
      method,
      headers: buildHeaders(token, body !== undefined),
      body: body !== undefined ? JSON.stringify(body) : undefined,
      signal,
    });
  } catch (error) {
    if (error?.name === "AbortError") throw error;
    throw new Error(`无法连接原生服务器 ${root}：${error?.message || error}`);
  }
  const text = await response.text();
  let data = null;
  if (text) {
    try {
      data = JSON.parse(text);
    } catch {
      if (!response.ok) throw new Error(`原生服务器返回 HTTP ${response.status}。`);
      throw new Error("原生服务器返回了无效的 JSON 响应。");
    }
  }
  if (!response.ok) {
    const detail = data?.error || data?.message || `HTTP ${response.status}`;
    throw new Error(detail);
  }
  return data;
}

/** Check server availability, active device (CPU/CUDA), and thread count. */
export async function checkServerHealth(baseUrl, options = {}) {
  const data = await requestJson(baseUrl, "/health", {...options, method: "GET"});
  if (!data || data.ok !== true) {
    throw new Error("原生服务器健康检查失败。");
  }
  return data;
}

/** Retrieve the server's runnable method and basis catalog in worker.mjs format. */
export async function fetchServerCatalog(baseUrl, options = {}) {
  const data = await requestJson(baseUrl, "/catalog", {...options, method: "GET"});
  if (!Array.isArray(data?.methods) || !Array.isArray(data?.bases)) {
    throw new Error("原生服务器返回的方法目录格式无效。");
  }
  return data;
}

/** Convert a Workbench job object into a clean JSON-serializable server payload. */
export function serializeRemoteJob(job) {
  if (job.solvation?.active && Number.isFinite(job.solvation.dielectric) && job.solvation.dielectric > 1.0) {
    throw new Error("远程原生后端暂不支持 C-PCM 隐式溶剂模型，请关闭溶剂或切换为浏览器 WASM 后端。");
  }
  if (Array.isArray(job.constraints) && job.constraints.length > 0) {
    throw new Error("远程原生后端暂不支持内坐标约束优化，请移除约束或切换为浏览器 WASM 后端。");
  }
  const payload = {
    numbers: Array.from(job.numbers ?? []),
    coordinates: Array.from(job.coordinates ?? []),
    charge: job.charge,
    multiplicity: job.multiplicity,
    method: job.method,
    basis: job.basis,
    withForces: Boolean(job.withForces),
    optimize: Boolean(job.optimize),
  };
  if (job.task) payload.task = job.task;
  if (job.vibrationTemperature !== undefined) payload.temperature = job.vibrationTemperature;
  if (job.grid !== undefined) payload.grid = job.grid;
  if (job.auxiliaryBasis) payload.auxiliaryBasis = job.auxiliaryBasis;
  if (job.scfDensityFitting !== undefined) payload.scfDensityFitting = Boolean(job.scfDensityFitting);
  if (job.solverOptions) payload.solverOptions = job.solverOptions;
  if (job.basisRepresentation) payload.basisRepresentation = job.basisRepresentation;
  if (job.basisJson) payload.basisJson = job.basisJson;
  if (job.basisId) payload.basisId = job.basisId;
  return payload;
}

/** Execute a single-point, geometry optimization (with optional two-stage
 * GFN2-xTB pre-optimization), and optional vibrational analysis on the
 * configured native server, returning the exact worker.mjs result shape. */
export async function executeRemoteJob(baseUrl, job, options = {}) {
  const started = performance.now();
  const {onProgress} = options;
  let effectiveJob = job;
  let xtbPreOptMeta;
  const methodLower = String(job.method ?? "").toLowerCase();
  const isTs = job.task === "ts";
  const shouldPreOpt = Boolean(
    job.optimize &&
    !isTs &&
    job.xtbPreOptimize &&
    methodLower !== "gfn2-xtb" &&
    methodLower !== "gfn1-xtb",
  );
  if (shouldPreOpt) {
    onProgress?.({phase: "xtb-preopt", count: 0});
    try {
      const preOptRes = await requestJson(baseUrl, "/optimize", {
        ...options,
        method: "POST",
        body: {
          numbers: Array.from(job.numbers ?? []),
          coordinates: Array.from(job.coordinates ?? []),
          charge: job.charge,
          multiplicity: job.multiplicity,
          method: "gfn2-xtb",
          basis: "",
          withForces: false,
          optimize: true,
          solverOptions: {maxOptSteps: 30, optForceTolerance: 1e-3},
        },
      });
      if (
        Array.isArray(preOptRes?.coordinates) &&
        preOptRes.coordinates.length === (job.coordinates?.length ?? 0) &&
        preOptRes.coordinates.every(Number.isFinite)
      ) {
        effectiveJob = {...job, coordinates: preOptRes.coordinates};
        xtbPreOptMeta = {
          status: "completed",
          steps: preOptRes.iterations ?? 0,
          energy: preOptRes.energy,
          maxForce: preOptRes.residual,
          seconds: preOptRes.backendSeconds ?? preOptRes.wasmSeconds ?? 0,
        };
      } else {
        xtbPreOptMeta = {status: "skipped", reason: "GFN2-xTB returned incomplete coordinates."};
        onProgress?.({phase: "xtb-preopt-fallback", count: 0, detail: xtbPreOptMeta.reason});
      }
    } catch (error) {
      if (error?.name === "AbortError") throw error;
      xtbPreOptMeta = {status: "skipped", reason: error?.message || String(error)};
      onProgress?.({phase: "xtb-preopt-fallback", count: 0, detail: xtbPreOptMeta.reason});
    }
    onProgress?.({phase: "stage2-opt", count: 0});
  }
  const payload = serializeRemoteJob(effectiveJob);
  const endpoint = isTs ? "/ts" : effectiveJob.optimize ? "/optimize" : "/run";
  const result = await requestJson(baseUrl, endpoint, {
    ...options,
    method: "POST",
    body: payload,
  });
  if (!result || typeof result.energy !== "number" || !Array.isArray(result.coordinates)) {
    throw new Error("原生服务器返回的计算结果不完整。");
  }
  if (!isTs && effectiveJob.vibrationTemperature !== undefined) {
    try {
      const vibPayload = {
        ...payload,
        coordinates: result.coordinates,
        temperature: effectiveJob.vibrationTemperature,
      };
      result.vibrations = await requestJson(baseUrl, "/vibrations", {
        ...options,
        method: "POST",
        body: vibPayload,
      });
    } catch (error) {
      if (error?.name === "AbortError") throw error;
      result.vibrationError = error?.message || String(error);
    }
  }
  const wallSeconds = (performance.now() - started) / 1000;
  const stage2Seconds = typeof result.backendSeconds === "number"
    ? result.backendSeconds
    : typeof result.wasmSeconds === "number"
      ? result.wasmSeconds
      : wallSeconds;
  const totalServerSeconds = stage2Seconds + (xtbPreOptMeta?.status === "completed" ? (xtbPreOptMeta.seconds || 0) : 0);
  const diagnostics = {...(result.diagnostics ?? {electronicIterations: result.iterations ?? 0})};
  if (xtbPreOptMeta) diagnostics.xtbPreOpt = xtbPreOptMeta;
  return {
    ...result,
    diagnostics,
    backendSeconds: totalServerSeconds,
    wasmSeconds: totalServerSeconds,
    remoteBackend: true,
  };
}
