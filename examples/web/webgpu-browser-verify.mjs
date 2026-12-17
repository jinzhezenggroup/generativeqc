/**
 * Real-Chromium WebGPU hardware verification and benchmark harness.
 *
 * Zero external npm dependencies: uses Node 22 built-in http + WebSocket CDP
 * to drive Chromium against real GPU hardware (e.g. RTX 5090 via Slurm srun)
 * with COOP/COEP headers enabled for WASM-MT.
 *
 * Usage:
 *   node examples/web/webgpu-browser-verify.mjs [site-dir] [--app]
 */

import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {existsSync} from "node:fs";
import {readFile} from "node:fs/promises";
import {createServer} from "node:http";
import {extname, join, resolve} from "node:path";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".txt": "text/plain; charset=utf-8",
};

const args = process.argv.slice(2);
const runAppTest = args.includes("--app");
const siteArg = args.find(a => !a.startsWith("--")) ?? "build-web-mt/examples/web/site";
const siteDir = resolve(siteArg);

function findChromium() {
  const home = process.env.HOME ?? "";
  const candidates = [
    process.env.CHROMIUM_PATH,
    home && resolve(home, ".cache/ms-playwright/chromium-1234/chrome-linux64/chrome"),
    home && resolve(home, ".cache/ms-playwright/chromium-1187/chrome-linux/chrome"),
  ].filter(Boolean);
  for (const path of candidates) {
    if (existsSync(path)) return path;
  }
  throw new Error("No Chromium binary found; set CHROMIUM_PATH.");
}

async function startStaticServer(rootDir) {
  const server = createServer(async (req, res) => {
    try {
      const urlPath = new URL(req.url, "http://127.0.0.1").pathname;
      const relPath = urlPath === "/" ? "/index.html" : urlPath;
      const filePath = resolve(rootDir, `.${relPath}`);
      if (!filePath.startsWith(rootDir)) {
        res.writeHead(403);
        res.end("Forbidden");
        return;
      }
      if (relPath === "/__webgpu_harness__.html") {
        res.writeHead(200, {
          "Content-Type": "text/html; charset=utf-8",
          "Cross-Origin-Opener-Policy": "same-origin",
          "Cross-Origin-Embedder-Policy": "require-corp",
          "Cross-Origin-Resource-Policy": "same-origin",
        });
        res.end("<!doctype html><html><head><meta charset=utf-8></head><body>WebGPU Harness</body></html>");
        return;
      }
      const data = await readFile(filePath);
      res.writeHead(200, {
        "Content-Type": MIME[extname(filePath)] ?? "application/octet-stream",
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Embedder-Policy": "require-corp",
        "Cross-Origin-Resource-Policy": "same-origin",
        "Cache-Control": "no-store",
      });
      res.end(data);
    } catch {
      res.writeHead(404);
      res.end("Not Found");
    }
  });
  await new Promise(r => server.listen(0, "127.0.0.1", r));
  const {port} = server.address();
  return {server, origin: `http://127.0.0.1:${port}`};
}

async function launchChromiumCdp(chromePath, startUrl) {
  const env = {...process.env};
  if (!env.VK_ICD_FILENAMES && existsSync("/etc/vulkan/icd.d/nvidia_icd.json")) {
    env.VK_ICD_FILENAMES = "/etc/vulkan/icd.d/nvidia_icd.json";
  }
  const proc = spawn(
    chromePath,
    [
      "--headless=new",
      "--no-sandbox",
      "--disable-dev-shm-usage",
      "--remote-debugging-port=0",
      "--enable-unsafe-webgpu",
      "--enable-features=Vulkan",
      "--use-gl=angle",
      "--use-angle=vulkan",
      "--use-vulkan=native",
      "--disable-vulkan-surface",
      "--ignore-gpu-blocklist",
      "--disable-gpu-sandbox",
      startUrl,
    ],
    {stdio: ["ignore", "pipe", "pipe"], env},
  );

  let stderrBuf = "";
  const browserWsUrl = await new Promise((resolveUrl, rejectUrl) => {
    const timer = setTimeout(() => rejectUrl(new Error(`Chromium CDP startup timeout:\n${stderrBuf}`)), 20000);
    proc.stderr.on("data", chunk => {
      stderrBuf += chunk.toString();
      const match = stderrBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (match) {
        clearTimeout(timer);
        resolveUrl(match[1]);
      }
    });
    proc.on("exit", code => {
      clearTimeout(timer);
      rejectUrl(new Error(`Chromium exited early (${code}):\n${stderrBuf}`));
    });
  });

  const debugPort = new URL(browserWsUrl).port;
  let pageTarget = null;
  for (let i = 0; i < 40; i++) {
    const targets = await (await fetch(`http://127.0.0.1:${debugPort}/json/list`)).json();
    pageTarget = targets.find(t => t.type === "page" && t.webSocketDebuggerUrl);
    if (pageTarget) break;
    await new Promise(r => setTimeout(r, 100));
  }
  if (!pageTarget) throw new Error("No DevTools page target found.");

  const ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.onopen = res;
    ws.onerror = rej;
  });

  let nextId = 0;
  const pending = new Map();
  const consoleLogs = [];
  ws.addEventListener("message", ev => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) {
      const {resolve: res, reject: rej} = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message));
      else res(msg.result);
    } else if (msg.method === "Runtime.consoleAPICalled") {
      const text = (msg.params?.args ?? []).map(a => a.value ?? a.description ?? "").join(" ");
      consoleLogs.push(`[${msg.params.type}] ${text}`);
    } else if (msg.method === "Runtime.exceptionThrown") {
      consoleLogs.push(`[exception] ${msg.params?.exceptionDetails?.text ?? "unknown"}`);
    }
  });

  const send = (method, params = {}) =>
    new Promise((res, rej) => {
      const id = ++nextId;
      pending.set(id, {resolve: res, reject: rej});
      ws.send(JSON.stringify({id, method, params}));
    });

  await send("Runtime.enable");
  await send("Page.enable");

  const evaluate = async expression => {
    const out = await send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (out.exceptionDetails) {
      const desc = out.exceptionDetails.exception?.description ?? out.exceptionDetails.text ?? "Evaluation failed";
      throw new Error(`Browser eval error: ${desc}`);
    }
    return out.result?.value;
  };

  const navigate = async url => {
    const loadDone = new Promise(resolveLoad => {
      const onMsg = ev => {
        const msg = JSON.parse(ev.data);
        if (msg.method === "Page.loadEventFired") {
          ws.removeEventListener("message", onMsg);
          resolveLoad();
        }
      };
      ws.addEventListener("message", onMsg);
    });
    await send("Page.navigate", {url});
    await loadDone;
  };

  return {
    proc,
    ws,
    send,
    evaluate,
    navigate,
    consoleLogs,
    close() {
      try { ws.close(); } catch {}
      try { proc.kill("SIGTERM"); } catch {}
    },
  };
}

const chromePath = findChromium();
const {server, origin} = await startStaticServer(siteDir);
const cdp = await launchChromiumCdp(chromePath, `${origin}/__webgpu_harness__.html`);

try {
  // Wait for initial harness page to finish loading.
  await new Promise(r => setTimeout(r, 400));

  console.log("=== [1/4] Real GPU & Dedicated Worker WebGPU Capability Probe ===");
  const cap = await cdp.evaluate(`(async () => {
    const {probeWebGpu, acquireWebGpuDevice} = await import("./webgpu.mjs");
    const mainProbe = await probeWebGpu();
    const workerProbe = await new Promise(resolve => {
      const code = \`
        (async () => {
          if (!navigator.gpu) { postMessage({available: false, reason: "no-webgpu"}); return; }
          const a = await navigator.gpu.requestAdapter({powerPreference: "high-performance"});
          if (!a) { postMessage({available: false, reason: "no-adapter"}); return; }
          const d = await a.requestDevice();
          postMessage({
            available: true,
            info: {vendor: a.info?.vendor, architecture: a.info?.architecture, device: a.info?.device, description: a.info?.description},
            features: Array.from(a.features),
            maxStorageBufferBindingSize: d.limits.maxStorageBufferBindingSize,
          });
          d.destroy();
        })().catch(e => postMessage({available: false, reason: "error", error: String(e)}));
      \`;
      const url = URL.createObjectURL(new Blob([code], {type: "text/javascript"}));
      const w = new Worker(url);
      w.onmessage = e => { w.terminate(); URL.revokeObjectURL(url); resolve(e.data); };
      w.onerror = e => { w.terminate(); URL.revokeObjectURL(url); resolve({available: false, reason: e.message}); };
    });
    return {
      isSecureContext,
      crossOriginIsolated,
      mainProbe: {
        available: mainProbe.available,
        reason: mainProbe.reason,
        info: mainProbe.info,
        features: mainProbe.features,
        limits: mainProbe.limits,
      },
      workerProbe,
    };
  })()`);
  console.log(JSON.stringify(cap, null, 2));
  assert.equal(cap.mainProbe.available, true, `Main thread WebGPU unavailable: ${cap.mainProbe.reason}`);
  assert.equal(cap.workerProbe.available, true, `Dedicated Worker WebGPU unavailable: ${cap.workerProbe.reason}`);

  console.log("\n=== [2/4] Real RTX 5090 Hardware Verification: WebGpuComputeEngine (WGSL + Dekker DS + Benchmarks) ===");
  const computeReport = await cdp.evaluate(`(async () => {
    const {acquireWebGpuDevice} = await import("./webgpu.mjs");
    const {WebGpuComputeEngine} = await import("./webgpu-compute.mjs");
    const handle = await acquireWebGpuDevice();
    if (!handle) throw new Error("Failed to acquire WebGPU device");
    const device = handle.device;
    const engine = new WebGpuComputeEngine(handle, {maxMemoryBytes: 256 * 1024 * 1024, maxPoolBytes: 128 * 1024 * 1024});

    const validationErrors = [];
    device.pushErrorScope("validation");

    function makeRng(seed = 12345) {
      let s = seed >>> 0;
      return () => {
        s = (Math.imul(1664525, s) + 1013904223) >>> 0;
        return (s / 0x100000000) * 2 - 1;
      };
    }
    const rng = makeRng(20261215);

    function gemmFp64Cpu(a, b, m, n, k, {alpha = 1, beta = 0, c = null, transA = false, transB = false} = {}) {
      const out = new Float64Array(m * n);
      for (let r = 0; r < m; r++) {
        for (let col = 0; col < n; col++) {
          let acc = 0;
          for (let i = 0; i < k; i++) {
            const av = a[transA ? i * m + r : r * k + i];
            const bv = b[transB ? col * k + i : i * n + col];
            acc += av * bv;
          }
          out[r * n + col] = alpha * acc + (beta !== 0 && c ? beta * c[r * n + col] : 0);
        }
      }
      return out;
    }

    // 2a. Dekker DS cancellation dot products on REAL RTX 5090 hardware!
    const exactDot = 1.00234567890123;
    const ones = new Float64Array(7).fill(1.0);
    const xMod = new Float64Array([100.0, 1.234567890123, -100.0, 2.34567890123e-3, 50.0, -50.0, -0.234567890123]);
    const xExt = new Float64Array([1e7, 1.234567890123, -1e7, 2.34567890123e-3, 5e6, -5e6, -0.234567890123]);
    const modF32 = (await engine.gemmF32(xMod, ones, 1, 1, 7))[0];
    const modDs = (await engine.gemmDs(xMod, ones, 1, 1, 7))[0];
    const extF32 = (await engine.gemmF32(xExt, ones, 1, 1, 7))[0];
    const extDs = (await engine.gemmDs(xExt, ones, 1, 1, 7))[0];

    // 2b. Ill-conditioned A * A^-1 (cond = 1e6) on REAL GPU!
    const nCond = 24;
    const v = Float64Array.from({length: nCond}, () => rng());
    let v2 = 0; for (const x of v) v2 += x * x;
    const u = new Float64Array(nCond * nCond);
    for (let i = 0; i < nCond; i++)
      for (let j = 0; j < nCond; j++)
        u[i * nCond + j] = (i === j ? 1 : 0) - 2 * v[i] * v[j] / v2;
    const aCond = new Float64Array(nCond * nCond);
    const bCond = new Float64Array(nCond * nCond);
    for (let i = 0; i < nCond; i++) {
      for (let j = 0; j < nCond; j++) {
        let sa = 0, sb = 0;
        for (let k = 0; k < nCond; k++) {
          const sv = Math.pow(10, -6 * k / (nCond - 1));
          sa += u[i * nCond + k] * sv * u[j * nCond + k];
          sb += u[i * nCond + k] * (1 / sv) * u[j * nCond + k];
        }
        aCond[i * nCond + j] = sa;
        bCond[i * nCond + j] = sb;
      }
    }
    const condF32 = await engine.gemmF32(aCond, bCond, nCond, nCond, nCond);
    const condDs = await engine.gemmDs(aCond, bCond, nCond, nCond, nCond);
    let maxCondF32Err = 0, maxCondDsErr = 0;
    for (let i = 0; i < nCond; i++) {
      for (let j = 0; j < nCond; j++) {
        const tgt = i === j ? 1 : 0;
        maxCondF32Err = Math.max(maxCondF32Err, Math.abs(condF32[i * nCond + j] - tgt));
        maxCondDsErr = Math.max(maxCondDsErr, Math.abs(condDs[i * nCond + j] - tgt));
      }
    }

    // 2c. Non-multiple-of-16 GEMM + transA + transB + alpha/beta
    const m = 23, n = 19, k = 37;
    const aNon = Float64Array.from({length: m * k}, () => rng());
    const bNon = Float64Array.from({length: k * n}, () => rng());
    const cNon = Float64Array.from({length: m * n}, () => rng());
    const refNon = gemmFp64Cpu(aNon, bNon, m, n, k, {alpha: 0.75, beta: -0.25, c: cNon});
    const gpuDsNon = await engine.gemmDs(aNon, bNon, m, n, k, {alpha: 0.75, beta: -0.25, c: cNon});
    let maxNonDsErr = 0, normNon = 0;
    for (let i = 0; i < refNon.length; i++) {
      maxNonDsErr = Math.max(maxNonDsErr, Math.abs(gpuDsNon[i] - refNon[i]));
      normNon = Math.max(normNon, Math.abs(refNon[i]));
    }

    // 2d. DFT grid density & V_xc parity on REAL GPU!
    const gPts = 256, gNao = 37;
    const phi = Float64Array.from({length: gPts * gNao}, () => rng());
    const cOcc = Float64Array.from({length: gNao * 9}, () => rng() * 0.4);
    const dMat = gemmFp64Cpu(cOcc, cOcc, gNao, gNao, 9, {transB: true});
    const wVec = Float64Array.from({length: gPts}, () => 0.1 + Math.abs(rng()));
    const xCpu = gemmFp64Cpu(phi, dMat, gPts, gNao, gNao);
    const rhoCpu = new Float64Array(gPts);
    for (let g = 0; g < gPts; g++) {
      let s = 0; for (let mu = 0; mu < gNao; mu++) s += xCpu[g * gNao + mu] * phi[g * gNao + mu];
      rhoCpu[g] = s;
    }
    const wPhiCpu = new Float64Array(gPts * gNao);
    for (let g = 0; g < gPts; g++)
      for (let mu = 0; mu < gNao; mu++) wPhiCpu[g * gNao + mu] = wVec[g] * phi[g * gNao + mu];
    const vxcCpu = gemmFp64Cpu(phi, wPhiCpu, gNao, gNao, gPts, {transA: true});

    const rhoGpuDs = await engine.contractGridDensity(phi, dMat, gPts, gNao, {precision: "ds"});
    const rhoGpuF32 = await engine.contractGridDensity(phi, dMat, gPts, gNao, {precision: "f32"});
    const vxcGpuDs = await engine.contractXcPotential(phi, wVec, gPts, gNao, {precision: "ds"});
    const vxcGpuF32 = await engine.contractXcPotential(phi, wVec, gPts, gNao, {precision: "f32"});

    let rhoDsRel = 0, rhoF32Rel = 0, rhoMax = 0;
    for (let g = 0; g < gPts; g++) {
      rhoDsRel = Math.max(rhoDsRel, Math.abs(rhoGpuDs[g] - rhoCpu[g]));
      rhoF32Rel = Math.max(rhoF32Rel, Math.abs(rhoGpuF32[g] - rhoCpu[g]));
      rhoMax = Math.max(rhoMax, Math.abs(rhoCpu[g]));
    }
    let vxcDsRel = 0, vxcF32Rel = 0, vxcMax = 0, vxcSym = 0;
    for (let i = 0; i < gNao; i++) {
      for (let j = 0; j < gNao; j++) {
        const v = vxcGpuDs[i * gNao + j];
        vxcDsRel = Math.max(vxcDsRel, Math.abs(v - vxcCpu[i * gNao + j]));
        vxcF32Rel = Math.max(vxcF32Rel, Math.abs(vxcGpuF32[i * gNao + j] - vxcCpu[i * gNao + j]));
        vxcMax = Math.max(vxcMax, Math.abs(vxcCpu[i * gNao + j]));
        vxcSym = Math.max(vxcSym, Math.abs(v - vxcGpuDs[j * gNao + i]));
      }
    }

    // 2e. Benchmarks: GEMM N=64, 128, 256, 512 (GPU end-to-end vs JS FP64 CPU)
    const gemmBench = [];
    for (const N of [64, 128, 256, 512]) {
      const A = Float64Array.from({length: N * N}, () => rng());
      const B = Float64Array.from({length: N * N}, () => rng());
      // Warmup
      await engine.gemmF32(A, B, N, N, N);
      await engine.gemmDs(A, B, N, N, N);
      const reps = N <= 256 ? 3 : 2;
      const tF32Start = performance.now();
      for (let r = 0; r < reps; r++) await engine.gemmF32(A, B, N, N, N);
      const gpuF32Ms = (performance.now() - tF32Start) / reps;

      const tDsStart = performance.now();
      for (let r = 0; r < reps; r++) await engine.gemmDs(A, B, N, N, N);
      const gpuDsMs = (performance.now() - tDsStart) / reps;

      const tCpuStart = performance.now();
      gemmFp64Cpu(A, B, N, N, N);
      const jsCpuMs = performance.now() - tCpuStart;
      gemmBench.push({N, gpuF32Ms: +gpuF32Ms.toFixed(2), gpuDsMs: +gpuDsMs.toFixed(2), jsCpuMs: +jsCpuMs.toFixed(2)});
    }

    // 2f. Benchmarks: DFT Grid contractions (N_pts = 4096, 16384, 65536 x nao = 64, 128)
    const dftBench = [];
    for (const [npts, nao] of [[4096, 64], [16384, 64], [16384, 128], [65536, 128]]) {
      const pMat = Float64Array.from({length: npts * nao}, () => rng());
      const dM = Float64Array.from({length: nao * nao}, () => rng() * 0.1);
      const wV = Float64Array.from({length: npts}, () => 0.1 + Math.abs(rng()));
      // Warmup
      await engine.contractGridDensity(pMat, dM, npts, nao, {precision: "ds"});
      await engine.contractXcPotential(pMat, wV, npts, nao, {precision: "ds"});

      const tRhoF32 = performance.now();
      await engine.contractGridDensity(pMat, dM, npts, nao, {precision: "f32"});
      const rhoF32Ms = performance.now() - tRhoF32;

      const tRhoDs = performance.now();
      await engine.contractGridDensity(pMat, dM, npts, nao, {precision: "ds"});
      const rhoDsMs = performance.now() - tRhoDs;

      const tVxcF32 = performance.now();
      await engine.contractXcPotential(pMat, wV, npts, nao, {precision: "f32"});
      const vxcF32Ms = performance.now() - tVxcF32;

      const tVxcDs = performance.now();
      await engine.contractXcPotential(pMat, wV, npts, nao, {precision: "ds"});
      const vxcDsMs = performance.now() - tVxcDs;

      dftBench.push({
        npts,
        nao,
        rhoF32Ms: +rhoF32Ms.toFixed(2),
        rhoDsMs: +rhoDsMs.toFixed(2),
        vxcF32Ms: +vxcF32Ms.toFixed(2),
        vxcDsMs: +vxcDsMs.toFixed(2),
      });
    }

    const valErr = await device.popErrorScope();
    if (valErr) validationErrors.push(valErr.message);

    const stats = engine.stats();
    engine.destroy();
    handle.destroy();

    return {
      validationErrors,
      cancellation: {
        modF32Rel: Math.abs(modF32 - exactDot) / exactDot,
        modDsRel: Math.abs(modDs - exactDot) / exactDot,
        extF32Rel: Math.abs(extF32 - exactDot) / exactDot,
        extDsRel: Math.abs(extDs - exactDot) / exactDot,
      },
      cond1e6: {maxCondF32Err, maxCondDsErr},
      nonMultipleGemmDsRelErr: maxNonDsErr / normNon,
      dftParity: {
        rhoDsRel: rhoDsRel / rhoMax,
        rhoF32Rel: rhoF32Rel / rhoMax,
        vxcDsRel: vxcDsRel / vxcMax,
        vxcF32Rel: vxcF32Rel / vxcMax,
        vxcSym,
      },
      gemmBench,
      dftBench,
      stats,
    };
  })()`);
  console.log(JSON.stringify(computeReport, null, 2));
  assert.equal(computeReport.validationErrors.length, 0, `WebGPU validation errors: ${computeReport.validationErrors}`);
  assert.ok(computeReport.cancellation.modDsRel < 1e-12, `Real GPU Dekker DS cond=3e2 relErr=${computeReport.cancellation.modDsRel}`);
  assert.ok(computeReport.cancellation.extDsRel < 1e-7, `Real GPU Dekker DS cond=3e7 relErr=${computeReport.cancellation.extDsRel}`);
  assert.ok(computeReport.cond1e6.maxCondDsErr < 1e-9, `Real GPU Dekker DS cond=1e6 maxErr=${computeReport.cond1e6.maxCondDsErr}`);
  assert.ok(computeReport.nonMultipleGemmDsRelErr < 1e-13, `Real GPU Dekker DS non-mul-16 relErr=${computeReport.nonMultipleGemmDsRelErr}`);
  assert.ok(computeReport.dftParity.rhoDsRel < 1e-13, `Real GPU DFT rho DS relErr=${computeReport.dftParity.rhoDsRel}`);
  assert.ok(computeReport.dftParity.vxcDsRel < 1e-13, `Real GPU DFT V_xc DS relErr=${computeReport.dftParity.vxcDsRel}`);

  console.log("\n=== [3/4] Real RTX 5090 Hardware Verification: WebGpuOrbitalSampler vs Live WASM SCF ===");
  const orbitalReport = await cdp.evaluate(`(async () => {
    const {acquireWebGpuDevice} = await import("./webgpu.mjs");
    const {readOrbitalBasis, WebGpuOrbitalSampler} = await import("./webgpu-orbitals.mjs");
    const {execute, orbitalGrid, sampleOrbital} = await import("./engine.mjs");
    const {parseXYZ} = await import("./molecule.mjs");
    const {packBasis, parseBasis} = await import("./basis.mjs");

    // Prefer MT WASM if served, else ST.
    let glueUrl = "./generativeqc_web_mt.mjs";
    const probeMt = await fetch(glueUrl, {method: "HEAD"});
    if (!probeMt.ok) glueUrl = "./generativeqc_web.mjs";
    const {default: loadWasm} = await import(glueUrl);
    const wasm = await loadWasm();
    const threads = typeof wasm._gqc_web_thread_count === "function" ? wasm._gqc_web_thread_count() : 1;

    const handle = await acquireWebGpuDevice();
    const device = handle.device;
    device.pushErrorScope("validation");
    const sampler = new WebGpuOrbitalSampler(handle);

    const basis631gdp = parseBasis(await (await fetch("./basis-data/6-31g-dp.json")).text());
    const basisCcPvdz = parseBasis(await (await fetch("./basis-data/cc-pvdz.json")).text());
    const basisCcPvtz = parseBasis(await (await fetch("./basis-data/cc-pvtz.json")).text());

    const water = parseXYZ("3\\nWater\\nO 0 0.1173 0\\nH -0.7572 -0.4692 0\\nH 0.7572 -0.4692 0");
    const oh = parseXYZ("2\\nOH\\nO 0 0 0\\nH 0.97 0 0");
    // Benzene (D6h, C-C=1.397 A, C-H=1.082 A)
    const benzeneLines = ["12", "Benzene"];
    for (let i = 0; i < 6; i++) {
      const a = i * Math.PI / 3;
      benzeneLines.push(\`C \${(1.397 * Math.cos(a)).toFixed(6)} \${(1.397 * Math.sin(a)).toFixed(6)} 0\`);
      benzeneLines.push(\`H \${(2.479 * Math.cos(a)).toFixed(6)} \${(2.479 * Math.sin(a)).toFixed(6)} 0\`);
    }
    const benzene = parseXYZ(benzeneLines.join("\\n"));
    // Naphthalene (18 atoms, flat planar)
    const nap = parseXYZ(\`18
Naphthalene
C  0.000000  0.708000  0.000000
C  0.000000 -0.708000  0.000000
C  1.242000  1.402000  0.000000
C  1.242000 -1.402000  0.000000
C -1.242000  1.402000  0.000000
C -1.242000 -1.402000  0.000000
C  2.432000  0.706000  0.000000
C  2.432000 -0.706000  0.000000
C -2.432000  0.706000  0.000000
C -2.432000 -0.706000  0.000000
H  1.242000  2.488000  0.000000
H  1.242000 -2.488000  0.000000
H -1.242000  2.488000  0.000000
H -1.242000 -2.488000  0.000000
H  3.374000  1.246000  0.000000
H  3.374000 -1.246000  0.000000
H -3.374000  1.246000  0.000000
H -3.374000 -1.246000  0.000000\`);

    const cases = [
      {label: "H2O/def2-svp (RHF, d-cart)", job: {...water, method: "rhf", basis: "def2-svp", charge: 0, multiplicity: 1, withForces: false, optimize: false}, mos: [[0, 4], [0, 5]]},
      {label: "H2O/6-31G(d,p) (RHF, d-cart)", job: {...water, method: "rhf", basis: "6-31G(d,p)", basisData: packBasis(basis631gdp, water.numbers).data, charge: 0, multiplicity: 1, withForces: false, optimize: false}, mos: [[0, 4], [0, 5]]},
      {label: "H2O/cc-pVTZ (RHF, sph d+f)", job: {...water, method: "rhf", basis: "cc-pVTZ", basisData: packBasis(basisCcPvtz, water.numbers).data, charge: 0, multiplicity: 1, withForces: false, optimize: false}, mos: [[0, 4], [0, 5], [0, 18]]},
      {label: "OH/cc-pVDZ (UHF, alpha+beta)", job: {...oh, method: "uhf", basis: "cc-pVDZ", basisData: packBasis(basisCcPvdz, oh.numbers).data, charge: 0, multiplicity: 2, withForces: false, optimize: false}, mos: [[0, 4], [1, 3], [1, 4]]},
      {label: "C6H6/def2-svp (RHF)", job: {...benzene, method: "rhf", basis: "def2-svp", charge: 0, multiplicity: 1, withForces: false, optimize: false}, mos: [[0, 20], [0, 21]]},
      {label: "C10H8/def2-svp (RHF)", job: {...nap, method: "rhf", basis: "def2-svp", charge: 0, multiplicity: 1, withForces: false, optimize: false}, mos: [[0, 33], [0, 34]]},
    ];

    const rows = [];
    for (const tc of cases) {
      const scfRes = execute(wasm, tc.job);
      const grid = orbitalGrid(tc.job.coordinates);
      const npts = grid.sizes[0] * grid.sizes[1] * grid.sizes[2];

      const tCold0 = performance.now();
      const basisJson = readOrbitalBasis(wasm);
      sampler.uploadBasis(basisJson, tc.label);
      const gpuVol0 = await sampler.sample(tc.mos[0][0], tc.mos[0][1], grid, tc.job);
      const gpuColdMs = performance.now() - tCold0;

      const tWarm0 = performance.now();
      const gpuVol1 = await sampler.sample(tc.mos[1][0], tc.mos[1][1], grid, tc.job);
      const gpuWarmMs = performance.now() - tWarm0;

      const tWasm0 = performance.now();
      const wasmVol0 = sampleOrbital(wasm, tc.job, tc.mos[0][0], tc.mos[0][1], grid);
      const wasmMs = performance.now() - tWasm0;
      const wasmVol1 = sampleOrbital(wasm, tc.job, tc.mos[1][0], tc.mos[1][1], grid);

      let maxErr = 0;
      for (const [gv, wv] of [[gpuVol0, wasmVol0], [gpuVol1, wasmVol1]]) {
        for (let i = 0; i < wv.values.length; i++) {
          const e = Math.abs(gv.values[i] - wv.values[i]);
          if (e > maxErr) maxErr = e;
        }
      }
      // Also check any 3rd MO (e.g. f-shell virtual or beta LUMO)
      if (tc.mos.length > 2) {
        const gv2 = await sampler.sample(tc.mos[2][0], tc.mos[2][1], grid, tc.job);
        const wv2 = sampleOrbital(wasm, tc.job, tc.mos[2][0], tc.mos[2][1], grid);
        for (let i = 0; i < wv2.values.length; i++) {
          const e = Math.abs(gv2.values[i] - wv2.values[i]);
          if (e > maxErr) maxErr = e;
        }
      }

      rows.push({
        label: tc.label,
        scfMs: +(scfRes.wasmSeconds * 1000).toFixed(1),
        nao: basisJson.nao,
        shells: basisJson.shells.length,
        grid: grid.sizes.join("x"),
        npts,
        wasmMs: +wasmMs.toFixed(2),
        gpuColdMs: +gpuColdMs.toFixed(2),
        gpuWarmMs: +gpuWarmMs.toFixed(2),
        speedupWarm: +(wasmMs / gpuWarmMs).toFixed(1),
        maxAbsErr: +maxErr.toExponential(2),
      });
    }

    const valErr = await device.popErrorScope();
    sampler.destroy();
    handle.destroy();
    return {glueUrl, threads, validationError: valErr?.message ?? null, rows};
  })()`);
  console.log(JSON.stringify(orbitalReport, null, 2));
  assert.equal(orbitalReport.validationError, null, `Orbital WGSL validation error: ${orbitalReport.validationError}`);
  for (const row of orbitalReport.rows) {
    assert.ok(row.maxAbsErr < 1e-5, `${row.label}: real RTX 5090 maxAbsErr ${row.maxAbsErr} >= 1e-5`);
  }

  if (runAppTest) {
    console.log("\n=== [4/4] Live Web App End-to-End WebGPU Orbital Preview Verification ===");
    await cdp.navigate(`${origin}/index.html`);
    const appRes = await cdp.evaluate(`(async () => {
      const waitFor = async (fn, timeoutMs = 45000, msg = "timeout") => {
        const start = performance.now();
        while (performance.now() - start < timeoutMs) {
          const v = fn();
          if (v) return v;
          await new Promise(r => setTimeout(r, 100));
        }
        throw new Error(msg);
      };
      await waitFor(() => document.querySelector('#engine[data-state="ready"]'), 30000, "WASM engine did not become ready");
      const engineText = document.querySelector("#engine-tag")?.textContent ?? "";

      // Run default water calculation (PBE-RKS)
      document.querySelector("#run").click();
      await waitFor(() => document.querySelector("#job-status")?.textContent?.includes("已收敛") || document.querySelector("#job-status")?.dataset?.error === "true", 45000, "Water job did not converge");
      const jobStatus = document.querySelector("#job-status").textContent;
      if (document.querySelector("#job-status").dataset.error === "true") throw new Error("Water job failed: " + jobStatus);

      // Click HOMO -> cold WebGPU orbital preview inside Dedicated Worker
      const homoBtn = [...document.querySelectorAll(".orbital-choice")].find(b => b.textContent.includes("HOMO"));
      if (!homoBtn) throw new Error("HOMO button not found");
      homoBtn.click();
      await waitFor(() => homoBtn.getAttribute("aria-pressed") === "true" && !document.querySelector("#download-cube").hidden, 15000, "HOMO orbital did not finish sampling");
      const homoStatus = document.querySelector("#orbital-status").textContent;
      const homoBackend = document.querySelector("#orbital-status").dataset.backend;
      const homoViewTag = document.querySelector("#view-tag").textContent;

      // Click LUMO -> warm cached basis WebGPU orbital preview
      const lumoBtn = [...document.querySelectorAll(".orbital-choice")].find(b => b.textContent.includes("LUMO"));
      if (!lumoBtn) throw new Error("LUMO button not found");
      lumoBtn.click();
      await waitFor(() => lumoBtn.getAttribute("aria-pressed") === "true" && document.querySelector("#view-tag").textContent.includes("LUMO"), 15000, "LUMO orbital did not finish sampling");
      const lumoStatus = document.querySelector("#orbital-status").textContent;
      const lumoBackend = document.querySelector("#orbital-status").dataset.backend;

      // Click #download-cube -> verify exact FP64 Cube export completes cleanly without getting stuck
      document.querySelector("#download-cube").click();
      await waitFor(() => !document.querySelector("#orbital-tables").hasAttribute("aria-busy"), 15000, "FP64 Cube download stayed busy");
      const cubeDownloadClean = !document.querySelector("#orbital-tables").hasAttribute("aria-busy");

      // Switch to OH radical preset (UHF/PBE-UKS) -> verify GPU basis invalidation & beta orbital on WebGPU
      document.querySelector('[data-preset="oh"]').click();
      document.querySelector("#run").click();
      await waitFor(() => document.querySelector("#job-status")?.textContent?.includes("已收敛") && document.querySelectorAll("#orbital-tables table").length === 2, 45000, "OH radical job did not converge");
      const betaLumo = [...document.querySelectorAll(".orbital-choice")].find(b => b.getAttribute("aria-label")?.includes("β") && b.textContent.includes("LUMO"));
      if (!betaLumo) throw new Error("OH beta LUMO button not found");
      betaLumo.click();
      await waitFor(() => betaLumo.getAttribute("aria-pressed") === "true", 15000, "OH beta LUMO did not finish sampling");
      const ohBetaStatus = document.querySelector("#orbital-status").textContent;
      const ohBetaBackend = document.querySelector("#orbital-status").dataset.backend;

      return {engineText, jobStatus, homoStatus, homoBackend, homoViewTag, lumoStatus, lumoBackend, cubeDownloadClean, ohBetaStatus, ohBetaBackend};
    })()`);
    console.log(JSON.stringify(appRes, null, 2));
    assert.equal(appRes.homoBackend, "webgpu", `Expected HOMO to sample on WebGPU, got ${appRes.homoBackend}`);
    assert.equal(appRes.lumoBackend, "webgpu", `Expected LUMO to sample on WebGPU, got ${appRes.lumoBackend}`);
    assert.equal(appRes.cubeDownloadClean, true, "FP64 Cube download did not finish cleanly");
    assert.equal(appRes.ohBetaBackend, "webgpu", `Expected OH beta LUMO to sample on WebGPU, got ${appRes.ohBetaBackend}`);
    assert.match(appRes.homoStatus, /WebGPU/, "HOMO status must show WebGPU badge");
    assert.match(appRes.lumoStatus, /WebGPU/, "LUMO status must show WebGPU badge");
  }

  console.log("\nREAL CHROMIUM + RTX 5090 WEBGPU VERIFICATION PASSED.");
} finally {
  if (cdp.consoleLogs.length) {
    console.log("\n--- Browser Console ---");
    for (const line of cdp.consoleLogs.slice(-20)) console.log(line);
  }
  cdp.close();
  server.close();
}
