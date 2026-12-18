/**
 * Real-Chromium + Real-RTX-5090 Hardware Verification & Benchmark Suite for the
 * Resident-VRAM WebGPU DFT/XC Engine (examples/web/webgpu-xc.mjs).
 *
 * Verifies against live 12-thread WASM-MT FP64 GenerativeQC:
 *  1. Element-by-element GPU AO & gradient parity (Phi, dPhi_x, dPhi_y, dPhi_z)
 *     across s, p, d (spherical & Cartesian), and f shells.
 *  2. Mode 1 (1-round-trip In-GPU LDA PW92 & GGA PBE) and Mode 2 (Hybrid GPU
 *     AO+GEMM + WASM-FP64 point XC for PBE, B3LYP, r2SCAN-3c) parity for
 *     E_xc, integrated electrons, and V_xc matrix vs native WASM-MT FP64.
 *  3. Real RTX 5090 end-to-end per-SCF-iteration wall times vs 12-thread WASM-MT
 *     on H2O/def2-svp, C6H6/def2-svp (nao=120), C6H6/r2SCAN-3c (nao=216),
 *     33-atom Ibuprofen C13H18O2 r2SCAN-3c (nao=573), and 56-atom C18H38
 *     r2SCAN-3c (nao=950).
 *
 * Usage (via Slurm on RTX 5090):
 *   srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:10:00 \
 *     bash -lc 'node examples/web/webgpu-xc-bench.mjs build-web-mt/examples/web/site'
 */

import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {existsSync} from "node:fs";
import {readFile} from "node:fs/promises";
import {createServer} from "node:http";
import {extname, resolve} from "node:path";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".svg": "image/svg+xml",
  ".txt": "text/plain; charset=utf-8",
};

const cliArgs = process.argv.slice(2);
const swiftshaderMode = cliArgs.includes("--swiftshader");
const e2eScfMode = cliArgs.includes("--e2e-scf");
const dsBenchMode = cliArgs.includes("--ds-bench");
const e2eGpuOnly = cliArgs.includes("--e2e-gpu-only");
const simulateMobileMode = cliArgs.includes("--simulate-mobile");
const e2eFilterArg = cliArgs.find(a => a.startsWith("--e2e-filter="))?.slice("--e2e-filter=".length) ?? "";
const siteArg = cliArgs.find(a => !a.startsWith("--")) ?? "build-web-mt/examples/web/site";
const siteDir = resolve(siteArg);

function findChromium() {
  const home = process.env.HOME ?? "";
  const candidates = [
    process.env.CHROMIUM_PATH,
    home && resolve(home, ".cache/ms-playwright/chromium-1234/chrome-linux64/chrome"),
    home && resolve(home, ".cache/ms-playwright/chromium-1187/chrome-linux/chrome"),
  ].filter(Boolean);
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  throw new Error("No Chromium binary found; set CHROMIUM_PATH.");
}

async function startStaticServer(rootDir) {
  const server = createServer(async (req, res) => {
    try {
      const urlPath = new URL(req.url, "http://127.0.0.1").pathname;
      const relPath = urlPath === "/" ? "/__xc_bench__.html" : urlPath;
      if (relPath === "/__xc_bench__.html") {
        res.writeHead(200, {
          "Content-Type": "text/html; charset=utf-8",
          "Cross-Origin-Opener-Policy": "same-origin",
          "Cross-Origin-Embedder-Policy": "require-corp",
          "Cross-Origin-Resource-Policy": "same-origin",
        });
        res.end("<!doctype html><html><head><meta charset=utf-8></head><body>WebGPU Resident XC Bench</body></html>");
        return;
      }
      const filePath = resolve(rootDir, `.${relPath}`);
      if (!filePath.startsWith(rootDir)) {
        res.writeHead(403);
        res.end("Forbidden");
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
  return {server, origin: `http://127.0.0.1:${server.address().port}`};
}

async function launchChromiumCdp(chromePath, startUrl) {
  const env = {...process.env};
  if (!swiftshaderMode && !env.VK_ICD_FILENAMES && existsSync("/etc/vulkan/icd.d/nvidia_icd.json")) {
    env.VK_ICD_FILENAMES = "/etc/vulkan/icd.d/nvidia_icd.json";
  }
  const gpuFlags = swiftshaderMode
    ? ["--enable-unsafe-webgpu", "--use-angle=vulkan", "--enable-features=Vulkan", "--ignore-gpu-blocklist", "--disable-gpu-sandbox"]
    : [
        "--enable-unsafe-webgpu",
        "--enable-features=Vulkan",
        "--use-gl=angle",
        "--use-angle=vulkan",
        "--use-vulkan=native",
        "--disable-vulkan-surface",
        "--ignore-gpu-blocklist",
        "--disable-gpu-sandbox",
      ];
  const proc = spawn(
    chromePath,
    [
      "--headless=new",
      "--no-sandbox",
      "--disable-dev-shm-usage",
      "--remote-debugging-port=0",
      ...gpuFlags,
      startUrl,
    ],
    {stdio: ["ignore", "pipe", "pipe"], env},
  );

  let stderrBuf = "";
  const browserWsUrl = await new Promise((resolveUrl, rejectUrl) => {
    const timer = setTimeout(() => rejectUrl(new Error(`Chromium CDP startup timeout:\n${stderrBuf}`)), 20000);
    proc.stderr.on("data", chunk => {
      stderrBuf += chunk.toString();
      const m = stderrBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (m) {
        clearTimeout(timer);
        resolveUrl(m[1]);
      }
    });
    proc.on("exit", code => {
      clearTimeout(timer);
      rejectUrl(new Error(`Chromium exited early (${code}):\n${stderrBuf}`));
    });
  });

  const debugPort = new URL(browserWsUrl).port;
  let target = null;
  for (let i = 0; i < 40; i++) {
    const list = await (await fetch(`http://127.0.0.1:${debugPort}/json/list`)).json();
    target = list.find(t => t.type === "page" && t.webSocketDebuggerUrl);
    if (target) break;
    await new Promise(r => setTimeout(r, 100));
  }
  if (!target) throw new Error("No DevTools page target found.");

  const ws = new WebSocket(target.webSocketDebuggerUrl);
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
      if (e2eScfMode && text.startsWith("[E2E]")) process.stdout.write(text + "\n");
    }
  });

  const send = (method, params = {}) =>
    new Promise((res, rej) => {
      const id = ++nextId;
      pending.set(id, {resolve: res, reject: rej});
      ws.send(JSON.stringify({id, method, params}));
    });

  await send("Runtime.enable");

  const evaluate = async expression => {
    const out = await send("Runtime.evaluate", {
      expression,
      awaitPromise: true,
      returnByValue: true,
    });
    if (out.exceptionDetails) {
      const desc = out.exceptionDetails.exception?.description ?? out.exceptionDetails.text ?? "Eval error";
      throw new Error(`Browser eval error: ${desc}`);
    }
    return out.result?.value;
  };

  return {
    evaluate,
    consoleLogs,
    close() {
      try { ws.close(); } catch {}
      try { proc.kill("SIGTERM"); } catch {}
    },
  };
}

const chromePath = findChromium();
const {server, origin} = await startStaticServer(siteDir);
const startPageUrl = e2eScfMode ? `${origin}/index.html` : `${origin}/__xc_bench__.html`;
const cdp = await launchChromiumCdp(chromePath, startPageUrl);

try {
  await new Promise(r => setTimeout(r, 400));

  if (e2eScfMode) {
    const e2eReport = await cdp.evaluate(`(async () => {
      // 1. Verify live index.html UI boots with real hardware WebGPU enabled.
      const waitUntil = async (fn, ms = 30000) => {
        const deadline = performance.now() + ms;
        while (performance.now() < deadline) {
          const val = fn();
          if (val) return val;
          await new Promise(r => setTimeout(r, 100));
        }
        throw new Error("Timeout waiting for live workbench UI");
      };
      const allowSoftwareFallback = ${swiftshaderMode ? "true" : "false"};
      try {
        await waitUntil(() => {
          const statusEl = document.getElementById("webgpu-status");
          const engineEl = document.getElementById("engine");
          const gpuOk = allowSoftwareFallback || (statusEl && statusEl.dataset.ready === "true");
          return gpuOk && engineEl && engineEl.dataset.state === "ready";
        }, 25000);
      } catch (err) {
        const diag = {
          engineState: document.getElementById("engine")?.dataset?.state,
          engineText: document.getElementById("engine")?.textContent,
          jobStatus: document.getElementById("job-status")?.textContent,
          webgpuReady: document.getElementById("webgpu-status")?.dataset?.ready,
          webgpuStatus: document.getElementById("webgpu-status")?.textContent,
          webgpuDetail: document.getElementById("webgpu-detail")?.textContent,
          crossOriginIsolated: self.crossOriginIsolated,
          hasNavigatorGpu: Boolean(navigator.gpu),
        };
        throw new Error(err.message + " diag=" + JSON.stringify(diag));
      }
      const uiCheck = {
        engineTagOn: document.getElementById("engine-tag")?.textContent ?? "",
        webgpuStatusOn: document.getElementById("webgpu-status")?.textContent ?? "",
        webgpuDetailOn: document.getElementById("webgpu-detail")?.textContent ?? "",
        toggleChecked: Boolean(document.getElementById("webgpu-accel-toggle")?.checked),
      };
      // Briefly toggle OFF and back ON to confirm UI state updates cleanly.
      const toggle = document.getElementById("webgpu-accel-toggle");
      toggle.checked = false;
      toggle.dispatchEvent(new Event("change"));
      uiCheck.engineTagOff = document.getElementById("engine-tag")?.textContent ?? "";
      uiCheck.webgpuStatusOff = document.getElementById("webgpu-status")?.textContent ?? "";
      toggle.checked = true;
      toggle.dispatchEvent(new Event("change"));

      // 2. Run real worker.mjs + sibling webgpu-xc-worker.mjs + SharedArrayBuffer end-to-end SCF!
      const {parseXYZ} = await import("./molecule.mjs");
      const {smilesToGeometry} = await import("./smiles.mjs");
      const {parseBasis, packBasis} = await import("./basis.mjs");
      const {WEBGPU_XC_CTRL_BYTES} = await import("./webgpu-xc-worker.mjs");
      const openChemLib = await import("./openchemlib-9.21.0/openchemlib.js");
      openChemLib.Resources.register(await (await fetch("./openchemlib-9.21.0/resources.json")).json());
      const basis631gd = parseBasis(await (await fetch("./basis-data/6-31g-d.json")).text(), "6-31G(d)");

      const gpuWorker = new Worker(new URL("./webgpu-xc-worker.mjs", location.href), {type: "module"});
      const gpuReady = await new Promise((resolve, reject) => {
        gpuWorker.onmessage = ({data}) => { if (data?.type === "webgpu-xc-ready") resolve(data); };
        gpuWorker.onerror = err => reject(new Error(err.message || "gpuWorker error"));
        gpuWorker.postMessage({
          type: "init",
          allowFallbackAdapter: ${swiftshaderMode ? "true" : "false"},
          simulateMobile: ${simulateMobileMode ? "true" : "false"},
        });
      });
      if (!gpuReady.available) throw new Error("webgpu-xc-worker unavailable: " + JSON.stringify(gpuReady));

      const calcWorker = new Worker(new URL("./worker.mjs", location.href), {type: "module"});
      const calcReady = await new Promise((resolve, reject) => {
        calcWorker.onmessage = ({data}) => {
          if (data?.type === "ready") resolve(data);
          else if (data?.type === "startup-error") reject(new Error(data.message));
        };
        calcWorker.onerror = err => reject(new Error(err.message || "calcWorker error"));
      });

      const ctrlSab = new SharedArrayBuffer(WEBGPU_XC_CTRL_BYTES);
      const dataSab = new SharedArrayBuffer(gpuReady.profile?.sharedBufferBytes ?? 16 * 1024 * 1024);
      const ch = new MessageChannel();
      gpuWorker.postMessage({type: "attach-port", ctrlSab, dataSab}, [ch.port1]);
      calcWorker.postMessage({
        type: "webgpu-xc-channel",
        ctrlSab,
        dataSab,
        enabled: true,
        adapterLabel: gpuReady.adapterLabel,
      }, [ch.port2]);

      let nextJobId = 1;
      const runJob = job => new Promise((resolve, reject) => {
        const id = nextJobId++;
        const t0 = performance.now();
        const handler = ({data}) => {
          if (data?.id !== id) return;
          if (data.type === "result") {
            calcWorker.removeEventListener("message", handler);
            resolve({...data.result, wallMs: performance.now() - t0});
          } else if (data.type === "error") {
            calcWorker.removeEventListener("message", handler);
            reject(new Error(data.message));
          }
        };
        calcWorker.addEventListener("message", handler);
        calcWorker.postMessage({id, job});
      });

      const benzeneLines = ["12", "Benzene"];
      for (let i = 0; i < 6; i++) {
        const a = i * Math.PI / 3;
        benzeneLines.push(\`C \${(1.397 * Math.cos(a)).toFixed(6)} \${(1.397 * Math.sin(a)).toFixed(6)} 0\`);
        benzeneLines.push(\`H \${(2.479 * Math.cos(a)).toFixed(6)} \${(2.479 * Math.sin(a)).toFixed(6)} 0\`);
      }
      const benzene = parseXYZ(benzeneLines.join("\\n"));
      const phenol = smilesToGeometry(openChemLib, "Oc1ccccc1");
      const lastPhenolH = phenol.numbers.lastIndexOf(1);
      const phenoxy = {
        numbers: phenol.numbers.filter((_, i) => i !== lastPhenolH),
        coordinates: phenol.coordinates.filter((_, i) => Math.floor(i / 3) !== lastPhenolH),
      };
      const ibuprofen = smilesToGeometry(openChemLib, "CC(C)Cc1ccc(C(C)C(=O)O)cc1");
      const alkaneLines = ["56", "C18H38"];
      const cc = 1.53, chLen = 1.09, halfAng = (109.47 * Math.PI / 180) / 2;
      const dxStep = cc * Math.sin(halfAng), dyStep = cc * Math.cos(halfAng);
      const chY = chLen * Math.cos(halfAng), chZ = chLen * Math.sin(halfAng);
      for (let i = 0; i < 18; i++) {
        const x = i * dxStep;
        const sign = i % 2 === 0 ? 1 : -1;
        const y = sign * 0.5 * dyStep;
        alkaneLines.push(\`C \${x.toFixed(5)} \${y.toFixed(5)} 0.00000\`);
        alkaneLines.push(\`H \${x.toFixed(5)} \${(y + sign * chY * 0.7).toFixed(5)} \${(chZ * 0.9).toFixed(5)}\`);
        alkaneLines.push(\`H \${x.toFixed(5)} \${(y + sign * chY * 0.7).toFixed(5)} \${(-chZ * 0.9).toFixed(5)}\`);
        if (i === 0) alkaneLines.push(\`H \${(x - chLen * 0.85).toFixed(5)} \${(y - sign * chLen * 0.5).toFixed(5)} 0.00000\`);
        if (i === 17) alkaneLines.push(\`H \${(x + chLen * 0.85).toFixed(5)} \${(y - sign * chLen * 0.5).toFixed(5)} 0.00000\`);
      }
      const octadecane = parseXYZ(alkaneLines.join("\\n"));

      const benchmarks = [
        {
          label: "C6H6 / PBE / def2-svp (grid 3, E, 1-RT GPU PBE)",
          job: {...benzene, method: "pbe-rks", basis: "def2-svp", charge: 0, multiplicity: 1, grid: 3, withForces: false, optimize: false},
        },
        {
          label: "C6H6 / r2SCAN-3c (grid 3, E, Hybrid)",
          job: {...benzene, method: "r2scan-3c-rks", basis: "def2-mTZVPP", charge: 0, multiplicity: 1, grid: 3, withForces: false, optimize: false},
        },
        {
          label: "C6H6 / r2SCAN-3c (grid 3, E+F, GPU XC Forces)",
          job: {...benzene, method: "r2scan-3c-rks", basis: "def2-mTZVPP", charge: 0, multiplicity: 1, grid: 3, withForces: true, optimize: false},
          expectXcForceGpu: true,
          forceTol: 1e-7,
          sumFTol: 1e-10,
        },
        {
          label: "Phenoxy radical (12a, mult=2) / r2SCAN-3c-UKS (grid 1, E)",
          job: {...phenoxy, method: "r2scan-3c-uks", basis: "def2-mTZVPP", charge: 0, multiplicity: 2, grid: 1, withForces: false, optimize: false},
          expectUks: true,
        },
        {
          label: "Ibuprofen+ radical (33a, mult=2) / r2SCAN-3c-UKS (grid 1, E)",
          job: {...ibuprofen, method: "r2scan-3c-uks", basis: "def2-mTZVPP", charge: 1, multiplicity: 2, grid: 1, withForces: false, optimize: false},
          expectUks: true,
        },
        {
          label: "C6H6 / B3LYP / def2-TZVP (RI-JK, grid 1, E)",
          job: {...benzene, method: "b3lyp-rks", basis: "def2-tzvp", auxiliaryBasis: "def2-universal-jkfit", charge: 0, multiplicity: 1, grid: 1, withForces: false, optimize: false},
          expectRikGpu: true,
        },
        {
          label: "Ibuprofen (33a) / B3LYP / 6-31G* (RI-JK, grid 1, E)",
          job: {...ibuprofen, method: "b3lyp-rks", basis: "6-31g-d", basisData: packBasis(basis631gd, ibuprofen.numbers, "cartesian").data, auxiliaryBasis: "def2-universal-jkfit", charge: 0, multiplicity: 1, grid: 1, withForces: false, optimize: false},
          expectRikGpu: true,
          // Cartesian 6-31G(d) + spherical jkfit has ~1e-9 Ha SCF stopping-floor sensitivity
          // at default 1e-6 density tol (verified 1.05e-9 Ha pure-CPU FP64 summation shift;
          // spherical def2-SVP hits 1.17e-11 Ha).
          parityTolHa: 1e-9,
        },
        {
          label: "Ibuprofen (33a) / B3LYP / def2-SVP (RI-JK, grid 1, E)",
          job: {...ibuprofen, method: "b3lyp-rks", basis: "def2-svp", auxiliaryBasis: "def2-universal-jkfit", charge: 0, multiplicity: 1, grid: 1, withForces: false, optimize: false},
          expectRikGpu: true,
        },
        {
          label: "Ibuprofen (33a) / r2SCAN-3c (grid 1, E, Hybrid)",
          job: {...ibuprofen, method: "r2scan-3c-rks", basis: "def2-mTZVPP", charge: 0, multiplicity: 1, grid: 1, withForces: false, optimize: false},
        },
        {
          label: "Ibuprofen (33a) / r2SCAN-3c (grid 1, E+F, Hybrid)",
          job: {...ibuprofen, method: "r2scan-3c-rks", basis: "def2-mTZVPP", charge: 0, multiplicity: 1, grid: 1, withForces: true, optimize: false},
          expectXcForceGpu: true,
          // 33-atom meta-GGA FP32 order-2 AO Hessian force leg achieves ~2.6e-7 Ha/Bohr
          // (exact |sumF| ~ 3.8e-13 Ha/Bohr; Benzene hits 7.5e-8 Ha/Bohr).
          forceTol: 5e-7,
          sumFTol: 1e-10,
        },
        {
          label: "Ibuprofen (33a) / r2SCAN-3c (grid 2, E, Hybrid)",
          job: {...ibuprofen, method: "r2scan-3c-rks", basis: "def2-mTZVPP", charge: 0, multiplicity: 1, grid: 2, withForces: false, optimize: false},
        },
        {
          label: "Ibuprofen (33a) / r2SCAN-3c (grid 2, E+F, Hybrid)",
          job: {...ibuprofen, method: "r2scan-3c-rks", basis: "def2-mTZVPP", charge: 0, multiplicity: 1, grid: 2, withForces: true, optimize: false},
        },
        {
          label: "C18H38 (56a) / r2SCAN-3c (grid 1, E, Hybrid)",
          job: {
            ...octadecane,
            method: "r2scan-3c-rks",
            basis: "def2-mTZVPP",
            charge: 0,
            multiplicity: 1,
            grid: 1,
            withForces: false,
            optimize: false,
          },
          parityTolHa: 1e-10,
        },
      ];
      const filterSubstr = ${JSON.stringify(e2eFilterArg)};
      const activeBenchmarks = filterSubstr
        ? benchmarks.filter(b => b.label.includes(filterSubstr))
        : benchmarks;

      // Warmup WebGPU pipelines on a tiny C6H6 run before timing.
      console.log("[E2E] Starting warmup C6H6/PBE grid 1...");
      const warm = await runJob({...benzene, method: "pbe-rks", basis: "def2-svp", charge: 0, multiplicity: 1, grid: 1, withForces: false, optimize: false, webgpuXcEnabled: true});
      console.log("[E2E] Warmup done in " + warm.wallMs.toFixed(0) + " ms (webgpuXcCalls=" + (warm.diagnostics?.webgpuXcCalls ?? 0) + ", mode=" + (warm.diagnostics?.webgpuXcMode ?? "none") + ")");

      const gpuOnlyMode = ${e2eGpuOnly ? "true" : "false"};
      const results = [];
      for (const tc of activeBenchmarks) {
        let cpu = null;
        if (!gpuOnlyMode) {
          console.log("[E2E] Running CPU: " + tc.label + " ...");
          cpu = await runJob({...tc.job, webgpuXcEnabled: false});
          console.log("[E2E]   CPU done: " + cpu.wallMs.toFixed(1) + " ms, iters=" + cpu.iterations + ", heap=" + ((cpu.diagnostics?.phaseProfile?.wasmHeapMb ?? 0).toFixed(1)) + "MiB, E=" + cpu.energy.toFixed(10));
        }
        console.log("[E2E] Running GPU: " + tc.label + " ...");
        const gpu = await runJob({...tc.job, webgpuXcEnabled: true});
        const dE = cpu ? Math.abs(gpu.energy - cpu.energy) : null;
        console.log("[E2E]   GPU done: " + gpu.wallMs.toFixed(1) + " ms, iters=" + gpu.iterations + ", calls=" + (gpu.diagnostics?.webgpuXcCalls ?? 0) + " (prop=" + (gpu.diagnostics?.webgpuXcProposalCalls ?? 0) + ", ds=" + (gpu.diagnostics?.webgpuXcDsAnchorCalls ?? 0) + ", delta=" + (gpu.diagnostics?.webgpuXcDeltaPolishCalls ?? 0) + ", cpuFb=" + (gpu.diagnostics?.webgpuXcCpuFallbackCalls ?? 0) + "), rikGpu=" + (gpu.diagnostics?.phaseProfile?.rikGpuCalls ?? 0) + "/" + (gpu.diagnostics?.phaseProfile?.rikCalls ?? 0) + ", xcForceGpu=" + (gpu.diagnostics?.phaseProfile?.xcForceGpuCalls ?? 0) + ", heap=" + ((gpu.diagnostics?.phaseProfile?.wasmHeapMb ?? 0).toFixed(1)) + "MiB, gpuXcMs=" + ((gpu.diagnostics?.webgpuXcSeconds ?? 0) * 1000).toFixed(1) + ", E=" + gpu.energy.toFixed(10) + (dE !== null ? ", |dE|=" + dE.toExponential(2) : ""));
        let sumF = null, maxDf = null;
        if (tc.job.withForces && Array.isArray(gpu.forces)) {
          let sx = 0, sy = 0, sz = 0;
          for (let i = 0; i < gpu.forces.length; i += 3) {
            sx += gpu.forces[i];
            sy += gpu.forces[i + 1];
            sz += gpu.forces[i + 2];
          }
          sumF = Math.hypot(sx, sy, sz);
          if (cpu && Array.isArray(cpu.forces)) {
            let df = 0;
            for (let i = 0; i < gpu.forces.length; i++) df = Math.max(df, Math.abs(gpu.forces[i] - cpu.forces[i]));
            maxDf = df;
          }
        }
        results.push({
          label: tc.label,
          atoms: tc.job.numbers.length,
          cpuWallMs: cpu ? +cpu.wallMs.toFixed(1) : null,
          gpuWallMs: +gpu.wallMs.toFixed(1),
          speedup: cpu ? +(cpu.wallMs / gpu.wallMs).toFixed(2) : null,
          cpuIters: cpu ? cpu.iterations : null,
          gpuIters: gpu.iterations,
          webgpuXcCalls: gpu.diagnostics?.webgpuXcCalls ?? 0,
          proposalCalls: gpu.diagnostics?.webgpuXcProposalCalls ?? 0,
          dsAnchorCalls: gpu.diagnostics?.webgpuXcDsAnchorCalls ?? 0,
          deltaPolishCalls: gpu.diagnostics?.webgpuXcDeltaPolishCalls ?? 0,
          cpuFallbackCalls: gpu.diagnostics?.webgpuXcCpuFallbackCalls ?? 0,
          webgpuXcMs: +((gpu.diagnostics?.webgpuXcSeconds ?? 0) * 1000).toFixed(1),
          webgpuXcMode: gpu.diagnostics?.webgpuXcMode ?? null,
          webgpuAdapter: gpu.diagnostics?.webgpuAdapter ?? null,
          phaseProfile: gpu.diagnostics?.phaseProfile ?? null,
          cpuPhaseProfile: cpu?.diagnostics?.phaseProfile ?? null,
          expectRikGpu: Boolean(tc.expectRikGpu),
          expectXcForceGpu: Boolean(tc.expectXcForceGpu),
          expectUks: Boolean(tc.expectUks),
          forceTol: tc.forceTol ?? 1e-7,
          sumFTol: tc.sumFTol ?? 1e-10,
          energyCpuHa: cpu ? +cpu.energy.toFixed(11) : null,
          energyGpuHa: +gpu.energy.toFixed(11),
          absDeltaEHa: dE !== null ? +dE.toExponential(2) : null,
          parityTolHa: tc.parityTolHa ?? 1e-10,
          sumFNorm: sumF !== null ? +sumF.toExponential(2) : null,
          maxForceDiff: maxDf !== null ? +maxDf.toExponential(2) : null,
        });
      }

      calcWorker.terminate();
      gpuWorker.terminate();
      return {
        threads: calcReady.threads,
        adapterLabel: gpuReady.adapterLabel,
        adapterInfo: gpuReady.info,
        profile: gpuReady.profile,
        uiCheck,
        results,
      };
    })()`, 480000);

    console.log("=== REAL RTX 5090 END-TO-END CONVERGED BROWSER SCF BENCHMARK ===");
    console.log(JSON.stringify(e2eReport, null, 2));
    if (!swiftshaderMode) {
      assert.ok(e2eReport.uiCheck.toggleChecked, "WebGPU toggle should default ON on hardware WebGPU");
      assert.match(e2eReport.uiCheck.engineTagOn, /WebGPU/, "engine-tag should show WebGPU when active");
      assert.doesNotMatch(e2eReport.uiCheck.engineTagOff, /WebGPU/, "engine-tag should hide WebGPU when toggled off");
    }
    for (const r of e2eReport.results) {
      assert.ok(r.webgpuXcCalls > 0, `${r.label}: expected webgpuXcCalls > 0, got ${r.webgpuXcCalls}`);
      if (simulateMobileMode) {
        // Mobile profile (dsEnabled === false): takes only a few exact CPU FP64 anchors
        // (<= 5) and keeps subsequent polish iterations on fast pure-FP32 GPU Delta-XC!
        assert.equal(r.dsAnchorCalls, 0, `${r.label}: mobile profile must not invoke GPU Dekker DS`);
        assert.ok(r.deltaPolishCalls >= 1, `${r.label}: mobile profile must execute GPU Delta-FP32 polish (got ${r.deltaPolishCalls})`);
        assert.ok(r.cpuFallbackCalls <= 5, `${r.label}: mobile profile CPU anchors (${r.cpuFallbackCalls}) exceeded bound 5`);
      } else {
        assert.equal(r.cpuFallbackCalls, 0, `${r.label}: expected cpuFallbackCalls == 0, got ${r.cpuFallbackCalls}`);
        assert.ok(r.dsAnchorCalls >= 1, `${r.label}: expected dsAnchorCalls >= 1, got ${r.dsAnchorCalls}`);
      }
      if (r.expectRikGpu) {
        assert.ok((r.phaseProfile?.rikGpuCalls ?? 0) > 0, `${r.label}: expected rikGpuCalls > 0`);
      }
      if (r.expectXcForceGpu) {
        assert.ok((r.phaseProfile?.xcForceGpuCalls ?? 0) > 0, `${r.label}: expected xcForceGpuCalls > 0`);
      }
      if (r.expectUks) {
        assert.ok((r.phaseProfile?.uksXcCalls ?? 0) > 0, `${r.label}: expected uksXcCalls > 0`);
      }
      if (r.absDeltaEHa !== null) {
        assert.ok(r.absDeltaEHa < (r.parityTolHa ?? 1e-10), `${r.label}: |dE|=${r.absDeltaEHa} >= ${r.parityTolHa ?? 1e-10} Ha`);
      }
      if (r.sumFNorm !== null) {
        assert.ok(r.sumFNorm < (r.sumFTol ?? 1e-10), `${r.label}: |sumF|=${r.sumFNorm} >= ${r.sumFTol ?? 1e-10}`);
      }
      if (r.maxForceDiff !== null) {
        assert.ok(r.maxForceDiff < (r.forceTol ?? 1e-7), `${r.label}: max|dF|=${r.maxForceDiff} >= ${r.forceTol ?? 1e-7}`);
      }
    }
    console.log("\nALL REAL RTX 5090 END-TO-END CONVERGED BROWSER SCF PARITY & SPEEDUP CHECKS PASSED.");
    process.exitCode = 0;
  } else if (dsBenchMode) {
    const dsReport = await cdp.evaluate(`(async () => {
      const {acquireWebGpuDevice} = await import("./webgpu.mjs");
      const {WebGpuResidentXcEngine, XC_FUNCTIONAL} = await import("./webgpu-xc.mjs");
      const {parseXYZ} = await import("./molecule.mjs");
      const {smilesToGeometry} = await import("./smiles.mjs");
      const openChemLib = await import("./openchemlib-9.21.0/openchemlib.js");
      openChemLib.Resources.register(await (await fetch("./openchemlib-9.21.0/resources.json")).json());

      let glueUrl = "./generativeqc_web_mt.mjs";
      if (!(await fetch(glueUrl, {method: "HEAD"})).ok) glueUrl = "./generativeqc_web.mjs";
      const {default: loadWasm} = await import(glueUrl);
      const wasm = await loadWasm();
      const threads = typeof wasm._gqc_web_thread_count === "function" ? wasm._gqc_web_thread_count() : 1;

      const handle = await acquireWebGpuDevice({
        requiredLimits: {
          maxStorageBufferBindingSize: 256 * 1024 * 1024,
          maxBufferSize: 512 * 1024 * 1024,
        },
      });
      if (!handle) throw new Error("WebGPU device unavailable");
      const device = handle.device;
      device.pushErrorScope("validation");

      const encoder = new TextEncoder();
      function allocString(str) {
        const bytes = encoder.encode(str + "\\0");
        const ptr = wasm._malloc(bytes.length);
        wasm.HEAPU8.set(bytes, ptr);
        return ptr;
      }

      function prepareWasmXc(geom, method, basis, gridLevel) {
        const count = geom.numbers.length;
        const numPtr = wasm._malloc(count * 4);
        const xyzPtr = wasm._malloc(count * 3 * 8);
        const methPtr = allocString(method);
        const basPtr = allocString(basis);
        try {
          wasm.HEAP32.set(geom.numbers, numPtr / 4);
          wasm.HEAPF64.set(geom.coordinates, xyzPtr / 8);
          const rc = wasm._gqc_web_xc_prepare(numPtr, xyzPtr, count, 0, 1, methPtr, basPtr, gridLevel, 0, 0);
          if (rc) throw new Error(wasm.UTF8ToString(wasm._gqc_web_last_error()));
          const basisJson = JSON.parse(wasm.UTF8ToString(wasm._gqc_web_xc_basis_json()));
          const ptsPtr = wasm._gqc_web_xc_grid_points_ptr();
          const wPtr = wasm._gqc_web_xc_grid_weights_ptr();
          const points = wasm.HEAPF64.slice(ptsPtr / 8, ptsPtr / 8 + basisJson.npts * 3);
          const weights = wasm.HEAPF64.slice(wPtr / 8, wPtr / 8 + basisJson.npts);
          return {basisJson, points, weights};
        } finally {
          wasm._free(basPtr);
          wasm._free(methPtr);
          wasm._free(xyzPtr);
          wasm._free(numPtr);
        }
      }

      function evalWasmAoRef(pointOffset, count, nao) {
        const outPtr = wasm._malloc(4 * count * nao * 8);
        try {
          const rc = wasm._gqc_web_xc_eval_ao_reference(pointOffset, count, 1, outPtr);
          if (rc) throw new Error(wasm.UTF8ToString(wasm._gqc_web_last_error()));
          const total = count * nao;
          const base = outPtr / 8;
          return {
            phi: wasm.HEAPF64.slice(base, base + total),
            dphiX: wasm.HEAPF64.slice(base + total, base + 2 * total),
            dphiY: wasm.HEAPF64.slice(base + 2 * total, base + 3 * total),
            dphiZ: wasm.HEAPF64.slice(base + 3 * total, base + 4 * total),
          };
        } finally {
          wasm._free(outPtr);
        }
      }

      function evalWasmCpuXcRef(functionalId, densityF64, nao) {
        const n2 = nao * nao;
        const dPtr = wasm._malloc(n2 * 8);
        const vPtr = wasm._malloc(n2 * 8);
        const sPtr = wasm._malloc(2 * 8);
        try {
          wasm.HEAPF64.set(densityF64, dPtr / 8);
          const t0 = performance.now();
          const rc = wasm._gqc_web_xc_eval_cpu_reference(functionalId, dPtr, vPtr, sPtr);
          const cpuMs = performance.now() - t0;
          if (rc) throw new Error(wasm.UTF8ToString(wasm._gqc_web_last_error()));
          const potential = wasm.HEAPF64.slice(vPtr / 8, vPtr / 8 + n2);
          const [energy, electrons] = wasm.HEAPF64.slice(sPtr / 8, sPtr / 8 + 2);
          return {energy, electrons, potential, cpuMs};
        } finally {
          wasm._free(sPtr);
          wasm._free(vPtr);
          wasm._free(dPtr);
        }
      }

      function createWasmPointXcF64(functionalId, gridWeightsF64) {
        const npts = gridWeightsF64.length;
        const featPtr = wasm._malloc(5 * npts * 8);
        const gridWPtr = wasm._malloc(npts * 8);
        const wtPtr = wasm._malloc(5 * npts * 8);
        const scPtr = wasm._malloc(2 * 8);
        wasm.HEAPF64.set(gridWeightsF64, gridWPtr / 8);
        return {
          evaluate(featuresF64, count) {
            wasm.HEAPF64.set(featuresF64.subarray(0, 5 * count), featPtr / 8);
            const rc = wasm._gqc_web_xc_eval_points_f64(functionalId, count, featPtr, gridWPtr, wtPtr, scPtr);
            if (rc) throw new Error(wasm.UTF8ToString(wasm._gqc_web_last_error()));
            const xcWeightsF64 = wasm.HEAPF64.slice(wtPtr / 8, wtPtr / 8 + 5 * count);
            return {xcWeightsF64, energy: wasm.HEAPF64[scPtr / 8], electrons: wasm.HEAPF64[scPtr / 8 + 1]};
          },
          destroy() {
            wasm._free(scPtr);
            wasm._free(wtPtr);
            wasm._free(gridWPtr);
            wasm._free(featPtr);
          },
        };
      }

      function makePhysicalDensity(basisJson, seedInit = 20261217) {
        const {nao, nocc} = basisJson;
        const factorB = new Float64Array(nao * nocc);
        let seed = seedInit >>> 0;
        const nextRand = () => {
          seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
          return (seed / 0x100000000) * 2 - 1;
        };
        for (let mo = 0; mo < nocc; mo++) {
          let norm2 = 0;
          const centerAo = Math.floor((mo * nao) / nocc);
          for (let ao = 0; ao < nao; ao++) {
            const dist = Math.abs(ao - centerAo);
            const v = dist < 12 ? (dist === 0 ? 1.0 : 0.25 * nextRand() / (1 + 0.3 * dist)) : 0.0;
            factorB[ao * nocc + mo] = v;
            norm2 += v * v;
          }
          const scale = Math.SQRT2 / Math.sqrt(norm2 || 1);
          for (let ao = 0; ao < nao; ao++) factorB[ao * nocc + mo] *= scale;
        }
        const density = new Float64Array(nao * nao);
        for (let i = 0; i < nao; i++) {
          for (let j = i; j < nao; j++) {
            let sum = 0;
            for (let k = 0; k < nocc; k++) sum += factorB[i * nocc + k] * factorB[j * nocc + k];
            density[i * nao + j] = sum;
            density[j * nao + i] = sum;
          }
        }
        return {density, factorB, nocc};
      }

      const water = parseXYZ("3\\nWater\\nO 0 0.1173 0\\nH -0.7572 -0.4692 0\\nH 0.7572 -0.4692 0");
      const benzeneLines = ["12", "Benzene"];
      for (let i = 0; i < 6; i++) {
        const a = i * Math.PI / 3;
        benzeneLines.push(\`C \${(1.397 * Math.cos(a)).toFixed(6)} \${(1.397 * Math.sin(a)).toFixed(6)} 0\`);
        benzeneLines.push(\`H \${(2.479 * Math.cos(a)).toFixed(6)} \${(2.479 * Math.sin(a)).toFixed(6)} 0\`);
      }
      const benzene = parseXYZ(benzeneLines.join("\\n"));
      const phenol = smilesToGeometry(openChemLib, "Oc1ccccc1");
      const lastPhenolH = phenol.numbers.lastIndexOf(1);
      const phenoxy = {
        numbers: phenol.numbers.filter((_, i) => i !== lastPhenolH),
        coordinates: phenol.coordinates.filter((_, i) => Math.floor(i / 3) !== lastPhenolH),
      };
      const ibuprofen = smilesToGeometry(openChemLib, "CC(C)Cc1ccc(C(C)C(=O)O)cc1");
      const alkaneLines = ["56", "C18H38"];
      const cc = 1.53, ch = 1.09, halfAng = (109.47 * Math.PI / 180) / 2;
      const dxStep = cc * Math.sin(halfAng), dyStep = cc * Math.cos(halfAng);
      const chY = ch * Math.cos(halfAng), chZ = ch * Math.sin(halfAng);
      for (let i = 0; i < 18; i++) {
        const x = i * dxStep;
        const sign = i % 2 === 0 ? 1 : -1;
        const y = sign * 0.5 * dyStep;
        alkaneLines.push(\`C \${x.toFixed(5)} \${y.toFixed(5)} 0.00000\`);
        alkaneLines.push(\`H \${x.toFixed(5)} \${(y + sign * chY * 0.7).toFixed(5)} \${(chZ * 0.9).toFixed(5)}\`);
        alkaneLines.push(\`H \${x.toFixed(5)} \${(y + sign * chY * 0.7).toFixed(5)} \${(-chZ * 0.9).toFixed(5)}\`);
        if (i === 0) alkaneLines.push(\`H \${(x - ch * 0.85).toFixed(5)} \${(y - sign * ch * 0.5).toFixed(5)} 0.00000\`);
        if (i === 17) alkaneLines.push(\`H \${(x + ch * 0.85).toFixed(5)} \${(y - sign * ch * 0.5).toFixed(5)} 0.00000\`);
      }
      const octadecane = parseXYZ(alkaneLines.join("\\n"));

      const xcEngine = new WebGpuResidentXcEngine(handle, {
        tilePoints: 2048,
        dsTilePoints: 1024,
        maxVramCacheBytes: 192 * 1024 * 1024,
      });

      const cases = [
        {label: "H2O / r2SCAN-3c (grid 2)", geom: water, method: "r2scan-3c-rks", basis: "def2-mTZVPP", gridLevel: 2},
        {label: "C6H6 / r2SCAN-3c (grid 3)", geom: benzene, method: "r2scan-3c-rks", basis: "def2-mTZVPP", gridLevel: 3},
        {label: "Ibuprofen (33a) / r2SCAN-3c (grid 1)", geom: ibuprofen, method: "r2scan-3c-rks", basis: "def2-mTZVPP", gridLevel: 1},
        {label: "C18H38 (56a) / r2SCAN-3c (grid 1)", geom: octadecane, method: "r2scan-3c-rks", basis: "def2-mTZVPP", gridLevel: 1},
      ];

      const results = [];
      for (const tc of cases) {
        const {basisJson, points, weights} = prepareWasmXc(tc.geom, tc.method, tc.basis, tc.gridLevel);
        const {density, factorB, nocc} = makePhysicalDensity(basisJson, 20261217);
        xcEngine.prepareGeometry(basisJson, points, weights, basisJson.npts, {needGrad: true, tilePoints: 2048});

        // 1. Dekker DS AO+grad parity on first 256 grid points.
        const verifyN = Math.min(256, basisJson.npts);
        const gpuAoDs = await xcEngine.evaluateAoSliceDsForVerification(0, verifyN);
        const cpuAo = evalWasmAoRef(0, verifyN, basisJson.nao);
        let maxPhiErr = 0, maxGradErr = 0, maxPhiVal = 0, maxGradVal = 0;
        for (let i = 0; i < verifyN * basisJson.nao; i++) {
          maxPhiErr = Math.max(maxPhiErr, Math.abs(gpuAoDs.phi[i] - cpuAo.phi[i]));
          maxPhiVal = Math.max(maxPhiVal, Math.abs(cpuAo.phi[i]));
          maxGradErr = Math.max(
            maxGradErr,
            Math.abs(gpuAoDs.dphiX[i] - cpuAo.dphiX[i]),
            Math.abs(gpuAoDs.dphiY[i] - cpuAo.dphiY[i]),
            Math.abs(gpuAoDs.dphiZ[i] - cpuAo.dphiZ[i]),
          );
          maxGradVal = Math.max(maxGradVal, Math.abs(cpuAo.dphiX[i]), Math.abs(cpuAo.dphiY[i]), Math.abs(cpuAo.dphiZ[i]));
        }

        // 2. Native 12T CPU FP64 XC reference.
        const cpuRef = evalWasmCpuXcRef(XC_FUNCTIONAL.R2SCAN, density, basisJson.nao);

        // 3. Single-call Dekker DS WebGPU Hybrid XC (with exact FP64 point evaluator).
        const ptEval64 = createWasmPointXcF64(XC_FUNCTIONAL.R2SCAN, weights);
        // Warmup pipelines on first case
        if (results.length === 0) {
          await xcEngine.evaluateHybridDs(density, (f, n) => ptEval64.evaluate(f, n), {
            needGrad: true, needTau: true, factorBF64: factorB, nocc,
          });
        }
        const dsRes = await xcEngine.evaluateHybridDs(density, (f, n) => ptEval64.evaluate(f, n), {
          needGrad: true, needTau: true, factorBF64: factorB, nocc,
        });
        let dsVxcErr = 0, vxcNorm = 0;
        for (let i = 0; i < cpuRef.potential.length; i++) {
          dsVxcErr = Math.max(dsVxcErr, Math.abs(dsRes.potential[i] - cpuRef.potential[i]));
          vxcNorm = Math.max(vxcNorm, Math.abs(cpuRef.potential[i]));
        }

        // 4. Single-call Delta-FP32 Iterative Polish from DS anchor at ||ΔD|| = 1e-3 and 1e-5.
        const {density: dAlt} = makePhysicalDensity(basisJson, 9912345);
        const rawPert = new Float64Array(density.length);
        let maxPert = 0;
        for (let i = 0; i < density.length; i++) {
          const diff = dAlt[i] - density[i];
          rawPert[i] = diff;
          maxPert = Math.max(maxPert, Math.abs(diff));
        }
        const deltaTests = [];
        const featuresRef = dsRes.featuresF64;
        const weightsRef = dsRes.xcWeightsF64;
        const vxcRef = dsRes.potential;
        for (const eps of [1e-3, 1e-5]) {
          const dPert = new Float64Array(density.length);
          const dScaled = new Float32Array(density.length);
          const scale = eps / (maxPert || 1);
          let sD = 0;
          for (let i = 0; i < density.length; i++) {
            const dd = rawPert[i] * scale;
            dPert[i] = density[i] + dd;
            sD = Math.max(sD, Math.abs(dd));
          }
          for (let i = 0; i < density.length; i++) dScaled[i] = (dPert[i] - density[i]) / sD;

          const cpuPert = evalWasmCpuXcRef(XC_FUNCTIONAL.R2SCAN, dPert, basisJson.nao);

          const t0 = performance.now();
          const passA = await xcEngine.evaluateHybridPassA(dScaled, {needGrad: true, needTau: true});
          const fNew = new Float64Array(5 * basisJson.npts);
          for (let g = 0; g < basisJson.npts; g++) {
            const base = 5 * g;
            const rho = Math.max(0, featuresRef[base] + sD * passA.featuresF32[base]);
            const gx = featuresRef[base + 1] + sD * passA.featuresF32[base + 1];
            const gy = featuresRef[base + 2] + sD * passA.featuresF32[base + 2];
            const gz = featuresRef[base + 3] + sD * passA.featuresF32[base + 3];
            const minTau = rho > 0 ? (gx * gx + gy * gy + gz * gz) / (8 * rho) : 0;
            const tau = Math.max(minTau, featuresRef[base + 4] + sD * passA.featuresF32[base + 4]);
            fNew[base] = rho;
            fNew[base + 1] = gx;
            fNew[base + 2] = gy;
            fNew[base + 3] = gz;
            fNew[base + 4] = tau;
          }
          const sc = ptEval64.evaluate(fNew, basisJson.npts);
          const wNew = sc.xcWeightsF64;
          let sGga = 0, sTau = 0;
          for (let g = 0; g < basisJson.npts; g++) {
            const base = 5 * g;
            for (let c = 0; c < 4; c++) sGga = Math.max(sGga, Math.abs(wNew[base + c] - weightsRef[base + c]));
            sTau = Math.max(sTau, Math.abs(wNew[base + 4] - weightsRef[base + 4]));
          }
          const sGgaSafe = Math.max(sGga, 1e-30);
          const sTauSafe = Math.max(sTau, 1e-30);
          const sMax = Math.max(sGgaSafe, sTauSafe);
          const dwF32 = new Float32Array(5 * basisJson.npts);
          for (let g = 0; g < basisJson.npts; g++) {
            const base = 5 * g;
            for (let c = 0; c < 4; c++) dwF32[base + c] = (wNew[base + c] - weightsRef[base + c]) / sGgaSafe;
            dwF32[base + 4] = (wNew[base + 4] - weightsRef[base + 4]) / sTauSafe;
          }
          const passB = await xcEngine.evaluateHybridPassB(dwF32, {
            needGrad: true,
            needTau: true,
            scaleGga: sGgaSafe / sMax,
            scaleTau: sTauSafe / sMax,
          });
          const vDelta = new Float64Array(density.length);
          let maxDeltaVxcErr = 0, maxPertVxc = 0;
          for (let i = 0; i < density.length; i++) {
            vDelta[i] = vxcRef[i] + sMax * passB.potential[i];
            maxDeltaVxcErr = Math.max(maxDeltaVxcErr, Math.abs(vDelta[i] - cpuPert.potential[i]));
            maxPertVxc = Math.max(maxPertVxc, Math.abs(cpuPert.potential[i]));
          }
          const deltaMs = performance.now() - t0;
          deltaTests.push({
            eps,
            deltaMs: +deltaMs.toFixed(1),
            speedupVsCpu: +(cpuPert.cpuMs / deltaMs).toFixed(1),
            energyErrHa: +Math.abs(sc.energy - cpuPert.energy).toExponential(2),
            vxcRelErr: +(maxDeltaVxcErr / (maxPertVxc || 1)).toExponential(2),
          });
        }

        ptEval64.destroy();
        results.push({
          label: tc.label,
          nao: basisJson.nao,
          npts: basisJson.npts,
          aoDsParity: {
            phiRelErr: +(maxPhiErr / (maxPhiVal || 1)).toExponential(2),
            gradRelErr: +(maxGradErr / (maxGradVal || 1)).toExponential(2),
          },
          cpuMs: +cpuRef.cpuMs.toFixed(1),
          dsAnchorMs: +dsRes.elapsedMs.toFixed(1),
          dsSpeedupVsCpu: +(cpuRef.cpuMs / dsRes.elapsedMs).toFixed(1),
          dsBreakdown: {
            passAMs: +dsRes.breakdown.passAMs.toFixed(1),
            pointXcMs: +dsRes.breakdown.pointXcMs.toFixed(1),
            passBMs: +dsRes.breakdown.passBMs.toFixed(1),
          },
          dsEnergyErrHa: +Math.abs(dsRes.energy - cpuRef.energy).toExponential(2),
          dsElectronErr: +Math.abs(dsRes.electrons - cpuRef.electrons).toExponential(2),
          dsVxcRelErr: +(dsVxcErr / (vxcNorm || 1)).toExponential(2),
          deltaTests,
        });
      }

      const valErr = await device.popErrorScope();
      const adapterInfo = handle.info;
      xcEngine.destroy();
      handle.destroy();
      return {glueUrl, threads, adapterInfo, validationError: valErr?.message ?? null, results};
    })()`, 300000);

    console.log("=== REAL RTX 5090 DEKKER-DS ANCHOR + DELTA-FP32 BENCHMARK & PARITY ===");
    console.log(JSON.stringify(dsReport, null, 2));
    assert.equal(dsReport.validationError, null, `WebGPU validation error: ${dsReport.validationError}`);
    for (const r of dsReport.results) {
      assert.ok(r.aoDsParity.phiRelErr < 1e-11, `${r.label}: DS Phi relErr=${r.aoDsParity.phiRelErr} >= 1e-11`);
      assert.ok(r.aoDsParity.gradRelErr < 1e-11, `${r.label}: DS gradPhi relErr=${r.aoDsParity.gradRelErr} >= 1e-11`);
      assert.ok(r.dsEnergyErrHa < 1e-11, `${r.label}: DS |dE_xc|=${r.dsEnergyErrHa} >= 1e-11 Ha`);
      assert.ok(r.dsVxcRelErr < 1e-11, `${r.label}: DS V_xc relErr=${r.dsVxcRelErr} >= 1e-11`);
      for (const dt of r.deltaTests) {
        const energyTol = dt.eps <= 1e-4 ? 1e-11 : 2e-9;
        const vxcTol = dt.eps <= 1e-4 ? 1e-10 : 2e-8;
        assert.ok(dt.energyErrHa < energyTol, `${r.label} eps=${dt.eps}: Delta |dE_xc|=${dt.energyErrHa} >= ${energyTol} Ha`);
        assert.ok(dt.vxcRelErr < vxcTol, `${r.label} eps=${dt.eps}: Delta V_xc relErr=${dt.vxcRelErr} >= ${vxcTol}`);
      }
    }
    console.log("\nALL REAL RTX 5090 DEKKER-DS ANCHOR & DELTA-FP32 PARITY CHECKS PASSED.");
    process.exitCode = 0;
  } else {

  const report = await cdp.evaluate(`(async () => {
    const {acquireWebGpuDevice} = await import("./webgpu.mjs");
    const {WebGpuResidentXcEngine, createWasmPointXcEvaluator, XC_FUNCTIONAL} = await import("./webgpu-xc.mjs");
    const {execute} = await import("./engine.mjs");
    const {parseXYZ} = await import("./molecule.mjs");
    const {smilesToGeometry} = await import("./smiles.mjs");
    const openChemLib = await import("./openchemlib-9.21.0/openchemlib.js");
    openChemLib.Resources.register(await (await fetch("./openchemlib-9.21.0/resources.json")).json());

    let glueUrl = "./generativeqc_web_mt.mjs";
    if (!(await fetch(glueUrl, {method: "HEAD"})).ok) glueUrl = "./generativeqc_web.mjs";
    const {default: loadWasm} = await import(glueUrl);
    const wasm = await loadWasm();
    const threads = typeof wasm._gqc_web_thread_count === "function" ? wasm._gqc_web_thread_count() : 1;

    const handle = await acquireWebGpuDevice({
      requiredLimits: {
        maxStorageBufferBindingSize: 256 * 1024 * 1024,
        maxBufferSize: 512 * 1024 * 1024,
      },
    });
    if (!handle) throw new Error("WebGPU device unavailable");
    const device = handle.device;
    device.pushErrorScope("validation");

    const encoder = new TextEncoder();
    function allocString(str) {
      const bytes = encoder.encode(str + "\\0");
      const ptr = wasm._malloc(bytes.length);
      wasm.HEAPU8.set(bytes, ptr);
      return ptr;
    }

    function prepareWasmXc(geom, method, basis, gridLevel) {
      const count = geom.numbers.length;
      const numPtr = wasm._malloc(count * 4);
      const xyzPtr = wasm._malloc(count * 3 * 8);
      const methPtr = allocString(method);
      const basPtr = allocString(basis);
      try {
        wasm.HEAP32.set(geom.numbers, numPtr / 4);
        wasm.HEAPF64.set(geom.coordinates, xyzPtr / 8);
        const rc = wasm._gqc_web_xc_prepare(numPtr, xyzPtr, count, 0, 1, methPtr, basPtr, gridLevel, 0, 0);
        if (rc) throw new Error(wasm.UTF8ToString(wasm._gqc_web_last_error()));
        const basisJson = JSON.parse(wasm.UTF8ToString(wasm._gqc_web_xc_basis_json()));
        const ptsPtr = wasm._gqc_web_xc_grid_points_ptr();
        const wPtr = wasm._gqc_web_xc_grid_weights_ptr();
        const points = wasm.HEAPF64.slice(ptsPtr / 8, ptsPtr / 8 + basisJson.npts * 3);
        const weights = wasm.HEAPF64.slice(wPtr / 8, wPtr / 8 + basisJson.npts);
        return {basisJson, points, weights};
      } finally {
        wasm._free(basPtr);
        wasm._free(methPtr);
        wasm._free(xyzPtr);
        wasm._free(numPtr);
      }
    }

    function evalWasmAoRef(pointOffset, count, nao) {
      const outPtr = wasm._malloc(4 * count * nao * 8);
      try {
        const rc = wasm._gqc_web_xc_eval_ao_reference(pointOffset, count, 1, outPtr);
        if (rc) throw new Error(wasm.UTF8ToString(wasm._gqc_web_last_error()));
        const total = count * nao;
        const base = outPtr / 8;
        return {
          phi: wasm.HEAPF64.slice(base, base + total),
          dphiX: wasm.HEAPF64.slice(base + total, base + 2 * total),
          dphiY: wasm.HEAPF64.slice(base + 2 * total, base + 3 * total),
          dphiZ: wasm.HEAPF64.slice(base + 3 * total, base + 4 * total),
        };
      } finally {
        wasm._free(outPtr);
      }
    }

    function evalWasmCpuXcRef(functionalId, densityF64, nao) {
      const n2 = nao * nao;
      const dPtr = wasm._malloc(n2 * 8);
      const vPtr = wasm._malloc(n2 * 8);
      const sPtr = wasm._malloc(2 * 8);
      try {
        wasm.HEAPF64.set(densityF64, dPtr / 8);
        const t0 = performance.now();
        const rc = wasm._gqc_web_xc_eval_cpu_reference(functionalId, dPtr, vPtr, sPtr);
        const cpuMs = performance.now() - t0;
        if (rc) throw new Error(wasm.UTF8ToString(wasm._gqc_web_last_error()));
        const potential = wasm.HEAPF64.slice(vPtr / 8, vPtr / 8 + n2);
        const [energy, electrons] = wasm.HEAPF64.slice(sPtr / 8, sPtr / 8 + 2);
        return {energy, electrons, potential, cpuMs};
      } finally {
        wasm._free(sPtr);
        wasm._free(vPtr);
        wasm._free(dPtr);
      }
    }

    // Build realistic physical low-rank PSD density D = B_occ * B_occ^T
    // (either from converged SCF orbitals when available, or normalized sparse MO factor).
    function makePhysicalDensity(basisJson, convergedOrbitals = null) {
      const {nao, nocc} = basisJson;
      const factorB = new Float64Array(nao * nocc);
      if (convergedOrbitals && convergedOrbitals.nao === nao) {
        const vecs = convergedOrbitals.channels[0].moVectors;
        const sqrt2 = Math.SQRT2;
        for (let mo = 0; mo < nocc; mo++) {
          for (let ao = 0; ao < nao; ao++) {
            factorB[ao * nocc + mo] = sqrt2 * vecs[mo * nao + ao];
          }
        }
      } else {
        // Construct a clean, physically scaled positive-semidefinite factor B_occ
        // (localized non-overlapping molecular-like orbitals across all shells including d/f).
        let seed = 20261217;
        const nextRand = () => {
          seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
          return (seed / 0x100000000) * 2 - 1;
        };
        for (let mo = 0; mo < nocc; mo++) {
          let norm2 = 0;
          const centerAo = Math.floor((mo * nao) / nocc);
          for (let ao = 0; ao < nao; ao++) {
            const dist = Math.abs(ao - centerAo);
            const v = dist < 12 ? (dist === 0 ? 1.0 : 0.25 * nextRand() / (1 + 0.3 * dist)) : 0.0;
            factorB[ao * nocc + mo] = v;
            norm2 += v * v;
          }
          const scale = Math.SQRT2 / Math.sqrt(norm2 || 1);
          for (let ao = 0; ao < nao; ao++) factorB[ao * nocc + mo] *= scale;
        }
      }
      const density = new Float64Array(nao * nao);
      for (let i = 0; i < nao; i++) {
        for (let j = i; j < nao; j++) {
          let sum = 0;
          for (let k = 0; k < nocc; k++) sum += factorB[i * nocc + k] * factorB[j * nocc + k];
          density[i * nao + j] = sum;
          density[j * nao + i] = sum;
        }
      }
      return {density, factorB, nocc};
    }

    // Geometries
    const water = parseXYZ("3\\nWater\\nO 0 0.1173 0\\nH -0.7572 -0.4692 0\\nH 0.7572 -0.4692 0");
    const benzeneLines = ["12", "Benzene"];
    for (let i = 0; i < 6; i++) {
      const a = i * Math.PI / 3;
      benzeneLines.push(\`C \${(1.397 * Math.cos(a)).toFixed(6)} \${(1.397 * Math.sin(a)).toFixed(6)} 0\`);
      benzeneLines.push(\`H \${(2.479 * Math.cos(a)).toFixed(6)} \${(2.479 * Math.sin(a)).toFixed(6)} 0\`);
    }
    const benzene = parseXYZ(benzeneLines.join("\\n"));
    const ibuprofen = smilesToGeometry(openChemLib, "CC(C)Cc1ccc(C(C)C(=O)O)cc1"); // 33 atoms C13H18O2
    // All-trans octadecane C18H38 (56 atoms, zigzag C-C=1.53 A, C-H=1.09 A, 109.5 deg)
    const alkaneLines = ["56", "C18H38"];
    const cc = 1.53, ch = 1.09, halfAng = (109.47 * Math.PI / 180) / 2;
    const dxStep = cc * Math.sin(halfAng), dyStep = cc * Math.cos(halfAng);
    const chY = ch * Math.cos(halfAng), chZ = ch * Math.sin(halfAng);
    for (let i = 0; i < 18; i++) {
      const x = i * dxStep;
      const sign = i % 2 === 0 ? 1 : -1;
      const y = sign * 0.5 * dyStep;
      alkaneLines.push(\`C \${x.toFixed(5)} \${y.toFixed(5)} 0.00000\`);
      alkaneLines.push(\`H \${x.toFixed(5)} \${(y + sign * chY * 0.7).toFixed(5)} \${(chZ * 0.9).toFixed(5)}\`);
      alkaneLines.push(\`H \${x.toFixed(5)} \${(y + sign * chY * 0.7).toFixed(5)} \${(-chZ * 0.9).toFixed(5)}\`);
      if (i === 0) alkaneLines.push(\`H \${(x - ch * 0.85).toFixed(5)} \${(y - sign * ch * 0.5).toFixed(5)} 0.00000\`);
      if (i === 17) alkaneLines.push(\`H \${(x + ch * 0.85).toFixed(5)} \${(y - sign * ch * 0.5).toFixed(5)} 0.00000\`);
    }
    const octadecane = parseXYZ(alkaneLines.join("\\n"));

    const xcEngine = new WebGpuResidentXcEngine(handle, {
      tilePoints: 2048,
      maxVramCacheBytes: 192 * 1024 * 1024,
    });

    const swiftshaderOnly = ${swiftshaderMode ? "true" : "false"};
    const cases = swiftshaderOnly
      ? [
          {
            label: "H2O / def2-svp (grid 1, PBE)",
            geom: water,
            method: "pbe-rks",
            basis: "def2-svp",
            gridLevel: 1,
            functionalId: XC_FUNCTIONAL.PBE,
            runConvergedScf: true,
            runInGpuPbe: true,
            needTau: false,
          },
          {
            label: "C6H6 / def2-svp (grid 1, PBE)",
            geom: benzene,
            method: "pbe-rks",
            basis: "def2-svp",
            gridLevel: 1,
            functionalId: XC_FUNCTIONAL.PBE,
            runConvergedScf: false,
            runInGpuPbe: true,
            needTau: false,
          },
          {
            label: "C6H6 / r2SCAN-3c (grid 1, r2SCAN+f)",
            geom: benzene,
            method: "r2scan-3c-rks",
            basis: "def2-mTZVPP",
            gridLevel: 1,
            functionalId: XC_FUNCTIONAL.R2SCAN,
            runConvergedScf: false,
            runInGpuPbe: true,
            needTau: true,
          },
        ]
      : [
          {
            label: "H2O / def2-svp (grid 3, PBE)",
            geom: water,
            method: "pbe-rks",
            basis: "def2-svp",
            gridLevel: 3,
            functionalId: XC_FUNCTIONAL.PBE,
            runConvergedScf: true,
            runInGpuPbe: true,
            needTau: false,
          },
          {
            label: "C6H6 / def2-svp (grid 3, PBE)",
            geom: benzene,
            method: "pbe-rks",
            basis: "def2-svp",
            gridLevel: 3,
            functionalId: XC_FUNCTIONAL.PBE,
            runConvergedScf: true,
            runInGpuPbe: true,
            needTau: false,
          },
          {
            label: "C6H6 / r2SCAN-3c (grid 3, r2SCAN+f)",
            geom: benzene,
            method: "r2scan-3c-rks",
            basis: "def2-mTZVPP",
            gridLevel: 3,
            functionalId: XC_FUNCTIONAL.R2SCAN,
            runConvergedScf: false,
            runInGpuPbe: true,
            needTau: true,
          },
          {
            label: "Ibuprofen C13H18O2 (33 atoms) / r2SCAN-3c (grid 1)",
            geom: ibuprofen,
            method: "r2scan-3c-rks",
            basis: "def2-mTZVPP",
            gridLevel: 1,
            functionalId: XC_FUNCTIONAL.R2SCAN,
            runConvergedScf: false,
            runInGpuPbe: true,
            needTau: true,
          },
          {
            label: "C18H38 (56 atoms) / r2SCAN-3c (grid 1)",
            geom: octadecane,
            method: "r2scan-3c-rks",
            basis: "def2-mTZVPP",
            gridLevel: 1,
            functionalId: XC_FUNCTIONAL.R2SCAN,
            runConvergedScf: false,
            runInGpuPbe: true,
            needTau: true,
          },
        ];

    const results = [];
    for (const tc of cases) {
      let convergedOrbitals = null;
      if (tc.runConvergedScf) {
        execute(wasm, {...tc.geom, method: tc.method, basis: tc.basis, charge: 0, multiplicity: 1, grid: tc.gridLevel, withForces: false, optimize: false});
        convergedOrbitals = JSON.parse(wasm.UTF8ToString(wasm._gqc_web_orbital_basis_json()));
      }

      const {basisJson, points, weights} = prepareWasmXc(tc.geom, tc.method, tc.basis, tc.gridLevel);
      const {density, factorB, nocc} = makePhysicalDensity(basisJson, convergedOrbitals);
      const setup = xcEngine.prepareGeometry(basisJson, points, weights, basisJson.npts, {
        needGrad: true,
        tilePoints: 2048,
      });

      // 1. Element-by-element GPU AO + gradient parity on first 256 grid points.
      const verifyN = Math.min(256, basisJson.npts);
      const gpuAo = await xcEngine.evaluateAoSliceForVerification(0, verifyN);
      const cpuAo = evalWasmAoRef(0, verifyN, basisJson.nao);
      let maxPhiErr = 0, maxGradErr = 0, maxPhiVal = 0, maxGradVal = 0;
      for (let i = 0; i < verifyN * basisJson.nao; i++) {
        maxPhiErr = Math.max(maxPhiErr, Math.abs(gpuAo.phi[i] - cpuAo.phi[i]));
        maxPhiVal = Math.max(maxPhiVal, Math.abs(cpuAo.phi[i]));
        maxGradErr = Math.max(
          maxGradErr,
          Math.abs(gpuAo.dphiX[i] - cpuAo.dphiX[i]),
          Math.abs(gpuAo.dphiY[i] - cpuAo.dphiY[i]),
          Math.abs(gpuAo.dphiZ[i] - cpuAo.dphiZ[i]),
        );
        maxGradVal = Math.max(maxGradVal, Math.abs(cpuAo.dphiX[i]), Math.abs(cpuAo.dphiY[i]), Math.abs(cpuAo.dphiZ[i]));
      }

      // 2. Native 12-thread WASM-MT CPU FP64 XC reference (target functional).
      const cpuRef = evalWasmCpuXcRef(tc.functionalId, density, basisJson.nao);

      // 3. Mode 2: Hybrid Resident-VRAM GPU AO+GEMM + 12T WASM-FP64 Point XC (both D and B_occ!).
      const ptEval = createWasmPointXcEvaluator(wasm, tc.functionalId, basisJson.npts);
      // Warmup
      await xcEngine.evaluateHybrid(density, (f, w, n) => ptEval.evaluate(f, w, n), {
        needGrad: true,
        needTau: tc.needTau,
        factorB,
        nocc,
      });
      const gpuHybridFactor = await xcEngine.evaluateHybrid(density, (f, w, n) => ptEval.evaluate(f, w, n), {
        needGrad: true,
        needTau: tc.needTau,
        factorB,
        nocc,
      });
      const gpuHybridDensity = await xcEngine.evaluateHybrid(density, (f, w, n) => ptEval.evaluate(f, w, n), {
        needGrad: true,
        needTau: tc.needTau,
      });
      ptEval.destroy();

      let maxVxcErrFactor = 0, maxVxcErrDens = 0, maxVxcVal = 0;
      for (let i = 0; i < cpuRef.potential.length; i++) {
        maxVxcErrFactor = Math.max(maxVxcErrFactor, Math.abs(gpuHybridFactor.potential[i] - cpuRef.potential[i]));
        maxVxcErrDens = Math.max(maxVxcErrDens, Math.abs(gpuHybridDensity.potential[i] - cpuRef.potential[i]));
        maxVxcVal = Math.max(maxVxcVal, Math.abs(cpuRef.potential[i]));
      }

      // 4. Mode 1: True 1-Round-Trip In-GPU PBE (compare vs CPU PBE!).
      let inGpuPbe = null;
      if (tc.runInGpuPbe) {
        const cpuPbeRef = tc.functionalId === XC_FUNCTIONAL.PBE
          ? cpuRef
          : evalWasmCpuXcRef(XC_FUNCTIONAL.PBE, density, basisJson.nao);
        // Warmup + timed run
        await xcEngine.evaluateInGpuLdaPbe(density, {isPbe: true, factorB, nocc});
        const gpuPbeFactor = await xcEngine.evaluateInGpuLdaPbe(density, {isPbe: true, factorB, nocc});
        const gpuPbeDens = await xcEngine.evaluateInGpuLdaPbe(density, {isPbe: true});
        let pbeVxcErr = 0, pbeVxcMax = 0;
        for (let i = 0; i < cpuPbeRef.potential.length; i++) {
          pbeVxcErr = Math.max(pbeVxcErr, Math.abs(gpuPbeFactor.potential[i] - cpuPbeRef.potential[i]));
          pbeVxcMax = Math.max(pbeVxcMax, Math.abs(cpuPbeRef.potential[i]));
        }
        inGpuPbe = {
          cpuPbeMs: +cpuPbeRef.cpuMs.toFixed(1),
          gpu1RtFactorMs: +gpuPbeFactor.elapsedMs.toFixed(2),
          gpu1RtDensityMs: +gpuPbeDens.elapsedMs.toFixed(2),
          speedupFactor: +(cpuPbeRef.cpuMs / gpuPbeFactor.elapsedMs).toFixed(1),
          speedupDensity: +(cpuPbeRef.cpuMs / gpuPbeDens.elapsedMs).toFixed(1),
          energyErrHa: +Math.abs(gpuPbeFactor.energy - cpuPbeRef.energy).toExponential(2),
          electronErr: +Math.abs(gpuPbeFactor.electrons - cpuPbeRef.electrons).toExponential(2),
          vxcRelErr: +(pbeVxcErr / (pbeVxcMax || 1)).toExponential(2),
        };
      }

      results.push({
        label: tc.label,
        atoms: tc.geom.numbers.length,
        nao: basisJson.nao,
        nocc,
        shells: basisJson.shells.length,
        npts: basisJson.npts,
        cacheAOsInVram: setup.cacheAOsInVram,
        uploadKB: +(setup.uploadBytes / 1024).toFixed(1),
        vramAoMB: +(setup.vramAoBytes / (1024 * 1024)).toFixed(1),
        setupMs: +setup.setupMs.toFixed(2),
        aoParity: {
          phiRelErr: +(maxPhiErr / (maxPhiVal || 1)).toExponential(2),
          gradRelErr: +(maxGradErr / (maxGradVal || 1)).toExponential(2),
        },
        targetXc: {
          cpuMs: +cpuRef.cpuMs.toFixed(1),
          gpuHybridFactorMs: +gpuHybridFactor.elapsedMs.toFixed(2),
          gpuHybridDensityMs: +gpuHybridDensity.elapsedMs.toFixed(2),
          breakdownFactor: {
            passAMs: +gpuHybridFactor.breakdown.passAMs.toFixed(2),
            pointXcMs: +gpuHybridFactor.breakdown.pointXcMs.toFixed(2),
            passBMs: +gpuHybridFactor.breakdown.passBMs.toFixed(2),
          },
          speedupFactor: +(cpuRef.cpuMs / gpuHybridFactor.elapsedMs).toFixed(1),
          speedupDensity: +(cpuRef.cpuMs / gpuHybridDensity.elapsedMs).toFixed(1),
          energyCpuHa: +cpuRef.energy.toFixed(8),
          energyErrFactorHa: +Math.abs(gpuHybridFactor.energy - cpuRef.energy).toExponential(2),
          energyErrDensityHa: +Math.abs(gpuHybridDensity.energy - cpuRef.energy).toExponential(2),
          electronErr: +Math.abs(gpuHybridFactor.electrons - cpuRef.electrons).toExponential(2),
          vxcRelErrFactor: +(maxVxcErrFactor / (maxVxcVal || 1)).toExponential(2),
          vxcRelErrDensity: +(maxVxcErrDens / (maxVxcVal || 1)).toExponential(2),
        },
        inGpuPbe,
      });
    }

    const valErr = await device.popErrorScope();
    const adapterInfo = handle.info;
    xcEngine.destroy();
    handle.destroy();
    return {glueUrl, threads, adapterInfo, validationError: valErr?.message ?? null, results};
  })()`);

  console.log("=== REAL RTX 5090 RESIDENT-VRAM WEBGPU DFT/XC BENCHMARK & PARITY ===");
  console.log(JSON.stringify(report, null, 2));
  assert.equal(report.validationError, null, `WebGPU validation error: ${report.validationError}`);
  for (const r of report.results) {
    assert.ok(r.aoParity.phiRelErr < 1e-5, `${r.label}: Phi relErr ${r.aoParity.phiRelErr} >= 1e-5`);
    assert.ok(r.aoParity.gradRelErr < 1e-4, `${r.label}: gradPhi relErr ${r.aoParity.gradRelErr} >= 1e-4`);
    assert.ok(r.targetXc.vxcRelErrFactor < 5e-4, `${r.label}: hybrid V_xc relErr ${r.targetXc.vxcRelErrFactor} >= 5e-4`);
    if (r.inGpuPbe) {
      assert.ok(r.inGpuPbe.vxcRelErr < 5e-4, `${r.label}: 1-RT PBE V_xc relErr ${r.inGpuPbe.vxcRelErr} >= 5e-4`);
    }
  }
  console.log("\nALL REAL RTX 5090 RESIDENT-VRAM WEBGPU XC PARITY & BENCHMARK CHECKS PASSED.");
  }
} finally {
  if (cdp.consoleLogs.length) {
    console.log("\n--- Browser Console ---");
    for (const line of cdp.consoleLogs.slice(-20)) console.log(line);
  }
  cdp.close();
  server.close();
}
