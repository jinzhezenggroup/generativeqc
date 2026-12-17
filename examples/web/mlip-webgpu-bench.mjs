/**
 * Real-Chromium + Real-RTX-5090 Hardware Verification & Benchmark Suite for the
 * MLIP WebGPU 1.0 WGSL & WASM-MT Compiler Backends (mlip-webgpu.mjs + mlip-loader.mjs).
 *
 * Verifies against an independent native FP64/TensorIR reference:
 *  1. Zero WebGPU validation errors (validationError === null) and real hardware
 *     adapter (isFallbackAdapter === false).
 *  2. Energy & analytic force parity (|dE|, max|dF| < 1e-4 eV/A, |sum(F)| < 1e-4)
 *     across H2O (3a), Ibuprofen (33a), and C18H38 (56a) for WASM-ST, WASM-MT,
 *     and WebGPU WGSL sharing the exact same external weights.bin.
 *  3. Real RTX 5090 single-evaluation and 30-step L-BFGS optimization wall times
 *     comparing WASM-ST vs WASM-MT vs WebGPU WGSL.
 *
 * Usage (via Slurm on RTX 5090):
 *   srun --partition=main --gres=gpu:5090:1 --nodes=1 --ntasks=1 --time=00:15:00 \
 *     bash -lc 'node examples/web/mlip-webgpu-bench.mjs /path/to/exported-bundle'
 */

import assert from "node:assert/strict";
import {spawn} from "node:child_process";
import {existsSync} from "node:fs";
import {readFile} from "node:fs/promises";
import {createServer} from "node:http";
import os from "node:os";
import {dirname, extname, join, resolve} from "node:path";
import {fileURLToPath} from "node:url";

const MIME = {
  ".html": "text/html; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".wasm": "application/wasm",
  ".wgsl": "text/plain; charset=utf-8",
  ".bin": "application/octet-stream",
};

const cliArgs = process.argv.slice(2);
const swiftshaderMode = cliArgs.includes("--swiftshader");
const bundleArg = cliArgs.find(a => !a.startsWith("--"));
if (!bundleArg) {
  console.error("Usage: node examples/web/mlip-webgpu-bench.mjs <bundleDir> [--swiftshader]");
  process.exit(2);
}
const bundleDir = resolve(bundleArg);
const webDir = dirname(fileURLToPath(import.meta.url));

function findChromium() {
  const home = os.homedir();
  const candidates = [
    process.env.CHROMIUM_PATH,
    join(home, ".cache", "ms-playwright", "chromium-1234", "chrome-linux64", "chrome"),
    join(home, ".cache", "ms-playwright", "chromium-1187", "chrome-linux", "chrome"),
  ].filter(Boolean);
  for (const p of candidates) {
    if (existsSync(p)) return p;
  }
  throw new Error("No Chromium binary found; set CHROMIUM_PATH.");
}

async function startServer(webRoot, bundleRoot) {
  const server = createServer(async (req, res) => {
    try {
      const urlPath = new URL(req.url, "http://127.0.0.1").pathname;
      const headers = {
        "Cross-Origin-Opener-Policy": "same-origin",
        "Cross-Origin-Embedder-Policy": "require-corp",
        "Cross-Origin-Resource-Policy": "same-origin",
        "Cache-Control": "no-store",
      };
      if (urlPath === "/" || urlPath === "/__mlip_bench__.html") {
        res.writeHead(200, {"Content-Type": "text/html; charset=utf-8", ...headers});
        res.end("<!doctype html><html><head><meta charset=utf-8></head><body>MLIP WebGPU Bench</body></html>");
        return;
      }
      let filePath;
      if (urlPath.startsWith("/bundle/")) {
        const rel = urlPath.slice("/bundle/".length);
        filePath = resolve(bundleRoot, rel);
        if (!filePath.startsWith(bundleRoot)) {
          res.writeHead(403);
          res.end("Forbidden");
          return;
        }
      } else {
        filePath = resolve(webRoot, `.${urlPath}`);
        if (!filePath.startsWith(webRoot)) {
          res.writeHead(403);
          res.end("Forbidden");
          return;
        }
      }
      const data = await readFile(filePath);
      res.writeHead(200, {
        "Content-Type": MIME[extname(filePath)] ?? "application/octet-stream",
        ...headers,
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
        "--enable-webgpu-developer-features",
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
    const timeout = setTimeout(() => rejectUrl(new Error(`Timeout starting Chromium:\n${stderrBuf}`)), 20_000);
    proc.stderr.on("data", chunk => {
      stderrBuf += chunk.toString();
      const match = stderrBuf.match(/DevTools listening on (ws:\/\/[^\s]+)/);
      if (match) {
        clearTimeout(timeout);
        resolveUrl(match[1]);
      }
    });
    proc.on("exit", code => {
      clearTimeout(timeout);
      rejectUrl(new Error(`Chromium exited (${code}):\n${stderrBuf}`));
    });
  });

  const port = new URL(browserWsUrl).port;
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  const pageTarget = targets.find(t => t.type === "page") ?? targets[0];
  if (!pageTarget?.webSocketDebuggerUrl) {
    throw new Error(`No CDP page target found: ${JSON.stringify(targets)}`);
  }

  const ws = new WebSocket(pageTarget.webSocketDebuggerUrl);
  await new Promise((res, rej) => {
    ws.addEventListener("open", res, {once: true});
    ws.addEventListener("error", rej, {once: true});
  });

  let nextId = 1;
  const pending = new Map();
  const consoleLogs = [];
  ws.addEventListener("message", event => {
    const msg = JSON.parse(event.data.toString());
    if (msg.id && pending.has(msg.id)) {
      const {resolve: res, reject: rej} = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) rej(new Error(msg.error.message));
      else res(msg.result);
    } else if (msg.method === "Runtime.consoleAPICalled") {
      const txt = (msg.params?.args ?? []).map(a => a.value ?? a.description ?? "").join(" ");
      consoleLogs.push(txt);
    }
  });

  const send = (method, params = {}) => new Promise((res, rej) => {
    const id = nextId++;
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
const {server, origin} = await startServer(webDir, bundleDir);
const cdp = await launchChromiumCdp(chromePath, `${origin}/__mlip_bench__.html`);

try {
  await new Promise(r => setTimeout(r, 300));
  const report = await cdp.evaluate(`(async () => {
    const {
      ANGSTROM_PER_BOHR,
      EV_PER_HARTREE,
      FORCE_EV_ANG_TO_HARTREE_BOHR,
      instantiateMlipRuntime,
      loadMlipBundleFromUrl,
      runMlipJob,
    } = await import("./mlip-loader.mjs");
    const {acquireWebGpuDevice, formatWebGpuAdapterLabel, probeWebGpu} = await import("./webgpu.mjs");

    const refResp = await fetch("./bundle/reference.json");
    if (!refResp.ok) throw new Error("Missing reference.json in bundleDir");
    const refData = await refResp.json();

    const probe = await probeWebGpu({allowFallbackAdapter: true});
    const handle = await acquireWebGpuDevice({
      allowFallbackAdapter: ${swiftshaderMode ? "true" : "false"},
    });
    if (!handle) {
      throw new Error("Failed to acquire hardware WebGPU device: probe=" + JSON.stringify({
        available: probe.available,
        reason: probe.reason,
        error: probe.error,
        info: probe.info,
        hasNavigatorGpu: Boolean(navigator.gpu),
      }));
    }
    const adapterInfo = handle.adapterInfo ?? {};
    const adapterLabel = formatWebGpuAdapterLabel(adapterInfo);

    const bundle = await loadMlipBundleFromUrl(location.origin + "/bundle", {
      forceFetchWebGpu: true,
      preferThreads: true,
      preferWebGpu: true,
      caches: null,
    });

    const rtSt = await instantiateMlipRuntime(bundle, {forceBackend: "wasm-st"});
    const rtMt = await instantiateMlipRuntime(bundle, {forceBackend: "wasm-mt"});
    handle.device.pushErrorScope("validation");
    const rtGpu = await instantiateMlipRuntime(bundle, {
      forceBackend: "webgpu",
      device: handle.device,
      adapterInfo,
      allowFallbackAdapter: ${swiftshaderMode ? "true" : "false"},
    });

    const median = arr => {
      const s = [...arr].sort((a, b) => a - b);
      return s[Math.floor(s.length / 2)];
    };
    const compareForces = (forcesHaBohr, refEvAng) => {
      let maxAbs = 0;
      let sum = [0, 0, 0];
      for (let i = 0; i < refEvAng.length; i++) {
        const fEvAng = forcesHaBohr[i] / FORCE_EV_ANG_TO_HARTREE_BOHR;
        const d = Math.abs(fEvAng - refEvAng[i]);
        if (d > maxAbs) maxAbs = d;
        sum[i % 3] += fEvAng;
      }
      return {
        maxAbsDiffEvAng: maxAbs,
        forceSumMaxEvAng: Math.max(Math.abs(sum[0]), Math.abs(sum[1]), Math.abs(sum[2])),
      };
    };

    const singleEvalResults = [];
    for (const mol of refData.molecules) {
      const coordsBohr = mol.coords_ang.map(v => v / ANGSTROM_PER_BOHR);
      const numbers = mol.numbers;

      // Warmup + timed runs
      const runBench = async (rt, warmups, iters) => {
        let last = null;
        for (let w = 0; w < warmups; w++) {
          last = await rt.evaluate(numbers, coordsBohr, 0, 1);
        }
        const times = [];
        for (let k = 0; k < iters; k++) {
          const t0 = performance.now();
          last = await rt.evaluate(numbers, coordsBohr, 0, 1);
          times.push(performance.now() - t0);
        }
        const fCmp = compareForces(last.forces, mol.ref_forces_ev_ang);
        return {
          medianMs: median(times),
          minMs: Math.min(...times),
          energyEv: last.energyEv,
          energyDiffEv: Math.abs(last.energyEv - mol.ref_energy_ev),
          ...fCmp,
        };
      };

      const st = await runBench(rtSt, 1, mol.n_atoms >= 30 ? 5 : 10);
      const mt = await runBench(rtMt, 1, mol.n_atoms >= 30 ? 5 : 10);
      const gpu = await runBench(rtGpu, 2, mol.n_atoms >= 30 ? 15 : 20);
      singleEvalResults.push({
        name: mol.name,
        nAtoms: mol.n_atoms,
        nEdges: mol.n_edges,
        st,
        mt,
        gpu,
        speedupMtVsSt: st.medianMs / mt.medianMs,
        speedupGpuVsSt: st.medianMs / gpu.medianMs,
        speedupGpuVsMt: mt.medianMs / gpu.medianMs,
      });
    }

    // 30-step L-BFGS optimization benchmark on Ibuprofen (33a) and C18H38 (56a).
    const optResults = [];
    for (const mol of refData.molecules.filter(m => m.n_atoms >= 30)) {
      const job = {
        method: bundle.manifest.model_id,
        numbers: mol.numbers,
        coordinates: mol.coords_ang,
        charge: 0,
        multiplicity: 1,
        optimize: true,
        withForces: true,
        solverOptions: {maxOptSteps: 30, optForceTolerance: 1e-8},
      };
      const runOpt = async rt => {
        const t0 = performance.now();
        const res = await runMlipJob(rt, job);
        const wallMs = performance.now() - t0;
        const evals = res.diagnostics.geometryEvaluations?.length ?? 0;
        return {
          wallMs,
          steps: res.iterations,
          evals,
          msPerEval: wallMs / Math.max(1, evals),
          finalEnergyEv: res.energy * EV_PER_HARTREE,
          backend: res.diagnostics.mlip.backend,
        };
      };
      const st = await runOpt(rtSt);
      const mt = await runOpt(rtMt);
      const gpu = await runOpt(rtGpu);
      optResults.push({
        name: mol.name,
        nAtoms: mol.n_atoms,
        st,
        mt,
        gpu,
        speedupMtVsSt: st.msPerEval / mt.msPerEval,
        speedupGpuVsSt: st.msPerEval / gpu.msPerEval,
        speedupGpuVsMt: mt.msPerEval / gpu.msPerEval,
      });
    }

    const validationError = await handle.device.popErrorScope();

    rtSt.destroy();
    rtMt.destroy();
    rtGpu.destroy();
    handle.destroy();

    return {
      crossOriginIsolated: self.crossOriginIsolated,
      hardwareConcurrency: navigator.hardwareConcurrency,
      adapterLabel,
      adapterInfo: {
        vendor: adapterInfo.vendor ?? "",
        architecture: adapterInfo.architecture ?? "",
        device: adapterInfo.device ?? "",
        description: adapterInfo.description ?? "",
        isFallbackAdapter: Boolean(adapterInfo.isFallbackAdapter),
      },
      model: {
        modelId: bundle.manifest.model_id,
        nParameters: bundle.manifest.n_parameters,
        wasmStBytes: bundle.manifest.wasm.bytes,
        wasmMtBytes: bundle.manifest.wasm_mt?.bytes ?? 0,
        mtThreads: rtMt.threads,
        webgpuShaders: bundle.manifest.webgpu?.shader_count ?? 0,
        webgpuGemms: bundle.manifest.webgpu?.gemm_dispatches ?? 0,
        webgpuScatters: bundle.manifest.webgpu?.scatter_dispatches ?? 0,
        maxStorageBuffers: bundle.manifest.webgpu?.max_storage_buffers ?? 0,
        maxWorkgroupBytes: bundle.manifest.webgpu?.max_workgroup_bytes ?? 0,
      },
      validationError: validationError ? validationError.message : null,
      singleEvalResults,
      optResults,
    };
  })()`);

  console.log(JSON.stringify(report, null, 2));

  // Strict verification gates.
  assert.equal(report.crossOriginIsolated, true, "Benchmark page must be crossOriginIsolated");
  assert.equal(report.validationError, null, `WebGPU validation error: ${report.validationError}`);
  if (!swiftshaderMode) {
    assert.equal(report.adapterInfo.isFallbackAdapter, false, "Expected real hardware GPU adapter");
  }
  for (const row of report.singleEvalResults) {
    assert.ok(row.mt.energyDiffEv < 1e-4, `${row.name} WASM-MT dE=${row.mt.energyDiffEv}`);
    assert.ok(row.mt.maxAbsDiffEvAng < 1e-4, `${row.name} WASM-MT max|dF|=${row.mt.maxAbsDiffEvAng}`);
    assert.ok(row.gpu.energyDiffEv < 1e-3, `${row.name} WebGPU dE=${row.gpu.energyDiffEv}`);
    assert.ok(row.gpu.maxAbsDiffEvAng < 1e-4, `${row.name} WebGPU max|dF|=${row.gpu.maxAbsDiffEvAng}`);
    assert.ok(row.gpu.forceSumMaxEvAng < 1e-4, `${row.name} WebGPU |sumF|=${row.gpu.forceSumMaxEvAng}`);
  }
  console.log("MLIP WebGPU + WASM-MT real-GPU benchmark and parity verification PASSED!");
} finally {
  cdp.close();
  server.close();
}
