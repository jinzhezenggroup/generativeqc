import assert from "node:assert/strict";
import {existsSync} from "node:fs";
import {mkdtemp, readFile, rm} from "node:fs/promises";
import {tmpdir} from "node:os";
import {join, resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {execute} from "./engine.mjs";
import {packBasis, parseBasis} from "./basis.mjs";
import {parseXYZ} from "./molecule.mjs";

// The default separated waters exercise Schwarz screening and the sparse
// cache budget. The compact and benzene endpoints stress J/K and XC.
const [directory = "build-web/examples/web/site", variant = "sparse"] = process.argv.slice(2);
assert.ok(["sparse", "compact", "benzene"].includes(variant), "expected sparse, compact, or benzene benchmark");
const compact = variant === "compact";
const benzene = variant === "benzene";
const site = resolve(directory);
const water = [["O", 0, .1173], ["H", -.7572, -.4692], ["H", .7572, -.4692]];
// Planar naphthalene, in Å. Keep the coordinates and atom order fixed for
// the independent PySCF comparison, rather than embedding SMILES at runtime.
const xyz = benzene ? Array.from({length: 6}, (_, index) => {
  const angle = index * Math.PI / 3;
  return [[1.397, "C"], [2.479, "H"]].map(([radius, element]) =>
    `${element} ${radius * Math.cos(angle)} ${radius * Math.sin(angle)} 0`).join("\n");
}).join("\n") : compact ? `
C -1.212435565298214 1.4 0
H -1.212435565298214 2.48 0
C 0 0.7000000000000001 0
C 2.220446049250313e-16 -0.7000000000000006 0
C -1.2124355652982137 -1.4 0
H -1.2124355652982137 -2.48 0
C -2.4248711305964274 -0.7000000000000006 0
H -3.3601785666836212 -1.240000000000001 0
C -2.424871130596428 0.7000000000000001 0
H -3.3601785666836212 1.2400000000000002 0
C 1.212435565298214 1.4 0
H 1.212435565298214 2.48 0
C 2.424871130596428 0.7000000000000001 0
H 3.3601785666836212 1.2400000000000002 0
C 2.4248711305964283 -0.6999999999999996 0
H 3.360178566683622 -1.2399999999999995 0
C 1.2124355652982142 -1.4 0
H 1.2124355652982142 -2.48 0` : Array.from({length: 6}, (_, fragment) => water.map(([symbol, x, y]) =>
  `${symbol} ${x + 27 * (fragment % 3)} ${y + 26 * Math.floor(fragment / 3)} 0`)).flat().join("\n");
const molecule = parseXYZ(xyz);
const basis = compact ? "6-31G(d)" : "6-31G(d,p)";
const asset = compact ? "6-31g-d" : "6-31g-dp";
const template = parseBasis(await readFile(resolve(site, `basis-data/${asset}.json`), "utf8"));
const basisData = packBasis(template, molecule.numbers).data;
const job = {...molecule, basis, basisData, method: benzene ? "pbe0-rks" : "b3lyp-rks", grid: 3,
  charge: 0, multiplicity: 1, withForces: false};

/** Run the real Worker on a secure origin, with or without OPFS. */
async function runInBrowser(url, useScratch) {
  const {chromium} = await import(process.env.PLAYWRIGHT_MODULE
    ? pathToFileURL(process.env.PLAYWRIGHT_MODULE) : "playwright");
  // A private BrowserContext can keep OPFS in memory; use a disposable normal profile.
  const profile = await mkdtemp(join(process.env.GQC_WEB_PROFILE_ROOT ?? tmpdir(), "gqc-opfs-"));
  let browser;
  try {
    browser = await chromium.launchPersistentContext(profile, {executablePath: process.env.CHROMIUM_PATH,
      args: ["--disable-gpu"]});
    const page = browser.pages()[0];
    page.on("console", message => {
      if (message.text().startsWith('{"schema":"generativeqc.df_progress"')) console.error(message.text());
    });
    // Use an empty document on the same origin; leave only the test Worker running.
    const probe = new URL("./opfs-probe.html", url);
    await page.route(probe.href, route => route.fulfill({contentType: "text/html", body: "<!doctype html>"}));
    await page.goto(probe.href);
    return await page.evaluate(({job, basisData, useScratch}) => new Promise((resolve, reject) => {
      const worker = new Worker("./worker.mjs", {type: "module"});
      worker.onerror = event => reject(new Error(event.message));
      worker.onmessage = ({data}) => {
        if (data.type === "ready") {
          worker.postMessage({id: 1, job: {...job, basisData: new Float64Array(basisData), integralScratch: useScratch}});
        } else if (data.type === "error" || data.type === "startup-error") {
          reject(new Error(data.message));
        } else if (data.type === "result") {
          resolve(data.result);
        }
      };
    }), {job: {...job, basisData: undefined}, basisData: Array.from(basisData), useScratch});
  } finally {
    await browser?.close();
    await rm(profile, {recursive: true, force: true});
  }
}

const browserUrl = process.env.GQC_WEB_URL;
const useScratch = process.env.GQC_WEB_ERI_SCRATCH !== "off";
let wasm;
if (!browserUrl) {
  const glueName = existsSync(resolve(site, "generativeqc_web.mjs")) ? "generativeqc_web.mjs" : "generativeqc_web_mt.mjs";
  const {default: load} = await import(pathToFileURL(resolve(site, glueName)));
  wasm = await load();
}
const start = performance.now();
const result = browserUrl ? await runInBrowser(browserUrl, useScratch) : execute(wasm, job);
console.log(JSON.stringify({variant, energy: result.energy, iterations: result.iterations,
  fockBuilds: result.diagnostics.ks.fockBuilds,
  aos: result.orbitals.channels[0].energies.length,
  seconds: browserUrl ? result.wasmSeconds : (performance.now() - start) / 1000,
  heapMiB: wasm && wasm.HEAPU8.length / 2**20,
  integralScratch: result.diagnostics.integralScratch}));
assert.equal(result.orbitals.channels[0].energies.length, benzene ? 120 : compact ? 166 : 150);
// Independent PySCF 2.14.0 at the same method, Cartesian basis and grid level 3.
const reference = benzene ? -231.97316675052133 : compact ? -385.88757391747447 : -458.51777216886796;
assert.ok(Math.abs(result.energy - reference) < (benzene || compact ? 1e-6 : 1e-4));
if (benzene) assert.ok(Number.isFinite(result.residual) && result.residual < 1e-8);
// The live blocks are sparse enough that we must not reserve the full cache
// budget, even though the corresponding packed tensor needs about 489 MiB.
if (variant === "sparse" && wasm) assert.ok(wasm.HEAPU8.length <= 128 * 2**20);
if (compact && browserUrl) {
  if (useScratch) {
    assert.ok(result.diagnostics.integralScratch?.writtenBytes > 0);
    assert.ok(result.diagnostics.integralScratch.readBytes > result.diagnostics.integralScratch.writtenBytes);
    assert.equal(result.diagnostics.integralScratch.failures, 0);
  } else {
    assert.equal(result.diagnostics.integralScratch, undefined);
  }
}
if ((wasm?._gqc_web_thread_count?.() ?? 1) > 1) process.exit(0);
