import assert from "node:assert/strict";
import {existsSync} from "node:fs";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {execute, sampleOrbital} from "./engine.mjs";

const site = process.argv[2] ?? "build-web/examples/web/site";
const glueName = existsSync(resolve(site, "generativeqc_web.mjs")) ? "generativeqc_web.mjs" : "generativeqc_web_mt.mjs";
const {default: createModule} = await import(pathToFileURL(resolve(site, glueName)));
const wasm = await createModule();
const hydrogen = {numbers: [1, 1], coordinates: [0, 0, 0, .74, 0, 0],
  method: "rhf", basis: "sto-3g", charge: 0, multiplicity: 1};
const equilibriumHydrogen = {...hydrogen, coordinates: [0, 0, 0, .71222985, 0, 0]};
const water = {...hydrogen, numbers: [8, 1, 1],
  coordinates: [0, .1173, 0, -.7572, -.4692, 0, .7572, -.4692, 0]};
const simple = execute(wasm, hydrogen);
assert.equal(simple.vibrations, undefined);
assert.equal(simple.forces, null);
const invalid = execute(wasm, {...hydrogen, vibrationTemperature: 0});
assert.match(invalid.vibrationError, /greater than 0 K/);
assert.equal(invalid.energy, simple.energy);

/** Same-geometry analytic RHF/STO-3G Hessians from PySCF 2.14.0 using CIAAW masses. */
function checkModes(job, frequencies, rigidCount, masses) {
  const result = execute(wasm, {...job, vibrationTemperature: 450});
  assert.ok(!result.vibrationError, result.vibrationError);
  const {modes, asymmetry} = result.vibrations;
  assert.equal(result.vibrations.rigidCount, rigidCount);
  assert.ok(asymmetry < 1e-4);
  assert.equal(modes.length, frequencies.length);
  for (const [index, mode] of modes.entries()) {
    assert.ok(Math.abs(mode.frequencyCm1 - frequencies[index]) < .25,
      `mode ${index}: ${mode.frequencyCm1} vs ${frequencies[index]} cm⁻¹`);
    assert.ok(Math.abs(mode.displacements.reduce((total, displacement, axis) =>
      total + displacement ** 2 * masses[Math.floor(axis / 3)], 0) - 1) < 1e-9);
  }
  return result.vibrations;
}

const displaced = checkModes(hydrogen, [5039.894460], 5, [1.008, 1.008]);
assert.equal(displaced.thermo, null, "positive curvature at a displaced geometry is not thermochemistry");
assert.equal(displaced.stationary, false);
assert.equal(displaced.forceToleranceEhBohr, 3e-4);
assert.ok(Math.abs(displaced.maxForceEhBohr - .027679600707) < 1e-7);
assert.ok(sampleOrbital(wasm, hydrogen, 0, 0, {origin: [-.1, -.1, -.1], step: .2, sizes: [2, 2, 2]}).maximum > 0,
  "the last canonical orbitals still belong to the undisplaced geometry");
const waterVib = checkModes(water, [2043.106125, 4488.053154, 4790.295162], 6, [15.999, 1.008, 1.008]);
assert.equal(waterVib.hasIrIntensities, true, "RHF water must produce real IR absorption intensities");
assert.ok(waterVib.modes.every(m => Number.isFinite(m.irIntensityKmMol) && m.irIntensityKmMol > 1.0),
  `expected positive IR intensities for H2O modes, got ${waterVib.modes.map(m => m.irIntensityKmMol)}`);
const equilibrium = checkModes(equilibriumHydrogen, [5480.768238], 5, [1.008, 1.008]);
assert.equal(equilibrium.hasIrIntensities, true);
assert.ok(equilibrium.modes[0].irIntensityKmMol < 1e-6,
  `homonuclear H2 must be IR-inactive, got ${equilibrium.modes[0].irIntensityKmMol} km/mol`);
assert.equal(equilibrium.stationary, true, "a stationary single point also qualifies");
assert.ok(equilibrium.maxForceEhBohr < 1e-7);
const warm = equilibrium.thermo;
const cold = execute(wasm, {...equilibriumHydrogen, vibrationTemperature: 100}).vibrations.thermo;
assert.equal(cold.zpeKJMol, warm.zpeKJMol);
assert.ok(warm.internalKJMol > cold.internalKJMol && warm.entropyJMolK > cold.entropyJMolK);
assert.ok(Number.isFinite(warm.enthalpyCorrectionKJMol) && Number.isFinite(warm.gibbsCorrectionKJMol));
assert.ok(warm.enthalpyCorrectionKJMol > warm.internalKJMol);
assert.ok(warm.totalEntropyJMolK > warm.entropyJMolK);
assert.ok(warm.gibbsCorrectionKJMol < warm.enthalpyCorrectionKJMol);
// Reusing precomputed central forces after optimization produces the same equilibrium mode.
const optH2 = execute(wasm, {...hydrogen, optimize: true, vibrationTemperature: 450});
assert.equal(optH2.vibrations.stationary, true);
assert.ok(Math.abs(optH2.vibrations.maxForceEhBohr - optH2.residual) < 1e-12);
assert.equal(optH2.vibrations.modes.length, 1);
assert.ok(Math.abs(optH2.vibrations.modes[0].frequencyCm1 - 5480.768238) < 5.0);
assert.equal(checkModes({...hydrogen, coordinates: [0, 0, 0, 2.2, 0, 0]}, [-1593.419032], 5, [1.008, 1.008]).thermo, null);
assert.equal(checkModes({...hydrogen, numbers: [2], coordinates: [0, 0, 0]}, [], 3, [4.0026]).thermo.zpeKJMol, 0);
const pbe = execute(wasm, {...water, method: "pbe-rks", grid: 3, vibrationTemperature: 298.15});
assert.ok(!pbe.vibrationError, pbe.vibrationError);
assert.equal(pbe.vibrations.modes.length, 3);
assert.equal(pbe.vibrations.hasIrIntensities, true, "PBE water must produce IR intensities");
assert.ok(pbe.vibrations.modes.every(m => Number.isFinite(m.irIntensityKmMol) && m.irIntensityKmMol > 0.5));
console.log(`WASM vibrational frequencies, rigid modes, thermochemistry and orbital ownership passed (${wasm._gqc_web_thread_count?.() ?? 1}T)`);

if (process.env.GQC_WEB_URL) {
  const {chromium} = await import(process.env.PLAYWRIGHT_MODULE
    ? pathToFileURL(process.env.PLAYWRIGHT_MODULE) : "playwright");
  const browser = await chromium.launch({executablePath: process.env.CHROMIUM_PATH, args: ["--disable-gpu"]});
  try {
    const page = await browser.newPage();
    await page.goto(process.env.GQC_WEB_URL);
    await page.waitForSelector('#engine[data-state="ready"]', {timeout: 90_000});
    const checkbox = page.locator("#with-vibrations"), temp = page.locator("#vibration-temperature");
    assert.equal(await checkbox.isChecked(), false);
    assert.equal(await temp.isDisabled(), true);
    await page.locator("#method").selectOption("hf");
    if (await page.locator('[data-input-tab="xyz"]').count()) {
      await page.locator('[data-input-tab="xyz"]').click();
    }
    await page.locator("#xyz").fill("H 0 0 0\nH 1.1 0 0");
    await checkbox.check();
    assert.equal(await temp.inputValue(), "298.15");
    await temp.fill("0");
    await page.locator("#optimize").click();
    assert.match(await page.locator("#job-status").textContent(), /大于 0 K/);
    await temp.fill("450");
    await page.locator("#run").click();
    await page.waitForFunction(() => document.querySelector("#job-status").textContent.includes("已收敛"));
    if (await page.locator('[data-result-tab="vibrations"]').count()) {
      await page.locator('[data-result-tab="vibrations"]').click();
    }
    assert.equal(await page.locator("#vibration-mode option").count(), 1);
    assert.match(await page.locator("#vibration-status").textContent(), /投影曲率/);
    assert.equal(await page.locator("#vibration-thermo").isHidden(), true);
    assert.match(await page.locator("#job-log").textContent(), /Projected curvature[\s\S]*thermochemistry withheld/);
    await page.locator("#optimize").click();
    await page.waitForFunction(() => document.querySelector("#job-status").textContent.includes("已收敛"));
    if (await page.locator('[data-result-tab="vibrations"]').count()) {
      await page.locator('[data-result-tab="vibrations"]').click();
    }
    const spectrum = page.locator("#vibration-mode option");
    assert.equal(await spectrum.count(), 1);
    assert.match(await spectrum.first().textContent(), /cm⁻¹/);
    assert.match(await page.locator("#vibration-status").textContent(), /450 K/);
    assert.match(await page.locator("#vibration-thermo").textContent(), /ZPE/);
    assert.match(await page.locator("#job-log").textContent(), /Harmonic vibrations[\s\S]*450 K/);
    const equilibrium = await page.locator("#xyz").inputValue();
    const equilibriumImage = await page.locator("#molecule").evaluate(canvas => canvas.toDataURL());
    const player = page.locator("#play-vibration");
    await player.click();
    await page.waitForFunction(image => document.querySelector("#molecule").toDataURL() !== image, equilibriumImage);
    assert.match(await page.locator("#view-tag").textContent(), /振动模式/);
    await player.click();
    assert.equal(await player.getAttribute("aria-pressed"), "false");
    assert.equal(await page.locator("#view-tag").textContent(), "BALL & STICK");
    assert.equal(await page.locator("#xyz").inputValue(), equilibrium);
    assert.equal(await page.locator("#molecule").evaluate(canvas => canvas.toDataURL()), equilibriumImage);
    console.log("Browser vibration controls, animation, and return to optimized geometry passed");
  } finally { await browser.close(); }
}
if ((wasm._gqc_web_thread_count?.() ?? 1) > 1) process.exit(0);
