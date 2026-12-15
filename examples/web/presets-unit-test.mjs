import assert from "node:assert/strict";
import {chooseMethod, groupMethods, supportsScfDf} from "./methods.mjs";
import {ACCURACY_PRESET_ORDER, ACCURACY_PRESETS, resolveAccuracyPreset} from "./presets.mjs";

// Representative catalog mirroring the compiled web native_method_catalog.hpp.
const fullCatalog = groupMethods([
  {name: "gfn2-xtb", cpu: true, cuda: false, dft: false, forces: true, basis: "", reason: ""},
  {name: "gfn1-xtb", cpu: true, cuda: false, dft: false, forces: true, basis: "", reason: ""},
  {name: "r2scan-3c-rks", cpu: true, cuda: true, dft: true, forces: true, basis: "def2-mtzvpp", reason: ""},
  {name: "r2scan-3c-uks", cpu: true, cuda: true, dft: true, forces: true, basis: "def2-mtzvpp", reason: ""},
  {name: "pbe-d3(bj)-rks", cpu: true, cuda: true, dft: true, forces: true, basis: "", reason: ""},
  {name: "pbe-d3(bj)-uks", cpu: true, cuda: true, dft: true, forces: true, basis: "", reason: ""},
  {name: "pbe-d4(bj-eeq-atm)-rks", cpu: true, cuda: true, dft: true, forces: true, basis: "", reason: ""},
  {name: "pbe-rks", cpu: true, cuda: true, dft: true, forces: true, basis: "", reason: ""},
  {name: "b3lyp-d3(bj)-rks", cpu: true, cuda: true, dft: true, forces: true, basis: "", reason: ""},
  {name: "b3lyp-d3(bj)-uks", cpu: true, cuda: true, dft: true, forces: true, basis: "", reason: ""},
  {name: "b3lyp-rks", cpu: true, cuda: true, dft: true, forces: true, basis: "", reason: ""},
  {name: "wb97m-v-rks", cpu: true, cuda: true, dft: true, forces: true, basis: "", reason: ""},
  {name: "wb97m-v-uks", cpu: true, cuda: true, dft: true, forces: true, basis: "", reason: ""},
  {name: "pbe0-rks", cpu: true, cuda: true, dft: true, forces: true, basis: "", reason: ""},
  {name: "rhf", cpu: true, cuda: true, dft: false, forces: true, basis: "", reason: ""},
]);
const fullBases = [
  "sto-3g", "3-21g", "6-31g", "6-31g*", "6-31g**",
  "def2-svp", "def2-svpd", "def2-tzvp", "def2-tzvpd", "def2-tzvpp",
  "cc-pvdz", "cc-pvtz", "aug-cc-pvdz",
];

// Verify r2SCAN-3c is recognized as RI-J capable while keeping fixed basis.
assert.equal(
  supportsScfDf(fullCatalog.get("r2scan-3c"), chooseMethod(fullCatalog.get("r2scan-3c"), 1)),
  true,
  "r2SCAN-3c should support native RI-J density fitting",
);

assert.deepEqual(ACCURACY_PRESET_ORDER, ["low", "medium", "high", "xhigh", "custom"]);
assert.equal(ACCURACY_PRESETS.low.useXtbPreOpt, false);
assert.equal(ACCURACY_PRESETS.medium.useXtbPreOpt, true);

const water = [8, 1, 1];
const benzene = [6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1];
const ch3br = [6, 1, 1, 1, 35];
const feco5 = [26, 6, 8, 6, 8, 6, 8, 6, 8, 6, 8];
const large35 = Array.from({length: 35}, (_, i) => (i % 3 === 0 ? 6 : 1));

// 1. All 4 presets on H2O and Benzene (H–Ar) map to runnable catalog entries and expected bases/grids/tols.
for (const mol of [water, benzene]) {
  const low = resolveAccuracyPreset({
    presetId: "low", numbers: mol, charge: 0, multiplicity: 1,
    task: "optimize", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
  });
  assert.equal(low.method, "gfn2-xtb");
  assert.equal(low.basis, "");
  assert.equal(low.dfMode, "none");
  assert.equal(low.auxBasis, null);
  assert.equal(low.grid, 1);
  assert.equal(low.optForceTol, 5e-4);
  assert.equal(low.useXtbPreOpt, false);
  assert.equal(low.domainNote, "");
  assert.equal(low.sizeWarning, "");
  assert.ok(chooseMethod(fullCatalog.get(low.method), 1)?.cpu);

  const med = resolveAccuracyPreset({
    presetId: "medium", numbers: mol, charge: 0, multiplicity: 1,
    task: "optimize", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
  });
  assert.equal(med.method, "r2scan-3c");
  assert.equal(med.basis, "def2-mtzvpp");
  assert.equal(med.dfMode, "ri-j");
  assert.equal(med.auxBasis, "def2-universal-jfit");
  assert.equal(med.grid, 1);
  assert.equal(med.optForceTol, 3e-4);
  assert.equal(med.useXtbPreOpt, true);
  assert.equal(med.domainNote, "");
  assert.ok(chooseMethod(fullCatalog.get(med.method), 1)?.cpu);

  const high = resolveAccuracyPreset({
    presetId: "high", numbers: mol, charge: 0, multiplicity: 1,
    task: "optimize", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
  });
  assert.equal(high.method, "b3lyp-d3(bj)");
  assert.equal(high.basis, "def2-tzvp");
  assert.equal(high.dfMode, "ri-jk");
  assert.equal(high.auxBasis, "def2-universal-jkfit");
  assert.equal(high.grid, 2);
  assert.equal(high.optForceTol, 1e-4);
  assert.equal(high.useXtbPreOpt, true);
  assert.equal(high.domainNote, "");
  assert.equal(high.sizeWarning, "");
  assert.ok(chooseMethod(fullCatalog.get(high.method), 1)?.cpu);

  const xhigh = resolveAccuracyPreset({
    presetId: "xhigh", numbers: mol, charge: 0, multiplicity: 1,
    task: "optimize", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
  });
  assert.equal(xhigh.method, "wb97m-v");
  assert.equal(xhigh.basis, "def2-tzvpp");
  assert.equal(xhigh.dfMode, "ri-jk");
  assert.equal(xhigh.auxBasis, "def2-universal-jkfit");
  assert.equal(xhigh.grid, 3);
  assert.equal(xhigh.optForceTol, 5e-5);
  assert.equal(xhigh.useXtbPreOpt, true);
  assert.equal(xhigh.domainNote, "");
  assert.equal(xhigh.sizeWarning, "");
  assert.ok(chooseMethod(fullCatalog.get(xhigh.method), 1)?.cpu);
}

// 2. Z > 18 domain guard on Medium (Fe(CO)5 and CH3Br) falls back cleanly from r2SCAN-3c to PBE-D3(BJ)/def2-SVP + RI-J.
for (const heavyMol of [feco5, ch3br]) {
  const medHeavyZh = resolveAccuracyPreset({
    presetId: "medium", numbers: heavyMol, charge: 0, multiplicity: 1,
    task: "optimize", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "zh",
  });
  assert.equal(medHeavyZh.method, "pbe-d3(bj)");
  assert.equal(medHeavyZh.basis, "def2-svp");
  assert.equal(medHeavyZh.dfMode, "ri-j");
  assert.equal(medHeavyZh.auxBasis, "def2-svp-rifit");
  assert.match(medHeavyZh.domainNote, /Z > 18/);
  assert.match(medHeavyZh.domainNote, /PBE-D3\(BJ\)\/def2-SVP/);

  const medHeavyEn = resolveAccuracyPreset({
    presetId: "medium", numbers: heavyMol, charge: 0, multiplicity: 1,
    task: "optimize", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
  });
  assert.equal(medHeavyEn.method, "pbe-d3(bj)");
  assert.match(medHeavyEn.domainNote, /Z > 18/);
  assert.doesNotMatch(medHeavyEn.domainNote, /[\u4e00-\u9fff]/);
  assert.doesNotMatch(medHeavyEn.summaryText, /[\u4e00-\u9fff]/);
}

// 3. Anion domain guard (charge = -1): selects def2-tzvpd when available, or warns when unavailable.
const highAnionWithDiffuse = resolveAccuracyPreset({
  presetId: "high", numbers: water, charge: -1, multiplicity: 2,
  task: "singlepoint", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
});
assert.equal(highAnionWithDiffuse.basis, "def2-tzvpd");
assert.match(highAnionWithDiffuse.domainNote, /def2-TZVPD/i);

const highAnionNoDiffuse = resolveAccuracyPreset({
  presetId: "high", numbers: water, charge: -1, multiplicity: 2,
  task: "singlepoint", computeBackend: "wasm", catalog: fullCatalog,
  bases: ["sto-3g", "def2-svp", "def2-tzvp"], lang: "en",
});
assert.equal(highAnionNoDiffuse.basis, "def2-tzvp");
assert.match(highAnionNoDiffuse.domainNote, /diffuse|def2-TZVPD/i);

const xhighAnion = resolveAccuracyPreset({
  presetId: "xhigh", numbers: water, charge: -1, multiplicity: 2,
  task: "singlepoint", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
});
assert.equal(xhighAnion.basis, "def2-tzvpp");
assert.match(xhighAnion.domainNote, /diffuse|def2-TZVPD/i);

// 4. Browser size advisory: >25 atoms triggers warning on WASM for High/XHigh, cleared on Remote Native Server.
for (const tier of ["high", "xhigh"]) {
  const wasmBig = resolveAccuracyPreset({
    presetId: tier, numbers: large35, charge: 0, multiplicity: 1,
    task: "optimize", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
  });
  assert.match(wasmBig.sizeWarning, /35 atoms/);
  assert.doesNotMatch(wasmBig.sizeWarning, /[\u4e00-\u9fff]/);

  const remoteBig = resolveAccuracyPreset({
    presetId: tier, numbers: large35, charge: 0, multiplicity: 1,
    task: "optimize", computeBackend: "remote", catalog: fullCatalog, bases: fullBases, lang: "en",
  });
  assert.equal(remoteBig.sizeWarning, "");
}

// 5. Custom preset returns null overrides so manual user controls stay intact.
const custom = resolveAccuracyPreset({
  presetId: "custom", numbers: water, charge: 0, multiplicity: 1,
  catalog: fullCatalog, bases: fullBases, lang: "zh",
});
assert.equal(custom.presetId, "custom");
assert.equal(custom.method, null);
assert.equal(custom.basis, null);
assert.equal(custom.summaryText, "");
assert.equal(custom.domainNote, "");
assert.equal(custom.sizeWarning, "");

console.log("Web accuracy preset tier unit tests passed.");
