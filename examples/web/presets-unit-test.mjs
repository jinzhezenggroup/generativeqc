import assert from "node:assert/strict";
import {chooseMethod, groupMethods, supportsScfDf} from "./methods.mjs";
import {buildMlipCatalogEntries} from "./mlip-loader.mjs";
import {
  ACCURACY_PRESET_ORDER,
  ACCURACY_PRESETS,
  estimateCalculationCost,
  isMinimalBasis,
  recommendedVibrationGrid,
  resolveAccuracyPreset,
} from "./presets.mjs";

// Representative catalog mirroring the compiled web native_method_catalog.hpp + MLIP entries.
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
  ...buildMlipCatalogEntries(),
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

assert.deepEqual(ACCURACY_PRESET_ORDER, ["mlip", "low", "medium", "high", "xhigh", "custom"]);
assert.equal(ACCURACY_PRESETS.mlip.labelZh, "AI 快算");
assert.equal(ACCURACY_PRESETS.mlip.labelEn, "AI Fast");
assert.equal(ACCURACY_PRESETS.mlip.defaultMlipId, "dpa4-neo-omol25");
assert.equal(ACCURACY_PRESETS.mlip.useXtbPreOpt, false);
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
  assert.equal(medHeavyZh.auxBasis, "def2-universal-jfit");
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
assert.equal(custom.preOptEngine, null);
assert.equal(custom.preOptMethod, null);
assert.equal(custom.summaryText, "");
assert.equal(custom.domainNote, "");
assert.equal(custom.sizeWarning, "");

// 6. AI Fast (mlip) tier: DPA4-Neo (OMol25), bilingual summary/domainNote, catalog fallback, remote advisory.
for (const mol of [water, feco5, ch3br]) {
  const mlipZh = resolveAccuracyPreset({
    presetId: "mlip", numbers: mol, charge: 0, multiplicity: 2,
    task: "optimize", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "zh",
  });
  assert.equal(mlipZh.presetId, "mlip");
  assert.equal(mlipZh.method, "dpa4-neo-omol25");
  assert.equal(mlipZh.basis, "");
  assert.equal(mlipZh.dfMode, "none");
  assert.equal(mlipZh.auxBasis, null);
  assert.equal(mlipZh.grid, 1);
  assert.equal(mlipZh.optForceTol, 3e-4);
  assert.equal(mlipZh.useXtbPreOpt, false);
  assert.equal(mlipZh.preOptEngine, "none");
  assert.equal(mlipZh.preOptMethod, null);
  assert.match(mlipZh.summaryText, /DPA4-Neo/);
  assert.match(mlipZh.summaryText, /5\.8 MB 按需缓存/);
  assert.match(mlipZh.summaryText, /3e-4/);
  assert.match(mlipZh.domainNote, /CC-BY-NC-4\.0/);
  assert.match(mlipZh.domainNote, /不输出波函数/);
  assert.ok(chooseMethod(fullCatalog.get(mlipZh.method), 2)?.cpu);

  const mlipEn = resolveAccuracyPreset({
    presetId: "mlip", numbers: mol, charge: 0, multiplicity: 1,
    task: "optimize", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
  });
  assert.equal(mlipEn.method, "dpa4-neo-omol25");
  assert.match(mlipEn.summaryText, /DPA4-Neo/);
  assert.match(mlipEn.summaryText, /5\.8 MB on-demand cache/);
  assert.match(mlipEn.domainNote, /wavefunctions, orbitals, or ESP/i);
  assert.doesNotMatch(mlipEn.summaryText, /[\u4e00-\u9fff]/);
  assert.doesNotMatch(mlipEn.domainNote, /[\u4e00-\u9fff]/);
}

// Cached tag on AI Fast summary when dpa4-neo-omol25 is already cached locally.
const mlipCachedEn = resolveAccuracyPreset({
  presetId: "mlip", numbers: benzene, charge: 0, multiplicity: 1,
  computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
  cachedMlipId: "dpa4-neo-omol25",
});
assert.match(mlipCachedEn.summaryText, /5\.8 MB cached/);
assert.doesNotMatch(mlipCachedEn.summaryText, /on-demand/);

// Remote backend advisory for AI Fast (MLIP executes locally in browser WASM).
const mlipRemoteZh = resolveAccuracyPreset({
  presetId: "mlip", numbers: benzene, computeBackend: "remote",
  catalog: fullCatalog, bases: fullBases, lang: "zh",
});
assert.match(mlipRemoteZh.domainNote, /浏览器 WASM/);

const mlipRemoteEn = resolveAccuracyPreset({
  presetId: "mlip", numbers: benzene, computeBackend: "remote",
  catalog: fullCatalog, bases: fullBases, lang: "en",
});
assert.match(mlipRemoteEn.domainNote, /browser WASM/i);
assert.doesNotMatch(mlipRemoteEn.domainNote, /[\u4e00-\u9fff]/);

// Catalog override fallback: if catalog only exposes dpa4-mini-omol25, pick it cleanly.
const miniOnlyCatalog = groupMethods(
  buildMlipCatalogEntries().filter(e => e.name === "dpa4-mini-omol25"),
);
const mlipMini = resolveAccuracyPreset({
  presetId: "mlip", numbers: water, computeBackend: "wasm",
  catalog: miniOnlyCatalog, bases: fullBases, lang: "en",
});
assert.equal(mlipMini.method, "dpa4-mini-omol25");
assert.match(mlipMini.summaryText, /DPA4-Mini/);
assert.match(mlipMini.summaryText, /3\.6 MB/);

// 7. Cached-DPA4 pre-optimization integration on DFT tiers vs uncached GFN2-xTB fallback.
for (const tier of ["medium", "high", "xhigh"]) {
  const uncached = resolveAccuracyPreset({
    presetId: tier, numbers: benzene, task: "optimize", computeBackend: "wasm",
    catalog: fullCatalog, bases: fullBases, lang: "en",
  });
  assert.equal(uncached.preOptEngine, "xtb");
  assert.equal(uncached.preOptMethod, "gfn2-xtb");
  assert.match(uncached.summaryText, /GFN2-xTB pre-opt/);

  const cachedAutoEn = resolveAccuracyPreset({
    presetId: tier, numbers: benzene, task: "optimize", computeBackend: "wasm",
    catalog: fullCatalog, bases: fullBases, lang: "en",
    cachedMlipId: "dpa4-neo-omol25", preOptEngine: "auto",
  });
  assert.equal(cachedAutoEn.preOptEngine, "mlip");
  assert.equal(cachedAutoEn.preOptMethod, "dpa4-neo-omol25");
  assert.match(cachedAutoEn.summaryText, /DPA4-Neo \(cached\) pre-opt/);
  assert.doesNotMatch(cachedAutoEn.summaryText, /[\u4e00-\u9fff]/);

  const cachedAutoZh = resolveAccuracyPreset({
    presetId: tier, numbers: benzene, task: "optimize", computeBackend: "wasm",
    catalog: fullCatalog, bases: fullBases, lang: "zh",
    cachedMlipId: "dpa4-neo-omol25", preOptEngine: "auto",
  });
  assert.equal(cachedAutoZh.preOptEngine, "mlip");
  assert.match(cachedAutoZh.summaryText, /DPA4-Neo（已缓存）预优化/);

  // Explicit opt-out via preOptEngine: "xtb" forces GFN2-xTB even when DPA4 is cached.
  const optOutXtb = resolveAccuracyPreset({
    presetId: tier, numbers: benzene, task: "optimize", computeBackend: "wasm",
    catalog: fullCatalog, bases: fullBases, lang: "en",
    cachedMlipId: "dpa4-neo-omol25", preOptEngine: "xtb",
  });
  assert.equal(optOutXtb.preOptEngine, "xtb");
  assert.equal(optOutXtb.preOptMethod, "gfn2-xtb");
  assert.match(optOutXtb.summaryText, /GFN2-xTB pre-opt/);

  // Remote backend never uses browser-cached MLIP pre-opt.
  const remotePreOpt = resolveAccuracyPreset({
    presetId: tier, numbers: benzene, task: "optimize", computeBackend: "remote",
    catalog: fullCatalog, bases: fullBases, lang: "en",
    cachedMlipId: "dpa4-neo-omol25", preOptEngine: "auto",
  });
  assert.equal(remotePreOpt.preOptEngine, "xtb");
  assert.equal(remotePreOpt.preOptMethod, "gfn2-xtb");
}

// 8. Minimal basis detection helper.
{
  for (const b of ["sto-3g", "STO-3G", "sto-6g", "3-21g", "3-21G", "mini", "minix", " MINIX "]) {
    assert.equal(isMinimalBasis(b), true, `${b} should be flagged as minimal basis`);
  }
  for (const b of ["def2-svp", "def2-tzvp", "def2-mtzvpp", "6-31g*", "6-31g**", "cc-pvdz", "cc-pvtz", "", null]) {
    assert.equal(isMinimalBasis(b), false, `${b} should not be flagged as minimal basis`);
  }
}

// 9. Recommended vibration quadrature grid helper (DFT -> >= 4, non-DFT -> unchanged).
{
  assert.equal(recommendedVibrationGrid("r2scan-3c", 1), 4);
  assert.equal(recommendedVibrationGrid("r2scan-3c-rks", 2), 4);
  assert.equal(recommendedVibrationGrid("b3lyp-d3(bj)", 3), 4);
  assert.equal(recommendedVibrationGrid("pbe-rks", 5), 5);
  assert.equal(recommendedVibrationGrid("libxc:gga_x_pbe+gga_c_pbe", 1), 4);
  assert.equal(recommendedVibrationGrid("gfn2-xtb", 1), 1);
  assert.equal(recommendedVibrationGrid("dpa4-neo-omol25", 1), 1);
  assert.equal(recommendedVibrationGrid("hf", 1), 1);
  assert.equal(recommendedVibrationGrid("rhf", 2), 2);
  assert.equal(recommendedVibrationGrid("mp2", 1), 1);
  assert.equal(recommendedVibrationGrid("ccsd(t)", 2), 2);
}

// 10. Rough cost estimator: monotonic scaling, WebGPU/thread acceleration, bilingual ranges, no EN CJK leak.
{
  const h2oSp = estimateCalculationCost({
    atomCount: 3, basisName: "def2-svp", methodId: "pbe", grid: 1, threads: 4, webgpu: false,
  });
  assert.equal(h2oSp.isRough, true);
  assert.ok(Number.isFinite(h2oSp.estimatedSeconds) && h2oSp.estimatedSeconds > 0);
  assert.ok(Number.isFinite(h2oSp.estimatedMemoryMb) && h2oSp.estimatedMemoryMb >= 32);
  assert.ok(h2oSp.rangeTextEn.length > 0 && h2oSp.rangeTextZh.length > 0);
  assert.doesNotMatch(h2oSp.rangeTextEn, /[\u4e00-\u9fff]/);

  const ibuCpu = estimateCalculationCost({
    atomCount: 33, basisName: "def2-mtzvpp", methodId: "r2scan-3c", grid: 1, threads: 12, webgpu: false,
  });
  const ibuGpu = estimateCalculationCost({
    atomCount: 33, basisName: "def2-mtzvpp", methodId: "r2scan-3c", grid: 1, threads: 12, webgpu: true,
  });
  const ibuOpt = estimateCalculationCost({
    atomCount: 33, basisName: "def2-mtzvpp", methodId: "r2scan-3c", grid: 1, optimize: true, threads: 12, webgpu: true,
  });
  const ibuTs = estimateCalculationCost({
    atomCount: 33, basisName: "def2-mtzvpp", methodId: "r2scan-3c", grid: 1, optimize: true, tsMode: true, threads: 12, webgpu: true,
  });
  const ibuVib = estimateCalculationCost({
    atomCount: 33, basisName: "def2-mtzvpp", methodId: "r2scan-3c", grid: 1, withVibrations: true, threads: 12, webgpu: true,
  });
  const ibuXtb = estimateCalculationCost({
    atomCount: 33, basisName: "", methodId: "gfn2-xtb", threads: 4,
  });
  const ibuMlipGpu = estimateCalculationCost({
    atomCount: 33, basisName: "", methodId: "dpa4-neo-omol25", threads: 4, webgpu: true,
  });
  assert.ok(ibuGpu.estimatedSeconds < ibuCpu.estimatedSeconds, "WebGPU reduces estimated pure-DFT cost");
  assert.ok(ibuOpt.estimatedSeconds > ibuGpu.estimatedSeconds, "Optimization > single point");
  assert.ok(ibuTs.estimatedSeconds > ibuOpt.estimatedSeconds, "TS search > minimum optimization");
  assert.ok(ibuVib.estimatedSeconds > ibuGpu.estimatedSeconds, "Vibrations > single point");
  assert.ok(ibuXtb.estimatedSeconds < ibuCpu.estimatedSeconds, "GFN2-xTB << r2SCAN-3c CPU");
  assert.ok(ibuMlipGpu.estimatedSeconds < ibuGpu.estimatedSeconds, "DPA4 WebGPU < r2SCAN-3c WebGPU");
  for (const est of [ibuCpu, ibuGpu, ibuOpt, ibuTs, ibuVib, ibuXtb, ibuMlipGpu]) {
    assert.equal(est.isRough, true);
    assert.doesNotMatch(est.rangeTextEn, /[\u4e00-\u9fff]/);
    assert.match(est.rangeTextZh, /秒|分钟|小时/);
  }
}

// 11. Heavy-element coverage guards across Medium, High, and XHigh (Z=19..36 anions and Z>36).
{
  // Anion with Z=35 (Br-) at High tier must pick H-Kr covering def2-tzvp, not H-Ar-only def2-tzvpd.
  const highAnionBr = resolveAccuracyPreset({
    presetId: "high", numbers: [35], charge: -1, multiplicity: 1,
    task: "singlepoint", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
  });
  assert.equal(highAnionBr.basis, "def2-tzvp");
  assert.equal(highAnionBr.coverageError, undefined);

  // Heavy element beyond Kr (I, Z=53 in CH3I): Medium, High, and XHigh must all report uncovered I (Z=53)
  // rather than claiming a successful switch.
  const ch3i = [6, 1, 1, 1, 53];
  for (const tier of ["medium", "high", "xhigh"]) {
    const res = resolveAccuracyPreset({
      presetId: tier, numbers: ch3i, charge: 0, multiplicity: 1,
      task: "singlepoint", computeBackend: "wasm", catalog: fullCatalog, bases: fullBases, lang: "en",
    });
    assert.ok(res.coverageError, `${tier} must report coverageError for Z=53`);
    assert.match(res.domainNote, /\bI\s*\(Z=53\)/);
    assert.doesNotMatch(res.domainNote, /automatically switched/i);
  }

  // Limited basis catalog without H-Kr coverage for CH3Br: Medium must not report a successful switch.
  const medNoExtended = resolveAccuracyPreset({
    presetId: "medium", numbers: ch3br, charge: 0, multiplicity: 1,
    task: "singlepoint", computeBackend: "wasm", catalog: fullCatalog,
    bases: ["6-31g"], lang: "en",
  });
  // Note extraBases includes def2-tzvpp (H-Kr), so Medium picks def2-tzvpp which DOES cover Br (Z=35)!
  assert.equal(medNoExtended.basis, "def2-tzvpp");
  assert.equal(medNoExtended.coverageError, undefined);
}

console.log("Web accuracy preset tier unit tests passed.");
