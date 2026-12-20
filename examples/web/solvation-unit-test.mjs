import assert from "node:assert/strict";
import {existsSync} from "node:fs";
import {readFile} from "node:fs/promises";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {
  SOLVENTS,
  CUSTOM_SOLVENT_ID,
  HARTREE_TO_KCAL_MOL,
  resolveSolventConfig,
  formatSolventLabel,
  formatSolvationModel,
} from "./solvation.mjs";
import {makeJobLog} from "./job-log.mjs";
import {execute, runCdft, runRaman} from "./engine.mjs";
import {parseXYZ} from "./molecule.mjs";

const BOHR_PER_ANGSTROM = 1.0 / 0.529177210903;
const CJK_RE = /[\u3400-\u9fff\uf900-\ufaff]/;

// 1. Pure JS catalog, validation, localization, and log formatting tests.
assert.equal(SOLVENTS.length, 15, "Expected 15 built-in presets (Gas Phase + 14 chemical solvents)");
assert.deepEqual(resolveSolventConfig("none"), {active: false, id: "none", dielectric: 1.0});
assert.deepEqual(resolveSolventConfig("gas"), {active: false, id: "none", dielectric: 1.0});
assert.deepEqual(resolveSolventConfig(""), {active: false, id: "none", dielectric: 1.0});
assert.deepEqual(resolveSolventConfig("water"), {active: true, id: "water", dielectric: 78.3553});
assert.deepEqual(resolveSolventConfig("dmso"), {active: true, id: "dmso", dielectric: 46.826});
assert.deepEqual(resolveSolventConfig("hexane"), {active: true, id: "hexane", dielectric: 1.8819});
assert.deepEqual(resolveSolventConfig(CUSTOM_SOLVENT_ID, "12.5"), {
  active: true,
  id: CUSTOM_SOLVENT_ID,
  dielectric: 12.5,
});

for (const badEps of ["1", "0.9", "0", "-5", "abc", "", "Infinity", "1e9"]) {
  assert.throws(() => resolveSolventConfig(CUSTOM_SOLVENT_ID, badEps), /dielectric/i);
}
assert.throws(() => resolveSolventConfig("nonexistent-solvent"), /Unsupported solvent/);

for (const entry of SOLVENTS) {
  const enLabel = formatSolventLabel(entry.id, entry.dielectric, "en");
  const zhLabel = formatSolventLabel(entry.id, entry.dielectric, "zh");
  assert.ok(!CJK_RE.test(enLabel), `Leaked CJK in EN solvent label: ${enLabel}`);
  assert.ok(zhLabel.length > 0 && enLabel.length > 0);
}
for (const model of ["cpcm-scf", "cpcm-xtb", "cpcm-hf-ref"]) {
  const enModel = formatSolvationModel(model, "en");
  assert.ok(!CJK_RE.test(enModel), `Leaked CJK in EN solvation model label: ${enModel}`);
}

const sampleLog = makeJobLog(
  {
    numbers: [8, 1, 1],
    coordinates: [0, 0.1173, 0, -0.7572, -0.4692, 0, 0.7572, -0.4692, 0],
    method: "pbe",
    basis: "def2-svp",
    charge: 0,
    multiplicity: 1,
    solvation: {active: true, id: "water", dielectric: 78.3553},
  },
  {
    state: "Converged",
    duration: 0.42,
    result: {
      energy: -76.345,
      iterations: 10,
      residual: 1e-8,
      optimized: false,
      wasmSeconds: 0.4,
      diagnostics: {electronicIterations: 10},
      solvation: {
        solvent: "water",
        model: "cpcm-scf",
        dielectric: 78.3553,
        energyHartree: -0.0105,
        energyKcalMol: -6.5888,
        areaAng2: 48.67,
        volumeAng3: 30.62,
        surfaceCharge: 0.0001,
        tesseraCount: 188,
      },
    },
  },
);
assert.match(sampleLog, /Implicit solvation \(C-PCM\): water/);
assert.match(sampleLog, /dG_solv: -6\.5888 kcal\/mol/);

// Regression: runRaman and exact 3-state runCdft scope parent C-PCM solvation and always reset to gas phase.
{
  const makeMockEngineModule = ({failRaman = false, failCdft = false} = {}) => {
    const mem = new ArrayBuffer(65536);
    const HEAPU8 = new Uint8Array(mem);
    const HEAP32 = new Int32Array(mem);
    const HEAPF64 = new Float64Array(mem);
    let cursor = 64;
    const solvCalls = [];
    const readStr = ptr => {
      if (!ptr) return "";
      let end = ptr;
      while (HEAPU8[end] !== 0) end++;
      return new TextDecoder().decode(HEAPU8.subarray(ptr, end));
    };
    return {
      solvCalls,
      HEAPU8,
      HEAP32,
      HEAPF64,
      UTF8ToString: ptr => ptr,
      _malloc(size) {
        const p = (cursor + 7) & ~7;
        cursor = p + Math.max(8, size);
        return p;
      },
      _free() {},
      _gqc_web_set_solvation(eps, namePtr) {
        solvCalls.push({eps, name: readStr(namePtr)});
      },
      _gqc_web_run_raman() { return failRaman ? 1 : 0; },
      _gqc_web_cdft() { return failCdft ? 1 : 0; },
      _gqc_web_last_error: () => "mock failure",
      _gqc_web_last_diagnostics: () => "{\"modes\":[],\"ok\":true}",
    };
  };

  const solvJob = {
    numbers: [1, 1],
    coordinates: [0, 0, 0, 0, 0, 0.74],
    charge: 0,
    multiplicity: 1,
    method: "pbe-rks",
    basis: "sto-3g",
    grid: 2,
    solvation: resolveSolventConfig("water"),
  };
  const modes = [{frequencyCm1: 4200, displacements: [0, 0, -0.7, 0, 0, 0.7]}];

  const modRamanOk = makeMockEngineModule();
  runRaman(modRamanOk, solvJob, modes);
  assert.deepEqual(modRamanOk.solvCalls, [{eps: 78.3553, name: "water"}, {eps: 1.0, name: ""}]);

  const modRamanFail = makeMockEngineModule({failRaman: true});
  assert.throws(() => runRaman(modRamanFail, solvJob, modes), /mock failure/);
  assert.deepEqual(modRamanFail.solvCalls, [{eps: 78.3553, name: "water"}, {eps: 1.0, name: ""}]);

  const modCdftOk = makeMockEngineModule();
  runCdft(modCdftOk, true, solvJob, -1.1);
  assert.deepEqual(modCdftOk.solvCalls, [{eps: 78.3553, name: "water"}, {eps: 1.0, name: ""}]);

  const modCdftFail = makeMockEngineModule({failCdft: true});
  assert.throws(() => runCdft(modCdftFail, true, solvJob, -1.1), /mock failure/);
  assert.deepEqual(modCdftFail.solvCalls, [{eps: 78.3553, name: "water"}, {eps: 1.0, name: ""}]);
}

console.log("Solvation JS unit tests passed (15 presets, validation, localization, job log).");

// 2. Live WASM C-PCM scientific oracle tests when a built site directory is passed.
const siteArg = process.argv[2];
if (!siteArg) {
  process.exit(0);
}

const site = resolve(siteArg);
const glueName = existsSync(resolve(site, "generativeqc_web.mjs"))
  ? "generativeqc_web.mjs"
  : "generativeqc_web_mt.mjs";
const {default: load} = await import(pathToFileURL(resolve(site, glueName)));
const wasm = await load();
assert.equal(typeof wasm._gqc_web_set_solvation, "function", "WASM must export _gqc_web_set_solvation");

const waterSolvent = resolveSolventConfig("water");
const thfSolvent = resolveSolventConfig("thf");
const hexaneSolvent = resolveSolventConfig("hexane");

// Oracle 1: Born spherical ion analytical oracle (F-, Cl-, Li+ in water).
const bornIons = [
  {name: "F-", z: 9, charge: -1, vdwAng: 1.47},
  {name: "Cl-", z: 17, charge: -1, vdwAng: 1.75},
  {name: "Li+", z: 3, charge: 1, vdwAng: 1.82},
];
const fWater = (waterSolvent.dielectric - 1.0) / waterSolvent.dielectric;
for (const ion of bornIons) {
  const rCavBohr = 1.2 * ion.vdwAng * BOHR_PER_ANGSTROM;
  const gBornHa = -0.5 * ion.charge * ion.charge * fWater / rCavBohr;
  const qSurfExact = -fWater * ion.charge;
  const resXtb = execute(wasm, {
    numbers: [ion.z],
    coordinates: [0, 0, 0],
    charge: ion.charge,
    multiplicity: 1,
    method: "gfn2-xtb",
    basis: "",
    withForces: false,
    optimize: false,
    solvation: waterSolvent,
  });
  assert.ok(resXtb.solvation, `${ion.name} xTB must return solvation summary`);
  const relErrE = Math.abs(resXtb.solvation.energyHartree - gBornHa) / Math.abs(gBornHa);
  const relErrQ = Math.abs(resXtb.solvation.surfaceCharge - qSurfExact) / Math.abs(qSurfExact);
  console.log(
    `[Born xTB ${ion.name}] dG=${resXtb.solvation.energyKcalMol.toFixed(2)} kcal/mol ` +
    `(Born=${(gBornHa * HARTREE_TO_KCAL_MOL).toFixed(2)}, relErr=${(relErrE * 100).toFixed(4)}%) ` +
    `Q_surf=${resXtb.solvation.surfaceCharge.toFixed(5)} (exact=${qSurfExact.toFixed(5)}, relErr=${(relErrQ * 100).toFixed(4)}%)`,
  );
  assert.ok(relErrE < 0.005, `${ion.name} xTB Born energy error ${(relErrE * 100).toFixed(3)}% >= 0.5%`);
  assert.ok(relErrQ < 0.005, `${ion.name} xTB Gauss's law error ${(relErrQ * 100).toFixed(3)}% >= 0.5%`);
}

// Also verify ab initio SCF Born ion oracle (Li+ with compact 1s2 core in RHF/def2-svp).
{
  const rCavLi = 1.2 * 1.82 * BOHR_PER_ANGSTROM;
  const gBornLi = -0.5 * fWater / rCavLi;
  const qSurfExactLi = -fWater;
  const resLi = execute(wasm, {
    numbers: [3],
    coordinates: [0, 0, 0],
    charge: 1,
    multiplicity: 1,
    method: "rhf",
    basis: "def2-svp",
    withForces: false,
    optimize: false,
    solvation: waterSolvent,
  });
  const relErrE = Math.abs(resLi.solvation.energyHartree - gBornLi) / Math.abs(gBornLi);
  const relErrQ = Math.abs(resLi.solvation.surfaceCharge - qSurfExactLi) / Math.abs(qSurfExactLi);
  console.log(
    `[Born RHF/def2-svp Li+] dG=${resLi.solvation.energyKcalMol.toFixed(2)} kcal/mol ` +
    `(Born=${(gBornLi * HARTREE_TO_KCAL_MOL).toFixed(2)}, relErr=${(relErrE * 100).toFixed(4)}%) ` +
    `Q_surf=${resLi.solvation.surfaceCharge.toFixed(5)} (exact=${qSurfExactLi.toFixed(5)}, relErr=${(relErrQ * 100).toFixed(4)}%)`,
  );
  assert.ok(relErrE < 0.01, `Li+ RHF/def2-svp Born energy error ${(relErrE * 100).toFixed(3)}% >= 1%`);
  assert.ok(relErrQ < 0.01, `Li+ RHF/def2-svp Gauss's law error ${(relErrQ * 100).toFixed(3)}% >= 1%`);
}

// Oracle 2: Neutral polar molecules (H2O & HCN) in Water vs Gas Phase + dielectric=1 exactness.
const waterGeom = parseXYZ("3\nWater\nO 0 0.1173 0\nH -0.7572 -0.4692 0\nH 0.7572 -0.4692 0");
const hcnGeom = parseXYZ("3\nHCN\nH 0 0 -1.066\nC 0 0 0\nN 0 0 1.153");

for (const method of ["rhf", "pbe-rks"]) {
  const gas = execute(wasm, {
    ...waterGeom,
    charge: 0,
    multiplicity: 1,
    method,
    basis: "def2-svp",
    grid: 3,
    withForces: false,
    optimize: false,
  });
  const gasExplicit = execute(wasm, {
    ...waterGeom,
    charge: 0,
    multiplicity: 1,
    method,
    basis: "def2-svp",
    grid: 3,
    withForces: false,
    optimize: false,
    solvation: {active: false, id: "none", dielectric: 1.0},
  });
  assert.ok(Math.abs(gas.energy - gasExplicit.energy) < 1e-12, `${method} eps=1 must match gas phase to <1e-12 Ha`);
  assert.equal(gasExplicit.solvation, undefined);

  const sol = execute(wasm, {
    ...waterGeom,
    charge: 0,
    multiplicity: 1,
    method,
    basis: "def2-svp",
    grid: 3,
    withForces: false,
    optimize: false,
    solvation: waterSolvent,
  });
  const dGTotalKcal = (sol.energy - gas.energy) * HARTREE_TO_KCAL_MOL;
  console.log(
    `[H2O ${method.toUpperCase()}/def2-svp Water] dG_total=${dGTotalKcal.toFixed(3)} kcal/mol ` +
    `dG_pol=${sol.solvation.energyKcalMol.toFixed(3)} kcal/mol ` +
    `dipole: ${gas.properties.dipoleNormDebye.toFixed(4)} -> ${sol.properties.dipoleNormDebye.toFixed(4)} D ` +
    `area=${sol.solvation.areaAng2.toFixed(2)} A^2 vol=${sol.solvation.volumeAng3.toFixed(2)} A^3 Q_surf=${sol.solvation.surfaceCharge.toFixed(5)}`,
  );
  assert.ok(dGTotalKcal < -3.0 && dGTotalKcal > -12.0, `H2O ${method} dG_total=${dGTotalKcal} out of physical range`);
  assert.ok(sol.solvation.energyKcalMol < dGTotalKcal, "Electronic distortion energy E_vac[D_solv]-E_vac[D_gas] must be >= 0");
  assert.ok(
    sol.properties.dipoleNormDebye > gas.properties.dipoleNormDebye + 0.05,
    `Reaction field must increase H2O dipole (${gas.properties.dipoleNormDebye} -> ${sol.properties.dipoleNormDebye})`,
  );
  assert.ok(Math.abs(sol.solvation.surfaceCharge) < 0.03, `Neutral H2O Q_surf=${sol.solvation.surfaceCharge} too large`);
}

// Solvent polarity monotonicity: Water > THF > Hexane > 0.
{
  const eGas = execute(wasm, {
    ...waterGeom, charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 3, withForces: false, optimize: false,
  }).energy;
  const eHex = execute(wasm, {
    ...waterGeom, charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 3, withForces: false, optimize: false, solvation: hexaneSolvent,
  }).energy;
  const eThf = execute(wasm, {
    ...waterGeom, charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 3, withForces: false, optimize: false, solvation: thfSolvent,
  }).energy;
  const eWat = execute(wasm, {
    ...waterGeom, charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 3, withForces: false, optimize: false, solvation: waterSolvent,
  }).energy;
  assert.ok(eWat < eThf && eThf < eHex && eHex < eGas, "Solvation stabilization must increase monotonically with dielectric");
  console.log(
    `[H2O PBE polarity trend] Hexane=${((eHex - eGas) * HARTREE_TO_KCAL_MOL).toFixed(2)}, ` +
    `THF=${((eThf - eGas) * HARTREE_TO_KCAL_MOL).toFixed(2)}, Water=${((eWat - eGas) * HARTREE_TO_KCAL_MOL).toFixed(2)} kcal/mol`,
  );
}

// HCN neutral polar molecule oracle (PBE/def2-svp).
{
  const gasHcn = execute(wasm, {
    ...hcnGeom, charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 3, withForces: false, optimize: false,
  });
  const solHcn = execute(wasm, {
    ...hcnGeom, charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 3, withForces: false, optimize: false, solvation: waterSolvent,
  });
  const dGHcn = (solHcn.energy - gasHcn.energy) * HARTREE_TO_KCAL_MOL;
  console.log(
    `[HCN PBE/def2-svp Water] dG_total=${dGHcn.toFixed(3)} kcal/mol ` +
    `dipole: ${gasHcn.properties.dipoleNormDebye.toFixed(4)} -> ${solHcn.properties.dipoleNormDebye.toFixed(4)} D`,
  );
  assert.ok(dGHcn < -2.0 && dGHcn > -15.0);
  assert.ok(solHcn.properties.dipoleNormDebye > gasHcn.properties.dipoleNormDebye + 0.1);
}

// Oracle 3: Analytic C-PCM force vs central finite difference (< 1e-5 Ha/Bohr).
function checkAnalyticForcesVsFd(label, jobTemplate, tol = 1e-5) {
  const base = execute(wasm, {...jobTemplate, withForces: true, optimize: false});
  assert.ok(Array.isArray(base.forces) && base.forces.length === jobTemplate.coordinates.length);
  const hBohr = 2e-4;
  const hAng = hBohr * 0.529177210903;
  let maxErr = 0;
  for (let idx = 0; idx < jobTemplate.coordinates.length; ++idx) {
    const plus = jobTemplate.coordinates.slice();
    const minus = jobTemplate.coordinates.slice();
    plus[idx] += hAng;
    minus[idx] -= hAng;
    const ePlus = execute(wasm, {...jobTemplate, coordinates: plus, withForces: false, optimize: false}).energy;
    const eMinus = execute(wasm, {...jobTemplate, coordinates: minus, withForces: false, optimize: false}).energy;
    const fdForce = -(ePlus - eMinus) / (2 * hBohr);
    const err = Math.abs(base.forces[idx] - fdForce);
    if (err > maxErr) maxErr = err;
  }
  console.log(`[Force FD ${label}] max |F_analytic - F_fd| = ${maxErr.toExponential(3)} Ha/Bohr (tol ${tol.toExponential(1)})`);
  assert.ok(maxErr < tol, `${label} force FD error ${maxErr} >= ${tol}`);
}

const distortedWater = parseXYZ("3\nDistortedWater\nO 0.0 0.08 0.0\nH -0.82 -0.52 0.05\nH 0.78 -0.49 -0.04");
checkAnalyticForcesVsFd("H2O RHF/STO-3G Water", {
  ...distortedWater, charge: 0, multiplicity: 1, method: "rhf", basis: "sto-3g", solvation: waterSolvent,
  solverOptions: {energyTolerance: 1e-11, densityTolerance: 1e-9},
});
checkAnalyticForcesVsFd("H2O PBE/STO-3G Water", {
  ...distortedWater, charge: 0, multiplicity: 1, method: "pbe-rks", basis: "sto-3g", grid: 4, solvation: waterSolvent,
  solverOptions: {energyTolerance: 1e-11, densityTolerance: 1e-9},
});
checkAnalyticForcesVsFd("H2O GFN2-xTB Water", {
  ...distortedWater, charge: 0, multiplicity: 1, method: "gfn2-xtb", basis: "", solvation: waterSolvent,
});
checkAnalyticForcesVsFd("H2O GFN1-xTB Water", {
  ...distortedWater, charge: 0, multiplicity: 1, method: "gfn1-xtb", basis: "", solvation: waterSolvent,
});

// Oracle 4: Open-shell UKS (OH radical) solvation + force parity.
const ohGeom = parseXYZ("2\nOH\nO 0 0 0\nH 0.99 0.05 -0.03");
checkAnalyticForcesVsFd("OH PBE-UKS/STO-3G Water", {
  ...ohGeom, charge: 0, multiplicity: 2, method: "pbe-uks", basis: "sto-3g", grid: 4, solvation: waterSolvent,
  solverOptions: {energyTolerance: 1e-11, densityTolerance: 1e-9},
});

// Oracle 5: Geometry optimization in Water (RHF/STO-3G and GFN2-xTB).
for (const [method, basis] of [["rhf", "sto-3g"], ["gfn2-xtb", ""]]) {
  const sp = execute(wasm, {
    ...distortedWater, charge: 0, multiplicity: 1, method, basis, withForces: false, optimize: false, solvation: waterSolvent,
  });
  const opt = execute(wasm, {
    ...distortedWater, charge: 0, multiplicity: 1, method, basis, withForces: true, optimize: true, solvation: waterSolvent,
  });
  assert.ok(opt.solvation && opt.solvation.energyHartree < 0, `${method} opt must return solvation summary`);
  assert.ok(opt.energy < sp.energy, `${method} solvent opt must lower energy`);
  assert.ok(opt.residual <= 3e-4, `${method} solvent opt max force ${opt.residual} > 3e-4`);
  console.log(
    `[Opt ${method.toUpperCase()} Water] steps=${opt.iterations}, dE=${((opt.energy - sp.energy) * HARTREE_TO_KCAL_MOL).toFixed(2)} kcal/mol, ` +
    `maxF=${opt.residual.toExponential(2)} Ha/Bohr, dG_pol=${opt.solvation.energyKcalMol.toFixed(2)} kcal/mol`,
  );
}

console.log(`All C-PCM scientific oracles passed (${wasm._gqc_web_thread_count?.() ?? 1}T)!`);
if ((wasm._gqc_web_thread_count?.() ?? 1) > 1) process.exit(0);
