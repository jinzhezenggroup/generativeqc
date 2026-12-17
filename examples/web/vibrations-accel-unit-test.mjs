/** Scientific parity & acceleration tests for symmetry + site-symmetry +
 * translational invariance reduction in Web vibrations and TS Hessians.
 *
 * Compares accelerated vs brute-force 6N central finite differences on the
 * exact same WASM-MT binary across point groups (C2v, C3v, Td, D2h, D6h,
 * Dinfh, Cs, C1), charged off-origin ions, C-PCM solvation, and TS Hessians.
 */
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import {pathToFileURL} from "node:url";

import {execute as runCalculation} from "./engine.mjs";
import {parseBasis, packBasis} from "./basis.mjs";

const siteDir = path.resolve(process.argv[2] ?? "build-web-mt/examples/web/site");
const wasmEntry = path.join(siteDir, "generativeqc_web_mt.mjs");
const {default: createModule} = await import(pathToFileURL(wasmEntry).href);
const module = await createModule();
const threads = module._gqc_web_thread_count();
console.log(`Loaded WASM-MT (${threads} threads) from ${siteDir}`);

// Load bundled def2-universal-jfit auxiliary basis data for RI-J DFT benchmarks.
const jfitBasis = parseBasis(
  fs.readFileSync(path.join(siteDir, "basis-data/def2-universal-jfit.json"), "utf8"),
  "def2-universal-jfit");

function auxDataFor(numbers) {
  return packBasis(jfitBasis, numbers, "spherical").data;
}

async function runVib(spec, accelerated) {
  module._gqc_web_set_vib_acceleration(accelerated ? 1 : 0);
  const t0 = performance.now();
  const res = runCalculation(module, {
    numbers: spec.numbers,
    coordinates: spec.coordinates,
    charge: spec.charge ?? 0,
    multiplicity: spec.multiplicity ?? 1,
    method: spec.method,
    basis: spec.basis ?? "",
    grid: spec.grid ?? 3,
    withForces: false,
    optimize: false,
    vibrationTemperature: 298.15,
    auxiliaryData: spec.useJfit ? auxDataFor(spec.numbers) : undefined,
    solvation: spec.solvation,
  });
  const wallSec = (performance.now() - t0) / 1000;
  if (res.vibrationError) throw new Error(`Vibration failed (${spec.name}): ${res.vibrationError}`);
  assert.ok(res.vibrations && Array.isArray(res.vibrations.modes), `${spec.name}: missing modes`);
  return {vib: res.vibrations, wallSec, energy: res.energy};
}

function compareModes(name, accel, ref, freqTolCm1 = 0.1, irTolKmMol = 0.1) {
  assert.equal(accel.modes.length, ref.modes.length, `${name}: mode count mismatch`);
  let maxFreqDiff = 0;
  let maxIrDiff = 0;
  for (let i = 0; i < ref.modes.length; ++i) {
    const df = Math.abs(accel.modes[i].frequencyCm1 - ref.modes[i].frequencyCm1);
    maxFreqDiff = Math.max(maxFreqDiff, df);
    if (ref.hasIrIntensities) {
      assert.ok(accel.hasIrIntensities, `${name}: expected IR intensities`);
      const dir = Math.abs(accel.modes[i].irIntensityKmMol - ref.modes[i].irIntensityKmMol);
      maxIrDiff = Math.max(maxIrDiff, dir);
    }
  }
  assert.ok(maxFreqDiff <= freqTolCm1,
    `${name}: max |Δω| = ${maxFreqDiff.toFixed(4)} cm⁻¹ > ${freqTolCm1} cm⁻¹`);
  if (ref.hasIrIntensities) {
    assert.ok(maxIrDiff <= irTolKmMol,
      `${name}: max |ΔIR| = ${maxIrDiff.toFixed(4)} km/mol > ${irTolKmMol} km/mol`);
  }
  return {maxFreqDiff, maxIrDiff};
}

// --- Exact symmetric molecular geometries (Å) ---
const H2O = {
  numbers: [8, 1, 1],
  coordinates: [
    0.0, 0.0, 0.0,
    0.0, 0.75716, 0.58626,
    0.0, -0.75716, 0.58626,
  ],
};

// C3v NH3
const nhR = 0.94, nhZ = -0.38;
const NH3 = {
  numbers: [7, 1, 1, 1],
  coordinates: [
    0.0, 0.0, 0.0,
    nhR, 0.0, nhZ,
    -0.5 * nhR, 0.5 * Math.sqrt(3) * nhR, nhZ,
    -0.5 * nhR, -0.5 * Math.sqrt(3) * nhR, nhZ,
  ],
};

// Td CH4
const chA = 1.089 / Math.sqrt(3);
const CH4 = {
  numbers: [6, 1, 1, 1, 1],
  coordinates: [
    0.0, 0.0, 0.0,
    chA, chA, chA,
    chA, -chA, -chA,
    -chA, chA, -chA,
    -chA, -chA, chA,
  ],
};

// D2h C2H4
const C2H4 = {
  numbers: [6, 6, 1, 1, 1, 1],
  coordinates: [
    0.0, 0.0, 0.6695,
    0.0, 0.0, -0.6695,
    0.0, 0.9289, 1.2321,
    0.0, -0.9289, 1.2321,
    0.0, 0.9289, -1.2321,
    0.0, -0.9289, -1.2321,
  ],
};

// D6h C6H6
const c6Coords = [];
const c6Nums = [6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1];
for (let k = 0; k < 6; ++k) {
  const th = (k * Math.PI) / 3;
  c6Coords.push(1.395 * Math.cos(th), 1.395 * Math.sin(th), 0.0);
}
for (let k = 0; k < 6; ++k) {
  const th = (k * Math.PI) / 3;
  c6Coords.push(2.482 * Math.cos(th), 2.482 * Math.sin(th), 0.0);
}
const C6H6 = {numbers: c6Nums, coordinates: c6Coords};

// Dinfh CO2
const CO2 = {
  numbers: [6, 8, 8],
  coordinates: [
    0.0, 0.0, 0.0,
    0.0, 0.0, 1.162,
    0.0, 0.0, -1.162,
  ],
};

// Cs Ethanol (mirror plane z = 0)
const C2H5OH_Cs = {
  numbers: [6, 6, 8, 1, 1, 1, 1, 1, 1],
  coordinates: [
    -0.747, 0.021, 0.0,
    0.768, -0.025, 0.0,
    1.186, 1.330, 0.0,
    -1.132, -0.491, 0.889,
    -1.132, -0.491, -0.889,
    -1.124, 1.049, 0.0,
    1.148, -0.548, 0.889,
    1.148, -0.548, -0.889,
    2.148, 1.355, 0.0,
  ],
};

// Asymmetric C1 Ethanol (break mirror symmetry on OH proton)
const C2H5OH_C1 = {
  numbers: [...C2H5OH_Cs.numbers],
  coordinates: [...C2H5OH_Cs.coordinates],
};
C2H5OH_C1.coordinates[8 * 3 + 2] = 0.65;

// Off-origin charged H3O+ (C3v shifted away from origin to test Q*com rotation & Q*I_3 sum rule!)
const shift = [1.5, -0.8, 2.3];
const h3oR = 0.95, h3oZ = -0.39;
const H3O_PLUS = {
  numbers: [8, 1, 1, 1],
  charge: 1,
  coordinates: [
    0.0 + shift[0], 0.0 + shift[1], 0.0 + shift[2],
    h3oR + shift[0], 0.0 + shift[1], h3oZ + shift[2],
    -0.5 * h3oR + shift[0], h3oR * 0.5 * Math.sqrt(3) + shift[1], h3oZ + shift[2],
    -0.5 * h3oR + shift[0], -h3oR * 0.5 * Math.sqrt(3) + shift[1], h3oZ + shift[2],
  ],
};

const parityCases = [
  {name: "H2O (C2v) GFN2-xTB", ...H2O, method: "gfn2-xtb", expEval: 5, expSym: 4, freqTol: 0.1},
  {name: "NH3 (C3v) GFN2-xTB", ...NH3, method: "gfn2-xtb", expEval: 5, expSym: 6, freqTol: 0.1},
  {name: "CH4 (Td) GFN2-xTB", ...CH4, method: "gfn2-xtb", expEval: 5, expSym: 24, freqTol: 0.1},
  {name: "C2H4 (D2h) GFN2-xTB", ...C2H4, method: "gfn2-xtb", expEval: 9, expSym: 8, freqTol: 0.1},
  {name: "C6H6 (D6h) GFN2-xTB", ...C6H6, method: "gfn2-xtb", expEval: 8, expSym: 24, freqTol: 0.1},
  {name: "CO2 (Dinfh) GFN2-xTB", ...CO2, method: "gfn2-xtb", expEval: 3, expSym: 16, freqTol: 0.1},
  {name: "C2H5OH (Cs) GFN2-xTB", ...C2H5OH_Cs, method: "gfn2-xtb", expEval: 32, expSym: 2, freqTol: 0.1},
  {name: "C2H5OH (C1) GFN2-xTB", ...C2H5OH_C1, method: "gfn2-xtb", expEval: 48, expSym: 1, freqTol: 0.1},
  {name: "H2O (C2v) PBE/def2-svp RI-J", ...H2O, method: "pbe-rks", basis: "def2-svp", useJfit: true, grid: 3, expEval: 5, expSym: 4, freqTol: 0.1, irTol: 0.1},
  {name: "NH3 (C3v) PBE/def2-svp RI-J (g3)", ...NH3, method: "pbe-rks", basis: "def2-svp", useJfit: true, grid: 3, expEval: 5, expSym: 6, freqTol: 0.25, irTol: 0.1},
  {name: "NH3 (C3v) PBE/def2-svp RI-J (g5)", ...NH3, method: "pbe-rks", basis: "def2-svp", useJfit: true, grid: 5, expEval: 5, expSym: 6, freqTol: 0.1, irTol: 0.1},
  {name: "CH4 (Td) PBE/def2-svp RI-J", ...CH4, method: "pbe-rks", basis: "def2-svp", useJfit: true, grid: 3, expEval: 5, expSym: 24, freqTol: 0.1, irTol: 0.1},
  {name: "CO2 (Dinfh) PBE/sto-3g", ...CO2, method: "pbe-rks", basis: "sto-3g", grid: 3, expEval: 3, expSym: 16, freqTol: 0.1, irTol: 0.1},
  {name: "H3O+ (C3v shifted ion) PBE/sto-3g", ...H3O_PLUS, method: "pbe-rks", basis: "sto-3g", grid: 5, expEval: 5, expSym: 6, freqTol: 0.1, irTol: 0.1},
  {name: "H2O (C2v C-PCM water) PBE/sto-3g", ...H2O, method: "pbe-rks", basis: "sto-3g", grid: 3, solvation: {active: true, id: "water", dielectric: 78.3553}, expEval: 5, expSym: 4, freqTol: 0.1, irTol: 0.1},
  {name: "C2H5OH (C1) PBE/sto-3g", ...C2H5OH_C1, method: "pbe-rks", basis: "sto-3g", grid: 3, expEval: 48, expSym: 1, freqTol: 0.1, irTol: 0.1},
];

console.log("\n=== Exact Parity: Accelerated vs Brute-Force 6N FD ===");
for (const tc of parityCases) {
  const acc = await runVib(tc, true);
  const ref = await runVib(tc, false);
  const fullDisp = 6 * tc.numbers.length;
  assert.equal(acc.vib.evaluatedDisplacements, tc.expEval,
    `${tc.name}: expected ${tc.expEval} evals, got ${acc.vib.evaluatedDisplacements}`);
  assert.equal(acc.vib.fullDisplacements, fullDisp, `${tc.name}: fullDisplacements mismatch`);
  assert.equal(acc.vib.symmetryOrder, tc.expSym,
    `${tc.name}: expected |G|=${tc.expSym}, got ${acc.vib.symmetryOrder}`);
  assert.equal(ref.vib.evaluatedDisplacements, fullDisp, `${tc.name}: ref should run full 6N`);
  assert.ok(acc.vib.asymmetry < 1e-4, `${tc.name}: accel asymmetry ${acc.vib.asymmetry}`);
  const {maxFreqDiff, maxIrDiff} = compareModes(tc.name, acc.vib, ref.vib, tc.freqTol, tc.irTol ?? 0.1);
  console.log(
    `PASS  ${tc.name.padEnd(36)} | evals=${String(acc.vib.evaluatedDisplacements).padStart(2)}/${fullDisp} (|G|=${String(acc.vib.symmetryOrder).padStart(2)})` +
    ` | max|Δω|=${maxFreqDiff.toFixed(4)} cm⁻¹ | max|ΔIR|=${maxIrDiff.toFixed(4)} km/mol` +
    ` | acc=${acc.wallSec.toFixed(3)}s vs ref=${ref.wallSec.toFixed(3)}s`
  );
}

// --- Large DFT Benchmark: C6H6 PBE/def2-svp (RI-J, grid=3) ---
console.log("\n=== Large DFT Benchmark: C6H6 (D6h) PBE/def2-svp RI-J (grid=3) ===");
const c6Dft = await runVib({
  name: "C6H6 (D6h) PBE/def2-svp RI-J",
  ...C6H6,
  method: "pbe-rks",
  basis: "def2-svp",
  useJfit: true,
  grid: 3,
}, true);
assert.equal(c6Dft.vib.evaluatedDisplacements, 8);
assert.equal(c6Dft.vib.fullDisplacements, 72);
assert.equal(c6Dft.vib.symmetryOrder, 24);
assert.equal(c6Dft.vib.modes.length, 30);
assert.ok(c6Dft.vib.asymmetry < 1e-4, `C6H6 DFT asymmetry too large: ${c6Dft.vib.asymmetry}`);
assert.ok(c6Dft.vib.hasIrIntensities, "C6H6 DFT should compute IR intensities");
const c6Freqs = c6Dft.vib.modes.map(m => m.frequencyCm1);
const c6Ir = c6Dft.vib.modes.map(m => m.irIntensityKmMol);
assert.ok(c6Freqs[0] > 350 && c6Freqs[29] > 3000 && c6Freqs[29] < 3350,
  `Unexpected C6H6 frequency range: [${c6Freqs[0].toFixed(1)}, ${c6Freqs[29].toFixed(1)}]`);
const maxIr = Math.max(...c6Ir);
assert.ok(maxIr > 50, `Expected strong C-H out-of-plane IR band (>50 km/mol), got ${maxIr.toFixed(1)}`);
console.log(
  `PASS  C6H6 (D6h) PBE/def2-svp RI-J      | evals=8/72 (9.0x fewer, |G|=24) | asym=${c6Dft.vib.asymmetry.toExponential(2)}` +
  ` | wall=${c6Dft.wallSec.toFixed(2)}s | range=[${c6Freqs[0].toFixed(1)}, ${c6Freqs[29].toFixed(1)}] cm⁻¹ | maxIR=${maxIr.toFixed(1)} km/mol`
);

// --- TS Optimization Symmetry-Reduced Hessian Parity: HCN <-> HNC (GFN2-xTB) ---
console.log("\n=== TS Optimization Accelerated Hessian Parity: HCN <-> HNC (GFN2-xTB) ===");
const hcnTsGuess = {
  numbers: [6, 7, 1],
  coordinates: [
    -0.59, 0.0, 0.0,
     0.59, 0.0, 0.0,
     0.12, 1.12, 0.0,
  ],
};
module._gqc_web_set_vib_acceleration(1);
const tTsAcc = performance.now();
const tsAcc = runCalculation(module, {
  ...hcnTsGuess, charge: 0, multiplicity: 1, method: "gfn2-xtb", basis: "", task: "ts", vibrationTemperature: 298.15,
});
const tsAccSec = (performance.now() - tTsAcc) / 1000;

module._gqc_web_set_vib_acceleration(0);
const tTsRef = performance.now();
const tsRef = runCalculation(module, {
  ...hcnTsGuess, charge: 0, multiplicity: 1, method: "gfn2-xtb", basis: "", task: "ts", vibrationTemperature: 298.15,
});
const tsRefSec = (performance.now() - tTsRef) / 1000;
module._gqc_web_set_vib_acceleration(1);

assert.equal(tsAcc.ts.status, "first_order_saddle");
assert.equal(tsRef.ts.status, "first_order_saddle");
assert.ok(Math.abs(tsAcc.energy - tsRef.energy) < 1e-10,
  `TS energy mismatch: ${tsAcc.energy} vs ${tsRef.energy}`);
assert.ok(Math.abs(tsAcc.ts.imaginaryFreqCm1 - tsRef.ts.imaginaryFreqCm1) < 0.1,
  `TS imag freq mismatch: ${tsAcc.ts.imaginaryFreqCm1} vs ${tsRef.ts.imaginaryFreqCm1}`);
console.log(
  `PASS  HCN<->HNC TS (GFN2-xTB)           | E=${tsAcc.energy.toFixed(8)} Ha | ω_imag=${tsAcc.ts.imaginaryFreqCm1.toFixed(2)} cm⁻¹` +
  ` | |ΔE|=${Math.abs(tsAcc.energy - tsRef.energy).toExponential(2)} | acc=${tsAccSec.toFixed(3)}s vs ref=${tsRefSec.toFixed(3)}s`
);

console.log("\nALL VIBRATIONS ACCELERATION PARITY & BENCHMARK TESTS PASSED!");
process.exit(0);
