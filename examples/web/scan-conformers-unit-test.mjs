import assert from "node:assert/strict";
import {existsSync} from "node:fs";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {execute} from "./engine.mjs";
import {parseXYZ} from "./molecule.mjs";
import {
  alignKabsch,
  boltzmannPopulations,
  buildScanCoordinateValues,
  buildScanGeometry,
  deduplicateConformers,
  detectRotatableBonds,
  exportConformersXyz,
  exportScanCsv,
  exportScanXyz,
  generateInitialConformers,
  hasStericClash,
  kabschRmsd,
  parseAtomIndices,
  renderPesScanSvg,
  summarizeScan,
  wrapDihedralDegrees,
} from "./scan-conformers.mjs";
import {inferAdjacency, measureSelection} from "./builder.mjs";

// Ideal staggered n-butane (C4H10) coordinates in Å.
const BUTANE_XYZ = `14
n-Butane (anti)
C -1.9462 -0.3910  0.0000
C -0.6650  0.4368  0.0000
C  0.6650 -0.4368  0.0000
C  1.9462  0.3910  0.0000
H -2.8453  0.2286  0.0000
H -1.9813 -1.0310  0.8855
H -1.9813 -1.0310 -0.8855
H -0.6650  1.0956  0.8758
H -0.6650  1.0956 -0.8758
H  0.6650 -1.0956  0.8758
H  0.6650 -1.0956 -0.8758
H  2.8453 -0.2286  0.0000
H  1.9813  1.0310  0.8855
H  1.9813  1.0310 -0.8855
`;

const ETHANOL_XYZ = `9
Ethanol
C -0.421 -0.256 0.000
C  1.076 -0.025 0.000
O -1.084  0.996 0.000
H -0.713 -0.822 0.890
H -0.713 -0.822 -0.890
H  1.564 -0.999 0.000
H  1.387  0.525 0.890
H  1.387  0.525 -0.890
H -2.036  0.840 0.000
`;

const BENZENE_XYZ = `12
Benzene
` + [["C", 1.397], ["H", 2.479]].flatMap(([sym, r]) =>
  Array.from({length: 6}, (_, i) => {
    const a = (i * Math.PI) / 3;
    return `${sym} ${(r * Math.cos(a)).toFixed(6)} ${(r * Math.sin(a)).toFixed(6)} 0.000000`;
  })).join("\n") + "\n";

const butane = parseXYZ(BUTANE_XYZ);
const ethanol = parseXYZ(ETHANOL_XYZ);
const benzene = parseXYZ(BENZENE_XYZ);

// 1. Scan parsing, dihedral wrapping, coordinate generation, SVG, XYZ/CSV export.
assert.deepEqual(parseAtomIndices("1 2 3 4", 14), [0, 1, 2, 3]);
assert.deepEqual(parseAtomIndices("1,2", 14), [0, 1]);
assert.equal(parseAtomIndices("1 1 2", 14), null);
assert.equal(parseAtomIndices("1 99", 14), null);
assert.equal(wrapDihedralDegrees(360), 0);
assert.equal(wrapDihedralDegrees(270), -90);
assert.equal(wrapDihedralDegrees(-180), 180);
assert.deepEqual(buildScanCoordinateValues(0, 360, 5), [0, 90, 180, 270, 360]);

const rotatedButane = buildScanGeometry(butane, [0, 1, 2, 3], 60);
const measuredDihedral = measureSelection(rotatedButane, [0, 1, 2, 3]);
assert.ok(Math.abs(measuredDihedral.value - 60) < 1e-6, `dihedral should be 60°, got ${measuredDihedral.value}`);

const mockPoints = [
  {coordinate: 0, energy: -10.0, coordinates: butane.coordinates},
  {coordinate: 180, energy: -10.01, coordinates: rotatedButane.coordinates},
  {coordinate: 360, energy: -10.0, coordinates: butane.coordinates},
];
const summary = summarizeScan(mockPoints, "kcal");
assert.equal(summary.minIndex, 1);
assert.ok(Math.abs(summary.barrier - 0.01 * 627.5094740631) < 1e-6);
const svg = renderPesScanSvg(mockPoints, 1, {unit: "kcal", xLabel: "Dihedral (°)"});
assert.match(svg, /<svg[\s\S]*data-scan-index="0"[\s\S]*ΔE‡/);
const scanXyz = exportScanXyz(mockPoints, butane.numbers);
assert.equal(scanXyz.match(/^14$/gm).length, 3);
const scanCsv = exportScanCsv(mockPoints);
assert.match(scanCsv, /^step,coordinate,energy_eh,delta_kcal_mol,delta_kj_mol,delta_ev/);

// 2. Rotatable bond detection.
const butaneBonds = detectRotatableBonds(butane.numbers, butane.coordinates);
assert.equal(butaneBonds.length, 1, `butane should have 1 rotatable bond (C2-C3), got ${JSON.stringify(butaneBonds)}`);
assert.deepEqual(butaneBonds[0].bond, [1, 2]);
assert.deepEqual(butaneBonds[0].atoms, [0, 1, 2, 3]);

const benzeneBonds = detectRotatableBonds(benzene.numbers, benzene.coordinates);
assert.equal(benzeneBonds.length, 0, "benzene ring has 0 rotatable bonds");

const ethanolBonds = detectRotatableBonds(ethanol.numbers, ethanol.coordinates);
assert.equal(ethanolBonds.length, 1, "ethanol has 1 rotatable C-O bond");
assert.deepEqual(ethanolBonds[0].bond, [0, 2]);
assert.equal(detectRotatableBonds(ethanol.numbers, ethanol.coordinates, {excludePolarTerminal: true}).length, 0);

// 3. Initial conformer generation (clash-free & diverse).
const initConfs = generateInitialConformers(butane, butaneBonds, 12);
assert.equal(initConfs.length, 12);
const butaneAdj = inferAdjacency(butane.numbers, butane.coordinates);
for (const c of initConfs) {
  assert.equal(hasStericClash(c.numbers, c.coordinates, butaneAdj, 0.7), false, "generated conformer must be clash-free");
}

// 4. Exact Kabsch optimal superposition RMSD (proper rotation det = +1).
function rigidRotateTranslate(coords, rx, ry, rz, shift) {
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  const out = [];
  for (let i = 0; i < coords.length; i += 3) {
    let [x, y, z] = [coords[i], coords[i + 1], coords[i + 2]];
    [y, z] = [cx * y - sx * z, sx * y + cx * z];
    [x, z] = [cy * x + sy * z, -sy * x + cy * z];
    [x, y] = [cz * x - sz * y, sz * x + cz * y];
    out.push(x + shift[0], y + shift[1], z + shift[2]);
  }
  return out;
}
const movedButane = rigidRotateTranslate(butane.coordinates, 1.15, -0.72, 2.08, [3.5, -1.2, 4.7]);
const rmsdSame = kabschRmsd(butane.coordinates, movedButane);
assert.ok(rmsdSame < 1e-12, `Kabsch RMSD on rotated+translated copy must be ~0, got ${rmsdSame}`);

// Chiral molecule vs its mirror reflection must yield non-zero proper-rotation Kabsch RMSD.
const chiral = [0, 0, 0, 1, 0, 0, 0, 1.3, 0, 0, 0, 1.6];
const chiralMirror = chiral.map((v, i) => (i % 3 === 2 ? -v : v));
const {rmsd: rmsdMirror, rotation} = alignKabsch(chiral, chiralMirror);
const detR = rotation[0] * (rotation[4] * rotation[8] - rotation[5] * rotation[7])
  - rotation[1] * (rotation[3] * rotation[8] - rotation[5] * rotation[6])
  + rotation[2] * (rotation[3] * rotation[7] - rotation[4] * rotation[6]);
assert.ok(Math.abs(detR - 1) < 1e-12, `Kabsch rotation must be proper (det=+1), got ${detR}`);
assert.ok(rmsdMirror > 0.2, `Kabsch RMSD between enantiomers must be > 0, got ${rmsdMirror}`);

// 5. Boltzmann distribution invariants & deduplication.
const dE1kcalInEh = 1.0 / 627.5094740631;
const pops = boltzmannPopulations([-10.0, -10.0 + dE1kcalInEh, -10.0 + 2 * dE1kcalInEh], 298.15);
const sumP = pops.reduce((s, p) => s + p, 0);
assert.ok(Math.abs(sumP - 1.0) < 1e-14, `Boltzmann sum must equal 1.0, got ${sumP}`);
assert.ok(pops[0] > pops[1] && pops[1] > pops[2]);
const rtKcal = 8.31446261815324e-3 * 298.15 / 4.184;
assert.ok(Math.abs(pops[1] / pops[0] - Math.exp(-1 / rtKcal)) < 1e-6);

const dupTest = deduplicateConformers([
  {energy: -10.0, coordinates: butane.coordinates},
  {energy: -10.0 + 1e-5, coordinates: movedButane}, // Duplicate rotated copy within 0.05 kcal/mol & 0.25 Å.
  {energy: -9.9985, coordinates: rotatedButane.coordinates}, // Distinct gauche conformer.
], {energyTolKcal: 0.05, rmsdTol: 0.25, temperatureK: 298.15});
assert.equal(dupTest.length, 2, "duplicate rotated conformer must merge cleanly");
assert.equal(dupTest[0].multiplicityCount, 2);
assert.ok(Math.abs(dupTest.reduce((s, c) => s + c.boltzmannPercent, 0) - 100) < 1e-10);
assert.equal(dupTest[0].rmsdVsMin, 0);
assert.ok(dupTest[1].rmsdVsMin > 0.3);
const confXyz = exportConformersXyz(dupTest, butane.numbers);
assert.equal(confXyz.match(/^14$/gm).length, 2);

// 6. Live WASM GFN2-xTB butane 1D torsion scan & conformer search (when WASM site is supplied).
const wasmSiteArg = process.argv[2] || process.env.GQC_WASM_SITE;
if (wasmSiteArg && existsSync(resolve(wasmSiteArg))) {
  const site = resolve(wasmSiteArg);
  const glueName = existsSync(resolve(site, "generativeqc_web.mjs")) ? "generativeqc_web.mjs" : "generativeqc_web_mt.mjs";
  const {default: load} = await import(pathToFileURL(resolve(site, glueName)));
  const wasm = await load();

  // 6a. Live GFN2-xTB 1D dihedral scan of n-butane across [0°, 360°] in 7 steps.
  const scanAngles = buildScanCoordinateValues(0, 360, 7);
  const scanPoints = [];
  for (const deg of scanAngles) {
    const geom = buildScanGeometry(butane, [0, 1, 2, 3], deg);
    const res = execute(wasm, {
      numbers: geom.numbers,
      coordinates: geom.coordinates,
      method: "gfn2-xtb",
      charge: 0,
      multiplicity: 1,
      withForces: false,
      optimize: false,
    });
    scanPoints.push({coordinate: deg, energy: res.energy, coordinates: geom.coordinates});
  }
  const scanSum = summarizeScan(scanPoints, "kcal");
  // Anti (180°) is the global minimum; syn (0°/360°) has a physical rotational barrier (~3-7 kcal/mol).
  assert.equal(scanPoints[scanSum.minIndex].coordinate, 180, `butane anti (180°) should be minimum, got ${scanPoints[scanSum.minIndex].coordinate}°`);
  assert.ok(scanSum.barrier > 2.0 && scanSum.barrier < 10.0, `butane GFN2-xTB barrier expected 2-10 kcal/mol, got ${scanSum.barrier.toFixed(2)}`);

  // 6b. Live GFN2-xTB conformer search + optimization + deduplication + Boltzmann weights on n-butane.
  const rawConfs = generateInitialConformers(butane, butaneBonds, 6);
  const optimizedConfs = [];
  for (const c of rawConfs) {
    const res = execute(wasm, {
      numbers: c.numbers,
      coordinates: c.coordinates,
      method: "gfn2-xtb",
      charge: 0,
      multiplicity: 1,
      withForces: true,
      optimize: true,
    });
    optimizedConfs.push({energy: res.energy, coordinates: res.coordinates});
  }
  const uniqueConfs = deduplicateConformers(optimizedConfs, {energyTolKcal: 0.05, rmsdTol: 0.25, temperatureK: 298.15});
  // n-Butane has 3 staggered minima (anti + gauche+ + gauche-) that deduplicate into 2-3 unique conformers
  // (gauche+ and gauche- are non-superposable enantiomers under proper rotation det=+1!).
  assert.ok(uniqueConfs.length >= 2 && uniqueConfs.length <= 3, `expected 2-3 unique n-butane conformers, got ${uniqueConfs.length}`);
  assert.ok(Math.abs(uniqueConfs.reduce((s, c) => s + c.boltzmannPercent, 0) - 100) < 1e-10);
  // Anti conformer should dominate at 298.15 K (~50-90% Boltzmann weight).
  assert.ok(uniqueConfs[0].boltzmannPercent > 40, `anti conformer population should dominate, got ${uniqueConfs[0].boltzmannPercent.toFixed(1)}%`);
  console.log(
    `scan-conformers-unit-test (live WASM GFN2-xTB): butane barrier=${scanSum.barrier.toFixed(2)} kcal/mol, `
    + `unique conformers=${uniqueConfs.length}, top pop=${uniqueConfs[0].boltzmannPercent.toFixed(1)}%`,
  );
  // Emscripten pthreads worker pool can keep the Node event loop alive; exit cleanly after all assertions pass.
  process.exit(0);
}

console.log("scan-conformers-unit-test: all algorithmic assertions passed");
