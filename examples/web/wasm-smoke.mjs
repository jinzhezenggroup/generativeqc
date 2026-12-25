import assert from "node:assert/strict";
import {createHash} from "node:crypto";
import {existsSync} from "node:fs";
import {readFile} from "node:fs/promises";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {
  checkWavefunctionStability,
  evaluateEspPoints,
  execute,
  readCatalog,
  runPolarizability,
  runTddft,
  sampleDensity,
  sampleOrbital,
} from "./engine.mjs";
import {formatXYZ, parseXYZ} from "./molecule.mjs";
import {exampleOrbital, parseCube, surfacePoints, writeOrbitalCube} from "./cube.mjs";
import {extractIsosurface} from "./marching-cubes.mjs";
import {orbitalRows} from "./orbitals.mjs";
import {chooseMethod, groupMethods} from "./methods.mjs";
import {cleanGeometryMmff94, geometryToOpenChemLibMolecule, molfileToGeometry, smilesToGeometry} from "./smiles.mjs";
import {extraBases, extendedBuiltinBases, packBasis, parseBasis} from "./basis.mjs";

const site = resolve(process.argv[2] ?? "build-web/examples/web/site");
const glueName = existsSync(resolve(site, "generativeqc_web.mjs")) ? "generativeqc_web.mjs" : "generativeqc_web_mt.mjs";
const wasmName = glueName.replace(/\.mjs$/, ".wasm");
const compiledModule = new WebAssembly.Module(await readFile(resolve(site, wasmName)));
// Browser WASM must not pull Linux /proc or temp-dir stat syscalls into its import ABI.
for (const entry of WebAssembly.Module.imports(compiledModule)) {
  assert.notEqual(entry.name, "__syscall_stat64", `${wasmName} must not import dead Linux stat64 syscall`);
}
const {default: load} = await import(pathToFileURL(resolve(site, glueName)));
const wasm = await load();
const geometry = parseXYZ("3\nWater\nO 0 0.1173 0\nH -0.7572 -0.4692 0\nH 0.7572 -0.4692 0");
assert.deepEqual(parseXYZ(formatXYZ(geometry.numbers, geometry.coordinates)), geometry);
assert.throws(() => parseXYZ("2\nMismatched\nH 0 0 0"));
assert.equal(parseXYZ(Array.from({length: 17}, (_, index) => `C ${index} 0 0`).join("\n")).numbers.length, 17);
assert.deepEqual(parseXYZ("8 0 0 0\n1 0 0 0.96D0 extra_col").numbers, [8, 1]);
assert.equal(parseXYZ("2\nf1\nH 0 0 0\nH 0 0 0.74\n2\nf2\nH 0 0 0\nH 0 0 0.80").coordinates[5], 0.74);
const catalog = readCatalog(wasm);
const methods = groupMethods(catalog.methods);
const fullNativeCatalog = process.env.GQC_WEB_FULL_NATIVE_CATALOG === "1";
assert.equal(chooseMethod(methods.get("wb97m-v"), 1).name, "wb97m-v-rks");
assert.equal(chooseMethod(methods.get("wb97m-v"), 2).name, "wb97m-v-uks");
assert.equal(chooseMethod(methods.get("gga_x_b86"), 1).name, "libxc:gga_x_b86");
assert.equal(chooseMethod(methods.get("gga_x_b86"), 2).name, "libxc-uks:gga_x_b86");
if (fullNativeCatalog) {
  assert.equal(chooseMethod(methods.get("m06-2x"), 1).cpu, true);
  assert.equal(chooseMethod(methods.get("mn15"), 2).cpu, true);
  assert.equal(chooseMethod(methods.get("df-ccsd(t)"), 1).auxiliary, true);
}
assert.equal(chooseMethod(methods.get("df-ccsd(t)"), 2), undefined);
assert.ok(catalog.bases.includes("def2-tzvp"));
const openChemLib = await import(pathToFileURL(resolve(site, "openchemlib-9.21.0/openchemlib.js")));
openChemLib.Resources.register(JSON.parse(await readFile(resolve(site, "openchemlib-9.21.0/resources.json"))));
const naphthalene = smilesToGeometry(openChemLib, "c1ccc2ccccc2c1");
assert.equal(naphthalene.numbers.length, 18);
assert.equal(naphthalene.numbers.filter(number => number === 1).length, 8);
assert.ok(naphthalene.relaxed);
assert.throws(() => smilesToGeometry(openChemLib, "CC.O"), /片段/);
// Verify MOL/SDF roundtrip and MMFF94 in-place 3D geometry clean (GaussView Clean button).
const ethanolMolfile = openChemLib.Molecule.fromSmiles("CCO").toMolfile();
const ethanolFromMol = molfileToGeometry(openChemLib, ethanolMolfile, {forceConformer: true});
assert.equal(ethanolFromMol.numbers.length, 9);
assert.ok(ethanolFromMol.relaxed);
const distortedWater = parseXYZ("3\nDistorted\nO 0 0 0\nH 1.35 0 0\nH -0.2 1.35 0\n");
const cleanedWater = cleanGeometryMmff94(openChemLib, distortedWater);
assert.equal(cleanedWater.numbers.length, 3);
assert.ok(cleanedWater.relaxed && cleanedWater.energyAfter < cleanedWater.energyBefore);
const ohClean = Math.hypot(
  cleanedWater.coordinates[3] - cleanedWater.coordinates[0],
  cleanedWater.coordinates[4] - cleanedWater.coordinates[1],
  cleanedWater.coordinates[5] - cleanedWater.coordinates[2],
);
assert.ok(Math.abs(ohClean - 0.969) < 0.03, `cleaned O-H bond length: ${ohClean}`);
const water2d = geometryToOpenChemLibMolecule(openChemLib, geometry, {for2D: true});
assert.ok(water2d.getAllAtoms() >= 1);
// Verify fused aromatic ring perception (naphthalene) and formal-charge preservation ([NH4+]).
const nap2d = geometryToOpenChemLibMolecule(openChemLib, naphthalene, {for2D: true});
assert.equal(nap2d.getIDCode(), openChemLib.Molecule.fromSmiles("c1ccc2ccccc2c1").getIDCode());
const ammonium = smilesToGeometry(openChemLib, "[NH4+]");
assert.equal(ammonium.charge, 1);
assert.deepEqual(ammonium.atomCharges.filter(c => c !== 0), [1]);
const ammonium2d = geometryToOpenChemLibMolecule(openChemLib, ammonium, {for2D: true});
assert.equal(ammonium2d.getIDCode(), openChemLib.Molecule.fromSmiles("[NH4+]").getIDCode());
const ammoniumCleaned = cleanGeometryMmff94(openChemLib, ammonium);
assert.equal(ammoniumCleaned.charge, 1);
assert.deepEqual(ammoniumCleaned.atomCharges.filter(c => c !== 0), [1]);

const model = {...geometry, basis: "sto-3g", charge: 0, multiplicity: 1, withForces: true, optimize: false};
const provenance = JSON.parse(await readFile(resolve(site, "basis-data/provenance.json")));
const presets = new Map();
for (const [id] of extraBases) {
  const text = await readFile(resolve(site, `basis-data/${id}.json`), "utf8");
  assert.equal(createHash("sha256").update(text).digest("hex"), provenance.find(entry => entry.id === id).assetSha256);
  presets.set(id, parseBasis(text));
  assert.ok(packBasis(presets.get(id), [1, 8]).data.length > 0);
}
for (const [id] of extendedBuiltinBases) {
  const text = await readFile(resolve(site, `basis-data/${id}.json`), "utf8");
  assert.equal(createHash("sha256").update(text).digest("hex"), provenance.find(entry => entry.id === id).assetSha256);
  const parsed = parseBasis(text);
  assert.ok(packBasis(parsed, [1, 6, 26]).data.length > 0, `${id}.json must pack Fe (Z=26)`);
}
assert.throws(() => packBasis(presets.get("6-31g"), [35]), /Z=35/);
assert.throws(() => parseBasis('{"elements":{}}'), /Complete JSON/);
// PySCF 2.14.0 built-in basis data, conv_tol=1e-13. HF molecule probes Cartesian d and combined SP.
const fluoride = parseXYZ("H 0 0 0\nF 0 0 .917");
const fluorideHF = execute(wasm, {...model, ...fluoride, method: "rhf", basis: "6-31G(d)",
  basisData: packBasis(presets.get("6-31g-d"), fluoride.numbers).data});
assert.ok(Math.abs(fluorideHF.energy + 100.00286265223029) < 2e-8);
assert.ok(Math.abs(fluorideHF.forces[2] - .0076991186064319095) < 2e-7);
// PySCF 2.14.0 Cartesian 6-31G** for water: the two additional hydrogen p shells
// affect both the converged energy and the analytic force.
const polarizedWater = execute(wasm, {...model, method: "rhf", basis: "6-31G(d,p)",
  basisData: packBasis(presets.get("6-31g-dp"), model.numbers).data});
assert.ok(Math.abs(polarizedWater.energy + 76.02312748960092) < 2e-8);
assert.ok(Math.abs(polarizedWater.forces[1] + .022029959779468644) < 2e-7);
const hydrogen = parseXYZ("H 0 0 0\nH 0 0 .74");
const hydrogenHF = execute(wasm, {...model, ...hydrogen, method: "rhf", basis: "cc-pVDZ", withForces: false,
  basisData: packBasis(presets.get("cc-pvdz"), hydrogen.numbers).data});
assert.ok(Math.abs(hydrogenHF.energy + 1.1287000935564433) < 1e-8);
// Optional SCF density fitting and solver options on CPU WASM.
const scfAux = parseBasis(await readFile(resolve(site, "basis-data/def2-svp-rifit.json"), "utf8"));
const dfWaterPbe = execute(wasm, {...model, method: "pbe-rks", withForces: false,
  auxiliaryData: packBasis(scfAux, model.numbers).data,
  solverOptions: {maxScfIterations: 80, energyTolerance: 1e-9, densityTolerance: 1e-7}});
assert.ok(Number.isFinite(dfWaterPbe.energy) && Math.abs(dfWaterPbe.energy + 75.2255667) < 2e-2);
const dfWaterRhf = execute(wasm, {...model, method: "rhf", withForces: false,
  auxiliaryData: packBasis(scfAux, model.numbers).data});
assert.ok(Number.isFinite(dfWaterRhf.energy) && Math.abs(dfWaterRhf.energy + 74.9630231) < 2e-2);
assert.throws(() => execute(wasm, {...model, ...hydrogen, method: "rhf", basisData: new Float64Array([0, 1, 1])}), /Truncated/);
assert.throws(() => execute(wasm, {...model, ...hydrogen, method: "r2scan-3c-rks",
  basisData: packBasis(presets.get("cc-pvdz"), hydrogen.numbers).data}), /requires its own basis/);
// Independent PySCF 2.14.0 references (conv_tol=1e-12, default RKS grid).
// DFT envelopes allow for native pruning/grid and functional conventions.
const references = [
  ["rhf", -74.96302313846292, .06142775911811915, 1e-7, 5e-6],
  ["pbe-rks", -75.22556669754533, .11961118496978118, 1e-4, 3e-4],
  ["pbe0-rks", -75.24570061440457, .09994265659504586, 1e-4, 3e-4],
  ["b3lyp-rks", -75.31252188646765, .10750009839626617, 1e-4, 3e-4],
];
for (const [method, energy, force, energyTolerance, forceTolerance] of references) {
  const result = execute(wasm, {...model, method});
  console.log(method, result.energy, result.forces[1]);
  assert.ok(Math.abs(result.energy - energy) < energyTolerance, `${method} energy: ${result.energy}`);
  assert.equal(result.forces.length, 9);
  assert.ok(Math.abs(result.forces[1] - force) < forceTolerance, `${method} force: ${result.forces[1]}`);
  assert.ok(result.iterations > 0);
  if (method.endsWith("-rks")) {
    assert.ok(result.diagnostics.ks.gridPoints > 0);
    assert.equal(result.diagnostics.ks.history[0][2], null);
    assert.ok(result.diagnostics.ks.history.length > 1);
  } else assert.equal(result.diagnostics.ks, undefined);
}
// Exercise the bounded FP64 GGA panel with more AOs than the small water
// tests. PySCF 2.14.0 Cartesian B3LYP, grid 3, conv_tol=1e-12.
const carbonDioxide = parseXYZ("C 0 0 0\nO 0 0 1.18\nO 0 0 -1.16");
const carbonDioxideKs = execute(wasm, {...model, ...carbonDioxide, method: "b3lyp-rks", grid: 3,
  basis: "6-31G(d)", basisData: packBasis(presets.get("6-31g-d"), carbonDioxide.numbers).data});
assert.equal(carbonDioxideKs.orbitals.channels[0].energies.length, 45);
assert.ok(Math.abs(carbonDioxideKs.energy + 188.5805877045031) < 1e-6);
const carbonDioxideForces = [0, 0, .036830715736035524, 0, 0, -.019517122633489592,
  0, 0, -.017314330326993144];
assert.equal(carbonDioxideKs.forces.length, carbonDioxideForces.length);
for (const [index, expected] of carbonDioxideForces.entries())
  assert.ok(Math.abs(carbonDioxideKs.forces[index] - expected) < 3e-5, `CO2 force ${index}`);
const mp2 = execute(wasm, {...model, method: "mp2", withForces: false});
assert.equal(mp2.orbitals, undefined, "a correlation result is not a canonical HF/KS calculation");
console.log("mp2", mp2.energy);
assert.ok(Math.abs(mp2.energy + 74.99856879010983) < 1e-7);
assert.equal(mp2.forces, null);
const mp2Components = mp2.diagnostics.correlation;
assert.ok(Math.abs(mp2.energy - mp2Components.referenceEnergy - mp2Components.oppositeSpin - mp2Components.sameSpin) < 1e-9);

const radical = {...model, ...parseXYZ("O 0 0 0\nH .97 0 0"), multiplicity: 2};
for (const method of ["uhf", "pbe-uks"]) {
  const result = execute(wasm, {...radical, method, withForces: false});
  console.log(method, result.energy);
  assert.ok(Number.isFinite(result.energy) && result.iterations > 0 && result.forces === null);
}
const polarized = execute(wasm, {...model, method: "pbe-rks", basis: "def2-svp", withForces: false});
assert.ok(polarized.energy < references[1][1]);

const oracle = JSON.parse(await readFile(new URL("../../tests/data/gfn2_native_tblite.json", import.meta.url)));
const {positions, energy, forces} = oracle.cases.find(item => item.name === "h2o");
const xtb = execute(wasm, {...model, method: "gfn2-xtb", coordinates: positions.flat().map(value => value / 1.8897261259077822)});
console.log("gfn2-xtb", xtb.energy, xtb.forces[1]);
assert.ok(Math.abs(xtb.energy - energy) < oracle.accuracy, `GFN2 energy: ${xtb.energy}`);
xtb.forces.forEach((value, index) => assert.ok(Math.abs(value - forces.flat()[index]) < oracle.accuracy));

const initialH2 = {...model, ...parseXYZ("H 0 0 0\nH 0 0 1.1"), method: "rhf"};
const h2 = {...initialH2, ...parseXYZ("H 0 0 0\nH 0 0 .74"), withForces: false};
// Additional dispatch smoke tests; these validate endpoint availability, not new method accuracy.
for (const [method, basis, grid] of [["wb97m-v-rks", "sto-3g", 0], ["r2scan-3c-rks", "def2-mTZVPP", 0],
  ["rccsd(t)", "sto-3g", 3], ["pbe-rks", "def2-tzvp", 3]]) {
  const result = execute(wasm, {...h2, method, basis, grid});
  assert.ok(Number.isFinite(result.energy), `${method}/${basis} did not return an energy`);
}
// Regression check: GQC-Rxn-3c uses SemilocalFamily::GqcRxn3c and must resolve
// its semilocal point evaluator cleanly for TD-DFT, polarizability, and stability.
const rxnH2 = execute(wasm, {...h2, method: "gqc-rxn-3c-rks", basis: "ma-def2-SVP-pol", grid: 1});
assert.ok(Number.isFinite(rxnH2.energy), `gqc-rxn-3c-rks energy: ${rxnH2.energy}`);
const rxnAlpha = runPolarizability(wasm);
assert.ok(Number.isFinite(rxnAlpha.isotropicBohr3) && rxnAlpha.isotropicBohr3 > 0,
  `gqc-rxn-3c-rks polarizability: ${rxnAlpha.isotropicBohr3}`);
const rxnTddft = runTddft(wasm, {nRoots: 2, rpa: false, triplet: false});
assert.ok(rxnTddft.states.length >= 1 && Number.isFinite(rxnTddft.states[0].energyEv) && rxnTddft.states[0].energyEv > 0,
  `gqc-rxn-3c-rks TDA state 1: ${JSON.stringify(rxnTddft.states[0])}`);
const rxnStab = checkWavefunctionStability(wasm);
assert.equal(rxnStab.kind, "rks");
assert.ok(Number.isFinite(rxnStab.internal.lowestEigenvalue) && Number.isFinite(rxnStab.external.lowestEigenvalue));
const initial = execute(wasm, initialH2);
const optimized = execute(wasm, {...initialH2, optimize: true});
assert.ok(optimized.energy < initial.energy && optimized.iterations > 0 && optimized.residual <= 3e-4);
assert.equal(optimized.forces.length, 6);
assert.ok(optimized.diagnostics.geometryEvaluations.length >= optimized.iterations + 1);
assert.ok(optimized.diagnostics.warmStartSteps >= 1, "geometry optimization should reuse SCF warm-starts");
assert.equal(optimized.diagnostics.geometryEvaluations.at(-1)[0], optimized.energy);
assert.ok(Math.abs(optimized.coordinates[5] - optimized.coordinates[2] - .712) < .01);
assert.throws(() => execute(wasm, {...model, method: "rhf", multiplicity: 3}));
assert.ok(Number.isFinite(execute(wasm, initialH2).energy), "native errors must not poison the Worker instance");

// Independent PySCF 2.14 reference: converged RHF/UHF and PBE (level 5), using
// GTOval_sph(grid_in_bohr) @ mo_coeff[:, index]. Compare up to one global phase.
const probeGrid = {origin: [.13, -.26, -.17], step: .21, sizes: [2, 2, 2]};
function checkOrbital(source, result, spin, index, referenceEnergy, referenceValues, tolerance) {
  assert.ok(Math.abs(result.orbitals.channels[spin].energies[index] - referenceEnergy) < tolerance);
  const volume = sampleOrbital(wasm, source, spin, index, probeGrid);
  assert.ok(volume.values instanceof Float64Array);
  const phase = Math.sign(volume.values[0] * referenceValues[0]);
  volume.values.forEach((value, point) => assert.ok(Math.abs(phase * value - referenceValues[point]) < tolerance,
    `${source.method} spin ${spin} MO ${index + 1}, point ${point}`));
  return volume;
}
const dihydrogen = {...h2, ...parseXYZ("H 0 0 0\nH 0 0 .74"), method: "rhf"};
const bonding = [.24060432149, .29126458214, .31042286887, .38432924091, .18364983374, .21759605379, .21679631823, .26012852918];
const antibonding = [-.32974314826, -.31910814339, -.46602341061, -.49005447774, -.22746015157, -.20070289492, -.28562579236, -.26642214384];
const spectrum = execute(wasm, dihydrogen);
assert.deepEqual(orbitalRows(spectrum.orbitals, 0).map(row => [row.frontier, row.electrons]), [["HOMO", 2], ["LUMO", 0]]);
checkOrbital(dihydrogen, spectrum, 0, 0, -.57855385983, bonding, 2e-7);
const sampled = checkOrbital(dihydrogen, spectrum, 0, 1, .67114349191, antibonding, 2e-7);
const roundtrip = parseCube(writeOrbitalCube(sampled, "RHF STO-3G MO 2"));
assert.deepEqual(roundtrip.sizes, sampled.sizes);
assert.deepEqual(roundtrip.numbers, dihydrogen.numbers);
roundtrip.coordinates.forEach((value, index) => assert.ok(Math.abs(value - dihydrogen.coordinates[index]) < 1e-12));
roundtrip.values.forEach((value, index) => assert.ok(Math.abs(value - sampled.values[index]) < 3e-8));
const signed = sampleOrbital(wasm, dihydrogen, 0, 1);
assert.ok(signed.maximum > 0 && signed.minimum < 0);
assert.throws(() => sampleOrbital(wasm, dihydrogen, 0, 2, probeGrid), /Invalid orbital index/);

const ksH2 = {...dihydrogen, method: "pbe-rks"};
checkOrbital(ksH2, execute(wasm, ksH2), 0, 0, -.35971055166, bonding, 2e-6);
const ccpvdz = parseBasis(await readFile(resolve(site, "basis-data/cc-pvdz.json"), "utf8"));
const waterRHF = {...model, method: "rhf", basis: "cc-pVDZ", basisData: packBasis(ccpvdz, model.numbers).data, withForces: false};
checkOrbital(waterRHF, execute(wasm, waterRHF), 0, 5, .18547415855,
  [.21572516288, .24364733889, .22807943167, .24818243646, .13747659543, .15271268803, .15203110571, .1692523981], 2e-7);

const lih = {...dihydrogen, ...parseXYZ("Li 0 0 0\nH 0 0 1.6"), charge: 1, multiplicity: 2};

/** Validate a real analytic WASM force against two independently converged energies. */
function checkForce(job, method, tolerance) {
  const base = execute(wasm, {...job, method, withForces: true});
  assert.ok(base.forces.every(Number.isFinite), `${method}: finite analytic force`);
  const coordinate = job.coordinates.length - 1;
  const stepBohr = 2e-4;
  const energies = [-1, 1].map(sign => {
    const coordinates = new Float64Array(job.coordinates);
    coordinates[coordinate] += sign * stepBohr / 1.8897261259077822;
    return execute(wasm, {...job, method, coordinates, withForces: false}).energy;
  });
  const reference = -(energies[1] - energies[0]) / (2 * stepBohr);
  assert.ok(Math.abs(base.forces[coordinate] - reference) < tolerance,
    `${method} analytic force ${base.forces[coordinate]} vs reconverged derivative ${reference}`);
  return base;
}

const hydrogenCation = {...dihydrogen, charge: 1, multiplicity: 2};
for (const [group, job, canonical] of [
  ["lda", dihydrogen, "lda_xc_pw-rks"], ["lda", hydrogenCation, "lda_xc_pw-uks"],
  ["pbe-d4", dihydrogen, "pbe-d4(bj-eeq-atm)-rks"],
  ["pbe-d4", hydrogenCation, "pbe-d4(bj-eeq-atm)-uks"],
]) {
  const entry = chooseMethod(methods.get(group), job.multiplicity);
  assert.ok(entry.cpu && entry.dft && entry.forces);
  const input = {...job, grid: 2};
  const result = checkForce(input, entry.name, 3e-5);
  const exact = execute(wasm, {...input, method: canonical, withForces: true});
  assert.deepEqual([result.energy, result.forces], [exact.energy, exact.forces]);
}
for (const group of ["ccsd", "ccsd(t)"]) {
  const entry = chooseMethod(methods.get(group), lih.multiplicity);
  assert.ok(entry.cpu && entry.forces);
  checkForce(lih, entry.name, 3e-5);
}
const df = chooseMethod(methods.get("df-ccsd(t)"), 1);
const closedLiH = {...lih, charge: 0, multiplicity: 1};
if (fullNativeCatalog || df?.cpu) {
  assert.ok(df.cpu && df.forces);
  assert.throws(() => execute(wasm, {...closedLiH, method: df.name}), /explicit auxiliary/);
  const fittingBasis = parseBasis(await readFile(resolve(site, "basis-data/def2-svp-rifit.json"), "utf8"));
  const fitted = checkForce({...closedLiH, auxiliaryData: packBasis(fittingBasis, closedLiH.numbers).data}, df.name, 3e-6);
  // PySCF DF-RCCSD(T) with exact RHF and the same published RIFIT shell data.
  assert.ok(Math.abs(fitted.energy - (-7.882302644514808)) < 5e-8);
  assert.ok(Math.abs(fitted.diagnostics.correlation.triples - (-8.436828609331328e-6)) < 1e-9);
  assert.ok(Math.abs(fitted.forces[5] - (-0.008583786785809622)) < 4e-7);
}

// The original unavailable inventory includes aliases. Check actual jobs for
// both spin variants, not just the catalog flag; finite differences are oracles only.
const inventory = [
  "b3lyp-mcm1", "b3lyp-mcm2", "b3lyp5", "b3lyps", "b3p86-nwchem", "b3p86", "b3p86g", "b3p86v5",
  "b3pw91", "b5050lyp", "b97m-v", "bhandh", "cam-b3lyp-d4(bj-eeq-atm)", "cam-b3lyp",
  "cam-qtp-00", "cam-qtp-01", "cam-qtp-02", "cam_b3lyp-d4(bj-eeq-atm)", "cam_b3lyp",
  "camb3lyp-d4(bj-eeq-atm)", "camb3lyp", "camh-b3lyp", "gas22", "kmlyp", "lc-qtp", "mcam-b3lyp",
  "opb3lyp", "qtp17", "rcam-b3lyp", "revb3lyp", "tuned-cam-b3lyp", "wb97", "wb97-d4(bj-eeq-atm)",
  "wb97x", "wb97x-d", "wb97x-d3", "wb97x-d4(bj-eeq-atm)", "wb97x-v", "x3lyp", "x3lyp-d4(bj-eeq-atm)",
  "x3lyp5", "x3lypg", "x3lypg-d4(bj-eeq-atm)", "b3lyp3", "mb3lyp-rc04", "m06-2x", "mn15",
];
const audited = [];
let checked = 0;
const nonlocalMethods = new Set(["b97m-v", "wb97x-v", "gas22"]);
for (const method of inventory) {
  // VV10 integrates pairs of grid points. The independent LiH reference is
  // covered natively; a small hydrogen grid keeps the WASM smoke test bounded.
  const nonlocal = nonlocalMethods.has(method);
  const jobs = nonlocal ? [dihydrogen, hydrogenCation] : [closedLiH, lih];
  for (const [index, job] of jobs.entries()) {
    const suffix = index === 0 ? "rks" : "uks";
    const entry = chooseMethod(methods.get(method), job.multiplicity);
    if (!fullNativeCatalog && !(entry?.cpu && entry.forces)) continue;
    try {
      assert.ok(entry?.cpu && entry.dft && entry.forces, `${method}-${suffix}: catalog availability`);
      checkForce({...job, grid: nonlocal ? 0 : 2}, entry.name, 3e-5);
      checked++;
    } catch (error) {
      audited.push(`${method}-${suffix}: ${error.message}`);
    }
  }
}
assert.deepEqual(audited, [], "all selected named DFT method/spin aliases have working analytic forces");
console.log(`Executed analytic forces for ${checked} DFT method/spin selectors`);

// dftd4 3.7.0, BJ/EEQ/ATM: water and LiH+ (H2+ for SCAN-UKS).
// Subtract the unchanged electronic endpoint to isolate the newly composed D4 term.
for (const [method, restricted, unrestricted] of [
  ["blyp", -4.717269788201e-4, -1.866464068017e-4],
  ["pw91", -1.565135915816e-4, -6.224729170884e-5],
  ["r2scan0", -5.157551264626e-5, -2.005561725774e-5],
  ["r2scan50", -5.591265233191e-5, -2.253931353897e-5],
  ["r2scanh", -4.730995479168e-5, -1.800128623327e-5],
  ["rscan", -5.426342245838e-5, -2.063688836347e-5],
  ["scan", -2.565295046772e-5, -1.094869680504e-6],
]) {
  // Bare SCAN-UKS does not converge for the LiH+ test geometry at this grid.
  const openShell = method === "scan" ? {...dihydrogen, charge: 1, multiplicity: 2} : lih;
  for (const [input, spin, expected] of [[model, "rks", restricted], [openShell, "uks", unrestricted]]) {
    const job = {...input, withForces: false, grid: 3};
    const correctedMethod = `${method}-d4(bj-eeq-atm)-${spin}`;
    const entry = chooseMethod(methods.get(`${method}-d4(bj-eeq-atm)`), job.multiplicity);
    assert.equal(entry?.name, correctedMethod);
    if (!entry.cpu && !fullNativeCatalog) {
      assert.throws(() => execute(wasm, {...job, method: correctedMethod}), /unavailable/);
      continue;
    }
    assert.equal(entry.cpu, true);
    const base = execute(wasm, {...job, method: `${method}-${spin}`});
    const corrected = execute(wasm, {...job, method: correctedMethod});
    assert.ok(Math.abs(corrected.energy - base.energy - expected) < 2e-10, `${method}-D4 ${spin}`);
    assert.equal(corrected.iterations, base.iterations);
    assert.equal(corrected.diagnostics.ks.fockBuilds, base.diagnostics.ks.fockBuilds);
  }
}

const lihUHF = {...lih, method: "uhf", withForces: true};
const uhf = execute(wasm, lihUHF);
assert.deepEqual(uhf.orbitals.channels.map(channel => channel.occupied), [2, 1]);
checkOrbital(lihUHF, uhf, 0, 1, -.80923028319,
  [-.040635812687, -.032970830598, -.081484975177, -.10536371701, -.014522561208, -.0017090776862, -.029146714232, -.018708604179], 2e-7);
checkOrbital(lihUHF, uhf, 1, 1, -.23080571520,
  [-.061248051162, -.057478384906, -.13943144231, -.19545344123, -.010305059338, .0041049883937, -.038971531826, -.029652544303], 2e-7);
const lihUKS = {...lih, method: "pbe-uks"};
const uks = execute(wasm, lihUKS);
assert.equal(orbitalRows(uks.orbitals, 0)[1].frontier, "HOMO");
assert.equal(orbitalRows(uks.orbitals, 1)[1].frontier, "LUMO");
checkOrbital(lihUKS, uks, 1, 1, -.28626407202,
  [-.070218994267, -.070198834009, -.16135799463, -.23142878528, -.010852962637, .0020560734485, -.044256491742, -.037591907191], 1e-5);

// Verify P0 electronic properties (dipole, Mulliken/Lowdin charges, Mayer bond orders,
// density & spin density sampling, and exact analytic ESP on closed- and open-shell systems).
assert.ok(uks.properties, "UKS must emit electronic properties");
assert.equal(uks.properties.mullikenSpin?.length, 2);
const uksSpinSum = uks.properties.mullikenSpin.reduce((a, b) => a + b, 0);
assert.ok(Math.abs(uksSpinSum - 1.0) < 1e-10, `LiH+ doublet spin sum = ${uksSpinSum}`);
const uksChargeSum = uks.properties.mullikenCharges.reduce((a, b) => a + b, 0);
assert.ok(Math.abs(uksChargeSum - 1.0) < 1e-10, `LiH+ Mulliken charge sum = ${uksChargeSum}`);
assert.equal(uks.properties.originDependent, true);
assert.equal(uks.properties.canSampleSpinDensity, true);
const spinGrid = sampleDensity(wasm, lihUKS, 1, probeGrid);
assert.ok(spinGrid.maximum > 0 || spinGrid.minimum < 0, "open-shell spin density must be nonzero");

// Verify stability guards fail closed on unsupported ROHF/ROKS and C-PCM references
// while canonical gas-phase RKS/UKS stability remains operational.
const uksStab = checkWavefunctionStability(wasm);
assert.equal(uksStab.kind, "uks");
assert.ok(Number.isFinite(uksStab.internal?.lowestEigenvalue));
execute(wasm, {...lih, method: "uhf", restrictedOpen: true, withForces: false});
assert.throws(() => checkWavefunctionStability(wasm), /ROHF\/ROKS/);
execute(wasm, {...dihydrogen, method: "pbe-rks", withForces: false,
  solvation: {active: true, id: "water", dielectric: 78.3553}});
assert.throws(() => checkWavefunctionStability(wasm), /gas-phase|C-PCM/);
execute(wasm, {...dihydrogen, method: "pbe-rks", withForces: false});
const rksStab = checkWavefunctionStability(wasm);
assert.equal(rksStab.kind, "rks");
assert.equal(rksStab.internal?.status, "stable");

// Restricted open-shell (ROKS) exact 1-electron parity (H2+, n_alpha=1, n_beta=0):
// For a 1-electron doublet, ROKS and UKS share the exact same spatial orbital and must
// match to tight precision for both GGA (pbe) and meta-GGA (r2scan, verifying V_tau).
const h2Plus = {...dihydrogen, basis: "def2-svp", charge: 1, multiplicity: 2, grid: 3, withForces: false};
for (const method of ["pbe-uks", "r2scan-uks"]) {
  const uksRef = execute(wasm, {...h2Plus, method, restrictedOpen: false});
  const roksRun = execute(wasm, {...h2Plus, method, restrictedOpen: true});
  assert.ok(Math.abs(roksRun.energy - uksRef.energy) < 1e-8,
    `H2+ ${method} ROKS (${roksRun.energy}) must match UKS (${uksRef.energy})`);
  assert.ok(roksRun.properties && Math.abs(roksRun.properties.spinContamination) < 1e-10,
    `H2+ ${method} ROKS must be spin-pure`);
}

const waterPropsRun = execute(wasm, {...model, method: "rhf", basis: "6-31G(d,p)", withForces: false,
  basisData: packBasis(presets.get("6-31g-dp"), model.numbers).data});
const wp = waterPropsRun.properties;
assert.ok(wp, "RHF/6-31G(d,p) water must emit electronic properties");
assert.equal(wp.originDependent, false);
// Independent PySCF 2.14.0 oracle for H2O RHF/6-31G(d,p) Cartesian (unit-normalized AOs, S_ii=1):
//   dipole = [0, -2.185565685, 0] D, Mulliken = [-0.673723601, +0.336861801, +0.336861801],
//   Lowdin = [-0.454582197, +0.227291098, +0.227291098], Mayer O-H = 0.882107451,
//   ESP([0,1.4,0], [-1.4,-1,0], [1.4,-1,0] A) = [-0.095745822, +0.143656083, +0.143656083] a.u.
assert.ok(Math.abs(wp.dipoleDebye[0]) < 1e-8 && Math.abs(wp.dipoleDebye[2]) < 1e-8, "C2v water dipole lies on y-axis");
assert.ok(Math.abs(wp.dipoleDebye[1] + 2.185565685) < 1e-5, `RHF/6-31G(d,p) dipole_y = ${wp.dipoleDebye[1]} D`);
assert.ok(Math.abs(wp.dipoleNormDebye - 2.185565685) < 1e-5, `RHF/6-31G(d,p) |dipole| = ${wp.dipoleNormDebye} D`);
assert.ok(Math.abs(wp.mullikenCharges.reduce((a, b) => a + b, 0)) < 1e-10, "neutral Mulliken charge conservation");
assert.ok(Math.abs(wp.lowdinCharges.reduce((a, b) => a + b, 0)) < 1e-10, "neutral Lowdin charge conservation");
assert.ok(Math.abs(wp.mullikenCharges[0] + 0.673723601) < 1e-5, `O Mulliken = ${wp.mullikenCharges[0]}`);
assert.ok(Math.abs(wp.lowdinCharges[0] + 0.454582197) < 1e-5, `O Lowdin = ${wp.lowdinCharges[0]}`);
assert.ok(Math.abs(wp.mullikenCharges[1] - wp.mullikenCharges[2]) < 1e-10, "symmetric H Mulliken charges");
assert.ok(Math.abs(wp.lowdinCharges[1] - wp.lowdinCharges[2]) < 1e-10, "symmetric H Lowdin charges");
const ohBonds = wp.mayerBondOrders.filter(b => b.a === 0 && (b.b === 1 || b.b === 2));
assert.equal(ohBonds.length, 2);
assert.ok(ohBonds.every(b => Math.abs(b.order - 0.882107451) < 1e-5), `O-H Mayer bond orders: ${JSON.stringify(ohBonds)}`);
const waterRho = sampleDensity(wasm, model, 0, {origin: [-1.5, -1.5, -1.5], step: 0.5, sizes: [7, 7, 7]});
assert.ok(waterRho.minimum >= 0 && waterRho.maximum > 0.1, "electron density must be nonnegative and peaked");
const espProbePts = new Float64Array([0.0, 1.4, 0.0, -1.4, -1.0, 0.0, 1.4, -1.0, 0.0]);
const espProbe = evaluateEspPoints(wasm, espProbePts);
assert.ok(Math.abs(espProbe[0] + 0.095745822) < 1e-6, `Cartesian ESP O lone pair = ${espProbe[0]}`);
assert.ok(Math.abs(espProbe[1] - 0.143656083) < 1e-6, `Cartesian ESP H1 = ${espProbe[1]}`);
assert.ok(Math.abs(espProbe[1] - espProbe[2]) < 1e-10, "C2v symmetric ESP probes must match");
// Also verify real-spherical cc-pVDZ dipole and Hermite ESP against PySCF 2.14.0 oracle.
const waterSphRun = execute(wasm, {...model, method: "rhf", basis: "cc-pVDZ", withForces: false,
  basisData: packBasis(presets.get("cc-pvdz"), model.numbers).data});
assert.ok(Math.abs(waterSphRun.properties.dipoleDebye[1] + 2.057360877) < 1e-5,
  `cc-pVDZ spherical dipole_y = ${waterSphRun.properties.dipoleDebye[1]} D`);
const espSph = evaluateEspPoints(wasm, espProbePts);
assert.ok(Math.abs(espSph[0] + 0.093819822) < 1e-6, `Spherical ESP O lone pair = ${espSph[0]}`);
assert.ok(Math.abs(espSph[1] - 0.139945461) < 1e-6, `Spherical ESP H1 = ${espSph[1]}`);
assert.ok(Math.abs(espSph[1] - espSph[2]) < 1e-10, "Spherical symmetric ESP probes must match");

const finalH2 = execute(wasm, {...initialH2, optimize: true});
const finalSample = sampleOrbital(wasm, {...initialH2, coordinates: finalH2.coordinates}, 0, 1, probeGrid);
execute(wasm, {...initialH2, coordinates: finalH2.coordinates});
const replay = sampleOrbital(wasm, {...initialH2, coordinates: finalH2.coordinates}, 0, 1, probeGrid);
assert.deepEqual(finalSample.values, replay.values, "retained orbitals belong to the final accepted geometry");
assert.throws(() => execute(wasm, {...model, method: "rhf", multiplicity: 3}));
assert.throws(() => sampleOrbital(wasm, dihydrogen, 0, 0, probeGrid), /No orbital volume/);

const field = exampleOrbital();
const pointCloud = surfacePoints(field, field.maximum * .4);
assert.ok(pointCloud.length > 0 && pointCloud.includes(1) && pointCloud.includes(-1));
const mesh = extractIsosurface(field, field.maximum * .4);
assert.ok(mesh.positive.vertexCount > 0 && mesh.positive.vertexCount % 3 === 0);
assert.ok(mesh.negative.vertexCount > 0 && mesh.negative.vertexCount % 3 === 0);
for (let i = 0; i < mesh.positive.vertexCount; ++i) {
  const nx = mesh.positive.normals[3 * i], ny = mesh.positive.normals[3 * i + 1], nz = mesh.positive.normals[3 * i + 2];
  assert.ok(Math.abs(Math.hypot(nx, ny, nz) - 1) < 1e-5, "isosurface vertex normal must be unit length");
}
const fixture = "field\ncomment\n1 0 0 0\n2 1 0 0\n2 0 1 0\n2 0 0 1\n1 0 0 0 0\n0 0 0 0 1 1 1 1";
assert.equal(surfacePoints(parseCube(fixture), .5).length, 4 * 4);
assert.throws(() => parseCube(fixture.slice(0, -2)));
console.log(`WASM molecular methods, forces, optimization, canonical orbitals, Cube and Marching-Tetrahedra tests passed (${wasm._gqc_web_thread_count?.() ?? 1}T)`);
if ((wasm._gqc_web_thread_count?.() ?? 1) > 1) process.exit(0);
