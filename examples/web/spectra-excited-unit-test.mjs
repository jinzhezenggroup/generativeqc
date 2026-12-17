import assert from "node:assert/strict";
import path from "node:path";
import {pathToFileURL} from "node:url";
import {
  availableNmrNuclei,
  computeEcdCurve,
  computeNmrCurve,
  computeRamanCurve,
  computeUvVisCurve,
  formatMoOffset,
  formatTransitionSummary,
  renderEcdSvg,
  renderNmrSvg,
  renderRamanSvg,
  renderUvVisSvg,
} from "./spectra-excited.mjs";
import {execute, runNmr, runPolarizability, runRaman, runTddft, sampleNto} from "./engine.mjs";

// --- 1. Pure JS unit tests ---
assert.equal(formatMoOffset(4, 5, false), "HOMO");
assert.equal(formatMoOffset(3, 5, false), "HOMO−1");
assert.equal(formatMoOffset(0, 5, true), "LUMO");
assert.equal(formatMoOffset(2, 5, true), "LUMO+2");
assert.equal(
  formatTransitionSummary([{occ: 4, virt: 0, weight: 0.942}, {occ: 3, virt: 1, weight: 0.051}], 5),
  "HOMO → LUMO (94.2%), HOMO−1 → LUMO+1 (5.1%)",
);

const mockStates = [
  {index: 1, energyEv: 3.93, wavelengthNm: 315.48, oscillatorStrength: 0.0001, rotatoryStrengthCgs40: -12.4},
  {index: 2, energyEv: 7.58, wavelengthNm: 163.57, oscillatorStrength: 0.137, rotatoryStrengthCgs40: 18.2},
];
const uvNm = computeUvVisCurve(mockStates, {fwhmEv: 0.4, xAxis: "nm"});
assert.equal(uvNm.xs.length, 320);
assert(uvNm.yMax > 1000, `expected realistic molar absorptivity, got ${uvNm.yMax}`);
assert(renderUvVisSvg(uvNm).includes("<svg") && renderUvVisSvg(uvNm).includes("<polyline"));

const uvEv = computeUvVisCurve(mockStates, {fwhmEv: 0.4, xAxis: "ev", lineShape: "lorentzian"});
assert(uvEv.yMax > 1000);
assert(renderUvVisSvg(uvEv).includes("eV"));

const ecd = computeEcdCurve(mockStates, {fwhmEv: 0.4, xAxis: "nm"});
assert(Math.min(...ecd.ys) < 0 && Math.max(...ecd.ys) > 0, "ECD must have both positive and negative lobes");
assert(renderEcdSvg(ecd).includes("ECD"));

const mockModes = [
  {frequencyCm1: 1620, ramanActivityAng4Amu: 12.5, depolarizationRatio: 0.35},
  {frequencyCm1: 3750, ramanActivityAng4Amu: 84.2, depolarizationRatio: 0.12},
];
const raman = computeRamanCurve(mockModes, {fwhmCm1: 25, points: 400});
assert(raman.yMax > 70, `expected Raman peak > 70, got ${raman.yMax}`);
assert(renderRamanSvg(mockModes, 1).includes("Raman"));

const mockNmr = [
  {atomIndex: 0, atomicNumber: 6, isotropicPpm: 190.8, shiftPpm: -2.3},
  {atomIndex: 1, atomicNumber: 1, isotropicPpm: 29.0, shiftPpm: 0.2},
  {atomIndex: 2, atomicNumber: 1, isotropicPpm: 24.9, shiftPpm: 4.3},
];
assert.deepEqual(availableNmrNuclei(mockNmr).map(n => n.id), ["1H", "13C"]);
const nmr1H = computeNmrCurve(mockNmr, {nucleus: "1H", useShift: true});
assert(nmr1H.xs[0] > nmr1H.xs[nmr1H.xs.length - 1], "NMR x-axis must run downfield-to-upfield (reversed)");
assert(renderNmrSvg(nmr1H).includes("¹H NMR"));

console.log("Spectra/Excited pure JS unit tests passed.");

// --- 2. Live WASM First-Principles Scientific Oracles (verified against PySCF 2.14.0) ---
const siteArg = process.argv[2];
if (!siteArg) process.exit(0);

const siteDir = path.resolve(siteArg);
const {default: createModule} = await import(pathToFileURL(path.join(siteDir, "generativeqc_web_mt.mjs")).href);
const module = await createModule();

try {
  // === Oracle 1: H2 / STO-3G exact CIS & TDHF RPA vs PySCF 2.14.0 ===
  const h2Job = {
    numbers: [1, 1],
    coordinates: [0, 0, 0, 0, 0, 0.74],
    charge: 0,
    multiplicity: 1,
    method: "rhf",
    basis: "sto-3g",
    grid: 3,
    withForces: false,
    optimize: false,
  };
  execute(module, h2Job);
  const h2CisS = runTddft(module, {nRoots: 1, rpa: false, triplet: false});
  const h2CisT = runTddft(module, {nRoots: 1, rpa: false, triplet: true});
  const h2RpaS = runTddft(module, {nRoots: 1, rpa: true, triplet: false});
  assert(Math.abs(h2CisS.states[0].energyEv - 25.80746578) < 1e-4, `H2 CIS Singlet mismatch: ${h2CisS.states[0].energyEv}`);
  assert(Math.abs(h2CisS.states[0].oscillatorStrength - 1.09501172) < 1e-4, `H2 CIS f mismatch: ${h2CisS.states[0].oscillatorStrength}`);
  assert(Math.abs(h2CisT.states[0].energyEv - 15.94549003) < 1e-4, `H2 CIS Triplet mismatch: ${h2CisT.states[0].energyEv}`);
  assert(Math.abs(h2RpaS.states[0].energyEv - 25.33200838) < 1e-4, `H2 RPA Singlet mismatch: ${h2RpaS.states[0].energyEv}`);
  assert(Math.abs(h2RpaS.states[0].oscillatorStrength - 0.88578972) < 1e-4, `H2 RPA f mismatch: ${h2RpaS.states[0].oscillatorStrength}`);
  console.log(`Oracle 1 (H2/STO-3G CIS/RPA vs PySCF): CIS-S=${h2CisS.states[0].energyEv.toFixed(6)} eV (f=${h2CisS.states[0].oscillatorStrength.toFixed(6)}), CIS-T=${h2CisT.states[0].energyEv.toFixed(6)} eV, RPA-S=${h2RpaS.states[0].energyEv.toFixed(6)} eV (f=${h2RpaS.states[0].oscillatorStrength.toFixed(6)})`);

  // === Oracle 2: Formaldehyde H2CO / def2-svp (Cartesian) PBE & B3LYP TDA/RPA vs PySCF 2.14.0 ===
  const h2coBase = {
    numbers: [6, 8, 1, 1],
    coordinates: [0, 0, -0.527, 0, 0, 0.678, 0, 0.935, -1.115, 0, -0.935, -1.115],
    charge: 0,
    multiplicity: 1,
    basis: "def2-svp",
    grid: 3,
    withForces: false,
    optimize: false,
  };
  for (const [method, refTda, refRpa, refF2Tda, refF2Rpa] of [
    ["pbe-rks", [3.92943, 7.59512], [3.90905, 7.56194], 0.13657, 0.12242],
    ["b3lyp-rks", [4.02645, 8.25064], [4.00350, 8.21986], 0.15395, 0.13841],
  ]) {
    execute(module, {...h2coBase, method});
    const tda = runTddft(module, {nRoots: 4, rpa: false, triplet: false});
    const rpa = runTddft(module, {nRoots: 4, rpa: true, triplet: false});
    assert(tda.converged && rpa.converged, `H2CO ${method} did not converge`);
    assert(Math.abs(tda.states[0].energyEv - refTda[0]) < 1e-3, `H2CO ${method} TDA S1: ${tda.states[0].energyEv} vs ${refTda[0]}`);
    assert(tda.states[0].oscillatorStrength < 1e-5, `H2CO ${method} S1 n->pi* should be dark: f=${tda.states[0].oscillatorStrength}`);
    assert(Math.abs(tda.states[1].energyEv - refTda[1]) < 1e-3, `H2CO ${method} TDA S2: ${tda.states[1].energyEv} vs ${refTda[1]}`);
    assert(Math.abs(tda.states[1].oscillatorStrength - refF2Tda) < 1e-3, `H2CO ${method} TDA S2 f: ${tda.states[1].oscillatorStrength} vs ${refF2Tda}`);
    assert(Math.abs(rpa.states[0].energyEv - refRpa[0]) < 1e-3, `H2CO ${method} RPA S1: ${rpa.states[0].energyEv} vs ${refRpa[0]}`);
    assert(Math.abs(rpa.states[1].energyEv - refRpa[1]) < 1e-3, `H2CO ${method} RPA S2: ${rpa.states[1].energyEv} vs ${refRpa[1]}`);
    assert(Math.abs(rpa.states[1].oscillatorStrength - refF2Rpa) < 1e-3, `H2CO ${method} RPA S2 f: ${rpa.states[1].oscillatorStrength} vs ${refF2Rpa}`);
    // Verify NTO 3D sampling and Hole-Electron indices on S1!
    const s1 = rpa.states[0];
    assert(s1.ntoWeights[0] > 0.9, `expected dominant NTO weight on H2CO S1, got ${s1.ntoWeights[0]}`);
    assert(s1.holeElectron.sr > 0.1 && s1.holeElectron.sr <= 1.0, `invalid Sr=${s1.holeElectron.sr}`);
    assert(s1.holeElectron.dAngstrom >= 0 && s1.holeElectron.hAngstrom > 0.2);
    const holeCube = sampleNto(module, h2coBase, 0, 0, 0, {origin: [-2, -2, -2], step: 0.4, sizes: [12, 12, 12]});
    const elecCube = sampleNto(module, h2coBase, 0, 1, 0, {origin: [-2, -2, -2], step: 0.4, sizes: [12, 12, 12]});
    assert(holeCube.maximum > 0.05 && elecCube.maximum > 0.05);
    console.log(`Oracle 2 (H2CO/def2-svp ${method}): TDA=[${tda.states[0].energyEv.toFixed(4)}, ${tda.states[1].energyEv.toFixed(4)}] eV, RPA=[${rpa.states[0].energyEv.toFixed(4)}, ${rpa.states[1].energyEv.toFixed(4)}] eV (f2=${rpa.states[1].oscillatorStrength.toFixed(4)}), Sr=${s1.holeElectron.sr.toFixed(3)}, D=${s1.holeElectron.dAngstrom.toFixed(3)} Å, t=${s1.holeElectron.tAngstrom.toFixed(3)} Å`);
  }

  // === Oracle 3: Chiral H2O2 / def2-svp ECD Rotatory Strength + Enantiomer Mirror Inversion ===
  const h2o2Plus = {
    numbers: [8, 8, 1, 1],
    coordinates: [0, 0.715, -0.05, 0, -0.715, -0.05, 0.8, 0.88, 0.48, -0.8, -0.88, 0.48],
    charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 3, withForces: false, optimize: false,
  };
  const h2o2Mirror = {
    ...h2o2Plus,
    coordinates: h2o2Plus.coordinates.map((v, idx) => (idx % 3 === 0 ? -v : v)), // reflect x -> -x (exact enantiomer!)
  };
  execute(module, h2o2Plus);
  const ecdPlus = runTddft(module, {nRoots: 4, rpa: true, triplet: false});
  execute(module, h2o2Mirror);
  const ecdMirror = runTddft(module, {nRoots: 4, rpa: true, triplet: false});
  assert(Math.abs(ecdPlus.states[0].rotatoryStrengthCgs40 - (-6.8335)) < 0.05, `H2O2 S1 R_len mismatch: ${ecdPlus.states[0].rotatoryStrengthCgs40}`);
  for (let i = 0; i < 4; ++i) {
    assert(Math.abs(ecdPlus.states[i].energyEv - ecdMirror.states[i].energyEv) < 1e-5, "Enantiomer energies must match");
    assert(Math.abs(ecdPlus.states[i].rotatoryStrengthCgs40 + ecdMirror.states[i].rotatoryStrengthCgs40) < 1e-4,
      `Enantiomer ECD must invert sign: ${ecdPlus.states[i].rotatoryStrengthCgs40} vs ${ecdMirror.states[i].rotatoryStrengthCgs40}`);
  }
  console.log(`Oracle 3 (Chiral H2O2 ECD): R_plus=[${ecdPlus.states.map(s => s.rotatoryStrengthCgs40.toFixed(3)).join(", ")}] vs R_mirror=[${ecdMirror.states.map(s => s.rotatoryStrengthCgs40.toFixed(3)).join(", ")}] (10^-40 cgs)`);

  // === Oracle 4: Static Polarizability & Raman on H2O / def2-svp (Cartesian) vs PySCF 2.14.0 ===
  const h2oBase = {
    numbers: [8, 1, 1],
    coordinates: [0, 0, 0, 0, 0.757, 0.586, 0, -0.757, 0.586],
    charge: 0, multiplicity: 1, basis: "def2-svp", grid: 3, withForces: false, optimize: false,
  };
  for (const [method, refIso, tol] of [
    ["rhf", 4.926551, 1e-4],
    ["pbe-rks", 5.308859, 1e-4],
    ["b3lyp-rks", 5.216318, 1e-4],
  ]) {
    execute(module, {...h2oBase, method});
    const pol = runPolarizability(module);
    assert(pol.converged, `H2O ${method} polarizability did not converge`);
    assert(Math.abs(pol.isotropicBohr3 - refIso) < tol, `H2O ${method} alpha_iso=${pol.isotropicBohr3} vs PySCF ${refIso}`);
    for (let i = 0; i < 3; ++i) {
      assert(pol.tensorBohr3[i][i] > 0, "polarizability diagonal must be positive");
      for (let j = 0; j < 3; ++j)
        assert(Math.abs(pol.tensorBohr3[i][j] - pol.tensorBohr3[j][i]) < 1e-12, "polarizability tensor must be symmetric");
    }
    console.log(`Oracle 4a (H2O/def2-svp ${method} Polarizability): iso=${pol.isotropicBohr3.toFixed(6)} Bohr³ (PySCF=${refIso.toFixed(6)}), diag=[${pol.tensorBohr3.map((r, i) => r[i].toFixed(4)).join(", ")}]`);
  }

  // Raman activity check on H2O RHF/STO-3G (fast vibrational modes -> Raman)
  const h2oVibRes = execute(module, {
    ...h2oBase, method: "rhf", basis: "sto-3g", vibrationTemperature: 298.15,
  });
  const ramanRes = runRaman(module, {...h2oBase, method: "rhf", basis: "sto-3g"}, h2oVibRes.vibrations.modes);
  assert.equal(ramanRes.modes.length, 3);
  for (const m of ramanRes.modes) {
    assert(Number.isFinite(m.ramanActivityAng4Amu) && m.ramanActivityAng4Amu >= 0);
    assert(m.depolarizationRatio >= 0 && m.depolarizationRatio <= 6 / 7 + 1e-5);
  }
  assert(Math.max(...ramanRes.modes.map(m => m.ramanActivityAng4Amu)) > 1.0, "H2O symmetric stretch must be Raman active");
  console.log(`Oracle 4b (H2O/STO-3G Raman): activities=[${ramanRes.modes.map(m => m.ramanActivityAng4Amu.toFixed(2)).join(", ")}] Å⁴/amu, depol=[${ramanRes.modes.map(m => m.depolarizationRatio.toFixed(3)).join(", ")}]`);

  // === Oracle 5: Becke-IGAIM / CSGT NMR Shielding on H2, H2O, CH4, C2H4 (PBE/def2-svp) ===
  const nmrMols = {
    H2: {numbers: [1, 1], coordinates: [0, 0, 0, 0, 0, 0.74]},
    H2O: {numbers: [8, 1, 1], coordinates: [0, 0, 0, 0, 0.757, 0.586, 0, -0.757, 0.586]},
    CH4: {numbers: [6, 1, 1, 1, 1], coordinates: [0, 0, 0, 0.629, 0.629, 0.629, -0.629, -0.629, 0.629, -0.629, 0.629, -0.629, 0.629, -0.629, -0.629]},
    C2H4: {numbers: [6, 6, 1, 1, 1, 1], coordinates: [0, 0, 0.665, 0, 0, -0.665, 0, 0.923, 1.232, 0, -0.923, 1.232, 0, 0.923, -1.232, 0, -0.923, -1.232]},
  };
  const nmrOut = {};
  for (const [name, geom] of Object.entries(nmrMols)) {
    execute(module, {...geom, charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 3, withForces: false, optimize: false});
    const res = runNmr(module);
    nmrOut[name] = res;
    for (const a of res.atoms) {
      assert(a.diamagneticPpm > 0, `${name} atom ${a.atomIndex} dia shielding must be > 0`);
      assert(Number.isFinite(a.isotropicPpm) && Number.isFinite(a.paramagneticPpm));
    }
  }
  // Exact symmetry equivalence of all 4 H in CH4 and both H in H2O.
  const ch4H = nmrOut.CH4.atoms.slice(1).map(a => a.isotropicPpm);
  const ch4Spread = Math.max(...ch4H) - Math.min(...ch4H);
  assert(ch4Spread < 1e-4, `CH4 equivalent H spread too large: ${ch4Spread} ppm`);
  const h2oH = nmrOut.H2O.atoms.slice(1).map(a => a.isotropicPpm);
  assert(Math.abs(h2oH[0] - h2oH[1]) < 1e-4, "H2O equivalent H mismatch");
  // Physical 13C sp2 (C2H4) deshielding relative to sp3 (CH4): experimental ~125 ppm downfield!
  const cCh4 = nmrOut.CH4.atoms[0].isotropicPpm;
  const cC2h4 = nmrOut.C2H4.atoms[0].isotropicPpm;
  const deltaC = cCh4 - cC2h4;
  assert(deltaC > 110 && deltaC < 140, `13C C2H4 vs CH4 downfield shift out of physical range: ${deltaC.toFixed(2)} ppm`);
  // Physical 1H alkene (C2H4) deshielding relative to alkane (CH4): experimental ~5.1 ppm downfield!
  const hCh4 = nmrOut.CH4.atoms[1].isotropicPpm;
  const hC2h4 = nmrOut.C2H4.atoms[2].isotropicPpm;
  const deltaH = hCh4 - hC2h4;
  assert(deltaH > 3.0 && deltaH < 6.5, `1H C2H4 vs CH4 downfield shift out of physical range: ${deltaH.toFixed(2)} ppm`);
  console.log(`Oracle 5 (Becke-IGAIM/CSGT NMR): H2=${nmrOut.H2.atoms[0].isotropicPpm.toFixed(2)} ppm, CH4 C=${cCh4.toFixed(2)} / H=${hCh4.toFixed(2)} (spread=${ch4Spread.toExponential(1)}), C2H4 C=${cC2h4.toFixed(2)} / H=${hC2h4.toFixed(2)}, Δδ(13C)=+${deltaC.toFixed(2)} ppm, Δδ(1H)=+${deltaH.toFixed(2)} ppm`);

  console.log("ALL TD-DFT / UV-Vis / ECD / NTO / Polarizability / Raman / NMR live WASM oracles passed!");
} finally {
  module.PThread?.terminateAllThreads?.();
}
