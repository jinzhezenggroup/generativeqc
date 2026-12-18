import assert from "node:assert/strict";
import {
  ATM_PA,
  DEFAULT_GRIMME_B_AV,
  GAS_CONSTANT,
  KCAL_PER_KJ,
  computeInertiaData,
  computeTemperatureSweep,
  computeThermochemistry,
  formatThermoSweepCsv,
  grimmeDampingWeight,
  grimmeFreeRotorEntropy,
  parseTemperatureList,
  scaleVibrationalModes,
} from "./thermo.mjs";

function assertClose(actual, expected, tol = 1e-10, label = "") {
  assert.ok(
    Number.isFinite(actual) && Math.abs(actual - expected) <= tol * Math.max(1, Math.abs(expected)),
    `${label}: expected ${expected}, got ${actual} (diff=${Math.abs(actual - expected)})`,
  );
}

// 1. Exact RRHO parity against vibrations.hpp analytical formulas for H2O (nonlinear, C2v).
{
  const numbers = [8, 1, 1];
  const coordinates = [
    0.0, 0.0, 0.1173,
    0.0, 0.7572, -0.4692,
    0.0, -0.7572, -0.4692,
  ];
  const frequenciesCm1 = [1594.7, 3657.1, 3755.9];
  const inertia = computeInertiaData(numbers, coordinates);
  assert.equal(inertia.rotationCount, 3);
  assertClose(inertia.totalMassAmu, 18.015, 1e-12, "H2O total mass");

  const rrho = computeThermochemistry(
    {frequenciesCm1, numbers, coordinates, energyEh: -76.42, multiplicity: 1},
    {temperatureK: 298.15, pressurePa: ATM_PA, symmetryNumber: 1, mode: "rrho"},
  );
  // Independent textbook check for H2O ZPE = 0.5 * R * (hc/k) * sum(nu) / 1000.
  const expectedZpe = 0.5 * GAS_CONSTANT * 1.4387768775039338 * (1594.7 + 3657.1 + 3755.9) / 1000;
  assertClose(rrho.zpeKJMol, expectedZpe, 1e-12, "H2O ZPE");
  assertClose(rrho.transInternalKJMol, 1.5 * GAS_CONSTANT * 298.15 / 1000, 1e-12, "U_trans");
  assertClose(rrho.rotInternalKJMol, 1.5 * GAS_CONSTANT * 298.15 / 1000, 1e-12, "U_rot");
  assertClose(
    rrho.gibbsCorrectionKJMol,
    rrho.enthalpyCorrectionKJMol - 298.15 * rrho.totalEntropyJMolK / 1000,
    1e-12,
    "G = H - TS",
  );
  // H2O at 298.15 K, sigma=1: S_total ~ 194.5 J/(mol K) (with sigma=2: ~188.8 J/(mol K)).
  assert.ok(rrho.totalEntropyJMolK > 190 && rrho.totalEntropyJMolK < 200, `H2O S_tot=${rrho.totalEntropyJMolK}`);
  const rrhoSigma2 = computeThermochemistry(
    {frequenciesCm1, numbers, coordinates, energyEh: -76.42, multiplicity: 1},
    {temperatureK: 298.15, symmetryNumber: 2, mode: "rrho"},
  );
  assertClose(
    rrho.totalEntropyJMolK - rrhoSigma2.totalEntropyJMolK,
    GAS_CONSTANT * Math.log(2),
    1e-12,
    "symmetry number sigma=2 entropy shift",
  );
}

// 2. Linear molecule (CO2) & monoatomic (Ar) rotational DOF and thermodynamic consistency.
{
  const co2 = computeInertiaData([6, 8, 8], [0, 0, 0, 0, 0, 1.16, 0, 0, -1.16]);
  assert.equal(co2.rotationCount, 2);
  const co2Thermo = computeThermochemistry(
    {frequenciesCm1: [667, 667, 1333, 2349], numbers: [6, 8, 8], coordinates: [0, 0, 0, 0, 0, 1.16, 0, 0, -1.16]},
    {temperatureK: 298.15, mode: "rrho"},
  );
  assertClose(co2Thermo.rotInternalKJMol, GAS_CONSTANT * 298.15 / 1000, 1e-12, "linear U_rot = RT");

  const ar = computeThermochemistry(
    {frequenciesCm1: [], numbers: [18], coordinates: [0, 0, 0], multiplicity: 1},
    {temperatureK: 298.15, mode: "rrho"},
  );
  assertClose(ar.rotEntropyJMolK, 0, 1e-12, "monoatomic S_rot = 0");
  // Sackur-Tetrode for Ar at 298.15 K, 1 atm (101325 Pa): 154.737 J/(mol K)
  // (at 1 bar = 100000 Pa it is 154.846 J/(mol K), differing by R ln(1.01325) = 0.109).
  assert.ok(Math.abs(ar.transEntropyJMolK - 154.737) < 0.01, `Ar Sackur-Tetrode S=${ar.transEntropyJMolK}`);
}

// 3. Grimme (2012) qRRHO vs Truhlar (2011) vs RRHO on a flexible molecule with soft 15 cm^-1 mode.
{
  assertClose(grimmeDampingWeight(100, 100), 0.5, 1e-12, "Grimme w(omega0) = 0.5");
  assert.ok(grimmeDampingWeight(20, 100) < 0.002, "low freq approaches free rotor");
  assert.ok(grimmeDampingWeight(1000, 100) > 0.9998, "high freq approaches harmonic");

  const numbers = [6, 6, 1, 1, 1, 1];
  const coords = [
    0, 0, 0, 1.5, 0, 0,
    -0.5, 0.9, 0, -0.5, -0.9, 0,
    2.0, 0.9, 0, 2.0, -0.9, 0,
  ];
  const freqs = [-25.0, 15.0, 60.0, 500.0, 1400.0, 3000.0];
  const rrho = computeThermochemistry({frequenciesCm1: freqs, numbers, coordinates: coords}, {mode: "rrho"});
  const grimme = computeThermochemistry({frequenciesCm1: freqs, numbers, coordinates: coords}, {mode: "grimme", cutoffCm1: 100});
  const truhlar = computeThermochemistry({frequenciesCm1: freqs, numbers, coordinates: coords}, {mode: "truhlar", cutoffCm1: 100});

  assert.equal(rrho.imaginaryCount, 1);
  assert.equal(grimme.lowFreqCount, 2);
  // Both Grimme qRRHO and Truhlar damp the unphysical harmonic entropy divergence at 15 cm^-1.
  assert.ok(grimme.entropyJMolK < rrho.entropyJMolK, "Grimme S_vib < RRHO S_vib for soft modes");
  assert.ok(truhlar.entropyJMolK < rrho.entropyJMolK, "Truhlar S_vib < RRHO S_vib for soft modes");
  assert.ok(grimme.gibbsCorrectionKJMol > rrho.gibbsCorrectionKJMol, "Grimme raises G_corr when damping soft entropy");
  // Strict RRHO rejects imaginary modes when strictImaginary=true (matching vibrations.hpp).
  assert.equal(computeThermochemistry({frequenciesCm1: freqs, numbers, coordinates: coords}, {mode: "rrho", strictImaginary: true}), null);

  // Verify free-rotor formula monotonically decreases with higher frequency (smaller mu).
  assert.ok(
    grimmeFreeRotorEntropy(15, 298.15, DEFAULT_GRIMME_B_AV) >
    grimmeFreeRotorEntropy(200, 298.15, DEFAULT_GRIMME_B_AV),
  );
}

// 4. Frequency scale factor & standard-state 1 atm -> 1 mol/L (+1.8940 kcal/mol at 298.15 K).
{
  const input = {
    frequenciesCm1: [1600, 3650, 3750],
    numbers: [8, 1, 1],
    coordinates: [0, 0, 0, 0, 0.75, 0.58, 0, -0.75, 0.58],
    energyEh: -76.35,
  };
  const unscaled = computeThermochemistry(input, {scaleFactor: 1.0, standardState: "gas1atm"});
  const scaled = computeThermochemistry(input, {scaleFactor: 0.965, standardState: "gas1atm"});
  assertClose(scaled.zpeKJMol, unscaled.zpeKJMol * 0.965, 1e-12, "ZPE scales linearly");

  const sol1M = computeThermochemistry(input, {scaleFactor: 1.0, standardState: "sol1M", temperatureK: 298.15});
  const deltaGKcal = (sol1M.gibbsCorrectionKJMol - unscaled.gibbsCorrectionKJMol) * KCAL_PER_KJ;
  const expectedDeltaGKcal = (GAS_CONSTANT * 298.15 * Math.log((1000 * GAS_CONSTANT * 298.15) / 101325)) / 4184;
  assertClose(deltaGKcal, expectedDeltaGKcal, 1e-12, "1 atm -> 1 mol/L exact ΔG correction at 298.15 K");
  assertClose(deltaGKcal, 1.8943, 1e-3, "1 atm -> 1 mol/L ≈ +1.894 kcal/mol at 298.15 K");
  assertClose(sol1M.enthalpyCorrectionKJMol, unscaled.enthalpyCorrectionKJMol, 1e-12, "H_corr unchanged by concentration state");

  const scaledModes = scaleVibrationalModes([{frequencyCm1: 1000, irIntensityKmMol: 50}], 0.96);
  assertClose(scaledModes[0].frequencyCm1, 960, 1e-12, "mode scaling");
}

// 5. Multi-temperature sweep & CSV export.
{
  const temps = parseTemperatureList("473.15, 298.15, 323.15, 298.15; 373.15");
  assert.deepEqual(temps, [298.15, 323.15, 373.15, 473.15]);
  const rows = computeTemperatureSweep(
    {
      frequenciesCm1: [1594.7, 3657.1, 3755.9],
      numbers: [8, 1, 1],
      coordinates: [0, 0, 0.1173, 0, 0.7572, -0.4692, 0, -0.7572, -0.4692],
      energyEh: -76.42,
    },
    temps,
    {mode: "grimme", cutoffCm1: 100, scaleFactor: 0.98, standardState: "sol1M"},
  );
  assert.equal(rows.length, 4);
  for (let i = 1; i < rows.length; ++i) {
    assert.ok(rows[i].totalEntropyJMolK > rows[i - 1].totalEntropyJMolK, "S increases with T");
    assert.ok(rows[i].gibbsCorrectionKJMol < rows[i - 1].gibbsCorrectionKJMol, "G_corr decreases with T");
  }
  const csv = formatThermoSweepCsv(rows);
  const csvLines = csv.trim().split("\n");
  assert.equal(csvLines.length, 5);
  assert.match(csvLines[0], /^T_K,Mode,ScaleFactor/);
  assert.match(csvLines[1], /^298\.15,grimme,0\.9800,100\.0,sol1M/);
}

// 6. Rotational symmetry number resolution (options override > input.symmetryNumber > 1)
//    and exact RT ln(sigma) Gibbs free-energy shifts at 298.15 K.
{
  const baseInput = {
    frequenciesCm1: [1594.7, 3657.1, 3755.9],
    numbers: [8, 1, 1],
    coordinates: [0, 0, 0.1173, 0, 0.7572, -0.4692, 0, -0.7572, -0.4692],
    energyEh: -76.42,
    multiplicity: 1,
  };
  const refSigma1 = computeThermochemistry(baseInput, {temperatureK: 298.15, mode: "rrho"});
  assert.equal(refSigma1.symmetryNumber, 1);

  // Verify exact RT ln(sigma) shift for H2O (2), NH3 (3), CH4/C6H6 (12), SF6 (24), C60 (60).
  const expectedShifts = [
    {sigma: 2, approxKj: 1.718},
    {sigma: 3, approxKj: 2.723},
    {sigma: 12, approxKj: 6.161},
    {sigma: 24, approxKj: 7.879},
    {sigma: 60, approxKj: 10.151},
  ];
  for (const {sigma, approxKj} of expectedShifts) {
    const viaInput = computeThermochemistry({...baseInput, symmetryNumber: sigma}, {temperatureK: 298.15, mode: "rrho"});
    assert.equal(viaInput.symmetryNumber, sigma);
    const dG = viaInput.gibbsCorrectionKJMol - refSigma1.gibbsCorrectionKJMol;
    const exactShift = (GAS_CONSTANT * 298.15 * Math.log(sigma)) / 1000.0;
    assertClose(dG, exactShift, 1e-12, `input.symmetryNumber=${sigma} exact RT ln(sigma)`);
    assert.ok(Math.abs(dG - approxKj) < 0.002, `sigma=${sigma} shift ${dG} kJ/mol ~= ${approxKj}`);
    assertClose(
      refSigma1.rotEntropyJMolK - viaInput.rotEntropyJMolK,
      GAS_CONSTANT * Math.log(sigma),
      1e-12,
      `sigma=${sigma} rotational entropy shift`,
    );
  }

  // options.symmetryNumber takes override precedence over input.symmetryNumber.
  const overridden = computeThermochemistry(
    {...baseInput, symmetryNumber: 12},
    {temperatureK: 298.15, mode: "rrho", symmetryNumber: 2},
  );
  assert.equal(overridden.symmetryNumber, 2);
  assertClose(
    overridden.gibbsCorrectionKJMol - refSigma1.gibbsCorrectionKJMol,
    (GAS_CONSTANT * 298.15 * Math.log(2)) / 1000.0,
    1e-12,
    "options.symmetryNumber overrides input.symmetryNumber",
  );

  // Linear CO2 (D∞h, sigma=2) also applies exact RT ln(2) shift.
  const co2Base = {
    frequenciesCm1: [667, 667, 1333, 2349],
    numbers: [6, 8, 8],
    coordinates: [0, 0, 0, 0, 0, 1.16, 0, 0, -1.16],
  };
  const co2S1 = computeThermochemistry(co2Base, {temperatureK: 298.15, symmetryNumber: 1});
  const co2S2 = computeThermochemistry({...co2Base, symmetryNumber: 2}, {temperatureK: 298.15});
  assert.equal(co2S2.symmetryNumber, 2);
  assertClose(
    co2S2.gibbsCorrectionKJMol - co2S1.gibbsCorrectionKJMol,
    (GAS_CONSTANT * 298.15 * Math.log(2)) / 1000.0,
    1e-12,
    "linear CO2 sigma=2 RT ln(2)",
  );

  // computeTemperatureSweep forwards options.symmetryNumber and respects input.symmetryNumber fallback.
  const sweepFromInput = computeTemperatureSweep({...baseInput, symmetryNumber: 6}, [298.15, 400.0], {mode: "rrho"});
  assert.deepEqual(sweepFromInput.map(r => r.symmetryNumber), [6, 6]);
  const sweepOverride = computeTemperatureSweep({...baseInput, symmetryNumber: 6}, [298.15, 400.0], {
    mode: "rrho",
    symmetryNumber: 3,
  });
  assert.deepEqual(sweepOverride.map(r => r.symmetryNumber), [3, 3]);
}

console.log("thermo-unit-test: all assertions passed");
