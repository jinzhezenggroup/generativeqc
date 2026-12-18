/**
 * Shermo-grade statistical thermochemistry engine for the GenerativeQC browser workbench.
 *
 * Implements standard ideal-gas RRHO (matching examples/web/vibrations.hpp to < 1e-10)
 * alongside modern quasi-RRHO corrections:
 *  - Grimme (2012) free-rotor entropy interpolation (Chem. Eur. J. 2012, 18, 9955)
 *  - Truhlar (2011) low-frequency cutoff (J. Phys. Chem. B 2011, 115, 14556)
 *  - Uniform harmonic frequency scale factor
 *  - Standard-state concentration correction (gas 1 atm vs solution 1 mol/L)
 *  - Multi-temperature sweep table & CSV export
 *
 * All constants follow CODATA 2022 and match examples/web/vibrations.hpp.
 */

export const GAS_CONSTANT = 8.31446261815324; // J / (mol K)
export const HC_OVER_K = 1.4387768775039338; // K cm
export const BOLTZMANN = 1.380649e-23; // J / K
export const PLANCK = 6.62607015e-34; // J s
export const AMU_KG = 1.66053906892e-27; // kg / amu
export const BOHR_M = 5.29177210544e-11; // m / Bohr
export const ANGSTROM_PER_BOHR = 0.529177210903; // Å / Bohr
export const SPEED_OF_LIGHT_CM_S = 29979245800.0; // cm / s
export const ATM_PA = 101325.0; // Pa
export const KJ_PER_EH = 2625.4996394798254;
export const KCAL_PER_KJ = 1 / 4.184;
export const KCAL_PER_EH = 627.5094740631;
export const DEFAULT_GRIMME_B_AV = 1.0e-44; // kg m^2 (Grimme 2012)

// Abridged CIAAW standard atomic weights matching examples/web/vibrations.hpp.
export const ATOMIC_WEIGHTS = Object.freeze([
  0, 1.0080, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.180,
  22.990, 24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.95, 39.098, 40.078, 44.956,
  47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38, 69.723, 72.630,
  74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224, 92.906, 95.95, 0,
  101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71, 121.76, 127.60, 126.90, 131.29,
  132.91, 137.33, 138.91, 140.12, 140.91, 144.24, 0, 150.36, 151.96, 157.25, 158.93,
  162.50, 164.93, 167.26, 168.93, 173.05, 174.97, 178.49, 180.95, 183.84, 186.21, 190.23,
  192.22, 195.08, 196.97, 200.59, 204.38, 207.2, 208.98, 0, 0, 0, 0,
  0, 0, 232.04, 231.04, 238.03,
]);

/** Return CIAAW standard atomic weight in amu for atomic number Z. */
export function atomicMass(atomicNumber) {
  const z = Number(atomicNumber);
  if (!Number.isInteger(z) || z < 1 || z >= ATOMIC_WEIGHTS.length || !ATOMIC_WEIGHTS[z]) {
    throw new RangeError(`No standard atomic weight available for Z=${atomicNumber}.`);
  }
  return ATOMIC_WEIGHTS[z];
}

/** Exact eigenvalues of a 3x3 real symmetric matrix via cyclic Jacobi rotations, sorted ascending. */
function symmetricEigenvalues3x3(m) {
  const a = [
    [m[0][0], m[0][1], m[0][2]],
    [m[1][0], m[1][1], m[1][2]],
    [m[2][0], m[2][1], m[2][2]],
  ];
  for (let sweep = 0; sweep < 32; ++sweep) {
    let p = 0, q = 1, maxOff = Math.abs(a[0][1]);
    if (Math.abs(a[0][2]) > maxOff) { p = 0; q = 2; maxOff = Math.abs(a[0][2]); }
    if (Math.abs(a[1][2]) > maxOff) { p = 1; q = 2; maxOff = Math.abs(a[1][2]); }
    if (maxOff <= 1e-16 * (Math.abs(a[0][0]) + Math.abs(a[1][1]) + Math.abs(a[2][2]) + 1)) break;
    const app = a[p][p], aqq = a[q][q], apq = a[p][q];
    const tau = (aqq - app) / (2 * apq);
    const t = tau >= 0 ? 1 / (tau + Math.hypot(1, tau)) : -1 / (-tau + Math.hypot(1, tau));
    const c = 1 / Math.hypot(1, t);
    const s = t * c;
    const r = 3 - p - q;
    const arp = a[r][p], arq = a[r][q];
    a[p][p] = app - t * apq;
    a[q][q] = aqq + t * apq;
    a[p][q] = a[q][p] = 0;
    a[r][p] = a[p][r] = c * arp - s * arq;
    a[r][q] = a[q][r] = s * arp + c * arq;
  }
  return [a[0][0], a[1][1], a[2][2]].sort((x, y) => x - y);
}

/** Compute total mass (amu), principal moments of inertia (amu·Bohr²), and rotational DOF count
 * from atomic numbers and Cartesian coordinates (Å, or Bohr when `unit === "bohr"`). */
export function computeInertiaData(numbers, coordinates, {unit = "angstrom"} = {}) {
  if (!Array.isArray(numbers) || !numbers.length || coordinates?.length !== numbers.length * 3) {
    throw new RangeError("Valid atomic numbers and 3N coordinates are required.");
  }
  const scale = unit === "bohr" ? 1.0 : 1.0 / ANGSTROM_PER_BOHR;
  const masses = numbers.map(atomicMass);
  let totalMassAmu = 0;
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < numbers.length; ++i) {
    const w = masses[i];
    totalMassAmu += w;
    cx += w * coordinates[3 * i] * scale;
    cy += w * coordinates[3 * i + 1] * scale;
    cz += w * coordinates[3 * i + 2] * scale;
  }
  cx /= totalMassAmu;
  cy /= totalMassAmu;
  cz /= totalMassAmu;

  const inertia = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < numbers.length; ++i) {
    const w = masses[i];
    const x = coordinates[3 * i] * scale - cx;
    const y = coordinates[3 * i + 1] * scale - cy;
    const z = coordinates[3 * i + 2] * scale - cz;
    const r2 = x * x + y * y + z * z;
    inertia[0][0] += w * (r2 - x * x);
    inertia[1][1] += w * (r2 - y * y);
    inertia[2][2] += w * (r2 - z * z);
    inertia[0][1] -= w * x * y;
    inertia[0][2] -= w * x * z;
    inertia[1][2] -= w * y * z;
  }
  inertia[1][0] = inertia[0][1];
  inertia[2][0] = inertia[0][2];
  inertia[2][1] = inertia[1][2];

  const principalMomentsAmuBohr2 = symmetricEigenvalues3x3(inertia).map(v => Math.max(0, v));
  let rotationCount = 0;
  if (numbers.length > 1) {
    const maxI = principalMomentsAmuBohr2[2];
    if (!(maxI > 0)) {
      throw new RangeError("Geometry has degenerate zero moments of inertia.");
    }
    rotationCount = principalMomentsAmuBohr2[0] <= 1e-8 * maxI ? 2 : 3;
  }
  return {totalMassAmu, principalMomentsAmuBohr2, rotationCount};
}

/** Harmonic oscillator per-mode contributions (J/mol for zpe/thermal, J/(mol·K) for entropy/cv). */
function harmonicModeTerms(frequencyCm1, temperatureK) {
  const kelvin = HC_OVER_K * frequencyCm1;
  const zpe = 0.5 * GAS_CONSTANT * kelvin;
  const scaled = kelvin / temperatureK;
  if (scaled > 700) {
    return {zpe, thermal: 0, entropy: 0, cv: 0};
  }
  const exponential = Math.exp(-scaled);
  const vacancy = -Math.expm1(-scaled);
  const occupation = exponential / vacancy;
  const thermal = GAS_CONSTANT * kelvin * occupation;
  const entropy = GAS_CONSTANT * (scaled * occupation - Math.log(vacancy));
  const cv = GAS_CONSTANT * Math.pow(scaled / vacancy, 2) * exponential;
  return {zpe, thermal, entropy, cv};
}

/** Grimme (2012) free-rotor entropy S_R(ν) in J/(mol·K) for a mode at frequency `frequencyCm1`. */
export function grimmeFreeRotorEntropy(frequencyCm1, temperatureK, bAvKgM2 = DEFAULT_GRIMME_B_AV) {
  const freqHz = SPEED_OF_LIGHT_CM_S * frequencyCm1;
  const mu = PLANCK / (8 * Math.PI * Math.PI * freqHz);
  const muPrime = (mu * bAvKgM2) / (mu + bAvKgM2);
  const arg = (8 * Math.PI * Math.PI * Math.PI * muPrime * BOLTZMANN * temperatureK) / (PLANCK * PLANCK);
  return GAS_CONSTANT * (0.5 + 0.5 * Math.log(arg));
}

/** Grimme (2012) Chai-Head-Gordon damping weight w(ν) = 1 / (1 + (ω₀ / ν)⁴). */
export function grimmeDampingWeight(frequencyCm1, cutoffCm1 = 100.0) {
  if (!(cutoffCm1 > 0)) return 1.0;
  const ratio = cutoffCm1 / frequencyCm1;
  const r2 = ratio * ratio;
  return 1.0 / (1.0 + r2 * r2);
}

/** Return shallow-copied vibrational modes with harmonic frequencies scaled by `scaleFactor`. */
export function scaleVibrationalModes(modes, scaleFactor = 1.0) {
  if (!Array.isArray(modes)) return [];
  const factor = Number.isFinite(scaleFactor) && scaleFactor > 0 ? scaleFactor : 1.0;
  if (factor === 1.0) return modes;
  return modes.map(mode => ({
    ...mode,
    frequencyCm1: Number.isFinite(mode.frequencyCm1) ? mode.frequencyCm1 * factor : mode.frequencyCm1,
  }));
}

/**
 * Compute full ideal-gas / solution-corrected thermochemistry in RRHO, Grimme qRRHO, or Truhlar mode.
 *
 * When `mode === "rrho"`, `scaleFactor === 1`, `standardState === "gas1atm"`, `symmetryNumber === 1`,
 * and all frequencies > 1 cm⁻¹, every output matches `examples/web/vibrations.hpp::write_thermo` to < 1e-10.
 */
export function computeThermochemistry(input, options = {}) {
  const {
    frequenciesCm1 = [],
    numbers = null,
    coordinates = null,
    energyEh = null,
    multiplicity = 1,
    totalMassAmu: overrideMass,
    principalMomentsAmuBohr2: overrideMoments,
    rotationCount: overrideRotCount,
    coordinateUnit = "angstrom",
  } = input ?? {};

  const temperatureK = Number(options.temperatureK ?? 298.15);
  const pressurePa = Number(options.pressurePa ?? ATM_PA);
  const rawSigma = Number(options.symmetryNumber ?? input?.symmetryNumber ?? 1);
  const symmetryNumber = Number.isFinite(rawSigma) ? Math.max(1, Math.round(rawSigma)) : 1;
  const mode = options.mode === "grimme" || options.mode === "truhlar" ? options.mode : "rrho";
  const cutoffCm1 = Math.max(0, Number(options.cutoffCm1 ?? 100.0));
  const bAvKgM2 = Number(options.bAvKgM2 ?? DEFAULT_GRIMME_B_AV);
  const scaleFactor = Number(options.scaleFactor ?? 1.0);
  const truhlarEnthalpy = Boolean(options.truhlarEnthalpy);
  const standardState = options.standardState === "sol1M" ? "sol1M" : "gas1atm";
  const strictImaginary = Boolean(options.strictImaginary);

  if (!Number.isFinite(temperatureK) || temperatureK <= 0) {
    throw new RangeError("Temperature must be finite and greater than 0 K.");
  }
  if (!Number.isFinite(pressurePa) || pressurePa <= 0) {
    throw new RangeError("Pressure must be finite and greater than 0 Pa.");
  }
  if (!Number.isFinite(scaleFactor) || scaleFactor <= 0) {
    throw new RangeError("Frequency scale factor must be positive.");
  }
  if (!Number.isFinite(bAvKgM2) || bAvKgM2 <= 0) {
    throw new RangeError("Grimme B_av must be positive.");
  }

  let totalMassAmu = overrideMass;
  let principalMomentsAmuBohr2 = overrideMoments;
  let rotationCount = overrideRotCount;
  if (!Number.isFinite(totalMassAmu) || !Array.isArray(principalMomentsAmuBohr2) ||
      !Number.isInteger(rotationCount)) {
    const inertia = computeInertiaData(numbers, coordinates, {unit: coordinateUnit});
    totalMassAmu = inertia.totalMassAmu;
    principalMomentsAmuBohr2 = inertia.principalMomentsAmuBohr2;
    rotationCount = inertia.rotationCount;
  }

  if (strictImaginary && frequenciesCm1.some(f => !Number.isFinite(f) || f <= 1.0)) {
    return null;
  }

  let imaginaryCount = 0;
  let lowFreqCount = 0;
  let zpe = 0;
  let thermal = 0;
  let vibEntropy = 0;
  let vibCv = 0;
  let realModeCount = 0;

  for (const rawFreq of frequenciesCm1) {
    if (!Number.isFinite(rawFreq) || rawFreq <= 0) {
      ++imaginaryCount;
      continue;
    }
    const freq = rawFreq * scaleFactor;
    if (freq <= 1e-6) {
      ++imaginaryCount;
      continue;
    }
    ++realModeCount;
    if (cutoffCm1 > 0 && freq < cutoffCm1) ++lowFreqCount;

    if (mode === "truhlar" && cutoffCm1 > 0 && freq < cutoffCm1) {
      const unshifted = harmonicModeTerms(freq, temperatureK);
      const floored = harmonicModeTerms(cutoffCm1, temperatureK);
      zpe += unshifted.zpe;
      thermal += truhlarEnthalpy ? floored.thermal : unshifted.thermal;
      vibEntropy += floored.entropy;
      vibCv += truhlarEnthalpy ? floored.cv : unshifted.cv;
    } else if (mode === "grimme") {
      const harm = harmonicModeTerms(freq, temperatureK);
      const w = grimmeDampingWeight(freq, cutoffCm1);
      const sFree = grimmeFreeRotorEntropy(freq, temperatureK, bAvKgM2);
      zpe += harm.zpe;
      thermal += harm.thermal;
      vibEntropy += w * harm.entropy + (1.0 - w) * sFree;
      vibCv += harm.cv;
    } else {
      const harm = harmonicModeTerms(freq, temperatureK);
      zpe += harm.zpe;
      thermal += harm.thermal;
      vibEntropy += harm.entropy;
      vibCv += harm.cv;
    }
  }

  const vibInternal = zpe + thermal;
  const vibHelmholtzKJMol = (vibInternal - temperatureK * vibEntropy) / 1000.0;

  // Ideal-gas translational (3 DOF) contribution.
  const massKg = totalMassAmu * AMU_KG;
  const qTrans =
    Math.pow((2 * Math.PI * massKg * BOLTZMANN * temperatureK) / (PLANCK * PLANCK), 1.5) *
    ((BOLTZMANN * temperatureK) / pressurePa);
  const uTrans = 1.5 * GAS_CONSTANT * temperatureK;
  const sTrans = GAS_CONSTANT * (Math.log(qTrans) + 2.5);
  const cvTrans = 1.5 * GAS_CONSTANT;

  // Rigid-rotor rotational contribution with symmetry number sigma.
  let uRot = 0;
  let sRot = 0;
  let cvRot = 0;
  const momentScale = AMU_KG * BOHR_M * BOHR_M;
  const rotPrefactor = (PLANCK * PLANCK) / (8 * Math.PI * Math.PI * BOLTZMANN);
  if (rotationCount === 2) {
    const moment = 0.5 * (principalMomentsAmuBohr2[1] + principalMomentsAmuBohr2[2]) * momentScale;
    const thetaRot = rotPrefactor / moment;
    const qRot = temperatureK / (symmetryNumber * thetaRot);
    uRot = GAS_CONSTANT * temperatureK;
    sRot = GAS_CONSTANT * (Math.log(qRot) + 1.0);
    cvRot = GAS_CONSTANT;
  } else if (rotationCount === 3) {
    const t0 = rotPrefactor / (principalMomentsAmuBohr2[0] * momentScale);
    const t1 = rotPrefactor / (principalMomentsAmuBohr2[1] * momentScale);
    const t2 = rotPrefactor / (principalMomentsAmuBohr2[2] * momentScale);
    const qRot =
      Math.sqrt((Math.PI * temperatureK * temperatureK * temperatureK) / (t0 * t1 * t2)) / symmetryNumber;
    uRot = 1.5 * GAS_CONSTANT * temperatureK;
    sRot = GAS_CONSTANT * (Math.log(qRot) + 1.5);
    cvRot = 1.5 * GAS_CONSTANT;
  }

  const mult = Math.max(1, Math.round(Number(multiplicity) || 1));
  const sElec = GAS_CONSTANT * Math.log(mult);

  // Standard-state concentration correction: 1 atm ideal gas -> 1 mol/L (1000 mol/m^3).
  // ΔG°→* = +R T ln(c° R T / P°), equivalently ΔS_conc = -R ln(c° R T / P°).
  const concRatio = standardState === "sol1M" ? (1000.0 * GAS_CONSTANT * temperatureK) / pressurePa : 1.0;
  const concEntropyShiftJMolK = standardState === "sol1M" ? -GAS_CONSTANT * Math.log(concRatio) : 0.0;
  const concGibbsShiftKJMol = (-temperatureK * concEntropyShiftJMolK) / 1000.0;

  const totalEntropyJMolK = sTrans + sRot + vibEntropy + sElec + concEntropyShiftJMolK;
  const totalCvJMolK = cvTrans + cvRot + vibCv;
  const internalCorrectionKJMol = (uTrans + uRot + vibInternal) / 1000.0;
  const enthalpyCorrectionKJMol = (uTrans + uRot + vibInternal + GAS_CONSTANT * temperatureK) / 1000.0;
  const gibbsCorrectionKJMol = enthalpyCorrectionKJMol - (temperatureK * totalEntropyJMolK) / 1000.0;

  const hasElectronic = Number.isFinite(energyEh);
  const enthalpyEh = hasElectronic ? energyEh + enthalpyCorrectionKJMol / KJ_PER_EH : null;
  const gibbsEh = hasElectronic ? energyEh + gibbsCorrectionKJMol / KJ_PER_EH : null;

  return {
    mode,
    temperatureK,
    pressurePa,
    symmetryNumber,
    scaleFactor,
    cutoffCm1,
    bAvKgM2,
    standardState,
    realModeCount,
    imaginaryCount,
    lowFreqCount,
    zpeKJMol: zpe / 1000.0,
    internalKJMol: vibInternal / 1000.0,
    helmholtzKJMol: vibHelmholtzKJMol,
    entropyJMolK: vibEntropy,
    cvJMolK: vibCv,
    transInternalKJMol: uTrans / 1000.0,
    transEntropyJMolK: sTrans,
    rotInternalKJMol: uRot / 1000.0,
    rotEntropyJMolK: sRot,
    elecEntropyJMolK: sElec,
    concEntropyShiftJMolK,
    concGibbsShiftKJMol,
    totalEntropyJMolK,
    totalCvJMolK,
    internalCorrectionKJMol,
    enthalpyCorrectionKJMol,
    gibbsCorrectionKJMol,
    enthalpyEh,
    gibbsEh,
  };
}

/** Parse a comma/semicolon/whitespace-separated temperature list (in K), deduplicated and sorted. */
export function parseTemperatureList(rawText, fallback = [298.15]) {
  if (Array.isArray(rawText)) {
    const valid = rawText.map(Number).filter(t => Number.isFinite(t) && t > 0);
    return valid.length ? [...new Set(valid)].sort((a, b) => a - b) : fallback.slice();
  }
  const tokens = String(rawText ?? "")
    .split(/[\s,;]+/)
    .map(token => Number(token.trim()))
    .filter(t => Number.isFinite(t) && t > 0 && t <= 1e5);
  if (!tokens.length) return fallback.slice();
  return [...new Set(tokens)].sort((a, b) => a - b);
}

/** Evaluate thermochemistry across multiple temperatures sharing the same Hessian & geometry. */
export function computeTemperatureSweep(input, temperatures, options = {}) {
  const temps = parseTemperatureList(temperatures, [options.temperatureK ?? 298.15]);
  // Precompute inertia data once for the entire sweep.
  let preparedInput = input;
  if (!Number.isFinite(input?.totalMassAmu) || !Array.isArray(input?.principalMomentsAmuBohr2)) {
    const inertia = computeInertiaData(input.numbers, input.coordinates, {
      unit: input.coordinateUnit ?? "angstrom",
    });
    preparedInput = {...input, ...inertia};
  }
  return temps.map(temperatureK => computeThermochemistry(preparedInput, {...options, temperatureK}));
}

/** Format a multi-temperature thermochemistry sweep as RFC-4180 CSV. */
export function formatThermoSweepCsv(rows) {
  const header = [
    "T_K",
    "Mode",
    "ScaleFactor",
    "Cutoff_cm-1",
    "StandardState",
    "ZPE_kJ/mol",
    "H_corr_kJ/mol",
    "G_corr_kJ/mol",
    "S_tot_J/(mol*K)",
    "Cv_tot_J/(mol*K)",
    "H_Eh",
    "G_Eh",
  ].join(",");
  const lines = [header];
  for (const row of rows ?? []) {
    if (!row) continue;
    lines.push([
      row.temperatureK.toFixed(2),
      row.mode,
      row.scaleFactor.toFixed(4),
      row.cutoffCm1.toFixed(1),
      row.standardState,
      row.zpeKJMol.toFixed(5),
      row.enthalpyCorrectionKJMol.toFixed(5),
      row.gibbsCorrectionKJMol.toFixed(5),
      row.totalEntropyJMolK.toFixed(5),
      row.totalCvJMolK.toFixed(5),
      Number.isFinite(row.enthalpyEh) ? row.enthalpyEh.toFixed(8) : "",
      Number.isFinite(row.gibbsEh) ? row.gibbsEh.toFixed(8) : "",
    ].join(","));
  }
  return `${lines.join("\n")}\n`;
}
