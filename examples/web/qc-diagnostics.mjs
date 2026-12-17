/**
 * Smart Quantum Chemistry Pre-Flight Health Diagnostics, Post-Calculation
 * Auto-Healing Actions, and Wavefunction Stability Advisories.
 *
 * Pure ES module (zero external dependencies):
 *  - Pre-flight: electron/spin parity mismatch + 1-click auto-fix multiplicity,
 *    severe interatomic clashes (< 0.55 Å), anion diffuse-function advisory,
 *    high-charge advisory.
 *  - Post-calc: unexpected imaginary-frequency auto-nudge (`nudgeAlongImaginaryMode`),
 *    SCF convergence failure conservative-retry helper, and small-gap / wavefunction
 *    stability diagnostic triggers.
 */

import {elements} from "./molecule.mjs";
import {homoLumoGapEv} from "./charts.mjs";

export const SEVERE_CLASH_ANGSTROM = 0.55;
export const CRITICAL_CLASH_ANGSTROM = 0.40;
export const DEFAULT_IMAGINARY_NUDGE_ANGSTROM = 0.15;

const DIFFUSE_BASIS_REGEX = /(aug-|svpd|tzvpd|qzvpd|\+|ma-|jul-|jun-|may-|apr-)/i;
const SCF_FAILURE_REGEX = /(scf|converg|diis|oscillat|iteration|fock|max.*iter)/i;

/** Count total electrons = Σ Z_i - charge. */
export function totalElectrons(numbers, charge = 0) {
  if (!Array.isArray(numbers) || !numbers.length) return 0;
  return numbers.reduce((sum, z) => sum + (Number(z) || 0), 0) - (Number(charge) || 0);
}

/** Recommend the lowest physically valid spin multiplicity (1 for even Ne, 2 for odd Ne). */
export function suggestValidMultiplicity(electrons, currentMult = 1) {
  if (electrons < 1) return 1;
  const minParity = electrons % 2 === 0 ? 1 : 2;
  const maxMult = electrons + 1;
  const cur = Number.isInteger(currentMult) && currentMult >= 1 ? currentMult : 1;
  if (cur <= maxMult && (electrons + cur) % 2 === 1) return cur;
  if (cur > maxMult) return maxMult;
  // Prefer moving down by 1 (e.g. singlet 1 from invalid doublet 2 for even electrons),
  // unless moving down hits 0, in which case move up to 2.
  const down = cur - 1;
  if (down >= 1 && (electrons + down) % 2 === 1) return down;
  const up = cur + 1;
  if (up <= maxMult && (electrons + up) % 2 === 1) return up;
  return minParity;
}

/** Detect atom pairs closer than `thresholdAng` (Å). */
export function detectAtomicClashes(numbers, coordinates, thresholdAng = SEVERE_CLASH_ANGSTROM) {
  const clashes = [];
  if (!Array.isArray(numbers) || !Array.isArray(coordinates) || coordinates.length !== numbers.length * 3) {
    return clashes;
  }
  const n = numbers.length;
  const thresh2 = thresholdAng * thresholdAng;
  for (let i = 0; i < n; ++i) {
    const xi = coordinates[3 * i];
    const yi = coordinates[3 * i + 1];
    const zi = coordinates[3 * i + 2];
    for (let j = i + 1; j < n; ++j) {
      const dx = xi - coordinates[3 * j];
      const dy = yi - coordinates[3 * j + 1];
      const dz = zi - coordinates[3 * j + 2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < thresh2) {
        const dist = Math.sqrt(d2);
        clashes.push({
          a: i,
          b: j,
          labelA: `${elements[numbers[i]] || "X"}${i + 1}`,
          labelB: `${elements[numbers[j]] || "X"}${j + 1}`,
          distanceAng: dist,
        });
      }
    }
  }
  clashes.sort((left, right) => left.distanceAng - right.distanceAng);
  return clashes;
}

/**
 * Run real-time pre-flight chemistry health checks on the active input geometry & settings.
 * Returns an array of structured diagnostics `{id, severity, code, vars, fixAction?}`.
 */
export function diagnoseInput({
  numbers,
  coordinates,
  charge = 0,
  multiplicity = 1,
  basis = "",
  isBuiltinBasis = false,
  availableBases = [],
} = {}) {
  const issues = [];
  if (!Array.isArray(numbers) || !numbers.length) return issues;

  const q = Number.isInteger(charge) ? charge : Number(charge) || 0;
  const mult = Number.isInteger(multiplicity) ? multiplicity : Number(multiplicity) || 1;
  const ne = totalElectrons(numbers, q);

  // 1. Electron count vs spin multiplicity parity mismatch (hard physical error).
  if (ne < 1) {
    issues.push({
      id: "no-electrons",
      severity: "error",
      code: "diagNoElectrons",
      vars: {electrons: ne, charge: q},
    });
  } else if (mult < 1 || mult > ne + 1 || (ne + mult) % 2 === 0) {
    const suggested = suggestValidMultiplicity(ne, mult);
    issues.push({
      id: "spin-parity",
      severity: "error",
      code: "diagParityMismatch",
      vars: {electrons: ne, charge: q, mult, suggested},
      fixAction: {type: "set-multiplicity", value: suggested},
    });
  }

  // 2. Severe interatomic clashes (< 0.55 Å).
  const clashes = detectAtomicClashes(numbers, coordinates, SEVERE_CLASH_ANGSTROM);
  if (clashes.length) {
    const worst = clashes[0];
    const pairList = clashes
      .slice(0, 3)
      .map(c => `${c.labelA}–${c.labelB} (${c.distanceAng.toFixed(2)} Å)`)
      .join(", ");
    issues.push({
      id: "atom-clash",
      severity: worst.distanceAng < CRITICAL_CLASH_ANGSTROM ? "error" : "warning",
      code: "diagAtomClash",
      vars: {count: clashes.length, pairs: pairList},
      clashes,
    });
  }

  // 3. Anionic systems without diffuse functions.
  const basisName = String(basis ?? "");
  if (q < 0 && !isBuiltinBasis && basisName && !DIFFUSE_BASIS_REGEX.test(basisName)) {
    const lowerAvail = availableBases.map(b => ({raw: b, lower: String(b).toLowerCase()}));
    const preferred =
      lowerAvail.find(b => b.lower === "def2-svpd")?.raw ??
      lowerAvail.find(b => b.lower === "aug-cc-pvdz")?.raw ??
      lowerAvail.find(b => DIFFUSE_BASIS_REGEX.test(b.lower))?.raw ??
      "aug-cc-pvdz";
    issues.push({
      id: "anion-diffuse",
      severity: "warning",
      code: "diagAnionDiffuse",
      vars: {charge: q, basis: basisName, suggestedBasis: preferred},
      fixAction: {type: "switch-basis", value: preferred},
    });
  }

  // 4. High absolute charge advisory.
  if (Math.abs(q) >= 3 || (numbers.length <= 4 && Math.abs(q) >= 2)) {
    issues.push({
      id: "high-charge",
      severity: "info",
      code: "diagHighCharge",
      vars: {charge: q, atoms: numbers.length},
    });
  }

  return issues;
}

/**
 * Perturb molecular Cartesian coordinates (Å) along a vibrational imaginary mode vector
 * by an exact 3N Euclidean displacement norm `stepAngstrom` (default 0.15 Å).
 */
export function nudgeAlongImaginaryMode(coordinates, modeDisplacements, stepAngstrom = DEFAULT_IMAGINARY_NUDGE_ANGSTROM) {
  if (!Array.isArray(coordinates) || !Array.isArray(modeDisplacements) ||
      coordinates.length === 0 || coordinates.length !== modeDisplacements.length) {
    throw new Error("Coordinates and mode displacement vectors must have matching non-zero length.");
  }
  const step = Number(stepAngstrom);
  if (!Number.isFinite(step) || step <= 0) {
    throw new Error("Nudge step size must be a positive finite number (Å).");
  }
  let normSq = 0;
  for (let i = 0; i < modeDisplacements.length; ++i) {
    const v = Number(modeDisplacements[i]);
    if (!Number.isFinite(v)) throw new Error("Mode displacement contains non-finite values.");
    normSq += v * v;
  }
  const norm = Math.sqrt(normSq);
  if (!(norm > 1e-12)) {
    throw new Error("Mode displacement vector has zero norm.");
  }
  const scale = step / norm;
  const nudged = new Array(coordinates.length);
  for (let i = 0; i < coordinates.length; ++i) {
    nudged[i] = coordinates[i] + scale * modeDisplacements[i];
  }
  return nudged;
}

/**
 * Run post-calculation diagnostics on a completed result or failed error message.
 * Produces actionable 1-click auto-healing recommendations.
 */
export function diagnosePostCalculation({result = null, errorMessage = null, job = null, isTsTask = false} = {}) {
  const issues = [];

  // 1. SCF convergence failure auto-heal suggestion.
  if (errorMessage && SCF_FAILURE_REGEX.test(String(errorMessage))) {
    const nextMaxIter = Math.max(250, (Number(job?.solverOptions?.maxScfIterations) || 100) + 150);
    issues.push({
      id: "scf-failed",
      severity: "error",
      code: "diagScfFailed",
      vars: {nextMaxIter},
      fixAction: {
        type: "retry-conservative-scf",
        solverOptions: {
          maxScfIterations: nextMaxIter,
          energyTolerance: 1e-7,
          densityTolerance: 1e-5,
        },
      },
    });
  }

  if (!result) return issues;

  // 2. Unexpected imaginary frequency on a minimum optimization/frequency job.
  const modes = Array.isArray(result.vibrations?.modes) ? result.vibrations.modes : [];
  const imagModes = modes
    .map((m, idx) => ({...m, index: idx}))
    .filter(m => Number.isFinite(m.frequencyCm1) && m.frequencyCm1 < -10.0);
  if (imagModes.length > 0 && !isTsTask) {
    const lowest = imagModes[0];
    issues.push({
      id: "unexpected-imaginary",
      severity: "warning",
      code: "diagImaginaryFreq",
      vars: {count: imagModes.length, freq: Math.abs(lowest.frequencyCm1).toFixed(1)},
      fixAction: Array.isArray(lowest.displacements) && lowest.displacements.length === result.coordinates?.length
        ? {type: "nudge-imaginary", modeIndex: lowest.index, stepAngstrom: DEFAULT_IMAGINARY_NUDGE_ANGSTROM}
        : null,
    });
  }

  // 3. Closed-shell small HOMO-LUMO gap -> recommend wavefunction stability check.
  const gap = homoLumoGapEv(result.orbitals);
  if (gap && result.multiplicity === 1 && gap.gapEv < 2.5) {
    issues.push({
      id: "small-gap-stability",
      severity: "info",
      code: "diagSmallGapStability",
      vars: {gapEv: gap.gapEv.toFixed(2)},
      fixAction: {type: "check-stability"},
    });
  }

  return issues;
}
