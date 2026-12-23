import {ENERGY_UNITS} from "./charts.mjs";
import {formatXYZ, parseXYZ} from "./molecule.mjs";
import {alignKabsch} from "./scan-conformers.mjs";

const BOHR_PER_ANGSTROM = 1.8897261259077822;
const ANGSTROM_PER_BOHR = 1 / BOHR_PER_ANGSTROM;
const KCAL_PER_EH = ENERGY_UNITS.kcal.factor;

// Standard IUPAC/CIAAW atomic weights (amu) for Z = 1..118.
const STANDARD_MASSES = [
  0,
  1.008, 4.0026, 6.94, 9.0122, 10.81, 12.011, 14.007, 15.999, 18.998, 20.18,
  22.99, 24.305, 26.982, 28.085, 30.974, 32.06, 35.45, 39.948, 39.098, 40.078,
  44.956, 47.867, 50.942, 51.996, 54.938, 55.845, 58.933, 58.693, 63.546, 65.38,
  69.723, 72.63, 74.922, 78.971, 79.904, 83.798, 85.468, 87.62, 88.906, 91.224,
  92.906, 95.95, 98, 101.07, 102.91, 106.42, 107.87, 112.41, 114.82, 118.71,
  121.76, 127.6, 126.9, 131.29, 132.91, 137.33, 138.91, 140.12, 140.91, 144.24,
  145, 150.36, 151.96, 157.25, 158.93, 162.5, 164.93, 167.26, 168.93, 173.05,
  174.97, 178.49, 180.95, 183.84, 186.21, 190.23, 192.22, 195.08, 196.97, 200.59,
  204.38, 207.2, 208.98, 209, 210, 222, 223, 226, 227, 232.04,
  231.04, 238.03,
];

function atomicMass(z) {
  return STANDARD_MASSES[z] || Math.max(1, 2 * z);
}

/** Built-in fast benchmark reaction presets with identical Reactant/Product atom ordering. */
export const REACTION_PRESETS = [
  {
    id: "hcn-hnc",
    labelZh: "HCN ↔ HNC 异构化",
    labelEn: "HCN ↔ HNC Isomerization",
    charge: 0,
    multiplicity: 1,
    reactantXyz: `3
HCN reactant · Å
C -0.5750  0.0000  0.0000
N  0.5800  0.0000  0.0000
H -1.6450  0.0200  0.0000
`,
    productXyz: `3
HNC product · Å
C -0.5850  0.0000  0.0000
N  0.5850  0.0000  0.0000
H  1.5850  0.0200  0.0000
`,
  },
  {
    id: "ch3nc-ch3cn",
    labelZh: "CH₃NC ↔ CH₃CN 异构化",
    labelEn: "CH₃NC ↔ CH₃CN Isomerization",
    charge: 0,
    multiplicity: 1,
    reactantXyz: `6
CH3NC reactant · Å
C -1.4200  0.0000  0.0000
N  0.0000  0.0000  0.0000
C  1.1700  0.0000  0.0000
H -1.7800  1.0280  0.0000
H -1.7800 -0.5140  0.8903
H -1.7800 -0.5140 -0.8903
`,
    productXyz: `6
CH3CN product · Å
C -1.4600  0.0000  0.0000
N  1.1600  0.0000  0.0000
C  0.0000  0.0000  0.0000
H -1.8250  1.0280  0.0000
H -1.8250 -0.5140  0.8903
H -1.8250 -0.5140 -0.8903
`,
  },
  {
    id: "h2co-h2-co",
    labelZh: "H₂CO ↔ H₂ + CO 协同脱氢 (HARP)",
    labelEn: "H₂CO ↔ H₂ + CO Concerted Elimination (HARP)",
    charge: 0,
    multiplicity: 1,
    reactantXyz: `4
H2CO reactant · Å
C  0.0000  0.0000 -0.5300
O  0.0000  0.0000  0.6750
H  0.0000  0.9400 -1.1150
H  0.0000 -0.9400 -1.1150
`,
    productXyz: `4
H2 + CO product (Cs asymmetric departure) · Å
C  0.0000  0.0000 -0.5500
O  0.0000  0.0000  0.5800
H  0.0000  1.8000 -1.7500
H  0.0000  1.1500 -2.1100
`,
  },
  {
    id: "sn2-f-ch3f",
    labelZh: "F⁻ + CH₃F SN2 取代",
    labelEn: "F⁻ + CH₃F SN2 Substitution",
    charge: -1,
    multiplicity: 1,
    reactantXyz: `6
F- + CH3F reactant · Å
C -0.3500  0.0000  0.0000
F -1.7400  0.0000  0.0000
F  2.3500  0.0000  0.0000
H -0.0200  1.0350  0.0000
H -0.0200 -0.5175  0.8963
H -0.0200 -0.5175 -0.8963
`,
    productXyz: `6
FCH3 + F- product · Å
C  0.3500  0.0000  0.0000
F -2.3500  0.0000  0.0000
F  1.7400  0.0000  0.0000
H  0.0200  1.0350  0.0000
H  0.0200 -0.5175  0.8963
H  0.0200 -0.5175 -0.8963
`,
  },
];

function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; ++i) s += a[i] * b[i];
  return s;
}

function norm(a) {
  return Math.sqrt(dot(a, a));
}

/** Validate that Reactant and Product have matching atom counts and identical element order. */
export function validateReactionEndpoints(reactant, product) {
  if (!reactant?.numbers?.length || !product?.numbers?.length) {
    throw new Error("Both reactant and product geometries are required.");
  }
  if (reactant.numbers.length !== product.numbers.length) {
    throw new Error(
      `Reactant (${reactant.numbers.length} atoms) and product (${product.numbers.length} atoms) must have the same atom count.`,
    );
  }
  for (let i = 0; i < reactant.numbers.length; ++i) {
    if (reactant.numbers[i] !== product.numbers[i]) {
      throw new Error(
        `Element mismatch at atom ${i + 1} (Z=${reactant.numbers[i]} vs Z=${product.numbers[i]}). Reactant and product must use identical atom ordering.`,
      );
    }
  }
}

/** Compute pairwise Euclidean distance matrix for N atoms from flat Å coordinates. */
function pairDistances(coords, nAtoms) {
  const dists = new Float64Array(nAtoms * nAtoms);
  for (let i = 0; i < nAtoms; ++i) {
    const xi = coords[3 * i], yi = coords[3 * i + 1], zi = coords[3 * i + 2];
    for (let j = i + 1; j < nAtoms; ++j) {
      const d = Math.hypot(xi - coords[3 * j], yi - coords[3 * j + 1], zi - coords[3 * j + 2]);
      dists[i * nAtoms + j] = d;
      dists[j * nAtoms + i] = d;
    }
  }
  return dists;
}

/**
 * Kabsch-aligned Image-Dependent Pair Potential (IDPP, Smidstrup et al., J. Chem. Phys. 2014)
 * path interpolation generating smooth, non-clashing intermediate geometries in Å.
 */
export function interpolateIdpp(reactant, product, nImages = 7, options = {}) {
  validateReactionEndpoints(reactant, product);
  const count = Math.max(3, Math.min(25, Math.round(Number(nImages) || 7)));
  const maxIter = options.maxIter ?? 180;
  const kSpring = options.springConstant ?? 0.5;
  const nAtoms = reactant.numbers.length;
  const dof = 3 * nAtoms;

  // 1. Optimal proper-rotation Kabsch alignment of Product onto Reactant.
  const alignedProd = alignKabsch(product.coordinates, reactant.coordinates).aligned;
  const r0 = Float64Array.from(reactant.coordinates);
  const rN = Float64Array.from(alignedProd);
  const d0 = pairDistances(r0, nAtoms);
  const dN = pairDistances(rN, nAtoms);

  // 2. Initialize intermediate images by linear Cartesian interpolation with symmetry-breaking
  // perpendicular nudge whenever two atoms pass dangerously close (< 0.75 Å, e.g. linear HCN->HNC).
  const images = [];
  for (let m = 0; m < count; ++m) {
    const t = m / (count - 1);
    const img = new Float64Array(dof);
    for (let k = 0; k < dof; ++k) img[k] = (1 - t) * r0[k] + t * rN[k];
    if (m > 0 && m < count - 1) {
      const arch = Math.sin(Math.PI * t);
      for (let i = 0; i < nAtoms; ++i) {
        for (let j = i + 1; j < nAtoms; ++j) {
          const dx = img[3 * i] - img[3 * j];
          const dy = img[3 * i + 1] - img[3 * j + 1];
          const dz = img[3 * i + 2] - img[3 * j + 2];
          if (Math.hypot(dx, dy, dz) < 0.75) {
            // Deterministic off-axis arch breaks collinear symmetry cleanly so IDPP arcs around bonds.
            img[3 * i + 1] += 0.35 * arch;
            img[3 * j + 1] -= 0.15 * arch;
            img[3 * i + 2] += 0.05 * arch * ((i % 2) ? 1 : -1);
          }
        }
      }
    }
    images.push(img);
  }

  // Precompute target pair distances and weights w_ij = d_ij^{-4} per interior image.
  const targetDists = [];
  const weights = [];
  for (let m = 0; m < count; ++m) {
    const t = m / (count - 1);
    const td = new Float64Array(nAtoms * nAtoms);
    const wt = new Float64Array(nAtoms * nAtoms);
    for (let i = 0; i < nAtoms; ++i) {
      for (let j = i + 1; j < nAtoms; ++j) {
        const dij = Math.max(0.4, (1 - t) * d0[i * nAtoms + j] + t * dN[i * nAtoms + j]);
        td[i * nAtoms + j] = dij;
        wt[i * nAtoms + j] = 1 / (dij * dij * dij * dij);
      }
    }
    targetDists.push(td);
    weights.push(wt);
  }

  // 3. Relax interior images under IDPP NEB forces via damped FIRE.
  const nInterior = count - 2;
  const vel = Array.from({length: nInterior}, () => new Float64Array(dof));
  let dt = 0.05;
  let alpha = 0.1;
  let nPos = 0;

  for (let iter = 0; iter < maxIter; ++iter) {
    const forces = [];
    let maxF = 0;
    for (let m = 1; m < count - 1; ++m) {
      const img = images[m];
      const td = targetDists[m];
      const wt = weights[m];
      const fTrue = new Float64Array(dof);

      // True IDPP force: F_i = -dV/dr_i = -sum_j 2 w_ij (r_ij - d_ij) (r_i - r_j) / r_ij.
      for (let i = 0; i < nAtoms; ++i) {
        const xi = img[3 * i], yi = img[3 * i + 1], zi = img[3 * i + 2];
        for (let j = i + 1; j < nAtoms; ++j) {
          const dx = xi - img[3 * j];
          const dy = yi - img[3 * j + 1];
          const dz = zi - img[3 * j + 2];
          const rij = Math.hypot(dx, dy, dz);
          const safeR = Math.max(rij, 1e-4);
          const dij = td[i * nAtoms + j];
          const coeff = -2 * wt[i * nAtoms + j] * (rij - dij) / safeR;
          const fx = coeff * dx, fy = coeff * dy, fz = coeff * dz;
          fTrue[3 * i] += fx; fTrue[3 * i + 1] += fy; fTrue[3 * i + 2] += fz;
          fTrue[3 * j] -= fx; fTrue[3 * j + 1] -= fy; fTrue[3 * j + 2] -= fz;
        }
      }

      // Simple path tangent + perpendicular IDPP projection + spring along tangent.
      const prev = images[m - 1];
      const next = images[m + 1];
      const tau = new Float64Array(dof);
      let dPrev2 = 0, dNext2 = 0;
      for (let k = 0; k < dof; ++k) {
        const dp = img[k] - prev[k];
        const dn = next[k] - img[k];
        dPrev2 += dp * dp;
        dNext2 += dn * dn;
        tau[k] = next[k] - prev[k];
      }
      const tauNorm = norm(tau);
      if (tauNorm > 1e-10) {
        for (let k = 0; k < dof; ++k) tau[k] /= tauNorm;
      }
      const fPar = dot(fTrue, tau);
      const springMag = kSpring * (Math.sqrt(dNext2) - Math.sqrt(dPrev2));
      const fNeb = new Float64Array(dof);
      for (let k = 0; k < dof; ++k) {
        fNeb[k] = (fTrue[k] - fPar * tau[k]) + springMag * tau[k];
        const a = Math.abs(fNeb[k]);
        if (a > maxF) maxF = a;
      }
      forces.push(fNeb);
    }

    if (maxF < 1e-3) break;

    let P = 0, v2 = 0, f2 = 0;
    for (let idx = 0; idx < nInterior; ++idx) {
      P += dot(vel[idx], forces[idx]);
      v2 += dot(vel[idx], vel[idx]);
      f2 += dot(forces[idx], forces[idx]);
    }
    if (P > 0) {
      const mix = f2 > 1e-24 ? Math.sqrt(v2 / f2) : 0;
      for (let idx = 0; idx < nInterior; ++idx) {
        for (let k = 0; k < dof; ++k) {
          vel[idx][k] = (1 - alpha) * vel[idx][k] + alpha * forces[idx][k] * mix;
        }
      }
      nPos += 1;
      if (nPos > 5) {
        dt = Math.min(dt * 1.1, 0.15);
        alpha *= 0.99;
      }
    } else {
      for (let idx = 0; idx < nInterior; ++idx) vel[idx].fill(0);
      dt = Math.max(dt * 0.5, 0.005);
      alpha = 0.1;
      nPos = 0;
    }

    for (let idx = 0; idx < nInterior; ++idx) {
      const v = vel[idx];
      const f = forces[idx];
      const img = images[idx + 1];
      const step = new Float64Array(dof);
      for (let k = 0; k < dof; ++k) {
        v[k] += dt * f[k];
        step[k] = dt * v[k];
      }
      const sNorm = norm(step);
      const scale = sNorm > 0.08 ? 0.08 / sNorm : 1;
      for (let k = 0; k < dof; ++k) img[k] += step[k] * scale;
    }
  }

  return images.map(img => Array.from(img));
}

/** Henkelman-Jónsson improved tangent vector (normalized) for interior image m. */
function improvedTangent(images, energies, m) {
  const dof = images[m].length;
  const tauPlus = new Float64Array(dof);
  const tauMinus = new Float64Array(dof);
  for (let k = 0; k < dof; ++k) {
    tauPlus[k] = images[m + 1][k] - images[m][k];
    tauMinus[k] = images[m][k] - images[m - 1][k];
  }
  const ePrev = energies[m - 1];
  const eCur = energies[m];
  const eNext = energies[m + 1];
  const tau = new Float64Array(dof);
  if (eNext > eCur && eCur > ePrev) {
    tau.set(tauPlus);
  } else if (eNext < eCur && eCur < ePrev) {
    tau.set(tauMinus);
  } else {
    const dEPlus = Math.abs(eNext - eCur);
    const dEMinus = Math.abs(ePrev - eCur);
    const dEMax = Math.max(dEPlus, dEMinus);
    const dEMin = Math.min(dEPlus, dEMinus);
    if (eNext > ePrev) {
      for (let k = 0; k < dof; ++k) tau[k] = tauPlus[k] * dEMax + tauMinus[k] * dEMin;
    } else {
      for (let k = 0; k < dof; ++k) tau[k] = tauPlus[k] * dEMin + tauMinus[k] * dEMax;
    }
  }
  const n = norm(tau);
  if (n > 1e-12) {
    for (let k = 0; k < dof; ++k) tau[k] /= n;
  }
  return tau;
}

/**
 * Climbing-Image Nudged Elastic Band (CI-NEB, Henkelman, Uberuaga & Jónsson 2000)
 * optimized with bounded FIRE.
 *
 * `evaluateImageFn(coordsAng)` must return `{energy (Eh), forces (Eh/Bohr)}`.
 */
export async function runCiNeb(initialImages, numbers, evaluateImageFn, options = {}) {
  const count = initialImages.length;
  if (count < 3) throw new Error("CI-NEB requires at least 3 images (reactant, interior, product).");
  const dof = 3 * numbers.length;
  const maxIter = Math.max(1, Math.min(120, Math.round(Number(options.maxIter) || 25)));
  const springK = options.springConstant ?? 0.1; // Hartree / Å^2
  const forceTol = options.forceTol ?? 2e-3; // Hartree / Å
  const climbStartIter = options.climbStartIter ?? 3;
  const maxStepAng = options.maxStepAng ?? 0.08;
  const isCancelled = options.isCancelled ?? (() => false);
  const onProgress = options.onProgress ?? (() => {});

  const images = initialImages.map(arr => Float64Array.from(arr));
  const energies = new Array(count).fill(NaN);
  const rawForcesAng = Array.from({length: count}, () => new Float64Array(dof));

  // Evaluate fixed endpoints once.
  for (const endIdx of [0, count - 1]) {
    if (isCancelled()) break;
    const res = await evaluateImageFn(Array.from(images[endIdx]), endIdx, 0);
    energies[endIdx] = res.energy;
    for (let k = 0; k < dof; ++k) rawForcesAng[endIdx][k] = res.forces[k] * BOHR_PER_ANGSTROM;
  }

  const nInterior = count - 2;
  const vel = Array.from({length: nInterior}, () => new Float64Array(dof));
  let dt = 0.08;
  let alpha = 0.1;
  let nPos = 0;
  let converged = false;
  let iterations = 0;
  let maxNebForce = Infinity;
  let climbingIndex = Math.floor(count / 2);
  // Retain the most recent fully evaluated path snapshot so hitting maxIter or cancelling
  // mid-iteration never pairs moved/unevaluated coordinates with stale energies.
  let lastEvaluated = null;

  for (let iter = 1; iter <= maxIter; ++iter) {
    if (isCancelled()) break;
    const iterEnergies = energies.slice();
    for (let m = 1; m < count - 1; ++m) {
      if (isCancelled()) break;
      const res = await evaluateImageFn(Array.from(images[m]), m, iter);
      iterEnergies[m] = res.energy;
      for (let k = 0; k < dof; ++k) rawForcesAng[m][k] = res.forces[k] * BOHR_PER_ANGSTROM;
    }
    if (isCancelled()) break;
    for (let m = 1; m < count - 1; ++m) energies[m] = iterEnergies[m];
    iterations = iter;

    // Identify highest-energy interior image for Climbing Image.
    let bestIdx = 1;
    for (let m = 2; m < count - 1; ++m) {
      if (energies[m] > energies[bestIdx]) bestIdx = m;
    }
    climbingIndex = bestIdx;
    const climbActive = iter >= climbStartIter
      && energies[climbingIndex] > Math.max(energies[0], energies[count - 1]);

    const nebForces = [];
    maxNebForce = 0;
    for (let m = 1; m < count - 1; ++m) {
      const tau = improvedTangent(images, energies, m);
      const fTrue = rawForcesAng[m];
      const fPar = dot(fTrue, tau);
      const fNeb = new Float64Array(dof);

      if (climbActive && m === climbingIndex) {
        // Climbing Image: invert parallel component of true force, zero spring force.
        for (let k = 0; k < dof; ++k) {
          fNeb[k] = fTrue[k] - 2 * fPar * tau[k];
        }
      } else {
        let dNext2 = 0, dPrev2 = 0;
        for (let k = 0; k < dof; ++k) {
          const dn = images[m + 1][k] - images[m][k];
          const dp = images[m][k] - images[m - 1][k];
          dNext2 += dn * dn;
          dPrev2 += dp * dp;
        }
        const springMag = springK * (Math.sqrt(dNext2) - Math.sqrt(dPrev2));
        for (let k = 0; k < dof; ++k) {
          fNeb[k] = (fTrue[k] - fPar * tau[k]) + springMag * tau[k];
        }
      }
      for (let k = 0; k < dof; ++k) {
        const a = Math.abs(fNeb[k]);
        if (a > maxNebForce) maxNebForce = a;
      }
      nebForces.push(fNeb);
    }

    const snapshotImages = images.map(img => Array.from(img));
    const snapshotEnergies = energies.slice();
    lastEvaluated = {
      images: snapshotImages,
      energies: snapshotEnergies,
      climbingIndex,
      iterations: iter,
      maxNebForce,
    };

    const relativeKcal = snapshotEnergies.map(e => (e - snapshotEnergies[0]) * KCAL_PER_EH);
    onProgress({
      iteration: iter,
      maxIter,
      energies: snapshotEnergies.slice(),
      relativeKcal,
      images: snapshotImages.map(img => img.slice()),
      climbingIndex,
      climbActive,
      maxNebForce,
    });

    if (maxNebForce <= forceTol && climbActive) {
      converged = true;
      break;
    }
    // Do not advance coordinates after the final allowed iteration: no further evaluation runs.
    if (iter === maxIter) break;

    // FIRE velocity-Verlet update over interior images.
    let P = 0, v2 = 0, f2 = 0;
    for (let idx = 0; idx < nInterior; ++idx) {
      P += dot(vel[idx], nebForces[idx]);
      v2 += dot(vel[idx], vel[idx]);
      f2 += dot(nebForces[idx], nebForces[idx]);
    }
    if (P > 0) {
      const mix = f2 > 1e-24 ? Math.sqrt(v2 / f2) : 0;
      for (let idx = 0; idx < nInterior; ++idx) {
        for (let k = 0; k < dof; ++k) {
          vel[idx][k] = (1 - alpha) * vel[idx][k] + alpha * nebForces[idx][k] * mix;
        }
      }
      nPos += 1;
      if (nPos > 4) {
        dt = Math.min(dt * 1.1, 0.25);
        alpha *= 0.99;
      }
    } else {
      for (let idx = 0; idx < nInterior; ++idx) vel[idx].fill(0);
      dt = Math.max(dt * 0.5, 0.01);
      alpha = 0.1;
      nPos = 0;
    }

    for (let idx = 0; idx < nInterior; ++idx) {
      const v = vel[idx];
      const f = nebForces[idx];
      const img = images[idx + 1];
      const step = new Float64Array(dof);
      for (let k = 0; k < dof; ++k) {
        v[k] += dt * f[k];
        step[k] = dt * v[k];
      }
      // Bound maximum single-atom displacement per step to keep SCF/xTB stable.
      let maxAtomDisp = 0;
      for (let a = 0; a < numbers.length; ++a) {
        const d = Math.hypot(step[3 * a], step[3 * a + 1], step[3 * a + 2]);
        if (d > maxAtomDisp) maxAtomDisp = d;
      }
      const scale = maxAtomDisp > maxStepAng ? maxStepAng / maxAtomDisp : 1;
      for (let k = 0; k < dof; ++k) img[k] += step[k] * scale;
    }
  }

  const finalImages = lastEvaluated ? lastEvaluated.images : images.map(img => Array.from(img));
  const finalEnergies = lastEvaluated ? lastEvaluated.energies : energies;
  const finalClimbIdx = lastEvaluated ? lastEvaluated.climbingIndex : climbingIndex;
  const finalIterations = lastEvaluated ? lastEvaluated.iterations : iterations;
  const finalMaxNebForce = lastEvaluated ? lastEvaluated.maxNebForce : maxNebForce;

  const relativeKcal = finalEnergies.map(e => (e - finalEnergies[0]) * KCAL_PER_EH);
  const peakEnergy = finalEnergies[finalClimbIdx];
  const forwardBarrierKcal = (peakEnergy - finalEnergies[0]) * KCAL_PER_EH;
  const reverseBarrierKcal = (peakEnergy - finalEnergies[count - 1]) * KCAL_PER_EH;
  const reactionEnergyKcal = (finalEnergies[count - 1] - finalEnergies[0]) * KCAL_PER_EH;

  return {
    images: finalImages.map(img => img.slice()),
    energies: finalEnergies.slice(),
    relativeKcal,
    climbingIndex: finalClimbIdx,
    peakImage: finalImages[finalClimbIdx].slice(),
    peakEnergy,
    forwardBarrierKcal,
    reverseBarrierKcal,
    reactionEnergyKcal,
    iterations: finalIterations,
    converged,
    maxNebForce: finalMaxNebForce,
  };
}

/**
 * Mass-Weighted Intrinsic Reaction Coordinate (IRC) integration (Forward +q & Backward -q)
 * from a converged TS geometry and its unique imaginary normal mode vector.
 *
 * Uses adaptive predictor-corrector (RK2 / midpoint) mass-weighted steepest descent with
 * strict monotone energy descent checks. Coordinates are Å externally and mass-weighted
 * Bohr (amu^{1/2} * Bohr) internally.
 */
export async function runIrc(tsModel, imaginaryMode, evaluateFn, options = {}) {
  const {numbers, coordinates} = tsModel;
  const nAtoms = numbers.length;
  const dof = 3 * nAtoms;
  if (!Array.isArray(imaginaryMode) || imaginaryMode.length !== dof) {
    throw new Error("IRC requires an imaginary normal mode matching 3N coordinates.");
  }
  const maxStepsPerBranch = Math.max(2, Math.min(80, Math.round(Number(options.maxStepsPerBranch) || 20)));
  const baseStep = Math.max(0.01, Math.min(0.25, Number(options.stepSize) || 0.08)); // amu^{1/2} * Bohr
  const gradTol = options.gradTol ?? 5e-4; // Hartree / (Bohr * sqrt(amu))
  const isCancelled = options.isCancelled ?? (() => false);
  const onProgress = options.onProgress ?? (() => {});

  const sqrtM = new Float64Array(dof);
  const invSqrtM = new Float64Array(dof);
  for (let a = 0; a < nAtoms; ++a) {
    const sm = Math.sqrt(atomicMass(numbers[a]));
    for (let k = 0; k < 3; ++k) {
      sqrtM[3 * a + k] = sm;
      invSqrtM[3 * a + k] = 1 / sm;
    }
  }

  const toMassWeighted = coordsAng => {
    const q = new Float64Array(dof);
    for (let k = 0; k < dof; ++k) q[k] = coordsAng[k] * BOHR_PER_ANGSTROM * sqrtM[k];
    return q;
  };
  const toAngstrom = q => {
    const c = new Array(dof);
    for (let k = 0; k < dof; ++k) c[k] = q[k] * invSqrtM[k] * ANGSTROM_PER_BOHR;
    return c;
  };
  const evalMw = async q => {
    const coordsAng = toAngstrom(q);
    const res = await evaluateFn(coordsAng);
    const gMw = new Float64Array(dof);
    for (let k = 0; k < dof; ++k) gMw[k] = -res.forces[k] * invSqrtM[k];
    const gNorm = norm(gMw);
    const gRms = gNorm / Math.sqrt(dof);
    return {energy: res.energy, gMw, gNorm, gRms, coordinates: coordsAng};
  };

  // Normalize imaginary normal mode in mass-weighted coordinates.
  const qTs = toMassWeighted(coordinates);
  const vMw = new Float64Array(dof);
  for (let k = 0; k < dof; ++k) vMw[k] = imaginaryMode[k] * sqrtM[k];
  const vNorm = norm(vMw);
  if (vNorm < 1e-12) throw new Error("Imaginary mode vector has zero norm.");
  for (let k = 0; k < dof; ++k) vMw[k] /= vNorm;

  const tsEval = await evalMw(qTs);
  const tsPoint = {
    s: 0,
    energy: tsEval.energy,
    deltaKcal: 0,
    gradRms: tsEval.gRms,
    coordinates: tsEval.coordinates,
    branch: "ts",
  };

  const traceBranch = async (sign, branchName) => {
    const pts = [];
    let q = Float64Array.from(qTs);
    let cur = tsEval;
    let sAccum = 0;

    // Initial kick off the TS along ±v_mw (adapt step if needed so energy strictly descends).
    let initStep = baseStep;
    let kicked = false;
    for (let tries = 0; tries < 5; ++tries) {
      if (isCancelled()) return pts;
      const qCand = new Float64Array(dof);
      for (let k = 0; k < dof; ++k) qCand[k] = q[k] + sign * initStep * vMw[k];
      const cand = await evalMw(qCand);
      if (cand.energy < cur.energy + 1e-6) {
        q = qCand;
        cur = cand;
        sAccum += sign * initStep;
        pts.push({
          s: sAccum,
          energy: cur.energy,
          deltaKcal: (cur.energy - tsEval.energy) * KCAL_PER_EH,
          gradRms: cur.gRms,
          coordinates: cur.coordinates,
          branch: branchName,
        });
        onProgress({branch: branchName, step: 1, maxSteps: maxStepsPerBranch, point: pts.at(-1)});
        kicked = true;
        break;
      }
      initStep *= 0.5;
    }
    if (!kicked) return pts;

    let ds = baseStep;
    for (let step = 2; step <= maxStepsPerBranch; ++step) {
      if (isCancelled()) break;
      if (cur.gRms <= gradTol || cur.gNorm < 1e-8) break;

      // RK2 (midpoint) predictor-corrector step along mass-weighted steepest descent -g_mw / ||g_mw||.
      let accepted = false;
      for (let shrink = 0; shrink < 5; ++shrink) {
        if (isCancelled()) break;
        const qMid = new Float64Array(dof);
        for (let k = 0; k < dof; ++k) qMid[k] = q[k] - 0.5 * ds * (cur.gMw[k] / cur.gNorm);
        const mid = await evalMw(qMid);
        const dir = mid.gNorm > 1e-10 ? mid.gMw : cur.gMw;
        const dirNorm = mid.gNorm > 1e-10 ? mid.gNorm : cur.gNorm;
        const qNext = new Float64Array(dof);
        for (let k = 0; k < dof; ++k) qNext[k] = q[k] - ds * (dir[k] / dirNorm);
        const next = await evalMw(qNext);
        if (next.energy <= cur.energy + 1e-6) {
          let dq2 = 0;
          for (let k = 0; k < dof; ++k) dq2 += (qNext[k] - q[k]) ** 2;
          sAccum += sign * Math.sqrt(dq2);
          q = qNext;
          cur = next;
          pts.push({
            s: sAccum,
            energy: cur.energy,
            deltaKcal: (cur.energy - tsEval.energy) * KCAL_PER_EH,
            gradRms: cur.gRms,
            coordinates: cur.coordinates,
            branch: branchName,
          });
          onProgress({branch: branchName, step, maxSteps: maxStepsPerBranch, point: pts.at(-1)});
          ds = Math.min(baseStep * 1.25, ds * 1.1);
          accepted = true;
          break;
        }
        ds *= 0.5;
        if (ds < 0.004) break;
      }
      if (!accepted) break;
    }
    return pts;
  };

  const forward = await traceBranch(1, "forward");
  const backward = isCancelled() ? [] : await traceBranch(-1, "backward");

  const points = [...backward.slice().reverse(), tsPoint, ...forward];
  const tsIndex = backward.length;
  const forwardEnd = forward.at(-1) ?? tsPoint;
  const backwardEnd = backward.at(-1) ?? tsPoint;
  return {
    points,
    tsIndex,
    forwardEndpoint: forwardEnd,
    backwardEndpoint: backwardEnd,
    forwardDeltaKcal: (forwardEnd.energy - tsPoint.energy) * KCAL_PER_EH,
    backwardDeltaKcal: (backwardEnd.energy - tsPoint.energy) * KCAL_PER_EH,
    forwardSteps: forward.length,
    backwardSteps: backward.length,
  };
}

function escapeXml(text) {
  return String(text).replace(/[&<>"]/g, ch => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;",
  }[ch]));
}

/**
 * Render an interactive clickable SVG reaction profile chart for either CI-NEB or IRC.
 * `points`: `[{x, deltaKcal, energy, isTs?}]`
 */
export function renderReactionProfileSvg(points, activeIndex = -1, options = {}) {
  const valid = points.filter(p => Number.isFinite(p?.deltaKcal));
  if (!valid.length) return "";
  const width = 560;
  const height = 220;
  const padL = 58;
  const padR = 24;
  const padT = 26;
  const padB = 38;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const xs = points.map((p, idx) => (Number.isFinite(p.x) ? p.x : idx));
  const ys = valid.map(p => p.deltaKcal);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs);
  const xSpan = Math.abs(xMax - xMin) > 1e-9 ? xMax - xMin : 1;
  const yMinRaw = Math.min(...ys);
  const yMaxRaw = Math.max(...ys);
  const yPad = Math.max(0.5, (yMaxRaw - yMinRaw) * 0.14);
  const yMin = yMinRaw - yPad * 0.5;
  const yMax = yMaxRaw + yPad;
  const ySpan = Math.max(1e-6, yMax - yMin);

  const mapX = x => padL + ((x - xMin) / xSpan) * plotW;
  const mapY = y => padT + plotH - ((y - yMin) / ySpan) * plotH;

  const entries = points
    .map((p, index) => ({index, x: xs[index], y: p.deltaKcal, energy: p.energy, isTs: Boolean(p.isTs)}))
    .filter(e => Number.isFinite(e.y));

  const polyPts = entries.map(e => `${mapX(e.x).toFixed(1)},${mapY(e.y).toFixed(1)}`).join(" ");
  const baselineY = (padT + plotH).toFixed(1);
  const areaPts = entries.length >= 2
    ? `${mapX(entries[0].x).toFixed(1)},${baselineY} ${polyPts} ${mapX(entries.at(-1).x).toFixed(1)},${baselineY}`
    : "";

  const yTicks = [yMinRaw, 0.5 * (yMinRaw + yMaxRaw), yMaxRaw];
  const gridLines = yTicks.map(val => {
    const y = mapY(val).toFixed(1);
    return `<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="var(--chart-axis)" stroke-dasharray="3 3" stroke-opacity="0.6"/>`
      + `<text x="${padL - 8}" y="${(Number(y) + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="var(--chart-muted)">${val.toFixed(1)}</text>`;
  }).join("");

  const xTicks = [xMin, 0.5 * (xMin + xMax), xMax];
  const xTickLabels = xTicks.map(val => {
    const x = mapX(val).toFixed(1);
    return `<text x="${x}" y="${height - 18}" text-anchor="middle" font-size="10" fill="var(--chart-muted)">${val.toFixed(Math.abs(xSpan) < 8 ? 2 : 0)}</text>`;
  }).join("");

  const markers = entries.map(e => {
    const cx = mapX(e.x).toFixed(1);
    const cy = mapY(e.y).toFixed(1);
    const isActive = e.index === activeIndex;
    const r = isActive ? 6 : (e.isTs ? 5.5 : 4);
    const fill = isActive ? "var(--chart-secondary)"
      : e.isTs ? "var(--chart-imag)"
        : "var(--surface)";
    const stroke = isActive ? "var(--chart-secondary)"
      : e.isTs ? "var(--chart-imag)"
        : "var(--chart-primary)";
    const label = `${e.isTs ? "TS " : ""}#${e.index + 1}: ΔE = ${e.y.toFixed(2)} kcal/mol (${Number.isFinite(e.energy) ? e.energy.toFixed(6) : "—"} Eₕ)`;
    return `<g class="pes-point" data-rxn-index="${e.index}" tabindex="0" role="button" aria-label="${escapeXml(label)}">`
      + `<title>${escapeXml(label)}</title>`
      + `<circle cx="${cx}" cy="${cy}" r="11" fill="transparent"/>`
      + `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="2"/>`
      + `</g>`;
  }).join("");

  const xLabel = escapeXml(options.xLabel ?? "Reaction Coordinate");
  const yLabel = escapeXml(options.yLabel ?? "ΔE (kcal/mol)");
  const aria = escapeXml(options.ariaLabel ?? "Reaction energy profile");
  const badge = options.badgeText ? `<text x="${width - padR}" y="16" text-anchor="end" font-size="11" font-weight="700" fill="var(--chart-primary)">${escapeXml(options.badgeText)}</text>` : "";

  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${aria}" xmlns="http://www.w3.org/2000/svg">`
    + gridLines
    + `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--chart-axis)" stroke-width="1.2"/>`
    + `<line x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}" stroke="var(--chart-axis)" stroke-width="1.2"/>`
    + (areaPts ? `<polygon points="${areaPts}" fill="var(--chart-fill)"/>` : "")
    + (entries.length >= 2 ? `<polyline points="${polyPts}" fill="none" stroke="var(--chart-primary)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>` : "")
    + markers
    + xTickLabels
    + `<text x="${padL + plotW / 2}" y="${height - 4}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--chart-muted)">${xLabel}</text>`
    + `<text x="14" y="${padT + plotH / 2}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--chart-muted)" transform="rotate(-90 14 ${padT + plotH / 2})">${yLabel}</text>`
    + badge
    + `</svg>`;
}

/** Export NEB or IRC trajectory frames as a multi-frame XYZ file. */
export function exportReactionPathXyz(frames, numbers, labelPrefix = "Frame") {
  return frames
    .filter(f => f?.coordinates)
    .map((f, idx) => {
      const eStr = Number.isFinite(f.energy) ? `E = ${f.energy.toFixed(8)} Eh` : "";
      const dStr = Number.isFinite(f.deltaKcal) ? ` · dE = ${f.deltaKcal.toFixed(3)} kcal/mol` : "";
      const sStr = Number.isFinite(f.s) ? ` · s = ${f.s.toFixed(4)} amu^1/2*Bohr` : "";
      return formatXYZ(numbers, f.coordinates, `${labelPrefix} ${idx + 1}${sStr} · ${eStr}${dStr}`);
    })
    .join("");
}

/** Parse a built-in reaction preset into {reactant, product, charge, multiplicity}. */
export function loadReactionPreset(presetId) {
  const preset = REACTION_PRESETS.find(p => p.id === presetId);
  if (!preset) throw new Error(`Unknown reaction preset: ${presetId}`);
  return {
    ...preset,
    reactant: parseXYZ(preset.reactantXyz),
    product: parseXYZ(preset.productXyz),
  };
}
