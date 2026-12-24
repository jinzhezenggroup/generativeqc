/**
 * Multiwfn-grade wavefunction & surface analysis helpers for the GenerativeQC browser workbench:
 *  - ESP surface local extrema (minima/maxima) on triangle meshes with spatial deduplication
 *  - Triangle-area-weighted Politzer (GIPF) quantitative surface statistics (a.u. & kcal/mol)
 *  - Per-orbital atomic & angular-momentum (s/p/d/f) composition (SCPA c² or Mulliken w/ overlap)
 *  - Gaussian/Lorentzian broadened TDOS + element-resolved PDOS curves and SVG renderer
 */

import {elements} from "./molecule.mjs";

export const KCAL_PER_EH = 627.5094740631;
export const EV_PER_EH = 27.211386245988;

const SHELL_NAMES = ["s", "p", "d", "f"];

const PDOS_PALETTE = [
  "#2563eb", // blue
  "#d97706", // amber
  "#dc2626", // crimson
  "#7c3aed", // violet
  "#0891b2", // cyan
  "#db2777", // magenta
  "#65a30d", // lime
  "#ea580c", // orange
];

function escapeXml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

/**
 * Compute triangle-area-weighted Politzer GIPF surface statistics and local ESP extrema
 * (minima = nucleophilic sites, maxima = electrophilic / sigma-hole sites) from a
 * marching-tetrahedra triangle soup with deduplicated vertices.
 *
 * @param {object} mesh
 * @param {Float32Array|Float64Array} mesh.positions - Triangle soup coordinates (9 floats/tri, Å)
 * @param {Float64Array|Float32Array} mesh.uniquePositions - Deduplicated coordinates (3 floats/vertex, Å)
 * @param {Uint32Array|Int32Array} mesh.indexOf - Triangle soup vertex -> unique vertex ID map
 * @param {Float64Array|Float32Array} mesh.uniqueValues - ESP values at unique vertices (Hartree/e)
 * @param {object} [options]
 * @param {number} [options.mergeRadiusAng=0.25] - Spatial NMS deduplication radius in Å
 * @param {number} [options.maxExtrema=12] - Maximum local minima and maxima returned each
 */
export function analyzeEspSurface(mesh, {mergeRadiusAng = 0.25, maxExtrema = 12} = {}) {
  const {positions, uniquePositions, indexOf, uniqueValues} = mesh ?? {};
  if (!positions?.length || !uniquePositions?.length || !indexOf?.length || !uniqueValues?.length) {
    return null;
  }
  const nUnique = Math.floor(uniquePositions.length / 3);
  const nTri = Math.floor(indexOf.length / 3);
  if (nUnique === 0 || nTri === 0 || uniqueValues.length < nUnique || positions.length < nTri * 9) {
    return null;
  }

  // Pass 1: Build vertex adjacency graph + compute triangle areas & area-weighted means.
  // Mixed-sign triangles are split along linearly interpolated V=0 crossings so positive and
  // negative regions contribute accurately to area, means, and Politzer variances.
  const adjacency = Array.from({length: nUnique}, () => new Set());
  const subAreas = [];
  const subValues = [];
  const subPositive = [];

  let totalArea = 0;
  let posArea = 0;
  let negArea = 0;
  let sumAll = 0;
  let sumPos = 0;
  let sumNeg = 0;

  const pushSubTriangle = (subArea, subVal, isPositive) => {
    if (!(subArea > 0)) return;
    subAreas.push(subArea);
    subValues.push(subVal);
    subPositive.push(isPositive);
    totalArea += subArea;
    sumAll += subArea * subVal;
    if (isPositive) {
      posArea += subArea;
      sumPos += subArea * subVal;
    } else {
      negArea += subArea;
      sumNeg += subArea * subVal;
    }
  };

  for (let t = 0; t < nTri; ++t) {
    const base = 3 * t;
    const ia = indexOf[base];
    const ib = indexOf[base + 1];
    const ic = indexOf[base + 2];
    if (ia === ib || ib === ic || ic === ia) continue;

    adjacency[ia].add(ib);
    adjacency[ia].add(ic);
    adjacency[ib].add(ia);
    adjacency[ib].add(ic);
    adjacency[ic].add(ia);
    adjacency[ic].add(ib);

    const va = uniqueValues[ia];
    const vb = uniqueValues[ib];
    const vc = uniqueValues[ic];
    if (!Number.isFinite(va) || !Number.isFinite(vb) || !Number.isFinite(vc)) continue;

    const p = 9 * t;
    const ux = positions[p + 3] - positions[p];
    const uy = positions[p + 4] - positions[p + 1];
    const uz = positions[p + 5] - positions[p + 2];
    const vx = positions[p + 6] - positions[p];
    const vy = positions[p + 7] - positions[p + 1];
    const vz = positions[p + 8] - positions[p + 2];
    const cx = uy * vz - uz * vy;
    const cy = uz * vx - ux * vz;
    const cz = ux * vy - uy * vx;
    const area = 0.5 * Math.hypot(cx, cy, cz);
    if (!(area > 0)) continue;

    // Fast path: all three vertices have the same sign (all >= 0 or all <= 0).
    const hasPos = va > 0 || vb > 0 || vc > 0;
    const hasNeg = va < 0 || vb < 0 || vc < 0;
    if (!hasPos || !hasNeg) {
      const vt = (va + vb + vc) / 3.0;
      pushSubTriangle(area, vt, !hasNeg);
      continue;
    }

    // Mixed-sign triangle: isolate the lone-sign vertex v0 vs the opposite-sign pair (v1, v2).
    // If one vertex is exactly 0, treat it as belonging to the non-lone pair so t1 or t2 = 1.
    const posCount = (va > 0 ? 1 : 0) + (vb > 0 ? 1 : 0) + (vc > 0 ? 1 : 0);
    const negCount = (va < 0 ? 1 : 0) + (vb < 0 ? 1 : 0) + (vc < 0 ? 1 : 0);
    const loneIsPos = posCount === 1 && negCount >= 1;
    let v0, v1, v2;
    if (loneIsPos) {
      if (va > 0) { v0 = va; v1 = vb; v2 = vc; }
      else if (vb > 0) { v0 = vb; v1 = vc; v2 = va; }
      else { v0 = vc; v1 = va; v2 = vb; }
    } else {
      if (va < 0) { v0 = va; v1 = vb; v2 = vc; }
      else if (vb < 0) { v0 = vb; v1 = vc; v2 = va; }
      else { v0 = vc; v1 = va; v2 = vb; }
    }
    // Linear zero-crossing parameters along edges (v0 -> v1) and (v0 -> v2).
    const t1 = v0 / (v0 - v1);
    const t2 = v0 / (v0 - v2);
    // Lone-sign corner sub-triangle (v0, p1, p2) has values (v0, 0, 0) and area fraction t1 * t2.
    pushSubTriangle(area * t1 * t2, v0 / 3.0, loneIsPos);
    // Opposite-sign quad (p1, v1, v2, p2) split into (p1, v1, v2) and (p1, v2, p2).
    pushSubTriangle(area * (1.0 - t1), (v1 + v2) / 3.0, !loneIsPos);
    pushSubTriangle(area * t1 * (1.0 - t2), v2 / 3.0, !loneIsPos);
  }

  if (!(totalArea > 0)) return null;

  const meanAllAu = sumAll / totalArea;
  const meanPosAu = posArea > 0 ? sumPos / posArea : 0;
  const meanNegAu = negArea > 0 ? sumNeg / negArea : 0;

  // Pass 2: Area-weighted Politzer internal charge separation Π and positive/negative variances.
  let piSum = 0;
  let varPosSum = 0;
  let varNegSum = 0;
  for (let s = 0; s < subAreas.length; ++s) {
    const area = subAreas[s];
    const vt = subValues[s];
    piSum += area * Math.abs(vt - meanAllAu);
    if (subPositive[s] && posArea > 0) {
      const diff = vt - meanPosAu;
      varPosSum += area * diff * diff;
    } else if (!subPositive[s] && negArea > 0) {
      const diff = vt - meanNegAu;
      varNegSum += area * diff * diff;
    }
  }

  const piAu = piSum / totalArea;
  const sigmaPosSqAu = posArea > 0 ? varPosSum / posArea : 0;
  const sigmaNegSqAu = negArea > 0 ? varNegSum / negArea : 0;
  const sigmaTotSqAu = sigmaPosSqAu + sigmaNegSqAu;
  const nu = sigmaTotSqAu > 1e-24
    ? (sigmaPosSqAu * sigmaNegSqAu) / (sigmaTotSqAu * sigmaTotSqAu)
    : 0;
  const nuSigmaTotSqAu = nu * sigmaTotSqAu;

  // Global min/max and 1-ring local extrema candidates.
  let globalMinVal = Infinity;
  let globalMaxVal = -Infinity;
  let globalMinIdx = -1;
  let globalMaxIdx = -1;
  const minCandidates = [];
  const maxCandidates = [];

  for (let u = 0; u < nUnique; ++u) {
    const v = uniqueValues[u];
    if (!Number.isFinite(v)) continue;
    if (v < globalMinVal) { globalMinVal = v; globalMinIdx = u; }
    if (v > globalMaxVal) { globalMaxVal = v; globalMaxIdx = u; }

    const nbrs = adjacency[u];
    if (nbrs.size === 0) continue;
    let isMin = true;
    let isMax = true;
    let strictlyLess = false;
    let strictlyGreater = false;
    for (const w of nbrs) {
      const vw = uniqueValues[w];
      if (!Number.isFinite(vw)) continue;
      if (v > vw) isMin = false;
      else if (v < vw) strictlyLess = true;
      if (v < vw) isMax = false;
      else if (v > vw) strictlyGreater = true;
      if (!isMin && !isMax) break;
    }
    if (isMin && strictlyLess) minCandidates.push(u);
    if (isMax && strictlyGreater) maxCandidates.push(u);
  }

  // Ensure global extrema are always represented even on flat plateau vertices.
  if (globalMinIdx >= 0 && !minCandidates.includes(globalMinIdx)) minCandidates.push(globalMinIdx);
  if (globalMaxIdx >= 0 && !maxCandidates.includes(globalMaxIdx)) maxCandidates.push(globalMaxIdx);

  minCandidates.sort((a, b) => uniqueValues[a] - uniqueValues[b]);
  maxCandidates.sort((a, b) => uniqueValues[b] - uniqueValues[a]);

  const mergeR2 = Math.max(0, mergeRadiusAng) ** 2;
  const dedupe = (candidates, kind) => {
    const kept = [];
    for (const idx of candidates) {
      if (kept.length >= maxExtrema) break;
      const x = uniquePositions[3 * idx];
      const y = uniquePositions[3 * idx + 1];
      const z = uniquePositions[3 * idx + 2];
      let tooClose = false;
      for (const prev of kept) {
        const dx = x - prev.position[0];
        const dy = y - prev.position[1];
        const dz = z - prev.position[2];
        if (dx * dx + dy * dy + dz * dz < mergeR2) {
          tooClose = true;
          break;
        }
      }
      if (tooClose) continue;
      const valueAu = uniqueValues[idx];
      kept.push({
        index: idx,
        kind,
        position: [x, y, z],
        valueAu,
        valueKcal: valueAu * KCAL_PER_EH,
      });
    }
    return kept;
  };

  const minima = dedupe(minCandidates, "min");
  const maxima = dedupe(maxCandidates, "max");
  const kcal2 = KCAL_PER_EH * KCAL_PER_EH;

  return {
    stats: {
      totalAreaAng2: totalArea,
      positiveAreaAng2: posArea,
      negativeAreaAng2: negArea,
      positiveAreaPct: (100 * posArea) / totalArea,
      negativeAreaPct: (100 * negArea) / totalArea,
      minAu: globalMinVal,
      maxAu: globalMaxVal,
      minKcal: globalMinVal * KCAL_PER_EH,
      maxKcal: globalMaxVal * KCAL_PER_EH,
      meanAllAu,
      meanAllKcal: meanAllAu * KCAL_PER_EH,
      meanPosAu,
      meanPosKcal: meanPosAu * KCAL_PER_EH,
      meanNegAu,
      meanNegKcal: meanNegAu * KCAL_PER_EH,
      piAu,
      piKcal: piAu * KCAL_PER_EH,
      sigmaPosSqAu,
      sigmaNegSqAu,
      sigmaTotSqAu,
      sigmaPosSqKcal2: sigmaPosSqAu * kcal2,
      sigmaNegSqKcal2: sigmaNegSqAu * kcal2,
      sigmaTotSqKcal2: sigmaTotSqAu * kcal2,
      nu,
      nuSigmaTotSqAu,
      nuSigmaTotSqKcal2: nuSigmaTotSqAu * kcal2,
    },
    minima,
    maxima,
  };
}

/** Build AO -> {atom, l} lookup arrays from an orbital basis snapshot. */
function buildAoMap(basisSnapshot) {
  const nao = basisSnapshot?.nao ?? 0;
  const aoAtom = new Int32Array(nao);
  const aoL = new Int32Array(nao);
  aoAtom.fill(-1);
  if (Array.isArray(basisSnapshot?.shells) && basisSnapshot.shells.length) {
    for (const sh of basisSnapshot.shells) {
      const begin = sh.aoBegin ?? 0;
      const count = sh.aoCount ?? 0;
      for (let i = 0; i < count && begin + i < nao; ++i) {
        aoAtom[begin + i] = sh.atom;
        aoL[begin + i] = sh.angularMomentum;
      }
    }
  } else if (Array.isArray(basisSnapshot?.aos) && basisSnapshot.aos.length === nao) {
    for (let i = 0; i < nao; ++i) {
      aoAtom[i] = basisSnapshot.aos[i].atom ?? 0;
      const term = basisSnapshot.aos[i].terms?.[0];
      aoL[i] = term ? (term[0] + term[1] + term[2]) : 0;
    }
  }
  return {aoAtom, aoL};
}

/**
 * Compute per-MO atomic, angular-momentum (s/p/d/f), atom-shell, and contracted-shell
 * composition.
 *
 * Uses exact Mulliken weights w_μ = C_μi (S C_i)_μ when an AO overlap matrix `overlap`
 * (or `basisSnapshot.overlap`, nao x nao row-major) is available, falling back to SCPA
 * (Ros-Schuit normalized c_μi²) otherwise.
 */
export function computeMoComposition(basisSnapshot, numbers, {
  spin = 0,
  moIndex = 0,
  method = "auto",
  overlap = null,
} = {}) {
  const channel = basisSnapshot?.channels?.[spin];
  const nao = basisSnapshot?.nao ?? 0;
  const natom = basisSnapshot?.natom ?? numbers?.length ?? 0;
  if (!channel || !nao || !natom || moIndex < 0 || moIndex >= nao) return null;
  if (!channel.moVectors || channel.moVectors.length < (moIndex + 1) * nao) return null;

  const {aoAtom, aoL} = buildAoMap(basisSnapshot);
  const offset = moIndex * nao;
  const resolvedOverlap = overlap ?? basisSnapshot?.overlap ?? null;
  const useMulliken = (method === "mulliken" || method === "auto") &&
    resolvedOverlap && resolvedOverlap.length === nao * nao;

  const weights = new Float64Array(nao);
  let totalWeight = 0;
  if (useMulliken) {
    for (let mu = 0; mu < nao; ++mu) {
      const cMu = channel.moVectors[offset + mu];
      let sc = 0;
      const row = mu * nao;
      for (let nu = 0; nu < nao; ++nu) sc += resolvedOverlap[row + nu] * channel.moVectors[offset + nu];
      const w = cMu * sc;
      weights[mu] = w;
      totalWeight += w;
    }
  } else {
    for (let mu = 0; mu < nao; ++mu) {
      const cMu = channel.moVectors[offset + mu];
      const w = cMu * cMu;
      weights[mu] = w;
      totalWeight += w;
    }
  }
  const invTotal = Math.abs(totalWeight) > 1e-18 ? 100.0 / totalWeight : 0;

  const atomPct = new Float64Array(natom);
  const shellPct = [0, 0, 0, 0];
  const atomShellPct = Array.from({length: natom}, () => [0, 0, 0, 0]);
  for (let mu = 0; mu < nao; ++mu) {
    const pct = weights[mu] * invTotal;
    const atom = aoAtom[mu];
    const l = aoL[mu];
    if (atom >= 0 && atom < natom) {
      atomPct[atom] += pct;
      if (l >= 0 && l < 4) atomShellPct[atom][l] += pct;
    }
    if (l >= 0 && l < 4) shellPct[l] += pct;
  }

  const byAtom = [];
  const byAtomShell = [];
  const elementTotals = new Map();
  for (let a = 0; a < natom; ++a) {
    const z = numbers?.[a] ?? 0;
    const symbol = elements[z] || `X${a + 1}`;
    const label = `${symbol}${a + 1}`;
    const pct = atomPct[a];
    const shellsObj = {
      s: atomShellPct[a][0],
      p: atomShellPct[a][1],
      d: atomShellPct[a][2],
      f: atomShellPct[a][3],
    };
    byAtom.push({atomIndex: a, atomicNumber: z, symbol, label, percent: pct, byShell: shellsObj});
    for (let l = 0; l < 4; ++l) {
      if (Math.abs(atomShellPct[a][l]) >= 0.05) {
        byAtomShell.push({
          atomIndex: a,
          atomicNumber: z,
          symbol,
          label,
          angularMomentum: l,
          shell: SHELL_NAMES[l],
          percent: atomShellPct[a][l],
        });
      }
    }
    elementTotals.set(symbol, {
      symbol,
      atomicNumber: z,
      percent: (elementTotals.get(symbol)?.percent ?? 0) + pct,
    });
  }
  byAtom.sort((a, b) => b.percent - a.percent);
  byAtomShell.sort((a, b) => Math.abs(b.percent) - Math.abs(a.percent));
  const byElement = [...elementTotals.values()].sort((a, b) => b.percent - a.percent);

  const byBasisShell = [];
  if (Array.isArray(basisSnapshot?.shells) && basisSnapshot.shells.length) {
    basisSnapshot.shells.forEach((sh, idx) => {
      const begin = sh.aoBegin ?? 0;
      const count = sh.aoCount ?? 0;
      let pct = 0;
      for (let i = 0; i < count && begin + i < nao; ++i) pct += weights[begin + i] * invTotal;
      if (Math.abs(pct) >= 0.05) {
        const a = sh.atom ?? 0;
        const z = numbers?.[a] ?? 0;
        const symbol = elements[z] || `X${a + 1}`;
        const l = sh.angularMomentum ?? 0;
        byBasisShell.push({
          shellIndex: idx + 1,
          atomIndex: a,
          symbol,
          label: `${symbol}${a + 1}`,
          angularMomentum: l,
          shell: SHELL_NAMES[l] ?? `l${l}`,
          percent: pct,
        });
      }
    });
    byBasisShell.sort((a, b) => Math.abs(b.percent) - Math.abs(a.percent));
  }

  const energyEh = channel.energies?.[moIndex] ?? NaN;
  const occupied = moIndex < (channel.occupied ?? 0);
  return {
    method: useMulliken ? "mulliken" : "scpa",
    spin,
    moIndex,
    occupied,
    energyEh,
    energyEv: energyEh * EV_PER_EH,
    byAtom,
    byAtomShell,
    byBasisShell,
    byElement,
    byShell: {
      s: shellPct[0],
      p: shellPct[1],
      d: shellPct[2],
      f: shellPct[3],
    },
    shellLabels: SHELL_NAMES,
  };
}

/**
 * Compute Gaussian- or Lorentzian-broadened TDOS and element-resolved PDOS curves.
 *
 * Works with either a full `basisSnapshot` (yielding exact TDOS + element PDOS with
 * Σ_X PDOS_X(E) === TDOS(E)) or an energies-only `orbitals` payload (TDOS only).
 */
export function computeDosCurves(source, numbers, {
  spin = 0,
  fwhmEv = 0.8,
  lineShape = "gaussian",
  points = 260,
  minEv,
  maxEv,
  overlap = null,
} = {}) {
  const channel = source?.channels?.[spin];
  const energiesEh = channel?.energies;
  if (!Array.isArray(energiesEh) || !energiesEh.length) return null;

  const nmo = energiesEh.length;
  const energiesEv = new Float64Array(nmo);
  for (let i = 0; i < nmo; ++i) energiesEv[i] = energiesEh[i] * EV_PER_EH;

  const occ = Number.isInteger(channel.occupied) ? channel.occupied : 0;
  const homoEv = occ > 0 && occ <= nmo ? energiesEv[occ - 1] : null;
  const lumoEv = occ >= 0 && occ < nmo ? energiesEv[occ] : null;
  const fermiEv = homoEv !== null && lumoEv !== null
    ? 0.5 * (homoEv + lumoEv)
    : (homoEv ?? lumoEv ?? 0);
  const gapEv = homoEv !== null && lumoEv !== null ? lumoEv - homoEv : null;

  const specMin = Math.min(...energiesEv);
  const specMax = Math.max(...energiesEv);
  const padEv = Math.max(2.5, 3 * (Math.max(0.05, Number(fwhmEv) || 0.8)));
  // Always keep both HOMO and LUMO (plus peak broadening margin) inside the default DOS window,
  // even for wide-gap molecules such as H2 (~34 eV), while preserving explicit minEv/maxEv.
  let defaultLo = Math.max(specMin - padEv, fermiEv - 18);
  let defaultHi = Math.min(specMax + padEv, fermiEv + 12);
  if (homoEv !== null) defaultLo = Math.min(defaultLo, homoEv - padEv);
  if (lumoEv !== null) defaultHi = Math.max(defaultHi, lumoEv + padEv);
  const lo = Number.isFinite(minEv) ? minEv : defaultLo;
  const hi = Number.isFinite(maxEv) ? maxEv : defaultHi;
  const xMin = Math.min(lo, hi - 1);
  const xMax = Math.max(hi, xMin + 1);

  // Determine unique elements in order of appearance for PDOS curves.
  const hasVectors = Boolean(channel.moVectors && source?.nao === nmo && Array.isArray(numbers) && numbers.length);
  const uniqueElements = [];
  const elementToIdx = new Map();
  if (hasVectors) {
    for (const z of numbers) {
      const sym = elements[z] || `Z${z}`;
      if (!elementToIdx.has(sym)) {
        elementToIdx.set(sym, uniqueElements.length);
        uniqueElements.push({symbol: sym, atomicNumber: z});
      }
    }
  }

  // Precompute element weights [elemIdx][moIdx] summing to 1.0 per MO.
  const nElem = uniqueElements.length;
  const elemWeights = Array.from({length: nElem}, () => new Float64Array(nmo));
  const resolvedOverlap = overlap ?? source?.overlap ?? null;
  if (hasVectors && nElem > 0) {
    for (let mo = 0; mo < nmo; ++mo) {
      const comp = computeMoComposition(source, numbers, {spin, moIndex: mo, overlap: resolvedOverlap});
      if (!comp) continue;
      for (const item of comp.byElement) {
        const idx = elementToIdx.get(item.symbol);
        if (idx !== undefined) elemWeights[idx][mo] = item.percent / 100.0;
      }
    }
  }

  const width = Math.max(0.05, Number(fwhmEv) || 0.8);
  const sigma = width / (2 * Math.sqrt(2 * Math.LN2));
  const inv2Sigma2 = 1 / (2 * sigma * sigma);
  const gaussNorm = 1 / (sigma * Math.sqrt(2 * Math.PI));
  const gamma = width / 2;
  const gamma2 = gamma * gamma;
  const lorentzNorm = gamma / Math.PI;
  const useLorentz = lineShape === "lorentzian";

  const xs = new Float64Array(points);
  const tdos = new Float64Array(points);
  const pdos = uniqueElements.map((el, idx) => ({
    symbol: el.symbol,
    atomicNumber: el.atomicNumber,
    color: PDOS_PALETTE[idx % PDOS_PALETTE.length],
    ys: new Float64Array(points),
  }));

  let maxDos = 0;
  let minDos = 0;
  for (let p = 0; p < points; ++p) {
    const e = xMin + (p / Math.max(1, points - 1)) * (xMax - xMin);
    xs[p] = e;
    let total = 0;
    for (let mo = 0; mo < nmo; ++mo) {
      const de = e - energiesEv[mo];
      const kernel = useLorentz
        ? lorentzNorm / (de * de + gamma2)
        : gaussNorm * Math.exp(-de * de * inv2Sigma2);
      if (kernel < 1e-12) continue;
      total += kernel;
      for (let el = 0; el < nElem; ++el) {
        pdos[el].ys[p] += elemWeights[el][mo] * kernel;
      }
    }
    tdos[p] = total;
    if (total > maxDos) maxDos = total;
    for (let el = 0; el < nElem; ++el) {
      const v = pdos[el].ys[p];
      if (v > maxDos) maxDos = v;
      if (v < minDos) minDos = v;
    }
  }

  return {
    spin,
    fwhmEv: width,
    lineShape: useLorentz ? "lorentzian" : "gaussian",
    xMin,
    xMax,
    minDos,
    maxDos,
    homoEv,
    lumoEv,
    fermiEv,
    gapEv,
    xs,
    tdos,
    pdos,
    energiesEv,
    occupied: occ,
  };
}

/** Render a publication-quality TDOS + Element PDOS SVG spectrum with HOMO/LUMO markers. */
export function renderDosSvg(dos, labels = {}) {
  if (!dos?.xs?.length) return "";
  let rawMax = Number.isFinite(dos.maxDos) ? dos.maxDos : 0;
  let rawMin = Number.isFinite(dos.minDos) ? dos.minDos : 0;
  for (let i = 0; i < dos.tdos.length; ++i) {
    if (dos.tdos[i] > rawMax) rawMax = dos.tdos[i];
    if (dos.tdos[i] < rawMin) rawMin = dos.tdos[i];
  }
  for (const series of dos.pdos ?? []) {
    for (let i = 0; i < series.ys.length; ++i) {
      if (series.ys[i] > rawMax) rawMax = series.ys[i];
      if (series.ys[i] < rawMin) rawMin = series.ys[i];
    }
  }
  if (!(rawMax > 0 || rawMin < 0)) return "";
  const width = 460;
  const height = 148;
  const padL = 38;
  const padR = 14;
  const padT = 22;
  const padB = 24;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const span = Math.max(dos.xMax - dos.xMin, 1e-6);
  const yMax = Math.max(0, rawMax) * 1.08;
  const yMin = Math.min(0, rawMin) * 1.08;
  const ySpan = Math.max(yMax - yMin, 1e-12);
  const xAt = e => padL + ((e - dos.xMin) / span) * plotW;
  const yAt = v => padT + plotH - ((v - yMin) / ySpan) * plotH;

  const toPolyline = ys => {
    const pts = [];
    for (let i = 0; i < dos.xs.length; ++i) {
      pts.push(`${xAt(dos.xs[i]).toFixed(1)},${yAt(ys[i]).toFixed(1)}`);
    }
    return pts.join(" ");
  };

  const tdosPts = toPolyline(dos.tdos);
  const baseY = (padT + plotH).toFixed(1);
  const zeroYVal = yAt(0);
  const zeroY = zeroYVal.toFixed(1);
  const areaPts = `${xAt(dos.xMin).toFixed(1)},${zeroY} ${tdosPts} ${xAt(dos.xMax).toFixed(1)},${zeroY}`;

  // Stick ticks along the zero baseline for occupied (teal) and virtual (slate) MO levels.
  const sticks = [];
  for (let i = 0; i < dos.energiesEv.length; ++i) {
    const e = dos.energiesEv[i];
    if (e < dos.xMin || e > dos.xMax) continue;
    const x = xAt(e).toFixed(1);
    const isOcc = i < dos.occupied;
    const stroke = isOcc ? "var(--chart-primary, #1d5b47)" : "var(--chart-muted, #8a9b94)";
    sticks.push(`<line x1="${x}" y1="${Math.max(padT, zeroYVal - 6).toFixed(1)}" x2="${x}" y2="${zeroY}" stroke="${stroke}" stroke-width="1.2" opacity="0.75"/>`);
  }

  const pdosPaths = dos.pdos.map(series =>
    `<polyline fill="none" stroke="${series.color}" stroke-width="1.45" stroke-linejoin="round" points="${toPolyline(series.ys)}"/>`,
  ).join("");

  // Fermi / HOMO-LUMO gap markers.
  let markers = "";
  if (Number.isFinite(dos.fermiEv) && dos.fermiEv >= dos.xMin && dos.fermiEv <= dos.xMax) {
    const fx = xAt(dos.fermiEv).toFixed(1);
    markers += `<line x1="${fx}" y1="${padT}" x2="${fx}" y2="${baseY}" stroke="var(--chart-secondary, #c87d2e)" stroke-width="1.2" stroke-dasharray="3 2"/>`;
  }
  if (Number.isFinite(dos.homoEv) && Number.isFinite(dos.lumoEv) &&
      dos.homoEv >= dos.xMin && dos.lumoEv <= dos.xMax) {
    const hx = xAt(dos.homoEv);
    const lx = xAt(dos.lumoEv);
    markers += `<rect x="${hx.toFixed(1)}" y="${padT}" width="${Math.max(1, lx - hx).toFixed(1)}" height="${plotH}" fill="var(--chart-secondary, #c87d2e)" opacity="0.09"/>`;
  }

  // Inline compact legend along the top bar.
  const tdosLabel = escapeXml(labels.tdosLabel ?? "TDOS");
  let legendX = padL;
  const legendItems = [
    `<text x="${legendX}" y="12" font-size="9.2" font-weight="700" fill="var(--chart-primary, #1d5b47)">— ${tdosLabel}</text>`,
  ];
  legendX += 46;
  for (const series of dos.pdos.slice(0, 6)) {
    legendItems.push(
      `<text x="${legendX}" y="12" font-size="9" font-weight="650" fill="${series.color}">— ${escapeXml(series.symbol)}</text>`,
    );
    legendX += 28 + series.symbol.length * 5;
  }
  const gapBadge = Number.isFinite(dos.gapEv)
    ? `<text x="${padL + plotW}" y="12" text-anchor="end" font-size="9" font-weight="650" fill="var(--chart-secondary, #a8621c)">${escapeXml(labels.gapPrefix ?? "Gap")} ${dos.gapEv.toFixed(2)} eV</text>`
    : "";

  const aria = escapeXml(labels.dosAria ?? "Electronic density of states (TDOS / PDOS)");
  const xAxisTitle = escapeXml(labels.xAxisLabel ?? "Energy (eV)");
  const hasNegative = yMin < -1e-9;
  const zeroGuide = hasNegative
    ? `<line x1="${padL}" y1="${zeroY}" x2="${padL + plotW}" y2="${zeroY}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="0.9" stroke-dasharray="3 2"/>`
    : "";
  const yTicks = [
    `<text x="${padL - 5}" y="${padT + 4}" text-anchor="end" font-size="8.5" fill="var(--chart-muted, #52645e)">${rawMax.toFixed(1)}</text>`,
    `<text x="${padL - 5}" y="${zeroY}" text-anchor="end" font-size="8.5" fill="var(--chart-muted, #52645e)">0</text>`,
    ...(hasNegative ? [`<text x="${padL - 5}" y="${baseY}" text-anchor="end" font-size="8.5" fill="var(--chart-muted, #52645e)">${rawMin.toFixed(1)}</text>`] : []),
  ].join("");
  return [
    `<svg class="dos-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${aria}">`,
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${baseY}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>`,
    `<line x1="${padL}" y1="${baseY}" x2="${padL + plotW}" y2="${baseY}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>`,
    zeroGuide,
    markers,
    `<polygon fill="var(--chart-fill, #23634f1e)" points="${areaPts}"/>`,
    `<polyline fill="none" stroke="var(--chart-primary, #1d5b47)" stroke-width="1.9" stroke-linejoin="round" points="${tdosPts}"/>`,
    pdosPaths,
    sticks.join(""),
    yTicks,
    `<text x="${padL}" y="${height - 6}" font-size="9" fill="var(--chart-muted, #52645e)">${dos.xMin.toFixed(1)} eV</text>`,
    `<text x="${padL + plotW / 2}" y="${height - 6}" text-anchor="middle" font-size="9" fill="var(--chart-muted, #52645e)">${xAxisTitle}</text>`,
    `<text x="${padL + plotW}" y="${height - 6}" text-anchor="end" font-size="9" fill="var(--chart-muted, #52645e)">${dos.xMax.toFixed(1)} eV</text>`,
    legendItems.join(""),
    gapBadge,
    `</svg>`,
  ].join("");
}
