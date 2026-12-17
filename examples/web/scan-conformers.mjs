import {inferAdjacency, setBondAngle, setBondLength, setDihedralAngle} from "./builder.mjs";
import {ENERGY_UNITS} from "./charts.mjs";
import {elements, formatXYZ} from "./molecule.mjs";

const KCAL_PER_EH = ENERGY_UNITS.kcal.factor;
const KJ_PER_EH = ENERGY_UNITS.kj.factor;
const EV_PER_EH = ENERGY_UNITS.ev.factor;
// CODATA 2018/2022 exact molar gas constant R in kJ/(mol*K).
const GAS_CONSTANT_KJ_MOL_K = 8.31446261815324e-3;

/** Wrap any angle in degrees into (-180, 180] for setDihedralAngle compatibility. */
export function wrapDihedralDegrees(deg) {
  let a = ((deg + 180) % 360 + 360) % 360 - 180;
  if (a <= -180) a += 360;
  return a;
}

/**
 * Parse 1-based atom indices (e.g., "1 2 3 4" or "1,2,3,4") into 0-based unique indices.
 * Returns null if invalid or length is not in {2, 3, 4}.
 */
export function parseAtomIndices(text, atomCount) {
  const tokens = String(text ?? "").trim().split(/[\s,;:-]+/).filter(Boolean);
  if (tokens.length < 2 || tokens.length > 4) return null;
  const indices = [];
  const seen = new Set();
  for (const tok of tokens) {
    const val = Number(tok);
    if (!Number.isInteger(val) || val < 1 || val > atomCount) return null;
    const idx = val - 1;
    if (seen.has(idx)) return null;
    seen.add(idx);
    indices.push(idx);
  }
  return indices;
}

/** Generate N evenly spaced scan values from start to end (inclusive). */
export function buildScanCoordinateValues(start, end, steps) {
  const n = Math.max(2, Math.min(100, Math.round(Number(steps) || 2)));
  const s = Number(start);
  const e = Number(end);
  if (!Number.isFinite(s) || !Number.isFinite(e)) {
    throw new Error("Scan start and end values must be finite numbers.");
  }
  const values = [];
  for (let i = 0; i < n; ++i) {
    values.push(s + ((e - s) * i) / (n - 1));
  }
  return values;
}

/** Apply a 1D scan coordinate value (bond Å, angle °, or dihedral °) to a molecule model. */
export function buildScanGeometry(model, atoms, targetValue) {
  if (atoms.length === 2) {
    return setBondLength(model, atoms[0], atoms[1], targetValue);
  }
  if (atoms.length === 3) {
    return setBondAngle(model, atoms[0], atoms[1], atoms[2], targetValue);
  }
  if (atoms.length === 4) {
    return setDihedralAngle(model, atoms[0], atoms[1], atoms[2], atoms[3], wrapDihedralDegrees(targetValue));
  }
  throw new Error("1D scan requires 2 (bond), 3 (angle), or 4 (dihedral) atoms.");
}

/** Summarize relative energies, global minimum, and barrier height for a completed or partial scan. */
export function summarizeScan(points, unit = "kcal") {
  const valid = points.filter(p => Number.isFinite(p?.energy));
  if (!valid.length) return null;
  const spec = ENERGY_UNITS[unit] ?? ENERGY_UNITS.kcal;
  let minEnergy = Infinity;
  let maxEnergy = -Infinity;
  let minIndex = -1;
  let maxIndex = -1;
  for (let i = 0; i < points.length; ++i) {
    const e = points[i]?.energy;
    if (!Number.isFinite(e)) continue;
    if (e < minEnergy) { minEnergy = e; minIndex = i; }
    if (e > maxEnergy) { maxEnergy = e; maxIndex = i; }
  }
  const relative = points.map(p => Number.isFinite(p?.energy) ? (p.energy - minEnergy) * spec.factor : null);
  return {
    unit,
    symbol: spec.symbol,
    minEnergy,
    maxEnergy,
    minIndex,
    maxIndex,
    barrier: (maxEnergy - minEnergy) * spec.factor,
    relative,
  };
}

function escapeXml(text) {
  return String(text).replace(/[&<>"]/g, ch => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;",
  }[ch]));
}

/**
 * Render an interactive SVG 1D PES energy curve with clickable step markers,
 * global minimum highlight, and barrier height annotation.
 */
export function renderPesScanSvg(points, activeIndex = -1, options = {}) {
  const unit = options.unit ?? "kcal";
  const summary = summarizeScan(points, unit);
  if (!summary) return "";

  const width = 560;
  const height = 220;
  const padL = 58;
  const padR = 24;
  const padT = 26;
  const padB = 38;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const validEntries = [];
  for (let i = 0; i < points.length; ++i) {
    if (Number.isFinite(summary.relative[i])) {
      validEntries.push({index: i, xVal: points[i].coordinate, yVal: summary.relative[i], energy: points[i].energy});
    }
  }
  if (!validEntries.length) return "";

  const allX = points.map(p => p.coordinate);
  const xMin = Math.min(...allX);
  const xMax = Math.max(...allX);
  const xSpan = Math.abs(xMax - xMin) > 1e-9 ? xMax - xMin : 1;

  const yMaxRaw = Math.max(...validEntries.map(e => e.yVal));
  const yMax = yMaxRaw > 1e-6 ? yMaxRaw * 1.15 : 1.0;

  const mapX = x => padL + ((x - xMin) / xSpan) * plotW;
  const mapY = y => padT + plotH - (y / yMax) * plotH;

  const polyPts = validEntries.map(e => `${mapX(e.xVal).toFixed(1)},${mapY(e.yVal).toFixed(1)}`).join(" ");
  const areaPts = validEntries.length >= 2
    ? `${mapX(validEntries[0].xVal).toFixed(1)},${(padT + plotH).toFixed(1)} ${polyPts} ${mapX(validEntries.at(-1).xVal).toFixed(1)},${(padT + plotH).toFixed(1)}`
    : "";

  const xLabel = escapeXml(options.xLabel ?? "Coordinate");
  const yLabel = escapeXml(`ΔE (${summary.symbol})`);
  const aria = escapeXml(options.ariaLabel ?? "1D Potential Energy Surface Scan");
  const barrierText = validEntries.length >= 2
    ? `ΔE‡ = ${summary.barrier.toFixed(2)} ${summary.symbol}`
    : "";

  const yTicks = [0, 0.5 * yMax, yMax];
  const gridLines = yTicks.map(val => {
    const y = mapY(val).toFixed(1);
    return `<line x1="${padL}" y1="${y}" x2="${width - padR}" y2="${y}" stroke="var(--chart-axis)" stroke-dasharray="3 3" stroke-opacity="0.6"/>`
      + `<text x="${padL - 8}" y="${(Number(y) + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="var(--chart-muted)">${val.toFixed(val < 10 ? 2 : 1)}</text>`;
  }).join("");

  const xTicks = [xMin, 0.5 * (xMin + xMax), xMax];
  const xTickLabels = xTicks.map(val => {
    const x = mapX(val).toFixed(1);
    return `<text x="${x}" y="${height - 18}" text-anchor="middle" font-size="10" fill="var(--chart-muted)">${val.toFixed(Math.abs(xSpan) < 5 ? 2 : 0)}</text>`;
  }).join("");

  const markers = validEntries.map(e => {
    const cx = mapX(e.xVal).toFixed(1);
    const cy = mapY(e.yVal).toFixed(1);
    const isActive = e.index === activeIndex;
    const isMin = e.index === summary.minIndex;
    const isMax = validEntries.length >= 2 && e.index === summary.maxIndex && summary.barrier > 1e-5;
    const r = isActive ? 6 : (isMin || isMax ? 5 : 4);
    const fill = isActive ? "var(--chart-secondary)"
      : isMin ? "var(--chart-primary)"
        : isMax ? "var(--chart-imag)"
          : "var(--surface)";
    const stroke = isActive ? "var(--chart-secondary)"
      : isMax ? "var(--chart-imag)"
        : "var(--chart-primary)";
    const title = `#${e.index + 1}: ${e.xVal.toFixed(2)} · ΔE = ${e.yVal.toFixed(3)} ${summary.symbol} (${e.energy.toFixed(6)} Eₕ)`;
    return `<g class="pes-point" data-scan-index="${e.index}" tabindex="0" role="button" aria-label="${escapeXml(title)}">`
      + `<title>${escapeXml(title)}</title>`
      + `<circle cx="${cx}" cy="${cy}" r="11" fill="transparent"/>`
      + `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${fill}" stroke="${stroke}" stroke-width="2"/>`
      + `</g>`;
  }).join("");

  return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="${aria}" xmlns="http://www.w3.org/2000/svg">`
    + gridLines
    + `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--chart-axis)" stroke-width="1.2"/>`
    + `<line x1="${padL}" y1="${padT + plotH}" x2="${width - padR}" y2="${padT + plotH}" stroke="var(--chart-axis)" stroke-width="1.2"/>`
    + (areaPts ? `<polygon points="${areaPts}" fill="var(--chart-fill)"/>` : "")
    + (validEntries.length >= 2 ? `<polyline points="${polyPts}" fill="none" stroke="var(--chart-primary)" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>` : "")
    + markers
    + xTickLabels
    + `<text x="${padL + plotW / 2}" y="${height - 4}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--chart-muted)">${xLabel}</text>`
    + `<text x="14" y="${padT + plotH / 2}" text-anchor="middle" font-size="11" font-weight="600" fill="var(--chart-muted)" transform="rotate(-90 14 ${padT + plotH / 2})">${yLabel}</text>`
    + (barrierText ? `<text x="${width - padR}" y="16" text-anchor="end" font-size="11" font-weight="700" fill="var(--chart-primary)">${escapeXml(barrierText)}</text>` : "")
    + `</svg>`;
}

/** Export 1D scan trajectory as multi-frame XYZ text. */
export function exportScanXyz(points, numbers) {
  const summary = summarizeScan(points, "kcal");
  const minE = summary?.minEnergy ?? 0;
  return points
    .filter(p => p?.coordinates)
    .map((p, idx) => {
      const ePart = Number.isFinite(p.energy)
        ? `E = ${p.energy.toFixed(8)} Eh · dE = ${((p.energy - minE) * KCAL_PER_EH).toFixed(3)} kcal/mol`
        : "unconverged";
      return formatXYZ(numbers, p.coordinates, `Scan step ${idx + 1} · coord = ${p.coordinate.toFixed(4)} · ${ePart}`);
    })
    .join("");
}

/** Export 1D scan results as CSV text. */
export function exportScanCsv(points) {
  const summary = summarizeScan(points, "kcal");
  const minE = summary?.minEnergy ?? 0;
  const rows = ["step,coordinate,energy_eh,delta_kcal_mol,delta_kj_mol,delta_ev"];
  points.forEach((p, idx) => {
    const e = p?.energy;
    if (Number.isFinite(e)) {
      const de = e - minE;
      rows.push([
        idx + 1,
        p.coordinate.toFixed(6),
        e.toFixed(10),
        (de * KCAL_PER_EH).toFixed(6),
        (de * KJ_PER_EH).toFixed(6),
        (de * EV_PER_EH).toFixed(6),
      ].join(","));
    } else {
      rows.push(`${idx + 1},${p.coordinate.toFixed(6)},,,,`);
    }
  });
  return `${rows.join("\n")}\n`;
}

// ---- Molclus-Style Conformer Search & Boltzmann Distribution ----

/** Return true if removing edge (u, v) disconnects u and v (meaning the bond is acyclic / not in a ring). */
function isBridgeEdge(adj, u, v) {
  const visited = new Uint8Array(adj.length);
  const queue = [u];
  visited[u] = 1;
  for (let head = 0; head < queue.length; ++head) {
    const cur = queue[head];
    for (const next of adj[cur]) {
      if ((cur === u && next === v) || (cur === v && next === u)) continue;
      if (next === v) return false;
      if (!visited[next]) {
        visited[next] = 1;
        queue.push(next);
      }
    }
  }
  return true;
}

/** Estimate whether bond (u, v) is a single bond (safe to rotate) rather than double/triple/aromatic. */
function isSingleBond(numbers, coords, u, v) {
  const dx = coords[3 * u] - coords[3 * v];
  const dy = coords[3 * u + 1] - coords[3 * v + 1];
  const dz = coords[3 * u + 2] - coords[3 * v + 2];
  const d = Math.hypot(dx, dy, dz);
  const a = Math.min(numbers[u], numbers[v]);
  const b = Math.max(numbers[u], numbers[v]);
  if (a === 6 && b === 6) return d >= 1.44;
  if (a === 6 && b === 7) return d >= 1.38;
  if (a === 6 && b === 8) return d >= 1.30;
  if (a === 7 && b === 7) return d >= 1.33;
  if (a === 7 && b === 8) return d >= 1.29;
  if (a === 6 && b === 16) return d >= 1.70;
  return true;
}

/** True if atom node acts as a symmetric 3-fold terminal cap (e.g., -CH3, -CF3, -NH3) attached via parent. */
function isSymmetricTerminalCap(numbers, adj, node, parent) {
  const others = adj[node].filter(k => k !== parent);
  if (others.length === 0) return true; // Monovalent terminal atom (H, F, Cl, =O, etc.).
  // Symmetric 3-fold cap: all >=3 remaining neighbors are identical monovalent atoms (e.g. -CH3, -CF3).
  if (others.length >= 3) {
    const z0 = numbers[others[0]];
    if (others.every(k => numbers[k] === z0 && adj[k].length === 1)) {
      return true;
    }
  }
  return false;
}

/**
 * Automatically detect acyclic non-terminal single rotatable bonds.
 * Each returned entry provides canonical 0-based dihedral atoms [a, b, c, d] and a human label.
 */
export function detectRotatableBonds(numbers, coordinates, options = {}) {
  const excludePolarTerminal = Boolean(options.excludePolarTerminal);
  const n = numbers.length;
  const adj = inferAdjacency(numbers, coordinates);
  const bonds = [];

  for (let b = 0; b < n; ++b) {
    if (numbers[b] === 1 || adj[b].length < 2) continue;
    for (const c of adj[b]) {
      if (c <= b || numbers[c] === 1 || adj[c].length < 2) continue;
      if (!isSingleBond(numbers, coordinates, b, c)) continue;
      if (!isBridgeEdge(adj, b, c)) continue;
      if (isSymmetricTerminalCap(numbers, adj, b, c) || isSymmetricTerminalCap(numbers, adj, c, b)) continue;
      if (excludePolarTerminal) {
        const bOthers = adj[b].filter(k => k !== c);
        const cOthers = adj[c].filter(k => k !== b);
        if (bOthers.every(k => numbers[k] === 1) || cOthers.every(k => numbers[k] === 1)) continue;
      }
      // Prefer heavy flanking atoms for well-defined backbone dihedrals.
      const pickFlank = (center, other) => {
        const cands = adj[center].filter(k => k !== other);
        cands.sort((i, j) => (numbers[j] > 1 ? 1 : 0) - (numbers[i] > 1 ? 1 : 0) || i - j);
        return cands[0];
      };
      const a = pickFlank(b, c);
      const d = pickFlank(c, b);
      if (a === undefined || d === undefined || a === d) continue;
      bonds.push({
        atoms: [a, b, c, d],
        bond: [b, c],
        label: `${elements[numbers[b]]}${b + 1}–${elements[numbers[c]]}${c + 1}`,
      });
    }
  }
  return bonds;
}

/** Deterministic Mulberry32 PRNG for reproducible conformer sampling. */
function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Check whether any non-bonded pair of atoms is closer than minDist (Å). */
export function hasStericClash(numbers, coordinates, adj, minDist = 0.7) {
  const n = numbers.length;
  const minD2 = minDist * minDist;
  for (let i = 0; i < n; ++i) {
    const bonded = new Set(adj[i]);
    const xi = coordinates[3 * i], yi = coordinates[3 * i + 1], zi = coordinates[3 * i + 2];
    for (let j = i + 1; j < n; ++j) {
      if (bonded.has(j)) continue;
      const dx = xi - coordinates[3 * j];
      const dy = yi - coordinates[3 * j + 1];
      const dz = zi - coordinates[3 * j + 2];
      if (dx * dx + dy * dy + dz * dz < minD2) return true;
    }
  }
  return false;
}

/**
 * Generate up to `count` diverse, clash-free initial conformers by systematic (1 torsion)
 * or Latin-hypercube (>1 torsions) torsion sampling.
 */
export function generateInitialConformers(model, rotatableBonds, count = 12, options = {}) {
  const targetCount = Math.max(1, Math.min(48, Math.round(Number(count) || 12)));
  const minDist = options.minDist ?? 0.7;
  const seed = options.seed ?? 20261217;
  const adj = inferAdjacency(model.numbers, model.coordinates);

  const initial = {
    index: 0,
    numbers: model.numbers.slice(),
    coordinates: model.coordinates.slice(),
    torsions: [],
  };
  if (!rotatableBonds.length || targetCount === 1) return [initial];

  const conformers = [initial];
  const rand = mulberry32(seed);
  const d = rotatableBonds.length;

  if (d === 1) {
    // Systematic grid over (-180, 180] with a small symmetry-breaking offset (+7°)
    // so eclipsed saddle points (0°, ±120°) slide cleanly downhill during optimization.
    const [a, b, c, e] = rotatableBonds[0].atoms;
    const step = 360 / targetCount;
    const candidates = [];
    for (let k = 0; k < targetCount; ++k) {
      candidates.push(wrapDihedralDegrees(180 + 7 + k * step));
    }
    // Include initial geometry (index 0) and fill the remaining targetCount - 1 slots systematically.
    for (const deg of candidates) {
      if (conformers.length >= targetCount) break;
      try {
        const next = setDihedralAngle(model, a, b, c, e, deg);
        if (!hasStericClash(next.numbers, next.coordinates, adj, minDist)) {
          conformers.push({
            index: conformers.length,
            numbers: next.numbers,
            coordinates: next.coordinates,
            torsions: [deg],
          });
        }
      } catch {
        // Ignore degenerate angle settings.
      }
    }
    return conformers;
  }

  // Multi-torsion Latin-hypercube sampling across K strata per rotatable bond.
  const maxAttempts = targetCount * 10;
  const strata = Math.max(targetCount, 12);
  const perms = Array.from({length: d}, () => {
    const arr = Array.from({length: strata}, (_, i) => i);
    for (let i = arr.length - 1; i > 0; --i) {
      const j = Math.floor(rand() * (i + 1));
      [arr[i], arr[j]] = [arr[j], arr[i]];
    }
    return arr;
  });

  for (let attempt = 0; attempt < maxAttempts && conformers.length < targetCount; ++attempt) {
    let cur = {numbers: model.numbers.slice(), coordinates: model.coordinates.slice()};
    const torsions = [];
    let ok = true;
    for (let t = 0; t < d; ++t) {
      const stratum = attempt < strata ? perms[t][attempt] : Math.floor(rand() * strata);
      const deg = wrapDihedralDegrees(-180 + ((stratum + rand()) / strata) * 360);
      const [a, b, c, e] = rotatableBonds[t].atoms;
      try {
        cur = setDihedralAngle(cur, a, b, c, e, deg);
        torsions.push(deg);
      } catch {
        ok = false;
        break;
      }
    }
    if (ok && !hasStericClash(cur.numbers, cur.coordinates, adj, minDist)) {
      conformers.push({
        index: conformers.length,
        numbers: cur.numbers,
        coordinates: cur.coordinates,
        torsions,
      });
    }
  }
  return conformers;
}

/** Cyclic Jacobi eigensolver for an N x N symmetric matrix (used for 4x4 Horn quaternion matrix). */
function jacobiEigenSymmetric(AIn, dim) {
  const A = AIn.map(row => row.slice());
  const V = Array.from({length: dim}, (_, i) => Array.from({length: dim}, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 80; ++sweep) {
    let maxOff = 0;
    for (let p = 0; p < dim; ++p) {
      for (let q = p + 1; q < dim; ++q) maxOff = Math.max(maxOff, Math.abs(A[p][q]));
    }
    if (maxOff < 1e-15) break;
    for (let p = 0; p < dim; ++p) {
      for (let q = p + 1; q < dim; ++q) {
        const apq = A[p][q];
        if (Math.abs(apq) < 1e-16) continue;
        const theta = (A[q][q] - A[p][p]) / (2 * apq);
        const t = Math.abs(theta) < 1e-30
          ? 1
          : (theta >= 0 ? 1 : -1) / (Math.abs(theta) + Math.hypot(1, theta));
        const c = 1 / Math.hypot(1, t);
        const s = t * c;
        const tau = s / (1 + c);
        A[p][p] -= t * apq;
        A[q][q] += t * apq;
        A[p][q] = A[q][p] = 0;
        for (let r = 0; r < dim; ++r) {
          if (r === p || r === q) continue;
          const arp = A[r][p], arq = A[r][q];
          A[r][p] = A[p][r] = arp - s * (arq + tau * arp);
          A[r][q] = A[q][r] = arq + s * (arp - tau * arq);
        }
        for (let r = 0; r < dim; ++r) {
          const vrp = V[r][p], vrq = V[r][q];
          V[r][p] = vrp - s * (vrq + tau * vrp);
          V[r][q] = vrq + s * (vrp - tau * vrq);
        }
      }
    }
  }
  const values = Array.from({length: dim}, (_, i) => A[i][i]);
  const vectors = Array.from({length: dim}, (_, i) => Array.from({length: dim}, (_, r) => V[r][i]));
  return {values, vectors};
}

/**
 * Exact Horn (1987) quaternion optimal superposition (proper rotation det R = +1, no reflections).
 * Aligns flat coordinate array `coordsA` onto `coordsB` and returns `{rmsd, rotation, aligned}`.
 */
export function alignKabsch(coordsA, coordsB) {
  const n = Math.floor(coordsA.length / 3);
  if (n === 0 || coordsA.length !== coordsB.length) {
    throw new Error("Kabsch alignment requires non-empty coordinate arrays of equal length.");
  }
  // 1. Center both point clouds at their geometric centroids.
  const cA = [0, 0, 0];
  const cB = [0, 0, 0];
  for (let i = 0; i < n; ++i) {
    cA[0] += coordsA[3 * i]; cA[1] += coordsA[3 * i + 1]; cA[2] += coordsA[3 * i + 2];
    cB[0] += coordsB[3 * i]; cB[1] += coordsB[3 * i + 1]; cB[2] += coordsB[3 * i + 2];
  }
  cA[0] /= n; cA[1] /= n; cA[2] /= n;
  cB[0] /= n; cB[1] /= n; cB[2] /= n;

  // 2. Cross-covariance S = sum_i a_i b_i^T.
  let Sxx = 0, Sxy = 0, Sxz = 0;
  let Syx = 0, Syy = 0, Syz = 0;
  let Szx = 0, Szy = 0, Szz = 0;
  for (let i = 0; i < n; ++i) {
    const ax = coordsA[3 * i] - cA[0], ay = coordsA[3 * i + 1] - cA[1], az = coordsA[3 * i + 2] - cA[2];
    const bx = coordsB[3 * i] - cB[0], by = coordsB[3 * i + 1] - cB[1], bz = coordsB[3 * i + 2] - cB[2];
    Sxx += ax * bx; Sxy += ax * by; Sxz += ax * bz;
    Syx += ay * bx; Syy += ay * by; Syz += ay * bz;
    Szx += az * bx; Szy += az * by; Szz += az * bz;
  }

  // 3. Horn 4x4 symmetric quaternion matrix N whose maximum eigenvector maximizes sum_i (R a_i) . b_i.
  const N = [
    [Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
    [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
    [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
    [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz],
  ];
  const {values, vectors} = jacobiEigenSymmetric(N, 4);
  let bestIdx = 0;
  for (let k = 1; k < 4; ++k) {
    if (values[k] > values[bestIdx]) bestIdx = k;
  }
  const [w, x, y, z] = vectors[bestIdx];

  // Convert optimal unit quaternion (w, x, y, z) to proper 3x3 rotation matrix R (det R = +1).
  const R = [
    w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
    2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
    2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z,
  ];

  const aligned = new Array(3 * n);
  let sumSq = 0;
  for (let i = 0; i < n; ++i) {
    const ax = coordsA[3 * i] - cA[0];
    const ay = coordsA[3 * i + 1] - cA[1];
    const az = coordsA[3 * i + 2] - cA[2];
    const rx = R[0] * ax + R[1] * ay + R[2] * az;
    const ry = R[3] * ax + R[4] * ay + R[5] * az;
    const rz = R[6] * ax + R[7] * ay + R[8] * az;
    const bx = coordsB[3 * i] - cB[0];
    const by = coordsB[3 * i + 1] - cB[1];
    const bz = coordsB[3 * i + 2] - cB[2];
    sumSq += (rx - bx) ** 2 + (ry - by) ** 2 + (rz - bz) ** 2;
    aligned[3 * i] = rx + cB[0];
    aligned[3 * i + 1] = ry + cB[1];
    aligned[3 * i + 2] = rz + cB[2];
  }
  return {rmsd: Math.sqrt(sumSq / n), rotation: R, aligned};
}

/** Return the exact optimal proper-rotation Kabsch RMSD (Å) between two coordinate arrays. */
export function kabschRmsd(coordsA, coordsB) {
  return alignKabsch(coordsA, coordsB).rmsd;
}

/**
 * Compute Boltzmann population weights at temperatureK (default 298.15 K) from energies in Hartree.
 * Uses log-sum-exp shifting against E_min so probabilities always sum cleanly to 1.0.
 */
export function boltzmannPopulations(energiesHartree, temperatureK = 298.15) {
  if (!energiesHartree.length) return [];
  const temp = Number(temperatureK);
  if (!Number.isFinite(temp) || temp <= 0) {
    throw new Error("Temperature must be a positive number in Kelvin.");
  }
  const rtEh = (GAS_CONSTANT_KJ_MOL_K * temp) / KJ_PER_EH;
  const minE = Math.min(...energiesHartree);
  const weights = energiesHartree.map(e => Math.exp(-(e - minE) / rtEh));
  const sumW = weights.reduce((acc, w) => acc + w, 0);
  return weights.map(w => (sumW > 0 ? w / sumW : 1 / energiesHartree.length));
}

/**
 * Rank, deduplicate (by energy window & Kabsch RMSD), and assign Boltzmann weights to conformers.
 * Input conformers: `[{energy, coordinates, ...}]` (energy in Hartree, coordinates in Å).
 */
export function deduplicateConformers(conformers, options = {}) {
  const energyTolKcal = options.energyTolKcal ?? 0.05;
  const rmsdTol = options.rmsdTol ?? 0.25;
  const temperatureK = options.temperatureK ?? 298.15;

  const valid = conformers
    .filter(c => c && Number.isFinite(c.energy) && Array.isArray(c.coordinates) && c.coordinates.length >= 3)
    .slice()
    .sort((a, b) => a.energy - b.energy);
  if (!valid.length) return [];

  const unique = [];
  for (const cand of valid) {
    let duplicateOf = null;
    for (const kept of unique) {
      const dEKcal = Math.abs(cand.energy - kept.energy) * KCAL_PER_EH;
      if (dEKcal <= energyTolKcal && kabschRmsd(cand.coordinates, kept.coordinates) <= rmsdTol) {
        duplicateOf = kept;
        break;
      }
    }
    if (duplicateOf) {
      duplicateOf.multiplicityCount += 1;
    } else {
      unique.push({
        ...cand,
        multiplicityCount: 1,
      });
    }
  }

  const minE = unique[0].energy;
  const refCoords = unique[0].coordinates;
  const pops = boltzmannPopulations(unique.map(c => c.energy), temperatureK);

  return unique.map((c, idx) => ({
    ...c,
    rank: idx + 1,
    deltaKcal: (c.energy - minE) * KCAL_PER_EH,
    deltaKj: (c.energy - minE) * KJ_PER_EH,
    deltaEv: (c.energy - minE) * EV_PER_EH,
    boltzmann: pops[idx],
    boltzmannPercent: pops[idx] * 100,
    rmsdVsMin: idx === 0 ? 0 : kabschRmsd(c.coordinates, refCoords),
  }));
}

/** Export ranked unique conformers as a multi-frame XYZ file. */
export function exportConformersXyz(conformers, numbers) {
  return conformers
    .map(c => formatXYZ(
      numbers,
      c.coordinates,
      `Conformer #${c.rank} · E = ${c.energy.toFixed(8)} Eh · dE = ${c.deltaKcal.toFixed(3)} kcal/mol · Pop = ${c.boltzmannPercent.toFixed(2)}% · RMSD = ${c.rmsdVsMin.toFixed(3)} A`,
    ))
    .join("");
}
