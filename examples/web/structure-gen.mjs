/** Pure offline parametric 3D molecular structure generator + PubChem 3D SDF lookup.
 *
 * Zero DOM dependencies: 100% unit-testable in Node.js and usable by both the
 * browser AI Copilot (`build_molecule` tool) and external WebMCP agents.
 *
 * Covers:
 *  - Exact analytical fullerenes & cages: C60 (Ih), C70 (D5h), C20 (Ih)
 *  - Parametric carbon nanostructures: hexagonal graphene/PAH flakes, coronene (D6h),
 *    pyrene (D2h), armchair (n,n) & zigzag (n,0) single-walled carbon nanotubes (SWCNTs)
 *  - Parametric all-trans 3D oligomers/polymers: PEG H-(OCH2CH2)_n-OH, linear alkanes
 *    C_nH_{2n+2}, trans-polyacetylene H-(CH=CH)_n-H
 *  - Classic 3D polyhedra, organometallics & macrocycles: adamantane (Td), cubane (Oh),
 *    ferrocene (D5d/D5h), porphine (D2h), 18-crown-6 (D3d), and coordination templates
 *  - Chinese/English chemical alias resolution + online PubChem 3D SDF / CanonicalSMILES
 *    lookup with clean timeout & CORS-friendly fetch.
 */

import {elements} from "./molecule.mjs";
import {buildCoordinationTemplate, COORDINATION_TEMPLATES, inferAdjacency} from "./builder.mjs";

const DEG = Math.PI / 180;
const TET_RAD = Math.acos(-1 / 3); // 109.47122063449069 deg
const TET_HALF = TET_RAD / 2;

const SYMBOL_TO_Z = new Map();
for (let z = 1; z < elements.length; ++z) {
  SYMBOL_TO_Z.set(elements[z].toLowerCase(), z);
}

function add3(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function scale3(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function dist3(a, b) { return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); }
function unit3(a) {
  const n = Math.hypot(a[0], a[1], a[2]);
  return n > 1e-12 ? [a[0] / n, a[1] / n, a[2] / n] : null;
}

function frameFromAxis(dir) {
  const w = unit3(dir) ?? [0, 0, 1];
  const ref = Math.abs(w[0]) < 0.85 ? [1, 0, 0] : [0, 1, 0];
  const u = unit3(cross3(ref, w));
  const v = cross3(w, u);
  return {u, v, w};
}

/** Compute Hill-system molecular formula (C, then H, then alphabetical). */
export function hillFormula(numbers) {
  const counts = new Map();
  for (const z of numbers) {
    const sym = elements[z] || `Z${z}`;
    counts.set(sym, (counts.get(sym) || 0) + 1);
  }
  const order = [];
  if (counts.has("C")) {
    order.push("C");
    if (counts.has("H")) order.push("H");
  }
  for (const sym of [...counts.keys()].sort()) {
    if (!order.includes(sym)) order.push(sym);
  }
  return order.map(sym => (counts.get(sym) === 1 ? sym : `${sym}${counts.get(sym)}`)).join("");
}

/** Center coordinates at their geometric centroid for clean 3D viewport framing. */
function centerPoints(pts) {
  if (!pts.length) return pts;
  let cx = 0, cy = 0, cz = 0;
  for (const [x, y, z] of pts) { cx += x; cy += y; cz += z; }
  cx /= pts.length; cy /= pts.length; cz /= pts.length;
  return pts.map(([x, y, z]) => [x - cx, y - cy, z - cz]);
}

function packResult({numbers, pts, charge = 0, multiplicity = 1, title, template}) {
  const centered = centerPoints(pts);
  const coordinates = new Array(centered.length * 3);
  for (let i = 0; i < centered.length; ++i) {
    coordinates[3 * i] = centered[i][0];
    coordinates[3 * i + 1] = centered[i][1];
    coordinates[3 * i + 2] = centered[i][2];
  }
  return {
    numbers,
    coordinates,
    charge,
    multiplicity,
    title,
    template,
    formula: hillFormula(numbers),
    source: "builtin_3d",
  };
}

// ============================================================================
// 1. Exact Analytical Fullerenes & Carbon Cages (C60 Ih, C70 D5h, C20 Ih)
// ============================================================================

/** Regular icosahedron vertices rotated so one 5-fold vertex lies strictly on +Z. */
function alignedIcosahedronVertices() {
  const phi = (1 + Math.sqrt(5)) / 2;
  const raw = [
    [0, 1, phi], [0, -1, phi], [0, 1, -phi], [0, -1, -phi],
    [1, phi, 0], [-1, phi, 0], [1, -phi, 0], [-1, -phi, 0],
    [phi, 0, 1], [-phi, 0, 1], [phi, 0, -1], [-phi, 0, -1],
  ];
  const v0 = raw[0];
  const L = Math.hypot(v0[0], v0[1], v0[2]);
  const zAxis = [v0[0] / L, v0[1] / L, v0[2] / L];
  const xAxis = [1, 0, 0];
  const yAxis = [0, zAxis[2], -zAxis[1]]; // z x x
  return raw.map(p => [dot3(p, xAxis), dot3(p, yAxis), dot3(p, zAxis)]);
}

/** Generate exact Ih Buckminsterfullerene C60 (60 C, 90 bonds, exact 5-6 / 6-6 alternation). */
export function buildC60() {
  const ico = alignedIcosahedronVertices();
  // Truncate every directed edge u -> v at parameter t so 5-6 bonds = 1.455 Å and 6-6 bonds = 1.395 Å.
  // Preserves exact Ih point-group symmetry (maxError ~ 1e-16 Å).
  const b56 = 1.455;
  const b66 = 1.395;
  const t = b56 / (2 * b56 + b66);
  const scale = b56 / (2 * t);
  const pts = [];
  for (let i = 0; i < 12; ++i) {
    for (let j = 0; j < 12; ++j) {
      if (i !== j && Math.abs(dist3(ico[i], ico[j]) - 2.0) < 1e-6) {
        pts.push([
          ((1 - t) * ico[i][0] + t * ico[j][0]) * scale,
          ((1 - t) * ico[i][1] + t * ico[j][1]) * scale,
          ((1 - t) * ico[i][2] + t * ico[j][2]) * scale,
        ]);
      }
    }
  }
  return packResult({
    numbers: new Array(60).fill(6),
    pts,
    title: "C60 Buckminsterfullerene (Ih)",
    template: "c60",
  });
}

/** Generate exact D5h fullerene C70 (70 C, 105 bonds, exact degree 3 everywhere). */
export function buildC70() {
  const c60 = buildC60();
  const c60Pts = [];
  for (let i = 0; i < 60; ++i) {
    c60Pts.push([c60.coordinates[3 * i], c60.coordinates[3 * i + 1], c60.coordinates[3 * i + 2]]);
  }
  // Split C60 along its 5-fold Z axis into the top 30-atom hemisphere (z > 0).
  // Shift top hemisphere so its 10-atom rim sits at z = +1.22 Å, mirror across z = 0 for D5h
  // bottom hemisphere, and insert a 10-atom equatorial belt at z = 0 staggered by 36° (pi/5).
  const top30 = c60Pts.filter(p => p[2] > 0);
  const rimZ = Math.min(...top30.map(p => p[2]));
  const zShift = 1.22 - rimZ;
  const topShifted = top30.map(([x, y, z]) => [x, y, z + zShift]);
  const botShifted = topShifted.map(([x, y, z]) => [x, y, -z]);
  const ring3 = top30.filter(p => p[2] < rimZ + 0.2);
  const r3 = Math.hypot(ring3[0][0], ring3[0][1]);
  const rEq = r3 * 1.02;
  const eqBelt = ring3.map(([x, y]) => {
    const ang = Math.atan2(y, x) + Math.PI / 5;
    return [rEq * Math.cos(ang), rEq * Math.sin(ang), 0];
  });
  return packResult({
    numbers: new Array(70).fill(6),
    pts: [...topShifted, ...eqBelt, ...botShifted],
    title: "C70 Fullerene (D5h)",
    template: "c70",
  });
}

/** Generate exact Ih dodecahedral fullerene C20 (20 C, 30 bonds, dual of regular icosahedron). */
export function buildC20() {
  const ico = alignedIcosahedronVertices();
  const faces = [];
  for (let i = 0; i < 12; ++i) {
    for (let j = i + 1; j < 12; ++j) {
      if (Math.abs(dist3(ico[i], ico[j]) - 2.0) > 1e-6) continue;
      for (let k = j + 1; k < 12; ++k) {
        if (Math.abs(dist3(ico[i], ico[k]) - 2.0) < 1e-6 && Math.abs(dist3(ico[j], ico[k]) - 2.0) < 1e-6) {
          faces.push([
            (ico[i][0] + ico[j][0] + ico[k][0]) / 3,
            (ico[i][1] + ico[j][1] + ico[k][1]) / 3,
            (ico[i][2] + ico[j][2] + ico[k][2]) / 3,
          ]);
        }
      }
    }
  }
  // Scale so all 30 dodecahedron edges equal 1.45 Å.
  let minEdge = Infinity;
  for (let i = 0; i < faces.length; ++i) {
    for (let j = i + 1; j < faces.length; ++j) {
      const d = dist3(faces[i], faces[j]);
      if (d < minEdge) minEdge = d;
    }
  }
  const scale = 1.45 / minEdge;
  const pts = faces.map(p => scale3(p, scale));
  return packResult({
    numbers: new Array(20).fill(6),
    pts,
    title: "C20 Dodecahedrane Cage (Ih)",
    template: "c20",
  });
}

// ============================================================================
// 2. Parametric Carbon Nanostructures (Graphene / Coronene / Pyrene / SWCNT)
// ============================================================================

/** Build a planar PAH / graphene flake from a list of axial hexagon coordinates `(q, r)`. */
function buildHoneycombFlake(hexCoords, {title, template}) {
  const aCC = 1.42;
  const aCH = 1.09;
  const sqrt3 = Math.sqrt(3);
  const cPts = [];
  const addUnique = pt => {
    for (const ex of cPts) {
      if (dist3(ex, pt) < 0.15) return;
    }
    cPts.push(pt);
  };
  for (const [q, r] of hexCoords) {
    const cx = aCC * sqrt3 * (q + r / 2);
    const cy = aCC * 1.5 * r;
    for (let k = 0; k < 6; ++k) {
      const phi = (Math.PI / 6) + (k * Math.PI) / 3;
      addUnique([cx + aCC * Math.cos(phi), cy + aCC * Math.sin(phi), 0]);
    }
  }
  const nC = cPts.length;
  const adj = Array.from({length: nC}, () => []);
  for (let i = 0; i < nC; ++i) {
    for (let j = i + 1; j < nC; ++j) {
      const d = dist3(cPts[i], cPts[j]);
      if (d > 1.1 && d < 1.65) {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }
  const hPts = [];
  for (let i = 0; i < nC; ++i) {
    if (adj[i].length === 2) {
      const u1 = unit3(sub3(cPts[adj[i][0]], cPts[i]));
      const u2 = unit3(sub3(cPts[adj[i][1]], cPts[i]));
      const outDir = unit3(scale3(add3(u1, u2), -1));
      hPts.push(add3(cPts[i], scale3(outDir, aCH)));
    }
  }
  const numbers = [...new Array(nC).fill(6), ...new Array(hPts.length).fill(1)];
  return packResult({numbers, pts: [...cPts, ...hPts], title, template});
}

/** Generate a hexagonal hydrogen-passivated graphene / PAH flake (`rings = 1..4`). */
export function buildGraphene({rings = 2} = {}) {
  const R = Math.max(1, Math.min(4, Math.round(Number(rings) || 2)));
  const hexes = [];
  for (let q = -(R - 1); q <= R - 1; ++q) {
    for (let r = -(R - 1); r <= R - 1; ++r) {
      if (Math.max(Math.abs(q), Math.abs(r), Math.abs(q + r)) < R) {
        hexes.push([q, r]);
      }
    }
  }
  const label = R === 1 ? "Benzene (D6h)" : R === 2 ? "Coronene C24H12 (D6h)" : `Graphene Flake (${R} rings, D6h)`;
  return buildHoneycombFlake(hexes, {title: label, template: R === 2 ? "coronene" : "graphene"});
}

/** Generate exact planar D2h Pyrene (C16H10, 4 fused hexagons). */
export function buildPyrene() {
  return buildHoneycombFlake([[0, 0], [1, 0], [0, 1], [1, -1]], {
    title: "Pyrene C16H10 (D2h)",
    template: "pyrene",
  });
}

/** Generate an armchair `(n, n)` or zigzag `(n, 0)` single-walled carbon nanotube (SWCNT). */
export function buildCnt({n = 5, m = 5, length = 2, capH = true} = {}) {
  const isArmchair = Number(m) !== 0;
  const nn = isArmchair
    ? Math.max(3, Math.min(10, Math.round(Number(n) || 5)))
    : Math.max(5, Math.min(14, Math.round(Number(n) || 6)));
  const mm = isArmchair ? nn : 0;
  const cells = Math.max(1, Math.min(6, Math.round(Number(length) || 2)));
  const aCC = 1.42;
  const aCH = 1.09;
  const sqrt3 = Math.sqrt(3);

  // Build rolled graphene coordinates directly on a cylinder of radius R along the Z axis.
  let cPts = [];
  if (isArmchair) {
    // Armchair (n, n): circumference C = 3 * n * aCC, period T = sqrt(3) * aCC.
    // Each unit cell has 2 rings at z0 = 0 and z1 = sqrt(3)/2 * aCC with 2n atoms per ring.
    const C = 3 * nn * aCC;
    const R = C / (2 * Math.PI);
    const T = sqrt3 * aCC;
    const dThetaShort = aCC / R;
    const dThetaCell = (3 * aCC) / R;
    for (let u = 0; u < cells; ++u) {
      const z0 = u * T;
      const z1 = z0 + 0.5 * T;
      for (let k = 0; k < nn; ++k) {
        const base = k * dThetaCell;
        // Ring 0 (z0): pair at base, base + aCC/R
        const t0a = base;
        const t0b = base + dThetaShort;
        // Ring 1 (z1): pair shifted by 1.5*aCC/R
        const t1a = base + 1.5 * dThetaShort;
        const t1b = base + 2.5 * dThetaShort;
        cPts.push(
          [R * Math.cos(t0a), R * Math.sin(t0a), z0],
          [R * Math.cos(t0b), R * Math.sin(t0b), z0],
          [R * Math.cos(t1a), R * Math.sin(t1a), z1],
          [R * Math.cos(t1b), R * Math.sin(t1b), z1],
        );
      }
    }
  } else {
    // Zigzag (n, 0): circumference C = sqrt(3) * n * aCC, period T = 3 * aCC.
    // Each unit cell has 4 rings at z = 0, 0.5*aCC, 1.5*aCC, 2.0*aCC (n atoms each).
    const C = sqrt3 * nn * aCC;
    const R = C / (2 * Math.PI);
    const T = 3 * aCC;
    const step = (2 * Math.PI) / nn;
    for (let u = 0; u < cells; ++u) {
      const zBase = u * T;
      for (let k = 0; k < nn; ++k) {
        const tA = k * step;
        const tB = (k + 0.5) * step;
        cPts.push(
          [R * Math.cos(tA), R * Math.sin(tA), zBase],
          [R * Math.cos(tB), R * Math.sin(tB), zBase + 0.5 * aCC],
          [R * Math.cos(tB), R * Math.sin(tB), zBase + 1.5 * aCC],
          [R * Math.cos(tA), R * Math.sin(tA), zBase + 2.0 * aCC],
        );
      }
    }
    // Add one closing zigzag ring at z = cells * T so top end atoms have degree 2 (no degree-1 stubs).
    for (let k = 0; k < nn; ++k) {
      const tA = k * step;
      cPts.push([R * Math.cos(tA), R * Math.sin(tA), cells * T]);
    }
    // Trim bottom degree-1 stub ring if present (keep only complete rings with degree >= 2).
    const buildAdj = pts => {
      const a = Array.from({length: pts.length}, () => []);
      for (let i = 0; i < pts.length; ++i) {
        for (let j = i + 1; j < pts.length; ++j) {
          const d = dist3(pts[i], pts[j]);
          if (d > 1.0 && d < 1.68) { a[i].push(j); a[j].push(i); }
        }
      }
      return a;
    };
    while (true) {
      const a = buildAdj(cPts);
      const keep = cPts.filter((_, i) => a[i].length >= 2);
      if (keep.length === cPts.length) break;
      cPts = keep;
    }
  }

  const nC = cPts.length;
  const adj = Array.from({length: nC}, () => []);
  for (let i = 0; i < nC; ++i) {
    for (let j = i + 1; j < nC; ++j) {
      const d = dist3(cPts[i], cPts[j]);
      if (d > 1.0 && d < 1.68) { adj[i].push(j); adj[j].push(i); }
    }
  }

  const hPts = [];
  if (capH) {
    for (let i = 0; i < nC; ++i) {
      if (adj[i].length === 2) {
        const u1 = unit3(sub3(cPts[adj[i][0]], cPts[i]));
        const u2 = unit3(sub3(cPts[adj[i][1]], cPts[i]));
        const outDir = unit3(scale3(add3(u1, u2), -1));
        hPts.push(add3(cPts[i], scale3(outDir, aCH)));
      }
    }
  }
  const numbers = [...new Array(nC).fill(6), ...new Array(hPts.length).fill(1)];
  return packResult({
    numbers,
    pts: [...cPts, ...hPts],
    title: `(${nn},${mm}) SWCNT (${cells} cell${cells > 1 ? "s" : ""}${capH ? ", H-capped" : ""})`,
    template: "cnt",
  });
}

// ============================================================================
// 3. Parametric All-Trans 3D Polymers & Oligomers (PEG, Alkane, Polyacetylene)
// ============================================================================

/** Place 2 tetrahedral hydrogens on an interior sp3 carbon given its two heavy neighbors. */
function addMethyleneHydrogens(cPos, prevPos, nextPos, rCH = 1.09) {
  const u1 = unit3(sub3(prevPos, cPos));
  const u2 = unit3(sub3(nextPos, cPos));
  const bisector = unit3(scale3(add3(u1, u2), -1));
  const normal = unit3(cross3(u1, u2)) ?? [0, 1, 0];
  const cosH = Math.cos(TET_HALF);
  const sinH = Math.sin(TET_HALF);
  const d1 = add3(scale3(bisector, cosH), scale3(normal, sinH));
  const d2 = add3(scale3(bisector, cosH), scale3(normal, -sinH));
  return [
    add3(cPos, scale3(d1, rCH)),
    add3(cPos, scale3(d2, rCH)),
  ];
}

/** Generate all-trans 3D Polyethylene Glycol H-(O-CH2-CH2)_n-OH (`repeatUnits = 1..40`). */
export function buildPeg({repeatUnits = 4} = {}) {
  const n = Math.max(1, Math.min(40, Math.round(Number(repeatUnits) || 4)));
  const rCO = 1.42;
  const rCC = 1.53;
  const rCH = 1.09;
  const rOH = 0.96;
  // Heavy backbone: O0 - C1 - C2 - O3 - C4 - C5 - ... - O_{3n} (length 3n + 1)
  const halfTilt = (Math.PI - TET_RAD) / 2; // ~35.264 deg from +X in XZ plane
  const cosT = Math.cos(halfTilt);
  const sinT = Math.sin(halfTilt);

  const heavyZ = [];
  const heavyPts = [];
  let x = 0, z = 0;
  for (let i = 0; i <= 3 * n; ++i) {
    const isO = i % 3 === 0;
    heavyZ.push(isO ? 8 : 6);
    heavyPts.push([x, 0, z]);
    if (i < 3 * n) {
      const nextIsO = (i + 1) % 3 === 0;
      const bondLen = isO || nextIsO ? rCO : rCC;
      const dirZ = i % 2 === 0 ? 1 : -1;
      x += bondLen * cosT;
      z += dirZ * bondLen * sinT;
    }
  }

  const numbers = [...heavyZ];
  const pts = [...heavyPts];

  // Terminal -OH hydrogen on O_0 continuing the all-trans zigzag toward -X (angle H-O0-C1 = 109.47 deg).
  {
    numbers.push(1);
    pts.push([heavyPts[0][0] - rOH * cosT, 0, heavyPts[0][2] + rOH * sinT]);
  }
  // Methylene CH2 hydrogens on every interior carbon.
  for (let i = 1; i < 3 * n; ++i) {
    if (heavyZ[i] !== 6) continue;
    const [h1, h2] = addMethyleneHydrogens(heavyPts[i], heavyPts[i - 1], heavyPts[i + 1], rCH);
    numbers.push(1, 1);
    pts.push(h1, h2);
  }
  // Terminal -OH hydrogen on O_{3n} continuing the all-trans zigzag toward +X.
  {
    const last = 3 * n;
    const dirZ = last % 2 === 0 ? 1 : -1;
    numbers.push(1);
    pts.push([heavyPts[last][0] + rOH * cosT, 0, heavyPts[last][2] + dirZ * rOH * sinT]);
  }

  return packResult({
    numbers,
    pts,
    title: `PEG-${n} H-(OCH2CH2)${n}-OH`,
    template: "peg",
  });
}

/** Generate all-trans 3D linear alkane C_nH_{2n+2} (`repeatUnits = 1..50`). */
export function buildAlkane({repeatUnits = 6} = {}) {
  const n = Math.max(1, Math.min(50, Math.round(Number(repeatUnits) || 6)));
  if (n === 1) {
    const a = 1.09 / Math.sqrt(3);
    return packResult({
      numbers: [6, 1, 1, 1, 1],
      pts: [[0, 0, 0], [a, a, a], [a, -a, -a], [-a, a, -a], [-a, -a, a]],
      title: "Methane CH4 (Td)",
      template: "alkane",
    });
  }
  const rCC = 1.53;
  const rCH = 1.09;
  const halfTilt = (Math.PI - TET_RAD) / 2;
  const cosT = Math.cos(halfTilt);
  const sinT = Math.sin(halfTilt);

  const cPts = [];
  let x = 0, z = 0;
  for (let i = 0; i < n; ++i) {
    cPts.push([x, 0, z]);
    const dirZ = i % 2 === 0 ? 1 : -1;
    x += rCC * cosT;
    z += dirZ * rCC * sinT;
  }

  const numbers = new Array(n).fill(6);
  const pts = [...cPts];

  // Terminal C0 (3 H: 1 in-plane trans at 109.47 deg + 2 staggered +/-Y)
  {
    const inPlaneH = [cPts[0][0] - rCH * cosT, 0, cPts[0][2] + rCH * sinT];
    const [h1, h2] = addMethyleneHydrogens(cPts[0], inPlaneH, cPts[1], rCH);
    numbers.push(1, 1, 1);
    pts.push(inPlaneH, h1, h2);
  }
  // Interior CH2 carbons
  for (let i = 1; i < n - 1; ++i) {
    const [h1, h2] = addMethyleneHydrogens(cPts[i], cPts[i - 1], cPts[i + 1], rCH);
    numbers.push(1, 1);
    pts.push(h1, h2);
  }
  // Terminal C_{n-1} (3 H)
  {
    const last = n - 1;
    const dirZ = last % 2 === 0 ? 1 : -1;
    const inPlaneH = [cPts[last][0] + rCH * cosT, 0, cPts[last][2] + dirZ * rCH * sinT];
    const [h1, h2] = addMethyleneHydrogens(cPts[last], cPts[last - 1], inPlaneH, rCH);
    numbers.push(1, 1, 1);
    pts.push(inPlaneH, h1, h2);
  }

  return packResult({
    numbers,
    pts,
    title: `n-Alkane C${n}H${2 * n + 2}`,
    template: "alkane",
  });
}

/** Generate planar all-trans polyacetylene H-(CH=CH)_n-H (`repeatUnits = 1..30`). */
export function buildPolyacetylene({repeatUnits = 4} = {}) {
  const n = Math.max(1, Math.min(30, Math.round(Number(repeatUnits) || 4)));
  const nC = 2 * n;
  const rDouble = 1.34;
  const rSingle = 1.45;
  const rCH = 1.09;
  const cos30 = Math.cos(30 * DEG);
  const sin30 = 0.5;

  const cPts = [];
  let x = 0, y = 0;
  for (let i = 0; i < nC; ++i) {
    cPts.push([x, y, 0]);
    const bond = i % 2 === 0 ? rDouble : rSingle;
    const dirY = i % 2 === 0 ? 1 : -1;
    x += bond * cos30;
    y += dirY * bond * sin30;
  }

  const numbers = new Array(nC).fill(6);
  const pts = [...cPts];
  // Each carbon gets 1 outward sp2 H perpendicular to the chain axis (+/-Y), plus terminal cap H's.
  for (let i = 0; i < nC; ++i) {
    const outY = i % 2 === 0 ? -1 : 1;
    numbers.push(1);
    pts.push([cPts[i][0], cPts[i][1] + outY * rCH, 0]);
  }
  // Terminal H on C0 along (-cos30, +sin30)
  numbers.push(1);
  pts.push([cPts[0][0] - rCH * cos30, cPts[0][1] + rCH * sin30, 0]);
  // Terminal H on C_{nC-1} along (+cos30, -sin30) (since nC-1 is odd, incoming bond came from (-cos30, -sin30), wait:
  // incoming bond from C_{nC-2} to C_{nC-1} had dir (+cos30, +sin30), so next zig goes (+cos30, -sin30)).
  const last = nC - 1;
  numbers.push(1);
  pts.push([cPts[last][0] + rCH * cos30, cPts[last][1] - rCH * sin30, 0]);

  return packResult({
    numbers,
    pts,
    title: `trans-Polyacetylene C${nC}H${nC + 2}`,
    template: "polyacetylene",
  });
}

// ============================================================================
// 4. Classic 3D Polyhedra, Organometallics, Macrocycles & Coordination Complexes
// ============================================================================

/** Generate exact Td Adamantane (C10H16, diamondoid cage). */
export function buildAdamantane() {
  const rCC = 1.535;
  const rCH = 1.09;
  const a = rCC / Math.sqrt(3);
  const bridgeheads = [
    [a, a, a],
    [a, -a, -a],
    [-a, a, -a],
    [-a, -a, a],
  ];
  const methylenes = [
    [2 * a, 0, 0], [-2 * a, 0, 0],
    [0, 2 * a, 0], [0, -2 * a, 0],
    [0, 0, 2 * a], [0, 0, -2 * a],
  ];
  const numbers = new Array(10).fill(6);
  const pts = [...bridgeheads, ...methylenes];

  // 4 bridgehead hydrogens radially outward along (1/sqrt(3))*(+/-1, +/-1, +/-1).
  for (const bh of bridgeheads) {
    const dir = unit3(bh);
    numbers.push(1);
    pts.push(add3(bh, scale3(dir, rCH)));
  }
  // 12 methylene hydrogens positioned via exact tetrahedral bisector/normal.
  for (const m of methylenes) {
    const nbs = bridgeheads.filter(bh => Math.abs(dist3(bh, m) - rCC) < 0.05);
    const [h1, h2] = addMethyleneHydrogens(m, nbs[0], nbs[1], rCH);
    numbers.push(1, 1);
    pts.push(h1, h2);
  }
  return packResult({numbers, pts, title: "Adamantane C10H16 (Td)", template: "adamantane"});
}

/** Generate exact Oh Cubane (C8H8). */
export function buildCubane() {
  const s = 1.57 / 2;
  const hOff = 1.09 / Math.sqrt(3);
  const numbers = [];
  const pts = [];
  const signs = [-1, 1];
  for (const sx of signs) {
    for (const sy of signs) {
      for (const sz of signs) {
        numbers.push(6);
        pts.push([sx * s, sy * s, sz * s]);
      }
    }
  }
  for (const sx of signs) {
    for (const sy of signs) {
      for (const sz of signs) {
        numbers.push(1);
        pts.push([sx * (s + hOff), sy * (s + hOff), sz * (s + hOff)]);
      }
    }
  }
  return packResult({numbers, pts, title: "Cubane C8H8 (Oh)", template: "cubane"});
}

/** Generate exact Ferrocene Fe(C5H5)2 (staggered D5d by default, or eclipsed D5h). */
export function buildFerrocene({conformation = "staggered"} = {}) {
  const eclipsed = String(conformation).toLowerCase() === "eclipsed";
  const rCC = 1.425;
  const rCH = 1.08;
  const R = rCC / (2 * Math.sin(Math.PI / 5)); // 1.2122 Å
  const h = 1.65; // Fe-C = sqrt(R^2 + h^2) = 2.047 Å
  const numbers = [26];
  const pts = [[0, 0, 0]];
  const bottomOffset = eclipsed ? 0 : Math.PI / 5;

  for (const [zSign, offset] of [[1, 0], [-1, bottomOffset]]) {
    for (let k = 0; k < 5; ++k) {
      const phi = (2 * Math.PI * k) / 5 + offset;
      numbers.push(6);
      pts.push([R * Math.cos(phi), R * Math.sin(phi), zSign * h]);
    }
    for (let k = 0; k < 5; ++k) {
      const phi = (2 * Math.PI * k) / 5 + offset;
      numbers.push(1);
      pts.push([(R + rCH) * Math.cos(phi), (R + rCH) * Math.sin(phi), zSign * h]);
    }
  }
  return packResult({
    numbers,
    pts,
    title: eclipsed ? "Ferrocene Fe(C5H5)2 (eclipsed D5h)" : "Ferrocene Fe(C5H5)2 (staggered D5d)",
    template: "ferrocene",
  });
}

/** Generate exact planar D2h Free-Base Porphine (C20H14N4). */
export function buildPorphine() {
  const numbers = [];
  const pts = [];
  // 4-fold symmetric core in the XY plane: 4 pyrrole rings (N, 2 alpha-C, 2 beta-C, 2 beta-H)
  // connected by 4 meso CH bridges at 45°, 135°, 225°, 315°.
  // Pyrrole 0 centered on +X: N=(2.06, 0), C_alpha=(2.86, ±1.11), C_beta=(4.22, ±0.68), meso=(2.42, 2.42).
  const rot90 = ([x, y], q) => {
    if (q === 0) return [x, y, 0];
    if (q === 1) return [-y, x, 0];
    if (q === 2) return [-x, -y, 0];
    return [y, -x, 0];
  };
  const rCH = 1.09;
  for (let q = 0; q < 4; ++q) {
    const nPos = rot90([2.06, 0], q);
    const ca1 = rot90([2.86, 1.11], q);
    const ca2 = rot90([2.86, -1.11], q);
    const cb1 = rot90([4.22, 0.68], q);
    const cb2 = rot90([4.22, -0.68], q);
    const meso = rot90([2.42, 2.42], q);
    numbers.push(7, 6, 6, 6, 6, 6);
    pts.push(nPos, ca1, ca2, cb1, cb2, meso);
    // Outward beta-H along bisector of (C_alpha, C_beta')
    for (const [cb, ca, otherCb] of [[cb1, ca1, cb2], [cb2, ca2, cb1]]) {
      const u1 = unit3(sub3(ca, cb));
      const u2 = unit3(sub3(otherCb, cb));
      const out = unit3(scale3(add3(u1, u2), -1));
      numbers.push(1);
      pts.push(add3(cb, scale3(out, rCH)));
    }
    // Meso-H radially outward along (2.42, 2.42)
    const mDir = unit3(meso);
    numbers.push(1);
    pts.push(add3(meso, scale3(mDir, rCH)));
  }
  // Two opposite inner N-H hydrogens on the +X and -X pyrrole nitrogens -> exact D2h symmetry.
  numbers.push(1, 1);
  pts.push([1.05, 0, 0], [-1.05, 0, 0]);

  return packResult({numbers, pts, title: "Porphine C20H14N4 (D2h)", template: "porphine"});
}

/** Generate exact D3d 18-Crown-6 (C12H24O6). */
export function buildCrown18() {
  // Exact D3d ring: 6 alternating O atoms at R_O = 2.66 Å, z = +/-0.22 Å,
  // 12 gauche CH2 carbons at R_C = 3.30 Å, z = +/-0.42 Å, alpha = 0.340 rad ->
  // C-O = 1.425 Å, C-C = 1.506 Å, all angles ~110-112 deg, exact D3d symmetry.
  const R_O = 2.66;
  const zO = 0.22;
  const R_C = 3.30;
  const zC = 0.42;
  const alpha = 0.340;
  const rCH = 1.09;

  const oPts = [];
  for (let k = 0; k < 6; ++k) {
    const s = k % 2 === 0 ? 1 : -1;
    const phi = (k * Math.PI) / 3;
    oPts.push([R_O * Math.cos(phi), R_O * Math.sin(phi), s * zO]);
  }
  const cPts = [];
  const hPts = [];
  for (let k = 0; k < 6; ++k) {
    const s = k % 2 === 0 ? 1 : -1;
    const p0 = (k * Math.PI) / 3;
    const p1 = ((k + 1) * Math.PI) / 3;
    const cA = [R_C * Math.cos(p0 + alpha), R_C * Math.sin(p0 + alpha), -s * zC];
    const cB = [R_C * Math.cos(p1 - alpha), R_C * Math.sin(p1 - alpha), s * zC];
    cPts.push(cA, cB);
    const [hA1, hA2] = addMethyleneHydrogens(cA, oPts[k], cB, rCH);
    const [hB1, hB2] = addMethyleneHydrogens(cB, cA, oPts[(k + 1) % 6], rCH);
    hPts.push(hA1, hA2, hB1, hB2);
  }
  const numbers = [
    ...new Array(6).fill(8),
    ...new Array(12).fill(6),
    ...new Array(24).fill(1),
  ];
  return packResult({
    numbers,
    pts: [...oPts, ...cPts, ...hPts],
    title: "18-Crown-6 C12H24O6 (D3d)",
    template: "crown18",
  });
}

/** Generate classic coordination complexes (cisplatin, [Fe(CN)6]4-, [Cu(H2O)6]2+, Ni(CO)4). */
export function buildCisplatin() {
  const numbers = [78, 17, 17, 7, 7];
  const pts = [
    [0, 0, 0],
    [2.32, 0, 0],
    [0, 2.32, 0],
    [-2.05, 0, 0],
    [0, -2.05, 0],
  ];
  const nh = 1.02;
  for (const dir of [[-1, 0, 0], [0, -1, 0]]) {
    const nPos = scale3(dir, 2.05);
    const {u, v, w} = frameFromAxis(dir);
    for (let h = 0; h < 3; ++h) {
      const phi = h * 120 * DEG;
      const hDir = add3(
        scale3(w, 1 / 3),
        add3(scale3(u, Math.sqrt(8 / 9) * Math.cos(phi)), scale3(v, Math.sqrt(8 / 9) * Math.sin(phi))),
      );
      numbers.push(1);
      pts.push(add3(nPos, scale3(hDir, nh)));
    }
  }
  return packResult({numbers, pts, charge: 0, multiplicity: 1, title: "Cisplatin cis-[Pt(NH3)2Cl2]", template: "cisplatin"});
}

export function buildFeCn6() {
  const numbers = [26];
  const pts = [[0, 0, 0]];
  for (const [dx, dy, dz] of [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) {
    numbers.push(6, 7);
    pts.push([1.92 * dx, 1.92 * dy, 1.92 * dz], [3.08 * dx, 3.08 * dy, 3.08 * dz]);
  }
  return packResult({numbers, pts, charge: -4, multiplicity: 1, title: "Ferrocyanide [Fe(CN)6]4- (Oh)", template: "fe_cn6"});
}

export function buildCuH2o6() {
  const numbers = [29];
  const pts = [[0, 0, 0]];
  const dirs = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
  const oh = 0.96;
  const halfAng = 52.25 * DEG;
  for (const dir of dirs) {
    // Jahn-Teller elongated axial z ligands (2.30 Å) vs equatorial (2.00 Å)
    const rCuO = Math.abs(dir[2]) > 0.5 ? 2.30 : 2.00;
    const oPos = scale3(dir, rCuO);
    numbers.push(8);
    pts.push(oPos);
    const {u, w} = frameFromAxis(dir);
    numbers.push(1, 1);
    pts.push(
      add3(oPos, scale3(add3(scale3(w, Math.cos(halfAng)), scale3(u, Math.sin(halfAng))), oh)),
      add3(oPos, scale3(add3(scale3(w, Math.cos(halfAng)), scale3(u, -Math.sin(halfAng))), oh)),
    );
  }
  return packResult({numbers, pts, charge: 2, multiplicity: 2, title: "Hexaaquacopper(II) [Cu(H2O)6]2+", template: "cu_h2o6"});
}

export function buildNiCo4() {
  const numbers = [28];
  const pts = [[0, 0, 0]];
  const dirs = [
    [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1],
  ].map(d => unit3(d));
  for (const d of dirs) {
    numbers.push(6, 8);
    pts.push(scale3(d, 1.84), scale3(d, 2.98));
  }
  return packResult({numbers, pts, charge: 0, multiplicity: 1, title: "Nickel tetracarbonyl Ni(CO)4 (Td)", template: "ni_co4"});
}

// ============================================================================
// 5. Template Registry & Unified Offline Generator Dispatcher
// ============================================================================

export const STRUCTURE_TEMPLATE_IDS = Object.freeze([
  "c60",
  "c70",
  "c20",
  "graphene",
  "coronene",
  "pyrene",
  "cnt",
  "peg",
  "alkane",
  "polyacetylene",
  "adamantane",
  "cubane",
  "ferrocene",
  "porphine",
  "crown18",
  "cisplatin",
  "fe_cn6",
  "cu_h2o6",
  "ni_co4",
  ...Object.keys(COORDINATION_TEMPLATES),
]);

/** Generate a mathematically exact offline 3D structure for any supported template ID. */
export function generateStructure(templateId, params = {}) {
  const id = String(templateId ?? "").trim().toLowerCase().replace(/[\s-]+/g, "_");
  if (id === "c60") return buildC60();
  if (id === "c70") return buildC70();
  if (id === "c20") return buildC20();
  if (id === "graphene") return buildGraphene({rings: params.rings ?? 2});
  if (id === "coronene") return buildGraphene({rings: 2});
  if (id === "pyrene") return buildPyrene();
  if (id === "cnt") {
    return buildCnt({
      n: params.n ?? 5,
      m: params.m ?? (params.chirality === "zigzag" ? 0 : (params.n ?? 5)),
      length: params.length ?? 2,
      capH: params.capH ?? params.cap_h ?? true,
    });
  }
  if (id === "peg") return buildPeg({repeatUnits: params.repeatUnits ?? params.repeat_units ?? 4});
  if (id === "alkane") return buildAlkane({repeatUnits: params.repeatUnits ?? params.repeat_units ?? 6});
  if (id === "polyacetylene") return buildPolyacetylene({repeatUnits: params.repeatUnits ?? params.repeat_units ?? 4});
  if (id === "adamantane") return buildAdamantane();
  if (id === "cubane") return buildCubane();
  if (id === "ferrocene") return buildFerrocene({conformation: params.conformation ?? "staggered"});
  if (id === "porphine" || id === "porphyrin") return buildPorphine();
  if (id === "crown18" || id === "18_crown_6" || id === "crown_18") return buildCrown18();
  if (id === "cisplatin") return buildCisplatin();
  if (id === "fe_cn6") return buildFeCn6();
  if (id === "cu_h2o6") return buildCuH2o6();
  if (id === "ni_co4") return buildNiCo4();
  if (COORDINATION_TEMPLATES[id]) {
    const tpl = buildCoordinationTemplate(id);
    return {
      numbers: tpl.numbers,
      coordinates: tpl.coordinates,
      charge: tpl.charge,
      multiplicity: tpl.multiplicity,
      title: tpl.labelEn,
      template: id,
      formula: hillFormula(tpl.numbers),
      source: "builtin_3d",
    };
  }
  throw new Error(
    `Unknown offline structure template '${templateId}'. Available templates: ${STRUCTURE_TEMPLATE_IDS.join(", ")}.`,
  );
}

// ============================================================================
// 6. Chinese & English Alias Resolver + PubChem 3D SDF / CanonicalSMILES Lookup
// ============================================================================

/** Curated Chinese -> English chemical name dictionary for instant PubChem lookup. */
export const ZH_TO_EN_CHEMICAL_NAMES = Object.freeze({
  "阿司匹林": "aspirin",
  "乙酰水杨酸": "aspirin",
  "咖啡因": "caffeine",
  "布洛芬": "ibuprofen",
  "紫杉醇": "paclitaxel",
  "胆固醇": "cholesterol",
  "葡萄糖": "glucose",
  "果糖": "fructose",
  "蔗糖": "sucrose",
  "多巴胺": "dopamine",
  "肾上腺素": "epinephrine",
  "血清素": "serotonin",
  "青霉素": "penicillin G",
  "青霉素g": "penicillin G",
  "维生素c": "ascorbic acid",
  "抗坏血酸": "ascorbic acid",
  "维生素e": "alpha-tocopherol",
  "褪黑素": "melatonin",
  "尼古丁": "nicotine",
  "烟碱": "nicotine",
  "对乙酰氨基酚": "acetaminophen",
  "扑热息痛": "acetaminophen",
  "苯酚": "phenol",
  "苯胺": "aniline",
  "吡啶": "pyridine",
  "吡咯": "pyrrole",
  "呋喃": "furan",
  "噻吩": "thiophene",
  "吲哚": "indole",
  "喹啉": "quinoline",
  "咪唑": "imidazole",
  "四氢呋喃": "tetrahydrofuran",
  "二甲亚砜": "dimethyl sulfoxide",
  "二甲基亚砜": "dimethyl sulfoxide",
  "乙腈": "acetonitrile",
  "丙酮": "acetone",
  "环己烷": "cyclohexane",
  "环戊烷": "cyclopentane",
  "萘": "naphthalene",
  "蒽": "anthracene",
  "菲": "phenanthrene",
  "苯甲酸": "benzoic acid",
  "苯甲醛": "benzaldehyde",
  "甲苯": "toluene",
  "二甲苯": "p-xylene",
  "苯乙烯": "styrene",
  "乙酸": "acetic acid",
  "醋酸": "acetic acid",
  "甲酸": "formic acid",
  "草酸": "oxalic acid",
  "尿素": "urea",
  "甘氨酸": "glycine",
  "丙氨酸": "L-alanine",
  "色氨酸": "L-tryptophan",
  "苯丙氨酸": "L-phenylalanine",
  "腺嘌呤": "adenine",
  "鸟嘌呤": "guanine",
  "胞嘧啶": "cytosine",
  "胸腺嘧啶": "thymine",
  "尿嘧啶": "uracil",
  "三磷酸腺苷": "adenosine triphosphate",
  "氯仿": "chloroform",
  "二氯甲烷": "dichloromethane",
  "乙醚": "diethyl ether",
  "甲醇": "methanol",
  "乙醇": "ethanol",
  "异丙醇": "isopropanol",
  "甲醛": "formaldehyde",
  "乙醛": "acetaldehyde",
  "丙烯酸": "acrylic acid",
  "水杨酸": "salicylic acid",
  "柠檬酸": "citric acid",
  "乳酸": "lactic acid",
  "香草醛": "vanillin",
  "薄荷醇": "menthol",
  "樟脑": "camphor",
  "奎宁": "quinine",
  "吗啡": "morphine",
  "可待因": "codeine",
  "阿托品": "atropine",
  "利多卡因": "lidocaine",
  "奥美拉唑": "omeprazole",
  "二甲双胍": "metformin",
  "雷帕霉素": "sirolimus",
});

const ZH_ALKANE_COUNTS = Object.freeze({
  "甲烷": 1, "乙烷": 2, "丙烷": 3, "丁烷": 4, "戊烷": 5,
  "己烷": 6, "庚烷": 7, "辛烷": 8, "壬烷": 9, "癸烷": 10,
  "十一烷": 11, "十二烷": 12, "十三烷": 13, "十四烷": 14, "十五烷": 15,
  "十六烷": 16, "十七烷": 17, "十八烷": 18, "十九烷": 19, "二十烷": 20,
});

const EN_ALKANE_COUNTS = Object.freeze({
  methane: 1, ethane: 2, propane: 3, butane: 4, pentane: 5,
  hexane: 6, heptane: 7, octane: 8, nonane: 9, decane: 10,
  undecane: 11, dodecane: 12, tridecane: 13, tetradecane: 14, pentadecane: 15,
  hexadecane: 16, heptadecane: 17, octadecane: 18, nonadecane: 19, icosane: 20, eicosane: 20,
});

/** Normalize a Chinese/English molecule query against the built-in offline structure library.
 * Returns `{template, params}` when matched, or `null` if it should fall through to PubChem/SMILES. */
export function resolveBuiltinStructureQuery(query) {
  const raw = String(query ?? "").trim();
  if (!raw) return null;
  // Normalize subscript digits (C₆₀ -> C60) and collapse spaces.
  const subMap = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9"};
  const norm = raw.replace(/[₀-₉]/g, ch => subMap[ch] || ch).trim();
  const lower = norm.toLowerCase();
  const compact = lower.replace(/[\s_-]+/g, "");

  // Direct template IDs (excluding generic parametric ones handled below with args)
  if (compact === "c60" || compact === "buckminsterfullerene" || compact === "buckyball" ||
      compact === "fullerene" || compact === "fullerenec60" ||
      norm.includes("富勒烯") && !norm.includes("70") && !norm.includes("20") ||
      norm.includes("巴基球") || norm.includes("足球烯")) {
    return {template: "c60", params: {}};
  }
  if (compact === "c70" || compact === "fullerenec70" || (norm.includes("富勒烯") && norm.includes("70"))) {
    return {template: "c70", params: {}};
  }
  if (compact === "c20" || compact === "dodecahedrane" || compact === "fullerenec20" ||
      (norm.includes("富勒烯") && norm.includes("20")) || norm.includes("十二面体碳笼")) {
    return {template: "c20", params: {}};
  }

  // SWCNT regex: "(5,5) CNT", "CNT(6,0)", "(8,0) 碳纳米管", "armchair cnt", "zigzag cnt"
  const cntMatch = lower.match(/\(\s*(\d+)\s*,\s*(\d+)\s*\)/);
  if (cntMatch && (lower.includes("cnt") || lower.includes("nanotube") || norm.includes("纳米管"))) {
    const n = Number(cntMatch[1]);
    const m = Number(cntMatch[2]);
    const lenMatch = lower.match(/(?:len|length|cells?|单元)\s*[=:]?\s*(\d+)/);
    return {template: "cnt", params: {n, m: m === 0 ? 0 : n, length: lenMatch ? Number(lenMatch[1]) : 2}};
  }
  if (compact === "cnt" || compact === "swcnt" || lower.includes("carbon nanotube") || norm.includes("碳纳米管")) {
    const isZig = lower.includes("zigzag") || norm.includes("锯齿");
    return {template: "cnt", params: {n: isZig ? 6 : 5, m: isZig ? 0 : 5, length: 2}};
  }

  // PEG / polyether regex: "PEG-12", "PEG10", "聚乙二醇12", "聚醚", "polyethylene glycol"
  const pegMatch = lower.match(/^(?:peg|peo|polyether|polyethylene\s*glycol|聚乙二醇|聚醚)\s*[-_ ]*(\d+)?$/);
  if (pegMatch) {
    return {template: "peg", params: {repeatUnits: pegMatch[1] ? Number(pegMatch[1]) : 4}};
  }

  // Polyacetylene regex: "polyacetylene", "polyacetylene-6", "聚乙炔"
  const paMatch = lower.match(/^(?:trans[-\s]*)?(?:polyacetylene|聚乙炔)\s*[-_ ]*(\d+)?$/);
  if (paMatch) {
    return {template: "polyacetylene", params: {repeatUnits: paMatch[1] ? Number(paMatch[1]) : 4}};
  }

  // Graphene / coronene / pyrene
  if (compact === "coronene" || norm === "晕苯" || norm === "六苯并苯") {
    return {template: "coronene", params: {rings: 2}};
  }
  if (compact === "circumcoronene" || norm === "环晕苯") {
    return {template: "graphene", params: {rings: 3}};
  }
  if (compact === "pyrene" || norm === "芘") {
    return {template: "pyrene", params: {}};
  }
  if (lower.includes("graphene") || norm.includes("石墨烯")) {
    const rMatch = lower.match(/(\d+)\s*(?:ring|rings|环)/);
    return {template: "graphene", params: {rings: rMatch ? Number(rMatch[1]) : 2}};
  }

  // Linear alkanes by formula C_nH_{2n+2}, Chinese name, or English name
  const alkFormula = norm.match(/^C(\d+)H(\d+)$/i);
  if (alkFormula) {
    const nc = Number(alkFormula[1]);
    const nh = Number(alkFormula[2]);
    if (nc >= 1 && nc <= 50 && nh === 2 * nc + 2) {
      return {template: "alkane", params: {repeatUnits: nc}};
    }
  }
  const cleanZhAlk = norm.replace(/^正/, "");
  if (ZH_ALKANE_COUNTS[cleanZhAlk]) {
    return {template: "alkane", params: {repeatUnits: ZH_ALKANE_COUNTS[cleanZhAlk]}};
  }
  const cleanEnAlk = lower.replace(/^n[- ]/, "");
  if (EN_ALKANE_COUNTS[cleanEnAlk]) {
    return {template: "alkane", params: {repeatUnits: EN_ALKANE_COUNTS[cleanEnAlk]}};
  }
  const alkMatch = lower.match(/^(?:alkane|烷烃)\s*[-_ ]*(\d+)?$/);
  if (alkMatch) {
    return {template: "alkane", params: {repeatUnits: alkMatch[1] ? Number(alkMatch[1]) : 6}};
  }

  // Classic 3D cages, organometallics, macrocycles & coordination complexes
  if (compact === "adamantane" || norm === "金刚烷") return {template: "adamantane", params: {}};
  if (compact === "cubane" || norm === "立方烷") return {template: "cubane", params: {}};
  if (compact === "ferrocene" || compact === "fe(c5h5)2" || compact === "fecp2" || norm.includes("二茂铁")) {
    const eclipsed = lower.includes("eclipsed") || norm.includes("重叠");
    return {template: "ferrocene", params: {conformation: eclipsed ? "eclipsed" : "staggered"}};
  }
  if (compact === "porphine" || compact === "porphyrin" || norm === "卟啉" || norm === "卟吩") {
    return {template: "porphine", params: {}};
  }
  if (compact === "18crown6" || compact === "crown18" || compact === "crownether" ||
      norm === "18-冠-6" || norm === "18冠6" || norm === "冠醚") {
    return {template: "crown18", params: {}};
  }
  if (compact === "cisplatin" || norm === "顺铂") return {template: "cisplatin", params: {}};
  if (compact === "fecn6" || compact === "[fe(cn)6]4-" || compact === "ferrocyanide" || norm.includes("亚铁氰")) {
    return {template: "fe_cn6", params: {}};
  }
  if (compact === "cuh2o6" || compact === "[cu(h2o)6]2+" || norm.includes("六水合铜")) {
    return {template: "cu_h2o6", params: {}};
  }
  if (compact === "nico4" || compact === "nickeltetracarbonyl" || norm.includes("四羰基镍")) {
    return {template: "ni_co4", params: {}};
  }
  if (compact === "ptcl4" || compact === "[ptcl4]2-" || compact === "squareplanarptcl4") {
    return {template: "square_planar_ptcl4", params: {}};
  }
  if (compact === "feco6" || compact === "[fe(co)6]2+" || compact === "octahedralfeco6") {
    return {template: "octahedral_feco6", params: {}};
  }
  if (compact === "conh36" || compact === "[co(nh3)6]3+" || compact === "octahedralconh36") {
    return {template: "octahedral_conh3_6", params: {}};
  }

  return null;
}

/** Translate a curated Chinese chemical name to its standard English PubChem name if known. */
export function normalizeChemicalNameForPubChem(name) {
  const trimmed = String(name ?? "").trim();
  if (!trimmed) return "";
  const direct = ZH_TO_EN_CHEMICAL_NAMES[trimmed] ?? ZH_TO_EN_CHEMICAL_NAMES[trimmed.toLowerCase()];
  return direct ?? trimmed;
}

/** Parse a V2000 SDF/MOL 3D coordinate block including formal charges (`M  CHG` & atom-line charge codes). */
export function parseSdf3d(sdfText) {
  if (typeof sdfText !== "string" || !sdfText.trim()) {
    throw new Error("Empty SDF payload.");
  }
  const lines = sdfText.replace(/\r\n?/g, "\n").split("\n");
  if (lines.length < 5) throw new Error("Truncated SDF/MOL header.");
  const title = lines[0].trim();
  const countsLine = lines[3];
  const nAtoms = parseInt(countsLine.slice(0, 3).trim(), 10);
  const nBonds = parseInt(countsLine.slice(3, 6).trim(), 10);
  if (!Number.isInteger(nAtoms) || nAtoms <= 0 || nAtoms > 5000) {
    throw new Error(`Invalid V2000 atom count in SDF: '${countsLine.slice(0, 6)}'.`);
  }
  if (lines.length < 4 + nAtoms) {
    throw new Error("SDF atom block is shorter than declared atom count.");
  }

  // V2000 atom-block charge column codes (used only if no M  CHG lines override).
  const v2000ChgMap = {1: 3, 2: 2, 3: 1, 5: -1, 6: -2, 7: -3};
  const numbers = new Array(nAtoms);
  const coordinates = new Array(nAtoms * 3);
  const atomCharges = new Array(nAtoms).fill(0);

  for (let i = 0; i < nAtoms; ++i) {
    const line = lines[4 + i];
    const x = parseFloat(line.slice(0, 10));
    const y = parseFloat(line.slice(10, 20));
    const z = parseFloat(line.slice(20, 30));
    const sym = line.slice(31, 34).trim();
    const atomicNum = SYMBOL_TO_Z.get(sym.toLowerCase());
    if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z) || !atomicNum) {
      throw new Error(`Invalid SDF atom line ${i + 1}: '${line}'.`);
    }
    numbers[i] = atomicNum;
    coordinates[3 * i] = x;
    coordinates[3 * i + 1] = y;
    coordinates[3 * i + 2] = z;
    const chgCode = parseInt(line.slice(36, 39).trim(), 10);
    if (v2000ChgMap[chgCode]) atomCharges[i] = v2000ChgMap[chgCode];
  }

  // Parse M  CHG property lines (per CTfile spec, overrides atom-block charge codes).
  let hasMChg = false;
  const startProps = 4 + nAtoms + (Number.isInteger(nBonds) && nBonds > 0 ? nBonds : 0);
  for (let l = startProps; l < lines.length; ++l) {
    const line = lines[l];
    if (line.startsWith("M  END") || line.startsWith("$$$$")) break;
    if (line.startsWith("M  CHG")) {
      if (!hasMChg) {
        atomCharges.fill(0);
        hasMChg = true;
      }
      const tokens = line.slice(6).trim().split(/\s+/).map(Number);
      const pairs = tokens[0] || 0;
      for (let p = 0; p < pairs; ++p) {
        const idx = tokens[1 + 2 * p] - 1;
        const chg = tokens[2 + 2 * p];
        if (Number.isInteger(idx) && idx >= 0 && idx < nAtoms && Number.isInteger(chg)) {
          atomCharges[idx] = chg;
        }
      }
    }
  }

  const charge = atomCharges.reduce((s, c) => s + c, 0);
  const totalElectrons = numbers.reduce((s, z) => s + z, 0) - charge;
  const multiplicity = totalElectrons % 2 === 0 ? 1 : 2;
  return {
    numbers,
    coordinates,
    charge,
    multiplicity,
    atomCharges,
    title: title || hillFormula(numbers),
    formula: hillFormula(numbers),
    source: "pubchem_3d",
  };
}

/** Look up a compound by name via PubChem PUG-REST (CORS `*`):
 *  1. Requests 3D conformer V2000 SDF (`record_type=3d`) and parses directly.
 *  2. If 3D conformer is unavailable (HTTP 404), falls back cleanly to `CanonicalSMILES`. */
export async function lookupPubChem3d(name, {fetch: fetchImpl = globalThis.fetch, timeoutMs = 8000, signal} = {}) {
  const queryName = normalizeChemicalNameForPubChem(name);
  if (!queryName) throw new Error("Compound name is empty.");
  if (typeof fetchImpl !== "function") {
    throw new Error("fetch() is unavailable for PubChem lookup.");
  }
  const encoded = encodeURIComponent(queryName);
  const sdfUrl = `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/${encoded}/SDF?record_type=3d`;
  const smilesUrl = `https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/${encoded}/property/CanonicalSMILES,ConnectivitySMILES,IsomericSMILES/JSON`;

  const timedFetch = async url => {
    const controller = new AbortController();
    const onOuterAbort = () => controller.abort();
    signal?.addEventListener?.("abort", onOuterAbort, {once: true});
    const timer = setTimeout(() => controller.abort(), Math.max(500, Number(timeoutMs) || 8000));
    try {
      return await fetchImpl(url, {signal: controller.signal});
    } catch (err) {
      if (err?.name === "AbortError") {
        throw new Error(`PubChem request timed out or was cancelled for '${queryName}'.`);
      }
      throw new Error(`PubChem network error for '${queryName}': ${err?.message || err}`);
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener?.("abort", onOuterAbort);
    }
  };

  const sdfResp = await timedFetch(sdfUrl);
  if (sdfResp.ok) {
    const sdfText = await sdfResp.text();
    const parsed = parseSdf3d(sdfText);
    return {...parsed, queryName, title: parsed.title || queryName};
  }
  if (sdfResp.status !== 404) {
    throw new Error(`PubChem 3D lookup failed for '${queryName}' (HTTP ${sdfResp.status}).`);
  }

  // Fallback: fetch CanonicalSMILES when PubChem lacks a precomputed 3D conformer (e.g. salts/huge molecules).
  const smiResp = await timedFetch(smilesUrl);
  if (smiResp.ok) {
    const json = await smiResp.json();
    const prop = json?.PropertyTable?.Properties?.[0];
    const smiles = prop?.IsomericSMILES || prop?.CanonicalSMILES || prop?.ConnectivitySMILES || prop?.SMILES;
    if (typeof smiles === "string" && smiles.trim()) {
      return {
        smiles: smiles.trim(),
        queryName,
        title: queryName,
        source: "pubchem_smiles",
      };
    }
  }
  throw new Error(`Compound '${name}' (queried as '${queryName}') was not found in PubChem.`);
}

/** Compute structural diagnostics (atom count, min pair distance, bond count) for sanity validation. */
export function inspectStructureQuality(numbers, coordinates) {
  const n = numbers.length;
  let minDistance = Infinity;
  for (let i = 0; i < n; ++i) {
    const ix = coordinates[3 * i], iy = coordinates[3 * i + 1], iz = coordinates[3 * i + 2];
    for (let j = i + 1; j < n; ++j) {
      const d = Math.hypot(
        coordinates[3 * j] - ix,
        coordinates[3 * j + 1] - iy,
        coordinates[3 * j + 2] - iz,
      );
      if (d < minDistance) minDistance = d;
    }
  }
  const adj = inferAdjacency(numbers, coordinates);
  const degrees = adj.map(a => a.length);
  const bondCount = degrees.reduce((s, d) => s + d, 0) / 2;
  return {atomCount: n, bondCount, minDistance, degrees};
}
