/** Zero-dependency 3D fragment attachment and internal-coordinate geometry editor
 * for the GenerativeQC browser workbench (GaussView-style building ergonomics). */
import {covalentRadius} from "./molecule.mjs";

const DEG = Math.PI / 180;
const RAD = 180 / Math.PI;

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
function norm3(a) { return Math.hypot(a[0], a[1], a[2]); }
function unit3(a) {
  const n = norm3(a);
  if (n < 1e-12) return null;
  return [a[0] / n, a[1] / n, a[2] / n];
}

/** Rodrigues rotation of point p around axis (unit vector k) passing through origin o. */
function rotateAroundAxis(p, o, k, angleRad) {
  const v = sub3(p, o);
  const c = Math.cos(angleRad);
  const s = Math.sin(angleRad);
  const kv = dot3(k, v);
  const kxv = cross3(k, v);
  return [
    o[0] + v[0] * c + kxv[0] * s + k[0] * kv * (1 - c),
    o[1] + v[1] * c + kxv[1] * s + k[1] * kv * (1 - c),
    o[2] + v[2] * c + kxv[2] * s + k[2] * kv * (1 - c),
  ];
}

/** Build a right-handed orthonormal frame {u, v, w} with w = dir (unit vector). */
function frameFromDirection(dir) {
  const w = unit3(dir) ?? [0, 0, 1];
  const ref = Math.abs(w[0]) < 0.85 ? [1, 0, 0] : [0, 1, 0];
  const u = unit3(cross3(ref, w));
  const v = cross3(w, u);
  return {u, v, w};
}

/** Idealized chair cyclohexyl fragment: C1 at origin, equatorial attachment along -Z. */
function buildCyclohexylLocal() {
  const cc = 1.53;
  const ch = 1.09;
  // Chair ring in standard coordinates (alternating z = +/- h/2, radial R).
  // For tetrahedral 109.47 deg interior angles: R = cc * sqrt(8/9), dz = cc / 3.
  const R = cc * Math.sqrt(8 / 9);
  const dz = cc / 3;
  const ring = [];
  for (let k = 0; k < 6; ++k) {
    const phi = (k * Math.PI) / 3;
    const sign = k % 2 === 0 ? -1 : 1;
    ring.push([R * Math.cos(phi), R * Math.sin(phi), (sign * dz) / 2]);
  }
  // Compute tetrahedral axial/equatorial H directions using consistent (prev, next) order.
  const hDirs = [];
  for (let k = 0; k < 6; ++k) {
    const prev = ring[(k + 5) % 6];
    const curr = ring[k];
    const next = ring[(k + 1) % 6];
    const u1 = unit3(sub3(prev, curr));
    const u2 = unit3(sub3(next, curr));
    const mid = unit3(add3(u1, u2));
    const perp = unit3(cross3(u1, u2));
    const cosH = Math.cos(54.735 * DEG);
    const sinH = Math.sin(54.735 * DEG);
    const dPlus = unit3(add3(scale3(mid, -cosH), scale3(perp, sinH)));
    const dMinus = unit3(add3(scale3(mid, -cosH), scale3(perp, -sinH)));
    // Axial H has the larger |z| component; equatorial H points more radially outward.
    const [hAxDir, hEqDir] = Math.abs(dPlus[2]) >= Math.abs(dMinus[2]) ? [dPlus, dMinus] : [dMinus, dPlus];
    hDirs.push({hAxDir, hEqDir});
  }
  // Place C1 (index 0) at origin and align its equatorial attachment bond to -Z.
  const c0 = ring[0];
  const frame = frameFromDirection(scale3(hDirs[0].hEqDir, -1));
  const toLocal = pt => {
    const d = sub3(pt, c0);
    return [dot3(d, frame.u), dot3(d, frame.v), dot3(d, frame.w)];
  };
  const atoms = ring.map(pt => [6, ...toLocal(pt)]);
  for (let k = 0; k < 6; ++k) {
    const curr = ring[k];
    const {hAxDir, hEqDir} = hDirs[k];
    atoms.push([1, ...toLocal(add3(curr, scale3(hAxDir, ch)))]);
    if (k !== 0) atoms.push([1, ...toLocal(add3(curr, scale3(hEqDir, ch)))]);
  }
  return atoms;
}

function buildPhenylLocal() {
  const R = 1.397;
  const ch = 1.087;
  const atoms = [];
  for (let k = 0; k < 6; ++k) {
    const phi = (k * Math.PI) / 3;
    atoms.push([6, R * Math.sin(phi), 0, R * (1 - Math.cos(phi))]);
  }
  for (let k = 1; k < 6; ++k) {
    const phi = (k * Math.PI) / 3;
    atoms.push([1, (R + ch) * Math.sin(phi), 0, R - (R + ch) * Math.cos(phi)]);
  }
  return atoms;
}

const TET_COS = 1 / 3;
const TET_SIN = Math.sqrt(8 / 9);

/** Built-in GaussView-style 3D fragments.
 * Each entry defines local [Z, x, y, z] atoms with atom 0 at the origin and
 * the incoming bond from the parent approaching along -Z. */
export const FRAGMENTS = {
  methyl: {
    id: "methyl",
    atoms: [
      [6, 0, 0, 0],
      [1, 1.09 * TET_SIN, 0, 1.09 * TET_COS],
      [1, -0.5 * 1.09 * TET_SIN, (Math.sqrt(3) / 2) * 1.09 * TET_SIN, 1.09 * TET_COS],
      [1, -0.5 * 1.09 * TET_SIN, -(Math.sqrt(3) / 2) * 1.09 * TET_SIN, 1.09 * TET_COS],
    ],
  },
  hydroxyl: {
    id: "hydroxyl",
    atoms: [
      [8, 0, 0, 0],
      [1, 0.96 * Math.sin(75.5 * DEG), 0, 0.96 * Math.cos(75.5 * DEG)],
    ],
  },
  amino: {
    id: "amino",
    atoms: [
      [7, 0, 0, 0],
      [1, 1.01 * TET_SIN * Math.cos(60 * DEG), 1.01 * TET_SIN * Math.sin(60 * DEG), 1.01 * TET_COS],
      [1, 1.01 * TET_SIN * Math.cos(60 * DEG), -1.01 * TET_SIN * Math.sin(60 * DEG), 1.01 * TET_COS],
    ],
  },
  carboxyl: {
    id: "carboxyl",
    atoms: [
      [6, 0, 0, 0],
      [8, 1.21 * Math.sin(60 * DEG), 0, 1.21 * Math.cos(60 * DEG)],
      [8, -1.35 * Math.sin(60 * DEG), 0, 1.35 * Math.cos(60 * DEG)],
      [1, -1.35 * Math.sin(60 * DEG) + 0.97 * Math.cos(78 * DEG), 0, 1.35 * Math.cos(60 * DEG) + 0.97 * Math.sin(78 * DEG)],
    ],
  },
  formyl: {
    id: "formyl",
    atoms: [
      [6, 0, 0, 0],
      [8, 1.21 * Math.sin(60 * DEG), 0, 1.21 * Math.cos(60 * DEG)],
      [1, -1.10 * Math.sin(60 * DEG), 0, 1.10 * Math.cos(60 * DEG)],
    ],
  },
  nitro: {
    id: "nitro",
    atoms: [
      [7, 0, 0, 0],
      [8, 1.22 * Math.sin(62 * DEG), 0, 1.22 * Math.cos(62 * DEG)],
      [8, -1.22 * Math.sin(62 * DEG), 0, 1.22 * Math.cos(62 * DEG)],
    ],
  },
  phenyl: {
    id: "phenyl",
    atoms: buildPhenylLocal(),
  },
  cyclohexyl: {
    id: "cyclohexyl",
    atoms: buildCyclohexylLocal(),
  },
};

export const FRAGMENT_IDS = Object.keys(FRAGMENTS);

/** Infer single-bond adjacency lists from covalent radii (matching molecule.mjs). */
export function inferAdjacency(numbers, coordinates) {
  const n = numbers.length;
  const adj = Array.from({length: n}, () => []);
  for (let i = 0; i < n; ++i) {
    const ix = coordinates[3 * i], iy = coordinates[3 * i + 1], iz = coordinates[3 * i + 2];
    for (let j = i + 1; j < n; ++j) {
      const d = Math.hypot(
        coordinates[3 * j] - ix,
        coordinates[3 * j + 1] - iy,
        coordinates[3 * j + 2] - iz,
      );
      const cutoff = covalentRadius(numbers[i]) + covalentRadius(numbers[j]) + 0.33;
      if (d >= 0.15 && d <= cutoff) {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }
  return adj;
}

/** Find an open direction away from existing neighbors around atom `index`. */
function openBondDirection(numbers, coordinates, index) {
  const anchor = coordinates.slice(3 * index, 3 * index + 3);
  let bestClearance = -1;
  let bestDir = [0, 0, 1];
  for (const x of [-1, 0, 1]) {
    for (const y of [-1, 0, 1]) {
      for (const z of [-1, 0, 1]) {
        if (!x && !y && !z) continue;
        const dir = unit3([x, y, z]);
        const probe = add3(anchor, scale3(dir, 1.5));
        let clearance = Infinity;
        for (let j = 0; j < numbers.length; ++j) {
          if (j === index) continue;
          const d = norm3(sub3(probe, coordinates.slice(3 * j, 3 * j + 3)));
          if (d < clearance) clearance = d;
        }
        if (clearance > bestClearance) {
          bestClearance = clearance;
          bestDir = dir;
        }
      }
    }
  }
  return bestDir;
}

/** Attach a 3D fragment to the molecule (GaussView-style):
 * - Clicking a bonded H replaces that H along its exact bond vector.
 * - Clicking a heavy atom attaches along the most open tetrahedral/radial direction.
 * - Clicking empty space places the neutral H-capped standalone molecule. */
export function attachFragment(model, fragmentId, targetIndex, fallbackPoint = [0, 0, 0]) {
  const spec = FRAGMENTS[fragmentId];
  if (!spec) throw new Error(`Unknown fragment: ${fragmentId}`);
  const numbers = [...(model?.numbers ?? [])];
  const coordinates = [...(model?.coordinates ?? [])];
  const rootZ = spec.atoms[0][0];

  let origin;
  let dir;
  let capStandalone = false;

  if (targetIndex === undefined || targetIndex < 0 || targetIndex >= numbers.length) {
    origin = [...fallbackPoint];
    dir = [0, 0, 1];
    capStandalone = true;
  } else {
    const adj = inferAdjacency(numbers, coordinates);
    if (numbers[targetIndex] === 1 && adj[targetIndex].length === 1) {
      // Replace clicked H atom along the parent -> H bond vector.
      const parent = adj[targetIndex][0];
      const pPos = coordinates.slice(3 * parent, 3 * parent + 3);
      const hPos = coordinates.slice(3 * targetIndex, 3 * targetIndex + 3);
      dir = unit3(sub3(hPos, pPos)) ?? [0, 0, 1];
      const bondLen = covalentRadius(numbers[parent]) + covalentRadius(rootZ);
      origin = add3(pPos, scale3(dir, bondLen));
      numbers.splice(targetIndex, 1);
      coordinates.splice(3 * targetIndex, 3);
    } else {
      const pPos = coordinates.slice(3 * targetIndex, 3 * targetIndex + 3);
      dir = openBondDirection(numbers, coordinates, targetIndex);
      const bondLen = covalentRadius(numbers[targetIndex]) + covalentRadius(rootZ);
      origin = add3(pPos, scale3(dir, bondLen));
    }
  }

  const {u, v, w} = frameFromDirection(dir);
  for (const [z, lx, ly, lz] of spec.atoms) {
    const pos = [
      origin[0] + lx * u[0] + ly * v[0] + lz * w[0],
      origin[1] + lx * u[1] + ly * v[1] + lz * w[1],
      origin[2] + lx * u[2] + ly * v[2] + lz * w[2],
    ];
    numbers.push(z);
    coordinates.push(...pos);
  }
  if (capStandalone) {
    const capLen = covalentRadius(rootZ) + covalentRadius(1) + 0.02;
    const capPos = sub3(origin, scale3(w, capLen));
    numbers.push(1);
    coordinates.push(...capPos);
  }
  return {numbers, coordinates};
}

/** Collect `root` plus every substituent branch separated from `fixedAnchors` by `root`.
 * For an acyclic cut bond this collects the entire `root`-side subtree. For a cyclic or
 * cross-bonded selection, paths that loop back to any fixed reference atom stay stationary
 * while pendant substituents attached exclusively through `root` move rigidly with `root`. */
export function collectMovedAtoms(adjacency, fixedAnchors, root) {
  const fixed = typeof fixedAnchors === "number" ? new Set([fixedAnchors]) : new Set(fixedAnchors);
  const moved = new Set([root]);
  for (const neighbor of adjacency[root]) {
    if (fixed.has(neighbor) || moved.has(neighbor)) continue;
    const branch = new Set([neighbor]);
    const queue = [neighbor];
    let touchesFixed = false;
    while (queue.length) {
      const curr = queue.shift();
      for (const next of adjacency[curr]) {
        if (next === root) continue;
        if (fixed.has(next)) {
          touchesFixed = true;
          break;
        }
        if (!branch.has(next)) {
          branch.add(next);
          queue.push(next);
        }
      }
      if (touchesFixed) break;
    }
    if (!touchesFixed) {
      for (const idx of branch) moved.add(idx);
    }
  }
  return [...moved];
}

/** Measure bond length (Å), bond angle (°), or dihedral angle (°) for 2/3/4 picked atoms. */
export function measureSelection(model, picked) {
  if (!model || picked.length < 2 || picked.length > 4) return null;
  const pt = idx => model.coordinates.slice(3 * idx, 3 * idx + 3);
  if (picked.length === 2) {
    const value = norm3(sub3(pt(picked[1]), pt(picked[0])));
    return {kind: "distance", value, unit: "Å"};
  }
  if (picked.length === 3) {
    const u = unit3(sub3(pt(picked[0]), pt(picked[1])));
    const v = unit3(sub3(pt(picked[2]), pt(picked[1])));
    if (!u || !v) return null;
    const value = Math.acos(Math.max(-1, Math.min(1, dot3(u, v)))) * RAD;
    return {kind: "angle", value, unit: "°"};
  }
  const b1 = sub3(pt(picked[1]), pt(picked[0]));
  const b2 = sub3(pt(picked[2]), pt(picked[1]));
  const b3 = sub3(pt(picked[3]), pt(picked[2]));
  const n1 = cross3(b1, b2);
  const n2 = cross3(b2, b3);
  const u2 = unit3(b2);
  if (!u2 || norm3(n1) < 1e-12 || norm3(n2) < 1e-12) return null;
  const m1 = cross3(n1, u2);
  const value = Math.atan2(dot3(m1, n2), dot3(n1, n2)) * RAD;
  return {kind: "dihedral", value, unit: "°"};
}

/** Set distance r(i, j) to targetAngstrom by translating the j-side substituent along i -> j. */
export function setBondLength(model, i, j, targetAngstrom) {
  if (!Number.isFinite(targetAngstrom) || targetAngstrom <= 0.1 || targetAngstrom > 50) {
    throw new Error("Invalid target bond length.");
  }
  const coords = model.coordinates.slice();
  const pi = coords.slice(3 * i, 3 * i + 3);
  const pj = coords.slice(3 * j, 3 * j + 3);
  const diff = sub3(pj, pi);
  const current = norm3(diff);
  const u = current > 1e-12 ? scale3(diff, 1 / current) : [0, 0, 1];
  const shift = scale3(u, targetAngstrom - current);
  const adj = inferAdjacency(model.numbers, coords);
  const moved = collectMovedAtoms(adj, i, j);
  for (const idx of moved) {
    coords[3 * idx] += shift[0];
    coords[3 * idx + 1] += shift[1];
    coords[3 * idx + 2] += shift[2];
  }
  return {numbers: model.numbers.slice(), coordinates: coords};
}

/** Set bond angle ∠(i, j, k) to targetDegrees by rotating the k-side substituent about j. */
export function setBondAngle(model, i, j, k, targetDegrees) {
  if (!Number.isFinite(targetDegrees) || targetDegrees <= 1 || targetDegrees >= 180) {
    throw new Error("Invalid target bond angle.");
  }
  const coords = model.coordinates.slice();
  const pi = coords.slice(3 * i, 3 * i + 3);
  const pj = coords.slice(3 * j, 3 * j + 3);
  const pk = coords.slice(3 * k, 3 * k + 3);
  const u = unit3(sub3(pi, pj));
  const v = unit3(sub3(pk, pj));
  if (!u || !v) throw new Error("Coincident atoms cannot define an angle.");
  const currentRad = Math.acos(Math.max(-1, Math.min(1, dot3(u, v))));
  const axis = unit3(cross3(u, v)) ?? frameFromDirection(u).u;
  const deltaRad = targetDegrees * DEG - currentRad;
  const adj = inferAdjacency(model.numbers, coords);
  const moved = collectMovedAtoms(adj, [i, j], k);
  for (const idx of moved) {
    const rotated = rotateAroundAxis(coords.slice(3 * idx, 3 * idx + 3), pj, axis, deltaRad);
    coords[3 * idx] = rotated[0];
    coords[3 * idx + 1] = rotated[1];
    coords[3 * idx + 2] = rotated[2];
  }
  return {numbers: model.numbers.slice(), coordinates: coords};
}

/** Set dihedral angle φ(i, j, k, l) to targetDegrees by rotating the l-side substituent around j -> k. */
export function setDihedralAngle(model, i, j, k, l, targetDegrees) {
  if (!Number.isFinite(targetDegrees) || targetDegrees < -180 || targetDegrees > 180) {
    throw new Error("Invalid target dihedral angle.");
  }
  const current = measureSelection(model, [i, j, k, l]);
  if (!current) throw new Error("Collinear atoms cannot define a dihedral angle.");
  const coords = model.coordinates.slice();
  const pj = coords.slice(3 * j, 3 * j + 3);
  const pk = coords.slice(3 * k, 3 * k + 3);
  const axis = unit3(sub3(pk, pj));
  if (!axis) throw new Error("Coincident bond axis.");
  const deltaRad = (targetDegrees - current.value) * DEG;
  const adj = inferAdjacency(model.numbers, coords);
  // For an acyclic central j-k bond, rotate the entire k-side substituent rigidly around j -> k
  // so sibling groups on k (e.g. methyl hydrogens) keep their internal angles intact.
  // For cyclic or cross-bonded selections where l loops back to {i, j}, fall back to rotating l
  // and its pendant substituents while keeping {i, j, k} fixed.
  const kSide = collectMovedAtoms(adj, [i, j], k);
  const moved = kSide.includes(l) ? kSide : collectMovedAtoms(adj, [i, j, k], l);
  // Check sign convention directly on l to ensure positive delta matches atan2 sign.
  const testPoint = rotateAroundAxis(coords.slice(3 * l, 3 * l + 3), pk, axis, deltaRad);
  const testCoords = coords.slice();
  testCoords.splice(3 * l, 3, ...testPoint);
  const check = measureSelection({numbers: model.numbers, coordinates: testCoords}, [i, j, k, l]);
  const wrapDiff = a => Math.abs((((a + 180) % 360) + 360) % 360 - 180);
  const signedDelta = check && wrapDiff(check.value - targetDegrees) > 1e-3 ? -deltaRad : deltaRad;
  for (const idx of moved) {
    const rotated = rotateAroundAxis(coords.slice(3 * idx, 3 * idx + 3), pk, axis, signedDelta);
    coords[3 * idx] = rotated[0];
    coords[3 * idx + 1] = rotated[1];
    coords[3 * idx + 2] = rotated[2];
  }
  return {numbers: model.numbers.slice(), coordinates: coords};
}
