/** Pure-JS molecular geometry optimization (Redundant / Delocalized Internal
 * Coordinates + Lindh 1995 model Hessian + Trust-Radius Moré-Sorensen RFO) and
 * exact point-group + translational-invariance reduced numerical Hessian builder
 * for WebAssembly MLIPs (DPA4-OMol25).
 *
 * Units throughout: positions & steps in Bohr, energies in Hartree,
 * forces in Hartree/Bohr, Hessians in Hartree/Bohr^2.
 */

const BOHR_PER_ANGSTROM = 1.8897261254578281;
const MAX_INTERNAL_ATOMS = 120;

// Pyykko (2009) single-bond covalent radii in Angstrom for Z = 1..118.
const COVALENT_RADII_ANG = [
  1.50,
  0.32, 0.46,
  1.33, 1.02, 0.85, 0.75, 0.71, 0.63, 0.64, 0.67,
  1.55, 1.39, 1.26, 1.16, 1.11, 1.03, 0.99, 0.96,
  1.96, 1.71, 1.48, 1.36, 1.34, 1.22, 1.19, 1.16, 1.11, 1.10, 1.12,
  1.18, 1.24, 1.21, 1.21, 1.16, 1.14, 1.17,
  2.10, 1.85, 1.63, 1.54, 1.47, 1.38, 1.28, 1.25, 1.25, 1.20, 1.28,
  1.36, 1.42, 1.40, 1.40, 1.36, 1.33, 1.31,
  2.32, 1.96, 1.80, 1.63, 1.76, 1.74, 1.73, 1.72, 1.68, 1.69, 1.68,
  1.67, 1.66, 1.65, 1.64, 1.70, 1.62, 1.52, 1.46, 1.37, 1.31, 1.29,
  1.22, 1.23, 1.24, 1.33, 1.44, 1.44, 1.51, 1.45, 1.47, 1.42,
  2.23, 2.01, 1.86, 1.75, 1.69, 1.70, 1.71, 1.72, 1.66, 1.66, 1.68,
  1.68, 1.65, 1.67, 1.73, 1.76, 1.61, 1.57, 1.49, 1.43, 1.41, 1.34,
  1.29, 1.28, 1.21, 1.22, 1.36, 1.43, 1.62, 1.75, 1.65, 1.57,
];

function covalentRadiusBohr(z) {
  const ang = (z >= 1 && z <= 118) ? COVALENT_RADII_ANG[z] : 1.50;
  return ang * BOHR_PER_ANGSTROM;
}

// Lindh (1995) Chem. Phys. Lett. 241, 423 exponential pair coupling factor.
const LINDH_R0 = [
  [1.35, 2.10, 2.53],
  [2.10, 2.87, 3.40],
  [2.53, 3.40, 3.40],
];
const LINDH_ALPHA = [
  [1.0000, 0.3949, 0.3949],
  [0.3949, 0.2800, 0.2800],
  [0.3949, 0.2800, 0.2800],
];

function lindhPeriod(z) {
  if (z <= 2) return 0;
  if (z <= 10) return 1;
  return 2;
}

function lindhRho(zi, zj, rBohr) {
  const pi = lindhPeriod(zi);
  const pj = lindhPeriod(zj);
  const r0 = LINDH_R0[pi][pj];
  const alpha = LINDH_ALPHA[pi][pj];
  const expArg = Math.max(-7.0, Math.min(2.3, -alpha * (rBohr * rBohr - r0 * r0)));
  return Math.exp(expArg);
}

// --- Lightweight 3D vector & dense linear-algebra helpers ---

function atomPos(x, idx) {
  const o = idx * 3;
  return [x[o], x[o + 1], x[o + 2]];
}
function vsub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function vadd(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function vscale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function vdot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function vcross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function vnorm(a) { return Math.hypot(a[0], a[1], a[2]); }
function dotVec(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
function norm2(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}
export function maximumAtomicNorm(v) {
  let m = 0;
  for (let i = 0; i < v.length; i += 3) {
    const n = Math.hypot(v[i], v[i + 1], v[i + 2]);
    if (!Number.isFinite(n)) return Infinity;
    if (n > m) m = n;
  }
  return m;
}
function rmsVec(v) {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s / Math.max(1, v.length));
}
function clamp(v, lo, hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}
function wrapAngle(d) {
  const twoPi = 2 * Math.PI;
  let r = d - twoPi * Math.round(d / twoPi);
  if (r > Math.PI) r -= twoPi;
  else if (r <= -Math.PI) r += twoPi;
  return r;
}

/** Symmetric eigendecomposition via Householder tridiagonalization + implicit QL
 * (EISPACK tred2 + tql2). Returns eigenvalues sorted ascending and orthonormal
 * column eigenvectors in `q` (entry (row, col) = q[row * n + col]). */
export function symmetricEigenHouseholder(matrix, n) {
  if (n === 0) return {ok: true, values: new Float64Array(0), q: new Float64Array(0)};
  const a = Float64Array.from(matrix);
  const d = new Float64Array(n);
  if (n === 1) {
    d[0] = a[0];
    a[0] = 1.0;
    return {ok: Number.isFinite(d[0]), values: d, q: a};
  }
  const e = new Float64Array(n);

  // Householder reduction to tridiagonal form (tred2).
  for (let i = n - 1; i > 0; i--) {
    const l = i - 1;
    let h = 0.0;
    let scale = 0.0;
    if (l > 0) {
      for (let k = 0; k <= l; k++) scale += Math.abs(a[i * n + k]);
      if (scale === 0.0) {
        e[i] = a[i * n + l];
      } else {
        for (let k = 0; k <= l; k++) {
          a[i * n + k] /= scale;
          h += a[i * n + k] * a[i * n + k];
        }
        let f = a[i * n + l];
        let g = f >= 0.0 ? -Math.sqrt(h) : Math.sqrt(h);
        e[i] = scale * g;
        h -= f * g;
        a[i * n + l] = f - g;
        f = 0.0;
        for (let j = 0; j <= l; j++) {
          a[j * n + i] = a[i * n + j] / h;
          g = 0.0;
          for (let k = 0; k <= j; k++) g += a[j * n + k] * a[i * n + k];
          for (let k = j + 1; k <= l; k++) g += a[k * n + j] * a[i * n + k];
          e[j] = g / h;
          f += e[j] * a[i * n + j];
        }
        const hh = f / (h + h);
        for (let j = 0; j <= l; j++) {
          f = a[i * n + j];
          g = e[j] - hh * f;
          e[j] = g;
          for (let k = 0; k <= j; k++) a[j * n + k] -= f * e[k] + g * a[i * n + k];
        }
      }
    } else {
      e[i] = a[i * n + l];
    }
    d[i] = h;
  }
  d[0] = 0.0;
  e[0] = 0.0;

  // Accumulate orthogonal transformation Q in `a`.
  for (let i = 0; i < n; i++) {
    if (d[i] !== 0.0) {
      for (let j = 0; j < i; j++) {
        let g = 0.0;
        for (let k = 0; k < i; k++) g += a[i * n + k] * a[k * n + j];
        for (let k = 0; k < i; k++) a[k * n + j] -= g * a[k * n + i];
      }
    }
    d[i] = a[i * n + i];
    a[i * n + i] = 1.0;
    for (let j = 0; j < i; j++) {
      a[j * n + i] = 0.0;
      a[i * n + j] = 0.0;
    }
  }

  // Implicit QL iterations with Wilkinson shift (tql2).
  for (let i = 1; i < n; i++) e[i - 1] = e[i];
  e[n - 1] = 0.0;
  const eps = Number.EPSILON;

  for (let l = 0; l < n; l++) {
    let iter = 0;
    while (true) {
      let m = l;
      for (; m + 1 < n; m++) {
        const dd = Math.abs(d[m]) + Math.abs(d[m + 1]);
        if (Math.abs(e[m]) <= eps * dd) break;
      }
      if (m === l) break;
      if (++iter > 60) return {ok: false, values: d, q: a};

      let g = (d[l + 1] - d[l]) / (2.0 * e[l]);
      let r = Math.hypot(g, 1.0);
      g = d[m] - d[l] + e[l] / (g + (g >= 0 ? r : -r));
      let s = 1.0;
      let c = 1.0;
      let p = 0.0;
      for (let i = m - 1; i >= l; i--) {
        let f = s * e[i];
        const b = c * e[i];
        r = Math.hypot(f, g);
        e[i + 1] = r;
        if (r === 0.0) {
          d[i + 1] -= p;
          e[m] = 0.0;
          break;
        }
        s = f / r;
        c = g / r;
        g = d[i + 1] - p;
        r = (d[i] - g) * s + 2.0 * c * b;
        p = s * r;
        d[i + 1] = g + p;
        g = c * r - b;
        for (let k = 0; k < n; k++) {
          f = a[k * n + i + 1];
          a[k * n + i + 1] = s * a[k * n + i] + c * f;
          a[k * n + i] = c * a[k * n + i] - s * f;
        }
      }
      if (r !== 0.0 || iter === 0) {
        d[l] -= p;
        e[l] = g;
        e[m] = 0.0;
      }
    }
  }

  // Sort eigenvalues ascending and permute eigenvector columns to match.
  for (let i = 0; i + 1 < n; i++) {
    let k = i;
    let p = d[i];
    for (let j = i + 1; j < n; j++) {
      if (d[j] < p) { k = j; p = d[j]; }
    }
    if (k !== i) {
      d[k] = d[i];
      d[i] = p;
      for (let j = 0; j < n; j++) {
        const tmp = a[j * n + i];
        a[j * n + i] = a[j * n + k];
        a[j * n + k] = tmp;
      }
    }
  }
  for (let i = 0; i < n; i++) {
    if (!Number.isFinite(d[i])) return {ok: false, values: d, q: a};
  }
  return {ok: true, values: d, q: a};
}

function choleskyFactor(n, a, minPivot) {
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let sum = a[i * n + j];
      for (let k = 0; k < j; k++) sum -= a[i * n + k] * a[j * n + k];
      if (i === j) {
        if (!(sum > minPivot) || !Number.isFinite(sum)) return false;
        a[i * n + i] = Math.sqrt(sum);
      } else {
        a[i * n + j] = sum / a[j * n + j];
      }
    }
    for (let j = i + 1; j < n; j++) a[i * n + j] = 0.0;
  }
  return true;
}

function choleskySolve(n, l, b) {
  const x = Float64Array.from(b);
  for (let i = 0; i < n; i++) {
    let sum = x[i];
    for (let k = 0; k < i; k++) sum -= l[i * n + k] * x[k];
    x[i] = sum / l[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let sum = x[i];
    for (let k = i + 1; k < n; k++) sum -= l[k * n + i] * x[k];
    x[i] = sum / l[i * n + i];
  }
  return x;
}

// ============================================================================
// PART 1: Redundant / Delocalized Internal-Coordinate RFO + Lindh Optimizer
// ============================================================================

const PRIM_BOND = 0;
const PRIM_ANGLE = 1;
const PRIM_LINEAR_BEND = 2;
const PRIM_TORSION = 3;

function evalPrimitive(p, x, needRow) {
  const kMinDist = 1e-8;
  const kMinSin = 1e-4;

  if (p.kind === PRIM_BOND) {
    const d = vsub(atomPos(x, p.a), atomPos(x, p.b));
    const r = vnorm(d);
    if (!(r > kMinDist)) return null;
    if (!needRow) return {value: r};
    const u = vscale(d, 1.0 / r);
    return {value: r, atoms: [p.a, p.b], deriv: [u, vscale(u, -1.0)]};
  }
  if (p.kind === PRIM_ANGLE) {
    const du = vsub(atomPos(x, p.a), atomPos(x, p.b));
    const dv = vsub(atomPos(x, p.c), atomPos(x, p.b));
    const ru = vnorm(du);
    const rv = vnorm(dv);
    if (!(ru > kMinDist && rv > kMinDist)) return null;
    const u = vscale(du, 1.0 / ru);
    const v = vscale(dv, 1.0 / rv);
    const cosT = clamp(vdot(u, v), -1.0, 1.0);
    const sinT = vnorm(vcross(u, v));
    if (!(sinT > kMinSin)) return null;
    const value = Math.atan2(sinT, cosT);
    if (!needRow) return {value};
    const gi = vscale(vsub(vscale(u, cosT), v), 1.0 / (ru * sinT));
    const gk = vscale(vsub(vscale(v, cosT), u), 1.0 / (rv * sinT));
    return {value, atoms: [p.a, p.b, p.c], deriv: [gi, vscale(vadd(gi, gk), -1.0), gk]};
  }
  if (p.kind === PRIM_LINEAR_BEND) {
    // Nonsingular linear bend q = axis . (u x v), zero 1/sin(theta) division.
    const du = vsub(atomPos(x, p.a), atomPos(x, p.b));
    const dv = vsub(atomPos(x, p.c), atomPos(x, p.b));
    const ru = vnorm(du);
    const rv = vnorm(dv);
    if (!(ru > kMinDist && rv > kMinDist)) return null;
    const u = vscale(du, 1.0 / ru);
    const v = vscale(dv, 1.0 / rv);
    const q = vdot(p.axis, vcross(u, v));
    if (!needRow) return {value: q};
    const gi = vscale(vsub(vcross(v, p.axis), vscale(u, q)), 1.0 / ru);
    const gk = vscale(vsub(vcross(p.axis, u), vscale(v, q)), 1.0 / rv);
    return {value: q, atoms: [p.a, p.b, p.c], deriv: [gi, vscale(vadd(gi, gk), -1.0), gk]};
  }
  if (p.kind === PRIM_TORSION) {
    // Blondel & Karplus (1996) singularity-free torsion & analytic derivatives.
    const u = vsub(atomPos(x, p.a), atomPos(x, p.b));
    const w = vsub(atomPos(x, p.c), atomPos(x, p.b));
    const v = vsub(atomPos(x, p.d), atomPos(x, p.c));
    const ru = vnorm(u);
    const rw = vnorm(w);
    const rv = vnorm(v);
    if (!(ru > kMinDist && rw > kMinDist && rv > kMinDist)) return null;
    const m = vcross(u, w);
    const n = vcross(v, w);
    const m2 = vdot(m, m);
    const n2 = vdot(n, n);
    const sin1 = Math.sqrt(m2) / (ru * rw);
    const sin2 = Math.sqrt(n2) / (rv * rw);
    if (!(sin1 > kMinSin && sin2 > kMinSin)) return null;
    const value = Math.atan2(rw * vdot(u, n), vdot(m, n));
    if (!needRow) return {value};
    const invW2 = 1.0 / (rw * rw);
    const gi = vscale(m, rw / m2);
    const gl = vscale(n, -rw / n2);
    const uw = vdot(u, w) * invW2;
    const vw = vdot(v, w) * invW2;
    const gj = vadd(vscale(gi, uw - 1.0), vscale(gl, vw));
    const gk = vadd(vscale(gi, -uw), vscale(gl, -(vw + 1.0)));
    return {value, atoms: [p.a, p.b, p.c, p.d], deriv: [gi, gj, gk, gl]};
  }
  return null;
}

function primitiveDiff(p, qNew, qOld) {
  const d = qNew - qOld;
  return p.kind === PRIM_TORSION ? wrapAngle(d) : d;
}

function lindhStiffness(p, z, x) {
  const dist = (a, b) => vnorm(vsub(atomPos(x, a), atomPos(x, b)));
  if (p.kind === PRIM_BOND) {
    const rho = lindhRho(z[p.a], z[p.b], dist(p.a, p.b));
    return Math.max(p.isAuxiliary ? 0.02 : 0.05, 0.45 * rho);
  }
  if (p.kind === PRIM_ANGLE || p.kind === PRIM_LINEAR_BEND) {
    const r1 = lindhRho(z[p.a], z[p.b], dist(p.a, p.b));
    const r2 = lindhRho(z[p.b], z[p.c], dist(p.b, p.c));
    return Math.max(0.02, 0.15 * r1 * r2);
  }
  if (p.kind === PRIM_TORSION) {
    if (p.isImproper) {
      const j = p.c;
      const ra = lindhRho(z[j], z[p.a], dist(j, p.a));
      const rb = lindhRho(z[j], z[p.b], dist(j, p.b));
      const rc = lindhRho(z[j], z[p.d], dist(j, p.d));
      return Math.max(0.02, 0.045 * ra * rb * rc);
    }
    const r1 = lindhRho(z[p.a], z[p.b], dist(p.a, p.b));
    const r2 = lindhRho(z[p.b], z[p.c], dist(p.b, p.c));
    const r3 = lindhRho(z[p.c], z[p.d], dist(p.c, p.d));
    return Math.max(0.005, 0.005 * r1 * r2 * r3);
  }
  return 0.05;
}

function expectedVibrationalRank(nAtoms, x) {
  if (nAtoms <= 1) return 0;
  if (nAtoms === 2) return 1;
  const mean = [0, 0, 0];
  for (let a = 0; a < nAtoms; a++) {
    mean[0] += x[3 * a];
    mean[1] += x[3 * a + 1];
    mean[2] += x[3 * a + 2];
  }
  mean[0] /= nAtoms; mean[1] /= nAtoms; mean[2] /= nAtoms;
  const cov = new Float64Array(9);
  for (let a = 0; a < nAtoms; a++) {
    const dx = [x[3 * a] - mean[0], x[3 * a + 1] - mean[1], x[3 * a + 2] - mean[2]];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) cov[r * 3 + c] += dx[r] * dx[c];
    }
  }
  const eig = symmetricEigenHouseholder(cov, 3);
  if (!eig.ok) return 3 * nAtoms - 6;
  const trace = eig.values[0] + eig.values[1] + eig.values[2];
  let spatialRank = 0;
  for (let i = 0; i < 3; i++) {
    if (eig.values[i] > 1e-8 * Math.max(trace, 1.0)) spatialRank++;
  }
  return spatialRank <= 1 ? (3 * nAtoms - 5) : (3 * nAtoms - 6);
}

function accumulateBtB(nCart, rows) {
  const cMat = new Float64Array(nCart * nCart);
  for (let r = 0; r < rows.length; r++) {
    const row = rows[r];
    const cnt = row.atoms.length;
    for (let a = 0; a < cnt; a++) {
      const ra = row.atoms[a] * 3;
      const ga = row.deriv[a];
      for (let b = a; b < cnt; b++) {
        const rb = row.atoms[b] * 3;
        const gb = row.deriv[b];
        for (let i = 0; i < 3; i++) {
          for (let j = 0; j < 3; j++) {
            const val = ga[i] * gb[j];
            cMat[(ra + i) * nCart + (rb + j)] += val;
            if (a !== b) cMat[(rb + j) * nCart + (ra + i)] += val;
          }
        }
      }
    }
  }
  return cMat;
}

function buildInternalSystem(z, x) {
  const nAtoms = z.length;
  const nCart = 3 * nAtoms;
  const targetRank = expectedVibrationalRank(nAtoms, x);
  if (targetRank === 0) return null;

  const radii = z.map(covalentRadiusBohr);
  const parent = Int32Array.from({length: nAtoms}, (_, i) => i);
  const findRoot = v => {
    while (parent[v] !== v) {
      parent[v] = parent[parent[v]];
      v = parent[v];
    }
    return v;
  };
  const unite = (a, b) => {
    a = findRoot(a); b = findRoot(b);
    if (a === b) return false;
    parent[b] = a;
    return true;
  };

  const nonBonded = [];
  const adj = Array.from({length: nAtoms}, () => []);
  const bonded = Array.from({length: nAtoms}, () => new Uint8Array(nAtoms));
  const prims = [];
  let components = nAtoms;

  // 1. Covalent bonds (1.30x sum of covalent radii) + Union-Find connectivity.
  for (let i = 0; i < nAtoms; i++) {
    for (let j = i + 1; j < nAtoms; j++) {
      const r = vnorm(vsub(atomPos(x, i), atomPos(x, j)));
      if (!(r > 1e-6)) return null;
      const rsum = radii[i] + radii[j];
      if (r <= 1.30 * rsum) {
        bonded[i][j] = bonded[j][i] = 1;
        adj[i].push(j);
        adj[j].push(i);
        prims.push({kind: PRIM_BOND, a: i, b: j, c: 0, d: 0, isAuxiliary: false, isImproper: false});
        if (unite(i, j)) components--;
      } else {
        nonBonded.push({i, j, dist: r, scaled: r / rsum});
      }
    }
  }

  // 2. Connect disconnected fragments via minimum spanning tree on scaled distance.
  nonBonded.sort((a, b) => a.scaled - b.scaled);
  if (components > 1) {
    for (const cand of nonBonded) {
      if (unite(cand.i, cand.j)) {
        bonded[cand.i][cand.j] = bonded[cand.j][cand.i] = 1;
        adj[cand.i].push(cand.j);
        adj[cand.j].push(cand.i);
        prims.push({kind: PRIM_BOND, a: cand.i, b: cand.j, c: 0, d: 0, isAuxiliary: true, isImproper: false});
        if (--components === 1) break;
      }
    }
  }

  const bondAngle = (i, j, k) => {
    const u = vsub(atomPos(x, i), atomPos(x, j));
    const v = vsub(atomPos(x, k), atomPos(x, j));
    const ru = vnorm(u);
    const rv = vnorm(v);
    if (!(ru > 1e-8 && rv > 1e-8)) return 0;
    const uh = vscale(u, 1.0 / ru);
    const vh = vscale(v, 1.0 / rv);
    return Math.atan2(vnorm(vcross(uh, vh)), clamp(vdot(uh, vh), -1.0, 1.0));
  };

  const linearThresh = (175.0 * Math.PI) / 180.0;
  const minAngleThresh = (5.0 * Math.PI) / 180.0;

  // 3. Bond angles and orthogonal linear-bend pairs for near-linear triplets.
  for (let j = 0; j < nAtoms; j++) {
    const nbrs = adj[j];
    for (let a = 0; a < nbrs.length; a++) {
      for (let b = a + 1; b < nbrs.length; b++) {
        const i = nbrs[a];
        const k = nbrs[b];
        const theta = bondAngle(i, j, k);
        if (theta >= linearThresh) {
          let axisU = vsub(atomPos(x, i), atomPos(x, j));
          axisU = vscale(axisU, 1.0 / vnorm(axisU));
          const ref = Math.abs(axisU[0]) > 0.8 ? [0, 1, 0] : [1, 0, 0];
          let p1 = vcross(axisU, ref);
          p1 = vscale(p1, 1.0 / vnorm(p1));
          let p2 = vcross(axisU, p1);
          p2 = vscale(p2, 1.0 / vnorm(p2));
          prims.push({kind: PRIM_LINEAR_BEND, a: i, b: j, c: k, d: 0, axis: p1, isAuxiliary: false, isImproper: false});
          prims.push({kind: PRIM_LINEAR_BEND, a: i, b: j, c: k, d: 0, axis: p2, isAuxiliary: false, isImproper: false});
        } else if (theta > minAngleThresh) {
          prims.push({kind: PRIM_ANGLE, a: i, b: j, c: k, d: 0, isAuxiliary: false, isImproper: false});
        }
      }
    }
  }

  // 4. Proper torsions along every undirected bond j < k.
  for (let j = 0; j < nAtoms; j++) {
    for (const k of adj[j]) {
      if (k <= j) continue;
      for (const i of adj[j]) {
        if (i === k) continue;
        const t1 = bondAngle(i, j, k);
        if (t1 <= minAngleThresh || t1 >= linearThresh) continue;
        for (const l of adj[k]) {
          if (l === j || l === i) continue;
          const t2 = bondAngle(j, k, l);
          if (t2 <= minAngleThresh || t2 >= linearThresh) continue;
          prims.push({kind: PRIM_TORSION, a: i, b: j, c: k, d: l, isAuxiliary: false, isImproper: false});
        }
      }
    }
  }

  // 5. Improper out-of-plane torsions for degree-3 centers (planar carbonyls / rings).
  for (let j = 0; j < nAtoms; j++) {
    if (adj[j].length !== 3) continue;
    const [n0, n1, n2] = adj[j];
    const perms = [[n0, n1, j, n2], [n1, n2, j, n0], [n2, n0, j, n1]];
    for (const [pa, pb, pc, pd] of perms) {
      const t1 = bondAngle(pa, pb, pc);
      const t2 = bondAngle(pb, pc, pd);
      if (t1 > minAngleThresh && t1 < linearThresh && t2 > minAngleThresh && t2 < linearThresh) {
        prims.push({kind: PRIM_TORSION, a: pa, b: pb, c: pc, d: pd, isAuxiliary: false, isImproper: true});
        break;
      }
    }
  }

  let rows = [];
  let eig = null;
  let activeRank = 0;

  const evaluateRank = () => {
    rows = new Array(prims.length);
    for (let r = 0; r < prims.length; r++) {
      const ev = evalPrimitive(prims[r], x, true);
      if (!ev) return false;
      rows[r] = ev;
    }
    const cMat = accumulateBtB(nCart, rows);
    eig = symmetricEigenHouseholder(cMat, nCart);
    if (!eig.ok) return false;
    const lmax = eig.values[nCart - 1];
    const tol = Math.max(1e-8, 1e-10 * lmax);
    activeRank = 0;
    for (let i = 0; i < nCart; i++) {
      if (eig.values[i] > tol) activeRank++;
    }
    return true;
  };

  if (!evaluateRank()) return null;

  // 6. Rank-completion safeguard for planar non-covalent complexes.
  if (activeRank < targetRank) {
    let added = 0;
    const maxExtra = Math.min(nonBonded.length, 3 * nAtoms);
    for (const cand of nonBonded) {
      if (bonded[cand.i][cand.j]) continue;
      prims.push({kind: PRIM_BOND, a: cand.i, b: cand.j, c: 0, d: 0, isAuxiliary: true, isImproper: false});
      added++;
      if (added % 4 === 0 || added === maxExtra) {
        if (!evaluateRank()) return null;
        if (activeRank >= targetRank) break;
      }
      if (added >= maxExtra) break;
    }
    if (activeRank < targetRank && nAtoms >= 4) {
      for (let a = 0; a < nAtoms && activeRank < targetRank; a++) {
        for (let b = a + 1; b < nAtoms && activeRank < targetRank; b++) {
          for (let c = b + 1; c < nAtoms && activeRank < targetRank; c++) {
            for (let d = c + 1; d < nAtoms && activeRank < targetRank; d++) {
              const t1 = bondAngle(a, b, c);
              const t2 = bondAngle(b, c, d);
              if (t1 > minAngleThresh && t1 < linearThresh && t2 > minAngleThresh && t2 < linearThresh) {
                prims.push({kind: PRIM_TORSION, a, b, c, d, isAuxiliary: false, isImproper: true});
                if (!evaluateRank()) return null;
              }
            }
          }
        }
      }
    }
  }

  if (activeRank < targetRank || activeRank === 0) return null;

  // 7. Construct delocalized basis U (N_prim x m): u_k = (1 / sigma_k) B v_k.
  const nPrim = prims.length;
  const m = activeRank;
  const colOffset = nCart - m;
  const uMat = new Float64Array(nPrim * m);

  for (let col = 0; col < m; col++) {
    const eigIdx = colOffset + col;
    const invSigma = 1.0 / Math.sqrt(eig.values[eigIdx]);
    let colNorm2 = 0.0;
    for (let r = 0; r < nPrim; r++) {
      const row = rows[r];
      let acc = 0.0;
      for (let a = 0; a < row.atoms.length; a++) {
        const base = row.atoms[a] * 3;
        const g = row.deriv[a];
        acc += g[0] * eig.q[(base + 0) * nCart + eigIdx] +
               g[1] * eig.q[(base + 1) * nCart + eigIdx] +
               g[2] * eig.q[(base + 2) * nCart + eigIdx];
      }
      const val = acc * invSigma;
      uMat[r * m + col] = val;
      colNorm2 += val * val;
    }
    if (!(colNorm2 > 1e-12)) return null;
    const invN = 1.0 / Math.sqrt(colNorm2);
    for (let r = 0; r < nPrim; r++) uMat[r * m + col] *= invN;
  }

  return {primitives: prims, nCart, m, uMat};
}

function buildLindhHessian(sys, z, x) {
  const nPrim = sys.primitives.length;
  const m = sys.m;
  const h = new Float64Array(m * m);
  for (let r = 0; r < nPrim; r++) {
    const kr = lindhStiffness(sys.primitives[r], z, x);
    const base = r * m;
    for (let i = 0; i < m; i++) {
      const kuri = kr * sys.uMat[base + i];
      for (let j = i; j < m; j++) h[i * m + j] += kuri * sys.uMat[base + j];
    }
  }
  for (let i = 0; i < m; i++) {
    for (let j = 0; j < i; j++) h[i * m + j] = h[j * m + i];
  }
  return h;
}

function needsCoordinateRefresh(sys, x) {
  const refreshSin = 0.0697564737441253; // sin(4 deg)
  const sinAngle = (i, j, k) => {
    const du = vsub(atomPos(x, i), atomPos(x, j));
    const dv = vsub(atomPos(x, k), atomPos(x, j));
    const ru = vnorm(du);
    const rv = vnorm(dv);
    if (!(ru > 1e-8 && rv > 1e-8)) return 0.0;
    return vnorm(vcross(du, dv)) / (ru * rv);
  };
  for (const p of sys.primitives) {
    if (p.kind === PRIM_ANGLE) {
      if (sinAngle(p.a, p.b, p.c) < refreshSin) return true;
    } else if (p.kind === PRIM_TORSION) {
      if (sinAngle(p.a, p.b, p.c) < refreshSin || sinAngle(p.b, p.c, p.d) < refreshSin) return true;
    }
  }
  return false;
}

function evaluateDelocalizedState(sys, x) {
  const nPrim = sys.primitives.length;
  const m = sys.m;
  const nCart = sys.nCart;
  const qCur = new Float64Array(nPrim);
  const bS = new Float64Array(m * nCart);

  for (let r = 0; r < nPrim; r++) {
    const ev = evalPrimitive(sys.primitives[r], x, true);
    if (!ev) return null;
    qCur[r] = ev.value;
    const uBase = r * m;
    for (let a = 0; a < ev.atoms.length; a++) {
      const cBase = ev.atoms[a] * 3;
      const g = ev.deriv[a];
      for (let i = 0; i < m; i++) {
        const u = sys.uMat[uBase + i];
        const dst = i * nCart + cBase;
        bS[dst + 0] += u * g[0];
        bS[dst + 1] += u * g[1];
        bS[dst + 2] += u * g[2];
      }
    }
  }

  const gChol = new Float64Array(m * m);
  for (let i = 0; i < m; i++) {
    const bi = i * nCart;
    for (let j = 0; j <= i; j++) {
      const bj = j * nCart;
      let sum = 0.0;
      for (let k = 0; k < nCart; k++) sum += bS[bi + k] * bS[bj + k];
      gChol[i * m + j] = sum;
      gChol[j * m + i] = sum;
    }
  }
  if (!choleskyFactor(m, gChol, 1e-8)) return null;
  return {qCur, bS, gChol};
}

function projectGradient(m, nCart, bS, gChol, gX) {
  const bg = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    let sum = 0.0;
    const bi = i * nCart;
    for (let k = 0; k < nCart; k++) sum += bS[bi + k] * gX[k];
    bg[i] = sum;
  }
  return choleskySolve(m, gChol, bg);
}

function projectPrimitiveDiff(sys, qNew, qOld) {
  const nPrim = sys.primitives.length;
  const m = sys.m;
  const ds = new Float64Array(m);
  for (let r = 0; r < nPrim; r++) {
    const dq = primitiveDiff(sys.primitives[r], qNew[r], qOld[r]);
    const uBase = r * m;
    for (let i = 0; i < m; i++) ds[i] += sys.uMat[uBase + i] * dq;
  }
  return ds;
}

function backTransform(sys, x0, q0, bS0, gChol0, deltaS) {
  const m = sys.m;
  const nCart = sys.nCart;
  const nPrim = sys.primitives.length;
  const xOut = Float64Array.from(x0);
  const rS = Float64Array.from(deltaS);
  const targetNorm = norm2(deltaS);
  if (targetNorm === 0.0) return xOut;

  let curB = bS0;
  let curG = gChol0;
  const qTrial = new Float64Array(nPrim);
  const dx = new Float64Array(nCart);
  let prevRes = targetNorm;
  let useExactJacobian = false;

  for (let iter = 0; iter < 25; iter++) {
    const w = choleskySolve(m, curG, rS);
    dx.fill(0.0);
    for (let i = 0; i < m; i++) {
      const wi = w[i];
      const bi = i * nCart;
      for (let k = 0; k < nCart; k++) dx[k] += wi * curB[bi + k];
    }
    let maxDx = 0.0;
    for (let k = 0; k < nCart; k++) {
      if (!Number.isFinite(dx[k])) return null;
      xOut[k] += dx[k];
      const a = Math.abs(dx[k]);
      if (a > maxDx) maxDx = a;
    }
    for (let r = 0; r < nPrim; r++) {
      const ev = evalPrimitive(sys.primitives[r], xOut, false);
      if (!ev) return null;
      qTrial[r] = ev.value;
    }
    const actualDs = projectPrimitiveDiff(sys, qTrial, q0);
    let res2 = 0.0;
    for (let i = 0; i < m; i++) {
      rS[i] = deltaS[i] - actualDs[i];
      res2 += rS[i] * rS[i];
    }
    const res = Math.sqrt(res2);
    if (!Number.isFinite(res)) return null;
    if (res < 1e-10 && maxDx < 1e-10) return xOut;
    if (res > 10.0 * targetNorm + 1.0) return null;

    if (useExactJacobian || (iter >= 1 && res > 0.35 * prevRes)) {
      useExactJacobian = true;
      const dyn = evaluateDelocalizedState(sys, xOut);
      if (!dyn) return null;
      curB = dyn.bS;
      curG = dyn.gChol;
    }
    prevRes = res;
  }
  return prevRes < 1e-6 ? xOut : null;
}

/** Exact Moré-Sorensen safeguarded Newton solver for the trust-region RFO subproblem
 * (H_s - mu I) delta_s = -g_s with mu <= 0 < lambda_1 - mu and ||delta_s||_2 <= tau. */
function solveRfoStep(m, hS, gS, trustRadius) {
  const eig = symmetricEigenHouseholder(hS, m);
  if (!eig.ok) return null;
  const q = eig.q;
  const evals = eig.values;

  const gTilde = new Float64Array(m);
  let gNorm2 = 0.0;
  for (let i = 0; i < m; i++) {
    let sum = 0.0;
    for (let r = 0; r < m; r++) sum += q[r * m + i] * gS[r];
    gTilde[i] = sum;
    gNorm2 += sum * sum;
  }
  const gNorm = Math.sqrt(gNorm2);
  if (!(gNorm > 0.0) || !Number.isFinite(gNorm)) return null;

  const sTilde = new Float64Array(m);
  const lmin = evals[0];
  let solved = false;

  if (lmin > 1e-6) {
    let s2 = 0.0;
    for (let i = 0; i < m; i++) {
      sTilde[i] = -gTilde[i] / evals[i];
      s2 += sTilde[i] * sTilde[i];
    }
    if (Math.sqrt(s2) <= trustRadius) solved = true;
  }

  if (!solved) {
    const upperBound = Math.min(0.0, lmin);
    let hardCase = false;
    if (lmin <= 1e-6) {
      let perp2 = 0.0;
      let lowestZero = true;
      for (let i = 0; i < m; i++) {
        if (evals[i] - lmin <= 1e-10) {
          if (Math.abs(gTilde[i]) > 1e-12 * gNorm) lowestZero = false;
        } else {
          const v = -gTilde[i] / (evals[i] - lmin);
          perp2 += v * v;
        }
      }
      if (lowestZero && Math.sqrt(perp2) <= trustRadius) {
        hardCase = true;
        for (let i = 0; i < m; i++) {
          sTilde[i] = (evals[i] - lmin <= 1e-10) ? 0.0 : (-gTilde[i] / (evals[i] - lmin));
        }
        const rem = Math.sqrt(Math.max(0.0, trustRadius * trustRadius - perp2));
        sTilde[0] = gTilde[0] <= 0.0 ? rem : -rem;
      }
    }

    if (!hardCase) {
      let lo = upperBound - gNorm / trustRadius - 1.0;
      let hi = upperBound - 1e-14 * Math.max(1.0, Math.abs(upperBound));

      const evalNormAndDeriv = mu => {
        let s2 = 0.0;
        let s3 = 0.0;
        for (let i = 0; i < m; i++) {
          const denom = evals[i] - mu;
          const t = gTilde[i] / denom;
          s2 += t * t;
          s3 += (t * t) / denom;
        }
        const snorm = Math.sqrt(s2);
        const dphi = snorm > 0.0 ? (-s3 / (s2 * snorm)) : -1.0;
        return {snorm, dphi};
      };

      for (let k = 0; k < 20; k++) {
        if (evalNormAndDeriv(hi).snorm >= trustRadius) break;
        hi = 0.5 * (hi + upperBound);
      }
      for (let k = 0; k < 20; k++) {
        if (evalNormAndDeriv(lo).snorm <= trustRadius) break;
        lo = upperBound - 2.0 * (upperBound - lo);
      }

      let mu = 0.5 * (lo + hi);
      for (let iter = 0; iter < 60; iter++) {
        const {snorm, dphi} = evalNormAndDeriv(mu);
        const phi = 1.0 / snorm - 1.0 / trustRadius;
        if (Math.abs(snorm - trustRadius) <= 1e-12 * trustRadius ||
            (hi - lo) <= 1e-14 * (1.0 + Math.abs(mu))) break;
        if (snorm > trustRadius) hi = mu;
        else lo = mu;
        const muNewton = mu - phi / dphi;
        mu = (Number.isFinite(muNewton) && muNewton > lo && muNewton < hi) ? muNewton : 0.5 * (lo + hi);
      }
      for (let i = 0; i < m; i++) sTilde[i] = -gTilde[i] / (evals[i] - mu);
    }
  }

  const deltaS = new Float64Array(m);
  let quadEnergy = 0.0;
  let s2 = 0.0;
  for (let i = 0; i < m; i++) {
    quadEnergy += gTilde[i] * sTilde[i] + 0.5 * evals[i] * sTilde[i] * sTilde[i];
    s2 += sTilde[i] * sTilde[i];
    for (let r = 0; r < m; r++) deltaS[r] += q[r * m + i] * sTilde[i];
  }
  const stepNorm = Math.sqrt(s2);
  if (!Number.isFinite(quadEnergy) || !Number.isFinite(stepNorm)) return null;
  return {deltaS, predictedDE: quadEnergy, stepNorm};
}

function updateHessian(m, h, ds, dg) {
  const dsNorm = norm2(ds);
  const dgNorm = norm2(dg);
  if (!(dsNorm > 1e-12) || !(dgNorm > 0.0)) return true;

  const w = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    let sum = 0.0;
    for (let j = 0; j < m; j++) sum += h[i * m + j] * ds[j];
    w[i] = sum;
  }
  const sy = dotVec(ds, dg);
  const shs = dotVec(ds, w);

  if (sy > 1e-6 * dsNorm * dgNorm && shs > 1e-12) {
    // Standard BFGS update (positive curvature).
    const invSy = 1.0 / sy;
    const invShs = 1.0 / shs;
    for (let i = 0; i < m; i++) {
      for (let j = 0; j <= i; j++) {
        const val = h[i * m + j] + invSy * dg[i] * dg[j] - invShs * w[i] * w[j];
        h[i * m + j] = h[j * m + i] = val;
      }
    }
  } else if (shs > 1e-12 && sy > -0.1 * shs) {
    // Powell-damped BFGS keeps H_s positive definite under noisy MLIP forces.
    const theta = (0.8 * shs) / (shs - sy);
    const r = new Float64Array(m);
    for (let i = 0; i < m; i++) r[i] = theta * dg[i] + (1.0 - theta) * w[i];
    const sr = dotVec(ds, r);
    if (sr > 1e-12) {
      const invSr = 1.0 / sr;
      const invShs = 1.0 / shs;
      for (let i = 0; i < m; i++) {
        for (let j = 0; j <= i; j++) {
          const val = h[i * m + j] + invSr * r[i] * r[j] - invShs * w[i] * w[j];
          h[i * m + j] = h[j * m + i] = val;
        }
      }
    }
  } else {
    // Indefinite curvature: gentle PSB update (RFO handles negative eigenvalues safely).
    const ss = dsNorm * dsNorm;
    const v = new Float64Array(m);
    for (let i = 0; i < m; i++) v[i] = dg[i] - w[i];
    const vs = dotVec(v, ds);
    const invSs = 1.0 / ss;
    const coeff = vs * invSs * invSs;
    for (let i = 0; i < m; i++) {
      for (let j = 0; j <= i; j++) {
        const val = h[i * m + j] + invSs * (v[i] * ds[j] + ds[i] * v[j]) - coeff * ds[i] * ds[j];
        h[i * m + j] = h[j * m + i] = val;
      }
    }
  }

  let frob2 = 0.0;
  for (let i = 0; i < h.length; i++) {
    if (!Number.isFinite(h[i])) return false;
    frob2 += h[i] * h[i];
  }
  return frob2 < 1e10;
}

/** Redundant / Delocalized Internal-Coordinate RFO geometry optimizer with Lindh
 * (1995) model Hessian, Moré-Sorensen trust-radius control, and guarded BFGS/PSB
 * updates. Falls back cleanly to `fallbackFn` (Cartesian L-BFGS) for single-atom,
 * >120-atom, rank-deficient, or stalled regimes without discarding progress. */
export function runInternalCoordRfoOptimization(numbers, initialCoordsBohr, evaluateFn, options = {}) {
  const maxSteps = Math.max(1, Math.min(500, Number(options.maxOptSteps) || 60));
  const forceTol = Number.isFinite(options.optForceTol) && options.optForceTol > 0 ? options.optForceTol : 3e-4;
  const maxAtomStep = Number.isFinite(options.maxAtomStepBohr) && options.maxAtomStepBohr > 0
    ? options.maxAtomStepBohr : 0.35;
  const maxBacktracks = 16;
  const n = initialCoordsBohr.length;
  const nAtoms = numbers.length;
  const fallbackFn = options.fallbackOptimizer ?? null;

  let evalCount = 0;
  const evaluationsList = [];
  const evalAt = pos => {
    evalCount += 1;
    const ev = evaluateFn(pos);
    evaluationsList.push([ev.energy, maximumAtomicNorm(ev.forces)]);
    return ev;
  };

  let x = Float64Array.from(initialCoordsBohr);
  let cur = evalAt(x);
  const initialEnergy = cur.energy;
  let maxForce = maximumAtomicNorm(cur.forces);
  let rmsForce = rmsVec(cur.forces);
  const steps = [{
    step: 0,
    energy: cur.energy,
    maxForce,
    rmsForce,
    coordinates: Array.from(x),
  }];
  options.onStep?.(0, cur.energy, maxForce);

  const finish = (converged, optName = "ic-rfo") => ({
    coordinates: Array.from(x),
    energy: cur.energy,
    forces: cur.forces,
    converged,
    iterations: steps.length - 1,
    stepCount: steps.length - 1,
    evaluations: evalCount,
    evaluationsList,
    residual: maxForce,
    maxForce,
    rmsForce,
    optimizer: optName,
    steps,
  });

  if (maxForce <= forceTol) return finish(true);

  const delegateFallback = () => {
    if (typeof fallbackFn !== "function") return finish(false);
    const remainingSteps = Math.max(1, maxSteps - (steps.length - 1));
    const baseStep = steps.length - 1;
    const sub = fallbackFn(x, evaluateFn, {
      ...options,
      maxOptSteps: remainingSteps,
      optForceTol: forceTol,
      onStep: (subStep, e, mf) => {
        if (subStep > 0) options.onStep?.(baseStep + subStep, e, mf);
      },
    });
    // Merge sub-run steps & evaluations seamlessly into one unified trajectory.
    for (let i = 1; i < (sub.steps?.length ?? 0); i++) {
      steps.push({...sub.steps[i], step: baseStep + sub.steps[i].step});
    }
    for (const item of sub.evaluationsList ?? []) evaluationsList.push(item);
    evalCount += sub.evaluations ?? 0;
    x = Float64Array.from(sub.coordinates);
    cur = {energy: sub.energy, forces: sub.forces};
    maxForce = maximumAtomicNorm(cur.forces);
    rmsForce = rmsVec(cur.forces);
    return finish(Boolean(sub.converged), "lbfgs-fallback");
  };

  if (nAtoms <= 1 || nAtoms > MAX_INTERNAL_ATOMS || n !== nAtoms * 3) {
    return delegateFallback();
  }

  let sys = buildInternalSystem(numbers, x);
  if (!sys) return delegateFallback();
  let hS = buildLindhHessian(sys, numbers, x);
  let hessianIsFresh = true;
  let state = evaluateDelocalizedState(sys, x);
  if (!state) return delegateFallback();

  const tauMax = Math.min(0.65, Math.max(0.30, maxAtomStep * 2.5));
  const tauMin = 1e-6;
  let tau = Math.min(tauMax, Math.max(0.05, Math.min(0.30, maxAtomStep * 1.5)));
  let refreshes = 0;

  for (let iter = 1; iter <= maxSteps; iter++) {
    const gX = new Float64Array(n);
    for (let i = 0; i < n; i++) gX[i] = -cur.forces[i];
    const gS = projectGradient(sys.m, n, state.bS, state.gChol, gX);

    let accepted = null;
    let trial = null;
    let usedCartesianStep = false;
    let acceptedRho = 1.0;
    let acceptedStepNorm = 0.0;

    for (let attempt = 0; attempt < maxBacktracks; attempt++) {
      if (attempt === 3 && !hessianIsFresh) {
        hS = buildLindhHessian(sys, numbers, x);
        hessianIsFresh = true;
      }

      let rfo = solveRfoStep(sys.m, hS, gS, tau);
      usedCartesianStep = false;
      let btOk = false;

      if (rfo) {
        const ds = Float64Array.from(rfo.deltaS);
        let stepNorm = rfo.stepNorm;
        let predDE = rfo.predictedDE;
        for (let halve = 0; halve < 5; halve++) {
          const cand = backTransform(sys, x, state.qCur, state.bS, state.gChol, ds);
          if (cand) {
            const dx = new Float64Array(n);
            for (let i = 0; i < n; i++) dx[i] = cand[i] - x[i];
            const maxDisp = maximumAtomicNorm(dx);
            if (maxDisp <= maxAtomStep * (1.0 + 1e-6)) {
              trial = cand;
              rfo = {deltaS: ds, stepNorm, predictedDE: predDE};
              btOk = true;
              break;
            }
            const shrink = (0.95 * maxAtomStep) / maxDisp;
            for (let i = 0; i < sys.m; i++) ds[i] *= shrink;
            stepNorm *= shrink;
            let gds = dotVec(gS, ds);
            let dshds = 0.0;
            for (let i = 0; i < sys.m; i++) {
              let rowSum = 0.0;
              for (let j = 0; j < sys.m; j++) rowSum += hS[i * sys.m + j] * ds[j];
              dshds += ds[i] * rowSum;
            }
            predDE = gds + 0.5 * dshds;
          } else {
            for (let i = 0; i < sys.m; i++) ds[i] *= 0.5;
            stepNorm *= 0.5;
            predDE *= 0.5;
          }
        }
      }

      if (!btOk) {
        usedCartesianStep = true;
        const stepCap = Math.min(tau, maxAtomStep);
        const scale = maxForce > 0.0 ? Math.min(0.5, stepCap / maxForce) : 0.0;
        trial = new Float64Array(n);
        for (let i = 0; i < n; i++) trial[i] = x[i] + scale * cur.forces[i];
        rfo = {
          deltaS: null,
          stepNorm: scale * maxForce,
          predictedDE: -scale * dotVec(cur.forces, cur.forces),
        };
      }

      const candidate = evalAt(trial);
      if (!Number.isFinite(candidate.energy)) {
        tau = Math.max(tauMin, 0.5 * Math.min(tau, Math.max(rfo.stepNorm, tauMin)));
        continue;
      }
      const actualDE = candidate.energy - cur.energy;
      const candFmax = maximumAtomicNorm(candidate.forces);
      const rho = rfo.predictedDE < -1e-15 ? actualDE / rfo.predictedDE : 0.0;

      // Accept downhill moves, or tiny FP32-noise energy jitter (<= 1e-7 Ha) when force shrinks.
      const energyDown =
        actualDE < 0.0 &&
        (rho >= 0.05 || rfo.stepNorm <= 1e-4 || candFmax <= forceTol || usedCartesianStep);
      const noiseConverging =
        actualDE <= 1e-7 && candidate.energy <= initialEnergy + 1e-12 &&
        ((candFmax < 0.9 * maxForce && candidate.energy < initialEnergy) ||
          (candFmax <= forceTol && candidate.energy <= initialEnergy));

      if (energyDown || noiseConverging) {
        accepted = candidate;
        acceptedRho = rho;
        acceptedStepNorm = rfo.stepNorm;
        break;
      }
      tau = Math.max(tauMin, 0.5 * Math.min(tau, Math.max(rfo.stepNorm, tauMin)));
    }

    if (!accepted) {
      return delegateFallback();
    }

    if (acceptedRho >= 0.75 && acceptedRho <= 1.25 && acceptedStepNorm >= 0.85 * tau) {
      tau = Math.min(tauMax, tau * 1.5);
    } else if (acceptedRho < 0.25 && !usedCartesianStep) {
      tau = Math.max(tauMin, 0.5 * Math.min(tau, Math.max(acceptedStepNorm, tauMin)));
    }

    const nextMaxForce = maximumAtomicNorm(accepted.forces);
    const nextRmsForce = rmsVec(accepted.forces);

    // Update delocalized coordinate state & Hessian.
    let nextState = null;
    if (!usedCartesianStep && !needsCoordinateRefresh(sys, trial)) {
      nextState = evaluateDelocalizedState(sys, trial);
    }

    x = trial;
    cur = accepted;
    maxForce = nextMaxForce;
    rmsForce = nextRmsForce;

    steps.push({
      step: iter,
      energy: cur.energy,
      maxForce,
      rmsForce,
      coordinates: Array.from(x),
    });
    options.onStep?.(iter, cur.energy, maxForce);

    if (maxForce <= forceTol) return finish(true);

    if (nextState) {
      const gXNew = new Float64Array(n);
      for (let i = 0; i < n; i++) gXNew[i] = -cur.forces[i];
      const gSNew = projectGradient(sys.m, n, nextState.bS, nextState.gChol, gXNew);
      const actualDs = projectPrimitiveDiff(sys, nextState.qCur, state.qCur);
      const dgS = new Float64Array(sys.m);
      for (let i = 0; i < sys.m; i++) dgS[i] = gSNew[i] - gS[i];
      if (!updateHessian(sys.m, hS, actualDs, dgS)) {
        hS = buildLindhHessian(sys, numbers, x);
        hessianIsFresh = true;
      } else {
        hessianIsFresh = false;
      }
      state = nextState;
    } else {
      if (++refreshes <= 8) {
        const rebuilt = buildInternalSystem(numbers, x);
        const rebuiltState = rebuilt ? evaluateDelocalizedState(rebuilt, x) : null;
        if (rebuilt && rebuiltState) {
          sys = rebuilt;
          state = rebuiltState;
          hS = buildLindhHessian(sys, numbers, x);
          hessianIsFresh = true;
          continue;
        }
      }
      return delegateFallback();
    }
  }

  return finish(false);
}

/** Async Redundant / Delocalized Internal-Coordinate RFO optimizer supporting
 * WebGPU / async evaluators (and sync evaluators) with identical math and
 * automatic fail-closed fallback to `options.fallbackOptimizer` (e.g. async L-BFGS). */
export async function runInternalCoordRfoOptimizationAsync(
  numbers,
  initialCoordsBohr,
  evaluateFn,
  options = {},
) {
  const maxSteps = Math.max(1, Math.min(500, Number(options.maxOptSteps) || 60));
  const forceTol = Number.isFinite(options.optForceTol) && options.optForceTol > 0 ? options.optForceTol : 3e-4;
  const maxAtomStep = Number.isFinite(options.maxAtomStepBohr) && options.maxAtomStepBohr > 0
    ? options.maxAtomStepBohr : 0.35;
  const maxBacktracks = 16;
  const n = initialCoordsBohr.length;
  const nAtoms = numbers.length;
  const fallbackFn = options.fallbackOptimizer ?? null;

  let evalCount = 0;
  const evaluationsList = [];
  const evalAt = async pos => {
    evalCount += 1;
    const ev = await evaluateFn(pos);
    evaluationsList.push([ev.energy, maximumAtomicNorm(ev.forces)]);
    return ev;
  };

  let x = Float64Array.from(initialCoordsBohr);
  let cur = await evalAt(x);
  const initialEnergy = cur.energy;
  let maxForce = maximumAtomicNorm(cur.forces);
  let rmsForce = rmsVec(cur.forces);
  const steps = [{
    step: 0,
    energy: cur.energy,
    maxForce,
    rmsForce,
    coordinates: Array.from(x),
  }];
  options.onStep?.(0, cur.energy, maxForce);

  const finish = (converged, optName = "ic-rfo") => ({
    coordinates: Array.from(x),
    energy: cur.energy,
    forces: cur.forces,
    converged,
    iterations: steps.length - 1,
    stepCount: steps.length - 1,
    evaluations: evalCount,
    evaluationsList,
    residual: maxForce,
    maxForce,
    rmsForce,
    optimizer: optName,
    steps,
  });

  if (maxForce <= forceTol) return finish(true);

  const delegateFallback = async () => {
    if (typeof fallbackFn !== "function") return finish(false);
    const remainingSteps = Math.max(1, maxSteps - (steps.length - 1));
    const baseStep = steps.length - 1;
    const sub = await fallbackFn(x, evaluateFn, {
      ...options,
      maxOptSteps: remainingSteps,
      optForceTol: forceTol,
      onStep: (subStep, e, mf) => {
        if (subStep > 0) options.onStep?.(baseStep + subStep, e, mf);
      },
    });
    for (let i = 1; i < (sub.steps?.length ?? 0); i++) {
      steps.push({...sub.steps[i], step: baseStep + sub.steps[i].step});
    }
    for (const item of sub.evaluationsList ?? []) evaluationsList.push(item);
    evalCount += sub.evaluations ?? 0;
    x = Float64Array.from(sub.coordinates);
    cur = {energy: sub.energy, forces: sub.forces};
    maxForce = maximumAtomicNorm(cur.forces);
    rmsForce = rmsVec(cur.forces);
    return finish(Boolean(sub.converged), "lbfgs-fallback");
  };

  if (nAtoms <= 1 || nAtoms > MAX_INTERNAL_ATOMS || n !== nAtoms * 3) {
    return delegateFallback();
  }

  let sys = buildInternalSystem(numbers, x);
  if (!sys) return delegateFallback();
  let hS = buildLindhHessian(sys, numbers, x);
  let hessianIsFresh = true;
  let state = evaluateDelocalizedState(sys, x);
  if (!state) return delegateFallback();

  const tauMax = Math.min(0.65, Math.max(0.30, maxAtomStep * 2.5));
  const tauMin = 1e-6;
  let tau = Math.min(tauMax, Math.max(0.05, Math.min(0.30, maxAtomStep * 1.5)));
  let refreshes = 0;

  for (let iter = 1; iter <= maxSteps; iter++) {
    const gX = new Float64Array(n);
    for (let i = 0; i < n; i++) gX[i] = -cur.forces[i];
    const gS = projectGradient(sys.m, n, state.bS, state.gChol, gX);

    let accepted = null;
    let trial = null;
    let usedCartesianStep = false;
    let acceptedRho = 1.0;
    let acceptedStepNorm = 0.0;

    for (let attempt = 0; attempt < maxBacktracks; attempt++) {
      if (attempt === 3 && !hessianIsFresh) {
        hS = buildLindhHessian(sys, numbers, x);
        hessianIsFresh = true;
      }

      let rfo = solveRfoStep(sys.m, hS, gS, tau);
      usedCartesianStep = false;
      let btOk = false;

      if (rfo) {
        const ds = Float64Array.from(rfo.deltaS);
        let stepNorm = rfo.stepNorm;
        let predDE = rfo.predictedDE;
        for (let halve = 0; halve < 5; halve++) {
          const cand = backTransform(sys, x, state.qCur, state.bS, state.gChol, ds);
          if (cand) {
            const dx = new Float64Array(n);
            for (let i = 0; i < n; i++) dx[i] = cand[i] - x[i];
            const maxDisp = maximumAtomicNorm(dx);
            if (maxDisp <= maxAtomStep * (1.0 + 1e-6)) {
              trial = cand;
              rfo = {deltaS: ds, stepNorm, predictedDE: predDE};
              btOk = true;
              break;
            }
            const shrink = (0.95 * maxAtomStep) / maxDisp;
            for (let i = 0; i < sys.m; i++) ds[i] *= shrink;
            stepNorm *= shrink;
            let gds = dotVec(gS, ds);
            let dshds = 0.0;
            for (let i = 0; i < sys.m; i++) {
              let rowSum = 0.0;
              for (let j = 0; j < sys.m; j++) rowSum += hS[i * sys.m + j] * ds[j];
              dshds += ds[i] * rowSum;
            }
            predDE = gds + 0.5 * dshds;
          } else {
            for (let i = 0; i < sys.m; i++) ds[i] *= 0.5;
            stepNorm *= 0.5;
            predDE *= 0.5;
          }
        }
      }

      if (!btOk) {
        usedCartesianStep = true;
        const stepCap = Math.min(tau, maxAtomStep);
        const scale = maxForce > 0.0 ? Math.min(0.5, stepCap / maxForce) : 0.0;
        trial = new Float64Array(n);
        for (let i = 0; i < n; i++) trial[i] = x[i] + scale * cur.forces[i];
        rfo = {
          deltaS: null,
          stepNorm: scale * maxForce,
          predictedDE: -scale * dotVec(cur.forces, cur.forces),
        };
      }

      const candidate = await evalAt(trial);
      if (!Number.isFinite(candidate.energy)) {
        tau = Math.max(tauMin, 0.5 * Math.min(tau, Math.max(rfo.stepNorm, tauMin)));
        continue;
      }
      const actualDE = candidate.energy - cur.energy;
      const candFmax = maximumAtomicNorm(candidate.forces);
      const rho = rfo.predictedDE < -1e-15 ? actualDE / rfo.predictedDE : 0.0;

      const energyDown =
        actualDE < 0.0 &&
        (rho >= 0.05 || rfo.stepNorm <= 1e-4 || candFmax <= forceTol || usedCartesianStep);
      const noiseConverging =
        actualDE <= 1e-7 && candidate.energy <= initialEnergy + 1e-12 &&
        ((candFmax < 0.9 * maxForce && candidate.energy < initialEnergy) ||
          (candFmax <= forceTol && candidate.energy <= initialEnergy));

      if (energyDown || noiseConverging) {
        accepted = candidate;
        acceptedRho = rho;
        acceptedStepNorm = rfo.stepNorm;
        break;
      }
      tau = Math.max(tauMin, 0.5 * Math.min(tau, Math.max(rfo.stepNorm, tauMin)));
    }

    if (!accepted) {
      return delegateFallback();
    }

    if (acceptedRho >= 0.75 && acceptedRho <= 1.25 && acceptedStepNorm >= 0.85 * tau) {
      tau = Math.min(tauMax, tau * 1.5);
    } else if (acceptedRho < 0.25 && !usedCartesianStep) {
      tau = Math.max(tauMin, 0.5 * Math.min(tau, Math.max(acceptedStepNorm, tauMin)));
    }

    const nextMaxForce = maximumAtomicNorm(accepted.forces);
    const nextRmsForce = rmsVec(accepted.forces);

    let nextState = null;
    if (!usedCartesianStep && !needsCoordinateRefresh(sys, trial)) {
      nextState = evaluateDelocalizedState(sys, trial);
    }

    x = trial;
    cur = accepted;
    maxForce = nextMaxForce;
    rmsForce = nextRmsForce;

    steps.push({
      step: iter,
      energy: cur.energy,
      maxForce,
      rmsForce,
      coordinates: Array.from(x),
    });
    options.onStep?.(iter, cur.energy, maxForce);

    if (maxForce <= forceTol) return finish(true);

    if (nextState) {
      const gXNew = new Float64Array(n);
      for (let i = 0; i < n; i++) gXNew[i] = -cur.forces[i];
      const gSNew = projectGradient(sys.m, n, nextState.bS, nextState.gChol, gXNew);
      const actualDs = projectPrimitiveDiff(sys, nextState.qCur, state.qCur);
      const dgS = new Float64Array(sys.m);
      for (let i = 0; i < sys.m; i++) dgS[i] = gSNew[i] - gS[i];
      if (!updateHessian(sys.m, hS, actualDs, dgS)) {
        hS = buildLindhHessian(sys, numbers, x);
        hessianIsFresh = true;
      } else {
        hessianIsFresh = false;
      }
      state = nextState;
    } else {
      if (++refreshes <= 8) {
        const rebuilt = buildInternalSystem(numbers, x);
        const rebuiltState = rebuilt ? evaluateDelocalizedState(rebuilt, x) : null;
        if (rebuilt && rebuiltState) {
          sys = rebuilt;
          state = rebuiltState;
          hS = buildLindhHessian(sys, numbers, x);
          hessianIsFresh = true;
          continue;
        }
      }
      return delegateFallback();
    }
  }

  return finish(false);
}

// ============================================================================
// PART 2: Exact Point-Group Symmetry + Translational Invariance FD Hessian
// ============================================================================

function mat3MulVec(R, v) {
  return [
    R[0] * v[0] + R[1] * v[1] + R[2] * v[2],
    R[3] * v[0] + R[4] * v[1] + R[5] * v[2],
    R[6] * v[0] + R[7] * v[1] + R[8] * v[2],
  ];
}

function mat3Mul(A, B) {
  const C = new Float64Array(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      C[i * 3 + j] =
        A[i * 3 + 0] * B[0 * 3 + j] +
        A[i * 3 + 1] * B[1 * 3 + j] +
        A[i * 3 + 2] * B[2 * 3 + j];
    }
  }
  return C;
}

function mat3Transpose(A) {
  return Float64Array.from([
    A[0], A[3], A[6],
    A[1], A[4], A[7],
    A[2], A[5], A[8],
  ]);
}

function mat3Det(R) {
  return (
    R[0] * (R[4] * R[8] - R[5] * R[7]) -
    R[1] * (R[3] * R[8] - R[5] * R[6]) +
    R[2] * (R[3] * R[7] - R[4] * R[6])
  );
}

function rotationMatrix3(axis, angle) {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const t = 1.0 - c;
  const [x, y, z] = axis;
  return Float64Array.from([
    c + x * x * t, x * y * t - z * s, x * z * t + y * s,
    y * x * t + z * s, c + y * y * t, y * z * t - x * s,
    z * x * t - y * s, z * y * t + x * s, c + z * z * t,
  ]);
}

function reflectionMatrix3(n) {
  const [x, y, z] = n;
  return Float64Array.from([
    1 - 2 * x * x, -2 * x * y, -2 * x * z,
    -2 * y * x, 1 - 2 * y * y, -2 * y * z,
    -2 * z * x, -2 * z * y, 1 - 2 * z * z,
  ]);
}

function orthogonalUnit(u) {
  const ref = Math.abs(u[0]) > 0.7 ? [0, 1, 0] : [1, 0, 0];
  const d = vdot(ref, u);
  const v = [ref[0] - d * u[0], ref[1] - d * u[1], ref[2] - d * u[2]];
  return vscale(v, 1.0 / vnorm(v));
}

function detectExactSymmetry(numbers, coordsBohr, center, inertiaEig, isLinear) {
  const symTol = 1e-6;
  const maxGroupOrder = 120;
  const nAtoms = numbers.length;
  const idR = Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1]);
  const idPerm = Int32Array.from({length: nAtoms}, (_, i) => i);
  if (nAtoms <= 1) return [{R: idR, perm: idPerm}];

  const centered = Array.from({length: nAtoms}, (_, i) => [
    coordsBohr[3 * i + 0] - center[0],
    coordsBohr[3 * i + 1] - center[1],
    coordsBohr[3 * i + 2] - center[2],
  ]);
  const radii = centered.map(vnorm);

  const verifyOp = R => {
    const RtR = mat3Mul(mat3Transpose(R), R);
    let orthoErr = 0;
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        const err = Math.abs(RtR[i * 3 + j] - (i === j ? 1 : 0));
        if (err > orthoErr) orthoErr = err;
      }
    }
    if (orthoErr > 1e-8) return null;
    const perm = new Int32Array(nAtoms).fill(-1);
    const used = new Uint8Array(nAtoms);
    for (let i = 0; i < nAtoms; i++) {
      const mapped = mat3MulVec(R, centered[i]);
      let best = -1;
      let bestDist = symTol;
      for (let j = 0; j < nAtoms; j++) {
        if (used[j] || numbers[j] !== numbers[i]) continue;
        const dist = vnorm(vsub(mapped, centered[j]));
        if (dist < bestDist) { bestDist = dist; best = j; }
      }
      if (best < 0) return null;
      perm[i] = best;
      used[best] = 1;
    }
    return perm;
  };

  const axes = [];
  const addAxis = raw => {
    const nrm = vnorm(raw);
    if (nrm < 1e-8) return;
    let u = vscale(raw, 1.0 / nrm);
    for (let k = 0; k < 3; k++) {
      if (Math.abs(u[k]) > 1e-6) {
        if (u[k] < 0) u = vscale(u, -1);
        break;
      }
    }
    for (const ex of axes) {
      if (vnorm(vsub(ex, u)) < 1e-5) return;
    }
    axes.push(u);
  };

  let linearAxis = [0, 0, 1];
  if (isLinear) {
    let maxR = 0;
    for (let i = 0; i < nAtoms; i++) {
      if (radii[i] > maxR) {
        maxR = radii[i];
        linearAxis = vscale(centered[i], 1.0 / radii[i]);
      }
    }
    const v1 = orthogonalUnit(linearAxis);
    const v2 = vcross(linearAxis, v1);
    addAxis(linearAxis);
    addAxis(v1);
    addAxis(v2);
    addAxis(vadd(v1, v2));
  } else {
    if (inertiaEig?.ok) {
      for (let c = 0; c < 3; c++) {
        addAxis([inertiaEig.q[0 * 3 + c], inertiaEig.q[1 * 3 + c], inertiaEig.q[2 * 3 + c]]);
      }
    }
    for (let i = 0; i < nAtoms; i++) addAxis(centered[i]);
    for (let i = 0; i < nAtoms; i++) {
      for (let j = i + 1; j < nAtoms; j++) {
        if (numbers[i] !== numbers[j] || Math.abs(radii[i] - radii[j]) > 1e-4) continue;
        addAxis(vsub(centered[i], centered[j]));
        addAxis(vadd(centered[i], centered[j]));
        addAxis(vcross(centered[i], centered[j]));
      }
    }
    if (nAtoms <= 24) {
      for (let i = 0; i < nAtoms; i++) {
        for (let j = i + 1; j < nAtoms; j++) {
          if (numbers[i] !== numbers[j] || Math.abs(radii[i] - radii[j]) > 1e-4) continue;
          for (let k = j + 1; k < nAtoms; k++) {
            if (numbers[k] !== numbers[i] || Math.abs(radii[k] - radii[i]) > 1e-4) continue;
            addAxis(vcross(vsub(centered[j], centered[i]), vsub(centered[k], centered[i])));
            addAxis(vadd(vadd(centered[i], centered[j]), centered[k]));
          }
        }
      }
    }
  }

  const group = [{R: idR, perm: idPerm}];
  const generators = [];

  const containsMatrix = R => {
    for (const op of group) {
      let s = 0;
      for (let i = 0; i < 9; i++) {
        const d = op.R[i] - R[i];
        s += d * d;
      }
      if (Math.sqrt(s) < 1e-5) return true;
    }
    return false;
  };

  const tryAddGenerator = R => {
    if (group.length >= maxGroupOrder || containsMatrix(R)) return;
    const perm = verifyOp(R);
    if (perm) {
      const op = {R, perm};
      generators.push(op);
      group.push(op);
    }
  };

  // Inversion -I.
  tryAddGenerator(Float64Array.from([-1, 0, 0, 0, -1, 0, 0, 0, -1]));

  for (const axis of axes) {
    const refl = reflectionMatrix3(axis);
    tryAddGenerator(refl);
    if (isLinear && Math.abs(vdot(axis, linearAxis)) > 1.0 - 1e-5) {
      tryAddGenerator(rotationMatrix3(axis, Math.PI));
      tryAddGenerator(rotationMatrix3(axis, 0.5 * Math.PI));
      continue;
    }
    for (const order of [2, 3, 4, 5, 6]) {
      const rot = rotationMatrix3(axis, (2.0 * Math.PI) / order);
      tryAddGenerator(rot);
      if (order === 4 || order === 6) tryAddGenerator(mat3Mul(refl, rot));
    }
  }

  // BFS finite group closure, directly verifying every product.
  for (let idx = 0; idx < group.length && group.length < maxGroupOrder; idx++) {
    const curR = group[idx].R;
    for (const gen of generators) {
      if (group.length >= maxGroupOrder) break;
      const prod = mat3Mul(curR, gen.R);
      if (containsMatrix(prod)) continue;
      const perm = verifyOp(prod);
      if (perm) group.push({R: prod, perm});
    }
  }
  return group;
}

function chooseSiteFrame(rep, group) {
  const mirrorNormals = [];
  const c2Axes = [];
  const rotAxes = [];
  const pushUnique = (list, raw) => {
    const nrm = vnorm(raw);
    if (nrm < 1e-8) return;
    const u = vscale(raw, 1.0 / nrm);
    for (const ex of list) {
      if (Math.abs(vdot(ex, u)) > 1.0 - 1e-5) return;
    }
    list.push(u);
  };

  for (const op of group) {
    if (op.perm[rep] !== rep) continue;
    const R = op.R;
    const det = mat3Det(R);
    const tr = R[0] + R[4] + R[8];
    if (det < 0 && Math.abs(tr - 1.0) < 1e-5) {
      // Pure reflection: eigenvector with eigenvalue -1 is any nonzero column of (I - R).
      for (let c = 0; c < 3; c++) {
        const col = [(c === 0 ? 1 : 0) - R[c], (c === 1 ? 1 : 0) - R[3 + c], (c === 2 ? 1 : 0) - R[6 + c]];
        if (vnorm(col) > 1e-5) { pushUnique(mirrorNormals, col); break; }
      }
    } else if (det > 0 && Math.abs(tr + 1.0) < 1e-5) {
      // C2 rotation: eigenvector with eigenvalue +1 is any nonzero column of (I + R).
      for (let c = 0; c < 3; c++) {
        const col = [(c === 0 ? 1 : 0) + R[c], (c === 1 ? 1 : 0) + R[3 + c], (c === 2 ? 1 : 0) + R[6 + c]];
        if (vnorm(col) > 1e-5) { pushUnique(c2Axes, col); break; }
      }
    } else if (det > 0 && Math.abs(tr - 3.0) > 1e-5) {
      pushUnique(rotAxes, [R[7] - R[5], R[2] - R[6], R[3] - R[1]]);
    }
  }

  const makeFrame = (e0, e1) => {
    const u0 = vscale(e0, 1.0 / vnorm(e0));
    const proj = vdot(e1, u0);
    const t1 = vsub(e1, vscale(u0, proj));
    const u1 = vscale(t1, 1.0 / vnorm(t1));
    const u2 = vcross(u0, u1);
    return [u0, u1, u2]; // 3 orthonormal column vectors
  };

  for (let i = 0; i < mirrorNormals.length; i++) {
    for (let j = i + 1; j < mirrorNormals.length; j++) {
      if (Math.abs(vdot(mirrorNormals[i], mirrorNormals[j])) < 1e-5) {
        return makeFrame(mirrorNormals[i], mirrorNormals[j]);
      }
    }
  }
  if (mirrorNormals.length > 0) {
    const n = mirrorNormals[0];
    for (const a of c2Axes) {
      if (Math.abs(vdot(n, a)) < 1e-5) return makeFrame(n, vcross(a, n));
    }
    for (const a of rotAxes) {
      if (Math.abs(vdot(n, a)) < 1e-5) return makeFrame(n, vcross(a, n));
    }
    return makeFrame(n, orthogonalUnit(n));
  }
  if (c2Axes.length > 0) {
    const a = c2Axes[0];
    const e0 = orthogonalUnit(a);
    return makeFrame(e0, vcross(a, e0));
  }
  return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
}

function buildSymmetryFdContext(numbers, coordsBohr, masses) {
  const nAtoms = numbers.length;
  let totalMass = 0;
  const com = [0, 0, 0];
  for (let a = 0; a < nAtoms; a++) {
    totalMass += masses[a];
    com[0] += masses[a] * coordsBohr[3 * a + 0];
    com[1] += masses[a] * coordsBohr[3 * a + 1];
    com[2] += masses[a] * coordsBohr[3 * a + 2];
  }
  com[0] /= totalMass; com[1] /= totalMass; com[2] /= totalMass;

  const inertia = new Float64Array(9);
  for (let a = 0; a < nAtoms; a++) {
    const m = masses[a];
    const dx = coordsBohr[3 * a + 0] - com[0];
    const dy = coordsBohr[3 * a + 1] - com[1];
    const dz = coordsBohr[3 * a + 2] - com[2];
    const r2 = dx * dx + dy * dy + dz * dz;
    inertia[0] += m * (r2 - dx * dx);
    inertia[1] -= m * dx * dy;
    inertia[2] -= m * dx * dz;
    inertia[3] -= m * dy * dx;
    inertia[4] += m * (r2 - dy * dy);
    inertia[5] -= m * dy * dz;
    inertia[6] -= m * dz * dx;
    inertia[7] -= m * dz * dy;
    inertia[8] += m * (r2 - dz * dz);
  }
  const inertiaEig = symmetricEigenHouseholder(inertia, 3);
  const isLinear = nAtoms >= 2 && inertiaEig.ok &&
    inertiaEig.values[0] <= 1e-8 * Math.max(inertiaEig.values[2], 1.0);
  return {com, inertiaEig, isLinear};
}

function planSymmetryFdDisplacements(numbers, coordsBohr, centerForces, ctx, stepBohr, useSymmetry) {
  const nAtoms = numbers.length;
  const dof = nAtoms * 3;
  const group = useSymmetry
    ? detectExactSymmetry(numbers, coordsBohr, ctx.com, ctx.inertiaEig, ctx.isLinear)
    : [{R: Float64Array.from([1, 0, 0, 0, 1, 0, 0, 0, 1]), perm: Int32Array.from({length: nAtoms}, (_, i) => i)}];

  // Partition atoms into symmetry orbits.
  const assigned = new Uint8Array(nAtoms);
  const orbits = [];
  for (let a = 0; a < nAtoms; a++) {
    if (assigned[a]) continue;
    const members = [a];
    const memberOpIdx = [0];
    assigned[a] = 1;
    for (let oi = 0; oi < group.length; oi++) {
      const mapped = group[oi].perm[a];
      if (!assigned[mapped]) {
        assigned[mapped] = 1;
        members.push(mapped);
        memberOpIdx.push(oi);
      }
    }
    const frame = useSymmetry ? chooseSiteFrame(a, group) : [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const axes = [];
    let dispCount = 0;
    for (let k = 0; k < 3; k++) {
      const ek = frame[k];
      let plan = {mode: "pm", opIdx: -1, srcAxis: -1, sign: 1, plusTask: -1, minusTask: -1};
      if (useSymmetry && group.length > 1) {
        let mapped = false;
        for (let m = 0; m < k && !mapped; m++) {
          const em = frame[m];
          for (let oi = 0; oi < group.length; oi++) {
            if (group[oi].perm[a] !== a) continue;
            const rem = mat3MulVec(group[oi].R, em);
            if (vnorm(vsub(rem, ek)) < 1e-6) {
              plan = {mode: "map", opIdx: oi, srcAxis: m, sign: 1, plusTask: -1, minusTask: -1};
              mapped = true;
              break;
            }
            if (vnorm(vadd(rem, ek)) < 1e-6) {
              plan = {mode: "map", opIdx: oi, srcAxis: m, sign: -1, plusTask: -1, minusTask: -1};
              mapped = true;
              break;
            }
          }
        }
        if (!mapped) {
          for (let oi = 0; oi < group.length; oi++) {
            if (group[oi].perm[a] !== a) continue;
            if (vnorm(vadd(mat3MulVec(group[oi].R, ek), ek)) < 1e-6) {
              plan = {mode: "plus", opIdx: oi, srcAxis: -1, sign: 1, plusTask: -1, minusTask: -1};
              break;
            }
          }
        }
      }
      if (plan.mode === "pm") dispCount += 2;
      else if (plan.mode === "plus") dispCount += 1;
      axes.push(plan);
    }
    orbits.push({rep: a, members, memberOpIdx, frame, axes, skippedByTranslation: false, dispCount});
  }

  // Eliminate one singleton orbit via exact translational sum rule when net force is conserved.
  let skippedSingleton = -1;
  let usedTranslation = false;
  if (useSymmetry && nAtoms >= 2 && orbits.length >= 2 && centerForces?.length === dof) {
    let fx = 0, fy = 0, fz = 0;
    for (let a = 0; a < nAtoms; a++) {
      fx += centerForces[3 * a + 0];
      fy += centerForces[3 * a + 1];
      fz += centerForces[3 * a + 2];
    }
    if (Math.hypot(fx, fy, fz) < 1e-5) {
      let bestOi = -1;
      let bestSavings = 0;
      for (let oi = 0; oi < orbits.length; oi++) {
        if (orbits[oi].members.length !== 1) continue;
        if (bestOi < 0 || orbits[oi].dispCount >= bestSavings) {
          bestOi = oi;
          bestSavings = orbits[oi].dispCount;
        }
      }
      if (bestOi >= 0) {
        orbits[bestOi].skippedByTranslation = true;
        skippedSingleton = orbits[bestOi].rep;
        usedTranslation = true;
      }
    }
  }

  const tasks = [];
  for (const orbit of orbits) {
    if (orbit.skippedByTranslation) continue;
    for (let k = 0; k < 3; k++) {
      const ap = orbit.axes[k];
      const ek = orbit.frame[k];
      if (ap.mode === "pm") {
        ap.plusTask = tasks.length;
        tasks.push({atom: orbit.rep, delta: vscale(ek, stepBohr)});
        ap.minusTask = tasks.length;
        tasks.push({atom: orbit.rep, delta: vscale(ek, -stepBohr)});
      } else if (ap.mode === "plus") {
        ap.plusTask = tasks.length;
        tasks.push({atom: orbit.rep, delta: vscale(ek, stepBohr)});
      }
    }
  }
  return {group, orbits, tasks, skippedSingleton, usedTranslation};
}

function assembleSymmetryFdHessian(nAtoms, stepBohr, useSymmetry, fdPlan, forceResults) {
  const dof = nAtoms * 3;
  const fullDisplacements = 2 * dof;
  const {group, orbits, tasks, skippedSingleton, usedTranslation} = fdPlan;

  const hessian = new Float64Array(dof * dof);
  const setBlock = (rowAtom, colAtom, blk) => {
    const r0 = 3 * rowAtom;
    const c0 = 3 * colAtom;
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) hessian[(r0 + r) * dof + (c0 + c)] = blk[r * 3 + c];
    }
  };
  const getBlock = (rowAtom, colAtom) => {
    const blk = new Float64Array(9);
    const r0 = 3 * rowAtom;
    const c0 = 3 * colAtom;
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) blk[r * 3 + c] = hessian[(r0 + r) * dof + (c0 + c)];
    }
    return blk;
  };

  for (const orbit of orbits) {
    if (orbit.skippedByTranslation) continue;
    const rep = orbit.rep;
    const hDir = [new Float64Array(dof), new Float64Array(dof), new Float64Array(dof)];
    for (let k = 0; k < 3; k++) {
      const ap = orbit.axes[k];
      if (ap.mode === "pm") {
        const fp = forceResults[ap.plusTask];
        const fm = forceResults[ap.minusTask];
        for (let i = 0; i < dof; i++) hDir[k][i] = (fm[i] - fp[i]) / (2 * stepBohr);
      } else if (ap.mode === "plus") {
        const fp = forceResults[ap.plusTask];
        const op = group[ap.opIdx];
        const fm = new Float64Array(dof);
        for (let i = 0; i < nAtoms; i++) {
          const rf = mat3MulVec(op.R, [fp[3 * i], fp[3 * i + 1], fp[3 * i + 2]]);
          const dst = 3 * op.perm[i];
          fm[dst + 0] = rf[0]; fm[dst + 1] = rf[1]; fm[dst + 2] = rf[2];
        }
        for (let i = 0; i < dof; i++) hDir[k][i] = (fm[i] - fp[i]) / (2 * stepBohr);
      } else {
        const op = group[ap.opIdx];
        const src = hDir[ap.srcAxis];
        for (let i = 0; i < nAtoms; i++) {
          const rh = mat3MulVec(op.R, [src[3 * i], src[3 * i + 1], src[3 * i + 2]]);
          const dst = 3 * op.perm[i];
          hDir[k][dst + 0] = ap.sign * rh[0];
          hDir[k][dst + 1] = ap.sign * rh[1];
          hDir[k][dst + 2] = ap.sign * rh[2];
        }
      }
    }

    const Et = Float64Array.from([
      orbit.frame[0][0], orbit.frame[0][1], orbit.frame[0][2],
      orbit.frame[1][0], orbit.frame[1][1], orbit.frame[1][2],
      orbit.frame[2][0], orbit.frame[2][1], orbit.frame[2][2],
    ]);
    for (let i = 0; i < nAtoms; i++) {
      const M = Float64Array.from([
        hDir[0][3 * i + 0], hDir[1][3 * i + 0], hDir[2][3 * i + 0],
        hDir[0][3 * i + 1], hDir[1][3 * i + 1], hDir[2][3 * i + 1],
        hDir[0][3 * i + 2], hDir[1][3 * i + 2], hDir[2][3 * i + 2],
      ]);
      setBlock(i, rep, mat3Mul(M, Et));
    }

    for (let mi = 1; mi < orbit.members.length; mi++) {
      const member = orbit.members[mi];
      const op = group[orbit.memberOpIdx[mi]];
      const Rt = mat3Transpose(op.R);
      for (let i = 0; i < nAtoms; i++) {
        const blk = getBlock(i, rep);
        setBlock(op.perm[i], member, mat3Mul(mat3Mul(op.R, blk), Rt));
      }
    }
  }

  if (skippedSingleton >= 0) {
    for (let i = 0; i < nAtoms; i++) {
      const sum = new Float64Array(9);
      for (let j = 0; j < nAtoms; j++) {
        if (j === skippedSingleton) continue;
        const blk = getBlock(i, j);
        for (let k = 0; k < 9; k++) sum[k] -= blk[k];
      }
      setBlock(i, skippedSingleton, sum);
    }
  }

  let asymmetry = 0;
  let allFinite = true;
  for (let i = 0; i < dof; i++) {
    for (let j = 0; j < dof; j++) {
      const hij = hessian[i * dof + j];
      if (!Number.isFinite(hij)) { allFinite = false; break; }
      const diff = Math.abs(hij - hessian[j * dof + i]);
      if (diff > asymmetry) asymmetry = diff;
    }
    if (!allFinite) break;
  }
  const usedReduction = useSymmetry && (tasks.length < fullDisplacements) && (group.length > 1 || usedTranslation);
  return {
    hessian,
    asymmetry: allFinite ? asymmetry : Infinity,
    allFinite,
    evaluatedDisplacements: tasks.length,
    fullDisplacements,
    symmetryOrder: group.length,
    usedReduction,
    hessianMethod: usedReduction ? "symmetry-fd" : "full-fd",
  };
}

/** Build the Cartesian finite-difference Hessian (Hartree/Bohr^2) using exact
 * point-group orbit reduction, site-symmetry local-frame reduction, and singleton-orbit
 * translational invariance. Fails closed to full 6N central FD if asymmetry > 1e-4. */
export function computeSymmetryReducedFdHessian(numbers, coordsBohr, centerForces, masses, evaluateFn, options = {}) {
  const nAtoms = numbers.length;
  const dof = nAtoms * 3;
  const stepBohr = Number.isFinite(options.stepBohr) && options.stepBohr > 0 ? options.stepBohr : 0.01;
  const allowSymmetry = options.allowSymmetry !== false;
  const asymmetryGate = Number.isFinite(options.symmetryAsymmetryGate) ? options.symmetryAsymmetryGate : 1e-4;
  const ctx = buildSymmetryFdContext(numbers, coordsBohr, masses);

  const runPlan = useSymmetry => {
    const fdPlan = planSymmetryFdDisplacements(numbers, coordsBohr, centerForces, ctx, stepBohr, useSymmetry);
    const pos = Float64Array.from(coordsBohr);
    const forceResults = new Array(fdPlan.tasks.length);
    for (let t = 0; t < fdPlan.tasks.length; t++) {
      const {atom, delta} = fdPlan.tasks[t];
      const base = 3 * atom;
      pos[base + 0] = coordsBohr[base + 0] + delta[0];
      pos[base + 1] = coordsBohr[base + 1] + delta[1];
      pos[base + 2] = coordsBohr[base + 2] + delta[2];
      forceResults[t] = evaluateFn(pos).forces;
      pos[base + 0] = coordsBohr[base + 0];
      pos[base + 1] = coordsBohr[base + 1];
      pos[base + 2] = coordsBohr[base + 2];
      if (options.onProgress) {
        const scaledStep = Math.max(1, Math.round(((t + 1) * dof) / Math.max(1, fdPlan.tasks.length)));
        options.onProgress(Math.min(scaledStep, dof), dof);
      }
    }
    return assembleSymmetryFdHessian(nAtoms, stepBohr, useSymmetry, fdPlan, forceResults);
  };

  let res = runPlan(allowSymmetry);
  // Fail-closed gate: fall back to full 6N if symmetry/translation broke Hessian symmetry.
  if (allowSymmetry && res.usedReduction && (!res.allFinite || res.asymmetry > asymmetryGate)) {
    res = runPlan(false);
  }
  return res;
}

/** Async Cartesian FD Hessian builder using exact point-group symmetry + translational
 * invariance for WebGPU / async evaluators. Fails closed to full 6N if asymmetry > 1e-4. */
export async function computeSymmetryReducedFdHessianAsync(
  numbers,
  coordsBohr,
  centerForces,
  masses,
  evaluateFn,
  options = {},
) {
  const nAtoms = numbers.length;
  const dof = nAtoms * 3;
  const stepBohr = Number.isFinite(options.stepBohr) && options.stepBohr > 0 ? options.stepBohr : 0.01;
  const allowSymmetry = options.allowSymmetry !== false;
  const asymmetryGate = Number.isFinite(options.symmetryAsymmetryGate) ? options.symmetryAsymmetryGate : 1e-4;
  const ctx = buildSymmetryFdContext(numbers, coordsBohr, masses);

  const runPlan = async useSymmetry => {
    const fdPlan = planSymmetryFdDisplacements(numbers, coordsBohr, centerForces, ctx, stepBohr, useSymmetry);
    const pos = Float64Array.from(coordsBohr);
    const forceResults = new Array(fdPlan.tasks.length);
    for (let t = 0; t < fdPlan.tasks.length; t++) {
      const {atom, delta} = fdPlan.tasks[t];
      const base = 3 * atom;
      pos[base + 0] = coordsBohr[base + 0] + delta[0];
      pos[base + 1] = coordsBohr[base + 1] + delta[1];
      pos[base + 2] = coordsBohr[base + 2] + delta[2];
      forceResults[t] = (await evaluateFn(pos)).forces;
      pos[base + 0] = coordsBohr[base + 0];
      pos[base + 1] = coordsBohr[base + 1];
      pos[base + 2] = coordsBohr[base + 2];
      if (options.onProgress) {
        const scaledStep = Math.max(1, Math.round(((t + 1) * dof) / Math.max(1, fdPlan.tasks.length)));
        options.onProgress(Math.min(scaledStep, dof), dof);
      }
    }
    return assembleSymmetryFdHessian(nAtoms, stepBohr, useSymmetry, fdPlan, forceResults);
  };

  let res = await runPlan(allowSymmetry);
  if (allowSymmetry && res.usedReduction && (!res.allFinite || res.asymmetry > asymmetryGate)) {
    res = await runPlan(false);
  }
  return res;
}
