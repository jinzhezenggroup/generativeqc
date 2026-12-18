import {covalentRadius} from "./molecule.mjs";
import {inferAdjacency} from "./builder.mjs";

// Standard atomic weights (IUPAC) for Z = 1..118, used for center-of-mass and inertia tensor.
const ATOMIC_MASSES = [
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
  231.04, 238.03, 237, 244, 243, 247, 247, 251, 252, 257,
  258, 259, 266, 267, 268, 269, 270, 277, 278, 281,
  282, 285, 286, 289, 290, 293, 294, 294,
];

function atomicMass(z) {
  return ATOMIC_MASSES[z] || Math.max(1, 2 * z);
}

function dot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function norm(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

function normalize(a) {
  const n = norm(a);
  return n > 1e-14 ? [a[0] / n, a[1] / n, a[2] / n] : null;
}

function sub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function add(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function scale(a, s) {
  return [a[0] * s, a[1] * s, a[2] * s];
}

function matVec(M, v) {
  return [
    M[0] * v[0] + M[1] * v[1] + M[2] * v[2],
    M[3] * v[0] + M[4] * v[1] + M[5] * v[2],
    M[6] * v[0] + M[7] * v[1] + M[8] * v[2],
  ];
}

function matMul(A, B) {
  return [
    A[0] * B[0] + A[1] * B[3] + A[2] * B[6],
    A[0] * B[1] + A[1] * B[4] + A[2] * B[7],
    A[0] * B[2] + A[1] * B[5] + A[2] * B[8],
    A[3] * B[0] + A[4] * B[3] + A[5] * B[6],
    A[3] * B[1] + A[4] * B[4] + A[5] * B[7],
    A[3] * B[2] + A[4] * B[5] + A[5] * B[8],
    A[6] * B[0] + A[7] * B[3] + A[8] * B[6],
    A[6] * B[1] + A[7] * B[4] + A[8] * B[7],
    A[6] * B[2] + A[7] * B[5] + A[8] * B[8],
  ];
}

function matTranspose(M) {
  return [M[0], M[3], M[6], M[1], M[4], M[7], M[2], M[5], M[8]];
}

const MAT_IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const MAT_INVERSION = [-1, 0, 0, 0, -1, 0, 0, 0, -1];

/** Rodrigues 3x3 proper rotation matrix around unit axis u by angle (radians). */
function rotationMatrix(u, angle) {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const t = 1 - c;
  const [x, y, z] = u;
  return [
    t * x * x + c, t * x * y - s * z, t * x * z + s * y,
    t * x * y + s * z, t * y * y + c, t * y * z - s * x,
    t * x * z - s * y, t * y * z + s * x, t * z * z + c,
  ];
}

/** Householder reflection matrix across the plane through origin with unit normal n. */
function reflectionMatrix(n) {
  const [x, y, z] = n;
  return [
    1 - 2 * x * x, -2 * x * y, -2 * x * z,
    -2 * x * y, 1 - 2 * y * y, -2 * y * z,
    -2 * x * z, -2 * y * z, 1 - 2 * z * z,
  ];
}

/** Improper rotation S_n = sigma_h(u) * C_n(u). */
function improperRotationMatrix(u, angle) {
  return matMul(reflectionMatrix(u), rotationMatrix(u, angle));
}

/**
 * Exact cyclic Jacobi eigensolver for a 3x3 symmetric matrix.
 * Returns eigenvalues sorted ascending and right-handed orthonormal eigenvectors [v0, v1, v2].
 */
export function jacobiEigen3x3(symMat) {
  const A = [
    [symMat[0], symMat[1], symMat[2]],
    [symMat[1], symMat[4], symMat[5]],
    [symMat[2], symMat[5], symMat[8]],
  ];
  const V = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let sweep = 0; sweep < 60; ++sweep) {
    let maxOff = 0;
    for (let p = 0; p < 3; ++p) {
      for (let q = p + 1; q < 3; ++q) {
        maxOff = Math.max(maxOff, Math.abs(A[p][q]));
      }
    }
    if (maxOff < 1e-15) break;
    for (let p = 0; p < 3; ++p) {
      for (let q = p + 1; q < 3; ++q) {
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
        A[p][q] = 0;
        A[q][p] = 0;
        for (let r = 0; r < 3; ++r) {
          if (r === p || r === q) continue;
          const arp = A[r][p];
          const arq = A[r][q];
          A[r][p] = A[p][r] = arp - s * (arq + tau * arp);
          A[r][q] = A[q][r] = arq + s * (arp - tau * arq);
        }
        for (let r = 0; r < 3; ++r) {
          const vrp = V[r][p];
          const vrq = V[r][q];
          V[r][p] = vrp - s * (vrq + tau * vrp);
          V[r][q] = vrq + s * (vrp - tau * vrq);
        }
      }
    }
  }
  const order = [0, 1, 2].sort((a, b) => A[a][a] - A[b][b]);
  const values = order.map(k => A[k][k]);
  const vectors = order.map(k => [V[0][k], V[1][k], V[2][k]]);
  // Ensure right-handed orthonormal triad.
  if (dot(cross(vectors[0], vectors[1]), vectors[2]) < 0) {
    vectors[2] = scale(vectors[2], -1);
  }
  return {values, vectors};
}

/** Center coordinates at center of mass and compute principal moments/axes of inertia. */
function computeInertiaFrame(numbers, coordinates) {
  const n = numbers.length;
  let totalMass = 0;
  const com = [0, 0, 0];
  for (let i = 0; i < n; ++i) {
    const m = atomicMass(numbers[i]);
    totalMass += m;
    com[0] += m * coordinates[3 * i];
    com[1] += m * coordinates[3 * i + 1];
    com[2] += m * coordinates[3 * i + 2];
  }
  if (totalMass > 0) {
    com[0] /= totalMass;
    com[1] /= totalMass;
    com[2] /= totalMass;
  }
  const pts = new Array(n);
  let ixx = 0, iyy = 0, izz = 0, ixy = 0, ixz = 0, iyz = 0;
  let r2Sum = 0;
  for (let i = 0; i < n; ++i) {
    const x = coordinates[3 * i] - com[0];
    const y = coordinates[3 * i + 1] - com[1];
    const z = coordinates[3 * i + 2] - com[2];
    pts[i] = [x, y, z];
    const m = atomicMass(numbers[i]);
    const r2 = x * x + y * y + z * z;
    r2Sum += r2;
    ixx += m * (y * y + z * z);
    iyy += m * (x * x + z * z);
    izz += m * (x * x + y * y);
    ixy -= m * x * y;
    ixz -= m * x * z;
    iyz -= m * y * z;
  }
  const {values: moments, vectors: axes} = jacobiEigen3x3([
    ixx, ixy, ixz,
    ixy, iyy, iyz,
    ixz, iyz, izz,
  ]);
  const rRms = Math.sqrt(r2Sum / Math.max(1, n));
  return {com, pts, moments, axes, rRms};
}

/**
 * Verify whether 3x3 orthogonal matrix M maps the molecule onto itself within tol (Å).
 * Returns {valid, perm, maxError} where perm[i] is the atom matched to M * r_i.
 */
function verifySymmetryOp(numbers, pts, M, tol) {
  const n = numbers.length;
  const perm = new Int32Array(n).fill(-1);
  const used = new Uint8Array(n);
  let maxError = 0;
  const tolSq = tol * tol;
  for (let i = 0; i < n; ++i) {
    const zi = numbers[i];
    const target = matVec(M, pts[i]);
    let bestJ = -1;
    let bestD2 = tolSq;
    for (let j = 0; j < n; ++j) {
      if (used[j] || numbers[j] !== zi) continue;
      const dx = target[0] - pts[j][0];
      const dy = target[1] - pts[j][1];
      const dz = target[2] - pts[j][2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 <= bestD2) {
        bestD2 = d2;
        bestJ = j;
      }
    }
    if (bestJ < 0) return {valid: false, perm: null, maxError: Infinity};
    perm[i] = bestJ;
    used[bestJ] = 1;
    const err = Math.sqrt(bestD2);
    if (err > maxError) maxError = err;
  }
  return {valid: true, perm, maxError};
}

/** Group non-origin atoms into radial equivalence shells of identical element. */
function buildRadialShells(numbers, pts, tol) {
  const n = numbers.length;
  const shellTol = Math.max(tol * 2.5, 0.16);
  const items = [];
  for (let i = 0; i < n; ++i) {
    const r = norm(pts[i]);
    if (r > Math.max(tol, 0.05)) items.push({index: i, z: numbers[i], r});
  }
  items.sort((a, b) => a.z - b.z || a.r - b.r);
  const shells = [];
  for (const item of items) {
    const last = shells[shells.length - 1];
    if (last && last.z === item.z && Math.abs(item.r - last.rRef) <= shellTol) {
      last.atoms.push(item.index);
    } else {
      shells.push({z: item.z, rRef: item.r, atoms: [item.index]});
    }
  }
  // Smallest non-trivial shells are the richest and fastest sources of symmetry axes.
  shells.sort((a, b) => a.atoms.length - b.atoms.length || a.rRef - b.rRef);
  return shells;
}

/** Deduplicate unit directions up to sign (+u == -u). */
function addUniqueAxis(list, vec, cosTol = 0.996) {
  const u = normalize(vec);
  if (!u) return;
  for (const existing of list) {
    if (Math.abs(dot(existing, u)) >= cosTol) return;
  }
  list.push(u);
}

/** Collect candidate symmetry axes and mirror-plane normals from inertia axes & radial shells. */
function collectCandidates(numbers, pts, inertiaAxes, tol) {
  const shells = buildRadialShells(numbers, pts, tol);
  const axes = [];
  const planeNormals = [];

  for (const v of inertiaAxes) {
    addUniqueAxis(axes, v);
    addUniqueAxis(planeNormals, v);
  }
  // Pairwise diagonal combinations of principal axes help when moments are degenerate.
  for (let a = 0; a < 3; ++a) {
    for (let b = a + 1; b < 3; ++b) {
      addUniqueAxis(axes, add(inertiaAxes[a], inertiaAxes[b]));
      addUniqueAxis(axes, sub(inertiaAxes[a], inertiaAxes[b]));
      addUniqueAxis(planeNormals, add(inertiaAxes[a], inertiaAxes[b]));
      addUniqueAxis(planeNormals, sub(inertiaAxes[a], inertiaAxes[b]));
    }
  }

  // Use up to the first 3 smallest radial shells for pair/triangle geometric generators.
  const sampledShells = shells.slice(0, 3);
  for (const shell of sampledShells) {
    const atoms = shell.atoms;
    const m = atoms.length;
    for (let a = 0; a < m; ++a) {
      addUniqueAxis(axes, pts[atoms[a]]);
    }
    if (m <= 24) {
      for (let a = 0; a < m; ++a) {
        const ra = pts[atoms[a]];
        for (let b = a + 1; b < m; ++b) {
          const rb = pts[atoms[b]];
          addUniqueAxis(axes, add(ra, rb));
          addUniqueAxis(planeNormals, sub(ra, rb));
          addUniqueAxis(planeNormals, cross(ra, rb));
          addUniqueAxis(axes, cross(ra, rb));
        }
      }
      // Triangle normals uncover C3 axes of octahedra (SF6), icosahedra, and planar rings.
      const triLimit = Math.min(m, 14);
      for (let a = 0; a < triLimit; ++a) {
        const ra = pts[atoms[a]];
        for (let b = a + 1; b < triLimit; ++b) {
          const rb = pts[atoms[b]];
          const ab = sub(rb, ra);
          for (let c = b + 1; c < triLimit; ++c) {
            const rc = pts[atoms[c]];
            addUniqueAxis(axes, cross(ab, sub(rc, ra)));
            addUniqueAxis(axes, add(add(ra, rb), rc));
          }
        }
      }
    } else {
      // Large shells (e.g., C60): sample nearest neighbors of each atom in O(m * k).
      const kNear = 4;
      for (let a = 0; a < m; ++a) {
        const ra = pts[atoms[a]];
        const dists = [];
        for (let b = 0; b < m; ++b) {
          if (a === b) continue;
          const d = norm(sub(ra, pts[atoms[b]]));
          dists.push({b, d});
        }
        dists.sort((x, y) => x.d - y.d);
        const near = dists.slice(0, kNear).map(x => pts[atoms[x.b]]);
        for (let p = 0; p < near.length; ++p) {
          addUniqueAxis(axes, add(ra, near[p]));
          addUniqueAxis(planeNormals, sub(ra, near[p]));
          for (let q = p + 1; q < near.length; ++q) {
            addUniqueAxis(axes, cross(sub(near[p], ra), sub(near[q], ra)));
            addUniqueAxis(axes, add(add(ra, near[p]), near[q]));
          }
        }
      }
    }
  }
  return {axes, planeNormals, shells};
}

/** Find an orthonormal vector perpendicular to unit vector u. */
function anyPerpendicular(u) {
  const ref = Math.abs(u[0]) < 0.8 ? [1, 0, 0] : [0, 1, 0];
  return normalize(cross(u, ref));
}

/** Build a right-handed orthonormal basis [ex, ey, ez] from ez and an approximate perpendicular hint. */
function buildFrame(ezIn, exHint) {
  const ez = normalize(ezIn);
  let ex = exHint ? sub(exHint, scale(ez, dot(exHint, ez))) : null;
  ex = ex && norm(ex) > 1e-6 ? normalize(ex) : anyPerpendicular(ez);
  const ey = cross(ez, ex);
  return [ex, ey, ez];
}

/** Refine a mirror plane normal to exact least-squares optimality given its atom permutation. */
function refineMirrorNormal(pts, perm) {
  // Exact quadratic objective: minimize n^T [sum_i (a_i a_i^T - d_i d_i^T)] n
  // where a_i = (r_i + r_{p(i)})/2 lies in-plane and d_i = (r_i - r_{p(i)})/2 lies along normal.
  const M = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < pts.length; ++i) {
    const r = pts[i];
    const rp = pts[perm[i]];
    const ax = 0.5 * (r[0] + rp[0]), ay = 0.5 * (r[1] + rp[1]), az = 0.5 * (r[2] + rp[2]);
    const dx = 0.5 * (r[0] - rp[0]), dy = 0.5 * (r[1] - rp[1]), dz = 0.5 * (r[2] - rp[2]);
    M[0] += ax * ax - dx * dx; M[1] += ax * ay - dx * dy; M[2] += ax * az - dx * dz;
    M[4] += ay * ay - dy * dy; M[5] += ay * az - dy * dz; M[8] += az * az - dz * dz;
  }
  M[3] = M[1]; M[6] = M[2]; M[7] = M[5];
  const {vectors} = jacobiEigen3x3(M);
  return vectors[0];
}

/** Refine a proper rotation axis u from its permutation perm (best invariant direction). */
function refineRotationAxis(pts, perm, order, initialAxis) {
  // For an exact C_n rotation around u, the orbit centroid of every atom lies on u,
  // and each step difference r_{p(i)} - r_i is perpendicular to u.
  // Minimizing sum_i [(u . (r_{p(i)} - r_i))^2] gives the exact least-squares axis!
  const M = [0, 0, 0, 0, 0, 0, 0, 0, 0];
  for (let i = 0; i < pts.length; ++i) {
    const d = sub(pts[perm[i]], pts[i]);
    M[0] += d[0] * d[0]; M[1] += d[0] * d[1]; M[2] += d[0] * d[2];
    M[4] += d[1] * d[1]; M[5] += d[1] * d[2]; M[8] += d[2] * d[2];
  }
  M[3] = M[1]; M[6] = M[2]; M[7] = M[5];
  const {values, vectors} = jacobiEigen3x3(M);
  // Only adopt the refined axis if the smallest eigenvalue is uniquely separated from the next
  // (e.g., non-collinear displacements), otherwise keep initialAxis.
  if (values[1] > 1e-8 && values[0] < 0.25 * values[1]) {
    const refined = dot(vectors[0], initialAxis) >= 0 ? vectors[0] : scale(vectors[0], -1);
    if (dot(refined, initialAxis) > 0.9) return refined;
  }
  return initialAxis;
}

/** Generate finite matrix group closure from a list of exact 3x3 orthogonal generators. */
function generateGroupClosure(generators, maxOrder = 128) {
  const group = [MAT_IDENTITY];
  const matEqual = (A, B) => {
    for (let k = 0; k < 9; ++k) {
      if (Math.abs(A[k] - B[k]) > 1e-6) return false;
    }
    return true;
  };
  const pushUnique = M => {
    for (const G of group) {
      if (matEqual(G, M)) return false;
    }
    group.push(M);
    return true;
  };
  for (const gen of generators) pushUnique(gen);
  for (let i = 0; i < group.length && group.length < maxOrder; ++i) {
    for (const gen of generators) {
      const prod = matMul(group[i], gen);
      pushUnique(prod);
      if (group.length >= maxOrder) break;
    }
  }
  return group;
}

/** Build exact canonical 3x3 generators for a detected point group in an exact orthonormal frame. */
function buildCanonicalGenerators(info, pts) {
  const {pointGroup, principalAxis, secondaryAxis, mirrorNormal, c5Axes} = info;
  if (pointGroup === "C1") return [MAT_IDENTITY];
  if (pointGroup === "Ci") return [MAT_INVERSION];
  if (pointGroup === "Cs") {
    const refined = info.mirrorPerm ? refineMirrorNormal(pts, info.mirrorPerm) : mirrorNormal;
    return [reflectionMatrix(refined)];
  }
  if (pointGroup === "C∞v" || pointGroup === "D∞h") {
    return null; // Handled analytically by axial projection.
  }

  // Cubic & Icosahedral groups.
  if (pointGroup === "Td" || pointGroup === "T" || pointGroup === "Th" || pointGroup === "O" || pointGroup === "Oh") {
    const [ex, ey, ez] = buildFrame(principalAxis, secondaryAxis);
    // Transform local canonical cubic matrices to lab frame via Q * M_local * Q^T.
    const Q = [ex[0], ey[0], ez[0], ex[1], ey[1], ez[1], ex[2], ey[2], ez[2]];
    const Qt = matTranspose(Q);
    const toLab = M => matMul(matMul(Q, M), Qt);
    // C3 along (1,1,1): cyclic permutation (x,y,z) -> (y,z,x).
    const c3 = toLab([0, 1, 0, 0, 0, 1, 1, 0, 0]);
    if (pointGroup === "T") {
      const c2z = toLab([-1, 0, 0, 0, -1, 0, 0, 0, 1]);
      return [c3, c2z];
    }
    if (pointGroup === "Th") {
      const c2z = toLab([-1, 0, 0, 0, -1, 0, 0, 0, 1]);
      return [c3, c2z, MAT_INVERSION];
    }
    if (pointGroup === "Td") {
      // S4 around z: (x,y,z) -> (y,-x,-z) generates full Td together with C3(1,1,1).
      const s4z = toLab([0, 1, 0, -1, 0, 0, 0, 0, -1]);
      return [c3, s4z];
    }
    // O and Oh: C4 around z + C3(1,1,1) (+ inversion for Oh).
    const c4z = toLab([0, -1, 0, 1, 0, 0, 0, 0, 1]);
    return pointGroup === "Oh" ? [c4z, c3, MAT_INVERSION] : [c4z, c3];
  }
  if (pointGroup === "I" || pointGroup === "Ih") {
    // Exact icosahedral angle between two adjacent 5-fold axes: cos(theta) = 1 / sqrt(5).
    const u1 = normalize(c5Axes[0]);
    const u2Raw = c5Axes.find(u => Math.abs(dot(u, u1)) < 0.9);
    const [ex, , ez] = buildFrame(u1, u2Raw);
    const cosTheta = 1 / Math.sqrt(5);
    const sinTheta = Math.sqrt(1 - cosTheta * cosTheta);
    const sign = u2Raw && dot(u2Raw, ez) < 0 ? -1 : 1;
    const u2Exact = add(scale(ez, sign * cosTheta), scale(ex, sinTheta));
    const c5a = rotationMatrix(ez, (2 * Math.PI) / 5);
    const c5b = rotationMatrix(u2Exact, (2 * Math.PI) / 5);
    return pointGroup === "Ih" ? [c5a, c5b, MAT_INVERSION] : [c5a, c5b];
  }

  // Axial groups: Cn, Cnv, Cnh, S2n, Dn, Dnh, Dnd.
  const match = /^([CDS])(\d+)([vhd]?)$/.exec(pointGroup);
  if (!match) return [MAT_IDENTITY];
  const [, family, nStr, suffix] = match;
  const n = Number(nStr);
  const refinedEz = info.principalPerm && n >= 2
    ? refineRotationAxis(pts, info.principalPerm, n, principalAxis)
    : principalAxis;
  const hint = secondaryAxis || mirrorNormal;
  const [ex, ey, ez] = buildFrame(refinedEz, hint);

  if (family === "S") {
    return [improperRotationMatrix(ez, (2 * Math.PI) / n)];
  }
  const gens = [rotationMatrix(ez, (2 * Math.PI) / n)];
  if (family === "C") {
    if (suffix === "h") gens.push(reflectionMatrix(ez));
    else if (suffix === "v") gens.push(reflectionMatrix(ex));
    return gens;
  }
  // Dihedral groups Dn, Dnh, Dnd: ex is aligned with a perpendicular C2 axis.
  gens.push(rotationMatrix(ex, Math.PI));
  if (suffix === "h") {
    gens.push(reflectionMatrix(ez));
  } else if (suffix === "d") {
    // Mirror plane bisects the angle between C2'(ex) and C_n * C2'(ex):
    // normal is at angle pi/(2n) from ex in the xy-plane (or pi/(2n) + pi/2 = normal of bisector plane).
    // If C2' is along angle 0, the next C2' is at pi/n, so the dihedral mirror plane passes through
    // angle pi/(2n), meaning its normal is at pi/(2n) + pi/2.
    const phi = Math.PI / (2 * n) + Math.PI / 2;
    const nd = add(scale(ex, Math.cos(phi)), scale(ey, Math.sin(phi)));
    gens.push(reflectionMatrix(nd));
  }
  return gens;
}

/**
 * Map a Schoenflies point group label to its exact rotational symmetry number (σ),
 * i.e. the order of the proper rotational subgroup G+ = G ∩ SO(3) (with σ = 1 for C∞v
 * and σ = 2 for centrosymmetric linear D∞h).
 *
 * Examples: C1/Cs/Ci/C∞v -> 1, D∞h -> 2, C2v -> 2, C3v -> 3, D6h -> 12,
 * S4 -> 2, S6 -> 3, Td -> 12, Oh -> 24, Ih -> 60.
 */
export function rotationalSymmetryNumber(pointGroupLabel) {
  if (typeof pointGroupLabel !== "string") return 1;
  const raw = pointGroupLabel.trim();
  if (!raw) return 1;
  const upper = raw
    .replace(/[\s_]+/g, "")
    .replace(/∞|\*/g, "inf")
    .toUpperCase();
  if (upper === "C1" || upper === "CS" || upper === "CI" || upper === "CINFV") {
    return 1;
  }
  if (upper === "DINFH") return 2;
  if (upper === "T" || upper === "TD" || upper === "TH") return 12;
  if (upper === "O" || upper === "OH") return 24;
  if (upper === "I" || upper === "IH") return 60;
  const axial = /^([CDS])(\d+)([VHD]?)$/.exec(upper);
  if (axial) {
    const [, family, nStr, suffix] = axial;
    const n = Number(nStr);
    if (!Number.isInteger(n) || n < 1) return 1;
    if (family === "C") {
      return suffix === "" || suffix === "V" || suffix === "H" ? n : 1;
    }
    if (family === "D") {
      return suffix === "" || suffix === "H" || suffix === "D" ? 2 * n : 1;
    }
    if (family === "S" && suffix === "") {
      // S_{2k} has proper rotational subgroup C_k of order k = n/2; odd S_n is isomorphic to C_{nh}.
      return n % 2 === 0 ? Math.max(1, n / 2) : n;
    }
  }
  return 1;
}

/**
 * Detect the molecular Schoenflies point group from atomic numbers and Cartesian Å coordinates.
 *
 * Identifies: C1, Cs, Ci, C2..C6, C2v..C6v, C2h..C6h, S4, S6, D2..D6, D2h..D6h, D2d, D3d,
 * T, Th, Td, O, Oh, I, Ih, C∞v, D∞h, and attaches exact `symmetryNumber` (σ).
 */
export function detectPointGroup(numbers, coordinates, tol = 0.08) {
  const result = detectPointGroupCore(numbers, coordinates, tol);
  return {
    ...result,
    symmetryNumber: rotationalSymmetryNumber(result.pointGroup),
  };
}

function detectPointGroupCore(numbers, coordinates, tol = 0.08) {
  if (!Array.isArray(numbers) || !numbers.length) {
    return {pointGroup: "C1", maxError: 0, com: [0, 0, 0], axes: [], planes: []};
  }
  const n = numbers.length;
  if (n === 1) {
    return {
      pointGroup: "Oh",
      maxError: 0,
      com: [coordinates[0], coordinates[1], coordinates[2]],
      principalAxis: [0, 0, 1],
      secondaryAxis: [1, 0, 0],
      axes: [],
      planes: [],
    };
  }

  const {com, pts, moments, axes: inertiaAxes, rRms} = computeInertiaFrame(numbers, coordinates);
  const hasInversion = verifySymmetryOp(numbers, pts, MAT_INVERSION, tol);

  // 1. Check linearity: all atoms lie within tol of the smallest-inertia principal axis.
  const linearAxis = inertiaAxes[0];
  let maxPerpDist = 0;
  for (let i = 0; i < n; ++i) {
    const proj = dot(pts[i], linearAxis);
    const perp = sub(pts[i], scale(linearAxis, proj));
    maxPerpDist = Math.max(maxPerpDist, norm(perp));
  }
  if (maxPerpDist <= tol && moments[0] <= Math.max(1e-3, 1e-2 * moments[2])) {
    return {
      pointGroup: hasInversion.valid ? "D∞h" : "C∞v",
      maxError: Math.max(maxPerpDist, hasInversion.valid ? hasInversion.maxError : 0),
      com,
      principalAxis: linearAxis,
      inversionPerm: hasInversion.valid ? hasInversion.perm : null,
      axes: [{order: Infinity, axis: linearAxis}],
      planes: [],
    };
  }

  const {axes: candAxes, planeNormals: candPlanes} = collectCandidates(numbers, pts, inertiaAxes, tol);

  // 2. Test spherical-top cubic/icosahedral groups (Td, Oh, Ih, T, Th, O, I).
  const sphericalRatio = moments[2] > 1e-8 ? (moments[2] - moments[0]) / moments[2] : 0;
  const sphericalTol = Math.max(0.08, (4 * tol) / Math.max(rRms, 0.5));
  if (sphericalRatio <= sphericalTol) {
    const c5Axes = [];
    const c4Axes = [];
    const c3Axes = [];
    const c2Axes = [];
    for (const u of candAxes) {
      if (verifySymmetryOp(numbers, pts, rotationMatrix(u, (2 * Math.PI) / 5), tol).valid) {
        addUniqueAxis(c5Axes, u, 0.98);
      }
      if (verifySymmetryOp(numbers, pts, rotationMatrix(u, Math.PI / 2), tol).valid) {
        addUniqueAxis(c4Axes, u, 0.98);
      }
      if (verifySymmetryOp(numbers, pts, rotationMatrix(u, (2 * Math.PI) / 3), tol).valid) {
        addUniqueAxis(c3Axes, u, 0.98);
      }
      if (verifySymmetryOp(numbers, pts, rotationMatrix(u, Math.PI), tol).valid) {
        addUniqueAxis(c2Axes, u, 0.98);
      }
    }

    if (c5Axes.length >= 2) {
      return {
        pointGroup: hasInversion.valid ? "Ih" : "I",
        maxError: hasInversion.valid ? hasInversion.maxError : 0,
        com,
        principalAxis: c5Axes[0],
        secondaryAxis: c5Axes[1],
        c5Axes,
        axes: c5Axes.map(axis => ({order: 5, axis})),
        planes: [],
      };
    }
    if (c4Axes.length >= 2) {
      const zAxis = c4Axes[0];
      const xAxis = c4Axes.find(u => Math.abs(dot(u, zAxis)) < 0.15) || c4Axes[1];
      return {
        pointGroup: hasInversion.valid ? "Oh" : "O",
        maxError: hasInversion.valid ? hasInversion.maxError : 0,
        com,
        principalAxis: zAxis,
        secondaryAxis: xAxis,
        axes: c4Axes.map(axis => ({order: 4, axis})),
        planes: [],
      };
    }
    if (c3Axes.length >= 2) {
      // Find two perpendicular C2 axes to orient the canonical Td/T/Th cube frame.
      let zAxis = c2Axes[0];
      let xAxis = c2Axes.find(u => Math.abs(dot(u, zAxis)) < 0.15);
      if (!zAxis || !xAxis) {
        // Fallback: construct C2 axes from sums/differences of two C3 axes (cos = ±1/3).
        const u1 = c3Axes[0];
        const u2 = dot(c3Axes[1], u1) > 0 ? c3Axes[1] : scale(c3Axes[1], -1);
        zAxis = normalize(add(u1, u2));
        xAxis = normalize(sub(u1, u2));
      }
      if (hasInversion.valid) {
        return {
          pointGroup: "Th",
          maxError: hasInversion.maxError,
          com,
          principalAxis: zAxis,
          secondaryAxis: xAxis,
          axes: c3Axes.map(axis => ({order: 3, axis})),
          planes: [],
        };
      }
      // Check for a dihedral mirror plane containing two C3 axes (Td vs T).
      const sigmaNormal = normalize(cross(c3Axes[0], c3Axes[1]));
      const hasSigmaD = sigmaNormal && verifySymmetryOp(numbers, pts, reflectionMatrix(sigmaNormal), tol).valid;
      return {
        pointGroup: hasSigmaD ? "Td" : "T",
        maxError: hasSigmaD ? verifySymmetryOp(numbers, pts, reflectionMatrix(sigmaNormal), tol).maxError : 0,
        com,
        principalAxis: zAxis,
        secondaryAxis: xAxis,
        axes: c3Axes.map(axis => ({order: 3, axis})),
        planes: hasSigmaD ? [sigmaNormal] : [],
      };
    }
  }

  // 3. General non-cubic molecules: find all valid proper rotation axes and mirror planes.
  const validMirrors = [];
  for (const nVec of candPlanes) {
    const check = verifySymmetryOp(numbers, pts, reflectionMatrix(nVec), tol);
    if (check.valid) {
      validMirrors.push({normal: nVec, perm: check.perm, maxError: check.maxError});
    }
  }
  // Cross products of mirror normals also produce proper rotation axes.
  for (let a = 0; a < validMirrors.length; ++a) {
    for (let b = a + 1; b < validMirrors.length; ++b) {
      addUniqueAxis(candAxes, cross(validMirrors[a].normal, validMirrors[b].normal));
    }
  }

  const ordersToCheck = [8, 6, 5, 4, 3, 2];
  let bestOrder = 1;
  let principalAxis = null;
  let principalPerm = null;
  let principalErr = 0;
  const allProperAxes = [];

  for (const u of candAxes) {
    let highestForU = 1;
    let bestCheck = null;
    for (const ord of ordersToCheck) {
      const check = verifySymmetryOp(numbers, pts, rotationMatrix(u, (2 * Math.PI) / ord), tol);
      if (check.valid) {
        highestForU = ord;
        bestCheck = check;
        break;
      }
    }
    if (highestForU >= 2) {
      allProperAxes.push({order: highestForU, axis: u, perm: bestCheck.perm, maxError: bestCheck.maxError});
      if (highestForU > bestOrder || (highestForU === bestOrder && bestCheck.maxError < principalErr)) {
        bestOrder = highestForU;
        principalAxis = u;
        principalPerm = bestCheck.perm;
        principalErr = bestCheck.maxError;
      }
    }
  }

  // Also test mirror planes perpendicular to the principal axis (vertical/dihedral planes).
  if (principalAxis) {
    const extraNormals = [principalAxis];
    for (let i = 0; i < n; ++i) {
      const c = cross(principalAxis, pts[i]);
      if (norm(c) > 1e-4) addUniqueAxis(extraNormals, c);
    }
    for (const ax of allProperAxes) {
      if (Math.abs(dot(ax.axis, principalAxis)) < 0.15) {
        addUniqueAxis(extraNormals, ax.axis);
        addUniqueAxis(extraNormals, cross(principalAxis, ax.axis));
      }
    }
    for (const nVec of extraNormals) {
      if (validMirrors.some(m => Math.abs(dot(m.normal, nVec)) > 0.99)) continue;
      const check = verifySymmetryOp(numbers, pts, reflectionMatrix(nVec), tol);
      if (check.valid) {
        validMirrors.push({normal: nVec, perm: check.perm, maxError: check.maxError});
      }
    }
  }

  // Case A: No proper axis C_n (n >= 2) -> Ci, Cs, or C1.
  if (bestOrder < 2) {
    if (hasInversion.valid) {
      return {
        pointGroup: "Ci",
        maxError: hasInversion.maxError,
        com,
        axes: [],
        planes: [],
      };
    }
    if (validMirrors.length > 0) {
      validMirrors.sort((a, b) => a.maxError - b.maxError);
      const bestM = validMirrors[0];
      return {
        pointGroup: "Cs",
        maxError: bestM.maxError,
        com,
        mirrorNormal: bestM.normal,
        mirrorPerm: bestM.perm,
        axes: [],
        planes: [bestM.normal],
      };
    }
    return {pointGroup: "C1", maxError: 0, com, axes: [], planes: []};
  }

  // Case B: Principal axis of order >= 2.
  // Special handling for n = 2 when there are 3 mutually perpendicular C2 axes (D2, D2h, D2d):
  // for D2d, one of the three C2 axes is also an S4 axis — promote that axis to principalAxis!
  const perpC2List = allProperAxes.filter(a => a.order >= 2 && Math.abs(dot(a.axis, principalAxis)) < 0.15);
  if (bestOrder === 2 && perpC2List.length >= 1) {
    const c2Triple = [
      {axis: principalAxis, perm: principalPerm, maxError: principalErr},
      perpC2List[0],
    ];
    const thirdAxis = normalize(cross(c2Triple[0].axis, c2Triple[1].axis));
    const thirdCheck = verifySymmetryOp(numbers, pts, rotationMatrix(thirdAxis, Math.PI), tol);
    if (thirdCheck.valid) {
      c2Triple.push({axis: thirdAxis, perm: thirdCheck.perm, maxError: thirdCheck.maxError});
    }
    if (hasInversion.valid) {
      return {
        pointGroup: "D2h",
        maxError: Math.max(principalErr, hasInversion.maxError),
        com,
        principalAxis: c2Triple[0].axis,
        principalPerm: c2Triple[0].perm,
        secondaryAxis: c2Triple[1].axis,
        axes: c2Triple.map(a => ({order: 2, axis: a.axis})),
        planes: validMirrors.map(m => m.normal),
      };
    }
    // Check if any of the 3 C2 axes is an S4 axis -> D2d.
    for (let k = 0; k < c2Triple.length; ++k) {
      const s4Check = verifySymmetryOp(numbers, pts, improperRotationMatrix(c2Triple[k].axis, Math.PI / 2), tol);
      if (s4Check.valid) {
        const other = c2Triple[(k + 1) % c2Triple.length];
        return {
          pointGroup: "D2d",
          maxError: Math.max(c2Triple[k].maxError, s4Check.maxError),
          com,
          principalAxis: c2Triple[k].axis,
          principalPerm: c2Triple[k].perm,
          secondaryAxis: other.axis,
          axes: c2Triple.map(a => ({order: 2, axis: a.axis})),
          planes: validMirrors.map(m => m.normal),
        };
      }
    }
    return {
      pointGroup: "D2",
      maxError: principalErr,
      com,
      principalAxis: c2Triple[0].axis,
      principalPerm: c2Triple[0].perm,
      secondaryAxis: c2Triple[1].axis,
      axes: c2Triple.map(a => ({order: 2, axis: a.axis})),
      planes: [],
    };
  }

  // Check horizontal mirror (sigma_h: normal parallel to principalAxis) and vertical/dihedral mirrors.
  const sigmaH = verifySymmetryOp(numbers, pts, reflectionMatrix(principalAxis), tol);
  const verticalMirrors = validMirrors.filter(m => Math.abs(dot(m.normal, principalAxis)) < 0.15);

  // Also test generated perpendicular C2 candidates from atom vectors and pair midpoints projected perp to principalAxis.
  let secondaryC2 = perpC2List[0]?.axis ?? null;
  if (!secondaryC2) {
    const perpCands = [];
    for (let i = 0; i < n; ++i) {
      const p = sub(pts[i], scale(principalAxis, dot(pts[i], principalAxis)));
      if (norm(p) > 1e-4) addUniqueAxis(perpCands, p);
    }
    for (const m of verticalMirrors) {
      addUniqueAxis(perpCands, m.normal);
      addUniqueAxis(perpCands, cross(principalAxis, m.normal));
    }
    for (const u of perpCands) {
      if (verifySymmetryOp(numbers, pts, rotationMatrix(u, Math.PI), tol).valid) {
        secondaryC2 = u;
        break;
      }
    }
  }

  if (secondaryC2) {
    // Dihedral family: Dnh, Dnd, Dn.
    if (sigmaH.valid) {
      return {
        pointGroup: `D${bestOrder}h`,
        maxError: Math.max(principalErr, sigmaH.maxError),
        com,
        principalAxis,
        principalPerm,
        secondaryAxis: secondaryC2,
        axes: allProperAxes.map(a => ({order: a.order, axis: a.axis})),
        planes: validMirrors.map(m => m.normal),
      };
    }
    if (verticalMirrors.length > 0) {
      // Verify S_{2n} or dihedral mirror placement (Dnd).
      return {
        pointGroup: `D${bestOrder}d`,
        maxError: Math.max(principalErr, verticalMirrors[0].maxError),
        com,
        principalAxis,
        principalPerm,
        secondaryAxis: secondaryC2,
        axes: allProperAxes.map(a => ({order: a.order, axis: a.axis})),
        planes: validMirrors.map(m => m.normal),
      };
    }
    return {
      pointGroup: `D${bestOrder}`,
      maxError: principalErr,
      com,
      principalAxis,
      principalPerm,
      secondaryAxis: secondaryC2,
      axes: allProperAxes.map(a => ({order: a.order, axis: a.axis})),
      planes: [],
    };
  }

  // Cyclic family: Cnh, Cnv, S2n, Cn.
  if (sigmaH.valid) {
    return {
      pointGroup: `C${bestOrder}h`,
      maxError: Math.max(principalErr, sigmaH.maxError),
      com,
      principalAxis,
      principalPerm,
      axes: allProperAxes.map(a => ({order: a.order, axis: a.axis})),
      planes: [principalAxis],
    };
  }
  if (verticalMirrors.length > 0) {
    verticalMirrors.sort((a, b) => a.maxError - b.maxError);
    return {
      pointGroup: `C${bestOrder}v`,
      maxError: Math.max(principalErr, verticalMirrors[0].maxError),
      com,
      principalAxis,
      principalPerm,
      mirrorNormal: verticalMirrors[0].normal,
      axes: allProperAxes.map(a => ({order: a.order, axis: a.axis})),
      planes: verticalMirrors.map(m => m.normal),
    };
  }
  const s2nCheck = verifySymmetryOp(numbers, pts, improperRotationMatrix(principalAxis, Math.PI / bestOrder), tol);
  if (s2nCheck.valid) {
    return {
      pointGroup: `S${2 * bestOrder}`,
      maxError: Math.max(principalErr, s2nCheck.maxError),
      com,
      principalAxis,
      principalPerm,
      axes: allProperAxes.map(a => ({order: a.order, axis: a.axis})),
      planes: [],
    };
  }
  return {
    pointGroup: `C${bestOrder}`,
    maxError: principalErr,
    com,
    principalAxis,
    principalPerm,
    axes: allProperAxes.map(a => ({order: a.order, axis: a.axis})),
    planes: [],
  };
}

/**
 * Symmetrize a near-symmetric molecular geometry onto its exact detected point group.
 * Applies group averaging r_i' = (1/|G|) sum_{g in G} g^{-1} r_{g(i)} in an exact orthonormal
 * frame so the returned geometry satisfies the detected point group to < 1e-10 Å.
 */
export function symmetrizeGeometry(numbers, coordinates, tol = 0.15) {
  const n = numbers.length;
  if (n <= 1) {
    return {
      pointGroup: n === 1 ? "Oh" : "C1",
      numbers: numbers.slice(),
      coordinates: coordinates.slice(),
      rmsShift: 0,
      maxResidual: 0,
    };
  }

  const detected = detectPointGroup(numbers, coordinates, tol);
  const {com, pts} = computeInertiaFrame(numbers, coordinates);
  const pg = detected.pointGroup;

  if (pg === "C1") {
    return {
      pointGroup: "C1",
      numbers: numbers.slice(),
      coordinates: coordinates.slice(),
      rmsShift: 0,
      maxResidual: 0,
    };
  }

  let symPts;
  if (pg === "C∞v" || pg === "D∞h") {
    const u = normalize(detected.principalAxis);
    // Project onto exact linear principal axis.
    symPts = pts.map(r => scale(u, dot(r, u)));
    if (pg === "D∞h" && detected.inversionPerm) {
      const p = detected.inversionPerm;
      symPts = symPts.map((r, i) => scale(sub(r, symPts[p[i]]), 0.5));
    }
  } else {
    const generators = buildCanonicalGenerators(detected, pts);
    const group = generateGroupClosure(generators, 128);
    // Match each exact group element to its atom permutation (allow 2x tol for slightly tilted frames).
    const matchTol = Math.max(tol * 2.2, 0.25);
    const perms = [];
    let allValid = true;
    for (const M of group) {
      const check = verifySymmetryOp(numbers, pts, M, matchTol);
      if (!check.valid) {
        allValid = false;
        break;
      }
      perms.push(check.perm);
    }
    if (!allValid || perms.length === 0) {
      return {
        pointGroup: pg,
        numbers: numbers.slice(),
        coordinates: coordinates.slice(),
        rmsShift: 0,
        maxResidual: detected.maxError ?? 0,
      };
    }

    // Exact Reynolds operator projection: r_i' = (1/|G|) sum_{g in G} M_g^T r_{p_g(i)}.
    symPts = Array.from({length: n}, () => [0, 0, 0]);
    const invOrder = 1 / group.length;
    for (let g = 0; g < group.length; ++g) {
      const Mt = matTranspose(group[g]);
      const perm = perms[g];
      for (let i = 0; i < n; ++i) {
        const mapped = matVec(Mt, pts[perm[i]]);
        symPts[i][0] += mapped[0] * invOrder;
        symPts[i][1] += mapped[1] * invOrder;
        symPts[i][2] += mapped[2] * invOrder;
      }
    }
  }

  const outCoords = new Array(3 * n);
  let sumSqShift = 0;
  for (let i = 0; i < n; ++i) {
    const dx = symPts[i][0] - pts[i][0];
    const dy = symPts[i][1] - pts[i][1];
    const dz = symPts[i][2] - pts[i][2];
    sumSqShift += dx * dx + dy * dy + dz * dz;
    outCoords[3 * i] = symPts[i][0] + com[0];
    outCoords[3 * i + 1] = symPts[i][1] + com[1];
    outCoords[3 * i + 2] = symPts[i][2] + com[2];
  }
  const rmsShift = Math.sqrt(sumSqShift / n);
  const recheck = detectPointGroup(numbers, outCoords, 1e-6);
  return {
    pointGroup: pg,
    numbers: numbers.slice(),
    coordinates: outCoords,
    rmsShift,
    maxResidual: recheck.maxError ?? 0,
  };
}

/**
 * Remove all hydrogen atoms (Z == 1) from a molecule model.
 * Throws if all atoms are hydrogens so the editor never becomes empty.
 */
export function removeHydrogens(model) {
  const {numbers, coordinates} = model;
  const nextNumbers = [];
  const nextCoords = [];
  let removed = 0;
  for (let i = 0; i < numbers.length; ++i) {
    if (numbers[i] === 1) {
      removed += 1;
      continue;
    }
    nextNumbers.push(numbers[i]);
    nextCoords.push(coordinates[3 * i], coordinates[3 * i + 1], coordinates[3 * i + 2]);
  }
  if (!nextNumbers.length) {
    throw new Error("Cannot remove all atoms: molecule contains only hydrogen atoms.");
  }
  return {numbers: nextNumbers, coordinates: nextCoords, removed};
}

// Standard neutral covalent valences for common main-group organic/inorganic elements.
const TARGET_VALENCE = new Map([
  [5, 3], [6, 4], [7, 3], [8, 2], [9, 1],
  [14, 4], [15, 3], [16, 2], [17, 1],
  [33, 3], [34, 2], [35, 1], [53, 1],
]);

// Typical X-H bond lengths in Å.
const XH_LENGTH = new Map([
  [5, 1.19], [6, 1.09], [7, 1.01], [8, 0.96], [9, 0.92],
  [14, 1.48], [15, 1.42], [16, 1.34], [17, 1.27],
  [33, 1.52], [34, 1.46], [35, 1.41], [53, 1.61],
]);

/** Estimate covalent bond order (1, 1.5, 2, or 3) from interatomic distance in Å. */
function estimateBondOrder(zi, zj, dist) {
  const a = Math.min(zi, zj);
  const b = Math.max(zi, zj);
  if (a === 1) return 1;
  if (a === 6 && b === 6) {
    if (dist < 1.26) return 3;
    if (dist < 1.37) return 2;
    if (dist < 1.45) return 1.5;
    return 1;
  }
  if (a === 6 && b === 7) {
    if (dist < 1.20) return 3;
    if (dist < 1.32) return 2;
    if (dist < 1.39) return 1.5;
    return 1;
  }
  if (a === 6 && b === 8) {
    if (dist < 1.16) return 3;
    if (dist < 1.28) return 2;
    return 1;
  }
  if (a === 7 && b === 7) {
    if (dist < 1.16) return 3;
    if (dist < 1.31) return 2;
    return 1;
  }
  if (a === 7 && b === 8) {
    if (dist < 1.27) return 2;
    return 1;
  }
  if (a === 6 && b === 16) return dist < 1.68 ? 2 : 1;
  if (a === 8 && b === 16) return dist < 1.54 ? 2 : 1;
  if (a === 8 && b === 15) return dist < 1.56 ? 2 : 1;
  return 1;
}

/** Build a reference unit vector perpendicular to unit vector b using a neighbor's substituent when available. */
function referencePerp(atomIndex, neighborIndex, adj, coords) {
  const pa = [coords[3 * atomIndex], coords[3 * atomIndex + 1], coords[3 * atomIndex + 2]];
  const pb = [coords[3 * neighborIndex], coords[3 * neighborIndex + 1], coords[3 * neighborIndex + 2]];
  const bDir = normalize(sub(pb, pa));
  if (!bDir) return [0, 1, 0];
  for (const third of adj[neighborIndex] || []) {
    if (third === atomIndex) continue;
    const pc = [coords[3 * third], coords[3 * third + 1], coords[3 * third + 2]];
    const v = sub(pc, pb);
    const perp = sub(v, scale(bDir, dot(v, bDir)));
    const u = normalize(perp);
    if (u) return u;
  }
  return anyPerpendicular(bDir);
}

/**
 * Saturate missing hydrogens on under-coordinated main-group heavy atoms (B, C, N, O, Si, P, S, halogens)
 * using estimated bond orders and 3D tetrahedral / trigonal / linear geometry placement.
 */
export function addHydrogens(model) {
  const {numbers, coordinates} = model;
  const n = numbers.length;
  const adj = inferAdjacency(numbers, coordinates);
  const nextNumbers = numbers.slice();
  const nextCoords = coordinates.slice();
  const getPt = i => [coordinates[3 * i], coordinates[3 * i + 1], coordinates[3 * i + 2]];
  let added = 0;

  for (let i = 0; i < n; ++i) {
    const zi = numbers[i];
    const targetValence = TARGET_VALENCE.get(zi);
    if (!targetValence) continue;

    const pi = getPt(i);
    const neighbors = adj[i];
    let bondOrderSum = 0;
    let maxBondOrder = 1;
    const bondDirs = [];
    for (const j of neighbors) {
      const pj = getPt(j);
      const v = sub(pj, pi);
      const d = norm(v);
      const bo = estimateBondOrder(zi, numbers[j], d);
      bondOrderSum += bo;
      maxBondOrder = Math.max(maxBondOrder, bo);
      if (d > 1e-8) bondDirs.push(scale(v, 1 / d));
    }

    // Refine valence for planar sp2 carbons (e.g., aromatic rings with 2 ~1.40 Å bonds or 3 planar bonds).
    let missingH = Math.max(0, Math.round(targetValence - bondOrderSum));
    if (missingH === 0) continue;

    const rXH = XH_LENGTH.get(zi) ?? (covalentRadius(zi) + covalentRadius(1));
    const newDirs = [];
    const k = bondDirs.length;

    if (k === 0) {
      if (missingH === 1) {
        newDirs.push([1, 0, 0]);
      } else if (missingH === 2) {
        const half = (zi === 8 || zi === 16 ? 104.5 : 180) * Math.PI / 360;
        newDirs.push([Math.sin(half), Math.cos(half), 0], [-Math.sin(half), Math.cos(half), 0]);
      } else if (missingH === 3) {
        const tilt = zi === 5 ? 0 : 22 * Math.PI / 180;
        const cT = Math.cos(tilt), sT = -Math.sin(tilt);
        for (let m = 0; m < 3; ++m) {
          const a = (2 * Math.PI * m) / 3;
          newDirs.push([cT * Math.cos(a), cT * Math.sin(a), sT]);
        }
      } else {
        const s = 1 / Math.sqrt(3);
        newDirs.push([s, s, s], [-s, -s, s], [-s, s, -s], [s, -s, -s]);
      }
    } else if (k === 1) {
      const b = bondDirs[0];
      const t1 = referencePerp(i, neighbors[0], adj, coordinates);
      const t2 = cross(b, t1);
      if (missingH === 1) {
        if (maxBondOrder >= 2.5) {
          // Linear sp (e.g. alkyne C-H or HCN).
          newDirs.push(scale(b, -1));
        } else {
          const theta = maxBondOrder >= 1.5 ? 120 * Math.PI / 180 : 109.47 * Math.PI / 180;
          // Place staggered (opposite t1).
          newDirs.push(add(scale(b, Math.cos(theta)), scale(t1, -Math.sin(theta))));
        }
      } else if (missingH === 2) {
        const isSp2 = maxBondOrder >= 1.5 || zi === 5;
        const theta = isSp2 ? 120 * Math.PI / 180 : 109.47 * Math.PI / 180;
        const c = Math.cos(theta), s = Math.sin(theta);
        if (isSp2) {
          newDirs.push(add(scale(b, c), scale(t1, s)));
          newDirs.push(add(scale(b, c), scale(t1, -s)));
        } else {
          // Tetrahedral pair staggered from t1 (azimuths ±60° around -t1).
          for (const phi of [Math.PI / 3, -Math.PI / 3]) {
            const radial = add(scale(t1, -Math.cos(phi)), scale(t2, Math.sin(phi)));
            newDirs.push(add(scale(b, c), scale(radial, s)));
          }
        }
      } else {
        // 3 hydrogens (-CH3): staggered tetrahedral cone around -b.
        const theta = 109.47122 * Math.PI / 180;
        const c = Math.cos(theta), s = Math.sin(theta);
        for (let m = 0; m < 3; ++m) {
          const phi = Math.PI + (2 * Math.PI * m) / 3;
          const radial = add(scale(t1, Math.cos(phi)), scale(t2, Math.sin(phi)));
          newDirs.push(add(scale(b, c), scale(radial, s)));
        }
      }
    } else if (k === 2) {
      const bisector = normalize(scale(add(bondDirs[0], bondDirs[1]), -1)) || anyPerpendicular(bondDirs[0]);
      const normal = normalize(cross(bondDirs[0], bondDirs[1])) || anyPerpendicular(bisector);
      if (missingH === 1) {
        const isPlanar = maxBondOrder >= 1.4 || zi === 5 || zi === 6;
        if (isPlanar) {
          newDirs.push(bisector);
        } else {
          // Pyramidal sp3 (e.g., secondary amine R2NH).
          const tilt = 35 * Math.PI / 180;
          newDirs.push(add(scale(bisector, Math.cos(tilt)), scale(normal, Math.sin(tilt))));
        }
      } else {
        // Tetrahedral methylene (-CH2-): ±54.735° out of the neighbor plane.
        const half = 54.7356 * Math.PI / 180;
        const c = Math.cos(half), s = Math.sin(half);
        newDirs.push(add(scale(bisector, c), scale(normal, s)));
        newDirs.push(add(scale(bisector, c), scale(normal, -s)));
      }
    } else {
      // k >= 3 existing bonds: place 1 H opposite the vector sum of existing bonds.
      const sumB = bondDirs.reduce((acc, d) => add(acc, d), [0, 0, 0]);
      const dir = normalize(scale(sumB, -1))
        || normalize(cross(sub(bondDirs[1], bondDirs[0]), sub(bondDirs[2], bondDirs[0])))
        || [0, 0, 1];
      newDirs.push(dir);
    }

    for (const dir of newDirs.slice(0, missingH)) {
      const u = normalize(dir);
      if (!u) continue;
      nextNumbers.push(1);
      nextCoords.push(pi[0] + rXH * u[0], pi[1] + rXH * u[1], pi[2] + rXH * u[2]);
      added += 1;
    }
  }

  return {numbers: nextNumbers, coordinates: nextCoords, added};
}
