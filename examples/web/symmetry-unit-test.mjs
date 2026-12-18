import assert from "node:assert/strict";
import {
  addHydrogens,
  detectPointGroup,
  removeHydrogens,
  rotationalSymmetryNumber,
  symmetrizeGeometry,
} from "./symmetry.mjs";

/** Apply an arbitrary rigid rotation + translation to test orientation/translation invariance. */
function rigidTransform(coords, rx, ry, rz, shift = [1.3, -2.1, 0.7]) {
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);
  const out = [];
  for (let i = 0; i < coords.length; i += 3) {
    let [x, y, z] = [coords[i], coords[i + 1], coords[i + 2]];
    // Rotate X, then Y, then Z.
    [y, z] = [cx * y - sx * z, sx * y + cx * z];
    [x, z] = [cy * x + sy * z, -sy * x + cy * z];
    [x, y] = [cz * x - sz * y, sz * x + cz * y];
    out.push(x + shift[0], y + shift[1], z + shift[2]);
  }
  return out;
}

/** Deterministic small Cartesian perturbation for symmetrization testing. */
function perturb(coords, amp = 0.035) {
  return coords.map((v, i) => v + amp * Math.sin(i * 1.7320508 + 0.5));
}

// 1. Classic point group benchmarks (both canonical and arbitrarily rotated + shifted).
const benchmarks = [
  {
    name: "H2O",
    expected: "C2v",
    numbers: [8, 1, 1],
    coords: [0, 0.1173, 0, -0.7572, -0.4692, 0, 0.7572, -0.4692, 0],
  },
  {
    name: "NH3",
    expected: "C3v",
    numbers: [7, 1, 1, 1],
    coords: [
      0, 0, 0.116,
      0.94, 0, -0.27,
      -0.47, 0.8140638795573723, -0.27,
      -0.47, -0.8140638795573723, -0.27,
    ],
  },
  {
    name: "CH4",
    expected: "Td",
    numbers: [6, 1, 1, 1, 1],
    coords: [
      0, 0, 0,
      0.629, 0.629, 0.629,
      -0.629, -0.629, 0.629,
      -0.629, 0.629, -0.629,
      0.629, -0.629, -0.629,
    ],
  },
  {
    name: "C6H6",
    expected: "D6h",
    numbers: [6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1],
    coords: [
      ...[0, 1, 2, 3, 4, 5].flatMap(k => [1.397 * Math.cos(k * Math.PI / 3), 1.397 * Math.sin(k * Math.PI / 3), 0]),
      ...[0, 1, 2, 3, 4, 5].flatMap(k => [2.479 * Math.cos(k * Math.PI / 3), 2.479 * Math.sin(k * Math.PI / 3), 0]),
    ],
  },
  {
    name: "CO2",
    expected: "D∞h",
    numbers: [6, 8, 8],
    coords: [0, 0, 0, 0, 0, 1.16, 0, 0, -1.16],
  },
  {
    name: "HCl",
    expected: "C∞v",
    numbers: [1, 17],
    coords: [0, 0, 0, 0, 0, 1.275],
  },
  {
    name: "C2H6 staggered",
    expected: "D3d",
    numbers: [6, 6, 1, 1, 1, 1, 1, 1],
    coords: [
      0, 0, 0.77,
      0, 0, -0.77,
      ...[0, 1, 2].flatMap(k => [1.02 * Math.cos((2 * Math.PI * k) / 3), 1.02 * Math.sin((2 * Math.PI * k) / 3), 1.16]),
      ...[0, 1, 2].flatMap(k => [1.02 * Math.cos((2 * Math.PI * k) / 3 + Math.PI / 3), 1.02 * Math.sin((2 * Math.PI * k) / 3 + Math.PI / 3), -1.16]),
    ],
  },
  {
    name: "SF6",
    expected: "Oh",
    numbers: [16, 9, 9, 9, 9, 9, 9],
    coords: [
      0, 0, 0,
      1.56, 0, 0, -1.56, 0, 0,
      0, 1.56, 0, 0, -1.56, 0,
      0, 0, 1.56, 0, 0, -1.56,
    ],
  },
  {
    name: "BF3",
    expected: "D3h",
    numbers: [5, 9, 9, 9],
    coords: [
      0, 0, 0,
      ...[0, 1, 2].flatMap(k => [1.31 * Math.cos((2 * Math.PI * k) / 3), 1.31 * Math.sin((2 * Math.PI * k) / 3), 0]),
    ],
  },
  {
    name: "XeF4",
    expected: "D4h",
    numbers: [54, 9, 9, 9, 9],
    coords: [0, 0, 0, 1.95, 0, 0, -1.95, 0, 0, 0, 1.95, 0, 0, -1.95, 0],
  },
  {
    name: "C2H4",
    expected: "D2h",
    numbers: [6, 6, 1, 1, 1, 1],
    coords: [
      0, 0, 0.67, 0, 0, -0.67,
      0, 0.92, 1.24, 0, -0.92, 1.24,
      0, 0.92, -1.24, 0, -0.92, -1.24,
    ],
  },
  {
    name: "Allene",
    expected: "D2d",
    numbers: [6, 6, 6, 1, 1, 1, 1],
    coords: [
      0, 0, 0, 0, 0, 1.31, 0, 0, -1.31,
      0.92, 0, 1.87, -0.92, 0, 1.87,
      0, 0.92, -1.87, 0, -0.92, -1.87,
    ],
  },
  {
    name: "trans-C2H2Cl2",
    expected: "C2h",
    numbers: [6, 6, 17, 17, 1, 1],
    coords: [
      0, 0.67, 0, 0, -0.67, 0,
      1.5, 1.35, 0, -1.5, -1.35, 0,
      -0.93, 1.24, 0, 0.93, -1.24, 0,
    ],
  },
  {
    name: "H2O2 skew",
    expected: "C2",
    numbers: [8, 8, 1, 1],
    coords: [
      0, 0.73, 0, 0, -0.73, 0,
      0.85, 0.96, 0.42, -0.85, -0.96, 0.42,
    ],
  },
  {
    name: "B12 icosahedron",
    expected: "Ih",
    numbers: Array(12).fill(5),
    coords: (() => {
      const phi = (1 + Math.sqrt(5)) / 2;
      const verts = [
        [0, 1, phi], [0, -1, phi], [0, 1, -phi], [0, -1, -phi],
        [1, phi, 0], [-1, phi, 0], [1, -phi, 0], [-1, -phi, 0],
        [phi, 0, 1], [-phi, 0, 1], [phi, 0, -1], [-phi, 0, -1],
      ];
      return verts.flatMap(v => v.map(x => x * 0.9));
    })(),
  },
  {
    name: "HFCO planar",
    expected: "Cs",
    numbers: [6, 8, 9, 1],
    coords: [0, 0, 0, 1.2, 0, 0, -0.65, 1.15, 0, -0.55, -0.95, 0],
  },
  {
    name: "meso-CHClBr-CHClBr staggered",
    expected: "Ci",
    numbers: [6, 6, 17, 17, 35, 35, 1, 1],
    coords: [
      0, 0, 0.77, 0, 0, -0.77,
      1.4, 0.2, 1.3, -1.4, -0.2, -1.3,
      -0.5, 1.6, 1.2, 0.5, -1.6, -1.2,
      -0.6, -0.8, 1.1, 0.6, 0.8, -1.1,
    ],
  },
  {
    name: "CHBrClF chiral",
    expected: "C1",
    numbers: [6, 1, 9, 17, 35],
    coords: [
      0, 0, 0,
      0.63, 0.63, 0.63,
      -0.78, -0.78, 0.78,
      -1.02, 1.02, -1.02,
      1.12, -1.12, -1.12,
    ],
  },
  {
    name: "BrF5 square pyramidal",
    expected: "C4v",
    numbers: [35, 9, 9, 9, 9, 9],
    coords: [
      0, 0, 0,
      0, 0, 1.69,
      1.77, 0, -0.15, -1.77, 0, -0.15,
      0, 1.77, -0.15, 0, -1.77, -0.15,
    ],
  },
  {
    name: "B(OH)3 planar pinwheel",
    expected: "C3h",
    numbers: [5, 8, 8, 8, 1, 1, 1],
    coords: [
      0, 0, 0,
      ...[0, 1, 2].flatMap(k => [1.36 * Math.cos((2 * Math.PI * k) / 3), 1.36 * Math.sin((2 * Math.PI * k) / 3), 0]),
      ...[0, 1, 2].flatMap(k => {
        const a = (2 * Math.PI * k) / 3;
        return [1.36 * Math.cos(a) + 0.96 * Math.cos(a + 1.2), 1.36 * Math.sin(a) + 0.96 * Math.sin(a + 1.2), 0];
      }),
    ],
  },
  {
    name: "Twisted ethylene (D2)",
    expected: "D2",
    numbers: [6, 6, 1, 1, 1, 1],
    coords: [
      0, 0, 0.67, 0, 0, -0.67,
      0.92, 0, 1.24, -0.92, 0, 1.24,
      0.92 * Math.cos(0.5), 0.92 * Math.sin(0.5), -1.24,
      -0.92 * Math.cos(0.5), -0.92 * Math.sin(0.5), -1.24,
    ],
  },
  {
    name: "Twisted ethane (D3)",
    expected: "D3",
    numbers: [6, 6, 1, 1, 1, 1, 1, 1],
    coords: [
      0, 0, 0.77, 0, 0, -0.77,
      ...[0, 1, 2].flatMap(k => [1.02 * Math.cos((2 * Math.PI * k) / 3), 1.02 * Math.sin((2 * Math.PI * k) / 3), 1.16]),
      ...[0, 1, 2].flatMap(k => [1.02 * Math.cos((2 * Math.PI * k) / 3 + 0.45), 1.02 * Math.sin((2 * Math.PI * k) / 3 + 0.45), -1.16]),
    ],
  },
  ...[3, 4, 5, 6].map(n => ({
    name: `Chiral C${n} propeller`,
    expected: `C${n}`,
    numbers: [6, ...Array(n).fill(8), ...Array(n).fill(1)],
    coords: [
      0, 0, 0.2,
      ...Array.from({length: n}, (_, k) => {
        const a = (2 * Math.PI * k) / n;
        return [1.5 * Math.cos(a), 1.5 * Math.sin(a), -0.2];
      }).flat(),
      ...Array.from({length: n}, (_, k) => {
        const a = (2 * Math.PI * k) / n + 0.35;
        return [2.2 * Math.cos(a), 2.2 * Math.sin(a), -0.65];
      }).flat(),
    ],
  })),
];

for (const tc of benchmarks) {
  const det = detectPointGroup(tc.numbers, tc.coords, 0.08);
  assert.equal(det.pointGroup, tc.expected, `${tc.name} canonical: expected ${tc.expected}, got ${det.pointGroup}`);
  const rotated = rigidTransform(tc.coords, 0.73, -1.12, 0.49);
  const detRot = detectPointGroup(tc.numbers, rotated, 0.08);
  assert.equal(detRot.pointGroup, tc.expected, `${tc.name} rotated: expected ${tc.expected}, got ${detRot.pointGroup}`);
}

// 2. Symmetrization snaps perturbed near-symmetric geometries to exact symmetry (< 1e-10 Å).
for (const name of ["H2O", "NH3", "CH4", "C6H6", "CO2", "HCl", "C2H6 staggered", "SF6", "Allene", "HFCO planar"]) {
  const tc = benchmarks.find(b => b.name === name);
  const noisy = perturb(rigidTransform(tc.coords, 0.41, 0.82, -0.57), 0.03);
  const sym = symmetrizeGeometry(tc.numbers, noisy, 0.15);
  assert.equal(sym.pointGroup, tc.expected, `symmetrize ${name}: expected ${tc.expected}, got ${sym.pointGroup}`);
  assert.ok(sym.maxResidual < 1e-10, `symmetrize ${name}: residual ${sym.maxResidual} must be < 1e-10 Å`);
  const strict = detectPointGroup(sym.numbers, sym.coordinates, 1e-9);
  assert.equal(strict.pointGroup, tc.expected, `strict re-detect ${name}: expected ${tc.expected}, got ${strict.pointGroup}`);
}

// 3. Quick Add H / Remove H tests.
{
  // Strip H from benzene -> 6 C, then add H back -> 6 C + 6 H = 12 atoms (D6h aromatic!).
  const benzene = benchmarks.find(b => b.name === "C6H6");
  const stripped = removeHydrogens({numbers: benzene.numbers, coordinates: benzene.coords});
  assert.equal(stripped.removed, 6);
  assert.equal(stripped.numbers.length, 6);
  assert.ok(stripped.numbers.every(z => z === 6));

  const restored = addHydrogens(stripped);
  assert.equal(restored.added, 6, `benzene C6 should get 6 H, got ${restored.added}`);
  assert.equal(restored.numbers.length, 12);
  assert.equal(detectPointGroup(restored.numbers, restored.coordinates, 0.08).pointGroup, "D6h");

  // Single C atom -> CH4 (Td).
  const methane = addHydrogens({numbers: [6], coordinates: [0, 0, 0]});
  assert.equal(methane.added, 4);
  assert.equal(detectPointGroup(methane.numbers, methane.coordinates, 0.05).pointGroup, "Td");

  // Ethanol heavy skeleton C-C-O -> C2H6O (6 H added).
  const ethanolSkel = {
    numbers: [6, 6, 8],
    coordinates: [-0.421, -0.256, 0, 1.076, -0.025, 0, -1.084, 0.996, 0],
  };
  const ethanolFull = addHydrogens(ethanolSkel);
  assert.equal(ethanolFull.added, 6, `ethanol C-C-O should get 6 H, got ${ethanolFull.added}`);
  assert.equal(ethanolFull.numbers.length, 9);

  // Guard: cannot strip H from H2.
  assert.throws(() => removeHydrogens({numbers: [1, 1], coordinates: [0, 0, 0, 0, 0, 0.74]}));
}

// 4. Rotational symmetry number mapping (pointGroup -> sigma) & detectPointGroup().symmetryNumber.
{
  const labelCases = [
    ["C1", 1], ["Cs", 1], ["Ci", 1],
    ["C∞v", 1], ["Cinfv", 1], ["C_inf_v", 1],
    ["D∞h", 2], ["Dinfh", 2], ["D_inf_h", 2],
    ["C2", 2], ["C2v", 2], ["C2h", 2],
    ["C3", 3], ["C3v", 3], ["C3h", 3],
    ["C4v", 4], ["C6h", 6],
    ["D2", 4], ["D2h", 4], ["D2d", 4],
    ["D3", 6], ["D3h", 6], ["D3d", 6],
    ["D4h", 8], ["D6h", 12],
    ["S2", 1], ["S4", 2], ["S6", 3], ["S8", 4],
    ["T", 12], ["Td", 12], ["Th", 12],
    ["O", 24], ["Oh", 24],
    ["I", 60], ["Ih", 60],
    ["", 1], ["unknown", 1], [null, 1],
  ];
  for (const [label, expectedSigma] of labelCases) {
    assert.equal(
      rotationalSymmetryNumber(label),
      expectedSigma,
      `rotationalSymmetryNumber(${JSON.stringify(label)}) expected ${expectedSigma}`,
    );
  }

  // Verify detectPointGroup attaches exact symmetryNumber on every benchmark molecule.
  for (const tc of benchmarks) {
    const det = detectPointGroup(tc.numbers, tc.coords, 0.08);
    assert.equal(
      det.symmetryNumber,
      rotationalSymmetryNumber(tc.expected),
      `${tc.name} (${tc.expected}): expected symmetryNumber=${rotationalSymmetryNumber(tc.expected)}, got ${det.symmetryNumber}`,
    );
  }

  // Explicit S4 molecule check: S4 maps (r cos a, r sin a, +z) -> (r cos(a + pi/2), r sin(a + pi/2), -z).
  // Adding an asymmetric chiral tilt (+0.4 rad on all 4 orbits) destroys all mirrors and perp C2 axes,
  // leaving pure S4 = {E, S4, C2, S4^3} whose proper rotational subgroup is C2 (sigma = 2).
  const s4Numbers = [6, 9, 9, 9, 9, 1, 1, 1, 1];
  const s4Coords = [
    0, 0, 0,
    1.5, 0, 0.7, -1.5, 0, 0.7,
    0, 1.5, -0.7, 0, -1.5, -0.7,
    2.1 * Math.cos(0.4), 2.1 * Math.sin(0.4), 1.2,
    2.1 * Math.cos(Math.PI + 0.4), 2.1 * Math.sin(Math.PI + 0.4), 1.2,
    2.1 * Math.cos(Math.PI / 2 + 0.4), 2.1 * Math.sin(Math.PI / 2 + 0.4), -1.2,
    2.1 * Math.cos((3 * Math.PI) / 2 + 0.4), 2.1 * Math.sin((3 * Math.PI) / 2 + 0.4), -1.2,
  ];
  const s4Det = detectPointGroup(s4Numbers, s4Coords, 0.08);
  assert.equal(s4Det.pointGroup, "S4", `expected S4, got ${s4Det.pointGroup}`);
  assert.equal(s4Det.symmetryNumber, 2, "S4 proper rotational subgroup is C2 (sigma=2)");

  // C60 fullerene (Ih, sigma=60) via truncated icosahedron vertices.
  const phi = (1 + Math.sqrt(5)) / 2;
  const c60Verts = [];
  const evenPerms = [[0, 1, 2], [1, 2, 0], [2, 0, 1]];
  const pushSigns = (v, mask) => {
    for (const s0 of (mask[0] ? [-1, 1] : [1])) {
      for (const s1 of (mask[1] ? [-1, 1] : [1])) {
        for (const s2 of (mask[2] ? [-1, 1] : [1])) {
          const base = [s0 * v[0], s1 * v[1], s2 * v[2]];
          for (const p of evenPerms) {
            c60Verts.push([base[p[0]] * 0.71, base[p[1]] * 0.71, base[p[2]] * 0.71]);
          }
        }
      }
    }
  };
  pushSigns([0, 1, 3 * phi], [0, 1, 1]);
  pushSigns([2, 1 + 2 * phi, phi], [1, 1, 1]);
  pushSigns([1, 2 + phi, 2 * phi], [1, 1, 1]);
  assert.equal(c60Verts.length, 60);
  const c60Det = detectPointGroup(Array(60).fill(6), c60Verts.flat(), 0.08);
  assert.equal(c60Det.pointGroup, "Ih");
  assert.equal(c60Det.symmetryNumber, 60);
}

console.log(`symmetry-unit-test: all ${benchmarks.length} point groups, rotational symmetry numbers, symmetrization (<1e-10 Å), and add/remove H tests passed`);
