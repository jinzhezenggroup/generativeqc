import assert from "node:assert/strict";
import {
  KCAL_PER_EH,
  analyzeEspSurface,
  computeDosCurves,
  computeMoComposition,
  renderDosSvg,
} from "./wavefunction-analysis.mjs";

function assertClose(actual, expected, tol = 1e-9, label = "") {
  assert.ok(
    Number.isFinite(actual) && Math.abs(actual - expected) <= tol * Math.max(1, Math.abs(expected)),
    `${label}: expected ${expected}, got ${actual}`,
  );
}

// 1. ESP surface Politzer statistics & local extrema on a closed subdivided octahedron
//    with an exact antisymmetric dipole field V(x,y,z) = 0.05 * z (a.u.).
{
  // Build a regular octahedron of radius R = 2.0 Å, subdivided once (32 triangles, 18 vertices).
  const R = 2.0;
  const verts = [
    [0, 0, R], [0, 0, -R], [R, 0, 0], [-R, 0, 0], [0, R, 0], [0, -R, 0],
  ];
  const baseTris = [
    [0, 2, 4], [0, 4, 3], [0, 3, 5], [0, 5, 2],
    [1, 4, 2], [1, 3, 4], [1, 5, 3], [1, 2, 5],
  ];
  const midCache = new Map();
  const midpoint = (a, b) => {
    const key = a < b ? `${a}_${b}` : `${b}_${a}`;
    if (midCache.has(key)) return midCache.get(key);
    const pa = verts[a], pb = verts[b];
    const mx = 0.5 * (pa[0] + pb[0]), my = 0.5 * (pa[1] + pb[1]), mz = 0.5 * (pa[2] + pb[2]);
    const len = Math.hypot(mx, my, mz);
    const id = verts.length;
    verts.push([mx * R / len, my * R / len, mz * R / len]);
    midCache.set(key, id);
    return id;
  };
  const tris = [];
  for (const [a, b, c] of baseTris) {
    const ab = midpoint(a, b), bc = midpoint(b, c), ca = midpoint(c, a);
    tris.push([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]);
  }

  const uniquePositions = new Float64Array(verts.length * 3);
  const uniqueValues = new Float64Array(verts.length);
  for (let i = 0; i < verts.length; ++i) {
    uniquePositions[3 * i] = verts[i][0];
    uniquePositions[3 * i + 1] = verts[i][1];
    uniquePositions[3 * i + 2] = verts[i][2];
    uniqueValues[i] = 0.05 * (verts[i][2] / R); // +0.05 at north pole, -0.05 at south pole
  }
  const positions = new Float32Array(tris.length * 9);
  const indexOf = new Uint32Array(tris.length * 3);
  for (let t = 0; t < tris.length; ++t) {
    for (let k = 0; k < 3; ++k) {
      const uid = tris[t][k];
      indexOf[3 * t + k] = uid;
      positions[9 * t + 3 * k] = verts[uid][0];
      positions[9 * t + 3 * k + 1] = verts[uid][1];
      positions[9 * t + 3 * k + 2] = verts[uid][2];
    }
  }

  const esp = analyzeEspSurface({positions, uniquePositions, indexOf, uniqueValues}, {mergeRadiusAng: 0.25});
  assert.ok(esp, "ESP surface analysis should succeed");
  // Sphere of radius 2 Å has surface area 4*pi*4 = 50.27 Å²; 32-tri icosphere approximates ~45 Å².
  assert.ok(esp.stats.totalAreaAng2 > 40 && esp.stats.totalAreaAng2 < 51, `area=${esp.stats.totalAreaAng2}`);
  assertClose(esp.stats.positiveAreaAng2, esp.stats.negativeAreaAng2, 1e-6, "symmetric +/- surface areas");
  assertClose(esp.stats.minAu, -0.05, 1e-12, "global min");
  assertClose(esp.stats.maxAu, 0.05, 1e-12, "global max");
  assertClose(esp.stats.maxKcal, 0.05 * KCAL_PER_EH, 1e-9, "kcal/mol conversion");
  assertClose(esp.stats.meanAllAu, 0, 1e-6, "antisymmetric mean = 0");
  assertClose(esp.stats.meanPosAu, -esp.stats.meanNegAu, 1e-6, "antisymmetric +/- means");
  // Perfectly balanced symmetric positive/negative variance yields exact Politzer nu = 0.25!
  assertClose(esp.stats.nu, 0.25, 1e-6, "Politzer balance parameter nu = 0.25");
  assert.equal(esp.minima.length, 1, "single south pole local minimum");
  assert.equal(esp.maxima.length, 1, "single north pole local maximum");
  assertClose(esp.minima[0].position[2], -R, 1e-6, "south pole z");
  assertClose(esp.maxima[0].position[2], R, 1e-6, "north pole z");
}

// 2. MO atomic & s/p/d/f composition (SCPA & Mulliken) + TDOS / Element PDOS exact sum rule.
{
  // Synthetic H2O basis: O (1s, 2s, 2p[3], 3d[5] -> 10 AOs) + H1 (1s) + H2 (1s) = 12 AOs.
  const nao = 12;
  const shells = [
    {atom: 0, angularMomentum: 0, aoBegin: 0, aoCount: 1},
    {atom: 0, angularMomentum: 0, aoBegin: 1, aoCount: 1},
    {atom: 0, angularMomentum: 1, aoBegin: 2, aoCount: 3},
    {atom: 0, angularMomentum: 2, aoBegin: 5, aoCount: 5},
    {atom: 1, angularMomentum: 0, aoBegin: 10, aoCount: 1},
    {atom: 2, angularMomentum: 0, aoBegin: 11, aoCount: 1},
  ];
  const moVectors = new Array(nao * nao).fill(0);
  // MO 0 (core O 1s): 100% O s
  moVectors[0 * nao + 0] = 1.0;
  // MO 1 (bonding O 2p_z + H1 1s + H2 1s): 50% O p, 25% H1 s, 25% H2 s
  moVectors[1 * nao + 4] = Math.SQRT1_2;
  moVectors[1 * nao + 10] = 0.5;
  moVectors[1 * nao + 11] = 0.5;
  // MO 2 (lone pair O 2p_x + minor O 3d): 80% O p, 20% O d
  moVectors[2 * nao + 2] = Math.sqrt(0.8);
  moVectors[2 * nao + 5] = Math.sqrt(0.2);
  // Fill remaining MOs as pure basis functions.
  for (let m = 3; m < nao; ++m) moVectors[m * nao + m] = 1.0;

  const basisSnapshot = {
    natom: 3,
    nao,
    shells,
    channels: [{
      occupied: 3,
      energies: [-20.2, -0.7, -0.4, 0.15, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
      moVectors,
    }],
  };
  const numbers = [8, 1, 1];

  const comp1 = computeMoComposition(basisSnapshot, numbers, {spin: 0, moIndex: 1});
  assert.equal(comp1.method, "scpa");
  assert.equal(comp1.occupied, true);
  assertClose(comp1.byShell.s, 50.0, 1e-9, "MO 1 s%");
  assertClose(comp1.byShell.p, 50.0, 1e-9, "MO 1 p%");
  assertClose(comp1.byShell.d, 0.0, 1e-9, "MO 1 d%");
  assertClose(comp1.byAtom.find(a => a.label === "O1").percent, 50.0, 1e-9, "MO 1 O1%");
  assertClose(comp1.byAtom.find(a => a.label === "H2").percent, 25.0, 1e-9, "MO 1 H2%");
  assertClose(comp1.byAtom.find(a => a.label === "H3").percent, 25.0, 1e-9, "MO 1 H3%");

  const comp2 = computeMoComposition(basisSnapshot, numbers, {spin: 0, moIndex: 2});
  assertClose(comp2.byShell.p, 80.0, 1e-9, "MO 2 p%");
  assertClose(comp2.byShell.d, 20.0, 1e-9, "MO 2 d%");

  // Mulliken composition with identity overlap matches SCPA exactly.
  const identity = new Float64Array(nao * nao);
  for (let i = 0; i < nao; ++i) identity[i * nao + i] = 1.0;
  const compMull = computeMoComposition(basisSnapshot, numbers, {spin: 0, moIndex: 1, overlap: identity});
  assert.equal(compMull.method, "mulliken");
  assertClose(compMull.byShell.p, 50.0, 1e-9, "Mulliken identity overlap matches SCPA");

  // TDOS / Element PDOS sum rule: sum_elem PDOS_elem(E) === TDOS(E) at every grid point!
  const dos = computeDosCurves(basisSnapshot, numbers, {spin: 0, fwhmEv: 1.0, points: 120});
  assert.ok(dos && dos.pdos.length === 2, "O and H PDOS curves");
  assertClose(dos.gapEv, (0.15 - (-0.4)) * 27.211386245988, 1e-9, "HOMO-LUMO gap");
  for (let p = 0; p < dos.xs.length; ++p) {
    const sumPdos = dos.pdos.reduce((acc, s) => acc + s.ys[p], 0);
    assertClose(sumPdos, dos.tdos[p], 1e-11, `PDOS sum rule at grid ${p}`);
  }
  const svg = renderDosSvg(dos, {tdosLabel: "TDOS", gapPrefix: "Gap"});
  assert.match(svg, /^<svg class="dos-svg"/);
  assert.match(svg, /Gap 14\.97 eV/);
  assert.match(svg, /— O</);
  assert.match(svg, /— H</);
}

console.log("wavefunction-analysis-unit-test: all assertions passed");
