import assert from "node:assert/strict";
import {
  COMPLEX_PRESET_IDS,
  COORDINATION_TEMPLATE_IDS,
  FRAGMENTS,
  FRAGMENT_IDS,
  assembleComplex,
  attachFragment,
  buildCoordinationTemplate,
  getComplexPreset,
  inferAdjacency,
  measureSelection,
  replaceElement,
  setBondAngle,
  setBondLength,
  setDihedralAngle,
  suggestComplexOffset,
  transformMoleculePose,
} from "./builder.mjs";
import {
  GROUP_STAMP_IDS,
  RING_STAMP_IDS,
  SketcherGraph,
  convert2dGraphTo3d,
} from "./sketcher2d.mjs";
import {parseXYZ} from "./molecule.mjs";
import {inferBondsWithOrders} from "./smiles.mjs";

const water = parseXYZ("3\nWater\nO 0 0.1173 0\nH -0.7572 -0.4692 0\nH 0.7572 -0.4692 0\n");

function minPairDistance(coords) {
  const n = coords.length / 3;
  let best = Infinity;
  for (let i = 0; i < n; ++i) {
    for (let j = i + 1; j < n; ++j) {
      const d = Math.hypot(
        coords[3 * i] - coords[3 * j],
        coords[3 * i + 1] - coords[3 * j + 1],
        coords[3 * i + 2] - coords[3 * j + 2],
      );
      if (d < best) best = d;
    }
  }
  return best;
}

// 1. All 13 built-in fragments have finite coordinates and zero internal clashes.
assert.ok(FRAGMENT_IDS.length >= 13, `expected >= 13 fragments, got ${FRAGMENT_IDS.length}`);
for (const id of FRAGMENT_IDS) {
  const standalone = attachFragment({numbers: [], coordinates: []}, id, undefined, [0, 0, 0]);
  assert.equal(standalone.numbers.length, FRAGMENTS[id].atoms.length + 1, `${id} standalone count`);
  assert.ok(standalone.coordinates.every(Number.isFinite), `${id} finite coords`);
  for (let i = 0; i < standalone.numbers.length; ++i) {
    for (let j = i + 1; j < standalone.numbers.length; ++j) {
      const d = Math.hypot(
        standalone.coordinates[3 * i] - standalone.coordinates[3 * j],
        standalone.coordinates[3 * i + 1] - standalone.coordinates[3 * j + 1],
        standalone.coordinates[3 * i + 2] - standalone.coordinates[3 * j + 2],
      );
      assert.ok(d > 0.75, `${id} clash between atoms ${i} and ${j}: ${d}`);
    }
  }
}

// 2. GaussView-style H-replacement: replacing H on water with -CH3 produces methanol (6 atoms).
const methanol = attachFragment(water, "methyl", 1);
assert.equal(methanol.numbers.length, 6);
assert.equal(methanol.numbers.filter(z => z === 6).length, 1);
assert.equal(methanol.numbers.filter(z => z === 8).length, 1);
assert.equal(methanol.numbers.filter(z => z === 1).length, 4);
const methAdj = inferAdjacency(methanol.numbers, methanol.coordinates);
const carbonIdx = methanol.numbers.indexOf(6);
assert.equal(methAdj[carbonIdx].length, 4, "methyl carbon on methanol should have 4 bonds (O + 3 H)");

// Replacing H on water with -Ph produces phenol (13 atoms: O, H + 6 C + 5 H).
const phenol = attachFragment(water, "phenyl", 1);
assert.equal(phenol.numbers.length, 13);
assert.equal(phenol.numbers.filter(z => z === 6).length, 6);

// Attaching onto a heavy atom appends without deleting the clicked atom.
const appended = attachFragment({numbers: [6], coordinates: [0, 0, 0]}, "hydroxyl", 0);
assert.equal(appended.numbers.length, 3);
assert.deepEqual(appended.numbers, [6, 8, 1]);

// 3. Direct internal-coordinate modification: bond length, bond angle, and dihedral angle.
// Ethane-like chain H0 - O1 - C2 - H3 (testing rigid subtree motion on C2 + H3).
const stretched = setBondLength(methanol, 0, carbonIdx, 1.85);
const newCO = measureSelection(stretched, [0, carbonIdx]);
assert.ok(newCO && Math.abs(newCO.value - 1.85) < 1e-9, `target C-O bond length: ${newCO?.value}`);
// Internal C-H bonds of the rigidly translated methyl group must remain preserved.
const chBefore = measureSelection(methanol, [carbonIdx, carbonIdx + 1]).value;
const chAfter = measureSelection(stretched, [carbonIdx, carbonIdx + 1]).value;
assert.ok(Math.abs(chBefore - chAfter) < 1e-9, "rigidly translated methyl C-H length must be preserved");

const bent = setBondAngle(water, 1, 0, 2, 120.0);
const newAngle = measureSelection(bent, [1, 0, 2]);
assert.ok(newAngle && Math.abs(newAngle.value - 120.0) < 1e-9, `target H-O-H angle: ${newAngle?.value}`);
// Both O-H bond lengths remain invariant under angle bend.
const oh1 = measureSelection(water, [0, 1]).value;
const oh2 = measureSelection(water, [0, 2]).value;
assert.ok(Math.abs(measureSelection(bent, [0, 1]).value - oh1) < 1e-9);
assert.ok(Math.abs(measureSelection(bent, [0, 2]).value - oh2) < 1e-9);

// Dihedral angle rotation on H-O-C-H in methanol (index 1 is H on O, 0 is O, 2 is C, 3 is H on C).
const twisted = setDihedralAngle(methanol, 1, 0, carbonIdx, carbonIdx + 1, 75.0);
const newDih = measureSelection(twisted, [1, 0, carbonIdx, carbonIdx + 1]);
assert.ok(newDih && Math.abs(newDih.value - 75.0) < 1e-7, `target dihedral: ${newDih?.value}`);
// Verify the full methyl rotor rotates rigidly: all C-H lengths, H-C-H angles, and H-H distances stay intact.
const methylH = [carbonIdx + 1, carbonIdx + 2, carbonIdx + 3];
for (const hIdx of methylH) {
  const before = measureSelection(methanol, [carbonIdx, hIdx]).value;
  const after = measureSelection(twisted, [carbonIdx, hIdx]).value;
  assert.ok(Math.abs(before - after) < 1e-9, `C-H ${hIdx} distorted after dihedral twist`);
}
for (let a = 0; a < methylH.length; ++a) {
  for (let b = a + 1; b < methylH.length; ++b) {
    const angBefore = measureSelection(methanol, [methylH[a], carbonIdx, methylH[b]]).value;
    const angAfter = measureSelection(twisted, [methylH[a], carbonIdx, methylH[b]]).value;
    assert.ok(Math.abs(angBefore - angAfter) < 1e-9, `methyl H-C-H angle distorted: ${angBefore} -> ${angAfter}`);
    const hhBefore = measureSelection(methanol, [methylH[a], methylH[b]]).value;
    const hhAfter = measureSelection(twisted, [methylH[a], methylH[b]]).value;
    assert.ok(Math.abs(hhBefore - hhAfter) < 1e-9, `methyl H-H distance distorted: ${hhBefore} -> ${hhAfter}`);
  }
}

// 4. Cyclic handling: stretching a ring bond moves non-ring substituents rigidly with the ring atom.
const cyclohexane = attachFragment({numbers: [], coordinates: []}, "cyclohexyl", undefined, [0, 0, 0]);
const cyAdj = inferAdjacency(cyclohexane.numbers, cyclohexane.coordinates);
const c1Hydrogens = cyAdj[1].filter(idx => cyclohexane.numbers[idx] === 1);
assert.equal(c1Hydrogens.length, 2, "C1 on cyclohexane should carry two hydrogens");
const ringStretched = setBondLength(cyclohexane, 0, 1, 1.63);
assert.ok(Math.abs(measureSelection(ringStretched, [0, 1]).value - 1.63) < 1e-9);
for (const hIdx of c1Hydrogens) {
  const before = measureSelection(cyclohexane, [1, hIdx]).value;
  const after = measureSelection(ringStretched, [1, hIdx]).value;
  assert.ok(Math.abs(before - after) < 1e-9, `ring C1-H${hIdx} distorted: ${before} -> ${after}`);
}
// Cyclic dihedral edit preserves pendant C-H lengths on the moved ring carbon.
const c3Hydrogens = cyAdj[3].filter(idx => cyclohexane.numbers[idx] === 1);
const ringTwisted = setDihedralAngle(cyclohexane, 0, 1, 2, 3, 40.0);
assert.ok(Math.abs(measureSelection(ringTwisted, [0, 1, 2, 3]).value - 40.0) < 1e-7);
for (const hIdx of c3Hydrogens) {
  const before = measureSelection(cyclohexane, [3, hIdx]).value;
  const after = measureSelection(ringTwisted, [3, hIdx]).value;
  assert.ok(Math.abs(before - after) < 1e-9, `ring C3-H${hIdx} distorted on dihedral: ${before} -> ${after}`);
}

// 5. Cross-bonded angle & dihedral selections keep reference atoms fixed so targets are reached.
const crossBonded = {numbers: [1, 1, 1], coordinates: [0, 0, 0, 0, 3, 0, 0.74, 0, 0]};
const crossBent = setBondAngle(crossBonded, 0, 1, 2, 60.0);
assert.ok(Math.abs(measureSelection(crossBent, [0, 1, 2]).value - 60.0) < 1e-9);
assert.deepEqual(crossBent.coordinates.slice(0, 6), [0, 0, 0, 0, 3, 0]);
const crossDihedralModel = {
  numbers: [1, 1, 1, 1],
  coordinates: [0, 0, 0, 0, 3, 0, 3, 3, 0, 0.74, 0, 0.3],
};
const crossTwisted = setDihedralAngle(crossDihedralModel, 0, 1, 2, 3, 75.5);
assert.ok(Math.abs(measureSelection(crossTwisted, [0, 1, 2, 3]).value - 75.5) < 1e-7);
assert.deepEqual(crossTwisted.coordinates.slice(0, 9), [0, 0, 0, 0, 3, 0, 3, 3, 0]);

// 6. Bond-order perception across fused aromatic rings (naphthalene at uniform 1.42 A C-C) and formal charges.
const R = 1.42;
const dx = R * Math.sqrt(3) / 2;
const dy = R / 2;
const napC = [
  [0, dy, 0], [0, -dy, 0],
  [dx, R, 0], [2 * dx, dy, 0], [2 * dx, -dy, 0], [dx, -R, 0],
  [-dx, R, 0], [-2 * dx, dy, 0], [-2 * dx, -dy, 0], [-dx, -R, 0],
];
const napH = [
  [0, 1.09, 0], [0.94, 0.54, 0], [0.94, -0.54, 0], [0, -1.09, 0],
  [0, 1.09, 0], [-0.94, 0.54, 0], [-0.94, -0.54, 0], [0, -1.09, 0],
];
const napNumbers = Array(10).fill(6).concat(Array(8).fill(1));
const napCoords = napC.flat().concat(napH.flatMap((off, k) => [
  napC[k + 2][0] + off[0], napC[k + 2][1] + off[1], 0,
]));
const napGraph = inferBondsWithOrders(napNumbers, napCoords);
assert.equal(napGraph.pairs.filter(p => p.order === 2).length, 5, "fused naphthalene must receive 5 double bonds");
for (let c = 0; c < 10; ++c) {
  const valence = napGraph.pairs.filter(p => p.i === c || p.j === c).reduce((s, p) => s + p.order, 0);
  assert.equal(valence, 4, `naphthalene C${c} valence must equal 4 (got ${valence})`);
}
const nh4Graph = inferBondsWithOrders(
  [7, 1, 1, 1, 1],
  [0, 0, 0, 0.59, 0.59, 0.59, -0.59, -0.59, 0.59, -0.59, 0.59, -0.59, 0.59, -0.59, -0.59],
  [1, 0, 0, 0, 0],
);
assert.equal(nh4Graph.pairs.length, 4);
assert.ok(nh4Graph.pairs.every(p => p.order === 1));
assert.deepEqual(nh4Graph.atomCharges, [1, 0, 0, 0, 0]);

// Invalid inputs fail closed cleanly.
assert.throws(() => setBondLength(water, 0, 1, -1), /Invalid/);
assert.throws(() => setBondAngle(water, 1, 0, 2, 185), /Invalid/);
assert.throws(() => setDihedralAngle(methanol, 1, 0, carbonIdx, carbonIdx + 1, 200), /Invalid/);

// 7. Fragment grafting on methane -> exact toluene (C7H8) and acetic acid (C2H4O2), zero clashes.
const methane = buildCoordinationTemplate("tetrahedral_ch4");
const toluene = attachFragment(methane, "phenyl", 1);
assert.equal(toluene.numbers.length, 15, "toluene C7H8 must have 15 atoms");
assert.equal(toluene.numbers.filter(z => z === 6).length, 7);
assert.equal(toluene.numbers.filter(z => z === 1).length, 8);
assert.ok(minPairDistance(toluene.coordinates) > 0.95, `toluene min distance too small: ${minPairDistance(toluene.coordinates)}`);

const acetic = attachFragment(methane, "carboxyl", 1);
assert.equal(acetic.numbers.length, 8, "acetic acid C2H4O2 must have 8 atoms");
assert.equal(acetic.numbers.filter(z => z === 6).length, 2);
assert.equal(acetic.numbers.filter(z => z === 8).length, 2);
assert.equal(acetic.numbers.filter(z => z === 1).length, 4);
assert.ok(minPairDistance(acetic.coordinates) > 0.90, `acetic acid clash: ${minPairDistance(acetic.coordinates)}`);

// Element mutation + Coordination templates.
const mutated = replaceElement(methane, 1, 9);
assert.equal(mutated.numbers[1], 9);
assert.throws(() => replaceElement(methane, 99, 6), /Invalid/);
assert.ok(COORDINATION_TEMPLATE_IDS.length >= 4);
for (const tid of COORDINATION_TEMPLATE_IDS) {
  const tpl = buildCoordinationTemplate(tid);
  assert.ok(tpl.numbers.length >= 5);
  assert.ok(minPairDistance(tpl.coordinates) > 0.95, `${tid} clash`);
}
assert.equal(buildCoordinationTemplate("square_planar_ptcl4").charge, -2);

// 8. 2-Molecule Complex Assembler (water dimer + SN2 F- + CH3F).
assert.ok(COMPLEX_PRESET_IDS.length >= 10);
const waterPreset = getComplexPreset("water");
const waterPose = suggestComplexOffset(waterPreset, waterPreset);
const waterDimer = assembleComplex(waterPreset, waterPreset, {dx: waterPose.dx, dy: 0.4, dz: -0.2, rx: 35, ry: 50, rz: -25});
assert.equal(waterDimer.numbers.length, 6);
assert.equal(waterDimer.charge, 0);
assert.ok(waterDimer.minIntermolecularDistance > 1.5, `dimer too close: ${waterDimer.minIntermolecularDistance}`);
// Verify rigid internal O-H distances of rotated guest water preserved to < 1e-12 A!
const guestOh1 = measureSelection(waterDimer, [3, 4]).value;
const guestOh2 = measureSelection(waterDimer, [3, 5]).value;
const origOh1 = measureSelection(waterPreset, [0, 1]).value;
assert.ok(Math.abs(guestOh1 - origOh1) < 1e-12 && Math.abs(guestOh2 - origOh1) < 1e-12, "rigid rotation distorted guest O-H");
const poseOnly = transformMoleculePose(waterPreset, {dx: 2, dy: -1, dz: 3, rx: 45, ry: 90, rz: 30});
assert.ok(Math.abs(measureSelection(poseOnly, [0, 1]).value - origOh1) < 1e-12);

const ch3f = getComplexPreset("fluoromethane");
const fluoride = getComplexPreset("fluoride");
const sn2 = assembleComplex(ch3f, fluoride, {dx: -2.6, dy: 0, dz: 0}, {hostCharge: 0, guestCharge: fluoride.charge});
assert.equal(sn2.numbers.length, 6);
assert.equal(sn2.charge, -1);
assert.ok(sn2.minIntermolecularDistance > 1.5);

// 9. Built-in Offline 2D Sketcher + Instant Pure-JS 2D -> 3D Conversion.
assert.equal(RING_STAMP_IDS.length, 7);
assert.equal(GROUP_STAMP_IDS.length, 9);

// 9a. Benzene (planar C6H6, C-C 1.39+/-0.05 A, C-H 1.09+/-0.05 A, max out-of-plane < 0.05 A).
{
  const g = new SketcherGraph();
  g.stampRing("benzene", {x: 0, y: 0});
  const sum = g.summary();
  assert.equal(sum.formula, "C6H6");
  assert.ok(Math.abs(sum.mass - 78.114) < 0.1);
  const res = convert2dGraphTo3d(g);
  assert.equal(res.numbers.length, 12);
  assert.equal(res.numbers.filter(z => z === 6).length, 6);
  assert.equal(res.numbers.filter(z => z === 1).length, 6);
  assert.equal(res.charge, 0);
  // Check C-C and C-H bond lengths and planarity.
  for (let i = 0; i < 6; ++i) {
    const j = (i + 1) % 6;
    const dCC = measureSelection(res, [i, j]).value;
    assert.ok(Math.abs(dCC - 1.395) < 0.05, `Benzene C-C[${i}-${j}] = ${dCC}`);
  }
  const bAdj = inferAdjacency(res.numbers, res.coordinates);
  for (let i = 0; i < 6; ++i) {
    const hIdx = bAdj[i].find(idx => res.numbers[idx] === 1);
    assert.ok(hIdx !== undefined, `Benzene C${i} missing H`);
    const dCH = measureSelection(res, [i, hIdx]).value;
    assert.ok(Math.abs(dCH - 1.09) < 0.05, `Benzene C-H = ${dCH}`);
  }
  const maxAbsZ = Math.max(...Array.from({length: 12}, (_, i) => Math.abs(res.coordinates[3 * i + 2])));
  assert.ok(maxAbsZ < 0.05, `Benzene out-of-plane max |z| = ${maxAbsZ}`);
}

// 9b. Ethanol (C2H6O, zero clashes min_dist > 0.9 A).
{
  const g = new SketcherGraph();
  const c1 = g.addAtom("C", 0, 0);
  const c2 = g.addAtom("C", 1, 0);
  const o3 = g.addAtom("O", 1.866, 0.5);
  g.addBond(c1.id, c2.id, 1);
  g.addBond(c2.id, o3.id, 1);
  assert.equal(g.summary().formula, "C2H6O");
  const res = convert2dGraphTo3d(g);
  assert.equal(res.numbers.length, 9);
  assert.ok(minPairDistance(res.coordinates) > 0.9, `Ethanol min_dist = ${minPairDistance(res.coordinates)}`);
}

// 9c. Pyridine (C5H5N, planar, zero clashes) & Cyclohexane (C6H12, non-planar chair).
{
  const gPyr = new SketcherGraph();
  gPyr.stampRing("pyridine", {x: 0, y: 0});
  assert.equal(gPyr.summary().formula, "C5H5N");
  const pyr3d = convert2dGraphTo3d(gPyr);
  assert.equal(pyr3d.numbers.length, 11);
  assert.ok(minPairDistance(pyr3d.coordinates) > 0.95);
  const pyrMaxZ = Math.max(...Array.from({length: 11}, (_, i) => Math.abs(pyr3d.coordinates[3 * i + 2])));
  assert.ok(pyrMaxZ < 0.05, `Pyridine out-of-plane = ${pyrMaxZ}`);

  const gCy = new SketcherGraph();
  gCy.stampRing("cyclohexane", {x: 0, y: 0});
  assert.equal(gCy.summary().formula, "C6H12");
  const cy3d = convert2dGraphTo3d(gCy);
  assert.equal(cy3d.numbers.length, 18);
  assert.ok(minPairDistance(cy3d.coordinates) > 0.95);
  const cySpanZ = Math.max(...Array.from({length: 6}, (_, i) => Math.abs(cy3d.coordinates[3 * i + 2])));
  assert.ok(cySpanZ > 0.12, `Cyclohexane chair puckering too flat: ${cySpanZ}`);
}

// 9d. Benzoic acid (Ph-COOH) & Aspirin (Ph + -COOH + -O-C(=O)CH3) & Ring fusion (Benzene + Benzene -> Naphthalene).
{
  const gBenz = new SketcherGraph();
  const ringIds = gBenz.stampRing("benzene", {x: 0, y: 0});
  gBenz.stampGroup("cooh", {attachAtomId: ringIds[0]});
  assert.equal(gBenz.summary().formula, "C7H6O2");
  const benz3d = convert2dGraphTo3d(gBenz);
  assert.equal(benz3d.numbers.length, 15);
  assert.ok(minPairDistance(benz3d.coordinates) > 0.90, `Benzoic acid clash: ${minPairDistance(benz3d.coordinates)}`);

  // Aspirin: ortho-acetoxybenzoic acid.
  const oEst = gBenz.addAtom("O", 2.0, -0.5);
  gBenz.addBond(ringIds[1], oEst.id, 1);
  const cAc = gBenz.addAtom("C", 2.9, 0.0);
  gBenz.addBond(oEst.id, cAc.id, 1);
  const oCarb = gBenz.addAtom("O", 2.9, 1.0);
  gBenz.addBond(cAc.id, oCarb.id, 2);
  const cMe = gBenz.addAtom("C", 3.8, -0.5);
  gBenz.addBond(cAc.id, cMe.id, 1);
  assert.equal(gBenz.summary().formula, "C9H8O4");
  const asp3d = convert2dGraphTo3d(gBenz);
  assert.equal(asp3d.numbers.length, 21);
  assert.ok(minPairDistance(asp3d.coordinates) > 0.90, `Aspirin clash: ${minPairDistance(asp3d.coordinates)}`);

  // Ring fusion: benzene + fuse benzene onto bond 0 -> naphthalene C10H8 (with undo/redo check).
  const gNap = new SketcherGraph();
  gNap.stampRing("benzene", {x: 0, y: 0});
  gNap.stampRing("benzene", {fuseBondId: gNap.bonds[0].id});
  assert.equal(gNap.summary().formula, "C10H8");
  assert.equal(gNap.undo(), true);
  assert.equal(gNap.summary().formula, "C6H6");
  assert.equal(gNap.redo(), true);
  assert.equal(gNap.summary().formula, "C10H8");
}

// 9e. Chiral center wedge vs dash stereo parity: exact signed tetrahedral volume flip!
{
  function buildChiral(stereo) {
    const g = new SketcherGraph();
    const c = g.addAtom("C", 0, 0);
    const f = g.addAtom("F", 0, -1);
    const cl = g.addAtom("Cl", 0.866, 0.5);
    const br = g.addAtom("Br", -0.866, 0.5);
    g.addBond(c.id, f.id, 1, "none");
    g.addBond(c.id, cl.id, 1, "none");
    g.addBond(c.id, br.id, 1, stereo);
    return convert2dGraphTo3d(g);
  }
  const signedVol = res => {
    const pt = i => res.coordinates.slice(3 * i, 3 * i + 3);
    const pC = pt(0), pF = pt(1), pCl = pt(2), pBr = pt(3);
    const a = [pF[0] - pC[0], pF[1] - pC[1], pF[2] - pC[2]];
    const b = [pCl[0] - pC[0], pCl[1] - pC[1], pCl[2] - pC[2]];
    const c = [pBr[0] - pC[0], pBr[1] - pC[1], pBr[2] - pC[2]];
    return a[0] * (b[1] * c[2] - b[2] * c[1]) +
      a[1] * (b[2] * c[0] - b[0] * c[2]) +
      a[2] * (b[0] * c[1] - b[1] * c[0]);
  };
  const wedge3d = buildChiral("wedge");
  const dash3d = buildChiral("dash");
  assert.equal(wedge3d.numbers.length, 5);
  assert.equal(dash3d.numbers.length, 5);
  const vW = signedVol(wedge3d);
  const vD = signedVol(dash3d);
  assert.ok(Math.abs(vW) > 0.5 && Math.abs(vD) > 0.5, `Chiral volumes too flat: ${vW}, ${vD}`);
  assert.ok(vW * vD < 0, `Wedge/dash chiral volume must flip sign: wedge=${vW}, dash=${vD}`);
}

console.log("Web 2D sketcher, 3D fragment builder, internal-coordinate & complex assembler unit tests passed.");
