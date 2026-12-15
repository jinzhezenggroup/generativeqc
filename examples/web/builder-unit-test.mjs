import assert from "node:assert/strict";
import {
  FRAGMENTS,
  FRAGMENT_IDS,
  attachFragment,
  inferAdjacency,
  measureSelection,
  setBondAngle,
  setBondLength,
  setDihedralAngle,
} from "./builder.mjs";
import {parseXYZ} from "./molecule.mjs";

const water = parseXYZ("3\nWater\nO 0 0.1173 0\nH -0.7572 -0.4692 0\nH 0.7572 -0.4692 0\n");

// 1. All 8 built-in fragments have finite coordinates and zero internal clashes.
assert.equal(FRAGMENT_IDS.length, 8);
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
// Verify all methyl C-H bonds stay intact after rotating the methyl rotor.
for (const hIdx of [carbonIdx + 1, carbonIdx + 2, carbonIdx + 3]) {
  const before = measureSelection(methanol, [carbonIdx, hIdx]).value;
  const after = measureSelection(twisted, [carbonIdx, hIdx]).value;
  assert.ok(Math.abs(before - after) < 1e-9, `C-H ${hIdx} distorted after dihedral twist`);
}

// Invalid inputs fail closed cleanly.
assert.throws(() => setBondLength(water, 0, 1, -1), /Invalid/);
assert.throws(() => setBondAngle(water, 1, 0, 2, 185), /Invalid/);
assert.throws(() => setDihedralAngle(methanol, 1, 0, carbonIdx, carbonIdx + 1, 200), /Invalid/);

console.log("Web 3D fragment builder & internal-coordinate editor unit tests passed.");
