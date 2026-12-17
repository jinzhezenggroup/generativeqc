import assert from "node:assert/strict";
import {
  STRUCTURE_TEMPLATE_IDS,
  generateStructure,
  inspectStructureQuality,
  lookupPubChem3d,
  normalizeChemicalNameForPubChem,
  parseSdf3d,
  resolveBuiltinStructureQuery,
} from "./structure-gen.mjs";
import {detectPointGroup} from "./symmetry.mjs";

function verifyStructure(name, struct, {
  expectedAtoms,
  expectedFormula,
  expectedBonds,
  expectedPointGroup,
  minDistFloor = 0.90,
  expectedDegreesByZ = null,
} = {}) {
  assert.ok(struct && Array.isArray(struct.numbers) && Array.isArray(struct.coordinates), `${name}: invalid result`);
  assert.equal(struct.coordinates.length, struct.numbers.length * 3, `${name}: coords length mismatch`);
  assert.ok(struct.coordinates.every(Number.isFinite), `${name}: non-finite coordinates`);
  if (expectedAtoms !== undefined) {
    assert.equal(struct.numbers.length, expectedAtoms, `${name}: expected ${expectedAtoms} atoms, got ${struct.numbers.length}`);
  }
  if (expectedFormula !== undefined) {
    assert.equal(struct.formula, expectedFormula, `${name}: expected formula ${expectedFormula}, got ${struct.formula}`);
  }
  const q = inspectStructureQuality(struct.numbers, struct.coordinates);
  assert.ok(q.minDistance >= minDistFloor, `${name}: clash detected (minDistance=${q.minDistance.toFixed(4)} < ${minDistFloor})`);
  if (expectedBonds !== undefined) {
    assert.equal(q.bondCount, expectedBonds, `${name}: expected ${expectedBonds} bonds, got ${q.bondCount}`);
  }
  if (expectedDegreesByZ) {
    for (let i = 0; i < struct.numbers.length; ++i) {
      const z = struct.numbers[i];
      const allowed = expectedDegreesByZ[z];
      if (allowed !== undefined) {
        const ok = Array.isArray(allowed) ? allowed.includes(q.degrees[i]) : q.degrees[i] === allowed;
        assert.ok(ok, `${name}: atom #${i + 1} (Z=${z}) has degree ${q.degrees[i]}, expected ${JSON.stringify(allowed)}`);
      }
    }
  }
  const pg = detectPointGroup(struct.numbers, struct.coordinates, 0.08);
  if (expectedPointGroup) {
    assert.equal(pg.pointGroup, expectedPointGroup, `${name}: expected point group ${expectedPointGroup}, got ${pg.pointGroup} (err=${pg.maxError})`);
  }
  console.log(
    `PASS  ${name.padEnd(24)} | ${struct.formula.padEnd(10)} | atoms=${String(q.atomCount).padStart(3)} | bonds=${String(q.bondCount).padStart(3)} | minD=${q.minDistance.toFixed(3)} Å | PG=${pg.pointGroup}`,
  );
  return {q, pg};
}

// 1. Exact analytical fullerenes & carbon cages
verifyStructure("C60 (Ih)", generateStructure("c60"), {
  expectedAtoms: 60, expectedFormula: "C60", expectedBonds: 90, expectedPointGroup: "Ih",
  minDistFloor: 1.38, expectedDegreesByZ: {6: 3},
});
verifyStructure("C70 (D5h)", generateStructure("c70"), {
  expectedAtoms: 70, expectedFormula: "C70", expectedBonds: 105, expectedPointGroup: "D5h",
  minDistFloor: 1.35, expectedDegreesByZ: {6: 3},
});
verifyStructure("C20 (Ih)", generateStructure("c20"), {
  expectedAtoms: 20, expectedFormula: "C20", expectedBonds: 30, expectedPointGroup: "Ih",
  minDistFloor: 1.40, expectedDegreesByZ: {6: 3},
});

// 2. Parametric graphene flakes, coronene, pyrene, armchair & zigzag SWCNTs
verifyStructure("Graphene 1-ring (Benz)", generateStructure("graphene", {rings: 1}), {
  expectedAtoms: 12, expectedFormula: "C6H6", expectedBonds: 12, expectedPointGroup: "D6h",
  expectedDegreesByZ: {6: 3, 1: 1},
});
verifyStructure("Coronene (D6h)", generateStructure("coronene"), {
  expectedAtoms: 36, expectedFormula: "C24H12", expectedBonds: 42, expectedPointGroup: "D6h",
  expectedDegreesByZ: {6: 3, 1: 1},
});
verifyStructure("Circumcoronene (3-ring)", generateStructure("graphene", {rings: 3}), {
  expectedAtoms: 72, expectedFormula: "C54H18", expectedPointGroup: "D6h",
  expectedDegreesByZ: {6: 3, 1: 1},
});
verifyStructure("Graphene 4-ring", generateStructure("graphene", {rings: 4}), {
  expectedAtoms: 120, expectedFormula: "C96H24", expectedPointGroup: "D6h",
  expectedDegreesByZ: {6: 3, 1: 1},
});
verifyStructure("Pyrene (D2h)", generateStructure("pyrene"), {
  expectedAtoms: 26, expectedFormula: "C16H10", expectedBonds: 29, expectedPointGroup: "D2h",
  expectedDegreesByZ: {6: 3, 1: 1},
});
verifyStructure("(5,5) Armchair CNT (2c)", generateStructure("cnt", {n: 5, m: 5, length: 2, capH: true}), {
  expectedAtoms: 60, expectedFormula: "C40H20", minDistFloor: 1.05,
  expectedDegreesByZ: {6: 3, 1: 1},
});
verifyStructure("(6,0) Zigzag CNT (2c)", generateStructure("cnt", {n: 6, m: 0, length: 2, capH: true}), {
  minDistFloor: 1.05,
  expectedDegreesByZ: {6: 3, 1: 1},
});

// 3. Parametric linear oligomers & polymers (PEG, Alkane, Polyacetylene)
verifyStructure("PEG-4 (default)", generateStructure("peg", {repeatUnits: 4}), {
  expectedAtoms: 7 * 4 + 3, expectedFormula: "C8H18O5", minDistFloor: 0.94,
  expectedDegreesByZ: {6: 4, 8: 2, 1: 1},
});
verifyStructure("PEG-13 (94 atoms)", generateStructure("peg", {repeatUnits: 13}), {
  expectedAtoms: 7 * 13 + 3, expectedFormula: "C26H54O14", minDistFloor: 0.94,
  expectedDegreesByZ: {6: 4, 8: 2, 1: 1},
});
verifyStructure("n-Hexane C6H14", generateStructure("alkane", {repeatUnits: 6}), {
  expectedAtoms: 20, expectedFormula: "C6H14", minDistFloor: 1.05,
  expectedDegreesByZ: {6: 4, 1: 1},
});
verifyStructure("n-Dodecane C12H26", generateStructure("alkane", {repeatUnits: 12}), {
  expectedAtoms: 38, expectedFormula: "C12H26", minDistFloor: 1.05,
  expectedDegreesByZ: {6: 4, 1: 1},
});
verifyStructure("Polyacetylene (n=4)", generateStructure("polyacetylene", {repeatUnits: 4}), {
  expectedAtoms: 18, expectedFormula: "C8H10", minDistFloor: 1.05,
  expectedDegreesByZ: {6: 3, 1: 1},
});

// 4. Classic 3D polyhedra, organometallics, macrocycles & coordination complexes
verifyStructure("Adamantane (Td)", generateStructure("adamantane"), {
  expectedAtoms: 26, expectedFormula: "C10H16", expectedPointGroup: "Td",
  expectedDegreesByZ: {6: 4, 1: 1},
});
verifyStructure("Cubane (Oh)", generateStructure("cubane"), {
  expectedAtoms: 16, expectedFormula: "C8H8", expectedPointGroup: "Oh",
  expectedDegreesByZ: {6: 4, 1: 1},
});
verifyStructure("Ferrocene (D5d)", generateStructure("ferrocene"), {
  expectedAtoms: 21, expectedFormula: "C10H10Fe", expectedPointGroup: "D5d",
});
verifyStructure("Ferrocene eclipsed D5h", generateStructure("ferrocene", {conformation: "eclipsed"}), {
  expectedAtoms: 21, expectedFormula: "C10H10Fe", expectedPointGroup: "D5h",
});
verifyStructure("Porphine (D2h)", generateStructure("porphine"), {
  expectedAtoms: 38, expectedFormula: "C20H14N4", expectedPointGroup: "D2h",
  expectedDegreesByZ: {6: 3, 1: 1},
});
verifyStructure("18-Crown-6 (D3d)", generateStructure("crown18"), {
  expectedAtoms: 42, expectedFormula: "C12H24O6", expectedPointGroup: "D3d",
  expectedDegreesByZ: {6: 4, 8: 2, 1: 1},
});
verifyStructure("Cisplatin", generateStructure("cisplatin"), {
  expectedAtoms: 11, expectedFormula: "Cl2H6N2Pt",
});
verifyStructure("Ferrocyanide [Fe(CN)6]4-", generateStructure("fe_cn6"), {
  expectedAtoms: 13, expectedPointGroup: "Oh",
});
verifyStructure("[Cu(H2O)6]2+", generateStructure("cu_h2o6"), {
  expectedAtoms: 19,
});
verifyStructure("Ni(CO)4 (Td)", generateStructure("ni_co4"), {
  expectedAtoms: 9, expectedPointGroup: "Td",
});
assert.ok(STRUCTURE_TEMPLATE_IDS.includes("c60") && STRUCTURE_TEMPLATE_IDS.includes("octahedral_feco6"));

// 5. Chinese & English alias resolver + regex extraction
assert.deepEqual(resolveBuiltinStructureQuery("C₆₀"), {template: "c60", params: {}});
assert.deepEqual(resolveBuiltinStructureQuery("富勒烯"), {template: "c60", params: {}});
assert.deepEqual(resolveBuiltinStructureQuery("巴基球"), {template: "c60", params: {}});
assert.deepEqual(resolveBuiltinStructureQuery("C70"), {template: "c70", params: {}});
assert.deepEqual(resolveBuiltinStructureQuery("C20"), {template: "c20", params: {}});
assert.deepEqual(resolveBuiltinStructureQuery("二茂铁"), {template: "ferrocene", params: {conformation: "staggered"}});
assert.deepEqual(resolveBuiltinStructureQuery("金刚烷"), {template: "adamantane", params: {}});
assert.deepEqual(resolveBuiltinStructureQuery("立方烷"), {template: "cubane", params: {}});
assert.deepEqual(resolveBuiltinStructureQuery("卟啉"), {template: "porphine", params: {}});
assert.deepEqual(resolveBuiltinStructureQuery("18-冠-6"), {template: "crown18", params: {}});
assert.deepEqual(resolveBuiltinStructureQuery("PEG-12"), {template: "peg", params: {repeatUnits: 12}});
assert.deepEqual(resolveBuiltinStructureQuery("聚乙二醇 8"), {template: "peg", params: {repeatUnits: 8}});
assert.deepEqual(resolveBuiltinStructureQuery("(5,5) CNT"), {template: "cnt", params: {n: 5, m: 5, length: 2}});
assert.deepEqual(resolveBuiltinStructureQuery("(8,0) 碳纳米管"), {template: "cnt", params: {n: 8, m: 0, length: 2}});
assert.deepEqual(resolveBuiltinStructureQuery("十二烷"), {template: "alkane", params: {repeatUnits: 12}});
assert.deepEqual(resolveBuiltinStructureQuery("C12H26"), {template: "alkane", params: {repeatUnits: 12}});
assert.equal(resolveBuiltinStructureQuery("咖啡因"), null, "Named drug should fall through to PubChem");
assert.equal(normalizeChemicalNameForPubChem("咖啡因"), "caffeine");
assert.equal(normalizeChemicalNameForPubChem("紫杉醇"), "paclitaxel");
assert.equal(normalizeChemicalNameForPubChem("阿司匹林"), "aspirin");

// 6. Pure V2000 SDF 3D parser including M  CHG formal charges
const mockAcetateSdf = [
  "acetate",
  "  PubChem 3D",
  "",
  "  7  6  0  0  0  0  0  0  0  0999 V2000",
  "   -0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0",
  "    1.5100    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0",
  "    2.1500    1.1000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0",
  "    2.1500   -1.1000    0.0000 O   0  5  0  0  0  0  0  0  0  0  0  0",
  "   -0.3600    1.0300    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0",
  "   -0.3600   -0.5100    0.8900 H   0  0  0  0  0  0  0  0  0  0  0  0",
  "   -0.3600   -0.5100   -0.8900 H   0  0  0  0  0  0  0  0  0  0  0  0",
  "  1  2  1  0  0  0  0",
  "  2  3  2  0  0  0  0",
  "  2  4  1  0  0  0  0",
  "  1  5  1  0  0  0  0",
  "  1  6  1  0  0  0  0",
  "  1  7  1  0  0  0  0",
  "M  CHG  1   4  -1",
  "M  END",
  "$$$$",
].join("\n");
const parsedSdf = parseSdf3d(mockAcetateSdf);
assert.equal(parsedSdf.numbers.length, 7);
assert.equal(parsedSdf.formula, "C2H3O2");
assert.equal(parsedSdf.charge, -1);
assert.equal(parsedSdf.multiplicity, 1);
assert.equal(parsedSdf.atomCharges[3], -1);

// 7. Mocked PubChem 3D lookup: direct 3D SDF hit, 404 -> CanonicalSMILES fallback, and 404 error
{
  const hitUrls = [];
  const res3d = await lookupPubChem3d("咖啡因", {
    fetch: async url => {
      hitUrls.push(url);
      return new Response(mockAcetateSdf, {status: 200});
    },
  });
  assert.match(hitUrls[0], /\/compound\/name\/caffeine\/SDF\?record_type=3d$/);
  assert.equal(res3d.source, "pubchem_3d");
  assert.equal(res3d.numbers.length, 7);

  const fbUrls = [];
  const resSmi = await lookupPubChem3d("paclitaxel", {
    fetch: async url => {
      fbUrls.push(url);
      if (url.includes("/SDF?")) return new Response("Not Found", {status: 404});
      return new Response(JSON.stringify({PropertyTable: {Properties: [{CanonicalSMILES: "CC(=O)O"}]}}), {status: 200});
    },
  });
  assert.equal(fbUrls.length, 2);
  assert.equal(resSmi.source, "pubchem_smiles");
  assert.equal(resSmi.smiles, "CC(=O)O");

  await assert.rejects(
    () => lookupPubChem3d("nonexistent_xyz_12345", {fetch: async () => new Response("Not Found", {status: 404})}),
    /not found in PubChem/i,
  );
}

console.log("structure-gen-unit-test passed (all templates, symmetry, valence, SDF & PubChem checks)");
