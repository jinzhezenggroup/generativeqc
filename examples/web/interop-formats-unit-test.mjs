import assert from "node:assert/strict";
import {
  ANGSTROM_PER_BOHR,
  formatGjfInput,
  formatMolden,
  formatOrcaInput,
  parseFchk,
  parseGjfInput,
  parseMolden,
  parseOrcaInput,
} from "./interop-formats.mjs";

function assertClose(actual, expected, tol = 1e-6, label = "") {
  assert.ok(
    Number.isFinite(actual) && Math.abs(actual - expected) <= tol * Math.max(1, Math.abs(expected)),
    `${label}: expected ${expected}, got ${actual}`,
  );
}

const waterNumbers = [8, 1, 1];
const waterCoordsAng = [
  0.0, 0.0, 0.1173,
  0.0, 0.7572, -0.4692,
  0.0, -0.7572, -0.4692,
];

// 1. Molden export + re-import round-trip (spherical [5D] + MO energies/occupations + reordering).
{
  const nao = 7; // O: 1s (1), 3d spherical (5) + H: 1s (1)
  const radNorm = (alpha, l) => Math.pow(2 * alpha / Math.PI, 0.75) * Math.pow(4 * alpha, 0.5 * l);
  const primitives = [
    10.0, 0.6 * radNorm(10.0, 0),
    2.5, 0.4 * radNorm(2.5, 0),
    0.8, 1.0 * radNorm(0.8, 2),
    1.2, 1.0 * radNorm(1.2, 0),
  ];
  const moVectors = new Array(nao * nao).fill(0);
  // MO 0 has distinct values on the 5 d functions (GQC order: d-2, d-1, d0, d+1, d+2).
  moVectors[0] = 0.9;
  moVectors[1] = 0.11; // d-2
  moVectors[2] = 0.22; // d-1
  moVectors[3] = 0.33; // d0
  moVectors[4] = 0.44; // d+1
  moVectors[5] = 0.55; // d+2
  moVectors[6] = 0.10; // H 1s
  for (let m = 1; m < nao; ++m) moVectors[m * nao + m] = 1.0;

  const basisSnapshot = {
    natom: 2,
    nprimitive: 4,
    nao,
    cartesian: false,
    centers: [0, 0, 0, 0, 0, 1.8], // Bohr
    primitives,
    shells: [
      {atom: 0, angularMomentum: 0, primitiveBegin: 0, primitiveCount: 2, aoBegin: 0, aoCount: 1},
      {atom: 0, angularMomentum: 2, primitiveBegin: 2, primitiveCount: 1, aoBegin: 1, aoCount: 5},
      {atom: 1, angularMomentum: 0, primitiveBegin: 3, primitiveCount: 1, aoBegin: 6, aoCount: 1},
    ],
    channels: [{
      occupied: 2,
      energies: [-20.1, -0.5, 0.1, 0.2, 0.3, 0.4, 0.5],
      moVectors,
    }],
  };

  const moldenText = formatMolden(basisSnapshot, [8, 1], {title: "OH test"});
  assert.match(moldenText, /\[Molden Format\]/);
  assert.match(moldenText, /\[Atoms\] AU/);
  assert.match(moldenText, /\[GTO\]/);
  assert.match(moldenText, /\[5D\]/);
  assert.match(moldenText, /\[MO\]/);
  // Verify primitive un-normalization recovered raw contraction coeff 0.6 and 0.4.
  assert.match(moldenText, /1\.0000000000e\+1\s+6\.0000000000e-1/);
  // Verify Molden 5D reordering put d0 (0.33) as AO #2, d+1 (0.44) as #3, d-1 (0.22) as #4, d+2 (0.55) as #5, d-2 (0.11) as #6.
  const mo0Block = moldenText.split("Ene= -20.1000000000")[1].split("Sym=")[0];
  assert.match(mo0Block, /\n\s+2\s+3\.3000000000e-1/);
  assert.match(mo0Block, /\n\s+3\s+4\.4000000000e-1/);
  assert.match(mo0Block, /\n\s+4\s+2\.2000000000e-1/);
  assert.match(mo0Block, /\n\s+5\s+5\.5000000000e-1/);
  assert.match(mo0Block, /\n\s+6\s+1\.1000000000e-1/);

  const parsed = parseMolden(moldenText);
  assert.deepEqual(parsed.numbers, [8, 1]);
  assertClose(parsed.coordinates[5], 1.8 * ANGSTROM_PER_BOHR, 1e-8, "Molden AU -> Å");
  assert.equal(parsed.orbitals.channels.length, 1);
  assert.equal(parsed.orbitals.channels[0].occupied, 2);
  assertClose(parsed.orbitals.channels[0].energies[0], -20.1, 1e-8, "Molden MO energy");
}

// 2. .gjf / .com Cartesian input export + parse round-trip & edge cases.
{
  const gjfText = formatGjfInput({
    numbers: waterNumbers,
    coordinates: waterCoordsAng,
    charge: 0,
    multiplicity: 1,
    method: "b3lyp",
    basis: "def2-svp",
    optimize: true,
    vibrations: true,
  });
  assert.match(gjfText, /^#p B3LYP\/def2-svp opt freq/);
  const parsed = parseGjfInput(gjfText);
  assert.equal(parsed.charge, 0);
  assert.equal(parsed.multiplicity, 1);
  assert.equal(parsed.methodHint, "b3lyp");
  assert.equal(parsed.basisHint, "def2-svp");
  assert.deepEqual(parsed.numbers, waterNumbers);
  for (let i = 0; i < waterCoordsAng.length; ++i) {
    assertClose(parsed.coordinates[i], waterCoordsAng[i], 1e-7, `gjf coord[${i}]`);
  }

  // Frozen-coord flag + Fortran D exponent + %mem/%nproc header.
  const fancyGjf = "%nproc=4\n%mem=2GB\n# PBE/6-31G(d)\n\nOH radical\n\n0 2\nO  0  0.0D0  0.0D0  0.0D0\n1 -1  0.0D0  0.0D0  9.7D-1\n\n";
  const parsedFancy = parseGjfInput(fancyGjf);
  assert.equal(parsedFancy.charge, 0);
  assert.equal(parsedFancy.multiplicity, 2);
  assert.deepEqual(parsedFancy.numbers, [8, 1]);
  assertClose(parsedFancy.coordinates[5], 0.97, 1e-8, "Fortran D exponent");

  // Z-matrix must be cleanly rejected.
  assert.throws(() => parseGjfInput("# HF/STO-3G\n\ntest\n\n0 1\nO\nH 1 R1\n"), /Cartesian|Invalid/);
}

// 3. .inp (ORCA-style) export + parse round-trip & Bohr/comment handling.
{
  const inpText = formatOrcaInput({
    numbers: waterNumbers,
    coordinates: waterCoordsAng,
    charge: -1,
    multiplicity: 2,
    method: "pbe0",
    basis: "def2-tzvp",
    optimize: true,
  });
  assert.match(inpText, /! PBE0 def2-tzvp Opt/);
  assert.match(inpText, /\* xyz -1 2/);
  const parsed = parseOrcaInput(inpText);
  assert.equal(parsed.charge, -1);
  assert.equal(parsed.multiplicity, 2);
  assert.equal(parsed.methodHint, "pbe0");
  assert.equal(parsed.basisHint, "def2-tzvp");
  assert.deepEqual(parsed.numbers, waterNumbers);
  assertClose(parsed.coordinates[4], waterCoordsAng[4], 1e-7, "inp coord");

  // Bohr keyword conversion + inline comments.
  const bohrInp = "! RKS PBE def2-SVP Bohrs # comment\n%scf maxiter 100 end\n* xyz 0 1\nH 0 0 0\nH 0 0 1.4\n*\n";
  const parsedBohr = parseOrcaInput(bohrInp);
  assertClose(parsedBohr.coordinates[5], 1.4 * ANGSTROM_PER_BOHR, 1e-8, "inp Bohrs -> Å");
}

// 4. Clean-room .fchk parser (geometry Bohr -> Å, charge/mult, alpha + beta orbital energies).
{
  const fchk = [
    "OH radical doublet",
    "SP        UB3LYP                                                      def2-SVP",
    "Charge                                     I                0",
    "Multiplicity                               I                2",
    "Number of alpha electrons                  I                5",
    "Number of beta electrons                   I                4",
    "Atomic numbers                             I   N=           2",
    "           8           1",
    "Current cartesian coordinates              R   N=           6",
    "  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00  0.00000000E+00",
    "  1.83303440E+00",
    "Total Energy                               R    -7.572345678901234E+01",
    "Alpha Orbital Energies                     R   N=           6",
    " -1.92000000E+01 -1.05000000E+00 -5.20000000E-01 -4.10000000E-01 -3.90000000E-01",
    "  1.20000000E-01",
    "Beta Orbital Energies                      R   N=           6",
    " -1.91800000E+01 -1.01000000E+00 -4.80000000E-01 -3.70000000E-01  1.00000000E-02",
    "  1.40000000E-01",
  ].join("\n");
  const parsed = parseFchk(fchk);
  assert.equal(parsed.charge, 0);
  assert.equal(parsed.multiplicity, 2);
  assert.deepEqual(parsed.numbers, [8, 1]);
  assertClose(parsed.coordinates[5], 1.8330344 * ANGSTROM_PER_BOHR, 1e-7, "fchk Bohr -> Å");
  assertClose(parsed.energyEh, -75.72345678901234, 1e-12, "fchk Total Energy");
  assert.equal(parsed.orbitals.channels.length, 2);
  assert.equal(parsed.orbitals.channels[0].occupied, 5);
  assert.equal(parsed.orbitals.channels[1].occupied, 4);
  assert.equal(parsed.orbitals.channels[0].energies.length, 6);
  assertClose(parsed.orbitals.channels[1].energies[4], 0.01, 1e-10, "beta LUMO");
}

console.log("interop-formats-unit-test: all assertions passed");
