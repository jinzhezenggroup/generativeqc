/**
 * Unit tests for Wave 6D modules:
 *  - reaction-diagram.mjs: Eyring TST kinetics oracle, stoichiometric sums,
 *    multi-pathway evaluation, collision-deconflicted SVG generation
 *  - si-export.mjs: Markdown/LaTeX/Plain Text SI, BibTeX selection,
 *    .gqc.json archive round-trip & strict schema validation,
 *    compressed #share= URL encode/decode & URL length guard
 *  - qc-diagnostics.mjs: electron/spin parity mismatch & auto-fix, clash detection,
 *    anion diffuse-basis advisory, imaginary-mode 0.15 Å exact-norm nudge,
 *    post-calc SCF failure & stability advisories
 */

import assert from "node:assert/strict";
import {
  DEMO_REACTION_PROFILES,
  KCAL_PER_EH,
  KJ_PER_EH,
  computeEyringKinetics,
  evaluateReactionProfile,
  formatHalfLife,
  renderReactionDiagramSvg,
} from "./reaction-diagram.mjs";
import {
  buildSiBibtex,
  decodeCompressedShareHash,
  encodeCompressedShareHash,
  exportGqcArchive,
  generateSupportingInfo,
  importGqcArchive,
} from "./si-export.mjs";
import {
  diagnoseInput,
  diagnosePostCalculation,
  nudgeAlongImaginaryMode,
} from "./qc-diagnostics.mjs";

function assertClose(actual, expected, tol, label) {
  assert.ok(
    Math.abs(actual - expected) <= tol,
    `${label}: expected ${expected}, got ${actual} (diff=${Math.abs(actual - expected)})`,
  );
}

// ---------------------------------------------------------------------------
// 1. Eyring Transition-State Kinetics Oracle
// ---------------------------------------------------------------------------
{
  // Physical benchmark: ΔG‡ = 17.45 kcal/mol at 298.15 K gives k ≈ 1.005 s^-1, t_1/2 ≈ 0.689 s.
  const kin = computeEyringKinetics(17.45, 298.15);
  assert.ok(kin !== null);
  assert.ok(
    Math.abs(kin.rateConstantPerSec - 1.0) / 1.0 < 0.01,
    `Eyring k(298.15 K, 17.45 kcal/mol) = ${kin.rateConstantPerSec} should be within 1% of 1.0 s^-1`,
  );
  assert.ok(
    Math.abs(kin.halfLifeSec - 0.69) / 0.69 < 0.01,
    `Eyring t_1/2 = ${kin.halfLifeSec} should be within 1% of 0.69 s`,
  );
  assert.match(kin.halfLifeText, /ms|s/);

  // Formatting sanity across time scales.
  assert.match(formatHalfLife(1e-14), /fs$/);
  assert.match(formatHalfLife(1e-11), /ps$/);
  assert.match(formatHalfLife(5e-8), /ns$/);
  assert.match(formatHalfLife(0.25), /ms$/);
  assert.match(formatHalfLife(120), /min$/);
  assert.match(formatHalfLife(7200), /h$/);
  assert.match(formatHalfLife(86400 * 3), /d$/);
  assert.match(formatHalfLife(86400 * 500), /yr$/);
}

// ---------------------------------------------------------------------------
// 2. Stoichiometric Multi-Component Sums, Competing Pathways & SVG Rendering
// ---------------------------------------------------------------------------
{
  const customProfile = {
    title: "A + B -> TS -> C + D",
    temperatureK: 298.15,
    quantity: "gibbs",
    unit: "kcal",
    pathways: [
      {
        id: "main",
        name: "Path A",
        states: [
          {
            label: "A + B",
            isTS: false,
            components: [
              {name: "A", coeff: 1, energyEh: -100.0, gCorrKJMol: 0},
              {name: "B", coeff: 1, energyEh: -50.0, gCorrKJMol: 0},
            ],
          },
          {
            label: "TS",
            isTS: true,
            components: [
              // Exactly +17.45 kcal/mol above A + B
              {name: "TS", coeff: 1, energyEh: -150.0 + 17.45 / KCAL_PER_EH, gCorrKJMol: 0},
            ],
          },
          {
            label: "C + 2D",
            isTS: false,
            components: [
              {name: "C", coeff: 1, energyEh: -110.0, gCorrKJMol: 0},
              {name: "D", coeff: 2, energyEh: -20.0 - 5.0 / KCAL_PER_EH, gCorrKJMol: 0},
            ],
          },
        ],
      },
    ],
  };

  const ev = evaluateReactionProfile(customProfile);
  assert.ok(ev !== null);
  assertClose(ev.pathways[0].states[0].relValue, 0.0, 1e-10, "Reactant ref = 0");
  assertClose(ev.pathways[0].states[1].relValue, 17.45, 1e-8, "TS barrier = +17.45 kcal/mol");
  assertClose(ev.pathways[0].states[2].relValue, -10.0, 1e-8, "Stoichiometric C + 2D = -10.0 kcal/mol");
  assert.equal(ev.barriers.length, 1);
  assert.ok(Math.abs(ev.barriers[0].kinetics.rateConstantPerSec - 1.0) < 0.01);

  // Evaluate curated SN2 two-pathway demo and render publication SVG.
  const sn2Ev = evaluateReactionProfile(DEMO_REACTION_PROFILES.sn2, {unit: "kcal", quantity: "gibbs"});
  assert.equal(sn2Ev.pathways.length, 2);
  assert.equal(sn2Ev.barriers.length, 2);
  assert.ok(sn2Ev.barriers[0].barrierKcal < sn2Ev.barriers[1].barrierKcal, "Backside TS lower than frontside TS");

  const svg = renderReactionDiagramSvg(sn2Ev, {palette: "nature", fontScale: 1.0});
  assert.match(svg, /^<svg /);
  assert.match(svg, /Backside Inversion/);
  assert.match(svg, /Frontside Retention/);
  assert.match(svg, /ΔG \(kcal\/mol\)/);
  assert.match(svg, /<\/svg>$/);

  // Unit switch to kJ/mol preserves exact conversion factor.
  const sn2Kj = evaluateReactionProfile(DEMO_REACTION_PROFILES.sn2, {unit: "kj", quantity: "gibbs"});
  assertClose(
    sn2Kj.pathways[0].states[2].relValue / sn2Ev.pathways[0].states[2].relValue,
    KJ_PER_EH / KCAL_PER_EH,
    1e-9,
    "kJ/mol vs kcal/mol exact ratio",
  );
}

// ---------------------------------------------------------------------------
// 3. Supporting Information (SI) Export & BibTeX Auto-Selection
// ---------------------------------------------------------------------------
{
  const siEntries = [
    {
      name: "Reactant H2O",
      method: "wb97x-d",
      basis: "def2-tzvp",
      auxiliaryBasis: "def2-universal-jkfit",
      charge: 0,
      multiplicity: 1,
      energyEh: -76.421234,
      zpeKJMol: 56.1,
      hCorrKJMol: 66.0,
      gCorrKJMol: 9.8,
      imagCount: 0,
      lowestFreqCm1: 1595.2,
      xyz: "3\nH2O\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n",
    },
  ];
  const {keys, bibtex} = buildSiBibtex(siEntries);
  assert.ok(keys.includes("xu2026generativeqc"), "cites GenerativeQC");
  assert.ok(keys.includes("chai2008wb97xd"), "cites wB97X-D");
  assert.ok(keys.includes("weigend2005def2"), "cites def2 basis");
  assert.ok(keys.includes("pritchard2019bse"), "cites BSE");
  assert.match(bibtex, /@misc\{xu2026generativeqc/);

  const md = generateSupportingInfo(siEntries, {format: "markdown"});
  assert.match(md, /## 1\. Computational Details/);
  assert.match(md, /Reactant H2O/);
  assert.match(md, /-76\.421234/);
  assert.match(md, /```xyz/);
  assert.match(md, /```bibtex/);

  const tex = generateSupportingInfo(siEntries, {format: "latex"});
  assert.match(tex, /\\begin\{table\}/);
  assert.match(tex, /\\begin\{verbatim\}/);
  assert.match(tex, /xu2026generativeqc/);

  const txt = generateSupportingInfo(siEntries, {format: "text"});
  assert.match(txt, /1\. COMPUTATIONAL DETAILS/);
  assert.match(txt, /CARTESIAN COORDINATES/);
}

// ---------------------------------------------------------------------------
// 4. .gqc.json Archive Round-Trip & Strict Validation + #share= URL Compression
// ---------------------------------------------------------------------------
{
  const h2oXyz = "3\nWater\nO 0.000000 0.117300 0.000000\nH -0.757200 -0.469200 0.000000\nH 0.757200 -0.469200 0.000000\n";
  const archiveJson = exportGqcArchive({
    title: "Water Benchmark",
    xyz: h2oXyz,
    charge: 0,
    multiplicity: 1,
    method: "b3lyp",
    basis: "def2-svp",
    grid: 4,
    result: {
      energy: -76.382145678,
      iterations: 9,
      residual: 1.2e-9,
      optimized: true,
      wasmSeconds: 0.42,
      properties: {dipoleNormDebye: 1.854},
    },
  });
  const restored = importGqcArchive(archiveJson);
  assert.equal(restored.title, "Water Benchmark");
  assert.deepEqual(restored.numbers, [8, 1, 1]);
  assert.equal(restored.charge, 0);
  assert.equal(restored.multiplicity, 1);
  assert.equal(restored.method, "b3lyp");
  assert.equal(restored.basis, "def2-svp");
  assert.equal(restored.grid, 4);
  assertClose(restored.resultSummary.energyEh, -76.382145678, 1e-12, "archive energy round-trip");

  // Strict schema rejection on corrupt/foreign JSON.
  assert.throws(() => importGqcArchive("{}"), /Unrecognized project archive/);
  assert.throws(() => importGqcArchive('{"format":"generativeqc-project","version":99}'), /Unsupported/);
  assert.throws(() => importGqcArchive("not-json"), /Invalid \.gqc\.json/);

  // Compressed #share= URL round-trip.
  const encoded = await encodeCompressedShareHash({
    xyz: h2oXyz,
    charge: 0,
    multiplicity: 1,
    method: "pbe",
    basis: "def2-svp",
    grid: 3,
    summary: {energyEh: -76.341234567, gapEv: 6.42, dipoleDebye: 1.84, imagCount: 0},
  });
  assert.equal(encoded.ok, true);
  assert.match(encoded.hash, /^#share=[zj]\./);
  const decoded = await decodeCompressedShareHash(encoded.hash);
  assert.ok(decoded !== null);
  assert.equal(decoded.charge, 0);
  assert.equal(decoded.multiplicity, 1);
  assert.equal(decoded.method, "pbe");
  assert.equal(decoded.basis, "def2-svp");
  assertClose(decoded.summary.energyEh, -76.341234567, 1e-9, "#share energy round-trip");
  assertClose(decoded.summary.gapEv, 6.42, 1e-4, "#share gap round-trip");

  // URL length ceiling guard triggers cleanly for oversized payloads.
  const huge = await encodeCompressedShareHash({xyz: h2oXyz, method: "pbe"}, {maxLength: 24});
  assert.equal(huge.ok, false);
  assert.equal(huge.reason, "too-large");
}

// ---------------------------------------------------------------------------
// 5. Smart QC Diagnostics & Auto-Healing Actions
// ---------------------------------------------------------------------------
{
  // Neutral H2O with multiplicity 2 -> parity mismatch error + auto-fix to mult=1.
  const h2oCoords = [0, 0.1173, 0, -0.7572, -0.4692, 0, 0.7572, -0.4692, 0];
  const parityDiags = diagnoseInput({
    numbers: [8, 1, 1],
    coordinates: h2oCoords,
    charge: 0,
    multiplicity: 2,
    basis: "def2-svp",
  });
  const parityErr = parityDiags.find(d => d.code === "diagParityMismatch");
  assert.ok(parityErr, "should detect H2O q=0 mult=2 parity mismatch");
  assert.equal(parityErr.severity, "error");
  assert.deepEqual(parityErr.fixAction, {type: "set-multiplicity", value: 1});

  // Severe atomic clash (< 0.55 Å).
  const clashDiags = diagnoseInput({
    numbers: [8, 1, 1],
    coordinates: [0, 0, 0, 0.35, 0, 0, 0, 0.96, 0],
    charge: 0,
    multiplicity: 1,
    basis: "def2-svp",
  });
  const clash = clashDiags.find(d => d.code === "diagAtomClash");
  assert.ok(clash, "should detect atomic clash at 0.35 Å");
  assert.equal(clash.severity, "error");
  assert.match(clash.vars.pairs, /O1–H2/);

  // Anion without diffuse basis -> suggests diffuse basis.
  const anionDiags = diagnoseInput({
    numbers: [8, 1],
    coordinates: [0, 0, 0, 0.97, 0, 0],
    charge: -1,
    multiplicity: 1,
    basis: "def2-svp",
    availableBases: ["sto-3g", "def2-svp", "aug-cc-pvdz"],
  });
  const diffWarn = anionDiags.find(d => d.code === "diagAnionDiffuse");
  assert.ok(diffWarn, "should warn anion lacks diffuse functions");
  assert.equal(diffWarn.fixAction.value, "aug-cc-pvdz");

  // Imaginary-mode nudge: exact Euclidean norm = 0.15 Å along mode vector.
  const modeVec = [0.0, 0.1, 0.0, 0.3, -0.5, 0.2, -0.3, -0.5, -0.2];
  const nudged = nudgeAlongImaginaryMode(h2oCoords, modeVec, 0.15);
  let dispNormSq = 0;
  let dot = 0;
  let modeNormSq = 0;
  for (let i = 0; i < h2oCoords.length; ++i) {
    const d = nudged[i] - h2oCoords[i];
    dispNormSq += d * d;
    dot += d * modeVec[i];
    modeNormSq += modeVec[i] * modeVec[i];
  }
  assertClose(Math.sqrt(dispNormSq), 0.15, 1e-12, "exact 0.15 Å Euclidean nudge norm");
  assertClose(dot / (Math.sqrt(dispNormSq) * Math.sqrt(modeNormSq)), 1.0, 1e-12, "nudge strictly parallel to mode");

  // Post-calculation imaginary frequency & SCF convergence failure auto-heal cards.
  const imagPost = diagnosePostCalculation({
    result: {
      coordinates: h2oCoords,
      multiplicity: 1,
      vibrations: {
        modes: [
          {frequencyCm1: -145.3, displacements: modeVec},
          {frequencyCm1: 1620.0, displacements: modeVec},
        ],
      },
    },
  });
  const imagCard = imagPost.find(d => d.code === "diagImaginaryFreq");
  assert.ok(imagCard, "detects unexpected imaginary frequency");
  assert.equal(imagCard.fixAction.type, "nudge-imaginary");
  assert.equal(imagCard.fixAction.stepAngstrom, 0.15);

  const scfPost = diagnosePostCalculation({
    errorMessage: "SCF failed to converge within 100 iterations",
    job: {solverOptions: {maxScfIterations: 100}},
  });
  const scfCard = scfPost.find(d => d.code === "diagScfFailed");
  assert.ok(scfCard, "detects SCF convergence error");
  assert.equal(scfCard.fixAction.type, "retry-conservative-scf");
  assert.ok(scfCard.fixAction.solverOptions.maxScfIterations >= 250);
}

console.log("diagram-si-diag-unit-test: all assertions passed");
