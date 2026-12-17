import assert from "node:assert/strict";
import {existsSync} from "node:fs";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";
import {execute} from "./engine.mjs";
import {runSaddleOptimization} from "./mlip-loader.mjs";
import {
  REACTION_PRESETS,
  exportReactionPathXyz,
  interpolateIdpp,
  loadReactionPreset,
  renderReactionProfileSvg,
  runCiNeb,
  runIrc,
  validateReactionEndpoints,
} from "./reaction-path.mjs";

// 1. Pure-JS P-RFO Saddle Corrector Oracle: Analytical 2D Müller-Brown Potential.
// Exact first-order saddle near (-0.822001558732732, 0.624312802814871).
{
  const A = [-200, -100, -170, 15];
  const a = [-1, -1, -6.5, 0.7];
  const b = [0, 0, 11, 0.6];
  const c = [-10, -10, -6.5, 0.7];
  const x0 = [1, 0, -0.5, -1];
  const y0 = [0, 0.5, 1.5, 1];

  const evalMullerBrown = ([x, y]) => {
    let e = 0, gx = 0, gy = 0;
    for (let k = 0; k < 4; ++k) {
      const dx = x - x0[k], dy = y - y0[k];
      const term = A[k] * Math.exp(a[k] * dx * dx + b[k] * dx * dy + c[k] * dy * dy);
      e += term;
      gx += term * (2 * a[k] * dx + b[k] * dy);
      gy += term * (b[k] * dx + 2 * c[k] * dy);
    }
    // Scale by 1e-3 so curvature/gradient magnitudes resemble Hartree/Bohr scales.
    return {energy: e * 1e-3, forces: [-gx * 1e-3, -gy * 1e-3]};
  };

  const res = runSaddleOptimization([-0.75, 0.68], evalMullerBrown, {
    projectRigidMotions: false,
    stepBohr: 1e-5,
    gradientRms: 1e-9,
    gradientMax: 1e-9,
    energyChange: 1e-12,
    displacementRmsAngstrom: 1e-8,
    displacementMaxAngstrom: 1e-8,
    maxAttempts: 40,
  });
  assert.equal(res.ts.status, "first_order_saddle", `Müller-Brown status: ${res.ts.status}`);
  assert.equal(res.ts.stationaryVerified, true);
  assert.equal(res.ts.negativeCurvatures, 1);
  assert.ok(res.ts.gradientMax < 1e-9, `gradMax=${res.ts.gradientMax}`);
  assert.ok(Math.abs(res.coordinates[0] - (-0.822001558732732)) < 1e-8, `x=${res.coordinates[0]}`);
  assert.ok(Math.abs(res.coordinates[1] - 0.624312802814871) < 1e-8, `y=${res.coordinates[1]}`);
}

// 2. Built-in reaction presets + IDPP clash-free path generation + SVG & XYZ helpers.
assert.equal(REACTION_PRESETS.length, 3);
for (const preset of REACTION_PRESETS) {
  const loaded = loadReactionPreset(preset.id);
  validateReactionEndpoints(loaded.reactant, loaded.product);
  const path = interpolateIdpp(loaded.reactant, loaded.product, 7);
  assert.equal(path.length, 7);
  const nAtoms = loaded.reactant.numbers.length;
  for (let m = 1; m < path.length - 1; ++m) {
    let minPair = Infinity;
    for (let i = 0; i < nAtoms; ++i) {
      for (let j = i + 1; j < nAtoms; ++j) {
        const d = Math.hypot(
          path[m][3 * i] - path[m][3 * j],
          path[m][3 * i + 1] - path[m][3 * j + 1],
          path[m][3 * i + 2] - path[m][3 * j + 2],
        );
        if (d < minPair) minPair = d;
      }
    }
    assert.ok(minPair > 0.70, `IDPP ${preset.id} image ${m} has steric clash (${minPair.toFixed(3)} Å)`);
  }
}

// SVG & multi-frame XYZ helper check.
{
  const hcn = loadReactionPreset("hcn-hnc");
  const mockFrames = [
    {x: 0, s: -1.0, energy: -5.0, deltaKcal: 0, coordinates: hcn.reactant.coordinates},
    {x: 1, s: 0.0, energy: -4.95, deltaKcal: 31.38, isTs: true, coordinates: hcn.reactant.coordinates},
    {x: 2, s: 1.0, energy: -4.98, deltaKcal: 12.55, coordinates: hcn.product.coordinates},
  ];
  const svg = renderReactionProfileSvg(mockFrames, 1, {badgeText: "ΔE‡ = 31.38 kcal/mol"});
  assert.match(svg, /<svg[\s\S]*data-rxn-index="1"[\s\S]*ΔE‡ = 31\.38 kcal\/mol/);
  const xyz = exportReactionPathXyz(mockFrames, hcn.reactant.numbers, "NEB Image");
  assert.equal(xyz.match(/^3$/gm).length, 3);
}

// 3. Live WASM-MT Scientific Oracles (GFN2-xTB): HCN <-> HNC full closed loop (IDPP -> CI-NEB -> TS -> IRC).
const siteArg = process.argv[2] || process.env.GQC_WASM_SITE;
if (siteArg && existsSync(resolve(siteArg))) {
  const site = resolve(siteArg);
  const glueName = existsSync(resolve(site, "generativeqc_web.mjs")) ? "generativeqc_web.mjs" : "generativeqc_web_mt.mjs";
  const {default: load} = await import(pathToFileURL(resolve(site, glueName)));
  const wasm = await load();

  const hcnPreset = loadReactionPreset("hcn-hnc");
  const numbers = hcnPreset.reactant.numbers; // [6 (C), 7 (N), 1 (H)]

  // 3a. IDPP + CI-NEB (7 images) with live GFN2-xTB.
  const idppImages = interpolateIdpp(hcnPreset.reactant, hcnPreset.product, 7);
  const evalXtb = coordsAng => execute(wasm, {
    numbers,
    coordinates: coordsAng,
    charge: 0,
    multiplicity: 1,
    method: "gfn2-xtb",
    basis: "",
    withForces: true,
    optimize: false,
  });

  const neb = await runCiNeb(idppImages, numbers, evalXtb, {maxIter: 20});
  assert.ok(neb.forwardBarrierKcal > 20 && neb.forwardBarrierKcal < 90,
    `HCN<->HNC CI-NEB barrier expected 20-90 kcal/mol, got ${neb.forwardBarrierKcal.toFixed(2)}`);
  assert.ok(neb.climbingIndex > 0 && neb.climbingIndex < 6, `invalid CI index: ${neb.climbingIndex}`);

  // 3b. Native C++ WASM _gqc_web_ts_opt (saddle_optimizer.hpp) directly from the CI-NEB peak!
  const tsRes = execute(wasm, {
    numbers,
    coordinates: neb.peakImage,
    charge: 0,
    multiplicity: 1,
    method: "gfn2-xtb",
    basis: "",
    task: "ts",
    solverOptions: {maxOptSteps: 40},
  });
  assert.equal(tsRes.task, "ts");
  assert.equal(tsRes.ts.status, "first_order_saddle", `TS status: ${JSON.stringify(tsRes.ts)}`);
  assert.equal(tsRes.ts.stationaryVerified, true);
  assert.equal(tsRes.ts.negativeCurvatures, 1);
  assert.ok(tsRes.ts.gradientMax < 4.5e-4, `TS gradMax=${tsRes.ts.gradientMax}`);
  assert.equal(tsRes.ts.imaginaryCount, 1, `expected 1 imaginary freq, got ${tsRes.ts.imaginaryCount}`);
  assert.ok(tsRes.ts.imaginaryFreqCm1 < -700 && tsRes.ts.imaginaryFreqCm1 > -1600,
    `HCN<->HNC TS imaginary freq expected -700..-1600 cm^-1, got ${tsRes.ts.imaginaryFreqCm1}`);
  assert.ok(tsRes.vibrations?.modes?.length === 3);

  // 3c. Mass-weighted IRC forward + backward from the converged TS & unique imaginary mode!
  const imagMode = tsRes.vibrations.modes[tsRes.ts.imaginaryModeIndex].displacements;
  const irc = await runIrc(
    {numbers, coordinates: tsRes.coordinates},
    imagMode,
    evalXtb,
    {maxStepsPerBranch: 35, stepSize: 0.12},
  );
  assert.ok(irc.forwardSteps >= 5 && irc.backwardSteps >= 5,
    `IRC branches too short: fwd=${irc.forwardSteps}, bwd=${irc.backwardSteps}`);
  assert.ok(irc.forwardDeltaKcal < -20 && irc.backwardDeltaKcal < -20,
    `IRC branches must descend strongly from TS: fwd=${irc.forwardDeltaKcal.toFixed(1)}, bwd=${irc.backwardDeltaKcal.toFixed(1)}`);

  // Verify monotone descent along both branches from the TS peak.
  for (let i = irc.tsIndex + 1; i < irc.points.length; ++i) {
    assert.ok(irc.points[i].energy <= irc.points[i - 1].energy + 1e-5, "IRC forward branch must descend monotonically");
  }
  for (let i = irc.tsIndex - 1; i >= 0; --i) {
    assert.ok(irc.points[i].energy <= irc.points[i + 1].energy + 1e-5, "IRC backward branch must descend monotonically");
  }

  // Classify IRC endpoints: one must be HCN (d(C-H) < d(N-H)) and the other HNC (d(N-H) < d(C-H))!
  const classifyEndpoint = coords => {
    const dCH = Math.hypot(coords[0] - coords[6], coords[1] - coords[7], coords[2] - coords[8]);
    const dNH = Math.hypot(coords[3] - coords[6], coords[4] - coords[7], coords[5] - coords[8]);
    return dCH < dNH ? "HCN" : "HNC";
  };
  const endA = classifyEndpoint(irc.backwardEndpoint.coordinates);
  const endB = classifyEndpoint(irc.forwardEndpoint.coordinates);
  assert.deepEqual(new Set([endA, endB]), new Set(["HCN", "HNC"]),
    `IRC must connect HCN and HNC, got ${endA} <-> ${endB}`);

  console.log(
    `reaction-path-unit-test (live WASM GFN2-xTB HCN<->HNC closed loop): `
    + `NEB ΔE‡=${neb.forwardBarrierKcal.toFixed(2)} kcal/mol -> `
    + `TS=${tsRes.ts.status} (${tsRes.ts.imaginaryFreqCm1.toFixed(1)} cm⁻¹, steps=${tsRes.ts.acceptedSteps}, gradMax=${tsRes.ts.gradientMax.toExponential(2)}) -> `
    + `IRC connects ${endA} (${irc.backwardDeltaKcal.toFixed(1)} kcal/mol) <-> TS <-> ${endB} (${irc.forwardDeltaKcal.toFixed(1)} kcal/mol)`,
  );
  process.exit(0);
}

console.log("reaction-path-unit-test: all analytical Müller-Brown TS, IDPP, and helper assertions passed");
