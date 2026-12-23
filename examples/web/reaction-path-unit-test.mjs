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
assert.equal(REACTION_PRESETS.length, 4);
assert.ok(REACTION_PRESETS.some(p => p.id === "h2co-h2-co"));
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

// Regression: CI-NEB returns the last fully evaluated snapshot (consistent coordinates & energies)
// both when reaching maxIter without convergence and when cancelled between image evaluations.
{
  // Simple 1-atom 3D double-well along x: E(x,y,z) = (x^2 - 1)^2 + 0.5*(y^2 + z^2).
  const evalDoubleWell = coords => {
    const [x, y, z] = coords;
    const e = (x * x - 1) ** 2 + 0.5 * (y * y + z * z);
    const gx = 4 * x * (x * x - 1);
    const gy = y;
    const gz = z;
    // Forces in Hartree/Bohr (runCiNeb converts using BOHR_PER_ANGSTROM).
    return {energy: e, forces: [-gx, -gy, -gz]};
  };
  const initialImages = [
    [-1.0, 0.0, 0.0],
    [-0.4, 0.5, 0.0],
    [0.0, 0.8, 0.0],
    [0.4, 0.5, 0.0],
    [1.0, 0.0, 0.0],
  ];

  // Case A: Hit maxIter=2 before convergence -> returned energies must match returned coordinates.
  const capRes = await runCiNeb(initialImages, [1], async coords => evalDoubleWell(coords), {
    maxIter: 2,
    forceTol: 1e-12,
    climbStartIter: 1,
  });
  assert.equal(capRes.converged, false);
  assert.equal(capRes.iterations, 2);
  for (let m = 0; m < capRes.images.length; ++m) {
    const expectedE = evalDoubleWell(capRes.images[m]).energy;
    assert.ok(
      Math.abs(capRes.energies[m] - expectedE) < 1e-12,
      `Image ${m} energy ${capRes.energies[m]} mismatched returned coordinates (expected ${expectedE})`,
    );
  }

  // Case B: Cancel mid-iteration 2 (after image 1 is evaluated) -> must return complete iter-1 snapshot.
  let cancelled = false;
  const snapshots = [];
  const cancelRes = await runCiNeb(
    initialImages,
    [1],
    async (coords, imgIdx, iter) => {
      if (iter === 2 && imgIdx === 2) cancelled = true;
      return evalDoubleWell(coords);
    },
    {
      maxIter: 5,
      forceTol: 1e-12,
      climbStartIter: 1,
      isCancelled: () => cancelled,
      onProgress: snap => snapshots.push(snap),
    },
  );
  assert.equal(snapshots.length, 1);
  assert.equal(cancelRes.iterations, 1);
  assert.deepEqual(cancelRes.energies, snapshots[0].energies);
  assert.deepEqual(cancelRes.images, snapshots[0].images);
  assert.equal(cancelRes.climbingIndex, snapshots[0].climbingIndex);
}

// Regression: runSaddleOptimization performs fresh final verification before setting stationaryVerified,
// and builds mass-weighted Eckart rigid modes from the original geometry & masses on heteronuclear diatomics.
{
  // Case A: Fresh verification changes gradient above tolerance -> must fail verification & keep last accepted state.
  let calls = 0;
  const unstableSaddle = runSaddleOptimization(
    [0.0, 0.0],
    () => {
      calls += 1;
      // First call looks stationary; fresh final verification returns a large gradient.
      if (calls === 1) return {energy: 1.0, forces: [0.0, 0.0]};
      return {energy: 1.0, forces: [0.05, 0.0]};
    },
    {
      projectRigidMotions: false,
      hessianFn: () => [-0.2, 0.0, 0.0, 0.5],
      maxAttempts: 5,
    },
  );
  assert.equal(unstableSaddle.ts.stationaryVerified, false);
  assert.equal(unstableSaddle.ts.status, "evaluation_failed");
  assert.equal(unstableSaddle.residual, 0.0, "must retain last accepted stationary state");

  // Case B: Heteronuclear diatomic (H=1, Cl=17) with pure axial saddle curvature -k along z:
  // Exact imaginary frequency is -sqrt(k / mu) * AU_TO_CM1 with zero COM momentum (m1*d1 + m2*d2 = 0).
  const k = 0.04;
  const r0 = 2.4;
  const mH = 1.007825032;
  const mCl = 34.968852682;
  const mu = (mH * mCl) / (mH + mCl);
  const AU_TO_CM1 = 5140.48714376;
  const expectedImagCm1 = -Math.sqrt(k / mu) * AU_TO_CM1;
  const evalDiatomic = pos => {
    const dx = pos[3] - pos[0], dy = pos[4] - pos[1], dz = pos[5] - pos[2];
    const r = Math.hypot(dx, dy, dz);
    const dr = r - r0;
    const e = -0.5 * k * dr * dr;
    const factor = k * dr / r;
    return {
      energy: e,
      forces: [-factor * dx, -factor * dy, -factor * dz, factor * dx, factor * dy, factor * dz],
    };
  };
  const diatomicRes = runSaddleOptimization(
    [0, 0, 0, 0, 0, r0],
    evalDiatomic,
    {numbers: [1, 17], projectRigidMotions: true, maxAttempts: 5},
  );
  assert.equal(diatomicRes.ts.stationaryVerified, true);
  assert.equal(diatomicRes.ts.status, "first_order_saddle");
  assert.equal(diatomicRes.vibrations.modeCount, 1);
  assert.ok(
    Math.abs(diatomicRes.vibrations.modes[0].frequencyCm1 - expectedImagCm1) < 1e-2,
    `Expected exact reduced-mass frequency ${expectedImagCm1}, got ${diatomicRes.vibrations.modes[0].frequencyCm1}`,
  );
  const disp = diatomicRes.vibrations.modes[0].displacements;
  const comMomentumZ = mH * disp[2] + mCl * disp[5];
  assert.ok(Math.abs(comMomentumZ) < 1e-10, `Nonzero COM momentum in mass-weighted mode: ${comMomentumZ}`);
}

console.log("reaction-path-unit-test: all analytical Müller-Brown TS, IDPP, and helper assertions passed");
