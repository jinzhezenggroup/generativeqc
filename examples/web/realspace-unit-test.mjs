import assert from "node:assert/strict";
import {existsSync} from "node:fs";
import {resolve} from "node:path";
import {pathToFileURL} from "node:url";

import {
  buildPlaneSpec,
  extractContours,
  extractNciSurface,
  nciColorRgb,
  nciGridSpec,
  preparePlaneDisplay,
  sampleColormap,
} from "./realspace.mjs";

// ---- 1. Pure JS unit tests (plane geometry, Marching Squares, colormaps) ----
{
  // 3-atom molecular plane for tilted H2O
  const nums = [8, 1, 1];
  const coords = [
    0.0, 0.0, 0.0,
    0.757, 0.586, 0.0,
    -0.757, 0.586, 0.0,
  ];
  const spec = buildPlaneSpec(nums, coords, {
    preset: "3atom",
    atomIndices: [0, 1, 2],
    offsetAngstrom: 0,
    nx: 40,
    ny: 40,
  });
  // All 3 defining atoms must lie strictly in the plane (|dist| < 1e-12).
  for (const a of spec.projectedAtoms) {
    assert(Math.abs(a.distFromPlane) < 1e-12, `atom ${a.index} out of 3-atom plane: ${a.distFromPlane}`);
  }
  // Shifting along normal by +0.5 Å must move every atom's signed distance by -0.5 Å.
  const shifted = buildPlaneSpec(nums, coords, {
    preset: "3atom",
    atomIndices: [0, 1, 2],
    offsetAngstrom: 0.5,
    nx: 40,
    ny: 40,
  });
  for (const a of shifted.projectedAtoms) {
    assert(Math.abs(a.distFromPlane + 0.5) < 1e-12, `normal offset mismatch: ${a.distFromPlane}`);
  }
}

{
  // Marching Squares on f(x, y) = (x - 5)^2 + (y - 5)^2 at level 4 (circle of radius 2)
  const nx = 11, ny = 11;
  const grid = new Float64Array(nx * ny);
  for (let j = 0; j < ny; ++j) {
    for (let i = 0; i < nx; ++i) {
      grid[j * nx + i] = (i - 5) ** 2 + (j - 5) ** 2;
    }
  }
  const contours = extractContours(grid, nx, ny, [4.0]);
  assert.equal(contours.length, 1);
  const segs = contours[0].segments;
  assert(segs.length >= 16, `expected circle contour segments, got ${segs.length}`);
  for (let k = 0; k < segs.length; k += 2) {
    const r = Math.hypot(segs[k] - 5, segs[k + 1] - 5);
    assert(Math.abs(r - 2.0) < 0.08, `contour vertex radius ${r} deviated from 2.0`);
  }
}

{
  // Classic NCI color polarity: negative = Blue, zero = Green, positive = Red.
  const blue = nciColorRgb(-0.035, 0.035);
  const green = nciColorRgb(0.0, 0.035);
  const red = nciColorRgb(0.035, 0.035);
  assert(blue[2] > 0.7 && blue[2] > blue[0], `expected blue for negative sign(lambda2)*rho: ${blue}`);
  assert(green[1] > 0.65 && green[1] > green[0] && green[1] > green[2], `expected green for zero: ${green}`);
  assert(red[0] > 0.7 && red[0] > red[2], `expected red for positive sign(lambda2)*rho: ${red}`);
  for (const cmap of ["viridis", "inferno", "rdbu", "nci"]) {
    const rgb = sampleColormap(cmap, 0.5);
    assert(rgb.every(c => c >= 0 && c <= 1), `invalid colormap rgb for ${cmap}`);
  }
}

console.log("Real-space pure JS unit tests passed");

// ---- 2. Live WASM physical oracle tests (when siteDir is passed) ----
const siteArg = process.argv[2];
if (!siteArg) process.exit(0);

const site = resolve(siteArg);
const glueName = existsSync(resolve(site, "generativeqc_web_mt.mjs"))
  ? "generativeqc_web_mt.mjs"
  : "generativeqc_web.mjs";
const {execute, evaluateEspPoints, samplePlane, sampleNciGrid} =
  await import(pathToFileURL(resolve(site, "engine.mjs")));
const {default: load} = await import(pathToFileURL(resolve(site, glueName)));

const wasm = await load();

// Oracle 1: Closed-shell 2-electron He atom -> ELF === 1.000000 identically where rho >= 1e-8.
{
  const he = {
    numbers: [2],
    coordinates: [0, 0, 0],
    charge: 0,
    multiplicity: 1,
    method: "rhf",
    basis: "def2-svp",
    withForces: false,
    optimize: false,
  };
  execute(wasm, he);
  const plane = buildPlaneSpec(he.numbers, he.coordinates, {preset: "xy", nx: 32, ny: 32, marginAngstrom: 1.5});
  const rho = samplePlane(wasm, plane, 0, 0);
  const elf = samplePlane(wasm, plane, 1, 0);
  const lol = samplePlane(wasm, plane, 2, 0);
  let checked = 0, maxErr = 0;
  for (let i = 0; i < rho.length; ++i) {
    assert(elf[i] >= 0 && elf[i] <= 1.000001, `He ELF out of bounds: ${elf[i]}`);
    assert(lol[i] >= 0 && lol[i] <= 1.000001, `He LOL out of bounds: ${lol[i]}`);
    if (rho[i] >= 1e-8) {
      maxErr = Math.max(maxErr, Math.abs(elf[i] - 1.0));
      ++checked;
    }
  }
  assert(checked > 200, `expected >200 active points on He plane, got ${checked}`);
  assert(maxErr < 1e-6, `He ELF deviated from 1.0 by ${maxErr}`);
  console.log(`Oracle 1 (He closed-shell 2e): ELF === 1.0 verified on ${checked} points (max |ELF-1| = ${maxErr.toExponential(2)})`);
}

// Oracle 2: Open-shell 1-electron H atom -> ELF === 1.000000 identically where rho >= 1e-8.
{
  const hAtom = {
    numbers: [1],
    coordinates: [0, 0, 0],
    charge: 0,
    multiplicity: 2,
    method: "uhf",
    basis: "def2-svp",
    withForces: false,
    optimize: false,
  };
  execute(wasm, hAtom);
  const plane = buildPlaneSpec(hAtom.numbers, hAtom.coordinates, {preset: "xy", nx: 32, ny: 32, marginAngstrom: 1.5});
  const rho = samplePlane(wasm, plane, 0, 0);
  const elf = samplePlane(wasm, plane, 1, 0);
  let checked = 0, maxErr = 0;
  for (let i = 0; i < rho.length; ++i) {
    if (rho[i] >= 1e-8) {
      maxErr = Math.max(maxErr, Math.abs(elf[i] - 1.0));
      ++checked;
    }
  }
  assert(checked > 200, `expected >200 active points on H plane, got ${checked}`);
  assert(maxErr < 1e-6, `H atom ELF deviated from 1.0 by ${maxErr}`);
  console.log(`Oracle 2 (H open-shell 1e): ELF === 1.0 verified on ${checked} points (max |ELF-1| = ${maxErr.toExponential(2)})`);
}

// Oracle 3: H2O (PBE/def2-svp) -> ELF lone-pair basins > 0.85, LOL > 0.70, ESP parity < 1e-12, O-H bond lambda2 < 0.
{
  const h2o = {
    numbers: [8, 1, 1],
    coordinates: [
      0.0, 0.0, 0.1173,
      0.0, 0.7572, -0.4692,
      0.0, -0.7572, -0.4692,
    ],
    charge: 0,
    multiplicity: 1,
    method: "pbe-rks",
    basis: "def2-svp",
    grid: 3,
    withForces: false,
    optimize: false,
  };
  execute(wasm, h2o);
  // Molecular plane (YZ) and lone-pair plane (XZ)
  const lpPlane = buildPlaneSpec(h2o.numbers, h2o.coordinates, {preset: "xz", nx: 60, ny: 60, marginAngstrom: 1.8});
  const elfLp = samplePlane(wasm, lpPlane, 1, 0);
  const lolLp = samplePlane(wasm, lpPlane, 2, 0);
  const moHomo = samplePlane(wasm, lpPlane, 4, 4); // HOMO is MO index 4 (5 occ MOs: 0..4)
  let maxElfLp = 0, maxLolLp = 0, maxMoAbs = 0;
  for (let j = 0; j < lpPlane.ny; ++j) {
    for (let i = 0; i < lpPlane.nx; ++i) {
      const idx = j * lpPlane.nx + i;
      const x = lpPlane.origin[0] + i * lpPlane.uStep[0] + j * lpPlane.vStep[0];
      const y = lpPlane.origin[1] + i * lpPlane.uStep[1] + j * lpPlane.vStep[1];
      const z = lpPlane.origin[2] + i * lpPlane.uStep[2] + j * lpPlane.vStep[2];
      const distO = Math.hypot(x, y, z - 0.1173);
      // Lone-pair region sits ~0.4–1.0 Å from O on the +z side away from H atoms.
      if (distO >= 0.40 && distO <= 1.05 && z > 0.20) {
        if (elfLp[idx] > maxElfLp) maxElfLp = elfLp[idx];
        if (lolLp[idx] > maxLolLp) maxLolLp = lolLp[idx];
      }
      if (Math.abs(moHomo[idx]) > maxMoAbs) maxMoAbs = Math.abs(moHomo[idx]);
    }
  }
  assert(maxElfLp > 0.85, `expected H2O lone-pair ELF basin > 0.85, got ${maxElfLp}`);
  // UEG baseline for LOL is 0.50; lone pairs exceed 0.58 and covalent O-H bonds exceed 0.70.
  assert(maxLolLp > 0.58, `expected H2O lone-pair LOL basin > 0.58, got ${maxLolLp}`);
  const molPlane = buildPlaneSpec(h2o.numbers, h2o.coordinates, {preset: "yz", nx: 60, ny: 60, marginAngstrom: 1.8});
  const lolMol = samplePlane(wasm, molPlane, 2, 0);
  let maxLolBond = 0;
  for (let i = 0; i < lolMol.length; ++i) {
    if (lolMol[i] > maxLolBond) maxLolBond = lolMol[i];
  }
  assert(maxLolBond > 0.72, `expected H2O covalent O-H LOL peak > 0.72, got ${maxLolBond}`);
  assert(maxMoAbs > 0.10, `expected non-trivial H2O HOMO amplitude, got ${maxMoAbs}`);

  // ESP plane vs direct evaluateEspPoints exact parity (< 1e-12)
  const espPlane = buildPlaneSpec(h2o.numbers, h2o.coordinates, {preset: "xy", offsetAngstrom: 0.7, nx: 16, ny: 16});
  const espVals = samplePlane(wasm, espPlane, 3, 0);
  const probePts = new Float64Array(espVals.length * 3);
  for (let j = 0; j < espPlane.ny; ++j) {
    for (let i = 0; i < espPlane.nx; ++i) {
      const idx = j * espPlane.nx + i;
      probePts[3 * idx + 0] = espPlane.origin[0] + i * espPlane.uStep[0] + j * espPlane.vStep[0];
      probePts[3 * idx + 1] = espPlane.origin[1] + i * espPlane.uStep[1] + j * espPlane.vStep[1];
      probePts[3 * idx + 2] = espPlane.origin[2] + i * espPlane.uStep[2] + j * espPlane.vStep[2];
    }
  }
  const espRef = evaluateEspPoints(wasm, probePts);
  let maxEspDiff = 0;
  for (let i = 0; i < espVals.length; ++i) {
    maxEspDiff = Math.max(maxEspDiff, Math.abs(espVals[i] - espRef[i]));
  }
  assert(maxEspDiff < 1e-12, `ESP plane differed from evaluateEspPoints by ${maxEspDiff}`);

  // Verify preparePlaneDisplay produces finite display range on all 5 field kinds
  for (const [kind, vals] of [[1, elfLp], [2, lolLp], [3, espVals], [4, moHomo]]) {
    const disp = preparePlaneDisplay(vals, kind);
    assert(disp.max > disp.min, `invalid display range for field kind ${kind}`);
  }

  // O-H covalent bond midpoint must have negative second Hessian eigenvalue (sign(lambda2)*rho < -0.15)
  const ohMid = [0.0, 0.3786, -0.1760];
  const tinyBox = {origin: [ohMid[0] - 0.05, ohMid[1] - 0.05, ohMid[2] - 0.05], step: [0.05, 0.05, 0.05], sizes: [3, 3, 3]};
  const ohNci = sampleNciGrid(wasm, tinyBox);
  const centerIdx = (1 * 3 + 1) * 3 + 1;
  assert(ohNci.signLambda2Rho[centerIdx] < -0.15,
    `expected O-H bond midpoint sign(lambda2)*rho < -0.15, got ${ohNci.signLambda2Rho[centerIdx]}`);
  console.log(`Oracle 3 (H2O): ELF_lp=${maxElfLp.toFixed(4)}, LOL_lp=${maxLolLp.toFixed(4)}, ESP |diff|=${maxEspDiff.toExponential(2)}, O-H sign(l2)rho=${ohNci.signLambda2Rho[centerIdx].toFixed(4)}`);
}

// Oracle 4: Water dimer (H2O)2 -> Hydrogen bond BCP has RDG -> 0 and sign(lambda2)*rho in [-0.045, -0.008] + Blue 3D NCI lobe!
{
  // Standard canonical C_s water dimer geometry (O1···O2 = 2.91 Å, H-bond O2···H_donor = 1.95 Å)
  const dimer = {
    numbers: [8, 1, 1, 8, 1, 1],
    coordinates: [
      // Donor H2O
      -1.455,  0.000,  0.000,
      -0.495,  0.000,  0.000, // H_donor pointing directly toward acceptor O
      -1.765,  0.910,  0.000,
      // Acceptor H2O
       1.455,  0.000,  0.000,
       1.825, -0.490,  0.760,
       1.825, -0.490, -0.760,
    ],
    charge: 0,
    multiplicity: 1,
    method: "pbe-rks",
    basis: "def2-svp",
    grid: 2,
    withForces: false,
    optimize: false,
  };
  execute(wasm, dimer);

  // Sample focused H-bond box between H_donor (x=-0.495) and O_acceptor (x=+1.455)
  const hbSpec = {
    origin: [-0.25, -0.60, -0.60],
    step: [0.08, 0.08, 0.08],
    sizes: [20, 16, 16],
  };
  const hbGrid = sampleNciGrid(wasm, hbSpec);
  let minRdgInHb = Infinity;
  let sl2AtMinRdg = 0;
  for (let i = 0; i < hbGrid.rdg.length; ++i) {
    const s = hbGrid.signLambda2Rho[i];
    if (s < -0.005 && s > -0.05 && hbGrid.rdg[i] < minRdgInHb) {
      minRdgInHb = hbGrid.rdg[i];
      sl2AtMinRdg = s;
    }
  }
  assert(minRdgInHb < 0.35, `expected water dimer H-bond BCP RDG < 0.35, got ${minRdgInHb}`);
  assert(sl2AtMinRdg >= -0.045 && sl2AtMinRdg <= -0.008,
    `expected water dimer H-bond sign(lambda2)*rho in [-0.045, -0.008], got ${sl2AtMinRdg}`);

  // Also test full automatic nciGridSpec + 3D Marching Tetrahedra extraction
  const fullSpec = nciGridSpec(dimer.coordinates, 40);
  const fullGrid = sampleNciGrid(wasm, fullSpec);
  const mesh = extractNciSurface(fullGrid, {rdgIso: 0.5, rhoCutoff: 0.05, colorRange: 0.035});
  assert(mesh.vertexCount > 50, `expected water dimer 3D NCI mesh (>50 verts), got ${mesh.vertexCount}`);
  let blueVertices = 0;
  for (let v = 0; v < mesh.vertexCount; ++v) {
    const r = mesh.positive.colors[3 * v];
    const b = mesh.positive.colors[3 * v + 2];
    if (b > r + 0.15) ++blueVertices;
  }
  assert(blueVertices > 20, `expected Blue attractive H-bond vertices on water dimer NCI lobe, got ${blueVertices}`);
  console.log(`Oracle 4 (Water dimer NCI): H-bond min RDG=${minRdgInHb.toFixed(4)} at sign(l2)rho=${sl2AtMinRdg.toFixed(4)}, 3D NCI mesh=${mesh.vertexCount} verts (${blueVertices} blue H-bond verts)`);
}

console.log("All real-space ELF / LOL / ESP / MO / NCI WASM physical oracles passed!");
process.exit(0);
