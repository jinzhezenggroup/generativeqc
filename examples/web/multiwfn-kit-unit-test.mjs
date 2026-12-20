import assert from "node:assert/strict";
import path from "node:path";
import {pathToFileURL} from "node:url";

import {
  execute,
  runAdvancedCharges,
  runBondOrders,
  runCdft,
  runQtaim,
  sampleDualDescriptor,
  sampleIgmh,
  samplePlane,
} from "./engine.mjs";
import {buildPlaneSpec, preparePlaneDisplay} from "./realspace.mjs";
import {
  autoDetectFragments,
  extractDualDescriptorSurface,
  extractIgmhSurface,
  formatFragmentRange,
  igmhGridSpec,
  parseFragmentRange,
} from "./multiwfn-kit.mjs";

const siteDir = path.resolve(process.argv[2] || "build-web-mt/examples/web/site");

// 1. Pure JS helper tests (fragment auto-detection, range parser, Laplacian contour metadata).
{
  // Water dimer coordinates (Å): Water 1 = atoms 0..2, Water 2 = atoms 3..5.
  const dimerZ = [8, 1, 1, 8, 1, 1];
  const dimerXyz = [
    -1.45, 0.00, 0.00,
    -0.49, 0.00, 0.00,
    -1.77, 0.90, 0.00,
     1.42, 0.00, 0.00,
     1.78, -0.45, 0.76,
     1.78, -0.45, -0.76,
  ];
  const frag = autoDetectFragments(dimerZ, dimerXyz);
  assert.equal(frag.autoSplitByConnectivity, true);
  assert.equal(frag.components.length, 2);
  assert.deepEqual(Array.from(frag.flags), [1, 1, 1, 0, 0, 0]);
  assert.equal(frag.rangeA, "1-3");

  const parsed = parseFragmentRange("1-3, 5", 6);
  assert.deepEqual(Array.from(parsed), [1, 1, 1, 0, 1, 0]);
  assert.equal(formatFragmentRange(parsed), "1-3, 5");
  assert.throws(() => parseFragmentRange("1-6", 6));
  // Regression: unsafe/out-of-range endpoints must be rejected immediately before looping.
  assert.throws(() => parseFragmentRange("1-9007199254740992", 6), /out of range/i);
  assert.throws(() => parseFragmentRange("0-3", 6), /out of range/i);
  assert.throws(() => parseFragmentRange("1-7", 6), /out of range/i);
  assert.throws(() => parseFragmentRange("0", 6), /out of range/i);
  assert.throws(() => parseFragmentRange("9", 6), /out of range/i);

  const lapDisp = preparePlaneDisplay(new Float64Array([-1.5, 0.0, 1.5]), 5);
  assert.equal(lapDisp.colormap, "rdbu");
  assert.equal(lapDisp.solidNegative, true);
  assert.ok(lapDisp.mapped[0] < 0 && lapDisp.mapped[2] > 0);
  console.log("[multiwfn-kit] Pure JS helper checks passed.");
}

// 2. Live WASM-MT Scientific Oracles for all 5 Multiwfn-Killer modules.
let createModule;
try {
  ({default: createModule} = await import(pathToFileURL(path.join(siteDir, "generativeqc_web_mt.mjs")).href));
} catch {
  ({default: createModule} = await import(pathToFileURL(path.join(siteDir, "generativeqc_web.mjs")).href));
}
const module = await createModule();

try {
  // === ORACLE 1: Bond Orders (H2, C2H4, C2H2, C6H6) ===
  {
    // H2 / STO-3G: exact Mayer = 1.0000, Wiberg = 1.0000
    execute(module, {
      numbers: [1, 1],
      coordinates: [0, 0, 0, 0, 0, 0.74],
      charge: 0, multiplicity: 1, method: "rhf", basis: "sto-3g", withForces: false, optimize: false,
    });
    const boH2 = runBondOrders(module);
    assert.equal(boH2.pairs.length, 1);
    assert.ok(Math.abs(boH2.pairs[0].mayer - 1.0) < 1e-6, `H2 Mayer=${boH2.pairs[0].mayer}`);
    assert.ok(Math.abs(boH2.pairs[0].wiberg - 1.0) < 1e-6, `H2 Wiberg=${boH2.pairs[0].wiberg}`);

    // C2H4 / def2-svp (PBE): C=C Mayer ~ 1.9-2.2
    execute(module, {
      numbers: [6, 6, 1, 1, 1, 1],
      coordinates: [
        0.0, 0.0, 0.6695,
        0.0, 0.0, -0.6695,
        0.0, 0.9289, 1.2321,
        0.0, -0.9289, 1.2321,
        0.0, 0.9289, -1.2321,
        0.0, -0.9289, -1.2321,
      ],
      charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 2, withForces: false, optimize: false,
    });
    const boEthene = runBondOrders(module);
    const ccEthene = boEthene.pairs.find(p => p.a === 0 && p.b === 1);
    assert.ok(ccEthene, "C=C pair present");
    assert.ok(ccEthene.mayer > 1.85 && ccEthene.mayer < 2.25, `Ethene C=C Mayer=${ccEthene.mayer}`);

    // C2H2: STO-3G exact triple bond (Mayer ~ 3.00, Wiberg ~ 3.00) and def2-svp (Wiberg ~ 3.04, Mayer ~ 2.49)
    const c2h2Coords = [0, 0, 0.601, 0, 0, -0.601, 0, 0, 1.664, 0, 0, -1.664];
    execute(module, {
      numbers: [6, 6, 1, 1], coordinates: c2h2Coords,
      charge: 0, multiplicity: 1, method: "pbe-rks", basis: "sto-3g", grid: 2, withForces: false, optimize: false,
    });
    const boEthyneMin = runBondOrders(module);
    const ccEthyneMin = boEthyneMin.pairs.find(p => p.a === 0 && p.b === 1);
    assert.ok(ccEthyneMin && ccEthyneMin.mayer > 2.90 && ccEthyneMin.mayer < 3.10, `Ethyne STO-3G C#C Mayer=${ccEthyneMin?.mayer}`);
    assert.ok(ccEthyneMin.wiberg > 2.90 && ccEthyneMin.wiberg < 3.10, `Ethyne STO-3G C#C Wiberg=${ccEthyneMin.wiberg}`);

    execute(module, {
      numbers: [6, 6, 1, 1], coordinates: c2h2Coords,
      charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 2, withForces: false, optimize: false,
    });
    const boEthyne = runBondOrders(module);
    const ccEthyne = boEthyne.pairs.find(p => p.a === 0 && p.b === 1);
    assert.ok(ccEthyne, "C#C pair present");
    assert.ok(ccEthyne.wiberg > 2.85 && ccEthyne.wiberg < 3.15, `Ethyne def2-svp C#C Wiberg=${ccEthyne.wiberg}`);
    assert.ok(ccEthyne.mayer > 2.40 && ccEthyne.mayer < 3.15, `Ethyne def2-svp C#C Mayer=${ccEthyne.mayer}`);

    // C6H6 / def2-svp (PBE): all 6 aromatic C-C bonds ~ 1.40-1.48 and equal to < 1e-5
    const rCC = 1.397, rCH = 2.481;
    const benzZ = [6, 6, 6, 6, 6, 6, 1, 1, 1, 1, 1, 1];
    const benzXyz = [];
    for (let k = 0; k < 6; ++k) {
      const th = (k * Math.PI) / 3;
      benzXyz.push(rCC * Math.cos(th), rCC * Math.sin(th), 0);
    }
    for (let k = 0; k < 6; ++k) {
      const th = (k * Math.PI) / 3;
      benzXyz.push(rCH * Math.cos(th), rCH * Math.sin(th), 0);
    }
    execute(module, {
      numbers: benzZ, coordinates: benzXyz,
      charge: 0, multiplicity: 1, method: "rhf", basis: "def2-svp", withForces: false, optimize: false,
    });
    const boBenz = runBondOrders(module);
    const ccRing = [];
    for (let k = 0; k < 6; ++k) {
      const a = k, b = (k + 1) % 6;
      const lo = Math.min(a, b), hi = Math.max(a, b);
      const pair = boBenz.pairs.find(p => p.a === lo && p.b === hi);
      assert.ok(pair, `Benzene ring bond ${lo}-${hi} missing`);
      ccRing.push(pair.mayer);
    }
    const minCC = Math.min(...ccRing), maxCC = Math.max(...ccRing);
    assert.ok(minCC > 1.35 && maxCC < 1.52, `Benzene C-C Mayer=[${minCC}, ${maxCC}]`);
    assert.ok(maxCC - minCC < 1e-6, `Benzene C-C spread=${maxCC - minCC}`);
    console.log(`[Oracle 1 PASS] Bond Orders: H2=${boH2.pairs[0].mayer.toFixed(4)}, C2H4=${ccEthene.mayer.toFixed(3)}, C2H2=${ccEthyne.mayer.toFixed(3)}, C6H6=${minCC.toFixed(4)} (spread=${(maxCC - minCC).toExponential(1)})`);
  }

  // === ORACLE 2 & 3a: H2O/def2-svp Advanced Charges (Hirshfeld, ADCH, CHELPG, RESP) + QTAIM + Laplacian ===
  {
    const h2oZ = [8, 1, 1];
    const h2oXyz = [0, 0, 0, 0, 0.757, 0.586, 0, -0.757, 0.586];
    execute(module, {
      numbers: h2oZ, coordinates: h2oXyz,
      charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 2, withForces: false, optimize: false,
    });
    const ch = runAdvancedCharges(module);
    for (const key of ["hirshfeld", "adch", "chelpg", "resp"]) {
      const arr = ch[key];
      assert.equal(arr.length, 3, `${key} length`);
      const sum = arr.reduce((a, b) => a + b, 0);
      assert.ok(Math.abs(sum) < 1e-10, `${key} charge sum=${sum}`);
      assert.ok(arr[0] < -0.1, `${key} q(O)=${arr[0]}`);
      assert.ok(arr[1] > 0.05 && arr[2] > 0.05, `${key} q(H)=${arr[1]}, ${arr[2]}`);
      assert.ok(Math.abs(arr[1] - arr[2]) < 1e-5, `${key} H symmetry diff=${Math.abs(arr[1] - arr[2])}`);
    }
    assert.ok(ch.adchDipoleErrorDebye < 1e-8, `ADCH dipole error=${ch.adchDipoleErrorDebye} D`);
    assert.ok(ch.chelpgRrms < 0.15, `CHELPG RRMS=${ch.chelpgRrms}`);
    console.log(`[Oracle 2 PASS] H2O Charges: Hirshfeld(O)=${ch.hirshfeld[0].toFixed(3)}, ADCH(O)=${ch.adch[0].toFixed(3)} (dipErr=${ch.adchDipoleErrorDebye.toExponential(2)} D), CHELPG(O)=${ch.chelpg[0].toFixed(3)} (RRMS=${ch.chelpgRrms.toFixed(4)}), RESP(O)=${ch.resp[0].toFixed(3)}`);

    // QTAIM on H2O: 2 covalent O-H BCPs (nabla^2 rho < 0, rho ~ 0.34-0.38, H < 0, ||grad|| < 1e-8)
    const qtaimH2O = runQtaim(module);
    const ohBcps = qtaimH2O.criticalPoints.filter(cp => cp.kind === "BCP");
    assert.equal(ohBcps.length, 2, `H2O BCP count=${ohBcps.length}`);
    for (const bcp of ohBcps) {
      assert.ok(bcp.rho > 0.30 && bcp.rho < 0.42, `H2O BCP rho=${bcp.rho}`);
      assert.ok(bcp.laplacian < -1.0, `H2O BCP laplacian=${bcp.laplacian}`);
      assert.ok(bcp.energyH < 0, `H2O BCP H=${bcp.energyH}`);
      assert.ok(bcp.gradNorm < 1e-8, `H2O BCP gradNorm=${bcp.gradNorm}`);
      assert.ok(bcp.bondPathAngstrom.length >= 12, `H2O bond path length=${bcp.bondPathAngstrom.length}`);
    }

    // 2D Plane Laplacian (fieldKind = 5) in the YZ molecular plane of H2O: negative at O-H midpoint!
    const plane = buildPlaneSpec(h2oZ, h2oXyz, {preset: "yz", nx: 40, ny: 40});
    const lapVals = samplePlane(module, plane, 5, 0);
    const minLap = Math.min(...lapVals);
    const maxLap = Math.max(...lapVals);
    assert.ok(minLap < -1.0 && maxLap > 0.1, `H2O Laplacian plane range=[${minLap}, ${maxLap}]`);
    console.log(`[Oracle 3a PASS] H2O QTAIM: ${ohBcps.length} O-H BCPs (rho=${ohBcps[0].rho.toFixed(4)}, lap=${ohBcps[0].laplacian.toFixed(3)}, H=${ohBcps[0].energyH.toFixed(3)}, |grad|=${ohBcps[0].gradNorm.toExponential(1)}); 2D Laplacian min=${minLap.toFixed(2)}`);
  }

  // === ORACLE 3b & 4: Water Dimer (H2O)2/def2-svp QTAIM H-bond BCP + IGMH ===
  {
    const dimerZ = [8, 1, 1, 8, 1, 1];
    // Canonical hydrogen-bonded water dimer (O-O ~ 2.90 Å, linear O1-H1...O2 with H1...O2 ~ 1.93 Å).
    const dimerXyz = [
      -1.460,  0.000,  0.000,  // O1 (donor)
      -0.490,  0.000,  0.000,  // H1 (bridging H-bond donor)
      -1.780,  0.910,  0.000,  // H2 (free)
       1.440,  0.000,  0.000,  // O2 (acceptor)
       1.820, -0.450,  0.760,  // H3
       1.820, -0.450, -0.760,  // H4
    ];
    execute(module, {
      numbers: dimerZ, coordinates: dimerXyz,
      charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 2, withForces: false, optimize: false,
    });
    const qtaimDimer = runQtaim(module);
    const hbBcp = qtaimDimer.criticalPoints.find(
      cp => cp.kind === "BCP" && cp.laplacian > 0 &&
        ((cp.atomA === 1 && cp.atomB === 3) || (cp.atomA === 3 && cp.atomB === 1)),
    );
    assert.ok(hbBcp, `Intermolecular O...H H-bond BCP not found in ${JSON.stringify(qtaimDimer.criticalPoints.map(c => ({k: c.kind, a: c.atomA, b: c.atomB, rho: c.rho, lap: c.laplacian})))}`);
    assert.ok(hbBcp.rho > 0.015 && hbBcp.rho < 0.050, `H-bond BCP rho=${hbBcp.rho}`);
    assert.ok(hbBcp.laplacian > 0.04 && hbBcp.laplacian < 0.25, `H-bond BCP laplacian=${hbBcp.laplacian}`);
    assert.ok(hbBcp.espinosaHbKcalMol !== null && hbBcp.espinosaHbKcalMol < -2.0 && hbBcp.espinosaHbKcalMol > -12.0,
      `Espinosa E_HB=${hbBcp.espinosaHbKcalMol} kcal/mol`);
    assert.ok(hbBcp.bondPathAngstrom.length >= 12, "H-bond path traced");
    console.log(`[Oracle 3b PASS] Water Dimer QTAIM H-bond BCP: atoms ${hbBcp.atomA}-${hbBcp.atomB}, rho=${hbBcp.rho.toFixed(4)}, lap=${hbBcp.laplacian.toFixed(4)}, Espinosa E_HB=${hbBcp.espinosaHbKcalMol.toFixed(2)} kcal/mol`);

    // IGMH on Water Dimer
    const frag = autoDetectFragments(dimerZ, dimerXyz);
    assert.equal(frag.autoSplitByConnectivity, true);
    assert.deepEqual(Array.from(frag.flags), [1, 1, 1, 0, 0, 0]);
    const grid = igmhGridSpec(dimerXyz, frag.flags, 36);
    const igmh = sampleIgmh(module, frag.flags, grid);
    assert.ok(igmh.stats.maxDgInter > 0.02, `IGMH maxDgInter=${igmh.stats.maxDgInter}`);
    // Find location of peak dgInter and verify sign(lambda2)*rho < 0 (attractive blue H-bond).
    let peakIdx = 0;
    for (let i = 1; i < igmh.dgInter.length; ++i) {
      if (igmh.dgInter[i] > igmh.dgInter[peakIdx]) peakIdx = i;
    }
    assert.ok(igmh.signLambda2Rho[peakIdx] < -0.008, `IGMH peak sign(l2)*rho=${igmh.signLambda2Rho[peakIdx]}`);
    // Verify donor H (atom 1) and acceptor O (atom 3) are the top 2 atomic % contributors!
    const pct = igmh.stats.atomPercent;
    const ranked = pct.map((v, i) => ({i, v})).sort((a, b) => b.v - a.v);
    const top2 = new Set([ranked[0].i, ranked[1].i]);
    assert.ok(top2.has(1) && top2.has(3), `IGMH top-2 atoms should be {1(H1), 3(O2)}, got ${JSON.stringify(ranked)}`);
    assert.ok(pct[1] + pct[3] > 55.0, `IGMH H1+O2 contribution=${pct[1] + pct[3]}%`);
    const mesh = extractIgmhSurface(igmh, {dgIso: 0.008});
    assert.ok(mesh.vertexCount > 30, `IGMH 3D surface vertices=${mesh.vertexCount}`);
    console.log(`[Oracle 4 PASS] Water Dimer IGMH: max(dg^inter)=${igmh.stats.maxDgInter.toFixed(4)}, peak sign(l2)rho=${igmh.signLambda2Rho[peakIdx].toFixed(4)}, H1=${pct[1].toFixed(1)}%, O2=${pct[3].toFixed(1)}%, mesh=${mesh.vertexCount} verts`);
  }

  // === ORACLE 5: CDFT on H2CO (Formaldehyde) / def2-svp (Both FMO & Exact 3-State!) ===
  {
    const h2coJob = {
      numbers: [6, 8, 1, 1],
      coordinates: [
        0.000,  0.000, -0.530,  // C (atom 0)
        0.000,  0.000,  0.675,  // O (atom 1)
        0.000,  0.940, -1.115,  // H (atom 2)
        0.000, -0.940, -1.115,  // H (atom 3)
      ],
      charge: 0, multiplicity: 1, method: "pbe-rks", basis: "def2-svp", grid: 2, withForces: false, optimize: false,
    };
    const resN = execute(module, h2coJob);

    // 5a. Instant FMO CDFT
    const cdftFmo = runCdft(module, false);
    const sumFpFmo = cdftFmo.atoms.reduce((s, a) => s + a.fPlus, 0);
    const sumFmFmo = cdftFmo.atoms.reduce((s, a) => s + a.fMinus, 0);
    const sumDfFmo = cdftFmo.atoms.reduce((s, a) => s + a.dualDesc, 0);
    assert.ok(Math.abs(sumFpFmo - 1.0) < 1e-5, `FMO sum f+=${sumFpFmo}`);
    assert.ok(Math.abs(sumFmFmo - 1.0) < 1e-5, `FMO sum f-=${sumFmFmo}`);
    assert.ok(Math.abs(sumDfFmo) < 1e-5, `FMO sum df=${sumDfFmo}`);
    assert.equal(cdftFmo.topNucAttackAtom, 0, `FMO H2CO top nucleophilic attack site should be C(0), got ${cdftFmo.topNucAttackAtom}`);
    assert.equal(cdftFmo.topElecAttackAtom, 1, `FMO H2CO top electrophilic attack site should be O(1), got ${cdftFmo.topElecAttackAtom}`);
    assert.ok(cdftFmo.atoms[0].dualDesc > 0.1, `FMO H2CO Delta_f(C)=${cdftFmo.atoms[0].dualDesc}`);
    assert.ok(cdftFmo.atoms[1].dualDesc < -0.1, `FMO H2CO Delta_f(O)=${cdftFmo.atoms[1].dualDesc}`);

    // 5b. Exact 3-State Finite-Difference CDFT (N, N+1, N-1)
    const cdft3 = runCdft(module, true, h2coJob, resN.energy);
    assert.equal(cdft3.exact3State, true);
    const sumFp3 = cdft3.atoms.reduce((s, a) => s + a.fPlus, 0);
    const sumFm3 = cdft3.atoms.reduce((s, a) => s + a.fMinus, 0);
    const sumDf3 = cdft3.atoms.reduce((s, a) => s + a.dualDesc, 0);
    assert.ok(Math.abs(sumFp3 - 1.0) < 1e-4, `3-state sum f+=${sumFp3}`);
    assert.ok(Math.abs(sumFm3 - 1.0) < 1e-4, `3-state sum f-=${sumFm3}`);
    assert.ok(Math.abs(sumDf3) < 1e-4, `3-state sum df=${sumDf3}`);
    assert.equal(cdft3.topNucAttackAtom, 0, `3-state H2CO top nucleophilic attack site should be C(0), got ${cdft3.topNucAttackAtom}`);
    assert.equal(cdft3.topElecAttackAtom, 1, `3-state H2CO top electrophilic attack site should be O(1), got ${cdft3.topElecAttackAtom}`);
    assert.ok(cdft3.ipEv > 8.0 && cdft3.ipEv < 14.0, `H2CO vertical IP=${cdft3.ipEv} eV`);

    // 5c. 3D Dual Descriptor Cube (both FMO and 3-State)
    const cubeFmo = sampleDualDescriptor(module, {numbers: h2coJob.numbers, coordinates: h2coJob.coordinates}, false);
    const meshFmo = extractDualDescriptorSurface(cubeFmo, 0.004);
    assert.ok(meshFmo.positive.vertexCount > 20 && meshFmo.negative.vertexCount > 20,
      `FMO Dual Descriptor mesh: +${meshFmo.positive.vertexCount} / -${meshFmo.negative.vertexCount}`);
    const cube3 = sampleDualDescriptor(module, {numbers: h2coJob.numbers, coordinates: h2coJob.coordinates}, true);
    const mesh3 = extractDualDescriptorSurface(cube3, 0.004);
    assert.ok(mesh3.positive.vertexCount > 20 && mesh3.negative.vertexCount > 20,
      `3-state Dual Descriptor mesh: +${mesh3.positive.vertexCount} / -${mesh3.negative.vertexCount}`);
    console.log(`[Oracle 5 PASS] H2CO CDFT: FMO Df(C)=+${cdftFmo.atoms[0].dualDesc.toFixed(3)}, Df(O)=${cdftFmo.atoms[1].dualDesc.toFixed(3)}; 3-State IP=${cdft3.ipEv.toFixed(2)} eV, EA=${cdft3.eaEv.toFixed(2)} eV, Df(C)=+${cdft3.atoms[0].dualDesc.toFixed(3)}, Df(O)=${cdft3.atoms[1].dualDesc.toFixed(3)}, 3D mesh +${mesh3.positive.vertexCount}/-${mesh3.negative.vertexCount}`);
  }

  console.log("ALL 5 MULTIWFN-KILLER SCIENTIFIC ORACLES PASSED!");
} finally {
  module.PThread?.terminateAllThreads?.();
}
