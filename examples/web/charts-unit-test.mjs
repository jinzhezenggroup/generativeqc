import assert from "node:assert/strict";
import {
  ENERGY_UNITS,
  decodeShareHash,
  encodeShareHash,
  formatEnergy,
  homoLumoGapEv,
  renderConvergenceSvg,
  renderSpectrumSvg,
} from "./charts.mjs";

// 1. CODATA 2022 energy unit conversion and formatting.
assert.equal(formatEnergy(-1.0, "eh"), "-1.000000000");
assert.equal(formatEnergy(-1.0, "ev"), (-ENERGY_UNITS.ev.factor).toFixed(6));
assert.equal(formatEnergy(-1.0, "kcal"), (-ENERGY_UNITS.kcal.factor).toFixed(4));
assert.equal(formatEnergy(-1.0, "kj"), (-ENERGY_UNITS.kj.factor).toFixed(4));
assert.equal(formatEnergy(NaN, "eh"), "—");

// 2. HOMO-LUMO gap extraction for closed-shell and open-shell orbitals.
const rksGap = homoLumoGapEv({channels: [{occupied: 2, energies: [-1.0, -0.5, 0.25, 0.8]}]});
assert.ok(rksGap && Math.abs(rksGap.gapEv - 0.75 * ENERGY_UNITS.ev.factor) < 1e-9);
const uksGap = homoLumoGapEv({
  channels: [
    {occupied: 2, energies: [-1.0, -0.5, 0.3]},
    {occupied: 1, energies: [-0.9, -0.4, 0.5]},
  ],
});
assert.equal(uksGap.spin, 1);
assert.ok(Math.abs(uksGap.gapEv - 0.5 * ENERGY_UNITS.ev.factor) < 1e-9);
assert.equal(homoLumoGapEv({channels: [{occupied: 1, energies: [-0.5]}]}), null);

// 3. SVG convergence plots for SCF history and geometry optimizations.
const scfSvg = renderConvergenceSvg({
  optimized: false,
  diagnostics: {ks: {history: [[1, -75.1, null, 1e-1, 1e-1], [2, -75.22, 0.12, 1e-3, 1e-3], [3, -75.225, 0.005, 1e-6, 1e-6]]}},
});
assert.match(scfSvg, /^<svg class="conv-svg"/);
assert.match(scfSvg, /polyline/);
const optSvg = renderConvergenceSvg({
  optimized: true,
  diagnostics: {geometryEvaluations: [[-1.08, 0.2], [-1.11, 0.05], [-1.117, 1e-4]]},
});
assert.match(optSvg, /^<svg class="conv-svg"/);
assert.equal(renderConvergenceSvg({optimized: false, diagnostics: {}}), "");

// 4. Vibrational stick spectrum highlights imaginary modes and emits interactive data-mode-index.
const specSvg = renderSpectrumSvg([
  {frequencyCm1: -120.5},
  {frequencyCm1: 1620.3},
  {frequencyCm1: 3750.8},
], 1);
assert.match(specSvg, /^<svg class="spec-svg"/);
assert.match(specSvg, /data-mode-index="0"/);
assert.match(specSvg, /data-mode-index="1"/);
assert.match(specSvg, /120\.5i cm⁻¹/);
assert.match(specSvg, /no IR intensities/);
assert.doesNotMatch(specSvg, /km\/mol/);
assert.equal(renderSpectrumSvg([]), "");

// 4b. Broadened IR spectrum renders Lorentzian envelope, km/mol tooltips, and transmittance view.
const irSvg = renderSpectrumSvg([
  {frequencyCm1: 1620.3, irIntensityKmMol: 74.5},
  {frequencyCm1: 3750.8, irIntensityKmMol: 42.1},
], 0, {fwhm: 40, transmittance: false});
assert.match(irSvg, /<polyline /);
assert.match(irSvg, /74\.5 km\/mol/);
const irTransSvg = renderSpectrumSvg([
  {frequencyCm1: 1620.3, irIntensityKmMol: 74.5},
], 0, {fwhm: 30, transmittance: true});
assert.match(irTransSvg, /T ↓/);

// 5. Local URL hash share encode/decode roundtrip and size bound.
const sample = {
  xyz: "3\nWater\nO 0 0.1173 0\nH -0.7572 -0.4692 0\nH 0.7572 -0.4692 0\n",
  charge: 0,
  multiplicity: 1,
  method: "b3lyp",
  basis: "def2-svp",
  grid: 4,
};
const hash = encodeShareHash(sample);
assert.ok(hash && hash.startsWith("#s="));
assert.deepEqual(decodeShareHash(hash), sample);
assert.equal(decodeShareHash("#s=not-valid-base64!!!"), null);
assert.equal(encodeShareHash({...sample, xyz: "H 0 0 0\n".repeat(1000)}), null);

console.log("Web workbench charts & share-hash unit tests passed.");
