import assert from "node:assert/strict";
import {
  chargeColorHex,
  convolveIrSpectrum,
  deduplicateVertices,
  defaultEspRange,
  espColorRgb,
  mapEspToVertexColors,
} from "./properties.mjs";

// 1. GaussView 5-stop rainbow ESP colormap: red (negative) -> green (neutral) -> blue (positive).
const neg = espColorRgb(-0.05, -0.05, 0.05);
const mid = espColorRgb(0.0, -0.05, 0.05);
const pos = espColorRgb(0.05, -0.05, 0.05);
assert.ok(neg[0] > 0.8 && neg[2] < 0.3, `negative ESP should be red: ${neg}`);
assert.ok(mid[1] > 0.65 && mid[0] < 0.4 && mid[2] < 0.5, `neutral ESP should be green: ${mid}`);
assert.ok(pos[2] > 0.8 && pos[0] < 0.3, `positive ESP should be blue: ${pos}`);
assert.deepEqual(espColorRgb(-1.0, -0.05, 0.05), neg, "values below min clamp to red");
assert.deepEqual(espColorRgb(1.0, -0.05, 0.05), pos, "values above max clamp to blue");

// 2. Partial-charge atom coloring.
assert.equal(chargeColorHex(0, 0.5), "#e4ebe7");
assert.match(chargeColorHex(-0.6, 0.5), /^#[0-9a-f]{6}$/);
assert.match(chargeColorHex(0.6, 0.5), /^#[0-9a-f]{6}$/);
assert.notEqual(chargeColorHex(-0.4, 0.5), chargeColorHex(0.4, 0.5));

// 3. Robust symmetric ESP range estimation ignores single extreme outliers.
const sampleEsp = Float64Array.from({length: 100}, (_, i) => (i < 98 ? -0.04 + 0.08 * (i / 97) : 5.0));
const range = defaultEspRange(sampleEsp);
assert.equal(range.min, -range.max);
assert.ok(range.max >= 0.04 && range.max <= 0.1, `expected robust p98 bound, got ${range.max}`);

// 4. Vertex deduplication and vertex-color expansion roundtrip.
const positions = new Float32Array([
  0, 0, 0,
  1, 0, 0,
  0, 0, 0, // duplicate of vertex 0
  0, 1, 0,
  1, 0, 0, // duplicate of vertex 1
]);
const {uniquePositions, indexOf} = deduplicateVertices(positions);
assert.equal(uniquePositions.length, 9);
assert.deepEqual(Array.from(indexOf), [0, 1, 0, 2, 1]);
const vColors = mapEspToVertexColors(new Float64Array([-0.05, 0.0, 0.05]), indexOf, -0.05, 0.05);
assert.equal(vColors.length, 15);
// Duplicate vertices 0 and 2 must receive identical red RGB.
assert.equal(vColors[0], vColors[6]);
assert.equal(vColors[1], vColors[7]);
assert.equal(vColors[2], vColors[8]);

// 5. Lorentzian-broadened IR spectrum convolution.
const curve = convolveIrSpectrum([
  {frequencyCm1: -50, irIntensityKmMol: 20}, // imaginary mode ignored in IR envelope
  {frequencyCm1: 1600, irIntensityKmMol: 75},
  {frequencyCm1: 3750, irIntensityKmMol: 50},
], {fwhm: 40, minCm1: 0, maxCm1: 4000, points: 401});
assert.ok(curve && curve.xs.length === 401 && curve.ys.length === 401);
// At 1600 cm^-1 (index 160), peak should be ~75 km/mol (plus tiny wing from 3750).
assert.ok(Math.abs(curve.ys[160] - 75) < 0.2, `1600 cm^-1 peak = ${curve.ys[160]}`);
// At 3750 cm^-1 (index 375), peak should be ~50 km/mol.
assert.ok(Math.abs(curve.ys[375] - 50) < 0.2, `3750 cm^-1 peak = ${curve.ys[375]}`);
assert.equal(convolveIrSpectrum([{frequencyCm1: 1600}]), null);

console.log("Web workbench P0 electronic-property helper unit tests passed.");
