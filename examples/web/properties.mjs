/** Pure, zero-dependency electronic-property visualization helpers for the
 * GenerativeQC browser workbench:
 * - GaussView-style 5-stop rainbow ESP colormap (red negative -> green neutral -> blue positive)
 * - Partial-charge atom coloring (red negative -> off-white neutral -> blue positive)
 * - Spatial vertex deduplication for fast analytic ESP evaluation on isosurface meshes
 * - Lorentzian-broadened IR absorption / transmittance curve generation
 */

const ESP_STOPS = [
  [0.00, [0.88, 0.22, 0.19]], // rich red (electron-rich / negative V)
  [0.25, [0.95, 0.80, 0.22]], // warm yellow
  [0.50, [0.24, 0.74, 0.42]], // emerald green (neutral)
  [0.75, [0.22, 0.67, 0.91]], // cyan-sky
  [1.00, [0.18, 0.36, 0.89]], // deep blue (electron-poor / positive V)
];

/** Map an ESP scalar value to normalized [r, g, b] in [0, 1] using a 5-stop rainbow scale. */
export function espColorRgb(value, minVal = -0.05, maxVal = 0.05) {
  if (!Number.isFinite(value)) return [0.55, 0.58, 0.60];
  const span = maxVal - minVal;
  const t = span > 1e-12 ? Math.max(0, Math.min(1, (value - minVal) / span)) : 0.5;
  for (let i = 1; i < ESP_STOPS.length; ++i) {
    const [t0, c0] = ESP_STOPS[i - 1];
    const [t1, c1] = ESP_STOPS[i];
    if (t <= t1 || i === ESP_STOPS.length - 1) {
      const f = t1 > t0 ? (t - t0) / (t1 - t0) : 0;
      return [
        c0[0] + f * (c1[0] - c0[0]),
        c0[1] + f * (c1[1] - c0[1]),
        c0[2] + f * (c1[2] - c0[2]),
      ];
    }
  }
  return ESP_STOPS[ESP_STOPS.length - 1][1];
}

/** Map a partial atomic charge q to a crisp hex color (negative=red, neutral=light gray, positive=blue). */
export function chargeColorHex(charge, maxAbs = 0.5) {
  if (!Number.isFinite(charge)) return "#b5a5d4";
  const bound = Math.max(maxAbs, 0.05);
  const t = Math.max(-1, Math.min(1, charge / bound));
  // Neutral is soft warm light gray (#e4ebe7); negative blends toward #e0463a, positive toward #366be6.
  const base = [228, 235, 231];
  const target = t < 0 ? [224, 70, 58] : [54, 107, 230];
  const a = Math.abs(t);
  const ch = base.map((b, idx) => Math.round(b + a * (target[idx] - b)));
  return `#${ch.map(v => v.toString(16).padStart(2, "0")).join("")}`;
}

/** Choose a symmetric ESP display range [-bound, +bound] (in a.u.) using the 98th percentile of |V|. */
export function defaultEspRange(values) {
  const mags = [];
  for (let i = 0; i < values.length; ++i) {
    const v = values[i];
    if (Number.isFinite(v)) mags.push(Math.abs(v));
  }
  if (!mags.length) return {min: -0.05, max: 0.05};
  mags.sort((a, b) => a - b);
  const p98 = mags[Math.min(mags.length - 1, Math.floor(0.98 * (mags.length - 1)))];
  // Round up cleanly to 2 significant digits with a floor of 0.01 a.u.
  const raw = Math.max(0.01, p98);
  const exp = Math.pow(10, Math.floor(Math.log10(raw)) - 1);
  const bound = Math.ceil(raw / exp) * exp;
  return {min: -bound, max: bound};
}

/** Deduplicate marching-cubes triangle soup vertices before exact analytic ESP evaluation.
 * Quantizes to 1e-4 Å (~0.0002 Bohr), cutting point count ~5-6x with negligible spatial error. */
export function deduplicateVertices(positions) {
  const vertexCount = Math.floor(positions.length / 3);
  const indexOf = new Uint32Array(vertexCount);
  const unique = [];
  const table = new Map();
  for (let i = 0; i < vertexCount; ++i) {
    const x = positions[3 * i];
    const y = positions[3 * i + 1];
    const z = positions[3 * i + 2];
    const key = `${Math.round(x * 1e4)},${Math.round(y * 1e4)},${Math.round(z * 1e4)}`;
    let uid = table.get(key);
    if (uid === undefined) {
      uid = unique.length / 3;
      table.set(key, uid);
      unique.push(x, y, z);
    }
    indexOf[i] = uid;
  }
  return {uniquePositions: new Float64Array(unique), indexOf};
}

/** Expand deduplicated scalar values back to triangle-soup vertex colors (Float32Array RGB). */
export function mapEspToVertexColors(uniqueValues, indexOf, minVal, maxVal) {
  const colors = new Float32Array(indexOf.length * 3);
  for (let i = 0; i < indexOf.length; ++i) {
    const [r, g, b] = espColorRgb(uniqueValues[indexOf[i]], minVal, maxVal);
    colors[3 * i] = r;
    colors[3 * i + 1] = g;
    colors[3 * i + 2] = b;
  }
  return colors;
}

/** Build a Lorentzian-broadened IR absorption curve from harmonic modes with irIntensityKmMol.
 * Only positive (real) vibrational frequencies contribute to the IR envelope. */
export function convolveIrSpectrum(modes, {fwhm = 40, minCm1 = 0, maxCm1 = 4000, points = 240} = {}) {
  if (!Array.isArray(modes) || !modes.length) return null;
  const activeModes = modes.filter(
    mode => Number.isFinite(mode.frequencyCm1) && mode.frequencyCm1 > 0 &&
      Number.isFinite(mode.irIntensityKmMol) && mode.irIntensityKmMol >= 0,
  );
  if (!activeModes.length) return null;
  const gamma = Math.max(2, fwhm) / 2;
  const gamma2 = gamma * gamma;
  const xs = new Float64Array(points);
  const ys = new Float64Array(points);
  const span = Math.max(maxCm1 - minCm1, 1);
  let maxY = 0;
  for (let i = 0; i < points; ++i) {
    const nu = minCm1 + (i / (points - 1)) * span;
    xs[i] = nu;
    let sum = 0;
    for (let m = 0; m < activeModes.length; ++m) {
      const df = nu - activeModes[m].frequencyCm1;
      // Peak-normalized Lorentzian so each isolated mode reaches its km/mol height cleanly.
      sum += activeModes[m].irIntensityKmMol * (gamma2 / (df * df + gamma2));
    }
    ys[i] = sum;
    if (sum > maxY) maxY = sum;
  }
  return {xs, ys, maxY};
}
