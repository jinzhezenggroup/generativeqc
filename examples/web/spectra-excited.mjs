/** First-principles spectroscopy broadening & SVG rendering engine for
 * TD-DFT UV-Vis, ECD circular dichroism, Raman scattering, and NMR chemical shift spectra.
 * Pure ES module with zero DOM dependencies so it runs identically in browser and Node unit tests.
 */

const EV_TO_CM1 = 8065.54429;
const EV_NM_PRODUCT = 1239.8419843320026;
// Standard Gaussian/Multiwfn molar absorptivity prefactor:
//   eps(nu) [L mol^-1 cm^-1] = (1.3062974e8 / sigma_cm1) * f * exp(-((nu - nu_i)/sigma_cm1)^2)
const UV_EPS_PREFACTOR = 1.3062974e8;
// Standard Rosenfeld ECD prefactor:
//   Delta_eps(E) [L mol^-1 cm^-1] = (R_cgs40 / (22.97 * sqrt(pi) * sigma_eV)) * E_i * exp(-((E - E_i)/sigma_eV)^2)
const ECD_PREFACTOR = 1.0 / (22.97 * Math.sqrt(Math.PI));

export const NMR_NUCLEI = [
  {id: "1H", z: 1, label: "¹H", defaultFwhm: 0.15, unit: "ppm"},
  {id: "13C", z: 6, label: "¹³C", defaultFwhm: 1.2, unit: "ppm"},
  {id: "15N", z: 7, label: "¹⁵N", defaultFwhm: 2.0, unit: "ppm"},
  {id: "19F", z: 9, label: "¹⁹F", defaultFwhm: 1.5, unit: "ppm"},
  {id: "31P", z: 15, label: "³¹P", defaultFwhm: 1.5, unit: "ppm"},
];

function escapeXml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

/** Format a canonical MO index relative to HOMO / LUMO (e.g. "HOMO-1", "HOMO", "LUMO", "LUMO+2"). */
export function formatMoOffset(index, nocc, isVirtual = false) {
  if (!isVirtual) {
    const diff = (nocc - 1) - index;
    return diff === 0 ? "HOMO" : `HOMO−${diff}`;
  }
  return index === 0 ? "LUMO" : `LUMO+${index}`;
}

/** Format dominant single-excitation components for an excited-state table row. */
export function formatTransitionSummary(transitions, nocc, maxItems = 2) {
  if (!Array.isArray(transitions) || !transitions.length) return "—";
  return transitions
    .slice(0, maxItems)
    .map(t => {
      const from = formatMoOffset(t.occ, nocc, false);
      const to = formatMoOffset(t.virt, nocc, true);
      const pct = Math.round((t.weight ?? 0) * 1000) / 10;
      return `${from} → ${to} (${pct.toFixed(1)}%)`;
    })
    .join(", ");
}

/** Return the list of supported NMR nuclei present in an NMR result's atom list. */
export function availableNmrNuclei(atoms) {
  if (!Array.isArray(atoms) || !atoms.length) return [];
  const presentZ = new Set(atoms.map(a => a.atomicNumber));
  return NMR_NUCLEI.filter(n => presentZ.has(n.z));
}

/** Compute broadened UV-Vis absorption spectrum (molar absorptivity eps in L mol^-1 cm^-1). */
export function computeUvVisCurve(states, options = {}) {
  const fwhmEv = Number.isFinite(options.fwhmEv) && options.fwhmEv > 0 ? options.fwhmEv : 0.4;
  const xAxis = options.xAxis === "ev" ? "ev" : "nm";
  const lineShape = options.lineShape === "lorentzian" ? "lorentzian" : "gaussian";
  const points = Math.max(64, Math.min(800, Number(options.points) || 320));

  const valid = (Array.isArray(states) ? states : []).filter(
    s => Number.isFinite(s.energyEv) && s.energyEv > 0.05 && Number.isFinite(s.oscillatorStrength),
  );
  if (!valid.length) {
    return {xs: [], ys: [], sticks: [], xMin: xAxis === "nm" ? 120 : 1, xMax: xAxis === "nm" ? 500 : 12, yMax: 1, xAxis};
  }

  let xMin, xMax;
  if (xAxis === "ev") {
    const es = valid.map(s => s.energyEv);
    xMin = Number.isFinite(options.xMin) ? options.xMin : Math.max(0.5, Math.floor((Math.min(...es) - 1.5 * fwhmEv) * 2) / 2);
    xMax = Number.isFinite(options.xMax) ? options.xMax : Math.ceil((Math.max(...es) + 1.5 * fwhmEv) * 2) / 2;
  } else {
    const nms = valid.map(s => s.wavelengthNm > 0 ? s.wavelengthNm : EV_NM_PRODUCT / s.energyEv);
    xMin = Number.isFinite(options.xMin) ? options.xMin : Math.max(50, Math.floor((Math.min(...nms) - 40) / 10) * 10);
    xMax = Number.isFinite(options.xMax) ? options.xMax : Math.min(1200, Math.ceil((Math.max(...nms) + 80) / 10) * 10);
  }
  if (xMax <= xMin + 1e-6) xMax = xMin + (xAxis === "nm" ? 100 : 4);

  const sigmaEv = fwhmEv / (2 * Math.sqrt(Math.LN2));
  const sigmaCm1 = sigmaEv * EV_TO_CM1;
  const halfFwhmEv = 0.5 * fwhmEv;
  const halfFwhmCm1 = halfFwhmEv * EV_TO_CM1;

  const xs = new Float64Array(points);
  const ys = new Float64Array(points);
  let yMax = 0;
  for (let i = 0; i < points; ++i) {
    const x = xMin + (i / (points - 1)) * (xMax - xMin);
    xs[i] = x;
    const eAtX = xAxis === "ev" ? x : EV_NM_PRODUCT / Math.max(x, 1e-3);
    let eps = 0;
    for (const s of valid) {
      const f = Math.max(0, s.oscillatorStrength);
      if (f <= 0) continue;
      const de = eAtX - s.energyEv;
      if (lineShape === "lorentzian") {
        const g2 = halfFwhmEv * halfFwhmEv;
        eps += (UV_EPS_PREFACTOR / (Math.sqrt(Math.PI) * halfFwhmCm1)) * f * (g2 / (de * de + g2));
      } else {
        const u = de / sigmaEv;
        if (u * u < 40) eps += (UV_EPS_PREFACTOR / sigmaCm1) * f * Math.exp(-u * u);
      }
    }
    ys[i] = eps;
    if (eps > yMax) yMax = eps;
  }

  const sticks = valid.map(s => ({
    index: s.index,
    x: xAxis === "ev" ? s.energyEv : (s.wavelengthNm > 0 ? s.wavelengthNm : EV_NM_PRODUCT / s.energyEv),
    f: Math.max(0, s.oscillatorStrength),
    energyEv: s.energyEv,
    wavelengthNm: s.wavelengthNm,
  }));
  return {xs, ys, sticks, xMin, xMax, yMax: Math.max(yMax, 1e-6), xAxis};
}

/** Compute broadened ECD circular dichroism spectrum (Delta_eps in L mol^-1 cm^-1). */
export function computeEcdCurve(states, options = {}) {
  const fwhmEv = Number.isFinite(options.fwhmEv) && options.fwhmEv > 0 ? options.fwhmEv : 0.4;
  const xAxis = options.xAxis === "ev" ? "ev" : "nm";
  const points = Math.max(64, Math.min(800, Number(options.points) || 320));
  const valid = (Array.isArray(states) ? states : []).filter(
    s => Number.isFinite(s.energyEv) && s.energyEv > 0.05 && Number.isFinite(s.rotatoryStrengthCgs40),
  );
  if (!valid.length) {
    return {xs: [], ys: [], sticks: [], xMin: xAxis === "nm" ? 120 : 1, xMax: xAxis === "nm" ? 500 : 12, yAbsMax: 1, xAxis};
  }

  const uvRange = computeUvVisCurve(valid, {fwhmEv, xAxis, xMin: options.xMin, xMax: options.xMax, points: 64});
  const xMin = uvRange.xMin;
  const xMax = uvRange.xMax;
  const sigmaEv = fwhmEv / (2 * Math.sqrt(Math.LN2));

  const xs = new Float64Array(points);
  const ys = new Float64Array(points);
  let yAbsMax = 0;
  for (let i = 0; i < points; ++i) {
    const x = xMin + (i / (points - 1)) * (xMax - xMin);
    xs[i] = x;
    const eAtX = xAxis === "ev" ? x : EV_NM_PRODUCT / Math.max(x, 1e-3);
    let de_val = 0;
    for (const s of valid) {
      const r = s.rotatoryStrengthCgs40;
      if (r === 0) continue;
      const u = (eAtX - s.energyEv) / sigmaEv;
      if (u * u < 40) {
        de_val += (ECD_PREFACTOR * r * s.energyEv / sigmaEv) * Math.exp(-u * u);
      }
    }
    ys[i] = de_val;
    if (Math.abs(de_val) > yAbsMax) yAbsMax = Math.abs(de_val);
  }
  const sticks = valid.map(s => ({
    index: s.index,
    x: xAxis === "ev" ? s.energyEv : (s.wavelengthNm > 0 ? s.wavelengthNm : EV_NM_PRODUCT / s.energyEv),
    rotatory: s.rotatoryStrengthCgs40,
    energyEv: s.energyEv,
    wavelengthNm: s.wavelengthNm,
  }));
  return {xs, ys, sticks, xMin, xMax, yAbsMax: Math.max(yAbsMax, 1e-6), xAxis};
}

/** Compute Lorentzian-broadened Raman scattering spectrum (Ang^4 / amu vs cm^-1). */
export function computeRamanCurve(modes, options = {}) {
  const fwhm = Number.isFinite(options.fwhmCm1) && options.fwhmCm1 > 0 ? options.fwhmCm1 : 30;
  const points = Math.max(64, Math.min(800, Number(options.points) || 280));
  const valid = (Array.isArray(modes) ? modes : []).filter(
    m => Number.isFinite(m.frequencyCm1) && m.frequencyCm1 > 0 && Number.isFinite(m.ramanActivityAng4Amu),
  );
  if (!valid.length) return {xs: [], ys: [], xMin: 0, xMax: 4000, yMax: 1};
  const xMin = Number.isFinite(options.xMin) ? options.xMin : 0;
  const xMax = Number.isFinite(options.xMax)
    ? options.xMax
    : Math.max(400, Math.ceil((Math.max(...valid.map(m => m.frequencyCm1)) + 120) / 100) * 100);
  const gamma = 0.5 * fwhm;
  const g2 = gamma * gamma;
  const xs = new Float64Array(points);
  const ys = new Float64Array(points);
  let yMax = 0;
  for (let i = 0; i < points; ++i) {
    const x = xMin + (i / (points - 1)) * (xMax - xMin);
    xs[i] = x;
    let total = 0;
    for (const m of valid) {
      const df = x - m.frequencyCm1;
      total += Math.max(0, m.ramanActivityAng4Amu) * (g2 / (df * df + g2));
    }
    ys[i] = total;
    if (total > yMax) yMax = total;
  }
  return {xs, ys, xMin, xMax, yMax: Math.max(yMax, 1e-6)};
}

/** Compute Lorentzian-broadened NMR chemical shift (or absolute shielding) spectrum with
 * authentic IUPAC reversed x-axis (high ppm downfield on left, low ppm upfield on right). */
export function computeNmrCurve(atoms, options = {}) {
  const nucleusSpec = NMR_NUCLEI.find(n => n.id === options.nucleus) ?? NMR_NUCLEI[0];
  const useShift = options.useShift !== false;
  const points = Math.max(64, Math.min(800, Number(options.points) || 320));
  const filtered = (Array.isArray(atoms) ? atoms : []).filter(a => a.atomicNumber === nucleusSpec.z);
  const peaks = filtered
    .map(a => ({
      atomIndex: a.atomIndex,
      value: useShift && Number.isFinite(a.shiftPpm) ? a.shiftPpm : a.isotropicPpm,
      isotropicPpm: a.isotropicPpm,
      shiftPpm: a.shiftPpm,
    }))
    .filter(p => Number.isFinite(p.value));
  if (!peaks.length) {
    return {xs: [], ys: [], peaks: [], xMin: 0, xMax: 12, yMax: 1, nucleus: nucleusSpec, useShift};
  }
  const fwhm = Number.isFinite(options.fwhmPpm) && options.fwhmPpm > 0
    ? options.fwhmPpm
    : nucleusSpec.defaultFwhm;
  const vals = peaks.map(p => p.value);
  const lo = Math.min(...vals);
  const hi = Math.max(...vals);
  const pad = Math.max(fwhm * 8, (hi - lo) * 0.18, nucleusSpec.z === 1 ? 1.5 : 15.0);
  const xMin = Number.isFinite(options.xMin) ? options.xMin : Math.floor((lo - pad) * 10) / 10;
  const xMax = Number.isFinite(options.xMax) ? options.xMax : Math.ceil((hi + pad) * 10) / 10;

  const gamma = 0.5 * fwhm;
  const g2 = gamma * gamma;
  const xs = new Float64Array(points);
  const ys = new Float64Array(points);
  let yMax = 0;
  for (let i = 0; i < points; ++i) {
    // Reversed axis: i=0 -> xMax (downfield left), i=points-1 -> xMin (upfield right).
    const x = xMax - (i / (points - 1)) * (xMax - xMin);
    xs[i] = x;
    let total = 0;
    for (const p of peaks) {
      const dx = x - p.value;
      total += g2 / (dx * dx + g2);
    }
    ys[i] = total;
    if (total > yMax) yMax = total;
  }
  return {xs, ys, peaks, xMin, xMax, yMax: Math.max(yMax, 1e-6), nucleus: nucleusSpec, useShift};
}

/** Render interactive UV-Vis spectrum SVG with broadened absorption envelope + clickable sticks. */
export function renderUvVisSvg(data, labels = {}) {
  if (!data || !data.xs?.length) return "";
  const width = 460, height = 152, padL = 52, padR = 16, padT = 18, padB = 24;
  const plotW = width - padL - padR, plotH = height - padT - padB;
  const span = Math.max(data.xMax - data.xMin, 1e-6);
  const xAt = x => padL + ((x - data.xMin) / span) * plotW;
  const yAt = y => padT + plotH - (y / data.yMax) * plotH;
  const baseY = padT + plotH;

  const pts = [];
  for (let i = 0; i < data.xs.length; ++i) {
    pts.push(`${xAt(data.xs[i]).toFixed(1)},${yAt(data.ys[i]).toFixed(1)}`);
  }
  const areaPts = `${padL.toFixed(1)},${baseY.toFixed(1)} ${pts.join(" ")} ${(padL + plotW).toFixed(1)},${baseY.toFixed(1)}`;
  const maxF = Math.max(1e-6, ...data.sticks.map(s => s.f));
  const sticks = data.sticks.map(s => {
    const x = xAt(s.x);
    if (x < padL - 2 || x > padL + plotW + 2) return "";
    const tipY = padT + plotH - (s.f / maxF) * plotH * 0.9;
    const tip = `S${s.index}: ${s.energyEv.toFixed(2)} eV (${s.wavelengthNm.toFixed(1)} nm) · f = ${s.f.toFixed(4)}`;
    return `<g class="spec-stick" data-state-index="${s.index - 1}" tabindex="0" role="button" aria-label="${escapeXml(tip)}">` +
      `<title>${escapeXml(tip)}</title>` +
      `<line x1="${x.toFixed(1)}" y1="${tipY.toFixed(1)}" x2="${x.toFixed(1)}" y2="${baseY.toFixed(1)}" stroke="var(--chart-secondary, #a8621c)" stroke-width="1.8" stroke-linecap="round"/>` +
      `</g>`;
  }).join("");

  const yMaxLabel = data.yMax >= 1000 ? `${(data.yMax / 1000).toFixed(1)}k` : data.yMax.toFixed(0);
  const xUnit = data.xAxis === "ev" ? "eV" : "nm";
  const title = escapeXml(labels.title ?? "UV-Vis ε (L·mol⁻¹·cm⁻¹)");
  const aria = escapeXml(labels.aria ?? "TD-DFT UV-Vis absorption spectrum");
  return [
    `<svg class="spec-svg" viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${aria}">`,
    `<line x1="${padL}" y1="${baseY}" x2="${padL + plotW}" y2="${baseY}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>`,
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${baseY}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>`,
    `<polygon fill="var(--chart-fill, #23634f1e)" points="${areaPts}"/>`,
    `<polyline fill="none" stroke="var(--chart-primary, #1d5b47)" stroke-width="1.8" stroke-linejoin="round" points="${pts.join(" ")}"/>`,
    sticks,
    `<text x="${padL}" y="12" font-size="9.5" font-weight="600" fill="var(--chart-primary, #1d5b47)">${title}</text>`,
    `<text x="${padL - 5}" y="${padT + 4}" text-anchor="end" font-size="8.5" fill="var(--chart-muted, #52645e)">${yMaxLabel}</text>`,
    `<text x="${padL - 5}" y="${baseY}" text-anchor="end" font-size="8.5" fill="var(--chart-muted, #52645e)">0</text>`,
    `<text x="${padL}" y="${height - 6}" font-size="9" fill="var(--chart-muted, #52645e)">${data.xMin.toFixed(data.xAxis === "ev" ? 1 : 0)} ${xUnit}</text>`,
    `<text x="${padL + plotW / 2}" y="${height - 6}" text-anchor="middle" font-size="9" fill="var(--chart-muted, #52645e)">${((data.xMin + data.xMax) / 2).toFixed(data.xAxis === "ev" ? 1 : 0)} ${xUnit}</text>`,
    `<text x="${padL + plotW}" y="${height - 6}" text-anchor="end" font-size="9" fill="var(--chart-muted, #52645e)">${data.xMax.toFixed(data.xAxis === "ev" ? 1 : 0)} ${xUnit}</text>`,
    `</svg>`,
  ].join("");
}

/** Render signed ECD circular dichroism SVG (Delta_eps positive/negative lobes + zero baseline). */
export function renderEcdSvg(data, labels = {}) {
  if (!data || !data.xs?.length) return "";
  const width = 460, height = 152, padL = 52, padR = 16, padT = 18, padB = 24;
  const plotW = width - padL - padR, plotH = height - padT - padB;
  const span = Math.max(data.xMax - data.xMin, 1e-6);
  const midY = padT + plotH * 0.5;
  const xAt = x => padL + ((x - data.xMin) / span) * plotW;
  const yAt = y => midY - (y / data.yAbsMax) * (plotH * 0.46);

  const pts = [];
  for (let i = 0; i < data.xs.length; ++i) {
    pts.push(`${xAt(data.xs[i]).toFixed(1)},${yAt(data.ys[i]).toFixed(1)}`);
  }
  const maxR = Math.max(1e-6, ...data.sticks.map(s => Math.abs(s.rotatory)));
  const sticks = data.sticks.map(s => {
    const x = xAt(s.x);
    if (x < padL - 2 || x > padL + plotW + 2) return "";
    const tipY = midY - (s.rotatory / maxR) * (plotH * 0.44);
    const col = s.rotatory >= 0 ? "#2563eb" : "#dc2626";
    const tip = `S${s.index}: ${s.energyEv.toFixed(2)} eV · R = ${s.rotatory.toFixed(2)} ×10⁻⁴⁰ cgs`;
    return `<g class="spec-stick" data-state-index="${s.index - 1}"><title>${escapeXml(tip)}</title>` +
      `<line x1="${x.toFixed(1)}" y1="${tipY.toFixed(1)}" x2="${x.toFixed(1)}" y2="${midY.toFixed(1)}" stroke="${col}" stroke-width="1.8" stroke-linecap="round"/></g>`;
  }).join("");

  const xUnit = data.xAxis === "ev" ? "eV" : "nm";
  const boundLabel = data.yAbsMax >= 100 ? data.yAbsMax.toFixed(0) : data.yAbsMax.toFixed(2);
  const title = escapeXml(labels.title ?? "ECD Δε (L·mol⁻¹·cm⁻¹)");
  const aria = escapeXml(labels.aria ?? "TD-DFT ECD circular dichroism spectrum");
  return [
    `<svg class="spec-svg" viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${aria}">`,
    `<line x1="${padL}" y1="${midY.toFixed(1)}" x2="${padL + plotW}" y2="${midY.toFixed(1)}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1" stroke-dasharray="3 2"/>`,
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>`,
    `<polyline fill="none" stroke="var(--chart-primary, #1d5b47)" stroke-width="1.8" stroke-linejoin="round" points="${pts.join(" ")}"/>`,
    sticks,
    `<text x="${padL}" y="12" font-size="9.5" font-weight="600" fill="var(--chart-primary, #1d5b47)">${title}</text>`,
    `<text x="${padL - 5}" y="${padT + 6}" text-anchor="end" font-size="8.5" fill="#2563eb">+${boundLabel}</text>`,
    `<text x="${padL - 5}" y="${(midY + 3).toFixed(1)}" text-anchor="end" font-size="8.5" fill="var(--chart-muted, #52645e)">0</text>`,
    `<text x="${padL - 5}" y="${padT + plotH}" text-anchor="end" font-size="8.5" fill="#dc2626">−${boundLabel}</text>`,
    `<text x="${padL}" y="${height - 6}" font-size="9" fill="var(--chart-muted, #52645e)">${data.xMin.toFixed(data.xAxis === "ev" ? 1 : 0)} ${xUnit}</text>`,
    `<text x="${padL + plotW}" y="${height - 6}" text-anchor="end" font-size="9" fill="var(--chart-muted, #52645e)">${data.xMax.toFixed(data.xAxis === "ev" ? 1 : 0)} ${xUnit}</text>`,
    `</svg>`,
  ].join("");
}

/** Render broadened Raman scattering activity SVG (Å⁴/amu vs cm⁻¹) alongside clickable sticks. */
export function renderRamanSvg(modes, activeIndex = 0, labels = {}) {
  if (!Array.isArray(modes) || !modes.length) return "";
  const curve = computeRamanCurve(modes, {fwhmCm1: labels.fwhm ?? 30});
  if (!curve.xs.length) return "";
  const width = 460, height = 128, padL = 46, padR = 16, padT = 16, padB = 22;
  const plotW = width - padL - padR, plotH = height - padT - padB;
  const span = Math.max(curve.xMax - curve.xMin, 1);
  const baseY = padT + plotH;
  const xAt = f => padL + ((f - curve.xMin) / span) * plotW;
  const peakScale = Math.max(curve.yMax, ...modes.map(m => Number.isFinite(m.ramanActivityAng4Amu) ? m.ramanActivityAng4Amu : 0), 1e-6);

  const pts = [];
  for (let i = 0; i < curve.xs.length; ++i) {
    const y = baseY - (curve.ys[i] / peakScale) * plotH;
    pts.push(`${xAt(curve.xs[i]).toFixed(1)},${y.toFixed(1)}`);
  }
  const areaPts = `${padL.toFixed(1)},${baseY.toFixed(1)} ${pts.join(" ")} ${(padL + plotW).toFixed(1)},${baseY.toFixed(1)}`;
  const sticks = modes.map((m, idx) => {
    const f = m.frequencyCm1;
    if (!Number.isFinite(f) || f <= 0) return "";
    const act = Number.isFinite(m.ramanActivityAng4Amu) ? m.ramanActivityAng4Amu : 0;
    const x = xAt(f);
    const tipY = baseY - (act / peakScale) * plotH;
    const active = idx === activeIndex;
    const tip = `${idx + 1}: ${f.toFixed(1)} cm⁻¹ · Raman ${act.toFixed(1)} Å⁴/amu · ρ = ${(m.depolarizationRatio ?? 0).toFixed(2)}`;
    return `<g class="spec-stick" data-mode-index="${idx}" tabindex="0" role="button" aria-label="${escapeXml(tip)}"><title>${escapeXml(tip)}</title>` +
      `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${baseY}" stroke="transparent" stroke-width="10"/>` +
      `<line x1="${x.toFixed(1)}" y1="${tipY.toFixed(1)}" x2="${x.toFixed(1)}" y2="${baseY.toFixed(1)}" stroke="${active ? "#7c3aed" : "#6d28d9aa"}" stroke-width="${active ? 3.0 : 1.8}" stroke-linecap="round"/></g>`;
  }).join("");

  const maxLabel = peakScale >= 100 ? Math.round(peakScale) : peakScale.toFixed(1);
  const title = escapeXml(labels.title ?? "Raman (Å⁴/amu)");
  const aria = escapeXml(labels.aria ?? "Raman scattering activity spectrum");
  return [
    `<svg class="spec-svg" viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${aria}">`,
    `<line x1="${padL}" y1="${baseY}" x2="${padL + plotW}" y2="${baseY}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>`,
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${baseY}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>`,
    `<polygon fill="rgba(124, 58, 237, 0.14)" points="${areaPts}"/>`,
    `<polyline fill="none" stroke="#7c3aed" stroke-width="1.6" stroke-linejoin="round" points="${pts.join(" ")}"/>`,
    sticks,
    `<text x="${padL}" y="11" font-size="9" font-weight="600" fill="#7c3aed">${title}</text>`,
    `<text x="${padL - 5}" y="${padT + 4}" text-anchor="end" font-size="8.5" fill="var(--chart-muted, #52645e)">${maxLabel}</text>`,
    `<text x="${padL - 5}" y="${baseY}" text-anchor="end" font-size="8.5" fill="var(--chart-muted, #52645e)">0</text>`,
    `<text x="${padL}" y="${height - 6}" font-size="9" fill="var(--chart-muted, #52645e)">${Math.round(curve.xMin)} cm⁻¹</text>`,
    `<text x="${padL + plotW}" y="${height - 6}" text-anchor="end" font-size="9" fill="var(--chart-muted, #52645e)">${Math.round(curve.xMax)} cm⁻¹</text>`,
    `</svg>`,
  ].join("");
}

/** Render NMR chemical shift (or shielding) spectrum SVG with IUPAC reversed ppm x-axis. */
export function renderNmrSvg(data, labels = {}) {
  if (!data || !data.xs?.length) return "";
  const width = 460, height = 144, padL = 36, padR = 16, padT = 18, padB = 24;
  const plotW = width - padL - padR, plotH = height - padT - padB;
  const span = Math.max(data.xMax - data.xMin, 1e-6);
  const baseY = padT + plotH;
  // Reversed x-axis: xMax (downfield) on left -> xMin (upfield) on right.
  const xAt = ppm => padL + ((data.xMax - ppm) / span) * plotW;
  const yAt = y => baseY - (y / data.yMax) * plotH * 0.92;

  const pts = [];
  for (let i = 0; i < data.xs.length; ++i) {
    pts.push(`${xAt(data.xs[i]).toFixed(1)},${yAt(data.ys[i]).toFixed(1)}`);
  }
  const sticks = data.peaks.map(p => {
    const x = xAt(p.value);
    const tip = `${data.nucleus.label} #${p.atomIndex + 1}: ${data.useShift ? "δ" : "σ"} = ${p.value.toFixed(2)} ppm`;
    return `<g class="spec-stick"><title>${escapeXml(tip)}</title>` +
      `<line x1="${x.toFixed(1)}" y1="${(baseY - 12).toFixed(1)}" x2="${x.toFixed(1)}" y2="${baseY.toFixed(1)}" stroke="var(--chart-secondary, #a8621c)" stroke-width="1.5"/></g>`;
  }).join("");

  const title = escapeXml(labels.title ?? `${data.nucleus.label} NMR (${data.useShift ? "δ ppm" : "σ ppm"})`);
  const aria = escapeXml(labels.aria ?? `${data.nucleus.label} NMR spectrum`);
  return [
    `<svg class="spec-svg" viewBox="0 0 ${width} ${height}" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="${aria}">`,
    `<line x1="${padL}" y1="${baseY}" x2="${padL + plotW}" y2="${baseY}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>`,
    `<polyline fill="none" stroke="var(--chart-primary, #1d5b47)" stroke-width="1.6" stroke-linejoin="round" points="${pts.join(" ")}"/>`,
    sticks,
    `<text x="${padL}" y="12" font-size="9.5" font-weight="600" fill="var(--chart-primary, #1d5b47)">${title}</text>`,
    `<text x="${padL}" y="${height - 6}" font-size="9" fill="var(--chart-muted, #52645e)">${data.xMax.toFixed(1)} ppm</text>`,
    `<text x="${padL + plotW / 2}" y="${height - 6}" text-anchor="middle" font-size="9" fill="var(--chart-muted, #52645e)">${((data.xMin + data.xMax) / 2).toFixed(1)} ppm</text>`,
    `<text x="${padL + plotW}" y="${height - 6}" text-anchor="end" font-size="9" fill="var(--chart-muted, #52645e)">${data.xMin.toFixed(1)} ppm</text>`,
    `</svg>`,
  ].join("");
}
