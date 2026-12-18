/** Pure, zero-dependency visualization, unit conversion, and URL-share helpers
 * for the GenerativeQC browser workbench. */

import {convolveIrSpectrum} from "./properties.mjs";

// Exact CODATA 2022 conversion factors from Hartree (E_h).
export const ENERGY_UNITS = {
  eh: {id: "eh", symbol: "Eₕ", factor: 1, decimals: 9},
  ev: {id: "ev", symbol: "eV", factor: 27.211386245988, decimals: 6},
  kcal: {id: "kcal", symbol: "kcal/mol", factor: 627.5094740631, decimals: 4},
  kj: {id: "kj", symbol: "kJ/mol", factor: 2625.4996394798254, decimals: 4},
};

export function formatEnergy(hartree, unitId = "eh") {
  if (!Number.isFinite(hartree)) return "—";
  const spec = ENERGY_UNITS[unitId] ?? ENERGY_UNITS.eh;
  return (hartree * spec.factor).toFixed(spec.decimals);
}

/** Return the smallest positive-or-zero HOMO-LUMO gap in eV across spin channels, or null. */
export function homoLumoGapEv(orbitals) {
  if (!orbitals?.channels?.length) return null;
  const evPerEh = ENERGY_UNITS.ev.factor;
  let best = null;
  for (let spin = 0; spin < orbitals.channels.length; ++spin) {
    const {occupied, energies} = orbitals.channels[spin];
    if (!Number.isInteger(occupied) || occupied < 1 || occupied >= energies.length) continue;
    const homo = energies[occupied - 1];
    const lumo = energies[occupied];
    if (!Number.isFinite(homo) || !Number.isFinite(lumo)) continue;
    const gapEv = (lumo - homo) * evPerEh;
    if (!best || gapEv < best.gapEv) best = {gapEv, spin};
  }
  return best;
}

function escapeXml(value) {
  return String(value)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function polylinePoints(values, xAt, yAt) {
  return values.map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(" ");
}

/** Render a compact dual-series SVG chart for geometry optimization or SCF convergence.
 * Returns an empty string when fewer than 2 points are available. */
export function renderConvergenceSvg(result, labels = {}) {
  const geo = result?.optimized ? result.diagnostics?.geometryEvaluations : null;
  const ks = !result?.optimized ? result?.diagnostics?.ks?.history : null;
  let energies = [];
  let secondary = [];
  let xTitle = "";
  let secTitle = "";
  if (Array.isArray(geo) && geo.length >= 2) {
    const valid = geo.filter(row => Number.isFinite(row[0]));
    energies = valid.map(row => row[0]);
    secondary = valid.map(row => row[1]);
    xTitle = labels.optSteps ?? "Eval";
    secTitle = labels.maxForce ?? "Max |F|";
  } else if (Array.isArray(ks) && ks.length >= 2) {
    const valid = ks.filter(row => Number.isFinite(row[1]));
    energies = valid.map(row => row[1]);
    secondary = valid.map(row => row[3]);
    xTitle = labels.scfCycles ?? "SCF";
    secTitle = labels.densityRms ?? "Density RMS";
  } else {
    return "";
  }
  if (energies.length < 2) return "";

  const width = 460;
  const height = 136;
  const padL = 54;
  const padR = 46;
  const padT = 18;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const count = energies.length;
  const xAt = index => padL + (count === 1 ? plotW / 2 : (index / (count - 1)) * plotW);

  const eMin = Math.min(...energies);
  const eMax = Math.max(...energies);
  const eSpan = Math.max(eMax - eMin, 1e-12);
  const yE = val => padT + plotH - ((val - eMin) / eSpan) * plotH;

  const validSec = secondary.map(v => (Number.isFinite(v) && v > 0 ? Math.log10(v) : null));
  const finiteLogs = validSec.filter(v => v !== null);
  let secPath = "";
  let secMinLabel = "";
  let secMaxLabel = "";
  if (finiteLogs.length >= 2) {
    const sMin = Math.min(...finiteLogs);
    const sMax = Math.max(...finiteLogs);
    const sSpan = Math.max(sMax - sMin, 1e-6);
    const yS = logVal => padT + plotH - ((logVal - sMin) / sSpan) * plotH;
    const pts = [];
    for (let i = 0; i < validSec.length; ++i) {
      if (validSec[i] !== null) pts.push(`${xAt(i).toFixed(1)},${yS(validSec[i]).toFixed(1)}`);
    }
    secPath = `<polyline fill="none" stroke="var(--chart-secondary, #c87d2e)" stroke-width="1.6" stroke-dasharray="4 3" points="${pts.join(" ")}"/>`;
    secMinLabel = `1e${Math.round(sMin)}`;
    secMaxLabel = `1e${Math.round(sMax)}`;
  }

  const eLine = polylinePoints(energies, xAt, yE);
  const dots = energies.length <= 36
    ? energies.map((v, i) => `<circle cx="${xAt(i).toFixed(1)}" cy="${yE(v).toFixed(1)}" r="2.2" fill="var(--chart-primary, #1d5b47)"/>`).join("")
    : "";
  const eTop = eMax.toFixed(4);
  const eBot = eMin.toFixed(4);
  const energyLegend = escapeXml(labels.energy ?? "Energy (Eₕ)");
  const secLegend = escapeXml(secTitle);
  const xLegend = escapeXml(`${xTitle} 1–${count}`);

  return [
    `<svg class="conv-svg" viewBox="0 0 ${width} ${height}" role="img" aria-label="${energyLegend}">`,
    `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>`,
    `<line x1="${padL}" y1="${padT + plotH}" x2="${padL + plotW}" y2="${padT + plotH}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>`,
    `<polyline fill="none" stroke="var(--chart-primary, #1d5b47)" stroke-width="2" stroke-linejoin="round" points="${eLine}"/>`,
    dots,
    secPath,
    `<text x="${padL - 5}" y="${padT + 4}" text-anchor="end" font-size="9.5" fill="var(--chart-primary, #1d5b47)">${escapeXml(eTop)}</text>`,
    `<text x="${padL - 5}" y="${padT + plotH}" text-anchor="end" font-size="9.5" fill="var(--chart-primary, #1d5b47)">${escapeXml(eBot)}</text>`,
    secMaxLabel ? `<text x="${padL + plotW + 5}" y="${padT + 4}" text-anchor="start" font-size="9.5" fill="var(--chart-secondary, #a8621c)">${escapeXml(secMaxLabel)}</text>` : "",
    secMinLabel ? `<text x="${padL + plotW + 5}" y="${padT + plotH}" text-anchor="start" font-size="9.5" fill="var(--chart-secondary, #a8621c)">${escapeXml(secMinLabel)}</text>` : "",
    `<text x="${padL}" y="11" font-size="9.5" font-weight="600" fill="var(--chart-primary, #1d5b47)">— ${energyLegend}</text>`,
    secPath ? `<text x="${padL + plotW}" y="11" text-anchor="end" font-size="9.5" font-weight="600" fill="var(--chart-secondary, #a8621c)">┄ ${secLegend} (log₁₀)</text>` : "",
    `<text x="${padL + plotW / 2}" y="${height - 6}" text-anchor="middle" font-size="9.5" fill="var(--chart-muted, #52645e)">${xLegend}</text>`,
    `</svg>`,
  ].join("");
}

/** Render an interactive vibrational / broadened IR spectrum (cm⁻¹).
 * When modes carry irIntensityKmMol, plots a Lorentzian-broadened IR curve
 * (absorbance up or GaussView-style inverted transmittance down) alongside
 * intensity-scaled clickable sticks. Imaginary modes (< 0) are highlighted in crimson. */
export function renderSpectrumSvg(modes, activeIndex = 0, labels = {}) {
  if (!Array.isArray(modes) || !modes.length) return "";
  const hasIr = modes.some(mode => Number.isFinite(mode.irIntensityKmMol));
  const fwhm = Number.isFinite(labels.fwhm) && labels.fwhm > 0 ? labels.fwhm : 40;
  const inverted = Boolean(hasIr && labels.transmittance);
  const width = 460;
  const height = hasIr ? 128 : 94;
  const padL = hasIr ? 42 : 26;
  const padR = 16;
  const padT = hasIr ? 16 : 22;
  const padB = 22;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;
  const freqs = modes.map(mode => mode.frequencyCm1);
  const minF = Math.min(0, ...freqs);
  const maxF = Math.max(400, Math.ceil((Math.max(...freqs) + 120) / 100) * 100);
  const span = Math.max(maxF - minF, 1);
  const xAt = f => padL + ((f - minF) / span) * plotW;
  const zeroX = xAt(0);
  const baseY = inverted ? padT : padT + plotH;

  let curveMarkup = "";
  let yAxisLabels = "";
  let peakScale = 1;
  if (hasIr) {
    const curve = convolveIrSpectrum(modes, {fwhm, minCm1: Math.max(0, minF), maxCm1: maxF, points: 240});
    const maxStick = Math.max(0, ...modes.map(m => Number.isFinite(m.irIntensityKmMol) ? m.irIntensityKmMol : 0));
    peakScale = Math.max(curve?.maxY ?? 0, maxStick, 1e-6);
    if (curve && curve.maxY > 0) {
      const pts = [];
      for (let i = 0; i < curve.xs.length; ++i) {
        const x = xAt(curve.xs[i]);
        const norm = curve.ys[i] / peakScale;
        const y = inverted ? padT + norm * plotH : padT + plotH - norm * plotH;
        pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
      }
      const xFirst = xAt(curve.xs[0]).toFixed(1);
      const xLast = xAt(curve.xs[curve.xs.length - 1]).toFixed(1);
      const areaPts = `${xFirst},${baseY.toFixed(1)} ${pts.join(" ")} ${xLast},${baseY.toFixed(1)}`;
      curveMarkup =
        `<polygon fill="var(--chart-fill, #23634f1e)" points="${areaPts}"/>` +
        `<polyline fill="none" stroke="var(--chart-primary, #1d5b47)" stroke-width="1.6" stroke-linejoin="round" points="${pts.join(" ")}"/>`;
    }
    const maxLabel = peakScale >= 100 ? Math.round(peakScale) : peakScale.toFixed(1);
    const yTitle = escapeXml(labels.irAxisLabel ?? (inverted ? "T ↓" : "km/mol"));
    yAxisLabels =
      `<line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>` +
      `<text x="${padL - 5}" y="${inverted ? padT + plotH : padT + 4}" text-anchor="end" font-size="8.5" fill="var(--chart-muted, #52645e)">${maxLabel}</text>` +
      `<text x="${padL - 5}" y="${inverted ? padT + 4 : padT + plotH}" text-anchor="end" font-size="8.5" fill="var(--chart-muted, #52645e)">0</text>` +
      `<text x="${padL}" y="11" font-size="9" font-weight="600" fill="var(--chart-primary, #1d5b47)">${yTitle}</text>`;
  }

  const sticks = modes.map((mode, index) => {
    const f = mode.frequencyCm1;
    const x = xAt(f);
    const active = index === activeIndex;
    const imag = f < 0;
    const stroke = active ? "var(--chart-primary, #14533e)" : imag ? "var(--chart-imag, #b53328)" : "var(--chart-stick, #5e796e)";
    const sw = active ? 3.0 : 1.8;
    let tipY;
    if (hasIr && !imag && Number.isFinite(mode.irIntensityKmMol)) {
      const frac = Math.max(0.06, mode.irIntensityKmMol / peakScale);
      tipY = inverted ? padT + frac * plotH : padT + plotH - frac * plotH;
    } else {
      tipY = inverted ? padT + (active ? plotH : plotH * 0.78) : (active ? padT : padT + 8);
    }
    const irText = hasIr && Number.isFinite(mode.irIntensityKmMol)
      ? ` · ${mode.irIntensityKmMol.toFixed(1)} km/mol`
      : "";
    const tip = `${index + 1}: ${Math.abs(f).toFixed(1)}${imag ? "i" : ""} cm⁻¹${irText}`;
    return `<g class="spec-stick" data-mode-index="${index}" tabindex="0" role="button" aria-label="${escapeXml(tip)}">` +
      `<title>${escapeXml(tip)}</title>` +
      `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${padT + plotH}" stroke="transparent" stroke-width="10"/>` +
      `<line x1="${x.toFixed(1)}" y1="${tipY.toFixed(1)}" x2="${x.toFixed(1)}" y2="${baseY.toFixed(1)}" stroke="${stroke}" stroke-width="${sw}" stroke-linecap="round"/>` +
      `</g>`;
  }).join("");

  const freqOnlyHeader = !hasIr
    ? `<text x="${padL}" y="13" font-size="9" font-weight="600" fill="var(--chart-muted, #52645e)">${escapeXml(labels.freqOnlyLabel ?? "Vibrational Frequencies (no IR intensities · uniform stick bars)")}</text>`
    : "";
  const aria = escapeXml(
    hasIr
      ? (labels.spectrumAria ?? "IR vibrational spectrum (cm⁻¹)")
      : (labels.freqOnlyAria ?? labels.freqOnlyLabel ?? "Vibrational frequencies (no IR intensities · uniform stick bars)"),
  );
  return [
    `<svg class="spec-svg" viewBox="0 0 ${width} ${height}" role="group" aria-label="${aria}">`,
    `<line x1="${padL}" y1="${baseY}" x2="${padL + plotW}" y2="${baseY}" stroke="var(--chart-axis, #c8d3cb)" stroke-width="1"/>`,
    yAxisLabels,
    freqOnlyHeader,
    minF < 0 ? `<line x1="${zeroX.toFixed(1)}" y1="${padT}" x2="${zeroX.toFixed(1)}" y2="${padT + plotH}" stroke="var(--chart-imag, #d9a5a0)" stroke-dasharray="3 2"/>` : "",
    curveMarkup,
    sticks,
    `<text x="${padL}" y="${height - 6}" font-size="9" fill="var(--chart-muted, #52645e)">${Math.round(minF)} cm⁻¹</text>`,
    `<text x="${padL + plotW}" y="${height - 6}" text-anchor="end" font-size="9" fill="var(--chart-muted, #52645e)">${Math.round(maxF)} cm⁻¹</text>`,
    `</svg>`,
  ].join("");
}

function bytesToBase64Url(bytes) {
  let binary = "";
  for (let i = 0; i < bytes.length; ++i) binary += String.fromCharCode(bytes[i]);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function base64UrlToBytes(text) {
  const padded = text.replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - (text.length % 4)) % 4);
  const binary = atob(padded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; ++i) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

/** Encode a compact workbench state into a URL hash fragment (#s=...). */
export function encodeShareHash(state, maxLength = 4096) {
  const payload = {
    v: 1,
    x: String(state.xyz ?? ""),
    q: Number(state.charge ?? 0),
    s: Number(state.multiplicity ?? 1),
    m: String(state.method ?? "pbe"),
    b: String(state.basis ?? ""),
    g: state.grid !== undefined ? Number(state.grid) : undefined,
  };
  const encoded = bytesToBase64Url(new TextEncoder().encode(JSON.stringify(payload)));
  const hash = `#s=${encoded}`;
  if (hash.length > maxLength) return null;
  return hash;
}

/** Decode a URL hash fragment (#s=...) back into workbench state, or return null. */
export function decodeShareHash(hash) {
  if (typeof hash !== "string" || !hash.startsWith("#s=")) return null;
  const raw = hash.slice(3).trim();
  if (!raw || raw.length > 8192) return null;
  try {
    const parsed = JSON.parse(new TextDecoder().decode(base64UrlToBytes(raw)));
    if (!parsed || parsed.v !== 1 || typeof parsed.x !== "string" || !parsed.x.trim()) return null;
    return {
      xyz: parsed.x,
      charge: Number.isInteger(parsed.q) ? parsed.q : 0,
      multiplicity: Number.isInteger(parsed.s) && parsed.s >= 1 ? parsed.s : 1,
      method: typeof parsed.m === "string" && parsed.m ? parsed.m : undefined,
      basis: typeof parsed.b === "string" ? parsed.b : undefined,
      grid: Number.isInteger(parsed.g) && parsed.g >= 0 && parsed.g <= 9 ? parsed.g : undefined,
    };
  } catch {
    return null;
  }
}
