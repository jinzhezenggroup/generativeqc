/** Multiwfn-grade real-space 2D plane slice, Marching Squares contour,
 * and 3D RDG/NCI weak-interaction visualization helpers (pure ES module,
 * compatible with both browser Canvas and Node.js unit tests). */

import {extractIsosurface} from "./marching-cubes.mjs";

const ELEMENT_SYMBOLS = [
  "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
  "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
  "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
  "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
  "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
  "Sb", "Te", "I", "Xe",
];

function lerp(a, b, t) {
  return a + (b - a) * t;
}

function clamp01(t) {
  return t < 0 ? 0 : t > 1 ? 1 : t;
}

function sampleStops(stops, t) {
  const u = clamp01(t) * (stops.length - 1);
  const idx = Math.min(stops.length - 2, Math.floor(u));
  const f = u - idx;
  const a = stops[idx];
  const b = stops[idx + 1];
  return [
    lerp(a[0], b[0], f),
    lerp(a[1], b[1], f),
    lerp(a[2], b[2], f),
  ];
}

// Perceptually uniform scientific colormaps (0..1 RGB).
const VIRIDIS_STOPS = [
  [0.267, 0.005, 0.329],
  [0.230, 0.322, 0.546],
  [0.128, 0.567, 0.551],
  [0.369, 0.789, 0.383],
  [0.993, 0.906, 0.144],
];

const INFERNO_STOPS = [
  [0.001, 0.000, 0.014],
  [0.341, 0.062, 0.429],
  [0.735, 0.216, 0.330],
  [0.978, 0.557, 0.035],
  [0.988, 0.998, 0.645],
];

// Diverging Blue (negative) -> White (0) -> Red (positive) for ESP / MO.
const RDBU_STOPS = [
  [0.129, 0.400, 0.675],
  [0.404, 0.663, 0.812],
  [0.969, 0.969, 0.969],
  [0.937, 0.541, 0.384],
  [0.698, 0.094, 0.169],
];

// Classic NCI/RDG color scale: Blue (H-bond / strong attraction) -> Green (vdW) -> Red (steric).
const NCI_STOPS = [
  [0.08, 0.22, 0.88],
  [0.06, 0.72, 0.88],
  [0.14, 0.78, 0.28],
  [0.95, 0.80, 0.12],
  [0.88, 0.14, 0.14],
];

/** Sample RGB in [0, 1] for a named scientific colormap at t in [0, 1]. */
export function sampleColormap(name, t) {
  if (name === "inferno") return sampleStops(INFERNO_STOPS, t);
  if (name === "rdbu") return sampleStops(RDBU_STOPS, t);
  if (name === "nci") return sampleStops(NCI_STOPS, t);
  return sampleStops(VIRIDIS_STOPS, t);
}

/** Map sign(lambda_2)*rho (a.u.) to classic NCI RGB in [0, 1]. */
export function nciColorRgb(signLambda2Rho, range = 0.035) {
  const span = range > 1e-6 ? range : 0.035;
  const t = clamp01(0.5 + 0.5 * (signLambda2Rho / span));
  return sampleStops(NCI_STOPS, t);
}

function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function norm3(a) {
  const len = Math.hypot(a[0], a[1], a[2]);
  return len > 1e-12 ? [a[0] / len, a[1] / len, a[2] / len] : null;
}

/** Construct a 2D sampling plane in Å around the molecule.
 * Presets: "xy", "xz", "yz", or "3atom" using 0-based atomIndices [i0, i1, i2].
 * Returns origin, uStep, vStep (Å per pixel), orthonormal basis, and projected atoms. */
export function buildPlaneSpec(numbers, coordinates, {
  preset = "xy",
  atomIndices = [0, 1, 2],
  offsetAngstrom = 0,
  nx = 80,
  ny = 80,
  marginAngstrom = 2.2,
} = {}) {
  const atomCount = Math.floor(coordinates.length / 3);
  if (!atomCount) throw new Error("No atoms available for 2D plane.");
  const pos = idx => [coordinates[3 * idx], coordinates[3 * idx + 1], coordinates[3 * idx + 2]];

  let eU = [1, 0, 0];
  let eV = [0, 1, 0];
  let eN = [0, 0, 1];
  let center = [0, 0, 0];

  if (preset === "xz") {
    eU = [1, 0, 0]; eV = [0, 0, 1]; eN = [0, -1, 0];
  } else if (preset === "yz") {
    eU = [0, 1, 0]; eV = [0, 0, 1]; eN = [1, 0, 0];
  } else if (preset === "3atom" && atomCount >= 3) {
    const [i0, i1, i2] = atomIndices.map(i => Math.max(0, Math.min(atomCount - 1, i | 0)));
    const p0 = pos(i0), p1 = pos(i1), p2 = pos(i2);
    const u = norm3(sub3(p1, p0));
    const n = u ? norm3(cross3(sub3(p1, p0), sub3(p2, p0))) : null;
    if (u && n) {
      eU = u;
      eN = n;
      eV = cross3(eN, eU);
      center = [
        (p0[0] + p1[0] + p2[0]) / 3,
        (p0[1] + p1[1] + p2[1]) / 3,
        (p0[2] + p1[2] + p2[2]) / 3,
      ];
    }
  }

  if (preset !== "3atom" || (center[0] === 0 && center[1] === 0 && center[2] === 0)) {
    const min = [Infinity, Infinity, Infinity];
    const max = [-Infinity, -Infinity, -Infinity];
    for (let a = 0; a < atomCount; ++a) {
      for (let k = 0; k < 3; ++k) {
        const v = coordinates[3 * a + k];
        if (v < min[k]) min[k] = v;
        if (v > max[k]) max[k] = v;
      }
    }
    center = [0.5 * (min[0] + max[0]), 0.5 * (min[1] + max[1]), 0.5 * (min[2] + max[2])];
  }

  // Shift plane along its unit normal by offsetAngstrom.
  const shiftedCenter = [
    center[0] + offsetAngstrom * eN[0],
    center[1] + offsetAngstrom * eN[1],
    center[2] + offsetAngstrom * eN[2],
  ];

  // Project all atoms onto (eU, eV) to size the plane bounding box isotropically.
  let uMin = Infinity, uMax = -Infinity, vMin = Infinity, vMax = -Infinity;
  for (let a = 0; a < atomCount; ++a) {
    const d = sub3(pos(a), shiftedCenter);
    const u = dot3(d, eU);
    const v = dot3(d, eV);
    if (u < uMin) uMin = u;
    if (u > uMax) uMax = u;
    if (v < vMin) vMin = v;
    if (v > vMax) vMax = v;
  }
  const spanU = Math.max(4.0, (uMax - uMin) + 2 * marginAngstrom);
  const spanV = Math.max(4.0, (vMax - vMin) + 2 * marginAngstrom);
  const stepAng = Math.max(spanU / (nx - 1), spanV / (ny - 1));
  const halfU = 0.5 * stepAng * (nx - 1);
  const halfV = 0.5 * stepAng * (ny - 1);
  const uMid = 0.5 * (uMin + uMax);
  const vMid = 0.5 * (vMin + vMax);

  const origin = [
    shiftedCenter[0] + (uMid - halfU) * eU[0] + (vMid - halfV) * eV[0],
    shiftedCenter[1] + (uMid - halfU) * eU[1] + (vMid - halfV) * eV[1],
    shiftedCenter[2] + (uMid - halfU) * eU[2] + (vMid - halfV) * eV[2],
  ];
  const uStep = [stepAng * eU[0], stepAng * eU[1], stepAng * eU[2]];
  const vStep = [stepAng * eV[0], stepAng * eV[1], stepAng * eV[2]];

  const projectedAtoms = [];
  for (let a = 0; a < atomCount; ++a) {
    const d = sub3(pos(a), origin);
    const uCoord = dot3(d, eU) / stepAng;
    const vCoord = dot3(d, eV) / stepAng;
    const distFromPlane = dot3(d, eN);
    projectedAtoms.push({
      index: a,
      number: numbers[a] ?? 0,
      symbol: ELEMENT_SYMBOLS[numbers[a] ?? 0] || String(numbers[a] ?? ""),
      uIdx: uCoord,
      vIdx: vCoord,
      distFromPlane,
    });
  }

  return {
    preset,
    origin,
    uStep,
    vStep,
    eU,
    eV,
    normal: eN,
    nx,
    ny,
    stepAng,
    extentU: stepAng * (nx - 1),
    extentV: stepAng * (ny - 1),
    projectedAtoms,
  };
}

/** Marching Squares contour line extraction on a row-major nx x ny grid.
 * Returns [{level, segments: Float32Array([x0, y0, x1, y1, ...])}] in grid-index coordinates. */
export function extractContours(values, nx, ny, levels) {
  const results = [];
  for (const level of levels) {
    const segs = [];
    const interp = (a, b, va, vb) => {
      const denom = vb - va;
      const t = Math.abs(denom) > 1e-30 ? clamp01((level - va) / denom) : 0.5;
      return a + t * (b - a);
    };
    for (let j = 0; j < ny - 1; ++j) {
      const row0 = j * nx;
      const row1 = (j + 1) * nx;
      for (let i = 0; i < nx - 1; ++i) {
        const v0 = values[row0 + i];       // bottom-left  (i, j)
        const v1 = values[row0 + i + 1];   // bottom-right (i+1, j)
        const v2 = values[row1 + i + 1];   // top-right    (i+1, j+1)
        const v3 = values[row1 + i];       // top-left     (i, j+1)
        if (!Number.isFinite(v0) || !Number.isFinite(v1) || !Number.isFinite(v2) || !Number.isFinite(v3)) {
          continue;
        }
        const mask = (v0 >= level ? 1 : 0) | (v1 >= level ? 2 : 0) |
          (v2 >= level ? 4 : 0) | (v3 >= level ? 8 : 0);
        if (mask === 0 || mask === 15) continue;

        // Edge midpoints: 0=bottom (v0-v1), 1=right (v1-v2), 2=top (v3-v2), 3=left (v0-v3)
        const edgePt = edge => {
          if (edge === 0) return [interp(i, i + 1, v0, v1), j];
          if (edge === 1) return [i + 1, interp(j, j + 1, v1, v2)];
          if (edge === 2) return [interp(i, i + 1, v3, v2), j + 1];
          return [i, interp(j, j + 1, v0, v3)];
        };
        const emit = (eA, eB) => {
          const pA = edgePt(eA), pB = edgePt(eB);
          segs.push(pA[0], pA[1], pB[0], pB[1]);
        };

        switch (mask) {
          case 1: case 14: emit(0, 3); break;
          case 2: case 13: emit(0, 1); break;
          case 3: case 12: emit(1, 3); break;
          case 4: case 11: emit(1, 2); break;
          case 6: case 9:  emit(0, 2); break;
          case 7: case 8:  emit(2, 3); break;
          case 5: {
            const center = 0.25 * (v0 + v1 + v2 + v3);
            if (center >= level) { emit(0, 1); emit(2, 3); }
            else { emit(0, 3); emit(1, 2); }
            break;
          }
          case 10: {
            const center = 0.25 * (v0 + v1 + v2 + v3);
            if (center >= level) { emit(0, 3); emit(1, 2); }
            else { emit(0, 1); emit(2, 3); }
            break;
          }
          default: break;
        }
      }
    }
    results.push({level, segments: new Float32Array(segs)});
  }
  return results;
}

/** Field display metadata & value transformation for 2D plane visualization. */
export function preparePlaneDisplay(values, fieldKind) {
  const n = values.length;
  const mapped = new Float64Array(n);
  if (fieldKind === 1 || fieldKind === 2) {
    // ELF / LOL strictly live in [0, 1].
    for (let i = 0; i < n; ++i) mapped[i] = Number.isFinite(values[i]) ? clamp01(values[i]) : 0;
    return {
      mapped,
      min: 0,
      max: 1,
      colormap: "viridis",
      levels: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
      unit: "",
      title: fieldKind === 1 ? "ELF" : "LOL",
    };
  }
  if (fieldKind === 0) {
    // Electron density spans many orders of magnitude: display log10(rho) in [-5, 0.5].
    for (let i = 0; i < n; ++i) {
      const v = values[i];
      mapped[i] = (Number.isFinite(v) && v > 1e-6) ? Math.log10(v) : -6.0;
    }
    return {
      mapped,
      min: -5.0,
      max: 0.5,
      colormap: "inferno",
      levels: [-4, -3, -2, -1, -0.5, 0],
      unit: "log₁₀(e/a₀³)",
      title: "ρ(r)",
    };
  }
  if (fieldKind === 3) {
    // ESP: diverging around 0, clamped cleanly around ±0.15 a.u. (nuclear cores saturate to +max).
    const absVals = [];
    for (let i = 0; i < n; ++i) {
      const v = values[i];
      if (Number.isFinite(v) && Math.abs(v) < 2.0) absVals.push(Math.abs(v));
    }
    absVals.sort((a, b) => a - b);
    const p90 = absVals.length ? absVals[Math.floor(absVals.length * 0.90)] : 0.10;
    const bound = Math.max(0.04, Math.min(0.25, p90 || 0.10));
    for (let i = 0; i < n; ++i) {
      const v = values[i];
      mapped[i] = Number.isFinite(v) ? Math.max(-bound, Math.min(bound, v)) : bound;
    }
    return {
      mapped,
      min: -bound,
      max: bound,
      colormap: "rdbu",
      levels: [-0.75 * bound, -0.5 * bound, -0.25 * bound, 0, 0.25 * bound, 0.5 * bound, 0.75 * bound],
      unit: "Eₕ/e",
      title: "ESP V(r)",
    };
  }
  if (fieldKind === 5) {
    // Electron density Laplacian nabla^2 rho(r): spans orders of magnitude with both signs.
    // Smooth symmetric asinh(v / 0.15) transform resolves both covalent valence-shell charge
    // concentrations (nabla^2 rho < 0, solid contours) and depletion regions (> 0, dashed contours).
    const scale = 0.15;
    const bound = 3.2;
    for (let i = 0; i < n; ++i) {
      const v = values[i];
      mapped[i] = Number.isFinite(v) ? Math.max(-bound, Math.min(bound, Math.asinh(v / scale))) : 0;
    }
    const rawLevels = [-2.0, -0.8, -0.4, -0.2, -0.08, 0.0, 0.08, 0.2, 0.4, 0.8, 2.0];
    return {
      mapped,
      min: -bound,
      max: bound,
      colormap: "rdbu",
      solidNegative: true,
      levels: rawLevels.map(v => Math.asinh(v / scale)),
      unit: "asinh(∇²ρ/0.15)",
      title: "∇²ρ(r)",
    };
  }
  // fieldKind === 4: MO amplitude (diverging ±maxAbs).
  let maxAbs = 0;
  for (let i = 0; i < n; ++i) {
    if (Number.isFinite(values[i])) maxAbs = Math.max(maxAbs, Math.abs(values[i]));
  }
  const bound = maxAbs > 1e-6 ? Math.min(maxAbs, 0.35) : 0.2;
  for (let i = 0; i < n; ++i) {
    mapped[i] = Number.isFinite(values[i]) ? Math.max(-bound, Math.min(bound, values[i])) : 0;
  }
  return {
    mapped,
    min: -bound,
    max: bound,
    colormap: "rdbu",
    levels: [-0.6 * bound, -0.3 * bound, -0.1 * bound, 0.1 * bound, 0.3 * bound, 0.6 * bound],
    unit: "a.u.",
    title: "MO ψ(r)",
  };
}

/** Render a 2D real-space heatmap with Marching Squares contours, atom markers, and colorbar. */
export function renderPlaneCanvas(canvas, planeSpec, rawValues, fieldKind, {
  showContours = true,
  darkTheme = false,
  titleOverride = "",
} = {}) {
  if (!canvas || !planeSpec || !rawValues) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const {nx, ny, extentU, extentV, projectedAtoms} = planeSpec;
  const display = preparePlaneDisplay(rawValues, fieldKind);
  const {mapped, min, max, colormap, levels, unit} = display;
  const title = titleOverride || display.title;

  const width = canvas.width;
  const height = canvas.height;
  const padLeft = 48;
  const padTop = 32;
  const padBottom = 38;
  const padRight = 84;
  const plotW = Math.max(40, width - padLeft - padRight);
  const plotH = Math.max(40, height - padTop - padBottom);
  const side = Math.min(plotW, plotH);
  const plotX = padLeft + Math.floor((plotW - side) / 2);
  const plotY = padTop + Math.floor((plotH - side) / 2);

  const bgColor = darkTheme ? "#12161d" : "#ffffff";
  const fgColor = darkTheme ? "#e2e8f0" : "#1e293b";
  const mutedColor = darkTheme ? "#94a3b8" : "#64748b";
  const borderColor = darkTheme ? "rgba(148,163,184,0.28)" : "rgba(15,23,42,0.18)";

  ctx.save();
  ctx.fillStyle = bgColor;
  ctx.fillRect(0, 0, width, height);

  // Build heatmap image (flip Y so j = ny - 1 is at the top of the plot).
  const off = typeof OffscreenCanvas !== "undefined"
    ? new OffscreenCanvas(nx, ny)
    : Object.assign(document.createElement("canvas"), {width: nx, height: ny});
  const offCtx = off.getContext("2d");
  const img = offCtx.createImageData(nx, ny);
  const pixels = img.data;
  const span = max - min > 1e-12 ? max - min : 1;
  for (let j = 0; j < ny; ++j) {
    const dstRow = (ny - 1 - j) * nx;
    const srcRow = j * nx;
    for (let i = 0; i < nx; ++i) {
      const t = (mapped[srcRow + i] - min) / span;
      const [r, g, b] = sampleColormap(colormap, t);
      const o = (dstRow + i) * 4;
      pixels[o] = Math.round(r * 255);
      pixels[o + 1] = Math.round(g * 255);
      pixels[o + 2] = Math.round(b * 255);
      pixels[o + 3] = 255;
    }
  }
  offCtx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(off, plotX, plotY, side, side);

  // Marching Squares contour overlay.
  if (showContours) {
    const contours = extractContours(mapped, nx, ny, levels);
    const sx = side / (nx - 1);
    const sy = side / (ny - 1);
    ctx.lineWidth = 1.05;
    for (const {level, segments} of contours) {
      if (!segments.length) continue;
      if (colormap === "rdbu") {
        ctx.strokeStyle = Math.abs(level) < 1e-9
          ? "rgba(30,41,59,0.55)"
          : level > 0 ? "rgba(127,29,29,0.65)" : "rgba(12,74,110,0.72)";
        // For Laplacian (solidNegative = true), Bader/Multiwfn convention draws negative
        // charge-concentration contours SOLID and positive charge-depletion contours DASHED.
        const dashed = display.solidNegative ? level > 1e-9 : level < -1e-9;
        ctx.setLineDash(dashed ? [4, 3] : []);
      } else {
        ctx.strokeStyle = "rgba(255,255,255,0.42)";
        ctx.setLineDash([]);
      }
      ctx.beginPath();
      for (let k = 0; k < segments.length; k += 4) {
        const x0 = plotX + segments[k] * sx;
        const y0 = plotY + (ny - 1 - segments[k + 1]) * sy;
        const x1 = plotX + segments[k + 2] * sx;
        const y1 = plotY + (ny - 1 - segments[k + 3]) * sy;
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1, y1);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
  }

  // Projected in-plane atom markers (within 0.75 Å of plane).
  const sx = side / (nx - 1);
  const sy = side / (ny - 1);
  ctx.font = "600 11px system-ui, -apple-system, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const atom of projectedAtoms) {
    if (Math.abs(atom.distFromPlane) > 0.75) continue;
    if (atom.uIdx < 0 || atom.uIdx > nx - 1 || atom.vIdx < 0 || atom.vIdx > ny - 1) continue;
    const ax = plotX + atom.uIdx * sx;
    const ay = plotY + (ny - 1 - atom.vIdx) * sy;
    const near = Math.abs(atom.distFromPlane) > 0.20;
    ctx.beginPath();
    ctx.arc(ax, ay, near ? 5 : 6.5, 0, Math.PI * 2);
    ctx.fillStyle = near ? "rgba(15,23,42,0.45)" : "rgba(15,23,42,0.78)";
    ctx.fill();
    ctx.lineWidth = 1.4;
    ctx.strokeStyle = "#ffffff";
    ctx.stroke();
    ctx.fillStyle = "#ffffff";
    ctx.fillText(atom.symbol, ax, ay + 0.5);
  }

  // Plot border & axis ticks in Å.
  ctx.strokeStyle = borderColor;
  ctx.lineWidth = 1;
  ctx.strokeRect(plotX + 0.5, plotY + 0.5, side, side);

  ctx.fillStyle = fgColor;
  ctx.font = "600 12px system-ui, -apple-system, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillText(unit ? `${title} (${unit})` : title, plotX, 8);

  ctx.fillStyle = mutedColor;
  ctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const uTicks = [0, 0.5, 1];
  for (const frac of uTicks) {
    const tx = plotX + frac * side;
    const label = ((frac - 0.5) * extentU).toFixed(1);
    ctx.fillText(`${label}`, tx, plotY + side + 6);
  }
  ctx.fillText("u (Å)", plotX + side / 2, plotY + side + 20);

  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const frac of uTicks) {
    const ty = plotY + (1 - frac) * side;
    const label = ((frac - 0.5) * extentV).toFixed(1);
    ctx.fillText(label, plotX - 6, ty);
  }

  // Colorbar on right.
  const barX = plotX + side + 16;
  const barW = 14;
  for (let py = 0; py < side; ++py) {
    const t = 1 - py / Math.max(1, side - 1);
    const [r, g, b] = sampleColormap(colormap, t);
    ctx.fillStyle = `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
    ctx.fillRect(barX, plotY + py, barW, 1.5);
  }
  ctx.strokeStyle = borderColor;
  ctx.strokeRect(barX + 0.5, plotY + 0.5, barW, side);

  ctx.fillStyle = mutedColor;
  ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  const fmt = v => Math.abs(v) < 1e-4 ? "0" : (Math.abs(v) < 0.1 ? v.toFixed(3) : v.toFixed(2));
  ctx.fillText(fmt(max), barX + barW + 5, plotY + 5);
  ctx.fillText(fmt(0.5 * (min + max)), barX + barW + 5, plotY + side / 2);
  ctx.fillText(fmt(min), barX + barW + 5, plotY + side - 5);

  ctx.restore();
}

/** Choose an isotropic 3D NCI grid bounding box in Å with compact resolution. */
export function nciGridSpec(coordinates, maxDim = 48) {
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let i = 0; i < coordinates.length; ++i) {
    const axis = i % 3;
    const v = coordinates[i];
    if (v < min[axis]) min[axis] = v;
    if (v > max[axis]) max[axis] = v;
  }
  const pad = 2.0;
  const extents = max.map((hi, axis) => Math.max(3.0, hi - min[axis] + 2 * pad));
  const step = Math.max(0.14, ...extents.map(ext => ext / (maxDim - 1)));
  const sizes = extents.map(ext => Math.max(12, Math.min(maxDim, Math.ceil(ext / step) + 1)));
  const origin = min.map((lo, axis) => lo + (max[axis] - lo - step * (sizes[axis] - 1)) / 2);
  return {origin, step: [step, step, step], sizes};
}

/** Extract a 3D NCI weak-interaction isosurface (RDG <= rdgIso with |sign(lambda2)*rho| <= rhoCutoff)
 * colored Blue (attraction) -> Green (vdW) -> Red (steric) by trilinearly interpolated sign(lambda2)*rho. */
export function extractNciSurface({origin, step, sizes, rdg, signLambda2Rho}, {
  rdgIso = 0.5,
  rhoCutoff = 0.05,
  colorRange = 0.035,
} = {}) {
  const [nx, ny, nz] = sizes;
  const count = nx * ny * nz;
  const kCap = 10.0;
  // Invert the field (kCap - clampedRdg) so extractIsosurface's positive lobe
  // extracts clampedRdg <= rdgIso with outward normals pointing toward higher RDG.
  const shifted = new Float64Array(count);
  let maxShifted = 0;
  for (let i = 0; i < count; ++i) {
    const rhoAbs = Math.abs(signLambda2Rho[i]);
    const r = (rhoAbs > rhoCutoff || rhoAbs < 1e-7 || !Number.isFinite(rdg[i]))
      ? kCap : Math.min(kCap, Math.max(0, rdg[i]));
    const s = kCap - r;
    shifted[i] = s;
    if (s > maxShifted) maxShifted = s;
  }
  const isoLevel = kCap - rdgIso;
  const cube = {
    origin,
    sizes,
    axes: [[step[0], 0, 0], [0, step[1], 0], [0, 0, step[2]]],
    values: shifted,
    minimum: 0,
    maximum: maxShifted,
  };
  const extracted = extractIsosurface(cube, isoLevel);
  const pos = extracted.positive;
  const colors = new Float32Array(pos.vertexCount * 3);
  const strideX = ny * nz;
  const strideY = nz;
  const invSx = 1 / step[0], invSy = 1 / step[1], invSz = 1 / step[2];

  for (let v = 0; v < pos.vertexCount; ++v) {
    const fx = Math.max(0, Math.min(nx - 1.0001, (pos.positions[3 * v] - origin[0]) * invSx));
    const fy = Math.max(0, Math.min(ny - 1.0001, (pos.positions[3 * v + 1] - origin[1]) * invSy));
    const fz = Math.max(0, Math.min(nz - 1.0001, (pos.positions[3 * v + 2] - origin[2]) * invSz));
    const ix = Math.floor(fx), iy = Math.floor(fy), iz = Math.floor(fz);
    const tx = fx - ix, ty = fy - iy, tz = fz - iz;
    const base = ix * strideX + iy * strideY + iz;
    const c000 = signLambda2Rho[base];
    const c001 = signLambda2Rho[base + 1];
    const c010 = signLambda2Rho[base + strideY];
    const c011 = signLambda2Rho[base + strideY + 1];
    const c100 = signLambda2Rho[base + strideX];
    const c101 = signLambda2Rho[base + strideX + 1];
    const c110 = signLambda2Rho[base + strideX + strideY];
    const c111 = signLambda2Rho[base + strideX + strideY + 1];
    const c00 = lerp(c000, c001, tz);
    const c01 = lerp(c010, c011, tz);
    const c10 = lerp(c100, c101, tz);
    const c11 = lerp(c110, c111, tz);
    const val = lerp(lerp(c00, c01, ty), lerp(c10, c11, ty), tx);
    const [r, g, b] = nciColorRgb(val, colorRange);
    colors[3 * v] = r;
    colors[3 * v + 1] = g;
    colors[3 * v + 2] = b;
  }

  return {
    positive: {
      positions: pos.positions,
      normals: pos.normals,
      colors,
      vertexCount: pos.vertexCount,
    },
    negative: {positions: new Float32Array(0), normals: new Float32Array(0), vertexCount: 0},
    positiveColor: [1, 1, 1, 0.80],
    vertexCount: pos.vertexCount,
    rdgIso,
    rhoCutoff,
    colorRange,
  };
}

/** Render the classic 2D NCI scatter plot: sign(lambda_2)*rho (X) vs RDG (Y). */
export function renderNciScatterCanvas(canvas, rdg, signLambda2Rho, {
  xMax = 0.05,
  yMax = 2.0,
  rdgIso = 0.5,
  colorRange = 0.035,
  darkTheme = false,
  labels = {
    xAxis: "sign(λ₂)ρ (a.u.)",
    yAxis: "RDG",
    attract: "H-bond / Attraction",
    vdw: "vdW",
    steric: "Steric",
  },
} = {}) {
  if (!canvas || !rdg || !signLambda2Rho) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const width = canvas.width;
  const height = canvas.height;
  const padLeft = 46;
  const padRight = 16;
  const padTop = 26;
  const padBottom = 38;
  const plotW = Math.max(40, width - padLeft - padRight);
  const plotH = Math.max(40, height - padTop - padBottom);

  const bgColor = darkTheme ? "#12161d" : "#ffffff";
  const fgColor = darkTheme ? "#e2e8f0" : "#1e293b";
  const mutedColor = darkTheme ? "#94a3b8" : "#64748b";
  const gridColor = darkTheme ? "rgba(148,163,184,0.16)" : "rgba(15,23,42,0.10)";
  const borderColor = darkTheme ? "rgba(148,163,184,0.32)" : "rgba(15,23,42,0.22)";

  ctx.save();
  ctx.fillStyle = bgColor;
  ctx.fillRect(0, 0, width, height);

  // Grid lines & zero vertical line.
  ctx.strokeStyle = gridColor;
  ctx.lineWidth = 1;
  for (const xv of [-0.04, -0.02, 0, 0.02, 0.04]) {
    const px = padLeft + ((xv + xMax) / (2 * xMax)) * plotW;
    ctx.beginPath(); ctx.moveTo(px, padTop); ctx.lineTo(px, padTop + plotH); ctx.stroke();
  }
  for (const yv of [0.5, 1.0, 1.5]) {
    const py = padTop + (1 - yv / yMax) * plotH;
    ctx.beginPath(); ctx.moveTo(padLeft, py); ctx.lineTo(padLeft + plotW, py); ctx.stroke();
  }

  // Scatter points (keep all low-RDG spike points; stride high-RDG bulk if dense).
  const n = Math.min(rdg.length, signLambda2Rho.length);
  const stride = n > 120000 ? 2 : 1;
  for (let i = 0; i < n; i += stride) {
    const y = rdg[i];
    if (y > yMax || y < 0 || !Number.isFinite(y)) continue;
    const x = signLambda2Rho[i];
    if (x < -xMax || x > xMax || !Number.isFinite(x) || Math.abs(x) < 1e-7) continue;
    const px = padLeft + ((x + xMax) / (2 * xMax)) * plotW;
    const py = padTop + (1 - y / yMax) * plotH;
    const [r, g, b] = nciColorRgb(x, colorRange);
    ctx.fillStyle = `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
    ctx.fillRect(px - 1, py - 1, 2, 2);
  }

  // Dashed horizontal RDG isovalue guide line.
  if (rdgIso > 0 && rdgIso < yMax) {
    const isoY = padTop + (1 - rdgIso / yMax) * plotH;
    ctx.strokeStyle = darkTheme ? "rgba(226,232,240,0.65)" : "rgba(15,23,42,0.55)";
    ctx.setLineDash([5, 3]);
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(padLeft, isoY); ctx.lineTo(padLeft + plotW, isoY); ctx.stroke();
    ctx.setLineDash([]);
  }

  // Border & axes labels.
  ctx.strokeStyle = borderColor;
  ctx.lineWidth = 1;
  ctx.strokeRect(padLeft + 0.5, padTop + 0.5, plotW, plotH);

  ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillStyle = mutedColor;
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  for (const xv of [-0.04, -0.02, 0, 0.02, 0.04]) {
    const px = padLeft + ((xv + xMax) / (2 * xMax)) * plotW;
    ctx.fillText(xv === 0 ? "0" : xv.toFixed(2), px, padTop + plotH + 5);
  }
  ctx.fillStyle = fgColor;
  ctx.font = "600 11px system-ui, -apple-system, sans-serif";
  ctx.fillText(labels.xAxis, padLeft + plotW / 2, padTop + plotH + 20);

  ctx.fillStyle = mutedColor;
  ctx.font = "10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (const yv of [0, 0.5, 1.0, 1.5, 2.0]) {
    const py = padTop + (1 - yv / yMax) * plotH;
    ctx.fillText(yv.toFixed(1), padLeft - 6, py);
  }

  // Compact top legend: Blue (attract) · Green (vdW) · Red (steric).
  ctx.font = "600 10.5px system-ui, -apple-system, sans-serif";
  ctx.textBaseline = "top";
  ctx.textAlign = "left";
  ctx.fillStyle = "#2563eb";
  ctx.fillText(`● ${labels.attract}`, padLeft, 7);
  ctx.textAlign = "center";
  ctx.fillStyle = "#16a34a";
  ctx.fillText(`● ${labels.vdw}`, padLeft + plotW / 2, 7);
  ctx.textAlign = "right";
  ctx.fillStyle = "#dc2626";
  ctx.fillText(`● ${labels.steric}`, padLeft + plotW, 7);

  ctx.restore();
}

/** Trigger a PNG download from any Canvas element. */
export function exportCanvasPng(canvas, filename = "realspace-slice.png") {
  if (!canvas || typeof document === "undefined") return;
  const link = document.createElement("a");
  link.download = filename;
  link.href = canvas.toDataURL("image/png");
  link.click();
}
