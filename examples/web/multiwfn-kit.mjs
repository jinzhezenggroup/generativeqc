/** Multiwfn-Killer Wavefunction Analysis Suite frontend helpers:
 *  - Fragment auto-detection & custom atom-index range parsing (IGMH)
 *  - 3D IGMH inter-fragment isosurface extraction & 2D delta_g^inter vs sign(lambda_2)*rho scatter
 *  - 3D Dual Descriptor Delta_f(r) isosurface extraction (CDFT)
 *  - Charge scheme & bond-order table helpers
 * Pure ES module compatible with both Browser Canvas and Node.js unit tests. */

import {extractIsosurface} from "./marching-cubes.mjs";
import {nciColorRgb} from "./realspace.mjs";

const COVALENT_RADII_ANG = [
  0.00, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58,
  1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76,
  1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22,
  1.22, 1.20, 1.19, 1.20, 1.20, 1.16,
];

function covalentRadius(z) {
  return (z >= 1 && z < COVALENT_RADII_ANG.length) ? COVALENT_RADII_ANG[z] : 1.45;
}

function lerp(a, b, t) {
  return a + (b - a) * t;
}

/** Auto-detect Fragment A vs Fragment B via molecular covalent connectivity.
 *  - If >= 2 disconnected molecular components exist (e.g. water dimer, host-guest complex),
 *    Component 0 is assigned to Fragment A and all remaining components to Fragment B.
 *  - If the system is a single connected molecule, splits cleanly along the midpoint index
 *    so both fragments are non-empty and ready for user refinement.
 * Returns {flags: Int32Array, components: number[][], autoSplitByConnectivity: boolean, rangeA: string}. */
export function autoDetectFragments(numbers, coordinates) {
  const natom = numbers?.length ?? 0;
  if (natom < 2) {
    return {
      flags: new Int32Array(natom),
      components: natom ? [[0]] : [],
      autoSplitByConnectivity: false,
      rangeA: natom ? "1" : "",
    };
  }
  const adj = Array.from({length: natom}, () => []);
  for (let i = 0; i < natom; ++i) {
    const ri = covalentRadius(numbers[i]);
    const xi = coordinates[3 * i], yi = coordinates[3 * i + 1], zi = coordinates[3 * i + 2];
    for (let j = i + 1; j < natom; ++j) {
      const dist = Math.hypot(
        xi - coordinates[3 * j],
        yi - coordinates[3 * j + 1],
        zi - coordinates[3 * j + 2],
      );
      if (dist >= 0.2 && dist <= ri + covalentRadius(numbers[j]) + 0.35) {
        adj[i].push(j);
        adj[j].push(i);
      }
    }
  }
  const visited = new Uint8Array(natom);
  const components = [];
  for (let start = 0; start < natom; ++start) {
    if (visited[start]) continue;
    const comp = [];
    const queue = [start];
    visited[start] = 1;
    while (queue.length) {
      const u = queue.shift();
      comp.push(u);
      for (const v of adj[u]) {
        if (!visited[v]) {
          visited[v] = 1;
          queue.push(v);
        }
      }
    }
    comp.sort((a, b) => a - b);
    components.push(comp);
  }

  const flags = new Int32Array(natom);
  let autoSplitByConnectivity = false;
  if (components.length >= 2) {
    autoSplitByConnectivity = true;
    for (const idx of components[0]) flags[idx] = 1;
  } else {
    const half = Math.max(1, Math.floor(natom / 2));
    for (let i = 0; i < half; ++i) flags[i] = 1;
  }
  return {
    flags,
    components,
    autoSplitByConnectivity,
    rangeA: formatFragmentRange(flags),
  };
}

/** Format an Int32Array of 0/1 Fragment-A flags into a compact 1-based range string like "1-3, 7". */
export function formatFragmentRange(flags) {
  const indices = [];
  for (let i = 0; i < flags.length; ++i) {
    if (flags[i]) indices.push(i + 1);
  }
  if (!indices.length) return "";
  const parts = [];
  let start = indices[0], prev = indices[0];
  for (let k = 1; k < indices.length; ++k) {
    if (indices[k] === prev + 1) {
      prev = indices[k];
    } else {
      parts.push(start === prev ? `${start}` : `${start}-${prev}`);
      start = prev = indices[k];
    }
  }
  parts.push(start === prev ? `${start}` : `${start}-${prev}`);
  return parts.join(", ");
}

/** Parse a 1-based atom range string (e.g. "1-3", "1,2,3", "1-3, 6") into Int32Array(atomCount).
 * Throws if either Fragment A or Fragment B would be empty. */
export function parseFragmentRange(spec, atomCount) {
  if (!Number.isInteger(atomCount) || atomCount < 2) {
    throw new Error("IGMH requires at least 2 atoms.");
  }
  const flags = new Int32Array(atomCount);
  const parseAtomIndex = raw => {
    const idx = Number(raw);
    // Reject non-safe integers and out-of-range endpoints before looping so huge inputs
    // such as "1-9007199254740992" cannot lock up the main thread.
    if (!Number.isSafeInteger(idx) || idx < 1 || idx > atomCount) {
      throw new Error(`Atom index "${raw}" is out of range [1, ${atomCount}].`);
    }
    return idx;
  };
  const tokens = String(spec ?? "").split(/[\s,;]+/).filter(Boolean);
  for (const token of tokens) {
    const m = /^(\d+)\s*-\s*(\d+)$/.exec(token);
    if (m) {
      const a = parseAtomIndex(m[1]);
      const b = parseAtomIndex(m[2]);
      const lo = Math.min(a, b);
      const hi = Math.max(a, b);
      for (let idx = lo; idx <= hi; ++idx) {
        flags[idx - 1] = 1;
      }
    } else if (/^\d+$/.test(token)) {
      flags[parseAtomIndex(token) - 1] = 1;
    } else {
      throw new Error(`Invalid atom index token "${token}" in Fragment A.`);
    }
  }
  let countA = 0;
  for (let i = 0; i < atomCount; ++i) if (flags[i]) countA++;
  if (countA === 0 || countA === atomCount) {
    throw new Error("Both Fragment A and Fragment B must contain at least one atom.");
  }
  return flags;
}

/** Choose a compact isotropic 3D grid in Å around the inter-fragment interface (or full molecule). */
export function igmhGridSpec(coordinates, fragAFlags, maxDim = 48) {
  const natom = Math.floor(coordinates.length / 3);
  const min = [Infinity, Infinity, Infinity];
  const max = [-Infinity, -Infinity, -Infinity];
  for (let a = 0; a < natom; ++a) {
    for (let k = 0; k < 3; ++k) {
      const v = coordinates[3 * a + k];
      if (v < min[k]) min[k] = v;
      if (v > max[k]) max[k] = v;
    }
  }
  const pad = 1.6;
  const extents = max.map((hi, axis) => Math.max(3.0, hi - min[axis] + 2 * pad));
  const step = Math.max(0.14, ...extents.map(ext => ext / (maxDim - 1)));
  const sizes = extents.map(ext => Math.max(12, Math.min(maxDim, Math.ceil(ext / step) + 1)));
  const origin = min.map((lo, axis) => lo + (max[axis] - lo - step * (sizes[axis] - 1)) / 2);
  return {origin, step: [step, step, step], sizes};
}

/** Extract 3D IGMH inter-fragment isosurface (dgInter >= dgIso) colored Blue -> Green -> Red
 * by trilinearly interpolated sign(lambda_2)*rho. */
export function extractIgmhSurface({origin, step, sizes, dgInter, signLambda2Rho}, {
  dgIso = 0.005,
  colorRange = 0.035,
} = {}) {
  const [nx, ny, nz] = sizes;
  let maximum = 0;
  for (let i = 0; i < dgInter.length; ++i) {
    if (Number.isFinite(dgInter[i]) && dgInter[i] > maximum) maximum = dgInter[i];
  }
  const cube = {
    origin,
    sizes,
    axes: [[step[0], 0, 0], [0, step[1], 0], [0, 0, step[2]]],
    values: dgInter,
    minimum: 0,
    maximum,
  };
  const extracted = extractIsosurface(cube, dgIso);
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
    const c00 = lerp(signLambda2Rho[base], signLambda2Rho[base + 1], tz);
    const c01 = lerp(signLambda2Rho[base + strideY], signLambda2Rho[base + strideY + 1], tz);
    const c10 = lerp(signLambda2Rho[base + strideX], signLambda2Rho[base + strideX + 1], tz);
    const c11 = lerp(signLambda2Rho[base + strideX + strideY], signLambda2Rho[base + strideX + strideY + 1], tz);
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
    positiveColor: [1, 1, 1, 0.84],
    vertexCount: pos.vertexCount,
    dgIso,
    colorRange,
  };
}

/** Render 2D IGMH scatter plot: sign(lambda_2)*rho (X) vs delta_g^inter (Y). */
export function renderIgmhScatterCanvas(canvas, dgInter, signLambda2Rho, {
  xMax = 0.05,
  yMax = 0.12,
  dgIso = 0.005,
  colorRange = 0.035,
  darkTheme = false,
  labels = {
    xAxis: "sign(λ₂)ρ (a.u.)",
    yAxis: "δgⁱⁿᵗᵉʳ",
    attract: "H-bond / Attraction",
    vdw: "vdW",
    steric: "Steric",
  },
} = {}) {
  if (!canvas || !dgInter || !signLambda2Rho) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  // Auto-adapt Y axis ceiling to the actual peak so both weak vdW and strong H-bonds fill the plot.
  let maxPeak = 0;
  const n = Math.min(dgInter.length, signLambda2Rho.length);
  for (let i = 0; i < n; ++i) {
    if (Number.isFinite(dgInter[i]) && dgInter[i] > maxPeak && Math.abs(signLambda2Rho[i]) <= xMax) {
      maxPeak = dgInter[i];
    }
  }
  const effYMax = Math.max(yMax, Math.min(0.4, maxPeak * 1.15 || yMax));

  const width = canvas.width;
  const height = canvas.height;
  const padLeft = 48;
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

  ctx.strokeStyle = gridColor;
  ctx.lineWidth = 1;
  for (const xv of [-0.04, -0.02, 0, 0.02, 0.04]) {
    const px = padLeft + ((xv + xMax) / (2 * xMax)) * plotW;
    ctx.beginPath(); ctx.moveTo(px, padTop); ctx.lineTo(px, padTop + plotH); ctx.stroke();
  }
  for (let k = 1; k <= 3; ++k) {
    const py = padTop + (1 - k / 4) * plotH;
    ctx.beginPath(); ctx.moveTo(padLeft, py); ctx.lineTo(padLeft + plotW, py); ctx.stroke();
  }

  for (let i = 0; i < n; ++i) {
    const y = dgInter[i];
    if (y <= 1e-4 || y > effYMax || !Number.isFinite(y)) continue;
    const x = signLambda2Rho[i];
    if (x < -xMax || x > xMax || !Number.isFinite(x)) continue;
    const px = padLeft + ((x + xMax) / (2 * xMax)) * plotW;
    const py = padTop + (1 - y / effYMax) * plotH;
    const [r, g, b] = nciColorRgb(x, colorRange);
    ctx.fillStyle = `rgb(${Math.round(r * 255)},${Math.round(g * 255)},${Math.round(b * 255)})`;
    ctx.fillRect(px - 1, py - 1, 2.2, 2.2);
  }

  if (dgIso > 0 && dgIso < effYMax) {
    const isoY = padTop + (1 - dgIso / effYMax) * plotH;
    ctx.strokeStyle = darkTheme ? "rgba(226,232,240,0.65)" : "rgba(15,23,42,0.55)";
    ctx.setLineDash([5, 3]);
    ctx.lineWidth = 1.2;
    ctx.beginPath(); ctx.moveTo(padLeft, isoY); ctx.lineTo(padLeft + plotW, isoY); ctx.stroke();
    ctx.setLineDash([]);
  }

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
  for (let k = 0; k <= 4; ++k) {
    const yv = (effYMax * k) / 4;
    const py = padTop + (1 - k / 4) * plotH;
    ctx.fillText(yv.toFixed(2), padLeft - 6, py);
  }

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

/** Extract dual-lobe 3D Dual Descriptor Delta_f(r) isosurface:
 *  - Positive lobe (Delta_f > 0, Blue): electrophilic region / preferred nucleophilic attack site
 *  - Negative lobe (Delta_f < 0, Red): nucleophilic region / preferred electrophilic attack site */
export function extractDualDescriptorSurface(cube, iso = 0.004) {
  const extracted = extractIsosurface(cube, iso);
  return {
    ...extracted,
    positiveColor: [0.16, 0.45, 0.92, 0.72],
    negativeColor: [0.88, 0.22, 0.24, 0.72],
    iso,
  };
}
