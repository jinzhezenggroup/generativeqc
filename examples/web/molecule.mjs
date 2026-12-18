import {createWebGLRenderer} from "./webgl-view.mjs";
import {chargeColorHex} from "./properties.mjs";
import {
  atomStyleSpec,
  backgroundThemePalette,
  drawAnnotations2D,
  normalizeViewBackground,
  normalizeViewStyle,
  paintExportBackground,
} from "./pub-view.mjs";

export const elements = ["", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
  "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
  "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
  "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
  "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"];
// Pyykko / Alvarez single-bond covalent radii (Å) for Z = 1..118.
const radii = [
  0,
  .31, .28, 1.28, .96, .84, .76, .71, .66, .57, .58,
  1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76,
  1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32, 1.22,
  1.22, 1.20, 1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75,
  1.64, 1.54, 1.47, 1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39,
  1.39, 1.38, 1.39, 1.40, 2.44, 2.15, 2.07, 2.04, 2.03, 2.01,
  1.99, 1.98, 1.98, 1.96, 1.94, 1.92, 1.92, 1.89, 1.90, 1.87,
  1.87, 1.75, 1.70, 1.62, 1.51, 1.44, 1.41, 1.36, 1.36, 1.32,
  1.45, 1.46, 1.48, 1.40, 1.50, 1.50, 2.60, 2.21, 2.15, 2.06,
  2.00, 1.96, 1.90, 1.87, 1.80, 1.69, 1.66, 1.68, 1.65, 1.67,
  1.73, 1.76, 1.61, 1.57, 1.49, 1.43, 1.41, 1.34, 1.29, 1.28,
  1.21, 1.22, 1.36, 1.43, 1.62, 1.75, 1.65, 1.57,
];
const radiusOf = number => radii[number] || 1.4;
export const covalentRadius = radiusOf;
const colors = {
  1: "#d8e6df", 2: "#a8e6e2", 3: "#c996f2", 4: "#a8e070", 5: "#f5b59d",
  6: "#6f8584", 7: "#77acf4", 8: "#ef7667", 9: "#9bd876", 10: "#9cd8ef",
  11: "#b48ef2", 12: "#8ce070", 13: "#bfc7cf", 14: "#d9b796", 15: "#f59d4e",
  16: "#f4d271", 17: "#9bd876", 18: "#8cd0e8", 19: "#a67de8", 20: "#7cd86a",
  22: "#b0b8c4", 24: "#8fa8d6", 25: "#b38cd6", 26: "#d9825b", 27: "#e090a0",
  28: "#78c88c", 29: "#d48a5c", 30: "#8c9ec4", 33: "#bd8ae0", 34: "#f2a84b",
  35: "#c95b49", 46: "#5e8f9e", 47: "#cfd6de", 50: "#889ca3", 53: "#9f66c4",
  78: "#c8cbd4", 79: "#f2c95c", 80: "#b8bec8", 82: "#7d8491",
};

function parseSymbolOrNumber(token) {
  if (/^\d+$/.test(token)) {
    const number = Number(token);
    return number >= 1 && number < elements.length ? number : -1;
  }
  return elements.indexOf(token[0].toUpperCase() + token.slice(1).toLowerCase());
}

function parseFloatToken(token) {
  return Number(token.replace(/[dD]/, "E"));
}

function xyzError(code, message, vars) {
  const error = new Error(message);
  error.code = code;
  if (vars) error.vars = vars;
  return error;
}

/** Read standard XYZ (including atomic numbers, Fortran D exponents, extxyz
 * trailing columns, or multi-frame first frame) or an unheaded coordinate list. */
export function parseXYZ(text) {
  const rows = text.trimStart().split(/\r?\n/);
  const hasHeader = /^\d+$/.test(rows[0].trim());
  const expected = hasHeader ? Number(rows[0]) : null;
  let records;
  if (hasHeader) {
    const nonEmpty = rows.slice(2).filter(row => row.trim());
    if (expected > 0 && nonEmpty.length > expected && /^\d+$/.test(rows[2 + expected]?.trim() ?? "")) {
      // Multi-frame XYZ trajectory: take the first frame cleanly.
      records = rows.slice(2, 2 + expected).filter(row => row.trim());
    } else {
      records = nonEmpty;
    }
  } else {
    records = rows.filter(row => row.trim());
  }
  if (!records.length || (hasHeader && records.length !== expected)) {
    throw xyzError("xyzEmptyOrMismatch", "XYZ 为空，或原子记录数与标题不符。");
  }
  const numbers = [], coordinates = [];
  for (const [index, row] of records.entries()) {
    const columns = row.trim().split(/\s+/);
    if (columns.length < 4) {
      throw xyzError("xyzInvalidAtom", `第 ${index + 1} 个原子无效；请输入元素符号和三个 Å 坐标。`, {index: index + 1});
    }
    const number = parseSymbolOrNumber(columns[0]);
    const xyz = columns.slice(1, 4).map(parseFloatToken);
    if (number < 1 || xyz.some(value => !Number.isFinite(value))) {
      throw xyzError("xyzInvalidAtom", `第 ${index + 1} 个原子无效；请输入元素符号和三个 Å 坐标。`, {index: index + 1});
    }
    numbers.push(number);
    coordinates.push(...xyz);
  }
  return {numbers, coordinates};
}

export function formatXYZ(numbers, xyz, comment = "GenerativeQC · Å") {
  return `${numbers.length}\n${comment}\n` + numbers.map((number, index) =>
    `${elements[number]}   ${xyz.slice(3 * index, 3 * index + 3).map(value => value.toFixed(8)).join("  ")}`
  ).join("\n") + "\n";
}

/** Hybrid WebGL2 (with automatic 2D Canvas fallback) molecular renderer. */
export function moleculeView(canvas, onPick, getElement) {
  const context = canvas.getContext("2d");
  const glRenderer = createWebGLRenderer();
  let useWebGL = Boolean(glRenderer);
  let model, forces, surface, surfaceMesh, overlays = null, yaw = -.23, pitch = -.31, zoom = 1, down;
  let mode = "move", selection = [], hits = [], unproject, preview, frame, retainFrame = false;
  let showAtomIndices = false;
  let viewStyle = "ball-stick";
  let viewBackground = "theme";
  let pinnedAnnotations = [];
  let backingWidth = 0, backingHeight = 0;
  const activePointers = new Map();
  let pinchDistance = null;
  const clampPitch = value => Math.max(-Math.PI / 2 + 0.01, Math.min(Math.PI / 2 - 0.01, value));

  function renderInto(targetCtx, width, height, scale, {paintBg = false, updateInteraction = false} = {}) {
    targetCtx.setTransform(scale, 0, 0, scale, 0, 0);
    if (paintBg) paintExportBackground(targetCtx, width, height, viewBackground);
    const numbers = [...(model?.numbers ?? [])];
    const xyz = numbers.map((_, index) => model.coordinates.slice(index * 3, index * 3 + 3));
    if (!frame) {
      const center = [0, 1, 2].map(axis => xyz.reduce((sum, position) => sum + position[axis], 0) / Math.max(1, xyz.length));
      // Frame tightly to the molecule's actual bounding radius plus visual atom padding
      // so small molecules (e.g. H2O) fill ~58-65% of the stage instead of appearing tiny.
      const extent = xyz.reduce((max, position, index) => {
        const dist = Math.hypot(...position.map((value, axis) => value - center[axis]));
        const visualPad = Math.min(0.45, Math.max(0.22, radiusOf(numbers[index]) * 0.42));
        return Math.max(max, dist + visualPad);
      }, 0.88);
      frame = {center, extent};
    }
    const {center, extent} = frame;
    const styleZoomFactor = viewStyle === "cpk" ? 0.78 : 1.0;
    const unit = Math.min(width, height) * .36 * zoom * styleZoomFactor / extent;
    const sinYaw = Math.sin(yaw), cosYaw = Math.cos(yaw), sinPitch = Math.sin(pitch), cosPitch = Math.cos(pitch);
    const palette = backgroundThemePalette(viewBackground);
    function project(point) {
      const [horizontal, vertical, depth] = point.map((v, axis) => v - center[axis]);
      const rotatedX = horizontal * cosYaw + depth * sinYaw;
      const rotatedZ = depth * cosYaw - horizontal * sinYaw;
      const rotatedY = vertical * cosPitch - rotatedZ * sinPitch;
      const z = vertical * sinPitch + rotatedZ * cosPitch;
      const perspective = 6 / Math.max(2, 6 - z / extent);
      return [width / 2 + rotatedX * unit * perspective, height / 2 - rotatedY * unit * perspective, z, perspective];
    }
    if (updateInteraction) {
      // Invert the view on either the molecule-centred plane or the anchor atom's depth plane.
      unproject = (screenX, screenY, z = 0) => {
        const scaleAtDepth = unit * 6 / Math.max(2, 6 - z / extent);
        const rotatedX = (screenX - width / 2) / scaleAtDepth, rotatedY = (height / 2 - screenY) / scaleAtDepth;
        const vertical = rotatedY * cosPitch + z * sinPitch, rotatedZ = z * cosPitch - rotatedY * sinPitch;
        return [center[0] + rotatedX * cosYaw - rotatedZ * sinYaw, center[1] + vertical,
          center[2] + rotatedZ * cosYaw + rotatedX * sinYaw];
      };
    }
    // Keep the camera fitted to the committed geometry during a drag, not the moving atom.
    if (preview?.number) { numbers.push(preview.number); xyz.push(preview.point); }
    else if (preview) xyz[preview.index] = preview.point;
    const projected = xyz.map(project), shapes = [];
    const specs = numbers.map(z => atomStyleSpec(z, viewStyle));
    const atomSize = index => {
      const raw = unit * specs[index].worldRadius * projected[index][3];
      if (viewStyle === "cpk") return Math.max(8, raw);
      if (viewStyle === "stick") return Math.min(24, Math.max(4, raw));
      return Math.min(42, Math.max(6, raw));
    };
    if (updateInteraction) {
      hits = projected.map(([x, y, z], index) => ({x, y, z, index, radius: Math.max(10, atomSize(index))})).sort((a, b) => b.z - a.z);
    }
    const maxForce = forces && !preview ? xyz.reduce((max, _, index) => Math.max(max, Math.hypot(...forces.slice(3 * index, 3 * index + 3))), 0) : 0;
    const chargeValues = overlays?.colorByCharge && Array.isArray(overlays.charges) && overlays.charges.length === numbers.length
      ? overlays.charges : null;
    const maxChargeAbs = chargeValues ? Math.max(0.15, ...chargeValues.map(q => Math.abs(q) || 0)) : 0.5;
    const atomColor = index => chargeValues
      ? chargeColorHex(chargeValues[index], maxChargeAbs)
      : (colors[numbers[index]] ?? "#b5a5d4");
    const modeVectors = !preview && Array.isArray(overlays?.modeDisplacements) && overlays.modeDisplacements.length === xyz.length * 3
      ? overlays.modeDisplacements : null;
    const maxModeDisp = modeVectors ? xyz.reduce((max, _, index) => Math.max(max, Math.hypot(...modeVectors.slice(3 * index, 3 * index + 3))), 0) : 0;
    const dipoleVec = !preview && Array.isArray(overlays?.dipoleDebye) && overlays.dipoleDebye.length === 3
      ? overlays.dipoleDebye : null;
    const dipoleNorm = dipoleVec ? Math.hypot(...dipoleVec) : 0;
    const showBonds = viewStyle !== "cpk";
    const espMarkers = !preview && Array.isArray(overlays?.espMarkers) && overlays.espMarkers.length
      ? overlays.espMarkers : null;

    if (useWebGL && glRenderer) {
      const atoms = xyz.map((point, index) => ({
        point,
        worldRadius: specs[index].worldRadius,
        color: atomColor(index),
        selected: selection.includes(index) || preview?.index === index,
      }));
      if (espMarkers) {
        for (const marker of espMarkers) {
          if (!Array.isArray(marker?.position) || marker.position.length < 3) continue;
          atoms.push({
            point: marker.position,
            worldRadius: marker.global ? 0.125 : 0.095,
            color: marker.kind === "min" ? "#2563eb" : "#ea580c",
            selected: Boolean(marker.global),
          });
        }
      }
      const bonds = [];
      if (showBonds) {
        for (let right = 0; right < xyz.length; ++right) {
          for (let left = 0; left < right; ++left) {
            const distance = Math.hypot(...xyz[right].map((value, axis) => value - xyz[left][axis]));
            const cutoff = radiusOf(numbers[right]) + radiusOf(numbers[left]) + .33;
            if (distance >= .15 && distance <= cutoff) {
              bonds.push({
                start: xyz[left],
                end: xyz[right],
                radius: specs[left].bondRadius,
                colorA: atomColor(left),
                colorB: atomColor(right),
                exactColor: viewStyle === "stick",
              });
            }
          }
        }
      }
      const arrows = [];
      const pushVectorArrow = (originPt, dir, length, startOffset, radius, color) => {
        if (length <= startOffset + 0.08) return;
        const start = originPt.map((v, axis) => v + dir[axis] * startOffset);
        const end = originPt.map((v, axis) => v + dir[axis] * length);
        const headLen = Math.min(0.26, (length - startOffset) * 0.34);
        const shaftEnd = end.map((v, axis) => v - dir[axis] * headLen);
        arrows.push({start, shaftEnd, end, radius, color});
      };
      if (maxForce > 1e-7) {
        for (let index = 0; index < xyz.length; ++index) {
          const vector = forces.slice(index * 3, index * 3 + 3);
          const mag = Math.hypot(...vector);
          if (mag <= 1e-7) continue;
          const length = 0.83 * extent * mag / maxForce;
          const worldR = Math.min(0.55, specs[index].worldRadius);
          pushVectorArrow(xyz[index], vector.map(v => v / mag), length, worldR, 0.032, palette.forceColor);
        }
      }
      if (maxModeDisp > 1e-7) {
        for (let index = 0; index < xyz.length; ++index) {
          const vector = modeVectors.slice(index * 3, index * 3 + 3);
          const mag = Math.hypot(...vector);
          if (mag <= 1e-7) continue;
          const length = 0.78 * extent * mag / maxModeDisp;
          const worldR = Math.min(0.55, specs[index].worldRadius);
          pushVectorArrow(xyz[index], vector.map(v => v / mag), length, worldR, 0.034, palette.modeColor);
        }
      }
      if (dipoleNorm > 0.01) {
        // Draw dipole vector centered on molecular centroid (pointing - -> + in IUPAC/physics convention).
        const dir = dipoleVec.map(v => v / dipoleNorm);
        const len = Math.max(0.65 * extent, Math.min(1.25 * extent, 0.45 * extent * Math.log1p(dipoleNorm)));
        const start = center.map((v, axis) => v - 0.5 * len * dir[axis]);
        const end = center.map((v, axis) => v + 0.5 * len * dir[axis]);
        const headLen = Math.min(0.32, len * 0.28);
        const shaftEnd = end.map((v, axis) => v - dir[axis] * headLen);
        arrows.push({start, shaftEnd, end, radius: 0.052, color: palette.dipoleColor});
      }
      const selectionLines = [];
      for (let step = 1; step < selection.length; ++step) {
        const a = xyz[selection[step - 1]], b = xyz[selection[step]];
        if (a && b) selectionLines.push({start: a, end: b, radius: 0.028, color: palette.selectionLine});
      }
      // Optional 3D QTAIM topology overlay: golden BCP spheres, purple RCP spheres, & bond-path segments.
      if (!preview && overlays?.showQtaim && Array.isArray(overlays.qtaim?.criticalPoints)) {
        for (const cp of overlays.qtaim.criticalPoints) {
          if (!Array.isArray(cp.posAngstrom) || cp.posAngstrom.length !== 3) continue;
          const isBcp = cp.kind === "BCP";
          atoms.push({
            point: cp.posAngstrom,
            worldRadius: isBcp ? 0.11 : 0.09,
            color: isBcp ? "#f59e0b" : "#a855f7",
            selected: false,
          });
          const path = cp.bondPathAngstrom;
          if (isBcp && Array.isArray(path) && path.length >= 6) {
            const pathColor = (cp.laplacian > 0) ? "#38bdf8" : "#f59e0b";
            for (let k = 0; k + 5 < path.length; k += 3) {
              const p0 = [path[k], path[k + 1], path[k + 2]];
              const p1 = [path[k + 3], path[k + 4], path[k + 5]];
              const segLen = Math.hypot(p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]);
              if (segLen > 0.01 && segLen < 1.2) {
                bonds.push({start: p0, end: p1, radius: 0.028, colorA: pathColor, colorB: pathColor});
              }
            }
          }
        }
      }
      glRenderer.render({
        width, height, scale, center, extent, unit, yaw, pitch,
        atoms, bonds, arrows, selectionLines, surfaceMesh,
      });
      targetCtx.drawImage(glRenderer.canvas, 0, 0, width, height);
      // Draw crisp HiDPI element symbols (with optional 1-based atom indices or partial charges).
      const drawBaseSymbols = viewStyle !== "stick" && !surfaceMesh;
      if (drawBaseSymbols || showAtomIndices || chargeValues) {
        for (let index = 0; index < projected.length; ++index) {
          const [screenX, screenY] = projected[index];
          const radius = atomSize(index);
          if (showAtomIndices || chargeValues || (drawBaseSymbols && radius > 10)) {
            const baseLabel = showAtomIndices ? `${elements[numbers[index]]}${index + 1}` : elements[numbers[index]];
            const q = chargeValues ? chargeValues[index] : null;
            const label = chargeValues && Number.isFinite(q)
              ? `${baseLabel} ${q >= 0 ? "+" : ""}${q.toFixed(2)}`
              : baseLabel;
            const fontSize = (showAtomIndices || chargeValues)
              ? Math.max(9.5, Math.min(12.5, Math.max(18, radius) * .42))
              : Math.max(10, Math.min(18, radius * .5));
            targetCtx.font = `700 ${fontSize}px system-ui`;
            targetCtx.textAlign = "center";
            targetCtx.textBaseline = "middle";
            const usePill = (showAtomIndices || chargeValues) && (surfaceMesh || chargeValues || viewStyle === "stick");
            if (usePill) {
              targetCtx.fillStyle = palette.labelPillBg;
              const w = targetCtx.measureText(label).width + 8;
              targetCtx.fillRect(screenX - w / 2, screenY - 7.5, w, 15);
              targetCtx.fillStyle = palette.labelPillText;
            } else {
              targetCtx.fillStyle = palette.labelText;
            }
            targetCtx.fillText(label, screenX, screenY);
          }
        }
      }
      drawAnnotations2D(targetCtx, projected, model, pinnedAnnotations, selection, palette);
      if (espMarkers) {
        targetCtx.font = "700 10px ui-monospace, monospace";
        targetCtx.textAlign = "center";
        targetCtx.textBaseline = "middle";
        for (const marker of espMarkers) {
          if (!marker?.label || !Array.isArray(marker.position)) continue;
          const [sx, sy] = project(marker.position);
          const w = targetCtx.measureText(marker.label).width + 8;
          targetCtx.fillStyle = marker.kind === "min" ? "rgba(30, 64, 175, 0.88)" : "rgba(194, 65, 12, 0.88)";
          targetCtx.fillRect(sx - w / 2, sy - 18, w, 14);
          targetCtx.fillStyle = "#ffffff";
          targetCtx.fillText(marker.label, sx, sy - 11);
        }
      }
      // Optional 3D bond-order pill badges at projected bond midpoints.
      if (!preview && overlays?.showBondOrders && Array.isArray(overlays.bondOrders)) {
        const metric = overlays.bondOrderMetric === "wiberg" ? "wiberg" : "mayer";
        targetCtx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
        targetCtx.textAlign = "center";
        targetCtx.textBaseline = "middle";
        for (const pair of overlays.bondOrders) {
          const val = pair?.[metric];
          if (!Number.isFinite(val) || val < 0.25) continue;
          const pA = xyz[pair.a], pB = xyz[pair.b];
          if (!pA || !pB) continue;
          const mid = project([(pA[0] + pB[0]) * 0.5, (pA[1] + pB[1]) * 0.5, (pA[2] + pB[2]) * 0.5]);
          const txt = val.toFixed(2);
          const w = targetCtx.measureText(txt).width + 8;
          targetCtx.fillStyle = "rgba(15, 23, 42, 0.84)";
          targetCtx.fillRect(mid[0] - w / 2, mid[1] - 7.5, w, 15);
          targetCtx.strokeStyle = "rgba(245, 158, 11, 0.85)";
          targetCtx.lineWidth = 1;
          targetCtx.strokeRect(mid[0] - w / 2, mid[1] - 7.5, w, 15);
          targetCtx.fillStyle = "#fef08a";
          targetCtx.fillText(txt, mid[0], mid[1] + 0.5);
        }
      }
      return;
    }

    const addLine = (start, end, color, stroke) => shapes.push({z: (start[2] + end[2]) / 2, draw() {
      targetCtx.beginPath(); targetCtx.moveTo(start[0], start[1]); targetCtx.lineTo(end[0], end[1]);
      targetCtx.strokeStyle = color; targetCtx.lineCap = "round"; targetCtx.lineWidth = stroke; targetCtx.stroke();
    }});
    if (showBonds) {
      for (let right = 0; right < xyz.length; ++right) {
        for (let left = 0; left < right; ++left) {
          const distance = Math.hypot(...xyz[right].map((value, axis) => value - xyz[left][axis]));
          const cutoff = radiusOf(numbers[right]) + radiusOf(numbers[left]) + .33;
          if (distance >= .15 && distance <= cutoff) {
            if (viewStyle === "stick") {
              const pL = projected[left], pR = projected[right];
              const mid = [(pL[0] + pR[0]) / 2, (pL[1] + pR[1]) / 2, (pL[2] + pR[2]) / 2];
              const stroke = Math.max(5, atomSize(left) + atomSize(right));
              addLine(pL, mid, atomColor(left), stroke);
              addLine(mid, pR, atomColor(right), stroke);
            } else {
              addLine(projected[left], projected[right], palette.bond2d, Math.max(3, (atomSize(left) + atomSize(right)) * .205));
            }
          }
        }
      }
    }
    for (let step = 1; step < selection.length; ++step) {
      if (projected[selection[step - 1]] && projected[selection[step]]) {
        addLine(projected[selection[step - 1]], projected[selection[step]], palette.selectionLine, 2);
      }
    }
    projected.forEach(([screenX, screenY, z], index) => {
      const number = numbers[index], radius = atomSize(index);
      const fillHex = atomColor(index);
      shapes.push({z, draw() {
        const gradient = targetCtx.createRadialGradient(screenX - .28 * radius, screenY - .31 * radius, 0, screenX, screenY, radius);
        gradient.addColorStop(0, "#f7fff6"); gradient.addColorStop(.36, fillHex); gradient.addColorStop(1, "#263d39");
        targetCtx.beginPath(); targetCtx.arc(screenX, screenY, radius, 0, 2 * Math.PI);
        targetCtx.fillStyle = gradient; targetCtx.fill();
        if (selection.includes(index) || preview?.index === index) { targetCtx.strokeStyle = palette.selectionRing; targetCtx.lineWidth = 2; targetCtx.stroke(); }
        const drawLabel = showAtomIndices || chargeValues || (viewStyle !== "stick" && radius > 9);
        if (drawLabel) {
          const baseLabel = showAtomIndices ? `${elements[number]}${index + 1}` : elements[number];
          const q = chargeValues ? chargeValues[index] : null;
          const label = chargeValues && Number.isFinite(q) ? `${baseLabel} ${q >= 0 ? "+" : ""}${q.toFixed(2)}` : baseLabel;
          targetCtx.font = `650 ${showAtomIndices || chargeValues ? Math.max(9.5, Math.min(12.5, Math.max(18, radius) * .42)) : Math.max(10, Math.min(18, radius * .53))}px system-ui`;
          targetCtx.textAlign = "center"; targetCtx.textBaseline = "middle";
          if ((showAtomIndices || chargeValues) && viewStyle === "stick") {
            targetCtx.fillStyle = palette.labelPillBg;
            const w = targetCtx.measureText(label).width + 8;
            targetCtx.fillRect(screenX - w / 2, screenY - 7.5, w, 15);
            targetCtx.fillStyle = palette.labelPillText;
          } else {
            targetCtx.fillStyle = palette.labelText;
          }
          targetCtx.fillText(label, screenX, screenY);
        }
      }});
      if (maxForce > 1e-7) {
        const vector = forces.slice(index * 3, index * 3 + 3);
        const end = project(xyz[index].map((v, axis) => v + .83 * extent * vector[axis] / maxForce));
        const angle = Math.atan2(end[1] - screenY, end[0] - screenX);
        const start = [screenX + radius * Math.cos(angle), screenY + radius * Math.sin(angle), z];
        if (Math.hypot(end[0] - screenX, end[1] - screenY) > radius + 3) {
          addLine(start, end, palette.forceColor, 2);
          for (const offset of [-.48, .48]) addLine(end, [end[0] - 7 * Math.cos(angle + offset), end[1] - 7 * Math.sin(angle + offset), end[2]], palette.forceColor, 2);
        }
      }
      if (maxModeDisp > 1e-7) {
        const vector = modeVectors.slice(index * 3, index * 3 + 3);
        const end = project(xyz[index].map((v, axis) => v + .78 * extent * vector[axis] / maxModeDisp));
        const angle = Math.atan2(end[1] - screenY, end[0] - screenX);
        const start = [screenX + radius * Math.cos(angle), screenY + radius * Math.sin(angle), z];
        if (Math.hypot(end[0] - screenX, end[1] - screenY) > radius + 3) {
          addLine(start, end, palette.modeColor, 2.2);
          for (const offset of [-.48, .48]) addLine(end, [end[0] - 7 * Math.cos(angle + offset), end[1] - 7 * Math.sin(angle + offset), end[2]], palette.modeColor, 2.2);
        }
      }
    });
    if (dipoleNorm > 0.01) {
      const dir = dipoleVec.map(v => v / dipoleNorm);
      const len = Math.max(0.65 * extent, Math.min(1.25 * extent, 0.45 * extent * Math.log1p(dipoleNorm)));
      const pStart = project(center.map((v, axis) => v - 0.5 * len * dir[axis]));
      const pEnd = project(center.map((v, axis) => v + 0.5 * len * dir[axis]));
      const angle = Math.atan2(pEnd[1] - pStart[1], pEnd[0] - pStart[0]);
      addLine(pStart, pEnd, palette.dipoleColor, 3.2);
      for (const offset of [-.48, .48]) addLine(pEnd, [pEnd[0] - 10 * Math.cos(angle + offset), pEnd[1] - 10 * Math.sin(angle + offset), pEnd[2]], palette.dipoleColor, 3.2);
    }
    if (surface) for (let offset = 0; offset < surface.length; offset += 4) {
      const point = project(surface.subarray(offset, offset + 3));
      shapes.push({z: point[2], draw() {
        targetCtx.fillStyle = surface[offset + 3] < 0 ? "#ff8c83ac" : "#74c9ffa6";
        targetCtx.fillRect(point[0], point[1], 2.4, 2.4);
      }});
    }
    if (espMarkers) {
      for (const marker of espMarkers) {
        if (!Array.isArray(marker?.position)) continue;
        const [sx, sy, sz] = project(marker.position);
        const r = marker.global ? 5.5 : 4.2;
        shapes.push({z: sz + 0.05, draw() {
          targetCtx.beginPath();
          targetCtx.arc(sx, sy, r, 0, 2 * Math.PI);
          targetCtx.fillStyle = marker.kind === "min" ? "#2563eb" : "#ea580c";
          targetCtx.fill();
          targetCtx.strokeStyle = "#ffffff";
          targetCtx.lineWidth = 1.4;
          targetCtx.stroke();
          if (marker.label) {
            targetCtx.font = "700 10px ui-monospace, monospace";
            targetCtx.textAlign = "center";
            targetCtx.textBaseline = "middle";
            const w = targetCtx.measureText(marker.label).width + 8;
            targetCtx.fillStyle = marker.kind === "min" ? "rgba(30, 64, 175, 0.88)" : "rgba(194, 65, 12, 0.88)";
            targetCtx.fillRect(sx - w / 2, sy - 18, w, 14);
            targetCtx.fillStyle = "#ffffff";
            targetCtx.fillText(marker.label, sx, sy - 11);
          }
        }});
      }
    }
    if (!preview && overlays?.showQtaim && Array.isArray(overlays.qtaim?.criticalPoints)) {
      for (const cp of overlays.qtaim.criticalPoints) {
        if (!Array.isArray(cp.posAngstrom) || cp.posAngstrom.length !== 3) continue;
        const isBcp = cp.kind === "BCP";
        const pt = project(cp.posAngstrom);
        const path = cp.bondPathAngstrom;
        if (isBcp && Array.isArray(path) && path.length >= 6) {
          const pathColor = (cp.laplacian > 0) ? "#38bdf8" : "#f59e0b";
          for (let k = 0; k + 5 < path.length; k += 3) {
            const a = project([path[k], path[k + 1], path[k + 2]]);
            const b = project([path[k + 3], path[k + 4], path[k + 5]]);
            addLine(a, b, pathColor, 1.8);
          }
        }
        shapes.push({z: pt[2] + 0.05, draw() {
          targetCtx.beginPath();
          targetCtx.arc(pt[0], pt[1], isBcp ? 5 : 4, 0, 2 * Math.PI);
          targetCtx.fillStyle = isBcp ? "#f59e0b" : "#a855f7";
          targetCtx.fill();
          targetCtx.strokeStyle = "#ffffff";
          targetCtx.lineWidth = 1.2;
          targetCtx.stroke();
        }});
      }
    }
    shapes.sort((left, right) => left.z - right.z).forEach(shape => shape.draw());
    drawAnnotations2D(targetCtx, projected, model, pinnedAnnotations, selection, palette);
    if (!preview && overlays?.showBondOrders && Array.isArray(overlays.bondOrders)) {
      const metric = overlays.bondOrderMetric === "wiberg" ? "wiberg" : "mayer";
      targetCtx.font = "700 10.5px ui-monospace, SFMono-Regular, Menlo, monospace";
      targetCtx.textAlign = "center";
      targetCtx.textBaseline = "middle";
      for (const pair of overlays.bondOrders) {
        const val = pair?.[metric];
        if (!Number.isFinite(val) || val < 0.25) continue;
        const pA = xyz[pair.a], pB = xyz[pair.b];
        if (!pA || !pB) continue;
        const mid = project([(pA[0] + pB[0]) * 0.5, (pA[1] + pB[1]) * 0.5, (pA[2] + pB[2]) * 0.5]);
        const txt = val.toFixed(2);
        const w = targetCtx.measureText(txt).width + 8;
        targetCtx.fillStyle = "rgba(15, 23, 42, 0.84)";
        targetCtx.fillRect(mid[0] - w / 2, mid[1] - 7.5, w, 15);
        targetCtx.strokeStyle = "rgba(245, 158, 11, 0.85)";
        targetCtx.lineWidth = 1;
        targetCtx.strokeRect(mid[0] - w / 2, mid[1] - 7.5, w, 15);
        targetCtx.fillStyle = "#fef08a";
        targetCtx.fillText(txt, mid[0], mid[1] + 0.5);
      }
    }
  }

  function draw() {
    const {width, height} = canvas.getBoundingClientRect();
    if (!width || !height) return;
    const scale = Math.min(2, devicePixelRatio);
    const targetWidth = Math.round(width * scale);
    const targetHeight = Math.round(height * scale);
    if (targetWidth !== backingWidth || targetHeight !== backingHeight) {
      backingWidth = canvas.width = targetWidth;
      backingHeight = canvas.height = targetHeight;
    } else {
      context.setTransform(1, 0, 0, 1, 0, 0);
      context.clearRect(0, 0, backingWidth, backingHeight);
    }
    renderInto(context, width, height, scale, {paintBg: false, updateInteraction: true});
  }

  function pointerPosition(event) {
    const bounds = canvas.getBoundingClientRect();
    return [event.clientX - bounds.left, event.clientY - bounds.top];
  }

  function gesture(event) {
    const end = pointerPosition(event), {anchor, start, world, projectBack, dragThreshold} = down;
    const dragged = Math.hypot(end[0] - start[0], end[1] - start[1]) > dragThreshold;
    const point = projectBack(...end);
    if (!anchor) return {point, dragged};
    const target = projectBack(...end, anchor.z);
    const moved = model.coordinates.slice(3 * anchor.index, 3 * anchor.index + 3)
      .map((value, axis) => value + target[axis] - world[axis]);
    return {index: anchor.index, point, target, moved, dragged};
  }

  function twoPointerDistance() {
    const [first, second] = [...activePointers.values()];
    return Math.hypot(first[0] - second[0], first[1] - second[1]);
  }

  canvas.addEventListener("pointerdown", event => {
    if (event.button !== 0 || !unproject) return;
    canvas.setPointerCapture(event.pointerId);
    const start = pointerPosition(event);
    activePointers.set(event.pointerId, start);
    if (activePointers.size === 2) {
      down = preview = undefined;
      pinchDistance = twoPointerDistance();
      draw();
      return;
    }
    if (!event.isPrimary || activePointers.size > 1) return;
    const isTouch = event.pointerType === "touch";
    const hitSlop = isTouch ? 12 : 4;
    const anchor = hits.find(({x, y, radius}) => Math.hypot(x - start[0], y - start[1]) <= radius + hitSlop);
    down = {start, last: start, anchor, pointerId: event.pointerId, projectBack: unproject,
      dragThreshold: isTouch ? 8 : 4,
      world: anchor ? unproject(...start, anchor.z) : undefined};
    if (mode === "add") {
      const number = getElement();
      preview = {number, index: hits.length, point: anchor ? bondPosition(model, anchor.index, number) : unproject(...start)};
      draw();
    }
  });
  canvas.addEventListener("pointermove", event => {
    if (activePointers.has(event.pointerId)) {
      activePointers.set(event.pointerId, pointerPosition(event));
      if (activePointers.size === 2) {
        const nextDistance = twoPointerDistance();
        if (pinchDistance && nextDistance > 0) {
          zoom = Math.max(.35, Math.min(3, zoom * nextDistance / pinchDistance));
          pinchDistance = nextDistance;
          draw();
        }
        return;
      }
    }
    if (down?.pointerId !== event.pointerId) return;
    if (mode === "rotate" || (mode === "move" && !down.anchor)) {
      const position = pointerPosition(event);
      yaw += (position[0] - down.last[0]) * .012;
      pitch = clampPitch(pitch + (position[1] - down.last[1]) * .012);
      down.last = position; draw(); return;
    }
    const {index, point, moved, target, dragged} = gesture(event);
    if (mode === "move") preview = dragged ? {index, point: moved} : undefined;
    if (mode === "add") {
      const number = getElement();
      preview = {number, index: model?.numbers.length ?? 0,
        point: index === undefined ? point : bondPosition(model, index, number, dragged ? target : undefined)};
    }
    draw();
  });
  canvas.addEventListener("pointerup", event => {
    activePointers.delete(event.pointerId);
    if (activePointers.size < 2) pinchDistance = null;
    if (down?.pointerId !== event.pointerId) return;
    const pick = gesture(event);
    down = preview = undefined;
    if (mode !== "rotate") onPick?.(pick);
    draw();
  });
  canvas.addEventListener("pointercancel", event => {
    activePointers.delete(event.pointerId);
    if (activePointers.size < 2) pinchDistance = null;
    if (down?.pointerId === event.pointerId) { down = preview = undefined; draw(); }
  });
  canvas.addEventListener("lostpointercapture", event => {
    activePointers.delete(event.pointerId);
    if (activePointers.size < 2) pinchDistance = null;
    if (down?.pointerId === event.pointerId) { down = preview = undefined; draw(); }
  });
  canvas.addEventListener("wheel", event => {
    event.preventDefault(); zoom = Math.max(.35, Math.min(3, zoom * Math.exp(-.0015 * event.deltaY))); draw();
  }, {passive: false});
  canvas.parentElement.addEventListener("keydown", event => {
    const offsets = {ArrowLeft: [-.18, 0], ArrowRight: [.18, 0], ArrowUp: [0, -.18], ArrowDown: [0, .18]};
    if (!offsets[event.key]) return;
    event.preventDefault(); yaw += offsets[event.key][0]; pitch = clampPitch(pitch + offsets[event.key][1]); draw();
  });
  new ResizeObserver(draw).observe(canvas);
  return {
    set(input, arrows, volume, picked = [], mesh = null, nextOverlays = null) {
      if (input !== model && !retainFrame) frame = undefined;
      retainFrame = false; model = input; forces = arrows; surface = volume; surfaceMesh = mesh; selection = picked; overlays = nextOverlays; draw();
    },
    holdFit() { retainFrame = true; },
    setMode(next) { mode = next; down = preview = undefined; },
    reset() { yaw = -.23; pitch = -.31; zoom = 1; frame = undefined; draw(); },
    setOrientation(nextYaw, nextPitch) { yaw = nextYaw; pitch = clampPitch(nextPitch); draw(); },
    showLabels() { return showAtomIndices; },
    setShowLabels(enabled) { showAtomIndices = Boolean(enabled); draw(); return showAtomIndices; },
    style() { return viewStyle; },
    setStyle(next) {
      viewStyle = normalizeViewStyle(next);
      draw();
      return viewStyle;
    },
    background() { return viewBackground; },
    setBackground(next) {
      viewBackground = normalizeViewBackground(next);
      if (canvas.parentElement) canvas.parentElement.dataset.bg = viewBackground;
      draw();
      return viewBackground;
    },
    annotations() { return pinnedAnnotations.slice(); },
    setAnnotations(list) {
      pinnedAnnotations = Array.isArray(list) ? list.slice() : [];
      draw();
      return pinnedAnnotations.slice();
    },
    toPngDataUrl({scale = 2} = {}) {
      const {width, height} = canvas.getBoundingClientRect();
      if (!width || !height) {
        draw();
        return canvas.toDataURL("image/png");
      }
      const exportScale = Math.max(2, Math.min(3, Number(scale) || 2));
      const out = document.createElement("canvas");
      out.width = Math.round(width * exportScale);
      out.height = Math.round(height * exportScale);
      const outCtx = out.getContext("2d");
      renderInto(outCtx, width, height, exportScale, {paintBg: true, updateInteraction: false});
      const url = out.toDataURL("image/png");
      // Restore on-screen WebGL backing resolution after temporary HiDPI export.
      draw();
      return url;
    },
    hasWebGL() { return Boolean(glRenderer); },
    renderer() { return useWebGL && glRenderer ? "webgl2" : "2d"; },
    setRenderer(kind) {
      useWebGL = kind === "webgl2" && Boolean(glRenderer);
      draw();
      return this.renderer();
    },
  };
}

/** Place an atom at a covalent-radius distance, along a drag or away from crowded neighbors. */
export function bondPosition(model, index, number, target) {
  const anchor = model.coordinates.slice(index * 3, index * 3 + 3);
  const length = radiusOf(model.numbers[index]) + radiusOf(number);
  const position = direction => {
    const norm = Math.hypot(...direction);
    return anchor.map((value, axis) => value + length * direction[axis] / norm);
  };
  if (target) {
    const direction = target.map((value, axis) => value - anchor[axis]);
    if (Math.hypot(...direction) > 1e-8) return position(direction);
  }
  let best = -1, point;
  for (const x of [-1, 0, 1]) for (const y of [-1, 0, 1]) for (const z of [-1, 0, 1]) {
    if (!x && !y && !z) continue;
    const candidate = position([x, y, z]);
    const clearance = model.numbers.reduce((closest, _, neighbor) => neighbor === index ? closest : Math.min(closest,
      Math.hypot(...candidate.map((value, axis) => value - model.coordinates[neighbor * 3 + axis]))), Infinity);
    if (clearance > best) { point = candidate; best = clearance; }
  }
  return point;
}
