/** Publication-grade 3D viewport rendering styles, backgrounds, and live 3D annotations.
 *
 * Pure helpers shared by both the WebGL2 and 2D Canvas renderers in molecule.mjs
 * so molecular representations (Ball & Stick, Stick/Tube, Space-Filling CPK),
 * publication backgrounds (Theme, White, Transparent), and 3D distance/angle/
 * dihedral annotations stay visually consistent on screen and in 2x HiDPI PNG exports.
 */

export const VIEW_STYLES = ["ball-stick", "stick", "cpk"];
export const VIEW_BACKGROUNDS = ["theme", "white", "transparent"];

/** Standard van der Waals radii (Å) for Z = 1..118.
 * Values follow Bondi (1964), Mantina et al. (2009) for main-group elements,
 * and Alvarez (2013) crystallographic consensus radii for transition metals,
 * lanthanides, and actinides. */
const VDW_RADII = [
  0,
  1.20, 1.40,
  1.82, 1.53, 1.92, 1.70, 1.55, 1.52, 1.47, 1.54,
  2.27, 1.73, 1.84, 2.10, 1.80, 1.80, 1.75, 1.88,
  2.75, 2.31, 2.15, 2.11, 2.07, 2.06, 2.05, 2.04, 2.00, 1.97, 1.96, 2.01,
  1.87, 2.11, 1.85, 1.90, 1.85, 2.02,
  3.03, 2.49, 2.32, 2.23, 2.18, 2.17, 2.16, 2.13, 2.10, 2.10, 2.11, 2.18,
  1.93, 2.17, 2.06, 2.06, 1.98, 2.16,
  3.43, 2.68, 2.43, 2.42, 2.40, 2.39, 2.38, 2.36, 2.35, 2.34, 2.33, 2.31, 2.30, 2.29, 2.27, 2.26, 2.24,
  2.23, 2.22, 2.18, 2.16, 2.16, 2.13, 2.13, 2.14, 2.23,
  1.96, 2.02, 2.07, 1.97, 2.02, 2.20,
  3.48, 2.83, 2.47, 2.45, 2.43, 2.41, 2.39, 2.43, 2.44, 2.45, 2.44, 2.45, 2.45, 2.45, 2.46, 2.46, 2.46,
  2.20, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20, 2.20,
];

/** Return the van der Waals radius in Å for atomic number Z. */
export function vdwRadius(atomicNumber) {
  const z = Math.trunc(Number(atomicNumber));
  if (z >= 1 && z < VDW_RADII.length && VDW_RADII[z] > 0) return VDW_RADII[z];
  return 2.0;
}

/** Normalize a molecular representation identifier to a supported style. */
export function normalizeViewStyle(style) {
  return VIEW_STYLES.includes(style) ? style : "ball-stick";
}

/** Normalize a viewport background identifier to a supported preset. */
export function normalizeViewBackground(bg) {
  return VIEW_BACKGROUNDS.includes(bg) ? bg : "theme";
}

/** Return world-space radii and bond visibility for an atom in the active style.
 *
 * - `ball-stick`: classic covalent-inspired spheres with slender cylinders.
 * - `stick`: uniform tube cylinders with matching sphere caps so joints look seamless.
 * - `cpk`: authentic van der Waals space-filling spheres without bond cylinders.
 */
export function atomStyleSpec(atomicNumber, style = "ball-stick") {
  const mode = normalizeViewStyle(style);
  if (mode === "stick") {
    return {worldRadius: 0.115, bondRadius: 0.115, showBonds: true, showSymbol: false};
  }
  if (mode === "cpk") {
    return {worldRadius: vdwRadius(atomicNumber), bondRadius: 0, showBonds: false, showSymbol: true};
  }
  return {
    worldRadius: Number(atomicNumber) === 1 ? 0.19 : 0.31,
    bondRadius: 0.075,
    showBonds: true,
    showSymbol: true,
  };
}

/** Return contrast-tuned overlay/annotation colors for the selected viewport background. */
export function backgroundThemePalette(bg = "theme") {
  const mode = normalizeViewBackground(bg);
  if (mode === "white") {
    return {
      isLight: true,
      bond2d: "#66786e",
      selectionLine: "#b45309",
      selectionRing: "#d97706",
      forceColor: "#15803d",
      modeColor: "#0284c7",
      dipoleColor: "#d97706",
      labelText: "#10231e",
      labelPillBg: "rgba(255, 255, 255, 0.92)",
      labelPillText: "#10231e",
      pillBg: "rgba(255, 255, 255, 0.95)",
      pillBorder: "#1d5b47",
      pillText: "#10231e",
      liveBorder: "#b45309",
      leaderStroke: "#1d5b47",
      liveLeaderStroke: "#b45309",
      arcStroke: "#1d5b47",
      arcFill: "rgba(29, 91, 71, 0.12)",
      liveArcFill: "rgba(180, 83, 9, 0.12)",
    };
  }
  return {
    isLight: false,
    bond2d: "#a5b7ab",
    selectionLine: "#f2d371",
    selectionRing: "#f2d371",
    forceColor: "#d5f0a8",
    modeColor: "#38bdf8",
    dipoleColor: "#f59e0b",
    labelText: "#10231e",
    labelPillBg: "rgba(20, 41, 33, 0.88)",
    labelPillText: "#e7f6ea",
    pillBg: "rgba(13, 28, 22, 0.90)",
    pillBorder: "#6ad29c",
    pillText: "#ecf9f1",
    liveBorder: "#f2d371",
    leaderStroke: "#6ad29c",
    liveLeaderStroke: "#f2d371",
    arcStroke: "#6ad29c",
    arcFill: "rgba(106, 210, 156, 0.16)",
    liveArcFill: "rgba(242, 211, 113, 0.18)",
  };
}

/** Paint the selected publication background onto a 2D export canvas.
 * Leaves the buffer genuinely transparent (alpha = 0) when `bg === "transparent"`. */
export function paintExportBackground(ctx, width, height, bg = "theme") {
  const mode = normalizeViewBackground(bg);
  if (mode === "transparent") return;
  if (mode === "white") {
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, width, height);
    return;
  }
  // Match the CSS viewport radial gradient so Theme PNG exports mirror on-screen appearance.
  const cx = width * 0.5;
  const cy = height * 0.42;
  const radius = Math.hypot(width * 0.62, height * 0.62);
  const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, radius);
  grad.addColorStop(0, "#243c32");
  grad.addColorStop(0.78, "#11211b");
  grad.addColorStop(1, "#11211b");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);
}

/** Canonical deduplication key for a 2-, 3-, or 4-atom geometric annotation. */
export function annotationKey(atoms) {
  if (!Array.isArray(atoms) || atoms.length < 2 || atoms.length > 4) return "";
  const forward = atoms.join("-");
  const reverse = [...atoms].reverse().join("-");
  return forward <= reverse ? forward : reverse;
}

/** Compute geometric value and formatted label for 2 (distance), 3 (angle), or 4 (dihedral) atoms. */
export function computeAnnotation(model, atoms) {
  if (!model?.numbers?.length || !Array.isArray(model.coordinates) || !Array.isArray(atoms)) return null;
  if (atoms.length < 2 || atoms.length > 4) return null;
  const n = model.numbers.length;
  const unique = new Set(atoms);
  if (unique.size !== atoms.length) return null;
  for (const idx of atoms) {
    if (!Number.isInteger(idx) || idx < 0 || idx >= n) return null;
  }
  const pt = i => [model.coordinates[3 * i], model.coordinates[3 * i + 1], model.coordinates[3 * i + 2]];
  const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  const dot = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const cross = (u, v) => [
    u[1] * v[2] - u[2] * v[1],
    u[2] * v[0] - u[0] * v[2],
    u[0] * v[1] - u[1] * v[0],
  ];
  const norm = u => Math.hypot(u[0], u[1], u[2]);

  if (atoms.length === 2) {
    const [a, b] = atoms;
    const dist = norm(sub(pt(b), pt(a)));
    if (!Number.isFinite(dist)) return null;
    return {
      kind: "distance",
      atoms: [a, b],
      key: annotationKey([a, b]),
      value: dist,
      unit: "Å",
      label: `${dist.toFixed(3)} Å`,
    };
  }
  if (atoms.length === 3) {
    const [a, b, c] = atoms;
    const u = sub(pt(a), pt(b));
    const v = sub(pt(c), pt(b));
    const denom = norm(u) * norm(v);
    if (denom < 1e-12) return null;
    const cos = Math.max(-1, Math.min(1, dot(u, v) / denom));
    const deg = Math.acos(cos) * 180 / Math.PI;
    return {
      kind: "angle",
      atoms: [a, b, c],
      key: annotationKey([a, b, c]),
      value: deg,
      unit: "°",
      label: `${deg.toFixed(1)}°`,
    };
  }
  const [a, b, c, d] = atoms;
  const b1 = sub(pt(b), pt(a));
  const b2 = sub(pt(c), pt(b));
  const b3 = sub(pt(d), pt(c));
  const n1 = cross(b1, b2);
  const n2 = cross(b2, b3);
  const b2Norm = norm(b2);
  if (norm(n1) < 1e-12 || norm(n2) < 1e-12 || b2Norm < 1e-12) return null;
  const m1 = cross(n1, b2.map(v => v / b2Norm));
  const deg = Math.atan2(dot(m1, n2), dot(n1, n2)) * 180 / Math.PI;
  return {
    kind: "dihedral",
    atoms: [a, b, c, d],
    key: annotationKey([a, b, c, d]),
    value: deg,
    unit: "°",
    label: `φ ${deg.toFixed(1)}°`,
  };
}

function drawRoundedPill(ctx, x, y, text, {bg, border, textColor}) {
  ctx.save();
  ctx.font = "700 11.5px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  const padX = 7;
  const h = 21;
  const w = ctx.measureText(text).width + padX * 2;
  const rx = x - w / 2;
  const ry = y - h / 2;
  const r = 6;
  ctx.beginPath();
  ctx.moveTo(rx + r, ry);
  ctx.lineTo(rx + w - r, ry);
  ctx.quadraticCurveTo(rx + w, ry, rx + w, ry + r);
  ctx.lineTo(rx + w, ry + h - r);
  ctx.quadraticCurveTo(rx + w, ry + h, rx + w - r, ry + h);
  ctx.lineTo(rx + r, ry + h);
  ctx.quadraticCurveTo(rx, ry + h, rx, ry + h - r);
  ctx.lineTo(rx, ry + r);
  ctx.quadraticCurveTo(rx, ry, rx + r, ry);
  ctx.closePath();
  ctx.fillStyle = bg;
  ctx.fill();
  ctx.lineWidth = 1.25;
  ctx.strokeStyle = border;
  ctx.stroke();
  ctx.fillStyle = textColor;
  ctx.fillText(text, x, y + 0.5);
  ctx.restore();
}

/** Render pinned and active live 3D distance / angle / dihedral annotations on a 2D overlay canvas.
 * Works identically on top of WebGL2 and 2D Canvas views and bakes cleanly into 2x PNG exports. */
export function drawAnnotations2D(ctx, projected, model, pinnedList, activeSelection, palette) {
  if (!model || !Array.isArray(projected) || !projected.length) return;
  const items = [];
  const seen = new Set();
  if (Array.isArray(pinnedList)) {
    for (const raw of pinnedList) {
      const atoms = Array.isArray(raw) ? raw : raw?.atoms;
      const item = computeAnnotation(model, atoms);
      if (item && !seen.has(item.key)) {
        seen.add(item.key);
        items.push({...item, live: false});
      }
    }
  }
  if (Array.isArray(activeSelection) && activeSelection.length >= 2 && activeSelection.length <= 4) {
    const liveItem = computeAnnotation(model, activeSelection);
    if (liveItem && !seen.has(liveItem.key)) {
      items.push({...liveItem, live: true});
    }
  }
  if (!items.length) return;

  for (const item of items) {
    const strokeColor = item.live ? palette.liveLeaderStroke : palette.leaderStroke;
    const borderColor = item.live ? palette.liveBorder : palette.pillBorder;
    const fillArc = item.live ? palette.liveArcFill : palette.arcFill;
    const pts = item.atoms.map(i => projected[i]);
    if (pts.some(p => !p)) continue;

    ctx.save();
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = 1.7;
    ctx.setLineDash([5, 4]);
    ctx.lineCap = "round";

    if (item.kind === "distance") {
      const [p0, p1] = pts;
      ctx.beginPath();
      ctx.moveTo(p0[0], p0[1]);
      ctx.lineTo(p1[0], p1[1]);
      ctx.stroke();
      ctx.setLineDash([]);
      // Small crisp anchor ticks on endpoints.
      ctx.fillStyle = strokeColor;
      for (const p of [p0, p1]) {
        ctx.beginPath();
        ctx.arc(p[0], p[1], 2.8, 0, Math.PI * 2);
        ctx.fill();
      }
      // Offset pill slightly perpendicular to the bond so it never obscures the cylinder.
      const dx = p1[0] - p0[0];
      const dy = p1[1] - p0[1];
      const len = Math.hypot(dx, dy) || 1;
      let nx = -dy / len;
      let ny = dx / len;
      if (ny > 0) { nx = -nx; ny = -ny; }
      const mx = 0.5 * (p0[0] + p1[0]) + nx * 18;
      const my = 0.5 * (p0[1] + p1[1]) + ny * 18;
      drawRoundedPill(ctx, mx, my, item.label, {
        bg: palette.pillBg,
        border: borderColor,
        textColor: palette.pillText,
      });
    } else if (item.kind === "angle") {
      const [pA, pB, pC] = pts;
      ctx.beginPath();
      ctx.moveTo(pA[0], pA[1]);
      ctx.lineTo(pB[0], pB[1]);
      ctx.lineTo(pC[0], pC[1]);
      ctx.stroke();
      ctx.setLineDash([]);

      const angA = Math.atan2(pA[1] - pB[1], pA[0] - pB[0]);
      const angC = Math.atan2(pC[1] - pB[1], pC[0] - pB[0]);
      const dA = Math.hypot(pA[0] - pB[0], pA[1] - pB[1]);
      const dC = Math.hypot(pC[0] - pB[0], pC[1] - pB[1]);
      const arcR = Math.max(18, Math.min(40, 0.42 * Math.min(dA, dC)));
      // Choose the shortest angular sweep between rays BA and BC.
      let delta = angC - angA;
      while (delta > Math.PI) delta -= Math.PI * 2;
      while (delta < -Math.PI) delta += Math.PI * 2;
      const anticlockwise = delta < 0;

      ctx.beginPath();
      ctx.moveTo(pB[0], pB[1]);
      ctx.arc(pB[0], pB[1], arcR, angA, angA + delta, anticlockwise);
      ctx.closePath();
      ctx.fillStyle = fillArc;
      ctx.fill();

      ctx.beginPath();
      ctx.arc(pB[0], pB[1], arcR, angA, angA + delta, anticlockwise);
      ctx.strokeStyle = strokeColor;
      ctx.lineWidth = 1.8;
      ctx.stroke();

      const midAngle = angA + 0.5 * delta;
      const lx = pB[0] + Math.cos(midAngle) * (arcR + 18);
      const ly = pB[1] + Math.sin(midAngle) * (arcR + 18);
      drawRoundedPill(ctx, lx, ly, item.label, {
        bg: palette.pillBg,
        border: borderColor,
        textColor: palette.pillText,
      });
    } else if (item.kind === "dihedral") {
      const [pA, pB, pC, pD] = pts;
      ctx.beginPath();
      ctx.moveTo(pA[0], pA[1]);
      ctx.lineTo(pB[0], pB[1]);
      ctx.lineTo(pC[0], pC[1]);
      ctx.lineTo(pD[0], pD[1]);
      ctx.stroke();
      ctx.setLineDash([]);

      const dx = pC[0] - pB[0];
      const dy = pC[1] - pB[1];
      const len = Math.hypot(dx, dy) || 1;
      let nx = -dy / len;
      let ny = dx / len;
      if (ny > 0) { nx = -nx; ny = -ny; }
      const mx = 0.5 * (pB[0] + pC[0]) + nx * 20;
      const my = 0.5 * (pB[1] + pC[1]) + ny * 20;
      drawRoundedPill(ctx, mx, my, item.label, {
        bg: palette.pillBg,
        border: borderColor,
        textColor: palette.pillText,
      });
    }
    ctx.restore();
  }
}
