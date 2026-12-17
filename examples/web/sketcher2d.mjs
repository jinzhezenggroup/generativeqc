/** Clean-room, zero-dependency offline 2D chemical sketcher and instant pure-JS
 * 2D-graph -> 3D coordinate embedder + distance-geometry/steric relaxer.
 *
 * Designed to run 100% offline inside the GenerativeQC PWA without any CDN or
 * external runtime dependency. Pure graph and 3D embedding exports are directly
 * runnable in Node for unit testing.
 */
import {covalentRadius} from "./molecule.mjs";

const DEG = Math.PI / 180;

export const SKETCH_ELEMENTS = Object.freeze([
  {symbol: "C", z: 6, mass: 12.011, valences: [4], vdw: 1.70, color: "#3b4248", darkColor: "#cfd8dc"},
  {symbol: "N", z: 7, mass: 14.007, valences: [3], vdw: 1.55, color: "#2d5fd0", darkColor: "#78a9ff"},
  {symbol: "O", z: 8, mass: 15.999, valences: [2], vdw: 1.52, color: "#d63b2f", darkColor: "#ff7b72"},
  {symbol: "F", z: 9, mass: 18.998, valences: [1], vdw: 1.47, color: "#2b944f", darkColor: "#56d364"},
  {symbol: "P", z: 15, mass: 30.974, valences: [3, 5], vdw: 1.80, color: "#c96d12", darkColor: "#ffa657"},
  {symbol: "S", z: 16, mass: 32.06, valences: [2, 4, 6], vdw: 1.80, color: "#b39015", darkColor: "#f2cc60"},
  {symbol: "Cl", z: 17, mass: 35.45, valences: [1], vdw: 1.75, color: "#258c44", darkColor: "#56d364"},
  {symbol: "Br", z: 35, mass: 79.904, valences: [1], vdw: 1.85, color: "#9c3525", darkColor: "#f78166"},
  {symbol: "I", z: 53, mass: 126.904, valences: [1], vdw: 1.98, color: "#7c3fa8", darkColor: "#d2a8ff"},
  {symbol: "B", z: 5, mass: 10.81, valences: [3], vdw: 1.92, color: "#c96e52", darkColor: "#f5b59d"},
  {symbol: "Si", z: 14, mass: 28.085, valences: [4], vdw: 2.10, color: "#a17c58", darkColor: "#d9b796"},
  {symbol: "H", z: 1, mass: 1.008, valences: [1], vdw: 1.20, color: "#64748b", darkColor: "#cbd5e1"},
]);

const ELEMENT_BY_SYMBOL = new Map(SKETCH_ELEMENTS.map(e => [e.symbol, e]));

export function getElementMeta(symbol) {
  return ELEMENT_BY_SYMBOL.get(symbol) ?? ELEMENT_BY_SYMBOL.get("C");
}

function regularPolygonCoords(n) {
  // Place edge (0, 1) along vertical left side (length = 1.0) so bond-fusion aligns cleanly.
  const R = 1 / (2 * Math.sin(Math.PI / n));
  const halfAngle = Math.PI / n;
  const pts = [];
  for (let k = 0; k < n; ++k) {
    // k=0 at top-left, k=1 at bottom-left, going counter-clockwise so exterior lies to +x.
    const theta = Math.PI - halfAngle + (2 * Math.PI * k) / n;
    pts.push([R * Math.cos(theta), R * Math.sin(theta)]);
  }
  return pts;
}

function buildNaphthaleneStamp() {
  const s3 = Math.sqrt(3) / 2;
  // Shared vertical edge is (0, 1): (0, 0.5) to (0, -0.5).
  const atoms = [
    {element: "C", x: 0, y: -0.5},
    {element: "C", x: 0, y: 0.5},
    {element: "C", x: s3, y: 1.0},
    {element: "C", x: 2 * s3, y: 0.5},
    {element: "C", x: 2 * s3, y: -0.5},
    {element: "C", x: s3, y: -1.0},
    {element: "C", x: -s3, y: 1.0},
    {element: "C", x: -2 * s3, y: 0.5},
    {element: "C", x: -2 * s3, y: -0.5},
    {element: "C", x: -s3, y: -1.0},
  ];
  const bonds = [
    [0, 1, 2], [1, 2, 1], [2, 3, 2], [3, 4, 1], [4, 5, 2], [5, 0, 1],
    [1, 6, 1], [6, 7, 2], [7, 8, 1], [8, 9, 2], [9, 0, 1],
  ];
  return {atoms, bonds};
}

function buildIndoleStamp() {
  // Benzene ring on left, fused 5-membered pyrrole ring on right sharing edge (0, 1).
  const s3 = Math.sqrt(3) / 2;
  // Shared bond: 0 at (0, -0.5), 1 at (0, 0.5) (length 1.0).
  const pentAngle = 108 * DEG;
  const x2 = Math.sin(pentAngle); // ~0.9511
  const y2 = 0.5 + Math.cos(pentAngle); // ~0.1910 -> wait: interior angle 108 deg means exterior 72 deg.
  // Regular pentagon with left vertical edge (0, -0.5) -> (0, 0.5):
  const c72 = Math.cos(72 * DEG); // 0.3090
  const s72 = Math.sin(72 * DEG); // 0.9511
  const p2 = [s72, 0.5 + c72]; // (0.9511, 0.8090)
  const p4 = [s72, -0.5 - c72]; // (0.9511, -0.8090)
  const p3 = [s72 + Math.cos(36 * DEG) * Math.sin(54 * DEG) * 0 + s72 + Math.sin(36 * DEG), 0]; // length check:
  // Exact regular pentagon apex at x = s72 + cos(54 deg) = 0.9511 + 0.5878 = 1.5388, y = 0.
  const apexX = s72 + Math.cos(54 * DEG);
  void x2; void y2; void p3;
  const atoms = [
    {element: "C", x: 0, y: -0.5},
    {element: "C", x: 0, y: 0.5},
    {element: "C", x: -s3, y: 1.0},
    {element: "C", x: -2 * s3, y: 0.5},
    {element: "C", x: -2 * s3, y: -0.5},
    {element: "C", x: -s3, y: -1.0},
    {element: "N", x: p2[0], y: p2[1]},
    {element: "C", x: apexX, y: 0},
    {element: "C", x: p4[0], y: p4[1]},
  ];
  // Benzene Kekulé: 0=1, 2=3, 4=5; Pyrrole: 1-N6-C7=C8-0.
  const bonds = [
    [0, 1, 2], [1, 2, 1], [2, 3, 2], [3, 4, 1], [4, 5, 2], [5, 0, 1],
    [1, 6, 1], [6, 7, 1], [7, 8, 2], [8, 0, 1],
  ];
  return {atoms, bonds};
}

function ringFromPoly(n, elements, orders) {
  const pts = regularPolygonCoords(n);
  const atoms = pts.map(([x, y], i) => ({element: elements[i] ?? "C", x, y}));
  const bonds = [];
  for (let i = 0; i < n; ++i) {
    bonds.push([i, (i + 1) % n, orders[i] ?? 1]);
  }
  return {atoms, bonds};
}

export const RING_STAMPS = Object.freeze({
  benzene: {id: "benzene", labelZh: "苯环", labelEn: "Benzene", ...ringFromPoly(6, [], [2, 1, 2, 1, 2, 1])},
  cyclohexane: {id: "cyclohexane", labelZh: "环己烷", labelEn: "Cyclohexane", ...ringFromPoly(6, [], [1, 1, 1, 1, 1, 1])},
  cyclopentane: {id: "cyclopentane", labelZh: "环戊烷", labelEn: "Cyclopentane", ...ringFromPoly(5, [], [1, 1, 1, 1, 1])},
  pyridine: {id: "pyridine", labelZh: "吡啶", labelEn: "Pyridine", ...ringFromPoly(6, ["C", "C", "C", "N", "C", "C"], [2, 1, 2, 1, 2, 1])},
  pyrrole: {id: "pyrrole", labelZh: "吡咯", labelEn: "Pyrrole", ...ringFromPoly(5, ["C", "C", "C", "N", "C"], [2, 1, 1, 1, 1])},
  naphthalene: {id: "naphthalene", labelZh: "萘", labelEn: "Naphthalene", ...buildNaphthaleneStamp()},
  indole: {id: "indole", labelZh: "吲哚", labelEn: "Indole", ...buildIndoleStamp()},
});

// Fix pyrrole double bonds so C=C are on C0=C1 and C4=C2? Wait: in 5-ring [C0, C1, C2, N3, C4]:
// N3 is bonded to C2 (bond 2) and C4 (bond 3), both single. C4-C0 (bond 4) single, C0=C1 (bond 0) double, C1-C2 (bond 1) single?
// No! Pyrrole has TWO double bonds: C4=C0 and C1=C2 -> bonds [1, 2, 1, 1, 2]! Let's fix pyrrole cleanly!
RING_STAMPS.pyrrole.bonds = [[0, 1, 1], [1, 2, 2], [2, 3, 1], [3, 4, 1], [4, 0, 2]];

export const RING_STAMP_IDS = Object.keys(RING_STAMPS);

/** Functional group stamps: atom 0 attaches at (0, 0) with incoming bond along (-1, 0). */
export const GROUP_STAMPS = Object.freeze({
  oh: {
    id: "oh", label: "-OH",
    atoms: [{element: "O", x: 0, y: 0, charge: 0}],
    bonds: [],
  },
  nh2: {
    id: "nh2", label: "-NH₂",
    atoms: [{element: "N", x: 0, y: 0, charge: 0}],
    bonds: [],
  },
  cooh: {
    id: "cooh", label: "-COOH",
    atoms: [
      {element: "C", x: 0, y: 0, charge: 0},
      {element: "O", x: 0.5, y: -0.866, charge: 0},
      {element: "O", x: 0.5, y: 0.866, charge: 0},
    ],
    bonds: [[0, 1, 2], [0, 2, 1]],
  },
  no2: {
    id: "no2", label: "-NO₂",
    atoms: [
      {element: "N", x: 0, y: 0, charge: 1},
      {element: "O", x: 0.5, y: -0.866, charge: 0},
      {element: "O", x: 0.5, y: 0.866, charge: -1},
    ],
    bonds: [[0, 1, 2], [0, 2, 1]],
  },
  cn: {
    id: "cn", label: "-CN",
    atoms: [
      {element: "C", x: 0, y: 0, charge: 0},
      {element: "N", x: 1.0, y: 0, charge: 0},
    ],
    bonds: [[0, 1, 3]],
  },
  cf3: {
    id: "cf3", label: "-CF₃",
    atoms: [
      {element: "C", x: 0, y: 0, charge: 0},
      {element: "F", x: 0.5, y: -0.866, charge: 0},
      {element: "F", x: 1.0, y: 0, charge: 0},
      {element: "F", x: 0.5, y: 0.866, charge: 0},
    ],
    bonds: [[0, 1, 1], [0, 2, 1], [0, 3, 1]],
  },
  cho: {
    id: "cho", label: "-CHO",
    atoms: [
      {element: "C", x: 0, y: 0, charge: 0},
      {element: "O", x: 0.5, y: -0.866, charge: 0},
    ],
    bonds: [[0, 1, 2]],
  },
  och3: {
    id: "och3", label: "-OCH₃",
    atoms: [
      {element: "O", x: 0, y: 0, charge: 0},
      {element: "C", x: 0.866, y: -0.5, charge: 0},
    ],
    bonds: [[0, 1, 1]],
  },
  tbu: {
    id: "tbu", label: "-tBu",
    atoms: [
      {element: "C", x: 0, y: 0, charge: 0},
      {element: "C", x: 0.5, y: -0.866, charge: 0},
      {element: "C", x: 1.0, y: 0, charge: 0},
      {element: "C", x: 0.5, y: 0.866, charge: 0},
    ],
    bonds: [[0, 1, 1], [0, 2, 1], [0, 3, 1]],
  },
});

export const GROUP_STAMP_IDS = Object.keys(GROUP_STAMPS);

/** Compute implicit hydrogen count for an atom given explicit bond-order sum and formal charge. */
export function computeImplicitHydrogens(element, bondOrderSum, charge = 0) {
  if (element === "H") return 0;
  const meta = getElementMeta(element);
  const q = Number(charge) || 0;
  let targets;
  if (element === "C" || element === "Si") {
    targets = [Math.max(0, 4 - Math.abs(q))];
  } else if (element === "N") {
    targets = [Math.max(0, 3 + q)];
  } else if (element === "O") {
    targets = [Math.max(0, 2 + q)];
  } else if (element === "B") {
    targets = [Math.max(0, 3 - q)];
  } else if (element === "F" || element === "Cl" || element === "Br" || element === "I") {
    targets = [Math.max(0, 1 + q)];
  } else {
    targets = meta.valences.map(v => Math.max(0, v + q));
  }
  for (const v of targets) {
    if (bondOrderSum <= v) return v - bondOrderSum;
  }
  return 0;
}

/** Pure 2D molecular graph with undo/redo history, ring/group stamping, and valence summary. */
export class SketcherGraph {
  constructor() {
    this.atoms = [];
    this.bonds = [];
    this._nextAtomId = 1;
    this._nextBondId = 1;
    this._undoStack = [];
    this._redoStack = [];
  }

  _cloneState() {
    return {
      atoms: this.atoms.map(a => ({...a})),
      bonds: this.bonds.map(b => ({...b})),
      nextAtomId: this._nextAtomId,
      nextBondId: this._nextBondId,
    };
  }

  _restoreState(state) {
    this.atoms = state.atoms.map(a => ({...a}));
    this.bonds = state.bonds.map(b => ({...b}));
    this._nextAtomId = state.nextAtomId;
    this._nextBondId = state.nextBondId;
  }

  checkpoint() {
    this._undoStack.push(this._cloneState());
    if (this._undoStack.length > 60) this._undoStack.shift();
    this._redoStack.length = 0;
  }

  canUndo() { return this._undoStack.length > 0; }
  canRedo() { return this._redoStack.length > 0; }

  undo() {
    if (!this._undoStack.length) return false;
    this._redoStack.push(this._cloneState());
    this._restoreState(this._undoStack.pop());
    return true;
  }

  redo() {
    if (!this._redoStack.length) return false;
    this._undoStack.push(this._cloneState());
    this._restoreState(this._redoStack.pop());
    return true;
  }

  clear() {
    if (!this.atoms.length && !this.bonds.length) return;
    this.checkpoint();
    this.atoms = [];
    this.bonds = [];
  }

  getAtom(id) { return this.atoms.find(a => a.id === id) ?? null; }
  getBond(id) { return this.bonds.find(b => b.id === id) ?? null; }

  findBond(a, b) {
    return this.bonds.find(bond => (bond.a === a && bond.b === b) || (bond.a === b && bond.b === a)) ?? null;
  }

  incidentBonds(atomId) {
    return this.bonds.filter(b => b.a === atomId || b.b === atomId);
  }

  addAtom(element, x, y, charge = 0) {
    const meta = getElementMeta(element);
    const atom = {id: this._nextAtomId++, element: meta.symbol, z: meta.z, x, y, charge: Number(charge) || 0};
    this.atoms.push(atom);
    return atom;
  }

  addBond(aId, bId, order = 1, stereo = "none") {
    if (aId === bId) return null;
    const existing = this.findBond(aId, bId);
    if (existing) {
      existing.order = order;
      existing.stereo = order === 1 ? stereo : "none";
      if (stereo !== "none") {
        existing.a = aId;
        existing.b = bId;
      }
      return existing;
    }
    const bond = {
      id: this._nextBondId++,
      a: aId,
      b: bId,
      order: Math.max(1, Math.min(3, order)),
      stereo: order === 1 ? stereo : "none",
    };
    this.bonds.push(bond);
    return bond;
  }

  removeAtom(atomId) {
    this.atoms = this.atoms.filter(a => a.id !== atomId);
    this.bonds = this.bonds.filter(b => b.a !== atomId && b.b !== atomId);
  }

  removeBond(bondId) {
    this.bonds = this.bonds.filter(b => b.id !== bondId);
  }

  setAtomElement(atomId, element) {
    const atom = this.getAtom(atomId);
    if (!atom) return;
    const meta = getElementMeta(element);
    atom.element = meta.symbol;
    atom.z = meta.z;
  }

  adjustCharge(atomId, delta) {
    const atom = this.getAtom(atomId);
    if (!atom) return;
    atom.charge = Math.max(-4, Math.min(4, (atom.charge || 0) + delta));
  }

  /** Pick the most open 2D outgoing unit vector from an existing atom. */
  openAngleFromAtom(atomId) {
    const atom = this.getAtom(atomId);
    if (!atom) return 0;
    const neighbors = this.incidentBonds(atomId).map(b => this.getAtom(b.a === atomId ? b.b : b.a)).filter(Boolean);
    if (!neighbors.length) return -Math.PI / 6;
    if (neighbors.length === 1) {
      const dx = atom.x - neighbors[0].x;
      const dy = atom.y - neighbors[0].y;
      return Math.atan2(dy, dx) + (Math.PI / 3);
    }
    const angles = neighbors
      .map(n => Math.atan2(n.y - atom.y, n.x - atom.x))
      .sort((a, b) => a - b);
    let bestGap = -1;
    let bestAngle = 0;
    for (let i = 0; i < angles.length; ++i) {
      const a1 = angles[i];
      const a2 = i + 1 < angles.length ? angles[i + 1] : angles[0] + 2 * Math.PI;
      const gap = a2 - a1;
      if (gap > bestGap) {
        bestGap = gap;
        bestAngle = a1 + gap / 2;
      }
    }
    return bestAngle;
  }

  /** Stamp a ring/scaffold onto empty space, attached to an existing atom, or fused onto a bond. */
  stampRing(stampId, {x = 0, y = 0, attachAtomId = null, fuseBondId = null} = {}) {
    const stamp = RING_STAMPS[stampId];
    if (!stamp) throw new Error(`Unknown ring stamp: ${stampId}`);
    this.checkpoint();

    if (fuseBondId != null) {
      const bond = this.getBond(fuseBondId);
      if (bond) {
        const a0 = this.getAtom(bond.a);
        const a1 = this.getAtom(bond.b);
        if (a0 && a1) {
          // Fuse edge (0, 1) of stamp onto (a0, a1) oriented toward the side with fewer existing neighbors.
          const bx = a1.x - a0.x, by = a1.y - a0.y;
          const blen = Math.hypot(bx, by) || 1;
          const ux = bx / blen, uy = by / blen;
          // Candidate normals (+perp and -perp); test which side is freer.
          const s0 = stamp.atoms[0], s1 = stamp.atoms[1];
          const sdx = s1.x - s0.x, sdy = s1.y - s0.y;
          const slen = Math.hypot(sdx, sdy) || 1;
          const sux = sdx / slen, suy = sdy / slen;
          // Compute stamp centroid side relative to s0->s1.
          const scx = stamp.atoms.reduce((s, p) => s + p.x, 0) / stamp.atoms.length - s0.x;
          const scy = stamp.atoms.reduce((s, p) => s + p.y, 0) / stamp.atoms.length - s0.y;
          const stampSide = Math.sign(sux * scy - suy * scx) || 1;

          // Determine side of existing neighbors of a0 and a1.
          const midX = (a0.x + a1.x) / 2, midY = (a0.y + a1.y) / 2;
          let sideSum = 0;
          for (const nb of [...this.incidentBonds(a0.id), ...this.incidentBonds(a1.id)]) {
            const otherId = nb.a === a0.id || nb.a === a1.id ? nb.b : nb.a;
            if (otherId === a0.id || otherId === a1.id) continue;
            const other = this.getAtom(otherId);
            if (!other) continue;
            sideSum += ux * (other.y - midY) - uy * (other.x - midX);
          }
          const desiredSide = sideSum >= 0 ? -1 : 1;
          const flip = desiredSide !== stampSide ? -1 : 1;

          // Transform each stamp vertex (u along edge, v perpendicular).
          const mapIds = new Array(stamp.atoms.length);
          mapIds[0] = a0.id;
          mapIds[1] = a1.id;
          const px = -uy, py = ux;
          const spx = -suy, spy = sux;
          for (let i = 2; i < stamp.atoms.length; ++i) {
            const dx = stamp.atoms[i].x - s0.x;
            const dy = stamp.atoms[i].y - s0.y;
            const localU = (dx * sux + dy * suy) * (blen / slen);
            const localV = (dx * spx + dy * spy) * (blen / slen) * flip;
            const wx = a0.x + localU * ux + localV * px;
            const wy = a0.y + localU * uy + localV * py;
            const created = this.addAtom(stamp.atoms[i].element, wx, wy, stamp.atoms[i].charge || 0);
            mapIds[i] = created.id;
          }
          for (const [ia, ib, order] of stamp.bonds) {
            if ((ia === 0 && ib === 1) || (ia === 1 && ib === 0)) continue;
            this.addBond(mapIds[ia], mapIds[ib], order);
          }
          return mapIds;
        }
      }
    }

    if (attachAtomId != null) {
      const anchor = this.getAtom(attachAtomId);
      if (anchor) {
        const theta = this.openAngleFromAtom(attachAtomId);
        // Place stamp atom 0 at distance 1.0 along theta, orienting ring outward along theta.
        const cx = stamp.atoms.reduce((s, p) => s + p.x, 0) / stamp.atoms.length;
        const cy = stamp.atoms.reduce((s, p) => s + p.y, 0) / stamp.atoms.length;
        const s0 = stamp.atoms[0];
        const baseAngle = Math.atan2(cy - s0.y, cx - s0.x);
        const rot = theta - baseAngle;
        const cR = Math.cos(rot), sR = Math.sin(rot);
        const rootX = anchor.x + Math.cos(theta);
        const rootY = anchor.y + Math.sin(theta);
        const mapIds = stamp.atoms.map(a => {
          const dx = a.x - s0.x, dy = a.y - s0.y;
          return this.addAtom(a.element, rootX + dx * cR - dy * sR, rootY + dx * sR + dy * cR, a.charge || 0).id;
        });
        for (const [ia, ib, order] of stamp.bonds) {
          this.addBond(mapIds[ia], mapIds[ib], order);
        }
        this.addBond(anchor.id, mapIds[0], 1);
        return mapIds;
      }
    }

    // Place centered at (x, y).
    const cx = stamp.atoms.reduce((s, p) => s + p.x, 0) / stamp.atoms.length;
    const cy = stamp.atoms.reduce((s, p) => s + p.y, 0) / stamp.atoms.length;
    const mapIds = stamp.atoms.map(a =>
      this.addAtom(a.element, x + a.x - cx, y + a.y - cy, a.charge || 0).id,
    );
    for (const [ia, ib, order] of stamp.bonds) {
      this.addBond(mapIds[ia], mapIds[ib], order);
    }
    return mapIds;
  }

  /** Stamp a functional group onto an existing atom or standalone at (x, y). */
  stampGroup(groupId, {x = 0, y = 0, attachAtomId = null} = {}) {
    const group = GROUP_STAMPS[groupId];
    if (!group) throw new Error(`Unknown group stamp: ${groupId}`);
    this.checkpoint();

    if (attachAtomId != null) {
      const anchor = this.getAtom(attachAtomId);
      if (anchor) {
        const theta = this.openAngleFromAtom(attachAtomId);
        const cR = Math.cos(theta), sR = Math.sin(theta);
        const rootX = anchor.x + cR;
        const rootY = anchor.y + sR;
        const mapIds = group.atoms.map(a =>
          this.addAtom(a.element, rootX + a.x * cR - a.y * sR, rootY + a.x * sR + a.y * cR, a.charge || 0).id,
        );
        for (const [ia, ib, order] of group.bonds) {
          this.addBond(mapIds[ia], mapIds[ib], order);
        }
        this.addBond(anchor.id, mapIds[0], 1);
        return mapIds;
      }
    }

    // Standalone placement: anchor methyl C at (-1, 0) if multi-atom or place group directly.
    const mapIds = group.atoms.map(a =>
      this.addAtom(a.element, x + a.x, y + a.y, a.charge || 0).id,
    );
    for (const [ia, ib, order] of group.bonds) {
      this.addBond(mapIds[ia], mapIds[ib], order);
    }
    return mapIds;
  }

  implicitHydrogenCount(atomId) {
    const atom = this.getAtom(atomId);
    if (!atom) return 0;
    const orderSum = this.incidentBonds(atomId).reduce((sum, b) => sum + b.order, 0);
    return computeImplicitHydrogens(atom.element, orderSum, atom.charge);
  }

  /** Live molecular formula (Hill order), molecular weight (g/mol), total charge, and counts. */
  summary() {
    const counts = new Map();
    let totalCharge = 0;
    let totalAtoms = 0;
    for (const atom of this.atoms) {
      counts.set(atom.element, (counts.get(atom.element) || 0) + 1);
      totalCharge += atom.charge || 0;
      totalAtoms += 1;
      const impH = this.implicitHydrogenCount(atom.id);
      if (impH > 0) {
        counts.set("H", (counts.get("H") || 0) + impH);
        totalAtoms += impH;
      }
    }
    let mass = 0;
    for (const [sym, count] of counts.entries()) {
      mass += getElementMeta(sym).mass * count;
    }
    const ordered = [];
    if (counts.has("C")) ordered.push("C");
    if (counts.has("H") && counts.has("C")) ordered.push("H");
    const rest = [...counts.keys()].filter(s => !ordered.includes(s)).sort();
    ordered.push(...rest);
    const formula = ordered.map(sym => `${sym}${counts.get(sym) > 1 ? counts.get(sym) : ""}`).join("");
    return {
      formula,
      mass,
      totalCharge,
      heavyCount: this.atoms.length,
      totalAtoms,
    };
  }
}

// ---- Instant Pure-JS 2D Graph -> 3D Coordinate Embedding & Relaxation ----

function add3(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function sub3(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function scale3(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
function dot3(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}
function norm3(a) { return Math.hypot(a[0], a[1], a[2]); }
function unit3(a) {
  const n = norm3(a);
  return n > 1e-12 ? [a[0] / n, a[1] / n, a[2] / n] : null;
}

/** Find small rings (size 3..7) via bounded shortest-path search per edge. */
function detectSmallRings(n, adj) {
  const rings = [];
  const seen = new Set();
  for (let u = 0; u < n; ++u) {
    for (const v of adj[u]) {
      if (v <= u) continue;
      // Shortest path from u to v without using direct edge (u, v).
      const prev = new Int32Array(n).fill(-1);
      const dist = new Int32Array(n).fill(-1);
      dist[u] = 0;
      const queue = [u];
      let found = false;
      while (queue.length && !found) {
        const curr = queue.shift();
        if (dist[curr] >= 6) continue;
        for (const nxt of adj[curr]) {
          if ((curr === u && nxt === v) || (curr === v && nxt === u)) continue;
          if (dist[nxt] !== -1) continue;
          dist[nxt] = dist[curr] + 1;
          prev[nxt] = curr;
          if (nxt === v) { found = true; break; }
          queue.push(nxt);
        }
      }
      if (!found) continue;
      const cycle = [];
      let cur = v;
      while (cur !== -1) {
        cycle.push(cur);
        cur = prev[cur];
      }
      if (cycle.length < 3 || cycle.length > 7) continue;
      const key = [...cycle].sort((a, b) => a - b).join(",");
      if (!seen.has(key)) {
        seen.add(key);
        rings.push(cycle);
      }
    }
  }
  return rings;
}

function idealBondLength(zA, zB, order, isAromatic) {
  const lo = Math.min(zA, zB), hi = Math.max(zA, zB);
  if (lo === 1) {
    if (hi === 1) return 0.74;
    if (hi === 6) return isAromatic ? 1.087 : 1.09;
    if (hi === 7) return 1.01;
    if (hi === 8) return 0.96;
    if (hi === 9) return 0.92;
    if (hi === 15) return 1.42;
    if (hi === 16) return 1.34;
    if (hi === 17) return 1.27;
    return covalentRadius(hi) + 0.31;
  }
  if (lo === 6 && hi === 6) {
    if (order === 3) return 1.203;
    if (isAromatic) return 1.395;
    if (order === 2) return 1.34;
    return 1.53;
  }
  if (lo === 6 && hi === 7) {
    if (order === 3) return 1.157;
    if (isAromatic) return 1.34;
    if (order === 2) return 1.28;
    return 1.47;
  }
  if (lo === 6 && hi === 8) {
    if (order === 3) return 1.13;
    if (order === 2) return 1.21;
    return isAromatic ? 1.36 : 1.42;
  }
  if (lo === 6 && hi === 9) return 1.35;
  if (lo === 6 && hi === 17) return 1.77;
  if (lo === 6 && hi === 35) return 1.94;
  if (lo === 6 && hi === 53) return 2.14;
  if (lo === 7 && hi === 8) return order === 2 ? 1.22 : 1.36;
  const base = covalentRadius(lo) + covalentRadius(hi);
  if (order === 3) return base * 0.78;
  if (order === 2) return base * 0.87;
  if (isAromatic) return base * 0.91;
  return base;
}

function vdwRadius(z) {
  for (const el of SKETCH_ELEMENTS) {
    if (el.z === z) return el.vdw;
  }
  return covalentRadius(z) + 0.75;
}

/** Convert a 2D SketcherGraph (or plain {atoms, bonds} object) into a clean,
 * clash-free 3D molecule with implicit hydrogens, stereochemistry parity,
 * planar aromatic rings, chair cyclohexane, and 200-step distance-geometry relaxation. */
export function convert2dGraphTo3d(graph) {
  const started = performance.now();
  const rawAtoms = graph?.atoms ?? [];
  const rawBonds = graph?.bonds ?? [];
  if (!rawAtoms.length) {
    throw new Error("2D sketch is empty.");
  }

  const nHeavy = rawAtoms.length;
  const idToIdx = new Map(rawAtoms.map((a, idx) => [a.id, idx]));
  const adj = Array.from({length: nHeavy}, () => []);
  const bondMap = new Map();
  const bondKey = (i, j) => (i < j ? `${i}:${j}` : `${j}:${i}`);

  const heavyBonds = [];
  for (const b of rawBonds) {
    const ia = idToIdx.get(b.a);
    const ib = idToIdx.get(b.b);
    if (ia === undefined || ib === undefined || ia === ib) continue;
    if (bondMap.has(bondKey(ia, ib))) continue;
    const entry = {a: ia, b: ib, order: b.order || 1, stereo: b.stereo || "none"};
    heavyBonds.push(entry);
    bondMap.set(bondKey(ia, ib), entry);
    adj[ia].push(ib);
    adj[ib].push(ia);
  }

  // Detect rings and classify planar aromatic vs saturated chair rings.
  const rings = detectSmallRings(nHeavy, adj);
  const planarRings = [];
  const chairRings = [];
  const aromaticAtom = new Uint8Array(nHeavy);
  const aromaticBondKeys = new Set();

  for (const ring of rings) {
    let doubleBonds = 0;
    let heteroDonor = 0;
    let allSp2OrHetero = true;
    for (let k = 0; k < ring.length; ++k) {
      const u = ring[k], v = ring[(k + 1) % ring.length];
      const b = bondMap.get(bondKey(u, v));
      if (b && b.order === 2) doubleBonds += 1;
      const hasDouble = adj[u].some(w => bondMap.get(bondKey(u, w))?.order >= 2);
      const el = rawAtoms[u].element;
      if (!hasDouble) {
        if ((el === "N" || el === "O" || el === "S") && ring.length === 5) heteroDonor += 1;
        else allSp2OrHetero = false;
      }
    }
    const isPlanar = (ring.length === 6 && doubleBonds >= 3) ||
      (ring.length === 5 && doubleBonds >= 2 && (heteroDonor >= 1 || allSp2OrHetero)) ||
      (allSp2OrHetero && doubleBonds >= 2);
    if (isPlanar) {
      planarRings.push(ring);
      for (let k = 0; k < ring.length; ++k) {
        aromaticAtom[ring[k]] = 1;
        aromaticBondKeys.add(bondKey(ring[k], ring[(k + 1) % ring.length]));
      }
    } else if (ring.length === 6 && doubleBonds === 0) {
      chairRings.push(ring);
    }
  }

  // Hybridization per heavy atom.
  const hyb = new Array(nHeavy);
  for (let i = 0; i < nHeavy; ++i) {
    let dbl = 0, trp = 0;
    for (const j of adj[i]) {
      const o = bondMap.get(bondKey(i, j))?.order ?? 1;
      if (o === 2) dbl += 1;
      if (o === 3) trp += 1;
    }
    if (trp >= 1 || dbl >= 2) hyb[i] = "sp";
    else if (dbl === 1 || aromaticAtom[i]) hyb[i] = "sp2";
    else hyb[i] = "sp3";
  }

  // Compute median 2D bond length to scale 2D layout into Angstroms cleanly.
  const lengths2d = heavyBonds
    .map(b => Math.hypot(rawAtoms[b.b].x - rawAtoms[b.a].x, rawAtoms[b.b].y - rawAtoms[b.a].y))
    .filter(d => d > 1e-4)
    .sort((a, b) => a - b);
  const median2d = lengths2d.length ? lengths2d[Math.floor(lengths2d.length / 2)] : 1.0;
  const scale2d = 1.45 / median2d;

  // Initial 3D positions for heavy atoms: map canvas (x, y) -> (x*s, -y*s, z0).
  const numbers = rawAtoms.map(a => getElementMeta(a.element).z);
  const pos = rawAtoms.map(a => [a.x * scale2d, -a.y * scale2d, 0]);

  // Apply chair puckering to saturated 6-membered rings.
  for (const ring of chairRings) {
    for (let k = 0; k < ring.length; ++k) {
      if (!aromaticAtom[ring[k]]) {
        pos[ring[k]][2] = k % 2 === 0 ? 0.255 : -0.255;
      }
    }
  }

  // Apply wedge/dash stereochemistry z-offsets (wedge -> +Z out of page, dash -> -Z into page).
  const stereoInfo = new Map(); // centerIdx -> [{neighborIdx, sign: +1 | -1}]
  for (const b of heavyBonds) {
    if (b.stereo === "wedge" || b.stereo === "dash") {
      const sign = b.stereo === "wedge" ? 1 : -1;
      pos[b.b][2] = sign * 0.90;
      if (!stereoInfo.has(b.a)) stereoInfo.set(b.a, []);
      stereoInfo.get(b.a).push({neighbor: b.b, sign});
    }
  }

  // Add subtle deterministic staggered z-perturbation for flat sp3 non-ring chains/branches
  // (e.g. -CF3, -tBu, ethanol) so 3D relaxation expands out of the XY plane cleanly.
  for (let i = 0; i < nHeavy; ++i) {
    if (hyb[i] !== "sp3" || aromaticAtom[i]) continue;
    const flatNeighbors = adj[i].filter(j => Math.abs(pos[j][2]) < 1e-6 && !aromaticAtom[j]);
    if (adj[i].length >= 3 && flatNeighbors.length >= 2) {
      // Spread non-planar tetrahedral substituents alternating +Z / -Z.
      let alt = 1;
      for (const j of flatNeighbors) {
        if (Math.abs(pos[j][2]) < 1e-6 && !stereoInfo.has(i)) {
          pos[j][2] = alt * 0.55;
          alt = -alt;
        }
      }
    } else if (Math.abs(pos[i][2]) < 1e-6 && !stereoInfo.has(i)) {
      pos[i][2] = (i % 2 === 0 ? 1 : -1) * 0.18;
    }
  }
  // Keep planar aromatic rings strictly at z = 0 initially.
  for (let i = 0; i < nHeavy; ++i) {
    if (aromaticAtom[i]) pos[i][2] = 0;
  }

  // Build full bond list + implicit hydrogens.
  const allBonds = heavyBonds.map(b => ({
    a: b.a,
    b: b.b,
    order: b.order,
    isAromatic: aromaticBondKeys.has(bondKey(b.a, b.b)),
    d0: idealBondLength(numbers[b.a], numbers[b.b], b.order, aromaticBondKeys.has(bondKey(b.a, b.b))),
  }));
  const fullAdj = adj.map(list => list.slice());
  const fullHyb = hyb.slice();

  // Add implicit hydrogens in chemically idealized 3D directions.
  for (let i = 0; i < nHeavy; ++i) {
    const orderSum = heavyBonds.reduce((s, b) => (b.a === i || b.b === i ? s + b.order : s), 0);
    const impH = computeImplicitHydrogens(rawAtoms[i].element, orderSum, rawAtoms[i].charge || 0);
    if (impH <= 0) continue;

    const dXH = idealBondLength(numbers[i], 1, 1, Boolean(aromaticAtom[i]));
    const center = pos[i];
    const nbrDirs = fullAdj[i].map(j => unit3(sub3(pos[j], center))).filter(Boolean);
    const hDirs = [];

    if (nbrDirs.length === 0) {
      if (impH === 1) hDirs.push([1, 0, 0]);
      else if (impH === 2) {
        const half = (numbers[i] === 8 ? 52.25 : 60) * DEG;
        hDirs.push([Math.sin(half), Math.cos(half), 0], [-Math.sin(half), Math.cos(half), 0]);
      } else if (impH === 3) {
        const tilt = numbers[i] === 7 ? 20 * DEG : 0;
        for (let k = 0; k < 3; ++k) {
          const phi = k * 120 * DEG;
          hDirs.push([Math.cos(tilt) * Math.cos(phi), Math.cos(tilt) * Math.sin(phi), -Math.sin(tilt)]);
        }
      } else {
        const a = 1 / Math.sqrt(3);
        hDirs.push([a, a, a], [-a, -a, a], [-a, a, -a], [a, -a, -a]);
      }
    } else if (nbrDirs.length === 1) {
      const u1 = nbrDirs[0];
      const w = scale3(u1, -1);
      const ref = Math.abs(w[2]) < 0.85 ? [0, 0, 1] : [1, 0, 0];
      const u = unit3(cross3(ref, w)) ?? [1, 0, 0];
      const v = cross3(w, u);
      if (hyb[i] === "sp") {
        hDirs.push(w);
      } else if (hyb[i] === "sp2") {
        // Place in the XY plane when u1 lies in XY (e.g. -CHO, =CH2, -COOH).
        const inPlanePerp = unit3(cross3([0, 0, 1], u1)) ?? u;
        const c60 = 0.5, s60 = Math.sqrt(3) / 2;
        if (impH === 1) {
          hDirs.push(unit3(add3(scale3(w, c60), scale3(inPlanePerp, s60))));
        } else {
          hDirs.push(
            unit3(add3(scale3(w, c60), scale3(inPlanePerp, s60))),
            unit3(add3(scale3(w, c60), scale3(inPlanePerp, -s60))),
          );
        }
      } else {
        const cosT = numbers[i] === 8 ? Math.cos(75.5 * DEG) : 1 / 3;
        const sinT = Math.sqrt(Math.max(0, 1 - cosT * cosT));
        for (let k = 0; k < impH; ++k) {
          const phi = (k * 120 + 30) * DEG;
          hDirs.push(unit3(add3(scale3(w, cosT), add3(scale3(u, sinT * Math.cos(phi)), scale3(v, sinT * Math.sin(phi))))));
        }
      }
    } else if (nbrDirs.length === 2) {
      const bis = unit3(scale3(add3(nbrDirs[0], nbrDirs[1]), -1)) ?? [0, 1, 0];
      const perp = unit3(cross3(nbrDirs[0], nbrDirs[1])) ?? [0, 0, 1];
      if (impH === 1) {
        if (hyb[i] === "sp2") {
          hDirs.push(bis);
        } else {
          // sp3 with 2 neighbors + 1 H (e.g. secondary amine NH): pyramidal tilt.
          hDirs.push(unit3(add3(scale3(bis, Math.cos(35 * DEG)), scale3(perp, Math.sin(35 * DEG)))));
        }
      } else {
        const cH = Math.cos(54.735 * DEG), sH = Math.sin(54.735 * DEG);
        hDirs.push(
          unit3(add3(scale3(bis, cH), scale3(perp, sH))),
          unit3(add3(scale3(bis, cH), scale3(perp, -sH))),
        );
      }
    } else {
      // 3 neighbors + 1 H (e.g. tertiary CH or chiral center).
      let dir = unit3(scale3(add3(add3(nbrDirs[0], nbrDirs[1]), nbrDirs[2]), -1));
      const stereoList = stereoInfo.get(i);
      if (stereoList?.length) {
        // Place implicit H strictly on the opposite Z side of the wedge/dash bond!
        const oppositeZ = -stereoList[0].sign;
        if (!dir || Math.abs(dir[2]) < 0.35 || Math.sign(dir[2]) !== oppositeZ) {
          dir = unit3([dir ? dir[0] * 0.35 : 0, dir ? dir[1] * 0.35 : 0, oppositeZ * 0.94]);
        }
      } else if (!dir) {
        dir = [0, 0, 1];
      }
      hDirs.push(dir);
    }

    for (const dir of hDirs) {
      const hIdx = numbers.length;
      numbers.push(1);
      pos.push(add3(center, scale3(dir, dXH)));
      fullAdj.push([i]);
      fullAdj[i].push(hIdx);
      fullHyb.push("sp3");
      allBonds.push({a: i, b: hIdx, order: 1, isAromatic: false, d0: dXH});
    }
  }

  const N = numbers.length;

  // Build 1-3 angle distance restraints for every bonded triple (a - b - c).
  const bondedPairSet = new Set();
  const bondLenLookup = new Map();
  for (const b of allBonds) {
    const k = bondKey(b.a, b.b);
    bondedPairSet.add(k);
    bondLenLookup.set(k, b.d0);
  }
  const ring5Atoms = new Set(planarRings.filter(r => r.length === 5).flat());
  const anglePairs = [];
  const anglePairSet = new Set();
  for (let b = 0; b < N; ++b) {
    const nbrs = fullAdj[b];
    if (nbrs.length < 2) continue;
    let thetaDeg;
    if (fullHyb[b] === "sp") thetaDeg = 180;
    else if (fullHyb[b] === "sp2") thetaDeg = 120;
    else if (numbers[b] === 8) thetaDeg = 104.5;
    else if (numbers[b] === 7) thetaDeg = 107.0;
    else thetaDeg = 109.4712;

    for (let p = 0; p < nbrs.length; ++p) {
      for (let q = p + 1; q < nbrs.length; ++q) {
        const a = nbrs[p], c = nbrs[q];
        const kAC = bondKey(a, c);
        if (bondedPairSet.has(kAC)) continue;
        let deg = thetaDeg;
        // Inside a planar 5-membered ring, interior angle is 108 deg; exterior is 126 deg.
        if (ring5Atoms.has(b)) {
          const inSame5 = planarRings.some(r => r.length === 5 && r.includes(a) && r.includes(b) && r.includes(c));
          deg = inSame5 ? 108 : 126;
        }
        const dab = bondLenLookup.get(bondKey(a, b)) ?? 1.4;
        const dbc = bondLenLookup.get(bondKey(b, c)) ?? 1.4;
        const d13 = Math.sqrt(Math.max(0.1, dab * dab + dbc * dbc - 2 * dab * dbc * Math.cos(deg * DEG)));
        anglePairs.push({a, c, d0: d13});
        anglePairSet.add(kAC);
      }
    }
  }

  // Planarity groups: each planar ring (including directly attached exocyclic atoms) + non-ring sp2 centers.
  const planarityGroups = [];
  for (const ring of planarRings) {
    const group = new Set(ring);
    for (const u of ring) {
      for (const v of fullAdj[u]) group.add(v);
    }
    planarityGroups.push([...group]);
  }
  for (let i = 0; i < nHeavy; ++i) {
    if (hyb[i] === "sp2" && !aromaticAtom[i] && fullAdj[i].length === 3) {
      planarityGroups.push([i, ...fullAdj[i]]);
    }
  }

  // Chiral volume restraints for tetrahedral centers carrying wedge/dash stereo bonds.
  const chiralRestraints = [];
  for (const [centerIdx, list] of stereoInfo.entries()) {
    if (fullAdj[centerIdx].length !== 4) continue;
    const nbrs = fullAdj[centerIdx];
    // Record initial signed tetrahedral volume (guaranteed to match wedge/dash parity from above).
    const v0 = sub3(pos[nbrs[0]], pos[centerIdx]);
    const v1 = sub3(pos[nbrs[1]], pos[centerIdx]);
    const v2 = sub3(pos[nbrs[2]], pos[centerIdx]);
    const v3 = sub3(pos[nbrs[3]], pos[centerIdx]);
    const vol = dot3(sub3(v1, v0), cross3(sub3(v2, v0), sub3(v3, v0))) / 6;
    const targetSign = vol >= 0 ? 1 : -1;
    // Also store reference to the stereo bond(s) so if vol happened to be tiny we enforce wedge=+Z / dash=-Z.
    const refSign = Math.abs(vol) > 0.05 ? targetSign : list[0].sign;
    chiralRestraints.push({center: centerIdx, nbrs, sign: refSign});
  }

  // Build 1-4 pair set to soften steric cutoff slightly for dihedral neighbors.
  const pair14Set = new Set();
  for (const b of allBonds) {
    for (const u of fullAdj[b.a]) {
      if (u === b.b) continue;
      for (const v of fullAdj[b.b]) {
        if (v === b.a || v === u) continue;
        pair14Set.add(bondKey(u, v));
      }
    }
  }

  // Precompute non-bonded pair list once (zero string allocations inside the 220-step loop).
  const nonBondedPairs = [];
  for (let i = 0; i < N; ++i) {
    for (let j = i + 1; j < N; ++j) {
      const k = bondKey(i, j);
      if (bondedPairSet.has(k) || anglePairSet.has(k)) continue;
      const rMinBase = 0.68 * (vdwRadius(numbers[i]) + vdwRadius(numbers[j]));
      const rMin = pair14Set.has(k) ? rMinBase * 0.85 : rMinBase;
      nonBondedPairs.push({i, j, rMin, rMin2: rMin * rMin});
    }
  }

  // Fast 220-step damped momentum relaxation (< 5 ms).
  // Stability: 2 * (kBond + 2*kAngle) * dt < 0.7 prevents stiff-spring oscillation.
  const grad = Array.from({length: N}, () => [0, 0, 0]);
  const vel = Array.from({length: N}, () => [0, 0, 0]);
  const steps = 220;
  const dt = 0.0045;
  const damping = 0.84;
  const kBond = 45.0;
  const kAngle = 18.0;
  const kPlanar = 28.0;
  const kRepel = 14.0;
  const kChiral = 20.0;

  for (let iter = 0; iter < steps; ++iter) {
    for (let i = 0; i < N; ++i) {
      grad[i][0] = 0; grad[i][1] = 0; grad[i][2] = 0;
    }

    // 1. Bond stretching.
    for (const b of allBonds) {
      const dx = pos[b.b][0] - pos[b.a][0];
      const dy = pos[b.b][1] - pos[b.a][1];
      const dz = pos[b.b][2] - pos[b.a][2];
      const d = Math.hypot(dx, dy, dz) || 1e-6;
      const f = (2 * kBond * (d - b.d0)) / d;
      grad[b.a][0] -= f * dx; grad[b.a][1] -= f * dy; grad[b.a][2] -= f * dz;
      grad[b.b][0] += f * dx; grad[b.b][1] += f * dy; grad[b.b][2] += f * dz;
    }

    // 2. 1-3 angle distance restraints.
    for (const ap of anglePairs) {
      const dx = pos[ap.c][0] - pos[ap.a][0];
      const dy = pos[ap.c][1] - pos[ap.a][1];
      const dz = pos[ap.c][2] - pos[ap.a][2];
      const d = Math.hypot(dx, dy, dz) || 1e-6;
      const f = (2 * kAngle * (d - ap.d0)) / d;
      grad[ap.a][0] -= f * dx; grad[ap.a][1] -= f * dy; grad[ap.a][2] -= f * dz;
      grad[ap.c][0] += f * dx; grad[ap.c][1] += f * dy; grad[ap.c][2] += f * dz;
    }

    // 3. Planarity restraints (rings + sp2 centers).
    for (const grp of planarityGroups) {
      let cx = 0, cy = 0, cz = 0;
      for (const idx of grp) { cx += pos[idx][0]; cy += pos[idx][1]; cz += pos[idx][2]; }
      cx /= grp.length; cy /= grp.length; cz /= grp.length;
      // Estimate normal from first two non-collinear centered vectors (fallback +Z).
      let nx = 0, ny = 0, nz = 0;
      const p0 = pos[grp[0]];
      for (let a = 1; a < grp.length - 1; ++a) {
        const u = [pos[grp[a]][0] - p0[0], pos[grp[a]][1] - p0[1], pos[grp[a]][2] - p0[2]];
        const v = [pos[grp[a + 1]][0] - p0[0], pos[grp[a + 1]][1] - p0[1], pos[grp[a + 1]][2] - p0[2]];
        const cr = cross3(u, v);
        if (norm3(cr) > 1e-4) {
          if (nx === 0 && ny === 0 && nz === 0) { nx = cr[0]; ny = cr[1]; nz = cr[2]; }
          else {
            const sgn = nx * cr[0] + ny * cr[1] + nz * cr[2] >= 0 ? 1 : -1;
            nx += sgn * cr[0]; ny += sgn * cr[1]; nz += sgn * cr[2];
          }
        }
      }
      const nLen = Math.hypot(nx, ny, nz);
      if (nLen > 1e-6) { nx /= nLen; ny /= nLen; nz /= nLen; }
      else { nx = 0; ny = 0; nz = 1; }
      for (const idx of grp) {
        const distPlane = (pos[idx][0] - cx) * nx + (pos[idx][1] - cy) * ny + (pos[idx][2] - cz) * nz;
        const f = 2 * kPlanar * distPlane;
        grad[idx][0] += f * nx;
        grad[idx][1] += f * ny;
        grad[idx][2] += f * nz;
      }
    }

    // 4. Chiral volume parity restraints.
    for (const ch of chiralRestraints) {
      const [i0, i1, i2, i3] = ch.nbrs;
      const a = sub3(pos[i1], pos[i0]);
      const b = sub3(pos[i2], pos[i0]);
      const c = sub3(pos[i3], pos[i0]);
      const bxc = cross3(b, c);
      const vol = dot3(a, bxc) / 6;
      const targetVol = ch.sign * 0.52;
      if (vol * ch.sign < 0.48) {
        const factor = 2 * kChiral * (vol - targetVol) / 6;
        const cxa = cross3(c, a);
        const axb = cross3(a, b);
        for (let d = 0; d < 3; ++d) {
          grad[i1][d] += factor * bxc[d];
          grad[i2][d] += factor * cxa[d];
          grad[i3][d] += factor * axb[d];
          grad[i0][d] -= factor * (bxc[d] + cxa[d] + axb[d]);
        }
      }
    }

    // 5. Non-bonded steric clash repulsion.
    for (const pair of nonBondedPairs) {
      const {i, j, rMin, rMin2} = pair;
      const dx = pos[j][0] - pos[i][0];
      const dy = pos[j][1] - pos[i][1];
      const dz = pos[j][2] - pos[i][2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 >= rMin2) continue;
      const d = Math.sqrt(d2) || 1e-4;
      const f = (2 * kRepel * (d - rMin)) / d; // negative -> pushes apart
      grad[i][0] -= f * dx; grad[i][1] -= f * dy; grad[i][2] -= f * dz;
      grad[j][0] += f * dx; grad[j][1] += f * dy; grad[j][2] += f * dz;
    }

    // Damped momentum step with uphill brake and per-atom displacement clamp (0.10 Å/step).
    for (let i = 0; i < N; ++i) {
      const vg = vel[i][0] * grad[i][0] + vel[i][1] * grad[i][1] + vel[i][2] * grad[i][2];
      const damp = vg > 0 ? 0.25 : damping;
      vel[i][0] = vel[i][0] * damp - dt * grad[i][0];
      vel[i][1] = vel[i][1] * damp - dt * grad[i][1];
      vel[i][2] = vel[i][2] * damp - dt * grad[i][2];
      const stepLen = Math.hypot(vel[i][0], vel[i][1], vel[i][2]);
      const cap = stepLen > 0.10 ? 0.10 / stepLen : 1;
      pos[i][0] += vel[i][0] * cap;
      pos[i][1] += vel[i][1] * cap;
      pos[i][2] += vel[i][2] * cap;
    }
  }

  // Center 3D coordinates at origin.
  let cx = 0, cy = 0, cz = 0;
  for (let i = 0; i < N; ++i) { cx += pos[i][0]; cy += pos[i][1]; cz += pos[i][2]; }
  cx /= N; cy /= N; cz /= N;
  const coordinates = new Array(3 * N);
  for (let i = 0; i < N; ++i) {
    coordinates[3 * i] = pos[i][0] - cx;
    coordinates[3 * i + 1] = pos[i][1] - cy;
    coordinates[3 * i + 2] = pos[i][2] - cz;
  }

  const totalCharge = rawAtoms.reduce((s, a) => s + (Number(a.charge) || 0), 0);
  const totalElectrons = numbers.reduce((s, z) => s + z, 0) - totalCharge;
  const multiplicity = totalElectrons % 2 === 0 ? 1 : 2;
  const summary = graph instanceof SketcherGraph ? graph.summary() : null;

  return {
    numbers,
    coordinates,
    charge: totalCharge,
    multiplicity,
    formula: summary?.formula ?? "",
    mass: summary?.mass ?? 0,
    elapsedMs: performance.now() - started,
  };
}

// ---- Interactive HTML5 <canvas> 2D Sketcher Controller ----

export function createSketcher2D(canvas, {onChange = () => {}} = {}) {
  const ctx = canvas.getContext("2d");
  const graph = new SketcherGraph();
  const state = {
    tool: "bond1", // select | bond1 | bond2 | bond3 | wedge | dash | erase | charge+ | charge- | ring:<id> | group:<id>
    element: "C",
    scale: 44, // pixels per bond unit
    panX: 0,
    panY: 0,
    hoverAtomId: null,
    hoverBondId: null,
    drag: null, // {kind: "move"|"bond", atomId, startX, startY, curX, curY, moved}
  };

  function worldToScreen(wx, wy) {
    const rect = canvas.getBoundingClientRect();
    return [rect.width / 2 + state.panX + wx * state.scale, rect.height / 2 + state.panY + wy * state.scale];
  }

  function screenToWorld(sx, sy) {
    const rect = canvas.getBoundingClientRect();
    return [(sx - rect.width / 2 - state.panX) / state.scale, (sy - rect.height / 2 - state.panY) / state.scale];
  }

  function hitTestAtom(sx, sy, radius = 15) {
    let best = null, bestD = radius;
    for (const a of graph.atoms) {
      const [ax, ay] = worldToScreen(a.x, a.y);
      const d = Math.hypot(sx - ax, sy - ay);
      if (d < bestD) { bestD = d; best = a; }
    }
    return best;
  }

  function hitTestBond(sx, sy, threshold = 9) {
    let best = null, bestD = threshold;
    for (const b of graph.bonds) {
      const a0 = graph.getAtom(b.a), a1 = graph.getAtom(b.b);
      if (!a0 || !a1) continue;
      const [x0, y0] = worldToScreen(a0.x, a0.y);
      const [x1, y1] = worldToScreen(a1.x, a1.y);
      const dx = x1 - x0, dy = y1 - y0;
      const l2 = dx * dx + dy * dy;
      if (l2 < 1e-4) continue;
      const t = Math.max(0.15, Math.min(0.85, ((sx - x0) * dx + (sy - y0) * dy) / l2));
      const d = Math.hypot(sx - (x0 + t * dx), sy - (y0 + t * dy));
      if (d < bestD) { bestD = d; best = b; }
    }
    return best;
  }

  function snapBondEndpoint(anchorAtom, sx, sy) {
    const [ax, ay] = worldToScreen(anchorAtom.x, anchorAtom.y);
    const angle = Math.atan2(sy - ay, sx - ax);
    const snapped = Math.round(angle / (Math.PI / 6)) * (Math.PI / 6);
    return [anchorAtom.x + Math.cos(snapped), anchorAtom.y + Math.sin(snapped)];
  }

  function notify() {
    render();
    onChange(graph.summary(), graph);
  }

  function render() {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const bw = Math.round(rect.width * dpr);
    const bh = Math.round(rect.height * dpr);
    if (canvas.width !== bw || canvas.height !== bh) {
      canvas.width = bw;
      canvas.height = bh;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const isDark = document.documentElement.dataset.theme === "dark";
    const bg = isDark ? "#11161c" : "#fbfdfc";
    const gridDot = isDark ? "rgba(148,163,184,0.16)" : "rgba(100,116,139,0.16)";
    const bondStroke = isDark ? "#dce4ec" : "#22292f";
    const accent = isDark ? "#4fa3ff" : "#0b7285";
    const danger = "#e03131";

    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, rect.width, rect.height);

    // Subtle dot grid for visual alignment.
    ctx.fillStyle = gridDot;
    const step = state.scale * 0.5;
    const ox = ((rect.width / 2 + state.panX) % step + step) % step;
    const oy = ((rect.height / 2 + state.panY) % step + step) % step;
    for (let x = ox; x < rect.width; x += step) {
      for (let y = oy; y < rect.height; y += step) {
        ctx.fillRect(x - 0.75, y - 0.75, 1.5, 1.5);
      }
    }

    // Draw bonds.
    ctx.lineCap = "round";
    for (const b of graph.bonds) {
      const a0 = graph.getAtom(b.a), a1 = graph.getAtom(b.b);
      if (!a0 || !a1) continue;
      const [x0, y0] = worldToScreen(a0.x, a0.y);
      const [x1, y1] = worldToScreen(a1.x, a1.y);
      const isHovered = b.id === state.hoverBondId;
      const color = isHovered ? (state.tool === "erase" ? danger : accent) : bondStroke;

      if (isHovered) {
        ctx.strokeStyle = state.tool === "erase" ? "rgba(224,49,49,0.22)" : "rgba(11,114,133,0.18)";
        ctx.lineWidth = 10;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      }

      const dx = x1 - x0, dy = y1 - y0;
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len, ny = dx / len;
      ctx.strokeStyle = color;
      ctx.fillStyle = color;

      if (b.order === 1 && b.stereo === "wedge") {
        const w = 5.5;
        ctx.beginPath();
        ctx.moveTo(x0, y0);
        ctx.lineTo(x1 + nx * w, y1 + ny * w);
        ctx.lineTo(x1 - nx * w, y1 - ny * w);
        ctx.closePath();
        ctx.fill();
      } else if (b.order === 1 && b.stereo === "dash") {
        ctx.lineWidth = 1.8;
        const bars = 6;
        for (let k = 1; k <= bars; ++k) {
          const t = k / (bars + 0.5);
          const halfW = 5.5 * t;
          const cx = x0 + dx * t, cy = y0 + dy * t;
          ctx.beginPath();
          ctx.moveTo(cx + nx * halfW, cy + ny * halfW);
          ctx.lineTo(cx - nx * halfW, cy - ny * halfW);
          ctx.stroke();
        }
      } else if (b.order === 2) {
        const off = 3.2;
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.moveTo(x0 + nx * off, y0 + ny * off); ctx.lineTo(x1 + nx * off, y1 + ny * off);
        ctx.moveTo(x0 - nx * off, y0 - ny * off); ctx.lineTo(x1 - nx * off, y1 - ny * off);
        ctx.stroke();
      } else if (b.order === 3) {
        const off = 4.2;
        ctx.lineWidth = 1.9;
        ctx.beginPath();
        ctx.moveTo(x0, y0); ctx.lineTo(x1, y1);
        ctx.moveTo(x0 + nx * off, y0 + ny * off); ctx.lineTo(x1 + nx * off, y1 + ny * off);
        ctx.moveTo(x0 - nx * off, y0 - ny * off); ctx.lineTo(x1 - nx * off, y1 - ny * off);
        ctx.stroke();
      } else {
        ctx.lineWidth = 2.2;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); ctx.stroke();
      }
    }

    // Rubber-band bond preview during drag.
    if (state.drag?.kind === "bond") {
      const anchor = graph.getAtom(state.drag.atomId);
      if (anchor) {
        const [x0, y0] = worldToScreen(anchor.x, anchor.y);
        const [tx, ty] = state.drag.snapTarget
          ? worldToScreen(state.drag.snapTarget.x, state.drag.snapTarget.y)
          : worldToScreen(state.drag.endWx, state.drag.endWy);
        ctx.save();
        ctx.strokeStyle = accent;
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 2;
        ctx.beginPath(); ctx.moveTo(x0, y0); ctx.lineTo(tx, ty); ctx.stroke();
        ctx.restore();
      }
    }

    // Draw atoms & labels.
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (const a of graph.atoms) {
      const [ax, ay] = worldToScreen(a.x, a.y);
      const isHovered = a.id === state.hoverAtomId;
      const deg = graph.incidentBonds(a.id).length;
      const impH = graph.implicitHydrogenCount(a.id);
      const showLabel = a.element !== "C" || deg === 0 || a.charge !== 0;

      if (isHovered) {
        ctx.fillStyle = state.tool === "erase" ? "rgba(224,49,49,0.22)" : "rgba(11,114,133,0.18)";
        ctx.beginPath(); ctx.arc(ax, ay, 13, 0, 2 * Math.PI); ctx.fill();
      }

      if (showLabel) {
        const meta = getElementMeta(a.element);
        let label = a.element;
        if (impH === 1) label += "H";
        else if (impH > 1) label += `H${impH}`;
        ctx.font = "650 13px system-ui, -apple-system, sans-serif";
        const tw = ctx.measureText(label).width;
        ctx.fillStyle = bg;
        ctx.beginPath();
        ctx.roundRect(ax - tw / 2 - 4, ay - 9, tw + 8, 18, 5);
        ctx.fill();
        ctx.fillStyle = isDark ? meta.darkColor : meta.color;
        ctx.fillText(label, ax, ay + 0.5);
      }

      if (a.charge !== 0) {
        const qText = a.charge > 0 ? (a.charge === 1 ? "+" : `${a.charge}+`) : (a.charge === -1 ? "−" : `${Math.abs(a.charge)}−`);
        ctx.font = "700 10px system-ui, sans-serif";
        ctx.fillStyle = a.charge > 0 ? accent : danger;
        ctx.fillText(qText, ax + 13, ay - 9);
      }
    }
  }

  function pointerPos(event) {
    const rect = canvas.getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  }

  function bondToolSpec() {
    if (state.tool === "bond1") return {order: 1, stereo: "none"};
    if (state.tool === "bond2") return {order: 2, stereo: "none"};
    if (state.tool === "bond3") return {order: 3, stereo: "none"};
    if (state.tool === "wedge") return {order: 1, stereo: "wedge"};
    if (state.tool === "dash") return {order: 1, stereo: "dash"};
    return null;
  }

  function onPointerDown(event) {
    if (event.button !== 0) return;
    canvas.setPointerCapture?.(event.pointerId);
    const [sx, sy] = pointerPos(event);
    const atom = hitTestAtom(sx, sy);
    const bond = atom ? null : hitTestBond(sx, sy);

    if (state.tool.startsWith("ring:")) {
      const stampId = state.tool.slice(5);
      const [wx, wy] = screenToWorld(sx, sy);
      graph.stampRing(stampId, {x: wx, y: wy, attachAtomId: atom?.id ?? null, fuseBondId: bond?.id ?? null});
      notify();
      return;
    }
    if (state.tool.startsWith("group:")) {
      const groupId = state.tool.slice(6);
      const [wx, wy] = screenToWorld(sx, sy);
      graph.stampGroup(groupId, {x: wx, y: wy, attachAtomId: atom?.id ?? null});
      notify();
      return;
    }
    if (state.tool === "erase") {
      if (atom) { graph.checkpoint(); graph.removeAtom(atom.id); notify(); }
      else if (bond) { graph.checkpoint(); graph.removeBond(bond.id); notify(); }
      return;
    }
    if (state.tool === "charge+" || state.tool === "charge-") {
      if (atom) {
        graph.checkpoint();
        graph.adjustCharge(atom.id, state.tool === "charge+" ? 1 : -1);
        notify();
      }
      return;
    }
    if (state.tool === "select") {
      if (atom) {
        graph.checkpoint();
        state.drag = {kind: "move", atomId: atom.id, startX: sx, startY: sy, moved: false};
      }
      return;
    }

    const spec = bondToolSpec();
    if (spec) {
      if (atom) {
        state.drag = {kind: "bond", atomId: atom.id, startX: sx, startY: sy, endWx: atom.x, endWy: atom.y, snapTarget: null, moved: false};
        return;
      }
      if (bond) {
        graph.checkpoint();
        if (spec.stereo !== "none") {
          if (bond.stereo === spec.stereo) {
            // Flip stereo direction on second click.
            [bond.a, bond.b] = [bond.b, bond.a];
          } else {
            bond.order = 1;
            bond.stereo = spec.stereo;
          }
        } else if (bond.order === spec.order && bond.stereo === "none") {
          bond.order = (bond.order % 3) + 1;
        } else {
          bond.order = spec.order;
          bond.stereo = "none";
        }
        notify();
        return;
      }
      // Empty canvas click: add a single atom of the selected element.
      const [wx, wy] = screenToWorld(sx, sy);
      graph.checkpoint();
      graph.addAtom(state.element, wx, wy, 0);
      notify();
    }
  }

  function onPointerMove(event) {
    const [sx, sy] = pointerPos(event);
    if (state.drag?.kind === "move") {
      const atom = graph.getAtom(state.drag.atomId);
      if (atom) {
        const [wx, wy] = screenToWorld(sx, sy);
        atom.x = wx; atom.y = wy;
        state.drag.moved = true;
        render();
      }
      return;
    }
    if (state.drag?.kind === "bond") {
      const anchor = graph.getAtom(state.drag.atomId);
      if (!anchor) return;
      if (Math.hypot(sx - state.drag.startX, sy - state.drag.startY) > 10) {
        state.drag.moved = true;
      }
      const target = hitTestAtom(sx, sy, 18);
      if (target && target.id !== anchor.id) {
        state.drag.snapTarget = target;
      } else {
        state.drag.snapTarget = null;
        const [ex, ey] = snapBondEndpoint(anchor, sx, sy);
        state.drag.endWx = ex;
        state.drag.endWy = ey;
      }
      render();
      return;
    }
    const atom = hitTestAtom(sx, sy);
    const bond = atom ? null : hitTestBond(sx, sy);
    const nextAtom = atom?.id ?? null;
    const nextBond = bond?.id ?? null;
    if (nextAtom !== state.hoverAtomId || nextBond !== state.hoverBondId) {
      state.hoverAtomId = nextAtom;
      state.hoverBondId = nextBond;
      render();
    }
  }

  function onPointerUp(event) {
    if (!state.drag) return;
    const drag = state.drag;
    state.drag = null;
    canvas.releasePointerCapture?.(event.pointerId);

    if (drag.kind === "move") {
      if (drag.moved) notify();
      return;
    }
    if (drag.kind === "bond") {
      const anchor = graph.getAtom(drag.atomId);
      const spec = bondToolSpec();
      if (!anchor || !spec) { render(); return; }
      graph.checkpoint();
      if (!drag.moved) {
        // Click on existing atom: if element differs from active element, mutate element;
        // otherwise sprout a new bonded atom along the most open angle.
        if (anchor.element !== state.element) {
          graph.setAtomElement(anchor.id, state.element);
        } else {
          const theta = graph.openAngleFromAtom(anchor.id);
          const created = graph.addAtom(state.element, anchor.x + Math.cos(theta), anchor.y + Math.sin(theta), 0);
          graph.addBond(anchor.id, created.id, spec.order, spec.stereo);
        }
      } else if (drag.snapTarget && drag.snapTarget.id !== anchor.id) {
        graph.addBond(anchor.id, drag.snapTarget.id, spec.order, spec.stereo);
      } else {
        const created = graph.addAtom(state.element, drag.endWx, drag.endWy, 0);
        graph.addBond(anchor.id, created.id, spec.order, spec.stereo);
      }
      notify();
    }
  }

  function onPointerLeave() {
    if (!state.drag && (state.hoverAtomId !== null || state.hoverBondId !== null)) {
      state.hoverAtomId = null;
      state.hoverBondId = null;
      render();
    }
  }

  canvas.addEventListener("pointerdown", onPointerDown);
  canvas.addEventListener("pointermove", onPointerMove);
  canvas.addEventListener("pointerup", onPointerUp);
  canvas.addEventListener("pointerleave", onPointerLeave);

  return {
    graph,
    setTool(tool) { state.tool = tool; render(); },
    getTool() { return state.tool; },
    setElement(el) {
      state.element = getElementMeta(el).symbol;
      if (state.tool.startsWith("ring:") || state.tool.startsWith("group:") || state.tool === "erase" || state.tool.startsWith("charge")) {
        state.tool = "bond1";
      }
      render();
    },
    getElement() { return state.element; },
    stampRingCenter(stampId) {
      // If canvas already has atoms, offset slightly to avoid total overlap, or place cleanly.
      const offsetX = graph.atoms.length ? 3.2 : 0;
      graph.stampRing(stampId, {x: offsetX, y: 0});
      notify();
    },
    stampGroupCenter(groupId) {
      const target = graph.atoms.length ? graph.atoms[graph.atoms.length - 1].id : null;
      graph.stampGroup(groupId, {x: 0, y: 0, attachAtomId: target});
      notify();
    },
    undo() { if (graph.undo()) notify(); },
    redo() { if (graph.redo()) notify(); },
    clear() { graph.clear(); notify(); },
    render,
    destroy() {
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointerleave", onPointerLeave);
    },
  };
}
