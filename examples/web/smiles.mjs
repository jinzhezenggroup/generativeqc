import {covalentRadius, elements} from "./molecule.mjs";

function extractGeometry(molecule) {
  const numbers = [], coordinates = [], atomCharges = [];
  let charge = 0;
  for (let atom = 0; atom < molecule.getAllAtoms(); atom++) {
    const number = molecule.getAtomicNo(atom);
    const point = [molecule.getAtomX(atom), molecule.getAtomY(atom), molecule.getAtomZ(atom)];
    if (!elements[number] || !point.every(Number.isFinite)) throw new Error("构象含有无效元素或坐标。");
    const atomCharge = molecule.getAtomCharge(atom) || 0;
    numbers.push(number); coordinates.push(...point); atomCharges.push(atomCharge); charge += atomCharge;
  }
  return {numbers, coordinates, charge, atomCharges};
}

function moleculeTo3D(chem, molecule) {
  const count = molecule.getAllAtoms();
  if (!count) throw new Error("分子不包含原子。");
  if (molecule.getFragmentNumbers(new Array(count).fill(-1), false, true) !== 1) {
    throw new Error("分子包含不相连的片段；请用 XYZ 指定它们的相对位置。");
  }
  for (let atom = 0; atom < count; atom++) {
    if (molecule.getAtomRadical(atom)) throw new Error("自由基请用 XYZ 导入，并指定自旋多重度。");
  }
  const conformer = new chem.ConformerGenerator(42).getOneConformerAsMolecule(molecule);
  if (!conformer?.getAllAtoms()) throw new Error("无法生成三维构象。");
  let relaxed = false;
  try {
    const field = new chem.ForceFieldMMFF94(conformer, chem.ForceFieldMMFF94.MMFF94 || "MMFF94");
    relaxed = field.minimise({maxIts: 1000, gradTol: 1e-4, funcTol: 1e-6}) === 0;
  } catch { /* Report an unrelaxed conformer when MMFF parameters are missing. */ }
  return {...extractGeometry(conformer), relaxed};
}

/** Generate one explicit-H, seeded OpenChemLib conformer in Å, preserving formal charge.
 * Like xTBloom, reject radicals and disconnected fragments rather than guess their state/placement. */
export function smilesToGeometry(chem, text) {
  const smiles = text.trim();
  if (!smiles) throw new Error("请输入 SMILES。");
  // The converter runs in a disposable Worker; users can stop a slow conformer search.
  let molecule;
  try { molecule = chem.Molecule.fromSmiles(smiles); }
  catch { throw new Error("无法解析 SMILES。"); }
  return moleculeTo3D(chem, molecule);
}

/** Parse a MOL/SDF record (e.g. from the 2D CanvasEditor or an imported .mol/.sdf file).
 * Preserves existing 3D coordinates when non-planar with explicit hydrogens; otherwise
 * builds a seeded 3D conformer with MMFF94 relaxation. */
export function molfileToGeometry(chem, text, {forceConformer = false} = {}) {
  if (!text?.trim()) throw new Error("MOL/SDF 内容为空。");
  let molecule;
  try { molecule = chem.Molecule.fromMolfile(text); }
  catch { throw new Error("无法解析 MOL/SDF 结构。"); }
  const count = molecule.getAllAtoms();
  if (!count) throw new Error("分子不包含原子。");
  let has3dZ = false;
  let hasImplicitH = false;
  for (let atom = 0; atom < count; ++atom) {
    if (Math.abs(molecule.getAtomZ(atom)) > 1e-3) has3dZ = true;
    if (typeof molecule.getImplicitHydrogens === "function" && molecule.getImplicitHydrogens(atom) > 0) {
      hasImplicitH = true;
    }
  }
  if (!forceConformer && has3dZ && !hasImplicitH) {
    return {...extractGeometry(molecule), relaxed: false, preserved3d: true};
  }
  return moleculeTo3D(chem, molecule);
}

/** Standard neutral/formal-charge valence target used for conservative bond-order perception. */
function targetValence(z, formalCharge, degree) {
  if (z === 1) return Math.max(0, 1 + formalCharge);
  if (z === 5) return Math.max(0, 3 - formalCharge);
  if (z === 6) return Math.max(0, 4 - Math.abs(formalCharge));
  if (z === 7) return Math.max(0, 3 + formalCharge);
  if (z === 8) return Math.max(0, 2 + formalCharge);
  if (z === 9 || z === 17 || z === 35 || z === 53) return Math.max(0, 1 + formalCharge);
  if (z === 15) return Math.max(0, (degree <= 3 ? 3 : 5) + formalCharge);
  if (z === 16) return Math.max(0, (degree <= 2 ? 2 : degree === 3 ? 4 : 6) + formalCharge);
  return degree;
}

/** Edmonds' blossom maximum-cardinality matching on an undirected graph.
 * Returns Int32Array `match` of length `n` with `match[u] = v` or `-1`. */
function maximumMatching(n, graph) {
  const match = new Int32Array(n).fill(-1);
  const p = new Int32Array(n);
  const base = new Int32Array(n);
  const used = new Uint8Array(n);
  const blossom = new Uint8Array(n);
  const queue = new Int32Array(n);

  function lca(a, b) {
    const seen = new Uint8Array(n);
    while (true) {
      a = base[a];
      seen[a] = 1;
      if (match[a] === -1) break;
      a = p[match[a]];
    }
    while (true) {
      b = base[b];
      if (seen[b]) return b;
      b = p[match[b]];
    }
  }

  function markPath(v, b, children) {
    while (base[v] !== b) {
      blossom[base[v]] = blossom[base[match[v]]] = 1;
      p[v] = children;
      children = match[v];
      v = p[match[v]];
    }
  }

  function findPath(root) {
    used.fill(0);
    p.fill(-1);
    for (let i = 0; i < n; ++i) base[i] = i;
    used[root] = 1;
    let qh = 0, qt = 0;
    queue[qt++] = root;
    while (qh < qt) {
      const v = queue[qh++];
      for (const to of graph[v]) {
        if (base[v] === base[to] || match[v] === to) continue;
        if (to === root || (match[to] !== -1 && p[match[to]] !== -1)) {
          const curbase = lca(v, to);
          blossom.fill(0);
          markPath(v, curbase, to);
          markPath(to, curbase, v);
          for (let i = 0; i < n; ++i) {
            if (blossom[base[i]]) {
              base[i] = curbase;
              if (!used[i]) {
                used[i] = 1;
                queue[qt++] = i;
              }
            }
          }
        } else if (p[to] === -1) {
          p[to] = v;
          if (match[to] === -1) return to;
          const next = match[to];
          used[next] = 1;
          queue[qt++] = next;
        }
      }
    }
    return -1;
  }

  // Greedy pass over distance-sorted adjacency prefers shorter localized double bonds on ties.
  for (let u = 0; u < n; ++u) {
    if (match[u] !== -1) continue;
    for (const v of graph[u]) {
      if (match[v] === -1) {
        match[u] = v;
        match[v] = u;
        break;
      }
    }
  }

  for (let i = 0; i < n; ++i) {
    if (match[i] !== -1) continue;
    let v = findPath(i);
    while (v !== -1) {
      const pv = p[v];
      const ppv = match[pv];
      match[v] = pv;
      match[pv] = v;
      v = ppv;
    }
  }
  return match;
}

/** Check whether edge `skipEdge` between `u` and `v` lies on a simple 5- or 6-membered cycle
 * composed entirely of sp2/heteroatom-conjugated ring atoms. */
function isEdgeInConjugatedRing(u, v, skipEdge, adj, eligible) {
  const stack = [[u, [u]]];
  while (stack.length) {
    const [curr, path] = stack.pop();
    const len = path.length;
    for (const {to, edgeIdx, d} of adj[curr]) {
      if (edgeIdx === skipEdge || d < 1.05 || d > 1.75) continue;
      if (to === v) {
        if (len === 4 || len === 5) return true;
        continue;
      }
      if (len < 5 && eligible[to] && !path.includes(to)) {
        stack.push([to, [...path, to]]);
      }
    }
  }
  return false;
}

/** Infer covalent connectivity and valence-consistent organic bond orders from 3D coordinates.
 * Solves Kekule bond-order assignment across fused conjugated rings as a single system via
 * maximum-cardinality matching so polycyclic aromatics (e.g. naphthalene) receive full valence. */
export function inferBondsWithOrders(numbers, coordinates, atomCharges = null) {
  const n = numbers.length;
  const pairs = [];
  const adj = Array.from({length: n}, () => []);
  const edgeLookup = new Map();
  for (let i = 0; i < n; ++i) {
    const ix = coordinates[3 * i], iy = coordinates[3 * i + 1], iz = coordinates[3 * i + 2];
    for (let j = i + 1; j < n; ++j) {
      const d = Math.hypot(coordinates[3 * j] - ix, coordinates[3 * j + 1] - iy, coordinates[3 * j + 2] - iz);
      const cutoff = covalentRadius(numbers[i]) + covalentRadius(numbers[j]) + 0.42;
      if (d >= 0.15 && d <= cutoff) {
        const edgeIdx = pairs.length;
        pairs.push({i, j, d, order: 1});
        adj[i].push({to: j, edgeIdx, d});
        adj[j].push({to: i, edgeIdx, d});
        edgeLookup.set(i * n + j, edgeIdx);
      }
    }
  }
  const hasExplicitCharges = Array.isArray(atomCharges) && atomCharges.length === n;
  const charges = hasExplicitCharges ? atomCharges.map(c => Math.trunc(c || 0)) : new Array(n).fill(0);
  // Represent uncharged raw-XYZ nitro groups R-NO2 in zwitterionic [N+]([O-])=O form for MMFF94.
  if (!hasExplicitCharges) {
    for (let i = 0; i < n; ++i) {
      if (numbers[i] !== 7 || adj[i].length !== 3 || charges[i] !== 0) continue;
      const terminalO = adj[i]
        .filter(({to, d}) => numbers[to] === 8 && adj[to].length === 1 && charges[to] === 0 && d < 1.35)
        .sort((a, b) => a.d - b.d);
      if (terminalO.length === 2) {
        charges[i] = 1;
        charges[terminalO[1].to] = -1;
      }
    }
  }
  const rem = numbers.map((z, i) => Math.max(0, targetValence(z, charges[i], adj[i].length) - adj[i].length));

  // Pass 1: assign unambiguous triple bonds and terminal double bonds (shortest first).
  const byLength = pairs.map((_, idx) => idx).sort((a, b) => pairs[a].d - pairs[b].d);
  for (const e of byLength) {
    const {i, j, d} = pairs[e];
    if (rem[i] < 2 || rem[j] < 2) continue;
    const [a, b] = numbers[i] <= numbers[j] ? [numbers[i], numbers[j]] : [numbers[j], numbers[i]];
    const isTriple = (a === 6 && b === 6 && d < 1.25)
      || (a === 6 && b === 7 && d < 1.22)
      || (a === 7 && b === 7 && d < 1.18)
      || (a === 6 && b === 8 && d < 1.20);
    if (isTriple) {
      pairs[e].order = 3;
      rem[i] -= 2;
      rem[j] -= 2;
    }
  }
  for (const e of byLength) {
    if (pairs[e].order !== 1) continue;
    const {i, j, d} = pairs[e];
    if (rem[i] < 1 || rem[j] < 1) continue;
    const [ia, ib] = adj[i].length <= adj[j].length ? [i, j] : [j, i];
    if (adj[ia].length !== 1) continue;
    const termZ = numbers[ia], hostZ = numbers[ib];
    const isTerminalDouble = (termZ === 8 && hostZ === 6 && d < 1.42)
      || (termZ === 8 && hostZ === 7 && d < 1.35)
      || (termZ === 8 && (hostZ === 15 || hostZ === 16) && d < 1.62)
      || (termZ === 16 && hostZ === 6 && d < 1.75)
      || (termZ === 7 && hostZ === 6 && d < 1.36);
    if (isTerminalDouble) {
      pairs[e].order = 2;
      rem[i] -= 1;
      rem[j] -= 1;
    }
  }

  // Pass 2: detect edges belonging to conjugated 5- or 6-membered rings.
  const conjAtom = numbers.map((z, i) => {
    const deg = adj[i].length;
    return (z === 6 && deg <= 3) || (z === 7 && deg <= 3) || (z === 8 && deg <= 2) || (z === 16 && deg <= 2);
  });
  const inConjugatedRing = new Uint8Array(pairs.length);
  for (let e = 0; e < pairs.length; ++e) {
    const {i, j, d} = pairs[e];
    if (pairs[e].order !== 1 || !conjAtom[i] || !conjAtom[j] || d < 1.05 || d > 1.75) continue;
    if (isEdgeInConjugatedRing(i, j, e, adj, conjAtom)) inConjugatedRing[e] = 1;
  }

  // Pass 3: solve Kekule / pi-bond matching across all conjugated rings and unsaturated bonds.
  // Two rounds support cumulative double bonds such as allene (H2C=C=CH2) without exceeding valence.
  for (let round = 0; round < 2; ++round) {
    const candAdj = Array.from({length: n}, () => []);
    let hasCandidate = false;
    for (let e = 0; e < pairs.length; ++e) {
      if (pairs[e].order !== 1) continue;
      const {i, j, d} = pairs[e];
      if (rem[i] < 1 || rem[j] < 1) continue;
      const [a, b] = numbers[i] <= numbers[j] ? [numbers[i], numbers[j]] : [numbers[j], numbers[i]];
      const isDoubleCandidate = inConjugatedRing[e]
        || (a === 6 && b === 6 && d < 1.44)
        || (a === 6 && b === 7 && d < 1.38)
        || (a === 7 && b === 7 && d < 1.34)
        || (a === 6 && b === 8 && d < 1.42);
      if (isDoubleCandidate) {
        candAdj[i].push({to: j, d});
        candAdj[j].push({to: i, d});
        hasCandidate = true;
      }
    }
    if (!hasCandidate) break;
    const graph = candAdj.map(list => list.sort((x, y) => x.d - y.d).map(x => x.to));
    const match = maximumMatching(n, graph);
    let matchedCount = 0;
    for (let u = 0; u < n; ++u) {
      const v = match[u];
      if (v > u) {
        const edgeIdx = edgeLookup.get(u * n + v);
        if (edgeIdx !== undefined) {
          pairs[edgeIdx].order = 2;
          rem[u] -= 1;
          rem[v] -= 1;
          matchedCount++;
        }
      }
    }
    if (!matchedCount) break;
  }
  return {pairs, atomCharges: charges};
}

/** Build an OpenChemLib Molecule from 3D XYZ coordinates with inferred connectivity and formal charges. */
export function geometryToOpenChemLibMolecule(chem, {numbers, coordinates, atomCharges = null}, {for2D = false} = {}) {
  const n = numbers.length;
  const {pairs, atomCharges: resolvedCharges} = inferBondsWithOrders(numbers, coordinates, atomCharges);
  const mol = new chem.Molecule(n, pairs.length);
  for (let i = 0; i < n; ++i) {
    const idx = mol.addAtom(numbers[i]);
    mol.setAtomX(idx, coordinates[3 * i]);
    mol.setAtomY(idx, coordinates[3 * i + 1]);
    mol.setAtomZ(idx, coordinates[3 * i + 2]);
    if (resolvedCharges[i]) mol.setAtomCharge(idx, resolvedCharges[i]);
  }
  const bondType = order => (
    order === 3 ? chem.Molecule.cBondTypeTriple
      : order === 2 ? chem.Molecule.cBondTypeDouble
        : chem.Molecule.cBondTypeSingle
  );
  for (const {i, j, order} of pairs) {
    const bond = mol.addBond(i, j);
    if (order !== 1) mol.setBondType(bond, bondType(order));
  }
  if (typeof mol.ensureHelperArrays === "function" && chem.Molecule.cHelperRings !== undefined) {
    mol.ensureHelperArrays(chem.Molecule.cHelperRings);
  }
  if (for2D) {
    // Strip explicit hydrogens (except pure H2/H) and lay out clean 2D coordinates for the sketcher.
    const hasHeavy = numbers.some(z => z !== 1);
    if (hasHeavy && typeof mol.removeExplicitHydrogens === "function") {
      mol.removeExplicitHydrogens();
    }
    if (typeof mol.inventCoordinates === "function") mol.inventCoordinates();
  }
  return mol;
}

/** Relax an existing 3D geometry in-place with OpenChemLib MMFF94 (GaussView Clean button). */
export function cleanGeometryMmff94(chem, {numbers, coordinates, atomCharges = null}) {
  if (!numbers?.length) throw new Error("没有可规整的原子。");
  if (numbers.length < 2) {
    return {
      numbers: numbers.slice(),
      coordinates: coordinates.slice(),
      atomCharges: Array.isArray(atomCharges) && atomCharges.length === numbers.length
        ? atomCharges.slice()
        : new Array(numbers.length).fill(0),
      relaxed: true,
    };
  }
  const mol = geometryToOpenChemLibMolecule(chem, {numbers, coordinates, atomCharges});
  let field;
  try {
    field = new chem.ForceFieldMMFF94(mol, chem.ForceFieldMMFF94.MMFF94 || "MMFF94");
  } catch {
    throw new Error("当前元素或成键不在 MMFF94 力场参数范围内，建议改用 GFN2-xTB 优化结构。");
  }
  const energyBefore = field.getTotalEnergy();
  const rc = field.minimise({maxIts: 1000, gradTol: 1e-4, funcTol: 1e-6});
  const energyAfter = field.getTotalEnergy();
  const out = extractGeometry(mol);
  if (!Number.isFinite(energyAfter) || out.coordinates.some(v => !Number.isFinite(v))) {
    throw new Error("MMFF94 规整未收敛，请检查原子间距或改用 GFN2-xTB 优化结构。");
  }
  return {...out, relaxed: rc === 0, energyBefore, energyAfter};
}
