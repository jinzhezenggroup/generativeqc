import {covalentRadius, elements} from "./molecule.mjs";

function extractGeometry(molecule) {
  const numbers = [], coordinates = [];
  let charge = 0;
  for (let atom = 0; atom < molecule.getAllAtoms(); atom++) {
    const number = molecule.getAtomicNo(atom);
    const point = [molecule.getAtomX(atom), molecule.getAtomY(atom), molecule.getAtomZ(atom)];
    if (!elements[number] || !point.every(Number.isFinite)) throw new Error("构象含有无效元素或坐标。");
    numbers.push(number); coordinates.push(...point); charge += molecule.getAtomCharge(atom);
  }
  return {numbers, coordinates, charge};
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

/** Infer covalent connectivity and conservative organic bond orders from 3D coordinates. */
function inferBondsWithOrders(numbers, coordinates) {
  const n = numbers.length;
  const pairs = [];
  const adj = Array.from({length: n}, () => []);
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
      }
    }
  }
  const degree = i => adj[i].length;
  // Detect 6-membered sp2 conjugated carbon/nitrogen rings (all ring atoms degree <= 3)
  // and assign alternating Kekule double bonds even for slightly distorted geometries.
  const aromaticAssigned = new Set();
  for (let start = 0; start < n; ++start) {
    if ((numbers[start] !== 6 && numbers[start] !== 7) || degree(start) > 3) continue;
    const stack = [[start, [start], []]];
    while (stack.length) {
      const [curr, path, edges] = stack.pop();
      for (const {to, edgeIdx, d} of adj[curr]) {
        if (d < 1.05 || d > 1.75) continue;
        if (path.length === 6 && to === start) {
          const cycleEdges = [...edges, edgeIdx];
          if (cycleEdges.every(e => !aromaticAssigned.has(e))) {
            cycleEdges.forEach((e, idx) => {
              aromaticAssigned.add(e);
              pairs[e].order = idx % 2 === 0 ? 2 : 1;
            });
          }
          continue;
        }
        if (path.length < 6 && to > start && !path.includes(to) &&
            (numbers[to] === 6 || numbers[to] === 7) && degree(to) <= 3) {
          stack.push([to, [...path, to], [...edges, edgeIdx]]);
        }
      }
    }
  }
  // Assign non-ring double/triple bonds from valence & bond-length cutoffs.
  for (let e = 0; e < pairs.length; ++e) {
    if (aromaticAssigned.has(e)) continue;
    const {i, j, d} = pairs[e];
    const [a, b] = numbers[i] <= numbers[j] ? [numbers[i], numbers[j]] : [numbers[j], numbers[i]];
    const [ia, ib] = numbers[i] <= numbers[j] ? [i, j] : [j, i];
    if (a === 6 && b === 6) {
      if (d < 1.25 && degree(ia) <= 2 && degree(ib) <= 2) pairs[e].order = 3;
      else if (d < 1.40 && degree(ia) <= 3 && degree(ib) <= 3) pairs[e].order = 2;
    } else if (a === 6 && b === 8) {
      if (d < 1.42 && degree(ia) <= 3 && degree(ib) === 1) pairs[e].order = 2;
    } else if (a === 6 && b === 7) {
      if (d < 1.22 && degree(ia) <= 2 && degree(ib) === 1) pairs[e].order = 3;
      else if (d < 1.36 && degree(ia) <= 3 && degree(ib) <= 2) pairs[e].order = 2;
    } else if (a === 7 && b === 8) {
      if (d < 1.32 && degree(ib) === 1) pairs[e].order = 2;
    } else if (a === 7 && b === 7) {
      if (d < 1.18 && degree(ia) === 1 && degree(ib) === 1) pairs[e].order = 3;
      else if (d < 1.32 && degree(ia) <= 2 && degree(ib) <= 2) pairs[e].order = 2;
    }
  }
  return pairs;
}

/** Build an OpenChemLib Molecule from 3D XYZ coordinates with inferred connectivity. */
export function geometryToOpenChemLibMolecule(chem, {numbers, coordinates}, {for2D = false} = {}) {
  const n = numbers.length;
  const pairs = inferBondsWithOrders(numbers, coordinates);
  const mol = new chem.Molecule(n, pairs.length);
  for (let i = 0; i < n; ++i) {
    const idx = mol.addAtom(numbers[i]);
    mol.setAtomX(idx, coordinates[3 * i]);
    mol.setAtomY(idx, coordinates[3 * i + 1]);
    mol.setAtomZ(idx, coordinates[3 * i + 2]);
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
export function cleanGeometryMmff94(chem, {numbers, coordinates}) {
  if (!numbers?.length) throw new Error("没有可规整的原子。");
  if (numbers.length < 2) return {numbers: numbers.slice(), coordinates: coordinates.slice(), relaxed: true};
  const mol = geometryToOpenChemLibMolecule(chem, {numbers, coordinates});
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
