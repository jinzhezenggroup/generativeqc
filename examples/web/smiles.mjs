import {elements} from "./molecule.mjs";

/** Generate one explicit-H, seeded OpenChemLib conformer in Å, preserving formal charge.
 * Like xTBloom, reject radicals and disconnected fragments rather than guess their state/placement. */
export function smilesToGeometry(chem, text) {
  const smiles = text.trim();
  if (!smiles) throw new Error("请输入 SMILES。");
  // The converter runs in a disposable Worker; users can stop a slow conformer search.
  let molecule;
  try { molecule = chem.Molecule.fromSmiles(smiles); }
  catch { throw new Error("无法解析 SMILES。"); }
  const count = molecule.getAllAtoms();
  if (!count) throw new Error("SMILES 不包含原子。");
  if (molecule.getFragmentNumbers(new Array(count).fill(-1), false, true) !== 1) {
    throw new Error("SMILES 包含不相连的片段；请用 XYZ 指定它们的相对位置。");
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
  const numbers = [], coordinates = [];
  let charge = 0;
  for (let atom = 0; atom < conformer.getAllAtoms(); atom++) {
    const number = conformer.getAtomicNo(atom);
    const point = [conformer.getAtomX(atom), conformer.getAtomY(atom), conformer.getAtomZ(atom)];
    if (!elements[number] || !point.every(Number.isFinite)) throw new Error("构象含有无效元素或坐标。");
    numbers.push(number); coordinates.push(...point); charge += conformer.getAtomCharge(atom);
  }
  return {numbers, coordinates, charge, relaxed};
}
