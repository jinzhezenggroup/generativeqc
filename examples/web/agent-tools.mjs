/** Structured Workbench Tool Registry, geometry math, ΔE comparisons, and WebMCP bridge.
 *
 * Pure ES module with zero DOM dependencies: binds to a thin ``controller``
 * facade provided by ``app.mjs`` so every tool is independently unit-testable
 * in Node.js and reusable by both the built-in BYOK Copilot and external
 * browser agents (``window.gqcAgent`` / ``navigator.modelContext``).
 */

import {elements} from "./molecule.mjs";
import {inferBondsWithOrders} from "./smiles.mjs";
import {computeHillFormula} from "./history-store.mjs";
import {COMPLEX_PRESET_IDS, FRAGMENT_IDS} from "./builder.mjs";
import {STRUCTURE_TEMPLATE_IDS} from "./structure-gen.mjs";
import {listQcSkillsIndex, loadQcSkillContent} from "./agent-skills.mjs";

export const EV_PER_HARTREE = 27.211386245988;
export const KCAL_PER_HARTREE = 627.5094740631;
export const KJ_PER_HARTREE = 2625.4996394799;

function vecSub(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function vecDot(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function vecCross(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function vecNorm(a) {
  return Math.hypot(a[0], a[1], a[2]);
}

function atomCoord(coordinates, oneBasedIndex) {
  const idx = Number(oneBasedIndex) - 1;
  const base = idx * 3;
  return [coordinates[base], coordinates[base + 1], coordinates[base + 2]];
}

/** Summarize covalent connectivity, rings, fragments, and heavy-atom bonds from 3D coordinates.
 * Gives the AI Copilot unambiguous chemical-structure awareness for any built/imported molecule
 * (2D Sketcher, 3D Builder, Complex Assembler, SMILES, XYZ, or preset) without guessing from a
 * Hill formula alone. */
export function summarizeMoleculeStructure(
  numbers,
  coordinates,
  {atomCharges = null, title = "", smiles = "", source = "", revision = 0, maxBonds = 96} = {},
) {
  if (!Array.isArray(numbers) || !numbers.length || !Array.isArray(coordinates) || coordinates.length < numbers.length * 3) {
    return null;
  }
  const n = numbers.length;
  let heavyAtomCount = 0;
  let hydrogenCount = 0;
  for (let i = 0; i < n; i++) {
    if (numbers[i] === 1) hydrogenCount += 1;
    else heavyAtomCount += 1;
  }
  const cleanTitle = String(title ?? "").trim();
  const cleanSmiles = String(smiles ?? "").trim();
  const cleanSource = String(source ?? "").trim();
  const base = {
    heavyAtomCount,
    hydrogenCount,
    ...(cleanTitle ? {title: cleanTitle} : {}),
    ...(cleanSmiles ? {smiles: cleanSmiles} : {}),
    ...(cleanSource ? {source: cleanSource} : {}),
    ...(Number.isInteger(revision) && revision > 0 ? {revision} : {}),
  };

  // Bound O(N^2) connectivity inference on very large structures (> 400 atoms).
  if (n > 400) {
    return {...base, connectivityOmitted: true};
  }

  const {pairs} = inferBondsWithOrders(numbers, coordinates, atomCharges);
  const adj = Array.from({length: n}, () => []);
  const hCount = new Int32Array(n);
  let closeContacts = 0;
  for (const p of pairs) {
    adj[p.i].push(p.j);
    adj[p.j].push(p.i);
    if (p.d < 0.5) closeContacts += 1;
    if (numbers[p.i] === 1 && numbers[p.j] !== 1) hCount[p.j] += 1;
    else if (numbers[p.j] === 1 && numbers[p.i] !== 1) hCount[p.i] += 1;
  }

  // Connected fragments via BFS.
  const visited = new Uint8Array(n);
  const fragmentFormulas = [];
  for (let i = 0; i < n; i++) {
    if (visited[i]) continue;
    const queue = [i];
    visited[i] = 1;
    const fragNumbers = [];
    for (let head = 0; head < queue.length; head++) {
      const u = queue[head];
      fragNumbers.push(numbers[u]);
      for (const v of adj[u]) {
        if (!visited[v]) {
          visited[v] = 1;
          queue.push(v);
        }
      }
    }
    fragmentFormulas.push(computeHillFormula(fragNumbers));
  }

  const fragmentCount = fragmentFormulas.length;
  const ringCount = Math.max(0, pairs.length - n + fragmentCount);
  const atomTag = idx => `${elements[numbers[idx]] || `Z${numbers[idx]}`}${idx + 1}`;
  const orderSym = order => (order >= 3 ? "#" : order === 2 ? "=" : "-");

  const heavyBonds = [];
  let totalHeavyBonds = 0;
  for (const p of pairs) {
    if (numbers[p.i] === 1 || numbers[p.j] === 1) continue;
    totalHeavyBonds += 1;
    if (heavyBonds.length < maxBonds) {
      heavyBonds.push(`${atomTag(p.i)}${orderSym(p.order)}${atomTag(p.j)}`);
    }
  }
  // If molecule has only H atoms (e.g. H2), include H-H bonds.
  if (heavyAtomCount === 0) {
    for (const p of pairs) {
      totalHeavyBonds += 1;
      if (heavyBonds.length < maxBonds) {
        heavyBonds.push(`${atomTag(p.i)}${orderSym(p.order)}${atomTag(p.j)}`);
      }
    }
  }

  const attachedH = {};
  let attachedHCount = 0;
  for (let i = 0; i < n; i++) {
    if (numbers[i] !== 1 && hCount[i] > 0 && attachedHCount < 64) {
      attachedH[atomTag(i)] = hCount[i];
      attachedHCount += 1;
    }
  }

  const unbondedAtoms = [];
  for (let i = 0; i < n; i++) {
    if (adj[i].length === 0 && unbondedAtoms.length < 16) {
      unbondedAtoms.push(atomTag(i));
    }
  }

  return {
    ...base,
    fragmentCount,
    ...(fragmentCount > 1 ? {fragments: fragmentFormulas.slice(0, 12)} : {}),
    ringCount,
    totalBonds: pairs.length,
    heavyBonds,
    ...(totalHeavyBonds > heavyBonds.length ? {heavyBondsTruncated: true} : {}),
    ...(attachedHCount > 0 ? {attachedH} : {}),
    ...(unbondedAtoms.length > 0 ? {unbondedAtoms} : {}),
    ...(closeContacts > 0 ? {closeContacts} : {}),
  };
}

/** Measure exact bond length (2 atoms), angle (3 atoms), or IUPAC dihedral (4 atoms).
 * Atom indices are 1-based to match XYZ tables and GaussView/Workbench labels. */
export function measureGeometry(numbers, coordinates, atomIndices) {
  if (!Array.isArray(numbers) || !numbers.length || !coordinates?.length) {
    throw new Error("No molecule is currently loaded.");
  }
  if (!Array.isArray(atomIndices) || atomIndices.length < 2 || atomIndices.length > 4) {
    throw new Error("atom_indices must contain 2 (distance), 3 (angle), or 4 (dihedral) 1-based atom indices.");
  }
  const nAtoms = numbers.length;
  const indices = atomIndices.map(v => Number(v));
  const seen = new Set();
  for (const idx of indices) {
    if (!Number.isInteger(idx) || idx < 1 || idx > nAtoms) {
      throw new Error(`Atom index ${idx} is out of range (1..${nAtoms}).`);
    }
    if (seen.has(idx)) {
      throw new Error(`Duplicate atom index ${idx} in measurement.`);
    }
    seen.add(idx);
  }
  const labels = indices.map(i => `${elements[numbers[i - 1]] || `Z${numbers[i - 1]}`}${i}`);
  const pts = indices.map(i => atomCoord(coordinates, i));

  if (indices.length === 2) {
    const dist = vecNorm(vecSub(pts[1], pts[0]));
    return {
      kind: "distance",
      atoms: labels,
      indices,
      value: Number(dist.toFixed(6)),
      unit: "Å",
    };
  }
  if (indices.length === 3) {
    const u = vecSub(pts[0], pts[1]);
    const v = vecSub(pts[2], pts[1]);
    const denom = vecNorm(u) * vecNorm(v);
    if (denom < 1e-12) throw new Error("Degenerate bond angle (overlapping atoms).");
    const cosTheta = Math.max(-1, Math.min(1, vecDot(u, v) / denom));
    const deg = Math.acos(cosTheta) * (180 / Math.PI);
    return {
      kind: "angle",
      atoms: labels,
      indices,
      value: Number(deg.toFixed(4)),
      unit: "deg",
    };
  }
  // 4-atom IUPAC dihedral (a-b-c-d).
  const b1 = vecSub(pts[1], pts[0]);
  const b2 = vecSub(pts[2], pts[1]);
  const b3 = vecSub(pts[3], pts[2]);
  const b2Len = vecNorm(b2);
  if (b2Len < 1e-12) throw new Error("Degenerate dihedral (overlapping central atoms).");
  const b2Hat = [b2[0] / b2Len, b2[1] / b2Len, b2[2] / b2Len];
  const n1 = vecCross(b1, b2);
  const n2 = vecCross(b2, b3);
  if (vecNorm(n1) < 1e-12 || vecNorm(n2) < 1e-12) {
    throw new Error("Degenerate dihedral (collinear bond vectors).");
  }
  const m1 = vecCross(n1, b2Hat);
  const x = vecDot(n1, n2);
  const y = vecDot(m1, n2);
  const deg = Math.atan2(y, x) * (180 / Math.PI);
  return {
    kind: "dihedral",
    atoms: labels,
    indices,
    value: Number(deg.toFixed(4)),
    unit: "deg",
  };
}

/** Classify whether a requested calculation should trigger confirmation in "smart" approval mode. */
export function estimateCalculationCost(args = {}, snapshot = {}) {
  const method = String(args.method || snapshot.config?.method || "").toLowerCase();
  const basis = String(args.basis || snapshot.config?.basis || "").toLowerCase();
  const nAtoms = Number(snapshot.molecule?.atomCount ?? 0);
  const optimize = args.mode === "optimize" || args.mode === "ts" || Boolean(args.optimize);
  const vibrations = Boolean(args.with_vibrations ?? snapshot.config?.withVibrations) || args.mode === "ts";
  const isRemote = snapshot.backend?.mode === "remote";

  const isFastSurrogate =
    method.startsWith("dpa4-") ||
    method === "harp" ||
    method.startsWith("harp-") ||
    method.includes("gfn1") ||
    method.includes("xtb");
  const isPostHf = method.includes("ccsd") || method.includes("mp2");
  const isLargeBasis = basis.includes("tzv") || basis.includes("aug-") || basis.includes("pvtz");

  if (isFastSurrogate) {
    if (method === "harp" && vibrations && nAtoms > 12) {
      return {confirm: true, reason: `Analytic HVP Hessian on ${nAtoms} atoms with HARP requires ${3 * Math.max(1, nAtoms - 1)} HVP evaluations per exact Hessian.`};
    }
    if (method !== "harp" && vibrations && nAtoms > 15) {
      return {confirm: true, reason: `Vibrational analysis on ${nAtoms} atoms with ${method} requires ${6 * nAtoms} gradient evaluations.`};
    }
    return {confirm: false, reason: ""};
  }
  if (isRemote && nAtoms <= 20 && !isPostHf && !vibrations) {
    return {confirm: false, reason: ""};
  }
  if (isPostHf) {
    return {confirm: true, reason: `Correlated post-HF method (${method}${basis ? `/${basis}` : ""}) can take substantial compute time.`};
  }
  if (vibrations && nAtoms > 4) {
    return {confirm: true, reason: `Numerical vibrations on ${nAtoms} atoms (${method}${basis ? `/${basis}` : ""}) require ${6 * nAtoms} force evaluations.`};
  }
  if (optimize && (nAtoms > 6 || isLargeBasis)) {
    return {confirm: true, reason: `Geometry optimization on ${nAtoms} atoms with ${method}${basis ? `/${basis}` : ""} may take several seconds to minutes in WASM.`};
  }
  if (nAtoms > 10 || (isLargeBasis && nAtoms > 5)) {
    return {confirm: true, reason: `Quantum chemistry calculation on ${nAtoms} atoms with ${method}${basis ? `/${basis}` : ""} may be slow in browser WASM.`};
  }
  return {confirm: false, reason: ""};
}

/** Compare energies across saved or recent history runs and compute relative ΔE values. */
export function compareHistoryRuns(records, {runIds = null, referenceId = null, limit = 10} = {}) {
  const list = Array.isArray(records) ? records : [];
  let selected = list.filter(rec => Number.isFinite(rec?.energy));
  if (Array.isArray(runIds) && runIds.length) {
    const wanted = new Set(runIds.map(String));
    selected = selected.filter(rec => wanted.has(String(rec.id)));
  } else {
    selected = selected.slice(0, Math.max(1, Math.min(20, Number(limit) || 10)));
  }
  if (!selected.length) {
    return {count: 0, referenceId: null, entries: [], note: "No completed calculations with finite energies found in history."};
  }
  let ref = referenceId
    ? selected.find(r => String(r.id) === String(referenceId))
    : null;
  if (!ref) {
    ref = selected.reduce((best, cur) => (cur.energy < best.energy ? cur : best), selected[0]);
  }
  const entries = selected.map(rec => {
    const dEh = rec.energy - ref.energy;
    return {
      id: rec.id ?? null,
      title: rec.title || rec.formula || "Untitled",
      formula: rec.formula || "",
      method: rec.method || "",
      basis: rec.basis || "(built-in)",
      charge: rec.charge ?? 0,
      multiplicity: rec.multiplicity ?? 1,
      energyEh: Number(rec.energy.toFixed(8)),
      deltaEh: Number(dEh.toFixed(8)),
      deltaEv: Number((dEh * EV_PER_HARTREE).toFixed(5)),
      deltaKcalMol: Number((dEh * KCAL_PER_HARTREE).toFixed(3)),
      deltaKjMol: Number((dEh * KJ_PER_HARTREE).toFixed(3)),
      gapEv: Number.isFinite(rec.gapEv) ? Number(rec.gapEv.toFixed(4)) : null,
      imaginaryModes: rec.imaginaryCount ?? null,
      isReference: rec === ref,
    };
  });
  return {
    count: entries.length,
    referenceId: ref.id ?? null,
    referenceTitle: ref.title || ref.formula || "Reference",
    referenceEnergyEh: Number(ref.energy.toFixed(8)),
    entries,
  };
}

/** Generate a clean Markdown summary report grounded in the active workbench snapshot. */
export function formatMarkdownReport(snapshot, citationText = "", lang = "zh") {
  const isZh = lang === "zh";
  const mol = snapshot?.molecule;
  const res = snapshot?.lastResult;
  const lines = [];
  lines.push(isZh ? "# GenerativeQC 计算摘要报告" : "# GenerativeQC Calculation Report");
  lines.push("");
  if (mol) {
    lines.push(isZh
      ? `- **分子**: ${mol.formula || "未知"}（${mol.atomCount} 原子，电荷 ${mol.charge}，自旋多重度 ${mol.multiplicity}${mol.pointGroup ? `，点群 ${mol.pointGroup}` : ""}）`
      : `- **Molecule**: ${mol.formula || "Unknown"} (${mol.atomCount} atoms, charge ${mol.charge}, multiplicity ${mol.multiplicity}${mol.pointGroup ? `, point group ${mol.pointGroup}` : ""})`);
  }
  if (res) {
    const level = res.basis ? `${res.method}/${res.basis}` : res.method;
    lines.push(isZh ? `- **计算水平**: \`${level}\`` : `- **Level of theory**: \`${level}\``);
    lines.push(isZh
      ? `- **总能量**: \`${res.energyEh.toFixed(8)} Eh\` (\`${(res.energyEh * EV_PER_HARTREE).toFixed(4)} eV\`)`
      : `- **Total energy**: \`${res.energyEh.toFixed(8)} Eh\` (\`${(res.energyEh * EV_PER_HARTREE).toFixed(4)} eV\`)`);
    if (Number.isFinite(res.homoLumoGapEv)) {
      lines.push(isZh
        ? `- **HOMO–LUMO 能隙**: \`${res.homoLumoGapEv.toFixed(4)} eV\``
        : `- **HOMO–LUMO gap**: \`${res.homoLumoGapEv.toFixed(4)} eV\``);
    }
    if (Number.isFinite(res.dipoleDebye)) {
      lines.push(isZh
        ? `- **偶极矩**: \`${res.dipoleDebye.toFixed(4)} D\``
        : `- **Dipole moment**: \`${res.dipoleDebye.toFixed(4)} D\``);
    }
    if (res.ts) {
      const tsStatus = res.ts.verified
        ? (isZh ? "已验证一阶鞍点" : "Verified 1st-order saddle")
        : String(res.ts.status || "unverified");
      const imagStr = Number.isFinite(res.ts.imaginaryFreqCm1)
        ? `${Math.abs(res.ts.imaginaryFreqCm1).toFixed(1)}i cm⁻¹`
        : "—";
      const hTag = res.ts.hessianMethod === "analytic-hvp"
        ? (isZh ? "，解析 HVP Hessian" : ", analytic HVP Hessian")
        : (res.ts.hessianFallbackReason
          ? (isZh ? "，已自动回退中心差分 Hessian" : ", auto-fell back to central-FD Hessian")
          : "");
      lines.push(isZh
        ? `- **过渡态 (TS)**: ${tsStatus}（虚频 \`${imagStr}\`${hTag}）`
        : `- **Transition state (TS)**: ${tsStatus} (imaginary mode \`${imagStr}\`${hTag})`);
    }
    if (res.mlip?.fallbackReason) {
      lines.push(isZh
        ? `- **MLIP 运行回退**: \`${res.mlip.backend || "wasm"}\`（${res.mlip.fallbackReason}）`
        : `- **MLIP runtime fallback**: \`${res.mlip.backend || "wasm"}\` (${res.mlip.fallbackReason})`);
    }
    if (res.vibrations) {
      lines.push(isZh
        ? `- **振动分析**: ${res.vibrations.modeCount} 个简正模式，${res.vibrations.imaginaryCount} 个虚频`
        : `- **Vibrations**: ${res.vibrations.modeCount} normal modes, ${res.vibrations.imaginaryCount} imaginary`);
    }
  } else {
    lines.push(isZh ? "- **结果**: 尚未运行计算。" : "- **Result**: No calculation has completed yet.");
  }
  if (citationText) {
    lines.push("");
    lines.push(isZh ? "## 参考文献" : "## References");
    lines.push(citationText.trim());
  }
  return lines.join("\n");
}

/** Build the structured OpenAI-compatible Workbench Tool Registry bound to ``controller``. */
export function createWorkbenchTools(controller) {
  return [
    {
      name: "get_workbench_state",
      description: "Read the live state of GenerativeQC Browser Workbench including current molecule, XYZ coordinates, active method/basis configuration, latest calculation results, and saved history count.",
      parameters: {
        type: "object",
        properties: {
          include_xyz: {
            type: "boolean",
            description: "Include the full XYZ coordinate block in the response (default true).",
          },
        },
        additionalProperties: false,
      },
      async execute(args = {}) {
        return await controller.getState({includeXyz: args.include_xyz !== false});
      },
    },
    {
      name: "set_molecule",
      description: "Load a molecule into the 3D workbench from a small built-in preset name (water, methane, ammonia, oh, ethanol, benzene), a SMILES string (converted to 3D via OpenChemLib), or an XYZ coordinate block. For cages (C60/C70/C20), nanostructures (CNT/graphene), polymers (PEG/alkane), organometallics/macrocycles, or named compounds (e.g. caffeine, aspirin, paclitaxel), prefer build_molecule instead.",
      parameters: {
        type: "object",
        properties: {
          preset: {
            type: "string",
            description: "Built-in preset molecule ID: water, methane, ammonia, oh, ethanol, or benzene.",
          },
          smiles: {
            type: "string",
            description: "SMILES string to convert to 3D coordinates (e.g. 'CCO', 'c1ccccc1', 'CC(=O)O').",
          },
          xyz: {
            type: "string",
            description: "Complete XYZ coordinate block in Angstroms.",
          },
          charge: {
            type: "integer",
            description: "Optional net molecular charge override.",
          },
          multiplicity: {
            type: "integer",
            minimum: 1,
            description: "Optional spin multiplicity override (1=singlet, 2=doublet, 3=triplet).",
          },
        },
        additionalProperties: false,
      },
      async execute(args = {}) {
        return await controller.setMolecule(args);
      },
    },
    {
      name: "build_molecule",
      description: "Build an exact 3D molecular structure using the offline parametric generator (fullerenes C60/C70/C20, graphene/coronene/pyrene, armchair/zigzag SWCNTs, PEG/alkane/polyacetylene chains, adamantane, cubane, ferrocene, porphine, 18-crown-6, coordination complexes) OR look up any named compound (Chinese or English, e.g. '咖啡因', 'aspirin', 'cholesterol', 'paclitaxel') via PubChem 3D SDF / CanonicalSMILES.",
      parameters: {
        type: "object",
        properties: {
          template: {
            type: "string",
            enum: [...STRUCTURE_TEMPLATE_IDS],
            description: "Optional offline parametric/curated 3D structure template ID (e.g. 'c60', 'c70', 'c20', 'graphene', 'coronene', 'pyrene', 'cnt', 'peg', 'alkane', 'polyacetylene', 'adamantane', 'cubane', 'ferrocene', 'porphine', 'crown18', 'cisplatin', 'fe_cn6', 'cu_h2o6', 'ni_co4').",
          },
          name: {
            type: "string",
            description: "Chemical name, alias, or formula in English or Chinese (e.g. 'C60', '富勒烯', 'PEG-12', '(5,5) CNT', '二茂铁', '咖啡因', 'aspirin', 'paclitaxel'). Checked offline first, then PubChem 3D if allow_online_lookup is true.",
          },
          repeat_units: {
            type: "integer",
            minimum: 1,
            maximum: 50,
            description: "Repeat unit count for parametric chains: peg (1-40), alkane (1-50), polyacetylene (1-30).",
          },
          n: {
            type: "integer",
            minimum: 3,
            maximum: 14,
            description: "Chiral index n for SWCNT template (armchair (n,n) with n=3..10 or zigzag (n,0) with n=5..14).",
          },
          m: {
            type: "integer",
            minimum: 0,
            maximum: 10,
            description: "Chiral index m for SWCNT template (set m=n for armchair or m=0 for zigzag).",
          },
          length: {
            type: "integer",
            minimum: 1,
            maximum: 6,
            description: "Unit-cell length for SWCNT template (1-6, default 2).",
          },
          rings: {
            type: "integer",
            minimum: 1,
            maximum: 4,
            description: "Concentric aromatic ring count for graphene flake (1=benzene, 2=coronene, 3=circumcoronene, 4=C96H24).",
          },
          conformation: {
            type: "string",
            enum: ["staggered", "eclipsed"],
            description: "Ring conformation for ferrocene ('staggered' D5d default or 'eclipsed' D5h).",
          },
          cap_h: {
            type: "boolean",
            description: "Hydrogen-passivate dangling ends of SWCNT (default true).",
          },
          charge: {
            type: "integer",
            description: "Optional net molecular charge override.",
          },
          multiplicity: {
            type: "integer",
            minimum: 1,
            description: "Optional spin multiplicity override.",
          },
          allow_online_lookup: {
            type: "boolean",
            description: "Allow querying PubChem 3D SDF / CanonicalSMILES when name does not match an offline template (default true).",
          },
        },
        additionalProperties: false,
      },
      async execute(args = {}, ctx = {}) {
        if (typeof controller.buildMolecule !== "function") {
          throw new Error("Parametric 3D structure builder is not available in this controller.");
        }
        return await controller.buildMolecule(args, ctx.signal);
      },
    },
    {
      name: "modify_molecule",
      description: "Programmatically edit the currently loaded 3D molecule: replace an atom's element, graft a 3D functional-group fragment onto an atom (e.g. replace an H with -Ph/-COOH/-NO2/-CF3), set an exact bond length/angle/dihedral (moving only the downstream fragment), or assemble a 2-molecule non-covalent complex / reaction guess with 6-DOF pose.",
      parameters: {
        type: "object",
        properties: {
          op: {
            type: "string",
            enum: ["replace_element", "graft_fragment", "set_bond_length", "set_bond_angle", "set_dihedral", "assemble_complex"],
            description: "3D molecular modification operation.",
          },
          atom_index: {
            type: "integer",
            minimum: 1,
            description: "1-based target atom index for replace_element or graft_fragment.",
          },
          element: {
            type: ["string", "integer"],
            description: "When op='replace_element': target element symbol (e.g. 'N', 'O', 'F', 'Cl') or atomic number (1-118).",
          },
          fragment: {
            type: "string",
            enum: [...FRAGMENT_IDS],
            description: "When op='graft_fragment': 3D fragment ID (methyl, hydroxyl, amino, carboxyl, formyl, nitro, trifluoromethyl, cyano, methoxy, ethynyl, tert_butyl, phenyl, cyclohexyl).",
          },
          atom_indices: {
            type: "array",
            items: {type: "integer", minimum: 1},
            minItems: 2,
            maxItems: 4,
            description: "1-based atom indices: [i,j] for set_bond_length, [i,j,k] for set_bond_angle, [i,j,k,l] for set_dihedral.",
          },
          value: {
            type: "number",
            description: "Target internal coordinate value: Å for set_bond_length, degrees for set_bond_angle (1..180) or set_dihedral (-180..180).",
          },
          guest_preset: {
            type: "string",
            enum: [...COMPLEX_PRESET_IDS],
            description: "When op='assemble_complex': built-in guest preset (water, ammonia, fluoride, chloride, hf, methane, fluoromethane, benzene, ethene, butadiene, co2).",
          },
          guest_xyz: {
            type: "string",
            description: "When op='assemble_complex': optional custom guest XYZ block in Angstroms.",
          },
          guest_charge: {
            type: "integer",
            description: "When op='assemble_complex': optional formal charge for custom guest_xyz.",
          },
          dx: {type: "number", description: "Guest X translation offset in Å (auto-suggested non-overlapping gap if dx/dy/dz omitted)."},
          dy: {type: "number", description: "Guest Y translation offset in Å."},
          dz: {type: "number", description: "Guest Z translation offset in Å."},
          rx: {type: "number", description: "Guest X Euler rotation in degrees."},
          ry: {type: "number", description: "Guest Y Euler rotation in degrees."},
          rz: {type: "number", description: "Guest Z Euler rotation in degrees."},
        },
        required: ["op"],
        additionalProperties: false,
      },
      async execute(args = {}) {
        if (typeof controller.modifyMolecule !== "function") {
          throw new Error("Programmatic 3D molecule modification is not available in this controller.");
        }
        return await controller.modifyMolecule(args);
      },
    },
    {
      name: "measure_geometry",
      description: "Compute exact interatomic distance (2 atoms, Å), bond angle (3 atoms, deg), or IUPAC dihedral angle (4 atoms, deg) on the currently loaded molecule using 1-based atom indices.",
      parameters: {
        type: "object",
        properties: {
          atom_indices: {
            type: "array",
            items: {type: "integer", minimum: 1},
            minItems: 2,
            maxItems: 4,
            description: "1-based atom indices: [i, j] for distance, [i, j, k] for angle, [i, j, k, l] for dihedral.",
          },
        },
        required: ["atom_indices"],
        additionalProperties: false,
      },
      async execute(args = {}) {
        const mol = await controller.getMoleculeGeometry();
        return measureGeometry(mol.numbers, mol.coordinates, args.atom_indices);
      },
    },
    {
      name: "list_available_methods",
      description: "Query ALL runnable quantum chemistry methods (Original Methods GQC-Rxn-3c & HARP DPA3-EFH, featured methods, DPA4-OMol25 MLIPs, semiempirical xTB, wavefunction HF/MP2/CCSD(T), named DFT, and all LibXC functionals/components) plus ALL built-in and bundled BSE basis sets available in the active backend.",
      parameters: {
        type: "object",
        properties: {
          query: {
            type: "string",
            description: "Optional case-insensitive filter substring (e.g. 'harp', 'gqc-rxn-3c', 'pbe', 'b3lyp', 'dpa4', 'xtb', 'ccsd', 'r2scan', 'm06'). Omit to retrieve the complete catalog.",
          },
          category: {
            type: "string",
            enum: ["all", "original", "featured", "mlip", "semiempirical", "wavefunction", "dft", "libxc", "libxcComponent"],
            description: "Optional method category filter (default 'all'; 'original' lists GQC-Rxn-3c and HARP).",
          },
          limit: {
            type: "integer",
            minimum: 1,
            maximum: 1000,
            description: "Optional cap on detailed method entries returned; omit to receive the complete catalog with zero truncation.",
          },
        },
        additionalProperties: false,
      },
      async execute(args = {}) {
        return await controller.listMethods(args);
      },
    },
    {
      name: "configure_calculation",
      description: "Configure workbench calculation settings (accuracy preset, method, basis set, implicit C-PCM solvent, task hint, charge, spin multiplicity, RI/DF density fitting, analytic forces, vibrational analysis, DFT grid).",
      parameters: {
        type: "object",
        properties: {
          accuracy_preset: {
            type: "string",
            enum: ["mlip", "low", "medium", "high", "xhigh", "custom"],
            description: "Optional named accuracy preset (mlip = AI Fast DPA4-OMol25, low = GFN2-xTB, medium = r2SCAN-3c, high = B3LYP-D3/def2-TZVP, xhigh = wB97M-V/def2-TZVPP, custom).",
          },
          method: {
            type: "string",
            description: "Method ID (e.g. 'gqc-rxn-3c', 'pbe', 'b3lyp', 'wb97m-v', 'r2scan-3c', 'gfn1-xtb', 'dpa4-nano-omol25', 'dpa4-mini-omol25', 'dpa4-neo-omol25', 'harp').",
          },
          basis: {
            type: "string",
            description: "Basis set ID (e.g. 'sto-3g', 'def2-svp', 'def2-tzvp', '6-31g*', 'cc-pvdz'). Ignored for built-in-basis methods like GFN1-xTB, r2SCAN-3c, DPA4, or HARP.",
          },
          solvent: {
            type: "string",
            enum: [
              "vacuum", "none", "water", "dmso", "acetonitrile", "methanol", "ethanol",
              "acetone", "dcm", "thf", "chloroform", "diethyl-ether", "toluene",
              "benzene", "cyclohexane", "hexane", "custom",
            ],
            description: "Implicit C-PCM solvent environment ('vacuum'/'none' for gas phase, built-in solvents like 'water'/'acetonitrile'/'dmso'/'thf', or 'custom' with solvent_eps).",
          },
          solvent_eps: {
            type: "number",
            minimum: 1.001,
            maximum: 1000000,
            description: "Custom static dielectric constant ε when solvent='custom' (e.g. 78.36).",
          },
          task: {
            type: "string",
            enum: ["energy", "opt", "freq", "opt_freq", "ts"],
            description: "Optional calculation task hint ('freq'/'opt_freq' enables harmonic vibrations; use run_calculation mode='ts' to launch transition-state saddle optimization).",
          },
          charge: {type: "integer"},
          multiplicity: {type: "integer", minimum: 1},
          with_forces: {type: "boolean"},
          with_vibrations: {type: "boolean"},
          temperature_k: {type: "number", minimum: 1},
          scf_df: {type: "boolean", description: "Enable RI/DF density fitting for SCF when supported."},
          grid: {type: "integer", minimum: 0, maximum: 9, description: "DFT quadrature grid level (0-9)."},
        },
        additionalProperties: false,
      },
      async execute(args = {}) {
        return await controller.configureCalculation(args);
      },
    },
    {
      name: "run_calculation",
      description: "Execute a real single-point, geometry optimization, or first-order transition-state (TS) saddle optimization calculation in the active workbench engine (WASM/WebGPU, HARP DPA3-EFH with analytic HVP Hessian, DPA4-OMol25 MLIP, or connected local server) and return the converged numerical results.",
      mutatesCompute: true,
      needsConfirmation: (args, snapshot) => estimateCalculationCost(args, snapshot),
      parameters: {
        type: "object",
        properties: {
          mode: {
            type: "string",
            enum: ["single_point", "optimize", "ts"],
            description: "Run a single-point energy evaluation, minimum geometry optimization, or transition-state (TS) first-order saddle optimization with harmonic imaginary-mode verification.",
          },
          with_forces: {
            type: "boolean",
            description: "Optional override to compute analytic forces during a single-point run.",
          },
          with_vibrations: {
            type: "boolean",
            description: "Optional override to compute harmonic frequencies and thermochemistry.",
          },
        },
        required: ["mode"],
        additionalProperties: false,
      },
      async execute(args = {}, ctx = {}) {
        return await controller.runCalculation(args, ctx.signal);
      },
    },
    {
      name: "visualize_result",
      description: "Update the 3D molecular viewport and results dock to display a molecular orbital (HOMO/LUMO/index), electron density, spin density, electrostatic potential (ESP) surface, dipole arrow, partial-charge coloring, force vectors, or normal-mode vibration animation.",
      parameters: {
        type: "object",
        properties: {
          view: {
            type: "string",
            enum: ["orbital", "density", "spin", "esp", "vibration", "stop_vibration", "dipole", "charges", "clear_surface"],
            description: "Visualization action to activate in the 3D viewport.",
          },
          orbital: {
            type: "string",
            description: "When view='orbital': 'HOMO', 'LUMO', 'HOMO-1', 'LUMO+1', or a 1-based MO index string like '5'.",
          },
          spin: {
            type: "string",
            enum: ["alpha", "beta"],
            description: "Spin channel for unrestricted orbitals (default 'alpha').",
          },
          mode_index: {
            type: "integer",
            minimum: 1,
            description: "When view='vibration': 1-based vibrational mode index to animate.",
          },
        },
        required: ["view"],
        additionalProperties: false,
      },
      async execute(args = {}) {
        return await controller.visualizeResult(args);
      },
    },
    {
      name: "highlight_atoms",
      description: "Highlight specific 1-based atom indices in the 3D molecular viewer (or clear selection with an empty array) to draw the user's attention to an active site or functional group.",
      parameters: {
        type: "object",
        properties: {
          atom_indices: {
            type: "array",
            items: {type: "integer", minimum: 1},
            description: "1-based atom indices to highlight in the 3D viewer. Pass [] to clear.",
          },
        },
        required: ["atom_indices"],
        additionalProperties: false,
      },
      async execute(args = {}) {
        return await controller.highlightAtoms(args.atom_indices ?? []);
      },
    },
    {
      name: "compare_history",
      description: "Read saved/recent calculation history and compute relative energy differences (ΔE in Eh, eV, kcal/mol, kJ/mol) across isomers, conformers, or methods.",
      parameters: {
        type: "object",
        properties: {
          run_ids: {
            type: "array",
            items: {type: "string"},
            description: "Optional list of history record IDs to compare. Omit to compare recent runs.",
          },
          reference_id: {
            type: "string",
            description: "Optional reference record ID for ΔE=0. Defaults to the lowest-energy entry.",
          },
          limit: {
            type: "integer",
            minimum: 1,
            maximum: 20,
            description: "Maximum recent runs to include when run_ids is omitted (default 10).",
          },
        },
        additionalProperties: false,
      },
      async execute(args = {}) {
        const records = await controller.getHistoryRecords();
        return compareHistoryRuns(records, {
          runIds: args.run_ids,
          referenceId: args.reference_id,
          limit: args.limit,
        });
      },
    },
    {
      name: "export_report",
      description: "Generate a structured summary report (Markdown, XYZ coordinates, BibTeX citation, .gqc.json project archive, or compressed #share= URL) for the active molecule and latest calculation result.",
      parameters: {
        type: "object",
        properties: {
          format: {
            type: "string",
            enum: ["markdown", "xyz", "bibtex", "gqc_json", "share_url"],
            description: "Output report or archive format.",
          },
        },
        required: ["format"],
        additionalProperties: false,
      },
      async execute(args = {}) {
        return await controller.exportReport(args.format || "markdown");
      },
    },
    {
      name: "list_qc_skills",
      description: "List available on-demand computational chemistry workflow skills (both built-in GenerativeQC SOPs and user custom skills). Call load_qc_skill on a relevant skill ID to read full actionable instructions.",
      parameters: {
        type: "object",
        properties: {
          query: {
            type: "string",
            description: "Optional filter keyword (e.g. 'ts', 'solvation', 'scf', 'basis', 'nci', 'tddft').",
          },
        },
        additionalProperties: false,
      },
      async execute(args = {}) {
        if (typeof controller.listQcSkills === "function") {
          return await controller.listQcSkills(args);
        }
        return listQcSkillsIndex({lang: controller.getLang?.() ?? "zh", query: args.query ?? ""});
      },
    },
    {
      name: "load_qc_skill",
      description: "Load full step-by-step computational chemistry instructions for one enabled skill ID returned by list_qc_skills or listed in the system prompt.",
      parameters: {
        type: "object",
        properties: {
          skill_id: {
            type: "string",
            description: "Skill ID to load (e.g. 'method-basis-selection', 'ts-neb-irc-workflow', 'wavefunction-analysis', 'thermo-solvation', 'spectra-excited', 'troubleshooting', or a custom skill ID).",
          },
        },
        required: ["skill_id"],
        additionalProperties: false,
      },
      async execute(args = {}) {
        if (typeof controller.loadQcSkill === "function") {
          return await controller.loadQcSkill(args.skill_id);
        }
        return loadQcSkillContent(args.skill_id, {lang: controller.getLang?.() ?? "zh"});
      },
    },
    {
      name: "edit_geometry_and_symmetry",
      description: "Detect or enforce molecular point-group symmetry, automatically add/remove hydrogens, clean 3D geometry with MMFF94, apply an unsent 2D Sketcher or SMILES draft into the 3D workbench, run Seeger-Pople wavefunction stability check, or open Studio dialogs (1D PES scan, conformer search, CI-NEB/IRC reaction path, offline 2D/3D/Complex builder, Reaction Diagram & SI studio).",
      parameters: {
        type: "object",
        properties: {
          action: {
            type: "string",
            enum: [
              "detect_symmetry",
              "symmetrize",
              "add_hydrogens",
              "remove_hydrogens",
              "clean_geometry",
              "apply_pending_draft",
              "open_scan_dialog",
              "open_conformers",
              "open_reaction_dialog",
              "open_builder_studio",
              "open_diagram_si",
              "check_stability",
            ],
            description: "Geometry, symmetry, draft-commit, stability, or studio dialog operation to execute.",
          },
          tab: {
            type: "string",
            enum: ["sketch2d", "geom3d", "complex", "diagram", "si", "neb", "irc"],
            description: "Optional sub-tab when action is 'open_builder_studio', 'open_diagram_si', or 'open_reaction_dialog'.",
          },
          tolerance_angstrom: {
            type: "number",
            minimum: 0.001,
            maximum: 0.5,
            description: "Optional symmetry tolerance in Angstroms for detect_symmetry/symmetrize (default 0.08).",
          },
        },
        required: ["action"],
        additionalProperties: false,
      },
      async execute(args = {}) {
        if (typeof controller.editGeometryAndSymmetry !== "function") {
          throw new Error("Geometry & symmetry editing is not available in this controller.");
        }
        return await controller.editGeometryAndSymmetry(args);
      },
    },
    {
      name: "run_excited_states",
      description: "Run closed-shell TD-DFT / TDA / RPA / CIS excited-state analysis (UV-Vis absorption, ECD rotatory strengths, Hole-Electron Sr/D/t metrics, and NTO weights) on the currently converged local SCF/DFT ground state.",
      mutatesCompute: true,
      parameters: {
        type: "object",
        properties: {
          n_roots: {
            type: "integer",
            minimum: 1,
            maximum: 20,
            description: "Number of excited-state roots to compute (default 6).",
          },
          method: {
            type: "string",
            enum: ["rpa", "tda", "cis"],
            description: "Response formalism: full TD-DFT/TDHF ('rpa', default) or Tamm-Dancoff / CIS ('tda'/'cis').",
          },
          spin: {
            type: "string",
            enum: ["singlet", "triplet"],
            description: "Excited-state spin manifold (default 'singlet').",
          },
        },
        additionalProperties: false,
      },
      async execute(args = {}) {
        if (typeof controller.runExcitedStates !== "function") {
          throw new Error("Excited-state TD-DFT analysis is not available in this controller.");
        }
        return await controller.runExcitedStates(args);
      },
    },
    {
      name: "run_spectroscopy_properties",
      description: "Compute first-principles linear-response spectroscopy properties on the converged closed-shell local SCF/DFT state: analytic CPHF/CPKS static dipole polarizability ('polarizability'), Raman scattering activities & depolarization ratios ('raman', requires vibrations), or Becke-IGAIM/CSGT QM NMR nuclear shieldings & chemical shifts ('nmr').",
      mutatesCompute: true,
      parameters: {
        type: "object",
        properties: {
          property: {
            type: "string",
            enum: ["polarizability", "raman", "nmr"],
            description: "Spectroscopy property to compute.",
          },
        },
        required: ["property"],
        additionalProperties: false,
      },
      async execute(args = {}) {
        if (typeof controller.runSpectroscopyProperties !== "function") {
          throw new Error("Spectroscopy response analysis is not available in this controller.");
        }
        return await controller.runSpectroscopyProperties(args);
      },
    },
    {
      name: "run_multiwfn_analysis",
      description: "Run Multiwfn-grade wavefunction analysis on the converged local SCF/DFT state: exact Mayer & Wiberg bond orders ('bond_orders'), Hirshfeld/ADCH/CHELPG/RESP atomic charges ('charges'), QTAIM electron-density topology BCP/RCP/bond paths & Espinosa H-bond energy ('qtaim'), IGMH inter-fragment weak interaction analysis ('igmh'), or Conceptual DFT Fukui & Dual Descriptor reactivity indices ('cdft').",
      mutatesCompute: true,
      parameters: {
        type: "object",
        properties: {
          analysis: {
            type: "string",
            enum: ["bond_orders", "charges", "qtaim", "igmh", "cdft"],
            description: "Wavefunction analysis module to execute.",
          },
          charge_scheme: {
            type: "string",
            enum: ["all", "hirshfeld", "adch", "chelpg", "resp"],
            description: "When analysis='charges': optional focus scheme (default 'all').",
          },
          frag_a_range: {
            type: "string",
            description: "When analysis='igmh': optional 1-based atom index specification for Fragment A (e.g. '1-3' or '1,2,3'); omit to auto-detect fragments.",
          },
          cdft_mode: {
            type: "string",
            enum: ["fmo", "3state"],
            description: "When analysis='cdft': Frontier-Orbital approximation ('fmo', default) or exact 3-state finite difference ('3state').",
          },
        },
        required: ["analysis"],
        additionalProperties: false,
      },
      async execute(args = {}) {
        if (typeof controller.runMultiwfnAnalysis !== "function") {
          throw new Error("Multiwfn wavefunction analysis is not available in this controller.");
        }
        return await controller.runMultiwfnAnalysis(args);
      },
    },
    {
      name: "run_reaction_path",
      description: "Run IDPP + CI-NEB transition-state path search ('neb') between reactant and product XYZ geometries (or a built-in reaction preset, optionally followed by automatic P-RFO TS refinement when refine_ts=true), OR trace forward/backward mass-weighted RK2 Intrinsic Reaction Coordinate ('irc') from a converged transition state with an imaginary vibrational mode. Supports ANY force-capable method directly — prefer 'gqc-rxn-3c' for first-principles DFT reactions/barriers (72 elements H–La & Hf–Rn, any charge/spin) or 'harp' for ultra-fast neutral singlet H/C/N/O TS search with analytic HVP Hessian, as well as 'gfn2-xtb', 'gfn1-xtb', 'dpa4-neo-omol25', 'r2scan-3c', 'b3lyp', 'pbe', 'hf', or any other force-capable method from list_methods.",
      mutatesCompute: true,
      needsConfirmation: (args, snapshot) => {
        const nAtoms = Number(snapshot.molecule?.atomCount ?? 0);
        const isNeb = args.kind === "neb";
        const rxnMethod = String(args.method || snapshot.config?.method || "").toLowerCase();
        const isHarp = rxnMethod === "harp";
        return {
          confirm: nAtoms > 8 || (isNeb && Number(args.max_iter ?? 20) > 25) || (isHarp && Boolean(args.refine_ts) && nAtoms > 10),
          reason: isNeb
            ? `CI-NEB path search${args.refine_ts ? " + P-RFO TS refinement" : ""} (${args.images ?? 7} images × up to ${args.max_iter ?? 20} iterations${isHarp ? ", HARP" : ""}) evaluates multiple molecular forces.`
            : `Mass-weighted IRC path tracing (${args.max_steps ?? 20} steps/branch${isHarp ? ", HARP" : ""}) evaluates sequential forces along both reaction branches.`,
        };
      },
      parameters: {
        type: "object",
        properties: {
          kind: {
            type: "string",
            enum: ["neb", "irc"],
            description: "'neb' for CI-NEB barrier/TS search, or 'irc' for forward/backward IRC path verification from a TS.",
          },
          method: {
            type: "string",
            description: "Optional evaluation method ID: any force-capable method (prefer 'gqc-rxn-3c' for first-principles DFT reactions/barriers across 72 elements, 'harp' for fast neutral singlet H/C/N/O reactive TS/NEB/IRC, or 'gfn2-xtb', 'gfn1-xtb', 'dpa4-neo-omol25', 'r2scan-3c', 'b3lyp', 'pbe', 'hf', etc.).",
          },
          preset: {
            type: "string",
            enum: ["hcn-hnc", "ch3nc-ch3cn", "h2co-h2-co", "sn2-f-ch3f"],
            description: "When kind='neb': optional built-in reaction preset populating reactant & product XYZ ('hcn-hnc', 'ch3nc-ch3cn', 'h2co-h2-co' are neutral singlet H/C/N/O and compatible with HARP).",
          },
          reactant_xyz: {
            type: "string",
            description: "When kind='neb': reactant XYZ block in Angstroms.",
          },
          product_xyz: {
            type: "string",
            description: "When kind='neb': product XYZ block in Angstroms.",
          },
          images: {
            type: "integer",
            minimum: 5,
            maximum: 15,
            description: "When kind='neb': number of NEB images including endpoints (default 7).",
          },
          max_iter: {
            type: "integer",
            minimum: 5,
            maximum: 80,
            description: "When kind='neb': maximum CI-NEB iterations (default 20).",
          },
          refine_ts: {
            type: "boolean",
            description: "When kind='neb': if true, automatically load the CI-NEB climbing-image peak and run P-RFO transition-state optimization (mode='ts') at the same method, returning refinedTs alongside the NEB barrier.",
          },
          max_steps: {
            type: "integer",
            minimum: 5,
            maximum: 60,
            description: "When kind='irc': maximum mass-weighted RK2 steps per branch (default 20).",
          },
          step_size: {
            type: "number",
            minimum: 0.02,
            maximum: 0.25,
            description: "When kind='irc': mass-weighted step size in amu^(1/2)·Bohr (default 0.10).",
          },
        },
        required: ["kind"],
        additionalProperties: false,
      },
      async execute(args = {}, {signal} = {}) {
        if (typeof controller.runReactionPath !== "function") {
          throw new Error("Reaction path workflows (CI-NEB / IRC) are not available in this controller.");
        }
        return await controller.runReactionPath(args, signal);
      },
    },
  ];
}

/** Expose the same Workbench Tool Registry to external browser agents via
 * ``window.gqcAgent`` and (when supported) the WebMCP ``navigator.modelContext`` API. */
export function registerExternalAgentBridge(tools, controller, targetGlobal = globalThis) {
  const toolMap = new Map(tools.map(t => [t.name, t]));
  const bridge = Object.freeze({
    version: "1.0",
    listTools: () => tools.map(t => ({
      name: t.name,
      description: t.description,
      parameters: t.parameters,
    })),
    getState: opts => controller.getState(opts),
    callTool: async (name, args = {}) => {
      const tool = toolMap.get(name);
      if (!tool) throw new Error(`Unknown workbench tool: ${name}`);
      return await tool.execute(args, {});
    },
  });

  if (targetGlobal && typeof targetGlobal === "object") {
    targetGlobal.gqcAgent = bridge;
  }

  // Opt-in WebMCP registration when the browser exposes navigator.modelContext.
  const modelContext = targetGlobal?.navigator?.modelContext;
  if (modelContext && typeof modelContext.registerTool === "function") {
    for (const tool of tools) {
      try {
        modelContext.registerTool({
          name: `generativeqc_${tool.name}`,
          description: tool.description,
          inputSchema: tool.parameters,
          execute: async args => await tool.execute(args ?? {}, {}),
        });
      } catch {
        // Ignore duplicate or unsupported WebMCP registrations cleanly.
      }
    }
  }
  return bridge;
}
