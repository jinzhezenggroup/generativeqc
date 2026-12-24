export const BUILTIN_BASIS_MAX_Z = 18;
export const EXTENDED_BASIS_MAX_Z = 36;

/** Canonical basis-bound composite selectors mapped to their defining basis names.
 * Electronic-only selectors (e.g. gqc-rxn-3c-elec-rks) intentionally stay unbound. */
const BOUND_COMPOSITE_BASES = new Map([
  ["r2scan-3c", "def2-mTZVPP"],
  ["r2scan-3c-rks", "def2-mTZVPP"],
  ["r2scan-3c-uks", "def2-mTZVPP"],
  ["gqc-rxn-3c", "ma-def2-SVP-pol"],
  ["gqc-rxn-3c-rks", "ma-def2-SVP-pol"],
  ["gqc-rxn-3c-uks", "ma-def2-SVP-pol"],
]);

/** Return the defining basis name for a canonical bound composite selector, or "". */
export function boundCompositeBasis(methodId) {
  const normalized = String(methodId ?? "").trim().toLowerCase();
  return BOUND_COMPOSITE_BASES.get(normalized) ?? "";
}

export const extraBases = new Map([
  ["6-31g", "6-31G"], ["6-31g-d", "6-31G(d)"], ["6-31g-dp", "6-31G(d,p)"],
  ["6-31+g-d", "6-31+G(d)"], ["6-311++g-dp", "6-311++G(d,p)"],
  ["cc-pvdz", "cc-pVDZ"], ["cc-pvtz", "cc-pVTZ"],
  ["aug-cc-pvdz", "aug-cc-pVDZ"], ["aug-cc-pvtz", "aug-cc-pVTZ"], ["aug-cc-pvqz", "aug-cc-pVQZ"],
  ["def2-tzvpp", "def2-TZVPP"],
]);

/** Built-in WASM orbital bases that only embed H–Ar (Z=1..18) in the binary, paired with
 * full H–Kr (Z=1..36) all-electron Basis Set Exchange JSON assets in basis-data/<id>.json
 * for seamless transition-metal (Sc–Zn) and 4th-row fallback. */
export const extendedBuiltinBases = new Map([
  ["def2-svp", "def2-SVP"],
  ["def2-tzvp", "def2-TZVP"],
  ["sto-3g", "STO-3G"],
]);

const ELEMENT_SYMBOLS = [
  "", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
  "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca", "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Ga", "Ge", "As", "Se", "Br", "Kr",
  "Rb", "Sr", "Y", "Zr", "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu",
  "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
  "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

/** Whether a built-in orbital basis choice needs to auto-load its Z=1..36 BSE JSON asset
 * because the molecule contains elements beyond H–Ar (Z > 18). */
export function needsExtendedBasisFallback(choice, builtinBases, numbers) {
  const normalized = String(choice ?? "").trim().toLowerCase();
  if (!normalized || normalized === "local-bse") return false;
  if (!extendedBuiltinBases.has(normalized)) return false;
  if (Array.isArray(builtinBases) && !builtinBases.some(b => String(b).toLowerCase() === normalized)) {
    return false;
  }
  return Array.isArray(numbers) && numbers.some(z => Number.isInteger(z) && z > BUILTIN_BASIS_MAX_Z);
}

/** Validate element coverage for the chosen method/basis before calling WASM so missing
 * elements produce an actionable localized message instead of raw C API "invalid argument".
 * Returns null when covered, or a localized error string when unsupported. */
export function validateBasisElementCoverage({
  methodId = "",
  methodFixedBasis = "",
  basisId = "",
  basisLabel = "",
  numbers = [],
  parsedBasis = null,
  isBuiltinMethod = false,
  lang = "zh",
} = {}) {
  if (!Array.isArray(numbers) || !numbers.length) return null;
  const en = lang === "en";
  const uniqueZ = [...new Set(numbers.filter(z => Number.isInteger(z) && z > 0))].sort((a, b) => a - b);
  if (!uniqueZ.length) return null;
  const symOf = z => ELEMENT_SYMBOLS[z] || `Z=${z}`;
  const normMethod = String(methodId ?? "").trim().toLowerCase();
  const normBasis = String(basisId ?? "").trim().toLowerCase();
  const displayBasis = String(basisLabel || extendedBuiltinBases.get(normBasis) || extraBases.get(normBasis) || basisId || "basis").trim();

  if (isBuiltinMethod) {
    if (normMethod.includes("xtb")) {
      const overRn = uniqueZ.find(z => z > 86);
      if (overRn !== undefined) {
        const sym = symOf(overRn);
        return en
          ? `GFN-xTB covers H–Rn (Z=1–86), but this molecule contains ${sym} (Z=${overRn}). Consider DPA4-OMol25 (H–Og) or a custom BSE JSON basis with DFT.`
          : `GFN-xTB 仅覆盖 H–Rn (Z=1–86)，当前分子包含 ${sym} (Z=${overRn})。请改用 DPA4-OMol25（支持 H–Og）或导入自定义 BSE JSON 基组运行 DFT。`;
      }
    }
    return null;
  }

  // Canonical GQC-Rxn-3c composite covers the 72 Karlsruhe def2-ECP elements H–La (Z=1–57)
  // and Hf–Rn (Z=72–86), explicitly rejecting 4f lanthanides Ce–Lu (Z=58–71) and Z > 86.
  // Electronic-only selectors (gqc-rxn-3c-elec-*) remain unbound and follow ordinary basis rules.
  if (boundCompositeBasis(normMethod) === "ma-def2-SVP-pol") {
    const badLanthanide = uniqueZ.find(z => z >= 58 && z <= 71);
    if (badLanthanide !== undefined) {
      const sym = symOf(badLanthanide);
      return en
        ? `GQC-Rxn-3c covers the 72 Karlsruhe def2 elements H–La (Z=1–57) and Hf–Rn (Z=72–86) and does not support 4f lanthanide ${sym} (Z=${badLanthanide}). Switch to another DFT method with a dedicated lanthanide ECP basis or GFN2-xTB.`
        : `GQC-Rxn-3c 覆盖 72 个 Karlsruhe def2 元素 H–La (Z=1–57) 与 Hf–Rn (Z=72–86)，不支持 4f 镧系元素 ${sym} (Z=${badLanthanide})。请改用配备专用镧系 ECP 基组的其他 DFT 方法或 GFN2-xTB。`;
    }
    const overRn = uniqueZ.find(z => z > 86);
    if (overRn !== undefined) {
      const sym = symOf(overRn);
      return en
        ? `GQC-Rxn-3c covers H–La (Z=1–57) and Hf–Rn (Z=72–86), but this molecule contains ${sym} (Z=${overRn}).`
        : `GQC-Rxn-3c 仅覆盖 H–La (Z=1–57) 与 Hf–Rn (Z=72–86)，当前分子包含 ${sym} (Z=${overRn})。`;
    }
    // Built-in ma-def2-SVP-pol (with Karlsruhe def2-ECP for Z>=37) covers all 72 elements above.
    if (methodFixedBasis) return null;
  }

  // Bound-basis composite methods (e.g. r2SCAN-3c -> def2-mTZVPP) cannot accept external basisData.
  if (methodFixedBasis) {
    const overAr = uniqueZ.find(z => z > BUILTIN_BASIS_MAX_Z);
    if (overAr !== undefined) {
      const sym = symOf(overAr);
      const methodName = normMethod.startsWith("r2scan-3c") ? "r²SCAN-3c" : methodId;
      return en
        ? `${methodName}'s built-in ${methodFixedBasis} basis covers H–Ar (Z=1–18) only, but this molecule contains ${sym} (Z=${overAr}). Switch to r²SCAN / def2-SVP, PBE / def2-SVP (covers H–Kr transition metals), or GFN2-xTB.`
        : `${methodName} 内置基组 ${methodFixedBasis} 仅覆盖 H–Ar (Z=1–18)，当前分子包含 ${sym} (Z=${overAr})。请改用 r²SCAN / def2-SVP、PBE / def2-SVP（支持 H–Kr 过渡金属）或 GFN2-xTB。`;
    }
    return null;
  }

  // External BSE preset or user-uploaded custom BSE JSON: check exact element map.
  if (parsedBasis?.elements instanceof Map) {
    const missing = uniqueZ.find(z => !parsedBasis.elements.has(z));
    if (missing !== undefined) {
      const sym = symOf(missing);
      if (missing <= EXTENDED_BASIS_MAX_Z) {
        return en
          ? `Basis set ${displayBasis} does not include ${sym} (Z=${missing}). For K–Kr / 1st-row transition metals (Z=19–36), switch to def2-SVP, def2-TZVP, def2-TZVPP, STO-3G, or GFN2-xTB, or import a custom BSE JSON basis.`
          : `基组 ${displayBasis} 未包含 ${sym} (Z=${missing})。对于第 4 周期及第一过渡系元素 (K–Kr, Z=19–36)，请改用 def2-SVP、def2-TZVP、def2-TZVPP、STO-3G 或 GFN2-xTB，也可导入自定义 BSE JSON 基组。`;
      }
      return en
        ? `Basis set ${displayBasis} does not include heavy element ${sym} (Z=${missing}) (bundled orbital bases cover up to Kr, Z=36). Switch to GFN2-xTB (H–Rn, Z=1–86), DPA4-OMol25 (H–Og), or import a custom BSE JSON basis (with ECP) covering ${sym}.`
        : `基组 ${displayBasis} 未包含重元素 ${sym} (Z=${missing})（内置轨道基组最高覆盖至 Kr, Z=36）。请改用 GFN2-xTB（支持 H–Rn, Z=1–86）、DPA4-OMol25（支持 H–Og），或导入包含 ${sym} 的自定义 BSE JSON 基组（含 ECP）。`;
    }
    return null;
  }

  // Built-in WASM orbital basis: H–Ar in binary, or H–Kr via auto-loaded extendedBuiltinBases JSON.
  const maxAllowed = extendedBuiltinBases.has(normBasis) ? EXTENDED_BASIS_MAX_Z : BUILTIN_BASIS_MAX_Z;
  const unsupported = uniqueZ.find(z => z > maxAllowed);
  if (unsupported !== undefined) {
    const sym = symOf(unsupported);
    if (unsupported <= EXTENDED_BASIS_MAX_Z) {
      return en
        ? `Built-in basis ${displayBasis} covers H–Ar (Z=1–18) only, but this molecule contains ${sym} (Z=${unsupported}). Switch to def2-SVP, def2-TZVP, def2-TZVPP, STO-3G (covers H–Kr), or GFN2-xTB, or import a custom BSE JSON basis.`
        : `内置基组 ${displayBasis} 仅覆盖 H–Ar (Z=1–18)，当前分子包含 ${sym} (Z=${unsupported})。请改用 def2-SVP、def2-TZVP、def2-TZVPP、STO-3G（支持 H–Kr 过渡金属）或 GFN2-xTB，也可导入自定义 BSE JSON 基组。`;
    }
    return en
      ? `Basis set ${displayBasis} does not include heavy element ${sym} (Z=${unsupported}) (bundled orbital bases cover up to Kr, Z=36). Switch to GFN2-xTB (H–Rn, Z=1–86), DPA4-OMol25 (H–Og), or import a custom BSE JSON basis (with ECP) covering ${sym}.`
      : `基组 ${displayBasis} 未包含重元素 ${sym} (Z=${unsupported})（内置轨道基组最高覆盖至 Kr, Z=36）。请改用 GFN2-xTB（支持 H–Rn, Z=1–86）、DPA4-OMol25（支持 H–Og），或导入包含 ${sym} 的自定义 BSE JSON 基组（含 ECP）。`;
  }
  return null;
}

const auxiliaryBasisPattern = /(?:-rifit|-jkfit|-jfit|-optri)$/i;

/** Whether a bundled basis name is an auxiliary fitting set rather than an orbital basis. */
export function isAuxiliaryBasis(name) {
  return typeof name === "string" && auxiliaryBasisPattern.test(name.trim());
}

/** Build deduplicated orbital basis choices, excluding auxiliary fitting sets. */
export function buildBasisChoices(builtinBases, hasCustomBasis = false) {
  const seen = new Set();
  const choices = [];
  for (const name of builtinBases) {
    if (!name || isAuxiliaryBasis(name) || seen.has(name)) continue;
    seen.add(name);
    choices.push(name);
  }
  for (const name of extraBases.keys()) {
    if (seen.has(name)) continue;
    seen.add(name);
    choices.push(name);
  }
  if (hasCustomBasis) choices.push("local-bse");
  return choices;
}

/** Whether a basis choice must be loaded from local BSE JSON rather than native WASM storage. */
export function isExternalBasisChoice(choice, builtinBases) {
  if (choice === "local-bse") return true;
  return extraBases.has(choice) && !builtinBases.includes(choice);
}

const orbitals = new Set(["gto", "gto_cartesian", "gto_spherical"]);
const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?$/;
const list = (value, what) => {
  if (!Array.isArray(value) || !value.length) throw new Error(`${what} 必须是非空数组。`);
  return value;
};
const integer = (value, max, what) => {
  if (!Number.isInteger(value) || value < 0 || value > max) throw new Error(`${what} 超出范围。`);
  return value;
};
function real(value, positive, what) {
  if ((typeof value !== "string" && typeof value !== "number") || !decimal.test(String(value)))
    throw new Error(`${what} 不是有效十进制数值。`);
  const text = String(value).replace(/[dD]/, "E"), number = Number(text);
  if (!Number.isFinite(number) || (positive && number <= 0) || (number === 0 && /[1-9]/.test(text.split(/[eE]/)[0])))
    throw new Error(`${what} 超出原生 FP64 范围。`);
  return number;
}

/** Parse BSE complete JSON without changing source contraction or scalar ECP conventions. */
export function parseBasis(text, fallbackName = "Custom basis") {
  const source = JSON.parse(text);
  if (source?.molssi_bse_schema?.schema_type !== "complete" || source.molssi_bse_schema.schema_version !== "0.1" ||
      typeof source.version !== "string" || !source.version.trim() || !source.elements || Array.isArray(source.elements))
    throw new Error("需要 Basis Set Exchange 的 Complete JSON（0.1）。");
  const kinds = new Set(list(source.function_types, "function_types"));
  if ([...kinds].some(kind => !orbitals.has(kind) && kind !== "scalar_ecp"))
    throw new Error("当前只支持 Gaussian 轨道基函数和标量 ECP。");
  const elements = new Map();
  for (const [key, element] of Object.entries(source.elements)) {
    const number = integer(Number(key), 118, "原子序数");
    if (!number || String(number) !== key || !element || typeof element !== "object") throw new Error(`无效元素：${key}。`);
    if (element.ecp_potentials?.length && !element.electron_shells?.length) continue; // standalone ECP entries cannot furnish orbitals
    const shells = [];
    for (const shell of list(element.electron_shells, `Z=${number} 轨道壳层`)) {
      if (!orbitals.has(shell?.function_type) || !kinds.has(shell.function_type)) throw new Error(`Z=${number} 含不支持的轨道壳层。`);
      const angular = list(shell.angular_momentum, "角动量").map(value => integer(value, 32, "角动量"));
      const exponents = list(shell.exponents, "指数").map(value => real(value, true, "Gaussian 指数"));
      const rows = list(shell.coefficients, "收缩行").map(row => {
        if (!Array.isArray(row) || row.length !== exponents.length) throw new Error("收缩行与原始指数的长度不同。");
        const coefficients = row.map(value => real(value, false, "收缩系数"));
        if (!coefficients.some(Boolean)) throw new Error("收缩行不能全为零。");
        return coefficients;
      });
      if (angular.length === 1) shells.push({angular: angular[0], functionType: shell.function_type, exponents, rows});
      else {
        if (angular.length !== rows.length || new Set(angular).size !== angular.length) throw new Error("无法无歧义地拆分组合壳层。");
        angular.forEach((value, index) => shells.push({angular: value, functionType: shell.function_type, exponents, rows: [rows[index]]}));
      }
    }
    const core = integer(element.ecp_electrons ?? 0, number - 1, "ECP 芯电子数");
    const potentials = element.ecp_potentials ?? [];
    if (!Array.isArray(potentials) || Boolean(core) !== Boolean(potentials.length)) throw new Error("ECP 芯电子数与势项必须成对出现。");
    const terms = [];
    for (const potential of potentials) {
      if (potential?.ecp_type !== "scalar_ecp" || !kinds.has("scalar_ecp") || potential.angular_momentum?.length !== 1)
        throw new Error("ECP 必须为单角动量的标量势。");
      const angular = integer(potential.angular_momentum[0], 32, "ECP 角动量");
      const exponents = list(potential.gaussian_exponents, "ECP 指数").map(value => real(value, true, "ECP 指数"));
      const powers = list(potential.r_exponents, "ECP 径向幂").map(value => integer(value, 32, "ECP 径向幂"));
      if (powers.length !== exponents.length) throw new Error("ECP 径向幂与指数的长度不同。");
      for (const row of list(potential.coefficients, "ECP 收缩行")) {
        if (!Array.isArray(row) || row.length !== exponents.length) throw new Error("ECP 系数与指数的长度不同。");
        row.forEach((value, index) => terms.push([angular, powers[index], exponents[index], real(value, false, "ECP 系数")]));
      }
    }
    elements.set(number, {core, shells, terms});
  }
  if (!elements.size) throw new Error("该文件没有轨道基组数据。");
  const representation = kinds.has("gto_spherical") ? kinds.has("gto_cartesian") ? null : "spherical" : "cartesian";
  const name = typeof source.name === "string" ? source.name.trim().replace(/\s+/g, " ") : "";
  return {name: name || fallbackName, version: source.version, representation, elements};
}

/** Resolve spherical vs Cartesian representation from an explicit override, a
 * uniform basis-file declaration, or the selected elements' actual shells.
 * Returns null if the selected elements themselves declare conflicting shell types. */
export function inferBasisRepresentation(basis, numbers = [], representationOverride = "") {
  if (representationOverride === "cartesian" || representationOverride === "spherical") {
    return representationOverride;
  }
  if (basis?.representation === "cartesian" || basis?.representation === "spherical") {
    return basis.representation;
  }
  const selected = [...new Set(numbers ?? [])];
  if (!selected.length || !(basis?.elements instanceof Map)) return null;
  let hasSph = false, hasCart = false;
  for (const number of selected) {
    const entry = basis.elements.get(number);
    if (!entry) continue;
    for (const shell of entry.shells) {
      if (shell.functionType === "gto_spherical") hasSph = true;
      else if (shell.functionType === "gto_cartesian") hasCart = true;
    }
  }
  if (hasSph && !hasCart) return "spherical";
  if (hasCart && !hasSph) return "cartesian";
  if (!hasSph && !hasCart) return "spherical";
  return null;
}

/** Serialize only the elements in this job, pruning exact-zero primitives from
 * general-contraction rows (mathematically identical, 10-80x faster for cc-pVXZ/aug-cc-pVXZ). */
export function packBasis(basis, numbers, representationOverride = "") {
  const selected = [...new Set(numbers)];
  const representation = inferBasisRepresentation(basis, selected, representationOverride);
  if (!['cartesian', 'spherical'].includes(representation)) throw new Error("该基组同时声明了球谐和笛卡尔函数，请显式选择表示。");
  const data = [Number(representation === "spherical"), selected.length];
  for (const number of selected) {
    const entry = basis.elements.get(number);
    if (!entry) throw new Error(`基组 ${basis.name} 未包含 Z=${number} 的轨道壳层。`);
    const prunedShells = [];
    for (const shell of entry.shells) {
      // Split general-contraction rows when any row has exact-zero coefficients so
      // uncontracted valence/polarization primitives are not evaluated against zeros.
      const hasZero = shell.rows.some(row => row.some(c => c === 0));
      if (!hasZero) {
        prunedShells.push(shell);
      } else {
        for (const row of shell.rows) {
          const exps = [];
          const coefs = [];
          for (let i = 0; i < row.length; ++i) {
            if (row[i] !== 0) {
              exps.push(shell.exponents[i]);
              coefs.push(row[i]);
            }
          }
          if (exps.length) prunedShells.push({angular: shell.angular, exponents: exps, rows: [coefs]});
        }
      }
    }
    data.push(number, entry.core, prunedShells.length, entry.terms.length);
    for (const shell of prunedShells) {
      data.push(shell.angular, shell.exponents.length, shell.rows.length);
      for (const exponent of shell.exponents) data.push(exponent);
      for (const row of shell.rows) for (const coefficient of row) data.push(coefficient);
    }
    for (const term of entry.terms) data.push(...term);
  }
  return {data: new Float64Array(data), representation};
}
