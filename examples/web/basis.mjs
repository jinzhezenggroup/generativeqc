export const extraBases = new Map([
  ["6-31g", "6-31G"], ["6-31g-d", "6-31G(d)"], ["6-31g-dp", "6-31G(d,p)"], ["cc-pvdz", "cc-pVDZ"],
  ["cc-pvtz", "cc-pVTZ"], ["aug-cc-pvdz", "aug-cc-pVDZ"], ["def2-tzvpp", "def2-TZVPP"],
]);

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
      if (angular.length === 1) shells.push({angular: angular[0], exponents, rows});
      else {
        if (angular.length !== rows.length || new Set(angular).size !== angular.length) throw new Error("无法无歧义地拆分组合壳层。");
        angular.forEach((value, index) => shells.push({angular: value, exponents, rows: [rows[index]]}));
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

/** Serialize only the elements in this job, preserving general contraction rows. */
export function packBasis(basis, numbers, representationOverride = "") {
  const representation = representationOverride || basis.representation;
  if (!['cartesian', 'spherical'].includes(representation)) throw new Error("该基组同时声明了球谐和笛卡尔函数，请显式选择表示。");
  const selected = [...new Set(numbers)];
  const data = [Number(representation === "spherical"), selected.length];
  for (const number of selected) {
    const entry = basis.elements.get(number);
    if (!entry) throw new Error(`基组 ${basis.name} 未包含 Z=${number} 的轨道壳层。`);
    data.push(number, entry.core, entry.shells.length, entry.terms.length);
    for (const shell of entry.shells) {
      data.push(shell.angular, shell.exponents.length, shell.rows.length);
      for (const exponent of shell.exponents) data.push(exponent);
      for (const row of shell.rows) for (const coefficient of row) data.push(coefficient);
    }
    for (const term of entry.terms) data.push(...term);
  }
  return {data: new Float64Array(data), representation};
}
