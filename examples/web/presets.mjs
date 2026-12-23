/** Transparent accuracy preset tiers (AI Fast / Low / Medium / High / XHigh + Custom)
 * with explicit chemical domain guards and browser resource advisories.
 *
 * Every preset resolves to real, runnable methods and basis sets in the active
 * catalog without hiding the underlying controls. When a preset's ideal method
 * falls outside the molecule's element or charge domain (e.g. r2SCAN-3c for
 * Z > 18, or anions needing diffuse functions), the resolver adapts cleanly
 * and emits a human-readable domainNote instead of failing silently.
 */

import {chooseMethod, formatMethodLabel, isPureDftMethod, recommendedAuxiliaryBasis} from "./methods.mjs";
import {
  BUILTIN_BASIS_MAX_Z,
  EXTENDED_BASIS_MAX_Z,
  extendedBuiltinBases,
  extraBases,
  isAuxiliaryBasis,
  validateBasisElementCoverage,
} from "./basis.mjs";
import {getMlipPreset, isMlipMethod, MLIP_PREOPT_PRIORITY} from "./mlip-loader.mjs";

export const ACCURACY_PRESET_ORDER = ["mlip", "low", "medium", "high", "xhigh", "custom"];

export const ACCURACY_PRESETS = Object.freeze({
  mlip: Object.freeze({
    id: "mlip",
    labelZh: "AI 快算",
    labelEn: "AI Fast",
    grid: 1,
    optForceTol: 3e-4,
    useXtbPreOpt: false,
    defaultMlipId: "dpa4-neo-omol25",
  }),
  low: Object.freeze({
    id: "low",
    labelZh: "极速",
    labelEn: "Low",
    grid: 1,
    optForceTol: 5e-4,
    useXtbPreOpt: false,
  }),
  medium: Object.freeze({
    id: "medium",
    labelZh: "标准",
    labelEn: "Medium",
    grid: 1,
    optForceTol: 3e-4,
    useXtbPreOpt: true,
  }),
  high: Object.freeze({
    id: "high",
    labelZh: "高精度",
    labelEn: "High",
    grid: 2,
    optForceTol: 1e-4,
    useXtbPreOpt: true,
  }),
  xhigh: Object.freeze({
    id: "xhigh",
    labelZh: "基准",
    labelEn: "XHigh",
    grid: 3,
    optForceTol: 5e-5,
    useXtbPreOpt: true,
  }),
  custom: Object.freeze({
    id: "custom",
    labelZh: "自定义",
    labelEn: "Custom",
  }),
});

/** Normalize a catalog argument (Map from groupMethods OR raw {methods, bases} payload). */
function extractCatalogMap(catalog) {
  if (catalog instanceof Map) return catalog;
  return new Map();
}

/** Collect all selectable orbital basis ids (builtin catalog + bundled BSE presets). */
function collectAvailableBases(bases = []) {
  const map = new Map();
  for (const name of bases) {
    if (!name || isAuxiliaryBasis(name)) continue;
    map.set(name.toLowerCase(), name);
  }
  for (const name of extraBases.keys()) {
    if (!map.has(name.toLowerCase())) map.set(name.toLowerCase(), name);
  }
  return map;
}

/** Pick the first runnable method group id from candidates for the active multiplicity. */
function pickRunnableMethod(catalogMap, multiplicity, candidates) {
  if (!catalogMap.size) return {id: candidates[0], entry: null, group: null};
  for (const id of candidates) {
    const group = catalogMap.get(id);
    const entry = chooseMethod(group, multiplicity);
    if (entry?.cpu) return {id, entry, group};
  }
  return {id: candidates[0], entry: null, group: catalogMap.get(candidates[0]) ?? null};
}

/** Bundled orbital bases whose JSON assets cover full H–Kr (Z=1..36). */
const EXTENDED_COVERAGE_BASES = new Set([
  ...extendedBuiltinBases.keys(),
  "def2-tzvpp",
]);

function basisMaxZ(basisName) {
  const norm = String(basisName ?? "").trim().toLowerCase();
  return EXTENDED_COVERAGE_BASES.has(norm) ? EXTENDED_BASIS_MAX_Z : BUILTIN_BASIS_MAX_Z;
}

/** Pick the first available basis id (preserving original casing from catalog) that covers
 * `maxZ`; falls back to the first available candidate if none cover `maxZ`. */
function pickAvailableBasis(basisMap, candidates, maxZ = 1) {
  if (!basisMap.size) {
    const covering = candidates.find(name => basisMaxZ(name) >= maxZ);
    return covering ?? candidates[0];
  }
  for (const name of candidates) {
    const match = basisMap.get(name.toLowerCase());
    if (match && basisMaxZ(match) >= maxZ) return match;
  }
  for (const name of candidates) {
    const match = basisMap.get(name.toLowerCase());
    if (match) return match;
  }
  return candidates[0];
}

function dispersionLabel(methodId, en) {
  const id = String(methodId ?? "").toLowerCase();
  if (isMlipMethod(id)) return en ? "Trained on ωB97M-V (VV10)" : "训练自 ωB97M-V（含 VV10）";
  if (id === "gfn2-xtb") return en ? "D4 (built-in)" : "D4（内置）";
  if (id === "gfn1-xtb") return en ? "D3(BJ) (built-in)" : "D3(BJ)（内置）";
  if (id === "r2scan-3c") return en ? "D4 + gCP (built-in)" : "D4 + gCP（内置）";
  if (id === "gqc-rxn-3c") return en ? "D4 + 1-SRB (built-in)" : "D4 + 1-SRB（内置）";
  if (id.includes("-d3(bj)")) return "D3(BJ)";
  if (id.includes("-d4")) return "D4";
  if (id === "wb97m-v" || id === "wb97x-v" || id === "b97m-v") return en ? "VV10 (nonlocal)" : "VV10（非局域）";
  return en ? "none" : "无";
}

function shortMlipDisplayName(modelId) {
  const preset = getMlipPreset(modelId);
  if (!preset) return formatMethodLabel(modelId);
  return preset.label.replace(/\s*\(OMol25\)$/i, "");
}

function formatBasisDisplay(basis) {
  if (!basis) return "";
  if (extraBases.has(basis)) return extraBases.get(basis);
  const pretty = {
    "def2-mtzvpp": "def2-mTZVPP",
    "def2-svp": "def2-SVP",
    "def2-svpd": "def2-SVPD",
    "def2-tzvp": "def2-TZVP",
    "def2-tzvpd": "def2-TZVPD",
    "def2-tzvpp": "def2-TZVPP",
    "cc-pvdz": "cc-pVDZ",
    "cc-pvtz": "cc-pVTZ",
    "aug-cc-pvdz": "aug-cc-pVDZ",
    "sto-3g": "STO-3G",
    "3-21g": "3-21G",
  };
  return pretty[basis.toLowerCase()] ?? basis;
}

/** Resolve a transparent accuracy preset for the current molecule, spin, task,
 * compute backend, cached MLIP availability, and loaded catalog.
 *
 * Returns {
 *   presetId, method, basis, dispersion, dfMode, auxBasis, grid, optForceTol,
 *   useXtbPreOpt, preOptEngine, preOptMethod, summaryText, domainNote, sizeWarning
 * }.
 */
export function resolveAccuracyPreset({
  presetId = "custom",
  numbers = [],
  charge = 0,
  multiplicity = 1,
  task = "singlepoint",
  computeBackend = "wasm",
  catalog = new Map(),
  bases = [],
  lang = "zh",
  cachedMlipId = null,
  preOptEngine = "auto",
} = {}) {
  const en = lang === "en";
  const normalizedId = ACCURACY_PRESET_ORDER.includes(presetId) ? presetId : "custom";
  if (normalizedId === "custom") {
    return {
      presetId: "custom",
      method: null,
      basis: null,
      dispersion: null,
      dfMode: null,
      auxBasis: null,
      grid: null,
      optForceTol: null,
      useXtbPreOpt: null,
      preOptEngine: null,
      preOptMethod: null,
      summaryText: "",
      domainNote: "",
      sizeWarning: "",
    };
  }

  const catalogMap = extractCatalogMap(catalog);
  const basisMap = collectAvailableBases(bases);
  const atomCount = Array.isArray(numbers) ? numbers.length : 0;
  const maxZ = atomCount > 0 ? Math.max(...numbers) : 1;
  const isAnion = Number.isFinite(charge) && charge < 0;
  const isWasm = computeBackend !== "remote";
  const tier = ACCURACY_PRESETS[normalizedId];
  const validCachedMlipId = isMlipMethod(cachedMlipId) ? String(cachedMlipId).toLowerCase() : null;
  const requestedPreOptEngine = ["auto", "xtb", "mlip"].includes(preOptEngine) ? preOptEngine : "auto";

  let method;
  let basis;
  let dfMode = "none";
  let auxBasis = null;
  let domainNote = "";
  let sizeWarning = "";
  const grid = tier.grid;
  const optForceTol = tier.optForceTol;
  const useXtbPreOpt = tier.useXtbPreOpt;

  if (normalizedId === "mlip") {
    const candidates = [
      tier.defaultMlipId,
      ...MLIP_PREOPT_PRIORITY.filter(id => id !== tier.defaultMlipId),
    ];
    const picked = pickRunnableMethod(catalogMap, multiplicity, candidates);
    method = picked.id;
    basis = "";
    dfMode = "none";
    auxBasis = null;

    const mlipPreset = getMlipPreset(method);
    const shortName = shortMlipDisplayName(method);
    const sizeMb = mlipPreset?.approxSizeMb ?? 5.8;
    const isCached = validCachedMlipId === method;
    const cacheTag = en
      ? (isCached ? `${sizeMb} MB cached` : `${sizeMb} MB on-demand cache`)
      : (isCached ? `${sizeMb} MB 已缓存` : `${sizeMb} MB 按需缓存`);
    const summaryText = en
      ? `${shortName} (OMol25 · ~ωB97M-V/def2-TZVPD · ${cacheTag}) · Opt tol ${optForceTol.toExponential(0)}`
      : `${shortName} (OMol25 · ~ωB97M-V/def2-TZVPD · ${cacheTag}) · 力阈值 ${optForceTol.toExponential(0)}`;

    domainNote = en
      ? `DPA4-OMol25 provides fast energy, forces, geometry optimization, and harmonic frequencies across H–Og (first run downloads ${sizeMb} MB from mirror and caches offline, CC-BY-NC-4.0). It does not output wavefunctions, orbitals, or ESP — switch to Medium (DFT) after optimizing to inspect orbitals or ESP.`
      : `DPA4-OMol25 支持 H–Og 全元素快速能量、解析力、结构优化与谐振频率（首次运行从镜像站按需下载 ${sizeMb} MB 并离线缓存，协议 CC-BY-NC-4.0）；不输出波函数、分子轨道或静电势——优化完结构后可切至「标准 (DFT)」查看轨道与 ESP。`;
    if (!isWasm) {
      domainNote += en
        ? " Note: DPA4-OMol25 runs locally in browser WASM rather than on the remote native server and will execute in browser WASM automatically."
        : " 提示：当前已连接远程原生服务器，但 DPA4-OMol25 在本地浏览器 WASM 中推理，提交时将自动回退至浏览器 WASM 执行。";
    }

    return {
      presetId: "mlip",
      method,
      basis,
      dispersion: dispersionLabel(method, en),
      dfMode,
      auxBasis,
      grid,
      optForceTol,
      useXtbPreOpt: false,
      preOptEngine: "none",
      preOptMethod: null,
      summaryText,
      domainNote,
      sizeWarning,
    };
  }

  if (normalizedId === "low") {
    const picked = pickRunnableMethod(catalogMap, multiplicity, ["gfn2-xtb", "gfn1-xtb"]);
    method = picked.id;
    basis = "";
    dfMode = "none";
    auxBasis = null;
  } else if (normalizedId === "medium") {
    const r2scan3cGroup = catalogMap.get("r2scan-3c");
    const r2scan3cRunnable = !catalogMap.size || Boolean(chooseMethod(r2scan3cGroup, multiplicity)?.cpu);
    if (maxZ <= 18 && r2scan3cRunnable) {
      method = "r2scan-3c";
      basis = "def2-mtzvpp";
      dfMode = "ri-j";
      auxBasis = recommendedAuxiliaryBasis("r2scan-3c", basis, {maxAtomicNumber: maxZ});
    } else {
      const picked = pickRunnableMethod(catalogMap, multiplicity, [
        "pbe-d3(bj)",
        "pbe-d4(bj-eeq-atm)",
        "pbe-d4",
        "pbe",
      ]);
      method = picked.id;
      basis = pickAvailableBasis(basisMap, ["def2-svp", "def2-tzvp", "def2-tzvpp", "sto-3g", "6-31g-d", "6-31g*", "6-31g"], maxZ);
      dfMode = isPureDftMethod(method) ? "ri-j" : "ri-jk";
      auxBasis = recommendedAuxiliaryBasis(method, basis, {maxAtomicNumber: maxZ});
      const fallbackLabel = `${formatMethodLabel(method)}/${formatBasisDisplay(basis)}`;
      if (maxZ > basisMaxZ(basis)) {
        // Selected basis does not cover all elements (e.g. Z > 36); do not report a successful switch.
        domainNote = "";
      } else if (maxZ > 18) {
        domainNote = en
          ? `System contains Z > 18 elements (r²SCAN-3c covers H–Ar only); automatically switched to ${fallbackLabel} + RI-J.`
          : `体系含 Z > 18 元素（r²SCAN-3c 仅支持 H–Ar），已自动切换为 ${fallbackLabel} + RI-J。`;
      } else {
        domainNote = en
          ? `r²SCAN-3c is unavailable for this spin; automatically switched to ${fallbackLabel} + RI-J.`
          : `当前自旋不支持 r²SCAN-3c，已自动切换为 ${fallbackLabel} + RI-J。`;
      }
    }
  } else if (normalizedId === "high") {
    const picked = pickRunnableMethod(catalogMap, multiplicity, [
      "b3lyp-d3(bj)",
      "b3lyp-d4(bj-eeq-atm)",
      "b3lyp",
      "pbe0",
    ]);
    method = picked.id;
    const hasDiffuseTz = basisMap.has("def2-tzvpd") && maxZ <= basisMaxZ("def2-tzvpd");
    if (isAnion && hasDiffuseTz) {
      basis = basisMap.get("def2-tzvpd");
      domainNote = en
        ? "Anionic system (charge < 0): automatically selected diffuse basis def2-TZVPD."
        : "阴离子体系（电荷 < 0）：已自动选用弥散基组 def2-TZVPD。";
    } else {
      basis = pickAvailableBasis(basisMap, ["def2-tzvp", "def2-tzvpp", "def2-svp", "cc-pvtz", "sto-3g"], maxZ);
      if (isAnion && maxZ <= basisMaxZ(basis)) {
        domainNote = en
          ? "Anionic system (charge < 0): consider a diffuse basis such as def2-TZVPD, def2-SVPD, or aug-cc-pVDZ."
          : "阴离子体系（电荷 < 0）：建议选用含弥散函数的基组（如 def2-TZVPD / def2-SVPD / aug-cc-pVDZ）。";
      }
    }
    dfMode = isPureDftMethod(method) ? "ri-j" : "ri-jk";
    auxBasis = recommendedAuxiliaryBasis(method, basis, {maxAtomicNumber: maxZ});
    if (isWasm && atomCount > 25) {
      sizeWarning = en
        ? `Large system (${atomCount} atoms) on browser WASM at High tier may take several minutes; consider Medium or Local Native Server.`
        : `较大体系（${atomCount} 原子）在纯浏览器 WASM 下运行高精度档位可能需要数分钟，建议改用「标准」档位或本地原生服务器。`;
    }
  } else {
    // xhigh
    const picked = pickRunnableMethod(catalogMap, multiplicity, [
      "wb97m-v",
      "wb97x-v",
      "pbe0-d3(bj)",
      "pbe0",
      "b3lyp-d3(bj)",
    ]);
    method = picked.id;
    basis = pickAvailableBasis(basisMap, ["def2-tzvpp", "def2-tzvp", "def2-svp", "cc-pvtz", "sto-3g"], maxZ);
    dfMode = isPureDftMethod(method) ? "ri-j" : "ri-jk";
    auxBasis = recommendedAuxiliaryBasis(method, basis, {maxAtomicNumber: maxZ});
    if (isAnion && maxZ <= basisMaxZ(basis)) {
      domainNote = en
        ? "Anionic system (charge < 0): consider adding diffuse functions (def2-TZVPD / aug-cc-pVDZ) for electron affinity or loosely bound electrons."
        : "阴离子体系（电荷 < 0）：计算电子亲和能或松散电子时建议选用弥散基组（def2-TZVPD / aug-cc-pVDZ）。";
    }
    if (isWasm && atomCount > 25) {
      sizeWarning = en
        ? `Large system (${atomCount} atoms) on browser WASM at XHigh tier (ωB97M-V/def2-TZVPP) may be very slow; consider Medium or Local Native Server.`
        : `较大体系（${atomCount} 原子）在纯浏览器 WASM 下运行基准档位（ωB97M-V/def2-TZVPP）可能非常耗时，建议改用「标准」档位或本地原生服务器。`;
    }
  }

  // Uniform element-coverage check across Medium, High, and XHigh: if the selected basis
  // does not cover every element in the molecule (e.g. Z > 36), surface a clear message
  // naming the uncovered element instead of claiming a successful switch.
  let coverageError = null;
  if (basis && maxZ > basisMaxZ(basis)) {
    coverageError = validateBasisElementCoverage({
      methodId: method,
      basisId: basis,
      basisLabel: formatBasisDisplay(basis),
      numbers,
      lang,
    });
    if (coverageError) {
      domainNote = coverageError;
    }
  }

  // Use cached DPA4-OMol25 for DFT pre-optimization only when already cached locally
  // and not disabled by preOptEngine === "xtb" (zero unexpected network downloads).
  const useCachedMlipPreOpt = Boolean(
    useXtbPreOpt &&
    isWasm &&
    validCachedMlipId &&
    requestedPreOptEngine !== "xtb",
  );
  const resolvedPreOptEngine = !useXtbPreOpt ? "none" : (useCachedMlipPreOpt ? "mlip" : "xtb");
  const preOptMethod = !useXtbPreOpt ? null : (useCachedMlipPreOpt ? validCachedMlipId : "gfn2-xtb");

  const dispersion = dispersionLabel(method, en);
  const parts = [formatMethodLabel(method)];
  parts.push(basis ? formatBasisDisplay(basis) : (en ? "Built-in basis" : "内置基组"));
  if (dfMode !== "none" && auxBasis) {
    parts.push(`${dfMode.toUpperCase()} (${auxBasis})`);
  }
  if (normalizedId !== "low") {
    parts.push(en ? `Grid ${grid}` : `网格 ${grid}`);
  }
  parts.push(en ? `Opt tol ${optForceTol.toExponential(0)}` : `力阈值 ${optForceTol.toExponential(0)}`);
  if (useXtbPreOpt && (task === "optimize" || task === "all" || task === "singlepoint")) {
    if (useCachedMlipPreOpt) {
      const mlipName = shortMlipDisplayName(validCachedMlipId);
      parts.push(en ? `${mlipName} (cached) pre-opt` : `${mlipName}（已缓存）预优化`);
    } else {
      parts.push(en ? "GFN2-xTB pre-opt" : "GFN2-xTB 预优化");
    }
  }

  return {
    presetId: normalizedId,
    method,
    basis,
    dispersion,
    dfMode,
    auxBasis,
    grid,
    optForceTol,
    useXtbPreOpt,
    preOptEngine: resolvedPreOptEngine,
    preOptMethod,
    summaryText: parts.join(" · "),
    domainNote,
    sizeWarning,
    ...(coverageError ? {coverageError} : {}),
  };
}

const MINIMAL_BASIS_NAMES = new Set(["sto-3g", "sto-6g", "3-21g", "mini", "minix"]);

/**
 * Return true when `basisName` is a minimal or small teaching basis set
 * (STO-3G, STO-6G, 3-21G, MINI, MINIX) rather than a polarized production basis.
 */
export function isMinimalBasis(basisName) {
  if (typeof basisName !== "string") return false;
  const norm = basisName.trim().toLowerCase();
  if (!norm) return false;
  return MINIMAL_BASIS_NAMES.has(norm) || /^sto-[2-6]g\*?$/.test(norm);
}

const NON_DFT_METHOD_IDS = new Set([
  "hf", "rhf", "uhf",
  "mp2", "rmp2", "ump2", "df-mp2", "df-rmp2", "df-ump2",
  "ccsd", "rccsd", "uccsd", "df-ccsd", "df-rccsd", "df-uccsd",
  "ccsd(t)", "rccsd(t)", "uccsd(t)", "df-ccsd(t)", "df-rccsd(t)", "df-uccsd(t)",
  "gfn1-xtb", "gfn2-xtb", "xtb",
]);

function isDftMethodId(methodId) {
  if (typeof methodId !== "string") return false;
  const norm = methodId.trim().toLowerCase();
  if (!norm) return false;
  if (isMlipMethod(norm) || norm.startsWith("dpa4-")) return false;
  if (norm.startsWith("libxc:") || norm.startsWith("libxc-uks:")) return true;
  const base = norm.replace(/-(rks|uks)$/, "");
  if (NON_DFT_METHOD_IDS.has(norm) || NON_DFT_METHOD_IDS.has(base)) return false;
  if (base.endsWith("-xtb")) return false;
  return true;
}

/**
 * Recommend a DFT quadrature grid level for harmonic frequency/vibration calculations.
 * DFT Hessians require Grid >= 4 to suppress integration-grid noise on low/soft modes;
 * non-DFT methods (xTB, MLIP, HF, MP2, CCSD) keep `currentGrid` unchanged.
 */
export function recommendedVibrationGrid(methodId, currentGrid) {
  if (!isDftMethodId(methodId)) return currentGrid;
  return Math.max(Number(currentGrid) || 1, 4);
}

function estimateBasisFunctionsPerAtom(basisName, methodNorm) {
  const b = String(basisName ?? "").trim().toLowerCase();
  if (methodNorm.startsWith("r2scan-3c")) return 12.0; // Fixed def2-mTZVPP (~385 bf / 33 atoms).
  if (!b) return 10.0;
  if (isMinimalBasis(b)) return b === "3-21g" ? 5.8 : 3.2;
  if (b === "6-31g") return 6.0;
  if (b.startsWith("6-31g") || b === "def2-svp" || b === "cc-pvdz") return 10.0;
  if (b === "def2-svpd" || b === "aug-cc-pvdz" || b.startsWith("6-31+g") || b.startsWith("6-31++g")) return 14.5;
  if (b === "def2-mtzvpp") return 12.0;
  if (b === "def2-tzvp" || b === "cc-pvtz" || b.startsWith("6-311g")) return 19.0;
  if (b === "def2-tzvpd" || b === "def2-tzvpp" || b === "aug-cc-pvtz" || b.startsWith("6-311+")) return 25.0;
  if (b.includes("qz") || b.includes("5z")) return 38.0;
  return 12.0;
}

function roundHumanNumber(value) {
  if (value < 1) return Math.max(0.1, Math.round(value * 10) / 10);
  if (value < 10) return Math.round(value * 2) / 2;
  if (value < 100) return Math.round(value / 5) * 5;
  return Math.round(value / 10) * 10;
}

function formatDurationRange(estimatedSeconds) {
  if (estimatedSeconds < 0.7) {
    return {rangeTextEn: "< 1 s", rangeTextZh: "< 1 秒"};
  }
  const loRaw = Math.max(0.2, estimatedSeconds * 0.55);
  const hiRaw = Math.max(loRaw * 1.6, estimatedSeconds * 1.75);
  if (hiRaw < 90) {
    const lo = roundHumanNumber(loRaw);
    const hi = Math.max(lo + (lo < 2 ? 0.5 : 1), roundHumanNumber(hiRaw));
    const loStr = Number.isInteger(lo) ? String(lo) : lo.toFixed(1);
    const hiStr = Number.isInteger(hi) ? String(hi) : hi.toFixed(1);
    return {rangeTextEn: `~${loStr}–${hiStr} s`, rangeTextZh: `约 ${loStr}–${hiStr} 秒`};
  }
  if (hiRaw < 5400) {
    const loMin = Math.max(1, Math.round(loRaw / 60));
    const hiMin = Math.max(loMin + 1, Math.round(hiRaw / 60));
    return {rangeTextEn: `~${loMin}–${hiMin} min`, rangeTextZh: `约 ${loMin}–${hiMin} 分钟`};
  }
  const loHr = Math.max(1, Math.round((loRaw / 3600) * 10) / 10);
  const hiHr = Math.max(loHr + 0.5, Math.round((hiRaw / 3600) * 10) / 10);
  const loStr = Number.isInteger(loHr) ? String(loHr) : loHr.toFixed(1);
  const hiStr = Number.isInteger(hiHr) ? String(hiHr) : hiHr.toFixed(1);
  return {rangeTextEn: `~${loStr}–${hiStr} h`, rangeTextZh: `约 ${loStr}–${hiStr} 小时`};
}

/**
 * Rough order-of-magnitude wall-time and memory heuristic for browser WASM / WebGPU jobs.
 *
 * Calibrated against measured WASM-MT and WebGPU benchmarks for xTB, DPA4 MLIP, pure DFT
 * (RI-J), hybrid DFT (RI-JK), HF, MP2, and CCSD(T). Always returns `isRough: true` so callers
 * can display an honest range rather than a false-precision ETA.
 */
export function estimateCalculationCost({
  atomCount = 3,
  basisName = "def2-svp",
  methodId = "r2scan-3c",
  grid = 1,
  optimize = false,
  withForces = false,
  withVibrations = false,
  tsMode = false,
  threads = 1,
  webgpu = false,
} = {}) {
  const nAtoms = Math.max(1, Math.round(Number(atomCount) || 1));
  const methodNorm = String(methodId ?? "").trim().toLowerCase();
  const baseMethod = methodNorm.replace(/-(rks|uks)$/, "");
  const effGrid = Math.max(1, Math.min(6, Number(grid) || 1));
  const effThreads = Math.max(1, Math.min(32, Number(threads) || 1));
  const threadScale = 1 / Math.pow(effThreads, 0.72);
  const useGpu = Boolean(webgpu);

  let spSeconds = 0.2;
  let estimatedMemoryMb = 48;
  let forceOverhead = 1.35;

  if (isMlipMethod(methodNorm) || methodNorm.startsWith("dpa4-")) {
    // DPA4-OMol25: O(N) message passing; fast on WASM-MT and ~25-45x faster on WebGPU.
    const cpuSec = (0.025 + 0.009 * Math.pow(nAtoms, 1.25)) * Math.pow(effThreads, -0.55);
    spSeconds = useGpu ? Math.max(0.015, cpuSec * 0.08) : cpuSec;
    estimatedMemoryMb = Math.round(64 + 2.2 * nAtoms);
    forceOverhead = 1.05; // E+F evaluated in one pass.
  } else if (baseMethod === "gfn2-xtb" || baseMethod === "gfn1-xtb" || baseMethod.endsWith("-xtb")) {
    // Tight-binding xTB: tiny minimal basis (~4 bf/atom), O(N^3) diagonalization.
    spSeconds = (0.015 + 1.4e-5 * Math.pow(nAtoms, 3)) * Math.pow(effThreads, -0.5);
    estimatedMemoryMb = Math.round(32 + 0.06 * nAtoms * nAtoms);
    forceOverhead = 1.15;
  } else {
    const nao = Math.max(2, nAtoms * estimateBasisFunctionsPerAtom(basisName, methodNorm));
    const gridScale = 1 + 0.35 * (effGrid - 1);
    const isCcsdT = baseMethod.includes("ccsd(t)");
    const isCcsd = !isCcsdT && baseMethod.includes("ccsd");
    const isMp2 = baseMethod.includes("mp2");
    const isHf = baseMethod === "hf" || baseMethod === "rhf" || baseMethod === "uhf";
    const isPureDft = !isHf && !isMp2 && !isCcsd && !isCcsdT && isPureDftMethod(baseMethod);

    if (isCcsdT) {
      spSeconds = (0.2 + 2.5e-8 * Math.pow(nao, 5.2)) * threadScale;
      estimatedMemoryMb = Math.round(96 + 0.002 * Math.pow(nao, 3));
      forceOverhead = 2.0;
    } else if (isCcsd) {
      spSeconds = (0.15 + 6.0e-8 * Math.pow(nao, 4.7)) * threadScale;
      estimatedMemoryMb = Math.round(80 + 0.0015 * Math.pow(nao, 3));
      forceOverhead = 1.8;
    } else if (isMp2) {
      spSeconds = (0.1 + 1.2e-7 * Math.pow(nao, 4.2)) * threadScale;
      estimatedMemoryMb = Math.round(64 + 0.0008 * Math.pow(nao, 3));
      forceOverhead = 1.5;
    } else if (isPureDft) {
      // Pure DFT with RI-J (e.g. r2SCAN-3c, PBE-D3): calibrated to Ibuprofen (385 bf) ~170s 12T CPU / ~19s WebGPU.
      const gpuFactor = useGpu ? (nao >= 250 ? 0.12 : (nao >= 100 ? 0.28 : 0.65)) : 1.0;
      spSeconds = (0.08 + 1.6e-5 * Math.pow(nao, 3.0) * gridScale) * threadScale * gpuFactor;
      estimatedMemoryMb = Math.round(64 + 0.0012 * nao * nao + 0.45 * nao * effGrid);
      forceOverhead = 1.35;
    } else if (isHf) {
      spSeconds = (0.06 + 1.8e-5 * Math.pow(nao, 3.2)) * threadScale;
      estimatedMemoryMb = Math.round(64 + 0.0018 * nao * nao);
      forceOverhead = 1.3;
    } else {
      // Hybrid DFT (B3LYP, PBE0, wB97M-V): RI-JK exchange + XC grid.
      const gpuFactor = useGpu && nao >= 100 ? 0.55 : 1.0;
      spSeconds = (0.1 + 3.8e-5 * Math.pow(nao, 3.2) * (0.65 + 0.35 * gridScale)) * threadScale * gpuFactor;
      estimatedMemoryMb = Math.round(80 + 0.0022 * nao * nao + 0.45 * nao * effGrid);
      forceOverhead = 1.4;
    }
  }

  let totalSeconds = spSeconds;
  if (withForces && !optimize && !tsMode && !withVibrations) {
    totalSeconds *= forceOverhead;
  }
  if (optimize || tsMode) {
    const optSteps = Math.min(28, Math.max(5, Math.round(4 + 0.45 * nAtoms)));
    const tsMultiplier = tsMode ? 1.6 : 1.0;
    totalSeconds = spSeconds * forceOverhead * optSteps * tsMultiplier;
  }
  if (withVibrations) {
    // Central finite-difference Hessian with point-group/symmetry reduction typically runs ~3*N..6*N force evals.
    const vibEvals = Math.max(6, Math.round(3.5 * nAtoms));
    const vibSp = isDftMethodId(methodNorm) && effGrid < 4
      ? spSeconds * ((1 + 0.35 * 3) / (1 + 0.35 * (effGrid - 1)))
      : spSeconds;
    totalSeconds += vibSp * forceOverhead * vibEvals;
  }

  const estimatedSeconds = Math.max(0.05, Number(totalSeconds.toFixed(2)));
  const {rangeTextEn, rangeTextZh} = formatDurationRange(estimatedSeconds);

  return {
    estimatedSeconds,
    rangeTextEn,
    rangeTextZh,
    estimatedMemoryMb: Math.max(32, estimatedMemoryMb),
    isRough: true,
  };
}
