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
import {extraBases, isAuxiliaryBasis} from "./basis.mjs";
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

/** Pick the first available basis id (preserving original casing from catalog). */
function pickAvailableBasis(basisMap, candidates) {
  if (!basisMap.size) return candidates[0];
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
      basis = pickAvailableBasis(basisMap, ["def2-svp", "6-31g-d", "6-31g*", "6-31g"]);
      dfMode = isPureDftMethod(method) ? "ri-j" : "ri-jk";
      auxBasis = recommendedAuxiliaryBasis(method, basis, {maxAtomicNumber: maxZ});
      const fallbackLabel = `${formatMethodLabel(method)}/${formatBasisDisplay(basis)}`;
      if (maxZ > 18) {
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
    const hasDiffuseTz = basisMap.has("def2-tzvpd");
    if (isAnion && hasDiffuseTz) {
      basis = basisMap.get("def2-tzvpd");
      domainNote = en
        ? "Anionic system (charge < 0): automatically selected diffuse basis def2-TZVPD."
        : "阴离子体系（电荷 < 0）：已自动选用弥散基组 def2-TZVPD。";
    } else {
      basis = pickAvailableBasis(basisMap, ["def2-tzvp", "def2-tzvpp", "cc-pvtz", "def2-svp"]);
      if (isAnion) {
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
    basis = pickAvailableBasis(basisMap, ["def2-tzvpp", "def2-tzvp", "cc-pvtz", "def2-svp"]);
    dfMode = isPureDftMethod(method) ? "ri-j" : "ri-jk";
    auxBasis = recommendedAuxiliaryBasis(method, basis, {maxAtomicNumber: maxZ});
    if (isAnion) {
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
  };
}
