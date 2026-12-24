import {getMlipPreset, isMlipMethod} from "./mlip-loader.mjs";

export {isMlipMethod};

const nativeSpins = {
  rhf: ["hf", "restricted"], uhf: ["hf", "unrestricted"],
  mp2: ["mp2", "restricted"], ump2: ["mp2", "unrestricted"],
  rccsd: ["ccsd", "restricted"], uccsd: ["ccsd", "unrestricted"],
  "rccsd(t)": ["ccsd(t)", "restricted"], "uccsd(t)": ["ccsd(t)", "unrestricted"],
  "df-rccsd(t)": ["df-ccsd(t)", "restricted"],
};

const labels = {
  hf: "Hartree–Fock",
  mp2: "MP2",
  ccsd: "CCSD",
  "ccsd(t)": "CCSD(T)",
  "df-ccsd(t)": "DF-CCSD(T)",
  casscf: "CASSCF",
  "gfn2-xtb": "GFN2-xTB",
  "gfn1-xtb": "GFN1-xTB",
  "wb97m-v": "ωB97M-V",
  "r2scan-3c": "r²SCAN-3c",
  "gqc-rxn-3c": "GQC-Rxn-3c",
};

const builtinBasisMethods = new Set(["gfn2-xtb", "gfn1-xtb"]);

// Original methods developed with GenerativeQC (displayed in a dedicated top group).
const originalOrder = ["gqc-rxn-3c", "harp"];
const originalRank = new Map(originalOrder.map((id, index) => [id, index]));

// Curated display order for the Featured optgroup (DFT -> HF -> correlated -> xTB).
const featuredOrder = [
  "pbe", "pbe-d4(bj-eeq-atm)", "b3lyp", "pbe0", "r2scan", "wb97m-v", "r2scan-3c",
  "hf", "mp2", "ccsd", "ccsd(t)", "df-ccsd(t)", "casscf", "gfn2-xtb", "gfn1-xtb",
];
const featuredRank = new Map(featuredOrder.map((id, index) => [id, index]));

const singleComponentLibxcPattern = /^(?:lda|gga|mgga)_(?:x|c)_/i;

/** Format a canonical method id with consistent scientific typography. */
export function formatMethodLabel(id) {
  const mlip = getMlipPreset(id);
  if (mlip) return mlip.label;
  if (labels[id]) return labels[id];
  return id.toUpperCase()
    .replace(/^GQC-RXN-3C\b/, "GQC-Rxn-3c")
    .replace(/^WB97/, "ωB97")
    .replace(/^R2SCAN/, "r²SCAN")
    .replace(/-3C\b/, "-3c")
    .replace(/-XTB\b/, "-xTB");
}

/** Format a native spin-specific selector (e.g. wb97m-v-rks) for detail text. */
export function formatReferenceName(name) {
  if (!name) return "";
  const mlip = getMlipPreset(name);
  if (mlip) return mlip.label;
  return name.toUpperCase()
    .replace(/(^|:)GQC-RXN-3C(?=-|$)/, "$1GQC-Rxn-3c")
    .replace(/(^|:)WB97/, "$1ωB97")
    .replace(/(^|:)R2SCAN/, "$1r²SCAN")
    .replace(/-3C(?=-|$)/, "-3c")
    .replace(/-XTB$/, "-xTB");
}

/** Whether a method uses an internal minimal basis (or MLIP) rather than a user-selected Gaussian basis. */
export function isBuiltinBasisMethod(methodOrGroup) {
  const id = typeof methodOrGroup === "string" ? methodOrGroup : methodOrGroup?.id;
  return Boolean(id && (builtinBasisMethods.has(id.toLowerCase()) || isMlipMethod(id)));
}

/** Categorize methods so popular choices stay ordered at the top, complete DFT/LibXC
 * functionals follow, and raw single-component (X-only / C-only) LibXC entries are
 * separated clearly at the bottom while remaining searchable. */
export function methodCategory(group, entry) {
  // Original GenerativeQC methods (e.g. GQC-Rxn-3c, HARP) take precedence over
  // generic MLIP / DFT / featured buckets so they stay grouped at the top.
  if (originalRank.has(group.id)) return "original";
  if (isMlipMethod(group) || entry?.mlip) return "mlip";
  if (featuredRank.has(group.id)) return "featured";
  if (!group.dft) return "wavefunction";
  if (entry?.name.startsWith("libxc")) {
    return singleComponentLibxcPattern.test(group.id) ? "libxcComponent" : "libxc";
  }
  return "dft";
}

function normalizeSearchText(text) {
  return String(text ?? "")
    .toLowerCase()
    .replace(/ω/g, "w")
    .replace(/²/g, "2")
    .replace(/[–—]/g, "-");
}

/** Case- and whitespace-tokenized match against method id, display label, or native selector. */
export function matchesMethodFilter(group, entry, query) {
  const tokens = normalizeSearchText(query).trim().split(/\s+/).filter(Boolean);
  if (!tokens.length) return true;
  const haystack = `${normalizeSearchText(group.id)} ${normalizeSearchText(group.label)} ${normalizeSearchText(entry?.name)}`;
  return tokens.every(token => haystack.includes(token));
}

/** Whether optional SCF density fitting (RI/DF) can be toggled by the user.
 * Basis-bound DFT composites (such as r²SCAN-3c and GQC-Rxn-3c) bind their
 * defining orbital basis while supporting native CPU RI-J/RI-JK fitting. */
export function supportsScfDf(group, entry) {
  if (!group || !entry?.cpu || entry.auxiliary) return false;
  if (isBuiltinBasisMethod(group)) return false;
  if (entry.basis && !group.dft) return false;
  return group.dft || group.id === "hf" || group.id === "casscf" ||
         entry.name === "uccsd" || entry.name === "uccsd(t)";
}

const minimalBases = new Set(["", "sto-3g", "3-21g"]);
const wavefunctionMethodIds = new Set([
  "hf", "rhf", "uhf", "mp2", "ump2", "ccsd", "rccsd", "uccsd",
  "ccsd(t)", "rccsd(t)", "uccsd(t)", "df-ccsd(t)", "df-rccsd(t)", "casscf",
  "gfn1-xtb", "gfn2-xtb",
]);
const hybridDftPattern = /^(?:hyb_|gqc-rxn-3c|b3|b1|b97-[123k]|bhandh|cam-|lc-|wb97|hse|pbe0|pbeh|scan0|r2scan0|r2scan50|tpss0|tpssh|o3lyp|x3lyp|pw6b95|mpw1|mpwb1|sogga11-x|b2plyp|b2gpplyp|b2gp-plyp|dsd|revdsd|xyg)/i;
const minnesotaHybridPattern = /^(?:m05|m06|m08|m11|mn12|mn15)(?!-?l(?:\b|[-_]))/i;

/** Whether a DFT method is a pure semilocal functional (Coulomb-only J-fitting)
 * rather than HF or a hybrid/range-separated functional requiring K-fitting. */
export function isPureDftMethod(methodOrGroup) {
  if (methodOrGroup && typeof methodOrGroup === "object" && methodOrGroup.dft === false) {
    return false;
  }
  const raw = typeof methodOrGroup === "string" ? methodOrGroup : methodOrGroup?.id;
  if (!raw) return false;
  const id = raw
    .trim()
    .toLowerCase()
    .replace(/^(?:libxc(?:-uks)?):/, "")
    .replace(/-(?:rks|uks)$/, "");
  if (!id || wavefunctionMethodIds.has(id)) return false;
  if (hybridDftPattern.test(id) || minnesotaHybridPattern.test(id)) return false;
  return true;
}

/** Whether SCF density fitting (RI/DF) should be enabled by default for a
 * method/basis pair. Minimal bases (STO-3G, 3-21G) stay on exact Direct ERI
 * where 4-center integrals are already negligible; polarized/split-valence
 * bases default to RI/DF for much faster interactive SCF. */
export function shouldDefaultScfDf(group, entry, basis) {
  if (!supportsScfDf(group, entry)) return false;
  const normalized = String(basis ?? "").trim().toLowerCase();
  return !minimalBases.has(normalized);
}

/** Select the best bundled auxiliary basis for SCF RI/DF or DF-CCSD(T).
 * For H–Kr molecules (Z <= 36, including all 1st-row transition metals Sc–Zn),
 * Weigend's lightweight def2-universal-jfit (pure DFT) and def2-universal-jkfit
 * (hybrid DFT/HF) give ~10–100 uEh fidelity to exact 4-center ERI.
 * Heavier custom BSE jobs (Z > 36) fall back to Z=1..86 -rifit sets, and
 * DF-CCSD(T) always selects a correlation-fitting -rifit set. */
export function recommendedAuxiliaryBasis(methodOrGroup, basis, options = {}) {
  const {correlation = false, maxAtomicNumber = 18} = options;
  const normalized = String(basis ?? "").trim().toLowerCase();
  const maxZ = Number.isFinite(maxAtomicNumber) && maxAtomicNumber > 0 ? maxAtomicNumber : 18;
  const isCcBasis = /^(?:aug-)?cc-pv[dtq]z/i.test(normalized);
  const isDef2Tz = /^def2-tzv/i.test(normalized);
  if (correlation) {
    if (isCcBasis && maxZ <= 36) return "cc-pvdz-rifit";
    if (isDef2Tz) return "def2-tzvp-rifit";
    return "def2-svp-rifit";
  }
  if (maxZ <= 36) {
    return isPureDftMethod(methodOrGroup) ? "def2-universal-jfit" : "def2-universal-jkfit";
  }
  if (isDef2Tz) return "def2-tzvp-rifit";
  return "def2-svp-rifit";
}

/** Group the compiled selectors by physical method without inventing missing spin variants. */
export function groupMethods(entries) {
  const groups = new Map();
  for (const entry of entries) {
    const ks = entry.dft && /-(rks|uks)$/.exec(entry.name);
    const libxc = entry.dft && /^(libxc|libxc-uks):(.+)$/.exec(entry.name);
    const [id, spin] = ks ? [entry.name.slice(0, -4), ks[1] === "rks" ? "restricted" : "unrestricted"]
      : libxc ? [libxc[2], libxc[1] === "libxc" ? "restricted" : "unrestricted"]
        : nativeSpins[entry.name] ?? [entry.name, "any"];
    if (!groups.has(id)) groups.set(id, {id, label: formatMethodLabel(id), dft: entry.dft});
    // Prefer a runnable CPU entry over an unavailable one; break ties toward plain selectors.
    const group = groups.get(id);
    const current = group[spin];
    if (!current || (entry.cpu && !current.cpu) || (entry.cpu === current.cpu && !libxc)) {
      group[spin] = entry;
    }
  }
  return groups;
}

/** Organize catalog groups for the active spin multiplicity, reference mode, and filter query. */
export function organizeMethods(catalog, multiplicity, query = "", lang = "zh", spinMode = "auto") {
  const buckets = {
    original: [],
    featured: [],
    mlip: [],
    wavefunction: [],
    dft: [],
    libxc: [],
    libxcComponent: [],
  };
  const unavailable = new Map();
  let totalRunnable = 0;
  let matchCount = 0;
  for (const group of catalog.values()) {
    const entry = chooseMethod(group, multiplicity, spinMode);
    if (entry?.cpu) {
      totalRunnable += 1;
      if (matchesMethodFilter(group, entry, query)) {
        matchCount += 1;
        buckets[methodCategory(group, entry)].push({group, entry});
      }
    } else {
      const reason = unavailableReason(entry, lang);
      if (!unavailable.has(reason)) unavailable.set(reason, []);
      unavailable.get(reason).push(group.label);
    }
  }
  buckets.original.sort((left, right) => originalRank.get(left.group.id) - originalRank.get(right.group.id));
  buckets.featured.sort((left, right) => featuredRank.get(left.group.id) - featuredRank.get(right.group.id));
  const byLabel = (left, right) => left.group.label.localeCompare(right.group.label, "en", {
    numeric: true,
    sensitivity: "base",
  });
  for (const key of ["wavefunction", "dft", "libxc", "libxcComponent"]) {
    buckets[key].sort(byLabel);
  }
  return {buckets, matchCount, totalRunnable, unavailable};
}

/** Resolve spin-specific selector: auto uses restricted for singlets and unrestricted for
 * higher multiplicities; "unrestricted" forces UHF/UKS even for singlets (broken symmetry);
 * "restricted_open" selects ROHF/ROKS for open-shell mean-field HF/DFT methods. */
export function chooseMethod(group, multiplicity, spinMode = "auto") {
  if (!group || !Number.isInteger(multiplicity) || multiplicity < 1) return undefined;
  if (spinMode === "unrestricted") {
    return group.unrestricted ?? group.any ?? (multiplicity === 1 ? group.restricted : undefined);
  }
  if (spinMode === "restricted_open" && multiplicity > 1) {
    if (group.dft || group.id === "hf") return group.unrestricted;
    return undefined;
  }
  return group.any ?? group[multiplicity === 1 ? "restricted" : "unrestricted"];
}

const reactionCommonOrder = [
  "gfn2-xtb", "gfn1-xtb", "r2scan-3c",
  "pbe", "pbe-d3(bj)", "pbe-d4", "pbe-d4(bj-eeq-atm)",
  "b3lyp", "b3lyp-d3(bj)", "pbe0", "wb97m-v",
  "hf", "mp2", "ccsd", "ccsd(t)", "df-ccsd(t)",
];
const reactionCommonRank = new Map(reactionCommonOrder.map((id, idx) => [id, idx]));

/**
 * Build grouped, deduplicated reaction-path (CI-NEB / IRC) method choices containing
 * every force-capable CPU/WASM method in ``catalog`` for the requested ``multiplicity``.
 *
 * Keeps fast recommended reaction methods (HARP, GFN2-xTB, GFN1-xTB) and the active
 * workbench method at the top, followed by all remaining force-capable Original, MLIP,
 * Common, and Research methods so both the UI dropdown and AI Copilot ``run_reaction_path``
 * can target any force-capable method directly without pre-switching the main selector.
 */
export function buildReactionMethodChoices(
  catalog,
  multiplicity,
  {
    activeMethodId = "",
    preferredMethodId = "",
    previousMethodId = "",
    formatActiveLabel = null,
    lang = "zh",
  } = {},
) {
  const spin = Math.max(1, Number.isInteger(multiplicity) ? multiplicity : Math.round(Number(multiplicity) || 1));
  const seen = new Set();
  const isForceCapable = groupId => {
    const grp = catalog?.get?.(groupId);
    const entry = chooseMethod(grp, spin);
    return entry?.cpu && entry?.forces ? {group: grp, entry} : null;
  };

  const quick = [];
  const addQuick = (groupId, labelOverride = null) => {
    if (!groupId || seen.has(groupId)) return;
    const hit = isForceCapable(groupId);
    if (!hit) return;
    seen.add(groupId);
    quick.push({value: hit.group.id, label: labelOverride || hit.group.label});
  };

  addQuick("harp", "HARP (DPA3-EFH)");
  addQuick("gqc-rxn-3c", "GQC-Rxn-3c");
  addQuick("gfn2-xtb", "GFN2-xTB");
  addQuick("gfn1-xtb", "GFN1-xTB");
  if (activeMethodId && !seen.has(activeMethodId)) {
    const hit = isForceCapable(activeMethodId);
    if (hit) {
      addQuick(
        hit.group.id,
        typeof formatActiveLabel === "function" ? formatActiveLabel(hit.group.label) : hit.group.label,
      );
    }
  }

  const {buckets} = organizeMethods(catalog, spin, "", lang);
  const filterRemaining = items => {
    const out = [];
    for (const {group, entry} of items) {
      if (!entry?.cpu || !entry?.forces || seen.has(group.id)) continue;
      seen.add(group.id);
      out.push({value: group.id, label: group.label});
    }
    return out;
  };

  const original = filterRemaining(buckets.original);
  const mlip = filterRemaining(buckets.mlip);
  const allOther = [
    ...buckets.featured,
    ...buckets.wavefunction,
    ...buckets.dft,
    ...buckets.libxc,
    ...buckets.libxcComponent,
  ];
  const commonItems = [];
  const researchItems = [];
  for (const item of allOther) {
    if (!item.entry?.cpu || !item.entry?.forces || seen.has(item.group.id)) continue;
    seen.add(item.group.id);
    if (reactionCommonRank.has(item.group.id)) commonItems.push(item);
    else researchItems.push(item);
  }
  commonItems.sort((a, b) => reactionCommonRank.get(a.group.id) - reactionCommonRank.get(b.group.id));
  const common = commonItems.map(({group}) => ({value: group.id, label: group.label}));
  const research = researchItems.map(({group}) => ({value: group.id, label: group.label}));

  const sections = [
    {key: "recommended", items: quick},
    {key: "original", items: original},
    {key: "mlip", items: mlip},
    {key: "common", items: common},
    {key: "research", items: research},
  ].filter(sec => sec.items.length > 0);
  const flat = sections.flatMap(sec => sec.items);
  const hasChoice = id => Boolean(id && flat.some(c => c.value === id));

  let selectedValue = "";
  if (hasChoice(preferredMethodId)) selectedValue = preferredMethodId;
  else if (hasChoice(previousMethodId)) selectedValue = previousMethodId;
  else if (hasChoice(activeMethodId)) selectedValue = activeMethodId;
  else if (hasChoice("gfn2-xtb")) selectedValue = "gfn2-xtb";
  else if (flat.length) selectedValue = flat[0].value;

  return {sections, flat, selectedValue};
}

/** Separate an unavailable spin variant from a missing native backend or functional implementation. */
export function unavailableReason(entry, lang = "zh") {
  const en = lang === "en";
  if (!entry) return en ? "No implementation for this spin multiplicity" : "没有这个自旋对应的实现";
  if (entry.cpu) return "";
  if (entry.cuda) return en ? "Native CUDA only; browser uses CPU/WASM" : "仅原生 CUDA 可用；网页版使用 CPU/WASM";
  if (entry.reason.includes("no qualified native semilocal lowerer")) {
    return en ? "No generated native semilocal functional path" : "未生成完整的原生泛函计算路径（非网页验收限制）";
  }
  if (entry.reason.includes("not natively representable")) {
    return en ? "Functional combination is not yet natively representable" : "泛函组合暂不能由原生后端完整表示";
  }
  return entry.reason || (en ? "No native backend implementation yet" : "尚无原生后端实现");
}
