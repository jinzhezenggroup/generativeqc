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
  "gfn2-xtb": "GFN2-xTB",
  "gfn1-xtb": "GFN1-xTB",
  "wb97m-v": "ωB97M-V",
  "r2scan-3c": "r²SCAN-3c",
};

const builtinBasisMethods = new Set(["gfn2-xtb", "gfn1-xtb"]);

// Curated display order for the Featured optgroup (DFT -> HF -> correlated -> xTB).
const featuredOrder = [
  "pbe", "pbe-d4(bj-eeq-atm)", "b3lyp", "pbe0", "r2scan", "wb97m-v", "r2scan-3c",
  "hf", "mp2", "ccsd", "ccsd(t)", "df-ccsd(t)", "gfn2-xtb", "gfn1-xtb",
];
const featuredRank = new Map(featuredOrder.map((id, index) => [id, index]));

const singleComponentLibxcPattern = /^(?:lda|gga|mgga)_(?:x|c)_/i;

/** Format a canonical method id with consistent scientific typography. */
export function formatMethodLabel(id) {
  if (labels[id]) return labels[id];
  return id.toUpperCase()
    .replace(/^WB97/, "ωB97")
    .replace(/^R2SCAN/, "r²SCAN")
    .replace(/-3C\b/, "-3c")
    .replace(/-XTB\b/, "-xTB");
}

/** Format a native spin-specific selector (e.g. wb97m-v-rks) for detail text. */
export function formatReferenceName(name) {
  if (!name) return "";
  return name.toUpperCase()
    .replace(/(^|:)WB97/, "$1ωB97")
    .replace(/(^|:)R2SCAN/, "$1r²SCAN")
    .replace(/-3C(?=-|$)/, "-3c")
    .replace(/-XTB$/, "-xTB");
}

/** Whether a method uses an internal minimal basis rather than a user-selected Gaussian basis. */
export function isBuiltinBasisMethod(methodOrGroup) {
  const id = typeof methodOrGroup === "string" ? methodOrGroup : methodOrGroup?.id;
  return Boolean(id && builtinBasisMethods.has(id.toLowerCase()));
}

/** Categorize methods so popular choices stay ordered at the top, complete DFT/LibXC
 * functionals follow, and raw single-component (X-only / C-only) LibXC entries are
 * separated clearly at the bottom while remaining searchable. */
export function methodCategory(group, entry) {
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

/** Whether optional SCF density fitting (RI/DF) can be toggled by the user. */
export function supportsScfDf(group, entry) {
  if (!group || !entry?.cpu || entry.auxiliary || entry.basis) return false;
  if (isBuiltinBasisMethod(group)) return false;
  return group.dft || group.id === "hf";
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

/** Organize catalog groups for the active spin multiplicity and filter query. */
export function organizeMethods(catalog, multiplicity, query = "", lang = "zh") {
  const buckets = {
    featured: [],
    wavefunction: [],
    dft: [],
    libxc: [],
    libxcComponent: [],
  };
  const unavailable = new Map();
  let totalRunnable = 0;
  let matchCount = 0;
  for (const group of catalog.values()) {
    const entry = chooseMethod(group, multiplicity);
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

/** Singlets use restricted references; all higher multiplicities use unrestricted references. */
export function chooseMethod(group, multiplicity) {
  if (!group || !Number.isInteger(multiplicity) || multiplicity < 1) return undefined;
  return group.any ?? group[multiplicity === 1 ? "restricted" : "unrestricted"];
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
