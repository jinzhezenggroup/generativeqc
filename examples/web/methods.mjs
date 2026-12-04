const nativeSpins = {
  rhf: ["hf", "restricted"], uhf: ["hf", "unrestricted"],
  mp2: ["mp2", "restricted"], ump2: ["mp2", "unrestricted"],
  rccsd: ["ccsd", "restricted"], uccsd: ["ccsd", "unrestricted"],
  "rccsd(t)": ["ccsd(t)", "restricted"], "uccsd(t)": ["ccsd(t)", "unrestricted"],
  "df-rccsd(t)": ["df-ccsd(t)", "restricted"],
};

const labels = {hf: "Hartree–Fock", mp2: "MP2", ccsd: "CCSD", "ccsd(t)": "CCSD(T)",
  "df-ccsd(t)": "DF-CCSD(T)", "gfn2-xtb": "GFN2-xTB", "wb97m-v": "ωB97M-V", "r2scan-3c": "r²SCAN-3c"};

const featuredIds = new Set([
  "pbe", "pbe-d4(bj-eeq-atm)", "b3lyp", "pbe0", "wb97m-v", "r2scan-3c",
  "hf", "mp2", "ccsd", "ccsd(t)", "df-ccsd(t)", "gfn2-xtb",
]);

/** Categorize methods so popular choices stay near the top while raw LibXC
 * entries remain searchable without cluttering the primary choices. */
export function methodCategory(group, entry) {
  if (featuredIds.has(group.id)) return "featured";
  if (!group.dft) return "wavefunction";
  if (entry?.name.startsWith("libxc")) return "libxc";
  return "dft";
}

/** Case-insensitive match against method id, display label, or native selector. */
export function matchesMethodFilter(group, entry, query) {
  const needle = query.trim().toLowerCase();
  if (!needle) return true;
  return group.id.toLowerCase().includes(needle) ||
    group.label.toLowerCase().includes(needle) ||
    (entry?.name.toLowerCase().includes(needle) ?? false);
}

/** Whether optional SCF density fitting (RI/DF) can be toggled by the user. */
export function supportsScfDf(group, entry) {
  if (!group || !entry?.cpu || entry.auxiliary || entry.basis) return false;
  if (group.id === "gfn2-xtb") return false;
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
    if (!groups.has(id)) groups.set(id, {id, label: labels[id] ?? id.toUpperCase(), dft: entry.dft});
    // Prefer the plain method name when both selectors represent the same spin.
    const group = groups.get(id);
    if (!group[spin] || !libxc) group[spin] = entry;
  }
  return groups;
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
