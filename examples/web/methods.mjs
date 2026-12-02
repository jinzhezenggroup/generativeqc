const nativeSpins = {
  rhf: ["hf", "restricted"], uhf: ["hf", "unrestricted"],
  mp2: ["mp2", "restricted"], ump2: ["mp2", "unrestricted"],
  rccsd: ["ccsd", "restricted"], uccsd: ["ccsd", "unrestricted"],
  "rccsd(t)": ["ccsd(t)", "restricted"], "uccsd(t)": ["ccsd(t)", "unrestricted"],
  "df-rccsd(t)": ["df-ccsd(t)", "restricted"],
};

const labels = {hf: "Hartree–Fock", mp2: "MP2", ccsd: "CCSD", "ccsd(t)": "CCSD(T)",
  "df-ccsd(t)": "DF-CCSD(T)", "gfn2-xtb": "GFN2-xTB", "wb97m-v": "ωB97M-V", "r2scan-3c": "r²SCAN-3c"};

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
export function unavailableReason(entry) {
  if (!entry) return "没有这个自旋对应的实现";
  if (entry.cpu) return "";
  if (entry.cuda) return "仅原生 CUDA 可用；网页版使用 CPU/WASM";
  if (entry.reason.includes("no qualified native semilocal lowerer")) return "未生成完整的原生泛函计算路径（非网页验收限制）";
  if (entry.reason.includes("not natively representable")) return "泛函组合暂不能由原生后端完整表示";
  return entry.reason || "尚无原生后端实现";
}
