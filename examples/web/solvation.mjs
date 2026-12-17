/** Built-in C-PCM implicit solvent catalog (Gas Phase + 14 chemical solvents + Custom).
 * Static dielectric constants (298.15 K) match standard Gaussian/ORCA/PySCF conventions. */

export const HARTREE_TO_KCAL_MOL = 627.5094740631;
export const CUSTOM_SOLVENT_ID = "custom";

export const SOLVENTS = Object.freeze([
  Object.freeze({id: "none", dielectric: 1.0, labelZh: "气相（无溶剂）", labelEn: "Gas Phase (None)"}),
  Object.freeze({id: "water", dielectric: 78.3553, labelZh: "水 (H₂O)", labelEn: "Water (H₂O)"}),
  Object.freeze({id: "dmso", dielectric: 46.826, labelZh: "二甲基亚砜 (DMSO)", labelEn: "DMSO"}),
  Object.freeze({id: "acetonitrile", dielectric: 35.688, labelZh: "乙腈 (MeCN)", labelEn: "Acetonitrile (MeCN)"}),
  Object.freeze({id: "methanol", dielectric: 32.613, labelZh: "甲醇 (MeOH)", labelEn: "Methanol (MeOH)"}),
  Object.freeze({id: "ethanol", dielectric: 24.852, labelZh: "乙醇 (EtOH)", labelEn: "Ethanol (EtOH)"}),
  Object.freeze({id: "acetone", dielectric: 20.493, labelZh: "丙酮 (Acetone)", labelEn: "Acetone"}),
  Object.freeze({id: "dcm", dielectric: 8.93, labelZh: "二氯甲烷 (DCM)", labelEn: "Dichloromethane (DCM)"}),
  Object.freeze({id: "thf", dielectric: 7.4257, labelZh: "四氢呋喃 (THF)", labelEn: "THF"}),
  Object.freeze({id: "chloroform", dielectric: 4.7113, labelZh: "氯仿 (CHCl₃)", labelEn: "Chloroform (CHCl₃)"}),
  Object.freeze({id: "diethyl-ether", dielectric: 4.24, labelZh: "乙醚 (Et₂O)", labelEn: "Diethyl Ether (Et₂O)"}),
  Object.freeze({id: "toluene", dielectric: 2.3741, labelZh: "甲苯 (Toluene)", labelEn: "Toluene"}),
  Object.freeze({id: "benzene", dielectric: 2.2706, labelZh: "苯 (Benzene)", labelEn: "Benzene"}),
  Object.freeze({id: "cyclohexane", dielectric: 2.0165, labelZh: "环己烷 (Cyclohexane)", labelEn: "Cyclohexane"}),
  Object.freeze({id: "hexane", dielectric: 1.8819, labelZh: "正己烷 (Hexane)", labelEn: "Hexane"}),
]);

export const SOLVENT_MAP = new Map(SOLVENTS.map(entry => [entry.id, entry]));

/** Resolve a solvent selector value and optional custom dielectric constant into
 * a validated C-PCM configuration. Returns `{active: false, id: "none", dielectric: 1}`
 * for gas phase, or throws on invalid custom epsilon. */
export function resolveSolventConfig(solventId, customEpsilon) {
  const id = typeof solventId === "string" && solventId.trim() ? solventId.trim().toLowerCase() : "none";
  if (id === "none" || id === "gas" || id === "vacuum") {
    return {active: false, id: "none", dielectric: 1.0};
  }
  if (id === CUSTOM_SOLVENT_ID) {
    const eps = Number(customEpsilon);
    if (!Number.isFinite(eps) || eps <= 1.0 || eps > 1e6) {
      throw new Error("Custom dielectric constant ε must be finite and in (1.0, 1e6].");
    }
    return {active: true, id: CUSTOM_SOLVENT_ID, dielectric: eps};
  }
  const entry = SOLVENT_MAP.get(id);
  if (!entry) {
    throw new Error(`Unsupported solvent preset: ${solventId}`);
  }
  return {active: entry.dielectric > 1.0, id: entry.id, dielectric: entry.dielectric};
}

/** Return localized solvent display label (e.g. `Water (H₂O) · ε=78.36`). */
export function formatSolventLabel(solventId, dielectric, lang = "zh") {
  const isEn = lang === "en";
  if (!solventId || solventId === "none" || !(Number(dielectric) > 1.0)) {
    return isEn ? "Gas Phase" : "气相";
  }
  const entry = SOLVENT_MAP.get(solventId);
  const epsText = Number.isFinite(Number(dielectric))
    ? Number(dielectric).toFixed(Number(dielectric) >= 10 ? 2 : 3)
    : "?";
  if (entry) {
    return `${isEn ? entry.labelEn : entry.labelZh} (ε=${epsText})`;
  }
  return `${isEn ? "Custom" : "自定义"} (ε=${epsText})`;
}

/** Return localized coupling label for C-PCM diagnostics. */
export function formatSolvationModel(model, lang = "zh") {
  const isEn = lang === "en";
  if (model === "cpcm-xtb") return isEn ? "C-PCM (charge-coupled)" : "C-PCM (电荷耦合)";
  if (model === "cpcm-hf-ref") return isEn ? "C-PCM (HF reference)" : "C-PCM (HF 参考态)";
  return isEn ? "C-PCM (self-consistent)" : "C-PCM (自洽场)";
}
