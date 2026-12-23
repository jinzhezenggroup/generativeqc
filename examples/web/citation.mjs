import {isMlipMethod} from "./mlip-loader.mjs";

/** Canonical citation metadata and BibTeX for the GenerativeQC browser workbench.
 *
 * Kept synchronized with the repository root ``CITATION.bib`` (enforced by
 * ``examples/web/citation-unit-test.mjs``).
 */

export const PRIMARY_CITATION = Object.freeze({
  key: "xu2026generativeqc",
  authors: "Xu, S.; Shen, L.; Zhai, W.; Zhu, T.; Zeng, J.",
  title: "GenerativeQC: A Generative, GPU-Accelerated Quantum Chemistry Program",
  venue: "arXiv",
  year: 2026,
  eprint: "2611.24744",
  archivePrefix: "arXiv",
  primaryClass: "physics.chem-ph",
  url: "https://arxiv.org/abs/2611.24744",
  repoUrl: "https://github.com/jinzhezenggroup/generativeqc",
  license: "GPL-3.0-or-later",
});

export const PRIMARY_CITATION_TEXT =
  `${PRIMARY_CITATION.authors} ${PRIMARY_CITATION.title}. ` +
  `${PRIMARY_CITATION.venue} ${PRIMARY_CITATION.year}, ${PRIMARY_CITATION.eprint}. ` +
  `${PRIMARY_CITATION.url}`;

export const PRIMARY_BIBTEX = `@misc{xu2026generativeqc,
  title = {{GenerativeQC}: A Generative, {GPU}-Accelerated Quantum Chemistry Program},
  author = {Xu, Shengrui and Shen, Longhan and Zhai, Wenxi and Zhu, Tong and Zeng, Jinzhe},
  year = {2026},
  eprint = {2611.24744},
  archivePrefix = {arXiv},
  primaryClass = {physics.chem-ph},
  url = {https://arxiv.org/abs/2611.24744}
}`;

export const ECOSYSTEM_CITATIONS = Object.freeze({
  bse: "Pritchard, B. P.; Altarawy, D.; Didier, B.; Gibson, T. D.; Windus, T. L. New Basis Set Exchange: An Open, Up-to-Date Resource for the Molecular Sciences Community. J. Chem. Inf. Model. 2019, 59 (11), 4814-4820.",
  libxc: "Lehtola, S.; Steigemann, C.; Oliveira, M. J. T.; Marques, M. A. L. Recent developments in libxc - A comprehensive library of functionals for density functional theory. SoftwareX 2018, 7, 1-5.",
  dpa4Omol: "Li, T.; Li, W.; Peng, A.; Xue, J.; Zhang, L.; Zhang, D.; Wang, H. DPA4: Pushing the Accuracy-Cost Frontier of Interatomic Potentials with EMFA SO(2) Convolution. arXiv 2026, 2606.02419 (deepmodelingcommunity/DPA4-OMol, CC-BY-NC-4.0); Levine, D. S. et al. The Open Molecules 2025 (OMol25) Dataset, Evaluations, and Models. arXiv 2025, 2505.08762.",
  harp: "Li, B.; Lu, X.; Mi, S.; Jia, J.; Yin, J.; Wang, H.; Zeng, J.; Zhu, T. Exploring Ketohydroperoxide Reactions with a Hessian-Aware Reactive Potential. 2026 (https://github.com/jinzhezenggroup/HARP, DPA3/DeePMD-kit LGPL-3.0-or-later); Cui, T. et al. HORM Dataset (Zenodo, DOI: 10.5281/zenodo.17217897).",
});

/** Return true when the job selected the HARP (DPA3-EFH) reactive potential. */
export function usesHarpMethod(method) {
  const id = String(method || "").toLowerCase();
  return id === "harp" || id.startsWith("harp-");
}

/** Return true when the job selected a DPA4-OMol25 MLIP model. */
export function usesDpa4Method(method) {
  return /^dpa4-/i.test(String(method || ""));
}

/** Return true when the job selected any lazy-loaded MLIP model (DPA4-OMol or HARP). */
export function usesMlipMethod(method) {
  return isMlipMethod(method) || usesDpa4Method(method) || usesHarpMethod(method);
}

/** Return true when the job selected an explicit LibXC functional identifier. */
export function usesLibxcMethod(method) {
  const name = String(method || "").toLowerCase();
  return (
    name.startsWith("libxc:") ||
    name.startsWith("libxc-uks:") ||
    name.startsWith("xc_") ||
    name.includes(":xc_") ||
    name.includes("+xc_")
  );
}

/** Return true when the job uses Basis Set Exchange orbital or auxiliary data. */
export function usesBseBasis(job) {
  return Boolean(job?.basisRepresentation || job?.auxiliaryBasis);
}

/** Build structured citation metadata for JSON result exports. */
export function buildCitationMetadata(job = null) {
  const related = [];
  if (usesBseBasis(job)) {
    related.push({component: "Basis Set Exchange", reference: ECOSYSTEM_CITATIONS.bse});
  }
  if (usesLibxcMethod(job?.method)) {
    related.push({component: "LibXC", reference: ECOSYSTEM_CITATIONS.libxc});
  }
  if (usesHarpMethod(job?.method)) {
    related.push({component: "HARP (DPA3-EFH)", reference: ECOSYSTEM_CITATIONS.harp});
  } else if (usesMlipMethod(job?.method)) {
    related.push({component: "DPA4-OMol / OMol25", reference: ECOSYSTEM_CITATIONS.dpa4Omol});
  }
  return {
    software: "GenerativeQC",
    license: PRIMARY_CITATION.license,
    arxiv: PRIMARY_CITATION.eprint,
    url: PRIMARY_CITATION.url,
    repository: PRIMARY_CITATION.repoUrl,
    text: PRIMARY_CITATION_TEXT,
    bibtex: PRIMARY_BIBTEX,
    ...(related.length ? {related} : {}),
  };
}

/** Build plain-text citation lines appended to calculation `.log` reports. */
export function buildCitationLogLines(job = null) {
  const lines = [
    "",
    "Citation",
    "If you use GenerativeQC in your research, please cite:",
    `  ${PRIMARY_CITATION_TEXT}`,
  ];
  if (usesBseBasis(job)) {
    lines.push("Basis Set Exchange data used in this job:", `  ${ECOSYSTEM_CITATIONS.bse}`);
  }
  if (usesLibxcMethod(job?.method)) {
    lines.push("LibXC functional evaluation used in this job:", `  ${ECOSYSTEM_CITATIONS.libxc}`);
  }
  if (usesHarpMethod(job?.method)) {
    lines.push("Machine-learning interatomic potential used in this job:", `  ${ECOSYSTEM_CITATIONS.harp}`);
  } else if (usesMlipMethod(job?.method)) {
    lines.push("Machine-learning interatomic potential used in this job:", `  ${ECOSYSTEM_CITATIONS.dpa4Omol}`);
  }
  return lines;
}
