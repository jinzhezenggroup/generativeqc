/**
 * One-Click Supporting Information (SI) Generator, `.gqc.json` Project Archive,
 * and Deflate-Compressed Shareable URL (`#share=...`) Module.
 *
 * Pure ES module compatible with both modern browsers and Node 22+.
 */

import {
  ECOSYSTEM_CITATIONS,
  PRIMARY_BIBTEX,
  PRIMARY_CITATION_TEXT,
  usesBseBasis,
  usesDpa4Method,
  usesHarpMethod,
  usesLibxcMethod,
  usesMlipMethod,
} from "./citation.mjs";
import {KJ_PER_EH} from "./reaction-diagram.mjs";
import {formatXYZ, parseXYZ} from "./molecule.mjs";

export const GQC_ARCHIVE_FORMAT = "generativeqc-project";
export const GQC_ARCHIVE_VERSION = 1;
export const DEFAULT_SHARE_MAX_LENGTH = 4096;

/** Curated BibTeX snippets for common quantum chemistry functionals, dispersion, and bases. */
const METHOD_BIBTEX_CATALOG = [
  {
    match: /gqc-rxn-3c/i,
    key: "shen2026gqcrxn3c",
    label: "GQC-Rxn-3c force-supervised reaction density functional",
    bib: `@misc{shen2026gqcrxn3c,
  title = {Human--AI design of a force-supervised 16-parameter reaction density functional},
  author = {Shen, Longhan and Zhu, Tong and Zeng, Jinzhe},
  year = {2026},
  note = {Preprint (arXiv:submit/8555232)}
}`,
  },
  {
    match: /r2scan-3c/i,
    key: "grimme2021r2scan3c",
    label: "r²SCAN-3c composite DFT",
    bib: `@article{grimme2021r2scan3c,
  title = {r2SCAN-3c: A "Swiss army knife" composite electronic-structure method},
  author = {Grimme, Stefan and Hansen, Andreas and Ehlert, Sebastian and Mewes, Jan-Michael},
  journal = {J. Chem. Phys.},
  year = {2021},
  volume = {154},
  pages = {064103}
}`,
  },
  {
    match: /wb97m-v/i,
    key: "mardirossian2016wb97mv",
    label: "ωB97M-V range-separated hybrid meta-GGA",
    bib: `@article{mardirossian2016wb97mv,
  title = {wB97M-V: A combinatorially optimized, range-separated hybrid, meta-GGA density functional with VV10 nonlocal correlation},
  author = {Mardirossian, Narbe and Head-Gordon, Martin},
  journal = {J. Chem. Phys.},
  year = {2016},
  volume = {144},
  pages = {214110}
}`,
  },
  {
    match: /wb97x-d/i,
    key: "chai2008wb97xd",
    label: "ωB97X-D range-separated hybrid DFT",
    bib: `@article{chai2008wb97xd,
  title = {Long-range corrected hybrid density functionals with damped atom-atom dispersion corrections},
  author = {Chai, Jeng-Da and Head-Gordon, Martin},
  journal = {Phys. Chem. Chem. Phys.},
  year = {2008},
  volume = {10},
  pages = {6615--6620}
}`,
  },
  {
    match: /b3lyp/i,
    key: "becke1993b3lyp",
    label: "B3LYP hybrid DFT",
    bib: `@article{becke1993b3lyp,
  title = {Density-functional thermochemistry. III. The role of exact exchange},
  author = {Becke, Axel D.},
  journal = {J. Chem. Phys.},
  year = {1993},
  volume = {98},
  pages = {5648--5652}
}`,
  },
  {
    match: /pbe0/i,
    key: "adamo1999pbe0",
    label: "PBE0 hybrid DFT",
    bib: `@article{adamo1999pbe0,
  title = {Toward reliable density functional methods without adjustable parameters: The PBE0 model},
  author = {Adamo, Carlo and Barone, Vincenzo},
  journal = {J. Chem. Phys.},
  year = {1999},
  volume = {110},
  pages = {6158--6170}
}`,
  },
  {
    match: /\bpbe\b|^pbe[-_]/i,
    key: "perdew1996pbe",
    label: "PBE GGA functional",
    bib: `@article{perdew1996pbe,
  title = {Generalized Gradient Approximation Made Simple},
  author = {Perdew, John P. and Burke, Kieron and Ernzerhof, Matthias},
  journal = {Phys. Rev. Lett.},
  year = {1996},
  volume = {77},
  pages = {3865--3868}
}`,
  },
  {
    match: /gfn2-xtb/i,
    key: "bannwarth2019gfn2xtb",
    label: "GFN2-xTB semiempirical tight-binding",
    bib: `@article{bannwarth2019gfn2xtb,
  title = {GFN2-xTB—An Accurate and Broadly Parametrized Self-Consistent Tight-Binding Quantum Chemical Method with Multipole Electrostatics and Density-Dependent Dispersion Contributions},
  author = {Bannwarth, Christoph and Ehlert, Sebastian and Grimme, Stefan},
  journal = {J. Chem. Theory Comput.},
  year = {2019},
  volume = {15},
  pages = {1652--1671}
}`,
  },
  {
    match: /-d4\b|\bd4\b/i,
    key: "caldeweyher2019d4",
    label: "DFT-D4 atomic-charge-dependent dispersion",
    bib: `@article{caldeweyher2019d4,
  title = {A generally applicable atomic-charge dependent London dispersion correction},
  author = {Caldeweyher, Eike and Ehlert, Sebastian and Hansen, Andreas and Neugebauer, Hagen and Spicher, Sebastian and Bannwarth, Christoph and Grimme, Stefan},
  journal = {J. Chem. Phys.},
  year = {2019},
  volume = {150},
  pages = {154122}
}`,
  },
  {
    match: /-d3\b|\bd3\(bj\)/i,
    key: "grimme2011d3bj",
    label: "DFT-D3(BJ) dispersion correction",
    bib: `@article{grimme2011d3bj,
  title = {Effect of the damping function in dispersion corrected density functional theory},
  author = {Grimme, Stefan and Ehrlich, Stephan and Goerigk, Lars},
  journal = {J. Comput. Chem.},
  year = {2011},
  volume = {32},
  pages = {1456--1465}
}`,
  },
  {
    match: /def2-/i,
    key: "weigend2005def2",
    label: "Karlsruhe def2 basis sets",
    bib: `@article{weigend2005def2,
  title = {Balanced basis sets of split valence, triple zeta valence and quadruple zeta valence quality for H to Rn: Design and assessment of accuracy},
  author = {Weigend, Florian and Ahlrichs, Reinhart},
  journal = {Phys. Chem. Chem. Phys.},
  year = {2005},
  volume = {7},
  pages = {3297--3305}
}`,
  },
  {
    match: /cc-pv/i,
    key: "dunning1989ccpv",
    label: "Dunning correlation-consistent basis sets",
    bib: `@article{dunning1989ccpv,
  title = {Gaussian basis sets for use in correlated molecular calculations. I. The atoms boron through neon and hydrogen},
  author = {Dunning, Thom H.},
  journal = {J. Chem. Phys.},
  year = {1989},
  volume = {90},
  pages = {1007--1023}
}`,
  },
];

const BSE_BIBTEX = `@article{pritchard2019bse,
  title = {New Basis Set Exchange: An Open, Up-to-Date Resource for the Molecular Sciences Community},
  author = {Pritchard, Benjamin P. and Altarawy, Doaa and Didier, Brett and Gibson, Tara D. and Windus, Theresa L.},
  journal = {J. Chem. Inf. Model.},
  year = {2019},
  volume = {59},
  pages = {4814--4820}
}`;

const LIBXC_BIBTEX = `@article{lehtola2018libxc,
  title = {Recent developments in libxc -- A comprehensive library of functionals for density functional theory},
  author = {Lehtola, Susi and Steigemann, Conrad and Oliveira, Micael J. T. and Marques, Miguel A. L.},
  journal = {SoftwareX},
  year = {2018},
  volume = {7},
  pages = {1--5}
}`;

const DPA4_BIBTEX = `@misc{li2026dpa4,
  title = {DPA4: Pushing the Accuracy-Cost Frontier of Interatomic Potentials with EMFA SO(2) Convolution},
  author = {Li, Tianze and Li, Wenbo and Peng, Anyang and Xue, Jiameng and Zhang, Linfeng and Zhang, Duo and Wang, Han},
  year = {2026},
  eprint = {2606.02419},
  archivePrefix = {arXiv}
}`;

const HARP_BIBTEX = `@misc{li2026harp,
  title = {Exploring Ketohydroperoxide Reactions with a Hessian-Aware Reactive Potential},
  author = {Li, Bowen and Lu, Xinyu and Mi, Sixuan and Jia, Jiuyang and Yin, Jiabin and Wang, Han and Zeng, Jinzhe and Zhu, Tong},
  year = {2026},
  url = {https://github.com/jinzhezenggroup/HARP}
}`;

/** Normalize heterogeneous entries (live result, history record, or diagram state component). */
export function normalizeSiEntries(entries) {
  if (!Array.isArray(entries)) return [];
  const out = [];
  for (let i = 0; i < entries.length; ++i) {
    const raw = entries[i];
    if (!raw || typeof raw !== "object") continue;
    const energyEh = Number(raw.energyEh ?? raw.energy);
    if (!Number.isFinite(energyEh)) continue;
    const zpeEh = Number.isFinite(raw.zpeEh)
      ? raw.zpeEh
      : Number.isFinite(raw.zpeKJMol) ? raw.zpeKJMol / KJ_PER_EH : null;
    const hCorrEh = Number.isFinite(raw.hCorrEh)
      ? raw.hCorrEh
      : Number.isFinite(raw.hCorrKJMol) ? raw.hCorrKJMol / KJ_PER_EH : null;
    const gCorrEh = Number.isFinite(raw.gCorrEh)
      ? raw.gCorrEh
      : Number.isFinite(raw.gCorrKJMol) ? raw.gCorrKJMol / KJ_PER_EH : null;
    const enthalpyEh = Number.isFinite(raw.enthalpyEh)
      ? raw.enthalpyEh
      : (hCorrEh !== null ? energyEh + hCorrEh : null);
    const gibbsEh = Number.isFinite(raw.gibbsEh)
      ? raw.gibbsEh
      : (gCorrEh !== null ? energyEh + gCorrEh : null);
    let xyzText = typeof raw.xyz === "string" && raw.xyz.trim() ? raw.xyz.trim() : null;
    if (!xyzText && Array.isArray(raw.numbers) && Array.isArray(raw.coordinates)) {
      xyzText = formatXYZ(raw.numbers, raw.coordinates, raw.name || `Structure ${i + 1}`).trim();
    }
    out.push({
      name: String(raw.name || raw.title || `Structure ${i + 1}`),
      method: String(raw.method || "unknown"),
      basis: raw.basis ? String(raw.basis) : "built-in",
      auxiliaryBasis: raw.auxiliaryBasis ? String(raw.auxiliaryBasis) : null,
      charge: Number.isInteger(raw.charge) ? raw.charge : 0,
      multiplicity: Number.isInteger(raw.multiplicity) ? raw.multiplicity : 1,
      energyEh,
      zpeEh,
      enthalpyEh,
      gibbsEh,
      imagCount: Number.isInteger(raw.imagCount) ? raw.imagCount : null,
      lowestFreqCm1: Number.isFinite(raw.lowestFreqCm1) ? raw.lowestFreqCm1 : null,
      xyz: xyzText,
    });
  }
  return out;
}

/** Collect deduplicated BibTeX citations for the exact methods/bases used across SI entries. */
export function buildSiBibtex(entries) {
  const normalized = normalizeSiEntries(entries);
  const blocks = [PRIMARY_BIBTEX];
  const seenKeys = new Set(["xu2026generativeqc"]);
  const combinedText = normalized
    .map(e => `${e.method} ${e.basis} ${e.auxiliaryBasis ?? ""}`)
    .join(" ");

  for (const item of METHOD_BIBTEX_CATALOG) {
    if (item.match.test(combinedText) && !seenKeys.has(item.key)) {
      seenKeys.add(item.key);
      blocks.push(item.bib);
    }
  }
  if (normalized.some(e => usesBseBasis({basisRepresentation: e.basis !== "built-in" ? "spherical" : "", auxiliaryBasis: e.auxiliaryBasis}))) {
    seenKeys.add("pritchard2019bse");
    blocks.push(BSE_BIBTEX);
  }
  if (normalized.some(e => usesLibxcMethod(e.method))) {
    seenKeys.add("lehtola2018libxc");
    blocks.push(LIBXC_BIBTEX);
  }
  if (normalized.some(e => usesHarpMethod(e.method))) {
    seenKeys.add("li2026harp");
    blocks.push(HARP_BIBTEX);
  }
  if (normalized.some(e => usesDpa4Method(e.method) || (usesMlipMethod(e.method) && !usesHarpMethod(e.method)))) {
    seenKeys.add("li2026dpa4");
    blocks.push(DPA4_BIBTEX);
  }
  return {keys: [...seenKeys], bibtex: blocks.join("\n\n")};
}

/** Generate a journal-ready Computational Details prose paragraph. */
export function buildComputationalDetails(entries, {temperatureK = 298.15, thermoModel = "RRHO"} = {}) {
  const normalized = normalizeSiEntries(entries);
  const methods = [...new Set(normalized.map(e => e.method.toUpperCase()))];
  const bases = [...new Set(normalized.map(e => e.basis).filter(b => b && b !== "built-in"))];
  const auxBases = [...new Set(normalized.map(e => e.auxiliaryBasis).filter(Boolean))];
  const hasFreq = normalized.some(e => e.zpeEh !== null || e.imagCount !== null);

  const methodPhrase = methods.length ? methods.join(", ") : "quantum chemical";
  const basisPhrase = bases.length ? ` with the ${bases.join(", ")} basis set` : "";
  const dfPhrase = auxBases.length ? ` employing density fitting (${auxBases.join(", ")})` : "";
  const freqPhrase = hasFreq
    ? ` Harmonic vibrational frequency analyses were performed to verify the nature of stationary points (zero imaginary frequencies for minima; a single imaginary frequency for transition states) and to obtain thermal corrections at ${Number(temperatureK).toFixed(2)} K within the ${thermoModel} approximation.`
    : "";

  return `All electronic structure calculations were carried out using GenerativeQC (${PRIMARY_CITATION_TEXT}) at the ${methodPhrase}${basisPhrase} level of theory${dfPhrase}.${freqPhrase}`;
}

function escapeLatex(text) {
  return String(text ?? "")
    .replace(/\\/g, "\\textbackslash{}")
    .replace(/([_%&#${}])/g, "\\$1")
    .replace(/\^/g, "\\textasciicircum{}")
    .replace(/~/g, "\\textasciitilde{}");
}

function fmtOpt(val, decimals = 6) {
  return Number.isFinite(val) ? val.toFixed(decimals) : "—";
}

/**
 * Generate a complete Supporting Information (SI) document in Markdown, LaTeX, or Plain Text.
 */
export function generateSupportingInfo(entries, {
  format = "markdown",
  title = "Supporting Information",
  temperatureK = 298.15,
  thermoModel = "RRHO",
  kineticsRows = [],
} = {}) {
  const normalized = normalizeSiEntries(entries);
  const details = buildComputationalDetails(normalized, {temperatureK, thermoModel});
  const {bibtex} = buildSiBibtex(normalized);

  if (format === "latex") {
    const rows = normalized.map(e => [
      escapeLatex(e.name),
      escapeLatex(`${e.method}/${e.basis}`),
      fmtOpt(e.energyEh, 6),
      fmtOpt(e.zpeEh, 6),
      fmtOpt(e.enthalpyEh, 6),
      fmtOpt(e.gibbsEh, 6),
      e.imagCount !== null ? String(e.imagCount) : "--",
      e.lowestFreqCm1 !== null ? e.lowestFreqCm1.toFixed(1) : "--",
    ].join(" & ") + " \\\\");

    const xyzBlocks = normalized
      .filter(e => e.xyz)
      .map(e => `\\subsection*{${escapeLatex(e.name)} (Charge = ${e.charge}, Mult = ${e.multiplicity})}\n\\begin{verbatim}\n${e.xyz}\n\\end{verbatim}`);

    return [
      `% ${title} — generated by GenerativeQC`,
      `\\section*{Computational Details}`,
      escapeLatex(details),
      "",
      `\\section*{Summary of Energies and Thermochemistry (${Number(temperatureK).toFixed(2)} K)}`,
      `\\begin{table}[htbp]`,
      `\\centering`,
      `\\caption{Computed electronic energies ($E_{\\text{elec}}$), zero-point energies (ZPE), enthalpies ($H$), Gibbs free energies ($G$) in Hartree, imaginary mode counts ($N_{\\text{imag}}$), and lowest vibrational frequencies ($\\nu_{\\min}$, cm$^{-1}$).}`,
      `\\begin{tabular}{llrrrrrr}`,
      `\\hline`,
      `Structure & Method / Basis & $E_{\\text{elec}}$ (Ha) & ZPE (Ha) & $H$ (Ha) & $G$ (Ha) & $N_{\\text{imag}}$ & $\\nu_{\\min}$ (cm$^{-1}$) \\\\`,
      `\\hline`,
      ...rows,
      `\\hline`,
      `\\end{tabular}`,
      `\\end{table}`,
      "",
      `\\section*{Cartesian Coordinates (\\AA)}`,
      ...(xyzBlocks.length ? xyzBlocks : ["% No XYZ geometries attached."]),
      "",
      `\\section*{BibTeX References}`,
      `\\begin{verbatim}`,
      bibtex,
      `\\end{verbatim}`,
      "",
    ].join("\n");
  }

  if (format === "text") {
    const header = [
      title.toUpperCase(),
      "=".repeat(title.length),
      "",
      "1. COMPUTATIONAL DETAILS",
      details,
      "",
      `2. SUMMARY OF ENERGIES AND THERMOCHEMISTRY (${Number(temperatureK).toFixed(2)} K)`,
      "Name                 Method/Basis              E_elec(Ha)     ZPE(Ha)       H(Ha)          G(Ha)          Nimag  LowFreq(cm-1)",
      "-".repeat(122),
      ...normalized.map(e =>
        `${e.name.slice(0, 20).padEnd(20)} ${`${e.method}/${e.basis}`.slice(0, 24).padEnd(25)} ` +
        `${fmtOpt(e.energyEh, 6).padStart(14)} ${fmtOpt(e.zpeEh, 6).padStart(13)} ` +
        `${fmtOpt(e.enthalpyEh, 6).padStart(14)} ${fmtOpt(e.gibbsEh, 6).padStart(14)} ` +
        `${(e.imagCount !== null ? String(e.imagCount) : "-").padStart(6)} ` +
        `${(e.lowestFreqCm1 !== null ? e.lowestFreqCm1.toFixed(1) : "-").padStart(13)}`,
      ),
      "",
      "3. CARTESIAN COORDINATES (ANGSTROM)",
      ...normalized.filter(e => e.xyz).flatMap(e => [`--- ${e.name} (q=${e.charge}, mult=${e.multiplicity}) ---`, e.xyz, ""]),
      "4. BIBTEX REFERENCES",
      bibtex,
      "",
    ];
    return header.join("\n");
  }

  // Default: Markdown
  const md = [
    `# ${title}`,
    "",
    `## 1. Computational Details`,
    "",
    details,
    "",
    `## 2. Energy & Thermochemistry Summary (${Number(temperatureK).toFixed(2)} K)`,
    "",
    `| Structure | Method / Basis | E_elec (Ha) | ZPE (Ha) | H (Ha) | G (Ha) | N_imag | Lowest Freq (cm⁻¹) |`,
    `| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |`,
    ...normalized.map(e =>
      `| ${e.name} | ${e.method} / ${e.basis} | ${fmtOpt(e.energyEh, 6)} | ${fmtOpt(e.zpeEh, 6)} | ${fmtOpt(e.enthalpyEh, 6)} | ${fmtOpt(e.gibbsEh, 6)} | ${e.imagCount !== null ? e.imagCount : "—"} | ${e.lowestFreqCm1 !== null ? e.lowestFreqCm1.toFixed(1) : "—"} |`,
    ),
  ];

  if (Array.isArray(kineticsRows) && kineticsRows.length) {
    md.push(
      "",
      `### Eyring Transition-State Kinetics (${Number(temperatureK).toFixed(2)} K)`,
      "",
      `| Pathway | Step | ΔG‡ (kcal/mol) | k(T) (s⁻¹) | t₁/₂ |`,
      `| :--- | :--- | ---: | ---: | ---: |`,
      ...kineticsRows.map(b =>
        `| ${b.pathwayName} | ${b.fromLabel} → ${b.tsLabel} | ${b.barrierKcal.toFixed(2)} | ${b.kinetics.rateConstantPerSec.toExponential(2)} | ${b.kinetics.halfLifeText} |`,
      ),
    );
  }

  md.push("", `## 3. Cartesian Coordinates (Å)`, "");
  for (const e of normalized) {
    if (!e.xyz) continue;
    md.push(`### ${e.name} (Charge = ${e.charge}, Multiplicity = ${e.multiplicity})`, "", "```xyz", e.xyz, "```", "");
  }

  md.push(`## 4. BibTeX References`, "", "```bibtex", bibtex, "```", "");
  return md.join("\n");
}

// ---------------------------------------------------------------------------
// Single-File Project Archive (.gqc.json)
// ---------------------------------------------------------------------------

/** Serialize current workbench state & converged summary into a validated `.gqc.json` string. */
export function exportGqcArchive({
  title = "GenerativeQC Project",
  xyz,
  charge = 0,
  multiplicity = 1,
  method = "pbe",
  basis = "",
  auxiliaryBasis = null,
  scfDensityFitting = false,
  grid = 3,
  result = null,
  reactionProfile = null,
} = {}) {
  const parsed = parseXYZ(String(xyz ?? ""));
  const summary = result && Number.isFinite(result.energy) ? {
    energyEh: result.energy,
    iterations: result.iterations ?? null,
    residual: result.residual ?? null,
    optimized: Boolean(result.optimized),
    wasmSeconds: result.wasmSeconds ?? null,
    forces: Array.isArray(result.forces) ? result.forces.slice(0, parsed.numbers.length * 3) : null,
    dipoleNormDebye: result.properties?.dipoleNormDebye ?? null,
    mullikenCharges: Array.isArray(result.properties?.mullikenCharges) ? result.properties.mullikenCharges : null,
    orbitals: result.orbitals?.channels?.length
      ? {
        canSample: false,
        channels: result.orbitals.channels.map(ch => ({
          occupied: ch.occupied,
          energies: Array.isArray(ch.energies) ? ch.energies.slice(0, 512) : [],
        })),
      }
      : null,
    vibrations: result.vibrations?.modes?.length
      ? {
        temperatureK: result.vibrations.temperatureK,
        stationary: result.vibrations.stationary,
        asymmetry: result.vibrations.asymmetry,
        modes: result.vibrations.modes.map(m => ({
          frequencyCm1: m.frequencyCm1,
          irIntensityKmMol: m.irIntensityKmMol,
          displacements: Array.isArray(m.displacements) ? m.displacements : undefined,
        })),
        thermo: result.vibrations.thermo ?? null,
      }
      : null,
  } : null;

  const doc = {
    format: GQC_ARCHIVE_FORMAT,
    version: GQC_ARCHIVE_VERSION,
    exportedAt: new Date().toISOString(),
    title: String(title || "GenerativeQC Project"),
    molecule: {
      xyz: formatXYZ(parsed.numbers, parsed.coordinates, title),
      numbers: parsed.numbers,
      coordinates: parsed.coordinates,
      charge: Number.isInteger(charge) ? charge : 0,
      multiplicity: Number.isInteger(multiplicity) && multiplicity >= 1 ? multiplicity : 1,
    },
    calculation: {
      method: String(method || "pbe"),
      basis: String(basis || ""),
      auxiliaryBasis: auxiliaryBasis || null,
      scfDensityFitting: Boolean(scfDensityFitting),
      grid: Number.isInteger(grid) ? grid : 3,
    },
    resultSummary: summary,
    ...(reactionProfile ? {reactionProfile} : {}),
  };
  return `${JSON.stringify(doc, null, 2)}\n`;
}

/** Parse and strictly validate an imported `.gqc.json` archive string. */
export function importGqcArchive(jsonText) {
  let doc;
  try {
    doc = JSON.parse(String(jsonText ?? ""));
  } catch (err) {
    throw new Error(`Invalid .gqc.json file: ${err.message}`);
  }
  if (!doc || typeof doc !== "object" || doc.format !== GQC_ARCHIVE_FORMAT) {
    throw new Error("Unrecognized project archive: missing format='generativeqc-project'.");
  }
  if (!Number.isInteger(doc.version) || doc.version < 1 || doc.version > GQC_ARCHIVE_VERSION) {
    throw new Error(`Unsupported .gqc.json archive version: ${doc.version}`);
  }
  const mol = doc.molecule;
  if (!mol || typeof mol !== "object") {
    throw new Error("Invalid .gqc.json archive: missing molecule block.");
  }
  let parsedGeom;
  if (typeof mol.xyz === "string" && mol.xyz.trim()) {
    parsedGeom = parseXYZ(mol.xyz);
  } else if (Array.isArray(mol.numbers) && Array.isArray(mol.coordinates) &&
      mol.coordinates.length === mol.numbers.length * 3 &&
      mol.numbers.every(z => Number.isInteger(z) && z >= 1 && z <= 118) &&
      mol.coordinates.every(Number.isFinite)) {
    parsedGeom = {numbers: mol.numbers.slice(), coordinates: mol.coordinates.slice()};
  } else {
    throw new Error("Invalid .gqc.json archive: missing valid molecule geometry.");
  }
  const charge = Number.isInteger(mol.charge) ? mol.charge : 0;
  const multiplicity = Number.isInteger(mol.multiplicity) && mol.multiplicity >= 1 ? mol.multiplicity : 1;
  const calc = doc.calculation && typeof doc.calculation === "object" ? doc.calculation : {};
  const xyz = typeof mol.xyz === "string" && mol.xyz.trim()
    ? mol.xyz
    : formatXYZ(parsedGeom.numbers, parsedGeom.coordinates, doc.title || "Imported .gqc.json");

  return {
    title: typeof doc.title === "string" ? doc.title : "Imported Project",
    exportedAt: typeof doc.exportedAt === "string" ? doc.exportedAt : null,
    xyz,
    numbers: parsedGeom.numbers,
    coordinates: parsedGeom.coordinates,
    charge,
    multiplicity,
    method: typeof calc.method === "string" && calc.method ? calc.method : "pbe",
    basis: typeof calc.basis === "string" ? calc.basis : "",
    auxiliaryBasis: typeof calc.auxiliaryBasis === "string" ? calc.auxiliaryBasis : null,
    scfDensityFitting: Boolean(calc.scfDensityFitting),
    grid: Number.isInteger(calc.grid) && calc.grid >= 0 && calc.grid <= 9 ? calc.grid : 3,
    resultSummary: doc.resultSummary && typeof doc.resultSummary === "object" ? doc.resultSummary : null,
    reactionProfile: doc.reactionProfile && typeof doc.reactionProfile === "object" ? doc.reactionProfile : null,
  };
}

// ---------------------------------------------------------------------------
// Compressed Shareable URL Fragment (#share=...)
// ---------------------------------------------------------------------------

function bytesToBase64Url(bytes) {
  let binary = "";
  for (let i = 0; i < bytes.length; ++i) binary += String.fromCharCode(bytes[i]);
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

function base64UrlToBytes(text) {
  const padded = text.replace(/-/g, "+").replace(/_/g, "/") + "=".repeat((4 - (text.length % 4)) % 4);
  const binary = atob(padded);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; ++i) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

async function compressDeflateRaw(bytes) {
  if (typeof CompressionStream !== "function") return null;
  try {
    const stream = new CompressionStream("deflate-raw");
    const writer = stream.writable.getWriter();
    writer.write(bytes);
    writer.close();
    const out = await new Response(stream.readable).arrayBuffer();
    return new Uint8Array(out);
  } catch {
    return null;
  }
}

async function decompressDeflateRaw(bytes) {
  if (typeof DecompressionStream !== "function") return null;
  try {
    const stream = new DecompressionStream("deflate-raw");
    const writer = stream.writable.getWriter();
    writer.write(bytes);
    writer.close();
    const out = await new Response(stream.readable).arrayBuffer();
    return new Uint8Array(out);
  } catch {
    return null;
  }
}

/**
 * Encode molecule, settings, and optional computed summary into a compact `#share=...`
 * URL hash using native `CompressionStream("deflate-raw")` with uncompressed fallback.
 * Returns `{ok, hash, length, compressed}` or `{ok: false, reason: "too-large", length, maxLength}`.
 */
export async function encodeCompressedShareHash(state, {maxLength = DEFAULT_SHARE_MAX_LENGTH} = {}) {
  const payload = {
    v: 2,
    x: String(state?.xyz ?? ""),
    q: Number.isInteger(state?.charge) ? state.charge : Number(state?.charge ?? 0) || 0,
    s: Number.isInteger(state?.multiplicity) && state.multiplicity >= 1
      ? state.multiplicity : Math.max(1, Number(state?.multiplicity ?? 1) || 1),
    m: String(state?.method ?? "pbe"),
    b: String(state?.basis ?? ""),
    g: state?.grid !== undefined ? Number(state.grid) : undefined,
  };
  if (state?.summary && typeof state.summary === "object") {
    const sum = {};
    if (Number.isFinite(state.summary.energyEh)) sum.e = Number(state.summary.energyEh.toFixed(9));
    if (Number.isFinite(state.summary.gapEv)) sum.gap = Number(state.summary.gapEv.toFixed(4));
    if (Number.isFinite(state.summary.dipoleDebye)) sum.dip = Number(state.summary.dipoleDebye.toFixed(4));
    if (Number.isInteger(state.summary.imagCount)) sum.ni = state.summary.imagCount;
    if (Number.isFinite(state.summary.gibbsEh)) sum.g = Number(state.summary.gibbsEh.toFixed(7));
    if (Object.keys(sum).length) payload.r = sum;
  }

  const rawBytes = new TextEncoder().encode(JSON.stringify(payload));
  const deflated = await compressDeflateRaw(rawBytes);
  const useCompressed = Boolean(deflated && deflated.byteLength < rawBytes.byteLength);
  const prefix = useCompressed ? "z." : "j.";
  const encoded = bytesToBase64Url(useCompressed ? deflated : rawBytes);
  const hash = `#share=${prefix}${encoded}`;
  if (hash.length > maxLength) {
    return {ok: false, reason: "too-large", length: hash.length, maxLength};
  }
  return {ok: true, hash, length: hash.length, compressed: useCompressed};
}

/** Decode a `#share=...` URL hash fragment back into molecule, settings & summary (or null). */
export async function decodeCompressedShareHash(hash) {
  if (typeof hash !== "string" || !hash.startsWith("#share=")) return null;
  const body = hash.slice(7).trim();
  if (!body || body.length > 16384) return null;
  try {
    let bytes;
    if (body.startsWith("z.")) {
      bytes = await decompressDeflateRaw(base64UrlToBytes(body.slice(2)));
      if (!bytes) return null;
    } else if (body.startsWith("j.")) {
      bytes = base64UrlToBytes(body.slice(2));
    } else {
      bytes = base64UrlToBytes(body);
    }
    const parsed = JSON.parse(new TextDecoder().decode(bytes));
    if (!parsed || parsed.v !== 2 || typeof parsed.x !== "string" || !parsed.x.trim()) return null;
    // Validate geometry parses cleanly before returning.
    parseXYZ(parsed.x);
    const summary = parsed.r && typeof parsed.r === "object" ? {
      energyEh: Number.isFinite(parsed.r.e) ? parsed.r.e : null,
      gapEv: Number.isFinite(parsed.r.gap) ? parsed.r.gap : null,
      dipoleDebye: Number.isFinite(parsed.r.dip) ? parsed.r.dip : null,
      imagCount: Number.isInteger(parsed.r.ni) ? parsed.r.ni : null,
      gibbsEh: Number.isFinite(parsed.r.g) ? parsed.r.g : null,
    } : null;
    return {
      xyz: parsed.x,
      charge: Number.isInteger(parsed.q) ? parsed.q : 0,
      multiplicity: Number.isInteger(parsed.s) && parsed.s >= 1 ? parsed.s : 1,
      method: typeof parsed.m === "string" && parsed.m ? parsed.m : undefined,
      basis: typeof parsed.b === "string" ? parsed.b : undefined,
      grid: Number.isInteger(parsed.g) && parsed.g >= 0 && parsed.g <= 9 ? parsed.g : undefined,
      summary,
    };
  } catch {
    return null;
  }
}
