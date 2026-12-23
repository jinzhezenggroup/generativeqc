import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {
  ECOSYSTEM_CITATIONS,
  PRIMARY_BIBTEX,
  PRIMARY_CITATION,
  PRIMARY_CITATION_TEXT,
  buildCitationLogLines,
  buildCitationMetadata,
  usesBseBasis,
  usesDpa4Method,
  usesHarpMethod,
  usesLibxcMethod,
} from "./citation.mjs";
import {makeJobLog} from "./job-log.mjs";
import {translations} from "./i18n.mjs";

const rootBib = (await readFile(new URL("../../CITATION.bib", import.meta.url), "utf8")).trim();
assert.equal(
  PRIMARY_BIBTEX.trim(),
  rootBib,
  "examples/web/citation.mjs PRIMARY_BIBTEX must stay byte-identical to repository CITATION.bib",
);

assert.equal(PRIMARY_CITATION.eprint, "2611.24744");
assert.match(PRIMARY_CITATION_TEXT, /Xu, S\.; Shen, L\.; Zhai, W\.; Zhu, T\.; Zeng, J\./);
assert.match(PRIMARY_CITATION_TEXT, /2611\.24744/);

assert.equal(usesLibxcMethod("pbe"), false);
assert.equal(usesLibxcMethod("xc_gga_x_pbe+xc_gga_c_pbe"), true);
assert.equal(usesLibxcMethod("rks:xc_hyb_gga_xc_b3lyp"), true);
assert.equal(usesLibxcMethod("libxc:gga_x_pbe+gga_c_pbe"), true);
assert.equal(usesLibxcMethod("libxc-uks:hyb_gga_xc_b3lyp"), true);

assert.equal(usesBseBasis({method: "pbe"}), false);
assert.equal(usesBseBasis({method: "pbe", basisRepresentation: "spherical"}), true);
assert.equal(usesBseBasis({method: "pbe", auxiliaryBasis: "def2-svp-rifit"}), true);
assert.equal(usesHarpMethod("harp"), true);
assert.equal(usesHarpMethod("dpa4-neo-omol25"), false);
assert.equal(usesDpa4Method("dpa4-neo-omol25"), true);
assert.equal(usesDpa4Method("harp"), false);
const harpCitationMeta = buildCitationMetadata({method: "harp"});
assert.equal(harpCitationMeta.related?.length, 1);
assert.equal(harpCitationMeta.related?.[0].component, "HARP (DPA3-EFH)");
assert.ok(ECOSYSTEM_CITATIONS.harp.includes("jinzhezenggroup/HARP"));

const baseMeta = buildCitationMetadata({method: "pbe"});
assert.equal(baseMeta.arxiv, "2611.24744");
assert.equal(baseMeta.bibtex, PRIMARY_BIBTEX);
assert.equal(baseMeta.related, undefined);

const auxOnlyMeta = buildCitationMetadata({method: "ccsd_t", auxiliaryBasis: "def2-svp-rifit"});
assert.equal(auxOnlyMeta.related.length, 1);
assert.equal(auxOnlyMeta.related[0].component, "Basis Set Exchange");

const fullMeta = buildCitationMetadata({
  method: "libxc-uks:hyb_gga_xc_b3lyp",
  basisRepresentation: "spherical",
});
assert.equal(fullMeta.related.length, 2);
assert.equal(fullMeta.related[0].component, "Basis Set Exchange");
assert.equal(fullMeta.related[1].component, "LibXC");

const sampleJob = {
  method: "xc_gga_x_pbe+xc_gga_c_pbe",
  basis: "cc-pVDZ",
  basisRepresentation: "spherical",
  basisVersion: "1",
  charge: 0,
  multiplicity: 1,
  numbers: [1, 1],
  coordinates: [0, 0, 0, 0, 0, 0.74],
  optimize: false,
  withForces: false,
  wasmThreads: 1,
};
const log = makeJobLog(sampleJob, {result: null, duration: 0.1, state: "Failed", error: "test"});
assert.match(log, /Citation\nIf you use GenerativeQC in your research, please cite:/);
assert.match(log, /2611\.24744/);
assert.match(log, /Basis Set Exchange/);
assert.match(log, /LibXC/);
assert.ok(buildCitationLogLines().some(line => line.includes(PRIMARY_CITATION.url)));
assert.ok(ECOSYSTEM_CITATIONS.bse.includes("4814-4820"));
assert.ok(ECOSYSTEM_CITATIONS.libxc.includes("SoftwareX"));

// Verify complete bilingual translations and zero Chinese characters in English mode.
const citationKeys = [
  "citeButton",
  "citeButtonTitle",
  "citationTitle",
  "citationLead",
  "copyCitation",
  "copyBibtex",
  "downloadBibtex",
  "citationBibtexSummary",
  "citationCopied",
  "bibtexCopied",
  "bibtexDownloaded",
  "citationCopyFailed",
  "citationEcosystem",
];
for (const key of citationKeys) {
  assert.ok(translations.zh[key], `Missing zh translation for ${key}`);
  assert.ok(translations.en[key], `Missing en translation for ${key}`);
  assert.doesNotMatch(
    translations.en[key],
    /[\u4e00-\u9fff]/,
    `English translation for ${key} must not contain Chinese characters`,
  );
}

// Verify index.html and CMakeLists.txt wire all citation UI elements and assets.
const indexHtml = await readFile(new URL("./index.html", import.meta.url), "utf8");
for (const id of [
  "open-citation",
  "citation-footer",
  "citation-title",
  "citation-ref",
  "citation-feedback",
  "citation-bibtex-details",
  "citation-bibtex",
  "copy-citation",
  "copy-bibtex",
  "download-bibtex",
]) {
  assert.ok(indexHtml.includes(`id="${id}"`), `index.html missing id="${id}"`);
}
assert.ok(indexHtml.includes(PRIMARY_BIBTEX), "index.html BibTeX block must match CITATION.bib");

const cmake = await readFile(new URL("./CMakeLists.txt", import.meta.url), "utf8");
assert.ok(cmake.includes("citation.mjs"), "examples/web/CMakeLists.txt must package citation.mjs");

console.log("citation-unit-test passed");
