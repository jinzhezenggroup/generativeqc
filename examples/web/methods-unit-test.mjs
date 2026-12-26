import assert from "node:assert/strict";
import {
  buildReactionMethodChoices,
  chooseMethod,
  formatMethodLabel,
  formatReferenceName,
  groupMethods,
  isBuiltinBasisMethod,
  isPureDftMethod,
  matchesMethodFilter,
  methodCategory,
  organizeMethods,
  recommendedAuxiliaryBasis,
  shouldDefaultScfDf,
  supportsScfDf,
} from "./methods.mjs";
import {
  boundCompositeBasis,
  buildBasisChoices,
  extendedBuiltinBases,
  inferBasisRepresentation,
  isAuxiliaryBasis,
  isExternalBasisChoice,
  needsExtendedBasisFallback,
  parseBasis,
  packBasis,
  validateBasisElementCoverage,
} from "./basis.mjs";
import {readFileSync} from "node:fs";
import {createHash} from "node:crypto";
import {fileURLToPath} from "node:url";
import path from "node:path";
import {makeJobLog} from "./job-log.mjs";
import {translations} from "./i18n.mjs";

// 1. groupMethods prefers runnable CPU entries over unavailable ones, and plain selectors over libxc ties.
const grouped = groupMethods([
  {name: "pbe-rks", cpu: true, cuda: false, dft: true, forces: true, basis: "", reason: ""},
  {name: "libxc:pbe", cpu: true, cuda: false, dft: true, forces: true, basis: "", reason: ""},
  {name: "libxc:custom_fn", cpu: true, cuda: false, dft: true, forces: true, basis: "", reason: ""},
  {name: "custom_fn-rks", cpu: false, cuda: false, dft: true, forces: false, basis: "", reason: "unavailable"},
  {name: "b3lyp-rks", cpu: true, cuda: false, dft: true, forces: true, basis: "", reason: ""},
  {name: "r2scan-rks", cpu: true, cuda: false, dft: true, forces: true, basis: "", reason: ""},
  {name: "gqc-rxn-3c-rks", cpu: true, cuda: true, dft: true, forces: true, basis: "ma-def2-SVP-pol", reason: ""},
  {name: "gqc-rxn-3c-uks", cpu: true, cuda: true, dft: true, forces: true, basis: "ma-def2-SVP-pol", reason: ""},
  {name: "harp", cpu: true, cuda: false, dft: false, forces: true, basis: "", reason: "", mlip: true},
  {name: "wb97x-v-rks", cpu: true, cuda: false, dft: true, forces: true, basis: "", reason: ""},
  {name: "libxc:gga_x_pbe", cpu: true, cuda: false, dft: true, forces: true, basis: "", reason: ""},
  {name: "libxc:hyb_gga_xc_b3lyp", cpu: true, cuda: false, dft: true, forces: true, basis: "", reason: ""},
  {name: "rccsd(t)", cpu: true, cuda: false, dft: false, forces: true, basis: "", reason: ""},
  {name: "mp2", cpu: true, cuda: false, dft: false, forces: true, basis: "", reason: ""},
  {name: "rccsd", cpu: true, cuda: false, dft: false, forces: true, basis: "", reason: ""},
  {name: "rhf", cpu: true, cuda: false, dft: false, forces: true, basis: "", reason: ""},
  {name: "gfn2-xtb", cpu: true, cuda: false, dft: false, forces: true, basis: "", reason: ""},
  {name: "gfn1-xtb", cpu: true, cuda: false, dft: false, forces: true, basis: "", reason: ""},
  {name: "df-rccsd(t)", cpu: true, cuda: false, dft: false, forces: true, basis: "", reason: "", auxiliary: true},
]);

assert.equal(chooseMethod(grouped.get("pbe"), 1).name, "pbe-rks");
assert.equal(chooseMethod(grouped.get("custom_fn"), 1).name, "libxc:custom_fn");
assert.equal(chooseMethod(grouped.get("custom_fn"), 1).cpu, true);

// 2. Scientific typography and built-in basis classification.
assert.equal(formatMethodLabel("r2scan"), "r²SCAN");
assert.equal(formatMethodLabel("r2scan-3c"), "r²SCAN-3c");
assert.equal(formatMethodLabel("gqc-rxn-3c"), "GQC-Rxn-3c");
assert.equal(formatMethodLabel("harp"), "HARP (DPA3-EFH)");
assert.equal(formatMethodLabel("wb97x-v"), "ωB97X-V");
assert.equal(formatMethodLabel("gfn1-xtb"), "GFN1-xTB");
assert.equal(formatMethodLabel("gfn2-xtb"), "GFN2-xTB");
assert.equal(formatReferenceName("wb97x-v-rks"), "ωB97X-V-RKS");
assert.equal(formatReferenceName("r2scan-3c-uks"), "r²SCAN-3c-UKS");
assert.equal(formatReferenceName("gqc-rxn-3c-rks"), "GQC-Rxn-3c-RKS");
assert.equal(formatReferenceName("gqc-rxn-3c-uks"), "GQC-Rxn-3c-UKS");
assert.equal(formatReferenceName("gfn1-xtb"), "GFN1-xTB");

assert.equal(isBuiltinBasisMethod("gfn2-xtb"), true);
assert.equal(isBuiltinBasisMethod("gfn1-xtb"), true);
assert.equal(isBuiltinBasisMethod(grouped.get("gfn1-xtb")), true);
assert.equal(isBuiltinBasisMethod("pbe"), false);
assert.equal(supportsScfDf(grouped.get("gfn1-xtb"), chooseMethod(grouped.get("gfn1-xtb"), 1)), false);
assert.equal(supportsScfDf(grouped.get("pbe"), chooseMethod(grouped.get("pbe"), 1)), true);

// 3. Curated Original & Featured ordering and LibXC single-component separation.
const organized = organizeMethods(grouped, 1, "", "zh");
assert.deepEqual(
  organized.buckets.original.map(item => item.group.id),
  ["gqc-rxn-3c", "harp"],
);
assert.equal(methodCategory(grouped.get("gqc-rxn-3c"), chooseMethod(grouped.get("gqc-rxn-3c"), 1)), "original");
assert.equal(methodCategory(grouped.get("harp"), chooseMethod(grouped.get("harp"), 1)), "original");
assert.equal(isBuiltinBasisMethod("harp"), true);
assert.equal(chooseMethod(grouped.get("gqc-rxn-3c"), 1).name, "gqc-rxn-3c-rks");
assert.equal(chooseMethod(grouped.get("gqc-rxn-3c"), 1).basis, "ma-def2-SVP-pol");
assert.equal(chooseMethod(grouped.get("gqc-rxn-3c"), 2).name, "gqc-rxn-3c-uks");
assert.equal(supportsScfDf(grouped.get("gqc-rxn-3c"), chooseMethod(grouped.get("gqc-rxn-3c"), 1)), true);
assert.equal(shouldDefaultScfDf(grouped.get("gqc-rxn-3c"), chooseMethod(grouped.get("gqc-rxn-3c"), 1), "ma-def2-SVP-pol"), true);
assert.equal(isPureDftMethod(grouped.get("gqc-rxn-3c")), false);
assert.equal(recommendedAuxiliaryBasis(grouped.get("gqc-rxn-3c"), "ma-def2-SVP-pol"), "def2-universal-jkfit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("gqc-rxn-3c"), "ma-def2-SVP-pol", {maxAtomicNumber: 53}), "def2-svp-rifit");
assert.deepEqual(
  organized.buckets.featured.map(item => item.group.id),
  ["pbe", "b3lyp", "r2scan", "hf", "mp2", "ccsd", "ccsd(t)", "df-ccsd(t)", "gfn2-xtb", "gfn1-xtb"],
);
assert.equal(methodCategory(grouped.get("gga_x_pbe"), chooseMethod(grouped.get("gga_x_pbe"), 1)), "libxcComponent");
assert.equal(methodCategory(grouped.get("hyb_gga_xc_b3lyp"), chooseMethod(grouped.get("hyb_gga_xc_b3lyp"), 1)), "libxc");
assert.deepEqual(organized.buckets.libxc.map(item => item.group.id), ["custom_fn", "hyb_gga_xc_b3lyp"]);
assert.deepEqual(organized.buckets.libxcComponent.map(item => item.group.id), ["gga_x_pbe"]);

// 4. Multi-token and Unicode-normalized filtering.
assert.equal(matchesMethodFilter(grouped.get("r2scan"), chooseMethod(grouped.get("r2scan"), 1), "r2scan"), true);
assert.equal(matchesMethodFilter(grouped.get("wb97x-v"), chooseMethod(grouped.get("wb97x-v"), 1), "wb97 v"), true);
assert.equal(matchesMethodFilter(grouped.get("hf"), chooseMethod(grouped.get("hf"), 1), "hartree fock"), true);
const filtered = organizeMethods(grouped, 1, "wb97 v", "en");
assert.equal(filtered.matchCount, 1);
assert.equal(filtered.buckets.dft[0].group.id, "wb97x-v");
const empty = organizeMethods(grouped, 1, "does_not_exist", "en");
assert.equal(empty.matchCount, 0);
assert.ok(empty.totalRunnable > 0);

// 5. Orbital basis deduplication and auxiliary basis exclusion.
assert.equal(isAuxiliaryBasis("def2-svp-rifit"), true);
assert.equal(isAuxiliaryBasis("cc-pvtz-jkfit"), true);
assert.equal(isAuxiliaryBasis("def2-universal-jfit"), true);
assert.equal(isAuxiliaryBasis("cc-pvdz-f12-optri"), true);
assert.equal(isAuxiliaryBasis("cc-pvdz"), false);

const expandedBuiltins = ["sto-3g", "def2-svp", "def2-svp-rifit", "cc-pvdz", "cc-pvtz", "def2-tzvpp", "6-31g", "cc-pvtz-jkfit"];
const choices = buildBasisChoices(expandedBuiltins, true);
assert.equal(new Set(choices).size, choices.length, "basis choices must not contain duplicates");
assert.ok(!choices.includes("def2-svp-rifit"));
assert.ok(!choices.includes("cc-pvtz-jkfit"));
assert.ok(choices.includes("6-31g-d"));
assert.ok(choices.includes("6-31g-dp"));
assert.equal(choices.at(-1), "local-bse");
assert.equal(isExternalBasisChoice("cc-pvdz", expandedBuiltins), false);
assert.equal(isExternalBasisChoice("6-31g-dp", expandedBuiltins), true);
assert.equal(isExternalBasisChoice("local-bse", expandedBuiltins), true);

// 6. Smart default RI/DF & auxiliary basis recommendation.
assert.equal(isPureDftMethod(grouped.get("pbe")), true);
assert.equal(isPureDftMethod(grouped.get("r2scan")), true);
assert.equal(isPureDftMethod("m06-l"), true);
assert.equal(isPureDftMethod(grouped.get("b3lyp")), false);
assert.equal(isPureDftMethod(grouped.get("wb97x-v")), false);
assert.equal(isPureDftMethod("m06-2x"), false);
assert.equal(isPureDftMethod("pbe0"), false);
assert.equal(isPureDftMethod("b2plyp"), false);
assert.equal(isPureDftMethod("b2gpplyp"), false);
assert.equal(isPureDftMethod("dsdblyp"), false);
assert.equal(isPureDftMethod("dsdpbep86"), false);
assert.equal(isPureDftMethod("pbe0-dh"), false);
assert.equal(isPureDftMethod("r2scan0-dh"), false);
assert.equal(isPureDftMethod("r2scan+rvv10"), true);
assert.equal(isPureDftMethod(grouped.get("hf")), false);

// Minimal bases stay on Direct; non-minimal bases default to RI/DF for SCF methods.
assert.equal(shouldDefaultScfDf(grouped.get("pbe"), chooseMethod(grouped.get("pbe"), 1), "sto-3g"), false);
assert.equal(shouldDefaultScfDf(grouped.get("pbe"), chooseMethod(grouped.get("pbe"), 1), "3-21g"), false);
assert.equal(shouldDefaultScfDf(grouped.get("pbe"), chooseMethod(grouped.get("pbe"), 1), "def2-svp"), true);
assert.equal(shouldDefaultScfDf(grouped.get("b3lyp"), chooseMethod(grouped.get("b3lyp"), 1), "6-31g-dp"), true);
assert.equal(shouldDefaultScfDf(grouped.get("hf"), chooseMethod(grouped.get("hf"), 1), "cc-pvdz"), true);
assert.equal(shouldDefaultScfDf(grouped.get("mp2"), chooseMethod(grouped.get("mp2"), 1), "def2-svp"), false);
assert.equal(shouldDefaultScfDf(grouped.get("gfn2-xtb"), chooseMethod(grouped.get("gfn2-xtb"), 1), "def2-svp"), false);

// Lightweight def2-universal-jfit/jkfit for H–Kr (Z <= 36), -rifit fallback for Z > 36 and correlation DF-CCSD(T).
assert.equal(recommendedAuxiliaryBasis(grouped.get("pbe"), "def2-svp"), "def2-universal-jfit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("r2scan"), "def2-tzvp"), "def2-universal-jfit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("b3lyp"), "6-31g-dp"), "def2-universal-jkfit");
assert.equal(recommendedAuxiliaryBasis("b2plyp", "def2-svp"), "def2-universal-jkfit");
assert.equal(recommendedAuxiliaryBasis("b2gpplyp", "def2-svp"), "def2-universal-jkfit");
assert.equal(recommendedAuxiliaryBasis("dsdblyp", "def2-svp"), "def2-universal-jkfit");
assert.equal(recommendedAuxiliaryBasis("dsdpbep86", "def2-svp"), "def2-universal-jkfit");
assert.equal(recommendedAuxiliaryBasis("pbe0-dh", "def2-svp"), "def2-universal-jkfit");
assert.equal(recommendedAuxiliaryBasis("r2scan0-dh", "def2-svp"), "def2-universal-jkfit");
assert.equal(recommendedAuxiliaryBasis("r2scan+rvv10", "def2-svp"), "def2-universal-jfit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("hf"), "cc-pvdz"), "def2-universal-jkfit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("pbe"), "def2-svp", {maxAtomicNumber: 26}), "def2-universal-jfit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("pbe"), "def2-tzvp", {maxAtomicNumber: 26}), "def2-universal-jfit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("hf"), "def2-svp", {maxAtomicNumber: 26}), "def2-universal-jkfit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("pbe"), "def2-svp", {maxAtomicNumber: 46}), "def2-svp-rifit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("pbe"), "def2-tzvp", {maxAtomicNumber: 46}), "def2-tzvp-rifit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("df-ccsd(t)"), "sto-3g", {correlation: true}), "def2-svp-rifit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("df-ccsd(t)"), "def2-tzvp", {correlation: true}), "def2-tzvp-rifit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("df-ccsd(t)"), "cc-pvdz", {correlation: true}), "cc-pvdz-rifit");

// Job log reports RI/DF auxiliary basis, accuracy preset, two-stage xTB pre-opt, and startup telemetry clearly.
const sampleLog = makeJobLog({
  method: "pbe-rks",
  basis: "def2-svp",
  charge: 0,
  multiplicity: 1,
  numbers: [1, 1],
  coordinates: [0, 0, 0, 0, 0, 0.74],
  optimize: true,
  withForces: false,
  accuracyPreset: "medium",
  auxiliaryBasis: "def2-universal-jfit",
  scfDensityFitting: true,
  scfDensityFittingAvailable: true,
  wasmThreads: 4,
  startupTelemetry: {downloadMs: 12, compileMs: 140, instantiateMs: 35, cacheHit: true, cachedParts: 4, totalParts: 4, threaded: true, threadCount: 4, moduleReused: false},
}, {
  duration: 0.2,
  state: "Converged",
  result: {
    energy: -1.16,
    iterations: 2,
    residual: 1e-5,
    optimized: true,
    coordinates: [0, 0, 0, 0, 0, 0.74],
    forces: null,
    wasmSeconds: 0.15,
    diagnostics: {
      electronicIterations: 6,
      geometryEvaluations: [[-1.15, 1e-2], [-1.16, 1e-5]],
      xtbPreOpt: {status: "completed", steps: 5, maxForce: 4e-4, seconds: 0.02},
    },
  },
});
assert.match(sampleLog, /Accuracy preset: MEDIUM/);
assert.match(sampleLog, /SCF density fitting auxiliary basis: def2-universal-jfit \(RI\/DF active\)/);
assert.match(sampleLog, /WASM startup telemetry: download 12 ms, compile 140 ms, instantiate 35 ms, cache hit: yes \(4\/4 shards\)/);
assert.match(sampleLog, /Stage 1 GFN2-xTB pre-optimization: completed in 5 steps/);

// 7. Bilingual i18n parity check (zero missing keys and zero Chinese characters in English strings).
const zhKeys = Object.keys(translations.zh).sort();
const enKeys = Object.keys(translations.en).sort();
assert.deepEqual(enKeys, zhKeys, "zh and en translation key sets must match");
for (const [key, value] of Object.entries(translations.en)) {
  if (key === "langButton") continue;
  assert.doesNotMatch(value, /[\u4e00-\u9fff]/, `English i18n key ${key} leaked Chinese text: ${value}`);
}

// 8. Transition-metal / H–Kr (Z=1..36) basis fallback, provenance SHA-256, and localized element-coverage guard.
{
  const basisDir = path.join(path.dirname(fileURLToPath(import.meta.url)), "basis-data");
  const provenance = JSON.parse(readFileSync(path.join(basisDir, "provenance.json"), "utf8"));
  assert.ok(provenance.length >= 15);
  for (const entry of provenance) {
    const raw = readFileSync(path.join(basisDir, `${entry.id}.json`));
    const actualSha = createHash("sha256").update(raw).digest("hex");
    assert.equal(actualSha, entry.assetSha256, `provenance assetSha256 mismatch for ${entry.id}.json`);
  }
  const ferroceneNums = [26, ...Array(10).fill(6), ...Array(10).fill(1)];
  for (const bid of ["def2-svp", "def2-tzvp", "sto-3g", "def2-tzvpp", "def2-universal-jfit", "def2-universal-jkfit"]) {
    const parsed = parseBasis(readFileSync(path.join(basisDir, `${bid}.json`), "utf8"), bid);
    assert.equal(parsed.elements.size, 36, `${bid}.json must cover Z=1..36`);
    assert.ok(parsed.elements.has(26), `${bid}.json must include Fe (Z=26)`);
    assert.equal(parsed.representation, "spherical", `${bid}.json must be pure spherical`);
    const packed = packBasis(parsed, ferroceneNums);
    assert.ok(packed.data.length > 0);
  }
  assert.equal(extendedBuiltinBases.has("def2-svp"), true);
  assert.equal(needsExtendedBasisFallback("def2-svp", ["sto-3g", "def2-svp"], [1, 8]), false);
  assert.equal(needsExtendedBasisFallback("def2-svp", ["sto-3g", "def2-svp"], ferroceneNums), true);
  assert.equal(needsExtendedBasisFallback("sto-3g", ["sto-3g", "def2-svp"], ferroceneNums), true);
  assert.equal(needsExtendedBasisFallback("def2-tzvpp", ["sto-3g", "def2-svp"], ferroceneNums), false);

  // Valid ferrocene routes pass validation.
  assert.equal(validateBasisElementCoverage({methodId: "pbe-rks", basisId: "def2-svp", numbers: ferroceneNums, lang: "zh"}), null);
  assert.equal(validateBasisElementCoverage({methodId: "pbe-rks", basisId: "sto-3g", numbers: ferroceneNums, lang: "en"}), null);
  assert.equal(validateBasisElementCoverage({methodId: "gfn2-xtb", numbers: ferroceneNums, isBuiltinMethod: true, lang: "zh"}), null);

  // r2SCAN-3c (bound def2-mTZVPP, H–Ar only) rejects Fe with clear localized message (never raw "invalid argument").
  const r2ErrZh = validateBasisElementCoverage({
    methodId: "r2scan-3c-rks", methodFixedBasis: "def2-mTZVPP", basisId: "def2-mtzvpp", numbers: ferroceneNums, lang: "zh",
  });
  const r2ErrEn = validateBasisElementCoverage({
    methodId: "r2scan-3c-rks", methodFixedBasis: "def2-mTZVPP", basisId: "def2-mtzvpp", numbers: ferroceneNums, lang: "en",
  });
  assert.match(r2ErrZh, /Fe \(Z=26\)/);
  assert.match(r2ErrZh, /def2-SVP/);
  assert.match(r2ErrEn, /Fe \(Z=26\)/);
  assert.doesNotMatch(r2ErrEn, /[\u4e00-\u9fff]/);

  // H–Ar-only external basis (6-31G*) rejects Fe with clear localized alternatives.
  const b631gd = parseBasis(readFileSync(path.join(basisDir, "6-31g-d.json"), "utf8"), "6-31G(d)");
  const popleErrEn = validateBasisElementCoverage({
    methodId: "b3lyp-rks", basisId: "6-31g-d", basisLabel: "6-31G(d)", numbers: ferroceneNums, parsedBasis: b631gd, lang: "en",
  });
  assert.match(popleErrEn, /6-31G\(d\)/);
  assert.match(popleErrEn, /Fe \(Z=26\)/);
  assert.match(popleErrEn, /def2-SVP/);
  assert.doesNotMatch(popleErrEn, /[\u4e00-\u9fff]/);

  // Heavy element Au (Z=79) fails clearly on def2-SVP, succeeds on GFN2-xTB and DPA4-OMol25.
  const auErrZh = validateBasisElementCoverage({methodId: "pbe-rks", basisId: "def2-svp", numbers: [79, 1], lang: "zh"});
  const auErrEn = validateBasisElementCoverage({methodId: "pbe-rks", basisId: "def2-svp", numbers: [79, 1], lang: "en"});
  assert.match(auErrZh, /Au \(Z=79\)/);
  assert.match(auErrZh, /GFN2-xTB/);
  assert.match(auErrEn, /Au \(Z=79\)/);
  assert.doesNotMatch(auErrEn, /[\u4e00-\u9fff]/);
  assert.equal(validateBasisElementCoverage({methodId: "gfn2-xtb", numbers: [79, 1], isBuiltinMethod: true, lang: "en"}), null);
  assert.equal(validateBasisElementCoverage({methodId: "dpa4-neo-omol25", numbers: [92, 8], isBuiltinMethod: true, lang: "en"}), null);
  const uXtbErr = validateBasisElementCoverage({methodId: "gfn2-xtb", numbers: [92, 8], isBuiltinMethod: true, lang: "en"});
  assert.match(uXtbErr, /U \(Z=92\)/);

  // GQC-Rxn-3c (bound ma-def2-SVP-pol + def2-ECP) covers all 72 elements H–La and Hf–Rn,
  // while rejecting 4f lanthanides Ce–Lu (Z=58–71) and Z > 86 with localized guidance.
  assert.equal(boundCompositeBasis("r2scan-3c-rks"), "def2-mTZVPP");
  assert.equal(boundCompositeBasis("gqc-rxn-3c"), "ma-def2-SVP-pol");
  assert.equal(boundCompositeBasis("gqc-rxn-3c-rks"), "ma-def2-SVP-pol");
  assert.equal(boundCompositeBasis("gqc-rxn-3c-uks"), "ma-def2-SVP-pol");
  assert.equal(boundCompositeBasis("gqc-rxn-3c-elec-rks"), "");
  assert.equal(boundCompositeBasis("gqc-rxn-3c-elec-uks"), "");
  assert.equal(validateBasisElementCoverage({methodId: "gqc-rxn-3c-rks", methodFixedBasis: boundCompositeBasis("gqc-rxn-3c-rks"), numbers: ferroceneNums, lang: "en"}), null);
  assert.equal(validateBasisElementCoverage({methodId: "gqc-rxn-3c-rks", methodFixedBasis: boundCompositeBasis("gqc-rxn-3c-rks"), numbers: [53, 1], lang: "zh"}), null);
  assert.equal(validateBasisElementCoverage({methodId: "gqc-rxn-3c-rks", methodFixedBasis: boundCompositeBasis("gqc-rxn-3c-rks"), numbers: [79, 1], lang: "en"}), null);
  const ceGqcZh = validateBasisElementCoverage({methodId: "gqc-rxn-3c-rks", methodFixedBasis: boundCompositeBasis("gqc-rxn-3c-rks"), numbers: [58, 1], lang: "zh"});
  const ceGqcEn = validateBasisElementCoverage({methodId: "gqc-rxn-3c-rks", methodFixedBasis: boundCompositeBasis("gqc-rxn-3c-rks"), numbers: [58, 1], lang: "en"});
  assert.match(ceGqcZh, /Ce \(Z=58\)/);
  assert.match(ceGqcEn, /Ce \(Z=58\)/);
  assert.doesNotMatch(ceGqcEn, /[\u4e00-\u9fff]/);
}

// 9. Reaction-path (CI-NEB / IRC) method choices include ALL force-capable methods without
//    requiring pre-selection on the main workbench dropdown, while excluding energy-only methods.
{
  const rxnCatalog = groupMethods([
    {name: "harp", dft: false, cpu: true, cuda: false, forces: true, mlip: true, basis: "", auxiliary: false, reason: ""},
    {name: "dpa4-neo-omol25", dft: false, cpu: true, cuda: false, forces: true, mlip: true, basis: "", auxiliary: false, reason: ""},
    {name: "gfn2-xtb", dft: false, cpu: true, cuda: false, forces: true, basis: "", auxiliary: false, reason: ""},
    {name: "gfn1-xtb", dft: false, cpu: true, cuda: false, forces: true, basis: "", auxiliary: false, reason: ""},
    {name: "gqc-rxn-3c-rks", dft: true, cpu: true, cuda: false, forces: true, basis: "ma-def2-svp-pol", auxiliary: false, reason: ""},
    {name: "pbe-rks", dft: true, cpu: true, cuda: false, forces: true, basis: "def2-svp", auxiliary: false, reason: ""},
    {name: "b3lyp-rks", dft: true, cpu: true, cuda: false, forces: true, basis: "def2-svp", auxiliary: false, reason: ""},
    {name: "rhf", dft: false, cpu: true, cuda: false, forces: true, basis: "def2-svp", auxiliary: false, reason: ""},
    {name: "ccsd(t)", dft: false, cpu: true, cuda: false, forces: false, basis: "def2-svp", auxiliary: false, reason: ""},
    {name: "libxc:gga_x_pbe+gga_c_lyp", dft: true, cpu: true, cuda: false, forces: true, basis: "def2-svp", auxiliary: false, reason: ""},
  ]);

  // AI Copilot requesting 'dpa4-neo-omol25' or 'b3lyp' directly while active method is 'pbe'.
  const resDpa4 = buildReactionMethodChoices(rxnCatalog, 1, {
    activeMethodId: "pbe",
    preferredMethodId: "dpa4-neo-omol25",
    formatActiveLabel: l => `Active (${l})`,
  });
  assert.equal(resDpa4.selectedValue, "dpa4-neo-omol25");
  const ids = resDpa4.flat.map(c => c.value);
  assert.equal(new Set(ids).size, ids.length, "reaction choices must be deduplicated");
  assert.ok(ids.includes("harp") && ids.includes("gfn2-xtb") && ids.includes("gfn1-xtb"));
  assert.ok(ids.includes("pbe") && ids.includes("b3lyp") && ids.includes("gqc-rxn-3c") && ids.includes("hf"));
  assert.ok(ids.includes("gga_x_pbe+gga_c_lyp"), "force-capable LibXC functionals must be selectable");
  assert.ok(!ids.includes("ccsd(t)"), "energy-only methods without forces must be excluded");
  assert.equal(resDpa4.sections[0].key, "recommended");
  assert.deepEqual(
    resDpa4.sections[0].items.slice(0, 4).map(i => i.value),
    ["harp", "gqc-rxn-3c", "gfn2-xtb", "gfn1-xtb"],
    "recommended reaction methods must prioritize HARP and GQC-Rxn-3c alongside xTB",
  );
  assert.equal(resDpa4.sections[0].items.find(i => i.value === "pbe")?.label, "Active (PBE)");

  // Requesting an energy-only method falls back cleanly instead of selecting it.
  const resEnergyOnly = buildReactionMethodChoices(rxnCatalog, 1, {
    activeMethodId: "pbe",
    preferredMethodId: "ccsd(t)",
  });
  assert.equal(resEnergyOnly.selectedValue, "pbe");

  // Requesting 'b3lyp' directly when active method is 'gfn2-xtb' selects 'b3lyp'.
  const resB3lyp = buildReactionMethodChoices(rxnCatalog, 1, {
    activeMethodId: "gfn2-xtb",
    preferredMethodId: "b3lyp",
  });
  assert.equal(resB3lyp.selectedValue, "b3lyp");

  // Without an explicit user override (previousMethodId=""), switching the active
  // workbench method to 'gfn2-xtb' selects 'gfn2-xtb' rather than pinning an earlier MLIP.
  const resAfterMlipSwitch = buildReactionMethodChoices(rxnCatalog, 1, {
    activeMethodId: "gfn2-xtb",
    preferredMethodId: "",
    previousMethodId: "",
  });
  assert.equal(resAfterMlipSwitch.selectedValue, "gfn2-xtb");

  // With an explicit user override in the reaction dropdown (previousMethodId='b3lyp'),
  // background label refreshes preserve the explicit selection.
  const resExplicitOverride = buildReactionMethodChoices(rxnCatalog, 1, {
    activeMethodId: "gfn2-xtb",
    preferredMethodId: "",
    previousMethodId: "b3lyp",
  });
  assert.equal(resExplicitOverride.selectedValue, "b3lyp");
}

// 10. CASSCF, ROHF/ROKS, broken-symmetry singlet, CC DF toggle, and Part 1 basis sets.
{
  const cat = groupMethods([
    {name: "rhf", dft: false, cpu: true, cuda: false, forces: true, basis: "", auxiliary: false, reason: ""},
    {name: "uhf", dft: false, cpu: true, cuda: false, forces: true, basis: "", auxiliary: false, reason: ""},
    {name: "b3lyp-rks", dft: true, cpu: true, cuda: false, forces: true, basis: "", auxiliary: false, reason: ""},
    {name: "b3lyp-uks", dft: true, cpu: true, cuda: false, forces: true, basis: "", auxiliary: false, reason: ""},
    {name: "rccsd", dft: false, cpu: true, cuda: false, forces: false, basis: "", auxiliary: false, reason: ""},
    {name: "uccsd", dft: false, cpu: true, cuda: false, forces: false, basis: "", auxiliary: false, reason: ""},
    {name: "df-rccsd(t)", dft: false, cpu: true, cuda: false, forces: false, basis: "", auxiliary: true, reason: ""},
    {name: "casscf", dft: false, cpu: true, cuda: false, forces: true, basis: "", auxiliary: false, reason: ""},
  ]);
  // Broken-symmetry singlet selects unrestricted variant for HF/DFT.
  assert.equal(chooseMethod(cat.get("hf"), 1, "unrestricted")?.name, "uhf");
  assert.equal(chooseMethod(cat.get("b3lyp"), 1, "unrestricted")?.name, "b3lyp-uks");
  // Restricted-only DF-CCSD(T) must not fall back to restricted for triplets in unrestricted mode.
  assert.equal(chooseMethod(cat.get("df-ccsd(t)"), 3, "unrestricted"), undefined);
  assert.equal(chooseMethod(cat.get("df-ccsd(t)"), 1, "unrestricted")?.name, "df-rccsd(t)");
  // Restricted open-shell selects open-shell mean-field variants for multiplicity > 1.
  assert.equal(chooseMethod(cat.get("hf"), 3, "restricted_open")?.name, "uhf");
  assert.equal(chooseMethod(cat.get("b3lyp"), 3, "restricted_open")?.name, "b3lyp-uks");
  assert.equal(chooseMethod(cat.get("ccsd"), 3, "restricted_open"), undefined);
  // CASSCF and open-shell UCCSD support optional RI/DF fitting; conventional RCCSD does not.
  assert.equal(chooseMethod(cat.get("casscf"), 1, "auto")?.name, "casscf");
  assert.equal(supportsScfDf(cat.get("casscf"), cat.get("casscf").any), true);
  assert.equal(supportsScfDf(cat.get("ccsd"), cat.get("ccsd").unrestricted), true);
  assert.equal(supportsScfDf(cat.get("ccsd"), cat.get("ccsd").restricted), false);
  // Zero-primitive pruning in packBasis preserves exact contraction count while shrinking general contractions.
  const basisDir = path.join(path.dirname(fileURLToPath(import.meta.url)), "basis-data");
  // Mixed-file preset 6-311++G** preserves per-element spherical/Cartesian inference without override.
  const p6311 = parseBasis(readFileSync(path.join(basisDir, "6-311++g-dp.json"), "utf8"), "6-311++g-dp");
  assert.equal(p6311.representation, null);
  assert.equal(inferBasisRepresentation(p6311, [6, 1]), "spherical");
  assert.equal(inferBasisRepresentation(p6311, [16]), "cartesian");
  assert.equal(inferBasisRepresentation(p6311, [6, 16]), null);
  assert.equal(packBasis(p6311, [16], "").representation, "cartesian");
  for (const [bid, nums, rep] of [
    ["6-31+g-d", [6, 1], "cartesian"],
    ["6-311++g-dp", [19], "spherical"],
    ["aug-cc-pvdz", [35], "spherical"],
    ["aug-cc-pvtz", [9], "spherical"],
    ["aug-cc-pvqz", [10], "spherical"],
  ]) {
    const parsed = parseBasis(readFileSync(path.join(basisDir, `${bid}.json`), "utf8"), bid);
    const packed = packBasis(parsed, nums, rep);
    assert.ok(packed.data.length > 0, `${bid} must pack ${nums}`);
  }
}

console.log("Web method & basis selector unit tests passed.");
