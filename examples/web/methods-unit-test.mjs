import assert from "node:assert/strict";
import {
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
import {buildBasisChoices, isAuxiliaryBasis, isExternalBasisChoice} from "./basis.mjs";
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
assert.equal(formatMethodLabel("wb97x-v"), "ωB97X-V");
assert.equal(formatMethodLabel("gfn1-xtb"), "GFN1-xTB");
assert.equal(formatMethodLabel("gfn2-xtb"), "GFN2-xTB");
assert.equal(formatReferenceName("wb97x-v-rks"), "ωB97X-V-RKS");
assert.equal(formatReferenceName("r2scan-3c-uks"), "r²SCAN-3c-UKS");
assert.equal(formatReferenceName("gfn1-xtb"), "GFN1-xTB");

assert.equal(isBuiltinBasisMethod("gfn2-xtb"), true);
assert.equal(isBuiltinBasisMethod("gfn1-xtb"), true);
assert.equal(isBuiltinBasisMethod(grouped.get("gfn1-xtb")), true);
assert.equal(isBuiltinBasisMethod("pbe"), false);
assert.equal(supportsScfDf(grouped.get("gfn1-xtb"), chooseMethod(grouped.get("gfn1-xtb"), 1)), false);
assert.equal(supportsScfDf(grouped.get("pbe"), chooseMethod(grouped.get("pbe"), 1)), true);

// 3. Curated Featured ordering and LibXC single-component separation.
const organized = organizeMethods(grouped, 1, "", "zh");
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

// Lightweight def2-universal-jfit/jkfit for H–Ar, -rifit fallback for Z > 18 and correlation DF-CCSD(T).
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
assert.equal(recommendedAuxiliaryBasis(grouped.get("pbe"), "def2-svp", {maxAtomicNumber: 26}), "def2-svp-rifit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("pbe"), "def2-tzvp", {maxAtomicNumber: 26}), "def2-tzvp-rifit");
assert.equal(recommendedAuxiliaryBasis(grouped.get("hf"), "cc-pvdz", {maxAtomicNumber: 26}), "cc-pvdz-rifit");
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

console.log("Web method & basis selector unit tests passed.");
