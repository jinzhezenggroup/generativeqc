import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import path from "node:path";
import {fileURLToPath} from "node:url";

import {
  HARTREE_TO_KCAL_MOL,
  MAX_TRAJECTORY_FRAMES,
  createTrajectoryPlayer,
  extractEnergyFromComment,
  extractMaxForceFromComment,
  formatMultiFrameXYZ,
  normalizeTrajectoryFrames,
  parseMultiFrameXYZ,
  relativeEnergyKcalMol,
} from "./trajectory.mjs";
import {
  VIEW_BACKGROUNDS,
  VIEW_STYLES,
  annotationKey,
  atomStyleSpec,
  backgroundThemePalette,
  computeAnnotation,
  normalizeViewBackground,
  normalizeViewStyle,
  vdwRadius,
} from "./pub-view.mjs";
import {translations} from "./i18n.mjs";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// 1. Comment energy & force extractors
assert.equal(extractEnergyFromComment("Step 0 | E = -75.22612345 E_h | max|F| = 1.23e-2 E_h/Bohr"), -75.22612345);
assert.equal(extractEnergyFromComment("Lattice=\"...\" energy=-1.1167593"), -1.1167593);
assert.equal(extractEnergyFromComment("Water optimized -76.4321 Ha"), -76.4321);
assert.equal(extractEnergyFromComment("SCF Done: -1.1325"), -1.1325);
assert.equal(extractEnergyFromComment("Just a molecule title"), null);
assert.ok(Math.abs(extractMaxForceFromComment("Step 2 | max|F| = 3.45e-4 E_h/Bohr") - 3.45e-4) < 1e-12);
assert.equal(extractMaxForceFromComment("no force"), null);

// 2. Multi-frame XYZ parsing (with blank lines between frames) & round-trip formatting
const multiFrameText = [
  "2",
  "Step 0 | E = -1.10000000 E_h | max|F| = 1.500e-01 E_h/Bohr",
  "H 0.000000 0.000000 0.000000",
  "H 0.000000 0.000000 1.000000",
  "",
  "2",
  "Step 1 | E = -1.11500000 E_h | max|F| = 2.000e-02 E_h/Bohr",
  "H 0.000000 0.000000 0.000000",
  "H 0.000000 0.000000 0.800000",
  "2",
  "Step 2 | E = -1.11700000 E_h | max|F| = 1.000e-04 E_h/Bohr",
  "H 0.000000 0.000000 0.000000",
  "H 0.000000 0.000000 0.740000",
].join("\n");

const parsed = parseMultiFrameXYZ(multiFrameText);
assert.equal(parsed.multiFrame, true);
assert.deepEqual(parsed.numbers, [1, 1]);
assert.equal(parsed.frames.length, 3);
assert.equal(parsed.frames[0].energy, -1.1);
assert.equal(parsed.frames[2].energy, -1.117);
assert.ok(Math.abs(parsed.frames[2].coordinates[5] - 0.74) < 1e-9);
assert.ok(Math.abs(parsed.frames[1].maxForce - 0.02) < 1e-12);

const relDelta = relativeEnergyKcalMol(parsed.frames, 2);
assert.ok(Math.abs(relDelta - (-0.017 * HARTREE_TO_KCAL_MOL)) < 1e-6);

const exported = formatMultiFrameXYZ(parsed.numbers, parsed.frames);
const reparsed = parseMultiFrameXYZ(exported);
assert.equal(reparsed.multiFrame, true);
assert.equal(reparsed.frames.length, 3);
assert.deepEqual(reparsed.numbers, parsed.numbers);
assert.ok(Math.abs(reparsed.frames[2].energy - parsed.frames[2].energy) < 1e-9);
assert.ok(Math.abs(reparsed.frames[2].coordinates[5] - 0.74) < 1e-6);

// Bare coordinate-only single-frame fallback
const bare = parseMultiFrameXYZ("O 0 0 0\nH 0.757 0.586 0\nH -0.757 0.586 0\n");
assert.equal(bare.multiFrame, false);
assert.deepEqual(bare.numbers, [8, 1, 1]);
assert.equal(bare.frames.length, 1);

// Reject inconsistent multi-frame atom ordering/count
assert.throws(
  () => parseMultiFrameXYZ("2\nf0\nH 0 0 0\nH 0 0 0.74\n2\nf1\nH 0 0 0\nO 0 0 0.96\n"),
  /differs from frame 1/,
);
assert.throws(
  () => parseMultiFrameXYZ("2\nf0\nH 0 0 0\nH 0 0 0.74\n1\nf1\nH 0 0 0\n"),
  /differs from frame 1/,
);

// 3. Normalization & frame cap strictly preserving initial and final converged frames
const manyFrames = Array.from({length: 750}, (_, i) => ({
  step: i,
  energy: -1.0 - i * 1e-4,
  maxForce: 1 / (i + 1),
  coordinates: [0, 0, 0, 0, 0, 1.0 - i * 3e-4],
}));
const capped = normalizeTrajectoryFrames(manyFrames, [1, 1]);
assert.equal(capped.length, MAX_TRAJECTORY_FRAMES);
assert.equal(capped[0].step, 0);
assert.equal(capped[capped.length - 1].step, 749);
assert.equal(capped[capped.length - 1].energy, manyFrames[749].energy);

// 4. Deterministic trajectory player state machine
const scheduled = [];
const frameLog = [];
let lastState = null;
const player = createTrajectoryPlayer({
  onFrame(frame, state) { frameLog.push({idx: state.index, z: frame.coordinates[5]}); },
  onState(state) { lastState = state; },
  schedule(fn, ms) {
    const id = scheduled.length + 1;
    scheduled.push({id, fn, ms, cancelled: false});
    return id;
  },
  cancel(id) {
    const item = scheduled.find(entry => entry.id === id);
    if (item) item.cancelled = true;
  },
  baseIntervalMs: 300,
});

player.load(parsed.numbers, parsed.frames, {startIndex: 2});
assert.equal(player.length(), 3);
assert.equal(lastState.index, 2);
assert.equal(player.isPlaying(), false);

// Pressing play from final frame restarts cleanly at frame 0
player.play();
assert.equal(player.isPlaying(), true);
assert.equal(lastState.index, 0);
assert.equal(scheduled[scheduled.length - 1].ms, 300);

// Speed 2x halves delay
player.setSpeed(2);
assert.equal(scheduled[scheduled.length - 1].ms, 150);

// Trigger scheduled tick -> advances to frame 1
scheduled[scheduled.length - 1].fn();
assert.equal(lastState.index, 1);

// Speed 0.5x doubles base delay
player.setSpeed(0.5);
assert.equal(scheduled[scheduled.length - 1].ms, 600);

// Step backward pauses and wraps cleanly
player.step(-1);
assert.equal(player.isPlaying(), false);
assert.equal(lastState.index, 0);
player.step(-1);
assert.equal(lastState.index, 2);

// Seek clamps bounds
player.seek(99);
assert.equal(lastState.index, 2);
player.seek(-5);
assert.equal(lastState.index, 0);

player.clear();
assert.equal(player.length(), 0);
assert.equal(player.current(), null);

// 5. Publication 3D styles, VdW radii, backgrounds, and 3D geometric annotations
assert.deepEqual(VIEW_STYLES, ["ball-stick", "stick", "cpk"]);
assert.deepEqual(VIEW_BACKGROUNDS, ["theme", "white", "transparent"]);
assert.equal(normalizeViewStyle("unknown"), "ball-stick");
assert.equal(normalizeViewBackground("unknown"), "theme");

assert.equal(vdwRadius(1), 1.20);
assert.equal(vdwRadius(6), 1.70);
assert.equal(vdwRadius(7), 1.55);
assert.equal(vdwRadius(8), 1.52);
assert.equal(vdwRadius(17), 1.75);
assert.equal(vdwRadius(26), 2.04);
assert.equal(vdwRadius(999), 2.0);

const bsSpec = atomStyleSpec(6, "ball-stick");
assert.equal(bsSpec.showBonds, true);
assert.ok(bsSpec.worldRadius > bsSpec.bondRadius);

const stickSpec = atomStyleSpec(8, "stick");
assert.equal(stickSpec.showBonds, true);
assert.equal(stickSpec.worldRadius, stickSpec.bondRadius);

const cpkSpec = atomStyleSpec(6, "cpk");
assert.equal(cpkSpec.showBonds, false);
assert.equal(cpkSpec.worldRadius, 1.70);

const whitePal = backgroundThemePalette("white");
const themePal = backgroundThemePalette("theme");
assert.equal(whitePal.isLight, true);
assert.equal(themePal.isLight, false);
assert.notEqual(whitePal.pillText, themePal.pillText);

const water = {
  numbers: [8, 1, 1],
  coordinates: [0, 0.1173, 0, -0.7572, -0.4692, 0, 0.7572, -0.4692, 0],
};
const distAnn = computeAnnotation(water, [0, 1]);
assert.equal(distAnn.kind, "distance");
assert.ok(Math.abs(distAnn.value - 0.9578) < 1e-3);
assert.equal(distAnn.unit, "Å");
assert.equal(annotationKey([0, 1]), annotationKey([1, 0]));

const angleAnn = computeAnnotation(water, [1, 0, 2]);
assert.equal(angleAnn.kind, "angle");
assert.ok(Math.abs(angleAnn.value - 104.5) < 0.2);
assert.equal(angleAnn.unit, "°");
assert.equal(annotationKey([1, 0, 2]), annotationKey([2, 0, 1]));

const peroxide = {
  numbers: [1, 8, 8, 1],
  coordinates: [0, 1, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1],
};
const dihAnn = computeAnnotation(peroxide, [0, 1, 2, 3]);
assert.equal(dihAnn.kind, "dihedral");
assert.ok(Math.abs(Math.abs(dihAnn.value) - 90) < 1e-6);
assert.equal(computeAnnotation(water, [0, 0]), null);
assert.equal(computeAnnotation(water, [0, 99]), null);

// 6. Packaging & i18n parity checks
const cmakeText = readFileSync(path.join(__dirname, "CMakeLists.txt"), "utf8");
const swText = readFileSync(path.join(__dirname, "sw.js"), "utf8");
for (const asset of ["pub-view.mjs", "trajectory.mjs"]) {
  assert.ok(cmakeText.includes(asset), `CMakeLists.txt must package ${asset}`);
  assert.ok(swText.includes(`./${asset}`), `sw.js must precache ./${asset}`);
}
for (const key of Object.keys(translations.zh)) {
  assert.ok(Object.hasOwn(translations.en, key), `Missing English i18n key: ${key}`);
  if (key !== "langButton") {
    assert.doesNotMatch(translations.en[key], /[\u4e00-\u9fff]/, `Leaked CJK in en.${key}`);
  }
}

console.log("trajectory & pub-view unit tests passed");
