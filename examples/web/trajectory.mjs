/** Multi-frame XYZ parser/formatter and interactive trajectory playback state machine.
 *
 * Powers both optimization trajectory replay (WASM DFT/xTB, MLIP, and Native Server)
 * and drag-and-drop / file-open multi-frame `.xyz` trajectories without external dependencies.
 */

import {elements, parseXYZ} from "./molecule.mjs";

export const HARTREE_TO_KCAL_MOL = 627.5094740631;
export const MAX_TRAJECTORY_FRAMES = 500;
export const TRAJECTORY_SPEEDS = [0.5, 1, 2];

const ELEMENT_BY_SYMBOL = new Map(elements.map((symbol, index) => [symbol.toLowerCase(), index]));

function localizedError(code, vars, message) {
  const err = new Error(message);
  err.code = code;
  err.vars = vars;
  return err;
}

/** Extract a finite Hartree energy from common XYZ/extxyz comment formats, or null if absent. */
export function extractEnergyFromComment(comment) {
  const text = String(comment ?? "");
  if (!text.trim()) return null;
  const patterns = [
    /(?:^|[\s|,;])(?:energy|e_tot|total_energy|e)\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)/i,
    /([-+]?\d+\.\d+(?:[eE][-+]?\d+)?)\s*(?:e_h|eh|hartree|ha)\b/i,
    /scf\s+done\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)/i,
  ];
  for (const re of patterns) {
    const match = text.match(re);
    if (match) {
      const value = Number(match[1]);
      if (Number.isFinite(value)) return value;
    }
  }
  return null;
}

/** Extract max force norm (E_h/Bohr) from a comment line if present, or null. */
export function extractMaxForceFromComment(comment) {
  const text = String(comment ?? "");
  if (!text.trim()) return null;
  const match = text.match(/(?:max\|f\||max_?force|fmax)\s*[:=]\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)/i);
  if (!match) return null;
  const value = Number(match[1]);
  return Number.isFinite(value) && value >= 0 ? value : null;
}

/** Parse a single- or multi-frame `.xyz` file.
 *
 * Supports standard multi-frame `.xyz` (blank lines allowed between frames) as
 * well as bare coordinate-only single frames (delegating to `parseXYZ`).
 * Throws if multi-frame atom counts or atomic numbers change mid-trajectory.
 */
export function parseMultiFrameXYZ(text) {
  const rawLines = String(text ?? "").replace(/\r\n?/g, "\n").split("\n");
  let cursor = 0;
  while (cursor < rawLines.length && !rawLines[cursor].trim()) cursor += 1;
  if (cursor >= rawLines.length) {
    throw localizedError("errXyzEmpty", undefined, "请输入 XYZ 坐标。");
  }

  // If the first non-empty line is not a pure integer atom count, treat as bare single-frame XYZ.
  if (!/^\d+$/.test(rawLines[cursor].trim())) {
    const single = parseXYZ(text);
    return {
      numbers: single.numbers,
      frames: [{
        step: 0,
        coordinates: single.coordinates,
        comment: "",
        energy: null,
        maxForce: null,
      }],
      multiFrame: false,
    };
  }

  let referenceNumbers = null;
  const frames = [];

  while (cursor < rawLines.length) {
    while (cursor < rawLines.length && !rawLines[cursor].trim()) cursor += 1;
    if (cursor >= rawLines.length) break;

    const countToken = rawLines[cursor].trim();
    if (!/^\d+$/.test(countToken)) {
      throw new Error(`Invalid atom count on XYZ trajectory line ${cursor + 1}: "${countToken}".`);
    }
    const count = Number(countToken);
    if (!Number.isInteger(count) || count < 1) {
      throw new Error(`Invalid atom count on XYZ trajectory line ${cursor + 1}.`);
    }
    const commentLine = rawLines[cursor + 1];
    if (commentLine === undefined) {
      throw new Error(`Unexpected end of XYZ trajectory after atom count on line ${cursor + 1}.`);
    }
    const bodyStart = cursor + 2;
    const bodyEnd = bodyStart + count;
    if (bodyEnd > rawLines.length) {
      throw new Error(`Frame ${frames.length + 1} declares ${count} atoms, but only ${rawLines.length - bodyStart} lines remain.`);
    }

    const numbers = [];
    const coordinates = [];
    for (let i = bodyStart; i < bodyEnd; ++i) {
      const fields = rawLines[i].trim().split(/\s+/);
      if (fields.length < 4) {
        throw localizedError("errXyzColumns", {line: rawLines[i]}, `XYZ 行需要元素和三个坐标: ${rawLines[i]}`);
      }
      const rawElem = fields[0];
      const atomicNumber = /^\d+$/.test(rawElem) ? Number(rawElem) : ELEMENT_BY_SYMBOL.get(rawElem.toLowerCase());
      if (!atomicNumber || !elements[atomicNumber]) {
        throw localizedError("errXyzElement", {symbol: rawElem}, `未知元素: ${rawElem}`);
      }
      const x = Number(fields[1]);
      const y = Number(fields[2]);
      const z = Number(fields[3]);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(z)) {
        throw localizedError("errXyzCoord", {line: rawLines[i]}, `XYZ 坐标不是有限数字: ${rawLines[i]}`);
      }
      numbers.push(atomicNumber);
      coordinates.push(x, y, z);
    }

    if (!referenceNumbers) {
      referenceNumbers = numbers;
    } else if (
      numbers.length !== referenceNumbers.length ||
      numbers.some((z, idx) => z !== referenceNumbers[idx])
    ) {
      throw new Error(
        `Trajectory frame ${frames.length + 1} atom ordering or count differs from frame 1.`,
      );
    }

    frames.push({
      step: frames.length,
      coordinates,
      comment: commentLine.trim(),
      energy: extractEnergyFromComment(commentLine),
      maxForce: extractMaxForceFromComment(commentLine),
    });
    cursor = bodyEnd;
  }

  if (!frames.length || !referenceNumbers) {
    throw localizedError("errXyzEmpty", undefined, "请输入 XYZ 坐标。");
  }

  return {
    numbers: referenceNumbers,
    frames: normalizeTrajectoryFrames(frames, referenceNumbers),
    multiFrame: frames.length > 1,
  };
}

/** Normalize raw trajectory frames, filter invalid entries, and bound frame count cleanly
 * while always preserving the initial and final converged geometries. */
export function normalizeTrajectoryFrames(rawFrames, numbers, {maxFrames = MAX_TRAJECTORY_FRAMES} = {}) {
  if (!Array.isArray(rawFrames) || !Array.isArray(numbers) || !numbers.length) return [];
  const expectedCoords = numbers.length * 3;
  const cleaned = [];
  for (let i = 0; i < rawFrames.length; ++i) {
    const item = rawFrames[i];
    if (!item || !Array.isArray(item.coordinates) || item.coordinates.length !== expectedCoords) continue;
    const coords = item.coordinates.map(Number);
    if (!coords.every(Number.isFinite)) continue;
    cleaned.push({
      step: Number.isInteger(item.step) ? item.step : cleaned.length,
      coordinates: coords,
      energy: Number.isFinite(item.energy) ? Number(item.energy) : null,
      maxForce: Number.isFinite(item.maxForce) ? Number(item.maxForce) : null,
      comment: typeof item.comment === "string" ? item.comment : "",
      ...(item.stage ? {stage: String(item.stage)} : {}),
    });
  }
  if (cleaned.length <= maxFrames) return cleaned;
  // Subsample evenly while strictly retaining frame 0 and the final converged frame.
  const limit = Math.max(2, Math.trunc(maxFrames));
  const out = [cleaned[0]];
  const span = cleaned.length - 1;
  for (let slot = 1; slot < limit - 1; ++slot) {
    const idx = Math.round((slot * span) / (limit - 1));
    if (idx > 0 && idx < span && out[out.length - 1] !== cleaned[idx]) {
      out.push(cleaned[idx]);
    }
  }
  out.push(cleaned[cleaned.length - 1]);
  return out;
}

/** Compute relative energy (kcal/mol) of `frame` against the reference frame (default frame 0). */
export function relativeEnergyKcalMol(frames, index) {
  if (!Array.isArray(frames) || index < 0 || index >= frames.length) return null;
  const current = frames[index]?.energy;
  if (!Number.isFinite(current)) return null;
  const refFrame = frames.find(f => Number.isFinite(f?.energy));
  if (!refFrame) return null;
  return (current - refFrame.energy) * HARTREE_TO_KCAL_MOL;
}

/** Format a list of trajectory frames into a standard multi-frame `.xyz` document. */
export function formatMultiFrameXYZ(numbers, frames) {
  if (!Array.isArray(numbers) || !numbers.length || !Array.isArray(frames) || !frames.length) return "";
  return frames.map((frame, index) => {
    const parts = [`Step ${frame.step ?? index}`];
    if (Number.isFinite(frame.energy)) parts.push(`E = ${frame.energy.toFixed(10)} E_h`);
    if (Number.isFinite(frame.maxForce)) parts.push(`max|F| = ${frame.maxForce.toExponential(3)} E_h/Bohr`);
    else if (frame.comment && !Number.isFinite(frame.energy)) parts.push(frame.comment);
    const header = `${numbers.length}\n${parts.join(" | ")}`;
    const body = numbers.map((z, atomIdx) => {
      const base = atomIdx * 3;
      const x = frame.coordinates[base].toFixed(6).padStart(11);
      const y = frame.coordinates[base + 1].toFixed(6).padStart(11);
      const zc = frame.coordinates[base + 2].toFixed(6).padStart(11);
      return `${(elements[z] ?? "X").padEnd(2)} ${x} ${y} ${zc}`;
    }).join("\n");
    return `${header}\n${body}`;
  }).join("\n") + "\n";
}

/** Deterministic trajectory playback state machine (Play/Pause, Prev/Next, Seek, Speed).
 *
 * Accepts injectable `schedule`/`cancel` timer hooks so unit tests run instantaneously
 * without real timers while the browser UI uses standard `setTimeout`/`clearTimeout`.
 */
export function createTrajectoryPlayer({
  onFrame = () => {},
  onState = () => {},
  schedule = (fn, ms) => setTimeout(fn, ms),
  cancel = id => clearTimeout(id),
  baseIntervalMs = 320,
} = {}) {
  let numbers = [];
  let frames = [];
  let index = 0;
  let playing = false;
  let speed = 1;
  let timerId = null;

  function clearTimer() {
    if (timerId !== null) {
      cancel(timerId);
      timerId = null;
    }
  }

  function snapshot() {
    const currentFrame = frames[index] ?? null;
    return {
      numbers,
      frames,
      length: frames.length,
      index,
      playing,
      speed,
      frame: currentFrame,
      deltaKcalMol: relativeEnergyKcalMol(frames, index),
    };
  }

  function emit(notifyFrame = true) {
    const s = snapshot();
    if (notifyFrame && s.frame) onFrame(s.frame, s);
    onState(s);
    return s;
  }

  function scheduleNext() {
    clearTimer();
    if (!playing || frames.length <= 1) return;
    const delay = Math.max(40, Math.round(baseIntervalMs / speed));
    timerId = schedule(() => {
      timerId = null;
      if (!playing || frames.length <= 1) return;
      index = (index + 1) % frames.length;
      emit(true);
      scheduleNext();
    }, delay);
  }

  return {
    load(nextNumbers, rawFrames, {startIndex} = {}) {
      clearTimer();
      playing = false;
      numbers = Array.isArray(nextNumbers) ? nextNumbers.slice() : [];
      frames = normalizeTrajectoryFrames(rawFrames, numbers);
      if (frames.length === 0) {
        index = 0;
        return emit(false);
      }
      const target = Number.isInteger(startIndex)
        ? Math.max(0, Math.min(frames.length - 1, startIndex))
        : 0;
      index = target;
      return emit(true);
    },
    clear() {
      clearTimer();
      playing = false;
      numbers = [];
      frames = [];
      index = 0;
      return emit(false);
    },
    play() {
      if (frames.length <= 1) return snapshot();
      if (playing) return snapshot();
      playing = true;
      // If paused at the last frame, restart cleanly from frame 0 when pressing Play.
      if (index >= frames.length - 1) {
        index = 0;
        emit(true);
      } else {
        emit(false);
      }
      scheduleNext();
      return snapshot();
    },
    pause() {
      clearTimer();
      if (!playing) return snapshot();
      playing = false;
      return emit(false);
    },
    toggle() {
      return playing ? this.pause() : this.play();
    },
    seek(nextIndex) {
      if (!frames.length) return snapshot();
      const clamped = Math.max(0, Math.min(frames.length - 1, Math.trunc(Number(nextIndex) || 0)));
      index = clamped;
      return emit(true);
    },
    step(delta) {
      if (!frames.length) return snapshot();
      clearTimer();
      playing = false;
      const next = (index + Math.trunc(Number(delta) || 0) + frames.length) % frames.length;
      index = next;
      return emit(true);
    },
    setSpeed(multiplier) {
      const value = Number(multiplier);
      speed = TRAJECTORY_SPEEDS.includes(value) ? value : 1;
      if (playing) scheduleNext();
      return emit(false);
    },
    state: snapshot,
    current() { return frames[index] ?? null; },
    isPlaying() { return playing; },
    length() { return frames.length; },
  };
}
