/**
 * Resident-VRAM WebGPU 1.0 MLIP Execution Engine for TensorIR WGSL Bundles.
 *
 * Executes compiled Array-API -> TensorIR -> WGSL dynamic-extent MLIP graphs
 * (forward energy + reverse-mode AD analytic forces F = -dE/dR) directly on
 * the GPU with zero intermediate CPU readbacks:
 *   - Unpacks the exact same external ``weights.bin`` shard blob used by the
 *     WASM CPU runtime into a read-only GPU ``weights_arena`` buffer ONCE on load.
 *   - Builds the molecular neighbor graph (src_idx, dst_idx) on CPU (< 0.5 ms),
 *     packs lifetime-reused mutable ``work_arena`` offsets for runtime (N, E),
 *     uploads tiny per-evaluation inputs, and executes the entire forward +
 *     backward WGSL pipeline in ONE ``device.queue.submit()`` (or bounded
 *     watchdog-safe chunks on mobile/iOS Metal).
 *   - Reads back ONLY scalar energy (Dekker DS vec2<f32> -> FP64) and
 *     forces[3 * N] (f32 -> FP64) in Hartree / (Hartree/Bohr).
 *   - Rejects software fallback adapters (isFallbackAdapter === true) and fails
 *     closed cleanly so callers fall back to WASM-MT / WASM-ST CPU seamlessly.
 */

import {acquireWebGpuDevice, formatWebGpuAdapterLabel} from "./webgpu.mjs";

const EV_PER_HARTREE = 27.211386245988;
const ANGSTROM_PER_BOHR = 0.529177210903;
const HARTREE_PER_EV = 1 / EV_PER_HARTREE;
const FORCE_EV_ANG_TO_HARTREE_BOHR = ANGSTROM_PER_BOHR / EV_PER_HARTREE;
const HESSIAN_EV_ANG2_TO_HARTREE_BOHR2 = FORCE_EV_ANG_TO_HARTREE_BOHR * ANGSTROM_PER_BOHR;

const PERIODIC_SYMBOLS = [
  "",
  "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
  "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
  "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
  "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
  "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
  "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
  "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
  "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
  "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
  "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
  "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
  "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
];

const BUF_USAGE = {
  MAP_READ: 0x0001,
  COPY_SRC: 0x0004,
  COPY_DST: 0x0008,
  UNIFORM: 0x0040,
  STORAGE: 0x0080,
};
const MAP_READ = 0x0001;
const SHADER_STAGE_COMPUTE = 0x0004;
const WGSL_MODULE_MARKER = "// === GQC_WGSL_MODULE:";
const UNIFORM_STRIDE_BYTES = 256; // WebGPU 1.0 minUniformBufferOffsetAlignment

/** Exact IEEE-754 binary16 -> binary32 conversion matching cpu_resident_runtime.hpp. */
export function fp16BitsToF32(h) {
  const sign = (h & 0x8000) << 16;
  const exp = (h >> 10) & 0x1f;
  const frac = h & 0x03ff;
  let bits = 0;
  if (exp === 0) {
    if (frac === 0) {
      bits = sign;
    } else {
      let m = frac;
      let e = -14;
      while ((m & 0x0400) === 0) {
        m <<= 1;
        e -= 1;
      }
      m &= 0x03ff;
      bits = sign | ((e + 127) << 23) | (m << 13);
    }
  } else if (exp === 31) {
    bits = sign | 0x7f800000 | (frac << 13);
  } else {
    bits = sign | ((exp + 112) << 23) | (frac << 13);
  }
  const tmp = new ArrayBuffer(4);
  new Uint32Array(tmp)[0] = bits >>> 0;
  return new Float32Array(tmp)[0];
}

/** Split combined kernels.wgsl text into {main, atomic?} WGSL module strings. */
export function splitMlipWgslModules(wgslSource) {
  const modules = {};
  const lines = String(wgslSource ?? "").split("\n");
  let current = null;
  let buf = [];
  for (const line of lines) {
    if (line.startsWith(WGSL_MODULE_MARKER)) {
      if (current) modules[current] = buf.join("\n").trim() + "\n";
      const rest = line.slice(WGSL_MODULE_MARKER.length).replace(/===\s*$/, "").trim();
      current = rest || "main";
      buf = [];
    } else {
      buf.push(line);
    }
  }
  if (current) modules[current] = buf.join("\n").trim() + "\n";
  if (!modules.main) {
    modules.main = String(wgslSource ?? "");
  }
  return modules;
}

function decodeBase64ToBytes(b64) {
  if (typeof Buffer === "function") {
    const buf = Buffer.from(b64, "base64");
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

/** Unpack shared CPU/WASM weights.bin bytes into the 4-byte-aligned GPU weights_arena words. */
export function unpackWeightsToGpuWords(plan, weightsBytes) {
  if (!plan || !weightsBytes) {
    throw new Error("WebGPU MLIP weight unpacking requires plan and weightsBytes.");
  }
  if (plan.weights_blob_bytes > 0 && weightsBytes.byteLength !== plan.weights_blob_bytes) {
    throw new Error(
      `MLIP weights.bin size mismatch for WebGPU: plan expects ${plan.weights_blob_bytes}, got ${weightsBytes.byteLength}.`,
    );
  }
  const words = new Uint32Array(Math.max(4, plan.weights_arena_words));
  const f32View = new Float32Array(words.buffer);
  const i32View = new Int32Array(words.buffer);
  const dv = new DataView(weightsBytes.buffer, weightsBytes.byteOffset, weightsBytes.byteLength);
  const u8 = weightsBytes;

  const applyCopy = (srcDv, srcU8, dstOff, srcOff, srcDt, dstDt, count) => {
    if (count <= 0) return;
    if (srcDt === "float32" && dstDt === "f32") {
      for (let k = 0; k < count; k++) {
        f32View[dstOff + k] = srcDv.getFloat32(srcOff + k * 4, true);
      }
    } else if (srcDt === "float16" && dstDt === "f32") {
      for (let k = 0; k < count; k++) {
        f32View[dstOff + k] = fp16BitsToF32(srcDv.getUint16(srcOff + k * 2, true));
      }
    } else if (srcDt === "float64" && dstDt === "ds_f32") {
      for (let k = 0; k < count; k++) {
        const val = srcDv.getFloat64(srcOff + k * 8, true);
        const hi = Math.fround(val);
        const lo = Math.fround(val - hi);
        f32View[dstOff + k * 2] = hi;
        f32View[dstOff + k * 2 + 1] = lo;
      }
    } else if (srcDt === "int64" && dstDt === "i32") {
      for (let k = 0; k < count; k++) {
        // Read low 32-bit signed word (little-endian int64 indices fit in i32).
        const lo32 = srcDv.getInt32(srcOff + k * 8, true);
        i32View[dstOff + k] = lo32;
      }
    } else if (srcDt === "bool" && dstDt === "u32") {
      for (let k = 0; k < count; k++) {
        words[dstOff + k] = srcU8[srcOff + k] ? 1 : 0;
      }
    } else {
      throw new Error(`Unsupported WebGPU MLIP weight conversion ${srcDt} -> ${dstDt}.`);
    }
  };

  for (const copy of plan.weights_copies ?? []) {
    applyCopy(
      dv,
      u8,
      copy.arena_word_offset,
      copy.blob_byte_offset,
      copy.src_dtype,
      copy.dst_dtype,
      copy.count,
    );
  }
  for (const copy of plan.inline_static_copies ?? []) {
    const raw = decodeBase64ToBytes(copy.data_b64);
    const rawDv = new DataView(raw.buffer, raw.byteOffset, raw.byteLength);
    applyCopy(
      rawDv,
      raw,
      copy.arena_word_offset,
      0,
      copy.src_dtype,
      copy.dst_dtype,
      copy.count,
    );
  }
  return words;
}

/** Deterministic first-fit interval packer for mutable GPU work_arena slots (4-word aligned). */
export function packWorkArenaSlots(plan, symExtents) {
  const slots = plan.work_slots ?? [];
  const offsets = new Uint32Array(slots.length);
  const wordCounts = new Uint32Array(slots.length);
  const live = [];
  let peak = 0;

  for (let i = 0; i < slots.length; i++) {
    const sp = slots[i];
    const ext = sp.sym_id < 0 ? 1 : symExtents[sp.sym_id];
    const rawWords = ext * sp.words_per_unit;
    wordCounts[i] = rawWords;
    if (rawWords === 0) {
      offsets[i] = 0;
      continue;
    }
    const aligned = (rawWords + 3) & ~3;
    // Retire intervals whose last_step < sp.first_step.
    let w = 0;
    for (let k = 0; k < live.length; k++) {
      if (live[k].last >= sp.first_step) live[w++] = live[k];
    }
    live.length = w;
    live.sort((a, b) => a.begin - b.begin);
    let cursor = 0;
    for (let k = 0; k < live.length; k++) {
      if (live[k].begin >= cursor && live[k].begin - cursor >= aligned) break;
      if (live[k].end > cursor) cursor = live[k].end;
    }
    offsets[i] = cursor;
    const end = cursor + aligned;
    if (end > peak) peak = end;
    live.push({begin: cursor, end, last: sp.last_step});
  }

  return {offsets, wordCounts, peakWords: Math.max(4, peak)};
}

/** Estimate the exact mutable GPU work_arena byte requirement for a compiled plan
 * at given runtime symbol extents (e.g. [N, E, A] for sparse DPA3 or [N, E] for DPA4). */
export function estimateWebGpuWorkArenaBytes(plan, symExtents) {
  if (!plan || !Array.isArray(plan.work_slots)) return 0;
  const {peakWords} = packWorkArenaSlots(plan, symExtents);
  return Math.max(16, peakWords) * 4;
}

/** Build compact sparse (N, E, A) edge and angle triplet index arrays for DPA3/HARP,
 * matching the C++ ``_build_molecular_bridge_cpp`` layout bit-for-bit:
 *   - Distance-sorted top ``eSel`` neighbors per atom within ``rcut`` (Å).
 *   - Ordered distinct pairs ``(e_ij, e_ik)`` among top ``aSel`` neighbors within ``aRcut`` (Å).
 *   - Zero-masked 1-element sentinel whenever ``E == 0`` or ``A == 0`` so symbolic axes stay >= 1. */
export function buildDpa3SparseNeaInputs(coordsAng, nAtoms, rcut, aRcut, eSel, aSel) {
  const rcut2 = rcut * rcut;
  const aRcut2 = aRcut * aRcut;
  const edgeIList = [];
  const edgeJList = [];
  const angleNList = [];
  const angleEijList = [];
  const angleEikList = [];
  const rowNbors = [];
  const aEdges = [];

  for (let i = 0; i < nAtoms; i++) {
    rowNbors.length = 0;
    const xi = coordsAng[i * 3 + 0];
    const yi = coordsAng[i * 3 + 1];
    const zi = coordsAng[i * 3 + 2];
    for (let j = 0; j < nAtoms; j++) {
      if (i === j) continue;
      const dx = coordsAng[j * 3 + 0] - xi;
      const dy = coordsAng[j * 3 + 1] - yi;
      const dz = coordsAng[j * 3 + 2] - zi;
      const r2 = dx * dx + dy * dy + dz * dz;
      if (r2 < rcut2) rowNbors.push([r2, j]);
    }
    rowNbors.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
    const keepE = Math.min(rowNbors.length, eSel);
    aEdges.length = 0;
    for (let k = 0; k < keepE; k++) {
      const eid = edgeIList.length;
      edgeIList.push(i);
      edgeJList.push(rowNbors[k][1]);
      if (rowNbors[k][0] < aRcut2 && aEdges.length < aSel) {
        aEdges.push(eid);
      }
    }
    const na = aEdges.length;
    for (let p = 0; p < na; p++) {
      const ep = aEdges[p];
      for (let q = 0; q < na; q++) {
        if (p === q) continue;
        angleNList.push(i);
        angleEijList.push(ep);
        angleEikList.push(aEdges[q]);
      }
    }
  }

  let nEdges = edgeIList.length;
  let edgeI;
  let edgeJ;
  let edgeMask;
  if (nEdges === 0) {
    nEdges = 1;
    edgeI = new Int32Array([0]);
    edgeJ = new Int32Array([0]);
    edgeMask = new Float32Array([0.0]);
  } else {
    edgeI = Int32Array.from(edgeIList);
    edgeJ = Int32Array.from(edgeJList);
    edgeMask = new Float32Array(nEdges);
    edgeMask.fill(1.0);
  }

  let nAngles = angleNList.length;
  let angleN;
  let angleEij;
  let angleEik;
  let angleMask;
  if (nAngles === 0) {
    nAngles = 1;
    angleN = new Int32Array([0]);
    angleEij = new Int32Array([0]);
    angleEik = new Int32Array([0]);
    angleMask = new Float32Array([0.0]);
  } else {
    angleN = Int32Array.from(angleNList);
    angleEij = Int32Array.from(angleEijList);
    angleEik = Int32Array.from(angleEikList);
    angleMask = new Float32Array(nAngles);
    angleMask.fill(1.0);
  }

  return {
    nEdges,
    nAngles,
    edgeI,
    edgeJ,
    edgeMask,
    angleN,
    angleEij,
    angleEik,
    angleMask,
  };
}

function evalSymDim(desc, symExtents) {
  return desc.sym_id < 0 ? desc.factor : desc.factor * symExtents[desc.sym_id];
}

/**
 * Partition a large multi-entry-point WGSL module into small per-chunk WGSL
 * shader modules (~16 entry points each, with only reachable ``read_*`` helpers)
 * so Tint/Dawn compiles pipelines in O(N) instead of O(N^2) AST walks.
 *
 * Returns an array of ``{label, code, entryPoints}`` chunks. Falls back cleanly
 * to a single monolithic chunk if the module is small or uses non-standard layout.
 */
export function partitionWgslModuleForEntryPoints(wgslSource, entryPoints, chunkSize = 16) {
  const uniqueEntries = Array.from(new Set(entryPoints));
  if (uniqueEntries.length <= chunkSize) {
    return [{label: "all", code: wgslSource, entryPoints: uniqueEntries}];
  }
  const lines = String(wgslSource ?? "").split("\n");
  const preambleLines = [];
  const helperFns = new Map();
  const helperOrder = new Map();
  const computeFns = new Map();

  let inPreamble = true;
  let pendingPrefix = [];
  let i = 0;
  let helperSeq = 0;
  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();
    if (trimmed.startsWith("var<workgroup>")) {
      inPreamble = false;
      pendingPrefix.push(line);
      i += 1;
      continue;
    }
    const helperMatch = !trimmed.startsWith("//") && /^fn\s+((?:read|eval)_\d+)\s*\(/.exec(trimmed);
    const isCompute = trimmed.startsWith("@compute");
    if (helperMatch || isCompute) {
      inPreamble = false;
      const blockLines = pendingPrefix.length ? [...pendingPrefix] : [];
      pendingPrefix = [];
      let depth = 0;
      let sawBrace = false;
      let entryName = helperMatch ? helperMatch[1] : null;
      while (i < lines.length) {
        const cur = lines[i];
        blockLines.push(cur);
        if (!entryName) {
          const fnMatch = /^\s*fn\s+([A-Za-z0-9_]+)\s*\(/.exec(cur);
          if (fnMatch) entryName = fnMatch[1];
        }
        for (let c = 0; c < cur.length; c++) {
          const ch = cur.charCodeAt(c);
          if (ch === 123) { depth += 1; sawBrace = true; } // '{'
          else if (ch === 125) { depth -= 1; } // '}'
        }
        i += 1;
        if (sawBrace && depth <= 0) break;
      }
      if (helperMatch) {
        helperFns.set(helperMatch[1], blockLines.join("\n"));
        helperOrder.set(helperMatch[1], helperSeq++);
      } else if (entryName) {
        computeFns.set(entryName, blockLines.join("\n"));
      }
      continue;
    }
    if (inPreamble) {
      preambleLines.push(line);
    }
    i += 1;
  }

  // Verify every requested entry point was cleanly extracted; otherwise fall back safely.
  for (const ep of uniqueEntries) {
    if (!computeFns.has(ep)) {
      return [{label: "all", code: wgslSource, entryPoints: uniqueEntries}];
    }
  }

  // Pre-index direct helper references (read_* / eval_*) for fast transitive closure.
  const helperDeps = new Map();
  const helperRefRe = /\b((?:read|eval)_\d+)\b/g;
  for (const [name, body] of helperFns.entries()) {
    const deps = [];
    for (const m of body.matchAll(helperRefRe)) {
      if (m[1] !== name && helperFns.has(m[1])) deps.push(m[1]);
    }
    helperDeps.set(name, deps);
  }

  const preamble = preambleLines.join("\n").trimEnd();
  const chunks = [];
  const remaining = [];
  for (const ep of uniqueEntries) {
    // Isolate workgroup-memory GEMM kernel in its own tiny module (0 workgroup bytes for all other chunks).
    if (computeFns.get(ep).includes("var<workgroup>")) {
      chunks.push({label: ep, entryPoints: [ep]});
    } else {
      remaining.push(ep);
    }
  }
  for (let off = 0; off < remaining.length; off += chunkSize) {
    chunks.push({label: `c${chunks.length}`, entryPoints: remaining.slice(off, off + chunkSize)});
  }

  return chunks.map(chunk => {
    const neededHelpers = new Set();
    const stack = [];
    for (const ep of chunk.entryPoints) {
      for (const m of computeFns.get(ep).matchAll(helperRefRe)) {
        if (helperFns.has(m[1]) && !neededHelpers.has(m[1])) {
          neededHelpers.add(m[1]);
          stack.push(m[1]);
        }
      }
    }
    while (stack.length > 0) {
      const cur = stack.pop();
      for (const dep of helperDeps.get(cur) ?? []) {
        if (!neededHelpers.has(dep)) {
          neededHelpers.add(dep);
          stack.push(dep);
        }
      }
    }
    const sortedHelpers = Array.from(neededHelpers).sort((a, b) => helperOrder.get(a) - helperOrder.get(b));
    const parts = [preamble];
    for (const h of sortedHelpers) parts.push(helperFns.get(h));
    for (const ep of chunk.entryPoints) parts.push(computeFns.get(ep));
    return {
      label: chunk.label,
      code: parts.join("\n\n") + "\n",
      entryPoints: chunk.entryPoints,
    };
  });
}

export function detectMobileLimits(deviceHandle, env = globalThis.navigator ?? {}) {
  const ua = String(env.userAgent ?? "");
  const isIosOrMobile =
    /iPhone|iPad|iPod|Android|Mobile/i.test(ua) ||
    (/Macintosh/i.test(ua) && Number(env.maxTouchPoints ?? 0) > 1);
  const maxStorage = deviceHandle.limits?.maxStorageBufferBindingSize ?? 128 * 1024 * 1024;
  const maxBuf = deviceHandle.limits?.maxBufferSize ?? maxStorage;
  // Only classify as mobile from buffer limits when strictly below 128 MiB;
  // desktop WebGPU devices default to 256 MiB unless higher limits are requested.
  const isMobile = isIosOrMobile || maxBuf < 128 * 1024 * 1024;
  // Allow mobile devices (e.g. iOS 26 Safari / Metal on 6-8 GB unified memory) to use
  // whatever storage buffer size the GPU actually grants up to 384 MiB (covering 33-atom
  // Ibuprofen ~162-299 MiB across DPA4-Nano/Mini/Neo; 128 MiB GPUs still clamp safely to
  // maxStorage/maxBuf and fall back to WASM), and desktop GPUs up to 1 GiB (covering
  // 94-atom PEG-13 ~889 MiB). Keep the 32-dispatch Metal watchdog guard on mobile.
  return {
    isMobile,
    maxArenaBytes: Math.min(maxStorage, maxBuf, isMobile ? 384 * 1024 * 1024 : 2 * 1024 * 1024 * 1024),
    maxWorkgroups: deviceHandle.limits?.maxComputeWorkgroupsPerDimension ?? 65535,
    maxDispatchesPerSubmit: isMobile ? 32 : 0, // 0 = single submit on desktop
  };
}

function buildZToTypeTable(elements) {
  const symToIdx = new Map();
  for (let i = 0; i < (elements?.length ?? 0); i++) symToIdx.set(elements[i], i);
  const table = new Int32Array(PERIODIC_SYMBOLS.length).fill(-1);
  for (let z = 1; z < PERIODIC_SYMBOLS.length; z++) {
    const idx = symToIdx.get(PERIODIC_SYMBOLS[z]);
    if (idx !== undefined) table[z] = idx;
  }
  return table;
}

function clampInt(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

/**
 * Create a live Resident-VRAM WebGPU MLIP runtime from a verified bundle
 * containing ``webgpuPlan`` and ``webgpuWgsl``.
 *
 * Returns ``null`` (fail-closed) if WebGPU is unavailable, only a software
 * fallback adapter is present, or required buffers exceed device limits.
 */
export async function createWebGpuMlipRuntime(bundle, options = {}) {
  const {manifest, weightsBytes, webgpuPlan: plan, webgpuWgsl: wgslSource} = bundle ?? {};
  if (!manifest || !plan || !wgslSource || !weightsBytes) return null;
  if (plan.format !== "gqc-webgpu-tensorir-v1") return null;

  let ownsDevice = false;
  let handle = options.deviceHandle ?? null;
  if (!handle) {
    handle = await acquireWebGpuDevice({
      gpu: options.gpu,
      allowFallbackAdapter: Boolean(options.allowFallbackAdapter),
      // Request up to 1 GiB storage/buffer bindings (clamped safely to adapter limits
      // and stepped down to 256 MiB / spec defaults on WebKit/Metal inside acquireWebGpuDevice)
      // so 94+ atom DPA4-Neo work_arenas fit on desktop GPUs and up to 384 MiB fit on iOS 26.
      requiredLimits: {
        maxStorageBufferBindingSize: 2 * 1024 * 1024 * 1024,
        maxBufferSize: 2 * 1024 * 1024 * 1024,
      },
    });
    ownsDevice = Boolean(handle);
  }
  if (!handle?.device || handle.lost) return null;

  const device = handle.device;
  const profile = detectMobileLimits(handle, options.navigator);
  const weightsWords = unpackWeightsToGpuWords(plan, weightsBytes);
  const weightsBytesLen = weightsWords.byteLength;
  if (weightsBytesLen > profile.maxArenaBytes) {
    if (ownsDevice) handle.destroy();
    return null;
  }

  const modulesSrc = splitMlipWgslModules(wgslSource);
  const bindGroupLayout = device.createBindGroupLayout({
    label: "gqc-mlip-bgl",
    entries: [
      {
        binding: 0,
        visibility: SHADER_STAGE_COMPUTE,
        buffer: {type: "uniform", hasDynamicOffset: true, minBindingSize: 48},
      },
      {binding: 1, visibility: SHADER_STAGE_COMPUTE, buffer: {type: "read-only-storage"}},
      {binding: 2, visibility: SHADER_STAGE_COMPUTE, buffer: {type: "storage"}},
      {binding: 3, visibility: SHADER_STAGE_COMPUTE, buffer: {type: "read-only-storage"}},
    ],
  });
  const pipelineLayout = device.createPipelineLayout({
    label: "gqc-mlip-pl",
    bindGroupLayouts: [bindGroupLayout],
  });

  // Collect unique entry points per module and compile via chunked ShaderModules + async pipelines.
  const entriesByModule = new Map();
  let computeDispatchCount = 0;
  for (const disp of plan.dispatches) {
    if (disp.kind === "clear_slot") continue;
    computeDispatchCount += 1;
    let set = entriesByModule.get(disp.module);
    if (!set) {
      set = new Set();
      entriesByModule.set(disp.module, set);
    }
    set.add(disp.entry_point);
  }

  const pipelines = new Map();
  const useAsyncPipeline = typeof device.createComputePipelineAsync === "function";
  const compileJobs = [];
  for (const [modName, epSet] of entriesByModule.entries()) {
    const src = modulesSrc[modName];
    if (!src) throw new Error(`Missing WGSL module ${modName}.`);
    const chunks = partitionWgslModuleForEntryPoints(src, Array.from(epSet), 16);
    for (const chunk of chunks) {
      const mod = device.createShaderModule({
        label: `gqc-mlip-${manifest.model_id}-${modName}-${chunk.label}`,
        code: chunk.code,
      });
      for (const ep of chunk.entryPoints) {
        compileJobs.push({key: `${modName}:${ep}`, ep, mod});
      }
    }
  }
  if (useAsyncPipeline) {
    const batchSize = 64;
    for (let off = 0; off < compileJobs.length; off += batchSize) {
      const slice = compileJobs.slice(off, off + batchSize);
      const built = await Promise.all(
        slice.map(job =>
          device.createComputePipelineAsync({
            label: `gqc-mlip-${job.ep}`,
            layout: pipelineLayout,
            compute: {module: job.mod, entryPoint: job.ep},
          }),
        ),
      );
      for (let k = 0; k < slice.length; k++) {
        pipelines.set(slice[k].key, built[k]);
      }
    }
  } else {
    for (const job of compileJobs) {
      pipelines.set(
        job.key,
        device.createComputePipeline({
          label: `gqc-mlip-${job.ep}`,
          layout: pipelineLayout,
          compute: {module: job.mod, entryPoint: job.ep},
        }),
      );
    }
  }

  // Allocate persistent weights_arena, slot_meta, and per-dispatch dynamic uniform slab.
  const weightsBuf = device.createBuffer({
    label: "gqc-mlip-weights",
    size: weightsBytesLen,
    usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST,
  });
  device.queue.writeBuffer(weightsBuf, 0, weightsWords.buffer, weightsWords.byteOffset, weightsBytesLen);

  const nSyms = (plan.symbols ?? []).length;
  const nSlots = (plan.work_slots ?? []).length;
  const slotMetaLen = Math.max(4, nSyms + nSlots);
  const slotMetaBuf = device.createBuffer({
    label: "gqc-mlip-slot-meta",
    size: slotMetaLen * 4,
    usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST,
  });

  const stepUniformBytes = Math.max(UNIFORM_STRIDE_BYTES, computeDispatchCount * UNIFORM_STRIDE_BYTES);
  const stepParamsBuf = device.createBuffer({
    label: "gqc-mlip-step-params",
    size: stepUniformBytes,
    usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
  });
  const stepParamsCpu = new Uint32Array(stepUniformBytes >>> 2);
  const f32BitsBuf = new ArrayBuffer(4);
  const f32BitsF = new Float32Array(f32BitsBuf);
  const f32BitsU = new Uint32Array(f32BitsBuf);

  let workBuf = null;
  let workCapWords = 0;
  let lastArenaBytes = 0;
  let bindGroup = null;
  let readbackBuf = null;
  let readbackCapBytes = 0;
  let destroyed = false;

  const releaseWorkArena = () => {
    workBuf?.destroy?.();
    workBuf = null;
    workCapWords = 0;
    bindGroup = null;
  };

  const ensureWorkArena = neededWords => {
    const targetWords = Math.max(16, neededWords);
    const neededBytes = targetWords * 4;
    lastArenaBytes = neededBytes;
    if (neededBytes > profile.maxArenaBytes) {
      // Release any previous arena immediately before failing over to WASM.
      releaseWorkArena();
      throw new Error(
        `WebGPU MLIP work_arena (${neededBytes} B) exceeds device limit (${profile.maxArenaBytes} B).`,
      );
    }
    if (workBuf && workCapWords >= targetWords) return;
    releaseWorkArena();
    // Round up capacity cleanly to avoid reallocating on minor neighbor-count changes.
    const allocWords = Math.min(
      profile.maxArenaBytes >>> 2,
      Math.max(targetWords, Math.ceil(targetWords * 1.25)),
    );
    try {
      workBuf = device.createBuffer({
        label: "gqc-mlip-work",
        size: allocWords * 4,
        usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST | BUF_USAGE.COPY_SRC,
      });
      workCapWords = allocWords;
      bindGroup = device.createBindGroup({
        label: "gqc-mlip-bg",
        layout: bindGroupLayout,
        entries: [
          {binding: 0, resource: {buffer: stepParamsBuf, offset: 0, size: 48}},
          {binding: 1, resource: {buffer: weightsBuf}},
          {binding: 2, resource: {buffer: workBuf}},
          {binding: 3, resource: {buffer: slotMetaBuf}},
        ],
      });
    } catch (err) {
      releaseWorkArena();
      throw err;
    }
  };

  const ensureReadback = neededBytes => {
    const aligned = Math.max(16, Math.ceil(neededBytes / 16) * 16);
    if (readbackBuf && readbackCapBytes >= aligned) return;
    readbackBuf?.destroy?.();
    readbackBuf = device.createBuffer({
      label: "gqc-mlip-readback",
      size: aligned,
      usage: BUF_USAGE.MAP_READ | BUF_USAGE.COPY_DST,
    });
    readbackCapBytes = aligned;
  };

  const zToType = buildZToTypeTable(manifest.elements);
  const rcut = Number(manifest.rcut_angstrom ?? 6.0);
  const rcut2 = rcut * rcut;
  const aRcut = Number(manifest.a_rcut_angstrom ?? 4.5);
  const chargeOffset = Number(manifest.charge_offset ?? 0);
  const maxChargeBin = Number(manifest.max_charge_bin ?? 0);
  const maxSpinBin = Number(manifest.max_spin_bin ?? 0);
  const isDpa3SparseNea =
    Boolean(plan.inputs?.edge_i) || manifest.neighbor_layout === "dpa3_sparse_nea";
  const isDpa3Nlist =
    !isDpa3SparseNea &&
    (Boolean(plan.inputs?.nlist) ||
      manifest.neighbor_layout === "dpa3_nlist" ||
      manifest.architecture === "dpa3");
  const eSel = Number(
    manifest.e_sel ?? plan.inputs?.nlist?.elements_per_unit ?? 0,
  );
  const aSel = Number(manifest.a_sel ?? 15);
  if ((isDpa3SparseNea || isDpa3Nlist) && (!Number.isSafeInteger(eSel) || eSel <= 0)) {
    weightsBuf.destroy();
    slotMetaBuf.destroy();
    stepParamsBuf.destroy();
    if (ownsDevice) handle.destroy();
    throw new Error(`Invalid DPA3 neighbor capacity e_sel=${eSel} in WebGPU MLIP plan.`);
  }

  const energyOut = plan.outputs?.energy;
  const forcesOut = plan.outputs?.forces;
  if (!energyOut || !forcesOut) {
    weightsBuf.destroy();
    slotMetaBuf.destroy();
    stepParamsBuf.destroy();
    if (ownsDevice) handle.destroy();
    throw new Error("WebGPU MLIP plan is missing required energy/forces outputs.");
  }

  const adapterLabel = formatWebGpuAdapterLabel(handle.info);

  async function evaluateBohr(numbers, coordsBohr, charge = 0, multiplicity = 1) {
    if (destroyed) throw new Error("WebGPU MLIP runtime has been destroyed.");
    if (handle.lost) throw new Error("WebGPU device lost during MLIP evaluation.");
    const t0 = performance.now();
    const nAtoms = numbers.length;
    if (nAtoms <= 0) throw new Error("Empty molecule.");

    const atype = new Int32Array(nAtoms);
    const coordsF32 = new Float32Array(nAtoms * 3);
    const coordsAng = new Float64Array(nAtoms * 3);
    for (let i = 0; i < nAtoms; i++) {
      const z = numbers[i];
      if (z <= 0 || z >= zToType.length || zToType[z] < 0) {
        throw new Error(`Atomic number Z=${z} is not supported by ${manifest.display_name}.`);
      }
      atype[i] = zToType[z];
      const ax = coordsBohr[i * 3 + 0] * ANGSTROM_PER_BOHR;
      const ay = coordsBohr[i * 3 + 1] * ANGSTROM_PER_BOHR;
      const az = coordsBohr[i * 3 + 2] * ANGSTROM_PER_BOHR;
      coordsAng[i * 3 + 0] = ax;
      coordsAng[i * 3 + 1] = ay;
      coordsAng[i * 3 + 2] = az;
      coordsF32[i * 3 + 0] = ax;
      coordsF32[i * 3 + 1] = ay;
      coordsF32[i * 3 + 2] = az;
    }

    let symExtents;
    let srcList = null;
    let dstList = null;
    let nEdges = 0;
    let dpa3Nlist = null;
    let dpa3Mask = null;
    let sparseNea = null;

    if (isDpa3SparseNea) {
      sparseNea = buildDpa3SparseNeaInputs(coordsAng, nAtoms, rcut, aRcut, eSel, aSel);
      symExtents = [nAtoms, sparseNea.nEdges, sparseNea.nAngles];
    } else if (isDpa3Nlist) {
      // Build distance-sorted padded neighbor list (N x eSel), matching C++ mlip_eval().
      const totalSlots = nAtoms * eSel;
      dpa3Nlist = new Int32Array(totalSlots);
      dpa3Mask = new Uint32Array(totalSlots);
      const rowNbors = [];
      for (let i = 0; i < nAtoms; i++) {
        rowNbors.length = 0;
        const xi = coordsAng[i * 3 + 0];
        const yi = coordsAng[i * 3 + 1];
        const zi = coordsAng[i * 3 + 2];
        for (let j = 0; j < nAtoms; j++) {
          if (i === j) continue;
          const dx = coordsAng[j * 3 + 0] - xi;
          const dy = coordsAng[j * 3 + 1] - yi;
          const dz = coordsAng[j * 3 + 2] - zi;
          const r2 = dx * dx + dy * dy + dz * dz;
          if (r2 < rcut2) rowNbors.push([r2, j]);
        }
        rowNbors.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
        const keep = Math.min(rowNbors.length, eSel);
        const base = i * eSel;
        for (let k = 0; k < keep; k++) {
          dpa3Nlist[base + k] = rowNbors[k][1];
          dpa3Mask[base + k] = 1;
        }
      }
      symExtents = [nAtoms];
    } else {
      // Build directed neighbor graph (all pairs i != j with r_ij < rcut), matching mlip_eval().
      srcList = [];
      dstList = [];
      for (let i = 0; i < nAtoms; i++) {
        const xi = coordsAng[i * 3 + 0];
        const yi = coordsAng[i * 3 + 1];
        const zi = coordsAng[i * 3 + 2];
        for (let j = 0; j < nAtoms; j++) {
          if (i === j) continue;
          const dx = coordsAng[j * 3 + 0] - xi;
          const dy = coordsAng[j * 3 + 1] - yi;
          const dz = coordsAng[j * 3 + 2] - zi;
          if (dx * dx + dy * dy + dz * dz < rcut2) {
            srcList.push(j);
            dstList.push(i);
          }
        }
      }
      nEdges = srcList.length;
      symExtents = [nAtoms, nEdges];
    }

    const {offsets: slotOffsets, wordCounts: slotWords, peakWords} = packWorkArenaSlots(plan, symExtents);
    ensureWorkArena(peakWords);

    // Upload slot_meta = [sym0, ..., work_word_offset[0..nSlots-1]].
    const slotMetaCpu = new Uint32Array(slotMetaLen);
    for (let s = 0; s < nSyms; s++) slotMetaCpu[s] = symExtents[s] >>> 0;
    for (let s = 0; s < nSlots; s++) slotMetaCpu[nSyms + s] = slotOffsets[s] >>> 0;
    device.queue.writeBuffer(slotMetaBuf, 0, slotMetaCpu.buffer, 0, slotMetaLen * 4);

    // Upload dynamic molecular inputs into their packed work_arena slots.
    const writeInput = (name, typedArr) => {
      const desc = plan.inputs?.[name];
      if (!desc || typedArr.byteLength === 0) return;
      const byteOff = slotOffsets[desc.slot] * 4;
      device.queue.writeBuffer(workBuf, byteOff, typedArr.buffer, typedArr.byteOffset, typedArr.byteLength);
    };
    writeInput("coords", coordsF32);
    writeInput("atype", atype);
    if (isDpa3SparseNea) {
      writeInput("edge_i", sparseNea.edgeI);
      writeInput("edge_j", sparseNea.edgeJ);
      writeInput("edge_mask", sparseNea.edgeMask);
      writeInput("angle_n", sparseNea.angleN);
      writeInput("angle_eij", sparseNea.angleEij);
      writeInput("angle_eik", sparseNea.angleEik);
      writeInput("angle_mask", sparseNea.angleMask);
    } else if (isDpa3Nlist) {
      writeInput("nlist", dpa3Nlist);
      writeInput("nlist_mask", dpa3Mask);
    } else if (nEdges > 0) {
      writeInput("src_idx", Int32Array.from(srcList));
      writeInput("dst_idx", Int32Array.from(dstList));
      if (plan.inputs?.edge_mask) {
        const mask = new Uint32Array(nEdges);
        mask.fill(1);
        writeInput("edge_mask", mask);
      }
    }
    if (plan.inputs?.charge_idx) {
      const cbin = clampInt(Math.round(Number(charge)) + chargeOffset, 0, maxChargeBin);
      writeInput("charge_idx", new Int32Array([cbin]));
    }
    if (plan.inputs?.spin_idx) {
      const sbin = clampInt(Math.round(Number(multiplicity)), 0, maxSpinBin);
      writeInput("spin_idx", new Int32Array([sbin]));
    }
    if (plan.inputs?.fparam) {
      writeInput("fparam", new Float32Array([Number(charge), Number(multiplicity)]));
    }

    // Populate all per-dispatch uniform parameter blocks into one slab.
    const encodedOps = [];
    let uIdx = 0;
    for (const disp of plan.dispatches) {
      if (disp.kind === "clear_slot") {
        const nWords = slotWords[disp.slot];
        if (nWords > 0) {
          encodedOps.push({kind: "clear", byteOff: slotOffsets[disp.slot] * 4, byteLen: nWords * 4});
        }
        continue;
      }
      const base = (uIdx * UNIFORM_STRIDE_BYTES) >>> 2;
      const dynOff = uIdx * UNIFORM_STRIDE_BYTES;
      uIdx += 1;
      if (disp.kind === "gemm_f32") {
        const batch = evalSymDim(disp.batch, symExtents);
        const m = evalSymDim(disp.m, symExtents);
        const n = evalSymDim(disp.n, symExtents);
        const k = evalSymDim(disp.k, symExtents);
        if (batch <= 0 || m <= 0 || n <= 0) continue;
        const aOff = disp.a_is_weight ? disp.a_ref : slotOffsets[disp.a_ref];
        const bOff = disp.b_is_weight ? disp.b_ref : slotOffsets[disp.b_ref];
        const cOff = slotOffsets[disp.c_slot];
        const flags =
          (disp.trans_a ? 1 : 0) |
          (disp.trans_b ? 2 : 0) |
          (disp.a_is_weight ? 4 : 0) |
          (disp.b_is_weight ? 8 : 0);
        f32BitsF[0] = disp.alpha;
        stepParamsCpu[base + 0] = aOff >>> 0;
        stepParamsCpu[base + 1] = bOff >>> 0;
        stepParamsCpu[base + 2] = cOff >>> 0;
        stepParamsCpu[base + 3] = flags >>> 0;
        stepParamsCpu[base + 4] = batch >>> 0;
        stepParamsCpu[base + 5] = m >>> 0;
        stepParamsCpu[base + 6] = n >>> 0;
        stepParamsCpu[base + 7] = k >>> 0;
        stepParamsCpu[base + 8] = f32BitsU[0] >>> 0;
        stepParamsCpu[base + 9] = 0;
        const wx = Math.ceil(n / 32);
        const wy = Math.ceil(m / 32);
        const wz = batch;
        encodedOps.push({
          kind: "dispatch",
          pipe: pipelines.get(`${disp.module}:${disp.entry_point}`),
          dynOff,
          wx,
          wy,
          wz,
        });
      } else {
        const total = evalSymDim(disp.total, symExtents);
        if (total <= 0) continue;
        const wgSize = disp.workgroup_size ?? 128;
        const totalWg = Math.ceil(total / wgSize);
        const gridX = Math.min(totalWg, profile.maxWorkgroups);
        const gridY = Math.ceil(totalWg / gridX);
        stepParamsCpu[base + 0] = total >>> 0;
        stepParamsCpu[base + 1] = gridX >>> 0;
        stepParamsCpu[base + 2] = 0; // runtime zero_mask for Dekker fp_barrier
        stepParamsCpu[base + 3] = 0;
        encodedOps.push({
          kind: "dispatch",
          pipe: pipelines.get(`${disp.module}:${disp.entry_point}`),
          dynOff,
          wx: gridX,
          wy: gridY,
          wz: 1,
        });
      }
    }
    if (uIdx > 0) {
      device.queue.writeBuffer(
        stepParamsBuf,
        0,
        stepParamsCpu.buffer,
        0,
        uIdx * UNIFORM_STRIDE_BYTES,
      );
    }

    const energyBytes = energyOut.words_per_elem * 4;
    const forcesBytes = nAtoms * 3 * forcesOut.words_per_elem * 4;
    const forcesRbOff = Math.ceil(energyBytes / 16) * 16;
    const totalRbBytes = forcesRbOff + forcesBytes;
    ensureReadback(totalRbBytes);

    // Submit all dispatches in ONE command buffer on desktop (or bounded chunks on mobile/iOS).
    const chunkCap = profile.maxDispatchesPerSubmit;
    let enc = device.createCommandEncoder({label: "gqc-mlip-eval"});
    let opsInChunk = 0;
    for (const op of encodedOps) {
      if (op.kind === "clear") {
        enc.clearBuffer(workBuf, op.byteOff, op.byteLen);
      } else {
        const pass = enc.beginComputePass();
        pass.setPipeline(op.pipe);
        pass.setBindGroup(0, bindGroup, [op.dynOff]);
        pass.dispatchWorkgroups(op.wx, op.wy, op.wz);
        pass.end();
      }
      opsInChunk += 1;
      if (chunkCap > 0 && opsInChunk >= chunkCap) {
        device.queue.submit([enc.finish()]);
        enc = device.createCommandEncoder({label: "gqc-mlip-eval-chunk"});
        opsInChunk = 0;
      }
    }
    enc.copyBufferToBuffer(workBuf, slotOffsets[energyOut.slot] * 4, readbackBuf, 0, energyBytes);
    enc.copyBufferToBuffer(workBuf, slotOffsets[forcesOut.slot] * 4, readbackBuf, forcesRbOff, forcesBytes);
    device.queue.submit([enc.finish()]);

    await readbackBuf.mapAsync(MAP_READ, 0, totalRbBytes);
    let energyEv = 0;
    const forces = new Array(nAtoms * 3);
    try {
      const mapped = readbackBuf.getMappedRange(0, totalRbBytes);
      const eF32 = new Float32Array(mapped, 0, energyOut.words_per_elem);
      energyEv = energyOut.dtype === "float64" ? eF32[0] + eF32[1] : eF32[0];
      const fF32 = new Float32Array(mapped, forcesRbOff, nAtoms * 3 * forcesOut.words_per_elem);
      if (forcesOut.dtype === "float64") {
        for (let i = 0; i < nAtoms * 3; i++) {
          forces[i] = (fF32[i * 2] + fF32[i * 2 + 1]) * FORCE_EV_ANG_TO_HARTREE_BOHR;
        }
      } else {
        for (let i = 0; i < nAtoms * 3; i++) {
          forces[i] = fF32[i] * FORCE_EV_ANG_TO_HARTREE_BOHR;
        }
      }
    } finally {
      readbackBuf.unmap();
    }

    if (!Number.isFinite(energyEv)) {
      throw new Error("WebGPU MLIP evaluation produced non-finite energy.");
    }
    return {
      energy: energyEv * HARTREE_PER_EV,
      energyEv,
      forces,
      elapsedMs: performance.now() - t0,
    };
  }

  return {
    manifest,
    backend: "webgpu",
    adapterLabel,
    isAsync: true,
    isMobile: profile.isMobile,
    maxArenaBytes: profile.maxArenaBytes,
    cacheHit: Boolean(bundle.cacheHit),
    sourceUrl: bundle.sourceUrl,
    getDeviceHandle: () => handle,
    getLastArenaBytes: () => lastArenaBytes,
    releaseWorkArena,
    evaluate: evaluateBohr,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      weightsBuf.destroy();
      slotMetaBuf.destroy();
      stepParamsBuf.destroy();
      releaseWorkArena();
      readbackBuf?.destroy?.();
      if (ownsDevice) handle.destroy();
    },
  };
}

/**
 * Create a Resident-VRAM WebGPU analytic HVP runtime (``H · v = -dF/dR · v``)
 * sharing the exact same ``weightsBytes`` blob (and optionally the same GPUDevice)
 * as the primary E/F WebGPU runtime.
 *
 * Returns ``null`` (fail-closed) when WebGPU or HVP plan/WGSL artifacts are unavailable.
 */
export async function createWebGpuMlipHvpRuntime(bundle, options = {}) {
  const manifest = bundle?.manifest;
  const weightsBytes = bundle?.weightsBytes;
  const plan = bundle?.hvpWebgpuPlan ?? bundle?.webgpuPlan;
  const wgslSource = bundle?.hvpWebgpuWgsl ?? bundle?.webgpuWgsl;
  if (!manifest || !plan || !wgslSource || !weightsBytes) return null;
  if (plan.format !== "gqc-webgpu-tensorir-v1") return null;
  if (!plan.inputs?.d_coords || !plan.outputs?.hvp) return null;

  let ownsDevice = false;
  let handle = options.deviceHandle ?? null;
  if (!handle) {
    handle = await acquireWebGpuDevice({
      gpu: options.gpu,
      allowFallbackAdapter: Boolean(options.allowFallbackAdapter),
      requiredLimits: {
        maxStorageBufferBindingSize: 2 * 1024 * 1024 * 1024,
        maxBufferSize: 2 * 1024 * 1024 * 1024,
      },
    });
    ownsDevice = Boolean(handle);
  }
  if (!handle?.device || handle.lost) return null;

  const device = handle.device;
  const profile = detectMobileLimits(handle, options.navigator);
  const weightsWords = unpackWeightsToGpuWords(plan, weightsBytes);
  const weightsBytesLen = weightsWords.byteLength;
  if (weightsBytesLen > profile.maxArenaBytes) {
    if (ownsDevice) handle.destroy();
    return null;
  }

  const modulesSrc = splitMlipWgslModules(wgslSource);
  const bindGroupLayout = device.createBindGroupLayout({
    label: "gqc-mlip-hvp-bgl",
    entries: [
      {
        binding: 0,
        visibility: SHADER_STAGE_COMPUTE,
        buffer: {type: "uniform", hasDynamicOffset: true, minBindingSize: 48},
      },
      {binding: 1, visibility: SHADER_STAGE_COMPUTE, buffer: {type: "read-only-storage"}},
      {binding: 2, visibility: SHADER_STAGE_COMPUTE, buffer: {type: "storage"}},
      {binding: 3, visibility: SHADER_STAGE_COMPUTE, buffer: {type: "read-only-storage"}},
    ],
  });
  const pipelineLayout = device.createPipelineLayout({
    label: "gqc-mlip-hvp-pl",
    bindGroupLayouts: [bindGroupLayout],
  });

  const entriesByModule = new Map();
  let computeDispatchCount = 0;
  for (const disp of plan.dispatches) {
    if (disp.kind === "clear_slot") continue;
    computeDispatchCount += 1;
    let set = entriesByModule.get(disp.module);
    if (!set) {
      set = new Set();
      entriesByModule.set(disp.module, set);
    }
    set.add(disp.entry_point);
  }

  const pipelines = new Map();
  const useAsyncPipeline = typeof device.createComputePipelineAsync === "function";
  const compileJobs = [];
  for (const [modName, epSet] of entriesByModule.entries()) {
    const src = modulesSrc[modName];
    if (!src) throw new Error(`Missing HVP WGSL module ${modName}.`);
    const chunks = partitionWgslModuleForEntryPoints(src, Array.from(epSet), 16);
    for (const chunk of chunks) {
      const mod = device.createShaderModule({
        label: `gqc-mlip-hvp-${manifest.model_id}-${modName}-${chunk.label}`,
        code: chunk.code,
      });
      for (const ep of chunk.entryPoints) {
        compileJobs.push({key: `${modName}:${ep}`, ep, mod});
      }
    }
  }
  if (useAsyncPipeline) {
    const batchSize = 64;
    for (let off = 0; off < compileJobs.length; off += batchSize) {
      const slice = compileJobs.slice(off, off + batchSize);
      const built = await Promise.all(
        slice.map(job =>
          device.createComputePipelineAsync({
            label: `gqc-mlip-hvp-${job.ep}`,
            layout: pipelineLayout,
            compute: {module: job.mod, entryPoint: job.ep},
          }),
        ),
      );
      for (let k = 0; k < slice.length; k++) {
        pipelines.set(slice[k].key, built[k]);
      }
    }
  } else {
    for (const job of compileJobs) {
      pipelines.set(
        job.key,
        device.createComputePipeline({
          label: `gqc-mlip-hvp-${job.ep}`,
          layout: pipelineLayout,
          compute: {module: job.mod, entryPoint: job.ep},
        }),
      );
    }
  }

  const weightsBuf = device.createBuffer({
    label: "gqc-mlip-hvp-weights",
    size: weightsBytesLen,
    usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST,
  });
  device.queue.writeBuffer(weightsBuf, 0, weightsWords.buffer, weightsWords.byteOffset, weightsBytesLen);

  const nSyms = (plan.symbols ?? []).length;
  const nSlots = (plan.work_slots ?? []).length;
  const slotMetaLen = Math.max(4, nSyms + nSlots);
  const slotMetaBuf = device.createBuffer({
    label: "gqc-mlip-hvp-slot-meta",
    size: slotMetaLen * 4,
    usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST,
  });

  const stepUniformBytes = Math.max(UNIFORM_STRIDE_BYTES, computeDispatchCount * UNIFORM_STRIDE_BYTES);
  const stepParamsBuf = device.createBuffer({
    label: "gqc-mlip-hvp-step-params",
    size: stepUniformBytes,
    usage: BUF_USAGE.UNIFORM | BUF_USAGE.COPY_DST,
  });
  const stepParamsCpu = new Uint32Array(stepUniformBytes >>> 2);
  const f32BitsBuf = new ArrayBuffer(4);
  const f32BitsF = new Float32Array(f32BitsBuf);
  const f32BitsU = new Uint32Array(f32BitsBuf);

  let workBuf = null;
  let workCapWords = 0;
  let lastArenaBytes = 0;
  let bindGroup = null;
  let readbackBuf = null;
  let readbackCapBytes = 0;
  let destroyed = false;

  const releaseWorkArena = () => {
    workBuf?.destroy?.();
    workBuf = null;
    workCapWords = 0;
    bindGroup = null;
  };

  const ensureWorkArena = neededWords => {
    const targetWords = Math.max(16, neededWords);
    const neededBytes = targetWords * 4;
    lastArenaBytes = neededBytes;
    if (neededBytes > profile.maxArenaBytes) {
      releaseWorkArena();
      throw new Error(
        `WebGPU MLIP HVP work_arena (${neededBytes} B) exceeds device limit (${profile.maxArenaBytes} B).`,
      );
    }
    if (workBuf && workCapWords >= targetWords) return;
    releaseWorkArena();
    const allocWords = Math.min(
      profile.maxArenaBytes >>> 2,
      Math.max(targetWords, Math.ceil(targetWords * 1.25)),
    );
    try {
      workBuf = device.createBuffer({
        label: "gqc-mlip-hvp-work",
        size: allocWords * 4,
        usage: BUF_USAGE.STORAGE | BUF_USAGE.COPY_DST | BUF_USAGE.COPY_SRC,
      });
      workCapWords = allocWords;
      bindGroup = device.createBindGroup({
        label: "gqc-mlip-hvp-bg",
        layout: bindGroupLayout,
        entries: [
          {binding: 0, resource: {buffer: stepParamsBuf, offset: 0, size: 48}},
          {binding: 1, resource: {buffer: weightsBuf}},
          {binding: 2, resource: {buffer: workBuf}},
          {binding: 3, resource: {buffer: slotMetaBuf}},
        ],
      });
    } catch (err) {
      releaseWorkArena();
      throw err;
    }
  };

  const ensureReadback = neededBytes => {
    const aligned = Math.max(16, Math.ceil(neededBytes / 16) * 16);
    if (readbackBuf && readbackCapBytes >= aligned) return;
    readbackBuf?.destroy?.();
    readbackBuf = device.createBuffer({
      label: "gqc-mlip-hvp-readback",
      size: aligned,
      usage: BUF_USAGE.MAP_READ | BUF_USAGE.COPY_DST,
    });
    readbackCapBytes = aligned;
  };

  const zToType = buildZToTypeTable(manifest.elements);
  const rcut = Number(manifest.rcut_angstrom ?? 6.0);
  const rcut2 = rcut * rcut;
  const aRcut = Number(manifest.a_rcut_angstrom ?? 4.5);
  const chargeOffset = Number(manifest.charge_offset ?? 0);
  const maxChargeBin = Number(manifest.max_charge_bin ?? 0);
  const maxSpinBin = Number(manifest.max_spin_bin ?? 0);
  const isDpa3SparseNea =
    Boolean(plan.inputs?.edge_i) || manifest.neighbor_layout === "dpa3_sparse_nea";
  const isDpa3Nlist =
    !isDpa3SparseNea &&
    (Boolean(plan.inputs?.nlist) ||
      manifest.neighbor_layout === "dpa3_nlist" ||
      manifest.architecture === "dpa3");
  const eSel = Number(manifest.e_sel ?? plan.inputs?.nlist?.elements_per_unit ?? 0);
  const aSel = Number(manifest.a_sel ?? 15);
  const hvpOut = plan.outputs.hvp;

  async function evaluateHvpBohr(numbers, coordsBohr, tangentUnit, charge = 0, multiplicity = 1) {
    if (destroyed) throw new Error("WebGPU MLIP HVP runtime has been destroyed.");
    if (handle.lost) throw new Error("WebGPU device lost during MLIP HVP evaluation.");
    const nAtoms = numbers.length;
    if (nAtoms <= 0) throw new Error("Empty molecule.");
    if (!tangentUnit || tangentUnit.length !== nAtoms * 3) {
      throw new Error("HVP tangent vector must have length 3 * nAtoms.");
    }

    const atype = new Int32Array(nAtoms);
    const coordsF32 = new Float32Array(nAtoms * 3);
    const tangentF32 = new Float32Array(nAtoms * 3);
    const coordsAng = new Float64Array(nAtoms * 3);
    for (let i = 0; i < nAtoms; i++) {
      const z = numbers[i];
      if (z <= 0 || z >= zToType.length || zToType[z] < 0) {
        throw new Error(`Atomic number Z=${z} is not supported by ${manifest.display_name}.`);
      }
      atype[i] = zToType[z];
      const ax = coordsBohr[i * 3 + 0] * ANGSTROM_PER_BOHR;
      const ay = coordsBohr[i * 3 + 1] * ANGSTROM_PER_BOHR;
      const az = coordsBohr[i * 3 + 2] * ANGSTROM_PER_BOHR;
      coordsAng[i * 3 + 0] = ax;
      coordsAng[i * 3 + 1] = ay;
      coordsAng[i * 3 + 2] = az;
      coordsF32[i * 3 + 0] = ax;
      coordsF32[i * 3 + 1] = ay;
      coordsF32[i * 3 + 2] = az;
      tangentF32[i * 3 + 0] = tangentUnit[i * 3 + 0];
      tangentF32[i * 3 + 1] = tangentUnit[i * 3 + 1];
      tangentF32[i * 3 + 2] = tangentUnit[i * 3 + 2];
    }

    let symExtents;
    let srcList = null;
    let dstList = null;
    let nEdges = 0;
    let dpa3Nlist = null;
    let dpa3Mask = null;
    let sparseNea = null;

    if (isDpa3SparseNea) {
      sparseNea = buildDpa3SparseNeaInputs(coordsAng, nAtoms, rcut, aRcut, eSel, aSel);
      symExtents = [nAtoms, sparseNea.nEdges, sparseNea.nAngles];
    } else if (isDpa3Nlist) {
      const totalSlots = nAtoms * eSel;
      dpa3Nlist = new Int32Array(totalSlots);
      dpa3Mask = new Uint32Array(totalSlots);
      const rowNbors = [];
      for (let i = 0; i < nAtoms; i++) {
        rowNbors.length = 0;
        const xi = coordsAng[i * 3 + 0];
        const yi = coordsAng[i * 3 + 1];
        const zi = coordsAng[i * 3 + 2];
        for (let j = 0; j < nAtoms; j++) {
          if (i === j) continue;
          const dx = coordsAng[j * 3 + 0] - xi;
          const dy = coordsAng[j * 3 + 1] - yi;
          const dz = coordsAng[j * 3 + 2] - zi;
          const r2 = dx * dx + dy * dy + dz * dz;
          if (r2 < rcut2) rowNbors.push([r2, j]);
        }
        rowNbors.sort((a, b) => (a[0] - b[0]) || (a[1] - b[1]));
        const keep = Math.min(rowNbors.length, eSel);
        const base = i * eSel;
        for (let k = 0; k < keep; k++) {
          dpa3Nlist[base + k] = rowNbors[k][1];
          dpa3Mask[base + k] = 1;
        }
      }
      symExtents = [nAtoms];
    } else {
      srcList = [];
      dstList = [];
      for (let i = 0; i < nAtoms; i++) {
        const xi = coordsAng[i * 3 + 0];
        const yi = coordsAng[i * 3 + 1];
        const zi = coordsAng[i * 3 + 2];
        for (let j = 0; j < nAtoms; j++) {
          if (i === j) continue;
          const dx = coordsAng[j * 3 + 0] - xi;
          const dy = coordsAng[j * 3 + 1] - yi;
          const dz = coordsAng[j * 3 + 2] - zi;
          if (dx * dx + dy * dy + dz * dz < rcut2) {
            srcList.push(j);
            dstList.push(i);
          }
        }
      }
      nEdges = srcList.length;
      symExtents = [nAtoms, nEdges];
    }

    const {offsets: slotOffsets, wordCounts: slotWords, peakWords} = packWorkArenaSlots(plan, symExtents);
    ensureWorkArena(peakWords);

    const slotMetaCpu = new Uint32Array(slotMetaLen);
    for (let s = 0; s < nSyms; s++) slotMetaCpu[s] = symExtents[s] >>> 0;
    for (let s = 0; s < nSlots; s++) slotMetaCpu[nSyms + s] = slotOffsets[s] >>> 0;
    device.queue.writeBuffer(slotMetaBuf, 0, slotMetaCpu.buffer, 0, slotMetaLen * 4);

    const writeInput = (name, typedArr) => {
      const desc = plan.inputs?.[name];
      if (!desc || typedArr.byteLength === 0) return;
      const byteOff = slotOffsets[desc.slot] * 4;
      device.queue.writeBuffer(workBuf, byteOff, typedArr.buffer, typedArr.byteOffset, typedArr.byteLength);
    };
    writeInput("coords", coordsF32);
    writeInput("d_coords", tangentF32);
    writeInput("atype", atype);
    if (isDpa3SparseNea) {
      writeInput("edge_i", sparseNea.edgeI);
      writeInput("edge_j", sparseNea.edgeJ);
      writeInput("edge_mask", sparseNea.edgeMask);
      writeInput("angle_n", sparseNea.angleN);
      writeInput("angle_eij", sparseNea.angleEij);
      writeInput("angle_eik", sparseNea.angleEik);
      writeInput("angle_mask", sparseNea.angleMask);
    } else if (isDpa3Nlist) {
      writeInput("nlist", dpa3Nlist);
      writeInput("nlist_mask", dpa3Mask);
    } else if (nEdges > 0) {
      writeInput("src_idx", Int32Array.from(srcList));
      writeInput("dst_idx", Int32Array.from(dstList));
      if (plan.inputs?.edge_mask) {
        const mask = new Uint32Array(nEdges);
        mask.fill(1);
        writeInput("edge_mask", mask);
      }
    }
    if (plan.inputs?.charge_idx) {
      const cbin = clampInt(Math.round(Number(charge)) + chargeOffset, 0, maxChargeBin);
      writeInput("charge_idx", new Int32Array([cbin]));
    }
    if (plan.inputs?.spin_idx) {
      const sbin = clampInt(Math.round(Number(multiplicity)), 0, maxSpinBin);
      writeInput("spin_idx", new Int32Array([sbin]));
    }
    if (plan.inputs?.fparam) {
      writeInput("fparam", new Float32Array([Number(charge), Number(multiplicity)]));
    }

    const encodedOps = [];
    let uIdx = 0;
    for (const disp of plan.dispatches) {
      if (disp.kind === "clear_slot") {
        const nWords = slotWords[disp.slot];
        if (nWords > 0) {
          encodedOps.push({kind: "clear", byteOff: slotOffsets[disp.slot] * 4, byteLen: nWords * 4});
        }
        continue;
      }
      const base = (uIdx * UNIFORM_STRIDE_BYTES) >>> 2;
      const dynOff = uIdx * UNIFORM_STRIDE_BYTES;
      uIdx += 1;
      if (disp.kind === "gemm_f32") {
        const batch = evalSymDim(disp.batch, symExtents);
        const m = evalSymDim(disp.m, symExtents);
        const n = evalSymDim(disp.n, symExtents);
        const k = evalSymDim(disp.k, symExtents);
        if (batch <= 0 || m <= 0 || n <= 0) continue;
        const aOff = disp.a_is_weight ? disp.a_ref : slotOffsets[disp.a_ref];
        const bOff = disp.b_is_weight ? disp.b_ref : slotOffsets[disp.b_ref];
        const cOff = slotOffsets[disp.c_slot];
        const flags =
          (disp.trans_a ? 1 : 0) |
          (disp.trans_b ? 2 : 0) |
          (disp.a_is_weight ? 4 : 0) |
          (disp.b_is_weight ? 8 : 0);
        f32BitsF[0] = disp.alpha;
        stepParamsCpu[base + 0] = aOff >>> 0;
        stepParamsCpu[base + 1] = bOff >>> 0;
        stepParamsCpu[base + 2] = cOff >>> 0;
        stepParamsCpu[base + 3] = flags >>> 0;
        stepParamsCpu[base + 4] = batch >>> 0;
        stepParamsCpu[base + 5] = m >>> 0;
        stepParamsCpu[base + 6] = n >>> 0;
        stepParamsCpu[base + 7] = k >>> 0;
        stepParamsCpu[base + 8] = f32BitsU[0] >>> 0;
        stepParamsCpu[base + 9] = 0;
        encodedOps.push({
          kind: "dispatch",
          pipe: pipelines.get(`${disp.module}:${disp.entry_point}`),
          dynOff,
          wx: Math.ceil(n / 32),
          wy: Math.ceil(m / 32),
          wz: batch,
        });
      } else {
        const total = evalSymDim(disp.total, symExtents);
        if (total <= 0) continue;
        const wgSize = disp.workgroup_size ?? 128;
        const totalWg = Math.ceil(total / wgSize);
        const gridX = Math.min(totalWg, profile.maxWorkgroups);
        const gridY = Math.ceil(totalWg / gridX);
        stepParamsCpu[base + 0] = total >>> 0;
        stepParamsCpu[base + 1] = gridX >>> 0;
        stepParamsCpu[base + 2] = 0;
        stepParamsCpu[base + 3] = 0;
        encodedOps.push({
          kind: "dispatch",
          pipe: pipelines.get(`${disp.module}:${disp.entry_point}`),
          dynOff,
          wx: gridX,
          wy: gridY,
          wz: 1,
        });
      }
    }
    if (uIdx > 0) {
      device.queue.writeBuffer(stepParamsBuf, 0, stepParamsCpu.buffer, 0, uIdx * UNIFORM_STRIDE_BYTES);
    }

    const hvpBytes = nAtoms * 3 * hvpOut.words_per_elem * 4;
    ensureReadback(hvpBytes);

    const chunkCap = profile.maxDispatchesPerSubmit;
    let enc = device.createCommandEncoder({label: "gqc-mlip-hvp-eval"});
    let opsInChunk = 0;
    for (const op of encodedOps) {
      if (op.kind === "clear") {
        enc.clearBuffer(workBuf, op.byteOff, op.byteLen);
      } else {
        const pass = enc.beginComputePass();
        pass.setPipeline(op.pipe);
        pass.setBindGroup(0, bindGroup, [op.dynOff]);
        pass.dispatchWorkgroups(op.wx, op.wy, op.wz);
        pass.end();
      }
      opsInChunk += 1;
      if (chunkCap > 0 && opsInChunk >= chunkCap) {
        device.queue.submit([enc.finish()]);
        enc = device.createCommandEncoder({label: "gqc-mlip-hvp-eval-chunk"});
        opsInChunk = 0;
      }
    }
    enc.copyBufferToBuffer(workBuf, slotOffsets[hvpOut.slot] * 4, readbackBuf, 0, hvpBytes);
    device.queue.submit([enc.finish()]);

    await readbackBuf.mapAsync(MAP_READ, 0, hvpBytes);
    const out = new Float64Array(nAtoms * 3);
    try {
      const mapped = readbackBuf.getMappedRange(0, hvpBytes);
      const hF32 = new Float32Array(mapped, 0, nAtoms * 3 * hvpOut.words_per_elem);
      if (hvpOut.dtype === "float64") {
        for (let i = 0; i < nAtoms * 3; i++) {
          const val = (hF32[i * 2] + hF32[i * 2 + 1]) * HESSIAN_EV_ANG2_TO_HARTREE_BOHR2;
          if (!Number.isFinite(val)) throw new Error("WebGPU MLIP HVP produced non-finite value.");
          out[i] = val;
        }
      } else {
        for (let i = 0; i < nAtoms * 3; i++) {
          const val = hF32[i] * HESSIAN_EV_ANG2_TO_HARTREE_BOHR2;
          if (!Number.isFinite(val)) throw new Error("WebGPU MLIP HVP produced non-finite value.");
          out[i] = val;
        }
      }
    } finally {
      readbackBuf.unmap();
    }
    return out;
  }

  return {
    manifest,
    backend: "webgpu",
    adapterLabel: formatWebGpuAdapterLabel(handle.info),
    isAsync: true,
    maxArenaBytes: profile.maxArenaBytes,
    getLastArenaBytes: () => lastArenaBytes,
    releaseWorkArena,
    evaluateHvp: evaluateHvpBohr,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      weightsBuf.destroy();
      slotMetaBuf.destroy();
      stepParamsBuf.destroy();
      releaseWorkArena();
      readbackBuf?.destroy?.();
      if (ownsDevice) handle.destroy();
    },
  };
}
