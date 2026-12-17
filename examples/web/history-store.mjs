/** Persistent IndexedDB calculation history store for the Web Workbench.
 *
 * Uses IndexedDB (`generativeqc-history-v1`, object store `records`) with an
 * automatic in-memory fallback when IndexedDB is unavailable (e.g. Node unit
 * tests or restricted private-browsing contexts).
 *
 * Large volumetric 3D cube/density grids are stripped before persistence so
 * browser storage stays compact while preserving energies, geometries, forces,
 * SCF/optimization trajectories, vibrational spectra, electronic properties,
 * orbital energy tables, and job logs for instant one-click restore.
 */

import {elements} from "./molecule.mjs";

export const HISTORY_DB_NAME = "generativeqc-history-v1";
export const HISTORY_DB_VERSION = 1;
export const HISTORY_STORE_NAME = "records";
export const HISTORY_MAX_RECORDS = 100;

const SUBSCRIPTS = "₀₁₂₃₄₅₆₇₈₉";
const SUBSCRIPT_MAP = Object.fromEntries([...SUBSCRIPTS].map((ch, idx) => [ch, String(idx)]));

function toSubscript(count) {
  if (count <= 1) return "";
  return String(count).replace(/\d/g, digit => SUBSCRIPTS[Number(digit)]);
}

/** Normalize Unicode subscript digits back to ASCII so searching "H2O" matches "H₂O". */
export function normalizeFormulaSearch(text) {
  return String(text ?? "")
    .replace(/[₀-₉]/g, ch => SUBSCRIPT_MAP[ch] ?? ch)
    .replace(/ω/g, "w")
    .replace(/²/g, "2")
    .toLowerCase()
    .trim();
}

/** Compute canonical Hill-system chemical formula (C first, H second, then alphabetical). */
export function computeHillFormula(numbers) {
  if (!Array.isArray(numbers) || !numbers.length) return "";
  const counts = new Map();
  for (const z of numbers) {
    const sym = elements[z] ?? `Z${z}`;
    counts.set(sym, (counts.get(sym) ?? 0) + 1);
  }
  const order = [];
  if (counts.has("C")) {
    order.push("C");
    if (counts.has("H")) order.push("H");
  }
  const rest = [...counts.keys()].filter(sym => !order.includes(sym)).sort();
  order.push(...rest);
  return order.map(sym => `${sym}${toSubscript(counts.get(sym))}`).join("");
}

/** Deep-clone a calculation result while stripping bulky volumetric Float32/Float64
 * cube grids so IndexedDB records stay small and fast to restore. */
export function sanitizeResultSnapshot(result) {
  if (!result || typeof result !== "object") return null;
  const clean = value => {
    if (value === null || value === undefined) return value;
    if (typeof value === "number" || typeof value === "string" || typeof value === "boolean") return value;
    if (ArrayBuffer.isView(value)) {
      // Never persist multi-megabyte volumetric buffers; keep small coordinate/force vectors.
      return value.length <= 4096 ? Array.from(value) : undefined;
    }
    if (Array.isArray(value)) {
      return value.map(clean).filter(item => item !== undefined);
    }
    if (typeof value === "object") {
      const out = {};
      for (const [key, entry] of Object.entries(value)) {
        if (key === "values" || key === "densityVolume" || key === "cube" || key === "basisData" || key === "auxiliaryData") {
          continue;
        }
        const cleaned = clean(entry);
        if (cleaned !== undefined) out[key] = cleaned;
      }
      return out;
    }
    return undefined;
  };
  const snapshot = clean(result);
  if (Array.isArray(snapshot?.trajectory) && snapshot.trajectory.length > 120) {
    // Keep IndexedDB records compact while preserving initial, evenly spaced, and converged frames.
    const raw = snapshot.trajectory;
    const sampled = [raw[0]];
    const span = raw.length - 1;
    for (let slot = 1; slot < 119; ++slot) {
      const idx = Math.round((slot * span) / 119);
      if (idx > 0 && idx < span && sampled[sampled.length - 1] !== raw[idx]) sampled.push(raw[idx]);
    }
    sampled.push(raw[raw.length - 1]);
    snapshot.trajectory = sampled;
  }
  if (snapshot?.orbitals && typeof snapshot.orbitals === "object") {
    // Live MO grid sampling requires the active WASM orbital state; restored
    // records still display full canonical energies & occupations cleanly.
    snapshot.orbitals = {...snapshot.orbitals, canSample: false};
  }
  return snapshot;
}

function generateId() {
  if (typeof globalThis.crypto?.randomUUID === "function") {
    return globalThis.crypto.randomUUID();
  }
  return `gqc-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 10)}`;
}

function sortNewestFirst(records) {
  return [...records].sort((left, right) => {
    const tRight = Number(right.updatedAt ?? right.createdAt ?? 0);
    const tLeft = Number(left.updatedAt ?? left.createdAt ?? 0);
    if (tRight !== tLeft) return tRight - tLeft;
    return String(right.id).localeCompare(String(left.id));
  });
}

function openIndexedDb(idb) {
  return new Promise((resolve, reject) => {
    try {
      const request = idb.open(HISTORY_DB_NAME, HISTORY_DB_VERSION);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains(HISTORY_STORE_NAME)) {
          db.createObjectStore(HISTORY_STORE_NAME, {keyPath: "id"});
        }
      };
      request.onsuccess = () => resolve(request.result);
      request.onerror = () => reject(request.error ?? new Error("IndexedDB open failed"));
      request.onblocked = () => reject(new Error("IndexedDB open blocked"));
    } catch (error) {
      reject(error);
    }
  });
}

function runTx(db, mode, action) {
  return new Promise((resolve, reject) => {
    const tx = db.transaction(HISTORY_STORE_NAME, mode);
    const store = tx.objectStore(HISTORY_STORE_NAME);
    let result;
    try {
      result = action(store);
    } catch (error) {
      reject(error);
      return;
    }
    tx.oncomplete = () => resolve(result?.result ?? result);
    tx.onerror = () => reject(tx.error ?? new Error("IndexedDB transaction failed"));
    tx.onabort = () => reject(tx.error ?? new Error("IndexedDB transaction aborted"));
  });
}

/** Create a persistent calculation history store backed by IndexedDB with
 * seamless in-memory fallback when IndexedDB is unavailable or blocked. */
export function createHistoryStore({
  indexedDB: idbOverride,
  maxRecords = HISTORY_MAX_RECORDS,
} = {}) {
  const idb = idbOverride === undefined ? globalThis.indexedDB : idbOverride;
  const memory = new Map();
  let dbPromise = null;
  let useMemory = !idb || typeof idb.open !== "function";

  async function getDb() {
    if (useMemory) return null;
    if (!dbPromise) {
      dbPromise = openIndexedDb(idb).catch(() => {
        useMemory = true;
        return null;
      });
    }
    return dbPromise;
  }

  async function list() {
    const db = await getDb();
    if (!db) return sortNewestFirst(memory.values());
    try {
      const rows = await runTx(db, "readonly", store => store.getAll());
      return sortNewestFirst(Array.isArray(rows) ? rows : []);
    } catch {
      useMemory = true;
      return sortNewestFirst(memory.values());
    }
  }

  async function get(id) {
    if (!id) return null;
    const db = await getDb();
    if (!db) return memory.get(id) ?? null;
    try {
      return (await runTx(db, "readonly", store => store.get(id))) ?? null;
    } catch {
      useMemory = true;
      return memory.get(id) ?? null;
    }
  }

  async function pruneOverflow() {
    const all = await list();
    if (all.length <= maxRecords) return 0;
    const excess = all.slice(maxRecords);
    const db = await getDb();
    if (!db) {
      for (const item of excess) memory.delete(item.id);
      return excess.length;
    }
    try {
      await runTx(db, "readwrite", store => {
        for (const item of excess) store.delete(item.id);
      });
      return excess.length;
    } catch {
      for (const item of excess) memory.delete(item.id);
      return excess.length;
    }
  }

  async function save(input) {
    const now = Date.now();
    const formula = input.formula || computeHillFormula(input.numbers ?? input.resultSnapshot?.numbers ?? []);
    const method = String(input.method ?? "");
    const basis = input.basis ?? null;
    const defaultTitle = formula ? `${formula} · ${method.toUpperCase()}` : method.toUpperCase() || "Calculation";
    const record = {
      id: input.id || generateId(),
      title: String(input.title ?? "").trim() || defaultTitle,
      formula,
      atomCount: Number(input.atomCount ?? input.numbers?.length ?? input.resultSnapshot?.numbers?.length ?? 0),
      createdAt: Number(input.createdAt ?? now),
      updatedAt: Number(input.updatedAt ?? input.createdAt ?? now),
      method,
      basis,
      auxiliaryBasis: input.auxiliaryBasis ?? null,
      scfDensityFitting: Boolean(input.scfDensityFitting),
      presetId: input.presetId ?? "custom",
      charge: Number(input.charge ?? 0),
      multiplicity: Number(input.multiplicity ?? 1),
      grid: input.grid ?? null,
      task: input.task || (input.resultSnapshot?.optimized ? "optimize" : "singlepoint"),
      energy: Number.isFinite(input.energy) ? Number(input.energy) : null,
      homoLumoGap: Number.isFinite(input.homoLumoGap) ? Number(input.homoLumoGap) : null,
      elapsedSeconds: Number.isFinite(input.elapsedSeconds) ? Number(input.elapsedSeconds) : 0,
      xyz: String(input.xyz ?? ""),
      resultSnapshot: sanitizeResultSnapshot(input.resultSnapshot),
      jobLogEntry: String(input.jobLogEntry ?? ""),
    };
    const db = await getDb();
    if (!db) {
      memory.set(record.id, record);
    } else {
      try {
        await runTx(db, "readwrite", store => store.put(record));
      } catch {
        useMemory = true;
        memory.set(record.id, record);
      }
    }
    await pruneOverflow();
    return record;
  }

  async function rename(id, newTitle) {
    const cleaned = String(newTitle ?? "").trim();
    if (!id || !cleaned) return null;
    const existing = await get(id);
    if (!existing) return null;
    const updated = {...existing, title: cleaned, updatedAt: Date.now()};
    const db = await getDb();
    if (!db) {
      memory.set(id, updated);
      return updated;
    }
    try {
      await runTx(db, "readwrite", store => store.put(updated));
      return updated;
    } catch {
      useMemory = true;
      memory.set(id, updated);
      return updated;
    }
  }

  async function remove(id) {
    if (!id) return false;
    const db = await getDb();
    if (!db) return memory.delete(id);
    try {
      await runTx(db, "readwrite", store => store.delete(id));
      return true;
    } catch {
      useMemory = true;
      return memory.delete(id);
    }
  }

  async function clear() {
    memory.clear();
    const db = await getDb();
    if (!db) return;
    try {
      await runTx(db, "readwrite", store => store.clear());
    } catch {
      useMemory = true;
    }
  }

  async function search(query, preloadedRecords) {
    const records = preloadedRecords ?? await list();
    const tokens = normalizeFormulaSearch(query).split(/\s+/).filter(Boolean);
    if (!tokens.length) return records;
    return records.filter(record => {
      const haystack = normalizeFormulaSearch(
        `${record.title} ${record.formula} ${record.method} ${record.basis ?? ""} ${record.presetId ?? ""}`,
      );
      return tokens.every(token => haystack.includes(token));
    });
  }

  async function exportAllJson() {
    const records = await list();
    return JSON.stringify({
      schema: 1,
      exportedAt: new Date().toISOString(),
      count: records.length,
      records,
    }, null, 2);
  }

  return {
    save,
    list,
    get,
    rename,
    remove,
    clear,
    search,
    exportAllJson,
    isMemoryFallback: () => useMemory,
  };
}
