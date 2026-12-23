// @ts-check
// Saves this tab's WebGPU M4 benchmark medians to sessionStorage for the story page,
// and reads them back with strict validation. Never throws on malformed or unavailable storage.

import {
  BENCHMARK_LIMITS,
  BENCH_FAMILIES,
  MAX_FUSE_QUBITS,
  referenceTimes,
} from '../engine/api.js';

/** @typedef {import('../engine/api.js').BenchFamily} BenchFamily */
/** @typedef {{
 *    family: BenchFamily,
 *    n: number,
 *    fuse: number,
 *    medianMs: number,
 *    reps: number,
 *    adapter: string,
 *    date: string,
 *  }} SavedMeasurement */

export const MEASUREMENTS_KEY = 'gpu-qsim:measurements:v1';
export const MAX_ADAPTER_LEN = 128;
export const MAX_DATE_LEN = 32;
export const MAX_ENTRIES = 64;
const MAX_RAW_BYTES = 65_536;

const VALID_FAMILIES = new Set(BENCH_FAMILIES.map((f) => f.id));
const CONTROL_CHAR_RE = /[\u0000-\u001f\u007f]/;

/** @param {Pick<Storage, 'getItem' | 'setItem'> | undefined} storage */
function resolveStorage(storage) {
  if (storage) return storage;
  try {
    return typeof sessionStorage !== 'undefined' ? sessionStorage : null;
  } catch {
    return null;
  }
}

/** @param {unknown} value @param {number} maxLen @returns {string | null} */
function validString(value, maxLen) {
  if (typeof value !== 'string') return null;
  if (value.length === 0 || value.length > maxLen) return null;
  if (CONTROL_CHAR_RE.test(value)) return null;
  return value;
}

/** Validate a single untrusted measurement entry. Returns a clean copy or null.
 *  @param {unknown} raw @returns {SavedMeasurement | null} */
export function validateMeasurement(raw) {
  if (raw === null || typeof raw !== 'object' || Array.isArray(raw)) return null;
  const obj = /** @type {Record<string, unknown>} */ (raw);

  const family = obj.family;
  if (typeof family !== 'string' || !VALID_FAMILIES.has(/** @type {BenchFamily} */ (family))) return null;
  const fam = /** @type {BenchFamily} */ (family);

  const n = obj.n;
  if (typeof n !== 'number' || !Number.isInteger(n) || referenceTimes(fam, n) === null) return null;

  const fuse = obj.fuse;
  if (typeof fuse !== 'number' || !Number.isInteger(fuse) || fuse < 0 || fuse > MAX_FUSE_QUBITS) return null;

  const medianMs = obj.medianMs;
  if (typeof medianMs !== 'number' || !Number.isFinite(medianMs) || medianMs <= 0) return null;

  const reps = obj.reps;
  if (
    typeof reps !== 'number'
    || !Number.isInteger(reps)
    || reps < BENCHMARK_LIMITS.reps.min
    || reps > BENCHMARK_LIMITS.reps.max
  ) return null;

  const adapter = validString(obj.adapter, MAX_ADAPTER_LEN);
  if (!adapter) return null;

  const date = validString(obj.date, MAX_DATE_LEN);
  if (!date) return null;

  return { family: fam, n, fuse, medianMs, reps, adapter, date };
}

/** Read and validate saved measurements from sessionStorage. Drops invalid entries silently.
 *  @param {Pick<Storage, 'getItem' | 'setItem'>} [storage] @returns {SavedMeasurement[]} */
export function readMeasurements(storage) {
  const store = resolveStorage(storage);
  if (!store) return [];
  /** @type {string | null} */
  let rawText = null;
  try {
    rawText = store.getItem(MEASUREMENTS_KEY);
  } catch {
    return [];
  }
  if (typeof rawText !== 'string' || rawText.length === 0 || rawText.length > MAX_RAW_BYTES) return [];

  /** @type {unknown} */
  let parsed;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return [];
  }
  if (!Array.isArray(parsed)) return [];

  /** @type {SavedMeasurement[]} */
  const out = [];
  const seen = new Set();
  for (const item of parsed) {
    if (out.length >= MAX_ENTRIES) break;
    const clean = validateMeasurement(item);
    if (!clean) continue;
    const key = `${clean.family}:${clean.n}:${clean.fuse}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(clean);
  }
  return out;
}

/** Save one WebGPU benchmark measurement, deduplicating by (family, n, fuse).
 *  Returns true if stored, false if invalid or storage is unavailable.
 *  @param {SavedMeasurement} entry
 *  @param {Pick<Storage, 'getItem' | 'setItem'>} [storage]
 *  @returns {boolean} */
export function saveMeasurement(entry, storage) {
  const trimmedAdapter = typeof entry?.adapter === 'string'
    ? entry.adapter.replace(/[\u0000-\u001f\u007f]/g, ' ').trim().slice(0, MAX_ADAPTER_LEN) || 'WebGPU'
    : '';
  const trimmedDate = typeof entry?.date === 'string'
    ? entry.date.replace(/[\u0000-\u001f\u007f]/g, ' ').trim().slice(0, MAX_DATE_LEN)
    : '';
  const clean = validateMeasurement({ ...entry, adapter: trimmedAdapter, date: trimmedDate });
  if (!clean) return false;

  const store = resolveStorage(storage);
  if (!store) return false;

  const existing = readMeasurements(store).filter(
    (m) => !(m.family === clean.family && m.n === clean.n && m.fuse === clean.fuse),
  );
  const next = [clean, ...existing].slice(0, MAX_ENTRIES);
  try {
    store.setItem(MEASUREMENTS_KEY, JSON.stringify(next));
    return true;
  } catch {
    return false;
  }
}
