// @ts-check
// Pure data builder for story scene 4: user WebGPU medians next to CUDA qsim and qsim-fused.
// Uses only measurements.js and engine-free exports from api.js (never creates an engine).

import { BENCH_FAMILIES, CUDA_REFERENCE, pairReference, referenceTimes } from '../../engine/api.js';
import { formatLogTick } from '../charts.js';
import { readMeasurements } from '../measurements.js';

/** @typedef {import('../../engine/api.js').BenchFamily} BenchFamily */
/** @typedef {import('../measurements.js').SavedMeasurement} SavedMeasurement */
/** @typedef {{
 *    kind: 'qsim' | 'qsim-fused' | 'webgpu',
 *    label: string,
 *    ms: number,
 *    fuse: number | null,
 *    ratio: number | null,
 *    reps: number | null,
 *    adapter: string | null,
 *    date: string | null,
 *  }} BenchmarkBar */
/** @typedef {{
 *    family: BenchFamily,
 *    familyLabel: string,
 *    n: number,
 *    bars: BenchmarkBar[],
 *    unmatched: Array<{ fuse: number, ms: number, reason: string }>,
 *  }} BenchmarkGroup */
/** @typedef {{ lo: number, hi: number, minExp: number, maxExp: number, ticks: number[] }} LogMsDomain */
/** @typedef {{
 *    hasMeasurements: boolean,
 *    groups: BenchmarkGroup[],
 *    domain: LogMsDomain,
 *    meta: typeof CUDA_REFERENCE.meta,
 *    referenceLine: string,
 *    overheadLine: string,
 *    ratioNote: string,
 *    adapters: string[],
 *  }} BenchmarksSceneData */

const PROBE_MIN = 2;
const PROBE_MAX = 30;

/** Discover the smallest M4 size with reference rows for `family`.
 *  @param {BenchFamily} family @returns {number | null} */
export function defaultSizeForFamily(family) {
  for (let n = PROBE_MIN; n <= PROBE_MAX; n++) {
    if (referenceTimes(family, n) !== null) return n;
  }
  return null;
}

/** Build the base-10 log axis domain for positive ms values.
 *  @param {number[]} values @returns {LogMsDomain} */
export function logMsDomain(values) {
  const positive = values.filter((v) => Number.isFinite(v) && v > 0);
  let minExp = positive.length ? Math.floor(Math.log10(Math.min(...positive))) : -1;
  let maxExp = positive.length ? Math.ceil(Math.log10(Math.max(...positive))) : 1;
  if (maxExp <= minExp) maxExp = minExp + 1;
  /** @type {number[]} */
  const ticks = [];
  for (let e = minExp; e <= maxExp; e++) {
    ticks.push(e < 0 ? Number((10 ** e).toFixed(-e)) : 10 ** e);
  }
  return { lo: ticks[0], hi: ticks[ticks.length - 1], minExp, maxExp, ticks };
}

/** Map a positive ms value to a fraction in [0, 1] on a log10 domain.
 *  @param {number} ms @param {LogMsDomain} domain @returns {number} */
export function logBarFraction(ms, domain) {
  if (!(ms > 0) || !Number.isFinite(ms)) return 0;
  const span = domain.maxExp - domain.minExp || 1;
  return Math.max(0.02, Math.min(1, (Math.log10(ms) - domain.minExp) / span));
}

/** Format a log-axis ms tick using the shared power-of-10 formatter.
 *  @param {number} value @returns {string} */
export function formatMsTick(value) {
  return formatLogTick(value);
}

/** Build the CUDA reference header strings solely from `CUDA_REFERENCE.meta`.
 *  @param {typeof CUDA_REFERENCE.meta} [meta] */
export function formatBenchReferenceLines(meta = CUDA_REFERENCE.meta) {
  return {
    referenceLine: `Reference: ${meta.gpu}, ${meta.precision}, median of ${meta.rounds} rounds, measured ${meta.date}.`,
    overheadLine: 'The ratio mixes hardware, browser and API overhead.',
    ratioNote: 'Ratio = WebGPU median / CUDA median (above 1 means WebGPU took longer).',
  };
}

/** Pair one saved measurement with its like-for-like CUDA row through `pairReference`.
 *  @param {SavedMeasurement} entry */
function pairSaved(entry) {
  return pairReference(entry.family, {
    numQubits: entry.n,
    medianMs: entry.medianMs,
    fusion: entry.fuse === 0 ? null : { maxQubits: entry.fuse },
  });
}

/** Build scene-4 groups, bars, and axis domain from validated saved measurements (or defaults).
 *  @param {SavedMeasurement[]} [measurements]
 *  @returns {BenchmarksSceneData} */
export function buildBenchmarksSceneData(measurements = readMeasurements()) {
  const meta = CUDA_REFERENCE.meta;
  const lines = formatBenchReferenceLines(meta);
  const familyOrder = new Map(BENCH_FAMILIES.map((f, idx) => [f.id, idx]));
  const familyLabel = (/** @type {BenchFamily} */ id) => BENCH_FAMILIES.find((f) => f.id === id)?.label ?? id;

  /** @type {Array<{ family: BenchFamily, n: number, entries: SavedMeasurement[] }>} */
  const targets = [];
  if (measurements.length > 0) {
    /** @type {Map<string, { family: BenchFamily, n: number, entries: SavedMeasurement[] }>} */
    const byKey = new Map();
    for (const entry of measurements) {
      const key = `${entry.family}:${entry.n}`;
      let slot = byKey.get(key);
      if (!slot) {
        slot = { family: entry.family, n: entry.n, entries: [] };
        byKey.set(key, slot);
      }
      slot.entries.push(entry);
    }
    targets.push(...[...byKey.values()].sort((a, b) => {
      const fo = (familyOrder.get(a.family) ?? 99) - (familyOrder.get(b.family) ?? 99);
      return fo !== 0 ? fo : a.n - b.n;
    }));
  } else {
    for (const fam of BENCH_FAMILIES) {
      const n = defaultSizeForFamily(fam.id);
      if (n !== null) targets.push({ family: fam.id, n, entries: [] });
    }
  }

  /** @type {number[]} */
  const allMs = [];
  /** @type {Set<string>} */
  const adapterSet = new Set();
  /** @type {BenchmarkGroup[]} */
  const groups = [];

  for (const target of targets) {
    const times = referenceTimes(target.family, target.n);
    if (!times) continue;
    /** @type {BenchmarkBar[]} */
    const bars = [];
    /** @type {Array<{ fuse: number, ms: number, reason: string }>} */
    const unmatched = [];

    const unfusedRef = times.qsim;
    if (typeof unfusedRef === 'number' && Number.isFinite(unfusedRef) && unfusedRef > 0) {
      bars.push({
        kind: 'qsim',
        label: 'CUDA qsim (off)',
        ms: unfusedRef,
        fuse: null,
        ratio: null,
        reps: null,
        adapter: null,
        date: meta.date,
      });
      allMs.push(unfusedRef);
    }

    const unfusedEntry = target.entries.find((e) => e.fuse === 0);
    if (unfusedEntry) {
      const pair = pairSaved(unfusedEntry);
      if (pair.backend === 'qsim') {
        bars.push({
          kind: 'webgpu',
          label: 'WebGPU (off)',
          ms: pair.webMs,
          fuse: null,
          ratio: pair.ratio,
          reps: unfusedEntry.reps,
          adapter: unfusedEntry.adapter,
          date: unfusedEntry.date,
        });
        allMs.push(pair.webMs);
        adapterSet.add(unfusedEntry.adapter);
      }
    }

    const fusedRef = times['qsim-fused'];
    if (typeof fusedRef === 'number' && Number.isFinite(fusedRef) && fusedRef > 0) {
      bars.push({
        kind: 'qsim-fused',
        label: `CUDA qsim-fused (K=${meta.fuse})`,
        ms: fusedRef,
        fuse: meta.fuse,
        ratio: null,
        reps: null,
        adapter: null,
        date: meta.date,
      });
      allMs.push(fusedRef);
    }

    for (const entry of target.entries) {
      if (entry.fuse === 0) continue;
      const pair = pairSaved(entry);
      if (pair.backend === 'qsim-fused') {
        bars.push({
          kind: 'webgpu',
          label: `WebGPU (K=${pair.fuse})`,
          ms: pair.webMs,
          fuse: pair.fuse,
          ratio: pair.ratio,
          reps: entry.reps,
          adapter: entry.adapter,
          date: entry.date,
        });
        allMs.push(pair.webMs);
        adapterSet.add(entry.adapter);
      } else if (pair.backend === null) {
        unmatched.push({ fuse: entry.fuse, ms: entry.medianMs, reason: pair.reason });
      }
    }

    if (bars.length > 0 || unmatched.length > 0) {
      groups.push({
        family: target.family,
        familyLabel: familyLabel(target.family),
        n: target.n,
        bars,
        unmatched,
      });
    }
  }

  return {
    hasMeasurements: measurements.length > 0,
    groups,
    domain: logMsDomain(allMs),
    meta,
    ...lines,
    adapters: [...adapterSet],
  };
}

/** Build the three scroll steps for scene 4.
 *  @param {BenchmarksSceneData} data
 *  @returns {Array<{ key: string, focus: 'qsim' | 'fused' | 'webgpu', title: string, badge: string, copy: string }>} */
export function buildBenchmarksSteps(data) {
  return [
    {
      key: 'qsim',
      focus: 'qsim',
      title: 'Unfused baseline',
      badge: 'qsim',
      copy: `CUDA qsim without fusion on ${data.meta.gpu} (${data.meta.precision}, median of ${data.meta.rounds} rounds) sets the baseline on a log time axis.`,
    },
    {
      key: 'fused',
      focus: 'fused',
      title: `Fused at K = ${data.meta.fuse}`,
      badge: `qsim-fused`,
      copy: `CUDA qsim-fused (${data.meta.fuseMode}, K=${data.meta.fuse}) sits beside qsim. Only matching fusion settings are paired for ratios.`,
    },
    {
      key: 'webgpu',
      focus: 'webgpu',
      title: data.hasMeasurements ? 'Your WebGPU medians' : 'No WebGPU run yet',
      badge: data.hasMeasurements ? `${data.groups.length} size${data.groups.length === 1 ? '' : 's'}` : 'reference only',
      copy: data.hasMeasurements
        ? `Amber bars show this tab's saved WebGPU medians paired like-for-like with CUDA. ${data.ratioNote}`
        : 'Benchmark an M4 circuit in the Simulator or Compare view on WebGPU to plot your own medians beside these reference bars.',
    },
  ];
}
