// @ts-check

import { formatFusionSkipped, formatMs } from './format.js';

/** @typedef {import('../engine/api.js').EngineInfo} EngineInfo */
/** @typedef {import('../engine/api.js').FusionInfo} FusionInfo */
/** @typedef {{
 *    backend: EngineInfo['backend'],
 *    adapter: string,
 *    lost: boolean,
 *    gpuTimestamps: boolean,
 *    mode: 'idle' | 'run' | 'benchmark',
 *    reps?: number,
 *    warmup?: number,
 *    fusion?: FusionInfo | null,
 *    browser?: string,
 *  }} CaptureSnapshot */

const HOST_CLOCK = 'host clock (performance.now, may be coarsened)';

/** Derive a concise browser name and major version from a user-agent string.
 *  @param {string} [ua] @returns {string} */
export function detectBrowserLabel(ua = typeof navigator !== 'undefined' ? navigator.userAgent : '') {
  const rules = [
    { re: /Edg\/(\d+)/, name: 'Edge' },
    { re: /Chrome\/(\d+)/, name: 'Chrome' },
    { re: /Firefox\/(\d+)/, name: 'Firefox' },
    { re: /Version\/(\d+).*Safari/, name: 'Safari' },
  ];
  for (const { re, name } of rules) {
    const match = re.exec(ua);
    if (match) return `${name} ${match[1]}`;
  }
  return 'Browser';
}

/** Build a snapshot for the empty state from the active engine info.
 *  @param {EngineInfo} info @returns {CaptureSnapshot} */
export function idleSnapshot(info) {
  return {
    backend: info.backend,
    adapter: info.adapter,
    lost: info.lost,
    gpuTimestamps: info.gpuTimestamps,
    mode: 'idle',
  };
}

/** Format the single-line capture header for a captured result (never live rail fields).
 *  @param {CaptureSnapshot} snap @returns {string} */
export function formatCaptureHeader(snap) {
  const browser = snap.browser ?? detectBrowserLabel();
  if (snap.lost) {
    return `${snap.backend === 'webgpu' ? 'WebGPU' : 'CPU'} (lost) · ${snap.adapter} · ${browser}`;
  }
  const backend = snap.backend === 'webgpu' ? 'WebGPU' : 'CPU';
  const clock = snap.gpuTimestamps ? `${HOST_CLOCK} + GPU timestamps` : HOST_CLOCK;
  const parts = [backend, snap.adapter, browser, clock];

  if (snap.mode === 'benchmark') {
    const reps = snap.reps ?? 0;
    const warmup = snap.warmup ?? 0;
    parts.push(`${reps} rep${reps === 1 ? '' : 's'}`);
    parts.push(`${warmup} warm-up`);
  } else if (snap.mode === 'run') {
    parts.push('single cold run');
  }

  if (snap.mode !== 'idle') {
    parts.push(
      snap.fusion?.skippedAbove !== undefined
        ? formatFusionSkipped(snap.fusion.skippedAbove)
        : snap.fusion
        ? `fusion K=${snap.fusion.maxQubits} (best): ${snap.fusion.opsIn} → ${snap.fusion.opsOut} ops, fused in ${formatMs(snap.fusion.ms)}`
        : 'fusion off',
    );
  }

  return parts.join(' · ');
}

/** Render a capture snapshot into the capture header element.
 *  @param {HTMLElement} el @param {CaptureSnapshot} snap */
export function renderCaptureHeader(el, snap) {
  el.textContent = formatCaptureHeader(snap);
}
