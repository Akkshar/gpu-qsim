// @ts-check
// Pure scroll-chapter calculations and copy for web/index.html (#doubling, #pairs, #open).
// No DOM and no WebGL, so `node --test` can check every rule directly.

import { stateBytes } from '../engine/api.js';
import { formatByteSize } from './format.js';

/** Clamp x to [a, b]. @param {number} x @param {number} [a] @param {number} [b] */
export function clamp(x, a = 0, b = 1) {
  return Math.min(b, Math.max(a, x));
}

/** Smooth cubic interpolation. @param {number} a @param {number} b @param {number} x */
export function smoothstep(a, b, x) {
  const t = clamp((x - a) / (b - a));
  return t * t * (3 - 2 * t);
}

/** Linear interpolation. @param {number} a @param {number} b @param {number} t */
export function mix(a, b, t) {
  return a + (b - a) * t;
}

/** Progress 0..1 through a sticky scroll section.
 * @param {number} top @param {number} height @param {number} viewH @param {number} scrollY */
export function chapterProgress(top, height, viewH, scrollY) {
  const span = height - viewH;
  if (!(span > 0)) return scrollY >= top ? 1 : 0;
  return clamp((scrollY - top) / span);
}

/** Integer qubit count (0..maxQubits) for chapter 1 from scroll progress 0..1.
 *  Reaches fieldQubits at ~73% of the chapter, then counts the remaining wires to maxQubits.
 * @param {number} progress @param {number} maxQubits @param {number} fieldQubits @param {boolean} [reduced] */
export function doublingQubits(progress, maxQubits, fieldQubits, reduced = false) {
  if (reduced) return maxQubits;
  const p = clamp(progress);
  const drawLimit = Math.min(fieldQubits, maxQubits);
  if (p <= 0.73) return Math.min(drawLimit, Math.floor((clamp((p - 0.03) / 0.7) * drawLimit) + 1e-6));
  const extra = Math.max(0, maxQubits - drawLimit);
  return Math.min(maxQubits, drawLimit + Math.round(clamp((p - 0.76) / 0.19) * extra));
}

/** Text and drawn qubit count for chapter 1 ("Each qubit doubles it").
 * @param {number} n @param {number} fieldQubits @param {number} maxQubits */
export function doublingCopy(n, fieldQubits, maxQubits) {
  const count = 2 ** n;
  const drawLimit = Math.min(fieldQubits, maxQubits);
  const cubeQubits = Math.min(n, drawLimit);
  const noteText =
    n === 0
      ? 'One amplitude. Keep scrolling to add qubits.'
      : n <= drawLimit
        ? 'Each new wire is a qubit. The new half slides out of the old one, and memory doubles with it.'
        : `The cube stops at ${drawLimit} qubits so laptops can draw it; the other ${n - drawLimit} are not drawn. The wires and simulator continue to ${maxQubits} if your GPU has the memory.`;
  return {
    cubeQubits,
    qubitsLabel: `${n} qubit${n === 1 ? '' : 's'}`,
    countText: count.toLocaleString('en'),
    bytesText: `${formatByteSize(stateBytes(n))} at single precision`,
    noteText,
  };
}

/** Readout values and screen-reader announcement for chapter 2 ("A gate swaps partners").
 * @param {number} k @param {number} fieldQubits */
export function partnerCopy(k, fieldQubits) {
  const maxK = Math.max(0, fieldQubits - 1);
  const clampedK = Math.min(maxK, Math.max(0, Math.floor(k)));
  const stride = 2 ** clampedK;
  const pairs = fieldQubits > 0 ? 2 ** (fieldQubits - 1) : 0;
  const strideText = stride.toLocaleString('en');
  const bytesText = formatByteSize(stateBytes(clampedK));
  const pairsText = pairs.toLocaleString('en');
  return {
    k: clampedK,
    maxK,
    valueText: String(clampedK),
    strideText,
    bytesText,
    pairsText,
    announcement: `Target qubit ${clampedK}: stride ${strideText}, ${bytesText} apart in memory, ${pairsText} pairs.`,
  };
}

/** @typedef {{ top: number, h: number }} SectionBox */
/** @typedef {'hero' | 'doubling' | 'pairs' | 'open' | 'pale'} SceneMode */

/** Pure mapping from scrollY to every visual state on web/index.html.
 * @param {{
 *   scrollY: number,
 *   viewH: number,
 *   reduced: boolean,
 *   sections: { hero: SectionBox, doubling: SectionBox, pairs: SectionBox, open: SectionBox, pale: SectionBox },
 *   fieldQubits: number,
 *   maxDoublingQubits: number,
 *   k: number,
 * }} input */
export function sceneForScroll({ scrollY, viewH, reduced, sections, fieldQubits, maxDoublingQubits, k }) {
  const y = Math.max(0, scrollY);
  const safeK = Math.min(Math.max(0, fieldQubits - 1), Math.max(0, Math.floor(k)));
  const barCutoff = sections.pale.top - 56;

  if (reduced) {
    const paleBar = y >= sections.open.top - 56;
    const mode = /** @type {SceneMode} */ (
      y >= sections.open.top - viewH * 0.2 ? 'pale'
        : y >= sections.pairs.top - viewH * 0.4 ? 'pairs'
          : y >= sections.doubling.top - viewH * 0.4 ? 'doubling' : 'hero'
    );
    const doubling = mode === 'doubling';
    const pairs = mode === 'pairs';
    return {
      mode,
      scroll: 0,
      shownQubits: maxDoublingQubits,
      cubeQubits: doubling ? Math.min(fieldQubits, maxDoublingQubits) : fieldQubits,
      wires: doubling ? maxDoublingQubits : fieldQubits,
      gates: mode === 'hero' ? 1 : 0,
      target: pairs ? safeK : null,
      light: 0,
      plateOpen: 1,
      plateOpacity: 1,
      paleActive: false,
      paleBar,
      doublingProgress: 1,
      openProgress: 1,
    };
  }

  const d = chapterProgress(sections.doubling.top, sections.doubling.h, viewH, y);
  const o = chapterProgress(sections.open.top, sections.open.h, viewH, y);
  const paleActive = y >= sections.open.top + (sections.open.h - viewH) * 0.72;
  const paleBar = paleActive || y >= barCutoff;

  if (y < sections.doubling.top - viewH * 0.25) {
    return {
      mode: /** @type {SceneMode} */ ('hero'),
      scroll: clamp(y / Math.max(1, sections.hero.h)),
      shownQubits: 0,
      cubeQubits: fieldQubits,
      wires: fieldQubits,
      gates: 1,
      target: null,
      light: 0,
      plateOpen: 0,
      plateOpacity: 0,
      paleActive: false,
      paleBar: false,
      doublingProgress: 0,
      openProgress: 0,
    };
  }

  if (y < sections.pairs.top - viewH * 0.25) {
    const shownQubits = doublingQubits(d, maxDoublingQubits, fieldQubits, false);
    return {
      mode: /** @type {SceneMode} */ ('doubling'),
      scroll: d * 0.6,
      shownQubits,
      cubeQubits: Math.min(shownQubits, fieldQubits),
      wires: shownQubits,
      gates: 0,
      target: null,
      light: 0,
      plateOpen: 0,
      plateOpacity: 0,
      paleActive: false,
      paleBar: false,
      doublingProgress: d,
      openProgress: 0,
    };
  }

  const plateOpen = smoothstep(0, 0.72, o);
  const plateOpacity = y < sections.open.top ? smoothstep(sections.open.top - viewH * 0.45, sections.open.top, y) : 1;

  if (y < sections.open.top - viewH * 0.15) {
    return {
      mode: /** @type {SceneMode} */ ('pairs'),
      scroll: 0.6,
      shownQubits: fieldQubits,
      cubeQubits: fieldQubits,
      wires: fieldQubits,
      gates: 0,
      target: safeK,
      light: 0,
      plateOpen: 0,
      plateOpacity: 0,
      paleActive: false,
      paleBar: false,
      doublingProgress: 1,
      openProgress: 0,
    };
  }

  if (!paleActive) {
    return {
      mode: /** @type {SceneMode} */ ('open'),
      scroll: 0.6,
      shownQubits: fieldQubits,
      cubeQubits: fieldQubits,
      wires: fieldQubits,
      gates: 0,
      target: safeK,
      light: 0,
      plateOpen,
      plateOpacity,
      paleActive: false,
      paleBar,
      doublingProgress: 1,
      openProgress: o,
    };
  }

  return {
    mode: /** @type {SceneMode} */ ('pale'),
    scroll: 0.6,
    shownQubits: fieldQubits,
    cubeQubits: fieldQubits,
    wires: fieldQubits,
    gates: 0,
    target: null,
    light: smoothstep(0.72, 1, o),
    plateOpen: 1,
    plateOpacity: 1,
    paleActive: true,
    paleBar: true,
    doublingProgress: 1,
    openProgress: o,
  };
}
