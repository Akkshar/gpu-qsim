// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createField } from '../src/field/cube.js';
import { projectIndex } from '../src/field/backdrop.js';

/** Minimal DOM/WebGL2 harness that records uShift, uFit and backdrop wave sources (uS). */
function setup(width = 800, height = 600) {
  /** @type {Map<string, { x: number, y: number }>} */ const u2 = new Map();
  /** @type {Map<string, number>} */ const u1 = new Map();
  /** @type {Float32Array} */ let waveSources = new Float32Array();
  /** @type {FrameRequestCallback[]} */ let rafs = [];
  /** @type {Map<object, string>} */ const locNames = new Map();

  const own = {
    canvas: { width, height },
    getExtension: (/** @type {string} */ name) => (name === 'WEBGL_lose_context' ? { loseContext() {} } : null),
    getShaderParameter: () => true,
    getProgramParameter: () => true,
    getUniformLocation: (/** @type {unknown} */ _p, /** @type {string} */ name) => {
      const tok = { name };
      locNames.set(tok, name);
      return tok;
    },
    uniform1f: (/** @type {object} */ loc, /** @type {number} */ v) => {
      const name = locNames.get(loc);
      if (name) u1.set(name, v);
    },
    uniform2f: (/** @type {object} */ loc, /** @type {number} */ x, /** @type {number} */ y) => {
      const name = locNames.get(loc);
      if (name) u2.set(name, { x, y });
    },
    uniform4fv: (/** @type {object} */ loc, /** @type {Float32Array} */ v) => {
      if (locNames.get(loc) === 'uS') waveSources = Float32Array.from(v);
    },
  };
  const gl = new Proxy(/** @type {Record<string | symbol, any>} */ (own), {
    get(t, k) {
      if (k in t || typeof k === 'symbol') return t[k];
      if (/^[A-Z][A-Z0-9_]+$/.test(k)) return k.length * 131 + k.charCodeAt(1);
      return () => ({});
    },
  });

  const saved = {
    window: globalThis.window,
    document: globalThis.document,
    matchMedia: globalThis.matchMedia,
    ResizeObserver: globalThis.ResizeObserver,
    requestAnimationFrame: globalThis.requestAnimationFrame,
    cancelAnimationFrame: globalThis.cancelAnimationFrame,
    innerWidth: /** @type {any} */ (globalThis).innerWidth,
    innerHeight: /** @type {any} */ (globalThis).innerHeight,
  };

  Object.assign(globalThis, {
    window: { devicePixelRatio: 1, addEventListener() {}, removeEventListener() {} },
    document: { hidden: false, addEventListener() {}, removeEventListener() {} },
    matchMedia: () => ({ matches: true }),
    ResizeObserver: class { observe() {} disconnect() {} },
    requestAnimationFrame: (/** @type {FrameRequestCallback} */ cb) => { rafs.push(cb); return rafs.length; },
    cancelAnimationFrame: () => { rafs = []; },
    innerWidth: width,
    innerHeight: height,
  });

  const canvas = /** @type {HTMLCanvasElement} */ (/** @type {unknown} */ ({
    width,
    height,
    getContext: () => gl,
    getBoundingClientRect: () => ({ left: 0, top: 0, width, height }),
    addEventListener() {},
    removeEventListener() {},
  }));

  const flush = () => {
    const batch = rafs;
    rafs = [];
    for (const cb of batch) cb(performance.now());
  };
  const restore = () => Object.assign(globalThis, saved);
  return { canvas, u1, u2, getSources: () => waveSources, flush, restore };
}

test('setPlace shifts and scales the cube and moves wave sources by the same offset', () => {
  const s = setup(800, 600);
  const aspect = 800 / 600;
  try {
    const field = createField(s.canvas);
    assert.equal(field.status, 'ready');
    // |0> on 1 qubit gives a single wave source at index 0.
    field.setState(new Float32Array([1, 0, 0, 0]), 1);
    s.flush();

    assert.deepEqual(s.u2.get('uShift'), { x: 0, y: 0 });
    assert.equal(s.u1.get('uFit'), 1);
    const [bx, by] = projectIndex(0, 1, [0, 0.45, 3.6], 1);
    assert.ok(Math.abs(s.getSources()[0] - bx) < 1e-5);
    assert.ok(Math.abs(s.getSources()[1] - by) < 1e-5);

    field.setPlace(0.46, 0.04, 0.8);
    s.flush();
    assert.deepEqual(s.u2.get('uShift'), { x: 0.46, y: 0.04 });
    assert.ok(Math.abs((s.u1.get('uFit') ?? 0) - 0.8) < 1e-6);
    const [sx, sy] = projectIndex(0, 1, [0, 0.45, 3.6], 0.8);
    assert.ok(Math.abs(s.getSources()[0] - (sx + 0.46 * aspect)) < 1e-5);
    assert.ok(Math.abs(s.getSources()[1] - (sy + 0.04)) < 1e-5);

    // Omitting size resets it to the default of 1.
    field.setPlace(0, 0.42);
    s.flush();
    assert.deepEqual(s.u2.get('uShift'), { x: 0, y: 0.42 });
    assert.equal(s.u1.get('uFit'), 1);
    assert.ok(Math.abs(s.getSources()[0] - bx) < 1e-5);
    assert.ok(Math.abs(s.getSources()[1] - (by + 0.42)) < 1e-5);

    field.dispose();
  } finally {
    s.restore();
  }
});

test('setPlace is a safe no-op without WebGL2', () => {
  const field = createField(/** @type {HTMLCanvasElement} */ (/** @type {unknown} */ ({ getContext: () => null })));
  assert.equal(field.status, 'unsupported');
  assert.doesNotThrow(() => field.setPlace(0.5, -0.25, 0.9));
});
