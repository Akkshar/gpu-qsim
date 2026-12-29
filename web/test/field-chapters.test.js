// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createField } from '../src/field/cube.js';
import { createBackdrop } from '../src/field/backdrop.js';

/** Minimal DOM/WebGL2 harness that records float and int uniforms and the draw calls of each frame. */
function setup(reduced = true) {
  /** @type {Map<string, number>} */ const u1 = new Map();
  /** @type {Map<string, number>} */ const ui = new Map();
  /** @type {{ mode: unknown, count: number }[]} */ let draws = [];
  /** @type {FrameRequestCallback[]} */ let rafs = [];
  /** @type {Map<object, string>} */ const names = new Map();
  const own = {
    canvas: { width: 800, height: 600 },
    getExtension: (/** @type {string} */ n) => (n === 'WEBGL_lose_context' ? { loseContext() {} } : null),
    getShaderParameter: () => true,
    getProgramParameter: () => true,
    getUniformLocation: (/** @type {unknown} */ _p, /** @type {string} */ name) => {
      const tok = { name };
      names.set(tok, name);
      return tok;
    },
    uniform1f: (/** @type {object} */ loc, /** @type {number} */ v) => void u1.set(names.get(loc) ?? '', v),
    uniform1i: (/** @type {object} */ loc, /** @type {number} */ v) => void ui.set(names.get(loc) ?? '', v),
    drawArrays: (/** @type {unknown} */ mode, /** @type {number} */ _f, /** @type {number} */ count) => void draws.push({ mode, count }),
  };
  const gl = new Proxy(/** @type {Record<string | symbol, any>} */ (own), {
    get(t, k) {
      if (k in t || typeof k === 'symbol') return t[k];
      if (/^[A-Z][A-Z0-9_]+$/.test(k)) return k;
      return () => ({});
    },
  });
  const keys = ['window', 'document', 'matchMedia', 'ResizeObserver', 'requestAnimationFrame', 'cancelAnimationFrame', 'innerWidth', 'innerHeight'];
  const saved = Object.fromEntries(keys.map((k) => [k, /** @type {any} */ (globalThis)[k]]));
  Object.assign(globalThis, {
    window: { devicePixelRatio: 1, addEventListener() {}, removeEventListener() {} },
    document: { hidden: false, addEventListener() {}, removeEventListener() {} },
    matchMedia: () => ({ matches: reduced }),
    ResizeObserver: class { observe() {} disconnect() {} },
    requestAnimationFrame: (/** @type {FrameRequestCallback} */ cb) => { rafs.push(cb); return rafs.length; },
    cancelAnimationFrame: () => { rafs = []; },
    innerWidth: 800,
    innerHeight: 600,
  });
  const canvas = /** @type {HTMLCanvasElement} */ (/** @type {unknown} */ ({
    width: 800, height: 600, getContext: () => gl, getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600 }),
    addEventListener() {}, removeEventListener() {},
  }));
  const flush = () => {
    draws = [];
    const batch = rafs;
    rafs = [];
    for (const cb of batch) cb(performance.now());
  };
  return { canvas, u1, ui, flush, draws: () => draws, restore: () => Object.assign(globalThis, saved) };
}

/** @param {number} n */
const basis = (n) => Object.assign(new Float32Array(2 * 2 ** n), { 0: 1 });

test('the backdrop wire count follows the qubits shown, goes down to 0, and can be set apart from the cube', () => {
  const s = setup();
  try {
    const field = createField(s.canvas);
    field.setState(basis(6), 6);
    s.flush();
    assert.equal(s.u1.get('uWires'), 6);
    field.setPartners(null, 0);
    s.flush();
    assert.equal(s.u1.get('uWires'), 0);
    assert.equal(s.u1.get('uCount'), 64, 'the state is unchanged');
    assert.ok(s.draws().some((d) => d.mode === 'POINTS' && d.count === 1), 'no qubits draws one amplitude');
    field.setWires(28);
    s.flush();
    assert.equal(s.u1.get('uWires'), 28);
    assert.equal(s.u1.get('uTot'), 28);
    assert.ok(s.draws().some((d) => d.mode === 'POINTS' && d.count === 1), 'the cube stays at 0 qubits');
    field.setWires(null);
    s.flush();
    assert.equal(s.u1.get('uWires'), 0, 'null follows the cube again');
    field.dispose();
  } finally {
    s.restore();
  }
});

test('a target qubit lights its wire, opens the cube and links partners; no target undoes all three', () => {
  const s = setup(true);
  try {
    const field = createField(s.canvas);
    field.setState(basis(5), 5);
    s.flush();
    assert.equal(s.u1.get('uKon'), 0);
    assert.equal(s.u1.get('uSplit'), 0);
    assert.equal(s.ui.get('uTarget'), -1);
    field.setPartners(3, 5);
    s.flush();
    assert.equal(s.u1.get('uK'), 3);
    assert.equal(s.u1.get('uKon'), 1);
    assert.equal(s.ui.get('uTarget'), 3);
    assert.ok((s.u1.get('uSplit') ?? 0) > 0);
    assert.ok(s.draws().some((d) => d.mode === 'LINES' && d.count === 32));
    const held = s.u1.get('uSplit');
    s.flush();
    field.setPartners(3, 5);
    s.flush();
    assert.equal(s.u1.get('uSplit'), held, 'reduced motion holds one split');
    field.setPartners(3, 5, 0.4);
    s.flush();
    assert.equal(s.u1.get('uSplit'), 0.4);
    field.setPartners(7, 5); // beyond the qubits shown: no target
    s.flush();
    assert.equal(s.u1.get('uKon'), 0);
    assert.equal(s.u1.get('uSplit'), 0);
    field.setPartners(null);
    s.flush();
    assert.equal(s.u1.get('uK'), -1);
    assert.ok(!s.draws().some((d) => d.mode === 'LINES'));
    field.dispose();
  } finally {
    s.restore();
  }
});

test('with light above 0 only the backdrop is drawn, and gates can be faded', () => {
  const s = setup(true);
  try {
    const field = createField(s.canvas);
    field.setState(basis(4), 4);
    field.setPartners(1, 4);
    s.flush();
    assert.ok(s.draws().some((d) => d.mode === 'POINTS'));
    assert.equal(s.u1.get('uGate'), undefined, 'no circuit, no gates');
    field.setCircuit([{ t: 'h', k: 0, c: -1 }], 4);
    field.setGates(0.5);
    s.flush();
    field.setLight(1);
    s.flush();
    assert.ok(!s.draws().some((d) => d.mode === 'POINTS' || d.mode === 'LINES'), 'no points or links');
    assert.ok(s.draws().some((d) => d.mode === 'TRIANGLES'), 'the contours are drawn');
    field.setLight(0);
    s.flush();
    assert.ok(s.draws().some((d) => d.mode === 'POINTS'));
    assert.equal(s.u1.get('uGate'), 0.5);
    field.dispose();
  } finally {
    s.restore();
  }
});

test('the backdrop takes the lit wire as an optional frame field', () => {
  /** @type {Map<string, number>} */ const f = new Map();
  /** @type {Map<object, string>} */ const names = new Map();
  const own = {
    canvas: { width: 800, height: 600 },
    getExtension: () => null,
    getShaderParameter: () => true,
    getProgramParameter: () => true,
    getUniformLocation: (/** @type {unknown} */ _p, /** @type {string} */ n) => { const t = { n }; names.set(t, n); return t; },
    uniform1f: (/** @type {object} */ l, /** @type {number} */ v) => void f.set(names.get(l) ?? '', v),
  };
  const gl = /** @type {WebGL2RenderingContext} */ (/** @type {unknown} */ (new Proxy(/** @type {Record<string | symbol, any>} */ (own), {
    get: (t, k) => (k in t || typeof k === 'symbol' ? t[k] : /^[A-Z][A-Z0-9_]+$/.test(k) ? k : () => ({})),
  })));
  const b = createBackdrop(gl);
  const frame = { aspect: 4 / 3, half: 300, dpr: 1, now: 0, wires: 5, yaw: 0, pitch: 0, head: 99, gates: 1, wave: 1, light: 0, floor: 0.1 };
  b.back(frame);
  assert.equal(f.get('uK'), -1);
  assert.equal(f.get('uKon'), 0);
  b.back({ ...frame, k: 2, kOn: 1 });
  assert.equal(f.get('uK'), 2);
  assert.equal(f.get('uKon'), 1);
});
