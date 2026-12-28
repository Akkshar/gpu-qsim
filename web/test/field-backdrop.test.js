// @ts-check

import { test } from 'node:test';
import assert from 'node:assert/strict';
import { packColumns, pickSources, createBackdrop, PART } from '../src/field/backdrop.js';

/** @typedef {import('../src/field/backdrop.js').Gate} Gate */

/** The wires a gate occupies: everything from its lowest to its highest qubit.
 * @param {Gate} g @param {number} n */
function span(g, n) {
  if (g.t === 'm') return [...Array(n).keys()];
  const lo = Math.min(g.k, g.c < 0 ? g.k : g.c), hi = Math.max(g.k, g.c);
  return Array.from({ length: hi - lo + 1 }, (_, i) => lo + i);
}

/** @param {Gate[]} gates @param {number} n */
function checkPacking(gates, n) {
  const { gateCols, cols } = packColumns(gates, n);
  assert.equal(gateCols.length, gates.length);
  for (let a = 0; a < gates.length; a++) {
    assert.ok(gateCols[a] >= 0 && gateCols[a] < cols);
    for (let b = a + 1; b < gates.length; b++) {
      const shared = span(gates[a], n).some((q) => span(gates[b], n).includes(q));
      if (shared) assert.ok(gateCols[a] < gateCols[b], `gate ${a} and ${b} share a wire, so ${b} comes later`);
    }
  }
}

test('gates on different wires share a column, gates on one wire do not', () => {
  const { gateCols, cols } = packColumns([
    { t: 'h', k: 0, c: -1 }, { t: 'h', k: 1, c: -1 }, { t: 'x', k: 1, c: 0 }, { t: 'h', k: 0, c: -1 },
  ], 3);
  assert.deepEqual(gateCols, [0, 0, 1, 2]);
  assert.equal(cols, 3);
});

test('a controlled gate blocks every wire between its control and target', () => {
  const { gateCols } = packColumns([{ t: 'x', k: 3, c: 0 }, { t: 'h', k: 1, c: -1 }, { t: 'h', k: 4, c: -1 }], 5);
  assert.deepEqual(gateCols, [0, 1, 0]);
});

test('a measurement takes the last column, after every wire', () => {
  const { gateCols, parts } = packColumns([{ t: 'h', k: 0, c: -1 }, { t: 'h', k: 1, c: -1 }, { t: 'x', k: 2, c: 1 }, { t: 'm', k: 0b101, c: -1 }], 3);
  assert.equal(gateCols[3], 2);
  const out = parts.filter((p) => p.kind === PART.zero || p.kind === PART.one);
  assert.deepEqual(out.map((p) => [p.a, p.kind === PART.one]).sort((a, b) => Number(a[0]) - Number(b[0])), [[0, true], [1, false], [2, true]]);
});

test('column packing keeps the order on every wire, for random circuits', () => {
  let s = 7;
  const rand = (/** @type {number} */ m) => ((s = (Math.imul(s, 1664525) + 1013904223) >>> 0), s % m);
  for (let trial = 0; trial < 200; trial++) {
    const n = 2 + rand(7);
    /** @type {Gate[]} */ const gates = [];
    for (let i = 0, len = rand(30); i < len; i++) {
      const k = rand(n);
      const c = rand(3) === 0 ? -1 : (k + 1 + rand(n - 1)) % n;
      const t = /** @type {const} */ (['h', 'x', 'r', 'p', 's'])[rand(5)];
      gates.push({ t, k, c: t === 'p' || t === 's' ? (c < 0 ? (k + 1) % n : c) : c, a: rand(100) / 10 });
    }
    if (rand(4) === 0) gates.push({ t: 'm', k: rand(2 ** n), c: -1 });
    checkPacking(gates, n);
  }
});

test('controlled phases are coloured by their angle, as a fraction of a turn', () => {
  const { parts } = packColumns([{ t: 'p', k: 1, c: 0, a: Math.PI / 2 }, { t: 'p', k: 0, c: 1, a: -Math.PI / 2 }], 2);
  const phases = parts.filter((p) => p.kind === PART.dot).map((p) => p.phase);
  assert.ok(phases.slice(0, 2).every((v) => Math.abs(v - 0.25) < 1e-9));
  assert.ok(phases.slice(2).every((v) => Math.abs(v - 0.75) < 1e-9));
  assert.throws(() => packColumns([{ t: 'h', k: 3, c: -1 }], 3), RangeError);
});

/** @param {number} n @param {[number, number][]} entries index and amplitude */
function state(n, entries) {
  const a = new Float32Array(2 * 2 ** n);
  for (const [i, v] of entries) a[2 * i] = v;
  return a;
}

test('a measured state has one wave source, a GHZ state two', () => {
  const one = pickSources(state(5, [[19, 1]]), 5, 6);
  assert.deepEqual(one.map((p) => p.index), [19]);
  const r = Math.SQRT1_2;
  const ghz = pickSources(state(5, [[0, r], [31, -r]]), 5, 6);
  assert.deepEqual(ghz.map((p) => p.index).sort((a, b) => a - b), [0, 31]);
  assert.equal(ghz.find((p) => p.index === 31)?.phase, 0.5);
});

test('sources are distinct, limited to the count, and weighted by probability', () => {
  const amps = new Float32Array(2 * 64).fill(0.1);
  const picks = pickSources(amps, 6, 6);
  assert.equal(picks.length, 6);
  assert.equal(new Set(picks.map((p) => p.index)).size, 6);
  assert.deepEqual(pickSources(amps, 6, 6), picks, 'the same state gives the same waves');
  assert.deepEqual(pickSources(new Float32Array(8), 2, 6), []);
  let heavy = 0;
  for (let seed = 1; seed <= 200; seed++) heavy += pickSources(state(6, [[5, 0.99], [9, 0.1]]), 6, 1, seed)[0].index === 5 ? 1 : 0;
  assert.ok(heavy > 190, `the likelier amplitude wins most draws (${heavy}/200)`);
});

/** A WebGL2 stand-in that records every call. `ext` lists the extensions it offers. */
function fakeGl(/** @type {string[]} */ ext) {
  /** @type {string[]} */ const calls = [];
  /** @type {string[]} */ const sources = [];
  const own = {
    canvas: { width: 800, height: 600 },
    getExtension: (/** @type {string} */ n) => (ext.includes(n) ? {} : null),
    getShaderParameter: () => true,
    getProgramParameter: () => true,
    shaderSource: (/** @type {unknown} */ _s, /** @type {string} */ src) => { calls.push('shaderSource'); sources.push(src); },
  };
  const gl = new Proxy(/** @type {Record<string | symbol, any>} */ (own), {
    get(t, k) {
      if (k in t || typeof k === 'symbol') return t[k];
      if (/^[A-Z][A-Z0-9_]+$/.test(k)) return k.length * 131 + k.charCodeAt(1);
      return (/** @type {unknown[]} */ ...a) => { calls.push(k); if (k === 'texImage2D') calls.push(`texImage2D:${a[3]}x${a[4]}`); return {}; };
    },
  });
  return { gl: /** @type {WebGL2RenderingContext} */ (/** @type {unknown} */ (gl)), calls, sources };
}
const frame = { aspect: 4 / 3, half: 300, dpr: 1.5, now: 0, wires: 5, yaw: 0, pitch: 0, head: 99, gates: 1, wave: 1, light: 0, floor: 0.1 };

test('with EXT_color_buffer_float the waves are worked out on a quarter-size grid', () => {
  const { gl, calls, sources } = fakeGl(['EXT_color_buffer_float']);
  const b = createBackdrop(gl);
  assert.equal(b.mode, 'quarter');
  assert.ok(sources.some((s) => s.includes('sampler2D uA')));
  b.back(frame);
  assert.ok(calls.includes('createFramebuffer') && calls.includes('drawBuffers'));
  assert.ok(calls.includes('texImage2D:200x150'), 'a quarter of 800 x 600');
});

test('without EXT_color_buffer_float the waves are worked out per pixel, with no grid', () => {
  const { gl, calls, sources } = fakeGl([]);
  const b = createBackdrop(gl);
  assert.equal(b.mode, 'direct');
  assert.ok(!sources.some((s) => s.includes('sampler2D')), 'no shader reads the grid');
  b.setCircuit([{ t: 'h', k: 0, c: -1 }, { t: 'x', k: 1, c: 0 }], 2);
  b.back(frame);
  b.front(frame);
  for (const name of ['createFramebuffer', 'createTexture', 'drawBuffers', 'texImage2D', 'framebufferTexture2D'])
    assert.ok(!calls.includes(name), `${name} is not used`);
  assert.ok(calls.includes('drawArraysInstanced'), 'the gates are still drawn');
  b.dispose();
});

test('the fallback can also be asked for when the extension exists', () => {
  const { gl, calls } = fakeGl(['EXT_color_buffer_float']);
  const b = createBackdrop(gl, { quarter: false });
  b.back(frame);
  assert.equal(b.mode, 'direct');
  assert.ok(!calls.includes('createFramebuffer'));
});

test('the gate pass blends colour and alpha separately, so the canvas alpha stays 1', () => {
  const { gl, calls } = fakeGl([]);
  const b = createBackdrop(gl);
  b.setCircuit([{ t: 'h', k: 0, c: -1 }], 1);
  b.back(frame);
  assert.ok(calls.includes('blendFuncSeparate'));
});
