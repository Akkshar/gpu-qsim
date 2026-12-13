// @ts-check
// Ports of every case in tests/test_qasm.cpp, plus the examples/*.qasm cross-check against fixtures.
// Each C++ case compares the state from QASM with the state from equivalent .qc text; here the
// equivalent circuit is written out as ops.
import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { createCpuEngine } from '../src/engine/cpu.js';
import { looksLikeQasm, parse } from '../src/engine/qasm.js';
import { PARSE_LIMITS } from '../src/engine/limits.js';

const engine = createCpuEngine();
const HDR = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n';

/** @param {string} gate @param {number[]} targets @param {number[]} [controls] @param {number[]} [params] */
const op = (gate, targets, controls = [], params = []) => ({ gate, targets, controls, params });

/** @param {string} qasm */
function circuitOf(qasm) {
  const r = parse(qasm);
  assert.deepEqual(r.errors, []);
  assert.ok(r.circuit);
  return r.circuit;
}

/** Complex amplitudes of a circuit, length 2^n (states below the engine's probability cutoff read as 0). */
async function amps(/** @type {import('../src/engine/api.js').Circuit} */ c) {
  const r = await engine.run(c);
  const a = new Float64Array(2 << c.numQubits);
  for (const s of r.top) { a[2 * s.index] = s.re; a[2 * s.index + 1] = s.im; }
  return a;
}

/** Max amplitude difference between the QASM text and the equivalent circuit. */
async function diff(/** @type {string} */ qasm, /** @type {number} */ n, /** @type {any[]} */ ops) {
  const a = await amps(circuitOf(qasm)), b = await amps({ numQubits: n, ops });
  assert.equal(a.length, b.length);
  let w = 0;
  for (let i = 0; i < a.length; i++) w = Math.max(w, Math.abs(a[i] - b[i]));
  return w;
}

// The engine drops states with probability < 1e-12, so amplitudes agree to about 1e-6.
const TOL = 1e-6;

/** @param {string} qasm @param {string} fragment */
function errorOf(qasm, fragment) {
  const r = parse(qasm);
  assert.equal(r.circuit, null);
  assert.equal(r.errors.length, 1);
  assert.ok(r.errors[0].message.includes(fragment), `'${r.errors[0].message}' should contain '${fragment}'`);
  return r.errors[0];
}

test('QASM: basic circuit, comments, ignored statements', async () => {
  const q = `// Bell pair\n${HDR}qreg q[2];\ncreg c[2];\nh q[0];   // superpose\ncx q[0], q[1];\nbarrier q;\nmeasure q -> c;\n`;
  assert.ok(looksLikeQasm(q));
  assert.ok(!looksLikeQasm('qubits 2\nh 0'));
  assert.ok(await diff(q, 2, [op('h', [0]), op('cx', [1], [0])]) < TOL);
  assert.deepEqual(circuitOf(q), { numQubits: 2, ops: [op('h', [0]), op('cx', [1], [0])] });
});

test('QASM: parameter expressions', async () => {
  const pi = Math.PI;
  const q = `${HDR}qreg q[1];\nrz(pi/2) q[0];\nrx(-2*pi/3) q[0];\nry(pi^2/10) q[0];\n` +
    'u3(sqrt(2), cos(pi/3)+1, -(1.5e-1)) q[0];\nu1(ln(exp(0.25))) q[0];\nu2(0, pi) q[0];\n';
  const ops = [
    op('rz', [0], [], [pi / 2]), op('rx', [0], [], [-2 * pi / 3]), op('ry', [0], [], [pi * pi / 10]),
    op('u3', [0], [], [Math.sqrt(2), Math.cos(pi / 3) + 1, -0.15]), op('p', [0], [], [0.25]),
    op('u3', [0], [], [pi / 2, 0, pi]),
  ];
  assert.ok(await diff(q, 1, ops) < TOL);
  const parsed = circuitOf(q).ops;
  for (let i = 0; i < ops.length; i++) {
    assert.equal(parsed[i].gate, ops[i].gate);
    parsed[i].params.forEach((p, j) => assert.ok(Math.abs(p - ops[i].params[j]) < 1e-14));
  }
});

test('QASM: several registers, broadcasting', async () => {
  // First register is the lowest qubits: a -> 0,1 and b -> 2,3,4.
  assert.ok(await diff(`${HDR}qreg a[2];\nqreg b[3];\nx b[1];\nh a;\ncx a[1], b[2];\n`, 5,
    [op('x', [3]), op('h', [0]), op('h', [1]), op('cx', [4], [1])]) < TOL);
  // Two-register broadcast pairs up indices.
  assert.ok(await diff(`${HDR}qreg a[2];\nqreg b[2];\nh a;\ncx a, b;\n`, 4,
    [op('h', [0]), op('h', [1]), op('cx', [2], [0]), op('cx', [3], [1])]) < TOL);
});

test('QASM: gates translated specially', async () => {
  // sx twice is X; sxdg undoes sx.
  assert.ok(await diff(`${HDR}qreg q[1];\nsx q[0];\nsx q[0];\n`, 1, [op('x', [0])]) < TOL);
  assert.ok(await diff(`${HDR}qreg q[1];\nh q[0];\nsx q[0];\nsxdg q[0];\n`, 1, [op('h', [0])]) < TOL);
  // sx carries its matrix in params: [[1+i, 1-i], [1-i, 1+i]] / 2, row-major re,im.
  assert.deepEqual(circuitOf(`${HDR}qreg q[1];\nsx q[0];`).ops,
    [op('mat', [0], [], [0.5, 0.5, 0.5, -0.5, 0.5, -0.5, 0.5, 0.5])]);
  // rzz(t) = exp(-i t/2 Z(x)Z): on |++> compare with the explicit diagonal.
  const t = 0.7, c = Math.cos(t / 2), s = Math.sin(t / 2);
  const m = [c, -s, 0, 0, 0, 0, 0, 0, 0, 0, c, s, 0, 0, 0, 0, 0, 0, 0, 0, c, s, 0, 0, 0, 0, 0, 0, 0, 0, c, -s];
  assert.ok(await diff(`${HDR}qreg q[2];\nh q;\nrzz(0.7) q[0], q[1];\n`, 2,
    [op('h', [0]), op('h', [1]), op('mat', [0, 1], [], m)]) < TOL);
  // id / u0 do nothing; CX and U are the built-in spellings.
  assert.ok(await diff(`${HDR}qreg q[2];\nU(0.3,0.2,0.1) q[0];\nid q[1];\nCX q[0],q[1];\n`, 2,
    [op('u3', [0], [], [0.3, 0.2, 0.1]), op('cx', [1], [0])]) < TOL);
  // controlled rotations and cu3
  assert.ok(await diff(`${HDR}qreg q[2];\nh q;\ncrx(0.4) q[0],q[1];\ncry(0.5) q[1],q[0];\ncu3(0.1,0.2,0.3) q[0],q[1];\n`, 2,
    [op('h', [0]), op('h', [1]), op('crx', [1], [0], [0.4]), op('cry', [0], [1], [0.5]),
      op('cu3', [1], [0], [0.1, 0.2, 0.3])]) < TOL);
});

test('QASM: three-qubit gates put controls first', () => {
  assert.deepEqual(circuitOf(`${HDR}qreg q[3];\nccx q[0], q[1], q[2];\ncswap q[2], q[0], q[1];`).ops,
    [op('ccx', [2], [0, 1]), op('cswap', [0, 1], [2])]);
});

test('QASM: errors name the statement', () => {
  errorOf('qreg q[1];', 'OPENQASM 2.0');
  errorOf('OPENQASM 3.0;', 'only OpenQASM 2');
  const e = errorOf(`${HDR}qreg q[1];\nfoo q[0];`, "unsupported gate 'foo'");
  assert.ok(e.message.includes('statement 4'));
  assert.equal(e.message, "qasm statement 4: unsupported gate 'foo'");
  assert.deepEqual([e.line, e.col], [4, 1]);
  errorOf(`${HDR}qreg q[1];\nh q[3];`, 'out of range');
  errorOf(`${HDR}qreg q[2];\ncx q[0];`, 'takes 2 qubit(s)');
  errorOf(`${HDR}qreg q[1];\nrz q[0];`, 'takes 1 parameter(s)');
  errorOf(`${HDR}qreg q[1];\nrz(pi/) q[0];`, 'expression');
  errorOf(`${HDR}gate my a { h a; }\nqreg q[1];`, 'custom gate');
  errorOf(`${HDR}qreg q[1];\ncreg c[1];\nif(c==1) x q[0];`, 'if');
  errorOf(`${HDR}qreg q[1];\nreset q[0];`, 'reset');
  errorOf(`${HDR}qreg q[1];\nh q[0]`, "missing ';'");
  errorOf(`${HDR}qreg a[2];\nqreg b[3];\ncx a, b;`, 'same size');
});

test('QASM: other errors', () => {
  errorOf('OPENQASM 2.0;\ninclude "qelib1.inc";', 'no qreg declared');
  errorOf('', "missing 'OPENQASM 2.0;'");
  errorOf(`${HDR}qreg q[1];\nqreg q[1];`, "register 'q' declared twice");
  errorOf(`${HDR}qreg q[2];\ncx q[0], q[0];`, 'qubit 0 used twice');
  errorOf(`${HDR}qreg q[1];\nh r[0];`, "unknown register 'r'");
  errorOf(`${HDR}qreg q[1];\nrz(foo) q[0];`, "unknown identifier 'foo'");
  errorOf(`${HDR}qreg q[1];\nopaque g a;`, 'custom gate');
  errorOf('OPENQASM 2.0;\ninclude "other.inc";', 'only include "qelib1.inc"');
});

test('QASM: engine.parse is wired in', () => {
  const r = engine.parse(`${HDR}qreg q[1];\nh q[0];`);
  assert.equal(r.circuit?.numQubits, 1);
  assert.deepEqual(r.errors, []);
});

// ---- Limits on untrusted input (PARSE_LIMITS) ----

/** parse() must return one ParseError and no circuit, without throwing.
 *  @param {string} text @param {string} fragment @param {number} [maxQubits] */
function rejected(text, fragment, maxQubits) {
  const r = parse(text, maxQubits);
  assert.equal(r.circuit, null);
  assert.equal(r.errors.length, 1);
  assert.ok(r.errors[0].line >= 1 && r.errors[0].col >= 1);
  assert.ok(r.errors[0].message.includes(fragment), `'${r.errors[0].message.slice(0, 200)}' should contain '${fragment}'`);
}

test('QASM limits: exported for the UI', () => {
  assert.equal(PARSE_LIMITS.maxQasmBytes, 256 * 1024);
  assert.equal(PARSE_LIMITS.maxOps, 100000);
  assert.equal(PARSE_LIMITS.maxExprDepth, 32);
});

test('QASM limits: text over 256 KiB, including 1 MB of h q[0];', () => {
  rejected(`${HDR}qreg q[1];\n${'h q[0];\n'.repeat(140000)}`, '256 KiB');
  // Few UTF-16 units but over the limit in UTF-8 bytes.
  rejected(`${HDR}qreg q[1];\n// ${'€'.repeat(90000)}\n`, '256 KiB');
});

test('QASM limits: more than 100,000 ops', () => {
  assert.equal(circuitOf(`${HDR}qreg q[10];\n${'h q;\n'.repeat(1000)}`).ops.length, 10000);
  rejected(`${HDR}qreg q[40];\n${'h q;\n'.repeat(3000)}`, '100000 ops', 40);
});

test('QASM limits: expression depth', () => {
  const nest = (/** @type {number} */ d) => `${HDR}qreg q[1];\nrz(${'('.repeat(d)}1${')'.repeat(d)}) q[0];`;
  assert.deepEqual(circuitOf(nest(32)).ops[0].params, [1]);
  rejected(nest(33), 'nested deeper than 32');
  rejected(nest(100000), 'nested deeper than 32');
  rejected(`${HDR}qreg q[1];\nrz(${'-'.repeat(5000)}1) q[0];`, 'nested deeper than 32');
  rejected(`${HDR}qreg q[1];\nrz(${'1^'.repeat(5000)}1) q[0];`, 'nested deeper than 32');
  rejected(`${HDR}qreg q[1];\nrz(${'sin('.repeat(5000)}1${')'.repeat(5000)}) q[0];`, 'nested deeper than 32');
});

test('QASM limits: declared qubits are checked against maxQubits', () => {
  rejected(`${HDR}qreg q[100000000];`, 'limit of 40 qubits');
  rejected(`${HDR}qreg a[10];\nqreg b[7];`, 'limit of 16 qubits', 16);
  assert.equal(engine.parse(`${HDR}qreg q[${engine.info.maxQubits}];`).errors.length, 0);
  const r = engine.parse(`${HDR}qreg q[${engine.info.maxQubits + 1}];`);
  assert.equal(r.circuit, null);
  assert.match(r.errors[0].message, new RegExp(`limit of ${engine.info.maxQubits} qubits`));
  assert.equal(r.errors[0].line, 3);
});

test('QASM limits: pathological input gives ParseErrors, never an exception', () => {
  const inputs = [
    '', '\0', '\0'.repeat(1000), `${HDR}\0\0\0;`, `${HDR}qreg q[1];\nh\0 q[0];`, `${HDR}qreg q\0[1];`,
    '('.repeat(200000), `${HDR}qreg q[1];\nrz(${'('.repeat(200000)}`, `${HDR}qreg q[1];\nrz(${')'.repeat(1000)}) q[0];`,
    ';'.repeat(100000), '{'.repeat(1000), 'OPENQASM 2.0;'.repeat(10000), `${HDR}qreg q[1e999];`,
    `${HDR}qreg q[${'9'.repeat(10000)}];`, `${HDR}qreg q[1];\nh q[${'9'.repeat(10000)}];`,
    `${HDR}qreg q[1];\nrz(${'1+'.repeat(20000)}1) q[0];`, // flat and long: allowed or rejected, but no throw
  ];
  for (const text of inputs) {
    const r = engine.parse(text);
    assert.ok(r.circuit === null ? r.errors.length === 1 : r.errors.length === 0);
  }
});

// Expected probabilities in web/test/fixtures/<name>.json are what qsim_cli computes on the CPU
// for examples/<name>.qasm (checked in so CI needs no C++ build).
const examplesDir = new URL('../../examples/', import.meta.url);
for (const file of readdirSync(examplesDir).filter((f) => f.endsWith('.qasm'))) {
  test(`examples/${file}: JS parse + CPU engine match the fixture`, async () => {
    const name = file.replace(/\.qasm$/, '');
    const fixture = JSON.parse(readFileSync(new URL(`./fixtures/${name}.json`, import.meta.url), 'utf8'));
    const circuit = circuitOf(readFileSync(new URL(file, examplesDir), 'utf8'));
    assert.equal(circuit.numQubits, fixture.numQubits);
    const r = await engine.run(circuit);
    assert.ok(r.probabilities);
    assert.equal(r.probabilities.length, fixture.probabilities.length);
    fixture.probabilities.forEach((/** @type {number} */ p, /** @type {number} */ i) =>
      assert.ok(Math.abs(/** @type {Float32Array} */ (r.probabilities)[i] - p) < 1e-6, `p[${i}]`));
  });
}
