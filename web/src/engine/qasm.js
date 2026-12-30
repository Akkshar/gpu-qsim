// @ts-check
// OpenQASM 2.0 subset -> Circuit, ported from src/io/qasm.cpp. It accepts the same subset and gives the
// same error messages ("qasm statement N: ...").
//
// Supported: OPENQASM 2.0; include "qelib1.inc"; qreg (several, concatenated in declaration order:
// first register = lowest qubits, like Qiskit); creg, barrier and measure (checked, then ignored: the
// engine returns the pre-measurement state, so no gate may use a qubit after it was measured); gates
//   U u u3 u2 u1 p id u0 x y z h s sdg t tdg sx sxdg rx ry rz
//   CX cx cy cz ch crx cry crz cu1 cp cu3 swap ccx cswap rzz
// with parameter expressions (+ - * / ^, unary minus, pi, sin cos tan exp ln sqrt) and register
// broadcasting ("h q;", "cx a, b;" with equal-size registers).
// Every qubit or bit argument is `name` or `name[digits]`.
// Rejected with a clear error: gate/opaque definitions, if(...), reset, mid-circuit measurement,
// parameters that aren't finite.

import { GATES } from './gates.js';
import { PARSE_LIMITS } from './limits.js';

/** @typedef {import('./api.js').Op} Op */
/** @typedef {import('./api.js').ParseResult} ParseResult */

/** Thrown for any parse failure; `offset` is where the offending statement starts in the text. */
class QasmError extends Error {
  /** @param {string} message @param {number} offset */
  constructor(message, offset) {
    super(message);
    this.offset = offset;
  }
}

const isSpace = (/** @type {string} */ c) => /\s/.test(c);
const isAlpha = (/** @type {string} */ c) => /[A-Za-z]/.test(c);
const isAlnum = (/** @type {string} */ c) => /[A-Za-z0-9]/.test(c);

/** `name` or `name[digits]` and nothing else, so a missing ';' can't hide the next statement. An
 *  `index` of undefined means the whole register.
 *  @param {string} s @param {(msg: string) => never} fail
 *  @returns {{ name: string, index: number | undefined }} */
function parseOperand(s, fail) {
  const m = /^([A-Za-z_]\w*)\s*(?:\[([^\]]*)\])?$/.exec(s);
  if (!m) fail(`expected name or name[index], got '${s}'`);
  const [, name, inside] = m;
  if (inside === undefined) return { name, index: undefined };
  const digits = inside.trim();
  // The C++ parser reads these into an int.
  if (!/^\d+$/.test(digits) || Number(digits) > 0x7fffffff) fail(`expected a non-negative integer, got '${digits}'`);
  return { name, index: Number(digits) };
}

/** Recursive-descent evaluator for QASM 2 parameter expressions. */
class Expr {
  /** @param {string} s @param {(msg: string) => never} fail */
  constructor(s, fail) {
    this.s = s;
    this.fail = fail;
    this.i = 0;
    this.depth = 0;
  }

  eval() {
    const v = this.sum();
    this.skip();
    if (this.i !== this.s.length)
      this.fail(`unexpected '${this.s.slice(this.i)}' in expression '${this.s}'`);
    if (!Number.isFinite(v)) this.fail(`expression '${this.s}' is not a finite number`);
    return v;
  }

  skip() {
    while (this.i < this.s.length && isSpace(this.s[this.i])) this.i++;
  }

  /** @param {string} c */
  eat(c) {
    this.skip();
    if (this.i < this.s.length && this.s[this.i] === c) {
      this.i++;
      return true;
    }
    return false;
  }

  sum() {
    let v = this.product();
    for (;;) {
      if (this.eat('+')) v += this.product();
      else if (this.eat('-')) v -= this.product();
      else return v;
    }
  }

  product() {
    let v = this.unary();
    for (;;) {
      if (this.eat('*')) v *= this.unary();
      else if (this.eat('/')) v /= this.unary();
      else return v;
    }
  }

  /** Every recursion goes through here, so this is where the depth is counted, which stops it before it
   *  can overflow the stack. A sign binds looser than '^': -2^2 is -4.
   *  @returns {number} */
  unary() {
    if (++this.depth > PARSE_LIMITS.maxExprDepth)
      this.fail(`expression nested deeper than ${PARSE_LIMITS.maxExprDepth} levels`);
    let v;
    if (this.eat('-')) v = -this.unary();
    else if (this.eat('+')) v = this.unary();
    else v = this.power();
    this.depth--;
    return v;
  }

  /** Right-associative: 2^3^2 is 2^9.
   *  @returns {number} */
  power() {
    const base = this.primary();
    return this.eat('^') ? Math.pow(base, this.unary()) : base;
  }

  /** @returns {number} */
  primary() {
    this.skip();
    if (this.eat('(')) {
      const v = this.sum();
      if (!this.eat(')')) this.fail(`missing ')' in expression '${this.s}'`);
      return v;
    }
    if (this.i < this.s.length && isAlpha(this.s[this.i])) {
      const start = this.i;
      while (this.i < this.s.length && isAlnum(this.s[this.i])) this.i++;
      const id = this.s.slice(start, this.i);
      if (id === 'pi') return Math.PI;
      const fn = FUNCTIONS[id];
      if (!fn) this.fail(`unknown identifier '${id}' in expression '${this.s}'`);
      if (!this.eat('(')) this.fail(`expected '(' after ${id}`);
      const v = this.sum();
      if (!this.eat(')')) this.fail(`missing ')' after ${id}(...`);
      return fn(v);
    }
    const m = /^(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?/.exec(this.s.slice(this.i));
    if (!m || !Number.isFinite(Number(m[0]))) this.fail(`bad number in expression '${this.s}'`);
    this.i += m[0].length;
    return Number(m[0]);
  }
}

/** @type {Record<string, (x: number) => number>} */
const FUNCTIONS = Object.assign(Object.create(null), {
  sin: Math.sin, cos: Math.cos, tan: Math.tan, exp: Math.exp, ln: Math.log, sqrt: Math.sqrt,
});

/** Split on top-level commas (not inside parentheses). Empty items are kept so they get rejected.
 *  @param {string} s */
function splitArgs(s) {
  const out = [];
  let depth = 0;
  let cur = '';
  for (const ch of s) {
    if (ch === '(') depth++;
    if (ch === ')') depth--;
    if (ch === ',' && depth === 0) {
      out.push(cur.trim());
      cur = '';
    } else {
      cur += ch;
    }
  }
  if (out.length > 0 || cur.trim() !== '') out.push(cur.trim());
  return out;
}

/** name -> (circuit gate name, parameter count, qubit count). Special cases (u2, sx, sxdg, rzz, id/u0)
 *  are handled in code and have an empty circuit name.
 *  @type {Record<string, { qc: string, params: number, qubits: number }>} */
const MAPPINGS = Object.assign(Object.create(null), {
  U: { qc: 'u3', params: 3, qubits: 1 }, u: { qc: 'u3', params: 3, qubits: 1 },
  u3: { qc: 'u3', params: 3, qubits: 1 }, u1: { qc: 'p', params: 1, qubits: 1 },
  p: { qc: 'p', params: 1, qubits: 1 },
  x: { qc: 'x', params: 0, qubits: 1 }, y: { qc: 'y', params: 0, qubits: 1 },
  z: { qc: 'z', params: 0, qubits: 1 }, h: { qc: 'h', params: 0, qubits: 1 },
  s: { qc: 's', params: 0, qubits: 1 }, sdg: { qc: 'sdg', params: 0, qubits: 1 },
  t: { qc: 't', params: 0, qubits: 1 }, tdg: { qc: 'tdg', params: 0, qubits: 1 },
  rx: { qc: 'rx', params: 1, qubits: 1 }, ry: { qc: 'ry', params: 1, qubits: 1 },
  rz: { qc: 'rz', params: 1, qubits: 1 },
  CX: { qc: 'cx', params: 0, qubits: 2 }, cx: { qc: 'cx', params: 0, qubits: 2 },
  cy: { qc: 'cy', params: 0, qubits: 2 }, cz: { qc: 'cz', params: 0, qubits: 2 },
  ch: { qc: 'ch', params: 0, qubits: 2 },
  crx: { qc: 'crx', params: 1, qubits: 2 }, cry: { qc: 'cry', params: 1, qubits: 2 },
  crz: { qc: 'crz', params: 1, qubits: 2 },
  cu1: { qc: 'cp', params: 1, qubits: 2 }, cp: { qc: 'cp', params: 1, qubits: 2 },
  cu3: { qc: 'cu3', params: 3, qubits: 2 }, swap: { qc: 'swap', params: 0, qubits: 2 },
  ccx: { qc: 'ccx', params: 0, qubits: 3 }, cswap: { qc: 'cswap', params: 0, qubits: 3 },
  u2: { qc: '', params: 2, qubits: 1 }, sx: { qc: '', params: 0, qubits: 1 },
  sxdg: { qc: '', params: 0, qubits: 1 }, rzz: { qc: '', params: 1, qubits: 2 },
  id: { qc: '', params: 0, qubits: 1 }, u0: { qc: '', params: 1, qubits: 1 },
});

/** Build one op from the circuit gate name: controls come first, then targets, as in the .qc format.
 *  @param {string} gate @param {number[]} qubits @param {number[]} params
 *  @returns {Op} */
function makeOp(gate, qubits, params) {
  const c = GATES[gate].controls;
  return { gate, targets: qubits.slice(c), controls: qubits.slice(0, c), params };
}

/** Parse OpenQASM 2.0 text. Throws QasmError with the first problem found.
 *  @param {string} text @param {number} maxQubits @returns {import('./api.js').Circuit} */
function parseQasm(text, maxQubits) {
  // UTF-8 length is at most 3 bytes per UTF-16 unit, so only count bytes when the cheap bound is unclear.
  const { maxQasmBytes, maxOps } = PARSE_LIMITS;
  if (text.length > maxQasmBytes || (text.length * 3 > maxQasmBytes && new TextEncoder().encode(text).length > maxQasmBytes))
    throw new QasmError(`qasm: text is over the ${maxQasmBytes / 1024} KiB limit`, 0);

  // Blank out // comments (keeping offsets, so errors can point at a line and column), then split
  // into ';'-terminated statements.
  const clean = text.replace(/\/\/[^\n]*/g, (m) => ' '.repeat(m.length));

  /** @type {Map<string, { offset: number, size: number }>} */
  const regs = new Map();
  let total = 0;
  /** @type {Map<string, { size: number }>} */
  const cregs = new Map();
  /** Qubits already measured: no gate may use them. @type {Set<number>} */
  const measured = new Set();
  /** @type {Op[]} */
  const ops = [];
  let stmt = 0;
  let sawHeader = false;

  let pos = 0;
  while (pos < clean.length) {
    const end = clean.indexOf(';', pos);
    const chunk = end < 0 ? clean.slice(pos) : clean.slice(pos, end);
    const raw = chunk.trim();
    const at = pos + (chunk.length - chunk.trimStart().length);
    /** @param {string} msg @param {number} [n] @returns {never} */
    const failAt = (msg, n = stmt) => {
      throw new QasmError(`qasm statement ${n}: ${msg}`, at);
    };
    if (raw.includes('{')) failAt("custom gate definitions ('gate ... { }') are not supported", stmt + 1);
    if (end < 0) {
      if (raw !== '') failAt(`missing ';' after '${raw}'`, stmt + 1);
      break;
    }
    pos = end + 1;
    if (raw === '') continue;
    stmt++;
    /** @param {string} msg @returns {never} */
    const fail = (msg) => failAt(msg);

    // keyword / gate name
    let k = 0;
    while (k < raw.length && (isAlnum(raw[k]) || raw[k] === '_')) k++;
    const word = raw.slice(0, k);
    const rest = raw.slice(k).trim();

    if (word === 'OPENQASM') {
      if (!/^2(\.\d+)?$/.test(rest)) fail(`only OpenQASM 2.x is supported, got '${rest}'`);
      sawHeader = true;
      continue;
    }
    if (!sawHeader) fail("expected 'OPENQASM 2.0;' first");
    if (word === 'include') {
      if (rest !== '"qelib1.inc"') fail('only include "qelib1.inc" is supported');
      continue;
    }

    /** One argument, resolved against the quantum or the classical registers.
     *  @template {{ size: number }} R
     *  @param {string} a @param {Map<string, R>} table @param {string} [kind] */
    const argument = (a, table, kind = 'register') => {
      const { name, index } = parseOperand(a, fail);
      const reg = table.get(name);
      if (!reg) fail(`unknown ${kind} '${name}'`);
      const whole = index === undefined;
      if (!whole && index >= reg.size) fail(`index ${index} out of range for ${name}[${reg.size}]`);
      return { reg, index: index ?? 0, size: whole ? reg.size : 1, whole };
    };

    if (word === 'barrier') {
      const list = splitArgs(rest);
      if (list.length === 0) fail('barrier needs at least one qubit argument');
      for (const a of list) argument(a, regs);
      continue;
    }
    if (word === 'measure') {
      const arrow = rest.indexOf('->');
      if (arrow < 0) fail('expected measure qubit -> bit');
      const from = argument(rest.slice(0, arrow).trim(), regs);
      const to = argument(rest.slice(arrow + 2).trim(), cregs, 'classical register');
      if (from.whole !== to.whole || from.size !== to.size)
        fail('measure needs a qubit and a bit, or two registers of the same size');
      for (let i = 0; i < from.size; i++) measured.add(from.reg.offset + from.index + i);
      continue;
    }
    if (word === 'qreg' || word === 'creg') {
      const { name, index: size } = parseOperand(rest, fail);
      if (size === undefined) fail(`expected ${word} name[size]`);
      if (size < 1) fail('register size must be >= 1');
      if (regs.has(name) || cregs.has(name)) fail(`register '${name}' declared twice`);
      if (word === 'creg') {
        cregs.set(name, { size });
        continue;
      }
      if (size > maxQubits - total)
        fail(`qreg ${name}[${size}] brings the total past the limit of ${maxQubits} qubits`);
      regs.set(name, { offset: total, size });
      total += size;
      continue;
    }
    if (word === 'gate' || word === 'opaque') fail('custom gate definitions are not supported');
    if (word === 'if') fail('classically controlled gates (if) are not supported');
    if (word === 'reset') fail('reset is not supported');

    const mp = MAPPINGS[word];
    if (!mp) fail(`unsupported gate '${word}'`);

    // parameters
    /** @type {number[]} */
    const params = [];
    let args = rest;
    if (args !== '' && args[0] === '(') {
      let depth = 0;
      let close = 0;
      for (let i = 0; i < args.length; i++) {
        if (args[i] === '(') depth++;
        if (args[i] === ')' && --depth === 0) {
          close = i;
          break;
        }
      }
      if (close === 0) fail(`unbalanced parentheses in '${raw}'`);
      for (const e of splitArgs(args.slice(1, close))) params.push(new Expr(e, fail).eval());
      args = args.slice(close + 1).trim();
    }
    if (params.length !== mp.params)
      fail(`${word} takes ${mp.params} parameter(s), got ${params.length}`);

    // qubit arguments, with register broadcasting
    /** @type {{ offset: number, size: number, whole: boolean }[]} */
    const qargs = [];
    for (const a of splitArgs(args)) {
      const { reg, index, size, whole } = argument(a, regs);
      qargs.push({ offset: reg.offset + index, size, whole });
    }
    if (qargs.length !== mp.qubits) fail(`${word} takes ${mp.qubits} qubit(s), got ${qargs.length}`);
    let width = 0; // size of the whole registers in this statement; 0 while none was seen
    for (const q of qargs)
      if (q.whole) {
        if (width !== 0 && q.size !== width) fail('broadcast registers must have the same size');
        width = q.size;
      }
    const reps = width || 1;

    for (let r = 0; r < reps; r++) {
      if (ops.length >= maxOps) fail(`more than ${maxOps} ops`);
      const qs = qargs.map((q) => q.offset + (q.whole ? r : 0));
      const used = new Set();
      for (const q of qs) {
        if (used.has(q)) fail(`${word}: qubit used twice in one gate`);
        if (measured.has(q)) fail(`mid-circuit measurement is not supported ('${word}' uses a measured qubit)`);
        used.add(q);
      }
      if (word === 'id' || word === 'u0') continue; // identity
      if (word === 'u2') {
        ops.push(makeOp('u3', qs, [Math.PI / 2, ...params]));
      } else if (word === 'sx' || word === 'sxdg') {
        const s = word === 'sx' ? 0.5 : -0.5; // sx = [[1+i, 1-i], [1-i, 1+i]] / 2
        ops.push({ gate: 'mat', targets: qs, controls: [], params: [0.5, s, 0.5, -s, 0.5, -s, 0.5, s] });
      } else if (word === 'rzz') { // exp(-i theta/2 Z(x)Z) = cx; rz(theta) on the target; cx
        ops.push(makeOp('cx', qs, []));
        ops.push(makeOp('rz', [qs[1]], params));
        ops.push(makeOp('cx', qs, []));
      } else {
        ops.push(makeOp(mp.qc, qs, params));
      }
    }
  }

  if (!sawHeader) throw new QasmError("qasm: missing 'OPENQASM 2.0;'", 0);
  if (total === 0) throw new QasmError('qasm: no qreg declared', 0);
  return { numQubits: total, ops };
}

/** Parse OpenQASM 2.0 text into the engine contract's ParseResult. Stops at the first error, as the
 *  C++ parser does. Input is untrusted: see PARSE_LIMITS, and `maxQubits` (an engine's
 *  `info.maxQubits`) caps the declared qubits before anything is allocated.
 *  @param {string} text @param {number} [maxQubits] @returns {ParseResult} */
export function parse(text, maxQubits = 40) {
  try {
    return { circuit: parseQasm(text, maxQubits), errors: [] };
  } catch (e) {
    if (!(e instanceof QasmError)) throw e;
    let line = 1, col = 1;
    for (let i = 0; i < e.offset; i++) {
      if (text[i] === '\n') { line++; col = 1; } else col++;
    }
    return { circuit: null, errors: [{ line, col, message: e.message }] };
  }
}
