// @ts-check
// Gate table and matrices, ported from src/io/circuit_io.cpp and src/cpu/gates.cpp.
// Matrices are the *uncontrolled* gate: cx gives X, ccx gives X, crz gives RZ.

/** @typedef {{ params: number, targets: number, controls: number }} GateSpec */

/** Arity of every gate the C++ parser accepts. `mat` has a variable arity and is not in the table.
 *  @type {Record<string, GateSpec>} */
export const GATES = {
  h: { params: 0, targets: 1, controls: 0 }, x: { params: 0, targets: 1, controls: 0 },
  y: { params: 0, targets: 1, controls: 0 }, z: { params: 0, targets: 1, controls: 0 },
  s: { params: 0, targets: 1, controls: 0 }, sdg: { params: 0, targets: 1, controls: 0 },
  t: { params: 0, targets: 1, controls: 0 }, tdg: { params: 0, targets: 1, controls: 0 },
  rx: { params: 1, targets: 1, controls: 0 }, ry: { params: 1, targets: 1, controls: 0 },
  rz: { params: 1, targets: 1, controls: 0 }, u3: { params: 3, targets: 1, controls: 0 },
  p: { params: 1, targets: 1, controls: 0 }, cp: { params: 1, targets: 1, controls: 1 },
  crx: { params: 1, targets: 1, controls: 1 }, cry: { params: 1, targets: 1, controls: 1 },
  cu3: { params: 3, targets: 1, controls: 1 },
  swap: { params: 0, targets: 2, controls: 0 }, cx: { params: 0, targets: 1, controls: 1 },
  cy: { params: 0, targets: 1, controls: 1 }, cz: { params: 0, targets: 1, controls: 1 },
  ch: { params: 0, targets: 1, controls: 1 }, crz: { params: 1, targets: 1, controls: 1 },
  ccx: { params: 0, targets: 1, controls: 2 }, cswap: { params: 0, targets: 2, controls: 1 },
};

const R = Math.SQRT1_2;

/** Row-major interleaved re,im from a list of [re, im] pairs. @param {number[][]} e */
function mat(e) {
  const out = new Float64Array(e.length * 2);
  e.forEach(([re, im], i) => { out[2 * i] = re; out[2 * i + 1] = im; });
  return out;
}

/** @param {number} theta */
function rx(theta) {
  const c = Math.cos(theta / 2), s = Math.sin(theta / 2);
  return mat([[c, 0], [0, -s], [0, -s], [c, 0]]);
}
/** @param {number} theta */
function ry(theta) {
  const c = Math.cos(theta / 2), s = Math.sin(theta / 2);
  return mat([[c, 0], [-s, 0], [s, 0], [c, 0]]);
}
/** @param {number} theta */
function rz(theta) {
  const h = theta / 2;
  return mat([[Math.cos(h), -Math.sin(h)], [0, 0], [0, 0], [Math.cos(h), Math.sin(h)]]);
}
/** @param {number} theta @param {number} phi @param {number} lambda */
function u3(theta, phi, lambda) {
  const c = Math.cos(theta / 2), s = Math.sin(theta / 2);
  return mat([
    [c, 0], [-Math.cos(lambda) * s, -Math.sin(lambda) * s],
    [Math.cos(phi) * s, Math.sin(phi) * s],
    [Math.cos(phi + lambda) * c, Math.sin(phi + lambda) * c],
  ]);
}

/** Matrix of the uncontrolled gate, row-major, 2^k x 2^k, interleaved re,im.
 *  A name with leading 'c' controls (cx, ccx, crz, cswap, ...) gives its base gate's matrix.
 *  For `mat`, `params` is the entry list itself, interleaved re,im in row-major order.
 *  @param {string} name @param {number[]} [params] @returns {Float64Array} */
export function gateMatrix(name, params = []) {
  if (name === 'mat') {
    const k = Math.round(Math.log2(Math.sqrt(params.length / 2)));
    if (!(k >= 1 && k <= 6) || params.length !== 2 * 4 ** k)
      throw new Error(`mat needs 2*(2^k)^2 numbers for k = 1..6, got ${params.length}`);
    return Float64Array.from(params);
  }
  const spec = GATES[name];
  if (!spec) throw new Error(`unknown gate '${name}'`);
  if (params.length !== spec.params)
    throw new Error(`${name} takes ${spec.params} parameter(s), got ${params.length}`);
  const [p0, p1, p2] = params;
  switch (name.slice(spec.controls)) {
    case 'h': return mat([[R, 0], [R, 0], [R, 0], [-R, 0]]);
    case 'x': return mat([[0, 0], [1, 0], [1, 0], [0, 0]]);
    case 'y': return mat([[0, 0], [0, -1], [0, 1], [0, 0]]);
    case 'z': return mat([[1, 0], [0, 0], [0, 0], [-1, 0]]);
    case 's': return mat([[1, 0], [0, 0], [0, 0], [0, 1]]);
    case 'sdg': return mat([[1, 0], [0, 0], [0, 0], [0, -1]]);
    case 't': return mat([[1, 0], [0, 0], [0, 0], [Math.cos(Math.PI / 4), Math.sin(Math.PI / 4)]]);
    case 'tdg': return mat([[1, 0], [0, 0], [0, 0], [Math.cos(Math.PI / 4), -Math.sin(Math.PI / 4)]]);
    case 'rx': return rx(p0);
    case 'ry': return ry(p0);
    case 'rz': return rz(p0);
    case 'u3': return u3(p0, p1, p2);
    case 'p': return u3(0, 0, p0); // diag(1, e^{i lambda}), as in Qiskit
    case 'swap':
      return mat([
        [1, 0], [0, 0], [0, 0], [0, 0],
        [0, 0], [0, 0], [1, 0], [0, 0],
        [0, 0], [1, 0], [0, 0], [0, 0],
        [0, 0], [0, 0], [0, 0], [1, 0],
      ]);
    default: throw new Error(`no matrix for gate '${name}'`);
  }
}
