// @ts-check
// The state drawn as a cube of points (WebGL2). One point per amplitude: colour is phase, size is probability,
// position comes from the bits of the index (layout.js). Amplitudes are read from a float texture by index,
// so a state change is one texture upload and the move from the old state to the new one runs on the GPU.
import { MAX_FIELD_QUBITS, PHASE_STOPS, axisBits, maxProbability, ease } from './layout.js';
import { createSequencer } from './sequencer.js';
import { createBackdrop, pickSources, projectIndex, MAX_SOURCES, BLUR_POINTS } from './backdrop.js';

const MAX_PIXELS = 2.3e6;
const MAX_DPR = 2;
const MOVE_MS = 700;
const COLLAPSE_MS = 900;
const DEFAULT_SPLIT = 0.22; // how far apart the two halves of the cube open, in half-widths of the cube, when a target qubit is set
const LINK_BUDGET = 1024; // most partner lines drawn, so a dense state at 17 qubits does not turn into a white block
const TEX_BITS = 9; // texture rows are 512 amplitudes wide
const PALETTE = new Float32Array(PHASE_STOPS.flat().map((v) => v / 255));

const COMMON = `#version 300 es
precision highp float; precision highp int;
uniform sampler2D uA, uB; uniform float uT, uPmax, uAspect, uSize, uDpr, uFit, uCount, uSplit; uniform int uPass;
uniform ivec4 uBits; uniform vec2 uShift; uniform vec3 uCam; uniform vec3 uPal[4]; uniform int uTarget;
vec2 amp(int id){ivec2 q=ivec2(id&511,id>>9);return mix(texelFetch(uA,q,0).xy,texelFetch(uB,q,0).xy,uT);}
vec3 cell(int id){return vec3(id&((1<<uBits.x)-1),(id>>uBits.x)&((1<<uBits.y)-1),id>>(uBits.x+uBits.y));}
vec4 project(int id,out float depth){
  float half_=float(1<<uBits.w)*.5; vec3 p=(cell(id)+.5-vec3(1<<uBits.x,1<<uBits.y,1<<uBits.z)*.5)/half_;
  // with a target qubit the cube opens along the axis after the target's own: points with the bit set move one way, the others the other
  if(uTarget>=0){int ax=uTarget<uBits.x?0:(uTarget<uBits.x+uBits.y?1:2); p[(ax+1)%3]+=float(((id>>uTarget)&1)*2-1)*uSplit;}
  float cy=cos(uCam.x),sy=sin(uCam.x),cp=cos(uCam.y),sp=sin(uCam.y);
  p=vec3(cy*p.x+sy*p.z,p.y,-sy*p.x+cy*p.z); p=vec3(p.x,cp*p.y-sp*p.z,sp*p.y+cp*p.z);
  depth=uCam.z/(uCam.z-p.z); vec2 s=p.xy*2.2/(uCam.z-p.z)*uFit; return vec4(vec2(s.x/uAspect,s.y)+uShift,-p.z*.5,1.);
}
vec3 pal(vec2 a){float t=fract(atan(a.y,a.x)/6.2831853)*4.;int i=int(t);float f=smoothstep(0.,1.,fract(t));
  vec3 c0=uPal[i&3],c1=uPal[(i+1)&3];return sqrt(mix(c0*c0,c1*c1,f));}
`;
const POINT_V = `${COMMON}
out vec3 vC; out float vA;
void main(){
  vec2 a=amp(gl_VertexID); float d; gl_Position=project(gl_VertexID,d);
  // M is the probability relative to the average one, so a typical point is about 1 whatever the qubit count.
  // atan(0,0) is undefined, so a zero amplitude gets a dim neutral colour instead of a phase colour
  float m=dot(a,a), M=m*uCount, lit=smoothstep(.0005,.05,M); vec2 b=m>1e-20?a:vec2(1.,0.);
  float big=lit*min(pow(max(M,1e-6),.27),16.);
  gl_PointSize=clamp(uSize*d*max(big,.34),1.5*uDpr,90.*uDpr);
  vC=mix(vec3(.42,.52,.52),pal(b),lit); vA=mix(.14,1.,lit);
  if(uTarget>=0&&((gl_VertexID>>uTarget)&1)==1)vA*=.55;
  // pass 0 draws the points with real probability, pass 1 the faint ones, which must not hide the first
  if((uPass==0)!=(lit>0.))gl_Position=vec4(2.,2.,2.,1.);
}`;
// solid inside, a narrow smooth edge; fragments outside the disc are discarded so overlap costs little
const POINT_F = `#version 300 es
precision highp float; in vec3 vC; in float vA; out vec4 o;
void main(){float r=length(gl_PointCoord-.5);float a=vA*(1.-smoothstep(.4,.5,r));if(r>.5||a<.05)discard;o=vec4(vC,a);}`;
const LINK_V = `${COMMON}
out float vA; uniform int uStride;
void main(){
  // only about LINK_BUDGET of the partner lines are drawn: line j stands for a scattered pick among the next uStride pairs
  int j=gl_VertexID>>1, k=j*uStride+int((uint(j)*2654435761u>>8)%uint(uStride)), lo=((k>>uTarget)<<(uTarget+1))|(k&((1<<uTarget)-1)), id=(gl_VertexID&1)==0?lo:lo|(1<<uTarget); float d;
  gl_Position=project(id,d); vec2 a=amp(lo),b=amp(lo|(1<<uTarget)); vA=.5*min(1.,sqrt(min(dot(a,a),dot(b,b))/uPmax)*2.);
}`;
const LINK_F = `#version 300 es
precision highp float; in float vA; out vec4 o; void main(){o=vec4(.9,.93,.91,vA);}`;

/** @param {WebGL2RenderingContext} gl @param {string} vs @param {string} fs */
function program(gl, vs, fs) {
  const p = /** @type {WebGLProgram} */ (gl.createProgram());
  for (const [type, src] of /** @type {const} */ ([[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]])) {
    const s = /** @type {WebGLShader} */ (gl.createShader(type));
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader failed');
    gl.attachShader(p, s);
    gl.deleteShader(s); // freed once the program is deleted
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'link failed');
  return p;
}

/** @typedef {'ready' | 'lost' | 'unsupported'} FieldStatus */
/** @typedef {{
 *    status: FieldStatus,
 *    reason: string,
 *    setState(amplitudes: Float32Array, numQubits: number): void,
 *    collapse(index: number): void,
 *    setScroll(t: number): void,
 *    setPlace(x: number, y: number, size?: number): void,
 *    setPartners(target: number | null, qubitsShown?: number, split?: number): void,
 *    setWires(count: number | null): void,
 *    setGates(amount: number): void,
 *    setCircuit(gates: import('./backdrop.js').Gate[], numQubits: number): void,
 *    setQuiet(rects: { left: number, right: number, top: number, bottom: number }[]): void,
 *    setLight(t: number): void,
 *    pause(): void, resume(): void, dispose(): void,
 *    measureFrames(frames: number): Promise<{ msPerFrame: number, width: number, height: number }>,
 *  }} Field */

/**
 * Create the cube on a canvas. Without WebGL2 it returns a field with status 'unsupported' and a reason, and
 * every method does nothing, so the page keeps working. After a lost context, status is 'lost' until the
 * browser restores it; the last state is then drawn again.
 * @param {HTMLCanvasElement} canvas
 * @param {{ onStatus?: (status: FieldStatus, reason: string) => void }} [opts]
 * @returns {Field}
 */
export function createField(canvas, opts = {}) {
  const gl = canvas.getContext('webgl2', { antialias: false, alpha: true, preserveDrawingBuffer: false });
  /** @type {Field} */
  const field = { status: 'unsupported', reason: '', setState() {}, collapse() {}, setScroll() {}, setPlace() {}, setPartners() {}, setWires() {}, setGates() {}, setCircuit() {}, setQuiet() {}, setLight() {}, pause() {}, resume() {}, dispose() {},
    measureFrames: async () => ({ msPerFrame: NaN, width: 0, height: 0 }) };
  const setStatus = (/** @type {FieldStatus} */ s, /** @type {string} */ r) => {
    field.status = s;
    field.reason = r;
    opts.onStatus?.(s, r);
  };
  if (!gl) {
    setStatus('unsupported', 'WebGL2 is not available in this browser.');
    return field;
  }

  const still = () => matchMedia('(prefers-reduced-motion: reduce)').matches;
  /** @type {{ points: WebGLProgram, links: WebGLProgram, tex: WebGLTexture[], loc: Map<string, WebGLUniformLocation | null>, rows: number[],
   *   back: ReturnType<typeof createBackdrop> | null } | null} */ let gpu = null;
  // what the backdrop shows: waves from picked amplitudes, the gates of the last run, boxes to keep clear
  /** @type {{ index: number, phase: number }[]} */ let picks = [];
  /** @type {{ gates: import('./backdrop.js').Gate[], n: number } | null} */ let circuit = null;
  /** @type {{ left: number, right: number, top: number, bottom: number }[]} */ let quiet = [];
  let light = 0, headT = 0, lastRipple = [-1e9, -1e9];
  /** @type {number | null} */ let wiresOverride = null; // null: draw one wire per qubit shown
  let gatesAmount = 1, splitSize = DEFAULT_SPLIT;
  let place = { x: 0, y: 0, size: 1 };
  let n = 0, queuedN = 0, shown = 0, target = -1, scroll = 0, pmaxA = 1, pmaxB = 1, t = 1;
  let yaw = 0, px = 0, py = 0, w = 1, h = 1, dpr = 1;
  let running = true, dirty = true, raf = 0, last = 0, disposed = false;
  /** @type {Float32Array | null} */ let from = null, to = null; // from: where the move starts; to: the state being shown

  /** @typedef {{ kind: 'state' | 'collapse', amps: Float32Array, n: number }} Move */
  const seq = createSequencer({ duration: (/** @type {Move} */ m) => (still() ? 0 : m.kind === 'collapse' ? COLLAPSE_MS : MOVE_MS) });

  function build() {
    const g = /** @type {WebGL2RenderingContext} */ (gl);
    const tex = [0, 1].map(() => {
      const x = /** @type {WebGLTexture} */ (g.createTexture());
      g.bindTexture(g.TEXTURE_2D, x);
      g.texStorage2D(g.TEXTURE_2D, 1, g.RG32F, 1 << TEX_BITS, 1 << (MAX_FIELD_QUBITS - TEX_BITS));
      for (const k of [g.TEXTURE_MIN_FILTER, g.TEXTURE_MAG_FILTER]) g.texParameteri(g.TEXTURE_2D, k, g.NEAREST);
      return x;
    });
    let back = null;
    try {
      back = createBackdrop(g);
    } catch {
      // the cube still works without its background
    }
    gpu = { points: program(g, POINT_V, POINT_F), links: program(g, LINK_V, LINK_F), tex, loc: new Map(), rows: [0, 0], back };
    if (from) upload(0, from);
    if (to) upload(1, to);
    if (circuit) back?.setCircuit(circuit.gates, circuit.n);
    back?.setPoints(picks.map((p) => p.phase));
  }

  const animating = () => !!gpu?.back && !still() && light === 0;

  /** @param {number} slot @param {Float32Array} data */
  function upload(slot, data) {
    const g = /** @type {WebGL2RenderingContext} */ (gl);
    const cur = /** @type {NonNullable<typeof gpu>} */ (gpu);
    const rows = Math.max(1, Math.ceil(data.length / 2 / (1 << TEX_BITS)));
    const cover = Math.max(rows, cur.rows[slot]); // also zero any rows an earlier, larger state left behind
    const padded = new Float32Array((cover * 2) << TEX_BITS);
    padded.set(data);
    cur.rows[slot] = rows;
    g.bindTexture(g.TEXTURE_2D, cur.tex[slot]);
    g.pixelStorei(g.UNPACK_ALIGNMENT, 4);
    g.texSubImage2D(g.TEXTURE_2D, 0, 0, 0, 1 << TEX_BITS, cover, g.RG, g.FLOAT, padded);
  }

  /** Amplitudes as drawn right now (the mix of from and to), for starting a move from the middle of another.
   * @returns {Float32Array | null} */
  function displayed() {
    if (!to) return null;
    if (!from || t >= 1) return to;
    const len = Math.max(from.length, to.length), out = new Float32Array(len), e = ease(t);
    for (let i = 0; i < len; i++) out[i] = (from[i] ?? 0) * (1 - e) + (to[i] ?? 0) * e;
    return out;
  }

  /** @param {Move} m */
  function begin(m) {
    from = displayed() ?? m.amps;
    to = m.amps;
    n = m.n;
    shown = m.kind === 'state' ? n : Math.min(shown, n);
    if (target >= shown) target = -1;
    pmaxA = maxProbability(from, Math.log2(from.length / 2));
    pmaxB = maxProbability(m.amps, n);
    t = 0;
    picks = pickSources(m.amps, m.n, BLUR_POINTS);
    gpu?.back?.setPoints(picks.map((p) => p.phase));
    if (gpu) {
      upload(0, from);
      upload(1, to);
    }
    dirty = true;
  }

  /** @param {Float32Array} amps @param {number} q @param {'state' | 'collapse'} kind */
  function submit(amps, q, kind) {
    if (disposed) return;
    queuedN = q;
    seq.submit({ kind, amps, n: q }, begin);
    if (still()) t = 1;
    dirty = true;
    schedule();
  }

  function resize() {
    const r = canvas.getBoundingClientRect();
    dpr = Math.min(window.devicePixelRatio || 1, MAX_DPR);
    const k = Math.min(1, Math.sqrt(MAX_PIXELS / Math.max(1, r.width * dpr * r.height * dpr)));
    w = Math.max(1, Math.round(r.width * dpr * k));
    h = Math.max(1, Math.round(r.height * dpr * k));
    dpr *= k;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    dirty = true;
  }

  function draw() {
    const g = /** @type {WebGL2RenderingContext} */ (gl);
    g.viewport(0, 0, w, h);
    g.clearColor(0, 0, 0, 0);
    g.clear(g.COLOR_BUFFER_BIT | g.DEPTH_BUFFER_BIT);
    if (!gpu || !to) return;
    const cur = gpu;
    const bits = axisBits(shown);
    const maxBits = Math.max(bits.bx, bits.by, bits.bz);
    const aspect = w / h, fit = Math.min(1, aspect) * place.size, dist = 3.6;
    const spacingPx = (2 / 2 ** maxBits) * ((2.2 / (dist - 0.4)) * fit * (h / 2)) * 0.4;
    const pmax = pmaxA + (pmaxB - pmaxA) * ease(t);
    const cam = /** @type {[number, number, number]} */ ([yaw + scroll * Math.PI * 0.5 + px * 0.12, 0.45 + py * 0.08 - scroll * 0.2, dist]);
    const now = performance.now();
    const frozen = still() || light > 0;
    const paired = target >= 0 && target < shown;
    // the halves breathe a little; with reduced motion they stay open by a fixed amount
    const split = paired ? splitSize * (still() ? 1 : 0.8 + 0.2 * Math.sin(now * 0.0015)) : 0;
    const scene = { aspect, half: h / 2, dpr, now: frozen ? 0 : now, wires: wiresOverride ?? shown, yaw: cam[0], pitch: cam[1], gates: light > 0 ? 0 : gatesAmount, wave: 1, light,
      head: frozen ? 99 : -aspect + (((now - headT) / 1000) * aspect * 2) / 1.35, floor: light > 0 ? 0 : 0.1,
      k: paired ? target : -1, kOn: paired ? 1 : 0 };
    const back = cur.back;
    if (back) {
      back.setSources(picks.slice(0, MAX_SOURCES).filter((p) => p.index < 2 ** shown).map((p) => {
        const [x, y] = projectIndex(p.index, shown, cam, fit);
        return { x: x + place.x * aspect, y: y + place.y, phase: p.phase };
      }));
      back.setQuiet(quiet, innerWidth, innerHeight);
      back.back(scene, frozen);
    }
    if (light > 0) return; // the pale half shows only the still contours
    g.enable(g.BLEND);
    g.blendFuncSeparate(g.SRC_ALPHA, g.ONE_MINUS_SRC_ALPHA, g.ONE, g.ONE_MINUS_SRC_ALPHA);
    for (const [prog, count, mode, pass] of /** @type {const} */ ([
      [gpu.points, 2 ** shown, g.POINTS, 0],
      [gpu.points, 2 ** shown, g.POINTS, 1],
      [gpu.links, paired ? 2 * Math.min(LINK_BUDGET, 2 ** (shown - 1)) : 0, g.LINES, 0],
    ])) {
      if (!count) continue;
      // links go on top, without touching depth; points are depth-tested so near ones cover far ones.
      // Faint points come second and do not write depth, so a big bright point is never cut by one in front of it.
      if (mode === g.POINTS) {
        g.enable(g.DEPTH_TEST);
        g.depthMask(pass === 0);
      } else {
        g.disable(g.DEPTH_TEST);
        g.depthMask(false);
      }
      g.useProgram(prog);
      const u = (/** @type {string} */ k) => {
        const key = (mode === g.POINTS ? 'p.' : 'l.') + k;
        if (!cur.loc.has(key)) cur.loc.set(key, g.getUniformLocation(prog, k));
        return cur.loc.get(key) ?? null;
      };
      for (const i of [0, 1]) {
        g.activeTexture(g.TEXTURE0 + i);
        g.bindTexture(g.TEXTURE_2D, gpu.tex[i]);
        g.uniform1i(u(i ? 'uB' : 'uA'), i);
      }
      g.uniform1f(u('uT'), ease(t));
      g.uniform1f(u('uPmax'), Math.max(pmax, 1e-12));
      g.uniform1f(u('uAspect'), aspect);
      g.uniform1f(u('uSize'), spacingPx);
      g.uniform1f(u('uDpr'), dpr);
      g.uniform1f(u('uFit'), fit);
      g.uniform2f(u('uShift'), place.x, place.y);
      g.uniform1f(u('uCount'), 2 ** n);
      g.uniform1i(u('uPass'), pass);
      g.uniform4i(u('uBits'), bits.bx, bits.by, bits.bz, maxBits);
      g.uniform3f(u('uCam'), cam[0], cam[1], dist);
      g.uniform3fv(u('uPal'), PALETTE);
      g.uniform1i(u('uTarget'), target);
      g.uniform1f(u('uSplit'), split);
      if (mode === g.LINES) g.uniform1i(u('uStride'), Math.max(1, 2 ** (shown - 1) / LINK_BUDGET));
      g.drawArrays(mode, 0, count);
    }
    back?.front(scene);
    g.disable(g.BLEND);
    g.disable(g.DEPTH_TEST);
    g.depthMask(true);
  }

  function frame(/** @type {number} */ now) {
    raf = 0;
    if (disposed || !running || document.hidden || field.status !== 'ready') return;
    const dt = last ? Math.min(100, now - last) : 0;
    last = now;
    const p = seq.tick(dt, begin);
    if (seq.busy || p < 1) {
      t = Math.min(1, p);
      dirty = true;
    } else if (t < 1) {
      t = 1;
      dirty = true;
    }
    if (animating()) dirty = true; // the waves move
    if (dirty) {
      dirty = false;
      draw();
    }
    if (seq.busy || seq.pending || animating()) schedule();
    else last = 0;
  }

  function schedule() {
    if (!raf && !disposed && running && !document.hidden && field.status === 'ready') raf = requestAnimationFrame(frame);
  }

  /** @param {PointerEvent} e */
  const onPointer = (e) => {
    if (still()) return;
    const r = canvas.getBoundingClientRect();
    px = ((e.clientX - r.left) / Math.max(1, r.width)) * 2 - 1;
    py = ((e.clientY - r.top) / Math.max(1, r.height)) * 2 - 1;
    // a small ripple each time the pointer has moved about 110 px since the last one
    if (light === 0 && Math.hypot(e.clientX - lastRipple[0], e.clientY - lastRipple[1]) > 110) {
      lastRipple = [e.clientX, e.clientY];
      gpu?.back?.ripple(px * (w / h), -py, false, performance.now());
    }
    dirty = true;
    schedule();
  };
  const onVisible = () => {
    last = 0;
    schedule();
  };
  const onLost = (/** @type {Event} */ e) => {
    e.preventDefault();
    gpu = null;
    setStatus('lost', 'The graphics context was lost. The cube will return if the browser restores it.');
  };
  const onRestored = () => {
    try {
      build();
    } catch (e) {
      setStatus('unsupported', `The cube could not restart: ${e instanceof Error ? e.message : String(e)}`);
      return;
    }
    setStatus('ready', '');
    dirty = true;
    schedule();
  };
  const ro = new ResizeObserver(() => {
    resize();
    schedule();
  });
  ro.observe(canvas);
  window.addEventListener('pointermove', onPointer, { passive: true });
  document.addEventListener('visibilitychange', onVisible);
  canvas.addEventListener('webglcontextlost', onLost);
  canvas.addEventListener('webglcontextrestored', onRestored);

  try {
    build();
  } catch (e) {
    setStatus('unsupported', `The cube could not start: ${e instanceof Error ? e.message : String(e)}`);
    ro.disconnect();
    return field;
  }
  setStatus('ready', '');
  resize();

  return Object.assign(field, {
    setState(/** @type {Float32Array} */ amplitudes, /** @type {number} */ numQubits) {
      axisBits(numQubits); // throws RangeError above 17 qubits
      if (amplitudes.length !== 2 * 2 ** numQubits) throw new RangeError('amplitudes must hold 2^(n+1) numbers');
      submit(amplitudes, numQubits, 'state');
    },
    collapse(/** @type {number} */ index) {
      // checked against the last state submitted, which may still be waiting its turn
      if (!queuedN || !Number.isInteger(index) || index < 0 || index >= 2 ** queuedN) throw new RangeError('index out of range');
      const basis = new Float32Array(2 * 2 ** queuedN);
      basis[2 * index] = 1;
      submit(basis, queuedN, 'collapse');
    },
    setScroll(/** @type {number} */ s) {
      scroll = Math.min(1, Math.max(0, s));
      dirty = true;
      schedule();
    },
    // where the cube's centre sits, from -1 to 1 across the canvas (y up), and its size (1 is the default)
    setPlace(/** @type {number} */ x, /** @type {number} */ y, size = 1) {
      place = { x, y, size };
      dirty = true;
      schedule();
    },
    // target: the qubit whose partners are linked, or null for none. qubitsShown: how many qubits the cube shows (0 draws the single
    // amplitude of no qubits). split: how far the two halves open, in half-widths of the cube; the default is kept when it is left out.
    setPartners(/** @type {number | null} */ q, /** @type {number | undefined} */ qubitsShown, /** @type {number | undefined} */ split) {
      if (qubitsShown !== undefined) shown = Math.min(n || qubitsShown, Math.max(0, Math.round(qubitsShown)));
      target = q === null || q < 0 || q >= shown ? -1 : Math.floor(q);
      splitSize = split === undefined || !(split >= 0) ? DEFAULT_SPLIT : Math.min(1, split);
      dirty = true;
      schedule();
    },
    // how many wires the background draws, 0 to 28; null follows the qubits the cube shows
    setWires(/** @type {number | null} */ count) {
      wiresOverride = count === null || !(count >= 0) ? null : Math.min(28, Math.round(count));
      dirty = true;
      schedule();
    },
    // how strongly the gates of the last run show, 0..1 (1 by default)
    setGates(/** @type {number} */ amount) {
      gatesAmount = Math.min(1, Math.max(0, amount));
      dirty = true;
      schedule();
    },
    setCircuit(/** @type {import('./backdrop.js').Gate[]} */ gates, /** @type {number} */ numQubits) {
      gpu?.back?.setCircuit(gates, numQubits);
      circuit = { gates, n: numQubits };
      headT = performance.now();
      dirty = true;
      schedule();
    },
    setQuiet(/** @type {{ left: number, right: number, top: number, bottom: number }[]} */ rects) {
      quiet = rects;
      dirty = true;
      schedule();
    },
    setLight(/** @type {number} */ s) {
      light = Math.min(1, Math.max(0, s));
      dirty = true;
      schedule();
    },
    pause() {
      running = false;
      cancelAnimationFrame(raf);
      raf = 0;
    },
    resume() {
      running = true;
      last = 0;
      schedule();
    },
    dispose() {
      disposed = true;
      cancelAnimationFrame(raf);
      ro.disconnect();
      window.removeEventListener('pointermove', onPointer);
      document.removeEventListener('visibilitychange', onVisible);
      canvas.removeEventListener('webglcontextlost', onLost);
      canvas.removeEventListener('webglcontextrestored', onRestored);
      if (gpu) {
        gl.deleteProgram(gpu.points);
        gl.deleteProgram(gpu.links);
        gpu.back?.dispose();
        for (const x of gpu.tex) gl.deleteTexture(x);
        gpu = null;
      }
      gl.getExtension('WEBGL_lose_context')?.loseContext();
    },
    /** Draw `frames` frames back to back with no frame limit, reading one pixel back after each so the
     * GPU has to finish. Returns the mean milliseconds per frame. */
    async measureFrames(/** @type {number} */ frames) {
      if (!(frames > 0) || disposed || field.status !== 'ready') return { msPerFrame: NaN, width: w, height: h };
      const px1 = new Uint8Array(4);
      const saved = yaw;
      const t0 = performance.now();
      for (let i = 0; i < frames; i++) {
        yaw += 0.01;
        draw();
        gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px1);
      }
      const ms = (performance.now() - t0) / frames;
      yaw = saved;
      dirty = true;
      return { msPerFrame: ms, width: w, height: h };
    },
  });
}
