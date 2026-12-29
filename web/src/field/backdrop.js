// @ts-check
// The background of the phase field (WebGL2, drawn on the cube's canvas): contour lines of waves that start at
// amplitudes of the state, one wire per qubit with the gates of the last run, and a few blurred points for
// depth. Positions are in half-heights: y runs -1..1 and x runs -aspect..aspect.
// The waves are smooth, so they are worked out on a quarter-size grid and only the thin lines and wires are
// drawn at full size. Without EXT_color_buffer_float the grid is skipped and the waves are worked out per pixel.
import { MAX_FIELD_QUBITS, PHASE_STOPS, positionOf, phaseTurns } from './layout.js';

export const MAX_SOURCES = 6;
export const MAX_RIPPLES = 7;
export const MAX_QUIET = 8;
export const BLUR_POINTS = 30;
const RIPPLE_MS = { big: 2400, small: 1500 };

/** What a part of a gate is, in the order they are drawn (links first). */
export const PART = /** @type {const} */ ({ link: 0, dot: 1, h: 2, x: 3, swap: 4, box: 5, zero: 6, one: 7 });

/** A gate of the last run. `t`: h, x, r (any other single-qubit box), p (controlled phase), s (swap) or m
 * (measurement of every qubit; `k` is the outcome index). `k` is the target, `c` the control or -1, `a` the angle in radians.
 * @typedef {{ t: 'h' | 'x' | 'r' | 'p' | 's' | 'm', k: number, c: number, a?: number }} Gate */
/** @typedef {{ col: number, a: number, b: number, kind: number, phase: number }} Part */

/** Put the gates in columns the way a circuit diagram is drawn: each goes in the earliest column where every
 * wire from its lowest to its highest qubit is free, so gates that share a wire never share a column and the
 * order on each wire is kept. A measurement takes the last column. Phase is a fraction of a turn, or -1.
 * @param {Gate[]} gates
 * @param {number} n qubits (wires)
 * @returns {{ parts: Part[], cols: number, gateCols: number[] }} gateCols: the column of each gate, in order */
export function packColumns(gates, n) {
  const free = new Array(n).fill(0);
  /** @type {Part[]} */ const parts = [];
  /** @type {number[]} */ const gateCols = [];
  let cols = 0;
  const turns = (/** @type {number | undefined} */ a) => (a === undefined ? -1 : (((a / (2 * Math.PI)) % 1) + 1) % 1);
  for (const g of gates) {
    const lo = g.t === 'm' ? 0 : Math.min(g.k, g.c < 0 ? g.k : g.c);
    const hi = g.t === 'm' ? n - 1 : Math.max(g.k, g.c);
    if (lo < 0 || hi >= n) throw new RangeError('gate outside the circuit');
    let col = 0;
    for (let q = lo; q <= hi; q++) col = Math.max(col, free[q]);
    for (let q = lo; q <= hi; q++) free[q] = col + 1;
    cols = Math.max(cols, col + 1);
    gateCols.push(col);
    const add = (/** @type {number} */ a, /** @type {number} */ b, /** @type {number} */ kind, phase = -1) => parts.push({ col, a, b, kind, phase });
    if (g.t === 'm') for (let q = 0; q < n; q++) add(q, q, (g.k >> q) & 1 ? PART.one : PART.zero);
    else {
      const ph = g.t === 'p' ? turns(g.a) : -1;
      if (g.c >= 0) add(g.k, g.c, PART.link, ph);
      if (g.t === 'p') add(g.k, g.k, PART.dot, ph);
      else add(g.k, g.k, g.t === 's' ? PART.swap : g.t === 'h' ? PART.h : g.t === 'x' ? PART.x : PART.box);
      if (g.c >= 0) add(g.c, g.c, g.t === 's' ? PART.swap : PART.dot, ph);
    }
  }
  return { parts: parts.sort((x, y) => x.kind - y.kind), cols, gateCols };
}

/** Choose up to `count` different amplitudes, each by its probability. A measured state has one non-zero
 * amplitude and gives one; a GHZ state gives two. The draw is seeded so the same state gives the same waves.
 * @param {Float32Array} amps interleaved re, im
 * @param {number} n qubits
 * @param {number} count
 * @param {number} [seed]
 * @returns {{ index: number, phase: number }[]} phase in turns */
export function pickSources(amps, n, count, seed = 1) {
  const size = 2 ** n;
  const prob = new Float64Array(size);
  let total = 0;
  for (let i = 0; i < size; i++) total += prob[i] = amps[2 * i] ** 2 + amps[2 * i + 1] ** 2;
  const all = total;
  let s = seed >>> 0;
  const rand = () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const out = [];
  for (let j = 0; j < count && total > all * 1e-9 && all > 0; j++) {
    let r = rand() * total, i = 0;
    for (; i < size - 1; i++) if ((r -= prob[i]) < 0 && prob[i] > 0) break;
    while (prob[i] === 0) i = (i + 1) % size;
    out.push({ index: i, phase: phaseTurns(amps[2 * i], amps[2 * i + 1]) });
    total -= prob[i];
    prob[i] = 0;
  }
  return out;
}

/** Where the cube draws an index, in half-heights. Same lattice and camera as the point shader in cube.js.
 * @param {number} index @param {number} n @param {[number, number, number]} cam yaw, pitch, distance @param {number} fit */
export function projectIndex(index, n, cam, fit) {
  const [x, y, z] = positionOf(index, n);
  const [cy, sy, cp, sp] = [Math.cos(cam[0]), Math.sin(cam[0]), Math.cos(cam[1]), Math.sin(cam[1])];
  const rx = cy * x + sy * z, rz = -sy * x + cy * z;
  const k = (2.2 * fit) / (cam[2] - (sp * y + cp * rz));
  return /** @type {[number, number]} */ ([rx * k, (cp * y - sp * rz) * k]);
}

const COMMON = `#version 300 es
precision highp float; precision highp int;
const float TAU=6.2831853;
uniform float uAspect,uTime,uHalf,uDpr,uWires,uTot,uHead,uFloor; uniform vec4 uS[${MAX_SOURCES}],uR[${MAX_RIPPLES}],uM[${MAX_QUIET}]; uniform float uRw[${MAX_RIPPLES}],uMa[${MAX_QUIET}];
vec3 pal(float t){vec3 c[4]=vec3[4](${PHASE_STOPS.map((c) => `vec3(${c.map((v) => (v / 255).toFixed(4)).join(',')})`).join(',')});t=fract(t)*4.;int i=int(t);vec3 a=c[i%4],b=c[(i+1)%4];return sqrt(mix(a*a,b*b,smoothstep(0.,1.,fract(t))));}
vec2 warp(vec2 p,out float g){g=0.;vec2 o=p;for(int i=0;i<${MAX_RIPPLES};i++){if(uR[i].w<=.002)continue;vec2 d=p-uR[i].xy;float r=length(d)+1e-3,x=(r-uR[i].z)/uRw[i],e=exp(-x*x)*uR[i].w;o-=d/r*e*uRw[i]*.42;g+=e;}return o;}
vec2 psi(vec2 p,out vec2 gt){vec2 f=vec2(0),dx=vec2(0),dy=vec2(0);for(int i=0;i<${MAX_SOURCES};i++){vec2 d=p-uS[i].xy;float r=sqrt(dot(d,d)+.004),th=17.5*r+uS[i].z*TAU-uTime;vec2 e=uS[i].w/sqrt(r+.2)*vec2(cos(th),sin(th)),q=vec2(-e.y,e.x)*17.5/r;f+=e;dx+=q*d.x;dy+=q*d.y;}
  float m=dot(f,f)+1e-5;gt=vec2(f.x*dx.y-f.y*dx.x,f.x*dy.y-f.y*dy.x)/m;return f;}
float keep(vec2 p){float k=1.;for(int i=0;i<${MAX_QUIET};i++){if(uMa[i]<=0.)continue;float d=length(max(abs(p-uM[i].xy)-uM[i].zw,0.));k*=mix(1.,mix(uFloor,1.,smoothstep(0.,.3,d)),uMa[i]);}return k;}
float lift(vec2 f){return f.x/(1.+length(f))*.018;}
float wireY(float j){return 1.-2.*(j+1.)/(uTot+1.);}
`;
const FULL_V = `${COMMON}out vec2 vP; void main(){vec2 c=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);vP=vec2(c.x*uAspect,c.y);gl_Position=vec4(c,1.,1.);}`;
// quarter-size pass: a = wave and its phase slope, b = ripple shift, ripple glow, dimming behind text
const GRID_F = `${COMMON}in vec2 vP; layout(location=0) out vec4 a; layout(location=1) out vec4 b;
void main(){float g;vec2 w=warp(vP,g),gt,f=psi(w,gt);a=vec4(f,clamp(gt,-400.,400.));b=vec4(w.y-vP.y,g,keep(vP),1.);}`;
/** @param {boolean} grid */
const backF = (grid) => `${COMMON}${grid ? 'uniform sampler2D uA,uB;\n' : ''}in vec2 vP; out vec4 o; uniform vec2 uMid; uniform float uK,uKon,uWave,uLight;
void main(){
  ${grid ? 'vec2 uv=vec2(vP.x/uAspect,vP.y)*.5+.5; vec4 A=texture(uA,uv),B=texture(uB,uv); float g=B.y,k=B.z,wy=vP.y+B.x; vec2 f=A.xy,gt=A.zw;' : 'float g; vec2 w=warp(vP,g),gt,f=psi(w,gt); float k=keep(vP),wy=w.y;'}
  float lv=length(gt)*4./TAU+1e-3,th=(dot(f,f)>1e-12?atan(f.y,f.x):0.)/TAU*4.;
  float px=abs(fract(th+.5)-.5)/lv*uHalf, gap=uHalf/lv/uDpr;
  float line=(1.-smoothstep(.6*uDpr,.6*uDpr+1.,px))*smoothstep(6.,18.,gap)*step(1e-12,dot(f,f))*step(1e-6,length(gt));
  if(uLight>0.){o=vec4(mix(vec3(.863,.906,.890),vec3(.655,.757,.722),line*k*uLight),1.);return;}
  vec3 ground=vec3(.0235,.0863,.1098); vec2 md=vP-uMid; float near=exp(-dot(md,md)*.8);
  float b=(mix(.34,.95,near)+g*1.1)*k*uWave;
  vec3 c=ground+pal(floor(th+.5)/4.)*line*b*.62+pal(th/4.)*(.045+.05*near+.10*g)*k*uWave*smoothstep(.05,.9,length(f));
  float jf=(1.-(wy-lift(f)))*.5*(uTot+1.)-1.,j=floor(jf+.5),d=abs(jf-j)/(.5*(uTot+1.))*uHalf,on=j<0.?0.:clamp(uWires-j,0.,1.);
  float tr=vP.x<uHead?exp((vP.x-uHead)*2.2):0., hit=(abs(j-uK)<.5?1.:0.)*uKon;
  float wl=(1.-smoothstep((.5+hit*.8)*uDpr,(.5+hit*.8)*uDpr+1.,d))*on;
  c=mix(c,mix(vec3(.30,.46,.50),vec3(.90,.93,.91),clamp(tr+hit,0.,1.)),wl*clamp((.62+tr*.38+hit)*mix(k,k*k,hit),0.,1.));
  o=vec4(c,1.);
}`;
// one quad per gate part (see PART)
const GATE_V = `${COMMON}layout(location=0) in vec4 a; layout(location=1) in float ph; uniform float uSize; out vec2 q; flat out float kind,phase,lit; out vec2 vP;
void main(){
  vec2 c=vec2(float(gl_VertexID&1),float(gl_VertexID>>1))*2.-1.; float x=mix(-uAspect,uAspect,.02+a.x*.96),g; vec2 gt;
  vec2 p0=vec2(x,wireY(a.y)),p1=vec2(x,wireY(a.z)); p0.y+=lift(psi(p0,gt)); p1.y+=lift(psi(p1,gt)); p0+=p0-warp(p0,g); p1+=p1-warp(p1,g);
  float px=uDpr/uHalf; vec2 mid=(p0+p1)*.5, h=a.w<.5?vec2(1.6*px,abs(p0.y-p1.y)*.5):vec2((uSize+1.5)*px); if(a.w>.5)mid=p0;
  q=c*h/px; vP=mid+c*h; kind=a.w; phase=ph; float since=uHead-x; lit=since<0.?-1.:exp(-since*1.5); gl_Position=vec4(vP.x/uAspect,vP.y,0.,1.);
}`;
const GATE_F = `${COMMON}in vec2 q,vP; flat in float kind,phase,lit; uniform float uSize,uGate; out vec4 o;
float box(vec2 p,vec2 b,float r){vec2 d=abs(p)-b+r;return length(max(d,0.))+min(max(d.x,d.y),0.)-r;} float ink(float d){return 1.-smoothstep(-.5,.5,d);}
void main(){
  if(lit<0.)discard; float s=uSize,a=0.,fill=0.; vec3 c=phase<0.?vec3(.90,.93,.91):pal(phase);
  if(kind<.5)a=ink(abs(q.x)-.6)*.8; else if(kind<1.5)a=ink(length(q)-s*.36);
  else if(kind<2.5){float d=box(q,vec2(s),s*.22);fill=ink(d);a=max(ink(abs(d+.6)-.6),max(ink(box(abs(q)-vec2(s*.34,0.),vec2(.6,s*.5),0.)),ink(box(q,vec2(s*.34,.6),0.))));}
  else if(kind<3.5){float d=length(q)-s*.85;fill=ink(d);a=max(ink(abs(d+.6)-.6),max(ink(box(q,vec2(.6,s*.85),0.)),ink(box(q,vec2(s*.85,.6),0.))));}
  else if(kind<4.5){vec2 r=vec2(q.x+q.y,q.x-q.y)*.7071;a=max(ink(box(r,vec2(s*.8,.7),0.)),ink(box(r,vec2(.7,s*.8),0.)));}
  else {float d=box(q,vec2(s),kind<5.5?s*.22:s*.9);fill=ink(d);a=kind>6.5?fill:ink(abs(d+.6)-.6);}
  float k=keep(vP)*uGate,b=clamp(.46+lit*.9,0.,1.); vec3 g=vec3(.0235,.0863,.1098); float al=max(a*b,fill*.92)*k; if(al<.004)discard;
  o=vec4(mix(g,c,fill>0.?a*b:1.),al);
}`;
const BLUR_V = `${COMMON}uniform vec3 uCam; uniform float uPh[${BLUR_POINTS}],uSide; out vec3 vC; out vec2 vP0; out float vR,vA;
float h1(float n){return fract(sin(n*127.1)*43758.5453);}
void main(){
  float i=float(gl_VertexID),u=h1(i+1.)*2.-1.,t=h1(i+20.)*TAU,r=.8+1.25*h1(i+40.),s=sqrt(1.-u*u); vec3 q=vec3(s*cos(t),u*.8,s*sin(t))*r; q.y+=.06*sin(uTime*.35+i);
  float cy=cos(uCam.x),sy=sin(uCam.x),cp=cos(uCam.y),sp=sin(uCam.y); q=vec3(cy*q.x+sy*q.z,q.y,-sy*q.x+cy*q.z); q=vec3(q.x,cp*q.y-sp*q.z,sp*q.y+cp*q.z);
  float z=uCam.z-q.z; vec2 p=q.xy*2.05/z;
  float side=q.z>0.?1.:0.; bool show=abs(side-uSide)<.5&&z>.35; vR=(.035+.085*h1(i+60.))*2./z; vP0=p; vC=pal(uPh[gl_VertexID]); vA=(side>.5?.13:.2)*smoothstep(.35,.8,z);
  gl_PointSize=show?min(vR*2.*uHalf,900.):0.; gl_Position=show?vec4(p.x/uAspect,p.y,0.,1.):vec4(2.,2.,2.,1.);
}`;
const BLUR_F = `${COMMON}in vec3 vC; in vec2 vP0; in float vR,vA; uniform float uWave; out vec4 o;
void main(){vec2 c=gl_PointCoord*2.-1.;float r=length(c),a=(1.-smoothstep(.72,1.,r))*(.7+.45*smoothstep(.3,.8,r));if(a<=0.)discard;o=vec4(vC,a*vA*uWave*keep(vP0+vec2(c.x,-c.y)*vR));}`;

/** @param {WebGL2RenderingContext} gl @param {string} vs @param {string} fs */
function program(gl, vs, fs) {
  const p = /** @type {WebGLProgram} */ (gl.createProgram());
  for (const [type, src] of /** @type {const} */ ([[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]])) {
    const s = /** @type {WebGLShader} */ (gl.createShader(type));
    gl.shaderSource(s, src);
    gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || 'shader failed');
    gl.attachShader(p, s);
    gl.deleteShader(s);
  }
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || 'link failed');
  const at = new Map();
  return { p, u: (/** @type {string} */ n) => (at.has(n) ? at.get(n) : (at.set(n, gl.getUniformLocation(p, n)), at.get(n))) };
}

/** `wires` is how many wires are drawn (0 to any count; the spacing stays that of at least MAX_FIELD_QUBITS wires).
 * `k` is the wire to light up (-1 for none) and `kOn` how strongly (0..1); both are optional.
 * @typedef {{ aspect: number, half: number, dpr: number, now: number, wires: number, yaw: number, pitch: number,
 *   head: number, gates: number, wave: number, light: number, floor: number, k?: number, kOn?: number }} Frame */

/**
 * @param {WebGL2RenderingContext} gl
 * @param {{ quarter?: boolean }} [opts] `quarter: false` forces the per-pixel fallback
 */
export function createBackdrop(gl, opts = {}) {
  const quarter = opts.quarter !== false && !!gl.getExtension('EXT_color_buffer_float');
  const gridP = quarter ? program(gl, FULL_V, GRID_F) : null;
  const back = program(gl, FULL_V, backF(quarter));
  const gate = program(gl, GATE_V, GATE_F);
  const blur = program(gl, BLUR_V, BLUR_F);
  const empty = gl.createVertexArray();
  const vao = gl.createVertexArray();
  const buf = gl.createBuffer();
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 20, 0);
  gl.vertexAttribDivisor(0, 1);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 20, 16);
  gl.vertexAttribDivisor(1, 1);
  gl.bindVertexArray(null);
  const fbo = quarter ? gl.createFramebuffer() : null;
  const tex = quarter ? [gl.createTexture(), gl.createTexture()] : [];
  let gw = 0, gh = 0;

  const src = new Float32Array(MAX_SOURCES * 4), rip = new Float32Array(MAX_RIPPLES * 4), ripW = new Float32Array(MAX_RIPPLES).fill(1);
  const mask = new Float32Array(MAX_QUIET * 4), maskA = new Float32Array(MAX_QUIET), phases = new Float32Array(BLUR_POINTS);
  /** @type {{ x: number, y: number, big: boolean, t: number }[]} */ let ripples = [];
  let circuit = { count: 0, cols: 1, columnX: /** @type {number[]} */ ([]), wireOf: /** @type {number[]} */ ([]) };
  let colsDone = 0;

  /** @param {{ p: WebGLProgram, u: (n: string) => WebGLUniformLocation | null }} g @param {Frame} s */
  function shared(g, s) {
    gl.useProgram(g.p);
    const f = (/** @type {string} */ n, /** @type {number} */ v) => gl.uniform1f(g.u(n), v);
    f('uAspect', s.aspect); f('uTime', s.now * 0.0006); f('uHalf', s.half); f('uDpr', s.dpr);
    f('uWires', s.wires); f('uTot', Math.max(MAX_FIELD_QUBITS, s.wires)); f('uHead', s.head); f('uFloor', s.floor);
    gl.uniform4fv(g.u('uS'), src);
    gl.uniform4fv(g.u('uR'), rip);
    gl.uniform1fv(g.u('uRw'), ripW);
    gl.uniform4fv(g.u('uM'), mask);
    gl.uniform1fv(g.u('uMa'), maskA);
    return f;
  }

  function wavesPass(/** @type {Frame} */ s) {
    const g = /** @type {NonNullable<typeof gridP>} */ (gridP);
    const w = Math.ceil(gl.canvas.width / 4), h = Math.ceil(gl.canvas.height / 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    if (w !== gw || h !== gh) {
      gw = w;
      gh = h;
      tex.forEach((t, i) => {
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
        for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]])
          gl.texParameteri(gl.TEXTURE_2D, k, v);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0);
      });
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    }
    gl.viewport(0, 0, w, h);
    shared(g, s);
    gl.bindVertexArray(empty);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, gl.canvas.width, gl.canvas.height);
  }

  /** @param {Frame} s @param {number} side 0 behind the cube, 1 in front */
  function blurred(s, side) {
    const f = shared(blur, s);
    gl.uniform3f(blur.u('uCam'), s.yaw, s.pitch * 0.6, 2.6);
    gl.uniform1fv(blur.u('uPh'), phases);
    f('uSide', side);
    f('uWave', s.wave);
    gl.bindVertexArray(empty);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.drawArrays(gl.POINTS, 0, BLUR_POINTS);
  }

  /** @param {() => void} fn */
  function flat(fn) {
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    gl.depthMask(false);
    fn();
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
    gl.bindVertexArray(null);
  }

  /** Drop ripples that have faded and write the rest to the uniform arrays. */
  function stepRipples(/** @type {number} */ now, /** @type {boolean} */ still) {
    ripples = ripples.filter((r) => now - r.t < (r.big ? RIPPLE_MS.big : RIPPLE_MS.small));
    rip.fill(0);
    if (still) return;
    ripples.forEach((r, j) => {
      const a = Math.max(0, now - r.t) / 1000, e = Math.min(1, a / 0.1);
      rip.set([r.x, r.y, a * (r.big ? 1.5 : 0.5), (r.big ? Math.exp(-a * 1.1) : 0.5 * Math.exp(-a * 2.6)) * e * e * (3 - 2 * e)], j * 4);
      ripW[j] = r.big ? 0.2 : 0.085;
    });
  }

  const api = {
    /** 'quarter' when the waves come from the quarter-size grid, 'direct' for the per-pixel fallback. */
    mode: /** @type {'quarter' | 'direct'} */ (quarter ? 'quarter' : 'direct'),
    /** The gates of the last run; they appear from left to right as `head` moves across the page. */
    setCircuit(/** @type {Gate[]} */ gates, /** @type {number} */ n) {
      const { parts, cols } = packColumns(gates, n);
      const data = new Float32Array(parts.length * 5);
      parts.forEach((p, i) => data.set([(p.col + 0.5) / cols, p.a, p.b, p.kind, p.phase], i * 5));
      const wireOf = new Array(cols).fill(0);
      for (const p of [...parts].reverse()) wireOf[p.col] = p.a;
      circuit = { count: parts.length, cols, columnX: Array.from({ length: cols }, (_, c) => (c + 0.5) / cols), wireOf };
      colsDone = 0;
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);
    },
    /** Sources of the waves, in half-heights, with the phase in turns. Slots left over are silent.
     * @param {{ x: number, y: number, phase: number }[]} list */
    setSources(list) {
      src.fill(0);
      list.slice(0, MAX_SOURCES).forEach((a, j) => src.set([a.x, a.y, a.phase, 0.5], j * 4));
    },
    /** Phases (turns) of the blurred points; they cycle through the list. @param {number[]} turnsList */
    setPoints(turnsList) {
      for (let j = 0; j < BLUR_POINTS; j++) phases[j] = turnsList.length ? turnsList[j % turnsList.length] : 0;
    },
    /** Boxes to keep clear, in CSS pixels (as from getBoundingClientRect), and the size of the viewport.
     * @param {{ left: number, right: number, top: number, bottom: number }[]} rects */
    setQuiet(rects, viewW, viewH) {
      maskA.fill(0);
      if (viewW <= 0 || viewH <= 0) return;
      rects.filter((r) => r.bottom >= -80 && r.top <= viewH + 80 && r.right > r.left && r.bottom > r.top).slice(0, MAX_QUIET).forEach((r, i) => {
        maskA[i] = 1;
        mask.set([((r.left + r.right) / viewW - 1) * (viewW / viewH), 1 - (r.top + r.bottom) / viewH, (r.right - r.left) / viewH, (r.bottom - r.top) / viewH], i * 4);
      });
    },
    /** A ripple at a point in half-heights. Small ones come from the pointer and from gate columns; big ones are for callers that want a stronger pulse. */
    ripple(/** @type {number} */ x, /** @type {number} */ y, big = false, now = performance.now()) {
      if (ripples.length >= MAX_RIPPLES) ripples.splice(Math.max(0, ripples.findIndex((r) => !r.big)), 1);
      ripples.push({ x, y, big, t: now });
    },
    /** Draw behind the cube. `still` freezes motion and ripples (reduced motion, or the pale half). */
    back(/** @type {Frame} */ s, still = false) {
      stepRipples(s.now, still);
      // a ripple where the head reaches each column of gates
      // (columns the head passes while the gates are hidden are skipped without a ripple)
      while (!still && colsDone < circuit.cols && s.head >= -s.aspect + 2 * s.aspect * (0.02 + circuit.columnX[colsDone] * 0.96)) {
        const x = -s.aspect + 2 * s.aspect * (0.02 + circuit.columnX[colsDone] * 0.96);
        if (s.gates > 0.01) api.ripple(x, 1 - (2 * (circuit.wireOf[colsDone] + 1)) / (Math.max(MAX_FIELD_QUBITS, s.wires) + 1), false, s.now);
        colsDone++;
      }
      flat(() => {
        if (gridP) wavesPass(s);
        const f = shared(back, s);
        if (gridP)
          tex.forEach((t, i) => {
            gl.activeTexture(gl.TEXTURE0 + i);
            gl.bindTexture(gl.TEXTURE_2D, t);
            gl.uniform1i(back.u(i ? 'uB' : 'uA'), i);
          });
        gl.uniform2f(back.u('uMid'), 0, 0);
        f('uWave', s.wave);
        f('uLight', s.light);
        f('uK', s.k ?? -1);
        f('uKon', s.kOn ?? 0);
        gl.bindVertexArray(empty);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        if (s.light) return;
        blurred(s, 0);
        if (s.gates > 0.01 && circuit.count) {
          const g = shared(gate, s);
          g('uGate', s.gates);
          g('uSize', Math.max(2.2, Math.min(11, (((s.half / s.dpr) * 2 * s.aspect * 0.96) / circuit.cols) * 0.34, (((s.half / s.dpr) * 2) / 18) * 0.3)));
          gl.bindVertexArray(vao);
          gl.blendFuncSeparate(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA, gl.ZERO, gl.ONE);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, circuit.count);
        }
      });
    },
    /** Blurred points that pass in front of the cube. */
    front(/** @type {Frame} */ s) {
      if (s.light) return;
      flat(() => blurred(s, 1));
    },
    dispose() {
      for (const x of [gridP, back, gate, blur]) if (x) gl.deleteProgram(x.p);
      for (const t of tex) gl.deleteTexture(t);
      if (fbo) gl.deleteFramebuffer(fbo);
      gl.deleteBuffer(buf);
      gl.deleteVertexArray(vao);
      gl.deleteVertexArray(empty);
    },
  };
  return api;
}
