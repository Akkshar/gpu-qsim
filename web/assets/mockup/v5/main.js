import { M4_RUNS } from '../../../src/engine/m4-reference.js';
import { State, phaseColour } from './sim.js';
import { createBackdrop, program, NS, NR, NM, NB } from './bg.js';
const $ = (s) => document.querySelector(s),
  clamp = (x, a = 0, b = 1) => Math.min(b, Math.max(a, x)),
  ss = (a, b, x) => {
    x = clamp((x - a) / (b - a));
    return x * x * (3 - 2 * x);
  },
  mix = (a, b, t) => a + (b - a) * t;
const NQ = 17,
  N = 1 << NQ,
  still = matchMedia('(prefers-reduced-motion: reduce)');
const bytes = (b) => {
  const u = ['bytes', 'KiB', 'MiB', 'GiB'];
  let i = 0;
  while (b >= 1024 && i < 3) {
    b /= 1024;
    i++;
  }
  return `${+b.toFixed(1)} ${u[i]}`;
};
const bits = (v, n) => v.toString(2).padStart(n, '0');

/* ---------- particle field: one point per amplitude ---------- */
const VS = `#version 300 es
precision highp float; precision highp int;
layout(location=0) in vec2 a0; layout(location=1) in vec2 a1;
uniform float uT,uN,uAspect,uPx,uFade,uSwap,uCol,uIso; uniform int uK; uniform vec4 uCam; uniform vec2 uShift; uniform vec3 uGoal,uMouse;
out vec4 v; const float TAU=6.2831853;
float hash(uint n){n=(n<<13U)^n;n=n*(n*n*15731U+789221U)+1376312589U;return float(n&0x7fffffffU)/2147483647.;}
vec3 lin(vec3 c){return c*c;}
vec3 pal(float t){vec3 p[4]=vec3[4](vec3(1.,.71,.18),vec3(1.,.31,.39),vec3(.30,.49,1.),vec3(.12,.84,.64));t=fract(t)*4.;int i=int(t);return sqrt(mix(lin(p[i%4]),lin(p[(i+1)%4]),smoothstep(0.,1.,fract(t))));}
void main(){
  int id=gl_VertexID; vec3 p=vec3(0),e=vec3(0),off=vec3(0); float vis=1.;
  for(int j=0;j<17;j++){int ax=j<6?0:(j<12?1:2); float w=float(1<<(j-ax*6))*(ax==2?2.:1.); float g=smoothstep(0.,1.,clamp(uN-float(j),0.,1.)); int b=(id>>j)&1;
    if(b==1&&g<=0.)vis=0.; float bb=float(b);
    if(j==uK&&uSwap>0.){float s=bb*2.-1.; bb=mix(bb,1.-bb,uSwap); off[(ax+1)%3]+=sin(3.14159*uSwap)*s*(1.2+w*.42);}
    p[ax]+=bb*w*g; e[ax]+=w*g;}
  float h=hash(uint(id)); vec3 q=(p-e*.5+off)/63.;
  float c=clamp(uCol*2.1-h*1.1,0.,1.); c=c*c*(3.-2.*c); float an=h*TAU*7.;
  q=mix(q,uGoal,c)+sin(c*3.14159)*.16*vec3(cos(an),sin(an*1.3),sin(an));
  float t=smoothstep(0.,1.,clamp(uT*1.7-.7*(q.z+q.x+1.)*.5,0.,1.)); vec2 a=mix(a0,a1,t); float m=dot(a,a);
  float cy=cos(uCam.x),sy=sin(uCam.x),cp=cos(uCam.y),sp=sin(uCam.y);
  q=vec3(cy*q.x+sy*q.z,q.y,-sy*q.x+cy*q.z); q=vec3(q.x,cp*q.y-sp*q.z,sp*q.y+cp*q.z);
  float f=uCam.w, z=uCam.z-q.z; vec2 s=q.xy*f/z; vec2 n=vec2(s.x/uAspect,s.y)+uShift;
  vec2 d=(n-uMouse.xy)*vec2(uAspect,1.); float r=length(d)+1e-4; n+=d/r*exp(-r*r*16.)*.15*uMouse.z/vec2(uAspect,1.);
  if(z<.06)vis=0.;
  gl_Position=vec4(n,clamp((z-.02)/12.,0.,1.)*2.-1.,1.);
  float lit=smoothstep(.0005,.05,m), big=lit*min(pow(max(m,1e-6),.27),16.);
  gl_PointSize=vis*uFade*clamp(uPx*f/z*max(big,.34),0.,90.); if(vis<.5)gl_Position=vec4(2.,2.,2.,1.);
  float fog=clamp(1.08-(q.z*-1.+.5)*.62,.28,1.); fog=mix(fog,1.,smoothstep(20.,200.,m));
  v=vec4(mix(vec3(.13,.24,.27),pal(atan(a.y,a.x)/TAU+1.)*fog,lit),1.);
}`,
  FS = `#version 300 es
precision mediump float; in vec4 v; out vec4 o; void main(){vec2 p=gl_PointCoord-.5; float r=length(p); float a=1.-smoothstep(.42,.5,r); if(a<.05)discard; o=vec4(v.rgb,a);}`;

const cv = $('#field'),
  gl = cv.getContext('webgl2', { antialias: true, alpha: false, powerPreference: 'high-performance' });
let U = {},
  bufs = [],
  field,
  fieldVao,
  back,
  cur = new Float32Array(2 * N),
  T0 = -1e9,
  state,
  collapse = null,
  dirty = true;
function glInit() {
  field = program(gl, VS, FS);
  gl.useProgram(field.p);
  fieldVao = gl.createVertexArray();
  gl.bindVertexArray(fieldVao);
  for (const n of ['uT', 'uN', 'uAspect', 'uPx', 'uFade', 'uSwap', 'uCol', 'uK', 'uCam', 'uShift', 'uGoal', 'uMouse'])
    U[n] = field.u(n);
  bufs = [0, 1].map((i) => {
    const b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, cur, gl.DYNAMIC_DRAW);
    gl.enableVertexAttribArray(i);
    gl.vertexAttribPointer(i, 2, gl.FLOAT, false, 0, 0);
    return b;
  });
  gl.enable(gl.DEPTH_TEST);
  gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);
  gl.clearColor(6 / 255, 22 / 255, 28 / 255, 1);
  gl.bindVertexArray(null);
  back = createBackdrop(gl);
  document.documentElement.classList.add('gl');
  cv.addEventListener('webglcontextlost', () => document.documentElement.classList.remove('gl'));
}
/* waves start at amplitudes drawn from the state, so a measured state has one source and an entangled one has two */
const src = new Float32Array(NS * 4),
  aim = Array.from({ length: NS }, () => ({ i: 0, ph: 0 })),
  phases = new Float32Array(NB),
  rip = [],
  mask = new Float32Array(NM * 4),
  maskA = new Float32Array(NM),
  ripU = new Float32Array(NR * 4),
  ripW = new Float32Array(NR).fill(1);
let headT = -1e9,
  wires = 17,
  snap = true;
function pickSources(st) {
  const turn = (i) => Math.atan2(st.im[i], st.re[i]) / (2 * Math.PI) + 1,
    ks = [...st.sample(NS).keys()],
    b = [...st.sample(NB).keys()];
  aim.forEach((a, j) => {
    a.i = ks[j % ks.length];
    a.ph = Math.atan2(st.im[a.i], st.re[a.i]);
  });
  for (let j = 0; j < NB; j++) phases[j] = turn(b[j % b.length]) % 1;
}
function ripple(x, y, big) {
  if (still.matches) return;
  if (rip.length >= NR)
    rip.splice(
      Math.max(
        0,
        rip.findIndex((r) => !r.big),
      ),
      1,
    );
  rip.push({ x, y, big, t: performance.now() });
}
function show(st, instant) {
  const next = new Float32Array(2 * N),
    k = Math.sqrt(N);
  for (let i = 0; i < N; i++) {
    next[2 * i] = st.re[i] * k;
    next[2 * i + 1] = st.im[i] * k;
  }
  if (gl) {
    gl.bindBuffer(gl.ARRAY_BUFFER, bufs[0]);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, instant ? next : cur);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufs[1]);
    gl.bufferSubData(gl.ARRAY_BUFFER, 0, next);
  }
  cur = next;
  state = st;
  pickSources(st);
  T0 = instant || still.matches ? -1e9 : performance.now();
  dirty = true;
}
const place = (i) => [((i & 63) - 31.5) / 63, (((i >> 6) & 63) - 31.5) / 63, ((i >> 12) * 2 - 31) / 63];

const OPS = {
  qft: ['Fourier transform of |2081⟩', () => new State(NQ).set(2081).qft()],
  super: ['Hadamard on every qubit: all outcomes equal, all phases zero', () => new State(NQ).all()],
  ghz: ['GHZ state: only the first and last amplitudes are left, half the probability each', () => new State(NQ).ghz()],
  random: ['Random rotations and CZ gates, 8 layers', () => new State(NQ).random(8)],
};
let opNow = 'qft',
  first = true,
  mid = [0, 0];
function apply(op, instant) {
  if (collapse) collapse.end(); // a new gate finishes a collapse that is still playing
  opNow = op;
  headT = instant && !first ? -1e9 : performance.now();
  first = false;
  if (!instant) ripple(mid[0], mid[1], true);
  document
    .querySelectorAll('[data-op]')
    .forEach((b) => b.dataset.op !== 'measure' && b.setAttribute('aria-pressed', b.dataset.op === op));
  if (op === 'measure') {
    const i = [...state.sample(1).keys()][0],
      p = state.prob(i);
    const seen = [...state.list, { t: 'm', k: i, c: -1, a: -1 }];
    back?.setCircuit(seen, NQ);
    const end = () => {
      const s = new State(NQ);
      s.list = seen;
      s.re[0] = 0;
      s.re[i] = 1;
      show(s, true);
      collapse = null;
    };
    $('#log').textContent =
      `Measured ${bits(i, NQ)}. That outcome had a ${(p * 100).toPrecision(2)}% chance; the other amplitudes are now zero.`;
    if (still.matches) end();
    else collapse = { t: performance.now(), goal: place(i), end };
    return;
  }
  const t = performance.now(),
    s = OPS[op][1](),
    ms = performance.now() - t;
  show(s, instant);
  back?.setCircuit(s.list, NQ);
  $('#log').textContent =
    `${OPS[op][0]}. ${s.gates} gates on ${N.toLocaleString('en')} amplitudes in ${ms.toFixed(0)} ms, on your CPU.`;
}

/* ---------- scroll, pointer, camera ---------- */
let W = 0,
  H = 0,
  box = {},
  mouse = { x: 9, y: 9, on: 0, want: 0 },
  spin = { yaw: 0, pitch: 0, vy: 0, vp: 0, drag: null },
  smooth = scrollY,
  last = 0;
function measure() {
  W = innerWidth;
  H = innerHeight;
  const d = Math.min(devicePixelRatio || 1, 2, Math.sqrt(2.3e6 / (W * H)));
  /* about 1920x1200 at most, for integrated graphics */ cv.width = Math.round(W * d);
  cv.height = Math.round(H * d);
  gl?.viewport(0, 0, cv.width, cv.height);
  for (const id of ['hero', 'doubling', 'pairs', 'open', 'bench']) {
    const e = document.getElementById(id),
      r = e.getBoundingClientRect();
    box[id] = { top: r.top + scrollY, h: r.height };
  }
  dirty = true;
}
const prog = (id, y) => clamp((y - box[id].top) / (box[id].h - H));
addEventListener('pointermove', (e) => {
  if (e.pointerType === 'touch' && !spin.drag) return;
  mouse.x = (e.clientX / W) * 2 - 1;
  mouse.y = 1 - (e.clientY / H) * 2;
  mouse.want = 1;
  if (Math.hypot(e.clientX - mouse.rx, e.clientY - mouse.ry) > 110 || mouse.rx === undefined) {
    mouse.rx = e.clientX;
    mouse.ry = e.clientY;
    ripple((mouse.x * W) / H, mouse.y, false);
  }
  if (spin.drag) {
    spin.vy = (e.clientX - spin.drag.x) * 0.006;
    spin.vp = (e.clientY - spin.drag.y) * 0.004;
    spin.yaw += spin.vy;
    spin.pitch = clamp(spin.pitch + spin.vp, -0.7, 0.7);
    spin.drag = { x: e.clientX, y: e.clientY };
  }
});
addEventListener('pointerdown', (e) => {
  if (!e.target.closest('a,button,input,label'))
    ripple((((e.clientX / W) * 2 - 1) * W) / H, 1 - (e.clientY / H) * 2, false);
  if (e.pointerType !== 'touch' && scrollY < H * 0.6 && !e.target.closest('a,button,input,label')) {
    spin.drag = { x: e.clientX, y: e.clientY };
    document.body.style.userSelect = 'none';
  }
});
addEventListener('pointerup', () => {
  spin.drag = null;
  document.body.style.userSelect = '';
});
document.documentElement.addEventListener('pointerleave', () => {
  mouse.want = 0;
});

let kq = 5,
  shownQ = -1,
  lightY = -1,
  lastWdth = '';
/* the backdrop dims behind these so the words stay readable */
const quiet = ['.hero-copy', '.legend', '.count', '#doubling .note', '#pairs .note', 'nav', '.brand'].map($),
  quietLight = ['#form', '.result', '.speed h2', '.speed > p', '#chart', 'footer', 'nav', '.brand'].map($);
function readMask(els) {
  maskA.fill(0);
  els.forEach((e, i) => {
    const r = e.getBoundingClientRect();
    if (r.bottom < -80 || r.top > H + 80 || !r.width) return;
    maskA[i] = 1;
    mask.set([(((r.left + r.right) / W - 1) * W) / H, 1 - (r.top + r.bottom) / H, r.width / H, r.height / H], i * 4);
  });
}
/* same lattice and camera as the point shader, so each wave starts exactly at its amplitude */
function project(i, n, yaw, pitch, dist, foc, sx, sy) {
  const p = [0, 0, 0],
    e = [0, 0, 0];
  for (let j = 0; j < NQ; j++) {
    const ax = j < 6 ? 0 : j < 12 ? 1 : 2,
      w = (1 << (j - ax * 6)) * (ax === 2 ? 2 : 1) * ss(0, 1, n - j);
    if ((i >> j) & 1) p[ax] += w;
    e[ax] += w;
  }
  const [x, y, z] = p.map((v, a) => (v - e[a] / 2) / 63),
    cy = Math.cos(yaw),
    sn = Math.sin(yaw),
    cp = Math.cos(pitch),
    sp = Math.sin(pitch),
    rx = cy * x + sn * z,
    rz = -sn * x + cy * z,
    zz = Math.max(dist - (sp * y + cp * rz), 0.5);
  return [(rx * foc) / zz + (sx * W) / H, ((cp * y - sp * rz) * foc) / zz + sy];
}
const PAIR = (12 << 12) | (24 << 6) | 24;
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min((now - last) / 1000, 0.05);
  last = now;
  if (document.hidden) return;
  if (gl && prog('open', scrollY) >= 0.75) smooth = scrollY; // the pale half is see-through, so the canvas behind it must never lag
  smooth = still.matches ? scrollY : smooth + (scrollY - smooth) * (1 - Math.exp(-dt * 11));
  const y = smooth,
    wide = W > 820;
  const h = clamp(y / box.hero.h),
    d = prog('doubling', y),
    q = clamp((y - box.pairs.top + H) / H),
    o = prog('open', y);
  // chapter copy
  const nq = clamp((d - 0.03) / 0.7, 0, 1) * 17,
    over = clamp((d - 0.8) / 0.16) * 11,
    shown = Math.min(28, Math.floor(nq + 1e-6) + Math.round(over));
  if (shown !== shownQ) {
    shownQ = shown;
    const c = 2 ** shown;
    $('#dn').textContent = `${shown} qubit${shown === 1 ? '' : 's'}`;
    $('#dcount').textContent = c.toLocaleString('en');
    $('#dbytes').textContent = `${bytes(8 * c)} at single precision`;
    $('#dnote').textContent =
      shown === 0
        ? 'One amplitude. Keep scrolling to add qubits.'
        : shown <= 17
          ? 'Each new wire is a qubit. The new half slides out of the old one, and memory doubles with it.'
          : 'The field stops at 17 so any laptop can draw it. The wires and the simulator go on to 28, if your GPU has the memory.';
  }
  const wd = `"wdth" ${mix(150, W > 820 ? 100 : 62, shown / 28).toFixed(1)}`;
  if (wd !== lastWdth) $('#dcount').style.fontVariationSettings = lastWdth = wd;
  // light plate opens from a slit
  const op = ss(0, 0.72, o),
    pl = $('.plate');
  pl.style.clipPath = `inset(${mix(18, 0, ss(0.35, 1, op))}% ${mix(49.6, 0, op)}%)`;
  pl.style.visibility = y > box.open.top - H * 0.55 ? 'visible' : 'hidden';
  pl.style.setProperty('--w', mix(50, 135, op).toFixed(1));
  if (y < box.open.top) pl.style.opacity = ss(box.open.top - H * 0.5, box.open.top, y);
  else pl.style.opacity = 1;
  $('.bar').classList.toggle('dark', o > 0.7);
  if (!gl) return;
  const dpr = cv.height / H,
    base = {
      aspect: W / H,
      half: cv.height / 2,
      dpr,
      src,
      mask,
      maskA,
      rip: ripU,
      ripW,
      phases,
      head: 99,
      wires: 17,
      k: 0,
      kOn: 0,
    };
  pl.style.background = o >= 0.75 ? 'none' : '';
  if (o >= 0.75) {
    // pale half: same waves, still and quiet; redrawn only when the page moves
    if (y === lightY && !dirty) return;
    lightY = y;
    dirty = false;
    readMask(quietLight);
    ripU.fill(0);
    aim.forEach((a, j) =>
      src.set([...project(a.i, 17, 0.72, 0.46, 2.3, 2.05, wide ? 0.62 : 0.5, wide ? -0.35 : -0.5), a.ph, 0.5], j * 4),
    );
    snap = true;
    back.back({ ...base, time: 0, light: ss(0.75, 1, o), floor: 0 });
    return;
  }
  lightY = -1;

  // the scroll chapters need a state with every amplitude present; the swap happens while the field is faded out
  if (y > box.doubling.top - H * 0.12 && (opNow === 'measure' || opNow === 'ghz')) apply('qft', true);

  // camera
  const inD = y > box.doubling.top - H * 0.12,
    n = inD ? Math.max(nq, 0.0001) : 17,
    ext = Math.max(
      0.05,
      ...[0, 6, 12].map((b, i) => ((2 ** clamp(n - b, 0, i === 2 ? 5 : 6) - 1) / 63) * (i === 2 ? 2 : 1)),
    );
  if (!spin.drag && !still.matches) {
    spin.yaw += spin.vy;
    spin.vy *= 0.95;
    spin.pitch *= 0.985;
  }
  mouse.on += (mouse.want - mouse.on) * 0.1;
  const drift = still.matches ? 0 : now * 0.00005;
  let yaw = 0.72 + drift + spin.yaw,
    pitch = 0.46 + spin.pitch,
    far = wide ? 2.3 : 2.95,
    dist = far,
    sx = wide ? 0.44 : 0,
    sy = wide ? 0.02 : 0.44,
    fade = 1,
    foc = wide ? 2.05 : 1.55,
    px = (H / 900) * (cv.height / H) * 4.3;
  if (!inD) {
    const fly = h * h;
    dist = mix(far, 0.12, fly);
    sx *= 1 - ss(0.1, 0.8, h);
    sy *= 1 - h;
    pitch *= 1 - h * 0.8;
    fade = 1 - ss(0.72, 0.87, h);
  } else {
    const near = mix(0.55, wide ? 3 : 3.3, clamp(ext));
    dist = mix(near, wide ? 2.9 : 3.3, ss(0, 1, q));
    yaw = mix(0.5 + d * 1.5 + drift * 0.4, Math.PI * 0.75, ss(0, 1, q));
    pitch = mix(0.42, 0.6155, ss(0, 1, q));
    sx = mix(wide ? 0.4 : 0, wide ? 0.36 : 0, q);
    sy = mix(wide ? -0.2 : -0.02, wide ? 0 : 0.47, q);
    fade = ss(0, 0.02, d + 0.004);
    const iso = 1 + 2.2 * ss(0.2, 1, q);
    dist *= iso;
    foc *= iso;
    px *= mix(1, 1.05, q);
  }
  let swap = 0;
  if (q > 0.55) {
    const s = still.matches ? 0.2 : ((now / 1000) % 5) / 5;
    swap = still.matches ? 0.2 : ss(0.08, 0.42, s) - ss(0.58, 0.92, s);
    swap *= ss(0.55, 0.9, q);
  }
  const T = clamp((now - T0) / 1300);
  let col = 0,
    goal = [0, 0, 0];
  if (collapse) {
    col = clamp((now - collapse.t) / 1700);
    goal = collapse.goal;
    if (col >= 1) {
      collapse.end();
      col = 0;
    }
  }
  // backdrop
  readMask(quiet);
  mid = [(sx * W) / H, sy];
  const inP = q > 0.35,
    ease = snap || still.matches ? 1 : 1 - Math.exp(-dt * 3.2),
    quick = still.matches ? 1 : 1 - Math.exp(-dt * 9);
  snap = false;
  aim.forEach((a, j) => {
    const i = inP ? (j & 1 ? PAIR ^ (1 << kq) : PAIR) : a.i,
      [px2, py2] = project(i, n, yaw, pitch, dist, foc, sx, sy),
      ph = inP ? Math.atan2(state.im[i], state.re[i]) : a.ph,
      s = j * 4;
    let dp = (ph - src[s + 2]) % (2 * Math.PI);
    if (dp > Math.PI) dp -= 2 * Math.PI;
    if (dp < -Math.PI) dp += 2 * Math.PI;
    src[s] += (px2 - src[s]) * ease;
    src[s + 1] += (py2 - src[s + 1]) * ease;
    src[s + 2] += dp * ease;
    src[s + 3] = 0.5;
  });
  wires += ((inD && !inP ? nq + over : 17) - wires) * quick;
  ripU.fill(0);
  for (let j = rip.length - 1; j >= 0; j--) if (now - rip[j].t > (rip[j].big ? 2400 : 1500)) rip.splice(j, 1);
  rip.forEach((r, j) => {
    const a = Math.max(0, now - r.t) / 1000;
    ripU.set(
      [
        r.x,
        r.y,
        a * (r.big ? 1.5 : 0.5),
        r.big ? Math.exp(-a * 1.1) * ss(0, 0.1, a) : 0.5 * Math.exp(-a * 2.6) * ss(0, 0.12, a),
      ],
      j * 4,
    );
    ripW[j] = r.big ? 0.2 : 0.085;
  });
  const scene = {
    ...base,
    time: still.matches ? 0 : now * 0.0006,
    light: 0,
    floor: 0.1,
    wave: 1,
    sx,
    sy,
    yaw,
    pitch: pitch * 0.6,
    bkDist: 2.6 - 1.3 * ss(0, 1, h) * (inD ? 0 : 1),
    scroll: (y / H) * 0.5,
    wires,
    k: kq,
    kOn: ss(0.35, 0.7, q),
    gates: 1 - ss(0.15, 0.6, h),
    head: still.matches ? 99 : -W / H + (((now - headT) / 1000) * ((W / H) * 2)) / 1.35,
  };
  gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
  back.back(scene);
  gl.useProgram(field.p);
  gl.bindVertexArray(fieldVao);
  gl.uniform1f(U.uT, T);
  gl.uniform1f(U.uN, n);
  gl.uniform1f(U.uAspect, W / H);
  gl.uniform1f(U.uPx, px);
  gl.uniform1f(U.uFade, fade);
  gl.uniform1f(U.uSwap, swap);
  gl.uniform1i(U.uK, kq);
  gl.uniform1f(U.uCol, col);
  gl.uniform4f(U.uCam, yaw, pitch, dist, foc);
  gl.uniform2f(U.uShift, sx, sy);
  gl.uniform3f(U.uGoal, ...goal);
  gl.uniform3f(U.uMouse, mouse.x, mouse.y, still.matches ? 0 : mouse.on * (1 - 0.6 * q));
  gl.drawArrays(gl.POINTS, 0, N);
  back.front(scene);
}

/* ---------- controls ---------- */
document.querySelectorAll('[data-op]').forEach((b) => b.addEventListener('click', () => apply(b.dataset.op)));
const setK = () => {
  kq = +$('#k').value;
  $('#kval').textContent = kq;
  $('#kstride').textContent = (2 ** kq).toLocaleString('en');
  $('#kbytes').textContent = bytes(8 * 2 ** kq);
};
$('#k').addEventListener('input', setK);
setK();
const sizes = () => {
  const n = +$('#n').value,
    s = 2 ** +$('#shots').value;
  $('#nval').textContent = n;
  $('#sval').textContent = s.toLocaleString('en');
  $('#size').textContent = `${(2 ** n).toLocaleString('en')} amplitudes, ${bytes(8 * 2 ** n)}`;
};
$('#n').addEventListener('input', sizes);
$('#shots').addEventListener('input', sizes);
sizes();
function run() {
  const c = new FormData($('#form')).get('c'),
    n = +$('#n').value,
    shots = 2 ** +$('#shots').value,
    t = performance.now(),
    s = new State(n);
  if (c === 'ghz') s.ghz();
  else if (c === 'qft') s.set(1).qft();
  else s.random(6);
  const ms = performance.now() - t,
    top = [...s.sample(shots)].sort((a, b) => b[1] - a[1]),
    list = top.slice(0, 10),
    max = list[0][1];
  $('#rmeta').textContent =
    `${s.gates} gates, ${ms < 1 ? ms.toFixed(2) : ms.toFixed(0)} ms, ${shots.toLocaleString('en')} shots`;
  $('#bars').replaceChildren(
    ...list.map(([i, k], j) => {
      const li = document.createElement('li'),
        b = document.createElement('span'),
        bar = document.createElement('i'),
        em = document.createElement('em');
      b.textContent = bits(i, n);
      em.textContent = k.toLocaleString('en');
      bar.style.cssText = `width:${(k / max) * 100}%;background:${phaseColour(s.re[i], s.im[i])};animation-delay:${j * 35}ms`;
      li.append(b, bar, em);
      return li;
    }),
  );
  $('#rnote').textContent =
    `${top.length > 10 ? `10 of ${top.length.toLocaleString('en')} outcomes seen. ` : ''}Bar colour is the amplitude's phase, using the same wheel as the field.`;
}
$('#form').addEventListener('submit', (e) => {
  e.preventDefault();
  run();
  dirty = true;
});
run();

/* ---------- speed chart: CUDA medians, backend "qsim" (unfused) ---------- */
{
  const Q = [16, 20, 24, 26, 28];
  const SERIES = [
    { family: 'layered', name: 'Random layers', width: 5, dash: '', dot: 7, labelDy: -6 },
    { family: 'qft', name: 'Fourier transform', width: 3, dash: '', dot: 5, labelDy: 0 },
    { family: 'qaoa', name: 'QAOA', width: 3, dash: '3 7', dot: 0, labelDy: 18 },
  ];
  const ink = '#06161c',
    quiet = '#3a5058',
    rule = '#a9bcb6';
  const chart = $('#chart'),
    phone = innerWidth <= 820,
    right = phone ? 408 : 770;
  if (phone) chart.setAttribute('viewBox', '0 0 420 460');
  const X = (q) => 70 + ((q - 16) / 12) * (right - 70),
    Y = (ms) => 420 - (Math.log10(ms) / 4) * 400;
  const add = (tag, attrs, text) => {
    const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== '') el.setAttribute(k, v);
    if (text) el.textContent = text;
    chart.append(el);
  };
  for (const [ms, label] of [
    [1, '1 ms'],
    [10, '10 ms'],
    [100, '100 ms'],
    [1000, '1 s'],
    [10000, '10 s'],
  ]) {
    add('line', { x1: 70, x2: right, y1: Y(ms), y2: Y(ms), stroke: rule });
    add('text', { x: 58, y: Y(ms) + 4, 'text-anchor': 'end', fill: quiet }, label);
  }
  for (const q of Q)
    add(
      'text',
      { x: X(q), y: 448, 'text-anchor': 'middle', fill: quiet },
      `${q}${q === 16 ? (phone ? ' qb' : ' qubits') : ''}`,
    );
  SERIES.forEach((s, i) => {
    const ms = Q.map(
      (q) => M4_RUNS.find((r) => r.backend === 'qsim' && r.family === s.family && r.qubits === q).median_ms,
    );
    const line = { stroke: ink, 'stroke-width': s.width, 'stroke-dasharray': s.dash, 'stroke-linecap': 'round' };
    const last = `${(ms.at(-1) / 1000).toFixed(1)} s`;
    add('polyline', { fill: 'none', ...line, points: ms.map((v, j) => `${X(Q[j])},${Y(v)}`).join(' ') });
    if (s.dot) ms.forEach((v, j) => add('circle', { cx: X(Q[j]), cy: Y(v), r: s.dot, fill: ink }));
    if (phone) {
      add('line', { x1: 214, x2: 238, y1: 338 + i * 24, y2: 338 + i * 24, ...line });
      add('text', { x: 248, y: 342 + i * 24, fill: ink }, `${s.name.replace(' transform', '')} ${last}`);
    } else add('text', { x: 790, y: Y(ms.at(-1)) + 4 + s.labelDy, fill: ink, 'font-weight': 600 }, `${s.name} ${last}`);
  });
}

if (gl) glInit();
else $('#log').textContent = 'This browser has no WebGL2, so the field is off. The circuit runner below still works.';
apply('qft', true);
addEventListener('resize', measure);
measure();
document.fonts?.ready.then(measure);
requestAnimationFrame(frame);
