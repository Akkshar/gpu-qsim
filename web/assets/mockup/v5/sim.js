// Tiny CPU state-vector engine for this prototype only. The page built from it uses web/src/engine/api.js.
export class State {
  constructor(n) {
    this.n = n;
    this.N = 1 << n;
    this.re = new Float32Array(this.N);
    this.im = new Float32Array(this.N);
    this.re[0] = 1;
    this.list = [];
  }
  get gates() {
    return this.list.length;
  }
  note(t, k, c = -1, a = -1) {
    this.list.push({ t, k, c, a });
  } // a = phase angle / 2π
  u(k, a, b, c, d, ctrl = -1) {
    // 2x2 complex matrix [a b; c d], each [re, im]
    const { re, im, N } = this,
      s = 1 << k,
      cm = ctrl < 0 ? 0 : 1 << ctrl;
    for (let base = 0; base < N; base += 2 * s)
      for (let i = base; i < base + s; i++) {
        if (cm && !(i & cm)) continue;
        const j = i + s,
          xr = re[i],
          xi = im[i],
          yr = re[j],
          yi = im[j];
        re[i] = a[0] * xr - a[1] * xi + b[0] * yr - b[1] * yi;
        im[i] = a[0] * xi + a[1] * xr + b[0] * yi + b[1] * yr;
        re[j] = c[0] * xr - c[1] * xi + d[0] * yr - d[1] * yi;
        im[j] = c[0] * xi + c[1] * xr + d[0] * yi + d[1] * yr;
      }
  }
  h(k) {
    this.note('h', k);
    const r = Math.SQRT1_2;
    this.u(k, [r, 0], [r, 0], [r, 0], [-r, 0]);
  }
  x(k, c = -1) {
    this.note('x', k, c);
    this.u(k, [0, 0], [1, 0], [1, 0], [0, 0], c);
  }
  cp(c, t, th) {
    const m = (1 << c) | (1 << t),
      cr = Math.cos(th),
      ci = Math.sin(th),
      { re, im, N } = this;
    this.note('p', t, c, th / (2 * Math.PI));
    for (let i = 0; i < N; i++)
      if ((i & m) === m) {
        const r = re[i];
        re[i] = r * cr - im[i] * ci;
        im[i] = r * ci + im[i] * cr;
      }
  }
  swap(p, q) {
    const a = 1 << p,
      b = 1 << q,
      { re, im, N } = this;
    this.note('s', p, q);
    for (let i = 0; i < N; i++)
      if (i & a && !(i & b)) {
        const j = i ^ a ^ b;
        let t = re[i];
        re[i] = re[j];
        re[j] = t;
        t = im[i];
        im[i] = im[j];
        im[j] = t;
      }
  }
  qft() {
    const n = this.n;
    for (let k = n - 1; k >= 0; k--) {
      this.h(k);
      for (let j = k - 1; j >= 0; j--) this.cp(j, k, Math.PI / (1 << (k - j)));
    }
    for (let i = 0; i < n >> 1; i++) this.swap(i, n - 1 - i);
    return this;
  }
  ghz() {
    this.h(0);
    for (let k = 1; k < this.n; k++) this.x(k, k - 1);
    return this;
  }
  all() {
    for (let k = 0; k < this.n; k++) this.h(k);
    return this;
  }
  set(v) {
    for (let k = 0; k < this.n; k++) if ((v >> k) & 1) this.x(k);
    return this;
  }
  random(layers) {
    for (let l = 0; l < layers; l++) {
      for (let k = 0; k < this.n; k++) {
        const t = Math.random() * Math.PI,
          p = Math.random() * 6.283,
          q = Math.random() * 6.283,
          c = Math.cos(t / 2),
          s = Math.sin(t / 2);
        this.note('r', k);
        this.u(
          k,
          [c, 0],
          [-s * Math.cos(q), -s * Math.sin(q)],
          [s * Math.cos(p), s * Math.sin(p)],
          [c * Math.cos(p + q), c * Math.sin(p + q)],
        );
      }
      for (let k = l & 1; k + 1 < this.n; k += 2) this.cp(k, k + 1, Math.PI);
    }
    return this;
  }
  prob(i) {
    return this.re[i] ** 2 + this.im[i] ** 2;
  }
  sample(shots) {
    const cdf = new Float64Array(this.N);
    let c = 0;
    for (let i = 0; i < this.N; i++) cdf[i] = c += this.prob(i);
    const out = new Map();
    for (let s = 0; s < shots; s++) {
      const r = Math.random() * c;
      let lo = 0,
        hi = this.N - 1;
      while (lo < hi) {
        const m = (lo + hi) >> 1;
        if (cdf[m] < r) lo = m + 1;
        else hi = m;
      }
      out.set(lo, (out.get(lo) || 0) + 1);
    }
    return out;
  }
}
const PAL = [
  [255, 181, 46],
  [255, 79, 100],
  [76, 125, 255],
  [31, 214, 164],
];
export function phaseColour(re, im) {
  let t = (Math.atan2(im, re) / (2 * Math.PI)) * 4;
  if (t < 0) t += 4;
  const i = Math.floor(t) % 4,
    f = t - Math.floor(t),
    a = PAL[i],
    b = PAL[(i + 1) % 4];
  return `rgb(${a.map((v, j) => Math.round(v + (b[j] - v) * f)).join(' ')})`;
}
