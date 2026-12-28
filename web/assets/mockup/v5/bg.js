// Backdrop: phase contours of waves that start at amplitudes of the state, one wire per qubit with the
// circuit that made the state, and a few out-of-focus points for depth. Positions are in half-heights.
export const NS = 6,
  NR = 7,
  NM = 8,
  NB = 30;
const COMMON = `#version 300 es
precision highp float; precision highp int;
const float TAU=6.2831853;
uniform float uAspect,uTime,uHalf,uDpr,uWires,uTot,uHead,uFloor; uniform vec4 uS[${NS}],uR[${NR}],uM[${NM}]; uniform float uRw[${NR}],uMa[${NM}];
vec3 pal(float t){vec3 c[4]=vec3[4](vec3(1.,.71,.18),vec3(1.,.31,.39),vec3(.30,.49,1.),vec3(.12,.84,.64));t=fract(t)*4.;int i=int(t);vec3 a=c[i%4],b=c[(i+1)%4];return sqrt(mix(a*a,b*b,smoothstep(0.,1.,fract(t))));}
vec2 warp(vec2 p,out float g){g=0.;vec2 o=p;for(int i=0;i<${NR};i++){if(uR[i].w<=.002)continue;vec2 d=p-uR[i].xy;float r=length(d)+1e-3,x=(r-uR[i].z)/uRw[i],e=exp(-x*x)*uR[i].w;o-=d/r*e*uRw[i]*.42;g+=e;}return o;}
vec2 psi(vec2 p,out vec2 gt){vec2 f=vec2(0),dx=vec2(0),dy=vec2(0);for(int i=0;i<${NS};i++){vec2 d=p-uS[i].xy;float r=sqrt(dot(d,d)+.004),th=17.5*r+uS[i].z-uTime;vec2 e=uS[i].w/sqrt(r+.2)*vec2(cos(th),sin(th)),q=vec2(-e.y,e.x)*17.5/r;f+=e;dx+=q*d.x;dy+=q*d.y;}
  float m=dot(f,f)+1e-5;gt=vec2(f.x*dx.y-f.y*dx.x,f.x*dy.y-f.y*dy.x)/m;return f;}
float keep(vec2 p){float k=1.;for(int i=0;i<${NM};i++){if(uMa[i]<=0.)continue;float d=length(max(abs(p-uM[i].xy)-uM[i].zw,0.));k*=mix(1.,mix(uFloor,1.,smoothstep(0.,.3,d)),uMa[i]);}return k;}
float lift(vec2 f){return f.x/(1.+length(f))*.018;}
float wireY(float j){return 1.-2.*(j+1.)/(uTot+1.);}
`;
const BG_V =
  COMMON +
  `out vec2 vP; void main(){vec2 c=vec2(gl_VertexID==1?3.:-1.,gl_VertexID==2?3.:-1.);vP=vec2(c.x*uAspect,c.y);gl_Position=vec4(c,1.,1.);}`;
// the waves are smooth, so they are worked out on a quarter-size grid and only the thin lines are drawn at full size
const LOW_F =
  COMMON +
  `in vec2 vP; layout(location=0) out vec4 a; layout(location=1) out vec4 b; void main(){float g;vec2 w=warp(vP,g),gt,f=psi(w,gt);a=vec4(f,clamp(gt,-400.,400.));b=vec4(w.y-vP.y,g,keep(vP),1.);}`;
const bgF = (low) =>
  COMMON +
  (low ? 'uniform sampler2D uA,uB;\n' : '') +
  `in vec2 vP; out vec4 o; uniform vec2 uMid; uniform float uK,uKon,uWave,uLight;
void main(){
  ${low ? 'vec2 uv=vec2(vP.x/uAspect,vP.y)*.5+.5; vec4 A=texture(uA,uv),B=texture(uB,uv); float g=B.y,k=B.z,wy=vP.y+B.x; vec2 f=A.xy,gt=A.zw;' : 'float g; vec2 w=warp(vP,g),gt,f=psi(w,gt); float k=keep(vP),wy=w.y;'} float lv=length(gt)*4./TAU+1e-3,th=atan(f.y,f.x)/TAU*4.;
  float px=abs(fract(th+.5)-.5)/lv*uHalf, gap=uHalf/lv/uDpr;
  float line=(1.-smoothstep(.6*uDpr,.6*uDpr+1.,px))*smoothstep(6.,18.,gap);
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
// one quad per gate part. kind: 0 link, 1 control dot, 2 H, 3 X, 4 swap, 5 rotation, 6 measured 0, 7 measured 1
const GT_V =
  COMMON +
  `layout(location=0) in vec4 a; layout(location=1) in float ph; uniform float uSize; out vec2 q; flat out float kind,phase,lit; out vec2 vP;
void main(){
  vec2 c=vec2(float(gl_VertexID&1),float(gl_VertexID>>1))*2.-1.; float x=mix(-uAspect,uAspect,.02+a.x*.96),g; vec2 gt;
  vec2 p0=vec2(x,wireY(a.y)),p1=vec2(x,wireY(a.z)); p0.y+=lift(psi(p0,gt)); p1.y+=lift(psi(p1,gt)); p0+=p0-warp(p0,g); p1+=p1-warp(p1,g);
  float px=uDpr/uHalf; vec2 mid=(p0+p1)*.5, h=a.w<.5?vec2(1.6*px,abs(p0.y-p1.y)*.5):vec2((uSize+1.5)*px); if(a.w>.5)mid=p0;
  q=c*h/px; vP=mid+c*h; kind=a.w; phase=ph; float since=uHead-x; lit=since<0.?-1.:exp(-since*1.5); gl_Position=vec4(vP.x/uAspect,vP.y,0.,1.);
}`;
const GT_F =
  COMMON +
  `in vec2 q,vP; flat in float kind,phase,lit; uniform float uSize,uGate; out vec4 o;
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
const BK_V =
  COMMON +
  `uniform vec3 uCam; uniform vec2 uMidN; uniform float uPh[${NB}],uSide,uScroll; out vec3 vC; out vec2 vP0; out float vR,vA;
float h1(float n){return fract(sin(n*127.1)*43758.5453);}
void main(){
  float i=float(gl_VertexID),u=h1(i+1.)*2.-1.,t=h1(i+20.)*TAU,r=.8+1.25*h1(i+40.),s=sqrt(1.-u*u); vec3 q=vec3(s*cos(t),u*.8,s*sin(t))*r; q.y+=.06*sin(uTime*.35+i);
  float cy=cos(uCam.x),sy=sin(uCam.x),cp=cos(uCam.y),sp=sin(uCam.y); q=vec3(cy*q.x+sy*q.z,q.y,-sy*q.x+cy*q.z); q=vec3(q.x,cp*q.y-sp*q.z,sp*q.y+cp*q.z);
  float z=uCam.z-q.z; vec2 p=q.xy*2.05/z+vec2(uMidN.x*uAspect,uMidN.y); p.y=mod(p.y+uScroll*(.35+.9/z)+1.4,2.8)-1.4;
  float side=q.z>0.?1.:0.; bool show=abs(side-uSide)<.5&&z>.35; vR=(.035+.085*h1(i+60.))*2./z; vP0=p; vC=pal(uPh[gl_VertexID]); vA=(side>.5?.13:.2)*smoothstep(.35,.8,z);
  gl_PointSize=show?min(vR*2.*uHalf,900.):0.; gl_Position=show?vec4(p.x/uAspect,p.y,0.,1.):vec4(2.,2.,2.,1.);
}`;
const BK_F =
  COMMON +
  `in vec3 vC; in vec2 vP0; in float vR,vA; uniform float uWave; out vec4 o;
void main(){vec2 c=gl_PointCoord*2.-1.;float r=length(c),a=(1.-smoothstep(.72,1.,r))*(.7+.45*smoothstep(.3,.8,r));if(a<=0.)discard;o=vec4(vC,a*vA*uWave*keep(vP0+vec2(c.x,-c.y)*vR));}`;

export function program(gl, vs, fs) {
  const sh = (t, s) => {
    const o = gl.createShader(t);
    gl.shaderSource(o, s);
    gl.compileShader(o);
    if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(o));
    return o;
  };
  const p = gl.createProgram();
  gl.attachShader(p, sh(gl.VERTEX_SHADER, vs));
  gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
  const at = {};
  return { p, u: (n) => (n in at ? at[n] : (at[n] = gl.getUniformLocation(p, n))) };
}

/* Turn the gate list into columns, the way a circuit diagram is drawn: each gate goes as far left as its qubits allow. */
export function layoutCircuit(list, n) {
  const depth = new Array(n).fill(0),
    parts = [];
  let cols = 0;
  for (const g of list) {
    const qs = g.t === 'm' ? depth.map((_, i) => i) : g.c < 0 ? [g.k] : [g.k, g.c],
      col = Math.max(...qs.map((q) => depth[q]));
    qs.forEach((q) => {
      depth[q] = col + 1;
    });
    cols = Math.max(cols, col + 1);
    if (g.t === 'm') qs.forEach((q) => parts.push([col, q, q, (g.k >> q) & 1 ? 7 : 6, -1]));
    else {
      if (g.c >= 0) parts.push([col, g.k, g.c, 0, g.a]);
      if (g.t === 'p') parts.push([col, g.k, g.k, 1, g.a], [col, g.c, g.c, 1, g.a]);
      else if (g.t === 's') parts.push([col, g.k, g.k, 4, -1], [col, g.c, g.c, 4, -1]);
      else {
        parts.push([col, g.k, g.k, { h: 2, x: 3, r: 5 }[g.t], -1]);
        if (g.c >= 0) parts.push([col, g.c, g.c, 1, -1]);
      }
    }
  }
  parts.sort((a, b) => a[3] - b[3]);
  const data = new Float32Array(parts.length * 5);
  parts.forEach((p, i) => data.set([(p[0] + 0.5) / cols, p[1], p[2], p[3], p[4]], i * 5));
  return { data, count: parts.length, cols };
}

export function createBackdrop(gl) {
  const low = !!gl.getExtension('EXT_color_buffer_float'),
    lowP = low && program(gl, BG_V, LOW_F),
    bg = program(gl, BG_V, bgF(low)),
    gt = program(gl, GT_V, GT_F),
    bk = program(gl, BK_V, BK_F),
    empty = gl.createVertexArray(),
    vao = gl.createVertexArray(),
    buf = gl.createBuffer();
  let circuit = { count: 0, cols: 1 };
  gl.bindVertexArray(vao);
  gl.bindBuffer(gl.ARRAY_BUFFER, buf);
  gl.enableVertexAttribArray(0);
  gl.vertexAttribPointer(0, 4, gl.FLOAT, false, 20, 0);
  gl.vertexAttribDivisor(0, 1);
  gl.enableVertexAttribArray(1);
  gl.vertexAttribPointer(1, 1, gl.FLOAT, false, 20, 16);
  gl.vertexAttribDivisor(1, 1);
  gl.bindVertexArray(null);
  const fbo = low && gl.createFramebuffer(),
    tex = low ? [gl.createTexture(), gl.createTexture()] : [];
  let lw = 0,
    lh = 0;
  const wavesPass = (s) => {
    // fills tex[0] = wave and its slope, tex[1] = ripple shift, ripple glow, text dimming
    const w = Math.ceil(gl.canvas.width / 4),
      h = Math.ceil(gl.canvas.height / 4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, fbo);
    if (w !== lw || h !== lh) {
      lw = w;
      lh = h;
      tex.forEach((t, i) => {
        gl.bindTexture(gl.TEXTURE_2D, t);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA16F, w, h, 0, gl.RGBA, gl.HALF_FLOAT, null);
        for (const [k, v] of [
          [gl.TEXTURE_MIN_FILTER, gl.LINEAR],
          [gl.TEXTURE_MAG_FILTER, gl.LINEAR],
          [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE],
          [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
        ])
          gl.texParameteri(gl.TEXTURE_2D, k, v);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0 + i, gl.TEXTURE_2D, t, 0);
      });
      gl.drawBuffers([gl.COLOR_ATTACHMENT0, gl.COLOR_ATTACHMENT1]);
    }
    gl.viewport(0, 0, w, h);
    shared(lowP, s);
    gl.bindVertexArray(empty);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    gl.viewport(0, 0, gl.canvas.width, gl.canvas.height);
  };
  const shared = (g, s) => {
    gl.useProgram(g.p);
    const f = (n, v) => gl.uniform1f(g.u(n), v);
    f('uAspect', s.aspect);
    f('uTime', s.time);
    f('uHalf', s.half);
    f('uDpr', s.dpr);
    f('uWires', s.wires);
    f('uTot', Math.max(17, s.wires));
    f('uHead', s.head);
    f('uFloor', s.floor);
    gl.uniform4fv(g.u('uS'), s.src);
    gl.uniform4fv(g.u('uR'), s.rip);
    gl.uniform1fv(g.u('uRw'), s.ripW);
    gl.uniform4fv(g.u('uM'), s.mask);
    gl.uniform1fv(g.u('uMa'), s.maskA);
    return f;
  };
  const bokeh = (s, side) => {
    const f = shared(bk, s);
    gl.uniform3f(bk.u('uCam'), s.yaw, s.pitch, s.bkDist);
    gl.uniform2f(bk.u('uMidN'), s.sx, s.sy);
    gl.uniform1fv(bk.u('uPh'), s.phases);
    f('uSide', side);
    f('uScroll', s.scroll);
    f('uWave', s.wave);
    gl.bindVertexArray(empty);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE);
    gl.drawArrays(gl.POINTS, 0, NB);
  };
  const flat = (fn) => {
    gl.disable(gl.DEPTH_TEST);
    gl.disable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    gl.depthMask(false);
    fn();
    gl.disable(gl.BLEND);
    gl.depthMask(true);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.SAMPLE_ALPHA_TO_COVERAGE);
    gl.bindVertexArray(null);
  };
  return {
    setCircuit(list, n) {
      circuit = layoutCircuit(list, n);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.bufferData(gl.ARRAY_BUFFER, circuit.data, gl.STATIC_DRAW);
    },
    back(s) {
      flat(() => {
        if (low) wavesPass(s);
        const f = shared(bg, s);
        if (low)
          tex.forEach((t, i) => {
            gl.activeTexture(gl.TEXTURE0 + i);
            gl.bindTexture(gl.TEXTURE_2D, t);
            gl.uniform1i(bg.u(i ? 'uB' : 'uA'), i);
          });
        gl.uniform2f(bg.u('uMid'), s.sx * s.aspect, s.sy);
        f('uK', s.k);
        f('uKon', s.kOn);
        f('uWave', s.wave);
        f('uLight', s.light);
        gl.bindVertexArray(empty);
        gl.drawArrays(gl.TRIANGLES, 0, 3);
        if (s.light) return;
        bokeh(s, 0);
        if (s.gates > 0.01 && circuit.count) {
          const g = shared(gt, s);
          g('uGate', s.gates);
          g(
            'uSize',
            Math.max(
              2.2,
              Math.min(
                11,
                (((s.half / s.dpr) * 2 * s.aspect * 0.96) / circuit.cols) * 0.34,
                (((s.half / s.dpr) * 2) / 18) * 0.3,
              ),
            ) * 1,
          );
          gl.bindVertexArray(vao);
          gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
          gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, circuit.count);
        }
      });
    },
    front(s) {
      flat(() => bokeh(s, 1));
    },
  };
}
