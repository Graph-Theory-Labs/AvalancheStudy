// The dense-flow avalanche solver of src/avalanche/flow.py on the GPU, step for step.
//
// Depth-averaged Voellmy flow in map coordinates: thickness h and discharge (qx, qy) per cell,
// the slope-aware pressure tensor, gravity with the centripetal load, and Voellmy friction
// applied implicitly after each of Heun's two stages. MUSCL (minmod) reconstruction and Rusanov
// fluxes; faces between two cells at rest get no numerical diffusion. The time step comes from
// the largest wave speed, and the update box follows the cells thicker than H_BOX, as on the CPU.
//
// Each time step is five dispatches: rhs1, adv1, stage2, finish, ring. Every kernel but ring checks
// running() first, so the page can queue more steps than it needs: the extra ones do nothing
// once the clock reaches P.t_target or the run has stopped. ring only clears the window's edge
// cells, so repeating it changes nothing. The clock lives here; the page only reads it back a
// frame or two late.
//
// The page builds two modules from this text: in one, SRC is U (the state); in the other, U1
// (the predictor), which is what stage 2's fluxes are taken from.

struct Params {
  nx: i32, ny: i32, order: u32, nwg: u32,   // order: always 2; 1 drops the reconstruction
  dx: f32, mu: f32, xi: f32, coh: f32,
  t_max: f32, stop_frac: f32, min_time: f32, t_target: f32,
}

struct Ter { bx: f32, by: f32, bxx: f32, bxy: f32, byy: f32 }

// solver.ts reads this by index. tc: the clock's compensation; i0..j1: the update box; a0..b1: the box around
// the cells over H_BOX; amax, umax, wi0..wj1: gathered during the step.
struct Status {
  t: f32, tc: f32, dt: f32, steps: u32,
  done: u32, left: u32, hit_edge: u32, edge: u32,
  max_speed: f32, peak_mom: f32, mom: f32, vol: f32,
  i0: i32, i1: i32, j0: i32, j1: i32,
  a0: i32, a1: i32, b0: i32, b1: i32,
  amax: atomic<u32>, umax: atomic<u32>, last_umax: f32, _p2: u32,
  wi0: atomic<i32>, wi1: atomic<i32>, wj0: atomic<i32>, wj1: atomic<i32>,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> ter: array<Ter>;
@group(0) @binding(2) var<storage, read_write> U: array<vec4f>;   // h, qx, qy
@group(0) @binding(3) var<storage, read_write> U1: array<vec4f>;  // the predictor
@group(0) @binding(4) var<storage, read_write> R1: array<vec4f>;  // stage 1's right-hand side
@group(0) @binding(5) var<storage, read_write> PK: array<vec4f>;  // peak h, peak along-bed speed, arrival time
@group(0) @binding(6) var<storage, read_write> st: Status;
@group(0) @binding(7) var<storage, read_write> part: array<vec4f>; // per-workgroup momentum and volume

const G0: f32 = 9.81;
const H_DRY: f32 = 1e-4;   // m: thinner than this carries no momentum
const H_BOX: f32 = 5e-5;   // m: the update box follows cells thicker than this
const GEFF_MAX: f32 = 3.0; // cap on the centripetal load, in g
const CFL: f32 = 0.35;
const PAD: i32 = 3;        // dry cells kept around the box; the window's outer PAD cells are never updated
const BIG: i32 = 2147483647;

fn cell(i: i32, j: i32) -> i32 { return i * P.nx + j; }

fn running() -> bool { return st.done == 0u && st.t < P.t_target; }

fn S(c: i32) -> vec4f { return SRC[c]; }

fn minmod(a: f32, b: f32) -> f32 {
  if (a * b <= 0.0) { return 0.0; }
  if (abs(a) < abs(b)) { return a; }
  return b;
}

fn vel(h: f32, q: f32) -> f32 {
  if (h > H_DRY) { return q / h; }
  return 0.0;
}

struct Face { f: vec3f, a: f32, wet: bool }

// The face between (i, j - 1) and (i, j).
fn faceX(i: i32, j: i32) -> Face {
  var out: Face;
  let cl = cell(i, j - 1);
  let cr = cell(i, j);
  let sl = S(cl);
  let sr = S(cr);
  let hl = sl.x;
  let hr = sr.x;
  if (hl <= 0.0 && hr <= 0.0) {
    out.f = vec3f(0.0);
    out.a = 0.0;
    out.wet = false;
    return out;
  }
  let ul = vel(hl, sl.y);
  let vl = vel(hl, sl.z);
  let ur = vel(hr, sr.y);
  let vr = vel(hr, sr.z);
  let ml = ul != 0.0 || vl != 0.0;
  let mr = ur != 0.0 || vr != 0.0;
  var hL = hl; var uL = ul; var vL = vl;
  var hR = hr; var uR = ur; var vR = vr;
  if (P.order == 2u) {
    let sll = S(cell(i, j - 2));
    let srr = S(cell(i, j + 1));
    let hll = sll.x;
    let hrr = srr.x;
    let ull = vel(hll, sll.y);
    let vll = vel(hll, sll.z);
    let urr = vel(hrr, srr.y);
    let vrr = vel(hrr, srr.z);
    hL = hl + 0.5 * minmod(hl - hll, hr - hl);
    hR = hr - 0.5 * minmod(hr - hl, hrr - hr);
    if (hl > H_DRY) {
      uL = ul + 0.5 * minmod(ul - ull, ur - ul);
      vL = vl + 0.5 * minmod(vl - vll, vr - vl);
    }
    if (hr > H_DRY) {
      uR = ur - 0.5 * minmod(ur - ul, urr - ur);
      vR = vr - 0.5 * minmod(vr - vl, vrr - vr);
    }
  }
  let tl = ter[cl];
  let tr = ter[cr];
  let sx = 0.5 * (tl.bx + tr.bx);
  let sy = 0.5 * (tl.by + tr.by);
  let c2 = 1.0 / (1.0 + sx * sx + sy * sy);
  let gxx = G0 * c2 * (1.0 - c2 * sx * sx);
  let gxy = -G0 * c2 * c2 * sx * sy;
  var wl = 0.0;
  if (hL > 0.0) { wl = sqrt(gxx * hL); }
  var wr = 0.0;
  if (hR > 0.0) { wr = sqrt(gxx * hR); }
  var a = 0.0;
  if (ml || mr) { a = max(abs(uL) + wl, abs(uR) + wr); }
  let fh = 0.5 * (hL * uL + hR * uR) - 0.5 * a * (hR - hL);
  let fu = 0.5 * (hL * uL * uL + hR * uR * uR) + 0.25 * gxx * (hL * hL + hR * hR) - 0.5 * a * (hR * uR - hL * uL);
  let fv = 0.5 * (hL * uL * vL + hR * uR * vR) + 0.25 * gxy * (hL * hL + hR * hR) - 0.5 * a * (hR * vR - hL * vL);
  out.f = vec3f(fh, fu, fv);
  out.a = a;
  out.wet = true;
  return out;
}

// The face between (i - 1, j) and (i, j).
fn faceY(i: i32, j: i32) -> Face {
  var out: Face;
  let cl = cell(i - 1, j);
  let cr = cell(i, j);
  let sl = S(cl);
  let sr = S(cr);
  let hl = sl.x;
  let hr = sr.x;
  if (hl <= 0.0 && hr <= 0.0) {
    out.f = vec3f(0.0);
    out.a = 0.0;
    out.wet = false;
    return out;
  }
  let ul = vel(hl, sl.y);
  let vl = vel(hl, sl.z);
  let ur = vel(hr, sr.y);
  let vr = vel(hr, sr.z);
  let ml = ul != 0.0 || vl != 0.0;
  let mr = ur != 0.0 || vr != 0.0;
  var hL = hl; var uL = ul; var vL = vl;
  var hR = hr; var uR = ur; var vR = vr;
  if (P.order == 2u) {
    let sll = S(cell(i - 2, j));
    let srr = S(cell(i + 1, j));
    let hll = sll.x;
    let hrr = srr.x;
    let ull = vel(hll, sll.y);
    let vll = vel(hll, sll.z);
    let urr = vel(hrr, srr.y);
    let vrr = vel(hrr, srr.z);
    hL = hl + 0.5 * minmod(hl - hll, hr - hl);
    hR = hr - 0.5 * minmod(hr - hl, hrr - hr);
    if (hl > H_DRY) {
      uL = ul + 0.5 * minmod(ul - ull, ur - ul);
      vL = vl + 0.5 * minmod(vl - vll, vr - vl);
    }
    if (hr > H_DRY) {
      uR = ur - 0.5 * minmod(ur - ul, urr - ur);
      vR = vr - 0.5 * minmod(vr - vl, vrr - vr);
    }
  }
  let tl = ter[cl];
  let tr = ter[cr];
  let sx = 0.5 * (tl.bx + tr.bx);
  let sy = 0.5 * (tl.by + tr.by);
  let c2 = 1.0 / (1.0 + sx * sx + sy * sy);
  let gyy = G0 * c2 * (1.0 - c2 * sy * sy);
  let gxy = -G0 * c2 * c2 * sx * sy;
  var wl = 0.0;
  if (hL > 0.0) { wl = sqrt(gyy * hL); }
  var wr = 0.0;
  if (hR > 0.0) { wr = sqrt(gyy * hR); }
  var a = 0.0;
  if (ml || mr) { a = max(abs(vL) + wl, abs(vR) + wr); }
  let fh = 0.5 * (hL * vL + hR * vR) - 0.5 * a * (hR - hL);
  let fu = 0.5 * (hL * uL * vL + hR * uR * vR) + 0.25 * gxy * (hL * hL + hR * hR) - 0.5 * a * (hR * uR - hL * uL);
  let fv = 0.5 * (hL * vL * vL + hR * vR * vR) + 0.25 * gyy * (hL * hL + hR * hR) - 0.5 * a * (hR * vR - hL * vL);
  out.f = vec3f(fh, fu, fv);
  out.a = a;
  out.wet = true;
  return out;
}

// Flux divergence plus gravity at (i, j), from SRC. Raises *amax to the largest wave speed on its faces.
fn rhsAt(i: i32, j: i32, amax: ptr<function, f32>) -> vec3f {
  let fw = faceX(i, j);
  let fe = faceX(i, j + 1);
  let fn_ = faceY(i, j);
  let fs = faceY(i + 1, j);
  if (fw.wet) { *amax = max(*amax, fw.a); }
  if (fe.wet) { *amax = max(*amax, fe.a); }
  if (fn_.wet) { *amax = max(*amax, fn_.a); }
  if (fs.wet) { *amax = max(*amax, fs.a); }
  let inv = 1.0 / P.dx;
  var d = -(fe.f - fw.f + fs.f - fn_.f) * inv;
  let c = cell(i, j);
  let s = S(c);
  let hh = s.x;
  if (hh > H_DRY) {
    let t = ter[c];
    let sx = t.bx;
    let sy = t.by;
    let c2 = 1.0 / (1.0 + sx * sx + sy * sy);
    let u = s.y / hh;
    let v = s.z / hh;
    let geff = clamp(G0 + u * u * t.bxx + 2.0 * u * v * t.bxy + v * v * t.byy, 0.0, GEFF_MAX * G0);
    d.y -= geff * c2 * hh * sx;
    d.z -= geff * c2 * hh * sy;
  }
  return d;
}

// Voellmy friction over dt, implicit in the speed: (factor on u and v, along-bed speed after).
// The quadratic's root is taken in the form that keeps its precision in float32.
fn friction(u: f32, v: f32, hn: f32, t: Ter, dt: f32) -> vec2f {
  let s = sqrt(u * u + v * v);
  if (s <= 0.0) { return vec2f(0.0); }
  let c2 = 1.0 / (1.0 + t.bx * t.bx + t.by * t.by);
  let c = sqrt(c2);
  let w = (t.bx * u + t.by * v) / s;
  let r = sqrt(1.0 + w * w);
  let geff = clamp(G0 + u * u * t.bxx + 2.0 * u * v * t.bxy + v * v * t.byy, 0.0, GEFF_MAX * G0);
  let nload = geff * c;
  var dry = P.mu * nload;
  if (P.coh > 0.0) {
    let hnorm = hn * c;
    let x = hnorm * nload / P.coh;
    var e = 1.0 - exp(-x);
    if (x < 1e-3) { e = x * (1.0 - 0.5 * x); }
    dry += (1.0 - P.mu) * (P.coh / hnorm) * e;
  }
  let bb = s - dt * dry / r;
  if (bb <= 0.0) { return vec2f(0.0); }
  var snew = bb;
  if (P.xi > 0.0) {
    let aa = dt * G0 * r / (P.xi * hn * c);
    snew = 2.0 * bb / (1.0 + sqrt(1.0 + 4.0 * aa * bb));
  }
  return vec2f(snew / s, snew * r);
}

var<workgroup> wA: array<f32, 64>;
var<workgroup> wMom: array<f32, 64>;
var<workgroup> wVol: array<f32, 64>;
var<workgroup> wUm: array<f32, 64>;
var<workgroup> wI0: array<i32, 64>;
var<workgroup> wI1: array<i32, 64>;
var<workgroup> wJ0: array<i32, 64>;
var<workgroup> wJ1: array<i32, 64>;

@compute @workgroup_size(64)
fn rhs1(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32, @builtin(num_workgroups) nwg: vec3u) {
  let go = running();
  var am = 0.0;
  if (go) {
    let i0 = st.i0;
    let j0 = st.j0;
    let bw = st.j1 - st.j0;
    let n = u32(max(bw, 0) * max(st.i1 - st.i0, 0));
    let stride = nwg.x * 64u;
    for (var k = gid.x; k < n; k += stride) {
      let i = i0 + i32(k) / bw;
      let j = j0 + i32(k) % bw;
      R1[cell(i, j)] = vec4f(rhsAt(i, j, &am), 0.0);
    }
  }
  wA[li] = am;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (li < s) { wA[li] = max(wA[li], wA[li + s]); }
    workgroupBarrier();
  }
  if (li == 0u && go) { atomicMax(&st.amax, bitcast<u32>(wA[0])); }
}

@compute @workgroup_size(64)
fn adv1(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  if (!running()) { return; }
  // gravity can add up to g dt of speed within the step, so bound dt (amax + g dt) by CFL dx
  let amax = bitcast<f32>(atomicLoad(&st.amax));
  var dt = 2.0 * CFL * P.dx / (amax + sqrt(amax * amax + 4.0 * G0 * CFL * P.dx));
  if (st.t + dt > P.t_max) { dt = P.t_max - st.t; }
  if (gid.x == 0u) { st.dt = dt; }
  let i0 = st.i0;
  let j0 = st.j0;
  let bw = st.j1 - st.j0;
  let n = u32(max(bw, 0) * max(st.i1 - st.i0, 0));
  let stride = nwg.x * 64u;
  for (var k = gid.x; k < n; k += stride) {
    let c = cell(i0 + i32(k) / bw, j0 + i32(k) % bw);
    let u0 = U[c];
    let r = R1[c];
    var hn = u0.x + dt * r.x;
    if (hn < 0.0) { hn = 0.0; }
    if (hn <= H_DRY) {
      U1[c] = vec4f(hn, 0.0, 0.0, 0.0);
      continue;
    }
    let u = (u0.y + dt * r.y) / hn;
    let v = (u0.z + dt * r.z) / hn;
    let f = friction(u, v, hn, ter[c], dt);
    U1[c] = vec4f(hn, hn * u * f.x, hn * v * f.x, 0.0);
  }
}

@compute @workgroup_size(64)
fn stage2(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32,
          @builtin(workgroup_id) wid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  let go = running();
  var mom = 0.0;
  var vol = 0.0;
  var um = 0.0;
  var bi0 = BIG; var bi1 = -1; var bj0 = BIG; var bj1 = -1;
  if (go) {
    let dt = st.dt;
    let tn = st.t + dt; // the clock after this step, for arrival times
    let i0 = st.i0;
    let j0 = st.j0;
    let bw = st.j1 - st.j0;
    let n = u32(max(bw, 0) * max(st.i1 - st.i0, 0));
    let stride = nwg.x * 64u;
    for (var k = gid.x; k < n; k += stride) {
      let i = i0 + i32(k) / bw;
      let j = j0 + i32(k) % bw;
      var am = 0.0;
      let r2 = rhsAt(i, j, &am);
      let c = cell(i, j);
      let u0 = U[c];
      let r1 = R1[c];
      var hn = u0.x + dt * (0.5 * r1.x + 0.5 * r2.x);
      if (hn < 0.0) { hn = 0.0; }
      var qx = 0.0;
      var qy = 0.0;
      let t = ter[c];
      if (hn > H_DRY) {
        let u = (u0.y + dt * (0.5 * r1.y + 0.5 * r2.y)) / hn;
        let v = (u0.z + dt * (0.5 * r1.z + 0.5 * r2.z)) / hn;
        let f = friction(u, v, hn, t, dt);
        qx = hn * u * f.x;
        qy = hn * v * f.x;
        mom += hn * f.y;
        if (f.y > um && hn > 0.05) { um = f.y; }
      }
      vol += hn;
      U[c] = vec4f(hn, qx, qy, 0.0);
      if (hn > 0.05) {
        var pk = PK[c];
        if (hn > pk.x) { pk.x = hn; }
        let uu = qx / hn;
        let vv = qy / hn;
        let w = t.bx * uu + t.by * vv;
        let sp = sqrt(uu * uu + vv * vv + w * w);
        if (sp > pk.y) { pk.y = sp; }
        if (pk.z < 0.0 && sp > 0.5) { pk.z = tn; }
        PK[c] = pk;
      }
      if (hn > H_BOX) {
        bi0 = min(bi0, i); bi1 = max(bi1, i);
        bj0 = min(bj0, j); bj1 = max(bj1, j);
      }
    }
  }
  wMom[li] = mom; wVol[li] = vol; wUm[li] = um;
  wI0[li] = bi0; wI1[li] = bi1; wJ0[li] = bj0; wJ1[li] = bj1;
  workgroupBarrier();
  for (var s = 32u; s > 0u; s >>= 1u) {
    if (li < s) {
      wMom[li] += wMom[li + s];
      wVol[li] += wVol[li + s];
      wUm[li] = max(wUm[li], wUm[li + s]);
      wI0[li] = min(wI0[li], wI0[li + s]);
      wI1[li] = max(wI1[li], wI1[li + s]);
      wJ0[li] = min(wJ0[li], wJ0[li + s]);
      wJ1[li] = max(wJ1[li], wJ1[li + s]);
    }
    workgroupBarrier();
  }
  if (li == 0u && go) {
    part[wid.x] = vec4f(wMom[0], wVol[0], 0.0, 0.0);
    atomicMax(&st.umax, bitcast<u32>(wUm[0]));
    if (wI1[0] >= 0) {
      atomicMin(&st.wi0, wI0[0]);
      atomicMax(&st.wi1, wI1[0]);
      atomicMin(&st.wj0, wJ0[0]);
      atomicMax(&st.wj1, wJ1[0]);
    }
  }
}

var<workgroup> fMom: array<f32, 256>;
var<workgroup> fVol: array<f32, 256>;

@compute @workgroup_size(256)
fn finish(@builtin(local_invocation_index) li: u32) {
  let go = running();
  var mom = 0.0;
  var vol = 0.0;
  if (go) {
    for (var k = li; k < P.nwg; k += 256u) {
      let p = part[k];
      mom += p.x;
      vol += p.y;
    }
  }
  fMom[li] = mom;
  fVol[li] = vol;
  workgroupBarrier();
  for (var s = 128u; s > 0u; s >>= 1u) {
    if (li < s) {
      fMom[li] += fMom[li + s];
      fVol[li] += fVol[li + s];
    }
    workgroupBarrier();
  }
  if (li != 0u || !go) { return; }
  let m = fMom[0];
  // the clock, summed with compensation so 10,000 small steps don't drift
  let y = st.dt - st.tc;
  let tt = st.t + y;
  st.tc = (tt - st.t) - y;
  st.t = tt;
  st.steps += 1u;
  let um = bitcast<f32>(atomicLoad(&st.umax));
  st.last_umax = um;
  st.max_speed = max(st.max_speed, um);
  st.mom = m;
  st.vol = fVol[0];
  let wi0 = atomicLoad(&st.wi0);
  let wi1 = atomicLoad(&st.wi1);
  if (wi1 >= wi0) {
    st.a0 = wi0;
    st.a1 = wi1;
    st.b0 = atomicLoad(&st.wj0);
    st.b1 = atomicLoad(&st.wj1);
  }
  // flow in the outermost updated cells leaves the window; the page grows the window and runs
  // again when that edge isn't the edge of the terrain itself (hit_edge says which sides)
  let lo = PAD;
  let hiI = P.ny - PAD;
  let hiJ = P.nx - PAD;
  st.edge = 0u;
  var sides = 0u;
  if (st.a0 <= lo) { sides |= 1u; }
  if (st.a1 >= hiI - 1) { sides |= 2u; }
  if (st.b0 <= lo) { sides |= 4u; }
  if (st.b1 >= hiJ - 1) { sides |= 8u; }
  if (sides != 0u) {
    st.edge = 1u;
    st.left = 1u;
    st.hit_edge |= sides;
  }
  st.i0 = max(lo, st.a0 - PAD);
  st.i1 = min(hiI, st.a1 + PAD + 1);
  st.j0 = max(lo, st.b0 - PAD);
  st.j1 = min(hiJ, st.b1 + PAD + 1);
  st.peak_mom = max(st.peak_mom, m);
  if (st.t > P.min_time && m <= P.stop_frac * st.peak_mom) {
    st.done = 1u;
  } else if (st.t >= P.t_max) {
    st.done = 2u;
  }
  atomicStore(&st.amax, 0u);
  atomicStore(&st.umax, 0u);
  atomicStore(&st.wi0, BIG);
  atomicStore(&st.wi1, -1);
  atomicStore(&st.wj0, BIG);
  atomicStore(&st.wj1, -1);
}

@compute @workgroup_size(64)
fn ring(@builtin(global_invocation_id) gid: vec3u, @builtin(num_workgroups) nwg: vec3u) {
  if (st.edge == 0u) { return; }
  let lo = PAD;
  let hiI = P.ny - PAD;
  let hiJ = P.nx - PAD;
  let nx = u32(P.nx);
  let ny = u32(P.ny);
  let n = 2u * nx + 2u * ny;
  let stride = nwg.x * 64u;
  for (var k = gid.x; k < n; k += stride) {
    var i: i32;
    var j: i32;
    if (k < nx) {
      i = lo; j = i32(k);
    } else if (k < 2u * nx) {
      i = hiI - 1; j = i32(k - nx);
    } else if (k < 2u * nx + ny) {
      i = i32(k - 2u * nx); j = lo;
    } else {
      i = i32(k - 2u * nx - ny); j = hiJ - 1;
    }
    U[cell(i, j)] = vec4f(0.0);
  }
}
