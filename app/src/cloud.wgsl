// The powder cloud: a thin layer of air and snow dust that runs down the mountain over the dense
// flow. It is a depth-averaged suspension layer of the kind used for turbidity currents and
// powder-snow avalanches (Parker, Fukushima and Pantin 1986; Fukushima and Parker 1990):
//
// - its excess weight (the snow in it) drives it down the slope and spreads it;
// - it takes in still air at its top at the rate Parker, Garcia, Fukushima and Yu (1987) measured,
//   e_w = 0.075 / sqrt(1 + 718 Ri^2.4), with the bulk Richardson number Ri = g' H / |U|^2;
// - its snow settles out at W_S while it runs fast, its churning holding the grains up; as it slows the
//   churning dies, and the grains rain out as in still air and its top sinks with them;
// - the bed drags on it.
//
// Its snow comes from the snow cover: where the solver's dense flow runs fast, it churns up the new snow
// it runs over and throws part of it, with air, into the cloud at its own speed (the solver's flow
// itself picks up nothing). Each place can give at most a nominal layer of new snow, the same
// everywhere but on cliffs, since there is no map of the snow cover. Entrainment of the snow cover is
// what keeps real powder clouds dense as they take in air (Issler 1998; Turnbull and McElwaine 2007).
// The coupling is one way: the solver never feels the cloud, so its numbers are the same with or
// without it. The cloud hasn't been checked against any measured avalanche.
//
// State per cell: m, the cloud's mass per area over the air's density (m); phi, the ice per area (m);
// and the momentum m u, m v (m2/s). The cloud's height is H = m - R phi and its ice fraction C = phi / H.
// First-order Rusanov fluxes with the sources applied after them; a fixed time step.

struct CP {
  nx: i32, ny: i32, dnx: i32, dny: i32,   // the cloud's grid; the dense flow's window
  u0: f32, v0: f32, dx: f32, dt: f32,     // the grid's northwest corner and cell (m), the step (s)
  du0: f32, dv0: f32, ddx: f32, ks: f32,  // the dense window's corner and cell; snow thrown up per m/s over UT
  ut: f32, c0: f32, extra: f32, _b: f32,  // the speed the dense flow throws up snow above; the mixture's ice
                                          // fraction; seconds the cloud may run on past the solver's clock
  fdx: f32, fdz: f32, fcut: f32, _c: f32, // the way the flow's head runs, and how far along it (m from the
                                          // dense window's center) moving snow must reach to be the head
}

@group(0) @binding(0) var<uniform> P: CP;
@group(0) @binding(1) var<storage, read_write> ground: array<vec2f>; // ground height (m); new snow left to
                                                                     // pick up, as ice per area (m)
@group(0) @binding(2) var<storage, read> A: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> B: array<vec4f>;
@group(0) @binding(4) var<storage, read> FU: array<vec4f>;          // the dense flow: h, qx, qy
@group(0) @binding(5) var<storage, read> dense: array<f32, 28>;     // the solver's status: [0] its clock
@group(0) @binding(6) var<storage, read_write> clk: array<f32, 4>;  // [0] the cloud's clock
@group(0) @binding(7) var field: texture_storage_2d<rgba16float, write>; // H, C, u, v, for drawing
@group(0) @binding(8) var<storage, read_write> stats: array<atomic<u32>, 36>;
@group(0) @binding(9) var<storage, read_write> part: array<vec4f>;  // per-workgroup sums over the dense flow

const G: f32 = 9.81;
const R: f32 = 1018.0;     // (ice - air) / air densities: 917 and 0.9 kg/m3 (air at about 3 km)
const W_S: f32 = 0.3;      // m/s: how fast the snow dust settles while the cloud's churning holds it up. An
                           // effective speed, under the grains' own fall: the churning keeps lifting them
                           // back up (Vicari and Issler 2024 fitted 0.15 to the Lom avalanche)
const R0: f32 = 1.5;       // the ice fraction at the bed over the cloud's mean, while it is churned
// As the cloud slows its churning dies and can't hold the grains up: they rain out as in still air. The
// grains measured in powder clouds' suspension layers, 0.16 to 0.2 mm, fall at 0.5 to 0.7 m/s.
const W_FALL: f32 = 0.6;   // m/s
// The speeds over which the churning lets go are chosen: its eddies run at a tenth to a fifth of the
// cloud's speed and hold 0.6 m/s grains up from about 3 to 6 m/s; at Vallee de la Sionne a powder
// avalanche's wake turned settling-dominated at about 5 m/s (Calic, Coletti and Sovilla 2026).
const U_HOLD: vec2f = vec2f(3.0, 8.0); // m/s: under the first it holds none of the grains up, over the second all
const CD: f32 = 0.004;     // the bed's drag
const H_MAX: f32 = 300.0;  // m
const U_MAX: f32 = 90.0;   // m/s

fn at(i: i32, j: i32) -> i32 { return clamp(i, 0, P.ny - 1) * P.nx + clamp(j, 0, P.nx - 1); }

// the cloud keeps time with the solver, and runs on by ``extra`` once the dense flow has stopped
fn running() -> bool { return clk[0] < dense[0] + P.extra; }

struct Prim { h: f32, u: f32, v: f32, pr: f32, a: f32 }

fn prim(s: vec4f) -> Prim {
  var o: Prim;
  o.h = 0.0; o.u = 0.0; o.v = 0.0; o.pr = 0.0; o.a = 0.0;
  let m = s.x;
  if (m < 1e-3) { return o; }
  let phi = max(s.y, 0.0);
  let h = max(m - R * phi, 0.0);
  o.h = h;
  o.u = s.z / m;
  o.v = s.w / m;
  o.pr = 0.5 * G * R * phi * h;        // the pressure of the excess weight, over the air's density
  o.a = sqrt(G * R * phi * h / m);     // the cloud's own wave speed, sqrt(g' H) with g' = g R phi / m
  return o;
}

fn fluxX(s: vec4f, q: Prim) -> vec4f { return vec4f(s.z, s.y * q.u, s.z * q.u + q.pr, s.w * q.u); }
fn fluxZ(s: vec4f, q: Prim) -> vec4f { return vec4f(s.w, s.y * q.v, s.z * q.v, s.w * q.v + q.pr); }

fn rusX(sl: vec4f, sr: vec4f) -> vec4f {
  let ql = prim(sl);
  let qr = prim(sr);
  let a = max(abs(ql.u) + ql.a, abs(qr.u) + qr.a);
  return 0.5 * (fluxX(sl, ql) + fluxX(sr, qr)) - 0.5 * a * (sr - sl);
}

fn rusZ(sl: vec4f, sr: vec4f) -> vec4f {
  let ql = prim(sl);
  let qr = prim(sr);
  let a = max(abs(ql.v) + ql.a, abs(qr.v) + qr.a);
  return 0.5 * (fluxZ(sl, ql) + fluxZ(sr, qr)) - 0.5 * a * (sr - sl);
}

// The dense flow under a cloud cell: thickness and velocity averaged over the dense cells it covers.
fn denseUnder(i: i32, j: i32) -> vec3f {
  let x = P.u0 + f32(j) * P.dx;
  let z = P.v0 + f32(i) * P.dx;
  let n = max(1, i32(round(P.dx / P.ddx)));
  let j0 = i32(floor((x - P.du0) / P.ddx + 0.5));
  let i0 = i32(floor((z - P.dv0) / P.ddx + 0.5));
  var h = 0.0;
  var q = vec2f(0.0);
  var cnt = 0.0;
  for (var a = 0; a < n; a++) {
    for (var b = 0; b < n; b++) {
      let di = i0 + a;
      let dj = j0 + b;
      cnt += 1.0;
      if (di < 0 || dj < 0 || di >= P.dny || dj >= P.dnx) { continue; }
      let s = FU[di * P.dnx + dj];
      h += s.x;
      q += s.yz;
    }
  }
  h /= cnt;
  q /= cnt;
  if (h < 0.02) { return vec3f(0.0); }
  return vec3f(h, q / h);
}

@compute @workgroup_size(8, 8)
fn step(@builtin(global_invocation_id) gid: vec3u) {
  let j = i32(gid.x);
  let i = i32(gid.y);
  if (j >= P.nx || i >= P.ny) { return; }
  let c = i * P.nx + j;
  let s = A[c];
  if (!running()) {
    B[c] = s;
    return;
  }
  let dt = P.dt;
  // fluxes through the four faces (the grid's edge lets the cloud out)
  let fw = rusX(A[at(i, j - 1)], s);
  let fe = rusX(s, A[at(i, j + 1)]);
  let fn_ = rusZ(A[at(i - 1, j)], s);
  let fs = rusZ(s, A[at(i + 1, j)]);
  var n = s - dt / P.dx * (fe - fw + fs - fn_);

  // the bed's slope, and the cloud's excess weight pulling it down it
  let gx = (ground[at(i, j + 1)].x - ground[at(i, j - 1)].x) / (2.0 * P.dx);
  let gz = (ground[at(i + 1, j)].x - ground[at(i - 1, j)].x) / (2.0 * P.dx);
  let phi0 = max(s.y, 0.0);
  n.z -= dt * G * R * phi0 * gx;
  n.w -= dt * G * R * phi0 * gz;

  // new snow churned up by the fast dense flow and thrown into the cloud, with air, at its velocity
  let d = denseUnder(i, j);
  let ud = length(d.yz);
  if (d.x > 0.0 && ud > P.ut && ground[c].y > 0.0) {
    let sd = min(ground[c].y, P.ks * (ud - P.ut) * min(1.0, d.x / 0.3) * dt); // ice per area this step (m)
    ground[c].y -= sd;
    let dm = sd * (1.0 / P.c0 + R);
    n.x += dm;
    n.y += sd;
    n.z += dm * d.y;
    n.w += dm * d.z;
  }

  let q = prim(n);
  if (n.x > 1e-3) {
    let u = vec2f(q.u, q.v);
    let sp = length(u);
    let phi = max(n.y, 0.0);
    // still air taken in at the top (it brings no momentum, so the cloud slows as it grows)
    let gp = G * R * phi / n.x;
    let ri = gp * q.h / max(sp * sp, 1e-4);
    let ew = 0.075 / sqrt(1.0 + 718.0 * pow(ri, 2.4));
    n.x += ew * sp * dt;
    // snow settling out of the bottom, taking its momentum with it. While the cloud runs fast its churning
    // holds the grains up and they settle out at W_S, R0 times its mean ice fraction. As it slows they rain
    // out as in still air, at W_FALL; the clear air they leave at the top is cloud no longer, so the top
    // sinks with them, the ice fraction below stays as it was, and a still cloud empties in H / W_FALL.
    let held = smoothstep(U_HOLD.x, U_HOLD.y, sp);
    let cfrac = phi / max(q.h, 0.1);
    let dep = min(phi, (held * W_S * R0 + (1.0 - held) * W_FALL) * cfrac * dt);
    n.y -= dep;
    n.x -= R * dep;
    n.z -= R * dep * u.x;
    n.w -= R * dep * u.y;
    let cleared = min((1.0 - held) * W_FALL * dt, max(n.x - R * max(n.y, 0.0), 0.0));
    n.x -= cleared;
    n.z -= cleared * u.x;
    n.w -= cleared * u.y;
    // the bed's drag, taken implicitly
    let hh = max(n.x - R * max(n.y, 0.0), 0.5);
    let k = 1.0 / (1.0 + CD * sp * dt / hh);
    n.z *= k;
    n.w *= k;
    // air with almost no snow left in it is only air: let it go
    if (n.y < 1e-7) { n.x *= exp(-dt / 4.0); n.z *= exp(-dt / 4.0); n.w *= exp(-dt / 4.0); }
  }
  // keep it physical, and inside the limits the fixed step allows
  n.y = max(n.y, 0.0);
  n.x = max(n.x, R * n.y);
  let h = n.x - R * n.y;
  if (h > H_MAX) {
    let f = H_MAX / h;
    n.x = R * n.y + H_MAX;
    n.z *= f;
    n.w *= f;
  }
  if (n.x < 1e-3) {
    n = vec4f(0.0);
  } else {
    let u = n.zw / n.x;
    let sp = length(u);
    if (sp > U_MAX) { n.z *= U_MAX / sp; n.w *= U_MAX / sp; }
  }
  B[c] = n;
}

@compute @workgroup_size(1)
fn tick() {
  if (running()) { clk[0] += P.dt; }
}

// ---------------------------------------------------------------- for drawing, and for the camera

const BIG: u32 = 0x7fffffffu;

@compute @workgroup_size(1)
fn clearStats() {
  for (var k = 0; k < 36; k++) { atomicStore(&stats[k], 0u); }
  atomicStore(&stats[12], BIG);
  atomicStore(&stats[14], BIG);
  atomicStore(&stats[10], bitcast<u32>(1e9));
  atomicStore(&stats[16], bitcast<u32>(clk[0]));
  atomicStore(&stats[17], bitcast<u32>(dense[0]));
}

// H, C, u, v into the texture the renderer draws from; the box around all of the cloud it draws (H at
// least 0.5 m, ice fraction at least 1e-7, as render.wgsl has it); and how much of the cloud's ice its
// churning still holds up, for the billows to rise while it does and sink as it lets go
var<workgroup> heldSum: array<atomic<u32>, 2>;

@compute @workgroup_size(8, 8)
fn publish(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) li: u32) {
  if (li == 0u) {
    atomicStore(&heldSum[0], 0u);
    atomicStore(&heldSum[1], 0u);
  }
  workgroupBarrier();
  let j = i32(gid.x);
  let i = i32(gid.y);
  if (j < P.nx && i < P.ny) {
    let s = A[i * P.nx + j];
    let q = prim(s);
    let phi = max(s.y, 0.0);
    let cf = phi / max(q.h, 0.1);
    textureStore(field, vec2i(j, i), vec4f(q.h, cf, q.u, q.v));
    if (q.h >= 0.5 && cf >= 1e-7) {
      atomicMin(&stats[12], u32(i));
      atomicMax(&stats[13], u32(i));
      atomicMin(&stats[14], u32(j));
      atomicMax(&stats[15], u32(j));
      let b = ground[i * P.nx + j].x;
      atomicMax(&stats[8], bitcast<u32>(q.h));
      atomicMax(&stats[9], bitcast<u32>(b + q.h));
      atomicMin(&stats[10], bitcast<u32>(b));
      atomicAdd(&stats[11], 1u);
    }
    // ice in units of 1e-5 m (a cell's ice is at most a few hundred thousandths)
    if (q.h > 0.0 && phi >= 5e-6) {
      let w = u32(phi * 1e5 + 0.5);
      atomicAdd(&heldSum[0], w);
      atomicAdd(&heldSum[1], u32(f32(w) * smoothstep(U_HOLD.x, U_HOLD.y, length(vec2f(q.u, q.v))) + 0.5));
    }
  }
  workgroupBarrier();
  if (li == 0u) {
    // [31] the cloud's ice, [32] the part of it held up (both in units of 1e-5 m per cell)
    atomicAdd(&stats[31], atomicLoad(&heldSum[0]));
    atomicAdd(&stats[32], atomicLoad(&heldSum[1]));
  }
}

// The dense flow's center and velocity, weighted by its momentum, for the camera to follow:
// per-workgroup sums, then one workgroup adds them up.
var<workgroup> red: array<vec4f, 256>;
var<workgroup> red2: array<vec4f, 256>;
var<workgroup> red3: array<vec4f, 256>;
var<workgroup> red4: array<vec4f, 256>;

@compute @workgroup_size(256)
fn densePart(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3u, @builtin(num_workgroups) nw: vec3u) {
  let n = P.dnx * P.dny;
  var a = vec4f(0.0);
  var b = vec4f(0.0);
  var e = vec4f(0.0);
  var g = vec4f(0.0);
  var front = -1e9;
  // the snow (10 cm deep or more, moving or not) that reaches furthest along the head's way, and
  // furthest back: (how far, and where), for the camera to frame all of it
  var fr = vec4f(-1e9, 0.0, 0.0, 0.0);
  var bk = vec4f(-1e9, 0.0, 0.0, 0.0);
  let stride = i32(nw.x) * 256;
  for (var c = i32(wg.x) * 256 + i32(li); c < n; c += stride) {
    let s = FU[c];
    if (s.x < 0.01) { continue; }
    let u = s.yz / s.x;
    let sp = length(u);
    let w = s.x * sp;
    let x = P.du0 + (f32(c % P.dnx) + 0.5) * P.ddx;
    let z = P.dv0 + (f32(c / P.dnx) + 0.5) * P.ddx;
    // offsets from the window's center for the spread: small numbers keep the f32 sums exact enough
    let ox = (f32(c % P.dnx) + 0.5 - 0.5 * f32(P.dnx)) * P.ddx;
    let oz = (f32(c / P.dnx) + 0.5 - 0.5 * f32(P.dny)) * P.ddx;
    a += vec4f(w, w * x, w * z, w * sp);
    b += vec4f(w * u.x, w * u.y, s.x * P.ddx * P.ddx, w * (ox * ox + oz * oz));
    // the speed cubed, for the power Voellmy's speed-squared friction takes out, and where it is
    // spent (for the sound)
    let p3 = sp * sp * sp;
    e.x += p3;
    g += vec4f(p3 * ox, p3 * oz, p3 * (ox * ox + oz * oz), 0.0);
    // the head, for the camera: the moving snow near the front, along the way the head runs
    let along = ox * P.fdx + oz * P.fdz;
    if (s.x > 0.05 && sp > 2.0) {
      front = max(front, along);
      if (along > P.fcut) { e += vec4f(0.0, w, w * ox, w * oz); }
    }
    if (s.x >= 0.1) {
      if (along > fr.x) { fr = vec4f(along, ox, oz, 0.0); }
      if (-along > bk.x) { bk = vec4f(-along, ox, oz, 0.0); }
    }
  }
  red[li] = a;
  red2[li] = b;
  red3[li] = e;
  red4[li] = g;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (li < k) {
      red[li] += red[li + k];
      red2[li] += red2[li + k];
      red3[li] += red3[li + k];
      red4[li] += red4[li + k];
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    part[wg.x * 6u] = red[0];
    part[wg.x * 6u + 1u] = red2[0];
    part[wg.x * 6u + 2u] = red3[0];
    part[wg.x * 6u + 3u] = red4[0];
  }
  // how far along the head's way the moving snow reaches (for the next reading's head): a max, kept
  // in [22] offset to stay positive, so its bits order as the numbers do. And the snow's furthest
  // reach both ways, with where it is.
  workgroupBarrier();
  red[li] = vec4f(front, 0.0, 0.0, 0.0);
  red2[li] = fr;
  red3[li] = bk;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (li < k) {
      red[li].x = max(red[li].x, red[li + k].x);
      if (red2[li + k].x > red2[li].x) { red2[li] = red2[li + k]; }
      if (red3[li + k].x > red3[li].x) { red3[li] = red3[li + k]; }
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    if (red[0].x > -1e8) { atomicMax(&stats[22], bitcast<u32>(red[0].x + 50000.0)); }
    part[wg.x * 6u + 4u] = red2[0];
    part[wg.x * 6u + 5u] = red3[0];
  }
}

@compute @workgroup_size(256)
fn denseSum(@builtin(local_invocation_index) li: u32) {
  // the parts come from 256 workgroups
  red[li] = part[li * 6u];
  red2[li] = part[li * 6u + 1u];
  red3[li] = part[li * 6u + 2u];
  red4[li] = part[li * 6u + 3u];
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (li < k) {
      red[li] += red[li + k];
      red2[li] += red2[li + k];
      red3[li] += red3[li + k];
      red4[li] += red4[li + k];
    }
    workgroupBarrier();
  }
  if (li == 0u) {
    // [0] sum of weights, [1..2] weighted x and z, [3] weighted speed, [4..5] weighted u and v, [6] volume,
    // [7] weighted squared distance from the window's center, [18] the sum of speed cubed,
    // [19..21] the head's weight and its weighted offsets from the window's center (and [22] its front),
    // [23..25] the speed cubed's weighted offsets and squared distance from the window's center
    atomicStore(&stats[0], bitcast<u32>(red[0].x));
    atomicStore(&stats[1], bitcast<u32>(red[0].y));
    atomicStore(&stats[2], bitcast<u32>(red[0].z));
    atomicStore(&stats[3], bitcast<u32>(red[0].w));
    atomicStore(&stats[4], bitcast<u32>(red2[0].x));
    atomicStore(&stats[5], bitcast<u32>(red2[0].y));
    atomicStore(&stats[6], bitcast<u32>(red2[0].z));
    atomicStore(&stats[7], bitcast<u32>(red2[0].w));
    atomicStore(&stats[18], bitcast<u32>(red3[0].x));
    atomicStore(&stats[19], bitcast<u32>(red3[0].y));
    atomicStore(&stats[20], bitcast<u32>(red3[0].z));
    atomicStore(&stats[21], bitcast<u32>(red3[0].w));
    atomicStore(&stats[23], bitcast<u32>(red4[0].x));
    atomicStore(&stats[24], bitcast<u32>(red4[0].y));
    atomicStore(&stats[25], bitcast<u32>(red4[0].z));
  }
  // [26..27] where the snow reaching furthest along the head's way is, [28..29] the snow furthest
  // back (offsets from the window's center), [30] 1 when there is any
  workgroupBarrier();
  red[li] = part[li * 6u + 4u];
  red2[li] = part[li * 6u + 5u];
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (li < k) {
      if (red[li + k].x > red[li].x) { red[li] = red[li + k]; }
      if (red2[li + k].x > red2[li].x) { red2[li] = red2[li + k]; }
    }
    workgroupBarrier();
  }
  if (li == 0u && red[0].x > -1e8 && red2[0].x > -1e8) {
    atomicStore(&stats[26], bitcast<u32>(red[0].y));
    atomicStore(&stats[27], bitcast<u32>(red[0].z));
    atomicStore(&stats[28], bitcast<u32>(red2[0].y));
    atomicStore(&stats[29], bitcast<u32>(red2[0].z));
    atomicStore(&stats[30], 1u);
  }
}
