// The mountain, the release areas, the flow and the powder cloud, lit by a modeled sun and sky.
//
// World axes: x east and z south, in meters from the 10 m grid's northwest corner; y up (m).
// Two surfaces: the overview (the whole mountain at 20 m, with a 20 m normal map whose alpha is
// an occlusion term) and the patch (the run's own window at full resolution, from the bed the
// solver uses). The overview leaves a hole where the patch is. Colors are worked in linear light
// and tone-mapped at the end of each fragment.

struct Cam {
  viewProj: mat4x4f,
  lights: array<mat4x4f, 3>, // the sun's views, nearest the camera first: each a square, finer the smaller
  eye: vec4f,      // w: unused
  sunDir: vec4f,   // xyz toward the sun; w: exposure
  sunColor: vec4f, // the sun's light at the ground (irradiance on a surface facing it)
  skyUp: vec4f,    // the sky's light on a surface facing up
  camRight: vec4f, // w: tan of half the horizontal field of view
  camUp: vec4f,    // w: tan of half the vertical field of view
  camFwd: vec4f,   // w: 1 when shadows are on
  params: vec4f,   // x: 1 for the realistic look; y: release areas shown; z: how many of the sun's views; w: depth units a meter
  shadowTexel: vec4f, // each view's texel (world m)
  shadowBias: vec4f,  // each view's depth offset (depth units)
}

struct Scene {
  ovNx: u32, ovNy: u32, ovDx: f32, ovStep: u32,
  labNx: u32, labNy: u32, labDx: f32, flags: u32,  // 1 labels, 2 flow, 4 patch, 8 run over, 16 contour, 32 path, 64 land cover, 128 near, 256 powder cloud, 512 relief noise only where it shows
  hover: u32, selected: u32, colorMode: u32, meshW: u32,
  wU0: f32, wV0: f32, wDx: f32, contourZ: f32,
  wNx: u32, wNy: u32, simT: f32, patchUp: f32, // patchUp: the run's window is drawn this many times finer than the solver's grid
  far: vec4f, // the land beyond the grid: west edge, north edge, cell (m), cells across
  near: vec4f, // the 10 m terrain streamed around the camera: west edge, north edge, cell (m) as drawn
  nearN: vec4u, // its cells across and down as drawn; z: the cells each way its normals are taken over
}

@group(0) @binding(0) var<uniform> cam: Cam;
@group(0) @binding(1) var<uniform> sc: Scene;
@group(0) @binding(2) var ovH: texture_2d<f32>;
@group(0) @binding(3) var ovN: texture_2d<f32>;
@group(0) @binding(4) var labTex: texture_2d<u32>;
@group(0) @binding(5) var samp: sampler;
@group(0) @binding(6) var patchH: texture_2d<f32>;
@group(0) @binding(7) var skyLut: texture_2d<f32>;
@group(0) @binding(8) var landTex: texture_2d<f32>;
@group(0) @binding(9) var farH: texture_2d<f32>;
@group(0) @binding(10) var nearH: texture_2d<f32>;
@group(1) @binding(0) var<storage, read> FU: array<vec4f>;
@group(1) @binding(1) var<storage, read> FPK: array<vec4f>;
@group(2) @binding(0) var shadowMap: texture_depth_2d_array;
@group(2) @binding(1) var shadowSamp: sampler_comparison;

const PI: f32 = 3.14159265;
const BETA_R = vec3f(5.8e-6, 13.5e-6, 33.1e-6);
const BETA_M: f32 = 12e-6;
const H_R: f32 = 8000.0;
const H_M: f32 = 1200.0;

// ------------------------------------------------------------------ noise

fn pcg2(v0: vec2u) -> vec2u {
  var v = v0 * 1664525u + 1013904223u;
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v = v ^ (v >> vec2u(16u));
  v.x += v.y * 1664525u;
  v.y += v.x * 1664525u;
  v = v ^ (v >> vec2u(16u));
  return v;
}

fn grad2(i: vec2f) -> vec2f {
  let h = pcg2(vec2u(vec2i(i) + vec2i(65536)));
  return vec2f(h & vec2u(0xffffu)) / 32767.5 - 1.0;
}

// gradient noise with its derivatives (value, d/dx, d/dy)
fn noised(p: vec2f) -> vec3f {
  let i = floor(p);
  let f = p - i;
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  let ga = grad2(i);
  let gb = grad2(i + vec2f(1.0, 0.0));
  let gc = grad2(i + vec2f(0.0, 1.0));
  let gd = grad2(i + vec2f(1.0, 1.0));
  let va = dot(ga, f);
  let vb = dot(gb, f - vec2f(1.0, 0.0));
  let vc = dot(gc, f - vec2f(0.0, 1.0));
  let vd = dot(gd, f - vec2f(1.0, 1.0));
  let v = va + u.x * (vb - va) + u.y * (vc - va) + u.x * u.y * (va - vb - vc + vd);
  let d = ga + u.x * (gb - ga) + u.y * (gc - ga) + u.x * u.y * (ga - gb - gc + gd) + du * (u.yx * (va - vb - vc + vd) + vec2f(vb, vc) - va);
  return vec3f(v, d);
}

// relief of wavelength ``base`` (m) and height ``amp`` (m) and finer octaves, as a tilt of the normal;
// octaves smaller than a few pixels are left out so the ground doesn't shimmer
fn relief(p: vec2f, px: f32, base: f32, amp: f32, octaves: i32) -> vec3f {
  var g = vec2f(0.0);
  var v = 0.0;
  var w = base;
  var a = amp;
  for (var o = 0; o < octaves; o++) {
    let fade = smoothstep(2.5 * px, 6.0 * px, w);
    if (fade <= 0.0) { break; }
    let nd = noised(p / w + vec2f(f32(o) * 17.3, f32(o) * 9.1));
    v += nd.x * a * fade;
    g += nd.yz * (a / w) * fade;
    w *= 0.5;
    a *= 0.48;
  }
  return vec3f(v, g);
}

// a cubic B-spline lookup made of four bilinear taps: smooth, so thresholds on it give round
// contours instead of the diamonds and steps a plain bilinear lookup leaves
fn smoothSample(t: texture_2d<f32>, uv: vec2f) -> vec4f {
  let size = vec2f(textureDimensions(t));
  let x = uv * size - 0.5;
  let i = floor(x);
  let f = x - i;
  let w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
  let w1 = (4.0 - 6.0 * f * f + 3.0 * f * f * f) / 6.0;
  let w2 = (1.0 + 3.0 * f + 3.0 * f * f - 3.0 * f * f * f) / 6.0;
  let w3 = f * f * f / 6.0;
  let g0 = w0 + w1;
  let g1 = w2 + w3;
  let p0 = (i - 1.0 + w1 / g0 + 0.5) / size;
  let p1 = (i + 1.0 + w3 / g1 + 0.5) / size;
  let a = textureSampleLevel(t, samp, vec2f(p0.x, p0.y), 0.0);
  let b = textureSampleLevel(t, samp, vec2f(p1.x, p0.y), 0.0);
  let c = textureSampleLevel(t, samp, vec2f(p0.x, p1.y), 0.0);
  let d = textureSampleLevel(t, samp, vec2f(p1.x, p1.y), 0.0);
  return g0.y * (g0.x * a + g1.x * b) + g1.y * (g0.x * c + g1.x * d);
}

fn tilt(n: vec3f, g: vec2f) -> vec3f {
  return normalize(n - vec3f(g.x, 0.0, g.y) * n.y);
}

// ------------------------------------------------------------------ sky and haze

fn lutUV(d: vec3f) -> vec2f {
  let s = normalize(cam.sunDir.xz + vec2f(1e-6, 0.0));
  let h = d.xz;
  let hl = length(h);
  var c = 1.0;
  if (hl > 1e-5) { c = clamp(dot(h / hl, s), -1.0, 1.0); }
  let u = acos(c) / PI;
  let el = asin(clamp(d.y, -1.0, 1.0));
  let e = clamp(el / (PI * 0.5), -1.0, 1.0);
  let v = 0.5 + 0.5 * sign(e) * sqrt(abs(e));
  return vec2f(u, v);
}

fn skyRadiance(d: vec3f) -> vec3f {
  return textureSampleLevel(skyLut, samp, lutUV(d), 0.0).rgb;
}

fn opticalDepth(h1: f32, h2: f32, dist: f32, H: f32) -> f32 {
  let a = exp(-max(h1, -500.0) / H);
  let b = exp(-max(h2, -500.0) / H);
  let dh = h2 - h1;
  if (abs(dh) < 1.0) { return dist * a; }
  return dist * H * (a - b) / dh;
}

// the haze between the eye and a point: what gets through, plus the sky's light scattered in
fn aerial(col: vec3f, p: vec3f) -> vec3f {
  let e = cam.eye.xyz;
  let dist = distance(p, e);
  let odR = opticalDepth(e.y, p.y, dist, H_R);
  let odM = opticalDepth(e.y, p.y, dist, H_M);
  let T = exp(-(BETA_R * odR + vec3f(BETA_M * 1.1 * odM)));
  let d = (p - e) / max(dist, 1.0);
  let horizon = skyRadiance(normalize(vec3f(d.x, max(d.y, 0.02), d.z)));
  return col * T + horizon * (1.0 - T);
}

fn aces(x: vec3f) -> vec3f {
  let a = x * (2.51 * x + 0.03);
  let b = x * (2.43 * x + 0.59) + 0.14;
  return clamp(a / b, vec3f(0.0), vec3f(1.0));
}

fn finish(col: vec3f) -> vec3f {
  let t = aces(col * cam.sunDir.w);
  return pow(t, vec3f(1.0 / 2.2));
}

// ------------------------------------------------------------------ light

// one of the sun's views at ``p``: x the share of the sun reaching it, y how far inside the view the
// point is (1 well inside, falling to 0 at the edge, where the next view takes over)
fn cascadeShadow(k: i32, p: vec3f, ng: vec3f, ndl: f32, reach: f32) -> vec2f {
  let texel = cam.shadowTexel[k];
  // look up a little off the surface, along its own (unrippled) normal, further where the sun grazes it
  let q = cam.lights[k] * vec4f(p + ng * texel * (1.0 + 2.0 * (1.0 - ndl)), 1.0);
  let uv = q.xy * vec2f(0.5, -0.5) + vec2f(0.5);
  let edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
  if (edge <= 0.0 || q.z > 1.0) { return vec2f(1.0, 0.0); }
  let ts = 1.0 / vec2f(textureDimensions(shadowMap).xy);
  let z = q.z - cam.shadowBias[k] - reach * cam.params.w;
  // sixteen filtered taps a texel apart: a smooth edge about four texels wide
  var s = 0.0;
  for (var y = 0; y < 4; y++) {
    for (var x = 0; x < 4; x++) {
      s += textureSampleCompareLevel(shadowMap, shadowSamp, uv + (vec2f(f32(x), f32(y)) - 1.5) * ts, k, z);
    }
  }
  return vec2f(s / 16.0, smoothstep(0.0, 0.05, edge));
}

// the share of the sun reaching ``p`` on ground whose own normal is ``ng``, drawn as a mesh of ``cell``
// meters: from the finest of the sun's views that holds it, blended into the next near its edge; lit
// beyond the last.
// Where the sun grazes the ground, the mesh's flat triangles shade their neighbors in the sun's views
// though the smooth ground they stand for is lit: along a ridge's sunlit edge that prints a saw-tooth
// of the triangles. There, anything nearer than about a cell and a half along the ray to the sun is
// let through; the ground turning from the sun is darkened by its own slope anyway.
fn shadowAt(p: vec3f, ng: vec3f, cell: f32) -> f32 {
  if (cam.camFwd.w < 0.5) { return 1.0; }
  let ndl = clamp(dot(ng, normalize(cam.sunDir.xyz)), 0.0, 1.0);
  let reach = 1.5 * cell * (1.0 - smoothstep(0.05, 0.4, ndl));
  var lit = 0.0;
  var left = 1.0; // the share of the answer still to be found
  let count = i32(cam.params.z);
  for (var k = 0; k < count; k++) {
    let c = cascadeShadow(k, p, ng, ndl, reach);
    lit += left * c.y * c.x;
    left *= 1.0 - c.y;
    if (left <= 0.0) { break; }
  }
  return lit + left;
}

// light leaving a surface of ``albedo`` with normal ``n``; ``ao`` darkens the sky and the snow's bounce;
// ``sh`` is the share of the sun reaching it
fn shadeSurface(albedo: vec3f, n: vec3f, p: vec3f, ao: f32, sheen: f32, wrap: f32, sh: f32) -> vec3f {
  let L = normalize(cam.sunDir.xyz);
  let ndl = clamp((dot(n, L) + wrap) / (1.0 + wrap), 0.0, 1.0);
  let sky = cam.skyUp.rgb * (0.62 + 0.38 * n.y) * ao;
  // light thrown back by the snow around about onto ground that faces away from the sky
  let ground = (cam.sunColor.rgb * max(L.y, 0.0) + cam.skyUp.rgb) * 0.75;
  let bounce = ground * (0.5 - 0.5 * n.y) * 0.5 * ao;
  let around = cam.sunColor.rgb * max(L.y, 0.0) * 0.07 * ao;
  var c = albedo / PI * (cam.sunColor.rgb * ndl * sh + sky + bounce + around);
  if (sheen > 0.0) {
    // a soft sheen toward the sun at low angles, as on old snow
    let V = normalize(cam.eye.xyz - p);
    let Hh = normalize(L + V);
    let ndh = max(dot(n, Hh), 0.0);
    let fres = 0.04 + 0.96 * pow(1.0 - max(dot(V, Hh), 0.0), 5.0);
    let spec = pow(ndh, 40.0) * fres * sheen;
    c += cam.sunColor.rgb * spec * sh * max(dot(n, L), 0.0) * 0.25;
  }
  return c;
}

// ------------------------------------------------------------------ vertices

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) world: vec3f,
  @location(1) n: vec3f,
  @location(2) flowH: f32,
  @location(3) lift: f32, // how far a skirt has dropped this point: it's lit as the ground above it
  @location(4) cell: f32, // the overview's cell (m) where the point was drawn, for its shadow lookup
}

// Finer ground covers coarser: wherever a finer surface is drawn, the coarser one under it is pushed
// far down, out of sight. The finer one shows, the coarser casts no shadow on it, and as the coarser
// stays whole there's no seam between them to see through. Only points at least ``margin`` inside the
// finer surface are pushed, so every triangle that moves lies wholly under the finer one, clear of its
// skirt (its outermost cell, which drops away).
const PUSH: f32 = 300.0;

// how far (m) the point (x, z) is inside a grid's outermost points (negative outside)
fn insideBy(x: f32, z: f32, u0: f32, v0: f32, dx: f32, nx: u32, ny: u32) -> f32 {
  let ax = u0 + 0.5 * dx;
  let az = v0 + 0.5 * dx;
  let bx = u0 + (f32(nx) - 0.5) * dx;
  let bz = v0 + (f32(ny) - 0.5) * dx;
  return min(min(x - ax, bx - x), min(z - az, bz - z));
}

// under the run's window, or under the 10 m ground streamed around the camera, by ``cell`` and two of its cells
fn coveredRun(x: f32, z: f32, cell: f32) -> bool {
  return (sc.flags & 4u) != 0u && insideBy(x, z, sc.wU0, sc.wV0, sc.wDx, sc.wNx, sc.wNy) >= cell + 2.0 * sc.wDx;
}

fn coveredNear(x: f32, z: f32, cell: f32) -> bool {
  return (sc.flags & 128u) != 0u && insideBy(x, z, sc.near.x, sc.near.y, sc.near.z, sc.nearN.x, sc.nearN.y) >= cell + 2.0 * sc.near.z;
}

fn overviewPoint(vi: u32) -> vec3f {
  let a = vi % sc.meshW;
  let b = vi / sc.meshW;
  let tx = min(a * sc.ovStep, sc.ovNx - 1u);
  let ty = min(b * sc.ovStep, sc.ovNy - 1u);
  var p = vec3f((f32(tx) + 0.5) * sc.ovDx, textureLoad(ovH, vec2u(tx, ty), 0).r, (f32(ty) + 0.5) * sc.ovDx);
  let cell = sc.ovDx * f32(sc.ovStep);
  if (coveredNear(p.x, p.z, cell) || coveredRun(p.x, p.z, cell)) { p.y -= PUSH; }
  return p;
}

@vertex
fn vsOverview(@builtin(vertex_index) vi: u32) -> VSOut {
  let w = overviewPoint(vi);
  var o: VSOut;
  o.pos = cam.viewProj * vec4f(w, 1.0);
  o.world = w;
  o.n = vec3f(0.0);
  o.flowH = 0.0;
  o.lift = 0.0;
  o.cell = sc.ovDx * f32(sc.ovStep);
  return o;
}

// The overview in blocks of OV_BLOCK cells (render.ts, the blocks speed-up): one instance a block,
// drawn every ``step`` cells. Each holds its first column and row, its step, and its neighbors' steps
// (log2, 8 bits each: north, south, west, east). Its edge points on a side whose neighbor is coarser
// lie on that neighbor's edge, so blocks of different steps meet without a crack. For the sun's views,
// bits 16 and up of ``step`` give the view.
struct OvBlock { c0: u32, r0: u32, step: u32, nb: u32 }
@group(0) @binding(11) var<storage, read> ovBlocks: array<OvBlock>;
const OV_BLOCK: u32 = 64u;

fn ovHeight(x: u32, y: u32) -> f32 {
  return textureLoad(ovH, vec2u(min(x, sc.ovNx - 1u), min(y, sc.ovNy - 1u)), 0).r;
}

// xyz: the point; w: the block's cell (m)
fn overviewBlockPoint(vi: u32, ii: u32) -> vec4f {
  let B = ovBlocks[ii];
  let s = B.step & 0xffffu;
  let n = OV_BLOCK / s + 1u;
  let a = vi % n;
  let b = vi / n;
  let txr = B.c0 + a * s;
  let tyr = B.r0 + b * s;
  let tx = min(txr, sc.ovNx - 1u);
  let ty = min(tyr, sc.ovNy - 1u);
  var h = textureLoad(ovH, vec2u(tx, ty), 0).r;
  let sN = 1u << (B.nb & 255u);
  let sS = 1u << ((B.nb >> 8u) & 255u);
  let sW = 1u << ((B.nb >> 16u) & 255u);
  let sE = 1u << ((B.nb >> 24u) & 255u);
  var se = 0u;
  var alongX = true;
  if (b == 0u && sN > s) { se = sN; }
  else if (b == n - 1u && sS > s) { se = sS; }
  else if (a == 0u && sW > s) { se = sW; alongX = false; }
  else if (a == n - 1u && sE > s) { se = sE; alongX = false; }
  if (se > 0u) {
    if (alongX) {
      let t0 = (txr / se) * se;
      let x0 = min(t0, sc.ovNx - 1u);
      let x1 = min(t0 + se, sc.ovNx - 1u);
      let f = select(0.0, f32(tx - x0) / f32(max(x1 - x0, 1u)), x1 > x0);
      h = mix(ovHeight(x0, ty), ovHeight(x1, ty), f);
    } else {
      let t0 = (tyr / se) * se;
      let y0 = min(t0, sc.ovNy - 1u);
      let y1 = min(t0 + se, sc.ovNy - 1u);
      let f = select(0.0, f32(ty - y0) / f32(max(y1 - y0, 1u)), y1 > y0);
      h = mix(ovHeight(tx, y0), ovHeight(tx, y1), f);
    }
  }
  var p = vec3f((f32(tx) + 0.5) * sc.ovDx, h, (f32(ty) + 0.5) * sc.ovDx);
  let cell = sc.ovDx * f32(s);
  if (coveredNear(p.x, p.z, cell) || coveredRun(p.x, p.z, cell)) { p.y -= PUSH; }
  return vec4f(p, cell);
}

@vertex
fn vsOverviewBlocks(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VSOut {
  let w = overviewBlockPoint(vi, ii);
  var o: VSOut;
  o.pos = cam.viewProj * vec4f(w.xyz, 1.0);
  o.world = w.xyz;
  o.n = vec3f(0.0);
  o.flowH = 0.0;
  o.lift = 0.0;
  o.cell = w.w;
  return o;
}

@vertex
fn vsOverviewBlocksShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let k = ovBlocks[ii].step >> 16u;
  return cam.lights[k] * vec4f(overviewBlockPoint(vi, ii).xyz, 1.0);
}

fn farHeight(c: i32, r: i32) -> f32 {
  let n = i32(sc.far.w);
  return textureLoad(farH, vec2i(clamp(c, 0, n - 1), clamp(r, 0, n - 1)), 0).r;
}

@vertex
fn vsFar(@builtin(vertex_index) vi: u32) -> VSOut {
  let n = u32(sc.far.w);
  let c = i32(vi % n);
  let r = i32(vi / n);
  let dx = sc.far.z;
  // a few meters down, so the finer grid wins where the two overlap
  let h = farHeight(c, r) - 8.0;
  let w = vec3f(sc.far.x + (f32(c) + 0.5) * dx, h, sc.far.y + (f32(r) + 0.5) * dx);
  let gx = (farHeight(c + 1, r) - farHeight(c - 1, r)) / (2.0 * dx);
  let gz = (farHeight(c, r + 1) - farHeight(c, r - 1)) / (2.0 * dx);
  var o: VSOut;
  o.pos = cam.viewProj * vec4f(w, 1.0);
  o.world = w;
  o.n = normalize(vec3f(-gx, 1.0, -gz));
  o.flowH = 0.0;
  o.lift = 0.0;
  return o;
}

// the sun's views: drawn once for each, the view's number given as the instance
@vertex
fn vsOverviewShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> @builtin(position) vec4f {
  return cam.lights[k] * vec4f(overviewPoint(vi), 1.0);
}

fn gridHeight(t: texture_2d<f32>, c: i32, r: i32, nx: u32, ny: u32) -> f32 {
  return textureLoad(t, vec2i(clamp(c, 0, i32(nx) - 1), clamp(r, 0, i32(ny) - 1)), 0).r;
}

fn flowCell(c: i32, r: i32) -> f32 {
  let cc = clamp(c, 0, i32(sc.wNx) - 1);
  let rr = clamp(r, 0, i32(sc.wNy) - 1);
  return FU[rr * i32(sc.wNx) + cc].x;
}

// the flow's thickness at point (c, r) of the run's window as drawn: the solver's own cell, or
// between its cells where the window is drawn finer
fn flowDepth(c: i32, r: i32) -> f32 {
  if ((sc.flags & 2u) == 0u || cam.params.x < 0.5 || sc.colorMode != 0u) { return 0.0; }
  let k = max(1.0, sc.patchUp);
  if (k < 1.5) { return flowCell(c, r); }
  let fx = f32(c) / k;
  let fz = f32(r) / k;
  let c0 = i32(floor(fx));
  let r0 = i32(floor(fz));
  let tx = fx - f32(c0);
  let tz = fz - f32(r0);
  return mix(mix(flowCell(c0, r0), flowCell(c0 + 1, r0), tx), mix(flowCell(c0, r0 + 1), flowCell(c0 + 1, r0 + 1), tx), tz);
}

struct PatchVert { w: vec3f, n: vec3f, h: f32, skirt: f32 }

// one vertex of a grid drawn quad by quad (six vertices a quad); ``flow`` raises it by the run's snow.
// Its normal is taken over ``ns`` cells each way: a grid drawn finer than its data keeps the slopes of
// the data (a finer, smoothed grid steepens small steps, which would turn them to rock).
fn gridVertex(vi: u32, t: texture_2d<f32>, u0: f32, v0: f32, dx: f32, nx: u32, ny: u32, flow: bool, ns: i32) -> PatchVert {
  let q = vi / 6u;
  let k = vi % 6u;
  let qw = nx - 1u;
  let qc = q % qw;
  let qr = q / qw;
  // split the quad along whichever diagonal joins the closer heights, so ridges and cliff tops
  // follow the terrain instead of zig-zagging across it
  let h00 = gridHeight(t, i32(qc), i32(qr), nx, ny);
  let h11 = gridHeight(t, i32(qc) + 1, i32(qr) + 1, nx, ny);
  let h10 = gridHeight(t, i32(qc) + 1, i32(qr), nx, ny);
  let h01 = gridHeight(t, i32(qc), i32(qr) + 1, nx, ny);
  var dc = array<u32, 6>(0u, 0u, 1u, 1u, 0u, 1u);
  var dr = array<u32, 6>(0u, 1u, 0u, 0u, 1u, 1u);
  if (abs(h00 - h11) < abs(h10 - h01)) {
    dc = array<u32, 6>(0u, 0u, 1u, 0u, 1u, 1u);
    dr = array<u32, 6>(0u, 1u, 1u, 0u, 1u, 0u);
  }
  let c = qc + dc[k];
  let r = qr + dr[k];
  let ci = i32(c);
  let ri = i32(r);
  var fd = 0.0;
  var fe = 0.0;
  var fw = 0.0;
  var fs = 0.0;
  var fn_ = 0.0;
  if (flow) {
    fd = flowDepth(ci, ri);
    fe = flowDepth(ci + ns, ri);
    fw = flowDepth(ci - ns, ri);
    fs = flowDepth(ci, ri + ns);
    fn_ = flowDepth(ci, ri - ns);
  }
  var h = gridHeight(t, ci, ri, nx, ny) + fd;
  let span = 2.0 * f32(ns) * dx;
  let gx = (gridHeight(t, ci + ns, ri, nx, ny) + fe - gridHeight(t, ci - ns, ri, nx, ny) - fw) / span;
  let gz = (gridHeight(t, ci, ri + ns, nx, ny) + fs - gridHeight(t, ci, ri - ns, nx, ny) - fn_) / span;
  var skirt = 0.0;
  if (c == 0u || r == 0u || c == nx - 1u || r == ny - 1u) {
    skirt = 40.0; // a skirt hides the seam with the coarser ground around it
  }
  var o: PatchVert;
  o.w = vec3f(u0 + (f32(c) + 0.5) * dx, h - skirt, v0 + (f32(r) + 0.5) * dx);
  o.n = normalize(vec3f(-gx, 1.0, -gz));
  o.h = fd;
  o.skirt = skirt;
  return o;
}

// the run's window as drawn: the solver's grid, or twice as fine through a smooth surface (the
// renderer's ``finer``), its normals still taken over the solver's cell each way
fn patchVertex(vi: u32) -> PatchVert {
  let k = max(1.0, sc.patchUp);
  let u0 = sc.wU0 + (k - 1.0) * sc.wDx * 0.25;
  let v0 = sc.wV0 + (k - 1.0) * sc.wDx * 0.25;
  let nx = u32(f32(sc.wNx - 1u) * k) + 1u;
  let ny = u32(f32(sc.wNy - 1u) * k) + 1u;
  return gridVertex(vi, patchH, u0, v0, sc.wDx / k, nx, ny, true, i32(k));
}

fn nearVertex(vi: u32) -> PatchVert {
  var v = gridVertex(vi, nearH, sc.near.x, sc.near.y, sc.near.z, sc.nearN.x, sc.nearN.y, false, max(1, i32(sc.nearN.z)));
  if (coveredRun(v.w.x, v.w.z, sc.near.z)) { v.w.y -= PUSH; }
  return v;
}

@vertex
fn vsPatch(@builtin(vertex_index) vi: u32) -> VSOut {
  let v = patchVertex(vi);
  var o: VSOut;
  o.pos = cam.viewProj * vec4f(v.w, 1.0);
  o.world = v.w;
  o.n = v.n;
  o.flowH = v.h;
  o.lift = v.skirt;
  return o;
}

@vertex
fn vsNear(@builtin(vertex_index) vi: u32) -> VSOut {
  let v = nearVertex(vi);
  var o: VSOut;
  o.pos = cam.viewProj * vec4f(v.w, 1.0);
  o.world = v.w;
  o.n = v.n;
  o.flowH = 0.0;
  o.lift = v.skirt;
  return o;
}

@vertex
fn vsNearShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> @builtin(position) vec4f {
  return cam.lights[k] * vec4f(nearVertex(vi).w, 1.0);
}

@vertex
fn vsPatchShadow(@builtin(vertex_index) vi: u32, @builtin(instance_index) k: u32) -> @builtin(position) vec4f {
  return cam.lights[k] * vec4f(patchVertex(vi).w, 1.0);
}

// ------------------------------------------------------------------ the ground

fn label(c: i32, r: i32) -> u32 {
  if (c < 0 || r < 0 || c >= i32(sc.labNx) || r >= i32(sc.labNy)) { return 0u; }
  return textureLoad(labTex, vec2i(c, r), 0).r;
}

fn flowAt(c: i32, r: i32) -> vec4f {
  if (c < 0 || r < 0 || c >= i32(sc.wNx) || r >= i32(sc.wNy)) { return vec4f(0.0); }
  return FU[r * i32(sc.wNx) + c];
}

fn peakAt(c: i32, r: i32) -> vec4f {
  if (c < 0 || r < 0 || c >= i32(sc.wNx) || r >= i32(sc.wNy)) { return vec4f(0.0); }
  return FPK[r * i32(sc.wNx) + c];
}

// speed: light blue, then indigo, then magenta (the scientific views; no danger-scale colors)
fn ramp(t: f32) -> vec3f {
  let x = clamp(t, 0.0, 1.0);
  let c0 = vec3f(0.30, 0.62, 0.98);
  let c1 = vec3f(0.22, 0.30, 0.92);
  let c2 = vec3f(0.42, 0.14, 0.82);
  let c3 = vec3f(0.80, 0.12, 0.66);
  if (x < 0.33) { return mix(c0, c1, x / 0.33); }
  if (x < 0.66) { return mix(c1, c2, (x - 0.33) / 0.33); }
  return mix(c2, c3, (x - 0.66) / 0.34);
}

fn depthRamp(t: f32) -> vec3f {
  let x = clamp(t, 0.0, 1.0);
  return mix(vec3f(0.42, 0.66, 0.98), vec3f(0.06, 0.10, 0.42), sqrt(x));
}

// everything about one point of ground; ``nMacro`` is the surface's own normal, ``px`` meters per pixel
fn ground(world: vec3f, nMacro: vec3f, px: f32, ph: f32, aoIn: f32, flowHv: f32, cell: f32) -> vec3f {
  let realistic = cam.params.x > 0.5;
  let p = world.xz;
  let h = world.y;
  let ao = aoIn;
  let slope = degrees(acos(clamp(nMacro.y, -1.0, 1.0)));
  // what covers the ground: snow where it holds, rock where it's too steep, forest where the map has trees
  let big = noised(p / 90.0).x;
  let snowHold = 1.0 - smoothstep(44.0, 58.0, slope + big * 9.0);
  let snowAlt = smoothstep(620.0, 1050.0, h + big * 140.0);
  let snow = snowHold * snowAlt;
  var cover = 0.0;
  var treeH = 0.0;
  let inGrid = p.x >= 0.0 && p.y >= 0.0 && p.x < f32(sc.ovNx) * sc.ovDx && p.y < f32(sc.ovNy) * sc.ovDx;
  if ((sc.flags & 64u) != 0u && inGrid) {
    let lc = smoothSample(landTex, vec2f(p.x / (f32(sc.ovNx) * sc.ovDx), p.y / (f32(sc.ovNy) * sc.ovDx)));
    cover = lc.r;
    treeH = lc.g * 50.0;
  } else if ((sc.flags & 64u) != 0u) {
    // beyond the land-cover map: the Cascades' forest up to its treeline, from the height alone
    cover = 1.0 - smoothstep(1350.0, 1750.0, h + big * 150.0);
    treeH = 25.0;
  }
  let forest = smoothstep(0.15, 0.7, cover) * smoothstep(2.0, 9.0, treeH);

  // relief finer than the terrain: undulating snow, broken rock, tree crowns. With flag 512 (the noise
  // speed-up) each layer's noise is worked out only where the layer has any weight at all (deep snow
  // has no rock showing, bare rock no snow, open ground no forest), and the scientific look, which uses
  // none of it, skips it. Only rounding is left to tell: a few pixels in a view differ by one level.
  let fullNoise = (sc.flags & 512u) == 0u;
  let SKIP_W = 0.0;
  let wSnow = snow * (1.0 - forest);
  let wRock = (1.0 - snow) * (1.0 - forest);
  var rSnow = vec3f(0.0);
  if (fullNoise || (realistic && wSnow > SKIP_W)) { rSnow = relief(p, px, 30.0, 1.1, 5); }
  let steep = smoothstep(0.55, 0.25, nMacro.y); // 0 on gentle ground, 1 on cliffs
  var rRock0 = vec3f(0.0);
  if (fullNoise || (realistic && wRock > SKIP_W)) { rRock0 = relief(p + vec2f(311.0, 97.0), px, 18.0, 2.6, 6); }
  let rRock = vec3f(rRock0.x, rRock0.yz * (1.0 - steep));
  var rTree = vec3f(0.0);
  if (fullNoise || (realistic && forest > SKIP_W)) { rTree = relief(p + vec2f(57.0, 913.0), px, 9.0, 3.0, 3); }
  var g = rSnow.yz * snow + rRock.yz * (1.0 - snow) * 0.9;
  g = mix(g, rTree.yz, forest);
  var n = nMacro;
  if (realistic) { n = tilt(nMacro, g); }

  // colors, in linear light
  let snowAlb = vec3f(0.86, 0.89, 0.93) * (0.97 + 0.03 * rSnow.x);
  // rock tone from three projections, weighted by which way the face looks
  let wts = pow(abs(nMacro), vec3f(3.0));
  let wsum = wts.x + wts.y + wts.z;
  // (each projection only where it and the rock have any weight, with flag 512)
  var tx = 0.0;
  var ty = 0.0;
  var tz = 0.0;
  if (fullNoise || (realistic && wRock > SKIP_W)) {
    if (fullNoise || wts.x > SKIP_W * wsum) { tx = relief(vec2f(world.z, world.y) * vec2f(1.0, 1.6) + vec2f(29.0, 401.0), px, 40.0, 1.0, 4).x; }
    if (fullNoise || wts.y > SKIP_W * wsum) { ty = relief(p + vec2f(29.0, 401.0), px, 40.0, 1.0, 4).x; }
    if (fullNoise || wts.z > SKIP_W * wsum) { tz = relief(vec2f(world.x, world.y) * vec2f(1.0, 1.6) + vec2f(71.0, 19.0), px, 40.0, 1.0, 4).x; }
  }
  let rockTone = 0.5 + 0.5 * (tx * wts.x + ty * wts.y + tz * wts.z) / wsum;
  let rockAlb = mix(vec3f(0.085, 0.080, 0.074), vec3f(0.20, 0.18, 0.16), clamp(rockTone, 0.0, 1.0));
  // a winter forest: dark crowns with snow caught in them, more of it higher up
  let crown = clamp(0.5 + rTree.x * 0.35, 0.0, 1.0);
  let dust = (0.18 + 0.32 * smoothstep(1000.0, 1700.0, h)) * smoothstep(0.35, 0.8, crown);
  let treeAlb = mix(vec3f(0.022, 0.034, 0.026), vec3f(0.62, 0.65, 0.68), dust);
  var alb = mix(rockAlb, snowAlb, snow);
  alb = mix(alb, treeAlb, forest);
  var sheen = snow * (1.0 - forest);
  var wrap = 0.08 * snow;

  // the scientific look: a plain gray and white ground under the colors
  if (!realistic) {
    alb = mix(vec3f(0.30, 0.31, 0.30), vec3f(0.80, 0.82, 0.85), snow);
    sheen = 0.0;
    wrap = 0.0;
  }

  // release areas: a tint where to tap (until a run starts in the realistic look), an outline on the
  // one in play. Each is blended from the four nearest 10 m cells, so its edge is a smooth curve
  // drawn about a pixel wide, not a staircase of cells.
  var tint = vec3f(0.0);
  var tintA = 0.0;
  var edge = vec3f(0.0);
  var edgeA = 0.0;
  if ((sc.flags & 1u) != 0u) {
    let fx = p.x / sc.labDx - 0.5;
    let fz = p.y / sc.labDx - 0.5;
    let c0 = i32(floor(fx));
    let r0 = i32(floor(fz));
    let tx = fx - f32(c0);
    let tz = fz - f32(r0);
    let l00 = label(c0, r0);
    let l10 = label(c0 + 1, r0);
    let l01 = label(c0, r0 + 1);
    let l11 = label(c0 + 1, r0 + 1);
    let wt = vec4f((1.0 - tx) * (1.0 - tz), tx * (1.0 - tz), (1.0 - tx) * tz, tx * tz);
    let anyA = dot(wt, vec4f(select(0.0, 1.0, l00 != 0u), select(0.0, 1.0, l10 != 0u), select(0.0, 1.0, l01 != 0u), select(0.0, 1.0, l11 != 0u)));
    let selA = dot(wt, vec4f(select(0.0, 1.0, l00 == sc.selected), select(0.0, 1.0, l10 == sc.selected), select(0.0, 1.0, l01 == sc.selected), select(0.0, 1.0, l11 == sc.selected)));
    let hovA = dot(wt, vec4f(select(0.0, 1.0, l00 == sc.hover), select(0.0, 1.0, l10 == sc.hover), select(0.0, 1.0, l01 == sc.hover), select(0.0, 1.0, l11 == sc.hover)));
    // a pixel's width, in the units the blend changes by across a cell (narrower for the outlines)
    let aa = clamp(px / sc.labDx, 0.04, 0.5);
    let aaE = min(aa, 0.25);
    // an outline only where the four cells around the point aren't all in or all out
    let nSel = select(0u, 1u, l00 == sc.selected) + select(0u, 1u, l10 == sc.selected) + select(0u, 1u, l01 == sc.selected) + select(0u, 1u, l11 == sc.selected);
    let nHov = select(0u, 1u, l00 == sc.hover) + select(0u, 1u, l10 == sc.hover) + select(0u, 1u, l01 == sc.hover) + select(0u, 1u, l11 == sc.hover);
    let inAny = smoothstep(0.5 - aa, 0.5 + aa, anyA);
    if (cam.params.y > 0.5) {
      // a hint where to tap from afar; it fades away close up, where it would only mottle the snow
      let far = select(1.0, smoothstep(3.0, 22.0, px), realistic);
      tintA = mix(0.22, 0.45, smoothstep(6.0, 40.0, px)) * inAny * far;
      tint = vec3f(0.22, 0.42, 1.0);
    }
    if (sc.hover != 0u) {
      let inHov = smoothstep(0.5 - aa, 0.5 + aa, hovA);
      tint = mix(tint, vec3f(0.40, 0.50, 0.92), inHov);
      tintA = max(tintA, 0.34 * inHov);
      let band = select(0.0, 1.0 - smoothstep(aaE * 0.6, aaE * 2.2, abs(hovA - 0.5)), nHov > 0u && nHov < 4u);
      edge = vec3f(0.22, 0.32, 0.78);
      edgeA = 0.6 * band * (1.0 - smoothstep(9.0, 20.0, px));
    }
    if (sc.selected != 0u) {
      let inSel = smoothstep(0.5 - aa, 0.5 + aa, selA);
      if (cam.params.y > 0.5) {
        tint = mix(tint, vec3f(0.55, 0.42, 0.95), inSel);
        tintA = max(tintA, 0.28 * inSel);
      }
      let band = select(0.0, 1.0 - smoothstep(aaE * 0.6, aaE * 2.2, abs(selA - 0.5)), nSel > 0u && nSel < 4u);
      let sa = select(0.8, 0.4, realistic) * band;
      if (sa > edgeA) {
        edge = vec3f(0.36, 0.16, 0.78);
        edgeA = sa;
      }
    }
  }

  // the flow, its track and its deposit
  var flowA = 0.0;
  var flowAlb = vec3f(0.0);
  var flowSci = false;
  var trackA = 0.0;
  if ((sc.flags & 2u) != 0u) {
    let fx = (p.x - sc.wU0) / sc.wDx - 0.5;
    let fz = (p.y - sc.wV0) / sc.wDx - 0.5;
    let c0 = i32(floor(fx));
    let r0 = i32(floor(fz));
    let tx = fx - f32(c0);
    let tz = fz - f32(r0);
    let s = mix(mix(flowAt(c0, r0), flowAt(c0 + 1, r0), tx), mix(flowAt(c0, r0 + 1), flowAt(c0 + 1, r0 + 1), tx), tz);
    let pk = mix(mix(peakAt(c0, r0), peakAt(c0 + 1, r0), tx), mix(peakAt(c0, r0 + 1), peakAt(c0 + 1, r0 + 1), tx), tz);
    let hh = s.x;
    let vel = s.yz / max(hh, 0.05);
    let speed = length(vel);
    if ((sc.flags & 32u) != 0u && pk.x >= 0.1) { trackA = smoothstep(0.1, 0.4, pk.x); }
    if (hh > 0.01) {
      if (!realistic || sc.colorMode != 0u) {
        flowSci = true;
        flowA = smoothstep(0.01, 0.4, hh) * 0.95;
        if ((sc.flags & 8u) != 0u || sc.colorMode == 2u) {
          flowAlb = depthRamp(hh / 3.0);
        } else {
          flowAlb = ramp(speed / 40.0);
        }
      } else {
        flowA = smoothstep(0.02, 0.22, hh);
        if ((sc.flags & 8u) != 0u) {
          // debris at rest: lumps a meter or two across, deeper where it's thicker
          let lumps = relief(p + vec2f(7.0, 3.0), px * 0.35, 7.0, 0.9 * clamp(hh, 0.25, 2.0), 4);
          n = tilt(n, lumps.yz * 1.5);
          // blocks of debris shade one another: darker and grayer than the snowpack around them
          flowAlb = vec3f(0.50, 0.54, 0.62) * (0.84 + 0.2 * lumps.x);
        } else {
          // moving snow: churning texture carried along by the flow (two phases, blended so it never jumps)
          let T = 1.6;
          let ph1 = fract(sc.simT / T);
          let ph2 = fract(sc.simT / T + 0.5);
          let wgt = abs(1.0 - 2.0 * ph1);
          let a1 = relief(p - vel * ph1 * T, px * 0.35, 11.0, 1.4, 4);
          let a2 = relief(p - vel * ph2 * T + vec2f(13.0, 29.0), px * 0.35, 11.0, 1.4, 4);
          // each phase fades out as it jumps back (phase 1 at ph1 = 0, phase 2 at ph1 = 0.5)
          let churn = mix(a1, a2, wgt);
          let k = clamp(speed / 18.0, 0.25, 1.0);
          n = tilt(normalize(mix(n, vec3f(0.0, 1.0, 0.0), 0.3)), churn.yz * 1.6 * k);
          // churned snow is rougher than the snowpack and shades itself: grayer, darker at its thin edges
          let rim = 1.0 - smoothstep(0.08, 0.7, hh);
          flowAlb = vec3f(0.64, 0.68, 0.76) * (0.9 + 0.16 * churn.x) * (1.0 - 0.3 * rim);
        }
      }
    }
  }

  // the track: snow scoured and dirtied along the fall line
  if (realistic && trackA > 0.0 && sc.colorMode == 0u) {
    let fall = normalize(vec2f(nMacro.x, nMacro.z) + vec2f(1e-5, 0.0));
    let along = dot(p, fall);
    let across = dot(p, vec2f(-fall.y, fall.x));
    let streak = noised(vec2f(along / 70.0, across / 7.0)).x * 0.6 + noised(vec2f(along / 25.0, across / 2.5)).x * 0.4;
    alb = mix(alb, alb * vec3f(0.60, 0.63, 0.70) * (0.88 + 0.22 * streak), trackA * 0.92);
  }

  // the sun's share, looked up once, along the surface's own normal (the ripples would fray the edges)
  let sun = shadowAt(world, nMacro, cell) * cloudShade(world);
  var col: vec3f;
  if (!flowSci) {
    let a = mix(alb, flowAlb, flowA);
    let sh = mix(sheen, 0.3, flowA);
    col = shadeSurface(a, n, world, ao, sh, wrap, sun);
  } else {
    col = shadeSurface(alb, n, world, ao, sheen, wrap, sun);
    let lit = shadeSurface(flowAlb * 0.9, nMacro, world, 1.0, 0.0, 0.2, sun);
    col = mix(col, lit, flowA);
  }
  if (!realistic && trackA > 0.0) {
    let tr = shadeSurface(vec3f(0.52, 0.40, 0.88) * 0.8, nMacro, world, ao, 0.0, 0.0, sun);
    col = mix(col, tr, trackA * 0.3);
  }
  let lightLevel = (cam.sunColor.rgb * max(cam.sunDir.y, 0.1) + cam.skyUp.rgb) / PI;
  if (tintA > 0.0) { col = mix(col, tint * lightLevel * 0.9, tintA); }
  if (edgeA > 0.0) { col = mix(col, edge * lightLevel * 0.7, edgeA); }

  // a height to read against (the Ingraham report's debris toe)
  let inWin = p.x > sc.wU0 && p.y > sc.wV0 && p.x < sc.wU0 + f32(sc.wNx) * sc.wDx && p.y < sc.wV0 + f32(sc.wNy) * sc.wDx;
  if ((sc.flags & 16u) != 0u && inWin) {
    let wz = max(ph, 0.05) * 1.5;
    if (abs(h - flowHv - sc.contourZ) < wz && fract((p.x + p.y) / 24.0) < 0.6) {
      col = vec3f(0.85, 0.20, 0.55) * lightLevel;
    }
  }
  return finish(aerial(col, world));
}

@fragment
fn fsOverview(in: VSOut) -> @location(0) vec4f {
  let px = max(fwidth(in.world.x), fwidth(in.world.z));
  let ph = fwidth(in.world.y);
  let uv = vec2f(in.world.x / (f32(sc.ovNx) * sc.ovDx), in.world.z / (f32(sc.ovNy) * sc.ovDx));
  let nm = smoothSample(ovN, uv);
  return vec4f(ground(in.world, normalize(nm.xyz * 2.0 - 1.0), px, ph, nm.w, 0.0, in.cell), 1.0);
}

@fragment
fn fsNear(in: VSOut) -> @location(0) vec4f {
  // a skirt is lit as the ground above it, so where one shows at the seam it isn't a dark line
  let w = in.world + vec3f(0.0, in.lift, 0.0);
  let px = max(fwidth(w.x), fwidth(w.z));
  let ph = fwidth(w.y);
  let uv = vec2f(w.x / (f32(sc.ovNx) * sc.ovDx), w.z / (f32(sc.ovNy) * sc.ovDx));
  let ao = smoothSample(ovN, uv).w;
  return vec4f(ground(w, normalize(in.n), px, ph, ao, 0.0, sc.near.z), 1.0);
}

@fragment
fn fsPatch(in: VSOut) -> @location(0) vec4f {
  let w = in.world + vec3f(0.0, in.lift, 0.0);
  let px = max(fwidth(w.x), fwidth(w.z));
  let ph = fwidth(w.y);
  let uv = vec2f(w.x / (f32(sc.ovNx) * sc.ovDx), w.z / (f32(sc.ovNy) * sc.ovDx));
  var ao = 1.0;
  if (sc.ovNx > 1u) { ao = smoothSample(ovN, uv).w; }
  return vec4f(ground(w, normalize(in.n), px, ph, ao, in.flowH, sc.wDx), 1.0);
}

@fragment
fn fsFar(in: VSOut) -> @location(0) vec4f {
  let px = max(fwidth(in.world.x), fwidth(in.world.z));
  let ph = fwidth(in.world.y);
  let x1 = f32(sc.ovNx) * sc.ovDx;
  let z1 = f32(sc.ovNy) * sc.ovDx;
  if (sc.ovNx > 1u && in.world.x > 150.0 && in.world.z > 150.0 && in.world.x < x1 - 150.0 && in.world.z < z1 - 150.0) { discard; }
  return vec4f(ground(in.world, normalize(in.n), px, ph, 1.0, 0.0, sc.far.z), 1.0);
}

// ------------------------------------------------------------------ the sky

struct SkyOut {
  @builtin(position) pos: vec4f,
  @location(0) ndc: vec2f,
}

@vertex
fn vsSky(@builtin(vertex_index) vi: u32) -> SkyOut {
  var xy = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: SkyOut;
  o.pos = vec4f(xy[vi], 0.0, 1.0);
  o.ndc = xy[vi];
  return o;
}

@fragment
fn fsSky(in: SkyOut) -> @location(0) vec4f {
  let d = normalize(cam.camFwd.xyz + cam.camRight.xyz * in.ndc.x * cam.camRight.w + cam.camUp.xyz * in.ndc.y * cam.camUp.w);
  var col = skyRadiance(vec3f(d.x, max(d.y, 0.0), d.z));
  // the sun's disc
  let L = normalize(cam.sunDir.xyz);
  if (dot(d, L) > 0.99997) { col += cam.sunColor.rgb * 40.0; }
  // below the horizon, past the edge of the terrain: far forested ground seen through the haze
  if (d.y < 0.0) {
    let groundZ = 900.0;
    let dist = min((cam.eye.y - groundZ) / max(-d.y, 1e-3), 150000.0);
    let p = cam.eye.xyz + d * dist;
    let lit = vec3f(0.07, 0.085, 0.075) / PI * (cam.sunColor.rgb * max(cam.sunDir.y, 0.0) * 0.85 + cam.skyUp.rgb);
    col = aerial(lit, p);
  }
  return vec4f(finish(col), 1.0);
}

// ------------------------------------------------------------------ the powder cloud
//
// Marched through at half size (a quarter on phones) into its own target, then laid over the scene.
// Its height H, ice fraction C and velocity come from the cloud model (cloud.wgsl), cell by cell; the
// shape within a cell is drawn: the ice fraction falls off with height, and the top boils with noise
// carried along at the cloud's own speed. Snow grains of 0.1 mm radius make it nearly opaque.

struct CloudU {
  u0: f32, v0: f32, dx: f32, t: f32,      // the grid's northwest corner and cell (m); how far the billows
                                          // have risen (m, modulo their repeat)
  nx: u32, ny: u32, steps: u32, scale: u32, // its cells; march steps; full-size pixels to a target pixel
  lo: vec4f,  // the box around the part of the cloud that shows (world m); w: how far the billows have
  hi: vec4f,  // been carried east (lo) and south (hi), m, modulo their repeat
}

// the cloud's fields: in group 3, for the cloud's own pass and for the ground's shade under it
@group(3) @binding(0) var<uniform> CU: CloudU;
@group(3) @binding(1) var cloudField: texture_2d<f32>;  // H, C, u, v
@group(3) @binding(2) var cloudBed: texture_2d<f32>;
// the cloud's own pass only
@group(1) @binding(0) var cloudNoise: texture_3d<f32>;
@group(1) @binding(1) var sceneDepth: texture_depth_multisampled_2d;
@group(1) @binding(2) var wrapSamp: sampler;

const K_EXT: f32 = 15000.0;  // m^-1 for each unit of ice fraction: 1.5 / r for grains of radius r = 0.1 mm
const BILLOW: f32 = 28.0;    // m: the billows' size
const CAM_NEAR: f32 = 5.0;   // the camera's near plane (camera.ts)

fn cloudBedAt(x: f32, z: f32) -> f32 {
  let fx = (x - CU.u0) / CU.dx - 0.5;
  let fz = (z - CU.v0) / CU.dx - 0.5;
  let c0 = i32(floor(fx));
  let r0 = i32(floor(fz));
  let tx = fx - f32(c0);
  let tz = fz - f32(r0);
  let nx = i32(CU.nx) - 1;
  let ny = i32(CU.ny) - 1;
  let a = textureLoad(cloudBed, vec2i(clamp(c0, 0, nx), clamp(r0, 0, ny)), 0).r;
  let b = textureLoad(cloudBed, vec2i(clamp(c0 + 1, 0, nx), clamp(r0, 0, ny)), 0).r;
  let c = textureLoad(cloudBed, vec2i(clamp(c0, 0, nx), clamp(r0 + 1, 0, ny)), 0).r;
  let d = textureLoad(cloudBed, vec2i(clamp(c0 + 1, 0, nx), clamp(r0 + 1, 0, ny)), 0).r;
  return mix(mix(a, b, tx), mix(c, d, tx), tz);
}

fn cloudUV(p: vec3f) -> vec2f {
  return vec2f((p.x - CU.u0) / (f32(CU.nx) * CU.dx), (p.z - CU.v0) / (f32(CU.ny) * CU.dx));
}

// the ice fraction at p
fn cloudDensity(p: vec3f, fine: bool) -> f32 {
  let uv = cloudUV(p);
  if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0))) { return 0.0; }
  return cloudDensityAt(p, textureSampleLevel(cloudField, samp, uv, 0.0), cloudBedAt(p.x, p.z), fine);
}

// the ice fraction at p, given the cell's fields f (H, C, u, v) and the ground b under it; ``fine``
// tears the thin edges into wisps (left out of the light's own march)
fn cloudDensityAt(p: vec3f, f: vec4f, b: f32, fine: bool) -> f32 {
  let H = f.x;
  let C = f.y;
  if (H < 0.5 || C < 1e-7) { return 0.0; }
  let eta = (p.y - b) / H;
  if (eta < -0.15 || eta > 2.4) { return 0.0; }
  // billows of one size, carried along at the flow's mean velocity, rolling up over the top while the
  // cloud's churning holds its snow up and sinking as it lets go (the host keeps where they've got to).
  // One size and one velocity for the whole cloud: a scale or speed that changed from place to place
  // would shear the noise into streaks.
  let q = (p - vec3f(CU.u0 + CU.lo.w, CU.t, CU.v0 + CU.hi.w)) / BILLOW;
  let big = textureSampleLevel(cloudNoise, wrapSamp, q * 0.25, 0.0);
  // the top boils: lumps up to 1.8 times the cloud's height where it runs fast, and dips down to half
  // of it, never lower: a dip to the ground would open a hole in a cloud that is thick enough to hide
  // it, which over dark rock would show as a dark spot. Where it has slowed and its grains are
  // raining out, it lies nearly flat.
  let boil = smoothstep(0.2, 0.8, big.r);
  let amp = mix(0.15, 1.0, smoothstep(3.0, 15.0, length(f.zw)));
  let top = 1.0 + amp * (1.3 * boil - 0.5);
  let e = max(eta, 0.0) / max(top, 0.12);
  // a body of even density with a definite, lumpy top, and a thin fringe above it
  var d = C * (1.0 - smoothstep(0.8, 1.1, e)) + 0.15 * C * exp(-4.0 * max(e - 1.0, 0.0));
  if (fine) {
    // the fringe torn into wisps
    let fringe = smoothstep(1.0, 1.35, e);
    d *= mix(1.0, clamp(1.7 * big.g - 0.35, 0.0, 1.0), fringe * 0.85);
  }
  // the thinnest haze fades out rather than stopping at the cut
  return d * smoothstep(1e-7, 1e-6, C);
}

// How much of the sun the powder cloud lets through to the ground at p: its ice along the sun's ray,
// sampled more closely near the ground, without the billows. The cloud's lowest meters are left out as
// the cloud's own pass thins them out before the ground (fsCloud's fadeLen): shade from cloud that isn't
// drawn would show through a cloud's thin edges as a dark, dotted rim along the avalanche.
fn cloudShade(p: vec3f) -> f32 {
  if ((sc.flags & 256u) == 0u) { return 1.0; }
  let L = normalize(cam.sunDir.xyz);
  let inv = 1.0 / select(L, vec3f(1e-6), abs(L) < vec3f(1e-6));
  let ta = (CU.lo.xyz - p) * inv;
  let tb = (CU.hi.xyz - p) * inv;
  let t0 = max(max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z)), 0.0);
  let t1 = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
  if (t1 <= t0) { return 1.0; }
  var tau = 0.0;
  var prev = 0.0;
  for (var k = 0; k < 12; k++) {
    let s = 2.0 * pow(1.45, f32(k));
    if (t0 + prev > t1) { break; }
    let q = p + L * (t0 + 0.5 * (prev + s));
    let uv = cloudUV(q);
    if (all(uv >= vec2f(0.0)) && all(uv <= vec2f(1.0))) {
      let f = textureSampleLevel(cloudField, samp, uv, 0.0);
      if (f.x > 0.5 && f.y > 1e-7) {
        let above = q.y - cloudBedAt(q.x, q.z);
        let e = max(above / f.x, 0.0);
        let fadeLen = clamp(3.0 / (K_EXT * f.y), 0.5, 8.0);
        tau += K_EXT * f.y * smoothstep(1e-7, 1e-6, f.y) * exp(-2.0 * e * e * e) * smoothstep(0.0, fadeLen, above) * (s - prev);
      }
    }
    prev = s;
  }
  // some light gets through scattered forward, so even a thick cloud's shadow isn't black
  return 0.85 * exp(-0.7 * tau) + 0.15 * exp(-0.08 * tau);
}

// the ice the sun's light passes through on its way to p (optical depth)
fn cloudSunDepth(p: vec3f, L: vec3f) -> f32 {
  var tau = 0.0;
  var prev = 0.0;
  for (var k = 0; k < 4; k++) {
    let s = 3.0 * pow(2.3, f32(k));
    tau += K_EXT * cloudDensity(p + L * s, false) * (s - prev);
    prev = s;
  }
  return tau;
}

// the ridges' shadow on a point of the cloud: one filtered tap in the finest view that holds it
fn cloudGroundShadow(p: vec3f) -> f32 {
  if (cam.camFwd.w < 0.5) { return 1.0; }
  let count = i32(cam.params.z);
  for (var k = 0; k < count; k++) {
    let q = cam.lights[k] * vec4f(p, 1.0);
    let uv = q.xy * vec2f(0.5, -0.5) + vec2f(0.5);
    if (all(uv > vec2f(0.01)) && all(uv < vec2f(0.99)) && q.z <= 1.0) {
      return textureSampleCompareLevel(shadowMap, shadowSamp, uv, k, q.z - cam.shadowBias[k] - 3.0 * cam.params.w);
    }
  }
  return 1.0;
}

fn hgPhase(c: f32, g: f32) -> f32 {
  let g2 = g * g;
  return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

@fragment
fn fsCloud(in: SkyOut) -> @location(0) vec4f {
  let d = normalize(cam.camFwd.xyz + cam.camRight.xyz * in.ndc.x * cam.camRight.w + cam.camUp.xyz * in.ndc.y * cam.camUp.w);
  let e = cam.eye.xyz;
  // the stretch of the ray inside the cloud's box
  let inv = 1.0 / select(d, vec3f(1e-6), abs(d) < vec3f(1e-6));
  let ta = (CU.lo.xyz - e) * inv;
  let tb = (CU.hi.xyz - e) * inv;
  let tmin = max(max(min(ta.x, tb.x), min(ta.y, tb.y)), min(ta.z, tb.z));
  var tEnd = min(min(max(ta.x, tb.x), max(ta.y, tb.y)), max(ta.z, tb.z));
  let tStart = max(tmin, 0.0);
  if (tEnd <= tStart) { return vec4f(0.0); }
  // the ground ends it: the scene's depth under this pixel
  let dims = vec2i(textureDimensions(sceneDepth));
  let fp = min(vec2i(in.pos.xy * f32(CU.scale)), dims - 1);
  let z = textureLoad(sceneDepth, fp, 0);
  var tGround = 1e9;
  if (z > 0.0) {
    tGround = CAM_NEAR / z / max(dot(d, cam.camFwd.xyz), 1e-4);
    tEnd = min(tEnd, tGround);
  }
  if (tEnd <= tStart) { return vec4f(0.0); }

  let L = normalize(cam.sunDir.xyz);
  let cosT = dot(d, L);
  // light scattered once (forward-peaked, as off large grains) and many times (spread evenly, and
  // let through the cloud more easily), after Wrenninge's octaves
  let single = mix(hgPhase(cosT, 0.7), hgPhase(cosT, -0.25), 0.3);
  let sunGround = cam.sunColor.rgb * max(L.y, 0.0); // what the sun gives level snow
  let jitter = fract(52.9829189 * fract(dot(in.pos.xy, vec2f(0.06711056, 0.00583715))));
  var T = 1.0;
  var S = vec3f(0.0);
  var tw = 0.0;
  var ww = 0.0;
  // stride while clear of the cloud; when a stride lands inside it, back up to where the ray was last
  // clear and come in again with small steps, so the billowed top isn't stepped over
  var t = tStart + jitter * 3.0;
  var tOut = t;
  var fineTo = -1.0;
  var hFine = 2.0;
  var inside = false;
  for (var k = 0u; k < CU.steps; k++) {
    if (t >= tEnd || T < 0.01) { break; }
    let p = e + d * t;
    let uv = cloudUV(p);
    let f = textureSampleLevel(cloudField, samp, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0);
    let b = cloudBedAt(p.x, p.z);
    let envTop = b + 2.4 * f.x;
    if (any(uv < vec2f(0.0)) || any(uv > vec2f(1.0)) || f.x < 0.5 || f.y < 1e-7 || p.y > envTop) {
      inside = false;
      if (t < fineTo) {
        t += hFine;
      } else {
        tOut = t;
        t += clamp(0.5 * (p.y - envTop), 3.0, 25.0);
      }
      continue;
    }
    let h = clamp(max(0.07 * f.x, 0.5 / (K_EXT * f.y)), 1.0, 10.0);
    if (!inside && t > tOut + 1.5 * h && t > fineTo) {
      fineTo = t;
      hFine = h;
      t = tOut + jitter * h;
      continue;
    }
    inside = true;
    let q = p + d * ((fract(jitter + f32(k) * 0.618034) - 0.5) * h);
    // thinned out just before the ground, so the cloud meets rock and snow softly: over 8 m in thin haze,
    // but over only a few of its light's path lengths (1 / its extinction) where it is dense, or rock just
    // inside a thick cloud would show through as a dark spot
    let fadeLen = clamp(3.0 / (K_EXT * f.y), 0.5, 8.0);
    // the step's ice from two points half a step apart: where the cloud is thin, a single point would
    // catch its dense top in some pixels and miss it in their neighbors, and what lies behind (shaded
    // snow at the cloud's edges) would show through as a stipple
    let q2 = p + d * ((fract(jitter + f32(k) * 0.618034 + 0.5) - 0.5) * h);
    let rho = 0.5 * (cloudDensityAt(q, f, b, true) + cloudDensityAt(q2, f, b, true)) * smoothstep(0.0, fadeLen, tGround - t);
    if (rho > 0.0) {
      let sig = K_EXT * rho;
      let tau = cloudSunDepth(q, L);
      let sh = cloudGroundShadow(q);
      // A ridge's shadow takes away the sun's direct light and what it scatters once. Light scattered many
      // times has wandered in from the cloud around about: where the cloud's top above is in the sun, a part
      // in shadow still gets much of it, so a shadow inside a cloud stays light, as in real ones. Under a
      // top that is in shadow too, as on a face turned from the sun, it gets none.
      let shTop = select(cloudGroundShadow(vec3f(q.x, b + f.x, q.z)), sh, q.y >= b + f.x);
      let shMs = max(sh, 0.6 * shTop);
      let sun = cam.sunColor.rgb * (sh * single * exp(-tau) + shMs * (0.17 * exp(-0.25 * tau) + 0.05 * exp(-0.06 * tau)));
      // The sky from above, more of it near the top; the snow from below, more near the bottom, lit by
      // the sun only where this sample is (on a face turned from the sun or under a ridge's shadow it
      // has the sky alone); and the sunlit slopes around about, as the snow's own shading has them.
      let up = clamp((q.y - b) / max(f.x, 1.0), 0.0, 1.0);
      let below = (sunGround * sh + cam.skyUp.rgb) * 0.8 / PI;
      let amb = cam.skyUp.rgb / PI * (0.4 + 0.35 * up) + below * (0.25 - 0.12 * up) + sunGround / PI * 0.1;
      let a = 1.0 - exp(-sig * h);
      S += T * (sun + amb) * 0.98 * a;
      tw += T * a * t;
      ww += T * a;
      T *= 1.0 - a;
    }
    t += h;
  }
  let alpha = 1.0 - T;
  if (alpha < 1e-3) { return vec4f(0.0); }
  let tMean = tw / max(ww, 1e-6);
  let col = finish(aerial(S / alpha, e + d * tMean));
  return vec4f(col * alpha, alpha);
}
