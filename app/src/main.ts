// The page: tap a slope and the avalanche solver lets a slab go from it, live, on WebGPU.

import { attachInput, OrbitCamera } from "./camera";
import { Cloud, type CloudGeom } from "./cloud";
import * as data from "./data";
import { measure, type RunMeasure } from "./measure";
import { Renderer, type Tier, type WindowGeom } from "./render";
import { skyTable, sunAt } from "./sky";
import { friction, Solver, type Status } from "./solver";
import { Sound } from "./sound";
import { cone, gully, type Synth } from "./synth";
import { derivatives, haloFor } from "./terrain";

type Scene = "rainier" | "cone" | "gully" | "ingraham";

interface Win extends WindowGeom {
  ter: Float32Array;
  cos: Float32Array;
  r0: number; // first row and column of the window on its own grid
  c0: number;
  edges: { n: boolean; s: boolean; w: boolean; e: boolean }; // which sides are the terrain's own edge
}

interface Run {
  kind: "slope" | "disc" | "case";
  k: number; // release area row (slopes)
  at: [number, number]; // where a disc slab was put (u, v)
  win: Win;
  h0: Float32Array;
  mu: number;
  xi: number;
  coh: number;
  depth: number;
  volume: number;
  T: number; // the clock shown, seconds of avalanche
  playing: boolean;
  skip: boolean; // run to the end as fast as the GPU goes
  over: boolean;
  status: Status | null;
  result: RunMeasure | null;
  grow: number;
  crown?: [number, number, number];
  atlasLike: boolean; // same settings as the atlas run, so the two can be compared
  cloudMax: number; // the powder cloud's most cells so far
  cloudMissed: boolean; // the cloud was off (or another view was on) for part of the dense flow
  noCloudSaid: boolean;
}

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URLSearchParams(location.search);
const TEST = params.get("test");
const phone = matchMedia("(pointer: coarse)").matches && Math.min(screen.width, screen.height) < 820;
const MAX_STEPS = TEST ? 400 : phone ? 20 : 64;
const SIGMA_M = 20; // curvature smoothing, as in src/avalanche/atlas.py
const T_MAX = 600;
const FACES = ["north", "northeast", "east", "southeast", "south", "southwest", "west", "northwest"];

let device: GPUDevice;
let solver: Solver;
let renderer: Renderer;
let manifest: data.Manifest;
let overview: Float32Array;
let labels: Uint16Array;
let slopes: data.Slopes;
let tiles: data.Tiles;
let synth: Synth | null = null;
let synthWin: Win | null = null;
let caseData: { z: Float32Array; h0: Float32Array } | null = null;
let scene: Scene = "rainier";
let run: Run | null = null;
let hover = 0;
let speed = 4;
let colorMode: 0 | 1 | 2 = 0; // 0 the realistic look, 1 flow speed, 2 flow thickness
let land: { cover: Uint8Array; height: Uint8Array } | null = null;
let far: Float32Array | null = null;
// the exact 10 m terrain streamed around the camera
let near: { r0: number; c0: number; n: number; z: Float32Array } | null = null;
let nearBusy = false;
const NEAR_N = phone ? 320 : 512; // cells across: 3.2 km or 5.1 km
const NEAR_SNAP = 64; // the window moves in steps of 640 m
const NEAR_DIST = phone ? 7000 : 10000; // closer than this the camera gets it
let sunTimer = 0;
// The speed-ups (docs/performance.md). Each is on unless the address names it in ?off= (comma-separated, or
// ?off=all), so they can be compared on any device:
// - idle: no frame is drawn while nothing that shows has changed;
// - pixels: on the desktop tier the canvas gets at most 1.5 device pixels a CSS pixel (otherwise 2), and
//   there's no multisampling where it gets 1.5 or more: its pixels are small enough for smooth edges;
// - dyn: dynamic resolution (dynUpdate below);
// - noise, shadows, blocks: the renderer's (render.ts).
// ?fps=1 shows the frame rate, the GPU's time a frame and the drawing size.
const OFF = new Set((params.get("off") ?? "").split(",").map((x) => x.trim()).filter(Boolean));
const speedOn = (k: string) => !OFF.has(k) && !OFF.has("all");
const SPEED = { idle: speedOn("idle"), pixels: speedOn("pixels"), dyn: speedOn("dyn"), noise: speedOn("noise"), shadows: speedOn("shadows"), blocks: speedOn("blocks") };
const SHOW_FPS = params.get("fps") === "1";
/** The most device pixels a CSS pixel the canvas gets. */
const DPR_CAP = SPEED.pixels && !phone ? 1.5 : 2;
const TIER: Tier = {
  ...(phone
    ? { ovStep: 2, shadowSize: 2048, msaa: 4 as const, nearUp: 1 as const, cloudScale: 3, cloudSteps: 120 }
    : { ovStep: 1, shadowSize: 4096, msaa: 4 as const, nearUp: 2 as const, cloudScale: 2, cloudSteps: 160 }),
  speed: { noise: SPEED.noise, shadows: SPEED.shadows, blocks: SPEED.blocks },
};
if (SPEED.pixels && Math.min(window.devicePixelRatio || 1, DPR_CAP) >= 1.5) TIER.msaa = 1;
let cloud: Cloud;
let cloudOn = true;
let cloudClock = 0; // seconds of avalanche shown, for the cloud's billows
let cloudOver = 0; // seconds the cloud has run on since the dense flow stopped
const CLOUD_STEPS_MAX = phone ? 16 : 40; // cloud steps a frame at most
let follow = true; // the camera rides with the avalanche during a run
const sound = new Sound();
let soundClock = 0; // the run's clock for the sound: it runs on after the flow stops, so the last of it arrives
const chase: { on: boolean; ready: boolean; home: { target: [number, number, number]; bearing: number; tilt: number; dist: number } | null } = { on: false, ready: false, home: null };
/** The flow's head: the moving snow within this many meters of its front. */
const HEAD_DEPTH = 150;
/** Wall seconds the chase camera takes to ease out as the avalanche grows, and the furthest it goes (m). */
const ZOOM_EASE = 2;
const ZOOM_MAX = 5000;
let headDir: [number, number] | null = null; // the way the head runs, as last given to the GPU
// the head as last read: where, when (the run's clock) and how fast it moves (smoothed)
let headTrack: { t: number; x: number; z: number; vx: number; vz: number } | null = null;
// where the chase camera is heading for, eased once before the camera eases after it, and the side
// of the avalanche it watches from (1 or -1; 0 before it has chosen)
let camGoal: { x: number; y: number; z: number; b: number; d: number; t: number; fx: number; fz: number } | null = null;
let camSide = 0;
let starting = 0; // bumps with every request, so a slow start that was overtaken is dropped
const cam = new OrbitCamera();
const canvas = $<HTMLCanvasElement>("view");

function fmt(n: number, d = 0) {
  return n.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d });
}

function toast(msg: string, ms = 3500) {
  const t = $("toast");
  t.textContent = msg;
  t.classList.add("on");
  clearTimeout((t as unknown as { _h: number })._h);
  (t as unknown as { _h: number })._h = window.setTimeout(() => t.classList.remove("on"), ms);
}

function loading(msg: string | null) {
  const l = $("loader");
  if (msg === null) l.classList.add("gone");
  else {
    l.classList.remove("gone");
    $("loader-msg").textContent = msg;
  }
}

// ---------------------------------------------------------------- settings

function settings() {
  return {
    depth: Number($<HTMLInputElement>("depth").value),
    table: $<HTMLInputElement>("table").checked,
    mu: Number($<HTMLInputElement>("mu").value),
    xi: Number($<HTMLInputElement>("xi").value),
    coh: Number($<HTMLInputElement>("coh").value),
    radius: Number($<HTMLInputElement>("radius").value),
  };
}

function showSettings() {
  const s = settings();
  $("depth-v").textContent = `${fmt(s.depth, 1)} m`;
  $("mu-v").textContent = fmt(s.mu, 3);
  $("xi-v").textContent = `${fmt(s.xi)} m/s²`;
  $("coh-v").textContent = `${fmt(s.coh)} Pa`;
  $("radius-v").textContent = `${fmt(s.radius)} m`;
  $<HTMLInputElement>("mu").disabled = s.table;
  $<HTMLInputElement>("xi").disabled = s.table;
}

// ---------------------------------------------------------------- terrain under the runs

function heightAt(u: number, v: number): number | null {
  if (near && (scene === "rainier" || scene === "ingraham")) {
    const dx = manifest.grid.dx;
    const h = bilinear(near.z, near.n, near.n, u / dx - 0.5 - near.c0, v / dx - 0.5 - near.r0);
    if (h !== null) return h;
  }
  if (scene === "cone" || scene === "gully") {
    const s = synth!;
    return bilinear(s.z, s.nx, s.ny, u / s.dx - 0.5, v / s.dx - 0.5);
  }
  const o = manifest.overview;
  return bilinear(overview, o.nx, o.ny, u / o.dx - 0.5, v / o.dx - 0.5);
}

/** The ground's height anywhere, for keeping the camera above it: the scene's own terrain, and past
 * its edges the land beyond the grid (Rainier) or the edge's own height (the made-up slopes). */
function groundAt(u: number, v: number): number {
  const h = heightAt(u, v);
  if (h !== null) return h;
  const edge = (z: Float32Array, nx: number, ny: number, x: number, y: number) =>
    bilinear(z, nx, ny, Math.min(nx - 1, Math.max(0, x)), Math.min(ny - 1, Math.max(0, y)))!;
  if (scene === "cone" || scene === "gully") {
    const s = synth!;
    return edge(s.z, s.nx, s.ny, u / s.dx - 0.5, v / s.dx - 0.5);
  }
  if (far && manifest.far) {
    const f = manifest.far;
    return edge(far, f.nx, f.ny, (u - f.u0) / f.dx - 0.5, (v - f.v0) / f.dx - 0.5);
  }
  const o = manifest.overview;
  return edge(overview, o.nx, o.ny, u / o.dx - 0.5, v / o.dx - 0.5);
}

function bilinear(z: Float32Array, nx: number, ny: number, x: number, y: number): number | null {
  if (x < 0 || y < 0 || x > nx - 1 || y > ny - 1) return null;
  const c = Math.min(nx - 2, Math.floor(x));
  const r = Math.min(ny - 2, Math.floor(y));
  const tx = x - c;
  const ty = y - r;
  const a = z[r * nx + c], b = z[r * nx + c + 1], d = z[(r + 1) * nx + c], e = z[(r + 1) * nx + c + 1];
  return (a * (1 - tx) + b * tx) * (1 - ty) + (d * (1 - tx) + e * tx) * ty;
}

function pick(x: number, y: number): [number, number] | null {
  const { o, d } = cam.ray(x, y, canvas.clientWidth, canvas.clientHeight);
  let t = 0;
  let prev = 0;
  for (let i = 0; i < 6000 && t < 200000; i++) {
    t += Math.max(3, t * 0.003);
    const px = o[0] + d[0] * t, py = o[1] + d[1] * t, pz = o[2] + d[2] * t;
    const h = heightAt(px, pz);
    if (h !== null && py < h) {
      let a = prev, b = t;
      for (let k = 0; k < 30; k++) {
        const m = (a + b) / 2;
        const hm = heightAt(o[0] + d[0] * m, o[2] + d[2] * m);
        if (hm !== null && o[1] + d[1] * m < hm) b = m;
        else a = m;
      }
      return [o[0] + d[0] * b, o[2] + d[2] * b];
    }
    prev = t;
  }
  return null;
}

/** The release area under (u, v), or the nearest within 60 m; -1 for none. */
function slopeAt(u: number, v: number): number {
  const g = manifest.grid;
  const c = Math.floor(u / g.dx), r = Math.floor(v / g.dx);
  let best = -1, bd = Infinity;
  for (let dr = -6; dr <= 6; dr++) {
    for (let dc = -6; dc <= 6; dc++) {
      const rr = r + dr, cc = c + dc;
      if (rr < 0 || cc < 0 || rr >= g.ny || cc >= g.nx) continue;
      const id = labels[rr * g.nx + cc];
      if (id && dr * dr + dc * dc < bd) {
        bd = dr * dr + dc * dc;
        best = id - 1;
      }
    }
  }
  return best;
}

async function slopeWindow(k: number, grow: number): Promise<Win> {
  const g = manifest.grid;
  const S = slopes;
  const M = 64 + grow;
  let r0 = Math.max(0, Math.min(S.get("box_r0", k), S.get("path_r0", k)) - M);
  let r1 = Math.min(g.ny, Math.max(S.get("box_r1", k), S.get("path_r1", k)) + M);
  let c0 = Math.max(0, Math.min(S.get("box_c0", k), S.get("path_c0", k)) - M);
  let c1 = Math.min(g.nx, Math.max(S.get("box_c1", k), S.get("path_c1", k)) + M);
  const minSize = 220;
  if (r1 - r0 < minSize) {
    const add = minSize - (r1 - r0);
    r0 = Math.max(0, r0 - Math.ceil(add / 2));
    r1 = Math.min(g.ny, r0 + minSize);
  }
  if (c1 - c0 < minSize) {
    const add = minSize - (c1 - c0);
    c0 = Math.max(0, c0 - Math.ceil(add / 2));
    c1 = Math.min(g.nx, c0 + minSize);
  }
  const halo = haloFor(SIGMA_M / g.dx);
  const cr0 = Math.max(0, r0 - halo), cr1 = Math.min(g.ny, r1 + halo);
  const cc0 = Math.max(0, c0 - halo), cc1 = Math.min(g.nx, c1 + halo);
  const crop = await tiles.region(cr0, cr1, cc0, cc1);
  const cnx = cc1 - cc0, cny = cr1 - cr0;
  const nx = c1 - c0, ny = r1 - r0;
  const d = derivatives(crop, cnx, cny, g.dx, SIGMA_M, r0 - cr0, c0 - cc0, nx, ny);
  const b = new Float32Array(nx * ny);
  for (let i = 0; i < ny; i++) b.set(crop.subarray((r0 - cr0 + i) * cnx + (c0 - cc0), (r0 - cr0 + i) * cnx + (c0 - cc0) + nx), i * nx);
  return { nx, ny, dx: g.dx, u0: c0 * g.dx, v0: r0 * g.dx, b, ter: d.ter, cos: d.cos, r0, c0, edges: { n: r0 === 0, s: r1 === g.ny, w: c0 === 0, e: c1 === g.nx } };
}

function synthWindow(s: Synth): Win {
  const d = derivatives(s.z, s.nx, s.ny, s.dx, SIGMA_M, 0, 0, s.nx, s.ny);
  return { nx: s.nx, ny: s.ny, dx: s.dx, u0: 0, v0: 0, b: s.z, ter: d.ter, cos: d.cos, r0: 0, c0: 0, edges: { n: true, s: true, w: true, e: true } };
}

function caseWindow(c: data.CaseInfo, z: Float32Array): Win {
  const halo = haloFor(SIGMA_M / c.dx);
  const nx = c.nx - 2 * halo, ny = c.ny - 2 * halo;
  const d = derivatives(z, c.nx, c.ny, c.dx, SIGMA_M, halo, halo, nx, ny);
  const b = new Float32Array(nx * ny);
  for (let i = 0; i < ny; i++) b.set(z.subarray((halo + i) * c.nx + halo, (halo + i) * c.nx + halo + nx), i * nx);
  const g = manifest.grid;
  return { nx, ny, dx: c.dx, u0: c.left - g.left + halo * c.dx, v0: g.top - c.top + halo * c.dx, b, ter: d.ter, cos: d.cos, r0: halo, c0: halo, edges: { n: false, s: false, w: false, e: false } };
}

/** The powder cloud's grid: the run's window at twice its cell, 600 m wider each way (a cloud
 * outruns the dense snow), on the window's own ground and the page's terrain beyond it. */
function cloudGeom(w: Win): CloudGeom {
  const k = 2;
  const dx = w.dx * k;
  const m = Math.ceil(600 / dx);
  const nx = Math.ceil(w.nx / k) + 2 * m;
  const ny = Math.ceil(w.ny / k) + 2 * m;
  const u0 = w.u0 - m * dx;
  const v0 = w.v0 - m * dx;
  const bed = new Float32Array(nx * ny);
  const cl = (x: number, n: number) => Math.min(n - 1, Math.max(0, x));
  for (let i = 0; i < ny; i++) {
    for (let j = 0; j < nx; j++) {
      const x = u0 + (j + 0.5) * dx;
      const z = v0 + (i + 0.5) * dx;
      const fx = (x - w.u0) / w.dx - 0.5;
      const fz = (z - w.v0) / w.dx - 0.5;
      let h = bilinear(w.b, w.nx, w.ny, fx, fz);
      if (h === null) h = heightAt(x, z);
      if (h === null) h = bilinear(w.b, w.nx, w.ny, cl(fx, w.nx), cl(fz, w.ny));
      bed[i * nx + j] = h ?? 0;
    }
  }
  return { nx, ny, dx, u0, v0, bed };
}

// ---------------------------------------------------------------- runs

async function startSlope(k: number, opts: { fly?: boolean; grow?: number } = {}) {
  const my = ++starting;
  const s = settings();
  $("status").textContent = "Fetching the 10 m terrain round that slope…";
  const win = await slopeWindow(k, opts.grow ?? 0);
  if (my !== starting) return;
  const g = manifest.grid;
  const h0 = new Float32Array(win.nx * win.ny);
  let sum = 0;
  for (let r = slopes.get("box_r0", k); r < slopes.get("box_r1", k); r++) {
    for (let c = slopes.get("box_c0", k); c < slopes.get("box_c1", k); c++) {
      if (labels[r * g.nx + c] !== k + 1) continue;
      const o = (r - win.r0) * win.nx + (c - win.c0);
      const v = Math.fround(s.depth / win.cos[o]);
      h0[o] = v;
      sum += v;
    }
  }
  const volume = sum * g.dx * g.dx;
  let mu = s.mu, xi = s.xi;
  const atlasDepth = Math.abs(s.depth - manifest.atlas.depth_m) < 1e-6;
  if (s.table) {
    if (atlasDepth) {
      mu = slopes.get("atlas_mu", k);
      xi = slopes.get("atlas_xi", k);
    } else {
      [mu, xi] = friction(volume, manifest.atlas.frequent);
    }
    setFriction(mu, xi);
  }
  const atlasLike = s.table && atlasDepth && Math.abs(s.coh - manifest.atlas.cohesion_pa) < 1e-6;
  begin({ kind: "slope", k, at: [0, 0], win, h0, mu, xi, coh: s.coh, depth: s.depth, volume, grow: opts.grow ?? 0, atlasLike });
  if (opts.fly !== false && !TEST) frameRun(k);
}

/** Fly so the whole path of slope k (as the atlas ran it) is in view, from three quarters down the slope. */
function frameRun(k: number) {
  const dx = manifest.grid.dx;
  const r0 = Math.min(slopes.get("box_r0", k), slopes.get("path_r0", k)), r1 = Math.max(slopes.get("box_r1", k), slopes.get("path_r1", k));
  const c0 = Math.min(slopes.get("box_c0", k), slopes.get("path_c0", k)), c1 = Math.max(slopes.get("box_c1", k), slopes.get("path_c1", k));
  const u = ((c0 + c1) / 2) * dx, v = ((r0 + r1) / 2) * dx;
  const diag = Math.hypot((c1 - c0) * dx, (r1 - r0) * dx);
  aim(u, v, slopes.get("aspect", k), Math.min(9000, Math.max(1500, diag * 1.7)));
}

function aim(u: number, v: number, aspect: number, dist: number) {
  const z = heightAt(u, v) ?? 2500;
  // two three-quarter views down the slope; take the one the sun lights from the side (relief shows),
  // and failing that the one nearer where the camera is now
  const a = (aspect + 65) % 360, b = (aspect + 295) % 360;
  const ang = (x: number, y: number) => Math.abs((((x - y) % 360) + 540) % 360 - 180);
  const sunAz = sunAt(Number($<HTMLInputElement>("sun").value)).az;
  const side = (x: number) => Math.abs(ang(x, sunAz) - 105);
  const off = (x: number) => side(x) * 3 + ang(x, cam.pose.bearing);
  // a tall, narrow screen sees less across, so stand further back
  const aspectRatio = canvas.clientWidth / Math.max(1, canvas.clientHeight);
  cam.flyTo({ target: [u, z, v], dist: dist * Math.max(1, 1.25 / aspectRatio), bearing: off(a) < off(b) ? a : b, tilt: 46 });
}

function startDisc(u: number, v: number) {
  const w = synthWin!;
  const s = settings();
  const c = Math.floor(u / w.dx), r = Math.floor(v / w.dx);
  if (c < 3 || r < 3 || c >= w.nx - 3 || r >= w.ny - 3) return;
  const k = r * w.nx + c;
  const slope = (Math.atan(Math.hypot(w.ter[k * 5], w.ter[k * 5 + 1])) * 180) / Math.PI;
  if (slope < 25) {
    toast(`That ground is ${fmt(slope)}° steep: too gentle for a slab to start. Tap something steeper.`);
    return;
  }
  const h0 = new Float32Array(w.nx * w.ny);
  const R = s.radius / w.dx;
  let sum = 0;
  for (let i = Math.max(0, Math.floor(r - R)); i <= Math.min(w.ny - 1, Math.ceil(r + R)); i++) {
    for (let j = Math.max(0, Math.floor(c - R)); j <= Math.min(w.nx - 1, Math.ceil(c + R)); j++) {
      if ((i - r) ** 2 + (j - c) ** 2 > R * R) continue;
      const o = i * w.nx + j;
      h0[o] = Math.fround(s.depth / w.cos[o]);
      sum += h0[o];
    }
  }
  const volume = sum * w.dx * w.dx;
  let mu = s.mu, xi = s.xi;
  if (s.table) {
    [mu, xi] = friction(volume, manifest.atlas.frequent);
    setFriction(mu, xi);
  }
  starting++;
  const prev = run;
  begin({ kind: "disc", k: -1, at: [u, v], win: w, h0, mu, xi, coh: s.coh, depth: s.depth, volume, grow: 0, atlasLike: false });
  if (!TEST && !(prev && prev.kind === "disc" && prev.at[0] === u && prev.at[1] === v)) {
    const aspect = ((Math.atan2(-w.ter[k * 5], w.ter[k * 5 + 1]) * 180) / Math.PI + 360) % 360;
    const dh = 700; // look a little way down the fall line from the slab
    const a = (aspect * Math.PI) / 180;
    aim(u + Math.sin(a) * dh, v - Math.cos(a) * dh, aspect, 4200);
  }
}

function startCase(opts: { fly?: boolean } = {}) {
  const c = manifest.cases.ingraham2010;
  const w = caseWindow(c, caseData!.z);
  const s = settings();
  const scale = s.depth / c.slab.depth_m;
  const h0 = new Float32Array(w.nx * w.ny);
  const [hr, hc] = c.h0_shape;
  const [or, oc] = c.h0_origin_in_crop;
  let sum = 0;
  for (let i = 0; i < hr; i++) {
    for (let j = 0; j < hc; j++) {
      const v = caseData!.h0[i * hc + j];
      if (v <= 0) continue;
      const o = (or - w.r0 + i) * w.nx + (oc - w.c0 + j);
      h0[o] = Math.fround(v * scale);
      sum += h0[o];
    }
  }
  const volume = sum * c.dx * c.dx;
  let mu = s.mu, xi = s.xi;
  if (s.table) {
    [mu, xi] = friction(volume, manifest.atlas.frequent);
    setFriction(mu, xi);
  }
  const atlasLike = s.table && Math.abs(scale - 1) < 1e-6 && Math.abs(s.coh - c.friction.cohesion_pa) < 1e-6;
  const crown: [number, number, number] = [c.crown_in_crop[0] - w.r0, c.crown_in_crop[1] - w.c0, c.crown_z];
  starting++;
  begin({ kind: "case", k: -1, at: [0, 0], win: w, h0, mu, xi, coh: s.coh, depth: s.depth, volume, grow: 0, atlasLike, crown });
  if (opts.fly !== false && !TEST) {
    const u = w.u0 + (crown[1] + 0.5) * w.dx, v = w.v0 + (crown[0] + 0.5) * w.dx;
    cam.flyTo({ target: [u + 350, c.crown_z - 250, v - 60], dist: 2300, bearing: 150, tilt: 30 });
  }
}

function setFriction(mu: number, xi: number) {
  $<HTMLInputElement>("mu").value = String(mu);
  $<HTMLInputElement>("xi").value = String(xi);
  showSettings();
}

function begin(r: Omit<Run, "T" | "playing" | "skip" | "over" | "status" | "result" | "cloudMax" | "cloudMissed" | "noCloudSaid">) {
  const ok = solver.start({ nx: r.win.nx, ny: r.win.ny, dx: r.win.dx, ter: r.win.ter, h0: r.h0, mu: r.mu, xi: r.xi, cohesionPa: r.coh, tMax: T_MAX, stopFrac: manifest.atlas.stop_frac, minTime: 5 });
  if (!ok) {
    toast("Nothing to release there.");
    return;
  }
  run = { ...r, T: 0, playing: true, skip: false, over: false, status: null, result: null, cloudMax: 0, cloudMissed: false, noCloudSaid: false };
  $("status").textContent = "";
  renderer.setWindow(r.win);
  renderer.setFlow(solver.state);
  cloudClock = 0;
  cloudOver = 0;
  soundClock = 0;
  if (!TEST) {
    cloud.start(cloudGeom(r.win), { U: solver.state!.U, status: solver.statusBuffer, nx: r.win.nx, ny: r.win.ny, dx: r.win.dx, u0: r.win.u0, v0: r.win.v0 });
    cloud.runOn(0);
    sound.begin(r.volume);
  }
  chase.on = follow && !TEST;
  chase.ready = false;
  chase.home = null;
  headDir = null;
  headTrack = null;
  camGoal = null;
  camSide = 0;
  loading(null);
  describe();
  $("results").innerHTML = "";
  $("panel").classList.add("has-run");
  document.body.classList.add("running");
  updatePlay();
}

function restart() {
  if (!run) return;
  if (run.kind === "slope") void startSlope(run.k, { fly: false, grow: run.grow });
  else if (run.kind === "disc") startDisc(run.at[0], run.at[1]);
  else startCase({ fly: false });
}

function describe() {
  if (!run) return;
  const s = settings();
  let head = "";
  if (run.kind === "slope") {
    const k = run.k;
    const face = FACES[Math.round(slopes.get("aspect", k) / 45) % 8];
    head = `Release area ${fmt(k + 1)}: ${fmt(slopes.get("z", k))} m up, ${fmt(slopes.get("slope", k))}° steep, facing ${face}, ${fmt(slopes.get("area_m2", k) / 10000, 1)} ha.`;
  } else if (run.kind === "disc") {
    head = `A round slab with a radius of ${fmt(s.radius)} m, on ${synth!.name.toLowerCase()}.`;
  } else {
    head = `Ingraham Direct, 5 June 2010: the slab my study assumed (${fmt(manifest.cases.ingraham2010.slab.width_m)} m wide, ${fmt(manifest.cases.ingraham2010.slab.length_m)} m long), on the 5 m winter surface.`;
  }
  $("slope").textContent = `${head} Slab ${fmt(run.depth, 1)} m thick: ${fmt(run.volume)} m³. Friction μ ${fmt(run.mu, 3)}, ξ ${fmt(run.xi)} m/s², cohesion ${fmt(run.coh)} Pa.`;
}

async function finishRun() {
  if (!run || run.over) return;
  const r = run;
  r.over = true; // no more steps, and no second call from the next frame
  const st = solver.latest!;
  // the flow reached the window's edge somewhere the terrain goes on: run again in a bigger window
  const e = r.win.edges;
  const blocked = (st.hitEdge & 1 && !e.n) || (st.hitEdge & 2 && !e.s) || (st.hitEdge & 4 && !e.w) || (st.hitEdge & 8 && !e.e);
  if (blocked && r.kind === "slope" && r.win.nx * r.win.ny < 1_200_000) {
    void startSlope(r.k, { fly: false, grow: r.grow + 160 });
    return;
  }
  const gen = solver.generation;
  const f = await solver.readFields();
  if (run !== r || gen !== solver.generation) return;
  const final = await solver.statusNow();
  r.status = final;
  r.result = measure(r.win.nx, r.win.ny, r.win.dx, r.win.b, r.h0, f.U, f.PK, final, solver.vol0, manifest.atlas.foot_min_m, r.crown);
  report();
  updatePlay();
  if (TEST) testNext(r);
}

function report() {
  const r = run!;
  const m = r.result!;
  const ended = m.stopped ? `It stopped after ${fmt(m.duration)} s.` : `It was still moving at ${fmt(T_MAX)} s: a long slope steeper than the friction angle, where this flow law keeps it sliding.`;
  let html = `<p class="ended">${ended}${m.left ? " Some of it ran off the edge of the terrain." : ""}</p>`;
  html += `<dl class="nums">`;
  if (r.kind === "case") {
    html += `<div><dt>Fell</dt><dd>${fmt(r.crown![2] - m.toeZ)} m</dd></div><div><dt>Lowest point reached</dt><dd>${fmt(m.toeZ)} m</dd></div>`;
    if (m.debrisToeZ !== null) html += `<div><dt>Debris toe (30 cm or more)</dt><dd>${fmt(m.debrisToeZ)} m</dd></div>`;
  } else {
    html += `<div><dt>Fell</dt><dd>${fmt(m.drop)} m</dd></div><div><dt>Reach</dt><dd>${fmt(m.reach)} m</dd></div><div><dt>Runout angle</dt><dd>${fmt(m.alpha, 1)}°</dd></div>`;
  }
  html += `<div><dt>Fastest</dt><dd>${fmt(m.maxSpeed, 1)} m/s</dd></div><div><dt>Ground reached</dt><dd>${fmt(m.footprint / 1e6, 2)} km²</dd></div></dl>`;
  if (r.kind === "slope") {
    const k = r.k;
    if (r.atlasLike) {
      html += `<p class="cmp">My CPU atlas ran this slope with the same settings: fell ${fmt(slopes.get("atlas_drop_m", k))} m, reach ${fmt(slopes.get("atlas_reach_m", k))} m, runout angle ${fmt(slopes.get("atlas_alpha_deg", k), 1)}°, fastest ${fmt(slopes.get("atlas_max_speed", k), 1)} m/s, ${fmt(slopes.get("atlas_duration_s", k))} s.</p>`;
    } else {
      html += `<p class="cmp">The atlas ran every slope as a 1 m slab with the published friction and 50 Pa of cohesion. Set those to compare with it.</p>`;
    }
  } else if (r.kind === "case") {
    const c = manifest.cases.ingraham2010;
    const cpu = c.cpu_run as Record<string, number>;
    html += `<p class="cmp">The Park Service's account: crown at 12,500 ft (${fmt(c.crown_z)} m), debris to 11,200 ft (${fmt(c.reported_toe_z)} m), a fall of ${fmt(c.crown_z - c.reported_toe_z)} m (the dashed line marks that height).`;
    if (r.atlasLike) html += ` My CPU run of the same slab: lowest point ${fmt(cpu.toe_reached_z)} m, debris toe ${fmt(cpu.debris_toe_z)} m, fastest ${fmt(cpu.max_speed, 1)} m/s, ${fmt(cpu.time_s)} s.`;
    html += ` A re-run of a documented avalanche is a sanity check, not a calibration.</p>`;
  }
  $("results").innerHTML = html;
}

/** A cloud smaller than this many of its 20 m cells (8,000 m²) is a speck from where the camera stands. */
const SPECK = 20;

/** Say so when a run throws up little or no powder cloud, so it doesn't look as if the cloud failed to
 * load: the cloud model takes up snow only where the flow runs faster than 10 m/s over ground gentle
 * enough to hold new snow, and many small, slow slabs never do (16 of 40 random slopes made none or a
 * speck). Only once the cloud has caught up with the end of the dense flow, and not when the
 * cloud was off for part of the run or the run was skipped to its end: the cloud then sees little of
 * the fast flow. */
function noCloudNote(r: Run) {
  if (r.noCloudSaid || !r.result || r.skip || r.cloudMissed || r.cloudMax >= SPECK) return;
  const cs = cloud.latest;
  if (!cs || !r.status || cs.tCloud + cloud.dt < r.status.t) return;
  r.noCloudSaid = true;
  $("results").insertAdjacentHTML(
    "beforeend",
    `<p class="cmp">Little or no powder cloud on this one. The cloud model takes up snow only where the flow runs faster than 10 m/s over ground gentle enough to hold new snow, and too little of this one did. Small, slow slabs often throw up none.</p>`,
  );
}

// ---------------------------------------------------------------- scenes

async function setScene(s: Scene) {
  scene = s;
  $<HTMLSelectElement>("scene").value = s;
  run = null;
  starting++;
  cloud.stop();
  sound.stop();
  renderer.setWindow(null);
  renderer.setFlow(null);
  $("panel").classList.remove("has-run");
  document.body.classList.remove("running");
  $("results").innerHTML = "";
  $("slope").textContent = "";
  document.body.dataset.scene = s;
  if (s === "cone" || s === "gully") {
    synth = s === "cone" ? cone() : gully();
    synthWin = synthWindow(synth);
    renderer.hideOverview();
    near = null;
    renderer.setNear(null);
    renderer.setLabels(null, 1, 1, 10);
    renderer.setLand(null, null, 1, 1);
    renderer.setWindow(synthWin);
    const [u, v] = synth.start;
    cam.flyTo({ target: [(synth.nx * synth.dx) / 2, 1600, (synth.ny * synth.dx) / 2], dist: s === "cone" ? 9000 : 7500, bearing: s === "cone" ? 160 : 120, tilt: 28 }, 900);
    $("hint").textContent = "Tap a steep slope to put a slab there and let it go.";
    if (TEST) startDisc(u, v);
    return;
  }
  synth = null;
  const o = manifest.overview;
  renderer.setOverview(overview, o.nx, o.ny, o.dx, TIER.ovStep);
  renderer.setLabels(labels, manifest.labels.nx, manifest.labels.ny, manifest.grid.dx);
  renderer.setLand(land?.cover ?? null, land?.height ?? null, o.nx, o.ny);
  if (far && manifest.far) renderer.setFar(far, manifest.far.nx, manifest.far.dx, manifest.far.u0, manifest.far.v0);
  if (s === "ingraham") {
    if (!caseData) {
      loading("Fetching the 5 m winter surface");
      caseData = await data.loadCase(manifest.cases.ingraham2010);
      loading(null);
    }
    $<HTMLInputElement>("depth").value = String(manifest.cases.ingraham2010.slab.depth_m);
    $<HTMLInputElement>("table").checked = true;
    $<HTMLInputElement>("coh").value = String(manifest.cases.ingraham2010.friction.cohesion_pa);
    showSettings();
    $("hint").textContent = "The 5 June 2010 slab, re-run from the Park Service's account. Tap any shaded slope to try another.";
    startCase();
    return;
  }
  $("hint").textContent = "Tap any shaded slope to let it go.";
  const sm = manifest.summit;
  cam.flyTo({ target: [sm.x, 2600, sm.y], dist: 26000, bearing: 200, tilt: 30 }, 900);
}

// ---------------------------------------------------------------- frames

let last = performance.now();
let lastHover = 0;

// The dyn speed-up: dynamic resolution. Every half second the median frame is set against a budget: the
// GPU's own time a frame where the browser offers timestamp queries (Chrome does), against 14 ms;
// otherwise the interval between frames, against 60 fps with 15% to spare. Over it, the drawing size
// steps down toward what would fit if the cost went with the pixels, never below DYN_MIN of the full
// size each way; once frames have been well inside it for a second, it steps back up by 10%. The browser
// stretches the canvas back to its size.
const DYN_MIN = 0.5;
let dynScale = 1;
const frameStats = { times: [] as number[], gpu: [] as number[], since: 0, good: 0, last: 0, drawn: 0, shown: { ival: 0, drawn: 0, gpu: -1 } };
/** Frames drawn and frames left out (the idle speed-up) since the page opened, for checks. */
const frameCount = { drawn: 0, skipped: 0 };
(window as unknown as { __frames: typeof frameCount }).__frames = frameCount;
/** Timestamps before a frame's first pass and after its last, read back a frame or two later. */
let gpuTimer: { qs: GPUQuerySet; res: GPUBuffer; rbs: { buf: GPUBuffer; busy: boolean }[] } | null = null;

function dynUpdate(now: number) {
  const st = frameStats;
  const dt = now - st.last;
  st.last = now;
  if (dt > 0 && dt <= 250) st.times.push(dt); // a stall (a hidden tab, a long load) says nothing about the GPU
  if (now - st.since < 500) return;
  const useGpu = st.gpu.length >= 6;
  const src = useGpu ? st.gpu : st.times;
  const n = st.times.length;
  if (n < 6) return;
  const sorted = [...src].sort((a, b) => a - b);
  const med = sorted[Math.floor(sorted.length / 2)];
  const ival = [...st.times].sort((a, b) => a - b)[Math.floor(n / 2)];
  st.shown = { ival, drawn: (st.drawn * 1000) / (now - st.since), gpu: st.gpu.length ? [...st.gpu].sort((a, b) => a - b)[Math.floor(st.gpu.length / 2)] : -1 };
  st.times = [];
  st.gpu = [];
  st.drawn = 0;
  st.since = now;
  if (SHOW_FPS) showFps();
  if (!SPEED.dyn || TEST) return;
  const budget = useGpu ? 14 : (1000 / 60) * 1.15;
  const low = useGpu ? 9 : (1000 / 60) * 1.05;
  if (med > budget) {
    dynScale = Math.max(DYN_MIN, Math.round(dynScale * Math.max(0.7, Math.sqrt(budget / med)) * 20) / 20);
    st.good = 0;
  } else if (med < low && dynScale < 1) {
    if (++st.good >= 2) {
      dynScale = Math.min(1, Math.round(dynScale * 1.1 * 20) / 20);
      st.good = 0;
    }
  } else st.good = 0;
}

/** ?fps=1: the interval between frames, how many were drawn, the GPU's own time a frame (where the
 * browser has timestamp queries) and the drawing size, at the right edge; updated twice a second. */
function showFps() {
  let el = document.getElementById("fps");
  if (!el) {
    el = document.createElement("div");
    el.id = "fps";
    el.style.cssText = "position:fixed;right:8px;top:42%;z-index:50;padding:4px 8px;border-radius:4px;background:rgba(0,0,0,.6);color:#fff;font:12px/1.4 ui-monospace,Menlo,monospace;pointer-events:none;white-space:pre";
    document.body.appendChild(el);
  }
  const sh = frameStats.shown;
  const idle = sh.drawn < 0.5;
  const lines = [
    idle ? "idle: not drawing, nothing changed" : `${sh.ival.toFixed(1)} ms between frames (${(1000 / sh.ival).toFixed(0)} fps), ${sh.drawn.toFixed(0)} drawn a second`,
    !gpuTimer ? "GPU time: no timestamp queries here" : idle || sh.gpu < 0 ? "GPU –" : `GPU ${sh.gpu.toFixed(1)} ms a frame`,
    `${canvas.width}×${canvas.height}${dynScale < 1 ? ` (${dynScale}×)` : ""} · MSAA ${TIER.msaa}×`,
    `${phone ? "phone" : "desktop"} tier · ${OFF.size ? `off: ${[...OFF].join(",")}` : "all on"}`,
  ];
  el.textContent = lines.join("\n");
}

// The idle speed-up: what the last frame drawn showed, to tell when the next would be the same.
let lastSig = "";

function frame(now: number) {
  const dtf = Math.min(0.1, (now - last) / 1000);
  last = now;
  cam.update(now);
  streamNear();
  dynUpdate(now);
  const dpr = Math.min(window.devicePixelRatio || 1, DPR_CAP) * (SPEED.dyn ? dynScale : 1);
  const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
  const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const enc = device.createCommandEncoder();
  // the GPU's time for this frame (dynamic resolution, ?fps=1): a timestamp before its first pass and after its last
  const timerRb = gpuTimer ? (gpuTimer.rbs.find((x) => !x.busy) ?? null) : null;
  if (timerRb) enc.beginComputePass({ timestampWrites: { querySet: gpuTimer!.qs, beginningOfPassWriteIndex: 0 } }).end();
  let after: (() => void) | null = null;
  const r = run;
  if (r && !r.over) {
    const st = solver.latest;
    const ts = st ? st.t : 0;
    if (TEST || r.skip) r.T = T_MAX;
    else if (r.playing) r.T = Math.min(r.T + dtf * speed, ts + Math.max(0.25, dtf * speed * 2));
    const dtEst = st && st.dt > 0 ? st.dt : 0.05;
    const need = Math.ceil(Math.max(0, r.T - ts) / dtEst) + 2;
    solver.encode(enc, Math.min(MAX_STEPS, need), r.T);
    after = solver.readStatus(enc);
    if (st && st.done && !r.over) void finishRun();
  }
  // the powder cloud keeps time with the solver, and runs on once the dense snow has stopped
  let afterCloud: (() => void) | null = null;
  if (r && !TEST && cloud.geom) aimHead();
  const cloudLive = !!r && cloudOn && colorMode === 0 && !TEST && !!cloud.geom;
  if (r && !r.over && !TEST && !cloudLive) r.cloudMissed = true;
  if (r && cloudLive) r.cloudMax = Math.max(r.cloudMax, cloud.latest?.cells ?? 0);
  if (r && r.over && !TEST) noCloudNote(r);
  if (cloudLive) {
    const st = r!.over ? r!.status : solver.latest;
    const stopped = r!.over || !!(st && st.done);
    const adv = r!.playing || r!.skip ? Math.min(dtf * speed, 0.5) : 0;
    cloudClock += adv;
    if (stopped && adv > 0) {
      cloudOver += adv;
      cloud.runOn(cloudOver);
    }
    const cs = cloud.latest;
    if (!(stopped && cs && cs.cells === 0 && cloudOver > 3)) {
      const target = stopped ? (st?.t ?? 0) + cloudOver : r!.T;
      const n = Math.min(CLOUD_STEPS_MAX, Math.max(1, Math.ceil((target - (cs?.tCloud ?? 0)) / cloud.dt) + 1));
      cloud.step(enc, n);
      afterCloud = cloud.readStats(enc);
    }
  } else if (r && !r.over && !TEST && cloud.geom) {
    // no cloud to step, but the camera and the sound still follow the moving snow's center
    cloud.measure(enc);
    afterCloud = cloud.readStats(enc);
  }
  followCam(dtf);
  cam.keepClear(); // whatever moved it this frame (a flight, the chase, new ground streamed in)
  const view = cam.view(canvas.clientWidth / Math.max(1, canvas.clientHeight));
  if (r && !TEST) {
    const live = r.playing && !r.skip;
    if (!r.over) soundClock = Math.max(soundClock, r.T);
    else if (live) soundClock += Math.min(dtf * speed, 0.5);
    const cs = cloud.latest;
    if (cs && !r.over) {
      // the power the speed-squared part of Voellmy's friction (turbulence and collisions in the
      // flow) takes out of it, over the density: g u³ / ξ summed over the cells. The dry part,
      // snow sliding on snow, is left out: a big slow mass loses much power to it, quietly. The
      // sound comes from where that power is spent: the front while the front runs fast.
      const p = (9.81 * cs.cube * r.win.dx * r.win.dx) / r.xi;
      const at = cs.power ?? { x: cs.x, z: cs.z, spread: cs.spread };
      sound.push({ t: cs.tDense, x: at.x, y: (heightAt(at.x, at.z) ?? 0) + 10, z: at.z, p, speed: cs.speed, spread: at.spread });
    }
    if (r.over) sound.end();
    sound.frame({ t: soundClock, eye: view.eye, right: view.right, live, dt: dtf });
  } else sound.frame(null);
  if (SPEED.idle) {
    // nothing to draw if nothing that shows has changed: no run under way, no GPU work queued, no cloud
    // still moving, nothing the renderer put off, and the camera, the canvas, the hover and the
    // renderer's inputs as they were
    const busy = (!!r && !r.over) || !!after || !!afterCloud || (cloudLive && (cloud.latest?.cells ?? 0) > 0) || renderer.needsFrame;
    const p = cam.pose;
    const sig = [p.target[0], p.target[1], p.target[2], p.dist, p.bearing, p.tilt, canvas.width, canvas.height, hover, r ? `${r.kind}${r.k}${r.at}${r.over}` : "-", colorMode, cloudOn, renderer.version, scene].join("|");
    if (!busy && sig === lastSig) {
      frameCount.skipped++;
      hud(now);
      requestAnimationFrame(frame);
      return;
    }
    lastSig = sig;
  }
  frameStats.drawn++;
  frameCount.drawn++;
  renderer.draw(enc, view, {
    hover,
    selected: r && r.kind === "slope" ? r.k + 1 : 0,
    flow: !!r,
    over: !!r && r.over,
    path: !!r,
    colorMode,
    contourZ: scene === "ingraham" && r?.kind === "case" ? manifest.cases.ingraham2010.reported_toe_z : null,
    simT: r ? (r.over ? r.status?.t ?? 0 : solver.latest?.t ?? 0) : 0,
    showAreas: !r || colorMode !== 0,
    cloudT: cloudLive ? cloudClock : null,
  });
  if (timerRb) {
    enc.beginComputePass({ timestampWrites: { querySet: gpuTimer!.qs, endOfPassWriteIndex: 1 } }).end();
    enc.resolveQuerySet(gpuTimer!.qs, 0, 2, gpuTimer!.res, 0);
    enc.copyBufferToBuffer(gpuTimer!.res, 0, timerRb.buf, 0, 16);
    timerRb.busy = true;
  }
  device.queue.submit([enc.finish()]);
  if (timerRb) {
    timerRb.buf.mapAsync(GPUMapMode.READ).then(
      () => {
        const t = new BigInt64Array(timerRb.buf.getMappedRange());
        const ms = Number(t[1] - t[0]) / 1e6;
        timerRb.buf.unmap();
        timerRb.busy = false;
        if (ms > 0 && ms < 1000) frameStats.gpu.push(ms);
      },
      () => {
        timerRb.busy = false;
      },
    );
  }
  after?.();
  afterCloud?.();
  hud(now);
  requestAnimationFrame(frame);
}

/** Tell the next readings which way the flow's head runs: from the body's center toward the head
 * once they're apart, before that the flow's own heading. The front the last reading found, less
 * HEAD_DEPTH, is where the head starts. */
function aimHead() {
  const st = cloud.latest;
  let dx = 0;
  let dz = 0;
  if (st && st.weight > 0) {
    dx = st.u;
    dz = st.v;
    if (st.head && Math.hypot(st.head.x - st.x, st.head.z - st.z) > 50) {
      dx = st.head.x - st.x;
      dz = st.head.z - st.z;
    }
  }
  const L = Math.hypot(dx, dz);
  if (!st || L < 1e-6) {
    headDir = null;
    cloud.aim(0, 1, -1e9); // no way yet: all the moving snow is the head
    return;
  }
  headDir = [dx / L, dz / L];
  cloud.aim(headDir[0], headDir[1], st.front !== null ? st.front - HEAD_DEPTH : -1e9);
  // how fast the head moves, from its readings a little apart in the run's time
  if (st.head) {
    const h = headTrack;
    if (!h || st.tDense < h.t) headTrack = { t: st.tDense, x: st.head.x, z: st.head.z, vx: st.u, vz: st.v };
    else if (st.tDense > h.t + 0.1) {
      const dt = st.tDense - h.t;
      const a = 1 - Math.exp(-dt / 1.5);
      let vx = (st.head.x - h.x) / dt;
      let vz = (st.head.z - h.z) / dt;
      const sp = Math.hypot(vx, vz);
      if (sp > 80) {
        vx *= 80 / sp;
        vz *= 80 / sp;
      }
      headTrack = { t: st.tDense, x: st.head.x, z: st.head.z, vx: h.vx + (vx - h.vx) * a, vz: h.vz + (vz - h.vz) * a };
    }
  }
}

/** The camera rides with the avalanche: from the side of its head, low, with all of it in view from
 * its back to its front, easing out as it grows, until the snow has nearly stopped; then it stands
 * back where it started. Any drag, pinch or wheel hands the camera back. */
function followCam(dtf: number) {
  const r = run;
  if (!r || !chase.on || TEST || r.skip || cam.flying) return;
  const st = cloud.latest;
  const ds = r.over ? r.status : solver.latest;
  if (!st || !ds) return;
  if (!chase.ready) {
    chase.ready = true;
    chase.home = { ...cam.pose, target: [...cam.pose.target] as [number, number, number] };
  }
  if (r.over || (ds.peakMom > 0 && ds.mom < 0.1 * ds.peakMom && ds.t > 6)) {
    chase.on = false;
    if (chase.home) cam.flyTo(chase.home, 2200);
    return;
  }
  const p = cam.pose;
  if (!camGoal) camGoal = { x: p.target[0], y: p.target[1], z: p.target[2], b: p.bearing, d: p.dist, t: p.tilt, fx: p.target[0], fz: p.target[2] };
  const g = camGoal;
  const turn = (from: number, to: number) => ((((to - from) % 360) + 540) % 360) - 180;
  // Every part of the pose eases twice in a row toward what it wants: once into camGoal, and again
  // from there into the pose. A sudden change in what it wants (a new side to watch from, a ridge in
  // the way, the avalanche lengthening) then starts and stops the camera gently instead of jolting it.
  const k1 = 1 - Math.exp(-dtf / 0.4); // where it looks, and easing in
  const k2 = 1 - Math.exp(-dtf / 0.5); // the side it looks from
  const kOut = 1 - Math.exp(-dtf / (ZOOM_EASE / 2)); // easing out, slowly, as the avalanche grows
  // while the snow runs, work out what it wants; once it slows, the camera eases on to where it was
  // going and glides to a stop
  if (st.weight > 0 && st.speed >= 3) {
    // the head, and how fast it moves (the whole flow's mean until the head has been read twice)
    const hx = st.head?.x ?? st.x;
    const hz = st.head?.z ?? st.z;
    const vx = headTrack?.vx ?? st.u;
    const vz = headTrack?.vz ?? st.v;
    const hs = Math.hypot(vx, vz);
    // all of the avalanche so far: the snow 10 cm deep or more, moving or not, from its back to its
    // front. The front is led by 1.2 s of the run, plus what the run adds while the camera eases out
    // (ZOOM_EASE of wall time, so more of the run's time the faster it plays).
    const front = st.extent?.front ?? { x: hx, z: hz };
    const back = st.extent?.back ?? { x: hx, z: hz };
    const lead = 1.2 + ZOOM_EASE * speed;
    const fx = front.x + vx * lead;
    const fz = front.z + vz * lead;
    g.fx = front.x;
    g.fz = front.z;
    // aim halfway between its back and its led front
    const tx = (back.x + fx) / 2;
    const tz = (back.z + fz) / 2;
    const ty = heightAt(tx, tz) ?? g.y;
    // from the side and a little ahead (70 degrees off the head's heading), on the side the camera is
    // on already, unless the other side is a good deal nearer
    const heading = (Math.atan2(vx, -vz) * 180) / Math.PI;
    const a = Math.abs(turn(p.bearing, heading + 70));
    const b = Math.abs(turn(p.bearing, heading - 70));
    if (camSide === 0) camSide = a < b ? 1 : -1;
    else if (camSide === 1 && b + 40 < a) camSide = -1;
    else if (camSide === -1 && a + 40 < b) camSide = 1;
    // near enough to see the snow well (600 to 1,200 m, further the faster it runs), and far enough
    // to have all of it in view
    const nearD = Math.min(1200, Math.max(600, 420 + 13 * Math.max(hs, st.speed)));
    const ground = (x: number, z: number): [number, number, number] => [x, (heightAt(x, z) ?? p.target[1]) + 30, z];
    const wantD = Math.min(ZOOM_MAX, Math.max(nearD, fitDistance([ground(back.x, back.z), ground(fx, fz), ground(hx, hz)])));
    g.x += (tx - g.x) * k1;
    g.y += (ty - g.y) * k1;
    g.z += (tz - g.z) * k1;
    g.b = (g.b + turn(g.b, heading + 70 * camSide) * k2 + 360) % 360;
    g.d += (wantD - g.d) * (wantD > g.d ? kOut : k1);
  }
  p.target = [p.target[0] + (g.x - p.target[0]) * k1, p.target[1] + (g.y - p.target[1]) * k1, p.target[2] + (g.z - p.target[2]) * k1];
  p.bearing = (p.bearing + turn(p.bearing, g.b) * k2 + 360) % 360;
  p.dist += (g.d - p.dist) * (g.d > p.dist ? kOut : k1);
  // As low as 15 degrees, so the cloud stands up against what's behind it; raised just enough that
  // the eye stays well above the ground and no ridge hides the middle of the avalanche or its front.
  // It eases up to that quickly and back down slowly. (Stepping up whenever the view is
  // blocked, and sinking back every frame, would make it hop along ridgelines.)
  const fy = heightAt(g.fx, g.fz) ?? p.target[1];
  const sightOf = (q: number[]) => {
    const e = cam.eye();
    for (let i = 1; i <= 16; i++) {
      const f = i / 16;
      const x = q[0] + (e[0] - q[0]) * f;
      const z = q[2] + (e[2] - q[2]) * f;
      const h = heightAt(x, z);
      if (h !== null && h + (i === 16 ? 80 : 25) > q[1] + 30 + (e[1] - q[1] - 30) * f) return false;
    }
    return true;
  };
  const clearAt = (tilt: number) => {
    const keep = p.tilt;
    p.tilt = tilt;
    const ok = sightOf(p.target) && sightOf([g.fx, fy, g.fz]);
    p.tilt = keep;
    return ok;
  };
  let need = 15;
  if (!clearAt(15)) {
    let lo = 15;
    let hi = 17;
    while (hi < 75 && !clearAt(hi)) {
      lo = hi;
      hi = Math.min(75, hi + 2);
    }
    for (let i = 0; i < 4; i++) {
      const m = (lo + hi) / 2;
      if (clearAt(m)) hi = m;
      else lo = m;
    }
    need = Math.min(75, hi + 1); // a degree to spare, so a ridge at the edge of sight doesn't make it hunt
  }
  const up = 1 - Math.exp(-dtf / 0.15);
  const down = 1 - Math.exp(-dtf / 0.75);
  g.t += (need - g.t) * (need > g.t ? up : down);
  p.tilt += (g.t - p.tilt) * (g.t > p.tilt ? up : down);
  // and never into the ground, whatever the easing: lift at once if the eye is within 20 m of it
  for (let i = 0; i < 60; i++) {
    const e = cam.eye();
    const h = heightAt(e[0], e[2]);
    if (h === null || e[1] - h >= 20 || p.tilt >= 75) break;
    p.tilt = Math.min(75, p.tilt + 0.5);
    g.t = Math.max(g.t, p.tilt);
  }
}

/** How far off the camera must stand, looking as it does now, for every point to land within three
 * quarters of the way from the middle of the view to its edge. */
function fitDistance(points: [number, number, number][]): number {
  const p = cam.pose;
  const b = (p.bearing * Math.PI) / 180;
  const t = (p.tilt * Math.PI) / 180;
  const f = [-Math.cos(t) * Math.sin(b), -Math.sin(t), Math.cos(t) * Math.cos(b)]; // from the eye to the target
  const rl = Math.hypot(f[2], f[0]) || 1;
  const r = [-f[2] / rl, 0, f[0] / rl];
  const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  const tanY = Math.tan(cam.fovy / 2);
  const tanX = tanY * (canvas.clientWidth / Math.max(1, canvas.clientHeight));
  const m = 0.75;
  let d = 0;
  for (const q of points) {
    const v = [q[0] - p.target[0], q[1] - p.target[1], q[2] - p.target[2]];
    const x = v[0] * r[0] + v[1] * r[1] + v[2] * r[2];
    const y = v[0] * u[0] + v[1] * u[1] + v[2] * u[2];
    const z = v[0] * f[0] + v[1] * f[1] + v[2] * f[2];
    d = Math.max(d, Math.abs(x) / (m * tanX) - z, Math.abs(y) / (m * tanY) - z);
  }
  return d;
}

function hud(now: number) {
  const r = run;
  const st = r && !r.over ? solver.latest : r?.status ?? null;
  if (r && st) {
    const t = Math.min(st.t, T_MAX);
    $("clock").textContent = `${fmt(t, 1)} s`;
    $("live").textContent = r.over ? "" : `moving at up to ${fmt(st.speedNow, 0)} m/s · fastest so far ${fmt(st.maxSpeed, 0)} m/s`;
  } else if (!r) {
    $("clock").textContent = "";
    $("live").textContent = "";
  }
  // the summit's name
  const lab = $("summit");
  if (manifest && (scene === "rainier" || scene === "ingraham")) {
    const sm = manifest.summit;
    const p = cam.project([sm.x, 4392, sm.y], canvas.clientWidth, canvas.clientHeight);
    if (p) {
      lab.style.transform = `translate(${p[0]}px, ${p[1]}px)`;
      lab.style.display = "";
    } else lab.style.display = "none";
  } else lab.style.display = "none";
  void now;
}

function updatePlay() {
  const b = $("play");
  if (!run || run.over) b.textContent = "▶ Run it again";
  else b.textContent = run.playing ? "❚❚ Pause" : "▶ Play";
}

// ---------------------------------------------------------------- tests (headless checks)

const testRows: Record<string, unknown>[] = [];
let testQueue: number[] = [];

function testNext(r: Run) {
  const m = r.result!;
  if (r.kind === "slope") {
    const k = r.k;
    const g = (f: string) => slopes.get("atlas_" + f, k);
    testRows.push({
      k, cells: r.win.nx * r.win.ny, mu: r.mu, xi: r.xi,
      drop: m.drop, atlas_drop: g("drop_m"), reach: m.reach, atlas_reach: g("reach_m"), alpha: m.alpha, atlas_alpha: g("alpha_deg"),
      far: m.far, atlas_far: g("far_m"), max_speed: m.maxSpeed, atlas_max_speed: g("max_speed"), duration: m.duration, atlas_duration: g("duration_s"),
      steps: m.steps, atlas_steps: g("steps"), stopped: m.stopped ? 1 : 0, atlas_stopped: g("stopped"), mass_kept: m.massKept, atlas_mass_kept: g("mass_kept"),
      footprint: m.footprint, atlas_footprint: g("footprint_m2"), left: m.left ? 1 : 0, atlas_left: g("left"),
    });
  } else if (r.kind === "case") {
    testRows.push({ kind: "case", toe: m.toeZ, debris_toe: m.debrisToeZ, max_speed: m.maxSpeed, duration: m.duration, steps: m.steps, stopped: m.stopped, cpu: manifest.cases.ingraham2010.cpu_run });
  } else {
    testRows.push({ kind: "disc", drop: m.drop, reach: m.reach, max_speed: m.maxSpeed, duration: m.duration, stopped: m.stopped });
  }
  const w = window as unknown as { __rows: unknown[]; __done: boolean; __t0: number; __ms: number };
  w.__rows = testRows;
  const k = testQueue.shift();
  if (k === undefined) {
    w.__done = true;
    w.__ms = performance.now() - w.__t0;
    return;
  }
  void startSlope(k, { fly: false });
}

function startTests() {
  const w = window as unknown as { __rows: unknown[]; __done: boolean; __t0: number };
  w.__rows = testRows;
  w.__done = false;
  w.__t0 = performance.now();
  if (TEST === "parity") {
    const n = Number(params.get("n") ?? 40);
    const N = slopes.n;
    const ks: number[] = [];
    for (let i = 0; i < n; i++) ks.push(Math.floor(((i + 0.5) * N) / n));
    // and the longest atlas runs, which are the hardest
    const longest = Array.from({ length: N }, (_, k) => k).sort((a, b) => slopes.get("atlas_steps", b) - slopes.get("atlas_steps", a));
    for (const k of longest.slice(0, Number(params.get("long") ?? 5))) if (!ks.includes(k)) ks.push(k);
    testQueue = ks;
    void startSlope(testQueue.shift()!, { fly: false });
  } else if (TEST === "case") {
    void setScene("ingraham");
  } else if (TEST === "cone" || TEST === "gully") {
    void setScene(TEST);
  }
}

// ---------------------------------------------------------------- start

async function main() {
  if (!navigator.gpu) return noGpu();
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) return noGpu();
  const timing = (SPEED.dyn || SHOW_FPS) && adapter.features.has("timestamp-query");
  device = await adapter.requestDevice({
    requiredFeatures: timing ? ["timestamp-query"] : [],
    requiredLimits: { maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024), maxBufferSize: Math.min(adapter.limits.maxBufferSize, 256 * 1024 * 1024) },
  });
  if (timing) {
    gpuTimer = {
      qs: device.createQuerySet({ type: "timestamp", count: 2 }),
      res: device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
      rbs: [0, 1, 2, 3, 4, 5].map(() => ({ buf: device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false })),
    };
  }
  device.lost.then((info) => {
    loading(null);
    toast(`The graphics device was lost (${info.message || info.reason}). Reload the page.`, 60000);
  });
  device.addEventListener("uncapturederror", (e) => console.error("WebGPU:", (e as GPUUncapturedErrorEvent).error.message));
  try {
    (window as unknown as { __adapter: GPUAdapterInfo }).__adapter = adapter.info;
  } catch {
    /* not every browser has it */
  }
  renderer = new Renderer(device, canvas, TIER);
  solver = new Solver(device);
  cloud = new Cloud(device);
  renderer.cloud = cloud;
  (window as unknown as { __cloud: Cloud }).__cloud = cloud;
  (window as unknown as { __sound: Sound }).__sound = sound;
  (window as unknown as { __cam: OrbitCamera }).__cam = cam;
  // for checks: the run's flow now, the chase's state, and the ground's height
  Object.assign(window, {
    __flow: async () => {
      const r = run;
      if (!r || !solver.state) return null;
      const f = await solver.readFields();
      return { nx: r.win.nx, ny: r.win.ny, dx: r.win.dx, u0: r.win.u0, v0: r.win.v0, U: f.U, over: r.over, t: solver.latest?.t ?? 0 };
    },
    __chase: chase,
    __heightAt: heightAt,
    __run: () => run,
  });
  (window as unknown as { __letgo: (k: number) => void }).__letgo = (k: number) => void startSlope(k - 1);
  loading("Fetching the mountain");
  manifest = await data.loadManifest();
  [overview, labels, slopes, land, far] = await Promise.all([data.loadOverview(manifest), data.loadLabels(manifest), data.loadSlopes(manifest), data.loadLandcover(manifest), data.loadFar(manifest)]);
  setSun();
  tiles = new data.Tiles(manifest);
  const sm = manifest.summit;
  cam.pose = { target: [sm.x, 2600, sm.y], dist: 26000, bearing: 200, tilt: 30 };
  cam.ground = groundAt;
  wire();
  showSettings();
  if (phone) $("panel").classList.add("folded");
  const sunParam = params.get("sun");
  if (sunParam) {
    $<HTMLInputElement>("sun").value = sunParam;
    setSun();
  }
  const first = (params.get("scene") as Scene) || "rainier";
  const camParam = params.get("cam"); // x,z,dist,bearing,tilt (world meters and degrees), for checks
  await setScene(["rainier", "cone", "gully", "ingraham"].includes(first) ? first : "rainier");
  if (camParam) {
    const [cx, cz, dist, bearing, tilt] = camParam.split(",").map(Number);
    cam.stop();
    cam.pose = { target: [cx, heightAt(cx, cz) ?? 2000, cz], dist, bearing, tilt };
  }
  loading(null);
  requestAnimationFrame(frame);
  if (TEST) startTests();
  const k = params.get("slope");
  if (!TEST && k && scene === "rainier") void startSlope(Number(k) - 1);
}

function wire() {
  attachInput(canvas, cam, {
    tap(x, y) {
      const p = pick(x, y);
      if (!p) return;
      if (scene === "cone" || scene === "gully") {
        startDisc(p[0], p[1]);
        return;
      }
      const k = slopeAt(p[0], p[1]);
      if (k < 0) {
        toast("Tap inside one of the shaded slopes: those are the places steep enough for a slab to start.");
        return;
      }
      if (scene === "ingraham") {
        scene = "rainier";
        $<HTMLSelectElement>("scene").value = "rainier";
        document.body.dataset.scene = "rainier";
        $<HTMLInputElement>("depth").value = "1";
        showSettings();
      }
      void startSlope(k);
    },
    hover(x, y) {
      const now = performance.now();
      if (now - lastHover < 60 || !(scene === "rainier" || scene === "ingraham")) return;
      lastHover = now;
      const p = pick(x, y);
      hover = p ? slopeAt(p[0], p[1]) + 1 : 0;
      canvas.style.cursor = hover ? "pointer" : "grab";
    },
    moved() {
      chase.on = false; // the user has the camera now
    },
  });
  $<HTMLSelectElement>("scene").addEventListener("change", (e) => void setScene((e.target as HTMLSelectElement).value as Scene));
  let timer = 0;
  for (const id of ["depth", "mu", "xi", "coh", "radius", "table"]) {
    $<HTMLInputElement>(id).addEventListener("input", () => {
      showSettings();
      clearTimeout(timer);
      timer = window.setTimeout(restart, 280);
    });
  }
  $("reset").addEventListener("click", () => {
    $<HTMLInputElement>("depth").value = scene === "ingraham" ? String(manifest.cases.ingraham2010.slab.depth_m) : "1";
    $<HTMLInputElement>("table").checked = true;
    $<HTMLInputElement>("coh").value = String(manifest.atlas.cohesion_pa);
    showSettings();
    restart();
  });
  $("play").addEventListener("click", () => {
    if (!run) return;
    if (run.over) restart();
    else {
      run.playing = !run.playing;
      updatePlay();
    }
  });
  $("skip").addEventListener("click", () => {
    if (run && !run.over) {
      run.skip = true;
      run.playing = true;
      updatePlay();
    }
  });
  $<HTMLSelectElement>("speed").addEventListener("change", (e) => (speed = Number((e.target as HTMLSelectElement).value)));
  $<HTMLSelectElement>("color").addEventListener("change", (e) => {
    colorMode = Number((e.target as HTMLSelectElement).value) as 0 | 1 | 2;
    document.body.dataset.look = colorMode === 0 ? "real" : "sci";
  });
  $<HTMLInputElement>("sun").addEventListener("input", () => {
    showSun();
    clearTimeout(sunTimer);
    sunTimer = window.setTimeout(setSun, 60);
  });
  $<HTMLInputElement>("cloud").addEventListener("change", (e) => (cloudOn = (e.target as HTMLInputElement).checked));
  // a browser lets sound start only from a tap, click or key
  for (const ev of ["pointerdown", "pointerup", "touchend", "keydown", "click"]) window.addEventListener(ev, () => sound.unlock(), { capture: true, passive: true });
  $<HTMLInputElement>("sound").addEventListener("change", (e) => {
    sound.on = (e.target as HTMLInputElement).checked;
    if (sound.on) sound.unlock();
  });
  document.addEventListener("visibilitychange", () => {
    sound.visible(!document.hidden);
    lastSig = ""; // draw the next frame whatever: the page may have lost what it last showed
  });
  window.addEventListener("resize", () => (lastSig = ""));
  $<HTMLInputElement>("follow").addEventListener("change", (e) => {
    follow = (e.target as HTMLInputElement).checked;
    chase.on = follow && !!run && !run.over;
  });
  $("panel-toggle").addEventListener("click", () => $("panel").classList.toggle("folded"));
}

/** Keep the exact 10 m terrain under the part of the view nearest the camera. */
function streamNear() {
  if (!manifest || !(scene === "rainier" || scene === "ingraham") || nearBusy || TEST) return;
  if (cam.pose.dist > NEAR_DIST) {
    if (near) {
      near = null;
      renderer.setNear(null);
    }
    return;
  }
  const g = manifest.grid;
  // centered a little toward the camera, where the ground is closest and needs the detail most
  const b = (cam.pose.bearing * Math.PI) / 180;
  const shift = Math.min(cam.pose.dist * 0.3, NEAR_N * g.dx * 0.2);
  const cx = cam.pose.target[0] + Math.sin(b) * shift;
  const cz = cam.pose.target[2] - Math.cos(b) * shift;
  const snap = (x: number, max: number) => Math.min(Math.max(0, Math.round((x / g.dx - NEAR_N / 2) / NEAR_SNAP) * NEAR_SNAP), max);
  const c0 = snap(cx, g.nx - NEAR_N);
  const r0 = snap(cz, g.ny - NEAR_N);
  if (near && near.r0 === r0 && near.c0 === c0) return;
  nearBusy = true;
  tiles.region(r0, r0 + NEAR_N, c0, c0 + NEAR_N).then(
    (z) => {
      nearBusy = false;
      if (!(scene === "rainier" || scene === "ingraham")) return;
      near = { r0, c0, n: NEAR_N, z };
      renderer.setNear({ nx: NEAR_N, ny: NEAR_N, dx: g.dx, u0: c0 * g.dx, v0: r0 * g.dx, b: z });
    },
    () => {
      nearBusy = false;
    },
  );
}

/** The sun for the time on the slider, and the sky that goes with it. */
function setSun() {
  const hours = Number($<HTMLInputElement>("sun").value);
  const sun = sunAt(hours);
  renderer.setSky(skyTable(sun), sun.dir);
  showSun();
}

function showSun() {
  const hours = Number($<HTMLInputElement>("sun").value);
  const hh = Math.floor(hours);
  const mm = Math.round((hours - hh) * 60);
  const sun = sunAt(hours);
  $("sun-v").textContent = `${hh}:${String(mm).padStart(2, "0")} · sun ${fmt(sun.el)}° up, from the ${FACES[Math.round(sun.az / 45) % 8]}`;
}

function noGpu() {
  loading(null);
  $("nogpu").classList.add("on");
}

main().catch((e) => {
  console.error(e);
  loading(null);
  toast(`Something went wrong: ${e instanceof Error ? e.message : String(e)}`, 60000);
});
