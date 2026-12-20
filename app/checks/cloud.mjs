// How long the powder cloud lasts, and where its snow goes: run one slope with the cloud on and, every few
// seconds of the cloud's own clock, read the whole cloud back.
//
//   node checks/cloud.mjs [slope, default 4479] [seconds after the avalanche stops, default 900] [url]
//
// At each reading it prints the cloud's clock; the ice thrown up so far, in the cloud now, settled out and gone
// off the grid's edge (m3); the area drawn and how much of it lies more than 200 m from the avalanche's snow; the
// area whose column is thick from above (K phi >= 1) or a thin haze (K phi >= 0.1); the cloud's height, speed and
// density; and how far it reaches past the snow. The settling rate is the model's (cloud.wgsl), summed from the
// readings. Writes every reading and some pictures to checks/out-cloud/.

import { mkdirSync, writeFileSync } from "node:fs";
import { launch, open, serve } from "./browser.mjs";

const [slope = "4479", after = "900", url] = process.argv.slice(2);
const base = url ?? (await serve());
const out = new URL("out-cloud", import.meta.url).pathname;
mkdirSync(out, { recursive: true });
const browser = await launch();
const page = await open(browser, base, (msg) => console.log("error", msg), { viewport: { width: 1280, height: 720 } });
await page.addStyleTag({ content: "#bar,#panel,#hint,.place,#toast{display:none!important}" });
await page.evaluate(() => { const el = document.getElementById("speed"); el.value = "16"; el.dispatchEvent(new Event("change")); });
await page.evaluate((k) => window.__letgo(k), Number(slope));
await page.waitForFunction(() => !!window.__cloud?.geom, null, { timeout: 60000 });

const census = () => page.evaluate(async () => {
  const cl = window.__cloud;
  const g = cl.geom;
  const R = 1018, W_S = 0.3, R0 = 1.5, W_FALL = 0.6, K = 15000;
  const smooth = (a, b, x) => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };
  const dev = cl.device;
  const read = async (buf, bytes) => {
    const rb = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(buf, 0, rb, 0, bytes);
    dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const a = new Float32Array(rb.getMappedRange().slice(0));
    rb.destroy();
    return a;
  };
  const n = g.nx * g.ny;
  const s = await cl.readState();
  const fl = await window.__flow();
  const st = cl.latest;
  // the dense snow 10 cm deep or more, on the cloud's grid, and each cloud cell's distance from it
  const near = new Float32Array(n).fill(1e9);
  let toe = Infinity, denseHa = 0, footHa = 0;
  if (fl) {
    for (let c = 0; c < fl.nx * fl.ny; c++) {
      if (fl.U[c * 4] >= 0.1) denseHa += (fl.dx * fl.dx) / 1e4;
      if (fl.U[c * 4] >= 0.01) footHa += (fl.dx * fl.dx) / 1e4;
    }
    for (let di = 0; di < fl.ny; di++) for (let dj = 0; dj < fl.nx; dj++) {
      if (fl.U[(di * fl.nx + dj) * 4] < 0.01) continue;
      const x = fl.u0 + (dj + 0.5) * fl.dx, z = fl.v0 + (di + 0.5) * fl.dx;
      const j = Math.floor((x - g.u0) / g.dx), i = Math.floor((z - g.v0) / g.dx);
      if (i >= 0 && j >= 0 && i < g.ny && j < g.nx) { near[i * g.nx + j] = 0; toe = Math.min(toe, g.bed[i * g.nx + j]); }
    }
    // two-pass chamfer distance, in meters
    const d1 = g.dx, d2 = g.dx * Math.SQRT2;
    for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
      const k = i * g.nx + j;
      if (j > 0) near[k] = Math.min(near[k], near[k - 1] + d1);
      if (i > 0) {
        near[k] = Math.min(near[k], near[k - g.nx] + d1);
        if (j > 0) near[k] = Math.min(near[k], near[k - g.nx - 1] + d2);
        if (j < g.nx - 1) near[k] = Math.min(near[k], near[k - g.nx + 1] + d2);
      }
    }
    for (let i = g.ny - 1; i >= 0; i--) for (let j = g.nx - 1; j >= 0; j--) {
      const k = i * g.nx + j;
      if (j < g.nx - 1) near[k] = Math.min(near[k], near[k + 1] + d1);
      if (i < g.ny - 1) {
        near[k] = Math.min(near[k], near[k + g.nx] + d1);
        if (j < g.nx - 1) near[k] = Math.min(near[k], near[k + g.nx + 1] + d2);
        if (j > 0) near[k] = Math.min(near[k], near[k + g.nx - 1] + d2);
      }
    }
  }
  const A = g.dx * g.dx;
  let bi0 = 1e9, bi1 = -1, bj0 = 1e9, bj1 = -1;
  for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
    const k = i * g.nx + j;
    const m = s[k * 4], phi = Math.max(s[k * 4 + 1], 0);
    if (m < 1e-3) continue;
    const H = Math.max(m - R * phi, 0);
    if (H >= 0.5 && phi / Math.max(H, 0.1) >= 1e-7) { bi0 = Math.min(bi0, i); bi1 = Math.max(bi1, i); bj0 = Math.min(bj0, j); bj1 = Math.max(bj1, j); }
  }
  const inBox = (i, j) => bi1 >= 0 && i >= bi0 - 2 && i <= bi1 + 2 && j >= bj0 - 2 && j <= bj1 + 2;
  let shown = 0, iceShown = 0, offShown = 0;
  let ice = 0, settle = 0, edge = 0, drawn = 0, thick = 0, haze = 0, maxH = 0, hW = 0, capped = 0;
  let spW = 0, maxSp = 0, maxC = 0, cW = 0, off = 0, below = 0, iceDrawn = 0, reach = 0, lowest = Infinity;
  const Cs = [];
  for (let i = 0; i < g.ny; i++) for (let j = 0; j < g.nx; j++) {
    const k = i * g.nx + j;
    const m = s[k * 4], phi = Math.max(s[k * 4 + 1], 0);
    if (m < 1e-3 || phi <= 0) continue;
    const H = Math.max(m - R * phi, 0);
    const C = phi / Math.max(H, 0.1);
    const u = s[k * 4 + 2] / m, v = s[k * 4 + 3] / m;
    const sp = Math.hypot(u, v);
    ice += phi * A;
    const held = smooth(3, 8, sp);
    settle += (held * W_S * R0 + (1 - held) * W_FALL) * C * A; // m3/s
    // ice leaving through the grid's outer ring
    if (j === 0 && u < 0) edge += phi * -u * g.dx;
    if (j === g.nx - 1 && u > 0) edge += phi * u * g.dx;
    if (i === 0 && v < 0) edge += phi * -v * g.dx;
    if (i === g.ny - 1 && v > 0) edge += phi * v * g.dx;
    if (H >= 0.5 && C >= 1e-7) {
      drawn += A; iceDrawn += phi * A;
      if (inBox(i, j)) {
        shown += A; iceShown += phi * A; Cs.push([C, phi]);
        if (near[k] > 200) offShown += A;
        if (near[k] < 1e8) reach = Math.max(reach, near[k]);
        lowest = Math.min(lowest, g.bed[k]);
      }
    }
    if (K * phi >= 1) thick += A;
    if (K * phi >= 0.1) haze += A;
    if (H >= 0.5 && C >= 1e-7) maxH = Math.max(maxH, H);
    hW += H * phi;
    if (H >= 299) capped++;
    spW += sp * phi;
    if (H >= 0.5 && C >= 1e-7) maxSp = Math.max(maxSp, sp);
    maxC = Math.max(maxC, C);
    cW += C * phi;
    if (near[k] > 200) off += phi * A;
    if (g.bed[k] < toe) below += phi * A;
  }
  Cs.sort((a, b) => a[0] - b[0]);
  // the ice-weighted median ice fraction of the drawn cloud
  let acc = 0, medC = 0;
  const tot = Cs.reduce((a, c) => a + c[1], 0);
  for (const [C, phi] of Cs) { acc += phi; if (acc >= tot / 2) { medC = C; break; } }
  return {
    t: st ? st.tCloud : 0, tDense: st ? st.tDense : 0, over: fl ? fl.over : null, denseHa, footHa,
    shownHa: shown / 1e4, offShownHa: offShown / 1e4,
    reach, drop: Number.isFinite(lowest) && Number.isFinite(toe) ? toe - lowest : 0,
    ice, settle, edge, drawnHa: drawn / 1e4, thickHa: thick / 1e4, hazeHa: haze / 1e4,
    maxH, meanH: ice > 0 ? (hW * A) / ice : 0, capped, meanSp: ice > 0 ? (spW * A) / ice : 0, maxSp,
    maxRho: maxC * 917, meanRho: ice > 0 ? ((cW * A) / ice) * 917 : 0, medRho: medC * 917,
    off: ice > 0 ? off / ice : 0, below: ice > 0 ? below / ice : 0, toe,
  };
});

const rows = [];
let settled = 0, left = 0, prev = null, tStop = null, lastT = -1, stuck = 0;
const shots = [0, 60, 120, 300, 600, 900];
let shot = 0;
const runShots = [30, 60, 120, 180, 300, 420];
let runShot = 0;
const t0 = Date.now();
for (;;) {
  const r = await census();
  if (prev) {
    const dt = r.t - prev.t;
    settled += 0.5 * (r.settle + prev.settle) * dt;
    left += 0.5 * (r.edge + prev.edge) * dt;
  }
  r.settled = settled;
  r.left = left;
  r.fed = r.ice + settled + left;
  if (tStop === null && r.over) tStop = r.tDense;
  r.since = tStop === null ? null : r.t - tStop;
  rows.push(r);
  prev = r;
  const since = r.since === null ? "flow running" : `${r.since.toFixed(0)} s after the flow stopped`;
  console.log(
    `${r.t.toFixed(0)} s (${since}): snow ${r.footHa.toFixed(0)} ha (10 cm+ ${r.denseHa.toFixed(0)}) | shown ${r.shownHa.toFixed(0)} ha, ${r.offShownHa.toFixed(0)} of it 200 m+ off the snow | fed ${r.fed.toFixed(0)} m3, in cloud ${r.ice.toFixed(0)}, settled ${settled.toFixed(0)}, out the edge ${left.toFixed(0)} | ` +
    `drawn ${r.drawnHa.toFixed(0)} ha, thick from above ${r.thickHa.toFixed(0)} ha, haze ${r.hazeHa.toFixed(0)} ha | ` +
    `H max ${r.maxH.toFixed(0)} m, typical ${r.meanH.toFixed(0)} m, at cap ${r.capped} | speed typical ${r.meanSp.toFixed(1)}, max ${r.maxSp.toFixed(1)} m/s | ` +
    `snow max ${r.maxRho.toFixed(3)}, typical ${r.meanRho.toFixed(3)}, median drawn ${r.medRho.toFixed(4)} kg/m3 | off the dense snow ${(100 * r.off).toFixed(0)}%, below its toe ${(100 * r.below).toFixed(0)}%; drawn up to ${r.reach.toFixed(0)} m from it and ${r.drop.toFixed(0)} m below its toe`,
  );
  if (runShot < runShots.length && r.t >= runShots[runShot]) {
    await page.screenshot({ path: `${out}/run-${slope}-${runShots[runShot]}s.png` });
    runShot++;
  }
  if (r.since !== null && shot < shots.length && r.since >= shots[shot]) {
    await page.screenshot({ path: `${out}/life-${slope}-${shots[shot]}s.png` });
    shot++;
  }
  if (r.since !== null && r.since >= Number(after)) break;
  if (r.t === lastT) { if (++stuck > 8) { console.log("the cloud stopped stepping"); await page.screenshot({ path: `${out}/life-${slope}-frozen.png` }); break; } } else stuck = 0;
  lastT = r.t;
  if (Date.now() - t0 > 15 * 60 * 1000) { console.log("out of time"); break; }
  await page.waitForTimeout(r.since === null || r.since < 120 ? 400 : 1500);
}
writeFileSync(`${out}/life-${slope}.json`, JSON.stringify(rows));
await browser.close();
