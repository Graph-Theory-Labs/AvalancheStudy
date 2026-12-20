// Where a frame of the page spends its time, headless (docs/performance.md). It changes nothing in the page: it
// wraps the page's WebGPU calls and its frame callback from outside.
//
//   node checks/perf.mjs <case> <out.json> [key=value ...]
//   node checks/perf.mjs near near.json target=9
//
// Cases: far (the opening view, still), mid (6 km off, still), near (1.5 km off, still), orbit, zoom, pan (the
// near view, the camera driven every frame through its own rotate, zoom and pan), hover (the mouse moving over
// the near view), run (a slope let go, the chase camera on).
//
// Keys:
//   preset=desktop|phone|mac|laptop1x   the window (desktop is 1,280 x 800 at a pixel ratio of 2; phone is
//                                       402 x 874 at 3, which the page caps at 2)
//   secs=10, warm=4                     the seconds measured, and the seconds before them
//   slope=4479, speed=4, cloud=1, color=0   the run
//   cam=x,z,dist,bearing,tilt           another view
//   q=off=all                           more of the page's URL parameters, joined with semicolons
//   ts=1, inside=1, insideCompute=0     GPU timestamps per pass, per draw and per dispatch
//   prof=0, uncapped=0, extra=flags     a CPU profile, frames as fast as they come, more browser flags
//   target=9 or load=N                  the filler (below)
//   url=...                             another copy of the page
//
// It measures:
//   - the frame callback's own JavaScript time (the wrappers add about 0.5 ms with ts=1, so take CPU times
//     from ts=0 runs);
//   - the interval between frames;
//   - each submit's time until onSubmittedWorkDone, which is 4 to 5 ms over the GPU's own work;
//   - with ts=1, each pass's GPU time from timestamp queries, and with inside=1 each draw's;
//   - Chrome's own counters of script, style, layout and task time;
//   - an NVIDIA card's clock and load (nvidia-smi), to read the timings against.
//
// The filler keeps the GPU's clock steady. An RTX 3090 drops to 1.2 GHz with its memory at half speed when it has
// little to do, and a frame then takes half as long again. With target=9, a compute pass is submitted after each
// frame has finished on the GPU, never overlapping it, and sized to bring the GPU's work to 9 ms a frame. That holds
// the 3090 at about 1.9 GHz in every case. Leave it out when the GPU is already fully loaded.

import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
import { GPU_ARGS, launch, loaded, serve } from "./browser.mjs";

const [which, outPath, ...kv] = process.argv.slice(2);
const opt = { load: "0", target: "0", q: "", preset: "desktop", secs: "10", warm: "4", slope: "4479", speed: "4", cloud: "1", color: "0", ts: "1", inside: "1", insideCompute: "0", prof: "0", uncapped: "0", extra: "", url: "" };
for (const a of kv) {
  const i = a.indexOf("=");
  opt[a.slice(0, i)] = a.slice(i + 1);
}
const PRESETS = {
  desktop: { viewport: { width: 1280, height: 800 }, deviceScaleFactor: 2 }, // 2,560 x 1,600
  mac: { viewport: { width: 1512, height: 860 }, deviceScaleFactor: 2 }, // a 14" MacBook Pro's browser window
  laptop1x: { viewport: { width: 1280, height: 720 }, deviceScaleFactor: 1 },
  phone: { viewport: { width: 402, height: 874 }, deviceScaleFactor: 3, isMobile: true, hasTouch: true }, // the page caps it at 2
};
const CAMS = { near: "16400,14800,1500,200,40", mid: "16000,15000,6000,220,35" };
const query = (() => {
  const q = new URLSearchParams();
  if (which === "run") q.set("slope", opt.slope);
  const cam = opt.cam || (which === "near" || which === "orbit" || which === "zoom" || which === "pan" || which === "hover" ? CAMS.near : which === "mid" ? CAMS.mid : "");
  if (cam) q.set("cam", cam);
  for (const [k, v] of new URLSearchParams((opt.q || "").replaceAll(";", "&"))) q.set(k, v);
  return q.toString() ? "?" + q.toString() : "";
})();

const args = [...GPU_ARGS, "--enable-webgpu-developer-features"];
if (opt.uncapped === "1") args.push("--disable-gpu-vsync", "--disable-frame-rate-limit");
if (opt.extra) args.push(...opt.extra.split(","));
const base = opt.url || (await serve());
const browser = await launch(args);
const page = await browser.newPage(PRESETS[opt.preset]);
const errors = [];
page.on("pageerror", (e) => errors.push(e.message));
page.on("console", (m) => {
  if (m.type() === "error") errors.push(m.text());
});

await page.addInitScript((o) => {
  const S = (window.__perf = { on: false, frame: 0, cpu: [], raf: [], sub: [], ts: [], input: [], hover: [], draws: [], tsOk: false, inside: false });
  const raf0 = window.requestAnimationFrame.bind(window);
  S.raf0 = raf0;
  window.requestAnimationFrame = function (cb) {
    return raf0((t) => {
      const a = performance.now();
      cb(t);
      const b = performance.now();
      if (S.on) {
        S.cpu.push(b - a);
        S.raf.push(t);
      }
    });
  };
  if (!("gpu" in navigator)) return;
  const want = o.ts ? ["timestamp-query", ...(o.inside || o.insideCompute ? ["chromium-experimental-timestamp-query-inside-passes"] : [])] : [];
  const reqDev = GPUAdapter.prototype.requestDevice;
  GPUAdapter.prototype.requestDevice = async function (desc = {}) {
    const f = want.filter((x) => this.features.has(x));
    const d = await reqDev.call(this, { ...desc, requiredFeatures: [...new Set([...(desc.requiredFeatures || []), ...f])] });
    S.dev = d;
    S.tsOk = d.features.has("timestamp-query");
    S.inside = d.features.has("chromium-experimental-timestamp-query-inside-passes") && typeof GPURenderPassEncoder.prototype.writeTimestamp === "function";
    return d;
  };
  const viewInfo = new WeakMap();
  const createView = GPUTexture.prototype.createView;
  GPUTexture.prototype.createView = function (d) {
    const v = createView.call(this, d);
    viewInfo.set(v, { layer: d?.baseArrayLayer ?? 0, format: this.format, samples: this.sampleCount, w: this.width, h: this.height });
    return v;
  };
  const pool = [];
  const recOf = new WeakMap();
  const passOf = new WeakMap();
  const cbRec = new WeakMap();
  const N = 2048;
  function getRec(enc) {
    let r = recOf.get(enc);
    if (r) return r;
    r = pool.find((p) => !p.busy);
    if (!r) {
      if (pool.length >= 24) return null;
      r = {
        qs: S.dev.createQuerySet({ type: "timestamp", count: N }),
        res: S.dev.createBuffer({ size: N * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }),
        rd: S.dev.createBuffer({ size: N * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }),
      };
      pool.push(r);
    }
    r.busy = true;
    r.q = 0;
    r.marks = [];
    r.frame = S.frame;
    recOf.set(enc, r);
    return r;
  }
  function classify(d) {
    const ca = (d.colorAttachments || []).filter(Boolean);
    if (ca.length === 0) {
      const vi = viewInfo.get(d.depthStencilAttachment?.view);
      return `shadow${vi ? vi.layer : "?"}`;
    }
    if (d.depthStencilAttachment) return "main";
    if (ca[0].loadOp === "load") return "composite";
    const vi = viewInfo.get(ca[0].view);
    if (vi && vi.format === "rgba16float") return "cloudMarch";
    return "render";
  }
  // every pass's geometry and size, timed or not
  const brp = GPUCommandEncoder.prototype.beginRenderPass;
  GPUCommandEncoder.prototype.beginRenderPass = function (d) {
    if (!S.on) return brp.call(this, d);
    const mark = { name: classify(d), draws: [] };
    const ca = (d.colorAttachments || []).filter(Boolean);
    const vi = viewInfo.get(ca[0]?.view ?? d.depthStencilAttachment?.view);
    if (vi) mark.size = `${vi.w}x${vi.h}x${vi.samples}`;
    let r = null;
    if (S.tsOk && o.ts) {
      r = getRec(this);
      if (r && r.q + 2 > N) r = null;
    }
    let p;
    if (r) {
      mark.b = r.q;
      mark.e = r.q + 1;
      r.q += 2;
      r.marks.push(mark);
      p = brp.call(this, { ...d, timestampWrites: { querySet: r.qs, beginningOfPassWriteIndex: mark.b, endOfPassWriteIndex: mark.e } });
    } else p = brp.call(this, d);
    passOf.set(p, { r, mark, pipe: "", inside: !!(r && S.inside && o.inside) });
    (S.cur ??= []).push(mark);
    return p;
  };
  const bcp = GPUCommandEncoder.prototype.beginComputePass;
  GPUCommandEncoder.prototype.beginComputePass = function (d) {
    if (!S.on) return bcp.call(this, d);
    const mark = { name: d?.label || "compute", draws: [] };
    let r = null;
    if (S.tsOk && o.ts) {
      r = getRec(this);
      if (r && r.q + 2 > N) r = null;
    }
    let p;
    if (r) {
      mark.b = r.q;
      mark.e = r.q + 1;
      r.q += 2;
      r.marks.push(mark);
      p = bcp.call(this, { ...(d || {}), timestampWrites: { querySet: r.qs, beginningOfPassWriteIndex: mark.b, endOfPassWriteIndex: mark.e } });
    } else p = bcp.call(this, d);
    passOf.set(p, { r, mark, pipe: "", inside: !!(r && S.inside && o.insideCompute) });
    (S.cur ??= []).push(mark);
    return p;
  };
  const dispatch0 = GPUComputePassEncoder.prototype.dispatchWorkgroups;
  for (const P of [GPURenderPassEncoder, GPUComputePassEncoder]) {
    const sp = P.prototype.setPipeline;
    P.prototype.setPipeline = function (pl) {
      const x = passOf.get(this);
      if (x) x.pipe = pl.label || "?";
      return sp.call(this, pl);
    };
    for (const fn of ["draw", "drawIndexed", "dispatchWorkgroups"]) {
      if (!P.prototype[fn]) continue;
      const orig = P.prototype[fn];
      P.prototype[fn] = function (...a) {
        const out = orig.apply(this, a);
        const x = passOf.get(this);
        if (x) {
          const dr = { pipe: x.pipe, fn, n: a[0], inst: fn === "dispatchWorkgroups" ? (a[1] ?? 1) * (a[2] ?? 1) : a[1] ?? 1 };
          if (x.inside && x.r.q < N) {
            this.writeTimestamp(x.r.qs, x.r.q);
            dr.q = x.r.q;
            x.r.q++;
          }
          x.mark.draws.push(dr);
        }
        return out;
      };
    }
  }
  const fin = GPUCommandEncoder.prototype.finish;
  GPUCommandEncoder.prototype.finish = function (d) {
    const r = recOf.get(this);
    if (r && r.q > 0) {
      this.resolveQuerySet(r.qs, 0, r.q, r.res, 0);
      this.copyBufferToBuffer(r.res, 0, r.rd, 0, r.q * 8);
    }
    const cb = fin.call(this, d);
    if (r) {
      if (r.q > 0) cbRec.set(cb, r);
      else r.busy = false;
    }
    return cb;
  };
  const sub = GPUQueue.prototype.submit;
  GPUQueue.prototype.submit = function (bufs) {
    const t = performance.now();
    const recs = [];
    const hasMain = !!S.cur && S.cur.some((m) => m.name === "main");
    for (const b of bufs) {
      const r = cbRec.get(b);
      if (r) recs.push(r);
    }
    const out = sub.call(this, bufs);
    if (S.on) {
      this.onSubmittedWorkDone().then(() => S.sub.push(performance.now() - t));
      if (S.cur) S.draws.push(S.cur);
    }
    S.cur = null;
    for (const r of recs) {
      const n = r.q;
      r.rd.mapAsync(GPUMapMode.READ, 0, n * 8).then(
        () => {
          const a = new BigInt64Array(r.rd.getMappedRange(0, n * 8));
          const ms = (i) => Number(a[i] - a[0]) / 1e6;
          const passes = r.marks.map((m) => {
            const p = { name: m.name, ms: ms(m.e) - ms(m.b), at: ms(m.b) };
            const timed = m.draws.filter((x) => x.q !== undefined);
            if (timed.length) {
              let prev = ms(m.b);
              const by = {};
              for (const x of timed) {
                const tq = ms(x.q);
                by[x.pipe] = (by[x.pipe] ?? 0) + (tq - prev);
                prev = tq;
              }
              by["(end of pass)"] = ms(m.e) - prev;
              p.by = by;
            }
            return p;
          });
          const end = Math.max(...r.marks.map((m) => ms(m.e)));
          S.ts.push({ frame: r.frame, span: end, passes });
          r.rd.unmap();
          r.busy = false;
        },
        () => {
          r.busy = false;
        },
      );
    }
    if ((o.load > 0 || o.target > 0) && S.dev && hasMain) {
      if (!S.fill) {
        const mod = S.dev.createShaderModule({ code: `
          @group(0) @binding(0) var<storage, read_write> o: array<f32>;
          @group(0) @binding(1) var<uniform> iters: vec4u;
          @compute @workgroup_size(256) fn main(@builtin(global_invocation_id) g: vec3u) {
            var x = f32(g.x) * 1e-6;
            for (var i = 0u; i < iters.x; i++) { x = fma(x, 1.0000001, 1e-7); }
            if (x == 12345.0) { o[0] = x; }
          }` });
        const pipe = S.dev.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "main" } });
        const buf = S.dev.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE });
        const ub = S.dev.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        S.fill = { pipe, ub, bind: S.dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }, { binding: 1, resource: { buffer: ub } }] }) };
      }
      // a fixed size (load = loop count), or enough to bring the frame's GPU work up to ``target`` ms
      // (about 1,660 loops a millisecond at an RTX 3090's full clock, with the count read from a uniform)
      const last = S.ts.length ? S.ts[S.ts.length - 1].passes.reduce((a, p) => a + p.ms, 0) : S.lastWork ?? 2;
      if (S.ts.length) S.lastWork = last;
      const n = o.target > 0 ? Math.round(1660 * Math.max(0.3, o.target - last)) : Math.round(o.load / 10);
      S.dev.queue.writeBuffer(S.fill.ub, 0, new Uint32Array([n, 0, 0, 0]));
      // only once the frame's own work is done, so the two never overlap on the GPU
      const queue = this;
      this.onSubmittedWorkDone().then(() => {
        const e = S.dev.createCommandEncoder();
        const cp = bcp.call(e);
        cp.setPipeline(S.fill.pipe);
        cp.setBindGroup(0, S.fill.bind);
        dispatch0.call(cp, 4096);
        cp.end();
        sub.call(queue, [fin.call(e)]);
      });
    }
    S.frame++;
    return out;
  };
  // the camera, driven every frame (outside the timed frame callback)
  S.drive = (mode) => {
    const cam = window.__cam;
    const canvas = document.getElementById("view");
    let k = 0;
    S.driving = true;
    const step = () => {
      if (!S.driving) return;
      const a = performance.now();
      const dir = Math.floor(k / 120) % 2 === 0 ? 1 : -1;
      if (mode === "orbit") cam.rotate(4, 0);
      else if (mode === "zoom") cam.zoom(Math.exp(0.012 * (Math.floor(k / 90) % 2 === 0 ? -1 : 1)));
      else if (mode === "pan") cam.pan(6 * dir, 0, canvas.clientHeight);
      else if (mode === "hover") {
        const x = canvas.clientWidth * (0.3 + 0.4 * (0.5 + 0.5 * Math.sin(k / 40)));
        const y = canvas.clientHeight * (0.35 + 0.3 * (0.5 + 0.5 * Math.cos(k / 53)));
        const r = canvas.getBoundingClientRect();
        const t0 = performance.now();
        canvas.dispatchEvent(new PointerEvent("pointermove", { clientX: r.left + x, clientY: r.top + y, pointerType: "mouse", pointerId: 1, bubbles: true }));
        S.hover.push(performance.now() - t0);
      }
      k++;
      if (S.on) S.input.push(performance.now() - a);
      raf0(step);
    };
    raf0(step);
  };
}, { ts: opt.ts === "1", inside: opt.inside === "1", insideCompute: opt.insideCompute === "1", load: Number(opt.load), target: Number(opt.target) });

await page.goto(base + query);
await loaded(page);
const info = await page.evaluate(() => ({
  vendor: window.__adapter?.vendor,
  phone: matchMedia("(pointer: coarse)").matches && Math.min(screen.width, screen.height) < 820,
  dpr: window.devicePixelRatio,
  tsOk: window.__perf.tsOk,
  inside: window.__perf.inside,
}));
if (which === "run") {
  await page.evaluate(
    ({ speed, cloud, color }) => {
      const sp = document.getElementById("speed");
      sp.value = speed;
      sp.dispatchEvent(new Event("change"));
      const c = document.getElementById("cloud");
      if ((cloud === "1") !== c.checked) {
        c.checked = cloud === "1";
        c.dispatchEvent(new Event("change"));
      }
      const col = document.getElementById("color");
      if (col.value !== color) {
        col.value = color;
        col.dispatchEvent(new Event("change"));
      }
    },
    { speed: opt.speed, cloud: opt.cloud, color: opt.color },
  );
} else if (opt.color !== "0") {
  await page.evaluate((color) => {
    const col = document.getElementById("color");
    col.value = color;
    col.dispatchEvent(new Event("change"));
  }, opt.color);
}
if (["orbit", "zoom", "pan", "hover"].includes(which)) {
  await page.waitForTimeout(1500); // the near ground streams in first
  await page.evaluate((m) => window.__perf.drive(m), which);
}
await page.waitForTimeout(Number(opt.warm) * 1000);

const cdp = await page.context().newCDPSession(page);
await cdp.send("Performance.enable");
if (opt.prof === "1") {
  await cdp.send("Profiler.enable");
  await cdp.send("Profiler.setSamplingInterval", { interval: 200 });
  await cdp.send("Profiler.start");
}
const smi = spawn("nvidia-smi", ["--query-gpu=clocks.gr,utilization.gpu,power.draw,clocks.mem", "--format=csv,noheader,nounits", "-lms", "250"]);
smi.on("error", () => {}); // no NVIDIA tools: the clock is left out
const smiRows = [];
smi.stdout.on("data", (b) => {
  for (const line of b.toString().trim().split("\n")) {
    const [clk, util, pw, mem] = line.split(",").map((x) => Number(x));
    if (isFinite(clk)) smiRows.push({ clk, util, pw, mem });
  }
});
const m0 = Object.fromEntries((await cdp.send("Performance.getMetrics")).metrics.map((m) => [m.name, m.value]));
await page.evaluate(() => {
  const S = window.__perf;
  S.cpu = [];
  S.raf = [];
  S.sub = [];
  S.ts = [];
  S.input = [];
  S.hover = [];
  S.draws = [];
  S.on = true;
});
await page.waitForTimeout(Number(opt.secs) * 1000);
const S = await page.evaluate(() => {
  const S = window.__perf;
  S.on = false;
  S.driving = false;
  const c = window.__cloud?.latest;
  return { cpu: S.cpu, raf: S.raf, sub: S.sub, ts: S.ts, input: S.input, hover: S.hover, draws: S.draws.slice(-30), cloudCells: c?.cells ?? null, canvas: [document.getElementById("view").width, document.getElementById("view").height] };
});
const m1 = Object.fromEntries((await cdp.send("Performance.getMetrics")).metrics.map((m) => [m.name, m.value]));
let profile = null;
if (opt.prof === "1") profile = (await cdp.send("Profiler.stop")).profile;
smi.kill();
await browser.close();

// ---------------------------------------------------------------- summary
const q = (arr, p) => {
  if (!arr.length) return null;
  const s = [...arr].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.floor(p * s.length))];
};
const stats = (arr) => (arr.length ? { n: arr.length, med: +q(arr, 0.5).toFixed(3), p90: +q(arr, 0.9).toFixed(3), p99: +q(arr, 0.99).toFixed(3), max: +Math.max(...arr).toFixed(3), mean: +(arr.reduce((a, b) => a + b, 0) / arr.length).toFixed(3) } : null);
const dts = S.raf.slice(1).map((t, i) => t - S.raf[i]);
const frames = S.raf.length;
const per = (name) => ((m1[name] ?? 0) - (m0[name] ?? 0)) * 1000 / Math.max(1, frames); // ms a frame
// per-pass and per-draw GPU time, the median over frames
const passNames = new Set();
const drawNames = new Set();
for (const f of S.ts) for (const p of f.passes) {
  passNames.add(p.name);
  if (p.by) for (const k of Object.keys(p.by)) drawNames.add(`${p.name}/${k}`);
}
const passStats = {};
for (const n of passNames) {
  const v = S.ts.map((f) => f.passes.filter((p) => p.name === n).reduce((a, p) => a + p.ms, 0));
  const present = S.ts.filter((f) => f.passes.some((p) => p.name === n)).length;
  passStats[n] = { ...stats(v), frac: +(present / Math.max(1, S.ts.length)).toFixed(3) };
}
const drawStats = {};
for (const n of drawNames) {
  const [pn, dn] = n.split("/");
  const v = S.ts.map((f) => f.passes.filter((p) => p.name === pn && p.by && p.by[dn] !== undefined).reduce((a, p) => a + p.by[dn], 0));
  drawStats[n] = stats(v);
}
const sumPasses = S.ts.map((f) => f.passes.reduce((a, p) => a + p.ms, 0));
// geometry a frame, from the last frames' draws
const geom = {};
for (const frame of S.draws.slice(-1)) for (const m of frame) for (const d of m.draws) {
  const k = `${m.name}/${d.pipe}`;
  geom[k] = (geom[k] ?? 0) + (d.fn === "dispatchWorkgroups" ? d.n * d.inst : d.n * d.inst);
}
const passSizes = {};
for (const frame of S.draws.slice(-1)) for (const m of frame) passSizes[m.name] = m.size ?? "";
const smiS = { memMHz: q(smiRows.map((r) => r.mem), 0.5), clockMHz: q(smiRows.map((r) => r.clk), 0.5), util: q(smiRows.map((r) => r.util), 0.5), powerW: q(smiRows.map((r) => r.pw), 0.5) };

const out = {
  base, case: which, query, opt, info, canvas: S.canvas, errors: errors.slice(0, 10),
  frames, fps: +(1000 / (q(dts, 0.5) || 1)).toFixed(1),
  frameInterval: stats(dts), cpuFrame: stats(S.cpu), input: stats(S.input), hoverHandler: stats(S.hover),
  gpuSubmitToDone: stats(S.sub), gpuSpan: stats(S.ts.map((f) => f.span)), gpuSumPasses: stats(sumPasses),
  passes: passStats, draws: drawStats, geometryLastFrame: geom, passSizes,
  chromePerFrame: { scriptMs: +per("ScriptDuration").toFixed(3), layoutMs: +per("LayoutDuration").toFixed(3), styleMs: +per("RecalcStyleDuration").toFixed(3), taskMs: +per("TaskDuration").toFixed(3) },
  clocks: smiS, cloudCells: S.cloudCells,
  gpuMsPerSecond: +(S.ts.reduce((a, f) => a + f.passes.reduce((x, p) => x + p.ms, 0), 0) / Number(opt.secs)).toFixed(2),
};
if (profile) {
  // inclusive and self time per function, over the window
  const byId = new Map(profile.nodes.map((n) => [n.id, n]));
  const parent = new Map();
  for (const n of profile.nodes) for (const c of n.children ?? []) parent.set(c, n.id);
  const name = (n) => `${n.callFrame.functionName || "(anon)"}${n.callFrame.url ? ":" + n.callFrame.lineNumber : ""}`;
  const incl = {};
  const self = {};
  for (let i = 0; i < profile.samples.length; i++) {
    const dt = (profile.timeDeltas[i + 1] ?? 0) / 1000;
    let id = profile.samples[i];
    const leaf = name(byId.get(id));
    self[leaf] = (self[leaf] ?? 0) + dt;
    const seen = new Set();
    while (id !== undefined) {
      const nm = name(byId.get(id));
      if (!seen.has(nm)) {
        incl[nm] = (incl[nm] ?? 0) + dt;
        seen.add(nm);
      }
      id = parent.get(id);
    }
  }
  const top = (o) => Object.entries(o).sort((a, b) => b[1] - a[1]).slice(0, 40).map(([k, v]) => [k, +(v / Math.max(1, frames)).toFixed(4)]);
  out.profilePerFrameMs = { inclusive: top(incl), self: top(self) };
}
writeFileSync(outPath, JSON.stringify(out, null, 1));
const f = (s) => (s ? `${s.med} (p90 ${s.p90})` : "-");
console.log(`${which} ${opt.preset} ${S.canvas.join("x")} phone=${info.phone} ts=${info.tsOk}/${info.inside}: ${frames} frames, ${out.fps} fps; cpu ${f(out.cpuFrame)} ms; gpu submit-to-done ${f(out.gpuSubmitToDone)}; gpu passes ${f(out.gpuSumPasses)} ms; GPU ${smiS.clockMHz}/${smiS.memMHz} MHz ${smiS.util}% ${smiS.powerW} W`);
for (const [k, v] of Object.entries(passStats)) console.log(`  ${k.padEnd(12)} ${String(v.med).padStart(8)} ms  (p90 ${v.p90}, in ${(v.frac * 100).toFixed(0)}% of frames)  ${passSizes[k] ?? ""}`);
for (const [k, v] of Object.entries(drawStats)) if (v && v.med > 0.005) console.log(`    ${k.padEnd(34)} ${String(v.med).padStart(8)} ms`);
if (errors.length) console.log("errors:", errors.slice(0, 3));
