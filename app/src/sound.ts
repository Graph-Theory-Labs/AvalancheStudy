// The avalanche's sound. It is made up: not recorded, and not simulated. It is filtered noise whose
// loudness follows the power that the speed-squared part of the solver's friction (Voellmy's turbulence
// and collisions) takes out of the moving snow, with a fixed share of it taken to become sound. The roar
// brightens with the snow's speed. The sound leaves the moving snow's center at the speed of sound, so it
// reaches the camera late (about 3 s a kilometer of the run's clock), weaker with distance, and duller,
// as air soaks up high notes over long distances. It only reads the numbers the follow camera reads, and
// never touches the solver.

type V3 = [number, number, number];
type F32 = Float32Array<ArrayBuffer>;

export interface Sample {
  t: number; // the run's clock, s
  x: number; // the moving snow's center, weighted by its momentum (world meters: x east, y up, z south)
  y: number;
  z: number;
  p: number; // the power its speed-squared friction takes out of it, over its density, m⁵/s³
  speed: number; // its speed, weighted the same way, m/s
  spread: number; // how far the moving snow lies from that center (rms), m
}

export interface Listener {
  t: number; // the run's clock now, s
  eye: number[];
  right: number[]; // the camera's right, for left and right
  live: boolean; // the run is playing: not paused, not skipping to the end
  dt: number; // wall seconds since the last frame
}

/** The speed of sound in air at about -5 °C, m/s. */
export const C_SOUND = 330;
/** A flow losing this much power to its speed-squared friction (over its density) sounds at the
 * reference level from R_REF meters. Sound power is taken as a fixed share of that. */
export const P_REF = 4e5;
const R_REF = 1000;

// the layers' levels at the reference (about -18 dBFS together, so close passes and knocks have
// room before the limiter), and the most the distance law may add close in
const BODY = 0.45;
const SUB = 0.15;
const HISS = 0.2;
const IMPACT = 0.25;
const CRACK = 0.4;
const A_MAX = 3;
/** Knocks a second of the run's clock from a flow at the reference power, moving fast. */
const IMPACT_RATE = 7;

/** Air soaks up high notes. ISO 9613-1 gives about 3.7 dB a kilometer at 1 kHz (10 °C, 70% humidity),
 * rising roughly as the 1.6th power of the frequency between 1 and 4 kHz. The roll-off is put where
 * the loss reaches 3 dB. */
export function airCutoff(r: number): number {
  const km = Math.max(r, 1) / 1000;
  return Math.min(16000, Math.max(160, 1000 * Math.pow(3 / (3.7 * km), 1 / 1.6)));
}

interface Chain {
  head: AudioNode; // where the noise goes in
  depth: GainNode; // where its slow swell goes in
  env: GainNode; // its level, set every frame
}

interface Graph {
  ctx: AudioContext;
  sum: GainNode;
  air: BiquadFilterNode[];
  pan: StereoPannerNode;
  send: GainNode;
  master: GainNode;
  out: GainNode;
  body: Chain & { lp: BiquadFilterNode };
  sub: Chain;
  hiss: Chain;
  brown: AudioBuffer;
  deep: AudioBuffer;
  white: AudioBuffer;
  swells: AudioBuffer[];
  knocks: AudioBuffer[];
  crack: AudioBuffer;
  running: AudioScheduledSourceNode[]; // this run's noise and swells
}

export class Sound {
  on = true;
  /** Per-frame numbers, kept while a check asks for them (set it to []). */
  log: Record<string, number>[] | null = null;
  private ctx: AudioContext | null = null;
  private g: Graph | null = null;
  private hist: Sample[] = [];
  private playing = false; // a run is under way (or its sound is still on its way)
  private ended = false; // the flow has stopped: no more samples
  private done = false; // and the last of it has reached the camera
  private heard = -Infinity; // the run's time now reaching the camera; it never goes back
  private crackDue = false;
  private volume = 0;
  private quiet = 0; // wall seconds with nothing to play
  private recent: number[] = []; // when the latest knocks were put on
  private rnd = rng(1);

  /** Call from a tap, click or key: browsers only let sound start from one. */
  unlock() {
    if (!this.on) return;
    if (!this.ctx) {
      const AC = window.AudioContext ?? (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
      if (!AC) return;
      let ctx: AudioContext;
      try {
        ctx = new AC({ latencyHint: "interactive" });
      } catch (e) {
        console.warn("No sound:", e);
        return;
      }
      this.ctx = ctx;
      // a silent blip, which some phones need before they let sound start
      const blip = ctx.createBufferSource();
      blip.buffer = ctx.createBuffer(1, 1, ctx.sampleRate);
      blip.connect(ctx.destination);
      blip.start();
      // the noise and the rest take a moment to make: not inside the tap, and in small pieces
      build(ctx).then(
        (g) => (this.g = g),
        (e) => console.warn("No sound:", e),
      );
    }
    if (this.ctx.state !== "running") void this.ctx.resume().catch(() => undefined);
  }

  /** The page was hidden or shown again. */
  visible(v: boolean) {
    const ctx = this.ctx;
    if (!ctx) return;
    if (!v) void ctx.suspend().catch(() => undefined);
    else if (this.on) void ctx.resume().catch(() => undefined);
  }

  get context(): AudioContext | null {
    return this.ctx;
  }

  /** What plays, after the limiter (for checks to listen to). */
  get output(): AudioNode | null {
    return this.g?.out ?? null;
  }

  /** A new run: forget the last one, and arm the crack of the slab letting go. */
  begin(volume: number) {
    this.hist = [];
    this.playing = true;
    this.ended = false;
    this.done = false;
    this.heard = -Infinity;
    this.crackDue = true;
    this.volume = volume;
    this.quiet = 0;
    const g = this.g;
    if (g) {
      const now = g.ctx.currentTime;
      for (const c of [g.body, g.sub, g.hiss]) to(c.env.gain, 0, now, 0.02);
      this.stopNoise(now + 0.1);
    }
  }

  /** No run any more (another scene): fade out. */
  stop() {
    this.playing = false;
    this.hist = [];
    const g = this.g;
    if (g) {
      const now = g.ctx.currentTime;
      to(g.master.gain, 0, now, 0.08);
      this.stopNoise(now + 0.5);
    }
  }

  /** A new reading of the moving snow, as it was at time ``s.t`` of the run. */
  push(s: Sample) {
    if (!this.playing || this.ended || !(s.p > 0)) return;
    const h = this.hist;
    if (h.length && s.t <= h[h.length - 1].t) return;
    // the slab at rest, where it lets go
    if (!h.length && s.t > 0) h.push({ ...s, t: 0, p: 0, speed: 0 });
    h.push(s);
  }

  /** The flow has stopped: after its last reading it falls silent. */
  end() {
    const h = this.hist;
    if (this.ended || !h.length) return;
    this.ended = true;
    const l = h[h.length - 1];
    h.push({ ...l, t: l.t + 0.6, p: 0, speed: 0 });
  }

  /** Once a frame: what reaches the camera now. ``null`` when there is no run. */
  frame(l: Listener | null) {
    const g = this.g;
    if (!g || g.ctx.state !== "running") return;
    const now = g.ctx.currentTime;
    const dt = l?.dt ?? 1 / 60;
    // open: the run plays and the sound is on; live: and some of the flow's sound is still to come
    // (after that the master stays open, so the echoes die away by themselves)
    const open = !!l && l.live && this.on && this.playing;
    const live = open && !this.done;
    let a = 0;
    let sp = 0;
    let r = 4000;
    let pan = 0;
    let p = 0;
    let held = false;
    let srcX = 0;
    let srcZ = 0;
    if (live && this.hist.length) {
      if (!g.running.length) this.startNoise();
      const before = this.heard;
      const now2 = this.heardAt(l.t, l.eye);
      held = now2 < before; // the camera is outrunning the sound: it hears nothing new
      this.heard = Math.max(before, now2);
      const t = this.heard;
      if (t >= 0) {
        const s = this.at(t);
        srcX = s.x;
        srcZ = s.z;
        const dx = s.x - l.eye[0], dy = s.y - l.eye[1], dz = s.z - l.eye[2];
        r = Math.hypot(dx, dy, dz);
        const reff = Math.sqrt(r * r + s.spread * s.spread + 900);
        p = Math.max(0, s.p);
        a = Math.min(A_MAX, Math.sqrt(p / P_REF) * (R_REF / reff));
        sp = s.speed;
        pan = clamp((dx * l.right[0] + dy * l.right[1] + dz * l.right[2]) / Math.max(r, 1), -1, 1) * 0.7;
        if (this.crackDue) {
          this.crackDue = false;
          this.crack(reff, now);
        }
        this.knocks(p, a, sp, t - Math.max(before, 0), dt, now);
        if (this.ended && t > this.hist[this.hist.length - 1].t) this.done = true;
      }
    }
    // nothing to play for a few seconds: stop the noise (the graph then sleeps)
    if (live) this.quiet = 0;
    else if ((this.quiet += dt) > 4 && g.running.length) this.stopNoise(now);
    const fast = clamp01(sp / 35);
    const body = a * BODY * (0.55 + 0.45 * fast);
    const sub = a * SUB;
    const hiss = a * HISS * clamp01((sp - 12) / 30) ** 2;
    const k = 0.07;
    to(g.body.env.gain, body, now, k);
    to(g.sub.env.gain, sub, now, k);
    to(g.hiss.env.gain, hiss, now, k);
    to(g.body.lp.frequency, Math.min(2600, 250 + 30 * sp), now, 0.15);
    const fa = airCutoff(r);
    for (const f of g.air) to(f.frequency, fa, now, 0.1);
    to(g.pan.pan, pan, now, 0.1);
    // further off, more of what reaches the camera has come around by the mountain's echoes
    to(g.send.gain, 0.22 + 0.33 * clamp01(Math.log2(Math.max(r, 300) / 300) / 5), now, 0.2);
    // the master follows playing and pausing; if frames stop coming, it fades by itself
    to(g.master.gain, open ? 1 : 0, now, open ? 0.04 : 0.1);
    if (open) g.master.gain.setTargetAtTime(0, now + 0.6, 0.25);
    this.log?.push({ ct: now, t: l?.t ?? 0, heard: this.heard, r, p, sp, a, fa, pan, body, sub, hiss, live: live ? 1 : 0, held: held ? 1 : 0, sx: srcX, sz: srcZ });
  }

  /** The run's time whose sound reaches the camera at time ``t``: it left the moving snow when the
   * snow was a sound's travel away. The snow moves far slower than sound, so this settles in a few
   * rounds. */
  private heardAt(t: number, eye: number[]): number {
    let tr = t;
    for (let i = 0; i < 4; i++) {
      const s = this.at(tr);
      tr = t - Math.hypot(s.x - eye[0], s.y - eye[1], s.z - eye[2]) / C_SOUND;
    }
    return tr;
  }

  /** The moving snow at time ``t`` of the run, between readings. */
  private at(t: number): Sample {
    const h = this.hist;
    if (t <= h[0].t) return h[0];
    if (t >= h[h.length - 1].t) return h[h.length - 1];
    let lo = 0;
    let hi = h.length - 1;
    while (hi - lo > 1) {
      const m = (lo + hi) >> 1;
      if (h[m].t <= t) lo = m;
      else hi = m;
    }
    const p = h[lo];
    const q = h[hi];
    const f = (t - p.t) / (q.t - p.t || 1);
    const mix = (x: number, y: number) => x + (y - x) * f;
    return { t, x: mix(p.x, q.x), y: mix(p.y, q.y), z: mix(p.z, q.z), p: mix(p.p, q.p), speed: mix(p.speed, q.speed), spread: mix(p.spread, q.spread) };
  }

  /** Blocks and lumps knocking as the snow runs: more of them the more snow and the faster it goes,
   * each as loud as the distance lets it be. */
  private knocks(p: number, a: number, sp: number, dtRun: number, dt: number, now: number) {
    const g = this.g!;
    if (a < 0.005 || dtRun <= 0) return;
    const rate = IMPACT_RATE * Math.min(1.5, Math.sqrt(p / P_REF)) * clamp01((sp - 3) / 20);
    let n = poisson(rate * dtRun, this.rnd);
    // no more than about ten a second, however fast the run plays
    this.recent = this.recent.filter((x) => x > now - 1);
    n = Math.min(n, 3, 10 - this.recent.length);
    for (let i = 0; i < n; i++) {
      const at = now + this.rnd() * Math.max(dt, 1 / 60);
      const src = new AudioBufferSourceNode(g.ctx, { buffer: g.knocks[Math.floor(this.rnd() * g.knocks.length)], playbackRate: 0.65 + 0.7 * this.rnd() });
      const amp = new GainNode(g.ctx, { gain: IMPACT * a * (0.25 + 0.75 * this.rnd() ** 2) });
      src.connect(amp).connect(g.sum);
      src.onended = () => amp.disconnect();
      src.start(at);
      this.recent.push(at);
    }
  }

  /** The slab breaking away, heard from ``reff`` meters: louder for a bigger slab. */
  private crack(reff: number, now: number) {
    const g = this.g!;
    const size = clamp(Math.pow(this.volume / 30000, 0.3), 0.35, 1.6);
    const src = new AudioBufferSourceNode(g.ctx, { buffer: g.crack });
    const amp = new GainNode(g.ctx, { gain: CRACK * size * Math.min(A_MAX, R_REF / reff) });
    src.connect(amp).connect(g.sum);
    src.onended = () => amp.disconnect();
    src.start(now + 0.005);
  }

  private startNoise() {
    startNoise(this.g!, this.rnd);
  }

  /** For checks: wall milliseconds this machine takes to make ``seconds`` of a loud run's sound
   * (every layer on, a knock every 0.15 s), offline. */
  async renderCost(seconds: number): Promise<number> {
    const fs = 44100;
    const ctx = new OfflineAudioContext(2, Math.round(seconds * fs), fs);
    const g = await build(ctx as unknown as AudioContext);
    startNoise(g, this.rnd);
    g.master.gain.value = 1;
    g.body.env.gain.value = BODY;
    g.sub.env.gain.value = SUB;
    g.hiss.env.gain.value = HISS;
    g.air[0].frequency.value = g.air[1].frequency.value = 1200;
    for (let t = 0.1; t < seconds; t += 0.15) {
      const src = new AudioBufferSourceNode(ctx, { buffer: g.knocks[Math.floor(this.rnd() * g.knocks.length)] });
      const amp = new GainNode(ctx, { gain: IMPACT });
      src.connect(amp).connect(g.sum);
      src.start(t);
    }
    const t0 = performance.now();
    await ctx.startRendering();
    return performance.now() - t0;
  }

  private stopNoise(at: number) {
    const g = this.g;
    if (!g) return;
    for (const s of g.running) {
      try {
        s.stop(at);
      } catch {
        /* already stopped */
      }
      s.onended = () => s.disconnect();
    }
    g.running = [];
  }
}

// ---------------------------------------------------------------- the graph

async function build(ctx: AudioContext): Promise<Graph> {
  const fs = ctx.sampleRate;
  const rnd = rng(20261206);
  const breathe = () => new Promise((res) => setTimeout(res, 0)); // let frames through between pieces
  // 6 s of noise, two channels half alike (some width), looping without a seam
  const n = Math.round(6 * fs);
  const w1 = white(n, rnd), w2 = white(n, rnd);
  await breathe();
  // falling 6 dB an octave above 250 Hz (the roar) and above 70 Hz (the rumble under it)
  const brown = stereo(ctx, loopLowpass(w1, 250, fs), loopLowpass(blend(w1, w2, 0.5), 250, fs), 0.25);
  await breathe();
  const deep = stereo(ctx, loopLowpass(w2, 70, fs), loopLowpass(blend(w2, w1, 0.5), 70, fs), 0.25);
  await breathe();
  const w3 = white(n, rnd);
  const whiteBuf = stereo(ctx, w3, blend(w3, white(n, rnd), 0.5), 0.25);
  await breathe();
  // slow swells (under 1 Hz), different lengths so they never line up
  const swells = [13, 17, 19].map((sec) => swell(ctx, sec, rnd));
  await breathe();
  const knocks = Array.from({ length: 6 }, () => knock(ctx, rnd));
  const crack = crackBuffer(ctx, rnd);
  await breathe();
  const ir = echoes(ctx, rnd);
  await breathe();

  const sum = new GainNode(ctx, { gain: 1 });
  const air = [0, 1].map(() => new BiquadFilterNode(ctx, { type: "lowpass", frequency: 2000, Q: 0.6 }));
  const pan = new StereoPannerNode(ctx, { pan: 0 });
  const send = new GainNode(ctx, { gain: 0.3 });
  const verb = new ConvolverNode(ctx, { buffer: ir });
  const master = new GainNode(ctx, { gain: 0 });
  const floor = new BiquadFilterNode(ctx, { type: "highpass", frequency: 35, Q: 0.7 });
  const limiter = new DynamicsCompressorNode(ctx, { threshold: -3, knee: 0, ratio: 20, attack: 0.002, release: 0.15 });
  const out = new GainNode(ctx, { gain: 0.89 }); // 1 dB under full scale, for what slips past the limiter
  sum.connect(air[0]).connect(air[1]);
  air[1].connect(pan).connect(master);
  air[1].connect(send).connect(verb).connect(master);
  master.connect(floor).connect(limiter).connect(out).connect(ctx.destination);

  // each layer: noise → filters → a slow swell → its level
  const chain = (head: AudioNode, tail: AudioNode, depth: number): Chain => {
    const am = new GainNode(ctx, { gain: 1 });
    const env = new GainNode(ctx, { gain: 0 });
    tail.connect(am).connect(env).connect(sum);
    const d = new GainNode(ctx, { gain: depth });
    d.connect(am.gain);
    return { head, depth: d, env };
  };
  // the roar: deep noise, brighter the faster the snow runs
  const bodyLp = new BiquadFilterNode(ctx, { type: "lowpass", frequency: 600, Q: 0.5 });
  const body = { ...chain(bodyLp, bodyLp, 0.35), lp: bodyLp };
  // the rumble under it, driven a little into distortion so small speakers carry it as overtones
  const subLp = new BiquadFilterNode(ctx, { type: "lowpass", frequency: 160, Q: 0.7 });
  const drive = new GainNode(ctx, { gain: 3 });
  const shaper = new WaveShaperNode(ctx, { curve: tanhCurve(2.5), oversample: "2x" });
  subLp.connect(drive).connect(shaper);
  const sub = chain(subLp, shaper, 0.5);
  // the hiss of snow dust, which only carries a few hundred meters
  const hissHp = new BiquadFilterNode(ctx, { type: "highpass", frequency: 1800, Q: 0.6 });
  const hiss = chain(hissHp, hissHp, 0.6);

  return { ctx, sum, air, pan, send, master, out, body, sub, hiss, brown, deep, white: whiteBuf, swells, knocks, crack, running: [] };
}

/** The run's noise and its slow swells, started at random points of their loops. */
function startNoise(g: Graph, rnd: () => number) {
  const ctx = g.ctx;
  const t = ctx.currentTime + 0.01;
  const play = (buf: AudioBuffer, into: AudioNode, rate: number) => {
    const s = new AudioBufferSourceNode(ctx, { buffer: buf, loop: true, playbackRate: rate });
    s.connect(into);
    s.start(t, rnd() * buf.duration);
    g.running.push(s);
  };
  play(g.brown, g.body.head, 1);
  play(g.deep, g.sub.head, 0.8);
  play(g.white, g.hiss.head, 1);
  play(g.swells[0], g.body.depth, 1);
  play(g.swells[1], g.sub.depth, 1);
  play(g.swells[2], g.hiss.depth, 1);
}

/** Parameter ``p`` heads for ``v`` from now, settling with time constant ``k`` seconds. */
function to(p: AudioParam, v: number, now: number, k: number) {
  p.cancelScheduledValues(now);
  p.setTargetAtTime(v, now, k);
}

function stereo(ctx: AudioContext, l: F32, r: F32, rms: number): AudioBuffer {
  const b = ctx.createBuffer(2, l.length, ctx.sampleRate);
  b.copyToChannel(scaleTo(l, rms), 0);
  b.copyToChannel(scaleTo(r, rms), 1);
  return b;
}

function swell(ctx: AudioContext, seconds: number, rnd: () => number): AudioBuffer {
  const fs = 8000;
  let x = white(Math.round(seconds * fs), rnd);
  x = loopLowpass(loopLowpass(x, 0.6, fs), 0.6, fs);
  scaleTo(x, 0.45);
  for (let i = 0; i < x.length; i++) x[i] = clamp(x[i], -1, 1);
  const b = ctx.createBuffer(1, x.length, fs);
  b.copyToChannel(x, 0);
  return b;
}

/** A block or lump of snow knocking: a short, dull burst of noise over a low thud. */
function knock(ctx: AudioContext, rnd: () => number): AudioBuffer {
  const fs = ctx.sampleRate;
  const n = Math.round(0.9 * fs);
  const fc = 180 + 500 * rnd();
  const tau = 0.04 + 0.16 * rnd();
  const f0 = 55 + 55 * rnd();
  const thud = 0.3 + 0.6 * rnd();
  const p = Math.exp((-2 * Math.PI * fc) / fs);
  const nz = new Float32Array(n);
  let s1 = 0;
  let s2 = 0;
  for (let i = 0; i < n; i++) {
    s1 = (1 - p) * (rnd() * 2 - 1) + p * s1;
    s2 = (1 - p) * s1 + p * s2;
    nz[i] = s2;
  }
  scaleTo(nz, 0.3);
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const t = i / fs;
    const on = 1 - Math.exp(-t / 0.002);
    x[i] = on * (nz[i] * Math.exp(-t / tau) + thud * Math.sin(2 * Math.PI * f0 * t) * Math.exp(-t / (1.8 * tau)));
  }
  peakTo(x, 0.9);
  const b = ctx.createBuffer(1, n, fs);
  b.copyToChannel(x, 0);
  return b;
}

/** The slab breaking away: a sharp snap and a few smaller ones, a boom, and a short rumble. */
function crackBuffer(ctx: AudioContext, rnd: () => number): AudioBuffer {
  const fs = ctx.sampleRate;
  const n = Math.round(2.5 * fs);
  const x = new Float32Array(n);
  const snaps = [0, ...Array.from({ length: 5 }, () => 0.01 + 0.09 * rnd())];
  const deep = loopLowpass(white(n, rnd), 60, fs);
  scaleTo(deep, 0.3);
  for (let i = 0; i < n; i++) {
    const t = i / fs;
    let v = 0;
    for (let k = 0; k < snaps.length; k++) {
      const u = t - snaps[k];
      if (u >= 0 && u < 0.05) v += (k === 0 ? 1 : 0.45) * (rnd() * 2 - 1) * Math.exp(-u / (k === 0 ? 0.006 : 0.003));
    }
    const f = 48 - 12 * Math.min(t, 1);
    v += 0.8 * Math.sin(2 * Math.PI * f * t) * (1 - Math.exp(-t / 0.006)) * Math.exp(-t / 0.45);
    v += 1.2 * deep[i] * (1 - Math.exp(-t / 0.05)) * Math.exp(-t / 0.7);
    x[i] = v;
  }
  peakTo(x, 0.95);
  const b = ctx.createBuffer(1, n, fs);
  b.copyToChannel(x, 0);
  return b;
}

/** The mountain's echoes: a dark, fading wash with a few late returns off far walls. */
function echoes(ctx: AudioContext, rnd: () => number): AudioBuffer {
  const fs = ctx.sampleRate;
  const n = Math.round(1.8 * fs);
  const b = ctx.createBuffer(2, n, fs);
  for (let ch = 0; ch < 2; ch++) {
    const x = new Float32Array(n);
    let s = 0;
    for (let i = 0; i < n; i++) {
      const t = i / fs;
      const k = Math.min(0.985, 0.4 + 0.3 * t); // darker as it goes
      s = (1 - k) * (rnd() * 2 - 1) + k * s;
      x[i] = s * Math.sqrt((1 + k) / (1 - k)) * 0.3 * Math.exp(-t / 0.5) * Math.min(1, t / 0.04);
    }
    for (let e = 0; e < 5; e++) {
      const t0 = 0.25 + 1.3 * rnd();
      const at = Math.round(t0 * fs);
      const amp = 0.35 * Math.exp(-t0 / 1.2) * (0.5 + rnd());
      let q = 0;
      for (let j = 0; j < 0.12 * fs && at + j < n; j++) {
        q = 0.15 * (rnd() * 2 - 1) + 0.85 * q;
        x[at + j] += amp * q * 3 * Math.exp(-j / (0.03 * fs));
      }
    }
    b.copyToChannel(x, ch);
  }
  return b;
}

function tanhCurve(k: number): F32 {
  const n = 1024;
  const c = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const x = (i / (n - 1)) * 2 - 1;
    c[i] = Math.tanh(k * x) / Math.tanh(k);
  }
  return c;
}

// ---------------------------------------------------------------- small helpers

function rng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** White noise with unit variance. */
function white(n: number, rnd: () => number): F32 {
  const x = new Float32Array(n);
  for (let i = 0; i < n; i++) x[i] = (rnd() * 2 - 1) * 1.7320508;
  return x;
}

/** ``c`` of ``a`` and the rest of ``b``: two noises correlated by ``c``. */
function blend(a: F32, b: F32, c: number): F32 {
  const s = Math.sqrt(1 - c * c);
  const x = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) x[i] = c * a[i] + s * b[i];
  return x;
}

/** A one-pole low-pass, run twice around the loop so the end flows into the start. */
function loopLowpass(x: F32, fc: number, fs: number): F32 {
  const p = Math.exp((-2 * Math.PI * fc) / fs);
  const y = new Float32Array(x.length);
  let s = 0;
  for (let pass = 0; pass < 2; pass++) {
    for (let i = 0; i < x.length; i++) {
      s = (1 - p) * x[i] + p * s;
      y[i] = s;
    }
  }
  return y;
}

function scaleTo(x: F32, rms: number): F32 {
  let e = 0;
  for (let i = 0; i < x.length; i++) e += x[i] * x[i];
  const k = rms / Math.sqrt(e / x.length || 1);
  for (let i = 0; i < x.length; i++) x[i] *= k;
  return x;
}

function peakTo(x: F32, peak: number) {
  let m = 0;
  for (let i = 0; i < x.length; i++) m = Math.max(m, Math.abs(x[i]));
  const k = peak / (m || 1);
  for (let i = 0; i < x.length; i++) x[i] *= k;
}

/** A Poisson count with mean ``m``. */
function poisson(m: number, rnd: () => number): number {
  if (m <= 0) return 0;
  const L = Math.exp(-Math.min(m, 30));
  let k = 0;
  let p = rnd();
  while (p > L && k < 30) {
    k++;
    p *= rnd();
  }
  return k;
}

const clamp = (x: number, a: number, b: number) => Math.min(b, Math.max(a, x));
const clamp01 = (x: number) => clamp(x, 0, 1);
