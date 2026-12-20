// An orbit camera: it looks at a target from a compass bearing, a tilt above the horizon and a
// distance. World axes: x east, y up, z south (meters).
//
// It never goes into the ground. Under the ground the renderer's hidden layers show: each coarser
// copy of the terrain is dropped 300 m under the finer one that covers it, so from below it looks
// like a second mountain under the first. So wherever the eye goes, it keeps CLEARANCE meters over
// the highest ground within RIM meters of it: tilting down into a slope stops where the eye meets
// it (and the tilt asked for comes back once the slope is behind), zooming in stops short of the
// ground, and anything else that would take it lower (a pan, a flight, the chase) lifts it, target
// and all.

type V3 = [number, number, number];

const CLEARANCE = 20;
const RIM = 15;
const MIN_TILT = 6;
const MAX_TILT = 88;

const sub = (a: V3, b: V3): V3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a: V3, b: V3): V3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a: V3): V3 => {
  const l = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / l, a[1] / l, a[2] / l];
};

interface Pose {
  target: V3;
  bearing: number; // degrees: the camera sits this way from the target (0 = north of it)
  tilt: number; // degrees above the horizon
  dist: number; // meters
}

export class OrbitCamera {
  pose: Pose = { target: [0, 0, 0], bearing: 200, tilt: 32, dist: 20000 };
  fovy = (40 * Math.PI) / 180;
  near = 5;
  minDist = 250;
  maxDist = 80000;
  /** The ground's height at (x, z) anywhere, past the edges of the data too; until it is set, the
   * camera goes anywhere. */
  ground: ((x: number, z: number) => number) | null = null;
  private anim: { from: Pose; to: Pose; t0: number; ms: number } | null = null;
  /** The tilt the reader last asked for, and the one put in its place while the ground was in the way. */
  private want: { tilt: number; set: number } | null = null;

  eye(): V3 {
    const { target, bearing, tilt, dist } = this.pose;
    const b = (bearing * Math.PI) / 180;
    const t = (tilt * Math.PI) / 180;
    return [target[0] + dist * Math.cos(t) * Math.sin(b), target[1] + dist * Math.sin(t), target[2] - dist * Math.cos(t) * Math.cos(b)];
  }

  private basis(): { e: V3; f: V3; r: V3; u: V3 } {
    const e = this.eye();
    const f = norm(sub(this.pose.target, e));
    const r = norm(cross(f, [0, 1, 0]));
    const u = cross(r, f);
    return { e, f, r, u };
  }

  /** Column-major view-projection, reversed depth with an infinite far plane. */
  viewProj(aspect: number): Float32Array {
    const { e, f, r, u } = this.basis();
    const view = [
      r[0], u[0], -f[0], 0,
      r[1], u[1], -f[1], 0,
      r[2], u[2], -f[2], 0,
      -(r[0] * e[0] + r[1] * e[1] + r[2] * e[2]), -(u[0] * e[0] + u[1] * e[1] + u[2] * e[2]), f[0] * e[0] + f[1] * e[1] + f[2] * e[2], 1,
    ];
    const g = 1 / Math.tan(this.fovy / 2);
    const proj = [g / aspect, 0, 0, 0, 0, g, 0, 0, 0, 0, 0, -1, 0, 0, this.near, 0];
    const out = new Float32Array(16);
    for (let c = 0; c < 4; c++) {
      for (let rr = 0; rr < 4; rr++) {
        let s = 0;
        for (let k = 0; k < 4; k++) s += proj[k * 4 + rr] * view[c * 4 + k];
        out[c * 4 + rr] = s;
      }
    }
    return out;
  }

  /** Everything the renderer needs about the view. */
  view(aspect: number) {
    const { e, f, r, u } = this.basis();
    const tanY = Math.tan(this.fovy / 2);
    return { viewProj: this.viewProj(aspect), eye: e as number[], right: r as number[], up: u as number[], fwd: f as number[], tanX: tanY * aspect, tanY, target: [...this.pose.target] as number[], dist: this.pose.dist };
  }

  /** A ray through a point of the canvas (CSS pixels). */
  ray(x: number, y: number, w: number, h: number): { o: V3; d: V3 } {
    const { e, f, r, u } = this.basis();
    const g = Math.tan(this.fovy / 2);
    const nx = ((2 * x) / w - 1) * g * (w / h);
    const ny = (1 - (2 * y) / h) * g;
    return { o: e, d: norm([f[0] + r[0] * nx + u[0] * ny, f[1] + r[1] * nx + u[1] * ny, f[2] + r[2] * nx + u[2] * ny]) };
  }

  /** Where a world point lands on the canvas (CSS pixels), or null behind the camera. */
  project(p: V3, w: number, h: number): [number, number] | null {
    const { e, f, r, u } = this.basis();
    const d = sub(p, e);
    const z = d[0] * f[0] + d[1] * f[1] + d[2] * f[2];
    if (z <= 1) return null;
    const g = Math.tan(this.fovy / 2);
    const x = (d[0] * r[0] + d[1] * r[1] + d[2] * r[2]) / (z * g * (w / h));
    const y = (d[0] * u[0] + d[1] * u[1] + d[2] * u[2]) / (z * g);
    return [((x + 1) / 2) * w, ((1 - y) / 2) * h];
  }

  flyTo(to: Partial<Pose>, ms = 1200) {
    this.anim = { from: { ...this.pose, target: [...this.pose.target] as V3 }, to: { ...this.pose, ...to }, t0: performance.now(), ms };
  }

  /** Advance the flight; true while it moves. */
  update(now: number): boolean {
    if (!this.anim) return false;
    const { from, to, t0, ms } = this.anim;
    const x = Math.min(1, (now - t0) / ms);
    const k = x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
    const lerp = (a: number, b: number) => a + (b - a) * k;
    let db = to.bearing - from.bearing;
    db = ((db + 540) % 360) - 180;
    this.pose = {
      target: [lerp(from.target[0], to.target[0]), lerp(from.target[1], to.target[1]), lerp(from.target[2], to.target[2])],
      bearing: from.bearing + db * k,
      tilt: lerp(from.tilt, to.tilt),
      dist: Math.exp(lerp(Math.log(from.dist), Math.log(to.dist))),
    };
    if (x >= 1) this.anim = null;
    return true;
  }

  stop() {
    this.anim = null;
  }

  /** True while a flight is under way. */
  get flying(): boolean {
    return this.anim !== null;
  }

  rotate(dxPx: number, dyPx: number) {
    this.stop();
    const p = this.pose;
    p.bearing = (p.bearing - dxPx * 0.25 + 360) % 360;
    // the tilt asked for: the last one asked, while the ground still holds the camera above it
    // (unless something else has moved the camera since); tilting up starts from where it is
    let want = this.want && this.want.set === p.tilt ? this.want.tilt : p.tilt;
    if (dyPx > 0) want = Math.max(want, p.tilt);
    want = Math.max(MIN_TILT, Math.min(MAX_TILT, want + dyPx * 0.2));
    p.tilt = want;
    if (this.short() > 0) this.raiseTilt();
    this.want = { tilt: want, set: p.tilt };
    this.keepClear();
  }

  zoom(factor: number) {
    this.stop();
    this.want = null; // a tilt held up by the ground is the reader's own from here on
    this.pivotOnGround();
    const p = this.pose;
    const was = p.dist;
    // within the limits, but never pushed back by zooming in (a cliff can stand nearer than
    // minDist) or pulled in by zooming out
    p.dist = factor < 1 ? Math.max(Math.min(this.minDist, was), was * factor) : Math.min(Math.max(this.maxDist, was), was * factor);
    if (factor < 1 && this.short() > 0) {
      // stop where the eye still clears the ground, if it did where it was
      const want = p.dist;
      p.dist = was;
      if (this.short() > 0) p.dist = want;
      else {
        let lo = want;
        let hi = was;
        for (let i = 0; i < 16; i++) {
          const m = Math.sqrt(lo * hi);
          p.dist = m;
          if (this.short() > 0) lo = m;
          else hi = m;
        }
        p.dist = hi;
      }
    }
    this.keepClear();
  }

  pan(dxPx: number, dyPx: number, viewH: number) {
    this.stop();
    this.want = null;
    const s = (2 * this.pose.dist * Math.tan(this.fovy / 2)) / viewH;
    const b = (this.pose.bearing * Math.PI) / 180;
    // screen right is east-ish turned by the bearing; screen up moves the target away from the camera
    const right: V3 = [-Math.cos(b), 0, -Math.sin(b)];
    const away: V3 = [-Math.sin(b), 0, Math.cos(b)];
    const t = this.pose.target;
    this.pose.target = [t[0] - right[0] * dxPx * s + away[0] * dyPx * s, t[1], t[2] - right[2] * dxPx * s + away[2] * dyPx * s];
    this.keepClear();
  }

  /** How many meters the eye is short of its clearance over the ground; 0 or less when it's clear. */
  private short(): number {
    const g = this.ground;
    if (!g) return 0;
    const e = this.eye();
    let h = g(e[0], e[2]);
    for (let k = 0; k < 8; k++) {
      const a = (k * Math.PI) / 4;
      h = Math.max(h, g(e[0] + RIM * Math.cos(a), e[2] + RIM * Math.sin(a)));
    }
    return h + CLEARANCE - e[1];
  }

  /** Lift the camera, target and all, straight up until the eye clears the ground; the view's
   * direction stays as it is. Called after every change of the pose, and once a frame. */
  keepClear() {
    const s = this.short();
    if (s > 0) {
      const t = this.pose.target;
      this.pose.target = [t[0], t[1] + s, t[2]];
    }
  }

  /** Raise the tilt to the least that clears the ground, if any tilt up to MAX_TILT does. */
  private raiseTilt() {
    const p = this.pose;
    const keep = p.tilt;
    p.tilt = MAX_TILT;
    if (this.short() > 0) {
      p.tilt = keep; // the target lies too deep for any tilt: keepClear lifts it instead
      return;
    }
    let lo = keep;
    let hi = MAX_TILT;
    for (let i = 0; i < 14; i++) {
      const m = (lo + hi) / 2;
      p.tilt = m;
      if (this.short() > 0) lo = m;
      else hi = m;
    }
    p.tilt = hi;
  }

  /** Move the target along the line of sight onto the ground there, keeping the eye where it is,
   * so the view doesn't change but zooming closes on the ground in the middle of the view: not on
   * a point inside the mountain (the opening view looks at one) or in the air. */
  private pivotOnGround() {
    const g = this.ground;
    if (!g) return;
    const e = this.eye();
    const d = norm(sub(this.pose.target, e));
    const at = (t: number) => e[1] + d[1] * t - g(e[0] + d[0] * t, e[2] + d[2] * t); // over the ground
    let prev = 0;
    let t = 0;
    while (t < this.maxDist) {
      t += Math.max(3, t * 0.003);
      if (at(t) < 0) {
        let lo = prev;
        let hi = t;
        for (let k = 0; k < 30; k++) {
          const m = (lo + hi) / 2;
          if (at(m) < 0) hi = m;
          else lo = m;
        }
        if (lo < 1) return; // the eye is at the ground already: a target on it would leave no view
        this.pose.target = [e[0] + d[0] * lo, e[1] + d[1] * lo, e[2] + d[2] * lo];
        this.pose.dist = lo;
        return;
      }
      prev = t;
    }
  }
}

export interface InputHandlers {
  tap(x: number, y: number): void;
  hover(x: number, y: number): void;
  moved(): void;
}

/** Mouse, touch and pen: drag turns, right drag or two fingers pan, the wheel or a pinch zooms. */
export function attachInput(canvas: HTMLCanvasElement, cam: OrbitCamera, h: InputHandlers) {
  const pts = new Map<number, { x: number; y: number }>();
  let downAt = { x: 0, y: 0, t: 0 };
  let traveled = 0;
  let mode: "rotate" | "pan" = "rotate";
  let pinch = 0;
  canvas.style.touchAction = "none";
  canvas.addEventListener("contextmenu", (e) => e.preventDefault());
  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    pts.set(e.pointerId, { x: e.offsetX, y: e.offsetY });
    if (pts.size === 1) {
      downAt = { x: e.offsetX, y: e.offsetY, t: performance.now() };
      traveled = 0;
      mode = e.button === 2 || e.shiftKey ? "pan" : "rotate";
    }
    if (pts.size === 2) {
      const [a, b] = [...pts.values()];
      pinch = Math.hypot(a.x - b.x, a.y - b.y);
    }
  });
  canvas.addEventListener("pointermove", (e) => {
    const p = pts.get(e.pointerId);
    if (!p) {
      if (e.pointerType === "mouse") h.hover(e.offsetX, e.offsetY);
      return;
    }
    const dx = e.offsetX - p.x;
    const dy = e.offsetY - p.y;
    traveled += Math.abs(dx) + Math.abs(dy);
    if (pts.size === 1) {
      if (mode === "pan") cam.pan(dx, dy, canvas.clientHeight);
      else cam.rotate(dx, dy);
    } else if (pts.size === 2) {
      p.x = e.offsetX;
      p.y = e.offsetY;
      const [a, b] = [...pts.values()];
      const d = Math.hypot(a.x - b.x, a.y - b.y);
      if (pinch > 0 && d > 0) cam.zoom(pinch / d);
      pinch = d;
      cam.pan(dx / 2, dy / 2, canvas.clientHeight);
      h.moved();
      return;
    }
    p.x = e.offsetX;
    p.y = e.offsetY;
    h.moved();
  });
  const up = (e: PointerEvent) => {
    if (!pts.has(e.pointerId)) return;
    pts.delete(e.pointerId);
    if (pts.size === 0 && traveled < 8 && performance.now() - downAt.t < 600) h.tap(downAt.x, downAt.y);
  };
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", (e) => pts.delete(e.pointerId));
  canvas.addEventListener(
    "wheel",
    (e) => {
      e.preventDefault();
      cam.zoom(Math.exp(e.deltaY * (e.deltaMode === 1 ? 0.05 : 0.0015)));
      h.moved();
    },
    { passive: false },
  );
}
