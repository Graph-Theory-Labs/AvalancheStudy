// Made-up slopes: no real mountain, so nothing on them says anything about any real place.

export interface Synth {
  key: string;
  name: string;
  nx: number;
  ny: number;
  dx: number;
  z: Float32Array;
  start: [number, number]; // a good first slab (u, v in meters)
}

function smoothstep(a: number, b: number, x: number) {
  const t = Math.min(1, Math.max(0, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
}

/** A volcano-shaped cone with gullies cut down its flanks, on a gentle plain. */
export function cone(): Synth {
  const nx = 640, ny = 640, dx = 10;
  const z = new Float32Array(nx * ny);
  const cx = nx / 2, cy = ny / 2;
  for (let i = 0; i < ny; i++) {
    for (let j = 0; j < nx; j++) {
      const x = (j + 0.5 - cx) * dx;
      const y = (i + 0.5 - cy) * dx;
      const r = Math.hypot(x, y);
      const th = Math.atan2(y, x);
      let h = 900 + 2000 * Math.exp(-((r / 1750) ** 2)) - 0.015 * r;
      const gully = Math.pow(0.5 + 0.5 * Math.cos(11 * th + r / 900), 6) * 32 * smoothstep(250, 900, r) * (1 - smoothstep(2300, 3000, r));
      const ripple = 3 * Math.sin(x / 70) * Math.cos(y / 95) + 2 * Math.sin((x + y) / 45);
      h += -gully + ripple;
      z[i * nx + j] = h;
    }
  }
  return { key: "cone", name: "A cone with gullies", nx, ny, dx, z, start: [cx * dx + 700, cy * dx - 650] };
}

/** One long gully on a 35 degree face that runs out onto a near-flat valley floor. */
export function gully(): Synth {
  const nx = 400, ny = 720, dx = 10;
  const z = new Float32Array(nx * ny);
  // the profile down the fall line (rows run downhill): steep at the top, easing to 5 degrees
  const prof = new Float64Array(ny);
  let h = 2600;
  for (let i = 0; i < ny; i++) {
    prof[i] = h;
    const s = i * dx;
    const deg = 5 + 30 * (1 - smoothstep(2000, 3600, s));
    h -= Math.tan((deg * Math.PI) / 180) * dx;
  }
  for (let i = 0; i < ny; i++) {
    const s = i * dx;
    for (let j = 0; j < nx; j++) {
      const x = (j + 0.5 - nx / 2) * dx;
      const channel = 38 * Math.exp(-((x / 110) ** 2)) * (1 - smoothstep(3000, 4400, s));
      const ribs = 9 * Math.cos(x / 160) * (1 - smoothstep(2600, 3400, s));
      const valley = 0.00004 * x * x; // a little rise to the sides
      z[i * nx + j] = prof[i] - channel + ribs + valley + 2 * Math.sin(s / 55 + x / 80);
    }
  }
  return { key: "gully", name: "A gully onto a flat", nx, ny, dx, z, start: [(nx / 2) * dx, 400] };
}
