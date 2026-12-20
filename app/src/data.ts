// Loading the baked files (docs/data.md describes them).

export interface CaseInfo {
  title: string;
  dx: number;
  left: number;
  top: number;
  nx: number;
  ny: number;
  crop_file: string;
  h0_file: string;
  h0_shape: [number, number];
  h0_origin_in_crop: [number, number];
  crown_in_crop: [number, number];
  crown_z: number;
  reported_toe_z: number;
  slab: { width_m: number; length_m: number; depth_m: number };
  friction: { mu: number; xi: number; cohesion_pa: number };
  cpu_run: { setting: string; mu: number; xi: number; cohesion_pa: number; toe_reached_z: number; debris_toe_z: number; max_speed: number; time_s: number };
  source: string;
}

export interface Manifest {
  grid: { nx: number; ny: number; dx: number; left: number; top: number };
  summit: { x: number; y: number; name: string };
  overview: { file: string; nx: number; ny: number; dx: number; unit: number };
  labels: { file: string; nx: number; ny: number };
  landcover?: { file: string; nx: number; ny: number };
  far?: { file: string; nx: number; ny: number; dx: number; u0: number; v0: number };
  tiles: { size: number; nx: number; ny: number; pattern: string };
  slopes: { file: string; count: number; fields: string[] };
  atlas: { depth_m: number; t_max_s: number; stop_frac: number; cohesion_pa: number; frequent: [number, number, number][]; curvature_sigma_m: number; foot_min_m: number };
  cases: Record<string, CaseInfo>;
}

const BASE = "data/";

async function fetchBytes(path: string): Promise<Uint8Array> {
  const res = await fetch(BASE + path);
  if (!res.ok || !res.body) throw new Error(`${path}: HTTP ${res.status}`);
  const out = await new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  return new Uint8Array(out);
}

/** Undo the split of byte planes (``shuffled`` in src/avalanche/page_data.py). */
function unshuffle(bytes: Uint8Array, itemSize: number): ArrayBuffer {
  const n = bytes.length / itemSize;
  const out = new Uint8Array(bytes.length);
  for (let k = 0; k < itemSize; k++) {
    const off = k * n;
    for (let i = 0; i < n; i++) out[i * itemSize + k] = bytes[off + i];
  }
  return out.buffer;
}

export async function loadManifest(): Promise<Manifest> {
  const res = await fetch(BASE + "manifest.json");
  if (!res.ok) throw new Error(`manifest: HTTP ${res.status}`);
  return res.json();
}

/** The 20 m drawing surface, in meters. */
export async function loadOverview(m: Manifest): Promise<Float32Array> {
  const { nx, ny, unit } = m.overview;
  const bytes = await fetchBytes(m.overview.file);
  // each value is stored as its difference from left + up - upper left, modulo 2^16
  const diff = new Uint16Array(bytes.buffer, bytes.byteOffset, nx * ny);
  const v = new Uint16Array(nx * ny);
  for (let r = 0; r < ny; r++) {
    for (let c = 0; c < nx; c++) {
      const k = r * nx + c;
      const left = c > 0 ? v[k - 1] : 0;
      const up = r > 0 ? v[k - nx] : 0;
      const ul = r > 0 && c > 0 ? v[k - nx - 1] : 0;
      v[k] = (diff[k] + left + up - ul) & 0xffff;
    }
  }
  const z = new Float32Array(nx * ny);
  for (let k = 0; k < z.length; k++) z[k] = v[k] * unit;
  return z;
}

/** Canopy cover and tree height (each 0 to 255) on the overview grid. */
export async function loadLandcover(m: Manifest): Promise<{ cover: Uint8Array; height: Uint8Array } | null> {
  if (!m.landcover) return null;
  const b = await fetchBytes(m.landcover.file);
  const n = m.landcover.nx * m.landcover.ny;
  return { cover: b.slice(0, n), height: b.slice(n, 2 * n) };
}

/** The land beyond the grid, in meters. */
export async function loadFar(m: Manifest): Promise<Float32Array | null> {
  if (!m.far) return null;
  const b = await fetchBytes(m.far.file);
  const i16 = new Int16Array(b.buffer, b.byteOffset, m.far.nx * m.far.ny);
  return Float32Array.from(i16);
}

export async function loadLabels(m: Manifest): Promise<Uint16Array> {
  const bytes = await fetchBytes(m.labels.file);
  return new Uint16Array(unshuffle(bytes, 2));
}

export class Slopes {
  readonly n: number;
  private cols: Record<string, Float32Array> = {};
  constructor(m: Manifest, buf: ArrayBuffer) {
    this.n = m.slopes.count;
    const all = new Float32Array(buf);
    m.slopes.fields.forEach((f, i) => (this.cols[f] = all.subarray(i * this.n, (i + 1) * this.n)));
  }
  get(field: string, k: number): number {
    const c = this.cols[field];
    if (!c) throw new Error(`no slope field ${field}`);
    return c[k];
  }
}

export async function loadSlopes(m: Manifest): Promise<Slopes> {
  const bytes = await fetchBytes(m.slopes.file);
  return new Slopes(m, unshuffle(bytes, 4));
}

/** The exact 10 m surface, fetched in 256-cell tiles as the runs need them. */
export class Tiles {
  private cache = new Map<string, Promise<Float32Array>>();
  constructor(private m: Manifest) {}

  private tile(ty: number, tx: number): Promise<Float32Array> {
    const key = `${ty}_${tx}`;
    let p = this.cache.get(key);
    if (!p) {
      const path = this.m.tiles.pattern.replace("{ty}", String(ty)).replace("{tx}", String(tx));
      p = fetchBytes(path).then((b) => new Float32Array(unshuffle(b, 4)));
      this.cache.set(key, p);
    }
    return p;
  }

  /** The bed over rows [r0, r1) and columns [c0, c1) of the 10 m grid. */
  async region(r0: number, r1: number, c0: number, c1: number): Promise<Float32Array> {
    const { size } = this.m.tiles;
    const { nx, ny } = this.m.grid;
    const w = c1 - c0;
    const out = new Float32Array(w * (r1 - r0));
    const jobs: Promise<void>[] = [];
    for (let ty = Math.floor(r0 / size); ty <= Math.floor((r1 - 1) / size); ty++) {
      for (let tx = Math.floor(c0 / size); tx <= Math.floor((c1 - 1) / size); tx++) {
        jobs.push(
          this.tile(ty, tx).then((t) => {
            const tw = Math.min(size, nx - tx * size);
            const th = Math.min(size, ny - ty * size);
            const rr0 = Math.max(r0, ty * size), rr1 = Math.min(r1, ty * size + th);
            const cc0 = Math.max(c0, tx * size), cc1 = Math.min(c1, tx * size + tw);
            for (let r = rr0; r < rr1; r++) {
              const src = (r - ty * size) * tw + (cc0 - tx * size);
              out.set(t.subarray(src, src + (cc1 - cc0)), (r - r0) * w + (cc0 - c0));
            }
          }),
        );
      }
    }
    await Promise.all(jobs);
    return out;
  }
}

export async function loadCase(c: CaseInfo): Promise<{ z: Float32Array; h0: Float32Array }> {
  const [zb, hb] = await Promise.all([fetchBytes(c.crop_file), fetchBytes(c.h0_file)]);
  return { z: new Float32Array(unshuffle(zb, 4)), h0: new Float32Array(hb.buffer, hb.byteOffset, hb.byteLength / 4).slice() };
}
