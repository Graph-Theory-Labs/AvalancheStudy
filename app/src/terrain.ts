// The bed's slopes and curvature, as Terrain.from_dem in src/avalanche/flow.py makes them: numpy's gradient
// of the bed, and of the bed smoothed by scipy's gaussian_filter ("nearest" edges, truncate 4),
// all in float64 and stored as float32. Computed over the run's window plus a halo, so every
// value inside the window equals the one the CPU solver had over the whole surface.

export interface Derivs {
  ter: Float32Array; // bx, by, bxx, bxy, byy per cell (the solver's layout)
  cos: Float32Array; // cosine of the slope, from the float32 bx and by
}

/** Cells of halo the window needs for exact values: the Gaussian's radius plus two gradients. */
export function haloFor(sigmaCells: number): number {
  return gaussRadius(sigmaCells) + 2;
}

function gaussRadius(sigma: number): number {
  return Math.trunc(4.0 * sigma + 0.5);
}

// numpy's sum for a short 1-D array: eight running partial sums, combined pairwise, then the rest
function numpySum(a: Float64Array): number {
  const n = a.length;
  if (n < 8) {
    let s = 0;
    for (let i = 0; i < n; i++) s += a[i];
    return s;
  }
  const r = new Float64Array(8);
  for (let j = 0; j < 8; j++) r[j] = a[j];
  let i = 8;
  for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] += a[i + j];
  let s = r[0] + r[1] + (r[2] + r[3]) + (r[4] + r[5] + (r[6] + r[7]));
  for (; i < n; i++) s += a[i];
  return s;
}

function gaussWeights(sigma: number): Float64Array {
  const r = gaussRadius(sigma);
  const s2 = sigma * sigma;
  const w = new Float64Array(2 * r + 1);
  for (let k = -r; k <= r; k++) w[k + r] = Math.exp((-0.5 / s2) * (k * k));
  const sum = numpySum(w);
  for (let k = 0; k < w.length; k++) w[k] = w[k] / sum;
  return w;
}

// scipy.ndimage.correlate1d with symmetric weights and mode "nearest", along one axis
function smooth1d(src: Float64Array, nx: number, ny: number, axis: 0 | 1, w: Float64Array): Float64Array {
  const r = (w.length - 1) / 2;
  const out = new Float64Array(nx * ny);
  const len = axis === 0 ? ny : nx;
  const lines = axis === 0 ? nx : ny;
  const line = new Float64Array(len + 2 * r);
  for (let l = 0; l < lines; l++) {
    for (let k = 0; k < len; k++) line[r + k] = axis === 0 ? src[k * nx + l] : src[l * nx + k];
    for (let k = 0; k < r; k++) {
      line[k] = line[r];
      line[r + len + k] = line[r + len - 1];
    }
    for (let k = 0; k < len; k++) {
      const c = r + k;
      let v = line[c] * w[r];
      for (let jj = -r; jj < 0; jj++) v += (line[c + jj] + line[c - jj]) * w[r + jj];
      if (axis === 0) out[k * nx + l] = v;
      else out[l * nx + k] = v;
    }
  }
  return out;
}

// numpy.gradient(f, dx): central differences inside, one-sided at the edges; returns [d/drow, d/dcol]
function gradient(f: Float64Array, nx: number, ny: number, dx: number): [Float64Array, Float64Array] {
  const gr = new Float64Array(nx * ny);
  const gc = new Float64Array(nx * ny);
  for (let i = 0; i < ny; i++) {
    for (let j = 0; j < nx; j++) {
      const k = i * nx + j;
      if (ny > 1) {
        if (i === 0) gr[k] = (f[k + nx] - f[k]) / dx;
        else if (i === ny - 1) gr[k] = (f[k] - f[k - nx]) / dx;
        else gr[k] = (f[k + nx] - f[k - nx]) / (2.0 * dx);
      }
      if (nx > 1) {
        if (j === 0) gc[k] = (f[k + 1] - f[k]) / dx;
        else if (j === nx - 1) gc[k] = (f[k] - f[k - 1]) / dx;
        else gc[k] = (f[k + 1] - f[k - 1]) / (2.0 * dx);
      }
    }
  }
  return [gr, gc];
}

/**
 * Terrain terms over a crop of the bed, returned for the sub-window [wr0, wr0 + wny) x [wc0, wc0 + wnx)
 * of that crop. ``sigmaM`` is the curvature smoothing in meters (20 in src/avalanche/atlas.py).
 */
export function derivatives(
  crop: Float32Array, cnx: number, cny: number, dx: number, sigmaM: number,
  wr0: number, wc0: number, wnx: number, wny: number,
): Derivs {
  const b = new Float64Array(crop.length);
  for (let k = 0; k < b.length; k++) b[k] = crop[k];
  const [by, bx] = gradient(b, cnx, cny, dx);
  const w = gaussWeights(sigmaM / dx);
  const bs = smooth1d(smooth1d(b, cnx, cny, 0, w), cnx, cny, 1, w);
  const [sy, sx] = gradient(bs, cnx, cny, dx);
  const [bxy, bxx] = gradient(sx, cnx, cny, dx);
  const [byy] = gradient(sy, cnx, cny, dx);
  const ter = new Float32Array(wnx * wny * 5);
  const cos = new Float32Array(wnx * wny);
  const f = Math.fround;
  for (let i = 0; i < wny; i++) {
    for (let j = 0; j < wnx; j++) {
      const k = (wr0 + i) * cnx + (wc0 + j);
      const o = i * wnx + j;
      const x = f(bx[k]);
      const y = f(by[k]);
      ter[o * 5] = x;
      ter[o * 5 + 1] = y;
      ter[o * 5 + 2] = bxx[k];
      ter[o * 5 + 3] = bxy[k];
      ter[o * 5 + 4] = byy[k];
      cos[o] = 1.0 / Math.sqrt(1.0 + x * x + y * y);
    }
  }
  return { ter, cos };
}
