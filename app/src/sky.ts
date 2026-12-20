// The sun and the sky: where the sun is for a time of day, and a single-scattering atmosphere
// (Rayleigh and Mie) worked out on the CPU into a small table the shaders read for the sky, the
// haze between the eye and the ground, and the light the sky throws on the ground.
// World axes: x east, y up, z south.

const R_PLANET = 6371e3;
const R_ATMOS = 6471e3;
export const BETA_R = [5.8e-6, 13.5e-6, 33.1e-6]; // Rayleigh scattering at sea level, per meter
export const BETA_M = 12e-6; // Mie scattering at sea level, per meter (clear mountain air)
const H_R = 8000;
const H_M = 1200;
const G = 0.76; // Mie anisotropy
export const SUN_INTENSITY = 22;
export const LUT_W = 128;
export const LUT_H = 64;
const LAT = (46.85 * Math.PI) / 180;

export interface Sun {
  dir: [number, number, number]; // toward the sun
  az: number; // degrees from north
  el: number; // degrees above the horizon
}

/** The sun at a local solar time (hours) on day ``doy`` of the year, over Mount Rainier. */
export function sunAt(hours: number, doy = 91): Sun {
  const decl = (-23.44 * Math.cos(((2 * Math.PI) / 365) * (doy + 10)) * Math.PI) / 180;
  const H = ((hours - 12) * 15 * Math.PI) / 180;
  const sinEl = Math.sin(LAT) * Math.sin(decl) + Math.cos(LAT) * Math.cos(decl) * Math.cos(H);
  const el = Math.asin(sinEl);
  let cosAz = (Math.sin(decl) - sinEl * Math.sin(LAT)) / (Math.cos(el) * Math.cos(LAT));
  cosAz = Math.max(-1, Math.min(1, cosAz));
  let az = Math.acos(cosAz);
  if (H > 0) az = 2 * Math.PI - az;
  return { dir: [Math.sin(az) * Math.cos(el), Math.sin(el), -Math.cos(az) * Math.cos(el)], az: (az * 180) / Math.PI, el: (el * 180) / Math.PI };
}

function raySphere(o: number[], d: number[], r: number): number {
  // distance to where the ray leaves a sphere around the planet's center (it starts inside)
  const b = o[0] * d[0] + o[1] * d[1] + o[2] * d[2];
  const c = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - r * r;
  const disc = b * b - c;
  if (disc < 0) return -1;
  return -b + Math.sqrt(disc);
}

function hitsGround(o: number[], d: number[]): number {
  const b = o[0] * d[0] + o[1] * d[1] + o[2] * d[2];
  const c = o[0] * o[0] + o[1] * o[1] + o[2] * o[2] - R_PLANET * R_PLANET;
  const disc = b * b - c;
  if (disc < 0) return -1;
  const t = -b - Math.sqrt(disc);
  return t > 0 ? t : -1;
}

/** Light scattered toward the eye along a ray, from an eye ``alt`` meters up. */
function scatter(d: number[], sun: number[], alt: number, nView = 16, nLight = 8): number[] {
  const o = [0, R_PLANET + alt, 0];
  let tMax = raySphere(o, d, R_ATMOS);
  const g = hitsGround(o, d);
  if (g > 0) tMax = Math.min(tMax, g);
  const ds = tMax / nView;
  let odR = 0, odM = 0;
  const sumR = [0, 0, 0], sumM = [0, 0, 0];
  for (let i = 0; i < nView; i++) {
    const t = (i + 0.5) * ds;
    const p = [o[0] + d[0] * t, o[1] + d[1] * t, o[2] + d[2] * t];
    const h = Math.hypot(p[0], p[1], p[2]) - R_PLANET;
    const dR = Math.exp(-h / H_R) * ds;
    const dM = Math.exp(-h / H_M) * ds;
    odR += dR;
    odM += dM;
    if (hitsGround(p, sun) > 0) continue; // the sun is below this point's horizon
    const tl = raySphere(p, sun, R_ATMOS);
    const dl = tl / nLight;
    let lR = 0, lM = 0;
    for (let j = 0; j < nLight; j++) {
      const tt = (j + 0.5) * dl;
      const q = [p[0] + sun[0] * tt, p[1] + sun[1] * tt, p[2] + sun[2] * tt];
      const hh = Math.hypot(q[0], q[1], q[2]) - R_PLANET;
      lR += Math.exp(-hh / H_R) * dl;
      lM += Math.exp(-hh / H_M) * dl;
    }
    for (let c = 0; c < 3; c++) {
      const att = Math.exp(-(BETA_R[c] * (odR + lR) + BETA_M * 1.1 * (odM + lM)));
      sumR[c] += dR * att;
      sumM[c] += dM * att;
    }
  }
  const mu = d[0] * sun[0] + d[1] * sun[1] + d[2] * sun[2];
  const pR = (3 / (16 * Math.PI)) * (1 + mu * mu);
  const pM = ((3 / (8 * Math.PI)) * ((1 - G * G) * (1 + mu * mu))) / ((2 + G * G) * Math.pow(1 + G * G - 2 * G * mu, 1.5));
  // single scattering leaves the sky too dark and gray; light scattered more than once brightens
  // and blues it, which a plain factor on the Rayleigh part stands in for
  return [0, 1, 2].map((c) => SUN_INTENSITY * (MULTI * sumR[c] * BETA_R[c] * pR + sumM[c] * BETA_M * pM));
}

const MULTI = 1.8;

/** The sun's light after its path through the air down to ``alt`` meters. */
export function sunLight(sun: number[], alt: number): number[] {
  const o = [0, R_PLANET + alt, 0];
  if (hitsGround(o, sun) > 0) return [0, 0, 0];
  const t = raySphere(o, sun, R_ATMOS);
  const n = 32;
  const dl = t / n;
  let lR = 0, lM = 0;
  for (let j = 0; j < n; j++) {
    const tt = (j + 0.5) * dl;
    const q = [o[0] + sun[0] * tt, o[1] + sun[1] * tt, o[2] + sun[2] * tt];
    const hh = Math.hypot(q[0], q[1], q[2]) - R_PLANET;
    lR += Math.exp(-hh / H_R) * dl;
    lM += Math.exp(-hh / H_M) * dl;
  }
  return [0, 1, 2].map((c) => SUN_INTENSITY * Math.exp(-(BETA_R[c] * lR + BETA_M * 1.1 * lM)));
}

/** v of the table for an elevation (radians): more rows near the horizon. */
export function lutV(el: number): number {
  const e = Math.max(-1, Math.min(1, el / (Math.PI / 2)));
  return 0.5 + 0.5 * Math.sign(e) * Math.sqrt(Math.abs(e));
}

export interface SkyTable {
  data: Float32Array; // rgba per texel: x = azimuth from the sun (0 to pi), y = elevation (lutV)
  skyUp: number[]; // the sky's light on ground facing straight up (irradiance)
  sun: number[]; // the sun's light at the eye's height
}

export function skyTable(sun: Sun, alt = 2500): SkyTable {
  const data = new Float32Array(LUT_W * LUT_H * 4);
  const s = sun.dir;
  const saz = Math.atan2(s[0], -s[2]);
  const skyUp = [0, 0, 0];
  for (let y = 0; y < LUT_H; y++) {
    const v = (y + 0.5) / LUT_H;
    const e = v * 2 - 1;
    const el = Math.sign(e) * e * e * (Math.PI / 2);
    for (let x = 0; x < LUT_W; x++) {
      const phi = ((x + 0.5) / LUT_W) * Math.PI;
      const az = saz + phi;
      const d = [Math.cos(el) * Math.sin(az), Math.sin(el), -Math.cos(el) * Math.cos(az)];
      const L = scatter(d, s, alt);
      const k = (y * LUT_W + x) * 4;
      data[k] = L[0];
      data[k + 1] = L[1];
      data[k + 2] = L[2];
      data[k + 3] = 1;
      if (el > 0) {
        // irradiance on an up-facing surface: radiance times cos(zenith) over the hemisphere (both sides of the sun's plane)
        const dEl = (Math.PI / 2) * Math.abs(2 * e) * (2 / LUT_H); // d(el)/dv times dv
        const w = Math.sin(el) * Math.cos(el) * dEl * (Math.PI / LUT_W) * 2;
        for (let c = 0; c < 3; c++) skyUp[c] += L[c] * w;
      }
    }
  }
  return { data, skyUp, sun: sunLight(s, alt) };
}

/** Float32 to IEEE half, for an rgba16float texture. */
export function toHalf(f: number): number {
  const b = new DataView(new ArrayBuffer(4));
  b.setFloat32(0, f);
  const x = b.getUint32(0);
  const sign = (x >>> 16) & 0x8000;
  let e = ((x >>> 23) & 0xff) - 127 + 15;
  const m = x & 0x7fffff;
  if (e <= 0) {
    if (e < -10) return sign;
    return sign | ((m | 0x800000) >> (1 - e + 13));
  }
  if (e >= 31) return sign | 0x7bff;
  e = e & 0x1f;
  return sign | (e << 10) | (m >> 13);
}
