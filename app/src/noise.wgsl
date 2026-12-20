// A 64-cell cube of noise that tiles every way, for the powder cloud's billows (made once).
// r: billows (gradient noise carved by cells); g, b: cells at two finer sizes; a: finer gradient noise.

@group(0) @binding(0) var out: texture_storage_3d<rgba8unorm, write>;

const SIZE: u32 = 64u;

fn hash(x: u32) -> u32 {
  let v = x * 747796405u + 2891336453u;
  let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
  return (w >> 22u) ^ w;
}

fn hash3(p: vec3i, period: i32) -> vec3f {
  let q = vec3u(((p % period) + period) % period);
  let h = hash(q.x + hash(q.y + hash(q.z)));
  let a = hash(h);
  let b = hash(a);
  return vec3f(f32(h & 0xffffu), f32(a & 0xffffu), f32(b & 0xffffu)) / 65535.0;
}

// distance to the nearest of one random point per cell, ``freq`` cells across the cube
fn cells(p: vec3f, freq: i32) -> f32 {
  let x = p * f32(freq);
  let c = vec3i(floor(x));
  var best = 9.0;
  for (var k = -1; k <= 1; k++) {
    for (var j = -1; j <= 1; j++) {
      for (var i = -1; i <= 1; i++) {
        let n = c + vec3i(i, j, k);
        let d = vec3f(n) + hash3(n, freq) - x;
        best = min(best, dot(d, d));
      }
    }
  }
  return clamp(sqrt(best), 0.0, 1.0);
}

fn grad(n: vec3i, period: i32) -> vec3f {
  return normalize(hash3(n, period) * 2.0 - 1.0 + vec3f(1e-4));
}

// gradient noise, ``freq`` lattice cells across the cube, in about -1..1
fn gnoise(p: vec3f, freq: i32) -> f32 {
  let x = p * f32(freq);
  let c = vec3i(floor(x));
  let f = x - floor(x);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  var v = 0.0;
  for (var k = 0; k <= 1; k++) {
    for (var j = 0; j <= 1; j++) {
      for (var i = 0; i <= 1; i++) {
        let o = vec3i(i, j, k);
        let w = mix(1.0 - u, u, vec3f(o));
        v += w.x * w.y * w.z * dot(grad(c + o, freq), f - vec3f(o));
      }
    }
  }
  return v * 1.6;
}

@compute @workgroup_size(4, 4, 4)
fn make(@builtin(global_invocation_id) g: vec3u) {
  if (any(g >= vec3u(SIZE))) { return; }
  let p = (vec3f(g) + 0.5) / f32(SIZE);
  let perlin = 0.5 + 0.5 * (gnoise(p, 4) * 0.6 + gnoise(p, 8) * 0.28 + gnoise(p, 16) * 0.12);
  let w4 = 1.0 - cells(p, 4);
  let w8 = 1.0 - cells(p, 8);
  let w16 = 1.0 - cells(p, 16);
  let w32 = 1.0 - cells(p, 32);
  let billow = clamp(perlin * 0.55 + (w4 * 0.6 + w8 * 0.3 + w16 * 0.1) * 0.55 - 0.1, 0.0, 1.0);
  let mid = w8 * 0.6 + w16 * 0.3 + w32 * 0.1;
  let fine = w16 * 0.6 + w32 * 0.4;
  let wisp = 0.5 + 0.5 * (gnoise(p, 8) * 0.6 + gnoise(p, 16) * 0.4);
  textureStore(out, vec3i(g), vec4f(billow, mid, fine, wisp));
}
