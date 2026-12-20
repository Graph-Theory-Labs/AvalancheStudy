// The powder cloud's host side: its grid around the run's window, its steps kept in time with the
// solver's clock, and a few numbers read back a frame or two late for drawing and for the camera.
// The physics is in cloud.wgsl. Nothing here writes to the solver's buffers.

import cloudWgsl from "./cloud.wgsl";
import noiseWgsl from "./noise.wgsl";

export interface CloudGeom {
  nx: number;
  ny: number;
  dx: number; // m
  u0: number; // the grid's west edge (m east of the 10 m grid's)
  v0: number; // its north edge (m south)
  bed: Float32Array; // ground height at each cell's center, m
}

export interface DenseRef {
  U: GPUBuffer;
  status: GPUBuffer;
  nx: number;
  ny: number;
  dx: number;
  u0: number;
  v0: number;
}

export interface CloudStats {
  // the dense flow, weighted by its momentum (for the camera)
  weight: number;
  x: number;
  z: number;
  speed: number;
  u: number;
  v: number;
  volume: number; // m3 of moving and resting dense snow
  spread: number; // how far the moving snow lies from its center (rms, weighted the same way), m
  cube: number; // the sum over its cells of speed cubed, m3/s3 (with weight, the friction's power)
  head: { x: number; z: number } | null; // the center of its head: the moving snow near its front
  power: { x: number; z: number; spread: number } | null; // where its speed-squared friction spends its power: the center, and the rms distance from it, m
  extent: { front: { x: number; z: number }; back: { x: number; z: number } } | null; // the snow 10 cm deep or more, moving or not, that reaches furthest along the head's way, and furthest back
  front: number | null; // how far the moving snow reached along the way given to aim(), m from the window's center
  // the cloud
  maxH: number;
  maxTop: number; // highest ground plus height
  minBed: number;
  cells: number; // cells that show
  box: [number, number, number, number] | null; // rows i0..i1 and columns j0..j1 that show
  held: number | null; // the share of the cloud's ice its churning still holds up (0 to 1; null: no ice)
  tCloud: number;
  tDense: number;
}

/** How the fast dense flow throws new snow into the cloud: ice per area per second (m/s) for each m/s
 * of the flow's speed over ``ut``, and the ice fraction of the snow-and-air mixture it rises in (4.5
 * kg/m3). Set so the cloud's density falls in the published range (docs/model.md). */
export const LIFT = { ks: 1e-3, ut: 10, c0: 0.005 };

/** The new snow each place can give the cloud, as ice per area (m): about 15 cm of snow at 130 kg/m3.
 * A nominal layer, the same everywhere: there is no map of the snow cover. */
export const NEW_SNOW = 0.02;

const STATS_BYTES = 144;
const NOISE = 64;

export class Cloud {
  readonly device: GPUDevice;
  readonly noise: GPUTexture;
  private layout: GPUBindGroupLayout;
  private pipes: Record<"step" | "tick" | "clearStats" | "publish" | "densePart" | "denseSum", GPUComputePipeline>;
  private params: GPUBuffer;
  private clock: GPUBuffer;
  private stats: GPUBuffer;
  private part: GPUBuffer;
  private A: GPUBuffer | null = null;
  private B: GPUBuffer | null = null;
  private groundBuf: GPUBuffer | null = null; // ground height and new snow left, per cell
  field: GPUTexture | null = null; // H, C, u, v per cell (rgba16float)
  bedTex: GPUTexture | null = null; // the ground under each cell (r32float)
  geom: CloudGeom | null = null;
  private center: [number, number] = [0, 0]; // the dense window's center, which the spread is summed about
  private binds: [GPUBindGroup, GPUBindGroup] | null = null;
  private parity = 0; // 0: the state is in A
  private readbacks: { buf: GPUBuffer; busy: boolean }[] = [];
  latest: CloudStats | null = null;
  generation = 0;
  dt = 0.06; // s, set from the cell size

  constructor(device: GPUDevice) {
    this.device = device;
    const C = GPUShaderStage.COMPUTE;
    this.layout = device.createBindGroupLayout({
      label: "cloud",
      entries: [
        { binding: 0, visibility: C, buffer: { type: "uniform" } },
        { binding: 1, visibility: C, buffer: { type: "storage" } },
        { binding: 2, visibility: C, buffer: { type: "read-only-storage" } },
        { binding: 3, visibility: C, buffer: { type: "storage" } },
        { binding: 4, visibility: C, buffer: { type: "read-only-storage" } },
        { binding: 5, visibility: C, buffer: { type: "read-only-storage" } },
        { binding: 6, visibility: C, buffer: { type: "storage" } },
        { binding: 7, visibility: C, storageTexture: { access: "write-only", format: "rgba16float" } },
        { binding: 8, visibility: C, buffer: { type: "storage" } },
        { binding: 9, visibility: C, buffer: { type: "storage" } },
      ],
    });
    const mod = device.createShaderModule({ label: "cloud", code: cloudWgsl });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const mk = (e: string) => device.createComputePipeline({ label: `cloud ${e}`, layout: pl, compute: { module: mod, entryPoint: e } });
    this.pipes = { step: mk("step"), tick: mk("tick"), clearStats: mk("clearStats"), publish: mk("publish"), densePart: mk("densePart"), denseSum: mk("denseSum") };
    this.params = device.createBuffer({ label: "cloud params", size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.clock = device.createBuffer({ label: "cloud clock", size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.stats = device.createBuffer({ label: "cloud stats", size: STATS_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    this.part = device.createBuffer({ label: "cloud parts", size: 256 * 96, usage: GPUBufferUsage.STORAGE });
    for (let i = 0; i < 3; i++) {
      this.readbacks.push({ buf: device.createBuffer({ label: "cloud stats readback", size: STATS_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false });
    }
    // the billows' noise, made once
    this.noise = device.createTexture({ label: "cloud noise", size: [NOISE, NOISE, NOISE], dimension: "3d", format: "rgba8unorm", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    const nmod = device.createShaderModule({ label: "noise", code: noiseWgsl });
    const npipe = device.createComputePipeline({ label: "noise", layout: "auto", compute: { module: nmod, entryPoint: "make" } });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(npipe);
    pass.setBindGroup(0, device.createBindGroup({ layout: npipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: this.noise.createView({ dimension: "3d" }) }] }));
    pass.dispatchWorkgroups(NOISE / 4, NOISE / 4, NOISE / 4);
    pass.end();
    device.queue.submit([enc.finish()]);
  }

  /** Set up for a run: an empty cloud over ``g``, fed by the dense flow ``d``. */
  start(g: CloudGeom, d: DenseRef) {
    const dev = this.device;
    const n = g.nx * g.ny;
    this.generation++;
    this.latest = null;
    this.geom = g;
    this.center = [d.u0 + 0.5 * d.nx * d.dx, d.v0 + 0.5 * d.ny * d.dx];
    this.dt = 0.003 * g.dx;
    for (const b of [this.A, this.B, this.groundBuf]) b?.destroy();
    this.field?.destroy();
    this.bedTex?.destroy();
    const st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.A = dev.createBuffer({ label: "cloud A", size: n * 16, usage: st });
    this.B = dev.createBuffer({ label: "cloud B", size: n * 16, usage: st });
    // the ground, and the new snow to pick up on it: NEW_SNOW everywhere but on ground too steep to hold it
    const ground = new Float32Array(n * 2);
    for (let i = 0; i < g.ny; i++) {
      for (let j = 0; j < g.nx; j++) {
        const at = (a: number, b: number) => g.bed[Math.min(g.ny - 1, Math.max(0, a)) * g.nx + Math.min(g.nx - 1, Math.max(0, b))];
        const gx = (at(i, j + 1) - at(i, j - 1)) / (2 * g.dx);
        const gz = (at(i + 1, j) - at(i - 1, j)) / (2 * g.dx);
        const slope = (Math.atan(Math.hypot(gx, gz)) * 180) / Math.PI;
        ground[(i * g.nx + j) * 2] = g.bed[i * g.nx + j];
        ground[(i * g.nx + j) * 2 + 1] = slope < 50 ? NEW_SNOW : 0;
      }
    }
    this.groundBuf = dev.createBuffer({ label: "cloud ground", size: n * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    dev.queue.writeBuffer(this.groundBuf, 0, ground);
    this.field = dev.createTexture({ label: "cloud field", size: [g.nx, g.ny], format: "rgba16float", usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING });
    this.bedTex = dev.createTexture({ label: "cloud bed", size: [g.nx, g.ny], format: "r32float", usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    dev.queue.writeTexture({ texture: this.bedTex }, g.bed as Float32Array<ArrayBuffer>, { bytesPerRow: g.nx * 4 }, [g.nx, g.ny]);
    dev.queue.writeBuffer(this.clock, 0, new Float32Array(4));
    const p = new ArrayBuffer(80);
    const i = new Int32Array(p);
    const f = new Float32Array(p);
    i[0] = g.nx;
    i[1] = g.ny;
    i[2] = d.nx;
    i[3] = d.ny;
    f[4] = g.u0;
    f[5] = g.v0;
    f[6] = g.dx;
    f[7] = this.dt;
    f[8] = d.u0;
    f[9] = d.v0;
    f[10] = d.dx;
    f[11] = LIFT.ks;
    f[12] = LIFT.ut;
    f[13] = LIFT.c0;
    f[16] = 0; // no head yet: all the moving snow counts
    f[17] = 1;
    f[18] = -1e9;
    dev.queue.writeBuffer(this.params, 0, p);
    const bind = (a: GPUBuffer, b: GPUBuffer) =>
      dev.createBindGroup({
        layout: this.layout,
        entries: [
          { binding: 0, resource: { buffer: this.params } },
          { binding: 1, resource: { buffer: this.groundBuf! } },
          { binding: 2, resource: { buffer: a } },
          { binding: 3, resource: { buffer: b } },
          { binding: 4, resource: { buffer: d.U } },
          { binding: 5, resource: { buffer: d.status } },
          { binding: 6, resource: { buffer: this.clock } },
          { binding: 7, resource: this.field!.createView() },
          { binding: 8, resource: { buffer: this.stats } },
          { binding: 9, resource: { buffer: this.part } },
        ],
      });
    this.binds = [bind(this.A, this.B), bind(this.B, this.A)];
    this.parity = 0;
    // A and B start empty (new buffers are zeroed)
  }

  /** Where the next readings look for the flow's head: the way it runs (a unit vector, x east and z
   * south), and how far along that way, from the dense window's center, moving snow must reach to
   * count. */
  aim(dirX: number, dirZ: number, cut: number) {
    this.device.queue.writeBuffer(this.params, 64, new Float32Array([dirX, dirZ, cut, 0]));
  }

  /** Let the cloud run on ``s`` seconds past the solver's clock (once the dense flow has stopped). */
  runOn(s: number) {
    this.device.queue.writeBuffer(this.params, 56, new Float32Array([s]));
  }

  stop() {
    this.geom = null;
    this.binds = null;
    this.latest = null;
    this.generation++;
  }

  /** Queue up to ``n`` steps (those past the solver's clock do nothing), then the drawing texture
   * and the numbers for the camera. */
  step(enc: GPUCommandEncoder, n: number) {
    if (!this.binds || !this.geom) return;
    const g = this.geom;
    const pass = enc.beginComputePass({ label: "cloud" });
    const wx = Math.ceil(g.nx / 8);
    const wy = Math.ceil(g.ny / 8);
    for (let s = 0; s < n; s++) {
      pass.setBindGroup(0, this.binds[this.parity]);
      pass.setPipeline(this.pipes.step);
      pass.dispatchWorkgroups(wx, wy);
      pass.setPipeline(this.pipes.tick);
      pass.dispatchWorkgroups(1);
      this.parity ^= 1;
    }
    pass.setBindGroup(0, this.binds[this.parity]);
    pass.setPipeline(this.pipes.clearStats);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(this.pipes.publish);
    pass.dispatchWorkgroups(wx, wy);
    pass.setPipeline(this.pipes.densePart);
    pass.dispatchWorkgroups(256);
    pass.setPipeline(this.pipes.denseSum);
    pass.dispatchWorkgroups(1);
    pass.end();
  }

  /** Only the dense flow's center and speed, for the camera and the sound, when the cloud isn't
   * stepping (switched off, or the science colors). */
  measure(enc: GPUCommandEncoder) {
    if (!this.binds || !this.geom) return;
    const pass = enc.beginComputePass({ label: "dense center" });
    pass.setBindGroup(0, this.binds[this.parity]);
    pass.setPipeline(this.pipes.clearStats);
    pass.dispatchWorkgroups(1);
    pass.setPipeline(this.pipes.densePart);
    pass.dispatchWorkgroups(256);
    pass.setPipeline(this.pipes.denseSum);
    pass.dispatchWorkgroups(1);
    pass.end();
  }

  /** After the steps: copy the numbers out and read them when the GPU gets there. */
  readStats(enc: GPUCommandEncoder): (() => void) | null {
    const rb = this.readbacks.find((r) => !r.busy);
    if (!rb || !this.binds) return null;
    rb.busy = true;
    enc.copyBufferToBuffer(this.stats, 0, rb.buf, 0, STATS_BYTES);
    const gen = this.generation;
    return () => {
      rb.buf.mapAsync(GPUMapMode.READ).then(
        () => {
          const s = parseStats(rb.buf.getMappedRange(), this.center);
          rb.buf.unmap();
          rb.busy = false;
          if (gen === this.generation && (!this.latest || s.tCloud >= this.latest.tCloud)) this.latest = s;
        },
        () => {
          rb.busy = false;
        },
      );
    };
  }

  /** The state now (for checks): H, C, u, v and the ice per area of every cell. */
  async readState(): Promise<Float32Array> {
    const g = this.geom!;
    const n = g.nx * g.ny * 4;
    const dev = this.device;
    const rb = dev.createBuffer({ size: n * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = dev.createCommandEncoder();
    enc.copyBufferToBuffer(this.parity ? this.B! : this.A!, 0, rb, 0, n * 4);
    dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(rb.getMappedRange().slice(0));
    rb.destroy();
    return out;
  }
}

function parseStats(buf: ArrayBuffer, center: [number, number]): CloudStats {
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  const w = f[0];
  const cells = u[11];
  const x = w > 0 ? f[1] / w : 0;
  const z = w > 0 ? f[2] / w : 0;
  const ox = x - center[0];
  const oz = z - center[1];
  const P = f[18];
  const px = P > 0 ? f[23] / P : 0;
  const pz = P > 0 ? f[24] / P : 0;
  return {
    weight: w,
    x,
    z,
    speed: w > 0 ? f[3] / w : 0,
    u: w > 0 ? f[4] / w : 0,
    v: w > 0 ? f[5] / w : 0,
    volume: f[6],
    spread: w > 0 ? Math.sqrt(Math.max(0, f[7] / w - ox * ox - oz * oz)) : 0,
    cube: f[18],
    head: f[19] > 0 ? { x: center[0] + f[20] / f[19], z: center[1] + f[21] / f[19] } : null,
    power: P > 0 ? { x: center[0] + px, z: center[1] + pz, spread: Math.sqrt(Math.max(0, f[25] / P - px * px - pz * pz)) } : null,
    extent: u[30] === 1 ? { front: { x: center[0] + f[26], z: center[1] + f[27] }, back: { x: center[0] + f[28], z: center[1] + f[29] } } : null,
    front: u[22] > 0 ? f[22] - 50000 : null,
    maxH: f[8],
    maxTop: f[9],
    minBed: f[10],
    cells,
    box: cells > 0 ? [u[12], u[13], u[14], u[15]] : null,
    held: u[31] > 0 ? u[32] / u[31] : null,
    tCloud: f[16],
    tDense: f[17],
  };
}
