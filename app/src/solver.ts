// The flow solver's host side: buffers for one window, the five kernels of a step, and the clock
// read back a frame or two late (the GPU never waits for the page).

import solverWgsl from "./solver.wgsl";

const NWG = 256; // workgroups that loop over the update box (a fixed count: Chrome's indirect dispatches are slow)
const STATUS_BYTES = 112;
const RHO = 300; // kg/m3, the default in src/avalanche/flow.py
// as in solver.wgsl
const BIG = 2147483647;
const PAD = 3;
const H_BOX = 5e-5;

export interface RunSpec {
  nx: number;
  ny: number;
  dx: number;
  ter: Float32Array; // bx, by, bxx, bxy, byy per cell
  h0: Float32Array; // vertical thickness at the start, m
  mu: number;
  xi: number;
  cohesionPa: number;
  tMax: number;
  stopFrac: number;
  minTime: number;
}

export interface Status {
  t: number;
  dt: number;
  steps: number;
  done: number; // 0 running, 1 stopped (momentum under 5% of its peak), 2 reached t_max
  left: number;
  hitEdge: number; // sides the flow reached: 1 north, 2 south, 4 west, 8 east
  maxSpeed: number;
  speedNow: number;
  peakMom: number;
  mom: number;
  vol: number;
  box: [number, number, number, number];
}

/** Voellmy friction (mu, xi) for a release of this volume (m3), as ``friction`` in src/avalanche/atlas.py. */
export function friction(volume: number, table: [number, number, number][]): [number, number] {
  for (const [limit, mu, xi] of table) if (volume < limit) return [mu, xi];
  const last = table[table.length - 1];
  return [last[1], last[2]];
}

export class Solver {
  readonly device: GPUDevice;
  private layout: GPUBindGroupLayout;
  private pipes: Record<"rhs1" | "adv1" | "stage2" | "finish" | "ring", GPUComputePipeline>;
  private params: GPUBuffer;
  private status: GPUBuffer;
  private partials: GPUBuffer;
  private bufs: { ter: GPUBuffer; U: GPUBuffer; U1: GPUBuffer; R1: GPUBuffer; PK: GPUBuffer } | null = null;
  private cells = 0;
  private bind: GPUBindGroup | null = null;
  private readbacks: { buf: GPUBuffer; busy: boolean }[] = [];
  private paramData = new ArrayBuffer(48);
  spec: RunSpec | null = null;
  latest: Status | null = null;
  vol0 = 0; // m3
  generation = 0; // bumps with every start, so late readbacks of an old run are dropped

  constructor(device: GPUDevice) {
    this.device = device;
    this.layout = device.createBindGroupLayout({
      label: "solver",
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
        ...[2, 3, 4, 5, 6, 7].map((b) => ({ binding: b, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" as GPUBufferBindingType } })),
      ],
    });
    const pl = device.createPipelineLayout({ bindGroupLayouts: [this.layout] });
    const modU = device.createShaderModule({ label: "solver U", code: solverWgsl.replace("SRC[c]", "U[c]") });
    const modU1 = device.createShaderModule({ label: "solver U1", code: solverWgsl.replace("SRC[c]", "U1[c]") });
    const mk = (m: GPUShaderModule, e: string) => device.createComputePipeline({ label: e, layout: pl, compute: { module: m, entryPoint: e } });
    this.pipes = { rhs1: mk(modU, "rhs1"), adv1: mk(modU, "adv1"), stage2: mk(modU1, "stage2"), finish: mk(modU, "finish"), ring: mk(modU, "ring") };
    this.params = device.createBuffer({ label: "params", size: 48, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.status = device.createBuffer({ label: "status", size: STATUS_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
    this.partials = device.createBuffer({ label: "partials", size: NWG * 16, usage: GPUBufferUsage.STORAGE });
    for (let i = 0; i < 3; i++) {
      this.readbacks.push({ buf: device.createBuffer({ label: "status readback", size: STATUS_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), busy: false });
    }
  }

  /** The status buffer (the clock and the update box), for the powder cloud. */
  get statusBuffer(): GPUBuffer {
    return this.status;
  }

  /** The state and peaks buffers, for drawing the flow. */
  get state(): { U: GPUBuffer; PK: GPUBuffer } | null {
    return this.bufs ? { U: this.bufs.U, PK: this.bufs.PK } : null;
  }

  private ensure(cells: number) {
    if (this.bufs && this.cells >= cells) return false;
    if (this.bufs) for (const b of Object.values(this.bufs)) b.destroy();
    const d = this.device;
    const st = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC;
    this.bufs = {
      ter: d.createBuffer({ label: "ter", size: cells * 20, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }),
      U: d.createBuffer({ label: "U", size: cells * 16, usage: st }),
      U1: d.createBuffer({ label: "U1", size: cells * 16, usage: st }),
      R1: d.createBuffer({ label: "R1", size: cells * 16, usage: st }),
      PK: d.createBuffer({ label: "PK", size: cells * 16, usage: st }),
    };
    this.cells = cells;
    return true;
  }

  /** Set up a run. Returns false when the release holds nothing. */
  start(spec: RunSpec): boolean {
    const { nx, ny, dx, h0 } = spec;
    const n = nx * ny;
    // the window's outer PAD cells are never updated
    const h = new Float32Array(h0);
    for (let i = 0; i < ny; i++) {
      for (let j = 0; j < nx; j++) {
        if (i < PAD || i >= ny - PAD || j < PAD || j >= nx - PAD) h[i * nx + j] = 0;
      }
    }
    let a0 = ny, a1 = -1, b0 = nx, b1 = -1;
    let vol = 0;
    for (let i = PAD; i < ny - PAD; i++) {
      for (let j = PAD; j < nx - PAD; j++) {
        const v = h[i * nx + j];
        vol += v;
        if (v > H_BOX) {
          if (i < a0) a0 = i;
          if (i > a1) a1 = i;
          if (j < b0) b0 = j;
          if (j > b1) b1 = j;
        }
      }
    }
    if (a1 < a0) return false;
    this.spec = spec;
    this.vol0 = vol * dx * dx;
    this.generation++;
    this.latest = null;
    const grew = this.ensure(n);
    const d = this.device;
    const B = this.bufs!;
    d.queue.writeBuffer(B.ter, 0, spec.ter as Float32Array<ArrayBuffer>);
    const U = new Float32Array(n * 4);
    for (let k = 0; k < n; k++) U[k * 4] = h[k];
    d.queue.writeBuffer(B.U, 0, U);
    const zero = new Float32Array(n * 4);
    d.queue.writeBuffer(B.U1, 0, zero);
    d.queue.writeBuffer(B.R1, 0, zero);
    for (let k = 0; k < n; k++) zero[k * 4 + 2] = -1; // arrival time: never
    d.queue.writeBuffer(B.PK, 0, zero);
    const s = new ArrayBuffer(STATUS_BYTES);
    const f = new Float32Array(s);
    const i32 = new Int32Array(s);
    i32[12] = Math.max(PAD, a0 - PAD);
    i32[13] = Math.min(ny - PAD, a1 + PAD + 1);
    i32[14] = Math.max(PAD, b0 - PAD);
    i32[15] = Math.min(nx - PAD, b1 + PAD + 1);
    i32[16] = a0;
    i32[17] = a1;
    i32[18] = b0;
    i32[19] = b1;
    i32[24] = BIG;
    i32[25] = -1;
    i32[26] = BIG;
    i32[27] = -1;
    f[11] = vol;
    d.queue.writeBuffer(this.status, 0, s);
    const pv = new DataView(this.paramData);
    pv.setInt32(0, nx, true);
    pv.setInt32(4, ny, true);
    pv.setUint32(8, 2, true); // order: always 2; 1 drops the reconstruction
    pv.setUint32(12, NWG, true);
    pv.setFloat32(16, dx, true);
    pv.setFloat32(20, spec.mu, true);
    pv.setFloat32(24, spec.xi, true);
    pv.setFloat32(28, spec.cohesionPa / RHO, true);
    pv.setFloat32(32, spec.tMax, true);
    pv.setFloat32(36, spec.stopFrac, true);
    pv.setFloat32(40, spec.minTime, true);
    pv.setFloat32(44, 0, true);
    d.queue.writeBuffer(this.params, 0, this.paramData);
    if (grew || !this.bind) {
      this.bind = d.createBindGroup({
        layout: this.layout,
        entries: [
          { binding: 0, resource: { buffer: this.params } },
          { binding: 1, resource: { buffer: B.ter } },
          { binding: 2, resource: { buffer: B.U } },
          { binding: 3, resource: { buffer: B.U1 } },
          { binding: 4, resource: { buffer: B.R1 } },
          { binding: 5, resource: { buffer: B.PK } },
          { binding: 6, resource: { buffer: this.status } },
          { binding: 7, resource: { buffer: this.partials } },
        ],
      });
    }
    return true;
  }

  /** Queue up to ``steps`` steps that stop once the clock passes ``tTarget``. */
  encode(enc: GPUCommandEncoder, steps: number, tTarget: number) {
    if (!this.spec || !this.bind) return;
    new DataView(this.paramData).setFloat32(44, tTarget, true);
    this.device.queue.writeBuffer(this.params, 44, this.paramData, 44, 4);
    const pass = enc.beginComputePass({ label: "flow steps" });
    pass.setBindGroup(0, this.bind);
    for (let s = 0; s < steps; s++) {
      pass.setPipeline(this.pipes.rhs1);
      pass.dispatchWorkgroups(NWG);
      pass.setPipeline(this.pipes.adv1);
      pass.dispatchWorkgroups(NWG);
      pass.setPipeline(this.pipes.stage2);
      pass.dispatchWorkgroups(NWG);
      pass.setPipeline(this.pipes.finish);
      pass.dispatchWorkgroups(1);
      pass.setPipeline(this.pipes.ring);
      pass.dispatchWorkgroups(16);
    }
    pass.end();
  }

  /** After submitting: copy the status out and read it when the GPU gets there. */
  readStatus(enc: GPUCommandEncoder): (() => void) | null {
    const rb = this.readbacks.find((r) => !r.busy);
    if (!rb) return null;
    rb.busy = true;
    enc.copyBufferToBuffer(this.status, 0, rb.buf, 0, STATUS_BYTES);
    const gen = this.generation;
    return () => {
      rb.buf.mapAsync(GPUMapMode.READ).then(
        () => {
          const s = parseStatus(rb.buf.getMappedRange());
          rb.buf.unmap();
          rb.busy = false;
          if (gen === this.generation && (!this.latest || s.steps >= this.latest.steps)) this.latest = s;
        },
        () => {
          rb.busy = false;
        },
      );
    };
  }

  /** Read back the thickness, discharge and peaks. */
  async readFields(): Promise<{ U: Float32Array; PK: Float32Array }> {
    const n = this.spec!.nx * this.spec!.ny;
    const d = this.device;
    const mk = () => d.createBuffer({ size: n * 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const a = mk();
    const b = mk();
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.bufs!.U, 0, a, 0, n * 16);
    enc.copyBufferToBuffer(this.bufs!.PK, 0, b, 0, n * 16);
    d.queue.submit([enc.finish()]);
    await Promise.all([a.mapAsync(GPUMapMode.READ), b.mapAsync(GPUMapMode.READ)]);
    const U = new Float32Array(a.getMappedRange().slice(0));
    const PK = new Float32Array(b.getMappedRange().slice(0));
    a.destroy();
    b.destroy();
    return { U, PK };
  }

  /** Read the status after everything queued so far. */
  async statusNow(): Promise<Status> {
    const d = this.device;
    const rb = d.createBuffer({ size: STATUS_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = d.createCommandEncoder();
    enc.copyBufferToBuffer(this.status, 0, rb, 0, STATUS_BYTES);
    d.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const s = parseStatus(rb.getMappedRange());
    rb.destroy();
    return s;
  }
}

function parseStatus(buf: ArrayBuffer): Status {
  const f = new Float32Array(buf);
  const u = new Uint32Array(buf);
  const i = new Int32Array(buf);
  return {
    t: f[0],
    dt: f[2],
    steps: u[3],
    done: u[4],
    left: u[5],
    hitEdge: u[6],
    maxSpeed: f[8],
    peakMom: f[9],
    mom: f[10],
    vol: f[11],
    box: [i[12], i[13], i[14], i[15]],
    speedNow: f[22],
  };
}
