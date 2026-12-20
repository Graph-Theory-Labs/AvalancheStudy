// Drawing the mountain, the release areas, the flow and the powder cloud under a modeled sun and sky.

import renderWgsl from "./render.wgsl";
import type { Cloud } from "./cloud";
import { LUT_H, LUT_W, type SkyTable, toHalf } from "./sky";

export interface WindowGeom {
  nx: number;
  ny: number;
  dx: number;
  u0: number; // meters east of the 10 m grid's west edge, of the window's west edge
  v0: number; // meters south of the grid's north edge, of the window's north edge
  b: Float32Array; // the bed over the window
}

export interface SceneState {
  hover: number; // release area id (row + 1), 0 for none
  selected: number;
  flow: boolean;
  over: boolean; // the run has ended: draw its deposit
  path: boolean; // shade where the flow has been
  colorMode: 0 | 1 | 2; // 0 the realistic look, 1 speed, 2 thickness
  contourZ: number | null;
  simT: number; // seconds of avalanche, for the flow's churning texture
  showAreas: boolean; // tint every release area
  cloudT: number | null; // seconds into the run, for the powder cloud's billows; null: no cloud
}

export interface View {
  viewProj: Float32Array;
  eye: number[];
  right: number[];
  up: number[];
  fwd: number[];
  tanX: number;
  tanY: number;
  target: number[];
  dist: number;
}

export interface Tier {
  ovStep: number; // overview mesh: one vertex every this many 20 m texels
  shadowSize: number; // 0 for no shadows
  msaa: 1 | 4;
  nearUp: 1 | 2; // draw the 10 m terrain around the camera this many times finer, through a smooth surface
  cloudScale: number; // the powder cloud is marched at 1 / this of the screen's size each way
  cloudSteps: number; // march steps through it
  /** The renderer's speed-ups (docs/performance.md; the page's ?off= switches them off): relief noise only
   * where it shows, the sun's views drawn again only when they must be, the overview in blocks. */
  speed: { noise: boolean; shadows: boolean; blocks: boolean };
}

const VF = GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT;

/** The sun's views (shadow cascades): squares centered on the camera's target, each this many times
 * the camera's distance across (within limits, in meters). The nearest is the finest. Centered on the
 * target, they don't move as the camera turns around it, so they aren't drawn again while it does. */
const CASCADES: { k: number; lo: number; hi: number }[] = [
  { k: 1.3, lo: 500, hi: 16000 },
  { k: 5, lo: 2000, hi: 40000 },
  { k: 20, lo: 8000, hi: 64000 },
];
/** How far back toward the sun its eye sits from each view's center (m); depth runs 0 to 1 over twice this. */
const LIGHT_D = 50000;
const BILLOW = 28; // m: the powder cloud's billows, as render.wgsl has them
const CAM_FLOATS = 104;

// The shadows speed-up: each of the sun's views is drawn SHADOW_MARGIN wider and stays put until the
// camera's target has wandered SHADOW_WANDER of its width from its center. The ground around the target
// stays covered, and a moving camera seldom redraws them. The flow raises the ground by a few meters,
// which only the finest view resolves: only that one follows it, at most every FLOW_SHADOW_MS. At most
// one view is drawn again a frame; one that has to wait keeps the matrix it was drawn with, so its
// lookups stay right, a frame or two out of date.
const SHADOW_MARGIN = 1.25;
const SHADOW_WANDER = 0.1;
const FLOW_SHADOW_MS = 66;
// The blocks speed-up: the overview in blocks of OV_BLOCK cells, each culled against the view, left out
// where finer ground covers it, and drawn every 1, 2, 4, 8 or 16 cells: as coarse as keeps its height
// within OV_TAU pixels of the full mesh and its cells under OV_CELL_PX pixels across. Tiny triangles
// shade each pixel several times over. The sun's views get the blocks inside them, none coarser than
// half their texel (which their lookups' offset covers).
const OV_BLOCK = 64;
const OV_LEVELS = 5;
const OV_TAU = 2;
const OV_CELL_PX = 4;
interface OvBlocks {
  nbx: number;
  nby: number;
  err: Float32Array; // per block and level: how far (m) its mesh at that step lies from the full mesh at most
  hmin: Float32Array;
  hmax: Float32Array;
  first: number[]; // per level: its index list's place in the index buffer, and length
  count: number[];
  index: GPUBuffer;
  lev: Int8Array; // per block: the level chosen for the pass in hand, -1 for none
}
type Planes = number[][];
/** The view's side and near planes (clip space: x and y in -w..w, depth 0..w). */
function frustumPlanes(m: Float32Array): Planes {
  const r = (i: number) => [m[i], m[4 + i], m[8 + i], m[12 + i]];
  const [r0, r1, r2, r3] = [r(0), r(1), r(2), r(3)];
  const add = (a: number[], b: number[], k: number) => a.map((x, i) => x + k * b[i]);
  return [add(r3, r0, 1), add(r3, r0, -1), add(r3, r1, 1), add(r3, r1, -1), add(r3, r2, -1)];
}
function boxInFrustum(P: Planes, x0: number, y0: number, z0: number, x1: number, y1: number, z1: number): boolean {
  for (const p of P) {
    const x = p[0] > 0 ? x1 : x0, y = p[1] > 0 ? y1 : y0, z = p[2] > 0 ? z1 : z0;
    if (p[0] * x + p[1] * y + p[2] * z + p[3] < 0) return false;
  }
  return true;
}
/** Whether the box (x0..x1, z0..z1) lies inside grid g's outermost points by at least ``margin``. */
function boxInside(g: WindowGeom, x0: number, z0: number, x1: number, z1: number, margin: number): boolean {
  return x0 >= g.u0 + 0.5 * g.dx + margin && x1 <= g.u0 + (g.nx - 0.5) * g.dx - margin && z0 >= g.v0 + 0.5 * g.dx + margin && z1 <= g.v0 + (g.ny - 0.5) * g.dx - margin;
}

export class Renderer {
  readonly device: GPUDevice;
  readonly context: GPUCanvasContext;
  readonly tier: Tier;
  private format: GPUTextureFormat;
  private layout0: GPUBindGroupLayout;
  private layout1: GPUBindGroupLayout;
  private layout2: GPUBindGroupLayout;
  private pipes: Record<"sky" | "overview" | "patch" | "near" | "far" | "ovShadow" | "patchShadow" | "nearShadow" | "overviewBlocks" | "ovBlocksShadow", GPURenderPipeline>;
  private camBuf: GPUBuffer;
  private sceneBuf: GPUBuffer;
  private sampler: GPUSampler;
  private shadowSampler: GPUSampler;
  private color: GPUTexture | null = null;
  private depth: GPUTexture | null = null;
  private shadow: GPUTexture | null = null;
  private shadowLayers: GPUTextureView[] = [];
  /** What each of the sun's views was last drawn for (it's drawn again only when that changes), and with. */
  private drawnCasc: ({ m: Float32Array; texel: number; key: string } | null)[] = [null, null, null];
  /** Where each of the sun's views stands, with the shadows speed-up. */
  private anchors: ({ c: number[]; e: number } | null)[] = [null, null, null];
  private flowShadowAt = -1e9;
  private flowShadowKey = "-";
  /** The overview's blocks (the blocks speed-up), and the blocks each pass draws. */
  private ovBlocks: OvBlocks | null = null;
  private ovBlockBuf: GPUBuffer;
  private ovInst = new Uint32Array(16384 * 4);
  /** Bumped by every set*, so the page can tell when a frame would be the same as the last. */
  version = 0;
  /** Set by draw() when something it put off (a sun's view still to draw again) needs another frame. */
  needsFrame = false;
  /** Bumped whenever the ground that casts shadows changes. */
  private geomVersion = 0;
  private ovH: GPUTexture;
  private ovN: GPUTexture;
  private lab: GPUTexture;
  private land: GPUTexture;
  private sky: GPUTexture;
  private farH: GPUTexture;
  private nearH: GPUTexture;
  near: WindowGeom | null = null;
  private farIndex: GPUBuffer | null = null;
  private farCount = 0;
  private farGeom = { u0: 0, v0: 0, dx: 1, n: 0, on: false };
  patchH: GPUTexture;
  private index: GPUBuffer | null = null;
  private indexCount = 0;
  private meshW = 0;
  private bind0: GPUBindGroup | null = null;
  private bind1: GPUBindGroup | null = null;
  private bind2: GPUBindGroup | null = null;
  // the powder cloud: marched into its own target, then laid over the scene
  cloud: Cloud | null = null;
  private cloudLayout: GPUBindGroupLayout;
  private cloudLayout3: GPUBindGroupLayout;
  private bind3: GPUBindGroup | null = null; // the cloud's fields (or stand-ins when there is none)
  private bind3Key = "";
  private bind3Empty: GPUBindGroup | null = null;
  private drift = [0, 0];
  // where the billows have been carried to (m east, up, south), and how fast they rise (m/s), kept from
  // frame to frame so a change of speed never makes them jump
  private billow = [0, 0, 0];
  private rise = 1.5;
  private billowT: number | null = null;
  private patchUp = 1;
  private cloudPipe: GPURenderPipeline;
  private cloudU: GPUBuffer;
  private wrapSampler: GPUSampler;
  private cloudTarget: GPUTexture | null = null;
  private cloudBind: GPUBindGroup | null = null;
  private cloudBindKey = "";
  private compositePipe: GPURenderPipeline;
  private compositeBind: GPUBindGroup | null = null;
  private dummy: GPUBuffer;
  private ov = { nx: 1, ny: 1, dx: 1, step: 1, on: false };
  private labGeom = { nx: 1, ny: 1, dx: 10, on: false };
  private landOn = false;
  private skyTable: SkyTable | null = null;
  private sunDir = [0.5, 0.6, -0.5];
  private exposure = 1;
  win: WindowGeom | null = null;

  constructor(device: GPUDevice, canvas: HTMLCanvasElement, tier: Tier) {
    this.device = device;
    this.tier = tier;
    this.context = canvas.getContext("webgpu")!;
    this.format = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({ device, format: this.format, alphaMode: "opaque" });
    this.layout0 = device.createBindGroupLayout({
      label: "scene",
      entries: [
        { binding: 0, visibility: VF, buffer: { type: "uniform" } },
        { binding: 1, visibility: VF, buffer: { type: "uniform" } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, texture: { sampleType: "unfilterable-float" } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "uint" } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
        { binding: 6, visibility: GPUShaderStage.VERTEX, texture: { sampleType: "unfilterable-float" } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 8, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 9, visibility: GPUShaderStage.VERTEX, texture: { sampleType: "unfilterable-float" } },
        { binding: 10, visibility: GPUShaderStage.VERTEX, texture: { sampleType: "unfilterable-float" } },
        { binding: 11, visibility: GPUShaderStage.VERTEX, buffer: { type: "read-only-storage" } },
      ],
    });
    this.layout1 = device.createBindGroupLayout({
      label: "flow",
      entries: [
        { binding: 0, visibility: VF, buffer: { type: "read-only-storage" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "read-only-storage" } },
      ],
    });
    this.layout2 = device.createBindGroupLayout({
      label: "shadow",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth", viewDimension: "2d-array" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "comparison" } },
      ],
    });
    // the cloud's own pass: its noise, the scene's depth, a wrapping sampler
    this.cloudLayout = device.createBindGroupLayout({
      label: "cloud draw",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float", viewDimension: "3d" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "depth", multisampled: tier.msaa > 1 } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
      ],
    });
    // the cloud's fields, for its own pass and for the ground's shade under it
    this.cloudLayout3 = device.createBindGroupLayout({
      label: "cloud fields",
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: "uniform" } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "unfilterable-float" } },
      ],
    });
    // without multisampling the cloud reads a plain depth texture
    const mod = device.createShaderModule({ label: "render", code: tier.msaa > 1 ? renderWgsl : renderWgsl.replace("texture_depth_multisampled_2d", "texture_depth_2d") });
    const full = device.createPipelineLayout({ bindGroupLayouts: [this.layout0, this.layout1, this.layout2, this.cloudLayout3] });
    const shadowL = device.createPipelineLayout({ bindGroupLayouts: [this.layout0, this.layout1] });
    const skyL = device.createPipelineLayout({ bindGroupLayouts: [this.layout0] });
    const ms = { count: tier.msaa };
    const main = (vs: string, fs: string, topology: GPUPrimitiveTopology) =>
      device.createRenderPipeline({
        label: vs,
        layout: full,
        vertex: { module: mod, entryPoint: vs },
        fragment: { module: mod, entryPoint: fs, targets: [{ format: this.format }] },
        primitive: topology === "triangle-strip" ? { topology, stripIndexFormat: "uint32", cullMode: "none" } : { topology, cullMode: "none" },
        depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "greater" },
        multisample: ms,
      });
    // depth only
    const shadowPipe = (vs: string, topology: GPUPrimitiveTopology) =>
      device.createRenderPipeline({
        label: vs,
        layout: shadowL,
        vertex: { module: mod, entryPoint: vs },
        primitive: topology === "triangle-strip" ? { topology, stripIndexFormat: "uint32", cullMode: "none" } : { topology, cullMode: "none" },
        depthStencil: { format: "depth32float", depthWriteEnabled: true, depthCompare: "less", depthBias: 2, depthBiasSlopeScale: 2.5 },
      });
    this.pipes = {
      sky: device.createRenderPipeline({
        label: "sky",
        layout: skyL,
        vertex: { module: mod, entryPoint: "vsSky" },
        fragment: { module: mod, entryPoint: "fsSky", targets: [{ format: this.format }] },
        primitive: { topology: "triangle-list" },
        depthStencil: { format: "depth32float", depthWriteEnabled: false, depthCompare: "always" },
        multisample: ms,
      }),
      overview: main("vsOverview", "fsOverview", "triangle-strip"),
      far: main("vsFar", "fsFar", "triangle-strip"),
      near: main("vsNear", "fsNear", "triangle-list"),
      patch: main("vsPatch", "fsPatch", "triangle-list"),
      ovShadow: shadowPipe("vsOverviewShadow", "triangle-strip"),
      patchShadow: shadowPipe("vsPatchShadow", "triangle-list"),
      nearShadow: shadowPipe("vsNearShadow", "triangle-list"),
      overviewBlocks: main("vsOverviewBlocks", "fsOverview", "triangle-list"),
      ovBlocksShadow: shadowPipe("vsOverviewBlocksShadow", "triangle-list"),
    };
    this.ovBlockBuf = device.createBuffer({ label: "overview blocks", size: this.ovInst.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
    this.cloudPipe = device.createRenderPipeline({
      label: "cloud",
      layout: device.createPipelineLayout({ bindGroupLayouts: [this.layout0, this.cloudLayout, this.layout2, this.cloudLayout3] }),
      vertex: { module: mod, entryPoint: "vsSky" },
      fragment: { module: mod, entryPoint: "fsCloud", targets: [{ format: "rgba16float" }] },
      primitive: { topology: "triangle-list" },
    });
    this.cloudU = device.createBuffer({ label: "cloud draw", size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.bind3Empty = device.createBindGroup({
      layout: this.cloudLayout3,
      entries: [
        { binding: 0, resource: { buffer: this.cloudU } },
        { binding: 1, resource: this.tex(1, 1, "rgba16float", new Uint16Array(4), 8).createView() },
        { binding: 2, resource: this.tex(1, 1, "r32float", new Float32Array(1), 4).createView() },
      ],
    });
    this.wrapSampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "repeat", addressModeV: "repeat", addressModeW: "repeat" });
    const comp = device.createShaderModule({ label: "cloud over the scene", code: COMPOSITE });
    this.compositePipe = device.createRenderPipeline({
      label: "cloud over the scene",
      layout: "auto",
      vertex: { module: comp, entryPoint: "vs" },
      fragment: {
        module: comp,
        entryPoint: "fs",
        targets: [{ format: this.format, blend: { color: { srcFactor: "one", dstFactor: "one-minus-src-alpha" }, alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha" } } }],
      },
      primitive: { topology: "triangle-list" },
    });
    this.camBuf = device.createBuffer({ size: CAM_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sceneBuf = device.createBuffer({ size: 128, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.sampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" });
    this.shadowSampler = device.createSampler({ compare: "less-equal", magFilter: "linear", minFilter: "linear" });
    this.dummy = device.createBuffer({ size: 64, usage: GPUBufferUsage.STORAGE });
    this.ovH = this.tex(1, 1, "r32float", new Float32Array([0]), 4);
    this.ovN = this.tex(1, 1, "rgba8unorm", new Uint8Array([128, 255, 128, 255]), 4);
    this.lab = this.tex(1, 1, "r16uint", new Uint16Array([0, 0]), 2);
    this.land = this.tex(1, 1, "rg8unorm", new Uint8Array([0, 0]), 2);
    this.sky = this.tex(1, 1, "rgba16float", new Uint16Array([0, 0, 0, 0]), 8);
    this.patchH = this.tex(1, 1, "r32float", new Float32Array([0]), 4);
    this.farH = this.tex(1, 1, "r32float", new Float32Array([0]), 4);
    this.nearH = this.tex(1, 1, "r32float", new Float32Array([0]), 4);
    // one layer for each of the sun's views
    const ss = tier.shadowSize > 0 ? tier.shadowSize : 1;
    this.shadow = device.createTexture({ size: [ss, ss, CASCADES.length], format: "depth32float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
    this.shadowLayers = CASCADES.map((_, k) => this.shadow!.createView({ dimension: "2d", baseArrayLayer: k, arrayLayerCount: 1 }));
    this.bind2 = device.createBindGroup({
      layout: this.layout2,
      entries: [
        { binding: 0, resource: this.shadow.createView({ dimension: "2d-array" }) },
        { binding: 1, resource: this.shadowSampler },
      ],
    });
    this.setFlow(null);
  }

  private tex(w: number, h: number, format: GPUTextureFormat, data: ArrayBufferView, bpp: number): GPUTexture {
    const t = this.device.createTexture({ size: [w, h], format, usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.device.queue.writeTexture({ texture: t }, data as ArrayBufferView<ArrayBuffer>, { bytesPerRow: w * bpp }, [w, h]);
    return t;
  }

  /** The whole mountain: heights (m) on a grid of ``dx``, drawn every ``step`` texels. */
  setOverview(z: Float32Array, nx: number, ny: number, dx: number, step: number) {
    this.version++;
    this.ovH.destroy();
    this.ovN.destroy();
    this.ovH = this.tex(nx, ny, "r32float", z, 4);
    // normals, and an occlusion term from how far the ground sits below its surroundings
    const b1 = boxBlur(z, nx, ny, 3);
    const b2 = boxBlur(z, nx, ny, 14);
    const nrm = new Uint8Array(nx * ny * 4);
    for (let r = 0; r < ny; r++) {
      for (let c = 0; c < nx; c++) {
        const k = r * nx + c;
        const cl = Math.max(0, c - 1), cr = Math.min(nx - 1, c + 1);
        const ru = Math.max(0, r - 1), rd = Math.min(ny - 1, r + 1);
        const gx = (z[r * nx + cr] - z[r * nx + cl]) / ((cr - cl) * dx);
        const gz = (z[rd * nx + c] - z[ru * nx + c]) / ((rd - ru) * dx);
        const inv = 1 / Math.hypot(gx, 1, gz);
        nrm[k * 4] = Math.round((-gx * inv * 0.5 + 0.5) * 255);
        nrm[k * 4 + 1] = Math.round((inv * 0.5 + 0.5) * 255);
        nrm[k * 4 + 2] = Math.round((-gz * inv * 0.5 + 0.5) * 255);
        const ao = 1 - Math.max(0, b1[k] - z[k]) / 45 - Math.max(0, b2[k] - z[k]) / 260;
        nrm[k * 4 + 3] = Math.round(Math.min(1, Math.max(0.3, ao)) * 255);
      }
    }
    this.ovN = this.tex(nx, ny, "rgba8unorm", nrm, 4);
    // the mesh as one triangle strip per row, joined by restarts
    const W = Math.ceil(nx / step);
    const H = Math.ceil(ny / step);
    const idx = new Uint32Array((H - 1) * (W * 2 + 1));
    let o = 0;
    for (let b = 0; b < H - 1; b++) {
      for (let a = 0; a < W; a++) {
        idx[o++] = b * W + a;
        idx[o++] = (b + 1) * W + a;
      }
      idx[o++] = 0xffffffff;
    }
    this.index?.destroy();
    this.index = this.device.createBuffer({ size: idx.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(this.index, 0, idx);
    this.indexCount = idx.length;
    this.meshW = W;
    this.ov = { nx, ny, dx, step, on: true };
    this.ovBlocks?.index.destroy();
    this.ovBlocks = this.tier.speed.blocks ? this.buildBlocks(z, nx, ny) : null;
    this.bind0 = null;
    this.geomVersion++;
  }

  /** The overview's blocks of OV_BLOCK cells: each one's height range, and for each step 2^L how far (m)
   * its mesh at that step lies from the full mesh at most (the greatest difference at the full mesh's
   * points, where two such meshes differ most); and the index lists of a block at each step. */
  private buildBlocks(z: Float32Array, nx: number, ny: number): OvBlocks {
    const t0 = performance.now();
    const BS = OV_BLOCK, NL = OV_LEVELS;
    const nbx = Math.ceil((nx - 1) / BS), nby = Math.ceil((ny - 1) / BS);
    const H = (x: number, y: number) => z[Math.min(y, ny - 1) * nx + Math.min(x, nx - 1)];
    const nbk = nbx * nby;
    const err = new Float32Array(nbk * NL), hmin = new Float32Array(nbk), hmax = new Float32Array(nbk);
    for (let bj = 0; bj < nby; bj++) {
      for (let bi = 0; bi < nbx; bi++) {
        const k = bj * nbx + bi, c0 = bi * BS, r0 = bj * BS;
        let lo = Infinity, hi = -Infinity;
        for (let j = 0; j <= BS; j++) {
          for (let i = 0; i <= BS; i++) {
            const h = H(c0 + i, r0 + j);
            if (h < lo) lo = h;
            if (h > hi) hi = h;
          }
        }
        hmin[k] = lo;
        hmax[k] = hi;
        for (let L = 1; L < NL; L++) {
          const s = 1 << L, m = BS / s;
          let e = err[k * NL + L - 1];
          // quad by quad, each split as the index lists split it
          for (let qb = 0; qb < m; qb++) {
            for (let qa = 0; qa < m; qa++) {
              const x0 = c0 + qa * s, y0 = r0 + qb * s;
              const h00 = H(x0, y0), h10 = H(x0 + s, y0), h01 = H(x0, y0 + s), h11 = H(x0 + s, y0 + s);
              for (let j = 0; j <= s; j++) {
                const v = j / s;
                for (let i = 0; i <= s; i++) {
                  const u = i / s;
                  const hc = u + v <= 1 ? h00 + u * (h10 - h00) + v * (h01 - h00) : h11 + (1 - u) * (h01 - h11) + (1 - v) * (h10 - h11);
                  const d = Math.abs(H(x0 + i, y0 + j) - hc);
                  if (d > e) e = d;
                }
              }
            }
          }
          err[k * NL + L] = e;
        }
      }
    }
    const idx: number[] = [];
    const first: number[] = [];
    const count: number[] = [];
    for (let L = 0; L < NL; L++) {
      const s = 1 << L, m = BS / s, n = m + 1;
      first.push(idx.length);
      for (let b = 0; b < m; b++) {
        for (let a = 0; a < m; a++) {
          const v00 = b * n + a, v01 = (b + 1) * n + a, v10 = b * n + a + 1, v11 = (b + 1) * n + a + 1;
          idx.push(v00, v01, v10, v01, v10, v11); // the diagonal the whole mesh's strips use
        }
      }
      count.push(idx.length - first[L]);
    }
    const u16 = new Uint16Array(idx.length + (idx.length % 2));
    u16.set(idx);
    const index = this.device.createBuffer({ label: "overview block indices", size: u16.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    this.device.queue.writeBuffer(index, 0, u16);
    (window as unknown as { __blocksMs: number }).__blocksMs = performance.now() - t0;
    return { nbx, nby, err, hmin, hmax, first, count, index, lev: new Int8Array(nbk) };
  }

  /** Append the blocks to draw, grouped by step, to ``out`` (four numbers each), and give how many at
   * each step. ``levelOf`` gives each block's level, or -1 to leave it out; ``tag`` (the sun's view) goes
   * in the step's high bits. */
  private selectBlocks(levelOf: (k: number, x0: number, x1: number, y0: number, y1: number, z0: number, z1: number) => number, tag: number, out: number[]): number[] {
    const B = this.ovBlocks!;
    const { nbx, nby, lev } = B;
    const dx = this.ov.dx;
    for (let bj = 0; bj < nby; bj++) {
      for (let bi = 0; bi < nbx; bi++) {
        const k = bj * nbx + bi, c0 = bi * OV_BLOCK, r0 = bj * OV_BLOCK;
        const x0 = (c0 + 0.5) * dx, x1 = (Math.min(c0 + OV_BLOCK, this.ov.nx - 1) + 0.5) * dx;
        const z0 = (r0 + 0.5) * dx, z1 = (Math.min(r0 + OV_BLOCK, this.ov.ny - 1) + 0.5) * dx;
        lev[k] = levelOf(k, x0, x1, B.hmin[k], B.hmax[k], z0, z1);
      }
    }
    const lists: number[][] = Array.from({ length: OV_LEVELS }, () => []);
    for (let bj = 0; bj < nby; bj++) {
      for (let bi = 0; bi < nbx; bi++) {
        const l = lev[bj * nbx + bi];
        if (l < 0) continue;
        // a neighbor that is left out (out of view, or under finer ground) shares no edge that shows
        const side = (i: number, j: number) => {
          if (i < 0 || j < 0 || i >= nbx || j >= nby) return l;
          const m = lev[j * nbx + i];
          return m > l ? m : l;
        };
        const nb = (side(bi, bj - 1) | (side(bi, bj + 1) << 8) | (side(bi - 1, bj) << 16) | (side(bi + 1, bj) << 24)) >>> 0;
        lists[l].push(bi * OV_BLOCK, bj * OV_BLOCK, ((1 << l) | (tag << 16)) >>> 0, nb);
      }
    }
    for (const li of lists) for (const x of li) out.push(x);
    return lists.map((li) => li.length / 4);
  }

  hideOverview() {
    this.version++;
    this.ov.on = false;
    this.farGeom.on = false;
    this.geomVersion++;
  }

  /** The land beyond the grid: heights (m) on an n x n grid of ``dx``, its northwest corner at (u0, v0). */
  setFar(z: Float32Array, n: number, dx: number, u0: number, v0: number) {
    this.version++;
    this.farH.destroy();
    this.farH = this.tex(n, n, "r32float", z, 4);
    if (!this.farIndex) {
      const idx = new Uint32Array((n - 1) * (n * 2 + 1));
      let o = 0;
      for (let b = 0; b < n - 1; b++) {
        for (let a = 0; a < n; a++) {
          idx[o++] = b * n + a;
          idx[o++] = (b + 1) * n + a;
        }
        idx[o++] = 0xffffffff;
      }
      this.farIndex = this.device.createBuffer({ size: idx.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
      this.device.queue.writeBuffer(this.farIndex, 0, idx);
      this.farCount = idx.length;
    }
    this.farGeom = { u0, v0, dx, n, on: true };
    this.bind0 = null;
  }

  setLabels(lab: Uint16Array | null, nx: number, ny: number, dx: number) {
    this.version++;
    this.lab.destroy();
    if (lab) {
      this.lab = this.tex(nx, ny, "r16uint", lab, 2);
      this.labGeom = { nx, ny, dx, on: true };
    } else {
      this.lab = this.tex(1, 1, "r16uint", new Uint16Array([0, 0]), 2);
      this.labGeom = { nx: 1, ny: 1, dx, on: false };
    }
    this.bind0 = null;
  }

  /** Canopy cover and tree height (0 to 1 of 50 m) on the overview grid; null for none. */
  setLand(cover: Uint8Array | null, height: Uint8Array | null, nx: number, ny: number) {
    this.version++;
    this.land.destroy();
    if (cover && height) {
      const rg = new Uint8Array(nx * ny * 2);
      for (let k = 0; k < nx * ny; k++) {
        rg[k * 2] = cover[k];
        rg[k * 2 + 1] = height[k];
      }
      this.land = this.tex(nx, ny, "rg8unorm", rg, 2);
      this.landOn = true;
    } else {
      this.land = this.tex(1, 1, "rg8unorm", new Uint8Array([0, 0]), 2);
      this.landOn = false;
    }
    this.bind0 = null;
  }

  setSky(t: SkyTable, sunDir: number[]) {
    this.version++;
    const half = new Uint16Array(LUT_W * LUT_H * 4);
    for (let k = 0; k < half.length; k++) half[k] = toHalf(t.data[k]);
    this.sky.destroy();
    this.sky = this.tex(LUT_W, LUT_H, "rgba16float", half, 8);
    this.skyTable = t;
    this.sunDir = sunDir;
    // expose so that snow in full sun sits just under white
    const lum = (v: number[]) => 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
    const snowLit = (0.88 / Math.PI) * (lum(t.sun) * Math.max(0.25, sunDir[1]) + lum(t.skyUp));
    this.exposure = 0.62 / Math.max(snowLit, 1e-3);
    this.bind0 = null;
  }

  /** The run's window: drawn at full resolution, and where the flow is looked up. */
  setWindow(w: WindowGeom | null) {
    this.version++;
    this.win = w;
    this.patchH.destroy();
    // drawn finer through a smooth surface, like the streamed terrain; the flow is still looked up on
    // the solver's own grid
    this.patchUp = w && this.tier.nearUp === 2 ? 2 : 1;
    const d = w && this.patchUp === 2 ? finer(w) : w;
    this.patchH = d ? this.tex(d.nx, d.ny, "r32float", d.b, 4) : this.tex(1, 1, "r32float", new Float32Array([0]), 4);
    this.bind0 = null;
    this.geomVersion++;
  }

  /** The exact 10 m terrain streamed around the camera; null for none. With ``tier.nearUp`` 2 it's drawn
   * twice as fine, through a smooth surface that passes through every 10 m point, so a ridge's outline
   * is a curve rather than the zig-zag of 10 m triangles (which stay several pixels wide out to about
   * 5 km on a large screen). Its slopes, and so its light and its snow and rock, stay the data's own. */
  setNear(w: WindowGeom | null) {
    this.version++;
    if (w && this.tier.nearUp === 2) w = finer(w);
    this.near = w;
    this.nearH.destroy();
    this.nearH = w ? this.tex(w.nx, w.ny, "r32float", w.b, 4) : this.tex(1, 1, "r32float", new Float32Array([0]), 4);
    this.bind0 = null;
    this.geomVersion++;
  }

  setFlow(bufs: { U: GPUBuffer; PK: GPUBuffer } | null) {
    this.version++;
    this.geomVersion++;
    this.bind1 = this.device.createBindGroup({
      layout: this.layout1,
      entries: [
        { binding: 0, resource: { buffer: bufs ? bufs.U : this.dummy } },
        { binding: 1, resource: { buffer: bufs ? bufs.PK : this.dummy } },
      ],
    });
  }

  private ensureBind0() {
    if (this.bind0) return;
    this.bind0 = this.device.createBindGroup({
      layout: this.layout0,
      entries: [
        { binding: 0, resource: { buffer: this.camBuf } },
        { binding: 1, resource: { buffer: this.sceneBuf } },
        { binding: 2, resource: this.ovH.createView() },
        { binding: 3, resource: this.ovN.createView() },
        { binding: 4, resource: this.lab.createView() },
        { binding: 5, resource: this.sampler },
        { binding: 6, resource: this.patchH.createView() },
        { binding: 7, resource: this.sky.createView() },
        { binding: 8, resource: this.land.createView() },
        { binding: 9, resource: this.farH.createView() },
        { binding: 10, resource: this.nearH.createView() },
        { binding: 11, resource: { buffer: this.ovBlockBuf } },
      ],
    });
  }

  /** An orthographic view from the sun over a square of ``extent`` meters around ``c``, snapped to its texels. */
  private lightMatrix(c: number[], extent: number): Float32Array {
    const L = normalize(this.sunDir);
    const f = [-L[0], -L[1], -L[2]];
    let r = normalize(cross(f, [0, 1, 0]));
    if (!isFinite(r[0])) r = [1, 0, 0];
    const u = cross(r, f);
    const size = this.tier.shadowSize || 1;
    const texel = extent / size;
    const cx = dot(c, r), cy = dot(c, u);
    const sx = Math.round(cx / texel) * texel - cx, sy = Math.round(cy / texel) * texel - cy;
    const cc = [c[0] + r[0] * sx + u[0] * sy, c[1] + r[1] * sx + u[1] * sy, c[2] + r[2] * sx + u[2] * sy];
    const D = LIGHT_D;
    const e = [cc[0] + L[0] * D, cc[1] + L[1] * D, cc[2] + L[2] * D];
    const view = [
      r[0], u[0], -f[0], 0,
      r[1], u[1], -f[1], 0,
      r[2], u[2], -f[2], 0,
      -dot(r, e), -dot(u, e), dot(f, e), 1,
    ];
    const far = 2 * D;
    const s = 2 / extent;
    // depth runs 0 at the eye to 1 at ``far``
    const proj = [s, 0, 0, 0, 0, s, 0, 0, 0, 0, -1 / far, 0, 0, 0, 0, 1];
    return mul(proj, view);
  }

  /** The sun's views for this camera, with each one's texel (m). Their widths go in quarter-octave
   * steps, so the shadows' texels hold still while the camera zooms between steps, and their centers
   * are snapped to texels, so the shadows' edges hold still while it pans. */
  private cascades(v: View): { m: Float32Array; texel: number }[] {
    const size = this.tier.shadowSize || 1;
    return CASCADES.map(({ k, lo, hi }, i) => {
      const e = Math.min(hi, Math.max(lo, Math.pow(2, Math.ceil(Math.log2(k * v.dist) * 4) / 4)));
      if (!this.tier.speed.shadows) return { m: this.lightMatrix(v.target, e), texel: e / size };
      // wider, and left where it is until the target has wandered a tenth of its width
      const eM = e * SHADOW_MARGIN;
      const a = this.anchors[i];
      if (!a || a.e !== eM || Math.hypot(v.target[0] - a.c[0], v.target[2] - a.c[2]) > SHADOW_WANDER * eM) this.anchors[i] = { c: [...v.target], e: eM };
      const A = this.anchors[i]!;
      return { m: this.lightMatrix(A.c, A.e), texel: A.e / size };
    });
  }

  draw(enc: GPUCommandEncoder, v: View, s: SceneState) {
    const canvas = this.context.canvas as HTMLCanvasElement;
    const w = canvas.width;
    const h = canvas.height;
    const ms = this.tier.msaa;
    if (!this.depth || this.depth.width !== w || this.depth.height !== h) {
      this.depth?.destroy();
      this.color?.destroy();
      this.depth = this.device.createTexture({ size: [w, h], format: "depth32float", sampleCount: ms, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      this.cloudTarget?.destroy();
      const sc = this.tier.cloudScale;
      this.cloudTarget = this.device.createTexture({ size: [Math.ceil(w / sc), Math.ceil(h / sc)], format: "rgba16float", usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
      this.compositeBind = this.device.createBindGroup({
        layout: this.compositePipe.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: this.cloudTarget.createView() },
          { binding: 1, resource: this.sampler },
        ],
      });
      this.cloudBindKey = "";
      this.color = ms > 1 ? this.device.createTexture({ size: [w, h], format: this.format, sampleCount: ms, usage: GPUTextureUsage.RENDER_ATTACHMENT }) : null;
    }
    const realistic = s.colorMode === 0;
    const shadowsOn = this.tier.shadowSize > 0;
    const cl = this.cloud;
    const cs = cl?.latest;
    const cloudOn = !!(cl && cl.geom && cl.field && cl.bedTex && cs && cs.box && s.cloudT !== null && realistic);
    if (cloudOn) this.setCloudFields(s.cloudT!);
    const win = this.win;
    const near = this.near && this.ov.on ? this.near : null;

    // Which of the sun's views are drawn again this frame: each when it moves or the ground under it
    // changes (the flow raises the run's ground while it runs). With the shadows speed-up only the finest
    // follows the flow, at most every FLOW_SHADOW_MS, and at most one is drawn a frame; one that waits
    // keeps the matrix it was drawn with, for the lookups below.
    const casc = shadowsOn ? this.cascades(v) : [];
    const policy = this.tier.speed.shadows;
    const flowNow = win && s.flow && realistic ? `${s.simT}` : "-";
    let flowKey = flowNow;
    if (policy && flowNow !== "-") {
      const now = performance.now();
      if (now - this.flowShadowAt >= FLOW_SHADOW_MS) {
        this.flowShadowAt = now;
        this.flowShadowKey = flowNow;
      }
      flowKey = this.flowShadowKey;
    }
    this.needsFrame = flowKey !== flowNow;
    const redraw: boolean[] = [];
    casc.forEach((c, k) => {
      const key = `${this.geomVersion}|${policy && k > 0 ? "-" : flowKey}|${s.colorMode}|${c.m.join(",")}`;
      const prev = this.drawnCasc[k];
      let go = !prev || prev.key !== key;
      if (go && policy && prev && redraw.some((x) => x)) {
        go = false;
        this.needsFrame = true;
      }
      if (go) this.drawnCasc[k] = { m: c.m, texel: c.texel, key };
      else if (prev) casc[k] = { m: prev.m, texel: prev.texel };
      redraw.push(go);
    });
    const t = this.skyTable;
    const cam = new Float32Array(CAM_FLOATS);
    cam.set(v.viewProj, 0);
    casc.forEach((c, k) => cam.set(c.m, 16 + 16 * k));
    cam.set([v.eye[0], v.eye[1], v.eye[2], 1], 64);
    cam.set([this.sunDir[0], this.sunDir[1], this.sunDir[2], this.exposure], 68);
    cam.set(t ? [t.sun[0], t.sun[1], t.sun[2], 0] : [10, 10, 10, 0], 72);
    cam.set(t ? [t.skyUp[0], t.skyUp[1], t.skyUp[2], 0] : [3, 3, 3, 0], 76);
    cam.set([v.right[0], v.right[1], v.right[2], v.tanX], 80);
    cam.set([v.up[0], v.up[1], v.up[2], v.tanY], 84);
    cam.set([v.fwd[0], v.fwd[1], v.fwd[2], shadowsOn ? 1 : 0], 88);
    cam.set([realistic ? 1 : 0, s.showAreas ? 1 : 0, casc.length, 1 / (2 * LIGHT_D)], 92);
    // each view's texel (m), and its depth offset: half a texel and 15 cm, in depth units
    casc.forEach((c, k) => {
      cam[96 + k] = c.texel;
      cam[100 + k] = (0.5 * c.texel + 0.15) / (2 * LIGHT_D);
    });
    this.device.queue.writeBuffer(this.camBuf, 0, cam);
    const sc = new ArrayBuffer(128);
    const u = new Uint32Array(sc);
    const f = new Float32Array(sc);
    let flags = 0;
    if (this.labGeom.on) flags |= 1;
    if (win && s.flow) flags |= 2;
    if (win) flags |= 4;
    if (s.over) flags |= 8;
    if (s.contourZ !== null) flags |= 16;
    if (s.path) flags |= 32;
    if (this.landOn) flags |= 64;
    if (cloudOn) flags |= 256;
    if (near) flags |= 128;
    if (this.tier.speed.noise) flags |= 512;
    u[0] = this.ov.nx;
    u[1] = this.ov.ny;
    f[2] = this.ov.dx;
    u[3] = this.ov.step;
    u[4] = this.labGeom.nx;
    u[5] = this.labGeom.ny;
    f[6] = this.labGeom.dx;
    u[7] = flags;
    u[8] = s.hover;
    u[9] = s.selected;
    u[10] = s.colorMode;
    u[11] = this.meshW;
    f[12] = win ? win.u0 : 0;
    f[13] = win ? win.v0 : 0;
    f[14] = win ? win.dx : 1;
    f[15] = s.contourZ ?? 0;
    u[16] = win ? win.nx : 0;
    u[17] = win ? win.ny : 0;
    f[18] = s.simT;
    f[19] = this.patchUp;
    f[20] = this.farGeom.u0;
    f[21] = this.farGeom.v0;
    f[22] = this.farGeom.dx;
    f[23] = this.farGeom.n;
    f[24] = near ? near.u0 : 0;
    f[25] = near ? near.v0 : 0;
    f[26] = near ? near.dx : 1;
    u[28] = near ? near.nx : 0;
    u[29] = near ? near.ny : 0;
    u[30] = this.tier.nearUp; // its normals over 10 m each way, as the data's own
    this.device.queue.writeBuffer(this.sceneBuf, 0, sc);
    this.ensureBind0();

    // The overview's blocks (the blocks speed-up): which each pass draws, and at what step. The main
    // pass's blocks are culled against the view and left out under finer ground; the sun's views get the
    // blocks inside them. Never finer than the tier's own step.
    const blocks = this.ovBlocks && this.ov.on ? this.ovBlocks : null;
    let mainCounts: number[] | null = null;
    const shadowCounts: (number[] | null)[] = [null, null, null];
    const shadowFirst = [0, 0, 0];
    if (blocks) {
      const inst: number[] = [];
      const minL = Math.round(Math.log2(Math.max(1, this.ov.step)));
      const covered = (x0: number, z0: number, x1: number, z1: number) =>
        (!!near && boxInside(near, x0, z0, x1, z1, this.ov.dx + 2 * near.dx)) || (!!win && boxInside(win, x0, z0, x1, z1, this.ov.dx + 2 * win.dx));
      const K = h / (2 * v.tanY); // pixels a radian
      const P = frustumPlanes(v.viewProj);
      const e = v.eye;
      mainCounts = this.selectBlocks((k, x0, x1, y0, y1, z0, z1) => {
        if (covered(x0, z0, x1, z1) || !boxInFrustum(P, x0, y0, z0, x1, y1, z1)) return -1;
        const d = Math.max(1, Math.hypot(Math.max(x0 - e[0], 0, e[0] - x1), Math.max(y0 - e[1], 0, e[1] - y1), Math.max(z0 - e[2], 0, e[2] - z1)));
        for (let l = OV_LEVELS - 1; l > minL; l--) {
          if (blocks.err[k * OV_LEVELS + l] * K <= OV_TAU * d && this.ov.dx * (1 << l) * K <= OV_CELL_PX * d) return l;
        }
        return minL;
      }, 0, inst);
      casc.forEach((c, ck) => {
        if (!redraw[ck]) return;
        shadowFirst[ck] = inst.length / 4;
        const m = c.m;
        shadowCounts[ck] = this.selectBlocks((k, x0, x1, y0, y1, z0, z1) => {
          if (covered(x0, z0, x1, z1)) return -1;
          let ax = Infinity, bx = -Infinity, ay = Infinity, by = -Infinity;
          for (let i = 0; i < 8; i++) {
            const x = i & 1 ? x1 : x0, y = i & 2 ? y1 : y0, z = i & 4 ? z1 : z0;
            const px = m[0] * x + m[4] * y + m[8] * z + m[12];
            const py = m[1] * x + m[5] * y + m[9] * z + m[13];
            ax = Math.min(ax, px);
            bx = Math.max(bx, px);
            ay = Math.min(ay, py);
            by = Math.max(by, py);
          }
          if (bx < -1 || ax > 1 || by < -1 || ay > 1) return -1;
          for (let l = OV_LEVELS - 1; l > minL; l--) if (blocks.err[k * OV_LEVELS + l] <= 0.5 * c.texel) return l;
          return minL;
        }, ck, inst);
      });
      this.ovInst.set(inst);
      this.device.queue.writeBuffer(this.ovBlockBuf, 0, this.ovInst, 0, inst.length);
    }
    const drawBlocks = (p: GPURenderPassEncoder, counts: number[], firstInstance: number) => {
      let at = firstInstance;
      for (let l = 0; l < OV_LEVELS; l++) {
        if (counts[l]) p.drawIndexed(blocks!.count[l], counts[l], blocks!.first[l], 0, at);
        at += counts[l];
      }
    };

    // the sun's views; the view's number goes to the shaders as the instance (or in the blocks' step)
    casc.forEach((c, k) => {
      if (!redraw[k]) return;
      const sp = enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view: this.shadowLayers[k], depthClearValue: 1, depthLoadOp: "clear", depthStoreOp: "store" } });
      sp.setBindGroup(0, this.bind0!);
      sp.setBindGroup(1, this.bind1!);
      if (blocks && shadowCounts[k]) {
        sp.setPipeline(this.pipes.ovBlocksShadow);
        sp.setIndexBuffer(blocks.index, "uint16");
        drawBlocks(sp, shadowCounts[k]!, shadowFirst[k]);
      } else if (this.ov.on && this.index) {
        sp.setPipeline(this.pipes.ovShadow);
        sp.setIndexBuffer(this.index, "uint32");
        sp.drawIndexed(this.indexCount, 1, 0, 0, k);
      }
      if (win) {
        sp.setPipeline(this.pipes.patchShadow);
        sp.draw(6 * ((win.nx - 1) * this.patchUp) * ((win.ny - 1) * this.patchUp), 1, 0, k);
      }
      if (near) {
        sp.setPipeline(this.pipes.nearShadow);
        sp.draw(6 * (near.nx - 1) * (near.ny - 1), 1, 0, k);
      }
      sp.end();
    });

    const target = this.context.getCurrentTexture().createView();
    const pass = enc.beginRenderPass({
      colorAttachments: [
        ms > 1
          ? { view: this.color!.createView(), resolveTarget: target, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "discard" }
          : { view: target, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: "clear", storeOp: "store" },
      ],
      depthStencilAttachment: { view: this.depth.createView(), depthClearValue: 0, depthLoadOp: "clear", depthStoreOp: cloudOn ? "store" : "discard" },
    });
    pass.setBindGroup(0, this.bind0!);
    pass.setPipeline(this.pipes.sky);
    pass.draw(3);
    pass.setBindGroup(1, this.bind1!);
    pass.setBindGroup(2, this.bind2!);
    pass.setBindGroup(3, cloudOn ? this.bind3! : this.bind3Empty!);
    // finest first, so coarser ground pushed down under it fails the depth test before it's shaded
    if (win) {
      pass.setPipeline(this.pipes.patch);
      pass.draw(6 * ((win.nx - 1) * this.patchUp) * ((win.ny - 1) * this.patchUp));
    }
    if (near) {
      pass.setPipeline(this.pipes.near);
      pass.draw(6 * (near.nx - 1) * (near.ny - 1));
    }
    if (blocks && mainCounts) {
      pass.setPipeline(this.pipes.overviewBlocks);
      pass.setIndexBuffer(blocks.index, "uint16");
      drawBlocks(pass, mainCounts, 0);
    } else if (this.ov.on && this.index) {
      pass.setPipeline(this.pipes.overview);
      pass.setIndexBuffer(this.index, "uint32");
      pass.drawIndexed(this.indexCount);
    }
    if (this.farGeom.on && this.ov.on && this.farIndex) {
      pass.setPipeline(this.pipes.far);
      pass.setIndexBuffer(this.farIndex, "uint32");
      pass.drawIndexed(this.farCount);
    }
    pass.end();

    if (cloudOn) this.drawCloud(enc, target);
  }

  /** The cloud's fields and the box around what shows of it, for its own pass and the ground's shade. */
  private setCloudFields(t: number) {
    const cl = this.cloud!;
    const g = cl.geom!;
    const st = cl.latest!;
    const [i0, i1, j0, j1] = st.box!;
    const u = new ArrayBuffer(64);
    const f = new Float32Array(u);
    const n = new Uint32Array(u);
    f[0] = g.u0;
    f[1] = g.v0;
    f[2] = g.dx;
    // the billows' rise or fall, filled in below
    f[3] = 0;
    n[4] = g.nx;
    n[5] = g.ny;
    n[6] = this.tier.cloudSteps;
    n[7] = this.tier.cloudScale;
    // the box around the cells that show, two cells wider each way, and tall enough for the billows
    f[8] = g.u0 + (j0 - 2) * g.dx;
    f[9] = st.minBed - 15;
    f[10] = g.v0 + (i0 - 2) * g.dx;
    f[12] = g.u0 + (j1 + 3) * g.dx;
    f[13] = st.maxTop + 1.8 * st.maxH + 20;
    f[14] = g.v0 + (i1 + 3) * g.dx;
    // The billows ride at the flow's mean velocity, eased. They roll up over the top while the cloud's
    // churning holds its snow up, and sink at the grains' fall (cloud.wgsl's W_FALL) as it lets go. Where
    // they have got to is summed over the cloud's own time, so a change of speed moves them on smoothly;
    // it goes to the shader modulo the noise's repeat (4 billows), which the sampler wraps anyway.
    const k = 0.05;
    this.drift[0] += ((st.weight > 0 ? st.u : 0) - this.drift[0]) * k;
    this.drift[1] += ((st.weight > 0 ? st.v : 0) - this.drift[1]) * k;
    this.rise += (-0.6 + 2.1 * (st.held ?? 1) - this.rise) * k;
    const dt = this.billowT === null || t < this.billowT ? 0 : Math.min(t - this.billowT, 1);
    this.billowT = t;
    this.billow[0] += this.drift[0] * dt;
    this.billow[1] += this.rise * dt;
    this.billow[2] += this.drift[1] * dt;
    const wrap = (x: number) => x - Math.floor(x / (4 * BILLOW)) * 4 * BILLOW;
    f[11] = wrap(this.billow[0]);
    f[3] = wrap(this.billow[1]);
    f[15] = wrap(this.billow[2]);
    this.device.queue.writeBuffer(this.cloudU, 0, u);
    if (!this.bind3 || this.bind3Key !== `${cl.generation}`) {
      this.bind3Key = `${cl.generation}`;
      this.bind3 = this.device.createBindGroup({
        layout: this.cloudLayout3,
        entries: [
          { binding: 0, resource: { buffer: this.cloudU } },
          { binding: 1, resource: cl.field!.createView() },
          { binding: 2, resource: cl.bedTex!.createView() },
        ],
      });
    }
  }

  /** The powder cloud: marched into its own smaller target against the scene's depth, then laid over the scene. */
  private drawCloud(enc: GPUCommandEncoder, target: GPUTextureView) {
    const cl = this.cloud!;
    const key = `${this.depth!.width}x${this.depth!.height}`;
    if (!this.cloudBind || key !== this.cloudBindKey) {
      this.cloudBindKey = key;
      this.cloudBind = this.device.createBindGroup({
        layout: this.cloudLayout,
        entries: [
          { binding: 0, resource: cl.noise.createView({ dimension: "3d" }) },
          { binding: 1, resource: this.depth!.createView() },
          { binding: 2, resource: this.wrapSampler },
        ],
      });
    }
    const cp = enc.beginRenderPass({ colorAttachments: [{ view: this.cloudTarget!.createView(), clearValue: { r: 0, g: 0, b: 0, a: 0 }, loadOp: "clear", storeOp: "store" }] });
    cp.setPipeline(this.cloudPipe);
    cp.setBindGroup(0, this.bind0!);
    cp.setBindGroup(1, this.cloudBind);
    cp.setBindGroup(2, this.bind2!);
    cp.setBindGroup(3, this.bind3!);
    cp.draw(3);
    cp.end();
    const op = enc.beginRenderPass({ colorAttachments: [{ view: target, loadOp: "load", storeOp: "store" }] });
    op.setPipeline(this.compositePipe);
    op.setBindGroup(0, this.compositeBind!);
    op.draw(3);
    op.end();
  }
}

/** A grid twice as fine through the same points: each new point from its four nearest along a row,
 * then a column, by the Catmull-Rom cubic (smooth, and through every original point). */
function finer(w: WindowGeom): WindowGeom {
  const { nx, ny, b } = w;
  const mx = 2 * nx - 1;
  const my = 2 * ny - 1;
  const out = new Float32Array(mx * my);
  const cr = (p0: number, p1: number, p2: number, p3: number) => (9 * (p1 + p2) - p0 - p3) / 16;
  for (let r = 0; r < ny; r++) {
    const row = r * nx;
    const o = 2 * r * mx;
    for (let c = 0; c < nx; c++) {
      out[o + 2 * c] = b[row + c];
      if (c < nx - 1) out[o + 2 * c + 1] = cr(b[row + Math.max(0, c - 1)], b[row + c], b[row + c + 1], b[row + Math.min(nx - 1, c + 2)]);
    }
  }
  for (let r = 0; r < ny - 1; r++) {
    const a0 = 2 * Math.max(0, r - 1) * mx, a1 = 2 * r * mx, a2 = 2 * (r + 1) * mx, a3 = 2 * Math.min(ny - 1, r + 2) * mx;
    const o = (2 * r + 1) * mx;
    for (let j = 0; j < mx; j++) out[o + j] = cr(out[a0 + j], out[a1 + j], out[a2 + j], out[a3 + j]);
  }
  // point i of the old grid sits at u0 + (i + 0.5) dx; point 2i of the new one at u0' + (2i + 0.5) dx / 2
  return { nx: mx, ny: my, dx: w.dx / 2, u0: w.u0 + w.dx / 4, v0: w.v0 + w.dx / 4, b: out };
}

/** Lays the cloud's target (premultiplied color) over the scene, stretched back to full size. */
const COMPOSITE = /* wgsl */ `
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var smp: sampler;
struct O { @builtin(position) pos: vec4f, @location(0) uv: vec2f }
@vertex fn vs(@builtin(vertex_index) vi: u32) -> O {
  var xy = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
  var o: O;
  o.pos = vec4f(xy[vi], 0.0, 1.0);
  o.uv = xy[vi] * vec2f(0.5, -0.5) + vec2f(0.5);
  return o;
}
@fragment fn fs(in: O) -> @location(0) vec4f {
  // four filtered taps half a texel apart: smooths the march's per-pixel jitter
  let t = 0.5 / vec2f(textureDimensions(tex));
  return 0.25 * (textureSampleLevel(tex, smp, in.uv + vec2f(-t.x, -t.y), 0.0) + textureSampleLevel(tex, smp, in.uv + vec2f(t.x, -t.y), 0.0)
    + textureSampleLevel(tex, smp, in.uv + vec2f(-t.x, t.y), 0.0) + textureSampleLevel(tex, smp, in.uv + vec2f(t.x, t.y), 0.0));
}
`;

function boxBlur(z: Float32Array, nx: number, ny: number, r: number): Float32Array {
  // three box passes each way: close to a Gaussian, at a cost that doesn't grow with r
  let a = Float32Array.from(z);
  let b = new Float32Array(z.length);
  for (let pass = 0; pass < 3; pass++) {
    for (let y = 0; y < ny; y++) {
      let s = 0;
      for (let x = -r; x <= r; x++) s += a[y * nx + Math.min(nx - 1, Math.max(0, x))];
      for (let x = 0; x < nx; x++) {
        b[y * nx + x] = s / (2 * r + 1);
        s += a[y * nx + Math.min(nx - 1, x + r + 1)] - a[y * nx + Math.max(0, x - r)];
      }
    }
    [a, b] = [b, a];
    for (let x = 0; x < nx; x++) {
      let s = 0;
      for (let y = -r; y <= r; y++) s += a[Math.min(ny - 1, Math.max(0, y)) * nx + x];
      for (let y = 0; y < ny; y++) {
        b[y * nx + x] = s / (2 * r + 1);
        s += a[Math.min(ny - 1, y + r + 1) * nx + x] - a[Math.max(0, y - r) * nx + x];
      }
    }
    [a, b] = [b, a];
  }
  return a;
}

function dot(a: number[], b: number[]) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function cross(a: number[], b: number[]) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}
function normalize(a: number[]) {
  const l = Math.hypot(a[0], a[1], a[2]);
  return [a[0] / l, a[1] / l, a[2] / l];
}
function mul(p: number[], v: number[]): Float32Array {
  const out = new Float32Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += p[k * 4 + r] * v[c * 4 + k];
      out[c * 4 + r] = s;
    }
  }
  return out;
}
