// The same solver as ../webgl/solver.ts, on WebGPU compute shaders (kernels.ts). The algorithm
// and the floating-point arithmetic are identical; what differs is the plumbing:
//   - fields are storage buffers, every kernel is a compute dispatch,
//   - a whole time step is recorded into a single compute pass and submitted once,
//   - the multigrid smooths and the bodies grow in workgroup tiles, several rounds to a dispatch,
//   - all bind groups are built once per reset, so a step only records dispatches.

import {
  DEFAULTS, SMALL_SOLVE_CELLS, SMALL_BODY, gridLayout, multigridLevels, sorOmega, reductionChain,
  stableTimeStep, advanceBy, bodyForcing, initialVolumeFraction, lampPeakFlux, initialTemperature, referenceDensity, thermalProperties, coolZoneLoss, heatZoneFraction,
  type SimParams, type LevelSize,
} from '../physics';
import type { Field, FieldName, PhaseTiming, ProfileResult, RenderView, SimState, SimStats, Solver } from '../types';
import { KERNELS, RENDER_WGSL, STRUCTS, WORKGROUP, declareBindings } from './kernels';
import { BLOB_COLOURS, BlobTracker, totalWax, type BlobCounts } from '../blobs';
import { InclusionRemover } from '../inclusions';

interface Level extends LevelSize {
  /** the solution: after the way down a V-cycle, and after the way up (the coarsest level has phi only) */
  phi: GPUBuffer; phiUp: GPUBuffer; rhs: GPUBuffer; bx: GPUBuffer; by: GPUBuffer;
  uniform: GPUBuffer;
}
interface ReductionStage { w: number; h: number; buf: GPUBuffer; uniform: GPUBuffer | null }

/** A kernel together with the buffers it runs on. */
interface Bound { kernel: string; group: GPUBindGroup }

interface BindGroups {
  sweep: Record<'first' | 'second', Record<'x' | 'y', Bound>>;
  heatSweep: Record<'first' | 'second', Record<'x' | 'y', Bound>>;
  heatPhase: Record<'first' | 'second', Record<'x' | 'y', Bound>>;
  /** [0]: after heatAdvect (no D), [1]: after heatPhase */
  heatDiffuse: Bound[]; copyT: Bound;
  /** the bodies, into R[1]: bodiesInit into R[0], then bodiesStep; not tiled, bodiesInit into R[1],
   *  then SMALL_BODY rounds of bodiesStep between the two */
  bodiesInit: Bound; bodiesStep: Bound[];
  curvature: Bound; curvatureFill: Bound;
  beta: Bound; coarsenBeta: Bound[];
  momentum: Bound[][];
  divergence: Bound;
  correct: Bound[];
  /** down: [0] from φ = 0, [1] from the last cycle's φ; the coarsest level has the solves instead */
  levels: { down?: Bound[]; up?: Bound; redZero?: Bound; red?: Bound; black?: Bound; restrict?: Bound; prolong?: Bound; directSolve?: Bound }[];
  copyF: Bound;
  /** blobs: per colour its sweeps, copy back, curvature and tension (first colour / later ones) */
  colours: { sweep: Record<'first' | 'second', Record<'x' | 'y', Bound>>; copy: Bound; bodiesInit: Bound; curvature: Bound; curvatureFill: Bound; tension: Bound[] }[];
  /** ... and of the wax as a whole, where a film between blobs has opened */
  openTension: Bound;
  /** the stress in the films between blobs (KERNELS.filmStress) */
  filmStress: Bound;
  sumColours: Bound;
  momentumBlobs: Bound[][];
  stats: Bound; reduce: Bound[];
  heatStats: Bound; heatReduce: Bound[];
}

const STORAGE = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;
const UNIFORM = () => GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST;

/** Pack mixed values into a uniform block: plain numbers are stored as i32, f(x) as f32. */
const f = (x: number) => ({ float: x });
function packUniform(values: (number | { float: number })[]): ArrayBuffer {
  const buf = new ArrayBuffer(Math.max(16, Math.ceil(values.length / 4) * 16));
  const ints = new Int32Array(buf), floats = new Float32Array(buf);
  values.forEach((v, i) => { if (typeof v === 'number') ints[i] = v; else floats[i] = v.float; });
  return buf;
}

export class WebGPUSim implements Solver {
  readonly backend = 'webgpu';
  readonly dev: GPUDevice;
  private readonly adapter: GPUAdapter;
  private readonly pipelines: Record<string, GPUComputePipeline> = {};

  p: SimParams = { ...DEFAULTS };
  nx = 0; ny = 0; h = 0; Hs = 0;
  time = 0; steps = 0; dtLast = 0;
  V0 = 0;
  stats: SimStats = { vol1: 0, vol0: 0, ke: 0, umax: 0, over: 0, heat: 0, heatLoss: 0, Tmax: 0, Tmin: 0 };

  /** F[0]: current interface, F[1]: after the first sweep, F[2]: after the second (copied back to F[0]) */
  F: GPUBuffer[] = [];
  /** T[0]: current temperature, T[1]: after the first sweep, T[2]: after the second; conduction
   *  writes T[1], which is copied back to T[0] */
  T: GPUBuffer[] = [];
  /** with T, the rest of the heat state (D = T_wax - T_water, the wax fraction the sweeps see, -, -):
   *  [0] current, [1] after the first sweep, [2] after the second; conduction writes [0] */
  H: GPUBuffer[] = [];
  /** [0]: current velocity, [1]: before projection, [2]: after the first RK stage */
  U: GPUBuffer[] = [];
  V: GPUBuffer[] = [];
  P!: GPUBuffer;
  K!: GPUBuffer; Kraw!: GPUBuffer;
  /** the bodies, for the small-body curvature (half done, done) */
  R: GPUBuffer[] = [];
  /** blobs: the wax's colours C[k] ([0] current, [1], [2] after the sweeps), and their summed tension on the faces */
  C: GPUBuffer[][] = [];
  Ten!: GPUBuffer;
  blobs!: BlobTracker;
  /** removes pockets and specks too small for the grid (inclusions.ts), in the same rounds */
  private inclusions!: InclusionRemover;
  private coloursLive = false;
  /** blobs: the films between them (BlobTracker.film), as of simulated time filmTime: for the tension and for drawing */
  private film!: GPUBuffer;
  private filmTexture: GPUTexture | null = null;
  private filmTime = 0;
  levels: Level[] = [];
  reduction: ReductionStage[] = [];
  heatReduction: ReductionStage[] = [];

  private allBuffers: GPUBuffer[] = [];
  private gridUniform!: GPUBuffer;
  private paramsUniform!: GPUBuffer;
  private variants!: { redZero: GPUBuffer; red: GPUBuffer; black: GPUBuffer; stage: GPUBuffer[] };
  private bg!: BindGroups;
  private dispatchCount = 0;
  /** both momentum components in one dispatch (needs 10 storage buffers per shader stage) */
  private get fuseMomentum(): boolean { return 'momentum' in this.pipelines; }

  private umax = 0;
  private prevUmax = 0;
  private volume0: number | undefined;
  private generation = 0;
  private readBuffers: GPUBuffer[] = [];
  private statsBuffer!: GPUBuffer;
  private readBusy = [false, false];
  private nextRead = 0;

  private context: GPUCanvasContext | null = null;
  private format: GPUTextureFormat = 'bgra8unorm';
  private renderPipeline: GPURenderPipeline | null = null;
  private viewUniform: GPUBuffer | null = null;
  private renderBindGroup: GPUBindGroup | null = null;

  /**
   * Whether the smoothing and the growing of bodies run in workgroup tiles, several rounds to a
   * dispatch, or a round per dispatch over the whole grid. Both give the same fields. A graphics
   * card spends more on a dispatch than on the small grids' work, so tiles are faster there; a
   * software adapter (the GPU tests' SwiftShader) pays for every workgroup barrier instead.
   */
  private readonly tiled: boolean;

  /** Creates the device, and configures the canvas for drawing if one is given. tiled: see above (default: by the adapter). */
  static async create(opts: Partial<SimParams> = {}, canvas: HTMLCanvasElement | null = null, tiled?: boolean): Promise<WebGPUSim> {
    if (!navigator.gpu) throw new Error('WebGPU not available');
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('no WebGPU adapter');
    // fused kernels may bind up to 10 storage buffers; ask for that where the adapter has it
    const maxStorage = Math.min(adapter.limits.maxStorageBuffersPerShaderStage, 10);
    const device = await adapter.requestDevice({ requiredLimits: { maxStorageBuffersPerShaderStage: maxStorage } });
    const sim = new WebGPUSim(device, adapter, tiled ?? !(adapter.info?.isFallbackAdapter || adapter.info?.architecture === 'swiftshader'));
    if (canvas) {
      sim.context = canvas.getContext('webgpu');
      if (!sim.context) throw new Error('no WebGPU canvas context');
      sim.format = navigator.gpu.getPreferredCanvasFormat();
      sim.context.configure({ device, format: sim.format, alphaMode: 'opaque' });
    }
    sim.reset(opts);
    return sim;
  }

  private constructor(device: GPUDevice, adapter: GPUAdapter, tiled: boolean) {
    this.tiled = tiled;
    this.dev = device;
    this.adapter = adapter;
    const storageLimit = device.limits.maxStorageBuffersPerShaderStage;
    for (const name in KERNELS) {
      const storage = KERNELS[name].bindings.filter(([, kind]) => /^(read|write)/.test(kind)).length;
      if (storage > storageLimit) continue;   // see fuseMomentum
      const code = STRUCTS + declareBindings(KERNELS[name].bindings) + KERNELS[name].src;
      const module = device.createShaderModule({ code, label: name });
      module.getCompilationInfo().then(info => {
        for (const m of info.messages) if (m.type === 'error') console.error(name, m.lineNum, m.message);
      });
      this.pipelines[name] = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' }, label: name });
    }
  }

  private buffer(floats: number, usage = STORAGE()): GPUBuffer {
    const b = this.dev.createBuffer({ size: Math.max(16, Math.ceil(floats * 4 / 16) * 16), usage });
    this.allBuffers.push(b);
    return b;
  }
  private uniform(values: (number | { float: number })[]): GPUBuffer {
    const data = packUniform(values), b = this.buffer(data.byteLength / 4, UNIFORM());
    this.dev.queue.writeBuffer(b, 0, data);
    return b;
  }

  reset(opts: Partial<SimParams> = {}): void {
    this.p = { ...DEFAULTS, ...this.p, ...opts };
    const p = this.p;
    for (const b of this.allBuffers) b.destroy();
    this.allBuffers = [];
    Object.assign(this, gridLayout(p));
    const { nx, ny, h } = this, B = (n: number) => this.buffer(n);

    this.F = [B(nx * ny), B(nx * ny), B(nx * ny)];
    this.T = [B(nx * ny), B(nx * ny), B(nx * ny)];
    this.H = [B(4 * nx * ny), B(4 * nx * ny), B(4 * nx * ny)];
    this.U = [B((nx + 1) * ny), B((nx + 1) * ny), B((nx + 1) * ny)];
    this.V = [B(nx * (ny + 1)), B(nx * (ny + 1)), B(nx * (ny + 1))];
    this.K = B(nx * ny * 4); this.Kraw = B(nx * ny * 4);
    this.R = [B(nx * ny * 4), B(nx * ny * 4)];
    this.C = Array.from({ length: BLOB_COLOURS }, () => [B(nx * ny), B(nx * ny), B(nx * ny)]);
    this.Ten = B(2 * (nx + 1) * (ny + 1));
    this.blobs = new BlobTracker(nx, ny);
    this.inclusions = new InclusionRemover(nx, ny);
    this.film = B(2 * nx * ny);
    this.filmTexture?.destroy();
    this.filmTexture = this.dev.createTexture({ size: [nx, ny], format: 'rg32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
    this.uploadFilm();
    this.P = B(nx * ny);
    const sizes = multigridLevels(nx, ny, h, Math.min(p.coarseCells, SMALL_SOLVE_CELLS));
    this.levels = sizes.map((L, l) => {
      const C = sizes[l + 1] ?? L;
      return {
        ...L, phi: B(L.w * L.h), phiUp: B(L.w * L.h), rhs: B(L.w * L.h), bx: B((L.w + 1) * L.h), by: B(L.w * (L.h + 1)),
        uniform: this.uniform([L.w, L.h, C.w, C.h, f(L.hl), f(0), f(sorOmega(L.w, L.h)), f(0)]),
      };
    });
    const chain = reductionChain(nx, ny);
    this.reduction = chain.map((s, i) => ({
      ...s, buf: B(s.w * s.h * 4), uniform: i ? this.uniform([s.w, s.h, chain[i - 1].w, chain[i - 1].h]) : null,
    }));
    this.heatReduction = chain.map((s, i) => ({ ...s, buf: B(s.w * s.h * 4), uniform: this.reduction[i].uniform }));
    this.readBuffers = [0, 1].map(() => this.buffer(8, GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST));
    this.statsBuffer = this.buffer(8);
    this.readBusy = [false, false]; this.nextRead = 0;

    this.gridUniform = this.uniform([nx, ny, f(h), f(0), f(p.L / 2), f(this.Hs / 2), f(0), f(0)]);
    this.paramsUniform = this.buffer(60, UNIFORM());
    const variant = (color: number, zeroGuess: number, stage: number) => this.uniform([color, zeroGuess, stage, 0]);
    this.variants = {
      redZero: variant(0, 1, 0), red: variant(0, 0, 0), black: variant(1, 0, 0),
      stage: [variant(0, 0, 0), variant(0, 0, 1)],
    };

    const F0 = initialVolumeFraction(p, nx, ny, h, this.Hs);
    this.dev.queue.writeBuffer(this.F[0], 0, F0);
    this.setColours(null, F0);
    this.V0 = F0.reduce((a, b) => a + b, 0);
    const D0 = new Float32Array(nx * ny), H0 = new Float32Array(4 * nx * ny);
    this.dev.queue.writeBuffer(this.T[0], 0, initialTemperature(p, F0, nx, ny, h, D0));
    D0.forEach((d, i) => { H0[4 * i] = d; });
    this.dev.queue.writeBuffer(this.H[0], 0, H0);
    this.buildBindGroups();
    this.setupRendering();
    this.generation++;
    this.time = 0; this.steps = 0; this.dtLast = 0;
    this.umax = 0; this.prevUmax = 0; this.volume0 = undefined;
    this.stats = { vol1: this.V0, vol0: this.V0, ke: 0, umax: 0, over: 0, heat: 0, heatLoss: 0, Tmax: p.Tinit, Tmin: p.Tinit };
  }

  loadState(s: SimState): void {
    this.reset(s.params);
    const f = s.fields, q = this.dev.queue;
    q.writeBuffer(this.F[0], 0, f.F); q.writeBuffer(this.T[0], 0, f.T);
    if (f.D) { const H = new Float32Array(4 * f.D.length); f.D.forEach((d, i) => { H[4 * i] = d; }); q.writeBuffer(this.H[0], 0, H); }
    q.writeBuffer(this.U[0], 0, f.U); q.writeBuffer(this.V[0], 0, f.V); q.writeBuffer(this.P, 0, f.P);
    this.setColours(f.C ? Array.from({ length: BLOB_COLOURS }, (_, c) => f.C!.subarray(c * f.F.length, (c + 1) * f.F.length)) : null, f.F);
    this.V0 = f.F.reduce((a, b) => a + b, 0);
    this.time = s.time; this.steps = s.steps;
    if (f.W) { this.blobs.restoreFilm(f.W); this.uploadFilm(); }
    this.stats = { ...this.stats, vol1: this.V0, vol0: this.V0 };
    this.computeStatsAsync();
  }

  private uploadFilm(): void {
    const { nx, ny } = this, film = this.blobs.film;
    this.dev.queue.writeBuffer(this.film, 0, film);
    this.dev.queue.writeTexture({ texture: this.filmTexture! }, film, { bytesPerRow: 8 * nx }, [nx, ny]);
    this.filmTime = this.time;
  }

  private bind(kernel: string, resources: Record<string, GPUBuffer>): Bound {
    const entries = KERNELS[kernel].bindings.map(([name], i) => {
      if (!resources[name]) throw new Error(kernel + ': missing ' + name);
      return { binding: i, resource: { buffer: resources[name] } };
    });
    return { kernel, group: this.dev.createBindGroup({ layout: this.pipelines[kernel].getBindGroupLayout(0), entries }) };
  }

  /** Where a V-cycle leaves level l's solution. */
  private solution(l: number): GPUBuffer { return this.tiled && l < this.levels.length - 1 ? this.levels[l].phiUp : this.levels[l].phi; }

  /** Every dispatch of a step with its buffers, built once per reset. */
  private buildBindGroups(): void {
    const grid = this.gridUniform, params = this.paramsUniform, F = this.F, U = this.U, V = this.V;
    const L0 = this.levels[0], Fnew = F[2];
    // interface: the first sweep reads F[0] and writes F[1], the second reads F[1] and writes F[2]
    const sweep = (axis: 'x' | 'y', Fs: GPUBuffer, Fout: GPUBuffer): Bound =>
      this.bind('advect' + axis.toUpperCase(), { grid, params, Fs, Fstart: F[0], Vel: axis === 'x' ? U[0] : V[0], Fout });
    // stage 1 evaluates at U[0] and writes U[1]; stage 2 evaluates at U[2], with U[0] as the base
    const momentum = (k: number, Ueval: GPUBuffer, Veval: GPUBuffer): Bound[] => {
      const common = { grid, params, variant: this.variants.stage[k], U: Ueval, V: Veval, Fs: Fnew, K: this.K, P: this.P, Ts: this.T[1] };
      return this.fuseMomentum
        ? [this.bind('momentum', { ...common, Ubase: U[0], Uout: U[1], Vbase: V[0], Vout: V[1] })]
        : [this.bind('momentumU', { ...common, Ubase: U[0], Uout: U[1] }), this.bind('momentumV', { ...common, Vbase: V[0], Vout: V[1] })];
    };
    const T = this.T, heatSweep = (axis: 'x' | 'y', Ts: GPUBuffer, Tout: GPUBuffer): Bound =>
      this.bind('heatAdvect' + axis.toUpperCase(), { grid, params, Ts, Tstart: T[0], Vel: axis === 'x' ? U[0] : V[0], Tout });
    const Hh = this.H, phaseSweep = (axis: 'x' | 'y', k: number): Bound => this.bind('heatPhase' + axis.toUpperCase(), {
      grid, params, variant: this.variants.stage[k], Ts: T[k], Hs: Hh[k], Tstart: T[0], Hstart: Hh[0], F0: F[0],
      Vel: axis === 'x' ? U[0] : V[0], Tout: T[k + 1], Hout: Hh[k + 1] });
    const R = this.reduction, H = this.heatReduction;
    const bodiesInit = (Fs: GPUBuffer): Bound => this.tiled ? this.bind('bodiesInit', { grid, params, Fs, Rout: this.R[0] })
      : this.bind('bodiesInitGrid', { grid, params, Fs, Rout: this.R[1] });
    this.bg = {
      sweep: {
        first: { x: sweep('x', F[0], F[1]), y: sweep('y', F[0], F[1]) },
        second: { x: sweep('x', F[1], F[2]), y: sweep('y', F[1], F[2]) },
      },
      heatSweep: {
        first: { x: heatSweep('x', T[0], T[1]), y: heatSweep('y', T[0], T[1]) },
        second: { x: heatSweep('x', T[1], T[2]), y: heatSweep('y', T[1], T[2]) },
      },
      heatPhase: {
        first: { x: phaseSweep('x', 0), y: phaseSweep('y', 0) },
        second: { x: phaseSweep('x', 1), y: phaseSweep('y', 1) },
      },
      heatDiffuse: [0, 1].map(k => this.bind('heatDiffuse', { grid, params, variant: this.variants.stage[k], Ts: T[2], Fs: Fnew, Hs: Hh[2], Tout: T[1], Hout: Hh[0] })),
      copyT: this.bind('copy', { grid, Src: T[1], Dst: T[0] }),
      heatStats: this.bind('heatStats', { grid, params, Ts: T[0], Fs: F[0], Out: H[0].buf }),
      heatReduce: H.slice(1).map((S, i) => this.bind('reduce', { red: S.uniform!, In: H[i].buf, Out: S.buf })),
      bodiesInit: bodiesInit(Fnew),
      bodiesStep: this.tiled ? [this.bind('bodiesStep', { grid, Rin: this.R[0], Rout: this.R[1] })]
        : Array.from({ length: SMALL_BODY }, (_, s) => this.bind('bodiesStepGrid', { grid, Rin: this.R[1 - s % 2], Rout: this.R[s % 2] })),
      curvature: this.bind('curvature', { grid, params, Fs: Fnew, Ft: Fnew, Rs: this.R[1], Kout: this.Kraw }),
      curvatureFill: this.bind('curvatureFill', { grid, Kin: this.Kraw, Fs: Fnew, Kout: this.K }),
      beta: this.bind('beta', { grid, params, Fs: Fnew, Ts: this.T[1], BetaX: L0.bx, BetaY: L0.by }),
      coarsenBeta: this.levels.slice(1).map((L, i) =>
        this.bind('coarsenBeta', { lvl: L.uniform, FineX: this.levels[i].bx, FineY: this.levels[i].by, BetaX: L.bx, BetaY: L.by })),
      momentum: [momentum(0, U[0], V[0]), momentum(1, U[2], V[2])],
      divergence: this.bind('divergence', { grid, U: U[1], V: V[1], Rhs: L0.rhs }),
      // stage 1 projects into U[2], stage 2 into U[0]
      correct: [[U[2], V[2]], [U[0], V[0]]].map(([Uout, Vout], k) => this.bind('correct', {
        grid, params, variant: this.variants.stage[k], U: U[1], V: V[1], Phi: this.solution(0), Bx: L0.bx, By: L0.by, Uout, Vout, P: this.P })),
      levels: this.levels.map((L, l) => {
        const C = this.levels[l + 1], lvl = L.uniform, system = { lvl, Rhs: L.rhs, Bx: L.bx, By: L.by };
        if (C && this.tiled) return {
          down: [this.variants.redZero, this.variants.red].map(variant =>
            this.bind('smoothDown', { ...system, variant, Phi: L.phiUp, PhiOut: L.phi, RhsCoarse: C.rhs })),
          up: this.bind('smoothUp', { ...system, Phi: L.phi, Coarse: this.solution(l + 1), PhiOut: L.phiUp }),
        };
        if (!C && L.w * L.h <= SMALL_SOLVE_CELLS) return { directSolve: this.bind('smallSolve', { ...system, Phi: L.phi }) };
        const smooth = (variant: GPUBuffer) => this.bind('smooth', { ...system, variant, Phi: L.phi });
        return {
          redZero: smooth(this.variants.redZero), red: smooth(this.variants.red), black: smooth(this.variants.black),
          restrict: C && this.bind('restrictResidual', { ...system, Phi: L.phi, RhsCoarse: C.rhs }),
          prolong: C && this.bind('prolong', { lvl, Phi: L.phi, Coarse: C.phi }),
        };
      }),
      copyF: this.bind('copy', { grid, Src: F[2], Dst: F[0] }),
      colours: this.C.map(Ck => {
        const cs = (axis: 'x' | 'y', Fs: GPUBuffer, Fout: GPUBuffer): Bound =>
          this.bind('advect' + axis.toUpperCase(), { grid, params, Fs, Fstart: Ck[0], Vel: axis === 'x' ? U[0] : V[0], Fout });
        return {
          sweep: { first: { x: cs('x', Ck[0], Ck[1]), y: cs('y', Ck[0], Ck[1]) }, second: { x: cs('x', Ck[1], Ck[2]), y: cs('y', Ck[1], Ck[2]) } },
          copy: this.bind('copy', { grid, Src: Ck[2], Dst: Ck[0] }),
          bodiesInit: bodiesInit(Ck[2]),
          curvature: this.bind('curvature', { grid, params, Fs: Ck[2], Ft: F[2], Rs: this.R[1], Kout: this.Kraw }),
          curvatureFill: this.bind('curvatureFill', { grid, Kin: this.Kraw, Fs: Ck[2], Kout: this.K }),
          tension: [this.variants.redZero, this.variants.red].map(variant =>
            this.bind('tension', { grid, params, variant, Cs: Ck[2], Ks: this.K, Ts: this.T[1], Film: this.film, Ten: this.Ten })),
        };
      }),
      openTension: this.bind('tension', { grid, params, variant: this.variants.black, Cs: Fnew, Ks: this.K, Ts: this.T[1], Film: this.film, Ten: this.Ten }),
      filmStress: this.bind('filmStress', { grid, params, U: U[0], V: V[0], Fs: Fnew, Ts: this.T[1], Film: this.film, Ten: this.Ten }),
      sumColours: this.bind('sumColours', { grid, C0: this.C[0][2], C1: this.C[1][2], C2: this.C[2][2], C3: this.C[3][2], Fout: F[2] }),
      momentumBlobs: [0, 1].map(k => {
        const [Ueval, Veval] = k ? [U[2], V[2]] : [U[0], V[0]];
        const common = { grid, params, variant: this.variants.stage[k], U: Ueval, V: Veval, Fs: Fnew, Ten: this.Ten, P: this.P, Ts: this.T[1] };
        return this.fuseMomentum
          ? [this.bind('momentumBlobs', { ...common, Ubase: U[0], Uout: U[1], Vbase: V[0], Vout: V[1] })]
          : [this.bind('momentumUBlobs', { ...common, Ubase: U[0], Uout: U[1] }), this.bind('momentumVBlobs', { ...common, Vbase: V[0], Vout: V[1] })];
      }),
      stats: this.bind('stats', { grid, params, Fs: F[0], U: U[0], V: V[0], Out: R[0].buf }),
      reduce: R.slice(1).map((S, i) => this.bind('reduce', { red: S.uniform!, In: R[i].buf, Out: S.buf })),
    };
  }

  /** Record one dispatch covering w × h threads. */
  private dispatch(pass: GPUComputePassEncoder, { kernel, group }: Bound, w: number, h: number): void {
    pass.setPipeline(this.pipelines[kernel]);
    pass.setBindGroup(0, group);
    const tile = KERNELS[kernel].tile ?? WORKGROUP;
    pass.dispatchWorkgroups(Math.ceil(w / tile), Math.ceil(h / tile));
    this.dispatchCount++;
  }

  maxStableDt(): number { return stableTimeStep(this.p, this.h, this.umax); }

  /** Blobs are on: the wax is carried as separate colours. */
  get blobsOn(): boolean { return this.p.filmDrainage > 0 && !this.p.freezeF; }

  /** Set the colours, all three buffers of each (null: all the wax F in colour 0). */
  private setColours(C: Float32Array[] | null, F: Float32Array): void {
    const n = this.nx * this.ny;
    for (let c = 0; c < BLOB_COLOURS; c++) {
      const d = C ? C[c] : c === 0 ? F : new Float32Array(n), data = new Float32Array(d.subarray(0, n));
      for (const b of this.C[c]) this.dev.queue.writeBuffer(b, 0, data);
      this.blobs.active[c] = data.some(v => v > 0);
    }
    this.coloursLive = true;
  }

  async readColours(): Promise<Float32Array[]> {
    const n = this.nx * this.ny;
    return Promise.all(this.C.map(async b => (await this.readBuffer(b[0])).slice(0, n)));
  }

  /**
   * The blob bookkeeping (blobs.ts) on the current colours, after removing pockets and specks too
   * small for the grid (inclusions.ts, also with blobs off); sends changed fields back. Do not
   * step meanwhile.
   */
  async labelBlobs(elapsed: number): Promise<BlobCounts> {
    const blobs = this.blobsOn && this.coloursLive, min = this.p.freezeF ? 0 : this.p.minBubble;
    if (!blobs && !(min > 0)) return this.blobs.counts;
    const generation = this.generation, n = this.nx * this.ny;
    const live = this.blobs.filmLive, read = blobs && this.blobs.active.filter(a => a).length > 1, flow = (b: GPUBuffer) => read ? this.readBuffer(b) : null;
    const [C, T, U, V, P] = await Promise.all([
      blobs ? this.readColours() : this.readBuffer(this.F[0]).then(F => [F.slice(0, n)]),
      this.readBuffer(this.T[0]).then(T => T.slice(0, n)),
      flow(this.U[0]), flow(this.V[0]), flow(this.P),
    ]);
    if (generation !== this.generation) return this.blobs.counts;
    const removed = this.inclusions.update(C, T, min);
    const sorted = blobs && this.blobs.update(C, T, this.p, elapsed, this.umax * this.p.blobEvery / this.h,
      U && V && P ? { U, V, P, h: this.h } : undefined);
    if (blobs && (live || this.blobs.filmLive)) this.uploadFilm();
    if (removed || sorted) {
      const F = blobs ? totalWax(C, n) : new Float32Array(C[0]);
      if (blobs) this.setColours(C, F);
      this.dev.queue.writeBuffer(this.F[0], 0, F);
      if (removed) this.dev.queue.writeBuffer(this.T[0], 0, new Float32Array(T));
    }
    return Object.assign(this.blobs.counts, this.inclusions.counts);
  }
  advance(T: number, maxSteps = 64): number { return advanceBy(this, T, maxSteps); }

  /** Material constants and the body force at both RK stages; layout of struct Params. */
  private writeParams(dt: number): void {
    const p = this.p, a = new Float32Array(60), rho0 = referenceDensity(p), th = thermalProperties(p);
    a.set([dt, p.rho1, p.rho2, p.mu1, p.mu2, p.sigma, rho0, p.noAdvection ? 0 : 1]);
    const stages = [[0, 1, dt], [0.5, 0.5, 0.5 * dt]];
    stages.forEach(([wOld, wNew, dtProj], k) => {
      const fo = bodyForcing(p, this.Hs);
      a.set([wOld, wNew, dtProj, fo.thd, fo.G[0], fo.G[1], fo.thdd, 0], 8 + 8 * k);
    });
    const cz = coolZoneLoss(p, this.ny, this.h);
    a.set([p.wetting, cz.y0, cz.hv, heatZoneFraction(p) * this.Hs], 24);
    a.set([p.Troom, lampPeakFlux(p, this.nx, this.ny, this.h), p.lampWidth * p.L, p.baseCover * this.Hs], 28);
    a.set([p.hWall, p.hCap, p.hFan, 0], 32);
    a.set([th.k1, th.k2, th.rc1, th.rc2], 36);
    a.set([p.beta1, p.beta2, p.Tref, p.meltShrink ?? 0], 40);
    a.set([p.rho1 - rho0, p.rho2 - rho0, p.filmSuction ?? 1, 0], 44);
    a.set([p.Tsolid, p.Tliquid, th.latV, p.mushC], 48);
    a.set([p.mushEps, p.Tmu, p.muSlope1, p.muSlope2], 52);
    a.set([p.sigmaSlope, p.wallFilm ?? 0, p.bottomWetting ?? 0, this.time - this.filmTime], 56);
    this.dev.queue.writeBuffer(this.paramsUniform, 0, a);
  }

  // ---------- one time step ----------

  private encodeInterface(pass: GPUComputePassEncoder, yFirst: boolean): void {
    const { nx, ny } = this;
    const [a, b] = yFirst ? ['y', 'x'] as const : ['x', 'y'] as const;
    if (!this.blobsOn) {
      const s = this.bg.sweep;
      this.dispatch(pass, s.first[a], nx, ny);
      this.dispatch(pass, s.second[b], nx, ny);
      return;
    }
    // blobs: each colour in use in two sweeps into C[k][2], and their sum into F[2]
    this.bg.colours.forEach((c, k) => {
      if (!this.blobs.active[k]) return;
      this.dispatch(pass, c.sweep.first[a], nx, ny);
      this.dispatch(pass, c.sweep.second[b], nx, ny);
    });
    this.dispatch(pass, this.bg.sumColours, nx, ny);
  }

  /** The bodies of one wax field into R[1], for the small-body curvature. */
  private encodeBodies(pass: GPUComputePassEncoder, init: Bound): void {
    this.dispatch(pass, init, this.nx, this.ny);
    for (const b of this.bg.bodiesStep) this.dispatch(pass, b, this.nx, this.ny);
  }

  /** blobs: curvature of each colour in use and the sum of their tensions on the faces, into Ten */
  private encodeColourTension(pass: GPUComputePassEncoder): void {
    const { nx, ny } = this;
    let first = true;
    this.bg.colours.forEach((c, k) => {
      if (!this.blobs.active[k]) return;
      this.encodeBodies(pass, c.bodiesInit);
      this.dispatch(pass, c.curvature, nx, ny); this.dispatch(pass, c.curvatureFill, nx, ny);
      this.dispatch(pass, c.tension[first ? 0 : 1], nx + 1, ny + 1);
      first = false;
    });
    if (this.blobs.openings.length) {
      const bg = this.bg;
      this.encodeBodies(pass, bg.bodiesInit);
      this.dispatch(pass, bg.curvature, nx, ny); this.dispatch(pass, bg.curvatureFill, nx, ny);
      this.dispatch(pass, bg.openTension, nx + 1, ny + 1);
    }
    if (this.blobs.filmLive && !first && (this.p.filmSuction ?? 1) > 0) this.dispatch(pass, this.bg.filmStress, nx + 1, ny + 1);
  }

  /** The curvature of the wax, or with blobs the tension of its colours. */
  private encodeTension(pass: GPUComputePassEncoder): void {
    const { nx, ny, bg } = this;
    if (this.blobsOn) { this.encodeColourTension(pass); return; }
    this.encodeBodies(pass, bg.bodiesInit);
    this.dispatch(pass, bg.curvature, nx, ny); this.dispatch(pass, bg.curvatureFill, nx, ny);
  }

  /**
   * The heat carried in two sweeps (each liquid's with that liquid, unless the wax is frozen), then
   * conducted into T[1] (copied to T[0] at the end of the step) and H[0].
   */
  private encodeHeat(pass: GPUComputePassEncoder, yFirst: boolean): void {
    const { nx, ny } = this, phases = !this.p.freezeF;
    const s = phases ? this.bg.heatPhase : this.bg.heatSweep;
    const [a, b] = yFirst ? ['y', 'x'] as const : ['x', 'y'] as const;
    this.dispatch(pass, s.first[a], nx, ny);
    this.dispatch(pass, s.second[b], nx, ny);
    this.dispatch(pass, this.bg.heatDiffuse[phases ? 1 : 0], nx, ny);
  }

  private encodeCoefficients(pass: GPUComputePassEncoder): void {
    const { nx, ny } = this, bg = this.bg;
    this.dispatch(pass, bg.beta, nx + 1, ny + 1);
    bg.coarsenBeta.forEach((b, i) => { const L = this.levels[i + 1]; this.dispatch(pass, b, L.w + 1, L.h + 1); });
  }

  /** One complete time step, in the same order as WebGLSim.step(). */
  private encodeStep(pass: GPUComputePassEncoder): void {
    const { nx, ny } = this, bg = this.bg, p = this.p;
    this.encodeInterface(pass, this.steps % 2 === 1);
    this.encodeHeat(pass, this.steps % 2 === 1);
    const blobs = this.blobsOn;
    this.encodeTension(pass);
    this.encodeCoefficients(pass);
    for (let k = 0; k < 2; k++) {
      for (const m of (blobs ? bg.momentumBlobs : bg.momentum)[k]) this.dispatch(pass, m, nx + 1, ny + 1);
      this.dispatch(pass, bg.divergence, nx, ny);
      const cycles = k === 0 ? p.mgCyclesStage1 : p.mgCyclesStage2;
      for (let c = 0; c < cycles; c++) this.encodeVcycle(pass, 0, c === 0);
      this.dispatch(pass, bg.correct[k], nx + 1, ny + 1);
    }
    this.dispatch(pass, bg.copyF, nx, ny);
    this.dispatch(pass, bg.copyT, nx, ny);
    if (blobs) bg.colours.forEach((c, k) => { if (this.blobs.active[k]) this.dispatch(pass, c.copy, nx, ny); });
  }

  /** n red-black sweeps over the whole of level l. */
  private encodeSmooth(pass: GPUComputePassEncoder, l: number, n: number, zeroGuess: boolean): void {
    const L = this.levels[l], b = this.bg.levels[l];
    for (let s = 0; s < n; s++) {
      this.dispatch(pass, zeroGuess && s === 0 ? b.redZero! : b.red!, L.w, L.h);
      this.dispatch(pass, b.black!, L.w, L.h);
    }
  }

  private encodeVcycle(pass: GPUComputePassEncoder, l: number, zeroGuess: boolean): void {
    const L = this.levels[l], b = this.bg.levels[l], C = this.levels[l + 1];
    if (b.directSolve) this.dispatch(pass, b.directSolve, 1, 1);   // one workgroup
    else if (!C) this.encodeSmooth(pass, l, this.p.coarseSweeps, zeroGuess);
    else if (b.down) {
      this.dispatch(pass, b.down[zeroGuess ? 0 : 1], L.w, L.h);
      this.encodeVcycle(pass, l + 1, true);
      this.dispatch(pass, b.up!, L.w, L.h);
    } else {
      this.encodeSmooth(pass, l, DEFAULTS.preSmooth, zeroGuess);
      this.dispatch(pass, b.restrict!, C.w, C.h);
      this.encodeVcycle(pass, l + 1, true);
      this.dispatch(pass, b.prolong!, L.w, L.h);
      this.encodeSmooth(pass, l, DEFAULTS.postSmooth, false);
    }
  }

  step(dt: number): void {
    this.writeParams(dt);
    const enc = this.dev.createCommandEncoder();
    if (!this.blobsOn) this.coloursLive = false;
    else if (!this.coloursLive) {
      // blobs switched on: all the wax into colour 0
      for (const b of this.C[0]) enc.copyBufferToBuffer(this.F[0], 0, b, 0, b.size);
      for (const Ck of this.C.slice(1)) for (const b of Ck) enc.clearBuffer(b);
      this.blobs.active = [true, false, false, false];
      this.coloursLive = true;
    }
    if (this.blobsOn && !this.blobs.active.some(a => a)) enc.clearBuffer(this.Ten);
    const pass = enc.beginComputePass();
    this.dispatchCount = 0;
    this.encodeStep(pass);
    pass.end();
    this.dev.queue.submit([enc.finish()]);
    this.time += dt; this.steps++; this.dtLast = dt;
  }

  // ---------- statistics ----------

  /** Records both reductions and copies their results (8 floats) into dst. */
  private encodeStats(enc: GPUCommandEncoder, dst: GPUBuffer): void {
    const pass = enc.beginComputePass(), R = this.reduction, H = this.heatReduction;
    this.dispatch(pass, this.bg.stats, this.nx, this.ny);
    this.bg.reduce.forEach((b, i) => this.dispatch(pass, b, R[i + 1].w, R[i + 1].h));
    this.dispatch(pass, this.bg.heatStats, this.nx, this.ny);
    this.bg.heatReduce.forEach((b, i) => this.dispatch(pass, b, H[i + 1].w, H[i + 1].h));
    pass.end();
    enc.copyBufferToBuffer(R[R.length - 1].buf, 0, dst, 0, 16);
    enc.copyBufferToBuffer(H[H.length - 1].buf, 0, dst, 16, 16);
  }

  /** r = [wax volume, kinetic energy, max speed, worst out-of-range F, stored heat, heat loss, max T, -min T] */
  private acceptStats(r: Float32Array): void {
    if (this.volume0 === undefined) this.volume0 = r[0];
    this.umax = 1.15 * Math.max(r[2], this.prevUmax);
    this.prevUmax = r[2];
    this.stats = { vol1: r[0], vol0: this.volume0, ke: r[1], umax: r[2], over: r[3], heat: r[4], heatLoss: r[5], Tmax: r[6], Tmin: -r[7] };
  }

  /** Non-blocking: starts a reduction and readback; the result lands in this.stats a frame or two later. */
  computeStatsAsync(): SimStats {
    const i = this.nextRead;
    if (this.readBusy[i]) return this.stats;
    this.writeParams(this.dtLast);
    const enc = this.dev.createCommandEncoder();
    this.encodeStats(enc, this.readBuffers[i]);
    this.dev.queue.submit([enc.finish()]);
    this.readBusy[i] = true; this.nextRead ^= 1;
    const buf = this.readBuffers[i], generation = this.generation;
    buf.mapAsync(GPUMapMode.READ).then(() => {
      const r = new Float32Array(buf.getMappedRange().slice(0));
      buf.unmap(); this.readBusy[i] = false;
      if (generation === this.generation) this.acceptStats(r);
    }, () => { this.readBusy[i] = false; });
    return this.stats;
  }

  private async readBuffer(src: GPUBuffer): Promise<Float32Array> {
    const rb = this.dev.createBuffer({ size: src.size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    const enc = this.dev.createCommandEncoder();
    enc.copyBufferToBuffer(src, 0, rb, 0, src.size);
    this.dev.queue.submit([enc.finish()]);
    await rb.mapAsync(GPUMapMode.READ);
    const data = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap(); rb.destroy();
    return data;
  }

  async computeStats(): Promise<SimStats> {
    this.writeParams(this.dtLast);
    const enc = this.dev.createCommandEncoder();
    this.encodeStats(enc, this.statsBuffer);
    this.dev.queue.submit([enc.finish()]);
    this.acceptStats(await this.readBuffer(this.statsBuffer));
    return this.stats;
  }

  /** Buffers are padded to 16 bytes, so data may be slightly longer than w·h. */
  async readField(name: FieldName): Promise<Field> {
    const data = await this.readBuffer({ F: this.F[0], U: this.U[0], V: this.V[0], P: this.P, K: this.K, T: this.T[0] }[name]);
    const w = name === 'U' ? this.nx + 1 : this.nx, h = name === 'V' ? this.ny + 1 : this.ny;
    if (name !== 'T') return { data, w, h, rgba: name === 'K' ? data : null };
    // T with the rest of the heat state, laid out as the WebGL texture: (T, D, -, -)
    const H = await this.readBuffer(this.H[0]), n = w * h, rgba = new Float32Array(4 * n);
    for (let q = 0; q < n; q++) { rgba[4 * q] = data[q]; rgba[4 * q + 1] = H[4 * q]; }
    return { data, w, h, rgba };
  }

  // ---------- profiling ----------

  /**
   * Runs each phase n times inside one pass and waits for the GPU. The full-step timing at the
   * end runs real steps, so the simulation advances by 2n steps.
   */
  async profile(n = 20): Promise<ProfileResult> {
    const dev = this.dev, bg = this.bg, { nx, ny } = this;
    const dt = Math.min(this.maxStableDt(), 0.002);
    this.writeParams(dt);
    const time = async (record: (pass: GPUComputePassEncoder) => void): Promise<PhaseTiming> => {
      const go = () => {
        const enc = dev.createCommandEncoder(), pass = enc.beginComputePass();
        this.dispatchCount = 0;
        for (let r = 0; r < n; r++) record(pass);
        pass.end();
        dev.queue.submit([enc.finish()]);
      };
      go(); await dev.queue.onSubmittedWorkDone();   // warm-up
      const t0 = performance.now();
      go(); await dev.queue.onSubmittedWorkDone();
      // less the fixed cost of submitting and waiting, which would otherwise dominate small phases
      return { ms: Math.max(0, performance.now() - t0 - overhead) / n, passes: this.dispatchCount / n };
    };
    let overhead = Infinity;   // an empty submission, best of three
    for (let r = 0; r < 3; r++) {
      const enc = dev.createCommandEncoder(); enc.beginComputePass().end();
      const t0 = performance.now(); dev.queue.submit([enc.finish()]); await dev.queue.onSubmittedWorkDone();
      overhead = Math.min(overhead, performance.now() - t0);
    }
    const vof = await time(ps => this.encodeInterface(ps, false));
    const curvature = await time(ps => this.encodeTension(ps));
    const coefficients = await time(ps => this.encodeCoefficients(ps));
    const momentum = await time(ps => { for (const m of (this.blobsOn ? bg.momentumBlobs : bg.momentum)[0]) this.dispatch(ps, m, nx + 1, ny + 1); });
    const vcycle = await time(ps => { this.dispatch(ps, bg.divergence, nx, ny); this.encodeVcycle(ps, 0, true); });
    const correction = await time(ps => this.dispatch(ps, bg.correct[0], nx + 1, ny + 1));
    const smoothPerLevel = [];
    for (let l = 0; l < this.levels.length - 1; l++) {
      const L = this.levels[l];
      smoothPerLevel.push({ level: L.w + 'x' + L.h, msPerSweep: (await time(ps => {
        const b = bg.levels[l];   // tiled: both legs of the V-cycle, four sweeps
        if (b.down) { this.dispatch(ps, b.down[0], L.w, L.h); this.dispatch(ps, b.up!, L.w, L.h); } else this.encodeSmooth(ps, l, 4, false);
      })).ms / 4 });
    }
    const emptyPassUs = 1000 * (await time(ps => this.dispatch(ps, bg.reduce[bg.reduce.length - 1], 1, 1))).ms;
    const fullGridPassUs = 1000 * (await time(ps => this.dispatch(ps, bg.copyF, nx, ny))).ms;
    const step = await time(ps => this.encodeStep(ps));
    this.time += 2 * n * dt; this.steps += 2 * n;   // warm-up and timed run were real steps
    const info = this.adapter.info;
    return {
      vof, curvature, coefficients, momentum, vcycle, correction, smoothPerLevel, emptyPassUs, fullGridPassUs,
      perStepEstimateMs: step.ms, passesPerStep: step.passes,
      grid: nx + 'x' + ny, dt: this.maxStableDt(),
      renderer: 'WebGPU ' + [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' '),
    };
  }

  // ---------- drawing ----------

  private setupRendering(): void {
    if (!this.context) return;
    if (!this.renderPipeline) {
      const module = this.dev.createShaderModule({ code: RENDER_WGSL });
      this.renderPipeline = this.dev.createRenderPipeline({
        layout: 'auto',
        vertex: { module, entryPoint: 'vs' },
        fragment: { module, entryPoint: 'fs', targets: [{ format: this.format }] },
        primitive: { topology: 'triangle-list' },
      });
    }
    this.viewUniform = this.buffer(24, UNIFORM());
    this.renderBindGroup = this.dev.createBindGroup({
      layout: this.renderPipeline.getBindGroupLayout(0),
      entries: [this.viewUniform, this.F[0], this.U[0], this.V[0], this.T[0], ...this.C.map(c => c[0])].map((buffer, i): GPUBindGroupEntry => ({ binding: i, resource: { buffer } }))
        .concat({ binding: 9, resource: this.filmTexture!.createView() }),
    });
  }

  /** Layout of struct View in RENDER_WGSL. */
  render(o: RenderView): void {
    if (!this.context || !this.renderPipeline) return;
    const p = this.p;
    this.dev.queue.writeBuffer(this.viewUniform!, 0, packUniform([
      f(o.res[0]), f(o.res[1]), f(o.view[0]), f(o.view[1]), f(o.view[2]), f(0), f(0), f(o.wall),
      f(p.L), f(this.Hs), f(p.L / 2), f(this.Hs / 2), this.nx, this.ny, o.mode, this.blobsOn && this.coloursLive ? 1 : 0,
      f(o.tRange[0]), f(o.tRange[1]), f(heatZoneFraction(p) * this.Hs), f((1 - p.coolZone) * this.Hs),
      f(this.time - this.filmTime), f(0), f(0), f(0)]));
    const enc = this.dev.createCommandEncoder();
    const rp = enc.beginRenderPass({
      colorAttachments: [{
        view: this.context.getCurrentTexture().createView(),
        loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 },
      }],
    });
    rp.setPipeline(this.renderPipeline);
    rp.setBindGroup(0, this.renderBindGroup);
    rp.draw(3);
    rp.end();
    this.dev.queue.submit([enc.finish()]);
  }
}
