// Two-liquid solver on WebGL2: every field is a float texture and every kernel is a full-screen
// fragment shader that writes one texture (shaders.ts). One time step:
//
//   1. Move the interface: geometric VOF with PLIC reconstruction (mixed Youngs-centred normals)
//      and the Weymouth–Yue conservative direction-split advection. The x/y order alternates.
//   2. Curvature of the new interface from height functions, for surface tension (balanced-force CSF).
//   2b. Temperature: carried by the same velocities in the same two sweeps (in cells holding both
//      liquids, each liquid's heat with that liquid's own volume flux), then conducted (explicitly)
//      with the bulb's heat flux in at the bottom and losses through walls and cap.
//   2c. Blobs (blobs.ts): each colour's own tension, and the extra stress of the films between them.
//   3. Momentum: SSP-RK2 (Heun). Each stage adds advection (3rd-order upwind), viscous stress,
//      surface tension and body forces, then projects onto divergence-free velocities by solving
//      the variable-density pressure equation with geometric multigrid. Both stages use the new
//      interface, which keeps the capillary coupling stable.
//
// Fields (MAC grid, see physics.ts): F (wax fraction), U, V (face velocities), P (pressure),
// K (curvature: x = κ, y = weight, z = 1 if from height functions), T (temperature: r = T, g = D,
// the wax's minus the water's in cells holding both, b = the wax fraction the heat sweeps see).
// The WebGPU solver (../webgpu/solver.ts) does exactly the same arithmetic.

import {
  DEFAULTS, DIRECT_SOLVE_CELLS, SMALL_BODY, gridLayout, multigridLevels, sorOmega, reductionChain,
  stableTimeStep, advanceBy, bodyForcing, initialVolumeFraction, lampPeakFlux, initialTemperature, referenceDensity, thermalProperties, coolZoneLoss, heatZoneFraction,
  type SimParams, type LevelSize,
} from '../physics';
import type { Field, FieldName, ProfileResult, RenderView, SimState, SimStats, Solver } from '../types';
import { GLKernels, type Texture } from './kernels';
import { BLOB_COLOURS, BlobTracker, totalWax, type BlobCounts } from '../blobs';
import { InclusionRemover } from '../inclusions';

interface Level extends LevelSize {
  phi: [Texture, Texture];   // pressure correction, ping-pong
  rhs: Texture;
  bx: Texture; by: Texture;  // 1/ρ on the faces
}

interface MomentumStage {
  U: Texture; V: Texture;           // velocity the right-hand side is evaluated at
  Ubase: Texture; Vbase: Texture;   // u^n, for the averaging in stage 2
  F: Texture;
  wOld: number; wNew: number; dt: number; t: number;
  Uout: Texture; Vout: Texture;
}

export class WebGLSim implements Solver {
  readonly backend = 'webgl2';
  readonly k: GLKernels;
  p: SimParams = { ...DEFAULTS };
  nx = 0; ny = 0; h = 0; Hs = 0;
  time = 0; steps = 0; dtLast = 0;
  /** initial wax volume summed on the CPU (cells) */
  V0 = 0;
  stats: SimStats = { vol1: 0, vol0: 0, ke: 0, umax: 0, over: 0, heat: 0, heatLoss: 0, Tmax: 0, Tmin: 0 };

  /** T[0]: current temperature; T[1], T[2] receive the sweeps and the conduction step */
  T: Texture[] = [];
  /** F[0] is the current interface; F[1], F[2] receive the two VOF sweeps */
  F: Texture[] = [];
  /** [0]: current velocity, [1]: before projection, [2]: after the first RK stage */
  U: Texture[] = [];
  V: Texture[] = [];
  P: Texture[] = [];   // pressure, ping-pong
  K!: Texture; Kraw!: Texture;
  /** the bodies, for the small-body curvature (bodiesInit in shaders.ts; ping-pong) */
  R: Texture[] = [];
  /** blobs: the wax's colours C[k] (each current, after the first and after the second sweep), and
   *  the sum of their surface tensions on the faces (ping-pong) */
  C: Texture[][] = [];
  Ten: Texture[] = [];
  /** blobs: the films between them (BlobTracker.film in r, g), as of simulated time filmTime */
  private film!: Texture;
  private filmTime = 0;
  blobs!: BlobTracker;
  /** removes pockets and specks too small for the grid (inclusions.ts), in the same rounds */
  private inclusions!: InclusionRemover;
  /** whether the colours hold the wax now (they are set from F when blobs are switched on) */
  private coloursLive = false;
  flux!: { x: Texture; y: Texture };
  levels: Level[] = [];
  reduction: Texture[] = [];
  heatReduction: Texture[] = [];

  /** speed used for the CFL limit (with a safety margin when it comes from an old reading) */
  private umax = 0;
  private prevUmax = 0;
  /** initial wax volume as summed on the GPU (same rounding as later sums) */
  private volume0: number | undefined;
  /** bumped on reset, so readbacks still in flight from before are ignored */
  private generation = 0;
  private pixelBuffers: WebGLBuffer[] = [];
  private pending: { buffer: WebGLBuffer; fence: WebGLSync; generation: number }[] = [];
  private nextBuffer = 0;

  constructor(gl: WebGL2RenderingContext, opts: Partial<SimParams> = {}) {
    this.k = new GLKernels(gl);
    this.reset(opts);
  }

  /** (Re)allocate every field for opts (merged over the current parameters) and start at rest. */
  reset(opts: Partial<SimParams> = {}): void {
    this.p = { ...DEFAULTS, ...this.p, ...opts };
    const p = this.p, k = this.k;
    Object.assign(this, gridLayout(p));
    const { nx, ny, h } = this;
    this.freeTextures();
    const tex = (w: number, hh: number, format?: 'R' | 'RGBA') => k.texture(w, hh, format);
    const three = (w: number, hh: number) => [tex(w, hh), tex(w, hh), tex(w, hh)];

    this.F = three(nx, ny);
    this.T = [tex(nx, ny, 'RGBA'), tex(nx, ny, 'RGBA'), tex(nx, ny, 'RGBA')];   // (T, D, Fh): see heatPhase in shaders.ts
    this.U = three(nx + 1, ny);
    this.V = three(nx, ny + 1);
    this.flux = { x: tex(nx + 1, ny), y: tex(nx, ny + 1) };
    this.C = Array.from({ length: BLOB_COLOURS }, () => three(nx, ny));
    this.Ten = [tex(nx + 1, ny + 1, 'RGBA'), tex(nx + 1, ny + 1, 'RGBA')];
    for (const t of this.C.flat()) k.clear(t);
    this.blobs = new BlobTracker(nx, ny);
    this.inclusions = new InclusionRemover(nx, ny);
    this.film = tex(nx, ny, 'RGBA');
    this.uploadFilm();
    this.K = tex(nx, ny, 'RGBA');
    this.Kraw = tex(nx, ny, 'RGBA');
    this.R = [tex(nx, ny, 'RGBA'), tex(nx, ny, 'RGBA')];
    this.P = [tex(nx, ny), tex(nx, ny)];
    this.levels = multigridLevels(nx, ny, h).map(L => ({
      ...L, phi: [tex(L.w, L.h), tex(L.w, L.h)], rhs: tex(L.w, L.h), bx: tex(L.w + 1, L.h), by: tex(L.w, L.h + 1),
    }));
    this.reduction = reductionChain(nx, ny).map(s => tex(s.w, s.h, 'RGBA'));
    this.heatReduction = reductionChain(nx, ny).map(s => tex(s.w, s.h, 'RGBA'));
    for (const t of [...this.U, ...this.V, ...this.P]) k.clear(t);

    const F0 = initialVolumeFraction(p, nx, ny, h, this.Hs);
    k.upload(this.F[0], F0);
    k.upload(this.C[0][0], F0); this.coloursLive = true;
    this.V0 = F0.reduce((a, b) => a + b, 0);
    const D0 = new Float32Array(nx * ny);
    this.uploadT(initialTemperature(p, F0, nx, ny, h, D0), D0);
    this.generation++;
    this.time = 0; this.steps = 0; this.dtLast = 0;
    this.umax = 0; this.prevUmax = 0; this.volume0 = undefined;
    this.stats = { vol1: this.V0, vol0: this.V0, ke: 0, umax: 0, over: 0, heat: 0, heatLoss: 0, Tmax: p.Tinit, Tmin: p.Tinit };
  }

  loadState(s: SimState): void {
    this.reset(s.params);
    const f = s.fields, k = this.k;
    k.upload(this.F[0], f.F); this.uploadT(f.T, f.D);
    this.setColours(f.C ? Array.from({ length: BLOB_COLOURS }, (_, c) => f.C!.subarray(c * f.F.length, (c + 1) * f.F.length)) : null, f.F); k.upload(this.U[0], f.U); k.upload(this.V[0], f.V); k.upload(this.P[0], f.P);
    this.V0 = f.F.reduce((a, b) => a + b, 0);
    this.time = s.time; this.steps = s.steps;
    if (f.W) { this.blobs.restoreFilm(f.W); this.uploadFilm(); }
    this.stats = { ...this.stats, vol1: this.V0, vol0: this.V0 };
    this.computeStats();
  }

  /** Set the temperature: both liquids of a cell at T, unless D gives their difference (T_wax - T_water). */
  private uploadT(T: Float32Array, D?: Float32Array): void {
    const n = this.nx * this.ny, rgba = new Float32Array(4 * n);
    for (let q = 0; q < n; q++) { rgba[4 * q] = T[q]; rgba[4 * q + 1] = D ? D[q] : 0; }
    this.k.upload(this.T[0], rgba);
  }

  private uploadFilm(): void {
    const n = this.nx * this.ny, film = this.blobs.film, rgba = new Float32Array(4 * n);
    for (let q = 0; q < n; q++) { rgba[4 * q] = film[2 * q]; rgba[4 * q + 1] = film[2 * q + 1]; }
    this.k.upload(this.film, rgba);
    this.filmTime = this.time;
  }

  private freeTextures(): void {
    const all = [...this.F, ...this.T, ...this.U, ...this.V, ...this.P, ...this.reduction, ...this.heatReduction,
      ...this.levels.flatMap(L => [...L.phi, L.rhs, L.bx, L.by])];
    if (this.K) all.push(this.K, this.Kraw, ...this.R, this.flux.x, this.flux.y, ...this.C.flat(), ...this.Ten, this.film);
    for (const t of all) this.k.deleteTexture(t);
  }

  maxStableDt(): number { return stableTimeStep(this.p, this.h, this.umax); }

  /** Blobs are on: the wax is carried as separate colours. */
  get blobsOn(): boolean { return this.p.filmDrainage > 0 && !this.p.freezeF; }

  /** Set the colours (null: all the wax F in colour 0). */
  private setColours(C: Float32Array[] | null, F: Float32Array): void {
    const n = this.nx * this.ny;
    for (let c = 0; c < BLOB_COLOURS; c++) {
      const data = C ? C[c] : c === 0 ? F : new Float32Array(n);
      this.k.upload(this.C[c][0], data.length === n ? data : data.slice(0, n));
      this.blobs.active[c] = data.some(v => v > 0);
    }
    this.coloursLive = true;
  }

  /** The colours, as one array per colour. */
  readColours(): Float32Array[] {
    const n = this.nx * this.ny;
    return this.C.map(t => { const rgba = this.k.read(t[0]), a = new Float32Array(n); for (let q = 0; q < n; q++) a[q] = rgba[4 * q]; return a; });
  }

  /**
   * The blob bookkeeping (blobs.ts) on the current colours, after removing pockets and specks too
   * small for the grid (inclusions.ts, also with blobs off); sends changed fields back.
   */
  labelBlobs(elapsed: number): BlobCounts {
    const blobs = this.blobsOn && this.coloursLive, min = this.p.freezeF ? 0 : this.p.minBubble;
    if (!blobs && !(min > 0)) return this.blobs.counts;
    const C = blobs ? this.readColours() : [this.readField('F').data], Tf = this.readField('T'), T = Tf.data;
    const removed = this.inclusions.update(C, T, min);
    const live = this.blobs.filmLive, flow = blobs && this.blobs.active.filter(a => a).length > 1
      ? { U: this.readField('U').data, V: this.readField('V').data, P: this.readField('P').data, h: this.h } : undefined;
    const sorted = blobs && this.blobs.update(C, T, this.p, elapsed, this.umax * this.p.blobEvery / this.h, flow);
    if (blobs && (live || this.blobs.filmLive)) this.uploadFilm();
    if (removed || sorted) {
      const F = blobs ? totalWax(C, this.nx * this.ny) : C[0];
      if (blobs) this.setColours(C, F);
      this.k.upload(this.F[0], F);
      if (removed) this.uploadT(T, Tf.rgba!.filter((_, i) => i % 4 === 1));
    }
    return Object.assign(this.blobs.counts, this.inclusions.counts);
  }
  advance(T: number, maxSteps = 64): number { return advanceBy(this, T, maxSteps); }

  private get gridSize(): [number, number] { return [this.nx, this.ny]; }
  private get material() {
    const p = this.p;
    const rho0 = referenceDensity(p);
    return {
      rho1: p.rho1, rho2: p.rho2, mu1: p.mu1, mu2: p.mu2, sigma: p.sigma,
      b1: p.beta1, b2: p.beta2, Tref: p.Tref, d1: p.rho1 - rho0, d2: p.rho2 - rho0,
      Tsolid: p.Tsolid, Tliquid: p.Tliquid, mushC: p.mushC, mushEps: p.mushEps, Tmu: p.Tmu,
      ms1: p.muSlope1, ms2: p.muSlope2, sigSlope: p.sigmaSlope, wallFilm: p.wallFilm ?? 0, shrink: p.meltShrink ?? 0,
    };
  }
  /** Uniforms of the heat kernels (the HEAT block in shaders.ts). */
  private get heatUniforms() {
    const p = this.p, th = thermalProperties(p), cz = coolZoneLoss(p, this.ny, this.h);
    return {
      coolY: cz.y0, hv: cz.hv, heatY: heatZoneFraction(p) * this.Hs,
      Troom: p.Troom, q0: lampPeakFlux(p, this.nx, this.ny, this.h), lampS: p.lampWidth * p.L, baseY: p.baseCover * this.Hs,
      hWall: p.hWall, hCap: p.hCap, hFan: p.hFan, k1: th.k1, k2: th.k2, rc1: th.rc1, rc2: th.rc2,
      Tsolid: p.Tsolid, Tliquid: p.Tliquid, latV: th.latV,
    };
  }

  // ---------- one time step ----------

  step(dt: number): void {
    const [U0, U1, U2] = this.U, [V0, V1, V2] = this.V;
    const yFirst = this.steps % 2 === 1, blobs = this.blobsOn;
    if (!blobs) this.coloursLive = false;
    else if (!this.coloursLive) this.setColours(null, this.readField('F').data);
    const Fnew = this.p.freezeF ? this.F[0] : blobs ? this.advectColours(dt, yFirst) : this.advectInterface(dt, yFirst);
    this.heatStep(dt, yFirst, Fnew);

    if (blobs) this.colourTension(Fnew);
    else {
      this.curvature(Fnew, Fnew);
    }
    this.densityCoefficients(Fnew, dt);

    // stage 1: u1 = P(u^n + dt R(u^n))
    this.momentum({ U: U0, V: V0, Ubase: U0, Vbase: V0, F: Fnew, wOld: 0, wNew: 1, dt, t: this.time, Uout: U1, Vout: V1 });
    this.project(U1, V1, dt, this.p.mgCyclesStage1, U2, V2);
    // stage 2: u^{n+1} = P(u^n/2 + (u1 + dt R(u1))/2)
    this.momentum({ U: U2, V: V2, Ubase: U0, Vbase: V0, F: Fnew, wOld: 0.5, wNew: 0.5, dt, t: this.time + dt, Uout: U1, Vout: V1 });
    this.project(U1, V1, 0.5 * dt, this.p.mgCyclesStage2, U0, V0);

    // make the new interface the current one
    if (Fnew !== this.F[0]) {
      const i = this.F.indexOf(Fnew);
      [this.F[0], this.F[i]] = [this.F[i], this.F[0]];
    }
    this.time += dt; this.steps++; this.dtLast = dt;
  }

  /** Two directional VOF sweeps F[0] → F[1] → F[2]; returns the texture with the result. */
  private advectInterface(dt: number, yFirst: boolean): Texture {
    const k = this.k, N = this.gridSize, h = this.h, Fstart = this.F[0];
    let src = Fstart, dst = this.F[1];
    for (const axis of yFirst ? ['y', 'x'] as const : ['x', 'y'] as const) {
      const vel = axis === 'x' ? this.U[0] : this.V[0], flux = this.flux[axis], A = axis.toUpperCase();
      k.run('flux' + A, flux, { N, h, tF: src, tVel: vel, dt });
      k.run('update' + A, dst, { N, h, tF: src, tFstart: Fstart, tFlux: flux, tVel: vel, dt });
      src = dst; dst = this.F[2];
    }
    return src;
  }

  /** The colours in use, each in two sweeps like F; returns their sum (in a spare F texture). */
  private advectColours(dt: number, yFirst: boolean): Texture {
    const k = this.k, N = this.gridSize, h = this.h;
    this.C.forEach((Ck, c) => {
      if (!this.blobs.active[c]) return;
      let src = Ck[0], dst = Ck[1];
      for (const axis of yFirst ? ['y', 'x'] as const : ['x', 'y'] as const) {
        const vel = axis === 'x' ? this.U[0] : this.V[0], flux = this.flux[axis], A = axis.toUpperCase();
        k.run('flux' + A, flux, { N, h, tF: src, tVel: vel, dt });
        k.run('update' + A, dst, { N, h, tF: src, tFstart: Ck[0], tFlux: flux, tVel: vel, dt });
        src = dst; dst = Ck[2];
      }
      const i = Ck.indexOf(src);
      [Ck[0], Ck[i]] = [Ck[i], Ck[0]];
    });
    const C = this.C, out = this.F[1];
    k.run('sumColours', out, { N, tC0: C[0][0], tC1: C[1][0], tC2: C[2][0], tC3: C[3][0] });
    return out;
  }

  /** Curvature of the wax F (one colour, Ft all of them) into K: find its bodies, then the curvature. */
  private curvature(F: Texture, Ft: Texture): void {
    const k = this.k, N = this.gridSize, h = this.h, R = this.R;
    k.run('bodiesInit', R[0], { N, h, tF: F, wetting: this.p.wetting });
    for (let s = 0; s < SMALL_BODY; s++) { k.run('bodiesStep', R[1], { N, h, tR: R[0] }); R.reverse(); }
    k.run('curvature', this.Kraw, { N, h, tF: F, tFt: Ft, tR: R[0], wetting: this.p.wetting, bottomWet: this.p.bottomWetting ?? 0 });
    k.run('curvatureFill', this.K, { N, h, tK: this.Kraw, tF: F, tR: R[0] });
  }

  /** Curvature of each colour in use and the sum of their surface tensions on the faces, into Ten[0]. */
  private colourTension(Ftotal: Texture): void {
    const k = this.k, N = this.gridSize, h = this.h, p = this.p;
    let first = true;
    const add = (Fs: Texture, whole: number) => {
      this.curvature(Fs, Ftotal);
      k.run('tension', this.Ten[1], { N, h, tC: Fs, tK: this.K, tT: this.T[0], tTen: this.Ten[0], accumulate: first ? 0 : 1,
        tFilm: this.film, now: this.time - this.filmTime, whole, sigma: p.sigma, sigSlope: p.sigmaSlope, Tmu: p.Tmu });
      this.Ten.reverse();
      first = false;
    };
    this.C.forEach((Ck, c) => { if (this.blobs.active[c]) add(Ck[0], 0); });
    if (this.blobs.openings.length) add(Ftotal, 1);
    if (this.blobs.filmLive && !first && (p.filmSuction ?? 1) > 0) {
      k.run('filmStress', this.Ten[1], { N, h, tU: this.U[0], tV: this.V[0], tF: Ftotal, tT: this.T[0], tTen: this.Ten[0],
        tFilm: this.film, now: this.time - this.filmTime, suction: p.filmSuction ?? 1, ...this.material });
      this.Ten.reverse();
    }
    if (first) k.clear(this.Ten[0]);
  }

  /**
   * Carry the heat with the flow (two sweeps T[0] → T[1] → T[2]), then conduct into T[1] and make
   * it current. With the wax moving, each liquid's heat goes with that liquid (heatPhase); with the
   * wax frozen, T moves as one field (heatAdvect).
   */
  private heatStep(dt: number, yFirst: boolean, Fnew: Texture): void {
    const k = this.k, N = this.gridSize, h = this.h, [T0, T1, T2] = this.T;
    const phases = !this.p.freezeF, th = thermalProperties(this.p);
    let src = T0, dst = T1, first = 1;
    for (const axis of yFirst ? ['y', 'x'] as const : ['x', 'y'] as const) {
      const A = axis.toUpperCase(), tVel = axis === 'x' ? this.U[0] : this.V[0];
      if (phases) k.run('heatPhase' + A, dst, { N, h, tT: src, tTstart: T0, tF: this.F[0], tVel, dt, rc1: th.rc1, rc2: th.rc2, first });
      else k.run('heatAdvect' + A, dst, { N, h, tT: src, tTstart: T0, tVel, dt });
      src = dst; dst = T2; first = 0;
    }
    k.run('heatDiffuse', T1, { N, h, tT: T2, tF: Fnew, dt, ...this.heatUniforms });
    this.T = [T1, T0, T2];
  }

  private momentum(s: MomentumStage): void {
    const f = bodyForcing(this.p, this.Hs);
    const uniforms = {
      N: this.gridSize, h: this.h, tU: s.U, tV: s.V, tUbase: s.Ubase, tVbase: s.Vbase, tF: s.F, tK: this.K, tP: this.P[0], tT: this.T[0],
      wOld: s.wOld, wNew: s.wNew, dt: s.dt, dtProj: s.wNew * s.dt, advect: this.p.noAdvection ? 0 : 1,
      gEff: f.G, omega: f.thd, alpha: f.thdd, pivot: f.pivot, ...this.material, tTen: this.Ten[0],
    };
    const b = this.blobsOn ? 'Blobs' : '';
    this.k.run('momentumU' + b, s.Uout, uniforms);
    this.k.run('momentumV' + b, s.Vout, uniforms);
  }

  /** β = 1/(ρ + dt·drag) on the faces of every multigrid level. Depends on F, T and dt, so once per step. */
  private densityCoefficients(F: Texture, dt: number): void {
    const k = this.k, lv = this.levels, L0 = lv[0];
    const u = { N: [L0.w, L0.h], tF: F, tT: this.T[0], dt, ...this.material };
    k.run('betaX', L0.bx, u);
    k.run('betaY', L0.by, u);
    for (let l = 1; l < lv.length; l++) {
      k.run('coarsenBetaX', lv[l].bx, { N: [lv[l].w, lv[l].h], tBeta: lv[l - 1].bx });
      k.run('coarsenBetaY', lv[l].by, { N: [lv[l].w, lv[l].h], tBeta: lv[l - 1].by });
    }
  }

  /** Make (Us, Vs) divergence-free into (Uout, Vout), and add the correction to the pressure. */
  private project(Us: Texture, Vs: Texture, dtProj: number, cycles: number, Uout: Texture, Vout: Texture): void {
    const k = this.k, N = this.gridSize, h = this.h, L0 = this.levels[0];
    k.run('divergence', L0.rhs, { N, h, tU: Us, tV: Vs });
    for (let c = 0; c < cycles; c++) this.vcycle(0, c === 0);
    const phi = L0.phi[0];
    k.run('correctU', Uout, { N, h, tU: Us, tPhi: phi, tBx: L0.bx });
    k.run('correctV', Vout, { N, h, tV: Vs, tPhi: phi, tBy: L0.by });
    k.run('addPressure', this.P[1], { N, tP: this.P[0], tPhi: phi, scale: 1 / dtProj });
    this.P.reverse();
  }

  /** n red-black Gauss–Seidel sweeps on level l. zeroGuess: treat the current φ as zero. */
  private smooth(l: number, n: number, zeroGuess = false): void {
    const L = this.levels[l], N = [L.w, L.h];
    for (let s = 0; s < n; s++) for (let color = 0; color < 2; color++) {
      const zero = zeroGuess && s === 0 && color === 0 ? 1 : 0;
      this.k.run('smooth', L.phi[1], { N, h: L.hl, tPhi: L.phi[0], tRhs: L.rhs, tBx: L.bx, tBy: L.by, color, zeroGuess: zero });
      L.phi.reverse();
    }
  }

  private vcycle(l: number, zeroGuess = true): void {
    const k = this.k, L = this.levels[l], p = this.p;
    if (l === this.levels.length - 1) {
      if (L.w * L.h <= DIRECT_SOLVE_CELLS) {
        k.run('coarseSolve', L.phi[0], { N: [L.w, L.h], h: L.hl, sorOmega: sorOmega(L.w, L.h), tRhs: L.rhs, tBx: L.bx, tBy: L.by });
      } else {
        this.smooth(l, p.coarseSweeps, zeroGuess);
      }
      return;
    }
    this.smooth(l, p.preSmooth, zeroGuess);
    const C = this.levels[l + 1];
    k.run('restrictResidual', C.rhs, { N: [C.w, C.h], Nfine: [L.w, L.h], hFine: L.hl, tPhi: L.phi[0], tRhs: L.rhs, tBx: L.bx, tBy: L.by });
    this.vcycle(l + 1, true);
    k.run('prolong', L.phi[1], { N: [L.w, L.h], Ncoarse: [C.w, C.h], tPhi: L.phi[0], tCoarse: C.phi[0] });
    L.phi.reverse();
    this.smooth(l, p.postSmooth);
  }

  // ---------- statistics ----------

  /** Both reductions; returns their 1×1 results (flow, heat). */
  private runReduction(): [Texture, Texture] {
    const k = this.k, p = this.p, R = this.reduction, H = this.heatReduction;
    k.run('stats', R[0], { N: this.gridSize, h: this.h, tF: this.F[0], tU: this.U[0], tV: this.V[0], rho1: p.rho1, rho2: p.rho2 });
    k.run('heatStats', H[0], { N: this.gridSize, h: this.h, tT: this.T[0], tF: this.F[0], ...this.heatUniforms });
    for (const C of [R, H])
      for (let i = 1; i < C.length; i++) k.run('reduce', C[i], { N: [C[i].w, C[i].h], Nin: [C[i - 1].w, C[i - 1].h], tIn: C[i - 1] });
    return [R[R.length - 1], H[H.length - 1]];
  }

  /** r = [wax volume, kinetic energy, max speed, worst out-of-range F, stored heat, heat loss, max T, -min T] */
  private acceptStats(r: Float32Array, cflMargin: boolean): void {
    if (this.volume0 === undefined) this.volume0 = r[0];
    this.umax = cflMargin ? 1.15 * Math.max(r[2], this.prevUmax) : r[2];
    this.prevUmax = r[2];
    this.stats = { vol1: r[0], vol0: this.volume0, ke: r[1], umax: r[2], over: r[3], heat: r[4], heatLoss: r[5], Tmax: r[6], Tmin: -r[7] };
  }

  /** Blocking: waits for the GPU and returns the statistics. */
  computeStats(): SimStats {
    const [a, b] = this.runReduction(), r = new Float32Array(8);
    r.set(this.k.read(a)); r.set(this.k.read(b), 4);
    this.acceptStats(r, false);
    return this.stats;
  }

  /**
   * Non-blocking: the result is copied into a pixel buffer and picked up on a later call once a
   * fence says the GPU has finished, so the CPU never waits. Because the reading is a frame or two
   * old, the CFL limit uses the larger of the last two readings plus 15%.
   */
  computeStatsAsync(): SimStats {
    const gl = this.k.gl;
    if (!this.pixelBuffers.length) {
      this.pixelBuffers = [0, 1].map(() => {
        const b = gl.createBuffer()!;
        gl.bindBuffer(gl.PIXEL_PACK_BUFFER, b);
        gl.bufferData(gl.PIXEL_PACK_BUFFER, 32, gl.STREAM_READ);
        return b;
      });
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    }
    // collect finished readbacks, oldest first
    while (this.pending.length && gl.getSyncParameter(this.pending[0].fence, gl.SYNC_STATUS) === gl.SIGNALED) {
      const q = this.pending.shift()!, r = new Float32Array(8);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, q.buffer);
      gl.getBufferSubData(gl.PIXEL_PACK_BUFFER, 0, r);
      gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
      gl.deleteSync(q.fence);
      if (q.generation === this.generation) this.acceptStats(r, true);
    }
    if (this.pending.length >= 2) return this.stats;   // both buffers still in flight
    const results = this.runReduction(), buffer = this.pixelBuffers[this.nextBuffer];
    this.nextBuffer ^= 1;
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, buffer);
    results.forEach((t, i) => {
      gl.bindFramebuffer(gl.FRAMEBUFFER, t.fb);
      gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, 16 * i);
    });
    gl.bindBuffer(gl.PIXEL_PACK_BUFFER, null);
    this.pending.push({ buffer, fence: gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0)!, generation: this.generation });
    gl.flush();
    return this.stats;
  }

  /** Read a field back to the CPU (first channel; all four in rgba). */
  readField(name: FieldName): Field {
    const X = { F: this.F[0], U: this.U[0], V: this.V[0], P: this.P[0], K: this.K, T: this.T[0] }[name];
    const rgba = this.k.read(X), data = new Float32Array(X.w * X.h);
    for (let i = 0; i < data.length; i++) data[i] = rgba[4 * i];
    return { data, w: X.w, h: X.h, rgba };
  }

  // ---------- drawing ----------

  render(o: RenderView): void {
    this.k.run('render', null, {
      tF: this.F[0], tU: this.U[0], tV: this.V[0], tT: this.T[0], tRange: o.tRange, tFilm: this.film, now: this.time - this.filmTime, N: this.gridSize, h: this.h, L: this.p.L, Hs: this.Hs,
      res: o.res, view: [...o.view, 0], X: 0, th: 0, pivot: [this.p.L / 2, this.Hs / 2], mode: o.mode, wall: o.wall,
      zones: [heatZoneFraction(this.p) * this.Hs, (1 - this.p.coolZone) * this.Hs],
      blobs: this.blobsOn && this.coloursLive ? 1 : 0, tC0: this.C[0][0], tC1: this.C[1][0], tC2: this.C[2][0], tC3: this.C[3][0],
    });
  }

  // ---------- profiling ----------

  /**
   * Times each phase of a step n times, waiting for the GPU before and after. The phases write
   * only scratch textures, so the simulation state is not changed.
   */
  profile(n = 20): ProfileResult {
    const k = this.k, gl = k.gl, pixel = new Float32Array(4), tiny = this.reduction[this.reduction.length - 1];
    const sync = () => { gl.bindFramebuffer(gl.FRAMEBUFFER, tiny.fb); gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.FLOAT, pixel); };
    let passes = 0;
    k.onRun = () => { passes++; };
    const time = (f: () => void, reps = n) => {
      f(); sync(); passes = 0;
      const t0 = performance.now();
      for (let r = 0; r < reps; r++) f();
      sync();
      return { ms: (performance.now() - t0) / reps, passes: passes / reps };
    };
    const N = this.gridSize, h = this.h, dt = Math.min(this.maxStableDt(), 0.002), L0 = this.levels[0];
    try {
      const vof = time(() => this.advectInterface(dt, false));
      const curvature = time(() => {
        this.curvature(this.F[0], this.F[0]);
      });
      const coefficients = time(() => this.densityCoefficients(this.F[0], dt));
      const momentum = time(() => this.momentum({ U: this.U[0], V: this.V[0], Ubase: this.U[0], Vbase: this.V[0], F: this.F[0], wOld: 0, wNew: 1, dt, t: this.time, Uout: this.U[1], Vout: this.V[1] }));
      const vcycle = time(() => { k.run('divergence', L0.rhs, { N, h, tU: this.U[1], tV: this.V[1] }); this.vcycle(0, true); });
      const correction = time(() => {
        const phi = L0.phi[0];
        k.run('correctU', this.U[2], { N, h, tU: this.U[1], tPhi: phi, tBx: L0.bx });
        k.run('correctV', this.V[2], { N, h, tV: this.V[1], tPhi: phi, tBy: L0.by });
        k.run('addPressure', this.P[1], { N, tP: this.P[0], tPhi: phi, scale: 0 });
      });
      const smoothPerLevel = this.levels.slice(0, -1).map((L, l) => ({ level: L.w + 'x' + L.h, msPerSweep: time(() => this.smooth(l, 1)).ms }));
      const emptyPassUs = 1000 * time(() => k.run('copyRGBA', tiny, { N: [1, 1], tIn: this.reduction[0] }), n * 20).ms;
      const fullGridPassUs = 1000 * time(() => k.run('copyRGBA', this.reduction[0], { N, tIn: this.K }), n * 5).ms;
      // per step: 2 momentum stages and corrections, mgCyclesStage1 + mgCyclesStage2 V-cycles
      const cycles = this.p.mgCyclesStage1 + this.p.mgCyclesStage2;
      const weighted: [{ ms: number; passes: number }, number][] =
        [[vof, 1], [curvature, 1], [coefficients, 1], [momentum, 2], [vcycle, cycles], [correction, 2]];
      const info = gl.getExtension('WEBGL_debug_renderer_info');
      return {
        vof, curvature, coefficients, momentum, vcycle, correction, smoothPerLevel, emptyPassUs, fullGridPassUs,
        perStepEstimateMs: weighted.reduce((s, [t, w]) => s + w * t.ms, 0),
        passesPerStep: weighted.reduce((s, [t, w]) => s + w * t.passes, 0),
        grid: this.nx + 'x' + this.ny, dt: this.maxStableDt(),
        renderer: info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER),
      };
    } finally {
      k.onRun = null;
    }
  }
}
