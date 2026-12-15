// Runs the simulation for the page: picks an engine (WebGPU if possible, else WebGL2), keeps it
// in step with the display, applies the settings from the controls and publishes the statistics.
// The Vue components only read `settings` / `hud` and call the methods.

import { nextTick, reactive, watch } from 'vue';
import { DEFAULTS, WebGLSim, WebGPUSim, heatInput, timeStepLimits, type Solver, type SimParams, type ViewMode } from './sim';

export type PresetName = 'cold' | 'light';

/**
 * Starting states. There is no temperature yet (milestone 3), so the wax density is fixed:
 *   cold:  the wax as it is at room temperature, slightly denser than the liquid: it rests at the
 *          bottom, as in a lamp that is switched off.
 *   light: the wax made 0.3% lighter than the liquid, as it is when warm: the pool is unstable
 *          (Rayleigh–Taylor) and breaks up into rising plumes and blobs.
 */
export const PRESETS: Record<PresetName, { label: string; rho1: number; initWaveAmp: number }> = {
  cold:  { label: 'Cold wax: rests at the bottom', rho1: DEFAULTS.rho1, initWaveAmp: 0 },
  light: { label: 'Wax lighter than the liquid: rises', rho1: 1022, initWaveAmp: -0.002 },
};

/** What the controls show. */
export const settings = reactive({
  preset: 'light' as PresetName,
  rho1: DEFAULTS.rho1, mu1: DEFAULTS.mu1, rho2: DEFAULTS.rho2, mu2: DEFAULTS.mu2, sigma: DEFAULTS.sigma,
  wetting: DEFAULTS.wetting,
  /** heat: bulb power (W), room temperature (°C), extra cooling at the top (W/m²·K) */
  lampPower: DEFAULTS.lampPower, Troom: DEFAULTS.Troom, hFan: DEFAULTS.hFan,
  L: DEFAULTS.L, H: DEFAULTS.H, nx: DEFAULTS.nx,
  /** wax pool depth as a fraction of the height, and a small ripple on it to seed instabilities (m) */
  initLevel: DEFAULTS.initLevel, initWaveAmp: -0.002,
  view: 0 as ViewMode,
  speed: 1,
  /** time-step limits: advective Courant number, and factor on the capillary limit */
  cfl: 0.5, capf: 1.41,
  running: true,
});

/** Read-outs under the simulation. */
export const hud = reactive({
  time: 0, waxDrift: 0, liquidDrift: 0, maxSpeed: 0,
  /** heat in from the bulb and out through the walls (W/m), stored above room temperature (kJ/m), hottest and coldest (°C) */
  heatIn: 0, heatOut: 0, heatStored: 0, Tmax: 0, Tmin: 0,
  speedRatio: 1, fps: 0, stepsPerFrame: 0,
  /** last time step (s) and the limit that set it */
  dt: 0, dtLimit: '–',
  grid: '–', engine: '–',
  error: '',
  /** changing it makes the stage render a new <canvas> element */
  canvasKey: 0,
  profile: '',
  profiling: false,
});

let sim: Solver | null = null;      // deliberately not reactive: it holds GPU objects
let canvas: HTMLCanvasElement;
let getCanvas: () => HTMLCanvasElement;

// ---------- parameters ----------

/** Parameters that may change while the simulation runs. */
function liveParams(): Partial<SimParams> {
  return {
    rho1: settings.rho1, mu1: settings.mu1, rho2: settings.rho2, mu2: settings.mu2, sigma: settings.sigma,
    wetting: settings.wetting, cfl: settings.cfl, capf: settings.capf,
    lampPower: settings.lampPower, Troom: settings.Troom, hFan: settings.hFan,
  };
}
/** All parameters; container size, resolution and the initial state need a reset. */
function allParams(): Partial<SimParams> {
  // ?coarse=N in the address sets the WebGPU coarsest multigrid level size (for profiling)
  const coarse = Number(new URLSearchParams(location.search).get('coarse'));
  return {
    ...liveParams(), ...(coarse > 0 ? { coarseCells: coarse } : {}), L: settings.L, H: settings.H, nx: settings.nx,
    Tinit: settings.Troom,   // the lamp starts cold, at room temperature
    init: 'flat', initLevel: settings.initLevel, initTilt: 0, initWaveAmp: settings.initWaveAmp, initWaveMode: 2,   // -cos(2πx/L): one crest, in the middle
  };
}

function applyLive(): void { if (sim) Object.assign(sim.p, liveParams()); }

export function restart(): void {
  if (!sim) return;
  sim.reset(allParams());
  hud.grid = sim.nx + ' × ' + sim.ny;
  hud.engine = sim.backend === 'webgpu' ? 'WebGPU' : 'WebGL2';
}

export function applyPreset(name: PresetName): void {
  const p = PRESETS[name];
  settings.preset = name;
  settings.rho1 = p.rho1;
  settings.initWaveAmp = p.initWaveAmp;
  restart();
}

watch(() => [settings.rho1, settings.mu1, settings.rho2, settings.mu2, settings.sigma, settings.wetting, settings.cfl, settings.capf,
  settings.lampPower, settings.Troom, settings.hFan], applyLive);
watch(() => [settings.L, settings.H, settings.nx, settings.initLevel], (now, before) => {
  if (now.every((v, i) => v === before[i])) return;
  restart();
});

// ---------- main loop ----------
// Each frame advances the simulation by the elapsed real time × playback speed, but never by more
// than `cap` steps. The cap adapts so the page stays responsive (about 30 fps or better).

const loop = {
  last: 0,
  cap: 4,                 // max steps per frame (WebGL) or per batch (WebGPU)
  inflight: 0,            // WebGPU batches submitted but not finished
  frames: 0, fpsStart: 0, fpsFrames: 0,
  stepsAvg: 0, speedAvg: 1,
};

function advanceWebGPU(s: WebGPUSim, target: number): number {
  // WebGPU never blocks the page, so limit the queued work ourselves: at most two batches in
  // flight, each sized so the GPU finishes it in about 25 ms.
  if (loop.inflight >= 2) return 0;
  s.computeStatsAsync();
  const n = s.advance(target, loop.cap);
  loop.inflight++;
  const submitted = performance.now();
  s.dev.queue.onSubmittedWorkDone().catch(() => {}).then(() => {
    loop.inflight = Math.max(0, loop.inflight - 1);
    const ms = performance.now() - submitted;
    if (ms > 45 && loop.cap > 1) loop.cap = Math.max(1, Math.floor(loop.cap * 0.8));
    else if (ms < 25 && n >= loop.cap && loop.cap < 60) loop.cap++;
  });
  return n;
}

function advanceWebGL(s: Solver, target: number, frameMs: number): number {
  s.computeStatsAsync();
  const n = s.advance(target, loop.cap);
  // WebGL also runs asynchronously, so judge the load by the real time between frames
  // (which includes GPU time), not by how long the CPU took to queue the work.
  if (frameMs > 45 && loop.cap > 1) loop.cap = Math.max(1, Math.floor(loop.cap * 0.8));
  else if (frameMs < 30 && n >= loop.cap && loop.cap < 40) loop.cap++;
  return n;
}

function fitCanvas(): void {
  // the layout size, not getBoundingClientRect(): the stage may be rotated by CSS on phones
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.round(canvas.clientWidth * dpr), h = Math.round(canvas.clientHeight * dpr);
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
}

/** Temperatures at the ends of the heat view's colour scale (°C). */
export const HEAT_SCALE: [number, number] = [20, 70];

/** Scale so the container fits the canvas, centred. */
function draw(s: Solver): void {
  fitCanvas();
  const margin = 0.04 * Math.max(s.p.L, s.Hs);
  const scale = Math.max((s.p.L + 2 * margin) / canvas.width, (s.Hs + 2 * margin) / canvas.height);   // metres per pixel
  s.render({
    res: [canvas.width, canvas.height], view: [-canvas.width * scale / 2, -canvas.height * scale / 2, scale],
    mode: settings.view, wall: Math.max(3 * scale, 0.02 * s.p.L), tRange: HEAT_SCALE,
  });
}

function publishStats(s: Solver, now: number): void {
  loop.fpsFrames++;
  if (now - loop.fpsStart >= 500) {
    hud.fps = loop.fpsFrames * 1000 / (now - loop.fpsStart);
    loop.fpsFrames = 0; loop.fpsStart = now;
  }
  if (++loop.frames % 6) return;   // the read-outs need not change every frame
  const st = s.stats, cells = s.nx * s.ny;
  hud.time = s.time;
  hud.waxDrift = (st.vol1 - st.vol0) / st.vol0;
  hud.liquidDrift = ((cells - st.vol1) - (cells - st.vol0)) / (cells - st.vol0);
  hud.maxSpeed = st.umax;
  hud.dt = s.dtLast;
  // the tightest limit (steps are a little shorter: a frame's time is split into equal steps)
  const l = timeStepLimits(s.p, s.h, st.umax), m = Math.min(l.capillary, l.viscous, l.thermal, l.advective);
  hud.dtLimit = m === l.advective ? 'flow speed (CFL)' : m === l.capillary ? 'capillary' : m === l.viscous ? 'viscous' : 'heat conduction';
  hud.heatIn = heatInput(s.p); hud.heatOut = st.heatLoss; hud.heatStored = st.heat / 1000;
  hud.Tmax = st.Tmax; hud.Tmin = st.Tmin;
  hud.stepsPerFrame = settings.running ? loop.stepsAvg : 0;
  hud.speedRatio = loop.speedAvg;
}

function frame(now: number): void {
  try {
    const frameMs = now - loop.last;
    loop.last = now;
    if (sim && settings.running && !hud.profiling) {
      const target = Math.min(0.05, frameMs / 1000) * settings.speed;   // at most 50 ms of real time per frame
      const t0 = sim.time;
      const n = sim instanceof WebGPUSim ? advanceWebGPU(sim, target) : advanceWebGL(sim, target, frameMs);
      loop.stepsAvg = 0.9 * loop.stepsAvg + 0.1 * n;
      loop.speedAvg = 0.9 * loop.speedAvg + 0.1 * (sim.time - t0) / Math.max(frameMs / 1000, 1e-3);
    }
    // a blown-up flow (NaN or infinite speeds) would stop the clock for good: start again
    if (sim && (!Number.isFinite(sim.time) || !Number.isFinite(sim.stats.umax))) {
      console.warn('The simulation became unstable; restarting.');
      hud.error = '';
      restart();
    }
    if (sim) { draw(sim); publishStats(sim, now); }
  } catch (e) { console.error(e); }
  requestAnimationFrame(frame);
}

// ---------- profiling ----------

export async function runProfile(): Promise<void> {
  if (!sim || hud.profiling) return;
  hud.profiling = true;
  try {
    if (sim instanceof WebGPUSim) await sim.dev.queue.onSubmittedWorkDone();
    const r = await sim.profile(20);
    const ms = (x: number) => x.toFixed(2);
    hud.profile = [
      'GPU: ' + r.renderer,
      'grid ' + r.grid + ', dt ' + (r.dt * 1000).toFixed(2) + ' ms',
      'per step ≈ ' + ms(r.perStepEstimateMs) + ' ms, ' + r.passesPerStep + ' passes',
      '  interface (VOF): ' + ms(r.vof.ms) + ' ms / ' + r.vof.passes + ' passes',
      '  curvature: ' + ms(r.curvature.ms) + ' ms / ' + r.curvature.passes,
      '  coefficients: ' + ms(r.coefficients.ms) + ' ms / ' + r.coefficients.passes,
      '  momentum ×2: ' + ms(r.momentum.ms) + ' ms / ' + r.momentum.passes + ' each',
      '  multigrid V-cycle ×3: ' + ms(r.vcycle.ms) + ' ms / ' + r.vcycle.passes + ' each',
      '  correction ×2: ' + ms(r.correction.ms) + ' ms / ' + r.correction.passes + ' each',
      'smoothing sweep per level (ms): ' + r.smoothPerLevel.map(l => l.level + ' ' + ms(l.msPerSweep)).join(', '),
      'empty pass: ' + r.emptyPassUs.toFixed(1) + ' µs, full-grid pass: ' + r.fullGridPassUs.toFixed(1) + ' µs',
    ].join('\n');
  } catch (e) {
    hud.profile = String(e);
  } finally {
    hud.profiling = false;
    loop.last = performance.now();
  }
}

// ---------- start-up ----------

export const usingWebGLOnly = () => location.hash === '#webgl';

/** Switch engines by reloading with or without #webgl. */
export function toggleEngine(): void {
  location.hash = usingWebGLOnly() ? '' : 'webgl';
  location.reload();
}

/** A canvas that has had a WebGPU context cannot get a WebGL one, so ask for a new element. */
async function freshCanvas(): Promise<void> {
  hud.canvasKey++;
  await nextTick();
  canvas = getCanvas();
}

async function startWebGL(): Promise<Solver | null> {
  for (let attempt = 0; attempt < 6; attempt++) {   // the browser may need a moment to restart its GPU process
    await freshCanvas();
    const gl = canvas.getContext('webgl2', { antialias: false, alpha: false, preserveDrawingBuffer: false });
    if (gl) {
      hud.error = '';
      try { return new WebGLSim(gl, allParams()); }
      catch (e) { hud.error = 'This simulation needs WebGL2 with floating-point render targets. ' + (e as Error).message; throw e; }
    }
    await new Promise(r => setTimeout(r, 1000));
  }
  hud.error = 'This simulation needs WebGPU or WebGL2, which this browser does not provide.';
  return null;
}

/**
 * Start on the stage's canvas: WebGPU compute when available (add #webgl to the address to force
 * WebGL2), otherwise WebGL2. If the WebGPU device is lost or reports an error later, continue on
 * WebGL2 from a fresh start.
 */
export async function start(canvasElement: () => HTMLCanvasElement): Promise<void> {
  getCanvas = canvasElement;
  canvas = getCanvas();
  fitCanvas();
  if (navigator.gpu && !usingWebGLOnly()) {
    try { sim = await WebGPUSim.create(allParams(), canvas); }
    catch (e) { console.warn('WebGPU unavailable, using WebGL2:', e); sim = null; }
  }
  if (sim instanceof WebGPUSim) {
    let switched = false;
    const fallBack = (why: string) => {
      if (switched) return;
      switched = true;
      console.warn('WebGPU failed, switching to WebGL2:', why);
      sim = null; loop.inflight = 0;
      startWebGL().then(s => { if (s) { sim = s; restart(); } });
    };
    sim.dev.lost.then(info => fallBack(info.message));
    sim.dev.onuncapturederror = e => fallBack(e.error.message);
  } else {
    sim = await startWebGL();
    if (!sim) return;
  }
  applyPreset(settings.preset);
  loop.last = loop.fpsStart = performance.now();
  requestAnimationFrame(frame);
  (window as unknown as { __sim: () => Solver | null }).__sim = () => sim;   // for debugging from the console
}
